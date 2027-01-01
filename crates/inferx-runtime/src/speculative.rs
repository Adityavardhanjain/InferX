//! Lossless Speculative Decoding (Leviathan et al., 2023; Chen et al., 2023).
//!
//! ## Algorithm
//! 1. **Draft Phase:** Run a fast draft model sequentially for $K$ steps, proposing candidate
//!    tokens $x_1, \dots, x_K$ (and saving draft distributions $q_1, \dots, q_K$).
//! 2. **Parallel Target Verification:** Run the target model ONCE over $[x_0, x_1, \dots, x_K]$
//!    (`forward_cached_all_logits`), obtaining target distributions $p_1, \dots, p_{K+1}$.
//! 3. **Exact Rejection Sampling:**
//!    - Greedy (`temperature <= 0`): accept $x_i$ iff $\arg\max p_i = x_i$; on first mismatch emit
//!      $\arg\max p_i$.
//!    - Stochastic (`temperature > 0`): accept $x_i$ with probability $\min(1, p_i(x_i) / q_i(x_i))$;
//!      on first rejection sample from residual $\text{norm}(\max(0, p_i - q_i))$.
//!    - If all $K$ draft tokens are accepted, emit a bonus token sampled from $p_{K+1}$!
//! 4. **O(1) KV-Cache Rollback:** Truncate both draft and target KV-caches to the exact accepted
//!    length so rejected draft tokens leave zero stale state.

use inferx_core::ComputeBackend;
use inferx_model::{DecodeWorkspace, KvCache, LlamaModel, Result};

use crate::kv_cache::ContiguousKvCache;

/// Configuration for speculative decoding.
#[derive(Debug, Clone, Copy)]
pub struct SpeculativeConfig {
    /// Number of lookahead tokens proposed per speculative step (e.g., `4` or `5`).
    pub draft_k: usize,
    /// Softmax temperature (`<= 0.0` for lossless greedy speculative decoding).
    pub temperature: f32,
    /// Deterministic PRNG seed for stochastic rejection sampling.
    pub seed: u64,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            draft_k: 4,
            temperature: 0.0,
            seed: 42,
        }
    }
}

/// Telemetry collected across a speculative decoding run.
#[derive(Debug, Clone, Copy)]
pub struct SpeculativeStats {
    pub total_generated: usize,
    pub draft_proposed: usize,
    pub draft_accepted: usize,
    pub target_forward_passes: usize,
    pub acceptance_rate: f64,
    pub tokens_per_target_pass: f64,
}

/// Draft-then-verify speculative decoder managing paired draft & target KV-caches.
#[derive(Debug)]
pub struct SpeculativeDecoder {
    draft_kv: ContiguousKvCache,
    target_kv: ContiguousKvCache,
    draft_ws: DecodeWorkspace,
    target_ws: DecodeWorkspace,
    rng_state: u64,
}

impl SpeculativeDecoder {
    /// Pre-allocate paired draft & target KV-caches and workspaces.
    pub fn new(
        draft_model: &LlamaModel,
        target_model: &LlamaModel,
        max_seq_len: usize,
        max_prefill: usize,
        draft_k: usize,
        seed: u64,
    ) -> Result<Self> {
        let step_cap = max_prefill.max(draft_k + 2);
        Ok(Self {
            draft_kv: ContiguousKvCache::for_model(draft_model, max_seq_len)?,
            target_kv: ContiguousKvCache::for_model(target_model, max_seq_len)?,
            draft_ws: DecodeWorkspace::new(draft_model, step_cap)?,
            target_ws: DecodeWorkspace::new(target_model, step_cap)?,
            rng_state: seed,
        })
    }

    /// Generate up to `max_new_tokens` using `draft_model` to propose and `target_model` to verify.
    pub fn generate(
        &mut self,
        draft_model: &LlamaModel,
        target_model: &LlamaModel,
        backend: &dyn ComputeBackend,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        cfg: SpeculativeConfig,
    ) -> Result<(Vec<u32>, SpeculativeStats)> {
        self.draft_kv.clear();
        self.target_kv.clear();
        self.rng_state = cfg.seed;

        let mut generated = Vec::with_capacity(max_new_tokens);
        if max_new_tokens == 0 || prompt_ids.is_empty() {
            return Ok((
                generated,
                SpeculativeStats {
                    total_generated: 0,
                    draft_proposed: 0,
                    draft_accepted: 0,
                    target_forward_passes: 0,
                    acceptance_rate: 0.0,
                    tokens_per_target_pass: 0.0,
                },
            ));
        }

        // 1. Prefill both draft and target models on the prompt `[0..P]`
        draft_model.forward_cached_into(
            backend,
            prompt_ids,
            &mut self.draft_kv,
            &mut self.draft_ws,
        )?;
        target_model.forward_cached_into(
            backend,
            prompt_ids,
            &mut self.target_kv,
            &mut self.target_ws,
        )?;
        let mut target_passes = 1usize;

        // First token comes directly from the target model's prompt logits
        let first_tok = sample_from_logits(
            &mut self.rng_state,
            self.target_ws.logits_f32(),
            cfg.temperature,
        );
        generated.push(first_tok);
        if target_model.config().is_eos(first_tok) || generated.len() >= max_new_tokens {
            return Ok((
                generated,
                SpeculativeStats {
                    total_generated: 1,
                    draft_proposed: 0,
                    draft_accepted: 0,
                    target_forward_passes: target_passes,
                    acceptance_rate: 0.0,
                    tokens_per_target_pass: 1.0,
                },
            ));
        }

        let mut last_accepted = first_tok;
        let mut total_proposed = 0usize;
        let mut total_accepted = 0usize;
        let k_spec = cfg.draft_k.max(1);

        // 2. Speculative Decode Loop
        while generated.len() < max_new_tokens {
            let remaining = max_new_tokens - generated.len();
            let k = k_spec.min(remaining);
            let base_kv_len = self.target_kv.seq_len(); // == prompt_len + generated.len() - 1

            // Keep draft KV synced to `base_kv_len`
            self.draft_kv.truncate(base_kv_len)?;

            // 2a. Draft model proposes `k` candidate tokens sequentially
            let mut draft_tokens = Vec::with_capacity(k);
            let mut draft_probs = Vec::with_capacity(k);
            let mut cur_tok = last_accepted;
            for _ in 0..k {
                let step_in = [cur_tok];
                draft_model.forward_cached_into(
                    backend,
                    &step_in,
                    &mut self.draft_kv,
                    &mut self.draft_ws,
                )?;
                let probs = softmax_probs(self.draft_ws.logits_f32(), cfg.temperature);
                let proposed = if cfg.temperature <= 0.0 {
                    argmax(self.draft_ws.logits_f32())
                } else {
                    self.sample_from_probs(&probs)
                };
                draft_tokens.push(proposed);
                draft_probs.push(probs);
                cur_tok = proposed;
            }
            total_proposed += k;

            // 2b. Target model verifies `[last_accepted, draft_0, ..., draft_{k-1}]` in ONE pass!
            let mut verify_input = Vec::with_capacity(k + 1);
            verify_input.push(last_accepted);
            verify_input.extend_from_slice(&draft_tokens);

            let target_logits_rows = target_model.forward_cached_all_logits(
                backend,
                &verify_input,
                &mut self.target_kv,
                &mut self.target_ws,
            )?;
            target_passes += 1;

            // 2c. Exact rejection sampling across positions `0..k`
            let mut accepted_in_step = 0usize;
            let mut hit_eos = false;

            for i in 0..k {
                let d_tok = draft_tokens[i];
                let t_logits = &target_logits_rows[i];

                if cfg.temperature <= 0.0 {
                    // Greedy lossless check: accept iff target argmax == draft token
                    let t_best = argmax(t_logits);
                    if t_best == d_tok {
                        generated.push(d_tok);
                        accepted_in_step += 1;
                        total_accepted += 1;
                        last_accepted = d_tok;
                        if target_model.config().is_eos(d_tok) || generated.len() >= max_new_tokens
                        {
                            hit_eos = true;
                            break;
                        }
                    } else {
                        // Emit exact target correction token and stop verifying this draft batch!
                        generated.push(t_best);
                        last_accepted = t_best;
                        if target_model.config().is_eos(t_best) || generated.len() >= max_new_tokens
                        {
                            hit_eos = true;
                        }
                        break;
                    }
                } else {
                    // Stochastic rejection sampling: accept with min(1, p(x) / q(x))
                    let p = softmax_probs(t_logits, cfg.temperature);
                    let q = &draft_probs[i];
                    let p_x = p[d_tok as usize];
                    let q_x = q[d_tok as usize].max(1e-30);
                    let u = self.next_unit_f32();

                    if u < (p_x / q_x).min(1.0) {
                        generated.push(d_tok);
                        accepted_in_step += 1;
                        total_accepted += 1;
                        last_accepted = d_tok;
                        if target_model.config().is_eos(d_tok) || generated.len() >= max_new_tokens
                        {
                            hit_eos = true;
                            break;
                        }
                    } else {
                        // Sample from exact residual distribution norm(max(0, p - q))
                        let mut residual: Vec<f32> = p
                            .iter()
                            .zip(q.iter())
                            .map(|(&pi, &qi)| (pi - qi).max(0.0))
                            .collect();
                        let sum: f32 = residual.iter().sum();
                        if sum > 0.0 {
                            for v in &mut residual {
                                *v /= sum;
                            }
                        } else {
                            residual = p;
                        }
                        let corr = self.sample_from_probs(&residual);
                        generated.push(corr);
                        last_accepted = corr;
                        if target_model.config().is_eos(corr) || generated.len() >= max_new_tokens {
                            hit_eos = true;
                        }
                        break;
                    }
                }
            }

            // 2d. Bonus token if all `k` draft tokens were accepted and budget remains!
            if !hit_eos && accepted_in_step == k && generated.len() < max_new_tokens {
                let bonus = sample_from_logits(
                    &mut self.rng_state,
                    &target_logits_rows[k],
                    cfg.temperature,
                );
                generated.push(bonus);
                last_accepted = bonus;
                if target_model.config().is_eos(bonus) {
                    hit_eos = true;
                }
            }

            // 2e. Roll back both KV-caches to exact valid prefix `[0 .. base_kv_len + accepted_in_step + 1]`
            // (so `last_accepted` itself is the next token fed into the upcoming iteration!)
            let valid_kv_len = base_kv_len + accepted_in_step + 1;
            self.target_kv.truncate(valid_kv_len)?;
            if self.draft_kv.seq_len() > valid_kv_len {
                self.draft_kv.truncate(valid_kv_len)?;
            } else if self.draft_kv.seq_len() < valid_kv_len {
                // Only happens on full-acceptance bonus token: draft needs `draft_{k-1}` appended
                let missing_tok = [draft_tokens[k - 1]];
                draft_model.forward_cached_into(
                    backend,
                    &missing_tok,
                    &mut self.draft_kv,
                    &mut self.draft_ws,
                )?;
            }

            if hit_eos {
                break;
            }
        }

        let stats = SpeculativeStats {
            total_generated: generated.len(),
            draft_proposed: total_proposed,
            draft_accepted: total_accepted,
            target_forward_passes: target_passes,
            acceptance_rate: if total_proposed > 0 {
                total_accepted as f64 / total_proposed as f64
            } else {
                0.0
            },
            tokens_per_target_pass: generated.len() as f64 / target_passes.max(1) as f64,
        };
        Ok((generated, stats))
    }

    fn sample_from_probs(&mut self, probs: &[f32]) -> u32 {
        sample_from_probs_with_rng(&mut self.rng_state, probs)
    }

    #[inline]
    fn next_unit_f32(&mut self) -> f32 {
        next_unit_f32_rng(&mut self.rng_state)
    }
}

fn sample_from_logits(rng_state: &mut u64, logits: &[f32], temperature: f32) -> u32 {
    if temperature <= 0.0 {
        argmax(logits)
    } else {
        let probs = softmax_probs(logits, temperature);
        sample_from_probs_with_rng(rng_state, &probs)
    }
}

fn sample_from_probs_with_rng(rng_state: &mut u64, probs: &[f32]) -> u32 {
    let u = next_unit_f32_rng(rng_state);
    let mut acc = 0.0_f32;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if acc >= u {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}

#[inline]
fn next_unit_f32_rng(rng_state: &mut u64) -> f32 {
    *rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *rng_state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32) / ((1u32 << 24) as f32)
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn softmax_probs(logits: &[f32], temperature: f32) -> Vec<f32> {
    let inv_t = if temperature > 0.0 {
        1.0 / temperature
    } else {
        1.0
    };
    let max_v = logits
        .iter()
        .copied()
        .map(|v| v * inv_t)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|&v| (v * inv_t - max_v).exp()).collect();
    let sum: f32 = probs.iter().sum();
    let inv = 1.0 / sum.max(1e-30);
    for p in &mut probs {
        *p *= inv;
    }
    probs
}
