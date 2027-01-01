//! High-level KV-cached inference engine loop and process memory telemetry.

use std::fs;
use std::time::Instant;

use inferx_core::ComputeBackend;
use inferx_model::{DecodeWorkspace, KvCache, LlamaModel, Result, Sampler, SamplerConfig};

use crate::kv_cache::ContiguousKvCache;

/// End-to-end latency, throughput, and memory telemetry for a generation request.
#[derive(Debug, Clone)]
pub struct GenerationMetrics {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub ttft_ms: f64,
    pub tpot_ms: f64,
    pub prefill_tok_per_s: f64,
    pub decode_tok_per_s: f64,
    pub total_ms: f64,
    pub peak_arena_bytes: usize,
    pub kv_cache_bytes: usize,
    pub peak_rss_kib: Option<usize>,
}

/// Read Linux `VmHWM` (Peak Resident Set Size in KiB) from `/proc/self/status`.
pub fn read_peak_rss_kib() -> Option<usize> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let num_str = rest.split_whitespace().next()?;
            return num_str.parse::<usize>().ok();
        }
    }
    None
}

/// Stateful single-sequence inference engine owning a pre-allocated KV-cache and workspace.
#[derive(Debug)]
pub struct InferenceEngine {
    kv_cache: ContiguousKvCache,
    workspace: DecodeWorkspace,
}

impl InferenceEngine {
    /// Pre-allocate KV-cache (`max_seq_len`) and reusable `DecodeWorkspace` (`max_prefill_tokens`).
    pub fn new(model: &LlamaModel, max_seq_len: usize, max_prefill_tokens: usize) -> Result<Self> {
        let kv_cache = ContiguousKvCache::for_model(model, max_seq_len)?;
        let workspace = DecodeWorkspace::new(model, max_prefill_tokens.max(1))?;
        Ok(Self {
            kv_cache,
            workspace,
        })
    }

    /// Borrow the underlying KV-cache for inspection or eviction.
    #[inline]
    pub fn kv_cache(&self) -> &ContiguousKvCache {
        &self.kv_cache
    }

    /// Mutable borrow of the KV-cache.
    #[inline]
    pub fn kv_cache_mut(&mut self) -> &mut ContiguousKvCache {
        &mut self.kv_cache
    }

    /// Borrow the reusable decode workspace.
    #[inline]
    pub fn workspace(&self) -> &DecodeWorkspace {
        &self.workspace
    }

    /// Reset KV-cache cursor in $O(1)$ to serve a new sequence without reallocating memory.
    #[inline]
    pub fn reset(&mut self) {
        self.kv_cache.clear();
    }

    /// Run prefill over `prompt_ids` and generate up to `max_new_tokens` using KV-cached decode.
    ///
    /// Invokes `on_token(token_id)` immediately after each generated token for low-latency streaming.
    pub fn generate<F>(
        &mut self,
        model: &LlamaModel,
        backend: &dyn ComputeBackend,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        sampler_cfg: SamplerConfig,
        mut on_token: F,
    ) -> Result<(Vec<u32>, GenerationMetrics)>
    where
        F: FnMut(u32),
    {
        self.kv_cache.clear();
        let mut sampler = Sampler::new(sampler_cfg);
        let mut generated = Vec::with_capacity(max_new_tokens);

        let t_total = Instant::now();

        // Phase 1: Prefill (processes entire prompt in one call, populating KV-cache[0..P])
        let t_prefill = Instant::now();
        model.forward_cached_into(backend, prompt_ids, &mut self.kv_cache, &mut self.workspace)?;
        let ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        if max_new_tokens == 0 {
            let metrics = self.build_metrics(prompt_ids.len(), 0, ttft_ms, 0.0, t_total);
            return Ok((generated, metrics));
        }

        let mut next_token = sampler.sample(self.workspace.logits_f32());
        generated.push(next_token);
        on_token(next_token);

        // Phase 2: Cached Autoregressive Decode (1 token per step, zero heap allocations!)
        let t_decode = Instant::now();
        let mut decode_steps = 0usize;
        if !model.config().is_eos(next_token) {
            for _ in 1..max_new_tokens {
                if self.kv_cache.seq_len() >= self.kv_cache.max_seq_len() {
                    // Automatic attention-sink sliding eviction if sequence hits max_seq_len
                    let keep_sink = 4.min(self.kv_cache.seq_len().saturating_sub(1));
                    self.kv_cache.evict_oldest(keep_sink, 1)?;
                }

                let step_tok = [next_token];
                model.forward_cached_into(
                    backend,
                    &step_tok,
                    &mut self.kv_cache,
                    &mut self.workspace,
                )?;
                next_token = sampler.sample(self.workspace.logits_f32());
                decode_steps += 1;
                generated.push(next_token);
                on_token(next_token);

                if model.config().is_eos(next_token) {
                    break;
                }
            }
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;

        let metrics = self.build_metrics(
            prompt_ids.len(),
            generated.len(),
            ttft_ms,
            if decode_steps > 0 {
                decode_ms / decode_steps as f64
            } else {
                0.0
            },
            t_total,
        );
        Ok((generated, metrics))
    }

    fn build_metrics(
        &self,
        prompt_tokens: usize,
        generated_tokens: usize,
        ttft_ms: f64,
        tpot_ms: f64,
        t_total: Instant,
    ) -> GenerationMetrics {
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let prefill_tok_per_s = if ttft_ms > 0.0 {
            (prompt_tokens as f64) / (ttft_ms / 1000.0)
        } else {
            0.0
        };
        let decode_tok_per_s = if tpot_ms > 0.0 { 1000.0 / tpot_ms } else { 0.0 };
        GenerationMetrics {
            prompt_tokens,
            generated_tokens,
            ttft_ms,
            tpot_ms,
            prefill_tok_per_s,
            decode_tok_per_s,
            total_ms,
            peak_arena_bytes: self.workspace.peak_arena_bytes(),
            kv_cache_bytes: self.kv_cache.total_bytes(),
            peak_rss_kib: read_peak_rss_kib(),
        }
    }
}
