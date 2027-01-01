//! Deterministic token sampling: Greedy (`argmax`), Temperature, Top-K, and Top-P (Nucleus).

/// Sampling hyperparameters.
#[derive(Debug, Clone, Copy)]
pub struct SamplerConfig {
    /// Softmax temperature (`<= 0.0` selects deterministic greedy `argmax`).
    pub temperature: f32,
    /// Retain only the top-`k` highest logits (`0` disables Top-K filtering).
    pub top_k: usize,
    /// Nucleus cumulative probability threshold in `(0.0, 1.0]` (`1.0` disables Top-P).
    pub top_p: f32,
    /// Deterministic PRNG seed for reproducible generation.
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 42,
        }
    }
}

/// Stateful deterministic sampler powered by SplitMix64 (zero external RNG dependencies).
#[derive(Debug, Clone)]
pub struct Sampler {
    config: SamplerConfig,
    rng_state: u64,
}

impl Sampler {
    /// Create a new sampler from `config`.
    pub fn new(config: SamplerConfig) -> Self {
        Self {
            config,
            rng_state: config.seed,
        }
    }

    /// Sample the next token ID from raw unnormalized `logits` (`[vocab_size]`).
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        assert!(!logits.is_empty(), "cannot sample from empty logits slice");

        // Fast path: Greedy argmax (with deterministic lowest-ID tie breaking)
        if self.config.temperature <= 0.0 || self.config.top_k == 1 {
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &val) in logits.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_id = idx;
                }
            }
            return best_id as u32;
        }

        let inv_temp = 1.0_f32 / self.config.temperature;
        let mut candidates: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &z)| (i as u32, z * inv_temp))
            .collect();

        // Sort descending by logit value (deterministic tie-break by smaller token ID)
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // Top-K truncation
        if self.config.top_k > 0 && self.config.top_k < candidates.len() {
            candidates.truncate(self.config.top_k);
        }

        // Numerically stable softmax over surviving candidates
        let max_logit = candidates[0].1;
        let mut sum_exp = 0.0_f32;
        for (_, score) in &mut candidates {
            let e = (*score - max_logit).exp();
            *score = e;
            sum_exp += e;
        }
        let inv_sum = 1.0_f32 / sum_exp;
        for (_, prob) in &mut candidates {
            *prob *= inv_sum;
        }

        // Top-P (Nucleus) cutoff — always retain at least the highest-probability token
        if self.config.top_p > 0.0 && self.config.top_p < 1.0 {
            let mut cum = 0.0_f32;
            let mut keep = 1usize;
            for (idx, &(_, p)) in candidates.iter().enumerate() {
                cum += p;
                keep = idx + 1;
                if cum >= self.config.top_p {
                    break;
                }
            }
            candidates.truncate(keep);
        }

        // Renormalize nucleus & inverse-CDF sample
        let total: f32 = candidates.iter().map(|&(_, p)| p).sum();
        let target = self.next_unit_f32() * total;
        let mut acc = 0.0_f32;
        for &(id, p) in &candidates {
            acc += p;
            if acc >= target {
                return id;
            }
        }
        candidates.last().unwrap().0
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_unit_f32(&mut self) -> f32 {
        // Use top 24 bits to produce a uniform float in [0.0, 1.0)
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_greedy_and_seeded_top_p_reproducibility() {
        let logits = [-1.0, 3.5, 2.0, 3.5, 0.0];
        let mut greedy = Sampler::new(SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        });
        // Deterministic lowest-ID tie break picks index 1 over index 3
        assert_eq!(greedy.sample(&logits), 1);

        let cfg = SamplerConfig {
            temperature: 0.8,
            top_k: 4,
            top_p: 0.9,
            seed: 12345,
        };
        let mut s1 = Sampler::new(cfg);
        let mut s2 = Sampler::new(cfg);
        for _ in 0..20 {
            assert_eq!(s1.sample(&logits), s2.sample(&logits));
        }
    }
}
