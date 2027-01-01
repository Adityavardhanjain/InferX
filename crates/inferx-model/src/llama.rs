//! Canonical Pre-Norm Decoder-Only Transformer (`Llama-3.2` / `SmolLM2` / `Qwen2`).
//!
//! ## Activation Memory Efficiency (Per-Layer `BumpArena` Reset)
//! Keeping only the residual stream tensor (`hidden: [seq_len, hidden_size]`) outside the arena
//! and resetting `BumpArena` at the end of every Transformer layer bounds peak scratch memory
//! to $O(1)$ with respect to `num_hidden_layers`!
//!
//! ## Milestone 2 Scope Note
//! This module intentionally implements **stateless full-context prefill/decode** (no KV-cache
//! yet) so Milestone 3 can measure the exact $O(S^2) \to O(S)$ per-token speedup when adding
//! the KV-cache.

use std::path::Path;

use inferx_core::{BumpArena, ComputeBackend, DType, Shape, TensorBuf, TensorView, TensorViewMut};

use crate::config::ModelConfig;
use crate::error::{ModelError, Result};
use crate::safetensors::SafetensorsStore;

/// Loaded Llama-family Transformer backed by zero-copy `mmap` Safetensors weights.
#[derive(Debug)]
pub struct LlamaModel {
    config: ModelConfig,
    weights: SafetensorsStore,
    dtype: DType,
}

impl LlamaModel {
    /// Load `config.json` and `model.safetensors` (or sharded index) from `model_dir`,
    /// validating every required weight name and shape upfront.
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = model_dir.as_ref();
        let config = ModelConfig::from_file(dir.join("config.json"))?;
        let weights = SafetensorsStore::open_dir(dir)?;

        let embed = weights.tensor_view("model.embed_tokens.weight")?;
        let dtype = embed.dtype();

        let model = Self {
            config,
            weights,
            dtype,
        };
        model.validate_weights()?;
        Ok(model)
    }

    /// Model architectural configuration.
    #[inline]
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Primary storage dtype of the loaded weights (`F32`, `F16`, or `BF16`).
    #[inline]
    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    /// Total mapped checkpoint size on disk in bytes.
    #[inline]
    pub fn checkpoint_bytes(&self) -> usize {
        self.weights.total_bytes()
    }

    /// Total number of tensors mapped in the checkpoint.
    #[inline]
    pub fn num_tensors(&self) -> usize {
        self.weights.num_tensors()
    }

    /// Compute a safe, generous `BumpArena` capacity for a single layer at sequence length `seq_len`.
    pub fn recommended_arena_bytes(&self, seq_len: usize) -> usize {
        let elem = self.dtype.size_bytes();
        let s = seq_len.max(1);
        let d = self.config.hidden_size;
        let kv_d = self.config.num_kv_heads() * self.config.head_dim();
        let ff = self.config.intermediate_size;
        // Layer scratch: norm + q + k + v + attn + o_proj + norm2 + gate + up + act + down
        let elems = s * (4 * d + 2 * kv_d + 3 * ff) + self.config.vocab_size;
        // Add 64-byte alignment padding headroom (16 allocations * 64B) + 25% margin
        (elems * elem) + (elems * elem) / 4 + 4096
    }

    /// Execute a full stateless forward pass over `token_ids` and return `[vocab_size]` logits
    /// for the final token position (`token_ids.len() - 1`).
    pub fn forward_last_logits(
        &self,
        backend: &dyn ComputeBackend,
        token_ids: &[u32],
        arena: &mut BumpArena,
    ) -> Result<TensorBuf> {
        if token_ids.is_empty() {
            return Err(ModelError::InvalidCheckpoint(
                "forward_last_logits requires at least 1 input token".into(),
            ));
        }

        let seq_len = token_ids.len();
        let d = self.config.hidden_size;
        let h_q = self.config.num_attention_heads;
        let h_kv = self.config.num_kv_heads();
        let h_dim = self.config.head_dim();
        let d_ff = self.config.intermediate_size;
        let eps = self.config.rms_norm_eps;
        let theta = self.config.rope_theta;

        let s_hd = Shape::new(&[seq_len, d])?;
        let s_q2d = Shape::new(&[seq_len, h_q * h_dim])?;
        let s_kv2d = Shape::new(&[seq_len, h_kv * h_dim])?;
        let s_q3d = Shape::new(&[seq_len, h_q, h_dim])?;
        let s_kv3d = Shape::new(&[seq_len, h_kv, h_dim])?;
        let s_ff = Shape::new(&[seq_len, d_ff])?;

        // 1. Token embedding lookup into the persistent residual stream `hidden`
        let embed_w = self.weights.tensor_view("model.embed_tokens.weight")?;
        let mut hidden = TensorBuf::zeros(s_hd, self.dtype)?;
        backend.embedding_lookup(&embed_w, token_ids, &mut hidden.view_mut())?;

        // 2. Transformer Decoder Layers (resetting BumpArena after every layer!)
        for layer_idx in 0..self.config.num_hidden_layers {
            {
                let ln1_w = self.layer_weight(layer_idx, "input_layernorm.weight")?;
                let wq = self.layer_weight(layer_idx, "self_attn.q_proj.weight")?;
                let wk = self.layer_weight(layer_idx, "self_attn.k_proj.weight")?;
                let wv = self.layer_weight(layer_idx, "self_attn.v_proj.weight")?;
                let wo = self.layer_weight(layer_idx, "self_attn.o_proj.weight")?;

                // Pre-attention RMSNorm
                let mut h_norm = TensorViewMut::from_arena(arena, s_hd, self.dtype)?;
                backend.rmsnorm(&hidden.view(), &ln1_w, eps, &mut h_norm)?;

                // Q, K, V projections
                let mut q2 = TensorViewMut::from_arena(arena, s_q2d, self.dtype)?;
                let mut k2 = TensorViewMut::from_arena(arena, s_kv2d, self.dtype)?;
                let mut v2 = TensorViewMut::from_arena(arena, s_kv2d, self.dtype)?;
                backend.matmul(&h_norm.as_view(), &wq, true, &mut q2)?;
                backend.matmul(&h_norm.as_view(), &wk, true, &mut k2)?;
                backend.matmul(&h_norm.as_view(), &wv, true, &mut v2)?;

                // Reshape to [S, H, D] and apply RoPE in-place
                let mut q3 = q2.reshape(s_q3d)?;
                let mut k3 = k2.reshape(s_kv3d)?;
                let v3 = v2.reshape(s_kv3d)?;
                backend.rope_inplace(&mut q3, 0, theta)?;
                backend.rope_inplace(&mut k3, 0, theta)?;

                // Causal GQA Attention
                let mut attn3 = TensorViewMut::from_arena(arena, s_q3d, self.dtype)?;
                backend.causal_attention(
                    &q3.as_view(),
                    &k3.as_view(),
                    &v3.as_view(),
                    0,
                    &mut attn3,
                )?;
                let attn2 = attn3.reshape(s_q2d)?;

                // Output projection + residual stream update
                let mut o_proj = TensorViewMut::from_arena(arena, s_hd, self.dtype)?;
                backend.matmul(&attn2.as_view(), &wo, true, &mut o_proj)?;
                backend.add_inplace(&mut hidden.view_mut(), &o_proj.as_view())?;

                // Pre-FFN RMSNorm + SwiGLU MLP
                let ln2_w = self.layer_weight(layer_idx, "post_attention_layernorm.weight")?;
                let w_gate = self.layer_weight(layer_idx, "mlp.gate_proj.weight")?;
                let w_up = self.layer_weight(layer_idx, "mlp.up_proj.weight")?;
                let w_down = self.layer_weight(layer_idx, "mlp.down_proj.weight")?;

                let mut h2_norm = TensorViewMut::from_arena(arena, s_hd, self.dtype)?;
                backend.rmsnorm(&hidden.view(), &ln2_w, eps, &mut h2_norm)?;

                let mut gate = TensorViewMut::from_arena(arena, s_ff, self.dtype)?;
                let mut up = TensorViewMut::from_arena(arena, s_ff, self.dtype)?;
                let mut act = TensorViewMut::from_arena(arena, s_ff, self.dtype)?;
                let mut down = TensorViewMut::from_arena(arena, s_hd, self.dtype)?;

                backend.matmul(&h2_norm.as_view(), &w_gate, true, &mut gate)?;
                backend.matmul(&h2_norm.as_view(), &w_up, true, &mut up)?;
                backend.silu_mul(&gate.as_view(), &up.as_view(), &mut act)?;
                backend.matmul(&act.as_view(), &w_down, true, &mut down)?;
                backend.add_inplace(&mut hidden.view_mut(), &down.as_view())?;
            }
            // Reclaim entire layer scratch memory in O(1) while preserving peak telemetry!
            arena.reset();
        }

        // 3. Final RMSNorm & LM Head projection on ONLY the last token row `hidden[seq_len - 1, :]`
        let row_bytes = d * self.dtype.size_bytes();
        let last_off = (seq_len - 1) * row_bytes;
        let last_hidden_view = TensorView::from_bytes(
            &hidden.as_bytes()[last_off..last_off + row_bytes],
            Shape::new(&[1, d])?,
            self.dtype,
        )?;

        let final_norm_w = self.weights.tensor_view("model.norm.weight")?;
        let lm_head_w = self.lm_head_weight()?;

        let mut logits_2d =
            TensorBuf::zeros(Shape::new(&[1, self.config.vocab_size])?, self.dtype)?;
        {
            let mut last_norm = TensorViewMut::from_arena(arena, Shape::new(&[1, d])?, self.dtype)?;
            backend.rmsnorm(&last_hidden_view, &final_norm_w, eps, &mut last_norm)?;
            backend.matmul(
                &last_norm.as_view(),
                &lm_head_w,
                true,
                &mut logits_2d.view_mut(),
            )?;
        }
        arena.reset();

        // Return 1D `[vocab_size]` logits buffer
        let logits_1d = TensorBuf::from_raw_bytes(
            Shape::new(&[self.config.vocab_size])?,
            self.dtype,
            logits_2d.as_bytes(),
        )?;
        Ok(logits_1d)
    }

    fn layer_weight(&self, layer: usize, suffix: &str) -> Result<TensorView<'_>> {
        let key = format!("model.layers.{layer}.{suffix}");
        self.weights.tensor_view(&key)
    }

    fn lm_head_weight(&self) -> Result<TensorView<'_>> {
        if self.config.tie_word_embeddings || !self.weights.contains("lm_head.weight") {
            self.weights.tensor_view("model.embed_tokens.weight")
        } else {
            self.weights.tensor_view("lm_head.weight")
        }
    }

    fn validate_weights(&self) -> Result<()> {
        let d = self.config.hidden_size;
        let q_out = self.config.num_attention_heads * self.config.head_dim();
        let kv_out = self.config.num_kv_heads() * self.config.head_dim();
        let ff = self.config.intermediate_size;
        let v = self.config.vocab_size;

        self.check_shape("model.embed_tokens.weight", &[v, d])?;
        self.check_shape("model.norm.weight", &[d])?;
        if !self.config.tie_word_embeddings {
            self.check_shape("lm_head.weight", &[v, d])?;
        }

        for l in 0..self.config.num_hidden_layers {
            self.check_shape(&format!("model.layers.{l}.input_layernorm.weight"), &[d])?;
            self.check_shape(
                &format!("model.layers.{l}.self_attn.q_proj.weight"),
                &[q_out, d],
            )?;
            self.check_shape(
                &format!("model.layers.{l}.self_attn.k_proj.weight"),
                &[kv_out, d],
            )?;
            self.check_shape(
                &format!("model.layers.{l}.self_attn.v_proj.weight"),
                &[kv_out, d],
            )?;
            self.check_shape(
                &format!("model.layers.{l}.self_attn.o_proj.weight"),
                &[d, q_out],
            )?;
            self.check_shape(
                &format!("model.layers.{l}.post_attention_layernorm.weight"),
                &[d],
            )?;
            self.check_shape(&format!("model.layers.{l}.mlp.gate_proj.weight"), &[ff, d])?;
            self.check_shape(&format!("model.layers.{l}.mlp.up_proj.weight"), &[ff, d])?;
            self.check_shape(&format!("model.layers.{l}.mlp.down_proj.weight"), &[d, ff])?;
        }
        Ok(())
    }

    fn check_shape(&self, name: &str, expected_dims: &[usize]) -> Result<()> {
        let view = self.weights.tensor_view(name)?;
        let expected = Shape::new(expected_dims)?;
        if view.shape() != expected {
            return Err(ModelError::InvalidCheckpoint(format!(
                "weight '{name}' has shape {}, expected {expected}",
                view.shape()
            )));
        }
        Ok(())
    }
}
