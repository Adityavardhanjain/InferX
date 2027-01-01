//! Canonical Pre-Norm Decoder-Only Transformer (`Llama-3.2` / `SmolLM2` / `Qwen2`).
//!
//! ## Activation & Weight Access Architecture
//! - **Pre-Bound Layer Keys:** Tensor names are resolved once during [`LlamaModel::load`] so
//!   layer forward passes never call `format!()` or allocate `String`s on the decode hot path.
//! - **Per-Layer `BumpArena` Reset:** Keeping only the residual stream tensor outside the arena
//!   bounds scratch activation RAM to $O(1)$ in model depth.
//! - **Stateless vs. KV-Cached Execution:**
//!   - [`LlamaModel::forward_last_logits`]: Milestone 2 stateless full-context baseline ($O(S^2)$).
//!   - [`LlamaModel::forward_cached_into`]: Milestone 3 zero-allocation prefill/decode step ($O(S)$).

use std::path::Path;

use inferx_core::{BumpArena, ComputeBackend, DType, Shape, TensorBuf, TensorView, TensorViewMut};

use crate::config::ModelConfig;
use crate::error::{ModelError, Result};
use crate::kv_cache::{DecodeWorkspace, KvCache};
use crate::safetensors::SafetensorsStore;

/// Pre-resolved tensor names for a single Transformer decoder layer (eliminates `format!()` in decode).
#[derive(Debug)]
struct LayerWeightKeys {
    ln1: String,
    wq: String,
    wk: String,
    wv: String,
    wo: String,
    ln2: String,
    w_gate: String,
    w_up: String,
    w_down: String,
}

impl LayerWeightKeys {
    fn for_layer(l: usize) -> Self {
        Self {
            ln1: format!("model.layers.{l}.input_layernorm.weight"),
            wq: format!("model.layers.{l}.self_attn.q_proj.weight"),
            wk: format!("model.layers.{l}.self_attn.k_proj.weight"),
            wv: format!("model.layers.{l}.self_attn.v_proj.weight"),
            wo: format!("model.layers.{l}.self_attn.o_proj.weight"),
            ln2: format!("model.layers.{l}.post_attention_layernorm.weight"),
            w_gate: format!("model.layers.{l}.mlp.gate_proj.weight"),
            w_up: format!("model.layers.{l}.mlp.up_proj.weight"),
            w_down: format!("model.layers.{l}.mlp.down_proj.weight"),
        }
    }
}

/// Loaded Llama-family Transformer backed by zero-copy `mmap` Safetensors weights.
#[derive(Debug)]
pub struct LlamaModel {
    config: ModelConfig,
    weights: SafetensorsStore,
    layers: Vec<LayerWeightKeys>,
    lm_head_key: &'static str,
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

        let layers = (0..config.num_hidden_layers)
            .map(LayerWeightKeys::for_layer)
            .collect();
        let lm_head_key = if config.tie_word_embeddings || !weights.contains("lm_head.weight") {
            "model.embed_tokens.weight"
        } else {
            "lm_head.weight"
        };

        let model = Self {
            config,
            weights,
            layers,
            lm_head_key,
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
        (elems * elem) + (elems * elem) / 4 + 4096
    }

    /// Execute a KV-cached forward step (`seq_len >= 1` for prefill, `seq_len == 1` for decode)
    /// into pre-allocated `workspace` with **zero heap allocations**.
    ///
    /// Populates `workspace.logits_f32()` with the `[vocab_size]` next-token logits.
    pub fn forward_cached_into(
        &self,
        backend: &dyn ComputeBackend,
        token_ids: &[u32],
        kv_cache: &mut dyn KvCache,
        workspace: &mut DecodeWorkspace,
    ) -> Result<()> {
        if token_ids.is_empty() {
            return Err(ModelError::InvalidCheckpoint(
                "forward_cached_into requires at least 1 input token".into(),
            ));
        }
        let seq_len = token_ids.len();
        if seq_len > workspace.max_step_tokens() {
            return Err(ModelError::InvalidCheckpoint(format!(
                "step token_ids length ({seq_len}) exceeds workspace max_step_tokens ({})",
                workspace.max_step_tokens()
            )));
        }

        let start_pos = kv_cache.seq_len();
        let total_kv_len = start_pos + seq_len;
        if total_kv_len > kv_cache.max_seq_len() {
            return Err(ModelError::InvalidCheckpoint(format!(
                "KV-cache overflow: start_pos ({start_pos}) + seq_len ({seq_len}) > max_seq_len ({})",
                kv_cache.max_seq_len()
            )));
        }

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

        // 1. Embedding lookup into pre-allocated residual stream buffer (zero alloc)
        let embed_w = self.weights.tensor_view("model.embed_tokens.weight")?;
        {
            let mut hidden = workspace.hidden_view_mut(seq_len)?;
            backend.embedding_lookup(&embed_w, token_ids, &mut hidden)?;
        }

        // 2. Transformer Decoder Layers with KV-cache append + O(1) arena reset per layer
        for (layer_idx, keys) in self.layers.iter().enumerate() {
            let ln1_w = self.weights.tensor_view(&keys.ln1)?;
            let wq = self.weights.tensor_view(&keys.wq)?;
            let wk = self.weights.tensor_view(&keys.wk)?;
            let wv = self.weights.tensor_view(&keys.wv)?;
            let wo = self.weights.tensor_view(&keys.wo)?;
            let ln2_w = self.weights.tensor_view(&keys.ln2)?;
            let w_gate = self.weights.tensor_view(&keys.w_gate)?;
            let w_up = self.weights.tensor_view(&keys.w_up)?;
            let w_down = self.weights.tensor_view(&keys.w_down)?;

            self.run_cached_layer(
                backend,
                layer_idx,
                seq_len,
                start_pos,
                total_kv_len,
                (s_hd, s_q2d, s_kv2d, s_q3d, s_kv3d, s_ff),
                (&ln1_w, &wq, &wk, &wv, &wo, &ln2_w, &w_gate, &w_up, &w_down),
                eps,
                theta,
                kv_cache,
                workspace,
            )?;

            workspace.arena.reset();
        }

        // Commit newly appended tokens across all layers
        kv_cache.advance(seq_len)?;

        // 3. Final RMSNorm & LM Head projection on ONLY the last token row
        let final_norm_w = self.weights.tensor_view("model.norm.weight")?;
        let lm_head_w = self.weights.tensor_view(self.lm_head_key)?;
        self.project_last_logits(backend, seq_len, &final_norm_w, &lm_head_w, eps, workspace)?;
        workspace.arena.reset();
        workspace.sync_logits_f32()?;

        Ok(())
    }

    /// Execute a KV-cached forward pass returning `f32` logits for **every** input token
    /// (`[token_ids.len(), vocab_size]`), enabling single-pass parallel verification in
    /// Speculative Decoding (Milestone 7).
    pub fn forward_cached_all_logits(
        &self,
        backend: &dyn ComputeBackend,
        token_ids: &[u32],
        kv_cache: &mut dyn KvCache,
        workspace: &mut DecodeWorkspace,
    ) -> Result<Vec<Vec<f32>>> {
        if token_ids.is_empty() {
            return Err(ModelError::InvalidCheckpoint(
                "forward_cached_all_logits requires at least 1 input token".into(),
            ));
        }
        let seq_len = token_ids.len();
        if seq_len > workspace.max_step_tokens() {
            return Err(ModelError::InvalidCheckpoint(format!(
                "step token_ids length ({seq_len}) exceeds workspace max_step_tokens ({})",
                workspace.max_step_tokens()
            )));
        }

        let start_pos = kv_cache.seq_len();
        let total_kv_len = start_pos + seq_len;
        if total_kv_len > kv_cache.max_seq_len() {
            return Err(ModelError::InvalidCheckpoint(format!(
                "KV-cache overflow: {start_pos} + {seq_len} > {}",
                kv_cache.max_seq_len()
            )));
        }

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

        let embed_w = self.weights.tensor_view("model.embed_tokens.weight")?;
        {
            let mut hidden = workspace.hidden_view_mut(seq_len)?;
            backend.embedding_lookup(&embed_w, token_ids, &mut hidden)?;
        }

        for (layer_idx, keys) in self.layers.iter().enumerate() {
            let ln1_w = self.weights.tensor_view(&keys.ln1)?;
            let wq = self.weights.tensor_view(&keys.wq)?;
            let wk = self.weights.tensor_view(&keys.wk)?;
            let wv = self.weights.tensor_view(&keys.wv)?;
            let wo = self.weights.tensor_view(&keys.wo)?;
            let ln2_w = self.weights.tensor_view(&keys.ln2)?;
            let w_gate = self.weights.tensor_view(&keys.w_gate)?;
            let w_up = self.weights.tensor_view(&keys.w_up)?;
            let w_down = self.weights.tensor_view(&keys.w_down)?;

            self.run_cached_layer(
                backend,
                layer_idx,
                seq_len,
                start_pos,
                total_kv_len,
                (s_hd, s_q2d, s_kv2d, s_q3d, s_kv3d, s_ff),
                (&ln1_w, &wq, &wk, &wv, &wo, &ln2_w, &w_gate, &w_up, &w_down),
                eps,
                theta,
                kv_cache,
                workspace,
            )?;
            workspace.arena.reset();
        }
        kv_cache.advance(seq_len)?;

        // Project ALL `seq_len` positions through final RMSNorm + LM head
        let final_norm_w = self.weights.tensor_view("model.norm.weight")?;
        let lm_head_w = self.weights.tensor_view(self.lm_head_key)?;
        let mut all_logits =
            TensorBuf::zeros(Shape::new(&[seq_len, self.config.vocab_size])?, self.dtype)?;
        {
            let (arena, hidden) = workspace.split_arena_and_hidden(seq_len)?;
            let mut h_norm = TensorViewMut::from_arena(arena, s_hd, self.dtype)?;
            backend.rmsnorm(&hidden.as_view(), &final_norm_w, eps, &mut h_norm)?;
            backend.matmul(
                &h_norm.as_view(),
                &lm_head_w,
                true,
                &mut all_logits.view_mut(),
            )?;
        }
        workspace.arena.reset();

        let flat = all_logits.to_f32_vec();
        let v = self.config.vocab_size;
        let rows = (0..seq_len)
            .map(|s| flat[s * v..(s + 1) * v].to_vec())
            .collect();
        Ok(rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_cached_layer(
        &self,
        backend: &dyn ComputeBackend,
        layer_idx: usize,
        seq_len: usize,
        start_pos: usize,
        total_kv_len: usize,
        shapes: (Shape, Shape, Shape, Shape, Shape, Shape),
        weights: (
            &TensorView<'_>,
            &TensorView<'_>,
            &TensorView<'_>,
            &TensorView<'_>,
            &TensorView<'_>,
            &TensorView<'_>,
            &TensorView<'_>,
            &TensorView<'_>,
            &TensorView<'_>,
        ),
        eps: f32,
        theta: f32,
        kv_cache: &mut dyn KvCache,
        workspace: &mut DecodeWorkspace,
    ) -> Result<()> {
        let (s_hd, s_q2d, s_kv2d, s_q3d, s_kv3d, s_ff) = shapes;
        let (ln1_w, wq, wk, wv, wo, ln2_w, w_gate, w_up, w_down) = weights;

        // Split-borrow workspace fields cleanly via dedicated method on DecodeWorkspace
        let (arena, mut hidden) = workspace.split_arena_and_hidden(seq_len)?;

        // Pre-attention RMSNorm
        let mut h_norm = TensorViewMut::from_arena(arena, s_hd, self.dtype)?;
        backend.rmsnorm(&hidden.as_view(), ln1_w, eps, &mut h_norm)?;

        // Q, K, V projections
        let mut q2 = TensorViewMut::from_arena(arena, s_q2d, self.dtype)?;
        let mut k2 = TensorViewMut::from_arena(arena, s_kv2d, self.dtype)?;
        let mut v2 = TensorViewMut::from_arena(arena, s_kv2d, self.dtype)?;
        backend.matmul(&h_norm.as_view(), wq, true, &mut q2)?;
        backend.matmul(&h_norm.as_view(), wk, true, &mut k2)?;
        backend.matmul(&h_norm.as_view(), wv, true, &mut v2)?;

        // Reshape to [S, H, D] and apply RoPE at absolute offset `start_pos`!
        let mut q3 = q2.reshape(s_q3d)?;
        let mut k3 = k2.reshape(s_kv3d)?;
        let v3 = v2.reshape(s_kv3d)?;
        backend.rope_inplace(&mut q3, start_pos, theta)?;
        backend.rope_inplace(&mut k3, start_pos, theta)?;

        // Append rotated K and V into KV-cache and attend over full [0..total_kv_len] history!
        kv_cache.append_layer(layer_idx, &k3.as_view(), &v3.as_view())?;
        let (k_full, v_full) = kv_cache.layer_views(layer_idx, total_kv_len)?;

        let mut attn3 = TensorViewMut::from_arena(arena, s_q3d, self.dtype)?;
        backend.causal_attention(&q3.as_view(), &k_full, &v_full, start_pos, &mut attn3)?;
        let attn2 = attn3.reshape(s_q2d)?;

        // Output projection + residual update
        let mut o_proj = TensorViewMut::from_arena(arena, s_hd, self.dtype)?;
        backend.matmul(&attn2.as_view(), wo, true, &mut o_proj)?;
        backend.add_inplace(&mut hidden, &o_proj.as_view())?;

        // Pre-FFN RMSNorm + SwiGLU MLP
        let mut h2_norm = TensorViewMut::from_arena(arena, s_hd, self.dtype)?;
        backend.rmsnorm(&hidden.as_view(), ln2_w, eps, &mut h2_norm)?;

        let mut gate = TensorViewMut::from_arena(arena, s_ff, self.dtype)?;
        let mut up = TensorViewMut::from_arena(arena, s_ff, self.dtype)?;
        let mut act = TensorViewMut::from_arena(arena, s_ff, self.dtype)?;
        let mut down = TensorViewMut::from_arena(arena, s_hd, self.dtype)?;

        backend.matmul(&h2_norm.as_view(), w_gate, true, &mut gate)?;
        backend.matmul(&h2_norm.as_view(), w_up, true, &mut up)?;
        backend.silu_mul(&gate.as_view(), &up.as_view(), &mut act)?;
        backend.matmul(&act.as_view(), w_down, true, &mut down)?;
        backend.add_inplace(&mut hidden, &down.as_view())?;

        Ok(())
    }

    fn project_last_logits(
        &self,
        backend: &dyn ComputeBackend,
        seq_len: usize,
        final_norm_w: &TensorView<'_>,
        lm_head_w: &TensorView<'_>,
        eps: f32,
        workspace: &mut DecodeWorkspace,
    ) -> Result<()> {
        let d = self.config.hidden_size;
        let (arena, last_hidden, mut logits_2d) = workspace.split_for_lm_head(seq_len)?;
        let mut last_norm = TensorViewMut::from_arena(arena, Shape::new(&[1, d])?, self.dtype)?;
        backend.rmsnorm(&last_hidden, final_norm_w, eps, &mut last_norm)?;
        backend.matmul(&last_norm.as_view(), lm_head_w, true, &mut logits_2d)?;
        Ok(())
    }

    /// Execute a full stateless forward pass over `token_ids` (no KV-cache, $O(S^2)$ baseline)
    /// and return `[vocab_size]` logits for the final token position (`token_ids.len() - 1`).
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
        for keys in &self.layers {
            {
                let ln1_w = self.weights.tensor_view(&keys.ln1)?;
                let wq = self.weights.tensor_view(&keys.wq)?;
                let wk = self.weights.tensor_view(&keys.wk)?;
                let wv = self.weights.tensor_view(&keys.wv)?;
                let wo = self.weights.tensor_view(&keys.wo)?;

                let mut h_norm = TensorViewMut::from_arena(arena, s_hd, self.dtype)?;
                backend.rmsnorm(&hidden.view(), &ln1_w, eps, &mut h_norm)?;

                let mut q2 = TensorViewMut::from_arena(arena, s_q2d, self.dtype)?;
                let mut k2 = TensorViewMut::from_arena(arena, s_kv2d, self.dtype)?;
                let mut v2 = TensorViewMut::from_arena(arena, s_kv2d, self.dtype)?;
                backend.matmul(&h_norm.as_view(), &wq, true, &mut q2)?;
                backend.matmul(&h_norm.as_view(), &wk, true, &mut k2)?;
                backend.matmul(&h_norm.as_view(), &wv, true, &mut v2)?;

                let mut q3 = q2.reshape(s_q3d)?;
                let mut k3 = k2.reshape(s_kv3d)?;
                let v3 = v2.reshape(s_kv3d)?;
                backend.rope_inplace(&mut q3, 0, theta)?;
                backend.rope_inplace(&mut k3, 0, theta)?;

                let mut attn3 = TensorViewMut::from_arena(arena, s_q3d, self.dtype)?;
                backend.causal_attention(
                    &q3.as_view(),
                    &k3.as_view(),
                    &v3.as_view(),
                    0,
                    &mut attn3,
                )?;
                let attn2 = attn3.reshape(s_q2d)?;

                let mut o_proj = TensorViewMut::from_arena(arena, s_hd, self.dtype)?;
                backend.matmul(&attn2.as_view(), &wo, true, &mut o_proj)?;
                backend.add_inplace(&mut hidden.view_mut(), &o_proj.as_view())?;

                let ln2_w = self.weights.tensor_view(&keys.ln2)?;
                let w_gate = self.weights.tensor_view(&keys.w_gate)?;
                let w_up = self.weights.tensor_view(&keys.w_up)?;
                let w_down = self.weights.tensor_view(&keys.w_down)?;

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
            arena.reset();
        }

        // 3. Final RMSNorm & LM Head projection on ONLY the last token row
        let row_bytes = d * self.dtype.size_bytes();
        let last_off = (seq_len - 1) * row_bytes;
        let last_hidden_view = TensorView::from_bytes(
            &hidden.as_bytes()[last_off..last_off + row_bytes],
            Shape::new(&[1, d])?,
            self.dtype,
        )?;

        let final_norm_w = self.weights.tensor_view("model.norm.weight")?;
        let lm_head_w = self.weights.tensor_view(self.lm_head_key)?;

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

        let logits_1d = TensorBuf::from_raw_bytes(
            Shape::new(&[self.config.vocab_size])?,
            self.dtype,
            logits_2d.as_bytes(),
        )?;
        Ok(logits_1d)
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

        for keys in &self.layers {
            self.check_shape(&keys.ln1, &[d])?;
            self.check_shape(&keys.wq, &[q_out, d])?;
            self.check_shape(&keys.wk, &[kv_out, d])?;
            self.check_shape(&keys.wv, &[kv_out, d])?;
            self.check_shape(&keys.wo, &[d, q_out])?;
            self.check_shape(&keys.ln2, &[d])?;
            self.check_shape(&keys.w_gate, &[ff, d])?;
            self.check_shape(&keys.w_up, &[ff, d])?;
            self.check_shape(&keys.w_down, &[d, ff])?;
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
