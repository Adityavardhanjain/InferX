//! Hardware backend abstraction (`ComputeBackend`) and pure-Rust reference implementation.
//!
//! ## Architectural Role
//! Every compute backend in InferX—`CpuRefBackend` (Phase 1 pure-Rust specification),
//! `CpuSimdBackend` (Phase 4 C++20 `AVX2`/`F16C`/`AVX-VNNI`), and `CudaBackend` (Phase 5
//! `.cu` GPU kernels)—implements [`ComputeBackend`].
//!
//! Dispatch happens at coarse operator granularity so a single call amortizes over thousands
//! to millions of FLOPs with zero inner-loop virtual call overhead.

use crate::error::Result;
use crate::ops_ref;
use crate::tensor::{TensorView, TensorViewMut};

/// Coarse-grained operator interface shared across CPU Reference, CPU SIMD, and CUDA backends.
pub trait ComputeBackend: Send + Sync {
    /// Human-readable backend identifier (e.g. `"cpu-ref"`, `"cpu-avx2"`, `"cuda"`).
    fn name(&self) -> &'static str;

    /// Embedding table gather: `out[i, :] = weight[token_ids[i], :]`.
    ///
    /// - `weight`: `[vocab_size, hidden_dim]`
    /// - `out`: `[token_ids.len(), hidden_dim]`
    fn embedding_lookup(
        &self,
        weight: &TensorView<'_>,
        token_ids: &[u32],
        out: &mut TensorViewMut<'_>,
    ) -> Result<()>;

    /// In-place residual stream addition: `a_inout += b` (accumulated in `f32`).
    fn add_inplace(&self, a_inout: &mut TensorViewMut<'_>, b: &TensorView<'_>) -> Result<()>;

    /// Root Mean Square Layer Normalization across the trailing dimension $d$:
    /// $$y_j = \frac{x_j}{\sqrt{\frac{1}{d}\sum_{k=0}^{d-1} x_k^2 + \epsilon}} \cdot w_j$$
    fn rmsnorm(
        &self,
        x: &TensorView<'_>,
        weight: &TensorView<'_>,
        eps: f32,
        out: &mut TensorViewMut<'_>,
    ) -> Result<()>;

    /// General Matrix Multiplication with optional transposed RHS (`transpose_b = true` computes
    /// $C = A B^T$, matching PyTorch `nn.Linear` row-major `[out_features, in_features]` storage).
    ///
    /// Supports:
    /// - 2D $\times$ 2D: `[M, K] x [K, N]` (or `[N, K]^T`) $\to$ `[M, N]`
    /// - 3D $\times$ 2D: `[B, M, K] x [K, N]` (or `[N, K]^T`) $\to$ `[B, M, N]`
    /// - 3D $\times$ 3D: `[B, M, K] x [B, K, N]` (or `[B, N, K]^T`) $\to$ `[B, M, N]`
    fn matmul(
        &self,
        a: &TensorView<'_>,
        b: &TensorView<'_>,
        transpose_b: bool,
        out: &mut TensorViewMut<'_>,
    ) -> Result<()>;

    /// In-place Rotary Position Embedding (RoPE) using the canonical split-half (`rotate_half`)
    /// pairing $(x_i, x_{i + d/2})$ used by HuggingFace Llama / SmolLM2 / Qwen2 models.
    ///
    /// - `x`: `[seq_len, num_heads, head_dim]` or `[batch, seq_len, num_heads, head_dim]`
    /// - `start_pos`: absolute token index of `seq_idx = 0`
    fn rope_inplace(
        &self,
        x: &mut TensorViewMut<'_>,
        start_pos: usize,
        theta_base: f32,
    ) -> Result<()>;

    /// Numerically stable 3-pass max-subtracted softmax along the trailing dimension.
    fn softmax(&self, x: &TensorView<'_>, out: &mut TensorViewMut<'_>) -> Result<()>;

    /// 2-pass streaming online softmax (Milakov & Gimelshein, 2018) along the trailing dimension.
    fn online_softmax(&self, x: &TensorView<'_>, out: &mut TensorViewMut<'_>) -> Result<()>;

    /// SwiGLU elementwise gated activation: `out = silu(gate) * up`, where
    /// $\text{silu}(z) = \frac{z}{1 + e^{-z}}$.
    fn silu_mul(
        &self,
        gate: &TensorView<'_>,
        up: &TensorView<'_>,
        out: &mut TensorViewMut<'_>,
    ) -> Result<()>;

    /// Scaled Dot-Product Causal Attention supporting both Multi-Head ($H_q = H_{kv}$) and
    /// Grouped-Query Attention ($H_q = g \cdot H_{kv}$) without materializing repeated KV heads.
    ///
    /// - `q`: `[seq_q, num_q_heads, head_dim]` or `[batch, seq_q, num_q_heads, head_dim]`
    /// - `k`: `[seq_kv, num_kv_heads, head_dim]` or `[batch, seq_kv, num_kv_heads, head_dim]`
    /// - `v`: `[seq_kv, num_kv_heads, head_dim]` or `[batch, seq_kv, num_kv_heads, head_dim]`
    /// - `start_pos`: absolute sequence position of query index `0` (so query `s_q` attends to
    ///   all keys `0 <= s_k <= start_pos + s_q`).
    fn causal_attention(
        &self,
        q: &TensorView<'_>,
        k: &TensorView<'_>,
        v: &TensorView<'_>,
        start_pos: usize,
        out: &mut TensorViewMut<'_>,
    ) -> Result<()>;
}

/// Auditable, pure-Rust mathematical reference backend (`"cpu-ref"`).
///
/// Prioritizes numerical clarity, strict bounds validation, and `f32` internal accumulation.
/// Serves as the permanent ground-truth baseline against which all SIMD, quantized, and CUDA
/// kernels are verified and benchmarked.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuRefBackend;

impl CpuRefBackend {
    /// Instantiate the reference CPU backend.
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl ComputeBackend for CpuRefBackend {
    #[inline]
    fn name(&self) -> &'static str {
        "cpu-ref"
    }

    fn embedding_lookup(
        &self,
        weight: &TensorView<'_>,
        token_ids: &[u32],
        out: &mut TensorViewMut<'_>,
    ) -> Result<()> {
        ops_ref::norm::embedding_lookup_ref(weight, token_ids, out)
    }

    fn add_inplace(&self, a_inout: &mut TensorViewMut<'_>, b: &TensorView<'_>) -> Result<()> {
        ops_ref::norm::add_inplace_ref(a_inout, b)
    }

    fn rmsnorm(
        &self,
        x: &TensorView<'_>,
        weight: &TensorView<'_>,
        eps: f32,
        out: &mut TensorViewMut<'_>,
    ) -> Result<()> {
        ops_ref::norm::rmsnorm_ref(x, weight, eps, out)
    }

    fn matmul(
        &self,
        a: &TensorView<'_>,
        b: &TensorView<'_>,
        transpose_b: bool,
        out: &mut TensorViewMut<'_>,
    ) -> Result<()> {
        ops_ref::matmul::matmul_ref(a, b, transpose_b, out)
    }

    fn rope_inplace(
        &self,
        x: &mut TensorViewMut<'_>,
        start_pos: usize,
        theta_base: f32,
    ) -> Result<()> {
        ops_ref::rope::rope_inplace_ref(x, start_pos, theta_base)
    }

    fn softmax(&self, x: &TensorView<'_>, out: &mut TensorViewMut<'_>) -> Result<()> {
        ops_ref::activation::softmax_ref(x, out)
    }

    fn online_softmax(&self, x: &TensorView<'_>, out: &mut TensorViewMut<'_>) -> Result<()> {
        ops_ref::activation::online_softmax_ref(x, out)
    }

    fn silu_mul(
        &self,
        gate: &TensorView<'_>,
        up: &TensorView<'_>,
        out: &mut TensorViewMut<'_>,
    ) -> Result<()> {
        ops_ref::activation::silu_mul_ref(gate, up, out)
    }

    fn causal_attention(
        &self,
        q: &TensorView<'_>,
        k: &TensorView<'_>,
        v: &TensorView<'_>,
        start_pos: usize,
        out: &mut TensorViewMut<'_>,
    ) -> Result<()> {
        ops_ref::attention::causal_attention_ref(q, k, v, start_pos, out)
    }
}
