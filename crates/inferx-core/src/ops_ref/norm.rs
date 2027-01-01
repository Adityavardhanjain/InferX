//! Embedding lookup, residual addition, and Root Mean Square Layer Normalization (RMSNorm).
//!
//! ## Mathematical Specification — RMSNorm (Zhang & Sennrich, 2019)
//! Modern decoder-only LLMs (Llama, Qwen, SmolLM2, Mistral) replace LayerNorm with **RMSNorm**,
//! dropping mean-centering to eliminate one reduction pass over hidden states:
//! $$\text{RMS}(x) = \sqrt{\frac{1}{d} \sum_{j=0}^{d-1} x_j^2 + \epsilon}, \qquad y_j = \frac{x_j}{\text{RMS}(x)} \cdot w_j$$
//! Variance accumulation $\sum x_j^2$ MUST run in `f32`; accumulating squares of 4096 activations
//! in `F16` easily overflows `65504.0`.

use crate::error::{InferxError, Result};
use crate::ops_ref::{
    ensure_contiguous, ensure_contiguous_mut, ensure_same_dtype, ensure_same_shape,
};
use crate::tensor::{Shape, TensorView, TensorViewMut};

/// Reference token embedding gather (`out[i, :] = weight[token_ids[i], :]`).
pub fn embedding_lookup_ref(
    weight: &TensorView<'_>,
    token_ids: &[u32],
    out: &mut TensorViewMut<'_>,
) -> Result<()> {
    ensure_contiguous(weight, "embedding_lookup")?;
    ensure_contiguous_mut(out, "embedding_lookup")?;
    ensure_same_dtype(weight.dtype(), out.dtype(), "embedding_lookup")?;

    if weight.shape().rank() != 2 {
        return Err(InferxError::InvalidParameter {
            op: "embedding_lookup",
            reason: "embedding weight must be rank-2 [vocab_size, hidden_dim]",
        });
    }
    let vocab_size = weight.shape().dim(0);
    let hidden_dim = weight.shape().dim(1);
    let expected_out = Shape::new(&[token_ids.len(), hidden_dim])?;
    ensure_same_shape(expected_out, out.shape(), "embedding_lookup::out")?;

    let elem_bytes = weight.dtype().size_bytes();
    let row_bytes = hidden_dim * elem_bytes;
    let src_bytes = weight.as_bytes();
    let dst_bytes = out.as_bytes_mut();

    for (row_idx, &tok) in token_ids.iter().enumerate() {
        let tok_usize = tok as usize;
        if tok_usize >= vocab_size {
            return Err(InferxError::InvalidParameter {
                op: "embedding_lookup",
                reason: "token_id exceeds embedding vocab_size",
            });
        }
        let src_off = tok_usize * row_bytes;
        let dst_off = row_idx * row_bytes;
        dst_bytes[dst_off..dst_off + row_bytes]
            .copy_from_slice(&src_bytes[src_off..src_off + row_bytes]);
    }
    Ok(())
}

/// Reference in-place residual addition: `a_inout += b` (accumulated in `f32`).
pub fn add_inplace_ref(a_inout: &mut TensorViewMut<'_>, b: &TensorView<'_>) -> Result<()> {
    ensure_contiguous_mut(a_inout, "add_inplace")?;
    ensure_contiguous(b, "add_inplace")?;
    ensure_same_dtype(a_inout.dtype(), b.dtype(), "add_inplace")?;
    ensure_same_shape(a_inout.shape(), b.shape(), "add_inplace")?;

    let n = a_inout.numel();
    for i in 0..n {
        let sum = a_inout.read_f32(i) + b.read_f32(i);
        a_inout.write_f32(i, sum);
    }
    Ok(())
}

/// Reference RMSNorm across the trailing axis `d = x.shape().last_dim()`.
pub fn rmsnorm_ref(
    x: &TensorView<'_>,
    weight: &TensorView<'_>,
    eps: f32,
    out: &mut TensorViewMut<'_>,
) -> Result<()> {
    ensure_contiguous(x, "rmsnorm")?;
    ensure_contiguous(weight, "rmsnorm")?;
    ensure_contiguous_mut(out, "rmsnorm")?;
    ensure_same_dtype(x.dtype(), out.dtype(), "rmsnorm::out")?;
    ensure_same_shape(x.shape(), out.shape(), "rmsnorm::out")?;

    if eps < 0.0 || !eps.is_finite() {
        return Err(InferxError::InvalidParameter {
            op: "rmsnorm",
            reason: "eps must be finite and non-negative",
        });
    }

    let hidden_dim = x.shape().last_dim();
    if hidden_dim == 0 {
        return Err(InferxError::InvalidParameter {
            op: "rmsnorm",
            reason: "trailing normalization dimension cannot be zero",
        });
    }
    let expected_w = Shape::new(&[hidden_dim])?;
    ensure_same_shape(expected_w, weight.shape(), "rmsnorm::weight")?;

    let num_rows = x.numel() / hidden_dim;
    let inv_d = 1.0_f32 / (hidden_dim as f32);

    for row in 0..num_rows {
        let base = row * hidden_dim;
        let mut sum_sq = 0.0_f32;
        for col in 0..hidden_dim {
            let v = x.read_f32(base + col);
            sum_sq += v * v;
        }
        let inv_rms = 1.0_f32 / (sum_sq * inv_d + eps).sqrt();
        for col in 0..hidden_dim {
            let v = x.read_f32(base + col);
            let w = weight.read_f32(col);
            out.write_f32(base + col, (v * inv_rms) * w);
        }
    }
    Ok(())
}
