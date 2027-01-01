//! Softmax (3-pass textbook & 2-pass Online Softmax) and SwiGLU (`silu_mul`) activations.
//!
//! ## Why Online Softmax (Milakov & Gimelshein, 2018) Is Essential
//! Standard safe softmax requires **3 passes** over a row $x \in \mathbb{R}^V$:
//! 1. $m = \max_j x_j$
//! 2. $\ell = \sum_j e^{x_j - m}$
//! 3. $y_j = e^{x_j - m} / \ell$
//!
//! **Online Softmax** fuses passes 1 and 2 into a **single streaming scan** by dynamically
//! rescaling the running denominator whenever a new maximum is encountered:
//! $$m_k = \max(m_{k-1}, x_k), \qquad \ell_k = \ell_{k-1} e^{m_{k-1} - m_k} + e^{x_k - m_k}$$
//! This exact recurrence is the mathematical engine of **FlashAttention** (Dao et al., 2022),
//! enabling tiled attention without ever writing an $S \times S$ score matrix to DRAM.

use crate::error::{InferxError, Result};
use crate::ops_ref::{
    ensure_contiguous, ensure_contiguous_mut, ensure_same_dtype, ensure_same_shape,
};
use crate::tensor::{TensorView, TensorViewMut};

/// Numerically stable 3-pass max-subtracted softmax along the trailing dimension.
pub fn softmax_ref(x: &TensorView<'_>, out: &mut TensorViewMut<'_>) -> Result<()> {
    ensure_contiguous(x, "softmax")?;
    ensure_contiguous_mut(out, "softmax")?;
    ensure_same_dtype(x.dtype(), out.dtype(), "softmax")?;
    ensure_same_shape(x.shape(), out.shape(), "softmax")?;

    let cols = x.shape().last_dim();
    if cols == 0 {
        return Err(InferxError::InvalidParameter {
            op: "softmax",
            reason: "trailing softmax dimension cannot be zero",
        });
    }
    let rows = x.numel() / cols;

    for r in 0..rows {
        let base = r * cols;
        // Pass 1: row maximum
        let mut max_val = f32::NEG_INFINITY;
        for c in 0..cols {
            let v = x.read_f32(base + c);
            if v > max_val {
                max_val = v;
            }
        }
        // Pass 2: sum of shifted exponentials
        let mut sum_exp = 0.0_f32;
        for c in 0..cols {
            sum_exp += (x.read_f32(base + c) - max_val).exp();
        }
        let inv_sum = 1.0_f32 / sum_exp;
        // Pass 3: normalize
        for c in 0..cols {
            let prob = (x.read_f32(base + c) - max_val).exp() * inv_sum;
            out.write_f32(base + c, prob);
        }
    }
    Ok(())
}

/// 2-pass streaming online softmax (Milakov & Gimelshein, 2018) along the trailing dimension.
pub fn online_softmax_ref(x: &TensorView<'_>, out: &mut TensorViewMut<'_>) -> Result<()> {
    ensure_contiguous(x, "online_softmax")?;
    ensure_contiguous_mut(out, "online_softmax")?;
    ensure_same_dtype(x.dtype(), out.dtype(), "online_softmax")?;
    ensure_same_shape(x.shape(), out.shape(), "online_softmax")?;

    let cols = x.shape().last_dim();
    if cols == 0 {
        return Err(InferxError::InvalidParameter {
            op: "online_softmax",
            reason: "trailing online_softmax dimension cannot be zero",
        });
    }
    let rows = x.numel() / cols;

    for r in 0..rows {
        let base = r * cols;
        // Pass 1 (Fused max + rescaled normalizer):
        let mut running_max = f32::NEG_INFINITY;
        let mut running_sum = 0.0_f32;

        for c in 0..cols {
            let val = x.read_f32(base + c);
            if val > running_max {
                running_sum = running_sum * (running_max - val).exp() + 1.0_f32;
                running_max = val;
            } else {
                running_sum += (val - running_max).exp();
            }
        }

        let inv_sum = 1.0_f32 / running_sum;
        // Pass 2: normalize
        for c in 0..cols {
            let prob = (x.read_f32(base + c) - running_max).exp() * inv_sum;
            out.write_f32(base + c, prob);
        }
    }
    Ok(())
}

/// SwiGLU gated activation (Shazeer, 2020): `out[i] = silu(gate[i]) * up[i]`.
pub fn silu_mul_ref(
    gate: &TensorView<'_>,
    up: &TensorView<'_>,
    out: &mut TensorViewMut<'_>,
) -> Result<()> {
    ensure_contiguous(gate, "silu_mul")?;
    ensure_contiguous(up, "silu_mul")?;
    ensure_contiguous_mut(out, "silu_mul")?;
    ensure_same_dtype(gate.dtype(), up.dtype(), "silu_mul::up")?;
    ensure_same_dtype(gate.dtype(), out.dtype(), "silu_mul::out")?;
    ensure_same_shape(gate.shape(), up.shape(), "silu_mul::up")?;
    ensure_same_shape(gate.shape(), out.shape(), "silu_mul::out")?;

    let n = gate.numel();
    for i in 0..n {
        let g = gate.read_f32(i);
        let u = up.read_f32(i);
        let silu_g = g / (1.0_f32 + (-g).exp());
        out.write_f32(i, silu_g * u);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;
    use crate::tensor::{Shape, TensorBuf};

    #[test]
    fn test_softmax_vs_online_softmax_extreme_logits() {
        let shape = Shape::new(&[2, 5]).unwrap();
        // Row 0 tests +1000 overflow trap; Row 1 tests -1000 underflow trap!
        let logits = [
            1000.0, 1001.0, 999.0, 950.0, -1000.0, //
            -1000.0, -999.5, -1002.0, -1005.0, -1010.0,
        ];
        let x = TensorBuf::from_f32_slice(shape, DType::F32, &logits).unwrap();
        let mut out_std = TensorBuf::zeros(shape, DType::F32).unwrap();
        let mut out_onl = TensorBuf::zeros(shape, DType::F32).unwrap();

        softmax_ref(&x.view(), &mut out_std.view_mut()).unwrap();
        online_softmax_ref(&x.view(), &mut out_onl.view_mut()).unwrap();

        let v_std = out_std.to_f32_vec();
        let v_onl = out_onl.to_f32_vec();
        for r in 0..2 {
            let row_sum: f32 = v_onl[r * 5..(r + 1) * 5].iter().sum();
            assert!((row_sum - 1.0).abs() < 1e-6);
        }
        for (a, b) in v_std.iter().zip(v_onl.iter()) {
            assert!(a.is_finite() && b.is_finite());
            assert!((a - b).abs() <= 1e-7, "mismatch: {a} vs {b}");
        }
    }
}
