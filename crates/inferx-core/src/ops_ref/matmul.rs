//! Reference General Matrix Multiplication (`GEMM` / `GEMV`) with cache-aware loop ordering.
//!
//! ## Why `transpose_b` (`C = A * B^T`) is First-Class in LLM Inference
//! PyTorch `nn.Linear(in_features, out_features)` stores weight matrices in row-major
//! `[out_features, in_features]` (`[N, K]`) layout.
//! - If we physically transposed $W$ to `[K, N]` at load time, then during $B=1$ autoregressive
//!   decode ($M = 1$), computing a single output logit would step through $W$ with stride $N$,
//!   touching only 2–4 bytes per 64-byte cache line ($< 6\%$ cache-line utilization!).
//! - Keeping $W$ as `[N, K]` and computing $C = A B^T$ reads both $A[m, 0..K]$ and $B[n, 0..K]$
//!   with **unit stride (`stride = 1`)**, achieving $100\%$ spatial cache-line utilization.
//!
//! For non-transposed $C = A B$ (`b` stored as `[K, N]`), we use `m -> k -> n` loop order with an
//! `f32` row accumulator so the inner loop sweeps `B[k, 0..N]` contiguously (`stride = 1`) rather
//! than thrashing cache lines down columns of `B`.

use crate::error::{InferxError, Result};
use crate::ops_ref::{
    ensure_contiguous, ensure_contiguous_mut, ensure_same_dtype, ensure_same_shape,
};
use crate::tensor::{Shape, TensorView, TensorViewMut};

/// Reference matrix multiplication supporting 2Dx2D, 3Dx2D (linear projection), and 3Dx3D batched GEMM.
pub fn matmul_ref(
    a: &TensorView<'_>,
    b: &TensorView<'_>,
    transpose_b: bool,
    out: &mut TensorViewMut<'_>,
) -> Result<()> {
    ensure_contiguous(a, "matmul")?;
    ensure_contiguous(b, "matmul")?;
    ensure_contiguous_mut(out, "matmul")?;
    ensure_same_dtype(a.dtype(), b.dtype(), "matmul::b")?;
    ensure_same_dtype(a.dtype(), out.dtype(), "matmul::out")?;

    let (batch, m, k_a, b_batched, k_b, n, expected_out) =
        match (a.shape().rank(), b.shape().rank()) {
            (2, 2) => {
                let m = a.shape().dim(0);
                let k_a = a.shape().dim(1);
                let (k_b, n) = if transpose_b {
                    (b.shape().dim(1), b.shape().dim(0))
                } else {
                    (b.shape().dim(0), b.shape().dim(1))
                };
                (1usize, m, k_a, false, k_b, n, Shape::new(&[m, n])?)
            }
            (3, 2) => {
                let batch = a.shape().dim(0);
                let m = a.shape().dim(1);
                let k_a = a.shape().dim(2);
                let (k_b, n) = if transpose_b {
                    (b.shape().dim(1), b.shape().dim(0))
                } else {
                    (b.shape().dim(0), b.shape().dim(1))
                };
                (batch, m, k_a, false, k_b, n, Shape::new(&[batch, m, n])?)
            }
            (3, 3) => {
                let batch = a.shape().dim(0);
                if b.shape().dim(0) != batch {
                    return Err(InferxError::ShapeMismatch {
                        context: "matmul::batch_dim",
                        expected: a.shape(),
                        actual: b.shape(),
                    });
                }
                let m = a.shape().dim(1);
                let k_a = a.shape().dim(2);
                let (k_b, n) = if transpose_b {
                    (b.shape().dim(2), b.shape().dim(1))
                } else {
                    (b.shape().dim(1), b.shape().dim(2))
                };
                (batch, m, k_a, true, k_b, n, Shape::new(&[batch, m, n])?)
            }
            _ => {
                return Err(InferxError::InvalidParameter {
                    op: "matmul",
                    reason: "supported rank combinations are (2,2), (3,2), and (3,3)",
                });
            }
        };

    if k_a != k_b {
        return Err(InferxError::ShapeMismatch {
            context: "matmul::inner_k",
            expected: a.shape(),
            actual: b.shape(),
        });
    }
    ensure_same_shape(expected_out, out.shape(), "matmul::out")?;

    let k = k_a;
    let a_batch_stride = m * k;
    let b_batch_stride = if b_batched { k * n } else { 0 };
    let c_batch_stride = m * n;

    if transpose_b {
        // C[b, i, j] = sum_{p=0..K} A[b, i, p] * B[b, j, p] (both unit-stride along p!)
        for batch_idx in 0..batch {
            let a_base = batch_idx * a_batch_stride;
            let b_base = batch_idx * b_batch_stride;
            let c_base = batch_idx * c_batch_stride;

            for i in 0..m {
                let a_row = a_base + i * k;
                let c_row = c_base + i * n;
                for j in 0..n {
                    let b_row = b_base + j * k;
                    let mut acc = 0.0_f32;
                    for p in 0..k {
                        acc += a.read_f32(a_row + p) * b.read_f32(b_row + p);
                    }
                    out.write_f32(c_row + j, acc);
                }
            }
        }
    } else {
        // C[b, i, j] = sum_{p=0..K} A[b, i, p] * B[b, p, j] using i -> p -> j row accumulation
        // so B[b, p, 0..N] is accessed sequentially (stride 1).
        let mut row_acc = vec![0.0_f32; n];
        for batch_idx in 0..batch {
            let a_base = batch_idx * a_batch_stride;
            let b_base = batch_idx * b_batch_stride;
            let c_base = batch_idx * c_batch_stride;

            for i in 0..m {
                row_acc.fill(0.0);
                let a_row = a_base + i * k;
                for p in 0..k {
                    let a_val = a.read_f32(a_row + p);
                    let b_row = b_base + p * n;
                    for (j, acc_j) in row_acc.iter_mut().enumerate() {
                        *acc_j += a_val * b.read_f32(b_row + j);
                    }
                }
                let c_row = c_base + i * n;
                for (j, &val) in row_acc.iter().enumerate() {
                    out.write_f32(c_row + j, val);
                }
            }
        }
    }

    Ok(())
}
