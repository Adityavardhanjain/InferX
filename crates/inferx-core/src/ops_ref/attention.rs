//! Scaled Dot-Product Causal Attention with Grouped-Query Attention (GQA) & Online Softmax.
//!
//! ## Mathematical Specification
//! For query head $h_q \in [0, H_q)$ mapped to KV head $h_{kv} = \lfloor h_q / g \rfloor$
//! (where group size $g = H_q / H_{kv}$, Ainslie et al., 2023), and query token $s_q \in [0, S_q)$
//! at absolute sequence position $p_q = \text{start\_pos} + s_q$:
//! $$\text{Attn}(q_{s_q, h_q}, K_{0..=p_q, h_{kv}}, V_{0..=p_q, h_{kv}}) =
//!   \sum_{s_k = 0}^{p_q} \frac{\exp(s_{s_k} - m)}{\sum_{j=0}^{p_q} \exp(s_j - m)} \, v_{s_k, h_{kv}},
//!   \qquad s_{s_k} = \frac{q_{s_q, h_q} \cdot k_{s_k, h_{kv}}}{\sqrt{d_k}}$$
//!
//! ## Memory Efficiency (Zero Score-Matrix Materialization)
//! Naive attention allocates an $[H_q, S_q, S_{kv}]$ temporary matrix ($\approx 512\text{ MiB}$ at
//! $S = 4096, H_q = 32$). Instead, even in our reference kernel we fuse the softmax normalizer
//! and value weighted sum in a **single streaming pass** over $s_k \in [0, p_q]$:
//! $$m' = \max(m, s_{s_k}), \quad \alpha = e^{m - m'}, \quad \beta = e^{s_{s_k} - m'}$$
//! $$\ell \leftarrow \alpha \ell + \beta, \qquad \vec{o} \leftarrow \alpha \vec{o} + \beta \vec{v}_{s_k}$$
//! requiring $O(d_k)$ stack registers and **zero heap allocations** for typical `head_dim <= 256`.

use crate::error::{InferxError, Result};
use crate::ops_ref::{
    ensure_contiguous, ensure_contiguous_mut, ensure_same_dtype, ensure_same_shape,
};
use crate::tensor::{TensorView, TensorViewMut};

/// Stack fast-path capacity for `head_dim` (covers 64, 80, 96, 128, 256 with zero heap allocs).
const STACK_HEAD_DIM: usize = 256;

/// Reference causal MHA / GQA attention over 3D `[seq, heads, head_dim]`
/// or 4D `[batch, seq, heads, head_dim]` tensors.
pub fn causal_attention_ref(
    q: &TensorView<'_>,
    k: &TensorView<'_>,
    v: &TensorView<'_>,
    start_pos: usize,
    out: &mut TensorViewMut<'_>,
) -> Result<()> {
    ensure_contiguous(q, "causal_attention::q")?;
    ensure_contiguous(k, "causal_attention::k")?;
    ensure_contiguous(v, "causal_attention::v")?;
    ensure_contiguous_mut(out, "causal_attention::out")?;

    ensure_same_dtype(q.dtype(), k.dtype(), "causal_attention::k")?;
    ensure_same_dtype(q.dtype(), v.dtype(), "causal_attention::v")?;
    ensure_same_dtype(q.dtype(), out.dtype(), "causal_attention::out")?;
    ensure_same_shape(q.shape(), out.shape(), "causal_attention::out")?;
    ensure_same_shape(k.shape(), v.shape(), "causal_attention::kv")?;

    let (batch, seq_q, num_q_heads, head_dim, seq_kv, num_kv_heads) = match (
        q.shape().rank(),
        k.shape().rank(),
    ) {
        (3, 3) => (
            1usize,
            q.shape().dim(0),
            q.shape().dim(1),
            q.shape().dim(2),
            k.shape().dim(0),
            k.shape().dim(1),
        ),
        (4, 4) => {
            if q.shape().dim(0) != k.shape().dim(0) {
                return Err(InferxError::ShapeMismatch {
                    context: "causal_attention::batch",
                    expected: q.shape(),
                    actual: k.shape(),
                });
            }
            (
                q.shape().dim(0),
                q.shape().dim(1),
                q.shape().dim(2),
                q.shape().dim(3),
                k.shape().dim(1),
                k.shape().dim(2),
            )
        }
        _ => {
            return Err(InferxError::InvalidParameter {
                    op: "causal_attention",
                    reason: "q, k, v must all be rank-3 [seq, heads, head_dim] or rank-4 [batch, seq, heads, head_dim]",
                });
        }
    };

    if k.shape().last_dim() != head_dim {
        return Err(InferxError::ShapeMismatch {
            context: "causal_attention::head_dim",
            expected: q.shape(),
            actual: k.shape(),
        });
    }

    if head_dim == 0 || num_q_heads == 0 || num_kv_heads == 0 {
        return Err(InferxError::InvalidParameter {
            op: "causal_attention",
            reason: "num_heads and head_dim must be non-zero",
        });
    }

    if num_q_heads % num_kv_heads != 0 {
        return Err(InferxError::InvalidParameter {
            op: "causal_attention",
            reason: "num_q_heads must be an integer multiple of num_kv_heads for GQA",
        });
    }

    if seq_q > 0 && start_pos + seq_q > seq_kv {
        return Err(InferxError::InvalidParameter {
            op: "causal_attention",
            reason: "causal horizon (start_pos + seq_q) exceeds available seq_kv",
        });
    }

    let kv_group_size = num_q_heads / num_kv_heads;
    let scale = 1.0_f32 / (head_dim as f32).sqrt();

    let q_seq_stride = num_q_heads * head_dim;
    let q_batch_stride = seq_q * q_seq_stride;
    let kv_seq_stride = num_kv_heads * head_dim;
    let kv_batch_stride = seq_kv * kv_seq_stride;

    let mut stack_acc = [0.0_f32; STACK_HEAD_DIM];
    let mut heap_acc = if head_dim > STACK_HEAD_DIM {
        vec![0.0_f32; head_dim]
    } else {
        Vec::new()
    };

    for b in 0..batch {
        let q_b = b * q_batch_stride;
        let kv_b = b * kv_batch_stride;

        for s_q in 0..seq_q {
            let max_kv_idx = start_pos + s_q; // inclusive causal limit
            let q_s = q_b + s_q * q_seq_stride;

            for h_q in 0..num_q_heads {
                let h_kv = h_q / kv_group_size;
                let q_off = q_s + h_q * head_dim;

                let acc: &mut [f32] = if head_dim <= STACK_HEAD_DIM {
                    &mut stack_acc[..head_dim]
                } else {
                    &mut heap_acc[..head_dim]
                };
                acc.fill(0.0);

                let mut running_max = f32::NEG_INFINITY;
                let mut running_sum = 0.0_f32;

                for s_k in 0..=max_kv_idx {
                    let kv_off = kv_b + s_k * kv_seq_stride + h_kv * head_dim;

                    let mut dot = 0.0_f32;
                    for d in 0..head_dim {
                        dot += q.read_f32(q_off + d) * k.read_f32(kv_off + d);
                    }
                    let score = dot * scale;

                    if score > running_max {
                        let alpha = (running_max - score).exp();
                        running_sum = running_sum * alpha + 1.0_f32;
                        for (d, out_d) in acc.iter_mut().enumerate() {
                            *out_d = (*out_d) * alpha + v.read_f32(kv_off + d);
                        }
                        running_max = score;
                    } else {
                        let beta = (score - running_max).exp();
                        running_sum += beta;
                        for (d, out_d) in acc.iter_mut().enumerate() {
                            *out_d += beta * v.read_f32(kv_off + d);
                        }
                    }
                }

                let inv_sum = 1.0_f32 / running_sum;
                for (d, &val) in acc.iter().enumerate() {
                    out.write_f32(q_off + d, val * inv_sum);
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;
    use crate::tensor::{Shape, TensorBuf};

    /// Explicit O(S^2) score-matrix reference to prove online streaming attention is exact.
    #[allow(clippy::too_many_arguments)]
    fn materialized_gqa_attention(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq_q: usize,
        h_q: usize,
        h_kv: usize,
        d: usize,
        start_pos: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; seq_q * h_q * d];
        let g = h_q / h_kv;
        let scale = 1.0 / (d as f32).sqrt();
        for sq in 0..seq_q {
            let limit = start_pos + sq;
            for hq in 0..h_q {
                let hkv = hq / g;
                let mut scores = Vec::with_capacity(limit + 1);
                for sk in 0..=limit {
                    let mut dot = 0.0_f32;
                    for i in 0..d {
                        dot += q[(sq * h_q + hq) * d + i] * k[(sk * h_kv + hkv) * d + i];
                    }
                    scores.push(dot * scale);
                }
                let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|&s| (s - m).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for i in 0..d {
                    let mut acc = 0.0_f32;
                    for (sk, &w) in exps.iter().enumerate() {
                        acc += (w / sum) * v[(sk * h_kv + hkv) * d + i];
                    }
                    out[(sq * h_q + hq) * d + i] = acc;
                }
            }
        }
        out
    }

    #[test]
    fn test_online_gqa_matches_materialized_attention() {
        let (seq_q, seq_kv, h_q, h_kv, d, start_pos) = (4, 10, 8, 2, 16, 6);
        let q_vals: Vec<f32> = (0..seq_q * h_q * d)
            .map(|i| ((i * 17 + 3) % 29) as f32 * 0.1 - 1.4)
            .collect();
        let k_vals: Vec<f32> = (0..seq_kv * h_kv * d)
            .map(|i| ((i * 13 + 7) % 31) as f32 * 0.1 - 1.5)
            .collect();
        let v_vals: Vec<f32> = (0..seq_kv * h_kv * d)
            .map(|i| ((i * 19 + 5) % 23) as f32 * 0.1 - 1.1)
            .collect();

        let q_shape = Shape::new(&[seq_q, h_q, d]).unwrap();
        let kv_shape = Shape::new(&[seq_kv, h_kv, d]).unwrap();
        let q_t = TensorBuf::from_f32_slice(q_shape, DType::F32, &q_vals).unwrap();
        let k_t = TensorBuf::from_f32_slice(kv_shape, DType::F32, &k_vals).unwrap();
        let v_t = TensorBuf::from_f32_slice(kv_shape, DType::F32, &v_vals).unwrap();
        let mut out_t = TensorBuf::zeros(q_shape, DType::F32).unwrap();

        causal_attention_ref(
            &q_t.view(),
            &k_t.view(),
            &v_t.view(),
            start_pos,
            &mut out_t.view_mut(),
        )
        .unwrap();

        let expected =
            materialized_gqa_attention(&q_vals, &k_vals, &v_vals, seq_q, h_q, h_kv, d, start_pos);
        for (got, exp) in out_t.to_f32_vec().iter().zip(expected.iter()) {
            assert!((got - exp).abs() <= 1e-6, "got {got} vs expected {exp}");
        }
    }
}
