//! Rotary Position Embedding (RoPE — Su et al., 2021).
//!
//! ## Mathematical Formulation & Layout Convention
//! Given a query or key head vector $x \in \mathbb{R}^d$ ($d$ even) at absolute token position $m$,
//! RoPE rotates 2D subspaces by position-dependent angles $m \theta_i$, where
//! $$\theta_i = \theta_{\text{base}}^{-2i / d}, \qquad i \in \{0, 1, \dots, d/2 - 1\}$$
//!
//! **Crucial Implementation Detail (Split-Half vs. Interleaved):**
//! HuggingFace Transformers (`LlamaRotaryEmbedding` / `SmolLM2` / `Qwen2`) stores rotated pairs in
//! **split-half (`rotate_half`) order** $(x_i, x_{i + d/2})$:
//! $$\begin{bmatrix} x'_i \\ x'_{i + d/2} \end{bmatrix} =
//!   \begin{bmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{bmatrix}
//!   \begin{bmatrix} x_i \\ x_{i + d/2} \end{bmatrix}$$
//! Why does this work? Because inner product $q_m^T k_n = \sum_{i=0}^{d/2 - 1} \text{Re}\left((q_i + i q_{i+d/2})(k_i - i k_{i+d/2}) e^{i(m-n)\theta_i}\right)$
//! depends **only on relative token distance $(m - n)$**!

use crate::error::{InferxError, Result};
use crate::ops_ref::ensure_contiguous_mut;
use crate::tensor::TensorViewMut;

/// Apply split-half Rotary Position Embedding in-place over `[seq, heads, head_dim]`
/// or `[batch, seq, heads, head_dim]`.
pub fn rope_inplace_ref(
    x: &mut TensorViewMut<'_>,
    start_pos: usize,
    theta_base: f32,
) -> Result<()> {
    ensure_contiguous_mut(x, "rope_inplace")?;

    if theta_base <= 0.0 || !theta_base.is_finite() {
        return Err(InferxError::InvalidParameter {
            op: "rope_inplace",
            reason: "theta_base must be positive and finite",
        });
    }

    let (batch, seq_len, num_heads, head_dim) = match x.shape().rank() {
        3 => (1usize, x.shape().dim(0), x.shape().dim(1), x.shape().dim(2)),
        4 => (
            x.shape().dim(0),
            x.shape().dim(1),
            x.shape().dim(2),
            x.shape().dim(3),
        ),
        _ => {
            return Err(InferxError::InvalidParameter {
                op: "rope_inplace",
                reason: "x must be rank-3 [seq, heads, head_dim] or rank-4 [batch, seq, heads, head_dim]",
            });
        }
    };

    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(InferxError::InvalidParameter {
            op: "rope_inplace",
            reason: "head_dim must be a positive even integer",
        });
    }

    let half_dim = head_dim / 2;
    // Stack fast-path avoids any heap allocation during decode for all standard head_dims <= 256.
    const STACK_HALF_DIM: usize = 128;
    let mut stack_freq = [0.0_f32; STACK_HALF_DIM];
    let mut heap_freq = if half_dim > STACK_HALF_DIM {
        vec![0.0_f32; half_dim]
    } else {
        Vec::new()
    };
    let inv_freq: &mut [f32] = if half_dim <= STACK_HALF_DIM {
        &mut stack_freq[..half_dim]
    } else {
        &mut heap_freq[..half_dim]
    };
    for (i, slot) in inv_freq.iter_mut().enumerate() {
        *slot = 1.0_f32 / theta_base.powf((2 * i) as f32 / (head_dim as f32));
    }

    let seq_stride = num_heads * head_dim;
    let batch_stride = seq_len * seq_stride;

    for b in 0..batch {
        let b_base = b * batch_stride;
        for s in 0..seq_len {
            let pos = (start_pos + s) as f32;
            let s_base = b_base + s * seq_stride;

            for (i, &freq) in inv_freq.iter().enumerate() {
                let angle = pos * freq;
                let (sin_a, cos_a) = angle.sin_cos();

                for h in 0..num_heads {
                    let h_base = s_base + h * head_dim;
                    let idx0 = h_base + i;
                    let idx1 = h_base + half_dim + i;

                    let x0 = x.read_f32(idx0);
                    let x1 = x.read_f32(idx1);

                    let rot0 = x0 * cos_a - x1 * sin_a;
                    let rot1 = x1 * cos_a + x0 * sin_a;

                    x.write_f32(idx0, rot0);
                    x.write_f32(idx1, rot1);
                }
            }
        }
    }

    Ok(())
}
