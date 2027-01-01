//! `CpuSimdBackend` — High-performance C++20 SIMD (`AVX2` + `FMA` + `F16C`) implementation
//! of [`ComputeBackend`], falling back seamlessly to [`CpuRefBackend`] for unaccelerated dtypes.

use inferx_core::{
    ComputeBackend, CpuRefBackend, DType, InferxError, Result, TensorView, TensorViewMut,
};

use crate::ffi;

/// Multi-threaded C++20 SIMD compute backend with runtime CPUID dispatch.
#[derive(Debug, Clone, Copy)]
pub struct CpuSimdBackend {
    num_threads: usize,
    fallback: CpuRefBackend,
}

impl CpuSimdBackend {
    /// Create a SIMD backend using all detected hardware threads (`num_threads = 0` = auto).
    pub fn new() -> Self {
        Self {
            num_threads: 0,
            fallback: CpuRefBackend::new(),
        }
    }

    /// Create a SIMD backend pinned to an explicit thread count (`1` = single-threaded).
    pub const fn with_threads(num_threads: usize) -> Self {
        Self {
            num_threads,
            fallback: CpuRefBackend::new(),
        }
    }

    /// Configured thread count (`0` means auto-detect hardware concurrency).
    #[inline]
    pub const fn num_threads(&self) -> usize {
        self.num_threads
    }
}

impl Default for CpuSimdBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl ComputeBackend for CpuSimdBackend {
    #[inline]
    fn name(&self) -> &'static str {
        "cpu-simd"
    }

    fn embedding_lookup(
        &self,
        weight: &TensorView<'_>,
        token_ids: &[u32],
        out: &mut TensorViewMut<'_>,
    ) -> Result<()> {
        // Memory-copy gather is already optimal via Rust slice `copy_from_slice` (`memcpy`).
        self.fallback.embedding_lookup(weight, token_ids, out)
    }

    fn add_inplace(&self, a_inout: &mut TensorViewMut<'_>, b: &TensorView<'_>) -> Result<()> {
        self.fallback.add_inplace(a_inout, b)
    }

    fn rmsnorm(
        &self,
        x: &TensorView<'_>,
        weight: &TensorView<'_>,
        eps: f32,
        out: &mut TensorViewMut<'_>,
    ) -> Result<()> {
        if x.dtype() == DType::F32
            && weight.dtype() == DType::F32
            && out.dtype() == DType::F32
            && x.is_contiguous()
            && weight.is_contiguous()
            && out.is_contiguous()
            && x.shape() == out.shape()
            && weight.shape().rank() == 1
            && weight.shape().dim(0) == x.shape().last_dim()
            && eps >= 0.0
            && eps.is_finite()
        {
            let d = x.shape().last_dim();
            let rows = x.numel() / d;
            // SAFETY: Shapes, contiguity, and F32 byte alignment are validated by `TensorView`;
            // `x` and `out` each hold at least `rows * d` `f32` elements and `weight` holds `d`.
            let rc = unsafe {
                ffi::inferx_rmsnorm_f32(
                    x.as_bytes().as_ptr().cast::<f32>(),
                    weight.as_bytes().as_ptr().cast::<f32>(),
                    out.as_bytes_mut().as_mut_ptr().cast::<f32>(),
                    rows,
                    d,
                    eps,
                )
            };
            if rc == 0 {
                return Ok(());
            }
        }
        self.fallback.rmsnorm(x, weight, eps, out)
    }

    fn matmul(
        &self,
        a: &TensorView<'_>,
        b: &TensorView<'_>,
        transpose_b: bool,
        out: &mut TensorViewMut<'_>,
    ) -> Result<()> {
        if !a.is_contiguous() || !b.is_contiguous() || !out.is_contiguous() {
            return self.fallback.matmul(a, b, transpose_b, out);
        }
        if a.dtype() != b.dtype() || a.dtype() != out.dtype() {
            return self.fallback.matmul(a, b, transpose_b, out);
        }

        // Fast paths for 2Dx2D and 3Dx2D (batched linear projection = flattened `[B*M, K]`)
        let dims = match (a.shape().rank(), b.shape().rank(), out.shape().rank()) {
            (2, 2, 2) => {
                let m = a.shape().dim(0);
                let k_a = a.shape().dim(1);
                let (k_b, n) = if transpose_b {
                    (b.shape().dim(1), b.shape().dim(0))
                } else {
                    (b.shape().dim(0), b.shape().dim(1))
                };
                if k_a == k_b && out.shape().dim(0) == m && out.shape().dim(1) == n {
                    Some((m, n, k_a))
                } else {
                    None
                }
            }
            (3, 2, 3) => {
                let batch = a.shape().dim(0);
                let m_each = a.shape().dim(1);
                let k_a = a.shape().dim(2);
                let (k_b, n) = if transpose_b {
                    (b.shape().dim(1), b.shape().dim(0))
                } else {
                    (b.shape().dim(0), b.shape().dim(1))
                };
                if k_a == k_b
                    && out.shape().dim(0) == batch
                    && out.shape().dim(1) == m_each
                    && out.shape().dim(2) == n
                {
                    Some((batch * m_each, n, k_a))
                } else {
                    None
                }
            }
            _ => None,
        };

        if let Some((m, n, k)) = dims {
            match (a.dtype(), transpose_b) {
                (DType::F32, true) => {
                    // SAFETY: Verified contiguous F32 buffers with exact `[m, k]`, `[n, k]`, `[m, n]` sizes.
                    let rc = unsafe {
                        ffi::inferx_gemm_f32_nt(
                            a.as_bytes().as_ptr().cast::<f32>(),
                            b.as_bytes().as_ptr().cast::<f32>(),
                            out.as_bytes_mut().as_mut_ptr().cast::<f32>(),
                            m,
                            n,
                            k,
                            self.num_threads,
                        )
                    };
                    if rc == 0 {
                        return Ok(());
                    }
                }
                (DType::F32, false) => {
                    // SAFETY: Verified contiguous F32 buffers with exact `[m, k]`, `[k, n]`, `[m, n]` sizes.
                    let rc = unsafe {
                        ffi::inferx_gemm_f32_nn(
                            a.as_bytes().as_ptr().cast::<f32>(),
                            b.as_bytes().as_ptr().cast::<f32>(),
                            out.as_bytes_mut().as_mut_ptr().cast::<f32>(),
                            m,
                            n,
                            k,
                            self.num_threads,
                        )
                    };
                    if rc == 0 {
                        return Ok(());
                    }
                }
                (DType::F16, true) => {
                    // SAFETY: Verified contiguous F16 (`u16`) buffers with exact `[m, k]`, `[n, k]`, `[m, n]` sizes.
                    let rc = unsafe {
                        ffi::inferx_gemm_f16_nt(
                            a.as_bytes().as_ptr().cast::<u16>(),
                            b.as_bytes().as_ptr().cast::<u16>(),
                            out.as_bytes_mut().as_mut_ptr().cast::<u16>(),
                            m,
                            n,
                            k,
                            self.num_threads,
                        )
                    };
                    if rc == 0 {
                        return Ok(());
                    }
                }
                _ => {}
            }
        }

        self.fallback.matmul(a, b, transpose_b, out)
    }

    fn rope_inplace(
        &self,
        x: &mut TensorViewMut<'_>,
        start_pos: usize,
        theta_base: f32,
    ) -> Result<()> {
        self.fallback.rope_inplace(x, start_pos, theta_base)
    }

    fn softmax(&self, x: &TensorView<'_>, out: &mut TensorViewMut<'_>) -> Result<()> {
        self.fallback.softmax(x, out)
    }

    fn online_softmax(&self, x: &TensorView<'_>, out: &mut TensorViewMut<'_>) -> Result<()> {
        self.fallback.online_softmax(x, out)
    }

    fn silu_mul(
        &self,
        gate: &TensorView<'_>,
        up: &TensorView<'_>,
        out: &mut TensorViewMut<'_>,
    ) -> Result<()> {
        if gate.dtype() == DType::F32
            && up.dtype() == DType::F32
            && out.dtype() == DType::F32
            && gate.is_contiguous()
            && up.is_contiguous()
            && out.is_contiguous()
            && gate.shape() == up.shape()
            && gate.shape() == out.shape()
        {
            // SAFETY: Validated contiguous F32 views of identical `numel()`.
            let rc = unsafe {
                ffi::inferx_silu_mul_f32(
                    gate.as_bytes().as_ptr().cast::<f32>(),
                    up.as_bytes().as_ptr().cast::<f32>(),
                    out.as_bytes_mut().as_mut_ptr().cast::<f32>(),
                    gate.numel(),
                )
            };
            if rc == 0 {
                return Ok(());
            }
        }
        self.fallback.silu_mul(gate, up, out)
    }

    fn causal_attention(
        &self,
        q: &TensorView<'_>,
        k: &TensorView<'_>,
        v: &TensorView<'_>,
        start_pos: usize,
        out: &mut TensorViewMut<'_>,
    ) -> Result<()> {
        if q.dtype() == DType::F32
            && k.dtype() == DType::F32
            && v.dtype() == DType::F32
            && out.dtype() == DType::F32
            && q.is_contiguous()
            && k.is_contiguous()
            && v.is_contiguous()
            && out.is_contiguous()
            && q.shape() == out.shape()
            && k.shape() == v.shape()
        {
            let dims = match (q.shape().rank(), k.shape().rank()) {
                (3, 3) => Some((
                    1usize,
                    q.shape().dim(0),
                    q.shape().dim(1),
                    q.shape().dim(2),
                    k.shape().dim(0),
                    k.shape().dim(1),
                    k.shape().dim(2),
                )),
                (4, 4) if q.shape().dim(0) == k.shape().dim(0) => Some((
                    q.shape().dim(0),
                    q.shape().dim(1),
                    q.shape().dim(2),
                    q.shape().dim(3),
                    k.shape().dim(1),
                    k.shape().dim(2),
                    k.shape().dim(3),
                )),
                _ => None,
            };

            if let Some((batch, sq, hq, hd, skv, hkv, hd_k)) = dims {
                if hd == hd_k
                    && hd > 0
                    && hd <= 256
                    && hkv > 0
                    && hq % hkv == 0
                    && (sq == 0 || start_pos + sq <= skv)
                {
                    // SAFETY: All 4 F32 buffers are contiguous, naturally aligned, and exact-sized
                    // for `[batch, seq_q, hq, hd]` / `[batch, seq_kv, hkv, hd]`.
                    let rc = unsafe {
                        ffi::inferx_causal_attn_f32(
                            q.as_bytes().as_ptr().cast::<f32>(),
                            k.as_bytes().as_ptr().cast::<f32>(),
                            v.as_bytes().as_ptr().cast::<f32>(),
                            out.as_bytes_mut().as_mut_ptr().cast::<f32>(),
                            batch,
                            sq,
                            skv,
                            hq,
                            hkv,
                            hd,
                            start_pos,
                            self.num_threads,
                        )
                    };
                    if rc == 0 {
                        return Ok(());
                    }
                    return Err(InferxError::InvalidParameter {
                        op: "causal_attention",
                        reason: "C++ SIMD attention kernel returned error",
                    });
                }
            }
        }
        self.fallback.causal_attention(q, k, v, start_pos, out)
    }
}
