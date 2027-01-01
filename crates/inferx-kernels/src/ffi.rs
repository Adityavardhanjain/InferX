//! Narrow `extern "C"` FFI boundary matching `kernels/include/inferx_kernels.h`.
//!
//! Enforces ADR-0001: C++ kernels never allocate heap memory, never throw exceptions,
//! and operate strictly on Rust-owned aligned buffers.

/// Elements per symmetric quantization block (matches `INFERX_QUANT_BLOCK_SIZE`).
pub const QUANT_BLOCK_SIZE: usize = 32;

/// 36-byte `Q8_0` quantized block (`1.125 bytes/elem`, `3.56x` compression vs. `F32`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ8_0 {
    pub scale: f32,
    pub qs: [i8; QUANT_BLOCK_SIZE],
}

/// 20-byte `Q4_0` quantized block (`0.625 bytes/elem`, `6.40x` compression vs. `F32`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ4_0 {
    pub scale: f32,
    pub qs: [u8; QUANT_BLOCK_SIZE / 2],
}

/// Runtime CPUID SIMD feature flags detected by `inferx_cpu_detect_caps()`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CpuCaps {
    pub has_avx2: u8,
    pub has_fma: u8,
    pub has_f16c: u8,
    pub has_avx_vnni: u8,
    pub hardware_threads: u32,
}

impl CpuCaps {
    #[inline]
    pub const fn avx2(&self) -> bool {
        self.has_avx2 != 0
    }

    #[inline]
    pub const fn fma(&self) -> bool {
        self.has_fma != 0
    }

    #[inline]
    pub const fn f16c(&self) -> bool {
        self.has_f16c != 0
    }

    #[inline]
    pub const fn avx_vnni(&self) -> bool {
        self.has_avx_vnni != 0
    }
}

extern "C" {
    pub fn inferx_cpu_detect_caps() -> CpuCaps;

    pub fn inferx_gemm_f32_nt(
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        m: usize,
        n: usize,
        k: usize,
        num_threads: usize,
    ) -> i32;

    pub fn inferx_gemm_f32_nn(
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        m: usize,
        n: usize,
        k: usize,
        num_threads: usize,
    ) -> i32;

    pub fn inferx_gemm_f16_nt(
        a: *const u16,
        b: *const u16,
        c: *mut u16,
        m: usize,
        n: usize,
        k: usize,
        num_threads: usize,
    ) -> i32;

    pub fn inferx_rmsnorm_f32(
        x: *const f32,
        weight: *const f32,
        out: *mut f32,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> i32;

    pub fn inferx_silu_mul_f32(gate: *const f32, up: *const f32, out: *mut f32, n: usize) -> i32;

    pub fn inferx_causal_attn_f32(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        batch: usize,
        seq_q: usize,
        seq_kv: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        num_threads: usize,
    ) -> i32;

    pub fn inferx_quantize_q8_0(src: *const f32, dst: *mut BlockQ8_0, num_elems: usize) -> i32;
    pub fn inferx_quantize_q4_0(src: *const f32, dst: *mut BlockQ4_0, num_elems: usize) -> i32;

    pub fn inferx_gemv_q8_0_q8_0(
        a_q8: *const BlockQ8_0,
        b_q8: *const BlockQ8_0,
        out: *mut f32,
        n: usize,
        k: usize,
        num_threads: usize,
    ) -> i32;

    pub fn inferx_gemv_q4_0_q8_0(
        a_q8: *const BlockQ8_0,
        b_q4: *const BlockQ4_0,
        out: *mut f32,
        n: usize,
        k: usize,
        num_threads: usize,
    ) -> i32;
}

/// Query runtime CPUID SIMD capabilities of the host processor.
pub fn detect_cpu_caps() -> CpuCaps {
    // SAFETY: `inferx_cpu_detect_caps` is a pure read-only CPUID query with no pointer inputs.
    unsafe { inferx_cpu_detect_caps() }
}
