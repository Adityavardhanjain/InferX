//! `inferx-kernels` — Stateless C++20 SIMD (`AVX2`/`FMA`/`F16C`/`AVX-VNNI`) compute backend
//! and symmetric block quantization (`Q8_0`, `Q4_0`) for InferX.

pub mod cpu_simd;
pub mod cuda;
pub mod ffi;
pub mod quant;

pub use cpu_simd::CpuSimdBackend;
pub use cuda::cuda_feature_enabled;
pub use ffi::{detect_cpu_caps, BlockQ4_0, BlockQ8_0, CpuCaps, QUANT_BLOCK_SIZE};
pub use quant::{quantize_vector_q8, QuantizedMatrixQ4, QuantizedMatrixQ8};
