//! `inferx-core` — Aligned memory arenas, numerical types, zero-heap tensor views,
//! and pure-Rust reference Transformer kernels.

pub mod alloc;
pub mod backend;
pub mod dtype;
pub mod error;
pub mod fixture;
pub mod ops_ref;
pub mod tensor;

pub use alloc::{AlignedBuffer, BumpArena, CACHE_LINE_BYTES};
pub use backend::{ComputeBackend, CpuRefBackend};
pub use dtype::{DType, BF16, F16};
pub use error::{InferxError, Result};
pub use tensor::{Shape, Strides, TensorBuf, TensorView, TensorViewMut, MAX_RANK};
