//! Structured error model for `inferx-core`.
//!
//! Every invariant violation—misaligned memory, arena exhaustion, rank bounds,
//! shape mismatches, or non-contiguous layout—surfaces cleanly without panicking.

use std::fmt;

use crate::dtype::DType;
use crate::tensor::Shape;

/// Canonical result alias across `inferx-core`.
pub type Result<T> = std::result::Result<T, InferxError>;

/// Exhaustive error taxonomy for tensor allocation, view validation, and operator execution.
#[derive(Debug)]
#[non_exhaustive]
pub enum InferxError {
    /// Requested alignment is zero or not a power of two.
    InvalidAlignment { align: usize },
    /// OS allocator failed or `Layout::from_size_align` overflowed `isize::MAX`.
    AllocationFailed { size_bytes: usize, align: usize },
    /// Linear bump arena lacks capacity for the requested 64B-aligned slice.
    ArenaOutOfMemory {
        requested: usize,
        remaining: usize,
        capacity: usize,
    },
    /// Tensor rank falls outside the supported `1..=4` range.
    InvalidRank { rank: usize },
    /// Tensor shape dimensions overflow `usize` when multiplied.
    ShapeOverflow,
    /// Underlying byte slice is shorter than `numel * dtype.size_bytes()`.
    BufferTooSmall {
        expected_bytes: usize,
        actual_bytes: usize,
    },
    /// Byte slice length or pointer alignment violates `DType` requirements.
    MisalignedBuffer {
        required_align: usize,
        actual_addr: usize,
    },
    /// Operator received incompatible tensor shapes.
    ShapeMismatch {
        context: &'static str,
        expected: Shape,
        actual: Shape,
    },
    /// Operator received mismatched tensor dtypes where homogeneity is required.
    DTypeMismatch {
        context: &'static str,
        expected: DType,
        actual: DType,
    },
    /// Operator does not support the given dtype.
    UnsupportedDType { op: &'static str, dtype: DType },
    /// Operator requires C-contiguous row-major layout.
    NonContiguous { op: &'static str },
    /// Domain-specific hyperparameter or index is out of bounds.
    InvalidParameter {
        op: &'static str,
        reason: &'static str,
    },
    /// I/O error while reading or writing binary tensor fixtures/reports.
    Io(std::io::Error),
}

impl fmt::Display for InferxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAlignment { align } => {
                write!(
                    f,
                    "invalid alignment {align}: must be a non-zero power of two"
                )
            }
            Self::AllocationFailed { size_bytes, align } => {
                write!(
                    f,
                    "memory allocation failed for {size_bytes} bytes (align={align})"
                )
            }
            Self::ArenaOutOfMemory {
                requested,
                remaining,
                capacity,
            } => {
                write!(
                    f,
                    "bump arena exhausted: requested {requested}B, remaining {remaining}B of {capacity}B capacity"
                )
            }
            Self::InvalidRank { rank } => {
                write!(f, "invalid tensor rank {rank}: InferX supports ranks 1..=4")
            }
            Self::ShapeOverflow => write!(f, "tensor dimension product overflowed usize"),
            Self::BufferTooSmall {
                expected_bytes,
                actual_bytes,
            } => {
                write!(
                    f,
                    "buffer too small: expected at least {expected_bytes} bytes, got {actual_bytes} bytes"
                )
            }
            Self::MisalignedBuffer {
                required_align,
                actual_addr,
            } => {
                write!(
                    f,
                    "buffer pointer 0x{actual_addr:x} is not aligned to {required_align} bytes"
                )
            }
            Self::ShapeMismatch {
                context,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "shape mismatch in {context}: expected {expected}, got {actual}"
                )
            }
            Self::DTypeMismatch {
                context,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "dtype mismatch in {context}: expected {expected}, got {actual}"
                )
            }
            Self::UnsupportedDType { op, dtype } => {
                write!(f, "operator '{op}' does not support dtype {dtype}")
            }
            Self::NonContiguous { op } => {
                write!(
                    f,
                    "operator '{op}' requires contiguous row-major tensor input"
                )
            }
            Self::InvalidParameter { op, reason } => {
                write!(f, "invalid parameter in '{op}': {reason}")
            }
            Self::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl std::error::Error for InferxError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for InferxError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}
