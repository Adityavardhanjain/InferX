//! Pure-Rust mathematical reference implementations (`CpuRefBackend`).
//!
//! Every kernel in this module is written for **auditability and numerical accuracy**:
//! - All reductions, dot products, exponentials, and normalizations accumulate in `f32`
//!   regardless of whether storage tensors are `F32`, `F16`, or `BF16`.
//! - Every shape, rank, contiguity, and dtype precondition is checked upfront before
//!   touching element buffers.

pub mod activation;
pub mod attention;
pub mod matmul;
pub mod norm;
pub mod rope;

use crate::dtype::DType;
use crate::error::{InferxError, Result};
use crate::tensor::{Shape, TensorView, TensorViewMut};

/// Verify that an input view uses dense row-major C-contiguous strides.
#[inline]
pub(crate) fn ensure_contiguous(t: &TensorView<'_>, op: &'static str) -> Result<()> {
    if !t.is_contiguous() {
        return Err(InferxError::NonContiguous { op });
    }
    Ok(())
}

/// Verify that an output mutable view uses dense row-major C-contiguous strides.
#[inline]
pub(crate) fn ensure_contiguous_mut(t: &TensorViewMut<'_>, op: &'static str) -> Result<()> {
    if !t.is_contiguous() {
        return Err(InferxError::NonContiguous { op });
    }
    Ok(())
}

/// Verify that two dtypes match.
#[inline]
pub(crate) fn ensure_same_dtype(
    expected: DType,
    actual: DType,
    context: &'static str,
) -> Result<()> {
    if expected != actual {
        return Err(InferxError::DTypeMismatch {
            context,
            expected,
            actual,
        });
    }
    Ok(())
}

/// Verify that two shapes match identically.
#[inline]
pub(crate) fn ensure_same_shape(
    expected: Shape,
    actual: Shape,
    context: &'static str,
) -> Result<()> {
    if expected != actual {
        return Err(InferxError::ShapeMismatch {
            context,
            expected,
            actual,
        });
    }
    Ok(())
}
