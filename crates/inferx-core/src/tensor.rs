//! Zero-heap-allocation rank `1..=4` tensor metadata, owned buffers, and borrowed views.
//!
//! ## Design Rationale
//! General-purpose ML frameworks allocate heap `Vec<usize>` vectors for every tensor's shape
//! and stride metadata to support arbitrary $N$-dimensional arrays. Decoder-only Transformer
//! inference only ever operates on ranks 1 through 4:
//! - **Rank 1:** `[hidden_dim]` (RMSNorm weights, biases, single token vector)
//! - **Rank 2:** `[seq_len, hidden_dim]` or `[out_features, in_features]` (activations, linear weights)
//! - **Rank 3:** `[seq_len, num_heads, head_dim]` or `[batch, seq_len, hidden_dim]`
//! - **Rank 4:** `[batch, seq_len, num_heads, head_dim]`
//!
//! Restricting `MAX_RANK = 4` makes [`Shape`] and [`Strides`] tiny `Copy` value types stored
//! entirely in CPU registers / stack frames with **zero heap allocations**.

use std::fmt;

use crate::alloc::{AlignedBuffer, BumpArena};
use crate::dtype::{read_elem_as_f32, write_elem_from_f32, DType};
use crate::error::{InferxError, Result};

/// Maximum tensor dimensionality supported by InferX.
pub const MAX_RANK: usize = 4;

/// Stack-allocated tensor dimensions (rank `1..=4`).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Shape {
    rank: u8,
    dims: [usize; MAX_RANK],
}

impl Shape {
    /// Construct a validated `Shape` from a slice of dimensions (`1 <= dims.len() <= 4`).
    pub fn new(dims: &[usize]) -> Result<Self> {
        let rank = dims.len();
        if !(1..=MAX_RANK).contains(&rank) {
            return Err(InferxError::InvalidRank { rank });
        }
        let mut arr = [0usize; MAX_RANK];
        let mut prod: usize = 1;
        for (i, &d) in dims.iter().enumerate() {
            prod = prod.checked_mul(d).ok_or(InferxError::ShapeOverflow)?;
            arr[i] = d;
        }
        let _ = prod;
        Ok(Self {
            rank: rank as u8,
            dims: arr,
        })
    }

    /// Number of active dimensions (`1..=4`).
    #[inline]
    pub const fn rank(&self) -> usize {
        self.rank as usize
    }

    /// Active dimension slice `&[d_0, ..., d_{rank-1}]`.
    #[inline]
    pub fn dims(&self) -> &[usize] {
        &self.dims[..self.rank as usize]
    }

    /// Size of axis `axis` (panics if `axis >= self.rank()`).
    #[inline]
    pub fn dim(&self, axis: usize) -> usize {
        self.dims()[axis]
    }

    /// Size of the trailing (innermost) dimension.
    #[inline]
    pub fn last_dim(&self) -> usize {
        self.dims[self.rank as usize - 1]
    }

    /// Total number of scalar elements (`product(dims)`).
    #[inline]
    pub fn numel(&self) -> usize {
        self.dims().iter().copied().product()
    }

    /// Total storage size in bytes for a contiguous buffer of `dtype`.
    #[inline]
    pub fn size_bytes(&self, dtype: DType) -> Result<usize> {
        self.numel()
            .checked_mul(dtype.size_bytes())
            .ok_or(InferxError::ShapeOverflow)
    }
}

impl fmt::Debug for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Shape({:?})", self.dims())
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.dims())
    }
}

/// Stack-allocated element strides (in units of scalar elements, not bytes).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Strides {
    rank: u8,
    strides: [usize; MAX_RANK],
}

impl Strides {
    /// Compute standard row-major (C-contiguous) strides for `shape`.
    pub fn contiguous_for(shape: &Shape) -> Self {
        let rank = shape.rank();
        let dims = shape.dims();
        let mut arr = [0usize; MAX_RANK];
        let mut acc = 1usize;
        for i in (0..rank).rev() {
            arr[i] = acc;
            acc = acc.saturating_mul(dims[i].max(1));
        }
        Self {
            rank: rank as u8,
            strides: arr,
        }
    }

    /// Construct custom strides after validating rank compatibility.
    pub fn new(strides: &[usize]) -> Result<Self> {
        let rank = strides.len();
        if !(1..=MAX_RANK).contains(&rank) {
            return Err(InferxError::InvalidRank { rank });
        }
        let mut arr = [0usize; MAX_RANK];
        arr[..rank].copy_from_slice(strides);
        Ok(Self {
            rank: rank as u8,
            strides: arr,
        })
    }

    /// Active stride slice `&[s_0, ..., s_{rank-1}]`.
    #[inline]
    pub fn as_slice(&self) -> &[usize] {
        &self.strides[..self.rank as usize]
    }

    /// Check whether `self` represents dense row-major C-contiguous layout for `shape`.
    #[inline]
    pub fn is_contiguous_for(&self, shape: &Shape) -> bool {
        if self.rank as usize != shape.rank() {
            return false;
        }
        if shape.numel() <= 1 {
            return true;
        }
        let expected = Self::contiguous_for(shape);
        self.as_slice() == expected.as_slice()
    }
}

impl fmt::Debug for Strides {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Strides({:?})", self.as_slice())
    }
}

/// Owned, 64-byte aligned tensor storage.
#[derive(Debug, Clone)]
pub struct TensorBuf {
    buffer: AlignedBuffer,
    shape: Shape,
    strides: Strides,
    dtype: DType,
}

impl TensorBuf {
    /// Allocate a zero-initialized contiguous tensor of `shape` and `dtype`.
    pub fn zeros(shape: Shape, dtype: DType) -> Result<Self> {
        let nbytes = shape.size_bytes(dtype)?;
        let buffer = AlignedBuffer::zeroed(nbytes)?;
        let strides = Strides::contiguous_for(&shape);
        Ok(Self {
            buffer,
            shape,
            strides,
            dtype,
        })
    }

    /// Construct an owned tensor populated from an `f32` slice (converting to `dtype`).
    pub fn from_f32_slice(shape: Shape, dtype: DType, values: &[f32]) -> Result<Self> {
        if values.len() != shape.numel() {
            return Err(InferxError::BufferTooSmall {
                expected_bytes: shape.numel() * dtype.size_bytes(),
                actual_bytes: values.len() * dtype.size_bytes(),
            });
        }
        let mut t = Self::zeros(shape, dtype)?;
        let bytes = t.buffer.as_mut_slice();
        for (idx, &v) in values.iter().enumerate() {
            write_elem_from_f32(bytes, dtype, idx, v);
        }
        Ok(t)
    }

    /// Construct an owned tensor by copying raw little-endian bytes into a 64B-aligned buffer.
    pub fn from_raw_bytes(shape: Shape, dtype: DType, raw_bytes: &[u8]) -> Result<Self> {
        let expected = shape.size_bytes(dtype)?;
        if raw_bytes.len() != expected {
            return Err(InferxError::BufferTooSmall {
                expected_bytes: expected,
                actual_bytes: raw_bytes.len(),
            });
        }
        let mut buffer = AlignedBuffer::zeroed(expected)?;
        buffer.as_mut_slice().copy_from_slice(raw_bytes);
        let strides = Strides::contiguous_for(&shape);
        Ok(Self {
            buffer,
            shape,
            strides,
            dtype,
        })
    }

    /// Tensor dimensions.
    #[inline]
    pub const fn shape(&self) -> Shape {
        self.shape
    }

    /// Element strides.
    #[inline]
    pub const fn strides(&self) -> Strides {
        self.strides
    }

    /// Scalar element type.
    #[inline]
    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    /// Total scalar elements.
    #[inline]
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    /// Underlying aligned byte slice.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.buffer.as_slice()
    }

    /// Underlying mutable aligned byte slice.
    #[inline]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        self.buffer.as_mut_slice()
    }

    /// Borrow an immutable [`TensorView`].
    #[inline]
    pub fn view(&self) -> TensorView<'_> {
        TensorView {
            data: self.buffer.as_slice(),
            shape: self.shape,
            strides: self.strides,
            dtype: self.dtype,
        }
    }

    /// Borrow a mutable [`TensorViewMut`].
    #[inline]
    pub fn view_mut(&mut self) -> TensorViewMut<'_> {
        TensorViewMut {
            data: self.buffer.as_mut_slice(),
            shape: self.shape,
            strides: self.strides,
            dtype: self.dtype,
        }
    }

    /// Export all tensor elements converted to `Vec<f32>` (for parity checks and debugging).
    pub fn to_f32_vec(&self) -> Vec<f32> {
        self.view().to_f32_vec()
    }
}

/// Zero-copy immutable view over tensor memory (heap buffer, bump arena, or `mmap` slice).
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    data: &'a [u8],
    shape: Shape,
    strides: Strides,
    dtype: DType,
}

impl<'a> TensorView<'a> {
    /// Wrap a raw byte slice in a validated contiguous [`TensorView`].
    pub fn from_bytes(data: &'a [u8], shape: Shape, dtype: DType) -> Result<Self> {
        let expected = shape.size_bytes(dtype)?;
        if data.len() < expected {
            return Err(InferxError::BufferTooSmall {
                expected_bytes: expected,
                actual_bytes: data.len(),
            });
        }
        let addr = data.as_ptr() as usize;
        if expected > 0 && addr % dtype.align_bytes() != 0 {
            return Err(InferxError::MisalignedBuffer {
                required_align: dtype.align_bytes(),
                actual_addr: addr,
            });
        }
        let strides = Strides::contiguous_for(&shape);
        Ok(Self {
            data: &data[..expected],
            shape,
            strides,
            dtype,
        })
    }

    /// Tensor dimensions.
    #[inline]
    pub const fn shape(&self) -> Shape {
        self.shape
    }

    /// Element strides.
    #[inline]
    pub const fn strides(&self) -> Strides {
        self.strides
    }

    /// Scalar element type.
    #[inline]
    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    /// Total scalar elements.
    #[inline]
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    /// Returns `true` if elements are laid out densely in row-major C order.
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        self.strides.is_contiguous_for(&self.shape)
    }

    /// Raw underlying byte slice.
    #[inline]
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.data
    }

    /// Zero-copy reshape of a contiguous view into `new_shape` (`numel()` must match).
    pub fn reshape(&self, new_shape: Shape) -> Result<Self> {
        if !self.is_contiguous() {
            return Err(InferxError::NonContiguous { op: "reshape" });
        }
        if self.numel() != new_shape.numel() {
            return Err(InferxError::ShapeMismatch {
                context: "TensorView::reshape",
                expected: self.shape,
                actual: new_shape,
            });
        }
        Ok(Self {
            data: self.data,
            shape: new_shape,
            strides: Strides::contiguous_for(&new_shape),
            dtype: self.dtype,
        })
    }

    /// Read flat contiguous element `flat_idx` as `f32`.
    #[inline]
    pub fn read_f32(&self, flat_idx: usize) -> f32 {
        read_elem_as_f32(self.data, self.dtype, flat_idx)
    }

    /// Materialize view elements as `Vec<f32>`.
    pub fn to_f32_vec(&self) -> Vec<f32> {
        let n = self.numel();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(self.read_f32(i));
        }
        out
    }
}

/// Zero-copy mutable view over tensor memory (e.g., carved from [`BumpArena`]).
#[derive(Debug)]
pub struct TensorViewMut<'a> {
    data: &'a mut [u8],
    shape: Shape,
    strides: Strides,
    dtype: DType,
}

impl<'a> TensorViewMut<'a> {
    /// Wrap a mutable byte slice in a validated contiguous [`TensorViewMut`].
    pub fn from_bytes_mut(data: &'a mut [u8], shape: Shape, dtype: DType) -> Result<Self> {
        let expected = shape.size_bytes(dtype)?;
        if data.len() < expected {
            return Err(InferxError::BufferTooSmall {
                expected_bytes: expected,
                actual_bytes: data.len(),
            });
        }
        let addr = data.as_ptr() as usize;
        if expected > 0 && addr % dtype.align_bytes() != 0 {
            return Err(InferxError::MisalignedBuffer {
                required_align: dtype.align_bytes(),
                actual_addr: addr,
            });
        }
        let strides = Strides::contiguous_for(&shape);
        Ok(Self {
            data: &mut data[..expected],
            shape,
            strides,
            dtype,
        })
    }

    /// Carve a 64-byte aligned mutable tensor directly out of `arena` in $O(1)$ time.
    pub fn from_arena(arena: &'a BumpArena, shape: Shape, dtype: DType) -> Result<Self> {
        let nbytes = shape.size_bytes(dtype)?;
        let slice = arena.alloc_bytes(nbytes)?;
        let strides = Strides::contiguous_for(&shape);
        Ok(Self {
            data: slice,
            shape,
            strides,
            dtype,
        })
    }

    /// Tensor dimensions.
    #[inline]
    pub const fn shape(&self) -> Shape {
        self.shape
    }

    /// Element strides.
    #[inline]
    pub const fn strides(&self) -> Strides {
        self.strides
    }

    /// Scalar element type.
    #[inline]
    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    /// Total scalar elements.
    #[inline]
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    /// Returns `true` if elements are laid out densely in row-major C order.
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        self.strides.is_contiguous_for(&self.shape)
    }

    /// Re-borrow as an immutable [`TensorView`].
    #[inline]
    pub fn as_view(&self) -> TensorView<'_> {
        TensorView {
            data: self.data,
            shape: self.shape,
            strides: self.strides,
            dtype: self.dtype,
        }
    }

    /// Raw underlying byte slice.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.data
    }

    /// Raw mutable underlying byte slice.
    #[inline]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        self.data
    }

    /// Zero-copy reshape of a contiguous mutable view (`numel()` must match).
    pub fn reshape(self, new_shape: Shape) -> Result<Self> {
        if !self.is_contiguous() {
            return Err(InferxError::NonContiguous { op: "reshape_mut" });
        }
        if self.numel() != new_shape.numel() {
            return Err(InferxError::ShapeMismatch {
                context: "TensorViewMut::reshape",
                expected: self.shape,
                actual: new_shape,
            });
        }
        Ok(Self {
            data: self.data,
            shape: new_shape,
            strides: Strides::contiguous_for(&new_shape),
            dtype: self.dtype,
        })
    }

    /// Read flat contiguous element `flat_idx` as `f32`.
    #[inline]
    pub fn read_f32(&self, flat_idx: usize) -> f32 {
        read_elem_as_f32(self.data, self.dtype, flat_idx)
    }

    /// Write `val` (downcast to `self.dtype`) at flat contiguous element `flat_idx`.
    #[inline]
    pub fn write_f32(&mut self, flat_idx: usize, val: f32) {
        write_elem_from_f32(self.data, self.dtype, flat_idx, val);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alloc::CACHE_LINE_BYTES;

    #[test]
    fn test_shape_zero_heap_and_rank_bounds() {
        // Shape and Strides are tiny stack values (<= 40 bytes on 64-bit).
        assert!(std::mem::size_of::<Shape>() <= 40);
        assert!(std::mem::size_of::<Strides>() <= 40);

        assert!(matches!(
            Shape::new(&[]),
            Err(InferxError::InvalidRank { rank: 0 })
        ));
        assert!(matches!(
            Shape::new(&[1, 2, 3, 4, 5]),
            Err(InferxError::InvalidRank { rank: 5 })
        ));

        let s = Shape::new(&[2, 3, 4]).unwrap();
        assert_eq!(s.rank(), 3);
        assert_eq!(s.numel(), 24);
        assert_eq!(s.last_dim(), 4);
        let st = Strides::contiguous_for(&s);
        assert_eq!(st.as_slice(), &[12, 4, 1]);
        assert!(st.is_contiguous_for(&s));
    }

    #[test]
    fn test_arena_backed_tensor_view_alignment_and_roundtrip() {
        let arena = BumpArena::with_capacity(4096).unwrap();
        let shape = Shape::new(&[2, 4]).unwrap();

        let mut t_f16 = TensorViewMut::from_arena(&arena, shape, DType::F16).unwrap();
        assert_eq!(t_f16.as_bytes().as_ptr() as usize % CACHE_LINE_BYTES, 0);

        for i in 0..8 {
            t_f16.write_f32(i, (i as f32) * 0.5 - 1.5);
        }

        let vals = t_f16.as_view().to_f32_vec();
        assert_eq!(vals, vec![-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]);
    }
}
