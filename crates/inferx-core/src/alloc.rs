//! 64-byte cache-line aligned buffers and $O(1)$ linear bump activation arenas.
//!
//! ## Systems Motivation
//! 1. **Cache-Line & SIMD Alignment:** Intel Alder Lake (`i7-1265U`) and virtually all modern
//!    x86_64/ARM64 CPUs fetch memory in **64-byte cache lines**. Aligning every tensor buffer and
//!    arena sub-allocation to 64 bytes prevents split-line penalties and satisfies 256-bit `AVX2`
//!    (32B) and 512-bit `AVX-512` (64B) aligned vector load instructions.
//! 2. **Zero-Allocation Decode Loop with Compile-Time Use-After-Reset Safety:**
//!    `BumpArena::alloc_bytes(&self)` monotonically advances a cursor using `Cell<usize>`,
//!    handing out provably disjoint 64B-aligned `&'a mut [u8]` slices so multiple activations
//!    (`q`, `k`, `v`, `gate`, `up`) coexist simultaneously. Meanwhile, `BumpArena::reset(&mut self)`
//!    requires an **exclusive** `&mut self` borrow—meaning Rust's borrow checker statically
//!    forbids resetting the arena while *any* tensor view carved from it is still alive!

use std::alloc::{self, Layout};
use std::cell::Cell;
use std::ptr::NonNull;

use crate::error::{InferxError, Result};

/// Hardware cache-line alignment (64 bytes) enforced across all InferX tensor allocations.
pub const CACHE_LINE_BYTES: usize = 64;

/// Heap-allocated byte buffer guaranteed to be aligned to at least [`CACHE_LINE_BYTES`].
#[derive(Debug)]
pub struct AlignedBuffer {
    ptr: NonNull<u8>,
    len: usize,
    align: usize,
    layout: Option<Layout>,
}

// SAFETY: `AlignedBuffer` uniquely owns its heap allocation (`ptr..ptr+len`),
// with no interior mutability or thread-local state.
unsafe impl Send for AlignedBuffer {}
// SAFETY: Shared `&AlignedBuffer` only exposes `&[u8]`, which is safe to read concurrently.
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    /// Allocate a zero-initialized buffer of `len` bytes aligned to [`CACHE_LINE_BYTES`] (64B).
    pub fn zeroed(len: usize) -> Result<Self> {
        Self::zeroed_with_align(len, CACHE_LINE_BYTES)
    }

    /// Allocate a zero-initialized buffer of `len` bytes with custom power-of-two alignment
    /// (automatically promoted to at least [`CACHE_LINE_BYTES`]).
    pub fn zeroed_with_align(len: usize, requested_align: usize) -> Result<Self> {
        if requested_align == 0 || !requested_align.is_power_of_two() {
            return Err(InferxError::InvalidAlignment {
                align: requested_align,
            });
        }
        let align = requested_align.max(CACHE_LINE_BYTES);

        if len == 0 {
            // Rust's global allocator forbids zero-sized allocations (`Layout::size() == 0` is UB).
            // Use a well-aligned dangling pointer with `layout: None` so `Drop` never deallocates.
            // SAFETY: `align` is a non-zero power of two, so `align` is non-null and aligned.
            let ptr = unsafe { NonNull::new_unchecked(std::ptr::without_provenance_mut(align)) };
            return Ok(Self {
                ptr,
                len: 0,
                align,
                layout: None,
            });
        }

        let layout =
            Layout::from_size_align(len, align).map_err(|_| InferxError::AllocationFailed {
                size_bytes: len,
                align,
            })?;

        // SAFETY: `layout.size() == len > 0`, satisfying `alloc_zeroed` preconditions.
        let raw = unsafe { alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(InferxError::AllocationFailed {
            size_bytes: len,
            align,
        })?;

        debug_assert_eq!(ptr.as_ptr() as usize % align, 0);

        Ok(Self {
            ptr,
            len,
            align,
            layout: Some(layout),
        })
    }

    /// Length of the buffer in bytes.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if `len == 0`.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Guaranteed byte alignment of the base pointer ($\ge 64$).
    #[inline]
    pub const fn alignment(&self) -> usize {
        self.align
    }

    /// Raw const base pointer (always aligned to `self.alignment()`).
    #[inline]
    pub const fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Raw mutable base pointer preserving root allocation provenance without creating `&mut [u8]`.
    #[inline]
    pub(crate) const fn as_raw_mut_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Raw mutable base pointer (always aligned to `self.alignment()`).
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Borrow buffer contents as an immutable byte slice.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` points to `self.len` initialized bytes (or aligned dangling when `len == 0`).
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Borrow buffer contents as a mutable byte slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` guarantees exclusive access to `self.len` initialized bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Clone for AlignedBuffer {
    fn clone(&self) -> Self {
        let mut copy = Self::zeroed_with_align(self.len, self.align)
            .expect("AlignedBuffer::clone failed to allocate");
        copy.as_mut_slice().copy_from_slice(self.as_slice());
        copy
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        if let Some(layout) = self.layout {
            // SAFETY: `self.ptr` was allocated via `alloc::alloc_zeroed(layout)` with `layout.size() > 0`.
            unsafe {
                alloc::dealloc(self.ptr.as_ptr(), layout);
            }
        }
    }
}

/// Round `val` up to the next multiple of `align` (where `align` is a power of two).
#[inline]
pub const fn align_up(val: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    match val.checked_add(mask) {
        Some(sum) => Some(sum & !mask),
        None => None,
    }
}

/// Single-threaded linear $O(1)$ bump arena for ephemeral inference activations.
///
/// - [`BumpArena::alloc_bytes`] takes `&self` so multiple disjoint mutable tensors can be
///   carved within the same forward pass without reallocating the backing buffer.
/// - [`BumpArena::reset`] takes `&mut self`, statically guaranteeing at compile time that no
///   borrowed tensor view from an earlier step remains alive when the arena resets.
#[derive(Debug)]
pub struct BumpArena {
    backing: AlignedBuffer,
    cursor: Cell<usize>,
    peak_used: Cell<usize>,
    alloc_count: Cell<usize>,
}

// SAFETY: `BumpArena` uniquely owns `backing` and can safely move across threads when unborrowed.
// (`Cell` naturally keeps `BumpArena` `!Sync`, preventing unsynchronized concurrent `alloc_bytes`.)
unsafe impl Send for BumpArena {}

impl BumpArena {
    /// Pre-allocate a 64-byte aligned arena of `capacity_bytes` (rounded up to 64B).
    pub fn with_capacity(capacity_bytes: usize) -> Result<Self> {
        let aligned_cap =
            align_up(capacity_bytes, CACHE_LINE_BYTES).ok_or(InferxError::AllocationFailed {
                size_bytes: capacity_bytes,
                align: CACHE_LINE_BYTES,
            })?;
        let backing = AlignedBuffer::zeroed(aligned_cap)?;
        Ok(Self {
            backing,
            cursor: Cell::new(0),
            peak_used: Cell::new(0),
            alloc_count: Cell::new(0),
        })
    }

    /// Total capacity of the backing allocation in bytes.
    #[inline]
    pub const fn capacity_bytes(&self) -> usize {
        self.backing.len()
    }

    /// Currently active bytes carved from the arena (including 64B inter-slice padding).
    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.cursor.get()
    }

    /// Remaining unallocated bytes available right now.
    #[inline]
    pub fn remaining_bytes(&self) -> usize {
        self.backing.len().saturating_sub(self.cursor.get())
    }

    /// High-water mark of `used_bytes()` observed since creation or [`BumpArena::reset_stats`].
    #[inline]
    pub fn peak_used_bytes(&self) -> usize {
        self.peak_used.get()
    }

    /// Total number of sub-allocations carved since last [`BumpArena::reset`].
    #[inline]
    pub fn active_allocations(&self) -> usize {
        self.alloc_count.get()
    }

    /// Carve a disjoint, zeroed, 64-byte aligned mutable slice of `size_bytes` from the arena.
    #[allow(clippy::mut_from_ref)]
    pub fn alloc_bytes(&self, size_bytes: usize) -> Result<&mut [u8]> {
        let cur = self.cursor.get();
        let start = align_up(cur, CACHE_LINE_BYTES).ok_or(InferxError::ArenaOutOfMemory {
            requested: size_bytes,
            remaining: self.remaining_bytes(),
            capacity: self.capacity_bytes(),
        })?;

        let end = start
            .checked_add(size_bytes)
            .ok_or(InferxError::ArenaOutOfMemory {
                requested: size_bytes,
                remaining: self.remaining_bytes(),
                capacity: self.capacity_bytes(),
            })?;

        if end > self.backing.len() {
            return Err(InferxError::ArenaOutOfMemory {
                requested: size_bytes,
                remaining: self.backing.len().saturating_sub(start),
                capacity: self.capacity_bytes(),
            });
        }

        // Advance monotonic cursor BEFORE materializing the slice so no subsequent call
        // can ever overlap `[start..end)`.
        self.cursor.set(end);
        if end > self.peak_used.get() {
            self.peak_used.set(end);
        }
        self.alloc_count.set(self.alloc_count.get() + 1);

        // SAFETY:
        // 1. `start <= end <= self.backing.len()`, so `base.add(start)` and `size_bytes` lie
        //    strictly within the initialized heap allocation of `self.backing`.
        // 2. `self.backing` never reallocates or moves while `&self` is borrowed.
        // 3. Monotonic advancement of `self.cursor` (on `!Sync` single-threaded `BumpArena`)
        //    guarantees `[start..end)` is strictly disjoint from all previously handed-out slices,
        //    and deriving directly from `as_raw_mut_ptr()` avoids creating an aliasing full-buffer
        //    `&mut [u8]` under Stacked Borrows.
        let slice = unsafe {
            let sub_ptr = self.backing.as_raw_mut_ptr().add(start);
            std::slice::from_raw_parts_mut(sub_ptr, size_bytes)
        };
        slice.fill(0);
        debug_assert_eq!(slice.as_ptr() as usize % CACHE_LINE_BYTES, 0);
        Ok(slice)
    }

    /// Reclaim all active allocations in $O(1)$ time without releasing the backing buffer.
    ///
    /// Requires `&mut self` so the compiler verifies no previously carved slice is still borrowed.
    #[inline]
    pub fn reset(&mut self) {
        self.cursor.set(0);
        self.alloc_count.set(0);
    }

    /// Reset both the cursor and high-water-mark telemetry counters.
    #[inline]
    pub fn reset_stats(&mut self) {
        self.reset();
        self.peak_used.set(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_aligned_buffer_64b_and_zero_sized() {
        let empty = AlignedBuffer::zeroed(0).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.as_ptr() as usize % CACHE_LINE_BYTES, 0);
        assert_eq!(empty.as_slice().len(), 0);

        for size in [1, 7, 63, 64, 65, 4096, 16_385] {
            let mut buf = AlignedBuffer::zeroed(size).unwrap();
            assert_eq!(buf.len(), size);
            assert_eq!(buf.as_ptr() as usize % CACHE_LINE_BYTES, 0);
            assert!(buf.as_slice().iter().all(|&b| b == 0));
            buf.as_mut_slice()[0] = 0xAB;
            buf.as_mut_slice()[size - 1] = 0xCD;
            let cloned = buf.clone();
            assert_eq!(cloned.as_ptr() as usize % CACHE_LINE_BYTES, 0);
            assert_eq!(cloned.as_slice(), buf.as_slice());
        }
    }

    #[test]
    fn test_invalid_alignment_rejected() {
        assert!(matches!(
            AlignedBuffer::zeroed_with_align(128, 0),
            Err(InferxError::InvalidAlignment { align: 0 })
        ));
        assert!(matches!(
            AlignedBuffer::zeroed_with_align(128, 48),
            Err(InferxError::InvalidAlignment { align: 48 })
        ));
    }

    #[test]
    fn test_bump_arena_coexisting_disjoint_slices_and_reset() {
        let mut arena = BumpArena::with_capacity(256).unwrap();
        assert_eq!(arena.capacity_bytes(), 256);

        let p1_addr = {
            // Carve TWO coexisting mutable slices simultaneously!
            let s1 = arena.alloc_bytes(13).unwrap();
            let s2 = arena.alloc_bytes(50).unwrap();
            let p1 = s1.as_ptr() as usize;
            let p2 = s2.as_ptr() as usize;
            assert_eq!(p1 % CACHE_LINE_BYTES, 0);
            assert_eq!(p2 % CACHE_LINE_BYTES, 0);
            assert_eq!(p2 - p1, 64);

            // Mutate both simultaneously to verify zero aliasing under Stacked Borrows
            s1[0] = 42;
            s2[49] = 99;
            assert_eq!(s1[0], 42);
            assert_eq!(s2[49], 99);
            assert_eq!(arena.used_bytes(), 114);
            assert_eq!(arena.peak_used_bytes(), 114);

            // Exhausting arena fails gracefully without corrupting state
            let err = arena.alloc_bytes(200).unwrap_err();
            assert!(matches!(err, InferxError::ArenaOutOfMemory { .. }));
            p1
        };

        // Once s1 & s2 drop, &mut arena is free to reset in O(1)!
        arena.reset();
        assert_eq!(arena.used_bytes(), 0);
        assert_eq!(arena.peak_used_bytes(), 114);

        let s1_reused = arena.alloc_bytes(13).unwrap();
        assert_eq!(s1_reused.as_ptr() as usize, p1_addr);
        assert_eq!(s1_reused[0], 0);
    }
}
