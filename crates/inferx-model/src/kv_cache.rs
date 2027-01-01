//! `KvCache` abstraction and pre-allocated zero-allocation `DecodeWorkspace`.

use inferx_core::{AlignedBuffer, BumpArena, DType, Shape, TensorView, TensorViewMut};

use crate::error::Result;
use crate::llama::LlamaModel;

/// Pluggable Key-Value cache interface consumed by [`LlamaModel::forward_cached_into`].
///
/// Milestone 3 implements [`ContiguousKvCache`]; Milestone 7 extends this boundary to
/// PagedAttention block tables without changing model math.
pub trait KvCache {
    /// Current number of cached sequence positions (`0..=max_seq_len`).
    fn seq_len(&self) -> usize;

    /// Maximum sequence length capacity supported without eviction.
    fn max_seq_len(&self) -> usize;

    /// Append newly computed `k_new` and `v_new` (`[new_tokens, num_kv_heads, head_dim]`)
    /// at offset `self.seq_len()` for `layer`.
    fn append_layer(
        &mut self,
        layer: usize,
        k_new: &TensorView<'_>,
        v_new: &TensorView<'_>,
    ) -> Result<()>;

    /// Borrow full contiguous `[0 .. self.seq_len() + new_tokens, num_kv_heads, head_dim]`
    /// views for `layer` after [`KvCache::append_layer`] has written the current chunk.
    fn layer_views(
        &self,
        layer: usize,
        total_len: usize,
    ) -> Result<(TensorView<'_>, TensorView<'_>)>;

    /// Commit `num_tokens` newly appended positions after all layers finish.
    fn advance(&mut self, num_tokens: usize) -> Result<()>;
}

/// Pre-allocated, 64-byte aligned workspace eliminating all heap allocations inside decode steps.
#[derive(Debug)]
pub struct DecodeWorkspace {
    /// Per-layer scratch arena reset in $O(1)$ after every Transformer layer.
    pub arena: BumpArena,
    /// Reusable residual stream buffer (`[max_step_tokens, hidden_size]`).
    hidden_buf: AlignedBuffer,
    /// Reusable raw logits buffer (`[1, vocab_size]` in model `DType`).
    logits_buf: AlignedBuffer,
    /// Reusable `f32` logits scratch vector (`[vocab_size]`) for zero-alloc sampling.
    logits_f32: Vec<f32>,
    max_step_tokens: usize,
    hidden_size: usize,
    vocab_size: usize,
    dtype: DType,
}

impl DecodeWorkspace {
    /// Allocate a reusable workspace supporting steps up to `max_step_tokens` tokens
    /// (e.g. `prompt_len` for prefill, `1` for decode).
    pub fn new(model: &LlamaModel, max_step_tokens: usize) -> Result<Self> {
        let step_cap = max_step_tokens.max(1);
        let cfg = model.config();
        let dtype = model.dtype();
        let arena = BumpArena::with_capacity(model.recommended_arena_bytes(step_cap))?;
        let hidden_bytes = step_cap * cfg.hidden_size * dtype.size_bytes();
        let logits_bytes = cfg.vocab_size * dtype.size_bytes();

        Ok(Self {
            arena,
            hidden_buf: AlignedBuffer::zeroed(hidden_bytes)?,
            logits_buf: AlignedBuffer::zeroed(logits_bytes)?,
            logits_f32: vec![0.0_f32; cfg.vocab_size],
            max_step_tokens: step_cap,
            hidden_size: cfg.hidden_size,
            vocab_size: cfg.vocab_size,
            dtype,
        })
    }

    /// Maximum tokens per single `forward_cached_into` call supported by this workspace.
    #[inline]
    pub const fn max_step_tokens(&self) -> usize {
        self.max_step_tokens
    }

    /// Total pre-allocated workspace bytes (arena + residual + raw logits + f32 logits).
    #[inline]
    pub fn total_allocated_bytes(&self) -> usize {
        self.arena.capacity_bytes()
            + self.hidden_buf.len()
            + self.logits_buf.len()
            + self.logits_f32.capacity() * std::mem::size_of::<f32>()
    }

    /// Peak `BumpArena` scratch usage observed across all forward steps.
    #[inline]
    pub fn peak_arena_bytes(&self) -> usize {
        self.arena.peak_used_bytes()
    }

    /// Borrow the latest next-token logits in `f32` (`[vocab_size]`, zero heap allocations).
    #[inline]
    pub fn logits_f32(&self) -> &[f32] {
        &self.logits_f32
    }

    /// Borrow mutable `[seq_len, hidden_size]` slice inside the pre-allocated residual buffer.
    pub(crate) fn hidden_view_mut(&mut self, seq_len: usize) -> Result<TensorViewMut<'_>> {
        let nbytes = seq_len * self.hidden_size * self.dtype.size_bytes();
        let shape = Shape::new(&[seq_len, self.hidden_size])?;
        TensorViewMut::from_bytes_mut(
            &mut self.hidden_buf.as_mut_slice()[..nbytes],
            shape,
            self.dtype,
        )
        .map_err(Into::into)
    }

    /// Split-borrow `&BumpArena` and mutable residual stream `TensorViewMut` simultaneously.
    pub(crate) fn split_arena_and_hidden(
        &mut self,
        seq_len: usize,
    ) -> Result<(&BumpArena, TensorViewMut<'_>)> {
        let nbytes = seq_len * self.hidden_size * self.dtype.size_bytes();
        let shape = Shape::new(&[seq_len, self.hidden_size])?;
        let hidden = TensorViewMut::from_bytes_mut(
            &mut self.hidden_buf.as_mut_slice()[..nbytes],
            shape,
            self.dtype,
        )?;
        Ok((&self.arena, hidden))
    }

    /// Split-borrow `&BumpArena`, final hidden token row `[1, hidden_size]`, and mutable
    /// `[1, vocab_size]` logits output buffer simultaneously.
    pub(crate) fn split_for_lm_head(
        &mut self,
        seq_len: usize,
    ) -> Result<(&BumpArena, TensorView<'_>, TensorViewMut<'_>)> {
        let row_bytes = self.hidden_size * self.dtype.size_bytes();
        let off = (seq_len - 1) * row_bytes;
        let last_hidden = TensorView::from_bytes(
            &self.hidden_buf.as_slice()[off..off + row_bytes],
            Shape::new(&[1, self.hidden_size])?,
            self.dtype,
        )?;
        let logits_2d = TensorViewMut::from_bytes_mut(
            self.logits_buf.as_mut_slice(),
            Shape::new(&[1, self.vocab_size])?,
            self.dtype,
        )?;
        Ok((&self.arena, last_hidden, logits_2d))
    }

    /// Upcast raw logits buffer into the pre-allocated `logits_f32` slice (zero allocations).
    pub(crate) fn sync_logits_f32(&mut self) -> Result<()> {
        let shape = Shape::new(&[self.vocab_size])?;
        let view = TensorView::from_bytes(self.logits_buf.as_slice(), shape, self.dtype)?;
        for (i, slot) in self.logits_f32.iter_mut().enumerate() {
            *slot = view.read_f32(i);
        }
        Ok(())
    }
}
