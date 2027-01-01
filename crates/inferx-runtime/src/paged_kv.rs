//! PagedAttention KV-Cache Block Allocator (Kwon et al., 2023 — vLLM) with
//! reference-counted Copy-on-Write (CoW) Prefix Caching.
//!
//! ## Memory Architecture
//! Instead of pre-allocating a contiguous `[max_seq_len, H_kv, d]` buffer per request,
//! [`KvBlockPool`] owns `num_blocks` fixed-size physical KV blocks (`block_size` tokens each).
//! Each sequence maintains a compact logical-to-physical `block_table: Vec<usize>`:
//! - Zero external fragmentation across variable-length concurrent sequences.
//! - Internal waste strictly bounded to `< block_size` tokens per sequence.
//! - [`PagedKvSequence::fork_prefix`] shares physical blocks (`ref_count += 1`) with zero memory
//!   copying and automatically triggers Copy-on-Write when a forked sequence mutates its tail block.

use inferx_core::{AlignedBuffer, DType, Shape, TensorView};
use inferx_model::{KvCache, LlamaModel, ModelError, Result};

/// Pool of fixed-size, 64-byte aligned physical KV blocks shared across sequences.
#[derive(Debug)]
pub struct KvBlockPool {
    num_layers: usize,
    num_blocks: usize,
    block_size: usize,
    num_kv_heads: usize,
    head_dim: usize,
    dtype: DType,
    token_stride_bytes: usize,
    block_bytes: usize,
    /// Per-layer physical storage: `[num_blocks * block_bytes]`
    k_storage: Vec<AlignedBuffer>,
    v_storage: Vec<AlignedBuffer>,
    /// O(1) free-list stack of available physical block IDs.
    free_list: Vec<usize>,
    /// Reference counts per physical block (`0` = free, `1` = exclusive, `>= 2` = shared CoW).
    ref_counts: Vec<usize>,
    cow_copies_total: usize,
}

impl KvBlockPool {
    /// Allocate a pool of `num_blocks` physical KV blocks (`block_size` tokens/block) for `model`.
    pub fn for_model(model: &LlamaModel, num_blocks: usize, block_size: usize) -> Result<Self> {
        let cfg = model.config();
        Self::new(
            cfg.num_hidden_layers,
            num_blocks,
            block_size,
            cfg.num_kv_heads(),
            cfg.head_dim(),
            model.dtype(),
        )
    }

    /// Allocate a physical KV block pool with explicit dimensions.
    pub fn new(
        num_layers: usize,
        num_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
        dtype: DType,
    ) -> Result<Self> {
        if num_layers == 0
            || num_blocks == 0
            || block_size == 0
            || num_kv_heads == 0
            || head_dim == 0
        {
            return Err(ModelError::InvalidCheckpoint(
                "KvBlockPool dimensions must all be non-zero".into(),
            ));
        }

        let token_stride_bytes = num_kv_heads * head_dim * dtype.size_bytes();
        let block_bytes = block_size * token_stride_bytes;
        let layer_bytes = num_blocks * block_bytes;

        let mut k_storage = Vec::with_capacity(num_layers);
        let mut v_storage = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            k_storage.push(AlignedBuffer::zeroed(layer_bytes)?);
            v_storage.push(AlignedBuffer::zeroed(layer_bytes)?);
        }

        let free_list = (0..num_blocks).rev().collect();
        let ref_counts = vec![0usize; num_blocks];

        Ok(Self {
            num_layers,
            num_blocks,
            block_size,
            num_kv_heads,
            head_dim,
            dtype,
            token_stride_bytes,
            block_bytes,
            k_storage,
            v_storage,
            free_list,
            ref_counts,
            cow_copies_total: 0,
        })
    }

    #[inline]
    pub const fn block_size(&self) -> usize {
        self.block_size
    }

    #[inline]
    pub const fn total_blocks(&self) -> usize {
        self.num_blocks
    }

    #[inline]
    pub fn free_blocks(&self) -> usize {
        self.free_list.len()
    }

    #[inline]
    pub fn allocated_blocks(&self) -> usize {
        self.num_blocks - self.free_list.len()
    }

    #[inline]
    pub fn ref_count(&self, block_id: usize) -> usize {
        self.ref_counts[block_id]
    }

    #[inline]
    pub const fn cow_copies_total(&self) -> usize {
        self.cow_copies_total
    }

    /// Allocate a fresh physical block (`ref_count = 1`) in $O(1)$.
    pub fn alloc_block(&mut self) -> Result<usize> {
        let Some(id) = self.free_list.pop() else {
            return Err(ModelError::InvalidCheckpoint(
                "KvBlockPool exhausted: no free physical KV blocks".into(),
            ));
        };
        self.ref_counts[id] = 1;
        Ok(id)
    }

    /// Increment reference count on an already-allocated block (for zero-copy prefix sharing).
    pub fn retain_block(&mut self, block_id: usize) {
        debug_assert!(self.ref_counts[block_id] > 0);
        self.ref_counts[block_id] += 1;
    }

    /// Decrement reference count and return block to `free_list` if it reaches `0`.
    pub fn release_block(&mut self, block_id: usize) {
        debug_assert!(self.ref_counts[block_id] > 0);
        self.ref_counts[block_id] -= 1;
        if self.ref_counts[block_id] == 0 {
            self.free_list.push(block_id);
        }
    }

    /// Copy-on-Write: if `block_id` is shared (`ref_count > 1`), clone its contents into a
    /// freshly allocated exclusive physical block and release the shared reference.
    pub fn copy_on_write(&mut self, block_id: usize) -> Result<usize> {
        if self.ref_counts[block_id] <= 1 {
            return Ok(block_id);
        }
        let new_id = self.alloc_block()?;
        let src_off = block_id * self.block_bytes;
        let dst_off = new_id * self.block_bytes;
        for l in 0..self.num_layers {
            self.k_storage[l]
                .as_mut_slice()
                .copy_within(src_off..src_off + self.block_bytes, dst_off);
            self.v_storage[l]
                .as_mut_slice()
                .copy_within(src_off..src_off + self.block_bytes, dst_off);
        }
        self.release_block(block_id);
        self.cow_copies_total += 1;
        Ok(new_id)
    }

    fn write_token_slot(
        &mut self,
        layer: usize,
        phys_block: usize,
        slot_in_block: usize,
        k_tok_bytes: &[u8],
        v_tok_bytes: &[u8],
    ) {
        let off = phys_block * self.block_bytes + slot_in_block * self.token_stride_bytes;
        self.k_storage[layer].as_mut_slice()[off..off + self.token_stride_bytes]
            .copy_from_slice(k_tok_bytes);
        self.v_storage[layer].as_mut_slice()[off..off + self.token_stride_bytes]
            .copy_from_slice(v_tok_bytes);
    }

    fn read_token_slot(
        &self,
        layer: usize,
        phys_block: usize,
        slot_in_block: usize,
    ) -> (&[u8], &[u8]) {
        let off = phys_block * self.block_bytes + slot_in_block * self.token_stride_bytes;
        (
            &self.k_storage[layer].as_slice()[off..off + self.token_stride_bytes],
            &self.v_storage[layer].as_slice()[off..off + self.token_stride_bytes],
        )
    }
}

/// Logical sequence mapped onto non-contiguous physical blocks in a [`KvBlockPool`].
#[derive(Debug)]
pub struct PagedKvSequence {
    block_table: Vec<usize>,
    seq_len: usize,
    max_seq_len: usize,
    /// Per-sequence reusable scratch buffers to materialize contiguous views for `ComputeBackend`.
    k_gather: AlignedBuffer,
    v_gather: AlignedBuffer,
}

impl PagedKvSequence {
    /// Create an empty paged KV sequence (0 physical blocks allocated until first token arrives!).
    pub fn new(pool: &KvBlockPool, max_seq_len: usize) -> Result<Self> {
        let gather_bytes = max_seq_len * pool.token_stride_bytes;
        Ok(Self {
            block_table: Vec::new(),
            seq_len: 0,
            max_seq_len,
            k_gather: AlignedBuffer::zeroed(gather_bytes)?,
            v_gather: AlignedBuffer::zeroed(gather_bytes)?,
        })
    }

    /// Logical-to-physical block table mapping `logical_block_idx -> physical_block_id`.
    #[inline]
    pub fn block_table(&self) -> &[usize] {
        &self.block_table
    }

    /// Current cached sequence length.
    #[inline]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Zero-copy prefix fork: creates a new sequence sharing every physical block in `self`
    /// (`ref_count += 1`). Subsequent mutations automatically trigger Copy-on-Write!
    pub fn fork_prefix(&self, pool: &mut KvBlockPool) -> Result<Self> {
        for &phys_id in &self.block_table {
            pool.retain_block(phys_id);
        }
        let gather_bytes = self.max_seq_len * pool.token_stride_bytes;
        Ok(Self {
            block_table: self.block_table.clone(),
            seq_len: self.seq_len,
            max_seq_len: self.max_seq_len,
            k_gather: AlignedBuffer::zeroed(gather_bytes)?,
            v_gather: AlignedBuffer::zeroed(gather_bytes)?,
        })
    }

    /// Release all physical blocks owned by this sequence back to `pool`.
    pub fn release_all(&mut self, pool: &mut KvBlockPool) {
        for phys_id in self.block_table.drain(..) {
            pool.release_block(phys_id);
        }
        self.seq_len = 0;
    }

    /// Roll back sequence length to `new_len`, immediately freeing any trailing unused blocks.
    pub fn truncate(&mut self, pool: &mut KvBlockPool, new_len: usize) -> Result<()> {
        if new_len > self.seq_len {
            return Err(ModelError::InvalidCheckpoint(
                "cannot truncate PagedKvSequence past current seq_len".into(),
            ));
        }
        let needed_blocks = new_len.div_ceil(pool.block_size);
        while self.block_table.len() > needed_blocks {
            if let Some(phys_id) = self.block_table.pop() {
                pool.release_block(phys_id);
            }
        }
        self.seq_len = new_len;
        Ok(())
    }

    /// Bind this sequence to `pool` to satisfy [`KvCache`] for `LlamaModel::forward_cached_into`.
    pub fn bind<'a>(&'a mut self, pool: &'a mut KvBlockPool) -> PagedKvHandle<'a> {
        PagedKvHandle { seq: self, pool }
    }
}

/// Borrowed handle combining a [`PagedKvSequence`] with its backing [`KvBlockPool`].
#[derive(Debug)]
pub struct PagedKvHandle<'a> {
    seq: &'a mut PagedKvSequence,
    pool: &'a mut KvBlockPool,
}

impl KvCache for PagedKvHandle<'_> {
    #[inline]
    fn seq_len(&self) -> usize {
        self.seq.seq_len
    }

    #[inline]
    fn max_seq_len(&self) -> usize {
        self.seq.max_seq_len
    }

    fn append_layer(
        &mut self,
        layer: usize,
        k_new: &TensorView<'_>,
        v_new: &TensorView<'_>,
    ) -> Result<()> {
        let new_tokens = k_new.shape().dim(0);
        let target_len = self.seq.seq_len + new_tokens;
        if target_len > self.seq.max_seq_len {
            return Err(ModelError::InvalidCheckpoint(
                "PagedKvSequence max_seq_len exceeded".into(),
            ));
        }

        let block_size = self.pool.block_size;
        let needed_blocks = target_len.div_ceil(block_size);

        // On layer 0, ensure required physical blocks exist and perform Copy-on-Write if appending
        // into a shared partially-filled tail block!
        if layer == 0 {
            if self.seq.seq_len > 0 && (self.seq.seq_len % block_size) != 0 {
                let tail_idx = self.seq.seq_len / block_size;
                let phys = self.seq.block_table[tail_idx];
                let exclusive = self.pool.copy_on_write(phys)?;
                self.seq.block_table[tail_idx] = exclusive;
            }
            while self.seq.block_table.len() < needed_blocks {
                let phys = self.pool.alloc_block()?;
                self.seq.block_table.push(phys);
            }
        }

        let stride = self.pool.token_stride_bytes;
        let k_bytes = k_new.as_bytes();
        let v_bytes = v_new.as_bytes();

        for t in 0..new_tokens {
            let pos = self.seq.seq_len + t;
            let logical_blk = pos / block_size;
            let slot = pos % block_size;
            let phys_blk = self.seq.block_table[logical_blk];
            self.pool.write_token_slot(
                layer,
                phys_blk,
                slot,
                &k_bytes[t * stride..(t + 1) * stride],
                &v_bytes[t * stride..(t + 1) * stride],
            );
        }

        // Gather logical [0..target_len] into the sequence's aligned scratch buffer for `layer_views`
        let k_dst = self.seq.k_gather.as_mut_slice();
        let v_dst = self.seq.v_gather.as_mut_slice();
        for pos in 0..target_len {
            let phys_blk = self.seq.block_table[pos / block_size];
            let slot = pos % block_size;
            let (ks, vs) = self.pool.read_token_slot(layer, phys_blk, slot);
            k_dst[pos * stride..(pos + 1) * stride].copy_from_slice(ks);
            v_dst[pos * stride..(pos + 1) * stride].copy_from_slice(vs);
        }

        Ok(())
    }

    fn layer_views(
        &self,
        _layer: usize,
        total_len: usize,
    ) -> Result<(TensorView<'_>, TensorView<'_>)> {
        let used = total_len * self.pool.token_stride_bytes;
        let shape = Shape::new(&[total_len, self.pool.num_kv_heads, self.pool.head_dim])?;
        let k_view = TensorView::from_bytes(
            &self.seq.k_gather.as_slice()[..used],
            shape,
            self.pool.dtype,
        )?;
        let v_view = TensorView::from_bytes(
            &self.seq.v_gather.as_slice()[..used],
            shape,
            self.pool.dtype,
        )?;
        Ok((k_view, v_view))
    }

    fn advance(&mut self, num_tokens: usize) -> Result<()> {
        self.seq.seq_len += num_tokens;
        Ok(())
    }
}
