//! Pre-allocated 64-byte aligned contiguous KV-cache with reuse and sink-preserving eviction.
//!
//! ## Memory Layout & Formula
//! Each Transformer layer `l in 0..num_layers` owns two 64B-aligned [`TensorBuf`]s:
//! - `k[l]`: `[max_seq_len, num_kv_heads, head_dim]`
//! - `v[l]`: `[max_seq_len, num_kv_heads, head_dim]`
//!
//! Total memory footprint:
//! $$\text{Bytes}_{\text{KV}} = 2 \times L \times S_{\max} \times H_{kv} \times d_{\text{head}} \times b_{\text{elem}}$$
//!
//! Because sequence position is the **outermost** axis, appending `new_tokens` contiguous
//! `[new_tokens, H_kv, d]` key/value slices is a single `memcpy`, and reading `[0..cur_len]`
//! is a zero-copy prefix slice!

use inferx_core::{DType, Shape, TensorBuf, TensorView};
use inferx_model::{KvCache, LlamaModel, ModelError, Result};

/// Pre-allocated contiguous KV-cache across all layers of a Transformer model.
#[derive(Debug)]
pub struct ContiguousKvCache {
    k_layers: Vec<TensorBuf>,
    v_layers: Vec<TensorBuf>,
    num_layers: usize,
    max_seq_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
    dtype: DType,
    cur_len: usize,
    evictions_total: usize,
}

impl ContiguousKvCache {
    /// Allocate a contiguous KV-cache sized for `model` up to `max_seq_len` positions.
    pub fn for_model(model: &LlamaModel, max_seq_len: usize) -> Result<Self> {
        let cfg = model.config();
        Self::new(
            cfg.num_hidden_layers,
            max_seq_len,
            cfg.num_kv_heads(),
            cfg.head_dim(),
            model.dtype(),
        )
    }

    /// Allocate a contiguous KV-cache from explicit dimensions.
    pub fn new(
        num_layers: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        dtype: DType,
    ) -> Result<Self> {
        if num_layers == 0 || max_seq_len == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Err(ModelError::InvalidCheckpoint(
                "KV-cache dimensions must all be non-zero".into(),
            ));
        }

        let layer_shape = Shape::new(&[max_seq_len, num_kv_heads, head_dim])?;
        let mut k_layers = Vec::with_capacity(num_layers);
        let mut v_layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            k_layers.push(TensorBuf::zeros(layer_shape, dtype)?);
            v_layers.push(TensorBuf::zeros(layer_shape, dtype)?);
        }

        Ok(Self {
            k_layers,
            v_layers,
            num_layers,
            max_seq_len,
            num_kv_heads,
            head_dim,
            dtype,
            cur_len: 0,
            evictions_total: 0,
        })
    }

    /// Bytes stored per single sequence token across all layers (K + V).
    #[inline]
    pub const fn bytes_per_token(&self) -> usize {
        2 * self.num_layers * self.num_kv_heads * self.head_dim * self.dtype.size_bytes()
    }

    /// Total pre-allocated KV-cache bytes across all layers (K + V).
    #[inline]
    pub const fn total_bytes(&self) -> usize {
        self.bytes_per_token() * self.max_seq_len
    }

    /// Currently active (populated) KV bytes.
    #[inline]
    pub const fn active_bytes(&self) -> usize {
        self.bytes_per_token() * self.cur_len
    }

    /// Total number of tokens evicted via [`ContiguousKvCache::evict_oldest`] since creation.
    #[inline]
    pub const fn total_evicted_tokens(&self) -> usize {
        self.evictions_total
    }

    /// Reset sequence length to `0` in $O(1)$ time for zero-syscall reuse across requests.
    #[inline]
    pub fn clear(&mut self) {
        self.cur_len = 0;
    }

    /// Roll back sequence length to `new_len` (`<= self.cur_len`) in $O(1)$ time.
    ///
    /// Useful for prefix reuse and speculative decoding rejection rollbacks (Phase 7).
    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.cur_len {
            return Err(ModelError::InvalidCheckpoint(format!(
                "cannot truncate KV-cache to {new_len} > current seq_len {}",
                self.cur_len
            )));
        }
        self.cur_len = new_len;
        Ok(())
    }

    /// Sliding-window / attention-sink eviction (Xiao et al., 2023 *StreamingLLM*).
    ///
    /// Preserves the leading `keep_sink` tokens `[0..keep_sink]` intact, drops `drop_count`
    /// oldest post-sink tokens `[keep_sink .. keep_sink + drop_count]`, and shifts the remaining
    /// recent window `[keep_sink + drop_count .. cur_len]` left in-place across every layer.
    pub fn evict_oldest(&mut self, keep_sink: usize, drop_count: usize) -> Result<()> {
        if drop_count == 0 {
            return Ok(());
        }
        if keep_sink + drop_count > self.cur_len {
            return Err(ModelError::InvalidCheckpoint(format!(
                "evict_oldest invalid: keep_sink ({keep_sink}) + drop_count ({drop_count}) > cur_len ({})",
                self.cur_len
            )));
        }

        let token_stride_bytes = self.num_kv_heads * self.head_dim * self.dtype.size_bytes();
        let src_start = (keep_sink + drop_count) * token_stride_bytes;
        let src_end = self.cur_len * token_stride_bytes;
        let dst_start = keep_sink * token_stride_bytes;

        for l in 0..self.num_layers {
            self.k_layers[l]
                .as_bytes_mut()
                .copy_within(src_start..src_end, dst_start);
            self.v_layers[l]
                .as_bytes_mut()
                .copy_within(src_start..src_end, dst_start);
        }

        self.cur_len -= drop_count;
        self.evictions_total += drop_count;
        Ok(())
    }
}

impl KvCache for ContiguousKvCache {
    #[inline]
    fn seq_len(&self) -> usize {
        self.cur_len
    }

    #[inline]
    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn append_layer(
        &mut self,
        layer: usize,
        k_new: &TensorView<'_>,
        v_new: &TensorView<'_>,
    ) -> Result<()> {
        if layer >= self.num_layers {
            return Err(ModelError::InvalidCheckpoint(format!(
                "layer index {layer} out of bounds for KV-cache with {} layers",
                self.num_layers
            )));
        }
        if k_new.dtype() != self.dtype || v_new.dtype() != self.dtype {
            return Err(ModelError::InvalidCheckpoint(
                "KV-cache append dtype mismatch".into(),
            ));
        }
        let new_tokens = k_new.shape().dim(0);
        let expected_shape = Shape::new(&[new_tokens, self.num_kv_heads, self.head_dim])?;
        if k_new.shape() != expected_shape || v_new.shape() != expected_shape {
            return Err(ModelError::InvalidCheckpoint(format!(
                "KV-cache append shape mismatch: expected {expected_shape}, got k={}, v={}",
                k_new.shape(),
                v_new.shape()
            )));
        }
        if self.cur_len + new_tokens > self.max_seq_len {
            return Err(ModelError::InvalidCheckpoint(format!(
                "KV-cache capacity exceeded: {} + {} > {}",
                self.cur_len, new_tokens, self.max_seq_len
            )));
        }

        let token_stride_bytes = self.num_kv_heads * self.head_dim * self.dtype.size_bytes();
        let dst_off = self.cur_len * token_stride_bytes;
        let copy_bytes = new_tokens * token_stride_bytes;

        self.k_layers[layer].as_bytes_mut()[dst_off..dst_off + copy_bytes]
            .copy_from_slice(k_new.as_bytes());
        self.v_layers[layer].as_bytes_mut()[dst_off..dst_off + copy_bytes]
            .copy_from_slice(v_new.as_bytes());
        Ok(())
    }

    fn layer_views(
        &self,
        layer: usize,
        total_len: usize,
    ) -> Result<(TensorView<'_>, TensorView<'_>)> {
        if layer >= self.num_layers || total_len > self.max_seq_len {
            return Err(ModelError::InvalidCheckpoint(
                "invalid layer or total_len in KV-cache layer_views".into(),
            ));
        }
        let token_stride_bytes = self.num_kv_heads * self.head_dim * self.dtype.size_bytes();
        let used_bytes = total_len * token_stride_bytes;
        let shape = Shape::new(&[total_len, self.num_kv_heads, self.head_dim])?;

        let k_view = TensorView::from_bytes(
            &self.k_layers[layer].as_bytes()[..used_bytes],
            shape,
            self.dtype,
        )?;
        let v_view = TensorView::from_bytes(
            &self.v_layers[layer].as_bytes()[..used_bytes],
            shape,
            self.dtype,
        )?;
        Ok((k_view, v_view))
    }

    fn advance(&mut self, num_tokens: usize) -> Result<()> {
        if self.cur_len + num_tokens > self.max_seq_len {
            return Err(ModelError::InvalidCheckpoint(
                "KV-cache advance exceeds max_seq_len".into(),
            ));
        }
        self.cur_len += num_tokens;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kv_cache_append_truncate_clear_and_sink_eviction() {
        let mut kv = ContiguousKvCache::new(2, 8, 2, 4, DType::F32).unwrap();
        assert_eq!(kv.bytes_per_token(), 2 * 2 * 2 * 4 * 4);
        assert_eq!(kv.total_bytes(), kv.bytes_per_token() * 8);

        // Append 5 tokens with identifiable values (token t filled with `t as f32`)
        for t in 0..5 {
            let vals = vec![t as f32; 8];
            let tok_t =
                TensorBuf::from_f32_slice(Shape::new(&[1, 2, 4]).unwrap(), DType::F32, &vals)
                    .unwrap();
            for l in 0..2 {
                kv.append_layer(l, &tok_t.view(), &tok_t.view()).unwrap();
            }
            kv.advance(1).unwrap();
        }
        assert_eq!(kv.seq_len(), 5);

        // Sink-preserving eviction: keep sink token [0], drop oldest 2 ([1, 2]), keeping [0, 3, 4]
        kv.evict_oldest(1, 2).unwrap();
        assert_eq!(kv.seq_len(), 3);
        assert_eq!(kv.total_evicted_tokens(), 2);

        let (k0, _) = kv.layer_views(0, 3).unwrap();
        let data = k0.to_f32_vec();
        assert_eq!(data[0], 0.0); // sink token 0 preserved!
        assert_eq!(data[8], 3.0); // token 3 shifted to slot 1!
        assert_eq!(data[16], 4.0); // token 4 shifted to slot 2!

        // Truncate rollback to 2 tokens ([0, 3])
        kv.truncate(2).unwrap();
        assert_eq!(kv.seq_len(), 2);

        // O(1) clear for request reuse
        kv.clear();
        assert_eq!(kv.seq_len(), 0);
        assert_eq!(kv.active_bytes(), 0);
    }
}
