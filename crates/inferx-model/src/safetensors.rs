//! From-scratch zero-copy `mmap` Safetensors loader (single-file and sharded checkpoints).
//!
//! ## Wire Format
//! ```text
//! [ 8 bytes: little-endian u64 header_len ]
//! [ header_len bytes: UTF-8 JSON tensor metadata map ]
//! [ remaining bytes: contiguous little-endian tensor payloads ]
//! ```
//!
//! Mapping the file with `memmap2::Mmap` lets the OS page cache demand-page weights lazily
//! without duplicating gigabytes of checkpoint data into private heap memory. If a tensor's
//! file offset happens to violate natural `DType` alignment (possible when `header_len % 4 != 0`),
//! we transparently materialize a single 64B-aligned `TensorBuf` fallback for that tensor only.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use inferx_core::{DType, Shape, TensorBuf, TensorView};
use memmap2::Mmap;
use serde::Deserialize;

use crate::error::{ModelError, Result};

/// Maximum permitted Safetensors JSON header size (100 MiB DoS protection).
const MAX_HEADER_BYTES: usize = 100 * 1024 * 1024;

#[derive(Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Deserialize)]
struct SafetensorsIndexJson {
    weight_map: HashMap<String, String>,
}

/// Metadata for a single tensor inside a `.safetensors` file.
#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub dtype: DType,
    pub shape: Shape,
    pub data_start: usize,
    pub data_end: usize,
}

/// Memory-mapped single `.safetensors` file.
#[derive(Debug)]
pub struct SafetensorsFile {
    mmap: Mmap,
    tensors: HashMap<String, TensorMeta>,
    aligned_fallbacks: HashMap<String, TensorBuf>,
}

impl SafetensorsFile {
    /// Open and memory-map a `.safetensors` file, validating every tensor offset upfront.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())?;
        // SAFETY: The checkpoint file is opened read-only and is treated as immutable for the
        // lifetime of `Mmap`. All byte ranges read from `mmap` are bounds-checked below.
        let mmap = unsafe { Mmap::map(&file)? };

        if mmap.len() < 8 {
            return Err(ModelError::InvalidCheckpoint(
                "safetensors file shorter than 8-byte header length prefix".into(),
            ));
        }

        let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        if header_len > MAX_HEADER_BYTES {
            return Err(ModelError::InvalidCheckpoint(format!(
                "safetensors header_len ({header_len} bytes) exceeds 100 MiB safety limit"
            )));
        }

        let data_base = 8usize.checked_add(header_len).ok_or_else(|| {
            ModelError::InvalidCheckpoint("safetensors header_len overflow".into())
        })?;
        if data_base > mmap.len() {
            return Err(ModelError::InvalidCheckpoint(format!(
                "safetensors header extends past EOF ({data_base} > {})",
                mmap.len()
            )));
        }

        let header_str = std::str::from_utf8(&mmap[8..data_base]).map_err(|e| {
            ModelError::InvalidCheckpoint(format!("safetensors header is not valid UTF-8: {e}"))
        })?;

        let raw_map: HashMap<String, serde_json::Value> = serde_json::from_str(header_str)?;
        let mut tensors = HashMap::with_capacity(raw_map.len());
        let mut aligned_fallbacks = HashMap::new();

        for (name, val) in raw_map {
            if name == "__metadata__" {
                continue;
            }
            let entry: RawTensorEntry = serde_json::from_value(val)?;
            let dtype = parse_safetensors_dtype(&entry.dtype)?;
            let shape = Shape::new(&entry.shape)?;

            let [rel_start, rel_end] = entry.data_offsets;
            if rel_start > rel_end {
                return Err(ModelError::InvalidCheckpoint(format!(
                    "tensor '{name}' has inverted data_offsets [{rel_start}, {rel_end}]"
                )));
            }
            let expected_bytes = shape.size_bytes(dtype)?;
            if rel_end - rel_start != expected_bytes {
                return Err(ModelError::InvalidCheckpoint(format!(
                    "tensor '{name}' byte length {} != expected {} for {shape} {dtype}",
                    rel_end - rel_start,
                    expected_bytes
                )));
            }

            let abs_start = data_base.checked_add(rel_start).ok_or_else(|| {
                ModelError::InvalidCheckpoint(format!("tensor '{name}' start offset overflow"))
            })?;
            let abs_end = data_base.checked_add(rel_end).ok_or_else(|| {
                ModelError::InvalidCheckpoint(format!("tensor '{name}' end offset overflow"))
            })?;
            if abs_end > mmap.len() {
                return Err(ModelError::InvalidCheckpoint(format!(
                    "tensor '{name}' payload [{abs_start}..{abs_end}] exceeds file size {}",
                    mmap.len()
                )));
            }

            // If file offset is not naturally aligned to `dtype.align_bytes()`, copy once into
            // a 64B-aligned `TensorBuf` so downstream views remain strictly aligned.
            let slice = &mmap[abs_start..abs_end];
            if expected_bytes > 0 && (slice.as_ptr() as usize) % dtype.align_bytes() != 0 {
                aligned_fallbacks.insert(
                    name.clone(),
                    TensorBuf::from_raw_bytes(shape, dtype, slice)?,
                );
            }

            tensors.insert(
                name,
                TensorMeta {
                    dtype,
                    shape,
                    data_start: abs_start,
                    data_end: abs_end,
                },
            );
        }

        Ok(Self {
            mmap,
            tensors,
            aligned_fallbacks,
        })
    }

    /// Borrow a zero-copy [`TensorView`] directly over the memory-mapped checkpoint.
    pub fn tensor_view(&self, name: &str) -> Result<TensorView<'_>> {
        if let Some(buf) = self.aligned_fallbacks.get(name) {
            return Ok(buf.view());
        }
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        let slice = &self.mmap[meta.data_start..meta.data_end];
        Ok(TensorView::from_bytes(slice, meta.shape, meta.dtype)?)
    }

    /// Inspect tensor metadata without touching payload pages.
    pub fn tensor_meta(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    /// Total number of tensors in this file.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Returns `true` if no tensors are present.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Iterate over all tensor names in this file.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Total memory-mapped file size in bytes.
    pub fn file_size_bytes(&self) -> usize {
        self.mmap.len()
    }
}

/// Unified weight store supporting both single-file (`model.safetensors`) and sharded
/// (`model.safetensors.index.json`) HuggingFace checkpoints.
#[derive(Debug)]
pub struct SafetensorsStore {
    shards: Vec<SafetensorsFile>,
    name_to_shard: HashMap<String, usize>,
}

impl SafetensorsStore {
    /// Load all `.safetensors` files from a HuggingFace model directory.
    pub fn open_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = model_dir.as_ref();
        let single = dir.join("model.safetensors");
        if single.exists() {
            let shard = SafetensorsFile::open(&single)?;
            let mut name_to_shard = HashMap::with_capacity(shard.len());
            for name in shard.tensor_names() {
                name_to_shard.insert(name.to_string(), 0);
            }
            return Ok(Self {
                shards: vec![shard],
                name_to_shard,
            });
        }

        let index_path = dir.join("model.safetensors.index.json");
        if index_path.exists() {
            let raw = std::fs::read_to_string(&index_path)?;
            let index: SafetensorsIndexJson = serde_json::from_str(&raw)?;
            let mut file_to_idx: HashMap<PathBuf, usize> = HashMap::new();
            let mut shards = Vec::new();
            let mut name_to_shard = HashMap::with_capacity(index.weight_map.len());

            for (tensor_name, filename) in index.weight_map {
                let shard_path = dir.join(&filename);
                let shard_idx = if let Some(&idx) = file_to_idx.get(&shard_path) {
                    idx
                } else {
                    let idx = shards.len();
                    shards.push(SafetensorsFile::open(&shard_path)?);
                    file_to_idx.insert(shard_path, idx);
                    idx
                };
                name_to_shard.insert(tensor_name, shard_idx);
            }

            return Ok(Self {
                shards,
                name_to_shard,
            });
        }

        Err(ModelError::InvalidCheckpoint(format!(
            "no model.safetensors or model.safetensors.index.json found in {:?}",
            dir
        )))
    }

    /// Borrow a zero-copy [`TensorView`] by tensor name across all mapped shards.
    pub fn tensor_view(&self, name: &str) -> Result<TensorView<'_>> {
        let &idx = self
            .name_to_shard
            .get(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        self.shards[idx].tensor_view(name)
    }

    /// Returns `true` if the store contains `name`.
    pub fn contains(&self, name: &str) -> bool {
        self.name_to_shard.contains_key(name)
    }

    /// Total number of weight tensors mapped across all shards.
    pub fn num_tensors(&self) -> usize {
        self.name_to_shard.len()
    }

    /// Total mapped checkpoint size in bytes across all shards.
    pub fn total_bytes(&self) -> usize {
        self.shards
            .iter()
            .map(SafetensorsFile::file_size_bytes)
            .sum()
    }
}

fn parse_safetensors_dtype(tag: &str) -> Result<DType> {
    match tag {
        "F32" => Ok(DType::F32),
        "F16" => Ok(DType::F16),
        "BF16" => Ok(DType::BF16),
        other => Err(ModelError::InvalidCheckpoint(format!(
            "unsupported safetensors dtype '{other}' (Milestone 2 supports F32, F16, BF16)"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safetensors_corrupt_header_rejected() {
        let tmp = std::env::temp_dir().join("inferx_bad_st_test.safetensors");
        // Write 8 bytes claiming header_len = 999999 while file is only 16 bytes
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&999_999_u64.to_le_bytes());
        bytes.extend_from_slice(b"{}      ");
        std::fs::write(&tmp, &bytes).unwrap();

        let err = SafetensorsFile::open(&tmp).unwrap_err();
        let _ = std::fs::remove_file(&tmp);
        assert!(matches!(err, ModelError::InvalidCheckpoint(_)));
    }
}
