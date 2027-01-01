//! Dependency-free `.ifxgold` binary tensor fixture codec for PyTorch parity tests.
//!
//! ## Wire Format (48-byte header, little-endian)
//! | Byte Offset | Type       | Description |
//! | :---        | :---       | :--- |
//! | `0..4`      | `[u8; 4]`  | Magic bytes `b"IFXG"` |
//! | `4..8`      | `u32`      | Format version (`1`) |
//! | `8..12`     | `u32`      | `DType` tag (`0 = F32`, `1 = F16`, `2 = BF16`) |
//! | `12..16`    | `u32`      | Tensor rank (`1..=4`) |
//! | `16..48`    | `[u64; 4]` | Dimensions `d0..d3` (trailing unused slots zeroed) |
//! | `48..`      | `[u8]`     | Raw little-endian tensor payload (`numel * dtype.size_bytes()`) |

use std::fs;
use std::path::Path;

use crate::dtype::DType;
use crate::error::{InferxError, Result};
use crate::tensor::{Shape, TensorBuf, MAX_RANK};

const MAGIC: &[u8; 4] = b"IFXG";
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 48;

/// Load a 64-byte aligned [`TensorBuf`] from an `.ifxgold` file on disk.
pub fn load_golden_tensor(path: impl AsRef<Path>) -> Result<TensorBuf> {
    let raw = fs::read(path)?;
    decode_golden_bytes(&raw)
}

/// Write a [`TensorBuf`] to disk in `.ifxgold` format.
pub fn save_golden_tensor(path: impl AsRef<Path>, tensor: &TensorBuf) -> Result<()> {
    let encoded = encode_golden_bytes(tensor);
    fs::write(path, encoded)?;
    Ok(())
}

/// Decode an in-memory `.ifxgold` byte buffer into a [`TensorBuf`].
pub fn decode_golden_bytes(raw: &[u8]) -> Result<TensorBuf> {
    if raw.len() < HEADER_BYTES {
        return Err(InferxError::BufferTooSmall {
            expected_bytes: HEADER_BYTES,
            actual_bytes: raw.len(),
        });
    }
    if &raw[0..4] != MAGIC {
        return Err(InferxError::InvalidParameter {
            op: "decode_golden_bytes",
            reason: "invalid IFXG magic header",
        });
    }
    let version = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if version != VERSION {
        return Err(InferxError::InvalidParameter {
            op: "decode_golden_bytes",
            reason: "unsupported IFXG fixture version",
        });
    }
    let dtype_code = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let dtype = match dtype_code {
        0 => DType::F32,
        1 => DType::F16,
        2 => DType::BF16,
        _ => {
            return Err(InferxError::InvalidParameter {
                op: "decode_golden_bytes",
                reason: "unknown IFXG dtype code",
            })
        }
    };

    let rank = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
    if !(1..=MAX_RANK).contains(&rank) {
        return Err(InferxError::InvalidRank { rank });
    }

    let mut dims = [0usize; MAX_RANK];
    for (i, slot) in dims.iter_mut().enumerate().take(rank) {
        let base = 16 + i * 8;
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&raw[base..base + 8]);
        *slot = u64::from_le_bytes(buf) as usize;
    }

    let shape = Shape::new(&dims[..rank])?;
    let payload = &raw[HEADER_BYTES..];
    TensorBuf::from_raw_bytes(shape, dtype, payload)
}

/// Encode a [`TensorBuf`] into an in-memory `.ifxgold` byte vector.
pub fn encode_golden_bytes(tensor: &TensorBuf) -> Vec<u8> {
    let payload = tensor.as_bytes();
    let mut out = Vec::with_capacity(HEADER_BYTES + payload.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());

    let dtype_code: u32 = match tensor.dtype() {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 2,
    };
    out.extend_from_slice(&dtype_code.to_le_bytes());

    let shape = tensor.shape();
    out.extend_from_slice(&(shape.rank() as u32).to_le_bytes());

    let mut dims64 = [0u64; MAX_RANK];
    for (i, &d) in shape.dims().iter().enumerate() {
        dims64[i] = d as u64;
    }
    for d in dims64 {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.extend_from_slice(payload);
    out
}
