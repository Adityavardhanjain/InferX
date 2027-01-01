//! Safe Rust wrappers for symmetric block quantization (`Q8_0` and `Q4_0`) and
//! `AVX-VNNI` / `AVX2` quantized decode GEMV kernels.

use inferx_core::{InferxError, Result};

use crate::ffi::{self, BlockQ4_0, BlockQ8_0, QUANT_BLOCK_SIZE};

/// Row-major weight matrix `[rows, cols]` quantized into `Q8_0` blocks (36 bytes per 32 weights).
#[derive(Debug, Clone)]
pub struct QuantizedMatrixQ8 {
    rows: usize,
    cols: usize,
    blocks: Vec<BlockQ8_0>,
}

impl QuantizedMatrixQ8 {
    /// Quantize a contiguous row-major `F32` matrix `[rows, cols]` (`cols % 32 == 0`).
    pub fn from_f32(rows: usize, cols: usize, data: &[f32]) -> Result<Self> {
        if cols == 0 || cols % QUANT_BLOCK_SIZE != 0 || data.len() != rows * cols {
            return Err(InferxError::InvalidParameter {
                op: "QuantizedMatrixQ8::from_f32",
                reason: "cols must be a positive multiple of 32 and data.len() == rows * cols",
            });
        }
        let num_blocks = (rows * cols) / QUANT_BLOCK_SIZE;
        let mut blocks = vec![
            BlockQ8_0 {
                scale: 0.0,
                qs: [0; QUANT_BLOCK_SIZE],
            };
            num_blocks
        ];
        // SAFETY: `data` has `rows * cols` elements (multiple of 32) and `blocks` has `num_blocks`.
        let rc =
            unsafe { ffi::inferx_quantize_q8_0(data.as_ptr(), blocks.as_mut_ptr(), data.len()) };
        if rc != 0 {
            return Err(InferxError::InvalidParameter {
                op: "QuantizedMatrixQ8::from_f32",
                reason: "quantization kernel failed",
            });
        }
        Ok(Self { rows, cols, blocks })
    }

    #[inline]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Total weight storage bytes (`rows * (cols / 32) * 36`).
    #[inline]
    pub fn size_bytes(&self) -> usize {
        self.blocks.len() * std::mem::size_of::<BlockQ8_0>()
    }

    /// Execute `out[0..rows] = weight_q8 * x_q8` using `AVX-VNNI` (`_mm256_dpbusd_epi32`) / `AVX2`.
    pub fn gemv(&self, x_q8: &[BlockQ8_0], out: &mut [f32], num_threads: usize) -> Result<()> {
        if x_q8.len() != self.cols / QUANT_BLOCK_SIZE || out.len() != self.rows {
            return Err(InferxError::InvalidParameter {
                op: "QuantizedMatrixQ8::gemv",
                reason: "input block count or output length mismatch",
            });
        }
        // SAFETY: Validated block counts and output buffer length match `[rows, cols]`.
        let rc = unsafe {
            ffi::inferx_gemv_q8_0_q8_0(
                x_q8.as_ptr(),
                self.blocks.as_ptr(),
                out.as_mut_ptr(),
                self.rows,
                self.cols,
                num_threads,
            )
        };
        if rc != 0 {
            return Err(InferxError::InvalidParameter {
                op: "QuantizedMatrixQ8::gemv",
                reason: "Q8_0 GEMV kernel returned error",
            });
        }
        Ok(())
    }
}

/// Row-major weight matrix `[rows, cols]` quantized into `Q4_0` blocks (20 bytes per 32 weights).
#[derive(Debug, Clone)]
pub struct QuantizedMatrixQ4 {
    rows: usize,
    cols: usize,
    blocks: Vec<BlockQ4_0>,
}

impl QuantizedMatrixQ4 {
    /// Quantize a contiguous row-major `F32` matrix `[rows, cols]` (`cols % 32 == 0`).
    pub fn from_f32(rows: usize, cols: usize, data: &[f32]) -> Result<Self> {
        if cols == 0 || cols % QUANT_BLOCK_SIZE != 0 || data.len() != rows * cols {
            return Err(InferxError::InvalidParameter {
                op: "QuantizedMatrixQ4::from_f32",
                reason: "cols must be a positive multiple of 32 and data.len() == rows * cols",
            });
        }
        let num_blocks = (rows * cols) / QUANT_BLOCK_SIZE;
        let mut blocks = vec![
            BlockQ4_0 {
                scale: 0.0,
                qs: [0; QUANT_BLOCK_SIZE / 2],
            };
            num_blocks
        ];
        // SAFETY: `data` has `rows * cols` elements (multiple of 32) and `blocks` has `num_blocks`.
        let rc =
            unsafe { ffi::inferx_quantize_q4_0(data.as_ptr(), blocks.as_mut_ptr(), data.len()) };
        if rc != 0 {
            return Err(InferxError::InvalidParameter {
                op: "QuantizedMatrixQ4::from_f32",
                reason: "Q4_0 quantization kernel failed",
            });
        }
        Ok(Self { rows, cols, blocks })
    }

    #[inline]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Total weight storage bytes (`rows * (cols / 32) * 20`).
    #[inline]
    pub fn size_bytes(&self) -> usize {
        self.blocks.len() * std::mem::size_of::<BlockQ4_0>()
    }

    /// Execute `out[0..rows] = weight_q4 * x_q8` using `AVX-VNNI` (`_mm256_dpbusd_epi32`) / `AVX2`.
    pub fn gemv(&self, x_q8: &[BlockQ8_0], out: &mut [f32], num_threads: usize) -> Result<()> {
        if x_q8.len() != self.cols / QUANT_BLOCK_SIZE || out.len() != self.rows {
            return Err(InferxError::InvalidParameter {
                op: "QuantizedMatrixQ4::gemv",
                reason: "input block count or output length mismatch",
            });
        }
        // SAFETY: Validated block counts and output buffer length match `[rows, cols]`.
        let rc = unsafe {
            ffi::inferx_gemv_q4_0_q8_0(
                x_q8.as_ptr(),
                self.blocks.as_ptr(),
                out.as_mut_ptr(),
                self.rows,
                self.cols,
                num_threads,
            )
        };
        if rc != 0 {
            return Err(InferxError::InvalidParameter {
                op: "QuantizedMatrixQ4::gemv",
                reason: "Q4_0 GEMV kernel returned error",
            });
        }
        Ok(())
    }
}

/// Dynamically quantize a 1D activation vector (`x.len() % 32 == 0`) into `Q8_0` blocks.
pub fn quantize_vector_q8(x: &[f32]) -> Result<Vec<BlockQ8_0>> {
    if x.is_empty() || x.len() % QUANT_BLOCK_SIZE != 0 {
        return Err(InferxError::InvalidParameter {
            op: "quantize_vector_q8",
            reason: "activation vector length must be a positive multiple of 32",
        });
    }
    let mut blocks = vec![
        BlockQ8_0 {
            scale: 0.0,
            qs: [0; QUANT_BLOCK_SIZE],
        };
        x.len() / QUANT_BLOCK_SIZE
    ];
    // SAFETY: `x.len()` is a multiple of 32 and `blocks.len() == x.len() / 32`.
    let rc = unsafe { ffi::inferx_quantize_q8_0(x.as_ptr(), blocks.as_mut_ptr(), x.len()) };
    if rc != 0 {
        return Err(InferxError::InvalidParameter {
            op: "quantize_vector_q8",
            reason: "activation quantization failed",
        });
    }
    Ok(blocks)
}
