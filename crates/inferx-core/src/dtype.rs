//! Numerical precision representations (`F32`, `F16`, `BF16`).
//!
//! ## Why half-precision formats matter for LLM inference
//! Autoregressive decoding ($B = 1$) has an arithmetic intensity of $\approx 2 / b_{\text{weight}}$
//! FLOPs/byte. Halving storage width from 32-bit `F32` (4 bytes) to 16-bit `F16` or `BF16`
//! (2 bytes) immediately cuts DRAM bandwidth consumption by $2\times$.
//!
//! - **IEEE-754 `F16` (`binary16`):** 1 sign bit, 5 exponent bits (bias 15), 10 mantissa bits.
//!   Higher precision ($2^{-10} \approx 10^{-3}$ relative error), narrow dynamic range
//!   (max normal $\pm 65504$).
//! - **`BF16` (`bfloat16`):** 1 sign bit, 8 exponent bits (bias 127), 7 mantissa bits.
//!   Identical dynamic range to `F32` ($\sim \pm 3.4 \times 10^{38}$), lower mantissa precision.
//!
//! **Critical Systems Rule:** Never accumulate long dot products or variance sums directly in
//! 16-bit registers—always upcast elements to `f32` before multiply-accumulate to prevent
//! overflow and catastrophic cancellation.

use std::fmt;

/// Element data types supported by InferX tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit IEEE-754 single precision (`f32`).
    F32,
    /// 16-bit IEEE-754 half precision (`binary16`).
    F16,
    /// 16-bit Brain Floating Point (`bfloat16`).
    BF16,
}

impl DType {
    /// Storage width in bytes of a single scalar element.
    #[inline]
    pub const fn size_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
        }
    }

    /// Required natural byte alignment for typed element access.
    #[inline]
    pub const fn align_bytes(self) -> usize {
        self.size_bytes()
    }

    /// Compact identifier matching Safetensors & golden fixture tags.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// IEEE-754 half-precision floating-point (`binary16`: 1 sign, 5 exp, 10 mantissa).
#[repr(transparent)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct F16(pub u16);

impl F16 {
    /// Positive zero (`+0.0`).
    pub const ZERO: Self = Self(0x0000);
    /// Multiplicative identity (`1.0`).
    pub const ONE: Self = Self(0x3C00);

    /// Construct directly from raw IEEE-754 `binary16` bits.
    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// Extract raw IEEE-754 `binary16` bits.
    #[inline]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Convert `f32` to IEEE-754 `F16` using Round-to-Nearest-Even (RNE).
    ///
    /// Preserves signed zeros, subnormals, overflow-after-rounding to `±Inf`,
    /// and quiet `NaN` payloads.
    #[inline]
    pub fn from_f32(val: f32) -> Self {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;

        if exp == 255 {
            if mant == 0 {
                // ±Infinity
                return Self(sign | 0x7C00);
            }
            // NaN: keep top payload bits and force quiet-NaN bit (0x0200) so payload != 0.
            let payload = ((mant >> 13) as u16 & 0x03FF) | 0x0200;
            return Self(sign | 0x7C00 | payload);
        }

        // Re-bias exponent from F32 (bias 127) to F16 (bias 15): h_exp = exp - 127 + 15 = exp - 112.
        let h_exp = exp - 112;

        if h_exp >= 31 {
            // Exponent overflow -> ±Infinity.
            return Self(sign | 0x7C00);
        }

        if h_exp <= 0 {
            // Subnormal F16 or underflow to signed zero.
            if h_exp < -10 {
                // Strictly smaller than 0.5 * 2^-24: always rounds to ±0.
                return Self(sign);
            }
            // Restore implicit leading 1 bit of normalized F32 significand (24 bits total).
            let full_mant = mant | 0x0080_0000;
            let shift = (14 - h_exp) as u32; // shift in 14..=24
            let half = 1u32 << (shift - 1);
            let rem = full_mant & ((1u32 << shift) - 1);
            let lsb = (full_mant >> shift) & 1;
            let round_up = u32::from(rem > half || (rem == half && lsb == 1));
            let rounded = (full_mant >> shift) + round_up;
            // Note: if h_exp == 0 and rounded == 0x0400, bit 10 carries cleanly into h_exp = 1!
            return Self(sign | (rounded as u16));
        }

        // Normalized F16 (1 <= h_exp <= 30): shift 23-bit mantissa right by 13 with RNE.
        let rem = mant & 0x1FFF;
        let lsb = (mant >> 13) & 1;
        let round_up = u32::from(rem > 0x1000 || (rem == 0x1000 && lsb == 1));
        // Carry into exponent handles mantissa overflow (including h_exp=30 -> 31 = ±Inf).
        let combined = ((h_exp as u32) << 10) + (mant >> 13) + round_up;
        Self(sign | (combined as u16))
    }

    /// Exact lossless upcast from IEEE-754 `F16` to `f32`.
    #[inline]
    pub fn to_f32(self) -> f32 {
        let sign = ((self.0 & 0x8000) as u32) << 16;
        let exp = ((self.0 >> 10) & 0x1F) as u32;
        let mant = (self.0 & 0x03FF) as u32;

        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            // Subnormal F16: shift until implicit bit 10 (0x0400) is reached.
            let mut m = mant;
            let mut f32_exp: u32 = 127 - 14; // 113
            while (m & 0x0400) == 0 {
                m <<= 1;
                f32_exp -= 1;
            }
            let f32_mant = (m & 0x03FF) << 13;
            return f32::from_bits(sign | (f32_exp << 23) | f32_mant);
        }

        if exp == 31 {
            if mant == 0 {
                return f32::from_bits(sign | 0x7F80_0000);
            }
            return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
        }

        let f32_exp = (exp + 112) << 23;
        let f32_mant = mant << 13;
        f32::from_bits(sign | f32_exp | f32_mant)
    }
}

impl fmt::Debug for F16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "F16({:.6})", self.to_f32())
    }
}

/// Brain Floating Point (`bfloat16`: 1 sign, 8 exp, 7 mantissa).
#[repr(transparent)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct BF16(pub u16);

impl BF16 {
    /// Positive zero (`+0.0`).
    pub const ZERO: Self = Self(0x0000);
    /// Multiplicative identity (`1.0`).
    pub const ONE: Self = Self(0x3F80);

    /// Construct directly from raw `bfloat16` bits.
    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// Extract raw `bfloat16` bits.
    #[inline]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Convert `f32` to `BF16` using Round-to-Nearest-Even (RNE).
    #[inline]
    pub fn from_f32(val: f32) -> Self {
        let bits = val.to_bits();
        if val.is_nan() {
            // Force quiet-NaN bit (0x0040) so low-bit NaN payloads do not collapse to ±Inf.
            return Self(((bits >> 16) as u16) | 0x0040);
        }
        let lsb = (bits >> 16) & 1;
        let rounding_bias = 0x7FFF_u32 + lsb;
        Self((bits.wrapping_add(rounding_bias) >> 16) as u16)
    }

    /// Exact lossless upcast from `BF16` to `f32` (zero-extending low 16 mantissa bits).
    #[inline]
    pub fn to_f32(self) -> f32 {
        f32::from_bits((self.0 as u32) << 16)
    }
}

impl fmt::Debug for BF16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BF16({:.6})", self.to_f32())
    }
}

/// Read element `idx` from a validated raw tensor byte slice and upcast to `f32`.
#[inline]
pub fn read_elem_as_f32(bytes: &[u8], dtype: DType, idx: usize) -> f32 {
    match dtype {
        DType::F32 => {
            let off = idx * 4;
            let arr: [u8; 4] = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
            f32::from_le_bytes(arr)
        }
        DType::F16 => {
            let off = idx * 2;
            let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
            F16(bits).to_f32()
        }
        DType::BF16 => {
            let off = idx * 2;
            let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
            BF16(bits).to_f32()
        }
    }
}

/// Downcast `val` from `f32` into `dtype` and write at element `idx` in `bytes`.
#[inline]
pub fn write_elem_from_f32(bytes: &mut [u8], dtype: DType, idx: usize, val: f32) {
    match dtype {
        DType::F32 => {
            let off = idx * 4;
            bytes[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        DType::F16 => {
            let off = idx * 2;
            let bits = F16::from_f32(val).to_bits();
            bytes[off..off + 2].copy_from_slice(&bits.to_le_bytes());
        }
        DType::BF16 => {
            let off = idx * 2;
            let bits = BF16::from_f32(val).to_bits();
            bytes[off..off + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f16_special_values_and_subnormals() {
        assert_eq!(F16::from_f32(0.0).to_bits(), 0x0000);
        assert_eq!(F16::from_f32(-0.0).to_bits(), 0x8000);
        assert!(F16::from_f32(-0.0).to_f32().is_sign_negative());

        assert_eq!(F16::from_f32(1.0).to_bits(), 0x3C00);
        assert_eq!(F16::from_f32(-2.0).to_bits(), 0xC000);
        assert_eq!(F16::from_f32(65504.0).to_bits(), 0x7BFF);
        // Overflow beyond max normal -> +Inf
        assert_eq!(F16::from_f32(65520.0).to_bits(), 0x7C00);
        assert!(F16::from_f32(f32::INFINITY).to_f32().is_infinite());
        assert!(F16::from_f32(f32::NEG_INFINITY).to_f32().is_infinite());

        // Quiet NaN preservation (including low-bit NaN payload)
        let tricky_nan = f32::from_bits(0x7F80_0001);
        assert!(tricky_nan.is_nan());
        assert!(F16::from_f32(tricky_nan).to_f32().is_nan());

        // Smallest positive F16 subnormal: 2^-24
        let min_sub = 2.0_f32.powi(-24);
        let h_sub = F16::from_f32(min_sub);
        assert_eq!(h_sub.to_bits(), 0x0001);
        assert_eq!(h_sub.to_f32(), min_sub);

        // Exact half-way tie 0.5 * 2^-24 rounds to even (0)
        assert_eq!(F16::from_f32(2.0_f32.powi(-25)).to_bits(), 0x0000);
        // Slightly above half-way rounds up to 0x0001
        assert_eq!(F16::from_f32(2.0_f32.powi(-25) * 1.01).to_bits(), 0x0001);
    }

    #[test]
    fn test_bf16_round_to_nearest_even_and_nan() {
        assert_eq!(BF16::from_f32(0.0).to_bits(), 0x0000);
        assert_eq!(BF16::from_f32(-0.0).to_bits(), 0x8000);
        assert_eq!(BF16::from_f32(1.0).to_bits(), 0x3F80);
        assert_eq!(BF16::from_f32(1.0).to_f32(), 1.0);

        // Low-bit F32 NaN must NOT truncate to +Inf in BF16!
        let tricky_nan = f32::from_bits(0x7F80_0001);
        let bf_nan = BF16::from_f32(tricky_nan);
        assert!(bf_nan.to_f32().is_nan());

        // RNE tie check: 0x3F80_8000 (LSB=0 -> rounds down to 0x3F80)
        // vs 0x3F81_8000 (LSB=1 -> rounds up to 0x3F82)
        let tie_even = f32::from_bits(0x3F80_8000);
        let tie_odd = f32::from_bits(0x3F81_8000);
        assert_eq!(BF16::from_f32(tie_even).to_bits(), 0x3F80);
        assert_eq!(BF16::from_f32(tie_odd).to_bits(), 0x3F82);
    }
}
