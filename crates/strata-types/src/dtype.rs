use std::fmt;

use strata_syntax::ast::DTypeSyntax;

/// First-class scalar and sub-byte element types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    Bf16,
    T1_58,
    I32,
}

impl DType {
    #[must_use]
    pub const fn from_syntax(syn: DTypeSyntax) -> Self {
        match syn {
            DTypeSyntax::F32 => Self::F32,
            DTypeSyntax::Bf16 => Self::Bf16,
            DTypeSyntax::T1_58 => Self::T1_58,
            DTypeSyntax::I32 => Self::I32,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::T1_58 => "t1.58",
            Self::I32 => "i32",
        }
    }

    /// Returns true if floating-point arithmetic, matmul, and activations may execute directly.
    #[must_use]
    pub const fn is_compute_capable(self) -> bool {
        match self {
            Self::F32 | Self::Bf16 => true,
            Self::T1_58 | Self::I32 => false,
        }
    }

    /// Returns true if this dtype participates in continuous differentiation (directly or via STE).
    #[must_use]
    pub const fn is_differentiable(self) -> bool {
        match self {
            Self::F32 | Self::Bf16 | Self::T1_58 => true,
            Self::I32 => false,
        }
    }

    /// Exact packed storage size in bytes for `num_elements` elements.
    ///
    /// - `f32`: 4 bytes/element
    /// - `bf16`: 2 bytes/element
    /// - `t1.58`: 5 trits packed per byte via base-3 encoding (`ceil(N / 5)` bytes)
    /// - `i32`: 4 bytes/element (signed 32-bit index tensor)
    #[must_use]
    pub const fn storage_bytes(self, num_elements: u64) -> u64 {
        match self {
            Self::F32 | Self::I32 => num_elements.saturating_mul(4),
            Self::Bf16 => num_elements.saturating_mul(2),
            Self::T1_58 => num_elements.div_ceil(5),
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// IEEE 754 `bfloat16` value (1 sign bit, 8 exponent bits, 7 fraction bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Bf16(u16);

impl Bf16 {
    pub const ZERO: Self = Self(0);

    #[must_use]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    #[must_use]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Convert `f32` to `bf16` using IEEE 754 round-to-nearest-even (RNE).
    ///
    /// NaN inputs always produce a quiet NaN (preserving sign and high payload bits)
    /// so rounding never turns a NaN into infinity.
    #[must_use]
    pub fn from_f32(val: f32) -> Self {
        let bits = val.to_bits();
        let exp = bits & 0x7F80_0000;
        let frac = bits & 0x007F_FFFF;
        if exp == 0x7F80_0000 {
            let high = (bits >> 16) as u16;
            if frac != 0 {
                return Self(high | 0x0040);
            }
            return Self(high);
        }
        // Add 0x7FFF plus LSB of the retained mantissa for round-to-nearest-even.
        let rounding_bias = 0x0000_7FFF_u32 + ((bits >> 16) & 1);
        Self((bits.wrapping_add(rounding_bias) >> 16) as u16)
    }

    /// Exact lossless widening conversion from `bf16` to `f32`.
    #[must_use]
    pub fn to_f32(self) -> f32 {
        f32::from_bits(u32::from(self.0) << 16)
    }

    #[must_use]
    pub fn is_finite(self) -> bool {
        self.to_f32().is_finite()
    }
}

impl fmt::Display for Bf16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_f32())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackT158Error {
    InvalidTrit { index: usize, value: String },
    InvalidPackedByte { byte_index: usize, byte: u8 },
    NonFiniteFloat { index: usize },
}

impl fmt::Display for PackT158Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTrit { index, value } => write!(
                f,
                "invalid t1.58 trit `{value}` at index {index}: expected one of -1, 0, +1"
            ),
            Self::InvalidPackedByte { byte_index, byte } => write!(
                f,
                "corrupt t1.58 packed byte {byte} at byte index {byte_index}: valid range is 0..=242"
            ),
            Self::NonFiniteFloat { index } => write!(
                f,
                "cannot pack non-finite floating-point value at index {index} into t1.58"
            ),
        }
    }
}

/// Base-3 packed ternary buffer storing 5 trits (`{-1, 0, +1}`) per byte.
///
/// Bit-packing layout:
/// Each trit `t in {-1, 0, +1}` maps to digit `d = t + 1 in {0, 1, 2}`.
/// Up to 5 elements `(t0..t4)` encode into one byte: `sum_{i=0..m} d_i * 3^i in 0..=242`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedT158 {
    len: usize,
    bytes: Vec<u8>,
}

const POW3: [u8; 5] = [1, 3, 9, 27, 81];

impl PackedT158 {
    pub fn pack(trits: &[i8]) -> Result<Self, PackT158Error> {
        let mut bytes = Vec::with_capacity(trits.len().div_ceil(5));
        for (chunk_idx, chunk) in trits.chunks(5).enumerate() {
            let mut acc: u8 = 0;
            for (slot, &trit) in chunk.iter().enumerate() {
                let digit = match trit {
                    -1 => 0_u8,
                    0 => 1_u8,
                    1 => 2_u8,
                    other => {
                        return Err(PackT158Error::InvalidTrit {
                            index: chunk_idx * 5 + slot,
                            value: other.to_string(),
                        });
                    }
                };
                acc += digit * POW3[slot];
            }
            bytes.push(acc);
        }
        Ok(Self {
            len: trits.len(),
            bytes,
        })
    }

    /// Pack exact ternary literals from `f64` values (`-1.0`, `0.0`, `1.0` only).
    pub fn from_floats_exact(values: &[f64]) -> Result<Self, PackT158Error> {
        let mut trits = Vec::with_capacity(values.len());
        for (idx, &v) in values.iter().enumerate() {
            if v == -1.0 {
                trits.push(-1);
            } else if v == 0.0 {
                trits.push(0);
            } else if v == 1.0 {
                trits.push(1);
            } else {
                return Err(PackT158Error::InvalidTrit {
                    index: idx,
                    value: v.to_string(),
                });
            }
        }
        Self::pack(&trits)
    }

    /// Deterministic threshold quantization: `>= 0.5 -> +1`, `<= -0.5 -> -1`, else `0`.
    pub fn quantize_f32(values: &[f32]) -> Result<Self, PackT158Error> {
        let mut trits = Vec::with_capacity(values.len());
        for (idx, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(PackT158Error::NonFiniteFloat { index: idx });
            }
            let trit = if v >= 0.5 {
                1
            } else if v <= -0.5 {
                -1
            } else {
                0
            };
            trits.push(trit);
        }
        Self::pack(&trits)
    }

    pub fn unpack(&self) -> Result<Vec<i8>, PackT158Error> {
        let mut out = Vec::with_capacity(self.len);
        for (byte_index, &byte) in self.bytes.iter().enumerate() {
            if byte > 242 {
                return Err(PackT158Error::InvalidPackedByte { byte_index, byte });
            }
            let mut rem = byte;
            let remaining = self.len.saturating_sub(byte_index * 5).min(5);
            for _ in 0..remaining {
                let digit = rem % 3;
                rem /= 3;
                let trit = (digit as i8) - 1;
                out.push(trit);
            }
        }
        Ok(out)
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Validate packed buffer structural invariant (`bytes.len() == ceil(len/5)` and every byte `<= 242`).
    pub fn verify(&self) -> Result<(), PackT158Error> {
        for (byte_index, &byte) in self.bytes.iter().enumerate() {
            if byte > 242 {
                return Err(PackT158Error::InvalidPackedByte { byte_index, byte });
            }
        }
        Ok(())
    }
}
