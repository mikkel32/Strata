use std::fmt;

use strata_syntax::ast::DTypeSyntax;

use crate::subbyte::FP4_BLOCK_SIZE;

/// First-class scalar and sub-byte element types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    Bf16,
    Fp8E4m3,
    Fp8E5m2,
    T1_58,
    U2,
    Fp4,
    I32,
}

impl DType {
    #[must_use]
    pub const fn from_syntax(syn: DTypeSyntax) -> Self {
        match syn {
            DTypeSyntax::F32 => Self::F32,
            DTypeSyntax::Bf16 => Self::Bf16,
            DTypeSyntax::Fp8E4m3 => Self::Fp8E4m3,
            DTypeSyntax::Fp8E5m2 => Self::Fp8E5m2,
            DTypeSyntax::T1_58 => Self::T1_58,
            DTypeSyntax::U2 => Self::U2,
            DTypeSyntax::Fp4 => Self::Fp4,
            DTypeSyntax::I32 => Self::I32,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Fp8E5m2 => "fp8_e5m2",
            Self::T1_58 => "t1.58",
            Self::U2 => "u2",
            Self::Fp4 => "fp4",
            Self::I32 => "i32",
        }
    }

    /// Returns true if floating-point arithmetic, matmul, and activations may execute directly.
    #[must_use]
    pub const fn is_compute_capable(self) -> bool {
        match self {
            Self::F32 | Self::Bf16 | Self::Fp8E4m3 | Self::Fp8E5m2 => true,
            Self::T1_58 | Self::U2 | Self::Fp4 | Self::I32 => false,
        }
    }

    /// Returns true if this dtype is a packed sub-byte storage format requiring register unpacking.
    #[must_use]
    pub const fn is_sub_byte(self) -> bool {
        match self {
            Self::T1_58 | Self::U2 | Self::Fp4 => true,
            Self::F32 | Self::Bf16 | Self::Fp8E4m3 | Self::Fp8E5m2 | Self::I32 => false,
        }
    }

    /// Returns true if this dtype participates in continuous differentiation (directly or via STE).
    #[must_use]
    pub const fn is_differentiable(self) -> bool {
        match self {
            Self::F32
            | Self::Bf16
            | Self::Fp8E4m3
            | Self::Fp8E5m2
            | Self::T1_58
            | Self::U2
            | Self::Fp4 => true,
            Self::I32 => false,
        }
    }

    /// Exact packed storage size in bytes for `num_elements` elements.
    #[must_use]
    pub const fn storage_bytes(self, num_elements: u64) -> u64 {
        match self {
            Self::F32 | Self::I32 => num_elements.saturating_mul(4),
            Self::Bf16 => num_elements.saturating_mul(2),
            Self::Fp8E4m3 | Self::Fp8E5m2 => num_elements,
            Self::T1_58 => num_elements.div_ceil(5),
            Self::U2 => num_elements.div_ceil(4),
            Self::Fp4 => num_elements.div_ceil(2).saturating_add(
                num_elements
                    .div_ceil(FP4_BLOCK_SIZE as u64)
                    .saturating_mul(4),
            ),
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
            Self::InvalidTrit { index, value } => {
                write!(f, "invalid sub-byte element `{value}` at index {index}")
            }
            Self::InvalidPackedByte { byte_index, byte } => write!(
                f,
                "corrupt packed sub-byte value {byte} at byte index {byte_index}"
            ),
            Self::NonFiniteFloat { index } => write!(
                f,
                "cannot quantize non-finite floating-point value at index {index}"
            ),
        }
    }
}
