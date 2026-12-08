use std::fmt;

use strata_syntax::ast::DTypeSyntax;

use crate::subbyte::FP4_BLOCK_SIZE;

/// VRAM-resident base plane encoding for [`DType::BitPlane`] residual decomposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BasePlane {
    /// Sparse 1.58-bit `BitcosSparse` ternary base plane (~1.5 bpw, fits 35B in 6.5 GiB VRAM).
    TernaryBitcos,
    /// Asymmetric 2-bit group-32 base plane (8B payload + 4B `(scale, min)` per 32 weights = 3.0 bpw).
    TwoBitG32,
    /// Asymmetric 3-bit group-32 base plane (12B payload + 4B `(scale, min)` = 16B `v4.u32` / 32 weights = 4.0 bpw).
    ThreeBitG32,
}

impl BasePlane {
    #[must_use]
    pub const fn bits(self) -> u32 {
        match self {
            Self::TernaryBitcos => 2,
            Self::TwoBitG32 => 2,
            Self::ThreeBitG32 => 3,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TernaryBitcos => "t1.58",
            Self::TwoBitG32 => "b2g32",
            Self::ThreeBitG32 => "b3g32",
        }
    }

    #[must_use]
    pub const fn storage_bytes(self, num_elements: u64) -> u64 {
        let blocks32 = num_elements.div_ceil(32);
        match self {
            Self::TernaryBitcos => num_elements.div_ceil(5),
            // 8B 2-bit payload + 4B (s_f16, m_f16) per 32-element block
            Self::TwoBitG32 => blocks32.saturating_mul(12),
            // 12B 3-bit payload + 4B (s_f16, m_f16) = 16B aligned v4.u32 per 32-element block
            Self::ThreeBitG32 => blocks32.saturating_mul(16),
        }
    }
}

/// Host-RAM / NVMe exact residual plane encoding for [`DType::BitPlane`].
///
/// Reuses the base plane's group-32 scale so reconstructing `W_base + dW_res` is bit-for-bit
/// identical (`0.00e0` diff) to the exact `(base_bits + res_bits)` full weight grid!
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResidualPlane {
    /// 2-bit exact residual plane (8B / 32 weights).
    TwoBitExact,
    /// 3-bit exact residual plane (12B / 32 weights).
    ThreeBitExact,
    /// 4-bit exact residual plane (16B aligned `v4.u32` / 32 weights, 0 scale bytes!).
    FourBitExact,
    /// 5-bit exact residual plane (20B / 32 weights, 0 scale bytes!).
    FiveBitExact,
}

impl ResidualPlane {
    #[must_use]
    pub const fn bits(self) -> u32 {
        match self {
            Self::TwoBitExact => 2,
            Self::ThreeBitExact => 3,
            Self::FourBitExact => 4,
            Self::FiveBitExact => 5,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TwoBitExact => "r2",
            Self::ThreeBitExact => "r3",
            Self::FourBitExact => "r4",
            Self::FiveBitExact => "r5",
        }
    }

    #[must_use]
    pub const fn storage_bytes(self, num_elements: u64) -> u64 {
        let blocks32 = num_elements.div_ceil(32);
        match self {
            Self::TwoBitExact => blocks32.saturating_mul(8),
            Self::ThreeBitExact => blocks32.saturating_mul(12),
            Self::FourBitExact => blocks32.saturating_mul(16),
            Self::FiveBitExact => blocks32.saturating_mul(20),
        }
    }
}

/// First-class scalar, sub-byte, and exact residual bit-plane element types.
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
    /// Exact multi-plane decomposed weight: `W_full = W_base (VRAM) + dW_res (Host/NVMe)`.
    BitPlane {
        base: BasePlane,
        residual: ResidualPlane,
    },
    /// Milestone 81: On-the-fly procedurally synthesized weight (`W = sum_p (A_p x B_p) + U V^T + gamma * MicroHash_theta`).
    /// Zero dense HBM weights stored; synthesized purely in registers/SRAM inside the GEMM K-loop!
    ProceduralWeight {
        kron_terms: u16,
        rank: u16,
        hash_bits: u8,
    },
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
            Self::BitPlane { base, residual } => match (base, residual) {
                (BasePlane::ThreeBitG32, ResidualPlane::FourBitExact) => "bitplane<b3g32,r4>",
                (BasePlane::TwoBitG32, ResidualPlane::FourBitExact) => "bitplane<b2g32,r4>",
                (BasePlane::ThreeBitG32, ResidualPlane::FiveBitExact) => "bitplane<b3g32,r5>",
                (BasePlane::TwoBitG32, ResidualPlane::TwoBitExact) => "bitplane<b2g32,r2>",
                (BasePlane::TwoBitG32, ResidualPlane::ThreeBitExact) => "bitplane<b2g32,r3>",
                (BasePlane::TwoBitG32, ResidualPlane::FiveBitExact) => "bitplane<b2g32,r5>",
                (BasePlane::ThreeBitG32, ResidualPlane::TwoBitExact) => "bitplane<b3g32,r2>",
                (BasePlane::ThreeBitG32, ResidualPlane::ThreeBitExact) => "bitplane<b3g32,r3>",
                (BasePlane::TernaryBitcos, ResidualPlane::TwoBitExact) => "bitplane<t1.58,r2>",
                (BasePlane::TernaryBitcos, ResidualPlane::ThreeBitExact) => "bitplane<t1.58,r3>",
                (BasePlane::TernaryBitcos, ResidualPlane::FourBitExact) => "bitplane<t1.58,r4>",
                (BasePlane::TernaryBitcos, ResidualPlane::FiveBitExact) => "bitplane<t1.58,r5>",
            },
            Self::ProceduralWeight { .. } => "procedural_weight",
        }
    }

    /// Returns true if floating-point arithmetic, matmul, and activations may execute directly.
    #[must_use]
    pub const fn is_compute_capable(self) -> bool {
        match self {
            Self::F32 | Self::Bf16 | Self::Fp8E4m3 | Self::Fp8E5m2 => true,
            Self::T1_58
            | Self::U2
            | Self::Fp4
            | Self::I32
            | Self::BitPlane { .. }
            | Self::ProceduralWeight { .. } => false,
        }
    }

    /// Returns true if this dtype is a packed sub-byte storage format requiring register unpacking.
    #[must_use]
    pub const fn is_sub_byte(self) -> bool {
        match self {
            Self::T1_58
            | Self::U2
            | Self::Fp4
            | Self::BitPlane { .. }
            | Self::ProceduralWeight { .. } => true,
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
            | Self::Fp4
            | Self::BitPlane { .. }
            | Self::ProceduralWeight { .. } => true,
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
            Self::BitPlane { base, residual } => base
                .storage_bytes(num_elements)
                .saturating_add(residual.storage_bytes(num_elements)),
            Self::ProceduralWeight {
                kron_terms,
                rank,
                hash_bits,
            } => {
                // FP16 procedural factors: A+B (`2*P*sqrt(NK)`), U+V (`2*R*sqrt(NK)`), theta (`1<<hash_bits`)
                let side = num_elements.isqrt();
                let kron_bytes = side.saturating_mul(kron_terms as u64).saturating_mul(4);
                let lr_bytes = side.saturating_mul(rank as u64).saturating_mul(4);
                let hb = if hash_bits > 20 { 20 } else { hash_bits };
                let hash_bytes = (1u64 << hb).saturating_mul(2);
                kron_bytes
                    .saturating_add(lr_bytes)
                    .saturating_add(hash_bytes)
            }
        }
    }

    /// VRAM-resident base-plane byte footprint for [`DType::BitPlane`] (equals `storage_bytes` for other dtypes).
    #[must_use]
    pub const fn vram_base_storage_bytes(self, num_elements: u64) -> u64 {
        match self {
            Self::BitPlane { base, .. } => base.storage_bytes(num_elements),
            other => other.storage_bytes(num_elements),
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
