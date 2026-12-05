use std::fmt;

use crate::dtype::PackT158Error;

/// Physical bit-packing layout decoupled from logical `t1.58` ternary semantics (`{-1, 0, +1}`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TernaryLayout {
    /// Dense 5-trits-per-byte base-3 encoding (`ceil(N / 5)` bytes, ~1.60 bits/weight).
    Radix3x5,
    /// 2-bit shift/mask layout (4 trits/byte: `00=0`, `01=+1`, `11=-1`, 2.00 bits/weight)
    /// minimizing register ALU unpack latency.
    TwoBitFast,
    /// Bitmap + sign sparse-ternary layout (`ceil(N/8)` nonzero bitmap + `ceil(nnz/8)` signs).
    /// Compresses strictly below 1.58 bits/weight whenever zero sparsity exceeds 37.5%.
    BitcosSparse,
}

impl TernaryLayout {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Radix3x5 => "radix3x5",
            Self::TwoBitFast => "twobit_fast",
            Self::BitcosSparse => "bitcos_sparse",
        }
    }
}

impl fmt::Display for TernaryLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Physical storage backing a `PackedT158` buffer under one of the three exact codecs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TernaryStorage {
    Radix3x5(Vec<u8>),
    TwoBitFast(Vec<u8>),
    BitcosSparse {
        nnz: usize,
        nonzero_bitmap: Vec<u8>,
        sign_bits: Vec<u8>,
    },
}

const POW3: [u8; 5] = [1, 3, 9, 27, 81];

/// Multi-layout bit-exact packed `t1.58` ternary tensor buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedT158 {
    len: usize,
    storage: TernaryStorage,
}

impl PackedT158 {
    /// Pack using the default dense `Radix3x5` codec (5 trits/byte).
    pub fn pack(trits: &[i8]) -> Result<Self, PackT158Error> {
        Self::pack_with_layout(trits, TernaryLayout::Radix3x5)
    }

    /// Pack trits in `{-1, 0, +1}` into the requested physical `TernaryLayout`.
    pub fn pack_with_layout(trits: &[i8], layout: TernaryLayout) -> Result<Self, PackT158Error> {
        for (idx, &t) in trits.iter().enumerate() {
            if t != -1 && t != 0 && t != 1 {
                return Err(PackT158Error::InvalidTrit {
                    index: idx,
                    value: t.to_string(),
                });
            }
        }
        let storage = match layout {
            TernaryLayout::Radix3x5 => {
                let mut bytes = Vec::with_capacity(trits.len().div_ceil(5));
                for chunk in trits.chunks(5) {
                    let mut acc = 0_u8;
                    for (slot, &trit) in chunk.iter().enumerate() {
                        let digit = (trit + 1) as u8;
                        acc += digit * POW3[slot];
                    }
                    bytes.push(acc);
                }
                TernaryStorage::Radix3x5(bytes)
            }
            TernaryLayout::TwoBitFast => {
                let mut bytes = vec![0_u8; trits.len().div_ceil(4)];
                for (idx, &trit) in trits.iter().enumerate() {
                    let code: u8 = match trit {
                        0 => 0b00,
                        1 => 0b01,
                        -1 => 0b11,
                        _ => 0b00,
                    };
                    bytes[idx / 4] |= code << ((idx % 4) * 2);
                }
                TernaryStorage::TwoBitFast(bytes)
            }
            TernaryLayout::BitcosSparse => {
                let mut nonzero_bitmap = vec![0_u8; trits.len().div_ceil(8)];
                let mut sign_vec = Vec::new();
                for (idx, &trit) in trits.iter().enumerate() {
                    if trit != 0 {
                        nonzero_bitmap[idx / 8] |= 1_u8 << (idx % 8);
                        sign_vec.push(trit > 0);
                    }
                }
                let nnz = sign_vec.len();
                let mut sign_bits = vec![0_u8; nnz.div_ceil(8)];
                for (k, &is_pos) in sign_vec.iter().enumerate() {
                    if is_pos {
                        sign_bits[k / 8] |= 1_u8 << (k % 8);
                    }
                }
                TernaryStorage::BitcosSparse {
                    nnz,
                    nonzero_bitmap,
                    sign_bits,
                }
            }
        };
        Ok(Self {
            len: trits.len(),
            storage,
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

    /// Threshold quantize `f32` values into `{-1, 0, +1}` with default `Radix3x5` layout.
    pub fn quantize_f32(values: &[f32]) -> Result<Self, PackT158Error> {
        Self::quantize_f32_with_layout(values, TernaryLayout::Radix3x5)
    }

    pub fn quantize_f32_with_layout(
        values: &[f32],
        layout: TernaryLayout,
    ) -> Result<Self, PackT158Error> {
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
        Self::pack_with_layout(&trits, layout)
    }

    pub fn convert_layout(&self, layout: TernaryLayout) -> Result<Self, PackT158Error> {
        let trits = self.unpack()?;
        Self::pack_with_layout(&trits, layout)
    }

    pub fn unpack(&self) -> Result<Vec<i8>, PackT158Error> {
        match &self.storage {
            TernaryStorage::Radix3x5(bytes) => {
                let mut out = Vec::with_capacity(self.len);
                for (byte_index, &byte) in bytes.iter().enumerate() {
                    if byte > 242 {
                        return Err(PackT158Error::InvalidPackedByte { byte_index, byte });
                    }
                    let mut rem = byte;
                    let remaining = self.len.saturating_sub(byte_index * 5).min(5);
                    for _ in 0..remaining {
                        let digit = rem % 3;
                        rem /= 3;
                        out.push((digit as i8) - 1);
                    }
                }
                Ok(out)
            }
            TernaryStorage::TwoBitFast(bytes) => {
                let mut out = Vec::with_capacity(self.len);
                for idx in 0..self.len {
                    let byte = *bytes.get(idx / 4).ok_or(PackT158Error::InvalidPackedByte {
                        byte_index: idx / 4,
                        byte: 0,
                    })?;
                    let code = (byte >> ((idx % 4) * 2)) & 0b11;
                    let trit = match code {
                        0b00 => 0_i8,
                        0b01 => 1_i8,
                        0b11 => -1_i8,
                        _ => {
                            return Err(PackT158Error::InvalidPackedByte {
                                byte_index: idx / 4,
                                byte,
                            });
                        }
                    };
                    out.push(trit);
                }
                Ok(out)
            }
            TernaryStorage::BitcosSparse {
                nnz,
                nonzero_bitmap,
                sign_bits,
            } => {
                let mut out = Vec::with_capacity(self.len);
                let mut nz_cursor = 0_usize;
                for idx in 0..self.len {
                    let bm_byte =
                        *nonzero_bitmap
                            .get(idx / 8)
                            .ok_or(PackT158Error::InvalidPackedByte {
                                byte_index: idx / 8,
                                byte: 0,
                            })?;
                    if ((bm_byte >> (idx % 8)) & 1) == 0 {
                        out.push(0);
                    } else {
                        let s_byte = *sign_bits.get(nz_cursor / 8).ok_or(
                            PackT158Error::InvalidPackedByte {
                                byte_index: nz_cursor / 8,
                                byte: 0,
                            },
                        )?;
                        let is_pos = ((s_byte >> (nz_cursor % 8)) & 1) != 0;
                        nz_cursor += 1;
                        out.push(if is_pos { 1 } else { -1 });
                    }
                }
                if nz_cursor != *nnz {
                    return Err(PackT158Error::InvalidPackedByte {
                        byte_index: 0,
                        byte: 0xFF,
                    });
                }
                Ok(out)
            }
        }
    }

    #[must_use]
    pub const fn layout(&self) -> TernaryLayout {
        match self.storage {
            TernaryStorage::Radix3x5(_) => TernaryLayout::Radix3x5,
            TernaryStorage::TwoBitFast(_) => TernaryLayout::TwoBitFast,
            TernaryStorage::BitcosSparse { .. } => TernaryLayout::BitcosSparse,
        }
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
        match &self.storage {
            TernaryStorage::Radix3x5(b) | TernaryStorage::TwoBitFast(b) => b.len(),
            TernaryStorage::BitcosSparse {
                nonzero_bitmap,
                sign_bits,
                ..
            } => nonzero_bitmap.len() + sign_bits.len(),
        }
    }

    /// Raw packed byte slice for contiguous byte layouts (`Radix3x5` and `TwoBitFast`),
    /// suitable for direct zero-copy upload to GPU HBM.
    #[must_use]
    pub fn storage_bytes_slice(&self) -> Option<&[u8]> {
        match &self.storage {
            TernaryStorage::Radix3x5(b) | TernaryStorage::TwoBitFast(b) => Some(b),
            TernaryStorage::BitcosSparse { .. } => None,
        }
    }

    /// Raw `(nnz, nonzero_bitmap, sign_bits)` slices for `BitcosSparse` GPU upload.
    #[must_use]
    pub fn bitcos_parts(&self) -> Option<(usize, &[u8], &[u8])> {
        match &self.storage {
            TernaryStorage::BitcosSparse {
                nnz,
                nonzero_bitmap,
                sign_bits,
            } => Some((*nnz, nonzero_bitmap, sign_bits)),
            TernaryStorage::Radix3x5(_) | TernaryStorage::TwoBitFast(_) => None,
        }
    }

    /// Effective bits per weight achieved by the active physical layout.
    #[must_use]
    pub fn effective_bits_per_weight(&self) -> f64 {
        if self.len == 0 {
            0.0
        } else {
            (self.byte_len() as f64 * 8.0) / (self.len as f64)
        }
    }

    pub fn verify(&self) -> Result<(), PackT158Error> {
        let _ = self.unpack()?;
        Ok(())
    }
}

/// First-class 2-bit unsigned quantized buffer (`u2`, values `0..=3`, 4 elements per byte).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedU2 {
    len: usize,
    bytes: Vec<u8>,
}

impl PackedU2 {
    pub fn pack(vals: &[u8]) -> Result<Self, PackT158Error> {
        let mut bytes = vec![0_u8; vals.len().div_ceil(4)];
        for (idx, &v) in vals.iter().enumerate() {
            if v > 3 {
                return Err(PackT158Error::InvalidTrit {
                    index: idx,
                    value: v.to_string(),
                });
            }
            bytes[idx / 4] |= v << ((idx % 4) * 2);
        }
        Ok(Self {
            len: vals.len(),
            bytes,
        })
    }

    pub fn quantize_f32(values: &[f32]) -> Result<Self, PackT158Error> {
        let mut q = Vec::with_capacity(values.len());
        for (idx, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(PackT158Error::NonFiniteFloat { index: idx });
            }
            let clamped = v.round().clamp(0.0, 3.0) as u8;
            q.push(clamped);
        }
        Self::pack(&q)
    }

    #[must_use]
    pub fn unpack(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.len);
        for idx in 0..self.len {
            let b = self.bytes.get(idx / 4).copied().unwrap_or(0);
            out.push((b >> ((idx % 4) * 2)) & 0b11);
        }
        out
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
}

/// OCP MXFP4 (E2M1) 4-bit floating-point buffer with per-block (16-element) FP32 scale.
///
/// Exact E2M1 magnitude table: `[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]`, bit 3 = sign.
/// 2 nibbles packed per byte (`ceil(N / 2)` nibble bytes + `ceil(N / 16)` block scales).
#[derive(Debug, Clone, PartialEq)]
pub struct PackedFp4 {
    len: usize,
    nibbles: Vec<u8>,
    block_scales: Vec<f32>,
}

pub const FP4_BLOCK_SIZE: usize = 16;
const E2M1_MAGS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

impl PackedFp4 {
    pub fn quantize_f32(values: &[f32]) -> Result<Self, PackT158Error> {
        for (idx, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(PackT158Error::NonFiniteFloat { index: idx });
            }
        }
        let num_blocks = values.len().div_ceil(FP4_BLOCK_SIZE);
        let mut block_scales = Vec::with_capacity(num_blocks);
        let mut nibbles = vec![0_u8; values.len().div_ceil(2)];

        for (blk_idx, chunk) in values.chunks(FP4_BLOCK_SIZE).enumerate() {
            let max_abs = chunk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
            let scale = if max_abs > 0.0 { max_abs / 6.0 } else { 1.0 };
            block_scales.push(scale);

            for (offset, &v) in chunk.iter().enumerate() {
                let global = blk_idx * FP4_BLOCK_SIZE + offset;
                let norm = v / scale;
                let sign_bit: u8 = if norm.is_sign_negative() && norm != 0.0 {
                    0b1000
                } else {
                    0
                };
                let mag = norm.abs();
                let mut best_code = 0_u8;
                let mut best_err = f32::INFINITY;
                for (code, &cand) in E2M1_MAGS.iter().enumerate() {
                    let err = (mag - cand).abs();
                    if err < best_err {
                        best_err = err;
                        best_code = code as u8;
                    }
                }
                let nib = sign_bit | best_code;
                if global.is_multiple_of(2) {
                    nibbles[global / 2] |= nib;
                } else {
                    nibbles[global / 2] |= nib << 4;
                }
            }
        }

        Ok(Self {
            len: values.len(),
            nibbles,
            block_scales,
        })
    }

    #[must_use]
    pub fn unpack_f32(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.len);
        for idx in 0..self.len {
            let byte = self.nibbles.get(idx / 2).copied().unwrap_or(0);
            let nib = if idx.is_multiple_of(2) {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            let mag = E2M1_MAGS[(nib & 0x07) as usize];
            let signed = if (nib & 0b1000) != 0 { -mag } else { mag };
            let scale = self
                .block_scales
                .get(idx / FP4_BLOCK_SIZE)
                .copied()
                .unwrap_or(1.0);
            out.push(signed * scale);
        }
        out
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
        self.nibbles.len() + self.block_scales.len() * 4
    }

    #[must_use]
    pub fn nibble_bytes(&self) -> usize {
        self.nibbles.len()
    }
}
