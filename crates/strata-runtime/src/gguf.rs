//! Milestone 52 — Pure-Rust `GGUF` v3 Binary Parser, Dequantizer & Fixture Writer.
//!
//! Zero external dependencies, zero `unwrap()`/`expect()`/`panic!()`, exact llama.cpp GGUF v3 layout:
//! - Magic: `b"GGUF"` (`0x46554747`), Version: `2` or `3`.
//! - Supports all 13 GGUF metadata value types (`U8..F64`, `Bool`, `String`, `Array`).
//! - Supports exact dequantization of real production weight types:
//!   - `F32` (0), `F16` (1), `BF16` (30)
//!   - `Q8_0` (8): 32-element block (`f16 d` + `32 x i8`)
//!   - `Q4_K` (12): 256-element K-quant super-block (`f16 d, f16 dmin, u8 scales[12], u8 qs[128]`)
//!   - `Q5_K` (13): 256-element K-quant super-block (`f16 d, f16 dmin, u8 scales[12], u8 qh[32], u8 qs[128]`)
//!   - `Q6_K` (14): 256-element K-quant super-block (`u8 ql[128], u8 qh[64], i8 scales[16], f16 d`)
//!   - `IQ4_XS` (23): 256-element non-linear K-quant (`f16 d, u16 scales_h, u8 scales_l[4], u8 qs[128]`)

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use strata_types::Bf16;

use crate::RuntimeError;
use crate::cpu_cold_moe::f16_bits_to_f32;

/// GGUF magic bytes (`"GGUF"`).
pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
/// Default GGUF tensor data alignment (32 bytes per llama.cpp spec).
pub const GGUF_DEFAULT_ALIGNMENT: usize = 32;

/// Exact llama.cpp 16-entry non-linear 4-bit codebook used by `IQ4_XS` / `IQ4_NL`.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Supported GGUF tensor storage types (`ggml_type` IDs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufTensorType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq4Xs,
    Bf16,
}

impl GgufTensorType {
    pub fn from_u32(id: u32) -> Result<Self, RuntimeError> {
        match id {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            23 => Ok(Self::Iq4Xs),
            30 => Ok(Self::Bf16),
            other => Err(RuntimeError::InvalidArgument(format!(
                "unsupported GGUF tensor type id `{other}`"
            ))),
        }
    }

    #[must_use]
    pub const fn to_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Iq4Xs => 23,
            Self::Bf16 => 30,
        }
    }

    #[must_use]
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 => 32,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Iq4Xs => 256,
        }
    }

    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Iq4Xs => 136,
        }
    }
}

/// Typed GGUF metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(u64::from(v)),
            Self::U16(v) => Some(u64::from(v)),
            Self::U32(v) => Some(u64::from(v)),
            Self::U64(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            Self::I8(_)
            | Self::I16(_)
            | Self::I32(_)
            | Self::I64(_)
            | Self::F32(_)
            | Self::F64(_)
            | Self::Bool(_)
            | Self::String(_)
            | Self::Array(_) => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            Self::U8(_)
            | Self::I8(_)
            | Self::U16(_)
            | Self::I16(_)
            | Self::U32(_)
            | Self::I32(_)
            | Self::F32(_)
            | Self::Bool(_)
            | Self::Array(_)
            | Self::U64(_)
            | Self::I64(_)
            | Self::F64(_) => None,
        }
    }

    #[must_use]
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U8(v) => Some(f32::from(v)),
            Self::I8(v) => Some(f32::from(v)),
            Self::U16(v) => Some(f32::from(v)),
            Self::I16(v) => Some(f32::from(v)),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            Self::U64(v) => Some(v as f32),
            Self::I64(v) => Some(v as f32),
            Self::Bool(_) | Self::String(_) | Self::Array(_) => None,
        }
    }

    #[must_use]
    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            Self::U8(_)
            | Self::I8(_)
            | Self::U16(_)
            | Self::I16(_)
            | Self::U32(_)
            | Self::I32(_)
            | Self::F32(_)
            | Self::Bool(_)
            | Self::String(_)
            | Self::U64(_)
            | Self::I64(_)
            | Self::F64(_) => None,
        }
    }
}

/// Parsed tensor descriptor & payload inside a GGUF file.
#[derive(Debug, Clone)]
pub struct GgufTensor {
    pub name: String,
    /// Shape in standard row-major order (`[outer, ..., inner]`, reversed from GGUF's inner-first `ne`).
    pub shape: Vec<usize>,
    pub ggml_type: GgufTensorType,
    pub raw_bytes: Vec<u8>,
}

impl GgufTensor {
    /// Total element count.
    #[must_use]
    pub fn num_elems(&self) -> usize {
        self.shape.iter().copied().product::<usize>()
    }

    /// Exact dequantization to FP32 according to the llama.cpp GGUF v3 block specification.
    pub fn dequantize_f32(&self) -> Result<Vec<f32>, RuntimeError> {
        let n = self.num_elems();
        let blk_e = self.ggml_type.block_elems();
        let blk_b = self.ggml_type.block_bytes();
        if !n.is_multiple_of(blk_e) {
            return Err(RuntimeError::InvalidArgument(format!(
                "GGUF tensor `{}` length {n} not divisible by block size {blk_e}",
                self.name
            )));
        }
        let n_blocks = n / blk_e;
        if self.raw_bytes.len() < n_blocks * blk_b {
            return Err(RuntimeError::InvalidArgument(format!(
                "GGUF tensor `{}` truncated: need {} bytes, got {}",
                self.name,
                n_blocks * blk_b,
                self.raw_bytes.len()
            )));
        }
        let mut out = vec![0.0f32; n];
        match self.ggml_type {
            GgufTensorType::F32 => {
                for (dst, &src) in out.iter_mut().zip(self.raw_bytes.as_chunks::<4>().0) {
                    *dst = f32::from_le_bytes(src);
                }
            }
            GgufTensorType::F16 => {
                for (dst, &src) in out.iter_mut().zip(self.raw_bytes.as_chunks::<2>().0) {
                    *dst = f16_bits_to_f32(u16::from_le_bytes(src));
                }
            }
            GgufTensorType::Bf16 => {
                for (dst, &src) in out.iter_mut().zip(self.raw_bytes.as_chunks::<2>().0) {
                    *dst = Bf16::from_bits(u16::from_le_bytes(src)).to_f32();
                }
            }
            GgufTensorType::Q4_0 => {
                for b in 0..n_blocks {
                    let blk = &self.raw_bytes[b * 18..(b + 1) * 18];
                    let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for j in 0..16 {
                        let lo = i32::from(blk[2 + j] & 0x0f) - 8;
                        let hi = i32::from(blk[2 + j] >> 4) - 8;
                        out[b * 32 + j] = d * (lo as f32);
                        out[b * 32 + 16 + j] = d * (hi as f32);
                    }
                }
            }
            GgufTensorType::Q4_1 => {
                for b in 0..n_blocks {
                    let blk = &self.raw_bytes[b * 20..(b + 1) * 20];
                    let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let m = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                    for j in 0..16 {
                        let lo = f32::from(blk[4 + j] & 0x0f);
                        let hi = f32::from(blk[4 + j] >> 4);
                        out[b * 32 + j] = d * lo + m;
                        out[b * 32 + 16 + j] = d * hi + m;
                    }
                }
            }
            GgufTensorType::Q5_0 => {
                for b in 0..n_blocks {
                    let blk = &self.raw_bytes[b * 22..(b + 1) * 22];
                    let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                    for j in 0..16 {
                        let xh0 = ((qh >> j) & 1) << 4;
                        let xh1 = ((qh >> (j + 16)) & 1) << 4;
                        let x0 = (u32::from(blk[6 + j] & 0x0f) | xh0) as i32 - 16;
                        let x1 = (u32::from(blk[6 + j] >> 4) | xh1) as i32 - 16;
                        out[b * 32 + j] = d * (x0 as f32);
                        out[b * 32 + 16 + j] = d * (x1 as f32);
                    }
                }
            }
            GgufTensorType::Q5_1 => {
                for b in 0..n_blocks {
                    let blk = &self.raw_bytes[b * 24..(b + 1) * 24];
                    let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let m = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                    let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                    for j in 0..16 {
                        let xh0 = ((qh >> j) & 1) << 4;
                        let xh1 = ((qh >> (j + 16)) & 1) << 4;
                        let x0 = (u32::from(blk[8 + j] & 0x0f) | xh0) as f32;
                        let x1 = (u32::from(blk[8 + j] >> 4) | xh1) as f32;
                        out[b * 32 + j] = d * x0 + m;
                        out[b * 32 + 16 + j] = d * x1 + m;
                    }
                }
            }
            GgufTensorType::Q8_0 => {
                for b in 0..n_blocks {
                    let blk = &self.raw_bytes[b * 34..(b + 1) * 34];
                    let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for j in 0..32 {
                        out[b * 32 + j] = d * f32::from(blk[2 + j] as i8);
                    }
                }
            }
            GgufTensorType::Q2K => {
                for b in 0..n_blocks {
                    dequant_q2_k_block(
                        &self.raw_bytes[b * 84..(b + 1) * 84],
                        &mut out[b * 256..(b + 1) * 256],
                    );
                }
            }
            GgufTensorType::Q3K => {
                for b in 0..n_blocks {
                    dequant_q3_k_block(
                        &self.raw_bytes[b * 110..(b + 1) * 110],
                        &mut out[b * 256..(b + 1) * 256],
                    );
                }
            }
            GgufTensorType::Q4K => {
                for b in 0..n_blocks {
                    dequant_q4_k_block(
                        &self.raw_bytes[b * 144..(b + 1) * 144],
                        &mut out[b * 256..(b + 1) * 256],
                    );
                }
            }
            GgufTensorType::Q5K => {
                for b in 0..n_blocks {
                    dequant_q5_k_block(
                        &self.raw_bytes[b * 176..(b + 1) * 176],
                        &mut out[b * 256..(b + 1) * 256],
                    );
                }
            }
            GgufTensorType::Q6K => {
                for b in 0..n_blocks {
                    dequant_q6_k_block(
                        &self.raw_bytes[b * 210..(b + 1) * 210],
                        &mut out[b * 256..(b + 1) * 256],
                    );
                }
            }
            GgufTensorType::Iq4Xs => {
                for b in 0..n_blocks {
                    dequant_iq4_xs_block(
                        &self.raw_bytes[b * 136..(b + 1) * 136],
                        &mut out[b * 256..(b + 1) * 256],
                    );
                }
            }
        }
        Ok(out)
    }
}

fn dequant_q2_k_block(blk: &[u8], out: &mut [f32]) {
    let scales = &blk[0..16];
    let qs = &blk[16..80];
    let d = f16_bits_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
    let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
    let mut y_off = 0usize;
    let mut is = 0usize;
    for n in 0..2 {
        let q = &qs[n * 32..(n + 1) * 32];
        for shift in [0u8, 2, 4, 6] {
            let sc1 = scales[is];
            let dl1 = d * f32::from(sc1 & 0x0f);
            let ml1 = dmin * f32::from(sc1 >> 4);
            for l in 0..16 {
                out[y_off + l] = dl1 * f32::from((q[l] >> shift) & 3) - ml1;
            }
            let sc2 = scales[is + 1];
            let dl2 = d * f32::from(sc2 & 0x0f);
            let ml2 = dmin * f32::from(sc2 >> 4);
            for l in 0..16 {
                out[y_off + 16 + l] = dl2 * f32::from((q[16 + l] >> shift) & 3) - ml2;
            }
            y_off += 32;
            is += 2;
        }
    }
}

fn dequant_q3_k_block(blk: &[u8], out: &mut [f32]) {
    let hmask = &blk[0..32];
    let qs = &blk[32..96];
    let sc_bytes = &blk[96..108];
    let d_all = f16_bits_to_f32(u16::from_le_bytes([blk[108], blk[109]]));
    let mut scales = [0i8; 16];
    for j in 0..4 {
        let lo = sc_bytes[j] & 0x0f;
        let hi = (sc_bytes[8 + j] & 0x03) << 4;
        scales[j] = ((lo | hi) as i8) - 32;
        let lo2 = sc_bytes[j + 4] & 0x0f;
        let hi2 = ((sc_bytes[8 + j] >> 2) & 0x03) << 4;
        scales[j + 4] = ((lo2 | hi2) as i8) - 32;
        let lo3 = sc_bytes[j] >> 4;
        let hi3 = ((sc_bytes[8 + j] >> 4) & 0x03) << 4;
        scales[j + 8] = ((lo3 | hi3) as i8) - 32;
        let lo4 = sc_bytes[j + 4] >> 4;
        let hi4 = ((sc_bytes[8 + j] >> 6) & 0x03) << 4;
        scales[j + 12] = ((lo4 | hi4) as i8) - 32;
    }
    let mut y_off = 0usize;
    let mut is = 0usize;
    let mut m: u8 = 1;
    for n in 0..2 {
        let q = &qs[n * 32..(n + 1) * 32];
        for shift in [0u8, 2, 4, 6] {
            let dl1 = d_all * f32::from(scales[is]);
            for l in 0..16 {
                let q2 = i32::from((q[l] >> shift) & 3);
                let h = if (hmask[l] & m) != 0 { 0 } else { 4 };
                out[y_off + l] = dl1 * ((q2 - h) as f32);
            }
            let dl2 = d_all * f32::from(scales[is + 1]);
            for l in 0..16 {
                let q2 = i32::from((q[16 + l] >> shift) & 3);
                let h = if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                out[y_off + 16 + l] = dl2 * ((q2 - h) as f32);
            }
            y_off += 32;
            is += 2;
            m = m.wrapping_shl(1);
        }
    }
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        let mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (sc, mn)
    }
}

fn dequant_q4_k_block(blk: &[u8], out: &mut [f32]) {
    let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
    let scales = &blk[4..16];
    let qs = &blk[16..144];
    let mut is = 0usize;
    let mut q_off = 0usize;
    let mut y_off = 0usize;
    for _ in 0..4 {
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d1 = d * f32::from(sc1);
        let dm1 = dmin * f32::from(m1);
        let d2 = d * f32::from(sc2);
        let dm2 = dmin * f32::from(m2);
        for l in 0..32 {
            out[y_off + l] = d1 * f32::from(qs[q_off + l] & 0x0f) - dm1;
        }
        for l in 0..32 {
            out[y_off + 32 + l] = d2 * f32::from(qs[q_off + l] >> 4) - dm2;
        }
        q_off += 32;
        y_off += 64;
        is += 2;
    }
}

fn dequant_q5_k_block(blk: &[u8], out: &mut [f32]) {
    let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
    let scales = &blk[4..16];
    let qh = &blk[16..48];
    let qs = &blk[48..176];
    let mut is = 0usize;
    let mut u1: u8 = 1;
    let mut u2: u8 = 2;
    for chunk in 0..4 {
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d1 = d * f32::from(sc1);
        let dm1 = dmin * f32::from(m1);
        let d2 = d * f32::from(sc2);
        let dm2 = dmin * f32::from(m2);
        let ql = &qs[chunk * 32..(chunk + 1) * 32];
        for l in 0..32 {
            let hi1 = if (qh[l] & u1) != 0 { 16u8 } else { 0u8 };
            let hi2 = if (qh[l] & u2) != 0 { 16u8 } else { 0u8 };
            out[chunk * 64 + l] = d1 * f32::from((ql[l] & 0x0f) + hi1) - dm1;
            out[chunk * 64 + 32 + l] = d2 * f32::from((ql[l] >> 4) + hi2) - dm2;
        }
        u1 <<= 2;
        u2 <<= 2;
        is += 2;
    }
}

fn dequant_q6_k_block(blk: &[u8], out: &mut [f32]) {
    let ql = &blk[0..128];
    let qh = &blk[128..192];
    let sc = &blk[192..208];
    let d = f16_bits_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
    for half in 0..2 {
        let ql_h = &ql[half * 64..(half + 1) * 64];
        let qh_h = &qh[half * 32..(half + 1) * 32];
        let sc_h = &sc[half * 8..(half + 1) * 8];
        let y_h = &mut out[half * 128..(half + 1) * 128];
        for l in 0..32 {
            let is = l / 16;
            let q1 = (((ql_h[l] & 0x0f) | ((qh_h[l] & 0x03) << 4)) as i32) - 32;
            let q2 = (((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 0x03) << 4)) as i32) - 32;
            let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i32) - 32;
            let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i32) - 32;
            y_h[l] = d * f32::from(sc_h[is] as i8) * (q1 as f32);
            y_h[l + 32] = d * f32::from(sc_h[is + 2] as i8) * (q2 as f32);
            y_h[l + 64] = d * f32::from(sc_h[is + 4] as i8) * (q3 as f32);
            y_h[l + 96] = d * f32::from(sc_h[is + 6] as i8) * (q4 as f32);
        }
    }
}

fn dequant_iq4_xs_block(blk: &[u8], out: &mut [f32]) {
    let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
    let scales_l = &blk[4..8];
    let qs = &blk[8..136];
    for ib in 0..8 {
        let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32)
            | ((((scales_h >> (2 * ib)) & 0x03) as i32) << 4);
        let dl = d * ((ls - 32) as f32);
        let q = &qs[ib * 16..(ib + 1) * 16];
        for j in 0..16 {
            out[ib * 32 + j] = dl * f32::from(KVALUES_IQ4NL[(q[j] & 0x0f) as usize]);
            out[ib * 32 + 16 + j] = dl * f32::from(KVALUES_IQ4NL[(q[j] >> 4) as usize]);
        }
    }
}

/// Parsed GGUF v2/v3 file.
#[derive(Debug, Clone)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: usize,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: BTreeMap<String, GgufTensor>,
}

struct BinCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinCursor<'a> {
    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], RuntimeError> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            RuntimeError::InvalidArgument("GGUF cursor offset overflow".to_owned())
        })?;
        if end > self.data.len() {
            return Err(RuntimeError::InvalidArgument(format!(
                "GGUF unexpected EOF at byte {} (needed {n}, len {})",
                self.pos,
                self.data.len()
            )));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, RuntimeError> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, RuntimeError> {
        let b = self.read_exact(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, RuntimeError> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, RuntimeError> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_string(&mut self) -> Result<String, RuntimeError> {
        let len = usize::try_from(self.read_u64()?)
            .map_err(|_| RuntimeError::InvalidArgument("GGUF string len overflow".to_owned()))?;
        let raw = self.read_exact(len)?;
        String::from_utf8(raw.to_vec())
            .map_err(|e| RuntimeError::InvalidArgument(format!("invalid UTF-8 in GGUF: {e}")))
    }

    fn read_value(&mut self, vtype: u32) -> Result<GgufValue, RuntimeError> {
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_u8()? as i8)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_u16()? as i16)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_u32()? as i32)),
            6 => Ok(GgufValue::F32(f32::from_bits(self.read_u32()?))),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => {
                let elem_ty = self.read_u32()?;
                let len = usize::try_from(self.read_u64()?).map_err(|_| {
                    RuntimeError::InvalidArgument("GGUF array len overflow".to_owned())
                })?;
                let mut arr = Vec::with_capacity(len.min(65536));
                for _ in 0..len {
                    arr.push(self.read_value(elem_ty)?);
                }
                Ok(GgufValue::Array(arr))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_u64()? as i64)),
            12 => Ok(GgufValue::F64(f64::from_bits(self.read_u64()?))),
            other => Err(RuntimeError::InvalidArgument(format!(
                "unknown GGUF metadata value type `{other}`"
            ))),
        }
    }
}

impl GgufFile {
    /// Parse a GGUF v2/v3 file from raw bytes.
    pub fn from_bytes(data: &[u8]) -> Result<Self, RuntimeError> {
        let mut c = BinCursor { data, pos: 0 };
        let magic = c.read_exact(4)?;
        if magic != GGUF_MAGIC {
            return Err(RuntimeError::InvalidArgument(
                "invalid GGUF magic header".to_owned(),
            ));
        }
        let version = c.read_u32()?;
        if version != 2 && version != 3 {
            return Err(RuntimeError::InvalidArgument(format!(
                "unsupported GGUF version {version} (expected 2 or 3)"
            )));
        }
        let n_tensors = usize::try_from(c.read_u64()?)
            .map_err(|_| RuntimeError::InvalidArgument("GGUF tensor count overflow".to_owned()))?;
        let n_kv = usize::try_from(c.read_u64()?)
            .map_err(|_| RuntimeError::InvalidArgument("GGUF kv count overflow".to_owned()))?;
        let mut metadata = BTreeMap::new();
        for _ in 0..n_kv {
            let key = c.read_string()?;
            let vtype = c.read_u32()?;
            let val = c.read_value(vtype)?;
            metadata.insert(key, val);
        }
        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&a| a >= 1 && a.is_power_of_two())
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);

        let mut infos = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = c.read_string()?;
            let n_dims = c.read_u32()? as usize;
            let mut ne = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let d = usize::try_from(c.read_u64()?).map_err(|_| {
                    RuntimeError::InvalidArgument("GGUF tensor dim overflow".to_owned())
                })?;
                ne.push(d);
            }
            // GGUF stores dimensions inner-first (`ne[0]` = columns); reverse to row-major `[rows, cols]`.
            ne.reverse();
            let ggml_type = GgufTensorType::from_u32(c.read_u32()?)?;
            let offset = usize::try_from(c.read_u64()?).map_err(|_| {
                RuntimeError::InvalidArgument("GGUF tensor offset overflow".to_owned())
            })?;
            infos.push((name, ne, ggml_type, offset));
        }

        let data_base = c.pos.div_ceil(alignment) * alignment;
        let mut tensors = BTreeMap::new();
        for (name, shape, ggml_type, rel_off) in infos {
            let elems: usize = shape.iter().copied().product();
            let blk_e = ggml_type.block_elems();
            let blk_b = ggml_type.block_bytes();
            if !elems.is_multiple_of(blk_e) {
                return Err(RuntimeError::InvalidArgument(format!(
                    "GGUF tensor `{name}` elems {elems} not divisible by block {blk_e}"
                )));
            }
            let byte_len = (elems / blk_e) * blk_b;
            let start = data_base.checked_add(rel_off).ok_or_else(|| {
                RuntimeError::InvalidArgument("GGUF tensor start overflow".to_owned())
            })?;
            let end = start.checked_add(byte_len).ok_or_else(|| {
                RuntimeError::InvalidArgument("GGUF tensor end overflow".to_owned())
            })?;
            if end > data.len() {
                return Err(RuntimeError::InvalidArgument(format!(
                    "GGUF tensor `{name}` range [{start}..{end}) exceeds file len {}",
                    data.len()
                )));
            }
            tensors.insert(
                name.clone(),
                GgufTensor {
                    name,
                    shape,
                    ggml_type,
                    raw_bytes: data[start..end].to_vec(),
                },
            );
        }

        Ok(Self {
            version,
            alignment,
            metadata,
            tensors,
        })
    }

    /// Read and parse a GGUF file from disk.
    pub fn read_from_path(path: &Path) -> Result<Self, RuntimeError> {
        let bytes = fs::read(path).map_err(|e| {
            RuntimeError::InvalidArgument(format!("failed to read GGUF `{}`: {e}", path.display()))
        })?;
        Self::from_bytes(&bytes)
    }

    /// Serialize a valid GGUF v3 binary file (with 32-byte alignment) for fixtures & round-trip tests.
    pub fn to_bytes(&self) -> Result<Vec<u8>, RuntimeError> {
        let align = self.alignment.max(GGUF_DEFAULT_ALIGNMENT);
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());

        for (k, v) in &self.metadata {
            write_gguf_string(&mut out, k);
            write_gguf_value(&mut out, v)?;
        }

        let mut payload = Vec::new();
        let mut rel_offsets = Vec::with_capacity(self.tensors.len());
        for t in self.tensors.values() {
            let pad = (align - (payload.len() % align)) % align;
            payload.resize(payload.len() + pad, 0);
            rel_offsets.push(payload.len() as u64);
            payload.extend_from_slice(&t.raw_bytes);
        }

        for (t, rel_off) in self.tensors.values().zip(rel_offsets) {
            write_gguf_string(&mut out, &t.name);
            out.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
            // Write GGUF inner-first dimensions.
            for &d in t.shape.iter().rev() {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            out.extend_from_slice(&t.ggml_type.to_u32().to_le_bytes());
            out.extend_from_slice(&rel_off.to_le_bytes());
        }

        let pad = (align - (out.len() % align)) % align;
        out.resize(out.len() + pad, 0);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Write a valid GGUF v3 binary file to disk.
    pub fn write_to_path(&self, path: &Path) -> Result<(), RuntimeError> {
        let bytes = self.to_bytes()?;
        fs::write(path, bytes).map_err(|e| {
            RuntimeError::InvalidArgument(format!("failed to write GGUF `{}`: {e}", path.display()))
        })
    }
}

fn write_gguf_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_gguf_value(out: &mut Vec<u8>, val: &GgufValue) -> Result<(), RuntimeError> {
    match val {
        GgufValue::U8(v) => {
            out.extend_from_slice(&0u32.to_le_bytes());
            out.push(*v);
        }
        GgufValue::I8(v) => {
            out.extend_from_slice(&1u32.to_le_bytes());
            out.push(*v as u8);
        }
        GgufValue::U16(v) => {
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::I16(v) => {
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::U32(v) => {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::I32(v) => {
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::F32(v) => {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::Bool(v) => {
            out.extend_from_slice(&7u32.to_le_bytes());
            out.push(u8::from(*v));
        }
        GgufValue::String(s) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            write_gguf_string(out, s);
        }
        GgufValue::U64(v) => {
            out.extend_from_slice(&10u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::I64(v) => {
            out.extend_from_slice(&11u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::F64(v) => {
            out.extend_from_slice(&12u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::Array(_) => {
            return Err(RuntimeError::InvalidArgument(
                "GGUF array serialization not supported for nested metadata".to_owned(),
            ));
        }
    }
    Ok(())
}
