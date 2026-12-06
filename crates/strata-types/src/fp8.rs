//! Milestone 41 — Exact OCP/IEEE FP8 (`e4m3fn` & `e5m2`) Bit Codecs & Delayed Scaling History.
//!
//! Bit layouts:
//! - `Fp8E4m3` (OCP E4M3FN, forward activations & weights):
//!   `[s:1][e:4 (bias=7)][m:3]`, NO infinity, NaN = `0x7F` / `0xFF`, max finite = `448.0` (`0x7E`),
//!   min positive normal = `2^-6`, min positive subnormal = `2^-9` (`0x01`).
//! - `Fp8E5m2` (IEEE E5M2, backward gradients):
//!   `[s:1][e:5 (bias=15)][m:2]`, Inf = `0x7C` / `0xFC`, NaN = `0x7D..=0x7F` / `0xFD..=0xFF`,
//!   max finite = `57344.0` (`0x7B`), min positive normal = `2^-14`, min positive subnormal = `2^-16`.

use std::fmt;

/// OCP FP8 E4M3FN (`1-4-3`, bias `7`, max finite `448.0`, no Inf, `0x7F`/`0xFF` NaN).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Fp8E4m3(u8);

impl Fp8E4m3 {
    pub const ZERO: Self = Self(0x00);
    pub const MAX_FINITE: f32 = 448.0;

    #[must_use]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }

    #[must_use]
    pub const fn to_bits(self) -> u8 {
        self.0
    }

    /// Exact IEEE round-to-nearest-even conversion from `f32` to OCP `E4M3FN` with finite saturation.
    #[must_use]
    pub fn from_f32(val: f32) -> Self {
        let bits = val.to_bits();
        let sign = ((bits >> 24) & 0x80) as u8;
        let abs_bits = bits & 0x7FFF_FFFF;
        // NaN -> canonical E4M3FN NaN (0x7F | sign)
        if abs_bits > 0x7F80_0000 {
            return Self(sign | 0x7F);
        }
        // Saturate +/-Inf or values >= 448.0 to max finite 0x7E (448.0)
        let abs_f = f32::from_bits(abs_bits);
        if abs_f >= Self::MAX_FINITE {
            return Self(sign | 0x7E);
        }
        // Subnormal or underflow (< 2^-6 = 0.015625)
        // Smallest positive subnormal is 2^-9; scale by 2^9 = 512.0 and RNE to integer [0..8]
        if abs_f < 0.015_625 {
            let scaled = abs_f * 512.0;
            let rounded = round_ties_to_even_u32(scaled);
            if rounded == 0 {
                return Self(sign);
            }
            if rounded >= 8 {
                // Rounded up to smallest normal 2^-6 (exp=1, mant=0)
                return Self(sign | 0x08);
            }
            return Self(sign | (rounded as u8));
        }
        // Normal range: f32 unbiased exp in [-6..8] -> e4m3 biased exp in [1..15]
        let f32_exp = ((abs_bits >> 23) & 0xFF) as i32;
        let unbiased = f32_exp - 127;
        let e4_exp = (unbiased + 7) as u32; // 1..=15
        let mant = abs_bits & 0x007F_FFFF; // 23 bits -> keep top 3 bits with RNE
        let top3 = mant >> 20;
        let rem = mant & 0x000F_FFFF;
        let round_up = rem > 0x0008_0000 || (rem == 0x0008_0000 && (top3 & 1) == 1);
        let mut combined = (e4_exp << 3) | top3;
        if round_up {
            combined += 1;
        }
        // Clamp to 0x7E (0x7F is NaN in E4M3FN!)
        if combined >= 0x7F {
            combined = 0x7E;
        }
        Self(sign | (combined as u8))
    }

    /// Exact conversion from OCP `E4M3FN` to `f32`.
    #[must_use]
    pub fn to_f32(self) -> f32 {
        let sign_bit = u32::from(self.0 & 0x80) << 24;
        let exp = (self.0 >> 3) & 0x0F;
        let mant = self.0 & 0x07;
        if exp == 0x0F && mant == 0x07 {
            return f32::from_bits(sign_bit | 0x7FC0_0000);
        }
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign_bit);
            }
            let val = f32::from(mant) * (1.0 / 512.0);
            return if sign_bit != 0 { -val } else { val };
        }
        let f32_exp = (u32::from(exp) + (127 - 7)) << 23;
        let f32_mant = u32::from(mant) << 20;
        f32::from_bits(sign_bit | f32_exp | f32_mant)
    }
}

impl fmt::Display for Fp8E4m3 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_f32())
    }
}

/// IEEE FP8 E5M2 (`1-5-2`, bias `15`, max finite `57344.0`, Inf `0x7C`/`0xFC`, NaN `0x7D..=0x7F`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Fp8E5m2(u8);

impl Fp8E5m2 {
    pub const ZERO: Self = Self(0x00);
    pub const MAX_FINITE: f32 = 57344.0;

    #[must_use]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }

    #[must_use]
    pub const fn to_bits(self) -> u8 {
        self.0
    }

    /// Exact IEEE round-to-nearest-even conversion from `f32` to `E5M2` with finite saturation.
    #[must_use]
    pub fn from_f32(val: f32) -> Self {
        let bits = val.to_bits();
        let sign = ((bits >> 24) & 0x80) as u8;
        let abs_bits = bits & 0x7FFF_FFFF;
        // NaN -> canonical E5M2 quiet NaN (0x7E | sign)
        if abs_bits > 0x7F80_0000 {
            return Self(sign | 0x7E);
        }
        // Finite saturation (TransformerEngine / OCP training convention) to max finite 0x7B (57344.0)
        let abs_f = f32::from_bits(abs_bits);
        if abs_f >= Self::MAX_FINITE {
            return Self(sign | 0x7B);
        }
        // Subnormal or underflow (< 2^-14)
        // Smallest positive subnormal is 2^-16; scale by 2^16 = 65536.0 and RNE to [0..4]
        if abs_f < (1.0 / 16384.0) {
            let scaled = abs_f * 65536.0;
            let rounded = round_ties_to_even_u32(scaled);
            if rounded == 0 {
                return Self(sign);
            }
            if rounded >= 4 {
                return Self(sign | 0x04);
            }
            return Self(sign | (rounded as u8));
        }
        let f32_exp = ((abs_bits >> 23) & 0xFF) as i32;
        let unbiased = f32_exp - 127;
        let e5_exp = (unbiased + 15) as u32; // 1..=30
        let mant = abs_bits & 0x007F_FFFF; // keep top 2 bits with RNE
        let top2 = mant >> 21;
        let rem = mant & 0x001F_FFFF;
        let round_up = rem > 0x0010_0000 || (rem == 0x0010_0000 && (top2 & 1) == 1);
        let mut combined = (e5_exp << 2) | top2;
        if round_up {
            combined += 1;
        }
        if combined >= 0x7C {
            combined = 0x7B;
        }
        Self(sign | (combined as u8))
    }

    /// Exact conversion from IEEE `E5M2` to `f32`.
    #[must_use]
    pub fn to_f32(self) -> f32 {
        let sign_bit = u32::from(self.0 & 0x80) << 24;
        let exp = (self.0 >> 2) & 0x1F;
        let mant = self.0 & 0x03;
        if exp == 0x1F {
            if mant == 0 {
                return f32::from_bits(sign_bit | 0x7F80_0000);
            }
            return f32::from_bits(sign_bit | 0x7FC0_0000);
        }
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign_bit);
            }
            let val = f32::from(mant) * (1.0 / 65536.0);
            return if sign_bit != 0 { -val } else { val };
        }
        let f32_exp = (u32::from(exp) + (127 - 15)) << 23;
        let f32_mant = u32::from(mant) << 21;
        f32::from_bits(sign_bit | f32_exp | f32_mant)
    }
}

impl fmt::Display for Fp8E5m2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_f32())
    }
}

#[inline]
fn round_ties_to_even_u32(x: f32) -> u32 {
    let fl = x.floor();
    let frac = x - fl;
    let base = fl as u32;
    if frac > 0.5 || (frac == 0.5 && (base & 1) == 1) {
        base + 1
    } else {
        base
    }
}

/// FP8 format selector for delayed scaling recipes (E4M3 for forward, E5M2 for backward gradients).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fp8Format {
    E4m3,
    E5m2,
}

impl Fp8Format {
    #[must_use]
    pub const fn max_finite(self) -> f32 {
        match self {
            Self::E4m3 => Fp8E4m3::MAX_FINITE,
            Self::E5m2 => Fp8E5m2::MAX_FINITE,
        }
    }
}

/// TransformerEngine-compatible delayed FP8 scaling factor history ring buffer.
///
/// Tracks per-tensor `amax` over the last `history_len` steps (default `16`) and computes
/// `scale = (fp8_max / max(history)) / 2^margin` so quantization uses the previous step's scale
/// while recording the current step's `amax` in one fused pass with ZERO host synchronization!
#[derive(Debug, Clone, PartialEq)]
pub struct DelayedScalingHistory {
    pub format: Fp8Format,
    pub margin: u32,
    pub amax_history: Vec<f32>,
    pub head: usize,
    pub scale: f32,
    pub inv_scale: f32,
}

impl DelayedScalingHistory {
    #[must_use]
    pub fn new(format: Fp8Format, history_len: usize, margin: u32) -> Self {
        let len = history_len.max(1);
        Self {
            format,
            margin,
            amax_history: vec![0.0; len],
            head: 0,
            scale: 1.0,
            inv_scale: 1.0,
        }
    }

    /// Record the current step's measured `amax` into the ring buffer and update `scale` / `inv_scale`.
    pub fn record_amax(&mut self, amax: f32) -> f32 {
        let safe_amax = if amax.is_finite() && amax > 0.0 {
            amax
        } else {
            0.0
        };
        self.amax_history[self.head] = safe_amax;
        self.head = (self.head + 1) % self.amax_history.len();
        let hist_max = self.amax_history.iter().copied().fold(0.0_f32, f32::max);
        let backoff = (1_u32 << self.margin.min(12)) as f32;
        let next_scale = if hist_max > 0.0 {
            let s = (self.format.max_finite() / hist_max) / backoff;
            s.clamp(1e-12, 1e12)
        } else {
            1.0
        };
        self.scale = next_scale;
        self.inv_scale = 1.0 / next_scale;
        next_scale
    }
}
