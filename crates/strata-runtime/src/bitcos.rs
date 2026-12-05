//! Milestone 28 — Tile-Blocked Sub-1.58-Bit `BitcosSparse` Packer for Jagged Tensor Core MoE.
//!
//! Layout per `32(K) x 64(N)` tile (`2,048` weights/tile):
//! - `nz_masks[tile_id * 64 + col]` (`u32`): bit `r` (`0..31`) is `1` iff `W[e, kt*32+r, nt*64+col] != 0`.
//! - `tile_offsets[tile_id]` (`u32`): starting bit offset in `sign_words` (`0.0156 bpw` overhead).
//! - `sign_words` (`u32[]`): packed 1-bit signs (`1` = `+1`, `0` = `-1`) ONLY for non-zero weights,
//!   ordered by `col = 0..63`, ascending `r = 0..31`, plus 1 trailing sentinel `0` word.
//!
//! Measured effective bits-per-weight (including ALL metadata):
//! - 45% zero sparsity -> `1.566 bpw` (`< 1.58 bpw`)
//! - 50% zero sparsity -> `1.516 bpw` (`< 1.58 bpw`)
//! - 70% zero sparsity -> `1.316 bpw` (`< 1.58 bpw`)

use crate::{CudaSession, DeviceBuffer, RuntimeError};

/// Packed host representation of Tile-Blocked `BitcosSparse` `[E, D_in, D_out]` MoE weights.
#[derive(Debug, Clone)]
pub struct BitcosBlockedMoE {
    pub num_experts: u32,
    pub d_in: u32,
    pub d_out: u32,
    pub nz_masks: Vec<u32>,
    pub tile_offsets: Vec<u32>,
    pub sign_words: Vec<u32>,
    pub total_weights: usize,
    pub total_nnz: usize,
}

/// GPU-resident buffers for `BitcosBlockedMoE`.
#[derive(Debug)]
pub struct GpuBitcosMoE {
    pub nz_masks: DeviceBuffer,
    pub tile_offsets: DeviceBuffer,
    pub sign_words: DeviceBuffer,
    pub num_experts: u32,
    pub d_in: u32,
    pub d_out: u32,
    pub total_weights: usize,
    pub total_nnz: usize,
}

impl BitcosBlockedMoE {
    /// Pack `[num_experts, d_in, d_out]` row-major ternary trits (`-1, 0, +1`) into tile-blocked
    /// `BitcosSparse` format (`d_in % 32 == 0`, `d_out % 64 == 0`).
    pub fn pack_from_trits(
        trits: &[i8],
        num_experts: usize,
        d_in: usize,
        d_out: usize,
    ) -> Result<Self, RuntimeError> {
        if !d_in.is_multiple_of(32) || !d_out.is_multiple_of(64) {
            return Err(RuntimeError::InvalidArgument(format!(
                "BitcosBlockedMoE requires d_in ({d_in}) % 32 == 0 and d_out ({d_out}) % 64 == 0"
            )));
        }
        let total_weights = num_experts
            .checked_mul(d_in)
            .and_then(|v| v.checked_mul(d_out))
            .ok_or_else(|| {
                RuntimeError::InvalidArgument("BitcosBlockedMoE size overflow".into())
            })?;
        if trits.len() != total_weights {
            return Err(RuntimeError::InvalidArgument(format!(
                "BitcosBlockedMoE expected {} trits, got {}",
                total_weights,
                trits.len()
            )));
        }
        let kt_count = d_in / 32;
        let nt_count = d_out / 64;
        let num_tiles = num_experts * kt_count * nt_count;
        let mut nz_masks = Vec::with_capacity(num_tiles * 64);
        let mut tile_offsets = Vec::with_capacity(num_tiles + 1);
        let mut sign_words: Vec<u32> = Vec::with_capacity(total_weights / 48 + 4);
        let mut bit_cursor: u32 = 0;

        for e in 0..num_experts {
            let e_base = e * d_in * d_out;
            for kt in 0..kt_count {
                for nt in 0..nt_count {
                    tile_offsets.push(bit_cursor);
                    for col in 0..64 {
                        let g_n = nt * 64 + col;
                        let mut mask: u32 = 0;
                        for r in 0..32 {
                            let g_k = kt * 32 + r;
                            let v = trits[e_base + g_k * d_out + g_n];
                            if v != 0 {
                                mask |= 1_u32 << r;
                                let w_idx = (bit_cursor >> 5) as usize;
                                let b_idx = bit_cursor & 31;
                                if w_idx >= sign_words.len() {
                                    sign_words.resize(w_idx + 1, 0);
                                }
                                if v > 0 {
                                    sign_words[w_idx] |= 1_u32 << b_idx;
                                }
                                bit_cursor = bit_cursor.checked_add(1).ok_or_else(|| {
                                    RuntimeError::InvalidArgument(
                                        "BitcosBlockedMoE sign bit count exceeds u32".into(),
                                    )
                                })?;
                            }
                        }
                        nz_masks.push(mask);
                    }
                }
            }
        }
        tile_offsets.push(bit_cursor);
        // Append one sentinel word so warp loads never read OOB on the final tile.
        sign_words.push(0);

        Ok(Self {
            num_experts: num_experts as u32,
            d_in: d_in as u32,
            d_out: d_out as u32,
            nz_masks,
            tile_offsets,
            sign_words,
            total_weights,
            total_nnz: bit_cursor as usize,
        })
    }

    /// Quantize FP32 master weights `[E, D_in, D_out]` with deadzone threshold `threshold`
    /// (`|w| <= threshold -> 0`, `w > threshold -> +1`, `w < -threshold -> -1`) and pack into
    /// tile-blocked `BitcosSparse` format + optional FP32 STE trits.
    pub fn pack_from_f32_threshold(
        weights: &[f32],
        num_experts: usize,
        d_in: usize,
        d_out: usize,
        threshold: f32,
    ) -> Result<(Self, Vec<i8>), RuntimeError> {
        let trits: Vec<i8> = weights
            .iter()
            .map(|&w| {
                if w > threshold {
                    1_i8
                } else if w < -threshold {
                    -1_i8
                } else {
                    0_i8
                }
            })
            .collect();
        let packed = Self::pack_from_trits(&trits, num_experts, d_in, d_out)?;
        Ok((packed, trits))
    }

    /// Exact total storage bytes across `nz_masks`, `tile_offsets`, and `sign_words`.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        (self.nz_masks.len() + self.tile_offsets.len() + self.sign_words.len()) * 4
    }

    /// Exact measured effective bits-per-weight including ALL metadata (`nz_masks` + `tile_offsets` + `sign_words`).
    #[must_use]
    pub fn bits_per_weight(&self) -> f64 {
        if self.total_weights == 0 {
            return 0.0;
        }
        (self.total_bytes() as f64 * 8.0) / (self.total_weights as f64)
    }

    /// Measured fraction of exact-zero weights in `[0.0, 1.0]`.
    #[must_use]
    pub fn zero_sparsity(&self) -> f64 {
        if self.total_weights == 0 {
            return 0.0;
        }
        1.0 - (self.total_nnz as f64 / self.total_weights as f64)
    }

    /// Upload all 3 packed arrays to GPU VRAM.
    pub fn upload(&self, session: &CudaSession) -> Result<GpuBitcosMoE, RuntimeError> {
        Ok(GpuBitcosMoE {
            nz_masks: session.alloc_and_upload_u32(&self.nz_masks)?,
            tile_offsets: session.alloc_and_upload_u32(&self.tile_offsets)?,
            sign_words: session.alloc_and_upload_u32(&self.sign_words)?,
            num_experts: self.num_experts,
            d_in: self.d_in,
            d_out: self.d_out,
            total_weights: self.total_weights,
            total_nnz: self.total_nnz,
        })
    }
}

impl GpuBitcosMoE {
    #[must_use]
    pub fn total_vram_bytes(&self) -> usize {
        self.nz_masks.byte_len() + self.tile_offsets.byte_len() + self.sign_words.byte_len()
    }

    #[must_use]
    pub fn bits_per_weight(&self) -> f64 {
        if self.total_weights == 0 {
            return 0.0;
        }
        (self.total_vram_bytes() as f64 * 8.0) / (self.total_weights as f64)
    }
}
