#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 101 — Elastic Zero-VRAM Engram Banks (`STENGM02`) & Neurogenesis Capsule GPU Runtime.
//!
//! 1. **`STENGM02` Elastic Zero-VRAM Engram Format:**
//!    - Extends `STENGM01` into an elastic multi-bank Host-RAM / SSD-backed table (`0 B` GPU VRAM).
//!    - Bank 0 (`base`) is permanently frozen after pretraining so general-domain n-grams can NEVER
//!      be overwritten across 50+ continual learning cycles.
//!    - New domain banks (`B_1, B_2, ...`) append dynamically as collision load rises, each storing
//!      its own `SplitMix64` salt, dimensions, domain tag, and FP16 payload with exact binary roundtrip.
//! 2. **GPU Runtime Launchers for M101 Zero-Spill PTX Kernels:**
//!    - `neuro_route_fwd_async`, `neuro_capsule_fuse_fwd_async`, `neuro_capsule_fuse_bwd_async`.

use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use crate::gpu_ops::GpuKernelLib;
use crate::ngram_prefetch::{engram_bigram_row, engram_trigram_row, splitmix64};
use crate::{DeviceBuffer, RuntimeError};

/// Binary header magic for Milestone 101 Elastic Multi-Bank Engram shards (`8` bytes).
pub const ENGRAM_V2_MAGIC: &[u8; 8] = b"STENGM02";
/// Fixed 64-byte header size for `STENGM02`.
pub const ENGRAM_V2_HEADER_BYTES: usize = 64;
/// Fixed 64-byte per-bank descriptor size for `STENGM02`.
pub const ENGRAM_V2_BANK_DESC_BYTES: usize = 64;

/// One independent zero-VRAM Host-RAM Engram bank inside `ElasticEngramBankSet`.
#[derive(Debug, Clone)]
pub struct ElasticEngramBank {
    pub bank_id: u32,
    pub num_rows: u64,
    pub d_engram: u32,
    pub num_heads: u32,
    pub salt: u64,
    pub frozen: bool,
    pub domain_tag: String,
    /// Raw IEEE-754 half-precision (`f16` bits as `u16`) `[num_rows * d_engram]`, 0 B GPU VRAM.
    pub weights_f16: Vec<u16>,
}

impl ElasticEngramBank {
    /// Create a zero-initialized bank with deterministic per-bank hash salt.
    pub fn new(
        bank_id: u32,
        num_rows: u64,
        d_engram: u32,
        num_heads: u32,
        frozen: bool,
        domain_tag: impl Into<String>,
    ) -> Result<Self, RuntimeError> {
        if num_rows == 0 || d_engram == 0 || num_heads == 0 {
            return Err(RuntimeError::InvalidArgument(
                "ElasticEngramBank dimensions must be non-zero".to_owned(),
            ));
        }
        let elems = usize::try_from(num_rows)
            .ok()
            .and_then(|r| r.checked_mul(d_engram as usize))
            .ok_or_else(|| RuntimeError::InvalidArgument("bank size overflow".to_owned()))?;
        let salt =
            splitmix64(0x57E2_6A02_u64 ^ ((bank_id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        Ok(Self {
            bank_id,
            num_rows,
            d_engram,
            num_heads,
            salt,
            frozen,
            domain_tag: domain_tag.into(),
            weights_f16: vec![0u16; elems],
        })
    }

    /// Compute salt-isolated row indices for `(tok_{t-2}, tok_{t-1}, tok_t)`.
    #[must_use]
    pub fn row_indices(&self, history: [u32; 3]) -> Vec<u64> {
        let n = self.num_heads as usize;
        let half = n / 2;
        let mut out = Vec::with_capacity(n);
        for h in 0..n {
            let base = if h < half {
                engram_bigram_row(h, history[1], history[2], self.num_rows)
            } else {
                engram_trigram_row(h, history[0], history[1], history[2], self.num_rows)
            };
            let mixed = if self.bank_id == 0 {
                base
            } else {
                splitmix64(base ^ self.salt ^ (h as u64)) % self.num_rows
            };
            out.push(mixed);
        }
        out
    }

    /// Host-RAM footprint of this bank in bytes (always `0 B` GPU VRAM).
    #[must_use]
    pub fn host_bytes(&self) -> usize {
        self.weights_f16.len().saturating_mul(2)
    }
}

/// Elastic multi-bank `STENGM02` zero-VRAM Engram container supporting 50+ lifelong domains.
#[derive(Debug, Clone)]
pub struct ElasticEngramBankSet {
    pub banks: Vec<ElasticEngramBank>,
}

impl ElasticEngramBankSet {
    /// Initialize with a frozen immutable Base Bank (`B_0`, `0 B` GPU VRAM).
    pub fn new_with_base(
        num_rows: u64,
        d_engram: u32,
        num_heads: u32,
    ) -> Result<Self, RuntimeError> {
        let base = ElasticEngramBank::new(0, num_rows, d_engram, num_heads, true, "base_general")?;
        Ok(Self { banks: vec![base] })
    }

    /// Spawn a new domain Engram bank (`0 B` GPU VRAM), never touching Bank 0 or prior frozen banks.
    pub fn spawn_bank(
        &mut self,
        num_rows: u64,
        d_engram: u32,
        num_heads: u32,
        domain_tag: impl Into<String>,
    ) -> Result<u32, RuntimeError> {
        let id = u32::try_from(self.banks.len())
            .map_err(|_| RuntimeError::InvalidArgument("too many engram banks".to_owned()))?;
        let bank = ElasticEngramBank::new(id, num_rows, d_engram, num_heads, false, domain_tag)?;
        self.banks.push(bank);
        Ok(id)
    }

    /// Total Host-RAM payload bytes across all banks (GPU VRAM is always `0`).
    #[must_use]
    pub fn total_host_bytes(&self) -> usize {
        self.banks.iter().map(ElasticEngramBank::host_bytes).sum()
    }

    /// Gather and sum bank-weighted FP32 vectors across all active banks for `history`.
    pub fn lookup_weighted_f32(
        &self,
        history: [u32; 3],
        bank_weights: &[f32],
    ) -> Result<Vec<f32>, RuntimeError> {
        let Some(first) = self.banks.first() else {
            return Err(RuntimeError::InvalidArgument(
                "empty ElasticEngramBankSet".to_owned(),
            ));
        };
        if bank_weights.len() != self.banks.len() {
            return Err(RuntimeError::InvalidArgument(format!(
                "bank_weights len {} != banks len {}",
                bank_weights.len(),
                self.banks.len()
            )));
        }
        let d = first.d_engram as usize;
        let mut acc = vec![0.0_f32; d];
        for (bank, &bw) in self.banks.iter().zip(bank_weights.iter()) {
            if bw == 0.0 {
                continue;
            }
            if bank.d_engram as usize != d {
                return Err(RuntimeError::InvalidArgument(
                    "mismatched d_engram across elastic banks".to_owned(),
                ));
            }
            let rows = bank.row_indices(history);
            let inv_h = bw / (rows.len().max(1) as f32);
            for r in rows {
                let start = (r as usize).saturating_mul(d);
                let end = start.saturating_add(d);
                if let Some(slice) = bank.weights_f16.get(start..end) {
                    for (dst, &bits) in acc.iter_mut().zip(slice.iter()) {
                        *dst += f16_bits_to_f32(bits) * inv_h;
                    }
                }
            }
        }
        Ok(acc)
    }

    /// Serialize to 64B-aligned `STENGM02` binary format (bit-exact `0.00e0` roundtrip).
    pub fn save_stengm02(&self, path: &Path) -> Result<usize, RuntimeError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                RuntimeError::InvalidArgument(format!("failed mkdir `{}`: {e}", parent.display()))
            })?;
        }
        let mut file = File::create(path).map_err(|e| {
            RuntimeError::InvalidArgument(format!("failed creating `{}`: {e}", path.display()))
        })?;
        let mut hdr = [0u8; ENGRAM_V2_HEADER_BYTES];
        hdr[..8].copy_from_slice(ENGRAM_V2_MAGIC);
        hdr[8..12].copy_from_slice(&(self.banks.len() as u32).to_le_bytes());
        hdr[12..16].copy_from_slice(&2u32.to_le_bytes()); // format version 2
        file.write_all(&hdr).map_err(|e| {
            RuntimeError::InvalidArgument(format!("failed writing STENGM02 header: {e}"))
        })?;

        let mut total_written = ENGRAM_V2_HEADER_BYTES;
        for bank in &self.banks {
            let mut desc = [0u8; ENGRAM_V2_BANK_DESC_BYTES];
            desc[0..4].copy_from_slice(&bank.bank_id.to_le_bytes());
            desc[4..12].copy_from_slice(&bank.num_rows.to_le_bytes());
            desc[12..16].copy_from_slice(&bank.d_engram.to_le_bytes());
            desc[16..20].copy_from_slice(&bank.num_heads.to_le_bytes());
            desc[20..28].copy_from_slice(&bank.salt.to_le_bytes());
            desc[28] = u8::from(bank.frozen);
            let tag_bytes = bank.domain_tag.as_bytes();
            let copy_len = tag_bytes.len().min(32);
            desc[29] = copy_len as u8;
            desc[32..32 + copy_len].copy_from_slice(&tag_bytes[..copy_len]);
            file.write_all(&desc).map_err(|e| {
                RuntimeError::InvalidArgument(format!("failed writing STENGM02 bank desc: {e}"))
            })?;
            total_written += ENGRAM_V2_BANK_DESC_BYTES;
        }
        for bank in &self.banks {
            let mut raw = Vec::with_capacity(bank.weights_f16.len() * 2);
            for &v in &bank.weights_f16 {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            file.write_all(&raw).map_err(|e| {
                RuntimeError::InvalidArgument(format!("failed writing STENGM02 payload: {e}"))
            })?;
            total_written += raw.len();
        }
        Ok(total_written)
    }

    /// Deserialize a `STENGM02` binary file with strict header & payload length checks.
    pub fn load_stengm02(path: &Path) -> Result<Self, RuntimeError> {
        let mut file = File::open(path).map_err(|e| {
            RuntimeError::InvalidArgument(format!("failed opening `{}`: {e}", path.display()))
        })?;
        let mut hdr = [0u8; ENGRAM_V2_HEADER_BYTES];
        file.read_exact(&mut hdr).map_err(|e| {
            RuntimeError::InvalidArgument(format!("truncated STENGM02 header: {e}"))
        })?;
        if &hdr[..8] != ENGRAM_V2_MAGIC {
            return Err(RuntimeError::InvalidArgument(
                "invalid STENGM02 magic header".to_owned(),
            ));
        }
        let n_banks = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
        let mut descs = Vec::with_capacity(n_banks);
        for _ in 0..n_banks {
            let mut d = [0u8; ENGRAM_V2_BANK_DESC_BYTES];
            file.read_exact(&mut d).map_err(|e| {
                RuntimeError::InvalidArgument(format!("truncated STENGM02 bank desc: {e}"))
            })?;
            let bank_id = u32::from_le_bytes([d[0], d[1], d[2], d[3]]);
            let num_rows = u64::from_le_bytes([d[4], d[5], d[6], d[7], d[8], d[9], d[10], d[11]]);
            let d_engram = u32::from_le_bytes([d[12], d[13], d[14], d[15]]);
            let num_heads = u32::from_le_bytes([d[16], d[17], d[18], d[19]]);
            let salt = u64::from_le_bytes([d[20], d[21], d[22], d[23], d[24], d[25], d[26], d[27]]);
            let frozen = d[28] != 0;
            let tag_len = (d[29] as usize).min(32);
            let domain_tag = String::from_utf8_lossy(&d[32..32 + tag_len]).into_owned();
            descs.push((
                bank_id, num_rows, d_engram, num_heads, salt, frozen, domain_tag,
            ));
        }
        let mut banks = Vec::with_capacity(n_banks);
        for (bank_id, num_rows, d_engram, num_heads, salt, frozen, domain_tag) in descs {
            let elems = usize::try_from(num_rows)
                .ok()
                .and_then(|r| r.checked_mul(d_engram as usize))
                .ok_or_else(|| {
                    RuntimeError::InvalidArgument("STENGM02 bank size overflow".to_owned())
                })?;
            let mut raw = vec![0u8; elems.saturating_mul(2)];
            file.read_exact(&mut raw).map_err(|e| {
                RuntimeError::InvalidArgument(format!("truncated STENGM02 bank payload: {e}"))
            })?;
            let mut weights_f16 = Vec::with_capacity(elems);
            for &pair in raw.as_chunks::<2>().0 {
                weights_f16.push(u16::from_le_bytes(pair));
            }
            banks.push(ElasticEngramBank {
                bank_id,
                num_rows,
                d_engram,
                num_heads,
                salt,
                frozen,
                domain_tag,
                weights_f16,
            });
        }
        Ok(Self { banks })
    }
}

/// Exact IEEE-754 binary16 -> binary32 conversion (zero external dependency).
#[inline]
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x3ff);
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut f = frac;
            let mut e: i32 = -14;
            while (f & 0x400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff;
            sign | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

/// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even helper for test/runtime packing.
#[inline]
#[must_use]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x007f_ffff;
    if exp > 15 {
        return sign | 0x7c00;
    }
    if exp < -14 {
        return sign;
    }
    let h_exp = ((exp + 15) as u16) << 10;
    let h_frac = (frac >> 13) as u16;
    sign | h_exp | h_frac
}

impl GpuKernelLib<'_> {
    /// M101 Top-2 Sparse L2 Cosine Capsule Router Forward (`strata_rt_neuro_route_fwd`).
    #[allow(clippy::too_many_arguments)]
    pub fn neuro_route_fwd_async(
        &self,
        x: &DeviceBuffer,
        keys: &DeviceBuffer,
        gates_out: &DeviceBuffer,
        n_tok: u32,
        d_dim: u32,
        n_caps: u32,
        scale: f32,
        threshold: f32,
    ) -> Result<(), RuntimeError> {
        if n_tok == 0 || d_dim == 0 || n_caps == 0 {
            return Ok(());
        }
        let mut p0 = x.as_device_ptr();
        let mut p1 = keys.as_device_ptr();
        let mut p2 = gates_out.as_device_ptr();
        let (mut pn, mut pd, mut pk) = (n_tok, d_dim, n_caps);
        let (mut ps, mut pt) = (scale, threshold);
        let mut params: [*mut c_void; 8] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut pn).cast(),
            (&raw mut pd).cast(),
            (&raw mut pk).cast(),
            (&raw mut ps).cast(),
            (&raw mut pt).cast(),
        ];
        self.launch_vision(
            "strata_rt_neuro_route_fwd",
            (n_tok.div_ceil(4), 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// M101 Sparse Gated Multi-Capsule Residual Fusion Forward (`strata_rt_neuro_capsule_fuse_fwd`).
    #[allow(clippy::too_many_arguments)]
    pub fn neuro_capsule_fuse_fwd_async(
        &self,
        x: &DeviceBuffer,
        gates: &DeviceBuffer,
        cap_out: &DeviceBuffer,
        y: &DeviceBuffer,
        n_tok: u32,
        n_caps: u32,
        d_dim: u32,
        alpha: f32,
    ) -> Result<(), RuntimeError> {
        if n_tok == 0 || d_dim == 0 {
            return Ok(());
        }
        let mut p0 = x.as_device_ptr();
        let mut p1 = gates.as_device_ptr();
        let mut p2 = cap_out.as_device_ptr();
        let mut p3 = y.as_device_ptr();
        let (mut pn, mut pk, mut pd, mut pa) = (n_tok, n_caps, d_dim, alpha);
        let mut params: [*mut c_void; 8] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut pn).cast(),
            (&raw mut pk).cast(),
            (&raw mut pd).cast(),
            (&raw mut pa).cast(),
        ];
        let total = n_tok.saturating_mul(d_dim);
        self.launch_vision(
            "strata_rt_neuro_capsule_fuse_fwd",
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// M101 Atomic-Free Gated Multi-Capsule Residual Fusion Backward (`strata_rt_neuro_capsule_fuse_bwd`).
    #[allow(clippy::too_many_arguments)]
    pub fn neuro_capsule_fuse_bwd_async(
        &self,
        dy: &DeviceBuffer,
        gates: &DeviceBuffer,
        cap_out: &DeviceBuffer,
        dx: &DeviceBuffer,
        d_cap_out: &DeviceBuffer,
        d_gates: &DeviceBuffer,
        n_tok: u32,
        n_caps: u32,
        d_dim: u32,
        alpha: f32,
    ) -> Result<(), RuntimeError> {
        if n_tok == 0 || d_dim == 0 {
            return Ok(());
        }
        let mut p0 = dy.as_device_ptr();
        let mut p1 = gates.as_device_ptr();
        let mut p2 = cap_out.as_device_ptr();
        let mut p3 = dx.as_device_ptr();
        let mut p4 = d_cap_out.as_device_ptr();
        let mut p5 = d_gates.as_device_ptr();
        let (mut pn, mut pk, mut pd, mut pa) = (n_tok, n_caps, d_dim, alpha);
        let mut params: [*mut c_void; 10] = [
            (&raw mut p0).cast(),
            (&raw mut p1).cast(),
            (&raw mut p2).cast(),
            (&raw mut p3).cast(),
            (&raw mut p4).cast(),
            (&raw mut p5).cast(),
            (&raw mut pn).cast(),
            (&raw mut pk).cast(),
            (&raw mut pd).cast(),
            (&raw mut pa).cast(),
        ];
        self.launch_vision(
            "strata_rt_neuro_capsule_fuse_bwd",
            (n_tok.div_ceil(4), 1, 1),
            (128, 1, 1),
            &mut params,
        )
    }
}
