//! Milestone 20 — Live Hardware Autotuner Schedule Space & Persistent `.strata-cache/schedules.json`.
//!
//! Pure-Rust (zero external serde/json crates) candidate generator and persistent JSON cache
//! keying empirically measured winning tile schedules by `(gpu_arch, gpu_name, kernel_sig, M, K, N, dtype)`.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

/// Kernel family targeted by the live silicon hardware autotuner (`strata tune --kind ...`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TuneKernelKind {
    Fp32Gemm,
    TensorCoreGemm,
    SplitKTcGemm,
    T158TwoBit,
    JaggedT158Moe,
}

impl TuneKernelKind {
    #[must_use]
    pub fn parse_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "fp32" | "f32" | "gemm" => Some(Self::Fp32Gemm),
            "tc" | "mma" | "bf16" | "fp16" | "tensorcore" => Some(Self::TensorCoreGemm),
            "splitk" | "split_k" | "tc_splitk" => Some(Self::SplitKTcGemm),
            "t158" | "t1.58" | "ternary" => Some(Self::T158TwoBit),
            "jagged_moe" | "moe" | "jagged" => Some(Self::JaggedT158Moe),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp32Gemm => "f32",
            Self::TensorCoreGemm => "tc_mma",
            Self::SplitKTcGemm => "tc_splitk_mma",
            Self::T158TwoBit => "t1.58_twobit_tc",
            Self::JaggedT158Moe => "jagged_t1.58_moe_tc",
        }
    }
}

/// One concrete hardware tiling & register-blocking schedule candidate for live silicon tuning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TuneCandidate {
    pub name: String,
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub reg_m: u32,
    pub reg_n: u32,
    pub swizzle_xor: bool,
    pub pipe_stages: u32,
    /// Optional `CU_JIT_MAX_REGISTERS` cap (`0` = unconstrained ptxas register allocation).
    pub max_regs: u32,
}

impl TuneCandidate {
    #[must_use]
    pub const fn block_x(&self) -> u32 {
        self.tile_n / self.reg_n
    }

    #[must_use]
    pub const fn block_y(&self) -> u32 {
        self.tile_m / self.reg_m
    }

    #[must_use]
    pub const fn sram_bytes(&self) -> u64 {
        let a = (self.tile_m as u64) * (self.tile_k as u64) * 4;
        let b = (self.tile_k as u64) * (self.tile_n as u64) * 4;
        (a + b) * (self.pipe_stages as u64)
    }
}

/// Generate a diverse, realistic set of GEMM tile/micro-tile/swizzle/register-cap candidates
/// respecting `max_sram_bytes` on the target GPU. Includes a tightly register-capped candidate
/// so live `cuLink*` spill-pruning is always exercised empirically.
#[must_use]
pub fn generate_gemm_tune_candidates(max_sram_bytes: u64) -> Vec<TuneCandidate> {
    let raw = [
        ("t32x32x16_r2x2", 32, 32, 16, 2, 2, false, 1, 0),
        ("t64x64x8_r4x4", 64, 64, 8, 4, 4, false, 1, 0),
        ("t64x64x16_r4x4_noswiz", 64, 64, 16, 4, 4, false, 1, 0),
        ("t64x64x16_r4x4_xor", 64, 64, 16, 4, 4, true, 1, 0),
        ("t64x64x32_r4x4_xor", 64, 64, 32, 4, 4, true, 1, 0),
        ("t128x64x8_r8x4_xor", 128, 64, 8, 8, 4, true, 1, 0),
        ("t64x128x8_r4x8_xor", 64, 128, 8, 4, 8, true, 1, 0),
        ("t128x128x8_r8x8_noswiz", 128, 128, 8, 8, 8, false, 1, 0),
        ("t128x128x8_r8x8_xor", 128, 128, 8, 8, 8, true, 1, 0),
        ("t128x128x16_r8x8_xor", 128, 128, 16, 8, 8, true, 1, 0),
        // Tight register cap (`32` regs for 64 accumulators) forces ptxas local-memory spills,
        // proving the live autotuner prunes spilling configs automatically!
        (
            "t128x128x8_r8x8_cap32_spill",
            128,
            128,
            8,
            8,
            8,
            true,
            1,
            32,
        ),
    ];

    raw.into_iter()
        .map(
            |(name, tile_m, tile_n, tile_k, reg_m, reg_n, swizzle_xor, pipe_stages, max_regs)| {
                TuneCandidate {
                    name: name.to_owned(),
                    tile_m,
                    tile_n,
                    tile_k,
                    reg_m,
                    reg_n,
                    swizzle_xor,
                    pipe_stages,
                    max_regs,
                }
            },
        )
        .filter(|c| c.sram_bytes() <= max_sram_bytes)
        .collect()
}

/// Generate Tensor Core (`ldmatrix.x4` + `mma.sync`) schedule candidates across BOTH
/// `64x64x32` (4 warps, 16 KiB SRAM) and `128x64x32` (8 warps, 24 KiB SRAM, 2x B reuse)
/// tile geometries and register-budget tiers (including a tight `cap32` spill canary).
#[must_use]
pub fn generate_tc_tune_candidates(max_sram_bytes: u64) -> Vec<TuneCandidate> {
    let raw = [
        ("tc_64x64x32_w2x2_free", 64, 64, 32, 16, 16, true, 2, 0),
        ("tc_64x64x32_w2x2_r128", 64, 64, 32, 16, 16, true, 2, 128),
        ("tc_64x64x32_w2x2_r96", 64, 64, 32, 16, 16, true, 2, 96),
        ("tc_64x64x32_w2x2_r80", 64, 64, 32, 16, 16, true, 2, 80),
        ("tc_128x64x32_w4x2_free", 128, 64, 32, 16, 16, true, 2, 0),
        ("tc_128x64x32_w4x2_r128", 128, 64, 32, 16, 16, true, 2, 128),
        ("tc_128x64x32_w4x2_r96", 128, 64, 32, 16, 16, true, 2, 96),
        // Tight register cap (`32` regs for 32 FP32 accumulators + addr regs) forces ptxas spills!
        (
            "tc_64x64x32_w2x2_cap32_spill",
            64,
            64,
            32,
            16,
            16,
            true,
            2,
            32,
        ),
    ];
    raw.into_iter()
        .map(
            |(name, tile_m, tile_n, tile_k, reg_m, reg_n, swizzle_xor, pipe_stages, max_regs)| {
                TuneCandidate {
                    name: name.to_owned(),
                    tile_m,
                    tile_n,
                    tile_k,
                    reg_m,
                    reg_n,
                    swizzle_xor,
                    pipe_stages,
                    max_regs,
                }
            },
        )
        .filter(|c| {
            let tc_sram = ((c.tile_m as u64) * (c.tile_k as u64) * 2
                + (c.tile_k as u64) * (c.tile_n as u64) * 2)
                * (c.pipe_stages as u64);
            tc_sram <= max_sram_bytes
        })
        .collect()
}

/// Generate M29 Split-K (`1, 2, 4, 8`) + `128x128x32` high-AI Tensor Core GEMM schedule candidates.
/// Here `pipe_stages` encodes `split_k` for `64x64x32` candidates (`1, 2, 4, 8`) and `tile_m = 128,
/// tile_n = 128` selects the 8-warp `128x128x32` high-AI kernel!
#[must_use]
pub fn generate_tc_splitk_candidates(max_sram_bytes: u64) -> Vec<TuneCandidate> {
    let raw = [
        ("tc_64x64x32_sk1", 64, 64, 32, 16, 16, true, 1, 0),
        ("tc_64x64x32_sk2", 64, 64, 32, 16, 16, true, 2, 0),
        ("tc_64x64x32_sk4", 64, 64, 32, 16, 16, true, 4, 0),
        ("tc_64x64x32_sk8", 64, 64, 32, 16, 16, true, 8, 0),
        ("tc_128x128x32_w4x2_free", 128, 128, 32, 16, 16, true, 1, 0),
        (
            "tc_128x128x32_w4x2_r128",
            128,
            128,
            32,
            16,
            16,
            true,
            1,
            128,
        ),
        (
            "tc_64x64x32_sk1_cap32_spill",
            64,
            64,
            32,
            16,
            16,
            true,
            1,
            32,
        ),
    ];
    raw.into_iter()
        .map(
            |(name, tile_m, tile_n, tile_k, reg_m, reg_n, swizzle_xor, pipe_stages, max_regs)| {
                TuneCandidate {
                    name: name.to_owned(),
                    tile_m,
                    tile_n,
                    tile_k,
                    reg_m,
                    reg_n,
                    swizzle_xor,
                    pipe_stages,
                    max_regs,
                }
            },
        )
        .filter(|c| {
            let stages = if c.tile_m == 128 { 2_u64 } else { 3_u64 };
            let tc_sram = ((c.tile_m as u64) * (c.tile_k as u64) * 2
                + (c.tile_k as u64) * (c.tile_n as u64) * 2)
                * stages;
            tc_sram <= max_sram_bytes
        })
        .collect()
}

/// Generate `t1.58 TwoBitFast` (`lop3.b32` + `mma.sync`) schedule candidates (with spill canary).
#[must_use]
pub fn generate_t158_tune_candidates(max_sram_bytes: u64) -> Vec<TuneCandidate> {
    let raw = [
        ("t158_32x64x32_w4_free", 32, 64, 32, 8, 16, true, 2, 0),
        ("t158_32x64x32_w4_r96", 32, 64, 32, 8, 16, true, 2, 96),
        ("t158_32x64x32_w4_r80", 32, 64, 32, 8, 16, true, 2, 80),
        ("t158_32x64x32_w4_r64", 32, 64, 32, 8, 16, true, 2, 64),
        (
            "t158_32x64x32_w4_cap32_spill",
            32,
            64,
            32,
            8,
            16,
            true,
            2,
            32,
        ),
    ];
    raw.into_iter()
        .map(
            |(name, tile_m, tile_n, tile_k, reg_m, reg_n, swizzle_xor, pipe_stages, max_regs)| {
                TuneCandidate {
                    name: name.to_owned(),
                    tile_m,
                    tile_n,
                    tile_k,
                    reg_m,
                    reg_n,
                    swizzle_xor,
                    pipe_stages,
                    max_regs,
                }
            },
        )
        .filter(|_| 8192 <= max_sram_bytes)
        .collect()
}

/// Generate Crown Jewel `Jagged CSR + t1.58 TwoBitFast + mma.sync` MoE schedule candidates.
#[must_use]
pub fn generate_jagged_moe_tune_candidates(max_sram_bytes: u64) -> Vec<TuneCandidate> {
    let raw = [
        ("jagged_t158_32x64x32_free", 32, 64, 32, 8, 16, true, 2, 0),
        ("jagged_t158_32x64x32_r96", 32, 64, 32, 8, 16, true, 2, 96),
        ("jagged_t158_32x64x32_r80", 32, 64, 32, 8, 16, true, 2, 80),
        ("jagged_t158_32x64x32_r64", 32, 64, 32, 8, 16, true, 2, 64),
        ("jagged_t158_32x64x32_r48", 32, 64, 32, 8, 16, true, 2, 48),
        (
            "jagged_t158_32x64x32_cap32_spill",
            32,
            64,
            32,
            8,
            16,
            true,
            2,
            32,
        ),
    ];
    raw.into_iter()
        .map(
            |(name, tile_m, tile_n, tile_k, reg_m, reg_n, swizzle_xor, pipe_stages, max_regs)| {
                TuneCandidate {
                    name: name.to_owned(),
                    tile_m,
                    tile_n,
                    tile_k,
                    reg_m,
                    reg_n,
                    swizzle_xor,
                    pipe_stages,
                    max_regs,
                }
            },
        )
        .filter(|_| 8192 <= max_sram_bytes)
        .collect()
}

/// Lookup key uniquely identifying a tuned hardware kernel + problem shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduleCacheKey {
    pub gpu_arch: String,
    pub gpu_name: String,
    pub kernel_sig: String,
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub dtype: String,
}

/// Empirically benchmarked winning schedule persisted in `.strata-cache/schedules.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct TunedScheduleEntry {
    pub key: ScheduleCacheKey,
    pub winner: TuneCandidate,
    pub measured_us: f64,
    pub achieved_tflops: f64,
    pub registers_used: u32,
    pub spill_bytes: u32,
    pub candidates_evaluated: usize,
    pub candidates_pruned_spill: usize,
}

/// Persistent `.strata-cache/schedules.json` store.
#[derive(Debug, Clone, Default)]
pub struct ScheduleCache {
    pub entries: Vec<TunedScheduleEntry>,
}

impl ScheduleCache {
    /// Load cache from `path` (returns empty cache if file does not yet exist).
    pub fn load(path: &Path) -> Result<Self, String> {
        if !path.is_file() {
            return Ok(Self::default());
        }
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed reading schedule cache `{}`: {e}", path.display()))?;
        parse_cache_json(&text)
    }

    /// Look up a cached schedule entry matching `key`.
    #[must_use]
    pub fn find(&self, key: &ScheduleCacheKey) -> Option<&TunedScheduleEntry> {
        self.entries.iter().find(|e| e.key == *key)
    }

    /// Insert or replace an entry for `entry.key`.
    pub fn upsert(&mut self, entry: TunedScheduleEntry) {
        if let Some(slot) = self.entries.iter_mut().find(|e| e.key == entry.key) {
            *slot = entry;
        } else {
            self.entries.push(entry);
        }
    }

    /// Persist cache deterministically to `path` (creating parent directories if needed).
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating cache dir `{}`: {e}", parent.display()))?;
        }
        let json = render_cache_json(self);
        fs::write(path, json)
            .map_err(|e| format!("failed writing schedule cache `{}`: {e}", path.display()))
    }
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn render_cache_json(cache: &ScheduleCache) -> String {
    let mut out = String::from("{\n  \"version\": 1,\n  \"entries\": [\n");
    for (idx, e) in cache.entries.iter().enumerate() {
        let comma = if idx + 1 < cache.entries.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(out, "    {{");
        let _ = writeln!(
            out,
            "      \"gpu_arch\": \"{}\",",
            escape_json_str(&e.key.gpu_arch)
        );
        let _ = writeln!(
            out,
            "      \"gpu_name\": \"{}\",",
            escape_json_str(&e.key.gpu_name)
        );
        let _ = writeln!(
            out,
            "      \"kernel_sig\": \"{}\",",
            escape_json_str(&e.key.kernel_sig)
        );
        let _ = writeln!(out, "      \"m\": {},", e.key.m);
        let _ = writeln!(out, "      \"k\": {},", e.key.k);
        let _ = writeln!(out, "      \"n\": {},", e.key.n);
        let _ = writeln!(
            out,
            "      \"dtype\": \"{}\",",
            escape_json_str(&e.key.dtype)
        );
        let _ = writeln!(
            out,
            "      \"winner_name\": \"{}\",",
            escape_json_str(&e.winner.name)
        );
        let _ = writeln!(out, "      \"tile_m\": {},", e.winner.tile_m);
        let _ = writeln!(out, "      \"tile_n\": {},", e.winner.tile_n);
        let _ = writeln!(out, "      \"tile_k\": {},", e.winner.tile_k);
        let _ = writeln!(out, "      \"reg_m\": {},", e.winner.reg_m);
        let _ = writeln!(out, "      \"reg_n\": {},", e.winner.reg_n);
        let _ = writeln!(out, "      \"swizzle_xor\": {},", e.winner.swizzle_xor);
        let _ = writeln!(out, "      \"pipe_stages\": {},", e.winner.pipe_stages);
        let _ = writeln!(out, "      \"max_regs\": {},", e.winner.max_regs);
        let _ = writeln!(out, "      \"measured_us\": {:.4},", e.measured_us);
        let _ = writeln!(out, "      \"achieved_tflops\": {:.4},", e.achieved_tflops);
        let _ = writeln!(out, "      \"registers_used\": {},", e.registers_used);
        let _ = writeln!(out, "      \"spill_bytes\": {},", e.spill_bytes);
        let _ = writeln!(
            out,
            "      \"candidates_evaluated\": {},",
            e.candidates_evaluated
        );
        let _ = writeln!(
            out,
            "      \"candidates_pruned_spill\": {}",
            e.candidates_pruned_spill
        );
        let _ = writeln!(out, "    }}{comma}");
    }
    out.push_str("  ]\n}\n");
    out
}

fn extract_str_field(block: &str, key: &str) -> Result<String, String> {
    let needle = format!("\"{key}\":");
    let pos = block
        .find(&needle)
        .ok_or_else(|| format!("missing JSON string field `{key}`"))?;
    let rest = block[pos + needle.len()..].trim_start();
    let rest = rest
        .strip_prefix('"')
        .ok_or_else(|| format!("expected string value for `{key}`"))?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Ok(out),
            '\\' => {
                let esc = chars
                    .next()
                    .ok_or_else(|| format!("unterminated escape in `{key}`"))?;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    other => out.push(other),
                }
            }
            other => out.push(other),
        }
    }
    Err(format!("unterminated string for `{key}`"))
}

fn extract_raw_field<'a>(block: &'a str, key: &str) -> Result<&'a str, String> {
    let needle = format!("\"{key}\":");
    let pos = block
        .find(&needle)
        .ok_or_else(|| format!("missing JSON field `{key}`"))?;
    let rest = block[pos + needle.len()..].trim_start();
    let end = rest.find([',', '\n', '}']).unwrap_or(rest.len());
    Ok(rest[..end].trim())
}

fn parse_cache_json(text: &str) -> Result<ScheduleCache, String> {
    let mut entries = Vec::new();
    let Some(arr_start) = text.find('[') else {
        return Ok(ScheduleCache::default());
    };
    let Some(arr_end) = text.rfind(']') else {
        return Err("malformed schedule cache JSON: missing `]`".to_owned());
    };
    let body = &text[arr_start + 1..arr_end];
    let mut depth = 0_i32;
    let mut obj_start: Option<usize> = None;
    for (idx, ch) in body.char_indices() {
        if ch == '{' {
            if depth == 0 {
                obj_start = Some(idx);
            }
            depth += 1;
        } else if ch == '}' {
            depth -= 1;
            if depth == 0
                && let Some(st) = obj_start.take()
            {
                let blk = &body[st..=idx];
                entries.push(parse_entry_block(blk)?);
            }
        }
    }
    Ok(ScheduleCache { entries })
}

fn parse_entry_block(blk: &str) -> Result<TunedScheduleEntry, String> {
    let parse_u32 = |k: &str| -> Result<u32, String> {
        extract_raw_field(blk, k)?
            .parse::<u32>()
            .map_err(|e| format!("invalid u32 `{k}`: {e}"))
    };
    let parse_usize = |k: &str| -> Result<usize, String> {
        extract_raw_field(blk, k)?
            .parse::<usize>()
            .map_err(|e| format!("invalid usize `{k}`: {e}"))
    };
    let parse_f64 = |k: &str| -> Result<f64, String> {
        extract_raw_field(blk, k)?
            .parse::<f64>()
            .map_err(|e| format!("invalid f64 `{k}`: {e}"))
    };
    let parse_bool = |k: &str| -> Result<bool, String> {
        extract_raw_field(blk, k)?
            .parse::<bool>()
            .map_err(|e| format!("invalid bool `{k}`: {e}"))
    };

    Ok(TunedScheduleEntry {
        key: ScheduleCacheKey {
            gpu_arch: extract_str_field(blk, "gpu_arch")?,
            gpu_name: extract_str_field(blk, "gpu_name")?,
            kernel_sig: extract_str_field(blk, "kernel_sig")?,
            m: parse_u32("m")?,
            k: parse_u32("k")?,
            n: parse_u32("n")?,
            dtype: extract_str_field(blk, "dtype")?,
        },
        winner: TuneCandidate {
            name: extract_str_field(blk, "winner_name")?,
            tile_m: parse_u32("tile_m")?,
            tile_n: parse_u32("tile_n")?,
            tile_k: parse_u32("tile_k")?,
            reg_m: parse_u32("reg_m")?,
            reg_n: parse_u32("reg_n")?,
            swizzle_xor: parse_bool("swizzle_xor")?,
            pipe_stages: parse_u32("pipe_stages")?,
            max_regs: parse_u32("max_regs")?,
        },
        measured_us: parse_f64("measured_us")?,
        achieved_tflops: parse_f64("achieved_tflops")?,
        registers_used: parse_u32("registers_used")?,
        spill_bytes: parse_u32("spill_bytes")?,
        candidates_evaluated: parse_usize("candidates_evaluated")?,
        candidates_pruned_spill: parse_usize("candidates_pruned_spill")?,
    })
}
