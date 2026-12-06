//! Milestone 32 — Wave-Quantized Evolutionary Hardware Superoptimizer (`strata-opt`).
//!
//! Models physical GPU SM wave quantization, register-occupancy cliffs (refined online from real
//! `cuLink*` CUBIN register counts), L2 cache working-set residency, and Split-K reduction traffic
//! to evolve zero-spill PTX schedules tailored to the live probed GPU.

use std::collections::BTreeMap;
use std::fmt;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

/// Shared-memory bank-conflict avoidance layout strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SwizzleMode {
    /// Zero-padding XOR swizzle (`chunk ^ (row & 3)`): minimal SRAM footprint.
    Xor,
    /// Padded row stride (`+16 B`): zero XOR ALU overhead at slight SRAM cost.
    Pad,
}

impl SwizzleMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Xor => "xor",
            Self::Pad => "pad",
        }
    }

    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "xor" => Some(Self::Xor),
            "pad" => Some(Self::Pad),
            _ => None,
        }
    }
}

/// Complete parametric Tensor Core GEMM schedule chromosome evolved by the superoptimizer.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SuperoptConfig {
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub warp_m: u32,
    pub warp_n: u32,
    pub split_k: u32,
    pub stages: u32,
    pub swizzle_mode: SwizzleMode,
    pub l2_group_m: u32,
    /// Optional `CU_JIT_MAX_REGISTERS` cap (`0` = unconstrained `ptxas`).
    pub maxrregcount: u32,
    /// `0` = standard 2D/3D grid; `> 0` = persistent CTA wave grid (`sm_count * waves` CTAs).
    pub persistent_cta_waves: u32,
}

impl SuperoptConfig {
    #[must_use]
    pub const fn threads_per_block(&self) -> u32 {
        self.warp_m * self.warp_n * 32
    }

    #[must_use]
    pub const fn sram_bytes(&self) -> u64 {
        let pad_extra_a: u64 = match self.swizzle_mode {
            SwizzleMode::Xor => 0,
            SwizzleMode::Pad => (self.tile_m as u64) * 16,
        };
        let pad_extra_b: u64 = match self.swizzle_mode {
            SwizzleMode::Xor => 0,
            SwizzleMode::Pad => (self.tile_k as u64) * 16,
        };
        let a_stage = (self.tile_m as u64) * (self.tile_k as u64) * 2 + pad_extra_a;
        let b_stage = (self.tile_k as u64) * (self.tile_n as u64) * 2 + pad_extra_b;
        (a_stage + b_stage) * (self.stages as u64)
    }

    /// Canonical compact schedule name for logs and persistent cache keys.
    #[must_use]
    pub fn label(&self) -> String {
        let r = if self.maxrregcount == 0 {
            "free".to_owned()
        } else {
            format!("r{}", self.maxrregcount)
        };
        let p = if self.persistent_cta_waves == 0 {
            "grid".to_owned()
        } else {
            format!("pw{}", self.persistent_cta_waves)
        };
        format!(
            "tc_{}x{}x{}_w{}x{}_sk{}_st{}_{}_g{}_{}_{}",
            self.tile_m,
            self.tile_n,
            self.tile_k,
            self.warp_m,
            self.warp_n,
            self.split_k,
            self.stages,
            self.swizzle_mode.as_str(),
            self.l2_group_m,
            r,
            p
        )
    }

    /// Estimated baseline register count per thread prior to live `cuLink*` observation.
    #[must_use]
    pub const fn estimated_regs_per_thread(&self) -> u32 {
        let accs = (self.tile_m / self.warp_m) * (self.tile_n / self.warp_n) / 32;
        let est = accs + 54;
        if self.maxrregcount > 0 && self.maxrregcount < est {
            self.maxrregcount
        } else {
            est
        }
    }

    /// True if the schedule's tile/warp/stage parameters are supported by `emit_superopt_tc`.
    #[must_use]
    pub fn is_valid(&self, silicon: &SiliconSpec) -> bool {
        let geom_ok = matches!(
            (
                self.tile_m,
                self.tile_n,
                self.tile_k,
                self.warp_m,
                self.warp_n
            ),
            (64, 64, 32, 2, 2) | (128, 64, 32, 4, 2) | (64, 128, 32, 2, 4) | (128, 128, 32, 4, 2)
        );
        let split_ok = matches!(self.split_k, 1..=8);
        let stage_ok = if silicon.compute_major >= 8 {
            matches!(self.stages, 2 | 3)
        } else {
            self.stages == 2
        };
        let group_ok = matches!(self.l2_group_m, 1 | 2 | 4 | 8 | 16);
        let reg_ok = matches!(self.maxrregcount, 0 | 64 | 80 | 96 | 128 | 160 | 192);
        let pers_ok = self.persistent_cta_waves <= 2;
        let sram_limit = silicon
            .max_sram_per_block_optin
            .max(silicon.max_sram_per_block);
        geom_ok
            && split_ok
            && stage_ok
            && group_ok
            && reg_ok
            && pers_ok
            && self.sram_bytes() <= sram_limit
    }
}

impl fmt::Display for SuperoptConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.label())
    }
}

/// Live-probed physical GPU characteristics driving wave quantization, occupancy, and L2 modeling.
#[derive(Debug, Clone, PartialEq)]
pub struct SiliconSpec {
    pub device_name: String,
    pub device_uuid: String,
    pub compute_major: u32,
    pub compute_minor: u32,
    pub sm_count: u32,
    pub max_threads_per_sm: u32,
    pub max_blocks_per_sm: u32,
    pub max_regs_per_sm: u32,
    pub max_regs_per_block: u32,
    pub max_sram_per_block: u64,
    pub max_sram_per_block_optin: u64,
    pub max_sram_per_sm: u64,
    pub l2_cache_bytes: u64,
    pub measured_hbm_bw_gb_s: f64,
    pub measured_l2_bw_gb_s: f64,
    pub measured_fp32_tflops: f64,
    pub measured_tc_tflops: f64,
    /// Native FP8 Tensor Core ceiling (`m16n8k32` on `sm_89+`, `0.0` on `sm_75`/`sm_80`).
    pub measured_fp8_tflops: f64,
    /// True when the GPU natively executes FP8 `mma.sync.aligned.m16n8k32` (`sm_89+`).
    pub supports_fp8_mma: bool,
    /// Hardware `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE` (`0` on `sm_75`, `36 MiB` on L4).
    pub max_persisting_l2_bytes: u64,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
}

impl SiliconSpec {
    #[must_use]
    pub fn sm_arch(&self) -> String {
        format!("sm_{}{}", self.compute_major, self.compute_minor)
    }

    /// True on massive-L2 / narrow-HBM silicon (e.g. NVIDIA L4: 48 MiB L2 @ 3,572 GB/s vs 339 GB/s HBM).
    #[must_use]
    pub fn is_l2_dominant(&self) -> bool {
        self.l2_cache_bytes >= 32 * 1024 * 1024
            && self.measured_l2_bw_gb_s >= self.measured_hbm_bw_gb_s.max(1.0) * 5.0
    }

    #[must_use]
    pub const fn supports_l2_persistence(&self) -> bool {
        self.max_persisting_l2_bytes > 0
    }

    /// Empirical NVIDIA L4 (`sm_89`) silicon specification (verified live in v8.1 cloud run).
    #[must_use]
    pub fn nvidia_l4_24gb() -> Self {
        Self {
            device_name: "NVIDIA L4".to_owned(),
            device_uuid: "GPU-ref-sm89-l4".to_owned(),
            compute_major: 8,
            compute_minor: 9,
            sm_count: 58,
            max_threads_per_sm: 1536,
            max_blocks_per_sm: 24,
            max_regs_per_sm: 65_536,
            max_regs_per_block: 65_536,
            max_sram_per_block: 48 * 1024,
            max_sram_per_block_optin: 99 * 1024,
            max_sram_per_sm: 100 * 1024,
            l2_cache_bytes: 48 * 1024 * 1024,
            measured_hbm_bw_gb_s: 339.0,
            measured_l2_bw_gb_s: 3572.0,
            measured_fp32_tflops: 30.3,
            measured_tc_tflops: 118.0,
            measured_fp8_tflops: 242.0,
            supports_fp8_mma: true,
            max_persisting_l2_bytes: 36 * 1024 * 1024,
            total_vram_bytes: 24 * 1024 * 1024 * 1024,
            free_vram_bytes: 22 * 1024 * 1024 * 1024,
        }
    }

    /// Reference NVIDIA A100 SXM4 (`sm_80`) silicon specification.
    #[must_use]
    pub fn nvidia_a100_80gb() -> Self {
        Self {
            device_name: "NVIDIA A100-SXM4-80GB".to_owned(),
            device_uuid: "GPU-ref-sm80-a100".to_owned(),
            compute_major: 8,
            compute_minor: 0,
            sm_count: 108,
            max_threads_per_sm: 2048,
            max_blocks_per_sm: 32,
            max_regs_per_sm: 65_536,
            max_regs_per_block: 65_536,
            max_sram_per_block: 48 * 1024,
            max_sram_per_block_optin: 163 * 1024,
            max_sram_per_sm: 164 * 1024,
            l2_cache_bytes: 40 * 1024 * 1024,
            measured_hbm_bw_gb_s: 2039.0,
            measured_l2_bw_gb_s: 4800.0,
            measured_fp32_tflops: 19.5,
            measured_tc_tflops: 312.0,
            measured_fp8_tflops: 0.0,
            supports_fp8_mma: false,
            max_persisting_l2_bytes: 30 * 1024 * 1024,
            total_vram_bytes: 80 * 1024 * 1024 * 1024,
            free_vram_bytes: 78 * 1024 * 1024 * 1024,
        }
    }

    /// Reference NVIDIA H100 SXM5 (`sm_90a`) silicon specification.
    #[must_use]
    pub fn nvidia_h100_sxm() -> Self {
        Self {
            device_name: "NVIDIA H100-SXM5-80GB".to_owned(),
            device_uuid: "GPU-ref-sm90a-h100".to_owned(),
            compute_major: 9,
            compute_minor: 0,
            sm_count: 132,
            max_threads_per_sm: 2048,
            max_blocks_per_sm: 32,
            max_regs_per_sm: 65_536,
            max_regs_per_block: 65_536,
            max_sram_per_block: 48 * 1024,
            max_sram_per_block_optin: 227 * 1024,
            max_sram_per_sm: 228 * 1024,
            l2_cache_bytes: 50 * 1024 * 1024,
            measured_hbm_bw_gb_s: 3350.0,
            measured_l2_bw_gb_s: 9000.0,
            measured_fp32_tflops: 67.0,
            measured_tc_tflops: 989.0,
            measured_fp8_tflops: 1979.0,
            supports_fp8_mma: true,
            max_persisting_l2_bytes: 38 * 1024 * 1024,
            total_vram_bytes: 80 * 1024 * 1024 * 1024,
            free_vram_bytes: 78 * 1024 * 1024 * 1024,
        }
    }

    /// Reference NVIDIA B200 (`sm_100a`) silicon specification.
    #[must_use]
    pub fn nvidia_b200() -> Self {
        Self {
            device_name: "NVIDIA B200".to_owned(),
            device_uuid: "GPU-ref-sm100a-b200".to_owned(),
            compute_major: 10,
            compute_minor: 0,
            sm_count: 160,
            max_threads_per_sm: 2048,
            max_blocks_per_sm: 32,
            max_regs_per_sm: 65_536,
            max_regs_per_block: 65_536,
            max_sram_per_block: 48 * 1024,
            max_sram_per_block_optin: 227 * 1024,
            max_sram_per_sm: 228 * 1024,
            l2_cache_bytes: 128 * 1024 * 1024,
            measured_hbm_bw_gb_s: 8000.0,
            measured_l2_bw_gb_s: 18000.0,
            measured_fp32_tflops: 90.0,
            measured_tc_tflops: 2250.0,
            measured_fp8_tflops: 4500.0,
            supports_fp8_mma: true,
            max_persisting_l2_bytes: 96 * 1024 * 1024,
            total_vram_bytes: 192 * 1024 * 1024 * 1024,
            free_vram_bytes: 188 * 1024 * 1024 * 1024,
        }
    }
}

/// Cross-architecture recommendation produced by Superopt v2 for a target `(SiliconSpec, M, K, N)`.
#[derive(Debug, Clone, PartialEq)]
pub struct SuperoptArchRecommendation {
    pub sm_arch: String,
    pub best_config: SuperoptConfig,
    pub eval: SurrogateEval,
    pub use_l2_persistence: bool,
    pub recommended_l2_budget_bytes: u64,
    pub use_fp8_blockscaled_mma: bool,
    pub predicted_fp8_speedup: f64,
}

/// Compute Superopt v2 cross-architecture recommendation (optimal schedule + L2 persistence + FP8 selector).
#[must_use]
pub fn recommend_arch_strategy(
    silicon: &SiliconSpec,
    m: u32,
    k: u32,
    n: u32,
) -> SuperoptArchRecommendation {
    let mut evo = EvolutionarySuperopt::new(m, k, n, silicon.clone());
    let seeds = evo.seed_generation(16);
    let (best_config, eval) = seeds.into_iter().next().unwrap_or_else(|| {
        let fallback = SuperoptConfig {
            tile_m: 64,
            tile_n: 64,
            tile_k: 32,
            warp_m: 2,
            warp_n: 2,
            split_k: 1,
            stages: if silicon.compute_major >= 8 { 3 } else { 2 },
            swizzle_mode: SwizzleMode::Xor,
            l2_group_m: if silicon.is_l2_dominant() { 16 } else { 8 },
            maxrregcount: 0,
            persistent_cta_waves: 0,
        };
        let ev = evaluate_surrogate(&fallback, m, k, n, silicon, None, 1.0);
        (fallback, ev)
    });

    let working_bytes = (u64::from(m) * u64::from(k) + u64::from(k) * u64::from(n)) * 2;
    let use_l2_persistence = silicon.supports_l2_persistence()
        && (silicon.is_l2_dominant() || working_bytes <= silicon.max_persisting_l2_bytes * 2);
    let recommended_l2_budget_bytes = if use_l2_persistence {
        silicon
            .max_persisting_l2_bytes
            .min(silicon.l2_cache_bytes.saturating_mul(3) / 4)
    } else {
        0
    };
    let use_fp8_blockscaled_mma = silicon.supports_fp8_mma && k >= 128 && m >= 64 && n >= 64;
    let predicted_fp8_speedup = if use_fp8_blockscaled_mma && silicon.measured_tc_tflops > 0.0 {
        let ratio = silicon.measured_fp8_tflops / silicon.measured_tc_tflops;
        // Account for 1x128/128x128 block-scale promotion overhead (~8-12%).
        (ratio * 0.90).clamp(1.15, 2.0)
    } else {
        1.0
    };

    SuperoptArchRecommendation {
        sm_arch: silicon.sm_arch(),
        best_config,
        eval,
        use_l2_persistence,
        recommended_l2_budget_bytes,
        use_fp8_blockscaled_mma,
        predicted_fp8_speedup,
    }
}

/// Analytical wave-quantization, register-occupancy, and L2-fit diagnostics for a candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurrogateEval {
    pub total_tiles: u32,
    pub ctas_per_sm: u32,
    pub wave_capacity: u32,
    pub full_waves: f64,
    /// Fraction of SM slots actively doing work across all waves (`1.0` = zero tail waste).
    pub wave_efficiency: f64,
    /// Estimated L2 hit rate (`0.0..=0.95`) based on active working set vs real `L2_CACHE_SIZE`.
    pub l2_hit_rate: f64,
    /// Predicted kernel runtime in microseconds (lower is better).
    pub predicted_us: f64,
}

/// Predict SM wave quantization, occupancy cliffs, L2 hit rate, and latency for `(cfg, M, K, N)`.
#[must_use]
pub fn evaluate_surrogate(
    cfg: &SuperoptConfig,
    m: u32,
    k: u32,
    n: u32,
    silicon: &SiliconSpec,
    observed_regs: Option<u32>,
    family_calibration: f64,
) -> SurrogateEval {
    let tiles_m = m.div_ceil(cfg.tile_m);
    let tiles_n = n.div_ceil(cfg.tile_n);
    let total_tiles = tiles_m.saturating_mul(tiles_n).saturating_mul(cfg.split_k);

    let threads = cfg.threads_per_block().max(32);
    let regs = observed_regs
        .unwrap_or_else(|| cfg.estimated_regs_per_thread())
        .max(32);
    // NVIDIA hardware allocates registers at 256-register granularity per warp (8 regs/thread step).
    let aligned_regs_per_warp = (regs * 32).div_ceil(256) * 256;
    let regs_per_block = aligned_regs_per_warp.saturating_mul(threads / 32);

    let by_threads = silicon.max_threads_per_sm / threads;
    let by_regs = silicon
        .max_regs_per_sm
        .checked_div(regs_per_block)
        .unwrap_or(silicon.max_blocks_per_sm);
    let sram = cfg.sram_bytes().max(1);
    let by_sram = (silicon.max_sram_per_sm / sram) as u32;
    let ctas_per_sm = silicon
        .max_blocks_per_sm
        .min(by_threads)
        .min(by_regs)
        .min(by_sram)
        .max(1);

    let wave_capacity = silicon.sm_count.saturating_mul(ctas_per_sm).max(1);
    let (wave_efficiency, full_waves) = if cfg.persistent_cta_waves > 0 {
        let resident = silicon
            .sm_count
            .saturating_mul(cfg.persistent_cta_waves.min(ctas_per_sm).max(1));
        let waves_exec = total_tiles.div_ceil(resident.max(1));
        let eff = f64::from(total_tiles) / f64::from(waves_exec.saturating_mul(resident).max(1));
        (
            eff.clamp(0.05, 1.0),
            f64::from(total_tiles) / f64::from(resident.max(1)),
        )
    } else {
        let waves_exec = total_tiles.div_ceil(wave_capacity);
        let eff =
            f64::from(total_tiles) / f64::from(waves_exec.saturating_mul(wave_capacity).max(1));
        (
            eff.clamp(0.05, 1.0),
            f64::from(total_tiles) / f64::from(wave_capacity),
        )
    };

    // Estimate active L2 working set for one concurrent wave of tiles under `l2_group_m`.
    let group_m = cfg.l2_group_m.min(tiles_m).max(1);
    let concurrent_n = wave_capacity.div_ceil(group_m).min(tiles_n).max(1);
    let k_slice = k.div_ceil(cfg.split_k).max(cfg.tile_k);
    let active_a_bytes = f64::from(group_m * cfg.tile_m) * f64::from(k_slice) * 2.0;
    let active_b_bytes = f64::from(concurrent_n * cfg.tile_n) * f64::from(k_slice) * 2.0;
    let working_set = active_a_bytes + active_b_bytes;
    let l2_cap = (silicon.l2_cache_bytes.max(256 * 1024)) as f64;
    let l2_ratio = l2_cap / working_set.max(1.0);
    // On `sm_80+` with hardware persisting L2 (especially 48 MiB L4), pinned high-reuse slices lift hit rate up to 94%.
    let persist_bonus = if silicon.supports_l2_persistence()
        && working_set <= (silicon.max_persisting_l2_bytes as f64) * 1.5
    {
        if silicon.is_l2_dominant() { 0.09 } else { 0.04 }
    } else {
        0.0
    };
    let l2_hit_rate = (l2_ratio.min(1.0) * 0.85 + persist_bonus).clamp(0.05, 0.94);

    // Tile-level data volume + Split-K partial reduction HBM cost.
    let tile_reads =
        f64::from(total_tiles) * f64::from(k_slice) * f64::from(cfg.tile_m + cfg.tile_n) * 2.0;
    let out_writes = f64::from(m) * f64::from(n) * 4.0;
    let splitk_reduce_bytes = if cfg.split_k > 1 {
        // Each split writes partial FP32 C, then reduction reads all splits + writes final C.
        f64::from(m) * f64::from(n) * 4.0 * (2.0 * f64::from(cfg.split_k) + 1.0)
    } else {
        0.0
    };

    let hbm_bw = silicon.measured_hbm_bw_gb_s.max(50.0);
    let l2_bw = silicon.measured_l2_bw_gb_s.max(hbm_bw * 1.5);
    let eff_bw_gb_s = 1.0 / ((1.0 - l2_hit_rate) / hbm_bw + l2_hit_rate / l2_bw);
    // 3-stage `cp.async` pipeline hides global memory stall latency on Ampere/Ada/Hopper/Blackwell (`sm_80+`).
    let stage_latency_factor = if silicon.compute_major >= 8 && cfg.stages >= 3 {
        0.90
    } else {
        1.00
    };
    let mem_us = ((tile_reads / (eff_bw_gb_s * 1e3))
        + ((out_writes + splitk_reduce_bytes) / (hbm_bw * 1e3)))
        * stage_latency_factor;

    let flops = 2.0 * f64::from(m) * f64::from(k) * f64::from(n);
    // Compute utilization scales with wave efficiency and occupancy (1 CTA/SM has higher stall risk).
    let occ_factor = match ctas_per_sm {
        0 | 1 => 0.78,
        2 => 0.94,
        _ => 1.00,
    };
    let eff_tc_tflops =
        (silicon.measured_tc_tflops.max(1.0) * wave_efficiency * occ_factor).max(0.5);
    let compute_us = flops / (eff_tc_tflops * 1e6);

    // Slight persistent-wave launch bonus when there are many waves, slight penalty on tiny grids.
    let pers_factor = if cfg.persistent_cta_waves > 0 {
        if full_waves >= 3.0 { 0.97 } else { 1.04 }
    } else {
        1.0
    };
    let launch_overhead_us = if cfg.split_k > 1 { 8.0 } else { 4.0 };
    let predicted_us = (compute_us.max(mem_us) * pers_factor + launch_overhead_us)
        * family_calibration.clamp(0.4, 2.5);

    SurrogateEval {
        total_tiles,
        ctas_per_sm,
        wave_capacity,
        full_waves,
        wave_efficiency,
        l2_hit_rate,
        predicted_us,
    }
}

/// Observation recorded from compiling and timing one schedule on live silicon.
#[derive(Debug, Clone, PartialEq)]
pub struct SuperoptObservation {
    pub config: SuperoptConfig,
    pub generation: usize,
    pub registers_used: u32,
    pub spill_bytes: u32,
    pub ctas_per_sm: u32,
    pub wave_efficiency: f64,
    pub predicted_us: f64,
    pub measured_us: Option<f64>,
    pub achieved_tflops: Option<f64>,
    pub pruned_reason: Option<String>,
}

/// Deterministic XorShift64 PRNG for reproducible evolutionary mutation/crossover.
#[derive(Debug)]
struct DetRng(u64);

impl DetRng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn choose<'a, T>(&mut self, slice: &'a [T]) -> &'a T {
        let idx = (self.next_u64() as usize) % slice.len();
        &slice[idx]
    }
}

/// Multi-generation wave-quantized evolutionary schedule generator + online surrogate calibrator.
#[derive(Debug)]
pub struct EvolutionarySuperopt {
    m: u32,
    k: u32,
    n: u32,
    silicon: SiliconSpec,
    rng: DetRng,
    /// Per `(tile_m, tile_n)` empirical calibration ratio (`measured_us / raw_predicted_us`).
    family_cal: BTreeMap<(u32, u32), f64>,
    /// Exact observed registers per `(tile_m, tile_n, maxrregcount)` from real `cuLink*`.
    observed_regs: BTreeMap<(u32, u32, u32), u32>,
    seen: Vec<SuperoptConfig>,
    elites: Vec<(SuperoptConfig, f64, u32)>,
}

impl EvolutionarySuperopt {
    #[must_use]
    pub fn new(m: u32, k: u32, n: u32, silicon: SiliconSpec) -> Self {
        let seed = ((u64::from(m) << 32) ^ (u64::from(k) << 16) ^ u64::from(n)) | 0x9E37_79B9;
        Self {
            m,
            k,
            n,
            silicon,
            rng: DetRng(seed),
            family_cal: BTreeMap::new(),
            observed_regs: BTreeMap::new(),
            seen: Vec::new(),
            elites: Vec::new(),
        }
    }

    /// Generate Generation-0 diverse wave-quantized seed population covering all 4 TC tile
    /// geometries (`64x64`, `128x64`, `64x128`, `128x128`), Split-K multiples of `sm_count`,
    /// L2 group sizes, persistent waves, and register-occupancy cap tiers.
    pub fn seed_generation(
        &mut self,
        max_candidates: usize,
    ) -> Vec<(SuperoptConfig, SurrogateEval)> {
        let mut pool: Vec<SuperoptConfig> = Vec::new();
        let geoms = [
            (64_u32, 64_u32, 2_u32, 2_u32),
            (128, 64, 4, 2),
            (64, 128, 2, 4),
            (128, 128, 4, 2),
        ];
        let sm = self.silicon.sm_count.max(1);

        for (tm, tn, wm, wn) in geoms {
            let base_tiles = self.m.div_ceil(tm).saturating_mul(self.n.div_ceil(tn));
            // Always evaluate baseline sk=1 + wave-quantized Split-K choices when grid is small.
            let mut split_ks = vec![1_u32];
            if base_tiles < sm * 2 && self.k >= 256 {
                // Find split_k values in 2..=8 maximizing wave efficiency on `sm_count`!
                for sk in 2_u32..=8 {
                    if self.k / sk >= 64 {
                        split_ks.push(sk);
                    }
                }
            } else if base_tiles < sm * 4 && self.k >= 512 {
                split_ks.push(2);
            }

            for &sk in &split_ks {
                for &g_m in &[1_u32, 4, 8] {
                    for &pers in &[0_u32, 2] {
                        let cfg = SuperoptConfig {
                            tile_m: tm,
                            tile_n: tn,
                            tile_k: 32,
                            warp_m: wm,
                            warp_n: wn,
                            split_k: sk,
                            stages: 2,
                            swizzle_mode: SwizzleMode::Xor,
                            l2_group_m: g_m,
                            maxrregcount: 0,
                            persistent_cta_waves: pers,
                        };
                        if cfg.is_valid(&self.silicon) {
                            pool.push(cfg);
                        }
                    }
                }
            }

            // Also include register-cap seeds (targeting 2 CTAs/SM cliff at 128 regs / 96 regs).
            for &cap in &[128_u32, 96] {
                let cfg = SuperoptConfig {
                    tile_m: tm,
                    tile_n: tn,
                    tile_k: 32,
                    warp_m: wm,
                    warp_n: wn,
                    split_k: 1,
                    stages: 2,
                    swizzle_mode: SwizzleMode::Xor,
                    l2_group_m: 8,
                    maxrregcount: cap,
                    persistent_cta_waves: 0,
                };
                if cfg.is_valid(&self.silicon) {
                    pool.push(cfg);
                }
            }
        }

        // Include 3-stage `cp.async` seeds across geometries on Ampere/Ada/Hopper/Blackwell (`sm_80+`),
        // plus wide `l2_group_m = 16` L2-swizzled seeds on massive-L2 silicon like NVIDIA L4 (48 MiB L2).
        if self.silicon.compute_major >= 8 {
            let l2_groups: &[u32] = if self.silicon.is_l2_dominant() {
                &[8, 16]
            } else {
                &[8]
            };
            for &(tm, tn, wm, wn) in &geoms {
                for &g_m in l2_groups {
                    let cfg = SuperoptConfig {
                        tile_m: tm,
                        tile_n: tn,
                        tile_k: 32,
                        warp_m: wm,
                        warp_n: wn,
                        split_k: 1,
                        stages: 3,
                        swizzle_mode: SwizzleMode::Xor,
                        l2_group_m: g_m,
                        maxrregcount: 0,
                        persistent_cta_waves: 0,
                    };
                    if cfg.is_valid(&self.silicon) {
                        pool.push(cfg);
                    }
                }
            }
        }

        self.rank_and_select_unseen(pool, max_candidates, true)
    }

    /// Record a live empirical observation and update online surrogate calibration & elite pool.
    pub fn record_observation(&mut self, obs: &SuperoptObservation) {
        if obs.registers_used > 0 {
            self.observed_regs.insert(
                (
                    obs.config.tile_m,
                    obs.config.tile_n,
                    obs.config.maxrregcount,
                ),
                obs.registers_used,
            );
        }
        if let Some(meas_us) = obs.measured_us
            && obs.spill_bytes == 0
        {
            let raw = evaluate_surrogate(
                &obs.config,
                self.m,
                self.k,
                self.n,
                &self.silicon,
                (obs.registers_used > 0).then_some(obs.registers_used),
                1.0,
            );
            let ratio = (meas_us / raw.predicted_us.max(1.0)).clamp(0.4, 2.5);
            let key = (obs.config.tile_m, obs.config.tile_n);
            let updated = match self.family_cal.get(&key) {
                Some(&prev) => 0.5 * prev + 0.5 * ratio,
                None => ratio,
            };
            self.family_cal.insert(key, updated);

            self.elites
                .push((obs.config.clone(), meas_us, obs.registers_used));
            self.elites.sort_by(|a, b| a.1.total_cmp(&b.1));
            self.elites.truncate(6);
        }
    }

    /// Evolve the next generation via elite mutation (wave-aligned Split-K, register-occupancy cliff
    /// snapping, L2 group sweep, swizzle mode, persistent CTA waves) + crossover.
    pub fn evolve_generation(
        &mut self,
        max_candidates: usize,
    ) -> Vec<(SuperoptConfig, SurrogateEval)> {
        if self.elites.is_empty() {
            return Vec::new();
        }
        let mut children: Vec<SuperoptConfig> = Vec::new();
        let elites_snapshot = self.elites.clone();

        for (elite, _us, regs_used) in &elites_snapshot {
            // 1. Occupancy-cliff targeted mutation: if ptxas just exceeded 128 or 96 regs, cap it!
            for &cliff in &[128_u32, 96, 80, 160, 0] {
                if cliff != elite.maxrregcount
                    && (cliff == 0 || *regs_used == 0 || cliff <= *regs_used + 8)
                {
                    let mut c = elite.clone();
                    c.maxrregcount = cliff;
                    if c.is_valid(&self.silicon) {
                        children.push(c);
                    }
                }
            }
            // 2. L2 group size neighborhood sweep (adapts directly to physical L2_CACHE_SIZE).
            for &g in &[1_u32, 2, 4, 8, 16] {
                if g != elite.l2_group_m {
                    let mut c = elite.clone();
                    c.l2_group_m = g;
                    if c.is_valid(&self.silicon) {
                        children.push(c);
                    }
                }
            }
            // 3. Persistent CTA waves toggle (0 vs 1 vs 2 waves/SM).
            for &pw in &[0_u32, 1, 2] {
                if pw != elite.persistent_cta_waves {
                    let mut c = elite.clone();
                    c.persistent_cta_waves = pw;
                    if c.is_valid(&self.silicon) {
                        children.push(c);
                    }
                }
            }
            // 4. Swizzle mode toggle (XOR vs Pad).
            {
                let mut c = elite.clone();
                c.swizzle_mode = match elite.swizzle_mode {
                    SwizzleMode::Xor => SwizzleMode::Pad,
                    SwizzleMode::Pad => SwizzleMode::Xor,
                };
                if c.is_valid(&self.silicon) {
                    children.push(c);
                }
            }
            // 5. Wave-quantized Split-K neighbor search.
            for &sk in &[1_u32, 2, 3, 4, 5, 6, 8] {
                if sk != elite.split_k && self.k / sk >= 64 {
                    let mut c = elite.clone();
                    c.split_k = sk;
                    if c.is_valid(&self.silicon) {
                        children.push(c);
                    }
                }
            }
            // 5b. Pipeline stage toggle (2 vs 3 stages on `sm_80+` `cp.async` targets).
            if self.silicon.compute_major >= 8 {
                let mut c = elite.clone();
                c.stages = if elite.stages == 2 { 3 } else { 2 };
                if c.is_valid(&self.silicon) {
                    children.push(c);
                }
            }
        }

        // 6. Crossover between top two distinct elites.
        if elites_snapshot.len() >= 2 {
            let (a, _, _) = &elites_snapshot[0];
            let (b, _, _) = &elites_snapshot[1];
            for _ in 0..6 {
                let mut c = a.clone();
                if (self.rng.next_u64() & 1) == 0 {
                    c.l2_group_m = b.l2_group_m;
                }
                if (self.rng.next_u64() & 1) == 0 {
                    c.persistent_cta_waves = b.persistent_cta_waves;
                }
                if (self.rng.next_u64() & 1) == 0 {
                    c.maxrregcount = b.maxrregcount;
                }
                if (self.rng.next_u64() & 1) == 0 {
                    c.split_k = *self.rng.choose(&[a.split_k, b.split_k]);
                }
                if c.is_valid(&self.silicon) {
                    children.push(c);
                }
            }
        }

        self.rank_and_select_unseen(children, max_candidates, false)
    }

    fn rank_and_select_unseen(
        &mut self,
        pool: Vec<SuperoptConfig>,
        max_candidates: usize,
        ensure_geom_diversity: bool,
    ) -> Vec<(SuperoptConfig, SurrogateEval)> {
        let mut unique: Vec<SuperoptConfig> = Vec::new();
        for cfg in pool {
            if !self.seen.contains(&cfg) && !unique.contains(&cfg) {
                unique.push(cfg);
            }
        }
        let mut scored: Vec<(SuperoptConfig, SurrogateEval)> = unique
            .into_iter()
            .map(|cfg| {
                let cal = self
                    .family_cal
                    .get(&(cfg.tile_m, cfg.tile_n))
                    .copied()
                    .unwrap_or(1.0);
                let obs_regs = self
                    .observed_regs
                    .get(&(cfg.tile_m, cfg.tile_n, cfg.maxrregcount))
                    .copied();
                let ev =
                    evaluate_surrogate(&cfg, self.m, self.k, self.n, &self.silicon, obs_regs, cal);
                (cfg, ev)
            })
            .collect();
        scored.sort_by(|a, b| a.1.predicted_us.total_cmp(&b.1.predicted_us));

        let mut picked: Vec<(SuperoptConfig, SurrogateEval)> = Vec::new();
        if ensure_geom_diversity {
            // Guarantee top representative of EVERY tile geometry (`64x64`, `128x64`, `64x128`, `128x128`)
            // gets live silicon measurement in Generation 0 so online calibration covers all families!
            for geom in [(64, 64), (128, 64), (64, 128), (128, 128)] {
                if picked.len() >= max_candidates {
                    break;
                }
                if let Some(pos) = scored
                    .iter()
                    .position(|(c, _)| (c.tile_m, c.tile_n) == geom)
                {
                    picked.push(scored.remove(pos));
                }
            }
        }
        for item in scored {
            if picked.len() >= max_candidates {
                break;
            }
            picked.push(item);
        }
        for (cfg, _) in &picked {
            self.seen.push(cfg.clone());
        }
        picked
    }
}

/// Persistent cache entry for a superoptimized Tensor Core schedule (`.strata-cache/superopt_schedules.json`).
#[derive(Debug, Clone, PartialEq)]
pub struct SuperoptCacheEntry {
    pub device_uuid: String,
    pub device_name: String,
    pub sm_arch: String,
    pub kernel: String,
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub winner: SuperoptConfig,
    pub measured_us: f64,
    pub achieved_tflops: f64,
    pub registers_used: u32,
    pub ctas_per_sm: u32,
    pub wave_efficiency: f64,
}

#[derive(Debug, Clone, Default)]
pub struct SuperoptCache {
    pub entries: Vec<SuperoptCacheEntry>,
}

impl SuperoptCache {
    pub fn load(path: &Path) -> Result<Self, String> {
        if !path.is_file() {
            return Ok(Self::default());
        }
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed reading superopt cache `{}`: {e}", path.display()))?;
        parse_superopt_cache(&text)
    }

    #[must_use]
    pub fn find(
        &self,
        device_uuid: &str,
        kernel: &str,
        m: u32,
        k: u32,
        n: u32,
    ) -> Option<&SuperoptCacheEntry> {
        self.entries.iter().find(|e| {
            e.device_uuid == device_uuid && e.kernel == kernel && e.m == m && e.k == k && e.n == n
        })
    }

    pub fn upsert(&mut self, entry: SuperoptCacheEntry) {
        if let Some(slot) = self.entries.iter_mut().find(|e| {
            e.device_uuid == entry.device_uuid
                && e.kernel == entry.kernel
                && e.m == entry.m
                && e.k == entry.k
                && e.n == entry.n
        }) {
            *slot = entry;
        } else {
            self.entries.push(entry);
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating cache dir `{}`: {e}", parent.display()))?;
        }
        fs::write(path, render_superopt_cache(self))
            .map_err(|e| format!("failed writing superopt cache `{}`: {e}", path.display()))
    }
}

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn render_superopt_cache(cache: &SuperoptCache) -> String {
    let mut out = String::from("{\n  \"version\": 1,\n  \"entries\": [\n");
    for (i, e) in cache.entries.iter().enumerate() {
        let comma = if i + 1 < cache.entries.len() { "," } else { "" };
        let _ = writeln!(out, "    {{");
        let _ = writeln!(out, "      \"device_uuid\": \"{}\",", esc(&e.device_uuid));
        let _ = writeln!(out, "      \"device_name\": \"{}\",", esc(&e.device_name));
        let _ = writeln!(out, "      \"sm_arch\": \"{}\",", esc(&e.sm_arch));
        let _ = writeln!(out, "      \"kernel\": \"{}\",", esc(&e.kernel));
        let _ = writeln!(out, "      \"m\": {},", e.m);
        let _ = writeln!(out, "      \"k\": {},", e.k);
        let _ = writeln!(out, "      \"n\": {},", e.n);
        let _ = writeln!(out, "      \"tile_m\": {},", e.winner.tile_m);
        let _ = writeln!(out, "      \"tile_n\": {},", e.winner.tile_n);
        let _ = writeln!(out, "      \"tile_k\": {},", e.winner.tile_k);
        let _ = writeln!(out, "      \"warp_m\": {},", e.winner.warp_m);
        let _ = writeln!(out, "      \"warp_n\": {},", e.winner.warp_n);
        let _ = writeln!(out, "      \"split_k\": {},", e.winner.split_k);
        let _ = writeln!(out, "      \"stages\": {},", e.winner.stages);
        let _ = writeln!(
            out,
            "      \"swizzle_mode\": \"{}\",",
            e.winner.swizzle_mode.as_str()
        );
        let _ = writeln!(out, "      \"l2_group_m\": {},", e.winner.l2_group_m);
        let _ = writeln!(out, "      \"maxrregcount\": {},", e.winner.maxrregcount);
        let _ = writeln!(
            out,
            "      \"persistent_cta_waves\": {},",
            e.winner.persistent_cta_waves
        );
        let _ = writeln!(out, "      \"measured_us\": {:.4},", e.measured_us);
        let _ = writeln!(out, "      \"achieved_tflops\": {:.4},", e.achieved_tflops);
        let _ = writeln!(out, "      \"registers_used\": {},", e.registers_used);
        let _ = writeln!(out, "      \"ctas_per_sm\": {},", e.ctas_per_sm);
        let _ = writeln!(out, "      \"wave_efficiency\": {:.4}", e.wave_efficiency);
        let _ = writeln!(out, "    }}{comma}");
    }
    out.push_str("  ]\n}\n");
    out
}

fn json_str(blk: &str, key: &str) -> Result<String, String> {
    let needle = format!("\"{key}\":");
    let pos = blk
        .find(&needle)
        .ok_or_else(|| format!("missing `{key}` in superopt cache"))?;
    let rest = blk[pos + needle.len()..].trim_start();
    let rest = rest
        .strip_prefix('"')
        .ok_or_else(|| format!("expected string for `{key}`"))?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Ok(out),
            '\\' => {
                if let Some(e) = chars.next() {
                    out.push(e);
                }
            }
            other => out.push(other),
        }
    }
    Err(format!("unterminated string `{key}`"))
}

fn json_raw<'a>(blk: &'a str, key: &str) -> Result<&'a str, String> {
    let needle = format!("\"{key}\":");
    let pos = blk
        .find(&needle)
        .ok_or_else(|| format!("missing `{key}` in superopt cache"))?;
    let rest = blk[pos + needle.len()..].trim_start();
    let end = rest.find([',', '\n', '}']).unwrap_or(rest.len());
    Ok(rest[..end].trim())
}

fn parse_superopt_cache(text: &str) -> Result<SuperoptCache, String> {
    let Some(a) = text.find('[') else {
        return Ok(SuperoptCache::default());
    };
    let Some(b) = text.rfind(']') else {
        return Err("malformed superopt cache JSON".to_owned());
    };
    let body = &text[a + 1..b];
    let mut entries = Vec::new();
    let mut depth = 0_i32;
    let mut start: Option<usize> = None;
    for (idx, ch) in body.char_indices() {
        if ch == '{' {
            if depth == 0 {
                start = Some(idx);
            }
            depth += 1;
        } else if ch == '}' {
            depth -= 1;
            if depth == 0
                && let Some(st) = start.take()
            {
                let blk = &body[st..=idx];
                let pu32 = |k: &str| -> Result<u32, String> {
                    json_raw(blk, k)?
                        .parse::<u32>()
                        .map_err(|e| format!("bad u32 `{k}`: {e}"))
                };
                let pf64 = |k: &str| -> Result<f64, String> {
                    json_raw(blk, k)?
                        .parse::<f64>()
                        .map_err(|e| format!("bad f64 `{k}`: {e}"))
                };
                let sw = SwizzleMode::parse(&json_str(blk, "swizzle_mode")?)
                    .ok_or_else(|| "bad swizzle_mode".to_owned())?;
                entries.push(SuperoptCacheEntry {
                    device_uuid: json_str(blk, "device_uuid")?,
                    device_name: json_str(blk, "device_name")?,
                    sm_arch: json_str(blk, "sm_arch")?,
                    kernel: json_str(blk, "kernel")?,
                    m: pu32("m")?,
                    k: pu32("k")?,
                    n: pu32("n")?,
                    winner: SuperoptConfig {
                        tile_m: pu32("tile_m")?,
                        tile_n: pu32("tile_n")?,
                        tile_k: pu32("tile_k")?,
                        warp_m: pu32("warp_m")?,
                        warp_n: pu32("warp_n")?,
                        split_k: pu32("split_k")?,
                        stages: pu32("stages")?,
                        swizzle_mode: sw,
                        l2_group_m: pu32("l2_group_m")?,
                        maxrregcount: pu32("maxrregcount")?,
                        persistent_cta_waves: pu32("persistent_cta_waves")?,
                    },
                    measured_us: pf64("measured_us")?,
                    achieved_tflops: pf64("achieved_tflops")?,
                    registers_used: pu32("registers_used")?,
                    ctas_per_sm: pu32("ctas_per_sm")?,
                    wave_efficiency: pf64("wave_efficiency")?,
                });
            }
        }
    }
    Ok(SuperoptCache { entries })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rtx_2070_super_spec() -> SiliconSpec {
        SiliconSpec {
            device_name: "RTX 2070 SUPER".to_owned(),
            device_uuid: "GPU-test".to_owned(),
            compute_major: 7,
            compute_minor: 5,
            sm_count: 40,
            max_threads_per_sm: 1024,
            max_blocks_per_sm: 16,
            max_regs_per_sm: 65_536,
            max_regs_per_block: 65_536,
            max_sram_per_block: 48 * 1024,
            max_sram_per_block_optin: 64 * 1024,
            max_sram_per_sm: 64 * 1024,
            l2_cache_bytes: 4 * 1024 * 1024,
            measured_hbm_bw_gb_s: 380.0,
            measured_l2_bw_gb_s: 1200.0,
            measured_fp32_tflops: 8.5,
            measured_tc_tflops: 34.0,
            measured_fp8_tflops: 0.0,
            supports_fp8_mma: false,
            max_persisting_l2_bytes: 0,
            total_vram_bytes: 8 * 1024 * 1024 * 1024,
            free_vram_bytes: 7 * 1024 * 1024 * 1024,
        }
    }

    #[test]
    fn superopt_v2_cross_arch_l4_selects_3stage_l2_persist_and_fp8() {
        let l4 = SiliconSpec::nvidia_l4_24gb();
        assert!(l4.is_l2_dominant());
        assert!(l4.supports_l2_persistence());
        assert!(l4.supports_fp8_mma);
        let rec = recommend_arch_strategy(&l4, 4096, 4096, 4096);
        assert_eq!(rec.sm_arch, "sm_89");
        assert!(rec.use_l2_persistence);
        assert_eq!(rec.recommended_l2_budget_bytes, 36 * 1024 * 1024);
        assert!(rec.use_fp8_blockscaled_mma);
        assert!(rec.predicted_fp8_speedup >= 1.7);
        assert_eq!(rec.best_config.stages, 3);

        // Compare against Turing sm_75: 2-stage sync, no L2 persistence, no native FP8 MMA.
        let turing = rtx_2070_super_spec();
        let rec_t = recommend_arch_strategy(&turing, 4096, 4096, 4096);
        assert_eq!(rec_t.sm_arch, "sm_75");
        assert!(!rec_t.use_l2_persistence);
        assert!(!rec_t.use_fp8_blockscaled_mma);
        assert_eq!(rec_t.best_config.stages, 2);

        // Verify A100, H100, B200 all produce valid schedules.
        for spec in [
            SiliconSpec::nvidia_a100_80gb(),
            SiliconSpec::nvidia_h100_sxm(),
            SiliconSpec::nvidia_b200(),
        ] {
            let r = recommend_arch_strategy(&spec, 2048, 2048, 2048);
            assert!(r.best_config.is_valid(&spec));
            assert_eq!(r.best_config.stages, 3);
        }
    }

    #[test]
    fn wave_quantization_penalizes_tail_wave_and_promotes_split_k_on_skinny() {
        let spec = rtx_2070_super_spec();
        let sk1 = SuperoptConfig {
            tile_m: 64,
            tile_n: 64,
            tile_k: 32,
            warp_m: 2,
            warp_n: 2,
            split_k: 1,
            stages: 2,
            swizzle_mode: SwizzleMode::Xor,
            l2_group_m: 8,
            maxrregcount: 0,
            persistent_cta_waves: 0,
        };
        let mut sk5 = sk1.clone();
        sk5.split_k = 5;
        let e1 = evaluate_surrogate(&sk1, 64, 4096, 1024, &spec, Some(80), 1.0);
        let e5 = evaluate_surrogate(&sk5, 64, 4096, 1024, &spec, Some(80), 1.0);
        assert!(
            e5.wave_efficiency > e1.wave_efficiency * 4.0,
            "Split-K=5 must dramatically lift SM wave efficiency on 16-tile skinny GEMM: {} vs {}",
            e5.wave_efficiency,
            e1.wave_efficiency
        );
        assert!(e5.predicted_us < e1.predicted_us);
    }

    #[test]
    fn evolutionary_seeding_and_cache_roundtrip() {
        let spec = rtx_2070_super_spec();
        let mut evo = EvolutionarySuperopt::new(2560, 768, 3072, spec);
        let gen0 = evo.seed_generation(8);
        assert_eq!(gen0.len(), 8);
        // Generation 0 must cover all 4 TC tile geometries.
        for g in [(64, 64), (128, 64), (64, 128), (128, 128)] {
            assert!(gen0.iter().any(|(c, _)| (c.tile_m, c.tile_n) == g));
        }

        let entry = SuperoptCacheEntry {
            device_uuid: "GPU-abc".to_owned(),
            device_name: "RTX 2070 SUPER".to_owned(),
            sm_arch: "sm_75".to_owned(),
            kernel: "tc_gemm".to_owned(),
            m: 2560,
            k: 768,
            n: 3072,
            winner: gen0[0].0.clone(),
            measured_us: 412.5,
            achieved_tflops: 29.2,
            registers_used: 120,
            ctas_per_sm: 2,
            wave_efficiency: 1.0,
        };
        let mut cache = SuperoptCache::default();
        cache.upsert(entry.clone());
        let parsed = parse_superopt_cache(&render_superopt_cache(&cache)).expect("parse");
        assert_eq!(
            parsed.find("GPU-abc", "tc_gemm", 2560, 768, 3072),
            Some(&entry)
        );
    }
}
