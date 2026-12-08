use std::fmt;

use strata_types::DType;

/// Target GPU / accelerator architecture profile for static roofline modeling and tile auto-search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuTarget {
    A100,
    H100,
    B200,
    /// Apple M6 (32 GB Unified Memory @ 170 GB/s, 12-core GPU with Metal 4 Neural Accelerators
    /// supporting native 2-bit/4-bit/FP8 TensorOps).
    AppleM6Metal4,
}

/// Canonical architecture target alias used across roofline & multi-backend tooling.
pub type TargetArch = GpuTarget;

impl GpuTarget {
    #[must_use]
    pub fn parse_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "a100" | "sm_80" => Some(Self::A100),
            "h100" | "sm_90" | "sm_90a" => Some(Self::H100),
            "b200" | "sm_100" | "sm_100a" | "blackwell" => Some(Self::B200),
            "m6-32gb" | "m6" | "apple-m6" | "apple-m6-metal4" | "metal4" => {
                Some(Self::AppleM6Metal4)
            }
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::A100 => "A100-80GB-SXM",
            Self::H100 => "H100-SXM5",
            Self::B200 => "B200-SXM6",
            Self::AppleM6Metal4 => "Apple-M6-32GB-Metal4",
        }
    }

    #[must_use]
    pub const fn sm_arch(self) -> &'static str {
        match self {
            Self::A100 => "sm_80",
            Self::H100 => "sm_90a",
            Self::B200 => "sm_100a",
            Self::AppleM6Metal4 => "metal4",
        }
    }

    #[must_use]
    pub const fn profile(self) -> HardwareProfile {
        match self {
            // NVIDIA A100 80GB SXM4 datasheet specifications
            Self::A100 => HardwareProfile {
                target: Self::A100,
                sm_count: 108,
                fp32_tflops: 19.5,
                bf16_tc_tflops: 312.0,
                fp8_int8_tc_tops: 624.0,
                fp4_tc_tflops: 624.0,
                hbm_bw_gb_s: 2039.0,
                l2_cache_bytes: 40 * 1024 * 1024,
                l2_bw_gb_s: 4500.0,
                nvlink_bw_gb_s: 600.0,
                sram_per_sm_bytes: 164 * 1024,
                tmem_per_sm_bytes: 0,
                regs_per_sm: 65_536,
                max_regs_per_thread: 255,
            },
            // NVIDIA H100 80GB SXM5 datasheet specifications
            Self::H100 => HardwareProfile {
                target: Self::H100,
                sm_count: 132,
                fp32_tflops: 67.0,
                bf16_tc_tflops: 989.0,
                fp8_int8_tc_tops: 1979.0,
                fp4_tc_tflops: 1979.0,
                hbm_bw_gb_s: 3350.0,
                l2_cache_bytes: 50 * 1024 * 1024,
                l2_bw_gb_s: 6000.0,
                nvlink_bw_gb_s: 900.0,
                sram_per_sm_bytes: 228 * 1024,
                tmem_per_sm_bytes: 0,
                regs_per_sm: 65_536,
                max_regs_per_thread: 255,
            },
            // NVIDIA B200 SXM6 datasheet specifications (dense 9 PFLOP/s MXFP4/NVFP4, 256 KiB TMEM/SM)
            Self::B200 => HardwareProfile {
                target: Self::B200,
                sm_count: 160,
                fp32_tflops: 80.0,
                bf16_tc_tflops: 2250.0,
                fp8_int8_tc_tops: 4500.0,
                fp4_tc_tflops: 9000.0,
                hbm_bw_gb_s: 8000.0,
                l2_cache_bytes: 96 * 1024 * 1024,
                l2_bw_gb_s: 12000.0,
                nvlink_bw_gb_s: 1800.0,
                sram_per_sm_bytes: 228 * 1024,
                tmem_per_sm_bytes: 256 * 1024,
                regs_per_sm: 65_536,
                max_regs_per_thread: 255,
            },
            // Apple M6 32 GB Unified Memory (12-core GPU with Metal 4 Neural Accelerators,
            // 170 GB/s unified LPDDR5X bandwidth, native 2-bit/4-bit/FP8 TensorOps)
            Self::AppleM6Metal4 => HardwareProfile {
                target: Self::AppleM6Metal4,
                sm_count: 12,
                fp32_tflops: 8.4,
                bf16_tc_tflops: 33.6,
                fp8_int8_tc_tops: 67.2,
                fp4_tc_tflops: 134.4,
                hbm_bw_gb_s: 170.0,
                l2_cache_bytes: 24 * 1024 * 1024,
                l2_bw_gb_s: 680.0,
                nvlink_bw_gb_s: 0.0,
                sram_per_sm_bytes: 32 * 1024,
                tmem_per_sm_bytes: 0,
                regs_per_sm: 65_536,
                max_regs_per_thread: 255,
            },
        }
    }
}

impl fmt::Display for GpuTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HardwareProfile {
    pub target: GpuTarget,
    pub sm_count: u32,
    pub fp32_tflops: f64,
    pub bf16_tc_tflops: f64,
    pub fp8_int8_tc_tops: f64,
    pub fp4_tc_tflops: f64,
    pub hbm_bw_gb_s: f64,
    pub l2_cache_bytes: u64,
    pub l2_bw_gb_s: f64,
    pub nvlink_bw_gb_s: f64,
    pub sram_per_sm_bytes: u64,
    pub tmem_per_sm_bytes: u64,
    pub regs_per_sm: u32,
    pub max_regs_per_thread: u32,
}

impl HardwareProfile {
    /// Construct a `HardwareProfile` directly from live empirically probed silicon ceilings
    /// (`strata-hw-probe`), replacing static datasheet guesses with real physical measurements.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub const fn from_measured(
        base_target: GpuTarget,
        sm_count: u32,
        fp32_tflops: f64,
        tc_tflops: f64,
        hbm_bw_gb_s: f64,
        l2_cache_bytes: u64,
        l2_bw_gb_s: f64,
        sram_per_sm_bytes: u64,
        regs_per_sm: u32,
    ) -> Self {
        let base = base_target.profile();
        Self {
            target: base_target,
            sm_count,
            fp32_tflops,
            bf16_tc_tflops: tc_tflops,
            fp8_int8_tc_tops: tc_tflops * 2.0,
            fp4_tc_tflops: tc_tflops * 2.0,
            hbm_bw_gb_s,
            l2_cache_bytes,
            l2_bw_gb_s,
            nvlink_bw_gb_s: base.nvlink_bw_gb_s,
            sram_per_sm_bytes,
            tmem_per_sm_bytes: base.tmem_per_sm_bytes,
            regs_per_sm,
            max_regs_per_thread: 255,
        }
    }
    /// Peak throughput in TFLOP/s for the primary compute dtype.
    #[must_use]
    pub const fn peak_tflops_for_dtype(self, dtype: DType) -> f64 {
        match dtype {
            DType::F32 | DType::I32 => self.fp32_tflops,
            DType::Bf16
            | DType::T1_58
            | DType::U2
            | DType::BitPlane { .. }
            | DType::ProceduralWeight { .. } => self.bf16_tc_tflops,
            DType::Fp8E4m3 | DType::Fp8E5m2 => self.fp8_int8_tc_tops,
            DType::Fp4 => self.fp4_tc_tflops,
        }
    }

    /// Analytical ridge point in FLOP/byte (`peak_FLOP/s / HBM_bytes/s`).
    #[must_use]
    pub fn ridge_point(self, dtype: DType) -> f64 {
        (self.peak_tflops_for_dtype(dtype) * 1_000.0) / self.hbm_bw_gb_s
    }
}
