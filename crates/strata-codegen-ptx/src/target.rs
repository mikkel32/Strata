use std::fmt;

use strata_roofline::GpuTarget;

/// Target NVIDIA SM architecture for direct PTX 8.0+ code generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PtxTarget {
    /// Turing (`sm_75`, e.g., RTX 2070 SUPER / T4): synchronous SRAM staging (no `cp.async`).
    Sm75,
    /// Ampere (`sm_80`, NVIDIA A100): PTX 8.0 with `cp.async.ca.shared.global` multi-stage pipelines.
    Sm80,
    /// Ada Lovelace (`sm_89`, NVIDIA L40S / RTX 4090): PTX 8.4 with native FP8 `mma.sync.aligned.m16n8k32` (`e4m3`/`e5m2`).
    Sm89,
    /// Hopper (`sm_90`, NVIDIA H100 base): PTX 8.4 with `cp.async` pipelines, FP8 MMA, and 228 KiB SRAM/SM.
    Sm90,
    /// Hopper Accelerated (`sm_90a`, NVIDIA H100/H200): PTX 8.5 with `wgmma.mma_async` + TMA `cp.async.bulk.tensor.2d` + `mbarrier`.
    Sm90a,
    /// Blackwell Accelerated (`sm_100a`, NVIDIA B200): PTX 8.7 with 5th-gen `tcgen05` + 256 KiB `TMEM`/SM + `mxf4`/`nvf4` block-scaled FP4.
    Sm100a,
    /// Consumer Blackwell (`sm_120`, NVIDIA RTX 5090 / RTX PRO 6000 / GB202): PTX 8.7 general compute + FP8 MMA + PDL.
    Sm120,
    /// Consumer Blackwell Accelerated (`sm_120a`, RTX 5090 / GB202): PTX 8.7 native warp-level `mma.sync.m16n8k64.kind::mxf4nvf4.block_scale` FP4 Tensor Cores.
    Sm120a,
}

impl PtxTarget {
    #[must_use]
    pub fn parse_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "sm_75" | "turing" | "t4" => Some(Self::Sm75),
            "sm_80" | "a100" | "ampere" => Some(Self::Sm80),
            "sm_89" | "ada" | "l4" | "l40s" | "rtx4090" => Some(Self::Sm89),
            "sm_90" | "h100" | "hopper" => Some(Self::Sm90),
            "sm_90a" | "h100a" | "h200" => Some(Self::Sm90a),
            "sm_100a" | "sm_100" | "b200" | "blackwell" => Some(Self::Sm100a),
            "sm_120" | "rtx5090" | "gb202" | "blackwell-consumer" => Some(Self::Sm120),
            "sm_120a" | "rtx5090a" | "gb202a" => Some(Self::Sm120a),
            _ => None,
        }
    }

    #[must_use]
    pub const fn sm_str(self) -> &'static str {
        match self {
            Self::Sm75 => "sm_75",
            Self::Sm80 => "sm_80",
            Self::Sm89 => "sm_89",
            Self::Sm90 => "sm_90",
            Self::Sm90a => "sm_90a",
            Self::Sm100a => "sm_100a",
            Self::Sm120 => "sm_120",
            Self::Sm120a => "sm_120a",
        }
    }

    #[must_use]
    pub const fn ptx_version(self) -> &'static str {
        match self {
            Self::Sm75 | Self::Sm80 => "8.0",
            Self::Sm89 | Self::Sm90 => "8.4",
            Self::Sm90a => "8.5",
            Self::Sm100a | Self::Sm120 | Self::Sm120a => "8.7",
        }
    }

    #[must_use]
    pub const fn supports_cp_async(self) -> bool {
        match self {
            Self::Sm75 => false,
            Self::Sm80
            | Self::Sm89
            | Self::Sm90
            | Self::Sm90a
            | Self::Sm100a
            | Self::Sm120
            | Self::Sm120a => true,
        }
    }

    #[must_use]
    pub const fn supports_fp8_mma(self) -> bool {
        match self {
            Self::Sm75 | Self::Sm80 => false,
            Self::Sm89 | Self::Sm90 | Self::Sm90a | Self::Sm100a | Self::Sm120 | Self::Sm120a => {
                true
            }
        }
    }

    #[must_use]
    pub const fn supports_wgmma_tma(self) -> bool {
        match self {
            Self::Sm75 | Self::Sm80 | Self::Sm89 | Self::Sm90 | Self::Sm120 | Self::Sm120a => false,
            Self::Sm90a | Self::Sm100a => true,
        }
    }

    #[must_use]
    pub const fn supports_tcgen05_tmem(self) -> bool {
        match self {
            Self::Sm75
            | Self::Sm80
            | Self::Sm89
            | Self::Sm90
            | Self::Sm90a
            | Self::Sm120
            | Self::Sm120a => false,
            Self::Sm100a => true,
        }
    }

    /// True on Consumer Blackwell Accelerated (`sm_120a`) and Datacenter Blackwell (`sm_100a`)
    /// supporting warp-level block-scaled FP4 Tensor Core `mma.sync.m16n8k64.kind::mxf4nvf4.block_scale`.
    #[must_use]
    pub const fn supports_sm120_fp4_mma(self) -> bool {
        match self {
            Self::Sm75 | Self::Sm80 | Self::Sm89 | Self::Sm90 | Self::Sm90a | Self::Sm120 => false,
            Self::Sm100a | Self::Sm120a => true,
        }
    }

    /// True on Hopper (`sm_90`, `sm_90a`) and Blackwell (`sm_100a`, `sm_120`, `sm_120a`)
    /// supporting Programmatic Dependent Launch (`griddepcontrol.launch_dependents` / `griddepcontrol.wait`).
    #[must_use]
    pub const fn supports_pdl(self) -> bool {
        match self {
            Self::Sm75 | Self::Sm80 | Self::Sm89 => false,
            Self::Sm90 | Self::Sm90a | Self::Sm100a | Self::Sm120 | Self::Sm120a => true,
        }
    }

    #[must_use]
    pub const fn max_sram_per_sm_bytes(self) -> u64 {
        match self {
            Self::Sm75 => 64 * 1024,
            Self::Sm89 => 100 * 1024,
            Self::Sm120 | Self::Sm120a => 128 * 1024,
            Self::Sm80 => 164 * 1024,
            Self::Sm90 | Self::Sm90a | Self::Sm100a => 228 * 1024,
        }
    }

    #[must_use]
    pub const fn max_tmem_per_sm_bytes(self) -> u64 {
        match self {
            Self::Sm75
            | Self::Sm80
            | Self::Sm89
            | Self::Sm90
            | Self::Sm90a
            | Self::Sm120
            | Self::Sm120a => 0,
            Self::Sm100a => 256 * 1024,
        }
    }

    #[must_use]
    pub const fn roofline_target(self) -> GpuTarget {
        match self {
            Self::Sm75 | Self::Sm80 | Self::Sm89 => GpuTarget::A100,
            Self::Sm90 | Self::Sm90a => GpuTarget::H100,
            Self::Sm100a | Self::Sm120 | Self::Sm120a => GpuTarget::B200,
        }
    }
}

impl fmt::Display for PtxTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.sm_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PtxError {
    InputIrInvalid(String),
    EmitError(String),
    VerificationFailed(Vec<PtxVerifyError>),
}

impl fmt::Display for PtxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputIrInvalid(msg) => write!(f, "PTX emission requires valid IR: {msg}"),
            Self::EmitError(msg) => write!(f, "PTX emission error: {msg}"),
            Self::VerificationFailed(errs) => {
                writeln!(f, "PTX verification failed with {} error(s):", errs.len())?;
                for e in errs {
                    writeln!(f, "  - {e}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for PtxError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtxVerifyError {
    pub line: usize,
    pub message: String,
}

impl fmt::Display for PtxVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}
