use std::fmt;

use strata_roofline::GpuTarget;

/// Target NVIDIA SM architecture for direct PTX 8.0+ code generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PtxTarget {
    /// Turing (`sm_75`, e.g., RTX 2070 SUPER / T4): synchronous SRAM staging (no `cp.async`).
    Sm75,
    /// Ampere (`sm_80`, NVIDIA A100): PTX 8.0 with `cp.async.ca.shared.global` multi-stage pipelines.
    Sm80,
    /// Hopper (`sm_90`, NVIDIA H100): PTX 8.3 with `cp.async.ca.shared.global` pipelines and extended SM SRAM.
    Sm90,
}

impl PtxTarget {
    #[must_use]
    pub fn parse_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "sm_75" | "turing" | "t4" => Some(Self::Sm75),
            "sm_80" | "a100" | "ampere" => Some(Self::Sm80),
            "sm_90" | "h100" | "hopper" => Some(Self::Sm90),
            _ => None,
        }
    }

    #[must_use]
    pub const fn sm_str(self) -> &'static str {
        match self {
            Self::Sm75 => "sm_75",
            Self::Sm80 => "sm_80",
            Self::Sm90 => "sm_90",
        }
    }

    #[must_use]
    pub const fn ptx_version(self) -> &'static str {
        match self {
            Self::Sm75 | Self::Sm80 => "8.0",
            Self::Sm90 => "8.3",
        }
    }

    #[must_use]
    pub const fn supports_cp_async(self) -> bool {
        match self {
            Self::Sm75 => false,
            Self::Sm80 | Self::Sm90 => true,
        }
    }

    #[must_use]
    pub const fn max_sram_per_sm_bytes(self) -> u64 {
        match self {
            Self::Sm75 => 64 * 1024,
            Self::Sm80 => 164 * 1024,
            Self::Sm90 => 228 * 1024,
        }
    }

    #[must_use]
    pub const fn roofline_target(self) -> GpuTarget {
        match self {
            Self::Sm75 | Self::Sm80 => GpuTarget::A100,
            Self::Sm90 => GpuTarget::H100,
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
