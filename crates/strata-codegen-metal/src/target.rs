//! Milestone 61 — Apple Silicon Metal 4 / MSL Target Definitions & Capabilities
//! (`#![forbid(unsafe_code)]`).

use std::fmt;

/// Supported Apple Silicon Metal compilation targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetalTarget {
    /// Apple M4 (Metal 3.2, `simdgroup_half8x8`, 32 KiB threadgroup SRAM).
    AppleM4,
    /// Apple M5 (Metal 3.2/4.0, GPU Neural Accelerators, 32 KiB threadgroup SRAM).
    AppleM5,
    /// Apple M6 (Metal 4.0, `metal::tensor` + `mpp::tensor_ops::matmul2d`, 12c Neural Accel,
    /// 32 GiB Unified Memory @ 170 GB/s, 32 KiB threadgroup SRAM).
    AppleM6Metal4,
}

impl MetalTarget {
    #[must_use]
    pub fn parse_cli(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "m4" | "m4-metal" | "apple-m4" => Some(Self::AppleM4),
            "m5" | "m5-metal" | "apple-m5" => Some(Self::AppleM5),
            "m6" | "m6-metal4" | "m6-32gb" | "metal4" | "apple-m6" => Some(Self::AppleM6Metal4),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AppleM4 => "m4-metal",
            Self::AppleM5 => "m5-metal",
            Self::AppleM6Metal4 => "m6-metal4",
        }
    }

    /// Maximum threadgroup (SRAM) allocation per threadgroup in bytes (`32 KiB` hardware limit).
    #[must_use]
    pub const fn max_threadgroup_bytes(self) -> usize {
        match self {
            Self::AppleM4 | Self::AppleM5 | Self::AppleM6Metal4 => 32 * 1024,
        }
    }

    /// Hardware SIMD-group execution width on Apple Silicon GPUs (always 32 lanes).
    #[must_use]
    pub const fn simd_width(self) -> u32 {
        match self {
            Self::AppleM4 | Self::AppleM5 | Self::AppleM6Metal4 => 32,
        }
    }

    /// Whether Metal 4 `metal::tensor` + `mpp::tensor_ops::matmul2d` Neural Accelerators are native.
    #[must_use]
    pub const fn supports_metal4_tensor_ops(self) -> bool {
        match self {
            Self::AppleM4 => false,
            Self::AppleM5 | Self::AppleM6Metal4 => true,
        }
    }

    /// Recommended `-std=` compiler flag for `xcrun -sdk macosx metal`.
    #[must_use]
    pub const fn msl_std_flag(self) -> &'static str {
        match self {
            Self::AppleM4 => "metal3.2",
            Self::AppleM5 | Self::AppleM6Metal4 => "metal4.0",
        }
    }
}

/// Static MSL verification error citing line number and concrete violation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalVerifyError {
    pub line: usize,
    pub message: String,
}

impl fmt::Display for MetalVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MSL line {}: {}", self.line, self.message)
    }
}

/// Error returned by the Metal 4 / MSL code generator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetalError {
    InputIrInvalid(String),
    VerificationFailed(Vec<MetalVerifyError>),
    UnsupportedOp(String),
}

impl fmt::Display for MetalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputIrInvalid(msg) => write!(f, "invalid input IR for Metal codegen: {msg}"),
            Self::VerificationFailed(errs) => {
                writeln!(
                    f,
                    "MSL static verification failed ({} error(s)):",
                    errs.len()
                )?;
                for e in errs {
                    writeln!(f, "  - {e}")?;
                }
                Ok(())
            }
            Self::UnsupportedOp(msg) => write!(f, "unsupported Metal op: {msg}"),
        }
    }
}

impl std::error::Error for MetalError {}
