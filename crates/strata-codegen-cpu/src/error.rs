use std::fmt;

use strata_ir::VerifyError;
use strata_types::{DType, MemoryTier, PackT158Error};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CpuExecError {
    VerificationFailed(Vec<VerifyError>),
    FunctionNotFound(String),
    ArityMismatch {
        function: String,
        expected: usize,
        found: usize,
    },
    UnresolvedDimParam {
        function: String,
        param_name: String,
    },
    NonConcreteShape(String),
    TierMismatch {
        expected: MemoryTier,
        found: MemoryTier,
    },
    DTypeMismatch {
        expected: DType,
        found: DType,
    },
    ShapeMismatch {
        expected: Vec<usize>,
        found: Vec<usize>,
    },
    PackError(PackT158Error),
    RecursionLimitExceeded(usize),
    Internal(String),
}

impl From<PackT158Error> for CpuExecError {
    fn from(err: PackT158Error) -> Self {
        Self::PackError(err)
    }
}

impl fmt::Display for CpuExecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VerificationFailed(errs) => {
                writeln!(
                    f,
                    "refusing to execute unverified TensorIR ({} error(s)):",
                    errs.len()
                )?;
                for e in errs {
                    writeln!(f, "  - {e}")?;
                }
                Ok(())
            }
            Self::FunctionNotFound(name) => {
                write!(f, "entry function `@{name}` not found in module")
            }
            Self::ArityMismatch {
                function,
                expected,
                found,
            } => write!(
                f,
                "function `@{function}` expects {expected} argument(s), got {found}"
            ),
            Self::UnresolvedDimParam {
                function,
                param_name,
            } => write!(
                f,
                "cannot execute `@{function}`: symbolic dimension `{param_name}` is not concrete"
            ),
            Self::NonConcreteShape(msg) => write!(f, "non-concrete tensor shape at runtime: {msg}"),
            Self::TierMismatch { expected, found } => {
                write!(
                    f,
                    "runtime memory tier mismatch: expected `{expected}`, found `{found}`"
                )
            }
            Self::DTypeMismatch { expected, found } => {
                write!(
                    f,
                    "runtime dtype mismatch: expected `{expected}`, found `{found}`"
                )
            }
            Self::ShapeMismatch { expected, found } => {
                write!(
                    f,
                    "runtime shape mismatch: expected `{expected:?}`, found `{found:?}`"
                )
            }
            Self::PackError(err) => write!(f, "{err}"),
            Self::RecursionLimitExceeded(limit) => {
                write!(f, "call stack exceeded maximum depth of {limit}")
            }
            Self::Internal(msg) => write!(f, "CPU interpreter internal error: {msg}"),
        }
    }
}

impl std::error::Error for CpuExecError {}
