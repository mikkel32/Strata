use std::fmt;

use strata_ir::{IrBuildError, VerifyError};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AutodiffError {
    InputVerificationFailed(Vec<VerifyError>),
    FunctionNotFound(String),
    UnsupportedReturnType(String),
    NonConcreteLoopBound(String),
    InvalidWrtParam { index: usize, param_count: usize },
    NonDifferentiableParam { name: String },
    IrBuild(IrBuildError),
    Internal(String),
}

impl From<IrBuildError> for AutodiffError {
    fn from(err: IrBuildError) -> Self {
        Self::IrBuild(err)
    }
}

impl fmt::Display for AutodiffError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputVerificationFailed(errs) => {
                writeln!(
                    f,
                    "input TensorIR failed verification ({} error(s)):",
                    errs.len()
                )?;
                for e in errs {
                    writeln!(f, "  - {e}")?;
                }
                Ok(())
            }
            Self::FunctionNotFound(name) => write!(f, "target function `@{name}` not found"),
            Self::UnsupportedReturnType(msg) => {
                write!(f, "cannot differentiate return type: {msg}")
            }
            Self::NonConcreteLoopBound(msg) => {
                write!(
                    f,
                    "cannot differentiate bounded loop with non-concrete trip count: {msg}"
                )
            }
            Self::InvalidWrtParam { index, param_count } => write!(
                f,
                "wrt parameter index {index} out of bounds (function has {param_count} parameters)"
            ),
            Self::NonDifferentiableParam { name } => {
                write!(f, "parameter `{name}` has non-differentiable dtype `i32`")
            }
            Self::IrBuild(err) => write!(f, "{err}"),
            Self::Internal(msg) => write!(f, "autodiff internal error: {msg}"),
        }
    }
}

impl std::error::Error for AutodiffError {}
