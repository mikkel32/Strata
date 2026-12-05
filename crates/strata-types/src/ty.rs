use std::collections::BTreeMap;
use std::fmt;

use strata_syntax::Span;

use crate::dtype::{DType, PackedT158};
use crate::shape::{DimExpr, DimParam, DimVarId, Shape};
use crate::tier::MemoryTier;

/// Full static type of a Strata tensor value: element type, symbolic shape, and memory tier.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorType {
    pub dtype: DType,
    pub shape: Shape,
    pub tier: MemoryTier,
}

impl TensorType {
    #[must_use]
    pub fn new(dtype: DType, shape: Shape, tier: MemoryTier) -> Self {
        Self { dtype, shape, tier }
    }

    #[must_use]
    pub fn with_tier(&self, tier: MemoryTier) -> Self {
        Self {
            dtype: self.dtype,
            shape: self.shape.clone(),
            tier,
        }
    }

    #[must_use]
    pub fn with_dtype(&self, dtype: DType) -> Self {
        Self {
            dtype,
            shape: self.shape.clone(),
            tier: self.tier,
        }
    }

    #[must_use]
    pub fn substitute(&self, env: &BTreeMap<DimVarId, DimExpr>) -> Option<Self> {
        Some(Self {
            dtype: self.dtype,
            shape: self.shape.substitute(env)?,
            tier: self.tier,
        })
    }

    #[must_use]
    pub fn format_with(&self, params: &[DimParam]) -> String {
        format!(
            "Tensor<{}, {}, {}>",
            self.dtype,
            self.shape.format_with(params),
            self.tier
        )
    }
}

impl fmt::Display for TensorType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor<{}, {}, {}>", self.dtype, self.shape, self.tier)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnParam {
    pub name: String,
    pub ty: TensorType,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnSignature {
    pub name: String,
    pub dim_params: Vec<DimParam>,
    pub params: Vec<FnParam>,
    pub ret_type: TensorType,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedBinaryOp {
    Add,
    Sub,
    Mul,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedUnaryOp {
    Neg,
    Relu,
    Silu,
    Gelu,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypedConstData {
    F32(Vec<f32>),
    Bf16(Vec<crate::dtype::Bf16>),
    T1_58(PackedT158),
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypedProgram {
    pub functions: Vec<TypedFunction>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypedFunction {
    pub signature: FnSignature,
    pub stmts: Vec<TypedStmt>,
    pub return_expr: TypedExpr,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypedStmt {
    pub name: String,
    pub ty: TensorType,
    pub value: TypedExpr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypedExpr {
    pub kind: TypedExprKind,
    pub ty: TensorType,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypedExprKind {
    Var(String),
    ConstTensor(TypedConstData),
    Fill(f64),
    MoveTier {
        src: Box<TypedExpr>,
        from: MemoryTier,
        to: MemoryTier,
    },
    MatMul {
        lhs: Box<TypedExpr>,
        rhs: Box<TypedExpr>,
    },
    Binary {
        op: TypedBinaryOp,
        lhs: Box<TypedExpr>,
        rhs: Box<TypedExpr>,
    },
    Unary {
        op: TypedUnaryOp,
        input: Box<TypedExpr>,
    },
    Transpose {
        input: Box<TypedExpr>,
    },
    Cast {
        input: Box<TypedExpr>,
        target: DType,
    },
    UnpackT158 {
        input: Box<TypedExpr>,
        target: DType,
    },
    PackT158 {
        input: Box<TypedExpr>,
    },
    Call {
        callee_index: usize,
        callee_name: String,
        dim_args: Vec<DimExpr>,
        args: Vec<TypedExpr>,
    },
}
