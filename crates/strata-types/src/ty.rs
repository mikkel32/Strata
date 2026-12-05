use std::collections::BTreeMap;
use std::fmt;

use strata_syntax::Span;

use crate::dtype::{Bf16, DType, PackedT158};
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
    pub fn with_shape(&self, shape: Shape) -> Self {
        Self {
            dtype: self.dtype,
            shape,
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

/// Type of any SSA value in Strata: either a single tensor or a flat tuple of tensors.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ValueType {
    Tensor(TensorType),
    Tuple(Vec<TensorType>),
}

impl ValueType {
    #[must_use]
    pub fn as_tensor(&self) -> Option<&TensorType> {
        match self {
            Self::Tensor(t) => Some(t),
            Self::Tuple(_) => None,
        }
    }

    #[must_use]
    pub fn as_tuple(&self) -> Option<&[TensorType]> {
        match self {
            Self::Tensor(_) => None,
            Self::Tuple(elems) => Some(elems),
        }
    }

    #[must_use]
    pub fn substitute(&self, env: &BTreeMap<DimVarId, DimExpr>) -> Option<Self> {
        match self {
            Self::Tensor(t) => Some(Self::Tensor(t.substitute(env)?)),
            Self::Tuple(elems) => {
                let mut out = Vec::with_capacity(elems.len());
                for elem in elems {
                    out.push(elem.substitute(env)?);
                }
                Some(Self::Tuple(out))
            }
        }
    }

    #[must_use]
    pub fn format_with(&self, params: &[DimParam]) -> String {
        match self {
            Self::Tensor(t) => t.format_with(params),
            Self::Tuple(elems) => {
                let inner = elems
                    .iter()
                    .map(|t| t.format_with(params))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("({inner})")
            }
        }
    }
}

impl fmt::Display for ValueType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_with(&[]))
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
    pub ret_type: ValueType,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedBinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    EqMask,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedUnaryOp {
    Neg,
    Exp,
    Log,
    Rsqrt,
    Sin,
    Cos,
    Tanh,
    Relu,
    Silu,
    Gelu,
    GtZero,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceKind {
    Sum,
    Mean,
    Max,
}

impl ReduceKind {
    #[must_use]
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Sum => "reduce_sum",
            Self::Mean => "reduce_mean",
            Self::Max => "reduce_max",
        }
    }
}

impl fmt::Display for ReduceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.mnemonic())
    }
}

/// Start offset for `slice`: either a constant index or an affine function of a bounded loop index.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SliceStart {
    Const(u64),
    LoopVar { var: String, scale: u64, bias: u64 },
}

impl fmt::Display for SliceStart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Const(v) => write!(f, "{v}"),
            Self::LoopVar { var, scale, bias } => match (*scale, *bias) {
                (1, 0) => f.write_str(var),
                (s, 0) => write!(f, "{s} * {var}"),
                (1, b) => write!(f, "{var} + {b}"),
                (s, b) => write!(f, "{s} * {var} + {b}"),
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypedConstData {
    F32(Vec<f32>),
    Bf16(Vec<Bf16>),
    T1_58(PackedT158),
    I32(Vec<i32>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypedPattern {
    Single(String),
    Tuple(Vec<String>),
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
    pub pattern: TypedPattern,
    pub ty: ValueType,
    pub value: TypedExpr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypedExpr {
    pub kind: TypedExprKind,
    pub ty: ValueType,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypedExprKind {
    Var(String),
    ConstTensor(TypedConstData),
    Fill(f64),
    Tuple(Vec<TypedExpr>),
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
    Reduce {
        kind: ReduceKind,
        input: Box<TypedExpr>,
        axis: usize,
    },
    Broadcast {
        input: Box<TypedExpr>,
        target: Shape,
    },
    Reshape {
        input: Box<TypedExpr>,
        target: Shape,
    },
    Transpose {
        input: Box<TypedExpr>,
        dim0: usize,
        dim1: usize,
    },
    Slice {
        input: Box<TypedExpr>,
        axis: usize,
        start: SliceStart,
        len: DimExpr,
    },
    Concat {
        lhs: Box<TypedExpr>,
        rhs: Box<TypedExpr>,
        axis: usize,
    },
    Gather {
        src: Box<TypedExpr>,
        indices: Box<TypedExpr>,
        axis: usize,
    },
    ScatterAdd {
        dst: Box<TypedExpr>,
        indices: Box<TypedExpr>,
        src: Box<TypedExpr>,
        axis: usize,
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
    ForLoop {
        iv: String,
        start: DimExpr,
        end: DimExpr,
        step: DimExpr,
        inits: Vec<(String, TypedExpr)>,
        body_stmts: Vec<TypedStmt>,
        yield_values: Vec<TypedExpr>,
    },
}
