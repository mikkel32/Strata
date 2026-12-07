use std::collections::BTreeMap;
use std::fmt;

use strata_syntax::Span;

use crate::dtype::{Bf16, DType};
use crate::fp8::{Fp8E4m3, Fp8E5m2};
use crate::shape::{DimExpr, DimParam, DimVarId, Shape};
use crate::subbyte::{PackedFp4, PackedT158, PackedU2, TernaryLayout};
use crate::tier::MemoryTier;

/// Full static type of a dense Strata tensor value: element type, symbolic shape, and memory tier.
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

/// Zero-padding ragged routed tensor type for sparse Mixture-of-Experts execution:
/// `Jagged<DType, [E, *], top_k: K, Tier>` (routing plan) or
/// `Jagged<DType, [E, *, D], top_k: K, Tier>` (packed routed token features).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct JaggedType {
    pub dtype: DType,
    pub num_experts: DimExpr,
    pub hidden_dim: Option<DimExpr>,
    pub top_k: DimExpr,
    pub num_tokens: Option<DimExpr>,
    pub tier: MemoryTier,
}

impl JaggedType {
    #[must_use]
    pub fn with_hidden(&self, hidden: DimExpr) -> Self {
        Self {
            dtype: self.dtype,
            num_experts: self.num_experts.clone(),
            hidden_dim: Some(hidden),
            top_k: self.top_k.clone(),
            num_tokens: self.num_tokens.clone(),
            tier: self.tier,
        }
    }

    /// Structural match ignoring `num_tokens` inference metadata when comparing against user annotations.
    #[must_use]
    pub fn matches_annotation(&self, ann: &Self) -> bool {
        self.dtype == ann.dtype
            && self.num_experts == ann.num_experts
            && self.hidden_dim == ann.hidden_dim
            && self.top_k == ann.top_k
            && self.tier == ann.tier
    }

    #[must_use]
    pub fn substitute(&self, env: &BTreeMap<DimVarId, DimExpr>) -> Option<Self> {
        let hidden_dim = match &self.hidden_dim {
            Some(h) => Some(h.substitute(env)?),
            None => None,
        };
        let num_tokens = match &self.num_tokens {
            Some(t) => Some(t.substitute(env)?),
            None => None,
        };
        Some(Self {
            dtype: self.dtype,
            num_experts: self.num_experts.substitute(env)?,
            hidden_dim,
            top_k: self.top_k.substitute(env)?,
            num_tokens,
            tier: self.tier,
        })
    }

    #[must_use]
    pub fn format_with(&self, params: &[DimParam]) -> String {
        let shape_str = match &self.hidden_dim {
            Some(h) => format!(
                "[{}, *, {}]",
                self.num_experts.format_with(params),
                h.format_with(params)
            ),
            None => format!("[{}, *]", self.num_experts.format_with(params)),
        };
        format!(
            "Jagged<{}, {shape_str}, top_k: {}, {}>",
            self.dtype,
            self.top_k.format_with(params),
            self.tier
        )
    }
}

impl fmt::Display for JaggedType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_with(&[]))
    }
}

/// Type of any SSA value in Strata: dense tensor, ragged routed `Jagged` tensor, or flat tuple.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ValueType {
    Tensor(TensorType),
    Jagged(JaggedType),
    Tuple(Vec<TensorType>),
}

impl ValueType {
    #[must_use]
    pub fn as_tensor(&self) -> Option<&TensorType> {
        match self {
            Self::Tensor(t) => Some(t),
            Self::Jagged(_) | Self::Tuple(_) => None,
        }
    }

    #[must_use]
    pub fn as_jagged(&self) -> Option<&JaggedType> {
        match self {
            Self::Jagged(j) => Some(j),
            Self::Tensor(_) | Self::Tuple(_) => None,
        }
    }

    #[must_use]
    pub fn as_tuple(&self) -> Option<&[TensorType]> {
        match self {
            Self::Tuple(elems) => Some(elems),
            Self::Tensor(_) | Self::Jagged(_) => None,
        }
    }

    #[must_use]
    pub fn substitute(&self, env: &BTreeMap<DimVarId, DimExpr>) -> Option<Self> {
        match self {
            Self::Tensor(t) => Some(Self::Tensor(t.substitute(env)?)),
            Self::Jagged(j) => Some(Self::Jagged(j.substitute(env)?)),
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
            Self::Jagged(j) => j.format_with(params),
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
    pub is_step_megakernel: bool,
    pub vram_cap_bytes: Option<u64>,
    pub targets: Vec<String>,
    pub dim_params: Vec<DimParam>,
    pub params: Vec<FnParam>,
    pub ret_type: ValueType,
    pub span: Span,
}

/// Distributed multi-GPU collective operation (operates strictly on `HBM` tensors).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CollectiveOp {
    /// Sum across all `world_size` ranks (`[..] -> [..]`).
    AllReduce,
    /// Sum across ranks and scatter along `axis` (`[.., D, ..] -> [.., D / W, ..]`).
    ReduceScatter,
    /// Gather slices across ranks along `axis` (`[.., D, ..] -> [.., D * W, ..]`).
    AllGather,
    /// Expert-parallel all-to-all slice exchange along `axis` (`[.., D, ..] -> [.., D, ..]`).
    AllToAll,
}

impl CollectiveOp {
    #[must_use]
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::AllReduce => "all_reduce",
            Self::ReduceScatter => "reduce_scatter",
            Self::AllGather => "all_gather",
            Self::AllToAll => "all_to_all",
        }
    }
}

impl fmt::Display for CollectiveOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.mnemonic())
    }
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

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SliceStart {
    Const(u64),
    Dim(DimExpr),
    LoopVar { var: String, scale: u64, bias: u64 },
}

impl fmt::Display for SliceStart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Const(v) => write!(f, "{v}"),
            Self::Dim(d) => write!(f, "{d}"),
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
    Fp8E4m3(Vec<Fp8E4m3>),
    Fp8E5m2(Vec<Fp8E5m2>),
    T1_58(PackedT158),
    U2(PackedU2),
    Fp4(PackedFp4),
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
        layout: TernaryLayout,
    },
    UnpackSubByte {
        input: Box<TypedExpr>,
        target: DType,
    },
    PackSubByte {
        input: Box<TypedExpr>,
        target: DType,
    },
    RouteTopK {
        logits: Box<TypedExpr>,
        top_k: usize,
    },
    JaggedGather {
        src: Box<TypedExpr>,
        route: Box<TypedExpr>,
    },
    GroupedMatMul {
        lhs: Box<TypedExpr>,
        rhs: Box<TypedExpr>,
    },
    JaggedScatterAdd {
        src: Box<TypedExpr>,
        route: Box<TypedExpr>,
    },
    Collective {
        kind: CollectiveOp,
        input: Box<TypedExpr>,
        axis: usize,
        world_size: u32,
    },
    Fwht {
        input: Box<TypedExpr>,
        block_size: u32,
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
