use std::fmt;

use strata_syntax::Span;
use strata_types::{
    Bf16, CollectiveOp, DType, DimExpr, DimParam, Fp8E4m3, Fp8E5m2, MemoryTier, PackedFp4,
    PackedT158, PackedU2, ReduceKind, Shape, SliceStart, TensorType, TernaryLayout, ValueType,
};

use crate::id::{Arena, BlockId, FuncId, InstId, TypeId, ValueId};

/// Top-level `TensorIR` compilation unit.
#[derive(Debug, Clone, PartialEq)]
pub struct Module {
    pub types: Arena<TypeId, ValueType>,
    pub functions: Arena<FuncId, Function>,
}

impl Module {
    #[must_use]
    pub fn find_function(&self, name: &str) -> Option<(FuncId, &Function)> {
        self.functions.iter().find(|(_, f)| f.name == name)
    }

    #[must_use]
    pub fn value_type_of(&self, id: TypeId) -> Option<&ValueType> {
        self.types.get(id)
    }

    #[must_use]
    pub fn type_of(&self, id: TypeId) -> Option<&TensorType> {
        self.types.get(id).and_then(ValueType::as_tensor)
    }
}

/// SSA `TensorIR` function with explicit symbolic dimension parameters and basic blocks.
#[derive(Debug, Clone, PartialEq)]
pub struct Function {
    pub name: String,
    pub is_step_megakernel: bool,
    pub vram_cap_bytes: Option<u64>,
    pub span: Span,
    pub dim_params: Vec<DimParam>,
    pub params: Vec<FuncParam>,
    pub ret_type: TypeId,
    pub values: Arena<ValueId, ValueDef>,
    pub insts: Arena<InstId, Inst>,
    pub blocks: Arena<BlockId, BasicBlock>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuncParam {
    pub value: ValueId,
    pub name: String,
    pub ty: TypeId,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueOrigin {
    Param(usize),
    Inst(InstId),
    LoopParam(usize),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValueDef {
    pub ty: TypeId,
    pub origin: ValueOrigin,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BasicBlock {
    pub insts: Vec<InstId>,
    pub terminator: Terminator,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Terminator {
    Return(ValueId),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Inst {
    pub result: ValueId,
    pub op: Op,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    EqMask,
}

impl BinaryOp {
    #[must_use]
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::EqMask => "eq_mask",
        }
    }
}

impl fmt::Display for BinaryOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.mnemonic())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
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

impl UnaryOp {
    #[must_use]
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Neg => "neg",
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Rsqrt => "rsqrt",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tanh => "tanh",
            Self::Relu => "relu",
            Self::Silu => "silu",
            Self::Gelu => "gelu",
            Self::GtZero => "gt_zero",
        }
    }
}

impl fmt::Display for UnaryOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.mnemonic())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ConstTensorData {
    F32(Vec<f32>),
    Bf16(Vec<Bf16>),
    Fp8E4m3(Vec<Fp8E4m3>),
    Fp8E5m2(Vec<Fp8E5m2>),
    T1_58(PackedT158),
    U2(PackedU2),
    Fp4(PackedFp4),
    I32(Vec<i32>),
}

impl ConstTensorData {
    #[must_use]
    pub const fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::Bf16(_) => DType::Bf16,
            Self::Fp8E4m3(_) => DType::Fp8E4m3,
            Self::Fp8E5m2(_) => DType::Fp8E5m2,
            Self::T1_58(_) => DType::T1_58,
            Self::U2(_) => DType::U2,
            Self::Fp4(_) => DType::Fp4,
            Self::I32(_) => DType::I32,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::Bf16(v) => v.len(),
            Self::Fp8E4m3(v) => v.len(),
            Self::Fp8E5m2(v) => v.len(),
            Self::T1_58(p) => p.len(),
            Self::U2(p) => p.len(),
            Self::Fp4(p) => p.len(),
            Self::I32(v) => v.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Self-contained SSA region executed for each iteration of a bounded `ForLoop`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopBody {
    pub iv: String,
    pub iter_params: Vec<ValueId>,
    pub insts: Vec<InstId>,
    pub yield_values: Vec<ValueId>,
}

/// Exhaustively matched `TensorIR` opcodes.
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    ConstTensor {
        data: ConstTensorData,
    },
    Fill {
        scalar: f64,
    },
    MoveTier {
        src: ValueId,
        from: MemoryTier,
        to: MemoryTier,
    },
    MatMul {
        lhs: ValueId,
        rhs: ValueId,
    },
    Binary {
        kind: BinaryOp,
        lhs: ValueId,
        rhs: ValueId,
    },
    Unary {
        kind: UnaryOp,
        input: ValueId,
    },
    Reduce {
        kind: ReduceKind,
        input: ValueId,
        axis: usize,
    },
    Broadcast {
        input: ValueId,
        target: Shape,
    },
    Reshape {
        input: ValueId,
        target: Shape,
    },
    Transpose {
        input: ValueId,
        dim0: usize,
        dim1: usize,
    },
    Slice {
        input: ValueId,
        axis: usize,
        start: SliceStart,
        len: DimExpr,
    },
    Concat {
        lhs: ValueId,
        rhs: ValueId,
        axis: usize,
    },
    Gather {
        src: ValueId,
        indices: ValueId,
        axis: usize,
    },
    ScatterAdd {
        dst: ValueId,
        indices: ValueId,
        src: ValueId,
        axis: usize,
    },
    Cast {
        input: ValueId,
        target: DType,
    },
    UnpackT158 {
        input: ValueId,
        target: DType,
    },
    PackT158 {
        input: ValueId,
    },
    PackT158Layout {
        input: ValueId,
        layout: TernaryLayout,
    },
    UnpackSubByte {
        input: ValueId,
        target: DType,
    },
    PackSubByte {
        input: ValueId,
        target: DType,
    },
    RouteTopK {
        logits: ValueId,
        top_k: usize,
    },
    JaggedGather {
        src: ValueId,
        route: ValueId,
        weighted: bool,
    },
    GroupedMatMul {
        lhs: ValueId,
        rhs: ValueId,
    },
    GroupedMatMulGradW {
        lhs: ValueId,
        grad_out: ValueId,
    },
    JaggedScatterAdd {
        src: ValueId,
        route: ValueId,
        weighted: bool,
    },
    RouteTopKGrad {
        routed_out: ValueId,
        grad_y: ValueId,
        route: ValueId,
    },
    JaggedFill {
        like: ValueId,
        scalar: f64,
    },
    Collective {
        kind: CollectiveOp,
        input: ValueId,
        axis: usize,
        world_size: u32,
    },
    /// Normalized orthogonal Fast Walsh-Hadamard Transform (`H_B / sqrt(B)`) along the last axis.
    /// Self-adjoint & involutory: `H_B^T = H_B = H_B^{-1}` (`block_size in {32, 64, 128}`).
    Fwht {
        input: ValueId,
        block_size: u32,
    },
    MakeTuple {
        elements: Vec<ValueId>,
    },
    TupleGet {
        tuple: ValueId,
        index: usize,
    },
    ForLoop {
        start: DimExpr,
        end: DimExpr,
        step: DimExpr,
        init_args: Vec<ValueId>,
        body: LoopBody,
    },
    Call {
        callee: FuncId,
        dim_args: Vec<DimExpr>,
        args: Vec<ValueId>,
    },
}
