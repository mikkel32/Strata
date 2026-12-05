use std::fmt;

use strata_syntax::Span;
use strata_types::{Bf16, DType, DimExpr, DimParam, MemoryTier, PackedT158, TensorType};

use crate::id::{Arena, BlockId, FuncId, InstId, TypeId, ValueId};

/// Top-level `TensorIR` compilation unit.
#[derive(Debug, Clone, PartialEq)]
pub struct Module {
    pub types: Arena<TypeId, TensorType>,
    pub functions: Arena<FuncId, Function>,
}

impl Module {
    #[must_use]
    pub fn find_function(&self, name: &str) -> Option<(FuncId, &Function)> {
        self.functions.iter().find(|(_, f)| f.name == name)
    }

    #[must_use]
    pub fn type_of(&self, id: TypeId) -> Option<&TensorType> {
        self.types.get(id)
    }
}

/// SSA `TensorIR` function with explicit symbolic dimension parameters and basic blocks.
#[derive(Debug, Clone, PartialEq)]
pub struct Function {
    pub name: String,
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
}

impl BinaryOp {
    #[must_use]
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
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
    Relu,
    Silu,
    Gelu,
}

impl UnaryOp {
    #[must_use]
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Neg => "neg",
            Self::Relu => "relu",
            Self::Silu => "silu",
            Self::Gelu => "gelu",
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
    T1_58(PackedT158),
}

impl ConstTensorData {
    #[must_use]
    pub const fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::Bf16(_) => DType::Bf16,
            Self::T1_58(_) => DType::T1_58,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::Bf16(v) => v.len(),
            Self::T1_58(p) => p.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Phase 0 `TensorIR` opcodes (exhaustively matched across verifier, printer, and backends).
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
    Transpose {
        input: ValueId,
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
    Call {
        callee: FuncId,
        dim_args: Vec<DimExpr>,
        args: Vec<ValueId>,
    },
}
