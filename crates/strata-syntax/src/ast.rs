use crate::span::{Span, Spanned};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UseDecl {
    pub path: Vec<Spanned<String>>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FnAttrKind {
    Step,
    Megakernel,
    Target,
    VramBudget,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnAttr {
    pub kind: FnAttrKind,
    pub vram_cap_bytes: Option<u64>,
    pub targets: Vec<Spanned<String>>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub uses: Vec<UseDecl>,
    pub functions: Vec<FunctionDecl>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FunctionDecl {
    pub attrs: Vec<FnAttr>,
    pub name: Spanned<String>,
    pub dim_params: Vec<Spanned<String>>,
    pub params: Vec<ParamDecl>,
    pub ret_type: TypeExpr,
    pub body: Block,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamDecl {
    pub name: Spanned<String>,
    pub ty: TensorTypeExpr,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DTypeSyntax {
    F32,
    Bf16,
    Fp8E4m3,
    Fp8E5m2,
    T1_58,
    U2,
    Fp4,
    I32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryTierSyntax {
    Hbm,
    Sram,
    Tmem,
    Reg,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorTypeExpr {
    pub dtype: Spanned<DTypeSyntax>,
    pub shape: ShapeExpr,
    pub tier: Spanned<MemoryTierSyntax>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JaggedTypeExpr {
    pub dtype: Spanned<DTypeSyntax>,
    pub num_experts: DimAst,
    pub hidden_dim: Option<DimAst>,
    pub top_k: DimAst,
    pub tier: Option<Spanned<MemoryTierSyntax>>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeExpr {
    Tensor(TensorTypeExpr),
    Jagged(Box<JaggedTypeExpr>),
    Tuple {
        elements: Vec<TensorTypeExpr>,
        span: Span,
    },
}

impl TypeExpr {
    #[must_use]
    pub const fn span(&self) -> Span {
        match self {
            Self::Tensor(t) => t.span,
            Self::Jagged(j) => j.span,
            Self::Tuple { span, .. } => *span,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeExpr {
    pub dims: Vec<DimAst>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DimBinOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DimAst {
    pub kind: DimAstKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DimAstKind {
    Const(u64),
    Var(String),
    Binary {
        op: DimBinOp,
        lhs: Box<DimAst>,
        rhs: Box<DimAst>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenericArg {
    DType(Spanned<DTypeSyntax>),
    Shape(ShapeExpr),
}

impl GenericArg {
    #[must_use]
    pub const fn span(&self) -> Span {
        match self {
            Self::DType(d) => d.span,
            Self::Shape(s) => s.span,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LetPattern {
    Single(Spanned<String>),
    Tuple(Vec<Spanned<String>>, Span),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StaticAssertOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl StaticAssertOp {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    Let {
        pattern: LetPattern,
        ty: Option<TypeExpr>,
        value: Expr,
        span: Span,
    },
    Return {
        value: Expr,
        span: Span,
    },
    Yield {
        value: Expr,
        span: Span,
    },
    StaticAssert {
        lhs: DimAst,
        modulus: Option<DimAst>,
        op: StaticAssertOp,
        rhs: DimAst,
        message: Spanned<String>,
        span: Span,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryAstOp {
    Neg,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryAstOp {
    Add,
    Sub,
    Mul,
    Div,
    MatMul,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoopInit {
    pub name: Spanned<String>,
    pub value: Expr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ExprKind {
    Ident(String),
    Int(u64),
    Float(f64),
    Tuple(Vec<Expr>),
    Unary {
        op: UnaryAstOp,
        operand: Box<Expr>,
    },
    Binary {
        op: BinaryAstOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Call {
        callee: Spanned<String>,
        generic_args: Vec<GenericArg>,
        args: Vec<Expr>,
    },
    TensorLit {
        ty: TensorTypeExpr,
        values: Vec<Spanned<f64>>,
    },
    Fill {
        ty: TensorTypeExpr,
        value: Spanned<f64>,
    },
    ForLoop {
        iv: Spanned<String>,
        start: DimAst,
        end: DimAst,
        step: Option<DimAst>,
        inits: Vec<LoopInit>,
        body: Block,
    },
}
