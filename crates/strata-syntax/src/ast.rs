use crate::span::{Span, Spanned};

#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub functions: Vec<FunctionDecl>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FunctionDecl {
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
    pub ty: TypeExpr,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DTypeSyntax {
    F32,
    Bf16,
    T1_58,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryTierSyntax {
    Hbm,
    Sram,
    Reg,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeExpr {
    pub dtype: Spanned<DTypeSyntax>,
    pub shape: ShapeExpr,
    pub tier: Spanned<MemoryTierSyntax>,
    pub span: Span,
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

#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    Let {
        name: Spanned<String>,
        ty: Option<TypeExpr>,
        value: Expr,
        span: Span,
    },
    Return {
        value: Expr,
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
    MatMul,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ExprKind {
    Ident(String),
    Number(f64),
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
        type_args: Vec<Spanned<DTypeSyntax>>,
        args: Vec<Expr>,
    },
    TensorLit {
        ty: TypeExpr,
        values: Vec<Spanned<f64>>,
    },
    Fill {
        ty: TypeExpr,
        value: Spanned<f64>,
    },
}
