use std::fmt;

use crate::span::Span;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FutureDType {
    Fp8,
}

impl FutureDType {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp8 => "fp8",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FutureKeyword {
    Tile,
}

impl FutureKeyword {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tile => "tile",
        }
    }

    #[must_use]
    pub const fn target_phase(self) -> &'static str {
        match self {
            Self::Tile => "TileIR (use `strata opt --tile`)",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    // Active keywords
    Use,
    Fn,
    Let,
    Return,
    For,
    In,
    Step,
    Init,
    Yield,
    StaticAssert,
    TensorType,
    JaggedType,
    TensorLit,
    Fill,

    // Active element types
    F32,
    Bf16,
    Fp8E4m3,
    Fp8E5m2,
    T1_58,
    U2,
    Fp4,
    I32,

    // Active memory tiers
    Hbm,
    Sram,
    Tmem,
    Reg,

    // Future-phase reserved constructs
    FutureDType(FutureDType),
    FutureKeyword(FutureKeyword),

    // Identifiers and literals
    Ident(String),
    Int(u64),
    Float(f64),
    StringLit(String),

    // Delimiters and punctuation
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    LAngle,
    RAngle,
    Comma,
    Colon,
    ColonColon,
    Semicolon,
    Arrow,
    DotDot,
    Eq,
    EqEq,
    BangEq,
    Le,
    Ge,

    // Operators
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    At,

    Eof,
}

impl fmt::Display for TokenKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Use => f.write_str("`use`"),
            Self::Fn => f.write_str("`fn`"),
            Self::Let => f.write_str("`let`"),
            Self::Return => f.write_str("`return`"),
            Self::For => f.write_str("`for`"),
            Self::In => f.write_str("`in`"),
            Self::Step => f.write_str("`step`"),
            Self::Init => f.write_str("`init`"),
            Self::Yield => f.write_str("`yield`"),
            Self::StaticAssert => f.write_str("`static_assert`"),
            Self::TensorType => f.write_str("`Tensor`"),
            Self::JaggedType => f.write_str("`Jagged`"),
            Self::TensorLit => f.write_str("`tensor`"),
            Self::Fill => f.write_str("`fill`"),
            Self::F32 => f.write_str("`f32`"),
            Self::Bf16 => f.write_str("`bf16`"),
            Self::Fp8E4m3 => f.write_str("`fp8_e4m3`"),
            Self::Fp8E5m2 => f.write_str("`fp8_e5m2`"),
            Self::T1_58 => f.write_str("`t1.58`"),
            Self::U2 => f.write_str("`u2`"),
            Self::Fp4 => f.write_str("`fp4`"),
            Self::I32 => f.write_str("`i32`"),
            Self::Hbm => f.write_str("`HBM`"),
            Self::Sram => f.write_str("`SRAM`"),
            Self::Tmem => f.write_str("`TMEM`"),
            Self::Reg => f.write_str("`REG`"),
            Self::FutureDType(dt) => write!(f, "`{}`", dt.as_str()),
            Self::FutureKeyword(kw) => write!(f, "`{}`", kw.as_str()),
            Self::Ident(name) => write!(f, "identifier `{name}`"),
            Self::Int(v) => write!(f, "integer `{v}`"),
            Self::Float(v) => write!(f, "float `{v}`"),
            Self::StringLit(s) => write!(f, "string `\"{s}\"`"),
            Self::LParen => f.write_str("`(`"),
            Self::RParen => f.write_str("`)`"),
            Self::LBrace => f.write_str("`{`"),
            Self::RBrace => f.write_str("`}`"),
            Self::LBracket => f.write_str("`[`"),
            Self::RBracket => f.write_str("`]`"),
            Self::LAngle => f.write_str("`<`"),
            Self::RAngle => f.write_str("`>`"),
            Self::Comma => f.write_str("`,`"),
            Self::Colon => f.write_str("`:`"),
            Self::ColonColon => f.write_str("`::`"),
            Self::Semicolon => f.write_str("`;`"),
            Self::Arrow => f.write_str("`->`"),
            Self::DotDot => f.write_str("`..`"),
            Self::Eq => f.write_str("`=`"),
            Self::EqEq => f.write_str("`==`"),
            Self::BangEq => f.write_str("`!=`"),
            Self::Le => f.write_str("`<=`"),
            Self::Ge => f.write_str("`>=`"),
            Self::Plus => f.write_str("`+`"),
            Self::Minus => f.write_str("`-`"),
            Self::Star => f.write_str("`*`"),
            Self::Slash => f.write_str("`/`"),
            Self::Percent => f.write_str("`%`"),
            Self::At => f.write_str("`@`"),
            Self::Eof => f.write_str("end of file"),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

impl Token {
    #[must_use]
    pub const fn new(kind: TokenKind, span: Span) -> Self {
        Self { kind, span }
    }
}
