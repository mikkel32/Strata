mod expr;

use crate::ast::{
    DTypeSyntax, DimAst, DimAstKind, DimBinOp, FnAttr, FnAttrKind, FunctionDecl, JaggedTypeExpr,
    MemoryTierSyntax, ParamDecl, Program, ShapeExpr, TensorTypeExpr, TypeExpr, UseDecl,
};
use crate::diagnostic::Diagnostic;
use crate::lexer::lex;
use crate::span::{Span, Spanned};
use crate::token::{Token, TokenKind};

/// Parse a Strata source string into a span-tracked AST.
pub fn parse(source: &str) -> Result<Program, Vec<Diagnostic>> {
    let tokens = lex(source)?;
    let mut parser = Parser::new(tokens);
    parser.parse_program()
}

pub(crate) struct Parser {
    pub(crate) tokens: Vec<Token>,
    pub(crate) pos: usize,
    pub(crate) diagnostics: Vec<Diagnostic>,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            pos: 0,
            diagnostics: Vec::new(),
        }
    }

    pub(crate) fn current(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .or_else(|| self.tokens.last())
            .unwrap_or(&EOF_TOKEN)
    }

    pub(crate) fn is_eof(&self) -> bool {
        matches!(self.current().kind, TokenKind::Eof)
    }

    pub(crate) fn bump(&mut self) -> Token {
        if self.pos < self.tokens.len() {
            let tok = self.tokens[self.pos].clone();
            if !matches!(tok.kind, TokenKind::Eof) {
                self.pos += 1;
            }
            tok
        } else {
            EOF_TOKEN.clone()
        }
    }

    pub(crate) fn expect(&mut self, expected: &TokenKind, hint: &str) -> Option<Token> {
        if &self.current().kind == expected {
            Some(self.bump())
        } else {
            let found = self.current().clone();
            self.diagnostics.push(
                Diagnostic::error(
                    "E0101",
                    format!("expected {expected}, found {}", found.kind),
                    found.span,
                )
                .with_label(found.span, format!("expected {expected} here"))
                .with_help(hint),
            );
            None
        }
    }

    pub(crate) fn expect_ident(&mut self, role: &str) -> Option<Spanned<String>> {
        let tok = self.current().clone();
        match tok.kind {
            TokenKind::Ident(name) => {
                self.bump();
                Some(Spanned::new(name, tok.span))
            }
            _ => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0101",
                        format!("expected {role}, found {}", tok.kind),
                        tok.span,
                    )
                    .with_label(tok.span, format!("expected {role}"))
                    .with_help(format!("provide a valid identifier for the {role}")),
                );
                None
            }
        }
    }

    fn synchronize_to_item(&mut self) {
        while !self.is_eof() {
            if matches!(
                self.current().kind,
                TokenKind::Fn | TokenKind::At | TokenKind::Use
            ) {
                break;
            }
            self.bump();
        }
    }

    fn parse_program(&mut self) -> Result<Program, Vec<Diagnostic>> {
        let mut uses = Vec::new();
        let mut functions = Vec::new();
        while !self.is_eof() {
            if self.current().kind == TokenKind::Use {
                if let Some(u) = self.parse_use_decl() {
                    uses.push(u);
                } else {
                    self.synchronize_to_item();
                }
                continue;
            }
            let mut attrs = Vec::new();
            let mut attr_error = false;
            while self.current().kind == TokenKind::At {
                match self.parse_item_attribute() {
                    Some(attr) => attrs.push(attr),
                    None => {
                        attr_error = true;
                        break;
                    }
                }
            }
            if attr_error {
                self.synchronize_to_item();
                continue;
            }
            if let Some(func) = self.parse_function(attrs) {
                functions.push(func);
            } else {
                self.synchronize_to_item();
            }
        }

        if self.diagnostics.is_empty() {
            Ok(Program { uses, functions })
        } else {
            Err(std::mem::take(&mut self.diagnostics))
        }
    }

    fn parse_use_decl(&mut self) -> Option<UseDecl> {
        let start = self
            .expect(&TokenKind::Use, "start import with `use`")?
            .span;
        let mut path = vec![self.expect_ident("module name")?];
        while self.current().kind == TokenKind::ColonColon {
            self.bump();
            path.push(self.expect_ident("module or symbol name")?);
        }
        let end = self
            .expect(&TokenKind::Semicolon, "terminate `use` import with `;`")?
            .span;
        Some(UseDecl {
            path,
            span: start.merge(end),
        })
    }

    fn parse_item_attribute(&mut self) -> Option<FnAttr> {
        let at_tok = self.bump();
        let next = self.current().clone();
        let attr_name = match &next.kind {
            TokenKind::Ident(name) => Some(name.clone()),
            TokenKind::Step => Some("step".to_owned()),
            _ => None,
        };
        let Some(attr_name) = attr_name else {
            self.diagnostics.push(
                Diagnostic::error("E0101", "unexpected `@` at top level", at_tok.span)
                    .with_label(at_tok.span, "expected `@step` or `@megakernel`")
                    .with_help("define a function with `fn name(...)` or `@step fn name(...)`"),
            );
            return None;
        };
        let mut span = at_tok.span.merge(next.span);
        self.bump();

        let kind = match attr_name.as_str() {
            "step" => FnAttrKind::Step,
            "megakernel" => FnAttrKind::Megakernel,
            "target" => FnAttrKind::Target,
            "vram_budget" => FnAttrKind::VramBudget,
            "grad" | "remat" => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0100",
                        format!(
                            "attribute `@{attr_name}` is not supported as a surface decorator yet"
                        ),
                        span,
                    )
                    .with_label(
                        span,
                        "reserved for surface autodiff decorators (use `strata grad` CLI)",
                    )
                    .with_help("use `strata grad <file.str>` or `@step`"),
                );
                return None;
            }
            _ => {
                self.diagnostics.push(
                    Diagnostic::error("E0101", format!("unknown attribute `@{attr_name}`"), span)
                        .with_label(span, "unrecognized item attribute")
                        .with_help(
                            "valid function attributes are `@step`, `@megakernel`, `@vram_budget(...)`, and `@target(...)`",
                        ),
                );
                return None;
            }
        };

        let mut vram_cap_bytes = None;
        let mut targets = Vec::new();
        if kind == FnAttrKind::Target {
            self.expect(
                &TokenKind::LParen,
                "specify at least one target inside `@target(...)`, e.g. `@target(sm_80, m6_metal4)`",
            )?;
            if self.current().kind == TokenKind::RParen {
                let err_span = self.current().span;
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0101",
                        "`@target(...)` requires at least one target name",
                        err_span,
                    )
                    .with_label(err_span, "expected target identifier")
                    .with_help("write `@target(sm_80)` or `@target(sm_80, m6_metal4, spirv, cpu)`"),
                );
                return None;
            }
            loop {
                let t =
                    self.expect_ident("target name (e.g. `sm_80`, `m6_metal4`, `spirv`, `cpu`)")?;
                targets.push(t);
                if self.current().kind == TokenKind::Comma {
                    self.bump();
                    if self.current().kind == TokenKind::RParen {
                        break;
                    }
                } else {
                    break;
                }
            }
            let close = self.expect(&TokenKind::RParen, "close `@target(...)` with `)`")?;
            span = span.merge(close.span);
        } else if kind == FnAttrKind::VramBudget {
            self.expect(
                &TokenKind::LParen,
                "specify a byte/MiB/GiB budget inside `@vram_budget(...)`, e.g. `@vram_budget(6500 MiB)`",
            )?;
            let val_tok = self.bump();
            let TokenKind::Int(raw_num) = val_tok.kind else {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0101",
                        "expected positive integer size in `@vram_budget(...)`",
                        val_tok.span,
                    )
                    .with_label(val_tok.span, "expected integer literal")
                    .with_help("write `@vram_budget(6500 MiB)` or `@vram_budget(262144)`"),
                );
                return None;
            };
            let mult: u64 = if let TokenKind::Ident(unit) = &self.current().kind {
                let m = match unit.as_str() {
                    "B" | "bytes" => Some(1_u64),
                    "KiB" | "KB" => Some(1024_u64),
                    "MiB" | "MB" => Some(1024_u64 * 1024),
                    "GiB" | "GB" => Some(1024_u64 * 1024 * 1024),
                    _ => None,
                };
                if let Some(m) = m {
                    self.bump();
                    m
                } else {
                    let u_span = self.current().span;
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0101",
                            format!("unknown `@vram_budget` unit `{unit}`"),
                            u_span,
                        )
                        .with_label(u_span, "expected `B`, `KiB`, `MiB`, or `GiB`")
                        .with_help("write `@vram_budget(6500 MiB)` or `@vram_budget(6 GiB)`"),
                    );
                    return None;
                }
            } else {
                1_u64
            };
            vram_cap_bytes = raw_num.checked_mul(mult);
            if vram_cap_bytes.is_none() || vram_cap_bytes == Some(0) {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0101",
                        "`@vram_budget(...)` must be a positive non-overflowing byte budget",
                        val_tok.span,
                    )
                    .with_label(val_tok.span, "invalid budget size")
                    .with_help("use a positive integer budget such as `@vram_budget(6500 MiB)`"),
                );
                return None;
            }
            let close = self.expect(&TokenKind::RParen, "close `@vram_budget(...)` with `)`")?;
            span = span.merge(close.span);
        } else if self.current().kind == TokenKind::LParen {
            self.bump();
            if self.current().kind != TokenKind::RParen {
                let key = self.expect_ident("attribute key (`vram_cap`)")?;
                if key.node != "vram_cap" {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0101",
                            format!(
                                "unknown attribute option `{}` (expected `vram_cap`)",
                                key.node
                            ),
                            key.span,
                        )
                        .with_label(key.span, "expected `vram_cap: <bytes>`")
                        .with_help("write `@step(vram_cap: 1048576)`"),
                    );
                    return None;
                }
                self.expect(
                    &TokenKind::Colon,
                    "separate `vram_cap` and byte limit with `:`",
                )?;
                let val_tok = self.bump();
                if let TokenKind::Int(bytes) = val_tok.kind {
                    vram_cap_bytes = Some(bytes);
                } else {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0101",
                            "expected positive integer byte budget for `vram_cap`",
                            val_tok.span,
                        )
                        .with_label(val_tok.span, "expected integer literal")
                        .with_help("write `@step(vram_cap: 1048576)`"),
                    );
                    return None;
                }
            }
            let close = self.expect(&TokenKind::RParen, "close attribute options with `)`")?;
            span = span.merge(close.span);
        }

        Some(FnAttr {
            kind,
            vram_cap_bytes,
            targets,
            span,
        })
    }

    fn parse_function(&mut self, attrs: Vec<FnAttr>) -> Option<FunctionDecl> {
        let fn_tok = self.expect(&TokenKind::Fn, "start top-level declarations with `fn`")?;
        let name = self.expect_ident("function name")?;

        let mut dim_params = Vec::new();
        if self.current().kind == TokenKind::LAngle {
            self.bump();
            if self.current().kind == TokenKind::RAngle {
                let span = self.current().span;
                self.diagnostics.push(
                    Diagnostic::error("E0101", "empty dimension parameter list `<>`", span)
                        .with_label(span, "expected at least one symbolic dimension name")
                        .with_help("omit `<>` or declare dimension parameters like `<M, K, N>`"),
                );
            } else {
                loop {
                    let dim_name = self.expect_ident("dimension parameter")?;
                    dim_params.push(dim_name);
                    if self.current().kind == TokenKind::Comma {
                        self.bump();
                        if self.current().kind == TokenKind::RAngle {
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }
            self.expect(
                &TokenKind::RAngle,
                "close dimension parameter list with `>`",
            )?;
        }

        self.expect(&TokenKind::LParen, "add `(` to begin function parameters")?;
        let mut params = Vec::new();
        if self.current().kind != TokenKind::RParen {
            loop {
                let param_name = self.expect_ident("parameter name")?;
                self.expect(&TokenKind::Colon, "add `:` between parameter name and type")?;
                let ty = self.parse_tensor_type()?;
                let span = param_name.span.merge(ty.span);
                params.push(ParamDecl {
                    name: param_name,
                    ty,
                    span,
                });
                if self.current().kind == TokenKind::Comma {
                    self.bump();
                    if self.current().kind == TokenKind::RParen {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        self.expect(&TokenKind::RParen, "close parameter list with `)`")?;
        self.expect(
            &TokenKind::Arrow,
            "specify the return type with `-> Tensor<...>` or `-> (Tensor<...>, ...)`",
        )?;
        let ret_type = self.parse_type()?;
        let body = self.parse_block()?;
        let span = fn_tok.span.merge(body.span);

        Some(FunctionDecl {
            attrs,
            name,
            dim_params,
            params,
            ret_type,
            body,
            span,
        })
    }

    pub(crate) fn parse_type(&mut self) -> Option<TypeExpr> {
        if self.current().kind == TokenKind::JaggedType {
            return self
                .parse_jagged_type()
                .map(|j| TypeExpr::Jagged(Box::new(j)));
        }
        if self.current().kind == TokenKind::LParen {
            let start = self.bump().span;
            let mut elements = Vec::new();
            if self.current().kind != TokenKind::RParen {
                loop {
                    elements.push(self.parse_tensor_type()?);
                    if self.current().kind == TokenKind::Comma {
                        self.bump();
                        if self.current().kind == TokenKind::RParen {
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }
            let end = self
                .expect(&TokenKind::RParen, "close tuple type with `)`")?
                .span;
            if elements.len() < 2 {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0102",
                        "tuple types must contain at least 2 tensor elements",
                        start.merge(end),
                    )
                    .with_label(
                        start.merge(end),
                        "use a bare `Tensor<...>` for single outputs",
                    )
                    .with_help("write `(Tensor<...>, Tensor<...>)` for multi-tensor returns"),
                );
                return None;
            }
            return Some(TypeExpr::Tuple {
                elements,
                span: start.merge(end),
            });
        }
        self.parse_tensor_type().map(TypeExpr::Tensor)
    }

    pub(crate) fn parse_tensor_type(&mut self) -> Option<TensorTypeExpr> {
        if let TokenKind::FutureKeyword(kw) = self.current().kind {
            let tok = self.bump();
            self.diagnostics.push(
                Diagnostic::error(
                    "E0100",
                    format!("`{}` types are not supported yet", kw.as_str()),
                    tok.span,
                )
                .with_label(tok.span, format!("reserved for {}", kw.target_phase()))
                .with_help("use `Tensor<DType, [Dims...], Tier>`"),
            );
            return None;
        }

        let start = self
            .expect(
                &TokenKind::TensorType,
                "tensor types have the form `Tensor<DType, [Dims...], Tier>`",
            )?
            .span;
        self.parse_type_angle_args(start)
    }

    pub(crate) fn parse_type_angle_args(&mut self, start: Span) -> Option<TensorTypeExpr> {
        self.expect(&TokenKind::LAngle, "add `<DType, [Shape], Tier>`")?;
        let dtype = self.parse_dtype()?;
        self.expect(&TokenKind::Comma, "add `,` after element type")?;
        let shape = self.parse_shape()?;
        self.expect(&TokenKind::Comma, "add `,` after tensor shape")?;
        let tier = self.parse_tier()?;
        let end = self
            .expect(&TokenKind::RAngle, "close type parameters with `>`")?
            .span;
        Some(TensorTypeExpr {
            dtype,
            shape,
            tier,
            span: start.merge(end),
        })
    }

    /// Parse `Jagged<T, [E, *], top_k: K[, Tier]>` or `Jagged<T, [E, *, D], top_k: K[, Tier]>`.
    fn parse_jagged_type(&mut self) -> Option<JaggedTypeExpr> {
        let start = self.bump().span; // `Jagged`
        self.expect(
            &TokenKind::LAngle,
            "add `<DType, [E, *], top_k: K>` after `Jagged`",
        )?;
        let dtype = self.parse_dtype()?;
        self.expect(&TokenKind::Comma, "add `,` after Jagged element type")?;
        self.expect(
            &TokenKind::LBracket,
            "wrap Jagged dims in `[E, *]` or `[E, *, D]`",
        )?;
        let num_experts = self.parse_dim_bp(0)?;
        self.expect(
            &TokenKind::Comma,
            "add `,` after expert count in Jagged shape",
        )?;
        self.expect(
            &TokenKind::Star,
            "use `*` for the ragged token dimension in `Jagged`",
        )?;
        let hidden_dim = if self.current().kind == TokenKind::Comma {
            self.bump();
            if self.current().kind != TokenKind::RBracket {
                Some(self.parse_dim_bp(0)?)
            } else {
                None
            }
        } else {
            None
        };
        self.expect(&TokenKind::RBracket, "close Jagged shape with `]`")?;
        self.expect(&TokenKind::Comma, "add `, top_k: K` after Jagged shape")?;
        let kw = self.expect_ident("`top_k` label")?;
        if kw.node != "top_k" {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0101",
                    format!("expected `top_k`, found `{}`", kw.node),
                    kw.span,
                )
                .with_label(kw.span, "expected `top_k: K`")
                .with_help("write `Jagged<f32, [E, *], top_k: 2>`"),
            );
            return None;
        }
        self.expect(&TokenKind::Colon, "add `:` after `top_k`")?;
        let top_k = self.parse_dim_bp(0)?;
        let tier = if self.current().kind == TokenKind::Comma {
            self.bump();
            Some(self.parse_tier()?)
        } else {
            None
        };
        let end = self
            .expect(&TokenKind::RAngle, "close `Jagged<...>` type with `>`")?
            .span;
        Some(JaggedTypeExpr {
            dtype,
            num_experts,
            hidden_dim,
            top_k,
            tier,
            span: start.merge(end),
        })
    }

    pub(crate) fn parse_dtype(&mut self) -> Option<Spanned<DTypeSyntax>> {
        let tok = self.current().clone();
        match tok.kind {
            TokenKind::F32 => {
                self.bump();
                Some(Spanned::new(DTypeSyntax::F32, tok.span))
            }
            TokenKind::Bf16 => {
                self.bump();
                Some(Spanned::new(DTypeSyntax::Bf16, tok.span))
            }
            TokenKind::Fp8E4m3 => {
                self.bump();
                Some(Spanned::new(DTypeSyntax::Fp8E4m3, tok.span))
            }
            TokenKind::Fp8E5m2 => {
                self.bump();
                Some(Spanned::new(DTypeSyntax::Fp8E5m2, tok.span))
            }
            TokenKind::T1_58 => {
                self.bump();
                Some(Spanned::new(DTypeSyntax::T1_58, tok.span))
            }
            TokenKind::U2 => {
                self.bump();
                Some(Spanned::new(DTypeSyntax::U2, tok.span))
            }
            TokenKind::Fp4 => {
                self.bump();
                Some(Spanned::new(DTypeSyntax::Fp4, tok.span))
            }
            TokenKind::I32 => {
                self.bump();
                Some(Spanned::new(DTypeSyntax::I32, tok.span))
            }
            TokenKind::FutureDType(dt) => {
                self.bump();
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0100",
                        format!("sub-byte type `{}` is not supported yet", dt.as_str()),
                        tok.span,
                    )
                    .with_label(tok.span, "reserved for future FP8 extension (Phase 1+)")
                    .with_help("use `f32`, `bf16`, `t1.58`, `u2`, `fp4`, or `i32`"),
                );
                None
            }
            _ => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0101",
                        format!(
                            "expected element type (`f32`, `bf16`, `t1.58`, `u2`, `fp4`, `i32`), found {}",
                            tok.kind
                        ),
                        tok.span,
                    )
                    .with_label(tok.span, "expected dtype here")
                    .with_help("specify `f32`, `bf16`, `t1.58`, `u2`, `fp4`, or `i32`"),
                );
                None
            }
        }
    }

    fn parse_tier(&mut self) -> Option<Spanned<MemoryTierSyntax>> {
        let tok = self.current().clone();
        match tok.kind {
            TokenKind::Hbm => {
                self.bump();
                Some(Spanned::new(MemoryTierSyntax::Hbm, tok.span))
            }
            TokenKind::Sram => {
                self.bump();
                Some(Spanned::new(MemoryTierSyntax::Sram, tok.span))
            }
            TokenKind::Tmem => {
                self.bump();
                Some(Spanned::new(MemoryTierSyntax::Tmem, tok.span))
            }
            TokenKind::Reg => {
                self.bump();
                Some(Spanned::new(MemoryTierSyntax::Reg, tok.span))
            }
            _ => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0101",
                        format!(
                            "expected memory tier (`HBM`, `SRAM`, `TMEM`, `REG`), found {}",
                            tok.kind
                        ),
                        tok.span,
                    )
                    .with_label(tok.span, "invalid memory tier")
                    .with_help(
                        "specify an explicit memory hierarchy tier: `HBM`, `SRAM`, `TMEM`, or `REG`",
                    ),
                );
                None
            }
        }
    }

    pub(crate) fn parse_shape(&mut self) -> Option<ShapeExpr> {
        let start = self
            .expect(&TokenKind::LBracket, "wrap tensor dimensions in `[...]`")?
            .span;
        let mut dims = Vec::new();
        if self.current().kind == TokenKind::RBracket {
            let end = self.bump().span;
            self.diagnostics.push(
                Diagnostic::error(
                    "E0102",
                    "empty tensor shape `[]` is not permitted",
                    start.merge(end),
                )
                .with_label(start.merge(end), "tensors must have rank >= 1")
                .with_help("provide at least one positive dimension, e.g. `[1]` or `[M, N]`"),
            );
            return None;
        }
        loop {
            let dim = self.parse_dim_bp(0)?;
            dims.push(dim);
            if self.current().kind == TokenKind::Comma {
                self.bump();
                if self.current().kind == TokenKind::RBracket {
                    break;
                }
            } else {
                break;
            }
        }
        let end = self
            .expect(&TokenKind::RBracket, "close tensor shape with `]`")?
            .span;
        Some(ShapeExpr {
            dims,
            span: start.merge(end),
        })
    }

    /// Pratt parser for symbolic dimension algebra expressions (`M + N`, `2 * K`, `(M + 1) / 2`).
    pub(crate) fn parse_dim_bp(&mut self, min_bp: u8) -> Option<DimAst> {
        let tok = self.current().clone();
        let mut lhs = match tok.kind {
            TokenKind::Int(v) => {
                self.bump();
                DimAst {
                    kind: DimAstKind::Const(v),
                    span: tok.span,
                }
            }
            TokenKind::Ident(name) => {
                self.bump();
                DimAst {
                    kind: DimAstKind::Var(name),
                    span: tok.span,
                }
            }
            TokenKind::LParen => {
                self.bump();
                let inner = self.parse_dim_bp(0)?;
                let close = self.expect(&TokenKind::RParen, "close `(` in dimension expression")?;
                DimAst {
                    kind: inner.kind,
                    span: tok.span.merge(close.span),
                }
            }
            _ => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0101",
                        format!("expected dimension expression, found {}", tok.kind),
                        tok.span,
                    )
                    .with_label(tok.span, "expected positive integer or dimension parameter")
                    .with_help("use a dimension literal like `64` or a parameter like `M`"),
                );
                return None;
            }
        };

        loop {
            let (op, l_bp, r_bp) = match self.current().kind {
                TokenKind::Plus => (DimBinOp::Add, 1, 2),
                TokenKind::Minus => (DimBinOp::Sub, 1, 2),
                TokenKind::Star => (DimBinOp::Mul, 3, 4),
                TokenKind::Slash => (DimBinOp::Div, 3, 4),
                _ => break,
            };
            if l_bp < min_bp {
                break;
            }
            self.bump();
            let rhs = self.parse_dim_bp(r_bp)?;
            let span = lhs.span.merge(rhs.span);
            lhs = DimAst {
                kind: DimAstKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }

        Some(lhs)
    }
}

static EOF_TOKEN: Token = Token {
    kind: TokenKind::Eof,
    span: Span { start: 0, end: 0 },
};
