use crate::ast::{
    BinaryAstOp, Block, Expr, ExprKind, GenericArg, LetPattern, LoopInit, StaticAssertOp, Stmt,
    UnaryAstOp,
};
use crate::diagnostic::Diagnostic;
use crate::parser::Parser;
use crate::span::Spanned;
use crate::token::TokenKind;

impl Parser {
    pub(crate) fn parse_block(&mut self) -> Option<Block> {
        let start = self
            .expect(&TokenKind::LBrace, "start block with `{`")?
            .span;
        let mut stmts = Vec::new();
        while !self.is_eof() && self.current().kind != TokenKind::RBrace {
            if let Some(stmt) = self.parse_stmt() {
                stmts.push(stmt);
            } else {
                self.synchronize_to_stmt();
            }
        }
        let end = self
            .expect(&TokenKind::RBrace, "close block with `}`")?
            .span;
        Some(Block {
            stmts,
            span: start.merge(end),
        })
    }

    fn synchronize_to_stmt(&mut self) {
        while !self.is_eof() {
            match self.current().kind {
                TokenKind::Semicolon => {
                    self.bump();
                    break;
                }
                TokenKind::RBrace
                | TokenKind::Let
                | TokenKind::Return
                | TokenKind::Yield
                | TokenKind::StaticAssert
                | TokenKind::Fn => break,
                _ => {
                    self.bump();
                }
            }
        }
    }

    fn parse_stmt(&mut self) -> Option<Stmt> {
        match self.current().kind {
            TokenKind::Let => {
                let start = self.bump().span;
                let pattern = self.parse_let_pattern()?;
                let ty = if self.current().kind == TokenKind::Colon {
                    self.bump();
                    Some(self.parse_type()?)
                } else {
                    None
                };
                self.expect(&TokenKind::Eq, "add `=` before initializer expression")?;
                let value = self.parse_expr_bp(0)?;
                let end = self
                    .expect(&TokenKind::Semicolon, "terminate `let` statement with `;`")?
                    .span;
                Some(Stmt::Let {
                    pattern,
                    ty,
                    value,
                    span: start.merge(end),
                })
            }
            TokenKind::Return => {
                let start = self.bump().span;
                let value = self.parse_expr_bp(0)?;
                let end = self
                    .expect(
                        &TokenKind::Semicolon,
                        "terminate `return` statement with `;`",
                    )?
                    .span;
                Some(Stmt::Return {
                    value,
                    span: start.merge(end),
                })
            }
            TokenKind::Yield => {
                let start = self.bump().span;
                let value = self.parse_expr_bp(0)?;
                let end = self
                    .expect(
                        &TokenKind::Semicolon,
                        "terminate `yield` statement with `;`",
                    )?
                    .span;
                Some(Stmt::Yield {
                    value,
                    span: start.merge(end),
                })
            }
            TokenKind::StaticAssert => {
                let start = self.bump().span;
                self.expect(
                    &TokenKind::LParen,
                    "write `static_assert(<dim_cond>, \"message\");`",
                )?;
                let lhs = self.parse_dim_bp(0)?;
                let modulus = if self.current().kind == TokenKind::Percent {
                    self.bump();
                    Some(self.parse_dim_bp(0)?)
                } else {
                    None
                };
                let op_tok = self.current().clone();
                let op = match op_tok.kind {
                    TokenKind::EqEq => {
                        self.bump();
                        StaticAssertOp::Eq
                    }
                    TokenKind::BangEq => {
                        self.bump();
                        StaticAssertOp::Ne
                    }
                    TokenKind::LAngle => {
                        self.bump();
                        StaticAssertOp::Lt
                    }
                    TokenKind::Le => {
                        self.bump();
                        StaticAssertOp::Le
                    }
                    TokenKind::RAngle => {
                        self.bump();
                        StaticAssertOp::Gt
                    }
                    TokenKind::Ge => {
                        self.bump();
                        StaticAssertOp::Ge
                    }
                    _ => {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "E0101",
                                format!(
                                    "expected comparison operator (`==`, `!=`, `<`, `<=`, `>`, `>=`), found {}",
                                    op_tok.kind
                                ),
                                op_tok.span,
                            )
                            .with_label(op_tok.span, "expected static comparison operator")
                            .with_help("write e.g. `static_assert(D % 64 == 0, \"head_dim multiple of 64\");`"),
                        );
                        return None;
                    }
                };
                let rhs = self.parse_dim_bp(0)?;
                self.expect(
                    &TokenKind::Comma,
                    "separate `static_assert` condition and diagnostic message with `,`",
                )?;
                let msg_tok = self.current().clone();
                let message = match msg_tok.kind {
                    TokenKind::StringLit(s) => {
                        self.bump();
                        Spanned::new(s, msg_tok.span)
                    }
                    _ => {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "E0101",
                                format!(
                                    "expected string literal message in `static_assert`, found {}",
                                    msg_tok.kind
                                ),
                                msg_tok.span,
                            )
                            .with_label(msg_tok.span, "expected `\"message\"`")
                            .with_help(
                                "provide an explanatory message string as the second argument",
                            ),
                        );
                        return None;
                    }
                };
                self.expect(&TokenKind::RParen, "close `static_assert(...)` with `)`")?;
                let end = self
                    .expect(
                        &TokenKind::Semicolon,
                        "terminate `static_assert` statement with `;`",
                    )?
                    .span;
                Some(Stmt::StaticAssert {
                    lhs,
                    modulus,
                    op,
                    rhs,
                    message,
                    span: start.merge(end),
                })
            }
            TokenKind::FutureKeyword(kw) => {
                let tok = self.bump();
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0100",
                        format!("`{}` statement is not supported yet", kw.as_str()),
                        tok.span,
                    )
                    .with_label(tok.span, format!("reserved for {}", kw.target_phase()))
                    .with_help("use `let`, `for`, `yield`, and `return` statements"),
                );
                None
            }
            _ => {
                let tok = self.current().clone();
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0101",
                        format!(
                            "expected `let`, `yield`, or `return` statement, found {}",
                            tok.kind
                        ),
                        tok.span,
                    )
                    .with_label(tok.span, "unexpected token in block")
                    .with_help("statements must start with `let`, `yield`, or `return`"),
                );
                None
            }
        }
    }

    fn parse_let_pattern(&mut self) -> Option<LetPattern> {
        if self.current().kind == TokenKind::LParen {
            let start = self.bump().span;
            let mut names = Vec::new();
            if self.current().kind != TokenKind::RParen {
                loop {
                    names.push(self.expect_ident("tuple binding name")?);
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
                .expect(&TokenKind::RParen, "close tuple binding pattern with `)`")?
                .span;
            if names.len() < 2 {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0102",
                        "tuple binding pattern must name at least 2 variables",
                        start.merge(end),
                    )
                    .with_label(start.merge(end), "expected `(a, b, ...)`")
                    .with_help("use `let x = ...;` for a single tensor binding"),
                );
                return None;
            }
            Some(LetPattern::Tuple(names, start.merge(end)))
        } else {
            self.expect_ident("variable name").map(LetPattern::Single)
        }
    }

    /// Pratt parser for Strata value expressions (`+`, `-`, `*`, `/`, `@`, unary `-`, calls, loops, tuples).
    fn parse_expr_bp(&mut self, min_bp: u8) -> Option<Expr> {
        let mut lhs = self.parse_prefix_expr()?;

        loop {
            let (op, l_bp, r_bp) = match self.current().kind {
                TokenKind::Plus => (BinaryAstOp::Add, 1, 2),
                TokenKind::Minus => (BinaryAstOp::Sub, 1, 2),
                TokenKind::Star => (BinaryAstOp::Mul, 3, 4),
                TokenKind::Slash => (BinaryAstOp::Div, 3, 4),
                TokenKind::At => (BinaryAstOp::MatMul, 3, 4),
                _ => break,
            };
            if l_bp < min_bp {
                break;
            }
            self.bump();
            let rhs = self.parse_expr_bp(r_bp)?;
            let span = lhs.span.merge(rhs.span);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }

        Some(lhs)
    }

    fn parse_prefix_expr(&mut self) -> Option<Expr> {
        let tok = self.current().clone();
        match tok.kind {
            TokenKind::Minus => {
                self.bump();
                let operand = self.parse_expr_bp(5)?;
                let span = tok.span.merge(operand.span);
                Some(Expr {
                    kind: ExprKind::Unary {
                        op: UnaryAstOp::Neg,
                        operand: Box::new(operand),
                    },
                    span,
                })
            }
            TokenKind::LParen => {
                self.bump();
                let first = self.parse_expr_bp(0)?;
                if self.current().kind == TokenKind::Comma {
                    let mut elems = vec![first];
                    while self.current().kind == TokenKind::Comma {
                        self.bump();
                        if self.current().kind == TokenKind::RParen {
                            break;
                        }
                        elems.push(self.parse_expr_bp(0)?);
                    }
                    let close =
                        self.expect(&TokenKind::RParen, "close tuple expression with `)`")?;
                    Some(Expr {
                        kind: ExprKind::Tuple(elems),
                        span: tok.span.merge(close.span),
                    })
                } else {
                    let close = self.expect(
                        &TokenKind::RParen,
                        "close parenthesized expression with `)`",
                    )?;
                    Some(Expr {
                        kind: first.kind,
                        span: tok.span.merge(close.span),
                    })
                }
            }
            TokenKind::Int(v) => {
                self.bump();
                Some(Expr {
                    kind: ExprKind::Int(v),
                    span: tok.span,
                })
            }
            TokenKind::Float(v) => {
                self.bump();
                Some(Expr {
                    kind: ExprKind::Float(v),
                    span: tok.span,
                })
            }
            TokenKind::TensorLit => self.parse_tensor_lit(),
            TokenKind::Fill => self.parse_fill_expr(),
            TokenKind::For => self.parse_for_expr(),
            TokenKind::Ident(name) => {
                self.bump();
                let mut full_name = name;
                let mut span = tok.span;
                while self.current().kind == TokenKind::ColonColon {
                    self.bump();
                    let seg = self.expect_ident("qualified symbol name")?;
                    full_name.push_str("::");
                    full_name.push_str(&seg.node);
                    span = span.merge(seg.span);
                }
                let callee = Spanned::new(full_name, span);
                if matches!(self.current().kind, TokenKind::LParen | TokenKind::LAngle) {
                    self.parse_call_suffix(callee)
                } else {
                    Some(Expr {
                        kind: ExprKind::Ident(callee.node),
                        span: callee.span,
                    })
                }
            }
            _ => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0101",
                        format!("expected expression, found {}", tok.kind),
                        tok.span,
                    )
                    .with_label(tok.span, "expected an expression here")
                    .with_help(
                        "use an identifier, op call, `tensor<...>(...)`, `fill<...>(...)`, or `for` loop",
                    ),
                );
                None
            }
        }
    }

    fn parse_for_expr(&mut self) -> Option<Expr> {
        let start_span = self.bump().span; // `for`
        let iv = self.expect_ident("loop index variable")?;
        self.expect(&TokenKind::In, "use `in start..end` in `for` loop header")?;
        let start = self.parse_dim_bp(0)?;
        self.expect(&TokenKind::DotDot, "separate loop bounds with `..`")?;
        let end = self.parse_dim_bp(0)?;
        let step = if self.current().kind == TokenKind::Step {
            self.bump();
            Some(self.parse_dim_bp(0)?)
        } else {
            None
        };
        self.expect(
            &TokenKind::Init,
            "declare loop-carried state with `init(acc = expr, ...)`",
        )?;
        self.expect(&TokenKind::LParen, "open `init(...)` with `(`")?;
        let mut inits = Vec::new();
        if self.current().kind != TokenKind::RParen {
            loop {
                let name = self.expect_ident("loop-carried variable name")?;
                self.expect(&TokenKind::Eq, "bind loop-carried state with `name = expr`")?;
                let value = self.parse_expr_bp(0)?;
                let span = name.span.merge(value.span);
                inits.push(LoopInit { name, value, span });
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
        let rparen = self.expect(&TokenKind::RParen, "close `init(...)` with `)`")?;
        if inits.is_empty() {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0102",
                    "`for` loop `init(...)` must carry at least one SSA tensor",
                    rparen.span,
                )
                .with_label(rparen.span, "at least one loop-carried tensor is required")
                .with_help("write `for i in 0..4 init(acc = init_val) { ... yield next; }`"),
            );
            return None;
        }
        let body = self.parse_block()?;
        let span = start_span.merge(body.span);
        Some(Expr {
            kind: ExprKind::ForLoop {
                iv,
                start,
                end,
                step,
                inits,
                body,
            },
            span,
        })
    }

    fn parse_call_suffix(&mut self, callee: Spanned<String>) -> Option<Expr> {
        let mut generic_args = Vec::new();
        if self.current().kind == TokenKind::LAngle {
            self.bump();
            loop {
                let arg = if self.current().kind == TokenKind::LBracket {
                    GenericArg::Shape(self.parse_shape()?)
                } else {
                    GenericArg::DType(self.parse_dtype()?)
                };
                generic_args.push(arg);
                if self.current().kind == TokenKind::Comma {
                    self.bump();
                    if self.current().kind == TokenKind::RAngle {
                        break;
                    }
                } else {
                    break;
                }
            }
            self.expect(&TokenKind::RAngle, "close generic argument list with `>`")?;
        }

        self.expect(
            &TokenKind::LParen,
            "add `(` to invoke operation or function",
        )?;
        let mut args = Vec::new();
        if self.current().kind != TokenKind::RParen {
            loop {
                let arg = self.parse_expr_bp(0)?;
                args.push(arg);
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
            .expect(&TokenKind::RParen, "close call arguments with `)`")?
            .span;
        let span = callee.span.merge(end);

        Some(Expr {
            kind: ExprKind::Call {
                callee,
                generic_args,
                args,
            },
            span,
        })
    }

    fn parse_tensor_lit(&mut self) -> Option<Expr> {
        let start = self.bump().span;
        let ty = self.parse_type_angle_args(start)?;
        self.expect(
            &TokenKind::LParen,
            "pass element list `([...])` to `tensor<...>`",
        )?;
        self.expect(
            &TokenKind::LBracket,
            "wrap tensor literal elements in `[...]`",
        )?;
        let mut values = Vec::new();
        if self.current().kind != TokenKind::RBracket {
            loop {
                let num = self.parse_signed_number()?;
                values.push(num);
                if self.current().kind == TokenKind::Comma {
                    self.bump();
                    if self.current().kind == TokenKind::RBracket {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        self.expect(&TokenKind::RBracket, "close tensor element list with `]`")?;
        let end = self
            .expect(&TokenKind::RParen, "close `tensor<...>(...)` with `)`")?
            .span;

        Some(Expr {
            kind: ExprKind::TensorLit { ty, values },
            span: start.merge(end),
        })
    }

    fn parse_fill_expr(&mut self) -> Option<Expr> {
        let start = self.bump().span;
        let ty = self.parse_type_angle_args(start)?;
        self.expect(
            &TokenKind::LParen,
            "pass fill scalar `(value)` to `fill<...>`",
        )?;
        let value = self.parse_signed_number()?;
        let end = self
            .expect(&TokenKind::RParen, "close `fill<...>(...)` with `)`")?
            .span;

        Some(Expr {
            kind: ExprKind::Fill { ty, value },
            span: start.merge(end),
        })
    }

    fn parse_signed_number(&mut self) -> Option<Spanned<f64>> {
        let mut start = self.current().span;
        let negate = if self.current().kind == TokenKind::Minus {
            self.bump();
            true
        } else {
            false
        };
        let tok = self.current().clone();
        let raw = match tok.kind {
            TokenKind::Int(v) => {
                self.bump();
                v as f64
            }
            TokenKind::Float(v) => {
                self.bump();
                v
            }
            _ => {
                if !negate {
                    start = tok.span;
                }
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0101",
                        format!("expected numeric literal, found {}", tok.kind),
                        start.merge(tok.span),
                    )
                    .with_label(tok.span, "expected integer or floating-point literal")
                    .with_help("provide a constant numeric literal such as `1.0` or `-1`"),
                );
                return None;
            }
        };
        let val = if negate { -raw } else { raw };
        let span = if negate {
            start.merge(tok.span)
        } else {
            tok.span
        };
        Some(Spanned::new(val, span))
    }
}
