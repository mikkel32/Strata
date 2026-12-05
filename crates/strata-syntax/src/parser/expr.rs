use crate::ast::{BinaryAstOp, Block, Expr, ExprKind, Stmt, UnaryAstOp};
use crate::diagnostic::Diagnostic;
use crate::parser::Parser;
use crate::span::Spanned;
use crate::token::TokenKind;

impl Parser {
    pub(crate) fn parse_block(&mut self) -> Option<Block> {
        let start = self
            .expect(&TokenKind::LBrace, "start function body with `{`")?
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
                TokenKind::RBrace | TokenKind::Let | TokenKind::Return | TokenKind::Fn => break,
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
                let name = self.expect_ident("variable name")?;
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
                    name,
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
            TokenKind::FutureKeyword(kw) => {
                let tok = self.bump();
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0100",
                        format!("`{}` statement is not supported in Phase 0", kw.as_str()),
                        tok.span,
                    )
                    .with_label(tok.span, format!("reserved for {}", kw.target_phase()))
                    .with_help("use `let` bindings and `return` statements in Phase 0"),
                );
                None
            }
            _ => {
                let tok = self.current().clone();
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0101",
                        format!("expected `let` or `return` statement, found {}", tok.kind),
                        tok.span,
                    )
                    .with_label(tok.span, "unexpected token in block")
                    .with_help("statements in Phase 0 must start with `let` or `return`"),
                );
                None
            }
        }
    }

    /// Pratt parser for Strata value expressions (`+`, `-`, `*`, `@`, unary `-`, calls, literals).
    fn parse_expr_bp(&mut self, min_bp: u8) -> Option<Expr> {
        let mut lhs = self.parse_prefix_expr()?;

        loop {
            let (op, l_bp, r_bp) = match self.current().kind {
                TokenKind::Plus => (BinaryAstOp::Add, 1, 2),
                TokenKind::Minus => (BinaryAstOp::Sub, 1, 2),
                TokenKind::Star => (BinaryAstOp::Mul, 3, 4),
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
                let inner = self.parse_expr_bp(0)?;
                let close = self.expect(
                    &TokenKind::RParen,
                    "close parenthesized expression with `)`",
                )?;
                Some(Expr {
                    kind: inner.kind,
                    span: tok.span.merge(close.span),
                })
            }
            TokenKind::Int(v) => {
                self.bump();
                Some(Expr {
                    kind: ExprKind::Number(v as f64),
                    span: tok.span,
                })
            }
            TokenKind::Float(v) => {
                self.bump();
                Some(Expr {
                    kind: ExprKind::Number(v),
                    span: tok.span,
                })
            }
            TokenKind::TensorLit => self.parse_tensor_lit(),
            TokenKind::Fill => self.parse_fill_expr(),
            TokenKind::Ident(name) => {
                self.bump();
                let callee = Spanned::new(name, tok.span);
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
                        "use an identifier, function/op call, `tensor<...>(...)`, or `fill<...>(...)`",
                    ),
                );
                None
            }
        }
    }

    fn parse_call_suffix(&mut self, callee: Spanned<String>) -> Option<Expr> {
        let mut type_args = Vec::new();
        if self.current().kind == TokenKind::LAngle {
            self.bump();
            loop {
                let dt = self.parse_dtype()?;
                type_args.push(dt);
                if self.current().kind == TokenKind::Comma {
                    self.bump();
                    if self.current().kind == TokenKind::RAngle {
                        break;
                    }
                } else {
                    break;
                }
            }
            self.expect(&TokenKind::RAngle, "close type argument list with `>`")?;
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
                type_args,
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
