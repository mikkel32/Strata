use strata_syntax::ast::{DTypeSyntax, Expr};
use strata_syntax::{Diagnostic, Span, Spanned};

use crate::check::FnChecker;
use crate::shape::Shape;
use crate::tier::MemoryTier;
use crate::ty::{TensorType, TypedBinaryOp, TypedExpr, TypedExprKind, TypedUnaryOp};

impl<'a> FnChecker<'a> {
    pub(crate) fn check_call(
        &mut self,
        callee: &Spanned<String>,
        type_args: &[Spanned<DTypeSyntax>],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        match callee.node.as_str() {
            "load_sram" => self.check_tier_transfer(
                "load_sram",
                MemoryTier::Hbm,
                MemoryTier::Sram,
                type_args,
                args,
                call_span,
            ),
            "load_reg" => self.check_tier_transfer(
                "load_reg",
                MemoryTier::Sram,
                MemoryTier::Reg,
                type_args,
                args,
                call_span,
            ),
            "store_sram" => self.check_tier_transfer(
                "store_sram",
                MemoryTier::Reg,
                MemoryTier::Sram,
                type_args,
                args,
                call_span,
            ),
            "store_hbm" => self.check_tier_transfer(
                "store_hbm",
                MemoryTier::Sram,
                MemoryTier::Hbm,
                type_args,
                args,
                call_span,
            ),
            "matmul" => {
                self.reject_type_args("matmul", type_args);
                self.check_arity("matmul", 2, args, call_span)?;
                let lhs = self.check_expr(&args[0])?;
                let rhs = self.check_expr(&args[1])?;
                self.check_matmul_operands(lhs, rhs, call_span)
            }
            "add" => {
                self.check_binary_builtin("add", TypedBinaryOp::Add, type_args, args, call_span)
            }
            "sub" => {
                self.check_binary_builtin("sub", TypedBinaryOp::Sub, type_args, args, call_span)
            }
            "mul" => {
                self.check_binary_builtin("mul", TypedBinaryOp::Mul, type_args, args, call_span)
            }
            "neg" => self.check_unary_builtin("neg", TypedUnaryOp::Neg, type_args, args, call_span),
            "relu" => {
                self.check_unary_builtin("relu", TypedUnaryOp::Relu, type_args, args, call_span)
            }
            "silu" => {
                self.check_unary_builtin("silu", TypedUnaryOp::Silu, type_args, args, call_span)
            }
            "gelu" => {
                self.check_unary_builtin("gelu", TypedUnaryOp::Gelu, type_args, args, call_span)
            }
            "transpose" => self.check_transpose(type_args, args, call_span),
            "cast" => self.check_cast(type_args, args, call_span),
            "unpack" => self.check_unpack(type_args, args, call_span),
            "pack_t158" => self.check_pack_t158(type_args, args, call_span),
            _ => self.check_user_call(callee, type_args, args, call_span),
        }
    }

    pub(crate) fn reject_type_args(&mut self, op_name: &str, type_args: &[Spanned<DTypeSyntax>]) {
        if let Some(first) = type_args.first() {
            let span = type_args
                .last()
                .map_or(first.span, |last| first.span.merge(last.span));
            self.diagnostics.push(
                Diagnostic::error(
                    "E0206",
                    format!("`{op_name}` does not accept explicit type arguments"),
                    span,
                )
                .with_label(span, "unexpected type argument(s)")
                .with_help(format!("call `{op_name}(...)` without `<...>`")),
            );
        }
    }

    pub(crate) fn check_arity(
        &mut self,
        name: &str,
        expected: usize,
        args: &[Expr],
        call_span: Span,
    ) -> Option<()> {
        if args.len() != expected {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0206",
                    format!(
                        "`{name}` expects {expected} argument(s), found {}",
                        args.len()
                    ),
                    call_span,
                )
                .with_label(
                    call_span,
                    format!("expected {expected} argument(s), got {}", args.len()),
                )
                .with_help(format!("pass exactly {expected} argument(s) to `{name}`")),
            );
            return None;
        }
        Some(())
    }

    fn check_tier_transfer(
        &mut self,
        op_name: &str,
        expected_from: MemoryTier,
        to: MemoryTier,
        type_args: &[Spanned<DTypeSyntax>],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_type_args(op_name, type_args);
        self.check_arity(op_name, 1, args, call_span)?;
        let src = self.check_expr(&args[0])?;
        if src.ty.tier != expected_from {
            let hint = src.ty.tier.move_hint(to);
            self.diagnostics.push(
                Diagnostic::error(
                    "E0202",
                    format!(
                        "illegal memory tier for `{op_name}`: expected `{expected_from}`, found `{}`",
                        src.ty.tier
                    ),
                    src.span,
                )
                .with_label(
                    src.span,
                    format!(
                        "has tier `{}` (type `{}`), but `{op_name}` requires `{expected_from}`",
                        src.ty.tier,
                        src.ty.format_with(self.dim_params)
                    ),
                )
                .with_help(hint),
            );
            return None;
        }
        let result_ty = src.ty.with_tier(to);
        Some(TypedExpr {
            kind: TypedExprKind::MoveTier {
                src: Box::new(src),
                from: expected_from,
                to,
            },
            ty: result_ty,
            span: call_span,
        })
    }

    pub(crate) fn require_reg(&mut self, op_name: &str, expr: &TypedExpr) -> bool {
        if expr.ty.tier != MemoryTier::Reg {
            let hint = expr.ty.tier.move_hint(MemoryTier::Reg);
            self.diagnostics.push(
                Diagnostic::error(
                    "E0202",
                    format!(
                        "illegal memory tier for compute op `{op_name}`: expected `REG`, found `{}`",
                        expr.ty.tier
                    ),
                    expr.span,
                )
                .with_label(
                    expr.span,
                    format!(
                        "operand resides in `{}` (compute ops require `REG`)",
                        expr.ty.tier
                    ),
                )
                .with_help(hint),
            );
            return false;
        }
        true
    }

    pub(crate) fn require_compute_dtype(&mut self, op_name: &str, expr: &TypedExpr) -> bool {
        if !expr.ty.dtype.is_compute_capable() {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0204",
                    format!(
                        "element type `{}` cannot be used directly in compute op `{op_name}`",
                        expr.ty.dtype
                    ),
                    expr.span,
                )
                .with_label(
                    expr.span,
                    format!(
                        "`{}` is a packed storage type in Phase 0; `{op_name}` requires `f32` or `bf16`",
                        expr.ty.dtype
                    ),
                )
                .with_help("unpack in registers first via `unpack<f32>(x)` or `unpack<bf16>(x)`"),
            );
            return false;
        }
        true
    }

    pub(crate) fn check_matmul_operands(
        &mut self,
        lhs: TypedExpr,
        rhs: TypedExpr,
        span: Span,
    ) -> Option<TypedExpr> {
        let mut ok = true;
        ok &= self.require_reg("matmul", &lhs);
        ok &= self.require_reg("matmul", &rhs);
        ok &= self.require_compute_dtype("matmul", &lhs);
        ok &= self.require_compute_dtype("matmul", &rhs);

        if lhs.ty.dtype != rhs.ty.dtype
            && lhs.ty.dtype.is_compute_capable()
            && rhs.ty.dtype.is_compute_capable()
        {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0203",
                    format!(
                        "dtype mismatch in `matmul`: lhs is `{}`, rhs is `{}`",
                        lhs.ty.dtype, rhs.ty.dtype
                    ),
                    span,
                )
                .with_label(lhs.span, format!("dtype `{}`", lhs.ty.dtype))
                .with_secondary_label(rhs.span, format!("dtype `{}`", rhs.ty.dtype))
                .with_help(format!(
                    "cast one operand in `REG` so both match, e.g. `cast<{}>(...)`",
                    lhs.ty.dtype
                )),
            );
            ok = false;
        }

        if lhs.ty.shape.rank() != 2 {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "`matmul` requires rank-2 lhs `[M, K]`, found shape `{}`",
                        lhs.ty.shape.format_with(self.dim_params)
                    ),
                    lhs.span,
                )
                .with_label(
                    lhs.span,
                    format!("rank {} (expected 2)", lhs.ty.shape.rank()),
                )
                .with_help("pass a 2D matrix `[M, K]` as the left operand of `matmul`"),
            );
            ok = false;
        }
        if rhs.ty.shape.rank() != 2 {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "`matmul` requires rank-2 rhs `[K, N]`, found shape `{}`",
                        rhs.ty.shape.format_with(self.dim_params)
                    ),
                    rhs.span,
                )
                .with_label(
                    rhs.span,
                    format!("rank {} (expected 2)", rhs.ty.shape.rank()),
                )
                .with_help("pass a 2D matrix `[K, N]` as the right operand of `matmul`"),
            );
            ok = false;
        }
        if !ok {
            return None;
        }

        let m = lhs.ty.shape.dims()[0].clone();
        let k_lhs = &lhs.ty.shape.dims()[1];
        let k_rhs = &rhs.ty.shape.dims()[0];
        let n = rhs.ty.shape.dims()[1].clone();

        if k_lhs != k_rhs {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "shape mismatch in `matmul`: inner dimensions `{}` and `{}` do not match",
                        k_lhs.format_with(self.dim_params),
                        k_rhs.format_with(self.dim_params)
                    ),
                    span,
                )
                .with_label(
                    lhs.span,
                    format!(
                        "lhs has shape `{}` (inner dim `{}`)",
                        lhs.ty.shape.format_with(self.dim_params),
                        k_lhs.format_with(self.dim_params)
                    ),
                )
                .with_secondary_label(
                    rhs.span,
                    format!(
                        "rhs has shape `{}` (expected leading dim `{}`)",
                        rhs.ty.shape.format_with(self.dim_params),
                        k_lhs.format_with(self.dim_params)
                    ),
                )
                .with_help("transpose rhs with `transpose(rhs)` or align inner matrix dimensions"),
            );
            return None;
        }

        let out_ty = TensorType::new(lhs.ty.dtype, Shape::new(vec![m, n]), MemoryTier::Reg);
        Some(TypedExpr {
            kind: TypedExprKind::MatMul {
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            },
            ty: out_ty,
            span,
        })
    }

    pub(crate) fn check_binary_operands(
        &mut self,
        op_name: &str,
        op: TypedBinaryOp,
        lhs: TypedExpr,
        rhs: TypedExpr,
        span: Span,
    ) -> Option<TypedExpr> {
        let mut ok = true;
        ok &= self.require_reg(op_name, &lhs);
        ok &= self.require_reg(op_name, &rhs);
        ok &= self.require_compute_dtype(op_name, &lhs);
        ok &= self.require_compute_dtype(op_name, &rhs);

        if lhs.ty.dtype != rhs.ty.dtype
            && lhs.ty.dtype.is_compute_capable()
            && rhs.ty.dtype.is_compute_capable()
        {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0203",
                    format!(
                        "dtype mismatch in `{op_name}`: lhs is `{}`, rhs is `{}`",
                        lhs.ty.dtype, rhs.ty.dtype
                    ),
                    span,
                )
                .with_label(lhs.span, format!("dtype `{}`", lhs.ty.dtype))
                .with_secondary_label(rhs.span, format!("dtype `{}`", rhs.ty.dtype))
                .with_help(format!(
                    "convert operands to a common dtype with `cast<{}>(...)`",
                    lhs.ty.dtype
                )),
            );
            ok = false;
        }
        if lhs.ty.shape != rhs.ty.shape {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "shape mismatch in `{op_name}`: expected `{}`, found `{}`",
                        lhs.ty.shape.format_with(self.dim_params),
                        rhs.ty.shape.format_with(self.dim_params)
                    ),
                    rhs.span,
                )
                .with_label(
                    rhs.span,
                    format!(
                        "has shape `{}`, expected `{}`",
                        rhs.ty.shape.format_with(self.dim_params),
                        lhs.ty.shape.format_with(self.dim_params)
                    ),
                )
                .with_secondary_label(
                    lhs.span,
                    format!("lhs shape `{}`", lhs.ty.shape.format_with(self.dim_params)),
                )
                .with_help(
                    "Phase 0 elementwise ops require exact shape equality (no implicit broadcasting)",
                ),
            );
            ok = false;
        }
        if !ok {
            return None;
        }
        let out_ty = lhs.ty.clone();
        Some(TypedExpr {
            kind: TypedExprKind::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            },
            ty: out_ty,
            span,
        })
    }

    fn check_binary_builtin(
        &mut self,
        op_name: &str,
        op: TypedBinaryOp,
        type_args: &[Spanned<DTypeSyntax>],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_type_args(op_name, type_args);
        self.check_arity(op_name, 2, args, call_span)?;
        let lhs = self.check_expr(&args[0])?;
        let rhs = self.check_expr(&args[1])?;
        self.check_binary_operands(op_name, op, lhs, rhs, call_span)
    }

    pub(crate) fn check_unary_operand(
        &mut self,
        op_name: &str,
        op: TypedUnaryOp,
        input: TypedExpr,
        span: Span,
    ) -> Option<TypedExpr> {
        let mut ok = true;
        ok &= self.require_reg(op_name, &input);
        ok &= self.require_compute_dtype(op_name, &input);
        if !ok {
            return None;
        }
        let out_ty = input.ty.clone();
        Some(TypedExpr {
            kind: TypedExprKind::Unary {
                op,
                input: Box::new(input),
            },
            ty: out_ty,
            span,
        })
    }

    fn check_unary_builtin(
        &mut self,
        op_name: &str,
        op: TypedUnaryOp,
        type_args: &[Spanned<DTypeSyntax>],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_type_args(op_name, type_args);
        self.check_arity(op_name, 1, args, call_span)?;
        let input = self.check_expr(&args[0])?;
        self.check_unary_operand(op_name, op, input, call_span)
    }

    fn check_transpose(
        &mut self,
        type_args: &[Spanned<DTypeSyntax>],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_type_args("transpose", type_args);
        self.check_arity("transpose", 1, args, call_span)?;
        let input = self.check_expr(&args[0])?;
        if !self.require_reg("transpose", &input) {
            return None;
        }
        if input.ty.shape.rank() != 2 {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "`transpose` requires rank-2 tensor `[M, N]`, found `{}`",
                        input.ty.shape.format_with(self.dim_params)
                    ),
                    input.span,
                )
                .with_label(
                    input.span,
                    format!("rank {} (expected 2)", input.ty.shape.rank()),
                )
                .with_help("`transpose` only operates on 2D matrices in Phase 0"),
            );
            return None;
        }
        let d0 = input.ty.shape.dims()[0].clone();
        let d1 = input.ty.shape.dims()[1].clone();
        let out_ty = TensorType::new(input.ty.dtype, Shape::new(vec![d1, d0]), MemoryTier::Reg);
        Some(TypedExpr {
            kind: TypedExprKind::Transpose {
                input: Box::new(input),
            },
            ty: out_ty,
            span: call_span,
        })
    }
}
