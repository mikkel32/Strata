use strata_syntax::ast::{BinaryAstOp, Expr, ExprKind, TypeExpr, UnaryAstOp};
use strata_syntax::{Diagnostic, Span, Spanned};

use crate::check::{FnChecker, lower_type_expr};
use crate::dtype::{Bf16, DType, PackedT158};
use crate::ty::{
    TensorType, TypedBinaryOp, TypedConstData, TypedExpr, TypedExprKind, TypedUnaryOp,
};

impl<'a> FnChecker<'a> {
    pub(crate) fn check_expected_type(
        &mut self,
        expected: &TensorType,
        actual: &TensorType,
        actual_span: Span,
        expected_span: Span,
        context: &str,
    ) {
        if actual.tier != expected.tier {
            let hint = actual.tier.move_hint(expected.tier);
            self.diagnostics.push(
                Diagnostic::error(
                    "E0202",
                    format!(
                        "memory tier mismatch in {context}: expected `{}`, found `{}`",
                        expected.tier, actual.tier
                    ),
                    actual_span,
                )
                .with_label(
                    actual_span,
                    format!(
                        "expression has tier `{}` (full type `{}`)",
                        actual.tier,
                        actual.format_with(self.dim_params)
                    ),
                )
                .with_secondary_label(
                    expected_span,
                    format!("expected tier `{}` here", expected.tier),
                )
                .with_help(hint),
            );
        }
        if actual.dtype != expected.dtype {
            let hint = dtype_conversion_hint(actual.dtype, expected.dtype);
            self.diagnostics.push(
                Diagnostic::error(
                    "E0203",
                    format!(
                        "dtype mismatch in {context}: expected `{}`, found `{}`",
                        expected.dtype, actual.dtype
                    ),
                    actual_span,
                )
                .with_label(
                    actual_span,
                    format!("expected `{}`, found `{}`", expected.dtype, actual.dtype),
                )
                .with_secondary_label(
                    expected_span,
                    format!("expected dtype `{}` here", expected.dtype),
                )
                .with_help(hint),
            );
        }
        if actual.shape != expected.shape {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "shape mismatch in {context}: expected `{}`, found `{}`",
                        expected.shape.format_with(self.dim_params),
                        actual.shape.format_with(self.dim_params)
                    ),
                    actual_span,
                )
                .with_label(
                    actual_span,
                    format!(
                        "has shape `{}`, expected `{}`",
                        actual.shape.format_with(self.dim_params),
                        expected.shape.format_with(self.dim_params)
                    ),
                )
                .with_secondary_label(
                    expected_span,
                    format!(
                        "expected shape `{}` here",
                        expected.shape.format_with(self.dim_params)
                    ),
                )
                .with_help("update the type annotation or adjust the producing operation's shapes"),
            );
        }
    }

    pub(crate) fn check_expr(&mut self, expr: &Expr) -> Option<TypedExpr> {
        match &expr.kind {
            ExprKind::Ident(name) => {
                if let Some(ty) = self.locals.get(name).cloned() {
                    Some(TypedExpr {
                        kind: TypedExprKind::Var(name.clone()),
                        ty,
                        span: expr.span,
                    })
                } else {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0205",
                            format!("undefined variable `{name}`"),
                            expr.span,
                        )
                        .with_label(expr.span, "not found in scope")
                        .with_help(
                            "bind this variable with `let` or declare it as a function parameter",
                        ),
                    );
                    None
                }
            }
            ExprKind::Number(_) => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0203",
                        "bare scalar literal cannot be used directly as a Tensor value",
                        expr.span,
                    )
                    .with_label(expr.span, "expected a `Tensor<DType, [Dims...], Tier>`")
                    .with_help(
                        "construct a tensor via `fill<f32, [M, N], REG>(val)` or `tensor<f32, [1], REG>([val])`",
                    ),
                );
                None
            }
            ExprKind::Unary { op, operand } => {
                let inner = self.check_expr(operand)?;
                match op {
                    UnaryAstOp::Neg => {
                        self.check_unary_operand("neg", TypedUnaryOp::Neg, inner, expr.span)
                    }
                }
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.check_expr(lhs)?;
                let r = self.check_expr(rhs)?;
                match op {
                    BinaryAstOp::Add => {
                        self.check_binary_operands("add", TypedBinaryOp::Add, l, r, expr.span)
                    }
                    BinaryAstOp::Sub => {
                        self.check_binary_operands("sub", TypedBinaryOp::Sub, l, r, expr.span)
                    }
                    BinaryAstOp::Mul => {
                        self.check_binary_operands("mul", TypedBinaryOp::Mul, l, r, expr.span)
                    }
                    BinaryAstOp::MatMul => self.check_matmul_operands(l, r, expr.span),
                }
            }
            ExprKind::Call {
                callee,
                type_args,
                args,
            } => self.check_call(callee, type_args, args, expr.span),
            ExprKind::TensorLit { ty, values } => self.check_tensor_lit(ty, values, expr.span),
            ExprKind::Fill { ty, value } => self.check_fill_expr(ty, value, expr.span),
        }
    }

    fn check_tensor_lit(
        &mut self,
        ty_expr: &TypeExpr,
        values: &[Spanned<f64>],
        span: Span,
    ) -> Option<TypedExpr> {
        let ty = lower_type_expr(ty_expr, &self.dim_map, self.diagnostics)?;
        let Some(expected_len) = ty.shape.concrete_num_elements() else {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0207",
                    format!(
                        "`tensor<...>` literal requires a concrete shape, found `{}`",
                        ty.shape.format_with(self.dim_params)
                    ),
                    ty_expr.shape.span,
                )
                .with_label(
                    ty_expr.shape.span,
                    "symbolic dimensions cannot be used in constant tensor literals",
                )
                .with_help(
                    "use constant integer dimensions or use `fill<DType, [M, N], Tier>(val)`",
                ),
            );
            return None;
        };

        if values.len() as u64 != expected_len {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0207",
                    format!(
                        "tensor literal element count mismatch: shape `{}` requires {expected_len} element(s), found {}",
                        ty.shape.format_with(self.dim_params),
                        values.len()
                    ),
                    span,
                )
                .with_label(
                    span,
                    format!("expected {expected_len} element(s), got {}", values.len()),
                )
                .with_help(
                    "provide exactly one numeric element per tensor entry in row-major order",
                ),
            );
            return None;
        }

        let data = match ty.dtype {
            DType::F32 => {
                let mut out = Vec::with_capacity(values.len());
                for v in values {
                    let f = v.node as f32;
                    if !f.is_finite() {
                        self.diagnostics.push(
                            Diagnostic::error("E0207", "literal overflows `f32` range", v.span)
                                .with_label(v.span, "non-finite when converted to `f32`")
                                .with_help("use a finite `f32` value"),
                        );
                        return None;
                    }
                    out.push(f);
                }
                TypedConstData::F32(out)
            }
            DType::Bf16 => {
                let mut out = Vec::with_capacity(values.len());
                for v in values {
                    let b = Bf16::from_f32(v.node as f32);
                    if !b.is_finite() {
                        self.diagnostics.push(
                            Diagnostic::error("E0207", "literal overflows `bf16` range", v.span)
                                .with_label(v.span, "non-finite when converted to `bf16`")
                                .with_help("use a finite `bf16` value"),
                        );
                        return None;
                    }
                    out.push(b);
                }
                TypedConstData::Bf16(out)
            }
            DType::T1_58 => {
                let raw: Vec<f64> = values.iter().map(|v| v.node).collect();
                match PackedT158::from_floats_exact(&raw) {
                    Ok(packed) => TypedConstData::T1_58(packed),
                    Err(err) => {
                        let bad_span = values
                            .iter()
                            .find(|v| v.node != -1.0 && v.node != 0.0 && v.node != 1.0)
                            .map_or(span, |v| v.span);
                        self.diagnostics.push(
                            Diagnostic::error("E0207", err.to_string(), bad_span)
                                .with_label(
                                    bad_span,
                                    "only `-1`, `0`, or `1` are valid `t1.58` trits",
                                )
                                .with_help("use ternary values `-1`, `0`, `1` in `t1.58` literals"),
                        );
                        return None;
                    }
                }
            }
        };

        Some(TypedExpr {
            kind: TypedExprKind::ConstTensor(data),
            ty,
            span,
        })
    }

    fn check_fill_expr(
        &mut self,
        ty_expr: &TypeExpr,
        value: &Spanned<f64>,
        span: Span,
    ) -> Option<TypedExpr> {
        let ty = lower_type_expr(ty_expr, &self.dim_map, self.diagnostics)?;
        if !value.node.is_finite() {
            self.diagnostics.push(
                Diagnostic::error("E0207", "`fill` scalar must be finite", value.span)
                    .with_label(value.span, "non-finite fill value")
                    .with_help("provide a finite numeric constant"),
            );
            return None;
        }
        if ty.dtype == DType::T1_58 && value.node != -1.0 && value.node != 0.0 && value.node != 1.0
        {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0207",
                    format!("invalid `t1.58` fill value `{}`", value.node),
                    value.span,
                )
                .with_label(value.span, "expected `-1`, `0`, or `1`")
                .with_help("`t1.58` tensors only represent ternary values in `{-1, 0, +1}`"),
            );
            return None;
        }
        Some(TypedExpr {
            kind: TypedExprKind::Fill(value.node),
            ty,
            span,
        })
    }
}

/// Exhaustive conversion fix hint covering every `DType` pair.
fn dtype_conversion_hint(actual: DType, expected: DType) -> String {
    match (actual, expected) {
        (DType::T1_58, DType::F32 | DType::Bf16) => {
            format!("unpack in registers first via `unpack<{expected}>(...)`")
        }
        (DType::F32 | DType::Bf16, DType::T1_58) => {
            "quantize and pack in registers via `pack_t158(...)`".to_owned()
        }
        (DType::F32, DType::Bf16) | (DType::Bf16, DType::F32) => {
            format!("convert element type in registers via `cast<{expected}>(...)`")
        }
        (DType::F32, DType::F32) | (DType::Bf16, DType::Bf16) | (DType::T1_58, DType::T1_58) => {
            "element types already match".to_owned()
        }
    }
}
