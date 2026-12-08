use strata_syntax::ast::{
    BinaryAstOp, Block, DimAst, Expr, ExprKind, LoopInit, Stmt, TensorTypeExpr, UnaryAstOp,
};
use strata_syntax::{Diagnostic, Span, Spanned};

use crate::check::{FnChecker, lower_dim_ast, lower_tensor_type_expr};
use crate::dtype::{Bf16, DType};
use crate::shape::DimExpr;
use crate::subbyte::{PackedFp4, PackedT158, PackedU2};
use crate::ty::{
    TensorType, TypedBinaryOp, TypedConstData, TypedExpr, TypedExprKind, TypedUnaryOp, ValueType,
};

impl<'a> FnChecker<'a> {
    pub(crate) fn check_expected_value_type(
        &mut self,
        expected: &ValueType,
        actual: &ValueType,
        actual_span: Span,
        expected_span: Span,
        context: &str,
    ) {
        match (expected, actual) {
            (ValueType::Tensor(exp), ValueType::Tensor(act)) => {
                self.check_expected_tensor_type(exp, act, actual_span, expected_span, context);
            }
            (ValueType::Jagged(exp), ValueType::Jagged(act)) => {
                if !act.matches_annotation(exp) {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0201",
                            format!(
                                "jagged type mismatch in {context}: expected `{}`, found `{}`",
                                exp.format_with(self.dim_params),
                                act.format_with(self.dim_params)
                            ),
                            actual_span,
                        )
                        .with_label(actual_span, "jagged shape/dtype/top_k/tier mismatch")
                        .with_secondary_label(expected_span, "expected jagged type here")
                        .with_help("align `Jagged<DType, [E, *, D], top_k: K, Tier>`"),
                    );
                }
            }
            (ValueType::Tuple(exp), ValueType::Tuple(act)) => {
                if exp.len() != act.len() {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0206",
                            format!(
                                "tuple length mismatch in {context}: expected {} elements, found {}",
                                exp.len(),
                                act.len()
                            ),
                            actual_span,
                        )
                        .with_label(actual_span, format!("found {}-tuple", act.len()))
                        .with_secondary_label(expected_span, format!("expected {}-tuple", exp.len()))
                        .with_help("match the number of tuple elements"),
                    );
                    return;
                }
                for (idx, (e, a)) in exp.iter().zip(act).enumerate() {
                    self.check_expected_tensor_type(
                        e,
                        a,
                        actual_span,
                        expected_span,
                        &format!("{context} element {idx}"),
                    );
                }
            }
            _ => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0203",
                        format!(
                            "type mismatch in {context}: expected `{}`, found `{}`",
                            expected.format_with(self.dim_params),
                            actual.format_with(self.dim_params)
                        ),
                        actual_span,
                    )
                    .with_label(actual_span, "tensor vs. tuple mismatch")
                    .with_secondary_label(expected_span, "expected type declared here")
                    .with_help("return or bind matching tensor/tuple structure"),
                );
            }
        }
    }

    pub(crate) fn check_expected_tensor_type(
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

    pub(crate) fn require_tensor_expr(
        &mut self,
        expr: &Expr,
        op_name: &str,
    ) -> Option<(TypedExpr, TensorType)> {
        let typed = self.check_expr(expr)?;
        match &typed.ty {
            ValueType::Tensor(t) => Some((typed.clone(), t.clone())),
            ValueType::Jagged(_) => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0203",
                        format!(
                            "`{op_name}` expects a dense Tensor, found `{}`",
                            typed.ty.format_with(self.dim_params)
                        ),
                        typed.span,
                    )
                    .with_label(typed.span, "expected a dense `Tensor<...>`")
                    .with_help("use `grouped_matmul` or `jagged_scatter_add` on `Jagged` tensors"),
                );
                None
            }
            ValueType::Tuple(_) => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0203",
                        format!(
                            "`{op_name}` expects a single Tensor, found tuple `{}`",
                            typed.ty.format_with(self.dim_params)
                        ),
                        typed.span,
                    )
                    .with_label(typed.span, "expected a Tensor value")
                    .with_help("destructure the tuple first via `let (a, b) = ...;`"),
                );
                None
            }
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
            ExprKind::Int(_) | ExprKind::Float(_) => {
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
            ExprKind::Tuple(elems) => {
                let mut typed_elems = Vec::with_capacity(elems.len());
                let mut elem_tys = Vec::with_capacity(elems.len());
                for elem in elems {
                    let (te, tt) = self.require_tensor_expr(elem, "tuple")?;
                    typed_elems.push(te);
                    elem_tys.push(tt);
                }
                Some(TypedExpr {
                    kind: TypedExprKind::Tuple(typed_elems),
                    ty: ValueType::Tuple(elem_tys),
                    span: expr.span,
                })
            }
            ExprKind::Unary { op, operand } => {
                let inner = self.check_expr(operand)?;
                match op {
                    UnaryAstOp::Neg => {
                        self.check_unary_value("neg", TypedUnaryOp::Neg, inner, expr.span)
                    }
                }
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let op_name = match op {
                    BinaryAstOp::Add => "add",
                    BinaryAstOp::Sub => "sub",
                    BinaryAstOp::Mul => "mul",
                    BinaryAstOp::Div => "div",
                    BinaryAstOp::MatMul => "matmul",
                };
                match op {
                    BinaryAstOp::MatMul => {
                        let (l, lty) = self.require_tensor_expr(lhs, op_name)?;
                        let (r, rty) = self.require_tensor_expr(rhs, op_name)?;
                        self.check_matmul_operands(l, &lty, r, &rty, expr.span)
                    }
                    BinaryAstOp::Add => {
                        let l = self.check_expr(lhs)?;
                        let r = self.check_expr(rhs)?;
                        self.check_binary_values("add", TypedBinaryOp::Add, l, r, expr.span)
                    }
                    BinaryAstOp::Sub => {
                        let l = self.check_expr(lhs)?;
                        let r = self.check_expr(rhs)?;
                        self.check_binary_values("sub", TypedBinaryOp::Sub, l, r, expr.span)
                    }
                    BinaryAstOp::Mul => {
                        let l = self.check_expr(lhs)?;
                        let r = self.check_expr(rhs)?;
                        self.check_binary_values("mul", TypedBinaryOp::Mul, l, r, expr.span)
                    }
                    BinaryAstOp::Div => {
                        let l = self.check_expr(lhs)?;
                        let r = self.check_expr(rhs)?;
                        self.check_binary_values("div", TypedBinaryOp::Div, l, r, expr.span)
                    }
                }
            }
            ExprKind::Call {
                callee,
                generic_args,
                args,
            } => self.check_call(callee, generic_args, args, expr.span),
            ExprKind::TensorLit { ty, values } => self.check_tensor_lit(ty, values, expr.span),
            ExprKind::Fill { ty, value } => self.check_fill_expr(ty, value, expr.span),
            ExprKind::ForLoop {
                iv,
                start,
                end,
                step,
                inits,
                body,
            } => self.check_for_loop(iv, start, end, step.as_ref(), inits, body, expr.span),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_for_loop(
        &mut self,
        iv: &Spanned<String>,
        start_ast: &DimAst,
        end_ast: &DimAst,
        step_ast: Option<&DimAst>,
        inits: &[LoopInit],
        body: &Block,
        span: Span,
    ) -> Option<TypedExpr> {
        let start = lower_dim_ast(start_ast, &self.dim_map, self.diagnostics)?;
        let end = lower_dim_ast(end_ast, &self.dim_map, self.diagnostics)?;
        let step = if let Some(s) = step_ast {
            lower_dim_ast(s, &self.dim_map, self.diagnostics)?
        } else {
            DimExpr::constant(1)
        };

        if step.as_const() == Some(0) {
            self.diagnostics.push(
                Diagnostic::error("E0207", "`for` loop step must be strictly positive", span)
                    .with_label(span, "step `0` causes an infinite loop")
                    .with_help("use `step >= 1`"),
            );
            return None;
        }
        if let (Some(s), Some(e)) = (start.as_const(), end.as_const())
            && e < s
        {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0207",
                    format!("`for` loop end ({e}) must be >= start ({s})"),
                    span,
                )
                .with_label(span, "invalid loop range")
                .with_help("ensure `start <= end`"),
            );
            return None;
        }

        let mut typed_inits = Vec::with_capacity(inits.len());
        let mut carried_tys = Vec::with_capacity(inits.len());
        for init in inits {
            let (val, ty) = self.require_tensor_expr(&init.value, "for init")?;
            typed_inits.push((init.name.node.clone(), val));
            carried_tys.push(ty);
        }

        // Scope loop variables and carried state inside the loop body.
        let saved_locals = self.locals.clone();
        let saved_loop_vars = self.loop_vars.clone();
        self.loop_vars.insert(iv.node.clone());
        for ((name, _), ty) in typed_inits.iter().zip(&carried_tys) {
            self.locals
                .insert(name.clone(), ValueType::Tensor(ty.clone()));
        }

        let mut body_stmts = Vec::new();
        let mut yielded: Option<TypedExpr> = None;
        for stmt in &body.stmts {
            if yielded.is_some() {
                let s_span = match stmt {
                    Stmt::Let { span, .. }
                    | Stmt::Return { span, .. }
                    | Stmt::Yield { span, .. }
                    | Stmt::StaticAssert { span, .. } => *span,
                };
                self.diagnostics.push(
                    Diagnostic::error("E0208", "unreachable statement after `yield`", s_span)
                        .with_label(
                            s_span,
                            "`yield` must be the final statement of a `for` loop",
                        )
                        .with_help("remove statements following `yield`"),
                );
                continue;
            }
            match stmt {
                Stmt::Let {
                    pattern,
                    ty,
                    value,
                    span: s_span,
                } => {
                    if let Some(ts) = self.check_let_stmt(pattern, ty.as_ref(), value, *s_span) {
                        body_stmts.push(ts);
                    }
                }
                Stmt::Yield { value, .. } => {
                    yielded = self.check_expr(value);
                }
                Stmt::Return { span: r_span, .. } => {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0208",
                            "`return` is not permitted inside a `for` loop body",
                            *r_span,
                        )
                        .with_label(*r_span, "use `yield` to pass updated loop-carried tensors")
                        .with_help("replace `return` with `yield` and return after the loop"),
                    );
                }
                Stmt::StaticAssert {
                    lhs,
                    modulus,
                    op,
                    rhs,
                    message,
                    span: s_span,
                } => {
                    self.check_static_assert(
                        lhs,
                        modulus.as_ref(),
                        *op,
                        rhs,
                        &message.node,
                        *s_span,
                    );
                }
            }
        }

        self.locals = saved_locals;
        self.loop_vars = saved_loop_vars;

        let Some(yield_expr) = yielded else {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0208",
                    "`for` loop body is missing a `yield` statement",
                    body.span,
                )
                .with_label(body.span, "expected `yield ...;` at end of loop body")
                .with_help("yield the next iteration's loop-carried tensor(s)"),
            );
            return None;
        };

        let result_ty = if carried_tys.len() == 1 {
            ValueType::Tensor(carried_tys[0].clone())
        } else {
            ValueType::Tuple(carried_tys)
        };

        self.check_expected_value_type(
            &result_ty,
            &yield_expr.ty,
            yield_expr.span,
            span,
            "`for` loop `yield`",
        );

        let yield_values = match yield_expr.kind {
            TypedExprKind::Tuple(elems) => elems,
            _ => vec![yield_expr],
        };

        Some(TypedExpr {
            kind: TypedExprKind::ForLoop {
                iv: iv.node.clone(),
                start,
                end,
                step,
                inits: typed_inits,
                body_stmts,
                yield_values,
            },
            ty: result_ty,
            span,
        })
    }

    fn check_tensor_lit(
        &mut self,
        ty_expr: &TensorTypeExpr,
        values: &[Spanned<f64>],
        span: Span,
    ) -> Option<TypedExpr> {
        let ty = lower_tensor_type_expr(ty_expr, &self.dim_map, self.diagnostics)?;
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
            DType::Fp8E4m3 => {
                let mut out = Vec::with_capacity(values.len());
                for v in values {
                    let f = v.node as f32;
                    if !f.is_finite() {
                        self.diagnostics.push(
                            Diagnostic::error("E0207", "non-finite `fp8_e4m3` literal", v.span)
                                .with_label(v.span, "must be finite")
                                .with_help("use a finite `fp8_e4m3` value"),
                        );
                        return None;
                    }
                    out.push(crate::fp8::Fp8E4m3::from_f32(f));
                }
                TypedConstData::Fp8E4m3(out)
            }
            DType::Fp8E5m2 => {
                let mut out = Vec::with_capacity(values.len());
                for v in values {
                    let f = v.node as f32;
                    if !f.is_finite() {
                        self.diagnostics.push(
                            Diagnostic::error("E0207", "non-finite `fp8_e5m2` literal", v.span)
                                .with_label(v.span, "must be finite")
                                .with_help("use a finite `fp8_e5m2` value"),
                        );
                        return None;
                    }
                    out.push(crate::fp8::Fp8E5m2::from_f32(f));
                }
                TypedConstData::Fp8E5m2(out)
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
            DType::U2 => {
                let mut vals = Vec::with_capacity(values.len());
                for v in values {
                    if !v.node.is_finite() || v.node.fract() != 0.0 || v.node < 0.0 || v.node > 3.0
                    {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "E0207",
                                format!("invalid `u2` literal `{}`", v.node),
                                v.span,
                            )
                            .with_label(v.span, "must be integer `0`, `1`, `2`, or `3`")
                            .with_help("use unsigned 2-bit integers `0..=3` in `u2` literals"),
                        );
                        return None;
                    }
                    vals.push(v.node as u8);
                }
                match PackedU2::pack(&vals) {
                    Ok(packed) => TypedConstData::U2(packed),
                    Err(err) => {
                        self.diagnostics
                            .push(Diagnostic::error("E0207", err.to_string(), span));
                        return None;
                    }
                }
            }
            DType::Fp4 => {
                let mut raw = Vec::with_capacity(values.len());
                for v in values {
                    let f = v.node as f32;
                    if !f.is_finite() {
                        self.diagnostics.push(
                            Diagnostic::error("E0207", "non-finite `fp4` literal", v.span)
                                .with_label(v.span, "must be finite")
                                .with_help("use finite numeric values in `fp4` literals"),
                        );
                        return None;
                    }
                    raw.push(f);
                }
                match PackedFp4::quantize_f32(&raw) {
                    Ok(packed) => TypedConstData::Fp4(packed),
                    Err(err) => {
                        self.diagnostics
                            .push(Diagnostic::error("E0207", err.to_string(), span));
                        return None;
                    }
                }
            }
            DType::I32 => {
                let mut out = Vec::with_capacity(values.len());
                for v in values {
                    if !v.node.is_finite()
                        || v.node.fract() != 0.0
                        || v.node < f64::from(i32::MIN)
                        || v.node > f64::from(i32::MAX)
                    {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "E0207",
                                format!("invalid `i32` literal `{}`", v.node),
                                v.span,
                            )
                            .with_label(v.span, "must be a whole 32-bit signed integer")
                            .with_help(
                                "use integer literals such as `0`, `1`, `2` in `i32` tensors",
                            ),
                        );
                        return None;
                    }
                    out.push(v.node as i32);
                }
                TypedConstData::I32(out)
            }
            DType::BitPlane { .. } => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0207",
                        "direct `bitplane` tensor literals are synthesized via `strata pack --bitplane` or `strata_opt::bitplane`",
                        span,
                    )
                    .with_label(span, "bit-plane weights are decomposed from `f32`/`bf16` weights")
                    .with_help("author weights in `f32`/`bf16` and run the BitPlane decomposition pass"),
                );
                return None;
            }
            DType::ProceduralWeight { .. } => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0207",
                        "direct `procedural_weight` literals are synthesized via `strata_opt::procedural`",
                        span,
                    )
                    .with_label(span, "procedural weights are synthesized on-the-fly from Kronecker + Low-Rank + MicroHash factors")
                    .with_help("author weights in `f32`/`bf16` and run `lower_procedural_weights`"),
                );
                return None;
            }
        };

        Some(TypedExpr {
            kind: TypedExprKind::ConstTensor(data),
            ty: ValueType::Tensor(ty),
            span,
        })
    }

    fn check_fill_expr(
        &mut self,
        ty_expr: &TensorTypeExpr,
        value: &Spanned<f64>,
        span: Span,
    ) -> Option<TypedExpr> {
        let ty = lower_tensor_type_expr(ty_expr, &self.dim_map, self.diagnostics)?;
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
        if ty.dtype == DType::U2
            && (value.node.fract() != 0.0 || value.node < 0.0 || value.node > 3.0)
        {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0207",
                    format!("invalid `u2` fill value `{}`", value.node),
                    value.span,
                )
                .with_label(value.span, "expected integer in `0..=3`")
                .with_help("`u2` tensors only represent values in `{0, 1, 2, 3}`"),
            );
            return None;
        }
        if ty.dtype == DType::I32 && value.node.fract() != 0.0 {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0207",
                    format!("invalid `i32` fill value `{}`", value.node),
                    value.span,
                )
                .with_label(value.span, "expected integer constant")
                .with_help("use a whole integer value for `i32` tensors"),
            );
            return None;
        }
        Some(TypedExpr {
            kind: TypedExprKind::Fill(value.node),
            ty: ValueType::Tensor(ty),
            span,
        })
    }
}

fn dtype_conversion_hint(actual: DType, expected: DType) -> String {
    match (actual, expected) {
        (
            DType::T1_58
            | DType::U2
            | DType::Fp4
            | DType::BitPlane { .. }
            | DType::ProceduralWeight { .. },
            DType::F32 | DType::Bf16 | DType::Fp8E4m3 | DType::Fp8E5m2,
        ) => {
            format!("unpack in registers first via `unpack<{expected}>(...)`")
        }
        (DType::F32 | DType::Bf16 | DType::Fp8E4m3 | DType::Fp8E5m2, DType::T1_58) => {
            "quantize and pack in registers via `pack_t158(...)`".to_owned()
        }
        (DType::F32 | DType::Bf16 | DType::Fp8E4m3 | DType::Fp8E5m2, DType::U2) => {
            "quantize and pack in registers via `pack_u2(...)`".to_owned()
        }
        (DType::F32 | DType::Bf16 | DType::Fp8E4m3 | DType::Fp8E5m2, DType::Fp4) => {
            "quantize and pack in registers via `pack_fp4(...)`".to_owned()
        }
        (DType::F32 | DType::Bf16 | DType::Fp8E4m3 | DType::Fp8E5m2, DType::BitPlane { .. }) => {
            "decompose weights into VRAM base + Host residual via `strata pack --bitplane`"
                .to_owned()
        }
        (
            DType::F32 | DType::Bf16 | DType::Fp8E4m3 | DType::Fp8E5m2,
            DType::ProceduralWeight { .. },
        ) => "factorize weights into procedural factors via `strata_opt::procedural`".to_owned(),
        (
            DType::T1_58,
            DType::U2 | DType::Fp4 | DType::BitPlane { .. } | DType::ProceduralWeight { .. },
        )
        | (
            DType::U2,
            DType::T1_58 | DType::Fp4 | DType::BitPlane { .. } | DType::ProceduralWeight { .. },
        )
        | (
            DType::Fp4,
            DType::T1_58 | DType::U2 | DType::BitPlane { .. } | DType::ProceduralWeight { .. },
        )
        | (
            DType::BitPlane { .. },
            DType::T1_58 | DType::U2 | DType::Fp4 | DType::ProceduralWeight { .. },
        )
        | (
            DType::ProceduralWeight { .. },
            DType::T1_58 | DType::U2 | DType::Fp4 | DType::BitPlane { .. },
        ) => {
            format!("unpack to `f32` first, then re-pack to `{expected}`")
        }
        (DType::F32, DType::Bf16 | DType::Fp8E4m3 | DType::Fp8E5m2)
        | (DType::Bf16, DType::F32 | DType::Fp8E4m3 | DType::Fp8E5m2)
        | (DType::Fp8E4m3, DType::F32 | DType::Bf16 | DType::Fp8E5m2)
        | (DType::Fp8E5m2, DType::F32 | DType::Bf16 | DType::Fp8E4m3) => {
            format!("convert element type in registers via `cast<{expected}>(...)`")
        }
        (
            DType::I32,
            DType::F32
            | DType::Bf16
            | DType::Fp8E4m3
            | DType::Fp8E5m2
            | DType::T1_58
            | DType::U2
            | DType::Fp4
            | DType::BitPlane { .. }
            | DType::ProceduralWeight { .. },
        )
        | (
            DType::F32
            | DType::Bf16
            | DType::Fp8E4m3
            | DType::Fp8E5m2
            | DType::T1_58
            | DType::U2
            | DType::Fp4
            | DType::BitPlane { .. }
            | DType::ProceduralWeight { .. },
            DType::I32,
        ) => "`i32` tensors are index-only tensors and cannot be cast to floating/sub-byte tensors"
            .to_owned(),
        (DType::F32, DType::F32)
        | (DType::Bf16, DType::Bf16)
        | (DType::Fp8E4m3, DType::Fp8E4m3)
        | (DType::Fp8E5m2, DType::Fp8E5m2)
        | (DType::T1_58, DType::T1_58)
        | (DType::U2, DType::U2)
        | (DType::Fp4, DType::Fp4)
        | (DType::I32, DType::I32)
        | (DType::BitPlane { .. }, DType::BitPlane { .. })
        | (DType::ProceduralWeight { .. }, DType::ProceduralWeight { .. }) => {
            "element types already match".to_owned()
        }
    }
}
