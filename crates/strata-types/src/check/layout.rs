use strata_syntax::ast::{BinaryAstOp, Expr, ExprKind, GenericArg};
use strata_syntax::{Diagnostic, Span};

use crate::check::{FnChecker, lower_shape_expr};
use crate::dtype::DType;
use crate::shape::{DimExpr, Shape};
use crate::tier::MemoryTier;
use crate::ty::{ReduceKind, SliceStart, TensorType, TypedExpr, TypedExprKind, ValueType};

impl<'a> FnChecker<'a> {
    pub(crate) fn expect_const_axis(
        &mut self,
        expr: &Expr,
        rank: usize,
        op_name: &str,
    ) -> Option<usize> {
        let ExprKind::Int(raw) = expr.kind else {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0207",
                    format!("`{op_name}` axis argument must be a compile-time integer literal"),
                    expr.span,
                )
                .with_label(expr.span, "expected non-negative integer axis")
                .with_help(format!("pass an integer axis in `0..{rank}`")),
            );
            return None;
        };
        let axis = usize::try_from(raw).ok()?;
        if axis >= rank {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!("axis {axis} out of bounds for rank-{rank} tensor in `{op_name}`"),
                    expr.span,
                )
                .with_label(expr.span, format!("valid axes are `0..{rank}`"))
                .with_help(format!("use an axis strictly less than {rank}")),
            );
            return None;
        }
        Some(axis)
    }

    fn expect_single_shape_arg(
        &mut self,
        op_name: &str,
        generic_args: &[GenericArg],
        call_span: Span,
    ) -> Option<(Shape, Span)> {
        if generic_args.len() != 1 {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0206",
                    format!(
                        "`{op_name}` requires exactly 1 `<[Shape]>` argument, found {}",
                        generic_args.len()
                    ),
                    call_span,
                )
                .with_label(call_span, "expected `<[D0, D1, ...]>`")
                .with_help(format!("write `{op_name}<[M, N]>(x)`")),
            );
            return None;
        }
        match &generic_args[0] {
            GenericArg::Shape(s) => {
                let shape = lower_shape_expr(s, &self.dim_map, self.diagnostics)?;
                Some((shape, s.span))
            }
            GenericArg::DType(d) => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0207",
                        format!("`{op_name}` expects a `[Shape]` generic argument, found dtype"),
                        d.span,
                    )
                    .with_label(d.span, "expected `[D0, ...]` shape")
                    .with_help(format!("write `{op_name}<[M, N]>(x)`")),
                );
                None
            }
        }
    }

    pub(crate) fn check_reduce(
        &mut self,
        kind: ReduceKind,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        let name = kind.mnemonic();
        self.reject_generic_args(name, generic_args);
        self.check_arity(name, 2, args, call_span)?;
        let (input, ity) = self.require_tensor_expr(&args[0], name)?;
        let mut ok = self.require_reg(name, &ity, input.span);
        ok &= self.require_compute_dtype(name, &ity, input.span);
        let axis = self.expect_const_axis(&args[1], ity.shape.rank(), name)?;
        if !ok {
            return None;
        }
        let out_shape = ity.shape.replace_dim(axis, DimExpr::constant(1))?;
        Some(TypedExpr {
            kind: TypedExprKind::Reduce {
                kind,
                input: Box::new(input),
                axis,
            },
            ty: ValueType::Tensor(ity.with_shape(out_shape)),
            span: call_span,
        })
    }

    pub(crate) fn check_broadcast(
        &mut self,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        let (target, shape_span) =
            self.expect_single_shape_arg("broadcast", generic_args, call_span)?;
        self.check_arity("broadcast", 1, args, call_span)?;
        let (input, ity) = self.require_tensor_expr(&args[0], "broadcast")?;
        if !self.require_reg("broadcast", &ity, input.span) {
            return None;
        }
        if ity.shape.rank() != target.rank() {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "`broadcast` preserves rank: input `{}` vs target `{}`",
                        ity.shape.format_with(self.dim_params),
                        target.format_with(self.dim_params)
                    ),
                    shape_span,
                )
                .with_label(shape_span, format!("expected rank {}", ity.shape.rank()))
                .with_help("use `reshape` first to add size-1 dimensions before broadcasting"),
            );
            return None;
        }
        for (idx, (src_d, dst_d)) in ity.shape.dims().iter().zip(target.dims()).enumerate() {
            if src_d != dst_d && src_d.as_const() != Some(1) {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0201",
                        format!(
                            "illegal `broadcast` along axis {idx}: dimension `{}` cannot expand to `{}`",
                            src_d.format_with(self.dim_params),
                            dst_d.format_with(self.dim_params)
                        ),
                        shape_span,
                    )
                    .with_label(shape_span, "only size-1 dimensions can be broadcast")
                    .with_help("broadcast only expands dimensions of size `1`"),
                );
                return None;
            }
        }
        let out_ty = ity.with_shape(target.clone());
        Some(TypedExpr {
            kind: TypedExprKind::Broadcast {
                input: Box::new(input),
                target,
            },
            ty: ValueType::Tensor(out_ty),
            span: call_span,
        })
    }

    pub(crate) fn check_reshape(
        &mut self,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        let (target, shape_span) =
            self.expect_single_shape_arg("reshape", generic_args, call_span)?;
        self.check_arity("reshape", 1, args, call_span)?;
        let (input, ity) = self.require_tensor_expr(&args[0], "reshape")?;
        if !self.require_reg("reshape", &ity, input.span) {
            return None;
        }
        let src_elems = ity.shape.total_elements_expr();
        let dst_elems = target.total_elements_expr();
        if src_elems != dst_elems {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "element count mismatch in `reshape`: `{}` ({}) vs `{}` ({})",
                        ity.shape.format_with(self.dim_params),
                        src_elems.format_with(self.dim_params),
                        target.format_with(self.dim_params),
                        dst_elems.format_with(self.dim_params)
                    ),
                    shape_span,
                )
                .with_label(
                    shape_span,
                    "product of dimensions must match input element count",
                )
                .with_help("ensure the target shape preserves total element count"),
            );
            return None;
        }
        let out_ty = ity.with_shape(target.clone());
        Some(TypedExpr {
            kind: TypedExprKind::Reshape {
                input: Box::new(input),
                target,
            },
            ty: ValueType::Tensor(out_ty),
            span: call_span,
        })
    }

    pub(crate) fn check_transpose(
        &mut self,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_generic_args("transpose", generic_args);
        if args.len() != 1 && args.len() != 3 {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0206",
                    format!(
                        "`transpose` expects 1 argument (2D) or 3 arguments `(x, dim0, dim1)`, found {}",
                        args.len()
                    ),
                    call_span,
                )
                .with_label(call_span, "invalid `transpose` arity")
                .with_help("write `transpose(x)` for 2D or `transpose(x, 1, 2)` for N-D"),
            );
            return None;
        }
        let (input, ity) = self.require_tensor_expr(&args[0], "transpose")?;
        if !self.require_reg("transpose", &ity, input.span) {
            return None;
        }
        let (dim0, dim1) = if args.len() == 1 {
            if ity.shape.rank() != 2 {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0201",
                        format!(
                            "1-arg `transpose` requires rank-2 tensor `[M, N]`, found `{}`",
                            ity.shape.format_with(self.dim_params)
                        ),
                        input.span,
                    )
                    .with_label(
                        input.span,
                        format!("rank {} (expected 2)", ity.shape.rank()),
                    )
                    .with_help("pass explicit axes `transpose(x, dim0, dim1)` for rank > 2"),
                );
                return None;
            }
            (0, 1)
        } else {
            let d0 = self.expect_const_axis(&args[1], ity.shape.rank(), "transpose")?;
            let d1 = self.expect_const_axis(&args[2], ity.shape.rank(), "transpose")?;
            if d0 == d1 {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0201",
                        format!("`transpose` axes must be distinct (both were {d0})"),
                        call_span,
                    )
                    .with_label(call_span, "cannot swap an axis with itself")
                    .with_help("specify two distinct axes `dim0 != dim1`"),
                );
                return None;
            }
            (d0, d1)
        };
        let out_shape = ity.shape.swap_dims(dim0, dim1)?;
        Some(TypedExpr {
            kind: TypedExprKind::Transpose {
                input: Box::new(input),
                dim0,
                dim1,
            },
            ty: ValueType::Tensor(ity.with_shape(out_shape)),
            span: call_span,
        })
    }

    pub(crate) fn check_slice(
        &mut self,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_generic_args("slice", generic_args);
        self.check_arity("slice", 4, args, call_span)?;
        let (input, ity) = self.require_tensor_expr(&args[0], "slice")?;
        if !self.require_reg("slice", &ity, input.span) {
            return None;
        }
        let axis = self.expect_const_axis(&args[1], ity.shape.rank(), "slice")?;
        let start = self.parse_slice_start(&args[2])?;
        let len = self.parse_slice_len(&args[3])?;
        if len.as_const() == Some(0) {
            self.diagnostics.push(
                Diagnostic::error("E0207", "`slice` length must be >= 1", args[3].span)
                    .with_label(args[3].span, "zero-length slice is illegal")
                    .with_help("specify a positive slice length"),
            );
            return None;
        }
        if let (SliceStart::Const(s), Some(l), Some(axis_len)) =
            (&start, len.as_const(), ity.shape.dims()[axis].as_const())
            && s.saturating_add(l) > axis_len
        {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "`slice` range [{s}..{}) exceeds axis {axis} size {axis_len}",
                        s + l
                    ),
                    call_span,
                )
                .with_label(call_span, format!("axis {axis} has length {axis_len}"))
                .with_help("reduce slice start or length to stay within tensor bounds"),
            );
            return None;
        }
        let out_shape = ity.shape.replace_dim(axis, len.clone())?;
        Some(TypedExpr {
            kind: TypedExprKind::Slice {
                input: Box::new(input),
                axis,
                start,
                len,
            },
            ty: ValueType::Tensor(ity.with_shape(out_shape)),
            span: call_span,
        })
    }

    fn parse_slice_start(&mut self, expr: &Expr) -> Option<SliceStart> {
        match &expr.kind {
            ExprKind::Int(v) => Some(SliceStart::Const(*v)),
            ExprKind::Ident(var) if self.loop_vars.contains(var) => Some(SliceStart::LoopVar {
                var: var.clone(),
                scale: 1,
                bias: 0,
            }),
            ExprKind::Ident(name) if self.dim_map.contains_key(name) => {
                Some(SliceStart::Dim(DimExpr::var(self.dim_map[name])))
            }
            ExprKind::Binary {
                op: BinaryAstOp::Mul,
                lhs,
                rhs,
            } => match (&lhs.kind, &rhs.kind) {
                (ExprKind::Ident(var), ExprKind::Int(s))
                | (ExprKind::Int(s), ExprKind::Ident(var))
                    if self.loop_vars.contains(var) =>
                {
                    Some(SliceStart::LoopVar {
                        var: var.clone(),
                        scale: *s,
                        bias: 0,
                    })
                }
                _ => self
                    .try_expr_as_dim(expr)
                    .map(SliceStart::Dim)
                    .or_else(|| self.reject_slice_start(expr.span)),
            },
            ExprKind::Binary {
                op: BinaryAstOp::Add,
                lhs,
                rhs,
            } => match (self.try_parse_loop_start(lhs), &rhs.kind) {
                (Some(SliceStart::LoopVar { var, scale, bias }), ExprKind::Int(extra)) => {
                    Some(SliceStart::LoopVar {
                        var,
                        scale,
                        bias: bias.saturating_add(*extra),
                    })
                }
                _ => self
                    .try_expr_as_dim(expr)
                    .map(SliceStart::Dim)
                    .or_else(|| self.reject_slice_start(expr.span)),
            },
            ExprKind::Binary {
                op: BinaryAstOp::Sub | BinaryAstOp::Div,
                ..
            } => self
                .try_expr_as_dim(expr)
                .map(SliceStart::Dim)
                .or_else(|| self.reject_slice_start(expr.span)),
            _ => self.reject_slice_start(expr.span),
        }
    }

    fn try_parse_loop_start(&self, expr: &Expr) -> Option<SliceStart> {
        match &expr.kind {
            ExprKind::Ident(var) if self.loop_vars.contains(var) => Some(SliceStart::LoopVar {
                var: var.clone(),
                scale: 1,
                bias: 0,
            }),
            ExprKind::Binary {
                op: BinaryAstOp::Mul,
                lhs,
                rhs,
            } => match (&lhs.kind, &rhs.kind) {
                (ExprKind::Ident(var), ExprKind::Int(s))
                | (ExprKind::Int(s), ExprKind::Ident(var))
                    if self.loop_vars.contains(var) =>
                {
                    Some(SliceStart::LoopVar {
                        var: var.clone(),
                        scale: *s,
                        bias: 0,
                    })
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn try_expr_as_dim(&self, expr: &Expr) -> Option<DimExpr> {
        match &expr.kind {
            ExprKind::Int(v) => Some(DimExpr::constant(*v)),
            ExprKind::Ident(name) => self.dim_map.get(name).copied().map(DimExpr::var),
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.try_expr_as_dim(lhs)?;
                let r = self.try_expr_as_dim(rhs)?;
                match op {
                    BinaryAstOp::Add => Some(DimExpr::sum(l, r)),
                    BinaryAstOp::Mul => Some(DimExpr::product(l, r)),
                    BinaryAstOp::Sub => DimExpr::checked_sub(l, r),
                    BinaryAstOp::Div => DimExpr::checked_div(l, r),
                    BinaryAstOp::MatMul => None,
                }
            }
            _ => None,
        }
    }

    fn reject_slice_start(&mut self, span: Span) -> Option<SliceStart> {
        self.diagnostics.push(
            Diagnostic::error(
                "E0207",
                "`slice` start offset must be a constant integer, dimension expression, or affine loop variable (`i`, `i * stride`)",
                span,
            )
            .with_label(span, "invalid slice offset expression")
            .with_help("use a constant integer like `0`, a dim expression like `D / 2`, or an enclosing `for` loop index"),
        );
        None
    }

    fn parse_slice_len(&mut self, expr: &Expr) -> Option<DimExpr> {
        if let Some(dim) = self.try_expr_as_dim(expr) {
            return Some(dim);
        }
        self.diagnostics.push(
            Diagnostic::error(
                "E0207",
                "`slice` length must be a compile-time integer or dimension expression",
                expr.span,
            )
            .with_label(
                expr.span,
                "expected positive constant or dimension expression",
            )
            .with_help("pass a static length such as `4`, `TILE`, or `D / 2`"),
        );
        None
    }

    pub(crate) fn check_concat(
        &mut self,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_generic_args("concat", generic_args);
        self.check_arity("concat", 3, args, call_span)?;
        let (lhs, lty) = self.require_tensor_expr(&args[0], "concat")?;
        let (rhs, rty) = self.require_tensor_expr(&args[1], "concat")?;
        let mut ok = self.require_reg("concat", &lty, lhs.span);
        ok &= self.require_reg("concat", &rty, rhs.span);
        let axis = self.expect_const_axis(&args[2], lty.shape.rank(), "concat")?;
        if lty.dtype != rty.dtype {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0203",
                    format!(
                        "dtype mismatch in `concat`: `{}` vs `{}`",
                        lty.dtype, rty.dtype
                    ),
                    call_span,
                )
                .with_label(rhs.span, format!("expected `{}`", lty.dtype))
                .with_help("cast inputs to the same dtype before concatenating"),
            );
            ok = false;
        }
        if lty.shape.rank() != rty.shape.rank() {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "rank mismatch in `concat`: `{}` vs `{}`",
                        lty.shape.format_with(self.dim_params),
                        rty.shape.format_with(self.dim_params)
                    ),
                    call_span,
                )
                .with_label(rhs.span, "inputs must have identical rank")
                .with_help("reshape inputs to matching rank"),
            );
            return None;
        }
        for i in 0..lty.shape.rank() {
            if i != axis && lty.shape.dims()[i] != rty.shape.dims()[i] {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0201",
                        format!(
                            "shape mismatch in `concat` on non-concat axis {i}: `{}` vs `{}`",
                            lty.shape.dims()[i].format_with(self.dim_params),
                            rty.shape.dims()[i].format_with(self.dim_params)
                        ),
                        rhs.span,
                    )
                    .with_label(rhs.span, "all axes except the concat axis must match")
                    .with_help("align non-concatenation dimensions"),
                );
                ok = false;
            }
        }
        if !ok {
            return None;
        }
        let summed = DimExpr::sum(
            lty.shape.dims()[axis].clone(),
            rty.shape.dims()[axis].clone(),
        );
        let out_shape = lty.shape.replace_dim(axis, summed)?;
        Some(TypedExpr {
            kind: TypedExprKind::Concat {
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                axis,
            },
            ty: ValueType::Tensor(lty.with_shape(out_shape)),
            span: call_span,
        })
    }

    pub(crate) fn check_gather(
        &mut self,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_generic_args("gather", generic_args);
        self.check_arity("gather", 3, args, call_span)?;
        let (src, sty) = self.require_tensor_expr(&args[0], "gather")?;
        let (indices, ity) = self.require_tensor_expr(&args[1], "gather")?;
        let mut ok = self.require_reg("gather", &sty, src.span);
        ok &= self.require_reg("gather", &ity, indices.span);
        let axis = self.expect_const_axis(&args[2], sty.shape.rank(), "gather")?;

        if ity.dtype != DType::I32 {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0203",
                    format!(
                        "`gather` indices must have dtype `i32`, found `{}`",
                        ity.dtype
                    ),
                    indices.span,
                )
                .with_label(indices.span, "expected `Tensor<i32, [L], REG>`")
                .with_help("pass an `i32` index vector"),
            );
            ok = false;
        }
        if ity.shape.rank() != 1 {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "`gather` indices must be rank-1 `[L]`, found `{}`",
                        ity.shape.format_with(self.dim_params)
                    ),
                    indices.span,
                )
                .with_label(indices.span, "expected 1D index vector")
                .with_help("flatten index tensor to 1D via `reshape<[L]>(indices)`"),
            );
            ok = false;
        }
        if !ok {
            return None;
        }
        let out_shape = sty.shape.replace_dim(axis, ity.shape.dims()[0].clone())?;
        Some(TypedExpr {
            kind: TypedExprKind::Gather {
                src: Box::new(src),
                indices: Box::new(indices),
                axis,
            },
            ty: ValueType::Tensor(TensorType::new(sty.dtype, out_shape, MemoryTier::Reg)),
            span: call_span,
        })
    }

    pub(crate) fn check_scatter_add(
        &mut self,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_generic_args("scatter_add", generic_args);
        self.check_arity("scatter_add", 4, args, call_span)?;
        let (dst, dty) = self.require_tensor_expr(&args[0], "scatter_add")?;
        let (indices, ity) = self.require_tensor_expr(&args[1], "scatter_add")?;
        let (src, sty) = self.require_tensor_expr(&args[2], "scatter_add")?;
        let mut ok = self.require_reg("scatter_add", &dty, dst.span);
        ok &= self.require_reg("scatter_add", &ity, indices.span);
        ok &= self.require_reg("scatter_add", &sty, src.span);
        ok &= self.require_compute_dtype("scatter_add", &dty, dst.span);
        ok &= self.require_compute_dtype("scatter_add", &sty, src.span);
        let axis = self.expect_const_axis(&args[3], dty.shape.rank(), "scatter_add")?;

        if ity.dtype != DType::I32 || ity.shape.rank() != 1 {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0203",
                    format!(
                        "`scatter_add` indices must be `Tensor<i32, [L], REG>`, found `{}`",
                        ity.format_with(self.dim_params)
                    ),
                    indices.span,
                )
                .with_label(indices.span, "expected 1D `i32` index vector")
                .with_help("pass a rank-1 `i32` index tensor"),
            );
            ok = false;
        }
        if dty.dtype != sty.dtype {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0203",
                    format!(
                        "`scatter_add` dtype mismatch: dst `{}`, src `{}`",
                        dty.dtype, sty.dtype
                    ),
                    src.span,
                )
                .with_label(src.span, format!("expected `{}`", dty.dtype))
                .with_help("cast `src` to match `dst` dtype"),
            );
            ok = false;
        }
        if ok {
            let expected_src = dty.shape.replace_dim(axis, ity.shape.dims()[0].clone())?;
            if sty.shape != expected_src {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0201",
                        format!(
                            "`scatter_add` src shape mismatch: expected `{}`, found `{}`",
                            expected_src.format_with(self.dim_params),
                            sty.shape.format_with(self.dim_params)
                        ),
                        src.span,
                    )
                    .with_label(
                        src.span,
                        format!("expected `{}`", expected_src.format_with(self.dim_params)),
                    )
                    .with_help("src shape must match dst shape with axis replaced by index length"),
                );
                ok = false;
            }
        }
        if !ok {
            return None;
        }
        Some(TypedExpr {
            kind: TypedExprKind::ScatterAdd {
                dst: Box::new(dst),
                indices: Box::new(indices),
                src: Box::new(src),
                axis,
            },
            ty: ValueType::Tensor(dty),
            span: call_span,
        })
    }
}
