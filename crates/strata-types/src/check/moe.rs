use strata_syntax::ast::{Expr, ExprKind, GenericArg};
use strata_syntax::{Diagnostic, Span};

use crate::check::FnChecker;
use crate::dtype::DType;
use crate::shape::{DimExpr, Shape};
use crate::tier::MemoryTier;
use crate::ty::{JaggedType, TensorType, TypedExpr, TypedExprKind, ValueType};

impl<'a> FnChecker<'a> {
    pub(crate) fn require_jagged_expr(
        &mut self,
        expr: &Expr,
        op_name: &str,
    ) -> Option<(TypedExpr, JaggedType)> {
        let typed = self.check_expr(expr)?;
        match &typed.ty {
            ValueType::Jagged(j) => Some((typed.clone(), j.clone())),
            ValueType::Tensor(_) | ValueType::Tuple(_) => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0203",
                        format!(
                            "`{op_name}` expects a `Jagged` tensor, found `{}`",
                            typed.ty.format_with(self.dim_params)
                        ),
                        typed.span,
                    )
                    .with_label(typed.span, "expected a `Jagged<...>` value")
                    .with_help("produce a `Jagged` tensor with `route_topk` or `jagged_gather`"),
                );
                None
            }
        }
    }

    pub(crate) fn check_route_topk(
        &mut self,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_generic_args("route_topk", generic_args);
        self.check_arity("route_topk", 2, args, call_span)?;
        let (logits, lty) = self.require_tensor_expr(&args[0], "route_topk")?;
        let mut ok = self.require_reg("route_topk", &lty, logits.span);
        ok &= self.require_compute_dtype("route_topk", &lty, logits.span);

        let ExprKind::Int(raw_k) = args[1].kind else {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0207",
                    "`route_topk` second argument `top_k` must be a compile-time positive integer",
                    args[1].span,
                )
                .with_label(args[1].span, "expected integer literal (e.g. `2`)")
                .with_help("call `route_topk(logits, 2)`"),
            );
            return None;
        };
        let top_k = usize::try_from(raw_k).ok()?;
        if top_k == 0 {
            self.diagnostics.push(
                Diagnostic::error("E0207", "`route_topk` requires `top_k >= 1`", args[1].span)
                    .with_label(args[1].span, "must select at least 1 expert per token")
                    .with_help("use `top_k >= 1`"),
            );
            return None;
        }

        if lty.shape.rank() != 2 {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "`route_topk` expects rank-2 router logits `[T, E]`, found `{}`",
                        lty.shape.format_with(self.dim_params)
                    ),
                    logits.span,
                )
                .with_label(
                    logits.span,
                    format!("rank {} (expected 2)", lty.shape.rank()),
                )
                .with_help("reshape router logits to `[num_tokens, num_experts]`"),
            );
            return None;
        }
        let num_tokens = lty.shape.dims()[0].clone();
        let num_experts = lty.shape.dims()[1].clone();
        if let Some(e_const) = num_experts.as_const()
            && (top_k as u64) > e_const
        {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!("`route_topk` `top_k` ({top_k}) exceeds number of experts ({e_const})"),
                    args[1].span,
                )
                .with_label(args[1].span, format!("must be <= {e_const}"))
                .with_help("choose `top_k <= num_experts`"),
            );
            return None;
        }
        if !ok {
            return None;
        }

        let jagged_ty = JaggedType {
            dtype: lty.dtype,
            num_experts,
            hidden_dim: None,
            top_k: DimExpr::constant(top_k as u64),
            num_tokens: Some(num_tokens),
            tier: MemoryTier::Reg,
        };
        Some(TypedExpr {
            kind: TypedExprKind::RouteTopK {
                logits: Box::new(logits),
                top_k,
            },
            ty: ValueType::Jagged(jagged_ty),
            span: call_span,
        })
    }

    pub(crate) fn check_jagged_gather(
        &mut self,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_generic_args("jagged_gather", generic_args);
        self.check_arity("jagged_gather", 2, args, call_span)?;
        let (src, sty) = self.require_tensor_expr(&args[0], "jagged_gather")?;
        let (route, rty) = self.require_jagged_expr(&args[1], "jagged_gather")?;

        let mut ok = self.require_reg("jagged_gather", &sty, src.span);
        ok &= self.require_compute_dtype("jagged_gather", &sty, src.span);
        if rty.tier != MemoryTier::Reg {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0202",
                    format!(
                        "`jagged_gather` routing plan must reside in `REG`, found `{}`",
                        rty.tier
                    ),
                    route.span,
                )
                .with_label(route.span, "expected `REG` routing plan")
                .with_help("compute `route_topk` in `REG`"),
            );
            ok = false;
        }
        if rty.hidden_dim.is_some() {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0203",
                    "`jagged_gather` second argument must be a routing plan `Jagged<T, [E, *], top_k: K>`",
                    route.span,
                )
                .with_label(route.span, "this jagged value already carries feature vectors")
                .with_help("pass the routing plan returned by `route_topk(logits, K)`"),
            );
            ok = false;
        }
        if sty.shape.rank() != 2 {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "`jagged_gather` source tokens must have rank-2 shape `[T, D]`, found `{}`",
                        sty.shape.format_with(self.dim_params)
                    ),
                    src.span,
                )
                .with_label(src.span, format!("rank {} (expected 2)", sty.shape.rank()))
                .with_help("reshape token activations to `[T, D]`"),
            );
            return None;
        }
        if sty.dtype != rty.dtype {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0203",
                    format!(
                        "`jagged_gather` dtype mismatch: tokens are `{}`, route is `{}`",
                        sty.dtype, rty.dtype
                    ),
                    call_span,
                )
                .with_label(src.span, format!("dtype `{}`", sty.dtype))
                .with_secondary_label(route.span, format!("route dtype `{}`", rty.dtype))
                .with_help("ensure router logits and token activations use the same compute dtype"),
            );
            ok = false;
        }
        let src_tokens = sty.shape.dims()[0].clone();
        if let Some(route_tokens) = &rty.num_tokens
            && route_tokens != &src_tokens
        {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "`jagged_gather` token count mismatch: tokens has `{}` rows, route has `{}`",
                        src_tokens.format_with(self.dim_params),
                        route_tokens.format_with(self.dim_params)
                    ),
                    call_span,
                )
                .with_label(src.span, "token count does not match router logits")
                .with_help("ensure `x` and `logits` share the same leading token count `T`"),
            );
            ok = false;
        }
        if !ok {
            return None;
        }

        let hidden = sty.shape.dims()[1].clone();
        let mut out_jagged = rty.with_hidden(hidden);
        out_jagged.num_tokens = Some(src_tokens);
        Some(TypedExpr {
            kind: TypedExprKind::JaggedGather {
                src: Box::new(src),
                route: Box::new(route),
            },
            ty: ValueType::Jagged(out_jagged),
            span: call_span,
        })
    }

    pub(crate) fn check_grouped_matmul(
        &mut self,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_generic_args("grouped_matmul", generic_args);
        self.check_arity("grouped_matmul", 2, args, call_span)?;
        let (lhs, lty) = self.require_jagged_expr(&args[0], "grouped_matmul")?;
        let (rhs, rty) = self.require_tensor_expr(&args[1], "grouped_matmul")?;

        let mut ok = self.require_reg("grouped_matmul", &rty, rhs.span);
        ok &= self.require_compute_dtype("grouped_matmul", &rty, rhs.span);
        if lty.tier != MemoryTier::Reg {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0202",
                    format!(
                        "`grouped_matmul` lhs jagged tensor must be in `REG`, found `{}`",
                        lty.tier
                    ),
                    lhs.span,
                )
                .with_label(lhs.span, "expected `REG` jagged tensor")
                .with_help("produce routed tokens in `REG` via `jagged_gather`"),
            );
            ok = false;
        }
        let Some(d_in) = lty.hidden_dim.clone() else {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0203",
                    "`grouped_matmul` requires a gathered `Jagged<T, [E, *, D], top_k: K>` tensor, found routing plan",
                    lhs.span,
                )
                .with_label(lhs.span, "missing hidden feature dimension `D`")
                .with_help("gather tokens first via `jagged_gather(x, route)`"),
            );
            return None;
        };
        if rty.shape.rank() != 3 {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "`grouped_matmul` expert weights must have rank-3 shape `[E, D_in, D_out]`, found `{}`",
                        rty.shape.format_with(self.dim_params)
                    ),
                    rhs.span,
                )
                .with_label(rhs.span, format!("rank {} (expected 3)", rty.shape.rank()))
                .with_help("stack per-expert weights into `[num_experts, D_in, D_out]`"),
            );
            return None;
        }
        if lty.dtype != rty.dtype {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0203",
                    format!(
                        "`grouped_matmul` dtype mismatch: routed tokens are `{}`, weights are `{}`",
                        lty.dtype, rty.dtype
                    ),
                    call_span,
                )
                .with_label(lhs.span, format!("dtype `{}`", lty.dtype))
                .with_secondary_label(rhs.span, format!("dtype `{}`", rty.dtype))
                .with_help("unpack or cast expert weights to match routed token dtype"),
            );
            ok = false;
        }
        let w_experts = &rty.shape.dims()[0];
        let w_din = &rty.shape.dims()[1];
        let w_dout = rty.shape.dims()[2].clone();
        if w_experts != &lty.num_experts {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "`grouped_matmul` expert count mismatch: routed has `{}`, weights has `{}`",
                        lty.num_experts.format_with(self.dim_params),
                        w_experts.format_with(self.dim_params)
                    ),
                    rhs.span,
                )
                .with_label(rhs.span, "expert axis 0 must match `Jagged` expert count")
                .with_help("align `E` in `route_topk` and expert weight tensor `[E, D_in, D_out]`"),
            );
            ok = false;
        }
        if w_din != &d_in {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "`grouped_matmul` inner feature mismatch: routed has `{}`, weights expects `{}`",
                        d_in.format_with(self.dim_params),
                        w_din.format_with(self.dim_params)
                    ),
                    rhs.span,
                )
                .with_label(rhs.span, "weight axis 1 must match routed feature dimension")
                .with_help("align `D_in` between `jagged_gather` and expert weights"),
            );
            ok = false;
        }
        if !ok {
            return None;
        }

        let out_ty = lty.with_hidden(w_dout);
        Some(TypedExpr {
            kind: TypedExprKind::GroupedMatMul {
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            },
            ty: ValueType::Jagged(out_ty),
            span: call_span,
        })
    }

    pub(crate) fn check_jagged_scatter_add(
        &mut self,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_generic_args("jagged_scatter_add", generic_args);
        self.check_arity("jagged_scatter_add", 2, args, call_span)?;
        let (src, sty) = self.require_jagged_expr(&args[0], "jagged_scatter_add")?;
        let (route, rty) = self.require_jagged_expr(&args[1], "jagged_scatter_add")?;

        let mut ok = true;
        if sty.tier != MemoryTier::Reg || rty.tier != MemoryTier::Reg {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0202",
                    "`jagged_scatter_add` requires `REG` operands",
                    call_span,
                )
                .with_label(call_span, "operands must reside in `REG`")
                .with_help("keep routed MoE tensors in `REG` during scatter-add"),
            );
            ok = false;
        }
        let Some(d_out) = sty.hidden_dim.clone() else {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0203",
                    "`jagged_scatter_add` first argument must carry routed feature vectors `Jagged<T, [E, *, D], top_k: K>`",
                    src.span,
                )
                .with_label(src.span, "expected gathered/computed jagged features")
                .with_help("pass the output of `grouped_matmul`"),
            );
            return None;
        };
        if rty.hidden_dim.is_some() {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0203",
                    "`jagged_scatter_add` second argument must be a routing plan `Jagged<T, [E, *], top_k: K>`",
                    route.span,
                )
                .with_label(route.span, "expected routing plan from `route_topk`")
                .with_help("pass the routing plan returned by `route_topk(logits, K)`"),
            );
            ok = false;
        }
        if sty.dtype != rty.dtype || sty.num_experts != rty.num_experts || sty.top_k != rty.top_k {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "`jagged_scatter_add` routing mismatch between `{}` and `{}`",
                        sty.format_with(self.dim_params),
                        rty.format_with(self.dim_params)
                    ),
                    call_span,
                )
                .with_label(call_span, "expert count, `top_k`, and dtype must match")
                .with_help("scatter using the same `route_topk` plan that gathered these tokens"),
            );
            ok = false;
        }
        let Some(num_tokens) = sty.num_tokens.clone().or_else(|| rty.num_tokens.clone()) else {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    "`jagged_scatter_add` cannot infer output token count `T`",
                    call_span,
                )
                .with_label(call_span, "token count is unknown on both inputs")
                .with_help("produce the route via `route_topk` in the same function"),
            );
            return None;
        };
        if !ok {
            return None;
        }

        let out_ty = TensorType::new(
            sty.dtype,
            Shape::new(vec![num_tokens, d_out]),
            MemoryTier::Reg,
        );
        Some(TypedExpr {
            kind: TypedExprKind::JaggedScatterAdd {
                src: Box::new(src),
                route: Box::new(route),
            },
            ty: ValueType::Tensor(out_ty),
            span: call_span,
        })
    }

    pub(crate) fn check_pack_subbyte(
        &mut self,
        op_name: &str,
        target: DType,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_generic_args(op_name, generic_args);
        self.check_arity(op_name, 1, args, call_span)?;
        let (input, ity) = self.require_tensor_expr(&args[0], op_name)?;
        let mut ok = self.require_reg(op_name, &ity, input.span);
        ok &= self.require_compute_dtype(op_name, &ity, input.span);
        if !ok {
            return None;
        }
        let out_ty = ity.with_dtype(target);
        Some(TypedExpr {
            kind: TypedExprKind::PackSubByte {
                input: Box::new(input),
                target,
            },
            ty: ValueType::Tensor(out_ty),
            span: call_span,
        })
    }
}
