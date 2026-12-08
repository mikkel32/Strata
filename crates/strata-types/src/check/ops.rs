use strata_syntax::ast::{Expr, ExprKind, GenericArg};
use strata_syntax::{Diagnostic, Span, Spanned};

use crate::check::FnChecker;
use crate::shape::{DimExpr, Shape};
use crate::tier::MemoryTier;
use crate::ty::{
    ReduceKind, TensorType, TypedBinaryOp, TypedExpr, TypedExprKind, TypedUnaryOp, ValueType,
};

impl<'a> FnChecker<'a> {
    pub(crate) fn check_call(
        &mut self,
        callee: &Spanned<String>,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        match callee.node.as_str() {
            "load_sram" => self.check_tier_transfer(
                "load_sram",
                &[MemoryTier::Hbm],
                MemoryTier::Sram,
                generic_args,
                args,
                call_span,
            ),
            "load_tmem" => self.check_tier_transfer(
                "load_tmem",
                &[MemoryTier::Sram],
                MemoryTier::Tmem,
                generic_args,
                args,
                call_span,
            ),
            "store_tmem" => self.check_tier_transfer(
                "store_tmem",
                &[MemoryTier::Reg],
                MemoryTier::Tmem,
                generic_args,
                args,
                call_span,
            ),
            "load_reg" => self.check_tier_transfer(
                "load_reg",
                &[MemoryTier::Sram, MemoryTier::Tmem],
                MemoryTier::Reg,
                generic_args,
                args,
                call_span,
            ),
            "store_sram" => self.check_tier_transfer(
                "store_sram",
                &[MemoryTier::Reg, MemoryTier::Tmem],
                MemoryTier::Sram,
                generic_args,
                args,
                call_span,
            ),
            "store_hbm" => self.check_tier_transfer(
                "store_hbm",
                &[MemoryTier::Sram],
                MemoryTier::Hbm,
                generic_args,
                args,
                call_span,
            ),
            "matmul" => {
                self.reject_generic_args("matmul", generic_args);
                self.check_arity("matmul", 2, args, call_span)?;
                let (lhs, lty) = self.require_tensor_expr(&args[0], "matmul")?;
                let (rhs, rty) = self.require_tensor_expr(&args[1], "matmul")?;
                self.check_matmul_operands(lhs, &lty, rhs, &rty, call_span)
            }
            "add" => {
                self.check_binary_builtin("add", TypedBinaryOp::Add, generic_args, args, call_span)
            }
            "sub" => {
                self.check_binary_builtin("sub", TypedBinaryOp::Sub, generic_args, args, call_span)
            }
            "mul" => {
                self.check_binary_builtin("mul", TypedBinaryOp::Mul, generic_args, args, call_span)
            }
            "div" => {
                self.check_binary_builtin("div", TypedBinaryOp::Div, generic_args, args, call_span)
            }
            "eq_mask" => self.check_binary_builtin(
                "eq_mask",
                TypedBinaryOp::EqMask,
                generic_args,
                args,
                call_span,
            ),
            "neg" => {
                self.check_unary_builtin("neg", TypedUnaryOp::Neg, generic_args, args, call_span)
            }
            "exp" => {
                self.check_unary_builtin("exp", TypedUnaryOp::Exp, generic_args, args, call_span)
            }
            "log" => {
                self.check_unary_builtin("log", TypedUnaryOp::Log, generic_args, args, call_span)
            }
            "rsqrt" => self.check_unary_builtin(
                "rsqrt",
                TypedUnaryOp::Rsqrt,
                generic_args,
                args,
                call_span,
            ),
            "sin" => {
                self.check_unary_builtin("sin", TypedUnaryOp::Sin, generic_args, args, call_span)
            }
            "cos" => {
                self.check_unary_builtin("cos", TypedUnaryOp::Cos, generic_args, args, call_span)
            }
            "tanh" => {
                self.check_unary_builtin("tanh", TypedUnaryOp::Tanh, generic_args, args, call_span)
            }
            "relu" => {
                self.check_unary_builtin("relu", TypedUnaryOp::Relu, generic_args, args, call_span)
            }
            "silu" => {
                self.check_unary_builtin("silu", TypedUnaryOp::Silu, generic_args, args, call_span)
            }
            "gelu" => {
                self.check_unary_builtin("gelu", TypedUnaryOp::Gelu, generic_args, args, call_span)
            }
            "gt_zero" => self.check_unary_builtin(
                "gt_zero",
                TypedUnaryOp::GtZero,
                generic_args,
                args,
                call_span,
            ),
            "reduce_sum" => self.check_reduce(ReduceKind::Sum, generic_args, args, call_span),
            "reduce_mean" => self.check_reduce(ReduceKind::Mean, generic_args, args, call_span),
            "reduce_max" => self.check_reduce(ReduceKind::Max, generic_args, args, call_span),
            "broadcast" => self.check_broadcast(generic_args, args, call_span),
            "reshape" => self.check_reshape(generic_args, args, call_span),
            "transpose" => self.check_transpose(generic_args, args, call_span),
            "slice" => self.check_slice(generic_args, args, call_span),
            "concat" => self.check_concat(generic_args, args, call_span),
            "gather" => self.check_gather(generic_args, args, call_span),
            "scatter_add" => self.check_scatter_add(generic_args, args, call_span),
            "cast" => self.check_cast(generic_args, args, call_span),
            "unpack" => self.check_unpack(generic_args, args, call_span),
            "pack_t158" => self.check_pack_t158(
                "pack_t158",
                crate::subbyte::TernaryLayout::Radix3x5,
                generic_args,
                args,
                call_span,
            ),
            "pack_t158_fast" => self.check_pack_t158(
                "pack_t158_fast",
                crate::subbyte::TernaryLayout::TwoBitFast,
                generic_args,
                args,
                call_span,
            ),
            "pack_t158_sparse" => self.check_pack_t158(
                "pack_t158_sparse",
                crate::subbyte::TernaryLayout::BitcosSparse,
                generic_args,
                args,
                call_span,
            ),
            "pack_u2" => self.check_pack_subbyte(
                "pack_u2",
                crate::dtype::DType::U2,
                generic_args,
                args,
                call_span,
            ),
            "pack_fp4" => self.check_pack_subbyte(
                "pack_fp4",
                crate::dtype::DType::Fp4,
                generic_args,
                args,
                call_span,
            ),
            "route_topk" => self.check_route_topk(generic_args, args, call_span),
            "jagged_gather" => self.check_jagged_gather(generic_args, args, call_span),
            "grouped_matmul" => self.check_grouped_matmul(generic_args, args, call_span),
            "jagged_scatter_add" => self.check_jagged_scatter_add(generic_args, args, call_span),
            "all_reduce" => self.check_collective(
                crate::ty::CollectiveOp::AllReduce,
                generic_args,
                args,
                call_span,
            ),
            "reduce_scatter" => self.check_collective(
                crate::ty::CollectiveOp::ReduceScatter,
                generic_args,
                args,
                call_span,
            ),
            "all_gather" => self.check_collective(
                crate::ty::CollectiveOp::AllGather,
                generic_args,
                args,
                call_span,
            ),
            "all_to_all" => self.check_collective(
                crate::ty::CollectiveOp::AllToAll,
                generic_args,
                args,
                call_span,
            ),
            "fwht" => self.check_fwht(generic_args, args, call_span),
            _ => self.check_user_call(callee, generic_args, args, call_span),
        }
    }

    pub(crate) fn reject_generic_args(&mut self, op_name: &str, generic_args: &[GenericArg]) {
        if let Some(first) = generic_args.first() {
            let span = generic_args
                .last()
                .map_or(first.span(), |last| first.span().merge(last.span()));
            self.diagnostics.push(
                Diagnostic::error(
                    "E0206",
                    format!("`{op_name}` does not accept explicit `<...>` arguments"),
                    span,
                )
                .with_label(span, "unexpected generic argument(s)")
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
        expected_from: &[MemoryTier],
        to: MemoryTier,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_generic_args(op_name, generic_args);
        self.check_arity(op_name, 1, args, call_span)?;
        let (src, src_ty) = self.require_tensor_expr(&args[0], op_name)?;
        if !expected_from.contains(&src_ty.tier) {
            let expected_str = expected_from
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("` or `");
            let hint = src_ty.tier.move_hint(to);
            self.diagnostics.push(
                Diagnostic::error(
                    "E0202",
                    format!(
                        "illegal memory tier for `{op_name}`: expected `{expected_str}`, found `{}`",
                        src_ty.tier
                    ),
                    src.span,
                )
                .with_label(
                    src.span,
                    format!(
                        "has tier `{}` (type `{}`), but `{op_name}` requires `{expected_str}`",
                        src_ty.tier,
                        src_ty.format_with(self.dim_params)
                    ),
                )
                .with_help(hint),
            );
            return None;
        }
        let result_ty = src_ty.with_tier(to);
        Some(TypedExpr {
            kind: TypedExprKind::MoveTier {
                src: Box::new(src),
                from: src_ty.tier,
                to,
            },
            ty: ValueType::Tensor(result_ty),
            span: call_span,
        })
    }

    pub(crate) fn require_reg(&mut self, op_name: &str, ty: &TensorType, span: Span) -> bool {
        if ty.tier != MemoryTier::Reg {
            let hint = ty.tier.move_hint(MemoryTier::Reg);
            self.diagnostics.push(
                Diagnostic::error(
                    "E0202",
                    format!(
                        "illegal memory tier for compute op `{op_name}`: expected `REG`, found `{}`",
                        ty.tier
                    ),
                    span,
                )
                .with_label(
                    span,
                    format!("operand resides in `{}` (compute ops require `REG`)", ty.tier),
                )
                .with_help(hint),
            );
            return false;
        }
        true
    }

    pub(crate) fn require_compute_dtype(
        &mut self,
        op_name: &str,
        ty: &TensorType,
        span: Span,
    ) -> bool {
        if !ty.dtype.is_compute_capable() {
            let hint = match ty.dtype {
                crate::dtype::DType::T1_58
                | crate::dtype::DType::U2
                | crate::dtype::DType::Fp4
                | crate::dtype::DType::BitPlane { .. }
                | crate::dtype::DType::ProceduralWeight { .. } => {
                    "unpack in registers first via `unpack<f32>(x)` or `unpack<bf16>(x)`"
                }
                crate::dtype::DType::I32 => {
                    "`i32` tensors are index tensors for `gather`/`scatter_add`; pass `f32` or `bf16`"
                }
                crate::dtype::DType::F32
                | crate::dtype::DType::Bf16
                | crate::dtype::DType::Fp8E4m3
                | crate::dtype::DType::Fp8E5m2 => "",
            };
            self.diagnostics.push(
                Diagnostic::error(
                    "E0204",
                    format!(
                        "element type `{}` cannot be used directly in compute op `{op_name}`",
                        ty.dtype
                    ),
                    span,
                )
                .with_label(
                    span,
                    format!("`{op_name}` requires floating-point dtype `f32` or `bf16`"),
                )
                .with_help(hint),
            );
            return false;
        }
        true
    }

    /// Type-check 2D or batched N-D matmul `[..., M, K] @ [..., K, N] -> [..., M, N]`.
    pub(crate) fn check_matmul_operands(
        &mut self,
        lhs: TypedExpr,
        lty: &TensorType,
        rhs: TypedExpr,
        rty: &TensorType,
        span: Span,
    ) -> Option<TypedExpr> {
        let mut ok = true;
        ok &= self.require_reg("matmul", lty, lhs.span);
        ok &= self.require_reg("matmul", rty, rhs.span);
        ok &= self.require_compute_dtype("matmul", lty, lhs.span);
        ok &= self.require_compute_dtype("matmul", rty, rhs.span);

        if lty.dtype != rty.dtype
            && lty.dtype.is_compute_capable()
            && rty.dtype.is_compute_capable()
        {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0203",
                    format!(
                        "dtype mismatch in `matmul`: lhs is `{}`, rhs is `{}`",
                        lty.dtype, rty.dtype
                    ),
                    span,
                )
                .with_label(lhs.span, format!("dtype `{}`", lty.dtype))
                .with_secondary_label(rhs.span, format!("dtype `{}`", rty.dtype))
                .with_help(format!(
                    "cast one operand in `REG` so both match, e.g. `cast<{}>(...)`",
                    lty.dtype
                )),
            );
            ok = false;
        }

        if lty.shape.rank() < 2 {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "`matmul` requires rank >= 2 lhs `[..., M, K]`, found shape `{}`",
                        lty.shape.format_with(self.dim_params)
                    ),
                    lhs.span,
                )
                .with_label(
                    lhs.span,
                    format!("rank {} (expected >= 2)", lty.shape.rank()),
                )
                .with_help("pass a 2D or batched matrix `[..., M, K]`"),
            );
            ok = false;
        }
        if rty.shape.rank() < 2 {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "`matmul` requires rank >= 2 rhs `[..., K, N]`, found shape `{}`",
                        rty.shape.format_with(self.dim_params)
                    ),
                    rhs.span,
                )
                .with_label(
                    rhs.span,
                    format!("rank {} (expected >= 2)", rty.shape.rank()),
                )
                .with_help("pass a 2D or batched matrix `[..., K, N]`"),
            );
            ok = false;
        }
        if !ok {
            return None;
        }

        if lty.shape.rank() != rty.shape.rank() {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "rank mismatch in `matmul`: lhs `{}` vs rhs `{}`",
                        lty.shape.format_with(self.dim_params),
                        rty.shape.format_with(self.dim_params)
                    ),
                    span,
                )
                .with_label(rhs.span, "ranks must match for batched matmul")
                .with_help("use `reshape` or `broadcast` to align batch dimensions"),
            );
            return None;
        }

        let rank = lty.shape.rank();
        let batch_dims = &lty.shape.dims()[..rank - 2];
        if batch_dims != &rty.shape.dims()[..rank - 2] {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "batch dimension mismatch in `matmul`: lhs `{}` vs rhs `{}`",
                        lty.shape.format_with(self.dim_params),
                        rty.shape.format_with(self.dim_params)
                    ),
                    span,
                )
                .with_label(
                    lhs.span,
                    format!("lhs `{}`", lty.shape.format_with(self.dim_params)),
                )
                .with_secondary_label(
                    rhs.span,
                    format!("rhs `{}`", rty.shape.format_with(self.dim_params)),
                )
                .with_help("ensure leading batch dimensions match identically"),
            );
            return None;
        }

        let m = lty.shape.dims()[rank - 2].clone();
        let k_lhs = &lty.shape.dims()[rank - 1];
        let k_rhs = &rty.shape.dims()[rank - 2];
        let n = rty.shape.dims()[rank - 1].clone();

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
                        lty.shape.format_with(self.dim_params),
                        k_lhs.format_with(self.dim_params)
                    ),
                )
                .with_secondary_label(
                    rhs.span,
                    format!(
                        "rhs has shape `{}` (expected dim `{}`)",
                        rty.shape.format_with(self.dim_params),
                        k_lhs.format_with(self.dim_params)
                    ),
                )
                .with_help("transpose rhs with `transpose(rhs)` or align inner matrix dimensions"),
            );
            return None;
        }

        let mut out_dims = batch_dims.to_vec();
        out_dims.push(m);
        out_dims.push(n);
        let out_ty = TensorType::new(lty.dtype, Shape::new(out_dims), MemoryTier::Reg);
        Some(TypedExpr {
            kind: TypedExprKind::MatMul {
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            },
            ty: ValueType::Tensor(out_ty),
            span,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_binary_operands(
        &mut self,
        op_name: &str,
        op: TypedBinaryOp,
        lhs: TypedExpr,
        lty: &TensorType,
        rhs: TypedExpr,
        rty: &TensorType,
        span: Span,
    ) -> Option<TypedExpr> {
        let mut ok = true;
        ok &= self.require_reg(op_name, lty, lhs.span);
        ok &= self.require_reg(op_name, rty, rhs.span);
        ok &= self.require_compute_dtype(op_name, lty, lhs.span);
        ok &= self.require_compute_dtype(op_name, rty, rhs.span);

        if lty.dtype != rty.dtype
            && lty.dtype.is_compute_capable()
            && rty.dtype.is_compute_capable()
        {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0203",
                    format!(
                        "dtype mismatch in `{op_name}`: lhs is `{}`, rhs is `{}`",
                        lty.dtype, rty.dtype
                    ),
                    span,
                )
                .with_label(lhs.span, format!("dtype `{}`", lty.dtype))
                .with_secondary_label(rhs.span, format!("dtype `{}`", rty.dtype))
                .with_help(format!(
                    "convert operands to a common dtype with `cast<{}>(...)`",
                    lty.dtype
                )),
            );
            ok = false;
        }
        if lty.shape != rty.shape {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "shape mismatch in `{op_name}`: expected `{}`, found `{}`",
                        lty.shape.format_with(self.dim_params),
                        rty.shape.format_with(self.dim_params)
                    ),
                    rhs.span,
                )
                .with_label(
                    rhs.span,
                    format!(
                        "has shape `{}`, expected `{}`",
                        rty.shape.format_with(self.dim_params),
                        lty.shape.format_with(self.dim_params)
                    ),
                )
                .with_secondary_label(
                    lhs.span,
                    format!("lhs shape `{}`", lty.shape.format_with(self.dim_params)),
                )
                .with_help("use `broadcast<[...]>()` explicitly to match elementwise shapes"),
            );
            ok = false;
        }
        if !ok {
            return None;
        }
        Some(TypedExpr {
            kind: TypedExprKind::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            },
            ty: ValueType::Tensor(lty.clone()),
            span,
        })
    }

    pub(crate) fn check_binary_values(
        &mut self,
        op_name: &str,
        op: TypedBinaryOp,
        lhs: TypedExpr,
        rhs: TypedExpr,
        span: Span,
    ) -> Option<TypedExpr> {
        match (lhs.ty.clone(), rhs.ty.clone()) {
            (ValueType::Tensor(lty), ValueType::Tensor(rty)) => {
                self.check_binary_operands(op_name, op, lhs, &lty, rhs, &rty, span)
            }
            (ValueType::Jagged(lj), ValueType::Jagged(rj)) => {
                if lj.tier != MemoryTier::Reg || rj.tier != MemoryTier::Reg {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0202",
                            format!("`{op_name}` on `Jagged` requires `REG` operands"),
                            span,
                        )
                        .with_label(span, "expected `REG` jagged tensors")
                        .with_help("keep routed jagged tensors in `REG`"),
                    );
                    return None;
                }
                if lj.hidden_dim.is_none() || rj.hidden_dim.is_none() {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0203",
                            format!("`{op_name}` cannot operate on a `Jagged` routing plan without features"),
                            span,
                        )
                        .with_label(span, "expected `Jagged<T, [E, *, D], top_k: K>`")
                        .with_help("call `jagged_gather` or `grouped_matmul` first"),
                    );
                    return None;
                }
                if !lj.matches_annotation(&rj) {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0201",
                            format!(
                                "jagged shape/dtype mismatch in `{op_name}`: `{}` vs `{}`",
                                lj.format_with(self.dim_params),
                                rj.format_with(self.dim_params)
                            ),
                            span,
                        )
                        .with_label(span, "jagged operands must have identical shape, dtype, and `top_k`")
                        .with_help("ensure both jagged operands share the same routing plan and hidden dim"),
                    );
                    return None;
                }
                let mut out_ty = lj;
                if out_ty.num_tokens.is_none() {
                    out_ty.num_tokens = rj.num_tokens;
                }
                Some(TypedExpr {
                    kind: TypedExprKind::Binary {
                        op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    },
                    ty: ValueType::Jagged(out_ty),
                    span,
                })
            }
            _ => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0203",
                        format!(
                            "`{op_name}` operands must both be dense `Tensor` or both `Jagged`, found `{}` and `{}`",
                            lhs.ty.format_with(self.dim_params),
                            rhs.ty.format_with(self.dim_params)
                        ),
                        span,
                    )
                    .with_label(span, "mismatched tensor/jagged operand kinds")
                    .with_help("operate on matching Tensor or Jagged values"),
                );
                None
            }
        }
    }

    fn check_binary_builtin(
        &mut self,
        op_name: &str,
        op: TypedBinaryOp,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_generic_args(op_name, generic_args);
        self.check_arity(op_name, 2, args, call_span)?;
        let lhs = self.check_expr(&args[0])?;
        let rhs = self.check_expr(&args[1])?;
        self.check_binary_values(op_name, op, lhs, rhs, call_span)
    }

    pub(crate) fn check_unary_value(
        &mut self,
        op_name: &str,
        op: TypedUnaryOp,
        input: TypedExpr,
        span: Span,
    ) -> Option<TypedExpr> {
        match input.ty.clone() {
            ValueType::Tensor(ity) => self.check_unary_operand(op_name, op, input, &ity, span),
            ValueType::Jagged(ij) => {
                if ij.tier != MemoryTier::Reg {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0202",
                            format!("`{op_name}` on `Jagged` requires `REG` tier"),
                            input.span,
                        )
                        .with_label(input.span, "expected `REG` jagged tensor")
                        .with_help("keep jagged tensors in `REG`"),
                    );
                    return None;
                }
                if ij.hidden_dim.is_none() || !ij.dtype.is_compute_capable() {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0204",
                            format!("`{op_name}` requires floating-point `Jagged<f32|bf16, [E, *, D], ...>`"),
                            input.span,
                        )
                        .with_label(input.span, "cannot apply activation to routing plan or sub-byte jagged tensor")
                        .with_help("gather float features before applying activations"),
                    );
                    return None;
                }
                Some(TypedExpr {
                    kind: TypedExprKind::Unary {
                        op,
                        input: Box::new(input),
                    },
                    ty: ValueType::Jagged(ij),
                    span,
                })
            }
            ValueType::Tuple(_) => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0203",
                        format!("`{op_name}` cannot operate on a tuple"),
                        input.span,
                    )
                    .with_label(input.span, "expected Tensor or Jagged value")
                    .with_help("destructure the tuple first"),
                );
                None
            }
        }
    }

    pub(crate) fn check_unary_operand(
        &mut self,
        op_name: &str,
        op: TypedUnaryOp,
        input: TypedExpr,
        ity: &TensorType,
        span: Span,
    ) -> Option<TypedExpr> {
        let mut ok = true;
        ok &= self.require_reg(op_name, ity, input.span);
        ok &= self.require_compute_dtype(op_name, ity, input.span);
        if !ok {
            return None;
        }
        Some(TypedExpr {
            kind: TypedExprKind::Unary {
                op,
                input: Box::new(input),
            },
            ty: ValueType::Tensor(ity.clone()),
            span,
        })
    }

    fn check_unary_builtin(
        &mut self,
        op_name: &str,
        op: TypedUnaryOp,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_generic_args(op_name, generic_args);
        self.check_arity(op_name, 1, args, call_span)?;
        let input = self.check_expr(&args[0])?;
        self.check_unary_value(op_name, op, input, call_span)
    }

    fn check_collective(
        &mut self,
        kind: crate::ty::CollectiveOp,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        let name = kind.mnemonic();
        self.reject_generic_args(name, generic_args);
        let expected_arity = match kind {
            crate::ty::CollectiveOp::AllReduce => 2,
            crate::ty::CollectiveOp::ReduceScatter
            | crate::ty::CollectiveOp::AllGather
            | crate::ty::CollectiveOp::AllToAll => 3,
        };
        self.check_arity(name, expected_arity, args, call_span)?;

        let (input, ity) = self.require_tensor_expr(&args[0], name)?;
        let mut ok = true;
        if ity.tier != MemoryTier::Hbm {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0203",
                    format!(
                        "`{name}` requires an `HBM` tensor (NCCL operates on global HBM memory), found `{}`",
                        ity.tier
                    ),
                    input.span,
                )
                .with_label(input.span, format!("tensor is in `{}`", ity.tier))
                .with_help("stage to HBM via `store_hbm(store_sram(x))` before invoking a collective"),
            );
            ok = false;
        }
        ok &= self.require_compute_dtype(name, &ity, input.span);

        let (axis, ws_arg) = match kind {
            crate::ty::CollectiveOp::AllReduce => (0_usize, &args[1]),
            crate::ty::CollectiveOp::ReduceScatter
            | crate::ty::CollectiveOp::AllGather
            | crate::ty::CollectiveOp::AllToAll => {
                let ax = self.expect_const_axis(&args[1], ity.shape.rank(), name)?;
                (ax, &args[2])
            }
        };

        let ExprKind::Int(raw_ws) = ws_arg.kind else {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0207",
                    format!(
                        "`{name}` `world_size` argument must be a compile-time positive integer"
                    ),
                    ws_arg.span,
                )
                .with_label(ws_arg.span, "expected positive integer literal (e.g. `4`)")
                .with_help(format!("pass a positive integer world_size to `{name}`")),
            );
            return None;
        };
        let Ok(world_size) = u32::try_from(raw_ws) else {
            self.diagnostics.push(Diagnostic::error(
                "E0207",
                format!("`{name}` `world_size` must fit in u32 >= 1"),
                ws_arg.span,
            ));
            return None;
        };
        if world_size == 0 {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0207",
                    format!("`{name}` requires `world_size >= 1`"),
                    ws_arg.span,
                )
                .with_label(ws_arg.span, "must be >= 1"),
            );
            return None;
        }

        let mut out_dims = ity.shape.dims().to_vec();
        let w_expr = DimExpr::constant(u64::from(world_size));
        match kind {
            crate::ty::CollectiveOp::AllReduce => {}
            crate::ty::CollectiveOp::ReduceScatter => {
                if let Some(dim) = out_dims.get_mut(axis) {
                    if let Some(divided) = DimExpr::checked_div(dim.clone(), w_expr) {
                        *dim = divided;
                    } else {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "E0201",
                                format!(
                                    "`reduce_scatter` axis {axis} dimension `{}` is not evenly divisible by world_size {world_size}",
                                    dim.format_with(&self.sig.dim_params)
                                ),
                                call_span,
                            )
                            .with_help("ensure the scattered axis length is a multiple of `world_size`"),
                        );
                        ok = false;
                    }
                }
            }
            crate::ty::CollectiveOp::AllGather => {
                if let Some(dim) = out_dims.get_mut(axis) {
                    *dim = DimExpr::product(dim.clone(), w_expr);
                }
            }
            crate::ty::CollectiveOp::AllToAll => {
                if let Some(dim) = out_dims.get(axis)
                    && DimExpr::checked_div(dim.clone(), w_expr).is_none()
                {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0201",
                            format!(
                                "`all_to_all` axis {axis} dimension `{}` is not evenly divisible by world_size {world_size}",
                                dim.format_with(&self.sig.dim_params)
                            ),
                            call_span,
                        )
                        .with_help("ensure the all_to_all axis length is a multiple of `world_size`"),
                    );
                    ok = false;
                }
            }
        }

        if !ok {
            return None;
        }
        let out_ty = TensorType::new(ity.dtype, Shape::new(out_dims), MemoryTier::Hbm);
        Some(TypedExpr {
            kind: TypedExprKind::Collective {
                kind,
                input: Box::new(input),
                axis,
                world_size,
            },
            ty: ValueType::Tensor(out_ty),
            span: call_span,
        })
    }

    fn check_fwht(
        &mut self,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_generic_args("fwht", generic_args);
        self.check_arity("fwht", 2, args, call_span)?;
        let (input, ity) = self.require_tensor_expr(&args[0], "fwht")?;
        let mut ok = self.require_reg("fwht", &ity, input.span);
        ok &= self.require_compute_dtype("fwht", &ity, input.span);
        let ExprKind::Int(raw_bs) = args[1].kind else {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0207",
                    "`fwht` `block_size` argument must be a compile-time integer in {32, 64, 128}",
                    args[1].span,
                )
                .with_label(args[1].span, "expected `32`, `64`, or `128`")
                .with_help("call `fwht(x, 32)`, `fwht(x, 64)`, or `fwht(x, 128)`"),
            );
            return None;
        };
        let block_size = match raw_bs {
            32 => 32_u32,
            64 => 64_u32,
            128 => 128_u32,
            other => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0207",
                        format!("`fwht` requires `block_size` in {{32, 64, 128}}, found `{other}`"),
                        args[1].span,
                    )
                    .with_label(args[1].span, "unsupported Hadamard block size")
                    .with_help("use `32`, `64`, or `128` for warp-in-register FWHT"),
                );
                return None;
            }
        };
        let Some(last_dim) = ity.shape.dims().last() else {
            self.diagnostics.push(
                Diagnostic::error("E0201", "`fwht` requires a tensor of rank >= 1", input.span)
                    .with_label(input.span, "scalar/0-D tensor has no inner dimension"),
            );
            return None;
        };
        if DimExpr::checked_div(last_dim.clone(), DimExpr::constant(u64::from(block_size)))
            .is_none()
        {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0201",
                    format!(
                        "`fwht` inner dimension `{}` is not divisible by block_size `{block_size}`",
                        last_dim.format_with(&self.sig.dim_params)
                    ),
                    call_span,
                )
                .with_label(
                    input.span,
                    format!("inner dim must be a multiple of {block_size}"),
                )
                .with_help(format!(
                    "pad or reshape the last dimension to a multiple of {block_size}"
                )),
            );
            ok = false;
        }
        if !ok {
            return None;
        }
        Some(TypedExpr {
            kind: TypedExprKind::Fwht {
                input: Box::new(input),
                block_size,
            },
            ty: ValueType::Tensor(ity),
            span: call_span,
        })
    }
}
