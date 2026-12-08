use std::collections::BTreeMap;

use strata_syntax::ast::{DTypeSyntax, Expr, GenericArg};
use strata_syntax::{Diagnostic, Span, Spanned};

use crate::check::FnChecker;
use crate::dtype::DType;
use crate::shape::{DimExpr, DimParam, DimVarId, Shape};
use crate::ty::{FnSignature, TypedExpr, TypedExprKind, ValueType};

impl<'a> FnChecker<'a> {
    pub(crate) fn check_cast(
        &mut self,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        let target_spanned = self.expect_single_dtype_arg("cast", generic_args, call_span)?;
        let target = DType::from_syntax(target_spanned.node);
        self.check_arity("cast", 1, args, call_span)?;
        let (input, ity) = self.require_tensor_expr(&args[0], "cast")?;

        let mut ok = self.require_reg("cast", &ity, input.span);
        if !ity.dtype.is_compute_capable() {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0204",
                    format!("cannot `cast` type `{}` directly", ity.dtype),
                    input.span,
                )
                .with_label(input.span, "`cast` operates on `f32` and `bf16` tensors")
                .with_help("use `unpack<f32>(x)` or `unpack<bf16>(x)` to unpack `t1.58` tensors"),
            );
            ok = false;
        }
        if !target.is_compute_capable() {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0204",
                    format!("cannot `cast` to non-float type `{target}`"),
                    target_spanned.span,
                )
                .with_label(
                    target_spanned.span,
                    "`cast` targets must be `f32` or `bf16`",
                )
                .with_help("use `pack_t158(x)` to quantize and pack into `t1.58`"),
            );
            ok = false;
        }
        if !ok {
            return None;
        }
        let out_ty = ity.with_dtype(target);
        Some(TypedExpr {
            kind: TypedExprKind::Cast {
                input: Box::new(input),
                target,
            },
            ty: ValueType::Tensor(out_ty),
            span: call_span,
        })
    }

    pub(crate) fn check_unpack(
        &mut self,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        let target_spanned = self.expect_single_dtype_arg("unpack", generic_args, call_span)?;
        let target = DType::from_syntax(target_spanned.node);
        self.check_arity("unpack", 1, args, call_span)?;
        let (input, ity) = self.require_tensor_expr(&args[0], "unpack")?;

        let mut ok = self.require_reg("unpack", &ity, input.span);
        if !ity.dtype.is_sub_byte() {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0203",
                    format!(
                        "`unpack` expects sub-byte input (`t1.58`, `u2`, or `fp4`), found `{}`",
                        ity.dtype
                    ),
                    input.span,
                )
                .with_label(
                    input.span,
                    format!("dtype `{}` (expected `t1.58`, `u2`, or `fp4`)", ity.dtype),
                )
                .with_help("use `cast<T>(x)` for `f32 <-> bf16` conversions"),
            );
            ok = false;
        }
        if !target.is_compute_capable() {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0204",
                    format!("`unpack` target must be `f32` or `bf16`, found `{target}`"),
                    target_spanned.span,
                )
                .with_label(
                    target_spanned.span,
                    "expected compute dtype `f32` or `bf16`",
                )
                .with_help("write `unpack<f32>(x)` or `unpack<bf16>(x)`"),
            );
            ok = false;
        }
        if !ok {
            return None;
        }
        let out_ty = ity.with_dtype(target);
        let kind = match ity.dtype {
            DType::T1_58 => TypedExprKind::UnpackT158 {
                input: Box::new(input),
                target,
            },
            DType::U2 | DType::Fp4 | DType::BitPlane { .. } | DType::ProceduralWeight { .. } => {
                TypedExprKind::UnpackSubByte {
                    input: Box::new(input),
                    target,
                }
            }
            DType::F32 | DType::Bf16 | DType::Fp8E4m3 | DType::Fp8E5m2 | DType::I32 => return None,
        };
        Some(TypedExpr {
            kind,
            ty: ValueType::Tensor(out_ty),
            span: call_span,
        })
    }

    pub(crate) fn check_pack_t158(
        &mut self,
        op_name: &str,
        layout: crate::subbyte::TernaryLayout,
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
        let out_ty = ity.with_dtype(DType::T1_58);
        Some(TypedExpr {
            kind: TypedExprKind::PackT158 {
                input: Box::new(input),
                layout,
            },
            ty: ValueType::Tensor(out_ty),
            span: call_span,
        })
    }

    fn expect_single_dtype_arg(
        &mut self,
        op_name: &str,
        generic_args: &[GenericArg],
        call_span: Span,
    ) -> Option<Spanned<DTypeSyntax>> {
        if generic_args.len() != 1 {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0206",
                    format!(
                        "`{op_name}` requires exactly 1 dtype argument, found {}",
                        generic_args.len()
                    ),
                    call_span,
                )
                .with_label(call_span, "missing or extra `<DType>` argument")
                .with_help(format!(
                    "specify the target dtype, e.g. `{op_name}<f32>(x)`"
                )),
            );
            return None;
        }
        match &generic_args[0] {
            GenericArg::DType(dt) => Some(dt.clone()),
            GenericArg::Shape(s) => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0207",
                        format!("`{op_name}` expects a dtype `<f32|bf16>`, found shape"),
                        s.span,
                    )
                    .with_label(s.span, "expected element type")
                    .with_help(format!("write `{op_name}<f32>(x)`")),
                );
                None
            }
        }
    }

    pub(crate) fn check_user_call(
        &mut self,
        callee: &Spanned<String>,
        generic_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        let lookup_name = callee
            .node
            .rsplit_once("::")
            .map_or(callee.node.as_str(), |(_, sym)| sym);
        let Some((callee_index, sig)) = self
            .signatures
            .iter()
            .enumerate()
            .find(|(_, s)| s.name == lookup_name)
        else {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0205",
                    format!("undefined function or builtin `{}`", callee.node),
                    callee.span,
                )
                .with_label(callee.span, "not found in scope")
                .with_help("check spelling, add a `use std::...;` import, or declare this function with `fn ...`"),
            );
            return None;
        };
        let sig: FnSignature = sig.clone();

        // Allow optional explicit dimension arguments on generic calls (e.g. `flash_attention<4>(q, k, v, s)`),
        // or infer all dimensions automatically from argument shapes when `<...>` is omitted.
        let mut explicit_dim_args: Vec<DimExpr> = Vec::new();
        if !generic_args.is_empty() {
            if generic_args.len() > sig.dim_params.len() {
                self.reject_generic_args(&callee.node, generic_args);
                return None;
            }
            for ga in generic_args {
                match ga {
                    GenericArg::Shape(s) if s.dims.len() == 1 => {
                        let d = crate::check::lower_dim_ast(
                            &s.dims[0],
                            &self.dim_map,
                            self.diagnostics,
                        )?;
                        explicit_dim_args.push(d);
                    }
                    _ => {
                        self.reject_generic_args(&callee.node, generic_args);
                        return None;
                    }
                }
            }
        }

        self.check_arity(&sig.name, sig.params.len(), args, call_span)?;

        let mut typed_args = Vec::with_capacity(args.len());
        let mut arg_tys = Vec::with_capacity(args.len());
        for arg in args {
            let (te, tt) = self.require_tensor_expr(arg, &sig.name)?;
            typed_args.push(te);
            arg_tys.push(tt);
        }

        let mut bindings: BTreeMap<DimVarId, DimExpr> = BTreeMap::new();
        if !explicit_dim_args.is_empty() {
            // Bind explicit `<[B]>` to trailing unconstrained dim params (or left-to-right if all specified).
            let start_idx = sig.dim_params.len().saturating_sub(explicit_dim_args.len());
            for (dp, val) in sig.dim_params[start_idx..].iter().zip(explicit_dim_args) {
                bindings.insert(dp.id, val);
            }
        }
        let mut ok = true;
        for ((param, actual), actual_ty) in sig.params.iter().zip(&typed_args).zip(&arg_tys) {
            if actual_ty.dtype != param.ty.dtype {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0203",
                        format!(
                            "dtype mismatch for parameter `{}` of `{}`: expected `{}`, found `{}`",
                            param.name, sig.name, param.ty.dtype, actual_ty.dtype
                        ),
                        actual.span,
                    )
                    .with_label(
                        actual.span,
                        format!("expected `{}`, found `{}`", param.ty.dtype, actual_ty.dtype),
                    )
                    .with_secondary_label(
                        param.span,
                        format!("parameter `{}` defined here", param.name),
                    )
                    .with_help(format!(
                        "pass a `{}` tensor or convert with `cast`/`unpack`",
                        param.ty.dtype
                    )),
                );
                ok = false;
            }
            if actual_ty.tier != param.ty.tier {
                let hint = actual_ty.tier.move_hint(param.ty.tier);
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0202",
                        format!(
                            "memory tier mismatch for parameter `{}` of `{}`: expected `{}`, found `{}`",
                            param.name, sig.name, param.ty.tier, actual_ty.tier
                        ),
                        actual.span,
                    )
                    .with_label(
                        actual.span,
                        format!("expected `{}`, found `{}`", param.ty.tier, actual_ty.tier),
                    )
                    .with_secondary_label(
                        param.span,
                        format!("parameter `{}` requires `{}`", param.name, param.ty.tier),
                    )
                    .with_help(hint),
                );
                ok = false;
            }
            if actual_ty.shape.rank() != param.ty.shape.rank() {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0201",
                        format!(
                            "rank mismatch for parameter `{}` of `{}`: expected rank {}, found rank {}",
                            param.name,
                            sig.name,
                            param.ty.shape.rank(),
                            actual_ty.shape.rank()
                        ),
                        actual.span,
                    )
                    .with_label(
                        actual.span,
                        format!(
                            "has shape `{}`, expected `{}`",
                            actual_ty.shape.format_with(self.dim_params),
                            param.ty.shape.format_with(&sig.dim_params)
                        ),
                    )
                    .with_help("match the tensor rank declared in the function signature"),
                );
                ok = false;
                continue;
            }
            for (pat_dim, act_dim) in param.ty.shape.dims().iter().zip(actual_ty.shape.dims()) {
                if !DimExpr::unify(pat_dim, act_dim, &mut bindings) {
                    let expected_fmt = format_partially_substituted(
                        &param.ty.shape,
                        &sig.dim_params,
                        &bindings,
                        self.dim_params,
                    );
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0201",
                            format!(
                                "shape mismatch for parameter `{}` of `{}`: expected `{}`, found `{}`",
                                param.name,
                                sig.name,
                                expected_fmt,
                                actual_ty.shape.format_with(self.dim_params)
                            ),
                            actual.span,
                        )
                        .with_label(
                            actual.span,
                            format!(
                                "expected shape `{}`, found `{}`",
                                expected_fmt,
                                actual_ty.shape.format_with(self.dim_params)
                            ),
                        )
                        .with_secondary_label(
                            param.span,
                            format!(
                                "parameter `{}` expects `{}`",
                                param.name,
                                param.ty.shape.format_with(&sig.dim_params)
                            ),
                        )
                        .with_help(
                            "align argument dimensions with the callee's symbolic shape constraints",
                        ),
                    );
                    ok = false;
                    break;
                }
            }
        }

        let mut dim_args = Vec::with_capacity(sig.dim_params.len());
        for dp in &sig.dim_params {
            if let Some(bound) = bindings.get(&dp.id) {
                dim_args.push(bound.clone());
            } else {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0201",
                        format!(
                            "could not infer symbolic dimension `{}` in call to `{}`",
                            dp.name, sig.name
                        ),
                        call_span,
                    )
                    .with_label(
                        call_span,
                        format!("dimension `{}` is unconstrained by arguments", dp.name),
                    )
                    .with_help(
                        "ensure every symbolic dimension parameter appears in at least one parameter shape",
                    ),
                );
                ok = false;
            }
        }
        if !ok {
            return None;
        }

        let Some(ret_ty) = sig.ret_type.substitute(&bindings) else {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0207",
                    format!(
                        "invalid dimension arithmetic when instantiating return shape of `{}`",
                        sig.name
                    ),
                    call_span,
                )
                .with_label(
                    call_span,
                    "return shape underflowed or failed exact division",
                )
                .with_help("check caller dimensions against callee shape expressions"),
            );
            return None;
        };

        Some(TypedExpr {
            kind: TypedExprKind::Call {
                callee_index,
                callee_name: sig.name,
                dim_args,
                args: typed_args,
            },
            ty: ret_ty,
            span: call_span,
        })
    }
}

fn format_partially_substituted(
    shape: &Shape,
    callee_params: &[DimParam],
    bindings: &BTreeMap<DimVarId, DimExpr>,
    caller_params: &[DimParam],
) -> String {
    let rendered = shape
        .dims()
        .iter()
        .map(|d| match d {
            DimExpr::Var(id) => {
                if let Some(bound) = bindings.get(id) {
                    bound.format_with(caller_params)
                } else {
                    d.format_with(callee_params)
                }
            }
            other => other.format_with(callee_params),
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{rendered}]")
}
