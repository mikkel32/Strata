use std::collections::BTreeMap;

use strata_syntax::ast::{DTypeSyntax, Expr};
use strata_syntax::{Diagnostic, Span, Spanned};

use crate::check::FnChecker;
use crate::dtype::DType;
use crate::shape::{DimExpr, DimParam, DimVarId, Shape};
use crate::ty::{FnSignature, TypedExpr, TypedExprKind};

impl<'a> FnChecker<'a> {
    pub(crate) fn check_cast(
        &mut self,
        type_args: &[Spanned<DTypeSyntax>],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        let target_spanned = self.expect_single_type_arg("cast", type_args, call_span)?;
        let target = DType::from_syntax(target_spanned.node);
        self.check_arity("cast", 1, args, call_span)?;
        let input = self.check_expr(&args[0])?;

        let mut ok = self.require_reg("cast", &input);
        if !input.ty.dtype.is_compute_capable() {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0204",
                    format!("cannot `cast` packed type `{}` directly", input.ty.dtype),
                    input.span,
                )
                .with_label(input.span, "packed ternary tensor requires explicit unpack")
                .with_help("use `unpack<f32>(x)` or `unpack<bf16>(x)` to unpack `t1.58` tensors"),
            );
            ok = false;
        }
        if !target.is_compute_capable() {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0204",
                    format!("cannot `cast` to packed type `{target}`"),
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
        let out_ty = input.ty.with_dtype(target);
        Some(TypedExpr {
            kind: TypedExprKind::Cast {
                input: Box::new(input),
                target,
            },
            ty: out_ty,
            span: call_span,
        })
    }

    pub(crate) fn check_unpack(
        &mut self,
        type_args: &[Spanned<DTypeSyntax>],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        let target_spanned = self.expect_single_type_arg("unpack", type_args, call_span)?;
        let target = DType::from_syntax(target_spanned.node);
        self.check_arity("unpack", 1, args, call_span)?;
        let input = self.check_expr(&args[0])?;

        let mut ok = self.require_reg("unpack", &input);
        if input.ty.dtype != DType::T1_58 {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0203",
                    format!("`unpack` expects `t1.58` input, found `{}`", input.ty.dtype),
                    input.span,
                )
                .with_label(
                    input.span,
                    format!("dtype `{}` (expected `t1.58`)", input.ty.dtype),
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
        let out_ty = input.ty.with_dtype(target);
        Some(TypedExpr {
            kind: TypedExprKind::UnpackT158 {
                input: Box::new(input),
                target,
            },
            ty: out_ty,
            span: call_span,
        })
    }

    pub(crate) fn check_pack_t158(
        &mut self,
        type_args: &[Spanned<DTypeSyntax>],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_type_args("pack_t158", type_args);
        self.check_arity("pack_t158", 1, args, call_span)?;
        let input = self.check_expr(&args[0])?;
        let mut ok = self.require_reg("pack_t158", &input);
        ok &= self.require_compute_dtype("pack_t158", &input);
        if !ok {
            return None;
        }
        let out_ty = input.ty.with_dtype(DType::T1_58);
        Some(TypedExpr {
            kind: TypedExprKind::PackT158 {
                input: Box::new(input),
            },
            ty: out_ty,
            span: call_span,
        })
    }

    fn expect_single_type_arg(
        &mut self,
        op_name: &str,
        type_args: &[Spanned<DTypeSyntax>],
        call_span: Span,
    ) -> Option<Spanned<DTypeSyntax>> {
        if type_args.len() != 1 {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0206",
                    format!(
                        "`{op_name}` requires exactly 1 dtype argument, found {}",
                        type_args.len()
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
        Some(type_args[0].clone())
    }

    pub(crate) fn check_user_call(
        &mut self,
        callee: &Spanned<String>,
        type_args: &[Spanned<DTypeSyntax>],
        args: &[Expr],
        call_span: Span,
    ) -> Option<TypedExpr> {
        self.reject_type_args(&callee.node, type_args);
        let Some((callee_index, sig)) = self
            .signatures
            .iter()
            .enumerate()
            .find(|(_, s)| s.name == callee.node)
        else {
            self.diagnostics.push(
                Diagnostic::error(
                    "E0205",
                    format!("undefined function or builtin `{}`", callee.node),
                    callee.span,
                )
                .with_label(callee.span, "not found in scope")
                .with_help("check spelling or declare this function with `fn ...`"),
            );
            return None;
        };
        let sig: FnSignature = sig.clone();

        self.check_arity(&sig.name, sig.params.len(), args, call_span)?;

        let mut typed_args = Vec::with_capacity(args.len());
        for arg in args {
            typed_args.push(self.check_expr(arg)?);
        }

        let mut bindings: BTreeMap<DimVarId, DimExpr> = BTreeMap::new();
        let mut ok = true;
        for (param, actual) in sig.params.iter().zip(&typed_args) {
            if actual.ty.dtype != param.ty.dtype {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0203",
                        format!(
                            "dtype mismatch for parameter `{}` of `{}`: expected `{}`, found `{}`",
                            param.name, sig.name, param.ty.dtype, actual.ty.dtype
                        ),
                        actual.span,
                    )
                    .with_label(
                        actual.span,
                        format!("expected `{}`, found `{}`", param.ty.dtype, actual.ty.dtype),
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
            if actual.ty.tier != param.ty.tier {
                let hint = actual.ty.tier.move_hint(param.ty.tier);
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0202",
                        format!(
                            "memory tier mismatch for parameter `{}` of `{}`: expected `{}`, found `{}`",
                            param.name, sig.name, param.ty.tier, actual.ty.tier
                        ),
                        actual.span,
                    )
                    .with_label(
                        actual.span,
                        format!("expected `{}`, found `{}`", param.ty.tier, actual.ty.tier),
                    )
                    .with_secondary_label(
                        param.span,
                        format!("parameter `{}` requires `{}`", param.name, param.ty.tier),
                    )
                    .with_help(hint),
                );
                ok = false;
            }
            if actual.ty.shape.rank() != param.ty.shape.rank() {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0201",
                        format!(
                            "rank mismatch for parameter `{}` of `{}`: expected rank {}, found rank {}",
                            param.name,
                            sig.name,
                            param.ty.shape.rank(),
                            actual.ty.shape.rank()
                        ),
                        actual.span,
                    )
                    .with_label(
                        actual.span,
                        format!(
                            "has shape `{}`, expected `{}`",
                            actual.ty.shape.format_with(self.dim_params),
                            param.ty.shape.format_with(&sig.dim_params)
                        ),
                    )
                    .with_help("match the tensor rank declared in the function signature"),
                );
                ok = false;
                continue;
            }
            for (pat_dim, act_dim) in param.ty.shape.dims().iter().zip(actual.ty.shape.dims()) {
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
                                actual.ty.shape.format_with(self.dim_params)
                            ),
                            actual.span,
                        )
                        .with_label(
                            actual.span,
                            format!(
                                "expected shape `{}`, found `{}`",
                                expected_fmt,
                                actual.ty.shape.format_with(self.dim_params)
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
