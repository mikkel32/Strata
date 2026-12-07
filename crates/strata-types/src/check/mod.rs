mod calls;
mod expr;
mod layout;
mod moe;
mod ops;

use std::collections::{HashMap, HashSet};

use strata_syntax::ast::{
    DimAst, DimAstKind, DimBinOp, FnAttrKind, FunctionDecl, JaggedTypeExpr, LetPattern, Program,
    ShapeExpr, StaticAssertOp, Stmt, TensorTypeExpr, TypeExpr,
};
use strata_syntax::{Diagnostic, Span};

use crate::dtype::DType;
use crate::shape::{DimExpr, DimParam, DimVarId, Shape};
use crate::tier::MemoryTier;
use crate::ty::{
    FnParam, FnSignature, JaggedType, TensorType, TypedExpr, TypedFunction, TypedPattern,
    TypedProgram, TypedStmt, ValueType,
};

/// Type-check an entire parsed Strata program, verifying all symbolic shapes,
/// element bitwidths (`f32`/`bf16`/`t1.58`/`i32`), memory-hierarchy tiers (`HBM`/`SRAM`/`REG`),
/// tuples, and bounded `for` loops.
pub fn check_program(program: &Program) -> Result<TypedProgram, Vec<Diagnostic>> {
    let mut diagnostics = Vec::new();
    let mut signatures = Vec::with_capacity(program.functions.len());
    let mut seen_fns: HashMap<&str, Span> = HashMap::new();

    for func in &program.functions {
        if let Some(&prev_span) = seen_fns.get(func.name.node.as_str()) {
            diagnostics.push(
                Diagnostic::error(
                    "E0208",
                    format!("duplicate function declaration `{}`", func.name.node),
                    func.name.span,
                )
                .with_label(func.name.span, "redefined here")
                .with_secondary_label(prev_span, "first defined here")
                .with_help("rename one of the conflicting functions"),
            );
            continue;
        }
        seen_fns.insert(func.name.node.as_str(), func.name.span);

        if let Some(sig) = lower_signature(func, &mut diagnostics) {
            signatures.push(sig);
        }
    }

    if !diagnostics.is_empty() {
        return Err(diagnostics);
    }

    let mut typed_functions = Vec::with_capacity(program.functions.len());
    for (func, sig) in program.functions.iter().zip(&signatures) {
        let mut checker = FnChecker::new(sig, &signatures, &mut diagnostics);
        if let Some(typed_fn) = checker.check_function(func) {
            typed_functions.push(typed_fn);
        }
    }

    if diagnostics.is_empty() {
        Ok(TypedProgram {
            functions: typed_functions,
        })
    } else {
        Err(diagnostics)
    }
}

fn lower_signature(func: &FunctionDecl, diagnostics: &mut Vec<Diagnostic>) -> Option<FnSignature> {
    let mut dim_params = Vec::with_capacity(func.dim_params.len());
    let mut dim_map: HashMap<String, DimVarId> = HashMap::new();

    for (idx, dp) in func.dim_params.iter().enumerate() {
        if dim_map.contains_key(&dp.node) {
            diagnostics.push(
                Diagnostic::error(
                    "E0208",
                    format!("duplicate dimension parameter `{}`", dp.node),
                    dp.span,
                )
                .with_label(dp.span, "declared more than once")
                .with_help("use distinct symbolic names in `<...>`"),
            );
            return None;
        }
        let Ok(id_raw) = u32::try_from(idx) else {
            diagnostics.push(Diagnostic::error(
                "E0207",
                "too many symbolic dimension parameters",
                dp.span,
            ));
            return None;
        };
        let id = DimVarId(id_raw);
        dim_map.insert(dp.node.clone(), id);
        dim_params.push(DimParam {
            id,
            name: dp.node.clone(),
            span: dp.span,
        });
    }

    let mut params = Vec::with_capacity(func.params.len());
    let mut seen_params: HashSet<&str> = HashSet::new();
    for p in &func.params {
        if !seen_params.insert(p.name.node.as_str()) {
            diagnostics.push(
                Diagnostic::error(
                    "E0208",
                    format!(
                        "duplicate parameter `{}` in function `{}`",
                        p.name.node, func.name.node
                    ),
                    p.name.span,
                )
                .with_label(p.name.span, "duplicate parameter name")
                .with_help("give every parameter a unique name"),
            );
            return None;
        }
        let ty = lower_tensor_type_expr(&p.ty, &dim_map, diagnostics)?;
        params.push(FnParam {
            name: p.name.node.clone(),
            ty,
            span: p.span,
        });
    }

    let ret_type = lower_value_type_expr(&func.ret_type, &dim_map, diagnostics)?;
    let is_step_megakernel = func
        .attrs
        .iter()
        .any(|a| matches!(a.kind, FnAttrKind::Step | FnAttrKind::Megakernel));
    let vram_cap_bytes = func.attrs.iter().find_map(|a| a.vram_cap_bytes);
    let mut targets = Vec::new();
    const VALID_TARGETS: &[&str] = &[
        "sm_75",
        "sm_80",
        "sm_89",
        "sm_90",
        "sm_90a",
        "sm_100a",
        "m6_metal4",
        "spirv",
        "spirv_coopmat",
        "cpu",
    ];
    for attr in &func.attrs {
        if attr.kind == FnAttrKind::Target {
            for t in &attr.targets {
                if !VALID_TARGETS.contains(&t.node.as_str()) {
                    diagnostics.push(
                        Diagnostic::error(
                            "E0209",
                            format!("unknown `@target` backend `{}`", t.node),
                            t.span,
                        )
                        .with_label(t.span, "unsupported hardware target")
                        .with_help(format!("supported targets: {}", VALID_TARGETS.join(", "))),
                    );
                    return None;
                }
                if !targets.contains(&t.node) {
                    targets.push(t.node.clone());
                }
            }
        }
    }
    Some(FnSignature {
        name: func.name.node.clone(),
        is_step_megakernel,
        vram_cap_bytes,
        targets,
        dim_params,
        params,
        ret_type,
        span: func.span,
    })
}

pub(crate) fn lower_value_type_expr(
    ty_expr: &TypeExpr,
    dim_map: &HashMap<String, DimVarId>,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<ValueType> {
    match ty_expr {
        TypeExpr::Tensor(t) => {
            lower_tensor_type_expr(t, dim_map, diagnostics).map(ValueType::Tensor)
        }
        TypeExpr::Jagged(j) => {
            lower_jagged_type_expr(j, dim_map, diagnostics).map(ValueType::Jagged)
        }
        TypeExpr::Tuple { elements, .. } => {
            let mut out = Vec::with_capacity(elements.len());
            for elem in elements {
                out.push(lower_tensor_type_expr(elem, dim_map, diagnostics)?);
            }
            Some(ValueType::Tuple(out))
        }
    }
}

pub(crate) fn lower_jagged_type_expr(
    ty_expr: &JaggedTypeExpr,
    dim_map: &HashMap<String, DimVarId>,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<JaggedType> {
    let dtype = DType::from_syntax(ty_expr.dtype.node);
    let num_experts = lower_dim_ast(&ty_expr.num_experts, dim_map, diagnostics)?;
    let hidden_dim = match &ty_expr.hidden_dim {
        Some(h) => Some(lower_dim_ast(h, dim_map, diagnostics)?),
        None => None,
    };
    let top_k = lower_dim_ast(&ty_expr.top_k, dim_map, diagnostics)?;
    let tier = ty_expr
        .tier
        .as_ref()
        .map_or(MemoryTier::Reg, |t| MemoryTier::from_syntax(t.node));
    Some(JaggedType {
        dtype,
        num_experts,
        hidden_dim,
        top_k,
        num_tokens: None,
        tier,
    })
}

pub(crate) fn lower_tensor_type_expr(
    ty_expr: &TensorTypeExpr,
    dim_map: &HashMap<String, DimVarId>,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<TensorType> {
    let dtype = DType::from_syntax(ty_expr.dtype.node);
    let tier = MemoryTier::from_syntax(ty_expr.tier.node);
    let shape = lower_shape_expr(&ty_expr.shape, dim_map, diagnostics)?;
    Some(TensorType::new(dtype, shape, tier))
}

pub(crate) fn lower_shape_expr(
    shape_expr: &ShapeExpr,
    dim_map: &HashMap<String, DimVarId>,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<Shape> {
    if shape_expr.dims.is_empty() {
        diagnostics.push(
            Diagnostic::error("E0207", "tensor shape cannot be empty", shape_expr.span)
                .with_label(shape_expr.span, "expected at least one positive dimension")
                .with_help("use a shape of rank >= 1 such as `[1]` or `[M, N]`"),
        );
        return None;
    }
    let mut dims = Vec::with_capacity(shape_expr.dims.len());
    for dim_ast in &shape_expr.dims {
        let dim = lower_dim_ast(dim_ast, dim_map, diagnostics)?;
        if dim.as_const() == Some(0) {
            diagnostics.push(
                Diagnostic::error(
                    "E0207",
                    "tensor dimension must be strictly positive (found `0`)",
                    dim_ast.span,
                )
                .with_label(dim_ast.span, "zero-sized dimension is illegal")
                .with_help("use a dimension >= 1"),
            );
            return None;
        }
        dims.push(dim);
    }
    Some(Shape::new(dims))
}

pub(crate) fn lower_dim_ast(
    dim: &DimAst,
    dim_map: &HashMap<String, DimVarId>,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<DimExpr> {
    match &dim.kind {
        DimAstKind::Const(v) => Some(DimExpr::constant(*v)),
        DimAstKind::Var(name) => {
            if let Some(&id) = dim_map.get(name) {
                Some(DimExpr::var(id))
            } else {
                diagnostics.push(
                    Diagnostic::error(
                        "E0205",
                        format!("undeclared symbolic dimension `{name}`"),
                        dim.span,
                    )
                    .with_label(
                        dim.span,
                        "not declared in function `<...>` dimension parameters",
                    )
                    .with_help(format!(
                        "add `{name}` to the function header, e.g. `fn f<{name}>(...)`"
                    )),
                );
                None
            }
        }
        DimAstKind::Binary { op, lhs, rhs } => {
            let l = lower_dim_ast(lhs, dim_map, diagnostics)?;
            let r = lower_dim_ast(rhs, dim_map, diagnostics)?;
            match op {
                DimBinOp::Add => Some(DimExpr::sum(l, r)),
                DimBinOp::Mul => Some(DimExpr::product(l, r)),
                DimBinOp::Sub => match DimExpr::checked_sub(l, r) {
                    Some(res) => Some(res),
                    None => {
                        diagnostics.push(
                            Diagnostic::error(
                                "E0207",
                                "dimension subtraction underflows below zero",
                                dim.span,
                            )
                            .with_label(dim.span, "negative dimension is illegal")
                            .with_help("ensure the left dimension is >= the right dimension"),
                        );
                        None
                    }
                },
                DimBinOp::Div => match DimExpr::checked_div(l, r) {
                    Some(res) => Some(res),
                    None => {
                        diagnostics.push(
                            Diagnostic::error(
                                "E0207",
                                "invalid or non-exact dimension division",
                                dim.span,
                            )
                            .with_label(dim.span, "divisor must be non-zero and divide evenly")
                            .with_help(
                                "use an exact integer divisor for compile-time shape algebra",
                            ),
                        );
                        None
                    }
                },
            }
        }
    }
}

pub(crate) struct FnChecker<'a> {
    pub(crate) sig: &'a FnSignature,
    pub(crate) dim_params: &'a [DimParam],
    pub(crate) dim_map: HashMap<String, DimVarId>,
    pub(crate) signatures: &'a [FnSignature],
    pub(crate) locals: HashMap<String, ValueType>,
    pub(crate) loop_vars: HashSet<String>,
    pub(crate) diagnostics: &'a mut Vec<Diagnostic>,
}

impl<'a> FnChecker<'a> {
    fn new(
        sig: &'a FnSignature,
        signatures: &'a [FnSignature],
        diagnostics: &'a mut Vec<Diagnostic>,
    ) -> Self {
        let mut dim_map = HashMap::new();
        for dp in &sig.dim_params {
            dim_map.insert(dp.name.clone(), dp.id);
        }
        let mut locals = HashMap::new();
        for p in &sig.params {
            locals.insert(p.name.clone(), ValueType::Tensor(p.ty.clone()));
        }
        Self {
            sig,
            dim_params: &sig.dim_params,
            dim_map,
            signatures,
            locals,
            loop_vars: HashSet::new(),
            diagnostics,
        }
    }

    fn check_function(&mut self, func: &FunctionDecl) -> Option<TypedFunction> {
        let mut typed_stmts = Vec::new();
        let mut return_expr: Option<TypedExpr> = None;

        for stmt in &func.body.stmts {
            if return_expr.is_some() {
                let stmt_span = match stmt {
                    Stmt::Let { span, .. }
                    | Stmt::Return { span, .. }
                    | Stmt::Yield { span, .. }
                    | Stmt::StaticAssert { span, .. } => *span,
                };
                self.diagnostics.push(
                    Diagnostic::error("E0208", "unreachable statement after `return`", stmt_span)
                        .with_label(stmt_span, "statements after `return` are not allowed")
                        .with_help("remove this statement or place it before `return`"),
                );
                continue;
            }
            match stmt {
                Stmt::Let {
                    pattern,
                    ty,
                    value,
                    span,
                } => {
                    if let Some(ts) = self.check_let_stmt(pattern, ty.as_ref(), value, *span) {
                        typed_stmts.push(ts);
                    }
                }
                Stmt::Return { value, .. } => {
                    if let Some(expr) = self.check_expr(value) {
                        self.check_expected_value_type(
                            &self.sig.ret_type,
                            &expr.ty,
                            expr.span,
                            func.ret_type.span(),
                            &format!("return value of `{}`", self.sig.name),
                        );
                        return_expr = Some(expr);
                    }
                }
                Stmt::Yield { span, .. } => {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0208",
                            "`yield` is only valid inside a `for` loop body",
                            *span,
                        )
                        .with_label(*span, "unexpected `yield` outside `for`")
                        .with_help("use `return` to return from a function"),
                    );
                }
                Stmt::StaticAssert {
                    lhs,
                    modulus,
                    op,
                    rhs,
                    message,
                    span,
                } => {
                    self.check_static_assert(lhs, modulus.as_ref(), *op, rhs, &message.node, *span);
                }
            }
        }

        let Some(ret_expr) = return_expr else {
            if self.diagnostics.is_empty() {
                self.diagnostics.push(
                    Diagnostic::error(
                        "E0208",
                        format!(
                            "function `{}` is missing a `return` statement",
                            self.sig.name
                        ),
                        func.body.span,
                    )
                    .with_label(
                        func.body.span,
                        format!(
                            "must return `{}`",
                            self.sig.ret_type.format_with(self.dim_params)
                        ),
                    )
                    .with_help("add `return <expr>;` at the end of the function body"),
                );
            }
            return None;
        };

        Some(TypedFunction {
            signature: self.sig.clone(),
            stmts: typed_stmts,
            return_expr: ret_expr,
        })
    }

    pub(crate) fn check_static_assert(
        &mut self,
        lhs: &DimAst,
        modulus: Option<&DimAst>,
        op: StaticAssertOp,
        rhs: &DimAst,
        message: &str,
        span: Span,
    ) {
        let Some(lhs_d) = lower_dim_ast(lhs, &self.dim_map, self.diagnostics) else {
            return;
        };
        let mod_d = match modulus {
            Some(m) => match lower_dim_ast(m, &self.dim_map, self.diagnostics) {
                Some(d) => Some(d),
                None => return,
            },
            None => None,
        };
        let Some(rhs_d) = lower_dim_ast(rhs, &self.dim_map, self.diagnostics) else {
            return;
        };

        // Zero modulus is always a compile-time error!
        if let Some(m) = &mod_d
            && m.as_const() == Some(0)
        {
            self.diagnostics.push(
                Diagnostic::error("E0210", "static_assert modulo by zero", span)
                    .with_label(span, "modulus must be > 0")
                    .with_help("use a positive alignment divisor such as `64` or `128`"),
            );
            return;
        }

        // 1. Constant folding check (exact compile-time evaluation)
        if let (Some(lv), Some(rv)) = (lhs_d.as_const(), rhs_d.as_const()) {
            let eff_l = if let Some(m) = &mod_d {
                if let Some(mv) = m.as_const() {
                    lv % mv
                } else {
                    return;
                }
            } else {
                lv
            };
            let ok = match op {
                StaticAssertOp::Eq => eff_l == rv,
                StaticAssertOp::Ne => eff_l != rv,
                StaticAssertOp::Lt => eff_l < rv,
                StaticAssertOp::Le => eff_l <= rv,
                StaticAssertOp::Gt => eff_l > rv,
                StaticAssertOp::Ge => eff_l >= rv,
            };
            if !ok {
                self.diagnostics.push(
                    Diagnostic::error("E0210", format!("static_assert failed: {message}"), span)
                        .with_label(
                            span,
                            format!(
                                "condition `{eff_l} {} {rv}` evaluated to false",
                                op.as_str()
                            ),
                        )
                        .with_help("adjust tensor/tile dimensions to satisfy the static contract"),
                );
            }
            return;
        }

        // 2. Symbolic algebraic contradiction check (when no `%` modulus is present)
        if mod_d.is_none() {
            let split_offset = |e: &DimExpr| -> (Vec<DimExpr>, u64) {
                match e {
                    DimExpr::Const(c) => (Vec::new(), *c),
                    DimExpr::Add(items) => {
                        let mut syms = Vec::new();
                        let mut c_sum = 0_u64;
                        for it in items {
                            if let DimExpr::Const(c) = it {
                                c_sum = c_sum.saturating_add(*c);
                            } else {
                                syms.push(it.clone());
                            }
                        }
                        syms.sort();
                        (syms, c_sum)
                    }
                    other => (vec![other.clone()], 0),
                }
            };
            let (l_sym, l_off) = split_offset(&lhs_d);
            let (r_sym, r_off) = split_offset(&rhs_d);
            if l_sym == r_sym {
                let ok = match op {
                    StaticAssertOp::Eq => l_off == r_off,
                    StaticAssertOp::Ne => l_off != r_off,
                    StaticAssertOp::Lt => l_off < r_off,
                    StaticAssertOp::Le => l_off <= r_off,
                    StaticAssertOp::Gt => l_off > r_off,
                    StaticAssertOp::Ge => l_off >= r_off,
                };
                if !ok {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0210",
                            format!("static_assert failed: {message}"),
                            span,
                        )
                        .with_label(
                            span,
                            format!(
                                "symbolic condition `{} {} {}` is unsatisfiable",
                                lhs_d.format_with(self.dim_params),
                                op.as_str(),
                                rhs_d.format_with(self.dim_params)
                            ),
                        )
                        .with_help("fix the symbolic dimension contract"),
                    );
                }
            }
        }
    }

    pub(crate) fn check_let_stmt(
        &mut self,
        pattern: &LetPattern,
        ty: Option<&TypeExpr>,
        value: &strata_syntax::ast::Expr,
        span: Span,
    ) -> Option<TypedStmt> {
        let val_expr = self.check_expr(value)?;
        let bound_ty = if let Some(ann) = ty {
            let expected_ty = lower_value_type_expr(ann, &self.dim_map, self.diagnostics)?;
            self.check_expected_value_type(
                &expected_ty,
                &val_expr.ty,
                val_expr.span,
                ann.span(),
                "let binding",
            );
            // Preserve inferred `num_tokens` on `Jagged` values when annotation matches.
            if matches!(
                (&expected_ty, &val_expr.ty),
                (ValueType::Jagged(_), ValueType::Jagged(_))
            ) {
                val_expr.ty.clone()
            } else {
                expected_ty
            }
        } else {
            val_expr.ty.clone()
        };

        let typed_pat = match pattern {
            LetPattern::Single(name) => {
                self.locals.insert(name.node.clone(), bound_ty.clone());
                TypedPattern::Single(name.node.clone())
            }
            LetPattern::Tuple(names, pat_span) => {
                let Some(elems) = bound_ty.as_tuple() else {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0203",
                            format!(
                                "cannot destructure non-tuple type `{}` into {} bindings",
                                bound_ty.format_with(self.dim_params),
                                names.len()
                            ),
                            *pat_span,
                        )
                        .with_label(*pat_span, "expected tuple value")
                        .with_help("use a single identifier `let x = ...;`"),
                    );
                    return None;
                };
                if elems.len() != names.len() {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0206",
                            format!(
                                "tuple destructuring arity mismatch: pattern has {} bindings, value has {}",
                                names.len(),
                                elems.len()
                            ),
                            *pat_span,
                        )
                        .with_label(*pat_span, format!("expected {} bindings", elems.len()))
                        .with_help("match the number of names in `let (a, b, ...) = ...;`"),
                    );
                    return None;
                }
                for (n, t) in names.iter().zip(elems) {
                    self.locals
                        .insert(n.node.clone(), ValueType::Tensor(t.clone()));
                }
                TypedPattern::Tuple(names.iter().map(|n| n.node.clone()).collect())
            }
        };

        Some(TypedStmt {
            pattern: typed_pat,
            ty: bound_ty,
            value: val_expr,
            span,
        })
    }
}
