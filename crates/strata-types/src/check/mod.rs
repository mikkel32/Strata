mod calls;
mod expr;
mod ops;

use std::collections::{HashMap, HashSet};

use strata_syntax::ast::{
    DimAst, DimAstKind, DimBinOp, FunctionDecl, Program, ShapeExpr, Stmt, TypeExpr,
};
use strata_syntax::{Diagnostic, Span};

use crate::dtype::DType;
use crate::shape::{DimExpr, DimParam, DimVarId, Shape};
use crate::tier::MemoryTier;
use crate::ty::{
    FnParam, FnSignature, TensorType, TypedExpr, TypedFunction, TypedProgram, TypedStmt,
};

/// Type-check an entire parsed Strata program, verifying all symbolic shapes,
/// element bitwidths (`f32`/`bf16`/`t1.58`), and memory-hierarchy tiers (`HBM`/`SRAM`/`REG`).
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
        let ty = lower_type_expr(&p.ty, &dim_map, diagnostics)?;
        params.push(FnParam {
            name: p.name.node.clone(),
            ty,
            span: p.span,
        });
    }

    let ret_type = lower_type_expr(&func.ret_type, &dim_map, diagnostics)?;
    Some(FnSignature {
        name: func.name.node.clone(),
        dim_params,
        params,
        ret_type,
        span: func.span,
    })
}

pub(crate) fn lower_type_expr(
    ty_expr: &TypeExpr,
    dim_map: &HashMap<String, DimVarId>,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<TensorType> {
    let dtype = DType::from_syntax(ty_expr.dtype.node);
    let tier = MemoryTier::from_syntax(ty_expr.tier.node);
    let shape = lower_shape_expr(&ty_expr.shape, dim_map, diagnostics)?;
    Some(TensorType::new(dtype, shape, tier))
}

fn lower_shape_expr(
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

fn lower_dim_ast(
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
    pub(crate) locals: HashMap<String, TensorType>,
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
            locals.insert(p.name.clone(), p.ty.clone());
        }
        Self {
            sig,
            dim_params: &sig.dim_params,
            dim_map,
            signatures,
            locals,
            diagnostics,
        }
    }

    fn check_function(&mut self, func: &FunctionDecl) -> Option<TypedFunction> {
        let mut typed_stmts = Vec::new();
        let mut return_expr: Option<TypedExpr> = None;

        for stmt in &func.body.stmts {
            if return_expr.is_some() {
                let stmt_span = match stmt {
                    Stmt::Let { span, .. } | Stmt::Return { span, .. } => *span,
                };
                self.diagnostics.push(
                    Diagnostic::error("E0208", "unreachable statement after `return`", stmt_span)
                        .with_label(
                            stmt_span,
                            "statements after `return` are not allowed in Phase 0",
                        )
                        .with_help("remove this statement or place it before `return`"),
                );
                continue;
            }
            match stmt {
                Stmt::Let {
                    name,
                    ty,
                    value,
                    span,
                } => {
                    let Some(val_expr) = self.check_expr(value) else {
                        continue;
                    };
                    let bound_ty = if let Some(ann) = ty {
                        let Some(expected_ty) =
                            lower_type_expr(ann, &self.dim_map, self.diagnostics)
                        else {
                            continue;
                        };
                        self.check_expected_type(
                            &expected_ty,
                            &val_expr.ty,
                            val_expr.span,
                            ann.span,
                            &format!("binding `{}`", name.node),
                        );
                        expected_ty
                    } else {
                        val_expr.ty.clone()
                    };
                    self.locals.insert(name.node.clone(), bound_ty.clone());
                    typed_stmts.push(TypedStmt {
                        name: name.node.clone(),
                        ty: bound_ty,
                        value: val_expr,
                        span: *span,
                    });
                }
                Stmt::Return { value, .. } => {
                    if let Some(expr) = self.check_expr(value) {
                        self.check_expected_type(
                            &self.sig.ret_type,
                            &expr.ty,
                            expr.span,
                            func.ret_type.span,
                            &format!("return value of `{}`", self.sig.name),
                        );
                        return_expr = Some(expr);
                    }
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
}
