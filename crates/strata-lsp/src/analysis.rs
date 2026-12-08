use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use strata_ir::lower_program;
use strata_roofline::{GpuTarget, analyze_function};
use strata_syntax::ast::{Expr, ExprKind, FunctionDecl, LetPattern, Program, Stmt};
use strata_syntax::{Diagnostic, Severity, Span, parse, parse_with_imports, resolve_use_file};
use strata_types::{
    DType, DimParam, TypedExpr, TypedExprKind, TypedStmt, ValueType, check_program,
};

use crate::json::JsonValue;
use crate::protocol::{LineIndex, Position, Range, path_to_uri, uri_to_path};

/// Resolved target location for `textDocument/definition`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefLocation {
    pub uri: String,
    pub range: Range,
}

#[derive(Debug, Clone)]
struct SpanHover {
    span: Span,
    markdown: String,
}

#[derive(Debug, Clone)]
struct SpanDef {
    span: Span,
    target: DefLocation,
}

/// Complete analyzed snapshot of an open Strata document.
#[derive(Debug, Clone)]
pub struct DocumentAnalysis {
    pub uri: String,
    pub text: String,
    pub line_index: LineIndex,
    pub diagnostics: Vec<JsonValue>,
    hovers: Vec<SpanHover>,
    defs: Vec<SpanDef>,
}

impl DocumentAnalysis {
    #[must_use]
    pub fn hover_at(&self, pos: Position) -> Option<(String, Range)> {
        let offset = self.line_index.position_to_offset(&self.text, pos);
        let best = self
            .hovers
            .iter()
            .filter(|h| h.span.start <= offset && offset <= h.span.end && h.span.end > h.span.start)
            .min_by_key(|h| h.span.end - h.span.start)?;
        Some((
            best.markdown.clone(),
            self.line_index.span_to_range(&self.text, best.span),
        ))
    }

    #[must_use]
    pub fn definition_at(&self, pos: Position) -> Option<DefLocation> {
        let offset = self.line_index.position_to_offset(&self.text, pos);
        let best = self
            .defs
            .iter()
            .filter(|d| d.span.start <= offset && offset <= d.span.end && d.span.end > d.span.start)
            .min_by_key(|d| d.span.end - d.span.start)?;
        Some(best.target.clone())
    }
}

/// Compile, type-check, lower, and statically roofline-analyze a document for LSP queries.
#[must_use]
pub fn analyze_document(uri: &str, text: &str, workspace_roots: &[PathBuf]) -> DocumentAnalysis {
    let line_index = LineIndex::new(text);
    let search_roots = collect_search_roots(uri, workspace_roots);
    let root_refs: Vec<&Path> = search_roots.iter().map(PathBuf::as_path).collect();

    let local_ast = match parse(text) {
        Ok(ast) => ast,
        Err(errs) => {
            let diagnostics = errs
                .iter()
                .map(|d| diagnostic_to_lsp(d, &line_index, text))
                .collect();
            return DocumentAnalysis {
                uri: uri.to_owned(),
                text: text.to_owned(),
                line_index,
                diagnostics,
                hovers: Vec::new(),
                defs: Vec::new(),
            };
        }
    };

    let mut hovers = Vec::new();
    let mut defs = Vec::new();
    let mut imported_fn_locs: HashMap<String, DefLocation> = HashMap::new();

    // Index `use` statements and imported stdlib function definitions for cross-file go-to-definition.
    for u in &local_ast.uses {
        let segs: Vec<&str> = u.path.iter().map(|s| s.node.as_str()).collect();
        if let Some(mod_path) = resolve_use_file(&segs, &root_refs) {
            let canonical = fs::canonicalize(&mod_path).unwrap_or(mod_path);
            let mod_uri = path_to_uri(&canonical);
            defs.push(SpanDef {
                span: u.span,
                target: DefLocation {
                    uri: mod_uri.clone(),
                    range: Range {
                        start: Position {
                            line: 0,
                            character: 0,
                        },
                        end: Position {
                            line: 0,
                            character: 0,
                        },
                    },
                },
            });
            let mod_alias = segs.last().copied().unwrap_or("");
            if let Ok(mod_src) = fs::read_to_string(&canonical)
                && let Ok(mod_ast) = parse(&mod_src)
            {
                let mod_lines = LineIndex::new(&mod_src);
                for f in &mod_ast.functions {
                    let loc = DefLocation {
                        uri: mod_uri.clone(),
                        range: mod_lines.span_to_range(&mod_src, f.name.span),
                    };
                    imported_fn_locs.insert(f.name.node.clone(), loc.clone());
                    if !mod_alias.is_empty() {
                        imported_fn_locs.insert(format!("{mod_alias}::{}", f.name.node), loc);
                    }
                }
            }
        }
    }

    let full_ast = match parse_with_imports(text, &root_refs) {
        Ok(ast) => ast,
        Err(errs) => {
            let diagnostics = errs
                .iter()
                .map(|d| diagnostic_to_lsp(d, &line_index, text))
                .collect();
            return DocumentAnalysis {
                uri: uri.to_owned(),
                text: text.to_owned(),
                line_index,
                diagnostics,
                hovers,
                defs,
            };
        }
    };

    let typed = match check_program(&full_ast) {
        Ok(t) => t,
        Err(errs) => {
            let diagnostics = errs
                .iter()
                .map(|d| diagnostic_to_lsp(d, &line_index, text))
                .collect();
            return DocumentAnalysis {
                uri: uri.to_owned(),
                text: text.to_owned(),
                line_index,
                diagnostics,
                hovers,
                defs,
            };
        }
    };

    let ir_module = match lower_program(&typed) {
        Ok(m) => Some(m),
        Err(err) => {
            let diag = Diagnostic::error(
                "E0300",
                format!("IR lowering failed: {err}"),
                Span::new(0, 0),
            );
            let diagnostics = vec![diagnostic_to_lsp(&diag, &line_index, text)];
            return DocumentAnalysis {
                uri: uri.to_owned(),
                text: text.to_owned(),
                line_index,
                diagnostics,
                hovers,
                defs,
            };
        }
    };

    let mut local_fn_locs: HashMap<String, DefLocation> = HashMap::new();
    let local_fn_names: HashSet<&str> = local_ast
        .functions
        .iter()
        .map(|f| f.name.node.as_str())
        .collect();
    for f in &local_ast.functions {
        local_fn_locs.insert(
            f.name.node.clone(),
            DefLocation {
                uri: uri.to_owned(),
                range: line_index.span_to_range(text, f.name.span),
            },
        );
    }

    let mut lsp_diags = Vec::new();

    // Build roofline summaries + hover + definition tables for every local function.
    for (local_fn, typed_fn) in match_local_functions(&local_ast, &typed.functions, &local_fn_names)
    {
        let dim_params = &typed_fn.signature.dim_params;
        let mut default_dims = BTreeMap::new();
        for dp in dim_params {
            default_dims.insert(dp.name.clone(), 1024_u64);
        }

        let mut fn_hover = format!(
            "```strata\nfn {}({}) -> {}\n```",
            typed_fn.signature.name,
            typed_fn
                .signature
                .params
                .iter()
                .map(|p| format!("{}: {}", p.name, p.ty.format_with(dim_params)))
                .collect::<Vec<_>>()
                .join(", "),
            typed_fn.signature.ret_type.format_with(dim_params)
        );
        if typed_fn.signature.is_step_megakernel {
            fn_hover.push_str("\n\n**Attribute:** `@step` persistent megakernel");
            if let Some(cap) = typed_fn.signature.vram_cap_bytes {
                fn_hover.push_str(&format!(" (`vram_cap: {cap}` bytes)"));
            }
        }
        if !typed_fn.signature.targets.is_empty() {
            fn_hover.push_str(&format!(
                "\n\n**Targets (`@target`):** `{}`",
                typed_fn.signature.targets.join(", ")
            ));
        }
        if let Some(module) = &ir_module
            && let Ok(report) = analyze_function(
                module,
                &typed_fn.signature.name,
                GpuTarget::A100,
                &default_dims,
            )
        {
            fn_hover.push_str(&format!(
                "\n\n**Static Roofline (A100-80GB-SXM):**\n- FLOPs: `{}`\n- HBM Traffic: `{}` bytes\n- Arithmetic Intensity: `{:.2}` FLOP/byte\n- Bottleneck: `{:?}`",
                report.total_flops,
                report.hbm_bytes_total,
                report.arithmetic_intensity,
                report.bottleneck
            ));
            for warn in &report.warnings {
                if warn.span.end <= text.len() {
                    lsp_diags.push(diagnostic_to_lsp(warn, &line_index, text));
                }
            }
        }

        hovers.push(SpanHover {
            span: local_fn.name.span,
            markdown: fn_hover,
        });

        let mut var_defs: HashMap<String, DefLocation> = HashMap::new();
        for (ast_p, ty_p) in local_fn.params.iter().zip(&typed_fn.signature.params) {
            let loc = DefLocation {
                uri: uri.to_owned(),
                range: line_index.span_to_range(text, ast_p.name.span),
            };
            var_defs.insert(ast_p.name.node.clone(), loc);
            hovers.push(SpanHover {
                span: ast_p.name.span,
                markdown: format_value_hover(
                    &ast_p.name.node,
                    &ValueType::Tensor(ty_p.ty.clone()),
                    dim_params,
                ),
            });
        }

        index_block_defs(
            &local_fn.body.stmts,
            &typed_fn.stmts,
            &typed_fn.return_expr,
            uri,
            text,
            &line_index,
            dim_params,
            &mut var_defs,
            &local_fn_locs,
            &imported_fn_locs,
            &mut hovers,
            &mut defs,
        );
    }

    DocumentAnalysis {
        uri: uri.to_owned(),
        text: text.to_owned(),
        line_index,
        diagnostics: lsp_diags,
        hovers,
        defs,
    }
}

fn match_local_functions<'a>(
    local_ast: &'a Program,
    typed_fns: &'a [strata_types::TypedFunction],
    local_names: &HashSet<&str>,
) -> Vec<(&'a FunctionDecl, &'a strata_types::TypedFunction)> {
    let mut by_name: HashMap<&str, &strata_types::TypedFunction> = HashMap::new();
    for tf in typed_fns {
        if local_names.contains(tf.signature.name.as_str()) {
            by_name.insert(tf.signature.name.as_str(), tf);
        }
    }
    let mut pairs = Vec::new();
    for lf in &local_ast.functions {
        if let Some(&tf) = by_name.get(lf.name.node.as_str()) {
            pairs.push((lf, tf));
        }
    }
    pairs
}

#[allow(clippy::too_many_arguments)]
fn index_block_defs(
    ast_stmts: &[Stmt],
    typed_stmts: &[TypedStmt],
    return_expr: &TypedExpr,
    uri: &str,
    text: &str,
    line_index: &LineIndex,
    dim_params: &[DimParam],
    var_defs: &mut HashMap<String, DefLocation>,
    local_fn_locs: &HashMap<String, DefLocation>,
    imported_fn_locs: &HashMap<String, DefLocation>,
    hovers: &mut Vec<SpanHover>,
    defs: &mut Vec<SpanDef>,
) {
    let mut typed_idx = 0;
    for stmt in ast_stmts {
        match stmt {
            Stmt::Let { pattern, value, .. } => {
                if let Some(tstmt) = typed_stmts.get(typed_idx) {
                    typed_idx += 1;
                    index_expr_pair(
                        value,
                        &tstmt.value,
                        uri,
                        text,
                        line_index,
                        dim_params,
                        var_defs,
                        local_fn_locs,
                        imported_fn_locs,
                        hovers,
                        defs,
                    );
                    match pattern {
                        LetPattern::Single(name) => {
                            let loc = DefLocation {
                                uri: uri.to_owned(),
                                range: line_index.span_to_range(text, name.span),
                            };
                            var_defs.insert(name.node.clone(), loc);
                            hovers.push(SpanHover {
                                span: name.span,
                                markdown: format_value_hover(&name.node, &tstmt.ty, dim_params),
                            });
                        }
                        LetPattern::Tuple(names, _) => {
                            if let Some(elems) = tstmt.ty.as_tuple() {
                                for (name, elem_ty) in names.iter().zip(elems) {
                                    let loc = DefLocation {
                                        uri: uri.to_owned(),
                                        range: line_index.span_to_range(text, name.span),
                                    };
                                    var_defs.insert(name.node.clone(), loc);
                                    hovers.push(SpanHover {
                                        span: name.span,
                                        markdown: format_value_hover(
                                            &name.node,
                                            &ValueType::Tensor(elem_ty.clone()),
                                            dim_params,
                                        ),
                                    });
                                }
                            }
                        }
                    }
                }
            }
            Stmt::Return { value, .. } | Stmt::Yield { value, .. } => {
                index_expr_pair(
                    value,
                    return_expr,
                    uri,
                    text,
                    line_index,
                    dim_params,
                    var_defs,
                    local_fn_locs,
                    imported_fn_locs,
                    hovers,
                    defs,
                );
            }
            Stmt::StaticAssert { message, span, .. } => {
                hovers.push(SpanHover {
                    span: *span,
                    markdown: format!(
                        "**Compile-Time Shape Contract (`static_assert`)**\n\n- Status: `VERIFIED`\n- Message: `{}`\n- Runtime overhead: `0 bytes / 0 cycles`",
                        message.node
                    ),
                });
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn index_expr_pair(
    ast_expr: &Expr,
    typed_expr: &TypedExpr,
    uri: &str,
    text: &str,
    line_index: &LineIndex,
    dim_params: &[DimParam],
    var_defs: &HashMap<String, DefLocation>,
    local_fn_locs: &HashMap<String, DefLocation>,
    imported_fn_locs: &HashMap<String, DefLocation>,
    hovers: &mut Vec<SpanHover>,
    defs: &mut Vec<SpanDef>,
) {
    hovers.push(SpanHover {
        span: ast_expr.span,
        markdown: format_expr_hover(&typed_expr.ty, dim_params),
    });

    if let ExprKind::Ident(name) = &ast_expr.kind
        && let Some(target) = var_defs.get(name)
    {
        defs.push(SpanDef {
            span: ast_expr.span,
            target: target.clone(),
        });
    }

    if let ExprKind::Call { callee, args, .. } = &ast_expr.kind {
        if let Some(target) = local_fn_locs
            .get(&callee.node)
            .or_else(|| imported_fn_locs.get(&callee.node))
        {
            defs.push(SpanDef {
                span: callee.span,
                target: target.clone(),
            });
        }
        let child_typed = extract_typed_children(&typed_expr.kind);
        for (a, t) in args.iter().zip(child_typed) {
            index_expr_pair(
                a,
                t,
                uri,
                text,
                line_index,
                dim_params,
                var_defs,
                local_fn_locs,
                imported_fn_locs,
                hovers,
                defs,
            );
        }
        return;
    }

    match (&ast_expr.kind, &typed_expr.kind) {
        (
            ExprKind::Binary { lhs, rhs, .. },
            TypedExprKind::Binary {
                lhs: tl, rhs: tr, ..
            },
        )
        | (ExprKind::Binary { lhs, rhs, .. }, TypedExprKind::MatMul { lhs: tl, rhs: tr }) => {
            index_expr_pair(
                lhs,
                tl,
                uri,
                text,
                line_index,
                dim_params,
                var_defs,
                local_fn_locs,
                imported_fn_locs,
                hovers,
                defs,
            );
            index_expr_pair(
                rhs,
                tr,
                uri,
                text,
                line_index,
                dim_params,
                var_defs,
                local_fn_locs,
                imported_fn_locs,
                hovers,
                defs,
            );
        }
        (ExprKind::Unary { operand, .. }, TypedExprKind::Unary { input, .. }) => {
            index_expr_pair(
                operand,
                input,
                uri,
                text,
                line_index,
                dim_params,
                var_defs,
                local_fn_locs,
                imported_fn_locs,
                hovers,
                defs,
            );
        }
        (ExprKind::Tuple(elems), TypedExprKind::Tuple(telems)) => {
            for (e, te) in elems.iter().zip(telems) {
                index_expr_pair(
                    e,
                    te,
                    uri,
                    text,
                    line_index,
                    dim_params,
                    var_defs,
                    local_fn_locs,
                    imported_fn_locs,
                    hovers,
                    defs,
                );
            }
        }
        (
            ExprKind::ForLoop { inits, body, .. },
            TypedExprKind::ForLoop {
                inits: tinits,
                body_stmts,
                yield_values,
                ..
            },
        ) => {
            let mut inner_defs = var_defs.clone();
            for (init, (_, tinit)) in inits.iter().zip(tinits) {
                index_expr_pair(
                    &init.value,
                    tinit,
                    uri,
                    text,
                    line_index,
                    dim_params,
                    var_defs,
                    local_fn_locs,
                    imported_fn_locs,
                    hovers,
                    defs,
                );
                let loc = DefLocation {
                    uri: uri.to_owned(),
                    range: line_index.span_to_range(text, init.name.span),
                };
                inner_defs.insert(init.name.node.clone(), loc);
                hovers.push(SpanHover {
                    span: init.name.span,
                    markdown: format_value_hover(&init.name.node, &tinit.ty, dim_params),
                });
            }
            if let Some(first_yield) = yield_values.first() {
                index_block_defs(
                    &body.stmts,
                    body_stmts,
                    first_yield,
                    uri,
                    text,
                    line_index,
                    dim_params,
                    &mut inner_defs,
                    local_fn_locs,
                    imported_fn_locs,
                    hovers,
                    defs,
                );
            }
        }
        _ => {}
    }
}

fn extract_typed_children(kind: &TypedExprKind) -> Vec<&TypedExpr> {
    match kind {
        TypedExprKind::MoveTier { src, .. }
        | TypedExprKind::Unary { input: src, .. }
        | TypedExprKind::Reduce { input: src, .. }
        | TypedExprKind::Broadcast { input: src, .. }
        | TypedExprKind::Reshape { input: src, .. }
        | TypedExprKind::Transpose { input: src, .. }
        | TypedExprKind::Slice { input: src, .. }
        | TypedExprKind::Cast { input: src, .. }
        | TypedExprKind::UnpackT158 { input: src, .. }
        | TypedExprKind::PackT158 { input: src, .. }
        | TypedExprKind::UnpackSubByte { input: src, .. }
        | TypedExprKind::PackSubByte { input: src, .. }
        | TypedExprKind::RouteTopK { logits: src, .. }
        | TypedExprKind::Collective { input: src, .. }
        | TypedExprKind::Fwht { input: src, .. } => vec![src.as_ref()],
        TypedExprKind::MatMul { lhs, rhs }
        | TypedExprKind::Binary { lhs, rhs, .. }
        | TypedExprKind::Concat { lhs, rhs, .. }
        | TypedExprKind::GroupedMatMul { lhs, rhs } => vec![lhs.as_ref(), rhs.as_ref()],
        TypedExprKind::Gather { src, indices, .. } => vec![src.as_ref(), indices.as_ref()],
        TypedExprKind::JaggedGather { src, route }
        | TypedExprKind::JaggedScatterAdd { src, route } => vec![src.as_ref(), route.as_ref()],
        TypedExprKind::ScatterAdd {
            dst, indices, src, ..
        } => vec![dst.as_ref(), indices.as_ref(), src.as_ref()],
        TypedExprKind::Call { args, .. } => args.iter().collect(),
        TypedExprKind::Tuple(elems) => elems.iter().collect(),
        TypedExprKind::Var(_)
        | TypedExprKind::ConstTensor(_)
        | TypedExprKind::Fill(_)
        | TypedExprKind::ForLoop { .. } => Vec::new(),
    }
}

fn dtype_bitwidth_desc(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "32-bit IEEE float (`f32`)",
        DType::Bf16 => "16-bit bfloat16 (`bf16`)",
        DType::Fp8E4m3 => "8-bit OCP E4M3FN float (`fp8_e4m3`, max 448.0)",
        DType::Fp8E5m2 => "8-bit IEEE E5M2 float (`fp8_e5m2`, max 57344.0)",
        DType::T1_58 => "1.58-bit packed ternary (`t1.58`, 5 trits/byte)",
        DType::U2 => "2-bit packed unsigned integer (`u2`, 4 vals/byte)",
        DType::Fp4 => "4-bit E2M1 block-scaled float (`fp4`, 2 vals/byte)",
        DType::I32 => "32-bit signed integer (`i32`)",
        DType::BitPlane { .. } => {
            "Exact residual bit-plane decomposed weight (`W = W_base (VRAM) + dW_res (Host/NVMe)`)"
        }
        DType::ProceduralWeight { .. } => {
            "On-the-fly procedurally synthesized weight (`W = sum_p (A_p x B_p) + U V^T + gamma * MicroHash`, 0 dense HBM reads)"
        }
    }
}

fn format_value_hover(name: &str, ty: &ValueType, dim_params: &[DimParam]) -> String {
    format!(
        "```strata\n{name}: {}\n```\n\n{}",
        ty.format_with(dim_params),
        format_type_details(ty)
    )
}

fn format_expr_hover(ty: &ValueType, dim_params: &[DimParam]) -> String {
    format!(
        "```strata\n{}\n```\n\n{}",
        ty.format_with(dim_params),
        format_type_details(ty)
    )
}

fn format_type_details(ty: &ValueType) -> String {
    match ty {
        ValueType::Tensor(t) => format!(
            "- **Element Type:** {}\n- **Memory Tier:** `{}`",
            dtype_bitwidth_desc(t.dtype),
            t.tier
        ),
        ValueType::Jagged(j) => format!(
            "- **Element Type:** {}\n- **Memory Tier:** `{}`\n- **Sparse Layout:** Zero-padding CSR `Jagged` routed tensor",
            dtype_bitwidth_desc(j.dtype),
            j.tier
        ),
        ValueType::Tuple(elems) => {
            format!("- **Tuple Arity:** {} tensors", elems.len())
        }
    }
}

fn diagnostic_to_lsp(diag: &Diagnostic, line_index: &LineIndex, text: &str) -> JsonValue {
    let severity = match diag.severity {
        Severity::Error => 1,
        Severity::Warning => 2,
    };
    let mut msg = diag.message.clone();
    if let Some(help) = &diag.help {
        msg.push_str("\nhelp: ");
        msg.push_str(help);
    }
    JsonValue::obj(vec![
        ("range", line_index.span_to_range(text, diag.span).to_json()),
        ("severity", JsonValue::Int(severity)),
        ("code", JsonValue::Str(diag.code.to_owned())),
        ("source", JsonValue::Str("strata".to_owned())),
        ("message", JsonValue::Str(msg)),
    ])
}

fn collect_search_roots(uri: &str, workspace_roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(path) = uri_to_path(uri)
        && let Some(parent) = path.parent()
    {
        roots.push(parent.to_path_buf());
        for anc in parent.ancestors() {
            if anc.join("std").is_dir() {
                roots.push(anc.to_path_buf());
                break;
            }
        }
    }
    for root in workspace_roots {
        roots.push(root.clone());
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    roots
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lsp_hover_reports_lang2_target_and_static_assert() {
        let src = r#"@target(sm_80, m6_metal4, spirv_coopmat, cpu)
fn fused_linear<M, K, N>(a: Tensor<f32, [M, K], HBM>, b: Tensor<f32, [K, N], HBM>) -> Tensor<f32, [M, N], HBM> {
    static_assert(128 % 64 == 0, "head_dim must be multiple of 64");
    let ar = load_reg(load_sram(a));
    let br = load_reg(load_sram(b));
    return store_hbm(store_sram(ar @ br));
}
"#;
        let analysis = analyze_document("file:///lang2.str", src, &[]);
        // Roofline warnings (severity 2) are allowed; zero syntax/type/IR errors (severity 1)!
        let has_errors = analysis
            .diagnostics
            .iter()
            .any(|d| d.to_json_string().contains("\"severity\":1"));
        assert!(!has_errors, "unexpected errors: {:?}", analysis.diagnostics);
        let (fn_hover, _) = analysis
            .hover_at(Position {
                line: 1,
                character: 5,
            })
            .expect("function hover");
        assert!(fn_hover.contains("sm_80, m6_metal4, spirv_coopmat, cpu"));
        let (sa_hover, _) = analysis
            .hover_at(Position {
                line: 2,
                character: 8,
            })
            .expect("static_assert hover");
        assert!(sa_hover.contains("VERIFIED"));
        assert!(sa_hover.contains("head_dim must be multiple of 64"));
    }
}
