use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use crate::ast::{FunctionDecl, Program};
use crate::diagnostic::Diagnostic;
use crate::parser::parse;

/// Parse a Strata program and recursively resolve `use std::...;` module imports from `search_roots`.
///
/// Deduplicates repeated imports, detects cyclic imports, and merges imported functions before
/// the root file's declarations so both `nn::rmsnorm(...)` and `rmsnorm(...)` resolve cleanly.
pub fn parse_with_imports(
    source: &str,
    search_roots: &[&Path],
) -> Result<Program, Vec<Diagnostic>> {
    let root_prog = parse(source)?;
    if root_prog.uses.is_empty() {
        return Ok(root_prog);
    }

    let mut loaded_files: HashSet<PathBuf> = HashSet::new();
    let mut visiting: HashSet<PathBuf> = HashSet::new();
    let mut imported_fns: Vec<FunctionDecl> = Vec::new();
    let mut seen_fn_names: HashSet<String> = root_prog
        .functions
        .iter()
        .map(|f| f.name.node.clone())
        .collect();
    let mut diagnostics = Vec::new();

    for use_decl in &root_prog.uses {
        load_use_path(
            use_decl,
            search_roots,
            &mut loaded_files,
            &mut visiting,
            &mut imported_fns,
            &mut seen_fn_names,
            &mut diagnostics,
        );
    }

    if !diagnostics.is_empty() {
        return Err(diagnostics);
    }

    let mut all_fns = imported_fns;
    all_fns.extend(root_prog.functions);
    Ok(Program {
        uses: root_prog.uses,
        functions: all_fns,
    })
}

fn load_use_path(
    use_decl: &crate::ast::UseDecl,
    search_roots: &[&Path],
    loaded_files: &mut HashSet<PathBuf>,
    visiting: &mut HashSet<PathBuf>,
    imported_fns: &mut Vec<FunctionDecl>,
    seen_fn_names: &mut HashSet<String>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let segs: Vec<&str> = use_decl.path.iter().map(|s| s.node.as_str()).collect();
    let Some(resolved) = find_module_file(&segs, search_roots) else {
        let joined = segs.join("::");
        diagnostics.push(
            Diagnostic::error(
                "E0105",
                format!("cannot resolve module import `{joined}`"),
                use_decl.span,
            )
            .with_label(use_decl.span, format!("module `{joined}` not found"))
            .with_help(
                "available stdlib modules: `use std::nn;`, `use std::quant;`, `use std::optim;`",
            ),
        );
        return;
    };

    let canonical = fs::canonicalize(&resolved).unwrap_or(resolved);
    if loaded_files.contains(&canonical) {
        return;
    }
    if !visiting.insert(canonical.clone()) {
        diagnostics.push(
            Diagnostic::error("E0106", "cyclic module import detected", use_decl.span)
                .with_label(use_decl.span, "cyclic `use` import")
                .with_help("remove circular `use` dependencies between modules"),
        );
        return;
    }

    let Ok(mod_src) = fs::read_to_string(&canonical) else {
        diagnostics.push(
            Diagnostic::error(
                "E0105",
                format!("failed to read module `{}`", canonical.display()),
                use_decl.span,
            )
            .with_label(use_decl.span, "unreadable module file"),
        );
        visiting.remove(&canonical);
        return;
    };

    match parse(&mod_src) {
        Ok(mod_prog) => {
            for sub_use in &mod_prog.uses {
                load_use_path(
                    sub_use,
                    search_roots,
                    loaded_files,
                    visiting,
                    imported_fns,
                    seen_fn_names,
                    diagnostics,
                );
            }
            for func in mod_prog.functions {
                if seen_fn_names.insert(func.name.node.clone()) {
                    imported_fns.push(func);
                }
            }
        }
        Err(errs) => {
            for err in errs {
                diagnostics.push(
                    Diagnostic::error(
                        err.code,
                        format!(
                            "in imported module `{}`: {}",
                            canonical.display(),
                            err.message
                        ),
                        use_decl.span,
                    )
                    .with_label(use_decl.span, "imported here"),
                );
            }
        }
    }

    visiting.remove(&canonical);
    loaded_files.insert(canonical);
}

/// Resolve a `use a::b;` module path to its `.str` source file on disk, if present.
#[must_use]
pub fn resolve_use_file(segs: &[&str], search_roots: &[&Path]) -> Option<PathBuf> {
    find_module_file(segs, search_roots)
}

fn find_module_file(segs: &[&str], search_roots: &[&Path]) -> Option<PathBuf> {
    if segs.is_empty() {
        return None;
    }
    // Try full path `a/b/c.str` first, then parent module `a/b.str` (for `use std::nn::rmsnorm;`).
    let mut candidates = Vec::new();
    let mut full = PathBuf::new();
    for s in segs {
        full.push(s);
    }
    full.set_extension("str");
    candidates.push(full);

    if segs.len() >= 2 {
        let mut parent = PathBuf::new();
        for s in &segs[..segs.len() - 1] {
            parent.push(s);
        }
        parent.set_extension("str");
        candidates.push(parent);
    }

    for root in search_roots {
        for rel in &candidates {
            let cand = root.join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}
