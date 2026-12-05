use std::path::{Path, PathBuf};

use strata_ir::{Module, lower_program};
use strata_syntax::{Diagnostic, parse_with_imports};
use strata_types::check_program;

/// Collect module search roots (source file parent, current working directory, and ancestors containing `std/`).
#[must_use]
pub fn default_search_roots(filename: &str) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let file_path = Path::new(filename);
    if let Some(parent) = file_path.parent()
        && !parent.as_os_str().is_empty()
    {
        roots.push(parent.to_path_buf());
        for anc in parent.ancestors() {
            if anc.join("std").is_dir() {
                roots.push(anc.to_path_buf());
                break;
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.clone());
        for anc in cwd.ancestors() {
            if anc.join("std").is_dir() {
                roots.push(anc.to_path_buf());
                break;
            }
        }
    }
    roots
}

/// Compile a Strata source string through lexing, parsing (resolving `use std::...;` imports),
/// type/shape/tier checking, lowering to `TensorIR`, and mandatory IR verification.
pub fn compile_source(filename: &str, source: &str, color: bool) -> Result<Module, String> {
    let owned_roots = default_search_roots(filename);
    let root_refs: Vec<&Path> = owned_roots.iter().map(PathBuf::as_path).collect();
    let ast = parse_with_imports(source, &root_refs)
        .map_err(|diags| render_all(&diags, filename, source, color))?;
    let typed = check_program(&ast).map_err(|diags| render_all(&diags, filename, source, color))?;
    lower_program(&typed).map_err(|err| format!("internal compiler error ({filename}): {err}"))
}

#[must_use]
pub fn render_all(diags: &[Diagnostic], filename: &str, source: &str, color: bool) -> String {
    diags
        .iter()
        .map(|d| d.render(filename, source, color))
        .collect::<Vec<_>>()
        .join("\n")
}
