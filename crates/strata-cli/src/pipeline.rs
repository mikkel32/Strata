use strata_ir::{Module, lower_program};
use strata_syntax::{Diagnostic, parse};
use strata_types::check_program;

/// Compile a Strata source string through lexing, parsing, type/shape/tier checking,
/// lowering to `TensorIR`, and mandatory IR verification.
pub fn compile_source(filename: &str, source: &str, color: bool) -> Result<Module, String> {
    let ast = parse(source).map_err(|diags| render_all(&diags, filename, source, color))?;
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
