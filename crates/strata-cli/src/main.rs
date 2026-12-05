use std::env;
use std::fs;
use std::io::IsTerminal;
use std::process::ExitCode;

use strata_cli::compile_source;
use strata_codegen_cpu::run_function;
use strata_ir::print_module;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return ExitCode::from(2);
    };

    match cmd {
        "-h" | "--help" | "help" => {
            print_usage();
            ExitCode::SUCCESS
        }
        "check" => cmd_check(&args[1..]),
        "ir" => cmd_ir(&args[1..]),
        "run" => cmd_run(&args[1..]),
        "roofline" => {
            eprintln!(
                "error: `strata roofline` is not available in Phase 0 (scheduled for Phase 2: Static Roofline Diagnostics)."
            );
            ExitCode::from(2)
        }
        "bench" => {
            eprintln!(
                "error: `strata bench` is not available in Phase 0 (scheduled for Phase 4: PTX Codegen & Persistent Megakernels)."
            );
            ExitCode::from(2)
        }
        other => {
            eprintln!("error: unknown subcommand `{other}`\n");
            print_usage();
            ExitCode::from(2)
        }
    }
}

fn print_usage() {
    println!(
        "\
strata 0.1.0 (Phase 0 — CPU Reference Vertical Slice)

USAGE:
    strata check <file.str>              Parse, type/shape/tier-check, and verify TensorIR
    strata ir <file.str>                 Emit verified TensorIR SSA text
    strata run <file.str> [--fn <name>]  Execute on the deterministic CPU oracle (default: main)
    strata --help                        Show this help message"
    );
}

fn read_source_arg(rest: &[String], cmd_name: &str) -> Result<String, ExitCode> {
    if rest.len() != 1 {
        eprintln!("error: `strata {cmd_name}` expects exactly one `<file.str>` path");
        return Err(ExitCode::from(2));
    }
    Ok(rest[0].clone())
}

fn load_file(path: &str) -> Result<String, ExitCode> {
    fs::read_to_string(path).map_err(|err| {
        eprintln!("error: failed to read `{path}`: {err}");
        ExitCode::from(1)
    })
}

fn use_color() -> bool {
    std::io::stderr().is_terminal() && env::var_os("NO_COLOR").is_none()
}

fn cmd_check(rest: &[String]) -> ExitCode {
    let path = match read_source_arg(rest, "check") {
        Ok(p) => p,
        Err(code) => return code,
    };
    let source = match load_file(&path) {
        Ok(s) => s,
        Err(code) => return code,
    };

    match compile_source(&path, &source, use_color()) {
        Ok(module) => {
            println!(
                "ok: `{path}` verified ({} function(s), {} interned type(s))",
                module.functions.len(),
                module.types.len()
            );
            ExitCode::SUCCESS
        }
        Err(rendered) => {
            eprint!("{rendered}");
            ExitCode::from(1)
        }
    }
}

fn cmd_ir(rest: &[String]) -> ExitCode {
    let path = match read_source_arg(rest, "ir") {
        Ok(p) => p,
        Err(code) => return code,
    };
    let source = match load_file(&path) {
        Ok(s) => s,
        Err(code) => return code,
    };

    match compile_source(&path, &source, use_color()) {
        Ok(module) => {
            print!("{}", print_module(&module));
            ExitCode::SUCCESS
        }
        Err(rendered) => {
            eprint!("{rendered}");
            ExitCode::from(1)
        }
    }
}

fn cmd_run(rest: &[String]) -> ExitCode {
    let mut file_path: Option<String> = None;
    let mut entry_fn = "main".to_owned();
    let mut idx = 0;

    while idx < rest.len() {
        match rest[idx].as_str() {
            "--fn" => {
                let Some(name) = rest.get(idx + 1) else {
                    eprintln!("error: `--fn` requires a function name");
                    return ExitCode::from(2);
                };
                entry_fn = name.clone();
                idx += 2;
            }
            arg if arg.starts_with('-') => {
                eprintln!("error: unknown option `{arg}` for `strata run`");
                return ExitCode::from(2);
            }
            path => {
                if file_path.is_some() {
                    eprintln!("error: unexpected extra argument `{path}`");
                    return ExitCode::from(2);
                }
                file_path = Some(path.to_owned());
                idx += 1;
            }
        }
    }

    let Some(path) = file_path else {
        eprintln!("error: `strata run` requires a `<file.str>` path");
        return ExitCode::from(2);
    };
    let source = match load_file(&path) {
        Ok(s) => s,
        Err(code) => return code,
    };

    let module = match compile_source(&path, &source, use_color()) {
        Ok(m) => m,
        Err(rendered) => {
            eprint!("{rendered}");
            return ExitCode::from(1);
        }
    };

    match run_function(&module, &entry_fn, &[]) {
        Ok(result) => {
            println!("{result}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("runtime error: {err}");
            ExitCode::from(1)
        }
    }
}
