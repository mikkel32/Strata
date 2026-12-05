mod bench;
mod commands;

use std::env;
use std::fs;
use std::io::IsTerminal;
use std::process::ExitCode;

use strata_autodiff::{GradConfig, differentiate};
use strata_cli::compile_source;
use strata_codegen_cpu::run_function_value;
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
        "fmt" => commands::cmd_fmt(&args[1..], use_color()),
        "ir" => cmd_ir(&args[1..]),
        "grad" => cmd_grad(&args[1..]),
        "roofline" => commands::cmd_roofline(&args[1..], use_color()),
        "opt" => commands::cmd_opt(&args[1..], use_color()),
        "emit-ptx" => commands::cmd_emit_ptx(&args[1..], use_color()),
        "bench" => bench::cmd_bench(&args[1..], use_color()),
        "run" => cmd_run(&args[1..]),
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
strata 0.1.0 (Milestone 6 — Formatter, LSP & Head-to-Head Benchmark Suite)

USAGE:
    strata check <file.str>                                           Parse, check, and verify TensorIR
    strata fmt [--check|--write] <file.str...>                        Format Strata source canonically
    strata ir <file.str>                                              Emit verified TensorIR SSA text
    strata grad <file.str> [--fn <name>] [--vram-cap N]               Emit verified VJP TensorIR + remat report
    strata roofline <file.str> [--fn <name>] --target a100|h100|b200 [--dims M=...,K=...,N=...]
    strata opt <file.str> [--tile|--sched] [--target a100|h100|b200] [--dims ...]
    strata emit-ptx <file.str> --target sm_80|sm_90|sm_75 [--dims ...] Emit verified NVIDIA PTX 8.0+
    strata bench [suite_dir] [--format markdown|json] [--target ...]  Run measured CPU/CUDA benchmark suite
    strata run <file.str> [--fn <name>]                               Execute on CPU oracle (default: main)
    strata --help                                                     Show this help message"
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

fn cmd_grad(rest: &[String]) -> ExitCode {
    let mut file_path: Option<String> = None;
    let mut target_fn: Option<String> = None;
    let mut vram_cap: Option<u64> = None;
    let mut idx = 0;

    while idx < rest.len() {
        match rest[idx].as_str() {
            "--fn" => {
                let Some(name) = rest.get(idx + 1) else {
                    eprintln!("error: `--fn` requires a function name");
                    return ExitCode::from(2);
                };
                target_fn = Some(name.clone());
                idx += 2;
            }
            "--vram-cap" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--vram-cap` requires a byte budget integer");
                    return ExitCode::from(2);
                };
                match raw.parse::<u64>() {
                    Ok(bytes) => vram_cap = Some(bytes),
                    Err(_) => {
                        eprintln!("error: invalid `--vram-cap` integer `{raw}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            arg if arg.starts_with('-') => {
                eprintln!("error: unknown option `{arg}` for `strata grad`");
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
        eprintln!("error: `strata grad` requires a `<file.str>` path");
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

    let fn_name = match target_fn {
        Some(n) => n,
        None => module
            .functions
            .iter()
            .last()
            .map(|(_, f)| f.name.clone())
            .unwrap_or_else(|| "main".to_owned()),
    };

    let mut cfg = GradConfig::for_fn(fn_name);
    if let Some(cap) = vram_cap {
        cfg = cfg.with_vram_cap(cap);
    }

    match differentiate(&module, &cfg) {
        Ok((grad_mod, report)) => {
            println!(
                "// autodiff: @{} (wrt: [{}]) | baseline HBM: {} B | optimized HBM: {} B | simulated saved HBM: {} B | rematerialized ops: {}",
                report.grad_fn_name,
                report.wrt_param_names.join(", "),
                report.baseline_hbm_bytes,
                report.optimized_hbm_bytes,
                report.simulated_peak_saved_hbm_bytes,
                report.rematerialized_count
            );
            print!("{}", print_module(&grad_mod));
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("autodiff error: {err}");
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

    match run_function_value(&module, &entry_fn, &[]) {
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
