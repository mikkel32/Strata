//! `strata dream` — Autonomous Verifier-Guided Self-Play, Test-Time Repair & Contrastive RLVR Sleep.
//!
//! Orchestrates verifiable self-play cycles on `GENESIS-3` / `Strata-3` checkpoints:
//! 1. Generates cold solutions (`pass@1`) and executes real sandboxed verifiers
//!    (`python`, `rustc --edition 2021`, `strata check`, exact numerical evaluator).
//! 2. Feeds exact failure diagnostics back into Living-Weight context for test-time repair (`pass@repair`).
//! 3. Consolidates verified `(y_pos, y_neg)` contrastive pairs via `consolidate_rlvr_cycle_v3`
//!    strictly projected through General Activation SVD Null-Space + Cumulative Fisher EWC +
//!    Immutable Base-Brain KL Pin + Fisher-protected 0-VRAM Host Engram.

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

fn print_dream_usage() {
    println!(
        "\
strata dream — Autonomous Verifier-Guided Self-Play & Contrastive Zero-Forgetting RLVR Sleep

USAGE:
    strata dream --self-test
    strata dream [--model <brain.pt>] [--cycles <N>] [--replay <val_fineweb.bin>]
                 [--out <dream_out.stpk>] [--report <report.json>]
"
    );
}

fn locate_python_bin() -> &'static str {
    if Path::new(".venv-torch/Scripts/python.exe").is_file() {
        ".venv-torch/Scripts/python.exe"
    } else if Path::new(".venv-torch/bin/python").is_file() {
        ".venv-torch/bin/python"
    } else {
        "python"
    }
}

pub fn cmd_dream(args: &[String]) -> ExitCode {
    let mut self_test = false;
    let mut model_path: Option<PathBuf> = None;
    let mut replay_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut report_path: Option<PathBuf> = None;
    let mut cycles: usize = 5;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" | "help" => {
                print_dream_usage();
                return ExitCode::SUCCESS;
            }
            "--self-test" => {
                self_test = true;
                i += 1;
            }
            "--model" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--model` requires a path");
                    return ExitCode::from(2);
                };
                model_path = Some(PathBuf::from(v));
                i += 2;
            }
            "--replay" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--replay` requires a path");
                    return ExitCode::from(2);
                };
                replay_path = Some(PathBuf::from(v));
                i += 2;
            }
            "--out" | "-o" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--out` requires an output `.stpk` path");
                    return ExitCode::from(2);
                };
                out_path = Some(PathBuf::from(v));
                i += 2;
            }
            "--report" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--report` requires a JSON path");
                    return ExitCode::from(2);
                };
                report_path = Some(PathBuf::from(v));
                i += 2;
            }
            "--cycles" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--cycles` requires an integer >= 1");
                    return ExitCode::from(2);
                };
                match v.parse::<usize>() {
                    Ok(c) if c >= 1 => cycles = c,
                    _ => {
                        eprintln!("error: invalid `--cycles` value `{v}`");
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            other => {
                eprintln!("error: unknown argument `{other}` for `strata dream`");
                print_dream_usage();
                return ExitCode::from(2);
            }
        }
    }

    let python = locate_python_bin();
    let script = Path::new("python/strata_torch/dream.py");
    if !script.is_file() {
        eprintln!(
            "error: missing `{}` (run from Strata repository root)",
            script.display()
        );
        return ExitCode::from(1);
    }

    let mut cmd = Command::new(python);
    cmd.arg("-u").arg(script);
    if self_test {
        cmd.arg("--self-test");
    } else {
        cmd.arg("--cycles").arg(cycles.to_string());
        if let Some(m) = &model_path {
            cmd.arg("--model").arg(m);
        }
        if let Some(r) = &replay_path {
            cmd.arg("--replay").arg(r);
        }
        if let Some(o) = &out_path {
            cmd.arg("--out").arg(o);
        }
        if let Some(rp) = &report_path {
            cmd.arg("--report").arg(rp);
        }
    }

    match cmd.status() {
        Ok(st) if st.success() => ExitCode::SUCCESS,
        Ok(st) => ExitCode::from(st.code().map_or(1, |c| c as u8)),
        Err(e) => {
            eprintln!("error: failed launching `{python}` for `strata dream`: {e}");
            ExitCode::from(1)
        }
    }
}
