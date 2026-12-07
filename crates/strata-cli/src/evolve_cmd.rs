//! Milestone 63 — `strata evolve <file.str>` CLI subcommand (`#![forbid(unsafe_code)]`).
//!
//! Launches Thompson-Sampling evolutionary self-compilation on live NVIDIA silicon:
//! cold Gen-0 scalar baseline -> evolved Tensor Core + Split-K + fence-elided + reg-tuned winner,
//! gated by `strata_ir::verify`, `cuLink*` 0-spill verification, and live FP64 numerical parity,
//! persisting winning plans into `.strata-cache/evolved_plans.json`.

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use strata_cli::compile_source;
use strata_runtime::CudaSession;
use strata_runtime::evolve_runner::evolve_str_workload_live;

pub fn cmd_evolve(rest: &[String], use_color: bool) -> ExitCode {
    let mut file_path: Option<String> = None;
    let mut generations: usize = 6;
    let mut m: u32 = 512;
    let mut k: u32 = 512;
    let mut n: u32 = 512;
    let mut cache_path = PathBuf::from(".strata-cache/evolved_plans.json");
    let mut emit_json = false;

    let mut idx = 0;
    while idx < rest.len() {
        match rest[idx].as_str() {
            "--generations" | "-g" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--generations` requires an integer");
                    return ExitCode::from(2);
                };
                match raw.parse::<usize>() {
                    Ok(v) if v >= 1 => generations = v,
                    _ => {
                        eprintln!("error: invalid `--generations` value `{raw}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--dims" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--dims` requires `M=...,K=...,N=...`");
                    return ExitCode::from(2);
                };
                if let Err(msg) = parse_mkn_dims(raw, &mut m, &mut k, &mut n) {
                    eprintln!("error: {msg}");
                    return ExitCode::from(2);
                }
                idx += 2;
            }
            "--cache" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--cache` requires a file path");
                    return ExitCode::from(2);
                };
                cache_path = PathBuf::from(raw);
                idx += 2;
            }
            "--json" => {
                emit_json = true;
                idx += 1;
            }
            other if other.starts_with('-') => {
                eprintln!("error: unknown `strata evolve` flag `{other}`");
                return ExitCode::from(2);
            }
            path => {
                if file_path.is_some() {
                    eprintln!("error: unexpected extra positional argument `{path}`");
                    return ExitCode::from(2);
                }
                file_path = Some(path.to_owned());
                idx += 1;
            }
        }
    }

    let Some(path) = file_path else {
        eprintln!(
            "error: usage: strata evolve <file.str> [--generations 6] [--dims M=512,K=512,N=512] [--cache <path>] [--json]"
        );
        return ExitCode::from(2);
    };

    let source = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error: failed to read `{path}`: {err}");
            return ExitCode::from(1);
        }
    };

    let module = match compile_source(&path, &source, use_color) {
        Ok(m) => m,
        Err(rendered) => {
            eprint!("{rendered}");
            return ExitCode::from(1);
        }
    };

    let session = match CudaSession::new(0) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error: live CUDA GPU required for `strata evolve`: {err}");
            return ExitCode::from(1);
        }
    };

    match evolve_str_workload_live(
        &session,
        &path,
        &module,
        m,
        k,
        n,
        generations,
        Some(&cache_path),
    ) {
        Ok(report) => {
            let r = &report.record;
            if emit_json {
                let esc_w = r.workload.replace('\\', "\\\\").replace('"', "\\\"");
                let esc_g = r.gpu_name.replace('\\', "\\\\").replace('"', "\\\"");
                println!(
                    "{{\"workload\":\"{esc_w}\",\"gpu\":\"{esc_g}\",\"shape\":[{},{},{}],\"baseline_us\":{:.2},\"evolved_us\":{:.2},\"speedup\":{:.3},\"winning_gene\":\"{}\",\"generations\":{},\"spills_bytes\":{},\"parity_max_err\":{:.6e},\"barriers_elided\":{},\"candidates_evaluated\":{},\"candidates_pruned\":{}}}",
                    r.m,
                    r.k,
                    r.n,
                    r.baseline_us,
                    r.evolved_us,
                    r.speedup,
                    r.winning_gene,
                    r.generations,
                    r.spills_bytes,
                    r.parity_max_err,
                    report.barriers_elided,
                    report.candidates_evaluated,
                    report.candidates_pruned
                );
            } else {
                println!(
                    "strata evolve: `{}` on {} | shape={}x{}x{} | gens={}",
                    r.workload, r.gpu_name, r.m, r.k, r.n, r.generations
                );
                println!("  Gen-0 cold baseline : {:>8.2} us", r.baseline_us);
                println!(
                    "  Evolved winner      : {:>8.2} us ({:.2}x speedup) [{}]",
                    r.evolved_us, r.speedup, r.winning_gene
                );
                println!(
                    "  Verification        : IR=OK | spills={} B | max_err={:.3e} | evaluated={} | pruned={}",
                    r.spills_bytes,
                    r.parity_max_err,
                    report.candidates_evaluated,
                    report.candidates_pruned
                );
                println!("  Cache saved         : {}", cache_path.display());
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: `strata evolve` failed: {err}");
            ExitCode::from(1)
        }
    }
}

fn parse_mkn_dims(raw: &str, m: &mut u32, k: &mut u32, n: &mut u32) -> Result<(), String> {
    for part in raw.split(',') {
        let Some((key, val)) = part.split_once('=') else {
            return Err(format!("expected KEY=VAL in `--dims`, got `{part}`"));
        };
        let parsed = val
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("invalid integer `{val}` in `--dims`"))?;
        if parsed == 0 {
            return Err(format!("dimension `{key}` must be > 0"));
        }
        match key.trim() {
            "M" | "m" | "B" => *m = parsed,
            "K" | "k" | "D" => *k = parsed,
            "N" | "n" | "H" => *n = parsed,
            other => return Err(format!("unknown dim `{other}` (expected M, K, N)")),
        }
    }
    Ok(())
}
