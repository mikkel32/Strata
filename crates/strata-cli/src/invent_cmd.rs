//! Milestone 77 — `strata invent` CLI subcommand (`#![forbid(unsafe_code)]`).
//!
//! Runs hardware-co-designed autonomous mathematical AST discovery live on NVIDIA silicon:
//! canonicalizes & deduplicates mutated equations, derives exact symbolic VJP via `strata-autodiff`,
//! compiles to 0-spill ELF64 CUBINs via `cuLink*`, runs CUDA Graph micro-training on held-out
//! corpus tokens, maintains a 2D MAP-Elites archive, and verifies finite-diff VJP parity on elites.

use std::path::PathBuf;
use std::process::ExitCode;

use strata_invent::{InventDomain, MicroBenchDims};
use strata_runtime::CudaSession;
use strata_runtime::invent_jit::InventJitEvaluator;

pub fn cmd_invent(rest: &[String]) -> ExitCode {
    let mut self_test = false;
    let mut mode = InventDomain::SequenceMixer;
    let mut budget: usize = 64;
    let mut micro_steps: usize = 12;
    let mut seed: u64 = 0x77_2026;
    let mut corpus_path: Option<PathBuf> = None;
    let mut emit_json = false;

    let mut idx = 0;
    while idx < rest.len() {
        match rest[idx].as_str() {
            "--self-test" => {
                self_test = true;
                idx += 1;
            }
            "--mode" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--mode` requires `block|optimizer|ttt-plasticity`");
                    return ExitCode::from(2);
                };
                mode = match raw.as_str() {
                    "block" => InventDomain::SequenceMixer,
                    "optimizer" => InventDomain::Optimizer,
                    "ttt-plasticity" => InventDomain::TttPlasticity,
                    other => {
                        eprintln!(
                            "error: unknown `--mode` `{other}` (expected `block`, `optimizer`, or `ttt-plasticity`)"
                        );
                        return ExitCode::from(2);
                    }
                };
                idx += 2;
            }
            "--budget" | "-n" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--budget` requires an integer >= 1");
                    return ExitCode::from(2);
                };
                match raw.parse::<usize>() {
                    Ok(v) if v >= 1 => budget = v,
                    _ => {
                        eprintln!("error: invalid `--budget` value `{raw}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--steps" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--steps` requires an integer >= 4");
                    return ExitCode::from(2);
                };
                match raw.parse::<usize>() {
                    Ok(v) if v >= 4 => micro_steps = v,
                    _ => {
                        eprintln!("error: invalid `--steps` value `{raw}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--seed" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--seed` requires an unsigned integer");
                    return ExitCode::from(2);
                };
                match raw.parse::<u64>() {
                    Ok(v) => seed = v,
                    Err(_) => {
                        eprintln!("error: invalid `--seed` value `{raw}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--corpus" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--corpus` requires a file path");
                    return ExitCode::from(2);
                };
                corpus_path = Some(PathBuf::from(raw));
                idx += 2;
            }
            "--json" => {
                emit_json = true;
                idx += 1;
            }
            other => {
                eprintln!(
                    "error: unknown `strata invent` argument `{other}`\n\
                     usage: strata invent [--self-test] [--mode block|optimizer|ttt-plasticity] [--budget 64] [--steps 12] [--seed N] [--corpus <txt>] [--json]"
                );
                return ExitCode::from(2);
            }
        }
    }

    if self_test && budget < 60 {
        budget = 64;
    }

    let session = match CudaSession::new(0) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error: live CUDA GPU required for `strata invent`: {err}");
            return ExitCode::from(1);
        }
    };
    let dims = MicroBenchDims::default();
    let eval = match InventJitEvaluator::new(&session, dims, corpus_path.as_deref()) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("error: failed to initialize `strata invent` JIT evaluator: {err}");
            return ExitCode::from(1);
        }
    };
    let report = match eval.run_discovery(mode, budget, micro_steps, seed) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("error: `strata invent` search failed: {err}");
            return ExitCode::from(1);
        }
    };

    if emit_json {
        let top_formula = report
            .top_elites
            .first()
            .map_or_else(|| "none".to_owned(), |e| e.graph.format_formula());
        let top_val = report
            .top_elites
            .first()
            .map_or(f64::INFINITY, |e| e.val_loss);
        let top_ipj = report
            .top_elites
            .first()
            .map_or(0.0, |e| e.intelligence_per_joule);
        println!(
            "{{\"gpu\":\"{}\",\"mode\":\"{}\",\"evaluated\":{},\"passed_0spill\":{},\"rejected_spill\":{},\"duplicates_skipped\":{},\"map_elites_bins\":{},\"elapsed_secs\":{:.3},\"baseline_val_loss\":{:.6},\"best_val_loss\":{:.6},\"best_ipj\":{:.4},\"elite_vjp_max_rel_err\":{:.6e},\"elite_gpu_cpu_max_err\":{:.6e},\"vram_delta_bytes\":{},\"best_formula\":{:?}}}",
            report.gpu_name,
            report.domain.label(),
            report.candidates_evaluated,
            report.candidates_passed_0spill,
            report.candidates_rejected_spill,
            report.duplicates_skipped,
            report.occupied_map_elites_bins,
            report.elapsed_secs,
            report.baseline_val_loss,
            top_val,
            top_ipj,
            report.elite_vjp_max_rel_err,
            report.elite_gpu_cpu_max_err,
            report.vram_delta_bytes,
            top_formula
        );
    } else {
        println!(
            "=== STRATA INVENT ({}) LIVE GPU DISCOVERY ({}) ===",
            report.domain.label(),
            report.gpu_name
        );
        println!(
            "  Evaluated : {} unique ASTs in {:.2}s ({:.1} ms/AST) | 0-spill passed={} | spill-rejected={} | dup-skipped={} | MAP-Elites bins={}",
            report.candidates_evaluated,
            report.elapsed_secs,
            (report.elapsed_secs * 1000.0) / (report.candidates_evaluated.max(1) as f64),
            report.candidates_passed_0spill,
            report.candidates_rejected_spill,
            report.duplicates_skipped,
            report.occupied_map_elites_bins
        );
        println!(
            "  Baseline  : held-out val_loss = {:.5} | Elite VJP finite-diff rel_err = {:.2e} | GPU-vs-CPU err = {:.2e} | VRAM delta = {} B",
            report.baseline_val_loss,
            report.elite_vjp_max_rel_err,
            report.elite_gpu_cpu_max_err,
            report.vram_delta_bytes
        );
        for (rank, e) in report.top_elites.iter().enumerate() {
            println!(
                "  [Elite #{}] val_loss={:.5} | IPJ={:+.3} | step={:.1} us | regs={} | spills={} B | mem={} B | {}",
                rank + 1,
                e.val_loss,
                e.intelligence_per_joule,
                e.step_us,
                e.max_regs,
                e.spills_bytes,
                e.memory_bytes,
                e.graph.format_formula()
            );
        }
    }

    if self_test
        && (report.candidates_evaluated < 60
            || report.elapsed_secs >= 20.0
            || report.elite_vjp_max_rel_err > 5e-3
            || report.vram_delta_bytes != 0)
    {
        eprintln!(
            "FAIL: `strata invent --self-test` contract violated (evaluated={}, elapsed={:.2}s, vjp_rel={:.2e}, vram_delta={})",
            report.candidates_evaluated,
            report.elapsed_secs,
            report.elite_vjp_max_rel_err,
            report.vram_delta_bytes
        );
        return ExitCode::from(1);
    }

    ExitCode::SUCCESS
}
