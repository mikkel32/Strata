//! Milestone 70 — `strata draft-fit` CLI Subcommand.
//!
//! Distills a compact 1-layer Eagle-3 / FR-Spec parallel hidden-state drafter directly on device
//! for ANY `.stpk` checkpoint + text corpus and packs `strata_draft.*` weights cleanly into the
//! output `.stpk` archive!

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use strata_runtime::draft_fit::{DraftFitConfig, eval_draft_fit_live, train_draft_fit_from_stpk};
use strata_runtime::model_loader::StpkFile;

pub fn cmd_draft_fit(args: &[String]) -> ExitCode {
    let mut model_path: Option<PathBuf> = None;
    let mut corpus_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut report_path: Option<PathBuf> = None;
    let mut cfg = DraftFitConfig::default();
    let mut eval_prompt: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                return ExitCode::SUCCESS;
            }
            "--model" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--model` requires a `.stpk` path");
                    return ExitCode::from(2);
                };
                model_path = Some(PathBuf::from(v));
                i += 2;
            }
            "--corpus" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--corpus` requires a text file path");
                    return ExitCode::from(2);
                };
                corpus_path = Some(PathBuf::from(v));
                i += 2;
            }
            "--out" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--out` requires an output `.stpk` path");
                    return ExitCode::from(2);
                };
                out_path = Some(PathBuf::from(v));
                i += 2;
            }
            "--report" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--report` requires a JSON output path");
                    return ExitCode::from(2);
                };
                report_path = Some(PathBuf::from(v));
                i += 2;
            }
            "--rank" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("error: `--rank` requires a positive integer");
                    return ExitCode::from(2);
                };
                cfg.rank = v;
                i += 2;
            }
            "--steps" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("error: `--steps` requires a positive integer");
                    return ExitCode::from(2);
                };
                cfg.steps = v;
                i += 2;
            }
            "--lr" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f32>().ok()) else {
                    eprintln!("error: `--lr` requires a float");
                    return ExitCode::from(2);
                };
                cfg.lr = v;
                i += 2;
            }
            "--max-tokens" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("error: `--max-tokens` requires a positive integer");
                    return ExitCode::from(2);
                };
                cfg.max_corpus_tokens = v;
                i += 2;
            }
            "--eval-prompt" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--eval-prompt` requires text");
                    return ExitCode::from(2);
                };
                eval_prompt = Some(v.clone());
                i += 2;
            }
            other => {
                eprintln!("error: unknown `strata draft-fit` option `{other}`");
                print_help();
                return ExitCode::from(2);
            }
        }
    }

    let (Some(model_p), Some(corpus_p), Some(out_p)) = (model_path, corpus_path, out_path) else {
        eprintln!("error: `strata draft-fit` requires `--model`, `--corpus`, and `--out`");
        print_help();
        return ExitCode::from(2);
    };

    let corpus_text = match fs::read_to_string(&corpus_p) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: failed reading corpus `{}`: {e}", corpus_p.display());
            return ExitCode::from(1);
        }
    };
    let mut stpk = match StpkFile::read_from_path(&model_p) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed loading `{}`: {e}", model_p.display());
            return ExitCode::from(1);
        }
    };

    let (drafter, rep) = match train_draft_fit_from_stpk(&stpk, &corpus_text, &cfg) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("error: `strata draft-fit` failed: {e}");
            return ExitCode::from(1);
        }
    };
    drafter.pack_into_stpk(&mut stpk);
    if let Err(e) = stpk.write_to_path(&out_p) {
        eprintln!("error: failed writing `{}`: {e}", out_p.display());
        return ExitCode::from(1);
    }

    println!(
        "ok: `strata draft-fit` distilled 1-layer Eagle-3/FR-Spec drafter -> `{}`\n\
         \tD={} | rank={} | short_vocab={} | corpus_toks={} | steps={} | drafter={:.2} MiB\n\
         \tloss: {:.4} -> {:.4} | train_top1={:.1}% | extract={:.1} ms | train={:.1} ms",
        out_p.display(),
        rep.hidden_size,
        rep.rank,
        rep.short_vocab,
        rep.corpus_tokens,
        rep.steps,
        rep.drafter_bytes as f64 / 1_048_576.0,
        rep.initial_loss,
        rep.final_loss,
        rep.train_top1_acc * 100.0,
        rep.extract_ms,
        rep.train_ms,
    );

    if let Some(prompt) = eval_prompt {
        match eval_draft_fit_live(&out_p, &prompt, 48, 5) {
            Ok(ev) => {
                println!(
                    "\tlive_eval: parity={} | accept={:.1}% | AL={:.2} | standalone={:.1} tok/s | draft-fit={:.1} tok/s ({:.2}x)",
                    ev.exact_greedy_parity,
                    ev.acceptance_rate * 100.0,
                    ev.avg_acceptance_length,
                    ev.standalone_tps,
                    ev.draft_fit_tps,
                    ev.speedup,
                );
            }
            Err(e) => {
                eprintln!("warning: live eval skipped: {e}");
            }
        }
    }

    if let Some(rp) = report_path {
        let json = format!(
            "{{\n  \"hidden_size\": {},\n  \"rank\": {},\n  \"short_vocab\": {},\n  \"corpus_tokens\": {},\n  \"steps\": {},\n  \"initial_loss\": {:.6},\n  \"final_loss\": {:.6},\n  \"train_top1_acc\": {:.4},\n  \"extract_ms\": {:.2},\n  \"train_ms\": {:.2},\n  \"drafter_bytes\": {}\n}}\n",
            rep.hidden_size,
            rep.rank,
            rep.short_vocab,
            rep.corpus_tokens,
            rep.steps,
            rep.initial_loss,
            rep.final_loss,
            rep.train_top1_acc,
            rep.extract_ms,
            rep.train_ms,
            rep.drafter_bytes,
        );
        if let Err(e) = fs::write(&rp, json) {
            eprintln!("error: failed writing report `{}`: {e}", rp.display());
            return ExitCode::from(1);
        }
    }
    ExitCode::SUCCESS
}

fn print_help() {
    println!(
        "\
USAGE:
    strata draft-fit --model <model.stpk> --corpus <domain.txt> --out <model_with_draft.stpk>
                     [--rank 128] [--steps 60] [--lr 0.004] [--max-tokens 256]
                     [--eval-prompt <text>] [--report <report.json>]"
    );
}
