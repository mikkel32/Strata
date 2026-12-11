mod arena;
mod bench;
mod commands;
mod compile_cmd;
mod consolidate_cmd;
mod doctor_cmd;
mod draft_fit_cmd;
mod dream_cmd;
mod evolve_cmd;
mod invent_cmd;
mod pack_cmd;
mod profile_cmd;
mod quantize_cmd;
mod run_cmd;
mod sample_cmd;
mod train_cmd;
mod tune_cmd;
mod watch_cmd;

use std::env;
use std::fs;
use std::io::IsTerminal;
use std::process::ExitCode;

use strata_autodiff::{GradConfig, differentiate};
use strata_cli::compile_source;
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
        "-V" | "--version" | "version" => {
            println!("strata 3.0.0 (Strata v3.0.0 — Post-Transformer Compiler & Living Brain)");
            ExitCode::SUCCESS
        }
        "check" => cmd_check(&args[1..]),
        "fmt" => commands::cmd_fmt(&args[1..], use_color()),
        "ir" => cmd_ir(&args[1..]),
        "grad" => cmd_grad(&args[1..]),
        "roofline" => commands::cmd_roofline(&args[1..], use_color()),
        "opt" => commands::cmd_opt(&args[1..], use_color()),
        "compile" => compile_cmd::cmd_compile(&args[1..], use_color()),
        "emit-ptx" => commands::cmd_emit_ptx(&args[1..], use_color()),
        "bench" => bench::cmd_bench(&args[1..], use_color()),
        "run" => run_cmd::cmd_run(&args[1..], use_color()),
        "sample" => sample_cmd::cmd_sample(&args[1..]),
        "train" => train_cmd::cmd_train(&args[1..]),
        "chat" => train_cmd::cmd_chat(&args[1..]),
        "tune" => tune_cmd::cmd_tune(&args[1..]),
        "hw-probe" => tune_cmd::cmd_hw_probe(&args[1..]),
        "superopt" => tune_cmd::cmd_superopt(&args[1..]),
        "evolve" => evolve_cmd::cmd_evolve(&args[1..], use_color()),
        "invent" => invent_cmd::cmd_invent(&args[1..]),
        "doctor" => doctor_cmd::cmd_doctor(&args[1..]),
        "profile" => profile_cmd::cmd_profile(&args[1..], use_color()),
        "pack" => pack_cmd::cmd_pack(&args[1..]),
        "consolidate" => consolidate_cmd::cmd_consolidate(&args[1..]),
        "dream" => dream_cmd::cmd_dream(&args[1..]),
        "draft-fit" => draft_fit_cmd::cmd_draft_fit(&args[1..]),
        "quantize" => quantize_cmd::cmd_quantize(&args[1..]),
        "watch" => watch_cmd::cmd_watch(&args[1..]),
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
strata 3.0.0 (Strata v3.0.0 — Post-Transformer Compiler & Living Brain)

USAGE:
    strata check <file.str>                                           Parse, check, and verify TensorIR
    strata fmt [--check|--write] <file.str...>                        Format Strata source canonically
    strata ir <file.str>                                              Emit verified TensorIR SSA text
    strata grad <file.str> [--fn <name>] [--vram-cap N]               Emit verified VJP TensorIR + remat report
    strata roofline <file.str> [--fn <name>] --target a100|h100|b200|m6-32gb [--dims M=...,K=...,N=...] [--world-size N] [--nvlink]
    strata opt <file.str> [--tile|--sched] [--target a100|h100|b200] [--dims ...]
    strata emit-ptx <file.str> --target sm_75|sm_80|sm_89|sm_90|sm_90a|sm_100a [--verify-cubin] [--dims ...]
    strata compile <file.str> --target m6-metal4|spirv|spirv-coopmat|cpu|sm_75..sm_100a [-o <out>] [--dflash2-plan]
    strata bench [suite_dir|--arena] [--format markdown|json] [--target ...]
    strata run <file.str> [--fn <name>] [--device auto|cpu|cuda]      Execute on GPU or CPU oracle
                          [--train-fn <fn>] [--vram-cap B] [--data <corpus>] [--steps N] [--save-checkpoint <ckpt>]
    strata train --data <corpus|shards_dir> [--vocab-size N] [--tokenizer <tok.json>] [--layers N] [--dim D]
                 [--experts E] [--steps N] [--batch B] [--seq T] [--grad-accum A] [--grad-clip C]
                 [--lr F] [--warmup W] [--save-checkpoint <ckpt>] [--resume <ckpt>]
    strata chat <ckpt.safetensors> [--tokenizer <tok.json>] [--prompt <text>] [--tokens N] [--temperature T]
    strata sample <ckpt.safetensors> [--prompt <text>] [--tokens N] [--temperature T] [--top-k K] [--device auto|cuda|cpu]
    strata pack --model <path> [--dflash2 <path>] --out <model.stpk> [--preset qwen4-full-quality|w4a16|lossless|bitplane] [--zip] [--fwht] [--basis-moe]
    strata consolidate --model <model.stpk|model.pt> --plastic-state <brain.stgp> --out <out.stpk> [--mode fast-prior|full-distill|zero-forget] [--rlvr <pairs.jsonl>] [--alpha 0.35] [--corpus <dir>] [--replay <val.bin>] [--steps 80]
    strata dream [--self-test] [--model <brain.pt>] [--cycles N] [--replay <val.bin>] [--out <out.stpk>] [--report <json>]
    strata draft-fit --model <model.stpk> --corpus <domain.txt> --out <out.stpk> [--rank 128] [--steps 60] [--lr 0.004]
    strata quantize --model <path> [--out <model.stpk>] [--fwht] [--gptq] [--format w4a16|w5a16|nvfp4|fp8|int8] [--report <json>]
    strata watch <dir> --session <id> [--server http://127.0.0.1:8080] [--ingest-now] [--once] [--stgp-path <brain.stgp>]
    strata tune <file.str> [--kind fp32|tc|t158|jagged_moe] [--dims M=...,K=...,N=...] [--iters N] [--cache <path>]
    strata hw-probe [--force] [--json] [--cache <path>]               Probe live GPU silicon ceilings & VRAM
    strata superopt <kernel> --dims M=...,K=...,N=... [--budget-ms N] [--iters N] [--force]
    strata evolve <file.str> [--generations 6] [--dims M=512,K=512,N=512] [--cache <path>] [--json]
    strata invent [--self-test] [--mode block|optimizer|ttt-plasticity] [--budget 64] [--steps 12] [--json]
    strata doctor [--json]                                            Verify live GPU, 4 compiler backends & ecosystem health
    strata profile <file.str> [--fn <name>] [--dims ...] [--iters N] [--json]
                                                                      Live hardware roofline & stall profiler (<45% diagnostics)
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
