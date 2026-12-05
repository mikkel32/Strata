use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use strata_cli::compile_source;
use strata_opt::TuneKernelKind;
use strata_runtime::autotuner::autotune_gemm;
use strata_runtime::autotuner_tc::{
    autotune_jagged_t158_moe, autotune_t158_gemm, autotune_tc_gemm, autotune_tc_splitk_gemm,
};
use strata_runtime::{CudaSession, detect_cuda_devices};

/// `strata tune <file.str> [--fn <name>] [--kind tc|t158|jagged_moe|fp32] [--dims M=512,K=512,N=512] [--iters 10] [--cache .strata-cache/schedules.json] [--force]`
pub fn cmd_tune(rest: &[String]) -> ExitCode {
    let mut path: Option<String> = None;
    let mut fn_name: Option<String> = None;
    let mut kind = TuneKernelKind::TensorCoreGemm;
    let mut dims: BTreeMap<String, u32> = BTreeMap::new();
    let mut iters: usize = 10;
    let mut cache_path = PathBuf::from(".strata-cache/schedules.json");
    let mut force = false;

    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--fn" => {
                let Some(v) = rest.get(i + 1) else {
                    eprintln!("error: `--fn` requires a function name");
                    return ExitCode::from(2);
                };
                fn_name = Some(v.clone());
                i += 2;
            }
            "--kind" => {
                let Some(v) = rest.get(i + 1) else {
                    eprintln!("error: `--kind` requires `tc`, `t158`, `jagged_moe`, or `fp32`");
                    return ExitCode::from(2);
                };
                match TuneKernelKind::parse_name(v) {
                    Some(k) => kind = k,
                    None => {
                        eprintln!(
                            "error: unknown `--kind` `{v}` (expected `tc`, `t158`, `jagged_moe`, or `fp32`)"
                        );
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            "--dims" => {
                let Some(v) = rest.get(i + 1) else {
                    eprintln!("error: `--dims` requires `M=...,K=...,N=...`");
                    return ExitCode::from(2);
                };
                for pair in v.split(',') {
                    let Some((k, val)) = pair.split_once('=') else {
                        eprintln!("error: invalid `--dims` entry `{pair}`");
                        return ExitCode::from(2);
                    };
                    let Ok(n) = val.trim().parse::<u32>() else {
                        eprintln!("error: invalid integer `{val}` for dim `{k}`");
                        return ExitCode::from(2);
                    };
                    dims.insert(k.trim().to_owned(), n);
                }
                i += 2;
            }
            "--iters" => {
                let Some(v) = rest.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("error: `--iters` requires a positive integer");
                    return ExitCode::from(2);
                };
                iters = v.max(5);
                i += 2;
            }
            "--cache" => {
                let Some(v) = rest.get(i + 1) else {
                    eprintln!("error: `--cache` requires a file path");
                    return ExitCode::from(2);
                };
                cache_path = PathBuf::from(v);
                i += 2;
            }
            "--force" => {
                force = true;
                i += 1;
            }
            arg if arg.starts_with("--") => {
                eprintln!("error: unknown flag `{arg}` for `strata tune`");
                return ExitCode::from(2);
            }
            arg => {
                if path.is_some() {
                    eprintln!("error: unexpected positional argument `{arg}`");
                    return ExitCode::from(2);
                }
                path = Some(arg.to_owned());
                i += 1;
            }
        }
    }

    let Some(file_path) = path else {
        eprintln!("error: `strata tune` requires `<file.str>`");
        return ExitCode::from(2);
    };
    let source = match fs::read_to_string(&file_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read `{file_path}`: {e}");
            return ExitCode::from(1);
        }
    };
    let module = match compile_source(&file_path, &source, false) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(1);
        }
    };

    let target_fn = match fn_name {
        Some(n) => n,
        None => module
            .functions
            .iter()
            .next()
            .map(|(_, f)| f.name.clone())
            .unwrap_or_else(|| "main".to_owned()),
    };
    if module.find_function(&target_fn).is_none() {
        eprintln!("error: function `{target_fn}` not found in `{file_path}`");
        return ExitCode::from(1);
    }

    let m = dims.get("M").copied().unwrap_or(512);
    let k = dims.get("K").copied().unwrap_or(512);
    let n = dims.get("N").copied().unwrap_or(512);

    let devices = match detect_cuda_devices() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("error: CUDA device required for live silicon autotuning: {e}");
            return ExitCode::from(1);
        }
    };
    let Some(dev) = devices.first() else {
        eprintln!("error: no CUDA GPU found");
        return ExitCode::from(1);
    };
    let session = match CudaSession::new(dev.ordinal) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to open CUDA session: {e}");
            return ExitCode::from(1);
        }
    };

    let kernel_sig = format!("{file_path}::{target_fn}");
    let tune_res = match kind {
        TuneKernelKind::Fp32Gemm => {
            autotune_gemm(&session, &cache_path, &kernel_sig, m, k, n, iters, force)
        }
        TuneKernelKind::TensorCoreGemm => {
            autotune_tc_gemm(&session, &cache_path, &kernel_sig, m, k, n, iters, force)
        }
        TuneKernelKind::SplitKTcGemm => {
            autotune_tc_splitk_gemm(&session, &cache_path, &kernel_sig, m, k, n, iters, force)
        }
        TuneKernelKind::T158TwoBit => {
            autotune_t158_gemm(&session, &cache_path, &kernel_sig, m, k, n, iters, force)
        }
        TuneKernelKind::JaggedT158Moe => {
            let experts = dims.get("E").copied().unwrap_or(16);
            autotune_jagged_t158_moe(
                &session,
                &cache_path,
                &kernel_sig,
                m,
                k,
                n,
                experts,
                iters,
                force,
            )
        }
    };
    match tune_res {
        Ok(rep) => {
            let w = &rep.winner;
            println!(
                "Strata Live Hardware Autotuner ({} | {} | {}x{}x{})",
                w.key.gpu_name, w.key.gpu_arch, m, k, n
            );
            println!("  Kernel     : {kernel_sig}");
            println!(
                "  Cache      : {} ({})",
                if rep.cache_hit {
                    "HIT"
                } else {
                    "MISS -> UPDATED"
                },
                cache_path.display()
            );
            if !rep.evaluations.is_empty() {
                for ev in &rep.evaluations {
                    match (&ev.pruned_reason, ev.median_us, ev.tflops) {
                        (Some(reason), _, _) => println!(
                            "    [PRUNED] {:<28} regs={:<3} spill={}B ({reason})",
                            ev.candidate.name, ev.registers_used, ev.spill_bytes
                        ),
                        (None, Some(us), Some(tf)) => println!(
                            "    [OK]     {:<28} regs={:<3} spill=0B  median={:.1} us ({:.2} TFLOP/s)",
                            ev.candidate.name, ev.registers_used, us, tf
                        ),
                        _ => {}
                    }
                }
            }
            println!(
                "  Winner     : {} (CTA={}x{}x{}, reg={}x{}, swizzle={}, regs={}, spills={}B) -> {:.1} us ({:.2} TFLOP/s)",
                w.winner.name,
                w.winner.tile_m,
                w.winner.tile_n,
                w.winner.tile_k,
                w.winner.reg_m,
                w.winner.reg_n,
                w.winner.swizzle_xor,
                w.registers_used,
                w.spill_bytes,
                w.measured_us,
                w.achieved_tflops
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: autotuning failed: {e}");
            ExitCode::from(1)
        }
    }
}
