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
use strata_runtime::hw_probe::probe_live_hardware;
use strata_runtime::superopt_runner::{benchmark_v61_default_tc_gemm, superopt_tc_gemm};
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

/// `strata hw-probe [--force] [--json] [--cache .strata-cache/hw_profile.json]`
pub fn cmd_hw_probe(rest: &[String]) -> ExitCode {
    let mut force = false;
    let mut as_json = false;
    let mut cache_path = PathBuf::from(".strata-cache/hw_profile.json");
    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--force" => {
                force = true;
                i += 1;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            "--cache" => {
                let Some(v) = rest.get(i + 1) else {
                    eprintln!("error: `--cache` requires a path");
                    return ExitCode::from(2);
                };
                cache_path = PathBuf::from(v);
                i += 2;
            }
            other => {
                eprintln!("error: unknown argument `{other}` for `strata hw-probe`");
                return ExitCode::from(2);
            }
        }
    }
    let devices = match detect_cuda_devices() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("error: CUDA probe failed: {e}");
            return ExitCode::from(1);
        }
    };
    let session = match CudaSession::new(devices[0].ordinal) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: CUDA session failed: {e}");
            return ExitCode::from(1);
        }
    };
    match probe_live_hardware(&session, &cache_path, force) {
        Ok(prof) => {
            if as_json {
                print!("{}", prof.to_json());
            } else {
                println!("{prof}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: live hardware probe failed: {e}");
            ExitCode::from(1)
        }
    }
}

/// `strata superopt <kernel> --dims M=2560,K=768,N=3072 [--budget-ms 4000] [--iters 20] [--force]`
pub fn cmd_superopt(rest: &[String]) -> ExitCode {
    let mut kernel_name: Option<String> = None;
    let mut dims: BTreeMap<String, u32> = BTreeMap::new();
    let mut budget_ms: u64 = 4000;
    let mut iters: usize = 20;
    let mut force = false;
    let mut cache_path = PathBuf::from(".strata-cache/superopt_schedules.json");
    let mut hw_cache_path = PathBuf::from(".strata-cache/hw_profile.json");

    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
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
            "--budget-ms" => {
                let Some(v) = rest.get(i + 1).and_then(|s| s.parse::<u64>().ok()) else {
                    eprintln!("error: `--budget-ms` requires an integer");
                    return ExitCode::from(2);
                };
                budget_ms = v.max(250);
                i += 2;
            }
            "--iters" => {
                let Some(v) = rest.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("error: `--iters` requires an integer");
                    return ExitCode::from(2);
                };
                iters = v.max(20);
                i += 2;
            }
            "--cache" => {
                let Some(v) = rest.get(i + 1) else {
                    eprintln!("error: `--cache` requires a path");
                    return ExitCode::from(2);
                };
                cache_path = PathBuf::from(v);
                i += 2;
            }
            "--hw-cache" => {
                let Some(v) = rest.get(i + 1) else {
                    eprintln!("error: `--hw-cache` requires a path");
                    return ExitCode::from(2);
                };
                hw_cache_path = PathBuf::from(v);
                i += 2;
            }
            "--force" => {
                force = true;
                i += 1;
            }
            arg if arg.starts_with("--") => {
                eprintln!("error: unknown option `{arg}` for `strata superopt`");
                return ExitCode::from(2);
            }
            arg => {
                kernel_name = Some(arg.to_owned());
                i += 1;
            }
        }
    }

    let kernel = kernel_name.unwrap_or_else(|| "tc_gemm".to_owned());
    if !matches!(kernel.as_str(), "tc_gemm" | "gemm" | "tc" | "mma") {
        eprintln!("error: unsupported superopt kernel `{kernel}` (expected `tc_gemm`)");
        return ExitCode::from(2);
    }
    let m = dims.get("M").copied().unwrap_or(2560);
    let k = dims.get("K").copied().unwrap_or(768);
    let n = dims.get("N").copied().unwrap_or(3072);

    let devices = match detect_cuda_devices() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("error: CUDA probe failed: {e}");
            return ExitCode::from(1);
        }
    };
    let session = match CudaSession::new(devices[0].ordinal) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: CUDA session failed: {e}");
            return ExitCode::from(1);
        }
    };
    let hw = match probe_live_hardware(&session, &hw_cache_path, false) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: hw-probe failed: {e}");
            return ExitCode::from(1);
        }
    };
    let (base_us, base_tf) = match benchmark_v61_default_tc_gemm(&session, m, k, n, iters) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: baseline benchmark failed: {e}");
            return ExitCode::from(1);
        }
    };
    match superopt_tc_gemm(&session, &hw, &cache_path, m, k, n, budget_ms, iters, force) {
        Ok(rep) => {
            let w = &rep.winner;
            let spd = base_us / w.measured_us.max(1e-3);
            println!(
                "Strata Evolutionary Hardware Superoptimizer ({} | {} | {}x{}x{})",
                w.device_name, w.sm_arch, m, k, n
            );
            println!(
                "  Generations : {} | Evaluated: {} | Pruned(spill): {} | Wall: {:.1} ms ({})",
                rep.generations_run,
                rep.candidates_evaluated,
                rep.candidates_pruned_spill,
                rep.wall_time_ms,
                if rep.cache_hit {
                    "CACHE HIT"
                } else {
                    "LIVE SEARCH"
                }
            );
            println!("  v6.1 Base   : {:.1} us ({:.2} TFLOP/s)", base_us, base_tf);
            println!(
                "  Winner      : {} | regs={} spill=0B occ={} CTA/SM wave_eff={:.2} -> {:.1} us ({:.2} TFLOP/s, {:.2}x vs v6.1!)",
                w.winner.label(),
                w.registers_used,
                w.ctas_per_sm,
                w.wave_efficiency,
                w.measured_us,
                w.achieved_tflops,
                spd
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: superopt failed: {e}");
            ExitCode::from(1)
        }
    }
}
