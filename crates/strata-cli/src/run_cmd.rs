use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use strata_cli::compile_source;
use strata_codegen_cpu::{TensorData, TensorValue, run_function_value};
use strata_runtime::compiled_trainer::CompiledGpuTrainer;
use strata_runtime::dataset::TokenDataset;
use strata_runtime::executor::run_function_gpu;
use strata_runtime::trainer::{GpuLmConfig, GpuLmTrainer};
use strata_runtime::{CudaSession, detect_cuda_devices};
use strata_types::{DType, MemoryTier};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeviceChoice {
    Auto,
    Cpu,
    Cuda,
}

pub fn cmd_run(rest: &[String], color: bool) -> ExitCode {
    let mut file_path: Option<String> = None;
    let mut entry_fn = "main".to_owned();
    let mut train_fn: Option<String> = None;
    let mut vram_cap: Option<u64> = None;
    let mut device = DeviceChoice::Auto;
    let mut data_path: Option<PathBuf> = None;
    let mut train_steps: Option<usize> = None;
    let mut lr: f32 = 3e-3;
    let mut wd: f32 = 1e-2;
    let mut save_ckpt: Option<PathBuf> = None;
    let mut load_ckpt: Option<PathBuf> = None;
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
            "--train-fn" => {
                let Some(name) = rest.get(idx + 1) else {
                    eprintln!("error: `--train-fn` requires a scalar loss function name");
                    return ExitCode::from(2);
                };
                train_fn = Some(name.clone());
                idx += 2;
            }
            "--vram-cap" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--vram-cap` requires a byte budget integer");
                    return ExitCode::from(2);
                };
                match raw.parse::<u64>() {
                    Ok(v) if v > 0 => vram_cap = Some(v),
                    _ => {
                        eprintln!("error: invalid `--vram-cap` value `{raw}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--device" | "--target" => {
                let Some(dev) = rest.get(idx + 1) else {
                    eprintln!("error: `--device` requires `auto`, `cpu`, or `cuda`");
                    return ExitCode::from(2);
                };
                device = match dev.as_str() {
                    "auto" => DeviceChoice::Auto,
                    "cpu" => DeviceChoice::Cpu,
                    "cuda" | "gpu" => DeviceChoice::Cuda,
                    other => {
                        eprintln!(
                            "error: unknown `--device` `{other}` (expected `auto`, `cpu`, or `cuda`)"
                        );
                        return ExitCode::from(2);
                    }
                };
                idx += 2;
            }
            "--data" => {
                let Some(p) = rest.get(idx + 1) else {
                    eprintln!("error: `--data` requires a `.txt` or `.bin` corpus path");
                    return ExitCode::from(2);
                };
                data_path = Some(PathBuf::from(p));
                idx += 2;
            }
            "--steps" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--steps` requires a positive integer");
                    return ExitCode::from(2);
                };
                match raw.parse::<usize>() {
                    Ok(n) if n > 0 => train_steps = Some(n),
                    _ => {
                        eprintln!("error: invalid `--steps` value `{raw}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--lr" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--lr` requires a float");
                    return ExitCode::from(2);
                };
                match raw.parse::<f32>() {
                    Ok(v) if v > 0.0 => lr = v,
                    _ => {
                        eprintln!("error: invalid `--lr` value `{raw}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--wd" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--wd` requires a non-negative float");
                    return ExitCode::from(2);
                };
                match raw.parse::<f32>() {
                    Ok(v) if v >= 0.0 => wd = v,
                    _ => {
                        eprintln!("error: invalid `--wd` value `{raw}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--save-checkpoint" => {
                let Some(p) = rest.get(idx + 1) else {
                    eprintln!("error: `--save-checkpoint` requires a `.safetensors` path");
                    return ExitCode::from(2);
                };
                save_ckpt = Some(PathBuf::from(p));
                idx += 2;
            }
            "--load-checkpoint" => {
                let Some(p) = rest.get(idx + 1) else {
                    eprintln!("error: `--load-checkpoint` requires a `.safetensors` path");
                    return ExitCode::from(2);
                };
                load_ckpt = Some(PathBuf::from(p));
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
    let source = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error: failed to read `{path}`: {err}");
            return ExitCode::from(1);
        }
    };

    let module = match compile_source(&path, &source, color) {
        Ok(m) => m,
        Err(rendered) => {
            eprint!("{rendered}");
            return ExitCode::from(1);
        }
    };

    // General compiled-graph GPU autodiff training on ANY arbitrary `.str` loss function!
    if let Some(loss_fn) = train_fn.as_deref() {
        return run_compiled_gpu_training_mode(
            &module,
            loss_fn,
            train_steps.unwrap_or(20),
            lr,
            wd,
            vram_cap,
            load_ckpt.as_deref(),
            save_ckpt.as_deref(),
        );
    }

    // If `--data` or `--steps` is provided, run Strata's GPU-resident Sparse Ternary MoE LM trainer.
    if data_path.is_some() || train_steps.is_some() {
        return run_gpu_training_mode(
            data_path.as_deref(),
            train_steps.unwrap_or(50),
            lr,
            wd,
            load_ckpt.as_deref(),
            save_ckpt.as_deref(),
        );
    }

    match device {
        DeviceChoice::Cpu => run_cpu(&module, &entry_fn),
        DeviceChoice::Cuda => {
            let session = match open_cuda_session() {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("cuda error: {e}");
                    return ExitCode::from(1);
                }
            };
            match run_function_gpu(&session, &module, &entry_fn, &[]) {
                Ok(rep) => {
                    println!("{}", rep.result);
                    eprintln!(
                        "[strata cuda] device={} | kernels={} | cpu_fallback_ops={} | peak_vram={:.2} MiB",
                        rep.device_name,
                        rep.gpu_kernel_launches,
                        rep.cpu_fallback_ops,
                        rep.peak_vram_bytes as f64 / (1024.0 * 1024.0)
                    );
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("cuda runtime error: {err}");
                    ExitCode::from(1)
                }
            }
        }
        DeviceChoice::Auto => {
            if let Ok(session) = open_cuda_session()
                && let Ok(rep) = run_function_gpu(&session, &module, &entry_fn, &[])
            {
                println!("{}", rep.result);
                return ExitCode::SUCCESS;
            }
            run_cpu(&module, &entry_fn)
        }
    }
}

fn run_cpu(module: &strata_ir::Module, entry_fn: &str) -> ExitCode {
    match run_function_value(module, entry_fn, &[]) {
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

fn open_cuda_session() -> Result<CudaSession, String> {
    let devs = detect_cuda_devices().map_err(|e| e.to_string())?;
    let dev = devs
        .first()
        .ok_or_else(|| "no CUDA-capable GPU detected".to_owned())?;
    CudaSession::new(dev.ordinal).map_err(|e| e.to_string())
}

fn run_gpu_training_mode(
    data_path: Option<&std::path::Path>,
    steps: usize,
    lr: f32,
    wd: f32,
    load_ckpt: Option<&std::path::Path>,
    save_ckpt: Option<&std::path::Path>,
) -> ExitCode {
    let Some(data) = data_path else {
        eprintln!("error: `--steps` training mode requires `--data <corpus.txt|tokens.bin>`");
        return ExitCode::from(2);
    };
    let session = match open_cuda_session() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("cuda error: {e}");
            return ExitCode::from(1);
        }
    };
    let cfg = GpuLmConfig::shakespeare_4l_d256();
    let dataset = match TokenDataset::load_auto(data, cfg.vocab_size) {
        Ok(ds) => ds,
        Err(e) => {
            eprintln!("dataset error: {e}");
            return ExitCode::from(1);
        }
    };
    let mut trainer = match GpuLmTrainer::new(&session, cfg, 0x57A7_A202_6010) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("trainer init error: {e}");
            return ExitCode::from(1);
        }
    };
    if let Some(ckpt) = load_ckpt {
        if let Err(e) = trainer.load_checkpoint(ckpt) {
            eprintln!("checkpoint load error: {e}");
            return ExitCode::from(1);
        }
        println!(
            "loaded checkpoint `{}` (step={})",
            ckpt.display(),
            trainer.step
        );
    }
    let report = match trainer.train_steps(&dataset, steps, lr, wd) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("training error: {e}");
            return ExitCode::from(1);
        }
    };
    println!(
        "Strata GPU Training Complete | device={} | params={} | steps={} | tokens/step={}",
        report.device, report.total_params, report.steps, report.tokens_per_step
    );
    if let (Some(&first), Some(&last)) = (report.losses.first(), report.losses.last()) {
        println!(
            "  loss: {:.4} -> {:.4} | throughput: {:.1} tokens/sec | elapsed: {:.2} s | peak_vram: {:.2} MiB",
            first,
            last,
            report.tokens_per_sec,
            report.elapsed_secs,
            report.peak_vram_bytes as f64 / (1024.0 * 1024.0)
        );
    }
    if let Some(ckpt) = save_ckpt {
        if let Err(e) = trainer.save_checkpoint(ckpt) {
            eprintln!("checkpoint save error: {e}");
            return ExitCode::from(1);
        }
        println!("saved checkpoint `{}`", ckpt.display());
    }
    ExitCode::SUCCESS
}

#[allow(clippy::too_many_arguments)]
fn run_compiled_gpu_training_mode(
    module: &strata_ir::Module,
    loss_fn: &str,
    steps: usize,
    lr: f32,
    wd: f32,
    vram_cap: Option<u64>,
    load_ckpt: Option<&std::path::Path>,
    save_ckpt: Option<&std::path::Path>,
) -> ExitCode {
    let Some((_, func)) = module.find_function(loss_fn) else {
        eprintln!("error: loss function `{loss_fn}` not found in module");
        return ExitCode::from(1);
    };
    let session = match open_cuda_session() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("cuda error: {e}");
            return ExitCode::from(1);
        }
    };
    let mut wrt_indices = Vec::new();
    let mut init_params = Vec::new();
    let mut fixed_inputs = Vec::new();
    for (p_idx, p) in func.params.iter().enumerate() {
        let Some(pdef) = func.values.get(p.value) else {
            continue;
        };
        let Some(tty) = module.value_type_of(pdef.ty).and_then(|v| v.as_tensor()) else {
            continue;
        };
        let Some(shape) = tty.shape.concrete_dims() else {
            eprintln!(
                "error: `--train-fn {loss_fn}` requires concrete parameter shapes (param `{}`)",
                p.name
            );
            return ExitCode::from(1);
        };
        let len: usize = shape.iter().product();
        let is_trainable = matches!(tty.dtype, DType::F32 | DType::Bf16)
            && (p.name.starts_with("w_")
                || p.name.starts_with("b_")
                || p.name.contains("weight")
                || p.name.contains("emb")
                || p.name.contains("norm")
                || p.name.contains("moe_"));
        if matches!(tty.dtype, DType::I32) {
            let ids: Vec<i32> = (0..len).map(|i| (i % 4) as i32).collect();
            fixed_inputs.push((
                p_idx,
                TensorValue {
                    shape,
                    tier: MemoryTier::Hbm,
                    data: TensorData::I32(ids),
                },
            ));
        } else {
            let vals: Vec<f32> = (0..len)
                .map(|i| {
                    let seed = ((p_idx * 131 + i * 29 + 7) % 37) as f32 - 18.0;
                    if is_trainable {
                        seed * 0.03
                    } else {
                        seed * 0.05 + 0.15
                    }
                })
                .collect();
            let tv = TensorValue {
                shape,
                tier: tty.tier,
                data: TensorData::F32(vals),
            };
            if is_trainable {
                wrt_indices.push(p_idx);
                init_params.push((p_idx, tv));
            } else {
                fixed_inputs.push((p_idx, tv));
            }
        }
    }
    if wrt_indices.is_empty() {
        eprintln!("error: no trainable parameters detected in `{loss_fn}`");
        return ExitCode::from(1);
    }

    let mut trainer = match CompiledGpuTrainer::new(
        &session,
        module,
        loss_fn,
        &wrt_indices,
        &init_params,
        vram_cap,
    ) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("compiled trainer error: {e}");
            return ExitCode::from(1);
        }
    };
    if let Some(ckpt) = load_ckpt
        && let Err(e) = trainer.load_checkpoint(ckpt)
    {
        eprintln!("checkpoint load error: {e}");
        return ExitCode::from(1);
    }
    let report = match trainer.train_steps(steps, lr, wd, |_| Ok(fixed_inputs.clone())) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("compiled training error: {e}");
            return ExitCode::from(1);
        }
    };
    println!(
        "Strata Compiled-Graph GPU Training Complete | fn=@{} -> @{} | device={} | trainable_tensors={} ({} params) | steps={} | kernels={} | cpu_fallback_ops={} | remat_ops={}",
        report.fn_name,
        report.grad_fn_name,
        report.device,
        report.num_trainable_params,
        report.total_scalar_params,
        report.steps,
        report.total_gpu_kernels,
        report.cpu_fallback_ops,
        report.rematerialized_ops
    );
    if let (Some(&first), Some(&last)) = (report.losses.first(), report.losses.last()) {
        println!(
            "  loss: {:.6} -> {:.6} | elapsed: {:.3} s | peak_vram: {:.2} MiB",
            first,
            last,
            report.elapsed_secs,
            report.peak_vram_bytes as f64 / (1024.0 * 1024.0)
        );
    }
    if let Some(ckpt) = save_ckpt {
        if let Err(e) = trainer.save_checkpoint(ckpt) {
            eprintln!("checkpoint save error: {e}");
            return ExitCode::from(1);
        }
        println!("saved checkpoint `{}`", ckpt.display());
    }
    ExitCode::SUCCESS
}
