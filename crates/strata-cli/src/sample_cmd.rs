use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use strata_runtime::sampler::{GpuKvCacheSampler, sample_cpu_reference};
use strata_runtime::{CudaSession, detect_cuda_devices};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SampleDevice {
    Auto,
    Cuda,
    Cpu,
}

pub fn cmd_sample(rest: &[String]) -> ExitCode {
    let mut ckpt_path: Option<PathBuf> = None;
    let mut prompt = "ROMEO:\n".to_owned();
    let mut max_tokens: usize = 64;
    let mut temperature: f32 = 0.0;
    let mut top_k: usize = 32;
    let mut seed: u64 = 42;
    let mut max_seq: usize = 512;
    let mut device = SampleDevice::Auto;
    let mut use_twobit_tc = true;
    let mut idx = 0;

    while idx < rest.len() {
        match rest[idx].as_str() {
            "--prompt" => {
                let Some(p) = rest.get(idx + 1) else {
                    eprintln!("error: `--prompt` requires a string");
                    return ExitCode::from(2);
                };
                prompt = p.clone();
                idx += 2;
            }
            "--tokens" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--tokens` requires a positive integer");
                    return ExitCode::from(2);
                };
                match raw.parse::<usize>() {
                    Ok(n) if n > 0 => max_tokens = n,
                    _ => {
                        eprintln!("error: invalid `--tokens` value `{raw}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--temperature" | "--temp" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--temperature` requires a non-negative float");
                    return ExitCode::from(2);
                };
                match raw.parse::<f32>() {
                    Ok(v) if v >= 0.0 => temperature = v,
                    _ => {
                        eprintln!("error: invalid `--temperature` value `{raw}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--top-k" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--top-k` requires a non-negative integer");
                    return ExitCode::from(2);
                };
                match raw.parse::<usize>() {
                    Ok(k) => top_k = k,
                    Err(_) => {
                        eprintln!("error: invalid `--top-k` value `{raw}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--seed" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--seed` requires a u64 integer");
                    return ExitCode::from(2);
                };
                match raw.parse::<u64>() {
                    Ok(s) => seed = s,
                    Err(_) => {
                        eprintln!("error: invalid `--seed` value `{raw}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--max-seq" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--max-seq` requires a positive integer");
                    return ExitCode::from(2);
                };
                match raw.parse::<usize>() {
                    Ok(n) if n > 0 => max_seq = n,
                    _ => {
                        eprintln!("error: invalid `--max-seq` value `{raw}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--fp32" => {
                use_twobit_tc = false;
                idx += 1;
            }
            "--device" => {
                let Some(d) = rest.get(idx + 1) else {
                    eprintln!("error: `--device` requires `auto`, `cuda`, or `cpu`");
                    return ExitCode::from(2);
                };
                device = match d.as_str() {
                    "auto" => SampleDevice::Auto,
                    "cuda" | "gpu" => SampleDevice::Cuda,
                    "cpu" => SampleDevice::Cpu,
                    other => {
                        eprintln!("error: unknown `--device` `{other}`");
                        return ExitCode::from(2);
                    }
                };
                idx += 2;
            }
            arg if arg.starts_with('-') => {
                eprintln!("error: unknown option `{arg}` for `strata sample`");
                return ExitCode::from(2);
            }
            path => {
                if ckpt_path.is_some() {
                    eprintln!("error: unexpected extra argument `{path}`");
                    return ExitCode::from(2);
                }
                ckpt_path = Some(PathBuf::from(path));
                idx += 1;
            }
        }
    }

    let Some(ckpt) = ckpt_path else {
        eprintln!("error: `strata sample` requires a `<checkpoint.safetensors>` path");
        return ExitCode::from(2);
    };
    let prompt_tokens: Vec<u32> = prompt.as_bytes().iter().map(|&b| u32::from(b)).collect();
    let kv_max = max_seq.max(prompt_tokens.len() + max_tokens + 4);

    let try_gpu = matches!(device, SampleDevice::Auto | SampleDevice::Cuda);
    if try_gpu {
        let session_res = detect_cuda_devices().and_then(|devs| {
            let dev = devs
                .first()
                .ok_or(strata_runtime::RuntimeError::NoCudaDevice)?;
            CudaSession::new(dev.ordinal)
        });
        match session_res {
            Ok(session) => {
                let mut sampler = match GpuKvCacheSampler::from_safetensors(
                    &session,
                    &ckpt,
                    kv_max,
                    use_twobit_tc,
                ) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("sampler load error: {e}");
                        return ExitCode::from(1);
                    }
                };
                let mut stdout = io::stdout();
                let _ = write!(stdout, "{prompt}");
                let _ = stdout.flush();
                let report = match sampler.generate_stream(
                    &prompt_tokens,
                    max_tokens,
                    temperature,
                    top_k,
                    seed,
                    |tok| {
                        let byte = (tok & 0xFF) as u8;
                        if byte == b'\n' || byte == b'\t' || (0x20..=0x7E).contains(&byte) {
                            let _ = stdout.write_all(&[byte]);
                        } else {
                            let _ = stdout.write_all(b".");
                        }
                        let _ = stdout.flush();
                    },
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("\nsampler error: {e}");
                        return ExitCode::from(1);
                    }
                };
                println!();
                eprintln!(
                    "[strata sample] device={} | kv_cache=GPU | t158_twobit_tc={} | prompt={} tok | generated={} tok | prefill={:.2} ms | decode={:.2} ms ({:.1} tok/s, {:.2} ms/tok) | peak_vram={:.2} MiB",
                    report.device,
                    report.cfg.use_twobit_tc,
                    report.prompt_tokens,
                    report.generated_tokens.len(),
                    report.prefill_ms,
                    report.decode_ms,
                    report.decode_tokens_per_sec,
                    report.ms_per_token,
                    report.peak_vram_bytes as f64 / (1024.0 * 1024.0)
                );
                return ExitCode::SUCCESS;
            }
            Err(e) if device == SampleDevice::Cuda => {
                eprintln!("cuda error: {e}");
                return ExitCode::from(1);
            }
            Err(_) => {}
        }
    }

    match sample_cpu_reference(&ckpt, &prompt_tokens, max_tokens, temperature, top_k, seed) {
        Ok(toks) => {
            let mut bytes = prompt.as_bytes().to_vec();
            for t in &toks {
                let b = (*t & 0xFF) as u8;
                bytes.push(if b == b'\n' || b == b'\t' || (0x20..=0x7E).contains(&b) {
                    b
                } else {
                    b'.'
                });
            }
            println!("{}", String::from_utf8_lossy(&bytes));
            eprintln!("[strata sample] device=CPU | generated={} tok", toks.len());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("cpu sample error: {e}");
            ExitCode::from(1)
        }
    }
}
