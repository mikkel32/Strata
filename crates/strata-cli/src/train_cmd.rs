//! Milestone 24 — `strata train` (Production Pretraining CLI) and `strata chat` (Streaming
//! BPE + Persistent KV-Cache Interactive / Single-Turn Chat CLI).

use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use strata_runtime::bpe::BpeTokenizer;
use strata_runtime::pretrain::{PretrainConfig, run_pretraining};
use strata_runtime::safetensors::read_safetensors;
use strata_runtime::sampler::{GpuKvCacheSampler, sample_cpu_reference};
use strata_runtime::shard::TokenShardFormat;
use strata_runtime::trainer::GpuLmConfig;
use strata_runtime::{CudaSession, detect_cuda_devices};

pub fn cmd_train(rest: &[String]) -> ExitCode {
    let mut data_path: Option<PathBuf> = None;
    let mut shard_format = TokenShardFormat::U32Le;
    let mut tokenizer_path: Option<PathBuf> = None;
    let mut model = GpuLmConfig::shakespeare_4l_d256();
    let mut total_steps: usize = 60;
    let mut grad_accum_steps: usize = 1;
    let mut grad_clip_norm: f32 = 1.0;
    let mut peak_lr: f32 = 1e-3;
    let mut min_lr: f32 = 1e-4;
    let mut warmup_steps: usize = 5;
    let mut weight_decay: f32 = 1e-2;
    let mut seed: u64 = 1337;
    let mut save_checkpoint: Option<PathBuf> = None;
    let mut save_every: usize = 0;
    let mut resume_checkpoint: Option<PathBuf> = None;
    let mut idx = 0;

    while idx < rest.len() {
        let arg = rest[idx].as_str();
        match arg {
            "--data" => {
                let Some(p) = rest.get(idx + 1) else {
                    eprintln!("error: `--data` requires a file or shard directory path");
                    return ExitCode::from(2);
                };
                data_path = Some(PathBuf::from(p));
                idx += 2;
            }
            "--shard-dtype" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--shard-dtype` requires `u32` or `u16`");
                    return ExitCode::from(2);
                };
                shard_format = match raw.as_str() {
                    "u32" => TokenShardFormat::U32Le,
                    "u16" => TokenShardFormat::U16Le,
                    other => {
                        eprintln!("error: unsupported `--shard-dtype` `{other}` (use u32|u16)");
                        return ExitCode::from(2);
                    }
                };
                idx += 2;
            }
            "--tokenizer" => {
                let Some(p) = rest.get(idx + 1) else {
                    eprintln!("error: `--tokenizer` requires a path to tokenizer.json");
                    return ExitCode::from(2);
                };
                tokenizer_path = Some(PathBuf::from(p));
                idx += 2;
            }
            "--vocab-size" => {
                match parse_usize(rest.get(idx + 1), "--vocab-size") {
                    Ok(v) if v >= 256 => model.vocab_size = v,
                    _ => {
                        eprintln!("error: `--vocab-size` must be an integer >= 256");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--layers" => {
                match parse_usize(rest.get(idx + 1), "--layers") {
                    Ok(v) if v >= 1 => model.num_layers = v,
                    _ => return ExitCode::from(2),
                }
                idx += 2;
            }
            "--dim" => {
                match parse_usize(rest.get(idx + 1), "--dim") {
                    Ok(v) if v >= 16 => {
                        model.d_model = v;
                        model.d_expert = v;
                    }
                    _ => return ExitCode::from(2),
                }
                idx += 2;
            }
            "--heads" => {
                match parse_usize(rest.get(idx + 1), "--heads") {
                    Ok(v) if v >= 1 => model.num_heads = v,
                    _ => return ExitCode::from(2),
                }
                idx += 2;
            }
            "--experts" => {
                match parse_usize(rest.get(idx + 1), "--experts") {
                    Ok(v) if v >= 2 => model.num_experts = v,
                    _ => return ExitCode::from(2),
                }
                idx += 2;
            }
            "--d-expert" => {
                match parse_usize(rest.get(idx + 1), "--d-expert") {
                    Ok(v) if v >= 16 => model.d_expert = v,
                    _ => return ExitCode::from(2),
                }
                idx += 2;
            }
            "--seq" => {
                match parse_usize(rest.get(idx + 1), "--seq") {
                    Ok(v) if v >= 4 => model.seq_len = v,
                    _ => return ExitCode::from(2),
                }
                idx += 2;
            }
            "--batch" => {
                match parse_usize(rest.get(idx + 1), "--batch") {
                    Ok(v) if v >= 1 => model.batch_size = v,
                    _ => return ExitCode::from(2),
                }
                idx += 2;
            }
            "--steps" => {
                match parse_usize(rest.get(idx + 1), "--steps") {
                    Ok(v) if v >= 1 => total_steps = v,
                    _ => return ExitCode::from(2),
                }
                idx += 2;
            }
            "--grad-accum" => {
                match parse_usize(rest.get(idx + 1), "--grad-accum") {
                    Ok(v) if v >= 1 => grad_accum_steps = v,
                    _ => return ExitCode::from(2),
                }
                idx += 2;
            }
            "--grad-clip" => {
                match parse_f32(rest.get(idx + 1), "--grad-clip") {
                    Ok(v) if v >= 0.0 => grad_clip_norm = v,
                    _ => return ExitCode::from(2),
                }
                idx += 2;
            }
            "--lr" => {
                match parse_f32(rest.get(idx + 1), "--lr") {
                    Ok(v) if v > 0.0 => peak_lr = v,
                    _ => return ExitCode::from(2),
                }
                idx += 2;
            }
            "--min-lr" => {
                match parse_f32(rest.get(idx + 1), "--min-lr") {
                    Ok(v) if v >= 0.0 => min_lr = v,
                    _ => return ExitCode::from(2),
                }
                idx += 2;
            }
            "--warmup" => {
                match parse_usize(rest.get(idx + 1), "--warmup") {
                    Ok(v) => warmup_steps = v,
                    Err(()) => return ExitCode::from(2),
                }
                idx += 2;
            }
            "--wd" => {
                match parse_f32(rest.get(idx + 1), "--wd") {
                    Ok(v) if v >= 0.0 => weight_decay = v,
                    _ => return ExitCode::from(2),
                }
                idx += 2;
            }
            "--save-checkpoint" => {
                let Some(p) = rest.get(idx + 1) else {
                    eprintln!("error: `--save-checkpoint` requires a .safetensors path");
                    return ExitCode::from(2);
                };
                save_checkpoint = Some(PathBuf::from(p));
                idx += 2;
            }
            "--save-every" => {
                match parse_usize(rest.get(idx + 1), "--save-every") {
                    Ok(v) => save_every = v,
                    Err(()) => return ExitCode::from(2),
                }
                idx += 2;
            }
            "--resume" => {
                let Some(p) = rest.get(idx + 1) else {
                    eprintln!("error: `--resume` requires a checkpoint .safetensors path");
                    return ExitCode::from(2);
                };
                resume_checkpoint = Some(PathBuf::from(p));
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
            "--fp32" => {
                model.use_twobit_tc = false;
                idx += 1;
            }
            other => {
                eprintln!("error: unknown option `{other}` for `strata train`");
                return ExitCode::from(2);
            }
        }
    }

    let Some(data) = data_path else {
        eprintln!("error: `strata train` requires `--data <corpus.txt|shards_dir|tokens.bin>`");
        return ExitCode::from(2);
    };

    let Ok(devs) = detect_cuda_devices() else {
        eprintln!("error: `strata train` requires a live CUDA GPU");
        return ExitCode::from(1);
    };
    let Some(dev) = devs.first() else {
        eprintln!("error: no CUDA GPU detected");
        return ExitCode::from(1);
    };
    let session = match CudaSession::new(dev.ordinal) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed creating CUDA session: {e}");
            return ExitCode::from(1);
        }
    };

    let cfg = PretrainConfig {
        data_path: data,
        shard_format,
        tokenizer_path,
        model,
        total_steps,
        lr_schedule_steps: None,
        grad_accum_steps,
        grad_clip_norm,
        peak_lr,
        min_lr,
        warmup_steps,
        weight_decay,
        seed,
        save_checkpoint,
        save_every,
        resume_checkpoint,
    };

    println!(
        "=== Strata Pretraining Engine (GPU: {} | L={} D={} H={} E={} V={} | accum={} clip={:.2}) ===",
        session.device,
        cfg.model.num_layers,
        cfg.model.d_model,
        cfg.model.num_heads,
        cfg.model.num_experts,
        cfg.model.vocab_size,
        cfg.grad_accum_steps,
        cfg.grad_clip_norm,
    );
    println!(
        "{:>6} | {:>9} | {:>10} | {:>9} | {:>10} | {:>10}",
        "step", "loss", "lr", "grad_norm", "tok/s", "vram_mib"
    );

    let report = match run_pretraining(&session, &cfg, |tel| {
        println!(
            "{:>6} | {:>9.4} | {:>10.6} | {:>9.4} | {:>10.1} | {:>10.2}",
            tel.step, tel.loss, tel.lr, tel.grad_norm, tel.tokens_per_sec, tel.peak_vram_mib
        );
    }) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("pretrain error: {e}");
            return ExitCode::from(1);
        }
    };

    let first_loss = report.history.first().map_or(0.0, |t| t.loss);
    let last_loss = report.history.last().map_or(0.0, |t| t.loss);
    println!(
        "done: {} step(s) | params={} | vocab={} | shards={} ({} toks) | loss {:.4} -> {:.4} | mean {:.1} tok/s | peak {:.2} MiB",
        report.steps_executed,
        report.total_params,
        report.vocab_size,
        report.shard_count,
        report.total_corpus_tokens,
        first_loss,
        last_loss,
        report.mean_tokens_per_sec,
        report.peak_vram_mib,
    );
    if let Some(ckpt) = &report.checkpoint_saved {
        println!("checkpoint saved: {}", ckpt.display());
    }
    if let Some(tok) = &report.tokenizer_saved {
        println!("tokenizer saved: {}", tok.display());
    }
    ExitCode::SUCCESS
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChatDevice {
    Auto,
    Cuda,
    Cpu,
}

pub fn cmd_chat(rest: &[String]) -> ExitCode {
    let mut ckpt_path: Option<PathBuf> = None;
    let mut tokenizer_path: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut max_tokens: usize = 64;
    let mut temperature: f32 = 0.7;
    let mut top_k: usize = 32;
    let mut seed: u64 = 42;
    let mut max_seq: usize = 512;
    let mut device = ChatDevice::Auto;
    let mut use_twobit_tc = true;
    let mut idx = 0;

    while idx < rest.len() {
        match rest[idx].as_str() {
            "--tokenizer" => {
                let Some(p) = rest.get(idx + 1) else {
                    eprintln!("error: `--tokenizer` requires a tokenizer.json path");
                    return ExitCode::from(2);
                };
                tokenizer_path = Some(PathBuf::from(p));
                idx += 2;
            }
            "--prompt" => {
                let Some(p) = rest.get(idx + 1) else {
                    eprintln!("error: `--prompt` requires a string");
                    return ExitCode::from(2);
                };
                prompt = Some(p.clone());
                idx += 2;
            }
            "--tokens" => {
                match parse_usize(rest.get(idx + 1), "--tokens") {
                    Ok(n) if n > 0 => max_tokens = n,
                    _ => return ExitCode::from(2),
                }
                idx += 2;
            }
            "--temperature" | "--temp" => {
                match parse_f32(rest.get(idx + 1), "--temperature") {
                    Ok(v) if v >= 0.0 => temperature = v,
                    _ => return ExitCode::from(2),
                }
                idx += 2;
            }
            "--top-k" => {
                match parse_usize(rest.get(idx + 1), "--top-k") {
                    Ok(k) => top_k = k,
                    Err(()) => return ExitCode::from(2),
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
                match parse_usize(rest.get(idx + 1), "--max-seq") {
                    Ok(n) if n > 0 => max_seq = n,
                    _ => return ExitCode::from(2),
                }
                idx += 2;
            }
            "--fp32" => {
                use_twobit_tc = false;
                idx += 1;
            }
            "--device" => {
                let Some(d) = rest.get(idx + 1) else {
                    eprintln!("error: `--device` requires auto|cuda|cpu");
                    return ExitCode::from(2);
                };
                device = match d.as_str() {
                    "auto" => ChatDevice::Auto,
                    "cuda" | "gpu" => ChatDevice::Cuda,
                    "cpu" => ChatDevice::Cpu,
                    other => {
                        eprintln!("error: unknown `--device` `{other}`");
                        return ExitCode::from(2);
                    }
                };
                idx += 2;
            }
            arg if arg.starts_with('-') => {
                eprintln!("error: unknown option `{arg}` for `strata chat`");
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
        eprintln!("error: `strata chat` requires a `<checkpoint.safetensors>` path");
        return ExitCode::from(2);
    };

    // Resolve BPE tokenizer from `--tokenizer`, checkpoint metadata, or byte-level fallback.
    let tokenizer = if let Some(ref tp) = tokenizer_path {
        match BpeTokenizer::load(tp) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("tokenizer load error: {e}");
                return ExitCode::from(1);
            }
        }
    } else if let Ok(sf) = read_safetensors(&ckpt)
        && let Some(meta_tok) = sf.metadata.get("tokenizer")
        && PathBuf::from(meta_tok).is_file()
    {
        match BpeTokenizer::load(&PathBuf::from(meta_tok)) {
            Ok(t) => t,
            Err(_) => BpeTokenizer::byte_level(),
        }
    } else {
        BpeTokenizer::byte_level()
    };

    let try_gpu = matches!(device, ChatDevice::Auto | ChatDevice::Cuda);
    let gpu_session = if try_gpu {
        detect_cuda_devices()
            .and_then(|devs| {
                let dev = devs
                    .first()
                    .ok_or(strata_runtime::RuntimeError::NoCudaDevice)?;
                CudaSession::new(dev.ordinal)
            })
            .ok()
    } else {
        None
    };

    if device == ChatDevice::Cuda && gpu_session.is_none() {
        eprintln!("error: `--device cuda` requested but no CUDA GPU is available");
        return ExitCode::from(1);
    }

    // Single-turn non-interactive mode when `--prompt` is passed.
    if let Some(single_prompt) = prompt {
        return run_single_turn(
            gpu_session.as_ref(),
            &ckpt,
            &tokenizer,
            &single_prompt,
            max_tokens,
            temperature,
            top_k,
            seed,
            max_seq,
            use_twobit_tc,
        );
    }

    // Interactive streaming REPL mode.
    let mut gpu_sampler = match gpu_session.as_ref() {
        Some(sess) => {
            match GpuKvCacheSampler::from_safetensors(sess, &ckpt, max_seq, use_twobit_tc) {
                Ok(s) => Some(s),
                Err(e) => {
                    eprintln!("sampler load error: {e}");
                    return ExitCode::from(1);
                }
            }
        }
        None => None,
    };

    println!(
        "Strata Chat (ckpt: {} | vocab={} | backend={}). Type a prompt or `/quit`.",
        ckpt.display(),
        tokenizer.vocab_size(),
        if gpu_sampler.is_some() {
            "CUDA KV-Cache"
        } else {
            "CPU Oracle"
        }
    );

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut turn_seed = seed;
    let mut history = String::new();

    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else {
            break;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/quit" || trimmed == "/exit" {
            break;
        }
        history.push_str(trimmed);
        history.push('\n');
        let mut prompt_ids = tokenizer.encode(&history);
        if prompt_ids.is_empty() {
            prompt_ids.push(b'\n' as u32);
        }
        // Keep context inside KV-cache window.
        let keep = max_seq.saturating_sub(max_tokens + 2).max(1);
        if prompt_ids.len() > keep {
            prompt_ids = prompt_ids[prompt_ids.len() - keep..].to_vec();
        }
        turn_seed = turn_seed.wrapping_add(1);

        if let Some(ref mut sampler) = gpu_sampler {
            let mut gen_bytes = Vec::new();
            match sampler.generate_stream(
                &prompt_ids,
                max_tokens,
                temperature,
                top_k,
                turn_seed,
                |tok| {
                    let bs = tokenizer.decode_token_bytes(tok);
                    gen_bytes.extend_from_slice(bs);
                    let _ = stdout.write_all(bs);
                    let _ = stdout.flush();
                },
            ) {
                Ok(rep) => {
                    let _ = writeln!(
                        stdout,
                        "\n[{:.1} tok/s | {:.2} ms/tok | prefill {:.2} ms]",
                        rep.decode_tokens_per_sec, rep.ms_per_token, rep.prefill_ms
                    );
                    history.push_str(&String::from_utf8_lossy(&gen_bytes));
                }
                Err(e) => {
                    eprintln!("chat error: {e}");
                    return ExitCode::from(1);
                }
            }
        } else {
            match sample_cpu_reference(
                &ckpt,
                &prompt_ids,
                max_tokens,
                temperature,
                top_k,
                turn_seed,
            ) {
                Ok(gen_toks) => {
                    let text = tokenizer.decode(&gen_toks);
                    let _ = writeln!(stdout, "{text}");
                    history.push_str(&text);
                }
                Err(e) => {
                    eprintln!("chat cpu error: {e}");
                    return ExitCode::from(1);
                }
            }
        }
    }
    ExitCode::SUCCESS
}

#[allow(clippy::too_many_arguments)]
fn run_single_turn(
    gpu_session: Option<&CudaSession>,
    ckpt: &Path,
    tokenizer: &BpeTokenizer,
    prompt: &str,
    max_tokens: usize,
    temperature: f32,
    top_k: usize,
    seed: u64,
    max_seq: usize,
    use_twobit_tc: bool,
) -> ExitCode {
    let mut prompt_ids = tokenizer.encode(prompt);
    if prompt_ids.is_empty() {
        prompt_ids.push(b' ' as u32);
    }
    let kv_max = max_seq.max(prompt_ids.len() + max_tokens + 4);
    let mut stdout = io::stdout();

    if let Some(sess) = gpu_session {
        let mut sampler =
            match GpuKvCacheSampler::from_safetensors(sess, ckpt, kv_max, use_twobit_tc) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("sampler load error: {e}");
                    return ExitCode::from(1);
                }
            };
        let _ = write!(stdout, "{prompt}");
        let _ = stdout.flush();
        match sampler.generate_stream(&prompt_ids, max_tokens, temperature, top_k, seed, |tok| {
            let bs = tokenizer.decode_token_bytes(tok);
            let _ = stdout.write_all(bs);
            let _ = stdout.flush();
        }) {
            Ok(rep) => {
                let _ = writeln!(stdout);
                eprintln!(
                    "\n[strata chat | {} | vocab={} | prefill={:.2} ms | decode={:.1} tok/s ({:.2} ms/tok) | vram={:.2} MiB]",
                    rep.device,
                    tokenizer.vocab_size(),
                    rep.prefill_ms,
                    rep.decode_tokens_per_sec,
                    rep.ms_per_token,
                    (rep.peak_vram_bytes as f64) / (1024.0 * 1024.0),
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("chat error: {e}");
                ExitCode::from(1)
            }
        }
    } else {
        match sample_cpu_reference(ckpt, &prompt_ids, max_tokens, temperature, top_k, seed) {
            Ok(gen_toks) => {
                let text = tokenizer.decode(&gen_toks);
                let _ = writeln!(stdout, "{prompt}{text}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("chat cpu error: {e}");
                ExitCode::from(1)
            }
        }
    }
}

fn parse_usize(val: Option<&String>, flag: &str) -> Result<usize, ()> {
    let Some(raw) = val else {
        eprintln!("error: `{flag}` requires an integer value");
        return Err(());
    };
    raw.parse::<usize>().map_err(|_| {
        eprintln!("error: invalid `{flag}` integer `{raw}`");
    })
}

fn parse_f32(val: Option<&String>, flag: &str) -> Result<f32, ()> {
    let Some(raw) = val else {
        eprintln!("error: `{flag}` requires a float value");
        return Err(());
    };
    raw.parse::<f32>().map_err(|_| {
        eprintln!("error: invalid `{flag}` float `{raw}`");
    })
}
