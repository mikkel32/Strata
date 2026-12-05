//! Milestone 24 — Production Pretraining Loop Engine (`strata train`).
//!
//! Combines `BpeTokenizer`, `StreamingShardLoader`, cosine LR schedule with linear warmup,
//! multi-microbatch gradient accumulation, GPU global L2 gradient clipping, `.safetensors`
//! full checkpoint save & seamless `--resume` (weights + AdamW `m`/`v` + step + shard cursor),
//! and structured live per-step telemetry.

use std::collections::BTreeMap;
use std::f32::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::bpe::BpeTokenizer;
use crate::shard::{StreamingShardLoader, TokenShardFormat, write_token_shard};
use crate::trainer::{GpuLmConfig, GpuLmTrainer};
use crate::{CudaSession, RuntimeError};

/// Exact linear warmup + cosine learning-rate decay schedule (`step` is 0-indexed).
#[must_use]
pub fn cosine_warmup_lr(
    step: usize,
    total_steps: usize,
    warmup_steps: usize,
    peak_lr: f32,
    min_lr: f32,
) -> f32 {
    if total_steps == 0 {
        return peak_lr;
    }
    if warmup_steps > 0 && step < warmup_steps {
        return peak_lr * ((step + 1) as f32) / (warmup_steps as f32);
    }
    if step >= total_steps {
        return min_lr;
    }
    let decay_steps = total_steps.saturating_sub(warmup_steps).max(1);
    let progress =
        ((step.saturating_sub(warmup_steps)) as f32 / (decay_steps as f32)).clamp(0.0, 1.0);
    let cosine = 0.5 * (1.0 + (PI * progress).cos());
    min_lr + (peak_lr - min_lr) * cosine
}

/// Complete configuration for a production `strata train` run.
#[derive(Debug, Clone)]
pub struct PretrainConfig {
    pub data_path: PathBuf,
    pub shard_format: TokenShardFormat,
    pub tokenizer_path: Option<PathBuf>,
    pub model: GpuLmConfig,
    pub total_steps: usize,
    /// Optional cosine LR horizon (defaults to `total_steps`; preserves exact cosine decay across `--resume`).
    pub lr_schedule_steps: Option<usize>,
    pub grad_accum_steps: usize,
    pub grad_clip_norm: f32,
    pub peak_lr: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub weight_decay: f32,
    pub seed: u64,
    pub save_checkpoint: Option<PathBuf>,
    pub save_every: usize,
    pub resume_checkpoint: Option<PathBuf>,
}

/// Live telemetry snapshot emitted after every optimizer step.
#[derive(Debug, Clone, Copy)]
pub struct StepTelemetry {
    pub step: usize,
    pub loss: f32,
    pub lr: f32,
    pub grad_norm: f32,
    pub tokens_per_sec: f64,
    pub peak_vram_mib: f64,
    pub shard_cursor: u64,
}

/// Summary report returned after `run_pretraining` completes.
#[derive(Debug, Clone)]
pub struct PretrainReport {
    pub device: String,
    pub total_params: usize,
    pub vocab_size: usize,
    pub shard_count: usize,
    pub total_corpus_tokens: u64,
    pub steps_executed: usize,
    pub final_step: u32,
    pub final_shard_cursor: u64,
    pub history: Vec<StepTelemetry>,
    pub elapsed_secs: f64,
    pub mean_tokens_per_sec: f64,
    pub peak_vram_mib: f64,
    pub checkpoint_saved: Option<PathBuf>,
    pub tokenizer_saved: Option<PathBuf>,
}

/// Execute production GPU pretraining with streaming shards, BPE tokenization, cosine LR warmup,
/// gradient accumulation, GPU global L2 clipping, and full checkpoint save/resume.
pub fn run_pretraining<F>(
    session: &CudaSession,
    cfg: &PretrainConfig,
    mut on_step: F,
) -> Result<PretrainReport, RuntimeError>
where
    F: FnMut(&StepTelemetry),
{
    if cfg.grad_accum_steps == 0 {
        return Err(RuntimeError::InvalidArgument(
            "grad_accum_steps must be >= 1".to_owned(),
        ));
    }
    if cfg.total_steps == 0 {
        return Err(RuntimeError::InvalidArgument(
            "total_steps must be >= 1".to_owned(),
        ));
    }

    // 1. Resolve model config (auto-inferring exact dims on `--resume`).
    let mut model_cfg = if let Some(ref resume_path) = cfg.resume_checkpoint {
        GpuLmTrainer::config_from_checkpoint(
            resume_path,
            cfg.model.seq_len,
            cfg.model.batch_size,
            cfg.model.use_twobit_tc,
        )?
    } else {
        cfg.model
    };

    // 2. Prepare tokenizer + streaming `.bin` shard loader (auto-tokenizing raw text if needed).
    let is_binary_input = cfg.data_path.is_dir()
        || cfg
            .data_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("bin"));

    let mut temp_shard_path: Option<PathBuf> = None;
    let mut saved_tok_path: Option<PathBuf> = None;
    let shard_input_path = if is_binary_input {
        if let Some(ref tok_p) = cfg.tokenizer_path
            && tok_p.is_file()
        {
            let tok = BpeTokenizer::load(tok_p)?;
            if cfg.resume_checkpoint.is_none() {
                model_cfg.vocab_size = tok.vocab_size();
            }
        }
        cfg.data_path.clone()
    } else {
        let raw_bytes = fs::read(&cfg.data_path).map_err(|e| {
            RuntimeError::InvalidArgument(format!(
                "failed reading text corpus `{}`: {e}",
                cfg.data_path.display()
            ))
        })?;
        let tok = if let Some(ref tok_p) = cfg.tokenizer_path
            && tok_p.is_file()
        {
            BpeTokenizer::load(tok_p)?
        } else if model_cfg.vocab_size > 256 {
            let trained = BpeTokenizer::train_from_bytes(&raw_bytes, model_cfg.vocab_size)?;
            if let Some(ref tok_p) = cfg.tokenizer_path {
                trained.save(tok_p)?;
                saved_tok_path = Some(tok_p.clone());
            }
            trained
        } else {
            let byte_tok = BpeTokenizer::byte_level();
            if let Some(ref tok_p) = cfg.tokenizer_path {
                byte_tok.save(tok_p)?;
                saved_tok_path = Some(tok_p.clone());
            }
            byte_tok
        };
        if cfg.resume_checkpoint.is_none() {
            model_cfg.vocab_size = tok.vocab_size();
        }
        let encoded = tok.encode_bytes(&raw_bytes);
        let tmp_bin = std::env::temp_dir().join(format!(
            "strata_m24_shard_{}_{}.bin",
            std::process::id(),
            cfg.seed
        ));
        write_token_shard(&tmp_bin, &encoded, TokenShardFormat::U32Le)?;
        temp_shard_path = Some(tmp_bin.clone());
        tmp_bin
    };

    let shard_fmt = if temp_shard_path.is_some() {
        TokenShardFormat::U32Le
    } else {
        cfg.shard_format
    };
    let mut loader =
        StreamingShardLoader::open(&shard_input_path, shard_fmt, model_cfg.vocab_size)?;

    // 3. Instantiate persistent GPU-resident Sparse Ternary MoE trainer and restore checkpoint if resuming.
    let mut trainer = GpuLmTrainer::new(session, model_cfg, cfg.seed)?;
    if let Some(ref resume_path) = cfg.resume_checkpoint {
        let meta = trainer.load_full_checkpoint(resume_path)?;
        if let Some(cursor_str) = meta.get("shard_cursor")
            && let Ok(cur) = cursor_str.parse::<u64>()
        {
            loader.set_cursor(cur);
        }
    }

    let start_step = trainer.step as usize;
    let end_step = cfg.total_steps.max(start_step);
    let lr_horizon = cfg.lr_schedule_steps.unwrap_or(end_step).max(end_step);
    let steps_to_run = end_step.saturating_sub(start_step);
    let tokens_per_opt_step = model_cfg.batch_size * model_cfg.seq_len * cfg.grad_accum_steps;

    let mut history = Vec::with_capacity(steps_to_run);
    let run_t0 = Instant::now();

    for global_step in start_step..end_step {
        let step_t0 = Instant::now();
        let lr = cosine_warmup_lr(
            global_step,
            lr_horizon,
            cfg.warmup_steps,
            cfg.peak_lr,
            cfg.min_lr,
        );

        let mut micro_owned = Vec::with_capacity(cfg.grad_accum_steps);
        for _ in 0..cfg.grad_accum_steps {
            micro_owned.push(loader.next_batch(model_cfg.batch_size, model_cfg.seq_len)?);
        }
        let micro_refs: Vec<(&[u32], &[u32])> = micro_owned
            .iter()
            .map(|(inp, tgt)| (inp.as_slice(), tgt.as_slice()))
            .collect();

        let loss = trainer.forward_backward_accumulated(&micro_refs)?;
        let grad_norm = trainer.grad_l2_norm_and_clip(cfg.grad_clip_norm)?;
        trainer.optimizer_step(lr, cfg.weight_decay)?;
        session.synchronize()?;

        let step_secs = step_t0.elapsed().as_secs_f64().max(1e-9);
        let tok_s = (tokens_per_opt_step as f64) / step_secs;
        let peak_vram_mib = (session.peak_vram_bytes() as f64) / (1024.0 * 1024.0);

        let tel = StepTelemetry {
            step: trainer.step as usize,
            loss,
            lr,
            grad_norm,
            tokens_per_sec: tok_s,
            peak_vram_mib,
            shard_cursor: loader.cursor(),
        };
        on_step(&tel);
        history.push(tel);

        if cfg.save_every > 0
            && (trainer.step as usize).is_multiple_of(cfg.save_every)
            && let Some(ref ckpt_path) = cfg.save_checkpoint
        {
            save_with_cursor(&trainer, ckpt_path, loader.cursor(), &cfg.tokenizer_path)?;
        }
    }

    let mut saved_ckpt = None;
    if let Some(ref ckpt_path) = cfg.save_checkpoint {
        save_with_cursor(&trainer, ckpt_path, loader.cursor(), &cfg.tokenizer_path)?;
        saved_ckpt = Some(ckpt_path.clone());
    }

    if let Some(tmp) = temp_shard_path {
        let _ = fs::remove_file(tmp);
    }

    let elapsed_secs = run_t0.elapsed().as_secs_f64().max(1e-9);
    let mean_tokens_per_sec = ((steps_to_run * tokens_per_opt_step) as f64) / elapsed_secs;
    let peak_vram_mib = (session.peak_vram_bytes() as f64) / (1024.0 * 1024.0);

    Ok(PretrainReport {
        device: session.device.to_string(),
        total_params: model_cfg.total_params(),
        vocab_size: model_cfg.vocab_size,
        shard_count: loader.shard_count(),
        total_corpus_tokens: loader.total_tokens(),
        steps_executed: steps_to_run,
        final_step: trainer.step,
        final_shard_cursor: loader.cursor(),
        history,
        elapsed_secs,
        mean_tokens_per_sec,
        peak_vram_mib,
        checkpoint_saved: saved_ckpt,
        tokenizer_saved: saved_tok_path,
    })
}

fn save_with_cursor(
    trainer: &GpuLmTrainer<'_>,
    ckpt_path: &Path,
    shard_cursor: u64,
    tok_path: &Option<PathBuf>,
) -> Result<(), RuntimeError> {
    let mut meta = BTreeMap::new();
    meta.insert("shard_cursor".to_owned(), shard_cursor.to_string());
    if let Some(tp) = tok_path {
        meta.insert("tokenizer".to_owned(), tp.display().to_string());
    }
    trainer.save_full_checkpoint(ckpt_path, &meta)
}
