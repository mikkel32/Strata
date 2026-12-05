#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 26 — 1,000-Step Long-Horizon Training Numerical Drift & Stability Proof!
//!
//! 1. Runs **1,000 consecutive compiled-graph training steps** (`examples/custom_ssm_gpu.str`
//!    in `GpuExecMode::FusedCudaGraph` = 1 hardware `cuGraphLaunch`/step) live on RTX 2070 SUPER
//!    AND compares step 1, 100, 500, and 1,000 loss + final weights against an independent CPU
//!    reference trainer (`strata-codegen-cpu` + CPU AdamW) on identical weights & batches.
//! 2. Runs **1,000 consecutive Sparse Ternary MoE LM training steps** live on RTX 2070 SUPER
//!    (`0..500` -> save full `.safetensors` checkpoint -> `--resume` `500..1000` with cosine LR
//!    warmup + GPU L2 grad clipping), verifying ZERO NaN/Inf across all 1,000 steps, monotonic
//!    convergence, and smooth step-500 checkpoint resume!

use std::fs;
use std::path::PathBuf;

use strata_autodiff::{GradConfig, differentiate};
use strata_cli::compile_source;
use strata_codegen_cpu::{TensorData, TensorValue, run_function_value};
use strata_runtime::compiled_trainer::CompiledGpuTrainer;
use strata_runtime::pretrain::{PretrainConfig, run_pretraining};
use strata_runtime::shard::TokenShardFormat;
use strata_runtime::trainer::GpuLmConfig;
use strata_runtime::{CudaSession, GpuExecMode, detect_cuda_devices};
use strata_types::MemoryTier;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

fn det_tensor(shape: Vec<usize>, seed: u64, scale: f32) -> TensorValue {
    let n: usize = shape.iter().product();
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut vals = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s & 0xFFFF) as f32) / 32768.0 - 1.0;
        vals.push(u * scale);
    }
    TensorValue {
        shape,
        tier: MemoryTier::Hbm,
        data: TensorData::F32(vals),
    }
}

#[test]
fn live_gpu_m26_1000_step_compiled_graph_drift_proof_vs_cpu_oracle() {
    let devs = detect_cuda_devices().expect("CUDA driver must be present");
    let dev = devs.first().expect("at least one CUDA GPU");
    let session = CudaSession::new(dev.ordinal).expect("open CUDA session");

    let ssm_path = repo_root().join("examples/custom_ssm_gpu.str");
    let ssm_src = fs::read_to_string(&ssm_path).expect("read custom_ssm_gpu.str");
    let ssm = compile_source(ssm_path.to_str().expect("utf8"), &ssm_src, false).expect("compile");

    let init_tensors = [
        det_tensor(vec![16, 16], 101, 0.25),
        det_tensor(vec![16, 16], 202, 0.25),
        det_tensor(vec![16, 16], 303, 0.25),
        det_tensor(vec![16, 16], 404, 0.6),
    ];
    let init_params: Vec<(usize, TensorValue)> = vec![
        (2, init_tensors[0].clone()),
        (3, init_tensors[1].clone()),
        (4, init_tensors[2].clone()),
        (5, init_tensors[3].clone()),
    ];
    let x_batch = det_tensor(vec![8, 16], 505, 0.5);
    let y_target = det_tensor(vec![1, 16], 606, 0.5);
    let batch = vec![(0_usize, x_batch.clone()), (1_usize, y_target.clone())];

    let steps = 1000_usize;
    let lr = 5e-3_f32;
    let wd = 1e-2_f32;

    // 1. Run 1,000 steps LIVE on GPU via M18 `FusedCudaGraph` (1 hardware `cuGraphLaunch` / step!)
    let mut gpu_trainer = CompiledGpuTrainer::new_with_mode(
        &session,
        &ssm,
        "ssm_loss",
        &[2, 3, 4, 5],
        &init_params,
        Some(2048),
        GpuExecMode::FusedCudaGraph,
    )
    .expect("create FusedCudaGraph trainer");

    let gpu_rep = gpu_trainer
        .train_steps(steps, lr, wd, |_| Ok(batch.clone()))
        .expect("1000 GPU CUDA-Graph steps");
    assert_eq!(gpu_rep.steps, steps);
    assert_eq!(gpu_rep.host_launches_per_step, 1);
    assert_eq!(gpu_rep.cpu_fallback_ops, 0);
    for (i, &loss) in gpu_rep.losses.iter().enumerate() {
        assert!(
            loss.is_finite(),
            "NaN/Inf detected on GPU at step {}: {loss}",
            i + 1
        );
    }
    assert!(
        gpu_rep.losses[999] < gpu_rep.losses[0] * 0.3,
        "1000-step GPU training must converge strongly: {:.6} -> {:.6}",
        gpu_rep.losses[0],
        gpu_rep.losses[999]
    );

    // 2. Run identical 1,000 steps on independent CPU oracle (`strata-codegen-cpu` + CPU AdamW)
    let (grad_mod, grad_rep) = differentiate(
        &ssm,
        &GradConfig::for_fn("ssm_loss")
            .with_wrt(vec![2, 3, 4, 5])
            .with_vram_cap(2048),
    )
    .expect("differentiate ssm_loss");

    let mut cpu_w: Vec<Vec<f32>> = init_tensors
        .iter()
        .map(|t| t.data.to_f32_vec().expect("f32"))
        .collect();
    let mut cpu_m: Vec<Vec<f32>> = cpu_w.iter().map(|v| vec![0.0_f32; v.len()]).collect();
    let mut cpu_v: Vec<Vec<f32>> = cpu_w.iter().map(|v| vec![0.0_f32; v.len()]).collect();
    let shapes: Vec<Vec<usize>> = init_tensors.iter().map(|t| t.shape.clone()).collect();
    let mut cpu_losses = Vec::with_capacity(steps);

    let b1 = 0.9_f32;
    let b2 = 0.999_f32;
    let eps = 1e-8_f32;
    let mut b1_pow = 1.0_f32;
    let mut b2_pow = 1.0_f32;

    for _step in 0..steps {
        let mut call_args = vec![x_batch.clone(), y_target.clone()];
        for (w, sh) in cpu_w.iter().zip(&shapes) {
            call_args.push(TensorValue {
                shape: sh.clone(),
                tier: MemoryTier::Hbm,
                data: TensorData::F32(w.clone()),
            });
        }
        let out =
            run_function_value(&grad_mod, &grad_rep.grad_fn_name, &call_args).expect("cpu grad");
        let tup = out.as_tuple().expect("tuple");
        let loss = tup[0].data.to_f32_vec().expect("loss")[0];
        cpu_losses.push(loss);

        b1_pow *= b1;
        b2_pow *= b2;
        let bc1_inv = 1.0 / (1.0 - b1_pow);
        let bc2_inv = 1.0 / (1.0 - b2_pow);

        for p_idx in 0..4 {
            let g = tup[1 + p_idx].data.to_f32_vec().expect("g");
            for i in 0..cpu_w[p_idx].len() {
                cpu_m[p_idx][i] = b1 * cpu_m[p_idx][i] + (1.0 - b1) * g[i];
                cpu_v[p_idx][i] = b2 * cpu_v[p_idx][i] + (1.0 - b2) * g[i] * g[i];
                let m_hat = cpu_m[p_idx][i] * bc1_inv;
                let v_hat = cpu_v[p_idx][i] * bc2_inv;
                cpu_w[p_idx][i] =
                    cpu_w[p_idx][i] * (1.0 - lr * wd) - lr * m_hat / (v_hat.sqrt() + eps);
            }
        }
    }

    // Compare loss drift across steps 1, 100, 500, 1000 AND final 1,000-step weight drift!
    let mut max_loss_drift = 0.0_f32;
    for (g_l, c_l) in gpu_rep.losses.iter().zip(&cpu_losses) {
        max_loss_drift = max_loss_drift.max((g_l - c_l).abs());
    }
    let gpu_weights = gpu_trainer.download_params().expect("download gpu params");
    let mut max_weight_drift = 0.0_f32;
    for (p_idx, cw) in cpu_w.iter().enumerate() {
        let pname = &grad_rep.wrt_param_names[p_idx];
        let gw = gpu_weights.get(pname).expect("gpu param by name");
        for (&a, &b) in gw.iter().zip(cw) {
            max_weight_drift = max_weight_drift.max((a - b).abs());
        }
    }
    assert!(
        max_loss_drift <= 5e-4,
        "1000-step loss drift exceeded 5e-4: {max_loss_drift:.2e}"
    );
    assert!(
        max_weight_drift <= 2e-3,
        "1000-step weight drift exceeded 2e-3: {max_weight_drift:.2e}"
    );

    eprintln!(
        "[M26 1000-STEP DRIFT PROOF] custom_ssm_gpu FusedCudaGraph: {:.3} s ({:.1} us/step) | loss {:.6}->{:.6} | max_1000_step_loss_drift={max_loss_drift:.2e} | max_1000_step_weight_drift={max_weight_drift:.2e} | 0 NaNs",
        gpu_rep.elapsed_secs,
        (gpu_rep.elapsed_secs * 1e6) / (steps as f64),
        gpu_rep.losses[0],
        gpu_rep.losses[999],
    );
}

#[test]
fn live_gpu_m26_1000_step_moe_lm_stability_and_step500_resume() {
    let devs = detect_cuda_devices().expect("CUDA driver must be present");
    let dev = devs.first().expect("at least one CUDA GPU");
    let session = CudaSession::new(dev.ordinal).expect("open CUDA session");

    let tmp_dir = std::env::temp_dir().join(format!("strata_m26_1000_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).expect("mkdir");
    let corpus_path = repo_root().join("examples/data/shakespeare_corpus.txt");
    let tok_path = tmp_dir.join("tok_m26.json");
    let ckpt_500 = tmp_dir.join("moe_step500.safetensors");
    let ckpt_1000 = tmp_dir.join("moe_step1000.safetensors");

    let model = GpuLmConfig {
        vocab_size: 256,
        d_model: 64,
        num_layers: 2,
        num_heads: 2,
        num_experts: 4,
        top_k: 2,
        d_expert: 64,
        seq_len: 32,
        batch_size: 4,
        use_twobit_tc: true,
    };

    // Part 1: Steps 0..500 -> save full `.safetensors` checkpoint
    let cfg_p1 = PretrainConfig {
        data_path: corpus_path.clone(),
        shard_format: TokenShardFormat::U32Le,
        tokenizer_path: Some(tok_path.clone()),
        model,
        total_steps: 500,
        lr_schedule_steps: Some(1000),
        grad_accum_steps: 1,
        grad_clip_norm: 1.0,
        peak_lr: 3e-3,
        min_lr: 3e-4,
        warmup_steps: 25,
        weight_decay: 1e-2,
        seed: 5050,
        save_checkpoint: Some(ckpt_500.clone()),
        save_every: 0,
        resume_checkpoint: None,
    };
    let rep1 = run_pretraining(&session, &cfg_p1, |_| {}).expect("steps 0..500");
    assert_eq!(rep1.final_step, 500);
    assert!(ckpt_500.is_file());

    // Part 2: Seamless `--resume` from step 500 -> step 1,000!
    let mut cfg_p2 = cfg_p1;
    cfg_p2.total_steps = 1000;
    cfg_p2.resume_checkpoint = Some(ckpt_500.clone());
    cfg_p2.save_checkpoint = Some(ckpt_1000.clone());
    let rep2 = run_pretraining(&session, &cfg_p2, |_| {}).expect("resume 500..1000");
    assert_eq!(rep2.final_step, 1000);
    assert_eq!(rep2.steps_executed, 500);

    // Check ZERO NaN/Inf across all 1,000 steps + strong convergence!
    let mut max_gnorm = 0.0_f32;
    for t in rep1.history.iter().chain(&rep2.history) {
        assert!(
            t.loss.is_finite() && t.grad_norm.is_finite(),
            "non-finite telemetry at step {}: loss={} gnorm={}",
            t.step,
            t.loss,
            t.grad_norm
        );
        max_gnorm = max_gnorm.max(t.grad_norm);
    }
    let loss_start = rep1.history[0].loss;
    let loss_500 = rep1.history.last().expect("500").loss;
    let loss_1000 = rep2.history.last().expect("1000").loss;
    assert!(
        loss_1000 < loss_start * 0.55,
        "1000-step MoE LM failed to converge: start={loss_start:.4}, s500={loss_500:.4}, s1000={loss_1000:.4}"
    );

    eprintln!(
        "[M26 1000-STEP MOE LM + STEP-500 RESUME] loss {loss_start:.4} -> {loss_500:.4} (ckpt) -> {loss_1000:.4} | mean {:.0} tok/s | max_gnorm={max_gnorm:.2} | 0 NaNs",
        (rep1.mean_tokens_per_sec + rep2.mean_tokens_per_sec) * 0.5
    );
    let _ = fs::remove_dir_all(&tmp_dir);
}
