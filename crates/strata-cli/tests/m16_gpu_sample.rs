#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 16 Proof Suite — Real `strata sample` Streaming GPU Generation with Persistent
//! Per-Layer KV-Cache and Memory-Bound `M=1` `t1.58 TwoBitFast` Tensor Core Decode.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use strata_runtime::dataset::TokenDataset;
use strata_runtime::sampler::{GpuKvCacheSampler, sample_cpu_reference};
use strata_runtime::trainer::{GpuLmConfig, GpuLmTrainer};
use strata_runtime::{CudaSession, detect_cuda_devices};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

#[test]
fn live_gpu_m16_kv_cache_streaming_sample_matches_cpu_and_measures_decode_tps() {
    let Ok(devs) = detect_cuda_devices() else {
        return;
    };
    let Some(dev) = devs.first() else {
        return;
    };
    let session = CudaSession::new(dev.ordinal).expect("open CUDA session");

    // 1. Train a real 4L D=256 8-expert Sparse Ternary MoE LM checkpoint on Shakespeare corpus.
    let corpus = repo_root().join("examples/data/shakespeare_corpus.txt");
    let cfg = GpuLmConfig::shakespeare_4l_d256();
    let ds = TokenDataset::load_auto(&corpus, cfg.vocab_size).expect("load corpus");
    let mut trainer = GpuLmTrainer::new(&session, cfg, 0x57A7_A301_6016).expect("init trainer");
    let train_rep = trainer
        .train_steps(&ds, 25, 4e-3, 1e-2)
        .expect("train 25 steps");
    assert!(
        train_rep.losses.last().expect("last") < train_rep.losses.first().expect("first"),
        "expected training loss to decrease"
    );

    let ckpt_path = std::env::temp_dir().join("strata_m16_shakespeare.safetensors");
    trainer
        .save_checkpoint(&ckpt_path)
        .expect("save checkpoint");

    let prompt = "ROMEO:\n";
    let prompt_tokens: Vec<u32> = prompt.as_bytes().iter().map(|&b| u32::from(b)).collect();

    // 2. Prove 100% token-for-token identical greedy decode between GPU KV-cache (FP32 STE) and CPU!
    let cpu_tokens = sample_cpu_reference(&ckpt_path, &prompt_tokens, 32, 0.0, 0, 42)
        .expect("CPU greedy reference");
    let mut gpu_fp32_sampler =
        GpuKvCacheSampler::from_safetensors(&session, &ckpt_path, 256, false)
            .expect("load GPU FP32 sampler");
    let mut streamed_fp32 = Vec::new();
    let rep_fp32 = gpu_fp32_sampler
        .generate_stream(&prompt_tokens, 32, 0.0, 0, 42, |t| streamed_fp32.push(t))
        .expect("GPU FP32 greedy generate");
    assert_eq!(streamed_fp32, rep_fp32.generated_tokens);
    assert_eq!(
        rep_fp32.generated_tokens, cpu_tokens,
        "GPU KV-cache greedy decode MUST match CPU golden oracle 100% token-for-token"
    );

    // 3. Measure live `M=1` TwoBitFast `t1.58` Tensor Core KV-cache streaming decode on RTX 2070 SUPER!
    let mut gpu_t158_sampler = GpuKvCacheSampler::from_safetensors(&session, &ckpt_path, 256, true)
        .expect("load GPU t1.58 TwoBitFast sampler");
    let mut streamed_t158 = Vec::new();
    let rep_t158 = gpu_t158_sampler
        .generate_stream(&prompt_tokens, 48, 0.0, 0, 42, |t| streamed_t158.push(t))
        .expect("GPU t1.58 generate");
    assert_eq!(streamed_t158.len(), 48);
    assert!(rep_t158.decode_tokens_per_sec > 0.0);
    // Also verify top-K temperature sampling runs cleanly & deterministically
    let rep_temp_a = gpu_t158_sampler
        .generate_stream(&prompt_tokens, 24, 0.8, 16, 123, |_| {})
        .expect("temp sample A");
    let rep_temp_b = gpu_t158_sampler
        .generate_stream(&prompt_tokens, 24, 0.8, 16, 123, |_| {})
        .expect("temp sample B");
    assert_eq!(rep_temp_a.generated_tokens, rep_temp_b.generated_tokens);

    eprintln!(
        "M16 LIVE GPU KV-CACHE STREAMING DECODE (4L D=256 8E t1.58 MoE): FP32_vs_CPU_match=32/32 | t1.58 TwoBitFast={:.1} tok/s ({:.2} ms/tok) | prefill={:.2} ms | peak_vram={:.2} MiB",
        rep_t158.decode_tokens_per_sec,
        rep_t158.ms_per_token,
        rep_t158.prefill_ms,
        rep_t158.peak_vram_bytes as f64 / (1024.0 * 1024.0)
    );

    // 4. End-to-end CLI `strata sample <ckpt.safetensors> --prompt "ROMEO:\n" --tokens 32 --device cuda`
    let bin = env!("CARGO_BIN_EXE_strata");
    let out = Command::new(bin)
        .args([
            "sample",
            ckpt_path.to_str().expect("ckpt path"),
            "--prompt",
            prompt,
            "--tokens",
            "32",
            "--temperature",
            "0.0",
            "--device",
            "cuda",
        ])
        .output()
        .expect("run strata sample");
    assert!(
        out.status.success(),
        "strata sample CLI failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("[strata sample]"));
    assert!(stderr.contains("kv_cache=GPU"));
    assert!(stderr.contains("t158_twobit_tc=true"));
    let _ = fs::remove_file(&ckpt_path);
}
