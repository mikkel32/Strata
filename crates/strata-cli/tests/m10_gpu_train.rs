use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;

static GPU_LOCK: Mutex<()> = Mutex::new(());

use strata_cli::compile_source;
use strata_codegen_cpu::run_function_value;
use strata_runtime::dataset::TokenDataset;
use strata_runtime::executor::run_function_gpu;
use strata_runtime::safetensors::{
    SafeDType, SafeTensorEntry, decode_safetensors, encode_safetensors, read_safetensors,
    write_safetensors,
};
use strata_runtime::trainer::{GpuLmConfig, GpuLmTrainer};
use strata_runtime::{CudaSession, detect_cuda_devices};
use strata_types::Bf16;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn safetensors_binary_format_and_lossless_round_trip() {
    let mut tensors = BTreeMap::new();
    let f32_vals = vec![1.5_f32, -2.25, 0.0, std::f32::consts::PI, -0.125, 42.0];
    let bf16_vals = vec![
        Bf16::from_f32(0.5),
        Bf16::from_f32(-1.25),
        Bf16::from_f32(2.0),
    ];
    let i32_vals = vec![0_i32, 17, 255, -7];
    let u8_vals = vec![0x55_u8, 0xAA, 0x1B, 0xE4, 0x00];

    tensors.insert(
        "model.emb".to_owned(),
        SafeTensorEntry::from_f32(vec![2, 3], &f32_vals),
    );
    tensors.insert(
        "model.norm".to_owned(),
        SafeTensorEntry::from_bf16(vec![3], &bf16_vals),
    );
    tensors.insert(
        "model.ids".to_owned(),
        SafeTensorEntry::from_i32(vec![4], &i32_vals),
    );
    tensors.insert(
        "model.t158_packed".to_owned(),
        SafeTensorEntry::from_u8(vec![5], u8_vals.clone()),
    );

    let mut meta = BTreeMap::new();
    meta.insert("format".to_owned(), "strata-v2.0".to_owned());
    meta.insert("step".to_owned(), "60".to_owned());

    let encoded = encode_safetensors(&tensors, &meta).expect("encode safetensors");
    // Verify HuggingFace 8-byte LE header length prefix & JSON object header.
    let header_len = u64::from_le_bytes([
        encoded[0], encoded[1], encoded[2], encoded[3], encoded[4], encoded[5], encoded[6],
        encoded[7],
    ]) as usize;
    let header_json = std::str::from_utf8(&encoded[8..8 + header_len]).expect("UTF-8 header");
    assert!(header_json.contains("\"__metadata__\""));
    assert!(header_json.contains("\"dtype\":\"F32\""));
    assert!(header_json.contains("\"dtype\":\"BF16\""));
    assert!(header_json.contains("\"data_offsets\":[0,24]"));

    // Round-trip through filesystem
    let tmp = std::env::temp_dir().join("strata_m10_roundtrip.safetensors");
    write_safetensors(&tmp, &tensors, &meta).expect("write safetensors");
    let decoded = read_safetensors(&tmp).expect("read safetensors");
    let _ = fs::remove_file(&tmp);

    assert_eq!(decoded.metadata, meta);
    assert_eq!(
        decoded.tensors["model.emb"].as_f32_vec().expect("f32"),
        f32_vals
    );
    assert_eq!(
        decoded.tensors["model.norm"].as_bf16_vec().expect("bf16"),
        bf16_vals
    );
    assert_eq!(
        decoded.tensors["model.ids"].as_i32_vec().expect("i32"),
        i32_vals
    );
    assert_eq!(decoded.tensors["model.t158_packed"].dtype, SafeDType::U8);
    assert_eq!(decoded.tensors["model.t158_packed"].bytes, u8_vals);

    // Reject truncated payload cleanly.
    assert!(decode_safetensors(&encoded[..encoded.len() - 4]).is_err());
}

#[test]
fn binary_u32_token_stream_and_byte_corpus_ingestion() {
    let corpus_path = repo_root().join("examples/data/shakespeare_corpus.txt");
    let ds = TokenDataset::load_auto(&corpus_path, 256).expect("load shakespeare corpus");
    assert!(
        ds.len() > 4000,
        "expected substantial Shakespeare corpus, got {} bytes",
        ds.len()
    );
    let (inp, tgt) = ds.sample_batch(0, 8, 64).expect("sample batch");
    assert_eq!(inp.len(), 512);
    assert_eq!(tgt.len(), 512);
    // Target at position t must equal next token input at t+1 within each sequence.
    assert_eq!(tgt[0], inp[1]);
    assert_eq!(tgt[62], inp[63]);

    // Round-trip as binary little-endian `u32` `.bin` token stream.
    let bin_path = std::env::temp_dir().join("strata_m10_tokens.bin");
    ds.write_u32_file(&bin_path).expect("write u32 .bin");
    let ds_bin = TokenDataset::load_auto(&bin_path, 256).expect("read u32 .bin");
    let _ = fs::remove_file(&bin_path);
    assert_eq!(ds_bin.tokens, ds.tokens);
}

#[test]
fn strata_run_device_cuda_matches_cpu_oracle_on_examples() {
    let root = repo_root();
    let matmul_path = root.join("examples/matmul.str");
    let src = fs::read_to_string(&matmul_path).expect("read matmul.str");
    let module = compile_source("examples/matmul.str", &src, false).expect("compile matmul.str");
    let cpu_out = run_function_value(&module, "main", &[]).expect("cpu matmul");

    let sh_path = root.join("examples/train_shakespeare_gpu.str");
    let sh_src = fs::read_to_string(&sh_path).expect("read train_shakespeare_gpu.str");
    let sh_mod = compile_source("examples/train_shakespeare_gpu.str", &sh_src, false)
        .expect("compile train_shakespeare_gpu.str");
    let sh_cpu = run_function_value(&sh_mod, "main", &[]).expect("cpu shakespeare smoke");
    assert!(sh_cpu.to_string().contains("Tensor<f32"));

    let Ok(devs) = detect_cuda_devices() else {
        return;
    };
    let Some(dev) = devs.first() else {
        return;
    };
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let session = CudaSession::new(dev.ordinal).expect("open CUDA session");
    let gpu_rep = run_function_gpu(&session, &module, "main", &[]).expect("GPU run matmul");
    assert!(
        gpu_rep.gpu_kernel_launches >= 4,
        "expected matmul.str to launch multiple GPU PTX kernels, got {}",
        gpu_rep.gpu_kernel_launches
    );
    assert_eq!(
        gpu_rep.result.to_string(),
        cpu_out.to_string(),
        "GPU vs CPU output string mismatch on examples/matmul.str"
    );

    // Also prove CLI `strata run examples/matmul.str --device cuda` and `--device cpu` match!
    let bin = env!("CARGO_BIN_EXE_strata");
    let cpu_cli = Command::new(bin)
        .current_dir(&root)
        .args(["run", "examples/matmul.str", "--device", "cpu"])
        .output()
        .expect("cli cpu");
    assert!(cpu_cli.status.success());
    let gpu_cli = Command::new(bin)
        .current_dir(&root)
        .args(["run", "examples/matmul.str", "--device", "cuda"])
        .output()
        .expect("cli cuda");
    assert!(
        gpu_cli.status.success(),
        "strata run --device cuda failed: {}",
        String::from_utf8_lossy(&gpu_cli.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&gpu_cli.stdout),
        String::from_utf8_lossy(&cpu_cli.stdout),
        "CLI --device cuda output must match --device cpu"
    );
}

#[test]
fn live_gpu_m10_step1_cpu_parity_and_shakespeare_60_step_training_with_safetensors() {
    let Ok(devs) = detect_cuda_devices() else {
        return;
    };
    let Some(dev) = devs.first() else {
        return;
    };
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let session = CudaSession::new(dev.ordinal).expect("open CUDA session");
    let root = repo_root();
    let corpus_path = root.join("examples/data/shakespeare_corpus.txt");
    let dataset = TokenDataset::load_auto(&corpus_path, 256).expect("load corpus");

    // 1. Step-1 GPU vs CPU Oracle Forward Loss & Gradient Parity (FP32 STE + TwoBitFast TC)!
    let small_inputs: Vec<u32> = (0..24).map(|i| (i * 7 + 3) % 32).collect();
    let small_targets: Vec<u32> = (0..24).map(|i| (i * 11 + 5) % 32).collect();

    let mut parity_f32 = GpuLmTrainer::new(&session, GpuLmConfig::parity_small(false), 1234)
        .expect("init small f32 trainer");
    let rep_f32 = parity_f32
        .verify_step1_cpu_parity(&small_inputs, &small_targets)
        .expect("step-1 f32 parity");
    eprintln!(
        "M10 PARITY (FP32 STE): gpu_loss={:.6}, cpu_loss={:.6}, loss_diff={:.2e}, max_grad_diff={:.2e}",
        rep_f32.gpu_loss, rep_f32.cpu_loss, rep_f32.loss_abs_diff, rep_f32.max_grad_abs_diff
    );
    assert!(
        rep_f32.loss_abs_diff <= 1e-4,
        "GPU vs CPU FP32 STE loss diff too large: {}",
        rep_f32.loss_abs_diff
    );
    assert!(
        rep_f32.max_grad_abs_diff <= 1e-3,
        "GPU vs CPU FP32 STE max grad diff too large: {}",
        rep_f32.max_grad_abs_diff
    );

    let mut parity_tc = GpuLmTrainer::new(&session, GpuLmConfig::parity_small(true), 1234)
        .expect("init small TwoBitFast TC trainer");
    let rep_tc = parity_tc
        .verify_step1_cpu_parity(&small_inputs, &small_targets)
        .expect("step-1 TwoBitFast TC parity");
    eprintln!(
        "M10 PARITY (TwoBitFast TC): gpu_loss={:.6}, cpu_loss={:.6}, loss_diff={:.2e}, max_grad_diff={:.2e}",
        rep_tc.gpu_loss, rep_tc.cpu_loss, rep_tc.loss_abs_diff, rep_tc.max_grad_abs_diff
    );
    assert!(
        rep_tc.loss_abs_diff <= 1e-2,
        "GPU vs CPU TwoBitFast TC loss diff too large: {}",
        rep_tc.loss_abs_diff
    );
    assert!(
        rep_tc.max_grad_abs_diff <= 1e-2,
        "GPU vs CPU TwoBitFast TC max grad diff too large: {}",
        rep_tc.max_grad_abs_diff
    );

    // 2. Train the 4-layer D=256 8-expert Top-2 Sparse Ternary MoE LM natively on RTX 2070 SUPER!
    let cfg = GpuLmConfig::shakespeare_4l_d256();
    let mut trainer = GpuLmTrainer::new(&session, cfg, 0x57A7_A202_6010).expect("init 4L D=256 LM");
    let train_rep = trainer
        .train_steps(&dataset, 60, 3e-3, 1e-2)
        .expect("train 60 steps on GPU");
    let first_loss = train_rep.losses[0];
    let mid_loss = train_rep.losses[29];
    let last_loss = train_rep.losses[59];
    let vram_mib = train_rep.peak_vram_bytes as f64 / (1024.0 * 1024.0);
    eprintln!(
        "M10 LIVE GPU TRAIN (4L D=256 E=8 top-2 t1.58 MoE, {} params): step1={first_loss:.4} -> step30={mid_loss:.4} -> step60={last_loss:.4} | {:.1} tok/s | {:.2}s | peak_vram={vram_mib:.2} MiB",
        train_rep.total_params, train_rep.tokens_per_sec, train_rep.elapsed_secs
    );
    assert!(
        first_loss.is_finite() && last_loss.is_finite(),
        "loss became non-finite"
    );
    assert!(
        last_loss < first_loss - 1.5,
        "expected strong loss convergence over 60 steps: first={first_loss:.4}, last={last_loss:.4}"
    );
    assert!(
        mid_loss < first_loss,
        "expected early loss reduction: first={first_loss:.4}, mid={mid_loss:.4}"
    );

    // 3. Save .safetensors checkpoint, reload into a fresh GPU trainer, and prove lossless parity!
    let ckpt_path = std::env::temp_dir().join("strata_m10_shakespeare_4l.safetensors");
    trainer
        .save_checkpoint(&ckpt_path)
        .expect("save .safetensors checkpoint");
    let ckpt_size_mb =
        fs::metadata(&ckpt_path).expect("stat ckpt").len() as f64 / (1024.0 * 1024.0);

    let (eval_in, eval_tgt) = dataset
        .sample_batch(0, cfg.batch_size, cfg.seq_len)
        .expect("eval batch");
    let loss_before = trainer
        .forward_backward_batch(&eval_in, &eval_tgt)
        .expect("eval before reload");

    let mut reloaded = GpuLmTrainer::new(&session, cfg, 9999).expect("init fresh trainer");
    reloaded
        .load_checkpoint(&ckpt_path)
        .expect("reload .safetensors checkpoint");
    let _ = fs::remove_file(&ckpt_path);

    assert_eq!(reloaded.step, 60);
    let loss_after = reloaded
        .forward_backward_batch(&eval_in, &eval_tgt)
        .expect("eval after reload");
    eprintln!(
        "M10 CHECKPOINT OK ({ckpt_size_mb:.2} MiB .safetensors): loss_before={loss_before:.6}, loss_after={loss_after:.6}, diff={:.2e}",
        (loss_before - loss_after).abs()
    );
    assert!(
        (loss_before - loss_after).abs() <= 1e-5,
        "reloaded checkpoint loss diverged beyond f32 atomic tolerance: before={loss_before}, after={loss_after}"
    );
}
