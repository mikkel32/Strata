#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 20 Proof Suite — Fused Chunked Linear Cross-Entropy (`0 [B*T, V]` HBM) &
//! Live Silicon Autotuner (`strata tune` + `.strata-cache/schedules.json`).

use std::process::Command;

use strata_autodiff::{GradConfig, differentiate};
use strata_cli::compile_source;
use strata_codegen_cpu::{RuntimeValue, TensorData, TensorValue, run_function_value};
use strata_codegen_ptx::{PtxTarget, emit_runtime_ops_ptx};
use strata_runtime::autotuner::autotune_gemm;
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::{CudaSession, detect_cuda_devices, parse_ptxas_log};
use strata_types::MemoryTier;

fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut v = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s & 0xFFFF) as f32) / 32768.0 - 1.0;
        v.push(u * scale);
    }
    v
}

#[test]
fn live_gpu_m20_chunked_linear_ce_parity_vram_and_stdlib() {
    let Ok(devs) = detect_cuda_devices() else {
        return;
    };
    let Some(dev) = devs.first() else {
        return;
    };

    // 1. Real NVIDIA `cuLink*` CUBIN check for all chunked CE + tiled gemm_ext kernels across sm_75/80/90!
    {
        let session = CudaSession::new(dev.ordinal).expect("session");
        for target in [PtxTarget::Sm75, PtxTarget::Sm80, PtxTarget::Sm90] {
            let ptx = emit_runtime_ops_ptx(target).expect("emit runtime ops");
            let (cubin, info_log) = session
                .compile_ptx_for_target_with_log(&ptx, target)
                .unwrap_or_else(|e| panic!("cuLink* failed on {}: {e}", target.sm_str()));
            assert!(&cubin[..4] == b"\x7fELF");
            let stats = parse_ptxas_log(&info_log);
            assert_eq!(
                stats.max_lmem_bytes,
                0,
                "runtime ops on {} spilled lmem:\n{info_log}",
                target.sm_str()
            );
            assert_eq!(stats.total_spill_stores, 0);
            assert_eq!(stats.total_spill_loads, 0);
        }
    }

    // 2. Exact numerical parity of `loss`, `dH`, and `dW` vs f64 reference (`N=128, D=64, V=2048, C=256`).
    {
        let session = CudaSession::new(dev.ordinal).expect("session");
        let klib = GpuKernelLib::load(&session).expect("load kernels");
        let (n, d, v, c) = (128_usize, 64_usize, 2048_usize, 256_usize);
        let h_host = det_f32(n * d, 2001, 0.35);
        let w_host = det_f32(v * d, 2002, 0.35);
        let targets: Vec<u32> = (0..n).map(|i| ((i * 197 + 13) % v) as u32).collect();

        let d_h = session.alloc_and_upload_f32(&h_host).expect("d_h");
        let d_w = session.alloc_and_upload_f32(&w_host).expect("d_w");
        let d_t = session.alloc_and_upload_u32(&targets).expect("d_t");
        let d_dh = session.alloc_bytes(n * d * 4).expect("d_dh");
        let d_dw = session.alloc_bytes(v * d * 4).expect("d_dw");

        let (gpu_loss, scratch_bytes) = klib
            .chunked_linear_ce_fwd_bwd(
                &d_h, &d_w, &d_t, &d_dh, &d_dw, n as u32, d as u32, v as u32, c as u32,
            )
            .expect("chunked_linear_ce_fwd_bwd");
        let got_dh = d_dh.copy_to_host_f32(n * d).expect("dtoh dh");
        let got_dw = d_dw.copy_to_host_f32(v * d).expect("dtoh dw");

        // Independent f64 dense reference
        let mut ref_loss = 0.0_f64;
        let mut ref_dh = vec![0.0_f64; n * d];
        let mut ref_dw = vec![0.0_f64; v * d];
        let inv_n = 1.0 / (n as f64);
        for r in 0..n {
            let mut logits = vec![0.0_f64; v];
            let mut max_z = f64::NEG_INFINITY;
            for vv in 0..v {
                let mut z = 0.0_f64;
                for kk in 0..d {
                    z += f64::from(h_host[r * d + kk]) * f64::from(w_host[vv * d + kk]);
                }
                logits[vv] = z;
                if z > max_z {
                    max_z = z;
                }
            }
            let mut sum_exp = 0.0_f64;
            for &z in &logits {
                sum_exp += (z - max_z).exp();
            }
            let lse = max_z + sum_exp.ln();
            let tgt = targets[r] as usize;
            ref_loss += lse - logits[tgt];
            for vv in 0..v {
                let mut dz = (logits[vv] - lse).exp();
                if vv == tgt {
                    dz -= 1.0;
                }
                dz *= inv_n;
                for kk in 0..d {
                    ref_dh[r * d + kk] += dz * f64::from(w_host[vv * d + kk]);
                    ref_dw[vv * d + kk] += dz * f64::from(h_host[r * d + kk]);
                }
            }
        }
        ref_loss *= inv_n;

        let loss_err = (f64::from(gpu_loss) - ref_loss).abs();
        let dh_err = got_dh
            .iter()
            .zip(&ref_dh)
            .map(|(a, b)| (f64::from(*a) - *b).abs())
            .fold(0.0_f64, f64::max);
        let dw_err = got_dw
            .iter()
            .zip(&ref_dw)
            .map(|(a, b)| (f64::from(*a) - *b).abs())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "M20 CHUNKED LINEAR CE PARITY (N={n}, D={d}, V={v}, C={c}): \
             loss={gpu_loss:.6} (err={loss_err:.2e}), dH_err={dh_err:.2e}, dW_err={dw_err:.2e}, scratch={} KiB",
            scratch_bytes / 1024
        );
        assert!(loss_err <= 1e-4, "loss err: {loss_err}");
        assert!(dh_err <= 1e-4, "dH err: {dh_err}");
        assert!(dw_err <= 1e-4, "dW err: {dw_err}");
    }

    // 3. Real Large-Vocab Peak VRAM Reduction Proof on live RTX 2070 SUPER at V=32768 & V=65536!
    for &(n, d, v, c) in &[
        (1024_usize, 512_usize, 32768_usize, 512_usize),
        (1024, 512, 65536, 512),
    ] {
        let h_host = det_f32(n * d, 2020, 0.2);
        let w_host = det_f32(v * d, 2021, 0.2);
        let targets: Vec<u32> = (0..n).map(|i| ((i * 997 + 17) % v) as u32).collect();

        // Measure Chunked Linear CE peak VRAM in a clean CudaSession
        let (chunked_loss, chunked_scratch, chunked_peak_total) = {
            let s = CudaSession::new(dev.ordinal).expect("chunked session");
            let klib = GpuKernelLib::load(&s).expect("load kernels");
            let d_h = s.alloc_and_upload_f32(&h_host).expect("d_h");
            let d_w = s.alloc_and_upload_f32(&w_host).expect("d_w");
            let d_t = s.alloc_and_upload_u32(&targets).expect("d_t");
            let d_dh = s.alloc_bytes(n * d * 4).expect("d_dh");
            let d_dw = s.alloc_bytes(v * d * 4).expect("d_dw");
            let (loss, scratch) = klib
                .chunked_linear_ce_fwd_bwd(
                    &d_h, &d_w, &d_t, &d_dh, &d_dw, n as u32, d as u32, v as u32, c as u32,
                )
                .expect("chunked large vocab");
            (loss, scratch, s.peak_vram_bytes())
        };

        // Measure Naive Dense Linear CE (`logits [N, V]` + `probs [N, V]` + `dlogits [N, V]`) peak VRAM!
        let (naive_scratch, naive_peak_total) = {
            let s = CudaSession::new(dev.ordinal).expect("naive session");
            let _d_h = s.alloc_bytes(n * d * 4).expect("d_h");
            let _d_w = s.alloc_bytes(v * d * 4).expect("d_w");
            let _d_t = s.alloc_bytes(n * 4).expect("d_t");
            let _d_dh = s.alloc_bytes(n * d * 4).expect("d_dh");
            let _d_dw = s.alloc_bytes(v * d * 4).expect("d_dw");
            let logits_bytes = n * v * 4;
            let _d_logits = s.alloc_bytes(logits_bytes).expect("naive logits");
            let _d_probs = s.alloc_bytes(logits_bytes).expect("naive probs");
            let _d_dlogits = s.alloc_bytes(logits_bytes).expect("naive dlogits");
            ((logits_bytes * 3) as u64, s.peak_vram_bytes())
        };

        let total_vram_ratio = naive_peak_total as f64 / chunked_peak_total as f64;
        let scratch_ratio = naive_scratch as f64 / chunked_scratch as f64;
        eprintln!(
            "M20 LARGE-VOCAB VRAM (N={n}, D={d}, V={v}, C={c}): loss={chunked_loss:.4} | \
             total_peak: naive={:.1} MiB -> chunked={:.1} MiB ({total_vram_ratio:.2}x reduction) | \
             logits_scratch: naive={:.1} MiB -> chunked={:.2} MiB ({scratch_ratio:.1}x reduction)",
            naive_peak_total as f64 / 1_048_576.0,
            chunked_peak_total as f64 / 1_048_576.0,
            naive_scratch as f64 / 1_048_576.0,
            chunked_scratch as f64 / 1_048_576.0,
        );
        assert!(chunked_loss.is_finite() && chunked_loss > 0.0);
        assert!(
            total_vram_ratio >= 3.5,
            "expected >= 3.5x total peak VRAM reduction at V={v}, got {total_vram_ratio:.2}x"
        );
        assert!(scratch_ratio >= 100.0);
    }

    // 4. Pure-Strata `std::nn::chunked_cross_entropy` forward & autodiff backward parity vs `nn::cross_entropy`!
    let src = r#"
use std::nn;

fn dense_ce_loss(
    h: Tensor<f32, [4, 4], HBM>,
    w: Tensor<f32, [8, 4], HBM>,
    tgt: Tensor<f32, [4, 8], HBM>,
) -> Tensor<f32, [1, 1], HBM> {
    let logits = store_hbm(store_sram(matmul(load_reg(load_sram(h)), transpose(load_reg(load_sram(w))))));
    return nn::cross_entropy(logits, tgt);
}

fn chunked_ce_loss(
    h: Tensor<f32, [4, 4], HBM>,
    w: Tensor<f32, [8, 4], HBM>,
    tgt: Tensor<f32, [4, 8], HBM>,
) -> Tensor<f32, [1, 1], HBM> {
    return nn::chunked_cross_entropy<[4]>(h, w, tgt);
}
"#;
    let module =
        compile_source("m20_chunked_ce.str", src, false).expect("compile stdlib chunked CE");
    let (m_dense, r_dense) = differentiate(
        &module,
        &GradConfig::for_fn("dense_ce_loss").with_wrt(vec![0, 1]),
    )
    .expect("grad dense");
    let (m_chunk, r_chunk) = differentiate(
        &module,
        &GradConfig::for_fn("chunked_ce_loss").with_wrt(vec![0, 1]),
    )
    .expect("grad chunked");
    let h_tv = TensorValue {
        shape: vec![4, 4],
        tier: MemoryTier::Hbm,
        data: TensorData::F32(det_f32(16, 1, 0.5)),
    };
    let w_tv = TensorValue {
        shape: vec![8, 4],
        tier: MemoryTier::Hbm,
        data: TensorData::F32(det_f32(32, 2, 0.5)),
    };
    let mut tgt_v = vec![0.0_f32; 32];
    for (r, &tok) in [1_usize, 5, 2, 7].iter().enumerate() {
        tgt_v[r * 8 + tok] = 1.0;
    }
    let tgt_tv = TensorValue {
        shape: vec![4, 8],
        tier: MemoryTier::Hbm,
        data: TensorData::F32(tgt_v),
    };
    let out_d = run_function_value(
        &m_dense,
        &r_dense.grad_fn_name,
        &[h_tv.clone(), w_tv.clone(), tgt_tv.clone()],
    )
    .expect("run dense grad");
    let out_c = run_function_value(&m_chunk, &r_chunk.grad_fn_name, &[h_tv, w_tv, tgt_tv])
        .expect("run chunked grad");
    let (RuntimeValue::Tuple(td), RuntimeValue::Tuple(tc)) = (out_d, out_c) else {
        panic!("expected tuples");
    };
    for (idx, (a, b)) in td.iter().zip(&tc).enumerate() {
        let av = a.to_f32_vec().expect("a");
        let bv = b.to_f32_vec().expect("b");
        let err = av
            .iter()
            .zip(&bv)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            err <= 1e-4,
            "std::nn::chunked_cross_entropy output[{idx}] mismatch: {err}"
        );
    }
}

#[test]
fn live_gpu_m20_silicon_autotuner_spill_pruning_and_persistent_cache() {
    let Ok(devs) = detect_cuda_devices() else {
        return;
    };
    let Some(dev) = devs.first() else {
        return;
    };
    let session = CudaSession::new(dev.ordinal).expect("open CUDA session");
    let cache_path = std::env::temp_dir().join("strata_m20_autotune_test_schedules.json");
    let _ = std::fs::remove_file(&cache_path);

    // 1. Cold autotune sweep on live RTX 2070 SUPER at 512x512x512!
    let rep1 = autotune_gemm(
        &session,
        &cache_path,
        "examples/matmul.str::matmul_f32",
        512,
        512,
        512,
        10,
        true,
    )
    .expect("live autotune_gemm");

    assert!(!rep1.cache_hit);
    assert!(
        rep1.winner.candidates_pruned_spill >= 1,
        "expected ptxas spill gate to prune >= 1 spilling candidate, got 0"
    );
    assert_eq!(rep1.winner.spill_bytes, 0);
    assert!(rep1.winner.registers_used > 0);
    assert!(rep1.winner.measured_us > 0.0);
    assert!(
        rep1.winner.achieved_tflops > 0.5,
        "unexpectedly low autotuned TFLOP/s: {}",
        rep1.winner.achieved_tflops
    );
    assert!(
        cache_path.is_file(),
        "schedule cache file was not persisted"
    );

    eprintln!(
        "M20 LIVE SILICON AUTOTUNER ({}, 512^3): evaluated={}, pruned_spill={}, winner={} (regs={}, spill=0B) -> {:.1} us ({:.2} TFLOP/s)",
        dev.name,
        rep1.winner.candidates_evaluated,
        rep1.winner.candidates_pruned_spill,
        rep1.winner.winner.name,
        rep1.winner.registers_used,
        rep1.winner.measured_us,
        rep1.winner.achieved_tflops,
    );

    // 2. Warm reload from `.strata-cache/schedules.json` must hit cache with identical winner!
    let rep2 = autotune_gemm(
        &session,
        &cache_path,
        "examples/matmul.str::matmul_f32",
        512,
        512,
        512,
        10,
        false,
    )
    .expect("cached autotune_gemm");
    assert!(
        rep2.cache_hit,
        "second autotune call should hit persistent cache"
    );
    assert_eq!(rep2.winner.winner, rep1.winner.winner);
    assert_eq!(rep2.winner.registers_used, rep1.winner.registers_used);

    // 3. End-to-end CLI smoke: `strata tune examples/matmul.str --dims M=256,K=256,N=256`
    let strata_bin = env!("CARGO_BIN_EXE_strata");
    let out = Command::new(strata_bin)
        .args([
            "tune",
            "examples/matmul.str",
            "--dims",
            "M=256,K=256,N=256",
            "--iters",
            "5",
            "--cache",
            cache_path.to_str().expect("utf8 tmp path"),
        ])
        .current_dir(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .expect("crates")
                .parent()
                .expect("root"),
        )
        .output()
        .expect("run strata tune");
    assert!(
        out.status.success(),
        "strata tune CLI failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("Winner"),
        "missing Winner in strata tune output:\n{stdout}"
    );
    let _ = std::fs::remove_file(&cache_path);
}
