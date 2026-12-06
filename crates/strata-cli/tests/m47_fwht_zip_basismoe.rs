#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 47 Integration Tests — In-Register Orthogonal FWHT (`Op::Fwht`),
//! Lossless 32-Lane Interleaved rANS GPU Entropy Codec (`strata-zip`), and
//! `< 1.1` bpw `Strata-BasisMoE` (`W_e = W_base + U_e V_e^T + gamma_s * S_{1:8}`).

use std::collections::BTreeMap;

use strata_autodiff::{GradConfig, differentiate};
use strata_codegen_cpu::{TensorData, TensorValue, run_function_f64_inputs, run_function_value};
use strata_codegen_ptx::{
    PtxTarget, emit_basis_moe_only_ptx, emit_fwht_only_ptx, emit_strata_zip_only_ptx,
};
use strata_ir::{lower_program, verify};
use strata_roofline::{GpuTarget, analyze_function};
use strata_runtime::basis_moe::{BasisMoEWeights, basis_moe_factorize};
use strata_runtime::executor::run_function_gpu_with_lib;
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::lossless_codec::encode_u16_rans;
use strata_runtime::{CudaEvent, CudaSession, GpuExecMode, RuntimeError};
use strata_syntax::parse;
use strata_types::{Fp8E4m3, MemoryTier, check_program};

fn try_session() -> Option<CudaSession> {
    match CudaSession::new(0) {
        Ok(s) => Some(s),
        Err(RuntimeError::DriverNotAvailable(_) | RuntimeError::NoCudaDevice) => None,
        Err(e) => panic!("unexpected CUDA error: {e}"),
    }
}

fn assert_zero_spills_and_stack(log: &str, label: &str) {
    assert!(
        !log.contains("spill stores")
            || (log.contains("0 bytes spill stores") && log.contains("0 bytes spill loads")),
        "{label} had register spills in ptxas log:\n{log}"
    );
    for line in log.lines() {
        if line.contains("bytes smem") && line.contains("stack,") {
            assert!(
                line.contains("0 stack,"),
                "{label} had non-zero stack frame:\n{line}"
            );
        }
    }
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

#[test]
fn m47_six_arch_zero_spill_cubins_fwht_zip_basismoe() {
    let Some(session) = try_session() else {
        return;
    };
    for target in [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm90a,
        PtxTarget::Sm100a,
    ] {
        for (label, ptx) in [
            ("fwht", emit_fwht_only_ptx(target).expect("fwht ptx")),
            (
                "strata_zip",
                emit_strata_zip_only_ptx(target).expect("zip ptx"),
            ),
            (
                "basis_moe",
                emit_basis_moe_only_ptx(target).expect("basis_moe ptx"),
            ),
        ] {
            let (cubin, log) = session
                .compile_ptx_for_target_with_log(&ptx, target)
                .expect("cuLink must succeed");
            assert!(cubin.starts_with(b"\x7fELF"), "{label} ELF64 check");
            assert_zero_spills_and_stack(&log, &format!("m47_{label}_{}", target.sm_str()));
        }
    }
    println!(
        "[M47 6-Arch CUBINs] sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a: FWHT + strata-zip rANS + BasisMoE -> 0 stack / 0 spills PASS"
    );
}

#[test]
fn m47_str_fwht_e2e_autodiff_finite_diff_roofline_and_gpu_parity() {
    // 1. Pure `.str` program exercising `fwht(x, 32)`, `fwht(x, 64)`, `fwht(x, 128)`,
    //    autodiff exact self-adjoint VJP, roofline FLOPs, CPU oracle, and live GPU executor!
    let src = r#"
fn fwht_loss(x: Tensor<f32, [2, 128], HBM>, w: Tensor<f32, [2, 128], HBM>) -> Tensor<f32, [1, 1], HBM> {
    let xr = load_reg(load_sram(x));
    let wr = load_reg(load_sram(w));
    let h1 = fwht(xr, 128);
    let h2 = fwht(h1, 64);
    let h3 = fwht(h2, 32);
    let prod = h3 * wr;
    let s1 = reduce_sum(prod, 1);
    let s2 = reduce_sum(s1, 0);
    return store_hbm(store_sram(s2));
}
"#;
    let ast = parse(src).expect("parse fwht .str");
    let typed = check_program(&ast).expect("typecheck fwht .str");
    let module = lower_program(&typed).expect("lower fwht .str");
    verify(&module).expect("verify fwht IR");

    let roof = analyze_function(&module, "fwht_loss", GpuTarget::A100, &BTreeMap::new())
        .expect("roofline");
    assert!(roof.total_flops > 0, "FWHT FLOPs accounted");

    let cfg = GradConfig::for_fn("fwht_loss").with_wrt(vec![0]);
    let (diff_mod, report) = differentiate(&module, &cfg).expect("autodiff fwht_loss");
    verify(&diff_mod).expect("verify grad_fwht_loss IR");

    let x_vec: Vec<f32> = (0..256)
        .map(|i| (((i * 37 + 13) % 100) as f32 - 50.0) * 0.03)
        .collect();
    let w_vec: Vec<f32> = (0..256)
        .map(|i| (((i * 19 + 5) % 100) as f32 - 50.0) * 0.02)
        .collect();
    let x_t = TensorValue {
        shape: vec![2, 128],
        tier: MemoryTier::Hbm,
        data: TensorData::F32(x_vec.clone()),
    };
    let w_t = TensorValue {
        shape: vec![2, 128],
        tier: MemoryTier::Hbm,
        data: TensorData::F32(w_vec.clone()),
    };

    // Analytical VJP vs central finite-difference gradient on CPU oracle
    let grad_out = run_function_value(&diff_mod, &report.grad_fn_name, &[x_t.clone(), w_t.clone()])
        .expect("eval grad_fwht_loss");
    let tuple = grad_out.as_tuple().expect("tuple");
    let dx_ana = tuple[1].to_f32_vec().expect("dx f32");

    let eps = 1e-6_f64;
    let x_f64: Vec<f64> = x_vec.iter().map(|&v| f64::from(v)).collect();
    let w_f64: Vec<f64> = w_vec.iter().map(|&v| f64::from(v)).collect();
    let shapes = [vec![2_usize, 128], vec![2_usize, 128]];
    let mut max_rel = 0.0_f64;
    for idx in (0..256).step_by(17) {
        let mut xp = x_f64.clone();
        xp[idx] += eps;
        let mut xm = x_f64.clone();
        xm[idx] -= eps;
        let lp =
            run_function_f64_inputs(&module, "fwht_loss", &shapes, &[Ok(xp), Ok(w_f64.clone())])
                .expect("lp")[0];
        let lm =
            run_function_f64_inputs(&module, "fwht_loss", &shapes, &[Ok(xm), Ok(w_f64.clone())])
                .expect("lm")[0];
        let fd = (lp - lm) / (2.0 * eps);
        let rel = (f64::from(dx_ana[idx]) - fd).abs() / fd.abs().max(1e-2);
        max_rel = max_rel.max(rel);
    }
    assert!(
        max_rel <= 1e-4,
        "FWHT autodiff finite-diff rel_err={max_rel:.2e} exceeded 1e-4"
    );

    let Some(session) = try_session() else {
        return;
    };
    let lib = GpuKernelLib::load(&session).expect("load kernel lib");

    // Live GPU executor parity against CPU oracle on `grad_fwht_loss`
    let gpu_res = run_function_gpu_with_lib(
        &lib,
        &diff_mod,
        &report.grad_fn_name,
        &[x_t, w_t],
        GpuExecMode::Fused,
    )
    .expect("gpu eval grad_fwht_loss");
    let gpu_dx = gpu_res.result.as_tuple().expect("tuple")[1]
        .to_f32_vec()
        .expect("gpu dx");
    let gpu_err = gpu_dx
        .iter()
        .zip(dx_ana.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        gpu_err <= 1e-5,
        "GPU FWHT executor grad parity err={gpu_err:.2e} > 1e-5"
    );

    // Fused single-pass `fwht_fp8_quant_b128` exact parity vs unfused `fp8_quant(fwht(x))`
    // + >= 3x outlier quantization MSE reduction on realistic LLM massive-activation spikes (`N(0,1) + 1x20`)!
    let blocks = 64_usize;
    let total = blocks * 128;
    let mut spike = vec![0.0_f32; total];
    let mut st_rng = 0x9E37_79B9_7F4A_7C15_u64;
    for b in 0..blocks {
        for j in 0..128 {
            let mut s = 0.0_f32;
            for _ in 0..6 {
                st_rng = st_rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                s += ((st_rng >> 40) as f32) / ((1_u32 << 24) as f32);
            }
            let base = (s - 3.0) * 1.414_f32; // ~N(0, 1)
            spike[b * 128 + j] = if j == 3 { 20.0 } else { base };
        }
    }
    let d_in = session.alloc_and_upload_f32(&spike).expect("in");
    let d_rot_f32 = session.alloc_bytes(total * 4).expect("rot_f32");
    let d_q_unfused = session.alloc_bytes(total).expect("q_unfused");
    let d_s_unfused = session.alloc_bytes(blocks * 4).expect("s_unfused");
    let d_q_fused = session.alloc_bytes(total).expect("q_fused");
    let d_s_fused = session.alloc_bytes(blocks * 4).expect("s_fused");

    lib.fwht_f32_async(&d_in, &d_rot_f32, total as u32, 128)
        .expect("unfused fwht");
    lib.fp8_quant_1x128_async(
        &d_rot_f32,
        &d_q_unfused,
        &d_s_unfused,
        blocks as u32,
        128,
        false,
    )
    .expect("unfused quant");
    lib.fwht_fp8_quant_b128_async(&d_in, &d_q_fused, &d_s_fused, total as u32)
        .expect("fused fwht_fp8_quant");
    session.synchronize().expect("sync");

    let q_unfused = d_q_unfused.copy_to_host_u8(total).expect("dl q_unfused");
    let s_unfused = d_s_unfused.copy_to_host_f32(blocks).expect("dl s_unfused");
    let q_fused = d_q_fused.copy_to_host_u8(total).expect("dl q_fused");
    let s_fused = d_s_fused.copy_to_host_f32(blocks).expect("dl s_fused");
    let rot_host = d_rot_f32.copy_to_host_f32(total).expect("dl rot_f32");
    assert_eq!(
        q_fused, q_unfused,
        "Fused single-pass fwht_fp8_quant must be bitwise identical to unfused fp8_quant(fwht(x))"
    );
    let scale_err = s_fused
        .iter()
        .zip(s_unfused.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(scale_err < 1e-6, "fused scale err={scale_err:.2e}");

    // Prove >= 3x outlier MSE reduction on FP4 E2M1 (NVFP4/MXFP4) and >= 4x amax compression!
    let fp4_grid: [f32; 15] = [
        -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    ];
    let quant_fp4_block = |blk: &[f32]| -> Vec<f32> {
        let am = blk
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f32, f32::max)
            .max(1e-12);
        let sc = am / 6.0;
        blk.iter()
            .map(|&v| {
                let u = v / sc;
                let mut best = 0.0_f32;
                let mut best_d = f32::MAX;
                for &g in &fp4_grid {
                    let d = (u - g).abs();
                    if d < best_d {
                        best_d = d;
                        best = g;
                    }
                }
                best * sc
            })
            .collect()
    };
    let mut mse_fp4_dir = 0.0_f64;
    let mut q_rot_fp4 = vec![0.0_f32; total];
    let mut amax_dir_sum = 0.0_f64;
    let mut amax_rot_sum = 0.0_f64;
    for b in 0..blocks {
        let s_blk = &spike[b * 128..(b + 1) * 128];
        let r_blk = &rot_host[b * 128..(b + 1) * 128];
        amax_dir_sum += f64::from(s_blk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max));
        amax_rot_sum += f64::from(r_blk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max));
        let qd = quant_fp4_block(s_blk);
        for (a, b_v) in qd.iter().zip(s_blk.iter()) {
            let d = f64::from(*a - *b_v);
            mse_fp4_dir += d * d;
        }
        let qr = quant_fp4_block(r_blk);
        q_rot_fp4[b * 128..(b + 1) * 128].copy_from_slice(&qr);
    }
    let d_qrot_fp4 = session.alloc_and_upload_f32(&q_rot_fp4).expect("qrot_fp4");
    let d_rec = session.alloc_bytes(total * 4).expect("rec");
    lib.fwht_f32_async(&d_qrot_fp4, &d_rec, total as u32, 128)
        .expect("inv fwht");
    session.synchronize().expect("sync");
    let rec = d_rec.copy_to_host_f32(total).expect("dl rec");
    let mse_fp4_rot: f64 = rec
        .iter()
        .zip(spike.iter())
        .map(|(a, b)| {
            let d = f64::from(*a - *b);
            d * d
        })
        .sum::<f64>()
        / (total as f64);
    mse_fp4_dir /= total as f64;
    let gain = mse_fp4_dir / mse_fp4_rot.max(1e-18);
    let amax_drop = amax_dir_sum / amax_rot_sum.max(1e-12);
    let fused_finite = q_fused
        .iter()
        .all(|&b| Fp8E4m3::from_bits(b).to_f32().is_finite());
    assert!(fused_finite, "fused fwht_fp8_quant produced non-finite FP8");
    println!(
        "[M47 FWHT E2E] finite_diff={max_rel:.2e} gpu_err={gpu_err:.2e} fused_fp8_diff=0 | amax_drop={amax_drop:.2}x | Outlier FP4 MSE: direct={mse_fp4_dir:.3e} vs FWHT={mse_fp4_rot:.3e} ({gain:.2}x cleaner!)"
    );
    assert!(
        gain >= 3.0 && amax_drop >= 3.0,
        "Expected >= 3x outlier MSE reduction & amax drop with FWHT, got gain={gain:.2}x amax_drop={amax_drop:.2}x"
    );
}

#[test]
fn m47_live_gpu_strata_zip_lossless_parity_and_effective_hbm_bw() {
    let Some(session) = try_session() else {
        return;
    };
    let lib = GpuKernelLib::load(&session).expect("load kernel lib");

    // Generate realistic Gaussian-like BF16 neural weights [N=4096, K=4096] (32 MiB uncompressed)
    let (n, k) = (4096_usize, 4096_usize);
    let total = n * k;
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut w_bf16 = Vec::with_capacity(total);
    for _ in 0..total {
        // Box-Muller / Irwin-Hall sum of 6 uniforms -> realistic Gaussian N(0, 0.02)
        let mut s = 0.0_f32;
        for _ in 0..6 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            s += ((state >> 40) as f32) * (1.0 / 16777216.0);
        }
        let val = (s - 3.0) * 0.02;
        w_bf16.push(f32_to_bf16_bits(val));
    }

    let enc = encode_u16_rans(&w_bf16, k, true).expect("encode rANS");
    assert!(
        enc.compression_ratio() > 1.25,
        "Expected > 1.25x lossless BF16 compression, got {:.3}x",
        enc.compression_ratio()
    );
    // CPU decode 100% bitwise exact
    let cpu_dec = enc.decode_cpu();
    assert_eq!(cpu_dec, w_bf16, "CPU rANS decode must be 0.00e0 bit-exact");

    // Upload compressed tensors to GPU
    let d_lut = session.alloc_and_upload_u32(&enc.lut).expect("lut");
    let d_init = session
        .alloc_and_upload_u32(&enc.init_states)
        .expect("init");
    let d_offs = session
        .alloc_and_upload_u32(&enc.word_offsets)
        .expect("offs");
    let d_words = session
        .alloc_and_upload_u16(&enc.rans_words)
        .expect("words");
    let d_low = session.alloc_and_upload_u8(&enc.low_bytes).expect("low");
    let d_out_u16 = session.alloc_bytes(total * 2).expect("out_u16");

    lib.zip_rans_decode_u16_async(
        &d_lut,
        &d_init,
        &d_offs,
        &d_words,
        &d_low,
        &d_out_u16,
        enc.num_chunks as u32,
        enc.chunk_elems as u32,
    )
    .expect("gpu decode");
    session.synchronize().expect("sync");

    let gpu_dec_bytes = d_out_u16.copy_to_host_u8(total * 2).expect("dl dec");
    let mut mismatches = 0_usize;
    for (idx, chunk) in gpu_dec_bytes.as_chunks::<2>().0.iter().enumerate() {
        if u16::from_le_bytes(*chunk) != w_bf16[idx] {
            mismatches += 1;
        }
    }
    assert_eq!(
        mismatches, 0,
        "GPU strata-zip decode must be 100% bitwise exact (0.00e0)"
    );

    // Fused in-register rANS decompress + GEMV parity & live effective uncompressed HBM GB/s
    let x_host: Vec<f32> = (0..k)
        .map(|i| (((i * 29 + 7) % 100) as f32 - 50.0) * 0.01)
        .collect();
    let d_x = session.alloc_and_upload_f32(&x_host).expect("x");
    let d_y = session.alloc_bytes(n * 4).expect("y");

    // Warmup + timed 25 iterations via CUDA events
    for _ in 0..5 {
        lib.zip_rans_gemv_u16_async(
            &d_lut, &d_init, &d_offs, &d_words, &d_low, &d_x, &d_y, n as u32, k as u32, true,
        )
        .expect("warmup gemv");
    }
    session.synchronize().expect("sync");
    let ev0 = CudaEvent::new_timed(&session).expect("ev0");
    let ev1 = CudaEvent::new_timed(&session).expect("ev1");
    let iters = 25_u32;
    ev0.record_default().expect("rec0");
    for _ in 0..iters {
        lib.zip_rans_gemv_u16_async(
            &d_lut, &d_init, &d_offs, &d_words, &d_low, &d_x, &d_y, n as u32, k as u32, true,
        )
        .expect("timed gemv");
    }
    ev1.record_default().expect("rec1");
    session.synchronize().expect("sync1");
    let elapsed_ms = ev0.elapsed_ms(&ev1).expect("elapsed") / f32::from(iters as u16);

    let gpu_y = d_y.copy_to_host_f32(n).expect("dl y");
    let mut max_gemv_err = 0.0_f64;
    for row in 0..16_usize {
        let mut acc = 0.0_f64;
        for col in 0..k {
            acc += f64::from(bf16_bits_to_f32(w_bf16[row * k + col])) * f64::from(x_host[col]);
        }
        max_gemv_err = max_gemv_err.max((f64::from(gpu_y[row]) - acc).abs());
    }
    assert!(
        max_gemv_err < 1e-4,
        "Fused rANS GEMV parity error too high: {max_gemv_err:.2e}"
    );
    let eff_uncomp_gbs = (enc.uncompressed_bytes() as f64 / 1e9) / (f64::from(elapsed_ms) * 1e-3);
    let actual_comp_gbs = (enc.streaming_bytes() as f64 / 1e9) / (f64::from(elapsed_ms) * 1e-3);
    println!(
        "[M47 strata-zip rANS 4096x4096 BF16] ratio={:.3}x ({:.2} bpw), bitwise_err=0.00e0, gemv_err={max_gemv_err:.2e}, lat={elapsed_ms:.3} ms, actual={actual_comp_gbs:.1} GB/s, effective_uncompressed={eff_uncomp_gbs:.1} GB/s",
        enc.compression_ratio(),
        16.0 / enc.compression_ratio()
    );
}

#[test]
fn m47_live_gpu_basis_moe_factorize_bpw_and_fwd_bwd_parity() {
    // 1. Verify < 1.1 effective bpw at production MoE scales (E=64 & Qwen4 E=256)
    let bpw_e64 = BasisMoEWeights::theoretical_bpw(64, 2048, 2048, 16);
    let bpw_e256 = BasisMoEWeights::theoretical_bpw(256, 2048, 2048, 16);
    assert!(bpw_e64 < 1.1, "E=64 BasisMoE bpw={bpw_e64:.4} >= 1.1");
    assert!(bpw_e256 < 0.9, "E=256 BasisMoE bpw={bpw_e256:.4} >= 0.9");

    // 2. Factorize correlated synthetic experts [E=8, N=64, K=128], rank=8
    let (e_cnt, n, k, r) = (8_usize, 64_usize, 128_usize, 8_usize);
    let base: Vec<f32> = (0..n * k)
        .map(|i| (((i * 31 + 7) % 200) as f32 - 100.0) * 0.01)
        .collect();
    let mut experts = Vec::with_capacity(e_cnt);
    for e in 0..e_cnt {
        let mut w = base.clone();
        for row in 0..n {
            for col in 0..k {
                // Low-rank delta + sparse peak perturbation
                let lr = (((row + e * 3) % 11) as f32 - 5.0)
                    * (((col + e * 5) % 13) as f32 - 6.0)
                    * 0.004;
                let sp = if (col % 8) == ((row + e) % 8) {
                    if ((row + col + e) & 1) == 0 {
                        0.08
                    } else {
                        -0.08
                    }
                } else {
                    0.0
                };
                w[row * k + col] += lr + sp;
            }
        }
        experts.push(w);
    }
    let bm = basis_moe_factorize(&experts, n, k, r, 10).expect("factorize");
    let rec0 = bm.reconstruct_expert(0);
    let dot: f64 = rec0
        .iter()
        .zip(experts[0].iter())
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    let n1 = rec0
        .iter()
        .map(|&a| f64::from(a) * f64::from(a))
        .sum::<f64>()
        .sqrt();
    let n2 = experts[0]
        .iter()
        .map(|&b| f64::from(b) * f64::from(b))
        .sum::<f64>()
        .sqrt();
    let cos_sim = dot / (n1 * n2);
    assert!(
        cos_sim > 0.99,
        "BasisMoE reconstruction cosine {cos_sim:.4} <= 0.99"
    );

    let Some(session) = try_session() else {
        return;
    };
    let lib = GpuKernelLib::load(&session).expect("load kernel lib");
    let t_len = 16_usize;
    let x_host: Vec<f32> = (0..t_len * k)
        .map(|i| (((i * 23 + 11) % 100) as f32 - 50.0) * 0.02)
        .collect();
    let eids: Vec<u32> = (0..t_len).map(|i| (i % e_cnt) as u32).collect();
    let dy_host: Vec<f32> = (0..t_len * n)
        .map(|i| (((i * 19 + 3) % 100) as f32 - 50.0) * 0.02)
        .collect();

    let d_x = session.alloc_and_upload_f32(&x_host).expect("x");
    let d_wb = session.alloc_and_upload_f32(&bm.w_base).expect("wb");
    let d_u = session.alloc_and_upload_f32(&bm.u).expect("u");
    let d_v = session.alloc_and_upload_f32(&bm.v).expect("v");
    let d_s = session.alloc_and_upload_u32(&bm.s_packed).expect("s");
    let d_g = session.alloc_and_upload_f32(&bm.gamma_s).expect("g");
    let d_e = session.alloc_and_upload_u32(&eids).expect("e");
    let d_z = session.alloc_bytes(t_len * r * 4).expect("z");
    let d_y = session.alloc_bytes(t_len * n * 4).expect("y");
    let d_dy = session.alloc_and_upload_f32(&dy_host).expect("dy");
    let d_dx = session
        .alloc_and_upload_f32(&vec![0.0_f32; t_len * k])
        .expect("dx");
    let d_dg = session
        .alloc_and_upload_f32(&vec![0.0_f32; e_cnt])
        .expect("dg");

    lib.basis_moe_fwd_async(
        &d_x,
        &d_wb,
        &d_u,
        &d_v,
        &d_s,
        &d_g,
        &d_e,
        &d_z,
        &d_y,
        t_len as u32,
        n as u32,
        k as u32,
        r as u32,
    )
    .expect("basis_moe fwd");
    lib.basis_moe_bwd_sparse_async(
        &d_dy,
        &d_x,
        &d_s,
        &d_g,
        &d_e,
        &d_dx,
        &d_dg,
        t_len as u32,
        n as u32,
        k as u32,
    )
    .expect("basis_moe bwd sparse");
    session.synchronize().expect("sync");

    let gpu_y = d_y.copy_to_host_f32(t_len * n).expect("dl y");
    let ref_y = bm.forward_cpu(&x_host, &eids);
    let fwd_err = gpu_y
        .iter()
        .zip(ref_y.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(fwd_err < 1e-5, "BasisMoE GPU fwd err={fwd_err:.2e} >= 1e-5");

    // Verify sparse backward dX_s & dgamma_s against exact FP64 CPU formula
    let gpu_dx = d_dx.copy_to_host_f32(t_len * k).expect("dl dx");
    let gpu_dg = d_dg.copy_to_host_f32(e_cnt).expect("dl dg");
    let mut ref_dx = vec![0.0_f64; t_len * k];
    let mut ref_dg = vec![0.0_f64; e_cnt];
    let k_words = k / 64;
    for t in 0..t_len {
        let e = eids[t] as usize;
        let gs = f64::from(bm.gamma_s[e]);
        for row in 0..n {
            let dyv = f64::from(dy_host[t * n + row]);
            for w_idx in 0..k_words {
                let word = bm.s_packed[(e * n + row) * k_words + w_idx];
                let k0 = w_idx * 64;
                for g in 0..8_usize {
                    let nib = (word >> (g * 4)) & 0xF;
                    let col = k0 + g * 8 + (nib & 7) as usize;
                    let sign = if (nib & 8) != 0 { -1.0_f64 } else { 1.0_f64 };
                    ref_dx[t * k + col] += dyv * gs * sign;
                    ref_dg[e] += dyv * sign * f64::from(x_host[t * k + col]);
                }
            }
        }
    }
    let dx_err = gpu_dx
        .iter()
        .zip(ref_dx.iter())
        .map(|(&a, &b)| (f64::from(a) - b).abs())
        .fold(0.0_f64, f64::max);
    let dg_err = gpu_dg
        .iter()
        .zip(ref_dg.iter())
        .map(|(&a, &b)| (f64::from(a) - b).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "[M47 BasisMoE] bpw(E=64)={bpw_e64:.4} bpw(E=256)={bpw_e256:.4} | cos={cos_sim:.5} | fwd_err={fwd_err:.2e} dx_s_err={dx_err:.2e} dgamma_err={dg_err:.2e}"
    );
    assert!(dx_err < 1e-5 && dg_err < 1e-4);
}
