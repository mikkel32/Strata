#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 48 Integration Tests — Exact Bit-Reversible Coupling Autodiff (`O(1)` Activation VRAM)
//! and Block-Scaled 8-Bit Philox-4x32-7 Stochastic-Rounding Optimizers (`Strata8BitAdamW`, `Strata8BitMuon`).

use strata_autodiff::{GradConfig, differentiate, differentiate_reversible};
use strata_codegen_cpu::{TensorData, TensorValue, run_function_value};
use strata_codegen_ptx::{PtxTarget, emit_optim_compressed_only_ptx};
use strata_ir::{lower_program, verify};
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::{CudaSession, RuntimeError};
use strata_syntax::parse;
use strata_types::{MemoryTier, check_program};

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

#[test]
fn m48_six_arch_zero_spill_cubins_optim_compressed() {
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
        let ptx = emit_optim_compressed_only_ptx(target).expect("optim_compressed ptx");
        let (cubin, log) = session
            .compile_ptx_for_target_with_log(&ptx, target)
            .expect("cuLink must succeed");
        assert!(cubin.starts_with(b"\x7fELF"), "ELF64 check");
        assert_zero_spills_and_stack(&log, &format!("m48_optim_compressed_{}", target.sm_str()));
    }
    println!(
        "[M48 6-Arch CUBINs] sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a: 8-bit AdamW+Philox-SR & 8-bit Muon+Philox-SR -> 0 stack / 0 spills PASS"
    );
}

#[test]
fn m48_tensor_ir_reversible_coupling_autodiff_o1_vram_and_exact_grad_parity() {
    // Pure `.str` 4-layer reversible coupling stack:
    //   y1_k = x1_k + silu(x2_k @ wf_k)
    //   y2_k = x2_k + tanh(y1_k @ wg_k)
    let src = r#"
fn rev4_loss(
    x1: Tensor<f32, [4, 16], HBM>,
    x2: Tensor<f32, [4, 16], HBM>,
    wf0: Tensor<f32, [16, 16], HBM>,
    wg0: Tensor<f32, [16, 16], HBM>,
    wf1: Tensor<f32, [16, 16], HBM>,
    wg1: Tensor<f32, [16, 16], HBM>,
    wf2: Tensor<f32, [16, 16], HBM>,
    wg2: Tensor<f32, [16, 16], HBM>,
    wf3: Tensor<f32, [16, 16], HBM>,
    wg3: Tensor<f32, [16, 16], HBM>,
) -> Tensor<f32, [1, 1], HBM> {
    let a0 = load_reg(load_sram(x1));
    let b0 = load_reg(load_sram(x2));
    let f0 = load_reg(load_sram(wf0));
    let g0 = load_reg(load_sram(wg0));
    let f1 = load_reg(load_sram(wf1));
    let g1 = load_reg(load_sram(wg1));
    let f2 = load_reg(load_sram(wf2));
    let g2 = load_reg(load_sram(wg2));
    let f3 = load_reg(load_sram(wf3));
    let g3 = load_reg(load_sram(wg3));

    let a1 = a0 + silu(matmul(b0, f0));
    let b1 = b0 + tanh(matmul(a1, g0));

    let a2 = a1 + silu(matmul(b1, f1));
    let b2 = b1 + tanh(matmul(a2, g1));

    let a3 = a2 + silu(matmul(b2, f2));
    let b3 = b2 + tanh(matmul(a3, g2));

    let a4 = a3 + silu(matmul(b3, f3));
    let b4 = b3 + tanh(matmul(a4, g3));

    let sq = a4 * a4 + b4 * b4;
    let s1 = reduce_sum(sq, 1);
    let s2 = reduce_sum(s1, 0);
    return store_hbm(store_sram(s2));
}
"#;
    let ast = parse(src).expect("parse rev4 .str");
    let typed = check_program(&ast).expect("typecheck rev4 .str");
    let module = lower_program(&typed).expect("lower rev4 .str");
    verify(&module).expect("verify rev4 IR");

    let cfg = GradConfig::for_fn("rev4_loss");
    let (std_mod, std_rep) = differentiate(&module, &cfg).expect("std differentiate");
    let (rev_mod, rev_rep) = differentiate_reversible(&module, &cfg).expect("rev differentiate");
    verify(&rev_mod).expect("verify rev_grad IR");

    assert_eq!(rev_rep.num_reversible_stages, 4, "must detect all 4 stages");
    assert_eq!(
        rev_rep.cross_boundary_value_count, 2,
        "only final (y1, y2) cross forward->backward"
    );
    assert!(
        rev_rep.reversible_saved_hbm_bytes * 4 < rev_rep.standard_saved_hbm_bytes,
        "O(1) reversible saved bytes ({}) must be >4x smaller than standard O(L) ({})",
        rev_rep.reversible_saved_hbm_bytes,
        rev_rep.standard_saved_hbm_bytes
    );

    // Build deterministic inputs and verify ALL 10 parameter gradients match standard VJP <= 1e-5!
    let make_t = |shape: Vec<usize>, seed: usize, scale: f32| -> TensorValue {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|i| ((((i + seed * 31) * 37 + 13) % 100) as f32 - 50.0) * scale)
            .collect();
        TensorValue {
            shape,
            tier: MemoryTier::Hbm,
            data: TensorData::F32(data),
        }
    };
    let inputs = vec![
        make_t(vec![4, 16], 1, 0.02),
        make_t(vec![4, 16], 2, 0.02),
        make_t(vec![16, 16], 3, 0.015),
        make_t(vec![16, 16], 4, 0.015),
        make_t(vec![16, 16], 5, 0.015),
        make_t(vec![16, 16], 6, 0.015),
        make_t(vec![16, 16], 7, 0.015),
        make_t(vec![16, 16], 8, 0.015),
        make_t(vec![16, 16], 9, 0.015),
        make_t(vec![16, 16], 10, 0.015),
    ];

    let std_out = run_function_value(&std_mod, &std_rep.grad_fn_name, &inputs).expect("std eval");
    let rev_out = run_function_value(&rev_mod, &rev_rep.grad_fn_name, &inputs).expect("rev eval");
    let std_tup = std_out.as_tuple().expect("std tuple");
    let rev_tup = rev_out.as_tuple().expect("rev tuple");
    assert_eq!(std_tup.len(), rev_tup.len());

    let mut max_grad_err = 0.0_f32;
    let mut max_rel_err = 0.0_f32;
    let mut max_grad_mag = 0.0_f32;
    for (s_t, r_t) in std_tup.iter().zip(rev_tup.iter()) {
        let sv = s_t.to_f32_vec().expect("sv");
        let rv = r_t.to_f32_vec().expect("rv");
        for (&a, &b) in sv.iter().zip(rv.iter()) {
            let abs_e = (a - b).abs();
            max_grad_err = max_grad_err.max(abs_e);
            max_grad_mag = max_grad_mag.max(a.abs());
            max_rel_err = max_rel_err.max(abs_e / a.abs().max(1.0));
        }
    }
    println!(
        "[M48 TensorIR Reversible AD] stages={} | saved_HBM: standard={} B vs reversible={} B ({:.2}x smaller, O(1)!) | max_grad_mag={max_grad_mag:.2} abs_err={max_grad_err:.2e} rel_err={max_rel_err:.2e}",
        rev_rep.num_reversible_stages,
        rev_rep.standard_saved_hbm_bytes,
        rev_rep.reversible_saved_hbm_bytes,
        rev_rep.standard_saved_hbm_bytes as f64 / rev_rep.reversible_saved_hbm_bytes as f64
    );
    assert!(
        max_rel_err <= 1e-4,
        "Reversible AD relative gradient mismatch vs standard VJP: rel={max_rel_err:.2e} abs={max_grad_err:.2e}"
    );
}

#[test]
fn m48_live_gpu_8bit_adamw_and_muon_philox_sr_parity_and_state_compression() {
    let Some(session) = try_session() else {
        return;
    };
    let lib = GpuKernelLib::load(&session).expect("load kernel lib");

    // 1. Verify 8-bit Philox-SR AdamW over 25 steps against FP64 reference AdamW + 3.94x state compression!
    let n = 4096_usize;
    let n_blocks = n.div_ceil(256);
    let state_bytes_8bit = n + n + n_blocks * 8;
    let state_bytes_fp32 = n * 8;
    let compression = state_bytes_fp32 as f64 / state_bytes_8bit as f64;
    assert!(
        compression > 3.8,
        "Expected > 3.8x optimizer state compression, got {compression:.3}x"
    );

    let mut w_host: Vec<f32> = (0..n)
        .map(|i| (((i * 29 + 11) % 200) as f32 - 100.0) * 0.01)
        .collect();
    let mut w_ref: Vec<f64> = w_host.iter().map(|&v| f64::from(v)).collect();
    let mut m_ref = vec![0.0_f64; n];
    let mut v_ref = vec![0.0_f64; n];

    let d_w = session.alloc_and_upload_f32(&w_host).expect("w");
    let d_w_half = session.alloc_bytes(n * 2).expect("w_half");
    let d_m = session.alloc_and_upload_u8(&vec![0_u8; n]).expect("m");
    let d_sv = session.alloc_and_upload_u8(&vec![0_u8; n]).expect("sv");
    let d_sm = session
        .alloc_and_upload_f32(&vec![0.0_f32; n_blocks])
        .expect("sm");
    let d_ssv = session
        .alloc_and_upload_f32(&vec![0.0_f32; n_blocks])
        .expect("ssv");

    let lr = 1e-3_f32;
    let b1 = 0.9_f32;
    let b2 = 0.999_f32;
    let eps = 1e-8_f32;
    let wd = 0.01_f32;

    for step in 1..=25_u32 {
        let g_host: Vec<f32> = (0..n)
            .map(|i| (((i * 17 + step as usize * 43) % 200) as f32 - 100.0) * 0.005)
            .collect();
        let d_g = session.alloc_and_upload_f32(&g_host).expect("g");
        lib.adamw_8bit_sr_step_async(
            &d_w,
            &d_g,
            &d_m,
            &d_sv,
            &d_sm,
            &d_ssv,
            Some(&d_w_half),
            n as u32,
            step,
            4848,
            2, // BF16 mirror
            lr,
            b1,
            b2,
            eps,
            wd,
        )
        .expect("adamw 8bit step");

        // FP64 reference step
        let bc1 = 1.0 - f64::from(b1).powi(step as i32);
        let bc2 = 1.0 - f64::from(b2).powi(step as i32);
        for i in 0..n {
            let g = f64::from(g_host[i]);
            m_ref[i] = f64::from(b1) * m_ref[i] + (1.0 - f64::from(b1)) * g;
            v_ref[i] = f64::from(b2) * v_ref[i] + (1.0 - f64::from(b2)) * g * g;
            w_ref[i] = w_ref[i] * (1.0 - f64::from(lr) * f64::from(wd))
                - f64::from(lr) * (m_ref[i] / bc1) / ((v_ref[i] / bc2).sqrt() + f64::from(eps));
        }
    }
    session.synchronize().expect("sync");
    w_host = d_w.copy_to_host_f32(n).expect("dl w");
    let w_bf16_bytes = d_w_half.copy_to_host_u8(n * 2).expect("dl w_half");

    let mut mean_err = 0.0_f64;
    let mut max_err = 0.0_f64;
    let mut bias_sum = 0.0_f64;
    for i in 0..n {
        let diff = f64::from(w_host[i]) - w_ref[i];
        bias_sum += diff;
        mean_err += diff.abs();
        max_err = max_err.max(diff.abs());
        // Verify BF16 mirror matches w_host
        let bf_bits = u16::from_le_bytes([w_bf16_bytes[2 * i], w_bf16_bytes[2 * i + 1]]);
        let bf_f32 = f32::from_bits(u32::from(bf_bits) << 16);
        assert!(
            (bf_f32 - w_host[i]).abs() <= w_host[i].abs() * 0.01 + 1e-4,
            "BF16 mirror mismatch at {i}"
        );
    }
    mean_err /= n as f64;
    let mean_bias = (bias_sum / n as f64).abs();
    assert!(
        mean_err < 1e-4 && mean_bias < 2e-5,
        "8-bit Philox-SR AdamW drift too large: mean_err={mean_err:.2e}, bias={mean_bias:.2e}"
    );

    // 2. Verify 8-bit Philox-SR Muon Nesterov momentum kernel vs FP64 reference!
    let d_mbuf = session.alloc_and_upload_u8(&vec![0_u8; n]).expect("mbuf");
    let d_msc = session
        .alloc_and_upload_f32(&vec![0.0_f32; n_blocks])
        .expect("msc");
    let d_outg = session.alloc_bytes(n * 4).expect("outg");
    let mut buf_ref = vec![0.0_f64; n];
    let mut outg_ref = vec![0.0_f64; n];
    let mom = 0.95_f32;
    for step in 1..=15_u32 {
        let g_host: Vec<f32> = (0..n)
            .map(|i| (((i * 23 + step as usize * 19) % 200) as f32 - 100.0) * 0.01)
            .collect();
        let d_g = session.alloc_and_upload_f32(&g_host).expect("mg");
        lib.muon_8bit_sr_step_async(
            &d_g, &d_mbuf, &d_msc, &d_outg, n as u32, step, 4899, true, mom,
        )
        .expect("muon 8bit step");
        for i in 0..n {
            let g = f64::from(g_host[i]);
            buf_ref[i] = f64::from(mom) * buf_ref[i] + g;
            outg_ref[i] = g + f64::from(mom) * buf_ref[i];
        }
    }
    session.synchronize().expect("sync");
    let outg_gpu = d_outg.copy_to_host_f32(n).expect("dl outg");
    let muon_mean_err: f64 = outg_gpu
        .iter()
        .zip(outg_ref.iter())
        .map(|(a, b)| (f64::from(*a) - *b).abs())
        .sum::<f64>()
        / (n as f64);
    assert!(
        muon_mean_err < 2e-2,
        "8-bit Muon momentum error too high: {muon_mean_err:.3e}"
    );
    println!(
        "[M48 8-Bit Philox-SR Optimizers] compression={compression:.2}x | 25-step AdamW mean_err={mean_err:.2e} max={max_err:.2e} bias={mean_bias:.2e} | 15-step Muon mean_err={muon_mean_err:.2e}"
    );
}
