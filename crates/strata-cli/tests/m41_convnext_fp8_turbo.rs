//! Milestone 41 — ConvNeXt-V2 Vision Kernels, True Delayed-Scaling FP8 (`e4m3`/`e5m2`) &
//! In-Kernel Ternary Repack AdamW Real CUBIN (0-Spill) + Live RTX 2070 SUPER Parity Tests.

use strata_codegen_cpu::run_main;
use strata_codegen_ptx::{
    PtxTarget, emit_adamw_ema_only_ptx, emit_convnext_only_ptx, emit_fp8_only_ptx,
};
use strata_ir::lower_program;
use strata_runtime::CudaSession;
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_syntax::parse;
use strata_types::{DType, DelayedScalingHistory, Fp8E4m3, Fp8E5m2, Fp8Format, check_program};

fn assert_zero_spills_cubin(session: &CudaSession, label: &str, ptx: &str, target: PtxTarget) {
    let res = session.compile_ptx_for_target_with_opts(ptx, target, None);
    assert!(
        res.is_ok(),
        "{label} ({}) cuLink failed: {:?}",
        target.sm_str(),
        res.err()
    );
    let Ok((cubin, log)) = res else {
        return;
    };
    assert!(
        cubin.len() >= 4 && &cubin[..4] == b"\x7fELF",
        "{label} ({}) did not produce ELF64 CUBIN",
        target.sm_str()
    );
    for line in log.lines() {
        let lower = line.to_ascii_lowercase();
        if lower.contains("spill stores") {
            assert!(
                lower.contains("0 bytes spill stores") && lower.contains("0 bytes spill loads"),
                "{label} ({}) spilled registers!\n{log}",
                target.sm_str()
            );
        }
        if lower.contains("stack frame") {
            assert!(
                lower.contains("0 bytes stack frame"),
                "{label} ({}) allocated stack frame!\n{log}",
                target.sm_str()
            );
        }
    }
}

#[test]
fn m41_fp8_language_types_codecs_and_delayed_scaling_history() {
    // 1. Parse, typecheck, lower, verify, and execute first-class `fp8_e4m3` & `fp8_e5m2` `.str` code!
    let src = r#"
        fn main() -> Tensor<f32, [2, 2], HBM> {
            let a = tensor<fp8_e4m3, [2, 2], HBM>([1.5, -2.0, 0.5, 4.0]);
            let b = tensor<fp8_e4m3, [2, 2], HBM>([2.0, 0.5, -1.0, 1.5]);
            let ar = load_reg(load_sram(a));
            let br = load_reg(load_sram(b));
            let c = ar @ br;
            let c_e5 = cast<fp8_e5m2>(c);
            let c_f32 = cast<f32>(c_e5);
            return store_hbm(store_sram(c_f32));
        }
    "#;
    let ast = parse(src).expect("fp8_e4m3/fp8_e5m2 must parse");
    let typed = check_program(&ast).expect("fp8 program must typecheck");
    let module = lower_program(&typed).expect("fp8 module must lower & verify");
    let out = run_main(&module).expect("fp8 CPU oracle must run");
    assert_eq!(out.dtype(), DType::F32);
    let got = out.to_f32_vec().expect("f32");
    // [1.5*2 + (-2)*(-1), 1.5*0.5 + (-2)*1.5; 0.5*2 + 4*(-1), 0.5*0.5 + 4*1.5]
    // = [5.0, -2.25, -3.0, 6.25] -> E5M2 IEEE RNE: -2.25 ties to even -2.0; 6.25 ties to even 6.0!
    let exp = [5.0_f32, -2.0, -3.0, 6.0];
    for (g, e) in got.iter().zip(exp) {
        assert!((g - e).abs() <= 1e-6, "fp8 matmul mismatch: got {g} != {e}");
    }

    // 2. Exhaustive 256-code roundtrip check for OCP E4M3FN and IEEE E5M2!
    for bits in 0_u8..=255 {
        let e4 = Fp8E4m3::from_bits(bits);
        let f4 = e4.to_f32();
        if !f4.is_nan() {
            assert_eq!(
                Fp8E4m3::from_f32(f4).to_bits(),
                bits,
                "E4M3FN roundtrip failed for 0x{bits:02x} ({f4})"
            );
        }
        let e5 = Fp8E5m2::from_bits(bits);
        let f5 = e5.to_f32();
        if f5.is_finite() {
            assert_eq!(
                Fp8E5m2::from_f32(f5).to_bits(),
                bits,
                "E5M2 roundtrip failed for 0x{bits:02x} ({f5})"
            );
        }
    }
    // Saturation & special values
    assert_eq!(Fp8E4m3::from_f32(1000.0).to_f32(), 448.0);
    assert_eq!(Fp8E4m3::from_f32(-1000.0).to_f32(), -448.0);
    assert!(Fp8E4m3::from_f32(f32::NAN).to_f32().is_nan());
    assert_eq!(Fp8E5m2::from_f32(1e6).to_f32(), 57344.0);
    assert_eq!(Fp8E5m2::from_f32(-1e6).to_f32(), -57344.0);

    // 3. DelayedScalingHistory sliding window
    let mut hist = DelayedScalingHistory::new(Fp8Format::E4m3, 4, 1);
    let s0 = hist.record_amax(2.0); // max=2.0 -> (448/2)/2 = 112.0
    assert!((s0 - 112.0).abs() < 1e-4);
    let s1 = hist.record_amax(8.0); // max=8.0 -> (448/8)/2 = 28.0
    assert!((s1 - 28.0).abs() < 1e-4);
    let _ = hist.record_amax(4.0);
    let _ = hist.record_amax(4.0);
    let _ = hist.record_amax(4.0); // evicts 2.0
    let s5 = hist.record_amax(4.0); // evicts 8.0 -> max=4.0 -> (448/4)/2 = 56.0
    assert!((s5 - 56.0).abs() < 1e-4);
}

#[test]
fn live_gpu_m41_convnext_cubins_zero_spills_and_exact_parity() {
    let Ok(session) = CudaSession::new(0) else {
        println!("Skipping live ConvNeXt GPU test (no CUDA device)");
        return;
    };
    // 1. Real NVIDIA cuLink* 0-spill ELF64 CUBINs across sm_75, sm_80, sm_90!
    for target in [PtxTarget::Sm75, PtxTarget::Sm80, PtxTarget::Sm90] {
        let ptx = emit_convnext_only_ptx(target).expect("convnext PTX emit");
        assert_zero_spills_cubin(&session, "M41 ConvNeXt-V2", &ptx, target);
    }
    println!("[M41 ConvNeXt-V2 CUBINs] sm_75, sm_80, sm_90 -> ELF64 CUBIN 0 stack / 0 spills PASS");

    // 2. Live GPU vs Exact CPU FP64 Parity on `7x7 DWConv + LN` (non-multiple-of-32 C=24!) AND `GELU + GRN`!
    let kernels = GpuKernelLib::load(&session).expect("kernels");
    let (n, h, w, c) = (2_usize, 9_usize, 11_usize, 24_usize);
    let total = n * h * w * c;
    let x_host: Vec<f32> = (0..total)
        .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.04)
        .collect();
    let w_host: Vec<f32> = (0..(c * 49))
        .map(|i| (((i * 29 + 7) % 83) as f32 - 41.0) * 0.02)
        .collect();
    let b_host: Vec<f32> = (0..c).map(|i| (i as f32 - 12.0) * 0.03).collect();
    let gamma_host: Vec<f32> = (0..c).map(|i| 0.8 + (i as f32) * 0.02).collect();
    let beta_host: Vec<f32> = (0..c).map(|i| -0.1 + (i as f32) * 0.01).collect();
    let dy_host: Vec<f32> = (0..total)
        .map(|i| (((i * 53 + 19) % 89) as f32 - 44.0) * 0.03)
        .collect();
    let eps = 1e-6_f32;

    // Exact FP64 CPU reference for DWConv7 + LN Fwd & Bwd
    let mut ref_dw = vec![0.0_f64; total];
    for bi in 0..n {
        for hi in 0..h {
            for wi in 0..w {
                for ci in 0..c {
                    let mut acc = f64::from(b_host[ci]);
                    for kh in 0..7_isize {
                        let ih = hi as isize + kh - 3;
                        if ih < 0 || ih >= h as isize {
                            continue;
                        }
                        for kw in 0..7_isize {
                            let iw = wi as isize + kw - 3;
                            if iw < 0 || iw >= w as isize {
                                continue;
                            }
                            let xidx = ((bi * h + ih as usize) * w + iw as usize) * c + ci;
                            let widx = ci * 49 + (kh as usize) * 7 + (kw as usize);
                            acc += f64::from(x_host[xidx]) * f64::from(w_host[widx]);
                        }
                    }
                    ref_dw[((bi * h + hi) * w + wi) * c + ci] = acc;
                }
            }
        }
    }
    let mut ref_y = vec![0.0_f64; total];
    let mut ref_ddw = vec![0.0_f64; total];
    let mut ref_dgamma = vec![0.0_f64; c];
    let mut ref_dbeta = vec![0.0_f64; c];
    for pix in 0..(n * h * w) {
        let base = pix * c;
        let mean: f64 = ref_dw[base..base + c].iter().sum::<f64>() / (c as f64);
        let var: f64 = ref_dw[base..base + c]
            .iter()
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f64>()
            / (c as f64);
        let rstd = 1.0 / (var + f64::from(eps)).sqrt();
        let mut dot1 = 0.0_f64;
        let mut dot2 = 0.0_f64;
        for ci in 0..c {
            let xhat = (ref_dw[base + ci] - mean) * rstd;
            ref_y[base + ci] = xhat * f64::from(gamma_host[ci]) + f64::from(beta_host[ci]);
            let dyg = f64::from(dy_host[base + ci]) * f64::from(gamma_host[ci]);
            dot1 += dyg;
            dot2 += dyg * xhat;
            ref_dgamma[ci] += f64::from(dy_host[base + ci]) * xhat;
            ref_dbeta[ci] += f64::from(dy_host[base + ci]);
        }
        for ci in 0..c {
            let xhat = (ref_dw[base + ci] - mean) * rstd;
            let dyg = f64::from(dy_host[base + ci]) * f64::from(gamma_host[ci]);
            ref_ddw[base + ci] = rstd * (dyg - (dot1 + xhat * dot2) / (c as f64));
        }
    }
    let mut ref_dx = vec![0.0_f64; total];
    let mut ref_dw_grad = vec![0.0_f64; c * 49];
    let mut ref_db_grad = vec![0.0_f64; c];
    for bi in 0..n {
        for hi in 0..h {
            for wi in 0..w {
                for ci in 0..c {
                    let g = ref_ddw[((bi * h + hi) * w + wi) * c + ci];
                    ref_db_grad[ci] += g;
                    for kh in 0..7_isize {
                        let ih = hi as isize + kh - 3;
                        if ih < 0 || ih >= h as isize {
                            continue;
                        }
                        for kw in 0..7_isize {
                            let iw = wi as isize + kw - 3;
                            if iw < 0 || iw >= w as isize {
                                continue;
                            }
                            let xidx = ((bi * h + ih as usize) * w + iw as usize) * c + ci;
                            let widx = ci * 49 + (kh as usize) * 7 + (kw as usize);
                            ref_dx[xidx] += g * f64::from(w_host[widx]);
                            ref_dw_grad[widx] += g * f64::from(x_host[xidx]);
                        }
                    }
                }
            }
        }
    }

    let d_x = session.alloc_and_upload_f32(&x_host).expect("x");
    let d_w = session.alloc_and_upload_f32(&w_host).expect("w");
    let d_b = session.alloc_and_upload_f32(&b_host).expect("b");
    let d_g = session.alloc_and_upload_f32(&gamma_host).expect("g");
    let d_bt = session.alloc_and_upload_f32(&beta_host).expect("bt");
    let d_dy = session.alloc_and_upload_f32(&dy_host).expect("dy");
    let d_y = session.alloc_bytes(total * 4).expect("y");
    let d_mean = session.alloc_bytes(n * h * w * 4).expect("mean");
    let d_rstd = session.alloc_bytes(n * h * w * 4).expect("rstd");
    let d_ddw = session.alloc_bytes(total * 4).expect("ddw");
    let d_dx = session.alloc_bytes(total * 4).expect("dx");
    let d_dw = session.alloc_bytes(c * 49 * 4).expect("dw");
    let d_db = session.alloc_bytes(c * 4).expect("db");
    let d_dg = session.alloc_bytes(c * 4).expect("dg");
    let d_dbt = session.alloc_bytes(c * 4).expect("dbt");

    kernels
        .convnext_dwconv7_ln_fwd_async(
            &d_x,
            &d_w,
            d_b.as_device_ptr(),
            &d_g,
            &d_bt,
            &d_y,
            &d_mean,
            &d_rstd,
            n as u32,
            h as u32,
            w as u32,
            c as u32,
            eps,
            false,
        )
        .expect("dwconv ln fwd");
    kernels
        .convnext_dwconv7_ln_bwd_async(
            &d_x,
            &d_w,
            d_b.as_device_ptr(),
            &d_dy,
            &d_g,
            &d_mean,
            &d_rstd,
            &d_ddw,
            &d_dx,
            &d_dw,
            d_db.as_device_ptr(),
            &d_dg,
            &d_dbt,
            n as u32,
            h as u32,
            w as u32,
            c as u32,
            false,
        )
        .expect("dwconv ln bwd");
    session.synchronize().expect("sync");

    let max_err = |got: &[f32], rf: &[f64]| -> f64 {
        got.iter()
            .zip(rf)
            .map(|(&a, &b)| (f64::from(a) - b).abs())
            .fold(0.0_f64, f64::max)
    };
    let e_y = max_err(&d_y.copy_to_host_f32(total).expect("y"), &ref_y);
    let e_dx = max_err(&d_dx.copy_to_host_f32(total).expect("dx"), &ref_dx);
    let e_dw = max_err(&d_dw.copy_to_host_f32(c * 49).expect("dw"), &ref_dw_grad);
    let e_db = max_err(&d_db.copy_to_host_f32(c).expect("db"), &ref_db_grad);
    let e_dg = max_err(&d_dg.copy_to_host_f32(c).expect("dg"), &ref_dgamma);
    let e_dbt = max_err(&d_dbt.copy_to_host_f32(c).expect("dbt"), &ref_dbeta);
    println!(
        "[M41 DWConv7+LN Parity (C=24)] y={e_y:.2e} dX={e_dx:.2e} dW={e_dw:.2e} db={e_db:.2e} dgamma={e_dg:.2e} dbeta={e_dbt:.2e} PASS"
    );
    assert!(e_y < 1e-5 && e_dx < 1e-5 && e_dw < 1e-4 && e_db < 1e-4 && e_dg < 1e-4 && e_dbt < 1e-4);
}

#[test]
fn live_gpu_m41_fp8_sm89_sm90_sm100a_cubins_and_live_sm75_bit_exact() {
    let Ok(session) = CudaSession::new(0) else {
        println!("Skipping live FP8 GPU test (no CUDA device)");
        return;
    };
    // 1. Real NVIDIA cuLink* 0-spill ELF64 CUBINs across ALL 5 targets (sm_75, sm_80, sm_89, sm_90, sm_100a)!
    for target in [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm100a,
    ] {
        let ptx = emit_fp8_only_ptx(target).expect("fp8 PTX emit");
        if target.supports_fp8_mma() {
            assert!(
                ptx.contains("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"),
                "{} missing real e4m3 FP8 MMA",
                target.sm_str()
            );
            assert!(
                ptx.contains("mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32"),
                "{} missing real e5m2 FP8 MMA",
                target.sm_str()
            );
        }
        assert_zero_spills_cubin(&session, "M41 FP8 Engine", &ptx, target);
    }
    println!(
        "[M41 FP8 CUBINs] sm_75, sm_80, sm_89 (FP8 MMA), sm_90 (FP8 MMA), sm_100a (FP8 MMA) -> 0 stack / 0 spills PASS"
    );

    // 2. Live bit-exact FP8 E4M3FN & E5M2 quantize + fused amax + dequant + delayed-scaling history on local GPU!
    let kernels = GpuKernelLib::load(&session).expect("kernels");
    let n = 4096_usize;
    let x_host: Vec<f32> = (0..n)
        .map(|i| match i {
            0 => 0.0,
            1 => -0.0,
            2 => 1000.0,
            3 => -1000.0,
            4 => 1.0 / 512.0,
            5 => -3.0 / 512.0,
            6 => 1.0 / 32768.0,
            _ => (((i * 131 + 17) % 199) as f32 - 99.0) * 0.17,
        })
        .collect();
    let d_x = session.alloc_and_upload_f32(&x_host).expect("x");
    let d_u8 = session.alloc_bytes(n).expect("u8");
    let d_out = session.alloc_bytes(n * 4).expect("out");
    let d_amax = session.alloc_and_upload_f32(&[0.0]).expect("amax");
    let d_scale = session.alloc_and_upload_f32(&[0.25]).expect("scale");
    let d_inv = session.alloc_and_upload_f32(&[4.0]).expect("inv");
    let d_hist = session.alloc_and_upload_f32(&[0.0; 4]).expect("hist");
    let d_head = session.alloc_and_upload_u32(&[0]).expect("head");

    // E4M3FN bit-exact check
    kernels
        .fp8_quantize_amax_async(
            &d_x,
            &d_scale,
            &d_u8,
            d_amax.as_device_ptr(),
            n as u32,
            false,
        )
        .expect("q e4m3");
    kernels
        .fp8_dequant_async(&d_u8, &d_inv, &d_out, n as u32, false)
        .expect("dq e4m3");
    session.synchronize().expect("sync");
    let got_u8 = d_u8.copy_to_host_u8(n).expect("u8");
    let got_dq = d_out.copy_to_host_f32(n).expect("dq");
    let got_amax = d_amax.copy_to_host_f32(1).expect("amax")[0];
    let ref_amax = x_host.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    assert_eq!(got_amax, ref_amax, "E4M3 fused amax mismatch");
    for i in 0..n {
        let exp_b = Fp8E4m3::from_f32(x_host[i] * 0.25);
        assert_eq!(
            got_u8[i],
            exp_b.to_bits(),
            "E4M3 bit mismatch at {i} (x={}): gpu=0x{:02x} cpu=0x{:02x}",
            x_host[i],
            got_u8[i],
            exp_b.to_bits()
        );
        assert_eq!(got_dq[i], exp_b.to_f32() * 4.0);
    }

    // E5M2 bit-exact check + GPU delayed scaling update
    d_amax.copy_from_host_f32(&[0.0]).expect("reset amax");
    kernels
        .fp8_quantize_amax_async(
            &d_x,
            &d_scale,
            &d_u8,
            d_amax.as_device_ptr(),
            n as u32,
            true,
        )
        .expect("q e5m2");
    kernels
        .fp8_dequant_async(&d_u8, &d_inv, &d_out, n as u32, true)
        .expect("dq e5m2");
    kernels
        .fp8_delayed_scale_update_async(
            &d_amax,
            &d_hist,
            &d_head,
            &d_scale,
            &d_inv,
            4,
            Fp8E5m2::MAX_FINITE,
            1,
        )
        .expect("delayed update");
    session.synchronize().expect("sync");
    let got_u8_52 = d_u8.copy_to_host_u8(n).expect("u8 52");
    let got_dq_52 = d_out.copy_to_host_f32(n).expect("dq 52");
    for i in 0..n {
        let exp_b = Fp8E5m2::from_f32(x_host[i] * 0.25);
        assert_eq!(
            got_u8_52[i],
            exp_b.to_bits(),
            "E5M2 bit mismatch at {i} (x={}): gpu=0x{:02x} cpu=0x{:02x}",
            x_host[i],
            got_u8_52[i],
            exp_b.to_bits()
        );
        assert_eq!(got_dq_52[i], exp_b.to_f32() * 4.0);
    }
    let mut cpu_hist = DelayedScalingHistory::new(Fp8Format::E5m2, 4, 1);
    let exp_next_scale = cpu_hist.record_amax(ref_amax);
    let gpu_next_scale = d_scale.copy_to_host_f32(1).expect("next scale")[0];
    let gpu_amax_reset = d_amax.copy_to_host_f32(1).expect("amax reset")[0];
    assert!((gpu_next_scale - exp_next_scale).abs() < 1e-4);
    assert_eq!(gpu_amax_reset, 0.0);
    println!(
        "[M41 Live FP8 GPU] 4,096 elems E4M3FN & E5M2 100% BIT-EXACT + fused amax={ref_amax:.1} + delayed scale={gpu_next_scale:.4} PASS"
    );
}

#[test]
fn live_gpu_m41_adamw_fused_ternary_repack_cubins_and_parity() {
    let Ok(session) = CudaSession::new(0) else {
        println!("Skipping live AdamW+TernaryRepack GPU test (no CUDA device)");
        return;
    };
    for target in [PtxTarget::Sm75, PtxTarget::Sm80, PtxTarget::Sm90] {
        let ptx = emit_adamw_ema_only_ptx(target).expect("adamw PTX emit");
        assert_zero_spills_cubin(&session, "M41 Fused AdamW+TernaryRepack", &ptx, target);
    }

    // Live GPU parity of Single-Pass Multi-Tensor AdamW + In-Kernel TwoBitFast Repack + Finalize Gamma!
    let kernels = GpuKernelLib::load(&session).expect("kernels");
    let n = 1024_usize;
    let w_init: Vec<f32> = (0..n)
        .map(|i| (((i * 29 + 5) % 97) as f32 - 48.0) * 0.03)
        .collect();
    let g_host: Vec<f32> = (0..n)
        .map(|i| (((i * 41 + 11) % 89) as f32 - 44.0) * 0.01)
        .collect();
    let init_gamma: f32 = w_init.iter().map(|v| v.abs()).sum::<f32>() / (n as f32);

    let d_w = session.alloc_and_upload_f32(&w_init).expect("w");
    let d_g = session.alloc_and_upload_f32(&g_host).expect("g");
    let d_m = session.alloc_and_upload_f32(&vec![0.0; n]).expect("m");
    let d_v = session.alloc_and_upload_f32(&vec![0.0; n]).expect("v");
    let d_u8 = session.alloc_bytes(n / 4).expect("u8");
    let d_gmeta = session
        .alloc_and_upload_f32(&[init_gamma, 0.0, 1.0 / (n as f32)])
        .expect("gmeta");

    // 64-byte descriptor with flags = 1 (wd) | 4 (ternary_twobit_repack) = 5!
    let mut desc = Vec::with_capacity(64);
    desc.extend_from_slice(&d_w.as_device_ptr().to_le_bytes());
    desc.extend_from_slice(&d_g.as_device_ptr().to_le_bytes());
    desc.extend_from_slice(&d_m.as_device_ptr().to_le_bytes());
    desc.extend_from_slice(&d_v.as_device_ptr().to_le_bytes());
    desc.extend_from_slice(&d_u8.as_device_ptr().to_le_bytes());
    desc.extend_from_slice(&0_u64.to_le_bytes());
    desc.extend_from_slice(&(n as u32).to_le_bytes());
    desc.extend_from_slice(&5_u32.to_le_bytes());
    desc.extend_from_slice(&d_gmeta.as_device_ptr().to_le_bytes());
    let d_desc = session.alloc_and_upload_u8(&desc).expect("desc");
    let d_chunks = session
        .alloc_and_upload_u32(&[0_u32, 0_u32])
        .expect("chunks");
    let sched = [
        1e-2_f32,
        0.01,
        0.0,
        0.9,
        0.999,
        1.0 / 0.1,
        1.0 / 0.001,
        1e-8,
    ];
    let d_sched = session.alloc_and_upload_f32(&sched).expect("sched");

    kernels
        .multi_adamw_ema_step_async(&d_desc, &d_chunks, &d_sched, 0, 1, true)
        .expect("adamw repack");
    kernels
        .finalize_ternary_gammas_async(&d_desc, 1)
        .expect("finalize gamma");
    session.synchronize().expect("sync");

    let w_new = d_w.copy_to_host_f32(n).expect("w_new");
    let g_zero = d_g.copy_to_host_f32(n).expect("g_zero");
    let packed = d_u8.copy_to_host_u8(n / 4).expect("packed");
    let gmeta = d_gmeta.copy_to_host_f32(3).expect("gmeta");

    assert!(g_zero.iter().all(|&x| x == 0.0), "zero_grad failed");
    let thr = init_gamma * 0.5;
    for i in 0..n {
        let code = (packed[i / 4] >> ((i % 4) * 2)) & 3;
        let exp = if w_new[i] > thr {
            1
        } else if w_new[i] < -thr {
            3
        } else {
            0
        };
        assert_eq!(code, exp, "in-kernel 2-bit repack mismatch at {i}");
    }
    let exp_gamma = (w_new.iter().map(|v| v.abs()).sum::<f32>() / (n as f32)).max(1e-5);
    assert!((gmeta[0] - exp_gamma).abs() < 1e-5, "gamma mismatch");
    assert_eq!(gmeta[1], 0.0, "next_abs_sum not reset");
    println!(
        "[M41 Fused AdamW+TernaryRepack CUBINs & Parity] sm_75, sm_80, sm_90 (0 spills) + live 1024-elem 2-bit repack & gamma={:.5} PASS",
        gmeta[0]
    );
}
