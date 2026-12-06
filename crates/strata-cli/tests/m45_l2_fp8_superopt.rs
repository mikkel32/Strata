#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 45 Integration Tests — Cross-Arch L2 Persistence, Fine-Grained Block-Scaled FP8
//! (`1x128` / `128x128`) 0-Spill CUBIN Verification Across `sm_75..sm_100a`, Live GPU Parity,
//! Outlier-Resilience Proof, and Superopt v2 Multi-Arch Scheduling.

use std::path::PathBuf;

use strata_codegen_ptx::{PtxTarget, emit_fp8_blockscaled_only_ptx};
use strata_opt::{SiliconSpec, recommend_arch_strategy};
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::hw_probe::probe_live_hardware;
use strata_runtime::l2_persist::{
    L2PersistCaps, L2PinPlan, L2PinRegion, clear_l2_window_default_stream,
    pin_l2_window_default_stream, query_l2_persist_caps, reset_persisting_l2_cache,
    set_persisting_l2_limit,
};
use strata_runtime::{CudaSession, RuntimeError};
use strata_types::{Fp8E4m3, Fp8E5m2};

fn try_session() -> Option<CudaSession> {
    match CudaSession::new(0) {
        Ok(s) => Some(s),
        Err(RuntimeError::DriverNotAvailable(_) | RuntimeError::NoCudaDevice) => None,
        Err(e) => panic!("unexpected CUDA error: {e}"),
    }
}

fn assert_zero_spills(log: &str, label: &str) {
    assert!(
        !log.contains("spill stores")
            || (log.contains("0 bytes spill stores") && log.contains("0 bytes spill loads")),
        "{label} had register spills in ptxas log:\n{log}"
    );
    assert!(
        !log.contains("stack frame") || log.contains("0 bytes stack frame"),
        "{label} had non-zero stack frame in ptxas log:\n{log}"
    );
}

fn cpu_quant_1x128(data: &[f32], m: usize, k: usize, is_e5m2: bool) -> (Vec<u8>, Vec<f32>) {
    let kb_cnt = k.div_ceil(128);
    let fp8_max = if is_e5m2 { 57344.0_f32 } else { 448.0_f32 };
    let mut out_u8 = vec![0_u8; m * k];
    let mut inv_scales = vec![0_f32; m * kb_cnt];
    for r in 0..m {
        for kb in 0..kb_cnt {
            let c0 = kb * 128;
            let c1 = (c0 + 128).min(k);
            let mut amax = 0_f32;
            for c in c0..c1 {
                amax = amax.max(data[r * k + c].abs());
            }
            let amax_safe = amax.max(1e-12);
            inv_scales[r * kb_cnt + kb] = amax_safe / fp8_max;
            let scale = fp8_max / amax_safe;
            for c in c0..c1 {
                let v = data[r * k + c] * scale;
                out_u8[r * k + c] = if is_e5m2 {
                    Fp8E5m2::from_f32(v).to_bits()
                } else {
                    Fp8E4m3::from_f32(v).to_bits()
                };
            }
        }
    }
    (out_u8, inv_scales)
}

fn cpu_quant_128x128_e4m3(data: &[f32], n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let nb_cnt = n.div_ceil(128);
    let kb_cnt = k.div_ceil(128);
    let mut out_u8 = vec![0_u8; n * k];
    let mut inv_scales = vec![0_f32; nb_cnt * kb_cnt];
    for nb in 0..nb_cnt {
        for kb in 0..kb_cnt {
            let r0 = nb * 128;
            let r1 = (r0 + 128).min(n);
            let c0 = kb * 128;
            let c1 = (c0 + 128).min(k);
            let mut amax = 0_f32;
            for r in r0..r1 {
                for c in c0..c1 {
                    amax = amax.max(data[r * k + c].abs());
                }
            }
            let amax_safe = amax.max(1e-12);
            inv_scales[nb * kb_cnt + kb] = amax_safe / 448.0;
            let scale = 448.0 / amax_safe;
            for r in r0..r1 {
                for c in c0..c1 {
                    out_u8[r * k + c] = Fp8E4m3::from_f32(data[r * k + c] * scale).to_bits();
                }
            }
        }
    }
    (out_u8, inv_scales)
}

#[allow(clippy::too_many_arguments)]
fn cpu_blockscaled_gemm_f64(
    a_u8: &[u8],
    b_u8: &[u8],
    sa: &[f32],
    sb: &[f32],
    m: usize,
    k: usize,
    n: usize,
    a_is_e5m2: bool,
    b_scale_mode: u32,
) -> Vec<f64> {
    let kb_cnt = k.div_ceil(128);
    let mut c = vec![0.0_f64; m * n];
    for r in 0..m {
        for col in 0..n {
            let b_row = if b_scale_mode == 0 { col / 128 } else { col };
            let mut acc = 0.0_f64;
            for kb in 0..kb_cnt {
                let k0 = kb * 128;
                let k1 = (k0 + 128).min(k);
                let mut blk = 0.0_f64;
                for kk in k0..k1 {
                    let av = if a_is_e5m2 {
                        f64::from(Fp8E5m2::from_bits(a_u8[r * k + kk]).to_f32())
                    } else {
                        f64::from(Fp8E4m3::from_bits(a_u8[r * k + kk]).to_f32())
                    };
                    let bv = f64::from(Fp8E4m3::from_bits(b_u8[col * k + kk]).to_f32());
                    blk += av * bv;
                }
                let s = f64::from(sa[r * kb_cnt + kb]) * f64::from(sb[b_row * kb_cnt + kb]);
                acc += blk * s;
            }
            c[r * n + col] = acc;
        }
    }
    c
}

#[test]
fn m45_real_nvidia_ptxas_compiles_blockscaled_fp8_zero_spills_all_six_archs() {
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
        let ptx = emit_fp8_blockscaled_only_ptx(target).expect("verify_ptx");
        let (cubin, log) = session
            .compile_ptx_for_target_with_log(&ptx, target)
            .expect("cuLink must succeed");
        assert!(
            cubin.starts_with(b"\x7fELF"),
            "{} must produce valid ELF64 CUBIN",
            target.sm_str()
        );
        assert_zero_spills(&log, &format!("m45_fp8_blockscaled_{}", target.sm_str()));
    }
}

#[test]
fn m45_live_gpu_blockscaled_fp8_quant_and_gemm_parity_and_outlier_gain() {
    let Some(session) = try_session() else {
        return;
    };
    let lib = GpuKernelLib::load(&session).expect("load kernel lib");

    // 1. Test non-aligned dimensions (M=95, K=300, N=193) in BOTH forward (e4m3 x e4m3, 128x128)
    //    and backward (e5m2 x e4m3, 1x128) modes against exact CPU FP64 oracle.
    let (m, k, n) = (95_usize, 300_usize, 193_usize);
    let kb_cnt = k.div_ceil(128);
    let nb_cnt = n.div_ceil(128);

    let mut a_host = vec![0.0_f32; m * k];
    for r in 0..m {
        for c in 0..k {
            let base = (((r * 37 + c * 13) % 200) as f32 - 100.0) * 0.015;
            a_host[r * k + c] = if r == 0 && c == 140 { 120.0 } else { base };
        }
    }
    let mut b_host = vec![0.0_f32; n * k];
    for r in 0..n {
        for c in 0..k {
            b_host[r * k + c] = (((r * 29 + c * 19) % 180) as f32 - 90.0) * 0.012;
        }
    }

    let d_a = session.alloc_and_upload_f32(&a_host).expect("upload A");
    let d_b = session.alloc_and_upload_f32(&b_host).expect("upload B");
    let d_aq = session.alloc_bytes(m * k).expect("alloc Aq");
    let d_sa = session.alloc_bytes(m * kb_cnt * 4).expect("alloc sA");
    let d_bq = session.alloc_bytes(n * k).expect("alloc Bq");
    let d_sb = session.alloc_bytes(nb_cnt * kb_cnt * 4).expect("alloc sB");
    let d_c = session.alloc_bytes(m * n * 4).expect("alloc C");
    let d_amax = session.alloc_and_upload_f32(&[0.0]).expect("alloc amax");

    lib.fp8_quant_1x128_async(&d_a, &d_aq, &d_sa, m as u32, k as u32, false)
        .expect("quant 1x128 e4m3");
    lib.fp8_quant_128x128_e4m3_async(&d_b, &d_bq, &d_sb, n as u32, k as u32)
        .expect("quant 128x128 e4m3");
    lib.fp8_blockscaled_gemm_async(
        &d_aq,
        &d_bq,
        &d_sa,
        &d_sb,
        &d_c,
        d_amax.as_device_ptr(),
        m as u32,
        k as u32,
        n as u32,
        false,
        0,
    )
    .expect("blockscaled gemm e4m3");
    session.synchronize().expect("sync");

    let (ref_aq, ref_sa) = cpu_quant_1x128(&a_host, m, k, false);
    let (ref_bq, ref_sb) = cpu_quant_128x128_e4m3(&b_host, n, k);
    let gpu_aq = d_aq.copy_to_host_u8(m * k).expect("dl Aq");
    let gpu_bq = d_bq.copy_to_host_u8(n * k).expect("dl Bq");
    let gpu_c = d_c.copy_to_host_f32(m * n).expect("dl C");
    let gpu_amax = d_amax.copy_to_host_f32(1).expect("dl amax")[0];

    // Quantized bytes match CPU bit-for-bit on >99.9% (allowing at most 1 ULP rounding tie in div.rn vs host f32)
    let mut a_byte_diffs = 0_usize;
    for (g, r) in gpu_aq.iter().zip(ref_aq.iter()) {
        if g != r {
            a_byte_diffs += 1;
        }
    }
    let mut b_byte_diffs = 0_usize;
    for (g, r) in gpu_bq.iter().zip(ref_bq.iter()) {
        if g != r {
            b_byte_diffs += 1;
        }
    }
    assert!(
        a_byte_diffs <= 4 && b_byte_diffs <= 4,
        "FP8 quant byte mismatch: a_diffs={a_byte_diffs}, b_diffs={b_byte_diffs}"
    );

    let ref_c = cpu_blockscaled_gemm_f64(&ref_aq, &ref_bq, &ref_sa, &ref_sb, m, k, n, false, 0);
    let mut max_err = 0.0_f64;
    let mut ref_amax = 0.0_f64;
    for (&g, &r) in gpu_c.iter().zip(ref_c.iter()) {
        max_err = max_err.max((f64::from(g) - r).abs());
        ref_amax = ref_amax.max(r.abs());
    }
    assert!(
        max_err <= 2e-3,
        "M45 block-scaled e4m3 GEMM max_err={max_err:.6} exceeds 2e-3"
    );
    assert!(
        (f64::from(gpu_amax) - ref_amax).abs() <= 2e-3,
        "fused amax mismatch: gpu={gpu_amax} ref={ref_amax}"
    );

    // 2. Verify e5m2 x e4m3 with b_scale_mode=1 (`1x128` per-row scales for backward dX/dW)
    let d_sb_row = session.alloc_bytes(n * kb_cnt * 4).expect("alloc sB row");
    lib.fp8_quant_1x128_async(&d_a, &d_aq, &d_sa, m as u32, k as u32, true)
        .expect("quant 1x128 e5m2");
    lib.fp8_quant_1x128_async(&d_b, &d_bq, &d_sb_row, n as u32, k as u32, false)
        .expect("quant 1x128 B e4m3");
    lib.fp8_blockscaled_gemm_async(
        &d_aq, &d_bq, &d_sa, &d_sb_row, &d_c, 0, m as u32, k as u32, n as u32, true, 1,
    )
    .expect("blockscaled gemm e5m2 x e4m3");
    session.synchronize().expect("sync bwd");
    let gpu_c_bwd = d_c.copy_to_host_f32(m * n).expect("dl C bwd");
    let (ref_aq52, ref_sa52) = cpu_quant_1x128(&a_host, m, k, true);
    let (ref_bqr, ref_sbr) = cpu_quant_1x128(&b_host, n, k, false);
    let ref_c_bwd =
        cpu_blockscaled_gemm_f64(&ref_aq52, &ref_bqr, &ref_sa52, &ref_sbr, m, k, n, true, 1);
    let max_err_bwd = gpu_c_bwd
        .iter()
        .zip(ref_c_bwd.iter())
        .map(|(&g, &r)| (f64::from(g) - r).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_err_bwd <= 2e-3,
        "M45 block-scaled e5m2x43 GEMM max_err={max_err_bwd:.6} exceeds 2e-3"
    );

    // 3. Prove outlier resilience: block-scaled 1x128 MSE vs per-tensor FP8 MSE on heavy-tailed
    //    LLM/Qwen4 spike exceeding E4M3FN's 28,672x normal dynamic range (collapsing per-tensor to subnormal/0)!
    let mut a_spike = a_host.clone();
    a_spike[140] = 50_000.0;
    let d_asp = session
        .alloc_and_upload_f32(&a_spike)
        .expect("upload spike");
    lib.fp8_quant_1x128_async(&d_asp, &d_aq, &d_sa, m as u32, k as u32, false)
        .expect("quant spike 1x128");
    session.synchronize().expect("sync spike");
    let gpu_aq_sp = d_aq.copy_to_host_u8(m * k).expect("dl spike q");
    let gpu_sa_sp = d_sa.copy_to_host_f32(m * kb_cnt).expect("dl spike sa");

    let amax_global = a_spike.iter().map(|v| v.abs()).fold(1e-12_f32, f32::max);
    let mut mse_pertensor = 0.0_f64;
    let mut mse_block128 = 0.0_f64;
    let mut mse_pt_clean_rows = 0.0_f64;
    let mut mse_bs_clean_rows = 0.0_f64;
    for r in 0..m {
        for c in 0..k {
            let orig = f64::from(a_spike[r * k + c]);
            let pt_q = Fp8E4m3::from_f32(a_spike[r * k + c] * (448.0 / amax_global)).to_f32()
                * (amax_global / 448.0);
            let bs_q =
                Fp8E4m3::from_bits(gpu_aq_sp[r * k + c]).to_f32() * gpu_sa_sp[r * kb_cnt + c / 128];
            let e_pt = (orig - f64::from(pt_q)).powi(2);
            let e_bs = (orig - f64::from(bs_q)).powi(2);
            mse_pertensor += e_pt;
            mse_block128 += e_bs;
            if r >= 1 {
                mse_pt_clean_rows += e_pt;
                mse_bs_clean_rows += e_bs;
            }
        }
    }
    let mse_gain_full = mse_pertensor / mse_block128.max(1e-18);
    let mse_gain_clean = mse_pt_clean_rows / mse_bs_clean_rows.max(1e-18);
    assert!(
        mse_gain_full >= 5.0 && mse_gain_clean >= 5.0,
        "block-scaled 1x128 outlier MSE gain too small: full={mse_gain_full:.2}x clean_rows={mse_gain_clean:.2}x"
    );
}

#[test]
fn m45_live_l2_persistence_and_hw_probe_and_superopt_v2() {
    let Some(session) = try_session() else {
        return;
    };

    // Query live L2 persistence capabilities and confirm graceful handling on sm_75 (or live arming on sm_80+).
    let caps = query_l2_persist_caps(&session).expect("query l2 caps");
    assert!(caps.l2_cache_bytes >= 1024 * 1024);
    let actual_lim = set_persisting_l2_limit(&session, 4 * 1024 * 1024).expect("set limit");
    let buf = session.alloc_bytes(1024 * 1024).expect("alloc");
    let armed = pin_l2_window_default_stream(&session, &buf, 1.0, false).expect("pin window");
    clear_l2_window_default_stream(&session).expect("clear window");
    let _ = reset_persisting_l2_cache(&session).expect("reset l2");
    if session.device.compute_major >= 8 {
        assert!(caps.is_supported());
        assert!(actual_lim > 0);
        assert!(armed);
    } else {
        assert!(!caps.is_supported());
        assert_eq!(actual_lim, 0);
        assert!(!armed);
    }

    // Verify L4 48 MiB L2PinPlan JSON serialization & budgeting
    let l4_plan = L2PinPlan::build(
        L2PersistCaps::nvidia_l4_48mib(),
        &[
            L2PinRegion {
                name: "moe_shared_expert".to_owned(),
                base_ptr: 0x1000_0000,
                num_bytes: 20 * 1024 * 1024,
                reuse_factor: 64.0,
                hit_ratio_override: None,
            },
            L2PinRegion {
                name: "kv_indexer".to_owned(),
                base_ptr: 0x2000_0000,
                num_bytes: 16 * 1024 * 1024,
                reuse_factor: 128.0,
                hit_ratio_override: None,
            },
        ],
        None,
    );
    assert_eq!(l4_plan.allocated_bytes, 36 * 1024 * 1024);
    assert!(l4_plan.to_json().contains("\"supported\": true"));

    // Probe live hardware and run Superopt v2 cross-arch strategy across live GPU + L4/A100/H100/B200
    let cache = PathBuf::from(".strata-cache/hw_profile.json");
    let prof = probe_live_hardware(&session, &cache, false).expect("probe hw");
    let live_spec = prof.to_silicon_spec();
    let live_rec = recommend_arch_strategy(&live_spec, 2048, 2048, 2048);
    assert!(live_rec.best_config.is_valid(&live_spec));

    let l4_rec = recommend_arch_strategy(&SiliconSpec::nvidia_l4_24gb(), 4096, 4096, 4096);
    assert!(l4_rec.use_l2_persistence);
    assert!(l4_rec.use_fp8_blockscaled_mma);
    assert_eq!(l4_rec.best_config.stages, 3);
}
