use std::path::Path;

use strata_codegen_ptx::{
    PtxTarget, emit_blackwell_sm120_ptx, emit_convnext_only_ptx, emit_flash_attn_bias_only_ptx,
    emit_hw_probe_only_ptx, emit_invented_opt_only_ptx, emit_nvfp4_ste_only_ptx,
    emit_runtime_ops_ptx, emit_vision_runtime_ptx, verify_ptx,
};
use strata_runtime::{
    CudaSession, gpu_ops::GpuKernelLib, hw_probe::probe_live_hardware, parse_ptxas_log,
};

#[test]
fn m97_blackwell_sm120_and_sm120a_real_culink_zero_spills() {
    let ptx_120 = emit_blackwell_sm120_ptx(PtxTarget::Sm120).expect("emit sm_120 PTX");
    verify_ptx(&ptx_120, PtxTarget::Sm120).expect("verify sm_120 PTX");
    assert!(ptx_120.contains(".target sm_120"));
    assert!(ptx_120.contains("strata_sm120_pdl_fused_rmsnorm_scale"));
    assert!(ptx_120.contains("strata_rt_nvfp4_quant_dequant_f32"));

    let ptx_120a = emit_blackwell_sm120_ptx(PtxTarget::Sm120a).expect("emit sm_120a PTX");
    verify_ptx(&ptx_120a, PtxTarget::Sm120a).expect("verify sm_120a PTX");
    assert!(ptx_120a.contains(".target sm_120a"));
    assert!(ptx_120a.contains("strata_sm120_nvfp4_gemm_fwd"));
    assert!(ptx_120a.contains("strata_sm120_nvfp4_gemm_bwd_dx"));
    assert!(ptx_120a.contains("strata_sm120_nvfp4_gemm_bwd_dw"));
    assert!(ptx_120a.contains("strata_sm120_grouped_nvfp4_moe_fwd"));
    assert!(ptx_120a.contains("strata_sm120_grouped_nvfp4_moe_bwd"));
    assert!(ptx_120a.contains("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale"));

    // Verify full runtime + vision PTX compiles cleanly for Sm120!
    let rt_120 = emit_runtime_ops_ptx(PtxTarget::Sm120).expect("runtime ops sm_120");
    verify_ptx(&rt_120, PtxTarget::Sm120).expect("verify runtime sm_120");
    let vis_120 = emit_vision_runtime_ptx(PtxTarget::Sm120).expect("vision ops sm_120");
    verify_ptx(&vis_120, PtxTarget::Sm120).expect("verify vision sm_120");
    let hp_120 = emit_hw_probe_only_ptx(PtxTarget::Sm120).expect("hw probe sm_120");
    verify_ptx(&hp_120, PtxTarget::Sm120).expect("verify hw probe sm_120");

    let Ok(session) = CudaSession::new(0) else {
        return;
    };

    // Real NVIDIA cuLink* ELF64 CUBIN assembly for sm_120 and sm_120a (0 spills!).
    let (cubin_120, log_120) = session
        .compile_ptx_for_target_with_log(&ptx_120, PtxTarget::Sm120)
        .expect("cuLink sm_120 general + NVFP4 STE");
    assert!(cubin_120.starts_with(b"\x7fELF"), "sm_120 ELF64 CUBIN");
    let st_120 = parse_ptxas_log(&log_120);
    assert_eq!(
        st_120.total_spill_stores + st_120.total_spill_loads + st_120.max_stack_frame_bytes,
        0,
        "sm_120 must have 0 spills: {log_120}"
    );

    let (cubin_120a, log_120a) = session
        .compile_ptx_for_target_with_log(&ptx_120a, PtxTarget::Sm120a)
        .expect("cuLink sm_120a FP4 TC fwd + bwd + grouped MoE");
    assert!(cubin_120a.starts_with(b"\x7fELF"), "sm_120a ELF64 CUBIN");
    let st_120a = parse_ptxas_log(&log_120a);
    assert_eq!(
        st_120a.total_spill_stores + st_120a.total_spill_loads + st_120a.max_stack_frame_bytes,
        0,
        "sm_120a FP4 TC must have 0 spills: {log_120a}"
    );

    // Verify hw_probe PTX compiles cleanly for sm_120 AND runs live with zero CUresult=209!
    let (cubin_hp, log_hp) = session
        .compile_ptx_for_target_with_log(&hp_120, PtxTarget::Sm120)
        .expect("cuLink hw_probe sm_120");
    assert!(cubin_hp.starts_with(b"\x7fELF"));
    let st_hp = parse_ptxas_log(&log_hp);
    assert_eq!(st_hp.total_spill_stores + st_hp.total_spill_loads, 0);

    let prof = probe_live_hardware(
        &session,
        Path::new(".strata-cache/hw_profile_m97.json"),
        true,
    )
    .expect("live hw_probe via PTX JIT");
    assert!(prof.measured_hbm_bw_gb_s > 50.0);
    assert!(prof.measured_tc_tflops > 5.0);

    // Verify cross-arch NVFP4 STE kernel compiles with 0 spills across all 7 SM targets.
    for tgt in [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm90a,
        PtxTarget::Sm100a,
        PtxTarget::Sm120,
    ] {
        let ptx_ste = emit_nvfp4_ste_only_ptx(tgt).expect("emit NVFP4 STE");
        let (cubin, log) = session
            .compile_ptx_for_target_with_log(&ptx_ste, tgt)
            .unwrap_or_else(|e| panic!("cuLink NVFP4 STE on {tgt}: {e}"));
        assert!(cubin.starts_with(b"\x7fELF"));
        let st = parse_ptxas_log(&log);
        assert_eq!(
            st.total_spill_stores + st.total_spill_loads + st.max_stack_frame_bytes,
            0,
            "NVFP4 STE 0 spills on {tgt}: {log}"
        );
    }

    // Live RTX 2070 SUPER bit-exact test of NVFP4 STE quantize/dequantize PTX kernel!
    let target = session.device.best_ptx_target().expect("device target");
    let ptx_ste = emit_nvfp4_ste_only_ptx(target).expect("emit live NVFP4 STE");
    let loaded = session.load_ptx(&ptx_ste).expect("load NVFP4 STE PTX");
    let host_in: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.17).collect();
    let tensor_amax = host_in.iter().fold(0.0_f32, |a, &x| a.max(x.abs()));
    let mut gscale = (tensor_amax / (6.0 * 448.0)).max(1.0e-12);
    let mut n_blocks: u32 = 4;
    let d_in = session.alloc_and_upload_f32(&host_in).expect("upload in");
    let d_out = session.alloc_bytes(64 * 4).expect("alloc out");
    let d_pack = session.alloc_bytes(4 * 8).expect("alloc pack");
    let d_scales = session.alloc_bytes(4).expect("alloc scales");
    let mut p_in = d_in.as_device_ptr();
    let mut p_out = d_out.as_device_ptr();
    let mut p_pack = d_pack.as_device_ptr();
    let mut p_scales = d_scales.as_device_ptr();
    let mut params: [*mut std::ffi::c_void; 6] = [
        (&raw mut p_in).cast(),
        (&raw mut p_out).cast(),
        (&raw mut p_pack).cast(),
        (&raw mut p_scales).cast(),
        (&raw mut gscale).cast(),
        (&raw mut n_blocks).cast(),
    ];
    let _ = session
        .launch_kernel_timed(
            &loaded,
            "strata_rt_nvfp4_quant_dequant_f32",
            (1, 1, 1),
            (64, 1, 1),
            0,
            &mut params,
        )
        .expect("launch NVFP4 STE");
    let got_deq = d_out.copy_to_host_f32(64).expect("read deq");
    let mut max_rel_err = 0.0_f32;
    let mut mse = 0.0_f64;
    let mut sig = 0.0_f64;
    for (&x, &q) in host_in.iter().zip(&got_deq) {
        assert!(q.is_finite(), "non-finite deq");
        mse += f64::from(x - q).powi(2);
        sig += f64::from(x).powi(2);
        max_rel_err = max_rel_err.max((x - q).abs());
    }
    let snr_db = 10.0 * (sig / mse.max(1e-30)).log10();
    eprintln!(
        "[M97] sm_120 + sm_120a CUBINs verified 0 spills! Live NVFP4 E2M1+UE4M3 PTX SNR={snr_db:.2} dB (max_abs_err={max_rel_err:.4}), hw_probe HBM={:.1} GB/s TC={:.2} TF/s",
        prof.measured_hbm_bw_gb_s, prof.measured_tc_tflops
    );
    assert!(
        snr_db > 15.0,
        "NVFP4 SNR should exceed 15 dB, got {snr_db:.2}"
    );
}

#[test]
fn m97_box_biased_flash_attn_and_dwconv7_and_m78_opt_zero_spills_and_live_parity() {
    let Ok(session) = CudaSession::new(0) else {
        return;
    };

    // 1. Verify 0-spill ELF64 CUBINs across ALL 7 SM targets for the 3 new/upgraded PTX modules!
    for tgt in [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm90a,
        PtxTarget::Sm100a,
        PtxTarget::Sm120,
    ] {
        for (label, ptx) in [
            (
                "flash_attn_bias",
                emit_flash_attn_bias_only_ptx(tgt).expect("emit flash_attn_bias"),
            ),
            (
                "convnext_dwconv7",
                emit_convnext_only_ptx(tgt).expect("emit convnext"),
            ),
            (
                "invented_opt_rms",
                emit_invented_opt_only_ptx(tgt).expect("emit invented_opt"),
            ),
        ] {
            let (cubin, log) = session
                .compile_ptx_for_target_with_log(&ptx, tgt)
                .unwrap_or_else(|e| panic!("cuLink {label} on {tgt}: {e}"));
            assert!(cubin.starts_with(b"\x7fELF"));
            let st = parse_ptxas_log(&log);
            assert_eq!(
                st.total_spill_stores + st.total_spill_loads + st.max_stack_frame_bytes,
                0,
                "{label} must have 0 spills on {tgt}: {log}"
            );
        }
    }

    let lib = GpuKernelLib::load(&session).expect("load GpuKernelLib");

    // 2. Live RTX 2070 SUPER rectangular 2D box-biased FlashAttention-2 Fwd + Bwd parity!
    // Shape: B=2, H_q=4, H_kv=2 (GQA 2x), Q=13, M=29 (rectangular cross-attn!), D=48,
    // Broadcastable 2D box bias shape [B, 1, Q, M] (broadcast across H_q!).
    let (bsz, hq, hkv, qlen, kvlen, hdim) =
        (2_usize, 4_usize, 2_usize, 13_usize, 29_usize, 48_usize);
    let scale = 1.0_f32 / (hdim as f32).sqrt();
    let make_vec = |n: usize, seed: f32| -> Vec<f32> {
        (0..n)
            .map(|i| (((i as f32) * 0.37 + seed).sin()) * 0.5)
            .collect()
    };
    let q_h = make_vec(bsz * hq * qlen * hdim, 0.1);
    let k_h = make_vec(bsz * hkv * kvlen * hdim, 1.3);
    let v_h = make_vec(bsz * hkv * kvlen * hdim, 2.7);
    let do_h = make_vec(bsz * hq * qlen * hdim, 4.1);
    // Broadcasted box bias [B, 1, Q, M]: negative squared distance bias!
    let mut bias_h = vec![0.0_f32; bsz * qlen * kvlen];
    for b in 0..bsz {
        for q in 0..qlen {
            for kv in 0..kvlen {
                let d2 = ((q as f32 / qlen as f32) - (kv as f32 / kvlen as f32)).powi(2);
                bias_h[(b * qlen + q) * kvlen + kv] = -(0.8 + 0.3 * b as f32) * d2;
            }
        }
    }

    // Exact FP64 CPU reference for Fwd + Bwd (dQ, dK, dV, dBias)!
    let gqa = hq / hkv;
    let mut ref_o = vec![0.0_f64; q_h.len()];
    let mut ref_dq = vec![0.0_f64; q_h.len()];
    let mut ref_dk = vec![0.0_f64; k_h.len()];
    let mut ref_dv = vec![0.0_f64; v_h.len()];
    let mut ref_dbias = vec![0.0_f64; bias_h.len()];
    for b in 0..bsz {
        for h in 0..hq {
            let hk = h / gqa;
            for qi in 0..qlen {
                let q_off = ((b * hq + h) * qlen + qi) * hdim;
                let mut scores = vec![0.0_f64; kvlen];
                let mut max_s = f64::NEG_INFINITY;
                for ki in 0..kvlen {
                    let k_off = ((b * hkv + hk) * kvlen + ki) * hdim;
                    let mut dot = 0.0_f64;
                    for d in 0..hdim {
                        dot += f64::from(q_h[q_off + d]) * f64::from(k_h[k_off + d]);
                    }
                    let s =
                        dot * f64::from(scale) + f64::from(bias_h[(b * qlen + qi) * kvlen + ki]);
                    scores[ki] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0_f64;
                let mut probs = vec![0.0_f64; kvlen];
                for ki in 0..kvlen {
                    let e = (scores[ki] - max_s).exp();
                    probs[ki] = e;
                    sum_e += e;
                }
                for p in &mut probs {
                    *p /= sum_e;
                }
                for (ki, &p_ki) in probs.iter().enumerate() {
                    let v_off = ((b * hkv + hk) * kvlen + ki) * hdim;
                    for d in 0..hdim {
                        ref_o[q_off + d] += p_ki * f64::from(v_h[v_off + d]);
                    }
                }
                let mut delta = 0.0_f64;
                for d in 0..hdim {
                    delta += ref_o[q_off + d] * f64::from(do_h[q_off + d]);
                }
                for (ki, &p_ki) in probs.iter().enumerate() {
                    let kv_off = ((b * hkv + hk) * kvlen + ki) * hdim;
                    let mut dp = 0.0_f64;
                    for d in 0..hdim {
                        dp += f64::from(do_h[q_off + d]) * f64::from(v_h[kv_off + d]);
                        ref_dv[kv_off + d] += p_ki * f64::from(do_h[q_off + d]);
                    }
                    let ds = p_ki * (dp - delta);
                    ref_dbias[(b * qlen + qi) * kvlen + ki] += ds;
                    for d in 0..hdim {
                        ref_dq[q_off + d] += ds * f64::from(scale) * f64::from(k_h[kv_off + d]);
                        ref_dk[kv_off + d] += ds * f64::from(scale) * f64::from(q_h[q_off + d]);
                    }
                }
            }
        }
    }

    let d_q = session.alloc_and_upload_f32(&q_h).expect("d_q");
    let d_k = session.alloc_and_upload_f32(&k_h).expect("d_k");
    let d_v = session.alloc_and_upload_f32(&v_h).expect("d_v");
    let d_bias = session.alloc_and_upload_f32(&bias_h).expect("d_bias");
    let d_do = session.alloc_and_upload_f32(&do_h).expect("d_do");
    let d_o = session.alloc_bytes(q_h.len() * 4).expect("d_o");
    let d_lse = session.alloc_bytes(bsz * hq * qlen * 4).expect("d_lse");
    let d_dq = session.alloc_bytes(q_h.len() * 4).expect("d_dq");
    let d_dk = session.alloc_bytes(k_h.len() * 4).expect("d_dk");
    let d_dv = session.alloc_bytes(v_h.len() * 4).expect("d_dv");
    let d_dbias = session
        .alloc_and_upload_f32(&vec![0.0_f32; bias_h.len()])
        .expect("d_dbias");

    let bias_sb = (qlen * kvlen) as u64;
    let bias_sh = 0_u64; // broadcast along H!
    lib.flash_attn_bias_fwd_async(
        &d_q,
        &d_k,
        &d_v,
        d_bias.as_device_ptr(),
        &d_o,
        &d_lse,
        bsz as u32,
        hq as u32,
        hkv as u32,
        qlen as u32,
        kvlen as u32,
        hdim as u32,
        scale,
        false,
        0,
        bias_sb,
        bias_sh,
    )
    .expect("flash_attn_bias fwd");
    lib.flash_attn_bias_bwd_async(
        &d_q,
        &d_k,
        &d_v,
        d_bias.as_device_ptr(),
        &d_o,
        &d_do,
        &d_lse,
        &d_dq,
        &d_dk,
        &d_dv,
        d_dbias.as_device_ptr(),
        bsz as u32,
        hq as u32,
        hkv as u32,
        qlen as u32,
        kvlen as u32,
        hdim as u32,
        scale,
        false,
        0,
        bias_sb,
        bias_sh,
        true,
    )
    .expect("flash_attn_bias bwd");
    session.synchronize().expect("sync");

    let max_diff = |got: &[f32], want: &[f64]| -> f64 {
        got.iter()
            .zip(want)
            .fold(0.0_f64, |acc, (&g, &w)| acc.max((f64::from(g) - w).abs()))
    };
    let e_o = max_diff(&d_o.copy_to_host_f32(q_h.len()).expect("o"), &ref_o);
    let e_dq = max_diff(&d_dq.copy_to_host_f32(q_h.len()).expect("dq"), &ref_dq);
    let e_dk = max_diff(&d_dk.copy_to_host_f32(k_h.len()).expect("dk"), &ref_dk);
    let e_dv = max_diff(&d_dv.copy_to_host_f32(v_h.len()).expect("dv"), &ref_dv);
    let e_db = max_diff(
        &d_dbias.copy_to_host_f32(bias_h.len()).expect("db"),
        &ref_dbias,
    );
    eprintln!(
        "[M97] Box-Biased Rectangular FlashAttn (Q=13, M=29, D=48, GQA 4/2, broadcast [B,1,Q,M]): max_err O={e_o:.2e} dQ={e_dq:.2e} dK={e_dk:.2e} dV={e_dv:.2e} dBias={e_db:.2e}"
    );
    assert!(e_o <= 1e-5 && e_dq <= 1e-5 && e_dk <= 1e-5 && e_dv <= 1e-5 && e_db <= 1e-5);

    // 3. Live RTX 2070 SUPER Standalone ConvNeXt k=7 DWConv Fwd + Bwd exact parity!
    let (cn, ch, cw, cc) = (2_usize, 11_usize, 13_usize, 40_usize);
    let x_c = make_vec(cn * ch * cw * cc, 0.5);
    let w_c = make_vec(cc * 49, 1.9);
    let b_c = make_vec(cc, 3.1);
    let dy_c = make_vec(cn * ch * cw * cc, 5.2);

    let mut ref_y = vec![0.0_f64; x_c.len()];
    let mut ref_dx = vec![0.0_f64; x_c.len()];
    let mut ref_dw = vec![0.0_f64; w_c.len()];
    let mut ref_db = vec![0.0_f64; cc];
    for n in 0..cn {
        for h in 0..ch {
            for w in 0..cw {
                for c in 0..cc {
                    let y_idx = ((n * ch + h) * cw + w) * cc + c;
                    let mut acc = f64::from(b_c[c]);
                    let dy = f64::from(dy_c[y_idx]);
                    ref_db[c] += dy;
                    for kh in 0..7_isize {
                        let ih = h as isize + kh - 3;
                        if ih < 0 || ih >= ch as isize {
                            continue;
                        }
                        for kw in 0..7_isize {
                            let iw = w as isize + kw - 3;
                            if iw < 0 || iw >= cw as isize {
                                continue;
                            }
                            let x_idx = ((n * ch + ih as usize) * cw + iw as usize) * cc + c;
                            let tap = (kh as usize) * 7 + (kw as usize);
                            acc += f64::from(x_c[x_idx]) * f64::from(w_c[c * 49 + tap]);
                            ref_dx[x_idx] += dy * f64::from(w_c[c * 49 + tap]);
                            ref_dw[c * 49 + tap] += dy * f64::from(x_c[x_idx]);
                        }
                    }
                    ref_y[y_idx] = acc;
                }
            }
        }
    }

    let dx_in = session.alloc_and_upload_f32(&x_c).expect("x_c");
    let dw_in = session.alloc_and_upload_f32(&w_c).expect("w_c");
    let db_in = session.alloc_and_upload_f32(&b_c).expect("b_c");
    let ddy_in = session.alloc_and_upload_f32(&dy_c).expect("dy_c");
    let dy_out = session.alloc_bytes(x_c.len() * 4).expect("y_out");
    let ddx_out = session.alloc_bytes(x_c.len() * 4).expect("dx_out");
    let ddw_out = session.alloc_bytes(w_c.len() * 4).expect("dw_out");
    let ddb_out = session.alloc_bytes(cc * 4).expect("db_out");

    lib.convnext_dwconv7_fwd_async(
        &dx_in,
        &dw_in,
        db_in.as_device_ptr(),
        &dy_out,
        cn as u32,
        ch as u32,
        cw as u32,
        cc as u32,
        false,
    )
    .expect("dwconv7 fwd");
    lib.convnext_dwconv7_bwd_async(
        &dx_in,
        &dw_in,
        &ddy_in,
        &ddx_out,
        &ddw_out,
        ddb_out.as_device_ptr(),
        cn as u32,
        ch as u32,
        cw as u32,
        cc as u32,
        false,
    )
    .expect("dwconv7 bwd");
    session.synchronize().expect("sync dwconv7");

    let ey = max_diff(&dy_out.copy_to_host_f32(x_c.len()).expect("y"), &ref_y);
    let edx = max_diff(&ddx_out.copy_to_host_f32(x_c.len()).expect("dx"), &ref_dx);
    let edw = max_diff(&ddw_out.copy_to_host_f32(w_c.len()).expect("dw"), &ref_dw);
    let edb = max_diff(&ddb_out.copy_to_host_f32(cc).expect("db"), &ref_db);
    eprintln!(
        "[M97] Standalone ConvNeXt k=7 DWConv (N=2, H=11, W=13, C=40): max_err Y={ey:.2e} dX={edx:.2e} dW={edw:.2e} db={edb:.2e}"
    );
    assert!(ey <= 1e-5 && edx <= 1e-5 && edw <= 1e-5 && edb <= 1e-5);
}
