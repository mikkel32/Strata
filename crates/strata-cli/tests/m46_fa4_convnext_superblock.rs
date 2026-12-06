#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 46 Integration Tests — Dense Causal FlashAttention-4 (`sm_80`/`sm_89`/`sm_90`
//! 2-stage overlapped `cp.async` K/V ring + atomic-free split-loop backward across all 6 archs)
//! and Vectorized `h2`/`h4` ConvNeXt-V2 Super-Block + `vit_layerscale_droppath_res_h4` 0-Spill
//! CUBIN Verification and Live GPU Numerical Parity.

use strata_codegen_ptx::{
    PtxTarget, emit_convnext_only_ptx, emit_flash_attn_tc_only_ptx, emit_vit_epilogue_only_ptx,
};
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::{CudaSession, RuntimeError};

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
    assert!(
        !log.contains("stack frame") || log.contains("0 bytes stack frame"),
        "{label} had non-zero stack frame in ptxas log:\n{log}"
    );
    for line in log.lines() {
        if line.contains("bytes smem") && line.contains("stack,") {
            assert!(
                line.contains("0 stack,"),
                "{label} had non-zero stack frame:\n{line}\nFull log:\n{log}"
            );
        }
    }
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        let round = (mant + 0x0000_1000) >> 13;
        if round >= 0x400 {
            sign | (((exp + 1) as u16) << 10)
        } else {
            sign | ((exp as u16) << 10) | (round as u16)
        }
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = u32::from(h & 0x03FF);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -14_i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

fn encode_target_half(vals: &[f32], is_bf16: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = if is_bf16 {
            f32_to_bf16_bits(v)
        } else {
            f32_to_f16_bits(v)
        };
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn decode_target_half(bytes: &[u8], is_bf16: bool) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| {
            let bits = u16::from_le_bytes(c);
            if is_bf16 {
                bf16_bits_to_f32(bits)
            } else {
                f16_bits_to_f32(bits)
            }
        })
        .collect()
}

#[test]
fn m46_six_arch_zero_spill_cubins_fa4_convnext_and_vit_epilogue() {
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
        // 1. FlashAttention-4 (2-stage cp.async K/V ring on sm_80+, atomic-free split-loop bwd)
        let fa_ptx = emit_flash_attn_tc_only_ptx(target).expect("verify_ptx fa4");
        for sym in [
            "strata_rt_flash_attn_tc_fwd_d64",
            "strata_rt_flash_attn_tc_fwd_d80",
            "strata_rt_flash_attn_tc_fwd_d96",
            "strata_rt_flash_attn_tc_fwd_d128",
            "strata_rt_flash_attn_fa4_bwd_dkv_d64",
            "strata_rt_flash_attn_fa4_bwd_dq_d64",
            "strata_rt_flash_attn_fa4_bwd_dkv_d128",
            "strata_rt_flash_attn_fa4_bwd_dq_d128",
        ] {
            assert!(fa_ptx.contains(sym), "missing {sym} in FA4 PTX");
        }
        if target.supports_cp_async() {
            assert!(
                fa_ptx.contains("cp.async.ca.shared.global"),
                "sm_80+ FA4 must emit cp.async K/V pipeline"
            );
            assert!(
                fa_ptx.contains("vote.sync.any.pred"),
                "sm_80+ FA4 must emit conditional warp softmax rescale"
            );
        }
        let (fa_cubin, fa_log) = session
            .compile_ptx_for_target_with_log(&fa_ptx, target)
            .expect("cuLink FA4");
        assert!(fa_cubin.starts_with(b"\x7fELF"));
        assert_zero_spills_and_stack(&fa_log, &format!("m46_fa4_{}", target.sm_str()));

        // 2. ConvNeXt-V2 vectorized h2/h4 super-block kernels
        let cnx_ptx = emit_convnext_only_ptx(target).expect("verify_ptx convnext");
        for sym in [
            "strata_rt_convnext_gelu_grn_stats_h4",
            "strata_rt_convnext_grn_sqrt_inv_mean",
            "strata_rt_convnext_gelu_grn_apply_h4",
            "strata_rt_convnext_gelu_grn_bwd_stats_h4",
            "strata_rt_convnext_grn_bwd_coeff_dg",
            "strata_rt_convnext_gelu_grn_bwd_dx_h4",
            "strata_rt_convnext_dwconv7_ln_fwd_h2",
            "strata_rt_convnext_dwconv7_ln_bwd_prep_h2",
            "strata_rt_convnext_dwconv7_bwd_dx_h2",
            "strata_rt_convnext_dwconv7_bwd_dw_h2",
        ] {
            assert!(cnx_ptx.contains(sym), "missing {sym} in ConvNeXt PTX");
        }
        let (cnx_cubin, cnx_log) = session
            .compile_ptx_for_target_with_log(&cnx_ptx, target)
            .expect("cuLink ConvNeXt");
        assert!(cnx_cubin.starts_with(b"\x7fELF"));
        assert_zero_spills_and_stack(&cnx_log, &format!("m46_convnext_{}", target.sm_str()));

        // 3. Vectorized h4 LayerScale + DropPath + Residual epilogue
        let epi_ptx = emit_vit_epilogue_only_ptx(target).expect("verify_ptx vit_epilogue");
        assert!(epi_ptx.contains("strata_rt_vit_layerscale_droppath_res_fwd_h4"));
        assert!(epi_ptx.contains("strata_rt_vit_layerscale_droppath_res_bwd_h4"));
        let (epi_cubin, epi_log) = session
            .compile_ptx_for_target_with_log(&epi_ptx, target)
            .expect("cuLink vit_epilogue");
        assert!(epi_cubin.starts_with(b"\x7fELF"));
        assert_zero_spills_and_stack(&epi_log, &format!("m46_vit_epilogue_{}", target.sm_str()));
    }
    println!(
        "[M46 6-Arch CUBINs] sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a: FA4 + ConvNeXt-V2 h2/h4 + Epilogue h4 -> 0 stack / 0 spills PASS"
    );
}

#[test]
fn m46_live_gpu_fa4_split_loop_atomic_free_bwd_parity_all_dims() {
    let Some(session) = try_session() else {
        return;
    };
    let lib = GpuKernelLib::load(&session).expect("load kernel lib");
    let is_bf16 = session
        .device
        .best_ptx_target()
        .unwrap_or(PtxTarget::Sm75)
        .supports_cp_async();

    // Test seq=256 (triggers FA4 split-loop atomic-free backward!) across D in {64, 80, 96, 128}
    let batch = 1_usize;
    let seq = 256_usize;
    let heads_q = 4_usize;
    let heads_kv = 2_usize; // GQA 2:1
    for head_dim in [64_usize, 80, 96, 128] {
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let q_len = batch * heads_q * seq * head_dim;
        let kv_len = batch * heads_kv * seq * head_dim;
        let q_f32: Vec<f32> = (0..q_len)
            .map(|i| (((i * 37 + 11) % 200) as f32 - 100.0) * 0.008)
            .collect();
        let k_f32: Vec<f32> = (0..kv_len)
            .map(|i| (((i * 53 + 7) % 200) as f32 - 100.0) * 0.008)
            .collect();
        let v_f32: Vec<f32> = (0..kv_len)
            .map(|i| (((i * 29 + 19) % 200) as f32 - 100.0) * 0.008)
            .collect();
        let do_f32: Vec<f32> = (0..q_len)
            .map(|i| (((i * 41 + 3) % 200) as f32 - 100.0) * 0.008)
            .collect();

        // Quantize to target half so CPU golden oracle uses the exact same half inputs
        let q_bytes = encode_target_half(&q_f32, is_bf16);
        let k_bytes = encode_target_half(&k_f32, is_bf16);
        let v_bytes = encode_target_half(&v_f32, is_bf16);
        let do_bytes = encode_target_half(&do_f32, is_bf16);
        let q_ref = decode_target_half(&q_bytes, is_bf16);
        let k_ref = decode_target_half(&k_bytes, is_bf16);
        let v_ref = decode_target_half(&v_bytes, is_bf16);
        let do_ref = decode_target_half(&do_bytes, is_bf16);

        let d_q = session.alloc_and_upload_u8(&q_bytes).expect("q");
        let d_k = session.alloc_and_upload_u8(&k_bytes).expect("k");
        let d_v = session.alloc_and_upload_u8(&v_bytes).expect("v");
        let d_do = session.alloc_and_upload_u8(&do_bytes).expect("do");
        let d_o = session.alloc_bytes(q_len * 2).expect("o");
        let d_lse = session.alloc_bytes(batch * heads_q * seq * 4).expect("lse");
        let d_drow = session
            .alloc_bytes(batch * heads_q * seq * 4)
            .expect("drow");
        let d_dq = session.alloc_bytes(q_len * 4).expect("dq");
        let d_dk = session.alloc_bytes(kv_len * 4).expect("dk");
        let d_dv = session.alloc_bytes(kv_len * 4).expect("dv");

        lib.flash_attn_tc_fwd_async(
            &d_q,
            &d_k,
            &d_v,
            &d_o,
            &d_lse,
            batch as u32,
            seq as u32,
            heads_q as u32,
            heads_kv as u32,
            head_dim as u32,
            scale,
            true,
            0,
            false,
        )
        .expect("fa4 fwd");
        lib.flash_attn_tc_bwd_async(
            &d_q,
            &d_k,
            &d_v,
            &d_o,
            &d_do,
            &d_lse,
            &d_drow,
            &d_dq,
            &d_dk,
            &d_dv,
            batch as u32,
            seq as u32,
            heads_q as u32,
            heads_kv as u32,
            head_dim as u32,
            scale,
            true,
            0,
            false,
        )
        .expect("fa4 bwd");
        session.synchronize().expect("sync");

        let gpu_o = decode_target_half(&d_o.copy_to_host_u8(q_len * 2).expect("dl o"), is_bf16);
        let gpu_dq = d_dq.copy_to_host_f32(q_len).expect("dl dq");
        let gpu_dk = d_dk.copy_to_host_f32(kv_len).expect("dl dk");
        let gpu_dv = d_dv.copy_to_host_f32(kv_len).expect("dl dv");

        // Exact FP64 CPU reference (causal GQA)
        let mut ref_o = vec![0.0_f64; q_len];
        let mut ref_dq = vec![0.0_f64; q_len];
        let mut ref_dk = vec![0.0_f64; kv_len];
        let mut ref_dv = vec![0.0_f64; kv_len];
        let gqa = heads_q / heads_kv;
        for hq in 0..heads_q {
            let hkv = hq / gqa;
            let q_base = hq * seq * head_dim;
            let kv_base = hkv * seq * head_dim;
            for i in 0..seq {
                let mut scores = vec![0.0_f64; i + 1];
                let mut m = f64::NEG_INFINITY;
                for j in 0..=i {
                    let mut s = 0.0_f64;
                    for d in 0..head_dim {
                        s += f64::from(q_ref[q_base + i * head_dim + d])
                            * f64::from(k_ref[kv_base + j * head_dim + d]);
                    }
                    s *= f64::from(scale);
                    scores[j] = s;
                    if s > m {
                        m = s;
                    }
                }
                let mut l = 0.0_f64;
                for s in &mut scores {
                    *s = (*s - m).exp();
                    l += *s;
                }
                let inv_l = 1.0 / l;
                for p in &mut scores {
                    *p *= inv_l;
                }
                let mut drow = 0.0_f64;
                for d in 0..head_dim {
                    let mut o = 0.0_f64;
                    for (j, &p) in scores.iter().enumerate() {
                        o += p * f64::from(v_ref[kv_base + j * head_dim + d]);
                    }
                    ref_o[q_base + i * head_dim + d] = o;
                    drow += o * f64::from(do_ref[q_base + i * head_dim + d]);
                }
                for (j, &p) in scores.iter().enumerate() {
                    let mut dp = 0.0_f64;
                    for d in 0..head_dim {
                        let dov = f64::from(do_ref[q_base + i * head_dim + d]);
                        ref_dv[kv_base + j * head_dim + d] += p * dov;
                        dp += dov * f64::from(v_ref[kv_base + j * head_dim + d]);
                    }
                    let ds = p * (dp - drow) * f64::from(scale);
                    for d in 0..head_dim {
                        ref_dq[q_base + i * head_dim + d] +=
                            ds * f64::from(k_ref[kv_base + j * head_dim + d]);
                        ref_dk[kv_base + j * head_dim + d] +=
                            ds * f64::from(q_ref[q_base + i * head_dim + d]);
                    }
                }
            }
        }
        let max_err = |g: &[f32], r: &[f64]| -> f64 {
            g.iter()
                .zip(r.iter())
                .map(|(&a, &b)| (f64::from(a) - b).abs())
                .fold(0.0_f64, f64::max)
        };
        let eo = max_err(&gpu_o, &ref_o);
        let edq = max_err(&gpu_dq, &ref_dq);
        let edk = max_err(&gpu_dk, &ref_dk);
        let edv = max_err(&gpu_dv, &ref_dv);
        println!(
            "[M46 FA4 Split-Loop Parity D={head_dim} T={seq} GQA] out={eo:.2e} dQ={edq:.2e} dK={edk:.2e} dV={edv:.2e}"
        );
        let tol = if is_bf16 { 5e-3 } else { 1e-3 };
        assert!(eo < tol && edq < tol && edk < tol && edv < tol);
    }
}

#[test]
fn m46_live_gpu_convnext_h2_h4_and_epilogue_h4_parity() {
    let Some(session) = try_session() else {
        return;
    };
    let lib = GpuKernelLib::load(&session).expect("load kernel lib");
    let is_bf16 = session
        .device
        .best_ptx_target()
        .unwrap_or(PtxTarget::Sm75)
        .supports_cp_async();
    let tol = if is_bf16 { 2.5e-2 } else { 5e-3 };

    // 1. Vectorized h2 DWConv7+LN (C=128, half I/O)
    let (n, h, w_dim, c) = (2_usize, 9_usize, 11_usize, 128_usize);
    let total = n * h * w_dim * c;
    let x_f32: Vec<f32> = (0..total)
        .map(|i| (((i * 19 + 7) % 100) as f32 - 50.0) * 0.02)
        .collect();
    let x_bytes = encode_target_half(&x_f32, is_bf16);
    let x_ref = decode_target_half(&x_bytes, is_bf16);
    let dy_f32: Vec<f32> = (0..total)
        .map(|i| (((i * 31 + 13) % 100) as f32 - 50.0) * 0.02)
        .collect();
    let dy_bytes = encode_target_half(&dy_f32, is_bf16);
    let dy_ref = decode_target_half(&dy_bytes, is_bf16);
    let w_host: Vec<f32> = (0..c * 49)
        .map(|i| (((i * 23 + 5) % 90) as f32 - 45.0) * 0.01)
        .collect();
    let b_host: Vec<f32> = (0..c).map(|i| (i as f32 - 64.0) * 0.002).collect();
    let g_host: Vec<f32> = (0..c).map(|i| 0.8 + (i % 13) as f32 * 0.03).collect();
    let bt_host: Vec<f32> = (0..c).map(|i| (i as f32 - 64.0) * 0.001).collect();

    let d_x = session.alloc_and_upload_u8(&x_bytes).expect("x");
    let d_dy = session.alloc_and_upload_u8(&dy_bytes).expect("dy");
    let d_w = session.alloc_and_upload_f32(&w_host).expect("w");
    let d_b = session.alloc_and_upload_f32(&b_host).expect("b");
    let d_g = session.alloc_and_upload_f32(&g_host).expect("g");
    let d_bt = session.alloc_and_upload_f32(&bt_host).expect("bt");
    let d_y = session.alloc_bytes(total * 2).expect("y");
    let d_mean = session.alloc_bytes(n * h * w_dim * 4).expect("mean");
    let d_rstd = session.alloc_bytes(n * h * w_dim * 4).expect("rstd");
    let d_ddw = session.alloc_bytes(total * 2).expect("ddw_h");
    let d_dx = session.alloc_bytes(total * 2).expect("dx");
    let d_dw = session.alloc_bytes(c * 49 * 4).expect("dw");
    let d_db = session.alloc_bytes(c * 4).expect("db");
    let d_dg = session.alloc_bytes(c * 4).expect("dg");
    let d_dbt = session.alloc_bytes(c * 4).expect("dbt");

    let eps = 1e-6_f32;
    lib.convnext_dwconv7_ln_fwd_async(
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
        w_dim as u32,
        c as u32,
        eps,
        true,
    )
    .expect("dwconv h2 fwd");
    lib.convnext_dwconv7_ln_bwd_async(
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
        w_dim as u32,
        c as u32,
        true,
    )
    .expect("dwconv h2 bwd");
    session.synchronize().expect("sync");

    // Exact FP64 CPU reference for DWConv7+LN
    let mut dw_out = vec![0.0_f64; total];
    let mut ref_y = vec![0.0_f64; total];
    let mut ref_mean = vec![0.0_f64; n * h * w_dim];
    let mut ref_rstd = vec![0.0_f64; n * h * w_dim];
    for ni in 0..n {
        for hi in 0..h {
            for wi in 0..w_dim {
                let p = (ni * h + hi) * w_dim + wi;
                let mut sum = 0.0_f64;
                for ci in 0..c {
                    let mut acc = f64::from(b_host[ci]);
                    for kh in 0..7_isize {
                        let ih = hi as isize + kh - 3;
                        if ih < 0 || ih >= h as isize {
                            continue;
                        }
                        for kw in 0..7_isize {
                            let iw = wi as isize + kw - 3;
                            if iw < 0 || iw >= w_dim as isize {
                                continue;
                            }
                            let xp = ((ni * h + ih as usize) * w_dim + iw as usize) * c + ci;
                            acc += f64::from(x_ref[xp])
                                * f64::from(w_host[ci * 49 + (kh as usize) * 7 + kw as usize]);
                        }
                    }
                    dw_out[p * c + ci] = acc;
                    sum += acc;
                }
                let mean = sum / c as f64;
                let mut var = 0.0_f64;
                for ci in 0..c {
                    let d = dw_out[p * c + ci] - mean;
                    var += d * d;
                }
                let rstd = 1.0 / (var / c as f64 + f64::from(eps)).sqrt();
                ref_mean[p] = mean;
                ref_rstd[p] = rstd;
                for ci in 0..c {
                    let xn = (dw_out[p * c + ci] - mean) * rstd;
                    ref_y[p * c + ci] = xn * f64::from(g_host[ci]) + f64::from(bt_host[ci]);
                }
            }
        }
    }
    let mut ref_ddw = vec![0.0_f64; total];
    let mut ref_dg = vec![0.0_f64; c];
    let mut ref_dbt = vec![0.0_f64; c];
    for p in 0..(n * h * w_dim) {
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        for ci in 0..c {
            let xn = (dw_out[p * c + ci] - ref_mean[p]) * ref_rstd[p];
            let dyv = f64::from(dy_ref[p * c + ci]);
            ref_dg[ci] += dyv * xn;
            ref_dbt[ci] += dyv;
            let dy_g = dyv * f64::from(g_host[ci]);
            s1 += dy_g;
            s2 += dy_g * xn;
        }
        for ci in 0..c {
            let xn = (dw_out[p * c + ci] - ref_mean[p]) * ref_rstd[p];
            let dy_g = f64::from(dy_ref[p * c + ci]) * f64::from(g_host[ci]);
            ref_ddw[p * c + ci] = (dy_g - (s1 + xn * s2) / c as f64) * ref_rstd[p];
        }
    }
    let mut ref_dx = vec![0.0_f64; total];
    let mut ref_dw = vec![0.0_f64; c * 49];
    let mut ref_db = vec![0.0_f64; c];
    for ni in 0..n {
        for hi in 0..h {
            for wi in 0..w_dim {
                let p = (ni * h + hi) * w_dim + wi;
                for ci in 0..c {
                    let g = ref_ddw[p * c + ci];
                    ref_db[ci] += g;
                    for kh in 0..7_isize {
                        let ih = hi as isize + kh - 3;
                        if ih < 0 || ih >= h as isize {
                            continue;
                        }
                        for kw in 0..7_isize {
                            let iw = wi as isize + kw - 3;
                            if iw < 0 || iw >= w_dim as isize {
                                continue;
                            }
                            let xp = ((ni * h + ih as usize) * w_dim + iw as usize) * c + ci;
                            ref_dx[xp] +=
                                g * f64::from(w_host[ci * 49 + (kh as usize) * 7 + kw as usize]);
                            ref_dw[ci * 49 + (kh as usize) * 7 + kw as usize] +=
                                g * f64::from(x_ref[xp]);
                        }
                    }
                }
            }
        }
    }

    let gpu_y = decode_target_half(&d_y.copy_to_host_u8(total * 2).expect("dl y"), is_bf16);
    let gpu_dx = decode_target_half(&d_dx.copy_to_host_u8(total * 2).expect("dl dx"), is_bf16);
    let gpu_dw = d_dw.copy_to_host_f32(c * 49).expect("dl dw");
    let gpu_db = d_db.copy_to_host_f32(c).expect("dl db");
    let gpu_dg = d_dg.copy_to_host_f32(c).expect("dl dg");
    let gpu_dbt = d_dbt.copy_to_host_f32(c).expect("dl dbt");

    let max_err = |g: &[f32], r: &[f64]| -> f64 {
        g.iter()
            .zip(r.iter())
            .map(|(&a, &b)| (f64::from(a) - b).abs())
            .fold(0.0_f64, f64::max)
    };
    let ey = max_err(&gpu_y, &ref_y);
    let edx = max_err(&gpu_dx, &ref_dx);
    let edw = max_err(&gpu_dw, &ref_dw);
    let edb = max_err(&gpu_db, &ref_db);
    let edg = max_err(&gpu_dg, &ref_dg);
    let edbt = max_err(&gpu_dbt, &ref_dbt);
    println!(
        "[M46 DWConv7+LN h2 Parity (C=128)] y={ey:.2e} dX={edx:.2e} dW={edw:.2e} db={edb:.2e} dg={edg:.2e} dbt={edbt:.2e}"
    );
    assert!(
        ey < tol
            && edx < tol
            && edw < tol * 4.0
            && edb < tol * 4.0
            && edg < tol * 4.0
            && edbt < tol * 4.0
    );

    // 2. Vectorized h4 LayerScale + DropPath + Residual (D=128, half I/O, drop_prob=0.25)
    let nt = 300_usize;
    let d = 128_usize;
    let x2_f32: Vec<f32> = (0..nt * d)
        .map(|i| (((i * 17 + 3) % 100) as f32 - 50.0) * 0.02)
        .collect();
    let res_f32: Vec<f32> = (0..nt * d)
        .map(|i| (((i * 29 + 11) % 100) as f32 - 50.0) * 0.02)
        .collect();
    let do2_f32: Vec<f32> = (0..nt * d)
        .map(|i| (((i * 43 + 5) % 100) as f32 - 50.0) * 0.02)
        .collect();
    let t2s: Vec<u32> = (0..nt).map(|i| (i / 15) as u32).collect();
    let x2_b = encode_target_half(&x2_f32, is_bf16);
    let res_b = encode_target_half(&res_f32, is_bf16);
    let do2_b = encode_target_half(&do2_f32, is_bf16);

    let d_x2 = session.alloc_and_upload_u8(&x2_b).expect("x2");
    let d_res = session.alloc_and_upload_u8(&res_b).expect("res");
    let d_do2 = session.alloc_and_upload_u8(&do2_b).expect("do2");
    let d_t2s = session
        .alloc_and_upload_u8(
            &t2s.iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .expect("t2s");
    let d_out2 = session.alloc_bytes(nt * d * 2).expect("out2");
    let d_dx2 = session.alloc_bytes(nt * d * 2).expect("dx2");
    let d_dg2 = session.alloc_bytes(d * 4).expect("dg2");
    let d_db2 = session.alloc_bytes(d * 4).expect("db2");
    // Also run scalar path via f32 to compare exact DropPath mask & gradients!
    let x2_dec = decode_target_half(&x2_b, is_bf16);
    let res_dec = decode_target_half(&res_b, is_bf16);
    let do2_dec = decode_target_half(&do2_b, is_bf16);
    let d_x2_f = session.alloc_and_upload_f32(&x2_dec).expect("x2f");
    let d_res_f = session.alloc_and_upload_f32(&res_dec).expect("resf");
    let d_do2_f = session.alloc_and_upload_f32(&do2_dec).expect("do2f");
    let d_out2_f = session.alloc_bytes(nt * d * 4).expect("out2f");
    let d_dx2_f = session.alloc_bytes(nt * d * 4).expect("dx2f");
    let d_dg2_f = session.alloc_bytes(d * 4).expect("dg2f");
    let d_db2_f = session.alloc_bytes(d * 4).expect("db2f");

    lib.vit_layerscale_droppath_res_fwd_async(
        &d_x2,
        &d_res,
        d_b.as_device_ptr(),
        &d_g,
        d_t2s.as_device_ptr(),
        &d_out2,
        nt as u32,
        d as u32,
        0.25,
        12345,
        67890,
        true,
    )
    .expect("epi h4 fwd");
    lib.vit_layerscale_droppath_res_bwd_async(
        &d_do2,
        &d_x2,
        d_b.as_device_ptr(),
        &d_g,
        d_t2s.as_device_ptr(),
        &d_dx2,
        &d_dg2,
        Some(&d_db2),
        nt as u32,
        d as u32,
        0.25,
        12345,
        67890,
        true,
    )
    .expect("epi h4 bwd");
    lib.vit_layerscale_droppath_res_fwd_async(
        &d_x2_f,
        &d_res_f,
        d_b.as_device_ptr(),
        &d_g,
        d_t2s.as_device_ptr(),
        &d_out2_f,
        nt as u32,
        d as u32,
        0.25,
        12345,
        67890,
        false,
    )
    .expect("epi f32 fwd");
    lib.vit_layerscale_droppath_res_bwd_async(
        &d_do2_f,
        &d_x2_f,
        d_b.as_device_ptr(),
        &d_g,
        d_t2s.as_device_ptr(),
        &d_dx2_f,
        &d_dg2_f,
        Some(&d_db2_f),
        nt as u32,
        d as u32,
        0.25,
        12345,
        67890,
        false,
    )
    .expect("epi f32 bwd");
    session.synchronize().expect("sync");

    let o_h4 = decode_target_half(&d_out2.copy_to_host_u8(nt * d * 2).expect("o"), is_bf16);
    let dx_h4 = decode_target_half(&d_dx2.copy_to_host_u8(nt * d * 2).expect("dx"), is_bf16);
    let dg_h4 = d_dg2.copy_to_host_f32(d).expect("dg");
    let db_h4 = d_db2.copy_to_host_f32(d).expect("db");
    let o_f32 = d_out2_f.copy_to_host_f32(nt * d).expect("of");
    let dx_f32 = d_dx2_f.copy_to_host_f32(nt * d).expect("dxf");
    let dg_f32 = d_dg2_f.copy_to_host_f32(d).expect("dgf");
    let db_f32 = d_db2_f.copy_to_host_f32(d).expect("dbf");

    let max_f = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    };
    let eo = max_f(&o_h4, &o_f32);
    let edx = max_f(&dx_h4, &dx_f32);
    let edg = max_f(&dg_h4, &dg_f32);
    let edb = max_f(&db_h4, &db_f32);
    println!(
        "[M46 Epilogue h4 Parity (D=128, dp=0.25)] out={eo:.2e} dX={edx:.2e} dg={edg:.2e} db={edb:.2e}"
    );
    assert!(eo < tol as f32 && edx < tol as f32 && edg < 1e-4 && edb < 1e-4);
}
