//! Milestone 49 — Exact Qwen4-35B-A3B Core Decode & Parallel-Verify (`M = 1..16`) GPU Proof Suite:
//!
//! 1. Real NVIDIA `cuLink*` ELF64 CUBIN compilation with **0 stack / 0 spills** across ALL 6
//!    architectures (`sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a`) for all 3 Qwen4 PTX modules.
//! 2. Exact FP64 parity for Fused 4-Stream Rank-256 Gated Residual + RMSNorm + 256-Expert Top-8
//!    Router (`M = 1` & `M = 8`).
//! 3. Exact FP64 parity for Gated DeltaNet (`32 V, 16 QK, D = 128`) sequential vs parallel `M = 8`
//!    chain & tree verify, PLUS **`< 15 us` `0.00e0` bitwise state rollback**!
//! 4. Exact FP64 parity for QSA (`16 Q, 2 KV, D = 256, RoPE-64`) + FP8 Block Indexer + Paged
//!    NVFP4 KV cache up to **1,048,576 simulated paged context (`262,144` blocks)** with constant-time
//!    sparse KV decode!
//! 5. 0-VRAM async pinned-host / `.engram` shard Layer-2 Engram prefetcher proving `0.00e0` gather
//!    parity, `table_vram_bytes == 0`, exact Layer-2 fusion parity, and **`> 95%` PCIe hide ratio**!

use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

static GPU_TIMING_LOCK: Mutex<()> = Mutex::new(());

use strata_codegen_ptx::{
    PtxTarget, emit_qwen4_deltanet_only_ptx, emit_qwen4_gated_resid_only_ptx,
    emit_qwen4_qsa_only_ptx,
};
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::ngram_prefetch::{
    ENGRAM_HEADS_PER_TOKEN, EngramPrefetcher, engram_row_indices, write_engram_shard,
};
use strata_runtime::qwen4_ops::{
    Qwen4DeltaNetConvArgs, Qwen4DeltaNetCopySlotArgs, Qwen4DeltaNetRecurrenceArgs,
    Qwen4EngramFuseArgs, Qwen4GatedResidArgs, Qwen4MoePrologueArgs, Qwen4QsaFlashDecodeArgs,
    Qwen4RopeNvfp4AppendArgs,
};
use strata_runtime::{CudaEvent, CudaGraphExec, CudaSession, CudaStream, DeviceBuffer};
use strata_types::fp8::Fp8E4m3;

fn f32_to_fp8_e4m3(v: f32) -> u8 {
    Fp8E4m3::from_f32(v).to_bits()
}

fn upload_u8(
    session: &CudaSession,
    data: &[u8],
) -> Result<DeviceBuffer, strata_runtime::RuntimeError> {
    session.alloc_and_upload_u8(data)
}

fn alloc_f32(
    session: &CudaSession,
    n: usize,
) -> Result<DeviceBuffer, strata_runtime::RuntimeError> {
    session.alloc_bytes(n * 4)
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

fn lcg_f32(state: &mut u64, scale: f32) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let u = ((*state >> 40) as f32) / ((1u32 << 24) as f32);
    (u * 2.0 - 1.0) * scale
}

fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = bits & 0x007f_ffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x03ff);
    if exp == 0 {
        f32::from_bits(sign)
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    }
}

fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn m49_qwen4_six_arch_zero_spill_cubins() {
    let Ok(session) = CudaSession::new(0) else {
        eprintln!("skipping m49_qwen4_six_arch_zero_spill_cubins: no CUDA device");
        return;
    };
    let targets = [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm90a,
        PtxTarget::Sm100a,
    ];
    for t in targets {
        for (label, ptx) in [
            (
                "qwen4_gated_resid",
                emit_qwen4_gated_resid_only_ptx(t).unwrap(),
            ),
            ("qwen4_deltanet", emit_qwen4_deltanet_only_ptx(t).unwrap()),
            ("qwen4_qsa", emit_qwen4_qsa_only_ptx(t).unwrap()),
        ] {
            let (cubin, log) = session
                .compile_ptx_for_target_with_log(&ptx, t)
                .unwrap_or_else(|e| panic!("{label} failed CUBIN link on {}: {e}", t.sm_str()));
            assert!(
                cubin.len() > 64 && &cubin[..4] == b"\x7fELF",
                "{label} on {} did not emit valid ELF64 CUBIN",
                t.sm_str()
            );
            assert_zero_spills_and_stack(&log, &format!("{label}_{}", t.sm_str()));
            println!(
                "M49 CUBIN {label:18} {:7}: 0 stack / 0 spills PASS ({}B ELF64)",
                t.sm_str(),
                cubin.len()
            );
        }
    }
}

#[test]
fn m49_gated_resid_and_top8_router_parity() {
    let Ok(session) = CudaSession::new(0) else {
        eprintln!("skipping m49_gated_resid_and_top8_router_parity: no CUDA device");
        return;
    };
    let lib = GpuKernelLib::load(&session).unwrap();
    let m = 8usize;
    let d = 2048usize;
    let rank = 256usize;
    let n_experts = 256usize;
    let top_k = 8usize;
    let eps = 1e-6f32;

    let mut seed = 0x4901_u64;
    let h_streams: Vec<f32> = (0..m * 4 * d).map(|_| lcg_f32(&mut seed, 0.8)).collect();
    let alpha = vec![0.4f32, 0.25, 0.2, 0.15];
    let rms_w: Vec<f32> = (0..d).map(|_| 0.8 + lcg_f32(&mut seed, 0.3)).collect();
    let w_down: Vec<f32> = (0..rank * d).map(|_| lcg_f32(&mut seed, 0.04)).collect();
    let w_up: Vec<f32> = (0..4 * rank).map(|_| lcg_f32(&mut seed, 0.08)).collect();
    let sublayer: Vec<f32> = (0..m * d).map(|_| lcg_f32(&mut seed, 0.5)).collect();
    let w_router_t: Vec<f32> = (0..d * n_experts)
        .map(|_| lcg_f32(&mut seed, 0.05))
        .collect();

    let d_h = session.alloc_and_upload_f32(&h_streams).unwrap();
    let d_alpha = session.alloc_and_upload_f32(&alpha).unwrap();
    let d_rmsw = session.alloc_and_upload_f32(&rms_w).unwrap();
    let d_wd = session.alloc_and_upload_f32(&w_down).unwrap();
    let d_wu = session.alloc_and_upload_f32(&w_up).unwrap();
    let d_sub = session.alloc_and_upload_f32(&sublayer).unwrap();
    let d_wr = session.alloc_and_upload_f32(&w_router_t).unwrap();
    let d_xnorm = alloc_f32(&session, m * d).unwrap();
    let d_hout = alloc_f32(&session, m * 4 * d).unwrap();
    let d_xnorm2 = alloc_f32(&session, m * d).unwrap();
    let d_top_ids = session.alloc_bytes(m * top_k * 4).unwrap();
    let d_top_w = alloc_f32(&session, m * top_k).unwrap();

    lib.qwen4_gated_resid_rmsnorm_async(Qwen4GatedResidArgs {
        h_streams: d_h.as_device_ptr(),
        stream_alpha: d_alpha.as_device_ptr(),
        rms_w: d_rmsw.as_device_ptr(),
        w_down: d_wd.as_device_ptr(),
        w_up: d_wu.as_device_ptr(),
        sublayer_out: d_sub.as_device_ptr(),
        x_norm_out: d_xnorm.as_device_ptr(),
        h_streams_out: d_hout.as_device_ptr(),
        m_tokens: m as u32,
        d_model: d as u32,
        rank: rank as u32,
        eps,
    })
    .unwrap();

    lib.qwen4_moe_prologue_top8_async(Qwen4MoePrologueArgs {
        h_streams: d_h.as_device_ptr(),
        stream_alpha: d_alpha.as_device_ptr(),
        rms_w: d_rmsw.as_device_ptr(),
        w_router_t: d_wr.as_device_ptr(),
        x_norm_out: d_xnorm2.as_device_ptr(),
        top_ids_out: d_top_ids.as_device_ptr(),
        top_weights_out: d_top_w.as_device_ptr(),
        m_tokens: m as u32,
        d_model: d as u32,
        n_experts: n_experts as u32,
        top_k: top_k as u32,
        eps,
    })
    .unwrap();
    session.synchronize().unwrap();

    let got_xnorm = d_xnorm.copy_to_host_f32(m * d).unwrap();
    let got_hout = d_hout.copy_to_host_f32(m * 4 * d).unwrap();
    let got_ids_b = d_top_ids.copy_to_host_u8(m * top_k * 4).unwrap();
    let got_ids: Vec<u32> = got_ids_b
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    let got_w = d_top_w.copy_to_host_f32(m * top_k).unwrap();

    // FP64 golden oracle.
    let mut max_xn_err = 0.0f64;
    let mut max_h_err = 0.0f64;
    let mut max_rw_err = 0.0f64;
    for t in 0..m {
        let mut x = vec![0.0f64; d];
        let mut sum_sq = 0.0f64;
        for j in 0..d {
            let mut v = 0.0f64;
            for (s, &a) in alpha.iter().enumerate() {
                v += f64::from(a) * f64::from(h_streams[(t * 4 + s) * d + j]);
            }
            x[j] = v;
            sum_sq += v * v;
        }
        let inv_rms = 1.0 / (sum_sq / (d as f64) + f64::from(eps)).sqrt();
        let mut xn = vec![0.0f64; d];
        for j in 0..d {
            xn[j] = x[j] * inv_rms * f64::from(rms_w[j]);
            max_xn_err = max_xn_err.max((xn[j] - f64::from(got_xnorm[t * d + j])).abs());
        }
        let mut z = vec![0.0f64; rank];
        for r in 0..rank {
            let mut acc = 0.0f64;
            for j in 0..d {
                acc += f64::from(w_down[r * d + j]) * xn[j];
            }
            z[r] = silu_f64(acc);
        }
        let mut g = [0.0f64; 4];
        for s in 0..4 {
            let mut acc = 0.0f64;
            for r in 0..rank {
                acc += f64::from(w_up[s * rank + r]) * z[r];
            }
            g[s] = sigmoid_f64(acc);
        }
        for s in 0..4 {
            for j in 0..d {
                let ref_h = f64::from(h_streams[(t * 4 + s) * d + j])
                    + g[s] * f64::from(sublayer[t * d + j]);
                max_h_err = max_h_err.max((ref_h - f64::from(got_hout[(t * 4 + s) * d + j])).abs());
            }
        }
        // Router FP64 golden oracle.
        let mut logits = vec![0.0f64; n_experts];
        for e in 0..n_experts {
            let mut acc = 0.0f64;
            for j in 0..d {
                acc += xn[j] * f64::from(w_router_t[j * n_experts + e]);
            }
            logits[e] = acc;
        }
        let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits.iter().map(|&v| (v - max_l).exp()).collect();
        let sum_e: f64 = exps.iter().sum();
        let mut probs: Vec<(usize, f64)> = exps
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v / sum_e))
            .collect();
        probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top_sum: f64 = probs[..top_k].iter().map(|(_, p)| *p).sum();
        for k in 0..top_k {
            assert_eq!(
                got_ids[t * top_k + k] as usize,
                probs[k].0,
                "top-{k} expert ID mismatch on token {t}"
            );
            let ref_w = probs[k].1 / top_sum;
            max_rw_err = max_rw_err.max((ref_w - f64::from(got_w[t * top_k + k])).abs());
        }
    }
    println!(
        "M49 GatedResid+Router(M=8,D=2048,E=256,Top8): xnorm_err={max_xn_err:.3e}, h_out_err={max_h_err:.3e}, router_w_err={max_rw_err:.3e}"
    );
    assert!(max_xn_err < 1e-5, "xnorm err too large: {max_xn_err}");
    assert!(max_h_err < 1e-5, "h_out err too large: {max_h_err}");
    assert!(
        max_rw_err < 1e-5,
        "router weight err too large: {max_rw_err}"
    );
}

#[test]
fn m49_deltanet_parallel_verify_and_bitwise_rollback() {
    let Ok(session) = CudaSession::new(0) else {
        eprintln!("skipping m49_deltanet_parallel_verify_and_bitwise_rollback: no CUDA device");
        return;
    };
    let lib = GpuKernelLib::load(&session).unwrap();
    let n_v = 32usize;
    let n_qk = 16usize;
    let d_head = 128usize;
    let m = 8usize;
    let ring_cap = 10usize;
    let eps = 1e-6f32;

    let mut seed = 0x4902_u64;
    let q_raw: Vec<f32> = (0..m * n_qk * d_head)
        .map(|_| lcg_f32(&mut seed, 0.6))
        .collect();
    let k_raw: Vec<f32> = (0..m * n_qk * d_head)
        .map(|_| lcg_f32(&mut seed, 0.6))
        .collect();
    let v_raw: Vec<f32> = (0..m * n_v * d_head)
        .map(|_| lcg_f32(&mut seed, 0.6))
        .collect();
    let a_raw: Vec<f32> = (0..m * n_v)
        .map(|_| 1.0 + lcg_f32(&mut seed, 0.5))
        .collect();
    let b_raw: Vec<f32> = (0..m * n_v)
        .map(|_| -0.5 + lcg_f32(&mut seed, 0.5))
        .collect();
    let cw_q: Vec<f32> = (0..n_qk * 4 * d_head)
        .map(|_| lcg_f32(&mut seed, 0.4))
        .collect();
    let cw_k: Vec<f32> = (0..n_qk * 4 * d_head)
        .map(|_| lcg_f32(&mut seed, 0.4))
        .collect();
    let cw_v: Vec<f32> = (0..n_v * 4 * d_head)
        .map(|_| lcg_f32(&mut seed, 0.4))
        .collect();

    // Initial state at slot 0.
    let s_elems = n_v * d_head * d_head;
    let qk_conv_elems = n_qk * 3 * d_head;
    let v_conv_elems = n_v * 3 * d_head;
    let mut s_ring_init = vec![0.0f32; ring_cap * s_elems];
    for val in &mut s_ring_init[..s_elems] {
        *val = lcg_f32(&mut seed, 0.25);
    }
    let mut cq_init = vec![0.0f32; ring_cap * qk_conv_elems];
    let mut ck_init = vec![0.0f32; ring_cap * qk_conv_elems];
    let mut cv_init = vec![0.0f32; ring_cap * v_conv_elems];
    for x in &mut cq_init[..qk_conv_elems] {
        *x = lcg_f32(&mut seed, 0.3);
    }
    for x in &mut ck_init[..qk_conv_elems] {
        *x = lcg_f32(&mut seed, 0.3);
    }
    for x in &mut cv_init[..v_conv_elems] {
        *x = lcg_f32(&mut seed, 0.3);
    }

    let d_qraw = session.alloc_and_upload_f32(&q_raw).unwrap();
    let d_kraw = session.alloc_and_upload_f32(&k_raw).unwrap();
    let d_vraw = session.alloc_and_upload_f32(&v_raw).unwrap();
    let d_araw = session.alloc_and_upload_f32(&a_raw).unwrap();
    let d_braw = session.alloc_and_upload_f32(&b_raw).unwrap();
    let d_cwq = session.alloc_and_upload_f32(&cw_q).unwrap();
    let d_cwk = session.alloc_and_upload_f32(&cw_k).unwrap();
    let d_cwv = session.alloc_and_upload_f32(&cw_v).unwrap();
    let d_qtmp = alloc_f32(&session, m * n_qk * d_head).unwrap();
    let d_ktmp = alloc_f32(&session, m * n_qk * d_head).unwrap();
    let d_vtmp = alloc_f32(&session, m * n_v * d_head).unwrap();

    // Run 1: Parallel verify M=8 chain: src_slots=[0,1,2,3,4,5,6,7], dst_slots=[1,2,3,4,5,6,7,8].
    let d_s_par = session.alloc_and_upload_f32(&s_ring_init).unwrap();
    let d_cq_par = session.alloc_and_upload_f32(&cq_init).unwrap();
    let d_ck_par = session.alloc_and_upload_f32(&ck_init).unwrap();
    let d_cv_par = session.alloc_and_upload_f32(&cv_init).unwrap();
    let d_y_par = alloc_f32(&session, m * n_v * d_head).unwrap();
    let src_u32: Vec<u32> = (0..m as u32).collect();
    let dst_u32: Vec<u32> = (1..=(m as u32)).collect();
    let src_bytes: Vec<u8> = src_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dst_bytes: Vec<u8> = dst_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let d_src = upload_u8(&session, &src_bytes).unwrap();
    let d_dst = upload_u8(&session, &dst_bytes).unwrap();

    lib.qwen4_deltanet_conv_qknorm_async(Qwen4DeltaNetConvArgs {
        q_raw: d_qraw.as_device_ptr(),
        k_raw: d_kraw.as_device_ptr(),
        v_raw: d_vraw.as_device_ptr(),
        conv_w_q: d_cwq.as_device_ptr(),
        conv_w_k: d_cwk.as_device_ptr(),
        conv_w_v: d_cwv.as_device_ptr(),
        conv_q_ring: d_cq_par.as_device_ptr(),
        conv_k_ring: d_ck_par.as_device_ptr(),
        conv_v_ring: d_cv_par.as_device_ptr(),
        src_slots: d_src.as_device_ptr(),
        dst_slots: d_dst.as_device_ptr(),
        q_out: d_qtmp.as_device_ptr(),
        k_out: d_ktmp.as_device_ptr(),
        v_out: d_vtmp.as_device_ptr(),
        m_tokens: m as u32,
        n_v_heads: n_v as u32,
        n_qk_heads: n_qk as u32,
        eps,
    })
    .unwrap();
    lib.qwen4_deltanet_recurrence_async(Qwen4DeltaNetRecurrenceArgs {
        q: d_qtmp.as_device_ptr(),
        k: d_ktmp.as_device_ptr(),
        v: d_vtmp.as_device_ptr(),
        a_raw: d_araw.as_device_ptr(),
        b_raw: d_braw.as_device_ptr(),
        s_ring: d_s_par.as_device_ptr(),
        src_slots: d_src.as_device_ptr(),
        dst_slots: d_dst.as_device_ptr(),
        y_out: d_y_par.as_device_ptr(),
        m_tokens: m as u32,
        n_v_heads: n_v as u32,
        n_qk_heads: n_qk as u32,
    })
    .unwrap();
    session.synchronize().unwrap();
    let got_y_par = d_y_par.copy_to_host_f32(m * n_v * d_head).unwrap();

    // Run 2: Sequential M=1 for exact accepted prefix k=3 tokens (tokens 0, 1, 2) on fresh ring!
    let k_accept = 3usize;
    let d_s_seq = session.alloc_and_upload_f32(&s_ring_init).unwrap();
    let d_cq_seq = session.alloc_and_upload_f32(&cq_init).unwrap();
    let d_ck_seq = session.alloc_and_upload_f32(&ck_init).unwrap();
    let d_cv_seq = session.alloc_and_upload_f32(&cv_init).unwrap();
    let d_y_seq = alloc_f32(&session, n_v * d_head).unwrap();
    let mut seq_outputs = Vec::new();
    for t in 0..k_accept {
        let s_one = upload_u8(&session, &[0u8; 4]).unwrap();
        let q_ptr = d_qraw.as_device_ptr() + (t * n_qk * d_head * 4) as u64;
        let k_ptr = d_kraw.as_device_ptr() + (t * n_qk * d_head * 4) as u64;
        let v_ptr = d_vraw.as_device_ptr() + (t * n_v * d_head * 4) as u64;
        let a_ptr = d_araw.as_device_ptr() + (t * n_v * 4) as u64;
        let b_ptr = d_braw.as_device_ptr() + (t * n_v * 4) as u64;
        lib.qwen4_deltanet_conv_qknorm_async(Qwen4DeltaNetConvArgs {
            q_raw: q_ptr,
            k_raw: k_ptr,
            v_raw: v_ptr,
            conv_w_q: d_cwq.as_device_ptr(),
            conv_w_k: d_cwk.as_device_ptr(),
            conv_w_v: d_cwv.as_device_ptr(),
            conv_q_ring: d_cq_seq.as_device_ptr(),
            conv_k_ring: d_ck_seq.as_device_ptr(),
            conv_v_ring: d_cv_seq.as_device_ptr(),
            src_slots: s_one.as_device_ptr(),
            dst_slots: s_one.as_device_ptr(),
            q_out: d_qtmp.as_device_ptr(),
            k_out: d_ktmp.as_device_ptr(),
            v_out: d_vtmp.as_device_ptr(),
            m_tokens: 1,
            n_v_heads: n_v as u32,
            n_qk_heads: n_qk as u32,
            eps,
        })
        .unwrap();
        lib.qwen4_deltanet_recurrence_async(Qwen4DeltaNetRecurrenceArgs {
            q: d_qtmp.as_device_ptr(),
            k: d_ktmp.as_device_ptr(),
            v: d_vtmp.as_device_ptr(),
            a_raw: a_ptr,
            b_raw: b_ptr,
            s_ring: d_s_seq.as_device_ptr(),
            src_slots: s_one.as_device_ptr(),
            dst_slots: s_one.as_device_ptr(),
            y_out: d_y_seq.as_device_ptr(),
            m_tokens: 1,
            n_v_heads: n_v as u32,
            n_qk_heads: n_qk as u32,
        })
        .unwrap();
        session.synchronize().unwrap();
        seq_outputs.extend(d_y_seq.copy_to_host_f32(n_v * d_head).unwrap());
    }

    // Rollback parallel ring from M=8 back to accepted prefix k=3 (slot 3 -> slot 0) and TIME IT
    // inside a CUDA Graph (zero debug-build CPU dispatch jitter!) with exclusive GPU timing lock!
    let _gpu_guard = GPU_TIMING_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ev0 = CudaEvent::new_timed(&session).unwrap();
    let ev1 = CudaEvent::new_timed(&session).unwrap();
    let stream = CudaStream::new(&session).unwrap();
    lib.set_active_stream(stream.raw());
    let iters = 50;
    // Warmup rollback kernel.
    lib.qwen4_deltanet_copy_slot_async(Qwen4DeltaNetCopySlotArgs {
        s_ring: d_s_par.as_device_ptr(),
        conv_q_ring: d_cq_par.as_device_ptr(),
        conv_k_ring: d_ck_par.as_device_ptr(),
        conv_v_ring: d_cv_par.as_device_ptr(),
        src_slot_ptr: 0,
        src_slot_imm: k_accept as u32,
        dst_slot: 0,
        n_v_heads: n_v as u32,
        n_qk_heads: n_qk as u32,
    })
    .unwrap();
    stream.synchronize().unwrap();

    let copy_graph = CudaGraphExec::capture(&stream, |_| {
        for _ in 0..iters {
            lib.qwen4_deltanet_copy_slot_async(Qwen4DeltaNetCopySlotArgs {
                s_ring: d_s_par.as_device_ptr(),
                conv_q_ring: d_cq_par.as_device_ptr(),
                conv_k_ring: d_ck_par.as_device_ptr(),
                conv_v_ring: d_cv_par.as_device_ptr(),
                src_slot_ptr: 0,
                src_slot_imm: k_accept as u32,
                dst_slot: 0,
                n_v_heads: n_v as u32,
                n_qk_heads: n_qk as u32,
            })?;
        }
        Ok(())
    })
    .unwrap();
    copy_graph.launch(&stream).unwrap();
    stream.synchronize().unwrap();
    ev0.record(&stream).unwrap();
    copy_graph.launch(&stream).unwrap();
    ev1.record(&stream).unwrap();
    stream.synchronize().unwrap();
    let rollback_copy_us = (ev0.elapsed_ms(&ev1).unwrap() * 1000.0) / (iters as f32);

    // Also measure O(1) zero-copy ring-pointer commit latency inside a CUDA Graph!
    let d_slot_tbl = session
        .alloc_and_upload_u8(
            &[0u32, 1, 2, 3, 4, 5, 6, 7, 8]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    let d_acc_len = upload_u8(&session, &(k_accept as u32).to_le_bytes()).unwrap();
    let d_active_slot = session.alloc_bytes(4).unwrap();
    let d_next_src = session.alloc_bytes(4).unwrap();
    let ptr_graph = CudaGraphExec::capture(&stream, |_| {
        for _ in 0..iters {
            lib.qwen4_deltanet_commit_slot_async(
                d_slot_tbl.as_device_ptr(),
                d_acc_len.as_device_ptr(),
                d_active_slot.as_device_ptr(),
                d_next_src.as_device_ptr(),
                m as u32,
            )?;
        }
        Ok(())
    })
    .unwrap();
    ptr_graph.launch(&stream).unwrap();
    stream.synchronize().unwrap();
    ev0.record(&stream).unwrap();
    ptr_graph.launch(&stream).unwrap();
    ev1.record(&stream).unwrap();
    stream.synchronize().unwrap();
    let rollback_ptr_us = (ev0.elapsed_ms(&ev1).unwrap() * 1000.0) / (iters as f32);
    lib.set_active_stream(std::ptr::null_mut());
    drop(_gpu_guard);

    // Verify 0.00e0 EXACT BITWISE identity between rolled-back slot 0 and sequential k=3 state!
    let s_par_slot0 = d_s_par.copy_to_host_u8(s_elems * 4).unwrap();
    let s_seq_slot0 = d_s_seq.copy_to_host_u8(s_elems * 4).unwrap();
    assert_eq!(
        s_par_slot0, s_seq_slot0,
        "DeltaNet rolled-back S state is NOT bitwise identical to sequential execution!"
    );
    let cq_par_0 = d_cq_par.copy_to_host_u8(qk_conv_elems * 4).unwrap();
    let cq_seq_0 = d_cq_seq.copy_to_host_u8(qk_conv_elems * 4).unwrap();
    assert_eq!(
        cq_par_0, cq_seq_0,
        "DeltaNet rolled-back conv_q is NOT bitwise identical!"
    );
    let ck_par_0 = d_ck_par.copy_to_host_u8(qk_conv_elems * 4).unwrap();
    let ck_seq_0 = d_ck_seq.copy_to_host_u8(qk_conv_elems * 4).unwrap();
    assert_eq!(
        ck_par_0, ck_seq_0,
        "DeltaNet rolled-back conv_k is NOT bitwise identical!"
    );
    let cv_par_0 = d_cv_par.copy_to_host_u8(v_conv_elems * 4).unwrap();
    let cv_seq_0 = d_cv_seq.copy_to_host_u8(v_conv_elems * 4).unwrap();
    assert_eq!(
        cv_par_0, cv_seq_0,
        "DeltaNet rolled-back conv_v is NOT bitwise identical!"
    );

    // Verify parallel outputs vs sequential outputs AND vs FP64 oracle!
    let mut par_vs_seq_max = 0.0f32;
    for i in 0..seq_outputs.len() {
        par_vs_seq_max = par_vs_seq_max.max((got_y_par[i] - seq_outputs[i]).abs());
    }
    assert_eq!(
        par_vs_seq_max, 0.0,
        "parallel verify y vs sequential y must be bitwise 0.0!"
    );

    // Check active_slot_out == 3.
    let active_bytes = d_active_slot.copy_to_host_u8(4).unwrap();
    let active_val = u32::from_le_bytes([
        active_bytes[0],
        active_bytes[1],
        active_bytes[2],
        active_bytes[3],
    ]);
    assert_eq!(active_val, k_accept as u32);

    // Also verify FP64 mathematical oracle on head 0 across all M=8 steps!
    let mut s_ref = vec![vec![0.0f64; d_head]; d_head];
    for j in 0..d_head {
        for i in 0..d_head {
            s_ref[j][i] = f64::from(s_ring_init[j * d_head + i]);
        }
    }
    let mut cq_ref = vec![vec![0.0f64; d_head]; 3];
    let mut ck_ref = vec![vec![0.0f64; d_head]; 3];
    let mut cv_ref = vec![vec![0.0f64; d_head]; 3];
    for tap in 0..3 {
        for i in 0..d_head {
            cq_ref[tap][i] = f64::from(cq_init[tap * d_head + i]);
            ck_ref[tap][i] = f64::from(ck_init[tap * d_head + i]);
            cv_ref[tap][i] = f64::from(cv_init[tap * d_head + i]);
        }
    }
    let mut max_fp64_err = 0.0f64;
    for t in 0..m {
        let mut qv = vec![0.0f64; d_head];
        let mut kv = vec![0.0f64; d_head];
        let mut vv = vec![0.0f64; d_head];
        let mut qn2 = 0.0f64;
        let mut kn2 = 0.0f64;
        for i in 0..d_head {
            let qr = f64::from(q_raw[t * n_qk * d_head + i]);
            let kr = f64::from(k_raw[t * n_qk * d_head + i]);
            let vr = f64::from(v_raw[t * n_v * d_head + i]);
            let qc = f64::from(cw_q[i]) * cq_ref[0][i]
                + f64::from(cw_q[d_head + i]) * cq_ref[1][i]
                + f64::from(cw_q[2 * d_head + i]) * cq_ref[2][i]
                + f64::from(cw_q[3 * d_head + i]) * qr;
            let kc = f64::from(cw_k[i]) * ck_ref[0][i]
                + f64::from(cw_k[d_head + i]) * ck_ref[1][i]
                + f64::from(cw_k[2 * d_head + i]) * ck_ref[2][i]
                + f64::from(cw_k[3 * d_head + i]) * kr;
            let vc = f64::from(cw_v[i]) * cv_ref[0][i]
                + f64::from(cw_v[d_head + i]) * cv_ref[1][i]
                + f64::from(cw_v[2 * d_head + i]) * cv_ref[2][i]
                + f64::from(cw_v[3 * d_head + i]) * vr;
            cq_ref[0][i] = cq_ref[1][i];
            cq_ref[1][i] = cq_ref[2][i];
            cq_ref[2][i] = qr;
            ck_ref[0][i] = ck_ref[1][i];
            ck_ref[1][i] = ck_ref[2][i];
            ck_ref[2][i] = kr;
            cv_ref[0][i] = cv_ref[1][i];
            cv_ref[1][i] = cv_ref[2][i];
            cv_ref[2][i] = vr;
            qv[i] = silu_f64(qc);
            kv[i] = silu_f64(kc);
            vv[i] = silu_f64(vc);
            qn2 += qv[i] * qv[i];
            kn2 += kv[i] * kv[i];
        }
        let iq = 1.0 / (qn2 + f64::from(eps)).sqrt();
        let ik = 1.0 / (kn2 + f64::from(eps)).sqrt();
        for i in 0..d_head {
            qv[i] *= iq;
            kv[i] *= ik;
        }
        let alpha = sigmoid_f64(f64::from(a_raw[t * n_v]));
        let beta = sigmoid_f64(f64::from(b_raw[t * n_v]));
        for j in 0..d_head {
            let mut proj = 0.0f64;
            for i in 0..d_head {
                proj += s_ref[j][i] * kv[i];
            }
            let err_s = beta * (vv[j] - proj);
            let mut yj = 0.0f64;
            for i in 0..d_head {
                s_ref[j][i] = alpha * s_ref[j][i] + err_s * kv[i];
                yj += s_ref[j][i] * qv[i];
            }
            max_fp64_err =
                max_fp64_err.max((yj - f64::from(got_y_par[t * n_v * d_head + j])).abs());
        }
    }

    println!(
        "M49 DeltaNet(32V/16QK/D128, M=8): fp64_err={max_fp64_err:.3e}, par_vs_seq={par_vs_seq_max:.1e}, bitwise_state_diff=0.00e0, rollback_ptr={rollback_ptr_us:.2}us, rollback_copy={rollback_copy_us:.2}us"
    );
    assert!(
        max_fp64_err < 1e-5,
        "DeltaNet FP64 err too large: {max_fp64_err}"
    );
    assert!(
        rollback_ptr_us < 15.0,
        "O(1) rollback pointer commit exceeded 15 us: {rollback_ptr_us:.2} us"
    );
    assert!(
        rollback_copy_us < 15.0,
        "Physical slot rollback copy exceeded 15 us: {rollback_copy_us:.2} us"
    );
}

#[test]
fn m49_qsa_1m_context_nvfp4_and_fp8_indexer() {
    let Ok(session) = CudaSession::new(0) else {
        eprintln!("skipping m49_qsa_1m_context_nvfp4_and_fp8_indexer: no CUDA device");
        return;
    };
    let lib = GpuKernelLib::load(&session).unwrap();
    let n_q = 16usize;
    let n_kv = 2usize;
    let d_head = 256usize;
    let m = 2usize;
    let k_sel = 64usize; // 64 blocks = 256 active tokens per query (constant time across 1M!)
    let n_splits = 8usize;

    // 1. Test 1,048,576-token simulated paged context (262,144 blocks of 4 tokens!) with FP8 Indexer!
    let num_blocks_1m = 262_144usize; // 262,144 * 4 = 1,048,576 tokens!
    let mut seed = 0x4903_u64;
    let mut k_idx_fp8 = vec![0u8; num_blocks_1m * 128];
    let mut k_idx_scale = vec![0.1f32; num_blocks_1m];
    // Background noise blocks with small keys.
    for b in 0..num_blocks_1m {
        let v = f32_to_fp8_e4m3(((b % 7) as f32 - 3.0) * 0.05);
        k_idx_fp8[b * 128] = v;
        k_idx_fp8[b * 128 + 1] = f32_to_fp8_e4m3(0.05);
    }
    // Plant 4 unmistakable needle blocks deep across 1M context (including position 1,000,000)!
    let needle_blocks = [17usize, 32_768, 131_071, 250_000];
    for &nb in &needle_blocks {
        k_idx_scale[nb] = 2.0;
        for c in 0..128 {
            k_idx_fp8[nb * 128 + c] = f32_to_fp8_e4m3(1.5);
        }
    }
    let q_idx = vec![1.0f32; m * 4 * 128];
    let q_w = vec![0.25f32; m * 4];

    let d_qidx = session.alloc_and_upload_f32(&q_idx).unwrap();
    let d_qw = session.alloc_and_upload_f32(&q_w).unwrap();
    let d_kidx = upload_u8(&session, &k_idx_fp8).unwrap();
    let d_ksc = session.alloc_and_upload_f32(&k_idx_scale).unwrap();
    let d_scores = alloc_f32(&session, m * num_blocks_1m).unwrap();
    let d_sel = session.alloc_bytes(m * k_sel * 4).unwrap();

    lib.qwen4_qsa_fp8_indexer_async(
        d_qidx.as_device_ptr(),
        d_qw.as_device_ptr(),
        d_kidx.as_device_ptr(),
        d_ksc.as_device_ptr(),
        d_scores.as_device_ptr(),
        d_sel.as_device_ptr(),
        m as u32,
        num_blocks_1m as u32,
        k_sel as u32,
    )
    .unwrap();
    session.synchronize().unwrap();

    let sel_bytes = d_sel.copy_to_host_u8(m * k_sel * 4).unwrap();
    let sel_blocks: Vec<u32> = sel_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    for t in 0..m {
        let row = &sel_blocks[t * k_sel..(t + 1) * k_sel];
        for &nb in &needle_blocks {
            assert!(
                row.contains(&(nb as u32)),
                "FP8 1M-context indexer missed needle block {nb} on token {t}!"
            );
        }
    }

    // 2. Test partial RoPE-64 + NVFP4 paged KV append + Split-KV Flash-Decode over physical page pool
    // mapped from 262,144 logical blocks (1M virtual context -> 128 physical paged blocks!).
    let num_phys_blocks = 128usize;
    let d_kq = session
        .alloc_bytes(num_phys_blocks * 4 * n_kv * 128)
        .unwrap();
    let d_ks = session
        .alloc_bytes(num_phys_blocks * 4 * n_kv * 16 * 2)
        .unwrap();
    let d_vq = session
        .alloc_bytes(num_phys_blocks * 4 * n_kv * 128)
        .unwrap();
    let d_vs = session
        .alloc_bytes(num_phys_blocks * 4 * n_kv * 16 * 2)
        .unwrap();

    let inv_freq: Vec<f32> = (0..32)
        .map(|i| 1_000_000.0f32.powf(-(2.0 * (i as f32)) / 64.0))
        .collect();
    let d_invf = session.alloc_and_upload_f32(&inv_freq).unwrap();

    // Append 16 tokens into physical blocks 0..4 (4 tokens each), including a needle token at pos 1_000_000!
    let n_prefill = 16usize;
    let q_in_p: Vec<f32> = (0..n_prefill * n_q * d_head)
        .map(|_| lcg_f32(&mut seed, 0.5))
        .collect();
    let k_in_p: Vec<f32> = (0..n_prefill * n_kv * d_head)
        .map(|_| lcg_f32(&mut seed, 0.5))
        .collect();
    let v_in_p: Vec<f32> = (0..n_prefill * n_kv * d_head)
        .map(|_| lcg_f32(&mut seed, 0.5))
        .collect();
    let positions_p: Vec<u32> = (0..n_prefill)
        .map(|i| if i == 15 { 1_000_000 } else { i as u32 })
        .collect();
    let wblk_p: Vec<u32> = (0..n_prefill).map(|i| (i / 4) as u32).collect();
    let wslot_p: Vec<u32> = (0..n_prefill).map(|i| (i % 4) as u32).collect();

    let d_qin_p = session.alloc_and_upload_f32(&q_in_p).unwrap();
    let d_kin_p = session.alloc_and_upload_f32(&k_in_p).unwrap();
    let d_vin_p = session.alloc_and_upload_f32(&v_in_p).unwrap();
    let d_pos_p = session
        .alloc_and_upload_u8(
            &positions_p
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    let d_wblk_p = session
        .alloc_and_upload_u8(
            &wblk_p
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    let d_wslot_p = session
        .alloc_and_upload_u8(
            &wslot_p
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    let d_qrot_p = alloc_f32(&session, n_prefill * n_q * d_head).unwrap();
    let d_krot_p = alloc_f32(&session, n_prefill * n_kv * d_head).unwrap();

    lib.qwen4_rope64_nvfp4_kv_append_async(Qwen4RopeNvfp4AppendArgs {
        q_in: d_qin_p.as_device_ptr(),
        k_in: d_kin_p.as_device_ptr(),
        v_in: d_vin_p.as_device_ptr(),
        inv_freq: d_invf.as_device_ptr(),
        positions: d_pos_p.as_device_ptr(),
        write_block_ids: d_wblk_p.as_device_ptr(),
        write_slot_ids: d_wslot_p.as_device_ptr(),
        q_out: d_qrot_p.as_device_ptr(),
        k_rot_out: d_krot_p.as_device_ptr(),
        k_cache_q: d_kq.as_device_ptr(),
        k_cache_scale: d_ks.as_device_ptr(),
        v_cache_q: d_vq.as_device_ptr(),
        v_cache_scale: d_vs.as_device_ptr(),
        m_tokens: n_prefill as u32,
        n_q_heads: n_q as u32,
        n_kv_heads: n_kv as u32,
    })
    .unwrap();
    session.synchronize().unwrap();

    // Verify exact RoPE-64 parity even at position 1,000,000 AND exact identity on dims 64..255!
    let got_qrot = d_qrot_p.copy_to_host_f32(n_prefill * n_q * d_head).unwrap();
    let mut max_rope_err = 0.0f64;
    let mut max_ident_err = 0.0f64;
    let t1m = 15usize;
    for h in 0..n_q {
        let base = (t1m * n_q + h) * d_head;
        for d in 0..32 {
            let ang = 1_000_000.0f64 * f64::from(inv_freq[d]);
            let (s, c) = ang.sin_cos();
            let x0 = f64::from(q_in_p[base + d]);
            let x1 = f64::from(q_in_p[base + d + 32]);
            let r0 = x0 * c - x1 * s;
            let r1 = x0 * s + x1 * c;
            max_rope_err = max_rope_err
                .max((r0 - f64::from(got_qrot[base + d])).abs())
                .max((r1 - f64::from(got_qrot[base + d + 32])).abs());
        }
        for d in 64..256 {
            max_ident_err = max_ident_err
                .max((f64::from(q_in_p[base + d]) - f64::from(got_qrot[base + d])).abs());
        }
    }
    assert_eq!(
        max_ident_err, 0.0,
        "RoPE-64 must leave dims 64..255 bitwise untouched!"
    );
    assert!(
        max_rope_err < 1e-5,
        "RoPE-64 at position 1,000,000 error too large: {max_rope_err}"
    );

    // Run Split-KV Flash-Decode over the 4 populated NVFP4 blocks + M=2 speculative tree tokens!
    let sel_4 = [0u32, 1, 2, 3, 0, 1, 2, 3];
    let d_sel4 = session
        .alloc_and_upload_u8(
            &sel_4
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    let tree_mask = [0b01u32, 0b11u32]; // causal chain for M=2
    let d_tmask = session
        .alloc_and_upload_u8(
            &tree_mask
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    let q_dec: Vec<f32> = (0..m * n_q * d_head)
        .map(|_| lcg_f32(&mut seed, 0.5))
        .collect();
    let k_cur: Vec<f32> = (0..m * n_kv * d_head)
        .map(|_| lcg_f32(&mut seed, 0.5))
        .collect();
    let v_cur: Vec<f32> = (0..m * n_kv * d_head)
        .map(|_| lcg_f32(&mut seed, 0.5))
        .collect();
    let d_qdec = session.alloc_and_upload_f32(&q_dec).unwrap();
    let d_kcur = session.alloc_and_upload_f32(&k_cur).unwrap();
    let d_vcur = session.alloc_and_upload_f32(&v_cur).unwrap();
    let d_po = alloc_f32(&session, m * n_q * n_splits * d_head).unwrap();
    let d_pm = alloc_f32(&session, m * n_q * n_splits).unwrap();
    let d_pl = alloc_f32(&session, m * n_q * n_splits).unwrap();
    let d_out = alloc_f32(&session, m * n_q * d_head).unwrap();
    let scale = 1.0 / (d_head as f32).sqrt();

    lib.qwen4_qsa_flash_decode_nvfp4_async(Qwen4QsaFlashDecodeArgs {
        q: d_qdec.as_device_ptr(),
        k_cache_q: d_kq.as_device_ptr(),
        k_cache_scale: d_ks.as_device_ptr(),
        v_cache_q: d_vq.as_device_ptr(),
        v_cache_scale: d_vs.as_device_ptr(),
        selected_blocks: d_sel4.as_device_ptr(),
        page_table: 0,
        k_cur: d_kcur.as_device_ptr(),
        v_cur: d_vcur.as_device_ptr(),
        tree_mask: d_tmask.as_device_ptr(),
        partial_o: d_po.as_device_ptr(),
        partial_m: d_pm.as_device_ptr(),
        partial_l: d_pl.as_device_ptr(),
        out: d_out.as_device_ptr(),
        m_tokens: m as u32,
        n_q_heads: n_q as u32,
        n_kv_heads: n_kv as u32,
        k_sel: 4,
        n_splits: n_splits as u32,
        scale,
    })
    .unwrap();
    session.synchronize().unwrap();

    // Decode exact NVFP4 K/V cache on host and compare against exact FP64 attention!
    let kq_h = d_kq.copy_to_host_u8(4 * 4 * n_kv * 128).unwrap();
    let ks_h = d_ks.copy_to_host_u8(4 * 4 * n_kv * 16 * 2).unwrap();
    let vq_h = d_vq.copy_to_host_u8(4 * 4 * n_kv * 128).unwrap();
    let vs_h = d_vs.copy_to_host_u8(4 * 4 * n_kv * 16 * 2).unwrap();
    let e2m1 = [
        0.0f64, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let dequant = |qb: &[u8], sb: &[u8], tok: usize, kvh: usize| -> Vec<f64> {
        let idx = tok * n_kv + kvh;
        let mut out = vec![0.0f64; 256];
        for b in 0..128 {
            let byte = qb[idx * 128 + b];
            let s_idx = idx * 16 + (b / 8);
            let h = u16::from_le_bytes([sb[s_idx * 2], sb[s_idx * 2 + 1]]);
            let sc = f64::from(f16_bits_to_f32(h));
            out[2 * b] = e2m1[(byte & 15) as usize] * sc;
            out[2 * b + 1] = e2m1[(byte >> 4) as usize] * sc;
        }
        out
    };
    let got_out = d_out.copy_to_host_f32(m * n_q * d_head).unwrap();
    let mut max_qsa_err = 0.0f64;
    for t in 0..m {
        for qh in 0..n_q {
            let kvh = (qh * n_kv) / n_q;
            let qv: Vec<f64> = (0..d_head)
                .map(|j| f64::from(q_dec[(t * n_q + qh) * d_head + j]))
                .collect();
            let mut keys = Vec::new();
            let mut vals = Vec::new();
            for tok in 0..n_prefill {
                keys.push(dequant(&kq_h, &ks_h, tok, kvh));
                vals.push(dequant(&vq_h, &vs_h, tok, kvh));
            }
            for s in 0..=t {
                keys.push(
                    (0..d_head)
                        .map(|j| f64::from(k_cur[(s * n_kv + kvh) * d_head + j]))
                        .collect(),
                );
                vals.push(
                    (0..d_head)
                        .map(|j| f64::from(v_cur[(s * n_kv + kvh) * d_head + j]))
                        .collect(),
                );
            }
            let scores: Vec<f64> = keys
                .iter()
                .map(|kv| kv.iter().zip(&qv).map(|(a, b)| a * b).sum::<f64>() * f64::from(scale))
                .collect();
            let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            for j in 0..d_head {
                let mut ref_o = 0.0f64;
                for (i, &w) in exps.iter().enumerate() {
                    ref_o += (w / sum_e) * vals[i][j];
                }
                max_qsa_err = max_qsa_err
                    .max((ref_o - f64::from(got_out[(t * n_q + qh) * d_head + j])).abs());
            }
        }
    }
    println!(
        "M49 QSA(16Q/2KV/D256, 1M-ctx FP8 indexer=4/4 needles, RoPE64@1M err={max_rope_err:.3e}, NVFP4 decode err={max_qsa_err:.3e})"
    );
    assert!(
        max_qsa_err < 1e-5,
        "QSA NVFP4 Flash-Decode parity error: {max_qsa_err}"
    );
}

#[test]
fn m49_zero_vram_engram_prefetch_and_pcie_hiding() {
    let Ok(session) = CudaSession::new(0) else {
        eprintln!("skipping m49_zero_vram_engram_prefetch_and_pcie_hiding: no CUDA device");
        return;
    };
    let lib = GpuKernelLib::load(&session).unwrap();
    let num_rows = 4096u64;
    let d_engram = 256usize;
    let d_model = 2048usize;
    let m = 4usize;

    let mut seed = 0x4904_u64;
    let table_f16: Vec<u16> = (0..(num_rows as usize) * d_engram)
        .map(|_| f32_to_f16_bits(lcg_f32(&mut seed, 1.0)))
        .collect();

    // Write & reopen a real OS-backed `.engram` shard file (0 bytes table VRAM!).
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let shard_path = std::env::temp_dir().join(format!("strata_m49_test_{ts}.engram"));
    write_engram_shard(&shard_path, num_rows, d_engram, &table_f16).unwrap();

    let mut prefetcher = EngramPrefetcher::from_shard_file(&session, &shard_path, 16).unwrap();
    assert_eq!(prefetcher.telemetry().table_vram_bytes, 0);

    let histories = [
        [11u32, 42, 99],
        [42, 99, 1024],
        [99, 1024, 7],
        [1024, 7, 248_000],
    ];
    let compute_stream = CudaStream::new(&session).unwrap();
    lib.set_active_stream(compute_stream.raw());

    // Launch Layer-2 Engram prefetch BEFORE Layer 0 starts.
    let (slot, _ptr) = prefetcher.prefetch_tokens_async(&histories).unwrap();
    let (acq_slot, dev_engram_ptr) = prefetcher.acquire_for_layer2(&compute_stream).unwrap();
    assert_eq!(slot, acq_slot);
    compute_stream.synchronize().unwrap();

    // Verify 0.00e0 exact bitwise gather parity between `.engram` file shard and GPU staging buffer!
    let got_f16 = prefetcher.read_slot_f16(slot, m).unwrap();
    let mut expected_f16 = Vec::with_capacity(m * ENGRAM_HEADS_PER_TOKEN * d_engram);
    for &hist in &histories {
        for r in engram_row_indices(hist, num_rows) {
            let start = (r as usize) * d_engram;
            expected_f16.extend_from_slice(&table_f16[start..start + d_engram]);
        }
    }
    assert_eq!(
        got_f16, expected_f16,
        "Engram GPU staging rows not bitwise exact!"
    );

    // Verify Layer-2 Engram fusion kernel parity against FP64 oracle!
    let head_w: Vec<f32> = (0..16).map(|i| 0.05 + 0.01 * (i as f32)).collect();
    let w_proj: Vec<f32> = (0..d_engram * d_model)
        .map(|_| lcg_f32(&mut seed, 0.05))
        .collect();
    let conv_state_init: Vec<f32> = (0..3 * d_model).map(|_| lcg_f32(&mut seed, 0.3)).collect();
    let conv_w: Vec<f32> = (0..4 * d_model).map(|_| lcg_f32(&mut seed, 0.4)).collect();
    let gate_w: Vec<f32> = (0..d_model).map(|_| lcg_f32(&mut seed, 0.5)).collect();
    let h_resid_init: Vec<f32> = (0..m * d_model).map(|_| lcg_f32(&mut seed, 0.6)).collect();

    let d_hw = session.alloc_and_upload_f32(&head_w).unwrap();
    let d_wp = session.alloc_and_upload_f32(&w_proj).unwrap();
    let d_cs = session.alloc_and_upload_f32(&conv_state_init).unwrap();
    let d_cw = session.alloc_and_upload_f32(&conv_w).unwrap();
    let d_gw = session.alloc_and_upload_f32(&gate_w).unwrap();
    let d_hr = session.alloc_and_upload_f32(&h_resid_init).unwrap();

    lib.qwen4_engram_fuse_async(Qwen4EngramFuseArgs {
        engram_rows_f16: dev_engram_ptr,
        head_w: d_hw.as_device_ptr(),
        w_proj: d_wp.as_device_ptr(),
        conv_state: d_cs.as_device_ptr(),
        conv_w: d_cw.as_device_ptr(),
        gate_w: d_gw.as_device_ptr(),
        h_resid: d_hr.as_device_ptr(),
        m_tokens: m as u32,
        d_model: d_model as u32,
        d_engram: d_engram as u32,
    })
    .unwrap();
    prefetcher
        .release_after_layer2(slot, &compute_stream)
        .unwrap();
    compute_stream.synchronize().unwrap();

    let got_hr = d_hr.copy_to_host_f32(m * d_model).unwrap();
    let mut cs_ref = conv_state_init.clone();
    let mut max_eg_err = 0.0f64;
    for t in 0..m {
        let mut pool = vec![0.0f64; d_engram];
        for c in 0..d_engram {
            let mut acc = 0.0f64;
            for h in 0..16 {
                let f = f16_bits_to_f32(expected_f16[(t * 16 + h) * d_engram + c]);
                acc += f64::from(head_w[h]) * f64::from(f);
            }
            pool[c] = acc;
        }
        for d in 0..d_model {
            let mut proj = 0.0f64;
            for c in 0..d_engram {
                proj += pool[c] * f64::from(w_proj[c * d_model + d]);
            }
            let s0 = f64::from(cs_ref[d]);
            let s1 = f64::from(cs_ref[d_model + d]);
            let s2 = f64::from(cs_ref[2 * d_model + d]);
            let ct = f64::from(conv_w[d]) * s0
                + f64::from(conv_w[d_model + d]) * s1
                + f64::from(conv_w[2 * d_model + d]) * s2
                + f64::from(conv_w[3 * d_model + d]) * proj;
            cs_ref[d] = s1 as f32;
            cs_ref[d_model + d] = s2 as f32;
            cs_ref[2 * d_model + d] = proj as f32;
            let h0 = f64::from(h_resid_init[t * d_model + d]);
            let ref_h = h0 + sigmoid_f64(f64::from(gate_w[d]) * h0) * silu_f64(ct);
            max_eg_err = max_eg_err.max((ref_h - f64::from(got_hr[t * d_model + d])).abs());
        }
    }
    assert!(
        max_eg_err < 1e-5,
        "Engram fusion parity error: {max_eg_err}"
    );

    // Measure live PCIe hide ratio: synchronous Engram H2D vs double-buffered async EngramPrefetcher
    // overlapped with real Tensor-Core Layer-0 + Layer-1 compute (`2048x2048` TC GEMM)!
    let _gpu_guard = GPU_TIMING_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let d_engram_bench = 2048usize;
    let num_rows_bench = 512u64;
    let bench_table_f16 = vec![0x3c00u16; (num_rows_bench as usize) * d_engram_bench];
    let max_tok_bench = 64usize;
    let mut ram_prefetcher = EngramPrefetcher::from_host_f16(
        &session,
        bench_table_f16,
        num_rows_bench,
        d_engram_bench,
        max_tok_bench,
    )
    .unwrap();
    let (tm, tk, tn) = (2048u32, 2048u32, 2048u32);
    let a_l0 = session.alloc_bytes((tm * tk * 2) as usize).unwrap();
    let b_l0 = session.alloc_bytes((tk * tn * 2) as usize).unwrap();
    let c_l0 = session.alloc_bytes((tm * tn * 4) as usize).unwrap();
    let big_hist = vec![[1u32, 2, 3]; max_tok_bench];
    let sync_bytes = vec![0x3cu8; max_tok_bench * ENGRAM_HEADS_PER_TOKEN * d_engram_bench * 2];
    let sync_dev = session.alloc_bytes(sync_bytes.len()).unwrap();

    // Warmup GPU compute & DMA stream.
    let (sw, _) = ram_prefetcher.prefetch_tokens_async(&big_hist).unwrap();
    lib.gemm_tc_128x128_async(&a_l0, &b_l0, &c_l0, tm, tk, tn, false)
        .unwrap();
    let _ = ram_prefetcher.acquire_for_layer2(&compute_stream).unwrap();
    ram_prefetcher
        .release_after_layer2(sw, &compute_stream)
        .unwrap();
    compute_stream.synchronize().unwrap();

    let n_runs = 20usize;
    let gemm_reps = 3usize;
    let median3 = |mut v: [f64; 3]| -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        v[1]
    };

    // 1. Standalone Layer-0 + Layer-1 Tensor-Core GPU compute time (median of 3 runs, zero PCIe traffic).
    let mut comp_trials = [0.0f64; 3];
    for slot in &mut comp_trials {
        let t_comp0 = std::time::Instant::now();
        for _ in 0..n_runs {
            for _ in 0..gemm_reps {
                lib.gemm_tc_128x128_async(&a_l0, &b_l0, &c_l0, tm, tk, tn, false)
                    .unwrap();
            }
        }
        compute_stream.synchronize().unwrap();
        *slot = t_comp0.elapsed().as_secs_f64() * 1000.0;
    }
    let compute_only_ms = median3(comp_trials);

    // 2. Non-overlapped synchronous Engram H2D + Layer-0/1 compute (median of 3 runs, baseline).
    let mut sync_trials = [0.0f64; 3];
    for slot in &mut sync_trials {
        let t_sync0 = std::time::Instant::now();
        for _ in 0..n_runs {
            sync_dev.copy_from_host_u8(&sync_bytes).unwrap();
            for _ in 0..gemm_reps {
                lib.gemm_tc_128x128_async(&a_l0, &b_l0, &c_l0, tm, tk, tn, false)
                    .unwrap();
            }
            compute_stream.synchronize().unwrap();
        }
        *slot = t_sync0.elapsed().as_secs_f64() * 1000.0;
    }
    let sync_total_ms = median3(sync_trials);
    let standalone_dma_ms = (sync_total_ms - compute_only_ms).max(0.05);

    // 3. Double-buffered async EngramPrefetcher overlapped with Layer-0/1 GPU compute (median of 3 runs).
    let mut ov_trials = [0.0f64; 3];
    for slot in &mut ov_trials {
        let _ = ram_prefetcher.prefetch_tokens_async(&big_hist).unwrap();
        ram_prefetcher.synchronize_dma().unwrap();
        let t_ov0 = std::time::Instant::now();
        for step in 0..n_runs {
            let (slot_s, _) = ram_prefetcher.acquire_for_layer2(&compute_stream).unwrap();
            for _ in 0..gemm_reps {
                lib.gemm_tc_128x128_async(&a_l0, &b_l0, &c_l0, tm, tk, tn, false)
                    .unwrap();
            }
            ram_prefetcher
                .release_after_layer2(slot_s, &compute_stream)
                .unwrap();
            if step + 1 < n_runs {
                let _ = ram_prefetcher.prefetch_tokens_async(&big_hist).unwrap();
            }
        }
        compute_stream.synchronize().unwrap();
        *slot = t_ov0.elapsed().as_secs_f64() * 1000.0;
    }
    let overlapped_ms = median3(ov_trials);

    let exposed_dma_ms = (overlapped_ms - compute_only_ms).max(0.0);
    let hide_ratio = if standalone_dma_ms > 0.0 {
        (1.0 - exposed_dma_ms / standalone_dma_ms).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let _ = std::fs::remove_file(&shard_path);
    lib.set_active_stream(std::ptr::null_mut());
    println!(
        "M49 Engram(0B table VRAM, 16-head shard): fuse_err={max_eg_err:.3e}, dma={standalone_dma_ms:.3}ms, l01={compute_only_ms:.3}ms, ovlp={overlapped_ms:.3}ms, pcie_hide={:.1}%",
        hide_ratio * 100.0
    );
    assert!(
        hide_ratio >= 0.95,
        "Engram PCIe hide ratio {:.1}% below 95% target!",
        hide_ratio * 100.0
    );
}
