#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 27 Verification — Tensor Core FlashAttention-2 (`D=64` & `D=128`, GQA, Causal,
//! Sliding-Window, `[B,H,T,D]` & `[B,T,H,D]` zero-copy, 5x TC MMA Backward).
//!
//! Proves on live NVIDIA RTX 2070 SUPER (`sm_75`):
//! 1. Real `cuLink*` ELF64 CUBIN compilation with ZERO register spills across `sm_75`, `sm_80`, `sm_90`.
//! 2. Exact numerical parity vs FP64 reference (fwd & bwd `dQ`/`dK`/`dV`) across:
//!    - MHA causal `D=64` (`B=2, T=256, H_q=4, H_kv=4, D=64`)
//!    - GQA + unaligned `T=197` + sliding window `W=64` + causal (`B=2, T=197, H_q=8, H_kv=2, D=64`)
//!    - Non-causal `[B, T, H, D]` layout (`B=2, T=128, H_q=4, H_kv=4, D=64`)
//!    - `D=128` + GQA + causal (`B=2, T=128, H_q=4, H_kv=2, D=128`)
//! 3. Live `cuEventElapsedTime` latency across `T=256/512/1024, D=64/128`.

use strata_codegen_ptx::{PtxTarget, emit_flash_attn_tc_only_ptx};
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::{CudaEvent, CudaSession, detect_cuda_devices, parse_ptxas_log};

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x3ff);
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut f = frac;
            let mut e = 127_u32 - 14;
            while (f & 0x400) == 0 {
                f <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((f & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn half_buf_to_f32(bytes: &[u8], is_bf16: bool) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| {
            let bits = u16::from_le_bytes(c);
            if is_bf16 {
                bf16_to_f32(bits)
            } else {
                f16_to_f32(bits)
            }
        })
        .collect()
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
            u * scale
        })
        .collect()
}

/// Exact FP64 CPU reference for attention fwd + bwd supporting GQA, causal, sliding window, and both layouts.
#[allow(clippy::too_many_arguments)]
fn attention_ref_f64(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dout: &[f32],
    b: usize,
    t: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    scale: f64,
    causal: bool,
    window: usize,
    layout_bthd: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let idx = |bi: usize, hi: usize, ti: usize, di: usize, nh: usize| -> usize {
        if layout_bthd {
            ((bi * t + ti) * nh + hi) * d + di
        } else {
            ((bi * nh + hi) * t + ti) * d + di
        }
    };
    let mut out = vec![0.0_f64; q.len()];
    let mut dq = vec![0.0_f64; q.len()];
    let mut dk = vec![0.0_f64; k.len()];
    let mut dv = vec![0.0_f64; v.len()];
    let gqa = hq / hkv;

    for bi in 0..b {
        for hi in 0..hq {
            let h_kv = hi / gqa;
            let mut probs = vec![0.0_f64; t * t];
            for qi in 0..t {
                let mut scores = vec![f64::NEG_INFINITY; t];
                let mut mx = f64::NEG_INFINITY;
                for ki in 0..t {
                    if causal && ki > qi {
                        continue;
                    }
                    if window > 0 && qi >= ki + window {
                        continue;
                    }
                    let mut dot = 0.0_f64;
                    for di in 0..d {
                        dot += f64::from(q[idx(bi, hi, qi, di, hq)])
                            * f64::from(k[idx(bi, h_kv, ki, di, hkv)]);
                    }
                    let sc = dot * scale;
                    scores[ki] = sc;
                    if sc > mx {
                        mx = sc;
                    }
                }
                let mut denom = 0.0_f64;
                for ki in 0..t {
                    if scores[ki].is_finite() {
                        let e = (scores[ki] - mx).exp();
                        probs[qi * t + ki] = e;
                        denom += e;
                    }
                }
                if denom > 0.0 {
                    for ki in 0..t {
                        probs[qi * t + ki] /= denom;
                    }
                }
                for di in 0..d {
                    let mut acc = 0.0_f64;
                    for ki in 0..t {
                        acc += probs[qi * t + ki] * f64::from(v[idx(bi, h_kv, ki, di, hkv)]);
                    }
                    out[idx(bi, hi, qi, di, hq)] = acc;
                }
            }
            // Backward
            let mut drow = vec![0.0_f64; t];
            for qi in 0..t {
                let mut acc = 0.0_f64;
                for di in 0..d {
                    acc += f64::from(dout[idx(bi, hi, qi, di, hq)]) * out[idx(bi, hi, qi, di, hq)];
                }
                drow[qi] = acc;
            }
            for qi in 0..t {
                for ki in 0..t {
                    let p = probs[qi * t + ki];
                    if p == 0.0 {
                        continue;
                    }
                    let mut dp = 0.0_f64;
                    for di in 0..d {
                        let dov = f64::from(dout[idx(bi, hi, qi, di, hq)]);
                        dp += dov * f64::from(v[idx(bi, h_kv, ki, di, hkv)]);
                        dv[idx(bi, h_kv, ki, di, hkv)] += p * dov;
                    }
                    let ds = p * (dp - drow[qi]) * scale;
                    for di in 0..d {
                        dq[idx(bi, hi, qi, di, hq)] +=
                            ds * f64::from(k[idx(bi, h_kv, ki, di, hkv)]);
                        dk[idx(bi, h_kv, ki, di, hkv)] +=
                            ds * f64::from(q[idx(bi, hi, qi, di, hq)]);
                    }
                }
            }
        }
    }
    (
        out.into_iter().map(|v| v as f32).collect(),
        dq.into_iter().map(|v| v as f32).collect(),
        dk.into_iter().map(|v| v as f32).collect(),
        dv.into_iter().map(|v| v as f32).collect(),
    )
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn m27_tc_flash_attn_cubin_zero_spill_across_targets() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");

    for target in [PtxTarget::Sm75, PtxTarget::Sm80, PtxTarget::Sm90] {
        let ptx = emit_flash_attn_tc_only_ptx(target).expect("emit flash attn tc PTX");
        let (cubin, log) = session
            .compile_ptx_for_target_with_log(&ptx, target)
            .unwrap_or_else(|e| panic!("cuLink* failed on {}: {e}", target.sm_str()));
        assert!(cubin.starts_with(b"\x7fELF"), "expected ELF64 CUBIN");
        let stats = parse_ptxas_log(&log);
        eprintln!(
            "[M27 CUBIN {}] max_regs={} lmem={}B spill_st={}B spill_ld={}B cubin={}B\n{}",
            target.sm_str(),
            stats.max_registers,
            stats.max_lmem_bytes,
            stats.total_spill_stores,
            stats.total_spill_loads,
            cubin.len(),
            log.trim()
        );
        assert_eq!(
            stats.total_spill_stores + stats.total_spill_loads,
            0,
            "M27 invariant violated: TC FlashAttention-2 spilled registers on {}! (st={}B ld={}B)",
            target.sm_str(),
            stats.total_spill_stores,
            stats.total_spill_loads
        );
    }
}

#[test]
fn live_gpu_m27_tc_flash_attn_numerical_parity_and_silicon_speed() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");
    let lib = GpuKernelLib::load(&session).expect("load GPU kernel lib");
    let is_bf16 = lib.target.supports_cp_async();

    // 1. Exhaustive numerical parity tests (D=64 MHA causal, D=64 GQA+unaligned+window, D=64 BTHD non-causal, D=128 GQA causal).
    let cases = [
        (
            "D64_MHA_causal_BHTD",
            2_usize,
            256_usize,
            4_usize,
            4_usize,
            64_usize,
            true,
            0_usize,
            false,
        ),
        (
            "D64_GQA_unaligned197_win64",
            2,
            197,
            8,
            2,
            64,
            true,
            64,
            false,
        ),
        ("D64_MHA_noncausal_BTHD", 2, 128, 4, 4, 64, false, 0, true),
        ("D128_GQA_causal_BHTD", 2, 128, 4, 2, 128, true, 0, false),
    ];

    for (name, b, t, hq, hkv, d, causal, window, layout_bthd) in cases {
        let q_len = b * hq * t * d;
        let kv_len = b * hkv * t * d;
        let scale = 1.0_f32 / (d as f32).sqrt();
        let q_h = det_vec(q_len, 101 + d as u64, 0.5);
        let k_h = det_vec(kv_len, 202 + t as u64, 0.5);
        let v_h = det_vec(kv_len, 303 + hq as u64, 0.5);
        let do_h = det_vec(q_len, 404 + hkv as u64, 0.5);

        let d_qf32 = session.alloc_and_upload_f32(&q_h).expect("htod q");
        let d_kf32 = session.alloc_and_upload_f32(&k_h).expect("htod k");
        let d_vf32 = session.alloc_and_upload_f32(&v_h).expect("htod v");
        let d_dof32 = session.alloc_and_upload_f32(&do_h).expect("htod do");

        let d_qh = session.alloc_bytes(q_len * 2).expect("alloc qh");
        let d_kh = session.alloc_bytes(kv_len * 2).expect("alloc kh");
        let d_vh = session.alloc_bytes(kv_len * 2).expect("alloc vh");
        let d_oh = session.alloc_bytes(q_len * 2).expect("alloc oh");
        let d_doh = session.alloc_bytes(q_len * 2).expect("alloc doh");
        let d_lse = session.alloc_bytes(b * hq * t * 4).expect("alloc lse");
        let d_drow = session.alloc_bytes(b * hq * t * 4).expect("alloc drow");
        let d_dq = session.alloc_bytes(q_len * 4).expect("alloc dq");
        let d_dk = session.alloc_bytes(kv_len * 4).expect("alloc dk");
        let d_dv = session.alloc_bytes(kv_len * 4).expect("alloc dv");

        lib.f32_to_half(&d_qf32, &d_qh, q_len as u32)
            .expect("cast q");
        lib.f32_to_half(&d_kf32, &d_kh, kv_len as u32)
            .expect("cast k");
        lib.f32_to_half(&d_vf32, &d_vh, kv_len as u32)
            .expect("cast v");
        lib.f32_to_half(&d_dof32, &d_doh, q_len as u32)
            .expect("cast do");

        // Compare against reference computed on the exact rounded half inputs (so FP16 input rounding
        // doesn't mask real kernel errors!).
        let q_rounded =
            half_buf_to_f32(&d_qh.copy_to_host_u8(q_len * 2).expect("dtoh qh"), is_bf16);
        let k_rounded =
            half_buf_to_f32(&d_kh.copy_to_host_u8(kv_len * 2).expect("dtoh kh"), is_bf16);
        let v_rounded =
            half_buf_to_f32(&d_vh.copy_to_host_u8(kv_len * 2).expect("dtoh vh"), is_bf16);
        let do_rounded = half_buf_to_f32(
            &d_doh.copy_to_host_u8(q_len * 2).expect("dtoh doh"),
            is_bf16,
        );

        lib.flash_attn_tc_fwd_async(
            &d_qh,
            &d_kh,
            &d_vh,
            &d_oh,
            &d_lse,
            b as u32,
            t as u32,
            hq as u32,
            hkv as u32,
            d as u32,
            scale,
            causal,
            window as u32,
            layout_bthd,
        )
        .expect("flash_attn_tc_fwd");

        lib.flash_attn_tc_bwd_async(
            &d_qh,
            &d_kh,
            &d_vh,
            &d_oh,
            &d_doh,
            &d_lse,
            &d_drow,
            &d_dq,
            &d_dk,
            &d_dv,
            b as u32,
            t as u32,
            hq as u32,
            hkv as u32,
            d as u32,
            scale,
            causal,
            window as u32,
            layout_bthd,
        )
        .expect("flash_attn_tc_bwd");
        session.synchronize().expect("sync");

        let gpu_out = half_buf_to_f32(&d_oh.copy_to_host_u8(q_len * 2).expect("dtoh o"), is_bf16);
        let gpu_dq = d_dq.copy_to_host_f32(q_len).expect("dtoh dq");
        let gpu_dk = d_dk.copy_to_host_f32(kv_len).expect("dtoh dk");
        let gpu_dv = d_dv.copy_to_host_f32(kv_len).expect("dtoh dv");

        let (ref_out, ref_dq, ref_dk, ref_dv) = attention_ref_f64(
            &q_rounded,
            &k_rounded,
            &v_rounded,
            &do_rounded,
            b,
            t,
            hq,
            hkv,
            d,
            f64::from(scale),
            causal,
            window,
            layout_bthd,
        );

        let err_o = max_abs_err(&gpu_out, &ref_out);
        let err_dq = max_abs_err(&gpu_dq, &ref_dq);
        let err_dk = max_abs_err(&gpu_dk, &ref_dk);
        let err_dv = max_abs_err(&gpu_dv, &ref_dv);
        eprintln!(
            "[M27 PARITY {name:<28}] max_err: out={err_o:.2e} dQ={err_dq:.2e} dK={err_dk:.2e} dV={err_dv:.2e}"
        );
        assert!(err_o <= 3e-3, "{name}: fwd err {err_o} > 3e-3");
        assert!(err_dq <= 6e-3, "{name}: dQ err {err_dq} > 6e-3");
        assert!(err_dk <= 6e-3, "{name}: dK err {err_dk} > 6e-3");
        assert!(err_dv <= 6e-3, "{name}: dV err {err_dv} > 6e-3");
    }

    // 2. Live cuEventElapsedTime silicon benchmarks across PyTorch 2.6 FP16 SDPA race shapes!
    let bench_shapes = [
        ("B=8 T=256 H=4 D=64", 8_u32, 256_u32, 4_u32, 4_u32, 64_u32),
        ("B=8 T=512 H=8 D=64", 8, 512, 8, 8, 64),
        ("B=8 T=1024 H=8 D=64", 8, 1024, 8, 8, 64),
        ("B=4 T=512 H=8 D=128", 4, 512, 8, 8, 128),
    ];
    let ev_start = CudaEvent::new_timed(&session).expect("ev_start");
    let ev_end = CudaEvent::new_timed(&session).expect("ev_end");

    for (label, b, t, hq, hkv, d) in bench_shapes {
        let q_len = (b * hq * t * d) as usize;
        let kv_len = (b * hkv * t * d) as usize;
        let scale = 1.0_f32 / (d as f32).sqrt();
        let d_qh = session.alloc_bytes(q_len * 2).expect("qh");
        let d_kh = session.alloc_bytes(kv_len * 2).expect("kh");
        let d_vh = session.alloc_bytes(kv_len * 2).expect("vh");
        let d_oh = session.alloc_bytes(q_len * 2).expect("oh");
        let d_doh = session.alloc_bytes(q_len * 2).expect("doh");
        let d_lse = session.alloc_bytes((b * hq * t) as usize * 4).expect("lse");
        let d_drow = session
            .alloc_bytes((b * hq * t) as usize * 4)
            .expect("drow");
        let d_dq = session.alloc_bytes(q_len * 4).expect("dq");
        let d_dk = session.alloc_bytes(kv_len * 4).expect("dk");
        let d_dv = session.alloc_bytes(kv_len * 4).expect("dv");

        // Warmup
        for _ in 0..5 {
            lib.flash_attn_tc_fwd_async(
                &d_qh, &d_kh, &d_vh, &d_oh, &d_lse, b, t, hq, hkv, d, scale, true, 0, false,
            )
            .expect("warmup fwd");
            lib.flash_attn_tc_bwd_async(
                &d_qh, &d_kh, &d_vh, &d_oh, &d_doh, &d_lse, &d_drow, &d_dq, &d_dk, &d_dv, b, t, hq,
                hkv, d, scale, true, 0, false,
            )
            .expect("warmup bwd");
        }
        session.synchronize().expect("sync warmup");

        let mut fwd_times = Vec::with_capacity(30);
        let mut bwd_times = Vec::with_capacity(30);
        for _ in 0..30 {
            ev_start.record_default().expect("rec s");
            lib.flash_attn_tc_fwd_async(
                &d_qh, &d_kh, &d_vh, &d_oh, &d_lse, b, t, hq, hkv, d, scale, true, 0, false,
            )
            .expect("fwd");
            ev_end.record_default().expect("rec e");
            ev_end.synchronize().expect("sync e");
            fwd_times.push(ev_start.elapsed_ms(&ev_end).expect("el") as f64);

            ev_start.record_default().expect("rec s");
            lib.flash_attn_tc_bwd_async(
                &d_qh, &d_kh, &d_vh, &d_oh, &d_doh, &d_lse, &d_drow, &d_dq, &d_dk, &d_dv, b, t, hq,
                hkv, d, scale, true, 0, false,
            )
            .expect("bwd");
            ev_end.record_default().expect("rec e");
            ev_end.synchronize().expect("sync e");
            bwd_times.push(ev_start.elapsed_ms(&ev_end).expect("el") as f64);
        }
        fwd_times.sort_by(|a, b| a.total_cmp(b));
        bwd_times.sort_by(|a, b| a.total_cmp(b));
        let fwd_ms = fwd_times[fwd_times.len() / 2];
        let bwd_ms = bwd_times[bwd_times.len() / 2];
        let flops_fwd =
            2.0 * f64::from(b) * f64::from(hq) * f64::from(t) * f64::from(t) * f64::from(d);
        let tflops_fwd = (flops_fwd / 1e12) / (fwd_ms / 1e3);
        let tflops_bwd = (2.5 * flops_fwd / 1e12) / (bwd_ms / 1e3);
        eprintln!(
            "[M27 LIVE SILICON {label:<20}] fwd={fwd_ms:.3} ms ({tflops_fwd:.2} TFLOP/s) | bwd={bwd_ms:.3} ms ({tflops_bwd:.2} TFLOP/s)"
        );
    }
}
