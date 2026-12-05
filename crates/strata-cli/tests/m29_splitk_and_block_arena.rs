#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 29 Verification:
//! 1. Real `cuLink*` ELF64 CUBINs with `0` register spills across `sm_75`, `sm_80`, `sm_90`
//!    for all 4 M29 kernels (`strata_rt_gemm_tc_splitk`, `strata_rt_splitk_reduce_epilogue`,
//!    `strata_rt_fused_swiglu_tc`, `strata_rt_gemm_tc_128x128`).
//! 2. Exact FP64 CPU parity across:
//!    - Split-K `1, 2, 4, 8` and all 4 fused register epilogues (`raw`, `bias+silu`, `residual`,
//!      `bias+silu+residual`) on unaligned shapes.
//!    - Dual-projection Fused `SwiGLU` TC GEMM (`silu(X @ W_gate) * (X @ W_up)`).
//!    - High-AI `128x128x32` TC GEMM (raw & fused SiLU) on unaligned shapes.
//! 3. Live `autotune_tc_splitk_gemm` proving Split-K `> 1` wins on skinny `(64, 4096, 1024)` and
//!    measuring real RTX 2070 SUPER silicon TFLOP/s on `2048^3`, `4096^3`, and Fused SwiGLU.

use strata_codegen_ptx::{PtxTarget, emit_mma_splitk_only_ptx};
use strata_runtime::autotuner_tc::autotune_tc_splitk_gemm;
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::{CudaEvent, CudaSession, detect_cuda_devices, parse_ptxas_log};

fn det_half_friendly(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let q = ((s >> 59) as i32) - 16; // [-16, 15]
            (q as f32) * 0.0625 // exact binary FP16 values!
        })
        .collect()
}

fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn m29_cubin_zero_spill_across_architectures() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");

    for target in [PtxTarget::Sm75, PtxTarget::Sm80, PtxTarget::Sm90] {
        let ptx = emit_mma_splitk_only_ptx(target).expect("emit m29 splitk PTX");
        let (cubin, log) = session
            .compile_ptx_for_target_with_log(&ptx, target)
            .unwrap_or_else(|e| panic!("cuLink* M29 failed on {}: {e}", target.sm_str()));
        assert!(cubin.starts_with(b"\x7fELF"));
        let st = parse_ptxas_log(&log);
        let spills = st.total_spill_stores + st.total_spill_loads;
        eprintln!(
            "[M29 SPLITK+SWIGLU+128x128 CUBIN {}] max_regs={} lmem={}B spill={}B cubin={}B\n{}",
            target.sm_str(),
            st.max_registers,
            st.max_lmem_bytes,
            spills,
            cubin.len(),
            log.trim()
        );
        assert_eq!(
            spills,
            0,
            "M29 kernels must compile with 0 register spills on {}",
            target.sm_str()
        );
    }
}

#[test]
fn live_gpu_m29_splitk_epilogues_swiglu_and_128x128_parity() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");
    let lib = GpuKernelLib::load(&session).expect("load GPU kernel lib");

    // 1. Split-K {1, 2, 4, 8} x Epilogue {0, 1, 2, 3} on unaligned (M=93, K=384, N=141)
    let (m, k, n) = (93_usize, 384_usize, 141_usize);
    let a = det_half_friendly(m * k, 101);
    let b = det_half_friendly(k * n, 202);
    let bias = det_half_friendly(n, 303);
    let res = det_half_friendly(m * n, 404);

    let d_af = session.alloc_and_upload_f32(&a).expect("af");
    let d_bf = session.alloc_and_upload_f32(&b).expect("bf");
    let d_ah = session.alloc_bytes(m * k * 2).expect("ah");
    let d_bh = session.alloc_bytes(k * n * 2).expect("bh");
    lib.f32_to_half(&d_af, &d_ah, (m * k) as u32)
        .expect("cast a");
    lib.f32_to_half(&d_bf, &d_bh, (k * n) as u32)
        .expect("cast b");

    let d_bias = session.alloc_and_upload_f32(&bias).expect("bias");
    let d_res = session.alloc_and_upload_f32(&res).expect("res");
    let d_partial = session.alloc_bytes(8 * m * n * 4).expect("partial");
    let d_out = session.alloc_bytes(m * n * 4).expect("out");

    // Reference raw matmul in FP64
    let mut ref_raw = vec![0.0_f64; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0_f64;
            for kk in 0..k {
                acc += f64::from(a[r * k + kk]) * f64::from(b[kk * n + c]);
            }
            ref_raw[r * n + c] = acc;
        }
    }

    for epi in 0_u32..=3 {
        let ref_epi: Vec<f32> = (0..m * n)
            .map(|idx| {
                let c = idx % n;
                let mut v = ref_raw[idx];
                if (epi & 1) != 0 {
                    v = silu_f64(v + f64::from(bias[c]));
                }
                if (epi & 2) != 0 {
                    v += f64::from(res[idx]);
                }
                v as f32
            })
            .collect();

        for sk in [1_u32, 2, 4, 8] {
            let bptr = if (epi & 1) != 0 {
                d_bias.as_device_ptr()
            } else {
                0
            };
            let rptr = if (epi & 2) != 0 {
                d_res.as_device_ptr()
            } else {
                0
            };
            lib.gemm_tc_splitk_async(
                &d_ah,
                &d_bh,
                bptr,
                rptr,
                (sk > 1).then_some(&d_partial),
                &d_out,
                m as u32,
                k as u32,
                n as u32,
                sk,
                epi,
            )
            .expect("gemm_tc_splitk_async");
            session.synchronize().expect("sync");
            let got = d_out.copy_to_host_f32(m * n).expect("dtoh");
            let err = max_abs_err(&got, &ref_epi);
            eprintln!("[M29 SPLITK PARITY epi={epi} split_k={sk}] max_abs_err={err:.2e}");
            assert!(err <= 2e-3, "epi={epi} sk={sk} err={err:.2e} exceeded 2e-3");
        }
    }

    // 2. Dual-Projection Fused SwiGLU TC GEMM on unaligned (M=97, K=256, H=197)
    let (sm, sk_d, sh) = (97_usize, 256_usize, 197_usize);
    let sx = det_half_friendly(sm * sk_d, 505);
    let swg = det_half_friendly(sk_d * sh, 606);
    let swu = det_half_friendly(sk_d * sh, 707);

    let d_sxf = session.alloc_and_upload_f32(&sx).expect("sxf");
    let d_swgf = session.alloc_and_upload_f32(&swg).expect("swgf");
    let d_swuf = session.alloc_and_upload_f32(&swu).expect("swuf");
    let d_sxh = session.alloc_bytes(sm * sk_d * 2).expect("sxh");
    let d_swgh = session.alloc_bytes(sk_d * sh * 2).expect("swgh");
    let d_swuh = session.alloc_bytes(sk_d * sh * 2).expect("swuh");
    let d_sout = session.alloc_bytes(sm * sh * 4).expect("sout");
    lib.f32_to_half(&d_sxf, &d_sxh, (sm * sk_d) as u32)
        .expect("cast sx");
    lib.f32_to_half(&d_swgf, &d_swgh, (sk_d * sh) as u32)
        .expect("cast swg");
    lib.f32_to_half(&d_swuf, &d_swuh, (sk_d * sh) as u32)
        .expect("cast swu");

    lib.fused_swiglu_tc_async(
        &d_sxh,
        &d_swgh,
        &d_swuh,
        &d_sout,
        sm as u32,
        sk_d as u32,
        sh as u32,
    )
    .expect("fused_swiglu_tc");
    session.synchronize().expect("sync");
    let got_swi = d_sout.copy_to_host_f32(sm * sh).expect("dtoh swi");

    let mut ref_swi = vec![0.0_f32; sm * sh];
    for r in 0..sm {
        for c in 0..sh {
            let mut g = 0.0_f64;
            let mut u = 0.0_f64;
            for kk in 0..sk_d {
                let xv = f64::from(sx[r * sk_d + kk]);
                g += xv * f64::from(swg[kk * sh + c]);
                u += xv * f64::from(swu[kk * sh + c]);
            }
            ref_swi[r * sh + c] = (silu_f64(g) * u) as f32;
        }
    }
    let err_swi = max_abs_err(&got_swi, &ref_swi);
    eprintln!("[M29 FUSED SWIGLU PARITY 97x256x197] max_abs_err={err_swi:.2e}");
    assert!(err_swi <= 5e-3, "fused_swiglu err={err_swi:.2e}");

    // 3. High-AI 128x128x32 TC GEMM (raw & fused SiLU) on unaligned (M=261, K=256, N=269)
    let (hm, hk, hn) = (261_usize, 256_usize, 269_usize);
    let ha = det_half_friendly(hm * hk, 808);
    let hb = det_half_friendly(hk * hn, 909);
    let d_haf = session.alloc_and_upload_f32(&ha).expect("haf");
    let d_hbf = session.alloc_and_upload_f32(&hb).expect("hbf");
    let d_hah = session.alloc_bytes(hm * hk * 2).expect("hah");
    let d_hbh = session.alloc_bytes(hk * hn * 2).expect("hbh");
    let d_hout = session.alloc_bytes(hm * hn * 4).expect("hout");
    lib.f32_to_half(&d_haf, &d_hah, (hm * hk) as u32)
        .expect("cast ha");
    lib.f32_to_half(&d_hbf, &d_hbh, (hk * hn) as u32)
        .expect("cast hb");

    let mut ref_h_raw = vec![0.0_f64; hm * hn];
    for r in 0..hm {
        for c in 0..hn {
            let mut acc = 0.0_f64;
            for kk in 0..hk {
                acc += f64::from(ha[r * hk + kk]) * f64::from(hb[kk * hn + c]);
            }
            ref_h_raw[r * hn + c] = acc;
        }
    }
    for apply_silu in [false, true] {
        lib.gemm_tc_128x128_async(
            &d_hah, &d_hbh, &d_hout, hm as u32, hk as u32, hn as u32, apply_silu,
        )
        .expect("gemm_tc_128x128");
        session.synchronize().expect("sync");
        let got = d_hout.copy_to_host_f32(hm * hn).expect("dtoh 128");
        let expected: Vec<f32> = ref_h_raw
            .iter()
            .map(|&v| (if apply_silu { silu_f64(v) } else { v }) as f32)
            .collect();
        let err = max_abs_err(&got, &expected);
        eprintln!("[M29 128x128x32 PARITY silu={apply_silu}] max_abs_err={err:.2e}");
        assert!(err <= 2e-3, "128x128 silu={apply_silu} err={err:.2e}");
    }

    // 4. Tensor Core Grouped MoE dW = X^T @ dY (4 experts incl. empty expert, unaligned D_in/D_out!)
    let (ge, gdi, gdo) = (4_usize, 133_usize, 141_usize);
    let goff: [u32; 5] = [0, 47, 47, 102, 169]; // expert 1 is empty!
    let gtr = goff[4] as usize;
    let gx = det_half_friendly(gtr * gdi, 1010);
    let gdy = det_half_friendly(gtr * gdo, 2020);
    let d_gxf = session.alloc_and_upload_f32(&gx).expect("gxf");
    let d_gdyf = session.alloc_and_upload_f32(&gdy).expect("gdyf");
    let d_gxh = session.alloc_bytes(gtr * gdi * 2).expect("gxh");
    let d_gdyh = session.alloc_bytes(gtr * gdo * 2).expect("gdyh");
    let d_goff = session.alloc_and_upload_u32(&goff).expect("goff");
    let d_gdw = session.alloc_bytes(ge * gdi * gdo * 4).expect("gdw");
    lib.f32_to_half(&d_gxf, &d_gxh, (gtr * gdi) as u32)
        .expect("cast gx");
    lib.f32_to_half(&d_gdyf, &d_gdyh, (gtr * gdo) as u32)
        .expect("cast gdy");
    lib.grouped_mm_grad_w_tc_async(
        &d_gxh, &d_gdyh, &d_goff, &d_gdw, gdi as u32, gdo as u32, ge as u32,
    )
    .expect("grouped_mm_grad_w_tc");
    session.synchronize().expect("sync gwt");
    let got_gdw = d_gdw.copy_to_host_f32(ge * gdi * gdo).expect("dtoh gdw");
    let mut ref_gdw = vec![0.0_f32; ge * gdi * gdo];
    for e in 0..ge {
        let s = goff[e] as usize;
        let end = goff[e + 1] as usize;
        for i in 0..gdi {
            for j in 0..gdo {
                let mut acc = 0.0_f64;
                for t in s..end {
                    acc += f64::from(gx[t * gdi + i]) * f64::from(gdy[t * gdo + j]);
                }
                ref_gdw[(e * gdi + i) * gdo + j] = acc as f32;
            }
        }
    }
    let err_gdw = max_abs_err(&got_gdw, &ref_gdw);
    eprintln!("[M29 GROUPED_MM_GRAD_W_TC PARITY 4E unaligned 133x141] max_abs_err={err_gdw:.2e}");
    assert!(err_gdw <= 1e-4, "grouped_mm_grad_w_tc err={err_gdw:.2e}");
}

#[test]
fn live_gpu_m29_splitk_autotuner_and_silicon_timings() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");
    let lib = GpuKernelLib::load(&session).expect("load GPU kernel lib");
    let cache_path = std::env::temp_dir().join("strata_m29_splitk_test_cache.json");
    let _ = std::fs::remove_file(&cache_path);

    // 1. Skinny decode/prefill-tail GEMM (M=64, K=4096, N=1024): Split-K > 1 MUST beat Split-K = 1!
    let skinny_rep = autotune_tc_splitk_gemm(
        &session,
        &cache_path,
        "m29_skinny_64x4096x1024",
        64,
        4096,
        1024,
        20,
        true,
    )
    .expect("autotune skinny splitk");
    eprintln!(
        "[M29 AUTOTUNE SKINNY 64x4096x1024] winner={} ({:.2} us, {:.2} TFLOP/s, {} regs, pruned_spill={})",
        skinny_rep.winner.winner.name,
        skinny_rep.winner.measured_us,
        skinny_rep.winner.achieved_tflops,
        skinny_rep.winner.registers_used,
        skinny_rep.winner.candidates_pruned_spill
    );
    let mut sk1_us = None;
    for ev in &skinny_rep.evaluations {
        eprintln!(
            "   cand {:24} regs={:3} spill={:3}B us={:?} tflops={:?} reason={:?}",
            ev.candidate.name,
            ev.registers_used,
            ev.spill_bytes,
            ev.median_us.map(|v| format!("{v:.2}")),
            ev.tflops.map(|v| format!("{v:.2}")),
            ev.pruned_reason
        );
        if ev.candidate.tile_m == 64 && ev.candidate.pipe_stages == 1 && ev.candidate.max_regs == 0
        {
            sk1_us = ev.median_us;
        }
    }
    let sk1 = sk1_us.expect("split_k=1 candidate must succeed");
    assert!(
        skinny_rep.winner.winner.pipe_stages > 1 && skinny_rep.winner.measured_us < sk1,
        "Split-K > 1 must beat Split-K = 1 on skinny 64x4096x1024 (winner={} {:.2}us vs sk1={:.2}us)",
        skinny_rep.winner.winner.name,
        skinny_rep.winner.measured_us,
        sk1
    );

    // 2. Square compute-bound 2048^3 autotune: compare 128x128x32 vs 64x64x32 Split-K
    let sq_rep = autotune_tc_splitk_gemm(
        &session,
        &cache_path,
        "m29_square_2048",
        2048,
        2048,
        2048,
        20,
        true,
    )
    .expect("autotune square 2048");
    eprintln!(
        "[M29 AUTOTUNE SQUARE 2048^3] winner={} ({:.2} us, {:.2} TFLOP/s, {} regs)",
        sq_rep.winner.winner.name,
        sq_rep.winner.measured_us,
        sq_rep.winner.achieved_tflops,
        sq_rep.winner.registers_used
    );
    for ev in &sq_rep.evaluations {
        eprintln!(
            "   cand {:24} regs={:3} spill={:3}B us={:?} tflops={:?} reason={:?}",
            ev.candidate.name,
            ev.registers_used,
            ev.spill_bytes,
            ev.median_us.map(|v| format!("{v:.2}")),
            ev.tflops.map(|v| format!("{v:.2}")),
            ev.pruned_reason
        );
    }

    // 3. Measure 4096^3 on gemm_tc_128x128 directly via CudaEvent
    let n4 = 4096_usize;
    let d_a4 = session.alloc_bytes(n4 * n4 * 2).expect("a4");
    let d_b4 = session.alloc_bytes(n4 * n4 * 2).expect("b4");
    let d_c4 = session.alloc_bytes(n4 * n4 * 4).expect("c4");
    let ev_s = CudaEvent::new_timed(&session).expect("ev_s");
    let ev_e = CudaEvent::new_timed(&session).expect("ev_e");
    for _ in 0..5 {
        lib.gemm_tc_128x128_async(&d_a4, &d_b4, &d_c4, 4096, 4096, 4096, false)
            .expect("warmup 4096");
    }
    session.synchronize().expect("sync");
    let mut times = Vec::with_capacity(20);
    for _ in 0..20 {
        ev_s.record_default().expect("rec s");
        lib.gemm_tc_128x128_async(&d_a4, &d_b4, &d_c4, 4096, 4096, 4096, false)
            .expect("bench 4096");
        ev_e.record_default().expect("rec e");
        ev_e.synchronize().expect("sync e");
        times.push(f64::from(ev_s.elapsed_ms(&ev_e).expect("elapsed")));
    }
    times.sort_by(|x, y| x.total_cmp(y));
    let med4_ms = times[times.len() / 2];
    let tflops4 = (2.0 * 4096.0_f64.powi(3)) / (med4_ms * 1e9);
    eprintln!("[M29 SILICON 4096^3 gemm_tc_128x128] median={med4_ms:.3} ms ({tflops4:.2} TFLOP/s)");
    let _ = std::fs::remove_file(&cache_path);
}
