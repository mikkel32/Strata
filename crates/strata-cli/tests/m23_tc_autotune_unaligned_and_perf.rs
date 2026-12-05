#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 23 Verification:
//! 1. Live Silicon Hardware Autotuner for Tensor Cores (`mma.sync` 64x64 vs 128x64),
//!    Ternary `t1.58 TwoBitFast` (`lop3.b32` + `mma.sync`), and Crown Jewel `Jagged + t1.58 + MMA` MoE
//!    (closing the M20 1.80 TFLOP/s FP32-only autotuner gap -> 10+ TFLOP/s Tensor Core winners!).
//! 2. Arbitrary Prime/Odd Unaligned Shape Hardening Proof across `gemm_ext` (NN/NT/TN/TT + acc),
//!    `gemm_f32`, Tensor Core `64x64` & `128x64`, `t1.58 TwoBitFast`, and `FlashAttention-2` Fwd/Bwd.

use std::ffi::c_void;
use std::process::Command;

use strata_codegen_ptx::emit_tunable_tc_gemm_ptx;
use strata_opt::TuneCandidate;
use strata_runtime::autotuner_tc::{
    autotune_jagged_t158_moe, autotune_t158_gemm, autotune_tc_gemm,
};
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::{CudaSession, detect_cuda_devices};

#[test]
fn live_gpu_m23_tc_t158_and_jagged_moe_silicon_autotuner() {
    let devs = detect_cuda_devices().expect("CUDA driver must be present");
    let dev = devs.first().expect("at least one CUDA GPU");
    let session = CudaSession::new(dev.ordinal).expect("open CUDA session");

    let cache_dir = std::env::temp_dir().join("strata_m23_autotune_cache");
    let cache_path = cache_dir.join("schedules.json");
    let _ = std::fs::remove_file(&cache_path);

    // 1. Tensor Core `mma.sync` autotune on 512^3 (64x64x32 vs 128x64x32 + register tiers + spill canary)
    let tc_512 = autotune_tc_gemm(
        &session,
        &cache_path,
        "m23::tc_gemm_512",
        512,
        512,
        512,
        20,
        true,
    )
    .expect("TC 512^3 autotune");
    assert!(!tc_512.cache_hit);
    assert!(
        tc_512.winner.candidates_pruned_spill >= 1,
        "TC autotuner must prune spilling cap32 canary via real cuLink*"
    );
    assert_eq!(tc_512.winner.spill_bytes, 0);
    assert!(
        tc_512.winner.achieved_tflops >= 6.0,
        "expected >= 6 TFLOP/s TC winner at 512^3 (up from 1.80 TFLOP/s FP32!), got {:.2}",
        tc_512.winner.achieved_tflops
    );
    eprintln!(
        "[M23 TC AUTOTUNE 512^3] winner={} | {:.1} us ({:.2} TFLOP/s) | regs={} | pruned_spill={}/{}",
        tc_512.winner.winner.name,
        tc_512.winner.measured_us,
        tc_512.winner.achieved_tflops,
        tc_512.winner.registers_used,
        tc_512.winner.candidates_pruned_spill,
        tc_512.winner.candidates_evaluated,
    );
    for ev in &tc_512.evaluations {
        eprintln!(
            "    {:<30} regs={:<3} spill={}B median={:?} tflops={:?} pruned={:?}",
            ev.candidate.name,
            ev.registers_used,
            ev.spill_bytes,
            ev.median_us.map(|v| (v * 10.0).round() / 10.0),
            ev.tflops.map(|v| (v * 100.0).round() / 100.0),
            ev.pruned_reason
        );
    }

    // Verify persistent cache hit on 2nd call!
    let tc_hit = autotune_tc_gemm(
        &session,
        &cache_path,
        "m23::tc_gemm_512",
        512,
        512,
        512,
        20,
        false,
    )
    .expect("TC cache hit");
    assert!(tc_hit.cache_hit);
    assert_eq!(tc_hit.winner.winner.name, tc_512.winner.winner.name);

    // 2. Tensor Core `mma.sync` autotune on 2048^3 (64x64x32 vs 128x64x32 head-to-head!)
    let tc_2048 = autotune_tc_gemm(
        &session,
        &cache_path,
        "m23::tc_gemm_2048",
        2048,
        2048,
        2048,
        15,
        true,
    )
    .expect("TC 2048^3 autotune");
    eprintln!(
        "[M23 TC AUTOTUNE 2048^3] winner={} | {:.1} us ({:.2} TFLOP/s) | regs={}",
        tc_2048.winner.winner.name,
        tc_2048.winner.measured_us,
        tc_2048.winner.achieved_tflops,
        tc_2048.winner.registers_used,
    );
    for ev in &tc_2048.evaluations {
        if let (Some(us), Some(tf)) = (ev.median_us, ev.tflops) {
            eprintln!(
                "    {:<30} regs={:<3} -> {:.1} us ({:.2} TFLOP/s)",
                ev.candidate.name, ev.registers_used, us, tf
            );
        }
    }
    assert!(
        tc_2048.winner.achieved_tflops >= 15.0,
        "expected >= 15 TFLOP/s TC winner at 2048^3, got {:.2}",
        tc_2048.winner.achieved_tflops
    );

    // 3. Ternary `t1.58 TwoBitFast` autotune on 512^3!
    let t158 = autotune_t158_gemm(
        &session,
        &cache_path,
        "m23::t158_512",
        512,
        512,
        512,
        20,
        true,
    )
    .expect("t1.58 512^3 autotune");
    assert!(t158.winner.candidates_pruned_spill >= 1);
    assert!(
        t158.winner.achieved_tflops >= 5.0,
        "expected >= 5 TFLOP/s t1.58 winner at 512^3, got {:.2}",
        t158.winner.achieved_tflops
    );
    eprintln!(
        "[M23 T1.58 AUTOTUNE 512^3] winner={} | {:.1} us ({:.2} TFLOP/s) | regs={} | pruned_spill={}",
        t158.winner.winner.name,
        t158.winner.measured_us,
        t158.winner.achieved_tflops,
        t158.winner.registers_used,
        t158.winner.candidates_pruned_spill,
    );

    // 4. Crown Jewel `Jagged + t1.58 + MMA` MoE autotune!
    let moe = autotune_jagged_t158_moe(
        &session,
        &cache_path,
        "m23::jagged_moe",
        1024,
        512,
        512,
        16,
        20,
        true,
    )
    .expect("Jagged t1.58 MoE autotune");
    assert!(moe.winner.candidates_pruned_spill >= 1);
    assert!(moe.winner.achieved_tflops >= 4.0);
    eprintln!(
        "[M23 JAGGED MOE AUTOTUNE] winner={} | {:.1} us ({:.2} TFLOP/s) | regs={} | pruned_spill={}",
        moe.winner.winner.name,
        moe.winner.measured_us,
        moe.winner.achieved_tflops,
        moe.winner.registers_used,
        moe.winner.candidates_pruned_spill,
    );

    // 5. CLI `strata tune --kind tc` smoke test!
    let strata_bin = env!("CARGO_BIN_EXE_strata");
    let out = Command::new(strata_bin)
        .args([
            "tune",
            "examples/matmul.str",
            "--kind",
            "tc",
            "--dims",
            "M=512,K=512,N=512",
            "--iters",
            "10",
            "--cache",
            cache_path.to_str().expect("utf8 path"),
        ])
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
        .output()
        .expect("run strata tune --kind tc");
    assert!(
        out.status.success(),
        "strata tune --kind tc failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn live_gpu_m23_unaligned_prime_shapes_all_kernels_exact_parity() {
    let devs = detect_cuda_devices().expect("CUDA driver must be present");
    let dev = devs.first().expect("at least one CUDA GPU");
    let session = CudaSession::new(dev.ordinal).expect("open CUDA session");
    let klib = GpuKernelLib::load(&session).expect("load GPU kernel lib");
    let target = klib.target;

    // 1. Prime/odd unaligned `strata_rt_gemm_ext` across ALL 4 transpose modes (NN, NT, TN, TT) + accumulate!
    for &(m, k, n) in &[
        (17_u32, 33_u32, 19_u32),
        (31, 17, 29),
        (1, 63, 13),
        (65, 33, 67),
    ] {
        let (mu, ku, nu) = (m as usize, k as usize, n as usize);
        for flags in [0_u32, 1, 2, 3, 4, 7] {
            let trans_a = (flags & 1) != 0;
            let trans_b = (flags & 2) != 0;
            let has_acc = (flags & 4) != 0;
            let a_host: Vec<f32> = (0..mu * ku)
                .map(|i| (((i * 17 + 3) % 23) as f32 - 11.0) * 0.05)
                .collect();
            let b_host: Vec<f32> = (0..ku * nu)
                .map(|i| (((i * 19 + 5) % 29) as f32 - 14.0) * 0.05)
                .collect();
            let acc_host: Vec<f32> = (0..mu * nu)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
                .collect();

            let d_a = session.alloc_and_upload_f32(&a_host).expect("a");
            let d_b = session.alloc_and_upload_f32(&b_host).expect("b");
            let d_acc = session.alloc_and_upload_f32(&acc_host).expect("acc");
            let d_c = session.alloc_bytes(mu * nu * 4).expect("c");

            klib.gemm_ext_f32(
                &d_a,
                &d_b,
                &d_c,
                if has_acc { d_acc.as_device_ptr() } else { 0 },
                m,
                k,
                n,
                flags,
            )
            .expect("gemm_ext unaligned");
            session.synchronize().expect("sync");
            let got = d_c.copy_to_host_f32(mu * nu).expect("read c");

            let mut max_err = 0.0_f32;
            for r in 0..mu {
                for c in 0..nu {
                    let mut sum = if has_acc { acc_host[r * nu + c] } else { 0.0 };
                    for kk in 0..ku {
                        let av = if trans_a {
                            a_host[kk * mu + r]
                        } else {
                            a_host[r * ku + kk]
                        };
                        let bv = if trans_b {
                            b_host[c * ku + kk]
                        } else {
                            b_host[kk * nu + c]
                        };
                        sum += av * bv;
                    }
                    max_err = max_err.max((got[r * nu + c] - sum).abs());
                }
            }
            assert!(
                max_err <= 1e-4,
                "gemm_ext unaligned ({m},{k},{n}) flags={flags}: max_err={max_err:.2e}"
            );
        }
    }

    // 2. Prime/odd unaligned Tensor Core `64x64x32` AND `128x64x32` kernels!
    for tile_m in [64_u32, 128_u32] {
        let cand = TuneCandidate {
            name: format!("tc_{tile_m}x64x32"),
            tile_m,
            tile_n: 64,
            tile_k: 32,
            reg_m: 16,
            reg_n: 16,
            swizzle_xor: true,
            pipe_stages: 2,
            max_regs: 0,
        };
        let ptx = emit_tunable_tc_gemm_ptx(&cand, target).expect("emit TC PTX");
        let loaded = session.load_ptx(&ptx).expect("JIT TC PTX");
        for &(m, k, n) in &[(17_u32, 33_u32, 19_u32), (131, 37, 67)] {
            let (mu, ku, nu) = (m as usize, k as usize, n as usize);
            let a_f32: Vec<f32> = (0..mu * ku)
                .map(|i| (((i * 11 + 2) % 15) as f32 - 7.0) * 0.0625)
                .collect();
            let b_f32: Vec<f32> = (0..ku * nu)
                .map(|i| (((i * 13 + 4) % 15) as f32 - 7.0) * 0.0625)
                .collect();
            let d_af = session.alloc_and_upload_f32(&a_f32).expect("af");
            let d_bf = session.alloc_and_upload_f32(&b_f32).expect("bf");
            let d_ah = session.alloc_bytes(mu * ku * 2).expect("ah");
            let d_bh = session.alloc_bytes(ku * nu * 2).expect("bh");
            let d_c = session.alloc_bytes(mu * nu * 4).expect("c");
            klib.f32_to_half(&d_af, &d_ah, m * k).expect("c2h a");
            klib.f32_to_half(&d_bf, &d_bh, k * n).expect("c2h b");
            let (mut pa, mut pb, mut pc) = (
                d_ah.as_device_ptr(),
                d_bh.as_device_ptr(),
                d_c.as_device_ptr(),
            );
            let (mut pm, mut pk, mut pn) = (m, k, n);
            let mut params: [*mut c_void; 6] = [
                (&mut pa as *mut u64).cast(),
                (&mut pb as *mut u64).cast(),
                (&mut pc as *mut u64).cast(),
                (&mut pm as *mut u32).cast(),
                (&mut pk as *mut u32).cast(),
                (&mut pn as *mut u32).cast(),
            ];
            let threads = if tile_m == 128 { 256 } else { 128 };
            let _ = session
                .launch_kernel_timed(
                    &loaded,
                    "strata_tuned_tc_gemm_tc",
                    (n.div_ceil(64), m.div_ceil(tile_m), 1),
                    (threads, 1, 1),
                    0,
                    &mut params,
                )
                .expect("launch unaligned TC");
            let got = d_c.copy_to_host_f32(mu * nu).expect("read tc");
            let mut max_err = 0.0_f32;
            for r in 0..mu {
                for c in 0..nu {
                    let mut sum = 0.0_f32;
                    for kk in 0..ku {
                        sum += a_f32[r * ku + kk] * b_f32[kk * nu + c];
                    }
                    max_err = max_err.max((got[r * nu + c] - sum).abs());
                }
            }
            assert!(
                max_err <= 2e-2,
                "TC tile_m={tile_m} unaligned ({m},{k},{n}): max_err={max_err:.2e}"
            );
        }
    }

    // 3. Prime/odd unaligned `t1.58 TwoBitFast` (`17x33x19` and `35x49x67`)!
    for &(m, k, n) in &[(17_u32, 33_u32, 19_u32), (35, 49, 67)] {
        let (mu, ku, nu) = (m as usize, k as usize, n as usize);
        let a_f32: Vec<f32> = (0..mu * ku)
            .map(|i| (((i * 7 + 1) % 9) as f32 - 4.0) * 0.125)
            .collect();
        let w_f32: Vec<f32> = (0..ku * nu)
            .map(|i| match (i * 5 + 1) % 3 {
                0 => -1.0,
                1 => 0.0,
                _ => 1.0,
            })
            .collect();
        let d_af = session.alloc_and_upload_f32(&a_f32).expect("af");
        let d_ah = session.alloc_bytes(mu * ku * 2).expect("ah");
        let d_wf = session.alloc_and_upload_f32(&w_f32).expect("wf");
        let d_wu8 = session.alloc_bytes((ku * nu).div_ceil(4)).expect("wu8");
        let d_wste = session.alloc_bytes(ku * nu * 4).expect("wste");
        let d_c = session.alloc_bytes(mu * nu * 4).expect("c");
        klib.f32_to_half(&d_af, &d_ah, m * k).expect("c2h");
        klib.quantize_t158_twobit(&d_wf, &d_wu8, &d_wste, k * n)
            .expect("quant");
        klib.t158_twobit_tc(&d_ah, &d_wu8, &d_c, m, k, n)
            .expect("t158 unaligned");
        session.synchronize().expect("sync");
        let got = d_c.copy_to_host_f32(mu * nu).expect("read");
        let mut max_err = 0.0_f32;
        for r in 0..mu {
            for c in 0..nu {
                let mut sum = 0.0_f32;
                for kk in 0..ku {
                    sum += a_f32[r * ku + kk] * w_f32[kk * nu + c];
                }
                max_err = max_err.max((got[r * nu + c] - sum).abs());
            }
        }
        assert!(
            max_err <= 2e-2,
            "t1.58 TwoBitFast unaligned ({m},{k},{n}): max_err={max_err:.2e}"
        );
    }

    // 4. Prime/odd unaligned FlashAttention-2 Fwd & Bwd (`B=2, T=19, H=3, D=37`!) vs exact f64 CPU oracle!
    let (b, t, h, d) = (2_usize, 19_usize, 3_usize, 37_usize);
    let total = b * t * h * d;
    let scale = 1.0_f32 / (d as f32).sqrt();
    let q_h: Vec<f32> = (0..total)
        .map(|i| (((i * 13 + 1) % 29) as f32 - 14.0) * 0.05)
        .collect();
    let k_h: Vec<f32> = (0..total)
        .map(|i| (((i * 17 + 3) % 31) as f32 - 15.0) * 0.05)
        .collect();
    let v_h: Vec<f32> = (0..total)
        .map(|i| (((i * 23 + 7) % 27) as f32 - 13.0) * 0.05)
        .collect();
    let do_h: Vec<f32> = (0..total)
        .map(|i| (((i * 19 + 2) % 23) as f32 - 11.0) * 0.05)
        .collect();

    let dq_buf = session.alloc_and_upload_f32(&q_h).expect("q");
    let dk_buf = session.alloc_and_upload_f32(&k_h).expect("k");
    let dv_buf = session.alloc_and_upload_f32(&v_h).expect("v");
    let ddo_buf = session.alloc_and_upload_f32(&do_h).expect("do");
    let dout_buf = session.alloc_bytes(total * 4).expect("out");
    let dlse_buf = session.alloc_bytes(b * h * t * 4).expect("lse");
    let gdq = session.alloc_bytes(total * 4).expect("dq");
    let gdk = session.alloc_bytes(total * 4).expect("dk");
    let gdv = session.alloc_bytes(total * 4).expect("dv");
    klib.fill_f32(&gdk, 0.0, total as u32).expect("z dk");
    klib.fill_f32(&gdv, 0.0, total as u32).expect("z dv");

    let _ = klib
        .flash_attn_fwd(
            &dq_buf, &dk_buf, &dv_buf, &dout_buf, &dlse_buf, b as u32, t as u32, h as u32,
            d as u32, scale,
        )
        .expect("flash fwd prime");
    let _ = klib
        .flash_attn_bwd(
            &dq_buf, &dk_buf, &dv_buf, &dout_buf, &ddo_buf, &dlse_buf, &gdq, &gdk, &gdv, b as u32,
            t as u32, h as u32, d as u32, scale,
        )
        .expect("flash bwd prime");

    let out_got = dout_buf.copy_to_host_f32(total).expect("out");
    let dq_got = gdq.copy_to_host_f32(total).expect("dq");
    let dk_got = gdk.copy_to_host_f32(total).expect("dk");
    let dv_got = gdv.copy_to_host_f32(total).expect("dv");

    // Exact FP64 causal attention forward + backward reference
    let mut out_ref = vec![0.0_f64; total];
    let mut dq_ref = vec![0.0_f64; total];
    let mut dk_ref = vec![0.0_f64; total];
    let mut dv_ref = vec![0.0_f64; total];
    let idx4 = |bi: usize, ti: usize, hi: usize, di: usize| ((bi * t + ti) * h + hi) * d + di;
    for bi in 0..b {
        for hi in 0..h {
            for qi in 0..t {
                let mut scores = vec![0.0_f64; qi + 1];
                let mut mx = f64::NEG_INFINITY;
                for ki in 0..=qi {
                    let mut s = 0.0_f64;
                    for di in 0..d {
                        s += f64::from(q_h[idx4(bi, qi, hi, di)])
                            * f64::from(k_h[idx4(bi, ki, hi, di)]);
                    }
                    s *= f64::from(scale);
                    scores[ki] = s;
                    mx = mx.max(s);
                }
                let mut denom = 0.0_f64;
                let mut probs = vec![0.0_f64; qi + 1];
                for ki in 0..=qi {
                    let p = (scores[ki] - mx).exp();
                    probs[ki] = p;
                    denom += p;
                }
                for p in &mut probs {
                    *p /= denom;
                }
                let mut d_i = 0.0_f64;
                for di in 0..d {
                    let mut o = 0.0_f64;
                    for ki in 0..=qi {
                        o += probs[ki] * f64::from(v_h[idx4(bi, ki, hi, di)]);
                    }
                    out_ref[idx4(bi, qi, hi, di)] = o;
                    d_i += o * f64::from(do_h[idx4(bi, qi, hi, di)]);
                }
                for ki in 0..=qi {
                    let mut dp = 0.0_f64;
                    for di in 0..d {
                        let dov = f64::from(do_h[idx4(bi, qi, hi, di)]);
                        dv_ref[idx4(bi, ki, hi, di)] += probs[ki] * dov;
                        dp += dov * f64::from(v_h[idx4(bi, ki, hi, di)]);
                    }
                    let ds = probs[ki] * (dp - d_i) * f64::from(scale);
                    for di in 0..d {
                        dq_ref[idx4(bi, qi, hi, di)] += ds * f64::from(k_h[idx4(bi, ki, hi, di)]);
                        dk_ref[idx4(bi, ki, hi, di)] += ds * f64::from(q_h[idx4(bi, qi, hi, di)]);
                    }
                }
            }
        }
    }

    let max_diff = |got: &[f32], rf: &[f64]| -> f64 {
        got.iter()
            .zip(rf.iter())
            .map(|(&g, &r)| (f64::from(g) - r).abs())
            .fold(0.0_f64, f64::max)
    };
    let e_out = max_diff(&out_got, &out_ref);
    let e_dq = max_diff(&dq_got, &dq_ref);
    let e_dk = max_diff(&dk_got, &dk_ref);
    let e_dv = max_diff(&dv_got, &dv_ref);
    eprintln!(
        "[M23 UNALIGNED PRIME PARITY] gemm_ext(NN/NT/TN/TT+acc 17x33x19..65x33x67)=OK | TC(64&128 17x33x19 & 131x37x67)=OK | t1.58(17x33x19 & 35x49x67)=OK | FlashAttn-2(B=2,T=19,H=3,D=37): out={e_out:.2e} dQ={e_dq:.2e} dK={e_dk:.2e} dV={e_dv:.2e}"
    );
    assert!(e_out <= 1e-5, "FlashAttn prime out err={e_out:.2e}");
    assert!(e_dq <= 1e-5, "FlashAttn prime dQ err={e_dq:.2e}");
    assert!(e_dk <= 1e-5, "FlashAttn prime dK err={e_dk:.2e}");
    assert!(e_dv <= 1e-5, "FlashAttn prime dV err={e_dv:.2e}");
}
