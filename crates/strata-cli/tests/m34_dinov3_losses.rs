#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 34 Live Silicon Verification:
//! 1. Real NVIDIA `cuLink*` ELF64 CUBIN zero-spill check across `sm_75`, `sm_80`, `sm_90` for:
//!    - `emit_dinov3_proto_loss_only_ptx` (65k Chunked Proto + 3-Iter Sinkhorn + L2-Norm Fwd/Bwd)
//!    - `emit_gram_anchoring_only_ptx` (Zero-Materialization Tiled TC Gram Anchoring)
//!    - `emit_koleo_only_ptx` (Warp-Shuffle KoLeo Uniformity Regularizer)
//!    - Full `emit_vision_runtime_ptx`
//! 2. Live GPU vs FP64 CPU reference parity on unaligned shapes (`N=37, D=64`) for Gram Anchoring
//!    (both raw & positive-clamped) and KoLeo!

use strata_codegen_ptx::{
    PtxTarget, emit_dinov3_proto_loss_only_ptx, emit_gram_anchoring_only_ptx, emit_koleo_only_ptx,
    emit_vision_runtime_ptx,
};
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::{CudaSession, detect_cuda_devices, parse_ptxas_log};

fn det_vec(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 32) as f32) / (u32::MAX as f32 * 0.5) - 1.0) * 0.6
        })
        .collect()
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn m34_dinov3_loss_cubins_zero_spill_across_sm75_sm80_sm90() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");

    for target in [PtxTarget::Sm75, PtxTarget::Sm80, PtxTarget::Sm90] {
        for (name, ptx) in [
            (
                "dinov3_proto_loss",
                emit_dinov3_proto_loss_only_ptx(target).expect("proto PTX"),
            ),
            (
                "gram_anchoring",
                emit_gram_anchoring_only_ptx(target).expect("gram PTX"),
            ),
            ("koleo", emit_koleo_only_ptx(target).expect("koleo PTX")),
            (
                "vision_runtime_all",
                emit_vision_runtime_ptx(target).expect("vision runtime PTX"),
            ),
        ] {
            let (cubin, log) = session
                .compile_ptx_for_target_with_log(&ptx, target)
                .unwrap_or_else(|e| panic!("cuLink* {name} failed on {}: {e}", target.sm_str()));
            assert!(cubin.starts_with(b"\x7fELF"));
            let st = parse_ptxas_log(&log);
            let spills = st.total_spill_stores + st.total_spill_loads + st.max_lmem_bytes;
            eprintln!(
                "[M34 CUBIN {} {:<18}] max_regs={:<3} lmem={}B spill={}B cubin={}B",
                target.sm_str(),
                name,
                st.max_registers,
                st.max_lmem_bytes,
                spills,
                cubin.len()
            );
            if target == PtxTarget::Sm75 && name == "dinov3_proto_loss" {
                for line in log.lines() {
                    if line.contains("Function properties") || line.contains("used ") {
                        eprintln!("  {line}");
                    }
                }
            }
            assert_eq!(
                spills,
                0,
                "unexpected spill in {name} on {}",
                target.sm_str()
            );
        }
    }
}

#[test]
fn live_gpu_m34_gram_anchoring_and_koleo_fp64_parity() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");
    let lib = GpuKernelLib::load(&session).expect("load kernel lib");

    // 1. Gram Anchoring parity on UNALIGNED N=37, B=2, D=64 (raw + clamp_pos)
    let (b, n, d) = (2_usize, 37_usize, 64_usize);
    let xs = det_vec(b * n * d, 3401);
    let xg = det_vec(b * n * d, 3402);

    let norm_rows = |v: &[f32]| -> (Vec<f64>, Vec<f64>) {
        let rows = v.len() / d;
        let mut h = vec![0.0_f64; v.len()];
        let mut inv = vec![0.0_f64; rows];
        for r in 0..rows {
            let mut ss = 0.0_f64;
            for c in 0..d {
                let x = f64::from(v[r * d + c]);
                ss += x * x;
            }
            let nrm = ss.sqrt().max(1e-6);
            inv[r] = 1.0 / nrm;
            for c in 0..d {
                h[r * d + c] = f64::from(v[r * d + c]) * inv[r];
            }
        }
        (h, inv)
    };

    let (xs_hat, inv_s) = norm_rows(&xs);
    let (xg_hat, _) = norm_rows(&xg);

    let d_xs = session.alloc_and_upload_f32(&xs).expect("xs");
    let d_xg = session.alloc_and_upload_f32(&xg).expect("xg");
    let d_xs_f = session.alloc_bytes(xs.len() * 4).expect("xs_f");
    let d_xs_h = session.alloc_bytes(xs.len() * 2).expect("xs_h");
    let d_xg_h = session.alloc_bytes(xg.len() * 2).expect("xg_h");
    let d_invs = session.alloc_bytes(b * n * 4).expect("invs");
    let d_dxh = session.alloc_bytes(xs.len() * 4).expect("dxh");
    let d_dx = session.alloc_bytes(xs.len() * 4).expect("dx");
    let d_loss = session.alloc_bytes(4).expect("loss");

    lib.l2_norm_rows_async(
        &d_xs,
        d_xs_f.as_device_ptr(),
        d_xs_h.as_device_ptr(),
        d_invs.as_device_ptr(),
        (b * n) as u32,
        d as u32,
        1e-6,
    )
    .expect("norm xs");
    lib.l2_norm_rows_async(
        &d_xg,
        0,
        d_xg_h.as_device_ptr(),
        0,
        (b * n) as u32,
        d as u32,
        1e-6,
    )
    .expect("norm xg");

    for clamp_pos in [false, true] {
        // FP64 CPU reference
        let denom = (b * n * n) as f64;
        let mut ref_sq = 0.0_f64;
        let mut ref_dxh = vec![0.0_f64; b * n * d];
        for bi in 0..b {
            for i in 0..n {
                for j in 0..n {
                    let mut gs = 0.0_f64;
                    let mut gg = 0.0_f64;
                    for c in 0..d {
                        gs += xs_hat[(bi * n + i) * d + c] * xs_hat[(bi * n + j) * d + c];
                        gg += xg_hat[(bi * n + i) * d + c] * xg_hat[(bi * n + j) * d + c];
                    }
                    let gs_t = if clamp_pos { gs.max(0.0) } else { gs };
                    let gg_t = if clamp_pos { gg.max(0.0) } else { gg };
                    let diff = gs_t - gg_t;
                    ref_sq += diff * diff;
                    let e = if clamp_pos && gs <= 0.0 { 0.0 } else { diff };
                    for c in 0..d {
                        ref_dxh[(bi * n + i) * d + c] += e * xs_hat[(bi * n + j) * d + c];
                    }
                }
            }
        }
        let ref_loss = (ref_sq / denom) as f32;
        let mut ref_dx = vec![0.0_f32; b * n * d];
        for r in 0..(b * n) {
            let mut dot = 0.0_f64;
            for c in 0..d {
                dot += xs_hat[r * d + c] * ref_dxh[r * d + c];
            }
            for c in 0..d {
                ref_dx[r * d + c] =
                    ((4.0 / denom) * inv_s[r] * (ref_dxh[r * d + c] - dot * xs_hat[r * d + c]))
                        as f32;
            }
        }

        lib.gram_anchoring_tc_fwd_bwd_async(
            &d_xs_h, &d_xg_h, &d_dxh, &d_loss, b as u32, n as u32, d as u32, clamp_pos, true,
        )
        .expect("gram tc");
        lib.l2_norm_bwd_rows_async(
            &d_dxh,
            &d_xs_f,
            &d_invs,
            &d_dx,
            (b * n) as u32,
            d as u32,
            (4.0 / denom) as f32,
            false,
        )
        .expect("l2 bwd");
        session.synchronize().expect("sync");

        let got_loss = d_loss.copy_to_host_f32(1).expect("dtoh loss")[0] / (denom as f32);
        let got_dx = d_dx.copy_to_host_f32(b * n * d).expect("dtoh dx");
        let el = (got_loss - ref_loss).abs();
        let edx = max_abs_err(&got_dx, &ref_dx);
        eprintln!(
            "[M34 GRAM ANCHORING PARITY (B={b},N={n},D={d},clamp={clamp_pos})] loss={got_loss:.6} err_loss={el:.2e} err_dX={edx:.2e}"
        );
        assert!(el <= 1e-3, "gram loss err {el}");
        assert!(edx <= 5e-4, "gram dX err {edx}");
    }

    // 2. KoLeo parity (N=24, D=64)
    let (nk, dk) = (24_usize, 64_usize);
    let xk = det_vec(nk * dk, 3499);
    let (xk_hat, inv_k) = {
        let mut h = vec![0.0_f64; xk.len()];
        let mut inv = vec![0.0_f64; nk];
        for r in 0..nk {
            let ss: f64 = (0..dk).map(|c| f64::from(xk[r * dk + c]).powi(2)).sum();
            inv[r] = 1.0 / ss.sqrt().max(1e-6);
            for c in 0..dk {
                h[r * dk + c] = f64::from(xk[r * dk + c]) * inv[r];
            }
        }
        (h, inv)
    };
    let eps_k = 1e-8_f64;
    let mut ref_kl = 0.0_f64;
    let mut ref_k_dxh = vec![0.0_f64; nk * dk];
    for i in 0..nk {
        let mut best_sq = f64::INFINITY;
        let mut best_j = 0_usize;
        for j in 0..nk {
            if i == j {
                continue;
            }
            let sq: f64 = (0..dk)
                .map(|c| (xk_hat[i * dk + c] - xk_hat[j * dk + c]).powi(2))
                .sum();
            if sq < best_sq {
                best_sq = sq;
                best_j = j;
            }
        }
        let dist = best_sq.max(1e-12).sqrt();
        ref_kl += -(dist + eps_k).ln() / (nk as f64);
        let coeff = -1.0 / ((nk as f64) * (dist + eps_k) * dist.max(1e-8));
        for c in 0..dk {
            let delta = coeff * (xk_hat[i * dk + c] - xk_hat[best_j * dk + c]);
            ref_k_dxh[i * dk + c] += delta;
            ref_k_dxh[best_j * dk + c] -= delta;
        }
    }
    let mut ref_k_dx = vec![0.0_f32; nk * dk];
    for r in 0..nk {
        let dot: f64 = (0..dk)
            .map(|c| xk_hat[r * dk + c] * ref_k_dxh[r * dk + c])
            .sum();
        for c in 0..dk {
            ref_k_dx[r * dk + c] =
                (inv_k[r] * (ref_k_dxh[r * dk + c] - dot * xk_hat[r * dk + c])) as f32;
        }
    }

    let d_xk = session.alloc_and_upload_f32(&xk).expect("xk");
    let d_xkh = session.alloc_bytes(xk.len() * 4).expect("xkh");
    let d_invk = session.alloc_bytes(nk * 4).expect("invk");
    let d_kdxh = session.alloc_bytes(xk.len() * 4).expect("kdxh");
    let d_kdx = session.alloc_bytes(xk.len() * 4).expect("kdx");
    let d_kloss = session.alloc_bytes(4).expect("kloss");
    lib.l2_norm_rows_async(
        &d_xk,
        d_xkh.as_device_ptr(),
        0,
        d_invk.as_device_ptr(),
        nk as u32,
        dk as u32,
        1e-6,
    )
    .expect("norm xk");
    lib.koleo_fwd_bwd_async(&d_xkh, &d_kdxh, &d_kloss, nk as u32, dk as u32, 1e-8, true)
        .expect("koleo");
    lib.l2_norm_bwd_rows_async(
        &d_kdxh, &d_xkh, &d_invk, &d_kdx, nk as u32, dk as u32, 1.0, false,
    )
    .expect("koleo l2 bwd");
    session.synchronize().expect("sync");

    let got_kl = d_kloss.copy_to_host_f32(1).expect("dtoh kl")[0];
    let got_kdx = d_kdx.copy_to_host_f32(nk * dk).expect("dtoh kdx");
    let ekl = (got_kl - ref_kl as f32).abs();
    let ekdx = max_abs_err(&got_kdx, &ref_k_dx);
    eprintln!(
        "[M34 KOLEO PARITY (N={nk},D={dk})] loss={got_kl:.6} err_loss={ekl:.2e} err_dX={ekdx:.2e}"
    );
    assert!(ekl <= 1e-5, "koleo loss err {ekl}");
    assert!(ekdx <= 1e-5, "koleo dX err {ekdx}");

    // 3. M37 128x128 Gram Anchoring parity on UNALIGNED N=137, B=2, D=64 (raw + clamp_pos)
    let (b2, n2, d2) = (2_usize, 137_usize, 64_usize);
    let xs2 = det_vec(b2 * n2 * d2, 3701);
    let xg2 = det_vec(b2 * n2 * d2, 3702);
    let (xs2_hat, inv_s2) = norm_rows(&xs2);
    let (xg2_hat, _) = norm_rows(&xg2);
    let d_xs2 = session.alloc_and_upload_f32(&xs2).expect("xs2");
    let d_xg2 = session.alloc_and_upload_f32(&xg2).expect("xg2");
    let d_xs2_f = session.alloc_bytes(xs2.len() * 4).expect("xs2_f");
    let d_xs2_h = session.alloc_bytes(xs2.len() * 2).expect("xs2_h");
    let d_xg2_h = session.alloc_bytes(xg2.len() * 2).expect("xg2_h");
    let d_invs2 = session.alloc_bytes(b2 * n2 * 4).expect("invs2");
    let d_dxh2 = session.alloc_bytes(xs2.len() * 4).expect("dxh2");
    let d_dx2 = session.alloc_bytes(xs2.len() * 4).expect("dx2");
    let d_loss2 = session.alloc_bytes(4).expect("loss2");
    lib.l2_norm_rows_async(
        &d_xs2,
        d_xs2_f.as_device_ptr(),
        d_xs2_h.as_device_ptr(),
        d_invs2.as_device_ptr(),
        (b2 * n2) as u32,
        d2 as u32,
        1e-6,
    )
    .expect("norm xs2");
    lib.l2_norm_rows_async(
        &d_xg2,
        0,
        d_xg2_h.as_device_ptr(),
        0,
        (b2 * n2) as u32,
        d2 as u32,
        1e-6,
    )
    .expect("norm xg2");
    for clamp_pos in [false, true] {
        let denom = (b2 * n2 * n2) as f64;
        let mut ref_sq = 0.0_f64;
        let mut ref_dxh = vec![0.0_f64; b2 * n2 * d2];
        for bi in 0..b2 {
            for i in 0..n2 {
                for j in 0..n2 {
                    let mut gs = 0.0_f64;
                    let mut gg = 0.0_f64;
                    for c in 0..d2 {
                        gs += xs2_hat[(bi * n2 + i) * d2 + c] * xs2_hat[(bi * n2 + j) * d2 + c];
                        gg += xg2_hat[(bi * n2 + i) * d2 + c] * xg2_hat[(bi * n2 + j) * d2 + c];
                    }
                    let gs_t = if clamp_pos { gs.max(0.0) } else { gs };
                    let gg_t = if clamp_pos { gg.max(0.0) } else { gg };
                    let diff = gs_t - gg_t;
                    ref_sq += diff * diff;
                    let e = if clamp_pos && gs <= 0.0 { 0.0 } else { diff };
                    for c in 0..d2 {
                        ref_dxh[(bi * n2 + i) * d2 + c] += e * xs2_hat[(bi * n2 + j) * d2 + c];
                    }
                }
            }
        }
        let ref_loss = (ref_sq / denom) as f32;
        let mut ref_dx = vec![0.0_f32; b2 * n2 * d2];
        for r in 0..(b2 * n2) {
            let mut dot = 0.0_f64;
            for c in 0..d2 {
                dot += xs2_hat[r * d2 + c] * ref_dxh[r * d2 + c];
            }
            for c in 0..d2 {
                ref_dx[r * d2 + c] =
                    ((4.0 / denom) * inv_s2[r] * (ref_dxh[r * d2 + c] - dot * xs2_hat[r * d2 + c]))
                        as f32;
            }
        }
        lib.gram_anchoring_tc_fwd_bwd_async(
            &d_xs2_h, &d_xg2_h, &d_dxh2, &d_loss2, b2 as u32, n2 as u32, d2 as u32, clamp_pos, true,
        )
        .expect("gram 128 tc");
        lib.l2_norm_bwd_rows_async(
            &d_dxh2,
            &d_xs2_f,
            &d_invs2,
            &d_dx2,
            (b2 * n2) as u32,
            d2 as u32,
            (4.0 / denom) as f32,
            false,
        )
        .expect("l2 bwd 2");
        session.synchronize().expect("sync2");
        let got_loss = d_loss2.copy_to_host_f32(1).expect("dtoh loss2")[0] / (denom as f32);
        let got_dx = d_dx2.copy_to_host_f32(b2 * n2 * d2).expect("dtoh dx2");
        let el = (got_loss - ref_loss).abs();
        let edx = max_abs_err(&got_dx, &ref_dx);
        eprintln!(
            "[M37 GRAM-128 PARITY (B={b2},N={n2},D={d2},clamp={clamp_pos})] loss={got_loss:.6} err_loss={el:.2e} err_dX={edx:.2e}"
        );
        assert!(el <= 1e-3, "gram128 loss err {el}");
        assert!(edx <= 5e-4, "gram128 dX err {edx}");
    }
}
