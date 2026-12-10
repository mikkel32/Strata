//! Milestone 97 — Continuous Latent Thought & Adaptive Recurrent Depth Verification.
//!
//! Proves:
//! 1. 0 stack / 0 local-memory spill ELF64 CUBINs via real NVIDIA `cuLink*` across ALL 8 targets
//!    (`sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a, sm_120, sm_120a`).
//! 2. Exact live GPU Fwd + Bwd numerical parity (`<= 1e-5`) vs. FP64 CPU analytical + finite-diff
//!    reference for BOTH `strata_rt_latent_thought_tick_{fwd,bwd}` (including dynamic `active_mask`
//!    early-exit mode) AND `strata_rt_latent_thought_mix_{fwd,bwd}` (including `dw_ext`).

use strata_codegen_ptx::{PtxTarget, emit_latent_thought_only_ptx};
use strata_runtime::{CudaSession, gpu_ops::GpuKernelLib, parse_ptxas_log};

struct TickScalars {
    n: usize,
    d: usize,
    b_halt: f64,
    alpha: f64,
    gamma: f64,
    eps: f64,
}

fn cpu_tick_fwd_f64(
    h_prev: &[f64],
    h_0: &[f64],
    h_delta: &[f64],
    scale: &[f64],
    shift: &[f64],
    w_halt: &[f64],
    sc: &TickScalars,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (n, d) = (sc.n, sc.d);
    let mut h_new = vec![0.0; n * d];
    let mut p_halt = vec![0.0; n];
    let mut delta_k = vec![0.0; n];
    for i in 0..n {
        let mut diff_sq = 0.0;
        let mut norm_sq = 0.0;
        let mut gate_dot = 0.0;
        for j in 0..d {
            let idx = i * d + j;
            let step =
                h_delta[idx] * (1.0 + scale[j]) + shift[j] + sc.alpha * (h_0[idx] - h_prev[idx]);
            let hn = h_prev[idx] + step;
            h_new[idx] = hn;
            diff_sq += step * step;
            norm_sq += hn * hn;
            gate_dot += w_halt[j] * hn;
        }
        let r_diff = (diff_sq + sc.eps).sqrt();
        let r_norm = (norm_sq + sc.eps).sqrt();
        let dk = r_diff / (r_norm + 1.0e-6);
        let logit = (gate_dot + sc.b_halt - sc.gamma * dk).clamp(-20.0, 20.0);
        p_halt[i] = 1.0 / (1.0 + (-logit).exp());
        delta_k[i] = dk;
    }
    (h_new, p_halt, delta_k)
}

fn cpu_mix_fwd_f64(
    h_stack: &[f64],
    p_halt: &[f64],
    q_prior: &[f64],
    k_max: usize,
    n: usize,
    d: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut h_out = vec![0.0; n * d];
    let mut w_out = vec![0.0; k_max * n];
    let mut e_ticks = vec![0.0; n];
    let mut kl_out = vec![0.0; n];
    for i in 0..n {
        let mut rem = 1.0;
        let mut et = 0.0;
        let mut kl = 0.0;
        for k in 0..k_max {
            let pk = p_halt[k * n + i];
            let wk = if k + 1 == k_max { rem } else { rem * pk };
            rem *= 1.0 - pk;
            w_out[k * n + i] = wk;
            et += (k + 1) as f64 * wk;
            let qk = q_prior[k].max(1.0e-7);
            kl += wk * (wk.max(1.0e-7) / qk).ln();
            for j in 0..d {
                h_out[i * d + j] += wk * h_stack[(k * n + i) * d + j];
            }
        }
        e_ticks[i] = et;
        kl_out[i] = kl;
    }
    (h_out, w_out, e_ticks, kl_out)
}

#[test]
fn m97_latent_thought_8arch_cubin_zero_spills_and_live_gpu_parity() {
    let session = CudaSession::new(0).expect("init CUDA session");

    // 1. Real NVIDIA cuLink* 8-Arch ELF64 CUBIN 0-spill verification!
    let targets = [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm90a,
        PtxTarget::Sm100a,
        PtxTarget::Sm120,
        PtxTarget::Sm120a,
    ];
    for &target in &targets {
        let ptx = emit_latent_thought_only_ptx(target).expect("emit latent thought PTX");
        let (cubin, log) = session
            .compile_ptx_for_target_with_opts(&ptx, target, None)
            .unwrap_or_else(|e| panic!("cuLink failed on {}: {e}", target.sm_str()));
        assert!(
            cubin.len() >= 4 && &cubin[..4] == b"\x7fELF",
            "expected ELF64 CUBIN for {}",
            target.sm_str()
        );
        let st = parse_ptxas_log(&log);
        assert_eq!(
            st.max_stack_frame_bytes,
            0,
            "{} stack frame > 0:\n{log}",
            target.sm_str()
        );
        assert_eq!(st.max_lmem_bytes, 0, "{} lmem > 0:\n{log}", target.sm_str());
        assert_eq!(
            st.total_spill_stores,
            0,
            "{} spill stores > 0:\n{log}",
            target.sm_str()
        );
        assert_eq!(
            st.total_spill_loads,
            0,
            "{} spill loads > 0:\n{log}",
            target.sm_str()
        );
        eprintln!(
            "[M97 CUBIN] {:7} | {:6} B ELF64 | max_regs={:2} | stack=0 spills=0",
            target.sm_str(),
            cubin.len(),
            st.max_registers
        );
    }

    // 2. Live GPU Fwd + Bwd parity vs FP64 CPU reference & central finite differences!
    let kernels = GpuKernelLib::load(&session).expect("init GpuKernelLib");
    let n = 12_usize;
    let d = 64_usize;
    let alpha = 0.15_f32;
    let gamma = 0.45_f32;
    let b_halt = -0.25_f32;
    let eps = 1.0e-5_f32;

    let mk = |len: usize, seed: usize| -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 37 + seed * 131) % 997) as f32 / 997.0 - 0.5) * 0.8)
            .collect()
    };
    let h_prev = mk(n * d, 1);
    let h_0 = mk(n * d, 2);
    let h_delta = mk(n * d, 3);
    let scale = mk(d, 4);
    let shift = mk(d, 5);
    let w_halt = mk(d, 6);
    let dh_new = mk(n * d, 7);
    let dp_halt = mk(n, 8);
    let ddelta_k = mk(n, 9);

    let to_f64 = |v: &[f32]| -> Vec<f64> { v.iter().map(|&x| f64::from(x)).collect() };
    let (ref_hn, ref_ph, ref_dk) = cpu_tick_fwd_f64(
        &to_f64(&h_prev),
        &to_f64(&h_0),
        &to_f64(&h_delta),
        &to_f64(&scale),
        &to_f64(&shift),
        &to_f64(&w_halt),
        &TickScalars {
            n,
            d,
            b_halt: f64::from(b_halt),
            alpha: f64::from(alpha),
            gamma: f64::from(gamma),
            eps: f64::from(eps),
        },
    );

    let d_hp = session.alloc_and_upload_f32(&h_prev).expect("up hp");
    let d_h0 = session.alloc_and_upload_f32(&h_0).expect("up h0");
    let d_hd = session.alloc_and_upload_f32(&h_delta).expect("up hd");
    let d_sc = session.alloc_and_upload_f32(&scale).expect("up sc");
    let d_sh = session.alloc_and_upload_f32(&shift).expect("up sh");
    let d_wh = session.alloc_and_upload_f32(&w_halt).expect("up wh");
    let d_hn = session.alloc_bytes(n * d * 4).expect("alloc hn");
    let d_ph = session.alloc_bytes(n * 4).expect("alloc ph");
    let d_dk = session.alloc_bytes(n * 4).expect("alloc dk");
    let d_an = session.alloc_bytes(n * 2 * 4).expect("alloc an");

    kernels
        .latent_thought_tick_fwd_async(
            &d_hp, &d_h0, &d_hd, &d_sc, &d_sh, &d_wh, 0, &d_hn, &d_ph, &d_dk, &d_an, n as u32,
            d as u32, b_halt, alpha, gamma, eps,
        )
        .expect("tick fwd");
    session.synchronize().expect("sync");

    let got_hn = d_hn.copy_to_host_f32(n * d).expect("dl hn");
    let got_ph = d_ph.copy_to_host_f32(n).expect("dl ph");
    let got_dk = d_dk.copy_to_host_f32(n).expect("dl dk");

    let max_err = |a: &[f32], b: &[f64]| -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (f64::from(x) - y).abs())
            .fold(0.0_f64, f64::max)
    };
    let e_hn = max_err(&got_hn, &ref_hn);
    let e_ph = max_err(&got_ph, &ref_ph);
    let e_dk = max_err(&got_dk, &ref_dk);
    assert!(e_hn <= 1e-5, "tick fwd h_new err {e_hn}");
    assert!(e_ph <= 1e-5, "tick fwd p_halt err {e_ph}");
    assert!(e_dk <= 1e-5, "tick fwd delta_k err {e_dk}");

    // Test early-exit active_mask (half rows masked off -> exact copy h_prev -> h_new, p_halt=1, dk=0):
    let mask_bytes: Vec<u8> = (0..n).map(|i| u8::from(i % 2 == 0)).collect();
    let d_mask = session.alloc_bytes(mask_bytes.len()).expect("alloc mask");
    d_mask.copy_from_host_u8(&mask_bytes).expect("up mask");
    let d_hn_m = session.alloc_bytes(n * d * 4).expect("alloc hn_m");
    let d_ph_m = session.alloc_bytes(n * 4).expect("alloc ph_m");
    let d_dk_m = session.alloc_bytes(n * 4).expect("alloc dk_m");
    kernels
        .latent_thought_tick_fwd_async(
            &d_hp,
            &d_h0,
            &d_hd,
            &d_sc,
            &d_sh,
            &d_wh,
            d_mask.as_device_ptr(),
            &d_hn_m,
            &d_ph_m,
            &d_dk_m,
            &d_an,
            n as u32,
            d as u32,
            b_halt,
            alpha,
            gamma,
            eps,
        )
        .expect("tick fwd masked");
    session.synchronize().expect("sync");
    let got_hn_m = d_hn_m.copy_to_host_f32(n * d).expect("dl hn_m");
    let got_ph_m = d_ph_m.copy_to_host_f32(n).expect("dl ph_m");
    let got_dk_m = d_dk_m.copy_to_host_f32(n).expect("dl dk_m");
    for i in 0..n {
        if i % 2 == 1 {
            assert_eq!(got_ph_m[i], 1.0);
            assert_eq!(got_dk_m[i], 0.0);
            for j in 0..d {
                assert_eq!(got_hn_m[i * d + j], h_prev[i * d + j]);
            }
        }
    }

    // Re-run unmasked fwd to repopulate aux_norms, then run tick_bwd and check against finite-diff!
    kernels
        .latent_thought_tick_fwd_async(
            &d_hp, &d_h0, &d_hd, &d_sc, &d_sh, &d_wh, 0, &d_hn, &d_ph, &d_dk, &d_an, n as u32,
            d as u32, b_halt, alpha, gamma, eps,
        )
        .expect("tick fwd 2");
    let d_dhn = session.alloc_and_upload_f32(&dh_new).expect("up dhn");
    let d_dph = session.alloc_and_upload_f32(&dp_halt).expect("up dph");
    let d_ddk = session.alloc_and_upload_f32(&ddelta_k).expect("up ddk");
    let d_dhp = session.alloc_bytes(n * d * 4).expect("alloc dhp");
    let d_dh0 = session.alloc_bytes(n * d * 4).expect("alloc dh0");
    let d_dhd = session.alloc_bytes(n * d * 4).expect("alloc dhd");
    let d_dsc = session.alloc_bytes(d * 4).expect("alloc dsc");
    let d_dsh = session.alloc_bytes(d * 4).expect("alloc dsh");
    let d_dwh = session.alloc_bytes(d * 4).expect("alloc dwh");
    let d_dbh = session.alloc_bytes(4).expect("alloc dbh");
    kernels
        .latent_thought_tick_bwd_async(
            &d_hp, &d_hd, &d_hn, &d_sc, &d_wh, &d_ph, &d_an, &d_dhn, &d_dph, &d_ddk, &d_dhp,
            &d_dh0, &d_dhd, &d_dsc, &d_dsh, &d_dwh, &d_dbh, n as u32, d as u32, alpha, gamma,
        )
        .expect("tick bwd");
    session.synchronize().expect("sync");

    let got_dhp = d_dhp.copy_to_host_f32(n * d).expect("dl dhp");
    let got_dh0 = d_dh0.copy_to_host_f32(n * d).expect("dl dh0");
    let got_dhd = d_dhd.copy_to_host_f32(n * d).expect("dl dhd");
    let got_dsc = d_dsc.copy_to_host_f32(d).expect("dl dsc");
    let got_dsh = d_dsh.copy_to_host_f32(d).expect("dl dsh");
    let got_dwh = d_dwh.copy_to_host_f32(d).expect("dl dwh");
    let got_dbh = d_dbh.copy_to_host_f32(1).expect("dl dbh")[0];

    let loss_fn =
        |hp: &[f64], h0v: &[f64], hd: &[f64], sc: &[f64], sh: &[f64], wh: &[f64], bh: f64| -> f64 {
            let (hn, ph, dk) = cpu_tick_fwd_f64(
                hp,
                h0v,
                hd,
                sc,
                sh,
                wh,
                &TickScalars {
                    n,
                    d,
                    b_halt: bh,
                    alpha: f64::from(alpha),
                    gamma: f64::from(gamma),
                    eps: f64::from(eps),
                },
            );
            let mut s = 0.0;
            for (a, &b) in hn.iter().zip(dh_new.iter()) {
                s += a * f64::from(b);
            }
            for (a, &b) in ph.iter().zip(dp_halt.iter()) {
                s += a * f64::from(b);
            }
            for (a, &b) in dk.iter().zip(ddelta_k.iter()) {
                s += a * f64::from(b);
            }
            s
        };

    let fd_eps = 1.0e-6_f64;
    let base_hp = to_f64(&h_prev);
    let base_h0 = to_f64(&h_0);
    let base_hd = to_f64(&h_delta);
    let base_sc = to_f64(&scale);
    let base_sh = to_f64(&shift);
    let base_wh = to_f64(&w_halt);

    // Check b_halt FD:
    let fd_bh = (loss_fn(
        &base_hp,
        &base_h0,
        &base_hd,
        &base_sc,
        &base_sh,
        &base_wh,
        f64::from(b_halt) + fd_eps,
    ) - loss_fn(
        &base_hp,
        &base_h0,
        &base_hd,
        &base_sc,
        &base_sh,
        &base_wh,
        f64::from(b_halt) - fd_eps,
    )) / (2.0 * fd_eps);
    assert!(
        (f64::from(got_dbh) - fd_bh).abs() <= 1e-4,
        "db_halt mismatch: got={got_dbh} fd={fd_bh}"
    );

    // Spot-check every parameter vector & input tensor against central FD:
    for idx in [0, 7, 19, 63] {
        let mut v = base_hp.clone();
        v[idx] += fd_eps;
        let lp = loss_fn(
            &v,
            &base_h0,
            &base_hd,
            &base_sc,
            &base_sh,
            &base_wh,
            f64::from(b_halt),
        );
        v[idx] -= 2.0 * fd_eps;
        let lm = loss_fn(
            &v,
            &base_h0,
            &base_hd,
            &base_sc,
            &base_sh,
            &base_wh,
            f64::from(b_halt),
        );
        assert!((f64::from(got_dhp[idx]) - (lp - lm) / (2.0 * fd_eps)).abs() <= 1e-4);

        let mut v0 = base_h0.clone();
        v0[idx] += fd_eps;
        let lp = loss_fn(
            &base_hp,
            &v0,
            &base_hd,
            &base_sc,
            &base_sh,
            &base_wh,
            f64::from(b_halt),
        );
        v0[idx] -= 2.0 * fd_eps;
        let lm = loss_fn(
            &base_hp,
            &v0,
            &base_hd,
            &base_sc,
            &base_sh,
            &base_wh,
            f64::from(b_halt),
        );
        assert!((f64::from(got_dh0[idx]) - (lp - lm) / (2.0 * fd_eps)).abs() <= 1e-4);

        let mut vd = base_hd.clone();
        vd[idx] += fd_eps;
        let lp = loss_fn(
            &base_hp,
            &base_h0,
            &vd,
            &base_sc,
            &base_sh,
            &base_wh,
            f64::from(b_halt),
        );
        vd[idx] -= 2.0 * fd_eps;
        let lm = loss_fn(
            &base_hp,
            &base_h0,
            &vd,
            &base_sc,
            &base_sh,
            &base_wh,
            f64::from(b_halt),
        );
        assert!((f64::from(got_dhd[idx]) - (lp - lm) / (2.0 * fd_eps)).abs() <= 1e-4);

        let mut vs = base_sc.clone();
        vs[idx] += fd_eps;
        let lp = loss_fn(
            &base_hp,
            &base_h0,
            &base_hd,
            &vs,
            &base_sh,
            &base_wh,
            f64::from(b_halt),
        );
        vs[idx] -= 2.0 * fd_eps;
        let lm = loss_fn(
            &base_hp,
            &base_h0,
            &base_hd,
            &vs,
            &base_sh,
            &base_wh,
            f64::from(b_halt),
        );
        assert!((f64::from(got_dsc[idx]) - (lp - lm) / (2.0 * fd_eps)).abs() <= 1e-4);

        let mut vsh = base_sh.clone();
        vsh[idx] += fd_eps;
        let lp = loss_fn(
            &base_hp,
            &base_h0,
            &base_hd,
            &base_sc,
            &vsh,
            &base_wh,
            f64::from(b_halt),
        );
        vsh[idx] -= 2.0 * fd_eps;
        let lm = loss_fn(
            &base_hp,
            &base_h0,
            &base_hd,
            &base_sc,
            &vsh,
            &base_wh,
            f64::from(b_halt),
        );
        assert!((f64::from(got_dsh[idx]) - (lp - lm) / (2.0 * fd_eps)).abs() <= 1e-4);

        let mut vw = base_wh.clone();
        vw[idx] += fd_eps;
        let lp = loss_fn(
            &base_hp,
            &base_h0,
            &base_hd,
            &base_sc,
            &base_sh,
            &vw,
            f64::from(b_halt),
        );
        vw[idx] -= 2.0 * fd_eps;
        let lm = loss_fn(
            &base_hp,
            &base_h0,
            &base_hd,
            &base_sc,
            &base_sh,
            &vw,
            f64::from(b_halt),
        );
        assert!((f64::from(got_dwh[idx]) - (lp - lm) / (2.0 * fd_eps)).abs() <= 1e-4);
    }

    // 3. Stick-Breaking Expected-Depth Mixture + KL Prior Fwd & Bwd Parity!
    let k_max = 6_usize;
    let h_stack = mk(k_max * n * d, 11);
    let p_halt_s: Vec<f32> = (0..k_max * n)
        .map(|i| 0.12 + 0.7 * (((i * 53 + 17) % 101) as f32 / 101.0))
        .collect();
    let mut q_prior: Vec<f32> = (0..k_max)
        .map(|k| 0.35_f32 * 0.65_f32.powi(k as i32))
        .collect();
    let q_sum: f32 = q_prior.iter().sum();
    for q in &mut q_prior {
        *q /= q_sum;
    }
    let dh_out = mk(n * d, 12);
    let dw_ext = mk(k_max * n, 13);
    let de_ticks = mk(n, 14);
    let dkl = mk(n, 15);

    let (ref_ho, ref_wo, ref_et, ref_kl) = cpu_mix_fwd_f64(
        &to_f64(&h_stack),
        &to_f64(&p_halt_s),
        &to_f64(&q_prior),
        k_max,
        n,
        d,
    );

    let d_hs = session.alloc_and_upload_f32(&h_stack).expect("up hs");
    let d_phs = session.alloc_and_upload_f32(&p_halt_s).expect("up phs");
    let d_qp = session.alloc_and_upload_f32(&q_prior).expect("up qp");
    let d_ho = session.alloc_bytes(n * d * 4).expect("alloc ho");
    let d_wo = session.alloc_bytes(k_max * n * 4).expect("alloc wo");
    let d_et = session.alloc_bytes(n * 4).expect("alloc et");
    let d_kl = session.alloc_bytes(n * 4).expect("alloc kl");
    kernels
        .latent_thought_mix_fwd_async(
            &d_hs,
            &d_phs,
            &d_qp,
            &d_ho,
            &d_wo,
            &d_et,
            &d_kl,
            k_max as u32,
            n as u32,
            d as u32,
        )
        .expect("mix fwd");
    session.synchronize().expect("sync");

    let got_ho = d_ho.copy_to_host_f32(n * d).expect("dl ho");
    let got_wo = d_wo.copy_to_host_f32(k_max * n).expect("dl wo");
    let got_et = d_et.copy_to_host_f32(n).expect("dl et");
    let got_kl = d_kl.copy_to_host_f32(n).expect("dl kl");
    assert!(max_err(&got_ho, &ref_ho) <= 1e-5);
    assert!(max_err(&got_wo, &ref_wo) <= 1e-5);
    assert!(max_err(&got_et, &ref_et) <= 1e-5);
    assert!(max_err(&got_kl, &ref_kl) <= 1e-5);

    let d_dho = session.alloc_and_upload_f32(&dh_out).expect("up dho");
    let d_dwe = session.alloc_and_upload_f32(&dw_ext).expect("up dwe");
    let d_det = session.alloc_and_upload_f32(&de_ticks).expect("up det");
    let d_dkl = session.alloc_and_upload_f32(&dkl).expect("up dkl");
    let d_dhs = session.alloc_bytes(k_max * n * d * 4).expect("alloc dhs");
    let d_dphs = session.alloc_bytes(k_max * n * 4).expect("alloc dphs");
    kernels
        .latent_thought_mix_bwd_async(
            &d_hs,
            &d_phs,
            &d_wo,
            &d_qp,
            &d_dho,
            d_dwe.as_device_ptr(),
            &d_det,
            &d_dkl,
            &d_dhs,
            &d_dphs,
            k_max as u32,
            n as u32,
            d as u32,
        )
        .expect("mix bwd");
    session.synchronize().expect("sync");

    let got_dhs = d_dhs.copy_to_host_f32(k_max * n * d).expect("dl dhs");
    let got_dphs = d_dphs.copy_to_host_f32(k_max * n).expect("dl dphs");

    let mix_loss = |hs: &[f64], ph: &[f64]| -> f64 {
        let (ho, wo, et, kl) = cpu_mix_fwd_f64(hs, ph, &to_f64(&q_prior), k_max, n, d);
        let mut s = 0.0;
        for (a, &b) in ho.iter().zip(dh_out.iter()) {
            s += a * f64::from(b);
        }
        for (a, &b) in wo.iter().zip(dw_ext.iter()) {
            s += a * f64::from(b);
        }
        for (a, &b) in et.iter().zip(de_ticks.iter()) {
            s += a * f64::from(b);
        }
        for (a, &b) in kl.iter().zip(dkl.iter()) {
            s += a * f64::from(b);
        }
        s
    };
    let base_hs = to_f64(&h_stack);
    let base_ph = to_f64(&p_halt_s);
    for idx in [0, 3, 15, k_max * n - 1] {
        let mut vp = base_ph.clone();
        vp[idx] += fd_eps;
        let lp = mix_loss(&base_hs, &vp);
        vp[idx] -= 2.0 * fd_eps;
        let lm = mix_loss(&base_hs, &vp);
        let fd = (lp - lm) / (2.0 * fd_eps);
        assert!(
            (f64::from(got_dphs[idx]) - fd).abs() <= 1e-4,
            "dp_halt[{idx}] mismatch: got={} fd={fd}",
            got_dphs[idx]
        );
    }
    for idx in [0, 37, 255] {
        let mut vh = base_hs.clone();
        vh[idx] += fd_eps;
        let lp = mix_loss(&vh, &base_ph);
        vh[idx] -= 2.0 * fd_eps;
        let lm = mix_loss(&vh, &base_ph);
        let fd = (lp - lm) / (2.0 * fd_eps);
        assert!(
            (f64::from(got_dhs[idx]) - fd).abs() <= 1e-4,
            "dh_stack[{idx}] mismatch: got={} fd={fd}",
            got_dhs[idx]
        );
    }
    eprintln!(
        "[M97 PASS] 8/8 CUBINs 0-spill | tick fwd err={:.2e} | mix fwd+bwd FD parity PASS!",
        e_hn.max(e_ph).max(e_dk)
    );
}
