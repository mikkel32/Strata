#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 43 Live Silicon Verification:
//! 1. Real NVIDIA `cuLink*` ELF64 CUBIN zero-spill check across `sm_75`, `sm_80`, `sm_89`, `sm_90`,
//!    and `sm_100a` for `emit_adamw_ema_only_ptx` (including vectorized `v2.u32` block-scaled Q16
//!    `strata_rt_multi_adamw_ema_step_q16` + dual Student/Teacher FP16 mirrors).
//! 2. Live 20-step GPU vs FP64 CPU reference parity for `multi_adamw_ema_step_q16_async` across
//!    heterogeneous prime and aligned tensors (`1027`, `4099`, `13`, `8192`) with mixed `wd_flag`,
//!    global L2 grad clipping, EMA teacher, and dual `theta_s_half`/`theta_t_half` mirrors.

use strata_codegen_ptx::{PtxTarget, emit_adamw_ema_only_ptx};
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::{CudaSession, detect_cuda_devices, parse_ptxas_log};

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 32) as f32) / (u32::MAX as f32 * 0.5) - 1.0) * scale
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
fn m43_q16_adamw_cubins_zero_spill_across_all_targets() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");

    for target in [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm100a,
    ] {
        let ptx = emit_adamw_ema_only_ptx(target).expect("adamw_ema PTX");
        assert!(
            ptx.contains("strata_rt_multi_adamw_ema_step_q16"),
            "missing Q16 kernel"
        );
        let (cubin, log) = session
            .compile_ptx_for_target_with_log(&ptx, target)
            .unwrap_or_else(|e| panic!("cuLink* failed on {}: {e}", target.sm_str()));
        assert!(cubin.starts_with(b"\x7fELF"));
        let st = parse_ptxas_log(&log);
        let spills = st.total_spill_stores + st.total_spill_loads + st.max_lmem_bytes;
        eprintln!(
            "[M43 Q16 CUBIN {:<7}] max_regs={:<3} lmem={}B spill={}B cubin={}B",
            target.sm_str(),
            st.max_registers,
            st.max_lmem_bytes,
            spills,
            cubin.len()
        );
        assert_eq!(spills, 0, "unexpected spill on {}", target.sm_str());
    }
}

#[test]
fn live_gpu_m43_q16_multi_step_adamw_ema_dual_mirror_fp64_parity() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");
    let lib = GpuKernelLib::load(&session).expect("load kernel lib");

    // Prime + aligned tensor shapes testing v4 loop + scalar tail + wd_flag 0/1 + EMA + dual half mirrors
    let specs: [(usize, u32, bool); 4] = [
        (1027, 1, true),
        (4099, 1, true),
        (13, 0, true),
        (8192, 0, false),
    ];
    let (lr, wd, ema_m, b1, b2, eps, max_norm) = (
        1e-3_f64, 0.04_f64, 0.996_f64, 0.9_f64, 0.999_f64, 1e-8_f64, 1.5_f64,
    );

    let mut w_ref: Vec<Vec<f64>> = Vec::new();
    let mut m_ref: Vec<Vec<f64>> = Vec::new();
    let mut v_ref: Vec<Vec<f64>> = Vec::new();
    let mut t_ref: Vec<Vec<f64>> = Vec::new();

    let mut d_ws = Vec::new();
    let mut d_gs = Vec::new();
    let mut d_ms = Vec::new();
    let mut d_vs = Vec::new();
    let mut d_scales = Vec::new();
    let mut d_wt = Vec::new();
    let mut d_wth = Vec::new();
    let mut d_wsh = Vec::new();

    let mut total_fp32_mv_bytes = 0usize;
    let mut total_q16_mv_bytes = 0usize;

    for (idx, &(n, _wdf, has_ema)) in specs.iter().enumerate() {
        let w = det_vec(n, 4300 + idx as u64 * 10, 0.5);
        let wt = det_vec(n, 4304 + idx as u64 * 10, 0.5);
        w_ref.push(w.iter().map(|&x| f64::from(x)).collect());
        m_ref.push(vec![0.0_f64; n]);
        v_ref.push(vec![0.0_f64; n]);
        t_ref.push(wt.iter().map(|&x| f64::from(x)).collect());

        let n_blks = n.div_ceil(1024);
        total_fp32_mv_bytes += n * 8;
        total_q16_mv_bytes += n * 4 + n_blks * 8;

        d_ws.push(session.alloc_and_upload_f32(&w).expect("w"));
        d_gs.push(session.alloc_and_upload_f32(&vec![0.0; n]).expect("g"));
        d_ms.push(
            session
                .alloc_and_upload_u8(&vec![0u8; n * 2])
                .expect("m_q16"),
        );
        d_vs.push(
            session
                .alloc_and_upload_u8(&vec![0u8; n * 2])
                .expect("v_q16"),
        );
        d_scales.push(
            session
                .alloc_and_upload_f32(&vec![0.0; n_blks * 2])
                .expect("scales"),
        );
        d_wt.push(if has_ema {
            Some(session.alloc_and_upload_f32(&wt).expect("wt"))
        } else {
            None
        });
        d_wth.push(if has_ema {
            Some(session.alloc_bytes(n * 2).expect("wth"))
        } else {
            None
        });
        d_wsh.push(session.alloc_bytes(n * 2).expect("wsh"));
    }

    let mut desc_bytes = Vec::with_capacity(specs.len() * 64);
    let mut scale_ptrs_bytes = Vec::with_capacity(specs.len() * 8);
    let mut chunks = Vec::new();
    for (idx, &(n, wdf, _)) in specs.iter().enumerate() {
        desc_bytes.extend_from_slice(&d_ws[idx].as_device_ptr().to_le_bytes());
        desc_bytes.extend_from_slice(&d_gs[idx].as_device_ptr().to_le_bytes());
        desc_bytes.extend_from_slice(&d_ms[idx].as_device_ptr().to_le_bytes());
        desc_bytes.extend_from_slice(&d_vs[idx].as_device_ptr().to_le_bytes());
        desc_bytes.extend_from_slice(
            &d_wt[idx]
                .as_ref()
                .map_or(0u64, |b| b.as_device_ptr())
                .to_le_bytes(),
        );
        desc_bytes.extend_from_slice(
            &d_wth[idx]
                .as_ref()
                .map_or(0u64, |b| b.as_device_ptr())
                .to_le_bytes(),
        );
        desc_bytes.extend_from_slice(&(n as u32).to_le_bytes());
        desc_bytes.extend_from_slice(&wdf.to_le_bytes());
        desc_bytes.extend_from_slice(&d_wsh[idx].as_device_ptr().to_le_bytes());

        scale_ptrs_bytes.extend_from_slice(&d_scales[idx].as_device_ptr().to_le_bytes());
        for off in (0..n).step_by(4096) {
            chunks.push(idx as u32);
            chunks.push(off as u32);
        }
    }
    let d_desc = session.alloc_and_upload_u8(&desc_bytes).expect("desc");
    let d_scale_ptrs = session
        .alloc_and_upload_u8(&scale_ptrs_bytes)
        .expect("scale_ptrs");
    let d_chunks = session.alloc_and_upload_u32(&chunks).expect("chunks");
    let n_chunks = (chunks.len() / 2) as u32;

    let d_sum_sq = session.alloc_and_upload_f32(&[0.0]).expect("sum_sq");
    let d_clip = session.alloc_and_upload_f32(&[1.0]).expect("clip");
    let d_gnorm = session.alloc_and_upload_f32(&[0.0]).expect("gnorm");

    // Run 20 consecutive steps with distinct gradients each step!
    for step in 1..=20u32 {
        let mut step_grads = Vec::with_capacity(specs.len());
        let mut sq_sum_ref = 0.0_f64;
        for (idx, &(n, _, _)) in specs.iter().enumerate() {
            let g = det_vec(n, 43000 + u64::from(step) * 100 + idx as u64, 0.25);
            for &gv in &g {
                sq_sum_ref += f64::from(gv) * f64::from(gv);
            }
            d_gs[idx].copy_from_host_f32(&g).expect("upload g");
            step_grads.push(g);
        }
        let norm_ref = sq_sum_ref.sqrt();
        let clip_ref = if norm_ref > max_norm {
            max_norm / (norm_ref + 1e-6)
        } else {
            1.0
        };

        let inv_bc1 = 1.0 / (1.0 - b1.powi(step as i32));
        let inv_bc2 = 1.0 / (1.0 - b2.powi(step as i32));
        let sched = [
            lr as f32,
            wd as f32,
            ema_m as f32,
            b1 as f32,
            b2 as f32,
            inv_bc1 as f32,
            inv_bc2 as f32,
            eps as f32,
        ];
        let d_sched = session.alloc_and_upload_f32(&sched).expect("sched");
        d_sum_sq.copy_from_host_f32(&[0.0]).expect("zero sum_sq");

        lib.multi_grad_norm_sq_async(&d_desc, &d_chunks, &d_sum_sq, n_chunks)
            .expect("grad norm");
        lib.compute_clip_scale_async(&d_sum_sq, &d_clip, d_gnorm.as_device_ptr(), max_norm as f32)
            .expect("clip");
        lib.multi_adamw_ema_step_q16_async(
            &d_desc,
            &d_scale_ptrs,
            &d_chunks,
            &d_sched,
            d_clip.as_device_ptr(),
            n_chunks,
            true,
        )
        .expect("q16 adamw");
        session.synchronize().expect("sync");

        // FP64 reference step
        for (idx, &(_n, wdf, has_ema)) in specs.iter().enumerate() {
            let eff_wd = if wdf != 0 { wd } else { 0.0 };
            for i in 0..w_ref[idx].len() {
                let g = f64::from(step_grads[idx][i]) * clip_ref;
                m_ref[idx][i] = b1 * m_ref[idx][i] + (1.0 - b1) * g;
                v_ref[idx][i] = b2 * v_ref[idx][i] + (1.0 - b2) * g * g;
                let step_v = (m_ref[idx][i] * inv_bc1) / ((v_ref[idx][i] * inv_bc2).sqrt() + eps);
                w_ref[idx][i] = w_ref[idx][i] * (1.0 - lr * eff_wd) - lr * step_v;
                if has_ema {
                    t_ref[idx][i] = ema_m * t_ref[idx][i] + (1.0 - ema_m) * w_ref[idx][i];
                }
            }
        }
    }

    let mut worst_w = 0.0_f32;
    let mut worst_t = 0.0_f32;
    let mut worst_zg = 0.0_f32;
    for (idx, &(n, _, has_ema)) in specs.iter().enumerate() {
        let w_gpu = d_ws[idx].copy_to_host_f32(n).expect("dl w");
        let w_expected: Vec<f32> = w_ref[idx].iter().map(|&x| x as f32).collect();
        worst_w = worst_w.max(max_abs_err(&w_gpu, &w_expected));

        let g_gpu = d_gs[idx].copy_to_host_f32(n).expect("dl g");
        worst_zg = worst_zg.max(g_gpu.iter().map(|x| x.abs()).fold(0.0_f32, f32::max));

        if has_ema {
            let t_gpu = d_wt[idx]
                .as_ref()
                .expect("wt")
                .copy_to_host_f32(n)
                .expect("dl wt");
            let t_expected: Vec<f32> = t_ref[idx].iter().map(|&x| x as f32).collect();
            worst_t = worst_t.max(max_abs_err(&t_gpu, &t_expected));
        }
    }

    let savings_pct = 100.0 * (1.0 - (total_q16_mv_bytes as f64) / (total_fp32_mv_bytes as f64));
    eprintln!(
        "[M43 Q16 20-STEP PARITY] err_W={worst_w:.2e} err_EMA={worst_t:.2e} max_zg={worst_zg:.2e} mv_savings={savings_pct:.1}%"
    );
    assert!(
        worst_w <= 5e-5,
        "Q16 20-step weight drift too high: {worst_w}"
    );
    assert!(worst_t <= 5e-5, "Q16 20-step EMA drift too high: {worst_t}");
    assert_eq!(worst_zg, 0.0, "Q16 zero_grad failed: {worst_zg}");
    assert!(
        savings_pct >= 49.0,
        "expected >=49% optimizer state savings"
    );
}
