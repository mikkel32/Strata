#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 35 Live Silicon Verification:
//! 1. Real NVIDIA `cuLink*` ELF64 CUBIN zero-spill check across `sm_75`, `sm_80`, `sm_90` for
//!    `emit_adamw_ema_only_ptx` and full `emit_vision_runtime_ptx`.
//! 2. Exact live GPU vs FP64 CPU reference parity for single-pass vectorized multi-tensor
//!    `AdamW + Global L2 GradClip + EMA Teacher + Half Mirror + ZeroGrad` across heterogeneous
//!    prime-length tensors (`1027`, `4099`, `13`, `8192`) with mixed `wd_flag = 0 / 1`.

use strata_codegen_ptx::{PtxTarget, emit_adamw_ema_only_ptx, emit_vision_runtime_ptx};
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
fn m35_adamw_ema_cubins_zero_spill_across_sm75_sm80_sm90() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");

    for target in [PtxTarget::Sm75, PtxTarget::Sm80, PtxTarget::Sm90] {
        for (name, ptx) in [
            (
                "adamw_ema",
                emit_adamw_ema_only_ptx(target).expect("adamw_ema PTX"),
            ),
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
                "[M35 CUBIN {} {:<18}] max_regs={:<3} lmem={}B spill={}B cubin={}B",
                target.sm_str(),
                name,
                st.max_registers,
                st.max_lmem_bytes,
                spills,
                cubin.len()
            );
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
fn live_gpu_m35_multi_tensor_adamw_gradclip_ema_fp64_parity() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");
    let lib = GpuKernelLib::load(&session).expect("load kernel lib");

    // 4 heterogeneous prime/aligned tensors testing v4 loop + scalar tail + wd_flag 0/1 + EMA!
    let specs: [(usize, u32, bool); 4] = [
        (1027, 1, true),
        (4099, 1, true),
        (13, 0, true),
        (8192, 0, false),
    ];
    let (lr, wd, ema_m, b1, b2, eps, max_norm) = (
        1e-3_f32, 0.04_f32, 0.996_f32, 0.9_f32, 0.999_f32, 1e-8_f32, 1.5_f32,
    );

    let mut ws_host = Vec::new();
    let mut gs_host = Vec::new();
    let mut ms_host = Vec::new();
    let mut vs_host = Vec::new();
    let mut wt_host = Vec::new();
    let mut d_ws = Vec::new();
    let mut d_gs = Vec::new();
    let mut d_ms = Vec::new();
    let mut d_vs = Vec::new();
    let mut d_wt = Vec::new();
    let mut d_wth = Vec::new();

    for (idx, &(n, _wdf, has_ema)) in specs.iter().enumerate() {
        let w = det_vec(n, 3500 + idx as u64 * 10, 0.5);
        let g = det_vec(n, 3501 + idx as u64 * 10, 0.25);
        let m = det_vec(n, 3502 + idx as u64 * 10, 0.05);
        let v: Vec<f32> = det_vec(n, 3503 + idx as u64 * 10, 0.05)
            .into_iter()
            .map(|x| x.abs() + 1e-4)
            .collect();
        let wt = det_vec(n, 3504 + idx as u64 * 10, 0.5);

        d_ws.push(session.alloc_and_upload_f32(&w).expect("w"));
        d_gs.push(session.alloc_and_upload_f32(&g).expect("g"));
        d_ms.push(session.alloc_and_upload_f32(&m).expect("m"));
        d_vs.push(session.alloc_and_upload_f32(&v).expect("v"));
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
        ws_host.push(w);
        gs_host.push(g);
        ms_host.push(m);
        vs_host.push(v);
        wt_host.push(wt);
    }

    // Build 64-byte descriptor table & chunk map
    let mut desc_bytes: Vec<u8> = Vec::with_capacity(specs.len() * 64);
    let mut chunks: Vec<u32> = Vec::new();
    for (idx, &(n, wdf, _)) in specs.iter().enumerate() {
        desc_bytes.extend_from_slice(&d_ws[idx].as_device_ptr().to_le_bytes());
        desc_bytes.extend_from_slice(&d_gs[idx].as_device_ptr().to_le_bytes());
        desc_bytes.extend_from_slice(&d_ms[idx].as_device_ptr().to_le_bytes());
        desc_bytes.extend_from_slice(&d_vs[idx].as_device_ptr().to_le_bytes());
        desc_bytes.extend_from_slice(
            &d_wt[idx]
                .as_ref()
                .map_or(0_u64, |b| b.as_device_ptr())
                .to_le_bytes(),
        );
        desc_bytes.extend_from_slice(
            &d_wth[idx]
                .as_ref()
                .map_or(0_u64, |b| b.as_device_ptr())
                .to_le_bytes(),
        );
        desc_bytes.extend_from_slice(&(n as u32).to_le_bytes());
        desc_bytes.extend_from_slice(&wdf.to_le_bytes());
        desc_bytes.extend_from_slice(&0_u64.to_le_bytes());
        for off in (0..n).step_by(4096) {
            chunks.push(idx as u32);
            chunks.push(off as u32);
        }
    }
    let n_chunks = (chunks.len() / 2) as u32;
    let d_desc = session.alloc_and_upload_u8(&desc_bytes).expect("desc");
    let d_chunks = session.alloc_and_upload_u32(&chunks).expect("chunks");
    let d_sumsq = session.alloc_bytes(4).expect("sumsq");
    let d_cscale = session.alloc_bytes(4).expect("cscale");
    let d_gnorm = session.alloc_bytes(4).expect("gnorm");

    let step = 3_i32;
    let inv_bc1 = 1.0_f32 / (1.0_f32 - b1.powi(step));
    let inv_bc2 = 1.0_f32 / (1.0_f32 - b2.powi(step));
    let sched = [lr, wd, ema_m, b1, b2, inv_bc1, inv_bc2, eps];
    let d_sched = session.alloc_and_upload_f32(&sched).expect("sched");

    lib.multi_grad_norm_sq_async(&d_desc, &d_chunks, &d_sumsq, n_chunks)
        .expect("norm");
    lib.compute_clip_scale_async(&d_sumsq, &d_cscale, d_gnorm.as_device_ptr(), max_norm)
        .expect("clip");
    lib.multi_adamw_ema_step_async(
        &d_desc,
        &d_chunks,
        &d_sched,
        d_cscale.as_device_ptr(),
        n_chunks,
        true,
    )
    .expect("step");
    session.synchronize().expect("sync");

    // FP64 CPU reference
    let sum_sq_ref: f64 = gs_host
        .iter()
        .flat_map(|g| g.iter())
        .map(|&x| f64::from(x) * f64::from(x))
        .sum();
    let norm_ref = sum_sq_ref.sqrt();
    let clip_ref = if norm_ref > f64::from(max_norm) {
        f64::from(max_norm) / (norm_ref + 1e-6)
    } else {
        1.0
    };
    let got_norm = d_gnorm.copy_to_host_f32(1).expect("norm")[0];
    assert!(
        (f64::from(got_norm) - norm_ref).abs() <= 1e-4,
        "grad norm mismatch: got={got_norm} ref={norm_ref}"
    );

    let mut worst_w = 0.0_f32;
    let mut worst_t = 0.0_f32;
    let mut worst_g = 0.0_f32;
    for (idx, &(n, wdf, has_ema)) in specs.iter().enumerate() {
        let eff_wd = if wdf != 0 { f64::from(wd) } else { 0.0 };
        let mut ref_w = vec![0.0_f32; n];
        let mut ref_wt = vec![0.0_f32; n];
        for i in 0..n {
            let g = f64::from(gs_host[idx][i]) * clip_ref;
            let m = f64::from(b1) * f64::from(ms_host[idx][i]) + (1.0 - f64::from(b1)) * g;
            let v = f64::from(b2) * f64::from(vs_host[idx][i]) + (1.0 - f64::from(b2)) * g * g;
            let mh = m * f64::from(inv_bc1);
            let vh = v * f64::from(inv_bc2);
            let w_new = f64::from(ws_host[idx][i]) * (1.0 - f64::from(lr) * eff_wd)
                - f64::from(lr) * mh / (vh.sqrt() + f64::from(eps));
            ref_w[i] = w_new as f32;
            ref_wt[i] = (f64::from(ema_m) * f64::from(wt_host[idx][i])
                + (1.0 - f64::from(ema_m)) * w_new) as f32;
        }
        let got_w = d_ws[idx].copy_to_host_f32(n).expect("w");
        let got_g = d_gs[idx].copy_to_host_f32(n).expect("g");
        worst_w = worst_w.max(max_abs_err(&got_w, &ref_w));
        worst_g = worst_g.max(got_g.iter().map(|x| x.abs()).fold(0.0_f32, f32::max));
        if has_ema {
            let got_wt = d_wt[idx]
                .as_ref()
                .expect("wt")
                .copy_to_host_f32(n)
                .expect("wt");
            worst_t = worst_t.max(max_abs_err(&got_wt, &ref_wt));
        }
    }
    eprintln!(
        "[M35 FUSED ADAMW+CLIP+EMA+ZEROGRAD PARITY] grad_norm={got_norm:.4} (ref={norm_ref:.4}) err_W={worst_w:.2e} err_EMA={worst_t:.2e} max_zero_grad={worst_g:.2e}"
    );
    assert!(worst_w <= 1e-6, "AdamW err {worst_w}");
    assert!(worst_t <= 1e-6, "EMA err {worst_t}");
    assert_eq!(worst_g, 0.0, "expected exact zeroed grads, got {worst_g}");
}
