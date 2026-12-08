//! Milestone 84 Integration Test: Single-Kernel `46.5 KiB` Static-SRAM Chunk-Checkpointed
//! Exact Second-Order Bilevel Meta-Backward (`TTT-MLP-SiLU` / `TTT-SwiGLU` × `TTT-SGD-Mom` / `TTT-Muon`)
//! — 6-Arch 0-Spill CUBIN Audit & Live RTX 2070 SUPER Parity Against FP64 Golden Oracle.

use strata_autodiff::bilevel::{
    BILEVEL_TTT_D, BilevelTttConfig, plan_bilevel_ttt_remat, ttt_living_bwd_cpu_f64,
    ttt_living_fwd_cpu_f64,
};
use strata_codegen_ptx::{PtxTarget, emit_ttt_bwd_only_ptx};
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::{CudaSession, parse_ptxas_log};

const D: usize = BILEVEL_TTT_D;

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let f = (((s >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        out.push(f * scale);
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn m84_ttt_bwd_6arch_zero_spill_cubin_audit() {
    let session = CudaSession::new(0).expect("CUDA init");
    let targets = [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm90a,
        PtxTarget::Sm100a,
    ];
    for target in targets {
        let ptx = emit_ttt_bwd_only_ptx(target).expect("emit M84 TTT Bwd PTX");
        let (cubin, log) = session
            .compile_ptx_for_target_with_opts(&ptx, target, None)
            .unwrap_or_else(|e| panic!("cuLink failed on {}: {e}", target.sm_str()));
        assert!(
            cubin.len() >= 4 && &cubin[..4] == b"\x7fELF",
            "non-ELF CUBIN on {}",
            target.sm_str()
        );
        let st = parse_ptxas_log(&log);
        println!(
            "[M84-AUDIT] {:6} | cubin={:6} B | max_regs={:3} | lmem={} B | spills={}/{} B | stack={} B",
            target.sm_str(),
            cubin.len(),
            st.max_registers,
            st.max_lmem_bytes,
            st.total_spill_stores,
            st.total_spill_loads,
            st.max_stack_frame_bytes
        );
        assert_eq!(st.max_lmem_bytes, 0, "lmem > 0 on {}", target.sm_str());
        assert_eq!(
            st.total_spill_stores,
            0,
            "spill stores > 0 on {}",
            target.sm_str()
        );
        assert_eq!(
            st.total_spill_loads,
            0,
            "spill loads > 0 on {}",
            target.sm_str()
        );
        assert_eq!(
            st.max_stack_frame_bytes,
            0,
            "stack frame > 0 on {}",
            target.sm_str()
        );
    }
}

#[test]
fn m84_ttt_bilevel_bwd_live_gpu_vs_f64_oracle_all_4_modes() {
    let session = CudaSession::new(0).expect("CUDA init");
    let lib = GpuKernelLib::load(&session).expect("GpuKernelLib");

    let bh = 2usize;
    let seq_len = 25usize; // non-multiple of b_ttt=8 & 16!
    let q = det_vec(bh * seq_len * D, 8411, 0.28);
    let k = det_vec(bh * seq_len * D, 8412, 0.28);
    let v = det_vec(bh * seq_len * D, 8413, 0.28);
    let eta: Vec<f32> = det_vec(bh * seq_len, 8414, 0.02)
        .into_iter()
        .map(|x| 0.06 + x.abs())
        .collect();
    let lam: Vec<f32> = det_vec(bh * seq_len, 8415, 0.02)
        .into_iter()
        .map(|x| 0.94 + x)
        .collect();
    let sin = det_vec(bh * 4 * D * D, 8416, 0.14);
    let dout = det_vec(bh * seq_len * D, 8417, 0.28);
    let dsout = det_vec(bh * 4 * D * D, 8418, 0.12);

    let d_q = session.alloc_and_upload_f32(&q).expect("upload q");
    let d_k = session.alloc_and_upload_f32(&k).expect("upload k");
    let d_v = session.alloc_and_upload_f32(&v).expect("upload v");
    let d_eta = session.alloc_and_upload_f32(&eta).expect("upload eta");
    let d_lam = session.alloc_and_upload_f32(&lam).expect("upload lam");
    let d_sin = session.alloc_and_upload_f32(&sin).expect("upload sin");
    let d_dout = session.alloc_and_upload_f32(&dout).expect("upload dout");
    let d_dsout = session.alloc_and_upload_f32(&dsout).expect("upload dsout");

    for &(act_mode, opt_mode, b_ttt, ckpt_stride, name) in &[
        (0u32, 0u32, 1usize, 5u32, "MLP-SiLU + SGD-Mom (b=1, S=5) "),
        (0u32, 0u32, 8usize, 2u32, "MLP-SiLU + SGD-Mom (b=8, S=2) "),
        (1u32, 0u32, 8usize, 1u32, "SwiGLU   + SGD-Mom (b=8, S=1) "),
        (0u32, 1u32, 8usize, 2u32, "MLP-SiLU + MuonNS2 (b=8, S=2) "),
        (1u32, 1u32, 16usize, 2u32, "SwiGLU   + MuonNS2 (b=16, S=2)"),
    ] {
        let cfg = BilevelTttConfig {
            bh,
            seq_len,
            b_ttt,
            act_mode,
            opt_mode,
            mu: 0.85,
        };
        let plan = plan_bilevel_ttt_remat(cfg);
        assert!(plan.bwd_static_sram_bytes <= 49_152);
        let n_ckpts = plan.n_chunks.div_ceil(ckpt_stride as usize);

        let d_out = session
            .alloc_bytes(bh * seq_len * D * 4)
            .expect("alloc out");
        let d_sout = session.alloc_bytes(bh * 4 * D * D * 4).expect("alloc sout");
        let d_ckpt = session
            .alloc_bytes(bh * n_ckpts * 4 * D * D * 4)
            .expect("alloc ckpt");
        let d_wscr = session.alloc_bytes(bh * 2 * D * D * 4).expect("alloc wscr");

        lib.ttt_living_fwd_d32_async(
            &d_q,
            &d_k,
            &d_v,
            &d_eta,
            &d_lam,
            &d_sin,
            &d_out,
            d_sout.as_device_ptr(),
            d_ckpt.as_device_ptr(),
            bh as u32,
            seq_len as u32,
            b_ttt as u32,
            act_mode,
            opt_mode,
            cfg.mu,
            ckpt_stride,
        )
        .expect("M83 fwd");

        let d_dq = session.alloc_bytes(bh * seq_len * D * 4).expect("alloc dq");
        let d_dk = session.alloc_bytes(bh * seq_len * D * 4).expect("alloc dk");
        let d_dv = session.alloc_bytes(bh * seq_len * D * 4).expect("alloc dv");
        let d_deta = session.alloc_bytes(bh * seq_len * 4).expect("alloc deta");
        let d_dlam = session.alloc_bytes(bh * seq_len * 4).expect("alloc dlam");
        let d_dsin = session.alloc_bytes(bh * 4 * D * D * 4).expect("alloc dsin");

        lib.ttt_living_bwd_d32_async(
            &d_q,
            &d_k,
            &d_v,
            &d_eta,
            &d_lam,
            &d_ckpt,
            &d_dout,
            d_dsout.as_device_ptr(),
            &d_dq,
            &d_dk,
            &d_dv,
            &d_deta,
            &d_dlam,
            d_dsin.as_device_ptr(),
            &d_wscr,
            bh as u32,
            seq_len as u32,
            b_ttt as u32,
            act_mode,
            opt_mode,
            cfg.mu,
            ckpt_stride,
        )
        .expect("M84 bwd");
        session.synchronize().expect("sync");

        let g_dq = d_dq.copy_to_host_f32(bh * seq_len * D).expect("dl dq");
        let g_dk = d_dk.copy_to_host_f32(bh * seq_len * D).expect("dl dk");
        let g_dv = d_dv.copy_to_host_f32(bh * seq_len * D).expect("dl dv");
        let g_deta = d_deta.copy_to_host_f32(bh * seq_len).expect("dl deta");
        let g_dlam = d_dlam.copy_to_host_f32(bh * seq_len).expect("dl dlam");
        let g_dsin = d_dsin.copy_to_host_f32(bh * 4 * D * D).expect("dl dsin");

        let (_ref_out, _ref_sout, ref_ckpt) =
            ttt_living_fwd_cpu_f64(&q, &k, &v, &eta, &lam, &sin, cfg);
        let ref_g =
            ttt_living_bwd_cpu_f64(&q, &k, &v, &eta, &lam, &ref_ckpt, &dout, Some(&dsout), cfg);

        let e_q = max_abs_diff(&g_dq, &ref_g.dq);
        let e_k = max_abs_diff(&g_dk, &ref_g.dk);
        let e_v = max_abs_diff(&g_dv, &ref_g.dv);
        let e_e = max_abs_diff(&g_deta, &ref_g.deta);
        let e_l = max_abs_diff(&g_dlam, &ref_g.dlambda);
        let e_s = max_abs_diff(&g_dsin, &ref_g.dstate_in);
        println!(
            "[M84-PARITY] {name} | dQ={e_q:.2e} dK={e_k:.2e} dV={e_v:.2e} dEta={e_e:.2e} dLam={e_l:.2e} dW0={e_s:.2e}"
        );
        let tol = if opt_mode == 1 { 5e-5 } else { 1e-5 };
        assert!(e_q <= tol, "[{name}] dQ err={e_q}");
        assert!(e_k <= tol, "[{name}] dK err={e_k}");
        assert!(e_v <= tol, "[{name}] dV err={e_v}");
        assert!(e_e <= tol, "[{name}] dEta err={e_e}");
        assert!(e_l <= tol, "[{name}] dLam err={e_l}");
        assert!(e_s <= tol, "[{name}] dW0 err={e_s}");
    }
}
