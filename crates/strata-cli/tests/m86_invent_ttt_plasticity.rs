//! Milestone 86 Integration Test — Meta-Invention (`strata invent --mode ttt-plasticity`):
//! 6-Arch (`sm_75..sm_100a`) 0-Spill ELF64 CUBIN Audit for Generalized Plasticity Fwd+Bwd
//! + Canonicalized Candidate Generation & `.str` TensorIR Verification + Live GPU Smoke.

use strata_codegen_ptx::{PtxTarget, emit_ttt_plastic_only_ptx};
use strata_invent::{TttPlasticityGenerator, compile_ttt_plasticity_str};
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::{CudaSession, parse_ptxas_log};

#[test]
fn m86_ttt_plastic_6arch_zero_spill_cubins() {
    let session = CudaSession::new(0).expect("CUDA device 0 required");
    for target in [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm90a,
        PtxTarget::Sm100a,
    ] {
        let ptx = emit_ttt_plastic_only_ptx(target).expect("emit M86 plastic PTX");
        let (cubin, log) = session
            .compile_ptx_for_target_with_opts(&ptx, target, None)
            .unwrap_or_else(|e| panic!("cuLink failed on {}: {e}", target.sm_str()));
        assert!(cubin.len() >= 4 && &cubin[..4] == b"\x7fELF");
        let st = parse_ptxas_log(&log);
        println!(
            "[M86-AUDIT] {:6} | cubin={:6} B | max_regs={:3} | lmem={} B | spills={}/{} B | stack={} B",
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
            "spill stores on {}",
            target.sm_str()
        );
        assert_eq!(
            st.total_spill_loads,
            0,
            "spill loads on {}",
            target.sm_str()
        );
        assert_eq!(
            st.max_stack_frame_bytes,
            0,
            "stack frame on {}",
            target.sm_str()
        );
    }
}

#[test]
fn m86_plasticity_space_generation_and_live_gpu_exec() {
    let mut generator = TttPlasticityGenerator::new(86_2026);
    let cands = generator.generate_unique(64);
    assert_eq!(cands.len(), 64);
    for eq in cands.iter().take(6) {
        let (src, module) = compile_ttt_plasticity_str(eq).expect("compile plasticity .str");
        assert!(src.contains("fn genesis_plasticity_step"));
        assert_eq!(module.functions.len(), 1);
    }

    // Live GPU forward+backward execution on a full 4-axis hybrid plasticity rule!
    let session = CudaSession::new(0).expect("CUDA device 0");
    let lib = GpuKernelLib::load(&session).expect("GpuKernelLib");
    let bh = 2usize;
    let t = 16usize;
    let d = 32usize;
    let q = vec![0.15_f32; bh * t * d];
    let k = vec![0.20_f32; bh * t * d];
    let v = vec![0.35_f32; bh * t * d];
    let eta = vec![0.08_f32; bh * t];
    let lam = vec![0.96_f32; bh * t];
    let sin = vec![0.05_f32; bh * 4 * d * d];
    let dout = vec![0.10_f32; bh * t * d];

    let dq_b = session.alloc_and_upload_f32(&q).expect("q");
    let dk_b = session.alloc_and_upload_f32(&k).expect("k");
    let dv_b = session.alloc_and_upload_f32(&v).expect("v");
    let de_b = session.alloc_and_upload_f32(&eta).expect("eta");
    let dl_b = session.alloc_and_upload_f32(&lam).expect("lam");
    let ds_b = session.alloc_and_upload_f32(&sin).expect("sin");
    let do_b = session.alloc_and_upload_f32(&dout).expect("dout");

    let out_b = session.alloc_bytes(bh * t * d * 4).expect("out");
    let sout_b = session.alloc_bytes(bh * 4 * d * d * 4).expect("sout");
    let ckpt_b = session.alloc_bytes(bh * 2 * 4 * d * d * 4).expect("ckpt");
    let wscr_b = session.alloc_bytes(bh * 2 * d * d * 4).expect("wscr");

    let gdq = session.alloc_bytes(bh * t * d * 4).expect("dq");
    let gdk = session.alloc_bytes(bh * t * d * 4).expect("dk");
    let gdv = session.alloc_bytes(bh * t * d * 4).expect("dv");
    let gde = session.alloc_bytes(bh * t * 4).expect("de");
    let gdl = session.alloc_bytes(bh * t * 4).expect("dl");
    let gds = session.alloc_bytes(bh * 4 * d * d * 4).expect("ds");

    lib.ttt_plastic_fwd_d32_async(
        &dq_b,
        &dk_b,
        &dv_b,
        &de_b,
        &dl_b,
        &ds_b,
        &out_b,
        sout_b.as_device_ptr(),
        ckpt_b.as_device_ptr(),
        bh as u32,
        t as u32,
        8,
        1, // SwiGLU
        1,
        0.70,
        1.25, // tanh error clip
        1.20, // surprise LR
        1.50,
        0.35, // hybrid spectral
        0.75, // dual-synapse anchor
    )
    .expect("M86 plastic fwd");
    lib.ttt_plastic_bwd_d32_async(
        &dq_b,
        &dk_b,
        &dv_b,
        &de_b,
        &dl_b,
        &ds_b,
        &ckpt_b,
        &do_b,
        0,
        &gdq,
        &gdk,
        &gdv,
        &gde,
        &gdl,
        gds.as_device_ptr(),
        &wscr_b,
        bh as u32,
        t as u32,
        8,
        1,
        1,
        0.70,
        1.25,
        1.20,
        1.50,
        0.35,
        0.75,
    )
    .expect("M86 plastic bwd");
    session.synchronize().expect("sync");

    let h_out = out_b.copy_to_host_f32(bh * t * d).expect("dl out");
    let h_gds = gds.copy_to_host_f32(bh * 4 * d * d).expect("dl gds");
    assert!(h_out.iter().all(|x| x.is_finite()));
    assert!(h_gds.iter().all(|x| x.is_finite()));
    assert!(h_gds.iter().any(|x| x.abs() > 1e-6));
}
