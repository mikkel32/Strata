//! Milestone 81 Integration Test: On-the-Fly Procedural Weight Synthesis
//! - Verified `TensorIR -> TensorIR` `lower_procedural_weights` pass (`DType::ProceduralWeight`).
//! - Real NVIDIA `cuLink*` ELF64 CUBIN 0-spill compilation across ALL 6 SM targets (`sm_75..sm_100a`).
//! - Live RTX 2070 SUPER GPU-vs-CPU golden oracle parity (FP32 fwd, FP16-factor fwd, exact on-the-fly
//!   Micro-Hash `dX` and `dTheta` backward).
//! - Live `4096 × 4096` (`1.258 MiB` FP16 factors = `25.44×` smaller than `32.00 MiB` FP16 dense) timing.

use strata_codegen_ptx::{PtxTarget, emit_procedural_gemm_only_ptx};
use strata_ir::{Op, lower_program, verify};
use strata_opt::{
    ProceduralWeightConfig, ProceduralWeightParams, bp_f32_to_f16_bits, lower_procedural_weights,
    procedural_gemm_bwd_cpu, procedural_gemm_fwd_cpu,
};
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::{CudaEvent, CudaSession, CudaStream, parse_ptxas_log};
use strata_syntax::parse;
use strata_types::{DType, check_program};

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

fn pack_f16_to_u32(xs: &[f32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(xs.len().div_ceil(2));
    let mut i = 0;
    while i < xs.len() {
        let lo = u32::from(bp_f32_to_f16_bits(xs[i]));
        let hi = if i + 1 < xs.len() {
            u32::from(bp_f32_to_f16_bits(xs[i + 1]))
        } else {
            0
        };
        out.push(lo | (hi << 16));
        i += 2;
    }
    out
}

#[test]
fn m81_ir_pass_and_6arch_zero_spill_cubins() {
    // 1. Verified TensorIR pass rewriting 2D HBM weight -> DType::ProceduralWeight + register unpack
    let src = r#"
        fn proj(
            x_hbm: Tensor<f32, [4, 64], HBM>,
            w_hbm: Tensor<f32, [64, 64], HBM>,
        ) -> Tensor<f32, [4, 64], HBM> {
            let x = load_reg(load_sram(x_hbm));
            let w = load_reg(load_sram(w_hbm));
            return store_hbm(store_sram(matmul(x, w)));
        }
    "#;
    let ast = parse(src).expect("parse procedural test program");
    let typed = check_program(&ast).expect("typecheck procedural test program");
    let module = lower_program(&typed).expect("lower to TensorIR");
    verify(&module).expect("verify base TensorIR");

    let (proc_mod, rewritten) =
        lower_procedural_weights(&module, 16, 64, 12).expect("lower_procedural_weights");
    verify(&proc_mod).expect("verify procedural TensorIR");
    assert_eq!(rewritten, 1, "expected 1 rewritten 2D HBM weight param");

    let mut found_proc_dtype = false;
    let mut found_unpack = false;
    for (_, func) in proc_mod.functions.iter() {
        for p in &func.params {
            if let Some(tty) = proc_mod.type_of(p.ty)
                && matches!(
                    tty.dtype,
                    DType::ProceduralWeight {
                        kron_terms: 16,
                        rank: 64,
                        hash_bits: 12
                    }
                )
            {
                found_proc_dtype = true;
            }
        }
        for (_, inst) in func.insts.iter() {
            if matches!(inst.op, Op::UnpackSubByte { .. }) {
                found_unpack = true;
            }
        }
    }
    assert!(
        found_proc_dtype,
        "missing DType::ProceduralWeight in lowered IR"
    );
    assert!(
        found_unpack,
        "missing register-tier Op::UnpackSubByte in lowered IR"
    );

    // 2. Real NVIDIA cuLink* 0-spill ELF64 CUBIN compilation across ALL 6 SM targets
    let session = CudaSession::new(0).expect("CUDA device 0 required for M81");
    let targets = [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm90a,
        PtxTarget::Sm100a,
    ];
    for target in targets {
        let ptx = emit_procedural_gemm_only_ptx(target).expect("emit procedural PTX");
        let (cubin, log) = session
            .compile_ptx_for_target_with_opts(&ptx, target, None)
            .unwrap_or_else(|e| panic!("cuLink failed on {}: {e}", target.sm_str()));
        assert!(
            cubin.len() >= 4 && &cubin[..4] == b"\x7fELF",
            "expected ELF64 CUBIN for {}",
            target.sm_str()
        );
        let st = parse_ptxas_log(&log);
        println!(
            "[M81 6-Arch] {}: {} bytes ELF64, max_regs={}, lmem={}B, spills={}/{}B, stack={}B",
            target.sm_str(),
            cubin.len(),
            st.max_registers,
            st.max_lmem_bytes,
            st.total_spill_stores,
            st.total_spill_loads,
            st.max_stack_frame_bytes
        );
        assert_eq!(
            st.max_lmem_bytes,
            0,
            "lmem spill on {}: {log}",
            target.sm_str()
        );
        assert_eq!(
            st.total_spill_stores,
            0,
            "spill stores on {}: {log}",
            target.sm_str()
        );
        assert_eq!(
            st.total_spill_loads,
            0,
            "spill loads on {}: {log}",
            target.sm_str()
        );
        assert_eq!(
            st.max_stack_frame_bytes,
            0,
            "stack frame spill on {}: {log}",
            target.sm_str()
        );
    }
}

#[test]
fn m81_gpu_vs_cpu_oracle_parity_and_4096_live_latency() {
    let session = CudaSession::new(0).expect("CUDA device 0 required");
    let kernels = GpuKernelLib::load(&session).expect("load GpuKernelLib");

    // 1. Exact GPU vs CPU FP64 golden oracle parity across multiple M (including non-multiple-of-4)
    let cfg = ProceduralWeightConfig {
        n1: 8,
        n2: 16, // N = 128
        k1: 8,
        k2: 16, // K = 128
        kron_terms: 4,
        rank: 16,
        hash_bits: 8, // H = 256 floats (64 vec4)
        gamma: 0.25,
        enable_fwht: false,
    };
    let params = ProceduralWeightParams {
        config: cfg,
        a: det_vec(cfg.kron_terms * cfg.n1 * cfg.k1, 11, 0.2),
        b: det_vec(cfg.kron_terms * cfg.n2 * cfg.k2, 22, 0.2),
        u: det_vec(cfg.n() * cfg.rank, 33, 0.2),
        v: det_vec(cfg.k() * cfg.rank, 44, 0.2),
        theta: det_vec(cfg.hash_table_len(), 55, 0.25),
    };

    for m in [1usize, 3, 7] {
        let x = det_vec(m * cfg.k(), 100 + m as u64, 0.4);
        let dy = det_vec(m * cfg.n(), 200 + m as u64, 0.4);
        let y_cpu = procedural_gemm_fwd_cpu(&x, m, &params).expect("cpu fwd");

        let d_x = session.alloc_and_upload_f32(&x).expect("up x");
        let d_a = session.alloc_and_upload_f32(&params.a).expect("up a");
        let d_b = session.alloc_and_upload_f32(&params.b).expect("up b");
        let d_u = session.alloc_and_upload_f32(&params.u).expect("up u");
        let d_v = session.alloc_and_upload_f32(&params.v).expect("up v");
        let d_t = session
            .alloc_and_upload_f32(&params.theta)
            .expect("up theta");
        let d_z = session
            .alloc_bytes(m * cfg.kron_terms * cfg.k1 * cfg.n2 * 4)
            .expect("alloc z");
        let d_h = session.alloc_bytes(m * cfg.rank * 4).expect("alloc h");
        let d_y = session.alloc_bytes(m * cfg.n() * 4).expect("alloc y");

        // FP32 factors exact forward
        kernels
            .procedural_gemm_fwd_async(
                &d_x,
                &d_a,
                &d_b,
                &d_u,
                &d_v,
                &d_t,
                &d_z,
                &d_h,
                &d_y,
                m as u32,
                cfg.n1 as u32,
                cfg.n2 as u32,
                cfg.k1 as u32,
                cfg.k2 as u32,
                cfg.kron_terms as u32,
                cfg.rank as u32,
                cfg.hash_table_len() as u32,
                cfg.gamma,
                false,
            )
            .expect("gpu fwd f32");
        session.synchronize().expect("sync f32");
        let y_gpu = d_y.copy_to_host_f32(m * cfg.n()).expect("dl y f32");
        let max_err_f32 = y_gpu
            .iter()
            .zip(y_cpu.iter())
            .map(|(g, c)| (g - c).abs())
            .fold(0.0_f32, f32::max);
        println!("[M81 Parity M={m}] FP32 fwd max_abs_err = {max_err_f32:.3e}");
        assert!(
            max_err_f32 <= 1e-5,
            "FP32 fwd parity failed for M={m}: {max_err_f32:.3e}"
        );

        // FP16 factors fast-path forward
        let d_a16 = session
            .alloc_and_upload_u32(&pack_f16_to_u32(&params.a))
            .expect("up a16");
        let d_b16 = session
            .alloc_and_upload_u32(&pack_f16_to_u32(&params.b))
            .expect("up b16");
        let d_u16 = session
            .alloc_and_upload_u32(&pack_f16_to_u32(&params.u))
            .expect("up u16");
        let d_v16 = session
            .alloc_and_upload_u32(&pack_f16_to_u32(&params.v))
            .expect("up v16");
        let d_t16 = session
            .alloc_and_upload_u32(&pack_f16_to_u32(&params.theta))
            .expect("up t16");
        kernels
            .procedural_gemm_fwd_async(
                &d_x,
                &d_a16,
                &d_b16,
                &d_u16,
                &d_v16,
                &d_t16,
                &d_z,
                &d_h,
                &d_y,
                m as u32,
                cfg.n1 as u32,
                cfg.n2 as u32,
                cfg.k1 as u32,
                cfg.k2 as u32,
                cfg.kron_terms as u32,
                cfg.rank as u32,
                cfg.hash_table_len() as u32,
                cfg.gamma,
                true,
            )
            .expect("gpu fwd f16w");
        session.synchronize().expect("sync f16w");
        let y_gpu16 = d_y.copy_to_host_f32(m * cfg.n()).expect("dl y f16w");
        let max_err_f16 = y_gpu16
            .iter()
            .zip(y_cpu.iter())
            .map(|(g, c)| (g - c).abs())
            .fold(0.0_f32, f32::max);
        println!("[M81 Parity M={m}] FP16w fwd max_abs_err = {max_err_f16:.3e}");
        assert!(
            max_err_f16 <= 5e-3,
            "FP16w fwd parity failed for M={m}: {max_err_f16:.3e}"
        );

        // Exact On-the-Fly Micro-Hash Backward (dX_hash & dTheta vs CPU golden oracle)
        let hash_only_params = ProceduralWeightParams {
            config: ProceduralWeightConfig {
                kron_terms: 1,
                rank: 0,
                ..cfg
            },
            a: vec![0.0; cfg.n1 * cfg.k1],
            b: vec![0.0; cfg.n2 * cfg.k2],
            u: Vec::new(),
            v: Vec::new(),
            theta: params.theta.clone(),
        };
        let bwd_cpu = procedural_gemm_bwd_cpu(&x, &dy, m, &hash_only_params).expect("cpu bwd");
        let d_dy = session.alloc_and_upload_f32(&dy).expect("up dy");
        let d_dx = session
            .alloc_and_upload_f32(&vec![0.0_f32; m * cfg.k()])
            .expect("up dx");
        let d_dt = session
            .alloc_bytes(cfg.hash_table_len() * 4)
            .expect("alloc dt");
        let d_gh = session
            .alloc_bytes(m * (cfg.k() / 64) * (cfg.hash_table_len() / 64) * 4)
            .expect("alloc gh");
        kernels
            .procedural_hash_bwd_async(
                &d_x,
                &d_dy,
                &d_t,
                &d_dx,
                &d_dt,
                &d_gh,
                m as u32,
                cfg.n() as u32,
                cfg.k() as u32,
                cfg.hash_table_len() as u32,
                cfg.gamma,
                true,
                true,
            )
            .expect("gpu hash bwd");
        session.synchronize().expect("sync bwd");
        let dx_gpu = d_dx.copy_to_host_f32(m * cfg.k()).expect("dl dx");
        let dt_gpu = d_dt
            .copy_to_host_f32(cfg.hash_table_len())
            .expect("dl dtheta");
        let dx_err = dx_gpu
            .iter()
            .zip(bwd_cpu.dx.iter())
            .map(|(g, c)| (g - c).abs())
            .fold(0.0_f32, f32::max);
        let dt_err = dt_gpu
            .iter()
            .zip(bwd_cpu.dtheta.iter())
            .map(|(g, c)| (g - c).abs())
            .fold(0.0_f32, f32::max);
        println!("[M81 Parity M={m}] Hash Bwd dX err = {dx_err:.3e}, dTheta err = {dt_err:.3e}");
        assert!(dx_err <= 1e-5, "dX hash parity failed: {dx_err:.3e}");
        assert!(dt_err <= 1e-5, "dTheta hash parity failed: {dt_err:.3e}");
    }

    // 1b. Exact GPU vs CPU FP64 golden oracle parity on 64x64 TC Kronecker + M4 packed-FP16 Hash!
    {
        let cfg64 = ProceduralWeightConfig {
            n1: 64,
            n2: 64,
            k1: 64,
            k2: 64,
            kron_terms: 2,
            rank: 16,
            hash_bits: 12,
            gamma: 0.15,
            enable_fwht: false,
        };
        let p64 = ProceduralWeightParams {
            config: cfg64,
            a: det_vec(cfg64.kron_terms * cfg64.n1 * cfg64.k1, 61, 0.08),
            b: det_vec(cfg64.kron_terms * cfg64.n2 * cfg64.k2, 62, 0.08),
            u: det_vec(cfg64.n() * cfg64.rank, 63, 0.08),
            v: det_vec(cfg64.k() * cfg64.rank, 64, 0.08),
            theta: det_vec(cfg64.hash_table_len(), 65, 0.1),
        };
        let m64 = 5usize; // tests M>=4 64x64 TC path + non-multiple-of-4 M_SUB=4 tail!
        let x64 = det_vec(m64 * cfg64.k(), 66, 0.25);
        let y_cpu64 = procedural_gemm_fwd_cpu(&x64, m64, &p64).expect("cpu64 fwd");
        let d_x = session.alloc_and_upload_f32(&x64).expect("x64");
        let d_a16 = session
            .alloc_and_upload_u32(&pack_f16_to_u32(&p64.a))
            .expect("a64");
        let d_b16 = session
            .alloc_and_upload_u32(&pack_f16_to_u32(&p64.b))
            .expect("b64");
        let d_u16 = session
            .alloc_and_upload_u32(&pack_f16_to_u32(&p64.u))
            .expect("u64");
        let d_v16 = session
            .alloc_and_upload_u32(&pack_f16_to_u32(&p64.v))
            .expect("v64");
        let d_t16 = session
            .alloc_and_upload_u32(&pack_f16_to_u32(&p64.theta))
            .expect("t64");
        let d_z = session
            .alloc_bytes(m64 * cfg64.kron_terms * cfg64.k1 * cfg64.n2 * 4)
            .expect("z64");
        let d_h = session.alloc_bytes(m64 * cfg64.rank * 4).expect("h64");
        let d_y = session.alloc_bytes(m64 * cfg64.n() * 4).expect("y64");
        kernels
            .procedural_gemm_fwd_async(
                &d_x, &d_a16, &d_b16, &d_u16, &d_v16, &d_t16, &d_z, &d_h, &d_y, m64 as u32, 64, 64,
                64, 64, 2, 16, 4096, 0.15, true,
            )
            .expect("gpu64 fwd");
        session.synchronize().expect("sync64");
        let y_gpu64 = d_y.copy_to_host_f32(m64 * cfg64.n()).expect("dl y64");
        let err64 = y_gpu64
            .iter()
            .zip(y_cpu64.iter())
            .map(|(g, c)| (g - c).abs())
            .fold(0.0_f32, f32::max);
        println!("[M81 Parity 4096x4096 M={m64} 64x64-TC+M4-Hash] max_abs_err = {err64:.3e}");
        assert!(
            err64 <= 5e-3,
            "64x64 TC + M4 hash parity failed: {err64:.3e}"
        );
    }

    // 2. Live 4096 x 4096 FP16-factor probe (1.258 MiB VRAM vs 32.00 MiB dense FP16!)
    let cfg4k = ProceduralWeightConfig::preset_4096(0.1, false);
    let fp16_mib = (cfg4k.storage_bytes_fp16() as f64) / (1024.0 * 1024.0);
    let d_a = session
        .alloc_bytes(cfg4k.kron_terms * cfg4k.n1 * cfg4k.k1 * 2)
        .expect("a4k");
    let d_b = session
        .alloc_bytes(cfg4k.kron_terms * cfg4k.n2 * cfg4k.k2 * 2)
        .expect("b4k");
    let d_u = session
        .alloc_bytes(cfg4k.n() * cfg4k.rank * 2)
        .expect("u4k");
    let d_v = session
        .alloc_bytes(cfg4k.k() * cfg4k.rank * 2)
        .expect("v4k");
    let d_t = session
        .alloc_bytes(cfg4k.hash_table_len() * 2)
        .expect("t4k");

    let stream = CudaStream::new(&session).expect("stream");
    kernels.set_active_stream(stream.raw());
    for m in [1u32, 4, 16] {
        let d_x = session
            .alloc_bytes((m as usize) * cfg4k.k() * 4)
            .expect("x4k");
        let d_z = session
            .alloc_bytes((m as usize) * cfg4k.kron_terms * cfg4k.k1 * cfg4k.n2 * 4)
            .expect("z4k");
        let d_h = session
            .alloc_bytes((m as usize) * cfg4k.rank * 4)
            .expect("h4k");
        let d_y = session
            .alloc_bytes((m as usize) * cfg4k.n() * 4)
            .expect("y4k");

        for _ in 0..8 {
            kernels
                .procedural_gemm_fwd_async(
                    &d_x, &d_a, &d_b, &d_u, &d_v, &d_t, &d_z, &d_h, &d_y, m, 64, 64, 64, 64, 16,
                    64, 4096, 0.1, true,
                )
                .expect("warmup 4k");
        }
        stream.synchronize().expect("sync warmup");

        let ev0 = CudaEvent::new_timed(&session).expect("ev0");
        let ev1 = CudaEvent::new_timed(&session).expect("ev1");
        let iters = 40;
        ev0.record(&stream).expect("rec0");
        for _ in 0..iters {
            kernels
                .procedural_gemm_fwd_async(
                    &d_x, &d_a, &d_b, &d_u, &d_v, &d_t, &d_z, &d_h, &d_y, m, 64, 64, 64, 64, 16,
                    64, 4096, 0.1, true,
                )
                .expect("run 4k");
        }
        ev1.record(&stream).expect("rec1");
        ev1.synchronize().expect("sync ev1");
        let us =
            (CudaEvent::elapsed_ms(&ev0, &ev1).expect("elapsed") as f64) * 1000.0 / (iters as f64);
        println!(
            "[M81 4096x4096 M={m:>2}] live_vram={fp16_mib:.3} MiB ({:.2}x smaller), latency={us:.2} us",
            cfg4k.compression_vs_fp16_dense()
        );
    }
    kernels.set_active_stream(std::ptr::null_mut());
}
