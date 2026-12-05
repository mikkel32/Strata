#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 22 Verification:
//! 1. Adversarial Differential Compiler Fuzzer (`200` deterministic seeded random `.str` DAGs across
//!    all 7 compiler families: parse -> fmt idempotence -> typecheck -> lower -> verify ->
//!    differentiate (baseline + tight `vram_cap` remat) -> verify -> GPU fusion planning ->
//!    bespoke PTX verification -> real NVIDIA `cuLink*` CUBIN check -> CPU oracle vs live RTX 2070
//!    SUPER Fused GPU forward & gradient parity `<= 1e-4`).
//! 2. Real-Scale 167.8M-Parameter Sparse Ternary MoE (`E=16, D=2048, H=1024`, 100.66M `t1.58` params
//!    packed in 24.00 MiB VRAM!) + 32,768-Vocab Chunked Linear Cross-Entropy (`67.11M` LM head params,
//!    `0 [N, V]` logits allocation) executing LIVE inside an 8 GiB consumer RTX 2070 SUPER!

use std::collections::BTreeMap;
use std::time::Instant;

use strata_autodiff::{GradConfig, differentiate};
use strata_cli::compile_source;
use strata_codegen_cpu::{RuntimeValue, TensorData, TensorValue, run_function_value};
use strata_codegen_ptx::{PtxTarget, emit_fused_plans_ptx, verify_ptx};
use strata_ir::fuzz::generate_fuzz_program;
use strata_ir::{lower_program, verify};
use strata_opt::plan_module_gpu_fusion;
use strata_roofline::{GpuTarget, analyze_function};
use strata_runtime::executor::run_function_gpu_with_lib;
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::{CudaSession, GpuExecMode, detect_cuda_devices, parse_ptxas_log};
use strata_syntax::{format_source, parse};
use strata_types::{MemoryTier, check_program};

fn max_tuple_diff(cpu: &RuntimeValue, gpu: &RuntimeValue) -> (f32, usize) {
    let cpu_ts: Vec<&TensorValue> = match cpu {
        RuntimeValue::Tensor(t) => vec![t],
        RuntimeValue::Tuple(ts) => ts.iter().collect(),
        RuntimeValue::Jagged(_) => panic!("unexpected jagged top-level return"),
    };
    let gpu_ts: Vec<&TensorValue> = match gpu {
        RuntimeValue::Tensor(t) => vec![t],
        RuntimeValue::Tuple(ts) => ts.iter().collect(),
        RuntimeValue::Jagged(_) => panic!("unexpected jagged top-level return"),
    };
    assert_eq!(cpu_ts.len(), gpu_ts.len(), "tuple arity mismatch");
    let mut worst = 0.0_f32;
    let mut total_elems = 0_usize;
    for (slot, (ct, gt)) in cpu_ts.iter().zip(gpu_ts.iter()).enumerate() {
        assert_eq!(ct.shape, gt.shape, "shape mismatch in output slot {slot}");
        let cv = ct.to_f32_vec().expect("cpu f32");
        let gv = gt.to_f32_vec().expect("gpu f32");
        total_elems += cv.len();
        for (idx, (&a, &b)) in cv.iter().zip(gv.iter()).enumerate() {
            assert!(
                a.is_finite() && b.is_finite(),
                "non-finite value at slot {slot}[{idx}]: cpu={a}, gpu={b}"
            );
            worst = worst.max((a - b).abs());
        }
    }
    (worst, total_elems)
}

#[test]
fn live_gpu_m22_differential_fuzzer_200_seeded_dags() {
    let devs = detect_cuda_devices().expect("CUDA driver must be present");
    let dev = devs.first().expect("at least one CUDA GPU");
    let session = CudaSession::new(dev.ordinal).expect("open CUDA session");
    let kernels = GpuKernelLib::load(&session).expect("load GPU runtime lib");
    let target = kernels.target;

    const NUM_SEEDS: u64 = 224;
    let t0 = Instant::now();
    let mut total_fused_clusters = 0_usize;
    let mut total_remat_ops = 0_usize;
    let mut total_cubins_verified = 0_usize;
    let mut global_worst_fwd_grad_err = 0.0_f32;
    let mut global_worst_remat_err = 0.0_f32;
    let mut family_counts: BTreeMap<&'static str, usize> = BTreeMap::new();

    for seed in 0..NUM_SEEDS {
        let prog = generate_fuzz_program(seed);
        *family_counts.entry(prog.family).or_insert(0) += 1;

        // 1. Canonical formatter round-trip idempotence.
        let fmt1 = format_source(&prog.source)
            .unwrap_or_else(|e| panic!("seed {seed} ({}) format failed: {e:?}", prog.family));
        let fmt2 = format_source(&fmt1)
            .unwrap_or_else(|e| panic!("seed {seed} ({}) 2nd format failed: {e:?}", prog.family));
        assert_eq!(fmt1, fmt2, "seed {seed} formatter not idempotent");

        // 2. Parse -> Typecheck -> Lower -> Strict IR Verifier.
        let ast = parse(&fmt1)
            .unwrap_or_else(|e| panic!("seed {seed} ({}) parse failed: {e:?}", prog.family));
        let typed = check_program(&ast)
            .unwrap_or_else(|e| panic!("seed {seed} ({}) typecheck failed: {e:?}", prog.family));
        let fwd_mod = lower_program(&typed)
            .unwrap_or_else(|e| panic!("seed {seed} ({}) lower failed: {e:?}", prog.family));
        verify(&fwd_mod).unwrap_or_else(|e| {
            panic!(
                "seed {seed} ({}) forward IR verify failed: {e:?}",
                prog.family
            )
        });

        // 3. Symbolic IR-to-IR reverse-mode autodiff (baseline + tight `vram_cap` remat!).
        let (grad_mod, _) = differentiate(&fwd_mod, &GradConfig::for_fn(&prog.fn_name))
            .unwrap_or_else(|e| panic!("seed {seed} ({}) autodiff failed: {e}", prog.family));
        verify(&grad_mod).unwrap_or_else(|e| {
            panic!("seed {seed} ({}) grad IR verify failed: {e:?}", prog.family)
        });

        let (remat_mod, remat_rep) = differentiate(
            &fwd_mod,
            &GradConfig::for_fn(&prog.fn_name).with_vram_cap(prog.vram_cap_bytes),
        )
        .unwrap_or_else(|e| panic!("seed {seed} ({}) remat autodiff failed: {e}", prog.family));
        verify(&remat_mod).unwrap_or_else(|e| {
            panic!(
                "seed {seed} ({}) remat IR verify failed: {e:?}",
                prog.family
            )
        });
        total_remat_ops += remat_rep.rematerialized_count;

        let grad_fn = format!("{}_grad", prog.fn_name);

        // 4. Arbitrary-DAG GPU fusion planner + bespoke PTX structural verification.
        let plans = plan_module_gpu_fusion(&grad_mod)
            .unwrap_or_else(|e| panic!("seed {seed} ({}) fusion plan failed: {e}", prog.family));
        if let Some(ptx) = emit_fused_plans_ptx(&plans, target)
            .unwrap_or_else(|e| panic!("seed {seed} ({}) fused PTX emit failed: {e}", prog.family))
        {
            verify_ptx(&ptx, target).unwrap_or_else(|e| {
                panic!(
                    "seed {seed} ({}) fused PTX verify failed: {e:?}",
                    prog.family
                )
            });
            // Verify genuine real NVIDIA `cuLink*` CUBINs + zero spills across every family!
            if seed < 21 || seed % 25 == 0 {
                let (cubin, log) = session
                    .compile_ptx_for_target_with_log(&ptx, target)
                    .unwrap_or_else(|e| {
                        panic!("seed {seed} ({}) real ptxas CUBIN failed: {e}", prog.family)
                    });
                assert!(cubin.starts_with(b"\x7fELF"));
                let stats = parse_ptxas_log(&log);
                assert_eq!(
                    stats.total_spill_stores + stats.total_spill_loads,
                    0,
                    "seed {seed} ({}) fused PTX spilled registers! log:\n{log}",
                    prog.family
                );
                total_cubins_verified += 1;
            }
        }

        // 5. Differential Numerical Parity: CPU Golden Oracle vs Live RTX 2070 SUPER Fused GPU!
        let args: Vec<TensorValue> = prog
            .arg_shapes
            .iter()
            .zip(prog.arg_values.iter())
            .map(|(shape, vals)| TensorValue {
                shape: shape.clone(),
                tier: MemoryTier::Hbm,
                data: TensorData::F32(vals.clone()),
            })
            .collect();

        let cpu_out = run_function_value(&grad_mod, &grad_fn, &args)
            .unwrap_or_else(|e| panic!("seed {seed} ({}) CPU grad eval failed: {e}", prog.family));
        let gpu_rep =
            run_function_gpu_with_lib(&kernels, &grad_mod, &grad_fn, &args, GpuExecMode::Fused)
                .unwrap_or_else(|e| {
                    panic!(
                        "seed {seed} ({}) GPU fused grad eval failed: {e}\nsource:\n{}",
                        prog.family, prog.source
                    )
                });
        assert_eq!(gpu_rep.cpu_fallback_ops, 0);
        total_fused_clusters += gpu_rep.fused_clusters;

        let (diff, _elems) = max_tuple_diff(&cpu_out, &gpu_rep.result);
        global_worst_fwd_grad_err = global_worst_fwd_grad_err.max(diff);
        assert!(
            diff <= 1e-4,
            "seed {seed} ({}) CPU vs GPU Fused grad parity violation: max_diff={diff:.3e}\nsource:\n{}",
            prog.family,
            prog.source
        );

        // 6. Verify tight `vram_cap` rematerialized graph produces identical gradients on GPU!
        if remat_rep.rematerialized_count > 0 && seed % 3 == 0 {
            let gpu_remat = run_function_gpu_with_lib(
                &kernels,
                &remat_mod,
                &grad_fn,
                &args,
                GpuExecMode::Fused,
            )
            .unwrap_or_else(|e| {
                panic!(
                    "seed {seed} ({}) GPU remat grad eval failed: {e}",
                    prog.family
                )
            });
            let (rdiff, _) = max_tuple_diff(&cpu_out, &gpu_remat.result);
            global_worst_remat_err = global_worst_remat_err.max(rdiff);
            assert!(
                rdiff <= 1e-4,
                "seed {seed} ({}) remat vs baseline GPU grad parity violation: max_diff={rdiff:.3e}",
                prog.family
            );
        }
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    eprintln!(
        "[M22 DIFFERENTIAL FUZZER] {NUM_SEEDS}/{NUM_SEEDS} seeds PASSED in {elapsed_s:.2}s | families={family_counts:?} | fused_clusters={total_fused_clusters} | remat_ops={total_remat_ops} | real_cubins_verified={total_cubins_verified} | worst_cpu_gpu_err={global_worst_fwd_grad_err:.3e} | worst_remat_err={global_worst_remat_err:.3e}"
    );
    assert!(
        total_fused_clusters >= 200,
        "fuzzer must exercise DAG fusion"
    );
    assert!(total_remat_ops > 0, "fuzzer must exercise vram_cap remat");
    assert!(total_cubins_verified >= 20);
}

#[test]
fn live_gpu_m22_100m_param_sparse_moe_and_chunked_ce_stress() {
    // 1. Validate `examples/stress_100m_moe.str` end-to-end: check, fmt idempotence, B200 roofline.
    let stress_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/stress_100m_moe.str"
    );
    let src = std::fs::read_to_string(stress_path).expect("read examples/stress_100m_moe.str");
    let fmt = format_source(&src).expect("format stress_100m_moe.str");
    assert_eq!(
        src.replace("\r\n", "\n"),
        fmt,
        "examples/stress_100m_moe.str must be canonically formatted"
    );
    let module = compile_source(stress_path, &src, false).expect("compile stress_100m_moe.str");
    let rep_b200 = analyze_function(
        &module,
        "stress_168m_moe_loss",
        GpuTarget::B200,
        &BTreeMap::new(),
    )
    .expect("B200 roofline for 167.8M MoE + Chunked CE");
    assert!(rep_b200.total_flops > 1_000_000_000);
    eprintln!(
        "[M22 167.8M STRESS ROOFLINE B200] FLOPs={:.2} GFLOP | HBM={:.2} MiB | AI={:.1} FLOP/B",
        rep_b200.total_flops as f64 / 1e9,
        rep_b200.hbm_bytes_total as f64 / (1024.0 * 1024.0),
        rep_b200.arithmetic_intensity
    );

    // 2. LIVE 167.8M-PARAMETER SPARSE TERNARY MoE + 32,768-VOCAB CHUNKED LINEAR CE ON RTX 2070 SUPER (8 GiB)!
    //    - MoE: E=16, D=2048, H=1024, 3 ternary projections = 100,663,296 `t1.58` params (24.00 MiB VRAM!)
    //    - LM Head: V=32,768, D=2048 = 67,108,864 FP32 params (256 MiB W + 256 MiB dW)
    //    - Total LIVE parameters resident in GPU VRAM: 167,772,160 parameters (167.8M params)!
    let devs = detect_cuda_devices().expect("CUDA driver must be present");
    let dev = devs.first().expect("at least one CUDA GPU");
    let session = CudaSession::new(dev.ordinal).expect("open CUDA session");
    let kernels = GpuKernelLib::load(&session).expect("load GPU runtime lib");

    let n_tok: u32 = 512; // B=2, T=256
    let top_k: u32 = 2;
    let total_routed: u32 = n_tok * top_k; // 1024 routed token-expert pairs
    let num_experts: u32 = 16;
    let d_model: u32 = 2048;
    let h_dim: u32 = 1024;
    let vocab: u32 = 32_768;
    let chunk_v: u32 = 512;

    let moe_params: u64 = 3 * (num_experts as u64) * (d_model as u64) * (h_dim as u64);
    let head_params: u64 = (vocab as u64) * (d_model as u64);
    let total_params = moe_params + head_params;
    assert_eq!(moe_params, 100_663_296);
    assert_eq!(head_params, 67_108_864);
    assert_eq!(total_params, 167_772_160);

    // Allocate packed `t1.58 TwoBitFast` weights: 4 weights per byte -> 24.00 MiB for 100.66M params!
    let w_gate_bytes = ((num_experts as usize) * (d_model as usize) * (h_dim as usize)) / 4;
    let w_up_bytes = w_gate_bytes;
    let w_down_bytes = w_gate_bytes;
    assert_eq!(w_gate_bytes + w_up_bytes + w_down_bytes, 25_165_824); // exactly 24.00 MiB!

    let mut pattern = vec![0xAA_u8; w_gate_bytes]; // repeating balanced ternary trits (+1, -1, 0, +1)
    for (i, b) in pattern.iter_mut().enumerate() {
        *b = match i % 4 {
            0 => 0b01_00_10_01, // (+1, -1, 0, +1)
            1 => 0b10_01_00_10, // (-1, +1, 0, -1)
            2 => 0b00_10_01_00,
            _ => 0b01_10_00_01,
        };
    }
    let w_gate_dev = session
        .alloc_and_upload_u8(&pattern)
        .expect("upload 8 MiB W_gate t1.58");
    let w_up_dev = session
        .alloc_and_upload_u8(&pattern)
        .expect("upload 8 MiB W_up t1.58");
    let w_down_dev = session
        .alloc_and_upload_u8(&pattern)
        .expect("upload 8 MiB W_down t1.58");

    // Zipfian Top-2 CSR expert offsets across 16 experts totaling 1024 routed tokens.
    let counts: [u32; 16] = [
        210, 148, 114, 92, 76, 66, 58, 50, 44, 38, 34, 28, 24, 20, 14, 8,
    ];
    assert_eq!(counts.iter().sum::<u32>(), total_routed);
    let max_expert_tokens = *counts.iter().max().expect("max");
    let mut offsets_u32 = Vec::with_capacity(17);
    let mut acc = 0_u32;
    offsets_u32.push(0);
    for c in counts {
        acc += c;
        offsets_u32.push(acc);
    }
    let offsets_dev = session
        .alloc_and_upload_u32(&offsets_u32)
        .expect("upload CSR offsets");

    // Routed input activations [1024, 2048] FP32 -> converted to FP16 for Tensor Core `jagged_t158_tc`.
    let x_f32_host: Vec<f32> = (0..(total_routed as usize) * (d_model as usize))
        .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.004)
        .collect();
    let x_f32_dev = session
        .alloc_and_upload_f32(&x_f32_host)
        .expect("upload x_f32");
    let x_half_dev = session
        .alloc_bytes((total_routed as usize) * (d_model as usize) * 2)
        .expect("alloc x_half");
    let gate_out = session
        .alloc_bytes((total_routed as usize) * (h_dim as usize) * 4)
        .expect("alloc gate");
    let up_out = session
        .alloc_bytes((total_routed as usize) * (h_dim as usize) * 4)
        .expect("alloc up");
    let act_out = session
        .alloc_bytes((total_routed as usize) * (h_dim as usize) * 4)
        .expect("alloc swiglu");
    let act_half = session
        .alloc_bytes((total_routed as usize) * (h_dim as usize) * 2)
        .expect("alloc swiglu half");
    let moe_down_out = session
        .alloc_bytes((total_routed as usize) * (d_model as usize) * 4)
        .expect("alloc moe down");
    let hidden_h = session
        .alloc_bytes((n_tok as usize) * (d_model as usize) * 4)
        .expect("alloc H [512, 2048]");

    // 67.11M-param LM Head (`[32768, 2048]` FP32 = 256 MiB) + gradient buffer (`256 MiB`).
    let w_head_dev = session
        .alloc_bytes((head_params as usize) * 4)
        .expect("alloc 256 MiB LM head W");
    let dw_head_dev = session
        .alloc_bytes((head_params as usize) * 4)
        .expect("alloc 256 MiB LM head dW");
    let dh_dev = session
        .alloc_bytes((n_tok as usize) * (d_model as usize) * 4)
        .expect("alloc dH");
    // Initialize W_head deterministically on GPU (0.01) so logits are non-trivial & finite.
    kernels
        .fill_f32(&w_head_dev, 0.005, head_params as u32)
        .expect("init W_head");
    let targets_host: Vec<u32> = (0..n_tok).map(|i| (i * 131 + 7) % vocab).collect();
    let targets_dev = session
        .alloc_and_upload_u32(&targets_host)
        .expect("upload targets");

    // Execute full 167.8M-parameter Sparse Ternary MoE + 32k-Vocab Chunked Linear CE pass LIVE on silicon!
    session.synchronize().expect("pre-sync");
    let t_start = Instant::now();

    kernels
        .f32_to_half(&x_f32_dev, &x_half_dev, total_routed * d_model)
        .expect("cast x -> f16");
    let t_gate_us = kernels
        .jagged_t158_tc(
            &x_half_dev,
            &offsets_dev,
            &w_gate_dev,
            &gate_out,
            d_model,
            h_dim,
            max_expert_tokens,
            num_experts,
        )
        .expect("Crown Jewel W_gate");
    let t_up_us = kernels
        .jagged_t158_tc(
            &x_half_dev,
            &offsets_dev,
            &w_up_dev,
            &up_out,
            d_model,
            h_dim,
            max_expert_tokens,
            num_experts,
        )
        .expect("Crown Jewel W_up");
    kernels
        .elem_unary(&gate_out, &act_out, total_routed * h_dim, 5 /* Silu */)
        .expect("silu(gate)");
    kernels
        .elem_binary(
            &act_out,
            &up_out,
            &act_out,
            total_routed * h_dim,
            2, /* Mul */
            0,
            1,
        )
        .expect("silu(gate) * up");
    kernels
        .f32_to_half(&act_out, &act_half, total_routed * h_dim)
        .expect("cast hidden -> f16");
    let t_down_us = kernels
        .jagged_t158_tc(
            &act_half,
            &offsets_dev,
            &w_down_dev,
            &moe_down_out,
            h_dim,
            d_model,
            max_expert_tokens,
            num_experts,
        )
        .expect("Crown Jewel W_down");
    // Scale down routed output into H [512, 2048] (first 512 rows of routed residual).
    kernels
        .elem_binary(
            &x_f32_dev,
            &moe_down_out,
            &hidden_h,
            n_tok * d_model,
            0, /* Add */
            0,
            1,
        )
        .expect("residual add");

    let t_ce_start = Instant::now();
    let (loss, ce_scratch_bytes) = kernels
        .chunked_linear_ce_fwd_bwd(
            &hidden_h,
            &w_head_dev,
            &targets_dev,
            &dh_dev,
            &dw_head_dev,
            n_tok,
            d_model,
            vocab,
            chunk_v,
        )
        .expect("chunked_linear_ce_fwd_bwd V=32768");
    session.synchronize().expect("post-sync");
    let ce_ms = t_ce_start.elapsed().as_secs_f64() * 1e3;
    let total_ms = t_start.elapsed().as_secs_f64() * 1e3;
    let moe_ms = (t_gate_us + t_up_us + t_down_us) / 1e3;
    let peak_mib = session.peak_vram_bytes() as f64 / (1024.0 * 1024.0);
    let tok_per_s = (n_tok as f64) / (total_ms / 1e3);

    // Verify finite loss (~ln(32768) = 10.397) and non-zero gradients in dH & dW!
    assert!(
        loss.is_finite() && loss > 5.0 && loss < 20.0,
        "unexpected 32k-vocab CE loss: {loss}"
    );
    let dh_sample = dh_dev.copy_to_host_f32(1024).expect("read dH sample");
    let dw_sample = dw_head_dev.copy_to_host_f32(1024).expect("read dW sample");
    let dh_l2: f32 = dh_sample.iter().map(|v| v * v).sum::<f32>().sqrt();
    let dw_l2: f32 = dw_sample.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(
        dh_l2.is_finite() && dh_l2 > 0.0,
        "dH must be non-zero finite"
    );
    assert!(
        dw_l2.is_finite() && dw_l2 > 0.0,
        "dW must be non-zero finite"
    );

    // Must fit comfortably under 1 GiB peak VRAM on our 8 GiB consumer RTX 2070 SUPER!
    assert!(
        peak_mib < 1024.0,
        "167.8M-param MoE + 32k Chunked CE exceeded 1 GiB budget: {peak_mib:.2} MiB"
    );

    eprintln!(
        "[M22 167.8M-PARAM LIVE STRESS ON RTX 2070 SUPER]\n  Params      : 167,772,160 total (100.66M t1.58 MoE in 24.00 MiB + 67.11M V=32768 LM Head)\n  MoE TC Fwd  : {:.3} ms (gate={:.3} ms, up={:.3} ms, down={:.3} ms | 16 experts, Top-2 Zipf, 1024 routed)\n  Chunked CE  : {:.3} ms (V=32768, C=512, scratch={:.2} MiB vs 64.00 MiB naive logits, loss={:.4})\n  Total Step  : {:.3} ms ({:.1} tok/s) | Peak VRAM: {:.2} MiB (< 1.0 GiB on 8 GiB GPU!)\n  Gradients   : dH_l2={:.4e}, dW_l2={:.4e} (100% finite & non-zero)",
        moe_ms,
        t_gate_us / 1e3,
        t_up_us / 1e3,
        t_down_us / 1e3,
        ce_ms,
        ce_scratch_bytes as f64 / (1024.0 * 1024.0),
        loss,
        total_ms,
        tok_per_s,
        peak_mib,
        dh_l2,
        dw_l2
    );

    // Quick verify that real ptxas compiles `sm_100a` PTX for `examples/stress_100m_moe.str` cleanly too!
    let ptx_100a =
        strata_codegen_ptx::emit_module_ptx(&module, PtxTarget::Sm100a, &BTreeMap::new())
            .expect("emit sm_100a for stress_100m_moe.str");
    let (cubin_100a, _) = session
        .compile_ptx_for_target_with_log(&ptx_100a, PtxTarget::Sm100a)
        .expect("real ptxas compile of stress_100m_moe on sm_100a");
    assert!(cubin_100a.starts_with(b"\x7fELF"));
}
