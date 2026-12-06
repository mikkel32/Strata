#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 39 — 300-Seed Adversarial Tensor-Core Differential Compiler Fuzzer (`m39_tc_fuzzer`).
//!
//! Stress-tests the entire native `.str` Tensor-Core synthesis pipeline across 300 seeded random
//! DAGs spanning 10 families:
//!   parse -> typecheck -> lower -> verify(TensorIR) -> differentiate (with tight `vram_cap` remat!)
//!   -> verify(DiffIR) -> tc_fusion (with live `SiliconSpec` superopt!) -> emit_compiled_tc PTX
//!   -> verify_ptx -> real NVIDIA `cuLink*` ELF64 CUBIN (0 stack, 0 spills across sm_75/sm_80/sm_90!)
//!   -> live GPU TC execution + CUDA Graph replay vs CPU golden oracle parity!

use std::collections::BTreeMap;
use std::path::Path;

use strata_autodiff::{GradConfig, differentiate};
use strata_codegen_cpu::{RuntimeValue, TensorData, TensorValue, run_function_value};
use strata_codegen_ptx::{PtxTarget, emit_fused_plans_ptx};
use strata_ir::{generate_tc_fuzz_program, lower_program, verify};
use strata_opt::{TcFusionConfig, plan_module_gpu_fusion_with_config};
use strata_runtime::compiled_trainer::CompiledGpuTrainer;
use strata_runtime::executor::run_function_gpu_with_lib;
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::hw_probe::probe_live_hardware;
use strata_runtime::{
    CompiledFusedModule, CudaSession, GpuExecMode, detect_cuda_devices, parse_ptxas_log,
};
use strata_syntax::parse;
use strata_types::{MemoryTier, check_program};

fn make_args(shapes: &[Vec<usize>], values: &[Vec<f32>]) -> Vec<TensorValue> {
    shapes
        .iter()
        .zip(values.iter())
        .map(|(sh, vals)| TensorValue {
            shape: sh.clone(),
            tier: MemoryTier::Hbm,
            data: TensorData::F32(vals.clone()),
        })
        .collect()
}

fn max_abs_diff_tv(ta: &TensorValue, tb: &TensorValue) -> f32 {
    let fa = ta.to_f32_vec().expect("ta f32");
    let fb = tb.to_f32_vec().expect("tb f32");
    assert_eq!(fa.len(), fb.len(), "tensor length mismatch");
    fa.iter()
        .zip(fb.iter())
        .map(|(x, y)| {
            assert!(
                x.is_finite() && y.is_finite(),
                "non-finite value detected: {x} vs {y}"
            );
            (x - y).abs()
        })
        .fold(0.0_f32, f32::max)
}

#[test]
fn live_gpu_m39_tc_differential_fuzzer_300_seeded_dags() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");
    let kernels = GpuKernelLib::load(&session).expect("GPU kernel lib");
    let silicon = probe_live_hardware(&session, Path::new(".strata-cache/hw_profile.json"), false)
        .ok()
        .map(|p| p.to_silicon_spec());

    let mut total_tc_clusters = 0_usize;
    let mut total_128_clusters = 0_usize;
    let mut total_remat_ops = 0_usize;
    let mut total_cubins_verified = 0_usize;
    let mut total_graph_replays = 0_usize;
    let mut worst_fwd_err = 0.0_f32;
    let mut worst_bwd_err = 0.0_f32;
    let mut family_counts: BTreeMap<&'static str, usize> = BTreeMap::new();

    for seed in 0_u64..300 {
        let prog = generate_tc_fuzz_program(seed);
        *family_counts.entry(prog.family).or_insert(0) += 1;

        // 1. Front-end + IR verification
        let ast = parse(&prog.source)
            .unwrap_or_else(|e| panic!("seed {seed} ({}) parse failed: {e:?}", prog.family));
        let typed = check_program(&ast)
            .unwrap_or_else(|e| panic!("seed {seed} ({}) typecheck failed: {e:?}", prog.family));
        let module = lower_program(&typed)
            .unwrap_or_else(|e| panic!("seed {seed} ({}) lower failed: {e}", prog.family));
        verify(&module)
            .unwrap_or_else(|e| panic!("seed {seed} ({}) IR verify failed: {e:?}", prog.family));

        // 2. Symbolic reverse-mode autodiff with tight `vram_cap` rematerialization!
        let wrt: Vec<usize> = (0..prog.arg_shapes.len()).collect();
        let gcfg = GradConfig::for_fn(&prog.fn_name)
            .with_wrt(wrt.clone())
            .with_vram_cap(prog.vram_cap_bytes);
        let (grad_mod, grad_rep) = differentiate(&module, &gcfg)
            .unwrap_or_else(|e| panic!("seed {seed} ({}) autodiff failed: {e}", prog.family));
        verify(&grad_mod).unwrap_or_else(|e| {
            panic!("seed {seed} ({}) grad IR verify failed: {e:?}", prog.family)
        });
        total_remat_ops += grad_rep.rematerialized_count;

        // 3. Plan M39 TC fusion + verify synthesized TC clusters exist!
        let tc_cfg = TcFusionConfig::force_tc(silicon.clone());
        let plans = plan_module_gpu_fusion_with_config(&grad_mod, &tc_cfg)
            .unwrap_or_else(|e| panic!("seed {seed} ({}) tc_fusion failed: {e}", prog.family));
        let mut seed_tc_cnt = 0_usize;
        for p in plans.values() {
            for tc in p.all_tc_gemm_clusters() {
                seed_tc_cnt += 1;
                if tc.schedule.tile_m == 128 && tc.schedule.tile_n == 128 {
                    total_128_clusters += 1;
                }
            }
        }
        assert!(
            seed_tc_cnt >= 1,
            "seed {seed} ({}) produced 0 synthesized TC clusters!",
            prog.family
        );
        total_tc_clusters += seed_tc_cnt;

        // 4. Verify real NVIDIA `cuLink*` ELF64 CUBINs (0 stack, 0 spills!) across ALL 3 targets
        // (`sm_75`, `sm_80`, `sm_90`) on 30 seeds covering every single one of the 10 families
        // (`90` multi-arch ELF64 CUBINs!), while ALL 300 seeds compile & run live on GPU below!
        if seed < 30 {
            for tgt in [PtxTarget::Sm75, PtxTarget::Sm80, PtxTarget::Sm90] {
                let ptx = emit_fused_plans_ptx(&plans, tgt)
                    .unwrap_or_else(|e| panic!("seed {seed} PTX emit {tgt} failed: {e}"))
                    .expect("non-empty fused TC PTX");
                let (cubin, log) = session
                    .compile_ptx_for_target_with_log(&ptx, tgt)
                    .unwrap_or_else(|e| {
                        panic!("seed {seed} ({}) cuLink {tgt} failed: {e}", prog.family)
                    });
                assert!(cubin.starts_with(b"\x7fELF"), "seed {seed} not ELF64 CUBIN");
                let st = parse_ptxas_log(&log);
                assert_eq!(
                    st.max_lmem_bytes, 0,
                    "seed {seed} ({}) {tgt} stack/lmem = {}B (>0!)\n{log}",
                    prog.family, st.max_lmem_bytes
                );
                assert_eq!(
                    st.total_spill_stores, 0,
                    "seed {seed} ({}) {tgt} spill stores = {}B (>0!)\n{log}",
                    prog.family, st.total_spill_stores
                );
                assert_eq!(
                    st.total_spill_loads, 0,
                    "seed {seed} ({}) {tgt} spill loads = {}B (>0!)\n{log}",
                    prog.family, st.total_spill_loads
                );
                total_cubins_verified += 1;
            }
        }

        // 5. Live GPU Tensor-Core execution of full forward + autodiff backward vs CPU Golden Oracle!
        let args = make_args(&prog.arg_shapes, &prog.arg_values);
        let gpu_bwd_rep = run_function_gpu_with_lib(
            &kernels,
            &grad_mod,
            &grad_rep.grad_fn_name,
            &args,
            GpuExecMode::TensorCoreFused,
        )
        .unwrap_or_else(|e| panic!("seed {seed} ({}) GPU TC fwd+bwd failed: {e}", prog.family));
        assert_eq!(gpu_bwd_rep.cpu_fallback_ops, 0);

        let cpu_bwd = run_function_value(&grad_mod, &grad_rep.grad_fn_name, &args)
            .unwrap_or_else(|e| panic!("seed {seed} CPU fwd+bwd failed: {e}"));
        let (RuntimeValue::Tuple(cpu_tup), RuntimeValue::Tuple(gpu_tup)) =
            (&cpu_bwd, &gpu_bwd_rep.result)
        else {
            panic!("seed {seed} expected Tuple(loss, grads...)");
        };
        let fwd_err = max_abs_diff_tv(&cpu_tup[0], &gpu_tup[0]);
        let bwd_err = cpu_tup[1..]
            .iter()
            .zip(gpu_tup[1..].iter())
            .map(|(c, g)| max_abs_diff_tv(c, g))
            .fold(0.0_f32, f32::max);
        worst_fwd_err = worst_fwd_err.max(fwd_err);
        worst_bwd_err = worst_bwd_err.max(bwd_err);
        let (fwd_tol, bwd_tol) = if prog.family == "tc_bf16_mixed_precision" {
            (1.0e-2, 1.5e-2)
        } else {
            (2.0e-3, 5.0e-3)
        };
        assert!(
            fwd_err <= fwd_tol,
            "seed {seed} ({}) fwd parity failed: err={fwd_err:.3e} > {fwd_tol:.3e}",
            prog.family
        );
        assert!(
            bwd_err <= bwd_tol,
            "seed {seed} ({}) bwd parity failed: err={bwd_err:.3e} > {bwd_tol:.3e}",
            prog.family
        );

        // 6. Exercise hardware CUDA Graph replay + AdamW step across all 10 families (20 diverse graphs)!
        if seed % 15 == 0 {
            let init_params: Vec<(usize, TensorValue)> = args
                .iter()
                .enumerate()
                .skip(1)
                .map(|(i, tv)| (i, tv.clone()))
                .collect();
            let wrt_params: Vec<usize> = (1..args.len()).collect();
            let mut trainer = CompiledGpuTrainer::new_with_mode(
                &session,
                &module,
                &prog.fn_name,
                &wrt_params,
                &init_params,
                Some(prog.vram_cap_bytes),
                GpuExecMode::TensorCoreCudaGraph,
            )
            .unwrap_or_else(|e| panic!("seed {seed} TC CUDA Graph trainer init failed: {e}"));
            let batch = vec![(0_usize, args[0].clone())];
            let (l1, _) = trainer
                .train_step(&batch, 1e-3, 0.0)
                .unwrap_or_else(|e| panic!("seed {seed} TC Graph step 1 failed: {e}"));
            let (l2, _) = trainer
                .train_step(&batch, 1e-3, 0.0)
                .unwrap_or_else(|e| panic!("seed {seed} TC Graph step 2 failed: {e}"));
            assert!(
                l1.is_finite() && l2.is_finite(),
                "seed {seed} non-finite CUDA Graph loss: {l1}, {l2}"
            );
            assert!(
                trainer.cuda_graph_node_count() > 0,
                "seed {seed} failed to capture hardware CUDA Graph!"
            );
            total_graph_replays += 1;
        }
        if (seed + 1) % 50 == 0 {
            eprintln!(
                "  [M39 TC Fuzzer] {}/300 passed | tc_clusters={total_tc_clusters} (128x128={total_128_clusters}) | worst_fwd={worst_fwd_err:.2e} worst_bwd={worst_bwd_err:.2e}",
                seed + 1
            );
        }
    }

    // Also prove CompiledFusedModule::total_tc_clusters() API works end-to-end.
    let probe_prog = generate_tc_fuzz_program(7); // 128x128 family
    let probe_mod =
        lower_program(&check_program(&parse(&probe_prog.source).expect("p")).expect("t"))
            .expect("l");
    let compiled = CompiledFusedModule::compile_with_config(
        &session,
        &probe_mod,
        kernels.target,
        &TcFusionConfig::force_tc(silicon),
    )
    .expect("compile probe");
    assert!(compiled.total_tc_clusters() >= 1);

    println!(
        "M39 TC FUZZER 300/300 PASSED: tc_clusters={total_tc_clusters} (128x128={total_128_clusters}), \
         remat_ops={total_remat_ops}, cubins_0spill={total_cubins_verified}, \
         cuda_graphs={total_graph_replays}, worst_fwd_err={worst_fwd_err:.3e}, \
         worst_bwd_err={worst_bwd_err:.3e}, families={family_counts:?}"
    );
}

#[test]
fn live_gpu_m39_128x128_superopt_tile_selection_cubin_and_parity() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");
    let kernels = GpuKernelLib::load(&session).expect("GPU kernel lib");
    let silicon = probe_live_hardware(&session, Path::new(".strata-cache/hw_profile.json"), false)
        .ok()
        .map(|p| p.to_silicon_spec());

    // ViT-B/16 FC1-scale shape (`M=512, K=64, N=1024`) AND unaligned prime (`521x37x1031`):
    // wave-quantized surrogate selects the 128x128x32 8-warp 2-wave SRAM epilogue schedule!
    for (label, m, k, n) in [
        ("aligned_512x64x1024", 512, 64, 1024),
        ("prime_521x37x1031", 521, 37, 1031),
    ] {
        let src = format!(
            "fn vit_fc1_{label}(\n\
             \x20   a_hbm: Tensor<f32, [{m}, {k}], HBM>,\n\
             \x20   b_hbm: Tensor<f32, [{n}, {k}], HBM>,\n\
             \x20   bias_hbm: Tensor<f32, [1, {n}], HBM>,\n\
             ) -> Tensor<f32, [{m}, {n}], HBM> {{\n\
             \x20   let a = load_reg(load_sram(a_hbm));\n\
             \x20   let b = load_reg(load_sram(b_hbm));\n\
             \x20   let bias = load_reg(load_sram(bias_hbm));\n\
             \x20   let y = gelu(add(matmul(a, transpose(b)), broadcast<[{m}, {n}]>(bias)));\n\
             \x20   return store_hbm(store_sram(y));\n\
             }}\n"
        );
        let module =
            lower_program(&check_program(&parse(&src).expect("parse")).expect("tc")).expect("ir");
        let plans =
            plan_module_gpu_fusion_with_config(&module, &TcFusionConfig::force_tc(silicon.clone()))
                .expect("tc fusion");
        let tc = &plans[&format!("vit_fc1_{label}")].entry.tc_gemm_clusters[0];
        assert_eq!(
            (tc.schedule.tile_m, tc.schedule.tile_n),
            (128, 128),
            "{label}: expected 128x128 superopt tile, got {}x{}",
            tc.schedule.tile_m,
            tc.schedule.tile_n
        );
        for tgt in [PtxTarget::Sm75, PtxTarget::Sm80, PtxTarget::Sm90] {
            let ptx = emit_fused_plans_ptx(&plans, tgt)
                .expect("ptx")
                .expect("some");
            let (cubin, log) = session
                .compile_ptx_for_target_with_log(&ptx, tgt)
                .expect("cuLink");
            assert!(cubin.starts_with(b"\x7fELF"));
            let st = parse_ptxas_log(&log);
            assert_eq!(
                st.max_lmem_bytes, 0,
                "{label} {tgt} lmem={}\n{log}",
                st.max_lmem_bytes
            );
            assert_eq!(
                st.total_spill_stores + st.total_spill_loads,
                0,
                "{label} {tgt} spills\n{log}"
            );
        }
        let a_v: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 3) % 19) as f32 - 9.0) * 0.03125)
            .collect();
        let b_v: Vec<f32> = (0..n * k)
            .map(|i| (((i * 13 + 7) % 17) as f32 - 8.0) * 0.03125)
            .collect();
        let bias_v: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.03125).collect();
        let args = make_args(
            &[vec![m, k], vec![n, k], vec![1, n]],
            &[a_v.clone(), b_v.clone(), bias_v.clone()],
        );
        let rep = run_function_gpu_with_lib(
            &kernels,
            &module,
            &format!("vit_fc1_{label}"),
            &args,
            GpuExecMode::TensorCoreFused,
        )
        .expect("gpu 128x128");
        let RuntimeValue::Tensor(gt) = rep.result else {
            panic!("expected tensor");
        };
        let gpu_out = gt.to_f32_vec().expect("f32");
        // Verify sampled rows (including boundary row m-1 & col n-1!) against exact CPU math!
        let mut max_err = 0.0_f32;
        for &r in &[0, 63, 64, 127, 128, m - 1] {
            for &c in &[0, 63, 64, 127, 128, n - 1] {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    acc += f64::from(a_v[r * k + kk]) * f64::from(b_v[c * k + kk]);
                }
                let x = (acc + f64::from(bias_v[c])) as f32;
                let u = 0.797_884_6_f32 * (x + 0.044_715_f32 * x * x * x);
                let expected = 0.5 * x * (1.0 + u.tanh());
                max_err = max_err.max((gpu_out[r * n + c] - expected).abs());
            }
        }
        assert!(
            max_err <= 2.0e-3,
            "{label} 128x128 parity failed: max_err={max_err:.3e}"
        );
        eprintln!(
            "[M39 128x128 {label}] 0-spill sm_75/sm_80/sm_90 CUBIN + live parity max_err={max_err:.3e} PASS"
        );
    }
}
