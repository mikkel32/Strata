#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 32 Live Silicon Proof:
//! 1. Live GPU Hardware Prober (`hw_probe.rs`): Driver API attributes, `< 50 ms` micro-probe
//!    measuring physical HBM GB/s, L2 GB/s, FP32 TFLOP/s, TC TFLOP/s, UUID caching, and feeding
//!    live physical ceilings directly into `strata-roofline`.
//! 2. Cross-target (`sm_75`, `sm_80`, `sm_90`) real NVIDIA `cuLink*` ELF64 CUBIN zero-spill proof
//!    across all 4 micro-probe kernels and all 4 superopt TC tile geometries (`64x64`, `128x64`,
//!    `64x128`, `128x128`) + XOR/Pad swizzle + Persistent CTA waves + Split-K!
//! 3. Evolutionary Wave-Quantized Superoptimizer beating v6.1 hand-tuned defaults across 3 distinct
//!    shapes live on RTX 2070 SUPER: Skinny `[64, 4096, 1024]`, Square `[2048, 2048, 2048]`, and
//!    ViT MLP/QKV `[2560, 768, 3072]`.
//! 4. Intelligent VRAM-Budget Planner fitting 258M-param DINOv3 ViT-B/16 inside live free VRAM.

use std::collections::BTreeMap;
use std::path::PathBuf;

use strata_codegen_ptx::{PtxTarget, emit_hw_probe_only_ptx, emit_superopt_tc_gemm_ptx};
use strata_ir::lower_program;
use strata_opt::{ModelMemorySpec, SuperoptConfig, SwizzleMode, plan_vram_execution};
use strata_roofline::analyze_function_with_profile;
use strata_runtime::hw_probe::probe_live_hardware;
use strata_runtime::superopt_runner::{benchmark_v61_default_tc_gemm, superopt_tc_gemm};
use strata_runtime::{CudaSession, detect_cuda_devices, parse_ptxas_log};
use strata_syntax::parse;
use strata_types::check_program;

#[test]
fn m32_cubin_zero_spill_across_sm75_sm80_sm90() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");

    let test_configs = [
        SuperoptConfig {
            tile_m: 64,
            tile_n: 64,
            tile_k: 32,
            warp_m: 2,
            warp_n: 2,
            split_k: 4,
            stages: 2,
            swizzle_mode: SwizzleMode::Xor,
            l2_group_m: 8,
            maxrregcount: 0,
            persistent_cta_waves: 0,
        },
        SuperoptConfig {
            tile_m: 128,
            tile_n: 64,
            tile_k: 32,
            warp_m: 4,
            warp_n: 2,
            split_k: 1,
            stages: 2,
            swizzle_mode: SwizzleMode::Pad,
            l2_group_m: 4,
            maxrregcount: 128,
            persistent_cta_waves: 2,
        },
        SuperoptConfig {
            tile_m: 64,
            tile_n: 128,
            tile_k: 32,
            warp_m: 2,
            warp_n: 4,
            split_k: 2,
            stages: 2,
            swizzle_mode: SwizzleMode::Xor,
            l2_group_m: 8,
            maxrregcount: 0,
            persistent_cta_waves: 0,
        },
        SuperoptConfig {
            tile_m: 128,
            tile_n: 128,
            tile_k: 32,
            warp_m: 4,
            warp_n: 2,
            split_k: 1,
            stages: 2,
            swizzle_mode: SwizzleMode::Xor,
            l2_group_m: 8,
            maxrregcount: 128,
            persistent_cta_waves: 2,
        },
    ];

    for target in [PtxTarget::Sm75, PtxTarget::Sm80, PtxTarget::Sm90] {
        // 1. HW micro-probe kernels: 0 spills
        let ptx_hp = emit_hw_probe_only_ptx(target).expect("emit hw_probe PTX");
        let (cubin_hp, log_hp) = session
            .compile_ptx_for_target_with_log(&ptx_hp, target)
            .unwrap_or_else(|e| panic!("cuLink* hw_probe failed on {}: {e}", target.sm_str()));
        assert!(cubin_hp.starts_with(b"\x7fELF"));
        let st_hp = parse_ptxas_log(&log_hp);
        assert_eq!(st_hp.total_spill_stores + st_hp.total_spill_loads, 0);
        eprintln!(
            "[M32 HW-PROBE CUBIN {}] max_regs={} lmem={}B spill=0B cubin={}B",
            target.sm_str(),
            st_hp.max_registers,
            st_hp.max_lmem_bytes,
            cubin_hp.len()
        );

        // 2. All 4 Superopt TC GEMM geometries + Pad/Xor + Split-K + Persistent Waves: 0 spills!
        for cfg in &test_configs {
            let ptx = emit_superopt_tc_gemm_ptx(cfg, target).expect("emit superopt PTX");
            let max_r = (cfg.maxrregcount > 0).then_some(cfg.maxrregcount);
            let (cubin, log) = session
                .compile_ptx_for_target_with_opts(&ptx, target, max_r)
                .unwrap_or_else(|e| {
                    panic!(
                        "cuLink* superopt `{}` failed on {}: {e}",
                        cfg.label(),
                        target.sm_str()
                    )
                });
            assert!(cubin.starts_with(b"\x7fELF"));
            let st = parse_ptxas_log(&log);
            let spills = st.total_spill_stores + st.total_spill_loads + st.max_lmem_bytes;
            eprintln!(
                "[M32 SUPEROPT CUBIN {}] {:<42} regs={:<3} spill={}B",
                target.sm_str(),
                cfg.label(),
                st.max_registers,
                spills
            );
            assert_eq!(
                spills,
                0,
                "unexpected spill on {} {}",
                target.sm_str(),
                cfg.label()
            );
        }
    }
}

#[test]
fn live_gpu_m32_hw_probe_roofline_superopt_and_vram_planner() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");

    // 1. Live GPU Silicon Introspection (< 50 ms probe + UUID cache round-trip)
    let tmp_dir = std::env::temp_dir().join("strata_m32_test");
    let hw_cache = tmp_dir.join("hw_profile.json");
    let so_cache = tmp_dir.join("superopt_schedules.json");
    let _ = std::fs::remove_file(&hw_cache);
    let _ = std::fs::remove_file(&so_cache);

    let hw = probe_live_hardware(&session, &hw_cache, true).expect("live hw probe");
    eprintln!("\n{hw}\n");
    assert!(!hw.from_cache);
    assert!(hw.sm_count >= 1);
    assert!(hw.l2_cache_bytes >= 512 * 1024);
    assert!(hw.max_sram_per_block_optin >= 48 * 1024);
    assert!(
        hw.measured_hbm_bw_gb_s >= 100.0,
        "measured HBM BW too low: {}",
        hw.measured_hbm_bw_gb_s
    );
    assert!(
        hw.measured_l2_bw_gb_s > hw.measured_hbm_bw_gb_s,
        "L2 BW ({:.1}) must exceed HBM BW ({:.1})",
        hw.measured_l2_bw_gb_s,
        hw.measured_hbm_bw_gb_s
    );
    assert!(
        hw.measured_fp32_tflops >= 2.0,
        "measured FP32 too low: {}",
        hw.measured_fp32_tflops
    );
    assert!(
        hw.measured_tc_tflops > hw.measured_fp32_tflops * 1.5,
        "measured TC ({:.2}) must exceed FP32 ({:.2})",
        hw.measured_tc_tflops,
        hw.measured_fp32_tflops
    );
    assert!(
        hw.probe_wall_ms < 100.0,
        "micro-probe suite should finish quickly (< 100 ms, target < 50 ms), got {:.1} ms",
        hw.probe_wall_ms
    );

    // Verify UUID cache hit works and refreshes live free_vram_bytes!
    let hw_cached = probe_live_hardware(&session, &hw_cache, false).expect("cached hw probe");
    assert!(hw_cached.from_cache);
    assert_eq!(hw_cached.device_uuid, hw.device_uuid);
    assert!((hw_cached.measured_tc_tflops - hw.measured_tc_tflops).abs() < 0.05);

    // 2. Feed live physical ceilings directly into `strata-roofline`!
    let src = r#"
        fn vit_mlp<M, K, N>(
            x: Tensor<bf16, [M, K], HBM>,
            w: Tensor<bf16, [K, N], HBM>,
        ) -> Tensor<bf16, [M, N], HBM> {
            return store_hbm(store_sram(matmul(load_reg(load_sram(x)), load_reg(load_sram(w)))));
        }
    "#;
    let ast = parse(src).expect("parse");
    let typed = check_program(&ast).expect("check");
    let ir_mod = lower_program(&typed).expect("lower");
    let dims = BTreeMap::from([
        ("M".to_owned(), 2560),
        ("K".to_owned(), 768),
        ("N".to_owned(), 3072),
    ]);
    let live_roof =
        analyze_function_with_profile(&ir_mod, "vit_mlp", hw.to_roofline_profile(), &dims)
            .expect("live roofline");
    eprintln!("[M32 LIVE ROOFLINE]\n{live_roof}\n");
    assert!((live_roof.peak_tflops - hw.measured_tc_tflops).abs() < 0.01);

    // 3. Live VRAM-Budget Planner on live free VRAM for 258M DINOv3 ViT-B/16!
    let dino_spec = ModelMemorySpec::dinov3_vit_b16(32);
    let plan = plan_vram_execution(&dino_spec, hw.free_vram_bytes, 0.90)
        .expect("DINOv3 ViT-B/16 must fit inside live GPU free VRAM");
    eprintln!("[M32 LIVE VRAM PLANNER]\n{plan}\n");
    assert!(plan.total_vram_bytes <= plan.budget_vram_bytes);

    // 4. Evolutionary Superoptimizer live race against v6.1 hand-tuned default across 3 shapes!
    let shapes = [
        ("skinny", 64_u32, 4096_u32, 1024_u32),
        ("square", 2048, 2048, 2048),
        ("vit_mlp_qkv", 2560, 768, 3072),
    ];
    let mut wins = 0_usize;
    for (name, m, k, n) in shapes {
        let (base_us, base_tf) =
            benchmark_v61_default_tc_gemm(&session, m, k, n, 20).expect("v6.1 baseline");
        let rep =
            superopt_tc_gemm(&session, &hw, &so_cache, m, k, n, 4000, 20, true).expect("superopt");
        let w = &rep.winner;
        let speedup = base_us / w.measured_us;
        eprintln!(
            "[M32 SUPEROPT {name:<11} {m}x{k}x{n}] v6.1={base_us:.1} us ({base_tf:.2} TF/s) -> Winner `{}`: {:.1} us ({:.2} TF/s, {:.2}x!) | regs={} spill=0B occ={} CTA/SM wave_eff={:.2} | gens={} evals={}",
            w.winner.label(),
            w.measured_us,
            w.achieved_tflops,
            speedup,
            w.registers_used,
            w.ctas_per_sm,
            w.wave_efficiency,
            rep.generations_run,
            rep.candidates_evaluated
        );
        assert!(
            w.measured_us < base_us,
            "superopt must beat v6.1 default on {name} ({m}x{k}x{n}): {:.1} us vs {:.1} us",
            w.measured_us,
            base_us
        );
        wins += 1;
    }
    assert_eq!(wins, 3);

    // Verify persistent cache hit on second lookup
    let hit = superopt_tc_gemm(&session, &hw, &so_cache, 2560, 768, 3072, 1000, 20, false)
        .expect("cache hit");
    assert!(hit.cache_hit);

    let _ = std::fs::remove_dir_all(&tmp_dir);
    let _ = PathBuf::new();
}
