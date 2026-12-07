#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Milestone 63 Hard Gates — Self-Evolving Compiler Engine (`strata evolve`),
//! PipeLink Composable Megakernels, & Dataflow-Verified PTX Fence Elision.

use std::fs;
use std::path::PathBuf;

use strata_cli::compile_source;
use strata_codegen_ptx::{PtxTarget, elide_redundant_ptx_fences};
use strata_opt::{PipeLinkError, PipeStage, TileContract, TileLayout, link_pipelink_megakernel};
use strata_runtime::evolve_runner::evolve_str_workload_live;
use strata_runtime::{CudaSession, parse_ptxas_log};
use strata_types::{DType, MemoryTier};

#[test]
fn m63_fence_elision_is_sound_and_compiles_zero_spill_cubin() {
    // Kernel with BOTH:
    //  1) A live RAW + WAR barrier pair inside a loop (MUST NOT be elided!), AND
    //  2) Redundant duplicate `bar.sync 0;`, trailing post-read `bar.sync 0;`, and duplicate
    //     `membar.cta;` outside the loop (MUST be elided!).
    let kernel_body = ".visible .entry m63_fence_soundness(\n\
         \t.param .u64 p_out\n\
         )\n\
         {\n\
         \t.shared .align 16 .f32 sh[32];\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_lane;\n\
         \t.reg .u32 %r_i;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .pred %p0;\n\
         \t.reg .f32 %f0;\n\
         \t.reg .f32 %f1;\n\
         \t.reg .u64 %rd0;\n\
         \tld.param.u64 %rd0, [p_out];\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tand.b32 %r_lane, %r_tid, 31;\n\
         \tsetp.eq.u32 %p0, %r_lane, 0;\n\
         \tshl.b32 %r_sh, %r_tid, 2;\n\
         \tmov.u32 %r_st, sh;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tmov.u32 %r_i, 0;\n\
         \tmov.f32 %f1, 0f00000000;\n\
         L_LOOP:\n\
         \tst.shared.f32 [%r_sh], 0f3f800000;\n\
         \tbar.sync 0;\n\
         \tbar.sync 0;\n\
         \tld.shared.f32 %f0, [%r_sh];\n\
         \tadd.f32 %f1, %f1, %f0;\n\
         \tbar.sync 0;\n\
         \tadd.u32 %r_i, %r_i, 1;\n\
         \tsetp.lt.u32 %p0, %r_i, 4;\n\
         \t@%p0 bra L_LOOP;\n\
         \tld.shared.f32 %f0, [%r_sh];\n\
         \tbar.sync 0;\n\
         \tmembar.cta;\n\
         \tmembar.cta;\n\
         \tst.global.f32 [%rd0], %f1;\n\
         \tret;\n\
         }\n";
    let ptx_sm75 = format!(".version 8.0\n.target sm_75\n.address_size 64\n\n{kernel_body}");

    let (elided_ptx, stats) = elide_redundant_ptx_fences(&ptx_sm75, PtxTarget::Sm75).unwrap();
    // 4 barriers total:
    //  - #1 after st.shared (RAW): KEPT
    //  - #2 immediate duplicate: ELIDED
    //  - #3 after ld.shared before bra L_LOOP (WAR): KEPT (soundness!)
    //  - #4 after ld.shared straight-line before ret;: ELIDED
    assert_eq!(stats.barriers_seen, 4);
    assert_eq!(stats.barriers_elided, 2);
    assert_eq!(stats.membars_seen, 2);
    assert_eq!(stats.membars_elided, 1);
    assert_eq!(stats.hoistable_uniform_blocks, 1);
    assert!(elided_ptx.contains("elided redundant bar.sync 0;"));

    // Compile rewritten PTX through NVIDIA real cuLink* across sm_75 + sm_80 + sm_89 -> 0 spills!
    let session = CudaSession::new(0).expect("live NVIDIA GPU required");
    for tgt in [PtxTarget::Sm75, PtxTarget::Sm80, PtxTarget::Sm89] {
        let ptx_tgt = format!(
            ".version 8.0\n.target {}\n.address_size 64\n\n{kernel_body}",
            tgt.sm_str()
        );
        let (elided_tgt, _) = elide_redundant_ptx_fences(&ptx_tgt, tgt).unwrap();
        let (_cubin, log) = session
            .compile_ptx_for_target_with_opts(&elided_tgt, tgt, None)
            .unwrap();
        let st = parse_ptxas_log(&log);
        assert_eq!(
            st.total_spill_stores + st.total_spill_loads + st.max_stack_frame_bytes,
            0,
            "target {} must compile with 0 spills",
            tgt.sm_str()
        );
    }
}

#[test]
fn m63_pipelink_chains_three_stages_zero_spill_and_enforces_contracts() {
    let reg_tile = TileContract {
        tile_m: 64,
        tile_n: 64,
        dtype: DType::Bf16,
        tier: MemoryTier::Reg,
        layout: TileLayout::RegisterMmaFragment,
        alignment_bytes: 16,
    };
    let sram_tile = TileContract {
        tile_m: 64,
        tile_n: 64,
        dtype: DType::Bf16,
        tier: MemoryTier::Sram,
        layout: TileLayout::Swizzled128B,
        alignment_bytes: 16,
    };
    let stages = vec![
        PipeStage {
            name: "rmsnorm_in".to_owned(),
            input: sram_tile.clone(),
            output: reg_tile.clone(),
            local_sram_bytes: 8 * 1024,
            unfused_hbm_bytes: 16 * 1024 * 1024,
            flops: 2_000_000,
        },
        PipeStage {
            name: "tc_gemm_w4".to_owned(),
            input: reg_tile.clone(),
            output: reg_tile.clone(),
            local_sram_bytes: 28 * 1024,
            unfused_hbm_bytes: 32 * 1024 * 1024,
            flops: 128_000_000,
        },
        PipeStage {
            name: "swiglu_epilogue".to_owned(),
            input: reg_tile,
            output: sram_tile.clone(),
            local_sram_bytes: 4 * 1024,
            unfused_hbm_bytes: 16 * 1024 * 1024,
            flops: 4_000_000,
        },
    ];

    let plan = link_pipelink_megakernel(&stages, 48 * 1024).unwrap();
    assert_eq!(plan.unfused_stage_count, 3);
    assert_eq!(plan.linked_groups.len(), 1);
    assert_eq!(plan.linked_groups[0].stages.len(), 3);
    assert_eq!(plan.total_hbm_spills_eliminated, 48 * 1024 * 1024);
    assert!(plan.peak_sram_bytes <= 48 * 1024);

    // Contract violation (dtype mismatch) MUST be rejected!
    let bad_stage = PipeStage {
        name: "bad_consumer".to_owned(),
        input: TileContract {
            dtype: DType::F32,
            ..sram_tile.clone()
        },
        output: sram_tile,
        local_sram_bytes: 4 * 1024,
        unfused_hbm_bytes: 4 * 1024 * 1024,
        flops: 1_000,
    };
    let err = link_pipelink_megakernel(&[stages[2].clone(), bad_stage], 48 * 1024).unwrap_err();
    assert!(matches!(err, PipeLinkError::ContractMismatch { .. }));
}

#[test]
fn m63_live_cold_start_strata_evolve_beats_gen0_across_three_workloads() {
    let session = CudaSession::new(0).expect("live NVIDIA GPU required");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();

    let workloads = [
        ("examples/matmul.str", 512_u32, 512_u32, 512_u32),
        (
            "bench/suites/ternary_t158_linear.str",
            512_u32,
            1024_u32,
            512_u32,
        ),
        (
            "examples/qwen4_decode_native.str",
            256_u32,
            1024_u32,
            1024_u32,
        ),
    ];

    let cache_path = root.join(".strata-cache").join("evolved_plans.json");
    let mut records = Vec::new();

    for (rel_path, m, k, n) in workloads {
        let full_path = root.join(rel_path);
        let src = fs::read_to_string(&full_path)
            .unwrap_or_else(|e| panic!("failed to read `{}`: {e}", full_path.display()));
        let module = compile_source(rel_path, &src, false)
            .unwrap_or_else(|e| panic!("compile failed for `{rel_path}`:\n{e}"));

        let report = evolve_str_workload_live(&session, rel_path, &module, m, k, n, 6, None)
            .unwrap_or_else(|e| panic!("evolve failed for `{rel_path}`: {e}"));

        let r = &report.record;
        eprintln!(
            "[M63 EVOLVE] {rel_path} ({m}x{k}x{n}) | Gen0={:.2} us -> Evolved={:.2} us ({:.2}x) | gene={} | spills={} B | err={:.3e}",
            r.baseline_us,
            r.evolved_us,
            r.speedup,
            r.winning_gene,
            r.spills_bytes,
            r.parity_max_err
        );

        assert_eq!(r.spills_bytes, 0, "winning gene must have 0 spills");
        assert!(
            r.parity_max_err <= 2e-2,
            "parity error too high on `{rel_path}`: {}",
            r.parity_max_err
        );
        assert!(
            r.speedup >= 1.5,
            "cold-start evolution on `{rel_path}` must achieve >= 1.5x speedup, got {:.3}x (base={:.2} us, best={:.2} us)",
            r.speedup,
            r.baseline_us,
            r.evolved_us
        );
        records.push(report.record);
    }

    // Persist all 3 verified plans together into `.strata-cache/evolved_plans.json` and verify!
    strata_opt::save_evolved_plans_json(&cache_path, &records).unwrap();
    let json = fs::read_to_string(&cache_path).unwrap();
    assert!(json.contains("\"evolved_plans\""));
    assert!(json.contains("examples/matmul.str"));
    assert!(json.contains("bench/suites/ternary_t158_linear.str"));
    assert!(json.contains("examples/qwen4_decode_native.str"));
}
