pub mod autotune;
pub mod bitplane;
pub mod evolve;
pub mod fuse_gpu;
pub mod hot_neuron;
pub mod lut_vq;
pub mod passes;
pub mod pipelink;
pub mod procedural;
pub mod quantizer;
mod rewrite;
pub mod sched_lower;
pub mod superopt;
pub mod tc_fusion;
pub mod tiling;
pub mod vram_planner;
pub mod vram_virtualize;

use strata_ir::{IrBuildError, Module, verify};

pub use autotune::{
    ScheduleCache, ScheduleCacheKey, TuneCandidate, TuneKernelKind, TunedScheduleEntry,
    generate_gemm_tune_candidates, generate_jagged_moe_tune_candidates,
    generate_t158_tune_candidates, generate_tc_splitk_candidates, generate_tc_tune_candidates,
};
pub use bitplane::{
    BitPlaneVramPlan, PackedBitPlane24, PackedBitPlane34, bp_f16_bits_to_f32, bp_f32_to_f16_bits,
    lower_bitplane_weights, pack_bitplane24_f32, pack_bitplane34_f32, plan_bitplane_vram_split,
};
pub use evolve::{
    ArmPosterior, EvolveGene, EvolveObservation, EvolvedPlanRecord, MutationArm,
    SelfEvolvingCompiler, save_evolved_plans_json,
};
pub use hot_neuron::{
    HotNeuronPlan, SplitHotColdFfnWeights, calibrate_hot_neurons, split_ffn_weights_hot_cold,
};
pub use lut_vq::{
    LutVqFormat, LutVqQuantizedMatrix, lut_vq_bwd_cpu, lut_vq_matmul_cpu,
    pack_lut_codes_u6_coalesced, pack_lut_codes_u8_coalesced, quantize_weight_lut_vq,
    unpack_lut_code_u6,
};
pub use pipelink::{
    LinkedMegakernelGroup, PipeLinkError, PipeLinkPlan, PipeStage, TileContract, TileLayout,
    link_pipelink_megakernel,
};
pub use procedural::{
    PROC_HASH_BLK, PROC_HASH_C1, PROC_HASH_C2, ProceduralGrads, ProceduralWeightConfig,
    ProceduralWeightParams, lower_procedural_weights, procedural_gemm_bwd_cpu,
    procedural_gemm_fwd_cpu, procedural_hash_blk64,
};
pub use superopt::{
    EvolutionarySuperopt, SiliconSpec, SuperoptArchRecommendation, SuperoptCache,
    SuperoptCacheEntry, SuperoptConfig, SuperoptObservation, SurrogateEval, SwizzleMode,
    evaluate_surrogate, recommend_arch_strategy,
};
pub use vram_planner::{
    CheckpointPolicy, ModelMemorySpec, TeacherStorageMode, VramExecutionPlan, plan_vram_execution,
};
pub use vram_virtualize::{
    ActivationVirtualStrategy, AsyncCopyDirection, CpuOptimOffloadNode, ResidencyTier,
    TensorResidencyDecision, VirtualAsyncCopyEdge, VirtualizedVramSchedule, VramVirtualizeError,
    VramVirtualizeOptions, virtualize_vram,
};

pub use fuse_gpu::{
    BlockFusionPlan, ExecStep, FunctionFusionPlan, FusedElemCluster, FusedGemmCluster, FusedInput,
    FusedOp, FusedOutput, FusedRowReduceCluster, plan_module_gpu_fusion,
    plan_module_gpu_fusion_with_config,
};
pub use passes::{cse, dce, eliminate_redundant_moves_and_fuse, sink_bit_unpack};
pub use quantizer::{
    LayerQuantStats, LayerSensitivity, QuantFormat, QuantizationReport, QuantizeConfig,
    QuantizedWeightMatrix, assign_auto_precisions, effective_fwht_block, fwht_block_inplace,
    fwht_rows, is_protected_layer_name, kl_divergence_logits, output_mse_and_sqnr_db,
    quantize_rtn_dequant, quantize_weight_fwht_gptq, score_layer_sensitivity,
};
pub use sched_lower::{SchedLowerError, lower_to_sched_ir};
pub use tc_fusion::{
    BroadcastMode, FusedNormCluster, FusedTcGemmCluster, NormKind, TcEpilogueInput, TcEpilogueOp,
    TcFusionConfig, TcFusionPolicy, TcPrologue, classify_broadcast, select_tc_schedule,
};
pub use tiling::{TileLowerError, lower_to_tile_ir, search_best_schedule};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OptStats {
    pub unpacks_sunk: usize,
    pub moves_fused: usize,
    pub cse_deduped: usize,
    pub dce_removed: usize,
}

/// Run the full verified `TensorIR -> TensorIR` optimization pipeline to convergence:
/// bit-unpack sinking -> redundant `move_tier` elimination / fusion -> CSE -> DCE.
pub fn optimize_module(module: &Module) -> Result<(Module, OptStats), IrBuildError> {
    verify(module).map_err(IrBuildError::VerificationFailed)?;
    let mut cur = module.clone();
    let mut stats = OptStats::default();

    for _ in 0..4 {
        let (m1, s1) = sink_bit_unpack(&cur)?;
        let (m2, s2) = eliminate_redundant_moves_and_fuse(&m1)?;
        let (m3, s3) = cse(&m2)?;
        let (m4, s4) = dce(&m3)?;

        stats.unpacks_sunk += s1;
        stats.moves_fused += s2;
        stats.cse_deduped += s3;
        stats.dce_removed += s4;
        cur = m4;

        if s1 == 0 && s2 == 0 && s3 == 0 && s4 == 0 {
            break;
        }
    }

    verify(&cur).map_err(IrBuildError::VerificationFailed)?;
    Ok((cur, stats))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use strata_codegen_cpu::{TensorData, TensorValue, run_function, run_tile_kernel};
    use strata_ir::{lower_program, verify, verify_tile_module};
    use strata_roofline::{GpuTarget, analyze_function};
    use strata_syntax::parse;
    use strata_types::{Bf16, MemoryTier, PackedT158, check_program};

    use crate::{lower_to_tile_ir, optimize_module};

    fn compile(src: &str) -> strata_ir::Module {
        let ast = parse(src).expect("parse");
        let typed = check_program(&ast).expect("typecheck");
        lower_program(&typed).expect("lower")
    }

    #[test]
    fn fusion_and_unpack_sinking_cut_hbm_traffic_and_raise_roofline_ai() {
        // Deliberately unfused kernel: spills matmul result to HBM before bias+silu,
        // and spills prematurely unpacked t1.58 weights to HBM before reloading!
        let src = r#"
            fn unfused_ternary_mlp<M, K, N>(
                x_hbm: Tensor<bf16, [M, K], HBM>,
                w_hbm: Tensor<t1.58, [K, N], HBM>,
                bias_hbm: Tensor<bf16, [M, N], HBM>,
            ) -> Tensor<bf16, [M, N], HBM> {
                let x_reg = load_reg(load_sram(x_hbm));
                let w_packed = load_reg(load_sram(w_hbm));
                let w_unpacked_spill = store_hbm(store_sram(unpack<bf16>(w_packed)));
                let w_reg = load_reg(load_sram(w_unpacked_spill));

                let prod_spill = store_hbm(store_sram(matmul(x_reg, w_reg)));
                let prod_reg = load_reg(load_sram(prod_spill));
                let bias_reg = load_reg(load_sram(bias_hbm));
                let act = silu(add(prod_reg, bias_reg));
                return store_hbm(store_sram(act));
            }
        "#;
        let before = compile(src);
        let (after, stats) = optimize_module(&before).expect("optimize");
        assert!(verify(&after).is_ok());
        assert!(
            stats.unpacks_sunk >= 1,
            "expected bit-unpack sinking: {stats:?}"
        );
        assert!(
            stats.moves_fused >= 1,
            "expected HBM spill fusion: {stats:?}"
        );
        assert!(
            stats.dce_removed > 0,
            "expected dead spill stores removed: {stats:?}"
        );

        let dims = BTreeMap::from([
            ("M".to_owned(), 64),
            ("K".to_owned(), 4096),
            ("N".to_owned(), 4096),
        ]);
        let r_before = analyze_function(&before, "unfused_ternary_mlp", GpuTarget::H100, &dims)
            .expect("roofline before");
        let r_after = analyze_function(&after, "unfused_ternary_mlp", GpuTarget::H100, &dims)
            .expect("roofline after");

        assert!(
            r_after.hbm_bytes_total < r_before.hbm_bytes_total / 3,
            "fusion + unpack sinking must dramatically cut HBM bytes: after={}B vs before={}B",
            r_after.hbm_bytes_total,
            r_before.hbm_bytes_total
        );
        assert!(
            r_after.arithmetic_intensity > r_before.arithmetic_intensity * 3.0,
            "arithmetic intensity must jump: after={:.2} vs before={:.2}",
            r_after.arithmetic_intensity,
            r_before.arithmetic_intensity
        );

        // Numerical parity on CPU oracle between unoptimized, optimized TensorIR, and TileIR!
        let x = TensorValue {
            shape: vec![4, 6],
            tier: MemoryTier::Hbm,
            data: TensorData::Bf16(
                (0..24)
                    .map(|i| Bf16::from_f32(((i as f32) * 0.25) - 2.0))
                    .collect(),
            ),
        };
        let w = TensorValue {
            shape: vec![6, 5],
            tier: MemoryTier::Hbm,
            data: TensorData::T1_58(
                PackedT158::pack(
                    &(0..30)
                        .map(|i| match i % 3 {
                            0 => 1,
                            1 => -1,
                            _ => 0,
                        })
                        .collect::<Vec<_>>(),
                )
                .expect("pack"),
            ),
        };
        let bias = TensorValue {
            shape: vec![4, 5],
            tier: MemoryTier::Hbm,
            data: TensorData::Bf16(vec![Bf16::from_f32(0.5); 20]),
        };
        let inputs = [x, w, bias];

        let ref_out = run_function(&before, "unfused_ternary_mlp", &inputs).expect("ref");
        let opt_out = run_function(&after, "unfused_ternary_mlp", &inputs).expect("opt");
        assert_eq!(
            ref_out, opt_out,
            "optimized TensorIR must match unoptimized bit-for-bit"
        );

        let small_dims = BTreeMap::from([
            ("M".to_owned(), 4),
            ("K".to_owned(), 6),
            ("N".to_owned(), 5),
        ]);
        let tile_mod =
            lower_to_tile_ir(&after, GpuTarget::H100, &small_dims).expect("lower TileIR");
        assert!(
            verify_tile_module(&tile_mod, Some(GpuTarget::H100.profile().sram_per_sm_bytes))
                .is_ok()
        );

        let tile_out =
            run_tile_kernel(&tile_mod, "unfused_ternary_mlp", &inputs).expect("run TileIR");
        let ref_f32 = ref_out.to_f32_vec().expect("ref f32");
        let tile_f32 = tile_out.to_f32_vec().expect("tile f32");
        for (a, b) in ref_f32.iter().zip(&tile_f32) {
            assert!(
                (a - b).abs() <= 1e-2,
                "TileIR bf16 parity failed: {a} vs {b}"
            );
        }
    }

    #[test]
    fn tile_ir_f32_matmul_epilogue_matches_tensor_ir_within_1e_5() {
        let src = r#"
            fn f32_gemm_relu<M, K, N>(
                a: Tensor<f32, [M, K], HBM>,
                b: Tensor<f32, [K, N], HBM>,
                bias: Tensor<f32, [M, N], HBM>,
            ) -> Tensor<f32, [M, N], HBM> {
                let ar = load_reg(load_sram(a));
                let br = load_reg(load_sram(b));
                let bias_r = load_reg(load_sram(bias));
                let y = relu(add(matmul(ar, br), bias_r));
                return store_hbm(store_sram(y));
            }
        "#;
        let module = compile(src);
        let (opt_mod, _) = optimize_module(&module).expect("opt");
        let dims = BTreeMap::from([
            ("M".to_owned(), 40),
            ("K".to_owned(), 36),
            ("N".to_owned(), 38),
        ]);
        let tile_mod = lower_to_tile_ir(&opt_mod, GpuTarget::A100, &dims).expect("tile");

        let a = TensorValue {
            shape: vec![40, 36],
            tier: MemoryTier::Hbm,
            data: TensorData::F32((0..40 * 36).map(|i| ((i as f32) * 0.03).sin()).collect()),
        };
        let b = TensorValue {
            shape: vec![36, 38],
            tier: MemoryTier::Hbm,
            data: TensorData::F32((0..36 * 38).map(|i| ((i as f32) * 0.05).cos()).collect()),
        };
        let bias = TensorValue {
            shape: vec![40, 38],
            tier: MemoryTier::Hbm,
            data: TensorData::F32((0..40 * 38).map(|i| ((i as f32) * 0.01) - 0.5).collect()),
        };
        let args = [a, b, bias];

        let ref_v = run_function(&module, "f32_gemm_relu", &args)
            .expect("ref")
            .to_f32_vec()
            .expect("f32");
        let tile_v = run_tile_kernel(&tile_mod, "f32_gemm_relu", &args)
            .expect("tile")
            .to_f32_vec()
            .expect("f32");

        for (idx, (r, t)) in ref_v.iter().zip(&tile_v).enumerate() {
            assert!(
                (r - t).abs() <= 1e-5,
                "TileIR f32 parity mismatch at {idx}: ref={r}, tile={t}"
            );
        }
    }
}
