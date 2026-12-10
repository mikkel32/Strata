mod emit_adamw_ema;
mod emit_basis_moe;
mod emit_bitplane_gemm;
mod emit_bittune;
mod emit_byte_patcher;
mod emit_chunked_ce;
mod emit_compiled_tc;
mod emit_convnext;
mod emit_convnext_vec;
mod emit_decode_megakernel;
mod emit_decode_sampler;
mod emit_dflash2;
mod emit_diffedit;
mod emit_dinov3_proto_loss;
mod emit_dinov3_proto_tc;
mod emit_dit_kernels;
mod emit_flash_attn;
mod emit_flash_attn_bias;
mod emit_flash_attn_sm80;
mod emit_flash_attn_tc;
mod emit_flash_attn_tc_bwd;
mod emit_flash_mla;
mod emit_fp8;
mod emit_fp8_blockscaled;
mod emit_fused;
mod emit_fused_vit_block;
mod emit_fwht;
mod emit_fwht_kv_cache;
mod emit_gated_recurrence;
mod emit_gated_recurrence_bwd;
mod emit_gemm;
mod emit_genesis_decode;
mod emit_genesis_prefill;
mod emit_gram_anchoring;
mod emit_gram_anchoring_128;
mod emit_grammar_mask;
mod emit_hot_cold_ffn;
mod emit_hw_probe;
mod emit_invent_v2;
mod emit_invented_mixer;
mod emit_invented_opt;
mod emit_jagged_bitcos_mma;
mod emit_jagged_t158_mma;
mod emit_jepa_value;
mod emit_koleo;
mod emit_latent_thought;
mod emit_llm_decode;
mod emit_llm_decode_g32;
mod emit_llm_decode_v2;
mod emit_lut_vq;
mod emit_megakernel;
mod emit_mma;
mod emit_mma_splitk;
mod emit_multi_lora;
mod emit_multimodal_patch;
mod emit_neuro_capsule;
mod emit_optim_compressed;
mod emit_p2p_allreduce;
mod emit_procedural_gemm;
mod emit_procedural_hash;
mod emit_qwen4_deltanet;
mod emit_qwen4_gated_resid;
mod emit_qwen4_qsa;
mod emit_runtime_moe;
mod emit_runtime_nd;
mod emit_runtime_nn;
mod emit_runtime_ops;
mod emit_sm100;
mod emit_sm120;
mod emit_sm90;
mod emit_special;
mod emit_strata_zip;
mod emit_superopt_tc;
mod emit_t158;
mod emit_t158_sparse;
mod emit_ttt_bwd;
mod emit_ttt_plastic;
mod emit_ttt_sram;
mod emit_tunable_gemm;
mod emit_varlen_vit_attn;
mod emit_vision_patchify;
mod emit_vit_epilogue;
mod emit_vit_fc1_gelu_tc;
mod emit_w4a16_decode_moe;
pub mod fence_elide;
pub mod target;
pub mod verify;

use std::collections::BTreeMap;
use std::fmt::Write;

use strata_ir::{
    BlockId, Module, Op, SchedModule, TileModule, UnaryOp, verify as verify_ir,
    verify_sched_module, verify_tile_module,
};
use strata_opt::{lower_to_sched_ir, lower_to_tile_ir, optimize_module};
use strata_types::{MemoryTier, ReduceKind, ValueType};

pub use emit_adamw_ema::emit_adamw_ema_only_ptx;
pub use emit_basis_moe::emit_basis_moe_only_ptx;
pub use emit_bitplane_gemm::emit_bitplane_gemm_only_ptx;
pub use emit_bittune::emit_bittune_only_ptx;
pub use emit_byte_patcher::emit_byte_patcher_only_ptx;
pub use emit_convnext::emit_convnext_only_ptx;
pub use emit_decode_megakernel::emit_decode_megakernel_only_ptx;
pub use emit_decode_sampler::emit_decode_sampler_only_ptx;
pub use emit_dflash2::emit_dflash2_only_ptx;
pub use emit_diffedit::emit_diffedit_only_ptx;
pub use emit_dinov3_proto_loss::emit_dinov3_proto_loss_only_ptx;
pub use emit_dit_kernels::emit_dit_only_ptx;
pub use emit_flash_attn_bias::emit_flash_attn_bias_only_ptx;
pub use emit_flash_attn_tc::emit_flash_attn_tc_only_ptx;
pub use emit_flash_mla::emit_flash_mla_only_ptx;
pub use emit_fp8::emit_fp8_only_ptx;
pub use emit_fp8_blockscaled::emit_fp8_blockscaled_only_ptx;
pub use emit_fused::emit_fused_plans_ptx;
pub use emit_fused_vit_block::emit_fused_vit_block_only_ptx;
pub use emit_fwht::emit_fwht_only_ptx;
pub use emit_fwht_kv_cache::emit_fwht_kv_cache_only_ptx;
pub use emit_gated_recurrence::emit_gated_recurrence_only_ptx;
pub use emit_genesis_decode::emit_genesis_decode_only_ptx;
pub use emit_gram_anchoring::emit_gram_anchoring_only_ptx;
pub use emit_grammar_mask::emit_grammar_mask_only_ptx;
pub use emit_hot_cold_ffn::emit_hot_cold_ffn_only_ptx;
pub use emit_hw_probe::emit_hw_probe_only_ptx;
pub use emit_invent_v2::emit_invent_v2_only_ptx;
pub use emit_invented_mixer::{MIXER_CKPT_STRIDE, emit_invented_mixer_only_ptx};
pub use emit_invented_opt::{
    InventedOptPtxSpec, emit_invented_opt_only_ptx, emit_specialized_invented_opt_ptx,
};
pub use emit_jagged_bitcos_mma::emit_jagged_bitcos_only_ptx;
pub use emit_jepa_value::emit_jepa_value_only_ptx;
pub use emit_koleo::emit_koleo_only_ptx;
pub use emit_latent_thought::emit_latent_thought_only_ptx;
pub use emit_llm_decode::emit_llm_decode_only_ptx;
pub use emit_lut_vq::emit_lut_vq_only_ptx;
pub use emit_megakernel::{
    TASK_NO_DEP, TaskDesc, TaskGraphOp, emit_l2_pinned_megakernel_v2_ptx,
    emit_taskgraph_megakernel_ptx,
};
pub use emit_mma_splitk::emit_mma_splitk_only_ptx;
pub use emit_multi_lora::emit_multi_lora_only_ptx;
pub use emit_multimodal_patch::emit_multimodal_patch_only_ptx;
pub use emit_neuro_capsule::emit_neuro_capsule_only_ptx;
pub use emit_optim_compressed::emit_optim_compressed_only_ptx;
pub use emit_p2p_allreduce::emit_p2p_allreduce_only_ptx;
pub use emit_procedural_gemm::emit_procedural_gemm_only_ptx;
pub use emit_qwen4_deltanet::emit_qwen4_deltanet_only_ptx;
pub use emit_qwen4_gated_resid::emit_qwen4_gated_resid_only_ptx;
pub use emit_qwen4_qsa::emit_qwen4_qsa_only_ptx;
pub use emit_runtime_ops::emit_runtime_ops_ptx;
pub use emit_sm90::emit_hopper_sm90a_ptx;
pub use emit_sm100::emit_blackwell_sm100a_ptx;
pub use emit_sm120::{emit_blackwell_sm120_ptx, emit_nvfp4_ste_only_ptx};
pub use emit_strata_zip::emit_strata_zip_only_ptx;
pub use emit_superopt_tc::emit_superopt_tc_gemm_ptx;
pub use emit_ttt_bwd::emit_ttt_bwd_only_ptx;
pub use emit_ttt_plastic::emit_ttt_plastic_only_ptx;
pub use emit_ttt_sram::{
    MUON_NS_A, MUON_NS_B, MUON_NS_C, MUON_NS_EPS, TTT_HEAD_DIM, emit_ttt_sram_only_ptx,
};
pub use emit_tunable_gemm::{
    emit_tunable_gemm_ptx, emit_tunable_jagged_moe_ptx, emit_tunable_t158_ptx,
    emit_tunable_tc_gemm_ptx,
};
pub use emit_varlen_vit_attn::emit_varlen_vit_attn_only_ptx;
pub use emit_vision_patchify::emit_vision_patchify_only_ptx;
pub use emit_vit_epilogue::emit_vit_epilogue_only_ptx;
pub use emit_w4a16_decode_moe::emit_w4a16_decode_moe_only_ptx;
pub use fence_elide::{FenceElideStats, elide_redundant_ptx_fences};
pub use target::{PtxError, PtxTarget, PtxVerifyError};
pub use verify::verify_ptx;

/// Emit verified NVIDIA PTX for Strata 7.0's Vision / DINOv3 runtime module (loaded lazily by
/// `GpuKernelLib` on first vision op call so non-vision workloads incur zero extra compile time).
pub fn emit_vision_runtime_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = emit_header(target);
    emit_vision_patchify::emit_vision_patchify_kernels(target, &mut out);
    out.push('\n');
    emit_varlen_vit_attn::emit_varlen_vit_attn_kernels(target, &mut out);
    out.push('\n');
    emit_vit_epilogue::emit_vit_epilogue_kernels(target, &mut out);
    out.push('\n');
    emit_fused_vit_block::emit_fused_vit_block_kernels(target, &mut out);
    out.push('\n');
    emit_dinov3_proto_loss::emit_dinov3_proto_loss_kernels(target, &mut out);
    out.push('\n');
    emit_gram_anchoring::emit_gram_anchoring_kernels(target, &mut out);
    out.push('\n');
    emit_koleo::emit_koleo_kernels(&mut out);
    out.push('\n');
    emit_adamw_ema::emit_adamw_ema_kernels(target, &mut out);
    out.push('\n');
    emit_convnext::emit_convnext_kernels(target, &mut out);
    out.push('\n');
    emit_fp8::emit_fp8_kernels(target, &mut out);
    out.push('\n');
    emit_fp8_blockscaled::emit_fp8_blockscaled_kernels(target, &mut out);
    out.push('\n');
    emit_fwht::emit_fwht_kernels(target, &mut out);
    out.push('\n');
    emit_strata_zip::emit_strata_zip_kernels(target, &mut out);
    out.push('\n');
    emit_basis_moe::emit_basis_moe_kernels(target, &mut out);
    out.push('\n');
    emit_optim_compressed::emit_optim_compressed_kernels(target, &mut out);
    out.push('\n');
    emit_invented_opt::emit_invented_opt_kernels(target, &mut out);
    out.push('\n');
    emit_invented_mixer::emit_invented_mixer_kernels(target, &mut out);
    out.push('\n');
    emit_lut_vq::emit_lut_vq_kernels(target, &mut out);
    out.push('\n');
    emit_procedural_gemm::emit_procedural_gemm_kernels(target, &mut out);
    out.push('\n');
    emit_ttt_sram::emit_ttt_sram_kernels(target, &mut out);
    out.push('\n');
    emit_ttt_bwd::emit_ttt_bwd_kernels(target, &mut out);
    out.push('\n');
    emit_ttt_plastic::emit_ttt_plastic_kernels(target, &mut out);
    out.push('\n');
    emit_sm120::emit_nvfp4_ste_kernels(target, &mut out);
    out.push('\n');
    emit_flash_attn_bias::emit_flash_attn_bias_kernels(target, &mut out);
    out.push('\n');
    emit_latent_thought::emit_latent_thought_kernels(target, &mut out);
    out.push('\n');
    emit_byte_patcher::emit_byte_patcher_kernels(target, &mut out);
    out.push('\n');
    emit_diffedit::emit_diffedit_kernels(target, &mut out);
    out.push('\n');
    emit_neuro_capsule::emit_neuro_capsule_kernels(target, &mut out);
    out.push('\n');
    emit_jepa_value::emit_jepa_value_kernels(target, &mut out);
    out.push('\n');
    emit_multimodal_patch::emit_multimodal_patch_kernels(target, &mut out);
    out.push('\n');
    emit_invent_v2::emit_invent_v2_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit verified NVIDIA PTX for Strata 9.0's Qwen4-35B-A3B decode/verify runtime module
/// (loaded lazily by `GpuKernelLib` on first Qwen4 call so training/vision workloads incur zero
/// extra JIT compile time).
pub fn emit_qwen4_runtime_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = emit_header(target);
    emit_qwen4_gated_resid::emit_qwen4_gated_resid_kernels(target, &mut out);
    out.push('\n');
    emit_qwen4_deltanet::emit_qwen4_deltanet_kernels(target, &mut out);
    out.push('\n');
    emit_qwen4_qsa::emit_qwen4_qsa_kernels(target, &mut out);
    out.push('\n');
    emit_w4a16_decode_moe::emit_w4a16_decode_moe_kernels(target, &mut out);
    out.push('\n');
    emit_decode_sampler::emit_decode_sampler_kernels(target, &mut out);
    out.push('\n');
    emit_grammar_mask::emit_grammar_mask_kernels(target, &mut out);
    out.push('\n');
    emit_flash_mla::emit_flash_mla_kernels(target, &mut out);
    out.push('\n');
    emit_multi_lora::emit_multi_lora_kernels(target, &mut out);
    out.push('\n');
    emit_p2p_allreduce::emit_p2p_allreduce_kernels(target, &mut out);
    out.push('\n');
    emit_dit_kernels::emit_dit_kernels(target, &mut out);
    out.push('\n');
    emit_dflash2::emit_dflash2_kernels(target, &mut out);
    out.push('\n');
    emit_decode_megakernel::emit_decode_megakernel_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit verified persistent NVIDIA PTX 8.0+ megakernel(s) from a `SchedModule`.
pub fn emit_sched_module_ptx(
    sched_mod: &SchedModule,
    target: PtxTarget,
) -> Result<String, PtxError> {
    verify_sched_module(sched_mod, Some(target.max_sram_per_sm_bytes())).map_err(|errs| {
        PtxError::InputIrInvalid(
            errs.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; "),
        )
    })?;

    let mut out = emit_header(target);
    for kernel in &sched_mod.kernels {
        emit_megakernel::emit_persistent_megakernel_entry(kernel, target, &mut out);
        out.push('\n');
    }
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit verified NVIDIA PTX 8.0+ from a `TileModule` (one `.entry` per `TileKernel`).
pub fn emit_tile_module_ptx(tile_mod: &TileModule, target: PtxTarget) -> Result<String, PtxError> {
    verify_tile_module(tile_mod, Some(target.max_sram_per_sm_bytes())).map_err(|errs| {
        PtxError::InputIrInvalid(
            errs.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; "),
        )
    })?;

    let mut out = emit_header(target);
    for kernel in &tile_mod.kernels {
        emit_gemm::emit_tiled_gemm_entry(kernel, target, &mut out);
        out.push('\n');
    }

    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit verified NVIDIA PTX 8.0+ for an entire `TensorIR` module.
///
/// Automatically runs `strata-opt` (bit-unpack sinking, fusion, CSE, DCE), lowers dense/ternary
/// matmul kernels through `TileIR`, emits zero-padding CSR `Jagged` grouped MoE kernels for
/// `GroupedMatMul` functions, and emits warp-shuffle (`shfl.sync.bfly.b32`) kernels for
/// reduction functions. Every emitted PTX module passes `verify_ptx` before returning.
pub fn emit_module_ptx(
    module: &Module,
    target: PtxTarget,
    concrete_dims: &BTreeMap<String, u64>,
) -> Result<String, PtxError> {
    verify_ir(module).map_err(|errs| {
        PtxError::InputIrInvalid(
            errs.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; "),
        )
    })?;

    let (opt_mod, _) = optimize_module(module)
        .map_err(|e| PtxError::EmitError(format!("optimization failed: {e}")))?;

    let mut uses_tmem = false;
    for (_, ty) in opt_mod.types.iter() {
        let is_tmem = match ty {
            ValueType::Tensor(t) => t.tier == MemoryTier::Tmem,
            ValueType::Jagged(j) => j.tier == MemoryTier::Tmem,
            ValueType::Tuple(elems) => elems.iter().any(|t| t.tier == MemoryTier::Tmem),
        };
        if is_tmem {
            uses_tmem = true;
            break;
        }
    }
    if uses_tmem && !target.supports_tcgen05_tmem() {
        return Err(PtxError::EmitError(format!(
            "module uses Blackwell `TMEM` memory tier which requires `--target sm_100a` (cannot target `{}`)",
            target.sm_str()
        )));
    }

    let mut out = emit_header(target);
    let mut emitted_any = false;

    // 0. For Hopper sm_90a and Blackwell sm_100a/sm_120/sm_120a, emit architecture-native kernels.
    match target {
        PtxTarget::Sm90a => {
            emit_sm90::emit_hopper_kernels(&mut out);
            out.push('\n');
            emitted_any = true;
        }
        PtxTarget::Sm100a => {
            emit_sm100::emit_blackwell_kernels(&mut out);
            out.push('\n');
            emitted_any = true;
        }
        PtxTarget::Sm120 => {
            emit_sm120::emit_sm120_general_kernels(target, &mut out);
            out.push('\n');
            emitted_any = true;
        }
        PtxTarget::Sm120a => {
            emit_sm120::emit_sm120_general_kernels(target, &mut out);
            out.push('\n');
            emit_sm120::emit_sm120_fp4_tc_kernels(&mut out);
            out.push('\n');
            emitted_any = true;
        }
        PtxTarget::Sm75 | PtxTarget::Sm80 | PtxTarget::Sm89 | PtxTarget::Sm90 => {}
    }

    // 1. Lower all dense / packed-t1.58 matmul + fused epilogue kernels through TileIR.
    if let Ok(tile_mod) = lower_to_tile_ir(&opt_mod, target.roofline_target(), concrete_dims) {
        for kernel in &tile_mod.kernels {
            emit_gemm::emit_tiled_gemm_entry(kernel, target, &mut out);
            out.push('\n');
            emitted_any = true;
        }
    }

    // 1b. Lower any `@step` / `@megakernel` functions through SchedIR into a persistent megakernel.
    if let Ok(sched_mod) = lower_to_sched_ir(&opt_mod, target.roofline_target(), concrete_dims) {
        for sk in &sched_mod.kernels {
            emit_megakernel::emit_persistent_megakernel_entry(sk, target, &mut out);
            out.push('\n');
            emitted_any = true;
        }
    }

    // 2. Emit specialized PTX kernels for Jagged grouped MoE and warp-shuffle reductions.
    for (_, func) in opt_mod.functions.iter() {
        let Some(entry) = func.blocks.get(BlockId(0)) else {
            continue;
        };
        let mut has_grouped_mm = false;
        let mut moe_activation: Option<UnaryOp> = None;
        let mut reduce_kind: Option<ReduceKind> = None;

        for &iid in &entry.insts {
            let Some(inst) = func.insts.get(iid) else {
                continue;
            };
            match &inst.op {
                Op::GroupedMatMul { .. } => has_grouped_mm = true,
                Op::Unary { kind, .. } if has_grouped_mm && moe_activation.is_none() => {
                    moe_activation = Some(*kind);
                }
                Op::Reduce { kind, .. } if reduce_kind.is_none() => {
                    reduce_kind = Some(*kind);
                }
                _ => {}
            }
        }

        if has_grouped_mm {
            emit_special::emit_jagged_moe_entry(
                &format!("{}_jagged_moe", func.name),
                moe_activation,
                target,
                &mut out,
            );
            out.push('\n');
            emit_jagged_t158_mma::emit_jagged_t158_mma_entry(
                &format!("{}_jagged_t158_tc", func.name),
                moe_activation,
                target,
                &mut out,
            );
            out.push('\n');
            emitted_any = true;
        } else if let Some(rk) = reduce_kind {
            emit_special::emit_warp_reduce_entry(
                &format!("{}_warp_{}", func.name, rk.mnemonic()),
                rk,
                target,
                &mut out,
            );
            out.push('\n');
            emitted_any = true;
        }
    }

    if !emitted_any {
        return Err(PtxError::EmitError(
            "no GPU-lowerable matmul, Jagged MoE, or reduction kernel found in module".to_owned(),
        ));
    }

    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

fn emit_header(target: PtxTarget) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "// Generated by Strata pure-Rust PTX backend (no LLVM/C++ FFI)"
    );
    let _ = writeln!(out, ".version {}", target.ptx_version());
    let _ = writeln!(out, ".target {}", target.sm_str());
    let _ = writeln!(out, ".address_size 64\n");
    out
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use strata_ir::lower_program;
    use strata_syntax::parse;
    use strata_types::check_program;

    use crate::{PtxTarget, emit_module_ptx, verify_ptx};

    fn compile(src: &str) -> strata_ir::Module {
        let ast = parse(src).expect("parse");
        let typed = check_program(&ast).expect("typecheck");
        lower_program(&typed).expect("lower")
    }

    #[test]
    fn emits_and_verifies_sm80_and_sm90_gemm_epilogue_and_t158_unpack() {
        let src = r#"
            fn gemm_silu<M, K, N>(
                a: Tensor<f32, [M, K], HBM>,
                b: Tensor<f32, [K, N], HBM>,
            ) -> Tensor<f32, [M, N], HBM> {
                let ar = load_reg(load_sram(a));
                let br = load_reg(load_sram(b));
                let c = silu(matmul(ar, br));
                return store_hbm(store_sram(c));
            }

            fn ternary_gemm<M, K, N>(
                x: Tensor<f32, [M, K], HBM>,
                w: Tensor<t1.58, [K, N], HBM>,
            ) -> Tensor<f32, [M, N], HBM> {
                let xr = load_reg(load_sram(x));
                let wr = unpack<f32>(load_reg(load_sram(w)));
                let y = relu(matmul(xr, wr));
                return store_hbm(store_sram(y));
            }
        "#;
        let module = compile(src);
        let dims = BTreeMap::from([
            ("M".to_owned(), 1024),
            ("K".to_owned(), 1024),
            ("N".to_owned(), 1024),
        ]);

        for target in [PtxTarget::Sm80, PtxTarget::Sm90] {
            let ptx = emit_module_ptx(&module, target, &dims).expect("emit PTX");
            assert!(verify_ptx(&ptx, target).is_ok());
            assert!(ptx.contains(&format!(".target {}", target.sm_str())));
            assert!(ptx.contains("cp.async.ca.shared.global"));
            assert!(ptx.contains("cp.async.commit_group;"));
            assert!(ptx.contains("cp.async.wait_group 0;"));
            assert!(ptx.contains("bar.sync 0;"));
            assert!(ptx.contains("ld.shared.u8"));
            assert!(ptx.contains("cvt.rn.f32.s32"));
            assert!(ptx.contains("ex2.approx.f32"));
        }
    }

    #[test]
    fn emits_and_verifies_jagged_moe_and_warp_shuffle_reduction_ptx() {
        let src = r#"
            fn moe_fwd(
                x_hbm: Tensor<f32, [8, 16], HBM>,
                logits_hbm: Tensor<f32, [8, 4], HBM>,
                w_hbm: Tensor<f32, [4, 16, 16], HBM>,
            ) -> Tensor<f32, [8, 16], HBM> {
                let x = load_reg(load_sram(x_hbm));
                let logits = load_reg(load_sram(logits_hbm));
                let w = load_reg(load_sram(w_hbm));
                let route = route_topk(logits, 2);
                let routed = jagged_gather(x, route);
                let out = silu(grouped_matmul(routed, w));
                return store_hbm(store_sram(jagged_scatter_add(out, route)));
            }

            fn row_sum(x_hbm: Tensor<f32, [8, 32], HBM>) -> Tensor<f32, [8, 1], HBM> {
                let x = load_reg(load_sram(x_hbm));
                return store_hbm(store_sram(reduce_sum(x, 1)));
            }
        "#;
        let module = compile(src);
        for target in [PtxTarget::Sm80, PtxTarget::Sm90] {
            let ptx = emit_module_ptx(&module, target, &BTreeMap::new()).expect("emit PTX");
            assert!(verify_ptx(&ptx, target).is_ok());
            assert!(ptx.contains(".visible .entry moe_fwd_jagged_moe"));
            assert!(ptx.contains(".visible .entry moe_fwd_jagged_t158_tc"));
            assert!(ptx.contains("param_offsets"));
            assert!(ptx.contains("param_w_twobit"));
            assert!(ptx.contains("lop3.b32"));
            assert!(ptx.contains(".visible .entry row_sum_warp_reduce_sum"));
            assert!(ptx.contains("shfl.sync.bfly.b32"));
        }
    }

    #[test]
    fn verifier_rejects_predicated_barrier_and_undeclared_register() {
        let bad_ptx = r#"
.version 8.0
.target sm_80
.address_size 64
.visible .entry bad_kernel() {
    .reg .pred %p<2>;
    .reg .u32 %r<2>;
    setp.eq.u32 %p0, %r0, 1;
    @%p0 bar.sync 0;
    ret;
}
"#;
        let errs = verify_ptx(bad_ptx, PtxTarget::Sm80).expect_err("must fail verification");
        let combined = errs
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(combined.contains("undefined virtual register `%r0`"));
        assert!(combined.contains("predicated `bar.sync`"));
    }

    #[test]
    fn verifier_validates_mma_sync_shapes_register_types_and_target_legality() {
        // 1. Missing `.aligned` + wrong register type (.u32 for D) + m16n8k16 illegal on sm_75.
        let bad_mma = r#"
.version 8.0
.target sm_75
.address_size 64
.visible .entry bad_mma() {
    .reg .u32 %r<8>;
    .reg .f32 %f<4>;
    mov.u32 %r0, 0;
    mov.u32 %r1, 0;
    mov.u32 %r2, 0;
    mov.u32 %r3, 0;
    mov.u32 %r4, 0;
    mov.u32 %r5, 0;
    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mma.sync.m16n8k8.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%r0, %r1}, {%r2}, {%f0, %f1, %f2, %f3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%r0, %r1, %r2, %r3}, {%r0, %r1, %r2, %r3}, {%r4, %r5}, {%f0, %f1, %f2, %f3};
    ret;
}
"#;
        let errs = verify_ptx(bad_mma, PtxTarget::Sm75).expect_err("invalid mma.sync must fail");
        let combined = errs
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(combined.contains(".aligned"), "got: {combined}");
        assert!(combined.contains("requires sm_80+"), "got: {combined}");
        assert!(combined.contains("incompatible type"), "got: {combined}");
    }

    #[test]
    fn t158_kernels_contain_zero_div_and_zero_rem_instructions() {
        let src = r#"
            fn t158_f32<M, K, N>(
                x: Tensor<f32, [M, K], HBM>,
                w: Tensor<t1.58, [K, N], HBM>,
            ) -> Tensor<f32, [M, N], HBM> {
                let xr = load_reg(load_sram(x));
                let wr = unpack<f32>(load_reg(load_sram(w)));
                return store_hbm(store_sram(relu(matmul(xr, wr))));
            }

            fn t158_bf16<M, K, N>(
                x: Tensor<bf16, [M, K], HBM>,
                w: Tensor<t1.58, [K, N], HBM>,
            ) -> Tensor<bf16, [M, N], HBM> {
                let xr = load_reg(load_sram(x));
                let wr = unpack<bf16>(load_reg(load_sram(w)));
                return store_hbm(store_sram(silu(matmul(xr, wr))));
            }
        "#;
        let module = compile(src);
        let dims = BTreeMap::from([
            ("M".to_owned(), 512),
            ("K".to_owned(), 2048),
            ("N".to_owned(), 2048),
        ]);
        for target in [PtxTarget::Sm75, PtxTarget::Sm80, PtxTarget::Sm90] {
            let ptx = emit_module_ptx(&module, target, &dims).expect("emit t1.58 PTX");
            assert!(verify_ptx(&ptx, target).is_ok());
            assert!(ptx.contains(".visible .entry t158_f32("));
            assert!(ptx.contains(".visible .entry t158_f32_twobit("));
            assert!(ptx.contains(".visible .entry t158_f32_bitcos("));
            assert!(ptx.contains(".visible .entry t158_bf16("));
            assert!(ptx.contains(".visible .entry t158_bf16_twobit("));
            assert!(ptx.contains(".visible .entry t158_bf16_bitcos("));
            assert!(ptx.contains("lop3.b32"));
            assert!(ptx.contains("popc.b32"));
            for (idx, line) in ptx.lines().enumerate() {
                let code = line.split("//").next().unwrap_or("").trim();
                assert!(
                    !code.starts_with("div.") && !code.starts_with("rem."),
                    "M9 invariant violated on {} line {}: found slow integer `{code}` in t1.58 PTX",
                    target.sm_str(),
                    idx + 1
                );
            }
        }
    }

    #[test]
    fn runtime_ops_ptx_emits_and_verifies_across_all_targets() {
        for target in [PtxTarget::Sm75, PtxTarget::Sm80, PtxTarget::Sm90] {
            let ptx = crate::emit_runtime_ops_ptx(target).expect("emit verified runtime ops PTX");
            assert!(verify_ptx(&ptx, target).is_ok());
            for sym in [
                "strata_rt_gemm(",
                "strata_rt_gemm_tc(",
                "strata_rt_gemm_tc_splitk(",
                "strata_rt_splitk_reduce_epilogue(",
                "strata_rt_fused_swiglu_tc(",
                "strata_rt_gemm_tc_128x128(",
                "strata_rt_t158(",
                "strata_rt_t158_twobit(",
                "strata_rt_jagged_t158_tc(",
                "strata_rt_jagged_bitcos_tc(",
                "strata_rt_jagged_bitcos_bwd_dx(",
                "strata_rt_gated_recurrence_tc_fwd(",
                "strata_rt_gated_recurrence_f32_fwd(",
                "strata_rt_gated_recurrence_f32_bwd(",
                "strata_rt_flash_attn_fwd(",
                "strata_rt_flash_attn_bwd(",
                "strata_rt_flash_attn_tc_fwd_d64(",
                "strata_rt_flash_attn_tc_fwd_d128(",
                "strata_rt_flash_attn_tc_bwd_prep(",
                "strata_rt_flash_attn_tc_bwd_d64(",
                "strata_rt_flash_attn_tc_bwd_d128(",
                "strata_rt_kv_attn_decode(",
                "strata_rt_batched_gemm_f32(",
                "strata_rt_reduce_nd(",
                "strata_rt_transpose_nd(",
                "strata_rt_broadcast_nd(",
                "strata_rt_slice_nd(",
                "strata_rt_concat_nd(",
                "strata_rt_gather_nd(",
                "strata_rt_scatter_add_nd(",
                "strata_rt_quantize_subbyte_f32(",
                "strata_rt_quantize_mxfp4_f32(",
                "strata_rt_jagged_moe_f32(",
                "strata_rt_route_topk_select(",
                "strata_rt_route_csr_pack(",
                "strata_rt_jagged_gather_gen(",
                "strata_rt_jagged_scatter_add_gen(",
                "strata_rt_grouped_mm_grad_w(",
                "strata_rt_route_grad_dot(",
                "strata_rt_route_grad_finish(",
                "strata_rt_transpose_f32(",
                "strata_rt_f32_to_half(",
                "strata_rt_quantize_t158_twobit(",
                "strata_rt_elem_binary(",
                "strata_rt_elem_unary(",
                "strata_rt_adamw_step(",
                "strata_rt_rmsnorm_fwd(",
                "strata_rt_rmsnorm_bwd(",
                "strata_rt_causal_attn_fwd(",
                "strata_rt_causal_attn_bwd(",
                "strata_rt_swiglu_fwd(",
                "strata_rt_swiglu_bwd(",
                "strata_rt_cross_entropy_fwd_bwd(",
                "strata_rt_moe_route_top2(",
                "strata_rt_moe_route_bwd(",
                "strata_rt_reduce_row(",
            ] {
                assert!(
                    ptx.contains(sym),
                    "missing runtime kernel `{sym}` on {}",
                    target.sm_str()
                );
            }
        }
    }
}
