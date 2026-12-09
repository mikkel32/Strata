//! Milestone 61 — `strata-codegen-metal`: Apple Silicon Metal 4 / MSL 4.0 Compiler Backend
//! (`#![forbid(unsafe_code)]`).
//!
//! Lowers verified Strata `TensorIR` modules and Strata's flagship inference/training kernels
//! directly into idiomatic, statically verified Apple Silicon Metal 4 / MSL 4.0 shaders
//! (`metal::tensor` + `mpp::tensor_ops::matmul2d` / `simdgroup_half8x8`, `<= 32 KiB` threadgroup
//! SRAM, 32-lane SIMD reductions, and single-command-buffer `MTL4CommandBuffer` DFlash 2 plans).

pub mod emit_runtime_msl;
pub mod lower_ir;
pub mod target;
pub mod verify_msl;

pub use emit_runtime_msl::{emit_metal4_runtime_msl, emit_mtl4_dflash2_command_plan};
pub use lower_ir::emit_module_msl;
pub use target::{MetalError, MetalTarget, MetalVerifyError};
pub use verify_msl::verify_msl;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal4_runtime_msl_verifies_across_all_apple_silicon_targets() {
        for tgt in [
            MetalTarget::AppleM4,
            MetalTarget::AppleM5,
            MetalTarget::AppleM6Metal4,
        ] {
            let msl = emit_metal4_runtime_msl(tgt).expect("Metal 4 runtime MSL must verify");
            assert!(msl.contains("strata_metal_gemm_mpp_f16"));
            assert!(msl.contains("strata_metal_w4a16_linear_f16"));
            assert!(msl.contains("strata_metal_w5a16_linear_f16"));
            assert!(msl.contains("strata_metal_t158_twobit_linear_f16"));
            assert!(msl.contains("strata_metal_bitcos_sparse_f16"));
            assert!(msl.contains("strata_metal_fwht_b128_f32"));
            assert!(msl.contains("strata_metal_strata_zip_rans_decode_u8"));
            assert!(msl.contains("strata_metal_flash_attn4_f16"));
            assert!(msl.contains("strata_metal_deltanet_step_f32"));
            assert!(msl.contains("strata_metal_deltanet_rollback_slot"));
            assert!(msl.contains("strata_metal_decode_moe_256e_top8_f16"));
            assert!(msl.contains("strata_metal_rmsnorm_swiglu_f16"));
            assert!(msl.contains("strata_metal_dit_adaln_zero_f16"));
            assert!(msl.contains("strata_metal_lut_vq_linear_f16"));
            assert!(msl.contains("strata_metal_procedural_gemm_f16"));
            assert!(msl.contains("strata_metal_ttt_living_step_f32"));
            assert!(msl.contains("strata_metal_invented_opt_step_f32"));
        }
        let plan = emit_mtl4_dflash2_command_plan(MetalTarget::AppleM6Metal4, 8, 40);
        assert!(plan.contains("\"api\": \"MTL4CommandBuffer\""));
        assert!(plan.contains("\"cpu_gpu_syncs_per_step\": 0"));
    }
}
