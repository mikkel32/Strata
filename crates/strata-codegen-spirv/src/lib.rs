//! Milestone 62 — `strata-codegen-spirv`: Binary Vulkan SPIR-V 1.6 Backend & Pure-Rust Spec
//! Validator (`#![forbid(unsafe_code)]`).
//!
//! Emits genuine Khronos binary SPIR-V 1.6 `.spv` compute shaders (`0x07230203`, `Shader` +
//! `Float16` + `Int8` + `StorageBuffer16BitAccess` + `GroupNonUniformArithmetic` + optional
//! `CooperativeMatrixKHR`) directly from verified Strata `TensorIR` modules, targeting AMD RDNA,
//! Intel Arc, Qualcomm Adreno, and NVIDIA Vulkan compute with zero external dependencies.

pub mod emit_spirv;
pub mod spirv_spec;
pub mod verify_spirv;

pub use emit_spirv::{SpirvKernelKind, emit_module_spirv, emit_runtime_kernel_spirv};
pub use spirv_spec::{
    SPIRV_MAGIC, SPIRV_VERSION_1_6, SpirvBuilder, SpirvError, SpirvTarget, SpirvVerifyError,
    spirv_words_to_bytes,
};
pub use verify_spirv::{verify_spirv_bytes, verify_spirv_words};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_spirv_suite_emits_verified_binary_spv_for_all_kernels_and_targets() {
        for target in [SpirvTarget::Vulkan13, SpirvTarget::Vulkan13CoopMat] {
            for kind in [
                SpirvKernelKind::GemmTiledF32,
                SpirvKernelKind::W4A16LinearF32,
                SpirvKernelKind::RmsNormSubgroupF32,
                SpirvKernelKind::SwiGluF32,
                SpirvKernelKind::FlashAttnTiledF32,
                SpirvKernelKind::LutVqMatmulF32,
                SpirvKernelKind::ProceduralGemmF32,
                SpirvKernelKind::TttLivingStepF32,
                SpirvKernelKind::InventedOptStepF32,
            ] {
                let words = emit_runtime_kernel_spirv(kind, target)
                    .expect("SPIR-V 1.6 runtime kernel must verify");
                assert_eq!(words[0], SPIRV_MAGIC);
                assert_eq!(words[1], SPIRV_VERSION_1_6);
                let bytes = spirv_words_to_bytes(&words);
                assert_eq!(&bytes[..4], &[0x03, 0x02, 0x23, 0x07]);
                verify_spirv_bytes(&bytes).expect("binary .spv bytes must verify");
            }
        }
    }
}
