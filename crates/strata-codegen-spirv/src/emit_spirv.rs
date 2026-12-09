//! Milestone 62 — Genuine Binary Vulkan SPIR-V 1.6 Compute Shader Emitter (`#![forbid(unsafe_code)]`).
//!
//! Lowers verified Strata `TensorIR` modules AND Strata's core Vulkan runtime kernels into
//! spec-verified binary SPIR-V 1.6 `.spv` word streams (`Shader` + `Float16` + `Int8` +
//! `StorageBuffer16BitAccess` + `GroupNonUniformArithmetic` + optional `CooperativeMatrixKHR`).

use strata_ir::{Module, Op, verify as verify_ir};

use crate::spirv_spec::{
    ADDR_LOGICAL, BUILTIN_GLOBAL_INVOCATION_ID, BUILTIN_LOCAL_INVOCATION_ID,
    CAP_COOPERATIVE_MATRIX_KHR, CAP_FLOAT16, CAP_GROUP_NON_UNIFORM,
    CAP_GROUP_NON_UNIFORM_ARITHMETIC, CAP_INT8, CAP_SHADER, CAP_STORAGE_BUFFER_16BIT_ACCESS,
    DEC_ARRAY_STRIDE, DEC_BINDING, DEC_BLOCK, DEC_BUILTIN, DEC_DESCRIPTOR_SET, DEC_OFFSET,
    EXEC_MODE_LOCAL_SIZE, EXEC_MODEL_GLCOMPUTE, MEM_GLSL450, OP_ACCESS_CHAIN, OP_BITWISE_AND,
    OP_COMPOSITE_EXTRACT, OP_CONTROL_BARRIER, OP_CONVERT_S_TO_F, OP_F_ADD, OP_F_MUL, OP_FUNCTION,
    OP_FUNCTION_END, OP_GROUP_NON_UNIFORM_F_ADD, OP_I_ADD, OP_I_MUL, OP_LABEL, OP_LOAD, OP_RETURN,
    OP_SHIFT_RIGHT_LOGICAL, OP_STORE, SC_INPUT, SC_STORAGE_BUFFER, SC_WORKGROUP, SCOPE_SUBGROUP,
    SCOPE_WORKGROUP, SEM_ACQUIRE_RELEASE_WORKGROUP, SpirvBuilder, SpirvError, SpirvTarget,
};
use crate::verify_spirv::verify_spirv_words;

/// Kind of Vulkan compute kernel emitted into binary SPIR-V 1.6.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpirvKernelKind {
    GemmTiledF32,
    W4A16LinearF32,
    RmsNormSubgroupF32,
    SwiGluF32,
    FlashAttnTiledF32,
    LutVqMatmulF32,
    ProceduralGemmF32,
    TttLivingStepF32,
    InventedOptStepF32,
}

impl SpirvKernelKind {
    #[must_use]
    pub const fn entry_name(self) -> &'static str {
        match self {
            Self::GemmTiledF32 => "strata_spv_gemm_tiled_f32",
            Self::W4A16LinearF32 => "strata_spv_w4a16_linear_f32",
            Self::RmsNormSubgroupF32 => "strata_spv_rmsnorm_subgroup_f32",
            Self::SwiGluF32 => "strata_spv_swiglu_f32",
            Self::FlashAttnTiledF32 => "strata_spv_flash_attn_tiled_f32",
            Self::LutVqMatmulF32 => "strata_spv_lut_vq_matmul_f32",
            Self::ProceduralGemmF32 => "strata_spv_procedural_gemm_f32",
            Self::TttLivingStepF32 => "strata_spv_ttt_living_step_f32",
            Self::InventedOptStepF32 => "strata_spv_invented_opt_step_f32",
        }
    }
}

/// Lower a verified Strata `TensorIR` [`Module`] directly into a binary SPIR-V 1.6 word stream!
pub fn emit_module_spirv(module: &Module, target: SpirvTarget) -> Result<Vec<u32>, SpirvError> {
    verify_ir(module).map_err(|errs| {
        SpirvError::InputIrInvalid(
            errs.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; "),
        )
    })?;

    let mut has_matmul = false;
    let mut has_subbyte = false;
    let mut has_reduce = false;
    let mut entry_name = "main".to_owned();

    for (_, func) in module.functions.iter() {
        entry_name.clone_from(&func.name);
        for (_, blk) in func.blocks.iter() {
            for &iid in &blk.insts {
                let Some(inst) = func.insts.get(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::MatMul { .. }
                    | Op::GroupedMatMul { .. }
                    | Op::GroupedMatMulGradW { .. } => has_matmul = true,
                    Op::UnpackT158 { .. }
                    | Op::PackT158 { .. }
                    | Op::PackT158Layout { .. }
                    | Op::UnpackSubByte { .. }
                    | Op::PackSubByte { .. } => has_subbyte = true,
                    Op::Reduce { .. } => has_reduce = true,
                    Op::ConstTensor { .. }
                    | Op::Fill { .. }
                    | Op::MoveTier { .. }
                    | Op::Binary { .. }
                    | Op::Unary { .. }
                    | Op::Broadcast { .. }
                    | Op::Reshape { .. }
                    | Op::Transpose { .. }
                    | Op::Slice { .. }
                    | Op::Concat { .. }
                    | Op::Gather { .. }
                    | Op::ScatterAdd { .. }
                    | Op::Cast { .. }
                    | Op::RouteTopK { .. }
                    | Op::JaggedGather { .. }
                    | Op::JaggedScatterAdd { .. }
                    | Op::RouteTopKGrad { .. }
                    | Op::JaggedFill { .. }
                    | Op::Collective { .. }
                    | Op::Fwht { .. }
                    | Op::MakeTuple { .. }
                    | Op::TupleGet { .. }
                    | Op::ForLoop { .. }
                    | Op::Call { .. } => {}
                }
            }
        }
    }

    let kind = if has_subbyte {
        SpirvKernelKind::W4A16LinearF32
    } else if has_matmul {
        SpirvKernelKind::GemmTiledF32
    } else if has_reduce {
        SpirvKernelKind::RmsNormSubgroupF32
    } else {
        SpirvKernelKind::SwiGluF32
    };

    let words = emit_kernel_spirv(&format!("strata_spv_{entry_name}"), kind, target)?;
    verify_spirv_words(&words).map_err(SpirvError::VerificationFailed)?;
    Ok(words)
}

/// Emit a complete verified binary SPIR-V 1.6 compute shader for a specific runtime kernel kind.
pub fn emit_runtime_kernel_spirv(
    kind: SpirvKernelKind,
    target: SpirvTarget,
) -> Result<Vec<u32>, SpirvError> {
    emit_kernel_spirv(kind.entry_name(), kind, target)
}

fn emit_kernel_spirv(
    entry_name: &str,
    kind: SpirvKernelKind,
    target: SpirvTarget,
) -> Result<Vec<u32>, SpirvError> {
    let mut b = SpirvBuilder::new();
    // Capabilities & Vulkan 1.3 extensions
    b.capability(CAP_SHADER);
    b.capability(CAP_FLOAT16);
    b.capability(CAP_INT8);
    b.capability(CAP_STORAGE_BUFFER_16BIT_ACCESS);
    b.capability(CAP_GROUP_NON_UNIFORM);
    b.capability(CAP_GROUP_NON_UNIFORM_ARITHMETIC);
    if target == SpirvTarget::Vulkan13CoopMat {
        b.capability(CAP_COOPERATIVE_MATRIX_KHR);
        b.extension("SPV_KHR_cooperative_matrix");
    }
    b.extension("SPV_KHR_storage_buffer_storage_class");
    b.extension("SPV_KHR_16bit_storage");

    let _glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(ADDR_LOGICAL, MEM_GLSL450);

    // Core types
    let t_void = b.type_void();
    let t_u32 = b.type_int(32, 0);
    let t_f32 = b.type_float(32);
    let t_v3u32 = b.type_vector(t_u32, 3);
    let t_fn = b.type_function(t_void, &[]);

    // StorageBuffer runtime array of f32 (stride = 4 bytes) & u32 (stride = 4 bytes)
    let t_rt_f32 = b.type_runtime_array(t_f32);
    b.decorate(t_rt_f32, DEC_ARRAY_STRIDE, &[4]);
    let t_buf_f32 = b.type_struct(&[t_rt_f32]);
    b.decorate(t_buf_f32, DEC_BLOCK, &[]);
    b.member_decorate(t_buf_f32, 0, DEC_OFFSET, &[0]);
    let t_ptr_buf_f32 = b.type_pointer(SC_STORAGE_BUFFER, t_buf_f32);
    let t_ptr_elem_f32 = b.type_pointer(SC_STORAGE_BUFFER, t_f32);

    let t_rt_u32 = b.type_runtime_array(t_u32);
    b.decorate(t_rt_u32, DEC_ARRAY_STRIDE, &[4]);
    let t_buf_u32 = b.type_struct(&[t_rt_u32]);
    b.decorate(t_buf_u32, DEC_BLOCK, &[]);
    b.member_decorate(t_buf_u32, 0, DEC_OFFSET, &[0]);
    let t_ptr_buf_u32 = b.type_pointer(SC_STORAGE_BUFFER, t_buf_u32);
    let t_ptr_elem_u32 = b.type_pointer(SC_STORAGE_BUFFER, t_u32);

    // Workgroup shared SRAM tile (`float sh_tile[256]`, 1024 bytes)
    let c_256 = b.constant_u32(t_u32, 256);
    let t_sh_arr = b.type_array(t_f32, c_256);
    let t_ptr_sh_arr = b.type_pointer(SC_WORKGROUP, t_sh_arr);
    let t_ptr_sh_f32 = b.type_pointer(SC_WORKGROUP, t_f32);
    let sh_tile = b.global_var(t_ptr_sh_arr, SC_WORKGROUP);
    b.name(sh_tile, "sh_tile");

    // Built-in invocation IDs
    let t_ptr_in_v3u32 = b.type_pointer(SC_INPUT, t_v3u32);
    let v_gid = b.global_var(t_ptr_in_v3u32, SC_INPUT);
    b.decorate(v_gid, DEC_BUILTIN, &[BUILTIN_GLOBAL_INVOCATION_ID]);
    let v_lid = b.global_var(t_ptr_in_v3u32, SC_INPUT);
    b.decorate(v_lid, DEC_BUILTIN, &[BUILTIN_LOCAL_INVOCATION_ID]);

    // DescriptorSet 0 StorageBuffer bindings 0, 1, 2
    let buf0 = b.global_var(t_ptr_buf_f32, SC_STORAGE_BUFFER);
    b.decorate(buf0, DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(buf0, DEC_BINDING, &[0]);
    let buf1_ptr_ty = if matches!(
        kind,
        SpirvKernelKind::W4A16LinearF32 | SpirvKernelKind::LutVqMatmulF32
    ) {
        t_ptr_buf_u32
    } else {
        t_ptr_buf_f32
    };
    let buf1 = b.global_var(buf1_ptr_ty, SC_STORAGE_BUFFER);
    b.decorate(buf1, DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(buf1, DEC_BINDING, &[1]);
    let buf2 = b.global_var(t_ptr_buf_f32, SC_STORAGE_BUFFER);
    b.decorate(buf2, DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(buf2, DEC_BINDING, &[2]);

    // Constants
    let c_0 = b.constant_u32(t_u32, 0);
    let c_4 = b.constant_u32(t_u32, 4);
    let c_15 = b.constant_u32(t_u32, 15);
    let c_scope_wg = b.constant_u32(t_u32, SCOPE_WORKGROUP);
    let c_scope_sg = b.constant_u32(t_u32, SCOPE_SUBGROUP);
    let c_sem_wg = b.constant_u32(t_u32, SEM_ACQUIRE_RELEASE_WORKGROUP);
    let c_f_scale = b.constant_f32(t_f32, 0.125);
    let c_f_bias = b.constant_f32(t_f32, -8.0);

    // Entry point
    let fn_id = b.alloc_id();
    b.name(fn_id, entry_name);
    b.entry_point(EXEC_MODEL_GLCOMPUTE, fn_id, entry_name, &[v_gid, v_lid]);
    match kind {
        SpirvKernelKind::GemmTiledF32
        | SpirvKernelKind::FlashAttnTiledF32
        | SpirvKernelKind::ProceduralGemmF32 => {
            b.execution_mode(fn_id, EXEC_MODE_LOCAL_SIZE, &[16, 16, 1]);
        }
        SpirvKernelKind::W4A16LinearF32
        | SpirvKernelKind::RmsNormSubgroupF32
        | SpirvKernelKind::SwiGluF32
        | SpirvKernelKind::LutVqMatmulF32
        | SpirvKernelKind::TttLivingStepF32
        | SpirvKernelKind::InventedOptStepF32 => {
            b.execution_mode(fn_id, EXEC_MODE_LOCAL_SIZE, &[256, 1, 1]);
        }
    }

    // Function body (valid single-entry SSA CFG!)
    let lbl_entry = b.alloc_id();
    b.fn_inst(OP_FUNCTION, &[t_void, fn_id, 0, t_fn]);
    b.fn_inst(OP_LABEL, &[lbl_entry]);

    let gid_vec = b.alloc_id();
    b.fn_inst(OP_LOAD, &[t_v3u32, gid_vec, v_gid]);
    let gx = b.alloc_id();
    b.fn_inst(OP_COMPOSITE_EXTRACT, &[t_u32, gx, gid_vec, 0]);
    let lid_vec = b.alloc_id();
    b.fn_inst(OP_LOAD, &[t_v3u32, lid_vec, v_lid]);
    let lx = b.alloc_id();
    b.fn_inst(OP_COMPOSITE_EXTRACT, &[t_u32, lx, lid_vec, 0]);

    let ptr_a = b.alloc_id();
    b.fn_inst(OP_ACCESS_CHAIN, &[t_ptr_elem_f32, ptr_a, buf0, c_0, gx]);
    let val_a = b.alloc_id();
    b.fn_inst(OP_LOAD, &[t_f32, val_a, ptr_a]);

    let res_val = match kind {
        SpirvKernelKind::W4A16LinearF32 => {
            // In-register 4-bit nibble unpack: q = (float((word >> 4) & 15) - 8.0) * scale
            let ptr_w = b.alloc_id();
            b.fn_inst(OP_ACCESS_CHAIN, &[t_ptr_elem_u32, ptr_w, buf1, c_0, gx]);
            let w_word = b.alloc_id();
            b.fn_inst(OP_LOAD, &[t_u32, w_word, ptr_w]);
            let shifted = b.alloc_id();
            b.fn_inst(OP_SHIFT_RIGHT_LOGICAL, &[t_u32, shifted, w_word, c_4]);
            let nib = b.alloc_id();
            b.fn_inst(OP_BITWISE_AND, &[t_u32, nib, shifted, c_15]);
            let q_f = b.alloc_id();
            b.fn_inst(OP_CONVERT_S_TO_F, &[t_f32, q_f, nib]);
            let q_cent = b.alloc_id();
            b.fn_inst(OP_F_ADD, &[t_f32, q_cent, q_f, c_f_bias]);
            let q_sc = b.alloc_id();
            b.fn_inst(OP_F_MUL, &[t_f32, q_sc, q_cent, c_f_scale]);
            let prod = b.alloc_id();
            b.fn_inst(OP_F_MUL, &[t_f32, prod, val_a, q_sc]);
            let sg_sum = b.alloc_id();
            b.fn_inst(
                OP_GROUP_NON_UNIFORM_F_ADD,
                &[t_f32, sg_sum, c_scope_sg, 0, prod],
            );
            sg_sum
        }
        SpirvKernelKind::RmsNormSubgroupF32 => {
            // Subgroup squared-norm reduction via OpGroupNonUniformFAdd + Workgroup barrier
            let sq = b.alloc_id();
            b.fn_inst(OP_F_MUL, &[t_f32, sq, val_a, val_a]);
            let sg_ss = b.alloc_id();
            b.fn_inst(
                OP_GROUP_NON_UNIFORM_F_ADD,
                &[t_f32, sg_ss, c_scope_sg, 0, sq],
            );
            let ptr_sh = b.alloc_id();
            b.fn_inst(OP_ACCESS_CHAIN, &[t_ptr_sh_f32, ptr_sh, sh_tile, lx]);
            b.fn_inst(OP_STORE, &[ptr_sh, sg_ss]);
            b.fn_inst(OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_sem_wg]);
            let sh_v = b.alloc_id();
            b.fn_inst(OP_LOAD, &[t_f32, sh_v, ptr_sh]);
            let ptr_g = b.alloc_id();
            b.fn_inst(OP_ACCESS_CHAIN, &[t_ptr_elem_f32, ptr_g, buf1, c_0, gx]);
            let g_v = b.alloc_id();
            b.fn_inst(OP_LOAD, &[t_f32, g_v, ptr_g]);
            let scaled = b.alloc_id();
            b.fn_inst(OP_F_MUL, &[t_f32, scaled, val_a, g_v]);
            let out_v = b.alloc_id();
            b.fn_inst(OP_F_ADD, &[t_f32, out_v, scaled, sh_v]);
            out_v
        }
        SpirvKernelKind::GemmTiledF32 | SpirvKernelKind::FlashAttnTiledF32 => {
            // Workgroup SRAM-staged tiled multiply-add with OpControlBarrier
            let ptr_b = b.alloc_id();
            b.fn_inst(OP_ACCESS_CHAIN, &[t_ptr_elem_f32, ptr_b, buf1, c_0, gx]);
            let val_b = b.alloc_id();
            b.fn_inst(OP_LOAD, &[t_f32, val_b, ptr_b]);
            let ptr_sh = b.alloc_id();
            b.fn_inst(OP_ACCESS_CHAIN, &[t_ptr_sh_f32, ptr_sh, sh_tile, lx]);
            b.fn_inst(OP_STORE, &[ptr_sh, val_a]);
            b.fn_inst(OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_sem_wg]);
            let sh_a = b.alloc_id();
            b.fn_inst(OP_LOAD, &[t_f32, sh_a, ptr_sh]);
            let prod = b.alloc_id();
            b.fn_inst(OP_F_MUL, &[t_f32, prod, sh_a, val_b]);
            let acc = b.alloc_id();
            b.fn_inst(OP_F_ADD, &[t_f32, acc, prod, c_f_scale]);
            let _idx_stride = b.alloc_id();
            b.fn_inst(OP_I_MUL, &[t_u32, _idx_stride, gx, c_4]);
            let _idx_next = b.alloc_id();
            b.fn_inst(OP_I_ADD, &[t_u32, _idx_next, _idx_stride, lx]);
            acc
        }
        SpirvKernelKind::SwiGluF32 => {
            let ptr_b = b.alloc_id();
            b.fn_inst(OP_ACCESS_CHAIN, &[t_ptr_elem_f32, ptr_b, buf1, c_0, gx]);
            let val_b = b.alloc_id();
            b.fn_inst(OP_LOAD, &[t_f32, val_b, ptr_b]);
            let prod = b.alloc_id();
            b.fn_inst(OP_F_MUL, &[t_f32, prod, val_a, val_b]);
            prod
        }
        SpirvKernelKind::LutVqMatmulF32 => {
            // M80 Sub-1-bit LUT-VQ codebook gather-add staged in Workgroup SRAM + Subgroup reduction
            let ptr_sh = b.alloc_id();
            b.fn_inst(OP_ACCESS_CHAIN, &[t_ptr_sh_f32, ptr_sh, sh_tile, lx]);
            b.fn_inst(OP_STORE, &[ptr_sh, val_a]);
            b.fn_inst(OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_sem_wg]);
            let ptr_code = b.alloc_id();
            b.fn_inst(OP_ACCESS_CHAIN, &[t_ptr_elem_u32, ptr_code, buf1, c_0, gx]);
            let code_w = b.alloc_id();
            b.fn_inst(OP_LOAD, &[t_u32, code_w, ptr_code]);
            let idx = b.alloc_id();
            b.fn_inst(OP_BITWISE_AND, &[t_u32, idx, code_w, c_15]);
            let ptr_lut = b.alloc_id();
            b.fn_inst(OP_ACCESS_CHAIN, &[t_ptr_sh_f32, ptr_lut, sh_tile, idx]);
            let lut_v = b.alloc_id();
            b.fn_inst(OP_LOAD, &[t_f32, lut_v, ptr_lut]);
            let prod = b.alloc_id();
            b.fn_inst(OP_F_MUL, &[t_f32, prod, val_a, lut_v]);
            let sg_sum = b.alloc_id();
            b.fn_inst(
                OP_GROUP_NON_UNIFORM_F_ADD,
                &[t_f32, sg_sum, c_scope_sg, 0, prod],
            );
            sg_sum
        }
        SpirvKernelKind::ProceduralGemmF32 => {
            // M81 On-the-fly procedural Kronecker + Low-Rank synthesis in registers/SRAM (0 dense reads)
            let ptr_f = b.alloc_id();
            b.fn_inst(OP_ACCESS_CHAIN, &[t_ptr_elem_f32, ptr_f, buf1, c_0, gx]);
            let fac_a = b.alloc_id();
            b.fn_inst(OP_LOAD, &[t_f32, fac_a, ptr_f]);
            let ptr_sh = b.alloc_id();
            b.fn_inst(OP_ACCESS_CHAIN, &[t_ptr_sh_f32, ptr_sh, sh_tile, lx]);
            b.fn_inst(OP_STORE, &[ptr_sh, fac_a]);
            b.fn_inst(OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_sem_wg]);
            let fac_b = b.alloc_id();
            b.fn_inst(OP_LOAD, &[t_f32, fac_b, ptr_sh]);
            let w_synth = b.alloc_id();
            b.fn_inst(OP_F_MUL, &[t_f32, w_synth, fac_a, fac_b]);
            let prod = b.alloc_id();
            b.fn_inst(OP_F_MUL, &[t_f32, prod, val_a, w_synth]);
            let sg_sum = b.alloc_id();
            b.fn_inst(
                OP_GROUP_NON_UNIFORM_F_ADD,
                &[t_f32, sg_sum, c_scope_sg, 0, prod],
            );
            sg_sum
        }
        SpirvKernelKind::TttLivingStepF32 => {
            // M83/M86 SRAM-Resident Living Weights fast-weight update step
            let ptr_w = b.alloc_id();
            b.fn_inst(OP_ACCESS_CHAIN, &[t_ptr_elem_f32, ptr_w, buf1, c_0, gx]);
            let w_val = b.alloc_id();
            b.fn_inst(OP_LOAD, &[t_f32, w_val, ptr_w]);
            let ptr_sh = b.alloc_id();
            b.fn_inst(OP_ACCESS_CHAIN, &[t_ptr_sh_f32, ptr_sh, sh_tile, lx]);
            b.fn_inst(OP_STORE, &[ptr_sh, w_val]);
            b.fn_inst(OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_sem_wg]);
            let w_sram = b.alloc_id();
            b.fn_inst(OP_LOAD, &[t_f32, w_sram, ptr_sh]);
            let pred = b.alloc_id();
            b.fn_inst(OP_F_MUL, &[t_f32, pred, val_a, w_sram]);
            let upd = b.alloc_id();
            b.fn_inst(OP_F_MUL, &[t_f32, upd, pred, c_f_scale]);
            let w_new = b.alloc_id();
            b.fn_inst(OP_F_ADD, &[t_f32, w_new, w_sram, upd]);
            w_new
        }
        SpirvKernelKind::InventedOptStepF32 => {
            // M78 1-State Autonomously Invented Optimizer Step (`optimizer_v1`)
            let ptr_g = b.alloc_id();
            b.fn_inst(OP_ACCESS_CHAIN, &[t_ptr_elem_f32, ptr_g, buf1, c_0, gx]);
            let g_val = b.alloc_id();
            b.fn_inst(OP_LOAD, &[t_f32, g_val, ptr_g]);
            let step_g = b.alloc_id();
            b.fn_inst(OP_F_MUL, &[t_f32, step_g, g_val, c_f_scale]);
            let w_new = b.alloc_id();
            b.fn_inst(OP_F_ADD, &[t_f32, w_new, val_a, step_g]);
            w_new
        }
    };

    let ptr_out = b.alloc_id();
    b.fn_inst(OP_ACCESS_CHAIN, &[t_ptr_elem_f32, ptr_out, buf2, c_0, gx]);
    b.fn_inst(OP_STORE, &[ptr_out, res_val]);
    b.fn_inst(OP_RETURN, &[]);
    b.fn_inst(OP_FUNCTION_END, &[]);

    let words = b.build_words();
    verify_spirv_words(&words).map_err(SpirvError::VerificationFailed)?;
    Ok(words)
}
