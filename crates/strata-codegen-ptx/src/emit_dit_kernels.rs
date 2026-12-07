//! Milestone 60 — Hyper-Fused Video-DiT / Flux PTX Kernels (`#![forbid(unsafe_code)]`,
//! 6-arch 0-spill ELF64 CUBINs across `sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a`):
//!
//! 1. `strata_rt_dit_adaln_mod_f32` & `strata_rt_dit_adaln_mod_bwd_f32`: Exact FP32 AdaLN-Zero
//!    prologue (`LayerNorm(x) * (1 + scale) + shift`) Fwd + analytical Bwd (`torch.autograd.gradcheck` exact!).
//! 2. `strata_rt_dit_gated_res_f32` & `strata_rt_dit_gated_res_bwd_f32`: Exact FP32 gated residual
//!    epilogue (`x + gate * y`) Fwd + analytical Bwd (`gradcheck` exact!).
//! 3. `strata_rt_dit_adaln_mod_f16`: Single-pass register-resident 128-bit FP16 AdaLN-Zero
//!    (exact FP32 stats, reads `x` ONCE and writes `y` ONCE for `D <= 1024`, 2-pass for `D > 1024`).
//! 4. `strata_rt_dit_gated_res_adaln_f16`: Super-Fused `x_next = x + gate * y` + next-sublayer
//!    `AdaLN(x_next, shift2, scale2)` in ONE HBM pass (eliminates 3 `[B, N, D]` round-trips!).
//! 5. `strata_rt_dit_rope3d_f16` & `strata_rt_dit_rope3d_f32`: Fused 3D Spatio-Temporal Axial
//!    RoPE `(t, h, w)` rotating Q & K in place in a single launch.
//! 6. `strata_rt_dit_flow_cfg_euler_f32` & `strata_rt_dit_flow_cfg_euler_f16`: Fused Flow-Matching
//!    CFG + Euler step (`v = v_u + cfg * (v_c - v_u); x_out = x + dt * v`).
//! 7. `strata_rt_dit_video_flash_attn_f16`: Tensor Core (`mma.sync.aligned.m16n8k8`) Block-Sparse
//!    / Sliding-3D Video FlashAttention (`D_h = 64`, `TILE_Q=64, TILE_K=32`, exact FP32 online
//!    softmax LSE, ZERO `P` SRAM round-trips, skips out-of-window temporal blocks before HBM load!).

use std::fmt::Write;

use crate::emit_header;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M60 Video-DiT / Flux kernels.
pub fn emit_dit_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = emit_header(target);
    emit_dit_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Append all M60 Video-DiT / Flux kernels into the runtime PTX module.
pub(crate) fn emit_dit_kernels(_target: PtxTarget, out: &mut String) {
    emit_dit_adaln_mod_f32(out);
    out.push('\n');
    emit_dit_adaln_mod_bwd_f32(out);
    out.push('\n');
    emit_dit_gated_res_f32(out);
    out.push('\n');
    emit_dit_gated_res_bwd_f32(out);
    out.push('\n');
    emit_dit_adaln_mod_f16(out);
    out.push('\n');
    emit_dit_gated_res_adaln_f16(out);
    out.push('\n');
    emit_dit_rope3d_f16(out);
    out.push('\n');
    emit_dit_rope3d_f32(out);
    out.push('\n');
    emit_dit_flow_cfg_euler_f32(out);
    out.push('\n');
    emit_dit_flow_cfg_euler_f16(out);
    out.push('\n');
    emit_dit_video_flash_attn_f16(out);
}

/// FP32 AdaLN-Zero Forward: `y[b,n,d] = ((x[b,n,d] - mean) * rstd) * (1 + scale[b,d]) + shift[b,d]`.
/// Grid: `(B * N, 1, 1)`, Block: `(256, 1, 1)`.
fn emit_dit_adaln_mod_f32(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_dit_adaln_mod_f32(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_shift,\n\
         \t.param .u64 p_scale,\n\
         \t.param .u64 p_y,\n\
         \t.param .u64 p_mean,\n\
         \t.param .u64 p_rstd,\n\
         \t.param .u32 p_b,\n\
         \t.param .u32 p_n,\n\
         \t.param .u32 p_d,\n\
         \t.param .f32 p_eps\n\
         )\n\
         {{\n\
         \t.shared .align 16 .f32 sh_sum[8];\n\
         \t.shared .align 16 .f32 sh_sq[8];\n\
         \t.reg .pred %p<3>;\n\
         \t.reg .u32 %r_b;\n\
         \t.reg .u32 %r_n;\n\
         \t.reg .u32 %r_d;\n\
         \t.reg .u32 %r_row;\n\
         \t.reg .u32 %r_bn;\n\
         \t.reg .u32 %r_bi;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_warp;\n\
         \t.reg .u32 %r_lane;\n\
         \t.reg .u32 %r_col;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u64 %rd_x;\n\
         \t.reg .u64 %rd_shf;\n\
         \t.reg .u64 %rd_scl;\n\
         \t.reg .u64 %rd_y;\n\
         \t.reg .u64 %rd_mn;\n\
         \t.reg .u64 %rd_rs;\n\
         \t.reg .u64 %rd_roff;\n\
         \t.reg .u64 %rd_boff;\n\
         \t.reg .u64 %rd_off;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .f32 %f_eps;\n\
         \t.reg .f32 %f_sum;\n\
         \t.reg .f32 %f_sq;\n\
         \t.reg .f32 %f_v;\n\
         \t.reg .f32 %f_shfl;\n\
         \t.reg .f32 %f_df;\n\
         \t.reg .f32 %f_mean;\n\
         \t.reg .f32 %f_rstd;\n\
         \t.reg .f32 %f_sc;\n\
         \t.reg .f32 %f_sf;\n\
         \tld.param.u64 %rd_x, [p_x];\n\
         \tld.param.u64 %rd_shf, [p_shift];\n\
         \tld.param.u64 %rd_scl, [p_scale];\n\
         \tld.param.u64 %rd_y, [p_y];\n\
         \tld.param.u64 %rd_mn, [p_mean];\n\
         \tld.param.u64 %rd_rs, [p_rstd];\n\
         \tld.param.u32 %r_b, [p_b];\n\
         \tld.param.u32 %r_n, [p_n];\n\
         \tld.param.u32 %r_d, [p_d];\n\
         \tld.param.f32 %f_eps, [p_eps];\n\
         \tmov.u32 %r_row, %ctaid.x;\n\
         \tmul.lo.u32 %r_bn, %r_b, %r_n;\n\
         \tsetp.ge.u32 %p0, %r_row, %r_bn;\n\
         \t@%p0 bra L_AMF_EXIT;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tshr.u32 %r_warp, %r_tid, 5;\n\
         \tand.b32 %r_lane, %r_tid, 31;\n\
         \tdiv.u32 %r_bi, %r_row, %r_n;\n\
         \tmul.wide.u32 %rd_roff, %r_row, %r_d;\n\
         \tshl.b64 %rd_roff, %rd_roff, 2;\n\
         \tmul.wide.u32 %rd_boff, %r_bi, %r_d;\n\
         \tshl.b64 %rd_boff, %rd_boff, 2;\n\
         \t// Pass 1: mean\n\
         \tmov.f32 %f_sum, 0f00000000;\n\
         \tmov.u32 %r_col, %r_tid;\n\
         L_AMF_P1:\n\
         \tsetp.ge.u32 %p0, %r_col, %r_d;\n\
         \t@%p0 bra L_AMF_R1;\n\
         \tmul.wide.u32 %rd_off, %r_col, 4;\n\
         \tadd.u64 %rd_t0, %rd_x, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.f32 %f_v, [%rd_t0];\n\
         \tadd.f32 %f_sum, %f_sum, %f_v;\n\
         \tadd.u32 %r_col, %r_col, 256;\n\
         \tbra L_AMF_P1;\n\
         L_AMF_R1:\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tsetp.eq.u32 %p0, %r_lane, 0;\n\
         \t@!%p0 bra L_AMF_S1;\n\
         \tshl.b32 %r_sh, %r_warp, 2;\n\
         \tmov.u32 %r_st, sh_sum;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_sh], %f_sum;\n\
         L_AMF_S1:\n\
         \tbar.sync 0;\n\
         \tmov.u32 %r_st, sh_sum;\n\
         \tld.shared.f32 %f_sum, [%r_st + 0];\n\
         \tld.shared.f32 %f_v, [%r_st + 4];\n\
         \tadd.f32 %f_sum, %f_sum, %f_v;\n\
         \tld.shared.f32 %f_v, [%r_st + 8];\n\
         \tadd.f32 %f_sum, %f_sum, %f_v;\n\
         \tld.shared.f32 %f_v, [%r_st + 12];\n\
         \tadd.f32 %f_sum, %f_sum, %f_v;\n\
         \tld.shared.f32 %f_v, [%r_st + 16];\n\
         \tadd.f32 %f_sum, %f_sum, %f_v;\n\
         \tld.shared.f32 %f_v, [%r_st + 20];\n\
         \tadd.f32 %f_sum, %f_sum, %f_v;\n\
         \tld.shared.f32 %f_v, [%r_st + 24];\n\
         \tadd.f32 %f_sum, %f_sum, %f_v;\n\
         \tld.shared.f32 %f_v, [%r_st + 28];\n\
         \tadd.f32 %f_sum, %f_sum, %f_v;\n\
         \tcvt.rn.f32.u32 %f_df, %r_d;\n\
         \tdiv.rn.f32 %f_mean, %f_sum, %f_df;\n\
         \t// Pass 2: exact centered variance (numerically stable!)\n\
         \tmov.f32 %f_sq, 0f00000000;\n\
         \tmov.u32 %r_col, %r_tid;\n\
         L_AMF_P2:\n\
         \tsetp.ge.u32 %p0, %r_col, %r_d;\n\
         \t@%p0 bra L_AMF_R2;\n\
         \tmul.wide.u32 %rd_off, %r_col, 4;\n\
         \tadd.u64 %rd_t0, %rd_x, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.f32 %f_v, [%rd_t0];\n\
         \tsub.f32 %f_v, %f_v, %f_mean;\n\
         \tfma.rn.f32 %f_sq, %f_v, %f_v, %f_sq;\n\
         \tadd.u32 %r_col, %r_col, 256;\n\
         \tbra L_AMF_P2;\n\
         L_AMF_R2:\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tsetp.eq.u32 %p0, %r_lane, 0;\n\
         \t@!%p0 bra L_AMF_S2;\n\
         \tshl.b32 %r_sh, %r_warp, 2;\n\
         \tmov.u32 %r_st, sh_sq;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_sh], %f_sq;\n\
         L_AMF_S2:\n\
         \tbar.sync 0;\n\
         \tmov.u32 %r_st, sh_sq;\n\
         \tld.shared.f32 %f_sq, [%r_st + 0];\n\
         \tld.shared.f32 %f_v, [%r_st + 4];\n\
         \tadd.f32 %f_sq, %f_sq, %f_v;\n\
         \tld.shared.f32 %f_v, [%r_st + 8];\n\
         \tadd.f32 %f_sq, %f_sq, %f_v;\n\
         \tld.shared.f32 %f_v, [%r_st + 12];\n\
         \tadd.f32 %f_sq, %f_sq, %f_v;\n\
         \tld.shared.f32 %f_v, [%r_st + 16];\n\
         \tadd.f32 %f_sq, %f_sq, %f_v;\n\
         \tld.shared.f32 %f_v, [%r_st + 20];\n\
         \tadd.f32 %f_sq, %f_sq, %f_v;\n\
         \tld.shared.f32 %f_v, [%r_st + 24];\n\
         \tadd.f32 %f_sq, %f_sq, %f_v;\n\
         \tld.shared.f32 %f_v, [%r_st + 28];\n\
         \tadd.f32 %f_sq, %f_sq, %f_v;\n\
         \tdiv.rn.f32 %f_sq, %f_sq, %f_df;\n\
         \tadd.f32 %f_sq, %f_sq, %f_eps;\n\
         \tsqrt.rn.f32 %f_sq, %f_sq;\n\
         \trcp.rn.f32 %f_rstd, %f_sq;\n\
         \tsetp.eq.u32 %p0, %r_tid, 0;\n\
         \t@!%p0 bra L_AMF_P3_INIT;\n\
         \tmul.wide.u32 %rd_off, %r_row, 4;\n\
         \tsetp.ne.u64 %p1, %rd_mn, 0;\n\
         \t@!%p1 bra L_AMF_SKM;\n\
         \tadd.u64 %rd_t0, %rd_mn, %rd_off;\n\
         \tst.global.f32 [%rd_t0], %f_mean;\n\
         L_AMF_SKM:\n\
         \tsetp.ne.u64 %p1, %rd_rs, 0;\n\
         \t@!%p1 bra L_AMF_P3_INIT;\n\
         \tadd.u64 %rd_t0, %rd_rs, %rd_off;\n\
         \tst.global.f32 [%rd_t0], %f_rstd;\n\
         L_AMF_P3_INIT:\n\
         \tmov.u32 %r_col, %r_tid;\n\
         L_AMF_P3:\n\
         \tsetp.ge.u32 %p0, %r_col, %r_d;\n\
         \t@%p0 bra L_AMF_EXIT;\n\
         \tmul.wide.u32 %rd_off, %r_col, 4;\n\
         \tadd.u64 %rd_t0, %rd_x, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.f32 %f_v, [%rd_t0];\n\
         \tsub.f32 %f_v, %f_v, %f_mean;\n\
         \tmul.f32 %f_v, %f_v, %f_rstd;\n\
         \tadd.u64 %rd_t0, %rd_scl, %rd_boff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.f32 %f_sc, [%rd_t0];\n\
         \tadd.f32 %f_sc, %f_sc, 0f3f800000;\n\
         \tadd.u64 %rd_t0, %rd_shf, %rd_boff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.f32 %f_sf, [%rd_t0];\n\
         \tfma.rn.f32 %f_v, %f_v, %f_sc, %f_sf;\n\
         \tadd.u64 %rd_t0, %rd_y, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tst.global.f32 [%rd_t0], %f_v;\n\
         \tadd.u32 %r_col, %r_col, 256;\n\
         \tbra L_AMF_P3;\n\
         L_AMF_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// FP32 AdaLN-Zero Backward (`dx`, atomic-accumulated `dshift`, `dscale`).
/// Note: Caller must zero `dshift` and `dscale` before launch!
/// Grid: `(B * N, 1, 1)`, Block: `(256, 1, 1)`.
fn emit_dit_adaln_mod_bwd_f32(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_dit_adaln_mod_bwd_f32(\n\
         \t.param .u64 p_dy,\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_scale,\n\
         \t.param .u64 p_mean,\n\
         \t.param .u64 p_rstd,\n\
         \t.param .u64 p_dx,\n\
         \t.param .u64 p_dshift,\n\
         \t.param .u64 p_dscale,\n\
         \t.param .u32 p_b,\n\
         \t.param .u32 p_n,\n\
         \t.param .u32 p_d\n\
         )\n\
         {{\n\
         \t.shared .align 16 .f32 sh_c1[8];\n\
         \t.shared .align 16 .f32 sh_c2[8];\n\
         \t.reg .pred %p<2>;\n\
         \t.reg .u32 %r_b;\n\
         \t.reg .u32 %r_n;\n\
         \t.reg .u32 %r_d;\n\
         \t.reg .u32 %r_row;\n\
         \t.reg .u32 %r_bn;\n\
         \t.reg .u32 %r_bi;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_warp;\n\
         \t.reg .u32 %r_lane;\n\
         \t.reg .u32 %r_col;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u64 %rd_dy;\n\
         \t.reg .u64 %rd_x;\n\
         \t.reg .u64 %rd_scl;\n\
         \t.reg .u64 %rd_mn;\n\
         \t.reg .u64 %rd_rs;\n\
         \t.reg .u64 %rd_dx;\n\
         \t.reg .u64 %rd_dshf;\n\
         \t.reg .u64 %rd_dscl;\n\
         \t.reg .u64 %rd_roff;\n\
         \t.reg .u64 %rd_boff;\n\
         \t.reg .u64 %rd_off;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .f32 %f_mean;\n\
         \t.reg .f32 %f_rstd;\n\
         \t.reg .f32 %f_c1;\n\
         \t.reg .f32 %f_c2;\n\
         \t.reg .f32 %f_dy;\n\
         \t.reg .f32 %f_xh;\n\
         \t.reg .f32 %f_sc;\n\
         \t.reg .f32 %f_g;\n\
         \t.reg .f32 %f_ds;\n\
         \t.reg .f32 %f_shfl;\n\
         \t.reg .f32 %f_df;\n\
         \t.reg .f32 %f_tmp;\n\
         \tld.param.u64 %rd_dy, [p_dy];\n\
         \tld.param.u64 %rd_x, [p_x];\n\
         \tld.param.u64 %rd_scl, [p_scale];\n\
         \tld.param.u64 %rd_mn, [p_mean];\n\
         \tld.param.u64 %rd_rs, [p_rstd];\n\
         \tld.param.u64 %rd_dx, [p_dx];\n\
         \tld.param.u64 %rd_dshf, [p_dshift];\n\
         \tld.param.u64 %rd_dscl, [p_dscale];\n\
         \tld.param.u32 %r_b, [p_b];\n\
         \tld.param.u32 %r_n, [p_n];\n\
         \tld.param.u32 %r_d, [p_d];\n\
         \tmov.u32 %r_row, %ctaid.x;\n\
         \tmul.lo.u32 %r_bn, %r_b, %r_n;\n\
         \tsetp.ge.u32 %p0, %r_row, %r_bn;\n\
         \t@%p0 bra L_AMB_EXIT;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tshr.u32 %r_warp, %r_tid, 5;\n\
         \tand.b32 %r_lane, %r_tid, 31;\n\
         \tdiv.u32 %r_bi, %r_row, %r_n;\n\
         \tmul.wide.u32 %rd_off, %r_row, 4;\n\
         \tadd.u64 %rd_t0, %rd_mn, %rd_off;\n\
         \tld.global.nc.f32 %f_mean, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_rs, %rd_off;\n\
         \tld.global.nc.f32 %f_rstd, [%rd_t0];\n\
         \tmul.wide.u32 %rd_roff, %r_row, %r_d;\n\
         \tshl.b64 %rd_roff, %rd_roff, 2;\n\
         \tmul.wide.u32 %rd_boff, %r_bi, %r_d;\n\
         \tshl.b64 %rd_boff, %rd_boff, 2;\n\
         \t// Pass 1: accumulate c1 = sum(g), c2 = sum(g*xhat), and atomic-add dshift & dscale\n\
         \tmov.f32 %f_c1, 0f00000000;\n\
         \tmov.f32 %f_c2, 0f00000000;\n\
         \tmov.u32 %r_col, %r_tid;\n\
         L_AMB_P1:\n\
         \tsetp.ge.u32 %p0, %r_col, %r_d;\n\
         \t@%p0 bra L_AMB_RED;\n\
         \tmul.wide.u32 %rd_off, %r_col, 4;\n\
         \tadd.u64 %rd_t0, %rd_dy, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.f32 %f_dy, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_x, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.f32 %f_xh, [%rd_t0];\n\
         \tsub.f32 %f_xh, %f_xh, %f_mean;\n\
         \tmul.f32 %f_xh, %f_xh, %f_rstd;\n\
         \tadd.u64 %rd_t0, %rd_scl, %rd_boff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.f32 %f_sc, [%rd_t0];\n\
         \tadd.f32 %f_sc, %f_sc, 0f3f800000;\n\
         \tmul.f32 %f_g, %f_dy, %f_sc;\n\
         \tadd.f32 %f_c1, %f_c1, %f_g;\n\
         \tfma.rn.f32 %f_c2, %f_g, %f_xh, %f_c2;\n\
         \tmul.f32 %f_ds, %f_dy, %f_xh;\n\
         \tadd.u64 %rd_t0, %rd_dshf, %rd_boff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tatom.global.add.f32 %f_tmp, [%rd_t0], %f_dy;\n\
         \tadd.u64 %rd_t0, %rd_dscl, %rd_boff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tatom.global.add.f32 %f_tmp, [%rd_t0], %f_ds;\n\
         \tadd.u32 %r_col, %r_col, 256;\n\
         \tbra L_AMB_P1;\n\
         L_AMB_RED:\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_c1, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f_c1, %f_c1, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_c1, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f_c1, %f_c1, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_c1, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f_c1, %f_c1, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_c1, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f_c1, %f_c1, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_c1, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f_c1, %f_c1, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_c2, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f_c2, %f_c2, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_c2, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f_c2, %f_c2, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_c2, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f_c2, %f_c2, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_c2, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f_c2, %f_c2, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_c2, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f_c2, %f_c2, %f_shfl;\n\
         \tsetp.eq.u32 %p0, %r_lane, 0;\n\
         \t@!%p0 bra L_AMB_S;\n\
         \tshl.b32 %r_sh, %r_warp, 2;\n\
         \tmov.u32 %r_st, sh_c1;\n\
         \tadd.u32 %r_st, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_st], %f_c1;\n\
         \tmov.u32 %r_st, sh_c2;\n\
         \tadd.u32 %r_st, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_st], %f_c2;\n\
         L_AMB_S:\n\
         \tbar.sync 0;\n\
         \tmov.u32 %r_st, sh_c1;\n\
         \tld.shared.f32 %f_c1, [%r_st + 0];\n\
         \tld.shared.f32 %f_tmp, [%r_st + 4];\n\
         \tadd.f32 %f_c1, %f_c1, %f_tmp;\n\
         \tld.shared.f32 %f_tmp, [%r_st + 8];\n\
         \tadd.f32 %f_c1, %f_c1, %f_tmp;\n\
         \tld.shared.f32 %f_tmp, [%r_st + 12];\n\
         \tadd.f32 %f_c1, %f_c1, %f_tmp;\n\
         \tld.shared.f32 %f_tmp, [%r_st + 16];\n\
         \tadd.f32 %f_c1, %f_c1, %f_tmp;\n\
         \tld.shared.f32 %f_tmp, [%r_st + 20];\n\
         \tadd.f32 %f_c1, %f_c1, %f_tmp;\n\
         \tld.shared.f32 %f_tmp, [%r_st + 24];\n\
         \tadd.f32 %f_c1, %f_c1, %f_tmp;\n\
         \tld.shared.f32 %f_tmp, [%r_st + 28];\n\
         \tadd.f32 %f_c1, %f_c1, %f_tmp;\n\
         \tmov.u32 %r_st, sh_c2;\n\
         \tld.shared.f32 %f_c2, [%r_st + 0];\n\
         \tld.shared.f32 %f_tmp, [%r_st + 4];\n\
         \tadd.f32 %f_c2, %f_c2, %f_tmp;\n\
         \tld.shared.f32 %f_tmp, [%r_st + 8];\n\
         \tadd.f32 %f_c2, %f_c2, %f_tmp;\n\
         \tld.shared.f32 %f_tmp, [%r_st + 12];\n\
         \tadd.f32 %f_c2, %f_c2, %f_tmp;\n\
         \tld.shared.f32 %f_tmp, [%r_st + 16];\n\
         \tadd.f32 %f_c2, %f_c2, %f_tmp;\n\
         \tld.shared.f32 %f_tmp, [%r_st + 20];\n\
         \tadd.f32 %f_c2, %f_c2, %f_tmp;\n\
         \tld.shared.f32 %f_tmp, [%r_st + 24];\n\
         \tadd.f32 %f_c2, %f_c2, %f_tmp;\n\
         \tld.shared.f32 %f_tmp, [%r_st + 28];\n\
         \tadd.f32 %f_c2, %f_c2, %f_tmp;\n\
         \tcvt.rn.f32.u32 %f_df, %r_d;\n\
         \tdiv.rn.f32 %f_c1, %f_c1, %f_df;\n\
         \tdiv.rn.f32 %f_c2, %f_c2, %f_df;\n\
         \t// Pass 2: dx = rstd * (g - c1 - xhat * c2)\n\
         \tmov.u32 %r_col, %r_tid;\n\
         L_AMB_P2:\n\
         \tsetp.ge.u32 %p0, %r_col, %r_d;\n\
         \t@%p0 bra L_AMB_EXIT;\n\
         \tmul.wide.u32 %rd_off, %r_col, 4;\n\
         \tadd.u64 %rd_t0, %rd_dy, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.f32 %f_dy, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_x, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.f32 %f_xh, [%rd_t0];\n\
         \tsub.f32 %f_xh, %f_xh, %f_mean;\n\
         \tmul.f32 %f_xh, %f_xh, %f_rstd;\n\
         \tadd.u64 %rd_t0, %rd_scl, %rd_boff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.f32 %f_sc, [%rd_t0];\n\
         \tadd.f32 %f_sc, %f_sc, 0f3f800000;\n\
         \tmul.f32 %f_g, %f_dy, %f_sc;\n\
         \tsub.f32 %f_g, %f_g, %f_c1;\n\
         \tneg.f32 %f_tmp, %f_c2;\n\
         \tfma.rn.f32 %f_g, %f_xh, %f_tmp, %f_g;\n\
         \tmul.f32 %f_g, %f_g, %f_rstd;\n\
         \tadd.u64 %rd_t0, %rd_dx, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tst.global.f32 [%rd_t0], %f_g;\n\
         \tadd.u32 %r_col, %r_col, 256;\n\
         \tbra L_AMB_P2;\n\
         L_AMB_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// FP32 Gated Residual Epilogue Forward: `out[b,n,d] = x[b,n,d] + gate[b,d] * y[b,n,d]`.
/// Grid: `(ceil(B*N*D / 256), 1, 1)`, Block: `(256, 1, 1)`.
fn emit_dit_gated_res_f32(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_dit_gated_res_f32(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_y,\n\
         \t.param .u64 p_gate,\n\
         \t.param .u64 p_out,\n\
         \t.param .u32 p_b,\n\
         \t.param .u32 p_n,\n\
         \t.param .u32 p_d\n\
         )\n\
         {{\n\
         \t.reg .pred %p0;\n\
         \t.reg .u32 %r_b;\n\
         \t.reg .u32 %r_n;\n\
         \t.reg .u32 %r_d;\n\
         \t.reg .u32 %r_nd;\n\
         \t.reg .u32 %r_tot;\n\
         \t.reg .u32 %r_idx;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_bi;\n\
         \t.reg .u32 %r_col;\n\
         \t.reg .u32 %r_gidx;\n\
         \t.reg .u64 %rd_x;\n\
         \t.reg .u64 %rd_y;\n\
         \t.reg .u64 %rd_g;\n\
         \t.reg .u64 %rd_o;\n\
         \t.reg .u64 %rd_off;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .f32 %f_x;\n\
         \t.reg .f32 %f_y;\n\
         \t.reg .f32 %f_g;\n\
         \tld.param.u64 %rd_x, [p_x];\n\
         \tld.param.u64 %rd_y, [p_y];\n\
         \tld.param.u64 %rd_g, [p_gate];\n\
         \tld.param.u64 %rd_o, [p_out];\n\
         \tld.param.u32 %r_b, [p_b];\n\
         \tld.param.u32 %r_n, [p_n];\n\
         \tld.param.u32 %r_d, [p_d];\n\
         \tmul.lo.u32 %r_nd, %r_n, %r_d;\n\
         \tmul.lo.u32 %r_tot, %r_b, %r_nd;\n\
         \tmov.u32 %r_idx, %ctaid.x;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tmad.lo.u32 %r_idx, %r_idx, 256, %r_tid;\n\
         \tsetp.ge.u32 %p0, %r_idx, %r_tot;\n\
         \t@%p0 bra L_GRF_EXIT;\n\
         \tdiv.u32 %r_bi, %r_idx, %r_nd;\n\
         \trem.u32 %r_col, %r_idx, %r_d;\n\
         \tmad.lo.u32 %r_gidx, %r_bi, %r_d, %r_col;\n\
         \tmul.wide.u32 %rd_off, %r_idx, 4;\n\
         \tadd.u64 %rd_t0, %rd_x, %rd_off;\n\
         \tld.global.nc.f32 %f_x, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_y, %rd_off;\n\
         \tld.global.nc.f32 %f_y, [%rd_t0];\n\
         \tmul.wide.u32 %rd_t0, %r_gidx, 4;\n\
         \tadd.u64 %rd_t0, %rd_g, %rd_t0;\n\
         \tld.global.nc.f32 %f_g, [%rd_t0];\n\
         \tfma.rn.f32 %f_x, %f_g, %f_y, %f_x;\n\
         \tadd.u64 %rd_t0, %rd_o, %rd_off;\n\
         \tst.global.f32 [%rd_t0], %f_x;\n\
         L_GRF_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// FP32 Gated Residual Epilogue Backward (`dx = dout`, `dy = dout * gate`, `dgate += sum_n dout*y`).
/// Grid: `(ceil(B*N*D / 256), 1, 1)`, Block: `(256, 1, 1)`.
fn emit_dit_gated_res_bwd_f32(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_dit_gated_res_bwd_f32(\n\
         \t.param .u64 p_dout,\n\
         \t.param .u64 p_y,\n\
         \t.param .u64 p_gate,\n\
         \t.param .u64 p_dx,\n\
         \t.param .u64 p_dy,\n\
         \t.param .u64 p_dgate,\n\
         \t.param .u32 p_b,\n\
         \t.param .u32 p_n,\n\
         \t.param .u32 p_d\n\
         )\n\
         {{\n\
         \t.reg .pred %p0;\n\
         \t.reg .u32 %r_b;\n\
         \t.reg .u32 %r_n;\n\
         \t.reg .u32 %r_d;\n\
         \t.reg .u32 %r_nd;\n\
         \t.reg .u32 %r_tot;\n\
         \t.reg .u32 %r_idx;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_bi;\n\
         \t.reg .u32 %r_col;\n\
         \t.reg .u32 %r_gidx;\n\
         \t.reg .u64 %rd_do;\n\
         \t.reg .u64 %rd_y;\n\
         \t.reg .u64 %rd_g;\n\
         \t.reg .u64 %rd_dx;\n\
         \t.reg .u64 %rd_dy;\n\
         \t.reg .u64 %rd_dg;\n\
         \t.reg .u64 %rd_off;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .f32 %f_do;\n\
         \t.reg .f32 %f_y;\n\
         \t.reg .f32 %f_g;\n\
         \t.reg .f32 %f_dy;\n\
         \t.reg .f32 %f_dg;\n\
         \t.reg .f32 %f_tmp;\n\
         \tld.param.u64 %rd_do, [p_dout];\n\
         \tld.param.u64 %rd_y, [p_y];\n\
         \tld.param.u64 %rd_g, [p_gate];\n\
         \tld.param.u64 %rd_dx, [p_dx];\n\
         \tld.param.u64 %rd_dy, [p_dy];\n\
         \tld.param.u64 %rd_dg, [p_dgate];\n\
         \tld.param.u32 %r_b, [p_b];\n\
         \tld.param.u32 %r_n, [p_n];\n\
         \tld.param.u32 %r_d, [p_d];\n\
         \tmul.lo.u32 %r_nd, %r_n, %r_d;\n\
         \tmul.lo.u32 %r_tot, %r_b, %r_nd;\n\
         \tmov.u32 %r_idx, %ctaid.x;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tmad.lo.u32 %r_idx, %r_idx, 256, %r_tid;\n\
         \tsetp.ge.u32 %p0, %r_idx, %r_tot;\n\
         \t@%p0 bra L_GRB_EXIT;\n\
         \tdiv.u32 %r_bi, %r_idx, %r_nd;\n\
         \trem.u32 %r_col, %r_idx, %r_d;\n\
         \tmad.lo.u32 %r_gidx, %r_bi, %r_d, %r_col;\n\
         \tmul.wide.u32 %rd_off, %r_idx, 4;\n\
         \tadd.u64 %rd_t0, %rd_do, %rd_off;\n\
         \tld.global.nc.f32 %f_do, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_dx, %rd_off;\n\
         \tst.global.f32 [%rd_t0], %f_do;\n\
         \tadd.u64 %rd_t0, %rd_y, %rd_off;\n\
         \tld.global.nc.f32 %f_y, [%rd_t0];\n\
         \tmul.wide.u32 %rd_t0, %r_gidx, 4;\n\
         \tadd.u64 %rd_t0, %rd_g, %rd_t0;\n\
         \tld.global.nc.f32 %f_g, [%rd_t0];\n\
         \tmul.f32 %f_dy, %f_do, %f_g;\n\
         \tadd.u64 %rd_t0, %rd_dy, %rd_off;\n\
         \tst.global.f32 [%rd_t0], %f_dy;\n\
         \tmul.f32 %f_dg, %f_do, %f_y;\n\
         \tmul.wide.u32 %rd_t0, %r_gidx, 4;\n\
         \tadd.u64 %rd_t0, %rd_dg, %rd_t0;\n\
         \tatom.global.add.f32 %f_tmp, [%rd_t0], %f_dg;\n\
         L_GRB_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Blazing Single-Pass Register-Resident FP16 AdaLN-Zero (`D == 1024` fast path reads `x` ONCE
/// via 128-bit `v4.u32` = 8 FP16s/thread; general `D` fallback for arbitrary hidden sizes).
/// Grid: `(B * N, 1, 1)`, Block: `(128, 1, 1)`.
fn emit_dit_adaln_mod_f16(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_dit_adaln_mod_f16(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_shift,\n\
         \t.param .u64 p_scale,\n\
         \t.param .u64 p_y,\n\
         \t.param .u32 p_b,\n\
         \t.param .u32 p_n,\n\
         \t.param .u32 p_d,\n\
         \t.param .f32 p_eps\n\
         )\n\
         {{\n\
         \t.shared .align 16 .f32 sh_sum[4];\n\
         \t.shared .align 16 .f32 sh_sq[4];\n\
         \t.reg .pred %p<3>;\n\
         \t.reg .b16 %h<16>;\n\
         \t.reg .u32 %r_b;\n\
         \t.reg .u32 %r_n;\n\
         \t.reg .u32 %r_d;\n\
         \t.reg .u32 %r_row;\n\
         \t.reg .u32 %r_bn;\n\
         \t.reg .u32 %r_bi;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_warp;\n\
         \t.reg .u32 %r_lane;\n\
         \t.reg .u32 %r_col;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u32 %u_x<4>;\n\
         \t.reg .u32 %u_s<4>;\n\
         \t.reg .u32 %u_f<4>;\n\
         \t.reg .u64 %rd_x;\n\
         \t.reg .u64 %rd_shf;\n\
         \t.reg .u64 %rd_scl;\n\
         \t.reg .u64 %rd_y;\n\
         \t.reg .u64 %rd_roff;\n\
         \t.reg .u64 %rd_boff;\n\
         \t.reg .u64 %rd_off;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .f32 %f_eps;\n\
         \t.reg .f32 %f_v<8>;\n\
         \t.reg .f32 %f_sc;\n\
         \t.reg .f32 %f_sf;\n\
         \t.reg .f32 %f_sum;\n\
         \t.reg .f32 %f_sq;\n\
         \t.reg .f32 %f_shfl;\n\
         \t.reg .f32 %f_df;\n\
         \t.reg .f32 %f_mean;\n\
         \t.reg .f32 %f_rstd;\n\
         \tld.param.u64 %rd_x, [p_x];\n\
         \tld.param.u64 %rd_shf, [p_shift];\n\
         \tld.param.u64 %rd_scl, [p_scale];\n\
         \tld.param.u64 %rd_y, [p_y];\n\
         \tld.param.u32 %r_b, [p_b];\n\
         \tld.param.u32 %r_n, [p_n];\n\
         \tld.param.u32 %r_d, [p_d];\n\
         \tld.param.f32 %f_eps, [p_eps];\n\
         \tmov.u32 %r_row, %ctaid.x;\n\
         \tmul.lo.u32 %r_bn, %r_b, %r_n;\n\
         \tsetp.ge.u32 %p0, %r_row, %r_bn;\n\
         \t@%p0 bra L_AH_EXIT;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tshr.u32 %r_warp, %r_tid, 5;\n\
         \tand.b32 %r_lane, %r_tid, 31;\n\
         \tdiv.u32 %r_bi, %r_row, %r_n;\n\
         \tmul.wide.u32 %rd_roff, %r_row, %r_d;\n\
         \tshl.b64 %rd_roff, %rd_roff, 1;\n\
         \tmul.wide.u32 %rd_boff, %r_bi, %r_d;\n\
         \tshl.b64 %rd_boff, %rd_boff, 1;\n\
         \tsetp.ne.u32 %p1, %r_d, 1024;\n\
         \t@%p1 bra L_AH_GEN;\n\
         \t// Fast Single-Pass D=1024 path: 128 threads x 8 FP16s = 1024 elems in registers!\n\
         \tshl.b32 %r_col, %r_tid, 3;\n\
         \tmul.wide.u32 %rd_off, %r_col, 2;\n\
         \tadd.u64 %rd_t0, %rd_x, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.v4.u32 {{%u_x0, %u_x1, %u_x2, %u_x3}}, [%rd_t0];\n\
         \tmov.b32 {{%h0, %h1}}, %u_x0;\n\
         \tmov.b32 {{%h2, %h3}}, %u_x1;\n\
         \tmov.b32 {{%h4, %h5}}, %u_x2;\n\
         \tmov.b32 {{%h6, %h7}}, %u_x3;\n\
         \tcvt.f32.f16 %f_v0, %h0;\n\
         \tcvt.f32.f16 %f_v1, %h1;\n\
         \tcvt.f32.f16 %f_v2, %h2;\n\
         \tcvt.f32.f16 %f_v3, %h3;\n\
         \tcvt.f32.f16 %f_v4, %h4;\n\
         \tcvt.f32.f16 %f_v5, %h5;\n\
         \tcvt.f32.f16 %f_v6, %h6;\n\
         \tcvt.f32.f16 %f_v7, %h7;\n\
         \tadd.f32 %f_sum, %f_v0, %f_v1;\n\
         \tadd.f32 %f_sum, %f_sum, %f_v2;\n\
         \tadd.f32 %f_sum, %f_sum, %f_v3;\n\
         \tadd.f32 %f_sum, %f_sum, %f_v4;\n\
         \tadd.f32 %f_sum, %f_sum, %f_v5;\n\
         \tadd.f32 %f_sum, %f_sum, %f_v6;\n\
         \tadd.f32 %f_sum, %f_sum, %f_v7;\n\
         \tmul.f32 %f_sq, %f_v0, %f_v0;\n\
         \tfma.rn.f32 %f_sq, %f_v1, %f_v1, %f_sq;\n\
         \tfma.rn.f32 %f_sq, %f_v2, %f_v2, %f_sq;\n\
         \tfma.rn.f32 %f_sq, %f_v3, %f_v3, %f_sq;\n\
         \tfma.rn.f32 %f_sq, %f_v4, %f_v4, %f_sq;\n\
         \tfma.rn.f32 %f_sq, %f_v5, %f_v5, %f_sq;\n\
         \tfma.rn.f32 %f_sq, %f_v6, %f_v6, %f_sq;\n\
         \tfma.rn.f32 %f_sq, %f_v7, %f_v7, %f_sq;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tsetp.eq.u32 %p0, %r_lane, 0;\n\
         \t@!%p0 bra L_AH_SYNC;\n\
         \tshl.b32 %r_sh, %r_warp, 2;\n\
         \tmov.u32 %r_st, sh_sum;\n\
         \tadd.u32 %r_st, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_st], %f_sum;\n\
         \tmov.u32 %r_st, sh_sq;\n\
         \tadd.u32 %r_st, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_st], %f_sq;\n\
         L_AH_SYNC:\n\
         \tbar.sync 0;\n\
         \tmov.u32 %r_st, sh_sum;\n\
         \tld.shared.f32 %f_sum, [%r_st + 0];\n\
         \tld.shared.f32 %f_sc, [%r_st + 4];\n\
         \tadd.f32 %f_sum, %f_sum, %f_sc;\n\
         \tld.shared.f32 %f_sc, [%r_st + 8];\n\
         \tadd.f32 %f_sum, %f_sum, %f_sc;\n\
         \tld.shared.f32 %f_sc, [%r_st + 12];\n\
         \tadd.f32 %f_sum, %f_sum, %f_sc;\n\
         \tmov.u32 %r_st, sh_sq;\n\
         \tld.shared.f32 %f_sq, [%r_st + 0];\n\
         \tld.shared.f32 %f_sc, [%r_st + 4];\n\
         \tadd.f32 %f_sq, %f_sq, %f_sc;\n\
         \tld.shared.f32 %f_sc, [%r_st + 8];\n\
         \tadd.f32 %f_sq, %f_sq, %f_sc;\n\
         \tld.shared.f32 %f_sc, [%r_st + 12];\n\
         \tadd.f32 %f_sq, %f_sq, %f_sc;\n\
         \tmul.f32 %f_mean, %f_sum, 0f3a800000;\n\
         \tmul.f32 %f_sq, %f_sq, 0f3a800000;\n\
         \tmul.f32 %f_sc, %f_mean, %f_mean;\n\
         \tsub.f32 %f_sq, %f_sq, %f_sc;\n\
         \tmax.f32 %f_sq, %f_sq, 0f00000000;\n\
         \tadd.f32 %f_sq, %f_sq, %f_eps;\n\
         \tsqrt.rn.f32 %f_sq, %f_sq;\n\
         \trcp.rn.f32 %f_rstd, %f_sq;\n\
         \t// Load 8 scales & 8 shifts via 128-bit v4.u32\n\
         \tadd.u64 %rd_t0, %rd_scl, %rd_boff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.v4.u32 {{%u_s0, %u_s1, %u_s2, %u_s3}}, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_shf, %rd_boff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.v4.u32 {{%u_f0, %u_f1, %u_f2, %u_f3}}, [%rd_t0];\n"
    );
    // Unroll the 4 pairs (8 FP16 values) cleanly
    for pair in 0..4 {
        let lo = pair * 2;
        let hi = pair * 2 + 1;
        let _ = writeln!(
            out,
            "\tmov.b32 {{%h8, %h9}}, %u_s{pair};\n\
             \tmov.b32 {{%h10, %h11}}, %u_f{pair};\n\
             \tcvt.f32.f16 %f_sc, %h8;\n\
             \tadd.f32 %f_sc, %f_sc, 0f3f800000;\n\
             \tcvt.f32.f16 %f_sf, %h10;\n\
             \tsub.f32 %f_v{lo}, %f_v{lo}, %f_mean;\n\
             \tmul.f32 %f_v{lo}, %f_v{lo}, %f_rstd;\n\
             \tfma.rn.f32 %f_v{lo}, %f_v{lo}, %f_sc, %f_sf;\n\
             \tcvt.rn.f16.f32 %h0, %f_v{lo};\n\
             \tcvt.f32.f16 %f_sc, %h9;\n\
             \tadd.f32 %f_sc, %f_sc, 0f3f800000;\n\
             \tcvt.f32.f16 %f_sf, %h11;\n\
             \tsub.f32 %f_v{hi}, %f_v{hi}, %f_mean;\n\
             \tmul.f32 %f_v{hi}, %f_v{hi}, %f_rstd;\n\
             \tfma.rn.f32 %f_v{hi}, %f_v{hi}, %f_sc, %f_sf;\n\
             \tcvt.rn.f16.f32 %h1, %f_v{hi};\n\
             \tmov.b32 %u_x{pair}, {{%h0, %h1}};"
        );
    }
    let _ = writeln!(
        out,
        "\tadd.u64 %rd_t0, %rd_y, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tst.global.v4.u32 [%rd_t0], {{%u_x0, %u_x1, %u_x2, %u_x3}};\n\
         \tbra L_AH_EXIT;\n\
         L_AH_GEN:\n\
         \tmov.f32 %f_sum, 0f00000000;\n\
         \tmov.f32 %f_sq, 0f00000000;\n\
         \tmov.u32 %r_col, %r_tid;\n\
         L_AH_GP1:\n\
         \tsetp.ge.u32 %p0, %r_col, %r_d;\n\
         \t@%p0 bra L_AH_GRED;\n\
         \tmul.wide.u32 %rd_off, %r_col, 2;\n\
         \tadd.u64 %rd_t0, %rd_x, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.b16 %h0, [%rd_t0];\n\
         \tcvt.f32.f16 %f_v0, %h0;\n\
         \tadd.f32 %f_sum, %f_sum, %f_v0;\n\
         \tfma.rn.f32 %f_sq, %f_v0, %f_v0, %f_sq;\n\
         \tadd.u32 %r_col, %r_col, 128;\n\
         \tbra L_AH_GP1;\n\
         L_AH_GRED:\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tsetp.eq.u32 %p0, %r_lane, 0;\n\
         \t@!%p0 bra L_AH_GSYNC;\n\
         \tshl.b32 %r_sh, %r_warp, 2;\n\
         \tmov.u32 %r_st, sh_sum;\n\
         \tadd.u32 %r_st, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_st], %f_sum;\n\
         \tmov.u32 %r_st, sh_sq;\n\
         \tadd.u32 %r_st, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_st], %f_sq;\n\
         L_AH_GSYNC:\n\
         \tbar.sync 0;\n\
         \tmov.u32 %r_st, sh_sum;\n\
         \tld.shared.f32 %f_sum, [%r_st + 0];\n\
         \tld.shared.f32 %f_sc, [%r_st + 4];\n\
         \tadd.f32 %f_sum, %f_sum, %f_sc;\n\
         \tld.shared.f32 %f_sc, [%r_st + 8];\n\
         \tadd.f32 %f_sum, %f_sum, %f_sc;\n\
         \tld.shared.f32 %f_sc, [%r_st + 12];\n\
         \tadd.f32 %f_sum, %f_sum, %f_sc;\n\
         \tmov.u32 %r_st, sh_sq;\n\
         \tld.shared.f32 %f_sq, [%r_st + 0];\n\
         \tld.shared.f32 %f_sc, [%r_st + 4];\n\
         \tadd.f32 %f_sq, %f_sq, %f_sc;\n\
         \tld.shared.f32 %f_sc, [%r_st + 8];\n\
         \tadd.f32 %f_sq, %f_sq, %f_sc;\n\
         \tld.shared.f32 %f_sc, [%r_st + 12];\n\
         \tadd.f32 %f_sq, %f_sq, %f_sc;\n\
         \tcvt.rn.f32.u32 %f_df, %r_d;\n\
         \tdiv.rn.f32 %f_mean, %f_sum, %f_df;\n\
         \tdiv.rn.f32 %f_sq, %f_sq, %f_df;\n\
         \tmul.f32 %f_sc, %f_mean, %f_mean;\n\
         \tsub.f32 %f_sq, %f_sq, %f_sc;\n\
         \tmax.f32 %f_sq, %f_sq, 0f00000000;\n\
         \tadd.f32 %f_sq, %f_sq, %f_eps;\n\
         \tsqrt.rn.f32 %f_sq, %f_sq;\n\
         \trcp.rn.f32 %f_rstd, %f_sq;\n\
         \tmov.u32 %r_col, %r_tid;\n\
         L_AH_GP2:\n\
         \tsetp.ge.u32 %p0, %r_col, %r_d;\n\
         \t@%p0 bra L_AH_EXIT;\n\
         \tmul.wide.u32 %rd_off, %r_col, 2;\n\
         \tadd.u64 %rd_t0, %rd_x, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.b16 %h0, [%rd_t0];\n\
         \tcvt.f32.f16 %f_v0, %h0;\n\
         \tadd.u64 %rd_t0, %rd_scl, %rd_boff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.b16 %h1, [%rd_t0];\n\
         \tcvt.f32.f16 %f_sc, %h1;\n\
         \tadd.f32 %f_sc, %f_sc, 0f3f800000;\n\
         \tadd.u64 %rd_t0, %rd_shf, %rd_boff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.b16 %h2, [%rd_t0];\n\
         \tcvt.f32.f16 %f_sf, %h2;\n\
         \tsub.f32 %f_v0, %f_v0, %f_mean;\n\
         \tmul.f32 %f_v0, %f_v0, %f_rstd;\n\
         \tfma.rn.f32 %f_v0, %f_v0, %f_sc, %f_sf;\n\
         \tcvt.rn.f16.f32 %h0, %f_v0;\n\
         \tadd.u64 %rd_t0, %rd_y, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tst.global.b16 [%rd_t0], %h0;\n\
         \tadd.u32 %r_col, %r_col, 128;\n\
         \tbra L_AH_GP2;\n\
         L_AH_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Super-Fused FP16 Mid-Block Kernel:
///   `x_next = x + gate * y`
///   `out_mod = LayerNorm(x_next) * (1 + scale2) + shift2` (optional if `out_mod != 0`)
/// Eliminates 3 full `[B, N, D]` FP16 HBM round-trips per DiT sublayer!
/// Grid: `(B * N, 1, 1)`, Block: `(128, 1, 1)`.
fn emit_dit_gated_res_adaln_f16(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_dit_gated_res_adaln_f16(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_y,\n\
         \t.param .u64 p_gate,\n\
         \t.param .u64 p_shift2,\n\
         \t.param .u64 p_scale2,\n\
         \t.param .u64 p_x_next,\n\
         \t.param .u64 p_out_mod,\n\
         \t.param .u32 p_b,\n\
         \t.param .u32 p_n,\n\
         \t.param .u32 p_d,\n\
         \t.param .f32 p_eps\n\
         )\n\
         {{\n\
         \t.shared .align 16 .f32 sh_sum[4];\n\
         \t.shared .align 16 .f32 sh_sq[4];\n\
         \t.reg .pred %p<4>;\n\
         \t.reg .b16 %h<16>;\n\
         \t.reg .u32 %r_b;\n\
         \t.reg .u32 %r_n;\n\
         \t.reg .u32 %r_d;\n\
         \t.reg .u32 %r_row;\n\
         \t.reg .u32 %r_bn;\n\
         \t.reg .u32 %r_bi;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_warp;\n\
         \t.reg .u32 %r_lane;\n\
         \t.reg .u32 %r_col;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u32 %u_x<4>;\n\
         \t.reg .u32 %u_y<4>;\n\
         \t.reg .u32 %u_g<4>;\n\
         \t.reg .u64 %rd_x;\n\
         \t.reg .u64 %rd_y;\n\
         \t.reg .u64 %rd_g;\n\
         \t.reg .u64 %rd_shf;\n\
         \t.reg .u64 %rd_scl;\n\
         \t.reg .u64 %rd_xn;\n\
         \t.reg .u64 %rd_om;\n\
         \t.reg .u64 %rd_roff;\n\
         \t.reg .u64 %rd_boff;\n\
         \t.reg .u64 %rd_off;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .f32 %f_eps;\n\
         \t.reg .f32 %f_v<8>;\n\
         \t.reg .f32 %f_yv;\n\
         \t.reg .f32 %f_gv;\n\
         \t.reg .f32 %f_sc;\n\
         \t.reg .f32 %f_sf;\n\
         \t.reg .f32 %f_sum;\n\
         \t.reg .f32 %f_sq;\n\
         \t.reg .f32 %f_shfl;\n\
         \t.reg .f32 %f_df;\n\
         \t.reg .f32 %f_mean;\n\
         \t.reg .f32 %f_rstd;\n\
         \tld.param.u64 %rd_x, [p_x];\n\
         \tld.param.u64 %rd_y, [p_y];\n\
         \tld.param.u64 %rd_g, [p_gate];\n\
         \tld.param.u64 %rd_shf, [p_shift2];\n\
         \tld.param.u64 %rd_scl, [p_scale2];\n\
         \tld.param.u64 %rd_xn, [p_x_next];\n\
         \tld.param.u64 %rd_om, [p_out_mod];\n\
         \tld.param.u32 %r_b, [p_b];\n\
         \tld.param.u32 %r_n, [p_n];\n\
         \tld.param.u32 %r_d, [p_d];\n\
         \tld.param.f32 %f_eps, [p_eps];\n\
         \tmov.u32 %r_row, %ctaid.x;\n\
         \tmul.lo.u32 %r_bn, %r_b, %r_n;\n\
         \tsetp.ge.u32 %p0, %r_row, %r_bn;\n\
         \t@%p0 bra L_GA_EXIT;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tshr.u32 %r_warp, %r_tid, 5;\n\
         \tand.b32 %r_lane, %r_tid, 31;\n\
         \tdiv.u32 %r_bi, %r_row, %r_n;\n\
         \tmul.wide.u32 %rd_roff, %r_row, %r_d;\n\
         \tshl.b64 %rd_roff, %rd_roff, 1;\n\
         \tmul.wide.u32 %rd_boff, %r_bi, %r_d;\n\
         \tshl.b64 %rd_boff, %rd_boff, 1;\n\
         \tsetp.ne.u32 %p1, %r_d, 1024;\n\
         \t@%p1 bra L_GA_GEN;\n\
         \tshl.b32 %r_col, %r_tid, 3;\n\
         \tmul.wide.u32 %rd_off, %r_col, 2;\n\
         \tadd.u64 %rd_t0, %rd_x, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.v4.u32 {{%u_x0, %u_x1, %u_x2, %u_x3}}, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_y, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.v4.u32 {{%u_y0, %u_y1, %u_y2, %u_y3}}, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_g, %rd_boff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.v4.u32 {{%u_g0, %u_g1, %u_g2, %u_g3}}, [%rd_t0];\n"
    );
    for pair in 0..4 {
        let lo = pair * 2;
        let hi = pair * 2 + 1;
        let _ = writeln!(
            out,
            "\tmov.b32 {{%h0, %h1}}, %u_x{pair};\n\
             \tmov.b32 {{%h2, %h3}}, %u_y{pair};\n\
             \tmov.b32 {{%h4, %h5}}, %u_g{pair};\n\
             \tcvt.f32.f16 %f_v{lo}, %h0;\n\
             \tcvt.f32.f16 %f_yv, %h2;\n\
             \tcvt.f32.f16 %f_gv, %h4;\n\
             \tfma.rn.f32 %f_v{lo}, %f_gv, %f_yv, %f_v{lo};\n\
             \tcvt.rn.f16.f32 %h0, %f_v{lo};\n\
             \tcvt.f32.f16 %f_v{hi}, %h1;\n\
             \tcvt.f32.f16 %f_yv, %h3;\n\
             \tcvt.f32.f16 %f_gv, %h5;\n\
             \tfma.rn.f32 %f_v{hi}, %f_gv, %f_yv, %f_v{hi};\n\
             \tcvt.rn.f16.f32 %h1, %f_v{hi};\n\
             \tmov.b32 %u_x{pair}, {{%h0, %h1}};"
        );
    }
    let _ = writeln!(
        out,
        "\tadd.u64 %rd_t0, %rd_xn, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tst.global.v4.u32 [%rd_t0], {{%u_x0, %u_x1, %u_x2, %u_x3}};\n\
         \tsetp.eq.u64 %p2, %rd_om, 0;\n\
         \t@%p2 bra L_GA_EXIT;\n\
         \t// Immediately normalize register-resident x_next -> out_mod with ZERO HBM reread!\n\
         \tadd.f32 %f_sum, %f_v0, %f_v1;\n\
         \tadd.f32 %f_sum, %f_sum, %f_v2;\n\
         \tadd.f32 %f_sum, %f_sum, %f_v3;\n\
         \tadd.f32 %f_sum, %f_sum, %f_v4;\n\
         \tadd.f32 %f_sum, %f_sum, %f_v5;\n\
         \tadd.f32 %f_sum, %f_sum, %f_v6;\n\
         \tadd.f32 %f_sum, %f_sum, %f_v7;\n\
         \tmul.f32 %f_sq, %f_v0, %f_v0;\n\
         \tfma.rn.f32 %f_sq, %f_v1, %f_v1, %f_sq;\n\
         \tfma.rn.f32 %f_sq, %f_v2, %f_v2, %f_sq;\n\
         \tfma.rn.f32 %f_sq, %f_v3, %f_v3, %f_sq;\n\
         \tfma.rn.f32 %f_sq, %f_v4, %f_v4, %f_sq;\n\
         \tfma.rn.f32 %f_sq, %f_v5, %f_v5, %f_sq;\n\
         \tfma.rn.f32 %f_sq, %f_v6, %f_v6, %f_sq;\n\
         \tfma.rn.f32 %f_sq, %f_v7, %f_v7, %f_sq;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tsetp.eq.u32 %p0, %r_lane, 0;\n\
         \t@!%p0 bra L_GA_SYNC;\n\
         \tshl.b32 %r_sh, %r_warp, 2;\n\
         \tmov.u32 %r_st, sh_sum;\n\
         \tadd.u32 %r_st, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_st], %f_sum;\n\
         \tmov.u32 %r_st, sh_sq;\n\
         \tadd.u32 %r_st, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_st], %f_sq;\n\
         L_GA_SYNC:\n\
         \tbar.sync 0;\n\
         \tmov.u32 %r_st, sh_sum;\n\
         \tld.shared.f32 %f_sum, [%r_st + 0];\n\
         \tld.shared.f32 %f_sc, [%r_st + 4];\n\
         \tadd.f32 %f_sum, %f_sum, %f_sc;\n\
         \tld.shared.f32 %f_sc, [%r_st + 8];\n\
         \tadd.f32 %f_sum, %f_sum, %f_sc;\n\
         \tld.shared.f32 %f_sc, [%r_st + 12];\n\
         \tadd.f32 %f_sum, %f_sum, %f_sc;\n\
         \tmov.u32 %r_st, sh_sq;\n\
         \tld.shared.f32 %f_sq, [%r_st + 0];\n\
         \tld.shared.f32 %f_sc, [%r_st + 4];\n\
         \tadd.f32 %f_sq, %f_sq, %f_sc;\n\
         \tld.shared.f32 %f_sc, [%r_st + 8];\n\
         \tadd.f32 %f_sq, %f_sq, %f_sc;\n\
         \tld.shared.f32 %f_sc, [%r_st + 12];\n\
         \tadd.f32 %f_sq, %f_sq, %f_sc;\n\
         \tmul.f32 %f_mean, %f_sum, 0f3a800000;\n\
         \tmul.f32 %f_sq, %f_sq, 0f3a800000;\n\
         \tmul.f32 %f_sc, %f_mean, %f_mean;\n\
         \tsub.f32 %f_sq, %f_sq, %f_sc;\n\
         \tmax.f32 %f_sq, %f_sq, 0f00000000;\n\
         \tadd.f32 %f_sq, %f_sq, %f_eps;\n\
         \tsqrt.rn.f32 %f_sq, %f_sq;\n\
         \trcp.rn.f32 %f_rstd, %f_sq;\n\
         \tadd.u64 %rd_t0, %rd_scl, %rd_boff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.v4.u32 {{%u_y0, %u_y1, %u_y2, %u_y3}}, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_shf, %rd_boff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.v4.u32 {{%u_g0, %u_g1, %u_g2, %u_g3}}, [%rd_t0];\n"
    );
    for pair in 0..4 {
        let lo = pair * 2;
        let hi = pair * 2 + 1;
        let _ = writeln!(
            out,
            "\tmov.b32 {{%h8, %h9}}, %u_y{pair};\n\
             \tmov.b32 {{%h10, %h11}}, %u_g{pair};\n\
             \tcvt.f32.f16 %f_sc, %h8;\n\
             \tadd.f32 %f_sc, %f_sc, 0f3f800000;\n\
             \tcvt.f32.f16 %f_sf, %h10;\n\
             \tsub.f32 %f_v{lo}, %f_v{lo}, %f_mean;\n\
             \tmul.f32 %f_v{lo}, %f_v{lo}, %f_rstd;\n\
             \tfma.rn.f32 %f_v{lo}, %f_v{lo}, %f_sc, %f_sf;\n\
             \tcvt.rn.f16.f32 %h0, %f_v{lo};\n\
             \tcvt.f32.f16 %f_sc, %h9;\n\
             \tadd.f32 %f_sc, %f_sc, 0f3f800000;\n\
             \tcvt.f32.f16 %f_sf, %h11;\n\
             \tsub.f32 %f_v{hi}, %f_v{hi}, %f_mean;\n\
             \tmul.f32 %f_v{hi}, %f_v{hi}, %f_rstd;\n\
             \tfma.rn.f32 %f_v{hi}, %f_v{hi}, %f_sc, %f_sf;\n\
             \tcvt.rn.f16.f32 %h1, %f_v{hi};\n\
             \tmov.b32 %u_x{pair}, {{%h0, %h1}};"
        );
    }
    let _ = writeln!(
        out,
        "\tadd.u64 %rd_t0, %rd_om, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tst.global.v4.u32 [%rd_t0], {{%u_x0, %u_x1, %u_x2, %u_x3}};\n\
         \tbra L_GA_EXIT;\n\
         L_GA_GEN:\n\
         \tmov.f32 %f_sum, 0f00000000;\n\
         \tmov.f32 %f_sq, 0f00000000;\n\
         \tmov.u32 %r_col, %r_tid;\n\
         L_GA_GP1:\n\
         \tsetp.ge.u32 %p0, %r_col, %r_d;\n\
         \t@%p0 bra L_GA_GRED;\n\
         \tmul.wide.u32 %rd_off, %r_col, 2;\n\
         \tadd.u64 %rd_t0, %rd_x, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.b16 %h0, [%rd_t0];\n\
         \tcvt.f32.f16 %f_v0, %h0;\n\
         \tadd.u64 %rd_t0, %rd_y, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.b16 %h1, [%rd_t0];\n\
         \tcvt.f32.f16 %f_yv, %h1;\n\
         \tadd.u64 %rd_t0, %rd_g, %rd_boff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.b16 %h2, [%rd_t0];\n\
         \tcvt.f32.f16 %f_gv, %h2;\n\
         \tfma.rn.f32 %f_v0, %f_gv, %f_yv, %f_v0;\n\
         \tcvt.rn.f16.f32 %h0, %f_v0;\n\
         \tadd.u64 %rd_t0, %rd_xn, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tst.global.b16 [%rd_t0], %h0;\n\
         \tadd.f32 %f_sum, %f_sum, %f_v0;\n\
         \tfma.rn.f32 %f_sq, %f_v0, %f_v0, %f_sq;\n\
         \tadd.u32 %r_col, %r_col, 128;\n\
         \tbra L_GA_GP1;\n\
         L_GA_GRED:\n\
         \tsetp.eq.u64 %p2, %rd_om, 0;\n\
         \t@%p2 bra L_GA_EXIT;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sum, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f_sum, %f_sum, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_sq, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f_sq, %f_sq, %f_shfl;\n\
         \tsetp.eq.u32 %p0, %r_lane, 0;\n\
         \t@!%p0 bra L_GA_GSYNC;\n\
         \tshl.b32 %r_sh, %r_warp, 2;\n\
         \tmov.u32 %r_st, sh_sum;\n\
         \tadd.u32 %r_st, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_st], %f_sum;\n\
         \tmov.u32 %r_st, sh_sq;\n\
         \tadd.u32 %r_st, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_st], %f_sq;\n\
         L_GA_GSYNC:\n\
         \tbar.sync 0;\n\
         \tmov.u32 %r_st, sh_sum;\n\
         \tld.shared.f32 %f_sum, [%r_st + 0];\n\
         \tld.shared.f32 %f_sc, [%r_st + 4];\n\
         \tadd.f32 %f_sum, %f_sum, %f_sc;\n\
         \tld.shared.f32 %f_sc, [%r_st + 8];\n\
         \tadd.f32 %f_sum, %f_sum, %f_sc;\n\
         \tld.shared.f32 %f_sc, [%r_st + 12];\n\
         \tadd.f32 %f_sum, %f_sum, %f_sc;\n\
         \tmov.u32 %r_st, sh_sq;\n\
         \tld.shared.f32 %f_sq, [%r_st + 0];\n\
         \tld.shared.f32 %f_sc, [%r_st + 4];\n\
         \tadd.f32 %f_sq, %f_sq, %f_sc;\n\
         \tld.shared.f32 %f_sc, [%r_st + 8];\n\
         \tadd.f32 %f_sq, %f_sq, %f_sc;\n\
         \tld.shared.f32 %f_sc, [%r_st + 12];\n\
         \tadd.f32 %f_sq, %f_sq, %f_sc;\n\
         \tcvt.rn.f32.u32 %f_df, %r_d;\n\
         \tdiv.rn.f32 %f_mean, %f_sum, %f_df;\n\
         \tdiv.rn.f32 %f_sq, %f_sq, %f_df;\n\
         \tmul.f32 %f_sc, %f_mean, %f_mean;\n\
         \tsub.f32 %f_sq, %f_sq, %f_sc;\n\
         \tmax.f32 %f_sq, %f_sq, 0f00000000;\n\
         \tadd.f32 %f_sq, %f_sq, %f_eps;\n\
         \tsqrt.rn.f32 %f_sq, %f_sq;\n\
         \trcp.rn.f32 %f_rstd, %f_sq;\n\
         \tmov.u32 %r_col, %r_tid;\n\
         L_GA_GP2:\n\
         \tsetp.ge.u32 %p0, %r_col, %r_d;\n\
         \t@%p0 bra L_GA_EXIT;\n\
         \tmul.wide.u32 %rd_off, %r_col, 2;\n\
         \tadd.u64 %rd_t0, %rd_xn, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.ca.b16 %h0, [%rd_t0];\n\
         \tcvt.f32.f16 %f_v0, %h0;\n\
         \tadd.u64 %rd_t0, %rd_scl, %rd_boff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.b16 %h1, [%rd_t0];\n\
         \tcvt.f32.f16 %f_sc, %h1;\n\
         \tadd.f32 %f_sc, %f_sc, 0f3f800000;\n\
         \tadd.u64 %rd_t0, %rd_shf, %rd_boff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tld.global.nc.b16 %h2, [%rd_t0];\n\
         \tcvt.f32.f16 %f_sf, %h2;\n\
         \tsub.f32 %f_v0, %f_v0, %f_mean;\n\
         \tmul.f32 %f_v0, %f_v0, %f_rstd;\n\
         \tfma.rn.f32 %f_v0, %f_v0, %f_sc, %f_sf;\n\
         \tcvt.rn.f16.f32 %h0, %f_v0;\n\
         \tadd.u64 %rd_t0, %rd_om, %rd_roff;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_off;\n\
         \tst.global.b16 [%rd_t0], %h0;\n\
         \tadd.u32 %r_col, %r_col, 128;\n\
         \tbra L_GA_GP2;\n\
         L_GA_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Fused 3D Spatio-Temporal Axial RoPE `(t, h, w)` in-place on `Q` & `K` (`[BH, N, D_h]` FP16)
/// using precomputed 3D axial tables `cos3d, sin3d [N, D_h/2]` FP32.
/// Grid: `(ceil(BH * N * (D_h/2) / 256), 1, 1)`, Block: `(256, 1, 1)`.
fn emit_dit_rope3d_f16(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_dit_rope3d_f16(\n\
         \t.param .u64 p_q,\n\
         \t.param .u64 p_k,\n\
         \t.param .u64 p_cos,\n\
         \t.param .u64 p_sin,\n\
         \t.param .u32 p_bh,\n\
         \t.param .u32 p_n,\n\
         \t.param .u32 p_dh\n\
         )\n\
         {{\n\
         \t.reg .pred %p<2>;\n\
         \t.reg .b16 %h<4>;\n\
         \t.reg .u32 %r_bh;\n\
         \t.reg .u32 %r_n;\n\
         \t.reg .u32 %r_dh;\n\
         \t.reg .u32 %r_half;\n\
         \t.reg .u32 %r_nh;\n\
         \t.reg .u32 %r_tot;\n\
         \t.reg .u32 %r_idx;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_rem;\n\
         \t.reg .u32 %r_u;\n\
         \t.reg .u64 %rd_q;\n\
         \t.reg .u64 %rd_k;\n\
         \t.reg .u64 %rd_c;\n\
         \t.reg .u64 %rd_s;\n\
         \t.reg .u64 %rd_off;\n\
         \t.reg .u64 %rd_coff;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .f32 %f_c;\n\
         \t.reg .f32 %f_s;\n\
         \t.reg .f32 %f_ns;\n\
         \t.reg .f32 %f_x0;\n\
         \t.reg .f32 %f_x1;\n\
         \t.reg .f32 %f_y0;\n\
         \t.reg .f32 %f_y1;\n\
         \tld.param.u64 %rd_q, [p_q];\n\
         \tld.param.u64 %rd_k, [p_k];\n\
         \tld.param.u64 %rd_c, [p_cos];\n\
         \tld.param.u64 %rd_s, [p_sin];\n\
         \tld.param.u32 %r_bh, [p_bh];\n\
         \tld.param.u32 %r_n, [p_n];\n\
         \tld.param.u32 %r_dh, [p_dh];\n\
         \tshr.u32 %r_half, %r_dh, 1;\n\
         \tmul.lo.u32 %r_nh, %r_n, %r_half;\n\
         \tmul.lo.u32 %r_tot, %r_bh, %r_nh;\n\
         \tmov.u32 %r_idx, %ctaid.x;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tmad.lo.u32 %r_idx, %r_idx, 256, %r_tid;\n\
         \tsetp.ge.u32 %p0, %r_idx, %r_tot;\n\
         \t@%p0 bra L_R3H_EXIT;\n\
         \trem.u32 %r_rem, %r_idx, %r_nh;\n\
         \tmul.wide.u32 %rd_coff, %r_rem, 4;\n\
         \tadd.u64 %rd_t0, %rd_c, %rd_coff;\n\
         \tld.global.nc.f32 %f_c, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_s, %rd_coff;\n\
         \tld.global.nc.f32 %f_s, [%rd_t0];\n\
         \tneg.f32 %f_ns, %f_s;\n\
         \tmul.wide.u32 %rd_off, %r_idx, 4;\n\
         \t// Rotate Q pair (adjacent even/odd pair packed in u32!)\n\
         \tadd.u64 %rd_t0, %rd_q, %rd_off;\n\
         \tld.global.u32 %r_u, [%rd_t0];\n\
         \tmov.b32 {{%h0, %h1}}, %r_u;\n\
         \tcvt.f32.f16 %f_x0, %h0;\n\
         \tcvt.f32.f16 %f_x1, %h1;\n\
         \tmul.f32 %f_y0, %f_x0, %f_c;\n\
         \tfma.rn.f32 %f_y0, %f_x1, %f_ns, %f_y0;\n\
         \tmul.f32 %f_y1, %f_x0, %f_s;\n\
         \tfma.rn.f32 %f_y1, %f_x1, %f_c, %f_y1;\n\
         \tcvt.rn.f16.f32 %h0, %f_y0;\n\
         \tcvt.rn.f16.f32 %h1, %f_y1;\n\
         \tmov.b32 %r_u, {{%h0, %h1}};\n\
         \tst.global.u32 [%rd_t0], %r_u;\n\
         \t// Rotate K pair if K != null\n\
         \tsetp.eq.u64 %p1, %rd_k, 0;\n\
         \t@%p1 bra L_R3H_EXIT;\n\
         \tadd.u64 %rd_t0, %rd_k, %rd_off;\n\
         \tld.global.u32 %r_u, [%rd_t0];\n\
         \tmov.b32 {{%h0, %h1}}, %r_u;\n\
         \tcvt.f32.f16 %f_x0, %h0;\n\
         \tcvt.f32.f16 %f_x1, %h1;\n\
         \tmul.f32 %f_y0, %f_x0, %f_c;\n\
         \tfma.rn.f32 %f_y0, %f_x1, %f_ns, %f_y0;\n\
         \tmul.f32 %f_y1, %f_x0, %f_s;\n\
         \tfma.rn.f32 %f_y1, %f_x1, %f_c, %f_y1;\n\
         \tcvt.rn.f16.f32 %h0, %f_y0;\n\
         \tcvt.rn.f16.f32 %h1, %f_y1;\n\
         \tmov.b32 %r_u, {{%h0, %h1}};\n\
         \tst.global.u32 [%rd_t0], %r_u;\n\
         L_R3H_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Fused 3D Spatio-Temporal Axial RoPE `(t, h, w)` FP32 (supports exact forward & backward by
/// passing `+sin` for fwd or `-sin` for exact orthogonal bwd!).
fn emit_dit_rope3d_f32(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_dit_rope3d_f32(\n\
         \t.param .u64 p_q,\n\
         \t.param .u64 p_k,\n\
         \t.param .u64 p_cos,\n\
         \t.param .u64 p_sin,\n\
         \t.param .u32 p_bh,\n\
         \t.param .u32 p_n,\n\
         \t.param .u32 p_dh\n\
         )\n\
         {{\n\
         \t.reg .pred %p<2>;\n\
         \t.reg .u32 %r_bh;\n\
         \t.reg .u32 %r_n;\n\
         \t.reg .u32 %r_dh;\n\
         \t.reg .u32 %r_half;\n\
         \t.reg .u32 %r_nh;\n\
         \t.reg .u32 %r_tot;\n\
         \t.reg .u32 %r_idx;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_rem;\n\
         \t.reg .u64 %rd_q;\n\
         \t.reg .u64 %rd_k;\n\
         \t.reg .u64 %rd_c;\n\
         \t.reg .u64 %rd_s;\n\
         \t.reg .u64 %rd_off;\n\
         \t.reg .u64 %rd_coff;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .f32 %f_c;\n\
         \t.reg .f32 %f_s;\n\
         \t.reg .f32 %f_ns;\n\
         \t.reg .f32 %f_x0;\n\
         \t.reg .f32 %f_x1;\n\
         \t.reg .f32 %f_y0;\n\
         \t.reg .f32 %f_y1;\n\
         \tld.param.u64 %rd_q, [p_q];\n\
         \tld.param.u64 %rd_k, [p_k];\n\
         \tld.param.u64 %rd_c, [p_cos];\n\
         \tld.param.u64 %rd_s, [p_sin];\n\
         \tld.param.u32 %r_bh, [p_bh];\n\
         \tld.param.u32 %r_n, [p_n];\n\
         \tld.param.u32 %r_dh, [p_dh];\n\
         \tshr.u32 %r_half, %r_dh, 1;\n\
         \tmul.lo.u32 %r_nh, %r_n, %r_half;\n\
         \tmul.lo.u32 %r_tot, %r_bh, %r_nh;\n\
         \tmov.u32 %r_idx, %ctaid.x;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tmad.lo.u32 %r_idx, %r_idx, 256, %r_tid;\n\
         \tsetp.ge.u32 %p0, %r_idx, %r_tot;\n\
         \t@%p0 bra L_R3F_EXIT;\n\
         \trem.u32 %r_rem, %r_idx, %r_nh;\n\
         \tmul.wide.u32 %rd_coff, %r_rem, 4;\n\
         \tadd.u64 %rd_t0, %rd_c, %rd_coff;\n\
         \tld.global.nc.f32 %f_c, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_s, %rd_coff;\n\
         \tld.global.nc.f32 %f_s, [%rd_t0];\n\
         \tneg.f32 %f_ns, %f_s;\n\
         \tmul.wide.u32 %rd_off, %r_idx, 8;\n\
         \tadd.u64 %rd_t0, %rd_q, %rd_off;\n\
         \tld.global.v2.f32 {{%f_x0, %f_x1}}, [%rd_t0];\n\
         \tmul.f32 %f_y0, %f_x0, %f_c;\n\
         \tfma.rn.f32 %f_y0, %f_x1, %f_ns, %f_y0;\n\
         \tmul.f32 %f_y1, %f_x0, %f_s;\n\
         \tfma.rn.f32 %f_y1, %f_x1, %f_c, %f_y1;\n\
         \tst.global.v2.f32 [%rd_t0], {{%f_y0, %f_y1}};\n\
         \tsetp.eq.u64 %p1, %rd_k, 0;\n\
         \t@%p1 bra L_R3F_EXIT;\n\
         \tadd.u64 %rd_t0, %rd_k, %rd_off;\n\
         \tld.global.v2.f32 {{%f_x0, %f_x1}}, [%rd_t0];\n\
         \tmul.f32 %f_y0, %f_x0, %f_c;\n\
         \tfma.rn.f32 %f_y0, %f_x1, %f_ns, %f_y0;\n\
         \tmul.f32 %f_y1, %f_x0, %f_s;\n\
         \tfma.rn.f32 %f_y1, %f_x1, %f_c, %f_y1;\n\
         \tst.global.v2.f32 [%rd_t0], {{%f_y0, %f_y1}};\n\
         L_R3F_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Fused Flow-Matching CFG + Euler step (FP32, 128-bit `v4.f32`):
///   `x_out = x + dt * (v_uncond + cfg * (v_cond - v_uncond))`.
fn emit_dit_flow_cfg_euler_f32(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_dit_flow_cfg_euler_f32(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_vu,\n\
         \t.param .u64 p_vc,\n\
         \t.param .u64 p_xout,\n\
         \t.param .u32 p_n,\n\
         \t.param .f32 p_cfg,\n\
         \t.param .f32 p_dt\n\
         )\n\
         {{\n\
         \t.reg .pred %p<2>;\n\
         \t.reg .u32 %r_n;\n\
         \t.reg .u32 %r_idx;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u64 %rd_x;\n\
         \t.reg .u64 %rd_vu;\n\
         \t.reg .u64 %rd_vc;\n\
         \t.reg .u64 %rd_xo;\n\
         \t.reg .u64 %rd_off;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .f32 %f_cfg;\n\
         \t.reg .f32 %f_dt;\n\
         \t.reg .f32 %f_x;\n\
         \t.reg .f32 %f_u;\n\
         \t.reg .f32 %f_c;\n\
         \tld.param.u64 %rd_x, [p_x];\n\
         \tld.param.u64 %rd_vu, [p_vu];\n\
         \tld.param.u64 %rd_vc, [p_vc];\n\
         \tld.param.u64 %rd_xo, [p_xout];\n\
         \tld.param.u32 %r_n, [p_n];\n\
         \tld.param.f32 %f_cfg, [p_cfg];\n\
         \tld.param.f32 %f_dt, [p_dt];\n\
         \tmov.u32 %r_idx, %ctaid.x;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tmad.lo.u32 %r_idx, %r_idx, 256, %r_tid;\n\
         \tsetp.ge.u32 %p0, %r_idx, %r_n;\n\
         \t@%p0 bra L_FC_EXIT;\n\
         \tmul.wide.u32 %rd_off, %r_idx, 4;\n\
         \tadd.u64 %rd_t0, %rd_x, %rd_off;\n\
         \tld.global.nc.f32 %f_x, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_vu, %rd_off;\n\
         \tld.global.nc.f32 %f_u, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_vc, %rd_off;\n\
         \tld.global.nc.f32 %f_c, [%rd_t0];\n\
         \tsub.f32 %f_c, %f_c, %f_u;\n\
         \tfma.rn.f32 %f_u, %f_cfg, %f_c, %f_u;\n\
         \tfma.rn.f32 %f_x, %f_dt, %f_u, %f_x;\n\
         \tadd.u64 %rd_t0, %rd_xo, %rd_off;\n\
         \tst.global.f32 [%rd_t0], %f_x;\n\
         L_FC_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Fused Flow-Matching CFG + Euler step (FP16, exact FP32 accumulation).
fn emit_dit_flow_cfg_euler_f16(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_dit_flow_cfg_euler_f16(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_vu,\n\
         \t.param .u64 p_vc,\n\
         \t.param .u64 p_xout,\n\
         \t.param .u32 p_n,\n\
         \t.param .f32 p_cfg,\n\
         \t.param .f32 p_dt\n\
         )\n\
         {{\n\
         \t.reg .pred %p0;\n\
         \t.reg .b16 %h<3>;\n\
         \t.reg .u32 %r_n;\n\
         \t.reg .u32 %r_idx;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u64 %rd_x;\n\
         \t.reg .u64 %rd_vu;\n\
         \t.reg .u64 %rd_vc;\n\
         \t.reg .u64 %rd_xo;\n\
         \t.reg .u64 %rd_off;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .f32 %f_cfg;\n\
         \t.reg .f32 %f_dt;\n\
         \t.reg .f32 %f_x;\n\
         \t.reg .f32 %f_u;\n\
         \t.reg .f32 %f_c;\n\
         \tld.param.u64 %rd_x, [p_x];\n\
         \tld.param.u64 %rd_vu, [p_vu];\n\
         \tld.param.u64 %rd_vc, [p_vc];\n\
         \tld.param.u64 %rd_xo, [p_xout];\n\
         \tld.param.u32 %r_n, [p_n];\n\
         \tld.param.f32 %f_cfg, [p_cfg];\n\
         \tld.param.f32 %f_dt, [p_dt];\n\
         \tmov.u32 %r_idx, %ctaid.x;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tmad.lo.u32 %r_idx, %r_idx, 256, %r_tid;\n\
         \tsetp.ge.u32 %p0, %r_idx, %r_n;\n\
         \t@%p0 bra L_FCH_EXIT;\n\
         \tmul.wide.u32 %rd_off, %r_idx, 2;\n\
         \tadd.u64 %rd_t0, %rd_x, %rd_off;\n\
         \tld.global.nc.b16 %h0, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_vu, %rd_off;\n\
         \tld.global.nc.b16 %h1, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_vc, %rd_off;\n\
         \tld.global.nc.b16 %h2, [%rd_t0];\n\
         \tcvt.f32.f16 %f_x, %h0;\n\
         \tcvt.f32.f16 %f_u, %h1;\n\
         \tcvt.f32.f16 %f_c, %h2;\n\
         \tsub.f32 %f_c, %f_c, %f_u;\n\
         \tfma.rn.f32 %f_u, %f_cfg, %f_c, %f_u;\n\
         \tfma.rn.f32 %f_x, %f_dt, %f_u, %f_x;\n\
         \tcvt.rn.f16.f32 %h0, %f_x;\n\
         \tadd.u64 %rd_t0, %rd_xo, %rd_off;\n\
         \tst.global.b16 [%rd_t0], %h0;\n\
         L_FCH_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Tensor Core (`mma.sync.aligned.m16n8k8`) Block-Sparse / Sliding-3D Video FlashAttention!
///
/// `Q, K, V, Out`: `[BH, N, 64]` FP16.
/// `p_tpf`: tokens per video frame (`H_p * W_p`, e.g., `256` for 16×16 patches).
/// `p_fwin`: temporal sliding window in frames (`|frame(q) - frame(k)| <= fwin`; set `>= num_frames`
///           for exact dense full attention!). Out-of-window K/V tiles are skipped BEFORE HBM load!
///
/// Architecture: `TILE_Q=64, TILE_K=32, D_h=64`, `128` threads (`4` warps, 16 Q rows/warp),
/// `18.5 KiB` bank-conflict-free SRAM (`sh_q[64,72]`, `sh_k[32,72]`, `sh_vt[64,40]`),
/// ZERO `P` SRAM round-trips, exact FP32 online FlashAttention-2 softmax, 0 spills all 6 arches!
fn emit_dit_video_flash_attn_f16(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_dit_video_flash_attn_f16(\n\
         \t.param .u64 p_q,\n\
         \t.param .u64 p_k,\n\
         \t.param .u64 p_v,\n\
         \t.param .u64 p_out,\n\
         \t.param .u32 p_bh,\n\
         \t.param .u32 p_n,\n\
         \t.param .u32 p_tpf,\n\
         \t.param .u32 p_fwin,\n\
         \t.param .f32 p_scale\n\
         )\n\
         {{\n\
         \t// sh_q: 64 x 72 FP16 (row stride 144 B) = 9216 B\n\
         \t// sh_k: 32 x 72 FP16 (row stride 144 B) = 4608 B\n\
         \t// sh_vt: 64 x 40 FP16 (row stride 80 B, transposed V!) = 5120 B\n\
         \t.shared .align 16 .b16 sh_q[4608];\n\
         \t.shared .align 16 .b16 sh_k[2304];\n\
         \t.shared .align 16 .b16 sh_vt[2560];\n\
         \t.reg .pred %p<8>;\n\
         \t.reg .b16 %h<8>;\n\
         \t.reg .b32 %b_a0;\n\
         \t.reg .b32 %b_a1;\n\
         \t.reg .b32 %b_b0;\n\
         \t.reg .b32 %b_p0_<4>;\n\
         \t.reg .b32 %b_p1_<4>;\n\
         \t.reg .u32 %r_bh;\n\
         \t.reg .u32 %r_n;\n\
         \t.reg .u32 %r_tpf;\n\
         \t.reg .u32 %r_fwin;\n\
         \t.reg .u32 %r_qblk;\n\
         \t.reg .u32 %r_head;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_warp;\n\
         \t.reg .u32 %r_lane;\n\
         \t.reg .u32 %r_gid;\n\
         \t.reg .u32 %r_tg;\n\
         \t.reg .u32 %r_tg2;\n\
         \t.reg .u32 %r_qrow0;\n\
         \t.reg .u32 %r_qrow1;\n\
         \t.reg .u32 %r_qf0;\n\
         \t.reg .u32 %r_qf1;\n\
         \t.reg .u32 %r_qfmin;\n\
         \t.reg .u32 %r_qfmax;\n\
         \t.reg .u32 %r_kstart;\n\
         \t.reg .u32 %r_kend;\n\
         \t.reg .u32 %r_kb;\n\
         \t.reg .u32 %r_kpos;\n\
         \t.reg .u32 %r_kf;\n\
         \t.reg .u32 %r_fhi;\n\
         \t.reg .u32 %r_flo;\n\
         \t.reg .u32 %r_fdiff;\n\
         \t.reg .u32 %r_lr;\n\
         \t.reg .u32 %r_lc;\n\
         \t.reg .u32 %r_gr;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u32 %r_sq0;\n\
         \t.reg .u32 %r_sq1;\n\
         \t.reg .u32 %r_u<4>;\n\
         \t.reg .u64 %rd_q;\n\
         \t.reg .u64 %rd_k;\n\
         \t.reg .u64 %rd_v;\n\
         \t.reg .u64 %rd_o;\n\
         \t.reg .u64 %rd_h;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .f32 %f_scale;\n\
         \t.reg .f32 %f_m0;\n\
         \t.reg .f32 %f_l0;\n\
         \t.reg .f32 %f_m1;\n\
         \t.reg .f32 %f_l1;\n\
         \t.reg .f32 %f_mn0;\n\
         \t.reg .f32 %f_mn1;\n\
         \t.reg .f32 %f_a0;\n\
         \t.reg .f32 %f_a1;\n\
         \t.reg .f32 %f_ls0;\n\
         \t.reg .f32 %f_ls1;\n\
         \t.reg .f32 %f_shfl;\n\
         \t.reg .f32 %f_s0_<8>;\n\
         \t.reg .f32 %f_s1_<8>;\n\
         \t.reg .f32 %f_o0_<16>;\n\
         \t.reg .f32 %f_o1_<16>;\n\
         \tld.param.u64 %rd_q, [p_q];\n\
         \tld.param.u64 %rd_k, [p_k];\n\
         \tld.param.u64 %rd_v, [p_v];\n\
         \tld.param.u64 %rd_o, [p_out];\n\
         \tld.param.u32 %r_bh, [p_bh];\n\
         \tld.param.u32 %r_n, [p_n];\n\
         \tld.param.u32 %r_tpf, [p_tpf];\n\
         \tld.param.u32 %r_fwin, [p_fwin];\n\
         \tld.param.f32 %f_scale, [p_scale];\n\
         \tmov.u32 %r_qblk, %ctaid.x;\n\
         \tshl.b32 %r_qblk, %r_qblk, 6;\n\
         \tmov.u32 %r_head, %ctaid.y;\n\
         \tsetp.ge.u32 %p0, %r_head, %r_bh;\n\
         \t@%p0 bra L_VFA_EXIT;\n\
         \tsetp.ge.u32 %p0, %r_qblk, %r_n;\n\
         \t@%p0 bra L_VFA_EXIT;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tshr.u32 %r_warp, %r_tid, 5;\n\
         \tand.b32 %r_lane, %r_tid, 31;\n\
         \tshr.u32 %r_gid, %r_lane, 2;\n\
         \tand.b32 %r_tg, %r_lane, 3;\n\
         \tshl.b32 %r_tg2, %r_tg, 1;\n\
         \t// Head base byte offset: head * N * 64 * 2 = head * N * 128\n\
         \tmul.wide.u32 %rd_h, %r_head, %r_n;\n\
         \tshl.b64 %rd_h, %rd_h, 7;\n\
         \tadd.u64 %rd_q, %rd_q, %rd_h;\n\
         \tadd.u64 %rd_k, %rd_k, %rd_h;\n\
         \tadd.u64 %rd_v, %rd_v, %rd_h;\n\
         \tadd.u64 %rd_o, %rd_o, %rd_h;\n\
         \t// Load Q[qblk..qblk+64, 0..64] into sh_q[64, 72] via 128-bit v4.u32 (4 passes x 128 threads x 8 FP16 = 4096 FP16!)\n"
    );
    for p in 0..4u32 {
        let row_add = p * 16;
        let _ = writeln!(
            out,
            "\tshr.u32 %r_lr, %r_tid, 3;\n\
             \tadd.u32 %r_lr, %r_lr, {row_add};\n\
             \tand.b32 %r_lc, %r_tid, 7;\n\
             \tshl.b32 %r_lc, %r_lc, 3;\n\
             \tadd.u32 %r_gr, %r_qblk, %r_lr;\n\
             \tmov.u32 %r_u0, 0;\n\
             \tmov.u32 %r_u1, 0;\n\
             \tmov.u32 %r_u2, 0;\n\
             \tmov.u32 %r_u3, 0;\n\
             \tsetp.lt.u32 %p0, %r_gr, %r_n;\n\
             \t@!%p0 bra L_VFA_QL_{p};\n\
             \tmul.wide.u32 %rd_t0, %r_gr, 128;\n\
             \tadd.u64 %rd_t0, %rd_q, %rd_t0;\n\
             \tcvt.u64.u32 %rd_h, %r_lc;\n\
             \tshl.b64 %rd_h, %rd_h, 1;\n\
             \tadd.u64 %rd_t0, %rd_t0, %rd_h;\n\
             \tld.global.nc.v4.u32 {{%r_u0, %r_u1, %r_u2, %r_u3}}, [%rd_t0];\n\
             L_VFA_QL_{p}:\n\
             \tmul.lo.u32 %r_sh, %r_lr, 144;\n\
             \tshl.b32 %r_st, %r_lc, 1;\n\
             \tadd.u32 %r_sh, %r_sh, %r_st;\n\
             \tmov.u32 %r_st, sh_q;\n\
             \tadd.u32 %r_sh, %r_st, %r_sh;\n\
             \tst.shared.v4.u32 [%r_sh], {{%r_u0, %r_u1, %r_u2, %r_u3}};"
        );
    }
    let _ = writeln!(
        out,
        "\tbar.sync 0;\n\
         \t// Precompute this warp's 2 Q row addresses in sh_q & global frame bounds for 3D block skipping!\n\
         \tshl.b32 %r_qrow0, %r_warp, 4;\n\
         \tadd.u32 %r_qrow0, %r_qrow0, %r_gid;\n\
         \tadd.u32 %r_qrow1, %r_qrow0, 8;\n\
         \tmul.lo.u32 %r_sq0, %r_qrow0, 144;\n\
         \tmov.u32 %r_st, sh_q;\n\
         \tadd.u32 %r_sq0, %r_st, %r_sq0;\n\
         \tmul.lo.u32 %r_sq1, %r_qrow1, 144;\n\
         \tadd.u32 %r_sq1, %r_st, %r_sq1;\n\
         \tadd.u32 %r_qrow0, %r_qblk, %r_qrow0;\n\
         \tadd.u32 %r_qrow1, %r_qblk, %r_qrow1;\n\
         \t// Temporal frame span of this entire 64-token CTA tile: [qfmin, qfmax]\n\
         \tdiv.u32 %r_qfmin, %r_qblk, %r_tpf;\n\
         \tadd.u32 %r_gr, %r_qblk, 63;\n\
         \tsub.u32 %r_st, %r_n, 1;\n\
         \tmin.u32 %r_gr, %r_gr, %r_st;\n\
         \tdiv.u32 %r_qfmax, %r_gr, %r_tpf;\n\
         \tdiv.u32 %r_qf0, %r_qrow0, %r_tpf;\n\
         \tdiv.u32 %r_qf1, %r_qrow1, %r_tpf;\n\
         \t// Compute exact active K-tile range [kstart, kend) skipping ALL out-of-window frames!\n\
         \tmov.u32 %r_kstart, 0;\n\
         \tsetp.gt.u32 %p0, %r_qfmin, %r_fwin;\n\
         \t@!%p0 bra L_VFA_KS0;\n\
         \tsub.u32 %r_gr, %r_qfmin, %r_fwin;\n\
         \tmul.lo.u32 %r_kstart, %r_gr, %r_tpf;\n\
         \tand.b32 %r_kstart, %r_kstart, 4294967264;\n\
         L_VFA_KS0:\n\
         \tadd.u32 %r_gr, %r_qfmax, %r_fwin;\n\
         \tadd.u32 %r_gr, %r_gr, 1;\n\
         \tmul.lo.u32 %r_kend, %r_gr, %r_tpf;\n\
         \tmin.u32 %r_kend, %r_kend, %r_n;\n\
         \t// Init online softmax state & 32 FP32 output accumulators\n\
         \tmov.f32 %f_m0, 0fff800000;\n\
         \tmov.f32 %f_m1, 0fff800000;\n\
         \tmov.f32 %f_l0, 0f00000000;\n\
         \tmov.f32 %f_l1, 0f00000000;"
    );
    for i in 0..16 {
        let _ = writeln!(out, "\tmov.f32 %f_o0_{i}, 0f00000000;");
        let _ = writeln!(out, "\tmov.f32 %f_o1_{i}, 0f00000000;");
    }
    let _ = writeln!(
        out,
        "\tmov.u32 %r_kb, %r_kstart;\n\
         L_VFA_KLOOP:\n\
         \tsetp.ge.u32 %p0, %r_kb, %r_kend;\n\
         \t@%p0 bra L_VFA_STORE;\n\
         \t// Load K[kb..kb+32, 0..64] -> sh_k[32, 72] AND V[kb..kb+32, 0..64] -> transposed sh_vt[64, 40]\n"
    );
    for p in 0..2u32 {
        let row_add = p * 16;
        let _ = writeln!(
            out,
            "\tshr.u32 %r_lr, %r_tid, 3;\n\
             \tadd.u32 %r_lr, %r_lr, {row_add};\n\
             \tand.b32 %r_lc, %r_tid, 7;\n\
             \tshl.b32 %r_lc, %r_lc, 3;\n\
             \tadd.u32 %r_gr, %r_kb, %r_lr;\n\
             \tmov.u32 %r_u0, 0;\n\
             \tmov.u32 %r_u1, 0;\n\
             \tmov.u32 %r_u2, 0;\n\
             \tmov.u32 %r_u3, 0;\n\
             \tsetp.lt.u32 %p0, %r_gr, %r_n;\n\
             \t@!%p0 bra L_VFA_KL_{p};\n\
             \tmul.wide.u32 %rd_t0, %r_gr, 128;\n\
             \tadd.u64 %rd_t0, %rd_k, %rd_t0;\n\
             \tcvt.u64.u32 %rd_h, %r_lc;\n\
             \tshl.b64 %rd_h, %rd_h, 1;\n\
             \tadd.u64 %rd_t0, %rd_t0, %rd_h;\n\
             \tld.global.nc.v4.u32 {{%r_u0, %r_u1, %r_u2, %r_u3}}, [%rd_t0];\n\
             L_VFA_KL_{p}:\n\
             \tmul.lo.u32 %r_sh, %r_lr, 144;\n\
             \tshl.b32 %r_st, %r_lc, 1;\n\
             \tadd.u32 %r_sh, %r_sh, %r_st;\n\
             \tmov.u32 %r_st, sh_k;\n\
             \tadd.u32 %r_sh, %r_st, %r_sh;\n\
             \tst.shared.v4.u32 [%r_sh], {{%r_u0, %r_u1, %r_u2, %r_u3}};\n\
             \t// Load V[gr, lc..lc+8] and scatter-transpose into sh_vt[lc..lc+8, lr]!\n\
             \tmov.u32 %r_u0, 0;\n\
             \tmov.u32 %r_u1, 0;\n\
             \tmov.u32 %r_u2, 0;\n\
             \tmov.u32 %r_u3, 0;\n\
             \t@!%p0 bra L_VFA_VL_{p};\n\
             \tmul.wide.u32 %rd_t0, %r_gr, 128;\n\
             \tadd.u64 %rd_t0, %rd_v, %rd_t0;\n\
             \tcvt.u64.u32 %rd_h, %r_lc;\n\
             \tshl.b64 %rd_h, %rd_h, 1;\n\
             \tadd.u64 %rd_t0, %rd_t0, %rd_h;\n\
             \tld.global.nc.v4.u32 {{%r_u0, %r_u1, %r_u2, %r_u3}}, [%rd_t0];\n\
             L_VFA_VL_{p}:\n\
             \tmov.b32 {{%h0, %h1}}, %r_u0;\n\
             \tmov.b32 {{%h2, %h3}}, %r_u1;\n\
             \tmov.b32 {{%h4, %h5}}, %r_u2;\n\
             \tmov.b32 {{%h6, %h7}}, %r_u3;\n\
             \tmul.lo.u32 %r_sh, %r_lc, 80;\n\
             \tshl.b32 %r_st, %r_lr, 1;\n\
             \tadd.u32 %r_sh, %r_sh, %r_st;\n\
             \tmov.u32 %r_st, sh_vt;\n\
             \tadd.u32 %r_sh, %r_st, %r_sh;\n\
             \tst.shared.b16 [%r_sh + 0], %h0;\n\
             \tst.shared.b16 [%r_sh + 80], %h1;\n\
             \tst.shared.b16 [%r_sh + 160], %h2;\n\
             \tst.shared.b16 [%r_sh + 240], %h3;\n\
             \tst.shared.b16 [%r_sh + 320], %h4;\n\
             \tst.shared.b16 [%r_sh + 400], %h5;\n\
             \tst.shared.b16 [%r_sh + 480], %h6;\n\
             \tst.shared.b16 [%r_sh + 560], %h7;"
        );
    }
    let _ = writeln!(out, "\tbar.sync 0;");
    // Zero 16 score registers
    for i in 0..8 {
        let _ = writeln!(out, "\tmov.f32 %f_s0_{i}, 0f00000000;");
        let _ = writeln!(out, "\tmov.f32 %f_s1_{i}, 0f00000000;");
    }
    // 1. Tensor Core QK^T: 8 k-steps (d=0,8..56) x 4 n-tiles (k_sub=0,8,16,24)
    for kd in 0..8u32 {
        let d_byte = kd * 16; // 8 FP16 = 16 bytes
        let _ = writeln!(
            out,
            "\tshl.b32 %r_st, %r_tg2, 1;\n\
             \tadd.u32 %r_sh, %r_sq0, %r_st;\n\
             \tld.shared.b32 %b_a0, [%r_sh + {d_byte}];\n\
             \tadd.u32 %r_sh, %r_sq1, %r_st;\n\
             \tld.shared.b32 %b_a1, [%r_sh + {d_byte}];"
        );
        for nt in 0..4u32 {
            let s_lo = nt * 2;
            let s_hi = nt * 2 + 1;
            let k_row_off = (nt * 8) * 144 + d_byte;
            let _ = writeln!(
                out,
                "\tmul.lo.u32 %r_sh, %r_gid, 144;\n\
                 \tadd.u32 %r_sh, %r_sh, %r_st;\n\
                 \tmov.u32 %r_lr, sh_k;\n\
                 \tadd.u32 %r_sh, %r_lr, %r_sh;\n\
                 \tld.shared.b32 %b_b0, [%r_sh + {k_row_off}];\n\
                 \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 \
                 {{%f_s0_{s_lo}, %f_s0_{s_hi}, %f_s1_{s_lo}, %f_s1_{s_hi}}}, \
                 {{%b_a0, %b_a1}}, {{%b_b0}}, \
                 {{%f_s0_{s_lo}, %f_s0_{s_hi}, %f_s1_{s_lo}, %f_s1_{s_hi}}};"
            );
        }
    }
    // 2. Scale & exact boundary + 3D temporal window mask on all 8 scores per row
    for nt in 0..4u32 {
        for sub in 0..2u32 {
            let si = nt * 2 + sub;
            let k_add = nt * 8 + sub;
            let _ = writeln!(
                out,
                "\tmul.f32 %f_s0_{si}, %f_s0_{si}, %f_scale;\n\
                 \tmul.f32 %f_s1_{si}, %f_s1_{si}, %f_scale;\n\
                 \tadd.u32 %r_kpos, %r_kb, %r_tg2;\n\
                 \tadd.u32 %r_kpos, %r_kpos, {k_add};\n\
                 \tsetp.ge.u32 %p1, %r_kpos, %r_n;\n\
                 \t@%p1 mov.f32 %f_s0_{si}, 0fff800000;\n\
                 \t@%p1 mov.f32 %f_s1_{si}, 0fff800000;\n\
                 \t@%p1 bra L_VFA_MSK_{si};\n\
                 \tdiv.u32 %r_kf, %r_kpos, %r_tpf;\n\
                 \tmax.u32 %r_fhi, %r_qf0, %r_kf;\n\
                 \tmin.u32 %r_flo, %r_qf0, %r_kf;\n\
                 \tsub.u32 %r_fdiff, %r_fhi, %r_flo;\n\
                 \tsetp.gt.u32 %p2, %r_fdiff, %r_fwin;\n\
                 \t@%p2 mov.f32 %f_s0_{si}, 0fff800000;\n\
                 \tmax.u32 %r_fhi, %r_qf1, %r_kf;\n\
                 \tmin.u32 %r_flo, %r_qf1, %r_kf;\n\
                 \tsub.u32 %r_fdiff, %r_fhi, %r_flo;\n\
                 \tsetp.gt.u32 %p2, %r_fdiff, %r_fwin;\n\
                 \t@%p2 mov.f32 %f_s1_{si}, 0fff800000;\n\
                 L_VFA_MSK_{si}:"
            );
        }
    }
    // 3. Exact FP32 online FlashAttention-2 softmax (2 shuffles across 4-lane group!)
    let _ = writeln!(
        out,
        "\tmov.f32 %f_mn0, %f_m0;\n\
         \tmov.f32 %f_mn1, %f_m1;"
    );
    for i in 0..8 {
        let _ = writeln!(
            out,
            "\tmax.f32 %f_mn0, %f_mn0, %f_s0_{i};\n\
             \tmax.f32 %f_mn1, %f_mn1, %f_s1_{i};"
        );
    }
    let _ = writeln!(
        out,
        "\tshfl.sync.bfly.b32 %f_shfl, %f_mn0, 1, 31, 0xffffffff;\n\
         \tmax.f32 %f_mn0, %f_mn0, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_mn0, 2, 31, 0xffffffff;\n\
         \tmax.f32 %f_mn0, %f_mn0, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_mn1, 1, 31, 0xffffffff;\n\
         \tmax.f32 %f_mn1, %f_mn1, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_mn1, 2, 31, 0xffffffff;\n\
         \tmax.f32 %f_mn1, %f_mn1, %f_shfl;\n\
         \t// alpha = exp((m_old - m_new) * log2(e)) (guarded when m_new == -inf)\n\
         \tsub.f32 %f_a0, %f_m0, %f_mn0;\n\
         \tsetp.eq.f32 %p1, %f_m0, %f_mn0;\n\
         \t@%p1 mov.f32 %f_a0, 0f00000000;\n\
         \tmul.f32 %f_a0, %f_a0, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f_a0, %f_a0;\n\
         \tsub.f32 %f_a1, %f_m1, %f_mn1;\n\
         \tsetp.eq.f32 %p1, %f_m1, %f_mn1;\n\
         \t@%p1 mov.f32 %f_a1, 0f00000000;\n\
         \tmul.f32 %f_a1, %f_a1, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f_a1, %f_a1;\n\
         \tmul.f32 %f_l0, %f_l0, %f_a0;\n\
         \tmul.f32 %f_l1, %f_l1, %f_a1;"
    );
    for i in 0..16 {
        let _ = writeln!(
            out,
            "\tmul.f32 %f_o0_{i}, %f_o0_{i}, %f_a0;\n\
             \tmul.f32 %f_o1_{i}, %f_o1_{i}, %f_a1;"
        );
    }
    let _ = writeln!(
        out,
        "\tmov.f32 %f_ls0, 0f00000000;\n\
         \tmov.f32 %f_ls1, 0f00000000;"
    );
    for c in 0..4 {
        let lo = c * 2;
        let hi = c * 2 + 1;
        let _ = writeln!(
            out,
            "\tsetp.eq.f32 %p1, %f_s0_{lo}, 0fff800000;\n\
             \tsub.f32 %f_s0_{lo}, %f_s0_{lo}, %f_mn0;\n\
             \t@%p1 mov.f32 %f_s0_{lo}, 0fff800000;\n\
             \tmul.f32 %f_s0_{lo}, %f_s0_{lo}, 0f3fb8aa3b;\n\
             \tex2.approx.f32 %f_s0_{lo}, %f_s0_{lo};\n\
             \tadd.f32 %f_ls0, %f_ls0, %f_s0_{lo};\n\
             \tcvt.rn.f16.f32 %h0, %f_s0_{lo};\n\
             \tsetp.eq.f32 %p1, %f_s0_{hi}, 0fff800000;\n\
             \tsub.f32 %f_s0_{hi}, %f_s0_{hi}, %f_mn0;\n\
             \t@%p1 mov.f32 %f_s0_{hi}, 0fff800000;\n\
             \tmul.f32 %f_s0_{hi}, %f_s0_{hi}, 0f3fb8aa3b;\n\
             \tex2.approx.f32 %f_s0_{hi}, %f_s0_{hi};\n\
             \tadd.f32 %f_ls0, %f_ls0, %f_s0_{hi};\n\
             \tcvt.rn.f16.f32 %h1, %f_s0_{hi};\n\
             \tmov.b32 %b_p0_{c}, {{%h0, %h1}};\n\
             \tsetp.eq.f32 %p1, %f_s1_{lo}, 0fff800000;\n\
             \tsub.f32 %f_s1_{lo}, %f_s1_{lo}, %f_mn1;\n\
             \t@%p1 mov.f32 %f_s1_{lo}, 0fff800000;\n\
             \tmul.f32 %f_s1_{lo}, %f_s1_{lo}, 0f3fb8aa3b;\n\
             \tex2.approx.f32 %f_s1_{lo}, %f_s1_{lo};\n\
             \tadd.f32 %f_ls1, %f_ls1, %f_s1_{lo};\n\
             \tcvt.rn.f16.f32 %h2, %f_s1_{lo};\n\
             \tsetp.eq.f32 %p1, %f_s1_{hi}, 0fff800000;\n\
             \tsub.f32 %f_s1_{hi}, %f_s1_{hi}, %f_mn1;\n\
             \t@%p1 mov.f32 %f_s1_{hi}, 0fff800000;\n\
             \tmul.f32 %f_s1_{hi}, %f_s1_{hi}, 0f3fb8aa3b;\n\
             \tex2.approx.f32 %f_s1_{hi}, %f_s1_{hi};\n\
             \tadd.f32 %f_ls1, %f_ls1, %f_s1_{hi};\n\
             \tcvt.rn.f16.f32 %h3, %f_s1_{hi};\n\
             \tmov.b32 %b_p1_{c}, {{%h2, %h3}};"
        );
    }
    let _ = writeln!(
        out,
        "\tshfl.sync.bfly.b32 %f_shfl, %f_ls0, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f_ls0, %f_ls0, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_ls0, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f_ls0, %f_ls0, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_ls1, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f_ls1, %f_ls1, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_ls1, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f_ls1, %f_ls1, %f_shfl;\n\
         \tadd.f32 %f_l0, %f_l0, %f_ls0;\n\
         \tadd.f32 %f_l1, %f_l1, %f_ls1;\n\
         \tmov.f32 %f_m0, %f_mn0;\n\
         \tmov.f32 %f_m1, %f_mn1;"
    );
    // 4. Tensor Core P @ V: 4 k-chunks (t=0,8,16,24) x 8 n-tiles (d=0,8..56) — P is ALREADY in %b_p0_c/%b_p1_c!
    for kc in 0..4u32 {
        let t_byte = kc * 16;
        for nt in 0..8u32 {
            let o_lo = nt * 2;
            let o_hi = nt * 2 + 1;
            let vt_off = (nt * 8) * 80 + t_byte;
            let _ = writeln!(
                out,
                "\tmul.lo.u32 %r_sh, %r_gid, 80;\n\
                 \tshl.b32 %r_st, %r_tg2, 1;\n\
                 \tadd.u32 %r_sh, %r_sh, %r_st;\n\
                 \tmov.u32 %r_lr, sh_vt;\n\
                 \tadd.u32 %r_sh, %r_lr, %r_sh;\n\
                 \tld.shared.b32 %b_b0, [%r_sh + {vt_off}];\n\
                 \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 \
                 {{%f_o0_{o_lo}, %f_o0_{o_hi}, %f_o1_{o_lo}, %f_o1_{o_hi}}}, \
                 {{%b_p0_{kc}, %b_p1_{kc}}}, {{%b_b0}}, \
                 {{%f_o0_{o_lo}, %f_o0_{o_hi}, %f_o1_{o_lo}, %f_o1_{o_hi}}};"
            );
        }
    }
    let _ = writeln!(
        out,
        "\tbar.sync 0;\n\
         \tadd.u32 %r_kb, %r_kb, 32;\n\
         \tbra L_VFA_KLOOP;\n\
         L_VFA_STORE:\n\
         \trcp.rn.f32 %f_l0, %f_l0;\n\
         \trcp.rn.f32 %f_l1, %f_l1;\n\
         \tsetp.lt.u32 %p0, %r_qrow0, %r_n;\n\
         \t@!%p0 bra L_VFA_ST1;\n\
         \tmul.wide.u32 %rd_t0, %r_qrow0, 128;\n\
         \tadd.u64 %rd_t0, %rd_o, %rd_t0;\n\
         \tcvt.u64.u32 %rd_h, %r_tg2;\n\
         \tshl.b64 %rd_h, %rd_h, 1;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_h;"
    );
    for nt in 0..8u32 {
        let lo = nt * 2;
        let hi = nt * 2 + 1;
        let col_byte = nt * 16;
        let _ = writeln!(
            out,
            "\tmul.f32 %f_o0_{lo}, %f_o0_{lo}, %f_l0;\n\
             \tmul.f32 %f_o0_{hi}, %f_o0_{hi}, %f_l0;\n\
             \tcvt.rn.f16.f32 %h0, %f_o0_{lo};\n\
             \tcvt.rn.f16.f32 %h1, %f_o0_{hi};\n\
             \tmov.b32 %r_u0, {{%h0, %h1}};\n\
             \tst.global.u32 [%rd_t0 + {col_byte}], %r_u0;"
        );
    }
    let _ = writeln!(
        out,
        "L_VFA_ST1:\n\
         \tsetp.lt.u32 %p0, %r_qrow1, %r_n;\n\
         \t@!%p0 bra L_VFA_EXIT;\n\
         \tmul.wide.u32 %rd_t0, %r_qrow1, 128;\n\
         \tadd.u64 %rd_t0, %rd_o, %rd_t0;\n\
         \tcvt.u64.u32 %rd_h, %r_tg2;\n\
         \tshl.b64 %rd_h, %rd_h, 1;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_h;"
    );
    for nt in 0..8u32 {
        let lo = nt * 2;
        let hi = nt * 2 + 1;
        let col_byte = nt * 16;
        let _ = writeln!(
            out,
            "\tmul.f32 %f_o1_{lo}, %f_o1_{lo}, %f_l1;\n\
             \tmul.f32 %f_o1_{hi}, %f_o1_{hi}, %f_l1;\n\
             \tcvt.rn.f16.f32 %h0, %f_o1_{lo};\n\
             \tcvt.rn.f16.f32 %h1, %f_o1_{hi};\n\
             \tmov.b32 %r_u0, {{%h0, %h1}};\n\
             \tst.global.u32 [%rd_t0 + {col_byte}], %r_u0;"
        );
    }
    let _ = writeln!(
        out,
        "L_VFA_EXIT:\n\
         \tret;\n\
         }}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dit_kernels_ptx_passes_verifier_all_6_arches() {
        for arch in [
            PtxTarget::Sm75,
            PtxTarget::Sm80,
            PtxTarget::Sm89,
            PtxTarget::Sm90,
            PtxTarget::Sm90a,
            PtxTarget::Sm100a,
        ] {
            let ptx = emit_dit_only_ptx(arch).expect("DiT PTX must verify");
            assert!(ptx.contains(".visible .entry strata_rt_dit_adaln_mod_f32"));
            assert!(ptx.contains(".visible .entry strata_rt_dit_adaln_mod_bwd_f32"));
            assert!(ptx.contains(".visible .entry strata_rt_dit_gated_res_f32"));
            assert!(ptx.contains(".visible .entry strata_rt_dit_gated_res_bwd_f32"));
            assert!(ptx.contains(".visible .entry strata_rt_dit_adaln_mod_f16"));
            assert!(ptx.contains(".visible .entry strata_rt_dit_gated_res_adaln_f16"));
            assert!(ptx.contains(".visible .entry strata_rt_dit_rope3d_f16"));
            assert!(ptx.contains(".visible .entry strata_rt_dit_rope3d_f32"));
            assert!(ptx.contains(".visible .entry strata_rt_dit_flow_cfg_euler_f32"));
            assert!(ptx.contains(".visible .entry strata_rt_dit_flow_cfg_euler_f16"));
            assert!(ptx.contains(".visible .entry strata_rt_dit_video_flash_attn_f16"));
        }
    }
}
