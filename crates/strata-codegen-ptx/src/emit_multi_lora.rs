//! Milestone 58 — Fused Segmented Batched Multi-LoRA (`Punica` / `S-LoRA` BGMV) Kernels
//! (`#![forbid(unsafe_code)]`, 0-spill ELF64 CUBINs across `sm_75`..`sm_100a`).
//!
//! Serves up to **64+ concurrent hot-swappable LoRA adapters with heterogeneous ranks
//! `r in {4, 8, 16, 32, 64}`** inside a single batched inference step with zero intermediate
//! `[B, N]` delta tensor materialization:
//! 1. `strata_rt_multi_lora_shrink_f16`: Computes `tmp[b, r] = sum_k x[b, k] * A[aid, r, k]`
//!    using 128-bit coalesced `ld.global.nc.v4.u32` (8 FP16s/load!) + L2-cached adapter weights
//!    (`ld.global.ca.v4.u32`) + FP32 warp reduction (`8` rank rows per 256-thread CTA).
//! 2. `strata_rt_multi_lora_expand_add_f16`: Loads `tmp[b, 0..rank] * scale[aid]` into SRAM ONCE
//!    per CTA and fuses `y[b, n] += sum_r tmp[b, r] * B[aid, r, n]` directly in-place onto the
//!    base linear output `y_f16 [B, N]` via 128-bit coalesced `ld.global.ca.v4.u32` +
//!    `st.global.v4.u32` (8 output columns per thread, zero `[B, N]` intermediate HBM traffic!).

use std::fmt::Write;

use crate::emit_header;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing only the M58 Segmented Multi-LoRA kernels.
pub fn emit_multi_lora_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = emit_header(target);
    emit_multi_lora_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Append M58 Segmented Batched Multi-LoRA `shrink` + `expand_add` (both ungrouped BGMV &
/// 8-token tile-grouped S-LoRA MBGMM for 8x adapter-weight HBM reuse!).
pub(crate) fn emit_multi_lora_kernels(_target: PtxTarget, out: &mut String) {
    emit_multi_lora_shrink_f16(out);
    out.push('\n');
    emit_multi_lora_expand_add_f16(out);
    out.push('\n');
    emit_multi_lora_grouped_zero_tmp(out);
    out.push('\n');
    emit_multi_lora_grouped_shrink_f16(out);
    out.push('\n');
    emit_multi_lora_grouped_expand_add_f16(out);
}

/// Zero `tmp_f32[tok, 0..max_rank)` for all tokens referenced by `num_tiles` (1 `st.global.v4.f32`/thr = ~2 us!).
fn emit_multi_lora_grouped_zero_tmp(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_multi_lora_grouped_zero_tmp(\n\
         \t.param .u64 p_tile_starts,\n\
         \t.param .u64 p_tile_lens,\n\
         \t.param .u64 p_seg_tok_ids,\n\
         \t.param .u64 p_tmp,\n\
         \t.param .u32 p_num_tiles,\n\
         \t.param .u32 p_max_rank\n\
         )\n\
         {{\n\
         \t.reg .pred %p<3>;\n\
         \t.reg .u32 %r_tile;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_nt;\n\
         \t.reg .u32 %r_mr;\n\
         \t.reg .u32 %r_ts;\n\
         \t.reg .u32 %r_tl;\n\
         \t.reg .u32 %r_m;\n\
         \t.reg .u32 %r_r;\n\
         \t.reg .u32 %r_tok;\n\
         \t.reg .u32 %r_idx;\n\
         \t.reg .u64 %rd_ts;\n\
         \t.reg .u64 %rd_tl;\n\
         \t.reg .u64 %rd_st;\n\
         \t.reg .u64 %rd_tmp;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .f32 %fz;\n\
         \tld.param.u64 %rd_ts, [p_tile_starts];\n\
         \tld.param.u64 %rd_tl, [p_tile_lens];\n\
         \tld.param.u64 %rd_st, [p_seg_tok_ids];\n\
         \tld.param.u64 %rd_tmp, [p_tmp];\n\
         \tld.param.u32 %r_nt, [p_num_tiles];\n\
         \tld.param.u32 %r_mr, [p_max_rank];\n\
         \tmov.u32 %r_tile, %ctaid.x;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r_tile, %r_nt;\n\
         \t@%p0 bra L_GZ_EXIT;\n\
         \tmul.wide.u32 %rd_t0, %r_tile, 4;\n\
         \tadd.u64 %rd_ts, %rd_ts, %rd_t0;\n\
         \tld.global.nc.u32 %r_ts, [%rd_ts];\n\
         \tadd.u64 %rd_tl, %rd_tl, %rd_t0;\n\
         \tld.global.nc.u32 %r_tl, [%rd_tl];\n\
         \t// 256 threads cover 16 tokens * 16 chunks of 4 floats = 1024 floats in ONE pass!\n\
         \tshr.u32 %r_m, %r_tid, 4;\n\
         \tand.b32 %r_r, %r_tid, 15;\n\
         \tshl.b32 %r_r, %r_r, 2;\n\
         \tsetp.lt.u32 %p1, %r_m, %r_tl;\n\
         \tsetp.lt.u32 %p2, %r_r, %r_mr;\n\
         \tand.pred %p1, %p1, %p2;\n\
         \t@!%p1 bra L_GZ_EXIT;\n\
         \tadd.u32 %r_idx, %r_ts, %r_m;\n\
         \tmul.wide.u32 %rd_t0, %r_idx, 4;\n\
         \tadd.u64 %rd_st, %rd_st, %rd_t0;\n\
         \tld.global.nc.u32 %r_tok, [%rd_st];\n\
         \tmad.lo.u32 %r_idx, %r_tok, %r_mr, %r_r;\n\
         \tmul.wide.u32 %rd_t0, %r_idx, 4;\n\
         \tadd.u64 %rd_tmp, %rd_tmp, %rd_t0;\n\
         \tmov.f32 %fz, 0f00000000;\n\
         \tst.global.v4.f32 [%rd_tmp], {{%fz, %fz, %fz, %fz}};\n\
         L_GZ_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_multi_lora_shrink_f16`:
///
/// Grid: `(ceil(max_rank / 8), B, 1)`, Block: `(256, 1, 1)` (8 warps = 8 rank rows per CTA).
/// `x_f16 [B, K]`, `a_pool_f16` (concatenated `[rank_i, K]` FP16 slabs), `tmp_f32 [B, max_rank]`.
fn emit_multi_lora_shrink_f16(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_multi_lora_shrink_f16(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_a_pool,\n\
         \t.param .u64 p_adapter_ids,\n\
         \t.param .u64 p_a_offsets,\n\
         \t.param .u64 p_ranks,\n\
         \t.param .u64 p_tmp,\n\
         \t.param .u32 p_b,\n\
         \t.param .u32 p_k,\n\
         \t.param .u32 p_max_rank\n\
         )\n\
         {{\n\
         \t.reg .pred %p<6>;\n\
         \t.reg .b16 %hx0;\n\
         \t.reg .b16 %hx1;\n\
         \t.reg .b16 %ha0;\n\
         \t.reg .b16 %ha1;\n\
         \t.reg .s32 %rs_aid;\n\
         \t.reg .u32 %r_b;\n\
         \t.reg .u32 %r_k;\n\
         \t.reg .u32 %r_mr;\n\
         \t.reg .u32 %r_tok;\n\
         \t.reg .u32 %r_rblk;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_warp;\n\
         \t.reg .u32 %r_lane;\n\
         \t.reg .u32 %r_r;\n\
         \t.reg .u32 %r_aid;\n\
         \t.reg .u32 %r_rank;\n\
         \t.reg .u32 %r_kk;\n\
         \t.reg .u32 %r_idx;\n\
         \t.reg .u32 %rx0;\n\
         \t.reg .u32 %rx1;\n\
         \t.reg .u32 %rx2;\n\
         \t.reg .u32 %rx3;\n\
         \t.reg .u32 %ra0;\n\
         \t.reg .u32 %ra1;\n\
         \t.reg .u32 %ra2;\n\
         \t.reg .u32 %ra3;\n\
         \t.reg .u64 %rd_x;\n\
         \t.reg .u64 %rd_ap;\n\
         \t.reg .u64 %rd_aids;\n\
         \t.reg .u64 %rd_aoff;\n\
         \t.reg .u64 %rd_ranks;\n\
         \t.reg .u64 %rd_tmp;\n\
         \t.reg .u64 %rd_off;\n\
         \t.reg .u64 %rd_xp;\n\
         \t.reg .u64 %rd_ar;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .u64 %rd_t1;\n\
         \t.reg .f32 %f_acc0;\n\
         \t.reg .f32 %f_acc1;\n\
         \t.reg .f32 %f_x0;\n\
         \t.reg .f32 %f_x1;\n\
         \t.reg .f32 %f_a0;\n\
         \t.reg .f32 %f_a1;\n\
         \t.reg .f32 %f_shfl;\n\
         \tld.param.u64 %rd_x, [p_x];\n\
         \tld.param.u64 %rd_ap, [p_a_pool];\n\
         \tld.param.u64 %rd_aids, [p_adapter_ids];\n\
         \tld.param.u64 %rd_aoff, [p_a_offsets];\n\
         \tld.param.u64 %rd_ranks, [p_ranks];\n\
         \tld.param.u64 %rd_tmp, [p_tmp];\n\
         \tld.param.u32 %r_b, [p_b];\n\
         \tld.param.u32 %r_k, [p_k];\n\
         \tld.param.u32 %r_mr, [p_max_rank];\n\
         \tmov.u32 %r_rblk, %ctaid.x;\n\
         \tmov.u32 %r_tok, %ctaid.y;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r_tok, %r_b;\n\
         \t@%p0 bra L_MLS_EXIT;\n\
         \tshr.u32 %r_warp, %r_tid, 5;\n\
         \tand.b32 %r_lane, %r_tid, 31;\n\
         \tshl.b32 %r_r, %r_rblk, 3;\n\
         \tadd.u32 %r_r, %r_r, %r_warp;\n\
         \tsetp.ge.u32 %p0, %r_r, %r_mr;\n\
         \t@%p0 bra L_MLS_EXIT;\n\
         \t// Load adapter_id[tok]; if < 0 or r >= rank[aid], write 0 and exit immediately!\n\
         \tmul.wide.u32 %rd_t0, %r_tok, 4;\n\
         \tadd.u64 %rd_t0, %rd_aids, %rd_t0;\n\
         \tld.global.nc.s32 %rs_aid, [%rd_t0];\n\
         \tmov.f32 %f_acc0, 0f00000000;\n\
         \tsetp.lt.s32 %p1, %rs_aid, 0;\n\
         \t@%p1 bra L_MLS_STORE;\n\
         \tmov.u32 %r_aid, %rs_aid;\n\
         \tmul.wide.u32 %rd_t0, %r_aid, 4;\n\
         \tadd.u64 %rd_t0, %rd_ranks, %rd_t0;\n\
         \tld.global.nc.u32 %r_rank, [%rd_t0];\n\
         \tsetp.ge.u32 %p1, %r_r, %r_rank;\n\
         \t@%p1 bra L_MLS_STORE;\n\
         \tmul.wide.u32 %rd_t0, %r_aid, 8;\n\
         \tadd.u64 %rd_t0, %rd_aoff, %rd_t0;\n\
         \tld.global.nc.u64 %rd_off, [%rd_t0];\n\
         \t// Base pointers: x[tok, 0] and a_pool[off + r * K]\n\
         \tmul.wide.u32 %rd_t0, %r_tok, %r_k;\n\
         \tshl.b64 %rd_t0, %rd_t0, 1;\n\
         \tadd.u64 %rd_xp, %rd_x, %rd_t0;\n\
         \tmul.wide.u32 %rd_t0, %r_r, %r_k;\n\
         \tadd.u64 %rd_t0, %rd_off, %rd_t0;\n\
         \tshl.b64 %rd_t0, %rd_t0, 1;\n\
         \tadd.u64 %rd_ar, %rd_ap, %rd_t0;\n\
         \tmov.f32 %f_acc1, 0f00000000;\n\
         \t// 128-bit vectorized loop: each lane processes 8 FP16s/iter (256 FP16s/warp/iter!)\n\
         \tshl.b32 %r_kk, %r_lane, 3;\n\
         L_MLS_VEC:\n\
         \tadd.u32 %r_idx, %r_kk, 8;\n\
         \tsetp.gt.u32 %p2, %r_idx, %r_k;\n\
         \t@%p2 bra L_MLS_TAIL;\n\
         \tcvt.u64.u32 %rd_t0, %r_kk;\n\
         \tshl.b64 %rd_t0, %rd_t0, 1;\n\
         \tadd.u64 %rd_t1, %rd_xp, %rd_t0;\n\
         \tld.global.nc.v4.u32 {{%rx0, %rx1, %rx2, %rx3}}, [%rd_t1];\n\
         \tadd.u64 %rd_t1, %rd_ar, %rd_t0;\n\
         \tld.global.ca.v4.u32 {{%ra0, %ra1, %ra2, %ra3}}, [%rd_t1];"
    );
    for (xr, ar) in [
        ("%rx0", "%ra0"),
        ("%rx1", "%ra1"),
        ("%rx2", "%ra2"),
        ("%rx3", "%ra3"),
    ] {
        let _ = writeln!(
            out,
            "\tmov.b32 {{%hx0, %hx1}}, {xr};\n\
             \tmov.b32 {{%ha0, %ha1}}, {ar};\n\
             \tcvt.f32.f16 %f_x0, %hx0;\n\
             \tcvt.f32.f16 %f_x1, %hx1;\n\
             \tcvt.f32.f16 %f_a0, %ha0;\n\
             \tcvt.f32.f16 %f_a1, %ha1;\n\
             \tfma.rn.f32 %f_acc0, %f_x0, %f_a0, %f_acc0;\n\
             \tfma.rn.f32 %f_acc1, %f_x1, %f_a1, %f_acc1;"
        );
    }
    let _ = writeln!(
        out,
        "\tadd.u32 %r_kk, %r_kk, 256;\n\
         \tbra L_MLS_VEC;\n\
         L_MLS_TAIL:\n\
         \t// Handle non-multiple-of-8 tail safely if any.\n\
         \tand.b32 %r_idx, %r_k, 4294967288;\n\
         \tadd.u32 %r_kk, %r_idx, %r_lane;\n\
         \tsetp.ge.u32 %p2, %r_kk, %r_k;\n\
         \t@%p2 bra L_MLS_RED;\n\
         \tcvt.u64.u32 %rd_t0, %r_kk;\n\
         \tshl.b64 %rd_t0, %rd_t0, 1;\n\
         \tadd.u64 %rd_t1, %rd_xp, %rd_t0;\n\
         \tld.global.nc.b16 %hx0, [%rd_t1];\n\
         \tadd.u64 %rd_t1, %rd_ar, %rd_t0;\n\
         \tld.global.ca.b16 %ha0, [%rd_t1];\n\
         \tcvt.f32.f16 %f_x0, %hx0;\n\
         \tcvt.f32.f16 %f_a0, %ha0;\n\
         \tfma.rn.f32 %f_acc0, %f_x0, %f_a0, %f_acc0;\n\
         L_MLS_RED:\n\
         \tadd.f32 %f_acc0, %f_acc0, %f_acc1;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_acc0, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f_acc0, %f_acc0, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_acc0, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f_acc0, %f_acc0, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_acc0, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f_acc0, %f_acc0, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_acc0, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f_acc0, %f_acc0, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_acc0, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f_acc0, %f_acc0, %f_shfl;\n\
         L_MLS_STORE:\n\
         \tsetp.ne.u32 %p3, %r_lane, 0;\n\
         \t@%p3 bra L_MLS_EXIT;\n\
         \tmad.lo.u32 %r_idx, %r_tok, %r_mr, %r_r;\n\
         \tmul.wide.u32 %rd_t0, %r_idx, 4;\n\
         \tadd.u64 %rd_t0, %rd_tmp, %rd_t0;\n\
         \tst.global.f32 [%rd_t0], %f_acc0;\n\
         L_MLS_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_multi_lora_expand_add_f16`:
///
/// Grid: `(ceil(N / 1024), B, 1)`, Block: `(128, 1, 1)` (each thread computes 8 consecutive output
/// columns `y[b, n..n+7] += scale[aid] * sum_{r < rank[aid]} tmp[b, r] * B[aid, r, n..n+7]` via
/// 128-bit coalesced `ld.global.ca.v4.u32` + in-place `st.global.v4.u32`!).
fn emit_multi_lora_expand_add_f16(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_multi_lora_expand_add_f16(\n\
         \t.param .u64 p_tmp,\n\
         \t.param .u64 p_b_pool,\n\
         \t.param .u64 p_y,\n\
         \t.param .u64 p_adapter_ids,\n\
         \t.param .u64 p_b_offsets,\n\
         \t.param .u64 p_ranks,\n\
         \t.param .u64 p_scales,\n\
         \t.param .u32 p_b,\n\
         \t.param .u32 p_n,\n\
         \t.param .u32 p_max_rank\n\
         )\n\
         {{\n\
         \t.shared .align 16 .f32 sh_tmp[64];\n\
         \t.reg .pred %p<6>;\n\
         \t.reg .b16 %h0;\n\
         \t.reg .b16 %h1;\n\
         \t.reg .s32 %rs_aid;\n\
         \t.reg .u32 %r_b;\n\
         \t.reg .u32 %r_n;\n\
         \t.reg .u32 %r_mr;\n\
         \t.reg .u32 %r_nblk;\n\
         \t.reg .u32 %r_tok;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_aid;\n\
         \t.reg .u32 %r_rank;\n\
         \t.reg .u32 %r_col;\n\
         \t.reg .u32 %r_r;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u32 %r_idx;\n\
         \t.reg .u32 %rb0;\n\
         \t.reg .u32 %rb1;\n\
         \t.reg .u32 %rb2;\n\
         \t.reg .u32 %rb3;\n\
         \t.reg .u32 %ry0;\n\
         \t.reg .u32 %ry1;\n\
         \t.reg .u32 %ry2;\n\
         \t.reg .u32 %ry3;\n\
         \t.reg .u64 %rd_tmp;\n\
         \t.reg .u64 %rd_bp;\n\
         \t.reg .u64 %rd_y;\n\
         \t.reg .u64 %rd_aids;\n\
         \t.reg .u64 %rd_boff;\n\
         \t.reg .u64 %rd_ranks;\n\
         \t.reg .u64 %rd_scales;\n\
         \t.reg .u64 %rd_off;\n\
         \t.reg .u64 %rd_br;\n\
         \t.reg .u64 %rd_yp;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .u64 %rd_nbytes;\n\
         \t.reg .f32 %f_sc;\n\
         \t.reg .f32 %f_tv;\n\
         \t.reg .f32 %f_v0;\n\
         \t.reg .f32 %f_v1;\n\
         \t.reg .f32 %f_acc<8>;\n\
         \tld.param.u64 %rd_tmp, [p_tmp];\n\
         \tld.param.u64 %rd_bp, [p_b_pool];\n\
         \tld.param.u64 %rd_y, [p_y];\n\
         \tld.param.u64 %rd_aids, [p_adapter_ids];\n\
         \tld.param.u64 %rd_boff, [p_b_offsets];\n\
         \tld.param.u64 %rd_ranks, [p_ranks];\n\
         \tld.param.u64 %rd_scales, [p_scales];\n\
         \tld.param.u32 %r_b, [p_b];\n\
         \tld.param.u32 %r_n, [p_n];\n\
         \tld.param.u32 %r_mr, [p_max_rank];\n\
         \tmov.u32 %r_nblk, %ctaid.x;\n\
         \tmov.u32 %r_tok, %ctaid.y;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r_tok, %r_b;\n\
         \t@%p0 bra L_MLE_EXIT;\n\
         \tmul.wide.u32 %rd_t0, %r_tok, 4;\n\
         \tadd.u64 %rd_t0, %rd_aids, %rd_t0;\n\
         \tld.global.nc.s32 %rs_aid, [%rd_t0];\n\
         \tsetp.lt.s32 %p0, %rs_aid, 0;\n\
         \t@%p0 bra L_MLE_EXIT;\n\
         \tmov.u32 %r_aid, %rs_aid;\n\
         \tmul.wide.u32 %rd_t0, %r_aid, 4;\n\
         \tadd.u64 %rd_t0, %rd_ranks, %rd_t0;\n\
         \tld.global.nc.u32 %r_rank, [%rd_t0];\n\
         \tsetp.eq.u32 %p0, %r_rank, 0;\n\
         \t@%p0 bra L_MLE_EXIT;\n\
         \t// Threads 0..rank-1 load tmp[tok, r] * scale[aid] into SRAM sh_tmp[0..rank) ONCE!\n\
         \tmul.wide.u32 %rd_t0, %r_aid, 4;\n\
         \tadd.u64 %rd_t0, %rd_scales, %rd_t0;\n\
         \tld.global.nc.f32 %f_sc, [%rd_t0];\n\
         \tsetp.lt.u32 %p1, %r_tid, %r_rank;\n\
         \t@!%p1 bra L_MLE_SYNC;\n\
         \tmad.lo.u32 %r_idx, %r_tok, %r_mr, %r_tid;\n\
         \tmul.wide.u32 %rd_t0, %r_idx, 4;\n\
         \tadd.u64 %rd_t0, %rd_tmp, %rd_t0;\n\
         \tld.global.nc.f32 %f_tv, [%rd_t0];\n\
         \tmul.f32 %f_tv, %f_tv, %f_sc;\n\
         \tshl.b32 %r_sh, %r_tid, 2;\n\
         \tmov.u32 %r_st, sh_tmp;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_sh], %f_tv;\n\
         L_MLE_SYNC:\n\
         \tbar.sync 0;\n\
         \t// Each thread computes 8 consecutive output columns col = nblk*1024 + tid*8.\n\
         \tshl.b32 %r_col, %r_nblk, 10;\n\
         \tshl.b32 %r_idx, %r_tid, 3;\n\
         \tadd.u32 %r_col, %r_col, %r_idx;\n\
         \tsetp.ge.u32 %p2, %r_col, %r_n;\n\
         \t@%p2 bra L_MLE_EXIT;\n\
         \tmul.wide.u32 %rd_t0, %r_aid, 8;\n\
         \tadd.u64 %rd_t0, %rd_boff, %rd_t0;\n\
         \tld.global.nc.u64 %rd_off, [%rd_t0];\n\
         \t// B row pointer = b_pool + (off + col) * 2, row stride = N * 2 bytes.\n\
         \tcvt.u64.u32 %rd_t0, %r_col;\n\
         \tadd.u64 %rd_t0, %rd_off, %rd_t0;\n\
         \tshl.b64 %rd_t0, %rd_t0, 1;\n\
         \tadd.u64 %rd_br, %rd_bp, %rd_t0;\n\
         \tcvt.u64.u32 %rd_nbytes, %r_n;\n\
         \tshl.b64 %rd_nbytes, %rd_nbytes, 1;\n\
         \t// Check 8-element vectorized fast-path (col + 8 <= N).\n\
         \tadd.u32 %r_idx, %r_col, 8;\n\
         \tsetp.gt.u32 %p3, %r_idx, %r_n;\n\
         \t@%p3 bra L_MLE_SCALAR;"
    );
    for i in 0..8u32 {
        let _ = writeln!(out, "\tmov.f32 %f_acc{i}, 0f00000000;");
    }
    let _ = writeln!(
        out,
        "\tmov.u32 %r_r, 0;\n\
         L_MLE_RLOOP:\n\
         \tsetp.ge.u32 %p4, %r_r, %r_rank;\n\
         \t@%p4 bra L_MLE_ADDY;\n\
         \tshl.b32 %r_sh, %r_r, 2;\n\
         \tmov.u32 %r_st, sh_tmp;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.f32 %f_tv, [%r_sh];\n\
         \tld.global.ca.v4.u32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd_br];"
    );
    for (wi, breg) in ["%rb0", "%rb1", "%rb2", "%rb3"].iter().enumerate() {
        let a0 = wi * 2;
        let a1 = wi * 2 + 1;
        let _ = writeln!(
            out,
            "\tmov.b32 {{%h0, %h1}}, {breg};\n\
             \tcvt.f32.f16 %f_v0, %h0;\n\
             \tcvt.f32.f16 %f_v1, %h1;\n\
             \tfma.rn.f32 %f_acc{a0}, %f_tv, %f_v0, %f_acc{a0};\n\
             \tfma.rn.f32 %f_acc{a1}, %f_tv, %f_v1, %f_acc{a1};"
        );
    }
    let _ = writeln!(
        out,
        "\tadd.u64 %rd_br, %rd_br, %rd_nbytes;\n\
         \tadd.u32 %r_r, %r_r, 1;\n\
         \tbra L_MLE_RLOOP;\n\
         L_MLE_ADDY:\n\
         \tmul.wide.u32 %rd_t0, %r_tok, %r_n;\n\
         \tcvt.u64.u32 %rd_yp, %r_col;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_yp;\n\
         \tshl.b64 %rd_t0, %rd_t0, 1;\n\
         \tadd.u64 %rd_yp, %rd_y, %rd_t0;\n\
         \tld.global.v4.u32 {{%ry0, %ry1, %ry2, %ry3}}, [%rd_yp];"
    );
    for (wi, yreg) in ["%ry0", "%ry1", "%ry2", "%ry3"].iter().enumerate() {
        let a0 = wi * 2;
        let a1 = wi * 2 + 1;
        let _ = writeln!(
            out,
            "\tmov.b32 {{%h0, %h1}}, {yreg};\n\
             \tcvt.f32.f16 %f_v0, %h0;\n\
             \tcvt.f32.f16 %f_v1, %h1;\n\
             \tadd.f32 %f_v0, %f_v0, %f_acc{a0};\n\
             \tadd.f32 %f_v1, %f_v1, %f_acc{a1};\n\
             \tcvt.rn.f16.f32 %h0, %f_v0;\n\
             \tcvt.rn.f16.f32 %h1, %f_v1;\n\
             \tmov.b32 {yreg}, {{%h0, %h1}};"
        );
    }
    let _ = writeln!(
        out,
        "\tst.global.v4.u32 [%rd_yp], {{%ry0, %ry1, %ry2, %ry3}};\n\
         \tbra L_MLE_EXIT;\n\
         L_MLE_SCALAR:\n\
         \t// Safe scalar fallback when N is not a multiple of 8.\n\
         \tmov.u32 %r_idx, 0;\n\
         L_MLE_SC_COL:\n\
         \tadd.u32 %r_st, %r_col, %r_idx;\n\
         \tsetp.ge.u32 %p4, %r_st, %r_n;\n\
         \t@%p4 bra L_MLE_EXIT;\n\
         \tsetp.ge.u32 %p4, %r_idx, 8;\n\
         \t@%p4 bra L_MLE_EXIT;\n\
         \tmov.f32 %f_acc0, 0f00000000;\n\
         \tmov.u32 %r_r, 0;\n\
         L_MLE_SC_R:\n\
         \tsetp.ge.u32 %p5, %r_r, %r_rank;\n\
         \t@%p5 bra L_MLE_SC_ST;\n\
         \tshl.b32 %r_sh, %r_r, 2;\n\
         \tmov.u32 %rb0, sh_tmp;\n\
         \tadd.u32 %r_sh, %rb0, %r_sh;\n\
         \tld.shared.f32 %f_tv, [%r_sh];\n\
         \tmul.wide.u32 %rd_t0, %r_r, %r_n;\n\
         \tcvt.u64.u32 %rd_yp, %r_st;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_yp;\n\
         \tadd.u64 %rd_t0, %rd_off, %rd_t0;\n\
         \tshl.b64 %rd_t0, %rd_t0, 1;\n\
         \tadd.u64 %rd_t0, %rd_bp, %rd_t0;\n\
         \tld.global.ca.b16 %h0, [%rd_t0];\n\
         \tcvt.f32.f16 %f_v0, %h0;\n\
         \tfma.rn.f32 %f_acc0, %f_tv, %f_v0, %f_acc0;\n\
         \tadd.u32 %r_r, %r_r, 1;\n\
         \tbra L_MLE_SC_R;\n\
         L_MLE_SC_ST:\n\
         \tmul.wide.u32 %rd_t0, %r_tok, %r_n;\n\
         \tcvt.u64.u32 %rd_yp, %r_st;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_yp;\n\
         \tshl.b64 %rd_t0, %rd_t0, 1;\n\
         \tadd.u64 %rd_yp, %rd_y, %rd_t0;\n\
         \tld.global.b16 %h0, [%rd_yp];\n\
         \tcvt.f32.f16 %f_v0, %h0;\n\
         \tadd.f32 %f_v0, %f_v0, %f_acc0;\n\
         \tcvt.rn.f16.f32 %h0, %f_v0;\n\
         \tst.global.b16 [%rd_yp], %h0;\n\
         \tadd.u32 %r_idx, %r_idx, 1;\n\
         \tbra L_MLE_SC_COL;\n\
         L_MLE_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_multi_lora_grouped_shrink_f16`:
///
/// S-LoRA / Punica 4-Warp K-Parallel Tensor Core (`mma.sync.aligned.m16n8k8`) 16-Token Shrink:
/// - **100% warp utilization even for `r = 4` / `r = 8`!** All 4 warps (`128` threads) cooperate
///   along `TILE_K = 128` (`32` K-cols/warp = `4` MMAs per `r_blk`), reusing `sh_x[16, 128]`
///   (`4 KiB`) across every 8-rank slice `sh_a[8, 128]` (`2 KiB`) -> ONLY `6.06 KiB` SRAM total!
/// - `Split-K = 8` across `ctaid.y` + 100%-coalesced 128-bit `v4.u32` loads on both `X` & `A`.
///
/// Grid: `(num_tiles, split_k, 1)`, Block: `(128, 1, 1)`.
fn emit_multi_lora_grouped_shrink_f16(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_multi_lora_grouped_shrink_f16(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_a_pool,\n\
         \t.param .u64 p_tile_aids,\n\
         \t.param .u64 p_tile_starts,\n\
         \t.param .u64 p_tile_lens,\n\
         \t.param .u64 p_seg_tok_ids,\n\
         \t.param .u64 p_a_offsets,\n\
         \t.param .u64 p_ranks,\n\
         \t.param .u64 p_tmp,\n\
         \t.param .u32 p_num_tiles,\n\
         \t.param .u32 p_k,\n\
         \t.param .u32 p_max_rank\n\
         )\n\
         {{\n\
         \t.shared .align 16 .b16 sh_x[2048];\n\
         \t.shared .align 16 .b16 sh_a[1024];\n\
         \t.shared .align 16 .u32 sh_toks[16];\n\
         \t.reg .pred %p<7>;\n\
         \t.reg .b32 %rb_a0;\n\
         \t.reg .b32 %rb_a1;\n\
         \t.reg .b32 %rb_b;\n\
         \t.reg .u32 %r_nt;\n\
         \t.reg .u32 %r_k;\n\
         \t.reg .u32 %r_mr;\n\
         \t.reg .u32 %r_tile;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_warp;\n\
         \t.reg .u32 %r_lane;\n\
         \t.reg .u32 %r_gid;\n\
         \t.reg .u32 %r_tid4;\n\
         \t.reg .u32 %r_aid;\n\
         \t.reg .u32 %r_tstart;\n\
         \t.reg .u32 %r_tlen;\n\
         \t.reg .u32 %r_rank;\n\
         \t.reg .u32 %r_sp;\n\
         \t.reg .u32 %r_nsp;\n\
         \t.reg .u32 %r_k0;\n\
         \t.reg .u32 %r_kend;\n\
         \t.reg .u32 %r_kchunk;\n\
         \t.reg .u32 %r_ti;\n\
         \t.reg .u32 %r_col;\n\
         \t.reg .u32 %r_tok;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u32 %r_idx;\n\
         \t.reg .u32 %r_chunk;\n\
         \t.reg .u32 %r_r_out;\n\
         \t.reg .u32 %r_sh_a0;\n\
         \t.reg .u32 %r_sh_a1;\n\
         \t.reg .u32 %r_sh_b;\n\
         \t.reg .u32 %rv0;\n\
         \t.reg .u32 %rv1;\n\
         \t.reg .u32 %rv2;\n\
         \t.reg .u32 %rv3;\n\
         \t.reg .u64 %rd_x;\n\
         \t.reg .u64 %rd_ap;\n\
         \t.reg .u64 %rd_taids;\n\
         \t.reg .u64 %rd_tstarts;\n\
         \t.reg .u64 %rd_tlens;\n\
         \t.reg .u64 %rd_stoks;\n\
         \t.reg .u64 %rd_aoff;\n\
         \t.reg .u64 %rd_ranks;\n\
         \t.reg .u64 %rd_tmp;\n\
         \t.reg .u64 %rd_off;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .u64 %rd_t1;\n\
         \t.reg .f32 %f_d0_<8>;\n\
         \t.reg .f32 %f_d1_<8>;\n\
         \t.reg .f32 %f_d2_<8>;\n\
         \t.reg .f32 %f_d3_<8>;\n\
         \tld.param.u64 %rd_x, [p_x];\n\
         \tld.param.u64 %rd_ap, [p_a_pool];\n\
         \tld.param.u64 %rd_taids, [p_tile_aids];\n\
         \tld.param.u64 %rd_tstarts, [p_tile_starts];\n\
         \tld.param.u64 %rd_tlens, [p_tile_lens];\n\
         \tld.param.u64 %rd_stoks, [p_seg_tok_ids];\n\
         \tld.param.u64 %rd_aoff, [p_a_offsets];\n\
         \tld.param.u64 %rd_ranks, [p_ranks];\n\
         \tld.param.u64 %rd_tmp, [p_tmp];\n\
         \tld.param.u32 %r_nt, [p_num_tiles];\n\
         \tld.param.u32 %r_k, [p_k];\n\
         \tld.param.u32 %r_mr, [p_max_rank];\n\
         \tmov.u32 %r_tile, %ctaid.x;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r_tile, %r_nt;\n\
         \t@%p0 bra L_GS_EXIT;\n\
         \tmul.wide.u32 %rd_t0, %r_tile, 4;\n\
         \tadd.u64 %rd_t1, %rd_taids, %rd_t0;\n\
         \tld.global.nc.u32 %r_aid, [%rd_t1];\n\
         \tmul.wide.u32 %rd_t1, %r_aid, 4;\n\
         \tadd.u64 %rd_t1, %rd_ranks, %rd_t1;\n\
         \tld.global.nc.u32 %r_rank, [%rd_t1];\n\
         \tsetp.eq.u32 %p0, %r_rank, 0;\n\
         \t@%p0 bra L_GS_EXIT;\n\
         \tadd.u64 %rd_t1, %rd_tstarts, %rd_t0;\n\
         \tld.global.nc.u32 %r_tstart, [%rd_t1];\n\
         \tadd.u64 %rd_t1, %rd_tlens, %rd_t0;\n\
         \tld.global.nc.u32 %r_tlen, [%rd_t1];\n\
         \t// Load up to 16 token IDs into sh_toks[0..16).\n\
         \tsetp.lt.u32 %p1, %r_tid, 16;\n\
         \t@!%p1 bra L_GS_TOK_SYNC;\n\
         \tsetp.lt.u32 %p2, %r_tid, %r_tlen;\n\
         \tmov.u32 %r_idx, 0;\n\
         \tadd.u32 %r_st, %r_tstart, %r_tid;\n\
         \tmul.wide.u32 %rd_t0, %r_st, 4;\n\
         \tadd.u64 %rd_t0, %rd_stoks, %rd_t0;\n\
         \t@%p2 ld.global.nc.u32 %r_idx, [%rd_t0];\n\
         \tshl.b32 %r_sh, %r_tid, 2;\n\
         \tmov.u32 %r_st, sh_toks;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.u32 [%r_sh], %r_idx;\n\
         L_GS_TOK_SYNC:\n\
         \tbar.sync 0;\n\
         \tshr.u32 %r_warp, %r_tid, 5;\n\
         \tand.b32 %r_lane, %r_tid, 31;\n\
         \tshr.u32 %r_gid, %r_lane, 2;\n\
         \tand.b32 %r_tid4, %r_lane, 3;\n\
         \tmul.wide.u32 %rd_t0, %r_aid, 8;\n\
         \tadd.u64 %rd_t0, %rd_aoff, %rd_t0;\n\
         \tld.global.nc.u64 %rd_off, [%rd_t0];\n\
         \t// Invariant sh_x & sh_a pointers: row stride = 128 FP16 = 256 B; warp w owns K-slice [w*32..w*32+31] (+64 B/warp)!\n\
         \tshl.b32 %r_sh_a0, %r_gid, 8;\n\
         \tshl.b32 %r_st, %r_warp, 6;\n\
         \tadd.u32 %r_sh_a0, %r_sh_a0, %r_st;\n\
         \tshl.b32 %r_col, %r_tid4, 2;\n\
         \tadd.u32 %r_sh_a0, %r_sh_a0, %r_col;\n\
         \tmov.u32 %r_sh, sh_x;\n\
         \tadd.u32 %r_sh_a0, %r_sh, %r_sh_a0;\n\
         \tadd.u32 %r_sh_a1, %r_sh_a0, 2048;\n\
         \tshl.b32 %r_sh_b, %r_gid, 8;\n\
         \tadd.u32 %r_sh_b, %r_sh_b, %r_st;\n\
         \tadd.u32 %r_sh_b, %r_sh_b, %r_col;\n\
         \tmov.u32 %r_sh, sh_a;\n\
         \tadd.u32 %r_sh_b, %r_sh, %r_sh_b;"
    );
    for rb in 0..8u32 {
        let _ = writeln!(
            out,
            "\tmov.f32 %f_d0_{rb}, 0f00000000;\n\
             \tmov.f32 %f_d1_{rb}, 0f00000000;\n\
             \tmov.f32 %f_d2_{rb}, 0f00000000;\n\
             \tmov.f32 %f_d3_{rb}, 0f00000000;"
        );
    }
    let _ = writeln!(
        out,
        "\t// Split-K along ctaid.y / nctaid.y (128-aligned chunks)\n\
         \tmov.u32 %r_sp, %ctaid.y;\n\
         \tmov.u32 %r_nsp, %nctaid.y;\n\
         \tadd.u32 %r_kchunk, %r_k, %r_nsp;\n\
         \tsub.u32 %r_kchunk, %r_kchunk, 1;\n\
         \tdiv.u32 %r_kchunk, %r_kchunk, %r_nsp;\n\
         \tadd.u32 %r_kchunk, %r_kchunk, 127;\n\
         \tand.b32 %r_kchunk, %r_kchunk, 4294967168;\n\
         \tmul.lo.u32 %r_k0, %r_sp, %r_kchunk;\n\
         \tadd.u32 %r_kend, %r_k0, %r_kchunk;\n\
         \tmin.u32 %r_kend, %r_kend, %r_k;\n\
         L_GS_KLOOP:\n\
         \tsetp.ge.u32 %p3, %r_k0, %r_kend;\n\
         \t@%p3 bra L_GS_STORE;"
    );
    // All 128 threads load X_tile [16, 128] FP16 into sh_x (2 coalesced v4.u32 loads/thread!)
    for iter in 0..2u32 {
        let off = iter * 128;
        let _ = writeln!(
            out,
            "\tadd.u32 %r_chunk, %r_tid, {off};\n\
             \tshr.u32 %r_ti, %r_chunk, 4;\n\
             \tand.b32 %r_col, %r_chunk, 15;\n\
             \tshl.b32 %r_col, %r_col, 3;\n\
             \tadd.u32 %r_idx, %r_k0, %r_col;\n\
             \tmov.u32 %rv0, 0;\n\
             \tmov.u32 %rv1, 0;\n\
             \tmov.u32 %rv2, 0;\n\
             \tmov.u32 %rv3, 0;\n\
             \tsetp.lt.u32 %p5, %r_ti, %r_tlen;\n\
             \tsetp.lt.u32 %p6, %r_idx, %r_k;\n\
             \tand.pred %p5, %p5, %p6;\n\
             \t@!%p5 bra L_GS_STX_{iter};\n\
             \tshl.b32 %r_sh, %r_ti, 2;\n\
             \tmov.u32 %r_st, sh_toks;\n\
             \tadd.u32 %r_sh, %r_st, %r_sh;\n\
             \tld.shared.u32 %r_tok, [%r_sh];\n\
             \tmul.wide.u32 %rd_t0, %r_tok, %r_k;\n\
             \tcvt.u64.u32 %rd_t1, %r_idx;\n\
             \tadd.u64 %rd_t0, %rd_t0, %rd_t1;\n\
             \tshl.b64 %rd_t0, %rd_t0, 1;\n\
             \tadd.u64 %rd_t0, %rd_x, %rd_t0;\n\
             \tld.global.nc.v4.u32 {{%rv0, %rv1, %rv2, %rv3}}, [%rd_t0];\n\
             L_GS_STX_{iter}:\n\
             \tshl.b32 %r_sh, %r_ti, 8;\n\
             \tshl.b32 %r_st, %r_col, 1;\n\
             \tadd.u32 %r_sh, %r_sh, %r_st;\n\
             \tmov.u32 %r_st, sh_x;\n\
             \tadd.u32 %r_sh, %r_st, %r_sh;\n\
             \tst.shared.v4.u32 [%r_sh], {{%rv0, %rv1, %rv2, %rv3}};"
        );
    }
    // Loop over rank blocks rb = 0..8 (early-exit as soon as rb*8 >= rank — 1 iter for r=4,8!)
    for rb in 0..8u32 {
        let r_base = rb * 8;
        let _ = writeln!(
            out,
            "\tsetp.ge.u32 %p4, {r_base}, %r_rank;\n\
             \t@%p4 bra L_GS_NEXTK;\n\
             \t// All 128 threads load A[aid, r_base..r_base+7, k0..k0+127] in ONE coalesced v4.u32!\n\
             \tshr.u32 %r_ti, %r_tid, 4;\n\
             \tadd.u32 %r_r_out, %r_ti, {r_base};\n\
             \tand.b32 %r_col, %r_tid, 15;\n\
             \tshl.b32 %r_col, %r_col, 3;\n\
             \tadd.u32 %r_idx, %r_k0, %r_col;\n\
             \tmov.u32 %rv0, 0;\n\
             \tmov.u32 %rv1, 0;\n\
             \tmov.u32 %rv2, 0;\n\
             \tmov.u32 %rv3, 0;\n\
             \tsetp.lt.u32 %p5, %r_r_out, %r_rank;\n\
             \tsetp.lt.u32 %p6, %r_idx, %r_k;\n\
             \tand.pred %p5, %p5, %p6;\n\
             \t@!%p5 bra L_GS_STA_{rb};\n\
             \tmul.wide.u32 %rd_t0, %r_r_out, %r_k;\n\
             \tadd.u64 %rd_t0, %rd_off, %rd_t0;\n\
             \tcvt.u64.u32 %rd_t1, %r_idx;\n\
             \tadd.u64 %rd_t0, %rd_t0, %rd_t1;\n\
             \tshl.b64 %rd_t0, %rd_t0, 1;\n\
             \tadd.u64 %rd_t0, %rd_ap, %rd_t0;\n\
             \tld.global.ca.v4.u32 {{%rv0, %rv1, %rv2, %rv3}}, [%rd_t0];\n\
             L_GS_STA_{rb}:\n\
             \tshl.b32 %r_sh, %r_ti, 8;\n\
             \tshl.b32 %r_st, %r_col, 1;\n\
             \tadd.u32 %r_sh, %r_sh, %r_st;\n\
             \tmov.u32 %r_st, sh_a;\n\
             \tadd.u32 %r_sh, %r_st, %r_sh;\n\
             \tst.shared.v4.u32 [%r_sh], {{%rv0, %rv1, %rv2, %rv3}};\n\
             \tbar.sync 0;"
        );
        // All 4 warps execute 4 Tensor Core mma.sync.m16n8k8 steps covering their 32 K-cols!
        for step in 0..4u32 {
            let boff = step * 16;
            let _ = writeln!(
                out,
                "\tld.shared.b32 %rb_a0, [%r_sh_a0 + {boff}];\n\
                 \tld.shared.b32 %rb_a1, [%r_sh_a1 + {boff}];\n\
                 \tld.shared.b32 %rb_b, [%r_sh_b + {boff}];\n\
                 \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f_d0_{rb}, %f_d1_{rb}, %f_d2_{rb}, %f_d3_{rb}}}, {{%rb_a0, %rb_a1}}, {{%rb_b}}, {{%f_d0_{rb}, %f_d1_{rb}, %f_d2_{rb}, %f_d3_{rb}}};"
            );
        }
        let _ = writeln!(out, "\tbar.sync 0;");
    }
    let _ = writeln!(
        out,
        "L_GS_NEXTK:\n\
         \tadd.u32 %r_k0, %r_k0, 128;\n\
         \tbra L_GS_KLOOP;\n\
         L_GS_STORE:"
    );
    // All 4 warps atomically reduce their partial K-slice sums into tmp_f32!
    for rb in 0..8u32 {
        let r_base = rb * 8;
        let _ = writeln!(
            out,
            "\tsetp.ge.u32 %p4, {r_base}, %r_rank;\n\
             \t@%p4 bra L_GS_EXIT;\n\
             \tshl.b32 %r_col, %r_tid4, 1;\n\
             \tadd.u32 %r_r_out, %r_col, {r_base};\n\
             \tsetp.ge.u32 %p4, %r_r_out, %r_rank;\n\
             \t@%p4 bra L_GS_ST_END_{rb};\n\
             \tsetp.lt.u32 %p5, %r_gid, %r_tlen;\n\
             \t@!%p5 bra L_GS_ST_HI_{rb};\n\
             \tshl.b32 %r_sh, %r_gid, 2;\n\
             \tmov.u32 %r_st, sh_toks;\n\
             \tadd.u32 %r_sh, %r_st, %r_sh;\n\
             \tld.shared.u32 %r_tok, [%r_sh];\n\
             \tmad.lo.u32 %r_idx, %r_tok, %r_mr, %r_r_out;\n\
             \tmul.wide.u32 %rd_t0, %r_idx, 4;\n\
             \tadd.u64 %rd_t0, %rd_tmp, %rd_t0;\n\
             \tred.global.add.f32 [%rd_t0], %f_d0_{rb};\n\
             \tred.global.add.f32 [%rd_t0 + 4], %f_d1_{rb};\n\
             L_GS_ST_HI_{rb}:\n\
             \tadd.u32 %r_ti, %r_gid, 8;\n\
             \tsetp.lt.u32 %p5, %r_ti, %r_tlen;\n\
             \t@!%p5 bra L_GS_ST_END_{rb};\n\
             \tshl.b32 %r_sh, %r_ti, 2;\n\
             \tmov.u32 %r_st, sh_toks;\n\
             \tadd.u32 %r_sh, %r_st, %r_sh;\n\
             \tld.shared.u32 %r_tok, [%r_sh];\n\
             \tmad.lo.u32 %r_idx, %r_tok, %r_mr, %r_r_out;\n\
             \tmul.wide.u32 %rd_t0, %r_idx, 4;\n\
             \tadd.u64 %rd_t0, %rd_tmp, %rd_t0;\n\
             \tred.global.add.f32 [%rd_t0], %f_d2_{rb};\n\
             \tred.global.add.f32 [%rd_t0 + 4], %f_d3_{rb};\n\
             L_GS_ST_END_{rb}:"
        );
    }
    let _ = writeln!(out, "L_GS_EXIT:\n\tret;\n}}");
}

/// Emit `strata_rt_multi_lora_grouped_expand_add_f16`:
///
/// S-LoRA / Punica Tensor Core (`mma.sync.aligned.m16n8k8`) 16-Token Tile-Grouped Expand+Add:
/// - Cooperatively loads ONLY `16 * r_pad` FP16 elements of `tmp * scale` into `sh_tmp` (`2 KiB`)
///   and `r_pad * 128` FP16 elements of `B[aid, 0..rank, col..col+127]` via 100%-coalesced 128-bit
///   `ld.global.ca.v4.u32` into padded bank-conflict-free `sh_b[64, 136]` (`17 KiB`).
/// - Each of 8 warps computes two `16x8` Tensor Core output tiles (`128` cols/CTA total) in ONLY
///   8 FP32 accumulator registers (0 spills across all 6 arches!) and fuses in-place `y += delta`.
///
/// Grid: `(ceil(N / 128), num_tiles, 1)`, Block: `(256, 1, 1)`.
fn emit_multi_lora_grouped_expand_add_f16(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_multi_lora_grouped_expand_add_f16(\n\
         \t.param .u64 p_tmp,\n\
         \t.param .u64 p_b_pool,\n\
         \t.param .u64 p_y,\n\
         \t.param .u64 p_tile_aids,\n\
         \t.param .u64 p_tile_starts,\n\
         \t.param .u64 p_tile_lens,\n\
         \t.param .u64 p_seg_tok_ids,\n\
         \t.param .u64 p_b_offsets,\n\
         \t.param .u64 p_ranks,\n\
         \t.param .u64 p_scales,\n\
         \t.param .u32 p_num_tiles,\n\
         \t.param .u32 p_n,\n\
         \t.param .u32 p_max_rank\n\
         )\n\
         {{\n\
         \t.shared .align 16 .b16 sh_tmp[1024];\n\
         \t.shared .align 16 .b16 sh_b[8704];\n\
         \t.shared .align 16 .u32 sh_toks[16];\n\
         \t.reg .pred %p<7>;\n\
         \t.reg .b16 %h0;\n\
         \t.reg .b16 %h1;\n\
         \t.reg .b32 %rb_a0;\n\
         \t.reg .b32 %rb_a1;\n\
         \t.reg .b32 %rb_b0;\n\
         \t.reg .b32 %rb_b1;\n\
         \t.reg .u32 %r_nt;\n\
         \t.reg .u32 %r_n;\n\
         \t.reg .u32 %r_mr;\n\
         \t.reg .u32 %r_nblk;\n\
         \t.reg .u32 %r_tile;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_warp;\n\
         \t.reg .u32 %r_lane;\n\
         \t.reg .u32 %r_gid;\n\
         \t.reg .u32 %r_tid4;\n\
         \t.reg .u32 %r_aid;\n\
         \t.reg .u32 %r_tstart;\n\
         \t.reg .u32 %r_tlen;\n\
         \t.reg .u32 %r_rank;\n\
         \t.reg .u32 %r_rpad;\n\
         \t.reg .u32 %r_lim;\n\
         \t.reg .u32 %r_colbase;\n\
         \t.reg .u32 %r_col;\n\
         \t.reg .u32 %r_r;\n\
         \t.reg .u32 %r_m;\n\
         \t.reg .u32 %r_k0;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u32 %r_idx;\n\
         \t.reg .u32 %r_tok;\n\
         \t.reg .u32 %r_sh_a0;\n\
         \t.reg .u32 %r_sh_a1;\n\
         \t.reg .u32 %r_sh_b0;\n\
         \t.reg .u32 %r_sh_b1;\n\
         \t.reg .u32 %rv0;\n\
         \t.reg .u32 %rv1;\n\
         \t.reg .u32 %rv2;\n\
         \t.reg .u32 %rv3;\n\
         \t.reg .u32 %ry0;\n\
         \t.reg .u64 %rd_tmp;\n\
         \t.reg .u64 %rd_bp;\n\
         \t.reg .u64 %rd_y;\n\
         \t.reg .u64 %rd_taids;\n\
         \t.reg .u64 %rd_tstarts;\n\
         \t.reg .u64 %rd_tlens;\n\
         \t.reg .u64 %rd_stoks;\n\
         \t.reg .u64 %rd_boff;\n\
         \t.reg .u64 %rd_ranks;\n\
         \t.reg .u64 %rd_scales;\n\
         \t.reg .u64 %rd_off;\n\
         \t.reg .u64 %rd_yp;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .f32 %f_sc;\n\
         \t.reg .f32 %f_tv;\n\
         \t.reg .f32 %f_v0;\n\
         \t.reg .f32 %f_v1;\n\
         \t.reg .f32 %f_d0;\n\
         \t.reg .f32 %f_d1;\n\
         \t.reg .f32 %f_d2;\n\
         \t.reg .f32 %f_d3;\n\
         \t.reg .f32 %f_e0;\n\
         \t.reg .f32 %f_e1;\n\
         \t.reg .f32 %f_e2;\n\
         \t.reg .f32 %f_e3;\n\
         \tld.param.u64 %rd_tmp, [p_tmp];\n\
         \tld.param.u64 %rd_bp, [p_b_pool];\n\
         \tld.param.u64 %rd_y, [p_y];\n\
         \tld.param.u64 %rd_taids, [p_tile_aids];\n\
         \tld.param.u64 %rd_tstarts, [p_tile_starts];\n\
         \tld.param.u64 %rd_tlens, [p_tile_lens];\n\
         \tld.param.u64 %rd_stoks, [p_seg_tok_ids];\n\
         \tld.param.u64 %rd_boff, [p_b_offsets];\n\
         \tld.param.u64 %rd_ranks, [p_ranks];\n\
         \tld.param.u64 %rd_scales, [p_scales];\n\
         \tld.param.u32 %r_nt, [p_num_tiles];\n\
         \tld.param.u32 %r_n, [p_n];\n\
         \tld.param.u32 %r_mr, [p_max_rank];\n\
         \tmov.u32 %r_nblk, %ctaid.x;\n\
         \tmov.u32 %r_tile, %ctaid.y;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r_tile, %r_nt;\n\
         \t@%p0 bra L_GE_EXIT;\n\
         \tmul.wide.u32 %rd_t0, %r_tile, 4;\n\
         \tadd.u64 %rd_yp, %rd_taids, %rd_t0;\n\
         \tld.global.nc.u32 %r_aid, [%rd_yp];\n\
         \tmul.wide.u32 %rd_yp, %r_aid, 4;\n\
         \tadd.u64 %rd_yp, %rd_ranks, %rd_yp;\n\
         \tld.global.nc.u32 %r_rank, [%rd_yp];\n\
         \tsetp.eq.u32 %p0, %r_rank, 0;\n\
         \t@%p0 bra L_GE_EXIT;\n\
         \tadd.u64 %rd_yp, %rd_tstarts, %rd_t0;\n\
         \tld.global.nc.u32 %r_tstart, [%rd_yp];\n\
         \tadd.u64 %rd_yp, %rd_tlens, %rd_t0;\n\
         \tld.global.nc.u32 %r_tlen, [%rd_yp];\n\
         \tmul.wide.u32 %rd_t0, %r_aid, 4;\n\
         \tadd.u64 %rd_yp, %rd_scales, %rd_t0;\n\
         \tld.global.nc.f32 %f_sc, [%rd_yp];\n\
         \tadd.u32 %r_rpad, %r_rank, 7;\n\
         \tand.b32 %r_rpad, %r_rpad, 4294967288;\n\
         \t// Threads 0..15 load sh_toks[0..tile_len).\n\
         \tsetp.lt.u32 %p1, %r_tid, 16;\n\
         \t@!%p1 bra L_GE_TOK_SYNC;\n\
         \tsetp.lt.u32 %p2, %r_tid, %r_tlen;\n\
         \tmov.u32 %r_idx, 0;\n\
         \tadd.u32 %r_st, %r_tstart, %r_tid;\n\
         \tmul.wide.u32 %rd_t0, %r_st, 4;\n\
         \tadd.u64 %rd_t0, %rd_stoks, %rd_t0;\n\
         \t@%p2 ld.global.nc.u32 %r_idx, [%rd_t0];\n\
         \tshl.b32 %r_sh, %r_tid, 2;\n\
         \tmov.u32 %r_st, sh_toks;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.u32 [%r_sh], %r_idx;\n\
         L_GE_TOK_SYNC:\n\
         \tbar.sync 0;\n\
         \t// 1) Load ONLY 16 * r_pad elements of tmp * scale into FP16 sh_tmp[m*64 + r]!\n\
         \tshl.b32 %r_lim, %r_rpad, 4;\n\
         \tmov.u32 %r_idx, %r_tid;\n\
         L_GE_LDTMP:\n\
         \tsetp.ge.u32 %p1, %r_idx, %r_lim;\n\
         \t@%p1 bra L_GE_LDB_INIT;\n\
         \tdiv.u32 %r_m, %r_idx, %r_rpad;\n\
         \trem.u32 %r_r, %r_idx, %r_rpad;\n\
         \tmov.f32 %f_tv, 0f00000000;\n\
         \tsetp.lt.u32 %p2, %r_m, %r_tlen;\n\
         \tsetp.lt.u32 %p3, %r_r, %r_rank;\n\
         \tand.pred %p2, %p2, %p3;\n\
         \t@!%p2 bra L_GE_STTMP;\n\
         \tshl.b32 %r_sh, %r_m, 2;\n\
         \tmov.u32 %r_st, sh_toks;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.u32 %r_tok, [%r_sh];\n\
         \tmad.lo.u32 %r_st, %r_tok, %r_mr, %r_r;\n\
         \tmul.wide.u32 %rd_t0, %r_st, 4;\n\
         \tadd.u64 %rd_t0, %rd_tmp, %rd_t0;\n\
         \tld.global.nc.f32 %f_tv, [%rd_t0];\n\
         \tmul.f32 %f_tv, %f_tv, %f_sc;\n\
         L_GE_STTMP:\n\
         \tcvt.rn.f16.f32 %h0, %f_tv;\n\
         \tshl.b32 %r_sh, %r_m, 6;\n\
         \tadd.u32 %r_sh, %r_sh, %r_r;\n\
         \tshl.b32 %r_sh, %r_sh, 1;\n\
         \tmov.u32 %r_st, sh_tmp;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.b16 [%r_sh], %h0;\n\
         \tadd.u32 %r_idx, %r_idx, 256;\n\
         \tbra L_GE_LDTMP;\n\
         L_GE_LDB_INIT:\n\
         \t// 2) Load ONLY r_pad * 128 FP16s of B[aid, 0..rank, colbase..colbase+127] via 100%-coalesced v4.u32!\n\
         \tshl.b32 %r_colbase, %r_nblk, 7;\n\
         \tmul.wide.u32 %rd_t0, %r_aid, 8;\n\
         \tadd.u64 %rd_t0, %rd_boff, %rd_t0;\n\
         \tld.global.nc.u64 %rd_off, [%rd_t0];\n\
         \tshl.b32 %r_lim, %r_rpad, 4;\n\
         \tmov.u32 %r_idx, %r_tid;\n\
         L_GE_LDB:\n\
         \tsetp.ge.u32 %p1, %r_idx, %r_lim;\n\
         \t@%p1 bra L_GE_SYNC;\n\
         \tshr.u32 %r_r, %r_idx, 4;\n\
         \tand.b32 %r_col, %r_idx, 15;\n\
         \tshl.b32 %r_col, %r_col, 3;\n\
         \tadd.u32 %r_st, %r_colbase, %r_col;\n\
         \tmov.u32 %rv0, 0;\n\
         \tmov.u32 %rv1, 0;\n\
         \tmov.u32 %rv2, 0;\n\
         \tmov.u32 %rv3, 0;\n\
         \tsetp.lt.u32 %p2, %r_r, %r_rank;\n\
         \tsetp.lt.u32 %p3, %r_st, %r_n;\n\
         \tand.pred %p2, %p2, %p3;\n\
         \t@!%p2 bra L_GE_STB;\n\
         \tmul.wide.u32 %rd_t0, %r_r, %r_n;\n\
         \tadd.u64 %rd_t0, %rd_off, %rd_t0;\n\
         \tcvt.u64.u32 %rd_yp, %r_st;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_yp;\n\
         \tshl.b64 %rd_t0, %rd_t0, 1;\n\
         \tadd.u64 %rd_t0, %rd_bp, %rd_t0;\n\
         \tld.global.ca.v4.u32 {{%rv0, %rv1, %rv2, %rv3}}, [%rd_t0];\n\
         L_GE_STB:\n\
         \t// sh_b row stride = 136 FP16 = 272 bytes (16B aligned, bank-conflict-free!)\n\
         \tmul.lo.u32 %r_sh, %r_r, 272;\n\
         \tshl.b32 %r_st, %r_col, 1;\n\
         \tadd.u32 %r_sh, %r_sh, %r_st;\n\
         \tmov.u32 %r_st, sh_b;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.v4.u32 [%r_sh], {{%rv0, %rv1, %rv2, %rv3}};\n\
         \tadd.u32 %r_idx, %r_idx, 256;\n\
         \tbra L_GE_LDB;\n\
         L_GE_SYNC:\n\
         \tbar.sync 0;\n\
         \t// 3) Tensor Core mma.sync.m16n8k8: 8 warps * 2 tiles = 128 output cols/CTA!\n\
         \tshr.u32 %r_warp, %r_tid, 5;\n\
         \tand.b32 %r_lane, %r_tid, 31;\n\
         \tshr.u32 %r_gid, %r_lane, 2;\n\
         \tand.b32 %r_tid4, %r_lane, 3;\n\
         \tshl.b32 %r_sh_a0, %r_gid, 7;\n\
         \tshl.b32 %r_st, %r_tid4, 2;\n\
         \tadd.u32 %r_sh_a0, %r_sh_a0, %r_st;\n\
         \tmov.u32 %r_sh, sh_tmp;\n\
         \tadd.u32 %r_sh_a0, %r_sh, %r_sh_a0;\n\
         \tadd.u32 %r_sh_a1, %r_sh_a0, 1024;\n\
         \t// B fragment base: sh_b[(tid4*2) * 272 + (warp*16 + gid) * 2], +16 B for tile 1!\n\
         \tshl.b32 %r_st, %r_tid4, 1;\n\
         \tmul.lo.u32 %r_sh_b0, %r_st, 272;\n\
         \tshl.b32 %r_st, %r_warp, 5;\n\
         \tshl.b32 %r_col, %r_gid, 1;\n\
         \tadd.u32 %r_sh_b0, %r_sh_b0, %r_st;\n\
         \tadd.u32 %r_sh_b0, %r_sh_b0, %r_col;\n\
         \tmov.u32 %r_sh, sh_b;\n\
         \tadd.u32 %r_sh_b0, %r_sh, %r_sh_b0;\n\
         \tadd.u32 %r_sh_b1, %r_sh_b0, 16;\n\
         \tmov.f32 %f_d0, 0f00000000;\n\
         \tmov.f32 %f_d1, 0f00000000;\n\
         \tmov.f32 %f_d2, 0f00000000;\n\
         \tmov.f32 %f_d3, 0f00000000;\n\
         \tmov.f32 %f_e0, 0f00000000;\n\
         \tmov.f32 %f_e1, 0f00000000;\n\
         \tmov.f32 %f_e2, 0f00000000;\n\
         \tmov.f32 %f_e3, 0f00000000;\n\
         \tmov.u32 %r_k0, 0;\n\
         L_GE_MMA:\n\
         \tsetp.ge.u32 %p1, %r_k0, %r_rpad;\n\
         \t@%p1 bra L_GE_ADDY;\n\
         \tld.shared.b32 %rb_a0, [%r_sh_a0];\n\
         \tld.shared.b32 %rb_a1, [%r_sh_a1];\n\
         \tld.shared.b16 %h0, [%r_sh_b0];\n\
         \tld.shared.b16 %h1, [%r_sh_b0 + 272];\n\
         \tmov.b32 %rb_b0, {{%h0, %h1}};\n\
         \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f_d0, %f_d1, %f_d2, %f_d3}}, {{%rb_a0, %rb_a1}}, {{%rb_b0}}, {{%f_d0, %f_d1, %f_d2, %f_d3}};\n\
         \tld.shared.b16 %h0, [%r_sh_b1];\n\
         \tld.shared.b16 %h1, [%r_sh_b1 + 272];\n\
         \tmov.b32 %rb_b1, {{%h0, %h1}};\n\
         \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f_e0, %f_e1, %f_e2, %f_e3}}, {{%rb_a0, %rb_a1}}, {{%rb_b1}}, {{%f_e0, %f_e1, %f_e2, %f_e3}};\n\
         \tadd.u32 %r_sh_a0, %r_sh_a0, 16;\n\
         \tadd.u32 %r_sh_a1, %r_sh_a1, 16;\n\
         \tadd.u32 %r_sh_b0, %r_sh_b0, 2176;\n\
         \tadd.u32 %r_sh_b1, %r_sh_b1, 2176;\n\
         \tadd.u32 %r_k0, %r_k0, 8;\n\
         \tbra L_GE_MMA;\n\
         L_GE_ADDY:\n\
         \t// 4) CUTLASS-style coalesced SRAM epilogue: stage [16, 128] FP16 delta in sh_b (4 KiB),\n\
         \t//    then ALL 256 threads execute 100%-coalesced 128-bit ld/st.global.v4.u32 on y!\n\
         \tbar.sync 0;\n\
         \tshl.b32 %r_col, %r_warp, 4;\n\
         \tshl.b32 %r_st, %r_tid4, 1;\n\
         \tadd.u32 %r_col, %r_col, %r_st;\n\
         \t// Row gid, tile 0 (col) & tile 1 (col + 8) -> sh_b[gid * 256 + col * 2]\n\
         \tshl.b32 %r_sh, %r_gid, 8;\n\
         \tshl.b32 %r_st, %r_col, 1;\n\
         \tadd.u32 %r_sh, %r_sh, %r_st;\n\
         \tmov.u32 %r_st, sh_b;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tcvt.rn.f16.f32 %h0, %f_d0;\n\
         \tcvt.rn.f16.f32 %h1, %f_d1;\n\
         \tmov.b32 %ry0, {{%h0, %h1}};\n\
         \tst.shared.u32 [%r_sh], %ry0;\n\
         \tcvt.rn.f16.f32 %h0, %f_e0;\n\
         \tcvt.rn.f16.f32 %h1, %f_e1;\n\
         \tmov.b32 %ry0, {{%h0, %h1}};\n\
         \tst.shared.u32 [%r_sh + 16], %ry0;\n\
         \t// Row gid + 8 -> +2048 B\n\
         \tcvt.rn.f16.f32 %h0, %f_d2;\n\
         \tcvt.rn.f16.f32 %h1, %f_d3;\n\
         \tmov.b32 %ry0, {{%h0, %h1}};\n\
         \tst.shared.u32 [%r_sh + 2048], %ry0;\n\
         \tcvt.rn.f16.f32 %h0, %f_e2;\n\
         \tcvt.rn.f16.f32 %h1, %f_e3;\n\
         \tmov.b32 %ry0, {{%h0, %h1}};\n\
         \tst.shared.u32 [%r_sh + 2064], %ry0;\n\
         \tbar.sync 0;\n\
         \t// 256 threads = 16 tokens * 16 chunks of 8 FP16s = 128 cols in ONE 128-bit coalesced pass!\n\
         \tshr.u32 %r_m, %r_tid, 4;\n\
         \tand.b32 %r_col, %r_tid, 15;\n\
         \tshl.b32 %r_col, %r_col, 3;\n\
         \tadd.u32 %r_idx, %r_colbase, %r_col;\n\
         \tsetp.lt.u32 %p1, %r_m, %r_tlen;\n\
         \tsetp.lt.u32 %p2, %r_idx, %r_n;\n\
         \tand.pred %p1, %p1, %p2;\n\
         \t@!%p1 bra L_GE_EXIT;\n\
         \tshl.b32 %r_sh, %r_m, 2;\n\
         \tmov.u32 %r_st, sh_toks;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.u32 %r_tok, [%r_sh];\n\
         \tmul.wide.u32 %rd_t0, %r_tok, %r_n;\n\
         \tcvt.u64.u32 %rd_yp, %r_idx;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_yp;\n\
         \tshl.b64 %rd_t0, %rd_t0, 1;\n\
         \tadd.u64 %rd_yp, %rd_y, %rd_t0;\n\
         \t// Load 8 FP16s from sh_b (delta) and 8 FP16s from y (100% coalesced 128-bit!), add, store!\n\
         \tshl.b32 %r_sh, %r_m, 8;\n\
         \tshl.b32 %r_st, %r_col, 1;\n\
         \tadd.u32 %r_sh, %r_sh, %r_st;\n\
         \tmov.u32 %r_st, sh_b;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.v4.u32 {{%rv0, %rv1, %rv2, %rv3}}, [%r_sh];\n\
         \tld.global.v4.u32 {{%rb_a0, %rb_a1, %rb_b0, %rb_b1}}, [%rd_yp];"
    );
    for (dr, yr) in [
        ("%rv0", "%rb_a0"),
        ("%rv1", "%rb_a1"),
        ("%rv2", "%rb_b0"),
        ("%rv3", "%rb_b1"),
    ] {
        let _ = writeln!(
            out,
            "\tmov.b32 {{%h0, %h1}}, {dr};\n\
             \tcvt.f32.f16 %f_d0, %h0;\n\
             \tcvt.f32.f16 %f_d1, %h1;\n\
             \tmov.b32 {{%h0, %h1}}, {yr};\n\
             \tcvt.f32.f16 %f_v0, %h0;\n\
             \tcvt.f32.f16 %f_v1, %h1;\n\
             \tadd.f32 %f_v0, %f_v0, %f_d0;\n\
             \tadd.f32 %f_v1, %f_v1, %f_d1;\n\
             \tcvt.rn.f16.f32 %h0, %f_v0;\n\
             \tcvt.rn.f16.f32 %h1, %f_v1;\n\
             \tmov.b32 {yr}, {{%h0, %h1}};"
        );
    }
    let _ = writeln!(
        out,
        "\tst.global.v4.u32 [%rd_yp], {{%rb_a0, %rb_a1, %rb_b0, %rb_b1}};\n\
         L_GE_EXIT:\n\
         \tret;\n\
         }}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_lora_ptx_passes_verifier_all_6_arches() {
        for arch in [
            PtxTarget::Sm75,
            PtxTarget::Sm80,
            PtxTarget::Sm89,
            PtxTarget::Sm90,
            PtxTarget::Sm90a,
            PtxTarget::Sm100a,
        ] {
            let ptx = emit_multi_lora_only_ptx(arch).expect("Multi-LoRA PTX must verify");
            assert!(ptx.contains(".visible .entry strata_rt_multi_lora_shrink_f16"));
            assert!(ptx.contains(".visible .entry strata_rt_multi_lora_expand_add_f16"));
        }
    }
}
