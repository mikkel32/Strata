//! Milestone 57 — Matrix-Absorbed Tensor Core `FlashMLA` Split-KV Decode & Multi-Token Verify
//! (`#![forbid(unsafe_code)]`, 0-spill ELF64 CUBINs across `sm_75`..`sm_100a`).
//!
//! DeepSeek-V3 / V4 Multi-Head Latent Attention (MLA) with Algebraic Matrix Absorption:
//! - Pre-absorbs `W_UK` into queries (`q_abs = q_nope @ W_UK` of shape `[M, H, d_c]`, `d_c <= 512`)
//!   and `W_UV` into output projection, attending DIRECTLY against the single compressed latent
//!   KV vector `c_KV [num_pages, page_size, d_c]` + decoupled RoPE key `k_R [num_pages, page_size, d_r]`
//!   (`d_r <= 64`) — NEVER decompressing full `K, V` matrices to HBM (`35.6x` FP16 / `63.6x` FP8
//!   smaller KV cache!).
//! - **32-Head / CTA Tensor Core Shared-Latent Reuse (`256` threads = `2` groups × `4` warps):**
//!   All 256 threads cooperatively burst-load `TILE_T = 16` paged latent tokens via vectorized
//!   128-bit `ld.global.cs.v4.u32` into padded FP16 SRAM (`sh_c[16, 520]`, `16.25 KiB`, zero
//!   bank conflicts) ONCE per tile and reuse it across **32 query heads simultaneously** (`32x`
//!   HBM amplification!).
//! - Each 4-warp group splits `d_c = 512` into `4 × 128` columns in registers, executing native
//!   hardware **`mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`** Tensor Core instructions for
//!   BOTH `Q_abs @ C_KV^T + Q_rope @ K_R^T` scores AND `P @ C_KV` value accumulation (exact FP32
//!   accumulators & online FlashAttention-2 safe softmax, zero `P` SRAM round-trips!).
//! - Supports BOTH **FP16** (`kv_mode = 0`) and **OCP FP8 E4M3FN** (`kv_mode = 1`) paged latent
//!   caches, arbitrary `page_size`, `M = 1..16` speculative tokens, and Split-KV parallelism.

use std::fmt::Write;

use crate::emit_header;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing only the M57 Matrix-Absorbed `FlashMLA` kernels.
pub fn emit_flash_mla_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = emit_header(target);
    emit_flash_mla_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Append all M57 Matrix-Absorbed `FlashMLA` Split-KV decode & LSE-merge kernels.
pub(crate) fn emit_flash_mla_kernels(_target: PtxTarget, out: &mut String) {
    emit_flash_mla_decode_split(out);
    out.push('\n');
    emit_flash_mla_split_reduce(out);
}

/// Emit `strata_rt_flash_mla_decode_split`:
///
/// Grid: `(ceil(n_heads / 32), n_splits, M)`, Block: `(256, 1, 1)` (`8` warps = `32` heads/CTA).
fn emit_flash_mla_decode_split(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_flash_mla_decode_split(\n\
         \t.param .u64 p_q_abs,\n\
         \t.param .u64 p_q_rope,\n\
         \t.param .u64 p_c_kv,\n\
         \t.param .u64 p_k_rope,\n\
         \t.param .u64 p_c_scales,\n\
         \t.param .u64 p_page_table,\n\
         \t.param .u64 p_partial_o,\n\
         \t.param .u64 p_partial_m,\n\
         \t.param .u64 p_partial_l,\n\
         \t.param .u32 p_m_tokens,\n\
         \t.param .u32 p_n_heads,\n\
         \t.param .u32 p_d_c,\n\
         \t.param .u32 p_d_r,\n\
         \t.param .u32 p_seq_len,\n\
         \t.param .u32 p_page_size,\n\
         \t.param .u32 p_n_splits,\n\
         \t.param .u32 p_kv_mode,\n\
         \t.param .f32 p_scale\n\
         )\n\
         {{\n\
         \t// 16-token FP16 SRAM tile (26.375 KiB total, 16-byte aligned rows, bank-conflict-free!):\n\
         \t// sh_c: 16 * 520 FP16 = 16,640 B (row stride 1040 B)\n\
         \t// sh_kr: 16 * 64 FP16 = 2,048 B (row stride 128 B)\n\
         \t// sh_scores: 2 groups * 4 warps * 16 heads * 16 tokens FP32 = 8,192 B\n\
         \t.shared .align 16 .b16 sh_c[8320];\n\
         \t.shared .align 16 .b16 sh_kr[1024];\n\
         \t.shared .align 16 .f32 sh_scores[2048];\n\
         \t.shared .align 16 .u32 sh_phys[16];\n\
         \t.shared .align 16 .f32 sh_sc[16];\n\
         \t.reg .pred %p<12>;\n\
         \t.reg .b16 %h0;\n\
         \t.reg .b16 %h1;\n\
         \t.reg .u32 %r_m;\n\
         \t.reg .u32 %r_nh;\n\
         \t.reg .u32 %r_dc;\n\
         \t.reg .u32 %r_dr;\n\
         \t.reg .u32 %r_seq;\n\
         \t.reg .u32 %r_pgsz;\n\
         \t.reg .u32 %r_nsplits;\n\
         \t.reg .u32 %r_kvmode;\n\
         \t.reg .u32 %r_hgrp;\n\
         \t.reg .u32 %r_sp;\n\
         \t.reg .u32 %r_tok;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_warp;\n\
         \t.reg .u32 %r_lane;\n\
         \t.reg .u32 %r_grp;\n\
         \t.reg .u32 %r_w;\n\
         \t.reg .u32 %r_gid;\n\
         \t.reg .u32 %r_tid4;\n\
         \t.reg .u32 %r_h0;\n\
         \t.reg .u32 %r_h1;\n\
         \t.reg .u32 %r_tstart;\n\
         \t.reg .u32 %r_tend;\n\
         \t.reg .u32 %r_tchunk;\n\
         \t.reg .u32 %r_t;\n\
         \t.reg .u32 %r_tcnt;\n\
         \t.reg .u32 %r_tcur;\n\
         \t.reg .u32 %r_lpg;\n\
         \t.reg .u32 %r_ppg;\n\
         \t.reg .u32 %r_slot;\n\
         \t.reg .u32 %r_phys;\n\
         \t.reg .u32 %r_chunk;\n\
         \t.reg .u32 %r_ti;\n\
         \t.reg .u32 %r_col;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_sh2;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u32 %r_sb0;\n\
         \t.reg .u32 %r_sb1;\n\
         \t.reg .u32 %r_sb_kr0;\n\
         \t.reg .u32 %r_sb_kr1;\n\
         \t.reg .u32 %r_vb0;\n\
         \t.reg .u32 %r_vb1;\n\
         \t.reg .u32 %r_vb2;\n\
         \t.reg .u32 %r_vb3;\n\
         \t.reg .u32 %r_sc_base;\n\
         \t.reg .u32 %r_v0;\n\
         \t.reg .u32 %r_v1;\n\
         \t.reg .u32 %r_v2;\n\
         \t.reg .u32 %r_v3;\n\
         \t.reg .b32 %r_b;\n\
         \t.reg .u32 %r_w32;\n\
         \t.reg .u32 %r_by;\n\
         \t.reg .u32 %r_sgn;\n\
         \t.reg .u32 %r_exp;\n\
         \t.reg .u32 %r_man;\n\
         \t.reg .u32 %r_f32b;\n\
         \t.reg .u32 %r_p0;\n\
         \t.reg .u32 %r_p1;\n\
         \t.reg .b32 %r_pa0_0;\n\
         \t.reg .b32 %r_pa1_0;\n\
         \t.reg .b32 %r_pa0_1;\n\
         \t.reg .b32 %r_pa1_1;\n\
         \t.reg .u32 %r_oh;\n\
         \t.reg .u32 %r_idx;\n\
         \t.reg .b32 %r_qa0_<16>;\n\
         \t.reg .b32 %r_qa1_<16>;\n\
         \t.reg .b32 %r_qr0_<2>;\n\
         \t.reg .b32 %r_qr1_<2>;\n\
         \t.reg .u64 %rd_qa;\n\
         \t.reg .u64 %rd_qr;\n\
         \t.reg .u64 %rd_ckv;\n\
         \t.reg .u64 %rd_kr;\n\
         \t.reg .u64 %rd_csc;\n\
         \t.reg .u64 %rd_pt;\n\
         \t.reg .u64 %rd_po;\n\
         \t.reg .u64 %rd_pm;\n\
         \t.reg .u64 %rd_pl;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .u64 %rd_t1;\n\
         \t.reg .f32 %f_scale;\n\
         \t.reg .f32 %f_sc;\n\
         \t.reg .f32 %f_m0;\n\
         \t.reg .f32 %f_l0;\n\
         \t.reg .f32 %f_m1;\n\
         \t.reg .f32 %f_l1;\n\
         \t.reg .f32 %f_s0_0;\n\
         \t.reg .f32 %f_s0_1;\n\
         \t.reg .f32 %f_s0_2;\n\
         \t.reg .f32 %f_s0_3;\n\
         \t.reg .f32 %f_s1_0;\n\
         \t.reg .f32 %f_s1_1;\n\
         \t.reg .f32 %f_s1_2;\n\
         \t.reg .f32 %f_s1_3;\n\
         \t.reg .f32 %f_rm0;\n\
         \t.reg .f32 %f_rm1;\n\
         \t.reg .f32 %f_mn0;\n\
         \t.reg .f32 %f_mn1;\n\
         \t.reg .f32 %f_al0;\n\
         \t.reg .f32 %f_al1;\n\
         \t.reg .f32 %f_ps0;\n\
         \t.reg .f32 %f_ps1;\n\
         \t.reg .f32 %f_shfl;\n\
         \t.reg .f32 %f_v0;\n\
         \t.reg .f32 %f_v1;\n\
         \t.reg .f32 %f_inv0;\n\
         \t.reg .f32 %f_inv1;\n\
         \t.reg .f32 %f_o0_<16>;\n\
         \t.reg .f32 %f_o1_<16>;\n\
         \t.reg .f32 %f_o2_<16>;\n\
         \t.reg .f32 %f_o3_<16>;\n\
         \tld.param.u64 %rd_qa, [p_q_abs];\n\
         \tld.param.u64 %rd_qr, [p_q_rope];\n\
         \tld.param.u64 %rd_ckv, [p_c_kv];\n\
         \tld.param.u64 %rd_kr, [p_k_rope];\n\
         \tld.param.u64 %rd_csc, [p_c_scales];\n\
         \tld.param.u64 %rd_pt, [p_page_table];\n\
         \tld.param.u64 %rd_po, [p_partial_o];\n\
         \tld.param.u64 %rd_pm, [p_partial_m];\n\
         \tld.param.u64 %rd_pl, [p_partial_l];\n\
         \tld.param.u32 %r_m, [p_m_tokens];\n\
         \tld.param.u32 %r_nh, [p_n_heads];\n\
         \tld.param.u32 %r_dc, [p_d_c];\n\
         \tld.param.u32 %r_dr, [p_d_r];\n\
         \tld.param.u32 %r_seq, [p_seq_len];\n\
         \tld.param.u32 %r_pgsz, [p_page_size];\n\
         \tld.param.u32 %r_nsplits, [p_n_splits];\n\
         \tld.param.u32 %r_kvmode, [p_kv_mode];\n\
         \tld.param.f32 %f_scale, [p_scale];\n\
         \tmov.u32 %r_hgrp, %ctaid.x;\n\
         \tmov.u32 %r_sp, %ctaid.y;\n\
         \tmov.u32 %r_tok, %ctaid.z;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r_tok, %r_m;\n\
         \t@%p0 bra L_MLA_EXIT;\n\
         \tshr.u32 %r_warp, %r_tid, 5;\n\
         \tand.b32 %r_lane, %r_tid, 31;\n\
         \tshr.u32 %r_grp, %r_warp, 2;\n\
         \tand.b32 %r_w, %r_warp, 3;\n\
         \tshr.u32 %r_gid, %r_lane, 2;\n\
         \tand.b32 %r_tid4, %r_lane, 3;\n\
         \t// head0 = ((ctaid.x * 2 + grp) * 16) + gid; head1 = head0 + 8\n\
         \tshl.b32 %r_h0, %r_hgrp, 5;\n\
         \tshl.b32 %r_st, %r_grp, 4;\n\
         \tadd.u32 %r_h0, %r_h0, %r_st;\n\
         \tadd.u32 %r_h0, %r_h0, %r_gid;\n\
         \tadd.u32 %r_h1, %r_h0, 8;\n\
         \tsetp.lt.u32 %p1, %r_h0, %r_nh;\n\
         \tsetp.lt.u32 %p2, %r_h1, %r_nh;\n\
         \t// Split sequence range [t_start .. t_end)\n\
         \tadd.u32 %r_tchunk, %r_seq, %r_nsplits;\n\
         \tsub.u32 %r_tchunk, %r_tchunk, 1;\n\
         \tdiv.u32 %r_tchunk, %r_tchunk, %r_nsplits;\n\
         \tmul.lo.u32 %r_tstart, %r_sp, %r_tchunk;\n\
         \tadd.u32 %r_tend, %r_tstart, %r_tchunk;\n\
         \tmin.u32 %r_tend, %r_tend, %r_seq;"
    );

    // Zero all 64 FP32 O accumulators + 36 FP16 Q fragments.
    for c in 0..16u32 {
        let _ = writeln!(
            out,
            "\tmov.b32 %r_qa0_{c}, 0;\n\
             \tmov.b32 %r_qa1_{c}, 0;\n\
             \tmov.f32 %f_o0_{c}, 0f00000000;\n\
             \tmov.f32 %f_o1_{c}, 0f00000000;\n\
             \tmov.f32 %f_o2_{c}, 0f00000000;\n\
             \tmov.f32 %f_o3_{c}, 0f00000000;"
        );
    }
    for kr in 0..2u32 {
        let _ = writeln!(out, "\tmov.b32 %r_qr0_{kr}, 0;\n\tmov.b32 %r_qr1_{kr}, 0;");
    }

    // Load Q_abs[tok, head0, w*128 + c*8 + tid4*2 .. +1] -> %r_qa0_c (FP16x2).
    let _ = writeln!(
        out,
        "\t@!%p1 bra L_MLA_LD_Q1;\n\
         \tmad.lo.u32 %r_oh, %r_tok, %r_nh, %r_h0;\n\
         \tmul.wide.u32 %rd_t0, %r_oh, %r_dc;\n\
         \tshl.b64 %rd_t0, %rd_t0, 2;\n\
         \tadd.u64 %rd_t0, %rd_qa, %rd_t0;\n\
         \tshl.b32 %r_st, %r_w, 7;\n\
         \tshl.b32 %r_col, %r_tid4, 1;\n\
         \tadd.u32 %r_st, %r_st, %r_col;"
    );
    for c in 0..16u32 {
        let off = c * 8;
        let _ = writeln!(
            out,
            "\tadd.u32 %r_col, %r_st, {off};\n\
             \tsetp.lt.u32 %p3, %r_col, %r_dc;\n\
             \tmov.f32 %f_v0, 0f00000000;\n\
             \tmov.f32 %f_v1, 0f00000000;\n\
             \tmul.wide.u32 %rd_t1, %r_col, 4;\n\
             \tadd.u64 %rd_t1, %rd_t0, %rd_t1;\n\
             \t@%p3 ld.global.nc.f32 %f_v0, [%rd_t1];\n\
             \tadd.u32 %r_idx, %r_col, 1;\n\
             \tsetp.lt.u32 %p4, %r_idx, %r_dc;\n\
             \t@%p4 ld.global.nc.f32 %f_v1, [%rd_t1 + 4];\n\
             \tcvt.rn.f16.f32 %h0, %f_v0;\n\
             \tcvt.rn.f16.f32 %h1, %f_v1;\n\
             \tmov.b32 %r_qa0_{c}, {{%h0, %h1}};"
        );
    }
    // Load Q_rope[tok, head0, w*16 + kr*8 + tid4*2 .. +1] -> %r_qr0_kr.
    let _ = writeln!(
        out,
        "\tmul.wide.u32 %rd_t0, %r_oh, %r_dr;\n\
         \tshl.b64 %rd_t0, %rd_t0, 2;\n\
         \tadd.u64 %rd_t0, %rd_qr, %rd_t0;\n\
         \tshl.b32 %r_st, %r_w, 4;\n\
         \tshl.b32 %r_col, %r_tid4, 1;\n\
         \tadd.u32 %r_st, %r_st, %r_col;"
    );
    for kr in 0..2u32 {
        let off = kr * 8;
        let _ = writeln!(
            out,
            "\tadd.u32 %r_col, %r_st, {off};\n\
             \tsetp.lt.u32 %p3, %r_col, %r_dr;\n\
             \tmov.f32 %f_v0, 0f00000000;\n\
             \tmov.f32 %f_v1, 0f00000000;\n\
             \tmul.wide.u32 %rd_t1, %r_col, 4;\n\
             \tadd.u64 %rd_t1, %rd_t0, %rd_t1;\n\
             \t@%p3 ld.global.nc.f32 %f_v0, [%rd_t1];\n\
             \tadd.u32 %r_idx, %r_col, 1;\n\
             \tsetp.lt.u32 %p4, %r_idx, %r_dr;\n\
             \t@%p4 ld.global.nc.f32 %f_v1, [%rd_t1 + 4];\n\
             \tcvt.rn.f16.f32 %h0, %f_v0;\n\
             \tcvt.rn.f16.f32 %h1, %f_v1;\n\
             \tmov.b32 %r_qr0_{kr}, {{%h0, %h1}};"
        );
    }

    // Load Q_abs & Q_rope for head1 = head0 + 8 -> %r_qa1_c, %r_qr1_kr.
    let _ = writeln!(
        out,
        "L_MLA_LD_Q1:\n\
         \t@!%p2 bra L_MLA_Q_DONE;\n\
         \tmad.lo.u32 %r_oh, %r_tok, %r_nh, %r_h1;\n\
         \tmul.wide.u32 %rd_t0, %r_oh, %r_dc;\n\
         \tshl.b64 %rd_t0, %rd_t0, 2;\n\
         \tadd.u64 %rd_t0, %rd_qa, %rd_t0;\n\
         \tshl.b32 %r_st, %r_w, 7;\n\
         \tshl.b32 %r_col, %r_tid4, 1;\n\
         \tadd.u32 %r_st, %r_st, %r_col;"
    );
    for c in 0..16u32 {
        let off = c * 8;
        let _ = writeln!(
            out,
            "\tadd.u32 %r_col, %r_st, {off};\n\
             \tsetp.lt.u32 %p3, %r_col, %r_dc;\n\
             \tmov.f32 %f_v0, 0f00000000;\n\
             \tmov.f32 %f_v1, 0f00000000;\n\
             \tmul.wide.u32 %rd_t1, %r_col, 4;\n\
             \tadd.u64 %rd_t1, %rd_t0, %rd_t1;\n\
             \t@%p3 ld.global.nc.f32 %f_v0, [%rd_t1];\n\
             \tadd.u32 %r_idx, %r_col, 1;\n\
             \tsetp.lt.u32 %p4, %r_idx, %r_dc;\n\
             \t@%p4 ld.global.nc.f32 %f_v1, [%rd_t1 + 4];\n\
             \tcvt.rn.f16.f32 %h0, %f_v0;\n\
             \tcvt.rn.f16.f32 %h1, %f_v1;\n\
             \tmov.b32 %r_qa1_{c}, {{%h0, %h1}};"
        );
    }
    let _ = writeln!(
        out,
        "\tmul.wide.u32 %rd_t0, %r_oh, %r_dr;\n\
         \tshl.b64 %rd_t0, %rd_t0, 2;\n\
         \tadd.u64 %rd_t0, %rd_qr, %rd_t0;\n\
         \tshl.b32 %r_st, %r_w, 4;\n\
         \tshl.b32 %r_col, %r_tid4, 1;\n\
         \tadd.u32 %r_st, %r_st, %r_col;"
    );
    for kr in 0..2u32 {
        let off = kr * 8;
        let _ = writeln!(
            out,
            "\tadd.u32 %r_col, %r_st, {off};\n\
             \tsetp.lt.u32 %p3, %r_col, %r_dr;\n\
             \tmov.f32 %f_v0, 0f00000000;\n\
             \tmov.f32 %f_v1, 0f00000000;\n\
             \tmul.wide.u32 %rd_t1, %r_col, 4;\n\
             \tadd.u64 %rd_t1, %rd_t0, %rd_t1;\n\
             \t@%p3 ld.global.nc.f32 %f_v0, [%rd_t1];\n\
             \tadd.u32 %r_idx, %r_col, 1;\n\
             \tsetp.lt.u32 %p4, %r_idx, %r_dr;\n\
             \t@%p4 ld.global.nc.f32 %f_v1, [%rd_t1 + 4];\n\
             \tcvt.rn.f16.f32 %h0, %f_v0;\n\
             \tcvt.rn.f16.f32 %h1, %f_v1;\n\
             \tmov.b32 %r_qr1_{kr}, {{%h0, %h1}};"
        );
    }

    // Precompute invariant SRAM pointers used inside every TILE_T = 16 iteration!
    let _ = writeln!(
        out,
        "L_MLA_Q_DONE:\n\
         \t// QK operand B pointers: sh_c[(nt*8 + gid)*1040 + (w*128 + tid4*2)*2]\n\
         \tmul.lo.u32 %r_sb0, %r_gid, 1040;\n\
         \tshl.b32 %r_st, %r_w, 8;\n\
         \tshl.b32 %r_col, %r_tid4, 2;\n\
         \tadd.u32 %r_sb0, %r_sb0, %r_st;\n\
         \tadd.u32 %r_sb0, %r_sb0, %r_col;\n\
         \tmov.u32 %r_sh, sh_c;\n\
         \tadd.u32 %r_sb0, %r_sh, %r_sb0;\n\
         \tadd.u32 %r_sb1, %r_sb0, 8320;\n\
         \t// RoPE operand B pointers: sh_kr[(nt*8 + gid)*128 + (w*16 + tid4*2)*2]\n\
         \tshl.b32 %r_sb_kr0, %r_gid, 7;\n\
         \tshl.b32 %r_st, %r_w, 5;\n\
         \tadd.u32 %r_sb_kr0, %r_sb_kr0, %r_st;\n\
         \tadd.u32 %r_sb_kr0, %r_sb_kr0, %r_col;\n\
         \tmov.u32 %r_sh, sh_kr;\n\
         \tadd.u32 %r_sb_kr0, %r_sh, %r_sb_kr0;\n\
         \tadd.u32 %r_sb_kr1, %r_sb_kr0, 1024;\n\
         \t// PV operand B pointers: sh_c[(kt*8 + tid4*2 + 0/1)*1040 + (w*128 + gid)*2]\n\
         \tshl.b32 %r_st, %r_tid4, 1;\n\
         \tmul.lo.u32 %r_vb0, %r_st, 1040;\n\
         \tshl.b32 %r_st, %r_w, 8;\n\
         \tshl.b32 %r_col, %r_gid, 1;\n\
         \tadd.u32 %r_vb0, %r_vb0, %r_st;\n\
         \tadd.u32 %r_vb0, %r_vb0, %r_col;\n\
         \tmov.u32 %r_sh, sh_c;\n\
         \tadd.u32 %r_vb0, %r_sh, %r_vb0;\n\
         \tadd.u32 %r_vb1, %r_vb0, 1040;\n\
         \tadd.u32 %r_vb2, %r_vb0, 8320;\n\
         \tadd.u32 %r_vb3, %r_vb2, 1040;\n\
         \t// Base pointer in sh_scores for group `grp`, head `gid`, col `tid4*2`: ((grp*4)*16 + gid)*16 + tid4*2\n\
         \tshl.b32 %r_sc_base, %r_grp, 10;\n\
         \tshl.b32 %r_st, %r_gid, 4;\n\
         \tshl.b32 %r_col, %r_tid4, 1;\n\
         \tadd.u32 %r_sc_base, %r_sc_base, %r_st;\n\
         \tadd.u32 %r_sc_base, %r_sc_base, %r_col;\n\
         \tshl.b32 %r_sc_base, %r_sc_base, 2;\n\
         \tmov.u32 %r_sh, sh_scores;\n\
         \tadd.u32 %r_sc_base, %r_sh, %r_sc_base;\n\
         \tmov.f32 %f_m0, 0fff800000;\n\
         \tmov.f32 %f_l0, 0f00000000;\n\
         \tmov.f32 %f_m1, 0fff800000;\n\
         \tmov.f32 %f_l1, 0f00000000;\n\
         \tmov.u32 %r_t, %r_tstart;\n\
         L_MLA_TILE_LOOP:\n\
         \tsetp.ge.u32 %p3, %r_t, %r_tend;\n\
         \t@%p3 bra L_MLA_STORE;\n\
         \tsub.u32 %r_tcnt, %r_tend, %r_t;\n\
         \tmin.u32 %r_tcnt, %r_tcnt, 16;\n\
         \t// Threads 0..15 resolve page table & FP8 token scales for this 16-token tile.\n\
         \tsetp.lt.u32 %p4, %r_tid, 16;\n\
         \t@!%p4 bra L_MLA_META_SYNC;\n\
         \tsetp.lt.u32 %p5, %r_tid, %r_tcnt;\n\
         \tmov.u32 %r_phys, 0;\n\
         \tmov.f32 %f_sc, 0f3f800000;\n\
         \t@!%p5 bra L_MLA_META_ST;\n\
         \tadd.u32 %r_tcur, %r_t, %r_tid;\n\
         \tsetp.eq.u64 %p6, %rd_pt, 0;\n\
         \t@%p6 mov.u32 %r_phys, %r_tcur;\n\
         \t@%p6 bra L_MLA_META_SC;\n\
         \tdiv.u32 %r_lpg, %r_tcur, %r_pgsz;\n\
         \trem.u32 %r_slot, %r_tcur, %r_pgsz;\n\
         \tmul.wide.u32 %rd_t0, %r_lpg, 4;\n\
         \tadd.u64 %rd_t1, %rd_pt, %rd_t0;\n\
         \tld.global.nc.u32 %r_ppg, [%rd_t1];\n\
         \tmad.lo.u32 %r_phys, %r_ppg, %r_pgsz, %r_slot;\n\
         L_MLA_META_SC:\n\
         \tsetp.ne.u32 %p6, %r_kvmode, 0;\n\
         \tsetp.ne.u64 %p7, %rd_csc, 0;\n\
         \tand.pred %p6, %p6, %p7;\n\
         \tmul.wide.u32 %rd_t0, %r_phys, 4;\n\
         \tadd.u64 %rd_t1, %rd_csc, %rd_t0;\n\
         \t@%p6 ld.global.nc.f32 %f_sc, [%rd_t1];\n\
         L_MLA_META_ST:\n\
         \tshl.b32 %r_sh, %r_tid, 2;\n\
         \tmov.u32 %r_st, sh_phys;\n\
         \tadd.u32 %r_sh2, %r_st, %r_sh;\n\
         \tst.shared.u32 [%r_sh2], %r_phys;\n\
         \tmov.u32 %r_st, sh_sc;\n\
         \tadd.u32 %r_sh2, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_sh2], %f_sc;\n\
         L_MLA_META_SYNC:\n\
         \tbar.sync 0;\n\
         \t// Cooperative 128-bit vectorized HBM -> SRAM load of 16 tokens!\n\
         \tsetp.ne.u32 %p4, %r_kvmode, 0;\n\
         \t@%p4 bra L_MLA_LD_FP8;"
    );

    // Mode 0: FP16 c_KV — 4 vectorized ld.global.cs.v4.u32 per thread (16 tokens * 512 FP16 = 16 KiB!).
    for iter in 0..4u32 {
        let base_chunk = iter * 256;
        let _ = writeln!(
            out,
            "\tadd.u32 %r_chunk, %r_tid, {base_chunk};\n\
             \tshr.u32 %r_ti, %r_chunk, 6;\n\
             \tand.b32 %r_col, %r_chunk, 63;\n\
             \tshl.b32 %r_col, %r_col, 3;\n\
             \tmov.u32 %r_v0, 0;\n\
             \tmov.u32 %r_v1, 0;\n\
             \tmov.u32 %r_v2, 0;\n\
             \tmov.u32 %r_v3, 0;\n\
             \tsetp.lt.u32 %p5, %r_ti, %r_tcnt;\n\
             \tsetp.lt.u32 %p6, %r_col, %r_dc;\n\
             \tand.pred %p5, %p5, %p6;\n\
             \t@!%p5 bra L_MLA_FP16_ST_{iter};\n\
             \tshl.b32 %r_sh, %r_ti, 2;\n\
             \tmov.u32 %r_st, sh_phys;\n\
             \tadd.u32 %r_sh, %r_st, %r_sh;\n\
             \tld.shared.u32 %r_phys, [%r_sh];\n\
             \tmul.wide.u32 %rd_t0, %r_phys, %r_dc;\n\
             \tcvt.u64.u32 %rd_t1, %r_col;\n\
             \tadd.u64 %rd_t0, %rd_t0, %rd_t1;\n\
             \tshl.b64 %rd_t0, %rd_t0, 1;\n\
             \tadd.u64 %rd_t0, %rd_ckv, %rd_t0;\n\
             \tld.global.cs.v4.u32 {{%r_v0, %r_v1, %r_v2, %r_v3}}, [%rd_t0];\n\
             L_MLA_FP16_ST_{iter}:\n\
             \tmul.lo.u32 %r_sh, %r_ti, 1040;\n\
             \tshl.b32 %r_st, %r_col, 1;\n\
             \tadd.u32 %r_sh, %r_sh, %r_st;\n\
             \tmov.u32 %r_st, sh_c;\n\
             \tadd.u32 %r_sh, %r_st, %r_sh;\n\
             \tst.shared.v4.u32 [%r_sh], {{%r_v0, %r_v1, %r_v2, %r_v3}};"
        );
    }

    // Mode 1: OCP FP8 E4M3FN c_KV — 2 vectorized 128-bit loads (32 FP8 bytes/thread) -> FP16 SRAM!
    let _ = writeln!(out, "\tbra L_MLA_LD_KR;\nL_MLA_LD_FP8:");
    for iter in 0..2u32 {
        let base_chunk = iter * 256;
        let _ = writeln!(
            out,
            "\tadd.u32 %r_chunk, %r_tid, {base_chunk};\n\
             \tshr.u32 %r_ti, %r_chunk, 5;\n\
             \tand.b32 %r_col, %r_chunk, 31;\n\
             \tshl.b32 %r_col, %r_col, 4;\n\
             \tmul.lo.u32 %r_sh, %r_ti, 1040;\n\
             \tshl.b32 %r_st, %r_col, 1;\n\
             \tadd.u32 %r_sh, %r_sh, %r_st;\n\
             \tmov.u32 %r_st, sh_c;\n\
             \tadd.u32 %r_sh, %r_st, %r_sh;\n\
             \tsetp.lt.u32 %p5, %r_ti, %r_tcnt;\n\
             \tsetp.lt.u32 %p6, %r_col, %r_dc;\n\
             \tand.pred %p5, %p5, %p6;\n\
             \t@%p5 bra L_MLA_FP8_DO_{iter};\n\
             \tmov.u32 %r_v0, 0;\n\
             \tmov.u32 %r_v1, 0;\n\
             \tmov.u32 %r_v2, 0;\n\
             \tmov.u32 %r_v3, 0;\n\
             \tst.shared.v4.u32 [%r_sh], {{%r_v0, %r_v1, %r_v2, %r_v3}};\n\
             \tst.shared.v4.u32 [%r_sh + 16], {{%r_v0, %r_v1, %r_v2, %r_v3}};\n\
             \tbra L_MLA_FP8_NEXT_{iter};\n\
             L_MLA_FP8_DO_{iter}:\n\
             \tshl.b32 %r_sh2, %r_ti, 2;\n\
             \tmov.u32 %r_st, sh_phys;\n\
             \tadd.u32 %r_idx, %r_st, %r_sh2;\n\
             \tld.shared.u32 %r_phys, [%r_idx];\n\
             \tmov.u32 %r_st, sh_sc;\n\
             \tadd.u32 %r_idx, %r_st, %r_sh2;\n\
             \tld.shared.f32 %f_sc, [%r_idx];\n\
             \tmul.wide.u32 %rd_t0, %r_phys, %r_dc;\n\
             \tcvt.u64.u32 %rd_t1, %r_col;\n\
             \tadd.u64 %rd_t0, %rd_t0, %rd_t1;\n\
             \tadd.u64 %rd_t0, %rd_ckv, %rd_t0;\n\
             \tld.global.cs.v4.u32 {{%r_v0, %r_v1, %r_v2, %r_v3}}, [%rd_t0];"
        );
        // Unpack 4 u32 words (16 OCP E4M3FN bytes) -> 8 f16x2 words -> 2 st.shared.v4.u32!
        for (wi, vreg) in ["%r_v0", "%r_v1", "%r_v2", "%r_v3"].iter().enumerate() {
            let st_off = wi * 8;
            let _ = writeln!(out, "\tmov.u32 %r_w32, {vreg};");
            for pair in 0..2u32 {
                let dst = if pair == 0 { "%r_p0" } else { "%r_p1" };
                for b_in_p in 0..2u32 {
                    let shift = (pair * 2 + b_in_p) * 8;
                    let hreg = if b_in_p == 0 { "%h0" } else { "%h1" };
                    let lbl = format!("L_E4_{iter}_{wi}_{pair}_{b_in_p}");
                    let _ = writeln!(
                        out,
                        "\tshr.u32 %r_by, %r_w32, {shift};\n\
                         \tand.b32 %r_by, %r_by, 255;\n\
                         \tand.b32 %r_sgn, %r_by, 128;\n\
                         \tshl.b32 %r_sgn, %r_sgn, 24;\n\
                         \tshr.u32 %r_exp, %r_by, 3;\n\
                         \tand.b32 %r_exp, %r_exp, 15;\n\
                         \tand.b32 %r_man, %r_by, 7;\n\
                         \tsetp.eq.u32 %p7, %r_exp, 0;\n\
                         \t@%p7 bra {lbl}_SUB;\n\
                         \tadd.u32 %r_exp, %r_exp, 120;\n\
                         \tshl.b32 %r_exp, %r_exp, 23;\n\
                         \tshl.b32 %r_man, %r_man, 20;\n\
                         \tor.b32 %r_f32b, %r_sgn, %r_exp;\n\
                         \tor.b32 %r_f32b, %r_f32b, %r_man;\n\
                         \tmov.b32 %f_v0, %r_f32b;\n\
                         \tbra {lbl}_DN;\n\
                         {lbl}_SUB:\n\
                         \tcvt.rn.f32.u32 %f_v0, %r_man;\n\
                         \tmul.f32 %f_v0, %f_v0, 0f3b000000;\n\
                         \tsetp.ne.u32 %p8, %r_sgn, 0;\n\
                         \t@%p8 neg.f32 %f_v0, %f_v0;\n\
                         {lbl}_DN:\n\
                         \tmul.f32 %f_v0, %f_v0, %f_sc;\n\
                         \tcvt.rn.f16.f32 {hreg}, %f_v0;"
                    );
                }
                let _ = writeln!(out, "\tmov.b32 {dst}, {{%h0, %h1}};");
            }
            let _ = writeln!(
                out,
                "\tst.shared.v2.u32 [%r_sh + {st_off}], {{%r_p0, %r_p1}};"
            );
        }
        let _ = writeln!(out, "L_MLA_FP8_NEXT_{iter}:");
    }

    // Load k_R [16, 64] FP16 into sh_kr using threads 0..127 (1 vectorized v4.u32 each!).
    let _ = writeln!(
        out,
        "L_MLA_LD_KR:\n\
         \tsetp.lt.u32 %p4, %r_tid, 128;\n\
         \t@!%p4 bra L_MLA_LD_SYNC;\n\
         \tshr.u32 %r_ti, %r_tid, 3;\n\
         \tand.b32 %r_col, %r_tid, 7;\n\
         \tshl.b32 %r_col, %r_col, 3;\n\
         \tmov.u32 %r_v0, 0;\n\
         \tmov.u32 %r_v1, 0;\n\
         \tmov.u32 %r_v2, 0;\n\
         \tmov.u32 %r_v3, 0;\n\
         \tsetp.lt.u32 %p5, %r_ti, %r_tcnt;\n\
         \tsetp.lt.u32 %p6, %r_col, %r_dr;\n\
         \tand.pred %p5, %p5, %p6;\n\
         \t@!%p5 bra L_MLA_KR_ST;\n\
         \tshl.b32 %r_sh, %r_ti, 2;\n\
         \tmov.u32 %r_st, sh_phys;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.u32 %r_phys, [%r_sh];\n\
         \tmul.wide.u32 %rd_t0, %r_phys, %r_dr;\n\
         \tcvt.u64.u32 %rd_t1, %r_col;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_t1;\n\
         \tshl.b64 %rd_t0, %rd_t0, 1;\n\
         \tadd.u64 %rd_t0, %rd_kr, %rd_t0;\n\
         \tld.global.cs.v4.u32 {{%r_v0, %r_v1, %r_v2, %r_v3}}, [%rd_t0];\n\
         L_MLA_KR_ST:\n\
         \tshl.b32 %r_sh, %r_ti, 7;\n\
         \tshl.b32 %r_st, %r_col, 1;\n\
         \tadd.u32 %r_sh, %r_sh, %r_st;\n\
         \tmov.u32 %r_st, sh_kr;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.v4.u32 [%r_sh], {{%r_v0, %r_v1, %r_v2, %r_v3}};\n\
         L_MLA_LD_SYNC:\n\
         \tbar.sync 0;\n\
         \t// === PHASE 2: Tensor Core Score GEMM S_partial [16, 16] = Q_slice @ C_KV^T + Q_rope @ K_R^T ===\n\
         \tmov.f32 %f_s0_0, 0f00000000;\n\
         \tmov.f32 %f_s0_1, 0f00000000;\n\
         \tmov.f32 %f_s0_2, 0f00000000;\n\
         \tmov.f32 %f_s0_3, 0f00000000;\n\
         \tmov.f32 %f_s1_0, 0f00000000;\n\
         \tmov.f32 %f_s1_1, 0f00000000;\n\
         \tmov.f32 %f_s1_2, 0f00000000;\n\
         \tmov.f32 %f_s1_3, 0f00000000;"
    );
    // 16 chunks of 8 dims across warp's 128-col slice -> 32 mma.sync.m16n8k8!
    for c in 0..16u32 {
        let boff = c * 16;
        let _ = writeln!(
            out,
            "\tld.shared.b32 %r_b, [%r_sb0 + {boff}];\n\
             \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f_s0_0, %f_s0_1, %f_s0_2, %f_s0_3}}, {{%r_qa0_{c}, %r_qa1_{c}}}, {{%r_b}}, {{%f_s0_0, %f_s0_1, %f_s0_2, %f_s0_3}};\n\
             \tld.shared.b32 %r_b, [%r_sb1 + {boff}];\n\
             \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f_s1_0, %f_s1_1, %f_s1_2, %f_s1_3}}, {{%r_qa0_{c}, %r_qa1_{c}}}, {{%r_b}}, {{%f_s1_0, %f_s1_1, %f_s1_2, %f_s1_3}};"
        );
    }
    // 2 RoPE chunks of 8 dims -> 4 mma.sync.m16n8k8!
    for kr in 0..2u32 {
        let boff = kr * 16;
        let _ = writeln!(
            out,
            "\tld.shared.b32 %r_b, [%r_sb_kr0 + {boff}];\n\
             \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f_s0_0, %f_s0_1, %f_s0_2, %f_s0_3}}, {{%r_qr0_{kr}, %r_qr1_{kr}}}, {{%r_b}}, {{%f_s0_0, %f_s0_1, %f_s0_2, %f_s0_3}};\n\
             \tld.shared.b32 %r_b, [%r_sb_kr1 + {boff}];\n\
             \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f_s1_0, %f_s1_1, %f_s1_2, %f_s1_3}}, {{%r_qr0_{kr}, %r_qr1_{kr}}}, {{%r_b}}, {{%f_s1_0, %f_s1_1, %f_s1_2, %f_s1_3}};"
        );
    }

    // Write warp `w`'s partial scores into sh_scores and sync across the 4 warps!
    // Per warp stride in sh_scores = 256 f32 = 1024 B. Head+8 offset = 128 f32 = 512 B. nt=1 col+8 offset = 32 B.
    let _ = writeln!(
        out,
        "\tshl.b32 %r_sh, %r_w, 10;\n\
         \tadd.u32 %r_sh, %r_sc_base, %r_sh;\n\
         \tst.shared.v2.f32 [%r_sh + 0], {{%f_s0_0, %f_s0_1}};\n\
         \tst.shared.v2.f32 [%r_sh + 512], {{%f_s0_2, %f_s0_3}};\n\
         \tst.shared.v2.f32 [%r_sh + 32], {{%f_s1_0, %f_s1_1}};\n\
         \tst.shared.v2.f32 [%r_sh + 544], {{%f_s1_2, %f_s1_3}};\n\
         \tbar.sync 0;\n\
         \t// === PHASE 2.5: Sum 4 warp score partials + Exact FP32 Online Safe Softmax ===\n\
         \tld.shared.v2.f32 {{%f_s0_0, %f_s0_1}}, [%r_sc_base + 0];\n\
         \tld.shared.v2.f32 {{%f_s0_2, %f_s0_3}}, [%r_sc_base + 512];\n\
         \tld.shared.v2.f32 {{%f_s1_0, %f_s1_1}}, [%r_sc_base + 32];\n\
         \tld.shared.v2.f32 {{%f_s1_2, %f_s1_3}}, [%r_sc_base + 544];"
    );
    for w_other in 1..4u32 {
        let woff = w_other * 1024;
        let _ = writeln!(
            out,
            "\tld.shared.v2.f32 {{%f_v0, %f_v1}}, [%r_sc_base + {woff}];\n\
             \tadd.f32 %f_s0_0, %f_s0_0, %f_v0;\n\
             \tadd.f32 %f_s0_1, %f_s0_1, %f_v1;\n\
             \tld.shared.v2.f32 {{%f_v0, %f_v1}}, [%r_sc_base + {}];\n\
             \tadd.f32 %f_s0_2, %f_s0_2, %f_v0;\n\
             \tadd.f32 %f_s0_3, %f_s0_3, %f_v1;\n\
             \tld.shared.v2.f32 {{%f_v0, %f_v1}}, [%r_sc_base + {}];\n\
             \tadd.f32 %f_s1_0, %f_s1_0, %f_v0;\n\
             \tadd.f32 %f_s1_1, %f_s1_1, %f_v1;\n\
             \tld.shared.v2.f32 {{%f_v0, %f_v1}}, [%r_sc_base + {}];\n\
             \tadd.f32 %f_s1_2, %f_s1_2, %f_v0;\n\
             \tadd.f32 %f_s1_3, %f_s1_3, %f_v1;",
            woff + 512,
            woff + 32,
            woff + 544
        );
    }

    // Scale + mask tail tokens >= r_tcnt with -inf + quad-reduce row max + exp2 + quad-reduce row sum!
    let _ = writeln!(
        out,
        "\tmul.f32 %f_s0_0, %f_s0_0, %f_scale;\n\
         \tmul.f32 %f_s0_1, %f_s0_1, %f_scale;\n\
         \tmul.f32 %f_s0_2, %f_s0_2, %f_scale;\n\
         \tmul.f32 %f_s0_3, %f_s0_3, %f_scale;\n\
         \tmul.f32 %f_s1_0, %f_s1_0, %f_scale;\n\
         \tmul.f32 %f_s1_1, %f_s1_1, %f_scale;\n\
         \tmul.f32 %f_s1_2, %f_s1_2, %f_scale;\n\
         \tmul.f32 %f_s1_3, %f_s1_3, %f_scale;\n\
         \tshl.b32 %r_col, %r_tid4, 1;\n\
         \tsetp.ge.u32 %p5, %r_col, %r_tcnt;\n\
         \t@%p5 mov.f32 %f_s0_0, 0fff800000;\n\
         \t@%p5 mov.f32 %f_s0_2, 0fff800000;\n\
         \tadd.u32 %r_idx, %r_col, 1;\n\
         \tsetp.ge.u32 %p5, %r_idx, %r_tcnt;\n\
         \t@%p5 mov.f32 %f_s0_1, 0fff800000;\n\
         \t@%p5 mov.f32 %f_s0_3, 0fff800000;\n\
         \tadd.u32 %r_idx, %r_col, 8;\n\
         \tsetp.ge.u32 %p5, %r_idx, %r_tcnt;\n\
         \t@%p5 mov.f32 %f_s1_0, 0fff800000;\n\
         \t@%p5 mov.f32 %f_s1_2, 0fff800000;\n\
         \tadd.u32 %r_idx, %r_col, 9;\n\
         \tsetp.ge.u32 %p5, %r_idx, %r_tcnt;\n\
         \t@%p5 mov.f32 %f_s1_1, 0fff800000;\n\
         \t@%p5 mov.f32 %f_s1_3, 0fff800000;\n\
         \t// Quad-reduce row max for head0 (f_rm0) and head1 (f_rm1)\n\
         \tmax.f32 %f_rm0, %f_s0_0, %f_s0_1;\n\
         \tmax.f32 %f_v0, %f_s1_0, %f_s1_1;\n\
         \tmax.f32 %f_rm0, %f_rm0, %f_v0;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_rm0, 2, 31, 0xffffffff;\n\
         \tmax.f32 %f_rm0, %f_rm0, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_rm0, 1, 31, 0xffffffff;\n\
         \tmax.f32 %f_rm0, %f_rm0, %f_shfl;\n\
         \tmax.f32 %f_rm1, %f_s0_2, %f_s0_3;\n\
         \tmax.f32 %f_v1, %f_s1_2, %f_s1_3;\n\
         \tmax.f32 %f_rm1, %f_rm1, %f_v1;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_rm1, 2, 31, 0xffffffff;\n\
         \tmax.f32 %f_rm1, %f_rm1, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_rm1, 1, 31, 0xffffffff;\n\
         \tmax.f32 %f_rm1, %f_rm1, %f_shfl;\n\
         \tmax.f32 %f_mn0, %f_m0, %f_rm0;\n\
         \tmax.f32 %f_mn1, %f_m1, %f_rm1;\n\
         \tsub.f32 %f_al0, %f_m0, %f_mn0;\n\
         \tmul.f32 %f_al0, %f_al0, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f_al0, %f_al0;\n\
         \tsub.f32 %f_al1, %f_m1, %f_mn1;\n\
         \tmul.f32 %f_al1, %f_al1, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f_al1, %f_al1;\n\
         \t// Compute unnormalized probabilities P = exp2((S - m_new) * LOG2E)\n\
         \tsub.f32 %f_s0_0, %f_s0_0, %f_mn0;\n\
         \tmul.f32 %f_s0_0, %f_s0_0, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f_s0_0, %f_s0_0;\n\
         \tsub.f32 %f_s0_1, %f_s0_1, %f_mn0;\n\
         \tmul.f32 %f_s0_1, %f_s0_1, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f_s0_1, %f_s0_1;\n\
         \tsub.f32 %f_s1_0, %f_s1_0, %f_mn0;\n\
         \tmul.f32 %f_s1_0, %f_s1_0, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f_s1_0, %f_s1_0;\n\
         \tsub.f32 %f_s1_1, %f_s1_1, %f_mn0;\n\
         \tmul.f32 %f_s1_1, %f_s1_1, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f_s1_1, %f_s1_1;\n\
         \tsub.f32 %f_s0_2, %f_s0_2, %f_mn1;\n\
         \tmul.f32 %f_s0_2, %f_s0_2, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f_s0_2, %f_s0_2;\n\
         \tsub.f32 %f_s0_3, %f_s0_3, %f_mn1;\n\
         \tmul.f32 %f_s0_3, %f_s0_3, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f_s0_3, %f_s0_3;\n\
         \tsub.f32 %f_s1_2, %f_s1_2, %f_mn1;\n\
         \tmul.f32 %f_s1_2, %f_s1_2, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f_s1_2, %f_s1_2;\n\
         \tsub.f32 %f_s1_3, %f_s1_3, %f_mn1;\n\
         \tmul.f32 %f_s1_3, %f_s1_3, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f_s1_3, %f_s1_3;\n\
         \t// Quad-reduce row sum of probabilities and update (m, l)\n\
         \tadd.f32 %f_ps0, %f_s0_0, %f_s0_1;\n\
         \tadd.f32 %f_v0, %f_s1_0, %f_s1_1;\n\
         \tadd.f32 %f_ps0, %f_ps0, %f_v0;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_ps0, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f_ps0, %f_ps0, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_ps0, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f_ps0, %f_ps0, %f_shfl;\n\
         \tfma.rn.f32 %f_l0, %f_l0, %f_al0, %f_ps0;\n\
         \tmov.f32 %f_m0, %f_mn0;\n\
         \tadd.f32 %f_ps1, %f_s0_2, %f_s0_3;\n\
         \tadd.f32 %f_v1, %f_s1_2, %f_s1_3;\n\
         \tadd.f32 %f_ps1, %f_ps1, %f_v1;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_ps1, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f_ps1, %f_ps1, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_ps1, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f_ps1, %f_ps1, %f_shfl;\n\
         \tfma.rn.f32 %f_l1, %f_l1, %f_al1, %f_ps1;\n\
         \tmov.f32 %f_m1, %f_mn1;\n\
         \t// Pack P directly into FP16 m16n8k8 A-fragments in registers (ZERO SRAM round-trip!)\n\
         \tcvt.rn.f16.f32 %h0, %f_s0_0;\n\
         \tcvt.rn.f16.f32 %h1, %f_s0_1;\n\
         \tmov.b32 %r_pa0_0, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f_s0_2;\n\
         \tcvt.rn.f16.f32 %h1, %f_s0_3;\n\
         \tmov.b32 %r_pa1_0, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f_s1_0;\n\
         \tcvt.rn.f16.f32 %h1, %f_s1_1;\n\
         \tmov.b32 %r_pa0_1, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f_s1_2;\n\
         \tcvt.rn.f16.f32 %h1, %f_s1_3;\n\
         \tmov.b32 %r_pa1_1, {{%h0, %h1}};"
    );

    // === PHASE 3: Rescale O + Tensor Core Value GEMM O_slice [16, 128] += P [16, 16] @ C_KV [16, 128] ===
    for c in 0..16u32 {
        let boff = c * 16;
        let _ = writeln!(
            out,
            "\tmul.f32 %f_o0_{c}, %f_o0_{c}, %f_al0;\n\
             \tmul.f32 %f_o1_{c}, %f_o1_{c}, %f_al0;\n\
             \tmul.f32 %f_o2_{c}, %f_o2_{c}, %f_al1;\n\
             \tmul.f32 %f_o3_{c}, %f_o3_{c}, %f_al1;\n\
             \tld.shared.b16 %h0, [%r_vb0 + {boff}];\n\
             \tld.shared.b16 %h1, [%r_vb1 + {boff}];\n\
             \tmov.b32 %r_b, {{%h0, %h1}};\n\
             \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f_o0_{c}, %f_o1_{c}, %f_o2_{c}, %f_o3_{c}}}, {{%r_pa0_0, %r_pa1_0}}, {{%r_b}}, {{%f_o0_{c}, %f_o1_{c}, %f_o2_{c}, %f_o3_{c}}};\n\
             \tld.shared.b16 %h0, [%r_vb2 + {boff}];\n\
             \tld.shared.b16 %h1, [%r_vb3 + {boff}];\n\
             \tmov.b32 %r_b, {{%h0, %h1}};\n\
             \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f_o0_{c}, %f_o1_{c}, %f_o2_{c}, %f_o3_{c}}}, {{%r_pa0_1, %r_pa1_1}}, {{%r_b}}, {{%f_o0_{c}, %f_o1_{c}, %f_o2_{c}, %f_o3_{c}}};"
        );
    }

    // Next 16-token tile!
    let _ = writeln!(
        out,
        "\tbar.sync 0;\n\
         \tadd.u32 %r_t, %r_t, 16;\n\
         \tbra L_MLA_TILE_LOOP;\n\
         L_MLA_STORE:\n\
         \t// Normalize split outputs `O / l` and store partial (O, m, l) for head0 and head1.\n\
         \tsetp.gt.f32 %p5, %f_l0, 0f00000000;\n\
         \tmov.f32 %f_inv0, 0f00000000;\n\
         \t@%p5 rcp.rn.f32 %f_inv0, %f_l0;\n\
         \tsetp.gt.f32 %p6, %f_l1, 0f00000000;\n\
         \tmov.f32 %f_inv1, 0f00000000;\n\
         \t@%p6 rcp.rn.f32 %f_inv1, %f_l1;\n\
         \t// Store head0\n\
         \t@!%p1 bra L_MLA_ST_H1;\n\
         \tmad.lo.u32 %r_oh, %r_tok, %r_nh, %r_h0;\n\
         \tmad.lo.u32 %r_idx, %r_oh, %r_nsplits, %r_sp;\n\
         \tsetp.eq.u32 %p7, %r_w, 0;\n\
         \tsetp.eq.u32 %p8, %r_tid4, 0;\n\
         \tand.pred %p7, %p7, %p8;\n\
         \t@!%p7 bra L_MLA_ST_O0;\n\
         \tmul.wide.u32 %rd_t0, %r_idx, 4;\n\
         \tadd.u64 %rd_t1, %rd_pm, %rd_t0;\n\
         \tst.global.f32 [%rd_t1], %f_m0;\n\
         \tadd.u64 %rd_t1, %rd_pl, %rd_t0;\n\
         \tst.global.f32 [%rd_t1], %f_l0;\n\
         L_MLA_ST_O0:\n\
         \tmul.wide.u32 %rd_t0, %r_idx, %r_dc;\n\
         \tshl.b64 %rd_t0, %rd_t0, 2;\n\
         \tadd.u64 %rd_t0, %rd_po, %rd_t0;\n\
         \tshl.b32 %r_st, %r_w, 7;\n\
         \tshl.b32 %r_col, %r_tid4, 1;\n\
         \tadd.u32 %r_st, %r_st, %r_col;"
    );
    for c in 0..16u32 {
        let off = c * 8;
        let _ = writeln!(
            out,
            "\tadd.u32 %r_col, %r_st, {off};\n\
             \tsetp.lt.u32 %p7, %r_col, %r_dc;\n\
             \tmul.f32 %f_v0, %f_o0_{c}, %f_inv0;\n\
             \tmul.f32 %f_v1, %f_o1_{c}, %f_inv0;\n\
             \tmul.wide.u32 %rd_t1, %r_col, 4;\n\
             \tadd.u64 %rd_t1, %rd_t0, %rd_t1;\n\
             \t@%p7 st.global.v2.f32 [%rd_t1], {{%f_v0, %f_v1}};"
        );
    }

    let _ = writeln!(
        out,
        "L_MLA_ST_H1:\n\
         \t@!%p2 bra L_MLA_EXIT;\n\
         \tmad.lo.u32 %r_oh, %r_tok, %r_nh, %r_h1;\n\
         \tmad.lo.u32 %r_idx, %r_oh, %r_nsplits, %r_sp;\n\
         \tsetp.eq.u32 %p7, %r_w, 0;\n\
         \tsetp.eq.u32 %p8, %r_tid4, 0;\n\
         \tand.pred %p7, %p7, %p8;\n\
         \t@!%p7 bra L_MLA_ST_O1;\n\
         \tmul.wide.u32 %rd_t0, %r_idx, 4;\n\
         \tadd.u64 %rd_t1, %rd_pm, %rd_t0;\n\
         \tst.global.f32 [%rd_t1], %f_m1;\n\
         \tadd.u64 %rd_t1, %rd_pl, %rd_t0;\n\
         \tst.global.f32 [%rd_t1], %f_l1;\n\
         L_MLA_ST_O1:\n\
         \tmul.wide.u32 %rd_t0, %r_idx, %r_dc;\n\
         \tshl.b64 %rd_t0, %rd_t0, 2;\n\
         \tadd.u64 %rd_t0, %rd_po, %rd_t0;\n\
         \tshl.b32 %r_st, %r_w, 7;\n\
         \tshl.b32 %r_col, %r_tid4, 1;\n\
         \tadd.u32 %r_st, %r_st, %r_col;"
    );
    for c in 0..16u32 {
        let off = c * 8;
        let _ = writeln!(
            out,
            "\tadd.u32 %r_col, %r_st, {off};\n\
             \tsetp.lt.u32 %p7, %r_col, %r_dc;\n\
             \tmul.f32 %f_v0, %f_o2_{c}, %f_inv1;\n\
             \tmul.f32 %f_v1, %f_o3_{c}, %f_inv1;\n\
             \tmul.wide.u32 %rd_t1, %r_col, 4;\n\
             \tadd.u64 %rd_t1, %rd_t0, %rd_t1;\n\
             \t@%p7 st.global.v2.f32 [%rd_t1], {{%f_v0, %f_v1}};"
        );
    }
    let _ = writeln!(out, "L_MLA_EXIT:\n\tret;\n}}");
}

/// Emit `strata_rt_flash_mla_split_reduce`:
///
/// Exact FP32 online LSE merge across `n_splits` producing final absorbed latent attention output
/// `out_latent [M * n_heads, d_c]` (`d_c <= 512`).
///
/// Grid: `(M * n_heads, 1, 1)`, Block: `(256, 1, 1)`.
fn emit_flash_mla_split_reduce(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_flash_mla_split_reduce(\n\
         \t.param .u64 p_partial_o,\n\
         \t.param .u64 p_partial_m,\n\
         \t.param .u64 p_partial_l,\n\
         \t.param .u64 p_out,\n\
         \t.param .u32 p_total_mh,\n\
         \t.param .u32 p_n_splits,\n\
         \t.param .u32 p_d_c\n\
         )\n\
         {{\n\
         \t.shared .align 16 .f32 sh_w[64];\n\
         \t.reg .pred %p<6>;\n\
         \t.reg .u32 %r_tmh;\n\
         \t.reg .u32 %r_ns;\n\
         \t.reg .u32 %r_dc;\n\
         \t.reg .u32 %r_mh;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_s;\n\
         \t.reg .u32 %r_d;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u64 %rd_po;\n\
         \t.reg .u64 %rd_pm;\n\
         \t.reg .u64 %rd_pl;\n\
         \t.reg .u64 %rd_out;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .u64 %rd_t1;\n\
         \t.reg .f32 %f_mmax;\n\
         \t.reg .f32 %f_mi;\n\
         \t.reg .f32 %f_li;\n\
         \t.reg .f32 %f_lsum;\n\
         \t.reg .f32 %f_w;\n\
         \t.reg .f32 %f_acc;\n\
         \t.reg .f32 %f_val;\n\
         \tld.param.u64 %rd_po, [p_partial_o];\n\
         \tld.param.u64 %rd_pm, [p_partial_m];\n\
         \tld.param.u64 %rd_pl, [p_partial_l];\n\
         \tld.param.u64 %rd_out, [p_out];\n\
         \tld.param.u32 %r_tmh, [p_total_mh];\n\
         \tld.param.u32 %r_ns, [p_n_splits];\n\
         \tld.param.u32 %r_dc, [p_d_c];\n\
         \tmov.u32 %r_mh, %ctaid.x;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r_mh, %r_tmh;\n\
         \t@%p0 bra L_MLAR_EXIT;\n\
         \t// Thread 0 computes exact global max & normalized split weights w[s] in sh_w[0..n_splits).\n\
         \tsetp.ne.u32 %p1, %r_tid, 0;\n\
         \t@%p1 bra L_MLAR_SYNC;\n\
         \tmul.wide.u32 %rd_t0, %r_mh, %r_ns;\n\
         \tshl.b64 %rd_t0, %rd_t0, 2;\n\
         \tadd.u64 %rd_pm, %rd_pm, %rd_t0;\n\
         \tadd.u64 %rd_pl, %rd_pl, %rd_t0;\n\
         \tmov.f32 %f_mmax, 0fff800000;\n\
         \tmov.u32 %r_s, 0;\n\
         L_MLAR_MAX:\n\
         \tsetp.ge.u32 %p2, %r_s, %r_ns;\n\
         \t@%p2 bra L_MLAR_SUM_INIT;\n\
         \tmul.wide.u32 %rd_t1, %r_s, 4;\n\
         \tadd.u64 %rd_t0, %rd_pm, %rd_t1;\n\
         \tld.global.f32 %f_mi, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_pl, %rd_t1;\n\
         \tld.global.f32 %f_li, [%rd_t0];\n\
         \tsetp.gt.f32 %p3, %f_li, 0f00000000;\n\
         \t@%p3 max.f32 %f_mmax, %f_mmax, %f_mi;\n\
         \tadd.u32 %r_s, %r_s, 1;\n\
         \tbra L_MLAR_MAX;\n\
         L_MLAR_SUM_INIT:\n\
         \tmov.f32 %f_lsum, 0f00000000;\n\
         \tmov.u32 %r_s, 0;\n\
         L_MLAR_SUM:\n\
         \tsetp.ge.u32 %p2, %r_s, %r_ns;\n\
         \t@%p2 bra L_MLAR_NORM_INIT;\n\
         \tmul.wide.u32 %rd_t1, %r_s, 4;\n\
         \tadd.u64 %rd_t0, %rd_pm, %rd_t1;\n\
         \tld.global.f32 %f_mi, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_pl, %rd_t1;\n\
         \tld.global.f32 %f_li, [%rd_t0];\n\
         \tsetp.gt.f32 %p3, %f_li, 0f00000000;\n\
         \tmov.f32 %f_w, 0f00000000;\n\
         \t@!%p3 bra L_MLAR_STW;\n\
         \tsub.f32 %f_w, %f_mi, %f_mmax;\n\
         \tmul.f32 %f_w, %f_w, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f_w, %f_w;\n\
         \tmul.f32 %f_w, %f_w, %f_li;\n\
         L_MLAR_STW:\n\
         \tadd.f32 %f_lsum, %f_lsum, %f_w;\n\
         \tshl.b32 %r_sh, %r_s, 2;\n\
         \tmov.u32 %r_st, sh_w;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_sh], %f_w;\n\
         \tadd.u32 %r_s, %r_s, 1;\n\
         \tbra L_MLAR_SUM;\n\
         L_MLAR_NORM_INIT:\n\
         \tsetp.gt.f32 %p3, %f_lsum, 0f00000000;\n\
         \tmov.f32 %f_mi, 0f00000000;\n\
         \t@%p3 rcp.rn.f32 %f_mi, %f_lsum;\n\
         \tmov.u32 %r_s, 0;\n\
         L_MLAR_NORM:\n\
         \tsetp.ge.u32 %p2, %r_s, %r_ns;\n\
         \t@%p2 bra L_MLAR_SYNC;\n\
         \tshl.b32 %r_sh, %r_s, 2;\n\
         \tmov.u32 %r_st, sh_w;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.f32 %f_w, [%r_sh];\n\
         \tmul.f32 %f_w, %f_w, %f_mi;\n\
         \tst.shared.f32 [%r_sh], %f_w;\n\
         \tadd.u32 %r_s, %r_s, 1;\n\
         \tbra L_MLAR_NORM;\n\
         L_MLAR_SYNC:\n\
         \tbar.sync 0;\n\
         \t// All 256 threads reduce d in [0..d_c) across splits.\n\
         \tmov.u32 %r_d, %r_tid;\n\
         L_MLAR_DLOOP:\n\
         \tsetp.ge.u32 %p2, %r_d, %r_dc;\n\
         \t@%p2 bra L_MLAR_EXIT;\n\
         \tmov.f32 %f_acc, 0f00000000;\n\
         \tmov.u32 %r_s, 0;\n\
         L_MLAR_SLOOP:\n\
         \tsetp.ge.u32 %p3, %r_s, %r_ns;\n\
         \t@%p3 bra L_MLAR_STO;\n\
         \tshl.b32 %r_sh, %r_s, 2;\n\
         \tmov.u32 %r_st, sh_w;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.f32 %f_w, [%r_sh];\n\
         \t// partial_o[(mh * n_splits + s) * d_c + d]\n\
         \tmad.lo.u32 %r_st, %r_mh, %r_ns, %r_s;\n\
         \tmul.wide.u32 %rd_t0, %r_st, %r_dc;\n\
         \tcvt.u64.u32 %rd_t1, %r_d;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_t1;\n\
         \tshl.b64 %rd_t0, %rd_t0, 2;\n\
         \tadd.u64 %rd_t0, %rd_po, %rd_t0;\n\
         \tld.global.f32 %f_val, [%rd_t0];\n\
         \tfma.rn.f32 %f_acc, %f_w, %f_val, %f_acc;\n\
         \tadd.u32 %r_s, %r_s, 1;\n\
         \tbra L_MLAR_SLOOP;\n\
         L_MLAR_STO:\n\
         \tmul.wide.u32 %rd_t0, %r_mh, %r_dc;\n\
         \tcvt.u64.u32 %rd_t1, %r_d;\n\
         \tadd.u64 %rd_t0, %rd_t0, %rd_t1;\n\
         \tshl.b64 %rd_t0, %rd_t0, 2;\n\
         \tadd.u64 %rd_t0, %rd_out, %rd_t0;\n\
         \tst.global.f32 [%rd_t0], %f_acc;\n\
         \tadd.u32 %r_d, %r_d, 256;\n\
         \tbra L_MLA_NEXT_D;\n\
         L_MLA_NEXT_D:\n\
         \tbra L_MLAR_DLOOP;\n\
         L_MLAR_EXIT:\n\
         \tret;\n\
         }}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flash_mla_ptx_passes_verifier_all_6_arches() {
        for arch in [
            PtxTarget::Sm75,
            PtxTarget::Sm80,
            PtxTarget::Sm89,
            PtxTarget::Sm90,
            PtxTarget::Sm90a,
            PtxTarget::Sm100a,
        ] {
            let ptx = emit_flash_mla_only_ptx(arch).expect("FlashMLA PTX must verify");
            assert!(ptx.contains(".visible .entry strata_rt_flash_mla_decode_split"));
            assert!(ptx.contains(".visible .entry strata_rt_flash_mla_split_reduce"));
            assert!(ptx.contains("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"));
        }
    }
}
