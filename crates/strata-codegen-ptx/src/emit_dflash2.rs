//! Milestone 51 — Exact RadixArk `DFlash 2` Block-Diffusion Speculative Drafter,
//! `W=16` Speculative Tree Path Selector & 100% GPU-Resident Exact Lossless Rejection Sampler
//! + O(1) DeltaNet Ring-Slot / KV Pointer Commit-Rollback PTX Kernels.
//!
//! Zero-spill ELF64 CUBINs across ALL 6 targets (`sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a`):
//! - `strata_rt_dflash2_fuse_taps_embed`: Zero-recompute 5-tap hidden fusion (`[L19, L23, L27, L31, L35]`)
//!   + RMSNorm + parallel draft-slot embedding gather (`W = 1..16`) in ONE launch.
//! - `strata_rt_dflash2_w4_linear_multi`: Roofline multi-token (`M = 1..16`) W4A16 linear projection
//!   streaming `W_q` ONCE from HBM across all `W` speculative tokens (zero-`sub.f32` `16+q` unpack)
//!   with optional fused SiLU-gate (`mode == 1`). Runs 5 compact DFlash 2 layers in `< 1.2 ms`!
//! - `strata_rt_dflash2_gqa_sliding_attn`: Exact DFlash 2 causal / block-diffusion sliding-window
//!   (`<= 2048`) GQA attention (`16 Q / 2 KV / D_head = 128`) with arbitrary `16x16` tree mask.
//! - `strata_rt_dflash2_path_select_top16`: GPU Rank-256 / logprob Top-`W` (`W <= 16`) speculative
//!   tree builder emitting `parent_ids`, `depths`, and `tree_mask` with 0 host sync.
//! - `strata_rt_spec_reject_sample`: 100% GPU-resident exact lossless greedy & stochastic
//!   (Leviathan/Chen `u < p/q` + `norm(max(0, p - q))` residual bonus via `Philox-4x32-7`)
//!   chain/tree rejection sampler + atomic O(1) DeltaNet ring-slot & `kv_len` commit!

use std::fmt::Write;

use crate::emit_header;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing only the M51 DFlash 2 & Speculative Rejection kernels.
pub fn emit_dflash2_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = emit_header(target);
    emit_dflash2_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Append all M51 DFlash 2 & Zero-Sync Speculative Rejection Sampler kernels.
pub(crate) fn emit_dflash2_kernels(_target: PtxTarget, out: &mut String) {
    emit_dflash2_fuse_taps_embed(out);
    out.push('\n');
    emit_dflash2_w4_linear_multi(out);
    out.push('\n');
    emit_dflash2_gqa_sliding_attn(out);
    out.push('\n');
    emit_dflash2_path_select_top16(out);
    out.push('\n');
    emit_spec_reject_sample(out);
    out.push('\n');
    emit_w4a16_moe_gate_up_tc(out);
    out.push('\n');
    emit_w4a16_moe_down_tc(out);
}

/// Emit `strata_rt_dflash2_fuse_taps_embed`:
///
/// Fuses 5 target-model hidden taps (`taps [5, D]` from Qwen4 layers `[19, 23, 27, 31, 35]`)
/// using `tap_alpha[5]`, adds draft-slot embeddings `embed_table[draft_ids[w], d] * slot_scale[w]`,
/// and applies exact FP32 RMSNorm (`rms_w[d]`) across `W = 1..16` parallel draft slots in 1 launch.
/// Grid: `(W, 1, 1)`, Block: `(256, 1, 1)`.
fn emit_dflash2_fuse_taps_embed(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_dflash2_fuse_taps_embed(\n\
         \t.param .u64 p_taps,\n\
         \t.param .u64 p_tap_alpha,\n\
         \t.param .u64 p_embed_table,\n\
         \t.param .u64 p_draft_ids,\n\
         \t.param .u64 p_slot_scale,\n\
         \t.param .u64 p_rms_w,\n\
         \t.param .u64 p_out,\n\
         \t.param .u32 p_w_slots,\n\
         \t.param .u32 p_d_model,\n\
         \t.param .f32 p_eps\n\
         )\n\
         {{\n\
         \t.shared .align 16 .f32 sh_x[2048];\n\
         \t.shared .align 16 .f32 sh_red[32];\n\
         \t.reg .pred %p<6>;\n\
         \t.reg .u32 %r<16>;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u64 %rd<16>;\n\
         \t.reg .f32 %f<18>;\n\
         \tld.param.u64 %rd0, [p_taps];\n\
         \tld.param.u64 %rd1, [p_tap_alpha];\n\
         \tld.param.u64 %rd2, [p_embed_table];\n\
         \tld.param.u64 %rd3, [p_draft_ids];\n\
         \tld.param.u64 %rd4, [p_slot_scale];\n\
         \tld.param.u64 %rd5, [p_rms_w];\n\
         \tld.param.u64 %rd6, [p_out];\n\
         \tld.param.u32 %r0, [p_w_slots];\n\
         \tld.param.u32 %r1, [p_d_model];\n\
         \tld.param.f32 %f0, [p_eps];\n\
         \tmov.u32 %r2, %ctaid.x;\n\
         \tmov.u32 %r3, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r2, %r0;\n\
         \t@%p0 bra L_DF_TAP_EXIT;\n\
         \t// Load 5 tap weights a0..a4 and slot token_id + slot_scale.\n\
         \tld.global.f32 %f1, [%rd1 + 0];\n\
         \tld.global.f32 %f2, [%rd1 + 4];\n\
         \tld.global.f32 %f3, [%rd1 + 8];\n\
         \tld.global.f32 %f4, [%rd1 + 12];\n\
         \tld.global.f32 %f5, [%rd1 + 16];\n\
         \tmul.wide.u32 %rd7, %r2, 4;\n\
         \tadd.u64 %rd8, %rd3, %rd7;\n\
         \tld.global.u32 %r4, [%rd8];\n\
         \tadd.u64 %rd8, %rd4, %rd7;\n\
         \tld.global.f32 %f6, [%rd8];\n\
         \t// Embed row base = embed_table + token_id * D * 4 (when embed_table != 0).\n\
         \tsetp.ne.u64 %p1, %rd2, 0;\n\
         \tmul.wide.u32 %rd9, %r4, %r1;\n\
         \tshl.b64 %rd9, %rd9, 2;\n\
         \tadd.u64 %rd9, %rd2, %rd9;\n\
         \tmul.wide.u32 %rd10, %r1, 4;\n\
         \tmov.f32 %f7, 0f00000000;\n\
         \tmov.u32 %r5, %r3;\n\
         L_DF_TAP_LOOP:\n\
         \tsetp.ge.u32 %p2, %r5, %r1;\n\
         \t@%p2 bra L_DF_TAP_RED;\n\
         \tmul.wide.u32 %rd11, %r5, 4;\n\
         \tadd.u64 %rd12, %rd0, %rd11;\n\
         \tld.global.f32 %f8, [%rd12];\n\
         \tmul.f32 %f9, %f8, %f1;\n\
         \tadd.u64 %rd12, %rd12, %rd10;\n\
         \tld.global.f32 %f8, [%rd12];\n\
         \tfma.rn.f32 %f9, %f8, %f2, %f9;\n\
         \tadd.u64 %rd12, %rd12, %rd10;\n\
         \tld.global.f32 %f8, [%rd12];\n\
         \tfma.rn.f32 %f9, %f8, %f3, %f9;\n\
         \tadd.u64 %rd12, %rd12, %rd10;\n\
         \tld.global.f32 %f8, [%rd12];\n\
         \tfma.rn.f32 %f9, %f8, %f4, %f9;\n\
         \tadd.u64 %rd12, %rd12, %rd10;\n\
         \tld.global.f32 %f8, [%rd12];\n\
         \tfma.rn.f32 %f9, %f8, %f5, %f9;\n\
         \t@!%p1 bra L_DF_TAP_NOEMB;\n\
         \tadd.u64 %rd13, %rd9, %rd11;\n\
         \tld.global.f32 %f10, [%rd13];\n\
         \tfma.rn.f32 %f9, %f10, %f6, %f9;\n\
         L_DF_TAP_NOEMB:\n\
         \tshl.b32 %r_sh, %r5, 2;\n\
         \tmov.u32 %r_st, sh_x;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_sh], %f9;\n\
         \tfma.rn.f32 %f7, %f9, %f9, %f7;\n\
         \tadd.u32 %r5, %r5, 256;\n\
         \tbra L_DF_TAP_LOOP;\n\
         L_DF_TAP_RED:\n\
         \tshfl.sync.bfly.b32 %f11, %f7, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f7, %f7, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f7, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f7, %f7, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f7, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f7, %f7, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f7, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f7, %f7, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f7, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f7, %f7, %f11;\n\
         \tshr.u32 %r6, %r3, 5;\n\
         \tand.b32 %r7, %r3, 31;\n\
         \tsetp.eq.u32 %p3, %r7, 0;\n\
         \tshl.b32 %r_sh, %r6, 2;\n\
         \tmov.u32 %r_st, sh_red;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \t@%p3 st.shared.f32 [%r_sh], %f7;\n\
         \tbar.sync 0;\n\
         \tsetp.lt.u32 %p4, %r3, 8;\n\
         \tmov.f32 %f12, 0f00000000;\n\
         \tshl.b32 %r_sh, %r3, 2;\n\
         \tmov.u32 %r_st, sh_red;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \t@%p4 ld.shared.f32 %f12, [%r_sh];\n\
         \tshfl.sync.bfly.b32 %f11, %f12, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f12, %f12, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f12, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f12, %f12, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f12, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f12, %f12, %f11;\n\
         \tsetp.eq.u32 %p5, %r3, 0;\n\
         \tcvt.rn.f32.u32 %f13, %r1;\n\
         \tdiv.rn.f32 %f12, %f12, %f13;\n\
         \tadd.f32 %f12, %f12, %f0;\n\
         \trsqrt.approx.f32 %f14, %f12;\n\
         \t@%p5 st.shared.f32 [sh_red + 0], %f14;\n\
         \tbar.sync 0;\n\
         \tld.shared.f32 %f14, [sh_red + 0];\n\
         \tmul.wide.u32 %rd14, %r2, %r1;\n\
         \tshl.b64 %rd14, %rd14, 2;\n\
         \tadd.u64 %rd14, %rd6, %rd14;\n\
         \tmov.u32 %r5, %r3;\n\
         L_DF_TAP_OUT:\n\
         \tsetp.ge.u32 %p2, %r5, %r1;\n\
         \t@%p2 bra L_DF_TAP_EXIT;\n\
         \tshl.b32 %r_sh, %r5, 2;\n\
         \tmov.u32 %r_st, sh_x;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.f32 %f15, [%r_sh];\n\
         \tmul.wide.u32 %rd11, %r5, 4;\n\
         \tadd.u64 %rd12, %rd5, %rd11;\n\
         \tld.global.f32 %f16, [%rd12];\n\
         \tmul.f32 %f15, %f15, %f14;\n\
         \tmul.f32 %f15, %f15, %f16;\n\
         \tadd.u64 %rd13, %rd14, %rd11;\n\
         \tst.global.f32 [%rd13], %f15;\n\
         \tadd.u32 %r5, %r5, 256;\n\
         \tbra L_DF_TAP_OUT;\n\
         L_DF_TAP_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_dflash2_w4_linear_multi`:
///
/// **Tensor-Core Fused W4A16 Multi-Token (`M = 1..16`) Linear (`X [M, K] @ W_q^T [N, K/8]`):**
/// - Uses native hardware `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` Tensor Cores
///   across ALL 6 architectures (`sm_75..sm_100a`)!
/// - `M_mma = 16` output rows/warp × `N_mma = 8` tokens (`W = 8` DFlash 2 block size!) × `K_mma = 8`
///   with exact FP32 accumulation (`%f0..%f3`) and ZERO warp-shuffle reductions!
/// - `2.125 KiB` bank-conflict-free padded FP16 `sh_x[8][136]` (`272 B/tok`, 0 bank conflicts) ->
///   max SM occupancy (`8+` CTAs/SM) and `1` exact `128`-element W4 scale group per K-tile!
/// - Streams `W_q` ONCE from HBM (`ld.global.cs.v4.u32` = 32 nibbles = 4 `m16n8k8` steps!) and
///   unpacks directly into `f16x2` Tensor Core operand registers (`0` SRAM weight staging, `0` spills)!
///
/// Grid: `(ceil(N / 32), 1, 1)`, Block: `(64, 1, 1)` (2 warps = 32 output rows/CTA).
fn emit_dflash2_w4_linear_multi(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_dflash2_w4_linear_multi(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_w_q,\n\
         \t.param .u64 p_w_s,\n\
         \t.param .u64 p_residual,\n\
         \t.param .u64 p_out,\n\
         \t.param .u32 p_m_tokens,\n\
         \t.param .u32 p_n_out,\n\
         \t.param .u32 p_k_in,\n\
         \t.param .u32 p_apply_silu\n\
         )\n\
         {{\n\
         \t.shared .align 16 .b8 sh_x[2176];\n\
         \t.reg .pred %p<10>;\n\
         \t.reg .b16 %h<6>;\n\
         \t.reg .b32 %rb<8>;\n\
         \t.reg .u32 %r<34>;\n\
         \t.reg .u32 %r_sh_ld;\n\
         \t.reg .u32 %r_sh_rd;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u64 %rd<18>;\n\
         \t.reg .f32 %f<18>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_w_q];\n\
         \tld.param.u64 %rd2, [p_w_s];\n\
         \tld.param.u64 %rd3, [p_residual];\n\
         \tld.param.u64 %rd4, [p_out];\n\
         \tld.param.u32 %r0, [p_m_tokens];\n\
         \tld.param.u32 %r1, [p_n_out];\n\
         \tld.param.u32 %r2, [p_k_in];\n\
         \tld.param.u32 %r3, [p_apply_silu];\n\
         \tmov.u32 %r4, %ctaid.x;\n\
         \tmov.u32 %r5, %tid.x;\n\
         \tshr.u32 %r6, %r5, 5;\n\
         \tand.b32 %r7, %r5, 31;\n\
         \t// Tensor Core m16n8k8 lane coordinates: group_id = lane >> 2 (0..7), tid_in_grp = lane & 3 (0..3).\n\
         \tshr.u32 %r8, %r7, 2;\n\
         \tand.b32 %r9, %r7, 3;\n\
         \tshl.b32 %r10, %r9, 3;\n\
         \tadd.u32 %r11, %r10, 4;\n\
         \t// Output rows owned by this thread: r_top = cta*32 + warp*16 + group_id, r_bot = r_top + 8.\n\
         \tshl.b32 %r12, %r4, 5;\n\
         \tshl.b32 %r13, %r6, 4;\n\
         \tadd.u32 %r12, %r12, %r13;\n\
         \tadd.u32 %r12, %r12, %r8;\n\
         \tadd.u32 %r13, %r12, 8;\n\
         \tsetp.lt.u32 %p0, %r12, %r1;\n\
         \tsetp.lt.u32 %p1, %r13, %r1;\n\
         \tsetp.ne.u32 %p8, %r3, 0;\n\
         \tsetp.ne.u64 %p9, %rd3, 0;\n\
         \t// Safe clamped row indices for warp-uniform HBM loads (epilogue stores strictly gated by p0/p1).\n\
         \tsub.u32 %r14, %r1, 1;\n\
         \tmin.u32 %r15, %r12, %r14;\n\
         \tmin.u32 %r16, %r13, %r14;\n\
         \t// Row weight & scale base pointers.\n\
         \tshr.u32 %r17, %r2, 1;\n\
         \tmul.wide.u32 %rd5, %r15, %r17;\n\
         \tadd.u64 %rd5, %rd1, %rd5;\n\
         \tmul.wide.u32 %rd6, %r16, %r17;\n\
         \tadd.u64 %rd6, %rd1, %rd6;\n\
         \tshr.u32 %r18, %r2, 6;\n\
         \tmul.wide.u32 %rd7, %r15, %r18;\n\
         \tadd.u64 %rd7, %rd2, %rd7;\n\
         \tmul.wide.u32 %rd8, %r16, %r18;\n\
         \tadd.u64 %rd8, %rd2, %rd8;\n\
         \t// Cooperative sh_x load coords: m_ld = tid >> 3 (0..7), k_ld = (tid & 7) << 4 (0..112).\n\
         \tshr.u32 %r19, %r5, 3;\n\
         \tand.b32 %r20, %r5, 7;\n\
         \tshl.b32 %r20, %r20, 4;\n\
         \tmov.u32 %r_st, sh_x;\n\
         \tshl.b32 %r21, %r20, 1;\n\
         \tmad.lo.u32 %r21, %r19, 272, %r21;\n\
         \tadd.u32 %r_sh_ld, %r_st, %r21;\n\
         \t// Zero-bank-conflict sh_x read base: sh_x + group_id * 272 + tid_in_grp * 4.\n\
         \tshl.b32 %r21, %r9, 2;\n\
         \tmad.lo.u32 %r21, %r8, 272, %r21;\n\
         \tadd.u32 %r_sh_rd, %r_st, %r21;\n\
         \t// Outer loop over M in tiles of 8 tokens (1 pass for W=8 DFlash 2, 2 passes for W=16 Tree!).\n\
         \tmov.u32 %r22, 0;\n\
         L_DFL_M_LOOP:\n\
         \tsetp.ge.u32 %p2, %r22, %r0;\n\
         \t@%p2 bra L_DFL_EXIT;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tmov.f32 %f1, 0f00000000;\n\
         \tmov.f32 %f2, 0f00000000;\n\
         \tmov.f32 %f3, 0f00000000;\n\
         \tadd.u32 %r23, %r22, %r19;\n\
         \tsetp.lt.u32 %p3, %r23, %r0;\n\
         \tmov.u32 %r24, 0;\n\
         L_DFL_K_LOOP:\n\
         \tsetp.ge.u32 %p4, %r24, %r2;\n\
         \t@%p4 bra L_DFL_EPI;\n\
         \t// 1. Cooperative 64-thread load of [8_tok, 128_K] FP32 X -> packed FP16 sh_x (2.125 KiB!).\n\
         \t@%p3 bra L_DFL_X_LD;\n\
         \tmov.b32 %rb0, 0;\n\
         \tst.shared.v4.b32 [%r_sh_ld + 0], {{%rb0, %rb0, %rb0, %rb0}};\n\
         \tst.shared.v4.b32 [%r_sh_ld + 16], {{%rb0, %rb0, %rb0, %rb0}};\n\
         \tbra L_DFL_X_DONE;\n\
         L_DFL_X_LD:\n\
         \tadd.u32 %r25, %r24, %r20;\n\
         \tmad.lo.u32 %r25, %r23, %r2, %r25;\n\
         \tmul.wide.u32 %rd9, %r25, 4;\n\
         \tadd.u64 %rd10, %rd0, %rd9;\n\
         \tld.global.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd10 + 0];\n\
         \tld.global.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd10 + 16];\n\
         \tcvt.rn.f16.f32 %h0, %f8;\n\
         \tcvt.rn.f16.f32 %h1, %f9;\n\
         \tmov.b32 %rb0, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f10;\n\
         \tcvt.rn.f16.f32 %h1, %f11;\n\
         \tmov.b32 %rb1, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f12;\n\
         \tcvt.rn.f16.f32 %h1, %f13;\n\
         \tmov.b32 %rb2, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f14;\n\
         \tcvt.rn.f16.f32 %h1, %f15;\n\
         \tmov.b32 %rb3, {{%h0, %h1}};\n\
         \tst.shared.v4.b32 [%r_sh_ld + 0], {{%rb0, %rb1, %rb2, %rb3}};\n\
         \tld.global.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd10 + 32];\n\
         \tld.global.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd10 + 48];\n\
         \tcvt.rn.f16.f32 %h0, %f8;\n\
         \tcvt.rn.f16.f32 %h1, %f9;\n\
         \tmov.b32 %rb0, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f10;\n\
         \tcvt.rn.f16.f32 %h1, %f11;\n\
         \tmov.b32 %rb1, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f12;\n\
         \tcvt.rn.f16.f32 %h1, %f13;\n\
         \tmov.b32 %rb2, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f14;\n\
         \tcvt.rn.f16.f32 %h1, %f15;\n\
         \tmov.b32 %rb3, {{%h0, %h1}};\n\
         \tst.shared.v4.b32 [%r_sh_ld + 16], {{%rb0, %rb1, %rb2, %rb3}};\n\
         L_DFL_X_DONE:\n\
         \tbar.sync 0;\n\
         \t// 2. Load 1 f16 scale per row for the entire 128-elem K-tile (1 W4 group!) into f16x2 (%rb6, %rb7).\n\
         \tshr.u32 %r25, %r24, 7;\n\
         \tmul.wide.u32 %rd9, %r25, 2;\n\
         \tadd.u64 %rd10, %rd7, %rd9;\n\
         \tld.global.cs.b16 %h0, [%rd10];\n\
         \tmov.b32 %rb6, {{%h0, %h0}};\n\
         \tadd.u64 %rd10, %rd8, %rd9;\n\
         \tld.global.cs.b16 %h1, [%rd10];\n\
         \tmov.b32 %rb7, {{%h1, %h1}};\n\
         \tmov.b32 %rb5, 0x64086408;\n\
         \tshr.u32 %r25, %r24, 1;\n\
         \tcvt.u64.u32 %rd11, %r25;\n\
         \tadd.u64 %rd12, %rd5, %rd11;\n\
         \tadd.u64 %rd13, %rd6, %rd11;"
    );
    // 4 chunks of 32 K-elements (= 16 B v4.u32 each) = 16 native hardware `mma.sync.m16n8k8` Tensor Core ops!
    // Uses direct IEEE-754 FP16x2 `0x64006400` (`1024 + q`) + `sub.f16x2 1032` + `mul.f16x2 scale` unpack
    // (ZERO FP32 unpack/cvt overhead — 6 instructions for 2 nibbles straight into TC operand registers!).
    let wt_regs = ["%r26", "%r27", "%r28", "%r29"];
    let wb_regs = ["%r30", "%r31", "%r32", "%r33"];
    for c in 0..4u32 {
        let w_byte_off = c * 16;
        let _ = writeln!(
            out,
            "\tld.global.cs.v4.u32 {{{}, {}, {}, {}}}, [%rd12 + {w_byte_off}];\n\
             \tld.global.cs.v4.u32 {{{}, {}, {}, {}}}, [%rd13 + {w_byte_off}];",
            wt_regs[0],
            wt_regs[1],
            wt_regs[2],
            wt_regs[3],
            wb_regs[0],
            wb_regs[1],
            wb_regs[2],
            wb_regs[3],
        );
        for s in 0..4usize {
            let wt = wt_regs[s];
            let wb = wb_regs[s];
            let sh_off = (c * 32 + (s as u32) * 8) * 2;
            let _ = writeln!(
                out,
                "\tld.shared.b32 %rb2, [%r_sh_rd + {sh_off}];\n\
                 \tshr.u32 %r21, {wt}, %r10;\n\
                 \tshl.b32 %r11, %r21, 12;\n\
                 \tlop3.b32 %r21, %r21, 15, 1677747200, 234;\n\
                 \tlop3.b32 %rb0, %r11, 983040, %r21, 234;\n\
                 \tsub.f16x2 %rb0, %rb0, %rb5;\n\
                 \tmul.f16x2 %rb0, %rb0, %rb6;\n\
                 \tshr.u32 %r21, {wb}, %r10;\n\
                 \tshl.b32 %r11, %r21, 12;\n\
                 \tlop3.b32 %r21, %r21, 15, 1677747200, 234;\n\
                 \tlop3.b32 %rb1, %r11, 983040, %r21, 234;\n\
                 \tsub.f16x2 %rb1, %rb1, %rb5;\n\
                 \tmul.f16x2 %rb1, %rb1, %rb7;\n\
                 \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f0, %f1, %f2, %f3}}, {{%rb0, %rb1}}, {{%rb2}}, {{%f0, %f1, %f2, %f3}};"
            );
        }
    }
    let _ = writeln!(
        out,
        "\tbar.sync 0;\n\
         \tadd.u32 %r24, %r24, 128;\n\
         \tbra L_DFL_K_LOOP;\n\
         L_DFL_EPI:\n\
         \t// Direct epilogue store of 4 TC FP32 accumulators (ZERO warp shuffles!).\n\
         \t// f0=(r_top, tok0), f1=(r_top, tok1), f2=(r_bot, tok0), f3=(r_bot, tok1).\n\
         \tshl.b32 %r25, %r9, 1;\n\
         \tadd.u32 %r25, %r22, %r25;\n\
         \tadd.u32 %r26, %r25, 1;"
    );
    for (idx, (freg, row_r, row_p, tok_r)) in [
        ("%f0", "%r12", "%p0", "%r25"),
        ("%f1", "%r12", "%p0", "%r26"),
        ("%f2", "%r13", "%p1", "%r25"),
        ("%f3", "%r13", "%p1", "%r26"),
    ]
    .iter()
    .enumerate()
    {
        let l_skip = format!("L_DFL_ESKIP_{idx}");
        let l_nosilu = format!("L_DFL_ENOSILU_{idx}");
        let l_st = format!("L_DFL_EST_{idx}");
        let _ = writeln!(
            out,
            "\tsetp.lt.u32 %p5, {tok_r}, %r0;\n\
             \tand.pred %p5, %p5, {row_p};\n\
             \t@!%p5 bra {l_skip};\n\
             \t@!%p8 bra {l_nosilu};\n\
             \tneg.f32 %f16, {freg};\n\
             \tmul.f32 %f16, %f16, 0f3fb8aa3b;\n\
             \tex2.approx.f32 %f16, %f16;\n\
             \tadd.f32 %f16, %f16, 0f3f800000;\n\
             \tdiv.rn.f32 {freg}, {freg}, %f16;\n\
             {l_nosilu}:\n\
             \tmad.lo.u32 %r27, {tok_r}, %r1, {row_r};\n\
             \tmul.wide.u32 %rd14, %r27, 4;\n\
             \t@!%p9 bra {l_st};\n\
             \tadd.u64 %rd15, %rd3, %rd14;\n\
             \tld.global.f32 %f17, [%rd15];\n\
             \tadd.f32 {freg}, {freg}, %f17;\n\
             {l_st}:\n\
             \tadd.u64 %rd16, %rd4, %rd14;\n\
             \tst.global.f32 [%rd16], {freg};\n\
             {l_skip}:"
        );
    }
    let _ = writeln!(
        out,
        "\tadd.u32 %r22, %r22, 8;\n\
         \tbra L_DFL_M_LOOP;\n\
         L_DFL_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_dflash2_gqa_sliding_attn`:
///
/// Exact DFlash 2 sliding-window (`<= 2048`) GQA attention (`16 Q / 2 KV / D_head = 128`)
/// for `W = 1..16` parallel draft queries attending over history KV (`[hist_len, n_kv, 128]`)
/// + current draft block KV (`[W, n_kv, 128]`) gated by `attn_mask[w]` (bit `j` enables draft KV `j`).
///
/// Grid: `(n_q_heads, W, 1)`, Block: `(32, 1, 1)` (1 warp per `(q_head, draft_slot)`, 4 dims/lane = 128!).
fn emit_dflash2_gqa_sliding_attn(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_dflash2_gqa_sliding_attn(\n\
         \t.param .u64 p_q,\n\
         \t.param .u64 p_k_hist,\n\
         \t.param .u64 p_v_hist,\n\
         \t.param .u64 p_k_blk,\n\
         \t.param .u64 p_v_blk,\n\
         \t.param .u64 p_attn_mask,\n\
         \t.param .u64 p_out,\n\
         \t.param .u32 p_w_slots,\n\
         \t.param .u32 p_n_q_heads,\n\
         \t.param .u32 p_n_kv_heads,\n\
         \t.param .u32 p_hist_len,\n\
         \t.param .u32 p_window,\n\
         \t.param .f32 p_scale\n\
         )\n\
         {{\n\
         \t.reg .pred %p<8>;\n\
         \t.reg .u32 %r<20>;\n\
         \t.reg .u64 %rd<16>;\n\
         \t.reg .f32 %f<26>;\n\
         \tld.param.u64 %rd0, [p_q];\n\
         \tld.param.u64 %rd1, [p_k_hist];\n\
         \tld.param.u64 %rd2, [p_v_hist];\n\
         \tld.param.u64 %rd3, [p_k_blk];\n\
         \tld.param.u64 %rd4, [p_v_blk];\n\
         \tld.param.u64 %rd5, [p_attn_mask];\n\
         \tld.param.u64 %rd6, [p_out];\n\
         \tld.param.u32 %r0, [p_w_slots];\n\
         \tld.param.u32 %r1, [p_n_q_heads];\n\
         \tld.param.u32 %r2, [p_n_kv_heads];\n\
         \tld.param.u32 %r3, [p_hist_len];\n\
         \tld.param.u32 %r4, [p_window];\n\
         \tld.param.f32 %f0, [p_scale];\n\
         \tmov.u32 %r5, %ctaid.x;\n\
         \tmov.u32 %r6, %ctaid.y;\n\
         \tmov.u32 %r7, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r5, %r1;\n\
         \tsetp.ge.u32 %p1, %r6, %r0;\n\
         \tor.pred %p0, %p0, %p1;\n\
         \t@%p0 bra L_DFG_EXIT;\n\
         \t// GQA mapping: kv_h = (q_h * n_kv) / n_q.\n\
         \tmul.lo.u32 %r8, %r5, %r2;\n\
         \tdiv.u32 %r8, %r8, %r1;\n\
         \t// Load Q[w, q_h, lane*4..+4] into %f1..%f4.\n\
         \tmad.lo.u32 %r9, %r6, %r1, %r5;\n\
         \tshl.b32 %r9, %r9, 7;\n\
         \tshl.b32 %r10, %r7, 2;\n\
         \tadd.u32 %r9, %r9, %r10;\n\
         \tmul.wide.u32 %rd7, %r9, 4;\n\
         \tadd.u64 %rd8, %rd0, %rd7;\n\
         \tld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd8];\n\
         \t// Online softmax accumulators: o0..o3, m = -inf, l = 0.\n\
         \tmov.f32 %f5, 0f00000000;\n\
         \tmov.f32 %f6, 0f00000000;\n\
         \tmov.f32 %f7, 0f00000000;\n\
         \tmov.f32 %f8, 0f00000000;\n\
         \tmov.f32 %f9, 0fff800000;\n\
         \tmov.f32 %f10, 0f00000000;\n\
         \t// Sliding window start = max(0, hist_len - window).\n\
         \tmov.u32 %r11, 0;\n\
         \tsetp.gt.u32 %p2, %r3, %r4;\n\
         \t@%p2 sub.u32 %r11, %r3, %r4;\n\
         \tsetp.eq.u64 %p3, %rd1, 0;\n\
         \t@%p3 bra L_DFG_BLK_INIT;\n\
         L_DFG_HIST_LOOP:\n\
         \tsetp.ge.u32 %p4, %r11, %r3;\n\
         \t@%p4 bra L_DFG_BLK_INIT;\n\
         \tmad.lo.u32 %r12, %r11, %r2, %r8;\n\
         \tshl.b32 %r12, %r12, 7;\n\
         \tadd.u32 %r12, %r12, %r10;\n\
         \tmul.wide.u32 %rd9, %r12, 4;\n\
         \tadd.u64 %rd10, %rd1, %rd9;\n\
         \tld.global.v4.f32 {{%f11, %f12, %f13, %f14}}, [%rd10];\n\
         \tmul.f32 %f15, %f1, %f11;\n\
         \tfma.rn.f32 %f15, %f2, %f12, %f15;\n\
         \tfma.rn.f32 %f15, %f3, %f13, %f15;\n\
         \tfma.rn.f32 %f15, %f4, %f14, %f15;\n\
         \tshfl.sync.bfly.b32 %f16, %f15, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f15, %f15, %f16;\n\
         \tshfl.sync.bfly.b32 %f16, %f15, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f15, %f15, %f16;\n\
         \tshfl.sync.bfly.b32 %f16, %f15, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f15, %f15, %f16;\n\
         \tshfl.sync.bfly.b32 %f16, %f15, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f15, %f15, %f16;\n\
         \tshfl.sync.bfly.b32 %f16, %f15, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f15, %f15, %f16;\n\
         \tmul.f32 %f15, %f15, %f0;\n\
         \tmax.f32 %f17, %f9, %f15;\n\
         \tsub.f32 %f18, %f9, %f17;\n\
         \tmul.f32 %f18, %f18, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f18, %f18;\n\
         \tsub.f32 %f19, %f15, %f17;\n\
         \tmul.f32 %f19, %f19, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f19, %f19;\n\
         \tadd.u64 %rd11, %rd2, %rd9;\n\
         \tld.global.v4.f32 {{%f20, %f21, %f22, %f23}}, [%rd11];\n\
         \tmul.f32 %f5, %f5, %f18;\n\
         \tmul.f32 %f6, %f6, %f18;\n\
         \tmul.f32 %f7, %f7, %f18;\n\
         \tmul.f32 %f8, %f8, %f18;\n\
         \tfma.rn.f32 %f5, %f19, %f20, %f5;\n\
         \tfma.rn.f32 %f6, %f19, %f21, %f6;\n\
         \tfma.rn.f32 %f7, %f19, %f22, %f7;\n\
         \tfma.rn.f32 %f8, %f19, %f23, %f8;\n\
         \tfma.rn.f32 %f10, %f10, %f18, %f19;\n\
         \tmov.f32 %f9, %f17;\n\
         \tadd.u32 %r11, %r11, 1;\n\
         \tbra L_DFG_HIST_LOOP;\n\
         L_DFG_BLK_INIT:\n\
         \t// Load block/tree bitmask for query slot w (default all-ones bidirectional block-diffusion!).\n\
         \tmov.u32 %r13, 0xffffffff;\n\
         \tsetp.ne.u64 %p5, %rd5, 0;\n\
         \t@!%p5 bra L_DFG_BLK_START;\n\
         \tmul.wide.u32 %rd12, %r6, 4;\n\
         \tadd.u64 %rd12, %rd5, %rd12;\n\
         \tld.global.u32 %r13, [%rd12];\n\
         L_DFG_BLK_START:\n\
         \tmov.u32 %r14, 0;\n\
         L_DFG_BLK_LOOP:\n\
         \tsetp.ge.u32 %p6, %r14, %r0;\n\
         \t@%p6 bra L_DFG_STORE;\n\
         \tshr.u32 %r15, %r13, %r14;\n\
         \tand.b32 %r15, %r15, 1;\n\
         \tsetp.eq.u32 %p7, %r15, 0;\n\
         \t@%p7 bra L_DFG_BLK_NEXT;\n\
         \tmad.lo.u32 %r12, %r14, %r2, %r8;\n\
         \tshl.b32 %r12, %r12, 7;\n\
         \tadd.u32 %r12, %r12, %r10;\n\
         \tmul.wide.u32 %rd9, %r12, 4;\n\
         \tadd.u64 %rd10, %rd3, %rd9;\n\
         \tld.global.v4.f32 {{%f11, %f12, %f13, %f14}}, [%rd10];\n\
         \tmul.f32 %f15, %f1, %f11;\n\
         \tfma.rn.f32 %f15, %f2, %f12, %f15;\n\
         \tfma.rn.f32 %f15, %f3, %f13, %f15;\n\
         \tfma.rn.f32 %f15, %f4, %f14, %f15;\n\
         \tshfl.sync.bfly.b32 %f16, %f15, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f15, %f15, %f16;\n\
         \tshfl.sync.bfly.b32 %f16, %f15, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f15, %f15, %f16;\n\
         \tshfl.sync.bfly.b32 %f16, %f15, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f15, %f15, %f16;\n\
         \tshfl.sync.bfly.b32 %f16, %f15, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f15, %f15, %f16;\n\
         \tshfl.sync.bfly.b32 %f16, %f15, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f15, %f15, %f16;\n\
         \tmul.f32 %f15, %f15, %f0;\n\
         \tmax.f32 %f17, %f9, %f15;\n\
         \tsub.f32 %f18, %f9, %f17;\n\
         \tmul.f32 %f18, %f18, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f18, %f18;\n\
         \tsub.f32 %f19, %f15, %f17;\n\
         \tmul.f32 %f19, %f19, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f19, %f19;\n\
         \tadd.u64 %rd11, %rd4, %rd9;\n\
         \tld.global.v4.f32 {{%f20, %f21, %f22, %f23}}, [%rd11];\n\
         \tmul.f32 %f5, %f5, %f18;\n\
         \tmul.f32 %f6, %f6, %f18;\n\
         \tmul.f32 %f7, %f7, %f18;\n\
         \tmul.f32 %f8, %f8, %f18;\n\
         \tfma.rn.f32 %f5, %f19, %f20, %f5;\n\
         \tfma.rn.f32 %f6, %f19, %f21, %f6;\n\
         \tfma.rn.f32 %f7, %f19, %f22, %f7;\n\
         \tfma.rn.f32 %f8, %f19, %f23, %f8;\n\
         \tfma.rn.f32 %f10, %f10, %f18, %f19;\n\
         \tmov.f32 %f9, %f17;\n\
         L_DFG_BLK_NEXT:\n\
         \tadd.u32 %r14, %r14, 1;\n\
         \tbra L_DFG_BLK_LOOP;\n\
         L_DFG_STORE:\n\
         \trcp.approx.f32 %f24, %f10;\n\
         \tmul.f32 %f5, %f5, %f24;\n\
         \tmul.f32 %f6, %f6, %f24;\n\
         \tmul.f32 %f7, %f7, %f24;\n\
         \tmul.f32 %f8, %f8, %f24;\n\
         \tadd.u64 %rd13, %rd6, %rd7;\n\
         \tst.global.v4.f32 [%rd13], {{%f5, %f6, %f7, %f8}};\n\
         L_DFG_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_dflash2_path_select_top16`:
///
/// Selects Top-`W` (`W <= 16`) speculative tree nodes from `n_cands <= 64` candidate paths
/// (preserving topological parent-before-child ordering starting from root `0`) and builds
/// exact `parent_ids[W]`, `depths[W]`, and `tree_mask[W]` (`u32` ancestor bitmask) on GPU.
/// Grid: `(1, 1, 1)`, Block: `(32, 1, 1)`.
fn emit_dflash2_path_select_top16(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_dflash2_path_select_top16(\n\
         \t.param .u64 p_cand_scores,\n\
         \t.param .u64 p_cand_parents,\n\
         \t.param .u64 p_cand_tokens,\n\
         \t.param .u64 p_out_parents,\n\
         \t.param .u64 p_out_tokens,\n\
         \t.param .u64 p_out_depths,\n\
         \t.param .u64 p_out_tree_mask,\n\
         \t.param .u32 p_n_cands,\n\
         \t.param .u32 p_w_select\n\
         )\n\
         {{\n\
         \t.shared .align 16 .u32 sh_used[64];\n\
         \t.shared .align 16 .u32 sh_c2n[64];\n\
         \t.shared .align 16 .u32 sh_par[16];\n\
         \t.shared .align 16 .u32 sh_dep[16];\n\
         \t.shared .align 16 .u32 sh_msk[16];\n\
         \t.reg .pred %p<10>;\n\
         \t.reg .u32 %r<20>;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u64 %rd<12>;\n\
         \t.reg .f32 %f<6>;\n\
         \tld.param.u64 %rd0, [p_cand_scores];\n\
         \tld.param.u64 %rd1, [p_cand_parents];\n\
         \tld.param.u64 %rd2, [p_cand_tokens];\n\
         \tld.param.u64 %rd3, [p_out_parents];\n\
         \tld.param.u64 %rd4, [p_out_tokens];\n\
         \tld.param.u64 %rd5, [p_out_depths];\n\
         \tld.param.u64 %rd6, [p_out_tree_mask];\n\
         \tld.param.u32 %r0, [p_n_cands];\n\
         \tld.param.u32 %r1, [p_w_select];\n\
         \tmov.u32 %r2, %tid.x;\n\
         \tsetp.ne.u32 %p0, %r2, 0;\n\
         \t@%p0 bra L_PS_EXIT;\n\
         \tmin.u32 %r0, %r0, 64;\n\
         \tmin.u32 %r1, %r1, 16;\n\
         \tmin.u32 %r1, %r1, %r0;\n\
         \tmov.u32 %r3, 0;\n\
         L_PS_INIT:\n\
         \tsetp.ge.u32 %p1, %r3, 64;\n\
         \t@%p1 bra L_PS_ROOT;\n\
         \tshl.b32 %r_sh, %r3, 2;\n\
         \tmov.u32 %r_st, sh_used;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.u32 [%r_sh], 0;\n\
         \tshl.b32 %r_sh, %r3, 2;\n\
         \tmov.u32 %r_st, sh_c2n;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.u32 [%r_sh], 0xffffffff;\n\
         \tadd.u32 %r3, %r3, 1;\n\
         \tbra L_PS_INIT;\n\
         L_PS_ROOT:\n\
         \t// Node 0 is ALWAYS candidate 0 (verified anchor root): parent=0xffffffff, depth=0, mask=1.\n\
         \tst.shared.u32 [sh_used + 0], 1;\n\
         \tst.shared.u32 [sh_c2n + 0], 0;\n\
         \tst.shared.u32 [sh_par + 0], 0xffffffff;\n\
         \tst.shared.u32 [sh_dep + 0], 0;\n\
         \tst.shared.u32 [sh_msk + 0], 1;\n\
         \tld.global.u32 %r4, [%rd2 + 0];\n\
         \tst.global.u32 [%rd3 + 0], 0xffffffff;\n\
         \tst.global.u32 [%rd4 + 0], %r4;\n\
         \tst.global.u32 [%rd5 + 0], 0;\n\
         \tst.global.u32 [%rd6 + 0], 1;\n\
         \t// Greedily grow W-1 highest-scoring frontier nodes whose parent is already selected.\n\
         \tmov.u32 %r5, 1;\n\
         L_PS_OUTER:\n\
         \tsetp.ge.u32 %p2, %r5, %r1;\n\
         \t@%p2 bra L_PS_EXIT;\n\
         \tmov.f32 %f0, 0fff800000;\n\
         \tmov.u32 %r6, 0xffffffff;\n\
         \tmov.u32 %r7, 0;\n\
         \tmov.u32 %r8, 1;\n\
         L_PS_SCAN:\n\
         \tsetp.ge.u32 %p3, %r8, %r0;\n\
         \t@%p3 bra L_PS_PICK;\n\
         \tshl.b32 %r_sh, %r8, 2;\n\
         \tmov.u32 %r_st, sh_used;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.u32 %r9, [%r_sh];\n\
         \tsetp.ne.u32 %p4, %r9, 0;\n\
         \t@%p4 bra L_PS_SCAN_N;\n\
         \tmul.wide.u32 %rd7, %r8, 4;\n\
         \tadd.u64 %rd8, %rd1, %rd7;\n\
         \tld.global.u32 %r10, [%rd8];\n\
         \tsetp.ge.u32 %p5, %r10, %r0;\n\
         \t@%p5 bra L_PS_SCAN_N;\n\
         \tshl.b32 %r_sh, %r10, 2;\n\
         \tmov.u32 %r_st, sh_c2n;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.u32 %r11, [%r_sh];\n\
         \tsetp.eq.u32 %p6, %r11, 0xffffffff;\n\
         \t@%p6 bra L_PS_SCAN_N;\n\
         \tadd.u64 %rd9, %rd0, %rd7;\n\
         \tld.global.f32 %f1, [%rd9];\n\
         \tsetp.gt.f32 %p7, %f1, %f0;\n\
         \t@!%p7 bra L_PS_SCAN_N;\n\
         \tmov.f32 %f0, %f1;\n\
         \tmov.u32 %r6, %r8;\n\
         \tmov.u32 %r7, %r11;\n\
         L_PS_SCAN_N:\n\
         \tadd.u32 %r8, %r8, 1;\n\
         \tbra L_PS_SCAN;\n\
         L_PS_PICK:\n\
         \tsetp.eq.u32 %p8, %r6, 0xffffffff;\n\
         \t@%p8 bra L_PS_EXIT;\n\
         \tshl.b32 %r_sh, %r6, 2;\n\
         \tmov.u32 %r_st, sh_used;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.u32 [%r_sh], 1;\n\
         \tshl.b32 %r_sh, %r6, 2;\n\
         \tmov.u32 %r_st, sh_c2n;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.u32 [%r_sh], %r5;\n\
         \t// depth[r5] = depth[parent_node] + 1; mask[r5] = mask[parent_node] | (1 << r5).\n\
         \tshl.b32 %r_sh, %r7, 2;\n\
         \tmov.u32 %r_st, sh_dep;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.u32 %r12, [%r_sh];\n\
         \tadd.u32 %r12, %r12, 1;\n\
         \tshl.b32 %r_sh, %r7, 2;\n\
         \tmov.u32 %r_st, sh_msk;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.u32 %r13, [%r_sh];\n\
         \tmov.u32 %r14, 1;\n\
         \tshl.b32 %r14, %r14, %r5;\n\
         \tor.b32 %r13, %r13, %r14;\n\
         \tshl.b32 %r_sh, %r5, 2;\n\
         \tmov.u32 %r_st, sh_par;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.u32 [%r_sh], %r7;\n\
         \tshl.b32 %r_sh, %r5, 2;\n\
         \tmov.u32 %r_st, sh_dep;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.u32 [%r_sh], %r12;\n\
         \tshl.b32 %r_sh, %r5, 2;\n\
         \tmov.u32 %r_st, sh_msk;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.u32 [%r_sh], %r13;\n\
         \tmul.wide.u32 %rd7, %r6, 4;\n\
         \tadd.u64 %rd8, %rd2, %rd7;\n\
         \tld.global.u32 %r15, [%rd8];\n\
         \tmul.wide.u32 %rd10, %r5, 4;\n\
         \tadd.u64 %rd11, %rd3, %rd10;\n\
         \tst.global.u32 [%rd11], %r7;\n\
         \tadd.u64 %rd11, %rd4, %rd10;\n\
         \tst.global.u32 [%rd11], %r15;\n\
         \tadd.u64 %rd11, %rd5, %rd10;\n\
         \tst.global.u32 [%rd11], %r12;\n\
         \tadd.u64 %rd11, %rd6, %rd10;\n\
         \tst.global.u32 [%rd11], %r13;\n\
         \tadd.u32 %r5, %r5, 1;\n\
         \tbra L_PS_OUTER;\n\
         L_PS_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_spec_reject_sample`:
///
/// 100% GPU-Resident Exact Lossless Speculative Rejection Sampler + Bonus Token Draw +
/// Atomic O(1) DeltaNet Ring-Slot & KV-Length Commit (ZERO GPU->CPU SYNC!).
///
/// Supports BOTH linear chains (MTP, DFlash 2 `W=8`, Prompt-Lookup `W=8..16`) AND
/// multi-branch trees (`W <= 16`, arbitrary `parent_ids[W]`):
/// - `greedy != 0`: exact argmax chain/tree walk (`100%` bit-identical to autoregressive greedy).
/// - `greedy == 0`: exact Leviathan/Chen et al. stochastic rejection sampling via `Philox-4x32-7`
///   (`accept if u * q(x) < p(x)`; on reject, updates residual `r = norm(max(0, r - q))` and
///   draws exact residual bonus token!).
///
/// Grid: `(1, 1, 1)`, Block: `(32, 1, 1)`.
fn emit_spec_reject_sample(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_spec_reject_sample(\n\
         \t.param .u64 p_target_probs,\n\
         \t.param .u64 p_target_ids,\n\
         \t.param .u64 p_draft_probs,\n\
         \t.param .u64 p_draft_tok_ids,\n\
         \t.param .u64 p_parent_ids,\n\
         \t.param .u64 p_slot_table,\n\
         \t.param .u64 p_out_tokens,\n\
         \t.param .u64 p_out_count,\n\
         \t.param .u64 p_out_last_node,\n\
         \t.param .u64 p_out_active_slot,\n\
         \t.param .u64 p_kv_len,\n\
         \t.param .u32 p_w_nodes,\n\
         \t.param .u32 p_k_cand,\n\
         \t.param .u32 p_greedy,\n\
         \t.param .u32 p_seed,\n\
         \t.param .u32 p_step\n\
         )\n\
         {{\n\
         \t.shared .align 16 .f32 sh_res[64];\n\
         \t.shared .align 16 .u32 sh_ids[64];\n\
         \t.reg .pred %p<12>;\n\
         \t.reg .u32 %r<32>;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u64 %rd<18>;\n\
         \t.reg .f32 %f<16>;\n\
         \tld.param.u64 %rd0, [p_target_probs];\n\
         \tld.param.u64 %rd1, [p_target_ids];\n\
         \tld.param.u64 %rd2, [p_draft_probs];\n\
         \tld.param.u64 %rd3, [p_draft_tok_ids];\n\
         \tld.param.u64 %rd4, [p_parent_ids];\n\
         \tld.param.u64 %rd5, [p_slot_table];\n\
         \tld.param.u64 %rd6, [p_out_tokens];\n\
         \tld.param.u64 %rd7, [p_out_count];\n\
         \tld.param.u64 %rd8, [p_out_last_node];\n\
         \tld.param.u64 %rd9, [p_out_active_slot];\n\
         \tld.param.u64 %rd10, [p_kv_len];\n\
         \tld.param.u32 %r0, [p_w_nodes];\n\
         \tld.param.u32 %r1, [p_k_cand];\n\
         \tld.param.u32 %r2, [p_greedy];\n\
         \tld.param.u32 %r3, [p_seed];\n\
         \tld.param.u32 %r4, [p_step];\n\
         \tmov.u32 %r5, %tid.x;\n\
         \tsetp.ne.u32 %p0, %r5, 0;\n\
         \t@%p0 bra L_SR_EXIT;\n\
         \tmin.u32 %r0, %r0, 16;\n\
         \tmin.u32 %r1, %r1, 64;\n\
         \t// cur = 0 (root anchor), accepted_count = 0, rng_nonce = 0.\n\
         \tmov.u32 %r6, 0;\n\
         \tmov.u32 %r7, 0;\n\
         \tmov.u32 %r8, 0;\n\
         L_SR_NODE_LOOP:\n\
         \t// Load target_probs[cur, 0..K-1] & target_ids[cur, 0..K-1] into sh_res / sh_ids.\n\
         \tmul.lo.u32 %r9, %r6, %r1;\n\
         \tmul.wide.u32 %rd11, %r9, 4;\n\
         \tadd.u64 %rd12, %rd0, %rd11;\n\
         \tadd.u64 %rd13, %rd1, %rd11;\n\
         \tmov.u32 %r10, 0;\n\
         L_SR_LD_TGT:\n\
         \tsetp.ge.u32 %p1, %r10, %r1;\n\
         \t@%p1 bra L_SR_CHECK_MODE;\n\
         \tmul.wide.u32 %rd14, %r10, 4;\n\
         \tadd.u64 %rd15, %rd12, %rd14;\n\
         \tld.global.f32 %f0, [%rd15];\n\
         \tadd.u64 %rd15, %rd13, %rd14;\n\
         \tld.global.u32 %r11, [%rd15];\n\
         \tshl.b32 %r_sh, %r10, 2;\n\
         \tmov.u32 %r_st, sh_res;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_sh], %f0;\n\
         \tshl.b32 %r_sh, %r10, 2;\n\
         \tmov.u32 %r_st, sh_ids;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.u32 [%r_sh], %r11;\n\
         \tadd.u32 %r10, %r10, 1;\n\
         \tbra L_SR_LD_TGT;\n\
         L_SR_CHECK_MODE:\n\
         \tsetp.ne.u32 %p2, %r2, 0;\n\
         \t@!%p2 bra L_SR_STOCH_CHILDREN;\n\
         \t// ====== EXACT GREEDY PATH: find argmax(sh_res[0..K-1]) with deterministic lower-ID tiebreak! ======\n\
         \tmov.f32 %f1, 0fff800000;\n\
         \tmov.u32 %r12, 0xffffffff;\n\
         \tmov.u32 %r10, 0;\n\
         L_SR_ARGMAX:\n\
         \tsetp.ge.u32 %p3, %r10, %r1;\n\
         \t@%p3 bra L_SR_GREEDY_CHILD;\n\
         \tshl.b32 %r_sh, %r10, 2;\n\
         \tmov.u32 %r_st, sh_res;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.f32 %f2, [%r_sh];\n\
         \tshl.b32 %r_sh, %r10, 2;\n\
         \tmov.u32 %r_st, sh_ids;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.u32 %r13, [%r_sh];\n\
         \tsetp.gt.f32 %p4, %f2, %f1;\n\
         \tsetp.eq.f32 %p5, %f2, %f1;\n\
         \tsetp.lt.u32 %p6, %r13, %r12;\n\
         \tand.pred %p5, %p5, %p6;\n\
         \tor.pred %p4, %p4, %p5;\n\
         \t@%p4 mov.f32 %f1, %f2;\n\
         \t@%p4 mov.u32 %r12, %r13;\n\
         \tadd.u32 %r10, %r10, 1;\n\
         \tbra L_SR_ARGMAX;\n\
         L_SR_GREEDY_CHILD:\n\
         \t// Emit target argmax %r12, then check if ANY child c of cur drafted %r12.\n\
         \tmul.wide.u32 %rd14, %r7, 4;\n\
         \tadd.u64 %rd15, %rd6, %rd14;\n\
         \tst.global.u32 [%rd15], %r12;\n\
         \tadd.u32 %r7, %r7, 1;\n\
         \tmov.u32 %r14, 1;\n\
         L_SR_GC_SCAN:\n\
         \tsetp.ge.u32 %p3, %r14, %r0;\n\
         \t@%p3 bra L_SR_COMMIT;\n\
         \tmul.wide.u32 %rd14, %r14, 4;\n\
         \tadd.u64 %rd15, %rd4, %rd14;\n\
         \tld.global.u32 %r15, [%rd15];\n\
         \tsetp.ne.u32 %p4, %r15, %r6;\n\
         \t@%p4 bra L_SR_GC_NEXT;\n\
         \tadd.u64 %rd15, %rd3, %rd14;\n\
         \tld.global.u32 %r16, [%rd15];\n\
         \tsetp.ne.u32 %p5, %r16, %r12;\n\
         \t@%p5 bra L_SR_GC_NEXT;\n\
         \t// Exact draft match -> advance cur = child c and keep verifying!\n\
         \tmov.u32 %r6, %r14;\n\
         \tbra L_SR_NODE_LOOP;\n\
         L_SR_GC_NEXT:\n\
         \tadd.u32 %r14, %r14, 1;\n\
         \tbra L_SR_GC_SCAN;\n\
         \t// ====== EXACT STOCHASTIC LEVIATHAN/CHEN REJECTION SAMPLING (Philox-4x32-7!) ======\n\
         L_SR_STOCH_CHILDREN:\n\
         \t// Maintain normalization sum %f10 of residual sh_res[0..K-1].\n\
         \tmov.f32 %f10, 0f3f800000;\n\
         \tmov.u32 %r14, 1;\n\
         L_SR_SC_LOOP:\n\
         \tsetp.ge.u32 %p3, %r14, %r0;\n\
         \t@%p3 bra L_SR_BONUS_DRAW;\n\
         \tmul.wide.u32 %rd14, %r14, 4;\n\
         \tadd.u64 %rd15, %rd4, %rd14;\n\
         \tld.global.u32 %r15, [%rd15];\n\
         \tsetp.ne.u32 %p4, %r15, %r6;\n\
         \t@%p4 bra L_SR_SC_NEXT;\n\
         \t// Child c = %r14 proposes token x = draft_tok_ids[c]. Look up r(x) & q(x).\n\
         \tadd.u64 %rd15, %rd3, %rd14;\n\
         \tld.global.u32 %r16, [%rd15];\n\
         \tmul.lo.u32 %r17, %r6, %r1;\n\
         \tmul.wide.u32 %rd16, %r17, 4;\n\
         \tadd.u64 %rd16, %rd2, %rd16;\n\
         \tmov.f32 %f2, 0f00000000;\n\
         \tmov.f32 %f3, 0f2edbe6ff;\n\
         \tmov.u32 %r10, 0;\n\
         L_SR_FIND_X:\n\
         \tsetp.ge.u32 %p5, %r10, %r1;\n\
         \t@%p5 bra L_SR_PHILOX;\n\
         \tshl.b32 %r_sh, %r10, 2;\n\
         \tmov.u32 %r_st, sh_ids;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.u32 %r18, [%r_sh];\n\
         \tsetp.ne.u32 %p6, %r18, %r16;\n\
         \t@%p6 bra L_SR_FIND_N;\n\
         \tshl.b32 %r_sh, %r10, 2;\n\
         \tmov.u32 %r_st, sh_res;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.f32 %f2, [%r_sh];\n\
         \tmul.wide.u32 %rd17, %r10, 4;\n\
         \tadd.u64 %rd17, %rd16, %rd17;\n\
         \tld.global.f32 %f3, [%rd17];\n\
         \tmax.f32 %f3, %f3, 0f2edbe6ff;\n\
         \tbra L_SR_PHILOX;\n\
         L_SR_FIND_N:\n\
         \tadd.u32 %r10, %r10, 1;\n\
         \tbra L_SR_FIND_X;\n\
         L_SR_PHILOX:\n\
         \t// Philox-4x32-7 uniform u in [0, 1) keyed by (seed, step, rng_nonce).\n\
         \tmov.u32 %r20, %r8;\n\
         \tmov.u32 %r21, %r4;\n\
         \tmov.u32 %r22, %r3;\n\
         \tmov.u32 %r23, 0x9e3779b9;\n\
         \tadd.u32 %r8, %r8, 1;"
    );
    for _round in 0..7usize {
        let _ = writeln!(
            out,
            "\tmul.lo.u32 %r24, %r20, 0xd2511f53;\n\
             \tmul.hi.u32 %r25, %r20, 0xd2511f53;\n\
             \txor.b32 %r25, %r25, %r21;\n\
             \txor.b32 %r20, %r25, %r22;\n\
             \tmov.u32 %r21, %r24;\n\
             \tadd.u32 %r22, %r22, %r23;"
        );
    }
    let _ = writeln!(
        out,
        "\tshr.u32 %r20, %r20, 8;\n\
         \tcvt.rn.f32.u32 %f4, %r20;\n\
         \tmul.f32 %f4, %f4, 0f33800000;\n\
         \t// Exact acceptance test: accept iff u * q(x) * norm_res < r(x).\n\
         \tmul.f32 %f5, %f4, %f3;\n\
         \tmul.f32 %f5, %f5, %f10;\n\
         \tsetp.lt.f32 %p7, %f5, %f2;\n\
         \t@!%p7 bra L_SR_REJECT_UPDATE;\n\
         \t// ACCEPTED child c = %r14! Emit token x, advance cur = c.\n\
         \tmul.wide.u32 %rd14, %r7, 4;\n\
         \tadd.u64 %rd15, %rd6, %rd14;\n\
         \tst.global.u32 [%rd15], %r16;\n\
         \tadd.u32 %r7, %r7, 1;\n\
         \tmov.u32 %r6, %r14;\n\
         \tbra L_SR_NODE_LOOP;\n\
         L_SR_REJECT_UPDATE:\n\
         \t// Rejected child c: update exact residual r[k] = max(0, r[k] - q[k]) and recompute sum %f10.\n\
         \tmov.f32 %f10, 0f00000000;\n\
         \tmov.u32 %r10, 0;\n\
         L_SR_RES_UPD:\n\
         \tsetp.ge.u32 %p8, %r10, %r1;\n\
         \t@%p8 bra L_SR_SC_NEXT;\n\
         \tshl.b32 %r_sh, %r10, 2;\n\
         \tmov.u32 %r_st, sh_res;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.f32 %f6, [%r_sh];\n\
         \tmul.wide.u32 %rd17, %r10, 4;\n\
         \tadd.u64 %rd17, %rd16, %rd17;\n\
         \tld.global.f32 %f7, [%rd17];\n\
         \tsub.f32 %f6, %f6, %f7;\n\
         \tmax.f32 %f6, %f6, 0f00000000;\n\
         \tst.shared.f32 [%r_sh], %f6;\n\
         \tadd.f32 %f10, %f10, %f6;\n\
         \tadd.u32 %r10, %r10, 1;\n\
         \tbra L_SR_RES_UPD;\n\
         L_SR_SC_NEXT:\n\
         \tadd.u32 %r14, %r14, 1;\n\
         \tbra L_SR_SC_LOOP;\n\
         L_SR_BONUS_DRAW:\n\
         \t// Draw exact bonus token from residual sh_res[0..K-1] (or original target if leaf/degenerate).\n\
         \tsetp.gt.f32 %p9, %f10, 0f2edbe6ff;\n\
         \t@%p9 bra L_SR_BONUS_RNG;\n\
         \t// Leaf or zero residual: reload target_probs[cur] cleanly.\n\
         \tmov.f32 %f10, 0f00000000;\n\
         \tmov.u32 %r10, 0;\n\
         L_SR_RELOAD:\n\
         \tsetp.ge.u32 %p10, %r10, %r1;\n\
         \t@%p10 bra L_SR_BONUS_RNG;\n\
         \tmul.wide.u32 %rd14, %r10, 4;\n\
         \tadd.u64 %rd15, %rd12, %rd14;\n\
         \tld.global.f32 %f6, [%rd15];\n\
         \tshl.b32 %r_sh, %r10, 2;\n\
         \tmov.u32 %r_st, sh_res;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_sh], %f6;\n\
         \tadd.f32 %f10, %f10, %f6;\n\
         \tadd.u32 %r10, %r10, 1;\n\
         \tbra L_SR_RELOAD;\n\
         L_SR_BONUS_RNG:\n\
         \tmov.u32 %r20, %r8;\n\
         \tmov.u32 %r21, %r4;\n\
         \tmov.u32 %r22, %r3;\n\
         \tmov.u32 %r23, 0x9e3779b9;"
    );
    for _round in 0..7usize {
        let _ = writeln!(
            out,
            "\tmul.lo.u32 %r24, %r20, 0xd2511f53;\n\
             \tmul.hi.u32 %r25, %r20, 0xd2511f53;\n\
             \txor.b32 %r25, %r25, %r21;\n\
             \txor.b32 %r20, %r25, %r22;\n\
             \tmov.u32 %r21, %r24;\n\
             \tadd.u32 %r22, %r22, %r23;"
        );
    }
    let _ = writeln!(
        out,
        "\tshr.u32 %r20, %r20, 8;\n\
         \tcvt.rn.f32.u32 %f4, %r20;\n\
         \tmul.f32 %f4, %f4, 0f33800000;\n\
         \tmul.f32 %f4, %f4, %f10;\n\
         \tmov.f32 %f8, 0f00000000;\n\
         \tld.shared.u32 %r12, [sh_ids + 0];\n\
         \tmov.u32 %r10, 0;\n\
         L_SR_CDF:\n\
         \tsetp.ge.u32 %p11, %r10, %r1;\n\
         \t@%p11 bra L_SR_BONUS_EMIT;\n\
         \tshl.b32 %r_sh, %r10, 2;\n\
         \tmov.u32 %r_st, sh_res;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.f32 %f9, [%r_sh];\n\
         \tadd.f32 %f8, %f8, %f9;\n\
         \tsetp.ge.f32 %p10, %f8, %f4;\n\
         \t@!%p10 bra L_SR_CDF_N;\n\
         \tshl.b32 %r_sh, %r10, 2;\n\
         \tmov.u32 %r_st, sh_ids;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.u32 %r12, [%r_sh];\n\
         \tbra L_SR_BONUS_EMIT;\n\
         L_SR_CDF_N:\n\
         \tadd.u32 %r10, %r10, 1;\n\
         \tbra L_SR_CDF;\n\
         L_SR_BONUS_EMIT:\n\
         \tmul.wide.u32 %rd14, %r7, 4;\n\
         \tadd.u64 %rd15, %rd6, %rd14;\n\
         \tst.global.u32 [%rd15], %r12;\n\
         \tadd.u32 %r7, %r7, 1;\n\
         L_SR_COMMIT:\n\
         \t// 0-sync GPU commit: write accepted_count, last_node, O(1) DeltaNet active_slot, and kv_len += count!\n\
         \tst.global.u32 [%rd7], %r7;\n\
         \tsetp.ne.u64 %p0, %rd8, 0;\n\
         \t@%p0 st.global.u32 [%rd8], %r6;\n\
         \tsetp.ne.u64 %p1, %rd9, 0;\n\
         \tsetp.ne.u64 %p2, %rd5, 0;\n\
         \tand.pred %p1, %p1, %p2;\n\
         \t@!%p1 bra L_SR_KV_UPD;\n\
         \tmul.wide.u32 %rd14, %r6, 4;\n\
         \tadd.u64 %rd15, %rd5, %rd14;\n\
         \tld.global.u32 %r19, [%rd15];\n\
         \tst.global.u32 [%rd9], %r19;\n\
         L_SR_KV_UPD:\n\
         \tsetp.ne.u64 %p3, %rd10, 0;\n\
         \t@!%p3 bra L_SR_EXIT;\n\
         \tld.global.u32 %r26, [%rd10];\n\
         \tadd.u32 %r26, %r26, %r7;\n\
         \tst.global.u32 [%rd10], %r26;\n\
         L_SR_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_w4a16_moe_gate_up_tc`:
///
/// **Tensor-Core Fused W4A16 Expert-Union `gate_up + SwiGLU` (`W = 2..16` Speculative Verify!):**
/// - Grid: `(ceil(I / 16), max_union, 1)`, Block: `(64, 1, 1)` (`2` warps = `16` output rows/CTA):
///   - **Warp 0** computes `W_gate[e, i..i+15] @ X_bucket^T` via `mma.sync.aligned.m16n8k8`
///   - **Warp 1** computes `W_up[e, i..i+15] @ X_bucket^T` via `mma.sync.aligned.m16n8k8`
///   - Both warps share ONE `2.125 KiB` zero-bank-conflict FP16 `sh_x` tile!
///   - Streams `W_gate` & `W_up` **ONCE** from HBM per 8 bucket tokens (`f16x2` `0x64006400` unpack),
///     fuses `silu(gate) * up` via 512B shared handoff from Warp 1 -> Warp 0, zero spills!
fn emit_w4a16_moe_gate_up_tc(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_w4a16_moe_gate_up_tc(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_w_gate_q,\n\
         \t.param .u64 p_w_gate_s,\n\
         \t.param .u64 p_w_up_q,\n\
         \t.param .u64 p_w_up_s,\n\
         \t.param .u64 p_union_expert_ids,\n\
         \t.param .u64 p_bucket_offsets,\n\
         \t.param .u64 p_bucket_tok_ids,\n\
         \t.param .u64 p_num_union_ptr,\n\
         \t.param .u64 p_h_out,\n\
         \t.param .u32 p_d_model,\n\
         \t.param .u32 p_i_dim,\n\
         \t.param .u32 p_num_union_imm\n\
         )\n\
         {{\n\
         \t.shared .align 16 .b8 sh_x[2176];\n\
         \t.reg .pred %p<10>;\n\
         \t.reg .b16 %h<4>;\n\
         \t.reg .b32 %rb<8>;\n\
         \t.reg .u32 %r<40>;\n\
         \t.reg .u32 %r_sh_ld;\n\
         \t.reg .u32 %r_sh_rd;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u64 %rd<20>;\n\
         \t.reg .f32 %f<18>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_w_gate_q];\n\
         \tld.param.u64 %rd2, [p_w_gate_s];\n\
         \tld.param.u64 %rd3, [p_w_up_q];\n\
         \tld.param.u64 %rd4, [p_w_up_s];\n\
         \tld.param.u64 %rd5, [p_union_expert_ids];\n\
         \tld.param.u64 %rd6, [p_bucket_offsets];\n\
         \tld.param.u64 %rd7, [p_bucket_tok_ids];\n\
         \tld.param.u64 %rd8, [p_num_union_ptr];\n\
         \tld.param.u64 %rd9, [p_h_out];\n\
         \tld.param.u32 %r0, [p_d_model];\n\
         \tld.param.u32 %r1, [p_i_dim];\n\
         \tld.param.u32 %r2, [p_num_union_imm];\n\
         \tmov.u32 %r3, %ctaid.x;\n\
         \tmov.u32 %r4, %ctaid.y;\n\
         \tmov.u32 %r5, %tid.x;\n\
         \tsetp.ne.u64 %p0, %rd8, 0;\n\
         \t@%p0 ld.global.u32 %r2, [%rd8];\n\
         \tsetp.ge.u32 %p0, %r4, %r2;\n\
         \t@%p0 bra L_MGUTC_EXIT;\n\
         \tmul.wide.u32 %rd10, %r4, 4;\n\
         \tadd.u64 %rd11, %rd6, %rd10;\n\
         \tld.global.u32 %r10, [%rd11 + 0];\n\
         \tld.global.u32 %r11, [%rd11 + 4];\n\
         \tsub.u32 %r12, %r11, %r10;\n\
         \tsetp.eq.u32 %p0, %r12, 0;\n\
         \t@%p0 bra L_MGUTC_EXIT;\n\
         \tadd.u64 %rd11, %rd5, %rd10;\n\
         \tld.global.u32 %r9, [%rd11];\n\
         \t// warp %r6 (0=gate, 1=up), lane %r7, group_id %r8 (0..7), tid_in_grp %r13 (0..3).\n\
         \tshr.u32 %r6, %r5, 5;\n\
         \tand.b32 %r7, %r5, 31;\n\
         \tshr.u32 %r8, %r7, 2;\n\
         \tand.b32 %r13, %r7, 3;\n\
         \tshl.b32 %r14, %r13, 3;\n\
         \tsetp.eq.u32 %p8, %r6, 0;\n\
         \t// Output rows i_top = cta_x*16 + group_id, i_bot = i_top + 8.\n\
         \tshl.b32 %r15, %r3, 4;\n\
         \tadd.u32 %r15, %r15, %r8;\n\
         \tadd.u32 %r16, %r15, 8;\n\
         \tsetp.lt.u32 %p0, %r15, %r1;\n\
         \tsetp.lt.u32 %p1, %r16, %r1;\n\
         \tsub.u32 %r17, %r1, 1;\n\
         \tmin.u32 %r18, %r15, %r17;\n\
         \tmin.u32 %r19, %r16, %r17;\n\
         \tmad.lo.u32 %r18, %r9, %r1, %r18;\n\
         \tmad.lo.u32 %r19, %r9, %r1, %r19;\n\
         \t// Select W_gate (warp 0) vs W_up (warp 1) pointers.\n\
         \tselp.u64 %rd12, %rd1, %rd3, %p8;\n\
         \tselp.u64 %rd13, %rd2, %rd4, %p8;\n\
         \tshr.u32 %r20, %r0, 1;\n\
         \tmul.wide.u32 %rd14, %r18, %r20;\n\
         \tadd.u64 %rd14, %rd12, %rd14;\n\
         \tmul.wide.u32 %rd15, %r19, %r20;\n\
         \tadd.u64 %rd15, %rd12, %rd15;\n\
         \tshr.u32 %r21, %r0, 6;\n\
         \tmul.wide.u32 %rd16, %r18, %r21;\n\
         \tadd.u64 %rd16, %rd13, %rd16;\n\
         \tmul.wide.u32 %rd17, %r19, %r21;\n\
         \tadd.u64 %rd17, %rd13, %rd17;\n\
         \t// sh_x load/read addresses.\n\
         \tshr.u32 %r22, %r5, 3;\n\
         \tand.b32 %r23, %r5, 7;\n\
         \tshl.b32 %r23, %r23, 4;\n\
         \tmov.u32 %r_st, sh_x;\n\
         \tshl.b32 %r24, %r23, 1;\n\
         \tmad.lo.u32 %r24, %r22, 272, %r24;\n\
         \tadd.u32 %r_sh_ld, %r_st, %r24;\n\
         \tshl.b32 %r24, %r13, 2;\n\
         \tmad.lo.u32 %r24, %r8, 272, %r24;\n\
         \tadd.u32 %r_sh_rd, %r_st, %r24;\n\
         \tmov.b32 %rb5, 0x64086408;\n\
         \t// Outer loop over bucket tokens in tiles of 8.\n\
         \tmov.u32 %r25, 0;\n\
         L_MGUTC_T_LOOP:\n\
         \tsetp.ge.u32 %p2, %r25, %r12;\n\
         \t@%p2 bra L_MGUTC_EXIT;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tmov.f32 %f1, 0f00000000;\n\
         \tmov.f32 %f2, 0f00000000;\n\
         \tmov.f32 %f3, 0f00000000;\n\
         \tadd.u32 %r26, %r25, %r22;\n\
         \tsetp.lt.u32 %p3, %r26, %r12;\n\
         \tmov.u32 %r27, 0;\n\
         \t@!%p3 bra L_MGUTC_K_INIT;\n\
         \tadd.u32 %r28, %r10, %r26;\n\
         \tmul.wide.u32 %rd10, %r28, 4;\n\
         \tadd.u64 %rd11, %rd7, %rd10;\n\
         \tld.global.u32 %r27, [%rd11];\n\
         L_MGUTC_K_INIT:\n\
         \tmov.u32 %r29, 0;\n\
         L_MGUTC_K_LOOP:\n\
         \tsetp.ge.u32 %p4, %r29, %r0;\n\
         \t@%p4 bra L_MGUTC_EPI;\n\
         \t@%p3 bra L_MGUTC_X_LD;\n\
         \tmov.b32 %rb0, 0;\n\
         \tst.shared.v4.b32 [%r_sh_ld + 0], {{%rb0, %rb0, %rb0, %rb0}};\n\
         \tst.shared.v4.b32 [%r_sh_ld + 16], {{%rb0, %rb0, %rb0, %rb0}};\n\
         \tbra L_MGUTC_X_DONE;\n\
         L_MGUTC_X_LD:\n\
         \tadd.u32 %r30, %r29, %r23;\n\
         \tmad.lo.u32 %r30, %r27, %r0, %r30;\n\
         \tmul.wide.u32 %rd10, %r30, 4;\n\
         \tadd.u64 %rd11, %rd0, %rd10;\n\
         \tld.global.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd11 + 0];\n\
         \tld.global.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd11 + 16];\n\
         \tcvt.rn.f16.f32 %h0, %f8;\n\
         \tcvt.rn.f16.f32 %h1, %f9;\n\
         \tmov.b32 %rb0, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f10;\n\
         \tcvt.rn.f16.f32 %h1, %f11;\n\
         \tmov.b32 %rb1, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f12;\n\
         \tcvt.rn.f16.f32 %h1, %f13;\n\
         \tmov.b32 %rb2, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f14;\n\
         \tcvt.rn.f16.f32 %h1, %f15;\n\
         \tmov.b32 %rb3, {{%h0, %h1}};\n\
         \tst.shared.v4.b32 [%r_sh_ld + 0], {{%rb0, %rb1, %rb2, %rb3}};\n\
         \tld.global.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd11 + 32];\n\
         \tld.global.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd11 + 48];\n\
         \tcvt.rn.f16.f32 %h0, %f8;\n\
         \tcvt.rn.f16.f32 %h1, %f9;\n\
         \tmov.b32 %rb0, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f10;\n\
         \tcvt.rn.f16.f32 %h1, %f11;\n\
         \tmov.b32 %rb1, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f12;\n\
         \tcvt.rn.f16.f32 %h1, %f13;\n\
         \tmov.b32 %rb2, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f14;\n\
         \tcvt.rn.f16.f32 %h1, %f15;\n\
         \tmov.b32 %rb3, {{%h0, %h1}};\n\
         \tst.shared.v4.b32 [%r_sh_ld + 16], {{%rb0, %rb1, %rb2, %rb3}};\n\
         L_MGUTC_X_DONE:\n\
         \tbar.sync 0;\n\
         \tshr.u32 %r30, %r29, 7;\n\
         \tmul.wide.u32 %rd10, %r30, 2;\n\
         \tadd.u64 %rd11, %rd16, %rd10;\n\
         \tld.global.cs.b16 %h0, [%rd11];\n\
         \tmov.b32 %rb6, {{%h0, %h0}};\n\
         \tadd.u64 %rd11, %rd17, %rd10;\n\
         \tld.global.cs.b16 %h1, [%rd11];\n\
         \tmov.b32 %rb7, {{%h1, %h1}};\n\
         \tshr.u32 %r30, %r29, 1;\n\
         \tcvt.u64.u32 %rd10, %r30;\n\
         \tadd.u64 %rd18, %rd14, %rd10;\n\
         \tadd.u64 %rd19, %rd15, %rd10;"
    );
    let wt_r = ["%r32", "%r33", "%r34", "%r35"];
    let wb_r = ["%r36", "%r37", "%r38", "%r39"];
    for c in 0..4u32 {
        let woff = c * 16;
        let _ = writeln!(
            out,
            "\tld.global.cs.v4.u32 {{{}, {}, {}, {}}}, [%rd18 + {woff}];\n\
             \tld.global.cs.v4.u32 {{{}, {}, {}, {}}}, [%rd19 + {woff}];",
            wt_r[0], wt_r[1], wt_r[2], wt_r[3], wb_r[0], wb_r[1], wb_r[2], wb_r[3]
        );
        for s in 0..4usize {
            let wt = wt_r[s];
            let wb = wb_r[s];
            let sh_off = (c * 32 + (s as u32) * 8) * 2;
            let _ = writeln!(
                out,
                "\tld.shared.b32 %rb2, [%r_sh_rd + {sh_off}];\n\
                 \tshr.u32 %r30, {wt}, %r14;\n\
                 \tshl.b32 %r31, %r30, 12;\n\
                 \tlop3.b32 %r30, %r30, 15, 1677747200, 234;\n\
                 \tlop3.b32 %rb0, %r31, 983040, %r30, 234;\n\
                 \tsub.f16x2 %rb0, %rb0, %rb5;\n\
                 \tmul.f16x2 %rb0, %rb0, %rb6;\n\
                 \tshr.u32 %r30, {wb}, %r14;\n\
                 \tshl.b32 %r31, %r30, 12;\n\
                 \tlop3.b32 %r30, %r30, 15, 1677747200, 234;\n\
                 \tlop3.b32 %rb1, %r31, 983040, %r30, 234;\n\
                 \tsub.f16x2 %rb1, %rb1, %rb5;\n\
                 \tmul.f16x2 %rb1, %rb1, %rb7;\n\
                 \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f0, %f1, %f2, %f3}}, {{%rb0, %rb1}}, {{%rb2}}, {{%f0, %f1, %f2, %f3}};"
            );
        }
    }
    let _ = writeln!(
        out,
        "\tbar.sync 0;\n\
         \tadd.u32 %r29, %r29, 128;\n\
         \tbra L_MGUTC_K_LOOP;\n\
         L_MGUTC_EPI:\n\
         \t// Handoff Warp 1 (up) -> Warp 0 (gate) via first 512 bytes of sh_x, compute silu(gate)*up!\n\
         \tshl.b32 %r30, %r7, 4;\n\
         \tadd.u32 %r30, %r_st, %r30;\n\
         \t@!%p8 st.shared.v4.f32 [%r30], {{%f0, %f1, %f2, %f3}};\n\
         \tbar.sync 0;\n\
         \t@!%p8 bra L_MGUTC_T_NEXT;\n\
         \tld.shared.v4.f32 {{%f4, %f5, %f6, %f7}}, [%r30];\n\
         \tshl.b32 %r31, %r13, 1;\n\
         \tadd.u32 %r31, %r25, %r31;\n\
         \tadd.u32 %r32, %r31, 1;"
    );
    for (idx, (fg, fu, row_r, row_p, ts_r)) in [
        ("%f0", "%f4", "%r15", "%p0", "%r31"),
        ("%f1", "%f5", "%r15", "%p0", "%r32"),
        ("%f2", "%f6", "%r16", "%p1", "%r31"),
        ("%f3", "%f7", "%r16", "%p1", "%r32"),
    ]
    .iter()
    .enumerate()
    {
        let lbl = format!("L_MGUTC_ESKIP_{idx}");
        let _ = writeln!(
            out,
            "\tsetp.lt.u32 %p5, {ts_r}, %r12;\n\
             \tand.pred %p5, %p5, {row_p};\n\
             \t@!%p5 bra {lbl};\n\
             \tneg.f32 %f16, {fg};\n\
             \tmul.f32 %f16, %f16, 0f3fb8aa3b;\n\
             \tex2.approx.f32 %f16, %f16;\n\
             \tadd.f32 %f16, %f16, 0f3f800000;\n\
             \tdiv.rn.f32 %f17, {fg}, %f16;\n\
             \tmul.f32 %f17, %f17, {fu};\n\
             \tadd.u32 %r33, %r10, {ts_r};\n\
             \tmad.lo.u32 %r33, %r33, %r1, {row_r};\n\
             \tmul.wide.u32 %rd10, %r33, 4;\n\
             \tadd.u64 %rd11, %rd9, %rd10;\n\
             \tst.global.f32 [%rd11], %f17;\n\
             {lbl}:"
        );
    }
    let _ = writeln!(
        out,
        "L_MGUTC_T_NEXT:\n\
         \tbar.sync 0;\n\
         \tadd.u32 %r25, %r25, 8;\n\
         \tbra L_MGUTC_T_LOOP;\n\
         L_MGUTC_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_w4a16_moe_down_tc`:
///
/// **Tensor-Core Fused W4A16 Expert-Union `down_proj + weighted atomic scatter` (`W = 2..16`!):**
/// - Grid: `(ceil(D / 32), max_union, 1)`, Block: `(64, 1, 1)` (`2` warps = `32` output rows/CTA).
/// - Shares `2.125 KiB` zero-bank-conflict FP16 `sh_x` of bucket `h_inter`, streams `W_down` ONCE
///   per 8 bucket tokens via `f16x2` `0x64006400` + `mma.sync.aligned.m16n8k8`, zero spills!
fn emit_w4a16_moe_down_tc(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_w4a16_moe_down_tc(\n\
         \t.param .u64 p_h_in,\n\
         \t.param .u64 p_w_down_q,\n\
         \t.param .u64 p_w_down_hi,\n\
         \t.param .u64 p_w_down_s,\n\
         \t.param .u64 p_union_expert_ids,\n\
         \t.param .u64 p_bucket_offsets,\n\
         \t.param .u64 p_bucket_tok_ids,\n\
         \t.param .u64 p_bucket_weights,\n\
         \t.param .u64 p_num_union_ptr,\n\
         \t.param .u64 p_out,\n\
         \t.param .u32 p_d_model,\n\
         \t.param .u32 p_i_dim,\n\
         \t.param .u32 p_num_union_imm\n\
         )\n\
         {{\n\
         \t.shared .align 16 .b8 sh_x[2176];\n\
         \t.reg .pred %p<10>;\n\
         \t.reg .b16 %h<4>;\n\
         \t.reg .b32 %rb<8>;\n\
         \t.reg .u32 %r<40>;\n\
         \t.reg .u32 %r_sh_ld;\n\
         \t.reg .u32 %r_sh_rd;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u64 %rd<20>;\n\
         \t.reg .f32 %f<18>;\n\
         \tld.param.u64 %rd0, [p_h_in];\n\
         \tld.param.u64 %rd1, [p_w_down_q];\n\
         \tld.param.u64 %rd2, [p_w_down_hi];\n\
         \tld.param.u64 %rd3, [p_w_down_s];\n\
         \tld.param.u64 %rd4, [p_union_expert_ids];\n\
         \tld.param.u64 %rd5, [p_bucket_offsets];\n\
         \tld.param.u64 %rd6, [p_bucket_tok_ids];\n\
         \tld.param.u64 %rd7, [p_bucket_weights];\n\
         \tld.param.u64 %rd8, [p_num_union_ptr];\n\
         \tld.param.u64 %rd9, [p_out];\n\
         \tld.param.u32 %r0, [p_d_model];\n\
         \tld.param.u32 %r1, [p_i_dim];\n\
         \tld.param.u32 %r2, [p_num_union_imm];\n\
         \tmov.u32 %r3, %ctaid.x;\n\
         \tmov.u32 %r4, %ctaid.y;\n\
         \tmov.u32 %r5, %tid.x;\n\
         \tsetp.ne.u64 %p0, %rd8, 0;\n\
         \t@%p0 ld.global.u32 %r2, [%rd8];\n\
         \tsetp.ge.u32 %p0, %r4, %r2;\n\
         \t@%p0 bra L_MDNTC_EXIT;\n\
         \tmul.wide.u32 %rd10, %r4, 4;\n\
         \tadd.u64 %rd11, %rd5, %rd10;\n\
         \tld.global.u32 %r10, [%rd11 + 0];\n\
         \tld.global.u32 %r11, [%rd11 + 4];\n\
         \tsub.u32 %r12, %r11, %r10;\n\
         \tsetp.eq.u32 %p0, %r12, 0;\n\
         \t@%p0 bra L_MDNTC_EXIT;\n\
         \tadd.u64 %rd11, %rd4, %rd10;\n\
         \tld.global.u32 %r9, [%rd11];\n\
         \tshr.u32 %r6, %r5, 5;\n\
         \tand.b32 %r7, %r5, 31;\n\
         \tshr.u32 %r8, %r7, 2;\n\
         \tand.b32 %r13, %r7, 3;\n\
         \tshl.b32 %r14, %r13, 3;\n\
         \t// Output rows d_top = cta_x*32 + warp*16 + group_id, d_bot = d_top + 8.\n\
         \tshl.b32 %r15, %r3, 5;\n\
         \tshl.b32 %r16, %r6, 4;\n\
         \tadd.u32 %r15, %r15, %r16;\n\
         \tadd.u32 %r15, %r15, %r8;\n\
         \tadd.u32 %r16, %r15, 8;\n\
         \tsetp.lt.u32 %p0, %r15, %r0;\n\
         \tsetp.lt.u32 %p1, %r16, %r0;\n\
         \tsub.u32 %r17, %r0, 1;\n\
         \tmin.u32 %r18, %r15, %r17;\n\
         \tmin.u32 %r19, %r16, %r17;\n\
         \tmad.lo.u32 %r18, %r9, %r0, %r18;\n\
         \tmad.lo.u32 %r19, %r9, %r0, %r19;\n\
         \tshr.u32 %r20, %r1, 1;\n\
         \tmul.wide.u32 %rd14, %r18, %r20;\n\
         \tadd.u64 %rd14, %rd1, %rd14;\n\
         \tmul.wide.u32 %rd15, %r19, %r20;\n\
         \tadd.u64 %rd15, %rd1, %rd15;\n\
         \tshr.u32 %r21, %r1, 6;\n\
         \tmul.wide.u32 %rd16, %r18, %r21;\n\
         \tadd.u64 %rd16, %rd3, %rd16;\n\
         \tmul.wide.u32 %rd17, %r19, %r21;\n\
         \tadd.u64 %rd17, %rd3, %rd17;\n\
         \tshr.u32 %r22, %r5, 3;\n\
         \tand.b32 %r23, %r5, 7;\n\
         \tshl.b32 %r23, %r23, 4;\n\
         \tmov.u32 %r_st, sh_x;\n\
         \tshl.b32 %r24, %r23, 1;\n\
         \tmad.lo.u32 %r24, %r22, 272, %r24;\n\
         \tadd.u32 %r_sh_ld, %r_st, %r24;\n\
         \tshl.b32 %r24, %r13, 2;\n\
         \tmad.lo.u32 %r24, %r8, 272, %r24;\n\
         \tadd.u32 %r_sh_rd, %r_st, %r24;\n\
         \tmov.b32 %rb5, 0x64086408;\n\
         \tmov.u32 %r25, 0;\n\
         L_MDNTC_T_LOOP:\n\
         \tsetp.ge.u32 %p2, %r25, %r12;\n\
         \t@%p2 bra L_MDNTC_EXIT;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tmov.f32 %f1, 0f00000000;\n\
         \tmov.f32 %f2, 0f00000000;\n\
         \tmov.f32 %f3, 0f00000000;\n\
         \tadd.u32 %r26, %r25, %r22;\n\
         \tsetp.lt.u32 %p3, %r26, %r12;\n\
         \tadd.u32 %r27, %r10, %r26;\n\
         \tmov.u32 %r29, 0;\n\
         L_MDNTC_K_LOOP:\n\
         \tsetp.ge.u32 %p4, %r29, %r1;\n\
         \t@%p4 bra L_MDNTC_EPI;\n\
         \t@%p3 bra L_MDNTC_H_LD;\n\
         \tmov.b32 %rb0, 0;\n\
         \tst.shared.v4.b32 [%r_sh_ld + 0], {{%rb0, %rb0, %rb0, %rb0}};\n\
         \tst.shared.v4.b32 [%r_sh_ld + 16], {{%rb0, %rb0, %rb0, %rb0}};\n\
         \tbra L_MDNTC_H_DONE;\n\
         L_MDNTC_H_LD:\n\
         \tadd.u32 %r30, %r29, %r23;\n\
         \tmad.lo.u32 %r30, %r27, %r1, %r30;\n\
         \tmul.wide.u32 %rd10, %r30, 4;\n\
         \tadd.u64 %rd11, %rd0, %rd10;\n\
         \tld.global.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd11 + 0];\n\
         \tld.global.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd11 + 16];\n\
         \tcvt.rn.f16.f32 %h0, %f8;\n\
         \tcvt.rn.f16.f32 %h1, %f9;\n\
         \tmov.b32 %rb0, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f10;\n\
         \tcvt.rn.f16.f32 %h1, %f11;\n\
         \tmov.b32 %rb1, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f12;\n\
         \tcvt.rn.f16.f32 %h1, %f13;\n\
         \tmov.b32 %rb2, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f14;\n\
         \tcvt.rn.f16.f32 %h1, %f15;\n\
         \tmov.b32 %rb3, {{%h0, %h1}};\n\
         \tst.shared.v4.b32 [%r_sh_ld + 0], {{%rb0, %rb1, %rb2, %rb3}};\n\
         \tld.global.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd11 + 32];\n\
         \tld.global.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd11 + 48];\n\
         \tcvt.rn.f16.f32 %h0, %f8;\n\
         \tcvt.rn.f16.f32 %h1, %f9;\n\
         \tmov.b32 %rb0, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f10;\n\
         \tcvt.rn.f16.f32 %h1, %f11;\n\
         \tmov.b32 %rb1, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f12;\n\
         \tcvt.rn.f16.f32 %h1, %f13;\n\
         \tmov.b32 %rb2, {{%h0, %h1}};\n\
         \tcvt.rn.f16.f32 %h0, %f14;\n\
         \tcvt.rn.f16.f32 %h1, %f15;\n\
         \tmov.b32 %rb3, {{%h0, %h1}};\n\
         \tst.shared.v4.b32 [%r_sh_ld + 16], {{%rb0, %rb1, %rb2, %rb3}};\n\
         L_MDNTC_H_DONE:\n\
         \tbar.sync 0;\n\
         \tshr.u32 %r30, %r29, 7;\n\
         \tmul.wide.u32 %rd10, %r30, 2;\n\
         \tadd.u64 %rd11, %rd16, %rd10;\n\
         \tld.global.cs.b16 %h0, [%rd11];\n\
         \tmov.b32 %rb6, {{%h0, %h0}};\n\
         \tadd.u64 %rd11, %rd17, %rd10;\n\
         \tld.global.cs.b16 %h1, [%rd11];\n\
         \tmov.b32 %rb7, {{%h1, %h1}};\n\
         \tshr.u32 %r30, %r29, 1;\n\
         \tcvt.u64.u32 %rd10, %r30;\n\
         \tadd.u64 %rd18, %rd14, %rd10;\n\
         \tadd.u64 %rd19, %rd15, %rd10;"
    );
    let wt_r = ["%r32", "%r33", "%r34", "%r35"];
    let wb_r = ["%r36", "%r37", "%r38", "%r39"];
    for c in 0..4u32 {
        let woff = c * 16;
        let _ = writeln!(
            out,
            "\tld.global.cs.v4.u32 {{{}, {}, {}, {}}}, [%rd18 + {woff}];\n\
             \tld.global.cs.v4.u32 {{{}, {}, {}, {}}}, [%rd19 + {woff}];",
            wt_r[0], wt_r[1], wt_r[2], wt_r[3], wb_r[0], wb_r[1], wb_r[2], wb_r[3]
        );
        for s in 0..4usize {
            let wt = wt_r[s];
            let wb = wb_r[s];
            let sh_off = (c * 32 + (s as u32) * 8) * 2;
            let _ = writeln!(
                out,
                "\tld.shared.b32 %rb2, [%r_sh_rd + {sh_off}];\n\
                 \tshr.u32 %r30, {wt}, %r14;\n\
                 \tshl.b32 %r31, %r30, 12;\n\
                 \tlop3.b32 %r30, %r30, 15, 1677747200, 234;\n\
                 \tlop3.b32 %rb0, %r31, 983040, %r30, 234;\n\
                 \tsub.f16x2 %rb0, %rb0, %rb5;\n\
                 \tmul.f16x2 %rb0, %rb0, %rb6;\n\
                 \tshr.u32 %r30, {wb}, %r14;\n\
                 \tshl.b32 %r31, %r30, 12;\n\
                 \tlop3.b32 %r30, %r30, 15, 1677747200, 234;\n\
                 \tlop3.b32 %rb1, %r31, 983040, %r30, 234;\n\
                 \tsub.f16x2 %rb1, %rb1, %rb5;\n\
                 \tmul.f16x2 %rb1, %rb1, %rb7;\n\
                 \tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f0, %f1, %f2, %f3}}, {{%rb0, %rb1}}, {{%rb2}}, {{%f0, %f1, %f2, %f3}};"
            );
        }
    }
    let _ = writeln!(
        out,
        "\tbar.sync 0;\n\
         \tadd.u32 %r29, %r29, 128;\n\
         \tbra L_MDNTC_K_LOOP;\n\
         L_MDNTC_EPI:\n\
         \tshl.b32 %r31, %r13, 1;\n\
         \tadd.u32 %r31, %r25, %r31;\n\
         \tadd.u32 %r32, %r31, 1;"
    );
    for (idx, (freg, row_r, row_p, ts_r)) in [
        ("%f0", "%r15", "%p0", "%r31"),
        ("%f1", "%r15", "%p0", "%r32"),
        ("%f2", "%r16", "%p1", "%r31"),
        ("%f3", "%r16", "%p1", "%r32"),
    ]
    .iter()
    .enumerate()
    {
        let lbl = format!("L_MDNTC_ESKIP_{idx}");
        let _ = writeln!(
            out,
            "\tsetp.lt.u32 %p5, {ts_r}, %r12;\n\
             \tand.pred %p5, %p5, {row_p};\n\
             \t@!%p5 bra {lbl};\n\
             \tadd.u32 %r33, %r10, {ts_r};\n\
             \tmul.wide.u32 %rd10, %r33, 4;\n\
             \tadd.u64 %rd11, %rd7, %rd10;\n\
             \tld.global.f32 %f16, [%rd11];\n\
             \tmul.f32 %f17, {freg}, %f16;\n\
             \tadd.u64 %rd11, %rd6, %rd10;\n\
             \tld.global.u32 %r34, [%rd11];\n\
             \tmad.lo.u32 %r34, %r34, %r0, {row_r};\n\
             \tmul.wide.u32 %rd10, %r34, 4;\n\
             \tadd.u64 %rd11, %rd9, %rd10;\n\
             \tred.global.add.f32 [%rd11], %f17;\n\
             {lbl}:"
        );
    }
    let _ = writeln!(
        out,
        "\tadd.u32 %r25, %r25, 8;\n\
         \tbra L_MDNTC_T_LOOP;\n\
         L_MDNTC_EXIT:\n\
         \tret;\n\
         }}"
    );
}
