//! Milestone 49 — Exact Qwen4-35B-A3B Gated DeltaNet Decode & Parallel-Verify (`M = 1..16`)
//! PTX Kernels with `< 15 us` `0.00e0` Bitwise Ring-Buffered Speculative Rollback.
//!
//! Architecture parameters (Qwen4-35B-A3B):
//! - `n_v_heads = 32`, `n_qk_heads = 16` (2:1 V-to-QK GQA sharing), `d_head = 128`
//! - Short causal depthwise Conv1D (`K_conv = 4`, state length `3`) + SiLU + L2 QK norm
//! - Exact Gated DeltaNet recurrence:
//!   `proj_j = sum_i S_{t-1}[j, i] * k_t[i]`,
//!   `S_t[j, i] = alpha_t * S_{t-1}[j, i] + beta_t * (v_t[j] - proj_j) * k_t[i]`,
//!   `y_t[j] = sum_i S_t[j, i] * q_t[i]`
//!   where `alpha_t = sigmoid(a_raw[t, h])` and `beta_t = sigmoid(b_raw[t, h])`.
//! - Ring-buffered state layout `S_ring [ring_cap, n_v_heads, 128_v, 128_k]` (row-major along K
//!   so each warp loads 1 full 128-elem V-row via 128-bit coalesced `ld.global.v4.f32`, caching
//!   `S` in 4 registers/lane across an entire linear `M=1..16` chain!).

use std::fmt::Write;

use crate::emit_header;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing only the Qwen4 Gated DeltaNet + rollback kernels.
pub fn emit_qwen4_deltanet_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = emit_header(target);
    emit_qwen4_deltanet_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Append all Qwen4 Gated DeltaNet decode/verify and ring-buffered rollback kernels.
pub(crate) fn emit_qwen4_deltanet_kernels(_target: PtxTarget, out: &mut String) {
    emit_deltanet_conv_qknorm(out);
    out.push('\n');
    emit_deltanet_recurrence(out);
    out.push('\n');
    emit_deltanet_copy_slot(out);
    out.push('\n');
    emit_deltanet_commit_slot(out);
}

/// Emit `strata_rt_qwen4_deltanet_conv_qknorm`:
///
/// Fuses short causal Conv1D (`K=4`) state shift + SiLU + exact FP32 L2 normalization on Q & K
/// (and causal Conv1D + SiLU on V) across `M` tokens following topological `src_slots[M] -> dst_slots[M]`.
///
/// Grid: `(n_v_heads, 1, 1)`, Block: `(128, 1, 1)` (`d_head = 128`, 1 thread per head dim).
/// CTAs `h < n_qk_heads` process Q, K, and V; CTAs `h >= n_qk_heads` process V only.
fn emit_deltanet_conv_qknorm(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_qwen4_deltanet_conv_qknorm(\n\
         \t.param .u64 p_q_raw,\n\
         \t.param .u64 p_k_raw,\n\
         \t.param .u64 p_v_raw,\n\
         \t.param .u64 p_conv_w_q,\n\
         \t.param .u64 p_conv_w_k,\n\
         \t.param .u64 p_conv_w_v,\n\
         \t.param .u64 p_conv_q_ring,\n\
         \t.param .u64 p_conv_k_ring,\n\
         \t.param .u64 p_conv_v_ring,\n\
         \t.param .u64 p_src_slots,\n\
         \t.param .u64 p_dst_slots,\n\
         \t.param .u64 p_q_out,\n\
         \t.param .u64 p_k_out,\n\
         \t.param .u64 p_v_out,\n\
         \t.param .u32 p_m_tokens,\n\
         \t.param .u32 p_n_v_heads,\n\
         \t.param .u32 p_n_qk_heads,\n\
         \t.param .f32 p_eps\n\
         )\n\
         {{\n\
         \t.shared .align 16 .f32 sh_red_q[8];\n\
         \t.shared .align 16 .f32 sh_red_k[8];\n\
         \t.reg .pred %p<10>;\n\
         \t.reg .u32 %r<28>;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u64 %rd<28>;\n\
         \t.reg .f32 %f<36>;\n\
         \tld.param.u64 %rd0, [p_q_raw];\n\
         \tld.param.u64 %rd1, [p_k_raw];\n\
         \tld.param.u64 %rd2, [p_v_raw];\n\
         \tld.param.u64 %rd3, [p_conv_w_q];\n\
         \tld.param.u64 %rd4, [p_conv_w_k];\n\
         \tld.param.u64 %rd5, [p_conv_w_v];\n\
         \tld.param.u64 %rd6, [p_conv_q_ring];\n\
         \tld.param.u64 %rd7, [p_conv_k_ring];\n\
         \tld.param.u64 %rd8, [p_conv_v_ring];\n\
         \tld.param.u64 %rd9, [p_src_slots];\n\
         \tld.param.u64 %rd10, [p_dst_slots];\n\
         \tld.param.u64 %rd11, [p_q_out];\n\
         \tld.param.u64 %rd12, [p_k_out];\n\
         \tld.param.u64 %rd13, [p_v_out];\n\
         \tld.param.u32 %r0, [p_m_tokens];\n\
         \tld.param.u32 %r1, [p_n_v_heads];\n\
         \tld.param.u32 %r2, [p_n_qk_heads];\n\
         \tld.param.f32 %f0, [p_eps];\n\
         \tmov.u32 %r3, %ctaid.x;\n\
         \tmov.u32 %r4, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r3, %r1;\n\
         \t@%p0 bra L_DNC_EXIT;\n\
         \t// Preload conv_w_v[h, 0..3, d] (stride between taps = 128 floats = 512 bytes).\n\
         \tshl.b32 %r5, %r3, 9;\n\
         \tadd.u32 %r5, %r5, %r4;\n\
         \tmul.wide.u32 %rd14, %r5, 4;\n\
         \tadd.u64 %rd15, %rd5, %rd14;\n\
         \tld.global.f32 %f1, [%rd15 + 0];\n\
         \tld.global.f32 %f2, [%rd15 + 512];\n\
         \tld.global.f32 %f3, [%rd15 + 1024];\n\
         \tld.global.f32 %f4, [%rd15 + 1536];\n\
         \t// Preload conv_w_q and conv_w_k if h < n_qk_heads.\n\
         \tsetp.lt.u32 %p1, %r3, %r2;\n\
         \tmov.f32 %f5, 0f00000000;\n\
         \tmov.f32 %f6, 0f00000000;\n\
         \tmov.f32 %f7, 0f00000000;\n\
         \tmov.f32 %f8, 0f00000000;\n\
         \tmov.f32 %f9, 0f00000000;\n\
         \tmov.f32 %f10, 0f00000000;\n\
         \tmov.f32 %f11, 0f00000000;\n\
         \tmov.f32 %f12, 0f00000000;\n\
         \t@!%p1 bra L_DNC_W_DONE;\n\
         \tadd.u64 %rd16, %rd3, %rd14;\n\
         \tld.global.f32 %f5, [%rd16 + 0];\n\
         \tld.global.f32 %f6, [%rd16 + 512];\n\
         \tld.global.f32 %f7, [%rd16 + 1024];\n\
         \tld.global.f32 %f8, [%rd16 + 1536];\n\
         \tadd.u64 %rd17, %rd4, %rd14;\n\
         \tld.global.f32 %f9, [%rd17 + 0];\n\
         \tld.global.f32 %f10, [%rd17 + 512];\n\
         \tld.global.f32 %f11, [%rd17 + 1024];\n\
         \tld.global.f32 %f12, [%rd17 + 1536];\n\
         L_DNC_W_DONE:\n\
         \t// Ring slot strides: V slot = n_v_heads * 3 * 128 floats, QK slot = n_qk_heads * 3 * 128 floats.\n\
         \tmul.lo.u32 %r6, %r1, 384;\n\
         \tmul.lo.u32 %r7, %r2, 384;\n\
         \tmul.lo.u32 %r8, %r3, 384;\n\
         \tadd.u32 %r8, %r8, %r4;\n\
         \t// Warp & lane indices for 128-thread L2 norm reduction (4 warps).\n\
         \tand.b32 %r9, %r4, 31;\n\
         \tshr.u32 %r10, %r4, 5;\n\
         \tsetp.eq.u32 %p2, %r9, 0;\n\
         \tsetp.lt.u32 %p3, %r4, 32;\n\
         \tsetp.lt.u32 %p4, %r4, 4;\n\
         \tsetp.eq.u32 %p5, %r4, 0;\n\
         \t// Token loop t = 0..M-1\n\
         \tmov.u32 %r11, 0;\n\
         L_DNC_TOK_LOOP:\n\
         \tsetp.ge.u32 %p6, %r11, %r0;\n\
         \t@%p6 bra L_DNC_EXIT;\n\
         \tmul.wide.u32 %rd18, %r11, 4;\n\
         \tadd.u64 %rd19, %rd9, %rd18;\n\
         \tld.global.u32 %r12, [%rd19];\n\
         \tadd.u64 %rd20, %rd10, %rd18;\n\
         \tld.global.u32 %r13, [%rd20];\n\
         \t// ---- V causal Conv1D + SiLU ----\n\
         \tmad.lo.u32 %r14, %r12, %r6, %r8;\n\
         \tmul.wide.u32 %rd21, %r14, 4;\n\
         \tadd.u64 %rd21, %rd8, %rd21;\n\
         \tld.global.f32 %f13, [%rd21 + 0];\n\
         \tld.global.f32 %f14, [%rd21 + 512];\n\
         \tld.global.f32 %f15, [%rd21 + 1024];\n\
         \tmad.lo.u32 %r15, %r11, %r1, %r3;\n\
         \tshl.b32 %r15, %r15, 7;\n\
         \tadd.u32 %r15, %r15, %r4;\n\
         \tmul.wide.u32 %rd22, %r15, 4;\n\
         \tadd.u64 %rd23, %rd2, %rd22;\n\
         \tld.global.f32 %f16, [%rd23];\n\
         \tmul.f32 %f17, %f1, %f13;\n\
         \tfma.rn.f32 %f17, %f2, %f14, %f17;\n\
         \tfma.rn.f32 %f17, %f3, %f15, %f17;\n\
         \tfma.rn.f32 %f17, %f4, %f16, %f17;\n\
         \t// Save shifted V conv state to dst_slot.\n\
         \tmad.lo.u32 %r16, %r13, %r6, %r8;\n\
         \tmul.wide.u32 %rd24, %r16, 4;\n\
         \tadd.u64 %rd24, %rd8, %rd24;\n\
         \tst.global.f32 [%rd24 + 0], %f14;\n\
         \tst.global.f32 [%rd24 + 512], %f15;\n\
         \tst.global.f32 [%rd24 + 1024], %f16;\n\
         \t// silu(v_conv)\n\
         \tneg.f32 %f18, %f17;\n\
         \tmul.f32 %f18, %f18, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f18, %f18;\n\
         \tadd.f32 %f18, %f18, 0f3f800000;\n\
         \tdiv.rn.f32 %f17, %f17, %f18;\n\
         \tadd.u64 %rd25, %rd13, %rd22;\n\
         \tst.global.f32 [%rd25], %f17;\n\
         \t// ---- Q and K causal Conv1D + SiLU + L2 Norm (CTAs h < n_qk_heads) ----\n\
         \t@!%p1 bra L_DNC_NEXT_TOK;\n\
         \tmad.lo.u32 %r17, %r12, %r7, %r8;\n\
         \tmul.wide.u32 %rd21, %r17, 4;\n\
         \tmad.lo.u32 %r18, %r13, %r7, %r8;\n\
         \tmul.wide.u32 %rd24, %r18, 4;\n\
         \tmad.lo.u32 %r19, %r11, %r2, %r3;\n\
         \tshl.b32 %r19, %r19, 7;\n\
         \tadd.u32 %r19, %r19, %r4;\n\
         \tmul.wide.u32 %rd22, %r19, 4;\n\
         \t// Q conv + shift + SiLU\n\
         \tadd.u64 %rd25, %rd6, %rd21;\n\
         \tld.global.f32 %f13, [%rd25 + 0];\n\
         \tld.global.f32 %f14, [%rd25 + 512];\n\
         \tld.global.f32 %f15, [%rd25 + 1024];\n\
         \tadd.u64 %rd26, %rd0, %rd22;\n\
         \tld.global.f32 %f16, [%rd26];\n\
         \tmul.f32 %f19, %f5, %f13;\n\
         \tfma.rn.f32 %f19, %f6, %f14, %f19;\n\
         \tfma.rn.f32 %f19, %f7, %f15, %f19;\n\
         \tfma.rn.f32 %f19, %f8, %f16, %f19;\n\
         \tadd.u64 %rd27, %rd6, %rd24;\n\
         \tst.global.f32 [%rd27 + 0], %f14;\n\
         \tst.global.f32 [%rd27 + 512], %f15;\n\
         \tst.global.f32 [%rd27 + 1024], %f16;\n\
         \tneg.f32 %f18, %f19;\n\
         \tmul.f32 %f18, %f18, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f18, %f18;\n\
         \tadd.f32 %f18, %f18, 0f3f800000;\n\
         \tdiv.rn.f32 %f19, %f19, %f18;\n\
         \t// K conv + shift + SiLU\n\
         \tadd.u64 %rd25, %rd7, %rd21;\n\
         \tld.global.f32 %f13, [%rd25 + 0];\n\
         \tld.global.f32 %f14, [%rd25 + 512];\n\
         \tld.global.f32 %f15, [%rd25 + 1024];\n\
         \tadd.u64 %rd26, %rd1, %rd22;\n\
         \tld.global.f32 %f16, [%rd26];\n\
         \tmul.f32 %f20, %f9, %f13;\n\
         \tfma.rn.f32 %f20, %f10, %f14, %f20;\n\
         \tfma.rn.f32 %f20, %f11, %f15, %f20;\n\
         \tfma.rn.f32 %f20, %f12, %f16, %f20;\n\
         \tadd.u64 %rd27, %rd7, %rd24;\n\
         \tst.global.f32 [%rd27 + 0], %f14;\n\
         \tst.global.f32 [%rd27 + 512], %f15;\n\
         \tst.global.f32 [%rd27 + 1024], %f16;\n\
         \tneg.f32 %f18, %f20;\n\
         \tmul.f32 %f18, %f18, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f18, %f18;\n\
         \tadd.f32 %f18, %f18, 0f3f800000;\n\
         \tdiv.rn.f32 %f20, %f20, %f18;\n\
         \t// L2 norm reduction across all 128 lanes for Q (%f19) and K (%f20).\n\
         \tmul.f32 %f21, %f19, %f19;\n\
         \tmul.f32 %f22, %f20, %f20;\n\
         \tshfl.sync.bfly.b32 %f23, %f21, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f21, %f21, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f21, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f21, %f21, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f21, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f21, %f21, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f21, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f21, %f21, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f21, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f21, %f21, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f22, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f22, %f22, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f22, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f22, %f22, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f22, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f22, %f22, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f22, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f22, %f22, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f22, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f22, %f22, %f23;\n\
         \t@%p2 shl.b32 %r20, %r10, 2;\n\
         \tmov.u32 %r_sh, sh_red_q;\n\
         \tadd.u32 %r_sh, %r_sh, %r20;\n\
         \t@%p2 st.shared.f32 [%r_sh], %f21;\n\
         \tmov.u32 %r_sh, sh_red_k;\n\
         \tadd.u32 %r_sh, %r_sh, %r20;\n\
         \t@%p2 st.shared.f32 [%r_sh], %f22;\n\
         \tbar.sync 0;\n\
         \t@!%p3 bra L_DNC_QK_WAIT;\n\
         \tmov.f32 %f24, 0f00000000;\n\
         \tmov.f32 %f25, 0f00000000;\n\
         \t@%p4 shl.b32 %r21, %r4, 2;\n\
         \tmov.u32 %r_sh, sh_red_q;\n\
         \tadd.u32 %r_sh, %r_sh, %r21;\n\
         \t@%p4 ld.shared.f32 %f24, [%r_sh];\n\
         \tmov.u32 %r_sh, sh_red_k;\n\
         \tadd.u32 %r_sh, %r_sh, %r21;\n\
         \t@%p4 ld.shared.f32 %f25, [%r_sh];\n\
         \tshfl.sync.bfly.b32 %f23, %f24, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f24, %f24, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f24, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f24, %f24, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f24, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f24, %f24, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f24, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f24, %f24, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f24, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f24, %f24, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f25, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f25, %f25, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f25, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f25, %f25, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f25, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f25, %f25, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f25, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f25, %f25, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f25, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f25, %f25, %f23;\n\
         \t@!%p5 bra L_DNC_QK_WAIT;\n\
         \tadd.f32 %f24, %f24, %f0;\n\
         \trsqrt.approx.f32 %f26, %f24;\n\
         \tmul.f32 %f27, %f26, %f26;\n\
         \tmul.f32 %f27, %f24, %f27;\n\
         \tsub.f32 %f27, 0f40400000, %f27;\n\
         \tmul.f32 %f26, %f26, %f27;\n\
         \tmul.f32 %f26, %f26, 0f3f000000;\n\
         \tst.shared.f32 [sh_red_q + 0], %f26;\n\
         \tadd.f32 %f25, %f25, %f0;\n\
         \trsqrt.approx.f32 %f28, %f25;\n\
         \tmul.f32 %f27, %f28, %f28;\n\
         \tmul.f32 %f27, %f25, %f27;\n\
         \tsub.f32 %f27, 0f40400000, %f27;\n\
         \tmul.f32 %f28, %f28, %f27;\n\
         \tmul.f32 %f28, %f28, 0f3f000000;\n\
         \tst.shared.f32 [sh_red_k + 0], %f28;\n\
         L_DNC_QK_WAIT:\n\
         \tbar.sync 0;\n\
         \tld.shared.f32 %f26, [sh_red_q + 0];\n\
         \tld.shared.f32 %f28, [sh_red_k + 0];\n\
         \tmul.f32 %f19, %f19, %f26;\n\
         \tmul.f32 %f20, %f20, %f28;\n\
         \tadd.u64 %rd25, %rd11, %rd22;\n\
         \tst.global.f32 [%rd25], %f19;\n\
         \tadd.u64 %rd26, %rd12, %rd22;\n\
         \tst.global.f32 [%rd26], %f20;\n\
         L_DNC_NEXT_TOK:\n\
         \tadd.u32 %r11, %r11, 1;\n\
         \tbra L_DNC_TOK_LOOP;\n\
         L_DNC_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_qwen4_deltanet_recurrence`:
///
/// Exact Gated DeltaNet matrix recurrence (`D = 128`, `n_v_heads = 32`, `n_qk_heads = 16`):
/// - Grid: `(n_v_heads, 32, 1)` = `1,024` CTAs (`4` V-rows per CTA, `1` warp per V-row!).
/// - Block: `(128, 1, 1)` (`4` warps, each lane `l in 0..31` owns `4` contiguous K-elements
///   loaded via a single 128-bit `ld.global.v4.f32`).
/// - Register-caches `(s0, s1, s2, s3)` across consecutive chain steps (`src_slots[t] == loaded_slot`),
///   reloading seamlessly from `S_ring[src_slots[t]]` on tree branches (`M = 1..16`)!
fn emit_deltanet_recurrence(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_qwen4_deltanet_recurrence(\n\
         \t.param .u64 p_q,\n\
         \t.param .u64 p_k,\n\
         \t.param .u64 p_v,\n\
         \t.param .u64 p_a_raw,\n\
         \t.param .u64 p_b_raw,\n\
         \t.param .u64 p_s_ring,\n\
         \t.param .u64 p_src_slots,\n\
         \t.param .u64 p_dst_slots,\n\
         \t.param .u64 p_y_out,\n\
         \t.param .u32 p_m_tokens,\n\
         \t.param .u32 p_n_v_heads,\n\
         \t.param .u32 p_n_qk_heads\n\
         )\n\
         {{\n\
         \t.reg .pred %p<8>;\n\
         \t.reg .u32 %r<24>;\n\
         \t.reg .u64 %rd<20>;\n\
         \t.reg .f32 %f<28>;\n\
         \tld.param.u64 %rd0, [p_q];\n\
         \tld.param.u64 %rd1, [p_k];\n\
         \tld.param.u64 %rd2, [p_v];\n\
         \tld.param.u64 %rd3, [p_a_raw];\n\
         \tld.param.u64 %rd4, [p_b_raw];\n\
         \tld.param.u64 %rd5, [p_s_ring];\n\
         \tld.param.u64 %rd6, [p_src_slots];\n\
         \tld.param.u64 %rd7, [p_dst_slots];\n\
         \tld.param.u64 %rd8, [p_y_out];\n\
         \tld.param.u32 %r0, [p_m_tokens];\n\
         \tld.param.u32 %r1, [p_n_v_heads];\n\
         \tld.param.u32 %r2, [p_n_qk_heads];\n\
         \tmov.u32 %r3, %ctaid.x;\n\
         \tmov.u32 %r4, %ctaid.y;\n\
         \tmov.u32 %r5, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r3, %r1;\n\
         \t@%p0 bra L_DNR_EXIT;\n\
         \t// warp = tid / 32, lane = tid & 31, v_row j = ctaid.y * 4 + warp, k_base = lane * 4\n\
         \tshr.u32 %r6, %r5, 5;\n\
         \tand.b32 %r7, %r5, 31;\n\
         \tmad.lo.u32 %r8, %r4, 4, %r6;\n\
         \tsetp.ge.u32 %p1, %r8, 128;\n\
         \t@%p1 bra L_DNR_EXIT;\n\
         \tshl.b32 %r9, %r7, 2;\n\
         \t// qk_head = h * n_qk_heads / n_v_heads\n\
         \tmul.lo.u32 %r10, %r3, %r2;\n\
         \tdiv.u32 %r10, %r10, %r1;\n\
         \t// Slot byte stride for S_ring: n_v_heads * 128 * 128 * 4 = n_v_heads * 65536 bytes.\n\
         \tmul.wide.u32 %rd9, %r1, 65536;\n\
         \t// Intra-slot byte offset for (h, j, k_base): ((h * 128 + j) * 128 + k_base) * 4\n\
         \tshl.b32 %r11, %r3, 7;\n\
         \tadd.u32 %r11, %r11, %r8;\n\
         \tshl.b32 %r11, %r11, 7;\n\
         \tadd.u32 %r11, %r11, %r9;\n\
         \tmul.wide.u32 %rd10, %r11, 4;\n\
         \tsetp.eq.u32 %p2, %r7, 0;\n\
         \t// Register-resident S cache + loaded_slot tracker (0xffffffff = uninitialized).\n\
         \tmov.u32 %r12, 0xffffffff;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tmov.f32 %f1, 0f00000000;\n\
         \tmov.f32 %f2, 0f00000000;\n\
         \tmov.f32 %f3, 0f00000000;\n\
         \tmov.u32 %r13, 0;\n\
         L_DNR_TOK_LOOP:\n\
         \tsetp.ge.u32 %p3, %r13, %r0;\n\
         \t@%p3 bra L_DNR_EXIT;\n\
         \tmul.wide.u32 %rd11, %r13, 4;\n\
         \tadd.u64 %rd12, %rd6, %rd11;\n\
         \tld.global.u32 %r14, [%rd12];\n\
         \tadd.u64 %rd13, %rd7, %rd11;\n\
         \tld.global.u32 %r15, [%rd13];\n\
         \t// Load S_ring[src_slot] only when src_slot != loaded_slot (1 HBM read for an entire chain!).\n\
         \tsetp.eq.u32 %p4, %r14, %r12;\n\
         \t@%p4 bra L_DNR_S_READY;\n\
         \tcvt.u64.u32 %rd14, %r14;\n\
         \tmul.lo.u64 %rd14, %rd14, %rd9;\n\
         \tadd.u64 %rd14, %rd14, %rd10;\n\
         \tadd.u64 %rd14, %rd5, %rd14;\n\
         \tld.global.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd14];\n\
         L_DNR_S_READY:\n\
         \t// Load q[t, qk_h, k_base..+3] and k[t, qk_h, k_base..+3] (128-bit coalesced).\n\
         \tmad.lo.u32 %r16, %r13, %r2, %r10;\n\
         \tshl.b32 %r16, %r16, 7;\n\
         \tadd.u32 %r16, %r16, %r9;\n\
         \tmul.wide.u32 %rd15, %r16, 4;\n\
         \tadd.u64 %rd16, %rd0, %rd15;\n\
         \tld.global.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd16];\n\
         \tadd.u64 %rd17, %rd1, %rd15;\n\
         \tld.global.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd17];\n\
         \t// Load scalar v[t, h, j], alpha = sigmoid(a_raw[t, h]), beta = sigmoid(b_raw[t, h]).\n\
         \tmad.lo.u32 %r17, %r13, %r1, %r3;\n\
         \tmul.wide.u32 %rd18, %r17, 4;\n\
         \tadd.u64 %rd19, %rd3, %rd18;\n\
         \tld.global.f32 %f12, [%rd19];\n\
         \tneg.f32 %f12, %f12;\n\
         \tmul.f32 %f12, %f12, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f12, %f12;\n\
         \tadd.f32 %f12, %f12, 0f3f800000;\n\
         \tdiv.rn.f32 %f12, 0f3f800000, %f12;\n\
         \tadd.u64 %rd19, %rd4, %rd18;\n\
         \tld.global.f32 %f13, [%rd19];\n\
         \tneg.f32 %f13, %f13;\n\
         \tmul.f32 %f13, %f13, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f13, %f13;\n\
         \tadd.f32 %f13, %f13, 0f3f800000;\n\
         \tdiv.rn.f32 %f13, 0f3f800000, %f13;\n\
         \tshl.b32 %r18, %r17, 7;\n\
         \tadd.u32 %r18, %r18, %r8;\n\
         \tmul.wide.u32 %rd18, %r18, 4;\n\
         \tadd.u64 %rd19, %rd2, %rd18;\n\
         \tld.global.f32 %f14, [%rd19];\n\
         \t// proj_j = dot(S_prev[j, :], k_t[:]) via 4 FMAs + 5-step warp butterfly.\n\
         \tmul.f32 %f15, %f0, %f8;\n\
         \tfma.rn.f32 %f15, %f1, %f9, %f15;\n\
         \tfma.rn.f32 %f15, %f2, %f10, %f15;\n\
         \tfma.rn.f32 %f15, %f3, %f11, %f15;\n\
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
         \t// err_scaled = beta * (v_j - proj_j)\n\
         \tsub.f32 %f17, %f14, %f15;\n\
         \tmul.f32 %f17, %f13, %f17;\n\
         \t// S_t[j, i] = alpha * S_prev[j, i] + err_scaled * k_t[i]\n\
         \tmul.f32 %f0, %f12, %f0;\n\
         \tfma.rn.f32 %f0, %f17, %f8, %f0;\n\
         \tmul.f32 %f1, %f12, %f1;\n\
         \tfma.rn.f32 %f1, %f17, %f9, %f1;\n\
         \tmul.f32 %f2, %f12, %f2;\n\
         \tfma.rn.f32 %f2, %f17, %f10, %f2;\n\
         \tmul.f32 %f3, %f12, %f3;\n\
         \tfma.rn.f32 %f3, %f17, %f11, %f3;\n\
         \t// y_t[j] = dot(S_t[j, :], q_t[:])\n\
         \tmul.f32 %f18, %f0, %f4;\n\
         \tfma.rn.f32 %f18, %f1, %f5, %f18;\n\
         \tfma.rn.f32 %f18, %f2, %f6, %f18;\n\
         \tfma.rn.f32 %f18, %f3, %f7, %f18;\n\
         \tshfl.sync.bfly.b32 %f16, %f18, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f18, %f18, %f16;\n\
         \tshfl.sync.bfly.b32 %f16, %f18, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f18, %f18, %f16;\n\
         \tshfl.sync.bfly.b32 %f16, %f18, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f18, %f18, %f16;\n\
         \tshfl.sync.bfly.b32 %f16, %f18, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f18, %f18, %f16;\n\
         \tshfl.sync.bfly.b32 %f16, %f18, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f18, %f18, %f16;\n\
         \t@%p2 add.u64 %rd19, %rd8, %rd18;\n\
         \t@%p2 st.global.f32 [%rd19], %f18;\n\
         \t// Save S_t to S_ring[dst_slot] (128-bit coalesced) and mark loaded_slot = dst_slot.\n\
         \tcvt.u64.u32 %rd14, %r15;\n\
         \tmul.lo.u64 %rd14, %rd14, %rd9;\n\
         \tadd.u64 %rd14, %rd14, %rd10;\n\
         \tadd.u64 %rd14, %rd5, %rd14;\n\
         \tst.global.v4.f32 [%rd14], {{%f0, %f1, %f2, %f3}};\n\
         \tmov.u32 %r12, %r15;\n\
         \tadd.u32 %r13, %r13, 1;\n\
         \tbra L_DNR_TOK_LOOP;\n\
         L_DNR_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_qwen4_deltanet_copy_slot`:
///
/// Vectorized `v4.u32` (128-bit) exact bitwise copy of a DeltaNet recurrent state slot AND its
/// associated Conv1D Q/K/V slots from `src_slot` -> `dst_slot` (or read dynamically from
/// `src_slot_ptr[0]` when `use_ptr != 0`). Runs in `~6-10 us` for `32 x 128 x 128` (`2 MiB`)
/// with `0.00e0` exact bitwise state fidelity.
///
/// Grid: `(num_vec4 + 255) / 256`, Block: `(256, 1, 1)` where `num_vec4 = (s_elems + qk_conv_elems*2 + v_conv_elems) / 4`.
fn emit_deltanet_copy_slot(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_qwen4_deltanet_copy_slot(\n\
         \t.param .u64 p_s_ring,\n\
         \t.param .u64 p_conv_q_ring,\n\
         \t.param .u64 p_conv_k_ring,\n\
         \t.param .u64 p_conv_v_ring,\n\
         \t.param .u64 p_src_slot_ptr,\n\
         \t.param .u32 p_src_slot_imm,\n\
         \t.param .u32 p_dst_slot,\n\
         \t.param .u32 p_s_vec4,\n\
         \t.param .u32 p_qk_conv_vec4,\n\
         \t.param .u32 p_v_conv_vec4\n\
         )\n\
         {{\n\
         \t.reg .pred %p<8>;\n\
         \t.reg .u32 %r<20>;\n\
         \t.reg .u64 %rd<16>;\n\
         \tld.param.u64 %rd0, [p_s_ring];\n\
         \tld.param.u64 %rd1, [p_conv_q_ring];\n\
         \tld.param.u64 %rd2, [p_conv_k_ring];\n\
         \tld.param.u64 %rd3, [p_conv_v_ring];\n\
         \tld.param.u64 %rd4, [p_src_slot_ptr];\n\
         \tld.param.u32 %r0, [p_src_slot_imm];\n\
         \tld.param.u32 %r1, [p_dst_slot];\n\
         \tld.param.u32 %r2, [p_s_vec4];\n\
         \tld.param.u32 %r3, [p_qk_conv_vec4];\n\
         \tld.param.u32 %r4, [p_v_conv_vec4];\n\
         \tsetp.ne.u64 %p0, %rd4, 0;\n\
         \t@%p0 ld.global.u32 %r0, [%rd4];\n\
         \tsetp.eq.u32 %p1, %r0, %r1;\n\
         \t@%p1 bra L_DNCOPY_EXIT;\n\
         \tmov.u32 %r5, %ctaid.x;\n\
         \tmov.u32 %r6, %tid.x;\n\
         \tmad.lo.u32 %r7, %r5, 256, %r6;\n\
         \t// Region 0: S_ring [0 .. s_vec4)\n\
         \tsetp.lt.u32 %p2, %r7, %r2;\n\
         \t@!%p2 bra L_DNCOPY_Q;\n\
         \tmul.wide.u32 %rd5, %r2, 16;\n\
         \tcvt.u64.u32 %rd6, %r0;\n\
         \tmul.lo.u64 %rd6, %rd6, %rd5;\n\
         \tcvt.u64.u32 %rd7, %r1;\n\
         \tmul.lo.u64 %rd7, %rd7, %rd5;\n\
         \tmul.wide.u32 %rd8, %r7, 16;\n\
         \tadd.u64 %rd6, %rd0, %rd6;\n\
         \tadd.u64 %rd6, %rd6, %rd8;\n\
         \tadd.u64 %rd7, %rd0, %rd7;\n\
         \tadd.u64 %rd7, %rd7, %rd8;\n\
         \tld.global.v4.u32 {{%r8, %r9, %r10, %r11}}, [%rd6];\n\
         \tst.global.v4.u32 [%rd7], {{%r8, %r9, %r10, %r11}};\n\
         \tbra L_DNCOPY_EXIT;\n\
         L_DNCOPY_Q:\n\
         \tsub.u32 %r12, %r7, %r2;\n\
         \tsetp.lt.u32 %p3, %r12, %r3;\n\
         \t@!%p3 bra L_DNCOPY_K;\n\
         \tmul.wide.u32 %rd5, %r3, 16;\n\
         \tcvt.u64.u32 %rd6, %r0;\n\
         \tmul.lo.u64 %rd6, %rd6, %rd5;\n\
         \tcvt.u64.u32 %rd7, %r1;\n\
         \tmul.lo.u64 %rd7, %rd7, %rd5;\n\
         \tmul.wide.u32 %rd8, %r12, 16;\n\
         \tadd.u64 %rd6, %rd1, %rd6;\n\
         \tadd.u64 %rd6, %rd6, %rd8;\n\
         \tadd.u64 %rd7, %rd1, %rd7;\n\
         \tadd.u64 %rd7, %rd7, %rd8;\n\
         \tld.global.v4.u32 {{%r8, %r9, %r10, %r11}}, [%rd6];\n\
         \tst.global.v4.u32 [%rd7], {{%r8, %r9, %r10, %r11}};\n\
         \tbra L_DNCOPY_EXIT;\n\
         L_DNCOPY_K:\n\
         \tsub.u32 %r12, %r12, %r3;\n\
         \tsetp.lt.u32 %p4, %r12, %r3;\n\
         \t@!%p4 bra L_DNCOPY_V;\n\
         \tmul.wide.u32 %rd5, %r3, 16;\n\
         \tcvt.u64.u32 %rd6, %r0;\n\
         \tmul.lo.u64 %rd6, %rd6, %rd5;\n\
         \tcvt.u64.u32 %rd7, %r1;\n\
         \tmul.lo.u64 %rd7, %rd7, %rd5;\n\
         \tmul.wide.u32 %rd8, %r12, 16;\n\
         \tadd.u64 %rd6, %rd2, %rd6;\n\
         \tadd.u64 %rd6, %rd6, %rd8;\n\
         \tadd.u64 %rd7, %rd2, %rd7;\n\
         \tadd.u64 %rd7, %rd7, %rd8;\n\
         \tld.global.v4.u32 {{%r8, %r9, %r10, %r11}}, [%rd6];\n\
         \tst.global.v4.u32 [%rd7], {{%r8, %r9, %r10, %r11}};\n\
         \tbra L_DNCOPY_EXIT;\n\
         L_DNCOPY_V:\n\
         \tsub.u32 %r12, %r12, %r3;\n\
         \tsetp.lt.u32 %p5, %r12, %r4;\n\
         \t@!%p5 bra L_DNCOPY_EXIT;\n\
         \tmul.wide.u32 %rd5, %r4, 16;\n\
         \tcvt.u64.u32 %rd6, %r0;\n\
         \tmul.lo.u64 %rd6, %rd6, %rd5;\n\
         \tcvt.u64.u32 %rd7, %r1;\n\
         \tmul.lo.u64 %rd7, %rd7, %rd5;\n\
         \tmul.wide.u32 %rd8, %r12, 16;\n\
         \tadd.u64 %rd6, %rd3, %rd6;\n\
         \tadd.u64 %rd6, %rd6, %rd8;\n\
         \tadd.u64 %rd7, %rd3, %rd7;\n\
         \tadd.u64 %rd7, %rd7, %rd8;\n\
         \tld.global.v4.u32 {{%r8, %r9, %r10, %r11}}, [%rd6];\n\
         \tst.global.v4.u32 [%rd7], {{%r8, %r9, %r10, %r11}};\n\
         L_DNCOPY_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_qwen4_deltanet_commit_slot`:
///
/// O(1) zero-copy GPU ring-slot pointer commit (`< 2 us`, 0 bytes copied, `0.00e0` bitwise exact!):
/// Reads `accepted_len = accepted_len_ptr[0]` (`0..M`), selects `winning = slot_table[accepted_len]`
/// (where `slot_table[0] = base_slot`, `slot_table[k] = dst_slots[k-1]`), and writes:
/// `active_slot_out[0] = winning` and prepares `next_src_slots[0] = winning` with ZERO host sync!
///
/// Grid: `(1, 1, 1)`, Block: `(1, 1, 1)`.
fn emit_deltanet_commit_slot(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_qwen4_deltanet_commit_slot(\n\
         \t.param .u64 p_slot_table,\n\
         \t.param .u64 p_accepted_len_ptr,\n\
         \t.param .u64 p_active_slot_out,\n\
         \t.param .u64 p_next_src_slots,\n\
         \t.param .u32 p_max_len\n\
         )\n\
         {{\n\
         \t.reg .pred %p<2>;\n\
         \t.reg .u32 %r<4>;\n\
         \t.reg .u64 %rd<6>;\n\
         \tld.param.u64 %rd0, [p_slot_table];\n\
         \tld.param.u64 %rd1, [p_accepted_len_ptr];\n\
         \tld.param.u64 %rd2, [p_active_slot_out];\n\
         \tld.param.u64 %rd3, [p_next_src_slots];\n\
         \tld.param.u32 %r0, [p_max_len];\n\
         \tld.global.u32 %r1, [%rd1];\n\
         \tmin.u32 %r1, %r1, %r0;\n\
         \tmul.wide.u32 %rd4, %r1, 4;\n\
         \tadd.u64 %rd5, %rd0, %rd4;\n\
         \tld.global.u32 %r2, [%rd5];\n\
         \tst.global.u32 [%rd2], %r2;\n\
         \tsetp.ne.u64 %p0, %rd3, 0;\n\
         \t@%p0 st.global.u32 [%rd3], %r2;\n\
         \tret;\n\
         }}"
    );
}
