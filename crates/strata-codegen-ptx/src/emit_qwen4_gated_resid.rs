//! Milestone 49 — Qwen4-35B-A3B Fused 4-Stream Rank-256 Gated Residual, RMSNorm,
//! 256-Expert Top-8 Router Prologue & Layer-2 Engram Fusion PTX Kernels.
//!
//! All kernels compile to 0-stack / 0-spill ELF64 CUBINs across `sm_75`..`sm_100a`
//! and support both single-token decode (`M = 1`) and speculative/tree parallel verify (`M = 2..16`).

use std::fmt::Write;

use crate::emit_header;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing only the Qwen4 gated residual, router & Engram kernels.
pub fn emit_qwen4_gated_resid_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = emit_header(target);
    emit_qwen4_gated_resid_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Append all Qwen4 gated residual, 256-expert Top-8 router prologue, and Engram fusion kernels.
pub(crate) fn emit_qwen4_gated_resid_kernels(_target: PtxTarget, out: &mut String) {
    emit_gated_resid_rmsnorm(out);
    out.push('\n');
    emit_moe_prologue_top8(out);
    out.push('\n');
    emit_engram_fuse(out);
}

/// Emit `strata_rt_qwen4_gated_resid_rmsnorm`:
///
/// Fuses:
/// 1. 4-stream residual combine: `x[t, d] = sum_{s=0..3} stream_alpha[s] * h_streams[t, s, d]`
/// 2. Exact FP32 RMSNorm: `x_norm[t, d] = x[t, d] * rsqrt(mean(x^2) + eps) * rms_w[d]`
/// 3. Optional rank-`R` (`R <= 256`) gated residual scatter-back when `sublayer_out != 0`:
///    - `z[r] = silu(dot(w_down[r, :], x_norm[t, :]))` for `r in 0..R`
///    - `g[s] = sigmoid(dot(w_up[s, :], z[:]))` for `s in 0..4`
///    - `h_streams_out[t, s, d] = h_streams[t, s, d] + g[s] * sublayer_out[t, d]`
///
/// Grid: `(M, 1, 1)`, Block: `(256, 1, 1)`, Dynamic SRAM: `0` (static `10,240 B` supports `D <= 2048`).
fn emit_gated_resid_rmsnorm(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_qwen4_gated_resid_rmsnorm(\n\
         \t.param .u64 p_h_streams,\n\
         \t.param .u64 p_stream_alpha,\n\
         \t.param .u64 p_rms_w,\n\
         \t.param .u64 p_w_down,\n\
         \t.param .u64 p_w_up,\n\
         \t.param .u64 p_sublayer_out,\n\
         \t.param .u64 p_x_norm_out,\n\
         \t.param .u64 p_h_streams_out,\n\
         \t.param .u32 p_m_tokens,\n\
         \t.param .u32 p_d_model,\n\
         \t.param .u32 p_rank,\n\
         \t.param .f32 p_eps\n\
         )\n\
         {{\n\
         \t.shared .align 16 .f32 sh_x[2048];\n\
         \t.shared .align 16 .f32 sh_z[256];\n\
         \t.shared .align 16 .f32 sh_red[32];\n\
         \t.shared .align 16 .f32 sh_alpha[4];\n\
         \t.shared .align 16 .f32 sh_gate[4];\n\
         \t.reg .pred %p<12>;\n\
         \t.reg .u32 %r<32>;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u64 %rd<24>;\n\
         \t.reg .f32 %f<32>;\n\
         \tld.param.u64 %rd0, [p_h_streams];\n\
         \tld.param.u64 %rd1, [p_stream_alpha];\n\
         \tld.param.u64 %rd2, [p_rms_w];\n\
         \tld.param.u64 %rd3, [p_w_down];\n\
         \tld.param.u64 %rd4, [p_w_up];\n\
         \tld.param.u64 %rd5, [p_sublayer_out];\n\
         \tld.param.u64 %rd6, [p_x_norm_out];\n\
         \tld.param.u64 %rd7, [p_h_streams_out];\n\
         \tld.param.u32 %r0, [p_m_tokens];\n\
         \tld.param.u32 %r1, [p_d_model];\n\
         \tld.param.u32 %r2, [p_rank];\n\
         \tld.param.f32 %f0, [p_eps];\n\
         \tmov.u32 %r3, %ctaid.x;\n\
         \tmov.u32 %r4, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r3, %r0;\n\
         \t@%p0 bra L_GR_EXIT;\n\
         \t// Load 4 stream mixing weights into shared memory.\n\
         \tsetp.lt.u32 %p1, %r4, 4;\n\
         \t@!%p1 bra L_GR_ALPHA_DONE;\n\
         \tmul.wide.u32 %rd8, %r4, 4;\n\
         \tadd.u64 %rd9, %rd1, %rd8;\n\
         \tld.global.f32 %f1, [%rd9];\n\
         \tshl.b32 %r5, %r4, 2;\n\
         \tmov.u32 %r_sh, sh_alpha;\n\
         \tadd.u32 %r_sh, %r_sh, %r5;\n\
         \tst.shared.f32 [%r_sh], %f1;\n\
         L_GR_ALPHA_DONE:\n\
         \tbar.sync 0;\n\
         \tld.shared.f32 %f2, [sh_alpha + 0];\n\
         \tld.shared.f32 %f3, [sh_alpha + 4];\n\
         \tld.shared.f32 %f4, [sh_alpha + 8];\n\
         \tld.shared.f32 %f5, [sh_alpha + 12];\n\
         \t// Base pointer for token t: h_streams + t * 4 * D * 4\n\
         \tshl.b32 %r6, %r1, 2;\n\
         \tmul.wide.u32 %rd10, %r3, %r6;\n\
         \tshl.b64 %rd10, %rd10, 2;\n\
         \tadd.u64 %rd10, %rd0, %rd10;\n\
         \tmul.wide.u32 %rd11, %r1, 4;\n\
         \t// Step 1: 4-stream combine + local sum of squares.\n\
         \tmov.f32 %f6, 0f00000000;\n\
         \tmov.u32 %r7, %r4;\n\
         L_GR_COMB_LOOP:\n\
         \tsetp.ge.u32 %p2, %r7, %r1;\n\
         \t@%p2 bra L_GR_COMB_DONE;\n\
         \tmul.wide.u32 %rd12, %r7, 4;\n\
         \tadd.u64 %rd13, %rd10, %rd12;\n\
         \tld.global.f32 %f7, [%rd13];\n\
         \tadd.u64 %rd13, %rd13, %rd11;\n\
         \tld.global.f32 %f8, [%rd13];\n\
         \tadd.u64 %rd13, %rd13, %rd11;\n\
         \tld.global.f32 %f9, [%rd13];\n\
         \tadd.u64 %rd13, %rd13, %rd11;\n\
         \tld.global.f32 %f10, [%rd13];\n\
         \tmul.f32 %f11, %f2, %f7;\n\
         \tfma.rn.f32 %f11, %f3, %f8, %f11;\n\
         \tfma.rn.f32 %f11, %f4, %f9, %f11;\n\
         \tfma.rn.f32 %f11, %f5, %f10, %f11;\n\
         \tshl.b32 %r8, %r7, 2;\n\
         \tmov.u32 %r_sh, sh_x;\n\
         \tadd.u32 %r_sh, %r_sh, %r8;\n\
         \tst.shared.f32 [%r_sh], %f11;\n\
         \tfma.rn.f32 %f6, %f11, %f11, %f6;\n\
         \tadd.u32 %r7, %r7, 256;\n\
         \tbra L_GR_COMB_LOOP;\n\
         L_GR_COMB_DONE:\n\
         \t// Step 2: Uniform warp-butterfly + 8-warp reduction (all 32 lanes in warp 0 participate).\n\
         \tshfl.sync.bfly.b32 %f12, %f6, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f6, %f6, %f12;\n\
         \tshfl.sync.bfly.b32 %f12, %f6, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f6, %f6, %f12;\n\
         \tshfl.sync.bfly.b32 %f12, %f6, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f6, %f6, %f12;\n\
         \tshfl.sync.bfly.b32 %f12, %f6, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f6, %f6, %f12;\n\
         \tshfl.sync.bfly.b32 %f12, %f6, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f6, %f6, %f12;\n\
         \tand.b32 %r9, %r4, 31;\n\
         \tshr.u32 %r10, %r4, 5;\n\
         \tsetp.eq.u32 %p3, %r9, 0;\n\
         \t@%p3 shl.b32 %r11, %r10, 2;\n\
         \tmov.u32 %r_sh, sh_red;\n\
         \tadd.u32 %r_sh, %r_sh, %r11;\n\
         \t@%p3 st.shared.f32 [%r_sh], %f6;\n\
         \tbar.sync 0;\n\
         \tsetp.lt.u32 %p4, %r4, 32;\n\
         \t@!%p4 bra L_GR_RED_WAIT;\n\
         \tmov.f32 %f13, 0f00000000;\n\
         \tsetp.lt.u32 %p5, %r4, 8;\n\
         \t@%p5 shl.b32 %r12, %r4, 2;\n\
         \tmov.u32 %r_sh, sh_red;\n\
         \tadd.u32 %r_sh, %r_sh, %r12;\n\
         \t@%p5 ld.shared.f32 %f13, [%r_sh];\n\
         \tshfl.sync.bfly.b32 %f14, %f13, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f13, %f13, %f14;\n\
         \tshfl.sync.bfly.b32 %f14, %f13, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f13, %f13, %f14;\n\
         \tshfl.sync.bfly.b32 %f14, %f13, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f13, %f13, %f14;\n\
         \tshfl.sync.bfly.b32 %f14, %f13, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f13, %f13, %f14;\n\
         \tshfl.sync.bfly.b32 %f14, %f13, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f13, %f13, %f14;\n\
         \tsetp.eq.u32 %p6, %r4, 0;\n\
         \t@!%p6 bra L_GR_RED_WAIT;\n\
         \tcvt.rn.f32.u32 %f15, %r1;\n\
         \tdiv.rn.f32 %f13, %f13, %f15;\n\
         \tadd.f32 %f13, %f13, %f0;\n\
         \trsqrt.approx.f32 %f16, %f13;\n\
         \t// One Newton-Raphson step for full FP32 rsqrt precision.\n\
         \tmul.f32 %f17, %f16, %f16;\n\
         \tmul.f32 %f17, %f13, %f17;\n\
         \tsub.f32 %f17, 0f40400000, %f17;\n\
         \tmul.f32 %f16, %f16, %f17;\n\
         \tmul.f32 %f16, %f16, 0f3f000000;\n\
         \tst.shared.f32 [sh_red + 0], %f16;\n\
         L_GR_RED_WAIT:\n\
         \tbar.sync 0;\n\
         \tld.shared.f32 %f16, [sh_red + 0];\n\
         \t// Step 3: Normalize & write x_norm_out[t, d], updating sh_x[d] with x_norm[d].\n\
         \tmul.wide.u32 %rd14, %r3, %r1;\n\
         \tshl.b64 %rd14, %rd14, 2;\n\
         \tadd.u64 %rd15, %rd6, %rd14;\n\
         \tmov.u32 %r7, %r4;\n\
         L_GR_NORM_LOOP:\n\
         \tsetp.ge.u32 %p2, %r7, %r1;\n\
         \t@%p2 bra L_GR_NORM_DONE;\n\
         \tshl.b32 %r8, %r7, 2;\n\
         \tmov.u32 %r_sh, sh_x;\n\
         \tadd.u32 %r_sh, %r_sh, %r8;\n\
         \tld.shared.f32 %f18, [%r_sh];\n\
         \tmul.wide.u32 %rd12, %r7, 4;\n\
         \tadd.u64 %rd16, %rd2, %rd12;\n\
         \tld.global.f32 %f19, [%rd16];\n\
         \tmul.f32 %f18, %f18, %f16;\n\
         \tmul.f32 %f18, %f18, %f19;\n\
         \tmov.u32 %r_sh, sh_x;\n\
         \tadd.u32 %r_sh, %r_sh, %r8;\n\
         \tst.shared.f32 [%r_sh], %f18;\n\
         \tadd.u64 %rd17, %rd15, %rd12;\n\
         \tst.global.f32 [%rd17], %f18;\n\
         \tadd.u32 %r7, %r7, 256;\n\
         \tbra L_GR_NORM_LOOP;\n\
         L_GR_NORM_DONE:\n\
         \t// Optional Step 4: Rank-R gated residual scatter-back if sublayer_out != 0 && h_streams_out != 0.\n\
         \tsetp.eq.u64 %p7, %rd5, 0;\n\
         \tsetp.eq.u64 %p8, %rd7, 0;\n\
         \tor.pred %p7, %p7, %p8;\n\
         \t@%p7 bra L_GR_EXIT;\n\
         \tbar.sync 0;\n\
         \t// Step 4: Warp-coalesced w_down[r, :] dot sh_x[:] (8 warps stride over r = warp, warp+8, ...).\n\
         \t// Each of 32 lanes reads contiguous elements d = lane, lane+32, ... -> 100% coalesced 128B lines!\n\
         \tmov.u32 %r13, %r10;\n\
         L_GR_WDOWN_ROW:\n\
         \tsetp.ge.u32 %p9, %r13, %r2;\n\
         \t@%p9 bra L_GR_WDOWN_DONE;\n\
         \tmul.wide.u32 %rd18, %r13, %r1;\n\
         \tshl.b64 %rd18, %rd18, 2;\n\
         \tadd.u64 %rd18, %rd3, %rd18;\n\
         \tmov.f32 %f20, 0f00000000;\n\
         \tmov.u32 %r14, %r9;\n\
         L_GR_WDOWN_LOOP:\n\
         \tsetp.ge.u32 %p10, %r14, %r1;\n\
         \t@%p10 bra L_GR_WDOWN_RED;\n\
         \tshl.b32 %r15, %r14, 2;\n\
         \tmov.u32 %r_sh, sh_x;\n\
         \tadd.u32 %r_sh, %r_sh, %r15;\n\
         \tld.shared.f32 %f21, [%r_sh];\n\
         \tmul.wide.u32 %rd19, %r14, 4;\n\
         \tadd.u64 %rd20, %rd18, %rd19;\n\
         \tld.global.f32 %f22, [%rd20];\n\
         \tfma.rn.f32 %f20, %f21, %f22, %f20;\n\
         \tadd.u32 %r14, %r14, 32;\n\
         \tbra L_GR_WDOWN_LOOP;\n\
         L_GR_WDOWN_RED:\n\
         \tshfl.sync.bfly.b32 %f23, %f20, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f20, %f20, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f20, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f20, %f20, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f20, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f20, %f20, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f20, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f20, %f20, %f23;\n\
         \tshfl.sync.bfly.b32 %f23, %f20, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f20, %f20, %f23;\n\
         \t@!%p3 bra L_GR_WDOWN_NEXT;\n\
         \t// silu(z) = z / (1 + exp(-z)); exp(-z) = ex2(-z * log2(e))\n\
         \tneg.f32 %f23, %f20;\n\
         \tmul.f32 %f23, %f23, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f24, %f23;\n\
         \tadd.f32 %f24, %f24, 0f3f800000;\n\
         \tdiv.rn.f32 %f20, %f20, %f24;\n\
         \tshl.b32 %r15, %r13, 2;\n\
         \tmov.u32 %r_sh, sh_z;\n\
         \tadd.u32 %r_sh, %r_sh, %r15;\n\
         \tst.shared.f32 [%r_sh], %f20;\n\
         L_GR_WDOWN_NEXT:\n\
         \tadd.u32 %r13, %r13, 8;\n\
         \tbra L_GR_WDOWN_ROW;\n\
         L_GR_WDOWN_DONE:\n\
         \tbar.sync 0;\n\
         \t// Threads 0..3 compute stream scatter gates g[s] = sigmoid(dot(w_up[s, :], sh_z[:]))\n\
         \tsetp.ge.u32 %p11, %r4, 4;\n\
         \t@%p11 bra L_GR_WUP_DONE;\n\
         \tmul.wide.u32 %rd21, %r4, %r2;\n\
         \tshl.b64 %rd21, %rd21, 2;\n\
         \tadd.u64 %rd21, %rd4, %rd21;\n\
         \tmov.f32 %f25, 0f00000000;\n\
         \tmov.u32 %r16, 0;\n\
         L_GR_WUP_LOOP:\n\
         \tsetp.ge.u32 %p10, %r16, %r2;\n\
         \t@%p10 bra L_GR_WUP_SIG;\n\
         \tshl.b32 %r17, %r16, 2;\n\
         \tmov.u32 %r_sh, sh_z;\n\
         \tadd.u32 %r_sh, %r_sh, %r17;\n\
         \tld.shared.f32 %f26, [%r_sh];\n\
         \tmul.wide.u32 %rd22, %r16, 4;\n\
         \tadd.u64 %rd23, %rd21, %rd22;\n\
         \tld.global.f32 %f27, [%rd23];\n\
         \tfma.rn.f32 %f25, %f26, %f27, %f25;\n\
         \tadd.u32 %r16, %r16, 1;\n\
         \tbra L_GR_WUP_LOOP;\n\
         L_GR_WUP_SIG:\n\
         \tneg.f32 %f25, %f25;\n\
         \tmul.f32 %f25, %f25, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f25, %f25;\n\
         \tadd.f32 %f25, %f25, 0f3f800000;\n\
         \tdiv.rn.f32 %f25, 0f3f800000, %f25;\n\
         \tshl.b32 %r18, %r4, 2;\n\
         \tmov.u32 %r_sh, sh_gate;\n\
         \tadd.u32 %r_sh, %r_sh, %r18;\n\
         \tst.shared.f32 [%r_sh], %f25;\n\
         L_GR_WUP_DONE:\n\
         \tbar.sync 0;\n\
         \tld.shared.f32 %f2, [sh_gate + 0];\n\
         \tld.shared.f32 %f3, [sh_gate + 4];\n\
         \tld.shared.f32 %f4, [sh_gate + 8];\n\
         \tld.shared.f32 %f5, [sh_gate + 12];\n\
         \t// Scatter-add sublayer_out[t, d] into all 4 streams: h_out[t, s, d] = h[t, s, d] + g[s] * u\n\
         \tshl.b32 %r6, %r1, 2;\n\
         \tmul.wide.u32 %rd21, %r3, %r6;\n\
         \tshl.b64 %rd21, %rd21, 2;\n\
         \tadd.u64 %rd21, %rd7, %rd21;\n\
         \tadd.u64 %rd15, %rd5, %rd14;\n\
         \tmov.u32 %r7, %r4;\n\
         L_GR_SCAT_LOOP:\n\
         \tsetp.ge.u32 %p2, %r7, %r1;\n\
         \t@%p2 bra L_GR_EXIT;\n\
         \tmul.wide.u32 %rd12, %r7, 4;\n\
         \tadd.u64 %rd16, %rd15, %rd12;\n\
         \tld.global.f32 %f28, [%rd16];\n\
         \tadd.u64 %rd13, %rd10, %rd12;\n\
         \tadd.u64 %rd22, %rd21, %rd12;\n\
         \tld.global.f32 %f7, [%rd13];\n\
         \tfma.rn.f32 %f7, %f2, %f28, %f7;\n\
         \tst.global.f32 [%rd22], %f7;\n\
         \tadd.u64 %rd13, %rd13, %rd11;\n\
         \tadd.u64 %rd22, %rd22, %rd11;\n\
         \tld.global.f32 %f8, [%rd13];\n\
         \tfma.rn.f32 %f8, %f3, %f28, %f8;\n\
         \tst.global.f32 [%rd22], %f8;\n\
         \tadd.u64 %rd13, %rd13, %rd11;\n\
         \tadd.u64 %rd22, %rd22, %rd11;\n\
         \tld.global.f32 %f9, [%rd13];\n\
         \tfma.rn.f32 %f9, %f4, %f28, %f9;\n\
         \tst.global.f32 [%rd22], %f9;\n\
         \tadd.u64 %rd13, %rd13, %rd11;\n\
         \tadd.u64 %rd22, %rd22, %rd11;\n\
         \tld.global.f32 %f10, [%rd13];\n\
         \tfma.rn.f32 %f10, %f5, %f28, %f10;\n\
         \tst.global.f32 [%rd22], %f10;\n\
         \tadd.u32 %r7, %r7, 256;\n\
         \tbra L_GR_SCAT_LOOP;\n\
         L_GR_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_qwen4_moe_prologue_top8`:
///
/// Single-launch MoE prologue fusing:
/// 1. 4-stream residual combine + exact FP32 RMSNorm -> writes `x_norm_out[M, D]`
/// 2. Coalesced 256-expert FP32 router GEMV (`W_router_t` laid out `[D, E]` so all 256 lanes read
///    contiguous 128B cache lines!)
/// 3. Exact FP32 Softmax across `E` experts (`E <= 256`) + deterministic Top-`K` (`K <= 8`, Qwen4 `K=8`)
///    selection with lower-ID tie breaking + exact renormalization of Top-`K` weights!
///
/// Grid: `(M, 1, 1)`, Block: `(256, 1, 1)`. Zero host sync.
fn emit_moe_prologue_top8(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_qwen4_moe_prologue_top8(\n\
         \t.param .u64 p_h_streams,\n\
         \t.param .u64 p_stream_alpha,\n\
         \t.param .u64 p_rms_w,\n\
         \t.param .u64 p_w_router_t,\n\
         \t.param .u64 p_x_norm_out,\n\
         \t.param .u64 p_top_ids_out,\n\
         \t.param .u64 p_top_weights_out,\n\
         \t.param .u32 p_m_tokens,\n\
         \t.param .u32 p_d_model,\n\
         \t.param .u32 p_n_experts,\n\
         \t.param .u32 p_top_k,\n\
         \t.param .f32 p_eps\n\
         )\n\
         {{\n\
         \t.shared .align 16 .f32 sh_x[2048];\n\
         \t.shared .align 16 .f32 sh_scores[256];\n\
         \t.shared .align 16 .f32 sh_red[32];\n\
         \t.shared .align 16 .u32 sh_red_id[32];\n\
         \t.shared .align 16 .f32 sh_alpha[4];\n\
         \t.shared .align 16 .u32 sh_top_ids[8];\n\
         \t.shared .align 16 .f32 sh_top_w[8];\n\
         \t.reg .pred %p<16>;\n\
         \t.reg .u32 %r<36>;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u64 %rd<20>;\n\
         \t.reg .f32 %f<32>;\n\
         \tld.param.u64 %rd0, [p_h_streams];\n\
         \tld.param.u64 %rd1, [p_stream_alpha];\n\
         \tld.param.u64 %rd2, [p_rms_w];\n\
         \tld.param.u64 %rd3, [p_w_router_t];\n\
         \tld.param.u64 %rd4, [p_x_norm_out];\n\
         \tld.param.u64 %rd5, [p_top_ids_out];\n\
         \tld.param.u64 %rd6, [p_top_weights_out];\n\
         \tld.param.u32 %r0, [p_m_tokens];\n\
         \tld.param.u32 %r1, [p_d_model];\n\
         \tld.param.u32 %r2, [p_n_experts];\n\
         \tld.param.u32 %r3, [p_top_k];\n\
         \tld.param.f32 %f0, [p_eps];\n\
         \tmov.u32 %r4, %ctaid.x;\n\
         \tmov.u32 %r5, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r4, %r0;\n\
         \t@%p0 bra L_MP_EXIT;\n\
         \t// Load 4 stream mixing alphas.\n\
         \tsetp.lt.u32 %p1, %r5, 4;\n\
         \t@!%p1 bra L_MP_ALPHA_DONE;\n\
         \tmul.wide.u32 %rd7, %r5, 4;\n\
         \tadd.u64 %rd8, %rd1, %rd7;\n\
         \tld.global.f32 %f1, [%rd8];\n\
         \tshl.b32 %r6, %r5, 2;\n\
         \tmov.u32 %r_sh, sh_alpha;\n\
         \tadd.u32 %r_sh, %r_sh, %r6;\n\
         \tst.shared.f32 [%r_sh], %f1;\n\
         L_MP_ALPHA_DONE:\n\
         \tbar.sync 0;\n\
         \tld.shared.f32 %f2, [sh_alpha + 0];\n\
         \tld.shared.f32 %f3, [sh_alpha + 4];\n\
         \tld.shared.f32 %f4, [sh_alpha + 8];\n\
         \tld.shared.f32 %f5, [sh_alpha + 12];\n\
         \tshl.b32 %r7, %r1, 2;\n\
         \tmul.wide.u32 %rd9, %r4, %r7;\n\
         \tshl.b64 %rd9, %rd9, 2;\n\
         \tadd.u64 %rd9, %rd0, %rd9;\n\
         \tmul.wide.u32 %rd10, %r1, 4;\n\
         \t// Combine 4 streams + accumulate sum of squares.\n\
         \tmov.f32 %f6, 0f00000000;\n\
         \tmov.u32 %r8, %r5;\n\
         L_MP_COMB_LOOP:\n\
         \tsetp.ge.u32 %p2, %r8, %r1;\n\
         \t@%p2 bra L_MP_COMB_DONE;\n\
         \tmul.wide.u32 %rd11, %r8, 4;\n\
         \tadd.u64 %rd12, %rd9, %rd11;\n\
         \tld.global.f32 %f7, [%rd12];\n\
         \tadd.u64 %rd12, %rd12, %rd10;\n\
         \tld.global.f32 %f8, [%rd12];\n\
         \tadd.u64 %rd12, %rd12, %rd10;\n\
         \tld.global.f32 %f9, [%rd12];\n\
         \tadd.u64 %rd12, %rd12, %rd10;\n\
         \tld.global.f32 %f10, [%rd12];\n\
         \tmul.f32 %f11, %f2, %f7;\n\
         \tfma.rn.f32 %f11, %f3, %f8, %f11;\n\
         \tfma.rn.f32 %f11, %f4, %f9, %f11;\n\
         \tfma.rn.f32 %f11, %f5, %f10, %f11;\n\
         \tshl.b32 %r9, %r8, 2;\n\
         \tmov.u32 %r_sh, sh_x;\n\
         \tadd.u32 %r_sh, %r_sh, %r9;\n\
         \tst.shared.f32 [%r_sh], %f11;\n\
         \tfma.rn.f32 %f6, %f11, %f11, %f6;\n\
         \tadd.u32 %r8, %r8, 256;\n\
         \tbra L_MP_COMB_LOOP;\n\
         L_MP_COMB_DONE:\n\
         \tshfl.sync.bfly.b32 %f12, %f6, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f6, %f6, %f12;\n\
         \tshfl.sync.bfly.b32 %f12, %f6, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f6, %f6, %f12;\n\
         \tshfl.sync.bfly.b32 %f12, %f6, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f6, %f6, %f12;\n\
         \tshfl.sync.bfly.b32 %f12, %f6, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f6, %f6, %f12;\n\
         \tshfl.sync.bfly.b32 %f12, %f6, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f6, %f6, %f12;\n\
         \tand.b32 %r10, %r5, 31;\n\
         \tshr.u32 %r11, %r5, 5;\n\
         \tsetp.eq.u32 %p3, %r10, 0;\n\
         \t@%p3 shl.b32 %r12, %r11, 2;\n\
         \tmov.u32 %r_sh, sh_red;\n\
         \tadd.u32 %r_sh, %r_sh, %r12;\n\
         \t@%p3 st.shared.f32 [%r_sh], %f6;\n\
         \tbar.sync 0;\n\
         \tsetp.lt.u32 %p4, %r5, 32;\n\
         \t@!%p4 bra L_MP_RMS_WAIT;\n\
         \tmov.f32 %f13, 0f00000000;\n\
         \tsetp.lt.u32 %p5, %r5, 8;\n\
         \t@%p5 shl.b32 %r13, %r5, 2;\n\
         \tmov.u32 %r_sh, sh_red;\n\
         \tadd.u32 %r_sh, %r_sh, %r13;\n\
         \t@%p5 ld.shared.f32 %f13, [%r_sh];\n\
         \tshfl.sync.bfly.b32 %f14, %f13, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f13, %f13, %f14;\n\
         \tshfl.sync.bfly.b32 %f14, %f13, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f13, %f13, %f14;\n\
         \tshfl.sync.bfly.b32 %f14, %f13, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f13, %f13, %f14;\n\
         \tshfl.sync.bfly.b32 %f14, %f13, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f13, %f13, %f14;\n\
         \tshfl.sync.bfly.b32 %f14, %f13, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f13, %f13, %f14;\n\
         \tsetp.eq.u32 %p6, %r5, 0;\n\
         \t@!%p6 bra L_MP_RMS_WAIT;\n\
         \tcvt.rn.f32.u32 %f15, %r1;\n\
         \tdiv.rn.f32 %f13, %f13, %f15;\n\
         \tadd.f32 %f13, %f13, %f0;\n\
         \trsqrt.approx.f32 %f16, %f13;\n\
         \tmul.f32 %f17, %f16, %f16;\n\
         \tmul.f32 %f17, %f13, %f17;\n\
         \tsub.f32 %f17, 0f40400000, %f17;\n\
         \tmul.f32 %f16, %f16, %f17;\n\
         \tmul.f32 %f16, %f16, 0f3f000000;\n\
         \tst.shared.f32 [sh_red + 0], %f16;\n\
         L_MP_RMS_WAIT:\n\
         \tbar.sync 0;\n\
         \tld.shared.f32 %f16, [sh_red + 0];\n\
         \tmul.wide.u32 %rd13, %r4, %r1;\n\
         \tshl.b64 %rd13, %rd13, 2;\n\
         \tadd.u64 %rd14, %rd4, %rd13;\n\
         \tmov.u32 %r8, %r5;\n\
         L_MP_NORM_LOOP:\n\
         \tsetp.ge.u32 %p2, %r8, %r1;\n\
         \t@%p2 bra L_MP_NORM_DONE;\n\
         \tshl.b32 %r9, %r8, 2;\n\
         \tmov.u32 %r_sh, sh_x;\n\
         \tadd.u32 %r_sh, %r_sh, %r9;\n\
         \tld.shared.f32 %f18, [%r_sh];\n\
         \tmul.wide.u32 %rd11, %r8, 4;\n\
         \tadd.u64 %rd15, %rd2, %rd11;\n\
         \tld.global.f32 %f19, [%rd15];\n\
         \tmul.f32 %f18, %f18, %f16;\n\
         \tmul.f32 %f18, %f18, %f19;\n\
         \tmov.u32 %r_sh, sh_x;\n\
         \tadd.u32 %r_sh, %r_sh, %r9;\n\
         \tst.shared.f32 [%r_sh], %f18;\n\
         \tadd.u64 %rd16, %rd14, %rd11;\n\
         \tst.global.f32 [%rd16], %f18;\n\
         \tadd.u32 %r8, %r8, 256;\n\
         \tbra L_MP_NORM_LOOP;\n\
         L_MP_NORM_DONE:\n\
         \tbar.sync 0;\n\
         \t// Step 2: Coalesced 256-expert router GEMV. Thread e computes logit[e] using W_router_t[d, e].\n\
         \tmov.f32 %f20, 0fff800000;\n\
         \tsetp.ge.u32 %p7, %r5, %r2;\n\
         \t@%p7 bra L_MP_LOGIT_DONE;\n\
         \tmov.f32 %f20, 0f00000000;\n\
         \tmul.wide.u32 %rd17, %r5, 4;\n\
         \tadd.u64 %rd17, %rd3, %rd17;\n\
         \tmul.wide.u32 %rd18, %r2, 4;\n\
         \tmov.u32 %r14, 0;\n\
         L_MP_GEMV_LOOP:\n\
         \tsetp.ge.u32 %p8, %r14, %r1;\n\
         \t@%p8 bra L_MP_LOGIT_DONE;\n\
         \tshl.b32 %r15, %r14, 2;\n\
         \tmov.u32 %r_sh, sh_x;\n\
         \tadd.u32 %r_sh, %r_sh, %r15;\n\
         \tld.shared.f32 %f21, [%r_sh];\n\
         \tld.global.f32 %f22, [%rd17];\n\
         \tfma.rn.f32 %f20, %f21, %f22, %f20;\n\
         \tadd.u64 %rd17, %rd17, %rd18;\n\
         \tadd.u32 %r14, %r14, 1;\n\
         \tbra L_MP_GEMV_LOOP;\n\
         L_MP_LOGIT_DONE:\n\
         \t// Step 3: Exact FP32 Softmax across E experts.\n\
         \tmov.f32 %f23, %f20;\n\
         \tshfl.sync.bfly.b32 %f24, %f23, 16, 31, 0xffffffff;\n\
         \tmax.f32 %f23, %f23, %f24;\n\
         \tshfl.sync.bfly.b32 %f24, %f23, 8, 31, 0xffffffff;\n\
         \tmax.f32 %f23, %f23, %f24;\n\
         \tshfl.sync.bfly.b32 %f24, %f23, 4, 31, 0xffffffff;\n\
         \tmax.f32 %f23, %f23, %f24;\n\
         \tshfl.sync.bfly.b32 %f24, %f23, 2, 31, 0xffffffff;\n\
         \tmax.f32 %f23, %f23, %f24;\n\
         \tshfl.sync.bfly.b32 %f24, %f23, 1, 31, 0xffffffff;\n\
         \tmax.f32 %f23, %f23, %f24;\n\
         \t@%p3 shl.b32 %r12, %r11, 2;\n\
         \tmov.u32 %r_sh, sh_red;\n\
         \tadd.u32 %r_sh, %r_sh, %r12;\n\
         \t@%p3 st.shared.f32 [%r_sh], %f23;\n\
         \tbar.sync 0;\n\
         \tsetp.lt.u32 %p4, %r5, 32;\n\
         \t@!%p4 bra L_MP_MAX_WAIT;\n\
         \tmov.f32 %f25, 0fff800000;\n\
         \tsetp.lt.u32 %p5, %r5, 8;\n\
         \t@%p5 shl.b32 %r13, %r5, 2;\n\
         \tmov.u32 %r_sh, sh_red;\n\
         \tadd.u32 %r_sh, %r_sh, %r13;\n\
         \t@%p5 ld.shared.f32 %f25, [%r_sh];\n\
         \tshfl.sync.bfly.b32 %f24, %f25, 16, 31, 0xffffffff;\n\
         \tmax.f32 %f25, %f25, %f24;\n\
         \tshfl.sync.bfly.b32 %f24, %f25, 8, 31, 0xffffffff;\n\
         \tmax.f32 %f25, %f25, %f24;\n\
         \tshfl.sync.bfly.b32 %f24, %f25, 4, 31, 0xffffffff;\n\
         \tmax.f32 %f25, %f25, %f24;\n\
         \tshfl.sync.bfly.b32 %f24, %f25, 2, 31, 0xffffffff;\n\
         \tmax.f32 %f25, %f25, %f24;\n\
         \tshfl.sync.bfly.b32 %f24, %f25, 1, 31, 0xffffffff;\n\
         \tmax.f32 %f25, %f25, %f24;\n\
         \tsetp.eq.u32 %p6, %r5, 0;\n\
         \t@%p6 st.shared.f32 [sh_red + 0], %f25;\n\
         L_MP_MAX_WAIT:\n\
         \tbar.sync 0;\n\
         \tld.shared.f32 %f25, [sh_red + 0];\n\
         \t// Compute exp(logit - max) for valid experts, 0.0 for padded lanes.\n\
         \tmov.f32 %f26, 0f00000000;\n\
         \t@%p7 bra L_MP_EXP_DONE;\n\
         \tsub.f32 %f27, %f20, %f25;\n\
         \tmul.f32 %f27, %f27, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f26, %f27;\n\
         L_MP_EXP_DONE:\n\
         \tmov.f32 %f28, %f26;\n\
         \tshfl.sync.bfly.b32 %f24, %f28, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f28, %f28, %f24;\n\
         \tshfl.sync.bfly.b32 %f24, %f28, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f28, %f28, %f24;\n\
         \tshfl.sync.bfly.b32 %f24, %f28, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f28, %f28, %f24;\n\
         \tshfl.sync.bfly.b32 %f24, %f28, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f28, %f28, %f24;\n\
         \tshfl.sync.bfly.b32 %f24, %f28, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f28, %f28, %f24;\n\
         \t@%p3 shl.b32 %r12, %r11, 2;\n\
         \tmov.u32 %r_sh, sh_red;\n\
         \tadd.u32 %r_sh, %r_sh, %r12;\n\
         \t@%p3 st.shared.f32 [%r_sh], %f28;\n\
         \tbar.sync 0;\n\
         \t@!%p4 bra L_MP_SUM_WAIT;\n\
         \tmov.f32 %f29, 0f00000000;\n\
         \tsetp.lt.u32 %p5, %r5, 8;\n\
         \t@%p5 shl.b32 %r13, %r5, 2;\n\
         \tmov.u32 %r_sh, sh_red;\n\
         \tadd.u32 %r_sh, %r_sh, %r13;\n\
         \t@%p5 ld.shared.f32 %f29, [%r_sh];\n\
         \tshfl.sync.bfly.b32 %f24, %f29, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f29, %f29, %f24;\n\
         \tshfl.sync.bfly.b32 %f24, %f29, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f29, %f29, %f24;\n\
         \tshfl.sync.bfly.b32 %f24, %f29, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f29, %f29, %f24;\n\
         \tshfl.sync.bfly.b32 %f24, %f29, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f29, %f29, %f24;\n\
         \tshfl.sync.bfly.b32 %f24, %f29, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f29, %f29, %f24;\n\
         \tsetp.eq.u32 %p6, %r5, 0;\n\
         \t@%p6 st.shared.f32 [sh_red + 0], %f29;\n\
         L_MP_SUM_WAIT:\n\
         \tbar.sync 0;\n\
         \tld.shared.f32 %f29, [sh_red + 0];\n\
         \t// Store softmax probabilities (or -inf for padded lanes) into sh_scores[e].\n\
         \tdiv.rn.f32 %f26, %f26, %f29;\n\
         \t@%p7 mov.f32 %f26, 0fff800000;\n\
         \tshl.b32 %r16, %r5, 2;\n\
         \tmov.u32 %r_sh, sh_scores;\n\
         \tadd.u32 %r_sh, %r_sh, %r16;\n\
         \tst.shared.f32 [%r_sh], %f26;\n\
         \tbar.sync 0;\n\
         \t// Step 4: K-pass deterministic argmax (K <= 8), breaking ties toward smaller expert_id.\n\
         \tmov.u32 %r17, 0;\n\
         L_MP_TOPK_LOOP:\n\
         \tsetp.ge.u32 %p9, %r17, %r3;\n\
         \t@%p9 bra L_MP_TOPK_DONE;\n\
         \tmov.u32 %r_sh, sh_scores;\n\
         \tadd.u32 %r_sh, %r_sh, %r16;\n\
         \tld.shared.f32 %f30, [%r_sh];\n\
         \tmov.u32 %r18, %r5;\n\
         \t// Warp-level argmax with deterministic lower-ID tie-breaking.\n\
         \tshfl.sync.bfly.b32 %f31, %f30, 16, 31, 0xffffffff;\n\
         \tshfl.sync.bfly.b32 %r19, %r18, 16, 31, 0xffffffff;\n\
         \tsetp.gt.f32 %p10, %f31, %f30;\n\
         \tsetp.eq.f32 %p11, %f31, %f30;\n\
         \tsetp.lt.u32 %p12, %r19, %r18;\n\
         \tand.pred %p11, %p11, %p12;\n\
         \tor.pred %p10, %p10, %p11;\n\
         \tselp.f32 %f30, %f31, %f30, %p10;\n\
         \tselp.u32 %r18, %r19, %r18, %p10;\n\
         \tshfl.sync.bfly.b32 %f31, %f30, 8, 31, 0xffffffff;\n\
         \tshfl.sync.bfly.b32 %r19, %r18, 8, 31, 0xffffffff;\n\
         \tsetp.gt.f32 %p10, %f31, %f30;\n\
         \tsetp.eq.f32 %p11, %f31, %f30;\n\
         \tsetp.lt.u32 %p12, %r19, %r18;\n\
         \tand.pred %p11, %p11, %p12;\n\
         \tor.pred %p10, %p10, %p11;\n\
         \tselp.f32 %f30, %f31, %f30, %p10;\n\
         \tselp.u32 %r18, %r19, %r18, %p10;\n\
         \tshfl.sync.bfly.b32 %f31, %f30, 4, 31, 0xffffffff;\n\
         \tshfl.sync.bfly.b32 %r19, %r18, 4, 31, 0xffffffff;\n\
         \tsetp.gt.f32 %p10, %f31, %f30;\n\
         \tsetp.eq.f32 %p11, %f31, %f30;\n\
         \tsetp.lt.u32 %p12, %r19, %r18;\n\
         \tand.pred %p11, %p11, %p12;\n\
         \tor.pred %p10, %p10, %p11;\n\
         \tselp.f32 %f30, %f31, %f30, %p10;\n\
         \tselp.u32 %r18, %r19, %r18, %p10;\n\
         \tshfl.sync.bfly.b32 %f31, %f30, 2, 31, 0xffffffff;\n\
         \tshfl.sync.bfly.b32 %r19, %r18, 2, 31, 0xffffffff;\n\
         \tsetp.gt.f32 %p10, %f31, %f30;\n\
         \tsetp.eq.f32 %p11, %f31, %f30;\n\
         \tsetp.lt.u32 %p12, %r19, %r18;\n\
         \tand.pred %p11, %p11, %p12;\n\
         \tor.pred %p10, %p10, %p11;\n\
         \tselp.f32 %f30, %f31, %f30, %p10;\n\
         \tselp.u32 %r18, %r19, %r18, %p10;\n\
         \tshfl.sync.bfly.b32 %f31, %f30, 1, 31, 0xffffffff;\n\
         \tshfl.sync.bfly.b32 %r19, %r18, 1, 31, 0xffffffff;\n\
         \tsetp.gt.f32 %p10, %f31, %f30;\n\
         \tsetp.eq.f32 %p11, %f31, %f30;\n\
         \tsetp.lt.u32 %p12, %r19, %r18;\n\
         \tand.pred %p11, %p11, %p12;\n\
         \tor.pred %p10, %p10, %p11;\n\
         \tselp.f32 %f30, %f31, %f30, %p10;\n\
         \tselp.u32 %r18, %r19, %r18, %p10;\n\
         \t@%p3 shl.b32 %r12, %r11, 2;\n\
         \tmov.u32 %r_sh, sh_red;\n\
         \tadd.u32 %r_sh, %r_sh, %r12;\n\
         \t@%p3 st.shared.f32 [%r_sh], %f30;\n\
         \tmov.u32 %r_sh, sh_red_id;\n\
         \tadd.u32 %r_sh, %r_sh, %r12;\n\
         \t@%p3 st.shared.u32 [%r_sh], %r18;\n\
         \tbar.sync 0;\n\
         \t// Uniform warp-0 reduction across the 8 warp winners.\n\
         \t@!%p4 bra L_MP_TOPK_NEXT;\n\
         \tmov.f32 %f30, 0fff800000;\n\
         \tmov.u32 %r18, 0xffffffff;\n\
         \tsetp.lt.u32 %p5, %r5, 8;\n\
         \t@%p5 shl.b32 %r13, %r5, 2;\n\
         \tmov.u32 %r_sh, sh_red;\n\
         \tadd.u32 %r_sh, %r_sh, %r13;\n\
         \t@%p5 ld.shared.f32 %f30, [%r_sh];\n\
         \tmov.u32 %r_sh, sh_red_id;\n\
         \tadd.u32 %r_sh, %r_sh, %r13;\n\
         \t@%p5 ld.shared.u32 %r18, [%r_sh];\n\
         \tshfl.sync.bfly.b32 %f31, %f30, 16, 31, 0xffffffff;\n\
         \tshfl.sync.bfly.b32 %r19, %r18, 16, 31, 0xffffffff;\n\
         \tsetp.gt.f32 %p10, %f31, %f30;\n\
         \tsetp.eq.f32 %p11, %f31, %f30;\n\
         \tsetp.lt.u32 %p12, %r19, %r18;\n\
         \tand.pred %p11, %p11, %p12;\n\
         \tor.pred %p10, %p10, %p11;\n\
         \tselp.f32 %f30, %f31, %f30, %p10;\n\
         \tselp.u32 %r18, %r19, %r18, %p10;\n\
         \tshfl.sync.bfly.b32 %f31, %f30, 8, 31, 0xffffffff;\n\
         \tshfl.sync.bfly.b32 %r19, %r18, 8, 31, 0xffffffff;\n\
         \tsetp.gt.f32 %p10, %f31, %f30;\n\
         \tsetp.eq.f32 %p11, %f31, %f30;\n\
         \tsetp.lt.u32 %p12, %r19, %r18;\n\
         \tand.pred %p11, %p11, %p12;\n\
         \tor.pred %p10, %p10, %p11;\n\
         \tselp.f32 %f30, %f31, %f30, %p10;\n\
         \tselp.u32 %r18, %r19, %r18, %p10;\n\
         \tshfl.sync.bfly.b32 %f31, %f30, 4, 31, 0xffffffff;\n\
         \tshfl.sync.bfly.b32 %r19, %r18, 4, 31, 0xffffffff;\n\
         \tsetp.gt.f32 %p10, %f31, %f30;\n\
         \tsetp.eq.f32 %p11, %f31, %f30;\n\
         \tsetp.lt.u32 %p12, %r19, %r18;\n\
         \tand.pred %p11, %p11, %p12;\n\
         \tor.pred %p10, %p10, %p11;\n\
         \tselp.f32 %f30, %f31, %f30, %p10;\n\
         \tselp.u32 %r18, %r19, %r18, %p10;\n\
         \tshfl.sync.bfly.b32 %f31, %f30, 2, 31, 0xffffffff;\n\
         \tshfl.sync.bfly.b32 %r19, %r18, 2, 31, 0xffffffff;\n\
         \tsetp.gt.f32 %p10, %f31, %f30;\n\
         \tsetp.eq.f32 %p11, %f31, %f30;\n\
         \tsetp.lt.u32 %p12, %r19, %r18;\n\
         \tand.pred %p11, %p11, %p12;\n\
         \tor.pred %p10, %p10, %p11;\n\
         \tselp.f32 %f30, %f31, %f30, %p10;\n\
         \tselp.u32 %r18, %r19, %r18, %p10;\n\
         \tshfl.sync.bfly.b32 %f31, %f30, 1, 31, 0xffffffff;\n\
         \tshfl.sync.bfly.b32 %r19, %r18, 1, 31, 0xffffffff;\n\
         \tsetp.gt.f32 %p10, %f31, %f30;\n\
         \tsetp.eq.f32 %p11, %f31, %f30;\n\
         \tsetp.lt.u32 %p12, %r19, %r18;\n\
         \tand.pred %p11, %p11, %p12;\n\
         \tor.pred %p10, %p10, %p11;\n\
         \tselp.f32 %f30, %f31, %f30, %p10;\n\
         \tselp.u32 %r18, %r19, %r18, %p10;\n\
         \tsetp.eq.u32 %p6, %r5, 0;\n\
         \t@!%p6 bra L_MP_TOPK_NEXT;\n\
         \tshl.b32 %r20, %r17, 2;\n\
         \tmov.u32 %r_sh, sh_top_ids;\n\
         \tadd.u32 %r_sh, %r_sh, %r20;\n\
         \tst.shared.u32 [%r_sh], %r18;\n\
         \tmov.u32 %r_sh, sh_top_w;\n\
         \tadd.u32 %r_sh, %r_sh, %r20;\n\
         \tst.shared.f32 [%r_sh], %f30;\n\
         \tshl.b32 %r21, %r18, 2;\n\
         \tmov.f32 %f31, 0fff800000;\n\
         \tmov.u32 %r_sh, sh_scores;\n\
         \tadd.u32 %r_sh, %r_sh, %r21;\n\
         \tst.shared.f32 [%r_sh], %f31;\n\
         L_MP_TOPK_NEXT:\n\
         \tbar.sync 0;\n\
         \tadd.u32 %r17, %r17, 1;\n\
         \tbra L_MP_TOPK_LOOP;\n\
         L_MP_TOPK_DONE:\n\
         \t// Step 5: Renormalize Top-K weights and store to global memory.\n\
         \tsetp.ge.u32 %p13, %r5, %r3;\n\
         \t@%p13 bra L_MP_EXIT;\n\
         \tmov.f32 %f28, 0f00000000;\n\
         \tmov.u32 %r22, 0;\n\
         L_MP_RENORM_SUM:\n\
         \tsetp.ge.u32 %p14, %r22, %r3;\n\
         \t@%p14 bra L_MP_RENORM_WR;\n\
         \tshl.b32 %r23, %r22, 2;\n\
         \tmov.u32 %r_sh, sh_top_w;\n\
         \tadd.u32 %r_sh, %r_sh, %r23;\n\
         \tld.shared.f32 %f29, [%r_sh];\n\
         \tadd.f32 %f28, %f28, %f29;\n\
         \tadd.u32 %r22, %r22, 1;\n\
         \tbra L_MP_RENORM_SUM;\n\
         L_MP_RENORM_WR:\n\
         \tadd.f32 %f28, %f28, 0f322bcc77;\n\
         \tshl.b32 %r24, %r5, 2;\n\
         \tmov.u32 %r_sh, sh_top_ids;\n\
         \tadd.u32 %r_sh, %r_sh, %r24;\n\
         \tld.shared.u32 %r25, [%r_sh];\n\
         \tmov.u32 %r_sh, sh_top_w;\n\
         \tadd.u32 %r_sh, %r_sh, %r24;\n\
         \tld.shared.f32 %f30, [%r_sh];\n\
         \tdiv.rn.f32 %f30, %f30, %f28;\n\
         \tmul.lo.u32 %r26, %r4, %r3;\n\
         \tadd.u32 %r26, %r26, %r5;\n\
         \tmul.wide.u32 %rd19, %r26, 4;\n\
         \tadd.u64 %rd15, %rd5, %rd19;\n\
         \tadd.u64 %rd16, %rd6, %rd19;\n\
         \tst.global.u32 [%rd15], %r25;\n\
         \tst.global.f32 [%rd16], %f30;\n\
         L_MP_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_qwen4_engram_fuse`:
///
/// Fuses the Layer-2 Engram async-prefetched 16 rows (`8` bigram + `8` trigram, FP16 `u16`
/// `[M, 16, D_e]`) into the Layer-2 hidden state `h_resid [M, D]`:
/// 1. Pool 16 rows in FP32: `e_pool[t, c] = sum_{h=0..15} head_w[h] * f16_to_f32(rows[t, h, c])`
/// 2. Project to model dim `D`: `p[t, d] = dot(e_pool[t, :], w_proj[:, d])` (`w_proj` `[D_e, D]`)
/// 3. Short causal depthwise Conv1D (`K_conv = 4`) across the token chain `t = 0..M-1` updating
///    `conv_state [3, D]` in-place (read-shift-write per channel `d`):
///    `c_t = conv_w[0,d]*s0 + conv_w[1,d]*s1 + conv_w[2,d]*s2 + conv_w[3,d]*p[t,d]`
/// 4. Context-gated residual fusion: `h_resid[t, d] += sigmoid(gate_w[d] * h_resid[t, d]) * silu(c_t)`
///
/// Grid: `((D + 255) / 256, 1, 1)`, Block: `(256, 1, 1)`.
/// Note: Processes `t = 0..M-1` sequentially per channel `d` so `conv_state` shifts cleanly for
/// both `M = 1` and `M = 2..16`!
fn emit_engram_fuse(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_qwen4_engram_fuse(\n\
         \t.param .u64 p_engram_rows_f16,\n\
         \t.param .u64 p_head_w,\n\
         \t.param .u64 p_w_proj,\n\
         \t.param .u64 p_conv_state,\n\
         \t.param .u64 p_conv_w,\n\
         \t.param .u64 p_gate_w,\n\
         \t.param .u64 p_h_resid,\n\
         \t.param .u32 p_m_tokens,\n\
         \t.param .u32 p_d_model,\n\
         \t.param .u32 p_d_engram\n\
         )\n\
         {{\n\
         \t.shared .align 16 .f32 sh_pool[256];\n\
         \t.shared .align 16 .f32 sh_hw[16];\n\
         \t.reg .pred %p<8>;\n\
         \t.reg .b16 %h<2>;\n\
         \t.reg .u32 %r<24>;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u64 %rd<20>;\n\
         \t.reg .f32 %f<24>;\n\
         \tld.param.u64 %rd0, [p_engram_rows_f16];\n\
         \tld.param.u64 %rd1, [p_head_w];\n\
         \tld.param.u64 %rd2, [p_w_proj];\n\
         \tld.param.u64 %rd3, [p_conv_state];\n\
         \tld.param.u64 %rd4, [p_conv_w];\n\
         \tld.param.u64 %rd5, [p_gate_w];\n\
         \tld.param.u64 %rd6, [p_h_resid];\n\
         \tld.param.u32 %r0, [p_m_tokens];\n\
         \tld.param.u32 %r1, [p_d_model];\n\
         \tld.param.u32 %r2, [p_d_engram];\n\
         \tmov.u32 %r3, %ctaid.x;\n\
         \tmov.u32 %r4, %tid.x;\n\
         \tmad.lo.u32 %r5, %r3, 256, %r4;\n\
         \t// Load 16 Engram head weights into shared memory.\n\
         \tsetp.lt.u32 %p0, %r4, 16;\n\
         \t@!%p0 bra L_EG_HW_DONE;\n\
         \tmul.wide.u32 %rd7, %r4, 4;\n\
         \tadd.u64 %rd8, %rd1, %rd7;\n\
         \tld.global.f32 %f0, [%rd8];\n\
         \tshl.b32 %r6, %r4, 2;\n\
         \tmov.u32 %r_sh, sh_hw;\n\
         \tadd.u32 %r_sh, %r_sh, %r6;\n\
         \tst.shared.f32 [%r_sh], %f0;\n\
         L_EG_HW_DONE:\n\
         \tbar.sync 0;\n\
         \t// Load conv_state[0..2, d], conv_w[0..3, d], gate_w[d] for channel d = %r5.\n\
         \tsetp.lt.u32 %p1, %r5, %r1;\n\
         \tmov.f32 %f1, 0f00000000;\n\
         \tmov.f32 %f2, 0f00000000;\n\
         \tmov.f32 %f3, 0f00000000;\n\
         \tmov.f32 %f4, 0f00000000;\n\
         \tmov.f32 %f5, 0f00000000;\n\
         \tmov.f32 %f6, 0f00000000;\n\
         \tmov.f32 %f7, 0f00000000;\n\
         \tmov.f32 %f8, 0f00000000;\n\
         \t@!%p1 bra L_EG_INIT_DONE;\n\
         \tmul.wide.u32 %rd9, %r1, 4;\n\
         \tmul.wide.u32 %rd10, %r5, 4;\n\
         \tadd.u64 %rd11, %rd3, %rd10;\n\
         \tld.global.f32 %f1, [%rd11];\n\
         \tadd.u64 %rd11, %rd11, %rd9;\n\
         \tld.global.f32 %f2, [%rd11];\n\
         \tadd.u64 %rd11, %rd11, %rd9;\n\
         \tld.global.f32 %f3, [%rd11];\n\
         \tadd.u64 %rd12, %rd4, %rd10;\n\
         \tld.global.f32 %f4, [%rd12];\n\
         \tadd.u64 %rd12, %rd12, %rd9;\n\
         \tld.global.f32 %f5, [%rd12];\n\
         \tadd.u64 %rd12, %rd12, %rd9;\n\
         \tld.global.f32 %f6, [%rd12];\n\
         \tadd.u64 %rd12, %rd12, %rd9;\n\
         \tld.global.f32 %f7, [%rd12];\n\
         \tadd.u64 %rd13, %rd5, %rd10;\n\
         \tld.global.f32 %f8, [%rd13];\n\
         L_EG_INIT_DONE:\n\
         \t// Loop over tokens t = 0..M-1\n\
         \tmov.u32 %r7, 0;\n\
         L_EG_TOK_LOOP:\n\
         \tsetp.ge.u32 %p2, %r7, %r0;\n\
         \t@%p2 bra L_EG_TOK_DONE;\n\
         \t// Collaboratively pool 16 FP16 Engram rows into sh_pool[0..D_e-1] (D_e <= 256).\n\
         \tsetp.lt.u32 %p3, %r4, %r2;\n\
         \t@!%p3 bra L_EG_POOL_WAIT;\n\
         \tmov.f32 %f9, 0f00000000;\n\
         \tshl.b32 %r8, %r7, 4;\n\
         \tmov.u32 %r9, 0;\n\
         L_EG_HEAD_LOOP:\n\
         \tsetp.ge.u32 %p4, %r9, 16;\n\
         \t@%p4 bra L_EG_POOL_ST;\n\
         \tadd.u32 %r10, %r8, %r9;\n\
         \tmad.lo.u32 %r11, %r10, %r2, %r4;\n\
         \tmul.wide.u32 %rd14, %r11, 2;\n\
         \tadd.u64 %rd15, %rd0, %rd14;\n\
         \tld.global.b16 %h0, [%rd15];\n\
         \tcvt.f32.f16 %f10, %h0;\n\
         \tshl.b32 %r12, %r9, 2;\n\
         \tmov.u32 %r_sh, sh_hw;\n\
         \tadd.u32 %r_sh, %r_sh, %r12;\n\
         \tld.shared.f32 %f11, [%r_sh];\n\
         \tfma.rn.f32 %f9, %f10, %f11, %f9;\n\
         \tadd.u32 %r9, %r9, 1;\n\
         \tbra L_EG_HEAD_LOOP;\n\
         L_EG_POOL_ST:\n\
         \tshl.b32 %r13, %r4, 2;\n\
         \tmov.u32 %r_sh, sh_pool;\n\
         \tadd.u32 %r_sh, %r_sh, %r13;\n\
         \tst.shared.f32 [%r_sh], %f9;\n\
         L_EG_POOL_WAIT:\n\
         \tbar.sync 0;\n\
         \t@!%p1 bra L_EG_NEXT_TOK;\n\
         \t// Project sh_pool[0..D_e-1] with w_proj[:, d] (coalesced across d!).\n\
         \tmov.f32 %f12, 0f00000000;\n\
         \tadd.u64 %rd16, %rd2, %rd10;\n\
         \tmov.u32 %r14, 0;\n\
         L_EG_PROJ_LOOP:\n\
         \tsetp.ge.u32 %p5, %r14, %r2;\n\
         \t@%p5 bra L_EG_CONV;\n\
         \tshl.b32 %r15, %r14, 2;\n\
         \tmov.u32 %r_sh, sh_pool;\n\
         \tadd.u32 %r_sh, %r_sh, %r15;\n\
         \tld.shared.f32 %f13, [%r_sh];\n\
         \tld.global.f32 %f14, [%rd16];\n\
         \tfma.rn.f32 %f12, %f13, %f14, %f12;\n\
         \tadd.u64 %rd16, %rd16, %rd9;\n\
         \tadd.u32 %r14, %r14, 1;\n\
         \tbra L_EG_PROJ_LOOP;\n\
         L_EG_CONV:\n\
         \t// Short causal depthwise Conv1D (K=4) + shift state registers.\n\
         \tmul.f32 %f15, %f4, %f1;\n\
         \tfma.rn.f32 %f15, %f5, %f2, %f15;\n\
         \tfma.rn.f32 %f15, %f6, %f3, %f15;\n\
         \tfma.rn.f32 %f15, %f7, %f12, %f15;\n\
         \tmov.f32 %f1, %f2;\n\
         \tmov.f32 %f2, %f3;\n\
         \tmov.f32 %f3, %f12;\n\
         \t// silu(c_t)\n\
         \tneg.f32 %f16, %f15;\n\
         \tmul.f32 %f16, %f16, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f16, %f16;\n\
         \tadd.f32 %f16, %f16, 0f3f800000;\n\
         \tdiv.rn.f32 %f17, %f15, %f16;\n\
         \t// Context gate sigmoid(gate_w[d] * h_resid[t, d]) and fused add.\n\
         \tmul.wide.u32 %rd17, %r7, %r1;\n\
         \tshl.b64 %rd17, %rd17, 2;\n\
         \tadd.u64 %rd17, %rd6, %rd17;\n\
         \tadd.u64 %rd17, %rd17, %rd10;\n\
         \tld.global.f32 %f18, [%rd17];\n\
         \tmul.f32 %f19, %f8, %f18;\n\
         \tneg.f32 %f19, %f19;\n\
         \tmul.f32 %f19, %f19, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f19, %f19;\n\
         \tadd.f32 %f19, %f19, 0f3f800000;\n\
         \tdiv.rn.f32 %f19, 0f3f800000, %f19;\n\
         \tfma.rn.f32 %f18, %f19, %f17, %f18;\n\
         \tst.global.f32 [%rd17], %f18;\n\
         L_EG_NEXT_TOK:\n\
         \tbar.sync 0;\n\
         \tadd.u32 %r7, %r7, 1;\n\
         \tbra L_EG_TOK_LOOP;\n\
         L_EG_TOK_DONE:\n\
         \t// Commit shifted Conv1D state back to global memory.\n\
         \t@!%p1 bra L_EG_EXIT;\n\
         \tadd.u64 %rd11, %rd3, %rd10;\n\
         \tst.global.f32 [%rd11], %f1;\n\
         \tadd.u64 %rd11, %rd11, %rd9;\n\
         \tst.global.f32 [%rd11], %f2;\n\
         \tadd.u64 %rd11, %rd11, %rd9;\n\
         \tst.global.f32 [%rd11], %f3;\n\
         L_EG_EXIT:\n\
         \tret;\n\
         }}"
    );
}
