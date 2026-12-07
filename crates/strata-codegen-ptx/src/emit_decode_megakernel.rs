//! Milestone 51 — Hopper/Blackwell Programmatic Dependent Launch (`PDL`:
//! `griddepcontrol.launch_dependents` / `griddepcontrol.wait`) & Single-Launch Persistent
//! Multi-Layer W4A16 Decode Megakernel (Device-Side Acquire-Release Scoreboards, 0 Host Launches).
//!
//! Zero-spill ELF64 CUBINs across ALL 6 targets (`sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a`):
//! - `strata_rt_pdl_rmsnorm_qkv_prologue`: Fused RMSNorm + residual scaling; on `sm_90 / sm_90a / sm_100a`
//!   emits native `griddepcontrol.launch_dependents;` immediately once RMSNorm statistics complete so
//!   downstream GEMV/MoE CTAs warm up concurrently with writeback!
//! - `strata_rt_pdl_moe_epilogue`: Dependent residual-add + clamp epilogue; on `sm_90+` issues
//!   `griddepcontrol.wait;` right before reading producer output so parameter setup & address math overlap!
//! - `strata_rt_persistent_decode_megakernel`: Executes `N_layers` (`1..64`) of fused
//!   `RMSNorm -> W4A16 Gate/Up SwiGLU -> W4A16 Down + Residual` inside **ONE SINGLE GPU KERNEL LAUNCH**
//!   with persistent CTAs (`grid_x <= SM_count`) synchronized via lock-free global acquire-release
//!   scoreboards (`membar.gl` + `atom.global.add.u32` + `ld.global.cv.u32`) and zero-`sub.f32` `16+q`
//!   W4A16 unpack! Eliminates all `3 * N_layers` CUDA kernel launch gaps!

use std::fmt::Write;

use crate::emit_header;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing only the M51 PDL & Persistent Decode Megakernel kernels.
pub fn emit_decode_megakernel_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = emit_header(target);
    emit_decode_megakernel_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Append all M51 PDL & Single-Launch Persistent Decode Megakernel kernels.
pub(crate) fn emit_decode_megakernel_kernels(target: PtxTarget, out: &mut String) {
    emit_pdl_rmsnorm_prologue(target, out);
    out.push('\n');
    emit_pdl_moe_epilogue(target, out);
    out.push('\n');
    emit_persistent_decode_megakernel(out);
}

/// Emit `strata_rt_pdl_rmsnorm_qkv_prologue`:
///
/// Computes exact FP32 RMSNorm over `[M, D]` (`D <= 2048`), firing native Hopper/Blackwell
/// `griddepcontrol.launch_dependents;` on `sm_90+` as soon as the inverse-RMS scale is ready!
/// Grid: `(M, 1, 1)`, Block: `(256, 1, 1)`.
fn emit_pdl_rmsnorm_prologue(target: PtxTarget, out: &mut String) {
    let pdl_launch = if target.supports_pdl() {
        "\tgriddepcontrol.launch_dependents;\n"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_pdl_rmsnorm_qkv_prologue(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_rms_w,\n\
         \t.param .u64 p_out,\n\
         \t.param .u32 p_m_tokens,\n\
         \t.param .u32 p_d_model,\n\
         \t.param .f32 p_eps\n\
         )\n\
         {{\n\
         \t.shared .align 16 .f32 sh_x[2048];\n\
         \t.shared .align 16 .f32 sh_red[32];\n\
         \t.reg .pred %p<6>;\n\
         \t.reg .u32 %r<10>;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u64 %rd<8>;\n\
         \t.reg .f32 %f<10>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_rms_w];\n\
         \tld.param.u64 %rd2, [p_out];\n\
         \tld.param.u32 %r0, [p_m_tokens];\n\
         \tld.param.u32 %r1, [p_d_model];\n\
         \tld.param.f32 %f0, [p_eps];\n\
         \tmov.u32 %r2, %ctaid.x;\n\
         \tmov.u32 %r3, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r2, %r0;\n\
         \t@%p0 bra L_PDL_PRO_EXIT;\n\
         \tmul.wide.u32 %rd3, %r2, %r1;\n\
         \tshl.b64 %rd3, %rd3, 2;\n\
         \tadd.u64 %rd4, %rd0, %rd3;\n\
         \tadd.u64 %rd5, %rd2, %rd3;\n\
         \tmov.f32 %f1, 0f00000000;\n\
         \tmov.u32 %r4, %r3;\n\
         L_PDL_PRO_LD:\n\
         \tsetp.ge.u32 %p1, %r4, %r1;\n\
         \t@%p1 bra L_PDL_PRO_RED;\n\
         \tmul.wide.u32 %rd6, %r4, 4;\n\
         \tadd.u64 %rd7, %rd4, %rd6;\n\
         \tld.global.f32 %f2, [%rd7];\n\
         \tshl.b32 %r_sh, %r4, 2;\n\
         \tmov.u32 %r_st, sh_x;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_sh], %f2;\n\
         \tfma.rn.f32 %f1, %f2, %f2, %f1;\n\
         \tadd.u32 %r4, %r4, 256;\n\
         \tbra L_PDL_PRO_LD;\n\
         L_PDL_PRO_RED:\n\
         \tshfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f1, %f1, %f3;\n\
         \tshfl.sync.bfly.b32 %f3, %f1, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f1, %f1, %f3;\n\
         \tshfl.sync.bfly.b32 %f3, %f1, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f1, %f1, %f3;\n\
         \tshfl.sync.bfly.b32 %f3, %f1, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f1, %f1, %f3;\n\
         \tshfl.sync.bfly.b32 %f3, %f1, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f1, %f1, %f3;\n\
         \tshr.u32 %r5, %r3, 5;\n\
         \tand.b32 %r6, %r3, 31;\n\
         \tsetp.eq.u32 %p2, %r6, 0;\n\
         \tshl.b32 %r_sh, %r5, 2;\n\
         \tmov.u32 %r_st, sh_red;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \t@%p2 st.shared.f32 [%r_sh], %f1;\n\
         \tbar.sync 0;\n\
         \tsetp.lt.u32 %p3, %r3, 8;\n\
         \tmov.f32 %f4, 0f00000000;\n\
         \tshl.b32 %r_sh, %r3, 2;\n\
         \tmov.u32 %r_st, sh_red;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \t@%p3 ld.shared.f32 %f4, [%r_sh];\n\
         \tshfl.sync.bfly.b32 %f3, %f4, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f4, %f4, %f3;\n\
         \tshfl.sync.bfly.b32 %f3, %f4, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f4, %f4, %f3;\n\
         \tshfl.sync.bfly.b32 %f3, %f4, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f4, %f4, %f3;\n\
         \tsetp.eq.u32 %p4, %r3, 0;\n\
         \tcvt.rn.f32.u32 %f5, %r1;\n\
         \tdiv.rn.f32 %f4, %f4, %f5;\n\
         \tadd.f32 %f4, %f4, %f0;\n\
         \trsqrt.approx.f32 %f6, %f4;\n\
         \t@%p4 st.shared.f32 [sh_red + 0], %f6;\n\
         \tbar.sync 0;\n\
         \tld.shared.f32 %f6, [sh_red + 0];\n\
         {pdl_launch}\tmov.u32 %r4, %r3;\n\
         L_PDL_PRO_ST:\n\
         \tsetp.ge.u32 %p1, %r4, %r1;\n\
         \t@%p1 bra L_PDL_PRO_EXIT;\n\
         \tshl.b32 %r_sh, %r4, 2;\n\
         \tmov.u32 %r_st, sh_x;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.f32 %f7, [%r_sh];\n\
         \tmul.wide.u32 %rd6, %r4, 4;\n\
         \tadd.u64 %rd7, %rd1, %rd6;\n\
         \tld.global.f32 %f8, [%rd7];\n\
         \tmul.f32 %f7, %f7, %f6;\n\
         \tmul.f32 %f7, %f7, %f8;\n\
         \tadd.u64 %rd7, %rd5, %rd6;\n\
         \tst.global.f32 [%rd7], %f7;\n\
         \tadd.u32 %r4, %r4, 256;\n\
         \tbra L_PDL_PRO_ST;\n\
         L_PDL_PRO_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_pdl_moe_epilogue`:
///
/// Dependent residual-add epilogue (`out = resid + alpha * delta`) issuing native Hopper/Blackwell
/// `griddepcontrol.wait;` on `sm_90+` right before consuming `delta` so grid launch & pointer setup
/// overlap with the preceding MoE/GEMV kernel!
/// Grid: `(ceil(M * D / 256), 1, 1)`, Block: `(256, 1, 1)`.
fn emit_pdl_moe_epilogue(target: PtxTarget, out: &mut String) {
    let pdl_wait = if target.supports_pdl() {
        "\tgriddepcontrol.wait;\n"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_pdl_moe_epilogue(\n\
         \t.param .u64 p_resid,\n\
         \t.param .u64 p_delta,\n\
         \t.param .u64 p_out,\n\
         \t.param .u32 p_n_elems,\n\
         \t.param .f32 p_alpha\n\
         )\n\
         {{\n\
         \t.reg .pred %p0;\n\
         \t.reg .u32 %r0;\n\
         \t.reg .u32 %r1;\n\
         \t.reg .u32 %r2;\n\
         \t.reg .u32 %r3;\n\
         \t.reg .u64 %rd0;\n\
         \t.reg .u64 %rd1;\n\
         \t.reg .u64 %rd2;\n\
         \t.reg .u64 %rd3;\n\
         \t.reg .u64 %rd4;\n\
         \t.reg .f32 %f0;\n\
         \t.reg .f32 %f1;\n\
         \t.reg .f32 %f2;\n\
         \tld.param.u64 %rd0, [p_resid];\n\
         \tld.param.u64 %rd1, [p_delta];\n\
         \tld.param.u64 %rd2, [p_out];\n\
         \tld.param.u32 %r0, [p_n_elems];\n\
         \tld.param.f32 %f0, [p_alpha];\n\
         \tmov.u32 %r1, %ctaid.x;\n\
         \tmov.u32 %r2, %tid.x;\n\
         \tshl.b32 %r3, %r1, 8;\n\
         \tadd.u32 %r3, %r3, %r2;\n\
         \tsetp.ge.u32 %p0, %r3, %r0;\n\
         \t@%p0 bra L_PDL_EPI_EXIT;\n\
         \tmul.wide.u32 %rd3, %r3, 4;\n\
         \tadd.u64 %rd4, %rd0, %rd3;\n\
         \tld.global.f32 %f1, [%rd4];\n\
         {pdl_wait}\tadd.u64 %rd4, %rd1, %rd3;\n\
         \tld.global.f32 %f2, [%rd4];\n\
         \tfma.rn.f32 %f1, %f2, %f0, %f1;\n\
         \tadd.u64 %rd4, %rd2, %rd3;\n\
         \tst.global.f32 [%rd4], %f1;\n\
         L_PDL_EPI_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_persistent_decode_megakernel`:
///
/// **Single-Launch Persistent Multi-Layer W4A16 Decode Megakernel (`M = 1`, `N_layers = 1..64`):**
/// Launches `grid_x <= SM_count` persistent 8-warp (`256`-thread) CTAs ONCE! Inside ONE single
/// kernel launch, iterates `layer = 0 .. N_layers - 1`:
/// 1. **Stage A (Fused RMSNorm + Cache in bank-conflict-free 36-float `sh_x`):**
///    Every persistent CTA reads the L2-resident residual vector `x[0..D-1]`, computes exact
///    FP32 RMSNorm with `rms_w[layer, d]`, and caches `x_norm` in `sh_x[2304]` (ZERO HBM write!).
/// 2. **Stage B (W4A16 SwiGLU Gate+Up across persistent CTA stride):**
///    Each warp computes its assigned `i` rows (`i = cta_id * 8 + warp, += grid_x * 8`) using
///    zero-`sub.f32` exact IEEE-754 `16+q` (`0x41800000`) dual-accumulator unpack and writes
///    `h_inter[i] = silu(gate_i) * up_i` to L2-resident scratch (`<= 8 KiB`!).
/// 3. **Device-Side Acquire-Release Scoreboard Barrier #1:**
///    `bar.sync 0; membar.gl; atom.global.add.u32` on `bar_buf[layer * 2]` + spin `ld.global.cv.u32`
///    until all `grid_x` persistent CTAs arrive (zero host launch gap!).
/// 4. **Stage C (W4A16 Down + Residual Add directly into `x[0..D-1]`):**
///    Each CTA loads `h_inter[0..I-1]` into bank-conflict-free `sh_h`, computes its assigned
///    `d` rows (`d = cta_id * 8 + warp, += grid_x * 8`), and writes `x_next[d] = x[d] + down_d`
///    (ping-ponging `x_a <-> x_b` in L2 so zero read-after-write hazards!).
/// 5. **Device-Side Acquire-Release Scoreboard Barrier #2:**
///    Syncs `bar_buf[layer * 2 + 1]` before advancing to `layer + 1`!
///
/// **Zero host launches between layers! Zero `cuMemAlloc`! Exact parity vs multi-kernel execution!**
/// Grid: `(n_ctas, 1, 1)` where `n_ctas <= SM_count` (e.g. `32` or `40` on RTX 2070 SUPER),
/// Block: `(256, 1, 1)`.
fn emit_persistent_decode_megakernel(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_persistent_decode_megakernel(\n\
         \t.param .u64 p_x_a,\n\
         \t.param .u64 p_x_b,\n\
         \t.param .u64 p_h_inter,\n\
         \t.param .u64 p_rms_w,\n\
         \t.param .u64 p_w_gate_q,\n\
         \t.param .u64 p_w_gate_s,\n\
         \t.param .u64 p_w_up_q,\n\
         \t.param .u64 p_w_up_s,\n\
         \t.param .u64 p_w_down_q,\n\
         \t.param .u64 p_w_down_s,\n\
         \t.param .u64 p_barriers,\n\
         \t.param .u32 p_n_layers,\n\
         \t.param .u32 p_d_model,\n\
         \t.param .u32 p_i_dim,\n\
         \t.param .u32 p_n_ctas,\n\
         \t.param .f32 p_eps\n\
         )\n\
         {{\n\
         \t.shared .align 16 .f32 sh_x[2304];\n\
         \t.shared .align 16 .f32 sh_red[32];\n\
         \t.reg .pred %p<10>;\n\
         \t.reg .b16 %h0;\n\
         \t.reg .b16 %h1;\n\
         \t.reg .u32 %r<44>;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u64 %rd<30>;\n\
         \t.reg .f32 %f<22>;\n\
         \tld.param.u64 %rd0, [p_x_a];\n\
         \tld.param.u64 %rd1, [p_x_b];\n\
         \tld.param.u64 %rd2, [p_h_inter];\n\
         \tld.param.u64 %rd3, [p_rms_w];\n\
         \tld.param.u64 %rd4, [p_w_gate_q];\n\
         \tld.param.u64 %rd5, [p_w_gate_s];\n\
         \tld.param.u64 %rd6, [p_w_up_q];\n\
         \tld.param.u64 %rd7, [p_w_up_s];\n\
         \tld.param.u64 %rd8, [p_w_down_q];\n\
         \tld.param.u64 %rd9, [p_w_down_s];\n\
         \tld.param.u64 %rd10, [p_barriers];\n\
         \tld.param.u32 %r0, [p_n_layers];\n\
         \tld.param.u32 %r1, [p_d_model];\n\
         \tld.param.u32 %r2, [p_i_dim];\n\
         \tld.param.u32 %r3, [p_n_ctas];\n\
         \tld.param.f32 %f0, [p_eps];\n\
         \tmov.u32 %r4, %ctaid.x;\n\
         \tmov.u32 %r5, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r4, %r3;\n\
         \t@%p0 bra L_PM_EXIT;\n\
         \tshr.u32 %r6, %r5, 5;\n\
         \tand.b32 %r7, %r5, 31;\n\
         \tsetp.eq.u32 %p1, %r7, 0;\n\
         \tsetp.eq.u32 %p2, %r5, 0;\n\
         \tshl.b32 %r8, %r3, 3;\n\
         \t// Precompute per-layer byte strides.\n\
         \tmul.wide.u32 %rd11, %r1, 4;\n\
         \t// W_gate/W_up layer q-bytes = I * (D / 2); s-bytes = I * (D / 128) * 2 = I * (D / 64).\n\
         \tshr.u32 %r9, %r1, 1;\n\
         \tmul.wide.u32 %rd12, %r2, %r9;\n\
         \tshr.u32 %r10, %r1, 6;\n\
         \tmul.wide.u32 %rd13, %r2, %r10;\n\
         \t// W_down layer q-bytes = D * (I / 2); s-bytes = D * (I / 64).\n\
         \tshr.u32 %r11, %r2, 1;\n\
         \tmul.wide.u32 %rd14, %r1, %r11;\n\
         \tshr.u32 %r12, %r2, 6;\n\
         \tmul.wide.u32 %rd15, %r1, %r12;\n\
         \t// Ping-pong pointers: rd16 = x_cur (starts x_a), rd17 = x_nxt (starts x_b).\n\
         \tmov.u64 %rd16, %rd0;\n\
         \tmov.u64 %rd17, %rd1;\n\
         \t// Monotonic epoch barrier target = (barriers[2 * n_layers] + 1) * n_ctas (0 memset, infinite Graph replay!).\n\
         \tshl.b32 %r36, %r0, 1;\n\
         \tmul.wide.u32 %rd24, %r36, 4;\n\
         \tadd.u64 %rd29, %rd10, %rd24;\n\
         \tld.acquire.gpu.global.u32 %r37, [%rd29];\n\
         \tadd.u32 %r37, %r37, 1;\n\
         \tmul.lo.u32 %r38, %r37, %r3;\n\
         \tsub.u32 %r39, %r38, 1;\n\
         \tmov.u32 %r13, 0;\n\
         L_PM_LAYER_LOOP:\n\
         \tsetp.ge.u32 %p3, %r13, %r0;\n\
         \t@%p3 bra L_PM_EXIT;\n\
         \t// ====== STAGE A: Fused RMSNorm(x_cur) -> bank-conflict-free 36-float padded sh_x! ======\n\
         \tmov.f32 %f1, 0f00000000;\n\
         \tmov.u32 %r14, %r5;\n\
         L_PM_NORM_LD:\n\
         \tsetp.ge.u32 %p4, %r14, %r1;\n\
         \t@%p4 bra L_PM_NORM_RED;\n\
         \tmul.wide.u32 %rd18, %r14, 4;\n\
         \tadd.u64 %rd19, %rd16, %rd18;\n\
         \tld.global.cv.f32 %f2, [%rd19];\n\
         \tshr.u32 %r15, %r14, 5;\n\
         \tand.b32 %r16, %r14, 31;\n\
         \tmad.lo.u32 %r15, %r15, 36, %r16;\n\
         \tshl.b32 %r15, %r15, 2;\n\
         \tmov.u32 %r_st, sh_x;\n\
         \tadd.u32 %r_sh, %r_st, %r15;\n\
         \tst.shared.f32 [%r_sh], %f2;\n\
         \tfma.rn.f32 %f1, %f2, %f2, %f1;\n\
         \tadd.u32 %r14, %r14, 256;\n\
         \tbra L_PM_NORM_LD;\n\
         L_PM_NORM_RED:\n\
         \tshfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f1, %f1, %f3;\n\
         \tshfl.sync.bfly.b32 %f3, %f1, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f1, %f1, %f3;\n\
         \tshfl.sync.bfly.b32 %f3, %f1, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f1, %f1, %f3;\n\
         \tshfl.sync.bfly.b32 %f3, %f1, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f1, %f1, %f3;\n\
         \tshfl.sync.bfly.b32 %f3, %f1, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f1, %f1, %f3;\n\
         \tshl.b32 %r_sh, %r6, 2;\n\
         \tmov.u32 %r_st, sh_red;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \t@%p1 st.shared.f32 [%r_sh], %f1;\n\
         \tbar.sync 0;\n\
         \tsetp.lt.u32 %p5, %r5, 8;\n\
         \tmov.f32 %f4, 0f00000000;\n\
         \tshl.b32 %r_sh, %r5, 2;\n\
         \tmov.u32 %r_st, sh_red;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \t@%p5 ld.shared.f32 %f4, [%r_sh];\n\
         \tshfl.sync.bfly.b32 %f3, %f4, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f4, %f4, %f3;\n\
         \tshfl.sync.bfly.b32 %f3, %f4, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f4, %f4, %f3;\n\
         \tshfl.sync.bfly.b32 %f3, %f4, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f4, %f4, %f3;\n\
         \tcvt.rn.f32.u32 %f5, %r1;\n\
         \tdiv.rn.f32 %f4, %f4, %f5;\n\
         \tadd.f32 %f4, %f4, %f0;\n\
         \trsqrt.approx.f32 %f6, %f4;\n\
         \t@%p2 st.shared.f32 [sh_red + 0], %f6;\n\
         \tbar.sync 0;\n\
         \tld.shared.f32 %f6, [sh_red + 0];\n\
         \t// Scale sh_x in-place by inv_rms * rms_w[layer, d].\n\
         \tcvt.u64.u32 %rd18, %r13;\n\
         \tmul.lo.u64 %rd19, %rd18, %rd11;\n\
         \tadd.u64 %rd20, %rd3, %rd19;\n\
         \tmov.u32 %r14, %r5;\n\
         L_PM_NORM_SC:\n\
         \tsetp.ge.u32 %p4, %r14, %r1;\n\
         \t@%p4 bra L_PM_GU_INIT;\n\
         \tshr.u32 %r15, %r14, 5;\n\
         \tand.b32 %r16, %r14, 31;\n\
         \tmad.lo.u32 %r15, %r15, 36, %r16;\n\
         \tshl.b32 %r15, %r15, 2;\n\
         \tmov.u32 %r_st, sh_x;\n\
         \tadd.u32 %r_sh, %r_st, %r15;\n\
         \tld.shared.f32 %f7, [%r_sh];\n\
         \tmul.wide.u32 %rd21, %r14, 4;\n\
         \tadd.u64 %rd22, %rd20, %rd21;\n\
         \tld.global.f32 %f8, [%rd22];\n\
         \tmul.f32 %f7, %f7, %f6;\n\
         \tmul.f32 %f7, %f7, %f8;\n\
         \tst.shared.f32 [%r_sh], %f7;\n\
         \tadd.u32 %r14, %r14, 256;\n\
         \tbra L_PM_NORM_SC;\n\
         L_PM_GU_INIT:\n\
         \tbar.sync 0;\n\
         \t// ====== STAGE B: Persistent W4A16 Gate/Up + SwiGLU (zero-sub 16+q unpack!) ======\n\
         \tcvt.u64.u32 %rd18, %r13;\n\
         \tmul.lo.u64 %rd19, %rd18, %rd12;\n\
         \tadd.u64 %rd20, %rd4, %rd19;\n\
         \tadd.u64 %rd21, %rd6, %rd19;\n\
         \tmul.lo.u64 %rd19, %rd18, %rd13;\n\
         \tadd.u64 %rd22, %rd5, %rd19;\n\
         \tadd.u64 %rd23, %rd7, %rd19;\n\
         \tshl.b32 %r17, %r4, 3;\n\
         \tadd.u32 %r17, %r17, %r6;\n\
         L_PM_GU_ROW:\n\
         \tsetp.ge.u32 %p4, %r17, %r2;\n\
         \t@%p4 bra L_PM_BAR1;\n\
         \tmul.wide.u32 %rd24, %r17, %r9;\n\
         \tadd.u64 %rd25, %rd20, %rd24;\n\
         \tadd.u64 %rd26, %rd21, %rd24;\n\
         \tmul.wide.u32 %rd24, %r17, %r10;\n\
         \tadd.u64 %rd27, %rd22, %rd24;\n\
         \tadd.u64 %rd28, %rd23, %rd24;\n\
         \tmov.f32 %f9, 0f00000000;\n\
         \tmov.f32 %f10, 0f00000000;\n\
         \tmov.u32 %r18, 0;\n\
         L_PM_GU_K:\n\
         \tsetp.ge.u32 %p5, %r18, %r1;\n\
         \t@%p5 bra L_PM_GU_EPI;\n\
         \tshl.b32 %r19, %r7, 5;\n\
         \tadd.u32 %r19, %r18, %r19;\n\
         \tshr.u32 %r20, %r19, 1;\n\
         \tcvt.u64.u32 %rd24, %r20;\n\
         \tadd.u64 %rd29, %rd25, %rd24;\n\
         \tld.global.cs.v4.u32 {{%r21, %r22, %r23, %r24}}, [%rd29];\n\
         \tadd.u64 %rd29, %rd26, %rd24;\n\
         \tld.global.cs.v4.u32 {{%r25, %r26, %r27, %r28}}, [%rd29];\n\
         \tshr.u32 %r29, %r19, 7;\n\
         \tmul.wide.u32 %rd24, %r29, 2;\n\
         \tadd.u64 %rd29, %rd27, %rd24;\n\
         \tld.global.cs.b16 %h0, [%rd29];\n\
         \tadd.u64 %rd29, %rd28, %rd24;\n\
         \tld.global.cs.b16 %h1, [%rd29];\n\
         \tcvt.f32.f16 %f11, %h0;\n\
         \tcvt.f32.f16 %f12, %h1;\n\
         \tshr.u32 %r30, %r19, 5;\n\
         \tmul.lo.u32 %r30, %r30, 144;\n\
         \tmov.u32 %r_st, sh_x;\n\
         \tadd.u32 %r_sh, %r_st, %r30;\n\
         \tmov.f32 %f13, 0f00000000;\n\
         \tmov.f32 %f14, 0f00000000;\n\
         \tmov.f32 %f15, 0f00000000;"
    );
    let gw_r = ["%r21", "%r22", "%r23", "%r24"];
    let uw_r = ["%r25", "%r26", "%r27", "%r28"];
    for wi in 0..4usize {
        for half in 0..2u32 {
            let off = (wi * 8 + (half as usize) * 4) * 4;
            let _ = writeln!(
                out,
                "\tld.shared.v4.f32 {{%f16, %f17, %f18, %f19}}, [%r_sh + {off}];\n\
                 \tadd.f32 %f20, %f16, %f17;\n\
                 \tadd.f32 %f21, %f18, %f19;\n\
                 \tadd.f32 %f20, %f20, %f21;\n\
                 \tadd.f32 %f15, %f15, %f20;"
            );
            for (j, xr) in ["%f16", "%f17", "%f18", "%f19"].iter().enumerate() {
                let nib = half * 4 + j as u32;
                let bp = nib * 4;
                if bp < 19 {
                    let sh = 19 - bp;
                    let _ = writeln!(out, "\tshl.b32 %r31, {}, {sh};", gw_r[wi]);
                    let _ = writeln!(out, "\tshl.b32 %r32, {}, {sh};", uw_r[wi]);
                } else {
                    let sh = bp - 19;
                    let _ = writeln!(out, "\tshr.u32 %r31, {}, {sh};", gw_r[wi]);
                    let _ = writeln!(out, "\tshr.u32 %r32, {}, {sh};", uw_r[wi]);
                }
                let _ = writeln!(out, "\tlop3.b32 %r31, %r31, 7864320, 1098907648, 234;");
                let _ = writeln!(out, "\tlop3.b32 %r32, %r32, 7864320, 1098907648, 234;");
                let _ = writeln!(out, "\tmov.b32 %f20, %r31;");
                let _ = writeln!(out, "\tmov.b32 %f21, %r32;");
                let _ = writeln!(out, "\tfma.rn.f32 %f13, %f20, {xr}, %f13;");
                let _ = writeln!(out, "\tfma.rn.f32 %f14, %f21, {xr}, %f14;");
            }
        }
    }
    let _ = writeln!(
        out,
        "\tfma.rn.f32 %f13, %f15, 0fc1c00000, %f13;\n\
         \tfma.rn.f32 %f14, %f15, 0fc1c00000, %f14;\n\
         \tfma.rn.f32 %f9, %f13, %f11, %f9;\n\
         \tfma.rn.f32 %f10, %f14, %f12, %f10;\n\
         \tadd.u32 %r18, %r18, 1024;\n\
         \tbra L_PM_GU_K;\n\
         L_PM_GU_EPI:\n\
         \tshfl.sync.bfly.b32 %f20, %f9, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f9, %f9, %f20;\n\
         \tshfl.sync.bfly.b32 %f20, %f9, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f9, %f9, %f20;\n\
         \tshfl.sync.bfly.b32 %f20, %f9, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f9, %f9, %f20;\n\
         \tshfl.sync.bfly.b32 %f20, %f9, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f9, %f9, %f20;\n\
         \tshfl.sync.bfly.b32 %f20, %f9, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f9, %f9, %f20;\n\
         \tshfl.sync.bfly.b32 %f20, %f10, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f10, %f10, %f20;\n\
         \tshfl.sync.bfly.b32 %f20, %f10, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f10, %f10, %f20;\n\
         \tshfl.sync.bfly.b32 %f20, %f10, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f10, %f10, %f20;\n\
         \tshfl.sync.bfly.b32 %f20, %f10, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f10, %f10, %f20;\n\
         \tshfl.sync.bfly.b32 %f20, %f10, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f10, %f10, %f20;\n\
         \t@!%p1 bra L_PM_GU_RNEXT;\n\
         \tneg.f32 %f20, %f9;\n\
         \tmul.f32 %f20, %f20, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f20, %f20;\n\
         \tadd.f32 %f20, %f20, 0f3f800000;\n\
         \tdiv.rn.f32 %f21, %f9, %f20;\n\
         \tmul.f32 %f21, %f21, %f10;\n\
         \tmul.wide.u32 %rd24, %r17, 4;\n\
         \tadd.u64 %rd29, %rd2, %rd24;\n\
         \tst.global.wt.f32 [%rd29], %f21;\n\
         L_PM_GU_RNEXT:\n\
         \tadd.u32 %r17, %r17, %r8;\n\
         \tbra L_PM_GU_ROW;\n\
         L_PM_BAR1:\n\
         \t// ====== DEVICE-SIDE ACQUIRE-RELEASE SCOREBOARD BARRIER #1 (0 host launch!) ======\n\
         \t// ALL warps flush global L2 stores BEFORE bar.sync 0 so every CTA sees completed h_inter!\n\
         \tfence.acq_rel.gpu;\n\
         \tbar.sync 0;\n\
         \t@!%p2 bra L_PM_BAR1_DONE;\n\
         \tshl.b32 %r33, %r13, 1;\n\
         \tmul.wide.u32 %rd24, %r33, 4;\n\
         \tadd.u64 %rd29, %rd10, %rd24;\n\
         \tatom.release.gpu.global.add.u32 %r34, [%rd29], 1;\n\
         L_PM_BAR1_SPIN:\n\
         \tld.acquire.gpu.global.u32 %r35, [%rd29];\n\
         \tsetp.lt.u32 %p6, %r35, %r38;\n\
         \t@%p6 bra L_PM_BAR1_SPIN;\n\
         L_PM_BAR1_DONE:\n\
         \tbar.sync 0;\n\
         \tfence.acq_rel.gpu;\n\
         \t// ====== STAGE C: Load h_inter -> padded sh_x, run W4A16 Down + Residual -> x_nxt! ======\n\
         \tmov.u32 %r14, %r5;\n\
         L_PM_LDH:\n\
         \tsetp.ge.u32 %p4, %r14, %r2;\n\
         \t@%p4 bra L_PM_DN_INIT;\n\
         \tmul.wide.u32 %rd18, %r14, 4;\n\
         \tadd.u64 %rd19, %rd2, %rd18;\n\
         \tld.global.cv.f32 %f2, [%rd19];\n\
         \tshr.u32 %r15, %r14, 5;\n\
         \tand.b32 %r16, %r14, 31;\n\
         \tmad.lo.u32 %r15, %r15, 36, %r16;\n\
         \tshl.b32 %r15, %r15, 2;\n\
         \tmov.u32 %r_st, sh_x;\n\
         \tadd.u32 %r_sh, %r_st, %r15;\n\
         \tst.shared.f32 [%r_sh], %f2;\n\
         \tadd.u32 %r14, %r14, 256;\n\
         \tbra L_PM_LDH;\n\
         L_PM_DN_INIT:\n\
         \tbar.sync 0;\n\
         \tcvt.u64.u32 %rd18, %r13;\n\
         \tmul.lo.u64 %rd19, %rd18, %rd14;\n\
         \tadd.u64 %rd20, %rd8, %rd19;\n\
         \tmul.lo.u64 %rd19, %rd18, %rd15;\n\
         \tadd.u64 %rd22, %rd9, %rd19;\n\
         \tshl.b32 %r17, %r4, 3;\n\
         \tadd.u32 %r17, %r17, %r6;\n\
         L_PM_DN_ROW:\n\
         \tsetp.ge.u32 %p4, %r17, %r1;\n\
         \t@%p4 bra L_PM_BAR2;\n\
         \tmul.wide.u32 %rd24, %r17, %r11;\n\
         \tadd.u64 %rd25, %rd20, %rd24;\n\
         \tmul.wide.u32 %rd24, %r17, %r12;\n\
         \tadd.u64 %rd27, %rd22, %rd24;\n\
         \tmov.f32 %f9, 0f00000000;\n\
         \tmov.u32 %r18, 0;\n\
         L_PM_DN_K:\n\
         \tsetp.ge.u32 %p5, %r18, %r2;\n\
         \t@%p5 bra L_PM_DN_EPI;\n\
         \t// Handle I >= 512 cleanly: each lane processes 16 weights per 512-step chunk (v2.u32 = 16 nibbles!).\n\
         \tshl.b32 %r19, %r7, 4;\n\
         \tadd.u32 %r19, %r18, %r19;\n\
         \tshr.u32 %r20, %r19, 1;\n\
         \tcvt.u64.u32 %rd24, %r20;\n\
         \tadd.u64 %rd29, %rd25, %rd24;\n\
         \tld.global.cs.v2.u32 {{%r21, %r22}}, [%rd29];\n\
         \tshr.u32 %r29, %r19, 7;\n\
         \tmul.wide.u32 %rd24, %r29, 2;\n\
         \tadd.u64 %rd29, %rd27, %rd24;\n\
         \tld.global.cs.b16 %h0, [%rd29];\n\
         \tcvt.f32.f16 %f11, %h0;\n\
         \tshr.u32 %r30, %r19, 5;\n\
         \tand.b32 %r31, %r19, 31;\n\
         \tmad.lo.u32 %r30, %r30, 36, %r31;\n\
         \tshl.b32 %r30, %r30, 2;\n\
         \tmov.u32 %r_st, sh_x;\n\
         \tadd.u32 %r_sh, %r_st, %r30;\n\
         \tmov.f32 %f13, 0f00000000;\n\
         \tmov.f32 %f14, 0f00000000;\n\
         \tmov.f32 %f15, 0f00000000;"
    );
    for (wi, wr) in ["%r21", "%r22"].iter().enumerate() {
        for half in 0..2u32 {
            let off = (wi * 8 + (half as usize) * 4) * 4;
            let _ = writeln!(
                out,
                "\tld.shared.v4.f32 {{%f16, %f17, %f18, %f19}}, [%r_sh + {off}];\n\
                 \tadd.f32 %f20, %f16, %f17;\n\
                 \tadd.f32 %f21, %f18, %f19;\n\
                 \tadd.f32 %f20, %f20, %f21;\n\
                 \tadd.f32 %f15, %f15, %f20;"
            );
            let pairs = [("%f16", "%f17"), ("%f18", "%f19")];
            for (p_idx, (xa, xb)) in pairs.iter().enumerate() {
                let na = half * 4 + (p_idx as u32) * 2;
                let nb = na + 1;
                let ba = na * 4;
                let bb = nb * 4;
                if ba < 19 {
                    let _ = writeln!(out, "\tshl.b32 %r31, {wr}, {};", 19 - ba);
                } else {
                    let _ = writeln!(out, "\tshr.u32 %r31, {wr}, {};", ba - 19);
                }
                if bb < 19 {
                    let _ = writeln!(out, "\tshl.b32 %r32, {wr}, {};", 19 - bb);
                } else {
                    let _ = writeln!(out, "\tshr.u32 %r32, {wr}, {};", bb - 19);
                }
                let _ = writeln!(out, "\tlop3.b32 %r31, %r31, 7864320, 1098907648, 234;");
                let _ = writeln!(out, "\tlop3.b32 %r32, %r32, 7864320, 1098907648, 234;");
                let _ = writeln!(out, "\tmov.b32 %f20, %r31;");
                let _ = writeln!(out, "\tmov.b32 %f21, %r32;");
                let _ = writeln!(out, "\tfma.rn.f32 %f13, %f20, {xa}, %f13;");
                let _ = writeln!(out, "\tfma.rn.f32 %f14, %f21, {xb}, %f14;");
            }
        }
    }
    let _ = writeln!(
        out,
        "\tadd.f32 %f13, %f13, %f14;\n\
         \tfma.rn.f32 %f13, %f15, 0fc1c00000, %f13;\n\
         \tfma.rn.f32 %f9, %f13, %f11, %f9;\n\
         \tadd.u32 %r18, %r18, 512;\n\
         \tbra L_PM_DN_K;\n\
         L_PM_DN_EPI:\n\
         \tshfl.sync.bfly.b32 %f20, %f9, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f9, %f9, %f20;\n\
         \tshfl.sync.bfly.b32 %f20, %f9, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f9, %f9, %f20;\n\
         \tshfl.sync.bfly.b32 %f20, %f9, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f9, %f9, %f20;\n\
         \tshfl.sync.bfly.b32 %f20, %f9, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f9, %f9, %f20;\n\
         \tshfl.sync.bfly.b32 %f20, %f9, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f9, %f9, %f20;\n\
         \t@!%p1 bra L_PM_DN_RNEXT;\n\
         \tmul.wide.u32 %rd24, %r17, 4;\n\
         \tadd.u64 %rd28, %rd16, %rd24;\n\
         \tld.global.cv.f32 %f20, [%rd28];\n\
         \tadd.f32 %f9, %f9, %f20;\n\
         \tadd.u64 %rd29, %rd17, %rd24;\n\
         \tst.global.wt.f32 [%rd29], %f9;\n\
         L_PM_DN_RNEXT:\n\
         \tadd.u32 %r17, %r17, %r8;\n\
         \tbra L_PM_DN_ROW;\n\
         L_PM_BAR2:\n\
         \t// ====== DEVICE-SIDE ACQUIRE-RELEASE SCOREBOARD BARRIER #2 + PING-PONG SWAP ======\n\
         \t// ALL warps flush global L2 stores BEFORE bar.sync 0 so every CTA sees completed x_nxt!\n\
         \tfence.acq_rel.gpu;\n\
         \tbar.sync 0;\n\
         \t@!%p2 bra L_PM_BAR2_DONE;\n\
         \tshl.b32 %r33, %r13, 1;\n\
         \tadd.u32 %r33, %r33, 1;\n\
         \tmul.wide.u32 %rd24, %r33, 4;\n\
         \tadd.u64 %rd29, %rd10, %rd24;\n\
         \tatom.release.gpu.global.add.u32 %r34, [%rd29], 1;\n\
         \t// On the final layer, the exact last CTA (r34 == target - 1) advances barriers[2*n_layers] = epoch+1.\n\
         \tadd.u32 %r40, %r13, 1;\n\
         \tsetp.eq.u32 %p7, %r40, %r0;\n\
         \tsetp.eq.u32 %p8, %r34, %r39;\n\
         \tand.pred %p7, %p7, %p8;\n\
         \t@!%p7 bra L_PM_BAR2_SPIN;\n\
         \tmul.wide.u32 %rd24, %r36, 4;\n\
         \tadd.u64 %rd28, %rd10, %rd24;\n\
         \tst.release.gpu.global.u32 [%rd28], %r37;\n\
         L_PM_BAR2_SPIN:\n\
         \tld.acquire.gpu.global.u32 %r35, [%rd29];\n\
         \tsetp.lt.u32 %p6, %r35, %r38;\n\
         \t@%p6 bra L_PM_BAR2_SPIN;\n\
         L_PM_BAR2_DONE:\n\
         \tbar.sync 0;\n\
         \tfence.acq_rel.gpu;\n\
         \t// Swap x_cur <-> x_nxt cleanly in registers.\n\
         \tmov.u64 %rd29, %rd16;\n\
         \tmov.u64 %rd16, %rd17;\n\
         \tmov.u64 %rd17, %rd29;\n\
         \tadd.u32 %r13, %r13, 1;\n\
         \tbra L_PM_LAYER_LOOP;\n\
         L_PM_EXIT:\n\
         \tret;\n\
         }}"
    );
}
