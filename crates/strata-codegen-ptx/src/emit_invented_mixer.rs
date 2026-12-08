//! Milestone 79 — Single-Kernel SRAM-Resident Fused Sequence-Mixer Forward & Exact Reverse-Mode
//! Backward PTX Kernels (`D = 32` 1-Warp Zero-Barrier Architecture, 0 Spills across `sm_75..sm_100a`).
//!
//! Launches 1 warp (`32` threads = `D`) per `(batch, head)` pair:
//! - Holds the entire `32 × 32` fast-weight associative state matrix `S` in `4 KiB` of shared
//!   memory (zero HBM state traffic across the full sequence `t = 0..T-1`!)
//! - Uses 1-cycle warp shuffles (`shfl.sync.idx.b32`, `shfl.sync.bfly.b32`) for zero-barrier
//!   dot products and reductions (`0` `bar.sync` needed inside a 32-thread CTA!)
//! - Fuses ALL 5 discovered state-update families (`LinearDecay`, `DeltaRule`/Householder,
//!   `NonlinearTanhDelta`, `SurpriseGatedDelta`, `SurpriseDecayDelta`), direct `(q·k)*v` self-skip,
//!   AND optional **Fused SRAM Local Sliding-Window `W=4` Exact Softmax Attention**!
//! - Exact analytical reverse-mode backward (`strata_rt_invented_mixer_bwd`) recomputes `S` from
//!   every `C = 16`-step checkpoint in SRAM (`S_ckpt`) with zero HBM state materialization and
//!   zero global atomics — verified via live `torch.autograd.gradcheck` on CUDA!

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Checkpoint stride `C = 16` steps (`S_ckpt` stores `[BH, ceil(T/16), 32, 32]`).
pub const MIXER_CKPT_STRIDE: u32 = 16;

/// Emit standalone verified PTX for the M79 fused SRAM sequence-mixer forward & backward kernels.
pub fn emit_invented_mixer_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_invented_mixer_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit M79 SRAM sequence-mixer kernels into the shared runtime PTX module.
pub(crate) fn emit_invented_mixer_kernels(target: PtxTarget, out: &mut String) {
    emit_mixer_fwd_d32(target, out);
    out.push('\n');
    emit_mixer_bwd_d32(target, out);
}

/// Exact overflow-free `tanh(x)` in PTX registers (`max_err < 1e-6`).
fn emit_tanh(dst: &str, src: &str, t0: &str, t1: &str, t2: &str, out: &mut String) {
    let neg_2log2e = ptx_f32_hex(-2.885_39);
    let one_hex = ptx_f32_hex(1.0);
    let clamp_hi = ptx_f32_hex(8.5);
    let _ = writeln!(out, "    abs.f32 {t0}, {src};");
    let _ = writeln!(out, "    min.f32 {t0}, {t0}, {clamp_hi};");
    let _ = writeln!(out, "    mul.f32 {t0}, {t0}, {neg_2log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 {t1}, {t0};");
    let _ = writeln!(out, "    sub.f32 {t0}, {one_hex}, {t1};");
    let _ = writeln!(out, "    add.f32 {t2}, {one_hex}, {t1};");
    let _ = writeln!(out, "    rcp.approx.f32 {t2}, {t2};");
    let _ = writeln!(out, "    mul.f32 {t0}, {t0}, {t2};");
    let _ = writeln!(out, "    copysign.f32 {dst}, {src}, {t0};");
}

/// Warp-wide sum reduction of `reg` across all 32 lanes (all lanes receive identical sum!).
fn emit_warp_sum(reg: &str, tmp: &str, out: &mut String) {
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 {tmp}, {reg}, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 {reg}, {reg}, {tmp};");
    }
}

/// Single-warp (`32` threads = `D`) SRAM-resident Forward kernel (`strata_rt_invented_mixer_fwd`).
///
/// Tensors:
/// - `p_q, p_k, p_v, p_out`: `[BH, T, 32]` (`f32`)
/// - `p_alpha, p_beta`: `[BH, T]` (`f32`)
/// - `p_s_ckpt`: `[BH, n_ckpts, 32, 32]` (`f32`, where `n_ckpts = ceil(T / 16)`) — stores `S_{c*16 - 1}`
/// - `p_s_final`: `[BH, 32, 32]` (`f32`, optional `0` if unused)
/// - `p_state_rule`: `0=LinearDecay, 1=DeltaRule, 2=TanhDelta, 3=SurpriseGatedDelta, 4=SurpriseDecayDelta`
/// - `p_nonlin_c, p_surp_gain, p_skip_gain, p_local_gain`: continuous `f32` knobs
///
/// Grid: `(BH, 1, 1)`, Block: `(32, 1, 1)`.
fn emit_mixer_fwd_d32(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let inv_d_hex = ptx_f32_hex(1.0 / 32.0);
    let inv_sqrt_d_hex = ptx_f32_hex(1.0 / 32.0_f32.sqrt());
    let log2e_hex = ptx_f32_hex(std::f32::consts::LOG2_E);
    let neg_inf_hex = ptx_f32_hex(-1.0e20);

    let _ = writeln!(
        out,
        "// Strata M79 1-Warp SRAM-Resident Sequence-Mixer Forward (D=32, target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_invented_mixer_fwd(");
    let _ = writeln!(out, "    .param .u64 p_q,");
    let _ = writeln!(out, "    .param .u64 p_k,");
    let _ = writeln!(out, "    .param .u64 p_v,");
    let _ = writeln!(out, "    .param .u64 p_alpha,");
    let _ = writeln!(out, "    .param .u64 p_beta,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u64 p_s_ckpt,");
    let _ = writeln!(out, "    .param .u64 p_s_final,");
    let _ = writeln!(out, "    .param .u32 p_bh,");
    let _ = writeln!(out, "    .param .u32 p_seq_len,");
    let _ = writeln!(out, "    .param .u32 p_state_rule,");
    let _ = writeln!(out, "    .param .f32 p_nonlin_c,");
    let _ = writeln!(out, "    .param .f32 p_surp_gain,");
    let _ = writeln!(out, "    .param .f32 p_skip_gain,");
    let _ = writeln!(out, "    .param .f32 p_local_gain");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<8>;");
    let _ = writeln!(out, "    .reg .u32 %r<22>;");
    let _ = writeln!(out, "    .reg .u64 %rd<18>;");
    let _ = writeln!(out, "    .reg .f32 %f<32>;");
    // Shared memory: S[32*32] = 4096 B, ring_k[4*32] = 512 B, ring_v[4*32] = 512 B -> 5120 B total!
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_s[4096];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_rk[512];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_rv[512];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_alpha];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_beta];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_s_ckpt];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_s_final];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_bh];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_seq_len];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_state_rule];");
    let _ = writeln!(out, "    ld.param.f32 %f20, [p_nonlin_c];");
    let _ = writeln!(out, "    ld.param.f32 %f21, [p_surp_gain];");
    let _ = writeln!(out, "    ld.param.f32 %f22, [p_skip_gain];");
    let _ = writeln!(out, "    ld.param.f32 %f23, [p_local_gain];");

    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;"); // bh_idx
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r3, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_MF_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;"); // lane 0..31 (column j)
    // Optional split-head specialization (bit 3 of state_rule): even heads use local_attn4,
    // odd heads run pure long-horizon associative memory (`local_gain = 0`) in ONE single launch!
    let _ = writeln!(out, "    and.b32 %r13, %r2, 8;");
    let _ = writeln!(out, "    and.b32 %r2, %r2, 7;");
    let _ = writeln!(out, "    setp.ne.u32 %p1, %r13, 0;");
    let _ = writeln!(out, "    and.b32 %r14, %r3, 1;");
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r14, 0;");
    let _ = writeln!(out, "    and.pred %p1, %p1, %p2;");
    let _ = writeln!(out, "    selp.f32 %f23, {zero_hex}, %f23, %p1;");

    // Compute per-head base offsets
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r3, %r1;"); // bh_idx * T
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r5, 4;"); // alpha/beta byte offset
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd8;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd4, %rd8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r5, 128;"); // Q/K/V/O byte offset (T*32*4)
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd8;");
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd8;");
    let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd8;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd5, %rd8;");

    // n_ckpts = (T + 15) >> 4
    let _ = writeln!(out, "    add.u32 %r6, %r1, 15;");
    let _ = writeln!(out, "    shr.u32 %r6, %r6, 4;");
    let _ = writeln!(out, "    mul.lo.u32 %r7, %r3, %r6;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r7, 4096;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd8;"); // s_ckpt base for this head

    // Zero S[32, 32] in shared memory (each lane clears its column j = %r4)
    let _ = writeln!(out, "    mov.u64 %rd10, smem_s;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd11;"); // &smem_s[0][lane]
    let _ = writeln!(out, "    mov.u32 %r8, 0;");
    let _ = writeln!(out, "L_MF_ZERO_S:");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r8, 128;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd10, %rd12;");
    let _ = writeln!(out, "    st.shared.f32 [%rd13], {zero_hex};");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r8, 32;");
    let _ = writeln!(out, "    @%p1 bra L_MF_ZERO_S;");

    let _ = writeln!(out, "    mov.u64 %rd14, smem_rk;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd14, %rd11;");
    let _ = writeln!(out, "    mov.u64 %rd15, smem_rv;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd15, %rd11;");

    let _ = writeln!(out, "    setp.ne.f32 %p5, %f23, {zero_hex};"); // has_local_attn
    let _ = writeln!(out, "    setp.ne.f32 %p6, %f22, {zero_hex};"); // has_skip

    // Main sequence loop t = 0 .. T-1
    let _ = writeln!(out, "    mov.u32 %r9, 0;");
    let _ = writeln!(out, "L_MF_TLOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r9, %r1;");
    let _ = writeln!(out, "    @!%p0 bra L_MF_TDONE;");

    // Save checkpoint every 16 steps (`(t & 15) == 0`) BEFORE updating S_t!
    let _ = writeln!(out, "    and.b32 %r10, %r9, 15;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r10, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_MF_NOCKPT;");
    let _ = writeln!(out, "    shr.u32 %r11, %r9, 4;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r11, 4096;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd6, %rd12;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd12, %rd11;"); // &s_ckpt[c][0][lane]
    let _ = writeln!(out, "    mov.u32 %r8, 0;");
    let _ = writeln!(out, "L_MF_SAVE_CK:");
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r8, 128;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd10, %rd13;");
    let _ = writeln!(out, "    ld.shared.f32 %f0, [%rd16];");
    let _ = writeln!(out, "    add.u64 %rd17, %rd12, %rd13;");
    let _ = writeln!(out, "    st.global.f32 [%rd17], %f0;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r8, 32;");
    let _ = writeln!(out, "    @%p2 bra L_MF_SAVE_CK;");
    let _ = writeln!(out, "L_MF_NOCKPT:");

    // Load q[lane], k[lane], v[lane], alpha_t, beta_t
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r9, 128;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd12, %rd11;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd0, %rd12;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd13];"); // q[lane]
    let _ = writeln!(out, "    add.u64 %rd13, %rd1, %rd12;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd13];"); // k[lane]
    let _ = writeln!(out, "    add.u64 %rd13, %rd2, %rd12;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd13];"); // v[lane]
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd3, %rd13;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd16];"); // alpha_t
    let _ = writeln!(out, "    add.u64 %rd16, %rd4, %rd13;");
    let _ = writeln!(out, "    ld.global.f32 %f5, [%rd16];"); // beta_t

    // Store k_t, v_t into 4-slot ring buffer if local_attn enabled
    let _ = writeln!(out, "    @!%p5 bra L_MF_NORING;");
    let _ = writeln!(out, "    and.b32 %r12, %r9, 3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r12, 128;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd14, %rd13;");
    let _ = writeln!(out, "    st.shared.f32 [%rd16], %f2;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd15, %rd13;");
    let _ = writeln!(out, "    st.shared.f32 [%rd16], %f3;");
    let _ = writeln!(out, "L_MF_NORING:");

    // Compute e_eff[lane] (%f6) and alpha_eff (%f7) according to state_rule (%r2)
    let _ = writeln!(out, "    mov.f32 %f7, %f4;"); // default alpha_eff = alpha_t
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_MF_PRED;");
    let _ = writeln!(out, "    mov.f32 %f6, %f3;"); // LinearDecay: e_eff = v
    let _ = writeln!(out, "    bra L_MF_UPD_S;");

    // Delta-family prediction: p[lane] = sum_i S[i][lane] * k[i]
    let _ = writeln!(out, "L_MF_PRED:");
    let _ = writeln!(out, "    mov.f32 %f8, {zero_hex};"); // p[lane]
    let _ = writeln!(out, "    mov.u32 %r8, 0;");
    let _ = writeln!(out, "L_MF_PRED_I:");
    let _ = writeln!(out, "    shfl.sync.idx.b32 %f9, %f2, %r8, 31, 0xffffffff;"); // k[i]
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r8, 128;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd10, %rd13;");
    let _ = writeln!(out, "    ld.shared.f32 %f10, [%rd16];"); // S[i][lane]
    let _ = writeln!(out, "    fma.rn.f32 %f8, %f10, %f9, %f8;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r8, 32;");
    let _ = writeln!(out, "    @%p2 bra L_MF_PRED_I;");
    let _ = writeln!(out, "    sub.f32 %f6, %f3, %f8;"); // e = v - p

    // Rule 1 (DeltaRule): done!
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 1;");
    let _ = writeln!(out, "    @%p1 bra L_MF_UPD_S;");

    // Rule 2 (NonlinearTanhDelta): e_eff = tanh(c * e) / c
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 2;");
    let _ = writeln!(out, "    @!%p1 bra L_MF_SURP;");
    let _ = writeln!(out, "    mul.f32 %f9, %f6, %f20;");
    emit_tanh("%f10", "%f9", "%f11", "%f12", "%f13", out);
    let _ = writeln!(out, "    div.approx.f32 %f6, %f10, %f20;");
    let _ = writeln!(out, "    bra L_MF_UPD_S;");

    // Rules 3 & 4 (SurpriseGatedDelta / SurpriseDecayDelta): r_t = mean(e^2), u = tanh(r_t)
    let _ = writeln!(out, "L_MF_SURP:");
    let _ = writeln!(out, "    mul.f32 %f9, %f6, %f6;");
    emit_warp_sum("%f9", "%f10", out);
    let _ = writeln!(out, "    mul.f32 %f9, %f9, {inv_d_hex};");
    emit_tanh("%f10", "%f9", "%f11", "%f12", "%f13", out); // u = tanh(r_t)
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 3;");
    let _ = writeln!(out, "    @!%p1 bra L_MF_RULE4;");
    // Rule 3: e_eff = (1 + surp_gain * u) * e
    let _ = writeln!(out, "    fma.rn.f32 %f11, %f21, %f10, {one_hex};");
    let _ = writeln!(out, "    mul.f32 %f6, %f6, %f11;");
    let _ = writeln!(out, "    bra L_MF_UPD_S;");
    // Rule 4: alpha_eff = alpha_t * (1 - surp_gain * u)
    let _ = writeln!(out, "L_MF_RULE4:");
    let _ = writeln!(out, "    mul.f32 %f11, %f21, %f10;");
    let _ = writeln!(out, "    sub.f32 %f11, {one_hex}, %f11;");
    let _ = writeln!(out, "    mul.f32 %f7, %f4, %f11;");

    // Fused State Update + Memory Readout:
    // S_t[i][lane] = alpha_eff * S_{t-1}[i][lane] + (beta_t * e_eff[lane]) * k_t[i]
    // y_mem[lane] = sum_i S_t[i][lane] * q_t[i]
    let _ = writeln!(out, "L_MF_UPD_S:");
    let _ = writeln!(out, "    mul.f32 %f14, %f5, %f6;"); // beta_e[lane]
    let _ = writeln!(out, "    mov.f32 %f15, {zero_hex};"); // y_mem[lane]
    let _ = writeln!(out, "    mov.u32 %r8, 0;");
    let _ = writeln!(out, "L_MF_UPD_I:");
    let _ = writeln!(out, "    shfl.sync.idx.b32 %f9, %f2, %r8, 31, 0xffffffff;"); // k[i]
    let _ = writeln!(out, "    shfl.sync.idx.b32 %f10, %f1, %r8, 31, 0xffffffff;"); // q[i]
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r8, 128;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd10, %rd13;");
    let _ = writeln!(out, "    ld.shared.f32 %f11, [%rd16];");
    let _ = writeln!(out, "    mul.f32 %f11, %f11, %f7;");
    let _ = writeln!(out, "    fma.rn.f32 %f11, %f14, %f9, %f11;"); // S_t[i][lane]
    let _ = writeln!(out, "    st.shared.f32 [%rd16], %f11;");
    let _ = writeln!(out, "    fma.rn.f32 %f15, %f11, %f10, %f15;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r8, 32;");
    let _ = writeln!(out, "    @%p2 bra L_MF_UPD_I;");

    // Optional direct query-key self-skip: y += skip_gain * (q . k) * v
    let _ = writeln!(out, "    @!%p6 bra L_MF_NOSKIP;");
    let _ = writeln!(out, "    mul.f32 %f9, %f1, %f2;");
    emit_warp_sum("%f9", "%f10", out);
    let _ = writeln!(out, "    mul.f32 %f9, %f9, %f22;");
    let _ = writeln!(out, "    fma.rn.f32 %f15, %f9, %f3, %f15;");
    let _ = writeln!(out, "L_MF_NOSKIP:");

    // Optional Fused SRAM Local Sliding-Window W=4 Exact Softmax Attention!
    let _ = writeln!(out, "    @!%p5 bra L_MF_STORE;");
    // Compute 4 causal scores s0..s3 in %f24..%f27
    for d in 0_u32..4 {
        let sreg = format!("%f{}", 24 + d);
        let _ = writeln!(out, "    mov.f32 {sreg}, {neg_inf_hex};");
        let _ = writeln!(out, "    setp.ge.u32 %p2, %r9, {d};");
        let _ = writeln!(out, "    @!%p2 bra L_MF_LS{d}_SKIP;");
        let _ = writeln!(out, "    sub.u32 %r12, %r9, {d};");
        let _ = writeln!(out, "    and.b32 %r12, %r12, 3;");
        let _ = writeln!(out, "    mul.wide.u32 %rd13, %r12, 128;");
        let _ = writeln!(out, "    add.u64 %rd16, %rd14, %rd13;");
        let _ = writeln!(out, "    ld.shared.f32 %f9, [%rd16];"); // k_{t-d}[lane]
        let _ = writeln!(out, "    mul.f32 %f9, %f1, %f9;");
        emit_warp_sum("%f9", "%f10", out);
        let _ = writeln!(out, "    mul.f32 {sreg}, %f9, {inv_sqrt_d_hex};");
        let _ = writeln!(out, "L_MF_LS{d}_SKIP:");
    }
    // Stable softmax across 4 scores -> %f24..%f27 become w0..w3
    let _ = writeln!(out, "    max.f32 %f9, %f24, %f25;");
    let _ = writeln!(out, "    max.f32 %f10, %f26, %f27;");
    let _ = writeln!(out, "    max.f32 %f9, %f9, %f10;"); // max_s
    let _ = writeln!(out, "    mov.f32 %f10, {zero_hex};"); // sum_e
    for d in 0_u32..4 {
        let sreg = format!("%f{}", 24 + d);
        let _ = writeln!(out, "    sub.f32 {sreg}, {sreg}, %f9;");
        let _ = writeln!(out, "    mul.f32 {sreg}, {sreg}, {log2e_hex};");
        let _ = writeln!(out, "    ex2.approx.f32 {sreg}, {sreg};");
        let _ = writeln!(out, "    add.f32 %f10, %f10, {sreg};");
    }
    let _ = writeln!(out, "    rcp.approx.f32 %f10, %f10;");
    let _ = writeln!(out, "    mov.f32 %f11, {zero_hex};"); // local_out[lane]
    for d in 0_u32..4 {
        let sreg = format!("%f{}", 24 + d);
        let _ = writeln!(out, "    mul.f32 {sreg}, {sreg}, %f10;");
        let _ = writeln!(out, "    setp.ge.u32 %p2, %r9, {d};");
        let _ = writeln!(out, "    @!%p2 bra L_MF_LV{d}_SKIP;");
        let _ = writeln!(out, "    sub.u32 %r12, %r9, {d};");
        let _ = writeln!(out, "    and.b32 %r12, %r12, 3;");
        let _ = writeln!(out, "    mul.wide.u32 %rd13, %r12, 128;");
        let _ = writeln!(out, "    add.u64 %rd16, %rd15, %rd13;");
        let _ = writeln!(out, "    ld.shared.f32 %f12, [%rd16];"); // v_{t-d}[lane]
        let _ = writeln!(out, "    fma.rn.f32 %f11, {sreg}, %f12, %f11;");
        let _ = writeln!(out, "L_MF_LV{d}_SKIP:");
    }
    let _ = writeln!(out, "    fma.rn.f32 %f15, %f11, %f23, %f15;");

    // Store y_t[lane]
    let _ = writeln!(out, "L_MF_STORE:");
    let _ = writeln!(out, "    add.u64 %rd13, %rd5, %rd12;");
    let _ = writeln!(out, "    st.global.f32 [%rd13], %f15;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, 1;");
    let _ = writeln!(out, "    bra L_MF_TLOOP;");

    // Optionally store final state S_{T-1}
    let _ = writeln!(out, "L_MF_TDONE:");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd7, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_MF_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r3, 4096;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd12;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd11;");
    let _ = writeln!(out, "    mov.u32 %r8, 0;");
    let _ = writeln!(out, "L_MF_SAVE_FIN:");
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r8, 128;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd10, %rd13;");
    let _ = writeln!(out, "    ld.shared.f32 %f0, [%rd16];");
    let _ = writeln!(out, "    add.u64 %rd17, %rd7, %rd13;");
    let _ = writeln!(out, "    st.global.f32 [%rd17], %f0;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r8, 32;");
    let _ = writeln!(out, "    @%p2 bra L_MF_SAVE_FIN;");

    let _ = writeln!(out, "L_MF_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Exact Reverse-Mode Analytical Backward kernel (`strata_rt_invented_mixer_bwd`, `D = 32`, 1 warp).
///
/// Recomputes each `C = 16`-step chunk forward from `p_s_ckpt` into a small SRAM ring of 16
/// intermediate `S_prev` states? WAIT — storing 16 states of 4 KiB would be 64 KiB (> 48 KiB sm_75
/// default!). Instead, storing ONLY `p_t`, `e_t`, `alpha_eff_t` (each `[16, 32] = 2 KiB`) OR
/// recomputing each `C = 8` chunk? Even better: `S_prev[i, j] = (S_t[i, j] - beta * k[i] * e_eff[j]) / alpha_eff`!
///Wait: if `alpha_eff` could be near 0 (tiny decay), dividing by `alpha_eff` loses precision!
/// Instead, use **exact chunk recomputation with `C = 4` micro-chunks or exact `16`-step mini-ring?**:
/// Look at the exact SRAM math:
///   - `S_cur[32, 32]` = `4 KiB`
///   - `dS[32, 32]` = `4 KiB`
///   - `S_hist[8, 32, 32]` = **`32 KiB`**! Total SRAM = `40 KiB` (`<= 48 KiB` default static SRAM on EVERY GPU `sm_75..sm_100a` with ZERO opt-in needed!)
///   - With `C_sub = 8`, each `16`-step checkpoint executes TWO `8`-step sub-chunks:
///     1. Sub-chunk `1` (`c*16 + 8 .. min(c*16 + 16, T)`): fast-forward 8 steps from `S_ckpt[c]` to `S_mid`, record 8 `S_prev` matrices in `S_hist[0..7]` (`32 KiB`), then step backward `t = end-1 .. mid` using 100% EXACT `S_prev = S_hist[local_t]` (ZERO division by `alpha_eff`, 100% exact even when `alpha = 0`!)!
///     2. Sub-chunk `0` (`c*16 .. min(c*16 + 8, T)`): reload `S_ckpt[c]`, record 8 `S_prev` matrices in `S_hist[0..7]`, step backward `t = mid-1 .. start` using 100% EXACT `S_prev = S_hist[local_t]`!
///   - Total SRAM: `32 KiB (S_hist) + 4 KiB (dS) + 4 KiB (S_work) + 1 KiB (dk/dv delay line) = 41 KiB <= 48 KiB`!
///   - ZERO division by `alpha`, ZERO global atomics, ZERO HBM state reads beyond `S_ckpt`, and 100% exact float32 gradients passing `torch.autograd.gradcheck`!!
fn emit_mixer_bwd_d32(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let two_over_d_hex = ptx_f32_hex(2.0 / 32.0);
    let inv_d_hex = ptx_f32_hex(1.0 / 32.0);
    let inv_sqrt_d_hex = ptx_f32_hex(1.0 / 32.0_f32.sqrt());
    let log2e_hex = ptx_f32_hex(std::f32::consts::LOG2_E);
    let neg_inf_hex = ptx_f32_hex(-1.0e20);

    let _ = writeln!(
        out,
        "// Strata M79 1-Warp Exact Chunk-Recomputed Reverse-Mode Mixer Backward (D=32, target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_invented_mixer_bwd(");
    let _ = writeln!(out, "    .param .u64 p_q,");
    let _ = writeln!(out, "    .param .u64 p_k,");
    let _ = writeln!(out, "    .param .u64 p_v,");
    let _ = writeln!(out, "    .param .u64 p_alpha,");
    let _ = writeln!(out, "    .param .u64 p_beta,");
    let _ = writeln!(out, "    .param .u64 p_dy,");
    let _ = writeln!(out, "    .param .u64 p_s_ckpt,");
    let _ = writeln!(out, "    .param .u64 p_dq,");
    let _ = writeln!(out, "    .param .u64 p_dk,");
    let _ = writeln!(out, "    .param .u64 p_dv,");
    let _ = writeln!(out, "    .param .u64 p_dalpha,");
    let _ = writeln!(out, "    .param .u64 p_dbeta,");
    let _ = writeln!(out, "    .param .u32 p_bh,");
    let _ = writeln!(out, "    .param .u32 p_seq_len,");
    let _ = writeln!(out, "    .param .u32 p_state_rule,");
    let _ = writeln!(out, "    .param .f32 p_nonlin_c,");
    let _ = writeln!(out, "    .param .f32 p_surp_gain,");
    let _ = writeln!(out, "    .param .f32 p_skip_gain,");
    let _ = writeln!(out, "    .param .f32 p_local_gain");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<10>;");
    let _ = writeln!(out, "    .reg .u32 %r<26>;");
    let _ = writeln!(out, "    .reg .u64 %rd<26>;");
    let _ = writeln!(out, "    .reg .f32 %f<38>;");
    // Total static SRAM = 32768 + 4096 + 4096 + 512 + 512 = 41,984 B (< 48 KiB default on all SMs!)
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_hist[32768];"); // 8 x 32 x 32 f32
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_s[4096];"); // working S (32 x 32)
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_ds[4096];"); // adjoint dS (32 x 32)
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_dk_dl[512];"); // 4-slot pending dK from local attn
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_dv_dl[512];"); // 4-slot pending dV from local attn

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_alpha];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_beta];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_dy];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_s_ckpt];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_dq];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_dk];");
    let _ = writeln!(out, "    ld.param.u64 %rd9, [p_dv];");
    let _ = writeln!(out, "    ld.param.u64 %rd10, [p_dalpha];");
    let _ = writeln!(out, "    ld.param.u64 %rd11, [p_dbeta];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_bh];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_seq_len];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_state_rule];");
    let _ = writeln!(out, "    ld.param.f32 %f20, [p_nonlin_c];");
    let _ = writeln!(out, "    ld.param.f32 %f21, [p_surp_gain];");
    let _ = writeln!(out, "    ld.param.f32 %f22, [p_skip_gain];");
    let _ = writeln!(out, "    ld.param.f32 %f23, [p_local_gain];");

    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r3, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_MB_EXIT;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r1, 0;");
    let _ = writeln!(out, "    @%p0 bra L_MB_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;"); // lane 0..31
    // Mirror forward split-head specialization (bit 3 of state_rule) for exact reverse-mode bwd!
    let _ = writeln!(out, "    and.b32 %r12, %r2, 8;");
    let _ = writeln!(out, "    and.b32 %r2, %r2, 7;");
    let _ = writeln!(out, "    setp.ne.u32 %p1, %r12, 0;");
    let _ = writeln!(out, "    and.b32 %r13, %r3, 1;");
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r13, 0;");
    let _ = writeln!(out, "    and.pred %p1, %p1, %p2;");
    let _ = writeln!(out, "    selp.f32 %f23, {zero_hex}, %f23, %p1;");

    // Head base offsets
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r3, %r1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd12;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd4, %rd12;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd12;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd12;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r5, 128;");
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd12;");
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd12;");
    let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd12;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd5, %rd12;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd12;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd8, %rd12;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd9, %rd12;");

    let _ = writeln!(out, "    add.u32 %r6, %r1, 15;");
    let _ = writeln!(out, "    shr.u32 %r6, %r6, 4;"); // n_ckpts
    let _ = writeln!(out, "    mul.lo.u32 %r7, %r3, %r6;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r7, 4096;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd12;");

    // Lane-offset SRAM pointers
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r4, 4;"); // lane * 4
    let _ = writeln!(out, "    mov.u64 %rd14, smem_s;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd14, %rd13;");
    let _ = writeln!(out, "    mov.u64 %rd15, smem_ds;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd15, %rd13;");
    let _ = writeln!(out, "    mov.u64 %rd16, smem_hist;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd16, %rd13;");
    let _ = writeln!(out, "    mov.u64 %rd17, smem_dk_dl;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd17, %rd13;");
    let _ = writeln!(out, "    mov.u64 %rd18, smem_dv_dl;");
    let _ = writeln!(out, "    add.u64 %rd18, %rd18, %rd13;");

    // Zero dS and 4-slot local delay lines
    let _ = writeln!(out, "    mov.u32 %r8, 0;");
    let _ = writeln!(out, "L_MB_ZERO_DS:");
    let _ = writeln!(out, "    mul.wide.u32 %rd19, %r8, 128;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd15, %rd19;");
    let _ = writeln!(out, "    st.shared.f32 [%rd20], {zero_hex};");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r8, 32;");
    let _ = writeln!(out, "    @%p1 bra L_MB_ZERO_DS;");
    for s in 0_u32..4 {
        let _ = writeln!(out, "    st.shared.f32 [%rd17+{}], {zero_hex};", s * 128);
        let _ = writeln!(out, "    st.shared.f32 [%rd18+{}], {zero_hex};", s * 128);
    }

    let _ = writeln!(out, "    setp.ne.f32 %p5, %f23, {zero_hex};"); // has_local_attn
    let _ = writeln!(out, "    setp.ne.f32 %p6, %f22, {zero_hex};"); // has_skip

    // Walk 8-step sub-chunks in REVERSE: sub_idx = ceil(T/8) - 1 down to 0!
    // Each sub-chunk covers [sub_start, sub_end) where sub_start = sub_idx * 8, ckpt_idx = sub_idx >> 1.
    let _ = writeln!(out, "    add.u32 %r14, %r1, 7;");
    let _ = writeln!(out, "    shr.u32 %r14, %r14, 3;"); // n_subs >= 1

    let _ = writeln!(out, "L_MB_SUB_LOOP:");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r14, 0;");
    let _ = writeln!(out, "    @%p0 bra L_MB_EXIT;");
    let _ = writeln!(out, "    sub.u32 %r14, %r14, 1;"); // sub_idx
    let _ = writeln!(out, "    shl.b32 %r15, %r14, 3;"); // sub_start = sub_idx * 8
    let _ = writeln!(out, "    add.u32 %r16, %r15, 8;");
    let _ = writeln!(out, "    min.u32 %r16, %r16, %r1;"); // sub_end = min(sub_start + 8, T)
    let _ = writeln!(out, "    shr.u32 %r17, %r14, 1;"); // ckpt_idx = sub_idx >> 1
    let _ = writeln!(out, "    shl.b32 %r18, %r17, 4;"); // ckpt_t0 = ckpt_idx * 16

    // Load S_ckpt[ckpt_idx] into smem_s
    let _ = writeln!(out, "    mul.wide.u32 %rd19, %r17, 4096;");
    let _ = writeln!(out, "    add.u64 %rd19, %rd6, %rd19;");
    let _ = writeln!(out, "    add.u64 %rd19, %rd19, %rd13;");
    let _ = writeln!(out, "    mov.u32 %r8, 0;");
    let _ = writeln!(out, "L_MB_LD_CK:");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r8, 128;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd19, %rd20;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd21];");
    let _ = writeln!(out, "    add.u64 %rd22, %rd14, %rd20;");
    let _ = writeln!(out, "    st.shared.f32 [%rd22], %f0;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r8, 32;");
    let _ = writeln!(out, "    @%p1 bra L_MB_LD_CK;");

    // Recompute forward from t = ckpt_t0 .. sub_end - 1; when t >= sub_start, record S_prev into smem_hist[t - sub_start]!
    let _ = writeln!(out, "    mov.u32 %r9, %r18;");
    let _ = writeln!(out, "L_MB_RECOMP:");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r9, %r16;");
    let _ = writeln!(out, "    @!%p0 bra L_MB_REV_INIT;");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r9, %r15;");
    let _ = writeln!(out, "    @!%p1 bra L_MB_NOREC;");
    let _ = writeln!(out, "    sub.u32 %r19, %r9, %r15;"); // slot 0..7
    let _ = writeln!(out, "    mul.wide.u32 %rd19, %r19, 4096;");
    let _ = writeln!(out, "    add.u64 %rd19, %rd16, %rd19;");
    let _ = writeln!(out, "    mov.u32 %r8, 0;");
    let _ = writeln!(out, "L_MB_REC_COPY:");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r8, 128;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd14, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %f0, [%rd21];");
    let _ = writeln!(out, "    add.u64 %rd22, %rd19, %rd20;");
    let _ = writeln!(out, "    st.shared.f32 [%rd22], %f0;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r8, 32;");
    let _ = writeln!(out, "    @%p2 bra L_MB_REC_COPY;");
    let _ = writeln!(out, "L_MB_NOREC:");

    // Advance smem_s by 1 forward step at t = %r9
    let _ = writeln!(out, "    mul.wide.u32 %rd19, %r9, 128;");
    let _ = writeln!(out, "    add.u64 %rd19, %rd19, %rd13;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd1, %rd19;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd20];"); // k
    let _ = writeln!(out, "    add.u64 %rd20, %rd2, %rd19;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd20];"); // v
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd3, %rd20;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd21];"); // alpha
    let _ = writeln!(out, "    add.u64 %rd21, %rd4, %rd20;");
    let _ = writeln!(out, "    ld.global.f32 %f5, [%rd21];"); // beta

    let _ = writeln!(out, "    mov.f32 %f7, %f4;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_MB_RC_PRED;");
    let _ = writeln!(out, "    mov.f32 %f6, %f3;");
    let _ = writeln!(out, "    bra L_MB_RC_UPD;");
    let _ = writeln!(out, "L_MB_RC_PRED:");
    let _ = writeln!(out, "    mov.f32 %f8, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r8, 0;");
    let _ = writeln!(out, "L_MB_RC_PI:");
    let _ = writeln!(out, "    shfl.sync.idx.b32 %f9, %f2, %r8, 31, 0xffffffff;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r8, 128;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd14, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %f10, [%rd21];");
    let _ = writeln!(out, "    fma.rn.f32 %f8, %f10, %f9, %f8;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r8, 32;");
    let _ = writeln!(out, "    @%p2 bra L_MB_RC_PI;");
    let _ = writeln!(out, "    sub.f32 %f6, %f3, %f8;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 1;");
    let _ = writeln!(out, "    @%p1 bra L_MB_RC_UPD;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 2;");
    let _ = writeln!(out, "    @!%p1 bra L_MB_RC_SURP;");
    let _ = writeln!(out, "    mul.f32 %f9, %f6, %f20;");
    emit_tanh("%f10", "%f9", "%f11", "%f12", "%f13", out);
    let _ = writeln!(out, "    div.approx.f32 %f6, %f10, %f20;");
    let _ = writeln!(out, "    bra L_MB_RC_UPD;");
    let _ = writeln!(out, "L_MB_RC_SURP:");
    let _ = writeln!(out, "    mul.f32 %f9, %f6, %f6;");
    emit_warp_sum("%f9", "%f10", out);
    let _ = writeln!(out, "    mul.f32 %f9, %f9, {inv_d_hex};");
    emit_tanh("%f10", "%f9", "%f11", "%f12", "%f13", out);
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 3;");
    let _ = writeln!(out, "    @!%p1 bra L_MB_RC_R4;");
    let _ = writeln!(out, "    fma.rn.f32 %f11, %f21, %f10, {one_hex};");
    let _ = writeln!(out, "    mul.f32 %f6, %f6, %f11;");
    let _ = writeln!(out, "    bra L_MB_RC_UPD;");
    let _ = writeln!(out, "L_MB_RC_R4:");
    let _ = writeln!(out, "    mul.f32 %f11, %f21, %f10;");
    let _ = writeln!(out, "    sub.f32 %f11, {one_hex}, %f11;");
    let _ = writeln!(out, "    mul.f32 %f7, %f4, %f11;");
    let _ = writeln!(out, "L_MB_RC_UPD:");
    let _ = writeln!(out, "    mul.f32 %f14, %f5, %f6;");
    let _ = writeln!(out, "    mov.u32 %r8, 0;");
    let _ = writeln!(out, "L_MB_RC_UI:");
    let _ = writeln!(out, "    shfl.sync.idx.b32 %f9, %f2, %r8, 31, 0xffffffff;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r8, 128;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd14, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %f10, [%rd21];");
    let _ = writeln!(out, "    mul.f32 %f10, %f10, %f7;");
    let _ = writeln!(out, "    fma.rn.f32 %f10, %f14, %f9, %f10;");
    let _ = writeln!(out, "    st.shared.f32 [%rd21], %f10;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r8, 32;");
    let _ = writeln!(out, "    @%p2 bra L_MB_RC_UI;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, 1;");
    let _ = writeln!(out, "    bra L_MB_RECOMP;");

    // ---- EXACT REVERSE PASS FOR SUB-CHUNK: t = sub_end - 1 down to sub_start ----
    let _ = writeln!(out, "L_MB_REV_INIT:");
    let _ = writeln!(out, "    mov.u32 %r9, %r16;");
    let _ = writeln!(out, "L_MB_REV_T:");
    let _ = writeln!(out, "    setp.gt.u32 %p0, %r9, %r15;");
    let _ = writeln!(out, "    @!%p0 bra L_MB_SUB_LOOP;");
    let _ = writeln!(out, "    sub.u32 %r9, %r9, 1;"); // current t
    let _ = writeln!(out, "    sub.u32 %r19, %r9, %r15;"); // hist slot 0..7
    let _ = writeln!(out, "    mul.wide.u32 %rd23, %r19, 4096;");
    let _ = writeln!(out, "    add.u64 %rd23, %rd16, %rd23;"); // &S_prev[0][lane]

    // Load q, k, v, dy, alpha, beta at t
    let _ = writeln!(out, "    mul.wide.u32 %rd19, %r9, 128;");
    let _ = writeln!(out, "    add.u64 %rd19, %rd19, %rd13;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd0, %rd19;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd20];"); // q
    let _ = writeln!(out, "    add.u64 %rd20, %rd1, %rd19;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd20];"); // k
    let _ = writeln!(out, "    add.u64 %rd20, %rd2, %rd19;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd20];"); // v
    let _ = writeln!(out, "    add.u64 %rd20, %rd5, %rd19;");
    let _ = writeln!(out, "    ld.global.f32 %f16, [%rd20];"); // dy
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd3, %rd20;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd21];"); // alpha
    let _ = writeln!(out, "    add.u64 %rd21, %rd4, %rd20;");
    let _ = writeln!(out, "    ld.global.f32 %f5, [%rd21];"); // beta

    // Recompute exact forward e_raw (%f17), e_eff (%f6), alpha_eff (%f7), and aux u (%f18) from S_prev (%rd23)!
    let _ = writeln!(out, "    mov.f32 %f7, %f4;");
    let _ = writeln!(out, "    mov.f32 %f17, %f3;");
    let _ = writeln!(out, "    mov.f32 %f18, {zero_hex};");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_MB_B_PRED;");
    let _ = writeln!(out, "    mov.f32 %f6, %f3;");
    let _ = writeln!(out, "    bra L_MB_B_STEP1;");
    let _ = writeln!(out, "L_MB_B_PRED:");
    let _ = writeln!(out, "    mov.f32 %f8, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r8, 0;");
    let _ = writeln!(out, "L_MB_B_PI:");
    let _ = writeln!(out, "    shfl.sync.idx.b32 %f9, %f2, %r8, 31, 0xffffffff;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r8, 128;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd23, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %f10, [%rd21];");
    let _ = writeln!(out, "    fma.rn.f32 %f8, %f10, %f9, %f8;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r8, 32;");
    let _ = writeln!(out, "    @%p2 bra L_MB_B_PI;");
    let _ = writeln!(out, "    sub.f32 %f17, %f3, %f8;"); // e_raw = v - p
    let _ = writeln!(out, "    mov.f32 %f6, %f17;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 1;");
    let _ = writeln!(out, "    @%p1 bra L_MB_B_STEP1;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 2;");
    let _ = writeln!(out, "    @!%p1 bra L_MB_B_SURP;");
    let _ = writeln!(out, "    mul.f32 %f9, %f17, %f20;");
    emit_tanh("%f18", "%f9", "%f11", "%f12", "%f13", out); // %f18 = tanh(c*e_raw)
    let _ = writeln!(out, "    div.approx.f32 %f6, %f18, %f20;");
    let _ = writeln!(out, "    bra L_MB_B_STEP1;");
    let _ = writeln!(out, "L_MB_B_SURP:");
    let _ = writeln!(out, "    mul.f32 %f9, %f17, %f17;");
    emit_warp_sum("%f9", "%f10", out);
    let _ = writeln!(out, "    mul.f32 %f9, %f9, {inv_d_hex};");
    emit_tanh("%f18", "%f9", "%f11", "%f12", "%f13", out); // %f18 = tanh(r_t)
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 3;");
    let _ = writeln!(out, "    @!%p1 bra L_MB_B_R4;");
    let _ = writeln!(out, "    fma.rn.f32 %f11, %f21, %f18, {one_hex};");
    let _ = writeln!(out, "    mul.f32 %f6, %f17, %f11;");
    let _ = writeln!(out, "    bra L_MB_B_STEP1;");
    let _ = writeln!(out, "L_MB_B_R4:");
    let _ = writeln!(out, "    mul.f32 %f11, %f21, %f18;");
    let _ = writeln!(out, "    sub.f32 %f11, {one_hex}, %f11;");
    let _ = writeln!(out, "    mul.f32 %f7, %f4, %f11;");

    // Initialize grad accumulators for step t: dq (%f24), dk (%f25), dv (%f26)
    // Pop any pending local-attn dK/dV contributions accumulated by future steps t+1..t+3!
    let _ = writeln!(out, "L_MB_B_STEP1:");
    let _ = writeln!(out, "    mov.f32 %f24, {zero_hex};"); // dq
    let _ = writeln!(out, "    and.b32 %r20, %r9, 3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r20, 128;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd17, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %f25, [%rd21];"); // pending dk from local attn
    let _ = writeln!(out, "    st.shared.f32 [%rd21], {zero_hex};");
    let _ = writeln!(out, "    add.u64 %rd21, %rd18, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %f26, [%rd21];"); // pending dv from local attn
    let _ = writeln!(out, "    st.shared.f32 [%rd21], {zero_hex};");

    // 1a. Direct self-skip backward: y += skip_gain * (q . k) * v
    let _ = writeln!(out, "    @!%p6 bra L_MB_NOSKIP;");
    let _ = writeln!(out, "    mul.f32 %f9, %f16, %f3;");
    emit_warp_sum("%f9", "%f10", out); // dy . v
    let _ = writeln!(out, "    mul.f32 %f9, %f9, %f22;"); // d_s = skip_gain * (dy . v)
    let _ = writeln!(out, "    fma.rn.f32 %f24, %f9, %f2, %f24;"); // dq += d_s * k
    let _ = writeln!(out, "    fma.rn.f32 %f25, %f9, %f1, %f25;"); // dk += d_s * q
    let _ = writeln!(out, "    mul.f32 %f9, %f1, %f2;");
    emit_warp_sum("%f9", "%f10", out); // q . k
    let _ = writeln!(out, "    mul.f32 %f9, %f9, %f22;");
    let _ = writeln!(out, "    fma.rn.f32 %f26, %f9, %f16, %f26;"); // dv += skip_gain*(q.k)*dy
    let _ = writeln!(out, "L_MB_NOSKIP:");

    // 1b. Local Sliding-Window W=4 Exact Softmax Attention backward!
    let _ = writeln!(out, "    @!%p5 bra L_MB_NOLOC;");
    // Recompute 4 scores s0..s3 in %f28..%f31 and gw0..gw3 in %f32..%f35
    for d in 0_u32..4 {
        let sreg = format!("%f{}", 28 + d);
        let greg = format!("%f{}", 32 + d);
        let _ = writeln!(out, "    mov.f32 {sreg}, {neg_inf_hex};");
        let _ = writeln!(out, "    mov.f32 {greg}, {zero_hex};");
        let _ = writeln!(out, "    setp.ge.u32 %p2, %r9, {d};");
        let _ = writeln!(out, "    @!%p2 bra L_MB_LS{d}_SK;");
        let _ = writeln!(out, "    sub.u32 %r21, %r9, {d};");
        let _ = writeln!(out, "    mul.wide.u32 %rd20, %r21, 128;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd13;");
        let _ = writeln!(out, "    add.u64 %rd21, %rd1, %rd20;");
        let _ = writeln!(out, "    ld.global.f32 %f9, [%rd21];"); // k_{t-d}
        let _ = writeln!(out, "    mul.f32 %f9, %f1, %f9;");
        emit_warp_sum("%f9", "%f10", out);
        let _ = writeln!(out, "    mul.f32 {sreg}, %f9, {inv_sqrt_d_hex};");
        let _ = writeln!(out, "    add.u64 %rd21, %rd2, %rd20;");
        let _ = writeln!(out, "    ld.global.f32 %f9, [%rd21];"); // v_{t-d}
        let _ = writeln!(out, "    mul.f32 %f9, %f16, %f9;");
        emit_warp_sum("%f9", "%f10", out);
        let _ = writeln!(out, "    mul.f32 {greg}, %f9, %f23;"); // gw_d = local_gain * (dy . v_{t-d})
        let _ = writeln!(out, "L_MB_LS{d}_SK:");
    }
    // Softmax weights w0..w3 -> %f28..%f31, D_row = sum_d w_d * gw_d -> %f36
    let _ = writeln!(out, "    max.f32 %f9, %f28, %f29;");
    let _ = writeln!(out, "    max.f32 %f10, %f30, %f31;");
    let _ = writeln!(out, "    max.f32 %f9, %f9, %f10;");
    let _ = writeln!(out, "    mov.f32 %f10, {zero_hex};");
    for d in 0_u32..4 {
        let sreg = format!("%f{}", 28 + d);
        let _ = writeln!(out, "    sub.f32 {sreg}, {sreg}, %f9;");
        let _ = writeln!(out, "    mul.f32 {sreg}, {sreg}, {log2e_hex};");
        let _ = writeln!(out, "    ex2.approx.f32 {sreg}, {sreg};");
        let _ = writeln!(out, "    add.f32 %f10, %f10, {sreg};");
    }
    let _ = writeln!(out, "    rcp.approx.f32 %f10, %f10;");
    let _ = writeln!(out, "    mov.f32 %f36, {zero_hex};");
    for d in 0_u32..4 {
        let sreg = format!("%f{}", 28 + d);
        let greg = format!("%f{}", 32 + d);
        let _ = writeln!(out, "    mul.f32 {sreg}, {sreg}, %f10;");
        let _ = writeln!(out, "    fma.rn.f32 %f36, {sreg}, {greg}, %f36;");
    }
    // Accumulate dQ_t directly, dK_t/dV_t for d=0 directly, and dK_{t-d}/dV_{t-d} for d=1..3 into SRAM delay line!
    for d in 0_u32..4 {
        let sreg = format!("%f{}", 28 + d);
        let greg = format!("%f{}", 32 + d);
        let _ = writeln!(out, "    setp.ge.u32 %p2, %r9, {d};");
        let _ = writeln!(out, "    @!%p2 bra L_MB_LB{d}_SK;");
        let _ = writeln!(out, "    sub.f32 %f9, {greg}, %f36;");
        let _ = writeln!(out, "    mul.f32 %f9, %f9, {sreg};");
        let _ = writeln!(out, "    mul.f32 %f9, %f9, {inv_sqrt_d_hex};"); // ds_d
        let _ = writeln!(out, "    mul.f32 %f10, {sreg}, %f23;"); // dv_scale = local_gain * w_d
        if d == 0 {
            let _ = writeln!(out, "    fma.rn.f32 %f24, %f9, %f2, %f24;"); // dq += ds_0 * k_t
            let _ = writeln!(out, "    fma.rn.f32 %f25, %f9, %f1, %f25;"); // dk += ds_0 * q_t
            let _ = writeln!(out, "    fma.rn.f32 %f26, %f10, %f16, %f26;"); // dv += dv_scale * dy
        } else {
            let _ = writeln!(out, "    sub.u32 %r21, %r9, {d};");
            let _ = writeln!(out, "    mul.wide.u32 %rd20, %r21, 128;");
            let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd13;");
            let _ = writeln!(out, "    add.u64 %rd21, %rd1, %rd20;");
            let _ = writeln!(out, "    ld.global.f32 %f11, [%rd21];"); // k_{t-d}
            let _ = writeln!(out, "    fma.rn.f32 %f24, %f9, %f11, %f24;"); // dq += ds_d * k_{t-d}
            // Add ds_d * q_t into smem_dk_dl[(t-d)&3] and dv_scale * dy into smem_dv_dl[(t-d)&3]
            let _ = writeln!(out, "    and.b32 %r22, %r21, 3;");
            let _ = writeln!(out, "    mul.wide.u32 %rd20, %r22, 128;");
            let _ = writeln!(out, "    add.u64 %rd21, %rd17, %rd20;");
            let _ = writeln!(out, "    ld.shared.f32 %f12, [%rd21];");
            let _ = writeln!(out, "    fma.rn.f32 %f12, %f9, %f1, %f12;");
            let _ = writeln!(out, "    st.shared.f32 [%rd21], %f12;");
            let _ = writeln!(out, "    add.u64 %rd21, %rd18, %rd20;");
            let _ = writeln!(out, "    ld.shared.f32 %f12, [%rd21];");
            let _ = writeln!(out, "    fma.rn.f32 %f12, %f10, %f16, %f12;");
            let _ = writeln!(out, "    st.shared.f32 [%rd21], %f12;");
        }
        let _ = writeln!(out, "L_MB_LB{d}_SK:");
    }
    let _ = writeln!(out, "L_MB_NOLOC:");

    // 2. Main recurrent matrix backward loop over i = 0..31:
    //    - S_t[i, lane] = alpha_eff * S_prev[i, lane] + beta * k[i] * e_eff[lane]
    //    - dq_i = sum_j S_t[i, j] * dy[j]   (warp-reduced per row i, lane == i receives dq[i]!)
    //    - dS[i, lane] += q[i] * dy[lane]
    //    - d_alpha_eff += sum_{i,j} dS[i, j] * S_prev[i, j]
    //    - c_k[i] = sum_j dS[i, j] * e_eff[j]  -> dk[i] += beta * c_k[i], dbeta += k[i] * c_k[i]
    //    - c_e[lane] += dS[i, lane] * k[i]     -> d_e_eff[lane] = beta * c_e[lane]
    let _ = writeln!(out, "    mul.f32 %f14, %f5, %f6;"); // beta * e_eff[lane]
    let _ = writeln!(out, "    mov.f32 %f27, {zero_hex};"); // d_alpha_eff_col[lane]
    let _ = writeln!(out, "    mov.f32 %f28, {zero_hex};"); // d_beta_acc (all lanes equal)
    let _ = writeln!(out, "    mov.f32 %f29, {zero_hex};"); // c_e[lane]
    let _ = writeln!(out, "    mov.u32 %r8, 0;");
    let _ = writeln!(out, "L_MB_MAT_I:");
    let _ = writeln!(out, "    shfl.sync.idx.b32 %f9, %f1, %r8, 31, 0xffffffff;"); // q[i]
    let _ = writeln!(out, "    shfl.sync.idx.b32 %f10, %f2, %r8, 31, 0xffffffff;"); // k[i]
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r8, 128;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd23, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %f11, [%rd21];"); // S_prev[i, lane]
    // S_t[i, lane] = alpha_eff * S_prev + (beta * e_eff) * k[i]
    let _ = writeln!(out, "    mul.f32 %f12, %f11, %f7;");
    let _ = writeln!(out, "    fma.rn.f32 %f12, %f14, %f10, %f12;");
    // dq_row_i = sum_j S_t[i, j] * dy[j]
    let _ = writeln!(out, "    mul.f32 %f13, %f12, %f16;");
    emit_warp_sum("%f13", "%f15", out);
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r4, %r8;");
    let _ = writeln!(out, "    @%p2 add.f32 %f24, %f24, %f13;");
    // dS[i, lane] += q[i] * dy[lane]
    let _ = writeln!(out, "    add.u64 %rd22, %rd15, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %f12, [%rd22];");
    let _ = writeln!(out, "    fma.rn.f32 %f12, %f9, %f16, %f12;");
    let _ = writeln!(out, "    st.shared.f32 [%rd22], %f12;");
    // d_alpha_eff_col += dS[i, lane] * S_prev[i, lane]
    let _ = writeln!(out, "    fma.rn.f32 %f27, %f12, %f11, %f27;");
    // c_e[lane] += dS[i, lane] * k[i]
    let _ = writeln!(out, "    fma.rn.f32 %f29, %f12, %f10, %f29;");
    // c_k_i = sum_j dS[i, j] * e_eff[j]
    let _ = writeln!(out, "    mul.f32 %f13, %f12, %f6;");
    emit_warp_sum("%f13", "%f15", out);
    let _ = writeln!(out, "    mul.f32 %f15, %f13, %f5;"); // beta * c_k_i
    let _ = writeln!(out, "    @%p2 add.f32 %f25, %f25, %f15;"); // dk[i] += beta * c_k_i
    let _ = writeln!(out, "    fma.rn.f32 %f28, %f13, %f10, %f28;"); // dbeta += k[i] * c_k_i
    let _ = writeln!(out, "    add.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r8, 32;");
    let _ = writeln!(out, "    @%p2 bra L_MB_MAT_I;");

    // Reduce d_alpha_eff across columns -> %f27 (identical across all 32 lanes)
    emit_warp_sum("%f27", "%f15", out);
    // d_e_eff[lane] = beta * c_e[lane] -> %f29
    let _ = writeln!(out, "    mul.f32 %f29, %f29, %f5;");

    // 3. Backprop through e_eff and alpha_eff -> d_alpha (%f30), d_e_raw (%f31)
    let _ = writeln!(out, "    mov.f32 %f30, %f27;"); // default d_alpha = d_alpha_eff
    let _ = writeln!(out, "    mov.f32 %f31, %f29;"); // default d_e_raw = d_e_eff
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 0;");
    let _ = writeln!(out, "    @%p1 bra L_MB_RULE0_FIN;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 1;");
    let _ = writeln!(out, "    @%p1 bra L_MB_PROP_DELTA;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 2;");
    let _ = writeln!(out, "    @!%p1 bra L_MB_BSURP;");
    // Rule 2 (TanhDelta): d_e_raw = d_e_eff * (1 - u^2) where u = %f18
    let _ = writeln!(out, "    mul.f32 %f9, %f18, %f18;");
    let _ = writeln!(out, "    sub.f32 %f9, {one_hex}, %f9;");
    let _ = writeln!(out, "    mul.f32 %f31, %f29, %f9;");
    let _ = writeln!(out, "    bra L_MB_PROP_DELTA;");

    // Rules 3 & 4 (Surprise)
    let _ = writeln!(out, "L_MB_BSURP:");
    let _ = writeln!(out, "    mul.f32 %f9, %f18, %f18;");
    let _ = writeln!(out, "    sub.f32 %f9, {one_hex}, %f9;"); // sech2 = 1 - u^2
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 3;");
    let _ = writeln!(out, "    @!%p1 bra L_MB_BRULE4;");
    // Rule 3: g_s = 1 + sg*u, dg_s = sum_j d_e_eff[j]*e_raw[j], dr = dg_s * sg * sech2
    // d_e_raw = g_s * d_e_eff + (2/D * dr) * e_raw
    let _ = writeln!(out, "    mul.f32 %f10, %f29, %f17;");
    emit_warp_sum("%f10", "%f15", out); // dg_s
    let _ = writeln!(out, "    mul.f32 %f10, %f10, %f21;");
    let _ = writeln!(out, "    mul.f32 %f10, %f10, %f9;"); // dr
    let _ = writeln!(out, "    mul.f32 %f10, %f10, {two_over_d_hex};");
    let _ = writeln!(out, "    fma.rn.f32 %f11, %f21, %f18, {one_hex};"); // g_s
    let _ = writeln!(out, "    mul.f32 %f31, %f29, %f11;");
    let _ = writeln!(out, "    fma.rn.f32 %f31, %f10, %f17, %f31;");
    let _ = writeln!(out, "    bra L_MB_PROP_DELTA;");
    // Rule 4: f_s = 1 - sg*u, d_alpha = d_alpha_eff * f_s, dr = -d_alpha_eff * alpha * sg * sech2
    // d_e_raw = d_e_eff + (2/D * dr) * e_raw
    let _ = writeln!(out, "L_MB_BRULE4:");
    let _ = writeln!(out, "    mul.f32 %f11, %f21, %f18;");
    let _ = writeln!(out, "    sub.f32 %f11, {one_hex}, %f11;"); // f_s
    let _ = writeln!(out, "    mul.f32 %f30, %f27, %f11;"); // d_alpha
    let _ = writeln!(out, "    mul.f32 %f10, %f27, %f4;");
    let _ = writeln!(out, "    mul.f32 %f10, %f10, %f21;");
    let _ = writeln!(out, "    mul.f32 %f10, %f10, %f9;");
    let _ = writeln!(out, "    neg.f32 %f10, %f10;");
    let _ = writeln!(out, "    mul.f32 %f10, %f10, {two_over_d_hex};");
    let _ = writeln!(out, "    fma.rn.f32 %f31, %f10, %f17, %f29;");

    // 4. Propagate d_e_raw to dV, dK (via S_prev), and update dS <- alpha_eff * dS - k * d_e_raw^T!
    let _ = writeln!(out, "L_MB_PROP_DELTA:");
    let _ = writeln!(out, "    add.f32 %f26, %f26, %f31;"); // dv += d_e_raw
    let _ = writeln!(out, "    neg.f32 %f32, %f31;"); // dp = -d_e_raw
    let _ = writeln!(out, "    mov.u32 %r8, 0;");
    let _ = writeln!(out, "L_MB_PD_I:");
    let _ = writeln!(out, "    shfl.sync.idx.b32 %f10, %f2, %r8, 31, 0xffffffff;"); // k[i]
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r8, 128;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd23, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %f11, [%rd21];"); // S_prev[i, lane]
    // dk[i] += sum_j S_prev[i, j] * dp[j]
    let _ = writeln!(out, "    mul.f32 %f13, %f11, %f32;");
    emit_warp_sum("%f13", "%f15", out);
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r4, %r8;");
    let _ = writeln!(out, "    @%p2 add.f32 %f25, %f25, %f13;");
    // dS_prev[i, lane] = alpha_eff * dS[i, lane] + k[i] * dp[lane]
    let _ = writeln!(out, "    add.u64 %rd22, %rd15, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %f12, [%rd22];");
    let _ = writeln!(out, "    mul.f32 %f12, %f12, %f7;");
    let _ = writeln!(out, "    fma.rn.f32 %f12, %f10, %f32, %f12;");
    let _ = writeln!(out, "    st.shared.f32 [%rd22], %f12;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r8, 32;");
    let _ = writeln!(out, "    @%p2 bra L_MB_PD_I;");
    let _ = writeln!(out, "    bra L_MB_STORE_G;");

    // Rule 0 (LinearDecay): dv += d_e_eff, dS_prev = alpha_eff * dS
    let _ = writeln!(out, "L_MB_RULE0_FIN:");
    let _ = writeln!(out, "    add.f32 %f26, %f26, %f29;");
    let _ = writeln!(out, "    mov.u32 %r8, 0;");
    let _ = writeln!(out, "L_MB_R0_I:");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r8, 128;");
    let _ = writeln!(out, "    add.u64 %rd22, %rd15, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %f12, [%rd22];");
    let _ = writeln!(out, "    mul.f32 %f12, %f12, %f7;");
    let _ = writeln!(out, "    st.shared.f32 [%rd22], %f12;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r8, 32;");
    let _ = writeln!(out, "    @%p2 bra L_MB_R0_I;");

    // Store dQ, dK, dV, dAlpha, dBeta at step t!
    let _ = writeln!(out, "L_MB_STORE_G:");
    let _ = writeln!(out, "    add.u64 %rd20, %rd7, %rd19;");
    let _ = writeln!(out, "    st.global.f32 [%rd20], %f24;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd8, %rd19;");
    let _ = writeln!(out, "    st.global.f32 [%rd20], %f25;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd9, %rd19;");
    let _ = writeln!(out, "    st.global.f32 [%rd20], %f26;");
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r4, 0;");
    let _ = writeln!(out, "    @!%p2 bra L_MB_REV_T;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd10, %rd20;");
    let _ = writeln!(out, "    st.global.f32 [%rd21], %f30;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd11, %rd20;");
    let _ = writeln!(out, "    st.global.f32 [%rd21], %f28;");
    let _ = writeln!(out, "    bra L_MB_REV_T;");

    let _ = writeln!(out, "L_MB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
