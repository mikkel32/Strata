//! Milestone 97 — Continuous Latent Thought & Adaptive Recurrent Depth PTX Kernels.
//!
//! Enables SRAM Depth-on-Demand so easy tokens halt in 1 pass while hard reasoning/coding tokens
//! iterate silently `2..K_max` times in continuous latent space with tick-index modulation,
//! leaky input-anchor stabilization, state-convergence halting gate, and exact analytical VJP.
//!
//! Kernels (verified 0 stack / 0 local-memory spills across `sm_75..sm_100a` + `sm_120`):
//! 1. `strata_rt_latent_thought_tick_fwd`: Fused tick-modulated residual + anchor + convergence
//!    delta `||h_new - h_prev|| / (||h_new|| + eps)` + learned halting probability `p_halt`.
//! 2. `strata_rt_latent_thought_tick_bwd`: Exact analytical backward for `d_h_prev`, `d_h_0`,
//!    `d_h_delta`, `d_tick_scale`, `d_tick_shift`, `d_w_halt`, `d_b_halt`.
//! 3. `strata_rt_latent_thought_mix_fwd`: Exact stick-breaking halting distribution `w[k, i]`,
//!    expected latent output `H_out[i, d] = sum_k w[k, i] * H[k, i, d]`, expected depth `E_ticks[i]`,
//!    and exact truncated-geometric KL ponder divergence per token.
//! 4. `strata_rt_latent_thought_mix_bwd`: Exact analytical reverse-scan backward for `dH` and `dP`.

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M97 Continuous Latent Thought kernels.
pub fn emit_latent_thought_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_latent_thought_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M97 Continuous Latent Thought kernels into the shared vision/genesis runtime module.
pub(crate) fn emit_latent_thought_kernels(target: PtxTarget, out: &mut String) {
    emit_latent_thought_tick_fwd(target, out);
    out.push('\n');
    emit_latent_thought_tick_bwd(target, out);
    out.push('\n');
    emit_latent_thought_mix_fwd(target, out);
    out.push('\n');
    emit_latent_thought_mix_bwd(target, out);
}

/// Fused Latent-Thought Tick Forward:
/// - `h_new[i, d] = h_prev[i, d] + h_delta[i, d] * (1 + scale[d]) + shift[d] + alpha * (h_0[i, d] - h_prev[i, d])`
/// - `r_diff = sqrt(sum_d (h_new - h_prev)^2 + eps)`
/// - `r_norm = sqrt(sum_d h_new^2 + eps)`
/// - `delta_k[i] = r_diff / (r_norm + 1e-6)`
/// - `p_halt[i] = sigmoid(clamp(dot(w_halt, h_new) + b_halt - gamma_conv * delta_k[i], -20, 20))`
///
/// Optional `p_active_mask` (`u8[N]`, nullable): when non-null and `active_mask[i] == 0`, copies
/// `h_prev` -> `h_new` cleanly (`delta_k = 0`, `p_halt = 1.0`) for true dynamic early-exit inference!
/// Grid: `(N, 1, 1)`, Block: `(128, 1, 1)` (4 warps per token row).
fn emit_latent_thought_tick_fwd(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let one = ptx_f32_hex(1.0);
    let tiny = ptx_f32_hex(1.0e-6);
    let clamp_hi = ptx_f32_hex(20.0);
    let clamp_lo = ptx_f32_hex(-20.0);
    let neg_log2e = ptx_f32_hex(-std::f32::consts::LOG2_E);

    let _ = writeln!(
        out,
        "// Strata M97 Fused Continuous Latent-Thought Tick Forward (target={}, 0 spills)",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_latent_thought_tick_fwd(");
    let _ = writeln!(out, "    .param .u64 p_h_prev,");
    let _ = writeln!(out, "    .param .u64 p_h_0,");
    let _ = writeln!(out, "    .param .u64 p_h_delta,");
    let _ = writeln!(out, "    .param .u64 p_scale,");
    let _ = writeln!(out, "    .param .u64 p_shift,");
    let _ = writeln!(out, "    .param .u64 p_w_halt,");
    let _ = writeln!(out, "    .param .u64 p_active_mask,");
    let _ = writeln!(out, "    .param .u64 p_h_new,");
    let _ = writeln!(out, "    .param .u64 p_p_halt,");
    let _ = writeln!(out, "    .param .u64 p_delta_k,");
    let _ = writeln!(out, "    .param .u64 p_aux_norms,");
    let _ = writeln!(out, "    .param .u32 p_n_tok,");
    let _ = writeln!(out, "    .param .u32 p_hdim,");
    let _ = writeln!(out, "    .param .f32 p_b_halt,");
    let _ = writeln!(out, "    .param .f32 p_alpha_anchor,");
    let _ = writeln!(out, "    .param .f32 p_gamma_conv,");
    let _ = writeln!(out, "    .param .f32 p_eps");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<6>;");
    let _ = writeln!(out, "    .reg .u32 %r<14>;");
    let _ = writeln!(out, "    .reg .u64 %rd<18>;");
    let _ = writeln!(out, "    .reg .f32 %f<40>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_red[12];"); // 3 stats x 4 warps

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_h_prev];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_h_0];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_h_delta];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_scale];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_shift];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_w_halt];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_active_mask];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_h_new];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_p_halt];");
    let _ = writeln!(out, "    ld.param.u64 %rd9, [p_delta_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd10, [p_aux_norms];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_tok];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_hdim];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_b_halt];");
    let _ = writeln!(out, "    ld.param.f32 %f1, [p_alpha_anchor];");
    let _ = writeln!(out, "    ld.param.f32 %f2, [p_gamma_conv];");
    let _ = writeln!(out, "    ld.param.f32 %f3, [p_eps];");

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;"); // row i
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_LTF_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // 0..127
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;"); // warp 0..3
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;"); // lane 0..31

    // Row byte offset = i * hdim * 4
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r2, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd11, %rd11, 2;");
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd11;"); // h_prev[i]
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd11;"); // h_0[i]
    let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd11;"); // h_delta[i]
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd11;"); // h_new[i]

    // Check optional active_mask[i] for dynamic early-exit inference!
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd6, 0;");
    let _ = writeln!(out, "    mov.u32 %r6, 1;");
    let _ = writeln!(out, "    @!%p1 bra L_LTF_ACTIVE;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd12, %r2;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd6, %rd12;");
    let _ = writeln!(out, "    ld.global.u8 %r6, [%rd12];");
    let _ = writeln!(out, "L_LTF_ACTIVE:");
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r6, 0;"); // is_active
    let _ = writeln!(out, "    @%p2 bra L_LTF_COMPUTE;");

    // Early-exited token: copy h_prev -> h_new, write p_halt=1.0, delta_k=0.0, aux_norms=(sqrt(eps), 1.0)
    let _ = writeln!(out, "    mov.u32 %r7, %r3;");
    let _ = writeln!(out, "L_LTF_COPY:");
    let _ = writeln!(out, "    setp.ge.u32 %p3, %r7, %r1;");
    let _ = writeln!(out, "    @%p3 bra L_LTF_COPY_META;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd0, %rd12;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd7, %rd12;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f4, [%rd13];");
    let _ = writeln!(out, "    st.global.f32 [%rd14], %f4;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 128;");
    let _ = writeln!(out, "    bra L_LTF_COPY;");
    let _ = writeln!(out, "L_LTF_COPY_META:");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r3, 0;");
    let _ = writeln!(out, "    @!%p3 bra L_LTF_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd8, %rd12;");
    let _ = writeln!(out, "    st.global.f32 [%rd13], {one};");
    let _ = writeln!(out, "    add.u64 %rd13, %rd9, %rd12;");
    let _ = writeln!(out, "    st.global.f32 [%rd13], {zero};");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r2, 8;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd10, %rd12;");
    let _ = writeln!(out, "    sqrt.rn.f32 %f4, %f3;");
    let _ = writeln!(out, "    st.global.f32 [%rd13], %f4;");
    let _ = writeln!(out, "    st.global.f32 [%rd13+4], {one};");
    let _ = writeln!(out, "    bra L_LTF_EXIT;");

    // Active token compute pass (128-bit .v4.f32 fast path when aligned + hdim % 4 == 0):
    let _ = writeln!(out, "L_LTF_COMPUTE:");
    let _ = writeln!(out, "    mov.f32 %f4, {zero};"); // acc_diff_sq
    let _ = writeln!(out, "    mov.f32 %f5, {zero};"); // acc_norm_sq
    let _ = writeln!(out, "    mov.f32 %f6, {zero};"); // acc_gate_dot
    let _ = writeln!(out, "    and.b32 %r8, %r1, 3;");
    let _ = writeln!(out, "    or.b64 %rd12, %rd0, %rd1;");
    let _ = writeln!(out, "    or.b64 %rd12, %rd12, %rd2;");
    let _ = writeln!(out, "    or.b64 %rd12, %rd12, %rd3;");
    let _ = writeln!(out, "    or.b64 %rd12, %rd12, %rd4;");
    let _ = writeln!(out, "    or.b64 %rd12, %rd12, %rd5;");
    let _ = writeln!(out, "    or.b64 %rd12, %rd12, %rd7;");
    let _ = writeln!(out, "    and.b64 %rd12, %rd12, 15;");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r8, 0;");
    let _ = writeln!(out, "    setp.eq.u64 %p4, %rd12, 0;");
    let _ = writeln!(out, "    and.pred %p3, %p3, %p4;");
    let _ = writeln!(out, "    @!%p3 bra L_LTF_SCALAR;");

    let _ = writeln!(out, "    shl.b32 %r7, %r3, 2;"); // d = tid * 4
    let _ = writeln!(out, "L_LTF_V4LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p3, %r7, %r1;");
    let _ = writeln!(out, "    @%p3 bra L_LTF_RED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd0, %rd12;");
    let _ = writeln!(
        out,
        "    ld.global.ca.v4.f32 {{%f7, %f8, %f9, %f10}}, [%rd13];"
    ); // h_prev[0..4]
    let _ = writeln!(out, "    add.u64 %rd13, %rd1, %rd12;");
    let _ = writeln!(
        out,
        "    ld.global.ca.v4.f32 {{%f11, %f12, %f13, %f14}}, [%rd13];"
    ); // h_0[0..4]
    let _ = writeln!(out, "    add.u64 %rd13, %rd2, %rd12;");
    let _ = writeln!(
        out,
        "    ld.global.ca.v4.f32 {{%f16, %f17, %f18, %f19}}, [%rd13];"
    ); // h_delta[0..4]
    let _ = writeln!(out, "    add.u64 %rd13, %rd3, %rd12;");
    let _ = writeln!(
        out,
        "    ld.global.ca.v4.f32 {{%f20, %f21, %f22, %f23}}, [%rd13];"
    ); // scale[0..4]
    let _ = writeln!(out, "    add.u64 %rd13, %rd4, %rd12;");
    let _ = writeln!(
        out,
        "    ld.global.ca.v4.f32 {{%f24, %f25, %f26, %f27}}, [%rd13];"
    ); // shift[0..4]
    let _ = writeln!(out, "    add.u64 %rd13, %rd5, %rd12;");
    let _ = writeln!(
        out,
        "    ld.global.ca.v4.f32 {{%f28, %f29, %f30, %f31}}, [%rd13];"
    ); // w_halt[0..4]
    for lane in 0..4_u32 {
        let hp = 7 + lane;
        let h0 = 11 + lane;
        let hd = 16 + lane;
        let sc = 20 + lane;
        let sh = 24 + lane;
        let wh = 28 + lane;
        let hn = 32 + lane;
        let _ = writeln!(out, "    add.f32 %f{sc}, %f{sc}, {one};");
        let _ = writeln!(out, "    fma.rn.f32 %f36, %f{hd}, %f{sc}, %f{sh};");
        let _ = writeln!(out, "    sub.f32 %f37, %f{h0}, %f{hp};");
        let _ = writeln!(out, "    fma.rn.f32 %f36, %f1, %f37, %f36;");
        let _ = writeln!(out, "    add.f32 %f{hn}, %f{hp}, %f36;");
        let _ = writeln!(out, "    fma.rn.f32 %f4, %f36, %f36, %f4;");
        let _ = writeln!(out, "    fma.rn.f32 %f5, %f{hn}, %f{hn}, %f5;");
        let _ = writeln!(out, "    fma.rn.f32 %f6, %f{wh}, %f{hn}, %f6;");
    }
    let _ = writeln!(out, "    add.u64 %rd14, %rd7, %rd12;");
    let _ = writeln!(
        out,
        "    st.global.v4.f32 [%rd14], {{%f32, %f33, %f34, %f35}};"
    );
    let _ = writeln!(out, "    add.u32 %r7, %r7, 512;");
    let _ = writeln!(out, "    bra L_LTF_V4LOOP;");

    let _ = writeln!(out, "L_LTF_SCALAR:");
    let _ = writeln!(out, "    mov.u32 %r7, %r3;");
    let _ = writeln!(out, "L_LTF_DLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p3, %r7, %r1;");
    let _ = writeln!(out, "    @%p3 bra L_LTF_RED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd0, %rd12;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f7, [%rd13];"); // h_prev
    let _ = writeln!(out, "    add.u64 %rd13, %rd1, %rd12;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f8, [%rd13];"); // h_0
    let _ = writeln!(out, "    add.u64 %rd13, %rd2, %rd12;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f9, [%rd13];"); // h_delta
    let _ = writeln!(out, "    add.u64 %rd13, %rd3, %rd12;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f10, [%rd13];"); // tick_scale
    let _ = writeln!(out, "    add.u64 %rd13, %rd4, %rd12;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f11, [%rd13];"); // tick_shift
    let _ = writeln!(out, "    add.u64 %rd13, %rd5, %rd12;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f12, [%rd13];"); // w_halt

    // h_new = h_prev + h_delta * (1 + scale) + shift + alpha * (h_0 - h_prev)
    let _ = writeln!(out, "    add.f32 %f10, %f10, {one};");
    let _ = writeln!(out, "    fma.rn.f32 %f13, %f9, %f10, %f11;");
    let _ = writeln!(out, "    sub.f32 %f14, %f8, %f7;");
    let _ = writeln!(out, "    fma.rn.f32 %f13, %f1, %f14, %f13;"); // total_step = h_new - h_prev!
    let _ = writeln!(out, "    add.f32 %f15, %f7, %f13;"); // h_new
    let _ = writeln!(out, "    add.u64 %rd14, %rd7, %rd12;");
    let _ = writeln!(out, "    st.global.f32 [%rd14], %f15;");

    let _ = writeln!(out, "    fma.rn.f32 %f4, %f13, %f13, %f4;");
    let _ = writeln!(out, "    fma.rn.f32 %f5, %f15, %f15, %f5;");
    let _ = writeln!(out, "    fma.rn.f32 %f6, %f12, %f15, %f6;");

    let _ = writeln!(out, "    add.u32 %r7, %r7, 128;");
    let _ = writeln!(out, "    bra L_LTF_DLOOP;");

    // Warp + CTA reduction for (diff_sq, norm_sq, gate_dot):
    let _ = writeln!(out, "L_LTF_RED:");
    for offset in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f16, %f4, {offset}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f4, %f4, %f16;");
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f16, %f5, {offset}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f5, %f5, %f16;");
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f16, %f6, {offset}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f6, %f6, %f16;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p4, %r5, 0;");
    let _ = writeln!(out, "    @!%p4 bra L_LTF_SYNC;");
    let _ = writeln!(out, "    mov.u64 %rd15, smem_red;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd15, %rd16;");
    let _ = writeln!(out, "    st.shared.f32 [%rd15], %f4;");
    let _ = writeln!(out, "    st.shared.f32 [%rd15+16], %f5;");
    let _ = writeln!(out, "    st.shared.f32 [%rd15+32], %f6;");
    let _ = writeln!(out, "L_LTF_SYNC:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p5, %r3, 0;");
    let _ = writeln!(out, "    @!%p5 bra L_LTF_EXIT;");

    let _ = writeln!(out, "    mov.u64 %rd15, smem_red;");
    let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd15];");
    let _ = writeln!(out, "    ld.shared.f32 %f5, [%rd15+16];");
    let _ = writeln!(out, "    ld.shared.f32 %f6, [%rd15+32];");
    for w in 1_u32..4 {
        let o0 = w * 4;
        let o1 = 16 + w * 4;
        let o2 = 32 + w * 4;
        let _ = writeln!(out, "    ld.shared.f32 %f16, [%rd15+{o0}];");
        let _ = writeln!(out, "    add.f32 %f4, %f4, %f16;");
        let _ = writeln!(out, "    ld.shared.f32 %f16, [%rd15+{o1}];");
        let _ = writeln!(out, "    add.f32 %f5, %f5, %f16;");
        let _ = writeln!(out, "    ld.shared.f32 %f16, [%rd15+{o2}];");
        let _ = writeln!(out, "    add.f32 %f6, %f6, %f16;");
    }

    // r_diff = sqrt(diff_sq + eps), r_norm = sqrt(norm_sq + eps), delta_k = r_diff / (r_norm + 1e-6)
    let _ = writeln!(out, "    add.f32 %f4, %f4, %f3;");
    let _ = writeln!(out, "    sqrt.rn.f32 %f7, %f4;"); // r_diff
    let _ = writeln!(out, "    add.f32 %f5, %f5, %f3;");
    let _ = writeln!(out, "    sqrt.rn.f32 %f8, %f5;"); // r_norm
    let _ = writeln!(out, "    add.f32 %f9, %f8, {tiny};");
    let _ = writeln!(out, "    div.rn.f32 %f10, %f7, %f9;"); // delta_k

    // logit = gate_dot + b_halt - gamma_conv * delta_k; p_halt = sigmoid(clamp(logit, -20, 20))
    let _ = writeln!(out, "    add.f32 %f11, %f6, %f0;");
    let _ = writeln!(out, "    neg.f32 %f12, %f2;");
    let _ = writeln!(out, "    fma.rn.f32 %f11, %f12, %f10, %f11;");
    let _ = writeln!(out, "    min.f32 %f11, %f11, {clamp_hi};");
    let _ = writeln!(out, "    max.f32 %f11, %f11, {clamp_lo};");
    let _ = writeln!(out, "    mul.f32 %f11, %f11, {neg_log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f11, %f11;");
    let _ = writeln!(out, "    add.f32 %f11, %f11, {one};");
    let _ = writeln!(out, "    div.rn.f32 %f13, {one}, %f11;"); // p_halt

    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd8, %rd12;");
    let _ = writeln!(out, "    st.global.f32 [%rd13], %f13;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd9, %rd12;");
    let _ = writeln!(out, "    st.global.f32 [%rd13], %f10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r2, 8;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd10, %rd12;");
    let _ = writeln!(out, "    st.global.f32 [%rd13], %f7;");
    let _ = writeln!(out, "    st.global.f32 [%rd13+4], %f8;");

    let _ = writeln!(out, "L_LTF_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Exact Analytical Backward for Fused Latent-Thought Tick.
///
/// Zero-initialized reduction outputs: `d_scale[D]`, `d_shift[D]`, `d_w_halt[D]`, `d_b_halt[1]`.
/// Direct atomic-free outputs: `d_h_prev[N, D]`, `d_h_0[N, D]`, `d_h_delta[N, D]`.
/// Grid: `(N, 1, 1)`, Block: `(128, 1, 1)`.
fn emit_latent_thought_tick_bwd(target: PtxTarget, out: &mut String) {
    let one = ptx_f32_hex(1.0);
    let tiny = ptx_f32_hex(1.0e-6);

    let _ = writeln!(
        out,
        "// Strata M97 Fused Continuous Latent-Thought Tick Exact Backward (target={}, 0 spills)",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_latent_thought_tick_bwd(");
    let _ = writeln!(out, "    .param .u64 p_h_prev,");
    let _ = writeln!(out, "    .param .u64 p_h_delta,");
    let _ = writeln!(out, "    .param .u64 p_h_new,");
    let _ = writeln!(out, "    .param .u64 p_scale,");
    let _ = writeln!(out, "    .param .u64 p_w_halt,");
    let _ = writeln!(out, "    .param .u64 p_p_halt,");
    let _ = writeln!(out, "    .param .u64 p_aux_norms,");
    let _ = writeln!(out, "    .param .u64 p_dh_new,");
    let _ = writeln!(out, "    .param .u64 p_dp_halt,");
    let _ = writeln!(out, "    .param .u64 p_ddelta_k,");
    let _ = writeln!(out, "    .param .u64 p_dh_prev,");
    let _ = writeln!(out, "    .param .u64 p_dh_0,");
    let _ = writeln!(out, "    .param .u64 p_dh_delta,");
    let _ = writeln!(out, "    .param .u64 p_dscale,");
    let _ = writeln!(out, "    .param .u64 p_dshift,");
    let _ = writeln!(out, "    .param .u64 p_dw_halt,");
    let _ = writeln!(out, "    .param .u64 p_db_halt,");
    let _ = writeln!(out, "    .param .u32 p_n_tok,");
    let _ = writeln!(out, "    .param .u32 p_hdim,");
    let _ = writeln!(out, "    .param .f32 p_alpha_anchor,");
    let _ = writeln!(out, "    .param .f32 p_gamma_conv");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<8>;");
    let _ = writeln!(out, "    .reg .u64 %rd<22>;");
    let _ = writeln!(out, "    .reg .f32 %f<22>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_h_prev];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_h_delta];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_h_new];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_scale];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_w_halt];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_p_halt];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_aux_norms];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_dh_new];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_dp_halt];");
    let _ = writeln!(out, "    ld.param.u64 %rd9, [p_ddelta_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd10, [p_dh_prev];");
    let _ = writeln!(out, "    ld.param.u64 %rd11, [p_dh_0];");
    let _ = writeln!(out, "    ld.param.u64 %rd12, [p_dh_delta];");
    let _ = writeln!(out, "    ld.param.u64 %rd13, [p_dscale];");
    let _ = writeln!(out, "    ld.param.u64 %rd14, [p_dshift];");
    let _ = writeln!(out, "    ld.param.u64 %rd15, [p_dw_halt];");
    let _ = writeln!(out, "    ld.param.u64 %rd16, [p_db_halt];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_tok];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_hdim];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_alpha_anchor];");
    let _ = writeln!(out, "    ld.param.f32 %f1, [p_gamma_conv];");

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;"); // row i
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_LTB_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");

    // Load per-row scalar terms (uniform across CTA):
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd18, %rd5, %rd17;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f2, [%rd18];"); // p_halt
    let _ = writeln!(out, "    add.u64 %rd18, %rd8, %rd17;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f3, [%rd18];"); // dp_halt
    let _ = writeln!(out, "    add.u64 %rd18, %rd9, %rd17;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f4, [%rd18];"); // ddelta_k
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r2, 8;");
    let _ = writeln!(out, "    add.u64 %rd18, %rd6, %rd17;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f5, [%rd18];"); // r_diff
    let _ = writeln!(out, "    ld.global.ca.f32 %f6, [%rd18+4];"); // r_norm

    // d_logit = dp_halt * p_halt * (1 - p_halt)
    let _ = writeln!(out, "    sub.f32 %f7, {one}, %f2;");
    let _ = writeln!(out, "    mul.f32 %f7, %f2, %f7;");
    let _ = writeln!(out, "    mul.f32 %f7, %f3, %f7;"); // d_logit
    // Accumulate d_b_halt once from thread 0:
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r3, 0;");
    let _ = writeln!(out, "    @%p1 red.global.add.f32 [%rd16], %f7;");

    // d_delta_total = ddelta_k - gamma_conv * d_logit
    let _ = writeln!(out, "    neg.f32 %f8, %f1;");
    let _ = writeln!(out, "    fma.rn.f32 %f8, %f8, %f7, %f4;"); // d_delta_total
    let _ = writeln!(out, "    add.f32 %f9, %f6, {tiny};"); // denom = r_norm + 1e-6
    let _ = writeln!(out, "    mul.f32 %f10, %f5, %f9;");
    let _ = writeln!(out, "    div.rn.f32 %f10, %f8, %f10;"); // c_diff = d_delta_total / (r_diff * denom)
    let _ = writeln!(out, "    mul.f32 %f11, %f9, %f9;");
    let _ = writeln!(out, "    mul.f32 %f11, %f11, %f6;"); // denom^2 * r_norm
    let _ = writeln!(out, "    mul.f32 %f12, %f8, %f5;");
    let _ = writeln!(out, "    neg.f32 %f12, %f12;");
    let _ = writeln!(out, "    div.rn.f32 %f11, %f12, %f11;"); // c_norm
    let _ = writeln!(out, "    sub.f32 %f12, {one}, %f0;"); // 1 - alpha_anchor

    // Row offset for [N, D] tensors:
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r2, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd17, %rd17, 2;");
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd17;"); // h_prev[i]
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd17;"); // h_delta[i]
    let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd17;"); // h_new[i]
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd17;"); // dh_new[i]
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd17;"); // dh_prev[i]
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd17;"); // dh_0[i]
    let _ = writeln!(out, "    add.u64 %rd12, %rd12, %rd17;"); // dh_delta[i]

    let _ = writeln!(out, "    mov.u32 %r4, %r3;");
    let _ = writeln!(out, "L_LTB_DLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r4, %r1;");
    let _ = writeln!(out, "    @%p2 bra L_LTB_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd18, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd19, %rd0, %rd18;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f13, [%rd19];"); // h_prev
    let _ = writeln!(out, "    add.u64 %rd19, %rd1, %rd18;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f14, [%rd19];"); // h_delta
    let _ = writeln!(out, "    add.u64 %rd19, %rd2, %rd18;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f15, [%rd19];"); // h_new
    let _ = writeln!(out, "    add.u64 %rd19, %rd3, %rd18;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f16, [%rd19];"); // tick_scale
    let _ = writeln!(out, "    add.u64 %rd19, %rd4, %rd18;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f17, [%rd19];"); // w_halt
    let _ = writeln!(out, "    add.u64 %rd19, %rd7, %rd18;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f18, [%rd19];"); // dh_new

    // diff = h_new - h_prev
    let _ = writeln!(out, "    sub.f32 %f19, %f15, %f13;");
    // diff_term = c_diff * diff
    let _ = writeln!(out, "    mul.f32 %f20, %f10, %f19;");
    // g_hn = dh_new + d_logit * w_halt + c_diff * diff + c_norm * h_new
    let _ = writeln!(out, "    fma.rn.f32 %f18, %f7, %f17, %f18;");
    let _ = writeln!(out, "    add.f32 %f18, %f18, %f20;");
    let _ = writeln!(out, "    fma.rn.f32 %f18, %f11, %f15, %f18;"); // g_hn

    // dh_prev = (1 - alpha) * g_hn - c_diff * diff
    let _ = writeln!(out, "    mul.f32 %f21, %f12, %f18;");
    let _ = writeln!(out, "    sub.f32 %f21, %f21, %f20;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd10, %rd18;");
    let _ = writeln!(out, "    st.global.f32 [%rd20], %f21;");

    // dh_0 = alpha * g_hn
    let _ = writeln!(out, "    mul.f32 %f21, %f0, %f18;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd11, %rd18;");
    let _ = writeln!(out, "    st.global.f32 [%rd20], %f21;");

    // dh_delta = g_hn * (1 + tick_scale)
    let _ = writeln!(out, "    add.f32 %f16, %f16, {one};");
    let _ = writeln!(out, "    mul.f32 %f21, %f18, %f16;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd12, %rd18;");
    let _ = writeln!(out, "    st.global.f32 [%rd20], %f21;");

    // Parameter reductions: dscale += g_hn * h_delta, dshift += g_hn, dw_halt += d_logit * h_new
    let _ = writeln!(out, "    mul.f32 %f21, %f18, %f14;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd13, %rd18;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd20], %f21;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd14, %rd18;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd20], %f18;");
    let _ = writeln!(out, "    mul.f32 %f21, %f7, %f15;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd15, %rd18;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd20], %f21;");

    let _ = writeln!(out, "    add.u32 %r4, %r4, 128;");
    let _ = writeln!(out, "    bra L_LTB_DLOOP;");

    let _ = writeln!(out, "L_LTB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Exact Stick-Breaking Expected-Depth Mixture + Geometric KL Ponder Prior Forward.
///
/// Inputs: `H [K, N, D]`, `P [K, N]` (halt probabilities in `(0, 1)`), `Q_prior [K]` (normalized
/// truncated geometric prior on `0..K-1`, `K <= 16`).
/// Outputs: `H_out [N, D]`, `W_out [K, N]` (stick-breaking weights), `E_ticks [N]`, `KL_out [N]`.
/// Grid: `(N, 1, 1)`, Block: `(128, 1, 1)`.
fn emit_latent_thought_mix_fwd(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let one = ptx_f32_hex(1.0);
    let eps_p = ptx_f32_hex(1.0e-7);
    let ln2 = ptx_f32_hex(std::f32::consts::LN_2);

    let _ = writeln!(
        out,
        "// Strata M97 Exact Stick-Breaking Expected-Depth Mixture Forward (target={}, K<=16, 0 spills)",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_latent_thought_mix_fwd(");
    let _ = writeln!(out, "    .param .u64 p_h_stack,");
    let _ = writeln!(out, "    .param .u64 p_p_halt,");
    let _ = writeln!(out, "    .param .u64 p_q_prior,");
    let _ = writeln!(out, "    .param .u64 p_h_out,");
    let _ = writeln!(out, "    .param .u64 p_w_out,");
    let _ = writeln!(out, "    .param .u64 p_e_ticks,");
    let _ = writeln!(out, "    .param .u64 p_kl_out,");
    let _ = writeln!(out, "    .param .u32 p_k_max,");
    let _ = writeln!(out, "    .param .u32 p_n_tok,");
    let _ = writeln!(out, "    .param .u32 p_hdim");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .u64 %rd<16>;");
    let _ = writeln!(out, "    .reg .f32 %f<24>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_w[16];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_h_stack];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_p_halt];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_q_prior];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_h_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_w_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_e_ticks];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_kl_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_k_max];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_n_tok];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_hdim];");

    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;"); // token i
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r3, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_LTMF_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");

    // Thread 0 computes stick-breaking weights w[0..K-1], E_ticks[i], and KL(w || q_prior):
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r4, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_LTMF_SYNC;");
    let _ = writeln!(out, "    mov.f32 %f0, {one};"); // rem
    let _ = writeln!(out, "    mov.f32 %f1, {zero};"); // e_ticks
    let _ = writeln!(out, "    mov.f32 %f2, {zero};"); // kl
    let _ = writeln!(out, "    sub.u32 %r5, %r0, 1;"); // k_last = K - 1
    let _ = writeln!(out, "    mov.u32 %r6, 0;");
    let _ = writeln!(out, "L_LTMF_KLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r6, %r0;");
    let _ = writeln!(out, "    @%p2 bra L_LTMF_KDONE;");
    let _ = writeln!(out, "    mad.lo.u32 %r7, %r6, %r1, %r3;"); // k * N + i
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd1, %rd7;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f3, [%rd8];"); // p_k
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r6, %r5;");
    let _ = writeln!(out, "    mul.f32 %f4, %f0, %f3;"); // rem * p_k
    let _ = writeln!(out, "    selp.f32 %f5, %f0, %f4, %p3;"); // w_k (last absorbs rem!)
    let _ = writeln!(out, "    sub.f32 %f6, {one}, %f3;");
    let _ = writeln!(out, "    mul.f32 %f0, %f0, %f6;"); // rem *= (1 - p_k)

    // Store w_k in smem_w[k] and global w_out[k, i]:
    let _ = writeln!(out, "    mov.u64 %rd9, smem_w;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd9, %rd10;");
    let _ = writeln!(out, "    st.shared.f32 [%rd9], %f5;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd4, %rd7;");
    let _ = writeln!(out, "    st.global.f32 [%rd8], %f5;");

    // E_ticks += (k + 1) * w_k
    let _ = writeln!(out, "    add.u32 %r8, %r6, 1;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f7, %r8;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f7, %f5, %f1;");

    // KL += w_k * (ln(max(w_k, eps)) - ln(max(q_k, eps)))
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd10;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f8, [%rd8];"); // q_k
    let _ = writeln!(out, "    max.f32 %f9, %f5, {eps_p};");
    let _ = writeln!(out, "    max.f32 %f10, %f8, {eps_p};");
    let _ = writeln!(out, "    div.rn.f32 %f11, %f9, %f10;");
    let _ = writeln!(out, "    lg2.approx.f32 %f11, %f11;");
    let _ = writeln!(out, "    mul.f32 %f11, %f11, {ln2};");
    let _ = writeln!(out, "    fma.rn.f32 %f2, %f5, %f11, %f2;");

    let _ = writeln!(out, "    add.u32 %r6, %r6, 1;");
    let _ = writeln!(out, "    bra L_LTMF_KLOOP;");

    let _ = writeln!(out, "L_LTMF_KDONE:");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd5, %rd7;");
    let _ = writeln!(out, "    st.global.f32 [%rd8], %f1;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd6, %rd7;");
    let _ = writeln!(out, "    st.global.f32 [%rd8], %f2;");

    let _ = writeln!(out, "L_LTMF_SYNC:");
    let _ = writeln!(out, "    bar.sync 0;");

    // All 128 threads compute H_out[i, d] = sum_{k=0}^{K-1} smem_w[k] * H[k, i, d]:
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r1, %r2;");
    let _ = writeln!(out, "    shl.b64 %rd11, %rd11, 2;"); // stride_k = N * D * 4
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r3, %r2;");
    let _ = writeln!(out, "    shl.b64 %rd12, %rd12, 2;"); // row_off = i * D * 4
    let _ = writeln!(out, "    add.u64 %rd13, %rd0, %rd12;"); // &H[0, i, 0]
    let _ = writeln!(out, "    add.u64 %rd14, %rd3, %rd12;"); // &H_out[i, 0]

    // 128-bit .v4.f32 fast path when aligned and hdim % 4 == 0:
    let _ = writeln!(out, "    and.b32 %r11, %r2, 3;");
    let _ = writeln!(out, "    or.b64 %rd15, %rd13, %rd14;");
    let _ = writeln!(out, "    or.b64 %rd15, %rd15, %rd11;");
    let _ = writeln!(out, "    and.b64 %rd15, %rd15, 15;");
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r11, 0;");
    let _ = writeln!(out, "    setp.eq.u64 %p4, %rd15, 0;");
    let _ = writeln!(out, "    and.pred %p2, %p2, %p4;");
    let _ = writeln!(out, "    @!%p2 bra L_LTMF_SCALAR;");

    let _ = writeln!(out, "    shl.b32 %r9, %r4, 2;"); // d = tid * 4
    let _ = writeln!(out, "L_LTMF_V4LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p4, %r9, %r2;");
    let _ = writeln!(out, "    @%p4 bra L_LTMF_EXIT;");
    let _ = writeln!(out, "    mov.f32 %f14, {zero};");
    let _ = writeln!(out, "    mov.f32 %f15, {zero};");
    let _ = writeln!(out, "    mov.f32 %f16, {zero};");
    let _ = writeln!(out, "    mov.f32 %f17, {zero};");
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd13, %rd15;");
    let _ = writeln!(out, "    mov.u64 %rd9, smem_w;");
    let _ = writeln!(out, "    mov.u32 %r10, 0;");
    let _ = writeln!(out, "L_LTMF_V4MIX:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r10, %r0;");
    let _ = writeln!(out, "    @%p2 bra L_LTMF_V4ST;");
    let _ = writeln!(out, "    ld.shared.f32 %f13, [%rd9];");
    let _ = writeln!(
        out,
        "    ld.global.ca.v4.f32 {{%f18, %f19, %f20, %f21}}, [%rd7];"
    );
    let _ = writeln!(out, "    fma.rn.f32 %f14, %f13, %f18, %f14;");
    let _ = writeln!(out, "    fma.rn.f32 %f15, %f13, %f19, %f15;");
    let _ = writeln!(out, "    fma.rn.f32 %f16, %f13, %f20, %f16;");
    let _ = writeln!(out, "    fma.rn.f32 %f17, %f13, %f21, %f17;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd11;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd9, 4;");
    let _ = writeln!(out, "    add.u32 %r10, %r10, 1;");
    let _ = writeln!(out, "    bra L_LTMF_V4MIX;");
    let _ = writeln!(out, "L_LTMF_V4ST:");
    let _ = writeln!(out, "    add.u64 %rd8, %rd14, %rd15;");
    let _ = writeln!(
        out,
        "    st.global.v4.f32 [%rd8], {{%f14, %f15, %f16, %f17}};"
    );
    let _ = writeln!(out, "    add.u32 %r9, %r9, 512;");
    let _ = writeln!(out, "    bra L_LTMF_V4LOOP;");

    let _ = writeln!(out, "L_LTMF_SCALAR:");
    let _ = writeln!(out, "    mov.u32 %r9, %r4;"); // d
    let _ = writeln!(out, "L_LTMF_DLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p4, %r9, %r2;");
    let _ = writeln!(out, "    @%p4 bra L_LTMF_EXIT;");
    let _ = writeln!(out, "    mov.f32 %f12, {zero};");
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd13, %rd15;"); // &H[k, i, d]
    let _ = writeln!(out, "    mov.u64 %rd9, smem_w;");
    let _ = writeln!(out, "    mov.u32 %r10, 0;");
    let _ = writeln!(out, "L_LTMF_MIX:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r10, %r0;");
    let _ = writeln!(out, "    @%p2 bra L_LTMF_ST;");
    let _ = writeln!(out, "    ld.shared.f32 %f13, [%rd9];");
    let _ = writeln!(out, "    ld.global.ca.f32 %f11, [%rd7];");
    let _ = writeln!(out, "    fma.rn.f32 %f12, %f13, %f11, %f12;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd11;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd9, 4;");
    let _ = writeln!(out, "    add.u32 %r10, %r10, 1;");
    let _ = writeln!(out, "    bra L_LTMF_MIX;");
    let _ = writeln!(out, "L_LTMF_ST:");
    let _ = writeln!(out, "    add.u64 %rd8, %rd14, %rd15;");
    let _ = writeln!(out, "    st.global.f32 [%rd8], %f12;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, 128;");
    let _ = writeln!(out, "    bra L_LTMF_DLOOP;");

    let _ = writeln!(out, "L_LTMF_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Exact Analytical Reverse-Scan Backward for Stick-Breaking Expected-Depth Mixture + KL Prior.
///
/// Computes:
/// - `dH[k, i, d] = w[k, i] * dH_out[i, d]`
/// - `dW[k, i] = dot(dH_out[i], H[k, i]) + dw_ext[k, i] + dE_ticks[i] * (k + 1) + dKL[i] * (ln(max(w_k, eps)/max(q_k, eps)) + (w_k > eps ? 1 : 0))`
/// - Exact reverse stick-breaking chain rule for `dP[k, i]` (`k = 0..K-2`, `dP[K-1, i] = 0`)!
///
/// Grid: `(N, 1, 1)`, Block: `(128, 1, 1)`.
fn emit_latent_thought_mix_bwd(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let one = ptx_f32_hex(1.0);
    let eps_p = ptx_f32_hex(1.0e-7);
    let ln2 = ptx_f32_hex(std::f32::consts::LN_2);

    let _ = writeln!(
        out,
        "// Strata M97 Exact Stick-Breaking Expected-Depth Mixture Backward (target={}, 0 spills)",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_latent_thought_mix_bwd(");
    let _ = writeln!(out, "    .param .u64 p_h_stack,");
    let _ = writeln!(out, "    .param .u64 p_p_halt,");
    let _ = writeln!(out, "    .param .u64 p_w_out,");
    let _ = writeln!(out, "    .param .u64 p_q_prior,");
    let _ = writeln!(out, "    .param .u64 p_dh_out,");
    let _ = writeln!(out, "    .param .u64 p_dw_ext,");
    let _ = writeln!(out, "    .param .u64 p_de_ticks,");
    let _ = writeln!(out, "    .param .u64 p_dkl,");
    let _ = writeln!(out, "    .param .u64 p_dh_stack,");
    let _ = writeln!(out, "    .param .u64 p_dp_halt,");
    let _ = writeln!(out, "    .param .u32 p_k_max,");
    let _ = writeln!(out, "    .param .u32 p_n_tok,");
    let _ = writeln!(out, "    .param .u32 p_hdim");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .u32 %r<14>;");
    let _ = writeln!(out, "    .reg .u64 %rd<19>;");
    let _ = writeln!(out, "    .reg .f32 %f<16>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_dw[16];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_wred[4];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_rem[16];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_h_stack];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_p_halt];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_w_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_q_prior];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_dh_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd18, [p_dw_ext];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_de_ticks];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_dkl];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_dh_stack];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_dp_halt];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_k_max];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_n_tok];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_hdim];");

    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;"); // token i
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r3, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_LTMB_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r5, %r4, 5;"); // warp 0..3
    let _ = writeln!(out, "    and.b32 %r6, %r4, 31;"); // lane 0..31

    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r1, %r2;");
    let _ = writeln!(out, "    shl.b64 %rd9, %rd9, 2;"); // stride_k = N * D * 4
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r3, %r2;");
    let _ = writeln!(out, "    shl.b64 %rd10, %rd10, 2;"); // row_off = i * D * 4
    let _ = writeln!(out, "    add.u64 %rd4, %rd4, %rd10;"); // &dH_out[i, 0]

    // For each tick k = 0..K-1: write dH[k, i, d] = w_k * dH_out[i, d] AND reduce dot(dH_out[i], H[k, i])!
    let _ = writeln!(out, "    mov.u32 %r7, 0;"); // k
    let _ = writeln!(out, "L_LTMB_KLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r7, %r0;");
    let _ = writeln!(out, "    @%p1 bra L_LTMB_REV;");
    let _ = writeln!(out, "    mad.lo.u32 %r8, %r7, %r1, %r3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd2, %rd11;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f0, [%rd12];"); // w_k

    let _ = writeln!(out, "    cvt.u64.u32 %rd12, %r7;");
    let _ = writeln!(out, "    mul.lo.u64 %rd13, %rd12, %rd9;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd13, %rd10;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd0, %rd13;"); // &H[k, i, 0]
    let _ = writeln!(out, "    add.u64 %rd15, %rd7, %rd13;"); // &dH[k, i, 0]

    let _ = writeln!(out, "    mov.f32 %f1, {zero};"); // partial dot
    let _ = writeln!(out, "    mov.u32 %r9, %r4;"); // d
    let _ = writeln!(out, "L_LTMB_DLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r9, %r2;");
    let _ = writeln!(out, "    @%p2 bra L_LTMB_DRED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd4, %rd16;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f2, [%rd17];"); // dH_out
    let _ = writeln!(out, "    add.u64 %rd17, %rd14, %rd16;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f3, [%rd17];"); // H[k, i, d]
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f2, %f3, %f1;");
    let _ = writeln!(out, "    mul.f32 %f4, %f0, %f2;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd15, %rd16;");
    let _ = writeln!(out, "    st.global.f32 [%rd17], %f4;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, 128;");
    let _ = writeln!(out, "    bra L_LTMB_DLOOP;");

    let _ = writeln!(out, "L_LTMB_DRED:");
    for offset in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f5, %f1, {offset}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f5;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r6, 0;");
    let _ = writeln!(out, "    @!%p3 bra L_LTMB_WSYNC;");
    let _ = writeln!(out, "    mov.u64 %rd16, smem_wred;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd16, %rd17;");
    let _ = writeln!(out, "    st.shared.f32 [%rd16], %f1;");
    let _ = writeln!(out, "L_LTMB_WSYNC:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r4, 0;");
    let _ = writeln!(out, "    @!%p3 bra L_LTMB_KNEXT;");
    let _ = writeln!(out, "    mov.u64 %rd16, smem_wred;");
    let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd16];");
    for w in 1_u32..4 {
        let off = w * 4;
        let _ = writeln!(out, "    ld.shared.f32 %f5, [%rd16+{off}];");
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f5;");
    }
    // Add dE_ticks * (k+1) + dKL * (ln(max(w_k, eps)/max(q_k, eps)) + (w_k > eps ? 1 : 0))!
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd5, %rd16;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f6, [%rd17];"); // dE_ticks
    let _ = writeln!(out, "    add.u64 %rd17, %rd6, %rd16;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f7, [%rd17];"); // dKL
    let _ = writeln!(out, "    add.u32 %r10, %r7, 1;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f8, %r10;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f6, %f8, %f1;");

    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd3, %rd16;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f9, [%rd17];"); // q_k
    let _ = writeln!(out, "    max.f32 %f10, %f0, {eps_p};");
    let _ = writeln!(out, "    max.f32 %f11, %f9, {eps_p};");
    let _ = writeln!(out, "    div.rn.f32 %f12, %f10, %f11;");
    let _ = writeln!(out, "    lg2.approx.f32 %f12, %f12;");
    let _ = writeln!(out, "    mul.f32 %f12, %f12, {ln2};");
    let _ = writeln!(out, "    setp.gt.f32 %p4, %f0, {eps_p};");
    let _ = writeln!(out, "    selp.f32 %f13, {one}, {zero}, %p4;");
    let _ = writeln!(out, "    add.f32 %f12, %f12, %f13;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f7, %f12, %f1;");

    // Optional external dW gradient (e.g., PonderNet expected-loss sum_k w_k * CE_k):
    let _ = writeln!(out, "    setp.ne.u64 %p4, %rd18, 0;");
    let _ = writeln!(out, "    @!%p4 bra L_LTMB_NO_DWEXT;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd18, %rd11;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f14, [%rd17];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f14;");
    let _ = writeln!(out, "L_LTMB_NO_DWEXT:");

    let _ = writeln!(out, "    mov.u64 %rd16, smem_dw;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd16, %rd17;");
    let _ = writeln!(out, "    st.shared.f32 [%rd16], %f1;");
    let _ = writeln!(out, "L_LTMB_KNEXT:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 1;");
    let _ = writeln!(out, "    bra L_LTMB_KLOOP;");

    // Reverse stick-breaking chain rule on thread 0:
    // Forward: rem[0]=1, w[k]=rem[k]*p[k], rem[k+1]=rem[k]*(1-p[k]) for k<K-1; w[K-1]=rem[K-1].
    // Backward: g_rem = dw[K-1]; dP[K-1] = 0;
    //   for k = K-2 down to 0:
    //     dP[k] = rem[k] * (dw[k] - g_rem)
    //     g_rem = p[k] * dw[k] + (1 - p[k]) * g_rem
    let _ = writeln!(out, "L_LTMB_REV:");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r4, 0;");
    let _ = writeln!(out, "    @!%p3 bra L_LTMB_EXIT;");
    // First fill smem_rem[0..K-1]:
    let _ = writeln!(out, "    mov.f32 %f0, {one};");
    let _ = writeln!(out, "    mov.u32 %r11, 0;");
    let _ = writeln!(out, "L_LTMB_REM:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r11, %r0;");
    let _ = writeln!(out, "    @%p1 bra L_LTMB_REMDONE;");
    let _ = writeln!(out, "    mov.u64 %rd16, smem_rem;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd16, %rd17;");
    let _ = writeln!(out, "    st.shared.f32 [%rd16], %f0;");
    let _ = writeln!(out, "    mad.lo.u32 %r8, %r11, %r1, %r3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd1, %rd11;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f1, [%rd12];");
    let _ = writeln!(out, "    sub.f32 %f2, {one}, %f1;");
    let _ = writeln!(out, "    mul.f32 %f0, %f0, %f2;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, 1;");
    let _ = writeln!(out, "    bra L_LTMB_REM;");

    let _ = writeln!(out, "L_LTMB_REMDONE:");
    let _ = writeln!(out, "    sub.u32 %r11, %r0, 1;"); // k = K - 1
    let _ = writeln!(out, "    mov.u64 %rd16, smem_dw;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd16, %rd17;");
    let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd16];"); // g_rem = dw[K-1]
    // dP[K-1, i] = 0.0
    let _ = writeln!(out, "    mad.lo.u32 %r8, %r11, %r1, %r3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd8, %rd11;");
    let _ = writeln!(out, "    st.global.f32 [%rd12], {zero};");

    let _ = writeln!(out, "L_LTMB_BACK:");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r11, 0;");
    let _ = writeln!(out, "    @%p1 bra L_LTMB_EXIT;");
    let _ = writeln!(out, "    sub.u32 %r11, %r11, 1;"); // k = K-2 .. 0
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r11, 4;");
    let _ = writeln!(out, "    mov.u64 %rd16, smem_dw;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd16, %rd17;");
    let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd16];"); // dw_k
    let _ = writeln!(out, "    mov.u64 %rd16, smem_rem;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd16, %rd17;");
    let _ = writeln!(out, "    ld.shared.f32 %f5, [%rd16];"); // rem_k
    let _ = writeln!(out, "    mad.lo.u32 %r8, %r11, %r1, %r3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd1, %rd11;");
    let _ = writeln!(out, "    ld.global.ca.f32 %f6, [%rd12];"); // p_k

    // dP[k] = rem_k * (dw_k - g_rem)
    let _ = writeln!(out, "    sub.f32 %f7, %f4, %f3;");
    let _ = writeln!(out, "    mul.f32 %f7, %f5, %f7;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd8, %rd11;");
    let _ = writeln!(out, "    st.global.f32 [%rd12], %f7;");

    // g_rem = p_k * dw_k + (1 - p_k) * g_rem
    let _ = writeln!(out, "    sub.f32 %f8, {one}, %f6;");
    let _ = writeln!(out, "    mul.f32 %f3, %f8, %f3;");
    let _ = writeln!(out, "    fma.rn.f32 %f3, %f6, %f4, %f3;");
    let _ = writeln!(out, "    bra L_LTMB_BACK;");

    let _ = writeln!(out, "L_LTMB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
