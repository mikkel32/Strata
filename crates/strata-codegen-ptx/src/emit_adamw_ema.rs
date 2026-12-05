//! Milestone 35 — Single-Pass Vectorized Multi-Tensor `AdamW + Global L2 GradClip + EMA Teacher`
//! + Zero-Grad PTX Kernels (100% Zero-Host-Sync & CUDA-Graph Capturable!).
//!
//! Replaces ~800 per-parameter PyTorch optimizer/clip/zero_grad/EMA/FP16-cast launches per step
//! with **3 GPU launches** reading student weights `theta_S` from HBM ONCE:
//! 1. `strata_rt_multi_grad_norm_sq`: vectorized `v4.f32` global squared L2 norm across all params.
//! 2. `strata_rt_compute_clip_scale`: 1-thread GPU clip factor `min(1.0, max_norm / norm)` (0 sync!).
//! 3. `strata_rt_multi_adamw_ema_step`: vectorized `v4.f32` single-pass fused:
//!    - Grad clip + optional in-pass `grad = 0`
//!    - Decoupled AdamW with per-tensor `wd_flag` (applies cosine WD to 2D+ weights, skips 1D/tokens)
//!    - Fused EMA Teacher update `theta_T = m * theta_T + (1 - m) * theta_S_new`
//!    - Optional fused FP32->FP16/BF16 Teacher weight mirror write (`theta_T_half`)!
//!
//! Reads `(lr, wd, ema_m, beta1, beta2, inv_bc1, inv_bc2, eps)` from a 32-byte GPU schedule buffer
//! so cosine schedules advance inside a captured CUDA Graph without ever re-capturing!

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M35 fused multi-tensor AdamW+EMA kernels.
pub fn emit_adamw_ema_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_adamw_ema_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M35 fused multi-tensor AdamW + GradClip + EMA kernels.
pub(crate) fn emit_adamw_ema_kernels(target: PtxTarget, out: &mut String) {
    emit_multi_grad_norm_sq(out);
    out.push('\n');
    emit_compute_clip_scale(out);
    out.push('\n');
    emit_multi_adamw_ema_step(target, out);
}

/// Helper: convert `src_f` (`f32`) to `.b16` (`f16` on `sm_75`, `bf16` on `sm_80`/`sm_90`).
fn emit_f32_to_half(target: PtxTarget, dst_rh: &str, src_f: &str, out: &mut String) {
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cvt.rn.bf16.f32 {dst_rh}, {src_f};");
    } else {
        let _ = writeln!(out, "    cvt.rn.f16.f32 {dst_rh}, {src_f};");
    }
}

/// Multi-Tensor Vectorized Global Squared Gradient L2 Norm.
///
/// Descriptor `p_param_desc` is an array of `64-byte` structs per parameter tensor:
/// `+0: theta_s (u64)`, `+8: grad (u64)`, `+16: m (u64)`, `+24: v (u64)`,
/// `+32: theta_t (u64, 0 if none)`, `+40: theta_t_half (u64, 0 if none)`,
/// `+48: n_elems (u32)`, `+52: wd_flag (u32)`, `+56: pad (u64)`.
/// Chunk map `p_chunk_map` is `[n_chunks, 2]` (`u32`: `tensor_idx`, `elem_off`), `4096` elems/CTA.
/// Grid: `(n_chunks, 1, 1)`, Block: `(256, 1, 1)`.
fn emit_multi_grad_norm_sq(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_rt_multi_grad_norm_sq(");
    let _ = writeln!(out, "    .param .u64 p_param_desc,");
    let _ = writeln!(out, "    .param .u64 p_chunk_map,");
    let _ = writeln!(out, "    .param .u64 p_sum_sq_out,");
    let _ = writeln!(out, "    .param .u32 p_n_chunks");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<14>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<8>;");
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_r[32];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_param_desc];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_chunk_map];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_sum_sq_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_chunks];");

    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r1, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_MGN_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r2, %tid.x;"); // 0..255
    let _ = writeln!(out, "    shr.u32 %r3, %r2, 5;"); // warp 0..7
    let _ = writeln!(out, "    and.b32 %r4, %r2, 31;"); // lane 0..31

    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r1, 8;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd1, %rd3;");
    let _ = writeln!(out, "    ld.global.u32 %r5, [%rd3];"); // tensor_idx
    let _ = writeln!(out, "    ld.global.u32 %r6, [%rd3+4];"); // elem_off

    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r5, 64;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd4;");
    let _ = writeln!(out, "    ld.global.u64 %rd5, [%rd4+8];"); // grad_ptr
    let _ = writeln!(out, "    ld.global.u32 %r7, [%rd4+48];"); // n_elems
    let _ = writeln!(out, "    setp.eq.u64 %p0, %rd5, 0;");
    let _ = writeln!(out, "    @%p0 bra L_MGN_EXIT;");

    // Chunk covers [elem_off .. min(elem_off + 4096, n_elems))
    let _ = writeln!(out, "    add.u32 %r8, %r6, 4096;");
    let _ = writeln!(out, "    min.u32 %r8, %r8, %r7;"); // chunk_end
    let _ = writeln!(out, "    mov.f32 %f0, {zero_hex};");

    // 4-wide vectorized loop: each thread handles 4 elements at a time, stride 1024!
    let _ = writeln!(out, "    shl.b32 %r9, %r2, 2;");
    let _ = writeln!(out, "    add.u32 %r9, %r6, %r9;");
    let _ = writeln!(out, "L_MGN_V4:");
    let _ = writeln!(out, "    add.u32 %r10, %r9, 3;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r10, %r8;");
    let _ = writeln!(out, "    @!%p1 bra L_MGN_TAIL;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd5, %rd6;");
    let _ = writeln!(out, "    ld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd6];");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f1, %f1, %f0;");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f2, %f2, %f0;");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f3, %f3, %f0;");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f4, %f4, %f0;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, 1024;");
    let _ = writeln!(out, "    bra L_MGN_V4;");

    // Scalar tail for final <4 elements
    let _ = writeln!(out, "L_MGN_TAIL:");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r9, %r8;");
    let _ = writeln!(out, "    @!%p1 bra L_MGN_RED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd5, %rd6;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd6];");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f1, %f1, %f0;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, 1;");
    let _ = writeln!(out, "    bra L_MGN_TAIL;");

    // 8-warp CTA reduction -> 1 atomic add into sum_sq_out
    let _ = writeln!(out, "L_MGN_RED:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f1, %f0, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f1;");
    }
    let _ = writeln!(out, "    mov.u64 %rd7, smem_r;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r4, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_MGN_S1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd7, %rd8;");
    let _ = writeln!(out, "    st.shared.f32 [%rd8], %f0;");
    let _ = writeln!(out, "L_MGN_S1:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r2, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_MGN_EXIT;");
    let _ = writeln!(out, "    ld.shared.f32 %f0, [%rd7];");
    for w in 1_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd7+{}];", w * 4);
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f1;");
    }
    let _ = writeln!(out, "    atom.global.add.f32 %f2, [%rd2], %f0;");

    let _ = writeln!(out, "L_MGN_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Zero-Host-Sync GPU Clip Scale Computation (`Grid=(1,1,1), Block=(1,1,1)`).
///
/// Reads `sum_sq = sum_sq_ptr[0]`, computes `norm = sqrt(sum_sq)`, writes:
/// - `clip_scale_out[0] = (max_norm > 0 && norm > max_norm) ? (max_norm / (norm + 1e-6)) : 1.0`
/// - `grad_norm_out[0] = norm` (if non-null).
fn emit_compute_clip_scale(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let eps_hex = ptx_f32_hex(1e-6);

    let _ = writeln!(out, ".visible .entry strata_rt_compute_clip_scale(");
    let _ = writeln!(out, "    .param .u64 p_sum_sq,");
    let _ = writeln!(out, "    .param .u64 p_clip_scale_out,");
    let _ = writeln!(out, "    .param .u64 p_grad_norm_out,");
    let _ = writeln!(out, "    .param .f32 p_max_norm");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u64 %rd<4>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_sum_sq];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_clip_scale_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_grad_norm_out];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_max_norm];");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd0];");
    let _ = writeln!(out, "    sqrt.rn.f32 %f1, %f1;"); // norm
    let _ = writeln!(out, "    setp.ne.u64 %p0, %rd2, 0;");
    let _ = writeln!(out, "    @%p0 st.global.f32 [%rd2], %f1;");
    let _ = writeln!(out, "    add.f32 %f2, %f1, {eps_hex};");
    let _ = writeln!(out, "    div.rn.f32 %f3, %f0, %f2;"); // max_norm / (norm + 1e-6)
    let _ = writeln!(out, "    setp.gt.f32 %p1, %f0, {zero_hex};");
    let _ = writeln!(out, "    setp.gt.f32 %p2, %f1, %f0;");
    let _ = writeln!(out, "    and.pred %p1, %p1, %p2;");
    let _ = writeln!(out, "    selp.f32 %f4, %f3, {one_hex}, %p1;");
    let _ = writeln!(out, "    st.global.f32 [%rd1], %f4;");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Single-Pass Vectorized Multi-Tensor `AdamW + GradClip + EMA Teacher + FP16 Mirror + ZeroGrad`.
///
/// GPU schedule buffer `p_sched_f32` (`8` floats = `32 B`):
///   `[0] lr`, `[1] weight_decay`, `[2] ema_momentum`, `[3] beta1`,
///   `[4] beta2`, `[5] inv_bc1 = 1/(1-beta1^t)`, `[6] inv_bc2 = 1/(1-beta2^t)`, `[7] eps`.
/// Grid: `(n_chunks, 1, 1)`, Block: `(256, 1, 1)` (`4096` elems/CTA).
fn emit_multi_adamw_ema_step(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);

    let _ = writeln!(
        out,
        "// Strata M35 Single-Pass Vectorized Multi-Tensor AdamW + GradClip + EMA + ZeroGrad (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_multi_adamw_ema_step(");
    let _ = writeln!(out, "    .param .u64 p_param_desc,");
    let _ = writeln!(out, "    .param .u64 p_chunk_map,");
    let _ = writeln!(out, "    .param .u64 p_sched_f32,");
    let _ = writeln!(out, "    .param .u64 p_clip_scale_ptr,");
    let _ = writeln!(out, "    .param .u32 p_n_chunks,");
    let _ = writeln!(out, "    .param .u32 p_zero_grad");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<8>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<18>;");
    let _ = writeln!(out, "    .reg .f32 %fs<14>;"); // schedule scalars
    let _ = writeln!(out, "    .reg .f32 %fw<4>;"); // v4 student weights
    let _ = writeln!(out, "    .reg .f32 %fg<4>;"); // v4 grads
    let _ = writeln!(out, "    .reg .f32 %fm<4>;"); // v4 first moments
    let _ = writeln!(out, "    .reg .f32 %fv<4>;"); // v4 second moments
    let _ = writeln!(out, "    .reg .f32 %ft<4>;"); // v4 teacher weights / scratch

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_param_desc];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_chunk_map];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_sched_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_clip_scale_ptr];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_chunks];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_zero_grad];");

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_MAE_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");

    // Load 8 schedule scalars + clip_scale
    for j in 0_u32..8 {
        let _ = writeln!(out, "    ld.global.f32 %fs{j}, [%rd2+{}];", j * 4);
    }
    // fs0=lr, fs1=wd, fs2=ema_m, fs3=b1, fs4=b2, fs5=inv_bc1, fs6=inv_bc2, fs7=eps
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd3, 0;");
    let _ = writeln!(out, "    mov.f32 %fs8, {one_hex};");
    let _ = writeln!(out, "    @%p1 ld.global.f32 %fs8, [%rd3];"); // clip_scale
    let _ = writeln!(out, "    sub.f32 %fs9, {one_hex}, %fs3;"); // 1 - b1
    let _ = writeln!(out, "    sub.f32 %fs10, {one_hex}, %fs4;"); // 1 - b2
    let _ = writeln!(out, "    sub.f32 %fs11, {one_hex}, %fs2;"); // 1 - ema_m

    // Load chunk_map[ctaid.x] -> (tensor_idx, elem_off)
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r2, 8;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd4;");
    let _ = writeln!(out, "    ld.global.u32 %r4, [%rd4];"); // tensor_idx
    let _ = writeln!(out, "    ld.global.u32 %r5, [%rd4+4];"); // elem_off

    // Load 64-byte param descriptor
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r4, 64;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd4;");
    let _ = writeln!(out, "    ld.global.u64 %rd5, [%rd4];"); // theta_s
    let _ = writeln!(out, "    ld.global.u64 %rd6, [%rd4+8];"); // grad
    let _ = writeln!(out, "    ld.global.u64 %rd7, [%rd4+16];"); // m
    let _ = writeln!(out, "    ld.global.u64 %rd8, [%rd4+24];"); // v
    let _ = writeln!(out, "    ld.global.u64 %rd9, [%rd4+32];"); // theta_t (optional)
    let _ = writeln!(out, "    ld.global.u64 %rd10, [%rd4+40];"); // theta_t_half (optional)
    let _ = writeln!(out, "    ld.global.u32 %r6, [%rd4+48];"); // n_elems
    let _ = writeln!(out, "    ld.global.u32 %r7, [%rd4+52];"); // wd_flag

    let _ = writeln!(out, "    setp.eq.u64 %p0, %rd6, 0;");
    let _ = writeln!(out, "    @%p0 bra L_MAE_EXIT;");

    // Effective weight decay factor: w_decay = 1.0 - lr * (wd_flag ? wd : 0.0)
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r7, 0;");
    let _ = writeln!(out, "    selp.f32 %fs12, %fs1, {zero_hex}, %p2;");
    let _ = writeln!(out, "    mul.f32 %fs12, %fs0, %fs12;");
    let _ = writeln!(out, "    sub.f32 %fs12, {one_hex}, %fs12;"); // 1 - lr*eff_wd
    let _ = writeln!(out, "    neg.f32 %fs13, %fs0;"); // -lr

    let _ = writeln!(out, "    setp.ne.u64 %p3, %rd9, 0;"); // has_ema_t
    let _ = writeln!(out, "    setp.ne.u64 %p4, %rd10, 0;"); // has_ema_t_half
    let _ = writeln!(out, "    setp.ne.u32 %p5, %r1, 0;"); // zero_grad

    let _ = writeln!(out, "    add.u32 %r8, %r5, 4096;");
    let _ = writeln!(out, "    min.u32 %r8, %r8, %r6;"); // chunk_end

    // ---- 4-WIDE VECTORIZED LOOP (128-bit coalesced v4.f32 loads & stores!) ----
    let _ = writeln!(out, "    shl.b32 %r9, %r3, 2;");
    let _ = writeln!(out, "    add.u32 %r9, %r5, %r9;");
    let _ = writeln!(out, "L_MAE_V4:");
    let _ = writeln!(out, "    add.u32 %r10, %r9, 3;");
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r10, %r8;");
    let _ = writeln!(out, "    @!%p6 bra L_MAE_TAIL;");

    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd5, %rd11;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fw0, %fw1, %fw2, %fw3}}, [%rd12];"
    );
    let _ = writeln!(out, "    add.u64 %rd13, %rd6, %rd11;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd13];"
    );
    let _ = writeln!(out, "    add.u64 %rd14, %rd7, %rd11;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fm0, %fm1, %fm2, %fm3}}, [%rd14];"
    );
    let _ = writeln!(out, "    add.u64 %rd15, %rd8, %rd11;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fv0, %fv1, %fv2, %fv3}}, [%rd15];"
    );

    for k in 0_u32..4 {
        let _ = writeln!(out, "    mul.f32 %fg{k}, %fg{k}, %fs8;"); // g = grad * clip_scale
        let _ = writeln!(out, "    mul.f32 %fm{k}, %fm{k}, %fs3;");
        let _ = writeln!(out, "    fma.rn.f32 %fm{k}, %fg{k}, %fs9, %fm{k};"); // m_new
        let _ = writeln!(out, "    mul.f32 %fv{k}, %fv{k}, %fs4;");
        let _ = writeln!(out, "    mul.f32 %ft0, %fg{k}, %fg{k};");
        let _ = writeln!(out, "    fma.rn.f32 %fv{k}, %ft0, %fs10, %fv{k};"); // v_new
        let _ = writeln!(out, "    mul.f32 %ft0, %fm{k}, %fs5;"); // m_hat
        let _ = writeln!(out, "    mul.f32 %ft1, %fv{k}, %fs6;"); // v_hat
        let _ = writeln!(out, "    sqrt.rn.f32 %ft1, %ft1;");
        let _ = writeln!(out, "    add.f32 %ft1, %ft1, %fs7;");
        let _ = writeln!(out, "    div.rn.f32 %ft0, %ft0, %ft1;"); // step
        let _ = writeln!(out, "    mul.f32 %fw{k}, %fw{k}, %fs12;"); // w * (1 - lr*wd)
        let _ = writeln!(out, "    fma.rn.f32 %fw{k}, %ft0, %fs13, %fw{k};"); // w_new
    }

    let _ = writeln!(
        out,
        "    st.global.v4.f32 [%rd12], {{%fw0, %fw1, %fw2, %fw3}};"
    );
    let _ = writeln!(
        out,
        "    st.global.v4.f32 [%rd14], {{%fm0, %fm1, %fm2, %fm3}};"
    );
    let _ = writeln!(
        out,
        "    st.global.v4.f32 [%rd15], {{%fv0, %fv1, %fv2, %fv3}};"
    );

    // Optional fused zero_grad in the same pass!
    let _ = writeln!(out, "    @!%p5 bra L_MAE_V4_EMA;");
    let _ = writeln!(out, "    mov.f32 %ft0, {zero_hex};");
    let _ = writeln!(
        out,
        "    st.global.v4.f32 [%rd13], {{%ft0, %ft0, %ft0, %ft0}};"
    );

    // Optional fused EMA Teacher update (theta_T = m*theta_T + (1-m)*theta_S_new) + half mirror!
    let _ = writeln!(out, "L_MAE_V4_EMA:");
    let _ = writeln!(out, "    @!%p3 bra L_MAE_V4_NEXT;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd9, %rd11;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%ft0, %ft1, %ft2, %ft3}}, [%rd16];"
    );
    for k in 0_u32..4 {
        let _ = writeln!(out, "    mul.f32 %ft{k}, %ft{k}, %fs2;");
        let _ = writeln!(out, "    fma.rn.f32 %ft{k}, %fw{k}, %fs11, %ft{k};");
    }
    let _ = writeln!(
        out,
        "    st.global.v4.f32 [%rd16], {{%ft0, %ft1, %ft2, %ft3}};"
    );
    let _ = writeln!(out, "    @!%p4 bra L_MAE_V4_NEXT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r9, 2;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd10, %rd17;");
    for k in 0_u32..4 {
        emit_f32_to_half(target, &format!("%rh{k}"), &format!("%ft{k}"), out);
    }
    let _ = writeln!(
        out,
        "    st.global.v4.b16 [%rd17], {{%rh0, %rh1, %rh2, %rh3}};"
    );

    let _ = writeln!(out, "L_MAE_V4_NEXT:");
    let _ = writeln!(out, "    add.u32 %r9, %r9, 1024;");
    let _ = writeln!(out, "    bra L_MAE_V4;");

    // ---- SCALAR TAIL (<4 elements at tensor end) ----
    let _ = writeln!(out, "L_MAE_TAIL:");
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r9, %r8;");
    let _ = writeln!(out, "    @!%p6 bra L_MAE_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd5, %rd11;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd6, %rd11;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd7, %rd11;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd8, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %fw0, [%rd12];");
    let _ = writeln!(out, "    ld.global.f32 %fg0, [%rd13];");
    let _ = writeln!(out, "    ld.global.f32 %fm0, [%rd14];");
    let _ = writeln!(out, "    ld.global.f32 %fv0, [%rd15];");
    let _ = writeln!(out, "    mul.f32 %fg0, %fg0, %fs8;");
    let _ = writeln!(out, "    mul.f32 %fm0, %fm0, %fs3;");
    let _ = writeln!(out, "    fma.rn.f32 %fm0, %fg0, %fs9, %fm0;");
    let _ = writeln!(out, "    mul.f32 %fv0, %fv0, %fs4;");
    let _ = writeln!(out, "    mul.f32 %ft0, %fg0, %fg0;");
    let _ = writeln!(out, "    fma.rn.f32 %fv0, %ft0, %fs10, %fv0;");
    let _ = writeln!(out, "    mul.f32 %ft0, %fm0, %fs5;");
    let _ = writeln!(out, "    mul.f32 %ft1, %fv0, %fs6;");
    let _ = writeln!(out, "    sqrt.rn.f32 %ft1, %ft1;");
    let _ = writeln!(out, "    add.f32 %ft1, %ft1, %fs7;");
    let _ = writeln!(out, "    div.rn.f32 %ft0, %ft0, %ft1;");
    let _ = writeln!(out, "    mul.f32 %fw0, %fw0, %fs12;");
    let _ = writeln!(out, "    fma.rn.f32 %fw0, %ft0, %fs13, %fw0;");
    let _ = writeln!(out, "    st.global.f32 [%rd12], %fw0;");
    let _ = writeln!(out, "    st.global.f32 [%rd14], %fm0;");
    let _ = writeln!(out, "    st.global.f32 [%rd15], %fv0;");
    let _ = writeln!(out, "    @!%p5 bra L_MAE_T_EMA;");
    let _ = writeln!(out, "    mov.f32 %ft0, {zero_hex};");
    let _ = writeln!(out, "    st.global.f32 [%rd13], %ft0;");
    let _ = writeln!(out, "L_MAE_T_EMA:");
    let _ = writeln!(out, "    @!%p3 bra L_MAE_T_NEXT;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd9, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %ft0, [%rd16];");
    let _ = writeln!(out, "    mul.f32 %ft0, %ft0, %fs2;");
    let _ = writeln!(out, "    fma.rn.f32 %ft0, %fw0, %fs11, %ft0;");
    let _ = writeln!(out, "    st.global.f32 [%rd16], %ft0;");
    let _ = writeln!(out, "    @!%p4 bra L_MAE_T_NEXT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r9, 2;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd10, %rd17;");
    emit_f32_to_half(target, "%rh0", "%ft0", out);
    let _ = writeln!(out, "    st.global.b16 [%rd17], %rh0;");
    let _ = writeln!(out, "L_MAE_T_NEXT:");
    let _ = writeln!(out, "    add.u32 %r9, %r9, 1;");
    let _ = writeln!(out, "    bra L_MAE_TAIL;");

    let _ = writeln!(out, "L_MAE_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
