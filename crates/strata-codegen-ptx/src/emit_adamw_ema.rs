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

/// Emit all M35/M43 fused multi-tensor AdamW + GradClip + EMA kernels (FP32 and block-scaled Q16).
pub(crate) fn emit_adamw_ema_kernels(target: PtxTarget, out: &mut String) {
    emit_multi_grad_norm_sq(out);
    out.push('\n');
    emit_compute_clip_scale(out);
    out.push('\n');
    emit_multi_adamw_ema_step(target, out);
    out.push('\n');
    emit_multi_adamw_ema_step_q16(target, out);
    out.push('\n');
    emit_finalize_ternary_gammas(out);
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
    let _ = writeln!(out, "    .reg .pred %p<13>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<22>;");
    let _ = writeln!(out, "    .reg .u64 %rd<20>;");
    let _ = writeln!(out, "    .reg .f32 %fs<17>;"); // schedule scalars + thr + abs_acc
    let _ = writeln!(out, "    .reg .f32 %fw<4>;"); // v4 student weights
    let _ = writeln!(out, "    .reg .f32 %fg<4>;"); // v4 grads
    let _ = writeln!(out, "    .reg .f32 %fm<4>;"); // v4 first moments
    let _ = writeln!(out, "    .reg .f32 %fv<4>;"); // v4 second moments
    let _ = writeln!(out, "    .reg .f32 %ft<4>;"); // v4 teacher weights / scratch
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_abs[32];");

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
    let _ = writeln!(out, "    ld.global.u64 %rd9, [%rd4+32];"); // theta_t OR ternary_u8_out
    let _ = writeln!(out, "    ld.global.u64 %rd10, [%rd4+40];"); // half_mirror (EMA / Student / STE)
    let _ = writeln!(out, "    ld.global.u32 %r6, [%rd4+48];"); // n_elems
    let _ = writeln!(out, "    ld.global.u32 %r7, [%rd4+52];"); // flags: b0=wd, b1=student_half, b2=ternary_repack
    let _ = writeln!(out, "    ld.global.u64 %rd18, [%rd4+56];"); // gamma_meta_ptr ([cur_gamma, next_abs_sum, inv_n])

    let _ = writeln!(out, "    setp.eq.u64 %p0, %rd6, 0;");
    let _ = writeln!(out, "    @%p0 bra L_MAE_EXIT;");

    // Effective weight decay factor: w_decay = 1.0 - lr * ((flags & 1) ? wd : 0.0)
    let _ = writeln!(out, "    and.b32 %r11, %r7, 1;");
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r11, 0;");
    let _ = writeln!(out, "    selp.f32 %fs12, %fs1, {zero_hex}, %p2;");
    let _ = writeln!(out, "    mul.f32 %fs12, %fs0, %fs12;");
    let _ = writeln!(out, "    sub.f32 %fs12, {one_hex}, %fs12;"); // 1 - lr*eff_wd
    let _ = writeln!(out, "    neg.f32 %fs13, %fs0;"); // -lr

    let _ = writeln!(out, "    and.b32 %r12, %r7, 2;");
    let _ = writeln!(out, "    setp.ne.u32 %p7, %r12, 0;"); // flag student_half_mirror
    let _ = writeln!(out, "    and.b32 %r13, %r7, 4;");
    let _ = writeln!(out, "    setp.ne.u32 %p8, %r13, 0;"); // flag ternary_twobit_repack
    let _ = writeln!(out, "    and.b32 %r19, %r7, 8;");
    let _ = writeln!(out, "    setp.ne.u32 %p11, %r19, 0;"); // flag dual_student_half (+56)

    let _ = writeln!(out, "    setp.ne.u64 %p3, %rd9, 0;"); // has_ema_t (only if !ternary)
    let _ = writeln!(out, "    setp.eq.u32 %p9, %r13, 0;");
    let _ = writeln!(out, "    and.pred %p3, %p3, %p9;"); // has_ema_t = (rd9 != 0) && !ternary
    let _ = writeln!(out, "    setp.ne.u64 %p10, %rd18, 0;");
    let _ = writeln!(out, "    and.pred %p11, %p11, %p9;");
    let _ = writeln!(out, "    and.pred %p11, %p11, %p10;"); // has_dual_student_half = (flags&8)&&!(flags&4)&&(rd18!=0)
    let _ = writeln!(out, "    setp.ne.u64 %p4, %rd10, 0;"); // has_half_mirror
    let _ = writeln!(out, "    and.pred %p7, %p7, %p4;"); // has_student_half
    let _ = writeln!(out, "    setp.ne.u32 %p5, %r1, 0;"); // zero_grad

    // Load ternary threshold `thr = cur_gamma * 0.5` and `-thr` if ternary_repack active!
    let half_hex = ptx_f32_hex(0.5);
    let _ = writeln!(out, "    mov.f32 %fs14, {half_hex};"); // +thr
    let _ = writeln!(out, "    mov.f32 %fs15, {zero_hex};"); // -thr
    let _ = writeln!(out, "    mov.f32 %fs16, {zero_hex};"); // local abs_sum accumulator
    let _ = writeln!(out, "    @!%p8 bra L_MAE_NOTERN_INIT;");
    let _ = writeln!(out, "    setp.ne.u64 %p9, %rd18, 0;");
    let _ = writeln!(out, "    @%p9 ld.global.f32 %fs14, [%rd18];"); // cur_gamma
    let _ = writeln!(out, "    mul.f32 %fs14, %fs14, {half_hex};"); // +thr = 0.5 * cur_gamma
    let _ = writeln!(out, "    neg.f32 %fs15, %fs14;"); // -thr
    let _ = writeln!(out, "L_MAE_NOTERN_INIT:");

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
    let _ = writeln!(out, "    @!%p3 bra L_MAE_V4_SMIRROR;");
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
    let _ = writeln!(out, "    @!%p4 bra L_MAE_V4_DUALS;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r9, 2;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd10, %rd17;");
    for k in 0_u32..4 {
        emit_f32_to_half(target, &format!("%rh{k}"), &format!("%ft{k}"), out);
    }
    let _ = writeln!(
        out,
        "    st.global.v4.b16 [%rd17], {{%rh0, %rh1, %rh2, %rh3}};"
    );
    let _ = writeln!(out, "L_MAE_V4_DUALS:");
    let _ = writeln!(out, "    @!%p11 bra L_MAE_V4_NEXT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r9, 2;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd18, %rd17;");
    for k in 0_u32..4 {
        emit_f32_to_half(target, &format!("%rh{k}"), &format!("%fw{k}"), out);
    }
    let _ = writeln!(
        out,
        "    st.global.v4.b16 [%rd17], {{%rh0, %rh1, %rh2, %rh3}};"
    );
    let _ = writeln!(out, "    bra L_MAE_V4_NEXT;");

    // Optional fused Student FP16/BF16 weight mirror write (`flags & 2`, ZERO extra HBM reads!)
    let _ = writeln!(out, "L_MAE_V4_SMIRROR:");
    let _ = writeln!(out, "    @!%p7 bra L_MAE_V4_TERN;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r9, 2;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd10, %rd17;");
    for k in 0_u32..4 {
        emit_f32_to_half(target, &format!("%rh{k}"), &format!("%fw{k}"), out);
    }
    let _ = writeln!(
        out,
        "    st.global.v4.b16 [%rd17], {{%rh0, %rh1, %rh2, %rh3}};"
    );
    let _ = writeln!(out, "    bra L_MAE_V4_NEXT;");

    // Optional M41 In-Kernel Fused `TwoBitFast` Ternary Repack + absmean sum (`flags & 4`)!
    // Exact 2-bit two's complement: `0 = 0`, `1 = +1`, `3 = -1` (matches `strata_rt_jagged_t158_tc`!).
    let neg_one_hex = ptx_f32_hex(-1.0);
    let _ = writeln!(out, "L_MAE_V4_TERN:");
    let _ = writeln!(out, "    @!%p8 bra L_MAE_V4_NEXT;");
    let _ = writeln!(out, "    mov.u32 %r14, 0;"); // packed byte
    for k in 0_u32..4 {
        let shift = k * 2;
        let _ = writeln!(out, "    abs.f32 %ft0, %fw{k};");
        let _ = writeln!(out, "    add.f32 %fs16, %fs16, %ft0;");
        let _ = writeln!(out, "    setp.gt.f32 %p9, %fw{k}, %fs14;"); // > +thr
        let _ = writeln!(out, "    setp.lt.f32 %p10, %fw{k}, %fs15;"); // < -thr
        let _ = writeln!(out, "    selp.u32 %r15, 1, 0, %p9;");
        let _ = writeln!(out, "    selp.u32 %r15, 3, %r15, %p10;");
        if shift > 0 {
            let _ = writeln!(out, "    shl.b32 %r15, %r15, {shift};");
        }
        let _ = writeln!(out, "    or.b32 %r14, %r14, %r15;");
        let _ = writeln!(out, "    selp.f32 %ft1, {one_hex}, {zero_hex}, %p9;");
        let _ = writeln!(out, "    selp.f32 %ft1, {neg_one_hex}, %ft1, %p10;");
        emit_f32_to_half(target, &format!("%rh{k}"), "%ft1", out);
    }
    let _ = writeln!(out, "    shr.u32 %r16, %r9, 2;"); // byte index = elem_idx / 4
    let _ = writeln!(out, "    cvt.u64.u32 %rd16, %r16;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd9, %rd16;");
    let _ = writeln!(out, "    st.global.u8 [%rd16], %r14;");
    let _ = writeln!(out, "    @!%p4 bra L_MAE_V4_NEXT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r9, 2;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd10, %rd17;");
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
    let _ = writeln!(out, "    @!%p6 bra L_MAE_TERN_ABS;");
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
    let _ = writeln!(out, "    @!%p3 bra L_MAE_T_SMIRROR;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd9, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %ft0, [%rd16];");
    let _ = writeln!(out, "    mul.f32 %ft0, %ft0, %fs2;");
    let _ = writeln!(out, "    fma.rn.f32 %ft0, %fw0, %fs11, %ft0;");
    let _ = writeln!(out, "    st.global.f32 [%rd16], %ft0;");
    let _ = writeln!(out, "    @!%p4 bra L_MAE_T_DUALS;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r9, 2;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd10, %rd17;");
    emit_f32_to_half(target, "%rh0", "%ft0", out);
    let _ = writeln!(out, "    st.global.b16 [%rd17], %rh0;");
    let _ = writeln!(out, "L_MAE_T_DUALS:");
    let _ = writeln!(out, "    @!%p11 bra L_MAE_T_NEXT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r9, 2;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd18, %rd17;");
    emit_f32_to_half(target, "%rh0", "%fw0", out);
    let _ = writeln!(out, "    st.global.b16 [%rd17], %rh0;");
    let _ = writeln!(out, "    bra L_MAE_T_NEXT;");
    let _ = writeln!(out, "L_MAE_T_SMIRROR:");
    let _ = writeln!(out, "    @!%p7 bra L_MAE_T_NEXT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r9, 2;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd10, %rd17;");
    emit_f32_to_half(target, "%rh0", "%fw0", out);
    let _ = writeln!(out, "    st.global.b16 [%rd17], %rh0;");
    let _ = writeln!(out, "L_MAE_T_NEXT:");
    let _ = writeln!(out, "    add.u32 %r9, %r9, 1;");
    let _ = writeln!(out, "    bra L_MAE_TAIL;");

    // Uniform CTA reduction for ternary abs_sum (`flags & 4`, 1 atomic per 4096 elems!)
    let _ = writeln!(out, "L_MAE_TERN_ABS:");
    let _ = writeln!(out, "    @!%p8 bra L_MAE_EXIT;");
    let _ = writeln!(out, "    setp.eq.u64 %p9, %rd18, 0;");
    let _ = writeln!(out, "    @%p9 bra L_MAE_EXIT;");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft0, %fs16, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %fs16, %fs16, %ft0;");
    }
    let _ = writeln!(out, "    shr.u32 %r17, %r3, 5;"); // warp 0..7
    let _ = writeln!(out, "    and.b32 %r18, %r3, 31;"); // lane 0..31
    let _ = writeln!(out, "    mov.u64 %rd19, smem_abs;");
    let _ = writeln!(out, "    setp.eq.u32 %p9, %r18, 0;");
    let _ = writeln!(out, "    @!%p9 bra L_MAE_TAB_B;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r17, 4;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd19, %rd16;");
    let _ = writeln!(out, "    st.shared.f32 [%rd16], %fs16;");
    let _ = writeln!(out, "L_MAE_TAB_B:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p9, %r3, 0;");
    let _ = writeln!(out, "    @!%p9 bra L_MAE_EXIT;");
    let _ = writeln!(out, "    ld.shared.f32 %fs16, [%rd19];");
    for w in 1_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %ft0, [%rd19+{}];", w * 4);
        let _ = writeln!(out, "    add.f32 %fs16, %fs16, %ft0;");
    }
    let _ = writeln!(out, "    red.global.add.f32 [%rd18+4], %fs16;");

    let _ = writeln!(out, "L_MAE_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M43 Vectorized 4-Wide Block-Scaled 16-Bit (`i16` `m` + `u16` `sqrt(v)` + FP32 1024-elem block scales)
/// Single-Pass Multi-Tensor `AdamW + GradClip + EMA Teacher + Dual Student/Teacher FP16 Mirror`.
///
/// Uses the EXACT same `64-byte` `p_param_desc` layout as `strata_rt_multi_grad_norm_sq` so
/// gradient norm clipping shares descriptors with zero duplication:
/// - `+0`: `theta_s` (`f32`), `+8`: `grad` (`f32`), `+16`: `m_i16` (`i16`), `+24`: `sv_u16` (`u16`),
/// - `+32`: `theta_t` (`f32`, 0 if none), `+40`: `theta_t_half` (`f16/bf16`, 0 if none),
/// - `+48`: `n_elems` (`u32`), `+52`: `flags` (`bit 0 = apply_wd`),
/// - `+56`: `theta_s_half` (`f16/bf16`, 0 if none).
///
/// Additional side table `p_scales_ptrs` (`[n_tensors]` `u64`): pointer to `[ceil(n_elems/1024), 2]`
/// `f32` block scale pairs `(scale_m, scale_sv)` for each tensor.
///
/// Precision: `15`-bit signed mantissa on `m` (`3e-5` rel) + `16`-bit unsigned mantissa on `sqrt(v)`
/// (`1.5e-5` rel) across the full FP32 `[1e-38, 1e+38]` exponent range — cuts optimizer VRAM by
/// **49.9%** (`-502 MiB` on 131.8M DINOv3) and HBM bandwidth by **~30%** with 128-bit `v4.f32`
/// and 64-bit `v4.s16`/`v4.u16` coalesced loads/stores!
/// Grid: `(n_chunks, 1, 1)`, Block: `(256, 1, 1)` (`4096` elems = `4 x 1024` sub-blocks per CTA).
fn emit_multi_adamw_ema_step_q16(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let inv_i16_hex = ptx_f32_hex(1.0_f32 / 32767.0_f32);
    let inv_u16_hex = ptx_f32_hex(1.0_f32 / 65535.0_f32);
    let max_i16_hex = ptx_f32_hex(32767.0_f32);
    let min_i16_hex = ptx_f32_hex(-32767.0_f32);
    let max_u16_hex = ptx_f32_hex(65535.0_f32);
    let tiny_scale_hex = ptx_f32_hex(1e-30_f32);

    let _ = writeln!(
        out,
        "// Strata M43 Vectorized v4 Block-Scaled Q16 Multi-Tensor AdamW + EMA + Dual FP16 Mirror (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_multi_adamw_ema_step_q16(");
    let _ = writeln!(out, "    .param .u64 p_param_desc,");
    let _ = writeln!(out, "    .param .u64 p_scales_ptrs,");
    let _ = writeln!(out, "    .param .u64 p_chunk_map,");
    let _ = writeln!(out, "    .param .u64 p_sched_f32,");
    let _ = writeln!(out, "    .param .u64 p_clip_scale_ptr,");
    let _ = writeln!(out, "    .param .u32 p_n_chunks,");
    let _ = writeln!(out, "    .param .u32 p_zero_grad");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<11>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .s32 %rsm<4>;");
    let _ = writeln!(out, "    .reg .u32 %rus<4>;");
    let _ = writeln!(out, "    .reg .s32 %rs<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<24>;");
    let _ = writeln!(out, "    .reg .u64 %rd<22>;");
    let _ = writeln!(out, "    .reg .f32 %fs<16>;");
    let _ = writeln!(out, "    .reg .f32 %fw<4>;");
    let _ = writeln!(out, "    .reg .f32 %fg<4>;");
    let _ = writeln!(out, "    .reg .f32 %fm<4>;");
    let _ = writeln!(out, "    .reg .f32 %fv<4>;");
    let _ = writeln!(out, "    .reg .f32 %ft<4>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_max[16];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_param_desc];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_scales_ptrs];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_chunk_map];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_sched_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_clip_scale_ptr];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_chunks];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_zero_grad];");

    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_Q16_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // 0..255
    let _ = writeln!(out, "    shr.u32 %r14, %r3, 5;"); // warp 0..7
    let _ = writeln!(out, "    and.b32 %r15, %r3, 31;"); // lane 0..31
    let _ = writeln!(out, "    shl.b32 %r17, %r3, 2;"); // tid * 4

    for j in 0_u32..8 {
        let _ = writeln!(out, "    ld.global.f32 %fs{j}, [%rd3+{}];", j * 4);
    }
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd4, 0;");
    let _ = writeln!(out, "    mov.f32 %fs8, {one_hex};");
    let _ = writeln!(out, "    @%p1 ld.global.f32 %fs8, [%rd4];");
    let _ = writeln!(out, "    sub.f32 %fs9, {one_hex}, %fs3;");
    let _ = writeln!(out, "    sub.f32 %fs10, {one_hex}, %fs4;");
    let _ = writeln!(out, "    sub.f32 %fs11, {one_hex}, %fs2;");

    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r2, 8;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd2, %rd5;");
    let _ = writeln!(out, "    ld.global.u32 %r4, [%rd5];"); // tensor_idx
    let _ = writeln!(out, "    ld.global.u32 %r5, [%rd5+4];"); // elem_off

    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r4, 8;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd5;");
    let _ = writeln!(out, "    ld.global.u64 %rd11, [%rd5];"); // scales_f32 ptr

    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r4, 64;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd0, %rd5;");
    let _ = writeln!(out, "    ld.global.u64 %rd6, [%rd5];"); // theta_s
    let _ = writeln!(out, "    ld.global.u64 %rd7, [%rd5+8];"); // grad
    let _ = writeln!(out, "    ld.global.u64 %rd8, [%rd5+16];"); // m_i16
    let _ = writeln!(out, "    ld.global.u64 %rd9, [%rd5+24];"); // sv_u16
    let _ = writeln!(out, "    ld.global.u64 %rd10, [%rd5+32];"); // theta_t
    let _ = writeln!(out, "    ld.global.u64 %rd12, [%rd5+40];"); // theta_t_half
    let _ = writeln!(out, "    ld.global.u32 %r6, [%rd5+48];"); // n_elems
    let _ = writeln!(out, "    ld.global.u32 %r7, [%rd5+52];"); // flags
    let _ = writeln!(out, "    ld.global.u64 %rd13, [%rd5+56];"); // theta_s_half

    let _ = writeln!(out, "    setp.eq.u64 %p0, %rd7, 0;");
    let _ = writeln!(out, "    @%p0 bra L_Q16_EXIT;");

    let _ = writeln!(out, "    and.b32 %r8, %r7, 1;");
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r8, 0;");
    let _ = writeln!(out, "    selp.f32 %fs12, %fs1, {zero_hex}, %p2;");
    let _ = writeln!(out, "    mul.f32 %fs12, %fs0, %fs12;");
    let _ = writeln!(out, "    sub.f32 %fs12, {one_hex}, %fs12;");
    let _ = writeln!(out, "    neg.f32 %fs13, %fs0;");

    let _ = writeln!(out, "    setp.ne.u64 %p3, %rd10, 0;"); // has_ema_t
    let _ = writeln!(out, "    setp.ne.u64 %p4, %rd12, 0;"); // has_t_half
    let _ = writeln!(out, "    setp.ne.u64 %p5, %rd13, 0;"); // has_s_half
    let _ = writeln!(out, "    setp.ne.u32 %p6, %r1, 0;"); // zero_grad

    let _ = writeln!(out, "    add.u32 %r9, %r5, 4096;");
    let _ = writeln!(out, "    min.u32 %r9, %r9, %r6;"); // chunk_end
    let _ = writeln!(out, "    mov.u64 %rd19, smem_max;");

    // Loop over up to 4 sub-blocks of 1024 elements (`256 threads x 4 elems/thread`)!
    let _ = writeln!(out, "    mov.u32 %r10, %r5;");
    let _ = writeln!(out, "L_Q16_BLK:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r10, %r9;");
    let _ = writeln!(out, "    @%p0 bra L_Q16_EXIT;");

    let _ = writeln!(out, "    shr.u32 %r11, %r10, 10;"); // blk_idx = blk_start / 1024
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r11, 8;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd11, %rd14;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd14];"); // scale_m
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd14+4];"); // scale_sv

    let _ = writeln!(out, "    add.u32 %r12, %r10, %r17;"); // elem = blk_start + tid*4
    let _ = writeln!(out, "    add.u32 %r18, %r12, 3;");
    let _ = writeln!(out, "    setp.lt.u32 %p7, %r18, %r9;"); // full_v4
    let _ = writeln!(out, "    mov.f32 %f2, {zero_hex};"); // thread max |m|
    let _ = writeln!(out, "    mov.f32 %f3, {zero_hex};"); // thread max sv
    for k in 0_u32..4 {
        let _ = writeln!(out, "    mov.f32 %fm{k}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fv{k}, {zero_hex};");
    }
    let _ = writeln!(out, "    @!%p7 bra L_Q16_TAIL_LOAD;");

    // ---- FAST 4-WIDE COALESCED PATH (128-bit v4.f32 + 64-bit v4.s16/v4.u16!) ----
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r12, 4;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r12, 2;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd6, %rd15;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fw0, %fw1, %fw2, %fw3}}, [%rd17];"
    );
    let _ = writeln!(out, "    add.u64 %rd18, %rd7, %rd15;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd18];"
    );
    let _ = writeln!(out, "    add.u64 %rd20, %rd8, %rd16;");
    let _ = writeln!(out, "    ld.global.v2.u32 {{%r19, %r20}}, [%rd20];");
    let _ = writeln!(out, "    shl.b32 %rsm0, %r19, 16;");
    let _ = writeln!(out, "    shr.s32 %rsm0, %rsm0, 16;");
    let _ = writeln!(out, "    mov.b32 %rsm1, %r19;");
    let _ = writeln!(out, "    shr.s32 %rsm1, %rsm1, 16;");
    let _ = writeln!(out, "    shl.b32 %rsm2, %r20, 16;");
    let _ = writeln!(out, "    shr.s32 %rsm2, %rsm2, 16;");
    let _ = writeln!(out, "    mov.b32 %rsm3, %r20;");
    let _ = writeln!(out, "    shr.s32 %rsm3, %rsm3, 16;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd9, %rd16;");
    let _ = writeln!(out, "    ld.global.v2.u32 {{%r21, %r22}}, [%rd21];");
    let _ = writeln!(out, "    and.b32 %rus0, %r21, 65535;");
    let _ = writeln!(out, "    shr.u32 %rus1, %r21, 16;");
    let _ = writeln!(out, "    and.b32 %rus2, %r22, 65535;");
    let _ = writeln!(out, "    shr.u32 %rus3, %r22, 16;");

    for k in 0_u32..4 {
        let _ = writeln!(out, "    cvt.rn.f32.s32 %fm{k}, %rsm{k};");
        let _ = writeln!(out, "    mul.f32 %fm{k}, %fm{k}, %f0;");
        let _ = writeln!(out, "    cvt.rn.f32.u32 %fv{k}, %rus{k};");
        let _ = writeln!(out, "    mul.f32 %fv{k}, %fv{k}, %f1;");
        let _ = writeln!(out, "    mul.f32 %ft0, %fv{k}, %fv{k};"); // v
        let _ = writeln!(out, "    mul.f32 %fg{k}, %fg{k}, %fs8;");
        let _ = writeln!(out, "    mul.f32 %fm{k}, %fm{k}, %fs3;");
        let _ = writeln!(out, "    fma.rn.f32 %fm{k}, %fg{k}, %fs9, %fm{k};");
        let _ = writeln!(out, "    mul.f32 %ft0, %ft0, %fs4;");
        let _ = writeln!(out, "    mul.f32 %ft1, %fg{k}, %fg{k};");
        let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft1, %fs10, %ft0;"); // v_new
        let _ = writeln!(out, "    sqrt.rn.f32 %fv{k}, %ft0;"); // sv_new
        let _ = writeln!(out, "    mul.f32 %ft1, %fm{k}, %fs5;"); // m_hat
        let _ = writeln!(out, "    mul.f32 %ft2, %ft0, %fs6;"); // v_hat
        let _ = writeln!(out, "    sqrt.rn.f32 %ft2, %ft2;");
        let _ = writeln!(out, "    add.f32 %ft2, %ft2, %fs7;");
        let _ = writeln!(out, "    div.rn.f32 %ft1, %ft1, %ft2;");
        let _ = writeln!(out, "    mul.f32 %fw{k}, %fw{k}, %fs12;");
        let _ = writeln!(out, "    fma.rn.f32 %fw{k}, %ft1, %fs13, %fw{k};");
        let _ = writeln!(out, "    abs.f32 %ft1, %fm{k};");
        let _ = writeln!(out, "    max.f32 %f2, %f2, %ft1;");
        let _ = writeln!(out, "    max.f32 %f3, %f3, %fv{k};");
    }

    let _ = writeln!(
        out,
        "    st.global.v4.f32 [%rd17], {{%fw0, %fw1, %fw2, %fw3}};"
    );
    let _ = writeln!(out, "    @!%p6 bra L_Q16_V4_SMIR;");
    let _ = writeln!(out, "    mov.f32 %ft0, {zero_hex};");
    let _ = writeln!(
        out,
        "    st.global.v4.f32 [%rd18], {{%ft0, %ft0, %ft0, %ft0}};"
    );
    let _ = writeln!(out, "L_Q16_V4_SMIR:");
    let _ = writeln!(out, "    @!%p5 bra L_Q16_V4_EMA;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd13, %rd16;");
    for k in 0_u32..4 {
        emit_f32_to_half(target, &format!("%rh{k}"), &format!("%fw{k}"), out);
    }
    let _ = writeln!(
        out,
        "    st.global.v4.b16 [%rd17], {{%rh0, %rh1, %rh2, %rh3}};"
    );
    let _ = writeln!(out, "L_Q16_V4_EMA:");
    let _ = writeln!(out, "    @!%p3 bra L_Q16_RED;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd10, %rd15;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%ft0, %ft1, %ft2, %ft3}}, [%rd17];"
    );
    for k in 0_u32..4 {
        let _ = writeln!(out, "    mul.f32 %ft{k}, %ft{k}, %fs2;");
        let _ = writeln!(out, "    fma.rn.f32 %ft{k}, %fw{k}, %fs11, %ft{k};");
    }
    let _ = writeln!(
        out,
        "    st.global.v4.f32 [%rd17], {{%ft0, %ft1, %ft2, %ft3}};"
    );
    let _ = writeln!(out, "    @!%p4 bra L_Q16_RED;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd12, %rd16;");
    for k in 0_u32..4 {
        emit_f32_to_half(target, &format!("%rh{k}"), &format!("%ft{k}"), out);
    }
    let _ = writeln!(
        out,
        "    st.global.v4.b16 [%rd17], {{%rh0, %rh1, %rh2, %rh3}};"
    );
    let _ = writeln!(out, "    bra L_Q16_RED;");

    // ---- SCALAR TAIL (<4 elements at tensor end) ----
    let _ = writeln!(out, "L_Q16_TAIL_LOAD:");
    for k in 0_u32..4 {
        let _ = writeln!(out, "    add.u32 %r19, %r12, {k};");
        let _ = writeln!(out, "    setp.lt.u32 %p10, %r19, %r9;");
        let _ = writeln!(out, "    @!%p10 bra L_Q16_TL_{k};");
        let _ = writeln!(out, "    mul.wide.u32 %rd15, %r19, 4;");
        let _ = writeln!(out, "    mul.wide.u32 %rd16, %r19, 2;");
        let _ = writeln!(out, "    add.u64 %rd17, %rd6, %rd15;");
        let _ = writeln!(out, "    ld.global.f32 %fw{k}, [%rd17];");
        let _ = writeln!(out, "    add.u64 %rd18, %rd7, %rd15;");
        let _ = writeln!(out, "    ld.global.f32 %fg{k}, [%rd18];");
        let _ = writeln!(out, "    add.u64 %rd20, %rd8, %rd16;");
        let _ = writeln!(out, "    ld.global.s16 %rs0, [%rd20];");
        let _ = writeln!(out, "    cvt.rn.f32.s32 %fm{k}, %rs0;");
        let _ = writeln!(out, "    mul.f32 %fm{k}, %fm{k}, %f0;");
        let _ = writeln!(out, "    add.u64 %rd21, %rd9, %rd16;");
        let _ = writeln!(out, "    ld.global.u16 %r20, [%rd21];");
        let _ = writeln!(out, "    cvt.rn.f32.u32 %fv{k}, %r20;");
        let _ = writeln!(out, "    mul.f32 %fv{k}, %fv{k}, %f1;");
        let _ = writeln!(out, "    mul.f32 %ft0, %fv{k}, %fv{k};");
        let _ = writeln!(out, "    mul.f32 %fg{k}, %fg{k}, %fs8;");
        let _ = writeln!(out, "    mul.f32 %fm{k}, %fm{k}, %fs3;");
        let _ = writeln!(out, "    fma.rn.f32 %fm{k}, %fg{k}, %fs9, %fm{k};");
        let _ = writeln!(out, "    mul.f32 %ft0, %ft0, %fs4;");
        let _ = writeln!(out, "    mul.f32 %ft1, %fg{k}, %fg{k};");
        let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft1, %fs10, %ft0;");
        let _ = writeln!(out, "    sqrt.rn.f32 %fv{k}, %ft0;");
        let _ = writeln!(out, "    mul.f32 %ft1, %fm{k}, %fs5;");
        let _ = writeln!(out, "    mul.f32 %ft2, %ft0, %fs6;");
        let _ = writeln!(out, "    sqrt.rn.f32 %ft2, %ft2;");
        let _ = writeln!(out, "    add.f32 %ft2, %ft2, %fs7;");
        let _ = writeln!(out, "    div.rn.f32 %ft1, %ft1, %ft2;");
        let _ = writeln!(out, "    mul.f32 %fw{k}, %fw{k}, %fs12;");
        let _ = writeln!(out, "    fma.rn.f32 %fw{k}, %ft1, %fs13, %fw{k};");
        let _ = writeln!(out, "    st.global.f32 [%rd17], %fw{k};");
        let _ = writeln!(out, "    @!%p6 bra L_Q16_TLZ_{k};");
        let _ = writeln!(out, "    mov.f32 %ft0, {zero_hex};");
        let _ = writeln!(out, "    st.global.f32 [%rd18], %ft0;");
        let _ = writeln!(out, "L_Q16_TLZ_{k}:");
        let _ = writeln!(out, "    @!%p5 bra L_Q16_TLE_{k};");
        let _ = writeln!(out, "    add.u64 %rd17, %rd13, %rd16;");
        emit_f32_to_half(target, "%rh0", &format!("%fw{k}"), out);
        let _ = writeln!(out, "    st.global.b16 [%rd17], %rh0;");
        let _ = writeln!(out, "L_Q16_TLE_{k}:");
        let _ = writeln!(out, "    @!%p3 bra L_Q16_TLA_{k};");
        let _ = writeln!(out, "    add.u64 %rd17, %rd10, %rd15;");
        let _ = writeln!(out, "    ld.global.f32 %ft0, [%rd17];");
        let _ = writeln!(out, "    mul.f32 %ft0, %ft0, %fs2;");
        let _ = writeln!(out, "    fma.rn.f32 %ft0, %fw{k}, %fs11, %ft0;");
        let _ = writeln!(out, "    st.global.f32 [%rd17], %ft0;");
        let _ = writeln!(out, "    @!%p4 bra L_Q16_TLA_{k};");
        let _ = writeln!(out, "    add.u64 %rd17, %rd12, %rd16;");
        emit_f32_to_half(target, "%rh0", "%ft0", out);
        let _ = writeln!(out, "    st.global.b16 [%rd17], %rh0;");
        let _ = writeln!(out, "L_Q16_TLA_{k}:");
        let _ = writeln!(out, "    abs.f32 %ft1, %fm{k};");
        let _ = writeln!(out, "    max.f32 %f2, %f2, %ft1;");
        let _ = writeln!(out, "    max.f32 %f3, %f3, %fv{k};");
        let _ = writeln!(out, "L_Q16_TL_{k}:");
    }

    // ---- 8-Warp Block Max Reduction across all 1024 elements! ----
    let _ = writeln!(out, "L_Q16_RED:");
    let _ = writeln!(out, "    mov.f32 %f4, %f2;");
    let _ = writeln!(out, "    mov.f32 %f5, %f3;");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f6, %f4, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    max.f32 %f4, %f4, %f6;");
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f7, %f5, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    max.f32 %f5, %f5, %f7;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p8, %r15, 0;");
    let _ = writeln!(out, "    @!%p8 bra L_Q16_RSYNC;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd19, %rd17;");
    let _ = writeln!(out, "    st.shared.f32 [%rd17], %f4;");
    let _ = writeln!(out, "    st.shared.f32 [%rd17+32], %f5;");
    let _ = writeln!(out, "L_Q16_RSYNC:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd19];");
    for w in 1_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f6, [%rd19+{}];", w * 4);
        let _ = writeln!(out, "    max.f32 %f4, %f4, %f6;");
    }
    let _ = writeln!(out, "    ld.shared.f32 %f5, [%rd19+32];");
    for w in 1_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f7, [%rd19+{}];", 32 + w * 4);
        let _ = writeln!(out, "    max.f32 %f5, %f5, %f7;");
    }

    let _ = writeln!(out, "    mul.f32 %f4, %f4, {inv_i16_hex};"); // new_scale_m
    let _ = writeln!(out, "    mul.f32 %f5, %f5, {inv_u16_hex};"); // new_scale_sv
    let _ = writeln!(out, "    setp.eq.u32 %p8, %r3, 0;");
    let _ = writeln!(out, "    @!%p8 bra L_Q16_INV;");
    let _ = writeln!(out, "    st.global.f32 [%rd14], %f4;");
    let _ = writeln!(out, "    st.global.f32 [%rd14+4], %f5;");

    let _ = writeln!(out, "L_Q16_INV:");
    // Precompute inv_scale_m (%f6) and inv_scale_sv (%f7) ONCE per thread!
    let _ = writeln!(out, "    max.f32 %f6, %f4, {tiny_scale_hex};");
    let _ = writeln!(out, "    div.rn.f32 %f6, {one_hex}, %f6;");
    let _ = writeln!(out, "    setp.gt.f32 %p8, %f4, {zero_hex};");
    let _ = writeln!(out, "    selp.f32 %f6, %f6, {zero_hex}, %p8;");
    let _ = writeln!(out, "    max.f32 %f7, %f5, {tiny_scale_hex};");
    let _ = writeln!(out, "    div.rn.f32 %f7, {one_hex}, %f7;");
    let _ = writeln!(out, "    setp.gt.f32 %p9, %f5, {zero_hex};");
    let _ = writeln!(out, "    selp.f32 %f7, %f7, {zero_hex}, %p9;");

    let _ = writeln!(out, "    @!%p7 bra L_Q16_TAIL_ST;");
    for k in 0_u32..4 {
        let _ = writeln!(out, "    mul.f32 %f8, %fm{k}, %f6;");
        let _ = writeln!(out, "    max.f32 %f8, %f8, {min_i16_hex};");
        let _ = writeln!(out, "    min.f32 %f8, %f8, {max_i16_hex};");
        let _ = writeln!(out, "    cvt.rni.s32.f32 %rsm{k}, %f8;");
        let _ = writeln!(out, "    mul.f32 %f9, %fv{k}, %f7;");
        let _ = writeln!(out, "    max.f32 %f9, %f9, {zero_hex};");
        let _ = writeln!(out, "    min.f32 %f9, %f9, {max_u16_hex};");
        let _ = writeln!(out, "    cvt.rni.u32.f32 %rus{k}, %f9;");
    }
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r12, 2;");
    let _ = writeln!(out, "    and.b32 %r19, %rsm0, 65535;");
    let _ = writeln!(out, "    shl.b32 %r23, %rsm1, 16;");
    let _ = writeln!(out, "    or.b32 %r19, %r19, %r23;");
    let _ = writeln!(out, "    and.b32 %r20, %rsm2, 65535;");
    let _ = writeln!(out, "    shl.b32 %r23, %rsm3, 16;");
    let _ = writeln!(out, "    or.b32 %r20, %r20, %r23;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd8, %rd16;");
    let _ = writeln!(out, "    st.global.v2.u32 [%rd20], {{%r19, %r20}};");
    let _ = writeln!(out, "    shl.b32 %r23, %rus1, 16;");
    let _ = writeln!(out, "    or.b32 %r21, %rus0, %r23;");
    let _ = writeln!(out, "    shl.b32 %r23, %rus3, 16;");
    let _ = writeln!(out, "    or.b32 %r22, %rus2, %r23;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd9, %rd16;");
    let _ = writeln!(out, "    st.global.v2.u32 [%rd21], {{%r21, %r22}};");
    let _ = writeln!(out, "    bra L_Q16_NEXT;");

    let _ = writeln!(out, "L_Q16_TAIL_ST:");
    for k in 0_u32..4 {
        let _ = writeln!(out, "    add.u32 %r19, %r12, {k};");
        let _ = writeln!(out, "    setp.lt.u32 %p10, %r19, %r9;");
        let _ = writeln!(out, "    @!%p10 bra L_Q16_TS_{k};");
        let _ = writeln!(out, "    mul.wide.u32 %rd16, %r19, 2;");
        let _ = writeln!(out, "    mul.f32 %f8, %fm{k}, %f6;");
        let _ = writeln!(out, "    max.f32 %f8, %f8, {min_i16_hex};");
        let _ = writeln!(out, "    min.f32 %f8, %f8, {max_i16_hex};");
        let _ = writeln!(out, "    cvt.rni.s32.f32 %rs1, %f8;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd8, %rd16;");
        let _ = writeln!(out, "    st.global.s16 [%rd20], %rs1;");
        let _ = writeln!(out, "    mul.f32 %f9, %fv{k}, %f7;");
        let _ = writeln!(out, "    max.f32 %f9, %f9, {zero_hex};");
        let _ = writeln!(out, "    min.f32 %f9, %f9, {max_u16_hex};");
        let _ = writeln!(out, "    cvt.rni.u32.f32 %r21, %f9;");
        let _ = writeln!(out, "    add.u64 %rd21, %rd9, %rd16;");
        let _ = writeln!(out, "    st.global.u16 [%rd21], %r21;");
        let _ = writeln!(out, "L_Q16_TS_{k}:");
    }

    let _ = writeln!(out, "L_Q16_NEXT:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r10, %r10, 1024;");
    let _ = writeln!(out, "    bra L_Q16_BLK;");

    let _ = writeln!(out, "L_Q16_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Zero-host-sync finalizer updating `gamma_meta[0] = max(gamma_meta[1] * gamma_meta[2], 1e-5)`
/// and resetting `gamma_meta[1] = 0.0` for every ternary tensor in `p_param_desc`.
fn emit_finalize_ternary_gammas(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let min_gamma = ptx_f32_hex(1e-5);
    let _ = writeln!(out, ".visible .entry strata_rt_finalize_ternary_gammas(");
    let _ = writeln!(out, "    .param .u64 p_param_desc,");
    let _ = writeln!(out, "    .param .u32 p_n_tensors");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<6>;");
    let _ = writeln!(out, "    .reg .u64 %rd<4>;");
    let _ = writeln!(out, "    .reg .f32 %f<4>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_param_desc];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_tensors];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r3, %r1, 256, %r2;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r3, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_FTG_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd1, %r3, 64;");
    let _ = writeln!(out, "    add.u64 %rd1, %rd0, %rd1;");
    let _ = writeln!(out, "    ld.global.u32 %r4, [%rd1+52];");
    let _ = writeln!(out, "    and.b32 %r4, %r4, 4;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r4, 0;");
    let _ = writeln!(out, "    @%p1 bra L_FTG_EXIT;");
    let _ = writeln!(out, "    ld.global.u64 %rd2, [%rd1+56];");
    let _ = writeln!(out, "    setp.eq.u64 %p2, %rd2, 0;");
    let _ = writeln!(out, "    @%p2 bra L_FTG_EXIT;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd2+4];"); // next_abs_sum
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd2+8];"); // inv_n
    let _ = writeln!(out, "    mul.f32 %f2, %f0, %f1;");
    let _ = writeln!(out, "    max.f32 %f2, %f2, {min_gamma};");
    let _ = writeln!(out, "    mov.f32 %f3, {zero_hex};");
    let _ = writeln!(out, "    st.global.f32 [%rd2], %f2;");
    let _ = writeln!(out, "    st.global.f32 [%rd2+4], %f3;");
    let _ = writeln!(out, "L_FTG_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
