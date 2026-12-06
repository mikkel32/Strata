//! Milestone 20 — Fused Chunked Linear Cross-Entropy PTX Kernels (`0 [B*T, V]` HBM Materialization).
//!
//! Computes exact next-token cross-entropy loss AND exact gradients `dH`, `dW` across huge
//! vocabularies (`V = 32768`, `65536`, `128256+`) using only a fixed small vocab-chunk buffer
//! `Z_chunk [N, C]` (e.g., `C = 512`, `2 MiB` independent of `V`) via two streaming passes:
//! 1. Online-LSE forward: streams `Z_chunk = H @ W_chunk^T`, updates exact running
//!    `(row_max, row_sum, target_logit)` in `O(N)` HBM, then finalizes `lse[row]` and scalar `loss`.
//! 2. Streaming backward: recomputes `Z_chunk`, transforms `Z_chunk` IN-PLACE into
//!    `dZ_chunk = (exp(Z_chunk - lse) - 1_{v == target}) / N`, then accumulates `dH += dZ @ W_chunk`
//!    and writes `dW_chunk = dZ^T @ H` with ZERO full `[N, V]` logits allocation!

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::PtxTarget;

/// Emit all Milestone 20 + Milestone 41 chunked linear cross-entropy PTX kernels.
pub(crate) fn emit_chunked_ce_kernels(target: PtxTarget, out: &mut String) {
    emit_chunked_ce_lse_update(out);
    out.push('\n');
    emit_chunked_ce_finalize(out);
    out.push('\n');
    emit_chunked_ce_grad_inplace(out);
    out.push('\n');
    emit_chunked_ce_grad_half_2d(target, out);
    out.push('\n');
    emit_chunked_ce_finalize_mean(out);
}

/// Pass 1 per-chunk online log-sum-exp update (`grid=(N, 1, 1)`, `block=(32, 1, 1)` — 1 warp/token).
///
/// Updates `row_max[row]`, `row_sum[row]`, and `target_logit[row]` for vocab slice `[v0, v0 + chunk_v)`.
/// Initialize `row_max` to `-1e30`, `row_sum` to `0.0`, `target_logit` to `0.0` before chunk 0.
fn emit_chunked_ce_lse_update(out: &mut String) {
    let neg_inf = ptx_f32_hex(-1e30_f32);
    let zero_hex = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);

    let _ = writeln!(out, ".visible .entry strata_rt_chunked_ce_lse_update(");
    let _ = writeln!(out, "    .param .u64 p_zchunk,");
    let _ = writeln!(out, "    .param .u64 p_targets,");
    let _ = writeln!(out, "    .param .u64 p_row_max,");
    let _ = writeln!(out, "    .param .u64 p_row_sum,");
    let _ = writeln!(out, "    .param .u64 p_tgt_logit,");
    let _ = writeln!(out, "    .param .u32 p_n_tok,");
    let _ = writeln!(out, "    .param .u32 p_chunk_v,");
    let _ = writeln!(out, "    .param .u32 p_v0");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<6>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<12>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_zchunk];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_targets];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_row_max];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_row_sum];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_tgt_logit];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_tok];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_chunk_v];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_v0];");
    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;"); // row
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;"); // lane 0..31
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r3, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_CCE_EXIT;");

    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r3, 4;"); // row * 4
    let _ = writeln!(out, "    add.u64 %rd6, %rd2, %rd5;"); // &row_max[row]
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd5;"); // &row_sum[row]
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd6];"); // m_old
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd7];"); // s_old

    // 1. Find chunk row maximum `m_c` across all columns in `[0, chunk_v)`
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r3, %r1;"); // row * chunk_v
    let _ = writeln!(out, "    mov.f32 %f2, {neg_inf};"); // local max
    let _ = writeln!(out, "    mov.u32 %r6, %r4;"); // col = lane
    let _ = writeln!(out, "L_CCE_MAX:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_CCE_MAX_SHFL;");
    let _ = writeln!(out, "    add.u32 %r7, %r5, %r6;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd0, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd9];");
    let _ = writeln!(out, "    max.f32 %f2, %f2, %f3;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 32;");
    let _ = writeln!(out, "    bra L_CCE_MAX;");
    let _ = writeln!(out, "L_CCE_MAX_SHFL:");
    for mask in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f3, %f2, {mask}, 0x1f, 0xffffffff;"
        );
        let _ = writeln!(out, "    max.f32 %f2, %f2, %f3;");
    }
    // m_new = max(m_old, m_c)
    let _ = writeln!(out, "    max.f32 %f4, %f0, %f2;"); // m_new

    // 2. Accumulate `s_c = sum_{c} exp(Z[row, c] - m_new)`
    let _ = writeln!(out, "    mov.f32 %f5, {zero_hex};"); // local sum
    let _ = writeln!(out, "    mov.u32 %r6, %r4;");
    let _ = writeln!(out, "L_CCE_SUM:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_CCE_SUM_SHFL;");
    let _ = writeln!(out, "    add.u32 %r7, %r5, %r6;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd0, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd9];");
    let _ = writeln!(out, "    sub.f32 %f6, %f3, %f4;");
    let _ = writeln!(out, "    mul.f32 %f6, %f6, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f6, %f6;");
    let _ = writeln!(out, "    add.f32 %f5, %f5, %f6;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 32;");
    let _ = writeln!(out, "    bra L_CCE_SUM;");
    let _ = writeln!(out, "L_CCE_SUM_SHFL:");
    for mask in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f3, %f5, {mask}, 0x1f, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f5, %f5, %f3;");
    }

    // 3. Lane 0 writes updated `(row_max, row_sum)` and captures `target_logit` if target in chunk!
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r4, 0;");
    let _ = writeln!(out, "    @%p2 bra L_CCE_EXIT;");
    let _ = writeln!(out, "    sub.f32 %f7, %f0, %f4;"); // m_old - m_new
    let _ = writeln!(out, "    mul.f32 %f7, %f7, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f7, %f7;"); // alpha
    let _ = writeln!(out, "    fma.rn.f32 %f8, %f1, %f7, %f5;"); // s_new = s_old * alpha + s_c
    let _ = writeln!(out, "    st.global.f32 [%rd6], %f4;");
    let _ = writeln!(out, "    st.global.f32 [%rd7], %f8;");

    let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd5;"); // &targets[row]
    let _ = writeln!(out, "    ld.global.u32 %r8, [%rd10];"); // target_id
    let _ = writeln!(out, "    add.u32 %r9, %r2, %r1;"); // v_end = v0 + chunk_v
    let _ = writeln!(out, "    setp.ge.u32 %p3, %r8, %r2;");
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r8, %r9;");
    let _ = writeln!(out, "    and.pred %p5, %p3, %p4;");
    let _ = writeln!(out, "    @!%p5 bra L_CCE_EXIT;");
    let _ = writeln!(out, "    sub.u32 %r10, %r8, %r2;"); // local_col = target - v0
    let _ = writeln!(out, "    add.u32 %r11, %r5, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd0, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f9, [%rd9];");
    let _ = writeln!(out, "    add.u64 %rd11, %rd4, %rd5;");
    let _ = writeln!(out, "    st.global.f32 [%rd11], %f9;");
    let _ = writeln!(out, "L_CCE_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Finalize per-token `lse[row] = row_max[row] + ln(row_sum[row])` and per-token loss
/// `tok_loss[row] = lse[row] - target_logit[row]` (`grid=(ceil(N/256), 1, 1)`, `block=(256, 1, 1)`).
fn emit_chunked_ce_finalize(out: &mut String) {
    let ln2 = ptx_f32_hex(std::f32::consts::LN_2);
    let _ = writeln!(out, ".visible .entry strata_rt_chunked_ce_finalize(");
    let _ = writeln!(out, "    .param .u64 p_row_max,");
    let _ = writeln!(out, "    .param .u64 p_row_sum,");
    let _ = writeln!(out, "    .param .u64 p_tgt_logit,");
    let _ = writeln!(out, "    .param .u64 p_lse_out,");
    let _ = writeln!(out, "    .param .u64 p_tok_loss,");
    let _ = writeln!(out, "    .param .u32 p_n_tok");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<6>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_row_max];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_row_sum];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_tgt_logit];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_lse_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_tok_loss];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_tok];");
    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r2, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r4, %r1, %r2, %r3;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_CCF_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd5;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd5;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd3, %rd5;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd4, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd6];"); // row_max
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd7];"); // row_sum
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd8];"); // tgt_logit
    let _ = writeln!(out, "    lg2.approx.f32 %f3, %f1;");
    let _ = writeln!(out, "    fma.rn.f32 %f4, %f3, {ln2}, %f0;"); // lse = m + ln(s)
    let _ = writeln!(out, "    sub.f32 %f5, %f4, %f2;"); // nll = lse - tgt_logit
    let _ = writeln!(out, "    st.global.f32 [%rd9], %f4;");
    let _ = writeln!(out, "    st.global.f32 [%rd10], %f5;");
    let _ = writeln!(out, "L_CCF_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Pass 2 in-place chunk gradient kernel (`grid=(ceil(N*chunk_v/256), 1, 1)`, `block=(256, 1, 1)`):
///
/// Overwrites `Z_chunk[row, c]` IN-PLACE with
/// `dZ[row, c] = (exp(Z_chunk[row, c] - lse[row]) - 1_{v0 + c == targets[row]}) * inv_n`
/// using ZERO extra HBM allocation!
fn emit_chunked_ce_grad_inplace(out: &mut String) {
    let one_hex = ptx_f32_hex(1.0);
    let zero_hex = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);

    let _ = writeln!(out, ".visible .entry strata_rt_chunked_ce_grad_inplace(");
    let _ = writeln!(out, "    .param .u64 p_zchunk,");
    let _ = writeln!(out, "    .param .u64 p_lse,");
    let _ = writeln!(out, "    .param .u64 p_targets,");
    let _ = writeln!(out, "    .param .u32 p_n_tok,");
    let _ = writeln!(out, "    .param .u32 p_chunk_v,");
    let _ = writeln!(out, "    .param .u32 p_v0,");
    let _ = writeln!(out, "    .param .f32 p_inv_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_zchunk];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_lse];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_targets];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_tok];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_chunk_v];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_v0];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_inv_n];");
    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r6, %r3, %r4, %r5;"); // idx
    let _ = writeln!(out, "    mul.lo.u32 %r7, %r0, %r1;"); // total = N * chunk_v
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r6, %r7;");
    let _ = writeln!(out, "    @%p0 bra L_CCG_EXIT;");
    let _ = writeln!(out, "    div.u32 %r8, %r6, %r1;"); // row
    let _ = writeln!(out, "    rem.u32 %r9, %r6, %r1;"); // col
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd3;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd4];"); // z
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd1, %rd5;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd6];"); // lse[row]
    let _ = writeln!(out, "    ld.global.u32 %r10, [%rd7];"); // targets[row]
    let _ = writeln!(out, "    sub.f32 %f3, %f1, %f2;");
    let _ = writeln!(out, "    mul.f32 %f3, %f3, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f3, %f3;"); // p = exp(z - lse)
    let _ = writeln!(out, "    add.u32 %r11, %r2, %r9;"); // v = v0 + col
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r11, %r10;");
    let _ = writeln!(out, "    selp.f32 %f4, {one_hex}, {zero_hex}, %p1;");
    let _ = writeln!(out, "    sub.f32 %f3, %f3, %f4;");
    let _ = writeln!(out, "    mul.f32 %f5, %f3, %f0;");
    let _ = writeln!(out, "    st.global.f32 [%rd4], %f5;");
    let _ = writeln!(out, "L_CCG_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M41 Zero-Div, Zero-Sync 2D-Grid Chunked CE Backward -> FP16/BF16 `dZ_half` for Tensor Core `dH`/`dW`!
///
/// Grid: `(ceil(chunk_v / 32), ceil(N / 8), 1)`, Block: `(32, 8, 1)`.
/// Reads `grad_loss` from GPU pointer (`p_grad_loss_ptr`) so this kernel is 100% CUDA Graph capturable!
fn emit_chunked_ce_grad_half_2d(target: PtxTarget, out: &mut String) {
    let one_hex = ptx_f32_hex(1.0);
    let zero_hex = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);
    let cvt_op = if target.supports_cp_async() {
        "cvt.rn.bf16.f32"
    } else {
        "cvt.rn.f16.f32"
    };

    let _ = writeln!(out, ".visible .entry strata_rt_chunked_ce_grad_half_2d(");
    let _ = writeln!(out, "    .param .u64 p_z_f32,");
    let _ = writeln!(out, "    .param .u64 p_lse,");
    let _ = writeln!(out, "    .param .u64 p_targets,");
    let _ = writeln!(out, "    .param .u64 p_grad_loss_ptr,");
    let _ = writeln!(out, "    .param .u64 p_dz_half_out,");
    let _ = writeln!(out, "    .param .u32 p_n_tok,");
    let _ = writeln!(out, "    .param .u32 p_chunk_v,");
    let _ = writeln!(out, "    .param .u32 p_v0");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<8>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_z_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_lse];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_targets];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_grad_loss_ptr];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_dz_half_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_tok];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_chunk_v];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_v0];");

    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r3, %r3, 5;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    add.u32 %r5, %r3, %r4;"); // col
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, 3;");
    let _ = writeln!(out, "    mov.u32 %r7, %tid.y;");
    let _ = writeln!(out, "    add.u32 %r8, %r6, %r7;"); // row
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r5, %r1;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r8, %r0;");
    let _ = writeln!(out, "    and.pred %p0, %p0, %p1;");
    let _ = writeln!(out, "    @!%p0 bra L_CCGH_EXIT;");

    // scale = (*grad_loss_ptr) / n_tok
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd3];");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f1, %r0;");
    let _ = writeln!(out, "    div.rn.f32 %f0, %f0, %f1;");

    let _ = writeln!(out, "    mad.lo.u32 %r9, %r8, %r1, %r5;"); // idx = row * chunk_v + col
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd0, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd5];"); // z
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd6;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd6;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd7];"); // lse[row]
    let _ = writeln!(out, "    ld.global.u32 %r10, [%rd8];"); // target[row]
    let _ = writeln!(out, "    sub.f32 %f4, %f2, %f3;");
    let _ = writeln!(out, "    mul.f32 %f4, %f4, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %f4, %f4;"); // p
    let _ = writeln!(out, "    add.u32 %r11, %r2, %r5;"); // v = v0 + col
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r11, %r10;");
    let _ = writeln!(out, "    selp.f32 %f5, {one_hex}, {zero_hex}, %p2;");
    let _ = writeln!(out, "    sub.f32 %f4, %f4, %f5;");
    let _ = writeln!(out, "    mul.f32 %f4, %f4, %f0;");
    let _ = writeln!(out, "    {cvt_op} %rh0, %f4;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r9, 2;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd4, %rd9;");
    let _ = writeln!(out, "    st.global.b16 [%rd9], %rh0;");
    let _ = writeln!(out, "L_CCGH_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Zero-host-sync finalizer: computes `lse[i]`, per-token NLL, AND reduces mean scalar `loss_out[0]` in 1 CTA!
///
/// Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
fn emit_chunked_ce_finalize_mean(out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let ln2 = ptx_f32_hex(std::f32::consts::LN_2);
    let _ = writeln!(out, ".visible .entry strata_rt_chunked_ce_finalize_mean(");
    let _ = writeln!(out, "    .param .u64 p_row_max,");
    let _ = writeln!(out, "    .param .u64 p_row_sum,");
    let _ = writeln!(out, "    .param .u64 p_tgt_logit,");
    let _ = writeln!(out, "    .param .u64 p_lse_out,");
    let _ = writeln!(out, "    .param .u64 p_loss_out,");
    let _ = writeln!(out, "    .param .u32 p_n_tok");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<6>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<8>;");
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_s[32];");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_row_max];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_row_sum];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_tgt_logit];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_lse_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_loss_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_tok];");
    let _ = writeln!(out, "    mov.u32 %r1, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r2, %r1, 5;");
    let _ = writeln!(out, "    and.b32 %r3, %r1, 31;");
    let _ = writeln!(out, "    mov.f32 %f0, {zero};");
    let _ = writeln!(out, "    mov.u32 %r4, %r1;");
    let _ = writeln!(out, "L_CCFM_L:");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r4, %r0;");
    let _ = writeln!(out, "    @!%p0 bra L_CCFM_R;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd5;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd5;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd3, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd6];");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd7];");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd8];");
    let _ = writeln!(out, "    lg2.approx.f32 %f4, %f2;");
    let _ = writeln!(out, "    fma.rn.f32 %f5, %f4, {ln2}, %f1;"); // lse
    let _ = writeln!(out, "    st.global.f32 [%rd9], %f5;");
    let _ = writeln!(out, "    sub.f32 %f6, %f5, %f3;"); // nll
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f6;");
    let _ = writeln!(out, "    add.u32 %r4, %r4, 256;");
    let _ = writeln!(out, "    bra L_CCFM_L;");
    let _ = writeln!(out, "L_CCFM_R:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f1, %f0, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f1;");
    }
    let _ = writeln!(out, "    mov.u64 %rd10, smem_s;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r3, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_CCFM_B;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd10, %rd11;");
    let _ = writeln!(out, "    st.shared.f32 [%rd11], %f0;");
    let _ = writeln!(out, "L_CCFM_B:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r1, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_CCFM_EXIT;");
    let _ = writeln!(out, "    ld.shared.f32 %f0, [%rd10];");
    for w in 1_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd10+{}];", w * 4);
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f1;");
    }
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f2, %r0;");
    let _ = writeln!(out, "    div.rn.f32 %f0, %f0, %f2;");
    let _ = writeln!(out, "    st.global.f32 [%rd4], %f0;");
    let _ = writeln!(out, "L_CCFM_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
