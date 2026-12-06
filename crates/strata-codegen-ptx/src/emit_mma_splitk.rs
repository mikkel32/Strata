//! Milestone 29 — High-Throughput Tensor Core GEMM Upgrades Closing the cuBLAS Gap:
//! 1. `strata_rt_gemm_tc_splitk` — Split-K (`1, 2, 4, 8`) + true register-overlapped (`sm_75`) /
//!    3-stage `cp.async` ring-buffered (`sm_80`/`sm_90`) `64x64x32` TC GEMM with 8-wide L2 CTA
//!    swizzling and fused register epilogues (`0=raw`, `1=bias+silu`, `2=residual`, `3=bias+silu+res`).
//! 2. `strata_rt_splitk_reduce_epilogue` — Deterministic FP32 Split-K reduction + fused epilogue.
//! 3. `strata_rt_fused_swiglu_tc` — Dual-projection Fused `SwiGLU` TC GEMM (`silu(X@W_g)*(X@W_u)`)
//!    with register-overlapped prefetch, sharing `X` in SRAM (ZERO intermediate HBM writes/reads!).
//! 4. `strata_rt_gemm_tc_128x128` — High-AI `128x128x32` (8 warps, `32 KiB` exact double-buffered
//!    XOR SRAM, register-overlapped prefetch, 8-wide L2 CTA swizzling, `<= 128` regs = 2 CTAs/SM!)
//!    TC GEMM closing the `2048^3`/`4096^3` gap to cuBLAS.

use std::fmt::Write;

use crate::emit_flash_attn_tc::emit_mma_k16;
use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing ONLY the M29 TC GEMM / Split-K / Fused SwiGLU kernels.
pub fn emit_mma_splitk_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_mma_splitk_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M29 Tensor Core GEMM, Fused SwiGLU, & Grouped MoE `dW` runtime kernels.
pub(crate) fn emit_mma_splitk_kernels(target: PtxTarget, out: &mut String) {
    emit_gemm_tc_splitk(target, out);
    out.push('\n');
    emit_splitk_reduce_epilogue(out);
    out.push('\n');
    emit_fused_swiglu_tc(target, out);
    out.push('\n');
    emit_gemm_tc_128x128(target, out);
    out.push('\n');
    emit_grouped_mm_grad_w_tc(target, out);
}

/// Emit inline fast `SiLU(x) = x / (1 + exp2(-x * log2(e)))` into `reg` using scratch `tmp`.
fn emit_silu_reg(reg: &str, tmp: &str, out: &mut String) {
    let neg_log2e = ptx_f32_hex(-std::f32::consts::LOG2_E);
    let one_hex = ptx_f32_hex(1.0);
    let _ = writeln!(out, "    mul.f32 {tmp}, {reg}, {neg_log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 {tmp}, {tmp};");
    let _ = writeln!(out, "    add.f32 {tmp}, {tmp}, {one_hex};");
    let _ = writeln!(out, "    rcp.approx.f32 {tmp}, {tmp};");
    let _ = writeln!(out, "    mul.f32 {reg}, {reg}, {tmp};");
}

/// Emit branchless-fast-path 8-wide L2 CTA swizzling (zero `div`/`rem`!).
///
/// Maps `(ctaid.x, ctaid.y)` bijectively inside each full 8-row band of M so consecutive CTAs
/// sweep 8 M-tiles per B-column tile, maximizing L2 cache hit rate on large `2048^3`/`4096^3` GEMMs.
/// Writes `tile_n` into `out_n_r`, `tile_m` into `out_m_r`, using temps `t0`, `t1`, `t2`, `p_t`.
#[allow(clippy::too_many_arguments)]
fn emit_l2_cta_swizzle(
    tag: &str,
    out_n_r: &str,
    out_m_r: &str,
    t0: &str,
    t1: &str,
    t2: &str,
    p_t: &str,
    out: &mut String,
) {
    let _ = writeln!(out, "    mov.u32 {out_n_r}, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 {out_m_r}, %ctaid.y;");
    let _ = writeln!(out, "    mov.u32 {t0}, %nctaid.x;");
    let _ = writeln!(out, "    mov.u32 {t1}, %nctaid.y;");
    let _ = writeln!(out, "    and.b32 {t2}, {out_m_r}, -8;"); // group_first_m = ctaid.y & ~7
    let _ = writeln!(out, "    add.u32 {t2}, {t2}, 8;");
    let _ = writeln!(out, "    setp.gt.u32 {p_t}, {t2}, {t1};");
    let _ = writeln!(out, "    @{p_t} bra L_SWZ_END_{tag};");
    let _ = writeln!(out, "    sub.u32 {t2}, {t2}, 8;"); // group_first_m
    let _ = writeln!(out, "    and.b32 {t1}, {out_m_r}, 7;"); // row_in_group
    let _ = writeln!(out, "    mad.lo.u32 {t1}, {t1}, {t0}, {out_n_r};"); // in_group
    let _ = writeln!(out, "    and.b32 {out_m_r}, {t1}, 7;");
    let _ = writeln!(out, "    add.u32 {out_m_r}, {t2}, {out_m_r};"); // swz_m
    let _ = writeln!(out, "    shr.u32 {out_n_r}, {t1}, 3;"); // swz_n
    let _ = writeln!(out, "L_SWZ_END_{tag}:");
}

/// Emit a 16-byte (8 half) prefetch into registers `%rb{rb_base}..+3` (`sm_75`, non-blocking
/// overlapped behind Tensor Core `mma.sync`!) OR directly into SRAM via `cp.async` (`sm_80`/`sm_90`).
///
/// Straight-line cold fallback for unaligned `K`/`N` / partial tiles preserves `ptxas` live ranges
/// with ZERO overhead on aligned fast paths and ZERO register pressure inflation.
#[allow(clippy::too_many_arguments)]
fn emit_prefetch_8half(
    target: PtxTarget,
    lbl: &str,
    g_rd: &str,
    smem_base_rd: &str,
    smem_off: u32,
    vec_ok_p: &str,
    row_ok_p: &str,
    col_r: &str,
    col_lim_r: &str,
    rb_base: u32,
    tmp_r: &str,
    tmp_p: &str,
    tmp_rd: &str,
    out: &mut String,
) {
    if target.supports_cp_async() {
        let _ = writeln!(out, "    add.u64 {tmp_rd}, {smem_base_rd}, {smem_off};");
        let _ = writeln!(
            out,
            "    @{vec_ok_p} cp.async.ca.shared.global [{tmp_rd}], [{g_rd}], 16;"
        );
        let _ = writeln!(out, "    @{vec_ok_p} bra L_PF_{lbl}_OK;");
        for j in 0_u32..8 {
            let off = j * 2;
            let _ = writeln!(out, "    mov.u16 %rh{j}, 0;");
            let _ = writeln!(out, "    add.u32 {tmp_r}, {col_r}, {j};");
            let _ = writeln!(out, "    setp.lt.u32 {tmp_p}, {tmp_r}, {col_lim_r};");
            let _ = writeln!(out, "    and.pred {tmp_p}, {row_ok_p}, {tmp_p};");
            let _ = writeln!(out, "    @{tmp_p} ld.global.u16 %rh{j}, [{g_rd}+{off}];");
        }
        for pair in 0_u32..4 {
            let _ = writeln!(
                out,
                "    mov.b32 %rb{}, {{%rh{}, %rh{}}};",
                rb_base + pair,
                pair * 2,
                pair * 2 + 1
            );
        }
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [{tmp_rd}], {{%rb{rb_base}, %rb{}, %rb{}, %rb{}}};",
            rb_base + 1,
            rb_base + 2,
            rb_base + 3
        );
        let _ = writeln!(out, "L_PF_{lbl}_OK:");
    } else {
        let _ = writeln!(out, "    @!{vec_ok_p} bra L_PF_{lbl}_SC;");
        let _ = writeln!(
            out,
            "    ld.global.v4.b32 {{%rb{rb_base}, %rb{}, %rb{}, %rb{}}}, [{g_rd}];",
            rb_base + 1,
            rb_base + 2,
            rb_base + 3
        );
        let _ = writeln!(out, "    bra L_PF_{lbl}_OK;");
        let _ = writeln!(out, "L_PF_{lbl}_SC:");
        for pair in 0_u32..4 {
            let _ = writeln!(out, "    mov.b32 %rb{}, 0;", rb_base + pair);
        }
        let _ = writeln!(out, "    @!{row_ok_p} bra L_PF_{lbl}_OK;");
        for j in 0_u32..8 {
            let off = j * 2;
            let _ = writeln!(out, "    mov.u16 %rh{j}, 0;");
            let _ = writeln!(out, "    add.u32 {tmp_r}, {col_r}, {j};");
            let _ = writeln!(out, "    setp.lt.u32 {tmp_p}, {tmp_r}, {col_lim_r};");
            let _ = writeln!(out, "    @{tmp_p} ld.global.u16 %rh{j}, [{g_rd}+{off}];");
        }
        for pair in 0_u32..4 {
            let _ = writeln!(
                out,
                "    mov.b32 %rb{}, {{%rh{}, %rh{}}};",
                rb_base + pair,
                pair * 2,
                pair * 2 + 1
            );
        }
        let _ = writeln!(out, "L_PF_{lbl}_OK:");
    }
}

/// Emit `A [64x32]` + `B [32x64]` prefetch for `strata_rt_gemm_tc_splitk`.
#[allow(clippy::too_many_arguments)]
fn emit_sk_prefetch_stage(
    target: PtxTarget,
    tag: &str,
    stage_a_off: u32,
    stage_b_off: u32,
    k_cur_r: &str,
    out: &mut String,
) {
    let _ = writeln!(out, "    add.u32 %r36, {k_cur_r}, %r23;");
    let _ = writeln!(out, "    add.u32 %r37, %r36, 7;");
    let _ = writeln!(out, "    setp.lt.u32 %p10, %r37, %r1;");
    let _ = writeln!(out, "    and.pred %p10, %p0, %p10;");
    for (p, m_pred, g_rd, s_add, rb_b) in [
        (0_u32, "%p3", "%rd7", 0_u32, 0_u32),
        (1, "%p4", "%rd8", 2048_u32, 4_u32),
    ] {
        let _ = writeln!(out, "    and.pred %p11, {m_pred}, %p10;");
        emit_prefetch_8half(
            target,
            &format!("SKA_{tag}_{p}"),
            g_rd,
            "%rd6",
            stage_a_off + s_add,
            "%p11",
            m_pred,
            "%r36",
            "%r1",
            rb_b,
            "%r39",
            "%p19",
            "%rd24",
            out,
        );
    }
    for (p, k_add, g_rd, s_add, rb_b) in [
        (0_u32, 0_u32, "%rd10", 0_u32, 8_u32),
        (1, 16, "%rd11", 2048_u32, 12_u32),
    ] {
        let _ = writeln!(out, "    add.u32 %r36, {k_cur_r}, %r25;");
        if k_add > 0 {
            let _ = writeln!(out, "    add.u32 %r36, %r36, {k_add};");
        }
        let _ = writeln!(out, "    setp.lt.u32 %p10, %r36, %r1;");
        let _ = writeln!(out, "    and.pred %p11, %p5, %p10;");
        emit_prefetch_8half(
            target,
            &format!("SKB_{tag}_{p}"),
            g_rd,
            "%rd9",
            stage_b_off + s_add,
            "%p11",
            "%p10",
            "%r33",
            "%r2",
            rb_b,
            "%r39",
            "%p19",
            "%rd24",
            out,
        );
    }
}

/// Commit prefetched registers `%rb0..%rb15` into SRAM stage `(stage_a_off, stage_b_off)` on `sm_75`.
fn emit_sk_commit_sm75(stage_a_off: u32, stage_b_off: u32, out: &mut String) {
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd6+{stage_a_off}], {{%rb0, %rb1, %rb2, %rb3}};"
    );
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd6+{}], {{%rb4, %rb5, %rb6, %rb7}};",
        stage_a_off + 2048
    );
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd9+{stage_b_off}], {{%rb8, %rb9, %rb10, %rb11}};"
    );
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd9+{}], {{%rb12, %rb13, %rb14, %rb15}};",
        stage_b_off + 2048
    );
}

/// Emit 2x4 warp MMA compute over `BK = 32` from SRAM stage `(stage_a_off, stage_b_off)`.
fn emit_sk_mma_stage(target: PtxTarget, stage_a_off: u32, stage_b_off: u32, out: &mut String) {
    for k_step in 0_u32..2 {
        let rd_a_lo = 16 + k_step * 2;
        let rd_a_hi = rd_a_lo + 1;
        let b_lo = stage_b_off + k_step * 2048;
        let b_hi = b_lo + 1024;
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd{rd_a_lo}+{stage_a_off}];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb20, %rb21, %rb22, %rb23}}, [%rd{rd_a_hi}+{stage_a_off}];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb24, %rb25, %rb26, %rb27}}, [%rd20+{b_lo}];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb28, %rb29, %rb30, %rb31}}, [%rd20+{b_hi}];"
        );
        for (m_sub, a0, a1, a2, a3) in [
            (0_u32, "%rb16", "%rb17", "%rb20", "%rb21"),
            (1, "%rb18", "%rb19", "%rb22", "%rb23"),
        ] {
            for (n_sub, b0, b1) in [
                (0_u32, "%rb24", "%rb28"),
                (1, "%rb25", "%rb29"),
                (2, "%rb26", "%rb30"),
                (3, "%rb27", "%rb31"),
            ] {
                let d0 = (m_sub * 4 + n_sub) * 4;
                emit_mma_k16(
                    target,
                    &format!("%f{d0}"),
                    &format!("%f{}", d0 + 1),
                    &format!("%f{}", d0 + 2),
                    &format!("%f{}", d0 + 3),
                    a0,
                    a1,
                    a2,
                    a3,
                    b0,
                    b1,
                    out,
                );
            }
        }
    }
}

/// Split-K + 3-Stage `cp.async` (`sm_80`/`sm_90`) / Register-Overlapped (`sm_75`) `64x64x32`
/// TC GEMM with 8-wide L2 CTA swizzling and fused register epilogues.
///
/// Grid: `(ceil(N / 64), ceil(M / 64), split_k)`, Block: `(128, 1, 1)`.
fn emit_gemm_tc_splitk(target: PtxTarget, out: &mut String) {
    let stages: u32 = if target.supports_cp_async() { 3 } else { 2 };
    let zero_hex = ptx_f32_hex(0.0);

    let _ = writeln!(
        out,
        "// Strata M29 Split-K + {stages}-Stage Pipelined TC GEMM + L2 Swizzle + Fused Epilogue (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_gemm_tc_splitk(");
    let _ = writeln!(out, "    .param .u64 p_a,");
    let _ = writeln!(out, "    .param .u64 p_b,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_res,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_m,");
    let _ = writeln!(out, "    .param .u32 p_k,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_split_k,");
    let _ = writeln!(out, "    .param .u32 p_epilogue");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<20>;");
    let _ = writeln!(out, "    .reg .u16 %rh<8>;");
    let _ = writeln!(out, "    .reg .u32 %r<48>;");
    let _ = writeln!(out, "    .reg .b32 %rb<32>;");
    let _ = writeln!(out, "    .reg .u64 %rd<28>;");
    let _ = writeln!(out, "    .reg .f32 %f<40>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_a[{}];", 4096 * stages);
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_b[{}];", 4096 * stages);
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_a];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_b];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd26, [p_res];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r40, [p_split_k];");
    let _ = writeln!(out, "    ld.param.u32 %r41, [p_epilogue];");

    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    emit_l2_cta_swizzle("SK", "%r4", "%r5", "%r6", "%r7", "%r8", "%p6", out);
    let _ = writeln!(out, "    shl.b32 %r4, %r4, 6;"); // cta_n
    let _ = writeln!(out, "    shl.b32 %r5, %r5, 6;"); // cta_m
    let _ = writeln!(out, "    mov.u32 %r42, %ctaid.z;"); // split_id
    let _ = writeln!(out, "    shr.u32 %r6, %r3, 5;"); // warp_id
    let _ = writeln!(out, "    and.b32 %r7, %r3, 31;"); // lane
    let _ = writeln!(out, "    shr.u32 %r8, %r6, 1;"); // warp_m
    let _ = writeln!(out, "    and.b32 %r9, %r6, 1;"); // warp_n

    // Dispatch by `p_split_k`:
    //   - `p_split_k == 0xFFFFFFFF`: Jagged CSR Dense TC MoE (`expert = %ctaid.z`, `p_bias = offsets_u32`).
    //   - `p_split_k == 0`:          3D-grid Batched TC GEMM (`batch = %ctaid.z`, full K `[0, K)`).
    //   - `p_split_k >= 1`:          Split-K TC GEMM (`split_id = %ctaid.z`, aligned BK=32 K-slice).
    let _ = writeln!(out, "    setp.eq.u32 %p6, %r40, 0xffffffff;");
    let _ = writeln!(out, "    @!%p6 bra L_SK_CHK_BATCH;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r42, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd2, %rd21;");
    let _ = writeln!(out, "    ld.global.u32 %r43, [%rd21];"); // row_start
    let _ = writeln!(out, "    ld.global.u32 %r44, [%rd21+4];"); // row_end
    let _ = writeln!(out, "    sub.u32 %r0, %r44, %r43;"); // m_expert
    let _ = writeln!(out, "    setp.ge.u32 %p6, %r5, %r0;"); // cta_m >= m_expert -> uniform CTA exit!
    let _ = writeln!(out, "    @%p6 bra L_SK_EARLY_RET;");
    let _ = writeln!(out, "    mov.u32 %r45, 0;"); // k_start = 0
    let _ = writeln!(out, "    mov.u32 %r46, %r1;"); // k_end = K
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r43, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd21, %rd21, 1;");
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd21;"); // p_a += row_start * K * 2
    let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r42;"); // expert_id
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r1, %r2;");
    let _ = writeln!(out, "    mul.lo.u64 %rd21, %rd21, %rd22;");
    let _ = writeln!(out, "    shl.b64 %rd21, %rd21, 1;");
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd21;"); // p_b += expert * K * N * 2
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r43, %r2;");
    let _ = writeln!(out, "    shl.b64 %rd21, %rd21, 2;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd21;"); // p_out += row_start * N * 4
    let _ = writeln!(out, "    mov.u32 %r40, 1;");
    let _ = writeln!(out, "    mov.u32 %r41, 0;");
    let _ = writeln!(out, "    mov.u64 %rd2, 0;");
    let _ = writeln!(out, "    bra L_SK_POST_OUT_OFF;");
    let _ = writeln!(out, "L_SK_CHK_BATCH:");
    let _ = writeln!(out, "    setp.eq.u32 %p6, %r40, 0;");
    let _ = writeln!(out, "    @!%p6 bra L_SK_SPLIT_RANGE;");
    let _ = writeln!(out, "    mov.u32 %r45, 0;"); // k_start = 0
    let _ = writeln!(out, "    mov.u32 %r46, %r1;"); // k_end = K
    let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r42;"); // batch
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r0, %r1;");
    let _ = writeln!(out, "    mul.lo.u64 %rd21, %rd21, %rd22;");
    let _ = writeln!(out, "    shl.b64 %rd21, %rd21, 1;");
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd21;"); // p_a += batch * M * K * 2
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r1, %r2;");
    let _ = writeln!(out, "    mul.lo.u64 %rd21, %rd21, %rd22;");
    let _ = writeln!(out, "    shl.b64 %rd21, %rd21, 1;");
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd21;"); // p_b += batch * K * N * 2
    let _ = writeln!(out, "    bra L_SK_RANGE_DONE;");
    let _ = writeln!(out, "L_SK_SPLIT_RANGE:");
    let _ = writeln!(out, "    add.u32 %r43, %r1, 31;");
    let _ = writeln!(out, "    shr.u32 %r43, %r43, 5;");
    let _ = writeln!(out, "    add.u32 %r44, %r43, %r40;");
    let _ = writeln!(out, "    sub.u32 %r44, %r44, 1;");
    let _ = writeln!(out, "    div.u32 %r44, %r44, %r40;");
    let _ = writeln!(out, "    mul.lo.u32 %r45, %r42, %r44;");
    let _ = writeln!(out, "    shl.b32 %r45, %r45, 5;"); // k_start
    let _ = writeln!(out, "    add.u32 %r46, %r42, 1;");
    let _ = writeln!(out, "    mul.lo.u32 %r46, %r46, %r44;");
    let _ = writeln!(out, "    shl.b32 %r46, %r46, 5;");
    let _ = writeln!(out, "    min.u32 %r46, %r46, %r1;"); // k_end
    let _ = writeln!(out, "L_SK_RANGE_DONE:");

    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r0, %r2;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r42;");
    let _ = writeln!(out, "    mul.lo.u64 %rd21, %rd21, %rd22;");
    let _ = writeln!(out, "    shl.b64 %rd21, %rd21, 2;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd21;");
    let _ = writeln!(out, "L_SK_POST_OUT_OFF:");

    let _ = writeln!(out, "    and.b32 %r10, %r1, 7;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r10, 0;");
    let _ = writeln!(out, "    and.b32 %r11, %r2, 7;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r11, 0;");
    let _ = writeln!(out, "    and.b32 %r12, %r2, 1;");
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r12, 0;");

    let _ = writeln!(out, "    mov.u64 %rd4, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd5, smem_b;");

    // A & B ldmatrix stage-0 XOR-swizzled pointers
    let _ = writeln!(out, "    shl.b32 %r13, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, %r7;");
    let _ = writeln!(out, "    and.b32 %r14, %r13, 3;");
    let _ = writeln!(out, "    shl.b32 %r15, %r13, 2;");
    for k_chunk in 0_u32..4 {
        let rd_a = 16 + k_chunk;
        if k_chunk == 0 {
            let _ = writeln!(out, "    add.u32 %r16, %r15, %r14;");
        } else {
            let _ = writeln!(out, "    xor.b32 %r17, %r14, {k_chunk};");
            let _ = writeln!(out, "    add.u32 %r16, %r15, %r17;");
        }
        let _ = writeln!(out, "    shl.b32 %r16, %r16, 4;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd{rd_a}, %r16;");
        let _ = writeln!(out, "    add.u64 %rd{rd_a}, %rd4, %rd{rd_a};");
    }
    let _ = writeln!(out, "    and.b32 %r18, %r7, 7;");
    let _ = writeln!(out, "    shr.u32 %r19, %r7, 3;");
    let _ = writeln!(out, "    shl.b32 %r20, %r9, 2;");
    let _ = writeln!(out, "    add.u32 %r19, %r19, %r20;");
    let _ = writeln!(out, "    xor.b32 %r19, %r19, %r18;");
    let _ = writeln!(out, "    shl.b32 %r20, %r18, 3;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, %r19;");
    let _ = writeln!(out, "    shl.b32 %r20, %r20, 4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r20;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd5, %rd20;");

    // A write pointers
    let _ = writeln!(out, "    shr.u32 %r21, %r3, 2;");
    let _ = writeln!(out, "    and.b32 %r22, %r3, 3;");
    let _ = writeln!(out, "    shl.b32 %r23, %r22, 3;");
    let _ = writeln!(out, "    and.b32 %r24, %r21, 3;");
    let _ = writeln!(out, "    xor.b32 %r24, %r22, %r24;");
    let _ = writeln!(out, "    shl.b32 %r26, %r21, 2;");
    let _ = writeln!(out, "    add.u32 %r26, %r26, %r24;");
    let _ = writeln!(out, "    shl.b32 %r26, %r26, 4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd6, %r26;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd4, %rd6;");
    let _ = writeln!(out, "    add.u32 %r27, %r5, %r21;");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r27, %r0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r27, %r1;");
    let _ = writeln!(out, "    add.u32 %r28, %r45, %r23;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd23, %r28;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd23;");
    let _ = writeln!(out, "    shl.b64 %rd7, %rd7, 1;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd0, %rd7;");
    let _ = writeln!(out, "    add.u32 %r27, %r27, 32;");
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r27, %r0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd24, %r1, 64;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd7, %rd24;");

    // B write pointers
    let _ = writeln!(out, "    shr.u32 %r25, %r3, 3;");
    let _ = writeln!(out, "    and.b32 %r29, %r3, 7;");
    let _ = writeln!(out, "    shl.b32 %r30, %r29, 3;");
    let _ = writeln!(out, "    and.b32 %r31, %r25, 7;");
    let _ = writeln!(out, "    xor.b32 %r31, %r29, %r31;");
    let _ = writeln!(out, "    shl.b32 %r32, %r25, 3;");
    let _ = writeln!(out, "    add.u32 %r32, %r32, %r31;");
    let _ = writeln!(out, "    shl.b32 %r32, %r32, 4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd9, %r32;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd5, %rd9;");
    let _ = writeln!(out, "    add.u32 %r33, %r4, %r30;");
    let _ = writeln!(out, "    add.u32 %r34, %r33, 7;");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r34, %r2;");
    let _ = writeln!(out, "    and.pred %p5, %p1, %p5;");
    let _ = writeln!(out, "    add.u32 %r35, %r45, %r25;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r35, %r2;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd23, %r33;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd23;");
    let _ = writeln!(out, "    shl.b64 %rd10, %rd10, 1;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r2, 32;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd10, %rd12;");
    let _ = writeln!(out, "    shl.b64 %rd13, %rd12, 1;");

    for acc in 0..32 {
        let _ = writeln!(out, "    mov.f32 %f{acc}, {zero_hex};");
    }

    let _ = writeln!(out, "    setp.ge.u32 %p6, %r45, %r46;");
    let _ = writeln!(out, "    @%p6 bra L_SK_DONE;");

    if target.supports_cp_async() {
        let _ = writeln!(out, "    mov.u32 %r47, %r45;");
        emit_sk_prefetch_stage(target, "P0", 0, 0, "%r47", out);
        let _ = writeln!(out, "    cp.async.commit_group;");
        let _ = writeln!(out, "    add.u32 %r47, %r47, 32;");
        let _ = writeln!(out, "    setp.lt.u32 %p7, %r47, %r46;");
        let _ = writeln!(out, "    @!%p7 bra L_SK_P1_DONE;");
        let _ = writeln!(out, "    add.u64 %rd7, %rd7, 64;");
        let _ = writeln!(out, "    add.u64 %rd8, %rd8, 64;");
        let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd13;");
        let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd13;");
        emit_sk_prefetch_stage(target, "P1", 4096, 4096, "%r47", out);
        let _ = writeln!(out, "L_SK_P1_DONE:");
        let _ = writeln!(out, "    cp.async.commit_group;");
        let _ = writeln!(out, "    cp.async.wait_group 1;");
        let _ = writeln!(out, "    bar.sync 0;");
        let _ = writeln!(out, "    mov.u32 %r38, %r45;");

        let _ = writeln!(out, "L_SK_LOOP3:");
        for s in 0_u32..3 {
            let cur_off = s * 4096;
            let nxt_off = ((s + 2) % 3) * 4096;
            let _ = writeln!(out, "    add.u32 %r47, %r47, 32;");
            let _ = writeln!(out, "    setp.lt.u32 %p7, %r47, %r46;");
            let _ = writeln!(out, "    @!%p7 bra L_SK_L3_CP_{s};");
            let _ = writeln!(out, "    add.u64 %rd7, %rd7, 64;");
            let _ = writeln!(out, "    add.u64 %rd8, %rd8, 64;");
            let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd13;");
            let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd13;");
            emit_sk_prefetch_stage(target, &format!("S{s}"), nxt_off, nxt_off, "%r47", out);
            let _ = writeln!(out, "L_SK_L3_CP_{s}:");
            let _ = writeln!(out, "    cp.async.commit_group;");
            emit_sk_mma_stage(target, cur_off, cur_off, out);
            let _ = writeln!(out, "    add.u32 %r38, %r38, 32;");
            let _ = writeln!(out, "    setp.ge.u32 %p8, %r38, %r46;");
            let _ = writeln!(out, "    @%p8 bra L_SK_DRAIN;");
            let _ = writeln!(out, "    cp.async.wait_group 1;");
            let _ = writeln!(out, "    bar.sync 0;");
        }
        let _ = writeln!(out, "    bra L_SK_LOOP3;");
        let _ = writeln!(out, "L_SK_DRAIN:");
        let _ = writeln!(out, "    cp.async.wait_group 0;");
        let _ = writeln!(out, "    bar.sync 0;");
    } else {
        // ---- TRUE REGISTER-OVERLAPPED SOFTWARE PIPELINE (`sm_75`): ld.global -> MMA -> st.shared! ----
        let _ = writeln!(out, "    mov.u32 %r47, %r45;");
        emit_sk_prefetch_stage(target, "P0", 0, 0, "%r47", out);
        emit_sk_commit_sm75(0, 0, out);
        let _ = writeln!(out, "    bar.sync 0;");
        let _ = writeln!(out, "L_SK_LOOP2:");
        for (s, cur_off, nxt_off) in [(0_u32, 0_u32, 4096_u32), (1, 4096, 0)] {
            let _ = writeln!(out, "    add.u32 %r47, %r47, 32;");
            let _ = writeln!(out, "    setp.lt.u32 %p7, %r47, %r46;");
            let _ = writeln!(out, "    @!%p7 bra L_SK_COMP2_{s};");
            let _ = writeln!(out, "    add.u64 %rd7, %rd7, 64;");
            let _ = writeln!(out, "    add.u64 %rd8, %rd8, 64;");
            let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd13;");
            let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd13;");
            // Launch non-blocking global loads into %rb0..%rb15 BEFORE running MMA!
            emit_sk_prefetch_stage(target, &format!("S{s}"), nxt_off, nxt_off, "%r47", out);
            let _ = writeln!(out, "L_SK_COMP2_{s}:");
            // Overlap ALL 16 mma.sync ops on current SRAM stage while loads arrive from HBM/L2!
            emit_sk_mma_stage(target, cur_off, cur_off, out);
            let _ = writeln!(out, "    @!%p7 bra L_SK_DONE;");
            // Commit prefetched registers into next SRAM stage ONLY after MMA completes!
            emit_sk_commit_sm75(nxt_off, nxt_off, out);
            let _ = writeln!(out, "    bar.sync 0;");
        }
        let _ = writeln!(out, "    bra L_SK_LOOP2;");
    }

    // ---- FUSED REGISTER EPILOGUE & STORE ----
    let _ = writeln!(out, "L_SK_DONE:");
    let _ = writeln!(out, "    setp.le.u32 %p12, %r40, 1;");
    let _ = writeln!(out, "    and.b32 %r36, %r41, 1;");
    let _ = writeln!(out, "    setp.ne.u32 %p13, %r36, 0;");
    let _ = writeln!(out, "    and.pred %p13, %p12, %p13;");
    let _ = writeln!(out, "    and.b32 %r36, %r41, 2;");
    let _ = writeln!(out, "    setp.ne.u32 %p14, %r36, 0;");
    let _ = writeln!(out, "    and.pred %p14, %p12, %p14;");
    let _ = writeln!(out, "    setp.ne.u64 %p15, %rd2, 0;");
    let _ = writeln!(out, "    and.pred %p15, %p13, %p15;");

    let _ = writeln!(out, "    shr.u32 %r36, %r7, 2;");
    let _ = writeln!(out, "    and.b32 %r37, %r7, 3;");
    let _ = writeln!(out, "    shl.b32 %r38, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r38, %r5, %r38;");
    let _ = writeln!(out, "    add.u32 %r38, %r38, %r36;");
    let _ = writeln!(out, "    shl.b32 %r39, %r9, 5;");
    let _ = writeln!(out, "    add.u32 %r39, %r4, %r39;");
    let _ = writeln!(out, "    shl.b32 %r36, %r37, 1;");
    let _ = writeln!(out, "    add.u32 %r39, %r39, %r36;");

    for m_sub in 0_u32..2 {
        for n_sub in 0_u32..4 {
            let d0 = (m_sub * 4 + n_sub) * 4;
            let col_add = n_sub * 8;
            for half_row in 0_u32..2 {
                let row_add = m_sub * 16 + half_row * 8;
                let fa = d0 + half_row * 2;
                let fb = fa + 1;
                let tag = format!("M{m_sub}_N{n_sub}_H{half_row}");
                let _ = writeln!(out, "    add.u32 %r36, %r38, {row_add};");
                let _ = writeln!(out, "    setp.lt.u32 %p16, %r36, %r0;");
                let _ = writeln!(out, "    @!%p16 bra L_SKS_{tag};");
                let _ = writeln!(out, "    add.u32 %r37, %r39, {col_add};");
                let _ = writeln!(out, "    setp.lt.u32 %p17, %r37, %r2;");
                let _ = writeln!(out, "    @!%p17 bra L_SKS_{tag};");
                let _ = writeln!(out, "    add.u32 %r42, %r37, 1;");
                let _ = writeln!(out, "    setp.lt.u32 %p18, %r42, %r2;");

                let _ = writeln!(out, "    @!%p15 bra L_SKB_SKIP_{tag};");
                let _ = writeln!(out, "    mul.wide.u32 %rd24, %r37, 4;");
                let _ = writeln!(out, "    add.u64 %rd24, %rd2, %rd24;");
                let _ = writeln!(out, "    ld.global.f32 %f32, [%rd24];");
                let _ = writeln!(out, "    add.f32 %f{fa}, %f{fa}, %f32;");
                let _ = writeln!(out, "    @%p18 ld.global.f32 %f33, [%rd24+4];");
                let _ = writeln!(out, "    @%p18 add.f32 %f{fb}, %f{fb}, %f33;");
                let _ = writeln!(out, "L_SKB_SKIP_{tag}:");

                let _ = writeln!(out, "    @!%p13 bra L_SKSILU_SKIP_{tag};");
                emit_silu_reg(&format!("%f{fa}"), "%f32", out);
                emit_silu_reg(&format!("%f{fb}"), "%f33", out);
                let _ = writeln!(out, "L_SKSILU_SKIP_{tag}:");

                let _ = writeln!(out, "    mul.lo.u32 %r43, %r36, %r2;");
                let _ = writeln!(out, "    add.u32 %r43, %r43, %r37;");
                let _ = writeln!(out, "    mul.wide.u32 %rd24, %r43, 4;");

                let _ = writeln!(out, "    @!%p14 bra L_SKRES_SKIP_{tag};");
                let _ = writeln!(out, "    add.u64 %rd25, %rd26, %rd24;");
                let _ = writeln!(out, "    ld.global.f32 %f34, [%rd25];");
                let _ = writeln!(out, "    add.f32 %f{fa}, %f{fa}, %f34;");
                let _ = writeln!(out, "    @%p18 ld.global.f32 %f35, [%rd25+4];");
                let _ = writeln!(out, "    @%p18 add.f32 %f{fb}, %f{fb}, %f35;");
                let _ = writeln!(out, "L_SKRES_SKIP_{tag}:");

                let _ = writeln!(out, "    add.u64 %rd25, %rd3, %rd24;");
                let _ = writeln!(out, "    and.pred %p19, %p2, %p18;");
                let _ = writeln!(out, "    @!%p19 bra L_SKS_SC_{tag};");
                let _ = writeln!(out, "    st.global.v2.f32 [%rd25], {{%f{fa}, %f{fb}}};");
                let _ = writeln!(out, "    bra L_SKS_{tag};");
                let _ = writeln!(out, "L_SKS_SC_{tag}:");
                let _ = writeln!(out, "    st.global.f32 [%rd25], %f{fa};");
                let _ = writeln!(out, "    @%p18 st.global.f32 [%rd25+4], %f{fb};");
                let _ = writeln!(out, "L_SKS_{tag}:");
            }
        }
    }
    let _ = writeln!(out, "L_SK_EARLY_RET:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Deterministic FP32 Split-K Reduction + Fused Bias / SiLU / Residual Epilogue.
///
/// Grid: `(ceil(M * N / 256), 1, 1)`, Block: `(256, 1, 1)`.
fn emit_splitk_reduce_epilogue(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M29 Deterministic Split-K Reduction + Fused Epilogue"
    );
    let _ = writeln!(out, ".visible .entry strata_rt_splitk_reduce_epilogue(");
    let _ = writeln!(out, "    .param .u64 p_partial,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_res,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_total,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_split_k,");
    let _ = writeln!(out, "    .param .u32 p_epilogue");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<6>;");
    let _ = writeln!(out, "    .reg .u32 %r<10>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_partial];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_res];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_total];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_split_k];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_epilogue];");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r6, %r4, 256, %r5;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r6, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_SKR_EXIT;");

    let _ = writeln!(out, "    mov.f32 %f0, {zero_hex};");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd0, %rd4;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r0, 4;");
    let _ = writeln!(out, "    mov.u32 %r7, 0;");
    let _ = writeln!(out, "L_SKR_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r7, %r2;");
    let _ = writeln!(out, "    @%p1 bra L_SKR_EPI;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd5];");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd5, %rd6;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 1;");
    let _ = writeln!(out, "    bra L_SKR_LOOP;");

    let _ = writeln!(out, "L_SKR_EPI:");
    let _ = writeln!(out, "    and.b32 %r8, %r3, 1;");
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r8, 0;");
    let _ = writeln!(out, "    @!%p2 bra L_SKR_RES;");
    let _ = writeln!(out, "    setp.ne.u64 %p3, %rd1, 0;");
    let _ = writeln!(out, "    @!%p3 bra L_SKR_SILU;");
    let _ = writeln!(out, "    rem.u32 %r9, %r6, %r1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd7];");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
    let _ = writeln!(out, "L_SKR_SILU:");
    emit_silu_reg("%f0", "%f2", out);

    let _ = writeln!(out, "L_SKR_RES:");
    let _ = writeln!(out, "    and.b32 %r8, %r3, 2;");
    let _ = writeln!(out, "    setp.ne.u32 %p4, %r8, 0;");
    let _ = writeln!(out, "    @!%p4 bra L_SKR_ST;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd4;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd8];");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f3;");

    let _ = writeln!(out, "L_SKR_ST:");
    let _ = writeln!(out, "    add.u64 %rd9, %rd3, %rd4;");
    let _ = writeln!(out, "    st.global.f32 [%rd9], %f0;");
    let _ = writeln!(out, "L_SKR_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Dual-Projection Fused `SwiGLU` Tensor Core GEMM: `Y = silu(X @ W_gate) * (X @ W_up)`.
///
/// Register-overlapped software pipeline (`sm_75`) / `cp.async` (`sm_80`/`sm_90`), sharing `X`
/// in SRAM across both projections and writing ONLY `Y [M, H]` to HBM (ZERO intermediate HBM!).
/// Grid: `(ceil(H / 32), ceil(M / 64), 1)`, Block: `(128, 1, 1)` (`16 KiB` SRAM).
fn emit_fused_swiglu_tc(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);

    let _ = writeln!(
        out,
        "// Strata M29 Fused Dual-Projection SwiGLU TC GEMM (ZERO HBM intermediates, target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_fused_swiglu_tc(");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_w_gate,");
    let _ = writeln!(out, "    .param .u64 p_w_up,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_m,");
    let _ = writeln!(out, "    .param .u32 p_k,");
    let _ = writeln!(out, "    .param .u32 p_h");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<18>;");
    let _ = writeln!(out, "    .reg .u16 %rh<8>;");
    let _ = writeln!(out, "    .reg .u32 %r<44>;");
    let _ = writeln!(out, "    .reg .b32 %rb<32>;");
    let _ = writeln!(out, "    .reg .u64 %rd<26>;");
    let _ = writeln!(out, "    .reg .f32 %fg<16>;");
    let _ = writeln!(out, "    .reg .f32 %fu<16>;");
    let _ = writeln!(out, "    .reg .f32 %ft<4>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_x[8192];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_wg[4096];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_wu[4096];");
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_w_gate];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_w_up];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_h];");

    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    emit_l2_cta_swizzle("SWG", "%r4", "%r5", "%r6", "%r7", "%r8", "%p6", out);
    let _ = writeln!(out, "    shl.b32 %r4, %r4, 5;");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, 6;");
    let _ = writeln!(out, "    shr.u32 %r6, %r3, 5;");
    let _ = writeln!(out, "    and.b32 %r7, %r3, 31;");
    let _ = writeln!(out, "    shr.u32 %r8, %r6, 1;");
    let _ = writeln!(out, "    and.b32 %r9, %r6, 1;");

    let _ = writeln!(out, "    and.b32 %r40, %r1, 7;");
    let _ = writeln!(out, "    setp.eq.u32 %p10, %r40, 0;");
    let _ = writeln!(out, "    and.b32 %r41, %r2, 7;");
    let _ = writeln!(out, "    setp.eq.u32 %p11, %r41, 0;");
    let _ = writeln!(out, "    and.b32 %r42, %r2, 1;");
    let _ = writeln!(out, "    setp.eq.u32 %p12, %r42, 0;");

    let _ = writeln!(out, "    mov.u64 %rd4, smem_x;");
    let _ = writeln!(out, "    mov.u64 %rd5, smem_wg;");
    let _ = writeln!(out, "    mov.u64 %rd6, smem_wu;");

    // X ldmatrix.x4 pointers
    let _ = writeln!(out, "    shl.b32 %r10, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r10, %r10, %r7;");
    let _ = writeln!(out, "    and.b32 %r11, %r10, 3;");
    let _ = writeln!(out, "    shl.b32 %r12, %r10, 2;");
    for kc in 0_u32..4 {
        let rd_a = 16 + kc;
        if kc == 0 {
            let _ = writeln!(out, "    add.u32 %r13, %r12, %r11;");
        } else {
            let _ = writeln!(out, "    xor.b32 %r14, %r11, {kc};");
            let _ = writeln!(out, "    add.u32 %r13, %r12, %r14;");
        }
        let _ = writeln!(out, "    shl.b32 %r13, %r13, 4;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd{rd_a}, %r13;");
        let _ = writeln!(out, "    add.u64 %rd{rd_a}, %rd4, %rd{rd_a};");
    }

    // W_gate & W_up ldmatrix.x4.trans pointers
    let _ = writeln!(out, "    and.b32 %r15, %r7, 15;");
    let _ = writeln!(out, "    shr.u32 %r16, %r7, 4;");
    let _ = writeln!(out, "    shl.b32 %r17, %r9, 1;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, %r16;");
    let _ = writeln!(out, "    and.b32 %r18, %r15, 3;");
    let _ = writeln!(out, "    xor.b32 %r17, %r17, %r18;");
    let _ = writeln!(out, "    shl.b32 %r18, %r15, 6;");
    let _ = writeln!(out, "    shl.b32 %r17, %r17, 4;");
    let _ = writeln!(out, "    add.u32 %r18, %r18, %r17;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r18;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd6, %rd20;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd5, %rd20;");

    // X write pointers
    let _ = writeln!(out, "    shr.u32 %r19, %r3, 2;");
    let _ = writeln!(out, "    and.b32 %r20, %r3, 3;");
    let _ = writeln!(out, "    shl.b32 %r21, %r20, 3;");
    let _ = writeln!(out, "    and.b32 %r22, %r19, 3;");
    let _ = writeln!(out, "    xor.b32 %r22, %r20, %r22;");
    let _ = writeln!(out, "    shl.b32 %r23, %r19, 2;");
    let _ = writeln!(out, "    add.u32 %r23, %r23, %r22;");
    let _ = writeln!(out, "    shl.b32 %r23, %r23, 4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd7, %r23;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd4, %rd7;");
    let _ = writeln!(out, "    add.u32 %r24, %r5, %r19;");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r24, %r0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r24, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r21;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd8, %rd22;");
    let _ = writeln!(out, "    shl.b64 %rd8, %rd8, 1;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd0, %rd8;");
    let _ = writeln!(out, "    add.u32 %r24, %r24, 32;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r24, %r0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r1, 64;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd8, %rd22;");

    // W_gate & W_up write pointers
    let _ = writeln!(out, "    shr.u32 %r25, %r3, 2;");
    let _ = writeln!(out, "    and.b32 %r26, %r3, 3;");
    let _ = writeln!(out, "    shl.b32 %r27, %r26, 3;");
    let _ = writeln!(out, "    and.b32 %r28, %r25, 3;");
    let _ = writeln!(out, "    xor.b32 %r28, %r26, %r28;");
    let _ = writeln!(out, "    shl.b32 %r29, %r25, 6;");
    let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
    let _ = writeln!(out, "    add.u32 %r29, %r29, %r28;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd10, %r29;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd6, %rd10;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd5, %rd10;");
    let _ = writeln!(out, "    add.u32 %r30, %r4, %r27;");
    let _ = writeln!(out, "    add.u32 %r31, %r30, 7;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r31, %r2;");
    let _ = writeln!(out, "    and.pred %p2, %p11, %p2;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r25, %r2;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r30;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd12, %rd22;");
    let _ = writeln!(out, "    shl.b64 %rd12, %rd12, 1;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd2, %rd12;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd1, %rd12;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r2, 64;");

    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fg{i}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fu{i}, {zero_hex};");
    }
    let _ = writeln!(out, "    mov.u32 %r32, 0;");
    let _ = writeln!(out, "    setp.ge.u32 %p3, %r32, %r1;");
    let _ = writeln!(out, "    @%p3 bra L_SWG_DONE;");

    let emit_swg_prefetch = |tag: &str, sx: u32, sw: u32, out: &mut String| {
        let _ = writeln!(out, "    add.u32 %r33, %r32, %r21;");
        let _ = writeln!(out, "    add.u32 %r34, %r33, 7;");
        let _ = writeln!(out, "    setp.lt.u32 %p4, %r34, %r1;");
        let _ = writeln!(out, "    and.pred %p4, %p10, %p4;");
        for (p, mp, grd, off, rbb) in [
            (0_u32, "%p0", "%rd8", 0_u32, 0_u32),
            (1, "%p1", "%rd9", 2048, 4_u32),
        ] {
            let _ = writeln!(out, "    and.pred %p5, {mp}, %p4;");
            emit_prefetch_8half(
                target,
                &format!("SWX_{tag}_{p}"),
                grd,
                "%rd7",
                sx + off,
                "%p5",
                mp,
                "%r33",
                "%r1",
                rbb,
                "%r39",
                "%p15",
                "%rd24",
                out,
            );
        }
        let _ = writeln!(out, "    add.u32 %r33, %r32, %r25;");
        let _ = writeln!(out, "    setp.lt.u32 %p4, %r33, %r1;");
        let _ = writeln!(out, "    and.pred %p5, %p2, %p4;");
        for (nm, srd, grd, rbb) in [
            ("G", "%rd10", "%rd12", 8_u32),
            ("U", "%rd11", "%rd13", 12_u32),
        ] {
            emit_prefetch_8half(
                target,
                &format!("SW{nm}_{tag}"),
                grd,
                srd,
                sw,
                "%p5",
                "%p4",
                "%r30",
                "%r2",
                rbb,
                "%r39",
                "%p15",
                "%rd24",
                out,
            );
        }
    };
    let emit_swg_commit = |sx: u32, sw: u32, out: &mut String| {
        if target.supports_cp_async() {
            let _ = writeln!(out, "    cp.async.wait_group 0;");
        } else {
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd7+{sx}], {{%rb0, %rb1, %rb2, %rb3}};"
            );
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd7+{}], {{%rb4, %rb5, %rb6, %rb7}};",
                sx + 2048
            );
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd10+{sw}], {{%rb8, %rb9, %rb10, %rb11}};"
            );
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd11+{sw}], {{%rb12, %rb13, %rb14, %rb15}};"
            );
        }
    };

    emit_swg_prefetch("P0", 0, 0, out);
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cp.async.commit_group;");
    }
    emit_swg_commit(0, 0, out);
    let _ = writeln!(out, "    bar.sync 0;");

    let _ = writeln!(out, "L_SWG_LOOP:");
    for (s, cx, cw, nx, nw) in [
        (0_u32, 0_u32, 0_u32, 4096_u32, 2048_u32),
        (1, 4096, 2048, 0, 0),
    ] {
        let _ = writeln!(out, "    add.u32 %r32, %r32, 32;");
        let _ = writeln!(out, "    setp.lt.u32 %p6, %r32, %r1;");
        let _ = writeln!(out, "    @!%p6 bra L_SWG_COMP_{s};");
        let _ = writeln!(out, "    add.u64 %rd8, %rd8, 64;");
        let _ = writeln!(out, "    add.u64 %rd9, %rd9, 64;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd12, %rd14;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd13, %rd14;");
        emit_swg_prefetch(&format!("S{s}"), nx, nw, out);
        if target.supports_cp_async() {
            let _ = writeln!(out, "    cp.async.commit_group;");
        }
        let _ = writeln!(out, "L_SWG_COMP_{s}:");
        for ks in 0_u32..2 {
            let rd_a_lo = 16 + ks * 2;
            let rd_a_hi = rd_a_lo + 1;
            let w_off = cw + ks * 1024;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd{rd_a_lo}+{cx}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb20, %rb21, %rb22, %rb23}}, [%rd{rd_a_hi}+{cx}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb24, %rb25, %rb26, %rb27}}, [%rd20+{w_off}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb28, %rb29, %rb30, %rb31}}, [%rd21+{w_off}];"
            );
            for (m_sub, a0, a1, a2, a3) in [
                (0_u32, "%rb16", "%rb17", "%rb20", "%rb21"),
                (1, "%rb18", "%rb19", "%rb22", "%rb23"),
            ] {
                for (n_sub, g0, g1, u0, u1) in [
                    (0_u32, "%rb24", "%rb25", "%rb28", "%rb29"),
                    (1, "%rb26", "%rb27", "%rb30", "%rb31"),
                ] {
                    let d0 = (m_sub * 2 + n_sub) * 4;
                    emit_mma_k16(
                        target,
                        &format!("%fg{d0}"),
                        &format!("%fg{}", d0 + 1),
                        &format!("%fg{}", d0 + 2),
                        &format!("%fg{}", d0 + 3),
                        a0,
                        a1,
                        a2,
                        a3,
                        g0,
                        g1,
                        out,
                    );
                    emit_mma_k16(
                        target,
                        &format!("%fu{d0}"),
                        &format!("%fu{}", d0 + 1),
                        &format!("%fu{}", d0 + 2),
                        &format!("%fu{}", d0 + 3),
                        a0,
                        a1,
                        a2,
                        a3,
                        u0,
                        u1,
                        out,
                    );
                }
            }
        }
        let _ = writeln!(out, "    @!%p6 bra L_SWG_DONE;");
        emit_swg_commit(nx, nw, out);
        let _ = writeln!(out, "    bar.sync 0;");
    }
    let _ = writeln!(out, "    bra L_SWG_LOOP;");

    // ---- FUSED IN-REGISTER SwiGLU ----
    let _ = writeln!(out, "L_SWG_DONE:");
    let _ = writeln!(out, "    shr.u32 %r33, %r7, 2;");
    let _ = writeln!(out, "    and.b32 %r34, %r7, 3;");
    let _ = writeln!(out, "    shl.b32 %r35, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r35, %r5, %r35;");
    let _ = writeln!(out, "    add.u32 %r35, %r35, %r33;");
    let _ = writeln!(out, "    shl.b32 %r36, %r9, 4;");
    let _ = writeln!(out, "    add.u32 %r36, %r4, %r36;");
    let _ = writeln!(out, "    shl.b32 %r37, %r34, 1;");
    let _ = writeln!(out, "    add.u32 %r36, %r36, %r37;");
    for m_sub in 0_u32..2 {
        for n_sub in 0_u32..2 {
            let d0 = (m_sub * 2 + n_sub) * 4;
            let col_add = n_sub * 8;
            for half_row in 0_u32..2 {
                let row_add = m_sub * 16 + half_row * 8;
                let fa = d0 + half_row * 2;
                let fb = fa + 1;
                let tag = format!("M{m_sub}_N{n_sub}_H{half_row}");
                let _ = writeln!(out, "    add.u32 %r37, %r35, {row_add};");
                let _ = writeln!(out, "    setp.lt.u32 %p7, %r37, %r0;");
                let _ = writeln!(out, "    @!%p7 bra L_SWST_{tag};");
                let _ = writeln!(out, "    add.u32 %r38, %r36, {col_add};");
                let _ = writeln!(out, "    setp.lt.u32 %p8, %r38, %r2;");
                let _ = writeln!(out, "    @!%p8 bra L_SWST_{tag};");
                let _ = writeln!(out, "    add.u32 %r43, %r38, 1;");
                let _ = writeln!(out, "    setp.lt.u32 %p9, %r43, %r2;");
                emit_silu_reg(&format!("%fg{fa}"), "%ft0", out);
                emit_silu_reg(&format!("%fg{fb}"), "%ft1", out);
                let _ = writeln!(out, "    mul.f32 %fg{fa}, %fg{fa}, %fu{fa};");
                let _ = writeln!(out, "    mul.f32 %fg{fb}, %fg{fb}, %fu{fb};");
                let _ = writeln!(out, "    mul.lo.u32 %r39, %r37, %r2;");
                let _ = writeln!(out, "    add.u32 %r39, %r39, %r38;");
                let _ = writeln!(out, "    mul.wide.u32 %rd24, %r39, 4;");
                let _ = writeln!(out, "    add.u64 %rd24, %rd3, %rd24;");
                let _ = writeln!(out, "    and.pred %p15, %p12, %p9;");
                let _ = writeln!(out, "    @!%p15 bra L_SWST_SC_{tag};");
                let _ = writeln!(out, "    st.global.v2.f32 [%rd24], {{%fg{fa}, %fg{fb}}};");
                let _ = writeln!(out, "    bra L_SWST_{tag};");
                let _ = writeln!(out, "L_SWST_SC_{tag}:");
                let _ = writeln!(out, "    st.global.f32 [%rd24], %fg{fa};");
                let _ = writeln!(out, "    @%p9 st.global.f32 [%rd24+4], %fg{fb};");
                let _ = writeln!(out, "L_SWST_{tag}:");
            }
        }
    }
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// High-Arithmetic-Intensity `128x128x32` Tensor Core GEMM (8 warps = 256 threads, `4(M) x 2(N)`
/// warp grid, `32x64` per warp = 64 FP32 accumulators, `32 KiB` exact double-buffered XOR SRAM,
/// register-overlapped software pipeline + 8-wide L2 CTA swizzling!).
///
/// Grid: `(ceil(N / 128), ceil(M / 128), 1)`, Block: `(256, 1, 1)`.
fn emit_gemm_tc_128x128(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);

    let _ = writeln!(
        out,
        "// Strata M29 High-AI 128x128x32 TC GEMM (8 warps, 32 KiB XOR SRAM, L2 swizzle, target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_gemm_tc_128x128(");
    let _ = writeln!(out, "    .param .u64 p_a,");
    let _ = writeln!(out, "    .param .u64 p_b,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_m,");
    let _ = writeln!(out, "    .param .u32 p_k,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_silu");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<18>;");
    let _ = writeln!(out, "    .reg .u16 %rh<8>;");
    let _ = writeln!(out, "    .reg .u32 %r<46>;");
    let _ = writeln!(out, "    .reg .b32 %rb<32>;");
    let _ = writeln!(out, "    .reg .u64 %rd<26>;");
    let _ = writeln!(out, "    .reg .f32 %f<66>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_a[16384];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_b[16384];");
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_a];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_b];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r40, [p_silu];");

    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    emit_l2_cta_swizzle("128", "%r4", "%r5", "%r6", "%r7", "%r8", "%p6", out);
    let _ = writeln!(out, "    shl.b32 %r4, %r4, 7;");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, 7;");
    let _ = writeln!(out, "    shr.u32 %r6, %r3, 5;");
    let _ = writeln!(out, "    and.b32 %r7, %r3, 31;");
    let _ = writeln!(out, "    shr.u32 %r8, %r6, 1;");
    let _ = writeln!(out, "    and.b32 %r9, %r6, 1;");

    let _ = writeln!(out, "    and.b32 %r42, %r1, 7;");
    let _ = writeln!(out, "    setp.eq.u32 %p10, %r42, 0;");
    let _ = writeln!(out, "    and.b32 %r43, %r2, 7;");
    let _ = writeln!(out, "    setp.eq.u32 %p11, %r43, 0;");
    let _ = writeln!(out, "    and.b32 %r44, %r2, 1;");
    let _ = writeln!(out, "    setp.eq.u32 %p12, %r44, 0;");

    let _ = writeln!(out, "    mov.u64 %rd4, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd5, smem_b;");

    // A ldmatrix.x4 pointers (%rd16..%rd19)
    let _ = writeln!(out, "    shl.b32 %r10, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r10, %r10, %r7;");
    let _ = writeln!(out, "    and.b32 %r11, %r10, 3;");
    let _ = writeln!(out, "    shl.b32 %r12, %r10, 2;");
    for kc in 0_u32..4 {
        let rd_a = 16 + kc;
        if kc == 0 {
            let _ = writeln!(out, "    add.u32 %r13, %r12, %r11;");
        } else {
            let _ = writeln!(out, "    xor.b32 %r14, %r11, {kc};");
            let _ = writeln!(out, "    add.u32 %r13, %r12, %r14;");
        }
        let _ = writeln!(out, "    shl.b32 %r13, %r13, 4;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd{rd_a}, %r13;");
        let _ = writeln!(out, "    add.u64 %rd{rd_a}, %rd4, %rd{rd_a};");
    }

    // B ldmatrix.x4.trans pointers (%rd20, %rd21)
    let _ = writeln!(out, "    and.b32 %r15, %r7, 7;");
    let _ = writeln!(out, "    shr.u32 %r16, %r7, 3;");
    let _ = writeln!(out, "    shl.b32 %r17, %r9, 3;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, %r16;");
    let _ = writeln!(out, "    xor.b32 %r18, %r17, %r15;");
    let _ = writeln!(out, "    shl.b32 %r19, %r15, 8;");
    let _ = writeln!(out, "    shl.b32 %r18, %r18, 4;");
    let _ = writeln!(out, "    add.u32 %r18, %r19, %r18;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r18;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd5, %rd20;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, 4;");
    let _ = writeln!(out, "    xor.b32 %r18, %r17, %r15;");
    let _ = writeln!(out, "    shl.b32 %r18, %r18, 4;");
    let _ = writeln!(out, "    add.u32 %r18, %r19, %r18;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd21, %r18;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd5, %rd21;");

    // A write pointers
    let _ = writeln!(out, "    shr.u32 %r20, %r3, 2;");
    let _ = writeln!(out, "    and.b32 %r21, %r3, 3;");
    let _ = writeln!(out, "    shl.b32 %r22, %r21, 3;");
    let _ = writeln!(out, "    and.b32 %r23, %r20, 3;");
    let _ = writeln!(out, "    xor.b32 %r23, %r21, %r23;");
    let _ = writeln!(out, "    shl.b32 %r24, %r20, 2;");
    let _ = writeln!(out, "    add.u32 %r24, %r24, %r23;");
    let _ = writeln!(out, "    shl.b32 %r24, %r24, 4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd6, %r24;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd4, %rd6;");
    let _ = writeln!(out, "    add.u32 %r25, %r5, %r20;");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r25, %r0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r25, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r22;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd22;");
    let _ = writeln!(out, "    shl.b64 %rd7, %rd7, 1;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd0, %rd7;");
    let _ = writeln!(out, "    add.u32 %r25, %r25, 64;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r25, %r0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r1, 128;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd7, %rd22;");

    // B write pointers
    let _ = writeln!(out, "    shr.u32 %r26, %r3, 4;");
    let _ = writeln!(out, "    and.b32 %r27, %r3, 15;");
    let _ = writeln!(out, "    shl.b32 %r28, %r27, 3;");
    let _ = writeln!(out, "    and.b32 %r29, %r26, 7;");
    let _ = writeln!(out, "    xor.b32 %r29, %r27, %r29;");
    let _ = writeln!(out, "    shl.b32 %r30, %r26, 8;");
    let _ = writeln!(out, "    shl.b32 %r29, %r29, 4;");
    let _ = writeln!(out, "    add.u32 %r30, %r30, %r29;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd9, %r30;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd5, %rd9;");
    let _ = writeln!(out, "    add.u32 %r31, %r4, %r28;");
    let _ = writeln!(out, "    add.u32 %r32, %r31, 7;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r32, %r2;");
    let _ = writeln!(out, "    and.pred %p2, %p11, %p2;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r26, %r2;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r31;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd22;");
    let _ = writeln!(out, "    shl.b64 %rd10, %rd10, 1;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r2, 32;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd10, %rd12;");
    let _ = writeln!(out, "    shl.b64 %rd13, %rd12, 1;");

    for i in 0..64 {
        let _ = writeln!(out, "    mov.f32 %f{i}, {zero_hex};");
    }
    let _ = writeln!(out, "    mov.u32 %r33, 0;");
    let _ = writeln!(out, "    setp.ge.u32 %p3, %r33, %r1;");
    let _ = writeln!(out, "    @%p3 bra L_128_DONE;");

    let emit_128_prefetch = |tag: &str, sa: u32, sb: u32, out: &mut String| {
        let _ = writeln!(out, "    add.u32 %r34, %r33, %r22;");
        let _ = writeln!(out, "    add.u32 %r35, %r34, 7;");
        let _ = writeln!(out, "    setp.lt.u32 %p4, %r35, %r1;");
        let _ = writeln!(out, "    and.pred %p4, %p10, %p4;");
        for (p, mp, grd, off, rbb) in [
            (0_u32, "%p0", "%rd7", 0_u32, 0_u32),
            (1, "%p1", "%rd8", 4096, 4_u32),
        ] {
            let _ = writeln!(out, "    and.pred %p5, {mp}, %p4;");
            emit_prefetch_8half(
                target,
                &format!("128A_{tag}_{p}"),
                grd,
                "%rd6",
                sa + off,
                "%p5",
                mp,
                "%r34",
                "%r1",
                rbb,
                "%r45",
                "%p15",
                "%rd24",
                out,
            );
        }
        for (p, ka, grd, off, rbb) in [
            (0_u32, 0_u32, "%rd10", 0_u32, 8_u32),
            (1, 16, "%rd11", 4096, 12_u32),
        ] {
            let _ = writeln!(out, "    add.u32 %r34, %r33, %r26;");
            if ka > 0 {
                let _ = writeln!(out, "    add.u32 %r34, %r34, {ka};");
            }
            let _ = writeln!(out, "    setp.lt.u32 %p4, %r34, %r1;");
            let _ = writeln!(out, "    and.pred %p5, %p2, %p4;");
            emit_prefetch_8half(
                target,
                &format!("128B_{tag}_{p}"),
                grd,
                "%rd9",
                sb + off,
                "%p5",
                "%p4",
                "%r31",
                "%r2",
                rbb,
                "%r45",
                "%p15",
                "%rd24",
                out,
            );
        }
    };
    let emit_128_commit = |sa: u32, sb: u32, out: &mut String| {
        if target.supports_cp_async() {
            let _ = writeln!(out, "    cp.async.wait_group 0;");
        } else {
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd6+{sa}], {{%rb0, %rb1, %rb2, %rb3}};"
            );
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd6+{}], {{%rb4, %rb5, %rb6, %rb7}};",
                sa + 4096
            );
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd9+{sb}], {{%rb8, %rb9, %rb10, %rb11}};"
            );
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd9+{}], {{%rb12, %rb13, %rb14, %rb15}};",
                sb + 4096
            );
        }
    };

    emit_128_prefetch("P0", 0, 0, out);
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cp.async.commit_group;");
    }
    emit_128_commit(0, 0, out);
    let _ = writeln!(out, "    bar.sync 0;");

    let _ = writeln!(out, "L_128_LOOP:");
    for (s, cur, nxt) in [(0_u32, 0_u32, 8192_u32), (1, 8192, 0)] {
        let _ = writeln!(out, "    add.u32 %r33, %r33, 32;");
        let _ = writeln!(out, "    setp.lt.u32 %p6, %r33, %r1;");
        let _ = writeln!(out, "    @!%p6 bra L_128_COMP_{s};");
        let _ = writeln!(out, "    add.u64 %rd7, %rd7, 64;");
        let _ = writeln!(out, "    add.u64 %rd8, %rd8, 64;");
        let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd13;");
        let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd13;");
        // Launch non-blocking global loads BEFORE running all 32 Tensor Core mma.sync ops!
        emit_128_prefetch(&format!("S{s}"), nxt, nxt, out);
        if target.supports_cp_async() {
            let _ = writeln!(out, "    cp.async.commit_group;");
        }
        let _ = writeln!(out, "L_128_COMP_{s}:");
        for ks in 0_u32..2 {
            let rd_a_lo = 16 + ks * 2;
            let rd_a_hi = rd_a_lo + 1;
            let b_lo = cur + ks * 4096;
            let b_hi = b_lo + 2048;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd{rd_a_lo}+{cur}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb20, %rb21, %rb22, %rb23}}, [%rd{rd_a_hi}+{cur}];"
            );
            for (n_half, b_rd) in [(0_u32, "%rd20"), (1, "%rd21")] {
                let _ = writeln!(
                    out,
                    "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb24, %rb25, %rb26, %rb27}}, [{b_rd}+{b_lo}];"
                );
                let _ = writeln!(
                    out,
                    "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb28, %rb29, %rb30, %rb31}}, [{b_rd}+{b_hi}];"
                );
                for (m_sub, a0, a1, a2, a3) in [
                    (0_u32, "%rb16", "%rb17", "%rb20", "%rb21"),
                    (1, "%rb18", "%rb19", "%rb22", "%rb23"),
                ] {
                    for (ns, b0, b1) in [
                        (0_u32, "%rb24", "%rb28"),
                        (1, "%rb25", "%rb29"),
                        (2, "%rb26", "%rb30"),
                        (3, "%rb27", "%rb31"),
                    ] {
                        let d0 = (m_sub * 8 + n_half * 4 + ns) * 4;
                        emit_mma_k16(
                            target,
                            &format!("%f{d0}"),
                            &format!("%f{}", d0 + 1),
                            &format!("%f{}", d0 + 2),
                            &format!("%f{}", d0 + 3),
                            a0,
                            a1,
                            a2,
                            a3,
                            b0,
                            b1,
                            out,
                        );
                    }
                }
            }
        }
        let _ = writeln!(out, "    @!%p6 bra L_128_DONE;");
        // Commit prefetched registers into next SRAM buffer AFTER MMA finishes!
        emit_128_commit(nxt, nxt, out);
        let _ = writeln!(out, "    bar.sync 0;");
    }
    let _ = writeln!(out, "    bra L_128_LOOP;");

    // ---- EPILOGUE ----
    let _ = writeln!(out, "L_128_DONE:");
    let _ = writeln!(out, "    setp.ne.u32 %p9, %r40, 0;");
    let _ = writeln!(out, "    shr.u32 %r36, %r7, 2;");
    let _ = writeln!(out, "    and.b32 %r37, %r7, 3;");
    let _ = writeln!(out, "    shl.b32 %r38, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r38, %r5, %r38;");
    let _ = writeln!(out, "    add.u32 %r38, %r38, %r36;");
    let _ = writeln!(out, "    shl.b32 %r39, %r9, 6;");
    let _ = writeln!(out, "    add.u32 %r39, %r4, %r39;");
    let _ = writeln!(out, "    shl.b32 %r36, %r37, 1;");
    let _ = writeln!(out, "    add.u32 %r39, %r39, %r36;");

    for m_sub in 0_u32..2 {
        for n_sub in 0_u32..8 {
            let d0 = (m_sub * 8 + n_sub) * 4;
            let col_add = n_sub * 8;
            for half_row in 0_u32..2 {
                let row_add = m_sub * 16 + half_row * 8;
                let fa = d0 + half_row * 2;
                let fb = fa + 1;
                let tag = format!("M{m_sub}_N{n_sub}_H{half_row}");
                let _ = writeln!(out, "    add.u32 %r36, %r38, {row_add};");
                let _ = writeln!(out, "    setp.lt.u32 %p7, %r36, %r0;");
                let _ = writeln!(out, "    @!%p7 bra L_128S_{tag};");
                let _ = writeln!(out, "    add.u32 %r37, %r39, {col_add};");
                let _ = writeln!(out, "    setp.lt.u32 %p8, %r37, %r2;");
                let _ = writeln!(out, "    @!%p8 bra L_128S_{tag};");
                let _ = writeln!(out, "    add.u32 %r45, %r37, 1;");
                let _ = writeln!(out, "    setp.lt.u32 %p13, %r45, %r2;");
                let _ = writeln!(out, "    @!%p9 bra L_128NS_{tag};");
                emit_silu_reg(&format!("%f{fa}"), "%f64", out);
                emit_silu_reg(&format!("%f{fb}"), "%f65", out);
                let _ = writeln!(out, "L_128NS_{tag}:");
                let _ = writeln!(out, "    mul.lo.u32 %r41, %r36, %r2;");
                let _ = writeln!(out, "    add.u32 %r41, %r41, %r37;");
                let _ = writeln!(out, "    mul.wide.u32 %rd24, %r41, 4;");
                let _ = writeln!(out, "    add.u64 %rd24, %rd2, %rd24;");
                let _ = writeln!(out, "    and.pred %p15, %p12, %p13;");
                let _ = writeln!(out, "    @!%p15 bra L_128S_SC_{tag};");
                let _ = writeln!(out, "    st.global.v2.f32 [%rd24], {{%f{fa}, %f{fb}}};");
                let _ = writeln!(out, "    bra L_128S_{tag};");
                let _ = writeln!(out, "L_128S_SC_{tag}:");
                let _ = writeln!(out, "    st.global.f32 [%rd24], %f{fa};");
                let _ = writeln!(out, "    @%p13 st.global.f32 [%rd24+4], %f{fb};");
                let _ = writeln!(out, "L_128S_{tag}:");
            }
        }
    }
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Tensor Core `mma.sync` Grouped MoE Weight Gradient Kernel:
/// `dW[e, i, j] = sum_{t = offsets[e]}^{offsets[e+1]-1} X_half[t, i] * dY_half[t, j]`.
///
/// Both `X_half [T_total, D_in]` and `dY_half [T_total, D_out]` are loaded with 100% coalesced
/// 128-bit loads along `D_in` / `D_out` into double-buffered XOR-swizzled `[32(t) x 64]` SRAM
/// tiles (`16 KiB` total!), and hardware `ldmatrix.m8n8.x4.trans` transposes `X` on the fly into
/// `mma.sync.m16n8k16` operand A (`25x` faster than scalar FP32 `grouped_mm_grad_w`!).
/// Grid: `(ceil(D_out / 64), ceil(D_in / 64), num_experts)`, Block: `(128, 1, 1)`.
fn emit_grouped_mm_grad_w_tc(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);

    let _ = writeln!(
        out,
        "\n// Strata M29 Tensor Core Grouped MoE dW = X^T @ dY (16 KiB XOR SRAM, target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_grouped_mm_grad_w_tc(");
    let _ = writeln!(out, "    .param .u64 p_x_half,");
    let _ = writeln!(out, "    .param .u64 p_dy_half,");
    let _ = writeln!(out, "    .param .u64 p_offsets,");
    let _ = writeln!(out, "    .param .u64 p_dw_f32,");
    let _ = writeln!(out, "    .param .u32 p_d_in,");
    let _ = writeln!(out, "    .param .u32 p_d_out");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<16>;");
    let _ = writeln!(out, "    .reg .u16 %rh<8>;");
    let _ = writeln!(out, "    .reg .u32 %r<44>;");
    let _ = writeln!(out, "    .reg .b32 %rb<32>;");
    let _ = writeln!(out, "    .reg .u64 %rd<24>;");
    let _ = writeln!(out, "    .reg .f32 %f<32>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_x[8192];"); // 2 x 4096 B ([32(t) x 64(D_in)])
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_dy[8192];"); // 2 x 4096 B ([32(t) x 64(D_out)])
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x_half];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_dy_half];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_offsets];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_dw_f32];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_d_in];"); // M = D_in
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d_out];"); // N = D_out

    let _ = writeln!(out, "    mov.u32 %r2, %tid.x;"); // 0..127
    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r3, %r3, 6;"); // cta_n (D_out)
    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r4, %r4, 6;"); // cta_m (D_in)
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.z;"); // expert e
    let _ = writeln!(out, "    shr.u32 %r6, %r2, 5;"); // warp 0..3
    let _ = writeln!(out, "    and.b32 %r7, %r2, 31;"); // lane 0..31
    let _ = writeln!(out, "    shr.u32 %r8, %r6, 1;"); // warp_m 0..1 (32 rows of D_in)
    let _ = writeln!(out, "    and.b32 %r9, %r6, 1;"); // warp_n 0..1 (32 cols of D_out)

    // Load [t_start, t_end) = offsets[e..e+1]
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd2, %rd14;");
    let _ = writeln!(out, "    ld.global.u32 %r10, [%rd14];"); // t_start
    let _ = writeln!(out, "    ld.global.u32 %r11, [%rd14+4];"); // t_end

    // Offset p_dw to expert e: dW + e * D_in * D_out * 4
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r0, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd15, %r5;");
    let _ = writeln!(out, "    mul.lo.u64 %rd14, %rd14, %rd15;");
    let _ = writeln!(out, "    shl.b64 %rd14, %rd14, 2;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd14;");

    // Zero accumulators
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %f{i}, {zero_hex};");
    }

    // Alignment predicates
    let _ = writeln!(out, "    and.b32 %r12, %r0, 7;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r12, 0;"); // D_in % 8 == 0
    let _ = writeln!(out, "    and.b32 %r13, %r1, 7;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r13, 0;"); // D_out % 8 == 0
    let _ = writeln!(out, "    and.b32 %r14, %r1, 1;");
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r14, 0;"); // D_out % 2 == 0

    // Empty expert fast exit -> store zeros!
    let _ = writeln!(out, "    setp.ge.u32 %p3, %r10, %r11;");
    let _ = writeln!(out, "    @%p3 bra L_GWT_DONE;");

    let _ = writeln!(out, "    mov.u64 %rd4, smem_x;");
    let _ = writeln!(out, "    mov.u64 %rd5, smem_dy;");

    // Precompute X ldmatrix.x4.trans pointers (%rd16 for m_sub=0, %rd17 for m_sub=1)!
    // smem_x is [32(t) x 64(D_in)], stride=128B (8 chunks of 16B), swizzle chunk ^ (t & 7).
    // Lane l: t_in_16 = ((l >> 4) << 3) | (l & 7), di_sub = (l >> 3) & 1.
    // m_sub=0: chunk0 = warp_m*4 + di_sub; m_sub=1: chunk1 = chunk0 + 2!
    let _ = writeln!(out, "    and.b32 %r15, %r7, 7;");
    let _ = writeln!(out, "    shr.u32 %r16, %r7, 4;");
    let _ = writeln!(out, "    shl.b32 %r16, %r16, 3;");
    let _ = writeln!(out, "    or.b32 %r16, %r16, %r15;"); // t_in_16 (0..15)
    let _ = writeln!(out, "    shr.u32 %r17, %r7, 3;");
    let _ = writeln!(out, "    and.b32 %r17, %r17, 1;"); // di_sub (0..1)
    let _ = writeln!(out, "    shl.b32 %r18, %r8, 2;");
    let _ = writeln!(out, "    add.u32 %r18, %r18, %r17;"); // chunk0
    let _ = writeln!(out, "    and.b32 %r19, %r16, 7;"); // t_in_16 & 7
    let _ = writeln!(out, "    xor.b32 %r20, %r18, %r19;"); // swz0
    let _ = writeln!(out, "    shl.b32 %r21, %r16, 7;"); // t_in_16 * 128 B
    let _ = writeln!(out, "    shl.b32 %r20, %r20, 4;");
    let _ = writeln!(out, "    add.u32 %r20, %r21, %r20;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd16, %r20;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd4, %rd16;");
    let _ = writeln!(out, "    add.u32 %r18, %r18, 2;"); // chunk1 (m_sub=1)
    let _ = writeln!(out, "    xor.b32 %r20, %r18, %r19;"); // swz1
    let _ = writeln!(out, "    shl.b32 %r20, %r20, 4;");
    let _ = writeln!(out, "    add.u32 %r20, %r21, %r20;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd17, %r20;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd4, %rd17;");

    // Precompute dY ldmatrix.x4.trans pointer (%rd18) — exact same as smem_b!
    let _ = writeln!(out, "    and.b32 %r22, %r7, 7;");
    let _ = writeln!(out, "    shr.u32 %r23, %r7, 3;");
    let _ = writeln!(out, "    shl.b32 %r24, %r9, 2;");
    let _ = writeln!(out, "    add.u32 %r23, %r23, %r24;");
    let _ = writeln!(out, "    xor.b32 %r23, %r23, %r22;");
    let _ = writeln!(out, "    shl.b32 %r24, %r22, 3;");
    let _ = writeln!(out, "    add.u32 %r24, %r24, %r23;");
    let _ = writeln!(out, "    shl.b32 %r24, %r24, 4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd18, %r24;");
    let _ = writeln!(out, "    add.u64 %rd18, %rd5, %rd18;");

    // Cooperative write pointers for BOTH X and dY (128 threads x 2 passes of 16x64 = 32x64 half!)
    let _ = writeln!(out, "    shr.u32 %r25, %r2, 3;"); // t_row 0..15
    let _ = writeln!(out, "    and.b32 %r26, %r2, 7;"); // col_chunk 0..7
    let _ = writeln!(out, "    shl.b32 %r27, %r26, 3;"); // col_in_tile 0..56
    let _ = writeln!(out, "    and.b32 %r28, %r25, 7;");
    let _ = writeln!(out, "    xor.b32 %r28, %r26, %r28;");
    let _ = writeln!(out, "    shl.b32 %r29, %r25, 3;");
    let _ = writeln!(out, "    add.u32 %r29, %r29, %r28;");
    let _ = writeln!(out, "    shl.b32 %r29, %r29, 4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd6, %r29;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd5, %rd6;"); // smem_dy_wr_s0
    let _ = writeln!(out, "    add.u64 %rd6, %rd4, %rd6;"); // smem_x_wr_s0

    // X global pointers starting at t_start (%r10) + t_row (%r25)
    let _ = writeln!(out, "    add.u32 %r30, %r4, %r27;"); // col_x = cta_m + col_in_tile
    let _ = writeln!(out, "    add.u32 %r31, %r30, 7;");
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r31, %r0;");
    let _ = writeln!(out, "    and.pred %p4, %p0, %p4;"); // X fast_vec_col
    let _ = writeln!(out, "    add.u32 %r32, %r10, %r25;"); // t0
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r32, %r0;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd19, %r30;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd8, %rd19;");
    let _ = writeln!(out, "    shl.b64 %rd8, %rd8, 1;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd0, %rd8;"); // gmem_x_p0
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r0, 32;"); // 16 * D_in * 2 B
    let _ = writeln!(out, "    add.u64 %rd9, %rd8, %rd12;"); // gmem_x_p1
    let _ = writeln!(out, "    shl.b64 %rd12, %rd12, 1;"); // 32 * D_in * 2 B

    // dY global pointers starting at t_start (%r10) + t_row (%r25)
    let _ = writeln!(out, "    add.u32 %r33, %r3, %r27;"); // col_dy = cta_n + col_in_tile
    let _ = writeln!(out, "    add.u32 %r34, %r33, 7;");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r34, %r1;");
    let _ = writeln!(out, "    and.pred %p5, %p1, %p5;"); // dY fast_vec_col
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r32, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd19, %r33;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd19;");
    let _ = writeln!(out, "    shl.b64 %rd10, %rd10, 1;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd10;"); // gmem_dy_p0
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r1, 32;"); // 16 * D_out * 2 B
    let _ = writeln!(out, "    add.u64 %rd11, %rd10, %rd13;"); // gmem_dy_p1
    let _ = writeln!(out, "    shl.b64 %rd13, %rd13, 1;"); // 32 * D_out * 2 B

    let _ = writeln!(out, "    mov.u32 %r35, %r10;"); // t_cur = t_start

    let emit_gwt_prefetch = |tag: &str, st_off: u32, out: &mut String| {
        for (p, t_add, gx, gdy, s_add, rbx, rbdy) in [
            (0_u32, 0_u32, "%rd8", "%rd10", 0_u32, 0_u32, 8_u32),
            (1, 16, "%rd9", "%rd11", 2048_u32, 4_u32, 12_u32),
        ] {
            let _ = writeln!(out, "    add.u32 %r36, %r35, %r25;");
            if t_add > 0 {
                let _ = writeln!(out, "    add.u32 %r36, %r36, {t_add};");
            }
            let _ = writeln!(out, "    setp.lt.u32 %p6, %r36, %r11;"); // t < t_end
            let _ = writeln!(out, "    and.pred %p7, %p4, %p6;");
            emit_prefetch_8half(
                target,
                &format!("GWTX_{tag}_{p}"),
                gx,
                "%rd6",
                st_off + s_add,
                "%p7",
                "%p6",
                "%r30",
                "%r0",
                rbx,
                "%r37",
                "%p15",
                "%rd20",
                out,
            );
            let _ = writeln!(out, "    and.pred %p7, %p5, %p6;");
            emit_prefetch_8half(
                target,
                &format!("GWTDY_{tag}_{p}"),
                gdy,
                "%rd7",
                st_off + s_add,
                "%p7",
                "%p6",
                "%r33",
                "%r1",
                rbdy,
                "%r37",
                "%p15",
                "%rd20",
                out,
            );
        }
    };
    let emit_gwt_commit = |st_off: u32, out: &mut String| {
        if target.supports_cp_async() {
            let _ = writeln!(out, "    cp.async.wait_group 0;");
        } else {
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd6+{st_off}], {{%rb0, %rb1, %rb2, %rb3}};"
            );
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd6+{}], {{%rb4, %rb5, %rb6, %rb7}};",
                st_off + 2048
            );
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd7+{st_off}], {{%rb8, %rb9, %rb10, %rb11}};"
            );
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd7+{}], {{%rb12, %rb13, %rb14, %rb15}};",
                st_off + 2048
            );
        }
    };

    emit_gwt_prefetch("P0", 0, out);
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cp.async.commit_group;");
    }
    emit_gwt_commit(0, out);
    let _ = writeln!(out, "    bar.sync 0;");

    let _ = writeln!(out, "L_GWT_LOOP:");
    for (s, cur, nxt) in [(0_u32, 0_u32, 4096_u32), (1, 4096, 0)] {
        let _ = writeln!(out, "    add.u32 %r35, %r35, 32;");
        let _ = writeln!(out, "    setp.lt.u32 %p8, %r35, %r11;");
        let _ = writeln!(out, "    @!%p8 bra L_GWT_COMP_{s};");
        let _ = writeln!(out, "    add.u64 %rd8, %rd8, %rd12;");
        let _ = writeln!(out, "    add.u64 %rd9, %rd9, %rd12;");
        let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd13;");
        let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd13;");
        emit_gwt_prefetch(&format!("S{s}"), nxt, out);
        if target.supports_cp_async() {
            let _ = writeln!(out, "    cp.async.commit_group;");
        }
        let _ = writeln!(out, "L_GWT_COMP_{s}:");
        for ks in 0_u32..2 {
            let k_off = cur + ks * 2048; // 16 rows * 128 B = 2048 B!
            let b_hi = k_off + 1024;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd16+{k_off}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb20, %rb21, %rb22, %rb23}}, [%rd17+{k_off}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb24, %rb25, %rb26, %rb27}}, [%rd18+{k_off}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb28, %rb29, %rb30, %rb31}}, [%rd18+{b_hi}];"
            );
            for (m_sub, a0, a1, a2, a3) in [
                (0_u32, "%rb16", "%rb17", "%rb18", "%rb19"),
                (1, "%rb20", "%rb21", "%rb22", "%rb23"),
            ] {
                for (n_sub, b0, b1) in [
                    (0_u32, "%rb24", "%rb28"),
                    (1, "%rb25", "%rb29"),
                    (2, "%rb26", "%rb30"),
                    (3, "%rb27", "%rb31"),
                ] {
                    let d0 = (m_sub * 4 + n_sub) * 4;
                    emit_mma_k16(
                        target,
                        &format!("%f{d0}"),
                        &format!("%f{}", d0 + 1),
                        &format!("%f{}", d0 + 2),
                        &format!("%f{}", d0 + 3),
                        a0,
                        a1,
                        a2,
                        a3,
                        b0,
                        b1,
                        out,
                    );
                }
            }
        }
        let _ = writeln!(out, "    @!%p8 bra L_GWT_DONE;");
        emit_gwt_commit(nxt, out);
        let _ = writeln!(out, "    bar.sync 0;");
    }
    let _ = writeln!(out, "    bra L_GWT_LOOP;");

    // ---- STORE dW[e, i, j] ----
    let _ = writeln!(out, "L_GWT_DONE:");
    let _ = writeln!(out, "    shr.u32 %r36, %r7, 2;"); // group_id 0..7
    let _ = writeln!(out, "    and.b32 %r37, %r7, 3;"); // t 0..3
    let _ = writeln!(out, "    shl.b32 %r38, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r38, %r4, %r38;");
    let _ = writeln!(out, "    add.u32 %r38, %r38, %r36;"); // base_row (D_in)
    let _ = writeln!(out, "    shl.b32 %r39, %r9, 5;");
    let _ = writeln!(out, "    add.u32 %r39, %r3, %r39;");
    let _ = writeln!(out, "    shl.b32 %r36, %r37, 1;");
    let _ = writeln!(out, "    add.u32 %r39, %r39, %r36;"); // base_col (D_out)

    for m_sub in 0_u32..2 {
        for n_sub in 0_u32..4 {
            let d0 = (m_sub * 4 + n_sub) * 4;
            let col_add = n_sub * 8;
            for half_row in 0_u32..2 {
                let row_add = m_sub * 16 + half_row * 8;
                let fa = d0 + half_row * 2;
                let fb = fa + 1;
                let tag = format!("M{m_sub}_N{n_sub}_H{half_row}");
                let _ = writeln!(out, "    add.u32 %r36, %r38, {row_add};");
                let _ = writeln!(out, "    setp.lt.u32 %p9, %r36, %r0;");
                let _ = writeln!(out, "    @!%p9 bra L_GWTS_{tag};");
                let _ = writeln!(out, "    add.u32 %r37, %r39, {col_add};");
                let _ = writeln!(out, "    setp.lt.u32 %p10, %r37, %r1;");
                let _ = writeln!(out, "    @!%p10 bra L_GWTS_{tag};");
                let _ = writeln!(out, "    add.u32 %r40, %r37, 1;");
                let _ = writeln!(out, "    setp.lt.u32 %p11, %r40, %r1;");
                let _ = writeln!(out, "    mul.lo.u32 %r41, %r36, %r1;");
                let _ = writeln!(out, "    add.u32 %r41, %r41, %r37;");
                let _ = writeln!(out, "    mul.wide.u32 %rd20, %r41, 4;");
                let _ = writeln!(out, "    add.u64 %rd20, %rd3, %rd20;");
                let _ = writeln!(out, "    and.pred %p12, %p2, %p11;");
                let _ = writeln!(out, "    @!%p12 bra L_GWTS_SC_{tag};");
                let _ = writeln!(out, "    st.global.v2.f32 [%rd20], {{%f{fa}, %f{fb}}};");
                let _ = writeln!(out, "    bra L_GWTS_{tag};");
                let _ = writeln!(out, "L_GWTS_SC_{tag}:");
                let _ = writeln!(out, "    st.global.f32 [%rd20], %f{fa};");
                let _ = writeln!(out, "    @%p11 st.global.f32 [%rd20+4], %f{fb};");
                let _ = writeln!(out, "L_GWTS_{tag}:");
            }
        }
    }
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
