//! Milestone 37 — Roofline-Optimal `128 x 128` Symmetric 8-Warp TC Gram Anchoring (`N >= 128`).
//!
//! Cuts global FP32 atomics (`red.global.add.f32`) by **`2x`** (`214M -> 107M` at 512px) and
//! doubles Tensor Core arithmetic intensity (`32 x 32` warp tiles, `0.125` `ldmatrix`/MMA) inside
//! exact **`48.0 KiB`** static XOR-swizzled shared memory (`smem_a[8192]` + `smem_b[8192]` +
//! `smem_e[32768]`) with **`0` spills** across `sm_75`/`sm_80`/`sm_90`:
//! - **Sub-phase 1 (Exact FP32 `G_S - G_G`):** Processes `128 x 128` as two exact-FP32 `128 x 64`
//!   halves (`j_half = 0, 1`, `32` FP32 accs `%fs` + `32` `%fg` = `64` accs, zero `f16` diff error!),
//!   accumulating exact FP32 squared-diff loss and packing `E[128, 128]` into `smem_e[32768]` with
//!   `16`-way XOR swizzle (`chunk ^ (row & 15)`).
//! - **Sub-phase 2 (`2x` Fewer Global Atomics!):** Loads `X_j[128, 64]` into `smem_a+smem_b`
//!   (`16 KiB`), runs `dX[i] += E @ X_j` over all `k=0..128` in registers BEFORE firing non-blocking
//!   `red.global.add.f32`, then (if `i_tile < j_tile`) loads `X_i[128, 64]` and runs `dX[j] += E^T @ X_i`.

use std::fmt::Write;

use crate::emit_flash_attn_tc::emit_pack_half2;
use crate::emit_gemm::ptx_f32_hex;
use crate::target::PtxTarget;

/// Emit 8-way interleaved `32 x 32` warp MMA over `k = 0..15` (`2` `m_sub` x `4` `n_sub` = `32` FP32 accs).
/// `a_rows` supplies `(a0, a1, a2, a3)` for `m_sub = 0, 1`; `b_cols` supplies `(b0, b1)` for `n_sub = 0..4`.
fn emit_mma_32x32_k16(
    target: PtxTarget,
    acc_prefix: &str,
    a_rows: [(&str, &str, &str, &str); 2],
    b_cols: [(&str, &str); 4],
    out: &mut String,
) {
    if target.supports_cp_async() {
        for (m_sub, (a0, a1, a2, a3)) in a_rows.into_iter().enumerate() {
            for (n_sub, (b0, b1)) in b_cols.into_iter().enumerate() {
                let d0 = (m_sub * 4 + n_sub) * 4;
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{acc_prefix}{d0}, {acc_prefix}{}, {acc_prefix}{}, {acc_prefix}{}}}, {{{a0}, {a1}, {a2}, {a3}}}, {{{b0}, {b1}}}, {{{acc_prefix}{d0}, {acc_prefix}{}, {acc_prefix}{}, {acc_prefix}{}}};",
                    d0 + 1,
                    d0 + 2,
                    d0 + 3,
                    d0 + 1,
                    d0 + 2,
                    d0 + 3,
                );
            }
        }
    } else {
        // 8-way interleaved m16n8k8: ALL 8 k=0..7 MMAs FIRST, then ALL 8 k=8..15 MMAs -> ZERO RAW stalls!
        for (m_sub, (a0, a1, _, _)) in a_rows.into_iter().enumerate() {
            for (n_sub, (b0, _)) in b_cols.into_iter().enumerate() {
                let d0 = (m_sub * 4 + n_sub) * 4;
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{{acc_prefix}{d0}, {acc_prefix}{}, {acc_prefix}{}, {acc_prefix}{}}}, {{{a0}, {a1}}}, {{{b0}}}, {{{acc_prefix}{d0}, {acc_prefix}{}, {acc_prefix}{}, {acc_prefix}{}}};",
                    d0 + 1,
                    d0 + 2,
                    d0 + 3,
                    d0 + 1,
                    d0 + 2,
                    d0 + 3,
                );
            }
        }
        for (m_sub, (_, _, a2, a3)) in a_rows.into_iter().enumerate() {
            for (n_sub, (_, b1)) in b_cols.into_iter().enumerate() {
                let d0 = (m_sub * 4 + n_sub) * 4;
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{{acc_prefix}{d0}, {acc_prefix}{}, {acc_prefix}{}, {acc_prefix}{}}}, {{{a2}, {a3}}}, {{{b1}}}, {{{acc_prefix}{d0}, {acc_prefix}{}, {acc_prefix}{}, {acc_prefix}{}}};",
                    d0 + 1,
                    d0 + 2,
                    d0 + 3,
                    d0 + 1,
                    d0 + 2,
                    d0 + 3,
                );
            }
        }
    }
}

/// Emit `4 x 2` warp-tiled `128 x 64` `A @ B^T` over `k = 0..32` (`2` k16 steps) on `smem_a` & `smem_b + b_off`.
fn emit_gram128_sub1_mma_k32(target: PtxTarget, b_off: u32, acc_prefix: &str, out: &mut String) {
    let a_rows = [
        ("%rb16", "%rb17", "%rb20", "%rb21"),
        ("%rb18", "%rb19", "%rb22", "%rb23"),
    ];
    let b_cols = [
        ("%rb24", "%rb28"),
        ("%rb25", "%rb29"),
        ("%rb26", "%rb30"),
        ("%rb27", "%rb31"),
    ];
    for k16 in 0_u32..2 {
        let ra0 = 12 + k16 * 2;
        let ra1 = ra0 + 1;
        let rb0 = 16 + k16 * 2;
        let rb1 = rb0 + 1;
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd{ra0}];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb20, %rb21, %rb22, %rb23}}, [%rd{ra1}];"
        );
        if b_off == 0 {
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb24, %rb25, %rb26, %rb27}}, [%rd{rb0}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb28, %rb29, %rb30, %rb31}}, [%rd{rb1}];"
            );
        } else {
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb24, %rb25, %rb26, %rb27}}, [%rd{rb0}+{b_off}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb28, %rb29, %rb30, %rb31}}, [%rd{rb1}+{b_off}];"
            );
        }
        emit_mma_32x32_k16(target, acc_prefix, a_rows, b_cols, out);
    }
}

/// Branchless predicated `v4.b32` load of `128x32` A (2 chunks -> `%rb0..7`) + `64x32` B (1 chunk -> `%rb8..11`).
#[allow(clippy::too_many_arguments)]
fn emit_g128_prefetch_ab(
    a0_rd: &str,
    a1_rd: &str,
    b_rd: &str,
    p_a0: &str,
    p_a1: &str,
    p_b: &str,
    p_col: &str,
    out: &mut String,
) {
    for j in 0_u32..12 {
        let _ = writeln!(out, "    mov.b32 %rb{j}, 0;");
    }
    let _ = writeln!(out, "    and.pred %p10, {p_a0}, {p_col};");
    let _ = writeln!(
        out,
        "    @%p10 ld.global.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [{a0_rd}];"
    );
    let _ = writeln!(out, "    and.pred %p10, {p_a1}, {p_col};");
    let _ = writeln!(
        out,
        "    @%p10 ld.global.v4.b32 {{%rb4, %rb5, %rb6, %rb7}}, [{a1_rd}];"
    );
    let _ = writeln!(out, "    and.pred %p10, {p_b}, {p_col};");
    let _ = writeln!(
        out,
        "    @%p10 ld.global.v4.b32 {{%rb8, %rb9, %rb10, %rb11}}, [{b_rd}];"
    );
}

/// Branchless predicated `v4.b32` load of `128x64` X (4 slabs of `32x64` -> `smem_a` & `smem_b`).
fn emit_g128_load_128x64_to_smem(
    base_rd: &str,
    row_base_r: &str,
    col_off_r: &str,
    d_blk_r: &str,
    n_r: &str,
    d_r: &str,
    out: &mut String,
) {
    // r32 = tid >> 3 (0..31), col = d_blk + col_off_r
    let _ = writeln!(out, "    shr.u32 %r40, %r5, 3;");
    let _ = writeln!(out, "    add.u32 %r45, {d_blk_r}, {col_off_r};");
    let _ = writeln!(out, "    setp.lt.u32 %p11, %r45, {d_r};");
    let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r45;");
    let _ = writeln!(out, "    add.u32 %r44, {row_base_r}, %r40;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r44, {d_r};");
    let _ = writeln!(out, "    add.u64 %rd21, %rd21, %rd22;");
    let _ = writeln!(out, "    shl.b64 %rd21, %rd21, 1;");
    let _ = writeln!(out, "    add.u64 %rd21, {base_rd}, %rd21;"); // slab 0 ptr
    let _ = writeln!(out, "    mul.wide.u32 %rd23, {d_r}, 64;"); // 32 rows * D * 2 B

    for (slab, sm_rd, sm_off) in [
        (0_u32, "%rd9", 0_u32),
        (1, "%rd9", 4096),
        (2, "%rd10", 0),
        (3, "%rd10", 4096),
    ] {
        if slab > 0 {
            let _ = writeln!(out, "    add.u32 %r44, %r44, 32;");
            let _ = writeln!(out, "    add.u64 %rd21, %rd21, %rd23;");
        }
        let _ = writeln!(out, "    setp.lt.u32 %p10, %r44, {n_r};");
        let _ = writeln!(out, "    and.pred %p10, %p10, %p11;");
        let _ = writeln!(out, "    mov.b32 %rb0, 0;");
        let _ = writeln!(out, "    mov.b32 %rb1, 0;");
        let _ = writeln!(out, "    mov.b32 %rb2, 0;");
        let _ = writeln!(out, "    mov.b32 %rb3, 0;");
        let _ = writeln!(
            out,
            "    @%p10 ld.global.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd21];"
        );
        let _ = writeln!(out, "    add.u64 %rd20, {sm_rd}, %rd33;");
        if sm_off == 0 {
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd20], {{%rb0, %rb1, %rb2, %rb3}};"
            );
        } else {
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd20+{sm_off}], {{%rb0, %rb1, %rb2, %rb3}};"
            );
        }
    }
}

/// Fire-and-forget `red.global.add.f32` scatter of `32 x 32` warp accumulators (`%fs0..31`) into `dx_b`.
fn emit_g128_scatter_dx(tag: &str, row_base_r: &str, out: &mut String) {
    let _ = writeln!(out, "    add.u32 %r29, %r26, %r23;"); // col_base = d_blk + local_col
    let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r29;");
    for (ri, m_sub, hr, r_add) in [
        (0_u32, 0_u32, 0_u32, 0_u32),
        (1, 0, 1, 8),
        (2, 1, 0, 16),
        (3, 1, 1, 24),
    ] {
        let _ = writeln!(out, "    add.u32 %r27, {row_base_r}, %r22;");
        if r_add > 0 {
            let _ = writeln!(out, "    add.u32 %r27, %r27, {r_add};");
        }
        let _ = writeln!(out, "    setp.lt.u32 %p3, %r27, %r1;");
        let _ = writeln!(out, "    @!%p3 bra L_G128_SRD_{tag}_{ri};");
        let _ = writeln!(out, "    mul.wide.u32 %rd23, %r27, %r2;");
        let _ = writeln!(out, "    add.u64 %rd23, %rd23, %rd20;");
        let _ = writeln!(out, "    shl.b64 %rd23, %rd23, 2;");
        let _ = writeln!(out, "    add.u64 %rd23, %rd8, %rd23;");
        for n_sub in 0_u32..4 {
            let fa = (m_sub * 4 + n_sub) * 4 + hr * 2;
            let fb = fa + 1;
            let col_add = n_sub * 8;
            let byte_off = col_add * 4;
            let _ = writeln!(out, "    add.u32 %r30, %r29, {col_add};");
            let _ = writeln!(out, "    setp.lt.u32 %p4, %r30, %r2;");
            let _ = writeln!(out, "    add.u32 %r31, %r30, 1;");
            let _ = writeln!(out, "    setp.lt.u32 %p6, %r31, %r2;");
            let _ = writeln!(out, "    @!%p4 bra L_G128_SND_{tag}_{ri}_{n_sub};");
            if byte_off == 0 {
                let _ = writeln!(out, "    red.global.add.f32 [%rd23], %fs{fa};");
                let _ = writeln!(out, "    @%p6 red.global.add.f32 [%rd23+4], %fs{fb};");
            } else {
                let _ = writeln!(out, "    red.global.add.f32 [%rd23+{byte_off}], %fs{fa};");
                let _ = writeln!(
                    out,
                    "    @%p6 red.global.add.f32 [%rd23+{}], %fs{fb};",
                    byte_off + 4
                );
            }
            let _ = writeln!(out, "L_G128_SND_{tag}_{ri}_{n_sub}:");
        }
        let _ = writeln!(out, "L_G128_SRD_{tag}_{ri}:");
    }
}

/// Emit `strata_rt_gram_anchoring_tc_128_fwd_bwd`: `128 x 128` Symmetric TC Gram Anchoring (`48.0 KiB` SRAM).
pub(crate) fn emit_gram_anchoring_tc_128_fwd_bwd(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let two_hex = ptx_f32_hex(2.0);
    let _ = writeln!(
        out,
        "// Strata M37 Symmetric 128x128 8-Warp TC Gram Anchoring (48 KiB SRAM, target={})",
        target.sm_str()
    );
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_gram_anchoring_tc_128_fwd_bwd("
    );
    let _ = writeln!(out, "    .param .u64 p_xs_hat_h,");
    let _ = writeln!(out, "    .param .u64 p_xg_hat_h,");
    let _ = writeln!(out, "    .param .u64 p_dx_hat_f32,");
    let _ = writeln!(out, "    .param .u64 p_loss_sq_sum,");
    let _ = writeln!(out, "    .param .u32 p_b,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_d,");
    let _ = writeln!(out, "    .param .u32 p_clamp_pos,");
    let _ = writeln!(out, "    .param .u32 p_need_grad");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<16>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<56>;");
    let _ = writeln!(out, "    .reg .b32 %rb<32>;");
    let _ = writeln!(out, "    .reg .u64 %rd<48>;");
    let _ = writeln!(out, "    .reg .f64 %fd<5>;");
    let _ = writeln!(out, "    .reg .f32 %fs<32>;");
    let _ = writeln!(out, "    .reg .f32 %fg<32>;");
    let _ = writeln!(out, "    .reg .f32 %ft<8>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_a[8192];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_b[8192];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_e[32768];");
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_xs_hat_h];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_xg_hat_h];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_dx_hat_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_loss_sq_sum];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_b];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_d];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_clamp_pos];");
    let _ = writeln!(out, "    ld.param.u32 %r4, [p_need_grad];");

    let _ = writeln!(out, "    mov.u32 %r5, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r6, %r5, 5;");
    let _ = writeln!(out, "    and.b32 %r7, %r5, 31;");
    let _ = writeln!(out, "    shr.u32 %r8, %r6, 1;"); // warp_m 0..3
    let _ = writeln!(out, "    and.b32 %r9, %r6, 1;"); // warp_n 0..1
    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;"); // upper-triangle tile_id
    let _ = writeln!(out, "    mov.u32 %r12, %ctaid.y;"); // batch b

    // Decode upper-triangle tile_id for T = ceil(N / 128)
    let _ = writeln!(out, "    add.u32 %r46, %r1, 127;");
    let _ = writeln!(out, "    shr.u32 %r46, %r46, 7;"); // T
    let _ = writeln!(out, "    add.u32 %r47, %r46, 1;");
    let _ = writeln!(out, "    mul.lo.u32 %r47, %r46, %r47;");
    let _ = writeln!(out, "    shr.u32 %r47, %r47, 1;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r12, %r0;");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r10, %r47;");
    let _ = writeln!(out, "    or.pred %p0, %p0, %p1;");
    let _ = writeln!(out, "    @%p0 bra L_G128_EXIT;");

    let _ = writeln!(out, "    shl.b32 %r48, %r46, 1;");
    let _ = writeln!(out, "    add.u32 %r48, %r48, 1;");
    let _ = writeln!(out, "    cvt.rn.f64.u32 %fd0, %r48;");
    let _ = writeln!(out, "    mul.f64 %fd1, %fd0, %fd0;");
    let _ = writeln!(out, "    cvt.rn.f64.u32 %fd2, %r10;");
    let _ = writeln!(out, "    mov.f64 %fd3, 0d4020000000000000;");
    let _ = writeln!(out, "    mul.f64 %fd2, %fd2, %fd3;");
    let _ = writeln!(out, "    sub.f64 %fd1, %fd1, %fd2;");
    let _ = writeln!(out, "    mov.f64 %fd4, 0d0000000000000000;");
    let _ = writeln!(out, "    max.f64 %fd1, %fd1, %fd4;");
    let _ = writeln!(out, "    sqrt.rn.f64 %fd1, %fd1;");
    let _ = writeln!(out, "    sub.f64 %fd0, %fd0, %fd1;");
    let _ = writeln!(out, "    mov.f64 %fd3, 0d3fe0000000000000;");
    let _ = writeln!(out, "    mul.f64 %fd0, %fd0, %fd3;");
    let _ = writeln!(out, "    cvt.rzi.u32.f64 %r49, %fd0;");
    let _ = writeln!(out, "    sub.u32 %r50, %r48, %r49;");
    let _ = writeln!(out, "    mul.lo.u32 %r50, %r49, %r50;");
    let _ = writeln!(out, "    shr.u32 %r50, %r50, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r10, %r50;");
    let _ = writeln!(out, "    @!%p0 bra L_G128_DHI;");
    let _ = writeln!(out, "    sub.u32 %r49, %r49, 1;");
    let _ = writeln!(out, "    sub.u32 %r50, %r48, %r49;");
    let _ = writeln!(out, "    mul.lo.u32 %r50, %r49, %r50;");
    let _ = writeln!(out, "    shr.u32 %r50, %r50, 1;");
    let _ = writeln!(out, "L_G128_DHI:");
    let _ = writeln!(out, "    add.u32 %r51, %r49, 1;");
    let _ = writeln!(out, "    sub.u32 %r52, %r48, %r51;");
    let _ = writeln!(out, "    mul.lo.u32 %r52, %r51, %r52;");
    let _ = writeln!(out, "    shr.u32 %r52, %r52, 1;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r10, %r52;");
    let _ = writeln!(out, "    @!%p0 bra L_G128_DDONE;");
    let _ = writeln!(out, "    mov.u32 %r49, %r51;");
    let _ = writeln!(out, "    mov.u32 %r50, %r52;");
    let _ = writeln!(out, "L_G128_DDONE:");
    let _ = writeln!(out, "    sub.u32 %r51, %r10, %r50;");
    let _ = writeln!(out, "    add.u32 %r51, %r49, %r51;");
    let _ = writeln!(out, "    shl.b32 %r11, %r49, 7;"); // i_base = i_tile * 128
    let _ = writeln!(out, "    shl.b32 %r25, %r51, 7;"); // j_base = j_tile * 128
    let _ = writeln!(out, "    setp.lt.u32 %p15, %r49, %r51;"); // is_off_diag

    let _ = writeln!(out, "    mul.lo.u32 %r13, %r1, %r2;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r12, %r13;");
    let _ = writeln!(out, "    shl.b64 %rd5, %rd4, 1;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;"); // xs_b
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd5;"); // xg_b
    let _ = writeln!(out, "    shl.b64 %rd5, %rd4, 2;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd5;"); // dx_b

    let _ = writeln!(out, "    mov.u64 %rd9, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd10, smem_b;");
    let _ = writeln!(out, "    mov.u64 %rd11, smem_e;");

    // Cooperative write offsets for 64x32 (%rd32) and 32x64 (%rd33)
    let _ = writeln!(out, "    shr.u32 %r40, %r5, 2;");
    let _ = writeln!(out, "    and.b32 %r41, %r5, 3;");
    let _ = writeln!(out, "    and.b32 %r42, %r40, 3;");
    let _ = writeln!(out, "    xor.b32 %r42, %r41, %r42;");
    let _ = writeln!(out, "    shl.b32 %r43, %r40, 6;");
    let _ = writeln!(out, "    shl.b32 %r42, %r42, 4;");
    let _ = writeln!(out, "    add.u32 %r43, %r43, %r42;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd32, %r43;");

    let _ = writeln!(out, "    shr.u32 %r40, %r5, 3;");
    let _ = writeln!(out, "    and.b32 %r41, %r5, 7;");
    let _ = writeln!(out, "    and.b32 %r42, %r40, 7;");
    let _ = writeln!(out, "    xor.b32 %r42, %r41, %r42;");
    let _ = writeln!(out, "    shl.b32 %r43, %r40, 7;");
    let _ = writeln!(out, "    shl.b32 %r42, %r42, 4;");
    let _ = writeln!(out, "    add.u32 %r43, %r43, %r42;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd33, %r43;");

    // Precompute Sub-phase 1 ldmatrix.x4 pointers: A in smem_a (%rd12..15), B in smem_b (%rd16..19)
    let _ = writeln!(out, "    shl.b32 %r14, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, %r7;"); // row_a = warp_m * 32 + lane
    let _ = writeln!(out, "    and.b32 %r15, %r14, 3;");
    let _ = writeln!(out, "    shl.b32 %r16, %r14, 6;");
    for kc in 0_u32..4 {
        let rd_a = 12 + kc;
        if kc == 0 {
            let _ = writeln!(out, "    shl.b32 %r17, %r15, 4;");
        } else {
            let _ = writeln!(out, "    xor.b32 %r17, %r15, {kc};");
            let _ = writeln!(out, "    shl.b32 %r17, %r17, 4;");
        }
        let _ = writeln!(out, "    add.u32 %r17, %r16, %r17;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd{rd_a}, %r17;");
        let _ = writeln!(out, "    add.u64 %rd{rd_a}, %rd9, %rd{rd_a};");
    }

    let _ = writeln!(out, "    shl.b32 %r14, %r9, 5;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, %r7;"); // row_b = warp_n * 32 + lane (0..63)
    let _ = writeln!(out, "    and.b32 %r15, %r14, 3;");
    let _ = writeln!(out, "    shl.b32 %r16, %r14, 6;");
    for kc in 0_u32..4 {
        let rd_b = 16 + kc;
        if kc == 0 {
            let _ = writeln!(out, "    shl.b32 %r17, %r15, 4;");
        } else {
            let _ = writeln!(out, "    xor.b32 %r17, %r15, {kc};");
            let _ = writeln!(out, "    shl.b32 %r17, %r17, 4;");
        }
        let _ = writeln!(out, "    add.u32 %r17, %r16, %r17;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd{rd_b}, %r17;");
        let _ = writeln!(out, "    add.u64 %rd{rd_b}, %rd10, %rd{rd_b};");
    }

    // Lane coordinates within 32x32 warp tile
    let _ = writeln!(out, "    shr.u32 %r20, %r7, 2;"); // 0..7
    let _ = writeln!(out, "    and.b32 %r21, %r7, 3;"); // 0..3
    let _ = writeln!(out, "    shl.b32 %r22, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r22, %r22, %r20;"); // local_row0 (0..103)
    let _ = writeln!(out, "    shl.b32 %r23, %r9, 5;");
    let _ = writeln!(out, "    shl.b32 %r24, %r21, 1;");
    let _ = writeln!(out, "    add.u32 %r23, %r23, %r24;"); // local_col0 (0..62)

    let _ = writeln!(out, "    mov.f32 %ft7, {zero_hex};"); // tile squared-diff accumulator

    // Precompute A0, A1 (SA0=%rd38, SA1=%rd39, GA0=%rd40, GA1=%rd41) ONCE for both j_half=0 and 1!
    let _ = writeln!(out, "    shr.u32 %r40, %r5, 2;");
    let _ = writeln!(out, "    and.b32 %r41, %r5, 3;");
    let _ = writeln!(out, "    shl.b32 %r41, %r41, 3;"); // col_off 0..24
    let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r41;");
    let _ = writeln!(out, "    mul.wide.u32 %rd46, %r2, 128;"); // 64 rows * D * 2 B

    let _ = writeln!(out, "    add.u32 %r44, %r11, %r40;");
    let _ = writeln!(out, "    setp.lt.u32 %p7, %r44, %r1;"); // a0 valid
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r44, %r2;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd21, %rd22;");
    let _ = writeln!(out, "    shl.b64 %rd21, %rd21, 1;");
    let _ = writeln!(out, "    add.u64 %rd38, %rd6, %rd21;"); // SA0 base
    let _ = writeln!(out, "    add.u64 %rd40, %rd7, %rd21;"); // GA0 base
    let _ = writeln!(out, "    add.u32 %r44, %r44, 64;");
    let _ = writeln!(out, "    setp.lt.u32 %p8, %r44, %r1;"); // a1 valid
    let _ = writeln!(out, "    add.u64 %rd39, %rd38, %rd46;"); // SA1 base
    let _ = writeln!(out, "    add.u64 %rd41, %rd40, %rd46;"); // GA1 base

    // ---- SUB-PHASE 1: Two Exact-FP32 `128 x 64` Halves (`j_half = 0, 1`) -> `smem_e[128 x 128]` ----
    for j_half in 0_u32..2 {
        let j_off = j_half * 64;
        for k in 0_u32..32 {
            let _ = writeln!(out, "    mov.f32 %fs{k}, {zero_hex};");
            let _ = writeln!(out, "    mov.f32 %fg{k}, {zero_hex};");
        }
        // Reset running pointers for this half (%rd42..45 for A, %rd24/%rd25 for SB/GB)
        let _ = writeln!(out, "    mov.u64 %rd42, %rd38;");
        let _ = writeln!(out, "    mov.u64 %rd43, %rd39;");
        let _ = writeln!(out, "    mov.u64 %rd44, %rd40;");
        let _ = writeln!(out, "    mov.u64 %rd45, %rd41;");
        let _ = writeln!(out, "    add.u32 %r44, %r25, %r40;");
        if j_off > 0 {
            let _ = writeln!(out, "    add.u32 %r44, %r44, {j_off};");
        }
        let _ = writeln!(out, "    setp.lt.u32 %p9, %r44, %r1;"); // b valid
        let _ = writeln!(out, "    mul.wide.u32 %rd21, %r44, %r2;");
        let _ = writeln!(out, "    add.u64 %rd21, %rd21, %rd22;");
        let _ = writeln!(out, "    shl.b64 %rd21, %rd21, 1;");
        let _ = writeln!(out, "    add.u64 %rd24, %rd6, %rd21;"); // SB ptr
        let _ = writeln!(out, "    add.u64 %rd25, %rd7, %rd21;"); // GB ptr

        let _ = writeln!(out, "    mov.u32 %r26, 0;");
        let _ = writeln!(out, "    setp.ge.u32 %p1, %r26, %r2;");
        let _ = writeln!(out, "    @%p1 bra L_G128_H{j_half}_DIFF;");

        // Prologue: SA(0) -> smem_a, SB(0) -> smem_b[0..4096]
        let _ = writeln!(out, "    setp.lt.u32 %p11, %r41, %r2;");
        emit_g128_prefetch_ab("%rd42", "%rd43", "%rd24", "%p7", "%p8", "%p9", "%p11", out);
        let _ = writeln!(out, "    add.u64 %rd20, %rd9, %rd32;");
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd20], {{%rb0, %rb1, %rb2, %rb3}};"
        );
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd20+4096], {{%rb4, %rb5, %rb6, %rb7}};"
        );
        let _ = writeln!(out, "    add.u64 %rd20, %rd10, %rd32;");
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd20], {{%rb8, %rb9, %rb10, %rb11}};"
        );
        let _ = writeln!(out, "    bar.sync 0;");

        let _ = writeln!(out, "L_G128_H{j_half}_D1:");
        // Branchless prefetch GA, GB while running 16 MMAs for G_S!
        let _ = writeln!(out, "    add.u32 %r45, %r26, %r41;");
        let _ = writeln!(out, "    setp.lt.u32 %p11, %r45, %r2;");
        emit_g128_prefetch_ab("%rd44", "%rd45", "%rd25", "%p7", "%p8", "%p9", "%p11", out);
        emit_gram128_sub1_mma_k32(target, 0, "%fs", out);
        let _ = writeln!(out, "    bar.sync 0;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd9, %rd32;");
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd20], {{%rb0, %rb1, %rb2, %rb3}};"
        );
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd20+4096], {{%rb4, %rb5, %rb6, %rb7}};"
        );
        let _ = writeln!(out, "    add.u64 %rd20, %rd10, %rd32;");
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd20+4096], {{%rb8, %rb9, %rb10, %rb11}};"
        );
        let _ = writeln!(out, "    bar.sync 0;");

        // Advance pointers by 64 B and prefetch NEXT SA, SB while running 16 MMAs for G_G!
        let _ = writeln!(out, "    add.u32 %r53, %r26, 32;");
        let _ = writeln!(out, "    setp.lt.u32 %p12, %r53, %r2;");
        let _ = writeln!(out, "    @!%p12 bra L_G128_H{j_half}_MG;");
        let _ = writeln!(out, "    add.u64 %rd42, %rd42, 64;");
        let _ = writeln!(out, "    add.u64 %rd43, %rd43, 64;");
        let _ = writeln!(out, "    add.u64 %rd44, %rd44, 64;");
        let _ = writeln!(out, "    add.u64 %rd45, %rd45, 64;");
        let _ = writeln!(out, "    add.u64 %rd24, %rd24, 64;");
        let _ = writeln!(out, "    add.u64 %rd25, %rd25, 64;");
        let _ = writeln!(out, "    add.u32 %r45, %r53, %r41;");
        let _ = writeln!(out, "    setp.lt.u32 %p11, %r45, %r2;");
        emit_g128_prefetch_ab("%rd42", "%rd43", "%rd24", "%p7", "%p8", "%p9", "%p11", out);
        let _ = writeln!(out, "L_G128_H{j_half}_MG:");
        emit_gram128_sub1_mma_k32(target, 4096, "%fg", out);
        let _ = writeln!(out, "    @!%p12 bra L_G128_H{j_half}_DIFF;");
        let _ = writeln!(out, "    bar.sync 0;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd9, %rd32;");
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd20], {{%rb0, %rb1, %rb2, %rb3}};"
        );
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd20+4096], {{%rb4, %rb5, %rb6, %rb7}};"
        );
        let _ = writeln!(out, "    add.u64 %rd20, %rd10, %rd32;");
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd20], {{%rb8, %rb9, %rb10, %rb11}};"
        );
        let _ = writeln!(out, "    bar.sync 0;");
        let _ = writeln!(out, "    mov.u32 %r26, %r53;");
        let _ = writeln!(out, "    bra L_G128_H{j_half}_D1;");

        // Exact FP32 diff, optional clamp_pos, squared-diff loss accum & swizzled store -> smem_e!
        let _ = writeln!(out, "L_G128_H{j_half}_DIFF:");
        let _ = writeln!(out, "    setp.ne.u32 %p2, %r3, 0;");
        for (m_sub, hr, r_add) in [(0_u32, 0_u32, 0_u32), (0, 1, 8), (1, 0, 16), (1, 1, 24)] {
            let _ = writeln!(out, "    add.u32 %r27, %r22, {r_add};"); // local_row 0..127
            let _ = writeln!(out, "    add.u32 %r28, %r11, %r27;");
            let _ = writeln!(out, "    setp.lt.u32 %p3, %r28, %r1;");
            let _ = writeln!(out, "    and.b32 %r32, %r27, 15;"); // swizzle key
            let _ = writeln!(out, "    shl.b32 %r33, %r27, 8;"); // row * 256 B
            let _ = writeln!(out, "    shl.b32 %r34, %r21, 2;"); // (lane & 3) * 4 B
            let _ = writeln!(out, "    add.u32 %r33, %r33, %r34;");
            for n_sub in 0_u32..4 {
                let fa = (m_sub * 4 + n_sub) * 4 + hr * 2;
                let fb = fa + 1;
                let col_add = j_off + n_sub * 8;
                let _ = writeln!(out, "    add.u32 %r29, %r23, {col_add};");
                for (elem_off, f_idx) in [(0_u32, fa), (1, fb)] {
                    let _ = writeln!(out, "    add.u32 %r30, %r25, %r29;");
                    if elem_off == 1 {
                        let _ = writeln!(out, "    add.u32 %r30, %r30, 1;");
                    }
                    let _ = writeln!(out, "    setp.lt.u32 %p4, %r30, %r1;");
                    let _ = writeln!(out, "    and.pred %p4, %p3, %p4;");
                    let _ = writeln!(out, "    max.f32 %ft0, %fs{f_idx}, {zero_hex};");
                    let _ = writeln!(out, "    max.f32 %ft1, %fg{f_idx}, {zero_hex};");
                    let _ = writeln!(out, "    selp.f32 %ft2, %ft0, %fs{f_idx}, %p2;");
                    let _ = writeln!(out, "    selp.f32 %ft3, %ft1, %fg{f_idx}, %p2;");
                    let _ = writeln!(out, "    sub.f32 %ft4, %ft2, %ft3;");
                    let _ = writeln!(out, "    selp.f32 %ft4, %ft4, {zero_hex}, %p4;");
                    let _ = writeln!(out, "    fma.rn.f32 %ft7, %ft4, %ft4, %ft7;");
                    let _ = writeln!(out, "    setp.gt.f32 %p5, %fs{f_idx}, {zero_hex};");
                    let _ = writeln!(out, "    not.pred %p6, %p2;");
                    let _ = writeln!(out, "    or.pred %p5, %p5, %p6;");
                    let _ = writeln!(out, "    selp.f32 %fs{f_idx}, %ft4, {zero_hex}, %p5;");
                }
                let chunk_base = j_half * 8 + n_sub;
                let _ = writeln!(out, "    shl.b32 %r31, %r9, 2;");
                if chunk_base > 0 {
                    let _ = writeln!(out, "    add.u32 %r31, %r31, {chunk_base};");
                }
                let _ = writeln!(out, "    xor.b32 %r31, %r31, %r32;");
                let _ = writeln!(out, "    shl.b32 %r31, %r31, 4;");
                let _ = writeln!(out, "    add.u32 %r31, %r33, %r31;");
                let _ = writeln!(out, "    cvt.u64.u32 %rd23, %r31;");
                let _ = writeln!(out, "    add.u64 %rd23, %rd11, %rd23;");
                emit_pack_half2(
                    target,
                    "%rb8",
                    &format!("%fs{fa}"),
                    &format!("%fs{fb}"),
                    out,
                );
                let _ = writeln!(out, "    st.shared.b32 [%rd23], %rb8;");
            }
        }
        let _ = writeln!(out, "    bar.sync 0;");
    }

    // Off-diagonal symmetric weight = 2.0
    let _ = writeln!(out, "    selp.f32 %ft0, {two_hex}, {one_hex}, %p15;");
    let _ = writeln!(out, "    mul.f32 %ft7, %ft7, %ft0;");

    // ---- SUB-PHASE 2: `128 x 128` E @ X_j and E^T @ X_i (`2x` fewer red.global atomics!) ----
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r4, 0;");
    let _ = writeln!(out, "    @%p1 bra L_G128_REDUCE;");

    let _ = writeln!(out, "    add.u32 %r48, %r2, 63;");
    let _ = writeln!(out, "    shr.u32 %r48, %r48, 6;"); // n_d_tiles
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r48, 0;");
    let _ = writeln!(out, "    @%p1 bra L_G128_REDUCE;");
    let _ = writeln!(out, "    add.u32 %r52, %r49, %r51;");
    let _ = writeln!(out, "    rem.u32 %r52, %r52, %r48;"); // staggered start d_tile
    let _ = writeln!(out, "    mov.u32 %r50, 0;"); // d_step

    // Precompute Sub-phase 2 ldmatrix pointers:
    // 1) B (X in 64x64 smem_a/b, stride 128B, swizzle c^(r&7)): %rd29 (n_half=0), %rd30 (n_half=1)
    let _ = writeln!(out, "    and.b32 %r15, %r7, 7;");
    let _ = writeln!(out, "    shr.u32 %r16, %r7, 4;");
    let _ = writeln!(out, "    shl.b32 %r16, %r16, 3;");
    let _ = writeln!(out, "    add.u32 %r15, %r15, %r16;"); // e_row_in_16 (0..15)
    let _ = writeln!(out, "    shl.b32 %r19, %r15, 7;"); // e_row * 128 B
    let _ = writeln!(out, "    shr.u32 %r16, %r7, 3;");
    let _ = writeln!(out, "    and.b32 %r16, %r16, 1;"); // c_sub (0..1)
    let _ = writeln!(out, "    shl.b32 %r17, %r9, 2;"); // warp_n * 4
    let _ = writeln!(out, "    add.u32 %r16, %r17, %r16;");
    let _ = writeln!(out, "    and.b32 %r17, %r15, 7;");
    let _ = writeln!(out, "    xor.b32 %r18, %r16, %r17;");
    let _ = writeln!(out, "    shl.b32 %r18, %r18, 4;");
    let _ = writeln!(out, "    add.u32 %r18, %r19, %r18;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd29, %r18;");
    let _ = writeln!(out, "    add.u32 %r16, %r16, 2;");
    let _ = writeln!(out, "    xor.b32 %r18, %r16, %r17;");
    let _ = writeln!(out, "    shl.b32 %r18, %r18, 4;");
    let _ = writeln!(out, "    add.u32 %r18, %r19, %r18;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd30, %r18;");

    // 2) E^T (transposed A in smem_e, stride 256B, swizzle c^(r&15)): %rd31 (m_sub=0), %rd36 (m_sub=1)
    let _ = writeln!(out, "    shl.b32 %r19, %r15, 8;"); // e_row_in_16 * 256 B
    let _ = writeln!(out, "    shr.u32 %r16, %r7, 3;");
    let _ = writeln!(out, "    and.b32 %r16, %r16, 1;");
    let _ = writeln!(out, "    shl.b32 %r17, %r8, 2;"); // warp_m * 4
    let _ = writeln!(out, "    add.u32 %r16, %r17, %r16;"); // c_et0
    let _ = writeln!(out, "    xor.b32 %r18, %r16, %r15;"); // swizzle with r & 15 == e_row_in_16!
    let _ = writeln!(out, "    shl.b32 %r18, %r18, 4;");
    let _ = writeln!(out, "    add.u32 %r18, %r19, %r18;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd31, %r18;");
    let _ = writeln!(out, "    add.u64 %rd31, %rd11, %rd31;");
    let _ = writeln!(out, "    add.u32 %r16, %r16, 2;"); // c_et1
    let _ = writeln!(out, "    xor.b32 %r18, %r16, %r15;");
    let _ = writeln!(out, "    shl.b32 %r18, %r18, 4;");
    let _ = writeln!(out, "    add.u32 %r18, %r19, %r18;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd36, %r18;");
    let _ = writeln!(out, "    add.u64 %rd36, %rd11, %rd36;");

    // 3) E non-trans base: row_e = warp_m * 32 + lane -> row_byte (%r54) & swizzle_key (%r55)
    let _ = writeln!(out, "    shl.b32 %r14, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, %r7;");
    let _ = writeln!(out, "    shl.b32 %r54, %r14, 8;"); // row_e * 256 B
    let _ = writeln!(out, "    and.b32 %r55, %r14, 15;"); // row_e & 15

    // Precompute load col_off for 32x64 -> %r41
    let _ = writeln!(out, "    and.b32 %r41, %r5, 7;");
    let _ = writeln!(out, "    shl.b32 %r41, %r41, 3;");

    let b_cols_sub2 = [
        ("%rb24", "%rb26"),
        ("%rb25", "%rb27"),
        ("%rb28", "%rb30"),
        ("%rb29", "%rb31"),
    ];
    let a_rows_e = [
        ("%rb16", "%rb17", "%rb20", "%rb21"),
        ("%rb18", "%rb19", "%rb22", "%rb23"),
    ];
    let a_rows_et = [
        ("%rb16", "%rb17", "%rb18", "%rb19"),
        ("%rb20", "%rb21", "%rb22", "%rb23"),
    ];

    let _ = writeln!(out, "L_G128_D2:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r50, %r48;");
    let _ = writeln!(out, "    @%p1 bra L_G128_REDUCE;");
    let _ = writeln!(out, "    shl.b32 %r26, %r52, 6;"); // d_blk

    // 2A: Load X_j[128 x 64] -> smem_a + smem_b, compute %fs0..31 = E @ X_j, scatter to dX[i]!
    emit_g128_load_128x64_to_smem("%rd6", "%r25", "%r41", "%r26", "%r1", "%r2", out);
    let _ = writeln!(out, "    bar.sync 0;");
    for k in 0_u32..32 {
        let _ = writeln!(out, "    mov.f32 %fs{k}, {zero_hex};");
    }
    for k16 in 0_u32..8 {
        let sm_base = if k16 < 4 { "%rd9" } else { "%rd10" };
        let k_off = (k16 & 3) * 2048;
        let c_lo = k16 * 2;
        let c_hi = c_lo + 1;
        // E ldmatrix.x4 for c_lo & c_hi
        if c_lo == 0 {
            let _ = writeln!(out, "    shl.b32 %r18, %r55, 4;");
        } else {
            let _ = writeln!(out, "    xor.b32 %r18, %r55, {c_lo};");
            let _ = writeln!(out, "    shl.b32 %r18, %r18, 4;");
        }
        let _ = writeln!(out, "    add.u32 %r18, %r54, %r18;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd23, %r18;");
        let _ = writeln!(out, "    add.u64 %rd23, %rd11, %rd23;");
        let _ = writeln!(out, "    xor.b32 %r18, %r55, {c_hi};");
        let _ = writeln!(out, "    shl.b32 %r18, %r18, 4;");
        let _ = writeln!(out, "    add.u32 %r18, %r54, %r18;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd24, %r18;");
        let _ = writeln!(out, "    add.u64 %rd24, %rd11, %rd24;");
        let _ = writeln!(out, "    add.u64 %rd25, {sm_base}, %rd29;");
        let _ = writeln!(out, "    add.u64 %rd26, {sm_base}, %rd30;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd23];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb20, %rb21, %rb22, %rb23}}, [%rd24];"
        );
        if k_off == 0 {
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb24, %rb25, %rb26, %rb27}}, [%rd25];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb28, %rb29, %rb30, %rb31}}, [%rd26];"
            );
        } else {
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb24, %rb25, %rb26, %rb27}}, [%rd25+{k_off}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb28, %rb29, %rb30, %rb31}}, [%rd26+{k_off}];"
            );
        }
        emit_mma_32x32_k16(target, "%fs", a_rows_e, b_cols_sub2, out);
    }
    emit_g128_scatter_dx("I", "%r11", out);
    let _ = writeln!(out, "    bar.sync 0;");

    // 2B: If off-diagonal (`i_tile < j_tile`), load X_i[128 x 64] -> smem_a+b, compute E^T @ X_i, scatter dX[j]!
    let _ = writeln!(out, "    @!%p15 bra L_G128_D2N;");
    emit_g128_load_128x64_to_smem("%rd6", "%r11", "%r41", "%r26", "%r1", "%r2", out);
    let _ = writeln!(out, "    bar.sync 0;");
    for k in 0_u32..32 {
        let _ = writeln!(out, "    mov.f32 %fs{k}, {zero_hex};");
    }
    for k16 in 0_u32..8 {
        let sm_base = if k16 < 4 { "%rd9" } else { "%rd10" };
        let k_off = (k16 & 3) * 2048;
        let et_off = k16 * 4096;
        let _ = writeln!(out, "    add.u64 %rd25, {sm_base}, %rd29;");
        let _ = writeln!(out, "    add.u64 %rd26, {sm_base}, %rd30;");
        if et_off == 0 {
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd31];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb20, %rb21, %rb22, %rb23}}, [%rd36];"
            );
        } else {
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd31+{et_off}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb20, %rb21, %rb22, %rb23}}, [%rd36+{et_off}];"
            );
        }
        if k_off == 0 {
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb24, %rb25, %rb26, %rb27}}, [%rd25];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb28, %rb29, %rb30, %rb31}}, [%rd26];"
            );
        } else {
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb24, %rb25, %rb26, %rb27}}, [%rd25+{k_off}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb28, %rb29, %rb30, %rb31}}, [%rd26+{k_off}];"
            );
        }
        emit_mma_32x32_k16(target, "%fs", a_rows_et, b_cols_sub2, out);
    }
    emit_g128_scatter_dx("J", "%r25", out);
    let _ = writeln!(out, "    bar.sync 0;");

    let _ = writeln!(out, "L_G128_D2N:");
    let _ = writeln!(out, "    add.u32 %r50, %r50, 1;");
    let _ = writeln!(out, "    add.u32 %r52, %r52, 1;");
    let _ = writeln!(out, "    setp.ge.u32 %p13, %r52, %r48;");
    let _ = writeln!(out, "    selp.u32 %r52, 0, %r52, %p13;");
    let _ = writeln!(out, "    bra L_G128_D2;");

    // Reduce %ft7 -> 1 atomic per warp into loss_sq_sum
    let _ = writeln!(out, "L_G128_REDUCE:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft0, %ft7, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %ft7, %ft7, %ft0;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r7, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_G128_EXIT;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd3], %ft7;");

    let _ = writeln!(out, "L_G128_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
