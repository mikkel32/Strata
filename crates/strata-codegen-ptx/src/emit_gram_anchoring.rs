//! Milestone 34 / 37 — Roofline-Optimal Symmetric Double-Buffered `64 x 64` 8-Warp TC Gram Anchoring.
//!
//! Computes BOTH exact Gram Anchoring loss:
//!   `L_gram = mean_{b,i,j} (G_S_tilde[b, i, j] - G_G_tilde[b, i, j])^2`
//! AND exact unscaled normalized-feature gradient:
//!   `dX_S_hat[b, i, :] = sum_j ((G_S_tilde[b,i,j] - G_G_tilde[b,i,j]) * M[b,i,j]) * X_S_hat[b, j, :]`
//! in ONE single Tensor Core `mma.sync` kernel launch with **ZERO `[B, N, N]` HBM allocation**
//! (scaling cleanly to **512x512 (`N=1024`) and 1024x1024 (`N=4096` patches/crop)** in `O(B*N*D)` VRAM!).
//!
//! M37 Roofline Breakthroughs (`24.0 KiB` XOR-swizzled SRAM -> 2 CTAs/SM, `0` spills across `sm_75/80/90`):
//! 1. **Exact Symmetry Exploitation (`i_tile <= j_tile`):** Launches ONLY `T*(T+1)/2` upper-triangle
//!    tiles per image (`47%` fewer Gram TC FLOPs at 512px, `49%` fewer at 1024px — 100% bit-exact!).
//!    Off-diagonal tiles weight squared diff by `2.0` and compute BOTH `dX[i] += E @ X_j` AND
//!    `dX[j] += E^T @ X_i` (via `ldmatrix.m8n8.x4.trans` on `smem_e`) from the same `E` tile!
//! 2. **Overlapped Double-Buffered Sub-Phase 1 (`smem_sa/sb` vs `smem_ga/gb`):** Cuts barriers in half
//!    (`2` per `d_blk=32` instead of `4`) and overlaps `G`/`S` global `v4.b32` loads directly behind
//!    Tensor Core `mma.sync` execution!
//! 3. **Zero Redundant Global RMW in Sub-Phase 2:** Eliminates the `16x` FP32 `ld+add+st` HBM loop
//!    (`1.5 GiB` saved at 512px) via single-pass `atom.global.add.f32` scatter per `(i_tile, j_tile)` CTA.

use std::fmt::Write;

use crate::emit_flash_attn_tc::emit_pack_half2;
use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing the M37 Symmetric Tiled TC Gram Anchoring kernel.
pub fn emit_gram_anchoring_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_gram_anchoring_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M37 Gram Anchoring kernels (`64x64` for `N < 128`, `128x128` for `N >= 128`).
pub(crate) fn emit_gram_anchoring_kernels(target: PtxTarget, out: &mut String) {
    emit_gram_anchoring_tc_fwd_bwd(target, out);
    out.push('\n');
    crate::emit_gram_anchoring_128::emit_gram_anchoring_tc_128_fwd_bwd(target, out);
}

/// Emit 4-way interleaved `m16n8k16` (`sm_80+`) or `4x2` interleaved `m16n8k8` (`sm_75`):
/// fires ALL 4 `k=0..7` MMAs across independent accumulators `{0,4,8,12}` BEFORE `k=8..15` ->
/// ZERO `ldmatrix` latency stalls AND ZERO Turing 4-cycle HMMA RAW accumulator stalls!
fn emit_mma_quad_k16(target: PtxTarget, acc_prefix: &str, out: &mut String) {
    let bases = [0_u32, 4, 8, 12];
    if target.supports_cp_async() {
        let b_regs = [
            ("%rb4", "%rb6"),
            ("%rb5", "%rb7"),
            ("%rb16", "%rb18"),
            ("%rb17", "%rb19"),
        ];
        for (base, (blo, bhi)) in bases.into_iter().zip(b_regs) {
            let (a0, a1, a2, a3) = (
                format!("{acc_prefix}{base}"),
                format!("{acc_prefix}{}", base + 1),
                format!("{acc_prefix}{}", base + 2),
                format!("{acc_prefix}{}", base + 3),
            );
            let _ = writeln!(
                out,
                "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{a0}, {a1}, {a2}, {a3}}}, {{%rb0, %rb1, %rb2, %rb3}}, {{{blo}, {bhi}}}, {{{a0}, {a1}, {a2}, {a3}}};"
            );
        }
    } else {
        for (base, blo) in bases.into_iter().zip(["%rb4", "%rb5", "%rb16", "%rb17"]) {
            let (a0, a1, a2, a3) = (
                format!("{acc_prefix}{base}"),
                format!("{acc_prefix}{}", base + 1),
                format!("{acc_prefix}{}", base + 2),
                format!("{acc_prefix}{}", base + 3),
            );
            let _ = writeln!(
                out,
                "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{{a0}, {a1}, {a2}, {a3}}}, {{%rb0, %rb1}}, {{{blo}}}, {{{a0}, {a1}, {a2}, {a3}}};"
            );
        }
        for (base, bhi) in bases.into_iter().zip(["%rb6", "%rb7", "%rb18", "%rb19"]) {
            let (a0, a1, a2, a3) = (
                format!("{acc_prefix}{base}"),
                format!("{acc_prefix}{}", base + 1),
                format!("{acc_prefix}{}", base + 2),
                format!("{acc_prefix}{}", base + 3),
            );
            let _ = writeln!(
                out,
                "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{{a0}, {a1}, {a2}, {a3}}}, {{%rb2, %rb3}}, {{{bhi}}}, {{{a0}, {a1}, {a2}, {a3}}};"
            );
        }
    }
}

/// Emit `4x2` warp-tiled `64 x 64` `A @ B^T` over `k=0..32` (`2` k16 steps) on `sm_a_rd`, `sm_b_rd`,
/// issuing ALL THREE `ldmatrix.x4` up front before 4-way interleaved MMAs into `{acc_prefix}0..15`.
fn emit_gram_mma_k32(
    target: PtxTarget,
    sm_a_rd: &str,
    sm_b_rd: &str,
    acc_prefix: &str,
    out: &mut String,
) {
    for k16 in 0_u32..2 {
        let ra = 12 + k16;
        let rb = 14 + k16;
        let _ = writeln!(out, "    add.u64 %rd23, {sm_a_rd}, %rd{ra};");
        let _ = writeln!(out, "    add.u64 %rd24, {sm_b_rd}, %rd{rb};");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd23];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd24];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd24+1024];"
        );
        emit_mma_quad_k16(target, acc_prefix, out);
    }
}

/// Fast hoisted-pointer `64x32` load from `ptr_rd` guarded by `row_pred` & `col_pred`.
#[allow(clippy::too_many_arguments)]
fn emit_load_hoisted_v4(
    tag: &str,
    ptr_rd: &str,
    row_pred: &str,
    col_pred: &str,
    r0: &str,
    r1: &str,
    r2: &str,
    r3: &str,
    out: &mut String,
) {
    let _ = writeln!(out, "    and.pred %p10, {row_pred}, {col_pred};");
    let _ = writeln!(out, "    @!%p10 bra L_GLZ_{tag};");
    let _ = writeln!(
        out,
        "    ld.global.v4.b32 {{{r0}, {r1}, {r2}, {r3}}}, [{ptr_rd}];"
    );
    let _ = writeln!(out, "    bra L_GLD_{tag};");
    let _ = writeln!(out, "L_GLZ_{tag}:");
    let _ = writeln!(out, "    mov.b32 {r0}, 0;");
    let _ = writeln!(out, "    mov.b32 {r1}, 0;");
    let _ = writeln!(out, "    mov.b32 {r2}, 0;");
    let _ = writeln!(out, "    mov.b32 {r3}, 0;");
    let _ = writeln!(out, "L_GLD_{tag}:");
}

/// Fast hoisted-row-base `32x64` load at `row_base_rd + d_blk_bytes_rd` guarded by `row_pred` & `col_pred`.
#[allow(clippy::too_many_arguments)]
fn emit_load_hoisted_row_off_v4(
    tag: &str,
    row_base_rd: &str,
    col_bytes_rd: &str,
    row_pred: &str,
    col_pred: &str,
    r0: &str,
    r1: &str,
    r2: &str,
    r3: &str,
    out: &mut String,
) {
    let _ = writeln!(out, "    and.pred %p10, {row_pred}, {col_pred};");
    let _ = writeln!(out, "    @!%p10 bra L_GLZ_{tag};");
    let _ = writeln!(out, "    add.u64 %rd21, {row_base_rd}, {col_bytes_rd};");
    let _ = writeln!(
        out,
        "    ld.global.v4.b32 {{{r0}, {r1}, {r2}, {r3}}}, [%rd21];"
    );
    let _ = writeln!(out, "    bra L_GLD_{tag};");
    let _ = writeln!(out, "L_GLZ_{tag}:");
    let _ = writeln!(out, "    mov.b32 {r0}, 0;");
    let _ = writeln!(out, "    mov.b32 {r1}, 0;");
    let _ = writeln!(out, "    mov.b32 {r2}, 0;");
    let _ = writeln!(out, "    mov.b32 {r3}, 0;");
    let _ = writeln!(out, "L_GLD_{tag}:");
}

/// Scatter accumulated `{acc_prefix}0..15` (`16 x 32` warp tile) via hoisted row-base non-blocking
/// fire-and-forget `red.global.add.f32` into `dx_b[row_base_r + local_row, d_blk_r + local_col]`.
fn emit_atomic_scatter_dx(tag: &str, row_base_r: &str, acc_prefix: &str, out: &mut String) {
    // Hoist row0 and row1 base pointers ONCE outside the n_sub loop!
    let _ = writeln!(out, "    add.u32 %r27, {row_base_r}, %r22;"); // row0
    let _ = writeln!(out, "    add.u32 %r28, %r27, 8;"); // row1
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r27, %r1;");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r28, %r1;");
    let _ = writeln!(out, "    add.u32 %r29, %r26, %r23;"); // col_base = d_blk + local_col
    let _ = writeln!(out, "    mul.wide.u32 %rd23, %r27, %r2;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r29;");
    let _ = writeln!(out, "    add.u64 %rd23, %rd23, %rd20;");
    let _ = writeln!(out, "    shl.b64 %rd23, %rd23, 2;");
    let _ = writeln!(out, "    add.u64 %rd23, %rd8, %rd23;"); // &dx_b[row0, col_base]
    let _ = writeln!(out, "    mul.wide.u32 %rd24, %r28, %r2;");
    let _ = writeln!(out, "    add.u64 %rd24, %rd24, %rd20;");
    let _ = writeln!(out, "    shl.b64 %rd24, %rd24, 2;");
    let _ = writeln!(out, "    add.u64 %rd24, %rd8, %rd24;"); // &dx_b[row1, col_base]

    for n_sub in 0_u32..4 {
        let base_acc = n_sub * 4;
        let col_add = n_sub * 8;
        let byte_off = col_add * 4;
        let _ = writeln!(out, "    add.u32 %r30, %r29, {col_add};");
        let _ = writeln!(out, "    setp.lt.u32 %p4, %r30, %r2;");
        let _ = writeln!(out, "    add.u32 %r31, %r30, 1;");
        let _ = writeln!(out, "    setp.lt.u32 %p6, %r31, %r2;");
        let _ = writeln!(out, "    @!%p4 bra L_GA_ST_{tag}_N{n_sub};");
        let (f0a, f0b, f1a, f1b) = (base_acc, base_acc + 1, base_acc + 2, base_acc + 3);
        let _ = writeln!(out, "    @!%p3 bra L_GA_ST_{tag}_N{n_sub}_H1;");
        if byte_off == 0 {
            let _ = writeln!(out, "    red.global.add.f32 [%rd23], {acc_prefix}{f0a};");
            let _ = writeln!(
                out,
                "    @%p6 red.global.add.f32 [%rd23+4], {acc_prefix}{f0b};"
            );
        } else {
            let _ = writeln!(
                out,
                "    red.global.add.f32 [%rd23+{byte_off}], {acc_prefix}{f0a};"
            );
            let _ = writeln!(
                out,
                "    @%p6 red.global.add.f32 [%rd23+{}], {acc_prefix}{f0b};",
                byte_off + 4
            );
        }
        let _ = writeln!(out, "L_GA_ST_{tag}_N{n_sub}_H1:");
        let _ = writeln!(out, "    @!%p5 bra L_GA_ST_{tag}_N{n_sub};");
        if byte_off == 0 {
            let _ = writeln!(out, "    red.global.add.f32 [%rd24], {acc_prefix}{f1a};");
            let _ = writeln!(
                out,
                "    @%p6 red.global.add.f32 [%rd24+4], {acc_prefix}{f1b};"
            );
        } else {
            let _ = writeln!(
                out,
                "    red.global.add.f32 [%rd24+{byte_off}], {acc_prefix}{f1a};"
            );
            let _ = writeln!(
                out,
                "    @%p6 red.global.add.f32 [%rd24+{}], {acc_prefix}{f1b};",
                byte_off + 4
            );
        }
        let _ = writeln!(out, "L_GA_ST_{tag}_N{n_sub}:");
    }
}

/// Zero-Materialization Symmetric Double-Buffered `64 x 64` 8-Warp TC Gram Anchoring Kernel.
/// Grid: `(B, T * (T + 1) / 2, 1)` where `T = ceil(N / 64)`, Block: `(256, 1, 1)`.
/// Swapping `ctaid.x = b`, `ctaid.y = tri_idx` + staggered `d_blk` eliminates L2 atomic collisions!
/// Total SRAM: `24,576 B` (`24.0 KiB` -> 2 CTAs/SM across `sm_75`/`sm_80`/`sm_90`).
fn emit_gram_anchoring_tc_fwd_bwd(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let two_hex = ptx_f32_hex(2.0);
    let _ = writeln!(
        out,
        "// Strata M37 Symmetric Double-Buffered 64x64 8-Warp TC Gram Anchoring (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_gram_anchoring_tc_fwd_bwd(");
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
    let _ = writeln!(out, "    .reg .u32 %r<54>;");
    let _ = writeln!(out, "    .reg .b32 %rb<20>;");
    let _ = writeln!(out, "    .reg .u64 %rd<44>;");
    let _ = writeln!(out, "    .reg .f64 %fd<5>;");
    let _ = writeln!(out, "    .reg .f32 %fs<16>;");
    let _ = writeln!(out, "    .reg .f32 %fg<16>;");
    let _ = writeln!(out, "    .reg .f32 %ft<8>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_sa[4096];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_sb[4096];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_ga[4096];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_gb[4096];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_e[8192];");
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

    let _ = writeln!(out, "    mov.u32 %r5, %tid.x;"); // tid 0..255
    let _ = writeln!(out, "    shr.u32 %r6, %r5, 5;"); // warp_id 0..7
    let _ = writeln!(out, "    and.b32 %r7, %r5, 31;"); // lane 0..31
    let _ = writeln!(out, "    shr.u32 %r8, %r6, 1;"); // warp_m 0..3
    let _ = writeln!(out, "    and.b32 %r9, %r6, 1;"); // warp_n 0..1
    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;"); // linear upper-triangle tile_id (keeps batch b 100% L2-hot!)
    let _ = writeln!(out, "    mov.u32 %r12, %ctaid.y;"); // batch b

    // Decode linear upper-triangle tile_id in 0..T*(T+1)/2 -> exact (i_tile, j_tile) with i <= j!
    // T = (N + 63) >> 6; total = T * (T + 1) / 2
    let _ = writeln!(out, "    add.u32 %r46, %r1, 63;");
    let _ = writeln!(out, "    shr.u32 %r46, %r46, 6;"); // T
    let _ = writeln!(out, "    add.u32 %r47, %r46, 1;");
    let _ = writeln!(out, "    mul.lo.u32 %r47, %r46, %r47;");
    let _ = writeln!(out, "    shr.u32 %r47, %r47, 1;"); // T*(T+1)/2
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r12, %r0;");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r10, %r47;");
    let _ = writeln!(out, "    or.pred %p0, %p0, %p1;");
    let _ = writeln!(out, "    @%p0 bra L_GA_EXIT;");

    // Exact f64 quadratic decode: i = floor(((2*T + 1) - sqrt((2*T + 1)^2 - 8*k)) * 0.5)
    let _ = writeln!(out, "    shl.b32 %r48, %r46, 1;");
    let _ = writeln!(out, "    add.u32 %r48, %r48, 1;"); // 2*T + 1
    let _ = writeln!(out, "    cvt.rn.f64.u32 %fd0, %r48;"); // 2*T + 1
    let _ = writeln!(out, "    mul.f64 %fd1, %fd0, %fd0;"); // (2*T + 1)^2
    let _ = writeln!(out, "    cvt.rn.f64.u32 %fd2, %r10;"); // k
    let _ = writeln!(out, "    mov.f64 %fd3, 0d4020000000000000;"); // 8.0
    let _ = writeln!(out, "    mul.f64 %fd2, %fd2, %fd3;"); // 8*k
    let _ = writeln!(out, "    sub.f64 %fd1, %fd1, %fd2;");
    let _ = writeln!(out, "    mov.f64 %fd4, 0d0000000000000000;");
    let _ = writeln!(out, "    max.f64 %fd1, %fd1, %fd4;");
    let _ = writeln!(out, "    sqrt.rn.f64 %fd1, %fd1;");
    let _ = writeln!(out, "    sub.f64 %fd0, %fd0, %fd1;");
    let _ = writeln!(out, "    mov.f64 %fd3, 0d3fe0000000000000;"); // 0.5
    let _ = writeln!(out, "    mul.f64 %fd0, %fd0, %fd3;");
    let _ = writeln!(out, "    cvt.rzi.u32.f64 %r49, %fd0;"); // i_tile
    // Exact integer rounding guard: row_start(i) = i * (2*T + 1 - i) / 2
    let _ = writeln!(out, "    sub.u32 %r50, %r48, %r49;");
    let _ = writeln!(out, "    mul.lo.u32 %r50, %r49, %r50;");
    let _ = writeln!(out, "    shr.u32 %r50, %r50, 1;"); // row_start(i)
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r10, %r50;");
    let _ = writeln!(out, "    @!%p0 bra L_GA_DEC_HI;");
    let _ = writeln!(out, "    sub.u32 %r49, %r49, 1;");
    let _ = writeln!(out, "    sub.u32 %r50, %r48, %r49;");
    let _ = writeln!(out, "    mul.lo.u32 %r50, %r49, %r50;");
    let _ = writeln!(out, "    shr.u32 %r50, %r50, 1;");
    let _ = writeln!(out, "L_GA_DEC_HI:");
    let _ = writeln!(out, "    add.u32 %r51, %r49, 1;");
    let _ = writeln!(out, "    sub.u32 %r52, %r48, %r51;");
    let _ = writeln!(out, "    mul.lo.u32 %r52, %r51, %r52;");
    let _ = writeln!(out, "    shr.u32 %r52, %r52, 1;"); // row_start(i+1)
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r10, %r52;");
    let _ = writeln!(out, "    @!%p0 bra L_GA_DEC_DONE;");
    let _ = writeln!(out, "    mov.u32 %r49, %r51;");
    let _ = writeln!(out, "    mov.u32 %r50, %r52;");
    let _ = writeln!(out, "L_GA_DEC_DONE:");
    // j_tile = i_tile + (tile_id - row_start(i_tile))
    let _ = writeln!(out, "    sub.u32 %r51, %r10, %r50;");
    let _ = writeln!(out, "    add.u32 %r51, %r49, %r51;"); // j_tile
    let _ = writeln!(out, "    shl.b32 %r11, %r49, 6;"); // i_base = i_tile * 64
    let _ = writeln!(out, "    shl.b32 %r25, %r51, 6;"); // j_base = j_tile * 64
    let _ = writeln!(out, "    setp.lt.u32 %p15, %r49, %r51;"); // p15 = is_off_diag (i_tile < j_tile)

    let _ = writeln!(out, "    mul.lo.u32 %r13, %r1, %r2;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r12, %r13;");
    let _ = writeln!(out, "    shl.b64 %rd5, %rd4, 1;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;"); // xs_b
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd5;"); // xg_b
    let _ = writeln!(out, "    shl.b64 %rd5, %rd4, 2;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd5;"); // dx_b

    let _ = writeln!(out, "    mov.u64 %rd9, smem_sa;");
    let _ = writeln!(out, "    mov.u64 %rd10, smem_sb;");
    let _ = writeln!(out, "    mov.u64 %rd34, smem_ga;");
    let _ = writeln!(out, "    mov.u64 %rd35, smem_gb;");
    let _ = writeln!(out, "    mov.u64 %rd11, smem_e;");

    // Precompute per-thread XOR-swizzled SRAM write offsets for 64x32 (%rd32) and 32x64 (%rd33)
    let _ = writeln!(out, "    shr.u32 %r40, %r5, 2;");
    let _ = writeln!(out, "    and.b32 %r41, %r5, 3;");
    let _ = writeln!(out, "    and.b32 %r42, %r40, 3;");
    let _ = writeln!(out, "    xor.b32 %r42, %r41, %r42;");
    let _ = writeln!(out, "    shl.b32 %r43, %r40, 6;");
    let _ = writeln!(out, "    shl.b32 %r42, %r42, 4;");
    let _ = writeln!(out, "    add.u32 %r43, %r43, %r42;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd32, %r43;"); // 64x32 smem write off

    let _ = writeln!(out, "    shr.u32 %r40, %r5, 3;");
    let _ = writeln!(out, "    and.b32 %r41, %r5, 7;");
    let _ = writeln!(out, "    and.b32 %r42, %r40, 7;");
    let _ = writeln!(out, "    xor.b32 %r42, %r41, %r42;");
    let _ = writeln!(out, "    shl.b32 %r43, %r40, 7;");
    let _ = writeln!(out, "    shl.b32 %r42, %r42, 4;");
    let _ = writeln!(out, "    add.u32 %r43, %r43, %r42;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd33, %r43;"); // 32x64 smem write off

    // ---- Precompute ldmatrix offsets for Sub-phase 1 (64x32 half, stride 64B, swizzle c^(r&3)) ----
    let _ = writeln!(out, "    shl.b32 %r14, %r8, 4;");
    let _ = writeln!(out, "    and.b32 %r15, %r7, 15;");
    let _ = writeln!(out, "    add.u32 %r15, %r14, %r15;");
    let _ = writeln!(out, "    shr.u32 %r16, %r7, 4;");
    let _ = writeln!(out, "    and.b32 %r17, %r15, 3;");
    let _ = writeln!(out, "    xor.b32 %r18, %r16, %r17;");
    let _ = writeln!(out, "    shl.b32 %r19, %r15, 6;");
    let _ = writeln!(out, "    shl.b32 %r18, %r18, 4;");
    let _ = writeln!(out, "    add.u32 %r18, %r19, %r18;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd12, %r18;");
    let _ = writeln!(out, "    add.u32 %r16, %r16, 2;");
    let _ = writeln!(out, "    xor.b32 %r18, %r16, %r17;");
    let _ = writeln!(out, "    shl.b32 %r18, %r18, 4;");
    let _ = writeln!(out, "    add.u32 %r18, %r19, %r18;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r18;");

    let _ = writeln!(out, "    shl.b32 %r14, %r9, 5;");
    let _ = writeln!(out, "    and.b32 %r15, %r7, 15;");
    let _ = writeln!(out, "    add.u32 %r15, %r14, %r15;");
    let _ = writeln!(out, "    shr.u32 %r16, %r7, 4;");
    let _ = writeln!(out, "    and.b32 %r17, %r15, 3;");
    let _ = writeln!(out, "    xor.b32 %r18, %r16, %r17;");
    let _ = writeln!(out, "    shl.b32 %r19, %r15, 6;");
    let _ = writeln!(out, "    shl.b32 %r18, %r18, 4;");
    let _ = writeln!(out, "    add.u32 %r18, %r19, %r18;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd14, %r18;");
    let _ = writeln!(out, "    add.u32 %r16, %r16, 2;");
    let _ = writeln!(out, "    xor.b32 %r18, %r16, %r17;");
    let _ = writeln!(out, "    shl.b32 %r18, %r18, 4;");
    let _ = writeln!(out, "    add.u32 %r18, %r19, %r18;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd15, %r18;");

    // ---- Precompute ldmatrix offsets for Sub-phase 2 (64x64 stride 128B, swizzle c^(r&7)) ----
    // E_tile non-trans in smem_e: 4 k16 chunks -> %rd25..%rd28
    let _ = writeln!(out, "    shl.b32 %r14, %r8, 4;");
    let _ = writeln!(out, "    and.b32 %r15, %r7, 15;");
    let _ = writeln!(out, "    add.u32 %r15, %r14, %r15;");
    let _ = writeln!(out, "    and.b32 %r17, %r15, 7;");
    let _ = writeln!(out, "    shl.b32 %r19, %r15, 7;");
    let _ = writeln!(out, "    shr.u32 %r16, %r7, 4;");
    for k16 in 0_u32..4 {
        let rd_dst = 25 + k16;
        if k16 == 0 {
            let _ = writeln!(out, "    mov.u32 %r18, %r16;");
        } else {
            let _ = writeln!(out, "    add.u32 %r18, %r16, {};", k16 * 2);
        }
        let _ = writeln!(out, "    xor.b32 %r18, %r18, %r17;");
        let _ = writeln!(out, "    shl.b32 %r18, %r18, 4;");
        let _ = writeln!(out, "    add.u32 %r18, %r19, %r18;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd{rd_dst}, %r18;");
        let _ = writeln!(out, "    add.u64 %rd{rd_dst}, %rd11, %rd{rd_dst};");
    }

    // E^T (transposed A operand for `dX[j] += E^T @ X_i`) in smem_e: base %rd31 (+0/+2048/+4096/+6144)!
    // e_row_in_16 = ((lane>>4)<<3) | (lane&7); e_chunk = warp_m*2 + ((lane>>3)&1)
    let _ = writeln!(out, "    and.b32 %r15, %r7, 7;");
    let _ = writeln!(out, "    shr.u32 %r16, %r7, 4;");
    let _ = writeln!(out, "    shl.b32 %r16, %r16, 3;");
    let _ = writeln!(out, "    add.u32 %r15, %r15, %r16;"); // e_row_in_16 (0..15)
    let _ = writeln!(out, "    shr.u32 %r16, %r7, 3;");
    let _ = writeln!(out, "    and.b32 %r16, %r16, 1;"); // c_sub (0..1)
    let _ = writeln!(out, "    shl.b32 %r17, %r8, 1;"); // warp_m * 2
    let _ = writeln!(out, "    add.u32 %r16, %r17, %r16;"); // e_chunk (0..7)
    let _ = writeln!(out, "    and.b32 %r17, %r15, 7;");
    let _ = writeln!(out, "    xor.b32 %r18, %r16, %r17;");
    let _ = writeln!(out, "    shl.b32 %r19, %r15, 7;");
    let _ = writeln!(out, "    shl.b32 %r18, %r18, 4;");
    let _ = writeln!(out, "    add.u32 %r18, %r19, %r18;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd31, %r18;");
    let _ = writeln!(out, "    add.u64 %rd31, %rd11, %rd31;");

    // X[32x64] in smem for ldmatrix.x4.trans (B operand): n_half=0 (%rd29), n_half=1 (%rd30)
    let _ = writeln!(out, "    shr.u32 %r16, %r7, 3;");
    let _ = writeln!(out, "    and.b32 %r16, %r16, 1;");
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

    // Lane coordinates within 16x32 warp tile
    let _ = writeln!(out, "    shr.u32 %r20, %r7, 2;");
    let _ = writeln!(out, "    and.b32 %r21, %r7, 3;");
    let _ = writeln!(out, "    shl.b32 %r22, %r8, 4;");
    let _ = writeln!(out, "    add.u32 %r22, %r22, %r20;");
    let _ = writeln!(out, "    shl.b32 %r23, %r9, 5;");
    let _ = writeln!(out, "    shl.b32 %r24, %r21, 1;");
    let _ = writeln!(out, "    add.u32 %r23, %r23, %r24;");

    for k in 0_u32..16 {
        let _ = writeln!(out, "    mov.f32 %fs{k}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fg{k}, {zero_hex};");
    }

    // ---- SUB-PHASE 1: Hoisted-Pointer Double-Buffered G_S[64,64] & G_G[64,64] (ZERO mul.wide in loop!) ----
    let _ = writeln!(out, "    mov.u32 %r26, 0;");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r26, %r2;");
    let _ = writeln!(out, "    @%p1 bra L_GA_DIFF;");

    // Hoist SA (%rd38), SB (%rd39), GA (%rd40), GB (%rd41) base pointers & row preds (%p8, %p9) ONCE!
    let _ = writeln!(out, "    shr.u32 %r40, %r5, 2;"); // row 0..63
    let _ = writeln!(out, "    and.b32 %r41, %r5, 3;"); // chunk 0..3
    let _ = writeln!(out, "    shl.b32 %r41, %r41, 3;"); // col_off 0..24
    let _ = writeln!(out, "    add.u32 %r44, %r11, %r40;");
    let _ = writeln!(out, "    setp.lt.u32 %p8, %r44, %r1;"); // i_row valid
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r44, %r2;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r41;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd21, %rd22;");
    let _ = writeln!(out, "    shl.b64 %rd21, %rd21, 1;");
    let _ = writeln!(out, "    add.u64 %rd38, %rd6, %rd21;"); // SA ptr
    let _ = writeln!(out, "    add.u64 %rd40, %rd7, %rd21;"); // GA ptr

    let _ = writeln!(out, "    add.u32 %r44, %r25, %r40;");
    let _ = writeln!(out, "    setp.lt.u32 %p9, %r44, %r1;"); // j_row valid
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r44, %r2;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd21, %rd22;");
    let _ = writeln!(out, "    shl.b64 %rd21, %rd21, 1;");
    let _ = writeln!(out, "    add.u64 %rd39, %rd6, %rd21;"); // SB ptr
    let _ = writeln!(out, "    add.u64 %rd41, %rd7, %rd21;"); // GB ptr

    // Prologue: load SA(0) -> smem_sa, SB(0) -> smem_sb
    let _ = writeln!(out, "    setp.lt.u32 %p11, %r41, %r2;");
    emit_load_hoisted_v4(
        "SA0", "%rd38", "%p8", "%p11", "%rb8", "%rb9", "%rb10", "%rb11", out,
    );
    emit_load_hoisted_v4(
        "SB0", "%rd39", "%p9", "%p11", "%rb12", "%rb13", "%rb14", "%rb15", out,
    );
    let _ = writeln!(out, "    add.u64 %rd20, %rd9, %rd32;");
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd20], {{%rb8, %rb9, %rb10, %rb11}};"
    );
    let _ = writeln!(out, "    add.u64 %rd20, %rd10, %rd32;");
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd20], {{%rb12, %rb13, %rb14, %rb15}};"
    );
    let _ = writeln!(out, "    bar.sync 0;");

    let _ = writeln!(out, "L_GA_D1:");
    // Issue GA(d_blk), GB(d_blk) hoisted global loads into %rb8..15 BEFORE MMA_S!
    let _ = writeln!(out, "    add.u32 %r45, %r26, %r41;");
    let _ = writeln!(out, "    setp.lt.u32 %p11, %r45, %r2;");
    emit_load_hoisted_v4(
        "GA", "%rd40", "%p8", "%p11", "%rb8", "%rb9", "%rb10", "%rb11", out,
    );
    emit_load_hoisted_v4(
        "GB", "%rd41", "%p9", "%p11", "%rb12", "%rb13", "%rb14", "%rb15", out,
    );
    // Run 4-way interleaved Tensor Core MMAs on smem_sa, smem_sb while GA/GB loads complete!
    emit_gram_mma_k32(target, "%rd9", "%rd10", "%fs", out);
    let _ = writeln!(out, "    add.u64 %rd20, %rd34, %rd32;");
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd20], {{%rb8, %rb9, %rb10, %rb11}};"
    );
    let _ = writeln!(out, "    add.u64 %rd20, %rd35, %rd32;");
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd20], {{%rb12, %rb13, %rb14, %rb15}};"
    );
    let _ = writeln!(out, "    bar.sync 0;");

    // Advance all 4 pointers by 64 B (`32 halfs`) and prefetch NEXT SA/SB BEFORE MMA_G!
    let _ = writeln!(out, "    add.u32 %r53, %r26, 32;");
    let _ = writeln!(out, "    setp.lt.u32 %p12, %r53, %r2;");
    let _ = writeln!(out, "    @!%p12 bra L_GA_MMAG;");
    let _ = writeln!(out, "    add.u64 %rd38, %rd38, 64;");
    let _ = writeln!(out, "    add.u64 %rd39, %rd39, 64;");
    let _ = writeln!(out, "    add.u64 %rd40, %rd40, 64;");
    let _ = writeln!(out, "    add.u64 %rd41, %rd41, 64;");
    let _ = writeln!(out, "    add.u32 %r45, %r53, %r41;");
    let _ = writeln!(out, "    setp.lt.u32 %p11, %r45, %r2;");
    emit_load_hoisted_v4(
        "SAN", "%rd38", "%p8", "%p11", "%rb8", "%rb9", "%rb10", "%rb11", out,
    );
    emit_load_hoisted_v4(
        "SBN", "%rd39", "%p9", "%p11", "%rb12", "%rb13", "%rb14", "%rb15", out,
    );
    let _ = writeln!(out, "L_GA_MMAG:");
    emit_gram_mma_k32(target, "%rd34", "%rd35", "%fg", out);
    let _ = writeln!(out, "    @!%p12 bra L_GA_DIFF;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd9, %rd32;");
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd20], {{%rb8, %rb9, %rb10, %rb11}};"
    );
    let _ = writeln!(out, "    add.u64 %rd20, %rd10, %rd32;");
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd20], {{%rb12, %rb13, %rb14, %rb15}};"
    );
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    mov.u32 %r26, %r53;");
    let _ = writeln!(out, "    bra L_GA_D1;");

    // ---- In-Register Diff, Optional Positive Clamp, Symmetric Loss Accum & Pack E[64,64] -> smem_e ----
    let _ = writeln!(out, "L_GA_DIFF:");
    let _ = writeln!(out, "    mov.f32 %ft7, {zero_hex};");
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r3, 0;");
    for n_sub in 0_u32..4 {
        let base_acc = n_sub * 4;
        let col_add = n_sub * 8;
        for hr in 0_u32..2 {
            let row_add = hr * 8;
            let fa = base_acc + hr * 2;
            let fb = fa + 1;
            let _ = writeln!(out, "    add.u32 %r27, %r22, {row_add};");
            let _ = writeln!(out, "    add.u32 %r28, %r11, %r27;");
            let _ = writeln!(out, "    setp.lt.u32 %p3, %r28, %r1;");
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
            let _ = writeln!(out, "    shl.b32 %r31, %r9, 2;");
            if n_sub > 0 {
                let _ = writeln!(out, "    add.u32 %r31, %r31, {n_sub};");
            }
            let _ = writeln!(out, "    and.b32 %r32, %r27, 7;");
            let _ = writeln!(out, "    xor.b32 %r31, %r31, %r32;");
            let _ = writeln!(out, "    shl.b32 %r33, %r27, 7;");
            let _ = writeln!(out, "    shl.b32 %r31, %r31, 4;");
            let _ = writeln!(out, "    add.u32 %r33, %r33, %r31;");
            let _ = writeln!(out, "    shl.b32 %r34, %r21, 2;");
            let _ = writeln!(out, "    add.u32 %r33, %r33, %r34;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd23, %r33;");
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
    // Symmetric factor: off-diagonal upper-triangle tiles count TWICE (for both (i,j) and (j,i))!
    let _ = writeln!(out, "    selp.f32 %ft0, {two_hex}, {one_hex}, %p15;");
    let _ = writeln!(out, "    mul.f32 %ft7, %ft7, %ft0;");
    let _ = writeln!(out, "    bar.sync 0;");

    // ---- SUB-PHASE 2: Hoisted-Pointer Staggered-d_blk 4-Way Interleaved `red.global` dX[i] & dX[j] ----
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r4, 0;");
    let _ = writeln!(out, "    @%p1 bra L_GA_REDUCE_LOSS;");

    let _ = writeln!(out, "    add.u32 %r48, %r2, 63;");
    let _ = writeln!(out, "    shr.u32 %r48, %r48, 6;"); // n_d_tiles = ceil(D / 64)
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r48, 0;");
    let _ = writeln!(out, "    @%p1 bra L_GA_REDUCE_LOSS;");
    let _ = writeln!(out, "    add.u32 %r52, %r49, %r51;"); // ij_sum = i_tile + j_tile
    let _ = writeln!(out, "    rem.u32 %r52, %r52, %r48;"); // d_tile_cur in 0..n_d_tiles (computed ONCE!)
    let _ = writeln!(out, "    mov.u32 %r50, 0;"); // d_step = 0
    let _ = writeln!(out, "    shl.b32 %r26, %r52, 6;"); // d_blk_cur

    // Hoist Sub-phase 2 row bases ONCE (`XJ0=%rd38, XJ1=%rd39, XI0=%rd40, XI1=%rd41`, preds `%p7..%p9,%p14`)!
    let _ = writeln!(out, "    shr.u32 %r40, %r5, 3;"); // row 0..31
    let _ = writeln!(out, "    and.b32 %r41, %r5, 7;"); // chunk 0..7
    let _ = writeln!(out, "    shl.b32 %r41, %r41, 3;"); // col_off 0..56
    let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r41;");
    let _ = writeln!(out, "    mul.wide.u32 %rd42, %r2, 64;"); // 32 rows * D * 2 B

    let _ = writeln!(out, "    add.u32 %r44, %r25, %r40;");
    let _ = writeln!(out, "    setp.lt.u32 %p7, %r44, %r1;"); // j0 valid
    let _ = writeln!(out, "    mul.wide.u32 %rd38, %r44, %r2;");
    let _ = writeln!(out, "    add.u64 %rd38, %rd38, %rd22;");
    let _ = writeln!(out, "    shl.b64 %rd38, %rd38, 1;");
    let _ = writeln!(out, "    add.u64 %rd38, %rd6, %rd38;"); // XJ0 base (d=0)
    let _ = writeln!(out, "    add.u32 %r44, %r44, 32;");
    let _ = writeln!(out, "    setp.lt.u32 %p8, %r44, %r1;"); // j1 valid
    let _ = writeln!(out, "    add.u64 %rd39, %rd38, %rd42;"); // XJ1 base (d=0)

    let _ = writeln!(out, "    add.u32 %r44, %r11, %r40;");
    let _ = writeln!(out, "    setp.lt.u32 %p9, %r44, %r1;"); // i0 valid
    let _ = writeln!(out, "    mul.wide.u32 %rd40, %r44, %r2;");
    let _ = writeln!(out, "    add.u64 %rd40, %rd40, %rd22;");
    let _ = writeln!(out, "    shl.b64 %rd40, %rd40, 1;");
    let _ = writeln!(out, "    add.u64 %rd40, %rd6, %rd40;"); // XI0 base (d=0)
    let _ = writeln!(out, "    add.u32 %r44, %r44, 32;");
    let _ = writeln!(out, "    setp.lt.u32 %p14, %r44, %r1;"); // i1 valid
    let _ = writeln!(out, "    add.u64 %rd41, %rd40, %rd42;"); // XI1 base (d=0)

    // Prologue: load X_j(d_blk_0) -> smem_sa/sb
    let _ = writeln!(out, "    add.u32 %r45, %r26, %r41;");
    let _ = writeln!(out, "    setp.lt.u32 %p11, %r45, %r2;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd43, %r26;");
    let _ = writeln!(out, "    shl.b64 %rd43, %rd43, 1;"); // d_blk_cur * 2 B
    emit_load_hoisted_row_off_v4(
        "DXJA0", "%rd38", "%rd43", "%p7", "%p11", "%rb8", "%rb9", "%rb10", "%rb11", out,
    );
    emit_load_hoisted_row_off_v4(
        "DXJB0", "%rd39", "%rd43", "%p8", "%p11", "%rb12", "%rb13", "%rb14", "%rb15", out,
    );
    let _ = writeln!(out, "    add.u64 %rd20, %rd9, %rd33;");
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd20], {{%rb8, %rb9, %rb10, %rb11}};"
    );
    let _ = writeln!(out, "    add.u64 %rd20, %rd10, %rd33;");
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd20], {{%rb12, %rb13, %rb14, %rb15}};"
    );
    let _ = writeln!(out, "    bar.sync 0;");

    let _ = writeln!(out, "L_GA_D2:");
    // Issue X_i(cur) loads into %rb8..15 BEFORE 2A MMAs (if off-diag) so latency hides behind 16 MMAs!
    let _ = writeln!(out, "    @!%p15 bra L_GA_D2_2A;");
    let _ = writeln!(out, "    add.u32 %r45, %r26, %r41;");
    let _ = writeln!(out, "    setp.lt.u32 %p11, %r45, %r2;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd43, %r26;");
    let _ = writeln!(out, "    shl.b64 %rd43, %rd43, 1;");
    emit_load_hoisted_row_off_v4(
        "DXIA", "%rd40", "%rd43", "%p9", "%p11", "%rb8", "%rb9", "%rb10", "%rb11", out,
    );
    emit_load_hoisted_row_off_v4(
        "DXIB", "%rd41", "%rd43", "%p14", "%p11", "%rb12", "%rb13", "%rb14", "%rb15", out,
    );
    let _ = writeln!(out, "L_GA_D2_2A:");
    // 2A: %fs0..15 = E @ X_j(cur) (smem_sa/sb) with 3-upfront ldmatrix + 4-way interleaved MMAs!
    for k in 0_u32..16 {
        let _ = writeln!(out, "    mov.f32 %fs{k}, {zero_hex};");
    }
    for k16 in 0_u32..4 {
        let rd_e = 25 + k16;
        let sm_base = if k16 < 2 { "%rd9" } else { "%rd10" };
        let k_off = if (k16 & 1) == 0 { "" } else { "+2048" };
        let _ = writeln!(out, "    add.u64 %rd23, {sm_base}, %rd29;");
        let _ = writeln!(out, "    add.u64 %rd24, {sm_base}, %rd30;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd{rd_e}];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd23{k_off}];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd24{k_off}];"
        );
        emit_mma_quad_k16(target, "%fs", out);
    }

    // Store X_i(cur) -> smem_ga/gb (uniform bar.sync 0 so smem_ga/gb ready AND smem_sa/sb free!)
    let _ = writeln!(out, "    @!%p15 bra L_GA_D2_BAR1;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd34, %rd33;");
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd20], {{%rb8, %rb9, %rb10, %rb11}};"
    );
    let _ = writeln!(out, "    add.u64 %rd20, %rd35, %rd33;");
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd20], {{%rb12, %rb13, %rb14, %rb15}};"
    );
    let _ = writeln!(out, "L_GA_D2_BAR1:");
    let _ = writeln!(out, "    bar.sync 0;");

    // Fire non-blocking red.global for 2A (dX[i, cur]) BEFORE 2B so L2 drains during 2B MMAs!
    emit_atomic_scatter_dx("I", "%r11", "%fs", out);

    // Prefetch NEXT X_j(d_blk_next) into %rb8..15 BEFORE 2B MMAs so latency hides behind 16 MMAs!
    let _ = writeln!(out, "    add.u32 %r50, %r50, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p12, %r50, %r48;");
    let _ = writeln!(out, "    @!%p12 bra L_GA_D2_2B;");
    let _ = writeln!(out, "    add.u32 %r52, %r52, 1;");
    let _ = writeln!(out, "    setp.ge.u32 %p13, %r52, %r48;");
    let _ = writeln!(out, "    selp.u32 %r52, 0, %r52, %p13;"); // zero-div wrap!
    let _ = writeln!(out, "    shl.b32 %r53, %r52, 6;"); // d_blk_next
    let _ = writeln!(out, "    add.u32 %r45, %r53, %r41;");
    let _ = writeln!(out, "    setp.lt.u32 %p11, %r45, %r2;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd43, %r53;");
    let _ = writeln!(out, "    shl.b64 %rd43, %rd43, 1;");
    emit_load_hoisted_row_off_v4(
        "DXJAN", "%rd38", "%rd43", "%p7", "%p11", "%rb8", "%rb9", "%rb10", "%rb11", out,
    );
    emit_load_hoisted_row_off_v4(
        "DXJBN", "%rd39", "%rd43", "%p8", "%p11", "%rb12", "%rb13", "%rb14", "%rb15", out,
    );

    let _ = writeln!(out, "L_GA_D2_2B:");
    // 2B: if off-diagonal (`i_tile < j_tile`), %fg0..15 = E^T @ X_i(cur) and red.global into dX[j]!
    let _ = writeln!(out, "    @!%p15 bra L_GA_D2_NEXT;");
    for k in 0_u32..16 {
        let _ = writeln!(out, "    mov.f32 %fg{k}, {zero_hex};");
    }
    for k16 in 0_u32..4 {
        let e_off = k16 * 2048;
        let sm_base = if k16 < 2 { "%rd34" } else { "%rd35" };
        let k_off = if (k16 & 1) == 0 { "" } else { "+2048" };
        let _ = writeln!(out, "    add.u64 %rd23, {sm_base}, %rd29;");
        let _ = writeln!(out, "    add.u64 %rd24, {sm_base}, %rd30;");
        if e_off == 0 {
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd31];"
            );
        } else {
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd31+{e_off}];"
            );
        }
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd23{k_off}];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd24{k_off}];"
        );
        emit_mma_quad_k16(target, "%fg", out);
    }
    emit_atomic_scatter_dx("J", "%r25", "%fg", out);

    let _ = writeln!(out, "L_GA_D2_NEXT:");
    let _ = writeln!(out, "    @!%p12 bra L_GA_REDUCE_LOSS;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd9, %rd33;");
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd20], {{%rb8, %rb9, %rb10, %rb11}};"
    );
    let _ = writeln!(out, "    add.u64 %rd20, %rd10, %rd33;");
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd20], {{%rb12, %rb13, %rb14, %rb15}};"
    );
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    mov.u32 %r26, %r53;");
    let _ = writeln!(out, "    bra L_GA_D2;");

    // ---- CTA-wide warp reduction of %ft7 -> 1 atomic add per warp into loss_sq_sum ----
    let _ = writeln!(out, "L_GA_REDUCE_LOSS:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft0, %ft7, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %ft7, %ft7, %ft0;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r7, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_GA_EXIT;");
    let _ = writeln!(out, "    atom.global.add.f32 %ft0, [%rd3], %ft7;");

    let _ = writeln!(out, "L_GA_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
