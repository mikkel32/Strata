//! Milestone 34 — Zero-Materialization High-AI `64 x 64` 8-Warp Tiled Tensor Core Gram Anchoring.
//!
//! Computes BOTH exact Gram Anchoring loss:
//!   `L_gram = mean_{b,i,j} (G_S_tilde[b, i, j] - G_G_tilde[b, i, j])^2`
//! AND exact unscaled normalized-feature gradient:
//!   `dX_S_hat[b, i, :] = sum_j ((G_S_tilde[b,i,j] - G_G_tilde[b,i,j]) * M[b,i,j]) * X_S_hat[b, j, :]`
//! in ONE single Tensor Core `mma.sync` kernel launch with **ZERO `[B, N, N]` HBM allocation**!
//!
//! Architecture (`64 x 64` Gram tiles, `8` warps = `256` threads, `16.0 KiB` XOR-swizzled SRAM):
//! - Grid: `(ceil(N / 64), B, 1)`, Block: `(256, 1, 1)` (`4 x 2` warps; each owns `16_i x 32_j`).
//! - Sub-phase 1: `G_S[64,64]` & `G_G[64,64]` over `d_blk += 32` (`smem_a[4096]` + `smem_b[4096]`,
//!   EXACTLY 1 `v4.b32` load per thread!) -> unscaled `E_tile[64,64]` in `smem_e[8192]`.
//! - Sub-phase 2: `dX_S_hat[64, 64] += E_tile[64, 64] @ X_S_hat[64, 64]` over `d_blk += 64`
//!   (reusing `smem_a`+`smem_b` as `[64, 64]` half = `8 KiB`), cutting HBM traffic by `2x` and
//!   barriers by `4x` vs `32 x 32`!
//! - Final scaling `4.0 / (B * N^2)` and L2-normalization Jacobian run in-place in FP32 via
//!   `strata_rt_l2_norm_bwd_rows(..., x_is_raw=1)` (strict `O(B * N * D)` VRAM at 512px–1024px!).

use std::fmt::Write;

use crate::emit_flash_attn_tc::{emit_mma_k16, emit_pack_half2};
use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing the M34 Tiled TC Gram Anchoring kernel.
pub fn emit_gram_anchoring_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_gram_anchoring_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M34 Gram Anchoring kernels (`strata_rt_gram_anchoring_tc_fwd_bwd`).
pub(crate) fn emit_gram_anchoring_kernels(target: PtxTarget, out: &mut String) {
    emit_gram_anchoring_tc_fwd_bwd(target, out);
}

/// Cooperative load of `[64 rows x 32 halfs]` (`4096 B`) from `base_rd + (row_base + r)*D*2 + d_blk*2`
/// into XOR-swizzled `smem_dst_rd` (`4096 B`, stride 64 B, swizzle `chunk ^ (row & 3)`).
/// `256` threads -> EXACTLY ONE 128-bit `v4.b32` (`8` halfs) per thread!
#[allow(clippy::too_many_arguments)]
fn emit_load_64x32_half(
    tag: &str,
    base_rd: &str,
    row_base_r: &str,
    d_blk_r: &str,
    n_r: &str,
    d_r: &str,
    tid_r: &str,
    smem_dst_rd: &str,
    out: &mut String,
) {
    let _ = writeln!(out, "    shr.u32 %r40, {tid_r}, 2;"); // row 0..63
    let _ = writeln!(out, "    and.b32 %r41, {tid_r}, 3;"); // chunk 0..3
    let _ = writeln!(out, "    and.b32 %r42, %r40, 3;");
    let _ = writeln!(out, "    xor.b32 %r42, %r41, %r42;");
    let _ = writeln!(out, "    shl.b32 %r43, %r40, 6;");
    let _ = writeln!(out, "    shl.b32 %r42, %r42, 4;");
    let _ = writeln!(out, "    add.u32 %r43, %r43, %r42;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r43;");
    let _ = writeln!(out, "    add.u64 %rd20, {smem_dst_rd}, %rd20;");

    let _ = writeln!(out, "    add.u32 %r44, {row_base_r}, %r40;");
    let _ = writeln!(out, "    shl.b32 %r45, %r41, 3;");
    let _ = writeln!(out, "    add.u32 %r45, {d_blk_r}, %r45;");
    let _ = writeln!(out, "    setp.lt.u32 %p10, %r44, {n_r};");
    let _ = writeln!(out, "    setp.lt.u32 %p11, %r45, {d_r};");
    let _ = writeln!(out, "    and.pred %p10, %p10, %p11;");
    let _ = writeln!(out, "    @!%p10 bra L_GLZ_{tag};");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r44, {d_r};");
    let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r45;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd21, %rd22;");
    let _ = writeln!(out, "    shl.b64 %rd21, %rd21, 1;");
    let _ = writeln!(out, "    add.u64 %rd21, {base_rd}, %rd21;");
    let _ = writeln!(
        out,
        "    ld.global.v4.b32 {{%rb12, %rb13, %rb14, %rb15}}, [%rd21];"
    );
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd20], {{%rb12, %rb13, %rb14, %rb15}};"
    );
    let _ = writeln!(out, "    bra L_GLD_{tag};");
    let _ = writeln!(out, "L_GLZ_{tag}:");
    let _ = writeln!(out, "    mov.b32 %rb12, 0;");
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd20], {{%rb12, %rb12, %rb12, %rb12}};"
    );
    let _ = writeln!(out, "L_GLD_{tag}:");
}

/// Cooperative load of `[32 rows x 64 halfs]` (`4096 B`, stride 128 B, swizzle `chunk ^ (row & 7)`)
/// using 256 threads (1 `v4.b32` = 8 halfs per thread!).
#[allow(clippy::too_many_arguments)]
fn emit_load_32x64_half(
    tag: &str,
    base_rd: &str,
    row_base_r: &str,
    row_off: u32,
    d_blk_r: &str,
    n_r: &str,
    d_r: &str,
    tid_r: &str,
    smem_dst_rd: &str,
    out: &mut String,
) {
    let _ = writeln!(out, "    shr.u32 %r40, {tid_r}, 3;"); // row 0..31
    let _ = writeln!(out, "    and.b32 %r41, {tid_r}, 7;"); // chunk 0..7
    let _ = writeln!(out, "    and.b32 %r42, %r40, 7;");
    let _ = writeln!(out, "    xor.b32 %r42, %r41, %r42;");
    let _ = writeln!(out, "    shl.b32 %r43, %r40, 7;");
    let _ = writeln!(out, "    shl.b32 %r42, %r42, 4;");
    let _ = writeln!(out, "    add.u32 %r43, %r43, %r42;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r43;");
    let _ = writeln!(out, "    add.u64 %rd20, {smem_dst_rd}, %rd20;");

    let _ = writeln!(out, "    add.u32 %r44, {row_base_r}, %r40;");
    if row_off > 0 {
        let _ = writeln!(out, "    add.u32 %r44, %r44, {row_off};");
    }
    let _ = writeln!(out, "    shl.b32 %r45, %r41, 3;");
    let _ = writeln!(out, "    add.u32 %r45, {d_blk_r}, %r45;");
    let _ = writeln!(out, "    setp.lt.u32 %p10, %r44, {n_r};");
    let _ = writeln!(out, "    setp.lt.u32 %p11, %r45, {d_r};");
    let _ = writeln!(out, "    and.pred %p10, %p10, %p11;");
    let _ = writeln!(out, "    @!%p10 bra L_GLZ_{tag};");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r44, {d_r};");
    let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r45;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd21, %rd22;");
    let _ = writeln!(out, "    shl.b64 %rd21, %rd21, 1;");
    let _ = writeln!(out, "    add.u64 %rd21, {base_rd}, %rd21;");
    let _ = writeln!(
        out,
        "    ld.global.v4.b32 {{%rb12, %rb13, %rb14, %rb15}}, [%rd21];"
    );
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd20], {{%rb12, %rb13, %rb14, %rb15}};"
    );
    let _ = writeln!(out, "    bra L_GLD_{tag};");
    let _ = writeln!(out, "L_GLZ_{tag}:");
    let _ = writeln!(out, "    mov.b32 %rb12, 0;");
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd20], {{%rb12, %rb12, %rb12, %rb12}};"
    );
    let _ = writeln!(out, "L_GLD_{tag}:");
}

/// Zero-Materialization High-AI `64 x 64` 8-Warp Tiled Tensor Core Gram Anchoring Kernel.
/// Grid: `(ceil(N / 64), B, 1)`, Block: `(256, 1, 1)`. Total SRAM: `16,384 B` (`16.0 KiB`).
fn emit_gram_anchoring_tc_fwd_bwd(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M34 Zero-Materialization 64x64 8-Warp TC Gram Anchoring (target={})",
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
    let _ = writeln!(out, "    .reg .u32 %r<52>;");
    let _ = writeln!(out, "    .reg .b32 %rb<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<36>;");
    // 8 warps (4x2): each owns 16_i x 32_j = 4 m16n8 = 16 f32 accs!
    let _ = writeln!(out, "    .reg .f32 %fs<16>;");
    let _ = writeln!(out, "    .reg .f32 %fg<16>;");
    let _ = writeln!(out, "    .reg .f32 %ft<8>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_a[4096];"); // 64x32 or 32x64 half
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_b[4096];"); // 64x32 or 32x64 half
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_e[8192];"); // 64x64 half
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
    let _ = writeln!(out, "    shr.u32 %r8, %r6, 1;"); // warp_m 0..3 (rows 16*warp_m)
    let _ = writeln!(out, "    and.b32 %r9, %r6, 1;"); // warp_n 0..1 (cols 32*warp_n)
    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r11, %r10, 6;"); // i_base = i_tile * 64
    let _ = writeln!(out, "    mov.u32 %r12, %ctaid.y;"); // batch b
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r12, %r0;");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r11, %r1;");
    let _ = writeln!(out, "    or.pred %p0, %p0, %p1;");
    let _ = writeln!(out, "    @%p0 bra L_GA_EXIT;");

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

    // ---- Precompute ldmatrix offsets for Sub-phase 1 (64x32 half, stride 64B, swizzle c^(r&3)) ----
    // A: warp_m*16 + (lane&15) -> %rd12 (k0..15), %rd13 (k16..31)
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

    // B (for A @ B^T): warp_n*32 + n_half*16 + (lane&15)
    // n_half=0: %rd14 (k0..15), %rd15 (k16..31); n_half=1: %rd14+1024, %rd15+1024 (16 rows * 64B = 1024B, row&3 invariant!)
    let _ = writeln!(out, "    shl.b32 %r14, %r9, 5;"); // warp_n * 32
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
    // E_tile in smem_e: 4 k16 chunks -> %rd25..%rd28!
    let _ = writeln!(out, "    shl.b32 %r14, %r8, 4;");
    let _ = writeln!(out, "    and.b32 %r15, %r7, 15;");
    let _ = writeln!(out, "    add.u32 %r15, %r14, %r15;"); // r_e (0..63)
    let _ = writeln!(out, "    and.b32 %r17, %r15, 7;"); // r_e & 7
    let _ = writeln!(out, "    shl.b32 %r19, %r15, 7;"); // r_e * 128
    let _ = writeln!(out, "    shr.u32 %r16, %r7, 4;"); // 0..1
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

    // X_S_hat[32x64] in smem_a (j0..31) & smem_b (j32..63) for ldmatrix.x4.trans:
    // For k_half_in_32 (0 = rows 0..15, +2048 = rows 16..31 since 16*128=2048 and row&7 invariant!)
    // n_half=0 (cols warp_n*32+0..15): %rd29; n_half=1 (cols warp_n*32+16..31): %rd30!
    let _ = writeln!(out, "    and.b32 %r15, %r7, 7;");
    let _ = writeln!(out, "    shr.u32 %r16, %r7, 4;");
    let _ = writeln!(out, "    shl.b32 %r16, %r16, 3;");
    let _ = writeln!(out, "    add.u32 %r15, %r15, %r16;"); // k_row 0..15
    let _ = writeln!(out, "    shr.u32 %r16, %r7, 3;");
    let _ = writeln!(out, "    and.b32 %r16, %r16, 1;"); // c_sub 0..1
    let _ = writeln!(out, "    shl.b32 %r17, %r9, 2;"); // warp_n * 4
    let _ = writeln!(out, "    add.u32 %r16, %r17, %r16;"); // chunk_lo (0..1 or 4..5)
    let _ = writeln!(out, "    and.b32 %r17, %r15, 7;");
    let _ = writeln!(out, "    xor.b32 %r18, %r16, %r17;");
    let _ = writeln!(out, "    shl.b32 %r19, %r15, 7;");
    let _ = writeln!(out, "    shl.b32 %r18, %r18, 4;");
    let _ = writeln!(out, "    add.u32 %r18, %r19, %r18;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd29, %r18;"); // n_half=0 offset within 32x64
    let _ = writeln!(out, "    add.u32 %r16, %r16, 2;"); // chunk_hi (2..3 or 6..7)
    let _ = writeln!(out, "    xor.b32 %r18, %r16, %r17;");
    let _ = writeln!(out, "    shl.b32 %r18, %r18, 4;");
    let _ = writeln!(out, "    add.u32 %r18, %r19, %r18;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd30, %r18;"); // n_half=1 offset within 32x64

    // Lane coordinates within 16x32 warp tile
    let _ = writeln!(out, "    shr.u32 %r20, %r7, 2;"); // group 0..7
    let _ = writeln!(out, "    and.b32 %r21, %r7, 3;"); // t_in_grp 0..3
    let _ = writeln!(out, "    shl.b32 %r22, %r8, 4;");
    let _ = writeln!(out, "    add.u32 %r22, %r22, %r20;"); // local_row0 (0..63)
    let _ = writeln!(out, "    shl.b32 %r23, %r9, 5;"); // warp_n * 32
    let _ = writeln!(out, "    shl.b32 %r24, %r21, 1;");
    let _ = writeln!(out, "    add.u32 %r23, %r23, %r24;"); // local_col0 (0..63)

    let _ = writeln!(out, "    mov.f32 %ft7, {zero_hex};");

    // Outer loop over j_base = 0, 64, 128, ..., N
    let _ = writeln!(out, "    mov.u32 %r25, 0;");
    let _ = writeln!(out, "L_GA_JLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r25, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_GA_REDUCE_LOSS;");

    for k in 0_u32..16 {
        let _ = writeln!(out, "    mov.f32 %fs{k}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fg{k}, {zero_hex};");
    }

    // ---- SUB-PHASE 1: G_S[64,64] & G_G[64,64] over d_blk = 0, 32, ..., D ----
    let _ = writeln!(out, "    mov.u32 %r26, 0;");
    let _ = writeln!(out, "L_GA_D1:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r26, %r2;");
    let _ = writeln!(out, "    @%p1 bra L_GA_DIFF;");

    emit_load_64x32_half(
        "SA", "%rd6", "%r11", "%r26", "%r1", "%r2", "%r5", "%rd9", out,
    );
    emit_load_64x32_half(
        "SB", "%rd6", "%r25", "%r26", "%r1", "%r2", "%r5", "%rd10", out,
    );
    let _ = writeln!(out, "    bar.sync 0;");

    for k16 in 0_u32..2 {
        let ra = 12 + k16;
        let rb = 14 + k16;
        let _ = writeln!(out, "    add.u64 %rd23, %rd9, %rd{ra};");
        let _ = writeln!(out, "    add.u64 %rd24, %rd10, %rd{rb};");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd23];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd24];"
        );
        emit_mma_k16(
            target, "%fs0", "%fs1", "%fs2", "%fs3", "%rb0", "%rb1", "%rb2", "%rb3", "%rb4", "%rb6",
            out,
        );
        emit_mma_k16(
            target, "%fs4", "%fs5", "%fs6", "%fs7", "%rb0", "%rb1", "%rb2", "%rb3", "%rb5", "%rb7",
            out,
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd24+1024];"
        );
        emit_mma_k16(
            target, "%fs8", "%fs9", "%fs10", "%fs11", "%rb0", "%rb1", "%rb2", "%rb3", "%rb4",
            "%rb6", out,
        );
        emit_mma_k16(
            target, "%fs12", "%fs13", "%fs14", "%fs15", "%rb0", "%rb1", "%rb2", "%rb3", "%rb5",
            "%rb7", out,
        );
    }
    let _ = writeln!(out, "    bar.sync 0;");

    emit_load_64x32_half(
        "GA", "%rd7", "%r11", "%r26", "%r1", "%r2", "%r5", "%rd9", out,
    );
    emit_load_64x32_half(
        "GB", "%rd7", "%r25", "%r26", "%r1", "%r2", "%r5", "%rd10", out,
    );
    let _ = writeln!(out, "    bar.sync 0;");

    for k16 in 0_u32..2 {
        let ra = 12 + k16;
        let rb = 14 + k16;
        let _ = writeln!(out, "    add.u64 %rd23, %rd9, %rd{ra};");
        let _ = writeln!(out, "    add.u64 %rd24, %rd10, %rd{rb};");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd23];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd24];"
        );
        emit_mma_k16(
            target, "%fg0", "%fg1", "%fg2", "%fg3", "%rb0", "%rb1", "%rb2", "%rb3", "%rb4", "%rb6",
            out,
        );
        emit_mma_k16(
            target, "%fg4", "%fg5", "%fg6", "%fg7", "%rb0", "%rb1", "%rb2", "%rb3", "%rb5", "%rb7",
            out,
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd24+1024];"
        );
        emit_mma_k16(
            target, "%fg8", "%fg9", "%fg10", "%fg11", "%rb0", "%rb1", "%rb2", "%rb3", "%rb4",
            "%rb6", out,
        );
        emit_mma_k16(
            target, "%fg12", "%fg13", "%fg14", "%fg15", "%rb0", "%rb1", "%rb2", "%rb3", "%rb5",
            "%rb7", out,
        );
    }
    let _ = writeln!(out, "    bar.sync 0;");

    let _ = writeln!(out, "    add.u32 %r26, %r26, 32;");
    let _ = writeln!(out, "    bra L_GA_D1;");

    // ---- In-Register Diff, Optional Positive Clamp, Loss Accum & Pack Unscaled E[64,64] -> smem_e ----
    let _ = writeln!(out, "L_GA_DIFF:");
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
            // Write into smem_e (stride 128B, swizzle (warp_n*4 + n_sub) ^ (local_row & 7))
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
    let _ = writeln!(out, "    bar.sync 0;");

    // ---- SUB-PHASE 2: dX_S_hat[64, 64] += E[64, 64] @ X_S_hat[64, 64] over d_blk += 64 ----
    // Reuses %fs0..15 as accumulators (zero extra registers -> 0 spills!)
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r4, 0;");
    let _ = writeln!(out, "    @%p1 bra L_GA_JNEXT;");

    let _ = writeln!(out, "    mov.u32 %r26, 0;");
    let _ = writeln!(out, "L_GA_D2:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r26, %r2;");
    let _ = writeln!(out, "    @%p1 bra L_GA_JNEXT;");

    // Load X_S_hat[j_base..+32, d_blk..+64] -> smem_a, [j_base+32..+64, d_blk..+64] -> smem_b!
    emit_load_32x64_half(
        "DXA", "%rd6", "%r25", 0, "%r26", "%r1", "%r2", "%r5", "%rd9", out,
    );
    emit_load_32x64_half(
        "DXB", "%rd6", "%r25", 32, "%r26", "%r1", "%r2", "%r5", "%rd10", out,
    );
    let _ = writeln!(out, "    bar.sync 0;");

    for k in 0_u32..16 {
        let _ = writeln!(out, "    mov.f32 %fs{k}, {zero_hex};");
    }
    // 4 K16 steps across 64 rows: k16=0,1 read smem_a (+0/+2048); k16=2,3 read smem_b (+0/+2048)
    for k16 in 0_u32..4 {
        let rd_e = 25 + k16;
        let sm_base = if k16 < 2 { "%rd9" } else { "%rd10" };
        let k_off = if (k16 & 1) == 0 { "" } else { "+2048" };
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd{rd_e}];"
        );
        let _ = writeln!(out, "    add.u64 %rd23, {sm_base}, %rd29;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd23{k_off}];"
        );
        emit_mma_k16(
            target, "%fs0", "%fs1", "%fs2", "%fs3", "%rb0", "%rb1", "%rb2", "%rb3", "%rb4", "%rb6",
            out,
        );
        emit_mma_k16(
            target, "%fs4", "%fs5", "%fs6", "%fs7", "%rb0", "%rb1", "%rb2", "%rb3", "%rb5", "%rb7",
            out,
        );
        let _ = writeln!(out, "    add.u64 %rd24, {sm_base}, %rd30;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd24{k_off}];"
        );
        emit_mma_k16(
            target, "%fs8", "%fs9", "%fs10", "%fs11", "%rb0", "%rb1", "%rb2", "%rb3", "%rb4",
            "%rb6", out,
        );
        emit_mma_k16(
            target, "%fs12", "%fs13", "%fs14", "%fs15", "%rb0", "%rb1", "%rb2", "%rb3", "%rb5",
            "%rb7", out,
        );
    }

    // Accumulate %fs0..15 into dx_b[i, d_blk..+64] (exclusive CTA ownership -> ZERO atomics!)
    for n_sub in 0_u32..4 {
        let base_acc = n_sub * 4;
        let col_add = n_sub * 8;
        for hr in 0_u32..2 {
            let row_add = hr * 8;
            let fa = base_acc + hr * 2;
            let fb = fa + 1;
            let tag = format!("N{n_sub}_H{hr}");
            let _ = writeln!(out, "    add.u32 %r27, %r22, {row_add};");
            let _ = writeln!(out, "    add.u32 %r28, %r11, %r27;");
            let _ = writeln!(out, "    setp.lt.u32 %p3, %r28, %r1;");
            let _ = writeln!(out, "    @!%p3 bra L_GA_ST_{tag};");
            let _ = writeln!(out, "    add.u32 %r29, %r23, {col_add};");
            let _ = writeln!(out, "    add.u32 %r29, %r26, %r29;");
            let _ = writeln!(out, "    setp.lt.u32 %p4, %r29, %r2;");
            let _ = writeln!(out, "    @!%p4 bra L_GA_ST_{tag};");
            let _ = writeln!(out, "    mul.wide.u32 %rd23, %r28, %r2;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd24, %r29;");
            let _ = writeln!(out, "    add.u64 %rd23, %rd23, %rd24;");
            let _ = writeln!(out, "    shl.b64 %rd23, %rd23, 2;");
            let _ = writeln!(out, "    add.u64 %rd23, %rd8, %rd23;");
            let _ = writeln!(out, "    ld.global.v2.f32 {{%ft0, %ft1}}, [%rd23];");
            let _ = writeln!(out, "    add.f32 %ft0, %ft0, %fs{fa};");
            let _ = writeln!(out, "    add.f32 %ft1, %ft1, %fs{fb};");
            let _ = writeln!(out, "    st.global.v2.f32 [%rd23], {{%ft0, %ft1}};");
            let _ = writeln!(out, "L_GA_ST_{tag}:");
        }
    }
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r26, %r26, 64;");
    let _ = writeln!(out, "    bra L_GA_D2;");

    let _ = writeln!(out, "L_GA_JNEXT:");
    let _ = writeln!(out, "    add.u32 %r25, %r25, 64;");
    let _ = writeln!(out, "    bra L_GA_JLOOP;");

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
