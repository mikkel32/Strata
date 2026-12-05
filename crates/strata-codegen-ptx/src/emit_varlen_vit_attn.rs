//! Milestone 33 — Packed Varlen Block-Diagonal Bidirectional TC FlashAttention-2 (`D_head = 64`)
//! with Fused In-Register 2D Axial RoPE (Forward + Backward Prep + 5-MMA LSE-Recomputed Backward).
//!
//! Architecture:
//! - Zero-padding Jagged `[TotalTokens, H, 64]` packing across heterogeneous global (e.g. 201 tok)
//!   and local (e.g. 41 tok) crops via CSR `cu_seqlens` + zero-waste `tile_map [N_tiles, 2]`.
//! - **Fused 2D Axial RoPE** applied directly in registers during cooperative `Q` and `K` tile loads
//!   (identity rotation when `coords[tok].y < -500.0` for `[CLS]` + register tokens; exact `(y, x)`
//!   axial rotation on dims `0..31` / `32..63` for patches — arbitrary resolution, ZERO extra HBM!).
//! - **5-MMA Tensor Core Backward** (`strata_rt_varlen_vit_attn_tc_bwd_d64`, `29.0 KiB` SRAM,
//!   `0` spills across `sm_75`/`sm_80`/`sm_90`) fuses exact inverse 2D Axial RoPE `R(-theta)`
//!   directly into `dQ` and `dK` register epilogues!

use std::fmt::Write;

use crate::emit_flash_attn_tc::{emit_mma_k16, emit_pack_half2};
use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M33 Varlen TC FlashAttn-2 + 2D Axial RoPE kernels.
pub fn emit_varlen_vit_attn_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_varlen_vit_attn_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M33 Varlen ViT Attention kernels (`fwd_d64`, `bwd_prep`, `bwd_d64`).
pub(crate) fn emit_varlen_vit_attn_kernels(target: PtxTarget, out: &mut String) {
    emit_varlen_vit_attn_tc_fwd_d64(target, out);
    out.push('\n');
    emit_varlen_vit_attn_bwd_prep(target, out);
    out.push('\n');
    emit_varlen_vit_attn_tc_bwd_d64(target, out);
}

/// Unpack one `.b32` half2 (`f16x2` on `sm_75`, `bf16x2` on `sm_80`/`sm_90`) into `(f_lo, f_hi)`.
/// Uses `%rh0, %rh1`, and `%r39` on `sm_80`/`sm_90`.
fn emit_unpack_half2(
    target: PtxTarget,
    src_b32: &str,
    f_lo: &str,
    f_hi: &str,
    tmp_r: &str,
    out: &mut String,
) {
    let _ = writeln!(out, "    mov.b32 {{%rh0, %rh1}}, {src_b32};");
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cvt.u32.u16 {tmp_r}, %rh0;");
        let _ = writeln!(out, "    shl.b32 {tmp_r}, {tmp_r}, 16;");
        let _ = writeln!(out, "    mov.b32 {f_lo}, {tmp_r};");
        let _ = writeln!(out, "    cvt.u32.u16 {tmp_r}, %rh1;");
        let _ = writeln!(out, "    shl.b32 {tmp_r}, {tmp_r}, 16;");
        let _ = writeln!(out, "    mov.b32 {f_hi}, {tmp_r};");
    } else {
        let _ = writeln!(out, "    cvt.f32.f16 {f_lo}, %rh0;");
        let _ = writeln!(out, "    cvt.f32.f16 {f_hi}, %rh1;");
    }
}

/// Cooperative 128-bit load of `rows x 64` half tile from `[TotalTokens, H, 64]` starting at
/// `seq_start + base_row_r` (with `crop_len` bounds check) into XOR-swizzled `smem_base_rd`,
/// optionally applying **fused in-register 2D Axial RoPE**!
///
/// Scratch: `%r28..%r39`, `%rd20..%rd25`, `%p10..%p12`, `%rb20..%rb23`, `%ft4..%ft11`, `%rh0..%rh1`.
#[allow(clippy::too_many_arguments)]
fn emit_coop_load_varlen_d64(
    target: PtxTarget,
    tag: &str,
    rows: u32,
    apply_rope: bool,
    g_head_base_rd: &str,
    row_stride_bytes_rd: &str,
    seq_start_r: &str,
    base_row_r: &str,
    crop_len_r: &str,
    coords_rd: &str,
    inv_freq_rd: &str,
    smem_base_rd: &str,
    out: &mut String,
) {
    let passes = rows / 16; // 4 for 64x64, 2 for 32x64
    let sentinel_check = ptx_f32_hex(-500.0);

    // %r28 = tid >> 3 (0..15), %r29 = tid & 7 (chunk 0..7)
    let _ = writeln!(out, "    shr.u32 %r28, %r3, 3;");
    let _ = writeln!(out, "    and.b32 %r29, %r3, 7;");
    // Precompute frequency base index for this thread's chunk:
    // chunk < 4 -> Y axis (f_base = chunk * 4), chunk >= 4 -> X axis (f_base = (chunk - 4) * 4)
    if apply_rope {
        let _ = writeln!(out, "    and.b32 %r34, %r29, 3;");
        let _ = writeln!(out, "    shl.b32 %r34, %r34, 2;"); // f_base in 0..12
        let _ = writeln!(out, "    setp.ge.u32 %p12, %r29, 4;"); // is_x_axis
    }

    for pass in 0..passes {
        let row_add = pass * 16;
        if row_add == 0 {
            let _ = writeln!(out, "    mov.u32 %r30, %r28;");
        } else {
            let _ = writeln!(out, "    add.u32 %r30, %r28, {row_add};");
        }
        // XOR-swizzled shared address: local_row * 128 + ((chunk ^ (local_row & 7)) * 16)
        let _ = writeln!(out, "    and.b32 %r31, %r30, 7;");
        let _ = writeln!(out, "    xor.b32 %r31, %r29, %r31;");
        let _ = writeln!(out, "    shl.b32 %r32, %r30, 7;");
        let _ = writeln!(out, "    shl.b32 %r31, %r31, 4;");
        let _ = writeln!(out, "    add.u32 %r32, %r32, %r31;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r32;");
        let _ = writeln!(out, "    add.u64 %rd20, {smem_base_rd}, %rd20;");

        let _ = writeln!(out, "    add.u32 %r33, {base_row_r}, %r30;"); // rel_row
        let _ = writeln!(out, "    setp.lt.u32 %p10, %r33, {crop_len_r};");
        let _ = writeln!(out, "    @!%p10 bra L_VL_{tag}_Z{pass};");

        // tok_idx = seq_start + rel_row
        let _ = writeln!(out, "    add.u32 %r35, {seq_start_r}, %r33;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd21, %r35;");
        let _ = writeln!(out, "    mul.lo.u64 %rd21, %rd21, {row_stride_bytes_rd};");
        let _ = writeln!(out, "    shl.b32 %r36, %r29, 4;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r36;");
        let _ = writeln!(out, "    add.u64 %rd21, %rd21, %rd22;");
        let _ = writeln!(out, "    add.u64 %rd21, {g_head_base_rd}, %rd21;");
        let _ = writeln!(
            out,
            "    ld.global.v4.b32 {{%rb20, %rb21, %rb22, %rb23}}, [%rd21];"
        );

        if apply_rope {
            // Load coords[tok_idx] = (ny, nx); skip rotation if ny < -500.0 (CLS / registers!)
            let _ = writeln!(out, "    mul.wide.u32 %rd23, %r35, 8;");
            let _ = writeln!(out, "    add.u64 %rd23, {coords_rd}, %rd23;");
            let _ = writeln!(out, "    ld.global.v2.f32 {{%ft4, %ft5}}, [%rd23];");
            let _ = writeln!(out, "    setp.lt.f32 %p11, %ft4, {sentinel_check};");
            let _ = writeln!(out, "    @%p11 bra L_VL_{tag}_ST{pass};");
            let _ = writeln!(out, "    selp.f32 %ft4, %ft5, %ft4, %p12;"); // coord = is_x ? nx : ny
            let _ = writeln!(out, "    mul.wide.u32 %rd24, %r34, 4;");
            let _ = writeln!(out, "    add.u64 %rd24, {inv_freq_rd}, %rd24;");
            for p in 0_u32..4 {
                let rb = format!("%rb{}", 20 + p);
                emit_unpack_half2(target, &rb, "%ft6", "%ft7", "%r39", out);
                let _ = writeln!(out, "    ld.global.f32 %ft8, [%rd24+{}];", p * 4);
                let _ = writeln!(out, "    mul.f32 %ft8, %ft4, %ft8;"); // theta
                let _ = writeln!(out, "    sin.approx.f32 %ft9, %ft8;"); // sin
                let _ = writeln!(out, "    cos.approx.f32 %ft10, %ft8;"); // cos
                // y0 = x0*cos - x1*sin; y1 = x0*sin + x1*cos
                let _ = writeln!(out, "    mul.f32 %ft11, %ft7, %ft9;");
                let _ = writeln!(out, "    neg.f32 %ft11, %ft11;");
                let _ = writeln!(out, "    fma.rn.f32 %ft5, %ft6, %ft10, %ft11;");
                let _ = writeln!(out, "    mul.f32 %ft11, %ft7, %ft10;");
                let _ = writeln!(out, "    fma.rn.f32 %ft11, %ft6, %ft9, %ft11;");
                emit_pack_half2(target, &rb, "%ft5", "%ft11", out);
            }
            let _ = writeln!(out, "L_VL_{tag}_ST{pass}:");
        }

        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd20], {{%rb20, %rb21, %rb22, %rb23}};"
        );
        let _ = writeln!(out, "    bra L_VL_{tag}_OK{pass};");
        let _ = writeln!(out, "L_VL_{tag}_Z{pass}:");
        let _ = writeln!(out, "    mov.b32 %rb20, 0;");
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd20], {{%rb20, %rb20, %rb20, %rb20}};"
        );
        let _ = writeln!(out, "L_VL_{tag}_OK{pass}:");
    }
}

/// Emit **inverse 2D Axial RoPE** `R(-theta)` in-place on FP32 pair `(fa, fb)` at even column
/// `col_r` (`0..62`), given preloaded row coordinates `(ny_f, nx_f)` and `has_rope_p` (`ny >= -500.0`).
/// Uses `%r46`, `%rd28`, `%ft4..%ft8`, `%p14`.
#[allow(clippy::too_many_arguments)]
fn emit_inv_2d_rope_pair(
    tag: &str,
    fa: &str,
    fb: &str,
    col_r: &str,
    ny_f: &str,
    nx_f: &str,
    has_rope_p: &str,
    inv_freq_rd: &str,
    out: &mut String,
) {
    let _ = writeln!(out, "    @!{has_rope_p} bra L_IR_{tag};");
    let _ = writeln!(out, "    shr.u32 %r46, {col_r}, 1;"); // pair 0..31
    let _ = writeln!(out, "    setp.ge.u32 %p14, %r46, 16;"); // is_x
    let _ = writeln!(out, "    and.b32 %r46, %r46, 15;"); // freq_idx 0..15
    let _ = writeln!(out, "    selp.f32 %ft4, {nx_f}, {ny_f}, %p14;");
    let _ = writeln!(out, "    mul.wide.u32 %rd28, %r46, 4;");
    let _ = writeln!(out, "    add.u64 %rd28, {inv_freq_rd}, %rd28;");
    let _ = writeln!(out, "    ld.global.f32 %ft5, [%rd28];");
    let _ = writeln!(out, "    mul.f32 %ft5, %ft4, %ft5;"); // theta
    let _ = writeln!(out, "    sin.approx.f32 %ft6, %ft5;"); // sin
    let _ = writeln!(out, "    cos.approx.f32 %ft7, %ft5;"); // cos
    // Inverse rotation R(-theta): a' = a*cos + b*sin; b' = -a*sin + b*cos
    let _ = writeln!(out, "    mul.f32 %ft8, {fb}, %ft6;");
    let _ = writeln!(out, "    fma.rn.f32 %ft4, {fa}, %ft7, %ft8;");
    let _ = writeln!(out, "    mul.f32 %ft8, {fa}, %ft6;");
    let _ = writeln!(out, "    neg.f32 %ft8, %ft8;");
    let _ = writeln!(out, "    fma.rn.f32 {fb}, {fb}, %ft7, %ft8;");
    let _ = writeln!(out, "    mov.f32 {fa}, %ft4;");
    let _ = writeln!(out, "L_IR_{tag}:");
}

/// Forward kernel: `strata_rt_varlen_vit_attn_tc_fwd_d64`.
///
/// Grid: `(N_tiles, H, 1)` where `tile_map[ctaid.x] = (crop_idx, q_tile_idx)` (`Br=64`, `Bc=32`).
/// Block: `(128, 1, 1)` (4 warps × 16 Q rows, `16 KiB` SRAM!).
fn emit_varlen_vit_attn_tc_fwd_d64(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let neg_inf = ptx_f32_hex(-1.0e30);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);
    let ln2 = ptx_f32_hex(std::f32::consts::LN_2);

    let _ = writeln!(
        out,
        "// Strata M33 Packed Varlen Bidirectional TC FlashAttn-2 + Fused 2D Axial RoPE Fwd (D=64, target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_varlen_vit_attn_tc_fwd_d64(");
    let _ = writeln!(out, "    .param .u64 p_q,");
    let _ = writeln!(out, "    .param .u64 p_k,");
    let _ = writeln!(out, "    .param .u64 p_v,");
    let _ = writeln!(out, "    .param .u64 p_o,");
    let _ = writeln!(out, "    .param .u64 p_lse,");
    let _ = writeln!(out, "    .param .u64 p_cu_seqlens,");
    let _ = writeln!(out, "    .param .u64 p_tile_map,");
    let _ = writeln!(out, "    .param .u64 p_coords,");
    let _ = writeln!(out, "    .param .u64 p_inv_freq,");
    let _ = writeln!(out, "    .param .u32 p_heads,");
    let _ = writeln!(out, "    .param .f32 p_scale");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<16>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<44>;");
    let _ = writeln!(out, "    .reg .u64 %rd<30>;");
    let _ = writeln!(out, "    .reg .b32 %rb<26>;");
    let _ = writeln!(out, "    .reg .b32 %rp<8>;");
    let _ = writeln!(out, "    .reg .f32 %fo<32>;");
    let _ = writeln!(out, "    .reg .f32 %fs<16>;");
    let _ = writeln!(out, "    .reg .f32 %fm<4>;"); // m0, m1, l0, l1
    let _ = writeln!(out, "    .reg .f32 %ft<12>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_q[8192];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_k[4096];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_v[4096];");
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_o];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_lse];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_cu_seqlens];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_tile_map];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_coords];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_inv_freq];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_heads];");
    let _ = writeln!(out, "    ld.param.f32 %ft0, [p_scale];");
    let _ = writeln!(out, "    mul.f32 %ft0, %ft0, {log2e};"); // scale * log2(e)

    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // tid 0..127
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;"); // warp 0..3
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;"); // lane 0..31
    let _ = writeln!(out, "    shr.u32 %r6, %r5, 2;"); // group 0..7
    let _ = writeln!(out, "    and.b32 %r7, %r5, 3;"); // t_in_grp 0..3

    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;"); // tile_id
    let _ = writeln!(out, "    mov.u32 %r11, %ctaid.y;"); // head h
    // tile_map[tile_id] = (crop_idx, q_tile_idx)
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r10, 8;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd6, %rd9;");
    let _ = writeln!(out, "    ld.global.u32 %r12, [%rd9];"); // crop_idx
    let _ = writeln!(out, "    ld.global.u32 %r13, [%rd9+4];"); // q_tile_idx
    let _ = writeln!(out, "    shl.b32 %r8, %r13, 6;"); // cta_q_base = q_tile_idx * 64

    // cu_seqlens[crop_idx..+1] -> seq_start (%r14), crop_len (%r15)
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r12, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd5, %rd9;");
    let _ = writeln!(out, "    ld.global.u32 %r14, [%rd9];"); // seq_start
    let _ = writeln!(out, "    ld.global.u32 %r15, [%rd9+4];"); // seq_end
    let _ = writeln!(out, "    sub.u32 %r15, %r15, %r14;"); // crop_len

    // Head base pointers for [TotalTokens, H, 64] half (row_stride_bytes = H * 128)
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r0, 128;"); // row_stride_bytes
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r11, 128;"); // head_off_bytes
    let _ = writeln!(out, "    add.u64 %rd11, %rd0, %rd10;"); // q_head_base
    let _ = writeln!(out, "    add.u64 %rd12, %rd1, %rd10;"); // k_head_base
    let _ = writeln!(out, "    add.u64 %rd13, %rd2, %rd10;"); // v_head_base
    let _ = writeln!(out, "    add.u64 %rd14, %rd3, %rd10;"); // o_head_base

    let _ = writeln!(out, "    mov.u64 %rd15, smem_q;");
    let _ = writeln!(out, "    mov.u64 %rd16, smem_k;");
    let _ = writeln!(out, "    mov.u64 %rd17, smem_v;");

    // Stage Q [64, 64] WITH FUSED 2D AXIAL ROPE!
    emit_coop_load_varlen_d64(
        target, "Q", 64, true, "%rd11", "%rd9", "%r14", "%r8", "%r15", "%rd7", "%rd8", "%rd15", out,
    );
    let _ = writeln!(out, "    bar.sync 0;");

    // Precompute ldmatrix read pointers (%rd26=Q, %rd27=K, %rd28=V)
    // Q: warp owns 16 rows (warp*16 + (lane & 15)), k_half = lane >> 4 (0 or 1)
    let _ = writeln!(out, "    and.b32 %r20, %r5, 15;");
    let _ = writeln!(out, "    shl.b32 %r21, %r4, 4;");
    let _ = writeln!(out, "    add.u32 %r20, %r21, %r20;"); // q_row 0..63
    let _ = writeln!(out, "    shr.u32 %r21, %r5, 4;"); // chunk_lo 0..1
    let _ = writeln!(out, "    and.b32 %r22, %r20, 7;");
    let _ = writeln!(out, "    shl.b32 %r23, %r20, 7;"); // q_row * 128

    // K: 32 rows, 8 chunks -> lanes 0..7 = k0..7 c0, 8..15 = k8..15 c0, 16..23 = k0..7 c1, 24..31 = k8..15 c1
    let _ = writeln!(out, "    and.b32 %r24, %r5, 15;"); // k_row 0..15 (add 16 for second half)
    let _ = writeln!(out, "    shr.u32 %r25, %r5, 4;"); // k_chunk_lo 0..1

    // V (transposed): lanes 0..15 = k0..15 c0, 16..31 = k0..15 c1 (add 16 for k16..31)
    // Zero O accumulators + initialize online softmax state
    for i in 0_u32..32 {
        let _ = writeln!(out, "    mov.f32 %fo{i}, {zero_hex};");
    }
    let _ = writeln!(out, "    mov.f32 %fm0, {neg_inf};");
    let _ = writeln!(out, "    mov.f32 %fm1, {neg_inf};");
    let _ = writeln!(out, "    mov.f32 %fm2, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %fm3, {zero_hex};");

    // Bidirectional KV-tile loop: `%r16 = 0, 32, 64, ... < crop_len`
    let _ = writeln!(out, "    mov.u32 %r16, 0;");
    let _ = writeln!(out, "L_VF_KV_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r16, %r15;");
    let _ = writeln!(out, "    @%p0 bra L_VF_EPILOGUE;");

    // Load K [32, 64] WITH FUSED 2D AXIAL ROPE & V [32, 64] (no RoPE)
    emit_coop_load_varlen_d64(
        target, "K", 32, true, "%rd12", "%rd9", "%r14", "%r16", "%r15", "%rd7", "%rd8", "%rd16",
        out,
    );
    emit_coop_load_varlen_d64(
        target, "V", 32, false, "%rd13", "%rd9", "%r14", "%r16", "%r15", "%rd7", "%rd8", "%rd17",
        out,
    );
    let _ = writeln!(out, "    bar.sync 0;");

    // 1. S = Q[16, 64] @ K^T[64, 32] -> %fs0..%fs15 (4 x m16n8 = 16x32)
    for i in 0_u32..16 {
        let _ = writeln!(out, "    mov.f32 %fs{i}, {zero_hex};");
    }
    for d16 in 0_u32..4 {
        let c_base = d16 * 2;
        // Load Q[16, 16] at chunks c_base + (lane >> 4)
        let _ = writeln!(out, "    add.u32 %r26, %r21, {c_base};");
        let _ = writeln!(out, "    xor.b32 %r26, %r26, %r22;");
        let _ = writeln!(out, "    shl.b32 %r26, %r26, 4;");
        let _ = writeln!(out, "    add.u32 %r26, %r23, %r26;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r26;");
        let _ = writeln!(out, "    add.u64 %rd26, %rd15, %rd26;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd26];"
        );
        // Load K[0..16, 16] and K[16..32, 16] (row-major -> K^T is col-major for mma.row.col!)
        for kh in 0_u32..2 {
            let k_add = kh * 16;
            let _ = writeln!(out, "    add.u32 %r26, %r24, {k_add};");
            let _ = writeln!(out, "    and.b32 %r27, %r26, 7;");
            let _ = writeln!(out, "    add.u32 %r36, %r25, {c_base};");
            let _ = writeln!(out, "    xor.b32 %r36, %r36, %r27;");
            let _ = writeln!(out, "    shl.b32 %r26, %r26, 7;");
            let _ = writeln!(out, "    shl.b32 %r36, %r36, 4;");
            let _ = writeln!(out, "    add.u32 %r26, %r26, %r36;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd27, %r26;");
            let _ = writeln!(out, "    add.u64 %rd27, %rd16, %rd27;");
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd27];"
            );
            let s0 = (kh * 2) * 4;
            let s1 = (kh * 2 + 1) * 4;
            emit_mma_k16(
                target,
                &format!("%fs{s0}"),
                &format!("%fs{}", s0 + 1),
                &format!("%fs{}", s0 + 2),
                &format!("%fs{}", s0 + 3),
                "%rb0",
                "%rb1",
                "%rb2",
                "%rb3",
                "%rb4",
                "%rb6",
                out,
            );
            emit_mma_k16(
                target,
                &format!("%fs{s1}"),
                &format!("%fs{}", s1 + 1),
                &format!("%fs{}", s1 + 2),
                &format!("%fs{}", s1 + 3),
                "%rb0",
                "%rb1",
                "%rb2",
                "%rb3",
                "%rb5",
                "%rb7",
                out,
            );
        }
    }

    // 2. Scale by scale*log2(e), mask OOB k_col >= crop_len to -inf, online softmax + pack P -> %rp0..%rp7!
    for n8 in 0_u32..4 {
        let base = n8 * 4;
        for c_sub in 0_u32..2 {
            let _ = writeln!(out, "    shl.b32 %r26, %r7, 1;");
            let _ = writeln!(out, "    add.u32 %r26, %r26, {};", n8 * 8 + c_sub);
            let _ = writeln!(out, "    add.u32 %r26, %r16, %r26;");
            let _ = writeln!(out, "    setp.lt.u32 %p1, %r26, %r15;");
            for hr in 0_u32..2 {
                let idx = base + hr * 2 + c_sub;
                let _ = writeln!(out, "    mul.f32 %fs{idx}, %fs{idx}, %ft0;");
                let _ = writeln!(out, "    selp.f32 %fs{idx}, %fs{idx}, {neg_inf}, %p1;");
            }
        }
    }
    // Row max across 4 cols/lane + 4-lane butterfly reduce for row0 (%ft1) and row1 (%ft2)
    let _ = writeln!(out, "    mov.f32 %ft1, %fm0;");
    let _ = writeln!(out, "    mov.f32 %ft2, %fm1;");
    for n8 in 0_u32..4 {
        let b = n8 * 4;
        let _ = writeln!(out, "    max.f32 %ft1, %ft1, %fs{b};");
        let _ = writeln!(out, "    max.f32 %ft1, %ft1, %fs{};", b + 1);
        let _ = writeln!(out, "    max.f32 %ft2, %ft2, %fs{};", b + 2);
        let _ = writeln!(out, "    max.f32 %ft2, %ft2, %fs{};", b + 3);
    }
    for off in [2_u32, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft3, %ft1, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    max.f32 %ft1, %ft1, %ft3;");
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft3, %ft2, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    max.f32 %ft2, %ft2, %ft3;");
    }
    // Rescale previous O & l by alpha = exp2(m_old - m_new)
    let _ = writeln!(out, "    sub.f32 %ft3, %fm0, %ft1;");
    let _ = writeln!(out, "    ex2.approx.f32 %ft3, %ft3;"); // alpha0
    let _ = writeln!(out, "    sub.f32 %ft4, %fm1, %ft2;");
    let _ = writeln!(out, "    ex2.approx.f32 %ft4, %ft4;"); // alpha1
    let _ = writeln!(out, "    mov.f32 %fm0, %ft1;");
    let _ = writeln!(out, "    mov.f32 %fm1, %ft2;");
    let _ = writeln!(out, "    mul.f32 %fm2, %fm2, %ft3;");
    let _ = writeln!(out, "    mul.f32 %fm3, %fm3, %ft4;");
    for d8 in 0_u32..8 {
        let b = d8 * 4;
        let _ = writeln!(out, "    mul.f32 %fo{b}, %fo{b}, %ft3;");
        let _ = writeln!(out, "    mul.f32 %fo{}, %fo{}, %ft3;", b + 1, b + 1);
        let _ = writeln!(out, "    mul.f32 %fo{}, %fo{}, %ft4;", b + 2, b + 2);
        let _ = writeln!(out, "    mul.f32 %fo{}, %fo{}, %ft4;", b + 3, b + 3);
    }
    // P = exp2(S - m_new) + sum into %ft5/%ft6 + pack into %rp0..%rp7
    let _ = writeln!(out, "    mov.f32 %ft5, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %ft6, {zero_hex};");
    for n8 in 0_u32..4 {
        let b = n8 * 4;
        for c_sub in 0_u32..2 {
            let i0 = b + c_sub;
            let i1 = b + 2 + c_sub;
            let _ = writeln!(out, "    sub.f32 %fs{i0}, %fs{i0}, %fm0;");
            let _ = writeln!(out, "    ex2.approx.f32 %fs{i0}, %fs{i0};");
            let _ = writeln!(out, "    add.f32 %ft5, %ft5, %fs{i0};");
            let _ = writeln!(out, "    sub.f32 %fs{i1}, %fs{i1}, %fm1;");
            let _ = writeln!(out, "    ex2.approx.f32 %fs{i1}, %fs{i1};");
            let _ = writeln!(out, "    add.f32 %ft6, %ft6, %fs{i1};");
        }
        // Pack m16n8k16 A-fragment ordering:
        // kh=0 (k=0..15): a0=P[r0,0..1], a1=P[r1,0..1], a2=P[r0,8..9], a3=P[r1,8..9]
        let rp_lo = if n8 < 2 { n8 * 2 } else { 4 + (n8 - 2) * 2 };
        emit_pack_half2(
            target,
            &format!("%rp{rp_lo}"),
            &format!("%fs{b}"),
            &format!("%fs{}", b + 1),
            out,
        );
        emit_pack_half2(
            target,
            &format!("%rp{}", rp_lo + 1),
            &format!("%fs{}", b + 2),
            &format!("%fs{}", b + 3),
            out,
        );
    }
    for off in [2_u32, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft3, %ft5, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %ft5, %ft5, %ft3;");
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft3, %ft6, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %ft6, %ft6, %ft3;");
    }
    let _ = writeln!(out, "    add.f32 %fm2, %fm2, %ft5;");
    let _ = writeln!(out, "    add.f32 %fm3, %fm3, %ft6;");

    // 3. O[16, 64] += P[16, 32] @ V[32, 64] on Tensor Cores!
    for k16 in 0_u32..2 {
        let (a0, a1, a2, a3) = if k16 == 0 {
            ("%rp0", "%rp1", "%rp2", "%rp3")
        } else {
            ("%rp4", "%rp5", "%rp6", "%rp7")
        };
        let v_k_base = k16 * 16;
        // Two ldmatrix.x4.trans calls cover all 64 D-cols (d_blk=0 -> 0..31, d_blk=1 -> 32..63)!
        for d_blk in 0_u32..2 {
            // lane & 7 = k_off (0..7), lane >> 3 = d_chunk_in_4 (0..3) -> chunk = d_blk*4 + (lane >> 3)
            let _ = writeln!(out, "    and.b32 %r26, %r5, 7;");
            let _ = writeln!(out, "    shr.u32 %r27, %r5, 3;");
            let _ = writeln!(out, "    add.u32 %r27, %r27, {};", d_blk * 4);
            let _ = writeln!(out, "    xor.b32 %r27, %r27, %r26;");
            let _ = writeln!(out, "    shl.b32 %r26, %r26, 7;");
            let _ = writeln!(out, "    shl.b32 %r27, %r27, 4;");
            let _ = writeln!(out, "    add.u32 %r26, %r26, %r27;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd28, %r26;");
            let _ = writeln!(out, "    add.u64 %rd28, %rd17, %rd28;");
            let lo_off = v_k_base * 128;
            let hi_off = (v_k_base + 8) * 128;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd28+{lo_off}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb12, %rb13, %rb14, %rb15}}, [%rd28+{hi_off}];"
            );
            for (sub, b0, b1) in [
                (0_u32, "%rb8", "%rb12"),
                (1, "%rb9", "%rb13"),
                (2, "%rb10", "%rb14"),
                (3, "%rb11", "%rb15"),
            ] {
                let d0 = (d_blk * 4 + sub) * 4;
                emit_mma_k16(
                    target,
                    &format!("%fo{d0}"),
                    &format!("%fo{}", d0 + 1),
                    &format!("%fo{}", d0 + 2),
                    &format!("%fo{}", d0 + 3),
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

    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r16, %r16, 32;");
    let _ = writeln!(out, "    bra L_VF_KV_LOOP;");

    // ---- EPILOGUE: Normalize O / l and write O_half [TotalTokens, H, 64] + LSE_f32 [TotalTokens, H] ----
    let _ = writeln!(out, "L_VF_EPILOGUE:");
    let _ = writeln!(out, "    rcp.approx.f32 %ft1, %fm2;"); // inv_l0
    let _ = writeln!(out, "    rcp.approx.f32 %ft2, %fm3;"); // inv_l1
    // LSE = (m_log2 + log2(l)) * ln(2)
    let _ = writeln!(out, "    lg2.approx.f32 %ft3, %fm2;");
    let _ = writeln!(out, "    add.f32 %ft3, %fm0, %ft3;");
    let _ = writeln!(out, "    mul.f32 %ft3, %ft3, {ln2};"); // lse0
    let _ = writeln!(out, "    lg2.approx.f32 %ft4, %fm3;");
    let _ = writeln!(out, "    add.f32 %ft4, %fm1, %ft4;");
    let _ = writeln!(out, "    mul.f32 %ft4, %ft4, {ln2};"); // lse1

    let _ = writeln!(out, "    shl.b32 %r20, %r4, 4;");
    let _ = writeln!(out, "    add.u32 %r20, %r8, %r20;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, %r6;"); // rel_row0
    for (hr, inv_l, lse_reg) in [(0_u32, "%ft1", "%ft3"), (1, "%ft2", "%ft4")] {
        let _ = writeln!(out, "    add.u32 %r21, %r20, {};", hr * 8);
        let _ = writeln!(out, "    setp.lt.u32 %p1, %r21, %r15;");
        let _ = writeln!(out, "    @!%p1 bra L_VF_ST_R{hr};");
        let _ = writeln!(out, "    add.u32 %r22, %r14, %r21;"); // tok_idx
        // Store LSE once per row (t_in_grp == 0)
        let _ = writeln!(out, "    setp.eq.u32 %p2, %r7, 0;");
        let _ = writeln!(out, "    @!%p2 bra L_VF_NOLSE_{hr};");
        let _ = writeln!(out, "    mul.lo.u32 %r23, %r22, %r0;");
        let _ = writeln!(out, "    add.u32 %r23, %r23, %r11;");
        let _ = writeln!(out, "    mul.wide.u32 %rd26, %r23, 4;");
        let _ = writeln!(out, "    add.u64 %rd26, %rd4, %rd26;");
        let _ = writeln!(out, "    st.global.f32 [%rd26], {lse_reg};");
        let _ = writeln!(out, "L_VF_NOLSE_{hr}:");
        // Store O[tok_idx, h, d] as packed half2
        let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r22;");
        let _ = writeln!(out, "    mul.lo.u64 %rd26, %rd26, %rd9;");
        let _ = writeln!(out, "    add.u64 %rd26, %rd14, %rd26;");
        let _ = writeln!(out, "    shl.b32 %r23, %r7, 2;"); // 2*t_in_grp * 2 bytes
        let _ = writeln!(out, "    cvt.u64.u32 %rd27, %r23;");
        let _ = writeln!(out, "    add.u64 %rd26, %rd26, %rd27;");
        for d8 in 0_u32..8 {
            let fa = d8 * 4 + hr * 2;
            let fb = fa + 1;
            let off = d8 * 16;
            let _ = writeln!(out, "    mul.f32 %fo{fa}, %fo{fa}, {inv_l};");
            let _ = writeln!(out, "    mul.f32 %fo{fb}, %fo{fb}, {inv_l};");
            emit_pack_half2(
                target,
                "%rb0",
                &format!("%fo{fa}"),
                &format!("%fo{fb}"),
                out,
            );
            let _ = writeln!(out, "    st.global.b32 [%rd26+{off}], %rb0;");
        }
        let _ = writeln!(out, "L_VF_ST_R{hr}:");
    }
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Backward Prep Kernel: `strata_rt_varlen_vit_attn_bwd_prep`.
/// Computes `D_row[tok * H + h] = sum_{d=0..63} O[tok, h, d] * dO[tok, h, d]`.
/// Grid: `(TotalTokens, H, 1)`, Block: `(32, 1, 1)` (1 warp = 32 lanes × 2 elements = 64 dims!).
fn emit_varlen_vit_attn_bwd_prep(target: PtxTarget, out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_varlen_vit_attn_bwd_prep(");
    let _ = writeln!(out, "    .param .u64 p_o,");
    let _ = writeln!(out, "    .param .u64 p_do,");
    let _ = writeln!(out, "    .param .u64 p_drow,");
    let _ = writeln!(out, "    .param .u32 p_total_tokens,");
    let _ = writeln!(out, "    .param .u32 p_heads");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<8>;");
    let _ = writeln!(out, "    .reg .b32 %rb<2>;");
    let _ = writeln!(out, "    .reg .u64 %rd<7>;");
    let _ = writeln!(out, "    .reg .f32 %f<6>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_o];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_do];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_drow];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_total_tokens];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_heads];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;"); // tok
    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.y;"); // head
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;"); // lane 0..31
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_VBP_EXIT;");
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r2, %r1;");
    let _ = writeln!(out, "    add.u32 %r5, %r5, %r3;"); // tok * H + h
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r5, 128;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd0, %rd3;");
    let _ = writeln!(out, "    ld.global.b32 %rb0, [%rd5];");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd3;");
    let _ = writeln!(out, "    ld.global.b32 %rb1, [%rd5];");
    emit_unpack_half2(target, "%rb0", "%f0", "%f1", "%r6", out);
    emit_unpack_half2(target, "%rb1", "%f2", "%f3", "%r6", out);
    let _ = writeln!(out, "    mul.f32 %f0, %f0, %f2;");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f1, %f3, %f0;");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f4, %f0, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f4;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r4, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_VBP_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd2, %rd6;");
    let _ = writeln!(out, "    st.global.f32 [%rd6], %f0;");
    let _ = writeln!(out, "L_VBP_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// 5-MMA Tensor Core Bidirectional Backward with Fused Forward + Inverse 2D Axial RoPE!
///
/// Grid: `(N_tiles, H, 1)` (`Bc = 64` KV rows/CTA, `Br = 32` Q rows/tile, `29.0 KiB` SRAM).
/// Block: `(128, 1, 1)` (4 warps × 16 KV rows). Caller must pre-zero `p_dq_f32`.
fn emit_varlen_vit_attn_tc_bwd_d64(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);
    let sentinel_check = ptx_f32_hex(-500.0);

    let _ = writeln!(
        out,
        "// Strata M33 Packed Varlen Bidirectional 5-MMA TC FlashAttn-2 Bwd + Inverse 2D Axial RoPE (D=64, target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_varlen_vit_attn_tc_bwd_d64(");
    let _ = writeln!(out, "    .param .u64 p_q,");
    let _ = writeln!(out, "    .param .u64 p_k,");
    let _ = writeln!(out, "    .param .u64 p_v,");
    let _ = writeln!(out, "    .param .u64 p_do,");
    let _ = writeln!(out, "    .param .u64 p_lse,");
    let _ = writeln!(out, "    .param .u64 p_drow,");
    let _ = writeln!(out, "    .param .u64 p_dq_f32,");
    let _ = writeln!(out, "    .param .u64 p_dk_f32,");
    let _ = writeln!(out, "    .param .u64 p_dv_f32,");
    let _ = writeln!(out, "    .param .u64 p_cu_seqlens,");
    let _ = writeln!(out, "    .param .u64 p_tile_map,");
    let _ = writeln!(out, "    .param .u64 p_coords,");
    let _ = writeln!(out, "    .param .u64 p_inv_freq,");
    let _ = writeln!(out, "    .param .u32 p_heads,");
    let _ = writeln!(out, "    .param .f32 p_scale");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<16>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<48>;");
    let _ = writeln!(out, "    .reg .u64 %rd<32>;");
    let _ = writeln!(out, "    .reg .b32 %rb<26>;");
    let _ = writeln!(out, "    .reg .b32 %rp<8>;");
    let _ = writeln!(out, "    .reg .b32 %rds<8>;");
    let _ = writeln!(out, "    .reg .f32 %fdk<32>;");
    let _ = writeln!(out, "    .reg .f32 %fdv<32>;");
    let _ = writeln!(out, "    .reg .f32 %fs<16>;");
    let _ = writeln!(out, "    .reg .f32 %fdp<16>;");
    let _ = writeln!(out, "    .reg .f32 %ft<12>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_k[8192];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_v[8192];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_q[4096];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_do[4096];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_ds[5120];");
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_do];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_lse];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_drow];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_dq_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_dk_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_dv_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd10, [p_cu_seqlens];");
    let _ = writeln!(out, "    ld.param.u64 %rd11, [p_tile_map];");
    let _ = writeln!(out, "    ld.param.u64 %rd12, [p_coords];");
    let _ = writeln!(out, "    ld.param.u64 %rd13, [p_inv_freq];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_heads];");
    let _ = writeln!(out, "    ld.param.f32 %ft0, [p_scale];");
    let _ = writeln!(out, "    mov.f32 %ft1, {log2e};");

    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // tid 0..127
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;"); // warp 0..3
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;"); // lane 0..31
    let _ = writeln!(out, "    shr.u32 %r6, %r5, 2;"); // group 0..7
    let _ = writeln!(out, "    and.b32 %r7, %r5, 3;"); // t_in_grp 0..3

    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;"); // tile_id
    let _ = writeln!(out, "    mov.u32 %r11, %ctaid.y;"); // head h
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r10, 8;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd11, %rd9;");
    let _ = writeln!(out, "    ld.global.u32 %r12, [%rd9];"); // crop_idx
    let _ = writeln!(out, "    ld.global.u32 %r13, [%rd9+4];"); // kv_tile_idx
    let _ = writeln!(out, "    shl.b32 %r8, %r13, 6;"); // cta_kv_base = kv_tile_idx * 64

    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r12, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd10, %rd9;");
    let _ = writeln!(out, "    ld.global.u32 %r14, [%rd9];"); // seq_start
    let _ = writeln!(out, "    ld.global.u32 %r15, [%rd9+4];");
    let _ = writeln!(out, "    sub.u32 %r15, %r15, %r14;"); // crop_len

    // Half row stride = H * 128 (%rd9), head offset = h * 128 (%rd14)
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r0, 128;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r11, 128;");
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd14;"); // q_head
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd14;"); // k_head
    let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd14;"); // v_head
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd14;"); // do_head
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd14;"); // dk_half_head
    let _ = writeln!(out, "    add.u64 %rd8, %rd8, %rd14;"); // dv_half_head
    let _ = writeln!(out, "    shl.b64 %rd14, %rd14, 1;"); // f32 head offset = h * 256
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd14;"); // dq_f32_head

    let _ = writeln!(out, "    mov.u64 %rd15, smem_k;");
    let _ = writeln!(out, "    mov.u64 %rd16, smem_v;");
    let _ = writeln!(out, "    mov.u64 %rd17, smem_q;");
    let _ = writeln!(out, "    mov.u64 %rd18, smem_do;");
    let _ = writeln!(out, "    mov.u64 %rd19, smem_ds;");

    // Stage K [64, 64] WITH FUSED 2D AXIAL ROPE & V [64, 64] (no RoPE)
    emit_coop_load_varlen_d64(
        target, "BK", 64, true, "%rd1", "%rd9", "%r14", "%r8", "%r15", "%rd12", "%rd13", "%rd15",
        out,
    );
    emit_coop_load_varlen_d64(
        target, "BV", 64, false, "%rd2", "%rd9", "%r14", "%r8", "%r15", "%rd12", "%rd13", "%rd16",
        out,
    );
    let _ = writeln!(out, "    bar.sync 0;");

    for i in 0_u32..32 {
        let _ = writeln!(out, "    mov.f32 %fdk{i}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fdv{i}, {zero_hex};");
    }

    // Bidirectional Q-tile loop: `%r16 = 0, 32, 64, ... < crop_len` (`Br = 32`)
    let _ = writeln!(out, "    mov.u32 %r16, 0;");
    let _ = writeln!(out, "L_VB_QLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r16, %r15;");
    let _ = writeln!(out, "    @%p0 bra L_VB_STORE_KV;");

    // Load Q [32, 64] WITH FUSED 2D AXIAL ROPE & dO [32, 64] (no RoPE)
    emit_coop_load_varlen_d64(
        target, "BQ", 32, true, "%rd0", "%rd9", "%r14", "%r16", "%r15", "%rd12", "%rd13", "%rd17",
        out,
    );
    emit_coop_load_varlen_d64(
        target, "BDO", 32, false, "%rd3", "%rd9", "%r14", "%r16", "%r15", "%rd12", "%rd13",
        "%rd18", out,
    );
    let _ = writeln!(out, "    bar.sync 0;");

    // ---- MMAs 1 & 3: S^T = K[16, 64] @ Q^T[64, 32] (%fs) AND dP^T = V[16, 64] @ dO^T[64, 32] (%fdp) ----
    for i in 0_u32..16 {
        let _ = writeln!(out, "    mov.f32 %fs{i}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fdp{i}, {zero_hex};");
    }
    let _ = writeln!(out, "    and.b32 %r20, %r5, 15;");
    let _ = writeln!(out, "    shl.b32 %r21, %r4, 4;");
    let _ = writeln!(out, "    add.u32 %r20, %r21, %r20;"); // kv_row 0..63
    let _ = writeln!(out, "    shr.u32 %r21, %r5, 4;"); // chunk_lo 0..1
    let _ = writeln!(out, "    and.b32 %r22, %r20, 7;");
    let _ = writeln!(out, "    shl.b32 %r23, %r20, 7;");
    let _ = writeln!(out, "    and.b32 %r24, %r5, 15;"); // q_row 0..15

    for d16 in 0_u32..4 {
        let c_base = d16 * 2;
        let _ = writeln!(out, "    add.u32 %r25, %r21, {c_base};");
        let _ = writeln!(out, "    xor.b32 %r25, %r25, %r22;");
        let _ = writeln!(out, "    shl.b32 %r25, %r25, 4;");
        let _ = writeln!(out, "    add.u32 %r25, %r23, %r25;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r25;");
        let _ = writeln!(out, "    add.u64 %rd27, %rd15, %rd26;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd27];"
        );
        let _ = writeln!(out, "    add.u64 %rd27, %rd16, %rd26;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd27];"
        );

        for qh in 0_u32..2 {
            let q_add = qh * 16;
            let _ = writeln!(out, "    add.u32 %r25, %r24, {q_add};");
            let _ = writeln!(out, "    and.b32 %r26, %r25, 7;");
            let _ = writeln!(out, "    add.u32 %r27, %r21, {c_base};");
            let _ = writeln!(out, "    xor.b32 %r27, %r27, %r26;");
            let _ = writeln!(out, "    shl.b32 %r25, %r25, 7;");
            let _ = writeln!(out, "    shl.b32 %r27, %r27, 4;");
            let _ = writeln!(out, "    add.u32 %r25, %r25, %r27;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r25;");
            let _ = writeln!(out, "    add.u64 %rd27, %rd17, %rd26;");
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd27];"
            );
            let _ = writeln!(out, "    add.u64 %rd27, %rd18, %rd26;");
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb12, %rb13, %rb14, %rb15}}, [%rd27];"
            );
            let s0 = (qh * 2) * 4;
            let s1 = (qh * 2 + 1) * 4;
            emit_mma_k16(
                target,
                &format!("%fs{s0}"),
                &format!("%fs{}", s0 + 1),
                &format!("%fs{}", s0 + 2),
                &format!("%fs{}", s0 + 3),
                "%rb0",
                "%rb1",
                "%rb2",
                "%rb3",
                "%rb4",
                "%rb6",
                out,
            );
            emit_mma_k16(
                target,
                &format!("%fs{s1}"),
                &format!("%fs{}", s1 + 1),
                &format!("%fs{}", s1 + 2),
                &format!("%fs{}", s1 + 3),
                "%rb0",
                "%rb1",
                "%rb2",
                "%rb3",
                "%rb5",
                "%rb7",
                out,
            );
            emit_mma_k16(
                target,
                &format!("%fdp{s0}"),
                &format!("%fdp{}", s0 + 1),
                &format!("%fdp{}", s0 + 2),
                &format!("%fdp{}", s0 + 3),
                "%rb8",
                "%rb9",
                "%rb10",
                "%rb11",
                "%rb12",
                "%rb14",
                out,
            );
            emit_mma_k16(
                target,
                &format!("%fdp{s1}"),
                &format!("%fdp{}", s1 + 1),
                &format!("%fdp{}", s1 + 2),
                &format!("%fdp{}", s1 + 3),
                "%rb8",
                "%rb9",
                "%rb10",
                "%rb11",
                "%rb13",
                "%rb15",
                out,
            );
        }
    }

    // ---- Recompute P^T & dS^T in registers, pack %rp / %rds, and stage dS^T into smem_ds (stride 80B) ----
    let _ = writeln!(out, "    shl.b32 %r25, %r4, 4;");
    let _ = writeln!(out, "    add.u32 %r25, %r25, %r6;"); // local_kv_row0 (0..63)
    let _ = writeln!(out, "    add.u32 %r26, %r8, %r25;"); // rel_kv_row0
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r26, %r15;"); // kv0 valid
    let _ = writeln!(out, "    add.u32 %r27, %r26, 8;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r27, %r15;"); // kv1 valid

    for q8 in 0_u32..4 {
        let b = q8 * 4;
        for c_sub in 0_u32..2 {
            let _ = writeln!(out, "    shl.b32 %r28, %r7, 1;");
            let _ = writeln!(out, "    add.u32 %r28, %r28, {};", q8 * 8 + c_sub); // local_q
            let _ = writeln!(out, "    add.u32 %r29, %r16, %r28;"); // rel_q
            let _ = writeln!(out, "    setp.lt.u32 %p3, %r29, %r15;"); // q_valid
            let _ = writeln!(out, "    mov.f32 %ft2, {zero_hex};"); // lse
            let _ = writeln!(out, "    mov.f32 %ft3, {zero_hex};"); // drow
            let _ = writeln!(out, "    @!%p3 bra L_VB_QLD_{q8}_{c_sub};");
            let _ = writeln!(out, "    add.u32 %r30, %r14, %r29;"); // tok_q
            let _ = writeln!(out, "    mul.lo.u32 %r30, %r30, %r0;");
            let _ = writeln!(out, "    add.u32 %r30, %r30, %r11;");
            let _ = writeln!(out, "    mul.wide.u32 %rd26, %r30, 4;");
            let _ = writeln!(out, "    add.u64 %rd27, %rd4, %rd26;");
            let _ = writeln!(out, "    ld.global.f32 %ft2, [%rd27];");
            let _ = writeln!(out, "    add.u64 %rd27, %rd5, %rd26;");
            let _ = writeln!(out, "    ld.global.f32 %ft3, [%rd27];");
            let _ = writeln!(out, "L_VB_QLD_{q8}_{c_sub}:");

            for (hr, kv_p) in [(0_u32, "%p1"), (1, "%p2")] {
                let idx = b + hr * 2 + c_sub;
                let _ = writeln!(out, "    and.pred %p4, {kv_p}, %p3;");
                let _ = writeln!(out, "    mul.f32 %ft4, %fs{idx}, %ft0;");
                let _ = writeln!(out, "    sub.f32 %ft4, %ft4, %ft2;");
                let _ = writeln!(out, "    mul.f32 %ft4, %ft4, %ft1;");
                let _ = writeln!(out, "    ex2.approx.f32 %ft4, %ft4;");
                let _ = writeln!(out, "    selp.f32 %fs{idx}, %ft4, {zero_hex}, %p4;"); // P^T
                let _ = writeln!(out, "    sub.f32 %ft5, %fdp{idx}, %ft3;");
                let _ = writeln!(out, "    mul.f32 %ft5, %fs{idx}, %ft5;");
                let _ = writeln!(out, "    mul.f32 %fdp{idx}, %ft5, %ft0;"); // dS^T
            }
        }
        let rp_lo = if q8 < 2 { q8 * 2 } else { 4 + (q8 - 2) * 2 };
        emit_pack_half2(
            target,
            &format!("%rp{rp_lo}"),
            &format!("%fs{b}"),
            &format!("%fs{}", b + 1),
            out,
        );
        emit_pack_half2(
            target,
            &format!("%rp{}", rp_lo + 1),
            &format!("%fs{}", b + 2),
            &format!("%fs{}", b + 3),
            out,
        );
        emit_pack_half2(
            target,
            &format!("%rds{rp_lo}"),
            &format!("%fdp{b}"),
            &format!("%fdp{}", b + 1),
            out,
        );
        emit_pack_half2(
            target,
            &format!("%rds{}", rp_lo + 1),
            &format!("%fdp{}", b + 2),
            &format!("%fdp{}", b + 3),
            out,
        );
        // Stage dS^T pair into smem_ds (stride 80B)
        let _ = writeln!(out, "    mul.lo.u32 %r28, %r25, 80;");
        let _ = writeln!(out, "    shl.b32 %r29, %r7, 2;");
        let _ = writeln!(out, "    add.u32 %r28, %r28, %r29;");
        let _ = writeln!(out, "    add.u32 %r28, %r28, {};", q8 * 16);
        let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r28;");
        let _ = writeln!(out, "    add.u64 %rd26, %rd19, %rd26;");
        let _ = writeln!(out, "    st.shared.b32 [%rd26], %rds{rp_lo};");
        let _ = writeln!(out, "    st.shared.b32 [%rd26+640], %rds{};", rp_lo + 1);
    }

    // ---- MMAs 2 & 4: dV += P^T @ dO AND dK += dS^T @ Q ----
    for q16 in 0_u32..2 {
        let (pa0, pa1, pa2, pa3, sa0, sa1, sa2, sa3) = if q16 == 0 {
            (
                "%rp0", "%rp1", "%rp2", "%rp3", "%rds0", "%rds1", "%rds2", "%rds3",
            )
        } else {
            (
                "%rp4", "%rp5", "%rp6", "%rp7", "%rds4", "%rds5", "%rds6", "%rds7",
            )
        };
        let lo_off = q16 * 16 * 128;
        let hi_off = (q16 * 16 + 8) * 128;
        for d_blk in 0_u32..2 {
            let _ = writeln!(out, "    and.b32 %r26, %r5, 7;");
            let _ = writeln!(out, "    shr.u32 %r27, %r5, 3;");
            let _ = writeln!(out, "    add.u32 %r27, %r27, {};", d_blk * 4);
            let _ = writeln!(out, "    xor.b32 %r27, %r27, %r26;");
            let _ = writeln!(out, "    shl.b32 %r26, %r26, 7;");
            let _ = writeln!(out, "    shl.b32 %r27, %r27, 4;");
            let _ = writeln!(out, "    add.u32 %r26, %r26, %r27;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r26;");
            let _ = writeln!(out, "    add.u64 %rd27, %rd18, %rd26;");
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd27+{lo_off}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb12, %rb13, %rb14, %rb15}}, [%rd27+{hi_off}];"
            );
            let _ = writeln!(out, "    add.u64 %rd27, %rd17, %rd26;");
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd27+{lo_off}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb20, %rb21, %rb22, %rb23}}, [%rd27+{hi_off}];"
            );
            for (sub, vb0, vb1, kb0, kb1) in [
                (0_u32, "%rb8", "%rb12", "%rb16", "%rb20"),
                (1, "%rb9", "%rb13", "%rb17", "%rb21"),
                (2, "%rb10", "%rb14", "%rb18", "%rb22"),
                (3, "%rb11", "%rb15", "%rb19", "%rb23"),
            ] {
                let d0 = (d_blk * 4 + sub) * 4;
                emit_mma_k16(
                    target,
                    &format!("%fdv{d0}"),
                    &format!("%fdv{}", d0 + 1),
                    &format!("%fdv{}", d0 + 2),
                    &format!("%fdv{}", d0 + 3),
                    pa0,
                    pa1,
                    pa2,
                    pa3,
                    vb0,
                    vb1,
                    out,
                );
                emit_mma_k16(
                    target,
                    &format!("%fdk{d0}"),
                    &format!("%fdk{}", d0 + 1),
                    &format!("%fdk{}", d0 + 2),
                    &format!("%fdk{}", d0 + 3),
                    sa0,
                    sa1,
                    sa2,
                    sa3,
                    kb0,
                    kb1,
                    out,
                );
            }
        }
    }

    // ---- MMA 5: dQ[32, 64] = dS[32, 64] @ K[64, 64] -> Inverse 2D RoPE -> atomicAdd p_dq_f32! ----
    // 4 warps partition [32 Q rows x 64 D cols] into 2(Q: 16 rows) x 2(D: 32 cols)!
    let _ = writeln!(out, "    bar.sync 0;");
    for i in 0_u32..16 {
        let _ = writeln!(out, "    mov.f32 %fs{i}, {zero_hex};");
    }
    let _ = writeln!(out, "    shr.u32 %r30, %r4, 1;"); // q_half (0..1)
    let _ = writeln!(out, "    and.b32 %r31, %r4, 1;"); // d_half (0..1)

    for kv16 in 0_u32..4 {
        // Read dS[q_half*16..+16, kv16*16..+16] from smem_ds[kv, q] via ldmatrix.x4.trans!
        // smem_ds has stride 80B: row = kv_idx, col = q_idx
        let _ = writeln!(out, "    and.b32 %r32, %r5, 7;"); // kv_in_8 (0..7)
        let _ = writeln!(out, "    shr.u32 %r33, %r5, 3;"); // block_in_4 (0..3): bit0=q_sub8, bit1=kv_sub8
        let _ = writeln!(out, "    and.b32 %r34, %r33, 1;"); // q_sub8 (0..1)
        let _ = writeln!(out, "    shr.u32 %r35, %r33, 1;"); // kv_sub8 (0..1)
        let _ = writeln!(out, "    shl.b32 %r35, %r35, 3;");
        let _ = writeln!(out, "    add.u32 %r32, %r32, %r35;");
        let _ = writeln!(out, "    add.u32 %r32, %r32, {};", kv16 * 16); // kv_row
        let _ = writeln!(out, "    shl.b32 %r36, %r30, 1;");
        let _ = writeln!(out, "    add.u32 %r36, %r36, %r34;"); // q_chunk_8 (0..3)
        let _ = writeln!(out, "    mul.lo.u32 %r32, %r32, 80;");
        let _ = writeln!(out, "    shl.b32 %r36, %r36, 4;");
        let _ = writeln!(out, "    add.u32 %r32, %r32, %r36;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r32;");
        let _ = writeln!(out, "    add.u64 %rd26, %rd19, %rd26;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd26];"
        );
        // Read K[kv16*16..+16, d_half*32..+32] via 2x ldmatrix.x4.trans
        let _ = writeln!(out, "    and.b32 %r32, %r5, 7;");
        let _ = writeln!(out, "    shr.u32 %r33, %r5, 3;");
        let _ = writeln!(out, "    shl.b32 %r34, %r31, 2;");
        let _ = writeln!(out, "    add.u32 %r33, %r34, %r33;");
        let _ = writeln!(out, "    xor.b32 %r33, %r33, %r32;");
        let _ = writeln!(out, "    shl.b32 %r32, %r32, 7;");
        let _ = writeln!(out, "    shl.b32 %r33, %r33, 4;");
        let _ = writeln!(out, "    add.u32 %r32, %r32, %r33;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r32;");
        let _ = writeln!(out, "    add.u64 %rd26, %rd15, %rd26;");
        let lo_off = kv16 * 16 * 128;
        let hi_off = (kv16 * 16 + 8) * 128;
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd26+{lo_off}];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd26+{hi_off}];"
        );
        for (sub, b0, b1) in [
            (0_u32, "%rb4", "%rb8"),
            (1, "%rb5", "%rb9"),
            (2, "%rb6", "%rb10"),
            (3, "%rb7", "%rb11"),
        ] {
            let d0 = sub * 4;
            emit_mma_k16(
                target,
                &format!("%fs{d0}"),
                &format!("%fs{}", d0 + 1),
                &format!("%fs{}", d0 + 2),
                &format!("%fs{}", d0 + 3),
                "%rb0",
                "%rb1",
                "%rb2",
                "%rb3",
                b0,
                b1,
                out,
            );
        }
    }

    // Apply INVERSE 2D AXIAL ROPE to dQ tile and atomically accumulate into p_dq_f32!
    let _ = writeln!(out, "    shl.b32 %r32, %r30, 4;");
    let _ = writeln!(out, "    add.u32 %r32, %r16, %r32;");
    let _ = writeln!(out, "    add.u32 %r32, %r32, %r6;"); // rel_q0
    let _ = writeln!(out, "    shl.b32 %r33, %r31, 5;");
    let _ = writeln!(out, "    shl.b32 %r34, %r7, 1;");
    let _ = writeln!(out, "    add.u32 %r33, %r33, %r34;"); // base_d (even!)
    for hr in 0_u32..2 {
        let _ = writeln!(out, "    add.u32 %r35, %r32, {};", hr * 8);
        let _ = writeln!(out, "    setp.lt.u32 %p5, %r35, %r15;");
        let _ = writeln!(out, "    @!%p5 bra L_VB_DQ_R{hr};");
        let _ = writeln!(out, "    add.u32 %r36, %r14, %r35;"); // tok_q
        // Load coords[tok_q] ONCE for all 4 d8 pairs of this row!
        let _ = writeln!(out, "    mul.wide.u32 %rd26, %r36, 8;");
        let _ = writeln!(out, "    add.u64 %rd26, %rd12, %rd26;");
        let _ = writeln!(out, "    ld.global.v2.f32 {{%ft9, %ft10}}, [%rd26];");
        let _ = writeln!(out, "    setp.ge.f32 %p6, %ft9, {sentinel_check};");
        // Base f32 address for tok_q: dq_head + tok_q * (H * 256)
        let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r36;");
        let _ = writeln!(out, "    shl.b64 %rd27, %rd9, 1;"); // H * 256
        let _ = writeln!(out, "    mul.lo.u64 %rd26, %rd26, %rd27;");
        let _ = writeln!(out, "    add.u64 %rd26, %rd6, %rd26;");
        for sub in 0_u32..4 {
            let fa = sub * 4 + hr * 2;
            let fb = fa + 1;
            let _ = writeln!(out, "    add.u32 %r37, %r33, {};", sub * 8);
            emit_inv_2d_rope_pair(
                &format!("DQ_{hr}_{sub}"),
                &format!("%fs{fa}"),
                &format!("%fs{fb}"),
                "%r37",
                "%ft9",
                "%ft10",
                "%p6",
                "%rd13",
                out,
            );
            let _ = writeln!(out, "    mul.wide.u32 %rd27, %r37, 4;");
            let _ = writeln!(out, "    add.u64 %rd27, %rd26, %rd27;");
            let _ = writeln!(out, "    atom.global.add.f32 %ft11, [%rd27], %fs{fa};");
            let _ = writeln!(out, "    atom.global.add.f32 %ft11, [%rd27+4], %fs{fb};");
        }
        let _ = writeln!(out, "L_VB_DQ_R{hr}:");
    }

    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r16, %r16, 32;");
    let _ = writeln!(out, "    bra L_VB_QLOOP;");

    // ---- FINAL NON-ATOMIC HALF STORE OF dK (with INVERSE 2D AXIAL ROPE!) & dV (2x less VRAM!) ----
    let _ = writeln!(out, "L_VB_STORE_KV:");
    let _ = writeln!(out, "    shl.b32 %r32, %r4, 4;");
    let _ = writeln!(out, "    add.u32 %r32, %r8, %r32;");
    let _ = writeln!(out, "    add.u32 %r32, %r32, %r6;"); // rel_kv0
    let _ = writeln!(out, "    shl.b32 %r33, %r7, 1;"); // base_d = 2*t_in_grp (even!)
    for hr in 0_u32..2 {
        let _ = writeln!(out, "    add.u32 %r35, %r32, {};", hr * 8);
        let _ = writeln!(out, "    setp.lt.u32 %p5, %r35, %r15;");
        let _ = writeln!(out, "    @!%p5 bra L_VB_KV_R{hr};");
        let _ = writeln!(out, "    add.u32 %r36, %r14, %r35;"); // tok_kv
        let _ = writeln!(out, "    mul.wide.u32 %rd26, %r36, 8;");
        let _ = writeln!(out, "    add.u64 %rd26, %rd12, %rd26;");
        let _ = writeln!(out, "    ld.global.v2.f32 {{%ft9, %ft10}}, [%rd26];");
        let _ = writeln!(out, "    setp.ge.f32 %p6, %ft9, {sentinel_check};");
        let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r36;");
        let _ = writeln!(out, "    mul.lo.u64 %rd26, %rd26, %rd9;"); // tok_kv * H * 128 (half stride!)
        let _ = writeln!(out, "    add.u64 %rd29, %rd7, %rd26;"); // dk_half_row
        let _ = writeln!(out, "    add.u64 %rd30, %rd8, %rd26;"); // dv_half_row
        for d8 in 0_u32..8 {
            let fa = d8 * 4 + hr * 2;
            let fb = fa + 1;
            let _ = writeln!(out, "    add.u32 %r37, %r33, {};", d8 * 8);
            emit_inv_2d_rope_pair(
                &format!("DK_{hr}_{d8}"),
                &format!("%fdk{fa}"),
                &format!("%fdk{fb}"),
                "%r37",
                "%ft9",
                "%ft10",
                "%p6",
                "%rd13",
                out,
            );
            let _ = writeln!(out, "    mul.wide.u32 %rd27, %r37, 2;");
            let _ = writeln!(out, "    add.u64 %rd31, %rd29, %rd27;");
            emit_pack_half2(
                target,
                "%rb0",
                &format!("%fdk{fa}"),
                &format!("%fdk{fb}"),
                out,
            );
            let _ = writeln!(out, "    st.global.b32 [%rd31], %rb0;");
            let _ = writeln!(out, "    add.u64 %rd31, %rd30, %rd27;");
            emit_pack_half2(
                target,
                "%rb0",
                &format!("%fdv{fa}"),
                &format!("%fdv{fb}"),
                out,
            );
            let _ = writeln!(out, "    st.global.b32 [%rd31], %rb0;");
        }
        let _ = writeln!(out, "L_VB_KV_R{hr}:");
    }
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
