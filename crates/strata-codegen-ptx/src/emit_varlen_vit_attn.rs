//! Milestone 33/38 — FlashAttention-4 Packed Varlen Block-Diagonal Bidirectional TC Attention
//! with Fused In-Register 2D Axial RoPE across Universal Head Dimensions `D = 64, 80, 96, 128`.
//!
//! M38 FlashAttention-4 & Zero-Copy Upgrades:
//! 1. **Universal Head Dimensions (`D = 64, 80, 96, 128`):** Parameterized `d_pad` (`64` or `128`)
//!    with XOR-swizzled SRAM (`128 B` / `256 B`), zero out-of-bounds global accesses, exact `D/16`
//!    MMA counts, and exact `D/8` chunk-aligned 2D Axial RoPE `(Y, X)` split (`4, 5, 6, 8` chunks).
//! 2. **Register-Resident `Q` (`D=64`):** Keeps all 4 `16x16` `Q` fragments in `%rq0..15`, halving
//!    forward SRAM (`16 KiB -> 8 KiB`) for `4` CTAs/SM occupancy and zero `Q` `ldmatrix` in KV loop!
//! 3. **FA4 Bit-Exact Conditional Softmax Rescaling:** Uses `vote.sync.any.pred` to skip `O` & `l`
//!    rescaling (`2` `ex2` + `32..64` `mul.f32`) whenever `m_new == m_old` across the warp (bit-exact!).
//! 4. **Zero-Copy Packed-QKV Stride:** Accepts `qkv_row_stride_elems` (`H*D` for separate `[Tot,H,D]`
//!    or `3*H*D` for packed `[Tot,3,H,D]` straight from `self.qkv(h)` — zero `contiguous()` copies!).
//! 5. **FA4 5-MMA Backward:** Caches `inv_freq`, `LSE`, and `D_row` in SRAM (`16x` fewer global loads),
//!    uses fire-and-forget `red.global.add.f32` (zero `atom.global.add` stalls!), and defers linear
//!    `dQ` inverse 2D RoPE `R(-theta)` into single-pass `strata_rt_varlen_dq_inv_rope_cast` (`4x`
//!    fewer `sin`/`cos` MUFU ops + fuses `f32 -> half` cast directly into packed `dqkv`!).

use std::fmt::Write;

use crate::emit_flash_attn_tc::{emit_mma_k16, emit_pack_half2};
use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Supported universal head dimensions for FA4 Varlen 2D-RoPE ViT Attention.
pub const VARLEN_VIT_HEAD_DIMS: [u32; 4] = [64, 80, 96, 128];

/// Emit standalone verified PTX containing all M33/M38 FA4 Varlen TC + 2D Axial RoPE kernels.
pub fn emit_varlen_vit_attn_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_varlen_vit_attn_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M33/M38 FA4 Varlen ViT Attention kernels (`fwd_d{64,80,96,128}`, `bwd_prep`,
/// `bwd_d{64,80,96,128}`, and fused `dq_inv_rope_cast`).
pub(crate) fn emit_varlen_vit_attn_kernels(target: PtxTarget, out: &mut String) {
    for hdim in VARLEN_VIT_HEAD_DIMS {
        emit_varlen_vit_attn_tc_fwd_sized(target, hdim, out);
        out.push('\n');
    }
    emit_varlen_vit_attn_bwd_prep(target, out);
    out.push('\n');
    for hdim in VARLEN_VIT_HEAD_DIMS {
        emit_varlen_vit_attn_tc_bwd_sized(target, hdim, out);
        out.push('\n');
    }
    emit_varlen_dq_inv_rope_cast(target, out);
}

/// Unpack one `.b32` half2 (`f16x2` on `sm_75`, `bf16x2` on `sm_80`/`sm_90`) into `(f_lo, f_hi)`.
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

/// Cooperative 128-bit load of `rows x hdim` half tile (zero-padded to `d_pad = 64|128` in XOR-swizzled
/// `smem_base_rd`) from `[TotalTokens, ...]` with arbitrary `row_stride_bytes_rd`, optionally applying
/// **fused in-register 2D Axial RoPE** reading `inv_freq` from `smem_freq_rd` (zero global freq loads!).
///
/// Scratch: `%r28..%r39`, `%rd20..%rd24`, `%p10..%p13`, `%rb20..%rb23`, `%ft4..%ft11`, `%rh0..%rh1`.
#[allow(clippy::too_many_arguments)]
fn emit_coop_load_varlen_sized(
    target: PtxTarget,
    tag: &str,
    rows: u32,
    hdim: u32,
    apply_rope: bool,
    g_head_base_rd: &str,
    row_stride_bytes_rd: &str,
    seq_start_r: &str,
    base_row_r: &str,
    crop_len_r: &str,
    coords_rd: &str,
    smem_freq_rd: &str,
    smem_base_rd: &str,
    out: &mut String,
) {
    let is_d64 = hdim == 64;
    let d_chunks = hdim / 8; // 8, 10, 12, 16
    let d_pad_chunks: u32 = if is_d64 { 8 } else { 16 };
    let chunk_shift: u32 = if is_d64 { 3 } else { 4 };
    let chunk_mask: u32 = d_pad_chunks - 1;
    let row_shift: u32 = if is_d64 { 7 } else { 8 };
    let rows_per_pass = 128 / d_pad_chunks; // 16 for D=64, 8 for D=80/96/128
    let passes = rows / rows_per_pass;
    let y_chunks = d_chunks / 2; // 4, 5, 6, 8 (exact integer for all 4 head dims!)
    let need_chunk_guard = d_chunks < d_pad_chunks;
    let sentinel_check = ptx_f32_hex(-500.0);

    let _ = writeln!(out, "    shr.u32 %r28, %r3, {chunk_shift};");
    let _ = writeln!(out, "    and.b32 %r29, %r3, {chunk_mask};");
    if need_chunk_guard {
        let _ = writeln!(out, "    setp.lt.u32 %p13, %r29, {d_chunks};");
    }
    if apply_rope {
        // chunk < y_chunks -> Y axis (f_base = chunk*4); chunk >= y_chunks -> X axis (f_base = (chunk-y_chunks)*4)
        let _ = writeln!(out, "    setp.ge.u32 %p12, %r29, {y_chunks};");
        let _ = writeln!(out, "    sub.u32 %r34, %r29, {y_chunks};");
        let _ = writeln!(out, "    selp.u32 %r34, %r34, %r29, %p12;");
        let _ = writeln!(out, "    shl.b32 %r34, %r34, 2;"); // f_base in 0..n_freqs-4
        let _ = writeln!(out, "    mul.wide.u32 %rd24, %r34, 4;");
        let _ = writeln!(out, "    add.u64 %rd24, {smem_freq_rd}, %rd24;");
    }

    for pass in 0..passes {
        let row_add = pass * rows_per_pass;
        if row_add == 0 {
            let _ = writeln!(out, "    mov.u32 %r30, %r28;");
        } else {
            let _ = writeln!(out, "    add.u32 %r30, %r28, {row_add};");
        }
        let _ = writeln!(out, "    and.b32 %r31, %r30, 7;");
        let _ = writeln!(out, "    xor.b32 %r31, %r29, %r31;");
        let _ = writeln!(out, "    shl.b32 %r32, %r30, {row_shift};");
        let _ = writeln!(out, "    shl.b32 %r31, %r31, 4;");
        let _ = writeln!(out, "    add.u32 %r32, %r32, %r31;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r32;");
        let _ = writeln!(out, "    add.u64 %rd20, {smem_base_rd}, %rd20;");

        let _ = writeln!(out, "    add.u32 %r33, {base_row_r}, %r30;");
        let _ = writeln!(out, "    setp.lt.u32 %p10, %r33, {crop_len_r};");
        if need_chunk_guard {
            let _ = writeln!(out, "    and.pred %p10, %p10, %p13;");
        }
        let _ = writeln!(out, "    @!%p10 bra L_VL_{tag}_Z{pass};");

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
            let _ = writeln!(out, "    mul.wide.u32 %rd23, %r35, 8;");
            let _ = writeln!(out, "    add.u64 %rd23, {coords_rd}, %rd23;");
            let _ = writeln!(out, "    ld.global.v2.f32 {{%ft4, %ft5}}, [%rd23];");
            let _ = writeln!(out, "    setp.lt.f32 %p11, %ft4, {sentinel_check};");
            let _ = writeln!(out, "    @%p11 bra L_VL_{tag}_ST{pass};");
            let _ = writeln!(out, "    selp.f32 %ft4, %ft5, %ft4, %p12;");
            for p in 0_u32..4 {
                let rb = format!("%rb{}", 20 + p);
                emit_unpack_half2(target, &rb, "%ft6", "%ft7", "%r39", out);
                let foff = p * 4;
                if foff == 0 {
                    let _ = writeln!(out, "    ld.shared.f32 %ft8, [%rd24];");
                } else {
                    let _ = writeln!(out, "    ld.shared.f32 %ft8, [%rd24+{foff}];");
                }
                let _ = writeln!(out, "    mul.f32 %ft8, %ft4, %ft8;");
                let _ = writeln!(out, "    sin.approx.f32 %ft9, %ft8;");
                let _ = writeln!(out, "    cos.approx.f32 %ft10, %ft8;");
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
/// `col_r` (`0..hdim-2`), reading `inv_freq` from `smem_freq_rd`.
#[allow(clippy::too_many_arguments)]
fn emit_inv_2d_rope_pair_smem(
    tag: &str,
    hdim: u32,
    fa: &str,
    fb: &str,
    col_r: &str,
    ny_f: &str,
    nx_f: &str,
    has_rope_p: &str,
    smem_freq_rd: &str,
    out: &mut String,
) {
    let n_freqs = hdim / 4; // 16, 20, 24, 32
    let _ = writeln!(out, "    @!{has_rope_p} bra L_IR_{tag};");
    let _ = writeln!(out, "    shr.u32 %r46, {col_r}, 1;"); // pair 0..hdim/2-1
    let _ = writeln!(out, "    setp.ge.u32 %p14, %r46, {n_freqs};"); // is_x
    let _ = writeln!(out, "    sub.u32 %r47, %r46, {n_freqs};");
    let _ = writeln!(out, "    selp.u32 %r46, %r47, %r46, %p14;"); // freq_idx 0..n_freqs-1
    let _ = writeln!(out, "    selp.f32 %ft4, {nx_f}, {ny_f}, %p14;");
    let _ = writeln!(out, "    mul.wide.u32 %rd28, %r46, 4;");
    let _ = writeln!(out, "    add.u64 %rd28, {smem_freq_rd}, %rd28;");
    let _ = writeln!(out, "    ld.shared.f32 %ft5, [%rd28];");
    let _ = writeln!(out, "    mul.f32 %ft5, %ft4, %ft5;");
    let _ = writeln!(out, "    sin.approx.f32 %ft6, %ft5;");
    let _ = writeln!(out, "    cos.approx.f32 %ft7, %ft5;");
    let _ = writeln!(out, "    mul.f32 %ft8, {fb}, %ft6;");
    let _ = writeln!(out, "    fma.rn.f32 %ft4, {fa}, %ft7, %ft8;");
    let _ = writeln!(out, "    mul.f32 %ft8, {fa}, %ft6;");
    let _ = writeln!(out, "    neg.f32 %ft8, %ft8;");
    let _ = writeln!(out, "    fma.rn.f32 {fb}, {fb}, %ft7, %ft8;");
    let _ = writeln!(out, "    mov.f32 {fa}, %ft4;");
    let _ = writeln!(out, "L_IR_{tag}:");
}

/// FA4 Forward kernel: `strata_rt_varlen_vit_attn_tc_fwd_d{64,80,96,128}`.
///
/// Grid: `(N_tiles, H, 1)` where `tile_map[ctaid.x] = (crop_idx, q_tile_idx)` (`Br=64`, `Bc=32`).
/// Block: `(128, 1, 1)` (4 warps × 16 Q rows).
/// - `D=64`: `Q` permanently in `%rq0..15`, `8.1 KiB` SRAM (`4` CTAs/SM!).
/// - `D=80,96,128`: `32.1 KiB` SRAM (`2` CTAs/SM via `set_func_shared_carveout_max`).
fn emit_varlen_vit_attn_tc_fwd_sized(target: PtxTarget, hdim: u32, out: &mut String) {
    let is_d64 = hdim == 64;
    let d_tiles = hdim / 16; // 4, 5, 6, 8
    let d8_count = hdim / 8; // 8, 10, 12, 16
    let o_regs = d8_count * 4; // 32, 40, 48, 64
    let n_freqs = hdim / 4; // 16, 20, 24, 32
    let row_shift: u32 = if is_d64 { 7 } else { 8 };
    let row_bytes: u32 = if is_d64 { 128 } else { 256 };
    let sym = format!("strata_rt_varlen_vit_attn_tc_fwd_d{hdim}");

    let zero_hex = ptx_f32_hex(0.0);
    let neg_inf = ptx_f32_hex(-1.0e30);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);
    let ln2 = ptx_f32_hex(std::f32::consts::LN_2);

    let _ = writeln!(
        out,
        "// Strata M38 FA4 Varlen Bidirectional TC Attn + 2D Axial RoPE Fwd (D={hdim}, target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry {sym}(");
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
    let _ = writeln!(out, "    .param .u32 p_qkv_row_stride_elems,");
    let _ = writeln!(out, "    .param .f32 p_scale");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<16>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<44>;");
    let _ = writeln!(out, "    .reg .u64 %rd<32>;");
    let _ = writeln!(out, "    .reg .b32 %rb<26>;");
    if is_d64 {
        let _ = writeln!(out, "    .reg .b32 %rq<16>;");
    }
    let _ = writeln!(out, "    .reg .b32 %rp<8>;");
    let _ = writeln!(out, "    .reg .f32 %fo<{o_regs}>;");
    let _ = writeln!(out, "    .reg .f32 %fs<16>;");
    let _ = writeln!(out, "    .reg .f32 %fm<4>;");
    let _ = writeln!(out, "    .reg .f32 %ft<12>;");
    if is_d64 {
        let _ = writeln!(out, "    .shared .align 16 .b8 smem_qkv[8192];");
    } else {
        let _ = writeln!(out, "    .shared .align 16 .b8 smem_q[16384];");
        let _ = writeln!(out, "    .shared .align 16 .b8 smem_k[8192];");
        let _ = writeln!(out, "    .shared .align 16 .b8 smem_v[8192];");
    }
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_freq[32];");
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
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_qkv_row_stride_elems];");
    let _ = writeln!(out, "    ld.param.f32 %ft0, [p_scale];");
    let _ = writeln!(out, "    mul.f32 %ft0, %ft0, {log2e};");

    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;");
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;");
    let _ = writeln!(out, "    shr.u32 %r6, %r5, 2;");
    let _ = writeln!(out, "    and.b32 %r7, %r5, 3;");

    // Cache inv_freq[0..n_freqs] into smem_freq ONCE at CTA start (0 global loads in hot loop!)
    let _ = writeln!(out, "    mov.u64 %rd30, smem_freq;");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r3, {n_freqs};");
    let _ = writeln!(out, "    @!%p0 bra L_VF_FRQ_D;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd8, %rd9;");
    let _ = writeln!(out, "    ld.global.f32 %ft1, [%rd10];");
    let _ = writeln!(out, "    add.u64 %rd10, %rd30, %rd9;");
    let _ = writeln!(out, "    st.shared.f32 [%rd10], %ft1;");
    let _ = writeln!(out, "L_VF_FRQ_D:");
    let _ = writeln!(out, "    bar.sync 0;");

    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r11, %ctaid.y;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r10, 8;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd6, %rd9;");
    let _ = writeln!(out, "    ld.global.u32 %r12, [%rd9];");
    let _ = writeln!(out, "    ld.global.u32 %r13, [%rd9+4];");
    let _ = writeln!(out, "    shl.b32 %r8, %r13, 6;");

    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r12, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd5, %rd9;");
    let _ = writeln!(out, "    ld.global.u32 %r14, [%rd9];");
    let _ = writeln!(out, "    ld.global.u32 %r15, [%rd9+4];");
    let _ = writeln!(out, "    sub.u32 %r15, %r15, %r14;");

    // Q/K/V row stride = p_qkv_row_stride_elems * 2 (%rd9); O row stride = H * hdim * 2 (%rd29)!
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r1, 2;");
    let _ = writeln!(out, "    mul.wide.u32 %rd29, %r0, {};", hdim * 2);
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r11, {};", hdim * 2);
    let _ = writeln!(out, "    add.u64 %rd11, %rd0, %rd10;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd1, %rd10;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd2, %rd10;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd3, %rd10;");

    if is_d64 {
        let _ = writeln!(out, "    mov.u64 %rd15, smem_qkv;");
        let _ = writeln!(out, "    mov.u64 %rd16, smem_qkv;");
        let _ = writeln!(out, "    add.u64 %rd17, %rd16, 4096;");
    } else {
        let _ = writeln!(out, "    mov.u64 %rd15, smem_q;");
        let _ = writeln!(out, "    mov.u64 %rd16, smem_k;");
        let _ = writeln!(out, "    mov.u64 %rd17, smem_v;");
    }

    // Stage Q [64, hdim] WITH FUSED 2D AXIAL ROPE!
    emit_coop_load_varlen_sized(
        target, "Q", 64, hdim, true, "%rd11", "%rd9", "%r14", "%r8", "%r15", "%rd7", "%rd30",
        "%rd15", out,
    );
    let _ = writeln!(out, "    bar.sync 0;");

    // Precompute ldmatrix read coords
    let _ = writeln!(out, "    and.b32 %r20, %r5, 15;");
    let _ = writeln!(out, "    shl.b32 %r21, %r4, 4;");
    let _ = writeln!(out, "    add.u32 %r20, %r21, %r20;");
    let _ = writeln!(out, "    shr.u32 %r21, %r5, 4;");
    let _ = writeln!(out, "    and.b32 %r22, %r20, 7;");
    let _ = writeln!(out, "    shl.b32 %r23, %r20, {row_shift};");

    if is_d64 {
        // Pull ALL 4 16x16 tiles of Q permanently into registers %rq0..%rq15 -> frees smem_qkv!
        for d16 in 0_u32..4 {
            let c_base = d16 * 2;
            let q0 = d16 * 4;
            let _ = writeln!(out, "    add.u32 %r26, %r21, {c_base};");
            let _ = writeln!(out, "    xor.b32 %r26, %r26, %r22;");
            let _ = writeln!(out, "    shl.b32 %r26, %r26, 4;");
            let _ = writeln!(out, "    add.u32 %r26, %r23, %r26;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r26;");
            let _ = writeln!(out, "    add.u64 %rd26, %rd15, %rd26;");
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rq{q0}, %rq{}, %rq{}, %rq{}}}, [%rd26];",
                q0 + 1,
                q0 + 2,
                q0 + 3
            );
        }
        let _ = writeln!(out, "    bar.sync 0;");
    }

    let _ = writeln!(out, "    and.b32 %r24, %r5, 15;");
    let _ = writeln!(out, "    shr.u32 %r25, %r5, 4;");

    for i in 0_u32..o_regs {
        let _ = writeln!(out, "    mov.f32 %fo{i}, {zero_hex};");
    }
    let _ = writeln!(out, "    mov.f32 %fm0, {neg_inf};");
    let _ = writeln!(out, "    mov.f32 %fm1, {neg_inf};");
    let _ = writeln!(out, "    mov.f32 %fm2, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %fm3, {zero_hex};");

    // Bidirectional KV-tile loop (`Bc = 32`)
    let _ = writeln!(out, "    mov.u32 %r16, 0;");
    let _ = writeln!(out, "L_VF_KV_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r16, %r15;");
    let _ = writeln!(out, "    @%p0 bra L_VF_EPILOGUE;");

    emit_coop_load_varlen_sized(
        target, "K", 32, hdim, true, "%rd12", "%rd9", "%r14", "%r16", "%r15", "%rd7", "%rd30",
        "%rd16", out,
    );
    emit_coop_load_varlen_sized(
        target, "V", 32, hdim, false, "%rd13", "%rd9", "%r14", "%r16", "%r15", "%rd7", "%rd30",
        "%rd17", out,
    );
    let _ = writeln!(out, "    bar.sync 0;");

    // 1. S = Q[16, hdim] @ K^T[hdim, 32] -> %fs0..%fs15
    for i in 0_u32..16 {
        let _ = writeln!(out, "    mov.f32 %fs{i}, {zero_hex};");
    }
    for d16 in 0_u32..d_tiles {
        let c_base = d16 * 2;
        let (qa0, qa1, qa2, qa3) = if is_d64 {
            let q0 = d16 * 4;
            (
                format!("%rq{q0}"),
                format!("%rq{}", q0 + 1),
                format!("%rq{}", q0 + 2),
                format!("%rq{}", q0 + 3),
            )
        } else {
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
            (
                "%rb0".to_owned(),
                "%rb1".to_owned(),
                "%rb2".to_owned(),
                "%rb3".to_owned(),
            )
        };
        for kh in 0_u32..2 {
            let k_add = kh * 16;
            let _ = writeln!(out, "    add.u32 %r26, %r24, {k_add};");
            let _ = writeln!(out, "    and.b32 %r27, %r26, 7;");
            let _ = writeln!(out, "    add.u32 %r36, %r25, {c_base};");
            let _ = writeln!(out, "    xor.b32 %r36, %r36, %r27;");
            let _ = writeln!(out, "    shl.b32 %r26, %r26, {row_shift};");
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
                &qa0,
                &qa1,
                &qa2,
                &qa3,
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
                &qa0,
                &qa1,
                &qa2,
                &qa3,
                "%rb5",
                "%rb7",
                out,
            );
        }
    }

    // 2. Scale by scale*log2(e), fast-path skip OOB masking when full 32-col KV tile is in bounds!
    let _ = writeln!(out, "    add.u32 %r26, %r16, 32;");
    let _ = writeln!(out, "    setp.le.u32 %p2, %r26, %r15;");
    let _ = writeln!(out, "    @!%p2 bra L_VF_MASK_TAIL;");
    for idx in 0_u32..16 {
        let _ = writeln!(out, "    mul.f32 %fs{idx}, %fs{idx}, %ft0;");
    }
    let _ = writeln!(out, "    bra L_VF_MAX;");
    let _ = writeln!(out, "L_VF_MASK_TAIL:");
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

    // Row max across 4 cols/lane + 4-lane butterfly
    let _ = writeln!(out, "L_VF_MAX:");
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

    // FA4 Bit-Exact Conditional Softmax Rescaling: skip O/l rescale whenever m_new == m_old across warp!
    let _ = writeln!(out, "    setp.gt.f32 %p10, %ft1, %fm0;");
    let _ = writeln!(out, "    setp.gt.f32 %p11, %ft2, %fm1;");
    let _ = writeln!(out, "    or.pred %p12, %p10, %p11;");
    let _ = writeln!(out, "    vote.sync.any.pred %p12, %p12, 0xffffffff;");
    let _ = writeln!(out, "    @!%p12 bra L_VF_SKIP_RESCALE;");
    let _ = writeln!(out, "    sub.f32 %ft3, %fm0, %ft1;");
    let _ = writeln!(out, "    ex2.approx.f32 %ft3, %ft3;");
    let _ = writeln!(out, "    sub.f32 %ft4, %fm1, %ft2;");
    let _ = writeln!(out, "    ex2.approx.f32 %ft4, %ft4;");
    let _ = writeln!(out, "    mov.f32 %fm0, %ft1;");
    let _ = writeln!(out, "    mov.f32 %fm1, %ft2;");
    let _ = writeln!(out, "    mul.f32 %fm2, %fm2, %ft3;");
    let _ = writeln!(out, "    mul.f32 %fm3, %fm3, %ft4;");
    for d8 in 0_u32..d8_count {
        let b = d8 * 4;
        let _ = writeln!(out, "    mul.f32 %fo{b}, %fo{b}, %ft3;");
        let _ = writeln!(out, "    mul.f32 %fo{}, %fo{}, %ft3;", b + 1, b + 1);
        let _ = writeln!(out, "    mul.f32 %fo{}, %fo{}, %ft4;", b + 2, b + 2);
        let _ = writeln!(out, "    mul.f32 %fo{}, %fo{}, %ft4;", b + 3, b + 3);
    }
    let _ = writeln!(out, "L_VF_SKIP_RESCALE:");

    // P = exp2(S - m_new) + pack into %rp0..%rp7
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

    // 3. O[16, hdim] += P[16, 32] @ V[32, hdim] on Tensor Cores (exact d8_count MMAs!)
    let d_blks = d8_count.div_ceil(4); // 2 for 64, 3 for 80/96, 4 for 128!
    for k16 in 0_u32..2 {
        let (a0, a1, a2, a3) = if k16 == 0 {
            ("%rp0", "%rp1", "%rp2", "%rp3")
        } else {
            ("%rp4", "%rp5", "%rp6", "%rp7")
        };
        let lo_off = k16 * 16 * row_bytes;
        let hi_off = (k16 * 16 + 8) * row_bytes;
        for d_blk in 0_u32..d_blks {
            let _ = writeln!(out, "    and.b32 %r26, %r5, 7;");
            let _ = writeln!(out, "    shr.u32 %r27, %r5, 3;");
            let _ = writeln!(out, "    add.u32 %r27, %r27, {};", d_blk * 4);
            let _ = writeln!(out, "    xor.b32 %r27, %r27, %r26;");
            let _ = writeln!(out, "    shl.b32 %r26, %r26, {row_shift};");
            let _ = writeln!(out, "    shl.b32 %r27, %r27, 4;");
            let _ = writeln!(out, "    add.u32 %r26, %r26, %r27;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd28, %r26;");
            let _ = writeln!(out, "    add.u64 %rd28, %rd17, %rd28;");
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
                let d8 = d_blk * 4 + sub;
                if d8 >= d8_count {
                    continue;
                }
                let d0 = d8 * 4;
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

    // ---- EPILOGUE: Normalize O / l -> O_half [Tot, H, hdim] + LSE_f32 [Tot, H] ----
    let _ = writeln!(out, "L_VF_EPILOGUE:");
    let _ = writeln!(out, "    rcp.approx.f32 %ft1, %fm2;");
    let _ = writeln!(out, "    rcp.approx.f32 %ft2, %fm3;");
    let _ = writeln!(out, "    lg2.approx.f32 %ft3, %fm2;");
    let _ = writeln!(out, "    add.f32 %ft3, %fm0, %ft3;");
    let _ = writeln!(out, "    mul.f32 %ft3, %ft3, {ln2};");
    let _ = writeln!(out, "    lg2.approx.f32 %ft4, %fm3;");
    let _ = writeln!(out, "    add.f32 %ft4, %fm1, %ft4;");
    let _ = writeln!(out, "    mul.f32 %ft4, %ft4, {ln2};");

    let _ = writeln!(out, "    shl.b32 %r20, %r4, 4;");
    let _ = writeln!(out, "    add.u32 %r20, %r8, %r20;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, %r6;");
    for (hr, inv_l, lse_reg) in [(0_u32, "%ft1", "%ft3"), (1, "%ft2", "%ft4")] {
        let _ = writeln!(out, "    add.u32 %r21, %r20, {};", hr * 8);
        let _ = writeln!(out, "    setp.lt.u32 %p1, %r21, %r15;");
        let _ = writeln!(out, "    @!%p1 bra L_VF_ST_R{hr};");
        let _ = writeln!(out, "    add.u32 %r22, %r14, %r21;");
        let _ = writeln!(out, "    setp.eq.u32 %p2, %r7, 0;");
        let _ = writeln!(out, "    @!%p2 bra L_VF_NOLSE_{hr};");
        let _ = writeln!(out, "    mul.lo.u32 %r23, %r22, %r0;");
        let _ = writeln!(out, "    add.u32 %r23, %r23, %r11;");
        let _ = writeln!(out, "    mul.wide.u32 %rd26, %r23, 4;");
        let _ = writeln!(out, "    add.u64 %rd26, %rd4, %rd26;");
        let _ = writeln!(out, "    st.global.f32 [%rd26], {lse_reg};");
        let _ = writeln!(out, "L_VF_NOLSE_{hr}:");
        let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r22;");
        let _ = writeln!(out, "    mul.lo.u64 %rd26, %rd26, %rd29;");
        let _ = writeln!(out, "    add.u64 %rd26, %rd14, %rd26;");
        let _ = writeln!(out, "    shl.b32 %r23, %r7, 2;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd27, %r23;");
        let _ = writeln!(out, "    add.u64 %rd26, %rd26, %rd27;");
        for d8 in 0_u32..d8_count {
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

/// Universal Backward Prep Kernel: `strata_rt_varlen_vit_attn_bwd_prep` (supports ANY `D` divisible by 2!).
/// Computes `D_row[tok * H + h] = sum_{d=0..D-1} O[tok, h, d] * dO[tok, h, d]`.
/// Grid: `(TotalTokens, H, 1)`, Block: `(32, 1, 1)`.
fn emit_varlen_vit_attn_bwd_prep(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_rt_varlen_vit_attn_bwd_prep(");
    let _ = writeln!(out, "    .param .u64 p_o,");
    let _ = writeln!(out, "    .param .u64 p_do,");
    let _ = writeln!(out, "    .param .u64 p_drow,");
    let _ = writeln!(out, "    .param .u32 p_total_tokens,");
    let _ = writeln!(out, "    .param .u32 p_heads,");
    let _ = writeln!(out, "    .param .u32 p_head_dim");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<10>;");
    let _ = writeln!(out, "    .reg .b32 %rb<2>;");
    let _ = writeln!(out, "    .reg .u64 %rd<7>;");
    let _ = writeln!(out, "    .reg .f32 %f<7>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_o];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_do];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_drow];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_total_tokens];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_heads];");
    let _ = writeln!(out, "    ld.param.u32 %r7, [p_head_dim];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.y;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_VBP_EXIT;");
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r2, %r1;");
    let _ = writeln!(out, "    add.u32 %r5, %r5, %r3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r5, %r7;");
    let _ = writeln!(out, "    shl.b64 %rd3, %rd3, 1;"); // row byte offset = (tok*H+h) * D * 2
    let _ = writeln!(out, "    mov.f32 %f5, {zero_hex};");
    let _ = writeln!(out, "    shl.b32 %r8, %r4, 1;"); // d = lane * 2
    let _ = writeln!(out, "L_VBP_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r8, %r7;");
    let _ = writeln!(out, "    @%p0 bra L_VBP_RED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r8, 2;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd3, %rd4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd0, %rd4;");
    let _ = writeln!(out, "    ld.global.b32 %rb0, [%rd5];");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    ld.global.b32 %rb1, [%rd5];");
    emit_unpack_half2(target, "%rb0", "%f0", "%f1", "%r6", out);
    emit_unpack_half2(target, "%rb1", "%f2", "%f3", "%r6", out);
    let _ = writeln!(out, "    fma.rn.f32 %f5, %f0, %f2, %f5;");
    let _ = writeln!(out, "    fma.rn.f32 %f5, %f1, %f3, %f5;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 64;");
    let _ = writeln!(out, "    bra L_VBP_LOOP;");
    let _ = writeln!(out, "L_VBP_RED:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f4, %f5, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f5, %f5, %f4;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r4, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_VBP_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd2, %rd6;");
    let _ = writeln!(out, "    st.global.f32 [%rd6], %f5;");
    let _ = writeln!(out, "L_VBP_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// FA4 5-MMA Tensor Core Bidirectional Backward: `strata_rt_varlen_vit_attn_tc_bwd_d{64,80,96,128}`!
///
/// - `D=64`: `Bc = 64` (4 KV-warps × 16 rows × 64 D), `Br = 32`, `29.5 KiB` SRAM (`2` CTAs/SM).
/// - `D=80,96,128`: `Bc = 32` (2 KV-warps × 2 D-halves of 64), `Br = 32`, `32.4 KiB` SRAM (`smem_ds`
///   aliases `smem_do` after MMA 4).
/// - Caches `inv_freq`, `LSE[32]`, and `D_row[32]` in SRAM; uses fire-and-forget `red.global.add.f32`
///   for `dQ_rot` (deferred `R(-theta)` + cast in `strata_rt_varlen_dq_inv_rope_cast`!) and writes
///   inverse-RoPE `dK_half` & `dV_half` directly with `p_qkv_row_stride_elems` (zero-copy `dqkv`!).
fn emit_varlen_vit_attn_tc_bwd_sized(target: PtxTarget, hdim: u32, out: &mut String) {
    let is_d64 = hdim == 64;
    let bc: u32 = if is_d64 { 64 } else { 32 };
    let bc_shift: u32 = if is_d64 { 6 } else { 5 };
    let d_tiles = hdim / 16; // 4, 5, 6, 8
    let n_freqs = hdim / 4; // 16, 20, 24, 32
    let row_shift: u32 = if is_d64 { 7 } else { 8 };
    let row_bytes: u32 = if is_d64 { 128 } else { 256 };
    let smem_kv_bytes: u32 = bc * row_bytes; // 8192 for ALL 4 head dims!
    let smem_q_bytes: u32 = 32 * row_bytes; // 4096 (D=64) or 8192 (D=80/96/128)
    let smem_ds_bytes: u32 = bc * 80; // 5120 (D=64) or 2560 (aliases smem_do for D>64!)
    let sym = format!("strata_rt_varlen_vit_attn_tc_bwd_d{hdim}");

    let zero_hex = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);
    let sentinel_check = ptx_f32_hex(-500.0);

    let _ = writeln!(
        out,
        "// Strata M38 FA4 Varlen Bidirectional 5-MMA TC Bwd (D={hdim}, Bc={bc}, Br=32, target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry {sym}(");
    let _ = writeln!(out, "    .param .u64 p_q,");
    let _ = writeln!(out, "    .param .u64 p_k,");
    let _ = writeln!(out, "    .param .u64 p_v,");
    let _ = writeln!(out, "    .param .u64 p_do,");
    let _ = writeln!(out, "    .param .u64 p_lse,");
    let _ = writeln!(out, "    .param .u64 p_drow,");
    let _ = writeln!(out, "    .param .u64 p_dq_f32,");
    let _ = writeln!(out, "    .param .u64 p_dk_half,");
    let _ = writeln!(out, "    .param .u64 p_dv_half,");
    let _ = writeln!(out, "    .param .u64 p_cu_seqlens,");
    let _ = writeln!(out, "    .param .u64 p_tile_map,");
    let _ = writeln!(out, "    .param .u64 p_coords,");
    let _ = writeln!(out, "    .param .u64 p_inv_freq,");
    let _ = writeln!(out, "    .param .u32 p_heads,");
    let _ = writeln!(out, "    .param .u32 p_qkv_row_stride_elems,");
    let _ = writeln!(out, "    .param .f32 p_scale");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<16>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<48>;");
    let _ = writeln!(out, "    .reg .u64 %rd<36>;");
    let _ = writeln!(out, "    .reg .b32 %rb<26>;");
    let _ = writeln!(out, "    .reg .b32 %rp<8>;");
    let _ = writeln!(out, "    .reg .b32 %rds<8>;");
    let _ = writeln!(out, "    .reg .f32 %fdk<32>;");
    let _ = writeln!(out, "    .reg .f32 %fdv<32>;");
    let _ = writeln!(out, "    .reg .f32 %fs<16>;");
    let _ = writeln!(out, "    .reg .f32 %fdp<16>;");
    let _ = writeln!(out, "    .reg .f32 %ft<12>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_k[{smem_kv_bytes}];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_v[{smem_kv_bytes}];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_q[{smem_q_bytes}];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_do[{smem_q_bytes}];");
    if is_d64 {
        let _ = writeln!(out, "    .shared .align 16 .b8 smem_ds[{smem_ds_bytes}];");
    }
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_lse[32];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_drow[32];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_freq[32];");
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_do];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_lse];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_drow];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_dq_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_dk_half];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_dv_half];");
    let _ = writeln!(out, "    ld.param.u64 %rd10, [p_cu_seqlens];");
    let _ = writeln!(out, "    ld.param.u64 %rd11, [p_tile_map];");
    let _ = writeln!(out, "    ld.param.u64 %rd12, [p_coords];");
    let _ = writeln!(out, "    ld.param.u64 %rd13, [p_inv_freq];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_heads];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_qkv_row_stride_elems];");
    let _ = writeln!(out, "    ld.param.f32 %ft0, [p_scale];");
    let _ = writeln!(out, "    mov.f32 %ft1, {log2e};");

    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;");
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;");
    let _ = writeln!(out, "    shr.u32 %r6, %r5, 2;");
    let _ = writeln!(out, "    and.b32 %r7, %r5, 3;");

    // Cache inv_freq[0..n_freqs] into smem_freq ONCE!
    let _ = writeln!(out, "    mov.u64 %rd32, smem_freq;");
    let _ = writeln!(out, "    mov.u64 %rd33, smem_lse;");
    let _ = writeln!(out, "    mov.u64 %rd34, smem_drow;");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r3, {n_freqs};");
    let _ = writeln!(out, "    @!%p0 bra L_VB_FRQ_D;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd13, %rd9;");
    let _ = writeln!(out, "    ld.global.f32 %ft2, [%rd14];");
    let _ = writeln!(out, "    add.u64 %rd14, %rd32, %rd9;");
    let _ = writeln!(out, "    st.shared.f32 [%rd14], %ft2;");
    let _ = writeln!(out, "L_VB_FRQ_D:");
    let _ = writeln!(out, "    bar.sync 0;");

    // Warp partitioning: D=64 -> w_kv=%r4 (0..3), w_d=0; D>64 -> w_kv=%r4>>1 (0..1), w_d=%r4&1 (0..1)
    if is_d64 {
        let _ = writeln!(out, "    mov.u32 %r9, %r4;");
        let _ = writeln!(out, "    mov.u32 %r19, 0;");
    } else {
        let _ = writeln!(out, "    shr.u32 %r9, %r4, 1;");
        let _ = writeln!(out, "    and.b32 %r19, %r4, 1;");
    }

    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r11, %ctaid.y;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r10, 8;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd11, %rd9;");
    let _ = writeln!(out, "    ld.global.u32 %r12, [%rd9];");
    let _ = writeln!(out, "    ld.global.u32 %r13, [%rd9+4];");
    let _ = writeln!(out, "    shl.b32 %r8, %r13, {bc_shift};");

    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r12, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd10, %rd9;");
    let _ = writeln!(out, "    ld.global.u32 %r14, [%rd9];");
    let _ = writeln!(out, "    ld.global.u32 %r15, [%rd9+4];");
    let _ = writeln!(out, "    sub.u32 %r15, %r15, %r14;");

    // Strides: Q/K/V/dK/dV = p_qkv_row_stride_elems*2 (%rd9), dO = H*hdim*2 (%rd35), dQ_f32 = H*hdim*4 (%rd35<<1)
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r1, 2;");
    let _ = writeln!(out, "    mul.wide.u32 %rd35, %r0, {};", hdim * 2);
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r11, {};", hdim * 2);
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd14;");
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd14;");
    let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd14;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd14;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd14;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd8, %rd14;");
    let _ = writeln!(out, "    shl.b64 %rd14, %rd14, 1;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd14;");

    let _ = writeln!(out, "    mov.u64 %rd15, smem_k;");
    let _ = writeln!(out, "    mov.u64 %rd16, smem_v;");
    let _ = writeln!(out, "    mov.u64 %rd17, smem_q;");
    let _ = writeln!(out, "    mov.u64 %rd18, smem_do;");
    if is_d64 {
        let _ = writeln!(out, "    mov.u64 %rd19, smem_ds;");
    } else {
        let _ = writeln!(out, "    mov.u64 %rd19, smem_do;"); // aliases smem_do after MMA 4!
    }

    // Stage K [Bc, hdim] WITH FUSED 2D AXIAL ROPE & V [Bc, hdim]
    emit_coop_load_varlen_sized(
        target, "BK", bc, hdim, true, "%rd1", "%rd9", "%r14", "%r8", "%r15", "%rd12", "%rd32",
        "%rd15", out,
    );
    emit_coop_load_varlen_sized(
        target, "BV", bc, hdim, false, "%rd2", "%rd9", "%r14", "%r8", "%r15", "%rd12", "%rd32",
        "%rd16", out,
    );
    let _ = writeln!(out, "    bar.sync 0;");

    for i in 0_u32..32 {
        let _ = writeln!(out, "    mov.f32 %fdk{i}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fdv{i}, {zero_hex};");
    }

    // Precompute KV & Q ldmatrix base lane coords
    let _ = writeln!(out, "    and.b32 %r20, %r5, 15;");
    let _ = writeln!(out, "    shl.b32 %r21, %r9, 4;");
    let _ = writeln!(out, "    add.u32 %r20, %r21, %r20;"); // kv_row 0..Bc-1
    let _ = writeln!(out, "    shr.u32 %r21, %r5, 4;"); // chunk_lo 0..1
    let _ = writeln!(out, "    and.b32 %r22, %r20, 7;");
    let _ = writeln!(out, "    shl.b32 %r23, %r20, {row_shift};");
    let _ = writeln!(out, "    and.b32 %r24, %r5, 15;"); // q_row 0..15

    // Bidirectional Q-tile loop (`Br = 32`)
    let _ = writeln!(out, "    mov.u32 %r16, 0;");
    let _ = writeln!(out, "L_VB_QLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r16, %r15;");
    let _ = writeln!(out, "    @%p0 bra L_VB_STORE_KV;");

    emit_coop_load_varlen_sized(
        target, "BQ", 32, hdim, true, "%rd0", "%rd9", "%r14", "%r16", "%r15", "%rd12", "%rd32",
        "%rd17", out,
    );
    emit_coop_load_varlen_sized(
        target, "BDO", 32, hdim, false, "%rd3", "%rd35", "%r14", "%r16", "%r15", "%rd12", "%rd32",
        "%rd18", out,
    );
    // Stage LSE[32] & D_row[32] for this Q-tile ONCE into smem_lse/smem_drow (16x fewer global loads!)
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r3, 32;");
    let _ = writeln!(out, "    @!%p0 bra L_VB_QSYNC;");
    let _ = writeln!(out, "    add.u32 %r28, %r16, %r3;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r28, %r15;");
    let _ = writeln!(out, "    mov.f32 %ft2, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %ft3, {zero_hex};");
    let _ = writeln!(out, "    @!%p1 bra L_VB_LSST;");
    let _ = writeln!(out, "    add.u32 %r29, %r14, %r28;");
    let _ = writeln!(out, "    mul.lo.u32 %r29, %r29, %r0;");
    let _ = writeln!(out, "    add.u32 %r29, %r29, %r11;");
    let _ = writeln!(out, "    mul.wide.u32 %rd26, %r29, 4;");
    let _ = writeln!(out, "    add.u64 %rd27, %rd4, %rd26;");
    let _ = writeln!(out, "    ld.global.f32 %ft2, [%rd27];");
    let _ = writeln!(out, "    add.u64 %rd27, %rd5, %rd26;");
    let _ = writeln!(out, "    ld.global.f32 %ft3, [%rd27];");
    let _ = writeln!(out, "L_VB_LSST:");
    let _ = writeln!(out, "    mul.wide.u32 %rd26, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd27, %rd33, %rd26;");
    let _ = writeln!(out, "    st.shared.f32 [%rd27], %ft2;");
    let _ = writeln!(out, "    add.u64 %rd27, %rd34, %rd26;");
    let _ = writeln!(out, "    st.shared.f32 [%rd27], %ft3;");
    let _ = writeln!(out, "L_VB_QSYNC:");
    let _ = writeln!(out, "    bar.sync 0;");

    // ---- MMAs 1 & 3: S^T = K[16, hdim] @ Q^T[hdim, 32] AND dP^T = V[16, hdim] @ dO^T[hdim, 32] ----
    for i in 0_u32..16 {
        let _ = writeln!(out, "    mov.f32 %fs{i}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fdp{i}, {zero_hex};");
    }
    for d16 in 0_u32..d_tiles {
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
            let _ = writeln!(out, "    shl.b32 %r25, %r25, {row_shift};");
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

    // ---- Recompute P^T & dS^T reading LSE & D_row from SRAM (0 global loads!) ----
    let _ = writeln!(out, "    shl.b32 %r25, %r9, 4;");
    let _ = writeln!(out, "    add.u32 %r25, %r25, %r6;"); // local_kv_row0 (0..Bc-1)
    let _ = writeln!(out, "    add.u32 %r26, %r8, %r25;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r26, %r15;");
    let _ = writeln!(out, "    add.u32 %r27, %r26, 8;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r27, %r15;");

    for q8 in 0_u32..4 {
        let b = q8 * 4;
        for c_sub in 0_u32..2 {
            let _ = writeln!(out, "    shl.b32 %r28, %r7, 1;");
            let _ = writeln!(out, "    add.u32 %r28, %r28, {};", q8 * 8 + c_sub);
            let _ = writeln!(out, "    add.u32 %r29, %r16, %r28;");
            let _ = writeln!(out, "    setp.lt.u32 %p3, %r29, %r15;");
            let _ = writeln!(out, "    mul.wide.u32 %rd26, %r28, 4;");
            let _ = writeln!(out, "    add.u64 %rd27, %rd33, %rd26;");
            let _ = writeln!(out, "    ld.shared.f32 %ft2, [%rd27];");
            let _ = writeln!(out, "    add.u64 %rd27, %rd34, %rd26;");
            let _ = writeln!(out, "    ld.shared.f32 %ft3, [%rd27];");

            for (hr, kv_p) in [(0_u32, "%p1"), (1, "%p2")] {
                let idx = b + hr * 2 + c_sub;
                let _ = writeln!(out, "    and.pred %p4, {kv_p}, %p3;");
                let _ = writeln!(out, "    mul.f32 %ft4, %fs{idx}, %ft0;");
                let _ = writeln!(out, "    sub.f32 %ft4, %ft4, %ft2;");
                let _ = writeln!(out, "    mul.f32 %ft4, %ft4, %ft1;");
                let _ = writeln!(out, "    ex2.approx.f32 %ft4, %ft4;");
                let _ = writeln!(out, "    selp.f32 %fs{idx}, %ft4, {zero_hex}, %p4;");
                let _ = writeln!(out, "    sub.f32 %ft5, %fdp{idx}, %ft3;");
                let _ = writeln!(out, "    mul.f32 %ft5, %fs{idx}, %ft5;");
                let _ = writeln!(out, "    mul.f32 %fdp{idx}, %ft5, %ft0;");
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
        if is_d64 {
            // Separate smem_ds -> stage dS^T immediately without barrier!
            let _ = writeln!(out, "    mul.lo.u32 %r28, %r25, 80;");
            let _ = writeln!(out, "    shl.b32 %r29, %r7, 2;");
            let _ = writeln!(out, "    add.u32 %r28, %r28, %r29;");
            let _ = writeln!(out, "    add.u32 %r28, %r28, {};", q8 * 16);
            let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r28;");
            let _ = writeln!(out, "    add.u64 %rd26, %rd19, %rd26;");
            let _ = writeln!(out, "    st.shared.b32 [%rd26], %rds{rp_lo};");
            let _ = writeln!(out, "    st.shared.b32 [%rd26+640], %rds{};", rp_lo + 1);
        }
    }

    // ---- MMAs 2 & 4: dV[16, 64] += P^T @ dO AND dK[16, 64] += dS^T @ Q (offset by w_d * 64 for D>64!) ----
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
        let lo_off = q16 * 16 * row_bytes;
        let hi_off = (q16 * 16 + 8) * row_bytes;
        for d_blk in 0_u32..2 {
            let _ = writeln!(out, "    and.b32 %r26, %r5, 7;");
            let _ = writeln!(out, "    shr.u32 %r27, %r5, 3;");
            if is_d64 {
                let _ = writeln!(out, "    add.u32 %r27, %r27, {};", d_blk * 4);
            } else {
                let _ = writeln!(out, "    shl.b32 %r28, %r19, 3;"); // w_d * 8 chunks
                let _ = writeln!(out, "    add.u32 %r27, %r27, %r28;");
                if d_blk > 0 {
                    let _ = writeln!(out, "    add.u32 %r27, %r27, 4;");
                }
            }
            let _ = writeln!(out, "    xor.b32 %r27, %r27, %r26;");
            let _ = writeln!(out, "    shl.b32 %r26, %r26, {row_shift};");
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

    if !is_d64 {
        // Now smem_do is dead! Sync and write dS^T into smem_ds (aliased to smem_do) from w_d == 0!
        let _ = writeln!(out, "    bar.sync 0;");
        let _ = writeln!(out, "    setp.eq.u32 %p5, %r19, 0;");
        let _ = writeln!(out, "    @!%p5 bra L_VB_DS_SYNC;");
        for q8 in 0_u32..4 {
            let rp_lo = if q8 < 2 { q8 * 2 } else { 4 + (q8 - 2) * 2 };
            let _ = writeln!(out, "    mul.lo.u32 %r28, %r25, 80;");
            let _ = writeln!(out, "    shl.b32 %r29, %r7, 2;");
            let _ = writeln!(out, "    add.u32 %r28, %r28, %r29;");
            let _ = writeln!(out, "    add.u32 %r28, %r28, {};", q8 * 16);
            let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r28;");
            let _ = writeln!(out, "    add.u64 %rd26, %rd19, %rd26;");
            let _ = writeln!(out, "    st.shared.b32 [%rd26], %rds{rp_lo};");
            let _ = writeln!(out, "    st.shared.b32 [%rd26+640], %rds{};", rp_lo + 1);
        }
        let _ = writeln!(out, "L_VB_DS_SYNC:");
    }

    // ---- MMA 5: dQ_rot[32, hdim] = dS[32, Bc] @ K_rot[Bc, hdim] -> fire-and-forget red.global.add.f32! ----
    // ZERO inverse 2D RoPE here (linear R(-theta) applied ONCE in strata_rt_varlen_dq_inv_rope_cast!)
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    shr.u32 %r30, %r4, 1;"); // q_half (0..1)
    let _ = writeln!(out, "    and.b32 %r31, %r4, 1;"); // d_half (0..1: 32 cols for D=64, 64 cols for D>64)
    let dq_passes: u32 = if is_d64 { 1 } else { 2 };
    let kv16_count: u32 = bc / 16; // 4 for D=64, 2 for D>64

    for dq_p in 0_u32..dq_passes {
        for i in 0_u32..16 {
            let _ = writeln!(out, "    mov.f32 %fs{i}, {zero_hex};");
        }
        for kv16 in 0_u32..kv16_count {
            let _ = writeln!(out, "    and.b32 %r32, %r5, 7;");
            let _ = writeln!(out, "    shr.u32 %r33, %r5, 3;");
            let _ = writeln!(out, "    and.b32 %r34, %r33, 1;");
            let _ = writeln!(out, "    shr.u32 %r35, %r33, 1;");
            let _ = writeln!(out, "    shl.b32 %r35, %r35, 3;");
            let _ = writeln!(out, "    add.u32 %r32, %r32, %r35;");
            let _ = writeln!(out, "    add.u32 %r32, %r32, {};", kv16 * 16);
            let _ = writeln!(out, "    shl.b32 %r36, %r30, 1;");
            let _ = writeln!(out, "    add.u32 %r36, %r36, %r34;");
            let _ = writeln!(out, "    mul.lo.u32 %r32, %r32, 80;");
            let _ = writeln!(out, "    shl.b32 %r36, %r36, 4;");
            let _ = writeln!(out, "    add.u32 %r32, %r32, %r36;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r32;");
            let _ = writeln!(out, "    add.u64 %rd26, %rd19, %rd26;");
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd26];"
            );

            let _ = writeln!(out, "    and.b32 %r32, %r5, 7;");
            let _ = writeln!(out, "    shr.u32 %r33, %r5, 3;");
            if is_d64 {
                let _ = writeln!(out, "    shl.b32 %r34, %r31, 2;");
                let _ = writeln!(out, "    add.u32 %r33, %r34, %r33;");
            } else {
                let _ = writeln!(out, "    shl.b32 %r34, %r31, 3;"); // d_half * 8 chunks
                let _ = writeln!(out, "    add.u32 %r33, %r34, %r33;");
                if dq_p > 0 {
                    let _ = writeln!(out, "    add.u32 %r33, %r33, 4;");
                }
            }
            let _ = writeln!(out, "    xor.b32 %r33, %r33, %r32;");
            let _ = writeln!(out, "    shl.b32 %r32, %r32, {row_shift};");
            let _ = writeln!(out, "    shl.b32 %r33, %r33, 4;");
            let _ = writeln!(out, "    add.u32 %r32, %r32, %r33;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r32;");
            let _ = writeln!(out, "    add.u64 %rd26, %rd15, %rd26;");
            let lo_off = kv16 * 16 * row_bytes;
            let hi_off = (kv16 * 16 + 8) * row_bytes;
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

        // Fire-and-forget red.global.add.f32 into p_dq_f32 [Tot, H, hdim] (guard col < hdim for D=80,96!)
        let _ = writeln!(out, "    shl.b32 %r32, %r30, 4;");
        let _ = writeln!(out, "    add.u32 %r32, %r16, %r32;");
        let _ = writeln!(out, "    add.u32 %r32, %r32, %r6;");
        if is_d64 {
            let _ = writeln!(out, "    shl.b32 %r33, %r31, 5;");
        } else {
            let _ = writeln!(out, "    shl.b32 %r33, %r31, 6;");
            if dq_p > 0 {
                let _ = writeln!(out, "    add.u32 %r33, %r33, 32;");
            }
        }
        let _ = writeln!(out, "    shl.b32 %r34, %r7, 1;");
        let _ = writeln!(out, "    add.u32 %r33, %r33, %r34;");
        for hr in 0_u32..2 {
            let _ = writeln!(out, "    add.u32 %r35, %r32, {};", hr * 8);
            let _ = writeln!(out, "    setp.lt.u32 %p5, %r35, %r15;");
            let _ = writeln!(out, "    @!%p5 bra L_VB_DQ_{dq_p}_R{hr};");
            let _ = writeln!(out, "    add.u32 %r36, %r14, %r35;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r36;");
            let _ = writeln!(out, "    shl.b64 %rd27, %rd35, 1;");
            let _ = writeln!(out, "    mul.lo.u64 %rd26, %rd26, %rd27;");
            let _ = writeln!(out, "    add.u64 %rd26, %rd6, %rd26;");
            for sub in 0_u32..4 {
                let fa = sub * 4 + hr * 2;
                let fb = fa + 1;
                let _ = writeln!(out, "    add.u32 %r37, %r33, {};", sub * 8);
                if hdim == 80 || hdim == 96 {
                    let _ = writeln!(out, "    setp.lt.u32 %p6, %r37, {hdim};");
                    let _ = writeln!(out, "    @!%p6 bra L_VB_DQS_{dq_p}_{hr}_{sub};");
                }
                let _ = writeln!(out, "    mul.wide.u32 %rd27, %r37, 4;");
                let _ = writeln!(out, "    add.u64 %rd27, %rd26, %rd27;");
                let _ = writeln!(out, "    red.global.add.f32 [%rd27], %fs{fa};");
                let _ = writeln!(out, "    red.global.add.f32 [%rd27+4], %fs{fb};");
                if hdim == 80 || hdim == 96 {
                    let _ = writeln!(out, "L_VB_DQS_{dq_p}_{hr}_{sub}:");
                }
            }
            let _ = writeln!(out, "L_VB_DQ_{dq_p}_R{hr}:");
        }
    }

    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r16, %r16, 32;");
    let _ = writeln!(out, "    bra L_VB_QLOOP;");

    // ---- FINAL NON-ATOMIC HALF STORE OF dK (with INVERSE 2D AXIAL ROPE from smem_freq!) & dV ----
    let _ = writeln!(out, "L_VB_STORE_KV:");
    let _ = writeln!(out, "    shl.b32 %r32, %r9, 4;");
    let _ = writeln!(out, "    add.u32 %r32, %r8, %r32;");
    let _ = writeln!(out, "    add.u32 %r32, %r32, %r6;");
    if is_d64 {
        let _ = writeln!(out, "    shl.b32 %r33, %r7, 1;");
    } else {
        let _ = writeln!(out, "    shl.b32 %r33, %r19, 6;");
        let _ = writeln!(out, "    shl.b32 %r34, %r7, 1;");
        let _ = writeln!(out, "    add.u32 %r33, %r33, %r34;");
    }
    for hr in 0_u32..2 {
        let _ = writeln!(out, "    add.u32 %r35, %r32, {};", hr * 8);
        let _ = writeln!(out, "    setp.lt.u32 %p5, %r35, %r15;");
        let _ = writeln!(out, "    @!%p5 bra L_VB_KV_R{hr};");
        let _ = writeln!(out, "    add.u32 %r36, %r14, %r35;");
        let _ = writeln!(out, "    mul.wide.u32 %rd26, %r36, 8;");
        let _ = writeln!(out, "    add.u64 %rd26, %rd12, %rd26;");
        let _ = writeln!(out, "    ld.global.v2.f32 {{%ft9, %ft10}}, [%rd26];");
        let _ = writeln!(out, "    setp.ge.f32 %p6, %ft9, {sentinel_check};");
        let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r36;");
        let _ = writeln!(out, "    mul.lo.u64 %rd26, %rd26, %rd9;"); // p_qkv_row_stride_elems * 2!
        let _ = writeln!(out, "    add.u64 %rd29, %rd7, %rd26;");
        let _ = writeln!(out, "    add.u64 %rd30, %rd8, %rd26;");
        for d8 in 0_u32..8 {
            let fa = d8 * 4 + hr * 2;
            let fb = fa + 1;
            let _ = writeln!(out, "    add.u32 %r37, %r33, {};", d8 * 8);
            if hdim == 80 || hdim == 96 {
                let _ = writeln!(out, "    setp.lt.u32 %p7, %r37, {hdim};");
                let _ = writeln!(out, "    @!%p7 bra L_VB_KVS_{hr}_{d8};");
            }
            emit_inv_2d_rope_pair_smem(
                &format!("DK_{hr}_{d8}"),
                hdim,
                &format!("%fdk{fa}"),
                &format!("%fdk{fb}"),
                "%r37",
                "%ft9",
                "%ft10",
                "%p6",
                "%rd32",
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
            if hdim == 80 || hdim == 96 {
                let _ = writeln!(out, "L_VB_KVS_{hr}_{d8}:");
            }
        }
        let _ = writeln!(out, "L_VB_KV_R{hr}:");
    }
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M38 Fused Single-Pass `dQ` Inverse 2D Axial RoPE + Native Half Cast (`f32 -> half` or `f32 -> f32`):
/// Applies exact linear `R(-theta)` ONCE per token (eliminating `4x` redundant `sin`/`cos` inside
/// backward Q-loop!) and writes directly into contiguous `[Tot, H, D]` OR packed `[Tot, 3, H, D]` `dqkv`!
///
/// Grid: `(TotalTokens, H, 1)`, Block: `(64, 1, 1)` (covers all pairs for `D <= 128` in 1 pass!).
fn emit_varlen_dq_inv_rope_cast(target: PtxTarget, out: &mut String) {
    let sentinel_check = ptx_f32_hex(-500.0);
    let _ = writeln!(out, ".visible .entry strata_rt_varlen_dq_inv_rope_cast(");
    let _ = writeln!(out, "    .param .u64 p_dq_f32,");
    let _ = writeln!(out, "    .param .u64 p_dq_out,");
    let _ = writeln!(out, "    .param .u64 p_coords,");
    let _ = writeln!(out, "    .param .u64 p_inv_freq,");
    let _ = writeln!(out, "    .param .u32 p_total_tokens,");
    let _ = writeln!(out, "    .param .u32 p_heads,");
    let _ = writeln!(out, "    .param .u32 p_head_dim,");
    let _ = writeln!(out, "    .param .u32 p_out_row_stride_elems,");
    let _ = writeln!(out, "    .param .u32 p_out_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .b32 %rb0;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dq_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_dq_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_coords];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_inv_freq];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_total_tokens];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_heads];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_head_dim];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_out_row_stride_elems];");
    let _ = writeln!(out, "    ld.param.u32 %r4, [p_out_is_half];");

    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.x;"); // tok
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.y;"); // head
    let _ = writeln!(out, "    mov.u32 %r7, %tid.x;"); // pair 0..D/2-1
    let _ = writeln!(out, "    shr.u32 %r8, %r2, 1;"); // D/2
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r7, %r8;");
    let _ = writeln!(out, "    or.pred %p0, %p0, %p1;");
    let _ = writeln!(out, "    @%p0 bra L_DQC_EXIT;");

    // Load dq_f32[tok, head, 2*pair..2*pair+1]
    let _ = writeln!(out, "    mul.lo.u32 %r9, %r5, %r1;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, %r6;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r9, %r2;");
    let _ = writeln!(out, "    shl.b32 %r10, %r7, 1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd5, %r10;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd4, %rd5;");
    let _ = writeln!(out, "    shl.b64 %rd4, %rd4, 2;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd4;");
    let _ = writeln!(out, "    ld.global.v2.f32 {{%f0, %f1}}, [%rd4];");

    // Apply exact inverse 2D Axial RoPE R(-theta) when coords[tok].y >= -500.0
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r5, 8;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd2, %rd6;");
    let _ = writeln!(out, "    ld.global.v2.f32 {{%f2, %f3}}, [%rd6];");
    let _ = writeln!(out, "    setp.lt.f32 %p2, %f2, {sentinel_check};");
    let _ = writeln!(out, "    @%p2 bra L_DQC_STORE;");
    let _ = writeln!(out, "    shr.u32 %r11, %r2, 2;"); // n_freqs = D/4
    let _ = writeln!(out, "    setp.ge.u32 %p3, %r7, %r11;"); // is_x
    let _ = writeln!(out, "    sub.u32 %r9, %r7, %r11;");
    let _ = writeln!(out, "    selp.u32 %r9, %r9, %r7, %p3;");
    let _ = writeln!(out, "    selp.f32 %f4, %f3, %f2, %p3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f5, [%rd7];");
    let _ = writeln!(out, "    mul.f32 %f5, %f4, %f5;");
    let _ = writeln!(out, "    sin.approx.f32 %f6, %f5;");
    let _ = writeln!(out, "    cos.approx.f32 %f7, %f5;");
    let _ = writeln!(out, "    mul.f32 %f8, %f1, %f6;");
    let _ = writeln!(out, "    fma.rn.f32 %f9, %f0, %f7, %f8;");
    let _ = writeln!(out, "    mul.f32 %f8, %f0, %f6;");
    let _ = writeln!(out, "    neg.f32 %f8, %f8;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f1, %f7, %f8;");
    let _ = writeln!(out, "    mov.f32 %f0, %f9;");

    // Store to dq_out[tok * out_row_stride_elems + head * head_dim + 2*pair]
    let _ = writeln!(out, "L_DQC_STORE:");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r5, %r3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r6, %r2;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd8, %rd9;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd8, %rd5;");
    let _ = writeln!(out, "    setp.ne.u32 %p4, %r4, 0;");
    let _ = writeln!(out, "    @%p4 bra L_DQC_HALF;");
    let _ = writeln!(out, "    shl.b64 %rd8, %rd8, 2;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd1, %rd8;");
    let _ = writeln!(out, "    st.global.v2.f32 [%rd8], {{%f0, %f1}};");
    let _ = writeln!(out, "    bra L_DQC_EXIT;");
    let _ = writeln!(out, "L_DQC_HALF:");
    let _ = writeln!(out, "    shl.b64 %rd8, %rd8, 1;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd1, %rd8;");
    emit_pack_half2(target, "%rb0", "%f0", "%f1", out);
    let _ = writeln!(out, "    st.global.b32 [%rd8], %rb0;");
    let _ = writeln!(out, "L_DQC_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
