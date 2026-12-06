//! Milestone 27 — Tensor Core FlashAttention-2 Forward (`D=64` & `D=128`) & Backward Prep PTX.
//!
//! Hardware architecture (`Br = 64` query rows/CTA, `Bc = 32` KV rows/tile, 4 warps = 128 threads):
//! - Warp-split-Q: each of the 4 warps owns 16 query rows and accumulates `O[16, D]` in FP32
//!   registers with register-resident online softmax (only 2-step 4-lane `shfl.sync.bfly.b32`!).
//! - Zero `O(T^2)` HBM materialization and ZERO SRAM round-trip for `S` or `P`: `P = exp2(S - m)`
//!   packs straight from `Q @ K^T` FP32 accumulators into `f16x2` (`sm_75`) / `bf16x2` (`sm_80`/`sm_90`)
//!   `A`-operand registers feeding `O += P @ V` Tensor Core `mma.sync`!
//! - Full **Grouped Query Attention (GQA `H_q != H_kv`)**, **causal block skipping (~2x speedup)**,
//!   **sliding-window local attention**, **arbitrary unaligned `T`**, and **both `[B, H, T, D]` and
//!   `[B, T, H, D]` zero-copy layouts**!

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Supported universal head dimensions for FA4 Tensor Core FlashAttention.
pub const FLASH_ATTN_HEAD_DIMS: [u32; 4] = [64, 80, 96, 128];

/// Emit a standalone verified PTX module containing ONLY the M27/M38 FA4 Tensor Core FlashAttention
/// kernels (`fwd_d{64,80,96,128}`, `bwd_prep`, `bwd_d{64,80,96,128}`).
pub fn emit_flash_attn_tc_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_flash_attn_tc_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all Milestone 27/38/46 FA4 Tensor Core FlashAttention kernels (`fwd_d{64,80,96,128}`,
/// `bwd_prep`, fused `bwd_d{64,80,96,128}`, and atomic-free split-loop `fa4_bwd_dkv`/`fa4_bwd_dq`).
pub(crate) fn emit_flash_attn_tc_kernels(target: PtxTarget, out: &mut String) {
    for hdim in FLASH_ATTN_HEAD_DIMS {
        if target.supports_cp_async() {
            crate::emit_flash_attn_sm80::emit_flash_attn_sm80_fwd_sized(target, hdim, out);
        } else {
            emit_flash_attn_tc_fwd_sized(target, hdim, out);
        }
        out.push('\n');
    }
    emit_flash_attn_tc_bwd_prep(target, out);
    out.push('\n');
    for hdim in FLASH_ATTN_HEAD_DIMS {
        crate::emit_flash_attn_tc_bwd::emit_flash_attn_tc_bwd_sized(target, hdim, out);
        out.push('\n');
        crate::emit_flash_attn_tc_bwd::emit_flash_attn_fa4_bwd_dkv_sized(target, hdim, out);
        out.push('\n');
        crate::emit_flash_attn_sm80::emit_flash_attn_fa4_bwd_dq_sized(target, hdim, out);
        out.push('\n');
    }
}

/// Emit `cvt` + pack of two FP32 scalars `(f_lo, f_hi)` into one packed `.b32` half-pair `dst_b32`
/// (`f16x2` on `sm_75`, `bf16x2` on `sm_80`/`sm_90`). Uses temporary `.b16` regs `%rh0, %rh1`.
pub(crate) fn emit_pack_half2(
    target: PtxTarget,
    dst_b32: &str,
    f_lo: &str,
    f_hi: &str,
    out: &mut String,
) {
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cvt.rn.bf16x2.f32 {dst_b32}, {f_hi}, {f_lo};");
    } else {
        let _ = writeln!(out, "    cvt.rn.f16.f32 %rh0, {f_lo};");
        let _ = writeln!(out, "    cvt.rn.f16.f32 %rh1, {f_hi};");
        let _ = writeln!(out, "    mov.b32 {dst_b32}, {{%rh0, %rh1}};");
    }
}

/// Emit `mma.sync` for one `16x8` accumulator tile over `k = 16` (`2x m16n8k8` on `sm_75` or
/// `1x m16n8k16` on `sm_80`/`sm_90`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_mma_k16(
    target: PtxTarget,
    d0: &str,
    d1: &str,
    d2: &str,
    d3: &str,
    a0: &str,
    a1: &str,
    a2: &str,
    a3: &str,
    b0: &str,
    b1: &str,
    out: &mut String,
) {
    if target.supports_cp_async() {
        let _ = writeln!(
            out,
            "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}, {a2}, {a3}}}, {{{b0}, {b1}}}, {{{d0}, {d1}, {d2}, {d3}}};"
        );
    } else {
        let _ = writeln!(
            out,
            "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}}}, {{{b0}}}, {{{d0}, {d1}, {d2}, {d3}}};"
        );
        let _ = writeln!(
            out,
            "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{{d0}, {d1}, {d2}, {d3}}}, {{{a2}, {a3}}}, {{{b1}}}, {{{d0}, {d1}, {d2}, {d3}}};"
        );
    }
}

/// Emit cooperative 128-bit load of `rows x hdim` half matrix (zero-padded to `d_pad = 64|128`)
/// from global memory into XOR-swizzled shared memory (`smem_base_rd`), handling both `row < seq_len`
/// and `chunk < hdim/8` predication cleanly (zero-filling OOB).
/// Uses `tid` (`%r3`, 0..127), `base_row_r`, `seq_r`, `g_base_rd`, `row_stride_bytes_rd`, and
/// scratch regs `%r28..%r33`, `%rd20..%rd23`, `%p10..%p11`, `%rb20..%rb23`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_coop_load_half_tile(
    target: PtxTarget,
    tag: &str,
    rows: u32,
    hdim: u32,
    g_base_rd: &str,
    row_stride_bytes_rd: &str,
    base_row_r: &str,
    seq_r: &str,
    smem_base_rd: &str,
    out: &mut String,
) {
    let is_d64 = hdim == 64;
    let d_chunks = hdim / 8; // 8, 10, 12, 16
    let d_pad_chunks: u32 = if is_d64 { 8 } else { 16 };
    let total_chunks = rows * d_pad_chunks;
    let passes = total_chunks / 128; // 2 passes for 32x64, 4 passes for 64x64 or 32x128, 8 passes for 64x128
    let rows_per_pass = 128 / d_pad_chunks; // 16 for D=64, 8 for D=80/96/128
    let chunk_shift = if is_d64 { 3_u32 } else { 4_u32 };
    let chunk_mask = d_pad_chunks - 1;
    let row_shift = if is_d64 { 7_u32 } else { 8_u32 };
    let need_chunk_guard = d_chunks < d_pad_chunks;

    // %r28 = tid >> chunk_shift (local row in pass), %r29 = tid & chunk_mask (chunk in 0..d_pad_chunks-1)
    let _ = writeln!(out, "    shr.u32 %r28, %r3, {chunk_shift};");
    let _ = writeln!(out, "    and.b32 %r29, %r3, {chunk_mask};");
    if need_chunk_guard {
        let _ = writeln!(out, "    setp.lt.u32 %p11, %r29, {d_chunks};");
    }
    for pass in 0..passes {
        let row_add = pass * rows_per_pass;
        if row_add == 0 {
            let _ = writeln!(out, "    mov.u32 %r30, %r28;");
        } else {
            let _ = writeln!(out, "    add.u32 %r30, %r28, {row_add};");
        }
        // swz_chunk = chunk ^ (local_row & 7)
        let _ = writeln!(out, "    and.b32 %r31, %r30, 7;");
        let _ = writeln!(out, "    xor.b32 %r31, %r29, %r31;");
        let _ = writeln!(out, "    shl.b32 %r32, %r30, {row_shift};");
        let _ = writeln!(out, "    shl.b32 %r31, %r31, 4;");
        let _ = writeln!(out, "    add.u32 %r32, %r32, %r31;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r32;");
        let _ = writeln!(out, "    add.u64 %rd20, {smem_base_rd}, %rd20;");

        // global_row = base_row + local_row
        let _ = writeln!(out, "    add.u32 %r33, {base_row_r}, %r30;");
        let _ = writeln!(out, "    setp.lt.u32 %p10, %r33, {seq_r};");
        if need_chunk_guard {
            let _ = writeln!(out, "    and.pred %p10, %p10, %p11;");
        }
        let _ = writeln!(out, "    cvt.u64.u32 %rd21, %r33;");
        let _ = writeln!(out, "    mul.lo.u64 %rd21, %rd21, {row_stride_bytes_rd};");
        let _ = writeln!(out, "    shl.b32 %r31, %r29, 4;"); // chunk * 16 bytes
        let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r31;");
        let _ = writeln!(out, "    add.u64 %rd21, %rd21, %rd22;");
        let _ = writeln!(out, "    add.u64 %rd21, {g_base_rd}, %rd21;");

        if target.supports_cp_async() {
            let _ = writeln!(out, "    @%p10 bra L_CP_{tag}_{pass};");
            let _ = writeln!(out, "    mov.b32 %rb20, 0;");
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd20], {{%rb20, %rb20, %rb20, %rb20}};"
            );
            let _ = writeln!(out, "    bra L_CP_DONE_{tag}_{pass};");
            let _ = writeln!(out, "L_CP_{tag}_{pass}:");
            let _ = writeln!(out, "    cp.async.ca.shared.global [%rd20], [%rd21], 16;");
            let _ = writeln!(out, "L_CP_DONE_{tag}_{pass}:");
        } else {
            let _ = writeln!(out, "    mov.b32 %rb20, 0;");
            let _ = writeln!(out, "    mov.b32 %rb21, 0;");
            let _ = writeln!(out, "    mov.b32 %rb22, 0;");
            let _ = writeln!(out, "    mov.b32 %rb23, 0;");
            let _ = writeln!(out, "    @!%p10 bra L_LDZ_{tag}_{pass};");
            let _ = writeln!(
                out,
                "    ld.global.v4.b32 {{%rb20, %rb21, %rb22, %rb23}}, [%rd21];"
            );
            let _ = writeln!(out, "L_LDZ_{tag}_{pass}:");
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd20], {{%rb20, %rb21, %rb22, %rb23}};"
            );
        }
    }
}

/// Grid: `(ceil(seq_len / 64), batch * heads_q, 1)`, Block: `(128, 1, 1)` (4 warps = 16 Q rows/warp).
fn emit_flash_attn_tc_fwd_sized(target: PtxTarget, hdim: u32, out: &mut String) {
    let is_d64 = hdim == 64;
    let d_tiles = hdim / 16; // 4 for D=64, 8 for D=128
    let o_regs = (hdim / 8) * 4; // 32 for D=64, 64 for D=128
    let row_shift = if is_d64 { 7_u32 } else { 8_u32 };
    let sym = format!("strata_rt_flash_attn_tc_fwd_d{hdim}");
    let neg_inf = ptx_f32_hex(-1e30_f32);
    let neg_clamp = ptx_f32_hex(-1e20_f32);
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);
    let ln2 = ptx_f32_hex(std::f32::consts::LN_2);

    let _ = writeln!(
        out,
        "// Strata M27 Tensor Core FlashAttention-2 Forward (D={hdim}, Br=64, Bc=32, GQA+Causal+Window, target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry {sym}(");
    let _ = writeln!(out, "    .param .u64 p_q,");
    let _ = writeln!(out, "    .param .u64 p_k,");
    let _ = writeln!(out, "    .param .u64 p_v,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u64 p_lse,");
    let _ = writeln!(out, "    .param .u32 p_batch,");
    let _ = writeln!(out, "    .param .u32 p_seq,");
    let _ = writeln!(out, "    .param .u32 p_heads_q,");
    let _ = writeln!(out, "    .param .u32 p_heads_kv,");
    let _ = writeln!(out, "    .param .f32 p_scale,");
    let _ = writeln!(out, "    .param .u32 p_causal,");
    let _ = writeln!(out, "    .param .u32 p_window,");
    let _ = writeln!(out, "    .param .u32 p_layout_bthd");
    let _ = writeln!(out, ")");
    if is_d64 {
        let _ = writeln!(out, ".maxntid 128, 1, 1");
        let _ = writeln!(out, ".minnctapersm 3");
    }
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<16>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<44>;");
    let _ = writeln!(out, "    .reg .u64 %rd<28>;");
    let _ = writeln!(out, "    .reg .b32 %rb<28>;");
    if is_d64 {
        // Keep all 4 16x16 Q tiles permanently in registers (%rq0..%rq15)!
        let _ = writeln!(out, "    .reg .b32 %rq<16>;");
    }
    let _ = writeln!(out, "    .reg .b32 %rp<8>;"); // packed P [16x32] = 2 k16 blocks x 4 A regs
    let _ = writeln!(out, "    .reg .f32 %fo<{o_regs}>;");
    let _ = writeln!(out, "    .reg .f32 %fs<16>;"); // S [16x32] = 4 16x8 tiles
    let _ = writeln!(out, "    .reg .f32 %fm<4>;"); // m0, m1, l0, l1
    let _ = writeln!(out, "    .reg .f32 %ft<12>;");

    // For D=64: smem_kv[8192] holds Q(64x64 = 8KiB) in prologue, then K(32x64 = 4KiB) + V(32x64 = 4KiB)!
    // For D=128: smem_q[16384] + smem_k[8192] + smem_v[8192] = 32 KiB!
    if is_d64 {
        let _ = writeln!(out, "    .shared .align 16 .b8 smem_qkv[8192];");
    } else {
        let _ = writeln!(out, "    .shared .align 16 .b8 smem_q[16384];");
        let _ = writeln!(out, "    .shared .align 16 .b8 smem_k[8192];");
        let _ = writeln!(out, "    .shared .align 16 .b8 smem_v[8192];");
    }
    let _ = writeln!(out);

    // Load parameters & compute head/batch offsets with zero-copy GQA + [B,H,T,D] / [B,T,H,D] strides!
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_lse];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_batch];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_seq];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_heads_q];");
    let _ = writeln!(out, "    ld.param.u32 %r10, [p_heads_kv];");
    let _ = writeln!(out, "    ld.param.f32 %ft0, [p_scale];");
    let _ = writeln!(out, "    mul.f32 %ft0, %ft0, {log2e};"); // scale_log2e!
    let _ = writeln!(out, "    ld.param.u32 %r11, [p_causal];");
    let _ = writeln!(out, "    ld.param.u32 %r12, [p_window];");
    let _ = writeln!(out, "    ld.param.u32 %r13, [p_layout_bthd];");

    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // tid 0..127
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;"); // warp_id 0..3
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;"); // lane 0..31
    let _ = writeln!(out, "    shr.u32 %r6, %r5, 2;"); // group_id 0..7
    let _ = writeln!(out, "    and.b32 %r7, %r5, 3;"); // t_in_group 0..3
    let _ = writeln!(out, "    mov.u32 %r8, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r8, %r8, 6;"); // cta_q_base = ctaid.x * 64
    let _ = writeln!(out, "    shl.b32 %r9, %r4, 4;");
    let _ = writeln!(out, "    add.u32 %r9, %r8, %r9;"); // warp_q_base = cta_q_base + warp_id * 16

    // Compute (b, h_q, h_kv) from ctaid.y = b * heads_q + h_q
    let _ = writeln!(out, "    mov.u32 %r14, %ctaid.y;"); // bh_q
    let _ = writeln!(out, "    div.u32 %r15, %r14, %r2;"); // b
    let _ = writeln!(out, "    rem.u32 %r16, %r14, %r2;"); // h_q
    let _ = writeln!(out, "    div.u32 %r17, %r2, %r10;"); // gqa_ratio = heads_q / heads_kv
    let _ = writeln!(out, "    div.u32 %r18, %r16, %r17;"); // h_kv = h_q / gqa_ratio

    // Layout strides (in bytes!):
    // If layout_bthd == 0 ([B, H, T, D]):
    //   q_row_stride_B = D*2, q_base = (bh_q * seq * D) * 2
    //   kv_row_stride_B = D*2, kv_base = ((b * heads_kv + h_kv) * seq * D) * 2
    // If layout_bthd != 0 ([B, T, H, D]):
    //   q_row_stride_B = heads_q * D * 2, q_base = (b * seq * heads_q * D + h_q * D) * 2
    //   kv_row_stride_B = heads_kv * D * 2, kv_base = (b * seq * heads_kv * D + h_kv * D) * 2
    let _ = writeln!(out, "    setp.ne.u32 %p0, %r13, 0;");
    let _ = writeln!(out, "    @%p0 bra L_LAY_BTHD;");
    // [B, H, T, D]
    let _ = writeln!(out, "    mov.u64 %rd5, {};", hdim * 2); // q_row_stride_B
    let _ = writeln!(out, "    mov.u64 %rd6, {};", hdim * 2); // kv_row_stride_B
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r14, %r1;");
    let _ = writeln!(out, "    mul.lo.u64 %rd7, %rd7, {};", hdim * 2);
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd7;"); // Q head base
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd7;"); // O head base
    let _ = writeln!(out, "    mad.lo.u32 %r19, %r15, %r10, %r18;"); // bh_kv
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r19, %r1;");
    let _ = writeln!(out, "    mul.lo.u64 %rd8, %rd8, {};", hdim * 2);
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd8;"); // K head base
    let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd8;"); // V head base
    let _ = writeln!(out, "    bra L_LAY_DONE;");
    let _ = writeln!(out, "L_LAY_BTHD:");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r2, {};", hdim * 2); // q_row_stride_B
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r10, {};", hdim * 2); // kv_row_stride_B
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r15, %r1;");
    let _ = writeln!(out, "    mul.lo.u64 %rd7, %rd7, %rd5;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r16, {};", hdim * 2);
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd8;");
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd7;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r15, %r1;");
    let _ = writeln!(out, "    mul.lo.u64 %rd7, %rd7, %rd6;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r18, {};", hdim * 2);
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd8;");
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd7;");
    let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd7;");
    let _ = writeln!(out, "L_LAY_DONE:");

    // LSE[bh_q, 0]
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r14, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd7, %rd7, 2;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd4, %rd7;");

    // SRAM base pointers
    if is_d64 {
        let _ = writeln!(out, "    mov.u64 %rd9, smem_qkv;"); // smem_q (prologue) & smem_k (loop)
        let _ = writeln!(out, "    add.u64 %rd10, %rd9, 4096;"); // smem_v (loop)
    } else {
        let _ = writeln!(out, "    mov.u64 %rd9, smem_q;");
        let _ = writeln!(out, "    mov.u64 %rd10, smem_k;");
        let _ = writeln!(out, "    mov.u64 %rd11, smem_v;");
    }

    // ---- PROLOGUE: Load Q [64 x hdim] into SRAM ----
    emit_coop_load_half_tile(
        target, "Q", 64, hdim, "%rd0", "%rd5", "%r8", "%r1", "%rd9", out,
    );
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cp.async.commit_group;");
        let _ = writeln!(out, "    cp.async.wait_group 0;");
    }
    let _ = writeln!(out, "    bar.sync 0;");

    // Precompute `ldmatrix` lane coordinates!
    // For Q & V (`row_in_16 = lane & 15`, `sub = lane >> 4`):
    let _ = writeln!(out, "    and.b32 %r20, %r5, 15;"); // qv_row_in_16
    let _ = writeln!(out, "    shr.u32 %r21, %r5, 4;"); // qv_sub (0 or 1)
    let _ = writeln!(out, "    and.b32 %r22, %r20, 7;"); // qv_row_mod8
    // For Q: warp row base = warp_id * 16 + qv_row_in_16
    let _ = writeln!(out, "    shl.b32 %r23, %r4, 4;");
    let _ = writeln!(out, "    add.u32 %r23, %r23, %r20;"); // q_smem_row
    let _ = writeln!(out, "    shl.b32 %r24, %r23, {row_shift};"); // q_row_byte_off

    if is_d64 {
        // Pull ALL 4 16x16 tiles of Q permanently into registers %rq0..%rq15!
        for dt in 0..4_u32 {
            let c0 = dt * 2;
            let _ = writeln!(out, "    add.u32 %r25, %r21, {c0};");
            let _ = writeln!(out, "    xor.b32 %r25, %r25, %r22;");
            let _ = writeln!(out, "    shl.b32 %r25, %r25, 4;");
            let _ = writeln!(out, "    add.u32 %r25, %r24, %r25;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd12, %r25;");
            let _ = writeln!(out, "    add.u64 %rd12, %rd9, %rd12;");
            let q0 = dt * 4;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rq{q0}, %rq{}, %rq{}, %rq{}}}, [%rd12];",
                q0 + 1,
                q0 + 2,
                q0 + 3
            );
        }
        // Barrier before reusing `smem_qkv` for K & V!
        let _ = writeln!(out, "    bar.sync 0;");
    }

    // Precompute K `ldmatrix.x4` base lane coords (`row_in_16 = ((lane>>4)<<3)|(lane&7)`, `k_sub = (lane>>3)&1`)
    let _ = writeln!(out, "    and.b32 %r25, %r5, 7;"); // k_row_mod8
    let _ = writeln!(out, "    shl.b32 %r26, %r21, 3;");
    let _ = writeln!(out, "    or.b32 %r26, %r26, %r25;"); // k_row_in_16
    let _ = writeln!(out, "    shr.u32 %r27, %r5, 3;");
    let _ = writeln!(out, "    and.b32 %r27, %r27, 1;"); // k_sub (0 or 1)
    let _ = writeln!(out, "    shl.b32 %r34, %r26, {row_shift};"); // k_row_byte_off (n_half=0; n_half=1 is +16*row_bytes!)
    let _ = writeln!(out, "    shl.b32 %r35, %r20, {row_shift};"); // v_row_byte_off (k_half=0; k_half=1 is +16*row_bytes!)

    // Initialize O accumulators to 0, m0=m1=-1e30, l0=l1=0
    for i in 0..o_regs {
        let _ = writeln!(out, "    mov.f32 %fo{i}, {zero_hex};");
    }
    let _ = writeln!(out, "    mov.f32 %fm0, {neg_inf};"); // m_row0
    let _ = writeln!(out, "    mov.f32 %fm1, {neg_inf};"); // m_row1
    let _ = writeln!(out, "    mov.f32 %fm2, {zero_hex};"); // l_row0
    let _ = writeln!(out, "    mov.f32 %fm3, {zero_hex};"); // l_row1

    // Compute KV loop bounds `[kv_start, kv_end)` with exact causal + sliding-window block skipping!
    // %r36 = kv_base, %r37 = kv_end
    let _ = writeln!(out, "    mov.u32 %r36, 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r12, 0;"); // no window?
    let _ = writeln!(out, "    @%p1 bra L_WIN_SKIP;");
    let _ = writeln!(out, "    sub.u32 %r38, %r12, 1;"); // win - 1
    let _ = writeln!(out, "    setp.gt.u32 %p2, %r8, %r38;"); // cta_q_base > win - 1?
    let _ = writeln!(out, "    @!%p2 bra L_WIN_SKIP;");
    let _ = writeln!(out, "    sub.u32 %r36, %r8, %r38;");
    let _ = writeln!(out, "    and.b32 %r36, %r36, 0xffffffe0;"); // align down to 32
    let _ = writeln!(out, "L_WIN_SKIP:");

    let _ = writeln!(out, "    mov.u32 %r37, %r1;"); // kv_end = seq_len
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r11, 0;"); // not causal?
    let _ = writeln!(out, "    @%p1 bra L_CAUS_LIM_DONE;");
    let _ = writeln!(out, "    add.u32 %r38, %r8, 64;");
    let _ = writeln!(out, "    min.u32 %r37, %r37, %r38;"); // causal: skip all kv >= cta_q_base + 64!
    let _ = writeln!(out, "L_CAUS_LIM_DONE:");

    // Precompute this thread's 2 query row indices (%r38 = q_row0, %r39 = q_row1)
    let _ = writeln!(out, "    add.u32 %r38, %r9, %r6;"); // warp_q_base + group_id
    let _ = writeln!(out, "    add.u32 %r39, %r38, 8;"); // warp_q_base + group_id + 8
    let _ = writeln!(out, "    shl.b32 %r40, %r7, 1;"); // t * 2

    let smem_k_rd = if is_d64 { "%rd9" } else { "%rd10" };
    let smem_v_rd = if is_d64 { "%rd10" } else { "%rd11" };
    let d_pad: u32 = if is_d64 { 64 } else { 128 };
    let half16_bytes = 16 * d_pad * 2; // 2048 for D=64, 4096 for D=80/96/128

    // ==================== MAIN KV TILE LOOP (`kv_base += 32`) ====================
    let _ = writeln!(out, "L_KV_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r36, %r37;");
    let _ = writeln!(out, "    @%p1 bra L_KV_DONE;");

    // 1. Cooperatively stage K[32 x hdim] and V[32 x hdim] into XOR-swizzled SRAM!
    emit_coop_load_half_tile(
        target, "K", 32, hdim, "%rd1", "%rd6", "%r36", "%r1", smem_k_rd, out,
    );
    emit_coop_load_half_tile(
        target, "V", 32, hdim, "%rd2", "%rd6", "%r36", "%r1", smem_v_rd, out,
    );
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cp.async.commit_group;");
        let _ = writeln!(out, "    cp.async.wait_group 0;");
    }
    let _ = writeln!(out, "    bar.sync 0;");

    // 2. Tensor Core MMA: S [16 x 32] = Q [16 x hdim] @ K^T [hdim x 32]!
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fs{i}, {zero_hex};");
    }
    for dt in 0..d_tiles {
        let c0 = dt * 2;
        if !is_d64 {
            // Load Q[16 x 16] chunk `dt` from smem_q into %rb0..%rb3
            let _ = writeln!(out, "    add.u32 %r28, %r21, {c0};");
            let _ = writeln!(out, "    xor.b32 %r28, %r28, %r22;");
            let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
            let _ = writeln!(out, "    add.u32 %r28, %r24, %r28;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd12, %r28;");
            let _ = writeln!(out, "    add.u64 %rd12, %rd9, %rd12;");
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd12];"
            );
        }
        // Compute swizzled K ldmatrix address for d-chunk `c0`
        let _ = writeln!(out, "    add.u32 %r28, %r27, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r25;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r34, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r28;");
        let _ = writeln!(out, "    add.u64 %rd13, {smem_k_rd}, %rd13;");
        // Load K n_half=0 (kv 0..15) into %rb4..%rb7 and n_half=1 (kv 16..31) into %rb8..%rb11!
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd13];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd13+{half16_bytes}];"
        );

        let (a0, a1, a2, a3) = if is_d64 {
            let qb = dt * 4;
            (
                format!("%rq{qb}"),
                format!("%rq{}", qb + 1),
                format!("%rq{}", qb + 2),
                format!("%rq{}", qb + 3),
            )
        } else {
            (
                "%rb0".to_owned(),
                "%rb1".to_owned(),
                "%rb2".to_owned(),
                "%rb3".to_owned(),
            )
        };
        for (nt, b0, b1) in [
            (0_u32, "%rb4", "%rb5"),
            (1, "%rb6", "%rb7"),
            (2, "%rb8", "%rb9"),
            (3, "%rb10", "%rb11"),
        ] {
            let s0 = nt * 4;
            emit_mma_k16(
                target,
                &format!("%fs{s0}"),
                &format!("%fs{}", s0 + 1),
                &format!("%fs{}", s0 + 2),
                &format!("%fs{}", s0 + 3),
                &a0,
                &a1,
                &a2,
                &a3,
                b0,
                b1,
                out,
            );
        }
    }

    // 3. Scale by `scale * log2(e)` and apply boundary + causal + sliding-window mask!
    for i in 0..16 {
        let _ = writeln!(out, "    mul.f32 %fs{i}, %fs{i}, %ft0;");
    }
    // Check fast path: if (kv_base + 32 <= seq) AND (causal==0 || kv_base+32 <= warp_q_base)
    // AND (window==0 || warp_q_base + 15 < kv_base + window), skip per-element mask completely!
    let _ = writeln!(out, "    add.u32 %r28, %r36, 32;"); // kv_tile_end
    let _ = writeln!(out, "    setp.le.u32 %p2, %r28, %r1;"); // kv_tile_end <= seq
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r11, 0;"); // !causal
    let _ = writeln!(out, "    setp.le.u32 %p4, %r28, %r9;"); // kv_tile_end <= warp_q_base
    let _ = writeln!(out, "    or.pred %p3, %p3, %p4;");
    let _ = writeln!(out, "    and.pred %p2, %p2, %p3;");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r12, 0;"); // !window
    let _ = writeln!(out, "    and.pred %p2, %p2, %p3;"); // fast path when no window & interior!
    let _ = writeln!(out, "    @%p2 bra L_MASK_DONE;");

    for nt in 0_u32..4 {
        for sub in 0_u32..2 {
            let col_off = nt * 8 + sub;
            let _ = writeln!(out, "    add.u32 %r29, %r36, %r40;");
            if col_off > 0 {
                let _ = writeln!(out, "    add.u32 %r29, %r29, {col_off};");
            }
            let _ = writeln!(out, "    setp.lt.u32 %p3, %r29, %r1;"); // col < seq
            for (qr_idx, qr_reg, s_reg) in [
                (0_u32, "%r38", nt * 4 + sub),
                (1_u32, "%r39", nt * 4 + 2 + sub),
            ] {
                let _ = writeln!(out, "    mov.pred %p4, %p3;");
                // Causal check: if causal != 0, require col <= q_row
                let _ = writeln!(out, "    setp.eq.u32 %p5, %r11, 0;");
                let _ = writeln!(out, "    setp.le.u32 %p6, %r29, {qr_reg};");
                let _ = writeln!(out, "    or.pred %p5, %p5, %p6;");
                let _ = writeln!(out, "    and.pred %p4, %p4, %p5;");
                // Window check: if window != 0, require q_row < col + window
                let _ = writeln!(out, "    setp.eq.u32 %p5, %r12, 0;");
                let _ = writeln!(out, "    add.u32 %r30, %r29, %r12;");
                let _ = writeln!(out, "    setp.lt.u32 %p6, {qr_reg}, %r30;");
                let _ = writeln!(out, "    or.pred %p5, %p5, %p6;");
                let _ = writeln!(out, "    and.pred %p4, %p4, %p5;");
                let _ = writeln!(out, "    selp.f32 %fs{s_reg}, %fs{s_reg}, {neg_inf}, %p4;");
                let _ = qr_idx;
            }
        }
    }
    let _ = writeln!(out, "L_MASK_DONE:");

    // 4. Online Softmax update for row 0 (`%fm0, %fm2`) and row 1 (`%fm1, %fm3`) purely in registers!
    for r in 0_u32..2 {
        let m_reg = format!("%fm{r}");
        let l_reg = format!("%fm{}", r + 2);
        let s_ids: [u32; 8] = [
            r * 2,
            r * 2 + 1,
            4 + r * 2,
            4 + r * 2 + 1,
            8 + r * 2,
            8 + r * 2 + 1,
            12 + r * 2,
            12 + r * 2 + 1,
        ];
        // Local max across 8 elements -> %ft1
        let _ = writeln!(out, "    max.f32 %ft1, %fs{}, %fs{};", s_ids[0], s_ids[1]);
        let _ = writeln!(out, "    max.f32 %ft2, %fs{}, %fs{};", s_ids[2], s_ids[3]);
        let _ = writeln!(out, "    max.f32 %ft3, %fs{}, %fs{};", s_ids[4], s_ids[5]);
        let _ = writeln!(out, "    max.f32 %ft4, %fs{}, %fs{};", s_ids[6], s_ids[7]);
        let _ = writeln!(out, "    max.f32 %ft1, %ft1, %ft2;");
        let _ = writeln!(out, "    max.f32 %ft3, %ft3, %ft4;");
        let _ = writeln!(out, "    max.f32 %ft1, %ft1, %ft3;");
        // 4-lane shuffle max across t=0..3 (ONLY 2 SHUFFLES!)
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft2, %ft1, 2, 0x1f, 0xffffffff;"
        );
        let _ = writeln!(out, "    max.f32 %ft1, %ft1, %ft2;");
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft2, %ft1, 1, 0x1f, 0xffffffff;"
        );
        let _ = writeln!(out, "    max.f32 %ft1, %ft1, %ft2;");

        // m_new = max(m_old, m_tile); m_sub = max(m_new, -1e20) (zero-branch all-masked guard!)
        // FA4 Bit-Exact Conditional Softmax Rescaling: skip O/l rescaling when m_new == m_old warp-wide!
        let _ = writeln!(out, "    max.f32 %ft3, {m_reg}, %ft1;"); // m_new
        let _ = writeln!(out, "    max.f32 %ft4, %ft3, {neg_clamp};"); // m_sub
        let _ = writeln!(out, "    setp.gt.f32 %p12, %ft3, {m_reg};");
        let _ = writeln!(out, "    vote.sync.any.pred %p12, %p12, 0xffffffff;");
        let _ = writeln!(out, "    @!%p12 bra L_FA_SKIP_RESC_{r};");
        let _ = writeln!(out, "    sub.f32 %ft5, {m_reg}, %ft4;");
        let _ = writeln!(out, "    ex2.approx.f32 %ft5, %ft5;"); // alpha = exp2(m_old - m_sub)
        let _ = writeln!(out, "    mov.f32 {m_reg}, %ft3;");
        let _ = writeln!(out, "    mul.f32 {l_reg}, {l_reg}, %ft5;");

        // Rescale O accumulators belonging to row `r` by `alpha` (`%ft5`)!
        for n_col in 0..(hdim / 8) {
            let o0 = n_col * 4 + r * 2;
            let o1 = o0 + 1;
            let _ = writeln!(out, "    mul.f32 %fo{o0}, %fo{o0}, %ft5;");
            let _ = writeln!(out, "    mul.f32 %fo{o1}, %fo{o1}, %ft5;");
        }
        let _ = writeln!(out, "L_FA_SKIP_RESC_{r}:");

        // p_k = exp2(s_k - m_sub), accumulate l_tile -> %ft6
        let _ = writeln!(out, "    mov.f32 %ft6, {zero_hex};");
        for &sid in &s_ids {
            let _ = writeln!(out, "    sub.f32 %fs{sid}, %fs{sid}, %ft4;");
            let _ = writeln!(out, "    ex2.approx.f32 %fs{sid}, %fs{sid};");
            let _ = writeln!(out, "    add.f32 %ft6, %ft6, %fs{sid};");
        }
        // 4-lane shuffle sum across t=0..3
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft2, %ft6, 2, 0x1f, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %ft6, %ft6, %ft2;");
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft2, %ft6, 1, 0x1f, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %ft6, %ft6, %ft2;");
        let _ = writeln!(out, "    add.f32 {l_reg}, {l_reg}, %ft6;");
    }

    // 5. Pack P [16 x 32] straight from `%fs0..%fs15` into `%rp0..%rp7` (ZERO SRAM round-trip!)
    // k_half=0 (cols 0..15):  %rp0=(fs0,fs1), %rp1=(fs2,fs3), %rp2=(fs4,fs5), %rp3=(fs6,fs7)
    // k_half=1 (cols 16..31): %rp4=(fs8,fs9), %rp5=(fs10,fs11), %rp6=(fs12,fs13), %rp7=(fs14,fs15)
    for pair in 0_u32..8 {
        emit_pack_half2(
            target,
            &format!("%rp{pair}"),
            &format!("%fs{}", pair * 2),
            &format!("%fs{}", pair * 2 + 1),
            out,
        );
    }

    // 6. Tensor Core MMA: O [16 x hdim] += P [16 x 32] @ V [32 x hdim]!
    for dt in 0..d_tiles {
        let c0 = dt * 2;
        let _ = writeln!(out, "    add.u32 %r28, %r21, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r22;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r35, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd14, %r28;");
        let _ = writeln!(out, "    add.u64 %rd14, {smem_v_rd}, %rd14;");
        // k_half=0 (kv 0..15) -> %rb4..%rb7; k_half=1 (kv 16..31) -> %rb8..%rb11
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd14];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd14+{half16_bytes}];"
        );
        for (sub_n, v0_a, v1_a, v0_b, v1_b) in [
            (0_u32, "%rb4", "%rb5", "%rb8", "%rb9"),
            (1_u32, "%rb6", "%rb7", "%rb10", "%rb11"),
        ] {
            let ob = (dt * 2 + sub_n) * 4;
            let (d0, d1, d2, d3) = (
                format!("%fo{ob}"),
                format!("%fo{}", ob + 1),
                format!("%fo{}", ob + 2),
                format!("%fo{}", ob + 3),
            );
            emit_mma_k16(
                target, &d0, &d1, &d2, &d3, "%rp0", "%rp1", "%rp2", "%rp3", v0_a, v1_a, out,
            );
            emit_mma_k16(
                target, &d0, &d1, &d2, &d3, "%rp4", "%rp5", "%rp6", "%rp7", v0_b, v1_b, out,
            );
        }
    }

    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r36, %r36, 32;");
    let _ = writeln!(out, "    bra L_KV_LOOP;");
    let _ = writeln!(out);

    // ==================== EPILOGUE: Normalize O -> half & write LSE ====================
    let _ = writeln!(out, "L_KV_DONE:");
    for (r, qr_reg, m_reg, l_reg) in [
        (0_u32, "%r38", "%fm0", "%fm2"),
        (1_u32, "%r39", "%fm1", "%fm3"),
    ] {
        let _ = writeln!(out, "    setp.lt.u32 %p7, {qr_reg}, %r1;");
        let _ = writeln!(out, "    @!%p7 bra L_OUT_SKIP_{r};");
        // inv_l = (l > 0) ? 1.0 / l : 0.0
        let _ = writeln!(out, "    setp.gt.f32 %p8, {l_reg}, {zero_hex};");
        let _ = writeln!(out, "    div.rn.f32 %ft1, {one_hex}, {l_reg};");
        let _ = writeln!(out, "    selp.f32 %ft1, %ft1, {zero_hex}, %p8;");

        // Row global byte offset for O
        let _ = writeln!(out, "    cvt.u64.u32 %rd15, {qr_reg};");
        let _ = writeln!(out, "    mul.lo.u64 %rd15, %rd15, %rd5;");
        let _ = writeln!(out, "    add.u64 %rd15, %rd3, %rd15;");
        let _ = writeln!(out, "    shl.b32 %r28, %r40, 1;"); // (t * 2) * 2 bytes
        let _ = writeln!(out, "    cvt.u64.u32 %rd16, %r28;");
        let _ = writeln!(out, "    add.u64 %rd15, %rd15, %rd16;");

        for n_col in 0..(hdim / 8) {
            let o0 = n_col * 4 + r * 2;
            let o1 = o0 + 1;
            let _ = writeln!(out, "    mul.f32 %ft2, %fo{o0}, %ft1;");
            let _ = writeln!(out, "    mul.f32 %ft3, %fo{o1}, %ft1;");
            emit_pack_half2(target, "%rb0", "%ft2", "%ft3", out);
            let byte_off = n_col * 16; // 8 halfs = 16 bytes
            if byte_off == 0 {
                let _ = writeln!(out, "    st.global.b32 [%rd15], %rb0;");
            } else {
                let _ = writeln!(out, "    st.global.b32 [%rd15+{byte_off}], %rb0;");
            }
        }

        // Lane t == 0 writes exact LSE[bh_q, q_row] = (m_log2 + log2(l)) * ln(2)
        let _ = writeln!(out, "    setp.eq.u32 %p9, %r7, 0;");
        let _ = writeln!(out, "    @!%p9 bra L_OUT_SKIP_{r};");
        let _ = writeln!(out, "    lg2.approx.f32 %ft4, {l_reg};");
        let _ = writeln!(out, "    add.f32 %ft4, {m_reg}, %ft4;");
        let _ = writeln!(out, "    mul.f32 %ft4, %ft4, {ln2};");
        let _ = writeln!(out, "    selp.f32 %ft4, %ft4, {neg_inf}, %p8;");
        let _ = writeln!(out, "    mul.wide.u32 %rd17, {qr_reg}, 4;");
        let _ = writeln!(out, "    add.u64 %rd17, %rd4, %rd17;");
        let _ = writeln!(out, "    st.global.f32 [%rd17], %ft4;");
        let _ = writeln!(out, "L_OUT_SKIP_{r}:");
    }
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Pre-pass kernel computing `D_row[bh_q, i] = sum_d (dO[i, d] * O[i, d])` in FP32 from half
/// tensors `O` and `dO`, supporting `D = 64` or `128` and both `[B, H, T, D]` and `[B, T, H, D]`.
/// Grid: `(seq_len, batch * heads_q, 1)`, Block: `(32, 1, 1)`.
fn emit_flash_attn_tc_bwd_prep(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M27 FlashAttention-2 TC Backward Pre-Pass: D_row[bh, t] = dot(dO, O)"
    );
    let _ = writeln!(out, ".visible .entry strata_rt_flash_attn_tc_bwd_prep(");
    let _ = writeln!(out, "    .param .u64 p_o,");
    let _ = writeln!(out, "    .param .u64 p_do,");
    let _ = writeln!(out, "    .param .u64 p_drow,");
    let _ = writeln!(out, "    .param .u32 p_seq,");
    let _ = writeln!(out, "    .param .u32 p_heads_q,");
    let _ = writeln!(out, "    .param .u32 p_hdim,");
    let _ = writeln!(out, "    .param .u32 p_layout_bthd");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<14>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<8>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_o];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_do];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_drow];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_seq];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_heads_q];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_hdim];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_layout_bthd];");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;"); // t
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;"); // bh_q
    let _ = writeln!(out, "    mov.u32 %r6, %tid.x;"); // lane 0..31

    let _ = writeln!(out, "    setp.ne.u32 %p0, %r3, 0;");
    let _ = writeln!(out, "    @%p0 bra L_PREP_BTHD;");
    // [B, H, T, D]
    let _ = writeln!(out, "    mad.lo.u32 %r7, %r5, %r0, %r4;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r7, %r2;");
    let _ = writeln!(out, "    shl.b64 %rd3, %rd3, 1;");
    let _ = writeln!(out, "    bra L_PREP_ADDR_DONE;");
    let _ = writeln!(out, "L_PREP_BTHD:");
    let _ = writeln!(out, "    div.u32 %r8, %r5, %r1;"); // b
    let _ = writeln!(out, "    rem.u32 %r9, %r5, %r1;"); // h
    let _ = writeln!(out, "    mad.lo.u32 %r7, %r8, %r0, %r4;"); // b*seq + t
    let _ = writeln!(out, "    mad.lo.u32 %r7, %r7, %r1, %r9;"); // (b*seq+t)*H + h
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r7, %r2;");
    let _ = writeln!(out, "    shl.b64 %rd3, %rd3, 1;");
    let _ = writeln!(out, "L_PREP_ADDR_DONE:");
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd3;");
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd3;");

    let _ = writeln!(out, "    mov.f32 %f0, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r10, %r6;"); // d = lane
    let _ = writeln!(out, "L_PREP_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r10, %r2;");
    let _ = writeln!(out, "    @%p1 bra L_PREP_RED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r10, 2;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd0, %rd4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd1, %rd4;");
    let _ = writeln!(out, "    ld.global.b16 %rh0, [%rd5];");
    let _ = writeln!(out, "    ld.global.b16 %rh1, [%rd6];");
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cvt.f32.bf16 %f1, %rh0;");
        let _ = writeln!(out, "    cvt.f32.bf16 %f2, %rh1;");
    } else {
        let _ = writeln!(out, "    cvt.f32.f16 %f1, %rh0;");
        let _ = writeln!(out, "    cvt.f32.f16 %f2, %rh1;");
    }
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f1, %f2, %f0;");
    let _ = writeln!(out, "    add.u32 %r10, %r10, 32;");
    let _ = writeln!(out, "    bra L_PREP_LOOP;");

    let _ = writeln!(out, "L_PREP_RED:");
    for mask in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f3, %f0, {mask}, 0x1f, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f3;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r6, 0;");
    let _ = writeln!(out, "    @!%p2 bra L_PREP_EXIT;");
    let _ = writeln!(out, "    mad.lo.u32 %r11, %r5, %r0, %r4;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd7;");
    let _ = writeln!(out, "    st.global.f32 [%rd7], %f0;");
    let _ = writeln!(out, "L_PREP_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
