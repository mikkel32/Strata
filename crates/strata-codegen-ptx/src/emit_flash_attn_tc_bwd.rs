//! Milestone 27 — Tensor Core FlashAttention-2 Backward (`D=64` & `D=128`, 5 Tensor Core MMAs).
//!
//! Parallel-over-KV-blocks FlashAttention-2 backward (Dao Algorithm 2) with ZERO `O(T^2)` HBM:
//! - **`D=64`:** `Bc = 64` KV rows/CTA (4 KV-warps × 16 rows), `Br = 32` Q rows/tile (`28 KiB` SRAM).
//! - **`D=128`:** `Bc = 32` KV rows/CTA (2 KV-warps × 2 D-halves of 64), `Br = 32` Q rows/tile (`34 KiB` SRAM).
//! - All FIVE backward matrix multiplications execute on hardware Tensor Cores (`ldmatrix.x4` +
//!   `mma.sync.aligned.m16n8k8` on `sm_75`, `m16n8k16` + `cp.async` on `sm_80`/`sm_90`):
//!   1. `S^T = K @ Q^T` -> recompute `P^T = exp(S^T * scale - LSE[q])` in registers (0 SRAM!)
//!   2. `dV += P^T @ dO` (register-resident `P^T` -> Tensor Core MMA!)
//!   3. `dP^T = V @ dO^T` -> compute `dS^T = P^T * (dP^T - D_row[q]) * scale` in registers!
//!   4. `dK += dS^T @ Q` (register-resident `dS^T` -> Tensor Core MMA!)
//!   5. `dQ += dS @ K` (`dS^T` staged in `smem_ds` with bank-conflict-free stride `80 B`, read via
//!      hardware-transposing `ldmatrix.x4.trans` -> Tensor Core MMA -> `atom.global.add.f32`!)
//! - Full support for **GQA (`H_q != H_kv`)**, **causal block skipping (~2x speedup)**,
//!   **sliding-window attention**, **arbitrary unaligned `T`**, and **`[B, H, T, D]` / `[B, T, H, D]`**.

use std::fmt::Write;

use crate::emit_flash_attn_tc::{emit_coop_load_half_tile, emit_mma_k16, emit_pack_half2};
use crate::emit_gemm::ptx_f32_hex;
use crate::target::PtxTarget;

/// Grid: `(ceil(seq_len / Bc), batch * heads_q, 1)` where `Bc = 64` (`D=64`) or `32` (`D=128`),
/// Block: `(128, 1, 1)` (4 warps). Outputs FP32 `dQ_f32`, `dK_f32`, `dV_f32` (zero atomic precision
/// loss for `dQ` & GQA `dK`/`dV`, direct non-atomic stores for MHA `dK`/`dV`).
pub(crate) fn emit_flash_attn_tc_bwd_sized(target: PtxTarget, hdim: u32, out: &mut String) {
    let is_d64 = hdim == 64;
    let is_partial_d = hdim == 80 || hdim == 96;
    let d_pad: u32 = if is_d64 { 64 } else { 128 };
    let bc: u32 = if is_d64 { 64 } else { 32 };
    let bc_shift: u32 = if is_d64 { 6 } else { 5 };
    let d_tiles = hdim / 16; // 4, 5, 6, 8
    let row_shift: u32 = if is_d64 { 7 } else { 8 };
    let half16_bytes: u32 = 16 * d_pad * 2; // 2048 for D=64, 4096 for D=80/96/128
    let smem_kv_bytes: u32 = bc * d_pad * 2; // 8192 for ALL 4 head dims!
    let smem_q_bytes: u32 = 32 * d_pad * 2; // 4096 (D=64) or 8192 (D=80/96/128)
    // Stride 80 B (40 halfs, 16B-aligned) avoids shared bank conflicts on ldmatrix.x4.trans!
    // For D=64, total SRAM with separate smem_ds[5120] is 29,696 B (< 32 KiB = 2 CTAs/SM, 0 extra barrier).
    // For D=128, smem_ds[2560] aliases smem_do[8192] (dead after step 4) to fit exact 32,768 B (2 CTAs/SM!).
    let ds_row_stride: u32 = 80;
    let smem_ds_bytes: u32 = bc * ds_row_stride;
    let sym = format!("strata_rt_flash_attn_tc_bwd_d{hdim}");

    let zero_hex = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);

    let _ = writeln!(
        out,
        "// Strata M27 Tensor Core FlashAttention-2 Backward (D={hdim}, Bc={bc}, Br=32, 5x TC MMA, target={})",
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
    let _ = writeln!(out, "    .param .u64 p_dk_f32,");
    let _ = writeln!(out, "    .param .u64 p_dv_f32,");
    let _ = writeln!(out, "    .param .u32 p_batch,");
    let _ = writeln!(out, "    .param .u32 p_seq,");
    let _ = writeln!(out, "    .param .u32 p_heads_q,");
    let _ = writeln!(out, "    .param .u32 p_heads_kv,");
    let _ = writeln!(out, "    .param .f32 p_scale,");
    let _ = writeln!(out, "    .param .u32 p_causal,");
    let _ = writeln!(out, "    .param .u32 p_window,");
    let _ = writeln!(out, "    .param .u32 p_layout_bthd");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<16>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<48>;");
    let _ = writeln!(out, "    .reg .u64 %rd<32>;");
    let _ = writeln!(out, "    .reg .b32 %rb<28>;");
    let _ = writeln!(out, "    .reg .b32 %rp<8>;"); // packed P^T [16x32]
    let _ = writeln!(out, "    .reg .b32 %rds<8>;"); // packed dS^T [16x32]
    // Each warp owns 16 KV rows x 64 D-cols of dK and dV = 32 f32 regs each!
    let _ = writeln!(out, "    .reg .f32 %fdk<32>;");
    let _ = writeln!(out, "    .reg .f32 %fdv<32>;");
    let _ = writeln!(out, "    .reg .f32 %fs<16>;"); // S^T / P^T / dQ_tile
    let _ = writeln!(out, "    .reg .f32 %fdp<16>;"); // dP^T / dS^T
    let _ = writeln!(out, "    .reg .f32 %ft<12>;");

    let _ = writeln!(out, "    .shared .align 16 .b8 smem_k[{smem_kv_bytes}];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_v[{smem_kv_bytes}];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_q[{smem_q_bytes}];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_do[{smem_q_bytes}];");
    if is_d64 {
        let _ = writeln!(out, "    .shared .align 16 .b8 smem_ds[{smem_ds_bytes}];");
    }
    let _ = writeln!(out);

    // Load parameters
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_do];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_lse];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_drow];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_dq_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_dk_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_dv_f32];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_batch];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_seq];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_heads_q];");
    let _ = writeln!(out, "    ld.param.u32 %r10, [p_heads_kv];");
    let _ = writeln!(out, "    ld.param.f32 %ft0, [p_scale];"); // scale
    let _ = writeln!(out, "    mov.f32 %ft1, {log2e};"); // log2e
    let _ = writeln!(out, "    ld.param.u32 %r11, [p_causal];");
    let _ = writeln!(out, "    ld.param.u32 %r12, [p_window];");
    let _ = writeln!(out, "    ld.param.u32 %r13, [p_layout_bthd];");

    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // tid 0..127
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;"); // warp_id 0..3
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;"); // lane 0..31
    let _ = writeln!(out, "    shr.u32 %r6, %r5, 2;"); // group_id 0..7
    let _ = writeln!(out, "    and.b32 %r7, %r5, 3;"); // t_in_group 0..3
    let _ = writeln!(out, "    mov.u32 %r8, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r8, %r8, {bc_shift};"); // cta_kv_base = ctaid.x * Bc

    // Warp partitioning for dK/dV:
    // D=64:  w_kv = warp_id (0..3), w_d = 0 (always 0, owns D cols 0..63)
    // D=128: w_kv = warp_id >> 1 (0..1), w_d = warp_id & 1 (0..1, owns D cols w_d*64..+63)
    if is_d64 {
        let _ = writeln!(out, "    mov.u32 %r9, %r4;"); // w_kv
        let _ = writeln!(out, "    mov.u32 %r19, 0;"); // w_d
    } else {
        let _ = writeln!(out, "    shr.u32 %r9, %r4, 1;"); // w_kv (0..1)
        let _ = writeln!(out, "    and.b32 %r19, %r4, 1;"); // w_d (0..1)
    }

    // Head/batch index + layout strides (half strides in %rd9/%rd10; f32 strides = 2x!)
    let _ = writeln!(out, "    mov.u32 %r14, %ctaid.y;"); // bh_q
    let _ = writeln!(out, "    div.u32 %r15, %r14, %r2;"); // b
    let _ = writeln!(out, "    rem.u32 %r16, %r14, %r2;"); // h_q
    let _ = writeln!(out, "    div.u32 %r17, %r2, %r10;"); // gqa_ratio
    let _ = writeln!(out, "    div.u32 %r18, %r16, %r17;"); // h_kv

    let _ = writeln!(out, "    setp.ne.u32 %p0, %r13, 0;");
    let _ = writeln!(out, "    @%p0 bra L_BLAY_BTHD;");
    // [B, H, T, D]
    let _ = writeln!(out, "    mov.u64 %rd9, {};", hdim * 2); // q_row_stride_half_B
    let _ = writeln!(out, "    mov.u64 %rd10, {};", hdim * 2); // kv_row_stride_half_B
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r14, %r1;");
    let _ = writeln!(out, "    mul.lo.u64 %rd11, %rd11, {};", hdim * 2);
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd11;"); // Q
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd11;"); // dO
    let _ = writeln!(out, "    shl.b64 %rd12, %rd11, 1;"); // f32 offset = 2x half offset
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd12;"); // dQ_f32
    let _ = writeln!(out, "    mad.lo.u32 %r20, %r15, %r10, %r18;"); // bh_kv
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r20, %r1;");
    let _ = writeln!(out, "    mul.lo.u64 %rd11, %rd11, {};", hdim * 2);
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd11;"); // K
    let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd11;"); // V
    let _ = writeln!(out, "    shl.b64 %rd12, %rd11, 1;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd12;"); // dK_f32
    let _ = writeln!(out, "    add.u64 %rd8, %rd8, %rd12;"); // dV_f32
    let _ = writeln!(out, "    bra L_BLAY_DONE;");
    let _ = writeln!(out, "L_BLAY_BTHD:");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r2, {};", hdim * 2);
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r10, {};", hdim * 2);
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r15, %r1;");
    let _ = writeln!(out, "    mul.lo.u64 %rd11, %rd11, %rd9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r16, {};", hdim * 2);
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd12;");
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd11;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd11;");
    let _ = writeln!(out, "    shl.b64 %rd12, %rd11, 1;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd12;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r15, %r1;");
    let _ = writeln!(out, "    mul.lo.u64 %rd11, %rd11, %rd10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r18, {};", hdim * 2);
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd12;");
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd11;");
    let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd11;");
    let _ = writeln!(out, "    shl.b64 %rd12, %rd11, 1;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd12;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd8, %rd12;");
    let _ = writeln!(out, "L_BLAY_DONE:");

    // LSE & D_row base pointers for bh_q
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r14, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd11, %rd11, 2;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd4, %rd11;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd5, %rd11;");

    // SRAM base pointers: %rd13=smem_k, %rd14=smem_v, %rd15=smem_q, %rd16=smem_do, %rd17=smem_ds (aliases smem_do!)
    let _ = writeln!(out, "    mov.u64 %rd13, smem_k;");
    let _ = writeln!(out, "    mov.u64 %rd14, smem_v;");
    let _ = writeln!(out, "    mov.u64 %rd15, smem_q;");
    let _ = writeln!(out, "    mov.u64 %rd16, smem_do;");
    if is_d64 {
        let _ = writeln!(out, "    mov.u64 %rd17, smem_ds;");
    } else {
        let _ = writeln!(out, "    mov.u64 %rd17, smem_do;");
    }

    // ---- PROLOGUE: Cooperatively load K[Bc x hdim] & V[Bc x hdim] ONCE for the entire CTA! ----
    emit_coop_load_half_tile(
        target, "BK", bc, hdim, "%rd1", "%rd10", "%r8", "%r1", "%rd13", out,
    );
    emit_coop_load_half_tile(
        target, "BV", bc, hdim, "%rd2", "%rd10", "%r8", "%r1", "%rd14", out,
    );
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cp.async.commit_group;");
        let _ = writeln!(out, "    cp.async.wait_group 0;");
    }
    let _ = writeln!(out, "    bar.sync 0;");

    // Precompute `ldmatrix` lane helpers:
    // A-pattern (row_in_16 = lane & 15, sub = lane >> 4, row_mod8 = row_in_16 & 7)
    let _ = writeln!(out, "    and.b32 %r20, %r5, 15;"); // a_row_in_16
    let _ = writeln!(out, "    shr.u32 %r21, %r5, 4;"); // a_sub
    let _ = writeln!(out, "    and.b32 %r22, %r20, 7;"); // a_row_mod8
    // Warp's KV row base inside smem_k/smem_v: w_kv * 16 + a_row_in_16
    let _ = writeln!(out, "    shl.b32 %r23, %r9, 4;");
    let _ = writeln!(out, "    add.u32 %r23, %r23, %r20;");
    let _ = writeln!(out, "    shl.b32 %r24, %r23, {row_shift};"); // kv_a_row_byte_off
    // B-non-trans pattern (Q^T / dO^T): row_in_16 = ((lane>>4)<<3)|(lane&7), k_sub = (lane>>3)&1
    let _ = writeln!(out, "    and.b32 %r25, %r5, 7;"); // b_row_mod8
    let _ = writeln!(out, "    shl.b32 %r26, %r21, 3;");
    let _ = writeln!(out, "    or.b32 %r26, %r26, %r25;"); // b_row_in_16
    let _ = writeln!(out, "    shr.u32 %r27, %r5, 3;");
    let _ = writeln!(out, "    and.b32 %r27, %r27, 1;"); // b_k_sub
    let _ = writeln!(out, "    shl.b32 %r34, %r26, {row_shift};"); // q_b_row_byte_off
    let _ = writeln!(out, "    shl.b32 %r35, %r20, {row_shift};"); // q_trans_row_byte_off

    // Zero dK & dV register accumulators (%fdk0..31, %fdv0..31)
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fdk{i}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fdv{i}, {zero_hex};");
    }

    // Q loop bounds `[q_start, q_end)` with causal & sliding-window block skipping!
    // Causal: a KV block starting at `cta_kv_base` only affects queries `q >= cta_kv_base`!
    let _ = writeln!(out, "    mov.u32 %r36, 0;"); // q_base
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r11, 0;");
    let _ = writeln!(out, "    @%p1 bra L_BQ_START_DONE;");
    let _ = writeln!(out, "    and.b32 %r36, %r8, 0xffffffe0;"); // align cta_kv_base down to 32!
    let _ = writeln!(out, "L_BQ_START_DONE:");

    // Window: a KV block ending at `cta_kv_base + Bc - 1` only affects queries `q < cta_kv_base + Bc - 1 + window`!
    let _ = writeln!(out, "    mov.u32 %r37, %r1;"); // q_end = seq_len
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r12, 0;");
    let _ = writeln!(out, "    @%p1 bra L_BQ_END_DONE;");
    let _ = writeln!(out, "    add.u32 %r38, %r8, {};", bc - 1);
    let _ = writeln!(out, "    add.u32 %r38, %r38, %r12;");
    let _ = writeln!(out, "    min.u32 %r37, %r37, %r38;");
    let _ = writeln!(out, "L_BQ_END_DONE:");

    // Precompute this thread's 2 KV row indices: %r38 = kv_row0, %r39 = kv_row1
    let _ = writeln!(out, "    shl.b32 %r38, %r9, 4;");
    let _ = writeln!(out, "    add.u32 %r38, %r8, %r38;");
    let _ = writeln!(out, "    add.u32 %r38, %r38, %r6;"); // cta_kv_base + w_kv*16 + group_id
    let _ = writeln!(out, "    add.u32 %r39, %r38, 8;"); // +8
    let _ = writeln!(out, "    shl.b32 %r40, %r7, 1;"); // t * 2
    // Precompute local KV row index inside CTA (0..Bc-1) for smem_ds write: %r41 = kv_loc0, %r42 = kv_loc1
    let _ = writeln!(out, "    shl.b32 %r41, %r9, 4;");
    let _ = writeln!(out, "    add.u32 %r41, %r41, %r6;");
    let _ = writeln!(out, "    add.u32 %r42, %r41, 8;");
    // Precompute dQ warp coords: w_q = warp_id >> 1 (0..1), w_dq = warp_id & 1 (0..1)
    let _ = writeln!(out, "    shr.u32 %r43, %r4, 1;"); // w_q (0..1)
    let _ = writeln!(out, "    and.b32 %r44, %r4, 1;"); // w_dq (0..1)
    // Precompute w_d * 8 (starting 8-col chunk for this warp's 64-col slice of dK/dV)
    let _ = writeln!(out, "    shl.b32 %r45, %r19, 3;"); // d_chunk_base = w_d * 8 (0 or 8)

    // ==================== MAIN Q TILE LOOP (`q_base += 32`) ====================
    let _ = writeln!(out, "L_BQ_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r36, %r37;");
    let _ = writeln!(out, "    @%p1 bra L_BQ_DONE;");

    // 1. Cooperatively stage Q[32 x hdim] and dO[32 x hdim] into SRAM (LSE & D_row read directly via L1 cache!)
    emit_coop_load_half_tile(
        target, "BQ", 32, hdim, "%rd0", "%rd9", "%r36", "%r1", "%rd15", out,
    );
    emit_coop_load_half_tile(
        target, "BDO", 32, hdim, "%rd3", "%rd9", "%r36", "%r1", "%rd16", out,
    );
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cp.async.commit_group;");
        let _ = writeln!(out, "    cp.async.wait_group 0;");
    }
    let _ = writeln!(out, "    bar.sync 0;");

    // 2. MMA 1: S^T [16(kv) x 32(q)] = K [16 x hdim] @ Q^T [hdim x 32]!
    // AND MMA 3: dP^T [16(kv) x 32(q)] = V [16 x hdim] @ dO^T [hdim x 32]!
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fs{i}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %fdp{i}, {zero_hex};");
    }
    for dt in 0..d_tiles {
        let c0 = dt * 2;
        // K & V A-tile ldmatrix address (`smem_k`/`smem_v`, warp's 16 KV rows, d-chunk `c0`)
        let _ = writeln!(out, "    add.u32 %r28, %r21, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r22;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r24, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r28;");
        let _ = writeln!(out, "    add.u64 %rd21, %rd13, %rd20;"); // smem_k addr
        let _ = writeln!(out, "    add.u64 %rd22, %rd14, %rd20;"); // smem_v addr
        // Q & dO B-tile ldmatrix address (`smem_q`/`smem_do`, rows 0..15 & 16..31, d-chunk `c0`)
        let _ = writeln!(out, "    add.u32 %r28, %r27, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r25;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r34, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r28;");
        let _ = writeln!(out, "    add.u64 %rd23, %rd15, %rd20;"); // smem_q addr
        let _ = writeln!(out, "    add.u64 %rd24, %rd16, %rd20;"); // smem_do addr

        // Load K -> %rb0..3, Q -> %rb4..11; compute S^T += K @ Q^T
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd21];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd23];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd23+{half16_bytes}];"
        );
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
                "%rb0",
                "%rb1",
                "%rb2",
                "%rb3",
                b0,
                b1,
                out,
            );
        }

        // Load V -> %rb0..3, dO -> %rb4..11; compute dP^T += V @ dO^T
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd22];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd24];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd24+{half16_bytes}];"
        );
        for (nt, b0, b1) in [
            (0_u32, "%rb4", "%rb5"),
            (1, "%rb6", "%rb7"),
            (2, "%rb8", "%rb9"),
            (3, "%rb10", "%rb11"),
        ] {
            let s0 = nt * 4;
            emit_mma_k16(
                target,
                &format!("%fdp{s0}"),
                &format!("%fdp{}", s0 + 1),
                &format!("%fdp{}", s0 + 2),
                &format!("%fdp{}", s0 + 3),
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

    // 3. Recompute P^T = exp(S^T * scale - LSE[q_col]) AND dS^T = P^T * (dP^T - D_row[q_col]) * scale
    // purely in registers (applying seq/causal/window mask!), then pack `%rp0..7` & `%rds0..7`!
    for nt in 0_u32..4 {
        for sub in 0_u32..2 {
            let col_off = nt * 8 + sub;
            let _ = writeln!(out, "    add.u32 %r28, %r40, {col_off};"); // local q_col in 0..31
            let _ = writeln!(out, "    add.u32 %r29, %r36, %r28;"); // global q_idx
            let _ = writeln!(out, "    setp.lt.u32 %p2, %r29, %r1;"); // q_idx < seq
            let _ = writeln!(out, "    mov.f32 %ft2, {zero_hex};");
            let _ = writeln!(out, "    mov.f32 %ft3, {zero_hex};");
            let _ = writeln!(out, "    @!%p2 bra L_LSE_SKIP_{nt}_{sub};");
            let _ = writeln!(out, "    mul.wide.u32 %rd20, %r29, 4;");
            let _ = writeln!(out, "    add.u64 %rd21, %rd4, %rd20;");
            let _ = writeln!(out, "    add.u64 %rd22, %rd5, %rd20;");
            let _ = writeln!(out, "    ld.global.nc.f32 %ft2, [%rd21];"); // lse[q_idx] via L1/RO cache
            let _ = writeln!(out, "    ld.global.nc.f32 %ft3, [%rd22];"); // drow[q_idx] via L1/RO cache
            let _ = writeln!(out, "L_LSE_SKIP_{nt}_{sub}:");

            for (kv_reg, s_reg) in [("%r38", nt * 4 + sub), ("%r39", nt * 4 + 2 + sub)] {
                let _ = writeln!(out, "    setp.lt.u32 %p3, {kv_reg}, %r1;"); // kv_idx < seq
                let _ = writeln!(out, "    and.pred %p3, %p2, %p3;");
                // Causal: require kv_idx <= q_idx
                let _ = writeln!(out, "    setp.eq.u32 %p4, %r11, 0;");
                let _ = writeln!(out, "    setp.le.u32 %p5, {kv_reg}, %r29;");
                let _ = writeln!(out, "    or.pred %p4, %p4, %p5;");
                let _ = writeln!(out, "    and.pred %p3, %p3, %p4;");
                // Window: require q_idx < kv_idx + window
                let _ = writeln!(out, "    setp.eq.u32 %p4, %r12, 0;");
                let _ = writeln!(out, "    add.u32 %r30, {kv_reg}, %r12;");
                let _ = writeln!(out, "    setp.lt.u32 %p5, %r29, %r30;");
                let _ = writeln!(out, "    or.pred %p4, %p4, %p5;");
                let _ = writeln!(out, "    and.pred %p3, %p3, %p4;");

                // p = valid ? exp2((s * scale - lse) * log2e) : 0.0
                let _ = writeln!(out, "    mul.f32 %ft4, %fs{s_reg}, %ft0;");
                let _ = writeln!(out, "    sub.f32 %ft4, %ft4, %ft2;");
                let _ = writeln!(out, "    mul.f32 %ft4, %ft4, %ft1;");
                let _ = writeln!(out, "    ex2.approx.f32 %ft4, %ft4;");
                let _ = writeln!(out, "    selp.f32 %fs{s_reg}, %ft4, {zero_hex}, %p3;");
                // ds = p * (dp - drow) * scale
                let _ = writeln!(out, "    sub.f32 %ft5, %fdp{s_reg}, %ft3;");
                let _ = writeln!(out, "    mul.f32 %ft5, %ft5, %fs{s_reg};");
                let _ = writeln!(out, "    mul.f32 %fdp{s_reg}, %ft5, %ft0;");
            }
        }
    }
    for pair in 0_u32..8 {
        emit_pack_half2(
            target,
            &format!("%rp{pair}"),
            &format!("%fs{}", pair * 2),
            &format!("%fs{}", pair * 2 + 1),
            out,
        );
        emit_pack_half2(
            target,
            &format!("%rds{pair}"),
            &format!("%fdp{}", pair * 2),
            &format!("%fdp{}", pair * 2 + 1),
            out,
        );
    }

    // 4. MMA 2 (`dV += P^T @ dO`) & MMA 4 (`dK += dS^T @ Q`) over this warp's 64-col D slice!
    // (4 16-col chunks starting at chunk `d_chunk_base = w_d * 8` = `%r45`)
    for local_dt in 0_u32..4 {
        let c_off = local_dt * 2;
        let _ = writeln!(out, "    add.u32 %r28, %r45, {c_off};");
        let _ = writeln!(out, "    add.u32 %r28, %r28, %r21;");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r22;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r35, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r28;");
        let _ = writeln!(out, "    add.u64 %rd21, %rd16, %rd20;"); // smem_do addr
        let _ = writeln!(out, "    add.u64 %rd22, %rd15, %rd20;"); // smem_q addr

        // dV += P^T @ dO
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd21];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd21+{half16_bytes}];"
        );
        for (sub_n, b0a, b1a, b0b, b1b) in [
            (0_u32, "%rb4", "%rb5", "%rb8", "%rb9"),
            (1_u32, "%rb6", "%rb7", "%rb10", "%rb11"),
        ] {
            let ob = (local_dt * 2 + sub_n) * 4;
            let (d0, d1, d2, d3) = (
                format!("%fdv{ob}"),
                format!("%fdv{}", ob + 1),
                format!("%fdv{}", ob + 2),
                format!("%fdv{}", ob + 3),
            );
            emit_mma_k16(
                target, &d0, &d1, &d2, &d3, "%rp0", "%rp1", "%rp2", "%rp3", b0a, b1a, out,
            );
            emit_mma_k16(
                target, &d0, &d1, &d2, &d3, "%rp4", "%rp5", "%rp6", "%rp7", b0b, b1b, out,
            );
        }

        // dK += dS^T @ Q
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd22];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd22+{half16_bytes}];"
        );
        for (sub_n, b0a, b1a, b0b, b1b) in [
            (0_u32, "%rb4", "%rb5", "%rb8", "%rb9"),
            (1_u32, "%rb6", "%rb7", "%rb10", "%rb11"),
        ] {
            let ob = (local_dt * 2 + sub_n) * 4;
            let (d0, d1, d2, d3) = (
                format!("%fdk{ob}"),
                format!("%fdk{}", ob + 1),
                format!("%fdk{}", ob + 2),
                format!("%fdk{}", ob + 3),
            );
            emit_mma_k16(
                target, &d0, &d1, &d2, &d3, "%rds0", "%rds1", "%rds2", "%rds3", b0a, b1a, out,
            );
            emit_mma_k16(
                target, &d0, &d1, &d2, &d3, "%rds4", "%rds5", "%rds6", "%rds7", b0b, b1b, out,
            );
        }
    }

    // 5. Stage dS^T [Bc x 32] into `smem_ds` (for D=128, aliases `smem_do` after barrier!) & run MMA 5!
    if !is_d64 {
        let _ = writeln!(out, "    bar.sync 0;");
        // For D=128 (2 KV-warps x 2 D-warps), only w_d == 0 writes smem_ds!
        let _ = writeln!(out, "    setp.eq.u32 %p2, %r19, 0;");
        let _ = writeln!(out, "    @!%p2 bra L_DS_ST_SKIP;");
    }
    let _ = writeln!(out, "    mul.lo.u32 %r28, %r41, {ds_row_stride};");
    let _ = writeln!(out, "    shl.b32 %r29, %r40, 1;"); // (t*2)*2 bytes
    let _ = writeln!(out, "    add.u32 %r28, %r28, %r29;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r28;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd17, %rd20;"); // &smem_ds[kv_loc0, t*2]
    let _ = writeln!(out, "    add.u64 %rd21, %rd20, {};", 8 * ds_row_stride); // &smem_ds[kv_loc1, t*2]
    for nt in 0_u32..4 {
        let off = nt * 16; // 8 halfs = 16 B
        let r0 = nt * 2;
        let r1 = nt * 2 + 1;
        if off == 0 {
            let _ = writeln!(out, "    st.shared.b32 [%rd20], %rds{r0};");
            let _ = writeln!(out, "    st.shared.b32 [%rd21], %rds{r1};");
        } else {
            let _ = writeln!(out, "    st.shared.b32 [%rd20+{off}], %rds{r0};");
            let _ = writeln!(out, "    st.shared.b32 [%rd21+{off}], %rds{r1};");
        }
    }
    if !is_d64 {
        let _ = writeln!(out, "L_DS_ST_SKIP:");
    }
    let _ = writeln!(out, "    bar.sync 0;");

    // MMA 5: All 4 warps compute dQ_block [32(q) x hdim] = dS [32 x Bc] @ K [Bc x hdim]!
    // Split 4 warps as: w_q = warp_id >> 1 (16 Q rows each) x w_dq = warp_id & 1 (half of hdim each!).
    // For D=64: 1 pass of 32 D-cols (16 regs %fs0..15). For D=128: 2 passes of 32 D-cols (reusing %fs0..15!).
    let dq_passes: u32 = if is_d64 { 1 } else { 2 };
    let bc_k16_steps: u32 = bc / 16; // 4 for Bc=64, 2 for Bc=32
    // Precompute dS ldmatrix.x4.trans base address for this warp's 16 Q rows (`w_q * 16`):
    // lane -> kv_in_16 = %r26 (`((lane>>4)<<3)|(lane&7)`), q_sub_8 = %r27 << 3 (`((lane>>3)&1)*8`)
    let _ = writeln!(out, "    shl.b32 %r28, %r43, 4;"); // w_q * 16
    let _ = writeln!(out, "    shl.b32 %r29, %r27, 3;"); // q_sub_8
    let _ = writeln!(out, "    add.u32 %r28, %r28, %r29;"); // q_col_start
    let _ = writeln!(out, "    shl.b32 %r28, %r28, 1;"); // * 2 B
    let _ = writeln!(out, "    mul.lo.u32 %r29, %r26, {ds_row_stride};");
    let _ = writeln!(out, "    add.u32 %r28, %r28, %r29;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd23, %r28;");
    let _ = writeln!(out, "    add.u64 %rd23, %rd17, %rd23;"); // smem_ds ldmatrix base at kv=0

    // Precompute this warp's 2 global Q row indices for dQ atomic writeback: %r46 = dq_q0, %r47 = dq_q1
    let _ = writeln!(out, "    shl.b32 %r46, %r43, 4;");
    let _ = writeln!(out, "    add.u32 %r46, %r36, %r46;");
    let _ = writeln!(out, "    add.u32 %r46, %r46, %r6;"); // q_base + w_q*16 + group_id
    let _ = writeln!(out, "    add.u32 %r47, %r46, 8;");

    let chunks_per_wdq: u32 = if is_d64 { 4 } else { 8 }; // 32 cols (4x8) or 64 cols (8x8)
    for dq_pass in 0..dq_passes {
        if is_partial_d && dq_pass == 1 {
            // For D=80/96, w_dq==1 pass 1 covers cols 96..127 (all >= hdim) -> warp-uniform skip!
            let _ = writeln!(out, "    setp.ne.u32 %p11, %r44, 0;");
            let _ = writeln!(out, "    @%p11 bra L_DQ_PASS_SKIP_{dq_pass};");
        }
        for i in 0..16 {
            let _ = writeln!(out, "    mov.f32 %fs{i}, {zero_hex};");
        }
        // Starting 8-col D-chunk for this pass: w_dq * chunks_per_wdq + dq_pass * 4
        let _ = writeln!(out, "    mul.lo.u32 %r30, %r44, {chunks_per_wdq};");
        if dq_pass > 0 {
            let _ = writeln!(out, "    add.u32 %r30, %r30, {};", dq_pass * 4);
        }
        for kb in 0..bc_k16_steps {
            let ds_off = kb * 16 * ds_row_stride;
            if ds_off == 0 {
                let _ = writeln!(
                    out,
                    "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd23];"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd23+{ds_off}];"
                );
            }
            let k_kv_off = kb * half16_bytes;
            for d16_sub in 0_u32..2 {
                let _ = writeln!(out, "    add.u32 %r28, %r30, {};", d16_sub * 2);
                let _ = writeln!(out, "    add.u32 %r28, %r28, %r21;");
                let _ = writeln!(out, "    xor.b32 %r28, %r28, %r22;");
                let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
                let _ = writeln!(out, "    add.u32 %r28, %r35, %r28;");
                let _ = writeln!(out, "    cvt.u64.u32 %rd24, %r28;");
                let _ = writeln!(out, "    add.u64 %rd24, %rd13, %rd24;");
                if k_kv_off == 0 {
                    let _ = writeln!(
                        out,
                        "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd24];"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd24+{k_kv_off}];"
                    );
                }
                for (sub_n, b0, b1) in [(0_u32, "%rb4", "%rb5"), (1_u32, "%rb6", "%rb7")] {
                    let s0 = (d16_sub * 2 + sub_n) * 4;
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
                        b0,
                        b1,
                        out,
                    );
                }
            }
        }

        // Fire-and-forget `red.global.add.f32` into `dQ_f32`! (dQ_row_stride_B = 2 * q_row_stride_half_B!)
        let _ = writeln!(out, "    shl.b64 %rd25, %rd9, 1;"); // dq_row_stride_f32_B
        let _ = writeln!(out, "    shl.b32 %r28, %r30, 3;"); // base_d_col = chunk * 8
        let _ = writeln!(out, "    add.u32 %r28, %r28, %r40;"); // + t*2
        let _ = writeln!(out, "    mul.wide.u32 %rd26, %r28, 4;"); // col byte offset

        for (qr_idx, qr_reg) in [(0_u32, "%r46"), (1_u32, "%r47")] {
            let _ = writeln!(out, "    setp.lt.u32 %p4, {qr_reg}, %r1;");
            let _ = writeln!(out, "    @!%p4 bra L_DQ_SKIP_{dq_pass}_{qr_idx};");
            let _ = writeln!(out, "    cvt.u64.u32 %rd27, {qr_reg};");
            let _ = writeln!(out, "    mul.lo.u64 %rd27, %rd27, %rd25;");
            let _ = writeln!(out, "    add.u64 %rd27, %rd6, %rd27;");
            let _ = writeln!(out, "    add.u64 %rd27, %rd27, %rd26;");
            for n_col in 0_u32..4 {
                let s0 = n_col * 4 + qr_idx * 2;
                let s1 = s0 + 1;
                let off0 = n_col * 32; // 8 floats = 32 B
                let off1 = off0 + 4;
                if is_partial_d {
                    let _ = writeln!(out, "    add.u32 %r31, %r28, {};", n_col * 8);
                    let _ = writeln!(out, "    setp.lt.u32 %p11, %r31, {hdim};");
                    let _ = writeln!(out, "    @!%p11 bra L_DQ_COL_{dq_pass}_{qr_idx}_{n_col};");
                }
                let _ = writeln!(out, "    red.global.add.f32 [%rd27+{off0}], %fs{s0};");
                let _ = writeln!(out, "    red.global.add.f32 [%rd27+{off1}], %fs{s1};");
                if is_partial_d {
                    let _ = writeln!(out, "L_DQ_COL_{dq_pass}_{qr_idx}_{n_col}:");
                }
            }
            let _ = writeln!(out, "L_DQ_SKIP_{dq_pass}_{qr_idx}:");
        }
        if is_partial_d && dq_pass == 1 {
            let _ = writeln!(out, "L_DQ_PASS_SKIP_{dq_pass}:");
        }
    }

    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r36, %r36, 32;");
    let _ = writeln!(out, "    bra L_BQ_LOOP;");
    let _ = writeln!(out);

    // ==================== EPILOGUE: Write dK_f32 & dV_f32 (direct if MHA, fire-and-forget red if GQA!) ====================
    let _ = writeln!(out, "L_BQ_DONE:");
    let _ = writeln!(out, "    setp.gt.u32 %p9, %r2, %r10;"); // is_gqa = heads_q > heads_kv
    let _ = writeln!(out, "    shl.b64 %rd25, %rd10, 1;"); // kv_row_stride_f32_B
    let _ = writeln!(out, "    shl.b32 %r28, %r45, 3;"); // w_d * 64
    let _ = writeln!(out, "    add.u32 %r28, %r28, %r40;"); // + t*2
    let _ = writeln!(out, "    mul.wide.u32 %rd26, %r28, 4;");

    for (r, kv_reg) in [(0_u32, "%r38"), (1_u32, "%r39")] {
        let _ = writeln!(out, "    setp.lt.u32 %p4, {kv_reg}, %r1;");
        let _ = writeln!(out, "    @!%p4 bra L_DKV_SKIP_{r};");
        let _ = writeln!(out, "    cvt.u64.u32 %rd27, {kv_reg};");
        let _ = writeln!(out, "    mul.lo.u64 %rd27, %rd27, %rd25;");
        let _ = writeln!(out, "    add.u64 %rd28, %rd7, %rd27;");
        let _ = writeln!(out, "    add.u64 %rd28, %rd28, %rd26;"); // &dK_f32[kv, d]
        let _ = writeln!(out, "    add.u64 %rd29, %rd8, %rd27;");
        let _ = writeln!(out, "    add.u64 %rd29, %rd29, %rd26;"); // &dV_f32[kv, d]

        let _ = writeln!(out, "    @%p9 bra L_DKV_GQA_{r};");
        // MHA fast path: ZERO atomics!
        for n_col in 0_u32..8 {
            let i0 = n_col * 4 + r * 2;
            let i1 = i0 + 1;
            let off0 = n_col * 32;
            let off1 = off0 + 4;
            if is_partial_d {
                let _ = writeln!(out, "    add.u32 %r31, %r28, {};", n_col * 8);
                let _ = writeln!(out, "    setp.lt.u32 %p11, %r31, {hdim};");
                let _ = writeln!(out, "    @!%p11 bra L_DKV_MHA_{r}_{n_col};");
            }
            let _ = writeln!(out, "    st.global.f32 [%rd28+{off0}], %fdk{i0};");
            let _ = writeln!(out, "    st.global.f32 [%rd28+{off1}], %fdk{i1};");
            let _ = writeln!(out, "    st.global.f32 [%rd29+{off0}], %fdv{i0};");
            let _ = writeln!(out, "    st.global.f32 [%rd29+{off1}], %fdv{i1};");
            if is_partial_d {
                let _ = writeln!(out, "L_DKV_MHA_{r}_{n_col}:");
            }
        }
        let _ = writeln!(out, "    bra L_DKV_SKIP_{r};");
        let _ = writeln!(out, "L_DKV_GQA_{r}:");
        for n_col in 0_u32..8 {
            let i0 = n_col * 4 + r * 2;
            let i1 = i0 + 1;
            let off0 = n_col * 32;
            let off1 = off0 + 4;
            if is_partial_d {
                let _ = writeln!(out, "    add.u32 %r31, %r28, {};", n_col * 8);
                let _ = writeln!(out, "    setp.lt.u32 %p11, %r31, {hdim};");
                let _ = writeln!(out, "    @!%p11 bra L_DKV_GQAC_{r}_{n_col};");
            }
            let _ = writeln!(out, "    red.global.add.f32 [%rd28+{off0}], %fdk{i0};");
            let _ = writeln!(out, "    red.global.add.f32 [%rd28+{off1}], %fdk{i1};");
            let _ = writeln!(out, "    red.global.add.f32 [%rd29+{off0}], %fdv{i0};");
            let _ = writeln!(out, "    red.global.add.f32 [%rd29+{off1}], %fdv{i1};");
            if is_partial_d {
                let _ = writeln!(out, "L_DKV_GQAC_{r}_{n_col}:");
            }
        }
        let _ = writeln!(out, "L_DKV_SKIP_{r}:");
    }

    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
