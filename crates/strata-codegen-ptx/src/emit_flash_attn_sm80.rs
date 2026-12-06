//! Milestone 46 — True `sm_80`/`sm_89`/`sm_90` FlashAttention-4 Forward (Overlapped 2-Stage `cp.async`
//! K/V Ring Pipeline) & Atomic-Free Split-Loop Backward (`bwd_dkv` + `bwd_dq`) for ALL `D=64, 80, 96, 128`.
//!
//! Architecture breakthroughs closing the v8.1 L4 (`sm_89`) dense causal FlashAttention gap:
//! 1. **Overlapped K/V Ring Forward (`sm_80`/`sm_89`/`sm_90`/`sm_90a`/`sm_100a`):**
//!    Double-buffered `smem_k[2]` + overlapped `smem_v[1]` (`12 KiB` SRAM for `D=64`, `40 KiB` for `D=80..128`):
//!    - Prefetches `V[j]` asynchronously during `Q @ K[j]^T + softmax`.
//!    - Prefetches `K[j+1]` asynchronously during `O += P @ V[j]`.
//!    - Zero `cp.async.wait_group 0` inside the steady-state loop!
//! 2. **Atomic-Free Split-Loop FA4 Backward (ALL 6 targets `sm_75`..`sm_100a`):**
//!    - `strata_rt_flash_attn_fa4_bwd_dkv_d{64,80,96,128}`: KV-parallel `Bc=64|32` computing ONLY `dK`/`dV`
//!      (4 TC MMAs, ZERO `smem_ds`, ZERO `dQ` global atomics, overlapped `cp.async` Q/dO on `sm_80+`).
//!    - `strata_rt_flash_attn_fa4_bwd_dq_d{64,80,96,128}`: Q-parallel (`Br=64` for `D=64`, `Br=32` 2x2-warp
//!      for `D=80..128`) computing ONLY `dQ` purely in FP32 registers (`32` regs/thread -> 2 CTAs/SM!) with
//!      ZERO `smem_ds`, ZERO `ldmatrix.x4.trans` on `dS`, and ZERO global atomics!

use std::fmt::Write;

use crate::emit_flash_attn_tc::{emit_coop_load_half_tile, emit_mma_k16, emit_pack_half2};
use crate::emit_gemm::ptx_f32_hex;
use crate::target::PtxTarget;

/// Emit Overlapped 2-Stage `cp.async` Ring-Buffered FlashAttention-4 Forward (`sm_80+`) for `hdim`.
///
/// Uses the canonical entry name `strata_rt_flash_attn_tc_fwd_d{hdim}` and identical parameter ABI.
/// Grid: `(ceil(seq / 64), batch * heads_q, 1)`, Block: `(128, 1, 1)`.
pub(crate) fn emit_flash_attn_sm80_fwd_sized(target: PtxTarget, hdim: u32, out: &mut String) {
    let is_d64 = hdim == 64;
    let is_partial_d = hdim == 80 || hdim == 96;
    let d_pad: u32 = if is_d64 { 64 } else { 128 };
    let d_tiles = hdim / 16; // 4, 5, 6, 8
    let o_regs = (hdim / 8) * 4; // 32, 40, 48, 64
    let row_shift: u32 = if is_d64 { 7 } else { 8 };
    let kv_stage_bytes: u32 = 32 * d_pad * 2; // 4096 (D=64) or 8192 (D=80/96/128)
    let half16_bytes: u32 = 16 * d_pad * 2;
    let sym = format!("strata_rt_flash_attn_tc_fwd_d{hdim}");

    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let neg_inf = ptx_f32_hex(-1.0e30);
    let neg_clamp = ptx_f32_hex(-1.0e20);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);
    let ln2 = ptx_f32_hex(std::f32::consts::LN_2);

    let _ = writeln!(
        out,
        "// Strata M46 FlashAttention-4 Overlapped 2-Stage cp.async Ring Forward (D={hdim}, target={})",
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
    // Target >= 3 CTAs/SM on D=64 (<= 168 regs/thread, 0 stack, 0 spills, +50% occupancy vs 202 regs!)
    // and >= 2 CTAs/SM on D=80/96/128!
    let _ = writeln!(out, ".maxntid 128, 1, 1");
    let min_ctas = if is_d64 { 3 } else { 2 };
    let _ = writeln!(out, ".minnctapersm {min_ctas}");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<15>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<48>;");
    let _ = writeln!(out, "    .reg .u64 %rd<26>;");
    let _ = writeln!(out, "    .reg .b32 %rb<26>;");
    if is_d64 {
        let _ = writeln!(out, "    .reg .b32 %rq<16>;");
    }
    let _ = writeln!(out, "    .reg .b32 %rp<8>;");
    let _ = writeln!(out, "    .reg .f32 %fo<{o_regs}>;");
    let _ = writeln!(out, "    .reg .f32 %fs<16>;");
    let _ = writeln!(out, "    .reg .f32 %fm<4>;");
    let _ = writeln!(out, "    .reg .f32 %ft<8>;");

    // Static SRAM <= 40 KiB: D=64 uses 12 KiB (smem_k[8192] aliases Q prologue + smem_v[4096]);
    // D=80/96/128 uses 40 KiB (smem_q[16384] + smem_k[16384] + smem_v[8192]).
    if is_d64 {
        let _ = writeln!(out, "    .shared .align 16 .b8 smem_k[8192];");
        let _ = writeln!(out, "    .shared .align 16 .b8 smem_v[4096];");
    } else {
        let _ = writeln!(out, "    .shared .align 16 .b8 smem_q[16384];");
        let _ = writeln!(out, "    .shared .align 16 .b8 smem_k[16384];");
        let _ = writeln!(out, "    .shared .align 16 .b8 smem_v[8192];");
    }
    let _ = writeln!(out);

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
    let _ = writeln!(out, "    mul.f32 %ft0, %ft0, {log2e};");
    let _ = writeln!(out, "    ld.param.u32 %r11, [p_causal];");
    let _ = writeln!(out, "    ld.param.u32 %r12, [p_window];");
    let _ = writeln!(out, "    ld.param.u32 %r13, [p_layout_bthd];");

    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;"); // warp 0..3
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;"); // lane 0..31
    let _ = writeln!(out, "    shr.u32 %r6, %r5, 2;"); // group 0..7
    let _ = writeln!(out, "    and.b32 %r7, %r5, 3;"); // t_in_group 0..3
    let _ = writeln!(out, "    mov.u32 %r8, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r8, %r8, 6;"); // cta_q_base
    let _ = writeln!(out, "    shl.b32 %r9, %r4, 4;");
    let _ = writeln!(out, "    add.u32 %r9, %r8, %r9;"); // warp_q_base

    let _ = writeln!(out, "    mov.u32 %r14, %ctaid.y;");
    let _ = writeln!(out, "    div.u32 %r15, %r14, %r2;"); // b
    let _ = writeln!(out, "    rem.u32 %r16, %r14, %r2;"); // h_q
    let _ = writeln!(out, "    div.u32 %r17, %r2, %r10;"); // gqa_ratio
    let _ = writeln!(out, "    div.u32 %r18, %r16, %r17;"); // h_kv

    let _ = writeln!(out, "    setp.ne.u32 %p0, %r13, 0;");
    let _ = writeln!(out, "    @%p0 bra L_F80_BTHD;");
    let _ = writeln!(out, "    mov.u64 %rd5, {};", hdim * 2);
    let _ = writeln!(out, "    mov.u64 %rd6, {};", hdim * 2);
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r14, %r1;");
    let _ = writeln!(out, "    mul.lo.u64 %rd7, %rd7, {};", hdim * 2);
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd7;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd7;");
    let _ = writeln!(out, "    mad.lo.u32 %r19, %r15, %r10, %r18;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r19, %r1;");
    let _ = writeln!(out, "    mul.lo.u64 %rd8, %rd8, {};", hdim * 2);
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd8;");
    let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd8;");
    let _ = writeln!(out, "    bra L_F80_LDONE;");
    let _ = writeln!(out, "L_F80_BTHD:");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r2, {};", hdim * 2);
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r10, {};", hdim * 2);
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
    let _ = writeln!(out, "L_F80_LDONE:");

    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r14, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd7, %rd7, 2;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd4, %rd7;");

    if is_d64 {
        let _ = writeln!(out, "    mov.u64 %rd9, smem_k;"); // aliases Q prologue, then K[0..1]
        let _ = writeln!(out, "    mov.u64 %rd10, smem_k;");
        let _ = writeln!(out, "    mov.u64 %rd11, smem_v;");
    } else {
        let _ = writeln!(out, "    mov.u64 %rd9, smem_q;");
        let _ = writeln!(out, "    mov.u64 %rd10, smem_k;");
        let _ = writeln!(out, "    mov.u64 %rd11, smem_v;");
    }

    // Load Q [64 x hdim]
    emit_coop_load_half_tile(
        target, "F80Q", 64, hdim, "%rd0", "%rd5", "%r8", "%r1", "%rd9", out,
    );
    let _ = writeln!(out, "    cp.async.commit_group;");
    let _ = writeln!(out, "    cp.async.wait_group 0;");
    let _ = writeln!(out, "    bar.sync 0;");

    let _ = writeln!(out, "    and.b32 %r20, %r5, 15;");
    let _ = writeln!(out, "    shr.u32 %r21, %r5, 4;");
    let _ = writeln!(out, "    and.b32 %r22, %r20, 7;");
    let _ = writeln!(out, "    shl.b32 %r23, %r4, 4;");
    let _ = writeln!(out, "    add.u32 %r23, %r23, %r20;");
    let _ = writeln!(out, "    shl.b32 %r24, %r23, {row_shift};");

    if is_d64 {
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
        let _ = writeln!(out, "    bar.sync 0;");
    }

    let _ = writeln!(out, "    and.b32 %r25, %r5, 7;");
    let _ = writeln!(out, "    shl.b32 %r26, %r21, 3;");
    let _ = writeln!(out, "    or.b32 %r26, %r26, %r25;");
    let _ = writeln!(out, "    shr.u32 %r27, %r5, 3;");
    let _ = writeln!(out, "    and.b32 %r27, %r27, 1;");
    let _ = writeln!(out, "    shl.b32 %r34, %r26, {row_shift};");
    let _ = writeln!(out, "    shl.b32 %r35, %r20, {row_shift};");

    for i in 0..o_regs {
        let _ = writeln!(out, "    mov.f32 %fo{i}, {zero_hex};");
    }
    let _ = writeln!(out, "    mov.f32 %fm0, {neg_inf};");
    let _ = writeln!(out, "    mov.f32 %fm1, {neg_inf};");
    let _ = writeln!(out, "    mov.f32 %fm2, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %fm3, {zero_hex};");

    // KV loop range `[%r36, %r37)`
    let _ = writeln!(out, "    mov.u32 %r36, 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r12, 0;");
    let _ = writeln!(out, "    @%p1 bra L_F80_WINSK;");
    let _ = writeln!(out, "    sub.u32 %r38, %r12, 1;");
    let _ = writeln!(out, "    setp.gt.u32 %p2, %r8, %r38;");
    let _ = writeln!(out, "    @!%p2 bra L_F80_WINSK;");
    let _ = writeln!(out, "    sub.u32 %r36, %r8, %r38;");
    let _ = writeln!(out, "    and.b32 %r36, %r36, 0xffffffe0;");
    let _ = writeln!(out, "L_F80_WINSK:");

    let _ = writeln!(out, "    mov.u32 %r37, %r1;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r11, 0;");
    let _ = writeln!(out, "    @%p1 bra L_F80_CLIM;");
    let _ = writeln!(out, "    add.u32 %r38, %r8, 64;");
    let _ = writeln!(out, "    min.u32 %r37, %r37, %r38;");
    let _ = writeln!(out, "L_F80_CLIM:");

    let _ = writeln!(out, "    add.u32 %r38, %r9, %r6;");
    let _ = writeln!(out, "    add.u32 %r39, %r38, 8;");
    let _ = writeln!(out, "    shl.b32 %r40, %r7, 1;");

    let _ = writeln!(out, "    setp.ge.u32 %p1, %r36, %r37;");
    let _ = writeln!(out, "    @%p1 bra L_F80_DONE;");

    // ---- PRIME RING PIPELINE: Issue K[0] -> smem_k[0], then V[0] -> smem_v, wait for K[0] ONLY! ----
    let _ = writeln!(out, "    mov.u32 %r41, 0;"); // stage = 0 (0 or 1)
    emit_coop_load_half_tile(
        target, "F80K0", 32, hdim, "%rd1", "%rd6", "%r36", "%r1", "%rd10", out,
    );
    let _ = writeln!(out, "    cp.async.commit_group;");
    emit_coop_load_half_tile(
        target, "F80V0", 32, hdim, "%rd2", "%rd6", "%r36", "%r1", "%rd11", out,
    );
    let _ = writeln!(out, "    cp.async.commit_group;");
    let _ = writeln!(out, "    cp.async.wait_group 1;");
    let _ = writeln!(out, "    bar.sync 0;");

    // ==================== OVERLAPPED KV LOOP ====================
    let _ = writeln!(out, "L_F80_LOOP:");
    // Active K buffer pointer: %rd15 = smem_k + stage * kv_stage_bytes
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r41, {kv_stage_bytes};");
    let _ = writeln!(out, "    add.u64 %rd15, %rd10, %rd15;");

    // 1. S = Q @ K[stage]^T (overlaps with V[step] DMA!)
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fs{i}, {zero_hex};");
    }
    for dt in 0..d_tiles {
        let c0 = dt * 2;
        if !is_d64 {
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
        let _ = writeln!(out, "    add.u32 %r28, %r27, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r25;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r34, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r28;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd15, %rd13;");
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

    // 2. Scale, interior fast-path mask, conditional softmax & pack P -> %rp0..7 (still overlaps with V[step]!)
    for i in 0..16 {
        let _ = writeln!(out, "    mul.f32 %fs{i}, %fs{i}, %ft0;");
    }
    let _ = writeln!(out, "    add.u32 %r28, %r36, 32;");
    let _ = writeln!(out, "    setp.le.u32 %p2, %r28, %r1;");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r11, 0;");
    let _ = writeln!(out, "    setp.le.u32 %p4, %r28, %r9;");
    let _ = writeln!(out, "    or.pred %p3, %p3, %p4;");
    let _ = writeln!(out, "    and.pred %p2, %p2, %p3;");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r12, 0;");
    let _ = writeln!(out, "    and.pred %p2, %p2, %p3;");
    let _ = writeln!(out, "    @%p2 bra L_F80_MDONE;");

    for nt in 0_u32..4 {
        for sub in 0_u32..2 {
            let col_off = nt * 8 + sub;
            let _ = writeln!(out, "    add.u32 %r29, %r36, %r40;");
            if col_off > 0 {
                let _ = writeln!(out, "    add.u32 %r29, %r29, {col_off};");
            }
            let _ = writeln!(out, "    setp.lt.u32 %p3, %r29, %r1;");
            for (qr_reg, s_reg) in [("%r38", nt * 4 + sub), ("%r39", nt * 4 + 2 + sub)] {
                let _ = writeln!(out, "    mov.pred %p4, %p3;");
                let _ = writeln!(out, "    setp.eq.u32 %p5, %r11, 0;");
                let _ = writeln!(out, "    setp.le.u32 %p6, %r29, {qr_reg};");
                let _ = writeln!(out, "    or.pred %p5, %p5, %p6;");
                let _ = writeln!(out, "    and.pred %p4, %p4, %p5;");
                let _ = writeln!(out, "    setp.eq.u32 %p5, %r12, 0;");
                let _ = writeln!(out, "    add.u32 %r30, %r29, %r12;");
                let _ = writeln!(out, "    setp.lt.u32 %p6, {qr_reg}, %r30;");
                let _ = writeln!(out, "    or.pred %p5, %p5, %p6;");
                let _ = writeln!(out, "    and.pred %p4, %p4, %p5;");
                let _ = writeln!(out, "    selp.f32 %fs{s_reg}, %fs{s_reg}, {neg_inf}, %p4;");
            }
        }
    }
    let _ = writeln!(out, "L_F80_MDONE:");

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
        let _ = writeln!(out, "    max.f32 %ft1, %fs{}, %fs{};", s_ids[0], s_ids[1]);
        let _ = writeln!(out, "    max.f32 %ft2, %fs{}, %fs{};", s_ids[2], s_ids[3]);
        let _ = writeln!(out, "    max.f32 %ft3, %fs{}, %fs{};", s_ids[4], s_ids[5]);
        let _ = writeln!(out, "    max.f32 %ft4, %fs{}, %fs{};", s_ids[6], s_ids[7]);
        let _ = writeln!(out, "    max.f32 %ft1, %ft1, %ft2;");
        let _ = writeln!(out, "    max.f32 %ft3, %ft3, %ft4;");
        let _ = writeln!(out, "    max.f32 %ft1, %ft1, %ft3;");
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

        let _ = writeln!(out, "    max.f32 %ft3, {m_reg}, %ft1;");
        let _ = writeln!(out, "    max.f32 %ft4, %ft3, {neg_clamp};");
        let _ = writeln!(out, "    setp.gt.f32 %p12, %ft3, {m_reg};");
        let _ = writeln!(out, "    vote.sync.any.pred %p12, %p12, 0xffffffff;");
        let _ = writeln!(out, "    @!%p12 bra L_F80_SR_{r};");
        let _ = writeln!(out, "    sub.f32 %ft5, {m_reg}, %ft4;");
        let _ = writeln!(out, "    ex2.approx.f32 %ft5, %ft5;");
        let _ = writeln!(out, "    mov.f32 {m_reg}, %ft3;");
        let _ = writeln!(out, "    mul.f32 {l_reg}, {l_reg}, %ft5;");
        for n_col in 0..(hdim / 8) {
            let o0 = n_col * 4 + r * 2;
            let o1 = o0 + 1;
            let _ = writeln!(out, "    mul.f32 %fo{o0}, %fo{o0}, %ft5;");
            let _ = writeln!(out, "    mul.f32 %fo{o1}, %fo{o1}, %ft5;");
        }
        let _ = writeln!(out, "L_F80_SR_{r}:");

        let _ = writeln!(out, "    mov.f32 %ft6, {zero_hex};");
        for &sid in &s_ids {
            let _ = writeln!(out, "    sub.f32 %fs{sid}, %fs{sid}, %ft4;");
            let _ = writeln!(out, "    ex2.approx.f32 %fs{sid}, %fs{sid};");
            let _ = writeln!(out, "    add.f32 %ft6, %ft6, %fs{sid};");
        }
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

    for pair in 0_u32..8 {
        emit_pack_half2(
            target,
            &format!("%rp{pair}"),
            &format!("%fs{}", pair * 2),
            &format!("%fs{}", pair * 2 + 1),
            out,
        );
    }

    // 3. Prefetch K[next] into `smem_k[stage ^ 1]` BEFORE waiting for V[cur]!
    let _ = writeln!(out, "    add.u32 %r42, %r36, 32;"); // next_kv_base
    let _ = writeln!(out, "    xor.b32 %r43, %r41, 1;"); // next_stage
    let _ = writeln!(out, "    setp.lt.u32 %p13, %r42, %r37;");
    let _ = writeln!(out, "    @!%p13 bra L_F80_WV_LAST;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r43, {kv_stage_bytes};");
    let _ = writeln!(out, "    add.u64 %rd16, %rd10, %rd16;");
    emit_coop_load_half_tile(
        target, "F80KN", 32, hdim, "%rd1", "%rd6", "%r42", "%r1", "%rd16", out,
    );
    let _ = writeln!(out, "    cp.async.commit_group;");
    let _ = writeln!(out, "    cp.async.wait_group 1;"); // V[cur] landed, K[next] flying!
    let _ = writeln!(out, "    bra L_F80_VREADY;");
    let _ = writeln!(out, "L_F80_WV_LAST:");
    let _ = writeln!(out, "    cp.async.wait_group 0;");
    let _ = writeln!(out, "L_F80_VREADY:");
    let _ = writeln!(out, "    bar.sync 0;");

    // 4. O += P @ V[cur] (overlaps with K[next] DMA!)
    for dt in 0..d_tiles {
        let c0 = dt * 2;
        let _ = writeln!(out, "    add.u32 %r28, %r21, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r22;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r35, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd14, %r28;");
        let _ = writeln!(out, "    add.u64 %rd14, %rd11, %rd14;");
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

    // 5. Done reading smem_v: prefetch V[next] -> smem_v and wait ONLY for K[next]!
    let _ = writeln!(out, "    @!%p13 bra L_F80_DONE;");
    let _ = writeln!(out, "    bar.sync 0;");
    emit_coop_load_half_tile(
        target, "F80VN", 32, hdim, "%rd2", "%rd6", "%r42", "%r1", "%rd11", out,
    );
    let _ = writeln!(out, "    cp.async.commit_group;");
    let _ = writeln!(out, "    cp.async.wait_group 1;"); // K[next] landed, V[next] flying!
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    mov.u32 %r36, %r42;");
    let _ = writeln!(out, "    mov.u32 %r41, %r43;");
    let _ = writeln!(out, "    bra L_F80_LOOP;");

    // ---- EPILOGUE: Normalize O / l, write Out (bf16x2) & LSE (f32) ----
    let _ = writeln!(out, "L_F80_DONE:");
    for (r, qr_reg) in [(0_u32, "%r38"), (1_u32, "%r39")] {
        let m_reg = format!("%fm{r}");
        let l_reg = format!("%fm{}", r + 2);
        let _ = writeln!(out, "    setp.lt.u32 %p4, {qr_reg}, %r1;");
        let _ = writeln!(out, "    @!%p4 bra L_F80_SKIP_{r};");
        let _ = writeln!(out, "    setp.gt.f32 %p5, {l_reg}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %ft1, {one_hex};");
        let _ = writeln!(out, "    @%p5 div.rn.f32 %ft1, %ft1, {l_reg};");
        let _ = writeln!(out, "    @!%p5 mov.f32 %ft1, {zero_hex};");
        let _ = writeln!(out, "    cvt.u64.u32 %rd12, {qr_reg};");
        let _ = writeln!(out, "    mul.lo.u64 %rd12, %rd12, %rd5;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd3, %rd12;");
        let _ = writeln!(out, "    shl.b32 %r28, %r40, 1;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r28;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd12, %rd13;");
        for n_col in 0..(hdim / 8) {
            let o0 = n_col * 4 + r * 2;
            let o1 = o0 + 1;
            let off = n_col * 16;
            let _ = writeln!(out, "    mul.f32 %ft2, %fo{o0}, %ft1;");
            let _ = writeln!(out, "    mul.f32 %ft3, %fo{o1}, %ft1;");
            emit_pack_half2(target, "%rb0", "%ft2", "%ft3", out);
            if off == 0 {
                let _ = writeln!(out, "    st.global.b32 [%rd12], %rb0;");
            } else {
                let _ = writeln!(out, "    st.global.b32 [%rd12+{off}], %rb0;");
            }
        }
        let _ = writeln!(out, "    setp.eq.u32 %p6, %r7, 0;");
        let _ = writeln!(out, "    @!%p6 bra L_F80_SKIP_{r};");
        let _ = writeln!(out, "    mov.f32 %ft2, {neg_inf};");
        let _ = writeln!(out, "    @!%p5 bra L_F80_STLSE_{r};");
        let _ = writeln!(out, "    lg2.approx.f32 %ft2, {l_reg};");
        let _ = writeln!(out, "    add.f32 %ft2, {m_reg}, %ft2;");
        let _ = writeln!(out, "    mul.f32 %ft2, %ft2, {ln2};");
        let _ = writeln!(out, "L_F80_STLSE_{r}:");
        let _ = writeln!(out, "    mul.wide.u32 %rd12, {qr_reg}, 4;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd4, %rd12;");
        let _ = writeln!(out, "    st.global.f32 [%rd12], %ft2;");
        let _ = writeln!(out, "L_F80_SKIP_{r}:");
    }
    let _ = is_partial_d;
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Emit Atomic-Free Q-Parallel FA4 Backward `dQ` kernel (`strata_rt_flash_attn_fa4_bwd_dq_d{hdim}`).
///
/// Works on ALL 6 targets (`sm_75`, `sm_80`, `sm_89`, `sm_90`, `sm_90a`, `sm_100a`) with ZERO global
/// atomics, ZERO `smem_ds`, and only `32` FP32 `dQ` accumulator registers per thread:
/// - `D=64`:  `Br=64` (4 Q-warps x 16 rows x 64 D), `Bc=32` (`24 KiB` SRAM on `sm_75`, `28 KiB` 2-stage K on `sm_80+`).
/// - `D=80/96/128`: `Br=32` (2 Q-warps x 2 D-halves of 64), `Bc=32` (`32 KiB` SRAM on `sm_75`, `40 KiB` 2-stage K on `sm_80+`).
///
/// Grid: `(ceil(seq / Br), batch * heads_q, 1)`, Block: `(128, 1, 1)`.
pub(crate) fn emit_flash_attn_fa4_bwd_dq_sized(target: PtxTarget, hdim: u32, out: &mut String) {
    let is_d64 = hdim == 64;
    let is_partial_d = hdim == 80 || hdim == 96;
    let d_pad: u32 = if is_d64 { 64 } else { 128 };
    let br: u32 = if is_d64 { 64 } else { 32 };
    let br_shift: u32 = if is_d64 { 6 } else { 5 };
    let d_tiles = hdim / 16; // 4, 5, 6, 8
    let row_shift: u32 = if is_d64 { 7 } else { 8 };
    let smem_q_bytes: u32 = br * d_pad * 2; // 8192 for ALL 4 head dims!
    let kv_stage_bytes: u32 = 32 * d_pad * 2; // 4096 (D=64) or 8192 (D=80..128)
    let smem_k_bytes: u32 = if target.supports_cp_async() {
        kv_stage_bytes * 2
    } else {
        kv_stage_bytes
    };
    let half16_bytes: u32 = 16 * d_pad * 2;
    let sym = format!("strata_rt_flash_attn_fa4_bwd_dq_d{hdim}");

    let zero_hex = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);

    let _ = writeln!(
        out,
        "// Strata M46 Atomic-Free Q-Parallel FA4 Backward dQ (D={hdim}, Br={br}, Bc=32, 0 atomics, target={})",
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
    let _ = writeln!(out, "    .param .u32 p_batch,");
    let _ = writeln!(out, "    .param .u32 p_seq,");
    let _ = writeln!(out, "    .param .u32 p_heads_q,");
    let _ = writeln!(out, "    .param .u32 p_heads_kv,");
    let _ = writeln!(out, "    .param .f32 p_scale,");
    let _ = writeln!(out, "    .param .u32 p_causal,");
    let _ = writeln!(out, "    .param .u32 p_window,");
    let _ = writeln!(out, "    .param .u32 p_layout_bthd");
    let _ = writeln!(out, ")");
    // Force >= 4 CTAs/SM on D=64 (<= 128 regs/thread, 2x occupancy vs unconstrained 202 regs!)
    // and >= 2 CTAs/SM on D=80/96/128 (<= 160 regs/thread on sm_80/89/90)!
    let _ = writeln!(out, ".maxntid 128, 1, 1");
    let min_ctas = if is_d64 { 4 } else { 2 };
    let _ = writeln!(out, ".minnctapersm {min_ctas}");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<15>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<48>;");
    let _ = writeln!(out, "    .reg .u64 %rd<26>;");
    let _ = writeln!(out, "    .reg .b32 %rb<26>;");
    let _ = writeln!(out, "    .reg .b32 %rds<8>;");
    // Always 32 FP32 dQ accumulators per thread (16 rows x 64 D-cols)!
    let _ = writeln!(out, "    .reg .f32 %fdq<32>;");
    let _ = writeln!(out, "    .reg .f32 %fs<16>;");
    let _ = writeln!(out, "    .reg .f32 %fdp<16>;");
    let _ = writeln!(out, "    .reg .f32 %ft<10>;");

    let _ = writeln!(out, "    .shared .align 16 .b8 smem_q[{smem_q_bytes}];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_do[{smem_q_bytes}];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_k[{smem_k_bytes}];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_v[{kv_stage_bytes}];");
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_do];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_lse];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_drow];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_dq_f32];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_batch];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_seq];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_heads_q];");
    let _ = writeln!(out, "    ld.param.u32 %r10, [p_heads_kv];");
    let _ = writeln!(out, "    ld.param.f32 %ft0, [p_scale];"); // scale
    let _ = writeln!(out, "    mul.f32 %ft1, %ft0, {log2e};"); // scale * log2e
    let _ = writeln!(out, "    mov.f32 %ft2, {log2e};"); // log2e
    let _ = writeln!(out, "    ld.param.u32 %r11, [p_causal];");
    let _ = writeln!(out, "    ld.param.u32 %r12, [p_window];");
    let _ = writeln!(out, "    ld.param.u32 %r13, [p_layout_bthd];");

    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;"); // warp 0..3
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;"); // lane 0..31
    let _ = writeln!(out, "    shr.u32 %r6, %r5, 2;"); // group 0..7
    let _ = writeln!(out, "    and.b32 %r7, %r5, 3;"); // t_in_group 0..3
    let _ = writeln!(out, "    mov.u32 %r8, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r8, %r8, {br_shift};"); // cta_q_base

    // Warp partitioning: D=64 -> w_q=warp, w_d=0; D=80..128 -> w_q=warp>>1, w_d=warp&1
    if is_d64 {
        let _ = writeln!(out, "    mov.u32 %r9, %r4;"); // w_q
        let _ = writeln!(out, "    mov.u32 %r19, 0;"); // w_d
    } else {
        let _ = writeln!(out, "    shr.u32 %r9, %r4, 1;"); // w_q (0..1)
        let _ = writeln!(out, "    and.b32 %r19, %r4, 1;"); // w_d (0..1)
    }

    let _ = writeln!(out, "    mov.u32 %r14, %ctaid.y;");
    let _ = writeln!(out, "    div.u32 %r15, %r14, %r2;"); // b
    let _ = writeln!(out, "    rem.u32 %r16, %r14, %r2;"); // h_q
    let _ = writeln!(out, "    div.u32 %r17, %r2, %r10;"); // gqa_ratio
    let _ = writeln!(out, "    div.u32 %r18, %r16, %r17;"); // h_kv

    let _ = writeln!(out, "    setp.ne.u32 %p0, %r13, 0;");
    let _ = writeln!(out, "    @%p0 bra L_BDQ_BTHD;");
    let _ = writeln!(out, "    mov.u64 %rd7, {};", hdim * 2); // q_stride_half_B
    let _ = writeln!(out, "    mov.u64 %rd8, {};", hdim * 2); // kv_stride_half_B
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r14, %r1;");
    let _ = writeln!(out, "    mul.lo.u64 %rd9, %rd9, {};", hdim * 2);
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd9;"); // Q
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd9;"); // dO
    let _ = writeln!(out, "    shl.b64 %rd10, %rd9, 1;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd10;"); // dQ_f32
    let _ = writeln!(out, "    mad.lo.u32 %r20, %r15, %r10, %r18;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r20, %r1;");
    let _ = writeln!(out, "    mul.lo.u64 %rd9, %rd9, {};", hdim * 2);
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd9;"); // K
    let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd9;"); // V
    let _ = writeln!(out, "    bra L_BDQ_LDONE;");
    let _ = writeln!(out, "L_BDQ_BTHD:");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r2, {};", hdim * 2);
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r10, {};", hdim * 2);
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r15, %r1;");
    let _ = writeln!(out, "    mul.lo.u64 %rd9, %rd9, %rd7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r16, {};", hdim * 2);
    let _ = writeln!(out, "    add.u64 %rd9, %rd9, %rd10;");
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd9;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd9;");
    let _ = writeln!(out, "    shl.b64 %rd10, %rd9, 1;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd6, %rd10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r15, %r1;");
    let _ = writeln!(out, "    mul.lo.u64 %rd9, %rd9, %rd8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r18, {};", hdim * 2);
    let _ = writeln!(out, "    add.u64 %rd9, %rd9, %rd10;");
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd9;");
    let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd9;");
    let _ = writeln!(out, "L_BDQ_LDONE:");

    // LSE & D_row pointers for head `bh_q`
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r14, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd9, %rd9, 2;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd4, %rd9;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd5, %rd9;");

    let _ = writeln!(out, "    mov.u64 %rd11, smem_q;");
    let _ = writeln!(out, "    mov.u64 %rd12, smem_do;");
    let _ = writeln!(out, "    mov.u64 %rd13, smem_k;");
    let _ = writeln!(out, "    mov.u64 %rd14, smem_v;");

    // Stage Q [Br x hdim] & dO [Br x hdim] ONCE into SRAM!
    emit_coop_load_half_tile(
        target, "BDQQ", br, hdim, "%rd0", "%rd7", "%r8", "%r1", "%rd11", out,
    );
    emit_coop_load_half_tile(
        target, "BDQDO", br, hdim, "%rd3", "%rd7", "%r8", "%r1", "%rd12", out,
    );
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cp.async.commit_group;");
        let _ = writeln!(out, "    cp.async.wait_group 0;");
    }
    let _ = writeln!(out, "    bar.sync 0;");

    // Precompute this thread's 2 query rows (%r38 = q0, %r39 = q1) and cache their LSE*log2e (%ft3,%ft4) & D_row (%ft5,%ft6)!
    let _ = writeln!(out, "    shl.b32 %r44, %r9, 4;");
    let _ = writeln!(out, "    add.u32 %r44, %r8, %r44;"); // warp_q_base
    let _ = writeln!(out, "    add.u32 %r38, %r44, %r6;"); // q_row0
    let _ = writeln!(out, "    add.u32 %r39, %r38, 8;"); // q_row1
    let _ = writeln!(out, "    shl.b32 %r40, %r7, 1;"); // t * 2

    for (idx, qr_reg, lse_f, dr_f) in [
        (0_u32, "%r38", "%ft3", "%ft5"),
        (1_u32, "%r39", "%ft4", "%ft6"),
    ] {
        let _ = writeln!(out, "    mov.f32 {lse_f}, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 {dr_f}, {zero_hex};");
        let _ = writeln!(out, "    setp.lt.u32 %p1, {qr_reg}, %r1;");
        let _ = writeln!(out, "    @!%p1 bra L_BDQ_LD{idx};");
        let _ = writeln!(out, "    mul.wide.u32 %rd15, {qr_reg}, 4;");
        let _ = writeln!(out, "    add.u64 %rd16, %rd4, %rd15;");
        let _ = writeln!(out, "    ld.global.f32 {lse_f}, [%rd16];");
        let _ = writeln!(out, "    mul.f32 {lse_f}, {lse_f}, %ft2;"); // LSE * log2e
        let _ = writeln!(out, "    add.u64 %rd16, %rd5, %rd15;");
        let _ = writeln!(out, "    ld.global.f32 {dr_f}, [%rd16];");
        let _ = writeln!(out, "L_BDQ_LD{idx}:");
    }

    // Precompute `ldmatrix` lane coordinates
    let _ = writeln!(out, "    and.b32 %r20, %r5, 15;");
    let _ = writeln!(out, "    shr.u32 %r21, %r5, 4;");
    let _ = writeln!(out, "    and.b32 %r22, %r20, 7;");
    let _ = writeln!(out, "    shl.b32 %r23, %r9, 4;");
    let _ = writeln!(out, "    add.u32 %r23, %r23, %r20;"); // q_smem_row
    let _ = writeln!(out, "    shl.b32 %r24, %r23, {row_shift};");
    let _ = writeln!(out, "    and.b32 %r25, %r5, 7;");
    let _ = writeln!(out, "    shl.b32 %r26, %r21, 3;");
    let _ = writeln!(out, "    or.b32 %r26, %r26, %r25;");
    let _ = writeln!(out, "    shr.u32 %r27, %r5, 3;");
    let _ = writeln!(out, "    and.b32 %r27, %r27, 1;");
    let _ = writeln!(out, "    shl.b32 %r34, %r26, {row_shift};"); // K/V row_byte_off for S/dP
    let _ = writeln!(out, "    shl.b32 %r35, %r20, {row_shift};"); // K row_byte_off for dS @ K

    for i in 0..32_u32 {
        let _ = writeln!(out, "    mov.f32 %fdq{i}, {zero_hex};");
    }

    // KV loop range `[%r36, %r37)` (causal + window skipping!)
    let _ = writeln!(out, "    mov.u32 %r36, 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r12, 0;");
    let _ = writeln!(out, "    @%p1 bra L_BDQ_WSK;");
    let _ = writeln!(out, "    sub.u32 %r41, %r12, 1;");
    let _ = writeln!(out, "    setp.gt.u32 %p2, %r8, %r41;");
    let _ = writeln!(out, "    @!%p2 bra L_BDQ_WSK;");
    let _ = writeln!(out, "    sub.u32 %r36, %r8, %r41;");
    let _ = writeln!(out, "    and.b32 %r36, %r36, 0xffffffe0;");
    let _ = writeln!(out, "L_BDQ_WSK:");

    let _ = writeln!(out, "    mov.u32 %r37, %r1;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r11, 0;");
    let _ = writeln!(out, "    @%p1 bra L_BDQ_CLIM;");
    let _ = writeln!(out, "    add.u32 %r41, %r8, {br};");
    let _ = writeln!(out, "    min.u32 %r37, %r37, %r41;");
    let _ = writeln!(out, "L_BDQ_CLIM:");

    let _ = writeln!(out, "    setp.ge.u32 %p1, %r36, %r37;");
    let _ = writeln!(out, "    @%p1 bra L_BDQ_EPILOGUE;");

    if target.supports_cp_async() {
        // Prime overlapped 2-stage K + 1-stage V ring!
        let _ = writeln!(out, "    mov.u32 %r41, 0;"); // stage
        emit_coop_load_half_tile(
            target, "BDQK0", 32, hdim, "%rd1", "%rd8", "%r36", "%r1", "%rd13", out,
        );
        let _ = writeln!(out, "    cp.async.commit_group;");
        emit_coop_load_half_tile(
            target, "BDQV0", 32, hdim, "%rd2", "%rd8", "%r36", "%r1", "%rd14", out,
        );
        let _ = writeln!(out, "    cp.async.commit_group;");
        let _ = writeln!(out, "    cp.async.wait_group 1;");
        let _ = writeln!(out, "    bar.sync 0;");
    }

    // ==================== MAIN KV LOOP (`kv_base += 32`) ====================
    let _ = writeln!(out, "L_BDQ_LOOP:");
    if target.supports_cp_async() {
        let _ = writeln!(out, "    mul.wide.u32 %rd15, %r41, {kv_stage_bytes};");
        let _ = writeln!(out, "    add.u64 %rd15, %rd13, %rd15;"); // &smem_k[stage]
    } else {
        let _ = writeln!(out, "    mov.u64 %rd15, %rd13;");
        emit_coop_load_half_tile(
            target, "BDQK", 32, hdim, "%rd1", "%rd8", "%r36", "%r1", "%rd13", out,
        );
        emit_coop_load_half_tile(
            target, "BDQV", 32, hdim, "%rd2", "%rd8", "%r36", "%r1", "%rd14", out,
        );
        let _ = writeln!(out, "    bar.sync 0;");
    }

    // MMA 1: S [16 x 32] = Q [16 x hdim] @ K[stage]^T [hdim x 32] (overlaps V DMA on sm_80+!)
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fs{i}, {zero_hex};");
    }
    for dt in 0..d_tiles {
        let c0 = dt * 2;
        let _ = writeln!(out, "    add.u32 %r28, %r21, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r22;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r24, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd16, %r28;");
        let _ = writeln!(out, "    add.u64 %rd16, %rd11, %rd16;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd16];"
        );
        let _ = writeln!(out, "    add.u32 %r28, %r27, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r25;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r34, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd17, %r28;");
        let _ = writeln!(out, "    add.u64 %rd17, %rd15, %rd17;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd17];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd17+{half16_bytes}];"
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
    }

    if target.supports_cp_async() {
        // Prefetch K[next] -> smem_k[stage^1] while waiting ONLY for V[cur]!
        let _ = writeln!(out, "    add.u32 %r42, %r36, 32;");
        let _ = writeln!(out, "    xor.b32 %r43, %r41, 1;");
        let _ = writeln!(out, "    setp.lt.u32 %p13, %r42, %r37;");
        let _ = writeln!(out, "    @!%p13 bra L_BDQ_WVL;");
        let _ = writeln!(out, "    mul.wide.u32 %rd16, %r43, {kv_stage_bytes};");
        let _ = writeln!(out, "    add.u64 %rd16, %rd13, %rd16;");
        emit_coop_load_half_tile(
            target, "BDQKN", 32, hdim, "%rd1", "%rd8", "%r42", "%r1", "%rd16", out,
        );
        let _ = writeln!(out, "    cp.async.commit_group;");
        let _ = writeln!(out, "    cp.async.wait_group 1;");
        let _ = writeln!(out, "    bra L_BDQ_VR;");
        let _ = writeln!(out, "L_BDQ_WVL:");
        let _ = writeln!(out, "    cp.async.wait_group 0;");
        let _ = writeln!(out, "L_BDQ_VR:");
        let _ = writeln!(out, "    bar.sync 0;");
    }

    // MMA 2: dP [16 x 32] = dO [16 x hdim] @ V^T [hdim x 32] (overlaps K[next] on sm_80+!)
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fdp{i}, {zero_hex};");
    }
    for dt in 0..d_tiles {
        let c0 = dt * 2;
        let _ = writeln!(out, "    add.u32 %r28, %r21, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r22;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r24, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd16, %r28;");
        let _ = writeln!(out, "    add.u64 %rd16, %rd12, %rd16;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd16];"
        );
        let _ = writeln!(out, "    add.u32 %r28, %r27, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r25;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r34, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd17, %r28;");
        let _ = writeln!(out, "    add.u64 %rd17, %rd14, %rd17;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd17];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd17+{half16_bytes}];"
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

    // Recompute P = exp2(S*scale*log2e - LSE*log2e) with exact mask, then dS = P*(dP - D_row)*scale -> pack `%rds0..7`!
    // Interior fast path: skip per-element mask when (kv+32 <= seq) && (!causal || kv+32 <= warp_q_base) && !window!
    let _ = writeln!(out, "    add.u32 %r28, %r36, 32;");
    let _ = writeln!(out, "    setp.le.u32 %p2, %r28, %r1;");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r11, 0;");
    let _ = writeln!(out, "    setp.le.u32 %p4, %r28, %r44;");
    let _ = writeln!(out, "    or.pred %p3, %p3, %p4;");
    let _ = writeln!(out, "    and.pred %p2, %p2, %p3;");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r12, 0;");
    let _ = writeln!(out, "    and.pred %p2, %p2, %p3;");
    let _ = writeln!(out, "    @!%p2 bra L_BDQ_SLOWM;");

    // Fast unmasked interior tile
    for nt in 0_u32..4 {
        for sub in 0_u32..2 {
            for (lse_f, dr_f, s_reg) in [
                ("%ft3", "%ft5", nt * 4 + sub),
                ("%ft4", "%ft6", nt * 4 + 2 + sub),
            ] {
                let _ = writeln!(out, "    mul.f32 %ft7, %fs{s_reg}, %ft1;");
                let _ = writeln!(out, "    sub.f32 %ft7, %ft7, {lse_f};");
                let _ = writeln!(out, "    ex2.approx.f32 %ft7, %ft7;"); // P
                let _ = writeln!(out, "    sub.f32 %ft8, %fdp{s_reg}, {dr_f};");
                let _ = writeln!(out, "    mul.f32 %ft7, %ft7, %ft8;");
                let _ = writeln!(out, "    mul.f32 %fs{s_reg}, %ft7, %ft0;"); // dS
            }
        }
    }
    let _ = writeln!(out, "    bra L_BDQ_PACKDS;");

    let _ = writeln!(out, "L_BDQ_SLOWM:");
    for nt in 0_u32..4 {
        for sub in 0_u32..2 {
            let col_off = nt * 8 + sub;
            let _ = writeln!(out, "    add.u32 %r29, %r36, %r40;");
            if col_off > 0 {
                let _ = writeln!(out, "    add.u32 %r29, %r29, {col_off};");
            }
            let _ = writeln!(out, "    setp.lt.u32 %p3, %r29, %r1;");
            for (qr_reg, lse_f, dr_f, s_reg) in [
                ("%r38", "%ft3", "%ft5", nt * 4 + sub),
                ("%r39", "%ft4", "%ft6", nt * 4 + 2 + sub),
            ] {
                let _ = writeln!(out, "    setp.lt.u32 %p4, {qr_reg}, %r1;");
                let _ = writeln!(out, "    and.pred %p4, %p4, %p3;");
                let _ = writeln!(out, "    setp.eq.u32 %p5, %r11, 0;");
                let _ = writeln!(out, "    setp.le.u32 %p6, %r29, {qr_reg};");
                let _ = writeln!(out, "    or.pred %p5, %p5, %p6;");
                let _ = writeln!(out, "    and.pred %p4, %p4, %p5;");
                let _ = writeln!(out, "    setp.eq.u32 %p5, %r12, 0;");
                let _ = writeln!(out, "    add.u32 %r30, %r29, %r12;");
                let _ = writeln!(out, "    setp.lt.u32 %p6, {qr_reg}, %r30;");
                let _ = writeln!(out, "    or.pred %p5, %p5, %p6;");
                let _ = writeln!(out, "    and.pred %p4, %p4, %p5;");
                let _ = writeln!(out, "    mul.f32 %ft7, %fs{s_reg}, %ft1;");
                let _ = writeln!(out, "    sub.f32 %ft7, %ft7, {lse_f};");
                let _ = writeln!(out, "    ex2.approx.f32 %ft7, %ft7;");
                let _ = writeln!(out, "    selp.f32 %ft7, %ft7, {zero_hex}, %p4;");
                let _ = writeln!(out, "    sub.f32 %ft8, %fdp{s_reg}, {dr_f};");
                let _ = writeln!(out, "    mul.f32 %ft7, %ft7, %ft8;");
                let _ = writeln!(out, "    mul.f32 %fs{s_reg}, %ft7, %ft0;");
            }
        }
    }

    let _ = writeln!(out, "L_BDQ_PACKDS:");
    for pair in 0_u32..8 {
        emit_pack_half2(
            target,
            &format!("%rds{pair}"),
            &format!("%fs{}", pair * 2),
            &format!("%fs{}", pair * 2 + 1),
            out,
        );
    }

    // MMA 3: dQ [16 x 64(warp_d_slice)] += dS [16 x 32] @ K[stage] [32 x 64]!
    let _ = writeln!(out, "    shl.b32 %r31, %r19, 3;"); // w_d * 8 (0 or 8 in 8-col chunks)
    for local_dt in 0_u32..4 {
        let c0 = local_dt * 2;
        if is_partial_d && local_dt >= 2 {
            // For D=80/96, w_d==1 has cols 64..127 -> local_dt 2..3 (cols 96..127) are >= hdim
            let _ = writeln!(out, "    setp.ne.u32 %p11, %r19, 0;");
            let _ = writeln!(out, "    @%p11 bra L_BDQ_KDT_{local_dt};");
        }
        let _ = writeln!(out, "    add.u32 %r28, %r31, {c0};");
        let _ = writeln!(out, "    add.u32 %r28, %r28, %r21;");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r22;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r35, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd16, %r28;");
        let _ = writeln!(out, "    add.u64 %rd16, %rd15, %rd16;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd16];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd16+{half16_bytes}];"
        );
        for (sub_n, b0a, b1a, b0b, b1b) in [
            (0_u32, "%rb4", "%rb5", "%rb8", "%rb9"),
            (1_u32, "%rb6", "%rb7", "%rb10", "%rb11"),
        ] {
            let ob = (local_dt * 2 + sub_n) * 4;
            let (d0, d1, d2, d3) = (
                format!("%fdq{ob}"),
                format!("%fdq{}", ob + 1),
                format!("%fdq{}", ob + 2),
                format!("%fdq{}", ob + 3),
            );
            emit_mma_k16(
                target, &d0, &d1, &d2, &d3, "%rds0", "%rds1", "%rds2", "%rds3", b0a, b1a, out,
            );
            emit_mma_k16(
                target, &d0, &d1, &d2, &d3, "%rds4", "%rds5", "%rds6", "%rds7", b0b, b1b, out,
            );
        }
        if is_partial_d && local_dt >= 2 {
            let _ = writeln!(out, "L_BDQ_KDT_{local_dt}:");
        }
    }

    if target.supports_cp_async() {
        let _ = writeln!(out, "    @!%p13 bra L_BDQ_EPILOGUE;");
        let _ = writeln!(out, "    bar.sync 0;");
        emit_coop_load_half_tile(
            target, "BDQVN", 32, hdim, "%rd2", "%rd8", "%r42", "%r1", "%rd14", out,
        );
        let _ = writeln!(out, "    cp.async.commit_group;");
        let _ = writeln!(out, "    cp.async.wait_group 1;");
        let _ = writeln!(out, "    bar.sync 0;");
        let _ = writeln!(out, "    mov.u32 %r36, %r42;");
        let _ = writeln!(out, "    mov.u32 %r41, %r43;");
        let _ = writeln!(out, "    bra L_BDQ_LOOP;");
    } else {
        let _ = writeln!(out, "    bar.sync 0;");
        let _ = writeln!(out, "    add.u32 %r36, %r36, 32;");
        let _ = writeln!(out, "    setp.lt.u32 %p1, %r36, %r37;");
        let _ = writeln!(out, "    @%p1 bra L_BDQ_LOOP;");
    }

    // ---- ZERO-ATOMIC DIRECT COALESCED STORE OF dQ_f32 ----
    let _ = writeln!(out, "L_BDQ_EPILOGUE:");
    let _ = writeln!(out, "    shl.b64 %rd18, %rd7, 1;"); // dq_row_stride_f32_B
    let _ = writeln!(out, "    shl.b32 %r28, %r19, 6;"); // w_d * 64
    let _ = writeln!(out, "    add.u32 %r28, %r28, %r40;"); // base_d_col = w_d*64 + t*2
    let _ = writeln!(out, "    mul.wide.u32 %rd19, %r28, 4;");

    for (qr_idx, qr_reg) in [(0_u32, "%r38"), (1_u32, "%r39")] {
        let _ = writeln!(out, "    setp.lt.u32 %p4, {qr_reg}, %r1;");
        let _ = writeln!(out, "    @!%p4 bra L_BDQ_ST_{qr_idx};");
        let _ = writeln!(out, "    cvt.u64.u32 %rd20, {qr_reg};");
        let _ = writeln!(out, "    mul.lo.u64 %rd20, %rd20, %rd18;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd6, %rd20;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd19;");
        for n_col in 0_u32..8 {
            let s0 = n_col * 4 + qr_idx * 2;
            let s1 = s0 + 1;
            let off0 = n_col * 32;
            let off1 = off0 + 4;
            if is_partial_d {
                let _ = writeln!(out, "    add.u32 %r29, %r28, {};", n_col * 8);
                let _ = writeln!(out, "    setp.lt.u32 %p5, %r29, {hdim};");
                let _ = writeln!(out, "    @!%p5 bra L_BDQ_SC_{qr_idx}_{n_col};");
            }
            let _ = writeln!(out, "    st.global.f32 [%rd20+{off0}], %fdq{s0};");
            let _ = writeln!(out, "    st.global.f32 [%rd20+{off1}], %fdq{s1};");
            if is_partial_d {
                let _ = writeln!(out, "L_BDQ_SC_{qr_idx}_{n_col}:");
            }
        }
        let _ = writeln!(out, "L_BDQ_ST_{qr_idx}:");
    }

    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
