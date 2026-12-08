//! Milestone 81 (Iteration 6) — Two-Stage L2-Resident Block-64 (`B_HASH = 64`, `H_BLK <= 64`)
//! Exact-1.00× LUT Build + Fused Zero-Atomic `LR-U + MicroHash` Output Kernel
//! (`#![forbid(unsafe_code)]`, `0` stack / `0` spills across `sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a`).
//!
//! Breakthrough vs Iteration 5 (which suffered 16× redundant LUT recomputation across N-splits):
//! 1. **`strata_rt_proc_hash_build_lut_{f32|f16w}` (`1.00×` EXACT compute, `0` redundancy!):**
//!    Computes `L[m, g, v] = gamma * dot(theta[v], X[m, 64*g..+64])` ONCE into the `16 KiB/token`
//!    L2-resident buffer (reusing `z_scratch` BEFORE `kron1_tc` executes -> `0 B` extra VRAM!).
//! 2. **`strata_rt_proc_fused_lru_hash_{f32|f16w}` (SINGLE FUSED ZERO-ATOMIC OUTPUT KERNEL!):**
//!    - Replaces BOTH `memset(Y)` AND separate `lr_u` + `hash` launches with ONE single direct
//!      `st.global.f32` kernel (`0` global atomics!)!
//!    - Loads `16 KiB` `L[m]` from 4 MiB L2 into `16 KiB` SRAM (`3` CTAs/SM!), splits `G = 64`
//!      hash blocks AND `R` low-rank cols across `8` threads/row (`1` `v4.b32` load of `8` FP16s!),
//!      shares a single 3-step warp butterfly shuffle, and writes `Y[m, n]` ONCE!
//!    - Loops `g_tile` automatically for arbitrary `K` (including `K = 16384` in M82 20B brain!).
//! 3. **Atomic-Free Global Backward (`B_HASH = 64`):**
//!    - `strata_rt_proc_hash_bwd_ghash_dx_f32` & `strata_rt_proc_hash_bwd_dtheta_f32`.

use std::fmt::Write;

use strata_opt::{PROC_HASH_C1, PROC_HASH_C2};

pub(crate) fn emit_procedural_hash_kernels(out: &mut String) {
    emit_proc_hash_build_lut(out, false);
    out.push('\n');
    emit_proc_hash_build_lut(out, true);
    out.push('\n');
    emit_proc_hash_build_lut_m4_f16w(out);
    out.push('\n');
    emit_proc_fused_lrv_hash_build_m4_f16w(out);
    out.push('\n');
    emit_proc_fused_lru_hash(out, false);
    out.push('\n');
    emit_proc_fused_lru_hash(out, true);
    out.push('\n');
    emit_proc_fused_lru_hash_m4_f16w(out);
    out.push('\n');
    emit_proc_hash_bwd_ghash_dx_f32(out);
    out.push('\n');
    emit_proc_hash_bwd_dtheta_f32(out);
}

/// Emit vectorized 8-element load of `theta[v, q*8 .. +8]` into `%f4..%f11`.
fn emit_ld_theta8(out: &mut String, base_rd: &str, v_r: &str, q_r: &str, fp16_w: bool) {
    let _ = writeln!(out, "\tshl.b32 %r12, {v_r}, 6;");
    let _ = writeln!(out, "\tshl.b32 %r13, {q_r}, 3;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, %r13;");
    if fp16_w {
        let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r12, 2;");
        let _ = writeln!(out, "\tadd.u64 %rd3, {base_rd}, %rd3;");
        let _ = writeln!(
            out,
            "\tld.global.nc.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd3];"
        );
        let _ = writeln!(out, "\tmov.b32 {{%h0, %h1}}, %rb0;");
        let _ = writeln!(out, "\tmov.b32 {{%h2, %h3}}, %rb1;");
        let _ = writeln!(out, "\tmov.b32 {{%h4, %h5}}, %rb2;");
        let _ = writeln!(out, "\tmov.b32 {{%h6, %h7}}, %rb3;");
        for j in 0..8u32 {
            let _ = writeln!(out, "\tcvt.f32.f16 %f{}, %h{j};", 4 + j);
        }
    } else {
        let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r12, 4;");
        let _ = writeln!(out, "\tadd.u64 %rd3, {base_rd}, %rd3;");
        let _ = writeln!(out, "\tld.global.nc.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd3];");
        let _ = writeln!(
            out,
            "\tld.global.nc.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd3+16];"
        );
    }
}

/// Kernel H-Build (`1.00×` EXACT LUT compute, `0` redundancy):
/// Computes `L[(m * G + b) * H_BLK + v] = gamma * dot(theta[v, 0..64], X[m, 64*b .. +64])`.
///
/// Grid: `(G, M, 1)`, Block: `(64, 1, 1)` (`256 B` SRAM, `~1.5 us` on `K=4096 M=1`!).
fn emit_proc_hash_build_lut(out: &mut String, fp16_w: bool) {
    let suffix = if fp16_w { "f16w" } else { "f32" };
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_proc_hash_build_lut_{suffix}("
    );
    let _ = writeln!(out, "\t.param .u64 p_x,");
    let _ = writeln!(out, "\t.param .u64 p_theta,");
    let _ = writeln!(out, "\t.param .u64 p_lut,");
    let _ = writeln!(out, "\t.param .u32 p_g_blocks,");
    let _ = writeln!(out, "\t.param .u32 p_h_blk,");
    let _ = writeln!(out, "\t.param .f32 p_gamma");
    let _ = writeln!(out, ") .maxntid 64, 1, 1 {{");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_x[64];");
    let _ = writeln!(out, "\t.reg .pred %p<4>;");
    if fp16_w {
        let _ = writeln!(out, "\t.reg .b16 %h<8>;");
        let _ = writeln!(out, "\t.reg .b32 %rb<4>;");
    }
    let _ = writeln!(out, "\t.reg .u32 %r<16>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<6>;");
    let _ = writeln!(out, "\t.reg .f32 %f<18>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_theta];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_lut];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_g_blocks];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_h_blk];");
    let _ = writeln!(out, "\tld.param.f32 %f16, [p_gamma];");

    let _ = writeln!(out, "\tmov.u32 %r2, %tid.x;"); // 0..63 (v & x_lane)
    let _ = writeln!(out, "\tmov.u32 %r3, %ctaid.x;"); // b (0..G-1)
    let _ = writeln!(out, "\tmov.u32 %r4, %ctaid.y;"); // m (0..M-1)
    let _ = writeln!(out, "\tmov.u32 %r5, s_x;");

    // 1. Coalesced 64-float load of X[m, b*64 + tid] into s_x[64]
    let _ = writeln!(out, "\tmad.lo.u32 %r6, %r4, %r0, %r3;"); // m*G + b
    let _ = writeln!(out, "\tshl.b32 %r7, %r6, 6;"); // (m*G + b) * 64
    let _ = writeln!(out, "\tadd.u32 %r7, %r7, %r2;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r7, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd0, %rd3;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd3];");
    let _ = writeln!(out, "\tshl.b32 %r8, %r2, 2;");
    let _ = writeln!(out, "\tadd.u32 %r8, %r5, %r8;");
    let _ = writeln!(out, "\tst.shared.f32 [%r8], %f0;");
    let _ = writeln!(out, "\tbar.sync 0;");

    // 2. Thread v < H_BLK dots theta[v, 0..64] with s_x[0..64], pre-multiplies by gamma!
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r2, %r1;");
    let _ = writeln!(out, "\t@%p0 bra L_HBL_EXIT;");
    let _ = writeln!(out, "\tmov.f32 %f0, 0f00000000;");
    let _ = writeln!(out, "\tmov.u32 %r9, 0;"); // q = 0..8
    let _ = writeln!(out, "L_HBL_Q:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p1, %r9, 8;");
    let _ = writeln!(out, "\t@%p1 bra L_HBL_WR;");
    emit_ld_theta8(out, "%rd1", "%r2", "%r9", fp16_w);
    let _ = writeln!(out, "\tshl.b32 %r10, %r9, 5;"); // q * 32 bytes
    let _ = writeln!(out, "\tadd.u32 %r10, %r5, %r10;");
    let _ = writeln!(
        out,
        "\tld.shared.v4.f32 {{%f12, %f13, %f14, %f15}}, [%r10];"
    );
    let _ = writeln!(out, "\tfma.rn.f32 %f0, %f4, %f12, %f0;");
    let _ = writeln!(out, "\tfma.rn.f32 %f0, %f5, %f13, %f0;");
    let _ = writeln!(out, "\tfma.rn.f32 %f0, %f6, %f14, %f0;");
    let _ = writeln!(out, "\tfma.rn.f32 %f0, %f7, %f15, %f0;");
    let _ = writeln!(
        out,
        "\tld.shared.v4.f32 {{%f12, %f13, %f14, %f15}}, [%r10+16];"
    );
    let _ = writeln!(out, "\tfma.rn.f32 %f0, %f8, %f12, %f0;");
    let _ = writeln!(out, "\tfma.rn.f32 %f0, %f9, %f13, %f0;");
    let _ = writeln!(out, "\tfma.rn.f32 %f0, %f10, %f14, %f0;");
    let _ = writeln!(out, "\tfma.rn.f32 %f0, %f11, %f15, %f0;");
    let _ = writeln!(out, "\tadd.u32 %r9, %r9, 1;");
    let _ = writeln!(out, "\tbra L_HBL_Q;");

    let _ = writeln!(out, "L_HBL_WR:");
    let _ = writeln!(out, "\tmul.f32 %f0, %f0, %f16;");
    let _ = writeln!(out, "\tmad.lo.u32 %r10, %r6, %r1, %r2;"); // (m*G + b)*H_BLK + v
    let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r10, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd2, %rd3;");
    let _ = writeln!(out, "\tst.global.f32 [%rd3], %f0;");

    let _ = writeln!(out, "L_HBL_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

/// Kernel Fused-LRU-Hash (Iteration 6 — ZERO ATOMICS, ZERO `memset(Y)`!):
/// Computes `Y[m, n] = (H[m] · U[n]) + sum_{b=0}^{G-1} s(n,b) * L[m, b, v(n,b)]` in ONE kernel
/// using `16 KiB` SRAM `s_lut[4096]` (`3` CTAs/SM!) and direct `st.global.f32`!
///
/// Geometry: `64` rows `n` per CTA = `32` 8-thread groups × `2` rows/group (`Block = (256, 1, 1)`).
/// `Grid = (N.div_ceil(64), M, 1)` -> `64` CTAs on `4096 × 4096 M=1`, saturating all 40 SMs!
fn emit_proc_fused_lru_hash(out: &mut String, fp16_w: bool) {
    let suffix = if fp16_w { "f16w" } else { "f32" };
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_proc_fused_lru_hash_{suffix}("
    );
    let _ = writeln!(out, "\t.param .u64 p_h,");
    let _ = writeln!(out, "\t.param .u64 p_u,");
    let _ = writeln!(out, "\t.param .u64 p_lut,");
    let _ = writeln!(out, "\t.param .u64 p_y,");
    let _ = writeln!(out, "\t.param .u32 p_n,");
    let _ = writeln!(out, "\t.param .u32 p_r,");
    let _ = writeln!(out, "\t.param .u32 p_g_blocks,");
    let _ = writeln!(out, "\t.param .u32 p_h_blk,");
    let _ = writeln!(out, "\t.param .u32 p_do_hash");
    let _ = writeln!(out, ") .maxntid 256, 1, 1 {{");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_lut[4096];"); // 16 KiB SRAM -> 3 CTAs/SM!
    let _ = writeln!(out, "\t.reg .pred %p<7>;");
    if fp16_w {
        let _ = writeln!(out, "\t.reg .b16 %h<8>;");
        let _ = writeln!(out, "\t.reg .b32 %rb<4>;");
    }
    let _ = writeln!(out, "\t.reg .u32 %r<32>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<8>;");
    let _ = writeln!(out, "\t.reg .f32 %f<18>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_h];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_u];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_lut];");
    let _ = writeln!(out, "\tld.param.u64 %rd3, [p_y];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_r];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_g_blocks];");
    let _ = writeln!(out, "\tld.param.u32 %r3, [p_h_blk];");
    let _ = writeln!(out, "\tld.param.u32 %r4, [p_do_hash];");

    let _ = writeln!(out, "\tmov.u32 %r5, %tid.x;"); // 0..255
    let _ = writeln!(out, "\tand.b32 %r6, %r5, 7;"); // tr = 0..7
    let _ = writeln!(out, "\tshr.u32 %r7, %r5, 3;"); // rg = 0..31
    let _ = writeln!(out, "\tmov.u32 %r8, %ctaid.x;");
    let _ = writeln!(out, "\tshl.b32 %r8, %r8, 6;"); // n_base = ctaid.x * 64
    let _ = writeln!(out, "\tadd.u32 %r9, %r8, %r7;"); // n0 = n_base + rg
    let _ = writeln!(out, "\tadd.u32 %r10, %r9, 32;"); // n1 = n_base + 32 + rg
    let _ = writeln!(out, "\tmov.u32 %r11, %ctaid.y;"); // m
    let _ = writeln!(out, "\tmov.u32 %r12, s_lut;");

    let _ = writeln!(out, "\tsetp.lt.u32 %p0, %r9, %r0;"); // n0 < N
    let _ = writeln!(out, "\tsetp.lt.u32 %p1, %r10, %r0;"); // n1 < N
    let _ = writeln!(out, "\tmov.f32 %f0, 0f00000000;"); // acc0 (for n0)
    let _ = writeln!(out, "\tmov.f32 %f1, 0f00000000;"); // acc1 (for n1)

    // =========================================================================
    // PART A: Low-Rank U @ H (128-bit v4.b32 for FP16w when R % 8 == 0, scalar for FP32)
    // =========================================================================
    let _ = writeln!(out, "\tsetp.eq.u32 %p2, %r1, 0;");
    let _ = writeln!(out, "\t@%p2 bra L_FLH_HASH;");
    let _ = writeln!(out, "\tmul.lo.u32 %r13, %r11, %r1;"); // m * R
    if fp16_w {
        // 8 threads/row: tr loads 8 FP16s via ONE ld.global.nc.v4.b32!
        let _ = writeln!(out, "\tshl.b32 %r14, %r6, 3;"); // r = tr * 8; r < R; r += 64
        let _ = writeln!(out, "L_FLH_LR_LOOP:");
        let _ = writeln!(out, "\tsetp.ge.u32 %p2, %r14, %r1;");
        let _ = writeln!(out, "\t@%p2 bra L_FLH_HASH;");
        // Load H[m, r .. +8] ONCE from L1 and reuse for BOTH row n0 AND row n1!
        let _ = writeln!(out, "\tadd.u32 %r15, %r13, %r14;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r15, 4;");
        let _ = writeln!(out, "\tadd.u64 %rd4, %rd0, %rd4;");
        let _ = writeln!(
            out,
            "\tld.global.nc.v4.f32 {{%f10, %f11, %f12, %f13}}, [%rd4];"
        );
        let _ = writeln!(
            out,
            "\tld.global.nc.v4.f32 {{%f14, %f15, %f16, %f17}}, [%rd4+16];"
        );
        for (row_idx, row_reg, pred_i) in [(0u32, "%r9", 0u32), (1u32, "%r10", 1u32)] {
            let _ = writeln!(out, "\t@!%p{pred_i} bra L_FLH_LR_SK_{row_idx};");
            let _ = writeln!(out, "\tmad.lo.u32 %r15, {row_reg}, %r1, %r14;");
            let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r15, 2;");
            let _ = writeln!(out, "\tadd.u64 %rd4, %rd1, %rd4;");
            let _ = writeln!(
                out,
                "\tld.global.nc.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd4];"
            );
            let _ = writeln!(out, "\tmov.b32 {{%h0, %h1}}, %rb0;");
            let _ = writeln!(out, "\tmov.b32 {{%h2, %h3}}, %rb1;");
            let _ = writeln!(out, "\tmov.b32 {{%h4, %h5}}, %rb2;");
            let _ = writeln!(out, "\tmov.b32 {{%h6, %h7}}, %rb3;");
            for j in 0..8u32 {
                let _ = writeln!(out, "\tcvt.f32.f16 %f2, %h{j};");
                let _ = writeln!(
                    out,
                    "\tfma.rn.f32 %f{row_idx}, %f2, %f{}, %f{row_idx};",
                    10 + j
                );
            }
            let _ = writeln!(out, "L_FLH_LR_SK_{row_idx}:");
        }
        let _ = writeln!(out, "\tadd.u32 %r14, %r14, 64;");
        let _ = writeln!(out, "\tbra L_FLH_LR_LOOP;");
    } else {
        // Exact FP32 general loop (handles ANY R, e.g. R=4 in gradcheck!)
        let _ = writeln!(out, "\tmov.u32 %r14, %r6;"); // r = tr; r < R; r += 8
        let _ = writeln!(out, "L_FLH_LRF:");
        let _ = writeln!(out, "\tsetp.ge.u32 %p2, %r14, %r1;");
        let _ = writeln!(out, "\t@%p2 bra L_FLH_HASH;");
        let _ = writeln!(out, "\tadd.u32 %r15, %r13, %r14;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r15, 4;");
        let _ = writeln!(out, "\tadd.u64 %rd4, %rd0, %rd4;");
        let _ = writeln!(out, "\tld.global.nc.f32 %f2, [%rd4];");
        for (row_idx, row_reg, pred_i) in [(0u32, "%r9", 0u32), (1u32, "%r10", 1u32)] {
            let _ = writeln!(out, "\t@!%p{pred_i} bra L_FLH_LRF_SK_{row_idx};");
            let _ = writeln!(out, "\tmad.lo.u32 %r15, {row_reg}, %r1, %r14;");
            let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r15, 4;");
            let _ = writeln!(out, "\tadd.u64 %rd4, %rd1, %rd4;");
            let _ = writeln!(out, "\tld.global.nc.f32 %f3, [%rd4];");
            let _ = writeln!(out, "\tfma.rn.f32 %f{row_idx}, %f2, %f3, %f{row_idx};");
            let _ = writeln!(out, "L_FLH_LRF_SK_{row_idx}:");
        }
        let _ = writeln!(out, "\tadd.u32 %r14, %r14, 8;");
        let _ = writeln!(out, "\tbra L_FLH_LRF;");
    }

    // =========================================================================
    // PART B: L2 -> 16 KiB SRAM Micro-Hash Gather (8 blocks/thread on K=4096!)
    // =========================================================================
    let _ = writeln!(out, "L_FLH_HASH:");
    let _ = writeln!(out, "\tsetp.eq.u32 %p2, %r4, 0;");
    let _ = writeln!(out, "\t@%p2 bra L_FLH_RED;");

    // g_tile_max = 4096 / H_BLK (64 when H_BLK=64 -> 1 single iteration for K<=4096!)
    let _ = writeln!(out, "\tmov.u32 %r13, 4096;");
    let _ = writeln!(out, "\tdiv.u32 %r13, %r13, %r3;"); // g_tile_max
    let _ = writeln!(out, "\tsub.u32 %r14, %r3, 1;"); // h_blk_mask
    let _ = writeln!(out, "\tmul.lo.u32 %r15, %r9, {PROC_HASH_C1};"); // hn0
    let _ = writeln!(out, "\tmul.lo.u32 %r16, %r10, {PROC_HASH_C1};"); // hn1
    let _ = writeln!(out, "\tmul.lo.u32 %r17, %r11, %r2;"); // m * G
    let _ = writeln!(out, "\tmul.lo.u32 %r17, %r17, %r3;"); // lut_m_base = m * G * H_BLK
    let _ = writeln!(out, "\tshl.b32 %r18, %r3, 2;"); // h_blk * 4 bytes (row stride in s_lut)

    let _ = writeln!(out, "\tmov.u32 %r19, 0;"); // g_tile = 0..G step g_tile_max
    let _ = writeln!(out, "L_FLH_GT:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p2, %r19, %r2;");
    let _ = writeln!(out, "\t@%p2 bra L_FLH_RED;");
    let _ = writeln!(out, "\tsub.u32 %r20, %r2, %r19;");
    let _ = writeln!(out, "\tmin.u32 %r20, %r20, %r13;"); // g_cnt
    let _ = writeln!(out, "\tmul.lo.u32 %r21, %r20, %r3;"); // lut_elems (<= 4096)
    let _ = writeln!(out, "\tmad.lo.u32 %r22, %r19, %r3, %r17;"); // lut_g_base

    // Cooperative 128-bit v4.f32 load L[m, g_tile..] from 4 MiB L2 into 16 KiB SRAM!
    // (When lut_elems % 4 == 0, uses v4.f32; note H_BLK >= 1 & for H_BLK*g_cnt < 4 fall back scalar)
    let _ = writeln!(out, "\tshl.b32 %r23, %r5, 2;"); // idx = tid * 4; idx + 3 < lut_elems; idx += 1024
    let _ = writeln!(out, "L_FLH_LD4:");
    let _ = writeln!(out, "\tadd.u32 %r24, %r23, 3;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p3, %r24, %r21;");
    let _ = writeln!(out, "\t@%p3 bra L_FLH_LD1;");
    let _ = writeln!(out, "\tadd.u32 %r25, %r22, %r23;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r25, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd2, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.v4.f32 {{%f2, %f3, %f4, %f5}}, [%rd4];");
    let _ = writeln!(out, "\tshl.b32 %r26, %r23, 2;");
    let _ = writeln!(out, "\tadd.u32 %r26, %r12, %r26;");
    let _ = writeln!(out, "\tst.shared.v4.f32 [%r26], {{%f2, %f3, %f4, %f5}};");
    let _ = writeln!(out, "\tadd.u32 %r23, %r23, 1024;");
    let _ = writeln!(out, "\tbra L_FLH_LD4;");
    // Tail scalar load for tiny tests where lut_elems < 4 (e.g. G=1, H_BLK=2!)
    let _ = writeln!(out, "L_FLH_LD1:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p3, %r5, %r21;");
    let _ = writeln!(out, "\t@%p3 bra L_FLH_LD_DONE;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r21, 4;");
    let _ = writeln!(out, "\t@%p4 bra L_FLH_LD_DONE;");
    let _ = writeln!(out, "\tadd.u32 %r25, %r22, %r5;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r25, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd2, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f2, [%rd4];");
    let _ = writeln!(out, "\tshl.b32 %r26, %r5, 2;");
    let _ = writeln!(out, "\tadd.u32 %r26, %r12, %r26;");
    let _ = writeln!(out, "\tst.shared.f32 [%r26], %f2;");
    let _ = writeln!(out, "L_FLH_LD_DONE:");
    let _ = writeln!(out, "\tbar.sync 0;");

    // 8 threads/row cooperatively gather bl = tr; bl < g_cnt; bl += 8 (ONLY 8 iters on K=4096!)
    let _ = writeln!(out, "\tmov.u32 %r23, %r6;"); // bl = tr
    let _ = writeln!(out, "\tadd.u32 %r24, %r19, %r6;"); // g_cur = g_tile + tr
    let _ = writeln!(out, "\tmul.lo.u32 %r25, %r24, {PROC_HASH_C2};"); // hk
    let step8_c2: u32 = PROC_HASH_C2.wrapping_mul(8);
    let _ = writeln!(out, "\tshl.b32 %r26, %r18, 3;"); // 8 * h_blk * 4 bytes
    let _ = writeln!(out, "\tmad.lo.u32 %r27, %r6, %r18, %r12;"); // &s_lut[tr][0]

    let _ = writeln!(out, "L_FLH_GL:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p3, %r23, %r20;");
    let _ = writeln!(out, "\t@%p3 bra L_FLH_GT_NEXT;");

    // Row n0
    let _ = writeln!(out, "\t@!%p0 bra L_FLH_GR1;");
    let _ = writeln!(out, "\txor.b32 %r28, %r15, %r25;");
    let _ = writeln!(out, "\tshr.u32 %r29, %r28, 16;");
    let _ = writeln!(out, "\txor.b32 %r29, %r28, %r29;");
    let _ = writeln!(out, "\tand.b32 %r29, %r29, %r14;");
    let _ = writeln!(out, "\tshl.b32 %r29, %r29, 2;");
    let _ = writeln!(out, "\tadd.u32 %r29, %r27, %r29;");
    let _ = writeln!(out, "\tld.shared.f32 %f2, [%r29];");
    let _ = writeln!(out, "\tand.b32 %r30, %r28, 2147483648;");
    let _ = writeln!(out, "\tmov.b32 %r31, %f2;");
    let _ = writeln!(out, "\txor.b32 %r31, %r31, %r30;");
    let _ = writeln!(out, "\tmov.b32 %f2, %r31;");
    let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f2;");

    // Row n1 (reuses exact same hk %r25 and s_lut ptr %r27!)
    let _ = writeln!(out, "L_FLH_GR1:");
    let _ = writeln!(out, "\t@!%p1 bra L_FLH_GL_NEXT;");
    let _ = writeln!(out, "\txor.b32 %r28, %r16, %r25;");
    let _ = writeln!(out, "\tshr.u32 %r29, %r28, 16;");
    let _ = writeln!(out, "\txor.b32 %r29, %r28, %r29;");
    let _ = writeln!(out, "\tand.b32 %r29, %r29, %r14;");
    let _ = writeln!(out, "\tshl.b32 %r29, %r29, 2;");
    let _ = writeln!(out, "\tadd.u32 %r29, %r27, %r29;");
    let _ = writeln!(out, "\tld.shared.f32 %f2, [%r29];");
    let _ = writeln!(out, "\tand.b32 %r30, %r28, 2147483648;");
    let _ = writeln!(out, "\tmov.b32 %r31, %f2;");
    let _ = writeln!(out, "\txor.b32 %r31, %r31, %r30;");
    let _ = writeln!(out, "\tmov.b32 %f2, %r31;");
    let _ = writeln!(out, "\tadd.f32 %f1, %f1, %f2;");

    let _ = writeln!(out, "L_FLH_GL_NEXT:");
    let _ = writeln!(out, "\tadd.u32 %r25, %r25, {step8_c2};");
    let _ = writeln!(out, "\tadd.u32 %r27, %r27, %r26;");
    let _ = writeln!(out, "\tadd.u32 %r23, %r23, 8;");
    let _ = writeln!(out, "\tbra L_FLH_GL;");

    let _ = writeln!(out, "L_FLH_GT_NEXT:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r19, %r19, %r13;");
    let _ = writeln!(out, "\tbra L_FLH_GT;");

    // =========================================================================
    // PART C: Shared 3-Step Warp Butterfly Shuffle & DIRECT st.global.f32 (0 ATOMICS!)
    // =========================================================================
    let _ = writeln!(out, "L_FLH_RED:");
    for off in [4u32, 2, 1] {
        let _ = writeln!(out, "\tshfl.sync.bfly.b32 %f2, %f0, {off}, 31, 0xffffffff;");
        let _ = writeln!(out, "\tadd.f32 %f0, %f0, %f2;");
        let _ = writeln!(out, "\tshfl.sync.bfly.b32 %f3, %f1, {off}, 31, 0xffffffff;");
        let _ = writeln!(out, "\tadd.f32 %f1, %f1, %f3;");
    }
    let _ = writeln!(out, "\tsetp.ne.u32 %p2, %r6, 0;");
    let _ = writeln!(out, "\t@%p2 bra L_FLH_EXIT;");
    let _ = writeln!(out, "\tmul.lo.u32 %r13, %r11, %r0;"); // m * N
    let _ = writeln!(out, "\t@!%p0 bra L_FLH_W1;");
    let _ = writeln!(out, "\tadd.u32 %r14, %r13, %r9;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r14, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd3, %rd4;");
    let _ = writeln!(out, "\tst.global.f32 [%rd4], %f0;");
    let _ = writeln!(out, "L_FLH_W1:");
    let _ = writeln!(out, "\t@!%p1 bra L_FLH_EXIT;");
    let _ = writeln!(out, "\tadd.u32 %r14, %r13, %r10;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r14, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd3, %rd4;");
    let _ = writeln!(out, "\tst.global.f32 [%rd4], %f1;");

    let _ = writeln!(out, "L_FLH_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

/// Kernel H-Build-M4 (Iteration 7 — `M_SUB = 4` token reuse of `theta`, packed FP16 `v2.b32` LUT!):
/// Computes `L_f16[m_tile, b, v, 0..4]` ONCE for 4 tokens simultaneously, cutting `theta` reads `4×`
/// and packing all 4 tokens into a single 8-byte `v2.b32` entry (`32 KiB` per 4 tokens -> 100% L2!).
/// Grid: `(G, M.div_ceil(4), 1)`, Block: `(64, 1, 1)`.
fn emit_proc_hash_build_lut_m4_f16w(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_proc_hash_build_lut_m4_f16w("
    );
    let _ = writeln!(out, "\t.param .u64 p_x,");
    let _ = writeln!(out, "\t.param .u64 p_theta,");
    let _ = writeln!(out, "\t.param .u64 p_lut_f16,");
    let _ = writeln!(out, "\t.param .u32 p_m,");
    let _ = writeln!(out, "\t.param .u32 p_g_blocks,");
    let _ = writeln!(out, "\t.param .u32 p_h_blk,");
    let _ = writeln!(out, "\t.param .f32 p_gamma");
    let _ = writeln!(out, ") .maxntid 64, 1, 1 {{");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_x[256];"); // 4 tokens * 64 floats = 1 KiB
    let _ = writeln!(out, "\t.reg .pred %p<6>;");
    let _ = writeln!(out, "\t.reg .b16 %h<8>;");
    let _ = writeln!(out, "\t.reg .b32 %rb<4>;");
    let _ = writeln!(out, "\t.reg .u32 %r<18>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<6>;");
    let _ = writeln!(out, "\t.reg .f32 %f<18>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_theta];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_lut_f16];");
    let _ = writeln!(out, "\tld.param.u32 %r15, [p_m];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_g_blocks];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_h_blk];");
    let _ = writeln!(out, "\tld.param.f32 %f16, [p_gamma];");

    let _ = writeln!(out, "\tmov.u32 %r2, %tid.x;"); // 0..63
    let _ = writeln!(out, "\tmov.u32 %r3, %ctaid.x;"); // b
    let _ = writeln!(out, "\tmov.u32 %r4, %ctaid.y;"); // m_tile
    let _ = writeln!(out, "\tshl.b32 %r16, %r4, 2;"); // m_base = m_tile * 4
    let _ = writeln!(out, "\tmov.u32 %r5, s_x;");

    // 1. Coalesced load of X[m_base + ms, 64*b + tid] for ms = 0..3 into s_x[ms][tid]
    for ms in 0..4u32 {
        let _ = writeln!(out, "\tadd.u32 %r6, %r16, {ms};");
        let _ = writeln!(out, "\tsetp.lt.u32 %p{ms}, %r6, %r15;");
        let _ = writeln!(out, "\tmov.f32 %f0, 0f00000000;");
        let _ = writeln!(out, "\t@!%p{ms} bra L_HBL4_SX_{ms};");
        let _ = writeln!(out, "\tmad.lo.u32 %r7, %r6, %r0, %r3;");
        let _ = writeln!(out, "\tshl.b32 %r7, %r7, 6;");
        let _ = writeln!(out, "\tadd.u32 %r7, %r7, %r2;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r7, 4;");
        let _ = writeln!(out, "\tadd.u64 %rd3, %rd0, %rd3;");
        let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd3];");
        let _ = writeln!(out, "L_HBL4_SX_{ms}:");
        let s_off = ms * 256;
        let _ = writeln!(out, "\tshl.b32 %r8, %r2, 2;");
        let _ = writeln!(out, "\tadd.u32 %r8, %r5, %r8;");
        let _ = writeln!(out, "\tst.shared.f32 [%r8+{s_off}], %f0;");
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    // 2. Thread v < H_BLK loads theta[v, 0..64] ONCE and dots against all active m0..m3!
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r2, %r1;");
    let _ = writeln!(out, "\t@%p4 bra L_HBL4_EXIT;");
    for ms in 0..4u32 {
        let _ = writeln!(out, "\tmov.f32 %f{ms}, 0f00000000;");
    }
    let _ = writeln!(out, "\tmov.u32 %r9, 0;"); // q = 0..8
    let _ = writeln!(out, "L_HBL4_Q:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p5, %r9, 8;");
    let _ = writeln!(out, "\t@%p5 bra L_HBL4_WR;");
    emit_ld_theta8(out, "%rd1", "%r2", "%r9", true);
    let _ = writeln!(out, "\tshl.b32 %r10, %r9, 5;"); // q * 32 bytes
    let _ = writeln!(out, "\tadd.u32 %r10, %r5, %r10;");
    for ms in 0..4u32 {
        if ms > 0 {
            let _ = writeln!(out, "\t@!%p{ms} bra L_HBL4_QN;");
        }
        let b0 = ms * 256;
        let b1 = b0 + 16;
        let _ = writeln!(
            out,
            "\tld.shared.v4.f32 {{%f12, %f13, %f14, %f15}}, [%r10+{b0}];"
        );
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f4, %f12, %f{ms};");
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f5, %f13, %f{ms};");
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f6, %f14, %f{ms};");
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f7, %f15, %f{ms};");
        let _ = writeln!(
            out,
            "\tld.shared.v4.f32 {{%f12, %f13, %f14, %f15}}, [%r10+{b1}];"
        );
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f8, %f12, %f{ms};");
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f9, %f13, %f{ms};");
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f10, %f14, %f{ms};");
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f11, %f15, %f{ms};");
    }
    let _ = writeln!(out, "L_HBL4_QN:");
    let _ = writeln!(out, "\tadd.u32 %r9, %r9, 1;");
    let _ = writeln!(out, "\tbra L_HBL4_Q;");

    // 3. Scale by gamma, pack 4 FP16s into v2.b32 (8 bytes), coalesced store!
    let _ = writeln!(out, "L_HBL4_WR:");
    for ms in 0..4u32 {
        let _ = writeln!(out, "\tmul.f32 %f{ms}, %f{ms}, %f16;");
        let _ = writeln!(out, "\tcvt.rn.f16.f32 %h{ms}, %f{ms};");
    }
    let _ = writeln!(out, "\tmov.b32 %rb0, {{%h0, %h1}};");
    let _ = writeln!(out, "\tmov.b32 %rb1, {{%h2, %h3}};");
    let _ = writeln!(out, "\tmad.lo.u32 %r10, %r4, %r0, %r3;"); // m_tile * G + b
    let _ = writeln!(out, "\tmad.lo.u32 %r10, %r10, %r1, %r2;"); // (m_tile * G + b) * H_BLK + v
    let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r10, 8;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd2, %rd3;");
    let _ = writeln!(out, "\tst.global.v2.b32 [%rd3], {{%rb0, %rb1}};");

    let _ = writeln!(out, "L_HBL4_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

/// Kernel Fused-LRV-HashBuild-M4 (Iteration 8 — 3 launches -> 1 launch! ZERO `memset(H)`, ZERO atomics!):
/// Loads `X[m0..m3, 64*b..+64]` ONCE into `1 KiB` SRAM `s_x[4][64]`, then computes BOTH:
///   1. Coalesced partial `H_part[m_tile, b, ms, r] = sum_{j=0..63} X[m_base+ms, 64*b+j] * V[64*b+j, r]`
///      (reduced inside `fused_lru_hash_m4` into aliased `s_lut[0..256]` with `0` extra SRAM!)
///   2. Packed-FP16 `L_f16[m_tile, b, v, 0..3] = gamma * dot(theta[v], s_x[0..3])`.
///
/// Grid: `(G, M.div_ceil(4), 1)`, Block: `(64, 1, 1)` (`R <= 64`).
fn emit_proc_fused_lrv_hash_build_m4_f16w(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_proc_fused_lrv_hash_build_m4_f16w("
    );
    let _ = writeln!(out, "\t.param .u64 p_x,");
    let _ = writeln!(out, "\t.param .u64 p_v,");
    let _ = writeln!(out, "\t.param .u64 p_theta,");
    let _ = writeln!(out, "\t.param .u64 p_lut_f16,");
    let _ = writeln!(out, "\t.param .u64 p_h_part,");
    let _ = writeln!(out, "\t.param .u32 p_m,");
    let _ = writeln!(out, "\t.param .u32 p_r,");
    let _ = writeln!(out, "\t.param .u32 p_g_blocks,");
    let _ = writeln!(out, "\t.param .u32 p_h_blk,");
    let _ = writeln!(out, "\t.param .f32 p_gamma,");
    let _ = writeln!(out, "\t.param .u32 p_do_hash");
    let _ = writeln!(out, ") .maxntid 64, 1, 1 {{");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_x[256];"); // 1 KiB -> max occupancy!
    let _ = writeln!(out, "\t.reg .pred %p<7>;");
    let _ = writeln!(out, "\t.reg .b16 %h<8>;");
    let _ = writeln!(out, "\t.reg .b32 %rb<4>;");
    let _ = writeln!(out, "\t.reg .u32 %r<22>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<8>;");
    let _ = writeln!(out, "\t.reg .f32 %f<20>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "\tld.param.u64 %rd4, [p_v];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_theta];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_lut_f16];");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_h_part];");
    let _ = writeln!(out, "\tld.param.u32 %r15, [p_m];");
    let _ = writeln!(out, "\tld.param.u32 %r17, [p_r];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_g_blocks];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_h_blk];");
    let _ = writeln!(out, "\tld.param.f32 %f16, [p_gamma];");
    let _ = writeln!(out, "\tld.param.u32 %r18, [p_do_hash];");

    let _ = writeln!(out, "\tmov.u32 %r2, %tid.x;"); // 0..63
    let _ = writeln!(out, "\tmov.u32 %r3, %ctaid.x;"); // b
    let _ = writeln!(out, "\tmov.u32 %r4, %ctaid.y;"); // m_tile
    let _ = writeln!(out, "\tshl.b32 %r16, %r4, 2;"); // m_base
    let _ = writeln!(out, "\tmov.u32 %r5, s_x;");

    // 1. Load X[m_base + ms, 64*b + tid] ONCE into s_x[ms][tid]
    for ms in 0..4u32 {
        let _ = writeln!(out, "\tadd.u32 %r6, %r16, {ms};");
        let _ = writeln!(out, "\tsetp.lt.u32 %p{ms}, %r6, %r15;");
        let _ = writeln!(out, "\tmov.f32 %f0, 0f00000000;");
        let _ = writeln!(out, "\t@!%p{ms} bra L_FLRV_SX_{ms};");
        let _ = writeln!(out, "\tmad.lo.u32 %r7, %r6, %r0, %r3;");
        let _ = writeln!(out, "\tshl.b32 %r7, %r7, 6;");
        let _ = writeln!(out, "\tadd.u32 %r7, %r7, %r2;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r7, 4;");
        let _ = writeln!(out, "\tadd.u64 %rd3, %rd0, %rd3;");
        let _ = writeln!(out, "\tld.global.nc.f32 %f0, [%rd3];");
        let _ = writeln!(out, "L_FLRV_SX_{ms}:");
        let s_off = ms * 256;
        let _ = writeln!(out, "\tshl.b32 %r8, %r2, 2;");
        let _ = writeln!(out, "\tadd.u32 %r8, %r5, %r8;");
        let _ = writeln!(out, "\tst.shared.f32 [%r8+{s_off}], %f0;");
    }
    let _ = writeln!(out, "\tbar.sync 0;");

    // 2. Low-Rank H_part[m_tile, b, ms, r] (100% coalesced across r = 0..R-1, 4x unrolled j!)
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r2, %r17;");
    let _ = writeln!(out, "\t@%p4 bra L_FLRV_HASH;");
    for ms in 0..4u32 {
        let _ = writeln!(out, "\tmov.f32 %f{ms}, 0f00000000;");
    }
    let _ = writeln!(out, "\tshl.b32 %r19, %r3, 6;"); // k_base = 64 * b
    let _ = writeln!(out, "\tmad.lo.u32 %r20, %r19, %r17, %r2;"); // (64*b)*R + r
    let _ = writeln!(out, "\tmul.wide.u32 %rd6, %r20, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd6, %rd4, %rd6;"); // &V[64*b, r]
    let _ = writeln!(out, "\tmul.wide.u32 %rd7, %r17, 2;"); // row_stride = R * 2 bytes
    let _ = writeln!(out, "\tmov.u32 %r9, 0;"); // j = 0..64 step 4
    let _ = writeln!(out, "L_FLRV_VLOOP:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p5, %r9, 64;");
    let _ = writeln!(out, "\t@%p5 bra L_FLRV_VWR;");
    for u in 0..4u32 {
        let _ = writeln!(out, "\tld.global.nc.b16 %h{u}, [%rd6];");
        let _ = writeln!(out, "\tadd.u64 %rd6, %rd6, %rd7;");
        let _ = writeln!(out, "\tcvt.f32.f16 %f{}, %h{u};", 4 + u);
    }
    let _ = writeln!(out, "\tshl.b32 %r10, %r9, 2;");
    let _ = writeln!(out, "\tadd.u32 %r10, %r5, %r10;");
    for ms in 0..4u32 {
        if ms > 0 {
            let _ = writeln!(out, "\t@!%p{ms} bra L_FLRV_VN;");
        }
        let s_off = ms * 256;
        let _ = writeln!(
            out,
            "\tld.shared.v4.f32 {{%f12, %f13, %f14, %f15}}, [%r10+{s_off}];"
        );
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f4, %f12, %f{ms};");
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f5, %f13, %f{ms};");
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f6, %f14, %f{ms};");
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f7, %f15, %f{ms};");
    }
    let _ = writeln!(out, "L_FLRV_VN:");
    let _ = writeln!(out, "\tadd.u32 %r9, %r9, 4;");
    let _ = writeln!(out, "\tbra L_FLRV_VLOOP;");

    // Coalesced direct store of H_part[((m_tile * G + b) * 4 + ms) * R + r] (ZERO atomics!)
    let _ = writeln!(out, "L_FLRV_VWR:");
    let _ = writeln!(out, "\tmad.lo.u32 %r10, %r4, %r0, %r3;"); // m_tile * G + b
    let _ = writeln!(out, "\tshl.b32 %r10, %r10, 2;"); // * 4
    for ms in 0..4u32 {
        if ms > 0 {
            let _ = writeln!(out, "\t@!%p{ms} bra L_FLRV_HASH;");
        }
        let _ = writeln!(out, "\tadd.u32 %r11, %r10, {ms};");
        let _ = writeln!(out, "\tmad.lo.u32 %r11, %r11, %r17, %r2;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r11, 4;");
        let _ = writeln!(out, "\tadd.u64 %rd3, %rd5, %rd3;");
        let _ = writeln!(out, "\tst.global.f32 [%rd3], %f{ms};");
    }

    // 3. Hash LUT build reusing exact same s_x[0..3] in SRAM!
    let _ = writeln!(out, "L_FLRV_HASH:");
    let _ = writeln!(out, "\tsetp.eq.u32 %p4, %r18, 0;");
    let _ = writeln!(out, "\t@%p4 bra L_FLRV_EXIT;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r2, %r1;");
    let _ = writeln!(out, "\t@%p4 bra L_FLRV_EXIT;");
    for ms in 0..4u32 {
        let _ = writeln!(out, "\tmov.f32 %f{ms}, 0f00000000;");
    }
    let _ = writeln!(out, "\tmov.u32 %r9, 0;");
    let _ = writeln!(out, "L_FLRV_Q:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p5, %r9, 8;");
    let _ = writeln!(out, "\t@%p5 bra L_FLRV_HWR;");
    emit_ld_theta8(out, "%rd1", "%r2", "%r9", true);
    let _ = writeln!(out, "\tshl.b32 %r10, %r9, 5;");
    let _ = writeln!(out, "\tadd.u32 %r10, %r5, %r10;");
    for ms in 0..4u32 {
        if ms > 0 {
            let _ = writeln!(out, "\t@!%p{ms} bra L_FLRV_QN;");
        }
        let b0 = ms * 256;
        let b1 = b0 + 16;
        let _ = writeln!(
            out,
            "\tld.shared.v4.f32 {{%f12, %f13, %f14, %f15}}, [%r10+{b0}];"
        );
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f4, %f12, %f{ms};");
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f5, %f13, %f{ms};");
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f6, %f14, %f{ms};");
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f7, %f15, %f{ms};");
        let _ = writeln!(
            out,
            "\tld.shared.v4.f32 {{%f12, %f13, %f14, %f15}}, [%r10+{b1}];"
        );
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f8, %f12, %f{ms};");
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f9, %f13, %f{ms};");
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f10, %f14, %f{ms};");
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f11, %f15, %f{ms};");
    }
    let _ = writeln!(out, "L_FLRV_QN:");
    let _ = writeln!(out, "\tadd.u32 %r9, %r9, 1;");
    let _ = writeln!(out, "\tbra L_FLRV_Q;");

    let _ = writeln!(out, "L_FLRV_HWR:");
    for ms in 0..4u32 {
        let _ = writeln!(out, "\tmul.f32 %f{ms}, %f{ms}, %f16;");
        let _ = writeln!(out, "\tcvt.rn.f16.f32 %h{ms}, %f{ms};");
    }
    let _ = writeln!(out, "\tmov.b32 %rb0, {{%h0, %h1}};");
    let _ = writeln!(out, "\tmov.b32 %rb1, {{%h2, %h3}};");
    let _ = writeln!(out, "\tmad.lo.u32 %r10, %r4, %r0, %r3;");
    let _ = writeln!(out, "\tmad.lo.u32 %r10, %r10, %r1, %r2;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r10, 8;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd2, %rd3;");
    let _ = writeln!(out, "\tst.global.v2.b32 [%rd3], {{%rb0, %rb1}};");

    let _ = writeln!(out, "L_FLRV_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

/// Kernel Fused-LRU-Hash-M4 (Iteration 7 — `M_SUB = 4` token reuse of `U`, hash indices/signs,
/// and 64-bit `ld.shared.v2.b32` packed-FP16 `s_lut` fetch! ZERO atomics, ZERO `memset(Y)`!).
///
/// Grid: `(N.div_ceil(64), M.div_ceil(4), 1)`, Block: `(256, 1, 1)` (`32 KiB` SRAM -> 2 CTAs/SM!).
fn emit_proc_fused_lru_hash_m4_f16w(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_proc_fused_lru_hash_m4_f16w("
    );
    let _ = writeln!(out, "\t.param .u64 p_h,");
    let _ = writeln!(out, "\t.param .u64 p_u,");
    let _ = writeln!(out, "\t.param .u64 p_lut_f16,");
    let _ = writeln!(out, "\t.param .u64 p_y,");
    let _ = writeln!(out, "\t.param .u32 p_m,");
    let _ = writeln!(out, "\t.param .u32 p_n,");
    let _ = writeln!(out, "\t.param .u32 p_r,");
    let _ = writeln!(out, "\t.param .u32 p_g_blocks,");
    let _ = writeln!(out, "\t.param .u32 p_h_blk,");
    let _ = writeln!(out, "\t.param .u32 p_do_hash,");
    let _ = writeln!(out, "\t.param .u32 p_h_part_g");
    let _ = writeln!(out, ") .maxntid 256, 1, 1 {{");
    let _ = writeln!(out, "\t.shared .align 16 .b32 s_lut[8192];"); // 32 KiB: aliased as s_h[4][64] in Part A, L_f16 in Part B!
    let _ = writeln!(out, "\t.reg .pred %p<9>;");
    let _ = writeln!(out, "\t.reg .b16 %h<8>;");
    let _ = writeln!(out, "\t.reg .b32 %rb<4>;");
    let _ = writeln!(out, "\t.reg .u32 %r<36>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<8>;");
    let _ = writeln!(out, "\t.reg .f32 %f<26>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_h];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_u];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_lut_f16];");
    let _ = writeln!(out, "\tld.param.u64 %rd3, [p_y];");
    let _ = writeln!(out, "\tld.param.u32 %r32, [p_m];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_r];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_g_blocks];");
    let _ = writeln!(out, "\tld.param.u32 %r3, [p_h_blk];");
    let _ = writeln!(out, "\tld.param.u32 %r4, [p_do_hash];");
    let _ = writeln!(out, "\tld.param.u32 %r34, [p_h_part_g];");

    let _ = writeln!(out, "\tmov.u32 %r5, %tid.x;"); // 0..255
    let _ = writeln!(out, "\tand.b32 %r6, %r5, 7;"); // tr = 0..7
    let _ = writeln!(out, "\tshr.u32 %r7, %r5, 3;"); // rg = 0..31
    let _ = writeln!(out, "\tmov.u32 %r8, %ctaid.x;");
    let _ = writeln!(out, "\tshl.b32 %r8, %r8, 6;"); // n_base = ctaid.x * 64
    let _ = writeln!(out, "\tadd.u32 %r9, %r8, %r7;"); // n0
    let _ = writeln!(out, "\tadd.u32 %r10, %r9, 32;"); // n1
    let _ = writeln!(out, "\tmov.u32 %r11, %ctaid.y;"); // m_tile
    let _ = writeln!(out, "\tshl.b32 %r33, %r11, 2;"); // m_base = m_tile * 4
    let _ = writeln!(out, "\tmov.u32 %r12, s_lut;");

    let _ = writeln!(out, "\tsetp.lt.u32 %p0, %r9, %r0;"); // n0 < N
    let _ = writeln!(out, "\tsetp.lt.u32 %p1, %r10, %r0;"); // n1 < N
    for ms in 0..4u32 {
        let _ = writeln!(out, "\tadd.u32 %r13, %r33, {ms};");
        let _ = writeln!(out, "\tsetp.lt.u32 %p{}, %r13, %r32;", 2 + ms); // p2..p5: m0..m3 active
    }
    for i in 0..8u32 {
        let _ = writeln!(out, "\tmov.f32 %f{i}, 0f00000000;"); // f0..f3 = acc0[0..3], f4..f7 = acc1[0..3]
    }

    // =========================================================================
    // PART A: Low-Rank U @ H (optionally reduces H_part[m_tile, 0..G, ms, r] into aliased s_lut[0..256]!)
    // =========================================================================
    let _ = writeln!(out, "\tsetp.eq.u32 %p6, %r1, 0;");
    let _ = writeln!(out, "\t@%p6 bra L_FLH4_HASH;");
    let _ = writeln!(out, "\tsetp.gt.u32 %p8, %r34, 0;"); // p8 = reduce H_part into s_h (s_lut[0..256])
    let _ = writeln!(out, "\t@!%p8 bra L_FLH4_LR_START;");
    // 256 threads = 4 ms_red (tid >> 6) × 64 r_red (tid & 63): each reduces G partials in L2!
    let _ = writeln!(out, "\tand.b32 %r13, %r5, 63;"); // r_red
    let _ = writeln!(out, "\tshr.u32 %r14, %r5, 6;"); // ms_red (0..3)
    let _ = writeln!(out, "\tadd.u32 %r15, %r33, %r14;"); // m_cur = m_base + ms_red
    let _ = writeln!(out, "\tsetp.lt.u32 %p6, %r13, %r1;"); // r_red < R
    let _ = writeln!(out, "\tsetp.lt.u32 %p7, %r15, %r32;"); // m_cur < M
    let _ = writeln!(out, "\tand.pred %p6, %p6, %p7;");
    let _ = writeln!(out, "\t@!%p6 bra L_FLH4_HRED_DONE;");
    let _ = writeln!(out, "\tmov.f32 %f24, 0f00000000;");
    let _ = writeln!(out, "\tmul.lo.u32 %r16, %r11, %r34;"); // m_tile * G
    let _ = writeln!(out, "\tshl.b32 %r16, %r16, 2;"); // * 4
    let _ = writeln!(out, "\tadd.u32 %r16, %r16, %r14;"); // + ms_red
    let _ = writeln!(out, "\tmad.lo.u32 %r16, %r16, %r1, %r13;"); // ((m_tile*G)*4 + ms_red)*R + r_red
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r16, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd0, %rd4;");
    let _ = writeln!(out, "\tshl.b32 %r17, %r1, 4;"); // stride_b = 4 * R * 4 bytes
    let _ = writeln!(out, "\tmul.wide.u32 %rd5, %r17, 1;");
    let _ = writeln!(out, "\tmov.u32 %r18, 0;"); // b = 0..G (4x MLP unrolled when b+3 < G!)
    let _ = writeln!(out, "\tshl.b32 %r35, %r17, 2;"); // 4 * stride_b
    let _ = writeln!(out, "\tmul.wide.u32 %rd6, %r35, 1;");
    let _ = writeln!(out, "L_FLH4_HRED_B4:");
    let _ = writeln!(out, "\tadd.u32 %r35, %r18, 3;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p7, %r35, %r34;");
    let _ = writeln!(out, "\t@%p7 bra L_FLH4_HRED_B;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f16, [%rd4];");
    let _ = writeln!(out, "\tadd.u64 %rd7, %rd4, %rd5;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f17, [%rd7];");
    let _ = writeln!(out, "\tadd.u64 %rd7, %rd7, %rd5;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f18, [%rd7];");
    let _ = writeln!(out, "\tadd.u64 %rd7, %rd7, %rd5;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f19, [%rd7];");
    let _ = writeln!(out, "\tadd.f32 %f16, %f16, %f17;");
    let _ = writeln!(out, "\tadd.f32 %f18, %f18, %f19;");
    let _ = writeln!(out, "\tadd.f32 %f16, %f16, %f18;");
    let _ = writeln!(out, "\tadd.f32 %f24, %f24, %f16;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd6;");
    let _ = writeln!(out, "\tadd.u32 %r18, %r18, 4;");
    let _ = writeln!(out, "\tbra L_FLH4_HRED_B4;");
    let _ = writeln!(out, "L_FLH4_HRED_B:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p7, %r18, %r34;");
    let _ = writeln!(out, "\t@%p7 bra L_FLH4_HRED_ST;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f25, [%rd4];");
    let _ = writeln!(out, "\tadd.f32 %f24, %f24, %f25;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd4, %rd5;");
    let _ = writeln!(out, "\tadd.u32 %r18, %r18, 1;");
    let _ = writeln!(out, "\tbra L_FLH4_HRED_B;");
    let _ = writeln!(out, "L_FLH4_HRED_ST:");
    let _ = writeln!(out, "\tshl.b32 %r16, %r5, 2;"); // (ms_red*64 + r_red) * 4 bytes!
    let _ = writeln!(out, "\tadd.u32 %r16, %r12, %r16;");
    let _ = writeln!(out, "\tst.shared.f32 [%r16], %f24;");
    let _ = writeln!(out, "L_FLH4_HRED_DONE:");
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "L_FLH4_LR_START:");
    let _ = writeln!(out, "\tshl.b32 %r14, %r6, 3;"); // r = tr * 8; r < R; r += 64
    let _ = writeln!(out, "L_FLH4_LR_LOOP:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p6, %r14, %r1;");
    let _ = writeln!(out, "\t@%p6 bra L_FLH4_LR_DONE;");

    for (row_idx, row_reg, pred_i) in [(0u32, "%r9", 0u32), (1u32, "%r10", 1u32)] {
        let acc_base = row_idx * 4;
        let _ = writeln!(out, "\t@!%p{pred_i} bra L_FLH4_LR_SK_{row_idx};");
        let _ = writeln!(out, "\tmad.lo.u32 %r15, {row_reg}, %r1, %r14;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r15, 2;");
        let _ = writeln!(out, "\tadd.u64 %rd4, %rd1, %rd4;");
        let _ = writeln!(
            out,
            "\tld.global.nc.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd4];"
        );
        let _ = writeln!(out, "\tmov.b32 {{%h0, %h1}}, %rb0;");
        let _ = writeln!(out, "\tmov.b32 {{%h2, %h3}}, %rb1;");
        let _ = writeln!(out, "\tmov.b32 {{%h4, %h5}}, %rb2;");
        let _ = writeln!(out, "\tmov.b32 {{%h6, %h7}}, %rb3;");
        for j in 0..8u32 {
            let _ = writeln!(out, "\tcvt.f32.f16 %f{}, %h{j};", 8 + j);
        }
        for ms in 0..4u32 {
            if ms > 0 {
                let _ = writeln!(out, "\t@!%p{} bra L_FLH4_LR_SK_{row_idx};", 2 + ms);
            }
            let s_off = ms * 256;
            let _ = writeln!(out, "\t@!%p8 bra L_FLH4_LDHG_{row_idx}_{ms};");
            let _ = writeln!(out, "\tshl.b32 %r15, %r14, 2;");
            let _ = writeln!(out, "\tadd.u32 %r15, %r12, %r15;");
            let _ = writeln!(
                out,
                "\tld.shared.v4.f32 {{%f16, %f17, %f18, %f19}}, [%r15+{s_off}];"
            );
            let _ = writeln!(
                out,
                "\tld.shared.v4.f32 {{%f20, %f21, %f22, %f23}}, [%r15+{}];",
                s_off + 16
            );
            let _ = writeln!(out, "\tbra L_FLH4_FMAH_{row_idx}_{ms};");
            let _ = writeln!(out, "L_FLH4_LDHG_{row_idx}_{ms}:");
            let _ = writeln!(out, "\tadd.u32 %r15, %r33, {ms};");
            let _ = writeln!(out, "\tmad.lo.u32 %r15, %r15, %r1, %r14;");
            let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r15, 4;");
            let _ = writeln!(out, "\tadd.u64 %rd4, %rd0, %rd4;");
            let _ = writeln!(
                out,
                "\tld.global.nc.v4.f32 {{%f16, %f17, %f18, %f19}}, [%rd4];"
            );
            let _ = writeln!(
                out,
                "\tld.global.nc.v4.f32 {{%f20, %f21, %f22, %f23}}, [%rd4+16];"
            );
            let _ = writeln!(out, "L_FLH4_FMAH_{row_idx}_{ms}:");
            for j in 0..8u32 {
                let _ = writeln!(
                    out,
                    "\tfma.rn.f32 %f{}, %f{}, %f{}, %f{};",
                    acc_base + ms,
                    8 + j,
                    16 + j,
                    acc_base + ms
                );
            }
        }
        let _ = writeln!(out, "L_FLH4_LR_SK_{row_idx}:");
    }
    let _ = writeln!(out, "\tadd.u32 %r14, %r14, 64;");
    let _ = writeln!(out, "\tbra L_FLH4_LR_LOOP;");
    let _ = writeln!(out, "L_FLH4_LR_DONE:");
    // Ensure all warps finish reading aliased s_h before Part B overwrites s_lut!
    let _ = writeln!(out, "\tbar.sync 0;");

    // =========================================================================
    // PART B: Packed-FP16 v2.b32 SRAM Micro-Hash Gather (4 tokens in ONE 64-bit LDS!)
    // =========================================================================
    let _ = writeln!(out, "L_FLH4_HASH:");
    let _ = writeln!(out, "\tsetp.eq.u32 %p6, %r4, 0;");
    let _ = writeln!(out, "\t@%p6 bra L_FLH4_RED;");

    let _ = writeln!(out, "\tmov.u32 %r13, 4096;");
    let _ = writeln!(out, "\tdiv.u32 %r13, %r13, %r3;"); // g_tile_max (64 for H_BLK=64)
    let _ = writeln!(out, "\tsub.u32 %r14, %r3, 1;"); // h_blk_mask
    let _ = writeln!(out, "\tmul.lo.u32 %r15, %r9, {PROC_HASH_C1};"); // hn0
    let _ = writeln!(out, "\tmul.lo.u32 %r16, %r10, {PROC_HASH_C1};"); // hn1
    let _ = writeln!(out, "\tmul.lo.u32 %r17, %r11, %r2;"); // m_tile * G
    let _ = writeln!(out, "\tmul.lo.u32 %r17, %r17, %r3;"); // lut_mt_entries = m_tile * G * H_BLK
    let _ = writeln!(out, "\tshl.b32 %r18, %r3, 3;"); // H_BLK * 8 bytes (row stride in s_lut)

    let _ = writeln!(out, "\tmov.u32 %r19, 0;"); // g_tile = 0..G step g_tile_max
    let _ = writeln!(out, "L_FLH4_GT:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p6, %r19, %r2;");
    let _ = writeln!(out, "\t@%p6 bra L_FLH4_RED;");
    let _ = writeln!(out, "\tsub.u32 %r20, %r2, %r19;");
    let _ = writeln!(out, "\tmin.u32 %r20, %r20, %r13;"); // g_cnt
    let _ = writeln!(out, "\tmul.lo.u32 %r21, %r20, %r3;");
    let _ = writeln!(out, "\tshl.b32 %r21, %r21, 1;"); // lut_b32 = g_cnt * H_BLK * 2 (<= 8192)
    let _ = writeln!(out, "\tmad.lo.u32 %r22, %r19, %r3, %r17;");
    let _ = writeln!(out, "\tshl.b32 %r22, %r22, 1;"); // lut_g_b32_base

    // Cooperative 128-bit v4.b32 load of 32 KiB L_f16 from 4 MiB L2 into SRAM!
    let _ = writeln!(out, "\tshl.b32 %r23, %r5, 2;"); // idx = tid * 4; idx + 3 < lut_b32; idx += 1024
    let _ = writeln!(out, "L_FLH4_LD4:");
    let _ = writeln!(out, "\tadd.u32 %r24, %r23, 3;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p7, %r24, %r21;");
    let _ = writeln!(out, "\t@%p7 bra L_FLH4_LD1;");
    let _ = writeln!(out, "\tadd.u32 %r25, %r22, %r23;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r25, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd2, %rd4;");
    let _ = writeln!(
        out,
        "\tld.global.nc.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd4];"
    );
    let _ = writeln!(out, "\tshl.b32 %r26, %r23, 2;");
    let _ = writeln!(out, "\tadd.u32 %r26, %r12, %r26;");
    let _ = writeln!(
        out,
        "\tst.shared.v4.b32 [%r26], {{%rb0, %rb1, %rb2, %rb3}};"
    );
    let _ = writeln!(out, "\tadd.u32 %r23, %r23, 1024;");
    let _ = writeln!(out, "\tbra L_FLH4_LD4;");
    // Tail b32 load if lut_b32 % 4 != 0
    let _ = writeln!(out, "L_FLH4_LD1:");
    let _ = writeln!(out, "\tand.b32 %r24, %r21, 3;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p7, %r5, %r24;");
    let _ = writeln!(out, "\t@%p7 bra L_FLH4_LD_DONE;");
    let _ = writeln!(out, "\tsub.u32 %r23, %r21, %r24;");
    let _ = writeln!(out, "\tadd.u32 %r23, %r23, %r5;");
    let _ = writeln!(out, "\tadd.u32 %r25, %r22, %r23;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r25, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd2, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.b32 %rb0, [%rd4];");
    let _ = writeln!(out, "\tshl.b32 %r26, %r23, 2;");
    let _ = writeln!(out, "\tadd.u32 %r26, %r12, %r26;");
    let _ = writeln!(out, "\tst.shared.b32 [%r26], %rb0;");
    let _ = writeln!(out, "L_FLH4_LD_DONE:");
    let _ = writeln!(out, "\tbar.sync 0;");

    // 8 threads/row gather bl = tr; bl < g_cnt; bl += 8 (ONLY 8 iters on K=4096!)
    let _ = writeln!(out, "\tmov.u32 %r23, %r6;"); // bl = tr
    let _ = writeln!(out, "\tadd.u32 %r24, %r19, %r6;");
    let _ = writeln!(out, "\tmul.lo.u32 %r25, %r24, {PROC_HASH_C2};"); // hk
    let step8_c2: u32 = PROC_HASH_C2.wrapping_mul(8);
    let _ = writeln!(out, "\tshl.b32 %r26, %r18, 3;"); // 8 * H_BLK * 8 bytes
    let _ = writeln!(out, "\tmad.lo.u32 %r27, %r6, %r18, %r12;"); // &s_lut[tr][0]

    let _ = writeln!(out, "L_FLH4_GL:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p7, %r23, %r20;");
    let _ = writeln!(out, "\t@%p7 bra L_FLH4_GT_NEXT;");

    for (row_idx, hn_reg, pred_i) in [(0u32, "%r15", 0u32), (1u32, "%r16", 1u32)] {
        let acc_base = row_idx * 4;
        let _ = writeln!(out, "\t@!%p{pred_i} bra L_FLH4_GR_END_{row_idx};");
        let _ = writeln!(out, "\txor.b32 %r28, {hn_reg}, %r25;");
        let _ = writeln!(out, "\tshr.u32 %r29, %r28, 16;");
        let _ = writeln!(out, "\txor.b32 %r29, %r28, %r29;");
        let _ = writeln!(out, "\tand.b32 %r29, %r29, %r14;");
        let _ = writeln!(out, "\tshl.b32 %r29, %r29, 3;"); // v * 8 bytes
        let _ = writeln!(out, "\tadd.u32 %r29, %r27, %r29;");
        let _ = writeln!(out, "\tld.shared.v2.b32 {{%rb0, %rb1}}, [%r29];");
        // Simultaneous 2× FP16 sign flip via 0x80008000 mask!
        let _ = writeln!(out, "\tand.b32 %r30, %r28, 2147483648;");
        let _ = writeln!(out, "\tshr.u32 %r31, %r30, 16;");
        let _ = writeln!(out, "\tor.b32 %r30, %r30, %r31;");
        let _ = writeln!(out, "\txor.b32 %rb0, %rb0, %r30;");
        let _ = writeln!(out, "\tmov.b32 {{%h0, %h1}}, %rb0;");
        let _ = writeln!(out, "\tcvt.f32.f16 %f24, %h0;");
        let _ = writeln!(out, "\tadd.f32 %f{acc_base}, %f{acc_base}, %f24;");
        let _ = writeln!(out, "\tcvt.f32.f16 %f25, %h1;");
        let _ = writeln!(
            out,
            "\tadd.f32 %f{}, %f{}, %f25;",
            acc_base + 1,
            acc_base + 1
        );
        let _ = writeln!(out, "\t@!%p4 bra L_FLH4_GR_END_{row_idx};");
        let _ = writeln!(out, "\txor.b32 %rb1, %rb1, %r30;");
        let _ = writeln!(out, "\tmov.b32 {{%h2, %h3}}, %rb1;");
        let _ = writeln!(out, "\tcvt.f32.f16 %f24, %h2;");
        let _ = writeln!(
            out,
            "\tadd.f32 %f{}, %f{}, %f24;",
            acc_base + 2,
            acc_base + 2
        );
        let _ = writeln!(out, "\tcvt.f32.f16 %f25, %h3;");
        let _ = writeln!(
            out,
            "\tadd.f32 %f{}, %f{}, %f25;",
            acc_base + 3,
            acc_base + 3
        );
        let _ = writeln!(out, "L_FLH4_GR_END_{row_idx}:");
    }

    let _ = writeln!(out, "\tadd.u32 %r25, %r25, {step8_c2};");
    let _ = writeln!(out, "\tadd.u32 %r27, %r27, %r26;");
    let _ = writeln!(out, "\tadd.u32 %r23, %r23, 8;");
    let _ = writeln!(out, "\tbra L_FLH4_GL;");

    let _ = writeln!(out, "L_FLH4_GT_NEXT:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r19, %r19, %r13;");
    let _ = writeln!(out, "\tbra L_FLH4_GT;");

    // =========================================================================
    // PART C: Warp Butterfly Shuffle & Direct st.global.f32 (0 ATOMICS!)
    // =========================================================================
    let _ = writeln!(out, "L_FLH4_RED:");
    for ms in 0..4u32 {
        if ms > 0 {
            let _ = writeln!(out, "\t@!%p{} bra L_FLH4_WR;", 2 + ms);
        }
        for off in [4u32, 2, 1] {
            let _ = writeln!(
                out,
                "\tshfl.sync.bfly.b32 %f24, %f{ms}, {off}, 31, 0xffffffff;"
            );
            let _ = writeln!(out, "\tadd.f32 %f{ms}, %f{ms}, %f24;");
            let _ = writeln!(
                out,
                "\tshfl.sync.bfly.b32 %f25, %f{}, {off}, 31, 0xffffffff;",
                4 + ms
            );
            let _ = writeln!(out, "\tadd.f32 %f{}, %f{}, %f25;", 4 + ms, 4 + ms);
        }
    }
    let _ = writeln!(out, "L_FLH4_WR:");
    let _ = writeln!(out, "\tsetp.ne.u32 %p6, %r6, 0;");
    let _ = writeln!(out, "\t@%p6 bra L_FLH4_EXIT;");
    for ms in 0..4u32 {
        let _ = writeln!(out, "\t@!%p{} bra L_FLH4_EXIT;", 2 + ms);
        let _ = writeln!(out, "\tadd.u32 %r13, %r33, {ms};");
        let _ = writeln!(out, "\tmul.lo.u32 %r13, %r13, %r0;"); // (m_base + ms) * N
        let _ = writeln!(out, "\t@!%p0 bra L_FLH4_W1_{ms};");
        let _ = writeln!(out, "\tadd.u32 %r14, %r13, %r9;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r14, 4;");
        let _ = writeln!(out, "\tadd.u64 %rd4, %rd3, %rd4;");
        let _ = writeln!(out, "\tst.global.f32 [%rd4], %f{ms};");
        let _ = writeln!(out, "L_FLH4_W1_{ms}:");
        let _ = writeln!(out, "\t@!%p1 bra L_FLH4_WN_{ms};");
        let _ = writeln!(out, "\tadd.u32 %r14, %r13, %r10;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r14, 4;");
        let _ = writeln!(out, "\tadd.u64 %rd4, %rd3, %rd4;");
        let _ = writeln!(out, "\tst.global.f32 [%rd4], %f{};", 4 + ms);
        let _ = writeln!(out, "L_FLH4_WN_{ms}:");
    }

    let _ = writeln!(out, "L_FLH4_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

/// Kernel B1 (Atomic-Free Global Backward, `B_HASH = 64`): computes `G_hash[m, b, v]` + `dX`.
fn emit_proc_hash_bwd_ghash_dx_f32(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_proc_hash_bwd_ghash_dx_f32(");
    let _ = writeln!(out, "\t.param .u64 p_dy,");
    let _ = writeln!(out, "\t.param .u64 p_theta,");
    let _ = writeln!(out, "\t.param .u64 p_dx,");
    let _ = writeln!(out, "\t.param .u64 p_ghash,");
    let _ = writeln!(out, "\t.param .u32 p_n,");
    let _ = writeln!(out, "\t.param .u32 p_g_blocks,");
    let _ = writeln!(out, "\t.param .u32 p_h_blk,");
    let _ = writeln!(out, "\t.param .f32 p_gamma,");
    let _ = writeln!(out, "\t.param .u32 p_need_dx");
    let _ = writeln!(out, ") .maxntid 256, 1, 1 {{");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_gh[64];");
    let _ = writeln!(out, "\t.reg .pred %p<5>;");
    let _ = writeln!(out, "\t.reg .u32 %r<20>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<8>;");
    let _ = writeln!(out, "\t.reg .f32 %f<8>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_dy];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_theta];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_dx];");
    let _ = writeln!(out, "\tld.param.u64 %rd3, [p_ghash];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_g_blocks];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_h_blk];");
    let _ = writeln!(out, "\tld.param.f32 %f6, [p_gamma];");
    let _ = writeln!(out, "\tld.param.u32 %r3, [p_need_dx];");

    let _ = writeln!(out, "\tmov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "\tmov.u32 %r5, %ctaid.x;");
    let _ = writeln!(out, "\tmov.u32 %r6, %ctaid.y;");
    let _ = writeln!(out, "\tmov.u32 %r7, s_gh;");

    let _ = writeln!(out, "\tsetp.lt.u32 %p0, %r4, 64;");
    let _ = writeln!(out, "\t@!%p0 bra L_BGH_Z_DONE;");
    let _ = writeln!(out, "\tshl.b32 %r8, %r4, 2;");
    let _ = writeln!(out, "\tadd.u32 %r8, %r7, %r8;");
    let _ = writeln!(out, "\tmov.f32 %f0, 0f00000000;");
    let _ = writeln!(out, "\tst.shared.f32 [%r8], %f0;");
    let _ = writeln!(out, "L_BGH_Z_DONE:");
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "\tmul.lo.u32 %r9, %r5, {PROC_HASH_C2};");
    let _ = writeln!(out, "\tsub.u32 %r10, %r2, 1;");
    let _ = writeln!(out, "\tmul.lo.u32 %r11, %r6, %r0;");
    let _ = writeln!(out, "\tmov.u32 %r12, %r4;");
    let _ = writeln!(out, "L_BGH_N:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r12, %r0;");
    let _ = writeln!(out, "\t@%p0 bra L_BGH_N_DONE;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r11, %r12;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r13, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd0, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f1, [%rd4];");
    let _ = writeln!(out, "\tmul.f32 %f1, %f1, %f6;");
    let _ = writeln!(out, "\tmul.lo.u32 %r14, %r12, {PROC_HASH_C1};");
    let _ = writeln!(out, "\txor.b32 %r14, %r14, %r9;");
    let _ = writeln!(out, "\tshr.u32 %r15, %r14, 16;");
    let _ = writeln!(out, "\txor.b32 %r15, %r14, %r15;");
    let _ = writeln!(out, "\tand.b32 %r15, %r15, %r10;");
    let _ = writeln!(out, "\tand.b32 %r16, %r14, 2147483648;");
    let _ = writeln!(out, "\tmov.b32 %r17, %f1;");
    let _ = writeln!(out, "\txor.b32 %r17, %r17, %r16;");
    let _ = writeln!(out, "\tmov.b32 %f1, %r17;");
    let _ = writeln!(out, "\tshl.b32 %r15, %r15, 2;");
    let _ = writeln!(out, "\tadd.u32 %r15, %r7, %r15;");
    let _ = writeln!(out, "\tred.shared.add.f32 [%r15], %f1;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, 256;");
    let _ = writeln!(out, "\tbra L_BGH_N;");
    let _ = writeln!(out, "L_BGH_N_DONE:");
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "\tsetp.lt.u32 %p0, %r4, %r2;");
    let _ = writeln!(out, "\t@!%p0 bra L_BGH_DX;");
    let _ = writeln!(out, "\tshl.b32 %r8, %r4, 2;");
    let _ = writeln!(out, "\tadd.u32 %r8, %r7, %r8;");
    let _ = writeln!(out, "\tld.shared.f32 %f1, [%r8];");
    let _ = writeln!(out, "\tmad.lo.u32 %r12, %r6, %r1, %r5;");
    let _ = writeln!(out, "\tmad.lo.u32 %r12, %r12, %r2, %r4;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r12, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd3, %rd4;");
    let _ = writeln!(out, "\tst.global.f32 [%rd4], %f1;");

    let _ = writeln!(out, "L_BGH_DX:");
    let _ = writeln!(out, "\tsetp.eq.u32 %p0, %r3, 0;");
    let _ = writeln!(out, "\t@%p0 bra L_BGH_EXIT;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p1, %r4, 64;");
    let _ = writeln!(out, "\t@%p1 bra L_BGH_EXIT;");
    let _ = writeln!(out, "\tmov.f32 %f2, 0f00000000;");
    let _ = writeln!(out, "\tmov.u32 %r12, 0;");
    let _ = writeln!(out, "L_BGH_V:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p2, %r12, %r2;");
    let _ = writeln!(out, "\t@%p2 bra L_BGH_DX_WR;");
    let _ = writeln!(out, "\tshl.b32 %r13, %r12, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r7, %r13;");
    let _ = writeln!(out, "\tld.shared.f32 %f3, [%r13];");
    let _ = writeln!(out, "\tshl.b32 %r14, %r12, 6;");
    let _ = writeln!(out, "\tadd.u32 %r14, %r14, %r4;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r14, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd1, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f4, [%rd4];");
    let _ = writeln!(out, "\tfma.rn.f32 %f2, %f3, %f4, %f2;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, 1;");
    let _ = writeln!(out, "\tbra L_BGH_V;");
    let _ = writeln!(out, "L_BGH_DX_WR:");
    let _ = writeln!(out, "\tmad.lo.u32 %r12, %r6, %r1, %r5;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r12, 6;");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, %r4;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r12, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd2, %rd4;");
    let _ = writeln!(out, "\tld.global.f32 %f5, [%rd4];");
    let _ = writeln!(out, "\tadd.f32 %f5, %f5, %f2;");
    let _ = writeln!(out, "\tst.global.f32 [%rd4], %f5;");

    let _ = writeln!(out, "L_BGH_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

/// Kernel B2 (Atomic-Free Global Backward, `B_HASH = 64`): `dTheta[v, j] = sum_{mb} G_hash[mb, v] * X[mb, j]`.
fn emit_proc_hash_bwd_dtheta_f32(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_proc_hash_bwd_dtheta_f32(");
    let _ = writeln!(out, "\t.param .u64 p_x,");
    let _ = writeln!(out, "\t.param .u64 p_ghash,");
    let _ = writeln!(out, "\t.param .u64 p_dtheta,");
    let _ = writeln!(out, "\t.param .u32 p_total_mg,");
    let _ = writeln!(out, "\t.param .u32 p_h_blk");
    let _ = writeln!(out, ") .maxntid 256, 1, 1 {{");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_acc[256];");
    let _ = writeln!(out, "\t.reg .pred %p<4>;");
    let _ = writeln!(out, "\t.reg .u32 %r<16>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<6>;");
    let _ = writeln!(out, "\t.reg .f32 %f<6>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_ghash];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_dtheta];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_total_mg];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_h_blk];");

    let _ = writeln!(out, "\tmov.u32 %r2, %tid.x;");
    let _ = writeln!(out, "\tand.b32 %r3, %r2, 63;");
    let _ = writeln!(out, "\tshr.u32 %r4, %r2, 6;");
    let _ = writeln!(out, "\tmov.u32 %r5, %ctaid.x;");
    let _ = writeln!(out, "\tmov.u32 %r6, s_acc;");

    let _ = writeln!(out, "\tmov.f32 %f0, 0f00000000;");
    let _ = writeln!(out, "\tmov.u32 %r7, %r4;");
    let _ = writeln!(out, "L_BDT_LOOP:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r7, %r0;");
    let _ = writeln!(out, "\t@%p0 bra L_BDT_RED;");
    let _ = writeln!(out, "\tmad.lo.u32 %r8, %r7, %r1, %r5;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r8, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd1, %rd3;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f1, [%rd3];");
    let _ = writeln!(out, "\tshl.b32 %r9, %r7, 6;");
    let _ = writeln!(out, "\tadd.u32 %r9, %r9, %r3;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r9, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd4, %rd0, %rd4;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f2, [%rd4];");
    let _ = writeln!(out, "\tfma.rn.f32 %f0, %f1, %f2, %f0;");
    let _ = writeln!(out, "\tadd.u32 %r7, %r7, 4;");
    let _ = writeln!(out, "\tbra L_BDT_LOOP;");

    let _ = writeln!(out, "L_BDT_RED:");
    let _ = writeln!(out, "\tshl.b32 %r8, %r2, 2;");
    let _ = writeln!(out, "\tadd.u32 %r8, %r6, %r8;");
    let _ = writeln!(out, "\tst.shared.f32 [%r8], %f0;");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r2, 64;");
    let _ = writeln!(out, "\t@%p0 bra L_BDT_EXIT;");
    let _ = writeln!(out, "\tmov.f32 %f3, 0f00000000;");
    for w in 0..4u32 {
        let off = w * 256;
        let _ = writeln!(out, "\tld.shared.f32 %f4, [%r8+{off}];");
        let _ = writeln!(out, "\tadd.f32 %f3, %f3, %f4;");
    }
    let _ = writeln!(out, "\tshl.b32 %r8, %r5, 6;");
    let _ = writeln!(out, "\tadd.u32 %r8, %r8, %r2;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r8, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd2, %rd3;");
    let _ = writeln!(out, "\tst.global.f32 [%rd3], %f3;");

    let _ = writeln!(out, "L_BDT_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}
