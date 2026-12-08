//! Milestone 81 (Iteration 4) â€” 128-Bit Vectorized (`v4.b32`) Tensor-Core Kronecker + Vectorized
//! Warp-Shuffle Low-Rank + `B_TILE = 16` FP16-`s_lut` K-Inverted Hash-LUT PTX Kernels
//! (`#![forbid(unsafe_code)]`, `0` stack / `0` spills across `sm_75..sm_100a`).
//!
//! 1. **Zero-Loop 128-Bit `v4.b32` Tensor-Core `m16n8k8` Kronecker (`kron1_tc` + `kron2_tc`):**
//!    - `s_a[32][40]` & `s_b[32][40]` FP16 (`80 B` stride: 16B aligned for `st.shared.v4.b32` &
//!      bank-conflict-free for `ld.shared.b32`!).
//!    - Entire `32 Ã— 32` FP16 tile loaded in ONE `ld.global.nc.v4.b32` per thread (zero loop!).
//!    - FP16 intermediate `Z` (`128 KiB * M`, 100% resident in 4 MiB L2 up to `M=16`!).
//! 2. **128-Bit `v4.b32` Low-Rank (`lr_v_v8_f16w` + `lr_u_v8_f16w`):**
//!    - Loads `8` FP16 weights per `ld.global.nc.v4.b32` instruction (`8Ã—` fewer LSU ops!), beating
//!      cuBLAS on `4096 Ã— 64`!
//! 3. **`B_TILE = 16` FP16-`s_lut` K-Inverted Hash-LUT (`hash_kinv_m1` + `hash_kinv_mn`):**
//!    - Loads all `16` FP16s of `theta[tid, 0..16]` in TWO `ld.global.nc.v4.b32` instructions!
//!    - `s_lut[16][4][256]` packed in FP16 (`32 KiB` SRAM, 2 CTAs/SM!) cuts global atomics `4Ã—`
//!      while maintaining `1.00Ã—` exact LUT compute at `M = 16` and `0 B` dense HBM weight reads!

use std::fmt::Write;

use crate::emit_header;
use crate::emit_procedural_hash::emit_procedural_hash_kernels;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M81 Procedural Weight Synthesis kernels.
pub fn emit_procedural_gemm_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = emit_header(target);
    emit_procedural_gemm_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Append all M81 Procedural Weight Synthesis kernels to the vision/GENESIS runtime PTX module.
pub(crate) fn emit_procedural_gemm_kernels(_target: PtxTarget, out: &mut String) {
    emit_proc_kron1_f32(out);
    out.push('\n');
    emit_proc_kron1_tc_f16w(out);
    out.push('\n');
    emit_proc_kron1_tc_64x64_f16w(out);
    out.push('\n');
    emit_proc_kron2_f32(out);
    out.push('\n');
    emit_proc_kron2_tc_f16w(out);
    out.push('\n');
    emit_proc_kron2_tc_64x64_f16w(out);
    out.push('\n');
    emit_proc_lr_v_f32(out);
    out.push('\n');
    emit_proc_lr_v_v8_f16w(out);
    out.push('\n');
    emit_procedural_hash_kernels(out);
}

/// Helper: emit `4`-step `BK=32` Tensor Core `m16n8k8` loop for `[32][40]` FP16 SRAM (`80 B/row`, `8` rows = `640 B`).
fn emit_tc_m16n8k8_bk32_s40(
    out: &mut String,
    r_sa_base: &str,
    r_sb_base: &str,
    r_a0: &str,
    r_a1: &str,
    r_b0: &str,
    r_b1: &str,
) {
    for k_step in 0..4u32 {
        let k_byte = k_step * 16;
        let k_byte_r8 = k_byte + 640; // 8 * 80 bytes!
        let _ = writeln!(out, "\tld.shared.b32 {r_a0}, [{r_sa_base}+{k_byte}];");
        let _ = writeln!(out, "\tld.shared.b32 {r_a1}, [{r_sa_base}+{k_byte_r8}];");
        let _ = writeln!(out, "\tld.shared.b32 {r_b0}, [{r_sb_base}+{k_byte}];");
        let _ = writeln!(out, "\tld.shared.b32 {r_b1}, [{r_sb_base}+{k_byte_r8}];");
        let _ = writeln!(
            out,
            "\tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f0, %f1, %f2, %f3}}, {{{r_a0}, {r_a1}}}, {{{r_b0}}}, {{%f0, %f1, %f2, %f3}};"
        );
        let _ = writeln!(
            out,
            "\tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f4, %f5, %f6, %f7}}, {{{r_a0}, {r_a1}}}, {{{r_b1}}}, {{%f4, %f5, %f6, %f7}};"
        );
    }
}

/// Kernel K1-TC (Iteration 4): Zero-Loop 128-Bit `v4.b32` Tensor-Core `m16n8k8` Kronecker Stage 1!
/// Requires `K2 % 8 == 0` (always true for `16, 32, 64, ...`). Writes FP16 `Z[m, p, k1, n2]`.
/// Grid: `(N2.div_ceil(32), K1.div_ceil(32), M * P)`, Block: `(128, 1, 1)`.
fn emit_proc_kron1_tc_f16w(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_proc_kron1_tc_f16w(");
    let _ = writeln!(out, "\t.param .u64 p_x,");
    let _ = writeln!(out, "\t.param .u64 p_b,");
    let _ = writeln!(out, "\t.param .u64 p_z_f16,");
    let _ = writeln!(out, "\t.param .u32 p_m,");
    let _ = writeln!(out, "\t.param .u32 p_p,");
    let _ = writeln!(out, "\t.param .u32 p_k1,");
    let _ = writeln!(out, "\t.param .u32 p_k2,");
    let _ = writeln!(out, "\t.param .u32 p_n2");
    let _ = writeln!(out, ") .maxntid 128, 1, 1 {{");
    let _ = writeln!(out, "\t.shared .align 16 .b16 s_a[1280];"); // 32 * 40 halfs (80 B/row)
    let _ = writeln!(out, "\t.shared .align 16 .b16 s_b[1280];");
    let _ = writeln!(out, "\t.reg .pred %p<6>;");
    let _ = writeln!(out, "\t.reg .b16 %h<8>;");
    let _ = writeln!(out, "\t.reg .b32 %rb<8>;");
    let _ = writeln!(out, "\t.reg .u32 %r<34>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<6>;");
    let _ = writeln!(out, "\t.reg .f32 %f<16>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_b];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_z_f16];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_p];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_k1];");
    let _ = writeln!(out, "\tld.param.u32 %r3, [p_k2];");
    let _ = writeln!(out, "\tld.param.u32 %r4, [p_n2];");

    let _ = writeln!(out, "\tmov.u32 %r5, %ctaid.z;");
    let _ = writeln!(out, "\tdiv.u32 %r6, %r5, %r1;"); // m_idx
    let _ = writeln!(out, "\trem.u32 %r7, %r5, %r1;"); // p_idx
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r6, %r0;");
    let _ = writeln!(out, "\t@%p0 bra L_K1TC_EXIT;");

    let _ = writeln!(out, "\tmov.u32 %r8, %tid.x;"); // 0..127
    let _ = writeln!(out, "\tand.b32 %r9, %r8, 31;"); // lane
    let _ = writeln!(out, "\tshr.u32 %r10, %r8, 5;"); // warp_id
    let _ = writeln!(out, "\tmov.u32 %r11, %ctaid.y;");
    let _ = writeln!(out, "\tshl.b32 %r11, %r11, 5;"); // k1_base
    let _ = writeln!(out, "\tmov.u32 %r12, %ctaid.x;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r12, 5;"); // n2_base
    let _ = writeln!(out, "\tmov.u32 %r13, s_a;");
    let _ = writeln!(out, "\tmov.u32 %r14, s_b;");
    let _ = writeln!(out, "\tmul.lo.u32 %r15, %r6, %r2;"); // m * K1
    let _ = writeln!(out, "\tmul.lo.u32 %r16, %r7, %r4;"); // p * N2

    // Precompute mma.sync SRAM read addresses (stride = 40 halfs = 80 bytes)
    let _ = writeln!(out, "\tshr.u32 %r17, %r10, 1;");
    let _ = writeln!(out, "\tshl.b32 %r17, %r17, 4;"); // warp_m
    let _ = writeln!(out, "\tand.b32 %r18, %r10, 1;");
    let _ = writeln!(out, "\tshl.b32 %r18, %r18, 4;"); // warp_n
    let _ = writeln!(out, "\tshr.u32 %r19, %r9, 2;"); // gid
    let _ = writeln!(out, "\tand.b32 %r20, %r9, 3;");
    let _ = writeln!(out, "\tshl.b32 %r20, %r20, 1;"); // 2*tig

    let _ = writeln!(out, "\tadd.u32 %r21, %r17, %r19;");
    let _ = writeln!(out, "\tmad.lo.u32 %r21, %r21, 40, %r20;");
    let _ = writeln!(out, "\tshl.b32 %r21, %r21, 1;");
    let _ = writeln!(out, "\tadd.u32 %r21, %r13, %r21;"); // r_sa_base

    let _ = writeln!(out, "\tadd.u32 %r22, %r18, %r19;");
    let _ = writeln!(out, "\tmad.lo.u32 %r22, %r22, 40, %r20;");
    let _ = writeln!(out, "\tshl.b32 %r22, %r22, 1;");
    let _ = writeln!(out, "\tadd.u32 %r22, %r14, %r22;"); // r_sb_base

    // Zero-loop cooperative 128-bit load coordinates: row = tid >> 2 (0..31), col8 = (tid & 3) << 3 (0,8,16,24)
    let _ = writeln!(out, "\tshr.u32 %r23, %r8, 2;"); // ld_row
    let _ = writeln!(out, "\tand.b32 %r24, %r8, 3;");
    let _ = writeln!(out, "\tshl.b32 %r24, %r24, 3;"); // ld_col8
    let _ = writeln!(out, "\tmad.lo.u32 %r25, %r23, 40, %r24;");
    let _ = writeln!(out, "\tshl.b32 %r25, %r25, 1;"); // sram store byte offset (16B aligned!)
    let _ = writeln!(out, "\tadd.u32 %r26, %r13, %r25;"); // &s_a[ld_row][ld_col8]
    let _ = writeln!(out, "\tadd.u32 %r27, %r14, %r25;"); // &s_b[ld_row][ld_col8]
    let _ = writeln!(out, "\tadd.u32 %r28, %r11, %r23;"); // k1_ld
    let _ = writeln!(out, "\tsetp.lt.u32 %p1, %r28, %r2;"); // k1_ld < K1
    let _ = writeln!(out, "\tadd.u32 %r29, %r12, %r23;"); // n2_ld
    let _ = writeln!(out, "\tsetp.lt.u32 %p2, %r29, %r4;"); // n2_ld < N2

    for i in 0..8 {
        let _ = writeln!(out, "\tmov.f32 %f{i}, 0f00000000;");
    }

    let _ = writeln!(out, "\tmov.u32 %r30, 0;"); // k2_tile
    let _ = writeln!(out, "L_K1TC_K:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r30, %r3;");
    let _ = writeln!(out, "\t@%p0 bra L_K1TC_STORE;");
    let _ = writeln!(out, "\tadd.u32 %r31, %r30, %r24;"); // k2_g = k2_tile + ld_col8
    let _ = writeln!(out, "\tsetp.lt.u32 %p3, %r31, %r3;");

    // 1. ZERO-LOOP load 8 floats of X -> pack 4x f16x2 -> ONE st.shared.v4.b32 into s_a!
    let _ = writeln!(out, "\tand.pred %p4, %p1, %p3;");
    let _ = writeln!(out, "\tmov.b32 %rb0, 0;");
    let _ = writeln!(out, "\tmov.b32 %rb1, 0;");
    let _ = writeln!(out, "\tmov.b32 %rb2, 0;");
    let _ = writeln!(out, "\tmov.b32 %rb3, 0;");
    let _ = writeln!(out, "\t@!%p4 bra L_K1TC_SA_WR;");
    let _ = writeln!(out, "\tadd.u32 %r32, %r15, %r28;");
    let _ = writeln!(out, "\tmad.lo.u32 %r32, %r32, %r3, %r31;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r32, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd0, %rd3;");
    let _ = writeln!(
        out,
        "\tld.global.nc.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd3];"
    );
    let _ = writeln!(
        out,
        "\tld.global.nc.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd3+16];"
    );
    for j in 0..8u32 {
        let _ = writeln!(out, "\tcvt.rn.f16.f32 %h{j}, %f{};", 8 + j);
    }
    let _ = writeln!(out, "\tmov.b32 %rb0, {{%h0, %h1}};");
    let _ = writeln!(out, "\tmov.b32 %rb1, {{%h2, %h3}};");
    let _ = writeln!(out, "\tmov.b32 %rb2, {{%h4, %h5}};");
    let _ = writeln!(out, "\tmov.b32 %rb3, {{%h6, %h7}};");
    let _ = writeln!(out, "L_K1TC_SA_WR:");
    let _ = writeln!(
        out,
        "\tst.shared.v4.b32 [%r26], {{%rb0, %rb1, %rb2, %rb3}};"
    );

    // 2. ZERO-LOOP ONE ld.global.nc.v4.b32 + ONE st.shared.v4.b32 for entire 32x32 FP16 B tile!
    let _ = writeln!(out, "\tand.pred %p4, %p2, %p3;");
    let _ = writeln!(out, "\tmov.b32 %rb4, 0;");
    let _ = writeln!(out, "\tmov.b32 %rb5, 0;");
    let _ = writeln!(out, "\tmov.b32 %rb6, 0;");
    let _ = writeln!(out, "\tmov.b32 %rb7, 0;");
    let _ = writeln!(out, "\t@!%p4 bra L_K1TC_SB_WR;");
    let _ = writeln!(out, "\tadd.u32 %r32, %r16, %r29;");
    let _ = writeln!(out, "\tmad.lo.u32 %r32, %r32, %r3, %r31;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r32, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd1, %rd3;");
    let _ = writeln!(
        out,
        "\tld.global.nc.v4.b32 {{%rb4, %rb5, %rb6, %rb7}}, [%rd3];"
    );
    let _ = writeln!(out, "L_K1TC_SB_WR:");
    let _ = writeln!(
        out,
        "\tst.shared.v4.b32 [%r27], {{%rb4, %rb5, %rb6, %rb7}};"
    );

    let _ = writeln!(out, "\tbar.sync 0;");
    emit_tc_m16n8k8_bk32_s40(out, "%r21", "%r22", "%rb0", "%rb1", "%rb2", "%rb3");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r30, %r30, 32;");
    let _ = writeln!(out, "\tbra L_K1TC_K;");

    // Transpose 32x32 output inside dead s_a[c_loc][r_loc] (stride 40 halfs = 80 B, 0 bank conflicts!)
    // and write coalesced 128-bit st.global.v4.b32 into Z_T[((m*P + p)*N2 + n2)*K1 + k1]!
    let _ = writeln!(out, "L_K1TC_STORE:");
    let frags: [(u32, u32, u32); 8] = [
        (0, 0, 0),
        (1, 0, 1),
        (2, 8, 0),
        (3, 8, 1),
        (4, 0, 8),
        (5, 0, 9),
        (6, 8, 8),
        (7, 8, 9),
    ];
    for (fi, dr, dc) in frags {
        let _ = writeln!(out, "\tadd.u32 %r30, %r17, %r19;");
        if dr > 0 {
            let _ = writeln!(out, "\tadd.u32 %r30, %r30, {dr};"); // r_loc (0..31)
        }
        let _ = writeln!(out, "\tadd.u32 %r31, %r18, %r20;");
        if dc > 0 {
            let _ = writeln!(out, "\tadd.u32 %r31, %r31, {dc};"); // c_loc (0..31)
        }
        let _ = writeln!(out, "\tmad.lo.u32 %r32, %r31, 40, %r30;");
        let _ = writeln!(out, "\tshl.b32 %r32, %r32, 1;");
        let _ = writeln!(out, "\tadd.u32 %r32, %r13, %r32;");
        let _ = writeln!(out, "\tcvt.rn.f16.f32 %h0, %f{fi};");
        let _ = writeln!(out, "\tst.shared.b16 [%r32], %h0;");
    }
    let _ = writeln!(out, "\tbar.sync 0;");
    // Coalesced 128-bit read s_a[ld_row][ld_col8..+8] -> Z_T[m, p, n2_base+ld_row, k1_base+ld_col8..+8]!
    let _ = writeln!(out, "\tadd.u32 %r30, %r11, %r24;"); // k1_g = k1_base + ld_col8
    let _ = writeln!(out, "\tsetp.lt.u32 %p3, %r30, %r2;"); // k1_g < K1
    let _ = writeln!(out, "\tand.pred %p3, %p2, %p3;"); // n2_ld < N2 && k1_g < K1
    let _ = writeln!(out, "\t@!%p3 bra L_K1TC_EXIT;");
    let _ = writeln!(
        out,
        "\tld.shared.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%r26];"
    );
    let _ = writeln!(out, "\tmul.lo.u32 %r31, %r4, %r2;"); // N2 * K1
    let _ = writeln!(out, "\tmul.lo.u32 %r32, %r5, %r31;"); // (m*P + p) * N2 * K1
    let _ = writeln!(out, "\tmad.lo.u32 %r32, %r29, %r2, %r32;"); // + n2_ld * K1
    let _ = writeln!(out, "\tadd.u32 %r32, %r32, %r30;"); // + k1_g
    let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r32, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd2, %rd3;");
    let _ = writeln!(
        out,
        "\tst.global.v4.b32 [%rd3], {{%rb0, %rb1, %rb2, %rb3}};"
    );
    let _ = writeln!(out, "L_K1TC_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

/// Helper: emit `4`-step `BK=32` `32×32`-per-warp (`2×4` `m16n8k8` = `8` MMAs/k_step!) TC core
/// reading `[64][40]` FP16 `s_a` & `s_b` (`80 B/row`, `8` rows = `640 B`, `16` rows = `1280 B`)!
fn emit_tc_m32n32_bk32_s40(out: &mut String, r_sa_base: &str, r_sb_base: &str) {
    for k_step in 0..4u32 {
        let kb = k_step * 16;
        // Load 4 A-frags (rows +0, +8, +16, +24) and 4 B-frags (cols +0, +8, +16, +24)
        let _ = writeln!(out, "\tld.shared.b32 %rb0, [{r_sa_base}+{}];", kb);
        let _ = writeln!(out, "\tld.shared.b32 %rb1, [{r_sa_base}+{}];", kb + 640);
        let _ = writeln!(out, "\tld.shared.b32 %rb2, [{r_sa_base}+{}];", kb + 1280);
        let _ = writeln!(out, "\tld.shared.b32 %rb3, [{r_sa_base}+{}];", kb + 1920);
        let _ = writeln!(out, "\tld.shared.b32 %rb4, [{r_sb_base}+{}];", kb);
        let _ = writeln!(out, "\tld.shared.b32 %rb5, [{r_sb_base}+{}];", kb + 640);
        let _ = writeln!(out, "\tld.shared.b32 %rb6, [{r_sb_base}+{}];", kb + 1280);
        let _ = writeln!(out, "\tld.shared.b32 %rb7, [{r_sb_base}+{}];", kb + 1920);
        // 2x4 outer product -> 8 mma.sync.m16n8k8 reusing all 8 loaded registers!
        for (nb, b_reg) in ["%rb4", "%rb5", "%rb6", "%rb7"].iter().enumerate() {
            let f0 = nb * 4;
            let f1 = 16 + nb * 4;
            let _ = writeln!(
                out,
                "\tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f{}, %f{}, %f{}, %f{}}}, {{%rb0, %rb1}}, {{{b_reg}}}, {{%f{}, %f{}, %f{}, %f{}}};",
                f0,
                f0 + 1,
                f0 + 2,
                f0 + 3,
                f0,
                f0 + 1,
                f0 + 2,
                f0 + 3
            );
            let _ = writeln!(
                out,
                "\tmma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f{}, %f{}, %f{}, %f{}}}, {{%rb2, %rb3}}, {{{b_reg}}}, {{%f{}, %f{}, %f{}, %f{}}};",
                f1,
                f1 + 1,
                f1 + 2,
                f1 + 3,
                f1,
                f1 + 1,
                f1 + 2,
                f1 + 3
            );
        }
    }
}

/// Kernel K1-TC-64x64 (Iteration 7): 64×64 CTA Tensor-Core Kronecker Stage 1 (`2×` TC intensity,
/// `4×` fewer CTAs, writes coalesced 128-bit transposed `Z_T[m, p, n2, k1]`)!
/// Requires `K1 % 64 == 0 && N2 % 64 == 0 && K2 % 32 == 0`.
/// Grid: `(N2 / 64, K1 / 64, M * P)`, Block: `(128, 1, 1)` (`10 KiB` SRAM!).
fn emit_proc_kron1_tc_64x64_f16w(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_proc_kron1_tc_64x64_f16w(");
    let _ = writeln!(out, "\t.param .u64 p_x,");
    let _ = writeln!(out, "\t.param .u64 p_b,");
    let _ = writeln!(out, "\t.param .u64 p_zt_f16,");
    let _ = writeln!(out, "\t.param .u32 p_m,");
    let _ = writeln!(out, "\t.param .u32 p_p,");
    let _ = writeln!(out, "\t.param .u32 p_k1,");
    let _ = writeln!(out, "\t.param .u32 p_k2,");
    let _ = writeln!(out, "\t.param .u32 p_n2");
    let _ = writeln!(out, ") .maxntid 128, 1, 1 {{");
    let _ = writeln!(out, "\t.shared .align 16 .b16 s_buf[5120];"); // 10 KiB: s_a[64][40] + s_b[64][40], or s_t[64][72]!
    let _ = writeln!(out, "\t.reg .pred %p<4>;");
    let _ = writeln!(out, "\t.reg .b16 %h<8>;");
    let _ = writeln!(out, "\t.reg .b32 %rb<8>;");
    let _ = writeln!(out, "\t.reg .u32 %r<34>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<6>;");
    let _ = writeln!(out, "\t.reg .f32 %f<40>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_b];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_zt_f16];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_p];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_k1];");
    let _ = writeln!(out, "\tld.param.u32 %r3, [p_k2];");
    let _ = writeln!(out, "\tld.param.u32 %r4, [p_n2];");

    let _ = writeln!(out, "\tmov.u32 %r5, %ctaid.z;");
    let _ = writeln!(out, "\tdiv.u32 %r6, %r5, %r1;"); // m_idx
    let _ = writeln!(out, "\trem.u32 %r7, %r5, %r1;"); // p_idx
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r6, %r0;");
    let _ = writeln!(out, "\t@%p0 bra L_K164_EXIT;");

    let _ = writeln!(out, "\tmov.u32 %r8, %tid.x;"); // 0..127
    let _ = writeln!(out, "\tand.b32 %r9, %r8, 31;"); // lane
    let _ = writeln!(out, "\tshr.u32 %r10, %r8, 5;"); // warp_id (0..3)
    let _ = writeln!(out, "\tmov.u32 %r11, %ctaid.y;");
    let _ = writeln!(out, "\tshl.b32 %r11, %r11, 6;"); // k1_base = ctaid.y * 64
    let _ = writeln!(out, "\tmov.u32 %r12, %ctaid.x;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r12, 6;"); // n2_base = ctaid.x * 64
    let _ = writeln!(out, "\tmov.u32 %r13, s_buf;"); // s_a
    let _ = writeln!(out, "\tadd.u32 %r14, %r13, 5120;"); // s_b = s_buf + 5120 bytes
    let _ = writeln!(out, "\tmul.lo.u32 %r15, %r6, %r2;"); // m * K1
    let _ = writeln!(out, "\tmul.lo.u32 %r16, %r7, %r4;"); // p * N2

    // Warp coordinates inside 64x64 tile: warp_m in {0, 32}, warp_n in {0, 32}
    let _ = writeln!(out, "\tshr.u32 %r17, %r10, 1;");
    let _ = writeln!(out, "\tshl.b32 %r17, %r17, 5;"); // warp_m
    let _ = writeln!(out, "\tand.b32 %r18, %r10, 1;");
    let _ = writeln!(out, "\tshl.b32 %r18, %r18, 5;"); // warp_n
    let _ = writeln!(out, "\tshr.u32 %r19, %r9, 2;"); // gid (0..7)
    let _ = writeln!(out, "\tand.b32 %r20, %r9, 3;");
    let _ = writeln!(out, "\tshl.b32 %r20, %r20, 1;"); // 2*tig

    let _ = writeln!(out, "\tadd.u32 %r21, %r17, %r19;");
    let _ = writeln!(out, "\tmad.lo.u32 %r21, %r21, 40, %r20;");
    let _ = writeln!(out, "\tshl.b32 %r21, %r21, 1;");
    let _ = writeln!(out, "\tadd.u32 %r21, %r13, %r21;"); // r_sa_base

    let _ = writeln!(out, "\tadd.u32 %r22, %r18, %r19;");
    let _ = writeln!(out, "\tmad.lo.u32 %r22, %r22, 40, %r20;");
    let _ = writeln!(out, "\tshl.b32 %r22, %r22, 1;");
    let _ = writeln!(out, "\tadd.u32 %r22, %r14, %r22;"); // r_sb_base

    // Cooperative load coords: ld_row = tid >> 2 (0..31), ld_col8 = (tid & 3) << 3 (0,8,16,24)
    // Each thread loads rows ld_row and ld_row+32 (+2560 bytes in s_a/s_b)!
    let _ = writeln!(out, "\tshr.u32 %r23, %r8, 2;"); // ld_row
    let _ = writeln!(out, "\tand.b32 %r24, %r8, 3;");
    let _ = writeln!(out, "\tshl.b32 %r24, %r24, 3;"); // ld_col8
    let _ = writeln!(out, "\tmad.lo.u32 %r25, %r23, 40, %r24;");
    let _ = writeln!(out, "\tshl.b32 %r25, %r25, 1;");
    let _ = writeln!(out, "\tadd.u32 %r26, %r13, %r25;"); // &s_a[ld_row][ld_col8]
    let _ = writeln!(out, "\tadd.u32 %r27, %r14, %r25;"); // &s_b[ld_row][ld_col8]
    let _ = writeln!(out, "\tadd.u32 %r28, %r11, %r23;"); // k1_ld0
    let _ = writeln!(out, "\tadd.u32 %r29, %r12, %r23;"); // n2_ld0

    for i in 0..32u32 {
        let _ = writeln!(out, "\tmov.f32 %f{i}, 0f00000000;");
    }

    let _ = writeln!(out, "\tmov.u32 %r30, 0;"); // k2_tile
    let _ = writeln!(out, "L_K164_K:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r30, %r3;");
    let _ = writeln!(out, "\t@%p0 bra L_K164_STORE;");
    let _ = writeln!(out, "\tadd.u32 %r31, %r30, %r24;"); // k2_g

    // Load 2 rows of X (ld_row and ld_row+32) into s_a
    for (half_i, row_add, s_off) in [(0u32, 0u32, 0u32), (1u32, 32u32, 2560u32)] {
        let _ = writeln!(out, "\tadd.u32 %r32, %r15, %r28;");
        if row_add > 0 {
            let _ = writeln!(out, "\tadd.u32 %r32, %r32, {row_add};");
        }
        let _ = writeln!(out, "\tmad.lo.u32 %r32, %r32, %r3, %r31;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r32, 4;");
        let _ = writeln!(out, "\tadd.u64 %rd3, %rd0, %rd3;");
        let _ = writeln!(
            out,
            "\tld.global.nc.v4.f32 {{%f32, %f33, %f34, %f35}}, [%rd3];"
        );
        let _ = writeln!(
            out,
            "\tld.global.nc.v4.f32 {{%f36, %f37, %f38, %f39}}, [%rd3+16];"
        );
        for j in 0..8u32 {
            let _ = writeln!(out, "\tcvt.rn.f16.f32 %h{j}, %f{};", 32 + j);
        }
        let _ = writeln!(out, "\tmov.b32 %rb0, {{%h0, %h1}};");
        let _ = writeln!(out, "\tmov.b32 %rb1, {{%h2, %h3}};");
        let _ = writeln!(out, "\tmov.b32 %rb2, {{%h4, %h5}};");
        let _ = writeln!(out, "\tmov.b32 %rb3, {{%h6, %h7}};");
        let _ = writeln!(
            out,
            "\tst.shared.v4.b32 [%r26+{s_off}], {{%rb0, %rb1, %rb2, %rb3}};"
        );
        let _ = half_i;
    }

    // Load 2 rows of B (ld_row and ld_row+32) into s_b via ONE v4.b32 each!
    for (row_add, s_off) in [(0u32, 0u32), (32u32, 2560u32)] {
        let _ = writeln!(out, "\tadd.u32 %r32, %r16, %r29;");
        if row_add > 0 {
            let _ = writeln!(out, "\tadd.u32 %r32, %r32, {row_add};");
        }
        let _ = writeln!(out, "\tmad.lo.u32 %r32, %r32, %r3, %r31;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r32, 2;");
        let _ = writeln!(out, "\tadd.u64 %rd3, %rd1, %rd3;");
        let _ = writeln!(
            out,
            "\tld.global.nc.v4.b32 {{%rb4, %rb5, %rb6, %rb7}}, [%rd3];"
        );
        let _ = writeln!(
            out,
            "\tst.shared.v4.b32 [%r27+{s_off}], {{%rb4, %rb5, %rb6, %rb7}};"
        );
    }

    let _ = writeln!(out, "\tbar.sync 0;");
    emit_tc_m32n32_bk32_s40(out, "%r21", "%r22");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r30, %r30, 32;");
    let _ = writeln!(out, "\tbra L_K164_K;");

    // Transpose ALL 64×64 outputs into s_buf as s_t[64][72] (9,216 B <= 10,240 B!) -> 4x coalesced v4.b32 stores!
    let _ = writeln!(out, "L_K164_STORE:");
    for mb in 0..2u32 {
        for nb in 0..4u32 {
            let f_base = mb * 16 + nb * 4;
            let local_frags: [(u32, u32, u32); 4] = [(0, 0, 0), (1, 0, 1), (2, 8, 0), (3, 8, 1)];
            for (df, dr_loc, dc_loc) in local_frags {
                let dr = mb * 16 + dr_loc;
                let dc = nb * 8 + dc_loc;
                let _ = writeln!(out, "\tadd.u32 %r30, %r17, %r19;");
                if dr > 0 {
                    let _ = writeln!(out, "\tadd.u32 %r30, %r30, {dr};"); // r_loc (0..63)
                }
                let _ = writeln!(out, "\tadd.u32 %r31, %r18, %r20;");
                if dc > 0 {
                    let _ = writeln!(out, "\tadd.u32 %r31, %r31, {dc};"); // c_loc (0..63)
                }
                let _ = writeln!(out, "\tmad.lo.u32 %r32, %r31, 72, %r30;");
                let _ = writeln!(out, "\tshl.b32 %r32, %r32, 1;");
                let _ = writeln!(out, "\tadd.u32 %r32, %r13, %r32;");
                let _ = writeln!(out, "\tcvt.rn.f16.f32 %h0, %f{};", f_base + df);
                let _ = writeln!(out, "\tst.shared.b16 [%r32], %h0;");
            }
        }
    }
    let _ = writeln!(out, "\tbar.sync 0;");
    // 128 threads = 16 rows × 8 col-vecs of 8 halfs -> 4 iterations (rows +0, +16, +32, +48)!
    let _ = writeln!(out, "\tshr.u32 %r23, %r8, 3;"); // st_row0 (0..15)
    let _ = writeln!(out, "\tand.b32 %r24, %r8, 7;");
    let _ = writeln!(out, "\tshl.b32 %r24, %r24, 3;"); // st_col8 (0, 8, ..., 56)
    let _ = writeln!(out, "\tmul.lo.u32 %r31, %r4, %r2;"); // N2 * K1
    let _ = writeln!(out, "\tmul.lo.u32 %r32, %r5, %r31;"); // (m*P + p) * N2 * K1
    let _ = writeln!(out, "\tadd.u32 %r33, %r11, %r24;"); // k1_g = k1_base + st_col8
    for row_blk in 0..4u32 {
        let r_add = row_blk * 16;
        let _ = writeln!(out, "\tadd.u32 %r25, %r23, {r_add};");
        let _ = writeln!(out, "\tmad.lo.u32 %r26, %r25, 72, %r24;");
        let _ = writeln!(out, "\tshl.b32 %r26, %r26, 1;");
        let _ = writeln!(out, "\tadd.u32 %r26, %r13, %r26;");
        let _ = writeln!(
            out,
            "\tld.shared.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%r26];"
        );
        let _ = writeln!(out, "\tadd.u32 %r27, %r12, %r25;"); // n2_g
        let _ = writeln!(out, "\tmad.lo.u32 %r28, %r27, %r2, %r32;");
        let _ = writeln!(out, "\tadd.u32 %r28, %r28, %r33;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r28, 2;");
        let _ = writeln!(out, "\tadd.u64 %rd3, %rd2, %rd3;");
        let _ = writeln!(
            out,
            "\tst.global.v4.b32 [%rd3], {{%rb0, %rb1, %rb2, %rb3}};"
        );
    }
    let _ = writeln!(out, "L_K164_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

/// Kernel K1-F32 (exact FP32 training/gradcheck).
fn emit_proc_kron1_f32(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_proc_kron1_f32(");
    let _ = writeln!(out, "\t.param .u64 p_x,");
    let _ = writeln!(out, "\t.param .u64 p_b,");
    let _ = writeln!(out, "\t.param .u64 p_z,");
    let _ = writeln!(out, "\t.param .u32 p_m,");
    let _ = writeln!(out, "\t.param .u32 p_p,");
    let _ = writeln!(out, "\t.param .u32 p_k1,");
    let _ = writeln!(out, "\t.param .u32 p_k2,");
    let _ = writeln!(out, "\t.param .u32 p_n2");
    let _ = writeln!(out, ") .maxntid 64, 1, 1 {{");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_x[1024];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_b[4160];");
    let _ = writeln!(out, "\t.reg .pred %p<8>;");
    let _ = writeln!(out, "\t.reg .u32 %r<28>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<8>;");
    let _ = writeln!(out, "\t.reg .f32 %f<20>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_b];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_z];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_p];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_k1];");
    let _ = writeln!(out, "\tld.param.u32 %r3, [p_k2];");
    let _ = writeln!(out, "\tld.param.u32 %r4, [p_n2];");

    let _ = writeln!(out, "\tmov.u32 %r5, %tid.x;");
    let _ = writeln!(out, "\tmov.u32 %r6, %ctaid.x;");
    let _ = writeln!(out, "\tshl.b32 %r6, %r6, 2;");
    let _ = writeln!(out, "\tmov.u32 %r7, %ctaid.y;");
    let _ = writeln!(out, "\tmov.u32 %r8, %ctaid.z;");
    let _ = writeln!(out, "\tshl.b32 %r8, %r8, 2;");
    let _ = writeln!(out, "\tmov.u32 %r9, s_x;");
    let _ = writeln!(out, "\tmov.u32 %r10, s_b;");
    let _ = writeln!(out, "\tmul.lo.u32 %r11, %r2, %r3;");
    let _ = writeln!(out, "\tmul.lo.u32 %r12, %r7, %r4;");
    let _ = writeln!(out, "\tmul.lo.u32 %r15, %r2, %r4;");
    let _ = writeln!(out, "\tmul.lo.u32 %r13, %r1, %r15;");
    let _ = writeln!(out, "\tmul.lo.u32 %r14, %r7, %r15;");

    let _ = writeln!(out, "\tmov.u32 %r16, 0;");
    let _ = writeln!(out, "L_K1F_N2:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r16, %r4;");
    let _ = writeln!(out, "\t@%p0 bra L_K1F_EXIT;");
    for i in 0..16 {
        let _ = writeln!(out, "\tmov.f32 %f{i}, 0f00000000;");
    }
    let _ = writeln!(out, "\tmov.u32 %r17, 0;");
    let _ = writeln!(out, "L_K1F_K2:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p1, %r17, %r3;");
    let _ = writeln!(out, "\t@%p1 bra L_K1F_K2_DONE;");
    let _ = writeln!(out, "\tadd.u32 %r18, %r17, %r5;");
    let _ = writeln!(out, "\tsetp.lt.u32 %p2, %r18, %r3;");
    for ms in 0..4u32 {
        let _ = writeln!(out, "\tadd.u32 %r19, %r8, {ms};");
        let _ = writeln!(out, "\tsetp.lt.u32 %p3, %r19, %r0;");
        let _ = writeln!(out, "\tmul.lo.u32 %r20, %r19, %r11;");
        for ks in 0..4u32 {
            let slot_base = (ms * 4 + ks) * 64;
            let _ = writeln!(out, "\tadd.u32 %r21, %r6, {ks};");
            let _ = writeln!(out, "\tsetp.lt.u32 %p4, %r21, %r2;");
            let _ = writeln!(out, "\tand.pred %p5, %p2, %p3;");
            let _ = writeln!(out, "\tand.pred %p5, %p5, %p4;");
            let _ = writeln!(out, "\tmov.f32 %f16, 0f00000000;");
            let _ = writeln!(out, "\t@!%p5 bra L_K1F_SX_{ms}_{ks};");
            let _ = writeln!(out, "\tmad.lo.u32 %r22, %r21, %r3, %r20;");
            let _ = writeln!(out, "\tadd.u32 %r22, %r22, %r18;");
            let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r22, 4;");
            let _ = writeln!(out, "\tadd.u64 %rd3, %rd0, %rd3;");
            let _ = writeln!(out, "\tld.global.nc.f32 %f16, [%rd3];");
            let _ = writeln!(out, "L_K1F_SX_{ms}_{ks}:");
            let _ = writeln!(out, "\tadd.u32 %r23, %r5, {slot_base};");
            let _ = writeln!(out, "\tshl.b32 %r23, %r23, 2;");
            let _ = writeln!(out, "\tadd.u32 %r23, %r9, %r23;");
            let _ = writeln!(out, "\tst.shared.f32 [%r23], %f16;");
        }
    }
    let _ = writeln!(out, "\tmov.u32 %r19, 0;");
    let _ = writeln!(out, "L_K1F_LB:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p3, %r19, 64;");
    let _ = writeln!(out, "\t@%p3 bra L_K1F_LB_DONE;");
    let _ = writeln!(out, "\tadd.u32 %r20, %r16, %r19;");
    let _ = writeln!(out, "\tsetp.lt.u32 %p4, %r20, %r4;");
    let _ = writeln!(out, "\tand.pred %p5, %p2, %p4;");
    let _ = writeln!(out, "\tmov.f32 %f16, 0f00000000;");
    let _ = writeln!(out, "\t@!%p5 bra L_K1F_LB_SK;");
    let _ = writeln!(out, "\tadd.u32 %r21, %r12, %r20;");
    let _ = writeln!(out, "\tmad.lo.u32 %r22, %r21, %r3, %r18;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r22, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd1, %rd3;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f16, [%rd3];");
    let _ = writeln!(out, "L_K1F_LB_SK:");
    let _ = writeln!(out, "\tmad.lo.u32 %r23, %r19, 65, %r5;");
    let _ = writeln!(out, "\tshl.b32 %r23, %r23, 2;");
    let _ = writeln!(out, "\tadd.u32 %r23, %r10, %r23;");
    let _ = writeln!(out, "\tst.shared.f32 [%r23], %f16;");
    let _ = writeln!(out, "\tadd.u32 %r19, %r19, 1;");
    let _ = writeln!(out, "\tbra L_K1F_LB;");
    let _ = writeln!(out, "L_K1F_LB_DONE:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r18, %r16, %r5;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p2, %r18, %r4;");
    let _ = writeln!(out, "\t@%p2 bra L_K1F_C_DONE;");
    let _ = writeln!(out, "\tsub.u32 %r19, %r3, %r17;");
    let _ = writeln!(out, "\tmin.u32 %r19, %r19, 64;");
    let _ = writeln!(out, "\tmul.lo.u32 %r20, %r5, 65;");
    let _ = writeln!(out, "\tshl.b32 %r20, %r20, 2;");
    let _ = writeln!(out, "\tadd.u32 %r20, %r10, %r20;");
    let _ = writeln!(out, "\tmov.u32 %r21, 0;");
    let _ = writeln!(out, "L_K1F_J:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p3, %r21, %r19;");
    let _ = writeln!(out, "\t@%p3 bra L_K1F_C_DONE;");
    let _ = writeln!(out, "\tshl.b32 %r22, %r21, 2;");
    let _ = writeln!(out, "\tadd.u32 %r23, %r20, %r22;");
    let _ = writeln!(out, "\tld.shared.f32 %f16, [%r23];");
    let _ = writeln!(out, "\tadd.u32 %r24, %r9, %r22;");
    for ms in 0..4u32 {
        for ks in 0..4u32 {
            let acc_idx = ms * 4 + ks;
            let byte_off = acc_idx * 256;
            let _ = writeln!(out, "\tld.shared.f32 %f17, [%r24+{byte_off}];");
            let _ = writeln!(out, "\tfma.rn.f32 %f{acc_idx}, %f17, %f16, %f{acc_idx};");
        }
    }
    let _ = writeln!(out, "\tadd.u32 %r21, %r21, 1;");
    let _ = writeln!(out, "\tbra L_K1F_J;");
    let _ = writeln!(out, "L_K1F_C_DONE:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r17, %r17, 64;");
    let _ = writeln!(out, "\tbra L_K1F_K2;");
    let _ = writeln!(out, "L_K1F_K2_DONE:");
    let _ = writeln!(out, "\tadd.u32 %r18, %r16, %r5;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p2, %r18, %r4;");
    let _ = writeln!(out, "\t@%p2 bra L_K1F_ST_DONE;");
    for ms in 0..4u32 {
        let _ = writeln!(out, "\tadd.u32 %r19, %r8, {ms};");
        let _ = writeln!(out, "\tsetp.ge.u32 %p3, %r19, %r0;");
        let _ = writeln!(out, "\t@%p3 bra L_K1F_STM_{ms};");
        let _ = writeln!(out, "\tmad.lo.u32 %r20, %r19, %r13, %r14;");
        for ks in 0..4u32 {
            let acc_idx = ms * 4 + ks;
            let _ = writeln!(out, "\tadd.u32 %r21, %r6, {ks};");
            let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r21, %r2;");
            let _ = writeln!(out, "\t@%p4 bra L_K1F_STK_{ms}_{ks};");
            let _ = writeln!(out, "\tmad.lo.u32 %r22, %r21, %r4, %r20;");
            let _ = writeln!(out, "\tadd.u32 %r22, %r22, %r18;");
            let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r22, 4;");
            let _ = writeln!(out, "\tadd.u64 %rd3, %rd2, %rd3;");
            let _ = writeln!(out, "\tst.global.f32 [%rd3], %f{acc_idx};");
            let _ = writeln!(out, "L_K1F_STK_{ms}_{ks}:");
        }
        let _ = writeln!(out, "L_K1F_STM_{ms}:");
    }
    let _ = writeln!(out, "L_K1F_ST_DONE:");
    let _ = writeln!(out, "\tadd.u32 %r16, %r16, 64;");
    let _ = writeln!(out, "\tbra L_K1F_N2;");
    let _ = writeln!(out, "L_K1F_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

/// Kernel K2-TC (Iteration 4): Zero-Loop 128-Bit `v4.b32` Split-P Tensor-Core `m16n8k8` Kronecker Stage 2!
/// Requires `K1 % 8 == 0 && N2 % 8 == 0`. Reads FP16 `A` & FP16 `Z` in 1 `v4.b32` load per thread!
/// Grid: `(N2.div_ceil(32), N1.div_ceil(32), M * p_splits)`, Block: `(128, 1, 1)`.
fn emit_proc_kron2_tc_f16w(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_proc_kron2_tc_f16w(");
    let _ = writeln!(out, "\t.param .u64 p_a,");
    let _ = writeln!(out, "\t.param .u64 p_z_f16,");
    let _ = writeln!(out, "\t.param .u64 p_y,");
    let _ = writeln!(out, "\t.param .u32 p_m,");
    let _ = writeln!(out, "\t.param .u32 p_n1,");
    let _ = writeln!(out, "\t.param .u32 p_n2,");
    let _ = writeln!(out, "\t.param .u32 p_k1,");
    let _ = writeln!(out, "\t.param .u32 p_p,");
    let _ = writeln!(out, "\t.param .u32 p_p_splits");
    let _ = writeln!(out, ") .maxntid 128, 1, 1 {{");
    let _ = writeln!(out, "\t.shared .align 16 .b16 s_a[1280];");
    let _ = writeln!(out, "\t.shared .align 16 .b16 s_b[1280];");
    let _ = writeln!(out, "\t.reg .pred %p<6>;");
    let _ = writeln!(out, "\t.reg .b16 %h<8>;");
    let _ = writeln!(out, "\t.reg .b32 %rb<8>;");
    let _ = writeln!(out, "\t.reg .u32 %r<40>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<6>;");
    let _ = writeln!(out, "\t.reg .f32 %f<10>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_a];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_z_f16];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_y];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_n1];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_n2];");
    let _ = writeln!(out, "\tld.param.u32 %r3, [p_k1];");
    let _ = writeln!(out, "\tld.param.u32 %r4, [p_p];");
    let _ = writeln!(out, "\tld.param.u32 %r5, [p_p_splits];");

    let _ = writeln!(out, "\tmov.u32 %r6, %ctaid.z;");
    let _ = writeln!(out, "\tdiv.u32 %r7, %r6, %r5;"); // m_idx
    let _ = writeln!(out, "\trem.u32 %r6, %r6, %r5;"); // split_idx
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r7, %r0;");
    let _ = writeln!(out, "\t@%p0 bra L_K2TC_EXIT;");

    let _ = writeln!(out, "\tadd.u32 %r8, %r4, %r5;");
    let _ = writeln!(out, "\tsub.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "\tdiv.u32 %r8, %r8, %r5;");
    let _ = writeln!(out, "\tmul.lo.u32 %r9, %r6, %r8;"); // p_start
    let _ = writeln!(out, "\tadd.u32 %r10, %r9, %r8;");
    let _ = writeln!(out, "\tmin.u32 %r10, %r10, %r4;"); // p_end

    let _ = writeln!(out, "\tmov.u32 %r11, %tid.x;");
    let _ = writeln!(out, "\tand.b32 %r12, %r11, 31;"); // lane
    let _ = writeln!(out, "\tshr.u32 %r13, %r11, 5;"); // warp_id
    let _ = writeln!(out, "\tmov.u32 %r14, %ctaid.y;");
    let _ = writeln!(out, "\tshl.b32 %r14, %r14, 5;"); // n1_base
    let _ = writeln!(out, "\tmov.u32 %r15, %ctaid.x;");
    let _ = writeln!(out, "\tshl.b32 %r15, %r15, 5;"); // n2_base
    let _ = writeln!(out, "\tmov.u32 %r16, s_a;");
    let _ = writeln!(out, "\tmov.u32 %r17, s_b;");

    let _ = writeln!(out, "\tshr.u32 %r18, %r13, 1;");
    let _ = writeln!(out, "\tshl.b32 %r18, %r18, 4;"); // warp_m
    let _ = writeln!(out, "\tand.b32 %r19, %r13, 1;");
    let _ = writeln!(out, "\tshl.b32 %r19, %r19, 4;"); // warp_n
    let _ = writeln!(out, "\tshr.u32 %r20, %r12, 2;"); // gid
    let _ = writeln!(out, "\tand.b32 %r21, %r12, 3;");
    let _ = writeln!(out, "\tshl.b32 %r21, %r21, 1;"); // 2*tig

    let _ = writeln!(out, "\tadd.u32 %r22, %r18, %r20;");
    let _ = writeln!(out, "\tmad.lo.u32 %r22, %r22, 40, %r21;");
    let _ = writeln!(out, "\tshl.b32 %r22, %r22, 1;");
    let _ = writeln!(out, "\tadd.u32 %r22, %r16, %r22;"); // r_sa_base

    let _ = writeln!(out, "\tadd.u32 %r23, %r19, %r20;");
    let _ = writeln!(out, "\tmad.lo.u32 %r23, %r23, 40, %r21;");
    let _ = writeln!(out, "\tshl.b32 %r23, %r23, 1;");
    let _ = writeln!(out, "\tadd.u32 %r23, %r17, %r23;"); // r_sb_base

    // Zero-loop 128-bit load coords: ld_row = tid >> 2 (0..31), ld_col8 = (tid & 3) << 3
    let _ = writeln!(out, "\tshr.u32 %r24, %r11, 2;"); // ld_row
    let _ = writeln!(out, "\tand.b32 %r25, %r11, 3;");
    let _ = writeln!(out, "\tshl.b32 %r25, %r25, 3;"); // ld_col8
    let _ = writeln!(out, "\tmad.lo.u32 %r26, %r24, 40, %r25;");
    let _ = writeln!(out, "\tshl.b32 %r26, %r26, 1;");
    let _ = writeln!(out, "\tadd.u32 %r27, %r17, %r26;"); // &s_b[ld_row][ld_col8] (NO transpose!)
    let _ = writeln!(out, "\tadd.u32 %r26, %r16, %r26;"); // &s_a[ld_row][ld_col8]

    let _ = writeln!(out, "\tadd.u32 %r28, %r14, %r24;"); // n1_ld
    let _ = writeln!(out, "\tsetp.lt.u32 %p1, %r28, %r1;"); // n1_ld < N1
    let _ = writeln!(out, "\tadd.u32 %r29, %r15, %r24;"); // n2_ld (row of Z_T!)
    let _ = writeln!(out, "\tsetp.lt.u32 %p2, %r29, %r2;"); // n2_ld < N2

    let _ = writeln!(out, "\tmul.lo.u32 %r30, %r2, %r3;"); // N2 * K1
    let _ = writeln!(out, "\tmul.lo.u32 %r31, %r7, %r4;"); // m * P

    for i in 0..8 {
        let _ = writeln!(out, "\tmov.f32 %f{i}, 0f00000000;");
    }

    let _ = writeln!(out, "\tmov.u32 %r32, %r9;"); // p_cur
    let _ = writeln!(out, "L_K2TC_P:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r32, %r10;");
    let _ = writeln!(out, "\t@%p0 bra L_K2TC_STORE;");
    let _ = writeln!(out, "\tmul.lo.u32 %r33, %r32, %r1;"); // p * N1
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, %r32;"); // m*P + p
    let _ = writeln!(out, "\tmul.lo.u32 %r34, %r34, %r30;"); // zt_mp_base = (m*P+p)*N2*K1

    let _ = writeln!(out, "\tmov.u32 %r35, 0;"); // k1_tile
    let _ = writeln!(out, "L_K2TC_K1:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r35, %r3;");
    let _ = writeln!(out, "\t@%p0 bra L_K2TC_PNEXT;");

    // 1. ZERO-LOOP ONE ld.global.nc.v4.b32 + ONE st.shared.v4.b32 for s_a!
    let _ = writeln!(out, "\tadd.u32 %r36, %r35, %r25;"); // k1_ld8
    let _ = writeln!(out, "\tsetp.lt.u32 %p4, %r36, %r3;");
    let _ = writeln!(out, "\tand.pred %p3, %p1, %p4;");
    let _ = writeln!(out, "\tmov.b32 %rb0, 0;");
    let _ = writeln!(out, "\tmov.b32 %rb1, 0;");
    let _ = writeln!(out, "\tmov.b32 %rb2, 0;");
    let _ = writeln!(out, "\tmov.b32 %rb3, 0;");
    let _ = writeln!(out, "\t@!%p3 bra L_K2TC_SA_WR;");
    let _ = writeln!(out, "\tadd.u32 %r37, %r33, %r28;");
    let _ = writeln!(out, "\tmad.lo.u32 %r37, %r37, %r3, %r36;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r37, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd0, %rd3;");
    let _ = writeln!(
        out,
        "\tld.global.nc.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd3];"
    );
    let _ = writeln!(out, "L_K2TC_SA_WR:");
    let _ = writeln!(
        out,
        "\tst.shared.v4.b32 [%r26], {{%rb0, %rb1, %rb2, %rb3}};"
    );

    // 2. ZERO-TRANSPOSE ONE ld.global.nc.v4.b32 + ONE st.shared.v4.b32 for Z_T into s_b!
    let _ = writeln!(out, "\tand.pred %p3, %p2, %p4;");
    let _ = writeln!(out, "\tmov.b32 %rb4, 0;");
    let _ = writeln!(out, "\tmov.b32 %rb5, 0;");
    let _ = writeln!(out, "\tmov.b32 %rb6, 0;");
    let _ = writeln!(out, "\tmov.b32 %rb7, 0;");
    let _ = writeln!(out, "\t@!%p3 bra L_K2TC_SB_WR;");
    let _ = writeln!(out, "\tmad.lo.u32 %r37, %r29, %r3, %r34;");
    let _ = writeln!(out, "\tadd.u32 %r37, %r37, %r36;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r37, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd1, %rd3;");
    let _ = writeln!(
        out,
        "\tld.global.nc.v4.b32 {{%rb4, %rb5, %rb6, %rb7}}, [%rd3];"
    );
    let _ = writeln!(out, "L_K2TC_SB_WR:");
    let _ = writeln!(
        out,
        "\tst.shared.v4.b32 [%r27], {{%rb4, %rb5, %rb6, %rb7}};"
    );

    let _ = writeln!(out, "\tbar.sync 0;");
    emit_tc_m16n8k8_bk32_s40(out, "%r22", "%r23", "%rb0", "%rb1", "%rb2", "%rb3");
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "\tadd.u32 %r35, %r35, 32;");
    let _ = writeln!(out, "\tbra L_K2TC_K1;");
    let _ = writeln!(out, "L_K2TC_PNEXT:");
    let _ = writeln!(out, "\tadd.u32 %r32, %r32, 1;");
    let _ = writeln!(out, "\tbra L_K2TC_P;");

    // Zero-atomic v2.f32 ld+add+st when p_splits == 1, else red.global.add.f32!
    let _ = writeln!(out, "L_K2TC_STORE:");
    let _ = writeln!(out, "\tmul.lo.u32 %r32, %r7, %r1;");
    let _ = writeln!(out, "\tsetp.eq.u32 %p5, %r5, 1;"); // p_splits == 1 -> ZERO ATOMICS!
    let pairs: [(u32, u32, u32, u32); 4] = [(0, 1, 0, 0), (2, 3, 8, 0), (4, 5, 0, 8), (6, 7, 8, 8)];
    for (idx, (f_lo, f_hi, dr, dc)) in pairs.iter().enumerate() {
        let _ = writeln!(out, "\tadd.u32 %r33, %r14, %r18;");
        let _ = writeln!(out, "\tadd.u32 %r33, %r33, %r20;");
        if *dr > 0 {
            let _ = writeln!(out, "\tadd.u32 %r33, %r33, {dr};");
        }
        let _ = writeln!(out, "\tadd.u32 %r34, %r15, %r19;");
        let _ = writeln!(out, "\tadd.u32 %r34, %r34, %r21;");
        if *dc > 0 {
            let _ = writeln!(out, "\tadd.u32 %r34, %r34, {dc};");
        }
        let _ = writeln!(out, "\tsetp.lt.u32 %p0, %r33, %r1;");
        let _ = writeln!(out, "\tsetp.lt.u32 %p1, %r34, %r2;");
        let _ = writeln!(out, "\tand.pred %p0, %p0, %p1;");
        let _ = writeln!(out, "\t@!%p0 bra L_K2TC_ST_{idx};");
        let _ = writeln!(out, "\tadd.u32 %r35, %r32, %r33;");
        let _ = writeln!(out, "\tmad.lo.u32 %r35, %r35, %r2, %r34;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r35, 4;");
        let _ = writeln!(out, "\tadd.u64 %rd3, %rd2, %rd3;");
        let _ = writeln!(out, "\t@!%p5 bra L_K2TC_AT_{idx};");
        let _ = writeln!(out, "\tld.global.v2.f32 {{%f8, %f9}}, [%rd3];");
        let _ = writeln!(out, "\tadd.f32 %f8, %f8, %f{f_lo};");
        let _ = writeln!(out, "\tadd.f32 %f9, %f9, %f{f_hi};");
        let _ = writeln!(out, "\tst.global.v2.f32 [%rd3], {{%f8, %f9}};");
        let _ = writeln!(out, "\tbra L_K2TC_ST_{idx};");
        let _ = writeln!(out, "L_K2TC_AT_{idx}:");
        let _ = writeln!(out, "\tred.global.add.f32 [%rd3], %f{f_lo};");
        let _ = writeln!(out, "\tred.global.add.f32 [%rd3+4], %f{f_hi};");
        let _ = writeln!(out, "L_K2TC_ST_{idx}:");
    }
    let _ = writeln!(out, "L_K2TC_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

/// Kernel K2-TC-64x64 (Iteration 7): 64×64 CTA Tensor-Core Kronecker Stage 2 (`2×` TC intensity,
/// ZERO transpose on `Z_T`, ZERO global atomics when `p_splits == 1`)!
/// Requires `N1 % 64 == 0 && N2 % 64 == 0 && K1 % 32 == 0`.
/// Grid: `(N2 / 64, N1 / 64, M * p_splits)`, Block: `(128, 1, 1)` (`10 KiB` SRAM!).
fn emit_proc_kron2_tc_64x64_f16w(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_proc_kron2_tc_64x64_f16w(");
    let _ = writeln!(out, "\t.param .u64 p_a,");
    let _ = writeln!(out, "\t.param .u64 p_zt_f16,");
    let _ = writeln!(out, "\t.param .u64 p_y,");
    let _ = writeln!(out, "\t.param .u32 p_m,");
    let _ = writeln!(out, "\t.param .u32 p_n1,");
    let _ = writeln!(out, "\t.param .u32 p_n2,");
    let _ = writeln!(out, "\t.param .u32 p_k1,");
    let _ = writeln!(out, "\t.param .u32 p_p,");
    let _ = writeln!(out, "\t.param .u32 p_p_splits");
    let _ = writeln!(out, ") .maxntid 128, 1, 1 {{");
    let _ = writeln!(out, "\t.shared .align 16 .b16 s_a[2560];"); // 64 * 40 halfs
    let _ = writeln!(out, "\t.shared .align 16 .b16 s_b[2560];");
    let _ = writeln!(out, "\t.reg .pred %p<4>;");
    let _ = writeln!(out, "\t.reg .b32 %rb<8>;");
    let _ = writeln!(out, "\t.reg .u32 %r<40>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<6>;");
    let _ = writeln!(out, "\t.reg .f32 %f<34>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_a];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_zt_f16];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_y];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_n1];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_n2];");
    let _ = writeln!(out, "\tld.param.u32 %r3, [p_k1];");
    let _ = writeln!(out, "\tld.param.u32 %r4, [p_p];");
    let _ = writeln!(out, "\tld.param.u32 %r5, [p_p_splits];");

    let _ = writeln!(out, "\tmov.u32 %r6, %ctaid.z;");
    let _ = writeln!(out, "\tdiv.u32 %r7, %r6, %r5;"); // m_idx
    let _ = writeln!(out, "\trem.u32 %r6, %r6, %r5;"); // split_idx
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r7, %r0;");
    let _ = writeln!(out, "\t@%p0 bra L_K264_EXIT;");

    let _ = writeln!(out, "\tadd.u32 %r8, %r4, %r5;");
    let _ = writeln!(out, "\tsub.u32 %r8, %r8, 1;");
    let _ = writeln!(out, "\tdiv.u32 %r8, %r8, %r5;");
    let _ = writeln!(out, "\tmul.lo.u32 %r9, %r6, %r8;"); // p_start
    let _ = writeln!(out, "\tadd.u32 %r10, %r9, %r8;");
    let _ = writeln!(out, "\tmin.u32 %r10, %r10, %r4;"); // p_end

    let _ = writeln!(out, "\tmov.u32 %r11, %tid.x;");
    let _ = writeln!(out, "\tand.b32 %r12, %r11, 31;"); // lane
    let _ = writeln!(out, "\tshr.u32 %r13, %r11, 5;"); // warp_id
    let _ = writeln!(out, "\tmov.u32 %r14, %ctaid.y;");
    let _ = writeln!(out, "\tshl.b32 %r14, %r14, 6;"); // n1_base
    let _ = writeln!(out, "\tmov.u32 %r15, %ctaid.x;");
    let _ = writeln!(out, "\tshl.b32 %r15, %r15, 6;"); // n2_base
    let _ = writeln!(out, "\tmov.u32 %r16, s_a;");
    let _ = writeln!(out, "\tmov.u32 %r17, s_b;");

    let _ = writeln!(out, "\tshr.u32 %r18, %r13, 1;");
    let _ = writeln!(out, "\tshl.b32 %r18, %r18, 5;"); // warp_m (0, 32)
    let _ = writeln!(out, "\tand.b32 %r19, %r13, 1;");
    let _ = writeln!(out, "\tshl.b32 %r19, %r19, 5;"); // warp_n (0, 32)
    let _ = writeln!(out, "\tshr.u32 %r20, %r12, 2;"); // gid
    let _ = writeln!(out, "\tand.b32 %r21, %r12, 3;");
    let _ = writeln!(out, "\tshl.b32 %r21, %r21, 1;"); // 2*tig

    let _ = writeln!(out, "\tadd.u32 %r22, %r18, %r20;");
    let _ = writeln!(out, "\tmad.lo.u32 %r22, %r22, 40, %r21;");
    let _ = writeln!(out, "\tshl.b32 %r22, %r22, 1;");
    let _ = writeln!(out, "\tadd.u32 %r22, %r16, %r22;"); // r_sa_base

    let _ = writeln!(out, "\tadd.u32 %r23, %r19, %r20;");
    let _ = writeln!(out, "\tmad.lo.u32 %r23, %r23, 40, %r21;");
    let _ = writeln!(out, "\tshl.b32 %r23, %r23, 1;");
    let _ = writeln!(out, "\tadd.u32 %r23, %r17, %r23;"); // r_sb_base

    let _ = writeln!(out, "\tshr.u32 %r24, %r11, 2;"); // ld_row (0..31)
    let _ = writeln!(out, "\tand.b32 %r25, %r11, 3;");
    let _ = writeln!(out, "\tshl.b32 %r25, %r25, 3;"); // ld_col8
    let _ = writeln!(out, "\tmad.lo.u32 %r26, %r24, 40, %r25;");
    let _ = writeln!(out, "\tshl.b32 %r26, %r26, 1;");
    let _ = writeln!(out, "\tadd.u32 %r27, %r17, %r26;"); // &s_b[ld_row][ld_col8]
    let _ = writeln!(out, "\tadd.u32 %r26, %r16, %r26;"); // &s_a[ld_row][ld_col8]
    let _ = writeln!(out, "\tadd.u32 %r28, %r14, %r24;"); // n1_ld0
    let _ = writeln!(out, "\tadd.u32 %r29, %r15, %r24;"); // n2_ld0
    let _ = writeln!(out, "\tmul.lo.u32 %r30, %r2, %r3;"); // N2 * K1
    let _ = writeln!(out, "\tmul.lo.u32 %r31, %r7, %r4;"); // m * P

    for i in 0..32u32 {
        let _ = writeln!(out, "\tmov.f32 %f{i}, 0f00000000;");
    }

    let _ = writeln!(out, "\tmov.u32 %r32, %r9;"); // p_cur
    let _ = writeln!(out, "L_K264_P:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r32, %r10;");
    let _ = writeln!(out, "\t@%p0 bra L_K264_STORE;");
    let _ = writeln!(out, "\tmul.lo.u32 %r33, %r32, %r1;"); // p * N1
    let _ = writeln!(out, "\tadd.u32 %r34, %r31, %r32;");
    let _ = writeln!(out, "\tmul.lo.u32 %r34, %r34, %r30;"); // zt_mp_base

    let _ = writeln!(out, "\tmov.u32 %r35, 0;"); // k1_tile
    let _ = writeln!(out, "L_K264_K1:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r35, %r3;");
    let _ = writeln!(out, "\t@%p0 bra L_K264_PNEXT;");
    let _ = writeln!(out, "\tadd.u32 %r36, %r35, %r25;"); // k1_ld8

    for (row_add, s_off) in [(0u32, 0u32), (32u32, 2560u32)] {
        let _ = writeln!(out, "\tadd.u32 %r37, %r33, %r28;");
        if row_add > 0 {
            let _ = writeln!(out, "\tadd.u32 %r37, %r37, {row_add};");
        }
        let _ = writeln!(out, "\tmad.lo.u32 %r37, %r37, %r3, %r36;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r37, 2;");
        let _ = writeln!(out, "\tadd.u64 %rd3, %rd0, %rd3;");
        let _ = writeln!(
            out,
            "\tld.global.nc.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd3];"
        );
        let _ = writeln!(
            out,
            "\tst.shared.v4.b32 [%r26+{s_off}], {{%rb0, %rb1, %rb2, %rb3}};"
        );

        let _ = writeln!(out, "\tadd.u32 %r38, %r29, {row_add};");
        let _ = writeln!(out, "\tmad.lo.u32 %r37, %r38, %r3, %r34;");
        let _ = writeln!(out, "\tadd.u32 %r37, %r37, %r36;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r37, 2;");
        let _ = writeln!(out, "\tadd.u64 %rd3, %rd1, %rd3;");
        let _ = writeln!(
            out,
            "\tld.global.nc.v4.b32 {{%rb4, %rb5, %rb6, %rb7}}, [%rd3];"
        );
        let _ = writeln!(
            out,
            "\tst.shared.v4.b32 [%r27+{s_off}], {{%rb4, %rb5, %rb6, %rb7}};"
        );
    }

    let _ = writeln!(out, "\tbar.sync 0;");
    emit_tc_m32n32_bk32_s40(out, "%r22", "%r23");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r35, %r35, 32;");
    let _ = writeln!(out, "\tbra L_K264_K1;");
    let _ = writeln!(out, "L_K264_PNEXT:");
    let _ = writeln!(out, "\tadd.u32 %r32, %r32, 1;");
    let _ = writeln!(out, "\tbra L_K264_P;");

    let _ = writeln!(out, "L_K264_STORE:");
    let _ = writeln!(out, "\tmul.lo.u32 %r32, %r7, %r1;"); // m * N1
    let _ = writeln!(out, "\tsetp.eq.u32 %p1, %r5, 1;"); // p_splits == 1 -> ZERO ATOMICS!
    for mb in 0..2u32 {
        for nb in 0..4u32 {
            let f_base = mb * 16 + nb * 4;
            for (p_idx, (df_lo, df_hi, dr_loc)) in
                [(0u32, 1u32, 0u32), (2u32, 3u32, 8u32)].iter().enumerate()
            {
                let dr = mb * 16 + *dr_loc;
                let dc = nb * 8;
                let tag = mb * 8 + nb * 2 + p_idx as u32;
                let _ = writeln!(out, "\tadd.u32 %r33, %r14, %r18;");
                let _ = writeln!(out, "\tadd.u32 %r33, %r33, %r20;");
                if dr > 0 {
                    let _ = writeln!(out, "\tadd.u32 %r33, %r33, {dr};");
                }
                let _ = writeln!(out, "\tadd.u32 %r34, %r15, %r19;");
                let _ = writeln!(out, "\tadd.u32 %r34, %r34, %r21;");
                if dc > 0 {
                    let _ = writeln!(out, "\tadd.u32 %r34, %r34, {dc};");
                }
                let _ = writeln!(out, "\tadd.u32 %r35, %r32, %r33;");
                let _ = writeln!(out, "\tmad.lo.u32 %r35, %r35, %r2, %r34;");
                let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r35, 4;");
                let _ = writeln!(out, "\tadd.u64 %rd3, %rd2, %rd3;");
                let _ = writeln!(out, "\t@!%p1 bra L_K264_AT_{tag};");
                let _ = writeln!(out, "\tld.global.v2.f32 {{%f32, %f33}}, [%rd3];");
                let _ = writeln!(out, "\tadd.f32 %f32, %f32, %f{};", f_base + df_lo);
                let _ = writeln!(out, "\tadd.f32 %f33, %f33, %f{};", f_base + df_hi);
                let _ = writeln!(out, "\tst.global.v2.f32 [%rd3], {{%f32, %f33}};");
                let _ = writeln!(out, "\tbra L_K264_DN_{tag};");
                let _ = writeln!(out, "L_K264_AT_{tag}:");
                let _ = writeln!(out, "\tred.global.add.f32 [%rd3], %f{};", f_base + df_lo);
                let _ = writeln!(out, "\tred.global.add.f32 [%rd3+4], %f{};", f_base + df_hi);
                let _ = writeln!(out, "L_K264_DN_{tag}:");
            }
        }
    }
    let _ = writeln!(out, "L_K264_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

/// Kernel K2-F32 (exact FP32 training/gradcheck).
fn emit_proc_kron2_f32(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_proc_kron2_f32(");
    let _ = writeln!(out, "\t.param .u64 p_a,");
    let _ = writeln!(out, "\t.param .u64 p_z,");
    let _ = writeln!(out, "\t.param .u64 p_y,");
    let _ = writeln!(out, "\t.param .u32 p_m,");
    let _ = writeln!(out, "\t.param .u32 p_n1,");
    let _ = writeln!(out, "\t.param .u32 p_n2,");
    let _ = writeln!(out, "\t.param .u32 p_k1,");
    let _ = writeln!(out, "\t.param .u32 p_p");
    let _ = writeln!(out, ") .maxntid 128, 1, 1 {{");
    let _ = writeln!(out, "\t.reg .pred %p<6>;");
    let _ = writeln!(out, "\t.reg .u32 %r<24>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<8>;");
    let _ = writeln!(out, "\t.reg .f32 %f<8>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_a];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_z];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_y];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_n1];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_n2];");
    let _ = writeln!(out, "\tld.param.u32 %r3, [p_k1];");
    let _ = writeln!(out, "\tld.param.u32 %r4, [p_p];");

    let _ = writeln!(out, "\tmul.lo.u32 %r5, %r1, %r2;");
    let _ = writeln!(out, "\tmov.u32 %r6, %tid.x;");
    let _ = writeln!(out, "\tmov.u32 %r7, %ctaid.x;");
    let _ = writeln!(out, "\tmad.lo.u32 %r7, %r7, 128, %r6;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r7, %r5;");
    let _ = writeln!(out, "\t@%p0 bra L_K2F_EXIT;");
    let _ = writeln!(out, "\tmov.u32 %r8, %ctaid.y;");
    let _ = writeln!(out, "\tshl.b32 %r8, %r8, 2;");
    let _ = writeln!(out, "\tdiv.u32 %r9, %r7, %r2;");
    let _ = writeln!(out, "\trem.u32 %r10, %r7, %r2;");
    let _ = writeln!(out, "\tmul.lo.u32 %r11, %r3, %r2;");
    let _ = writeln!(out, "\tmul.lo.u32 %r12, %r4, %r11;");

    for ms in 0..4u32 {
        let _ = writeln!(out, "\tmov.f32 %f{ms}, 0f00000000;");
        let _ = writeln!(out, "\tadd.u32 %r13, %r8, {ms};");
        let _ = writeln!(out, "\tsetp.lt.u32 %p{ms}, %r13, %r0;");
    }

    let _ = writeln!(out, "\tmov.u32 %r14, 0;");
    let _ = writeln!(out, "L_K2F_P:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p4, %r14, %r4;");
    let _ = writeln!(out, "\t@%p4 bra L_K2F_ST;");
    let _ = writeln!(out, "\tmad.lo.u32 %r15, %r14, %r1, %r9;");
    let _ = writeln!(out, "\tmul.lo.u32 %r15, %r15, %r3;");
    let _ = writeln!(out, "\tmad.lo.u32 %r16, %r14, %r11, %r10;");
    let _ = writeln!(out, "\tmov.u32 %r17, 0;");
    let _ = writeln!(out, "L_K2F_K1:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p5, %r17, %r3;");
    let _ = writeln!(out, "\t@%p5 bra L_K2F_PNEXT;");
    let _ = writeln!(out, "\tadd.u32 %r18, %r15, %r17;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r18, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd0, %rd3;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f4, [%rd3];");
    let _ = writeln!(out, "\tmad.lo.u32 %r19, %r17, %r2, %r16;");
    for ms in 0..4u32 {
        let _ = writeln!(out, "\t@!%p{ms} bra L_K2F_MS_{ms};");
        let _ = writeln!(out, "\tadd.u32 %r20, %r8, {ms};");
        let _ = writeln!(out, "\tmad.lo.u32 %r21, %r20, %r12, %r19;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r21, 4;");
        let _ = writeln!(out, "\tadd.u64 %rd4, %rd1, %rd4;");
        let _ = writeln!(out, "\tld.global.nc.f32 %f5, [%rd4];");
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f4, %f5, %f{ms};");
        let _ = writeln!(out, "L_K2F_MS_{ms}:");
    }
    let _ = writeln!(out, "\tadd.u32 %r17, %r17, 1;");
    let _ = writeln!(out, "\tbra L_K2F_K1;");
    let _ = writeln!(out, "L_K2F_PNEXT:");
    let _ = writeln!(out, "\tadd.u32 %r14, %r14, 1;");
    let _ = writeln!(out, "\tbra L_K2F_P;");

    let _ = writeln!(out, "L_K2F_ST:");
    for ms in 0..4u32 {
        let _ = writeln!(out, "\t@!%p{ms} bra L_K2F_EXIT;");
        let _ = writeln!(out, "\tadd.u32 %r14, %r8, {ms};");
        let _ = writeln!(out, "\tmad.lo.u32 %r15, %r14, %r5, %r7;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r15, 4;");
        let _ = writeln!(out, "\tadd.u64 %rd3, %rd2, %rd3;");
        let _ = writeln!(out, "\tred.global.add.f32 [%rd3], %f{ms};");
    }
    let _ = writeln!(out, "L_K2F_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

/// Kernel LR-V-V8 (Iteration 5, FP16 weights, `R % 8 == 0`, `M_SUB = 4`): 128-bit `ld.global.nc.v4.b32` (`8` FP16s/load!).
/// `Grid = (R.div_ceil(64), K.div_ceil(k_chunk), M.div_ceil(4))`, `Block = (128, 1, 1)` (`16` K-workers Ã— `8` vec8 R-cols!).
fn emit_proc_lr_v_v8_f16w(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_proc_lr_v_v8_f16w(");
    let _ = writeln!(out, "\t.param .u64 p_x,");
    let _ = writeln!(out, "\t.param .u64 p_v,");
    let _ = writeln!(out, "\t.param .u64 p_h,");
    let _ = writeln!(out, "\t.param .u32 p_m,");
    let _ = writeln!(out, "\t.param .u32 p_k,");
    let _ = writeln!(out, "\t.param .u32 p_r,");
    let _ = writeln!(out, "\t.param .u32 p_k_chunk");
    let _ = writeln!(out, ") .maxntid 128, 1, 1 {{");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_red[1024];");
    let _ = writeln!(out, "\t.reg .pred %p<7>;");
    let _ = writeln!(out, "\t.reg .b16 %h<8>;");
    let _ = writeln!(out, "\t.reg .b32 %rb<4>;");
    let _ = writeln!(out, "\t.reg .u32 %r<20>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<6>;");
    let _ = writeln!(out, "\t.reg .f32 %f<42>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_v];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_h];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_k];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_r];");
    let _ = writeln!(out, "\tld.param.u32 %r3, [p_k_chunk];");

    let _ = writeln!(out, "\tmov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "\tand.b32 %r5, %r4, 7;"); // tr
    let _ = writeln!(out, "\tshr.u32 %r6, %r4, 3;"); // tk (0..15)
    let _ = writeln!(out, "\tmov.u32 %r7, %ctaid.x;");
    let _ = writeln!(out, "\tshl.b32 %r7, %r7, 6;"); // r_base
    let _ = writeln!(out, "\tshl.b32 %r8, %r5, 3;"); // tr * 8
    let _ = writeln!(out, "\tadd.u32 %r9, %r7, %r8;"); // r_g
    let _ = writeln!(out, "\tmov.u32 %r10, %ctaid.y;");
    let _ = writeln!(out, "\tmul.lo.u32 %r10, %r10, %r3;");
    let _ = writeln!(out, "\tadd.u32 %r11, %r10, %r3;");
    let _ = writeln!(out, "\tmin.u32 %r11, %r11, %r1;");
    let _ = writeln!(out, "\tmov.u32 %r12, %ctaid.z;");
    let _ = writeln!(out, "\tshl.b32 %r12, %r12, 2;"); // m_base = ctaid.z * 4
    let _ = writeln!(out, "\tmov.u32 %r13, s_red;");

    for ms in 0..4u32 {
        let _ = writeln!(out, "\tadd.u32 %r14, %r12, {ms};");
        let _ = writeln!(out, "\tsetp.lt.u32 %p{ms}, %r14, %r0;");
    }
    let _ = writeln!(out, "\tsetp.lt.u32 %p4, %r9, %r2;");

    for i in 0..32 {
        let _ = writeln!(out, "\tmov.f32 %f{i}, 0f00000000;");
    }

    let _ = writeln!(out, "\t@!%p4 bra L_LRV8_RED;");
    let _ = writeln!(out, "\tadd.u32 %r15, %r10, %r6;");
    let _ = writeln!(out, "L_LRV8_LOOP:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p5, %r15, %r11;");
    let _ = writeln!(out, "\t@%p5 bra L_LRV8_RED;");
    let _ = writeln!(out, "\tmad.lo.u32 %r16, %r15, %r2, %r9;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r16, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd1, %rd3;");
    let _ = writeln!(
        out,
        "\tld.global.nc.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd3];"
    );
    let _ = writeln!(out, "\tmov.b32 {{%h0, %h1}}, %rb0;");
    let _ = writeln!(out, "\tmov.b32 {{%h2, %h3}}, %rb1;");
    let _ = writeln!(out, "\tmov.b32 {{%h4, %h5}}, %rb2;");
    let _ = writeln!(out, "\tmov.b32 {{%h6, %h7}}, %rb3;");
    for j in 0..8u32 {
        let _ = writeln!(out, "\tcvt.f32.f16 %f{}, %h{j};", 32 + j);
    }
    for ms in 0..4u32 {
        let base = ms * 8;
        if ms > 0 {
            let _ = writeln!(out, "\t@!%p{ms} bra L_LRV8_NEXT;");
        }
        let _ = writeln!(out, "\tadd.u32 %r17, %r12, {ms};");
        let _ = writeln!(out, "\tmad.lo.u32 %r16, %r17, %r1, %r15;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd4, %r16, 4;");
        let _ = writeln!(out, "\tadd.u64 %rd4, %rd0, %rd4;");
        let _ = writeln!(out, "\tld.global.nc.f32 %f40, [%rd4];");
        for j in 0..8u32 {
            let _ = writeln!(
                out,
                "\tfma.rn.f32 %f{}, %f40, %f{}, %f{};",
                base + j,
                32 + j,
                base + j
            );
        }
    }
    let _ = writeln!(out, "L_LRV8_NEXT:");
    let _ = writeln!(out, "\tadd.u32 %r15, %r15, 16;");
    let _ = writeln!(out, "\tbra L_LRV8_LOOP;");

    let _ = writeln!(out, "L_LRV8_RED:");
    // Reduce 4 tk_loc rows inside each warp via 2 butterfly shuffles (off=16, 8), then sum 4 warps in s_red!
    let _ = writeln!(out, "\tshr.u32 %r15, %r4, 5;"); // warp_id (0..3)
    let _ = writeln!(out, "\tand.b32 %r16, %r6, 3;"); // tk_loc (0..3)
    let _ = writeln!(out, "\tsetp.eq.u32 %p5, %r16, 0;"); // warp leader for this tr
    for ms in 0..4u32 {
        let fbase = ms * 8;
        let _ = writeln!(out, "\t@!%p{ms} bra L_LRV8_EXIT;");
        for j in 0..8u32 {
            let f = fbase + j;
            let _ = writeln!(out, "\tshfl.sync.bfly.b32 %f40, %f{f}, 16, 31, 0xffffffff;");
            let _ = writeln!(out, "\tadd.f32 %f{f}, %f{f}, %f40;");
            let _ = writeln!(out, "\tshfl.sync.bfly.b32 %f40, %f{f}, 8, 31, 0xffffffff;");
            let _ = writeln!(out, "\tadd.f32 %f{f}, %f{f}, %f40;");
        }
        let _ = writeln!(out, "\t@!%p5 bra L_LRV8_WSK_{ms};");
        let _ = writeln!(out, "\tmad.lo.u32 %r17, %r15, 68, %r8;"); // padded stride 68 (0 bank conflicts!)
        let _ = writeln!(out, "\tshl.b32 %r17, %r17, 2;");
        let _ = writeln!(out, "\tadd.u32 %r17, %r13, %r17;");
        let _ = writeln!(
            out,
            "\tst.shared.v4.f32 [%r17], {{%f{fbase}, %f{}, %f{}, %f{}}};",
            fbase + 1,
            fbase + 2,
            fbase + 3
        );
        let _ = writeln!(
            out,
            "\tst.shared.v4.f32 [%r17+16], {{%f{}, %f{}, %f{}, %f{}}};",
            fbase + 4,
            fbase + 5,
            fbase + 6,
            fbase + 7
        );
        let _ = writeln!(out, "L_LRV8_WSK_{ms}:");
        let _ = writeln!(out, "\tbar.sync 0;");
        let _ = writeln!(out, "\tsetp.ge.u32 %p6, %r4, 64;");
        let _ = writeln!(out, "\t@%p6 bra L_LRV8_MN_{ms};");
        let _ = writeln!(out, "\tadd.u32 %r17, %r7, %r4;");
        let _ = writeln!(out, "\tsetp.ge.u32 %p6, %r17, %r2;");
        let _ = writeln!(out, "\t@%p6 bra L_LRV8_MN_{ms};");
        let _ = writeln!(out, "\tmov.f32 %f40, 0f00000000;");
        let _ = writeln!(out, "\tshl.b32 %r18, %r4, 2;");
        let _ = writeln!(out, "\tadd.u32 %r18, %r13, %r18;");
        for w in 0..4u32 {
            let off = w * 272; // 68 * 4 bytes
            let _ = writeln!(out, "\tld.shared.f32 %f41, [%r18+{off}];");
            let _ = writeln!(out, "\tadd.f32 %f40, %f40, %f41;");
        }
        let _ = writeln!(out, "\tadd.u32 %r19, %r12, {ms};");
        let _ = writeln!(out, "\tmad.lo.u32 %r19, %r19, %r2, %r17;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r19, 4;");
        let _ = writeln!(out, "\tadd.u64 %rd3, %rd2, %rd3;");
        let _ = writeln!(out, "\tred.global.add.f32 [%rd3], %f40;");
        let _ = writeln!(out, "L_LRV8_MN_{ms}:");
        let _ = writeln!(out, "\tbar.sync 0;");
    }
    let _ = writeln!(out, "L_LRV8_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

/// Kernel LR-V-F32 (exact FP32 training/gradcheck).
fn emit_proc_lr_v_f32(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_proc_lr_v_f32(");
    let _ = writeln!(out, "\t.param .u64 p_x,");
    let _ = writeln!(out, "\t.param .u64 p_v,");
    let _ = writeln!(out, "\t.param .u64 p_h,");
    let _ = writeln!(out, "\t.param .u32 p_m,");
    let _ = writeln!(out, "\t.param .u32 p_k,");
    let _ = writeln!(out, "\t.param .u32 p_r,");
    let _ = writeln!(out, "\t.param .u32 p_k_chunk");
    let _ = writeln!(out, ") .maxntid 32, 1, 1 {{");
    let _ = writeln!(out, "\t.reg .pred %p<6>;");
    let _ = writeln!(out, "\t.reg .u32 %r<16>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<6>;");
    let _ = writeln!(out, "\t.reg .f32 %f<12>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_v];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_h];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_k];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_r];");
    let _ = writeln!(out, "\tld.param.u32 %r3, [p_k_chunk];");

    let _ = writeln!(out, "\tmov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "\tmov.u32 %r5, %ctaid.x;");
    let _ = writeln!(out, "\tmad.lo.u32 %r5, %r5, 32, %r4;");
    let _ = writeln!(out, "\tmov.u32 %r6, %ctaid.y;");
    let _ = writeln!(out, "\tmul.lo.u32 %r6, %r6, %r3;");
    let _ = writeln!(out, "\tadd.u32 %r7, %r6, %r3;");
    let _ = writeln!(out, "\tmin.u32 %r7, %r7, %r1;");
    let _ = writeln!(out, "\tmov.u32 %r8, %ctaid.z;");
    let _ = writeln!(out, "\tshl.b32 %r8, %r8, 2;");

    for ms in 0..4u32 {
        let _ = writeln!(out, "\tmov.f32 %f{ms}, 0f00000000;");
        let _ = writeln!(out, "\tadd.u32 %r9, %r8, {ms};");
        let _ = writeln!(out, "\tsetp.lt.u32 %p{ms}, %r9, %r0;");
    }
    let _ = writeln!(out, "\tsetp.lt.u32 %p4, %r5, %r2;");

    let _ = writeln!(out, "\tmov.u32 %r9, %r6;");
    let _ = writeln!(out, "L_LRVF_LOOP:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p5, %r9, %r7;");
    let _ = writeln!(out, "\t@%p5 bra L_LRVF_DONE;");
    let _ = writeln!(out, "\tadd.u32 %r10, %r9, %r4;");
    let _ = writeln!(out, "\tsetp.lt.u32 %p5, %r10, %r7;");
    for ms in 0..4u32 {
        let reg = 4 + ms;
        let _ = writeln!(out, "\tmov.f32 %f{reg}, 0f00000000;");
        let _ = writeln!(out, "\t@!%p{ms} bra L_LRVF_LX_{ms};");
        let _ = writeln!(out, "\t@!%p5 bra L_LRVF_LX_{ms};");
        let _ = writeln!(out, "\tadd.u32 %r11, %r8, {ms};");
        let _ = writeln!(out, "\tmad.lo.u32 %r12, %r11, %r1, %r10;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r12, 4;");
        let _ = writeln!(out, "\tadd.u64 %rd3, %rd0, %rd3;");
        let _ = writeln!(out, "\tld.global.nc.f32 %f{reg}, [%rd3];");
        let _ = writeln!(out, "L_LRVF_LX_{ms}:");
    }
    let _ = writeln!(out, "\tsub.u32 %r11, %r7, %r9;");
    let _ = writeln!(out, "\tmin.u32 %r11, %r11, 32;");
    let _ = writeln!(out, "\tmov.u32 %r12, 0;");
    let _ = writeln!(out, "L_LRVF_J:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p5, %r12, %r11;");
    let _ = writeln!(out, "\t@%p5 bra L_LRVF_NEXT;");
    let _ = writeln!(out, "\tmov.f32 %f8, 0f00000000;");
    let _ = writeln!(out, "\t@!%p4 bra L_LRVF_LV;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r9, %r12;");
    let _ = writeln!(out, "\tmad.lo.u32 %r14, %r13, %r2, %r5;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r14, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd1, %rd3;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f8, [%rd3];");
    let _ = writeln!(out, "L_LRVF_LV:");
    for ms in 0..4u32 {
        let reg = 4 + ms;
        if ms > 0 {
            let _ = writeln!(out, "\t@!%p{ms} bra L_LRVF_JD;");
        }
        let _ = writeln!(
            out,
            "\tshfl.sync.idx.b32 %f9, %f{reg}, %r12, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "\tfma.rn.f32 %f{ms}, %f9, %f8, %f{ms};");
    }
    let _ = writeln!(out, "L_LRVF_JD:");
    let _ = writeln!(out, "\tadd.u32 %r12, %r12, 1;");
    let _ = writeln!(out, "\tbra L_LRVF_J;");
    let _ = writeln!(out, "L_LRVF_NEXT:");
    let _ = writeln!(out, "\tadd.u32 %r9, %r9, 32;");
    let _ = writeln!(out, "\tbra L_LRVF_LOOP;");
    let _ = writeln!(out, "L_LRVF_DONE:");
    let _ = writeln!(out, "\t@!%p4 bra L_LRVF_EXIT;");
    for ms in 0..4u32 {
        let _ = writeln!(out, "\t@!%p{ms} bra L_LRVF_EXIT;");
        let _ = writeln!(out, "\tadd.u32 %r11, %r8, {ms};");
        let _ = writeln!(out, "\tmad.lo.u32 %r12, %r11, %r2, %r5;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r12, 4;");
        let _ = writeln!(out, "\tadd.u64 %rd3, %rd2, %rd3;");
        let _ = writeln!(out, "\tred.global.add.f32 [%rd3], %f{ms};");
    }
    let _ = writeln!(out, "L_LRVF_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procedural_gemm_ptx_verifies_on_all_6_sm_targets() {
        for target in [
            PtxTarget::Sm75,
            PtxTarget::Sm80,
            PtxTarget::Sm89,
            PtxTarget::Sm90,
            PtxTarget::Sm90a,
            PtxTarget::Sm100a,
        ] {
            let ptx = emit_procedural_gemm_only_ptx(target).expect("emit procedural PTX");
            assert!(ptx.contains("strata_rt_proc_kron1_tc_f16w"));
            assert!(ptx.contains("strata_rt_proc_kron1_tc_64x64_f16w"));
            assert!(ptx.contains("strata_rt_proc_kron2_tc_f16w"));
            assert!(ptx.contains("strata_rt_proc_kron2_tc_64x64_f16w"));
            assert!(ptx.contains("strata_rt_proc_lr_v_v8_f16w"));
            assert!(ptx.contains("strata_rt_proc_hash_build_lut_m4_f16w"));
            assert!(ptx.contains("strata_rt_proc_fused_lrv_hash_build_m4_f16w"));
            assert!(ptx.contains("strata_rt_proc_fused_lru_hash_m4_f16w"));
            assert!(ptx.contains("strata_rt_proc_hash_bwd_ghash_dx_f32"));
            assert!(ptx.contains("strata_rt_proc_hash_bwd_dtheta_f32"));
        }
    }
}
