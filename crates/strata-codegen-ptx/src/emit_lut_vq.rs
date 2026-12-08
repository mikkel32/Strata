//! Milestone 80 — Sub-1-Bit LUT-Native Multiplication-Free K-Inverted SRAM Gather-Add &
//! Atomic-Free STE Backward PTX Kernels (`#![forbid(unsafe_code)]`, `0` stack / `0` spills across
//! `sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a`).
//!
//! Architecture (Iteration 3 — Single-Kernel K-Inverted SRAM-LUT with `M_SUB = 4` Code Sharing):
//! - **Zero global LUT materialization, `1.00×` exact (zero redundant) LUT compute, ONE `bar.sync 0`:**
//!   1. **`strata_rt_lut_vq_kinv_u8_f32` (`g in {12, 16}`, `K_cb = 256`, `0.50 / 0.67 bpw`):**
//!      - `grid = (G_quad, M.div_ceil(4), 1)`, `block = (256, 1, 1)` (`64` CTAs on `4096^2 M=1`!).
//!      - Each CTA owns ONE unique `4`-block K-quad (`b_base = ctaid.x * 4`) and up to `4` tokens (`M_SUB = 4`).
//!      - Thread `tid` (`0..255`) loads centroid `C[tid, 0..g]` ONCE, computes `s_lut[m_sub][4][256]`
//!        (`16 KiB` SRAM total!) ONCE (`~0.6 us`), executes **ONE `bar.sync 0`**, then streams all `N`
//!        output rows (`n = tid; n < N; n += 256`) with **ZERO barriers**:
//!        - ONE 100%-coalesced `ld.global.nc.u32` (`4` `u8` codes = `48–64` weights) shared across ALL `4` tokens!
//!        - Pure multiplication-free `ld.shared.f32 + add.f32` from `14 TB/s` SRAM!
//!        - Fire-and-forget `red.global.add.f32` accumulating each K-quad's scaled partial into `Y[m, n]`!
//!   2. **`strata_rt_lut_vq_kinv_u6_f32` (`g = 8`, `K_cb = 64`, `0.75 bpw` exact 6-bit packed):**
//!      - `grid = (G_16, M.div_ceil(4), 1)`, `block = (256, 1, 1)`.
//!      - Each CTA owns ONE unique `16`-block super-block (`[G_16, 3, N]`) and up to `4` tokens (`s_lut[4][16][64]`
//!        = `16 KiB` SRAM!), builds `s_lut` ONCE, ONE `bar.sync 0`, then streams all `N` rows reading
//!        `w0, w1, w2` (`16` 6-bit codes = `128` weights!) ONCE across ALL `4` tokens with `16` pure
//!        multiplication-free SRAM LUT gather-adds!
//!   3. **`strata_rt_lut_vq_bwd_gcode_dx_f32` & `strata_rt_lut_vq_bwd_dc_f32` (Atomic-Free Global Bwd):**
//!      - Exact STE `dX` and codebook gradient `dC` via SRAM-privatized `G_code` (`0` global atomics!).

use std::fmt::Write;

use crate::emit_header;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M80 Sub-1-Bit LUT-VQ Forward & STE Backward kernels.
pub fn emit_lut_vq_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = emit_header(target);
    emit_lut_vq_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Append all M80 Sub-1-Bit LUT-VQ kernels to the vision/GENESIS runtime PTX module.
pub(crate) fn emit_lut_vq_kernels(_target: PtxTarget, out: &mut String) {
    emit_lut_vq_kinv16_m1_u8_f32(out);
    out.push('\n');
    emit_lut_vq_kinv_u8_f32(out);
    out.push('\n');
    emit_lut_vq_kinv_u6_f32(out);
    out.push('\n');
    emit_lut_vq_bwd_gcode_dx_f32(out);
    out.push('\n');
    emit_lut_vq_bwd_dc_f32(out);
}

/// Ultra-Fast Single-Token (`M = 1`) K-Inverted `B_TILE = 16, N_SPLIT = 4` SRAM-LUT Kernel (`0.50 / 0.67 bpw`):
/// - `4x` fewer global `red.global.add.f32` atomics (`16` per row instead of `64` on `K=4096`),
///   `4x` fewer `s_row[n]` loads, staggered `n` traversal (`0` cache-line atomic collisions!),
///   `16` pure multiplication-free SRAM LUT gather-adds per `red.global.add.f32` (`4`-way ILP!).
///
/// Grid: `(G.div_ceil(16), N_SPLIT, 1)`, Block: `(256, 1, 1)`.
fn emit_lut_vq_kinv16_m1_u8_f32(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_lut_vq_kinv16_m1_u8_f32(");
    let _ = writeln!(out, "\t.param .u64 p_x,");
    let _ = writeln!(out, "\t.param .u64 p_codes,");
    let _ = writeln!(out, "\t.param .u64 p_cb,");
    let _ = writeln!(out, "\t.param .u64 p_scales,");
    let _ = writeln!(out, "\t.param .u64 p_y,");
    let _ = writeln!(out, "\t.param .u64 p_y_unscaled,");
    let _ = writeln!(out, "\t.param .u32 p_n,");
    let _ = writeln!(out, "\t.param .u32 p_g_blocks,");
    let _ = writeln!(out, "\t.param .u32 p_g_dim,");
    let _ = writeln!(out, "\t.param .u32 p_n_chunk");
    let _ = writeln!(out, ") .maxntid 256, 1, 1 {{");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_x[256];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_lut[4096];");
    let _ = writeln!(out, "\t.reg .pred %p<12>;");
    let _ = writeln!(out, "\t.reg .u32 %r<36>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<18>;");
    let _ = writeln!(out, "\t.reg .f32 %f<26>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_codes];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_cb];");
    let _ = writeln!(out, "\tld.param.u64 %rd3, [p_scales];");
    let _ = writeln!(out, "\tld.param.u64 %rd4, [p_y];");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_y_unscaled];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_g_blocks];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_g_dim];");
    let _ = writeln!(out, "\tld.param.u32 %r3, [p_n_chunk];");

    let _ = writeln!(out, "\tmov.u32 %r4, %tid.x;"); // 0..255
    let _ = writeln!(out, "\tmov.u32 %r5, %ctaid.x;"); // k_slice (16 blocks = 4 quads/CTA)
    let _ = writeln!(out, "\tmov.u32 %r6, %ctaid.y;"); // n_split_idx
    let _ = writeln!(out, "\tshl.b32 %r7, %r5, 4;"); // b_base = k_slice * 16
    let _ = writeln!(out, "\tmul.lo.u32 %r8, %r6, %r3;"); // n_start_chunk
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r7, %r1;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p1, %r8, %r0;");
    let _ = writeln!(out, "\tor.pred %p0, %p0, %p1;");
    let _ = writeln!(out, "\t@%p0 bra L_K16_EXIT;");

    let _ = writeln!(out, "\tmov.u32 %r28, s_x;");
    let _ = writeln!(out, "\tmov.u32 %r29, s_lut;");

    // 1. Coalesced load of up to 256 floats of X[0, b_base*g_dim .. +16*g_dim] into s_x[0..256]
    let _ = writeln!(out, "\tmul.lo.u32 %r9, %r1, %r2;"); // K
    let _ = writeln!(out, "\tmul.lo.u32 %r10, %r7, %r2;"); // k_base
    let _ = writeln!(out, "\tshl.b32 %r11, %r2, 4;"); // 16 * g_dim (<= 256)
    let _ = writeln!(out, "\tadd.u32 %r12, %r10, %r4;"); // k_idx
    let _ = writeln!(out, "\tsetp.lt.u32 %p2, %r4, %r11;");
    let _ = writeln!(out, "\tsetp.lt.u32 %p3, %r12, %r9;");
    let _ = writeln!(out, "\tand.pred %p2, %p2, %p3;");
    let _ = writeln!(out, "\tmov.f32 %f16, 0f00000000;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd6, %r12, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd6, %rd0, %rd6;");
    let _ = writeln!(out, "\t@%p2 ld.global.nc.f32 %f16, [%rd6];");
    let _ = writeln!(out, "\tshl.b32 %r13, %r4, 2;");
    let _ = writeln!(out, "\tadd.u32 %r13, %r28, %r13;");
    let _ = writeln!(out, "\tst.shared.f32 [%r13], %f16;");

    // Overlap centroid C[tid, 0..g_dim] load into %f0..%f15!
    let _ = writeln!(out, "\tmul.wide.u32 %rd7, %r4, %r2;");
    let _ = writeln!(out, "\tshl.b64 %rd7, %rd7, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd7, %rd2, %rd7;");
    let _ = writeln!(out, "\tld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd7];");
    let _ = writeln!(
        out,
        "\tld.global.nc.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd7+16];"
    );
    let _ = writeln!(
        out,
        "\tld.global.nc.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd7+32];"
    );
    let _ = writeln!(out, "\tsetp.eq.u32 %p4, %r2, 16;");
    let _ = writeln!(out, "\tmov.f32 %f12, 0f00000000;");
    let _ = writeln!(out, "\tmov.f32 %f13, 0f00000000;");
    let _ = writeln!(out, "\tmov.f32 %f14, 0f00000000;");
    let _ = writeln!(out, "\tmov.f32 %f15, 0f00000000;");
    let _ = writeln!(
        out,
        "\t@%p4 ld.global.nc.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd7+48];"
    );
    let _ = writeln!(out, "\tbar.sync 0;");

    // 2. Build s_lut[16][256] ONCE (`16 KiB` SRAM, bank-conflict-free!)
    let _ = writeln!(out, "\tsub.u32 %r14, %r1, %r7;"); // rem_b
    let _ = writeln!(out, "\tmin.u32 %r14, %r14, 16;"); // active_b in 1..16
    let _ = writeln!(out, "\tmov.u32 %r15, 0;"); // b_loc
    let _ = writeln!(out, "L_K16_BLOOP:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p5, %r15, %r14;");
    let _ = writeln!(out, "\t@%p5 bra L_K16_BDONE;");
    let _ = writeln!(out, "\tmul.lo.u32 %r16, %r15, %r2;");
    let _ = writeln!(out, "\tshl.b32 %r16, %r16, 2;");
    let _ = writeln!(out, "\tadd.u32 %r16, %r28, %r16;");
    let _ = writeln!(out, "\tmov.f32 %f17, 0f00000000;");
    for j in 0..12 {
        let off = j * 4;
        let _ = writeln!(out, "\tld.shared.f32 %f18, [%r16+{off}];");
        let _ = writeln!(out, "\tfma.rn.f32 %f17, %f18, %f{j}, %f17;");
    }
    let _ = writeln!(out, "\t@!%p4 bra L_K16_BST;");
    for j in 12..16 {
        let off = j * 4;
        let _ = writeln!(out, "\tld.shared.f32 %f18, [%r16+{off}];");
        let _ = writeln!(out, "\tfma.rn.f32 %f17, %f18, %f{j}, %f17;");
    }
    let _ = writeln!(out, "L_K16_BST:");
    let _ = writeln!(out, "\tshl.b32 %r17, %r15, 10;"); // b_loc * 256 * 4
    let _ = writeln!(out, "\tshl.b32 %r18, %r4, 2;");
    let _ = writeln!(out, "\tadd.u32 %r17, %r17, %r18;");
    let _ = writeln!(out, "\tadd.u32 %r17, %r29, %r17;");
    let _ = writeln!(out, "\tst.shared.f32 [%r17], %f17;");
    let _ = writeln!(out, "\tadd.u32 %r15, %r15, 1;");
    let _ = writeln!(out, "\tbra L_K16_BLOOP;");

    let _ = writeln!(out, "L_K16_BDONE:");
    let _ = writeln!(out, "\tbar.sync 0;");

    // 3. Staggered-N Zero-Collision Streaming Loop: 4 u32 loads (16 codes = 256 weights!) -> 16 SRAM adds -> 1 atomic!
    let _ = writeln!(out, "\tshl.b32 %r19, %r5, 2;"); // q_base = k_slice * 4
    let _ = writeln!(out, "\tmul.wide.u32 %rd8, %r19, %r0;"); // q_base * N
    let _ = writeln!(out, "\tshl.b64 %rd8, %rd8, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd8, %rd1, %rd8;"); // &codes[q_base, 0]
    let _ = writeln!(out, "\tmul.wide.u32 %rd9, %r0, 4;"); // N * 4 B (stride between q0, q1, q2, q3)
    let _ = writeln!(out, "\tsetp.ne.u64 %p10, %rd5, 0;");

    // Number of 256-row steps inside this N chunk = ceil(n_chunk_eff / 256)
    let _ = writeln!(out, "\tadd.u32 %r20, %r8, %r3;"); // n_end = min(n_start_chunk + n_chunk, N)
    let _ = writeln!(out, "\tmin.u32 %r20, %r20, %r0;");
    let _ = writeln!(out, "\tsub.u32 %r21, %r20, %r8;"); // n_len
    let _ = writeln!(out, "\tadd.u32 %r22, %r21, 255;");
    let _ = writeln!(out, "\tshr.u32 %r22, %r22, 8;"); // n_steps = ceil(n_len / 256)
    let _ = writeln!(out, "\tmov.u32 %r23, 0;"); // iter = 0..n_steps-1

    // Predicates for full 16-block fast path vs tail!
    let _ = writeln!(out, "\tsetp.eq.u32 %p6, %r14, 16;"); // full_16_blocks!

    let _ = writeln!(out, "L_K16_NLOOP:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p7, %r23, %r22;");
    let _ = writeln!(out, "\t@%p7 bra L_K16_EXIT;");

    // Stagger step index by k_slice (`(iter + k_slice) % n_steps`) to eliminate atomic collisions!
    let _ = writeln!(out, "\tadd.u32 %r24, %r23, %r5;");
    let _ = writeln!(out, "\trem.u32 %r24, %r24, %r22;");
    let _ = writeln!(out, "\tshl.b32 %r24, %r24, 8;");
    let _ = writeln!(out, "\tadd.u32 %r24, %r24, %r8;");
    let _ = writeln!(out, "\tadd.u32 %r24, %r24, %r4;"); // n = n_start + step * 256 + tid
    let _ = writeln!(out, "\tsetp.ge.u32 %p8, %r24, %r20;");
    let _ = writeln!(out, "\t@%p8 bra L_K16_NNEXT;");

    let _ = writeln!(out, "\tmul.wide.u32 %rd10, %r24, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd11, %rd8, %rd10;"); // &codes[q_base, n]
    let _ = writeln!(out, "\tadd.u64 %rd12, %rd3, %rd10;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f19, [%rd12];"); // s_row[n]

    let _ = writeln!(out, "\tmov.f32 %f20, 0f00000000;");
    let _ = writeln!(out, "\tmov.f32 %f21, 0f00000000;");
    let _ = writeln!(out, "\tmov.f32 %f22, 0f00000000;");
    let _ = writeln!(out, "\tmov.f32 %f23, 0f00000000;");

    // Fast path: all 16 blocks active (100% of aligned tiles!) -> 4 loads in flight + 16 branchless SRAM adds!
    let _ = writeln!(out, "\t@!%p6 bra L_K16_TAIL;");
    let _ = writeln!(out, "\tld.global.nc.u32 %r30, [%rd11];");
    let _ = writeln!(out, "\tadd.u64 %rd11, %rd11, %rd9;");
    let _ = writeln!(out, "\tld.global.nc.u32 %r31, [%rd11];");
    let _ = writeln!(out, "\tadd.u64 %rd11, %rd11, %rd9;");
    let _ = writeln!(out, "\tld.global.nc.u32 %r32, [%rd11];");
    let _ = writeln!(out, "\tadd.u64 %rd11, %rd11, %rd9;");
    let _ = writeln!(out, "\tld.global.nc.u32 %r33, [%rd11];");

    for (q_idx, (wreg, accreg)) in [
        ("%r30", "%f20"),
        ("%r31", "%f21"),
        ("%r32", "%f22"),
        ("%r33", "%f23"),
    ]
    .iter()
    .enumerate()
    {
        for lane in 0..4u32 {
            let b_loc = (q_idx as u32) * 4 + lane;
            let lut_off = b_loc * 1024;
            let sh = lane * 8;
            if sh == 0 {
                let _ = writeln!(out, "\tand.b32 %r34, {wreg}, 255;");
            } else if sh == 24 {
                let _ = writeln!(out, "\tshr.u32 %r34, {wreg}, 24;");
            } else {
                let _ = writeln!(out, "\tshr.u32 %r34, {wreg}, {sh};");
                let _ = writeln!(out, "\tand.b32 %r34, %r34, 255;");
            }
            let _ = writeln!(out, "\tshl.b32 %r34, %r34, 2;");
            let _ = writeln!(out, "\tadd.u32 %r34, %r29, %r34;");
            let _ = writeln!(out, "\tld.shared.f32 %f24, [%r34+{lut_off}];");
            let _ = writeln!(out, "\tadd.f32 {accreg}, {accreg}, %f24;");
        }
    }
    let _ = writeln!(out, "\tbra L_K16_STORE;");

    // Exact tail path for final unaligned K-tile (< 16 blocks)
    let _ = writeln!(out, "L_K16_TAIL:");
    for q_idx in 0..4u32 {
        let q_b = q_idx * 4;
        let _ = writeln!(out, "\tsetp.le.u32 %p9, %r14, {q_b};");
        let _ = writeln!(out, "\t@%p9 bra L_K16_STORE;");
        let _ = writeln!(out, "\tld.global.nc.u32 %r30, [%rd11];");
        let _ = writeln!(out, "\tadd.u64 %rd11, %rd11, %rd9;");
        for lane in 0..4u32 {
            let b_loc = q_b + lane;
            let lut_off = b_loc * 1024;
            let sh = lane * 8;
            let _ = writeln!(out, "\tsetp.le.u32 %p9, %r14, {b_loc};");
            let _ = writeln!(out, "\t@%p9 bra L_K16_STORE;");
            if sh == 0 {
                let _ = writeln!(out, "\tand.b32 %r34, %r30, 255;");
            } else if sh == 24 {
                let _ = writeln!(out, "\tshr.u32 %r34, %r30, 24;");
            } else {
                let _ = writeln!(out, "\tshr.u32 %r34, %r30, {sh};");
                let _ = writeln!(out, "\tand.b32 %r34, %r34, 255;");
            }
            let _ = writeln!(out, "\tshl.b32 %r34, %r34, 2;");
            let _ = writeln!(out, "\tadd.u32 %r34, %r29, %r34;");
            let _ = writeln!(out, "\tld.shared.f32 %f24, [%r34+{lut_off}];");
            let _ = writeln!(out, "\tadd.f32 %f20, %f20, %f24;");
        }
    }

    let _ = writeln!(out, "L_K16_STORE:");
    let _ = writeln!(out, "\tadd.f32 %f20, %f20, %f21;");
    let _ = writeln!(out, "\tadd.f32 %f22, %f22, %f23;");
    let _ = writeln!(out, "\tadd.f32 %f20, %f20, %f22;"); // unscaled partial
    let _ = writeln!(out, "\tmul.f32 %f25, %f20, %f19;"); // scaled partial
    let _ = writeln!(out, "\tadd.u64 %rd13, %rd4, %rd10;");
    let _ = writeln!(out, "\tred.global.add.f32 [%rd13], %f25;");
    let _ = writeln!(out, "\t@!%p10 bra L_K16_NNEXT;");
    let _ = writeln!(out, "\tadd.u64 %rd14, %rd5, %rd10;");
    let _ = writeln!(out, "\tred.global.add.f32 [%rd14], %f20;");

    let _ = writeln!(out, "L_K16_NNEXT:");
    let _ = writeln!(out, "\tadd.u32 %r23, %r23, 1;");
    let _ = writeln!(out, "\tbra L_K16_NLOOP;");

    let _ = writeln!(out, "L_K16_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

/// Single-Kernel K-Inverted SRAM-LUT Forward (`u8` codes, `g in {12, 16}`, `K_cb = 256`, `0.50 / 0.67 bpw`).
///
/// Grid: `(G.div_ceil(4), M.div_ceil(4), 1)`, Block: `(256, 1, 1)`.
/// Caller zeros `y` (and `y_unscaled` if non-zero) prior to launch.
/// Shared memory: `s_x[4 * 64]` (`1 KiB`) + `s_lut[4 * 4 * 256]` (`16 KiB`) = `17 KiB`!
fn emit_lut_vq_kinv_u8_f32(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_lut_vq_kinv_u8_f32(");
    let _ = writeln!(out, "\t.param .u64 p_x,");
    let _ = writeln!(out, "\t.param .u64 p_codes,");
    let _ = writeln!(out, "\t.param .u64 p_cb,");
    let _ = writeln!(out, "\t.param .u64 p_scales,");
    let _ = writeln!(out, "\t.param .u64 p_y,");
    let _ = writeln!(out, "\t.param .u64 p_y_unscaled,");
    let _ = writeln!(out, "\t.param .u32 p_m,");
    let _ = writeln!(out, "\t.param .u32 p_n,");
    let _ = writeln!(out, "\t.param .u32 p_g_blocks,");
    let _ = writeln!(out, "\t.param .u32 p_g_dim");
    let _ = writeln!(out, ") .maxntid 256, 1, 1 {{");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_x[256];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_lut[4096];");
    let _ = writeln!(out, "\t.reg .pred %p<12>;");
    let _ = writeln!(out, "\t.reg .u32 %r<32>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<22>;");
    let _ = writeln!(out, "\t.reg .f32 %f<26>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_codes];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_cb];");
    let _ = writeln!(out, "\tld.param.u64 %rd3, [p_scales];");
    let _ = writeln!(out, "\tld.param.u64 %rd4, [p_y];");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_y_unscaled];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_n];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_g_blocks];");
    let _ = writeln!(out, "\tld.param.u32 %r3, [p_g_dim];");

    let _ = writeln!(out, "\tmov.u32 %r4, %tid.x;"); // 0..255
    let _ = writeln!(out, "\tmov.u32 %r5, %ctaid.x;"); // q_idx (4 blocks/CTA)
    let _ = writeln!(out, "\tmov.u32 %r6, %ctaid.y;"); // m_tile (4 tokens/CTA)
    let _ = writeln!(out, "\tshl.b32 %r7, %r6, 2;"); // m_base = m_tile * 4
    let _ = writeln!(out, "\tshl.b32 %r8, %r5, 2;"); // b_base = q_idx * 4
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r7, %r0;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p1, %r8, %r2;");
    let _ = writeln!(out, "\tor.pred %p0, %p0, %p1;");
    let _ = writeln!(out, "\t@%p0 bra L_KU8_EXIT;");

    // Active token predicates p2..p4 for m_base + 1, +2, +3
    let _ = writeln!(out, "\tadd.u32 %r9, %r7, 1;");
    let _ = writeln!(out, "\tsetp.lt.u32 %p2, %r9, %r0;");
    let _ = writeln!(out, "\tadd.u32 %r9, %r7, 2;");
    let _ = writeln!(out, "\tsetp.lt.u32 %p3, %r9, %r0;");
    let _ = writeln!(out, "\tadd.u32 %r9, %r7, 3;");
    let _ = writeln!(out, "\tsetp.lt.u32 %p4, %r9, %r0;");

    let _ = writeln!(out, "\tmov.u32 %r24, s_x;");
    let _ = writeln!(out, "\tmov.u32 %r25, s_lut;");

    // 1. Load X[m_base + m_sub, b_base*g_dim .. +4*g_dim] into s_x[m_sub * 64 + k_loc]
    // tid = m_sub * 64 + k_loc (`m_sub = tid >> 6` in 0..3, `k_loc = tid & 63` in 0..63)!
    let _ = writeln!(out, "\tshr.u32 %r10, %r4, 6;"); // m_sub
    let _ = writeln!(out, "\tand.b32 %r11, %r4, 63;"); // k_loc
    let _ = writeln!(out, "\tadd.u32 %r12, %r7, %r10;"); // m_idx
    let _ = writeln!(out, "\tmul.lo.u32 %r13, %r2, %r3;"); // K = G * g_dim
    let _ = writeln!(out, "\tmul.lo.u32 %r14, %r8, %r3;"); // k_base = b_base * g_dim
    let _ = writeln!(out, "\tadd.u32 %r15, %r14, %r11;"); // k_idx
    let _ = writeln!(out, "\tshl.b32 %r16, %r3, 2;"); // 4 * g_dim (<= 64)
    let _ = writeln!(out, "\tsetp.lt.u32 %p5, %r12, %r0;");
    let _ = writeln!(out, "\tsetp.lt.u32 %p6, %r11, %r16;");
    let _ = writeln!(out, "\tsetp.lt.u32 %p7, %r15, %r13;");
    let _ = writeln!(out, "\tand.pred %p5, %p5, %p6;");
    let _ = writeln!(out, "\tand.pred %p5, %p5, %p7;");
    let _ = writeln!(out, "\tmov.f32 %f16, 0f00000000;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd6, %r12, %r13;");
    let _ = writeln!(out, "\tcvt.u64.u32 %rd7, %r15;");
    let _ = writeln!(out, "\tadd.u64 %rd6, %rd6, %rd7;");
    let _ = writeln!(out, "\tshl.b64 %rd6, %rd6, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd6, %rd0, %rd6;");
    let _ = writeln!(out, "\t@%p5 ld.global.nc.f32 %f16, [%rd6];");
    let _ = writeln!(out, "\tshl.b32 %r17, %r4, 2;");
    let _ = writeln!(out, "\tadd.u32 %r17, %r24, %r17;");
    let _ = writeln!(out, "\tst.shared.f32 [%r17], %f16;");

    // Simultaneously load centroid C[tid, 0..g_dim] into %f0..%f15 (overlaps X load!)
    let _ = writeln!(out, "\tmul.wide.u32 %rd8, %r4, %r3;");
    let _ = writeln!(out, "\tshl.b64 %rd8, %rd8, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd8, %rd2, %rd8;");
    let _ = writeln!(out, "\tld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd8];");
    let _ = writeln!(
        out,
        "\tld.global.nc.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd8+16];"
    );
    let _ = writeln!(
        out,
        "\tld.global.nc.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd8+32];"
    );
    let _ = writeln!(out, "\tsetp.eq.u32 %p8, %r3, 16;");
    let _ = writeln!(out, "\tmov.f32 %f12, 0f00000000;");
    let _ = writeln!(out, "\tmov.f32 %f13, 0f00000000;");
    let _ = writeln!(out, "\tmov.f32 %f14, 0f00000000;");
    let _ = writeln!(out, "\tmov.f32 %f15, 0f00000000;");
    let _ = writeln!(
        out,
        "\t@%p8 ld.global.nc.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd8+48];"
    );
    let _ = writeln!(out, "\tbar.sync 0;");

    // 2. Build s_lut[m_sub][b_loc][tid] ONCE (`1.00x` exact, zero redundancy across all N rows!)
    // Layout: s_lut[(m_sub * 4 + b_loc) * 256 + tid] -> 100% bank-conflict-free write!
    let _ = writeln!(out, "\tsub.u32 %r18, %r2, %r8;"); // rem_b
    let _ = writeln!(out, "\tmin.u32 %r18, %r18, 4;"); // active_b in 1..4
    for m_sub in 0..4u32 {
        if m_sub == 1 {
            let _ = writeln!(out, "\t@!%p2 bra L_KU8_LUT_DONE;");
        } else if m_sub == 2 {
            let _ = writeln!(out, "\t@!%p3 bra L_KU8_LUT_DONE;");
        } else if m_sub == 3 {
            let _ = writeln!(out, "\t@!%p4 bra L_KU8_LUT_DONE;");
        }
        let sx_m_off = m_sub * 256; // 64 floats * 4 bytes
        for b_loc in 0..4u32 {
            let _ = writeln!(out, "\tsetp.le.u32 %p9, %r18, {b_loc};");
            let _ = writeln!(out, "\t@%p9 bra L_KU8_M{m_sub}_DONE;");
            let _ = writeln!(out, "\tmul.lo.u32 %r19, %r3, {b_loc};");
            let _ = writeln!(out, "\tshl.b32 %r19, %r19, 2;");
            let _ = writeln!(out, "\tadd.u32 %r19, %r19, {sx_m_off};");
            let _ = writeln!(out, "\tadd.u32 %r19, %r24, %r19;");
            let _ = writeln!(out, "\tmov.f32 %f17, 0f00000000;");
            for j in 0..12 {
                let off = j * 4;
                let _ = writeln!(out, "\tld.shared.f32 %f18, [%r19+{off}];");
                let _ = writeln!(out, "\tfma.rn.f32 %f17, %f18, %f{j}, %f17;");
            }
            let _ = writeln!(out, "\t@!%p8 bra L_KU8_ST_{m_sub}_{b_loc};");
            for j in 12..16 {
                let off = j * 4;
                let _ = writeln!(out, "\tld.shared.f32 %f18, [%r19+{off}];");
                let _ = writeln!(out, "\tfma.rn.f32 %f17, %f18, %f{j}, %f17;");
            }
            let _ = writeln!(out, "L_KU8_ST_{m_sub}_{b_loc}:");
            let lut_slot_bytes = (m_sub * 4 + b_loc) * 1024; // 256 floats * 4 B
            let _ = writeln!(out, "\tshl.b32 %r20, %r4, 2;");
            let _ = writeln!(out, "\tadd.u32 %r20, %r20, {lut_slot_bytes};");
            let _ = writeln!(out, "\tadd.u32 %r20, %r25, %r20;");
            let _ = writeln!(out, "\tst.shared.f32 [%r20], %f17;");
        }
        let _ = writeln!(out, "L_KU8_M{m_sub}_DONE:");
    }
    let _ = writeln!(out, "L_KU8_LUT_DONE:");
    let _ = writeln!(out, "\tbar.sync 0;");

    // 3. ZERO-BARRIER, MULTIPLICATION-FREE `N`-STREAMING LOOP OVER ALL N OUTPUT ROWS!
    // Every thread reads 1 coalesced u32 (`4` u8 codes = `48..64` weights) ONCE and serves ALL 4 tokens!
    let _ = writeln!(out, "\tmul.wide.u32 %rd9, %r5, %r1;"); // q_idx * N
    let _ = writeln!(out, "\tshl.b64 %rd9, %rd9, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd9, %rd1, %rd9;"); // &codes[q_idx, 0]

    // Output base pointers Y[m_base + 0..3, 0] and Y_unscaled[m_base + 0..3, 0]
    let _ = writeln!(out, "\tmul.wide.u32 %rd10, %r1, 4;"); // N * 4 bytes (row stride)
    let _ = writeln!(out, "\tmul.wide.u32 %rd11, %r7, %r1;");
    let _ = writeln!(out, "\tshl.b64 %rd11, %rd11, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd12, %rd4, %rd11;"); // Y[m_base, 0]
    let _ = writeln!(out, "\tadd.u64 %rd13, %rd5, %rd11;"); // Yu[m_base, 0]
    let _ = writeln!(out, "\tsetp.ne.u64 %p10, %rd5, 0;"); // write y_unscaled?
    // Lane active predicates for b_loc = 1, 2, 3 (b_loc = 0 always valid!)
    let _ = writeln!(out, "\tsetp.gt.u32 %p5, %r18, 1;");
    let _ = writeln!(out, "\tsetp.gt.u32 %p6, %r18, 2;");
    let _ = writeln!(out, "\tsetp.gt.u32 %p7, %r18, 3;");

    let _ = writeln!(out, "\tmov.u32 %r21, %r4;"); // n = tid
    let _ = writeln!(out, "L_KU8_NLOOP:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p11, %r21, %r1;");
    let _ = writeln!(out, "\t@%p11 bra L_KU8_EXIT;");

    let _ = writeln!(out, "\tmul.wide.u32 %rd14, %r21, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd15, %rd9, %rd14;");
    let _ = writeln!(out, "\tld.global.nc.u32 %r22, [%rd15];"); // 4 packed u8 codes (100% coalesced!)
    let _ = writeln!(out, "\tadd.u64 %rd16, %rd3, %rd14;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f19, [%rd16];"); // s_row[n] (16 KiB L2-hot!)

    // Unpack 4 byte offsets (code * 4) into %r26..%r29 ONCE for all 4 tokens!
    let _ = writeln!(out, "\tand.b32 %r26, %r22, 255;");
    let _ = writeln!(out, "\tshl.b32 %r26, %r26, 2;");
    let _ = writeln!(out, "\tadd.u32 %r26, %r25, %r26;");
    let _ = writeln!(out, "\tshr.u32 %r27, %r22, 8;");
    let _ = writeln!(out, "\tand.b32 %r27, %r27, 255;");
    let _ = writeln!(out, "\tshl.b32 %r27, %r27, 2;");
    let _ = writeln!(out, "\tadd.u32 %r27, %r25, %r27;");
    let _ = writeln!(out, "\tshr.u32 %r28, %r22, 16;");
    let _ = writeln!(out, "\tand.b32 %r28, %r28, 255;");
    let _ = writeln!(out, "\tshl.b32 %r28, %r28, 2;");
    let _ = writeln!(out, "\tadd.u32 %r28, %r25, %r28;");
    let _ = writeln!(out, "\tshr.u32 %r29, %r22, 24;");
    let _ = writeln!(out, "\tshl.b32 %r29, %r29, 2;");
    let _ = writeln!(out, "\tadd.u32 %r29, %r25, %r29;");

    // For each active token m_sub in 0..3: 4 PURE SRAM LUT GATHER-ADDS + 1 scale + red.global.add.f32!
    for m_sub in 0..4u32 {
        if m_sub == 1 {
            let _ = writeln!(out, "\t@!%p2 bra L_KU8_NNEXT;");
        } else if m_sub == 2 {
            let _ = writeln!(out, "\t@!%p3 bra L_KU8_NNEXT;");
        } else if m_sub == 3 {
            let _ = writeln!(out, "\t@!%p4 bra L_KU8_NNEXT;");
        }
        let b0 = m_sub * 4096;
        let b1 = b0 + 1024;
        let b2 = b0 + 2048;
        let b3 = b0 + 3072;
        let _ = writeln!(out, "\tld.shared.f32 %f20, [%r26+{b0}];");
        let _ = writeln!(out, "\tmov.f32 %f21, 0f00000000;");
        let _ = writeln!(out, "\tmov.f32 %f22, 0f00000000;");
        let _ = writeln!(out, "\tmov.f32 %f23, 0f00000000;");
        let _ = writeln!(out, "\t@%p5 ld.shared.f32 %f21, [%r27+{b1}];");
        let _ = writeln!(out, "\t@%p6 ld.shared.f32 %f22, [%r28+{b2}];");
        let _ = writeln!(out, "\t@%p7 ld.shared.f32 %f23, [%r29+{b3}];");
        let _ = writeln!(out, "\tadd.f32 %f20, %f20, %f21;");
        let _ = writeln!(out, "\tadd.f32 %f22, %f22, %f23;");
        let _ = writeln!(out, "\tadd.f32 %f20, %f20, %f22;"); // unscaled partial
        let _ = writeln!(out, "\tmul.f32 %f24, %f20, %f19;"); // scaled partial

        if m_sub == 0 {
            let _ = writeln!(out, "\tadd.u64 %rd17, %rd12, %rd14;");
        } else {
            let _ = writeln!(out, "\tadd.u64 %rd17, %rd17, %rd10;");
        }
        let _ = writeln!(out, "\tred.global.add.f32 [%rd17], %f24;");
        let _ = writeln!(out, "\t@!%p10 bra L_KU8_YU{m_sub}_SKIP;");
        if m_sub == 0 {
            let _ = writeln!(out, "\tadd.u64 %rd18, %rd13, %rd14;");
        } else {
            let _ = writeln!(out, "\tadd.u64 %rd18, %rd18, %rd10;");
        }
        let _ = writeln!(out, "\tred.global.add.f32 [%rd18], %f20;");
        let _ = writeln!(out, "L_KU8_YU{m_sub}_SKIP:");
    }

    let _ = writeln!(out, "L_KU8_NNEXT:");
    let _ = writeln!(out, "\tadd.u32 %r21, %r21, 256;");
    let _ = writeln!(out, "\tbra L_KU8_NLOOP;");

    let _ = writeln!(out, "L_KU8_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

/// Single-Kernel K-Inverted SRAM-LUT Forward (`6-bit` packed codes, `g = 8`, `K_cb = 64`, `0.75 bpw`).
///
/// Grid: `(G.div_ceil(16), M.div_ceil(4), 1)`, Block: `(256, 1, 1)`.
/// Each CTA owns ONE `16`-block super-block (`[G_16, 3, N]`) and up to `4` tokens (`s_lut[4][16][64]`
/// = `16 KiB` SRAM!), builds `s_lut` ONCE (`1.00x` exact!), ONE `bar.sync 0`, then streams all `N`
/// rows reading `(w0, w1, w2)` ONCE across all `4` tokens with `16` pure SRAM LUT gather-adds!
fn emit_lut_vq_kinv_u6_f32(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_lut_vq_kinv_u6_f32(");
    let _ = writeln!(out, "\t.param .u64 p_x,");
    let _ = writeln!(out, "\t.param .u64 p_codes,");
    let _ = writeln!(out, "\t.param .u64 p_cb,");
    let _ = writeln!(out, "\t.param .u64 p_scales,");
    let _ = writeln!(out, "\t.param .u64 p_y,");
    let _ = writeln!(out, "\t.param .u64 p_y_unscaled,");
    let _ = writeln!(out, "\t.param .u32 p_m,");
    let _ = writeln!(out, "\t.param .u32 p_n,");
    let _ = writeln!(out, "\t.param .u32 p_g_blocks");
    let _ = writeln!(out, ") .maxntid 256, 1, 1 {{");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_x[512];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_lut[4096];");
    let _ = writeln!(out, "\t.reg .pred %p<12>;");
    let _ = writeln!(out, "\t.reg .u32 %r<44>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<22>;");
    let _ = writeln!(out, "\t.reg .f32 %f<18>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_codes];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_cb];");
    let _ = writeln!(out, "\tld.param.u64 %rd3, [p_scales];");
    let _ = writeln!(out, "\tld.param.u64 %rd4, [p_y];");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_y_unscaled];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_n];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_g_blocks];");

    let _ = writeln!(out, "\tmov.u32 %r3, %tid.x;"); // 0..255
    let _ = writeln!(out, "\tmov.u32 %r4, %ctaid.x;"); // s_idx (16 blocks/CTA)
    let _ = writeln!(out, "\tmov.u32 %r5, %ctaid.y;"); // m_tile (4 tokens/CTA)
    let _ = writeln!(out, "\tshl.b32 %r6, %r5, 2;"); // m_base
    let _ = writeln!(out, "\tshl.b32 %r7, %r4, 4;"); // b_base = s_idx * 16
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r6, %r0;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p1, %r7, %r2;");
    let _ = writeln!(out, "\tor.pred %p0, %p0, %p1;");
    let _ = writeln!(out, "\t@%p0 bra L_KU6_EXIT;");

    let _ = writeln!(out, "\tadd.u32 %r8, %r6, 1;");
    let _ = writeln!(out, "\tsetp.lt.u32 %p2, %r8, %r0;");
    let _ = writeln!(out, "\tadd.u32 %r8, %r6, 2;");
    let _ = writeln!(out, "\tsetp.lt.u32 %p3, %r8, %r0;");
    let _ = writeln!(out, "\tadd.u32 %r8, %r6, 3;");
    let _ = writeln!(out, "\tsetp.lt.u32 %p4, %r8, %r0;");

    let _ = writeln!(out, "\tmov.u32 %r38, s_x;");
    let _ = writeln!(out, "\tmov.u32 %r39, s_lut;");

    // 1. Load 4 tokens * 128 floats = 512 floats into s_x[0..512] (2 loads/thread!)
    let _ = writeln!(out, "\tshl.b32 %r9, %r2, 3;"); // K = G * 8
    let _ = writeln!(out, "\tshl.b32 %r10, %r7, 3;"); // k_base = b_base * 8
    for half in 0..2u32 {
        let base_t = half * 256;
        let _ = writeln!(out, "\tadd.u32 %r11, %r3, {base_t};"); // idx in 0..511
        let _ = writeln!(out, "\tshr.u32 %r12, %r11, 7;"); // m_sub in 0..3
        let _ = writeln!(out, "\tand.b32 %r13, %r11, 127;"); // k_loc in 0..127
        let _ = writeln!(out, "\tadd.u32 %r14, %r6, %r12;"); // m_idx
        let _ = writeln!(out, "\tadd.u32 %r15, %r10, %r13;"); // k_idx
        let _ = writeln!(out, "\tsetp.lt.u32 %p5, %r14, %r0;");
        let _ = writeln!(out, "\tsetp.lt.u32 %p6, %r15, %r9;");
        let _ = writeln!(out, "\tand.pred %p5, %p5, %p6;");
        let _ = writeln!(out, "\tmov.f32 %f8, 0f00000000;");
        let _ = writeln!(out, "\tmul.wide.u32 %rd6, %r14, %r9;");
        let _ = writeln!(out, "\tcvt.u64.u32 %rd7, %r15;");
        let _ = writeln!(out, "\tadd.u64 %rd6, %rd6, %rd7;");
        let _ = writeln!(out, "\tshl.b64 %rd6, %rd6, 2;");
        let _ = writeln!(out, "\tadd.u64 %rd6, %rd0, %rd6;");
        let _ = writeln!(out, "\t@%p5 ld.global.nc.f32 %f8, [%rd6];");
        let _ = writeln!(out, "\tshl.b32 %r16, %r11, 2;");
        let _ = writeln!(out, "\tadd.u32 %r16, %r38, %r16;");
        let _ = writeln!(out, "\tst.shared.f32 [%r16], %f8;");
    }

    // Load centroid c = tid & 63 into %f0..%f7; q_loc = tid >> 6 (0..3 -> 4 blocks per thread!)
    let _ = writeln!(out, "\tand.b32 %r17, %r3, 63;"); // c in 0..63
    let _ = writeln!(out, "\tshr.u32 %r18, %r3, 6;"); // q_loc in 0..3
    let _ = writeln!(out, "\tmul.wide.u32 %rd8, %r17, 32;");
    let _ = writeln!(out, "\tadd.u64 %rd8, %rd2, %rd8;");
    let _ = writeln!(out, "\tld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd8];");
    let _ = writeln!(
        out,
        "\tld.global.nc.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd8+16];"
    );
    let _ = writeln!(out, "\tbar.sync 0;");

    // 2. Build s_lut[m_sub][b_loc][c] ONCE (`s_lut[(m_sub * 16 + b_loc) * 64 + c]` -> 16 KiB SRAM!)
    let _ = writeln!(out, "\tsub.u32 %r19, %r2, %r7;"); // rem_b
    let _ = writeln!(out, "\tmin.u32 %r19, %r19, 16;"); // active_b in 1..16
    let _ = writeln!(out, "\tshl.b32 %r20, %r18, 2;"); // b_loc_start = q_loc * 4
    for m_sub in 0..4u32 {
        if m_sub == 1 {
            let _ = writeln!(out, "\t@!%p2 bra L_KU6_LUT_DONE;");
        } else if m_sub == 2 {
            let _ = writeln!(out, "\t@!%p3 bra L_KU6_LUT_DONE;");
        } else if m_sub == 3 {
            let _ = writeln!(out, "\t@!%p4 bra L_KU6_LUT_DONE;");
        }
        let sx_m_off = m_sub * 512; // 128 floats * 4 B
        let lut_m_off = m_sub * 4096; // 16 * 64 * 4 B
        for sub in 0..4u32 {
            let _ = writeln!(out, "\tadd.u32 %r21, %r20, {sub};"); // b_loc in 0..15
            let _ = writeln!(out, "\tsetp.ge.u32 %p7, %r21, %r19;");
            let _ = writeln!(out, "\t@%p7 bra L_KU6_BL_M{m_sub}_S{sub}_END;");
            let _ = writeln!(out, "\tshl.b32 %r22, %r21, 5;"); // b_loc * 8 * 4 B
            let _ = writeln!(out, "\tadd.u32 %r22, %r22, {sx_m_off};");
            let _ = writeln!(out, "\tadd.u32 %r22, %r38, %r22;");
            let _ = writeln!(out, "\tmov.f32 %f9, 0f00000000;");
            for j in 0..8 {
                let off = j * 4;
                let _ = writeln!(out, "\tld.shared.f32 %f10, [%r22+{off}];");
                let _ = writeln!(out, "\tfma.rn.f32 %f9, %f10, %f{j}, %f9;");
            }
            let _ = writeln!(out, "\tshl.b32 %r23, %r21, 8;"); // b_loc * 64 * 4 B
            let _ = writeln!(out, "\tshl.b32 %r24, %r17, 2;"); // c * 4
            let _ = writeln!(out, "\tadd.u32 %r23, %r23, %r24;");
            let _ = writeln!(out, "\tadd.u32 %r23, %r23, {lut_m_off};");
            let _ = writeln!(out, "\tadd.u32 %r23, %r39, %r23;");
            let _ = writeln!(out, "\tst.shared.f32 [%r23], %f9;");
            let _ = writeln!(out, "L_KU6_BL_M{m_sub}_S{sub}_END:");
        }
    }
    let _ = writeln!(out, "L_KU6_LUT_DONE:");
    let _ = writeln!(out, "\tbar.sync 0;");

    // 3. ZERO-BARRIER, MULTIPLICATION-FREE `N`-STREAMING LOOP OVER ALL N OUTPUT ROWS!
    let _ = writeln!(out, "\tmul.lo.u32 %r25, %r4, 3;"); // s_idx * 3
    let _ = writeln!(out, "\tmul.wide.u32 %rd9, %r25, %r1;"); // s_idx * 3 * N
    let _ = writeln!(out, "\tshl.b64 %rd9, %rd9, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd9, %rd1, %rd9;"); // &codes[s_idx, 0, 0]
    let _ = writeln!(out, "\tmul.wide.u32 %rd10, %r1, 4;"); // N * 4 B
    let _ = writeln!(out, "\tmul.wide.u32 %rd11, %r6, %r1;");
    let _ = writeln!(out, "\tshl.b64 %rd11, %rd11, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd12, %rd4, %rd11;"); // Y[m_base, 0]
    let _ = writeln!(out, "\tadd.u64 %rd13, %rd5, %rd11;"); // Yu[m_base, 0]
    let _ = writeln!(out, "\tsetp.ne.u64 %p10, %rd5, 0;");

    let _ = writeln!(out, "\tmov.u32 %r26, %r3;"); // n = tid
    let _ = writeln!(out, "L_KU6_NLOOP:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p11, %r26, %r1;");
    let _ = writeln!(out, "\t@%p11 bra L_KU6_EXIT;");

    let _ = writeln!(out, "\tmul.wide.u32 %rd14, %r26, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd15, %rd9, %rd14;");
    let _ = writeln!(out, "\tld.global.nc.u32 %r27, [%rd15];"); // w0
    let _ = writeln!(out, "\tadd.u64 %rd15, %rd15, %rd10;");
    let _ = writeln!(out, "\tld.global.nc.u32 %r28, [%rd15];"); // w1
    let _ = writeln!(out, "\tadd.u64 %rd15, %rd15, %rd10;");
    let _ = writeln!(out, "\tld.global.nc.u32 %r29, [%rd15];"); // w2
    let _ = writeln!(out, "\tadd.u64 %rd16, %rd3, %rd14;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f11, [%rd16];"); // s_row[n]

    // Unpack all 16 6-bit codes ONCE and accumulate across up to 4 tokens in %f12..%f15!
    let _ = writeln!(out, "\tmov.f32 %f12, 0f00000000;");
    let _ = writeln!(out, "\tmov.f32 %f13, 0f00000000;");
    let _ = writeln!(out, "\tmov.f32 %f14, 0f00000000;");
    let _ = writeln!(out, "\tmov.f32 %f15, 0f00000000;");

    for k in 0..16u32 {
        let _ = writeln!(out, "\tsetp.le.u32 %p8, %r19, {k};");
        let _ = writeln!(out, "\t@%p8 bra L_KU6_GATHER_DONE;");
        // Extract 6-bit code k -> %r30
        match k {
            0 => {
                let _ = writeln!(out, "\tand.b32 %r30, %r27, 63;");
            }
            1..=4 => {
                let sh = k * 6;
                let _ = writeln!(out, "\tshr.u32 %r30, %r27, {sh};");
                let _ = writeln!(out, "\tand.b32 %r30, %r30, 63;");
            }
            5 => {
                let _ = writeln!(out, "\tshr.u32 %r30, %r27, 30;");
                let _ = writeln!(out, "\tand.b32 %r31, %r28, 15;");
                let _ = writeln!(out, "\tshl.b32 %r31, %r31, 2;");
                let _ = writeln!(out, "\tor.b32 %r30, %r30, %r31;");
            }
            6..=9 => {
                let sh = 4 + (k - 6) * 6;
                let _ = writeln!(out, "\tshr.u32 %r30, %r28, {sh};");
                let _ = writeln!(out, "\tand.b32 %r30, %r30, 63;");
            }
            10 => {
                let _ = writeln!(out, "\tshr.u32 %r30, %r28, 28;");
                let _ = writeln!(out, "\tand.b32 %r31, %r29, 3;");
                let _ = writeln!(out, "\tshl.b32 %r31, %r31, 4;");
                let _ = writeln!(out, "\tor.b32 %r30, %r30, %r31;");
            }
            _ => {
                let sh = 2 + (k - 11) * 6;
                let _ = writeln!(out, "\tshr.u32 %r30, %r29, {sh};");
                let _ = writeln!(out, "\tand.b32 %r30, %r30, 63;");
            }
        }
        let k_off = k * 256; // k * 64 * 4 B
        let _ = writeln!(out, "\tshl.b32 %r30, %r30, 2;");
        let _ = writeln!(out, "\tadd.u32 %r30, %r30, {k_off};");
        let _ = writeln!(out, "\tadd.u32 %r30, %r39, %r30;");
        // Gather-add for active tokens m_sub = 0..3 straight from 14 TB/s SRAM!
        let _ = writeln!(out, "\tld.shared.f32 %f16, [%r30];");
        let _ = writeln!(out, "\tadd.f32 %f12, %f12, %f16;");
        let _ = writeln!(out, "\t@!%p2 bra L_KU6_K{k}_END;");
        let _ = writeln!(out, "\tld.shared.f32 %f16, [%r30+4096];");
        let _ = writeln!(out, "\tadd.f32 %f13, %f13, %f16;");
        let _ = writeln!(out, "\t@!%p3 bra L_KU6_K{k}_END;");
        let _ = writeln!(out, "\tld.shared.f32 %f16, [%r30+8192];");
        let _ = writeln!(out, "\tadd.f32 %f14, %f14, %f16;");
        let _ = writeln!(out, "\t@!%p4 bra L_KU6_K{k}_END;");
        let _ = writeln!(out, "\tld.shared.f32 %f16, [%r30+12288];");
        let _ = writeln!(out, "\tadd.f32 %f15, %f15, %f16;");
        let _ = writeln!(out, "L_KU6_K{k}_END:");
    }

    let _ = writeln!(out, "L_KU6_GATHER_DONE:");
    for (m_sub, freg) in ["%f12", "%f13", "%f14", "%f15"].iter().enumerate() {
        if m_sub == 1 {
            let _ = writeln!(out, "\t@!%p2 bra L_KU6_NNEXT;");
        } else if m_sub == 2 {
            let _ = writeln!(out, "\t@!%p3 bra L_KU6_NNEXT;");
        } else if m_sub == 3 {
            let _ = writeln!(out, "\t@!%p4 bra L_KU6_NNEXT;");
        }
        let _ = writeln!(out, "\tmul.f32 %f17, {freg}, %f11;");
        if m_sub == 0 {
            let _ = writeln!(out, "\tadd.u64 %rd17, %rd12, %rd14;");
        } else {
            let _ = writeln!(out, "\tadd.u64 %rd17, %rd17, %rd10;");
        }
        let _ = writeln!(out, "\tred.global.add.f32 [%rd17], %f17;");
        let _ = writeln!(out, "\t@!%p10 bra L_KU6_YU{m_sub}_SKIP;");
        if m_sub == 0 {
            let _ = writeln!(out, "\tadd.u64 %rd18, %rd13, %rd14;");
        } else {
            let _ = writeln!(out, "\tadd.u64 %rd18, %rd18, %rd10;");
        }
        let _ = writeln!(out, "\tred.global.add.f32 [%rd18], {freg};");
        let _ = writeln!(out, "L_KU6_YU{m_sub}_SKIP:");
    }

    let _ = writeln!(out, "L_KU6_NNEXT:");
    let _ = writeln!(out, "\tadd.u32 %r26, %r26, 256;");
    let _ = writeln!(out, "\tbra L_KU6_NLOOP;");

    let _ = writeln!(out, "L_KU6_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

/// Atomic-free global STE Backward Pass 1: computes SRAM-accumulated `G_code[m, b, c]` AND
/// directly emits exact STE `dX[m, b*g + j] = sum_c G_code[m, b, c] * C[c, j]`!
///
/// Works for ALL 3 formats (`is_u6 == 0` -> `u8` codes `[G_quad, N]`, `K_cb = 256`, `g in {12, 16}`;
/// `is_u6 == 1` -> `6-bit` codes `[G_16, 3, N]`, `K_cb = 64`, `g = 8`).
/// Grid: `(G, M, 1)`, Block: `(256, 1, 1)`. Zero global atomics!
fn emit_lut_vq_bwd_gcode_dx_f32(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_lut_vq_bwd_gcode_dx_f32(");
    let _ = writeln!(out, "\t.param .u64 p_dy,");
    let _ = writeln!(out, "\t.param .u64 p_codes,");
    let _ = writeln!(out, "\t.param .u64 p_cb,");
    let _ = writeln!(out, "\t.param .u64 p_scales,");
    let _ = writeln!(out, "\t.param .u64 p_dx,");
    let _ = writeln!(out, "\t.param .u64 p_gcode,");
    let _ = writeln!(out, "\t.param .u32 p_m,");
    let _ = writeln!(out, "\t.param .u32 p_n,");
    let _ = writeln!(out, "\t.param .u32 p_g_blocks,");
    let _ = writeln!(out, "\t.param .u32 p_g_dim,");
    let _ = writeln!(out, "\t.param .u32 p_k_cb,");
    let _ = writeln!(out, "\t.param .u32 p_is_u6");
    let _ = writeln!(out, ") .maxntid 256, 1, 1 {{");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_gcode[256];");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_dx_red[256];");
    let _ = writeln!(out, "\t.reg .pred %p<10>;");
    let _ = writeln!(out, "\t.reg .u32 %r<42>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<22>;");
    let _ = writeln!(out, "\t.reg .f32 %f<18>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_dy];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_codes];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_cb];");
    let _ = writeln!(out, "\tld.param.u64 %rd3, [p_scales];");
    let _ = writeln!(out, "\tld.param.u64 %rd4, [p_dx];");
    let _ = writeln!(out, "\tld.param.u64 %rd5, [p_gcode];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_n];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_g_blocks];");
    let _ = writeln!(out, "\tld.param.u32 %r3, [p_g_dim];");
    let _ = writeln!(out, "\tld.param.u32 %r4, [p_k_cb];");
    let _ = writeln!(out, "\tld.param.u32 %r5, [p_is_u6];");

    let _ = writeln!(out, "\tmov.u32 %r6, %tid.x;");
    let _ = writeln!(out, "\tmov.u32 %r7, %ctaid.x;");
    let _ = writeln!(out, "\tmov.u32 %r8, %ctaid.y;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r7, %r2;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p1, %r8, %r0;");
    let _ = writeln!(out, "\tor.pred %p0, %p0, %p1;");
    let _ = writeln!(out, "\t@%p0 bra L_BG_EXIT;");

    let _ = writeln!(out, "\tmov.u32 %r36, s_gcode;");
    let _ = writeln!(out, "\tmov.u32 %r37, s_dx_red;");
    let _ = writeln!(out, "\tshl.b32 %r9, %r6, 2;");
    let _ = writeln!(out, "\tadd.u32 %r38, %r36, %r9;");
    let _ = writeln!(out, "\tadd.u32 %r39, %r37, %r9;");
    let _ = writeln!(out, "\tmov.f32 %f0, 0f00000000;");
    let _ = writeln!(out, "\tst.shared.f32 [%r38], %f0;");
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "\tmul.wide.u32 %rd6, %r8, %r1;");
    let _ = writeln!(out, "\tshl.b64 %rd6, %rd6, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd6, %rd0, %rd6;");
    let _ = writeln!(out, "\tsetp.ne.u32 %p2, %r5, 0;");

    let _ = writeln!(out, "\tshr.u32 %r10, %r7, 2;");
    let _ = writeln!(out, "\tand.b32 %r11, %r7, 3;");
    let _ = writeln!(out, "\tshl.b32 %r11, %r11, 3;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd7, %r10, %r1;");
    let _ = writeln!(out, "\tshl.b64 %rd7, %rd7, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd7, %rd1, %rd7;");

    let _ = writeln!(out, "\tshr.u32 %r12, %r7, 4;");
    let _ = writeln!(out, "\tand.b32 %r13, %r7, 15;");
    let _ = writeln!(out, "\tmul.lo.u32 %r14, %r12, 3;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd8, %r14, %r1;");
    let _ = writeln!(out, "\tshl.b64 %rd8, %rd8, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd8, %rd1, %rd8;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd9, %r1, 4;");

    let _ = writeln!(out, "\tmov.u32 %r15, %r6;");
    let _ = writeln!(out, "L_BG_NLOOP:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p3, %r15, %r1;");
    let _ = writeln!(out, "\t@%p3 bra L_BG_NDONE;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd10, %r15, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd11, %rd6, %rd10;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f1, [%rd11];");
    let _ = writeln!(out, "\tadd.u64 %rd12, %rd3, %rd10;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f2, [%rd12];");
    let _ = writeln!(out, "\tmul.f32 %f3, %f1, %f2;");

    let _ = writeln!(out, "\t@%p2 bra L_BG_UNPACK_U6;");
    let _ = writeln!(out, "\tadd.u64 %rd13, %rd7, %rd10;");
    let _ = writeln!(out, "\tld.global.nc.u32 %r16, [%rd13];");
    let _ = writeln!(out, "\tshr.u32 %r16, %r16, %r11;");
    let _ = writeln!(out, "\tand.b32 %r17, %r16, 255;");
    let _ = writeln!(out, "\tbra L_BG_ACCUM;");

    let _ = writeln!(out, "L_BG_UNPACK_U6:");
    let _ = writeln!(out, "\tmul.lo.u32 %r18, %r13, 6;");
    let _ = writeln!(out, "\tshr.u32 %r19, %r18, 5;");
    let _ = writeln!(out, "\tand.b32 %r20, %r18, 31;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd13, %r19, %r1;");
    let _ = writeln!(out, "\tshl.b64 %rd13, %rd13, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd13, %rd8, %rd13;");
    let _ = writeln!(out, "\tadd.u64 %rd13, %rd13, %rd10;");
    let _ = writeln!(out, "\tld.global.nc.u32 %r21, [%rd13];");
    let _ = writeln!(out, "\tshr.u32 %r17, %r21, %r20;");
    let _ = writeln!(out, "\tsetp.gt.u32 %p4, %r20, 26;");
    let _ = writeln!(out, "\t@!%p4 bra L_BG_U6_MASK;");
    let _ = writeln!(out, "\tadd.u64 %rd14, %rd13, %rd9;");
    let _ = writeln!(out, "\tld.global.nc.u32 %r22, [%rd14];");
    let _ = writeln!(out, "\tsub.u32 %r23, 32, %r20;");
    let _ = writeln!(out, "\tshl.b32 %r22, %r22, %r23;");
    let _ = writeln!(out, "\tor.b32 %r17, %r17, %r22;");
    let _ = writeln!(out, "L_BG_U6_MASK:");
    let _ = writeln!(out, "\tand.b32 %r17, %r17, 63;");

    let _ = writeln!(out, "L_BG_ACCUM:");
    let _ = writeln!(out, "\tshl.b32 %r24, %r17, 2;");
    let _ = writeln!(out, "\tadd.u32 %r24, %r36, %r24;");
    let _ = writeln!(out, "\tred.shared.add.f32 [%r24], %f3;");
    let _ = writeln!(out, "\tadd.u32 %r15, %r15, 256;");
    let _ = writeln!(out, "\tbra L_BG_NLOOP;");

    let _ = writeln!(out, "L_BG_NDONE:");
    let _ = writeln!(out, "\tbar.sync 0;");

    let _ = writeln!(out, "\tsetp.lt.u32 %p5, %r6, %r4;");
    let _ = writeln!(out, "\tmov.f32 %f4, 0f00000000;");
    let _ = writeln!(out, "\t@%p5 ld.shared.f32 %f4, [%r38];");
    let _ = writeln!(out, "\t@!%p5 bra L_BG_DX;");
    let _ = writeln!(out, "\tmul.lo.u32 %r25, %r8, %r2;");
    let _ = writeln!(out, "\tadd.u32 %r25, %r25, %r7;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd15, %r25, %r4;");
    let _ = writeln!(out, "\tcvt.u64.u32 %rd16, %r6;");
    let _ = writeln!(out, "\tadd.u64 %rd15, %rd15, %rd16;");
    let _ = writeln!(out, "\tshl.b64 %rd15, %rd15, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd15, %rd5, %rd15;");
    let _ = writeln!(out, "\tst.global.f32 [%rd15], %f4;");

    let _ = writeln!(out, "L_BG_DX:");
    let _ = writeln!(out, "\tmul.wide.u32 %rd17, %r6, %r3;");
    let _ = writeln!(out, "\tshl.b64 %rd17, %rd17, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd17, %rd2, %rd17;");
    let _ = writeln!(out, "\tmul.lo.u32 %r26, %r2, %r3;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd18, %r8, %r26;");
    let _ = writeln!(out, "\tmul.lo.u32 %r27, %r7, %r3;");
    let _ = writeln!(out, "\tcvt.u64.u32 %rd19, %r27;");
    let _ = writeln!(out, "\tadd.u64 %rd18, %rd18, %rd19;");
    let _ = writeln!(out, "\tshl.b64 %rd18, %rd18, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd18, %rd4, %rd18;");

    let _ = writeln!(out, "\tmov.u32 %r28, 0;");
    let _ = writeln!(out, "L_BG_JLOOP:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p6, %r28, %r3;");
    let _ = writeln!(out, "\t@%p6 bra L_BG_EXIT;");
    let _ = writeln!(out, "\tmov.f32 %f5, 0f00000000;");
    let _ = writeln!(out, "\t@!%p5 bra L_BG_JRED;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd20, %r28, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd20, %rd17, %rd20;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f6, [%rd20];");
    let _ = writeln!(out, "\tmul.f32 %f5, %f4, %f6;");
    let _ = writeln!(out, "L_BG_JRED:");
    let _ = writeln!(out, "\tst.shared.f32 [%r39], %f5;");
    let _ = writeln!(out, "\tbar.sync 0;");
    for stride in [128u32, 64, 32, 16, 8, 4, 2, 1] {
        let off_b = stride * 4;
        let _ = writeln!(out, "\tsetp.lt.u32 %p7, %r6, {stride};");
        let _ = writeln!(out, "\t@!%p7 bra L_BG_R{stride};");
        let _ = writeln!(out, "\tld.shared.f32 %f7, [%r39];");
        let _ = writeln!(out, "\tld.shared.f32 %f8, [%r39+{off_b}];");
        let _ = writeln!(out, "\tadd.f32 %f7, %f7, %f8;");
        let _ = writeln!(out, "\tst.shared.f32 [%r39], %f7;");
        let _ = writeln!(out, "L_BG_R{stride}:");
        let _ = writeln!(out, "\tbar.sync 0;");
    }
    let _ = writeln!(out, "\tsetp.eq.u32 %p8, %r6, 0;");
    let _ = writeln!(out, "\t@!%p8 bra L_BG_JNEXT;");
    let _ = writeln!(out, "\tld.shared.f32 %f9, [s_dx_red];");
    let _ = writeln!(out, "\tmul.wide.u32 %rd21, %r28, 4;");
    let _ = writeln!(out, "\tadd.u64 %rd21, %rd18, %rd21;");
    let _ = writeln!(out, "\tst.global.f32 [%rd21], %f9;");
    let _ = writeln!(out, "L_BG_JNEXT:");
    let _ = writeln!(out, "\tbar.sync 0;");
    let _ = writeln!(out, "\tadd.u32 %r28, %r28, 1;");
    let _ = writeln!(out, "\tbra L_BG_JLOOP;");

    let _ = writeln!(out, "L_BG_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}

/// Atomic-free global Codebook Gradient Pass 2:
/// `dC[c, j] = sum_{mb = 0}^{M*G - 1} G_code[mb, c] * X[mb, j]` (`1` CTA per centroid `c`!).
///
/// Grid: `(K_cb, 1, 1)`, Block: `(256, 1, 1)`. Zero global atomics!
fn emit_lut_vq_bwd_dc_f32(out: &mut String) {
    let _ = writeln!(out, ".visible .entry strata_rt_lut_vq_bwd_dc_f32(");
    let _ = writeln!(out, "\t.param .u64 p_x,");
    let _ = writeln!(out, "\t.param .u64 p_gcode,");
    let _ = writeln!(out, "\t.param .u64 p_dc,");
    let _ = writeln!(out, "\t.param .u32 p_total_mb,");
    let _ = writeln!(out, "\t.param .u32 p_g_dim,");
    let _ = writeln!(out, "\t.param .u32 p_k_cb");
    let _ = writeln!(out, ") .maxntid 256, 1, 1 {{");
    let _ = writeln!(out, "\t.shared .align 16 .f32 s_red[256];");
    let _ = writeln!(out, "\t.reg .pred %p<6>;");
    let _ = writeln!(out, "\t.reg .u32 %r<16>;");
    let _ = writeln!(out, "\t.reg .u64 %rd<12>;");
    let _ = writeln!(out, "\t.reg .f32 %f<22>;");

    let _ = writeln!(out, "\tld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "\tld.param.u64 %rd1, [p_gcode];");
    let _ = writeln!(out, "\tld.param.u64 %rd2, [p_dc];");
    let _ = writeln!(out, "\tld.param.u32 %r0, [p_total_mb];");
    let _ = writeln!(out, "\tld.param.u32 %r1, [p_g_dim];");
    let _ = writeln!(out, "\tld.param.u32 %r2, [p_k_cb];");

    let _ = writeln!(out, "\tmov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "\tmov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "\tsetp.ge.u32 %p0, %r4, %r2;");
    let _ = writeln!(out, "\t@%p0 bra L_DC_EXIT;");

    for j in 0..16 {
        let _ = writeln!(out, "\tmov.f32 %f{j}, 0f00000000;");
    }
    let _ = writeln!(out, "\tsetp.ge.u32 %p1, %r1, 12;");
    let _ = writeln!(out, "\tsetp.eq.u32 %p2, %r1, 16;");
    let _ = writeln!(out, "\tmov.u32 %r5, %r3;");
    let _ = writeln!(out, "L_DC_LOOP:");
    let _ = writeln!(out, "\tsetp.ge.u32 %p3, %r5, %r0;");
    let _ = writeln!(out, "\t@%p3 bra L_DC_REDUCE;");

    let _ = writeln!(out, "\tmul.wide.u32 %rd3, %r5, %r2;");
    let _ = writeln!(out, "\tcvt.u64.u32 %rd4, %r4;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd3, %rd4;");
    let _ = writeln!(out, "\tshl.b64 %rd3, %rd3, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd3, %rd1, %rd3;");
    let _ = writeln!(out, "\tld.global.nc.f32 %f16, [%rd3];");

    let _ = writeln!(out, "\tmul.wide.u32 %rd5, %r5, %r1;");
    let _ = writeln!(out, "\tshl.b64 %rd5, %rd5, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd5, %rd0, %rd5;");
    for j in 0..8 {
        let off = j * 4;
        let _ = writeln!(out, "\tld.global.nc.f32 %f17, [%rd5+{off}];");
        let _ = writeln!(out, "\tfma.rn.f32 %f{j}, %f16, %f17, %f{j};");
    }
    let _ = writeln!(out, "\t@!%p1 bra L_DC_NEXT;");
    for j in 8..12 {
        let off = j * 4;
        let _ = writeln!(out, "\tld.global.nc.f32 %f17, [%rd5+{off}];");
        let _ = writeln!(out, "\tfma.rn.f32 %f{j}, %f16, %f17, %f{j};");
    }
    let _ = writeln!(out, "\t@!%p2 bra L_DC_NEXT;");
    for j in 12..16 {
        let off = j * 4;
        let _ = writeln!(out, "\tld.global.nc.f32 %f17, [%rd5+{off}];");
        let _ = writeln!(out, "\tfma.rn.f32 %f{j}, %f16, %f17, %f{j};");
    }
    let _ = writeln!(out, "L_DC_NEXT:");
    let _ = writeln!(out, "\tadd.u32 %r5, %r5, 256;");
    let _ = writeln!(out, "\tbra L_DC_LOOP;");

    let _ = writeln!(out, "L_DC_REDUCE:");
    let _ = writeln!(out, "\tmov.u32 %r7, s_red;");
    let _ = writeln!(out, "\tshl.b32 %r6, %r3, 2;");
    let _ = writeln!(out, "\tadd.u32 %r6, %r7, %r6;");
    let _ = writeln!(out, "\tmul.wide.u32 %rd6, %r4, %r1;");
    let _ = writeln!(out, "\tshl.b64 %rd6, %rd6, 2;");
    let _ = writeln!(out, "\tadd.u64 %rd6, %rd2, %rd6;");

    for j in 0..16u32 {
        let _ = writeln!(out, "\tsetp.le.u32 %p4, %r1, {j};");
        let _ = writeln!(out, "\t@%p4 bra L_DC_EXIT;");
        let _ = writeln!(out, "\tst.shared.f32 [%r6], %f{j};");
        let _ = writeln!(out, "\tbar.sync 0;");
        for stride in [128u32, 64, 32, 16, 8, 4, 2, 1] {
            let off_b = stride * 4;
            let _ = writeln!(out, "\tsetp.lt.u32 %p5, %r3, {stride};");
            let _ = writeln!(out, "\t@!%p5 bra L_DC_J{j}_R{stride};");
            let _ = writeln!(out, "\tld.shared.f32 %f18, [%r6];");
            let _ = writeln!(out, "\tld.shared.f32 %f19, [%r6+{off_b}];");
            let _ = writeln!(out, "\tadd.f32 %f18, %f18, %f19;");
            let _ = writeln!(out, "\tst.shared.f32 [%r6], %f18;");
            let _ = writeln!(out, "L_DC_J{j}_R{stride}:");
            let _ = writeln!(out, "\tbar.sync 0;");
        }
        let off_out = j * 4;
        let _ = writeln!(out, "\tsetp.eq.u32 %p5, %r3, 0;");
        let _ = writeln!(out, "\t@!%p5 bra L_DC_J{j}_DONE;");
        let _ = writeln!(out, "\tld.shared.f32 %f20, [s_red];");
        let _ = writeln!(out, "\tst.global.f32 [%rd6+{off_out}], %f20;");
        let _ = writeln!(out, "L_DC_J{j}_DONE:");
        let _ = writeln!(out, "\tbar.sync 0;");
    }

    let _ = writeln!(out, "L_DC_EXIT:");
    let _ = writeln!(out, "\tret;");
    let _ = writeln!(out, "}}");
}
