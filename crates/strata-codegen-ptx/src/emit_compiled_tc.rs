//! Milestone 39 — Compiler-Synthesized Tensor Core (`ldmatrix.x4` + `mma.sync`) Fused PTX Emitter.
//!
//! Translates any `strata_opt::FusedTcGemmCluster` directly into a zero-spill, zero-stack
//! verified NVIDIA PTX kernel (`sm_75` FP16 `m16n8k8`, `sm_80`/`sm_90` BF16 `m16n8k16`) with:
//! - Superoptimizer-selected tile geometry (`64x64x32` 4-warp or `128x128x32` 8-warp).
//! - Zero-division 8-wide L2 CTA swizzling (`Grid = (grid_m * 8, ceil(grid_n / 8), 1)`).
//! - On-the-fly fused SRAM prologues: `Direct`, `Transpose2D` (`NN`/`NT`/`TN`/`TT`), and
//!   in-register `t1.58` STE quantization (`UnpackT158Ste` / `UnpackT158SteTransposed`), supporting
//!   ALL shapes including prime/unaligned `M, K, N >= 1` with vectorized 128-bit fast paths.
//! - SRAM-staged, 100%-coalesced arbitrary-DAG register epilogue (`Bias [1,N]`, `ColScale [M,1]`,
//!   `Scalar [1,1]`, `Residual [M,N]`, all `BinaryOp`/`UnaryOp`, `RoundBf16`, multi-output stores)
//!   reusing the dead K-loop SRAM buffer so accumulators never conflict with epilogue registers!

use std::fmt::Write;

use strata_ir::BinaryOp;
use strata_opt::{BroadcastMode, FusedTcGemmCluster, TcEpilogueOp, TcPrologue};
use strata_types::DType;

use crate::emit_fused::emit_inline_bf16_round_with_base;
use crate::emit_gemm::{emit_unary_in_reg, ptx_f32_hex, sanitize_symbol};
use crate::target::PtxTarget;

/// Emit one verified zero-spill Tensor Core fused kernel for `cluster`.
///
/// ABI:
/// `(.param .u64 p_a, .param .u64 p_b, .param .u64 p_epi_0.., .param .u64 p_out_0..,`
/// ` .param .u32 p_m, .param .u32 p_k, .param .u32 p_n)`
///
/// Launch grid: `(ceil(M / tile_m) * 8, ceil(ceil(N / tile_n) / 8), 1)`,
/// Block: `(tile_threads, 1, 1)` (`128` for `64x64`, `256` for `128x128`).
pub(crate) fn emit_fused_tc_gemm_cluster(
    cluster: &FusedTcGemmCluster,
    target: PtxTarget,
    out: &mut String,
) {
    let is_128 = cluster.schedule.tile_m == 128 && cluster.schedule.tile_n == 128;
    let tile_m: u32 = if is_128 { 128 } else { 64 };
    let tile_n: u32 = if is_128 { 128 } else { 64 };
    let threads: u32 = if is_128 { 256 } else { 128 };
    let n_halves: u32 = if is_128 { 2 } else { 1 };
    let n8_subs: u32 = if is_128 { 8 } else { 4 };
    let num_accs: u32 = if is_128 { 64 } else { 32 };
    let stage_bytes: u32 = tile_m * 32 * 2; // 4096 (64x32) or 8192 (128x32)
    let smem_b_base_off: u32 = stage_bytes * 2; // 8192 (64x64) or 16384 (128x128)
    let smem_total_bytes: u32 = stage_bytes * 4; // 16384 (64x64) or 32768 (128x128)
    let tile_shift: u32 = if is_128 { 7 } else { 6 };

    let sym = sanitize_symbol(&cluster.symbol);
    let n_epi_in = cluster.epilogue_inputs.len();
    let n_out = cluster.outputs.len();
    let n_epi_nodes = cluster.epilogue_nodes.len().max(1);
    let fe_regs = n_epi_nodes + 12;
    let rd_regs = 28 + n_epi_in + n_out;
    let zero_hex = ptx_f32_hex(0.0);

    let _ = writeln!(
        out,
        "// Strata M39 Compiler-Synthesized TC GEMM: @{} | tile={}x{}x32 | lhs={:?} | rhs={:?} | epi_nodes={} | outs={} | target={}",
        sym,
        tile_m,
        tile_n,
        cluster.lhs_prologue,
        cluster.rhs_prologue,
        n_epi_nodes,
        n_out,
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry {sym}(");
    let _ = writeln!(out, "    .param .u64 p_a,");
    let _ = writeln!(out, "    .param .u64 p_b,");
    for i in 0..n_epi_in {
        let _ = writeln!(out, "    .param .u64 p_epi_{i},");
    }
    for o in 0..n_out {
        let _ = writeln!(out, "    .param .u64 p_out_{o},");
    }
    let _ = writeln!(out, "    .param .u32 p_m,");
    let _ = writeln!(out, "    .param .u32 p_k,");
    let _ = writeln!(out, "    .param .u32 p_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, ".maxntid {threads}, 1, 1");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<16>;");
    let _ = writeln!(out, "    .reg .b16 %rh<8>;");
    let _ = writeln!(out, "    .reg .u32 %r<42>;");
    let _ = writeln!(out, "    .reg .u64 %rd<{rd_regs}>;");
    let _ = writeln!(out, "    .reg .b32 %rb<32>;");
    let _ = writeln!(out, "    .reg .f32 %f<{num_accs}>;");
    let _ = writeln!(out, "    .reg .f32 %fe<{fe_regs}>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem[{smem_total_bytes}];");
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_a];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_b];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_n];");

    // Zero-div 8-wide L2 CTA swizzle from Grid = (ceil(M/BM)*8, ceil(ceil(N/BN)/8), 1).
    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r11, %ctaid.y;");
    let _ = writeln!(out, "    shr.u32 %r3, %r10, 3;"); // tile_m_idx
    let _ = writeln!(out, "    and.b32 %r12, %r10, 7;");
    let _ = writeln!(out, "    shl.b32 %r4, %r11, 3;");
    let _ = writeln!(out, "    or.b32 %r4, %r4, %r12;"); // tile_n_idx
    let _ = writeln!(out, "    shl.b32 %r3, %r3, {tile_shift};"); // m_base
    let _ = writeln!(out, "    shl.b32 %r4, %r4, {tile_shift};"); // n_base
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r3, %r0;");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r4, %r2;");
    let _ = writeln!(out, "    or.pred %p0, %p0, %p1;");
    let _ = writeln!(out, "    @%p0 bra L_TC_RET;");

    // Thread / warp identity
    let _ = writeln!(out, "    mov.u32 %r5, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r6, %r5, 5;"); // warp_id (0..3 or 0..7)
    let _ = writeln!(out, "    and.b32 %r7, %r5, 31;"); // lane (0..31)
    let _ = writeln!(out, "    shr.u32 %r8, %r6, 1;"); // warp_m (0..1 or 0..3)
    let _ = writeln!(out, "    and.b32 %r9, %r6, 1;"); // warp_n (0..1)

    let _ = writeln!(out, "    mov.u64 %rd12, smem;"); // smem_a base
    let _ = writeln!(out, "    add.u64 %rd13, %rd12, {smem_b_base_off};"); // smem_b base

    // Precompute A ldmatrix.x4 pointers (%rd16..%rd19) for kc = 0..3 (row = warp_m*32 + lane)
    let _ = writeln!(out, "    shl.b32 %r14, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, %r7;");
    let _ = writeln!(out, "    and.b32 %r15, %r14, 3;");
    let _ = writeln!(out, "    shl.b32 %r16, %r14, 6;");
    for kc in 0_u32..4 {
        let rd_a = 16 + kc;
        if kc == 0 {
            let _ = writeln!(out, "    shl.b32 %r17, %r15, 4;");
        } else {
            let _ = writeln!(out, "    xor.b32 %r17, %r15, {kc};");
            let _ = writeln!(out, "    shl.b32 %r17, %r17, 4;");
        }
        let _ = writeln!(out, "    add.u32 %r17, %r16, %r17;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd{rd_a}, %r17;");
        let _ = writeln!(out, "    add.u64 %rd{rd_a}, %rd12, %rd{rd_a};");
    }

    // Precompute B ldmatrix.x4 pointers (%rd20..%rd23) for kc = 0..3
    // (row = warp_n * warp_tile_n + lane; warp_tile_n = 32 for 64x64, 64 for 128x128)
    let warp_n_shift = if is_128 { 6_u32 } else { 5_u32 };
    let _ = writeln!(out, "    shl.b32 %r14, %r9, {warp_n_shift};");
    let _ = writeln!(out, "    add.u32 %r14, %r14, %r7;");
    let _ = writeln!(out, "    and.b32 %r15, %r14, 3;");
    let _ = writeln!(out, "    shl.b32 %r16, %r14, 6;");
    for kc in 0_u32..4 {
        let rd_b = 20 + kc;
        if kc == 0 {
            let _ = writeln!(out, "    shl.b32 %r17, %r15, 4;");
        } else {
            let _ = writeln!(out, "    xor.b32 %r17, %r15, {kc};");
            let _ = writeln!(out, "    shl.b32 %r17, %r17, 4;");
        }
        let _ = writeln!(out, "    add.u32 %r17, %r16, %r17;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd{rd_b}, %r17;");
        let _ = writeln!(out, "    add.u64 %rd{rd_b}, %rd13, %rd{rd_b};");
    }

    // Zero all FP32 accumulators
    for i in 0..num_accs {
        let _ = writeln!(out, "    mov.f32 %f{i}, {zero_hex};");
    }

    // Alignment predicates for 128-bit vectorized f32 loads along contiguous K (`K % 4 == 0`)
    let _ = writeln!(out, "    and.b32 %r14, %r1, 3;");
    let _ = writeln!(out, "    setp.eq.u32 %p12, %r14, 0;"); // k_aligned4

    // Precompute contiguous-K SRAM store offset `%rd14` (for smem_a) and `%rd15` (for smem_b):
    // row_load = tid >> 2 (0..31 or 0..63), chunk_load = tid & 3 (0..3), k_off = chunk_load * 8
    let _ = writeln!(out, "    shr.u32 %r25, %r5, 2;"); // row_load
    let _ = writeln!(out, "    and.b32 %r15, %r5, 3;"); // chunk_load
    let _ = writeln!(out, "    shl.b32 %r26, %r15, 3;"); // k_off (0, 8, 16, 24)
    let _ = writeln!(out, "    and.b32 %r16, %r25, 3;");
    let _ = writeln!(out, "    xor.b32 %r15, %r15, %r16;");
    let _ = writeln!(out, "    shl.b32 %r14, %r25, 6;");
    let _ = writeln!(out, "    shl.b32 %r15, %r15, 4;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, %r15;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd14, %r14;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd13, %rd14;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd12, %rd14;");

    // Double-buffered K-loop (stage 0 at offset 0, stage 1 at offset stage_bytes)
    let _ = writeln!(out, "    mov.u32 %r29, 0;"); // k_blk
    let _ = writeln!(out, "    setp.ge.u32 %p14, %r29, %r1;");
    let _ = writeln!(out, "    @%p14 bra L_TC_EPILOGUE;");

    // Prologue: load k_blk = 0 into stage 0 (`stage_off = 0`)
    emit_load_tile(
        "A_PRO",
        cluster.lhs_prologue,
        false,
        is_128,
        target,
        "%rd0",
        "%rd12",
        "%rd14",
        "%r3",
        "%r0",
        0,
        out,
    );
    emit_load_tile(
        "B_PRO",
        cluster.rhs_prologue,
        true,
        is_128,
        target,
        "%rd1",
        "%rd13",
        "%rd15",
        "%r4",
        "%r2",
        0,
        out,
    );
    let _ = writeln!(out, "    bar.sync 0;");

    // Main double-buffered ping-pong K-loop:
    // Stage 0 computes on cur=0 while loading k_blk+32 into nxt=stage_bytes;
    // Stage 1 computes on cur=stage_bytes while loading k_blk+32 into nxt=0.
    let _ = writeln!(out, "L_TC_KLOOP:");
    for (st, cur_off, nxt_off) in [(0_u32, 0_u32, stage_bytes), (1, stage_bytes, 0)] {
        let _ = writeln!(out, "    add.u32 %r29, %r29, 32;");
        let _ = writeln!(out, "    setp.lt.u32 %p8, %r29, %r1;");
        // Compute current tile while next stage is clean (note: load writes strictly to `nxt_off`!).
        let _ = writeln!(out, "    @!%p8 bra L_TC_COMP_{st};");
        emit_load_tile(
            &format!("A_S{st}"),
            cluster.lhs_prologue,
            false,
            is_128,
            target,
            "%rd0",
            "%rd12",
            "%rd14",
            "%r3",
            "%r0",
            nxt_off,
            out,
        );
        emit_load_tile(
            &format!("B_S{st}"),
            cluster.rhs_prologue,
            true,
            is_128,
            target,
            "%rd1",
            "%rd13",
            "%rd15",
            "%r4",
            "%r2",
            nxt_off,
            out,
        );
        let _ = writeln!(out, "L_TC_COMP_{st}:");
        emit_mma_stage(cur_off, n_halves, n8_subs, target, out);
        let _ = writeln!(out, "    @!%p8 bra L_TC_EPILOGUE;");
        let _ = writeln!(out, "    bar.sync 0;");
    }
    let _ = writeln!(out, "    bra L_TC_KLOOP;");

    // ==================== SRAM-STAGED COALESCED ARBITRARY-DAG EPILOGUE ====================
    let _ = writeln!(out, "L_TC_EPILOGUE:");
    emit_sram_epilogue(cluster, is_128, n8_subs, out);

    let _ = writeln!(out, "L_TC_RET:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Emit in-register `t1.58` STE threshold quantize on `reg_f`:
/// `x > 0.5 ? 1.0 : (x < -0.5 ? -1.0 : 0.0)`. Uses `%p13`, `%fe0` (dead during K-loop!).
fn emit_t158_ste_in_reg(reg_f: &str, out: &mut String) {
    let p05 = ptx_f32_hex(0.5);
    let n05 = ptx_f32_hex(-0.5);
    let one = ptx_f32_hex(1.0);
    let neg1 = ptx_f32_hex(-1.0);
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(out, "    setp.ge.f32 %p13, {reg_f}, {p05};");
    let _ = writeln!(out, "    selp.f32 %fe0, {one}, {zero}, %p13;");
    let _ = writeln!(out, "    setp.le.f32 %p13, {reg_f}, {n05};");
    let _ = writeln!(out, "    selp.f32 {reg_f}, {neg1}, %fe0, %p13;");
}

/// Convert two f32 registers `(f0, f1)` into one packed half2 `.b32` register (`f16x2` on `sm_75`,
/// `bf16x2` on `sm_80`/`sm_90`).
fn emit_pack_half2(target: PtxTarget, dst_rb: &str, f0: &str, f1: &str, out: &mut String) {
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cvt.rn.bf16x2.f32 {dst_rb}, {f1}, {f0};");
    } else {
        let _ = writeln!(out, "    cvt.rn.f16.f32 %rh0, {f0};");
        let _ = writeln!(out, "    cvt.rn.f16.f32 %rh1, {f1};");
        let _ = writeln!(out, "    mov.b32 {dst_rb}, {{%rh0, %rh1}};");
    }
}

/// Convert one f32 register `f0` into a single half `.b16` register `%rh0`.
fn emit_pack_half1(target: PtxTarget, f0: &str, out: &mut String) {
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cvt.rn.bf16x2.f32 %rb0, {f0}, {f0};");
        let _ = writeln!(out, "    mov.b32 {{%rh0, %rh1}}, %rb0;");
    } else {
        let _ = writeln!(out, "    cvt.rn.f16.f32 %rh0, {f0};");
    }
}

/// Cooperatively load one `[tile_mn, 32]` operand tile from FP32 HBM into XOR-swizzled half SRAM.
///
/// For `A` (`is_b = false`): `Direct` means HBM is `[M, K]` (contiguous K); `Transpose2D` means `[K, M]`.
/// For `B` (`is_b = true`):  `Transpose2D` means HBM is `[N, K]` (contiguous K); `Direct` means `[K, N]`.
#[allow(clippy::too_many_arguments)]
fn emit_load_tile(
    tag: &str,
    prologue: TcPrologue,
    is_b: bool,
    is_128: bool,
    target: PtxTarget,
    g_base_rd: &str,
    smem_base_rd: &str,
    smem_contig_rd: &str,
    mn_base_r: &str,
    mn_lim_r: &str,
    stage_off: u32,
    out: &mut String,
) {
    let contiguous_k = if is_b {
        prologue.is_transposed()
    } else {
        !prologue.is_transposed()
    };
    let do_ste = prologue.is_t158_ste();
    let zero_hex = ptx_f32_hex(0.0);

    if contiguous_k {
        // Matrix in HBM is `[MN, K]` row-major!
        // Each thread loads 2 rows: `row0 = %r25` (0..31 or 0..63) and `row1 = row0 + row_step`,
        // 8 consecutive K elements starting at `k_col = %r29 + %r26`.
        let row_step: u32 = if is_128 { 64 } else { 32 };
        let half_stage_bytes: u32 = row_step * 64; // 2048 or 4096
        let _ = writeln!(out, "    add.u32 %r30, %r29, %r26;"); // k_col
        let _ = writeln!(out, "    add.u32 %r31, %r30, 8;");
        let _ = writeln!(out, "    setp.le.u32 %p9, %r31, %r1;"); // k_col + 8 <= K
        let _ = writeln!(out, "    and.pred %p9, %p9, %p12;"); // full_vec_k

        for half in 0_u32..2 {
            let smem_off = stage_off + half * half_stage_bytes;
            let row_add = half * row_step;
            let _ = writeln!(out, "    add.u32 %r32, {mn_base_r}, %r25;");
            if row_add > 0 {
                let _ = writeln!(out, "    add.u32 %r32, %r32, {row_add};");
            }
            let _ = writeln!(out, "    setp.lt.u32 %p10, %r32, {mn_lim_r};");
            let _ = writeln!(out, "    and.pred %p11, %p10, %p9;");
            let _ = writeln!(out, "    mul.wide.u32 %rd24, %r32, %r1;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd25, %r30;");
            let _ = writeln!(out, "    add.u64 %rd24, %rd24, %rd25;");
            let _ = writeln!(out, "    shl.b64 %rd24, %rd24, 2;");
            let _ = writeln!(out, "    add.u64 %rd24, {g_base_rd}, %rd24;");

            let _ = writeln!(out, "    @!%p11 bra L_LD_{tag}_{half}_SC;");
            let _ = writeln!(
                out,
                "    ld.global.v4.f32 {{%fe1, %fe2, %fe3, %fe4}}, [%rd24];"
            );
            let _ = writeln!(
                out,
                "    ld.global.v4.f32 {{%fe5, %fe6, %fe7, %fe8}}, [%rd24+16];"
            );
            let _ = writeln!(out, "    bra L_LD_{tag}_{half}_PK;");

            let _ = writeln!(out, "L_LD_{tag}_{half}_SC:");
            for j in 1_u32..=8 {
                let _ = writeln!(out, "    mov.f32 %fe{j}, {zero_hex};");
            }
            let _ = writeln!(out, "    @!%p10 bra L_LD_{tag}_{half}_PK;");
            for j in 0_u32..8 {
                let fe = j + 1;
                let boff = j * 4;
                let _ = writeln!(out, "    add.u32 %r33, %r30, {j};");
                let _ = writeln!(out, "    setp.lt.u32 %p13, %r33, %r1;");
                let _ = writeln!(out, "    @%p13 ld.global.f32 %fe{fe}, [%rd24+{boff}];");
            }

            let _ = writeln!(out, "L_LD_{tag}_{half}_PK:");
            if do_ste {
                for j in 1_u32..=8 {
                    emit_t158_ste_in_reg(&format!("%fe{j}"), out);
                }
            }
            for pair in 0_u32..4 {
                let f0 = format!("%fe{}", pair * 2 + 1);
                let f1 = format!("%fe{}", pair * 2 + 2);
                emit_pack_half2(target, &format!("%rb{pair}"), &f0, &f1, out);
            }
            if smem_off == 0 {
                let _ = writeln!(
                    out,
                    "    st.shared.v4.b32 [{smem_contig_rd}], {{%rb0, %rb1, %rb2, %rb3}};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    st.shared.v4.b32 [{smem_contig_rd}+{smem_off}], {{%rb0, %rb1, %rb2, %rb3}};"
                );
            }
        }
    } else {
        // Matrix in HBM is `[K, MN]` row-major! Coalesced loads along `MN` across 32 warp lanes,
        // scattered cleanly into XOR-swizzled `smem[mn_local, k_local]` (`st.shared.u16`).
        let k_per_warp: u32 = if is_128 { 4 } else { 8 };
        let mn_segs: u32 = if is_128 { 4 } else { 2 };
        let k_warp_shift: u32 = if is_128 { 2 } else { 3 };

        let _ = writeln!(out, "    shl.b32 %r30, %r6, {k_warp_shift};"); // warp_k_start
        let _ = writeln!(out, "    mov.u32 %r31, 0;"); // ks = 0..k_per_warp
        let _ = writeln!(out, "L_TR_{tag}_K:");
        let _ = writeln!(out, "    setp.ge.u32 %p9, %r31, {k_per_warp};");
        let _ = writeln!(out, "    @%p9 bra L_TR_{tag}_DONE;");
        let _ = writeln!(out, "    add.u32 %r32, %r30, %r31;"); // k_local (0..31)
        let _ = writeln!(out, "    add.u32 %r33, %r29, %r32;"); // g_k
        let _ = writeln!(out, "    setp.lt.u32 %p10, %r33, %r1;"); // g_k < K
        let _ = writeln!(out, "    shr.u32 %r34, %r32, 3;"); // k_chunk (0..3)
        let _ = writeln!(out, "    and.b32 %r35, %r32, 7;"); // k_sub (0..7)
        let _ = writeln!(out, "    shl.b32 %r35, %r35, 1;"); // k_sub * 2
        let _ = writeln!(out, "    mul.wide.u32 %rd24, %r33, {mn_lim_r};"); // g_k * MN

        for seg in 0..mn_segs {
            let seg_off = seg * 32;
            if seg_off == 0 {
                let _ = writeln!(out, "    mov.u32 %r36, %r7;"); // mn_local = lane
            } else {
                let _ = writeln!(out, "    add.u32 %r36, %r7, {seg_off};");
            }
            let _ = writeln!(out, "    add.u32 %r37, {mn_base_r}, %r36;"); // g_mn
            let _ = writeln!(out, "    setp.lt.u32 %p11, %r37, {mn_lim_r};");
            let _ = writeln!(out, "    and.pred %p11, %p10, %p11;");
            let _ = writeln!(out, "    mov.f32 %fe1, {zero_hex};");
            let _ = writeln!(out, "    cvt.u64.u32 %rd25, %r37;");
            let _ = writeln!(out, "    add.u64 %rd25, %rd24, %rd25;");
            let _ = writeln!(out, "    shl.b64 %rd25, %rd25, 2;");
            let _ = writeln!(out, "    add.u64 %rd25, {g_base_rd}, %rd25;");
            let _ = writeln!(out, "    @%p11 ld.global.f32 %fe1, [%rd25];");
            if do_ste {
                emit_t158_ste_in_reg("%fe1", out);
            }
            emit_pack_half1(target, "%fe1", out);

            // smem_off = stage_off + (mn_local << 6) + ((k_chunk ^ (mn_local & 3)) << 4) + k_sub*2
            let _ = writeln!(out, "    and.b32 %r38, %r36, 3;");
            let _ = writeln!(out, "    xor.b32 %r38, %r34, %r38;");
            let _ = writeln!(out, "    shl.b32 %r38, %r38, 4;");
            let _ = writeln!(out, "    shl.b32 %r39, %r36, 6;");
            let _ = writeln!(out, "    add.u32 %r39, %r39, %r38;");
            let _ = writeln!(out, "    add.u32 %r39, %r39, %r35;");
            if stage_off > 0 {
                let _ = writeln!(out, "    add.u32 %r39, %r39, {stage_off};");
            }
            let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r39;");
            let _ = writeln!(out, "    add.u64 %rd26, {smem_base_rd}, %rd26;");
            let _ = writeln!(out, "    st.shared.u16 [%rd26], %rh0;");
        }

        let _ = writeln!(out, "    add.u32 %r31, %r31, 1;");
        let _ = writeln!(out, "    bra L_TR_{tag}_K;");
        let _ = writeln!(out, "L_TR_{tag}_DONE:");
    }
}

/// Emit `ldmatrix.x4` + `mma.sync` across `BK = 32` (`ks = 0..2`) for `cur_off` stage.
fn emit_mma_stage(cur_off: u32, n_halves: u32, n8_subs: u32, target: PtxTarget, out: &mut String) {
    for ks in 0_u32..2 {
        let rd_a_lo = 16 + ks * 2;
        let rd_a_hi = rd_a_lo + 1;
        let rd_b_lo = 20 + ks * 2;
        let rd_b_hi = rd_b_lo + 1;
        if cur_off == 0 {
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd{rd_a_lo}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb20, %rb21, %rb22, %rb23}}, [%rd{rd_a_hi}];"
            );
        } else {
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd{rd_a_lo}+{cur_off}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb20, %rb21, %rb22, %rb23}}, [%rd{rd_a_hi}+{cur_off}];"
            );
        }

        for n_half in 0..n_halves {
            let b_off = cur_off + n_half * 2048;
            if b_off == 0 {
                let _ = writeln!(
                    out,
                    "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb24, %rb25, %rb26, %rb27}}, [%rd{rd_b_lo}];"
                );
                let _ = writeln!(
                    out,
                    "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb28, %rb29, %rb30, %rb31}}, [%rd{rd_b_hi}];"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb24, %rb25, %rb26, %rb27}}, [%rd{rd_b_lo}+{b_off}];"
                );
                let _ = writeln!(
                    out,
                    "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb28, %rb29, %rb30, %rb31}}, [%rd{rd_b_hi}+{b_off}];"
                );
            }
            if target.supports_cp_async() {
                for (m_sub, a0, a1, a2, a3) in [
                    (0_u32, "%rb16", "%rb17", "%rb20", "%rb21"),
                    (1, "%rb18", "%rb19", "%rb22", "%rb23"),
                ] {
                    for (sub_n, b0, b1) in [
                        (0_u32, "%rb24", "%rb28"),
                        (1, "%rb25", "%rb29"),
                        (2, "%rb26", "%rb30"),
                        (3, "%rb27", "%rb31"),
                    ] {
                        let d0 = (m_sub * n8_subs + n_half * 4 + sub_n) * 4;
                        let _ = writeln!(
                            out,
                            "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%f{d0}, %f{}, %f{}, %f{}}}, {{{a0}, {a1}, {a2}, {a3}}}, {{{b0}, {b1}}}, {{%f{d0}, %f{}, %f{}, %f{}}};",
                            d0 + 1,
                            d0 + 2,
                            d0 + 3,
                            d0 + 1,
                            d0 + 2,
                            d0 + 3,
                        );
                    }
                }
            } else {
                for (m_sub, a0, a1) in [(0_u32, "%rb16", "%rb17"), (1, "%rb18", "%rb19")] {
                    for (sub_n, b0) in [(0_u32, "%rb24"), (1, "%rb25"), (2, "%rb26"), (3, "%rb27")]
                    {
                        let d0 = (m_sub * n8_subs + n_half * 4 + sub_n) * 4;
                        let _ = writeln!(
                            out,
                            "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f{d0}, %f{}, %f{}, %f{}}}, {{{a0}, {a1}}}, {{{b0}}}, {{%f{d0}, %f{}, %f{}, %f{}}};",
                            d0 + 1,
                            d0 + 2,
                            d0 + 3,
                            d0 + 1,
                            d0 + 2,
                            d0 + 3,
                        );
                    }
                }
                for (m_sub, a0, a1) in [(0_u32, "%rb20", "%rb21"), (1, "%rb22", "%rb23")] {
                    for (sub_n, b0) in [(0_u32, "%rb28"), (1, "%rb29"), (2, "%rb30"), (3, "%rb31")]
                    {
                        let d0 = (m_sub * n8_subs + n_half * 4 + sub_n) * 4;
                        let _ = writeln!(
                            out,
                            "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f{d0}, %f{}, %f{}, %f{}}}, {{{a0}, {a1}}}, {{{b0}}}, {{%f{d0}, %f{}, %f{}, %f{}}};",
                            d0 + 1,
                            d0 + 2,
                            d0 + 3,
                            d0 + 1,
                            d0 + 2,
                            d0 + 3,
                        );
                    }
                }
            }
        }
    }
}

/// Emit the SRAM-staged, 100%-coalesced arbitrary-DAG register epilogue.
///
/// Reuses `smem` (`16 KiB` for `64x64` = 1 wave of `64x64`, `32 KiB` for `128x128` = 2 waves of
/// `64x128`) so the arbitrary epilogue DAG is emitted ONCE with zero accumulator register clashes!
fn emit_sram_epilogue(cluster: &FusedTcGemmCluster, is_128: bool, n8_subs: u32, out: &mut String) {
    let n_epi_in = cluster.epilogue_inputs.len();
    let n_out = cluster.outputs.len();
    let n_nodes = cluster.epilogue_nodes.len().max(1);
    let tmp_fe_base = n_nodes;

    let epi_in_rd_base = 28_usize;
    let out_rd_base = epi_in_rd_base + n_epi_in;
    for i in 0..n_epi_in {
        let rd = epi_in_rd_base + i;
        let _ = writeln!(out, "    ld.param.u64 %rd{rd}, [p_epi_{i}];");
    }
    for o in 0..n_out {
        let rd = out_rd_base + o;
        let _ = writeln!(out, "    ld.param.u64 %rd{rd}, [p_out_{o}];");
    }

    // Fragment local coordinates:
    // group_id = lane >> 2 (0..7), tid_in_group = lane & 3 (0..3)
    // r_loc0 = (warp_m & 1) * 32 + group_id   (0..39 inside the active 64-row wave!)
    // c_loc0 = warp_n * warp_tile_n + tid_in_group * 2
    let _ = writeln!(out, "    shr.u32 %r20, %r7, 2;"); // group_id
    let _ = writeln!(out, "    and.b32 %r21, %r7, 3;"); // tid_in_group
    let _ = writeln!(out, "    and.b32 %r22, %r8, 1;"); // warp_m_in_wave (0..1)
    let _ = writeln!(out, "    shl.b32 %r22, %r22, 5;");
    let _ = writeln!(out, "    add.u32 %r22, %r22, %r20;"); // r_loc0 (0..39)
    let warp_n_shift = if is_128 { 6_u32 } else { 5_u32 };
    let _ = writeln!(out, "    shl.b32 %r23, %r9, {warp_n_shift};");
    let _ = writeln!(out, "    shl.b32 %r24, %r21, 1;");
    let _ = writeln!(out, "    add.u32 %r23, %r23, %r24;"); // c_loc0

    let wave_cols: u32 = if is_128 { 128 } else { 64 };
    let wave_col_shift: u32 = if is_128 { 7 } else { 6 };
    let wave_col_mask: u32 = wave_cols - 1;
    let wave_elems: u32 = 64 * wave_cols; // 4096 (64x64) or 8192 (128x128)
    let threads: u32 = if is_128 { 256 } else { 128 };
    let waves: u32 = if is_128 { 2 } else { 1 };

    let _ = writeln!(out, "    mov.u32 %r30, 0;"); // wave = 0..waves
    let _ = writeln!(out, "L_EPI_WAVE:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r30, {waves};");
    let _ = writeln!(out, "    @%p0 bra L_TC_RET;");
    let _ = writeln!(out, "    bar.sync 0;");

    if is_128 {
        // Only warps whose (warp_m >> 1) == wave dump into smem[0..32768] this wave!
        let _ = writeln!(out, "    shr.u32 %r31, %r8, 1;");
        let _ = writeln!(out, "    setp.ne.u32 %p1, %r31, %r30;");
        let _ = writeln!(out, "    @%p1 bra L_EPI_DUMP_DONE;");
    }

    // Dump active warps' FP32 accumulators to smem[0..wave_elems*4] via coalesced `st.shared.v2.f32`.
    for m_sub in 0_u32..2 {
        for r_add in [0_u32, 8] {
            let r_off = m_sub * 16 + r_add;
            if r_off == 0 {
                let _ = writeln!(out, "    shl.b32 %r32, %r22, {wave_col_shift};");
            } else {
                let _ = writeln!(out, "    add.u32 %r32, %r22, {r_off};");
                let _ = writeln!(out, "    shl.b32 %r32, %r32, {wave_col_shift};");
            }
            let _ = writeln!(out, "    add.u32 %r32, %r32, %r23;");
            let _ = writeln!(out, "    shl.b32 %r32, %r32, 2;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd24, %r32;");
            let _ = writeln!(out, "    add.u64 %rd24, %rd12, %rd24;");

            for nt in 0..n8_subs {
                let d0 = (m_sub * n8_subs + nt) * 4 + if r_add == 0 { 0 } else { 2 };
                let col_bytes = nt * 8 * 4;
                if col_bytes == 0 {
                    let _ = writeln!(
                        out,
                        "    st.shared.v2.f32 [%rd24], {{%f{d0}, %f{}}};",
                        d0 + 1
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "    st.shared.v2.f32 [%rd24+{col_bytes}], {{%f{d0}, %f{}}};",
                        d0 + 1
                    );
                }
            }
        }
    }

    if is_128 {
        let _ = writeln!(out, "L_EPI_DUMP_DONE:");
    }
    let _ = writeln!(out, "    bar.sync 0;");

    // Coalesced loop over all `wave_elems` elements in this 64-row wave (`32` iters/thread).
    let _ = writeln!(out, "    shl.b32 %r33, %r30, 6;"); // wave_row_base = wave * 64
    let _ = writeln!(out, "    add.u32 %r33, %r3, %r33;"); // m_wave_base = m_base + wave * 64
    let _ = writeln!(out, "    mov.u32 %r34, %r5;"); // elem_idx = tid
    let _ = writeln!(out, "L_EPI_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r34, {wave_elems};");
    let _ = writeln!(out, "    @%p2 bra L_EPI_WAVE_NEXT;");

    let _ = writeln!(out, "    shr.u32 %r35, %r34, {wave_col_shift};"); // r_loc (0..63)
    let _ = writeln!(out, "    and.b32 %r36, %r34, {wave_col_mask};"); // c_loc
    let _ = writeln!(out, "    add.u32 %r37, %r33, %r35;"); // g_row
    let _ = writeln!(out, "    add.u32 %r38, %r4, %r36;"); // g_col
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r37, %r0;");
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r38, %r2;");
    let _ = writeln!(out, "    and.pred %p3, %p3, %p4;");
    let _ = writeln!(out, "    @!%p3 bra L_EPI_NEXT;");

    // Load `%fe0` = exact FP32 TC MatMul accumulator from smem!
    let _ = writeln!(out, "    shl.b32 %r39, %r34, 2;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd24, %r39;");
    let _ = writeln!(out, "    add.u64 %rd24, %rd12, %rd24;");
    let _ = writeln!(out, "    ld.shared.f32 %fe0, [%rd24];");

    // Precompute zero-division byte offsets:
    // %rd25 = (g_row * N + g_col) * 4 (Full), %rd26 = g_col * 4 (RowLastDim), %rd27 = g_row * 4 (ColRepeatLast)
    let _ = writeln!(out, "    mul.wide.u32 %rd25, %r37, %r2;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r38;");
    let _ = writeln!(out, "    add.u64 %rd25, %rd25, %rd26;");
    let _ = writeln!(out, "    shl.b64 %rd25, %rd25, 2;");
    let _ = writeln!(out, "    shl.b64 %rd26, %rd26, 2;");
    let _ = writeln!(out, "    mul.wide.u32 %rd27, %r37, 4;");

    // Evaluate arbitrary compiler-synthesized epilogue DAG (`1..epilogue_nodes.len()`) into `%fe{idx}`!
    for (idx, op) in cluster.epilogue_nodes.iter().enumerate().skip(1) {
        let dst = format!("%fe{idx}");
        emit_tc_epilogue_op(op, &dst, epi_in_rd_base, tmp_fe_base, out);
    }

    // Write every live-out tensor (coalesced along `g_col`!).
    for (o_idx, fo) in cluster.outputs.iter().enumerate() {
        let base_rd = out_rd_base + o_idx;
        let src_fe = format!("%fe{}", fo.local_node);
        let store_reg = if fo.dtype == DType::Bf16 {
            let r_tmp = format!("%fe{tmp_fe_base}");
            let _ = writeln!(out, "    mov.f32 {r_tmp}, {src_fe};");
            emit_inline_bf16_round_with_base(&r_tmp, 14, "%p13", out);
            r_tmp
        } else {
            src_fe
        };
        let _ = writeln!(out, "    add.u64 %rd24, %rd{base_rd}, %rd25;");
        let _ = writeln!(out, "    st.global.f32 [%rd24], {store_reg};");
    }

    let _ = writeln!(out, "L_EPI_NEXT:");
    let _ = writeln!(out, "    add.u32 %r34, %r34, {threads};");
    let _ = writeln!(out, "    bra L_EPI_LOOP;");

    let _ = writeln!(out, "L_EPI_WAVE_NEXT:");
    let _ = writeln!(out, "    add.u32 %r30, %r30, 1;");
    let _ = writeln!(out, "    bra L_EPI_WAVE;");
}

fn emit_tc_epilogue_op(
    op: &TcEpilogueOp,
    dst: &str,
    epi_in_rd_base: usize,
    tmp_fe_base: usize,
    out: &mut String,
) {
    let one_hex = ptx_f32_hex(1.0);
    let neg1_hex = ptx_f32_hex(-1.0);
    let zero_hex = ptx_f32_hex(0.0);
    let p05_hex = ptx_f32_hex(0.5);
    let n05_hex = ptx_f32_hex(-0.5);

    match op {
        TcEpilogueOp::MatMulAcc => {}
        TcEpilogueOp::LoadInput {
            input_idx,
            broadcast,
        } => {
            let base_rd = epi_in_rd_base + input_idx;
            match broadcast {
                BroadcastMode::Full => {
                    let _ = writeln!(out, "    add.u64 %rd24, %rd{base_rd}, %rd25;");
                    let _ = writeln!(out, "    ld.global.f32 {dst}, [%rd24];");
                }
                BroadcastMode::RowLastDim => {
                    let _ = writeln!(out, "    add.u64 %rd24, %rd{base_rd}, %rd26;");
                    let _ = writeln!(out, "    ld.global.f32 {dst}, [%rd24];");
                }
                BroadcastMode::ColRepeatLast => {
                    let _ = writeln!(out, "    add.u64 %rd24, %rd{base_rd}, %rd27;");
                    let _ = writeln!(out, "    ld.global.f32 {dst}, [%rd24];");
                }
                BroadcastMode::Scalar => {
                    let _ = writeln!(out, "    ld.global.f32 {dst}, [%rd{base_rd}];");
                }
            }
        }
        TcEpilogueOp::ConstF32(v) => {
            let hex = ptx_f32_hex(*v);
            let _ = writeln!(out, "    mov.f32 {dst}, {hex};");
        }
        TcEpilogueOp::Binary {
            kind,
            lhs,
            rhs,
            round_bf16,
        } => {
            let l = format!("%fe{lhs}");
            let r = format!("%fe{rhs}");
            match kind {
                BinaryOp::Add => {
                    let _ = writeln!(out, "    add.f32 {dst}, {l}, {r};");
                }
                BinaryOp::Sub => {
                    let _ = writeln!(out, "    sub.f32 {dst}, {l}, {r};");
                }
                BinaryOp::Mul => {
                    let _ = writeln!(out, "    mul.f32 {dst}, {l}, {r};");
                }
                BinaryOp::Div => {
                    let _ = writeln!(out, "    div.rn.f32 {dst}, {l}, {r};");
                }
                BinaryOp::EqMask => {
                    let _ = writeln!(out, "    setp.eq.f32 %p13, {l}, {r};");
                    let _ = writeln!(out, "    selp.f32 {dst}, {one_hex}, {zero_hex}, %p13;");
                }
            }
            if *round_bf16 {
                emit_inline_bf16_round_with_base(dst, 14, "%p13", out);
            }
        }
        TcEpilogueOp::Unary {
            kind,
            input,
            round_bf16,
        } => {
            let src = format!("%fe{input}");
            let t0 = format!("%fe{tmp_fe_base}");
            let _ = writeln!(out, "    mov.f32 {dst}, {src};");
            emit_unary_in_reg(*kind, dst, &t0, "%p13", out);
            if *round_bf16 {
                emit_inline_bf16_round_with_base(dst, 14, "%p13", out);
            }
        }
        TcEpilogueOp::RoundBf16 { input } => {
            let src = format!("%fe{input}");
            let _ = writeln!(out, "    mov.f32 {dst}, {src};");
            emit_inline_bf16_round_with_base(dst, 14, "%p13", out);
        }
        TcEpilogueOp::QuantizeSte { input, dtype } => {
            let src = format!("%fe{input}");
            let t0 = format!("%fe{tmp_fe_base}");
            match dtype {
                DType::T1_58 => {
                    let _ = writeln!(out, "    setp.ge.f32 %p13, {src}, {p05_hex};");
                    let _ = writeln!(out, "    selp.f32 {t0}, {one_hex}, {zero_hex}, %p13;");
                    let _ = writeln!(out, "    setp.le.f32 %p13, {src}, {n05_hex};");
                    let _ = writeln!(out, "    selp.f32 {dst}, {neg1_hex}, {t0}, %p13;");
                }
                DType::U2 => {
                    let three_hex = ptx_f32_hex(3.0);
                    let _ = writeln!(out, "    max.f32 {t0}, {src}, {zero_hex};");
                    let _ = writeln!(out, "    min.f32 {t0}, {t0}, {three_hex};");
                    let _ = writeln!(out, "    add.f32 {t0}, {t0}, {p05_hex};");
                    let _ = writeln!(out, "    cvt.rzi.u32.f32 %r14, {t0};");
                    let _ = writeln!(out, "    cvt.rn.f32.u32 {dst}, %r14;");
                }
                DType::F32
                | DType::Bf16
                | DType::Fp8E4m3
                | DType::Fp8E5m2
                | DType::Fp4
                | DType::I32
                | DType::BitPlane { .. }
                | DType::ProceduralWeight { .. } => {
                    let _ = writeln!(out, "    mov.f32 {dst}, {src};");
                }
            }
        }
    }
}
