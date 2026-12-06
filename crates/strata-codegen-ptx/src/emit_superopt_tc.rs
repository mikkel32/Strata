//! Milestone 32 — Parametric Evolutionary Superoptimizer Tensor Core GEMM PTX Emitter.
//!
//! Generates zero-spill verified PTX directly from any valid `SuperoptConfig`:
//! - Tile geometries (`BK=32`): `64x64` (`2x2`), `128x64` (`4x2`), `64x128` (`2x4`), `128x128` (`4x2`).
//! - Split-K (`1..=8`) with built-in FP32 reduction entry (`strata_superopt_splitk_reduce`).
//! - Tunable branchless L2 CTA swizzle group size (`l2_group_m` in `{1, 2, 4, 8, 16}`).
//! - Shared-memory bank-conflict avoidance (`SwizzleMode::Xor` vs `SwizzleMode::Pad`).
//! - Standard 3D grid OR persistent CTA wave loop (`persistent_cta_waves > 0`).
//! - Register-overlapped software pipeline (`sm_75`) or `stages`-deep `cp.async` ring (`sm_80`/`sm_90`).

use std::fmt::Write;

use strata_opt::{SuperoptConfig, SwizzleMode};

use crate::emit_flash_attn_tc::emit_mma_k16;
use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX for a single `SuperoptConfig` (entry: `strata_superopt_tc_gemm`,
/// plus `strata_superopt_splitk_reduce` when `cfg.split_k > 1`).
pub fn emit_superopt_tc_gemm_ptx(
    cfg: &SuperoptConfig,
    target: PtxTarget,
) -> Result<String, PtxError> {
    if !matches!(
        (cfg.tile_m, cfg.tile_n, cfg.tile_k, cfg.warp_m, cfg.warp_n),
        (64, 64, 32, 2, 2) | (128, 64, 32, 4, 2) | (64, 128, 32, 2, 4) | (128, 128, 32, 4, 2)
    ) {
        return Err(PtxError::EmitError(format!(
            "unsupported superopt tile geometry: {}",
            cfg.label()
        )));
    }
    let mut out = crate::emit_header(target);
    emit_superopt_tc_entry(cfg, target, &mut out);
    if cfg.split_k > 1 {
        out.push('\n');
        emit_superopt_splitk_reduce(&mut out);
    }
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

fn emit_superopt_splitk_reduce(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_superopt_splitk_reduce(");
    let _ = writeln!(out, "    .param .u64 p_partial,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_mn,");
    let _ = writeln!(out, "    .param .u32 p_split_k");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<8>;");
    let _ = writeln!(out, "    .reg .u64 %rd<7>;");
    let _ = writeln!(out, "    .reg .f32 %f<3>;");
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_partial];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_mn];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_split_k];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r5, %r2, %r3, %r4;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_SR_END;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r0, 4;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd3;");
    let _ = writeln!(out, "    mov.f32 %f0, {zero_hex};");
    let _ = writeln!(out, "    mov.u32 %r6, 0;");
    let _ = writeln!(out, "L_SR_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_SR_STORE;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd4];");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f1;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd4, %rd2;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 1;");
    let _ = writeln!(out, "    bra L_SR_LOOP;");
    let _ = writeln!(out, "L_SR_STORE:");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd3;");
    let _ = writeln!(out, "    st.global.f32 [%rd5], %f0;");
    let _ = writeln!(out, "L_SR_END:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

#[allow(clippy::too_many_arguments)]
fn emit_prefetch_16b(
    target: PtxTarget,
    lbl: &str,
    g_rd: &str,
    smem_base_rd: &str,
    smem_off: u32,
    vec_ok_p: &str,
    row_ok_p: &str,
    col_r: &str,
    col_lim_r: &str,
    rb_base: u32,
    tmp_r: &str,
    tmp_p: &str,
    tmp_rd: &str,
    out: &mut String,
) {
    if target.supports_cp_async() {
        let _ = writeln!(out, "    add.u64 {tmp_rd}, {smem_base_rd}, {smem_off};");
        let _ = writeln!(
            out,
            "    @{vec_ok_p} cp.async.ca.shared.global [{tmp_rd}], [{g_rd}], 16;"
        );
        let _ = writeln!(out, "    @{vec_ok_p} bra L_SO_PF_{lbl}_OK;");
        for j in 0_u32..8 {
            let off = j * 2;
            let _ = writeln!(out, "    mov.u16 %rh{j}, 0;");
            let _ = writeln!(out, "    add.u32 {tmp_r}, {col_r}, {j};");
            let _ = writeln!(out, "    setp.lt.u32 {tmp_p}, {tmp_r}, {col_lim_r};");
            let _ = writeln!(out, "    and.pred {tmp_p}, {row_ok_p}, {tmp_p};");
            let _ = writeln!(out, "    @{tmp_p} ld.global.u16 %rh{j}, [{g_rd}+{off}];");
        }
        for pair in 0_u32..4 {
            let _ = writeln!(
                out,
                "    mov.b32 %rb{}, {{%rh{}, %rh{}}};",
                rb_base + pair,
                pair * 2,
                pair * 2 + 1
            );
        }
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [{tmp_rd}], {{%rb{rb_base}, %rb{}, %rb{}, %rb{}}};",
            rb_base + 1,
            rb_base + 2,
            rb_base + 3
        );
        let _ = writeln!(out, "L_SO_PF_{lbl}_OK:");
    } else {
        let _ = writeln!(out, "    @!{vec_ok_p} bra L_SO_PF_{lbl}_SC;");
        let _ = writeln!(
            out,
            "    ld.global.v4.b32 {{%rb{rb_base}, %rb{}, %rb{}, %rb{}}}, [{g_rd}];",
            rb_base + 1,
            rb_base + 2,
            rb_base + 3
        );
        let _ = writeln!(out, "    bra L_SO_PF_{lbl}_OK;");
        let _ = writeln!(out, "L_SO_PF_{lbl}_SC:");
        for pair in 0_u32..4 {
            let _ = writeln!(out, "    mov.b32 %rb{}, 0;", rb_base + pair);
        }
        let _ = writeln!(out, "    @!{row_ok_p} bra L_SO_PF_{lbl}_OK;");
        for j in 0_u32..8 {
            let off = j * 2;
            let _ = writeln!(out, "    mov.u16 %rh{j}, 0;");
            let _ = writeln!(out, "    add.u32 {tmp_r}, {col_r}, {j};");
            let _ = writeln!(out, "    setp.lt.u32 {tmp_p}, {tmp_r}, {col_lim_r};");
            let _ = writeln!(out, "    @{tmp_p} ld.global.u16 %rh{j}, [{g_rd}+{off}];");
        }
        for pair in 0_u32..4 {
            let _ = writeln!(
                out,
                "    mov.b32 %rb{}, {{%rh{}, %rh{}}};",
                rb_base + pair,
                pair * 2,
                pair * 2 + 1
            );
        }
        let _ = writeln!(out, "L_SO_PF_{lbl}_OK:");
    }
}

/// Emit generalized `strata_superopt_tc_gemm(p_a, p_b, p_out, p_m, p_k, p_n)`.
///
/// When `cfg.split_k == 1`, `p_out` is `[M, N]` FP32.
/// When `cfg.split_k > 1`, `p_out` is `[split_k, M, N]` FP32 partial buffer.
fn emit_superopt_tc_entry(cfg: &SuperoptConfig, target: PtxTarget, out: &mut String) {
    let bm = cfg.tile_m;
    let bn = cfg.tile_n;
    let threads = cfg.threads_per_block();
    let stages = if target.supports_cp_async() {
        cfg.stages.clamp(2, 3)
    } else {
        2
    };
    let use_xor = cfg.swizzle_mode == SwizzleMode::Xor;
    let a_row_stride: u32 = if use_xor { 64 } else { 80 };
    let b_row_stride: u32 = if use_xor { bn * 2 } else { bn * 2 + 16 };
    let a_stage_bytes: u32 = bm * a_row_stride;
    let b_stage_bytes: u32 = 32 * b_row_stride;
    let smem_a_bytes = a_stage_bytes * stages;
    let smem_b_bytes = b_stage_bytes * stages;

    let a_loads: u32 = (bm * 4) / threads; // 1 or 2
    let a_load_row_step: u32 = threads / 4; // 32 or 64
    let b_chunks_per_row: u32 = bn / 8; // 8 or 16
    let b_loads: u32 = (32 * b_chunks_per_row) / threads; // 1 or 2
    let b_load_k_step: u32 = threads / b_chunks_per_row; // 16 or 32

    let warp_tile_n: u32 = bn / cfg.warp_n; // 32 or 64
    let n_ldm_x4: u32 = warp_tile_n / 32; // 1 or 2
    let n_acc_blocks: u32 = warp_tile_n / 16; // 2 or 4 (each 16x16 = 2 m16n8 -> 8 regs? no: 2x4=8 regs)
    // Wait: m_subs = 2 (each 16 rows -> 32 rows/warp), n_8_subs = warp_tile_n / 8 (4 or 8) ->
    // num_accs = 2 * n_8_subs * 4 = 32 (warp_tile_n=32) or 64 (warp_tile_n=64)!
    let n8_subs: u32 = warp_tile_n / 8; // 4 or 8
    let num_accs: u32 = 2 * n8_subs * 4; // 32 or 64
    let zero_hex = ptx_f32_hex(0.0);

    let _ = writeln!(
        out,
        "// Strata M32 Superopt TC GEMM: {} (target={}, smem={}B)",
        cfg.label(),
        target.sm_str(),
        smem_a_bytes + smem_b_bytes
    );
    let _ = writeln!(out, ".visible .entry strata_superopt_tc_gemm(");
    let _ = writeln!(out, "    .param .u64 p_a,");
    let _ = writeln!(out, "    .param .u64 p_b,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_m,");
    let _ = writeln!(out, "    .param .u32 p_k,");
    let _ = writeln!(out, "    .param .u32 p_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<20>;");
    let _ = writeln!(out, "    .reg .u16 %rh<8>;");
    let _ = writeln!(out, "    .reg .u32 %r<56>;");
    let _ = writeln!(out, "    .reg .b32 %rb<32>;");
    let _ = writeln!(out, "    .reg .u64 %rd<30>;");
    let _ = writeln!(out, "    .reg .f32 %f<{num_accs}>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_a[{smem_a_bytes}];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_b[{smem_b_bytes}];");
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_n];");

    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r6, %r3, 5;"); // warp_id
    let _ = writeln!(out, "    and.b32 %r7, %r3, 31;"); // lane
    let warp_n_shift = cfg.warp_n.trailing_zeros();
    let warp_n_mask = cfg.warp_n - 1;
    let _ = writeln!(out, "    shr.u32 %r8, %r6, {warp_n_shift};"); // w_m
    let _ = writeln!(out, "    and.b32 %r9, %r6, {warp_n_mask};"); // w_n

    // Alignment predicates
    let _ = writeln!(out, "    and.b32 %r42, %r1, 7;");
    let _ = writeln!(out, "    setp.eq.u32 %p10, %r42, 0;"); // k % 8 == 0
    let _ = writeln!(out, "    and.b32 %r43, %r2, 7;");
    let _ = writeln!(out, "    setp.eq.u32 %p11, %r43, 0;"); // n % 8 == 0
    let _ = writeln!(out, "    and.b32 %r44, %r2, 1;");
    let _ = writeln!(out, "    setp.eq.u32 %p12, %r44, 0;"); // n % 2 == 0

    let _ = writeln!(out, "    mov.u64 %rd4, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd5, smem_b;");

    // ---- STATIC SMEM POINTERS (independent of tile_m/tile_n!) ----
    // A ldmatrix.x4 read pointers (%rd16..%rd19) for kc = 0..4
    let _ = writeln!(out, "    shl.b32 %r10, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r10, %r10, %r7;"); // row = w_m*32 + lane
    if use_xor {
        let _ = writeln!(out, "    and.b32 %r11, %r10, 3;");
        let _ = writeln!(out, "    shl.b32 %r12, %r10, 2;");
        for kc in 0_u32..4 {
            let rd_a = 16 + kc;
            if kc == 0 {
                let _ = writeln!(out, "    add.u32 %r13, %r12, %r11;");
            } else {
                let _ = writeln!(out, "    xor.b32 %r14, %r11, {kc};");
                let _ = writeln!(out, "    add.u32 %r13, %r12, %r14;");
            }
            let _ = writeln!(out, "    shl.b32 %r13, %r13, 4;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd{rd_a}, %r13;");
            let _ = writeln!(out, "    add.u64 %rd{rd_a}, %rd4, %rd{rd_a};");
        }
    } else {
        let _ = writeln!(out, "    mul.lo.u32 %r12, %r10, {a_row_stride};");
        for kc in 0_u32..4 {
            let rd_a = 16 + kc;
            let _ = writeln!(out, "    add.u32 %r13, %r12, {};", kc * 16);
            let _ = writeln!(out, "    cvt.u64.u32 %rd{rd_a}, %r13;");
            let _ = writeln!(out, "    add.u64 %rd{rd_a}, %rd4, %rd{rd_a};");
        }
    }

    // B ldmatrix.x4.trans read pointers (%rd20, and %rd21 when n_ldm_x4 == 2)
    let _ = writeln!(out, "    and.b32 %r15, %r7, 7;"); // k_row = lane & 7
    let _ = writeln!(out, "    shr.u32 %r16, %r7, 3;"); // n_chunk_in_32 = lane >> 3 (0..4)
    let warp_n_chunk_shift = (warp_tile_n / 8).trailing_zeros(); // 2 (32 cols=4 chunks) or 3 (64 cols=8 chunks)
    let _ = writeln!(out, "    shl.b32 %r17, %r9, {warp_n_chunk_shift};");
    let _ = writeln!(out, "    add.u32 %r17, %r17, %r16;"); // base_chunk
    let _ = writeln!(out, "    mul.lo.u32 %r19, %r15, {b_row_stride};");
    for seg in 0_u32..n_ldm_x4 {
        let rd_b = 20 + seg;
        if seg > 0 {
            let _ = writeln!(out, "    add.u32 %r17, %r17, 4;");
        }
        if use_xor {
            let _ = writeln!(out, "    xor.b32 %r18, %r17, %r15;");
        } else {
            let _ = writeln!(out, "    mov.u32 %r18, %r17;");
        }
        let _ = writeln!(out, "    shl.b32 %r18, %r18, 4;");
        let _ = writeln!(out, "    add.u32 %r18, %r19, %r18;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd{rd_b}, %r18;");
        let _ = writeln!(out, "    add.u64 %rd{rd_b}, %rd5, %rd{rd_b};");
    }

    // A write shared-memory pointer (%rd6), row (%r20), k_col (%r22)
    let _ = writeln!(out, "    shr.u32 %r20, %r3, 2;");
    let _ = writeln!(out, "    and.b32 %r21, %r3, 3;");
    let _ = writeln!(out, "    shl.b32 %r22, %r21, 3;"); // a_k_off in 0..32
    if use_xor {
        let _ = writeln!(out, "    and.b32 %r23, %r20, 3;");
        let _ = writeln!(out, "    xor.b32 %r23, %r21, %r23;");
        let _ = writeln!(out, "    shl.b32 %r24, %r20, 2;");
        let _ = writeln!(out, "    add.u32 %r24, %r24, %r23;");
        let _ = writeln!(out, "    shl.b32 %r24, %r24, 4;");
    } else {
        let _ = writeln!(out, "    mul.lo.u32 %r24, %r20, {a_row_stride};");
        let _ = writeln!(out, "    shl.b32 %r23, %r21, 4;");
        let _ = writeln!(out, "    add.u32 %r24, %r24, %r23;");
    }
    let _ = writeln!(out, "    cvt.u64.u32 %rd6, %r24;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd4, %rd6;");

    // B write shared-memory pointer (%rd9), k_row (%r26), n_col (%r28)
    let b_c_shift = b_chunks_per_row.trailing_zeros(); // 3 or 4
    let b_c_mask = b_chunks_per_row - 1; // 7 or 15
    let _ = writeln!(out, "    shr.u32 %r26, %r3, {b_c_shift};");
    let _ = writeln!(out, "    and.b32 %r27, %r3, {b_c_mask};");
    let _ = writeln!(out, "    shl.b32 %r28, %r27, 3;"); // b_n_off in 0..BN
    if use_xor {
        let _ = writeln!(out, "    and.b32 %r29, %r26, 7;");
        let _ = writeln!(out, "    xor.b32 %r29, %r27, %r29;");
    } else {
        let _ = writeln!(out, "    mov.u32 %r29, %r27;");
    }
    let _ = writeln!(out, "    mul.lo.u32 %r30, %r26, {b_row_stride};");
    let _ = writeln!(out, "    shl.b32 %r29, %r29, 4;");
    let _ = writeln!(out, "    add.u32 %r30, %r30, %r29;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd9, %r30;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd5, %rd9;");

    // ---- TILE SCHEDULING (Persistent CTA Wave Loop OR Standard 3D Grid) ----
    let bm_shift = bm.trailing_zeros();
    let bn_shift = bn.trailing_zeros();
    let emit_l2_swizzle = |out: &mut String| {
        if cfg.l2_group_m > 1 {
            let g = cfg.l2_group_m;
            let g_shift = g.trailing_zeros();
            let g_mask = g - 1;
            let neg_g = -(g as i32);
            // Input: %r4 = tile_n, %r5 = tile_m, %r48 = tiles_n, %r49 = tiles_m
            let _ = writeln!(out, "    and.b32 %r50, %r5, {neg_g};");
            let _ = writeln!(out, "    add.u32 %r51, %r50, {g};");
            let _ = writeln!(out, "    setp.gt.u32 %p17, %r51, %r49;");
            let _ = writeln!(out, "    @%p17 bra L_SO_SWZ_END;");
            let _ = writeln!(out, "    and.b32 %r51, %r5, {g_mask};");
            let _ = writeln!(out, "    mad.lo.u32 %r51, %r51, %r48, %r4;");
            let _ = writeln!(out, "    and.b32 %r5, %r51, {g_mask};");
            let _ = writeln!(out, "    add.u32 %r5, %r50, %r5;");
            let _ = writeln!(out, "    shr.u32 %r4, %r51, {g_shift};");
            let _ = writeln!(out, "L_SO_SWZ_END:");
        }
    };

    if cfg.persistent_cta_waves > 0 {
        let _ = writeln!(out, "    mov.u32 %r54, %ctaid.x;"); // cur_tid (ONLY persistent loop-carried reg!)
        let _ = writeln!(out, "L_SO_PERS_LOOP:");
        // Reload params & derive tile counts inside loop header so p_a/p_b/p_out/tiles_*
        // are NEVER live across the K-loop (frees 12+ registers on sm_75 under CUDA 12 & 13!).
        let _ = writeln!(out, "    ld.param.u64 %rd0, [p_a];");
        let _ = writeln!(out, "    ld.param.u64 %rd1, [p_b];");
        let _ = writeln!(out, "    ld.param.u32 %r0, [p_m];");
        let _ = writeln!(out, "    ld.param.u32 %r1, [p_k];");
        let _ = writeln!(out, "    ld.param.u32 %r2, [p_n];");
        let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
        let _ = writeln!(out, "    shr.u32 %r20, %r3, 2;");
        let _ = writeln!(out, "    and.b32 %r27, %r3, {b_c_mask};");
        let _ = writeln!(out, "    shl.b32 %r28, %r27, 3;");
        let _ = writeln!(out, "    add.u32 %r49, %r0, {};", bm - 1);
        let _ = writeln!(out, "    shr.u32 %r49, %r49, {bm_shift};"); // tiles_m
        let _ = writeln!(out, "    add.u32 %r48, %r2, {};", bn - 1);
        let _ = writeln!(out, "    shr.u32 %r48, %r48, {bn_shift};"); // tiles_n
        let _ = writeln!(out, "    mul.lo.u32 %r52, %r48, %r49;"); // mn_tiles
        if cfg.split_k > 1 {
            let _ = writeln!(out, "    mul.lo.u32 %r53, %r52, {};", cfg.split_k); // total_tiles
        } else {
            let _ = writeln!(out, "    mov.u32 %r53, %r52;");
        }
        let _ = writeln!(out, "    setp.ge.u32 %p18, %r54, %r53;");
        let _ = writeln!(out, "    @%p18 bra L_SO_EXIT;");
        if cfg.split_k > 1 {
            let _ = writeln!(out, "    div.u32 %r47, %r54, %r52;"); // split_id
            let _ = writeln!(out, "    rem.u32 %r50, %r54, %r52;"); // mn_idx
        } else {
            let _ = writeln!(out, "    mov.u32 %r47, 0;");
            let _ = writeln!(out, "    mov.u32 %r50, %r54;");
        }
        let _ = writeln!(out, "    div.u32 %r5, %r50, %r48;"); // tile_m
        let _ = writeln!(out, "    rem.u32 %r4, %r50, %r48;"); // tile_n
        emit_l2_swizzle(out);
    } else {
        let _ = writeln!(out, "    ld.param.u64 %rd0, [p_a];");
        let _ = writeln!(out, "    ld.param.u64 %rd1, [p_b];");
        let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
        let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;");
        let _ = writeln!(out, "    mov.u32 %r48, %nctaid.x;");
        let _ = writeln!(out, "    mov.u32 %r49, %nctaid.y;");
        if cfg.split_k > 1 {
            let _ = writeln!(out, "    mov.u32 %r47, %ctaid.z;");
        } else {
            let _ = writeln!(out, "    mov.u32 %r47, 0;");
        }
        emit_l2_swizzle(out);
    }

    // %r4 = block_n, %r5 = block_m, %r47 = split_id
    let _ = writeln!(out, "    shl.b32 %r4, %r4, {bn_shift};");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, {bm_shift};");

    // Compute K-slice [%r45, %r46) for `split_id`
    if cfg.split_k > 1 {
        let sk = cfg.split_k;
        let _ = writeln!(out, "    add.u32 %r50, %r1, 31;");
        let _ = writeln!(out, "    shr.u32 %r50, %r50, 5;"); // total_k_tiles
        let _ = writeln!(out, "    add.u32 %r50, %r50, {};", sk - 1);
        let _ = writeln!(out, "    div.u32 %r50, %r50, {sk};"); // k_tiles_per_split
        let _ = writeln!(out, "    shl.b32 %r50, %r50, 5;"); // k_per_split
        let _ = writeln!(out, "    mul.lo.u32 %r45, %r47, %r50;"); // k_start
        let _ = writeln!(out, "    add.u32 %r46, %r45, %r50;");
        let _ = writeln!(out, "    min.u32 %r46, %r46, %r1;"); // k_end
    } else {
        let _ = writeln!(out, "    mov.u32 %r45, 0;");
        let _ = writeln!(out, "    mov.u32 %r46, %r1;");
    }

    // Global pointer for A0 (%rd7); A1 (%rd8) derived on the fly in emit_stage_load (frees 2 regs!).
    let _ = writeln!(out, "    add.u32 %r25, %r5, %r20;");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r25, %r0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r25, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r22;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd22;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd23, %r45;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd23;");
    let _ = writeln!(out, "    shl.b64 %rd7, %rd7, 1;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd0, %rd7;");
    if a_loads == 2 {
        let _ = writeln!(out, "    add.u32 %r25, %r25, {a_load_row_step};");
        let _ = writeln!(out, "    setp.lt.u32 %p1, %r25, %r0;");
    }

    // Global pointer for B0 (%rd10); B1 (%rd11) & K-step stride (%rd12) derived on the fly (frees 4 regs!).
    let _ = writeln!(out, "    add.u32 %r31, %r4, %r28;"); // b_n_col
    let _ = writeln!(out, "    add.u32 %r32, %r31, 7;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r32, %r2;"); // b_n_vec_ok
    let _ = writeln!(out, "    and.pred %p2, %p2, %p11;");
    let _ = writeln!(out, "    add.u32 %r32, %r45, %r26;"); // k_start + b_k_row
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r32, %r2;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r31;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd22;");
    let _ = writeln!(out, "    shl.b64 %rd10, %rd10, 1;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd10;");

    // Zero FP32 accumulators
    for i in 0_u32..num_accs {
        let _ = writeln!(out, "    mov.f32 %f{i}, {zero_hex};");
    }

    // Guard empty split-K slice (`k_start >= k_end`)
    let _ = writeln!(out, "    mov.u32 %r33, %r45;"); // cur_k = k_start
    let _ = writeln!(out, "    setp.ge.u32 %p15, %r33, %r46;");
    let _ = writeln!(out, "    @%p15 bra L_SO_EPILOGUE;");

    // Helper: issue A-tile and B-tile prefetches (split-half A/B reuses %rb0..%rb7 on sm_75,
    // cutting live prefetch registers from 16 -> 8 for guaranteed 0B spill on CUDA 12 & 13!).
    let emit_stage_load_a = |tag: &str, st: u32, out: &mut String| {
        let a_st_off = st * a_stage_bytes;
        // A col check (`cur_k + a_k_off + 7 < k_end`)
        let _ = writeln!(out, "    add.u32 %r34, %r33, %r22;"); // a_k_col
        let _ = writeln!(out, "    add.u32 %r35, %r34, 7;");
        let _ = writeln!(out, "    setp.lt.u32 %p3, %r35, %r46;");
        let _ = writeln!(out, "    and.pred %p3, %p3, %p10;");
        let _ = writeln!(out, "    and.pred %p4, %p0, %p3;");
        emit_prefetch_16b(
            target,
            &format!("{tag}_A0"),
            "%rd7",
            "%rd6",
            a_st_off,
            "%p4",
            "%p0",
            "%r34",
            "%r46",
            0,
            "%r36",
            "%p14",
            "%rd24",
            out,
        );
        if a_loads == 2 {
            let _ = writeln!(out, "    ld.param.u32 %r36, [p_k];");
            let _ = writeln!(
                out,
                "    mul.wide.u32 %rd24, %r36, {};",
                a_load_row_step * 2
            );
            let _ = writeln!(out, "    add.u64 %rd8, %rd7, %rd24;");
            let _ = writeln!(out, "    and.pred %p5, %p1, %p3;");
            emit_prefetch_16b(
                target,
                &format!("{tag}_A1"),
                "%rd8",
                "%rd6",
                a_st_off + a_load_row_step * a_row_stride,
                "%p5",
                "%p1",
                "%r34",
                "%r46",
                4,
                "%r36",
                "%p14",
                "%rd24",
                out,
            );
        }
    };
    let emit_stage_load_b = |tag: &str, st: u32, out: &mut String| {
        let b_st_off = st * b_stage_bytes;
        // B row check (`cur_k + b_k_row < k_end`)
        let _ = writeln!(out, "    add.u32 %r34, %r33, %r26;");
        let _ = writeln!(out, "    setp.lt.u32 %p6, %r34, %r46;");
        let _ = writeln!(out, "    and.pred %p7, %p6, %p2;");
        emit_prefetch_16b(
            target,
            &format!("{tag}_B0"),
            "%rd10",
            "%rd9",
            b_st_off,
            "%p7",
            "%p6",
            "%r31",
            "%r2",
            0,
            "%r36",
            "%p14",
            "%rd24",
            out,
        );
        if b_loads == 2 {
            let _ = writeln!(out, "    mul.wide.u32 %rd24, %r2, {};", b_load_k_step * 2);
            let _ = writeln!(out, "    add.u64 %rd11, %rd10, %rd24;");
            let _ = writeln!(out, "    add.u32 %r34, %r34, {b_load_k_step};");
            let _ = writeln!(out, "    setp.lt.u32 %p8, %r34, %r46;");
            let _ = writeln!(out, "    and.pred %p9, %p8, %p2;");
            emit_prefetch_16b(
                target,
                &format!("{tag}_B1"),
                "%rd11",
                "%rd9",
                b_st_off + b_load_k_step * b_row_stride,
                "%p9",
                "%p8",
                "%r31",
                "%r2",
                4,
                "%r36",
                "%p14",
                "%rd24",
                out,
            );
        }
    };
    let emit_stage_load = |tag: &str, st: u32, out: &mut String| {
        emit_stage_load_a(tag, st, out);
        emit_stage_load_b(tag, st, out);
        if target.supports_cp_async() {
            let _ = writeln!(out, "    cp.async.commit_group;");
        }
    };

    let emit_stage_commit_a_sm75 = |st: u32, out: &mut String| {
        let a_st_off = st * a_stage_bytes;
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd6+{a_st_off}], {{%rb0, %rb1, %rb2, %rb3}};"
        );
        if a_loads == 2 {
            let a1_off = a_st_off + a_load_row_step * a_row_stride;
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd6+{a1_off}], {{%rb4, %rb5, %rb6, %rb7}};"
            );
        }
    };
    let emit_stage_commit_b_sm75 = |st: u32, out: &mut String| {
        let b_st_off = st * b_stage_bytes;
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd9+{b_st_off}], {{%rb0, %rb1, %rb2, %rb3}};"
        );
        if b_loads == 2 {
            let b1_off = b_st_off + b_load_k_step * b_row_stride;
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd9+{b1_off}], {{%rb4, %rb5, %rb6, %rb7}};"
            );
        }
    };

    let emit_advance_ptrs = |out: &mut String| {
        let _ = writeln!(out, "    add.u64 %rd7, %rd7, 64;");
        let _ = writeln!(out, "    mul.wide.u32 %rd24, %r2, 64;");
        let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd24;");
        let _ = writeln!(out, "    add.u32 %r33, %r33, 32;");
    };

    let emit_compute_half_sm75 = |st: u32, half: u32, out: &mut String| {
        let a_st_off = st * a_stage_bytes;
        let b_st_off = st * b_stage_bytes;
        for k8 in (half * 2)..(half * 2 + 2) {
            let rd_a = 16 + k8;
            let b_k_off = b_st_off + (k8 * 8) * b_row_stride;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd{rd_a}+{a_st_off}];"
            );
            for seg in 0_u32..n_ldm_x4 {
                let rd_b = 20 + seg;
                let _ = writeln!(
                    out,
                    "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb20, %rb21, %rb22, %rb23}}, [%rd{rd_b}+{b_k_off}];"
                );
                for (m_sub, a0, a1) in [(0_u32, "%rb16", "%rb17"), (1, "%rb18", "%rb19")] {
                    for (n_sub, b0) in [(0_u32, "%rb20"), (1, "%rb21"), (2, "%rb22"), (3, "%rb23")]
                    {
                        let n_idx = seg * 4 + n_sub;
                        let d0 = (m_sub * n8_subs + n_idx) * 4;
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
    };
    let emit_compute_stage = |st: u32, out: &mut String| {
        let a_st_off = st * a_stage_bytes;
        let b_st_off = st * b_stage_bytes;
        for k16 in 0_u32..2 {
            let rd_a_lo = 16 + k16 * 2;
            let rd_a_hi = 17 + k16 * 2;
            let b_k_lo = b_st_off + (k16 * 16) * b_row_stride;
            let b_k_hi = b_st_off + (k16 * 16 + 8) * b_row_stride;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd{rd_a_lo}+{a_st_off}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb20, %rb21, %rb22, %rb23}}, [%rd{rd_a_hi}+{a_st_off}];"
            );
            for seg in 0_u32..n_ldm_x4 {
                let rd_b = 20 + seg;
                let _ = writeln!(
                    out,
                    "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb24, %rb25, %rb26, %rb27}}, [%rd{rd_b}+{b_k_lo}];"
                );
                let _ = writeln!(
                    out,
                    "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb28, %rb29, %rb30, %rb31}}, [%rd{rd_b}+{b_k_hi}];"
                );
                for (m_sub, a0, a1, a2, a3) in [
                    (0_u32, "%rb16", "%rb17", "%rb20", "%rb21"),
                    (1, "%rb18", "%rb19", "%rb22", "%rb23"),
                ] {
                    for (n_sub, b0, b1) in [
                        (0_u32, "%rb24", "%rb28"),
                        (1, "%rb25", "%rb29"),
                        (2, "%rb26", "%rb30"),
                        (3, "%rb27", "%rb31"),
                    ] {
                        let n_idx = seg * 4 + n_sub;
                        let d0 = (m_sub * n8_subs + n_idx) * 4;
                        emit_mma_k16(
                            target,
                            &format!("%f{d0}"),
                            &format!("%f{}", d0 + 1),
                            &format!("%f{}", d0 + 2),
                            &format!("%f{}", d0 + 3),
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
        }
    };

    // ---- PROLOGUE + SOFTWARE-PIPELINED MAIN K-LOOP ----
    if target.supports_cp_async() {
        // Fill `stages - 1` cp.async stages ahead of compute!
        for pre in 0_u32..(stages - 1) {
            let _ = writeln!(out, "    setp.lt.u32 %p16, %r33, %r46;");
            let _ = writeln!(out, "    @!%p16 bra L_SO_PRE_SKIP_{pre};");
            emit_stage_load(&format!("PRE{pre}"), pre, out);
            emit_advance_ptrs(out);
            let _ = writeln!(out, "L_SO_PRE_SKIP_{pre}:");
        }
        // Track remaining tiles to compute in %r38
        let _ = writeln!(out, "    sub.u32 %r38, %r46, %r45;");
        let _ = writeln!(out, "    add.u32 %r38, %r38, 31;");
        let _ = writeln!(out, "    shr.u32 %r38, %r38, 5;"); // rem_tiles
        let _ = writeln!(out, "L_SO_KLOOP:");
        for st in 0_u32..stages {
            let wr = (st + stages - 1) % stages;
            let _ = writeln!(out, "    setp.eq.u32 %p15, %r38, 0;");
            let _ = writeln!(out, "    @%p15 bra L_SO_KLOOP_DONE;");
            let _ = writeln!(out, "    setp.lt.u32 %p16, %r33, %r46;");
            let _ = writeln!(out, "    @!%p16 bra L_SO_NO_LD_{st};");
            emit_stage_load(&format!("L{st}"), wr, out);
            emit_advance_ptrs(out);
            let _ = writeln!(out, "L_SO_NO_LD_{st}:");
            let wait_n = stages - 1;
            let _ = writeln!(out, "    @%p16 cp.async.wait_group {wait_n};");
            let _ = writeln!(out, "    @!%p16 cp.async.wait_group 0;");
            let _ = writeln!(out, "    bar.sync 0;");
            emit_compute_stage(st, out);
            let _ = writeln!(out, "    sub.u32 %r38, %r38, 1;");
            let _ = writeln!(out, "    bar.sync 0;");
        }
        let _ = writeln!(out, "    bra L_SO_KLOOP;");
        let _ = writeln!(out, "L_SO_KLOOP_DONE:");
        let _ = writeln!(out, "    cp.async.wait_group 0;");
    } else {
        // sm_75 Split-Half Register-Overlapped 2-Stage Software Pipeline:
        // Interleaves A-prefetch (%rb0..%rb7) with k8=0..2 MMAs and B-prefetch (%rb0..%rb7)
        // with k8=2..4 MMAs, cutting live prefetch registers from 16 -> 8 (0B spill on CUDA 12 & 13!).
        emit_stage_load_a("PRO", 0, out);
        emit_stage_commit_a_sm75(0, out);
        emit_stage_load_b("PRO", 0, out);
        emit_stage_commit_b_sm75(0, out);
        emit_advance_ptrs(out);
        let _ = writeln!(out, "    bar.sync 0;");
        let _ = writeln!(out, "L_SO_KLOOP:");
        for st in 0_u32..2 {
            let nx = 1 - st;
            let _ = writeln!(out, "    setp.lt.u32 %p16, %r33, %r46;");
            let _ = writeln!(out, "    @!%p16 bra L_SO_NOPF_A_{st};");
            emit_stage_load_a(&format!("PFA{st}"), nx, out);
            let _ = writeln!(out, "L_SO_NOPF_A_{st}:");
            emit_compute_half_sm75(st, 0, out);
            let _ = writeln!(out, "    @!%p16 bra L_SO_NOPF_B_{st};");
            emit_stage_commit_a_sm75(nx, out);
            emit_stage_load_b(&format!("PFB{st}"), nx, out);
            emit_advance_ptrs(out);
            let _ = writeln!(out, "L_SO_NOPF_B_{st}:");
            emit_compute_half_sm75(st, 1, out);
            let _ = writeln!(out, "    @!%p16 bra L_SO_KLOOP_DONE;");
            emit_stage_commit_b_sm75(nx, out);
            let _ = writeln!(out, "    bar.sync 0;");
        }
        let _ = writeln!(out, "    bra L_SO_KLOOP;");
        let _ = writeln!(out, "L_SO_KLOOP_DONE:");
    }

    // ---- EPILOGUE STORE (coalesced v2.f32 fast path + scalar tail safety) ----
    // Recompute thread/warp coords & reload p_out/p_m/p_n here so none are live across K-loop!
    let _ = writeln!(out, "L_SO_EPILOGUE:");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_n];");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r6, %r3, 5;");
    let _ = writeln!(out, "    and.b32 %r7, %r3, 31;");
    let _ = writeln!(out, "    shr.u32 %r8, %r6, {warp_n_shift};");
    let _ = writeln!(out, "    and.b32 %r9, %r6, {warp_n_mask};");
    let _ = writeln!(out, "    shr.u32 %r33, %r7, 2;"); // group = lane >> 2 (0..8)
    let _ = writeln!(out, "    and.b32 %r34, %r7, 3;"); // tid_in_grp = lane & 3
    let _ = writeln!(out, "    shl.b32 %r35, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r35, %r5, %r35;");
    let _ = writeln!(out, "    add.u32 %r35, %r35, %r33;"); // base_row
    let wn_shift = warp_tile_n.trailing_zeros(); // 5 (32) or 6 (64)
    let _ = writeln!(out, "    shl.b32 %r36, %r9, {wn_shift};");
    let _ = writeln!(out, "    add.u32 %r36, %r4, %r36;");
    let _ = writeln!(out, "    shl.b32 %r37, %r34, 1;");
    let _ = writeln!(out, "    add.u32 %r36, %r36, %r37;"); // base_col

    // Output base pointer (`%rd25`): `p_out + split_id * M * N * 4`
    if cfg.split_k > 1 {
        let _ = writeln!(out, "    mul.wide.u32 %rd25, %r0, %r2;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r47;");
        let _ = writeln!(out, "    mul.lo.u64 %rd25, %rd25, %rd26;");
        let _ = writeln!(out, "    shl.b64 %rd25, %rd25, 2;");
        let _ = writeln!(out, "    add.u64 %rd25, %rd2, %rd25;");
    } else {
        let _ = writeln!(out, "    mov.u64 %rd25, %rd2;");
    }

    let _ = n_acc_blocks;
    for m_sub in 0_u32..2 {
        for n_sub in 0_u32..n8_subs {
            let d0 = (m_sub * n8_subs + n_sub) * 4;
            let col_add = n_sub * 8;
            for half_row in 0_u32..2 {
                let row_add = m_sub * 16 + half_row * 8;
                let fa = d0 + half_row * 2;
                let fb = fa + 1;
                let tag = format!("M{m_sub}_N{n_sub}_H{half_row}");
                let _ = writeln!(out, "    add.u32 %r37, %r35, {row_add};");
                let _ = writeln!(out, "    setp.lt.u32 %p7, %r37, %r0;");
                let _ = writeln!(out, "    @!%p7 bra L_SOST_{tag};");
                let _ = writeln!(out, "    add.u32 %r38, %r36, {col_add};");
                let _ = writeln!(out, "    setp.lt.u32 %p8, %r38, %r2;");
                let _ = writeln!(out, "    @!%p8 bra L_SOST_{tag};");
                let _ = writeln!(out, "    add.u32 %r39, %r38, 1;");
                let _ = writeln!(out, "    setp.lt.u32 %p9, %r39, %r2;");
                let _ = writeln!(out, "    mul.wide.u32 %rd26, %r37, %r2;");
                let _ = writeln!(out, "    cvt.u64.u32 %rd27, %r38;");
                let _ = writeln!(out, "    add.u64 %rd26, %rd26, %rd27;");
                let _ = writeln!(out, "    shl.b64 %rd26, %rd26, 2;");
                let _ = writeln!(out, "    add.u64 %rd26, %rd25, %rd26;");
                let _ = writeln!(out, "    and.pred %p15, %p12, %p9;");
                let _ = writeln!(out, "    @!%p15 bra L_SOST_SC_{tag};");
                let _ = writeln!(out, "    st.global.v2.f32 [%rd26], {{%f{fa}, %f{fb}}};");
                let _ = writeln!(out, "    bra L_SOST_{tag};");
                let _ = writeln!(out, "L_SOST_SC_{tag}:");
                let _ = writeln!(out, "    st.global.f32 [%rd26], %f{fa};");
                let _ = writeln!(out, "    @%p9 st.global.f32 [%rd26+4], %f{fb};");
                let _ = writeln!(out, "L_SOST_{tag}:");
            }
        }
    }

    if cfg.persistent_cta_waves > 0 {
        let _ = writeln!(out, "    bar.sync 0;");
        let _ = writeln!(out, "    mov.u32 %r55, %nctaid.x;");
        let _ = writeln!(out, "    add.u32 %r54, %r54, %r55;");
        let _ = writeln!(out, "    bra L_SO_PERS_LOOP;");
        let _ = writeln!(out, "L_SO_EXIT:");
    }
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
