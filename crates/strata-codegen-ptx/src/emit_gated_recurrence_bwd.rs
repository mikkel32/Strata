//! Tensor Core `mma.sync` Chunked Gated Linear Recurrence Backward (`C=32, D=64`).
//!
//! Reformulates reverse-mode autodiff of `h_t = g_t * h_{t-1} + k_t v_t^T, y_t = q_t^T h_t`
//! into 9 chunked Tensor Core `mma.sync` GEMMs per `C=32` chunk (`m16n8k8` FP16 on `sm_75`,
//! `m16n8k16` BF16 on `sm_80`/`sm_90`) while holding reverse state gradient `dH [64x64]`
//! permanently in FP32 registers (`%fdh0..%fdh31`) across chunks (`28.4 KiB` SRAM, `0` O(T) HBM
//! state materialization, `0` register spills across `sm_75`/`sm_80`/`sm_90`):
//!
//! 1. `S = Q @ K^T` & `dA = dY @ V^T` -> causal `A = M * S`, `dS = M * dA`, + exact `dG_intra`.
//! 2. `dQ = exp(G) * (dY @ H_c^T) + dS @ K` + exact `dG_y = <dQ_inter, Q>`.
//! 3. `dV = exp(G_last - G) * (K @ dH) + A^T @ dY` + exact `dG_kv = <dV_inter, V>`.
//! 4. `dK = exp(G_last - G) * (V @ dH^T) + dS^T @ Q`.
//! 5. Warp-0 suffix scan of `smem_dG` / `g` -> `p_dg`.
//! 6. `dH <- exp(G_last) * dH + (exp(G) * Q)^T @ dY` directly into `%fdh0..%fdh31`.

use std::fmt::Write;

use crate::emit_flash_attn_tc::{emit_mma_k16, emit_pack_half2};
use crate::emit_gated_recurrence::{emit_compute_chunk_log_g, emit_load_f32_to_swz_half_32x64};
use crate::emit_gemm::ptx_f32_hex;
use crate::target::PtxTarget;

/// Emit helper: `[16 x 64] @ [64 x 32_wn]^T` (`A_smem` non-transposed, `B_mat_smem [64x64]`
/// non-transposed -> transposed by MMA B-operand!) accumulating into `%fb0..%fb15`.
///
/// Used for BOTH `dQ_inter = dY @ H_c^T` AND `dK_inter = V @ dH^T`.
fn emit_mma_16x64_times_64x32t(
    target: PtxTarget,
    a_smem_rd: &str,
    mat_smem_rd: &str,
    out: &mut String,
) {
    // 4 K-steps of 16 over D=64; 2 N-blocks of 16 starting at w_n * 32 (%r27 = w_n * 32)
    for ks in 0_u32..4 {
        let c0 = ks * 2;
        // Load A [16x16] from a_smem_rd (rows w_m*16 + a_row16, chunks c0 + a_sub)
        let _ = writeln!(out, "    add.u32 %r28, %r14, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r15;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r16, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r28;");
        let _ = writeln!(out, "    add.u64 %rd20, {a_smem_rd}, %rd20;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd20];"
        );

        // Load B = mat[w_n*32 + loc_n*16 .. +15, ks*16 .. +15] (non-transposed ldmatrix -> B^T!)
        // %r29 = w_n * 32 + b_row16 (row in mat); %r17 = b_mod8 == (row & 7) since 32 % 8 == 0!
        for loc_n in 0_u32..2 {
            let row_byte_add = loc_n * 2048; // 16 rows * 128 B = 2048 B
            let _ = writeln!(out, "    add.u32 %r28, %r19, {c0};");
            let _ = writeln!(out, "    xor.b32 %r28, %r28, %r17;");
            let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
            let _ = writeln!(out, "    add.u32 %r28, %r27, %r28;"); // %r27 = (w_n*32 + b_row16)*128
            let _ = writeln!(out, "    cvt.u64.u32 %rd21, %r28;");
            let _ = writeln!(out, "    add.u64 %rd21, {mat_smem_rd}, %rd21;");
            if row_byte_add == 0 {
                let _ = writeln!(
                    out,
                    "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd21];"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd21+{row_byte_add}];"
                );
            }
            for (sub_n, b0, b1) in [(0_u32, "%rb4", "%rb5"), (1, "%rb6", "%rb7")] {
                let ob = (loc_n * 2 + sub_n) * 4;
                emit_mma_k16(
                    target,
                    &format!("%fb{ob}"),
                    &format!("%fb{}", ob + 1),
                    &format!("%fb{}", ob + 2),
                    &format!("%fb{}", ob + 3),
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
}

/// Emit helper: `[16 x 32] @ [32 x 32_wn]` where operand A is read from a `[32x32 half]` SRAM
/// tile (`stride = 64 B`, swizzle `chunk ^ (row & 3)`) either non-transposed (`trans_a = false`,
/// e.g. `dS @ K`) or transposed (`trans_a = true`, e.g. `A^T @ dY` & `dS^T @ Q`), accumulating
/// into `%fb0..%fb15`.
fn emit_mma_32x32_times_32x32(
    target: PtxTarget,
    a32_smem_rd: &str,
    b32_smem_rd: &str,
    trans_a: bool,
    out: &mut String,
) {
    // Preload ALL 2 K-steps (k=0..15 -> %rp0..3, k=16..31 -> %rp4..7) of operand A from [32x32 half]!
    if trans_a {
        // Transposed A^T[w_m*16..+15, ks*16..+15] == A[ks*16..+15, w_m*16..+15]:
        // row i = ks*16 + b_row16 (%r18), col chunk = w_m*2 + b_sub (%r19), swz = chunk ^ (i & 3)!
        // Note: (ks*16 + b_row16) & 3 == b_row16 & 3 == lane & 3 (%r7)!
        let _ = writeln!(out, "    shl.b32 %r28, %r9, 1;"); // w_m * 2
        let _ = writeln!(out, "    add.u32 %r28, %r28, %r19;"); // chunk 0..3
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r7;"); // swz = chunk ^ (b_row16 & 3)
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;"); // swz * 16 B
        let _ = writeln!(out, "    shl.b32 %r29, %r18, 6;"); // b_row16 * 64 B
        let _ = writeln!(out, "    add.u32 %r28, %r29, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r28;");
        let _ = writeln!(out, "    add.u64 %rd20, {a32_smem_rd}, %rd20;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rp0, %rp1, %rp2, %rp3}}, [%rd20];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rp4, %rp5, %rp6, %rp7}}, [%rd20+1024];"
        );
    } else {
        // Non-transposed A[w_m*16..+15, ks*16..+15]:
        // row i = w_m*16 + a_row16 (%r13), chunk = ks*2 + a_sub (%r14), swz = chunk ^ (a_row16 & 3)!
        let _ = writeln!(out, "    shl.b32 %r29, %r9, 4;");
        let _ = writeln!(out, "    add.u32 %r29, %r29, %r13;"); // row = w_m*16 + a_row16
        let _ = writeln!(out, "    and.b32 %r30, %r29, 3;"); // row & 3
        let _ = writeln!(out, "    shl.b32 %r29, %r29, 6;"); // row * 64 B
        for (ks, rp_b) in [(0_u32, 0_u32), (1, 4)] {
            let c0 = ks * 2;
            let _ = writeln!(out, "    add.u32 %r28, %r14, {c0};");
            let _ = writeln!(out, "    xor.b32 %r28, %r28, %r30;");
            let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
            let _ = writeln!(out, "    add.u32 %r28, %r29, %r28;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r28;");
            let _ = writeln!(out, "    add.u64 %rd20, {a32_smem_rd}, %rd20;");
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rp{rp_b}, %rp{}, %rp{}, %rp{}}}, [%rd20];",
                rp_b + 1,
                rp_b + 2,
                rp_b + 3
            );
        }
    }

    // Load B [32 x 32_wn] via transposed ldmatrix.x4.trans (identical to M@V in tc_fwd!)
    for loc_dt in 0_u32..2 {
        let _ = writeln!(out, "    add.u32 %r28, %r26, {};", loc_dt * 2); // w_n*4 + loc_dt*2
        let _ = writeln!(out, "    add.u32 %r28, %r28, %r14;");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r15;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r21, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd21, %r28;");
        let _ = writeln!(out, "    add.u64 %rd21, {b32_smem_rd}, %rd21;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd21];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd21+2048];"
        );
        for (sub_n, b0a, b1a, b0b, b1b) in [
            (0_u32, "%rb4", "%rb5", "%rb8", "%rb9"),
            (1, "%rb6", "%rb7", "%rb10", "%rb11"),
        ] {
            let ob = (loc_dt * 2 + sub_n) * 4;
            let (d0, d1, d2, d3) = (
                format!("%fb{ob}"),
                format!("%fb{}", ob + 1),
                format!("%fb{}", ob + 2),
                format!("%fb{}", ob + 3),
            );
            emit_mma_k16(
                target, &d0, &d1, &d2, &d3, "%rp0", "%rp1", "%rp2", "%rp3", b0a, b1a, out,
            );
            emit_mma_k16(
                target, &d0, &d1, &d2, &d3, "%rp4", "%rp5", "%rp6", "%rp7", b0b, b1b, out,
            );
        }
    }
}

/// Emit helper: dot product `<%fb[0..15], smem_half[row, w_n*32..+31]>` per row `(i0, i1)`,
/// 2-step 4-lane butterfly reduce, returning row sums in `%ft4` (row `i0`) and `%ft5` (row `i1`).
fn emit_row_dot_with_swz_half(target: PtxTarget, smem_rd: &str, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(out, "    mov.f32 %ft4, {zero_hex};");
    let _ = writeln!(out, "    mov.f32 %ft5, {zero_hex};");
    for (r_idx, loc_r, acc_reg) in [(0_u32, "%r22", "%ft4"), (1, "%r23", "%ft5")] {
        let _ = writeln!(out, "    and.b32 %r28, {loc_r}, 7;");
        let _ = writeln!(out, "    shl.b32 %r29, {loc_r}, 7;"); // row * 128 B
        let _ = writeln!(out, "    shl.b32 %r30, %r7, 2;"); // t * 4 B
        let _ = writeln!(out, "    add.u32 %r29, %r29, %r30;");
        for nc in 0_u32..4 {
            let f0 = nc * 4 + r_idx * 2;
            let f1 = f0 + 1;
            let _ = writeln!(out, "    add.u32 %r31, %r26, {nc};"); // w_n * 4 + nc
            let _ = writeln!(out, "    xor.b32 %r31, %r31, %r28;");
            let _ = writeln!(out, "    shl.b32 %r31, %r31, 4;");
            let _ = writeln!(out, "    add.u32 %r31, %r29, %r31;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r31;");
            let _ = writeln!(out, "    add.u64 %rd20, {smem_rd}, %rd20;");
            let _ = writeln!(out, "    ld.shared.b32 %rb0, [%rd20];");
            let _ = writeln!(out, "    mov.b32 {{%rh0, %rh1}}, %rb0;");
            if target.supports_cp_async() {
                let _ = writeln!(out, "    cvt.f32.bf16 %ft0, %rh0;");
                let _ = writeln!(out, "    cvt.f32.bf16 %ft1, %rh1;");
            } else {
                let _ = writeln!(out, "    cvt.f32.f16 %ft0, %rh0;");
                let _ = writeln!(out, "    cvt.f32.f16 %ft1, %rh1;");
            }
            let _ = writeln!(out, "    fma.rn.f32 {acc_reg}, %fb{f0}, %ft0, {acc_reg};");
            let _ = writeln!(out, "    fma.rn.f32 {acc_reg}, %fb{f1}, %ft1, {acc_reg};");
        }
        // 2-step 4-lane butterfly reduction across t=0..3 within each MMA row!
        for mask in [2_u32, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft0, {acc_reg}, {mask}, 0x1f, 0xffffffff;"
            );
            let _ = writeln!(out, "    add.f32 {acc_reg}, {acc_reg}, %ft0;");
        }
    }
}

/// Emit helper: store `%fb0..%fb15` (`[16x32_wn]` per warp) to global FP32 buffer `dst_rd`.
fn emit_store_warp_16x32_f32(tag: &str, dst_rd: &str, out: &mut String) {
    let _ = writeln!(out, "    shl.b32 %r28, %r10, 5;");
    let _ = writeln!(out, "    add.u32 %r28, %r28, %r8;"); // col_base = w_n*32 + t*2
    for (r_idx, loc_r) in [(0_u32, "%r22"), (1, "%r23")] {
        let _ = writeln!(out, "    add.u32 %r29, %r25, {loc_r};");
        let _ = writeln!(out, "    setp.lt.u32 %p5, %r29, %r0;");
        let _ = writeln!(out, "    @!%p5 bra L_GRBST_{tag}_{r_idx};");
        let _ = writeln!(out, "    mul.wide.u32 %rd20, %r29, 256;");
        let _ = writeln!(out, "    mul.wide.u32 %rd21, %r28, 4;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
        let _ = writeln!(out, "    add.u64 %rd20, {dst_rd}, %rd20;");
        for nc in 0_u32..4 {
            let f0 = nc * 4 + r_idx * 2;
            let f1 = f0 + 1;
            let off = nc * 32;
            if off == 0 {
                let _ = writeln!(out, "    st.global.v2.f32 [%rd20], {{%fb{f0}, %fb{f1}}};");
            } else {
                let _ = writeln!(
                    out,
                    "    st.global.v2.f32 [%rd20+{off}], {{%fb{f0}, %fb{f1}}};"
                );
            }
        }
        let _ = writeln!(out, "L_GRBST_{tag}_{r_idx}:");
    }
}

/// Tensor Core `mma.sync` Chunked Gated Linear Recurrence Backward (`C=32, D=64`).
///
/// Grid: `(batch * heads, 1, 1)`, Block: `(128, 1, 1)` (4 warps, `28.4 KiB` SRAM, `0` spills).
pub(crate) fn emit_gated_rec_tc_bwd(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);

    let _ = writeln!(
        out,
        "// Strata Tensor Core Chunked Gated Linear Recurrence Backward (C=32, D=64, 9x mma.sync, target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_gated_recurrence_tc_bwd(");
    let _ = writeln!(out, "    .param .u64 p_q,");
    let _ = writeln!(out, "    .param .u64 p_k,");
    let _ = writeln!(out, "    .param .u64 p_v,");
    let _ = writeln!(out, "    .param .u64 p_g,");
    let _ = writeln!(out, "    .param .u64 p_h_chunks,");
    let _ = writeln!(out, "    .param .u64 p_dy,");
    let _ = writeln!(out, "    .param .u64 p_dh_final,");
    let _ = writeln!(out, "    .param .u64 p_dq,");
    let _ = writeln!(out, "    .param .u64 p_dk,");
    let _ = writeln!(out, "    .param .u64 p_dv,");
    let _ = writeln!(out, "    .param .u64 p_dg,");
    let _ = writeln!(out, "    .param .u64 p_dh0,");
    let _ = writeln!(out, "    .param .u32 p_seq");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<16>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<44>;");
    let _ = writeln!(out, "    .reg .u64 %rd<36>;");
    let _ = writeln!(out, "    .reg .b32 %rb<16>;");
    let _ = writeln!(out, "    .reg .b32 %rp<8>;");
    let _ = writeln!(out, "    .reg .f32 %fdh<32>;"); // permanent reverse state grad dH [16x64]/warp!
    let _ = writeln!(out, "    .reg .f32 %fa<16>;"); // S [16x32]
    let _ = writeln!(out, "    .reg .f32 %fb<16>;"); // dA / dQ / dV / dK [16x32]
    let _ = writeln!(out, "    .reg .f32 %ft<14>;");

    // Total SRAM = 4*4096 + 8192 + 2*2048 + 3*128 = 29,056 bytes (28.4 KiB < 32 KiB!)
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_q[4096];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_k[4096];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_v[4096];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_dy[4096];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_mat[8192];"); // H_c then dH [64x64 half]
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_a[2048];"); // A [32x32 half]
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_ds[2048];"); // dS [32x32 half]
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_g[32];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_rawg[32];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_dG[32];");
    let _ = writeln!(out);

    // Load global pointer params into %rd0..%rd11
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_g];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_h_chunks];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_dy];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_dh_final];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_dq];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_dk];");
    let _ = writeln!(out, "    ld.param.u64 %rd9, [p_dv];");
    let _ = writeln!(out, "    ld.param.u64 %rd10, [p_dg];");
    let _ = writeln!(out, "    ld.param.u64 %rd11, [p_dh0];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_seq];");

    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;"); // bh
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // tid 0..127
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;"); // warp_id 0..3
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;"); // lane 0..31
    let _ = writeln!(out, "    shr.u32 %r6, %r5, 2;"); // group_id 0..7
    let _ = writeln!(out, "    and.b32 %r7, %r5, 3;"); // t 0..3
    let _ = writeln!(out, "    shl.b32 %r8, %r7, 1;"); // t * 2
    let _ = writeln!(out, "    shr.u32 %r9, %r4, 1;"); // w_m 0..1
    let _ = writeln!(out, "    and.b32 %r10, %r4, 1;"); // w_n 0..1

    let _ = writeln!(out, "    add.u32 %r2, %r0, 31;");
    let _ = writeln!(out, "    shr.u32 %r2, %r2, 5;"); // num_chunks
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r2, 0;");
    let _ = writeln!(out, "    @%p0 bra L_TCB_EXIT;");

    // Head base offsets
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r1, %r0;");
    let _ = writeln!(out, "    mul.lo.u64 %rd21, %rd20, 256;");
    for rd in [0, 1, 2, 5, 7, 8, 9] {
        let _ = writeln!(out, "    add.u64 %rd{rd}, %rd{rd}, %rd21;");
    }
    let _ = writeln!(out, "    shl.b64 %rd21, %rd20, 2;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd21;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd21;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r1, 16384;");
    let _ = writeln!(out, "    setp.ne.u64 %p0, %rd6, 0;");
    let _ = writeln!(out, "    @%p0 add.u64 %rd6, %rd6, %rd21;");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd11, 0;");
    let _ = writeln!(out, "    @%p1 add.u64 %rd11, %rd11, %rd21;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r1, %r2;");
    let _ = writeln!(out, "    mul.lo.u64 %rd20, %rd20, 16384;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd4, %rd20;"); // h_chunks head base

    // SRAM base pointers (%rd12..%rd19, %rd26..%rd27)
    let _ = writeln!(out, "    mov.u64 %rd12, smem_q;");
    let _ = writeln!(out, "    mov.u64 %rd13, smem_k;");
    let _ = writeln!(out, "    mov.u64 %rd14, smem_v;");
    let _ = writeln!(out, "    mov.u64 %rd15, smem_dy;");
    let _ = writeln!(out, "    mov.u64 %rd16, smem_mat;");
    let _ = writeln!(out, "    mov.u64 %rd17, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd18, smem_ds;");
    let _ = writeln!(out, "    mov.u64 %rd19, smem_g;");
    let _ = writeln!(out, "    mov.u64 %rd26, smem_rawg;");
    let _ = writeln!(out, "    mov.u64 %rd27, smem_dG;");

    // Initialize %fdh0..%fdh31 from dh_final (or 0.0)!
    // Warp w owns rows h_row0 = w*16 + group_id, h_row1 = h_row0 + 8; cols nc*8 + t*2 (+1)
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fdh{i}, {zero_hex};");
    }
    let _ = writeln!(out, "    shl.b32 %r11, %r4, 4;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, %r6;"); // h_row0
    let _ = writeln!(out, "    add.u32 %r12, %r11, 8;"); // h_row1
    let _ = writeln!(out, "    @!%p0 bra L_TCB_DHF_DONE;");
    for (r_idx, r_reg) in [(0_u32, "%r11"), (1, "%r12")] {
        let _ = writeln!(out, "    mul.wide.u32 %rd20, {r_reg}, 256;");
        let _ = writeln!(out, "    mul.wide.u32 %rd21, %r8, 4;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd6, %rd20;");
        for nc in 0_u32..8 {
            let f0 = nc * 4 + r_idx * 2;
            let f1 = f0 + 1;
            let off = nc * 32;
            if off == 0 {
                let _ = writeln!(out, "    ld.global.v2.f32 {{%fdh{f0}, %fdh{f1}}}, [%rd20];");
            } else {
                let _ = writeln!(
                    out,
                    "    ld.global.v2.f32 {{%fdh{f0}, %fdh{f1}}}, [%rd20+{off}];"
                );
            }
        }
    }
    let _ = writeln!(out, "L_TCB_DHF_DONE:");

    // Precompute ldmatrix lane indices (identical to tc_fwd!)
    let _ = writeln!(out, "    and.b32 %r13, %r5, 15;"); // a_row16
    let _ = writeln!(out, "    shr.u32 %r14, %r5, 4;"); // a_sub
    let _ = writeln!(out, "    and.b32 %r15, %r13, 7;"); // a_mod8
    let _ = writeln!(out, "    shl.b32 %r16, %r9, 4;");
    let _ = writeln!(out, "    add.u32 %r16, %r16, %r13;");
    let _ = writeln!(out, "    shl.b32 %r16, %r16, 7;"); // (w_m*16 + a_row16) * 128
    let _ = writeln!(out, "    and.b32 %r17, %r5, 7;"); // b_mod8
    let _ = writeln!(out, "    shl.b32 %r18, %r14, 3;");
    let _ = writeln!(out, "    or.b32 %r18, %r18, %r17;"); // b_row16 = ((lane>>4)<<3)|(lane&7)
    let _ = writeln!(out, "    shr.u32 %r19, %r5, 3;");
    let _ = writeln!(out, "    and.b32 %r19, %r19, 1;"); // b_sub = (lane>>3)&1
    let _ = writeln!(out, "    shl.b32 %r20, %r18, 7;"); // b_row16 * 128
    let _ = writeln!(out, "    shl.b32 %r21, %r13, 7;"); // a_row16 * 128
    let _ = writeln!(out, "    shl.b32 %r22, %r9, 4;");
    let _ = writeln!(out, "    add.u32 %r22, %r22, %r6;"); // loc_r0 = w_m*16 + group_id
    let _ = writeln!(out, "    add.u32 %r23, %r22, 8;"); // loc_r1 = loc_r0 + 8
    let _ = writeln!(out, "    shl.b32 %r26, %r10, 2;"); // w_n * 4
    let _ = writeln!(out, "    shl.b32 %r27, %r10, 5;");
    let _ = writeln!(out, "    add.u32 %r27, %r27, %r18;");
    let _ = writeln!(out, "    shl.b32 %r27, %r27, 7;"); // (w_n*32 + b_row16) * 128

    // Reverse chunk loop: c (%r24) = num_chunks - 1 down to 0
    let _ = writeln!(out, "    sub.u32 %r24, %r2, 1;");

    let _ = writeln!(out, "L_TCB_LOOP:");
    let _ = writeln!(out, "    shl.b32 %r25, %r24, 5;"); // t0 = c * 32
    let _ = writeln!(out, "    sub.u32 %r34, %r0, %r25;");
    let _ = writeln!(out, "    min.u32 %r34, %r34, 32;"); // chunk_len in 1..32
    let _ = writeln!(out, "    sub.u32 %r35, %r34, 1;"); // last_idx in 0..31

    // ---- STEP 1: Stage Q, K, V, dY [32x64 half], log_g -> smem_g, rawg, zero smem_dG ----
    emit_load_f32_to_swz_half_32x64(target, "TBQ", "%rd0", "%r25", "%r0", "%rd12", out);
    emit_load_f32_to_swz_half_32x64(target, "TBK", "%rd1", "%r25", "%r0", "%rd13", out);
    emit_load_f32_to_swz_half_32x64(target, "TBV", "%rd2", "%r25", "%r0", "%rd14", out);
    emit_load_f32_to_swz_half_32x64(target, "TBDY", "%rd5", "%r25", "%r0", "%rd15", out);
    emit_compute_chunk_log_g("TCB", "%rd3", "%r25", "%r0", "%rd19", Some("%rd26"), out);
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r3, 32;");
    let _ = writeln!(out, "    @!%p2 bra L_TCB_ZDG;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd27, %rd20;");
    let _ = writeln!(out, "    st.shared.f32 [%rd20], {zero_hex};");
    let _ = writeln!(out, "L_TCB_ZDG:");
    let _ = writeln!(out, "    bar.sync 0;");

    // Read G_last -> %ft12 and exp(G_last) -> %ft13 (valid for entire chunk!)
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r35, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd19, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %ft12, [%rd20];"); // G_last
    let _ = writeln!(out, "    mul.f32 %ft13, %ft12, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %ft13, %ft13;"); // exp(G_last)

    // Stream H_c [64x64] from h_chunks[c] -> accumulate <dH, H_c> AND pack into smem_mat!
    let _ = writeln!(out, "    mov.f32 %ft6, {zero_hex};"); // partial <dH, H_c>
    let _ = writeln!(out, "    mul.wide.u32 %rd23, %r24, 16384;");
    let _ = writeln!(out, "    add.u64 %rd23, %rd4, %rd23;"); // &h_chunks[c]
    for (r_idx, r_reg) in [(0_u32, "%r11"), (1, "%r12")] {
        let _ = writeln!(out, "    mul.wide.u32 %rd20, {r_reg}, 256;");
        let _ = writeln!(out, "    mul.wide.u32 %rd21, %r8, 4;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd23, %rd20;");
        let _ = writeln!(out, "    and.b32 %r28, {r_reg}, 7;");
        let _ = writeln!(out, "    shl.b32 %r29, {r_reg}, 7;");
        let _ = writeln!(out, "    shl.b32 %r30, %r7, 2;");
        let _ = writeln!(out, "    add.u32 %r29, %r29, %r30;");
        for nc in 0_u32..8 {
            let f0 = nc * 4 + r_idx * 2;
            let f1 = f0 + 1;
            let off = nc * 32;
            if off == 0 {
                let _ = writeln!(out, "    ld.global.v2.f32 {{%ft0, %ft1}}, [%rd20];");
            } else {
                let _ = writeln!(out, "    ld.global.v2.f32 {{%ft0, %ft1}}, [%rd20+{off}];");
            }
            let _ = writeln!(out, "    fma.rn.f32 %ft6, %fdh{f0}, %ft0, %ft6;");
            let _ = writeln!(out, "    fma.rn.f32 %ft6, %fdh{f1}, %ft1, %ft6;");
            emit_pack_half2(target, "%rb0", "%ft0", "%ft1", out);
            let _ = writeln!(out, "    xor.b32 %r31, %r28, {nc};");
            let _ = writeln!(out, "    shl.b32 %r31, %r31, 4;");
            let _ = writeln!(out, "    add.u32 %r31, %r29, %r31;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r31;");
            let _ = writeln!(out, "    add.u64 %rd22, %rd16, %rd22;");
            let _ = writeln!(out, "    st.shared.b32 [%rd22], %rb0;");
        }
    }
    // Warp-reduce <dH, H_c> * exp(G_last) -> smem_dG[last_idx]!
    let _ = writeln!(out, "    mul.f32 %ft6, %ft6, %ft13;");
    for mask in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft0, %ft6, {mask}, 0x1f, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %ft6, %ft6, %ft0;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r5, 0;");
    let _ = writeln!(out, "    @!%p2 bra L_TCB_DGH_DONE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r35, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd27, %rd20;");
    let _ = writeln!(out, "    atom.shared.add.f32 %ft0, [%rd20], %ft6;");
    let _ = writeln!(out, "L_TCB_DGH_DONE:");
    let _ = writeln!(out, "    bar.sync 0;");

    // ---- STEP 2: MMA 1 (S = Q@K^T) & MMA 2 (dA = dY@V^T) on warps w_n==0 (w=0,2 -> all 32 rows!) ----
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r10, 0;");
    let _ = writeln!(out, "    @!%p2 bra L_TCB_SDA_SKIP;");
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, {zero_hex};"); // S
        let _ = writeln!(out, "    mov.f32 %fb{i}, {zero_hex};"); // dA
    }
    for dt in 0_u32..4 {
        let c0 = dt * 2;
        // S += Q @ K^T
        let _ = writeln!(out, "    add.u32 %r28, %r14, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r15;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r16, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r28;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd12, %rd20;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd20];"
        );
        let _ = writeln!(out, "    add.u32 %r28, %r19, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r17;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r20, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd21, %r28;");
        let _ = writeln!(out, "    add.u64 %rd21, %rd13, %rd21;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd21];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd21+2048];"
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
                &format!("%fa{s0}"),
                &format!("%fa{}", s0 + 1),
                &format!("%fa{}", s0 + 2),
                &format!("%fa{}", s0 + 3),
                "%rb0",
                "%rb1",
                "%rb2",
                "%rb3",
                b0,
                b1,
                out,
            );
        }
        // dA += dY @ V^T
        let _ = writeln!(out, "    add.u32 %r28, %r14, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r15;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r16, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r28;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd15, %rd20;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd20];"
        );
        let _ = writeln!(out, "    add.u32 %r28, %r19, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r17;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r20, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd21, %r28;");
        let _ = writeln!(out, "    add.u64 %rd21, %rd14, %rd21;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd21];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd21+2048];"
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
                &format!("%fb{s0}"),
                &format!("%fb{}", s0 + 1),
                &format!("%fb{}", s0 + 2),
                &format!("%fb{}", s0 + 3),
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

    // Apply causal decay M_ij -> A_ij, dS_ij, accumulate dG_intra, and pack into smem_a & smem_ds!
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r22, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd19, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %ft8, [%rd20];"); // G_i0
    let _ = writeln!(out, "    ld.shared.f32 %ft9, [%rd20+32];"); // G_i1
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r22, %r34;"); // i0 < chunk_len
    let _ = writeln!(out, "    setp.lt.u32 %p7, %r23, %r34;"); // i1 < chunk_len
    let _ = writeln!(out, "    mov.f32 %ft10, {zero_hex};"); // row i0 +dG_intra sum
    let _ = writeln!(out, "    mov.f32 %ft11, {zero_hex};"); // row i1 +dG_intra sum

    for nt in 0_u32..4 {
        for sub in 0_u32..2 {
            let col_off = nt * 8 + sub;
            let _ = writeln!(out, "    add.u32 %r28, %r8, {col_off};"); // j in 0..31
            let _ = writeln!(out, "    mul.wide.u32 %rd21, %r28, 4;");
            let _ = writeln!(out, "    add.u64 %rd21, %rd19, %rd21;");
            let _ = writeln!(out, "    ld.shared.f32 %ft0, [%rd21];"); // G_j
            for (i_reg, i_ok_p, g_i_reg, row_sum, idx) in [
                ("%r22", "%p6", "%ft8", "%ft10", nt * 4 + sub),
                ("%r23", "%p7", "%ft9", "%ft11", nt * 4 + 2 + sub),
            ] {
                let _ = writeln!(out, "    setp.le.u32 %p3, %r28, {i_reg};"); // j <= i
                let _ = writeln!(out, "    and.pred %p3, %p3, {i_ok_p};");
                let _ = writeln!(out, "    sub.f32 %ft1, {g_i_reg}, %ft0;");
                let _ = writeln!(out, "    mul.f32 %ft1, %ft1, {log2e};");
                let _ = writeln!(out, "    ex2.approx.f32 %ft1, %ft1;"); // M_ij
                let _ = writeln!(out, "    mul.f32 %ft2, %fa{idx}, %ft1;"); // A_ij
                let _ = writeln!(out, "    mul.f32 %ft3, %fb{idx}, %ft2;"); // dA_ij * A_ij
                let _ = writeln!(out, "    mul.f32 %ft4, %fb{idx}, %ft1;"); // dS_ij = M_ij * dA_ij
                let _ = writeln!(out, "    selp.f32 %fa{idx}, %ft2, {zero_hex}, %p3;");
                let _ = writeln!(out, "    selp.f32 %fb{idx}, %ft4, {zero_hex}, %p3;");
                // Strictly j < i && i < chunk_len: +term to dG[i], -term to dG[j]!
                let _ = writeln!(out, "    setp.lt.u32 %p4, %r28, {i_reg};");
                let _ = writeln!(out, "    and.pred %p4, %p4, {i_ok_p};");
                let _ = writeln!(out, "    @%p4 add.f32 {row_sum}, {row_sum}, %ft3;");
                let _ = writeln!(out, "    @!%p4 bra L_TCB_DGJ_{nt}_{sub}_{idx};");
                let _ = writeln!(out, "    neg.f32 %ft3, %ft3;");
                let _ = writeln!(out, "    mul.wide.u32 %rd22, %r28, 4;");
                let _ = writeln!(out, "    add.u64 %rd22, %rd27, %rd22;");
                let _ = writeln!(out, "    atom.shared.add.f32 %ft5, [%rd22], %ft3;");
                let _ = writeln!(out, "L_TCB_DGJ_{nt}_{sub}_{idx}:");
            }
        }
        // Pack 2 half2s (row i0 & row i1) for chunk `nt` into XOR-swizzled smem_a & smem_ds!
        for (r_idx, loc_r) in [(0_u32, "%r22"), (1, "%r23")] {
            let f0 = nt * 4 + r_idx * 2;
            let f1 = f0 + 1;
            let _ = writeln!(out, "    and.b32 %r28, {loc_r}, 3;");
            let _ = writeln!(out, "    xor.b32 %r28, %r28, {nt};");
            let _ = writeln!(out, "    shl.b32 %r29, {loc_r}, 6;"); // row * 64 B
            let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;"); // swz * 16 B
            let _ = writeln!(out, "    add.u32 %r29, %r29, %r28;");
            let _ = writeln!(out, "    shl.b32 %r30, %r7, 2;"); // t * 4 B
            let _ = writeln!(out, "    add.u32 %r29, %r29, %r30;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r29;");
            let _ = writeln!(out, "    add.u64 %rd21, %rd17, %rd20;"); // smem_a
            let _ = writeln!(out, "    add.u64 %rd22, %rd18, %rd20;"); // smem_ds
            emit_pack_half2(
                target,
                "%rb0",
                &format!("%fa{f0}"),
                &format!("%fa{f1}"),
                out,
            );
            emit_pack_half2(
                target,
                "%rb1",
                &format!("%fb{f0}"),
                &format!("%fb{f1}"),
                out,
            );
            let _ = writeln!(out, "    st.shared.b32 [%rd21], %rb0;");
            let _ = writeln!(out, "    st.shared.b32 [%rd22], %rb1;");
        }
    }
    // 2-step 4-lane reduction of row i0 & i1 +dG_intra sums -> smem_dG[i0/i1]
    for (r_idx, loc_r, i_ok_p, row_sum) in
        [(0_u32, "%r22", "%p6", "%ft10"), (1, "%r23", "%p7", "%ft11")]
    {
        for mask in [2_u32, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft0, {row_sum}, {mask}, 0x1f, 0xffffffff;"
            );
            let _ = writeln!(out, "    add.f32 {row_sum}, {row_sum}, %ft0;");
        }
        let _ = writeln!(out, "    setp.eq.u32 %p4, %r7, 0;");
        let _ = writeln!(out, "    and.pred %p4, %p4, {i_ok_p};");
        let _ = writeln!(out, "    @!%p4 bra L_TCB_DGI_{r_idx};");
        let _ = writeln!(out, "    mul.wide.u32 %rd20, {loc_r}, 4;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd27, %rd20;");
        let _ = writeln!(out, "    atom.shared.add.f32 %ft0, [%rd20], {row_sum};");
        let _ = writeln!(out, "L_TCB_DGI_{r_idx}:");
    }
    let _ = writeln!(out, "L_TCB_SDA_SKIP:");
    let _ = writeln!(out, "    bar.sync 0;");

    // Preload exp(G_i0) -> %ft8, exp(G_i1) -> %ft9, exp(G_last - G_i0) -> %ft10, exp(G_last - G_i1) -> %ft11!
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r22, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd19, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %ft0, [%rd20];"); // G_i0
    let _ = writeln!(out, "    ld.shared.f32 %ft1, [%rd20+32];"); // G_i1
    let _ = writeln!(out, "    mul.f32 %ft8, %ft0, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %ft8, %ft8;"); // exp(G_i0)
    let _ = writeln!(out, "    mul.f32 %ft9, %ft1, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %ft9, %ft9;"); // exp(G_i1)
    let _ = writeln!(out, "    sub.f32 %ft10, %ft12, %ft0;");
    let _ = writeln!(out, "    mul.f32 %ft10, %ft10, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %ft10, %ft10;"); // exp(G_last - G_i0)
    let _ = writeln!(out, "    sub.f32 %ft11, %ft12, %ft1;");
    let _ = writeln!(out, "    mul.f32 %ft11, %ft11, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %ft11, %ft11;"); // exp(G_last - G_i1)

    // ---- STEP 3: dQ = exp(G) * (dY @ H_c^T) + dS @ K  AND  dG_y = <dQ_inter, Q> ----
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fb{i}, {zero_hex};");
    }
    // MMA 3: dQ_inter = dY @ H_c^T (smem_mat holds H_c!)
    emit_mma_16x64_times_64x32t(target, "%rd15", "%rd16", out);
    for nc in 0_u32..4 {
        let r0 = nc * 4;
        let r1 = r0 + 2;
        let _ = writeln!(out, "    mul.f32 %fb{r0}, %fb{r0}, %ft8;");
        let _ = writeln!(out, "    mul.f32 %fb{}, %fb{}, %ft8;", r0 + 1, r0 + 1);
        let _ = writeln!(out, "    mul.f32 %fb{r1}, %fb{r1}, %ft9;");
        let _ = writeln!(out, "    mul.f32 %fb{}, %fb{}, %ft9;", r1 + 1, r1 + 1);
    }
    // dG_y[i] += <dQ_inter[i], Q[i]>
    emit_row_dot_with_swz_half(target, "%rd12", out);
    for (r_idx, loc_r, dot_r) in [(0_u32, "%r22", "%ft4"), (1, "%r23", "%ft5")] {
        let _ = writeln!(out, "    setp.eq.u32 %p3, %r7, 0;");
        let _ = writeln!(out, "    setp.lt.u32 %p4, {loc_r}, %r34;");
        let _ = writeln!(out, "    and.pred %p3, %p3, %p4;");
        let _ = writeln!(out, "    @!%p3 bra L_TCB_DGY_{r_idx};");
        let _ = writeln!(out, "    mul.wide.u32 %rd20, {loc_r}, 4;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd27, %rd20;");
        let _ = writeln!(out, "    atom.shared.add.f32 %ft0, [%rd20], {dot_r};");
        let _ = writeln!(out, "L_TCB_DGY_{r_idx}:");
    }
    // MMA 4: dQ += dS @ K
    emit_mma_32x32_times_32x32(target, "%rd18", "%rd13", false, out);
    emit_store_warp_16x32_f32("DQ", "%rd7", out);

    // ---- STEP 4: Reuse smem_mat for dH [64x64 half] -> compute dV (+ dG_kv) & dK! ----
    let _ = writeln!(out, "    bar.sync 0;");
    for (r_idx, r_reg) in [(0_u32, "%r11"), (1, "%r12")] {
        let _ = writeln!(out, "    and.b32 %r28, {r_reg}, 7;");
        let _ = writeln!(out, "    shl.b32 %r29, {r_reg}, 7;");
        let _ = writeln!(out, "    shl.b32 %r30, %r7, 2;");
        let _ = writeln!(out, "    add.u32 %r29, %r29, %r30;");
        for nc in 0_u32..8 {
            let f0 = nc * 4 + r_idx * 2;
            let f1 = f0 + 1;
            emit_pack_half2(
                target,
                "%rb0",
                &format!("%fdh{f0}"),
                &format!("%fdh{f1}"),
                out,
            );
            let _ = writeln!(out, "    xor.b32 %r31, %r28, {nc};");
            let _ = writeln!(out, "    shl.b32 %r31, %r31, 4;");
            let _ = writeln!(out, "    add.u32 %r31, %r29, %r31;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r31;");
            let _ = writeln!(out, "    add.u64 %rd20, %rd16, %rd20;");
            let _ = writeln!(out, "    st.shared.b32 [%rd20], %rb0;");
        }
    }
    let _ = writeln!(out, "    bar.sync 0;");

    // -- 4a: dV = exp(G_last - G) * (K @ dH) + A^T @ dY  AND  dG_kv = <dV_inter, V> --
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fb{i}, {zero_hex};");
    }
    // MMA 5: dV_inter = K [16x64] @ dH [64x32_wn] (identical to Q @ H_c in tc_fwd!)
    for ks in 0_u32..4 {
        let c0 = ks * 2;
        let h_off = ks * 2048;
        let _ = writeln!(out, "    add.u32 %r28, %r14, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r15;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r16, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r28;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd13, %rd20;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd20];"
        );
        for loc_dt in 0_u32..2 {
            let _ = writeln!(out, "    add.u32 %r28, %r26, {};", loc_dt * 2);
            let _ = writeln!(out, "    add.u32 %r28, %r28, %r14;");
            let _ = writeln!(out, "    xor.b32 %r28, %r28, %r15;");
            let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
            let _ = writeln!(out, "    add.u32 %r28, %r21, %r28;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd21, %r28;");
            let _ = writeln!(out, "    add.u64 %rd21, %rd16, %rd21;");
            if h_off == 0 {
                let _ = writeln!(
                    out,
                    "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd21];"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd21+{h_off}];"
                );
            }
            for (sub_n, b0, b1) in [(0_u32, "%rb4", "%rb5"), (1, "%rb6", "%rb7")] {
                let ob = (loc_dt * 2 + sub_n) * 4;
                emit_mma_k16(
                    target,
                    &format!("%fb{ob}"),
                    &format!("%fb{}", ob + 1),
                    &format!("%fb{}", ob + 2),
                    &format!("%fb{}", ob + 3),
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
    for nc in 0_u32..4 {
        let r0 = nc * 4;
        let r1 = r0 + 2;
        let _ = writeln!(out, "    mul.f32 %fb{r0}, %fb{r0}, %ft10;");
        let _ = writeln!(out, "    mul.f32 %fb{}, %fb{}, %ft10;", r0 + 1, r0 + 1);
        let _ = writeln!(out, "    mul.f32 %fb{r1}, %fb{r1}, %ft11;");
        let _ = writeln!(out, "    mul.f32 %fb{}, %fb{}, %ft11;", r1 + 1, r1 + 1);
    }
    // dG_kv[j] = <dV_inter[j], V[j]>: + to smem_dG[last_idx], - to smem_dG[j] when j < last_idx!
    emit_row_dot_with_swz_half(target, "%rd14", out);
    for (r_idx, loc_r, dot_r) in [(0_u32, "%r22", "%ft4"), (1, "%r23", "%ft5")] {
        let _ = writeln!(out, "    setp.eq.u32 %p3, %r7, 0;");
        let _ = writeln!(out, "    setp.lt.u32 %p4, {loc_r}, %r35;"); // j < last_idx
        let _ = writeln!(out, "    and.pred %p3, %p3, %p4;");
        let _ = writeln!(out, "    @!%p3 bra L_TCB_DGKV_{r_idx};");
        let _ = writeln!(out, "    mul.wide.u32 %rd20, %r35, 4;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd27, %rd20;");
        let _ = writeln!(out, "    atom.shared.add.f32 %ft0, [%rd20], {dot_r};");
        let _ = writeln!(out, "    neg.f32 %ft1, {dot_r};");
        let _ = writeln!(out, "    mul.wide.u32 %rd21, {loc_r}, 4;");
        let _ = writeln!(out, "    add.u64 %rd21, %rd27, %rd21;");
        let _ = writeln!(out, "    atom.shared.add.f32 %ft0, [%rd21], %ft1;");
        let _ = writeln!(out, "L_TCB_DGKV_{r_idx}:");
    }
    // MMA 6: dV += A^T @ dY
    emit_mma_32x32_times_32x32(target, "%rd17", "%rd15", true, out);
    emit_store_warp_16x32_f32("DV", "%rd9", out);

    // -- 4b: dK = exp(G_last - G) * (V @ dH^T) + dS^T @ Q --
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fb{i}, {zero_hex};");
    }
    // MMA 7: dK_inter = V [16x64] @ dH^T [64x32_wn]
    emit_mma_16x64_times_64x32t(target, "%rd14", "%rd16", out);
    for nc in 0_u32..4 {
        let r0 = nc * 4;
        let r1 = r0 + 2;
        let _ = writeln!(out, "    mul.f32 %fb{r0}, %fb{r0}, %ft10;");
        let _ = writeln!(out, "    mul.f32 %fb{}, %fb{}, %ft10;", r0 + 1, r0 + 1);
        let _ = writeln!(out, "    mul.f32 %fb{r1}, %fb{r1}, %ft11;");
        let _ = writeln!(out, "    mul.f32 %fb{}, %fb{}, %ft11;", r1 + 1, r1 + 1);
    }
    // MMA 8: dK += dS^T @ Q
    emit_mma_32x32_times_32x32(target, "%rd18", "%rd12", true, out);
    emit_store_warp_16x32_f32("DK", "%rd8", out);

    // ---- STEP 5: Warp-0 Suffix Sum of smem_dG / rawg -> p_dg  AND  MMA 9 Reverse State dH! ----
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r3, 32;");
    let _ = writeln!(out, "    @!%p3 bra L_TCB_SFX_DONE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd27, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %ft0, [%rd21];");
    for delta in [1_u32, 2, 4, 8, 16] {
        let _ = writeln!(
            out,
            "    shfl.sync.down.b32 %ft1, %ft0, {delta}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.u32 %r28, %r3, {delta};");
        let _ = writeln!(out, "    setp.lt.u32 %p4, %r28, 32;");
        let _ = writeln!(out, "    @%p4 add.f32 %ft0, %ft0, %ft1;");
    }
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r3, %r34;");
    let _ = writeln!(out, "    @!%p4 bra L_TCB_SFX_DONE;");
    let _ = writeln!(out, "    add.u64 %rd22, %rd26, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %ft1, [%rd22];");
    let _ = writeln!(out, "    div.rn.f32 %ft0, %ft0, %ft1;");
    let _ = writeln!(out, "    add.u32 %r28, %r25, %r3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd23, %r28, 4;");
    let _ = writeln!(out, "    add.u64 %rd23, %rd10, %rd23;");
    let _ = writeln!(out, "    st.global.f32 [%rd23], %ft0;");
    let _ = writeln!(out, "L_TCB_SFX_DONE:");

    // Scale smem_q in-place by exp(G_i) -> MMA 9: dH = exp(G_last)*dH + Q_scaled^T @ dY!
    let _ = writeln!(out, "    shr.u32 %r28, %r3, 3;"); // row_in_pass 0..15
    let _ = writeln!(out, "    and.b32 %r29, %r3, 7;"); // chunk 0..7
    for pass in 0_u32..2 {
        let row_add = pass * 16;
        if row_add == 0 {
            let _ = writeln!(out, "    mov.u32 %r30, %r28;");
        } else {
            let _ = writeln!(out, "    add.u32 %r30, %r28, {row_add};");
        }
        let _ = writeln!(out, "    mul.wide.u32 %rd20, %r30, 4;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd19, %rd20;");
        let _ = writeln!(out, "    ld.shared.f32 %ft0, [%rd20];"); // G_i
        let _ = writeln!(out, "    mul.f32 %ft0, %ft0, {log2e};");
        let _ = writeln!(out, "    ex2.approx.f32 %ft0, %ft0;"); // exp(G_i)
        let _ = writeln!(out, "    and.b32 %r31, %r30, 7;");
        let _ = writeln!(out, "    xor.b32 %r31, %r29, %r31;");
        let _ = writeln!(out, "    shl.b32 %r32, %r30, 7;");
        let _ = writeln!(out, "    shl.b32 %r31, %r31, 4;");
        let _ = writeln!(out, "    add.u32 %r32, %r32, %r31;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd21, %r32;");
        let _ = writeln!(out, "    add.u64 %rd21, %rd12, %rd21;");
        let _ = writeln!(
            out,
            "    ld.shared.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd21];"
        );
        for p in 0..4 {
            let _ = writeln!(out, "    mov.b32 {{%rh0, %rh1}}, %rb{p};");
            if target.supports_cp_async() {
                let _ = writeln!(out, "    cvt.f32.bf16 %ft1, %rh0;");
                let _ = writeln!(out, "    cvt.f32.bf16 %ft2, %rh1;");
            } else {
                let _ = writeln!(out, "    cvt.f32.f16 %ft1, %rh0;");
                let _ = writeln!(out, "    cvt.f32.f16 %ft2, %rh1;");
            }
            let _ = writeln!(out, "    mul.f32 %ft1, %ft1, %ft0;");
            let _ = writeln!(out, "    mul.f32 %ft2, %ft2, %ft0;");
            emit_pack_half2(target, &format!("%rb{p}"), "%ft1", "%ft2", out);
        }
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd21], {{%rb0, %rb1, %rb2, %rb3}};"
        );
    }
    let _ = writeln!(out, "    bar.sync 0;");

    // Decay permanent FP32 %fdh0..%fdh31 by exp(G_last)
    for i in 0..32 {
        let _ = writeln!(out, "    mul.f32 %fdh{i}, %fdh{i}, %ft13;");
    }

    // MMA 9: %fdh[w*16..+15, 0..63] += Q_scaled^T [16x32] @ dY [32x64]!
    let _ = writeln!(out, "    shl.b32 %r28, %r4, 1;"); // warp * 2
    let _ = writeln!(out, "    add.u32 %r28, %r28, %r19;");
    let _ = writeln!(out, "    xor.b32 %r28, %r28, %r17;");
    let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
    let _ = writeln!(out, "    add.u32 %r28, %r20, %r28;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r28;");
    let _ = writeln!(out, "    add.u64 %rd22, %rd12, %rd22;"); // smem_q_scaled trans base
    let _ = writeln!(
        out,
        "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rp0, %rp1, %rp2, %rp3}}, [%rd22];"
    );
    let _ = writeln!(
        out,
        "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rp4, %rp5, %rp6, %rp7}}, [%rd22+2048];"
    );
    for dt in 0_u32..4 {
        let c0 = dt * 2;
        let _ = writeln!(out, "    add.u32 %r28, %r14, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r15;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r21, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd23, %r28;");
        let _ = writeln!(out, "    add.u64 %rd23, %rd15, %rd23;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd23];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd23+2048];"
        );
        for (sub_n, b0a, b1a, b0b, b1b) in [
            (0_u32, "%rb4", "%rb5", "%rb8", "%rb9"),
            (1, "%rb6", "%rb7", "%rb10", "%rb11"),
        ] {
            let ob = (dt * 2 + sub_n) * 4;
            let (d0, d1, d2, d3) = (
                format!("%fdh{ob}"),
                format!("%fdh{}", ob + 1),
                format!("%fdh{}", ob + 2),
                format!("%fdh{}", ob + 3),
            );
            emit_mma_k16(
                target, &d0, &d1, &d2, &d3, "%rp0", "%rp1", "%rp2", "%rp3", b0a, b1a, out,
            );
            emit_mma_k16(
                target, &d0, &d1, &d2, &d3, "%rp4", "%rp5", "%rp6", "%rp7", b0b, b1b, out,
            );
        }
    }

    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r24, 0;");
    let _ = writeln!(out, "    @%p3 bra L_TCB_DONE;");
    let _ = writeln!(out, "    sub.u32 %r24, %r24, 1;");
    let _ = writeln!(out, "    bra L_TCB_LOOP;");
    let _ = writeln!(out);

    // Store final dH0 if p_dh0 != 0
    let _ = writeln!(out, "L_TCB_DONE:");
    let _ = writeln!(out, "    @!%p1 bra L_TCB_EXIT;");
    for (r_idx, r_reg) in [(0_u32, "%r11"), (1, "%r12")] {
        let _ = writeln!(out, "    mul.wide.u32 %rd20, {r_reg}, 256;");
        let _ = writeln!(out, "    mul.wide.u32 %rd21, %r8, 4;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd11, %rd20;");
        for nc in 0_u32..8 {
            let f0 = nc * 4 + r_idx * 2;
            let f1 = f0 + 1;
            let off = nc * 32;
            if off == 0 {
                let _ = writeln!(out, "    st.global.v2.f32 [%rd20], {{%fdh{f0}, %fdh{f1}}};");
            } else {
                let _ = writeln!(
                    out,
                    "    st.global.v2.f32 [%rd20+{off}], {{%fdh{f0}, %fdh{f1}}};"
                );
            }
        }
    }
    let _ = writeln!(out, "L_TCB_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
