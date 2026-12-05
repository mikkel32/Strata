//! Milestone 28 — Fused SRAM Chunked Gated Linear Recurrence (`C=32, D=64`).
//!
//! Computes exact gated linear recurrence:
//!   `h_t = g_t * h_{t-1} + k_t * v_t^T`,   `y_t = q_t^T * h_t`
//! over `[B, H, T, D=64]` inputs and scalar gate `g: [B, H, T]` in `(0, 1]` with ZERO `O(T * D^2)`
//! HBM state materialization!
//!
//! Emits three zero-spill PTX kernels:
//! 1. `strata_rt_gated_recurrence_tc_fwd` — Tensor Core `mma.sync` chunked forward (`m16n8k8` FP16
//!    on `sm_75`, `m16n8k16` BF16 + `cp.async` on `sm_80`/`sm_90`) executing ALL 4 matrix products
//!    (`Q@K^T`, `M@V`, `Q@H`, `K_scaled^T@V`) on Tensor Cores while keeping `H_c [64x64]` permanently
//!    in FP32 registers (`%fh0..%fh31`) across chunks (`20.1 KiB` SRAM).
//! 2. `strata_rt_gated_recurrence_f32_fwd` — Exact FP32 SRAM-tiled chunked forward (`32 KiB` SRAM,
//!    register-resident `H_c`), achieving `<1e-6` precision for `torch.autograd.gradcheck` and CPU parity.
//! 3. `strata_rt_gated_recurrence_f32_bwd` — Single-pass reverse-chunk fused SRAM recomputed backward
//!    computing exact `(dQ, dK, dV, dG, dH0)` with register-resident `H_c` & `dH` (`0 O(T*C)` HBM).

use std::fmt::Write;

use crate::emit_flash_attn_tc::{emit_mma_k16, emit_pack_half2};
use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing ONLY the M28 Gated Linear Recurrence kernels.
pub fn emit_gated_recurrence_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_gated_recurrence_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M28+ Gated Linear Recurrence kernels (`tc_fwd`, `tc_bwd`, `f32_fwd`, `f32_bwd`).
pub(crate) fn emit_gated_recurrence_kernels(target: PtxTarget, out: &mut String) {
    emit_gated_rec_tc_fwd(target, out);
    out.push('\n');
    crate::emit_gated_recurrence_bwd::emit_gated_rec_tc_bwd(target, out);
    out.push('\n');
    emit_gated_rec_f32_fwd(out);
    out.push('\n');
    emit_gated_rec_f32_bwd(out);
}

/// Emit cooperative load of `[32 x 64]` FP32 global tile into XOR-swizzled `[32 x 64]` half SRAM
/// (`128` threads × `16` elements = 2 passes of 8 elements/thread = 1 `st.shared.v4.b32`/pass).
/// Uses scratch regs `%r28..%r33`, `%rd20..%rd22`, `%ft0..%ft7`, `%rb0..%rb3`, `%rh0..%rh1`, `%p10`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_load_f32_to_swz_half_32x64(
    target: PtxTarget,
    tag: &str,
    g_base_rd: &str,
    t0_r: &str,
    seq_r: &str,
    smem_base_rd: &str,
    out: &mut String,
) {
    let zero_hex = ptx_f32_hex(0.0);
    // 32 rows x 8 chunks (8 halfs/chunk) = 256 chunks -> 2 passes for 128 threads!
    let _ = writeln!(out, "    shr.u32 %r28, %r3, 3;"); // row_in_pass 0..15
    let _ = writeln!(out, "    and.b32 %r29, %r3, 7;"); // chunk 0..7
    for pass in 0_u32..2 {
        let row_add = pass * 16;
        if row_add == 0 {
            let _ = writeln!(out, "    mov.u32 %r30, %r28;");
        } else {
            let _ = writeln!(out, "    add.u32 %r30, %r28, {row_add};");
        }
        let _ = writeln!(out, "    add.u32 %r31, {t0_r}, %r30;"); // global t
        let _ = writeln!(out, "    setp.lt.u32 %p10, %r31, {seq_r};");
        // swz_chunk = chunk ^ (local_row & 7), byte_off = local_row*128 + swz_chunk*16
        let _ = writeln!(out, "    and.b32 %r32, %r30, 7;");
        let _ = writeln!(out, "    xor.b32 %r32, %r29, %r32;");
        let _ = writeln!(out, "    shl.b32 %r33, %r30, 7;");
        let _ = writeln!(out, "    shl.b32 %r32, %r32, 4;");
        let _ = writeln!(out, "    add.u32 %r33, %r33, %r32;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r33;");
        let _ = writeln!(out, "    add.u64 %rd20, {smem_base_rd}, %rd20;");

        for i in 0..8 {
            let _ = writeln!(out, "    mov.f32 %ft{i}, {zero_hex};");
        }
        let _ = writeln!(out, "    @!%p10 bra L_GRLD_{tag}_{pass};");
        // global byte offset = (t * 64 + chunk * 8) * 4 = t * 256 + chunk * 32
        let _ = writeln!(out, "    mul.wide.u32 %rd21, %r31, 256;");
        let _ = writeln!(out, "    mul.wide.u32 %rd22, %r29, 32;");
        let _ = writeln!(out, "    add.u64 %rd21, %rd21, %rd22;");
        let _ = writeln!(out, "    add.u64 %rd21, {g_base_rd}, %rd21;");
        let _ = writeln!(
            out,
            "    ld.global.v4.f32 {{%ft0, %ft1, %ft2, %ft3}}, [%rd21];"
        );
        let _ = writeln!(
            out,
            "    ld.global.v4.f32 {{%ft4, %ft5, %ft6, %ft7}}, [%rd21+16];"
        );
        let _ = writeln!(out, "L_GRLD_{tag}_{pass}:");
        for p in 0..4 {
            emit_pack_half2(
                target,
                &format!("%rb{p}"),
                &format!("%ft{}", p * 2),
                &format!("%ft{}", p * 2 + 1),
                out,
            );
        }
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd20], {{%rb0, %rb1, %rb2, %rb3}};"
        );
    }
}

/// Emit warp-0 exact inclusive log-decay scan `G_i = sum_{r=0..i} ln(max(g[t0+r], 1e-6))`
/// into `smem_g[0..31]` (`f32`) AND raw `g` into `smem_rawg[0..31]` if `smem_rawg_rd.is_some()`.
/// Uses `%r28`, `%rd20`, `%ft0..%ft2`, `%p10..%p11`.
pub(crate) fn emit_compute_chunk_log_g(
    tag: &str,
    g_base_rd: &str,
    t0_r: &str,
    seq_r: &str,
    smem_g_rd: &str,
    smem_rawg_rd: Option<&str>,
    out: &mut String,
) {
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let min_g = ptx_f32_hex(1e-6_f32);
    let ln2 = ptx_f32_hex(std::f32::consts::LN_2);

    let _ = writeln!(out, "    setp.lt.u32 %p10, %r3, 32;");
    let _ = writeln!(out, "    @!%p10 bra L_GRG_DONE_{tag};");
    let _ = writeln!(out, "    add.u32 %r28, {t0_r}, %r3;");
    let _ = writeln!(out, "    setp.lt.u32 %p11, %r28, {seq_r};");
    let _ = writeln!(out, "    mov.f32 %ft0, {one_hex};");
    let _ = writeln!(out, "    @!%p11 bra L_GRG_LOG_{tag};");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r28, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, {g_base_rd}, %rd20;");
    let _ = writeln!(out, "    ld.global.f32 %ft0, [%rd20];");
    let _ = writeln!(out, "    max.f32 %ft0, %ft0, {min_g};");
    let _ = writeln!(out, "L_GRG_LOG_{tag}:");
    if let Some(raw_rd) = smem_rawg_rd {
        let _ = writeln!(out, "    mul.wide.u32 %rd20, %r3, 4;");
        let _ = writeln!(out, "    add.u64 %rd20, {raw_rd}, %rd20;");
        let _ = writeln!(out, "    st.shared.f32 [%rd20], %ft0;");
    }
    // ln(g) = lg2(g) * ln(2); for OOB (g=1.0), lg2(1.0) = 0.0!
    let _ = writeln!(out, "    lg2.approx.f32 %ft1, %ft0;");
    let _ = writeln!(out, "    mul.f32 %ft1, %ft1, {ln2};");
    let _ = writeln!(out, "    selp.f32 %ft1, %ft1, {zero_hex}, %p11;");
    // 5-step warp-0 Hillis-Steele inclusive prefix sum of log_g!
    for delta in [1_u32, 2, 4, 8, 16] {
        let _ = writeln!(
            out,
            "    shfl.sync.up.b32 %ft2, %ft1, {delta}, 0, 0xffffffff;"
        );
        let _ = writeln!(out, "    setp.ge.u32 %p11, %r3, {delta};");
        let _ = writeln!(out, "    @%p11 add.f32 %ft1, %ft1, %ft2;");
    }
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, {smem_g_rd}, %rd20;");
    let _ = writeln!(out, "    st.shared.f32 [%rd20], %ft1;");
    let _ = writeln!(out, "L_GRG_DONE_{tag}:");
}

/// Tensor Core `mma.sync` Chunked Gated Linear Recurrence Forward (`C=32, D=64`).
///
/// Grid: `(batch * heads, 1, 1)`, Block: `(128, 1, 1)` (4 warps).
fn emit_gated_rec_tc_fwd(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);

    let _ = writeln!(
        out,
        "// Strata M28 Tensor Core Chunked Gated Linear Recurrence Forward (C=32, D=64, 4x mma.sync, target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_gated_recurrence_tc_fwd(");
    let _ = writeln!(out, "    .param .u64 p_q,");
    let _ = writeln!(out, "    .param .u64 p_k,");
    let _ = writeln!(out, "    .param .u64 p_v,");
    let _ = writeln!(out, "    .param .u64 p_g,");
    let _ = writeln!(out, "    .param .u64 p_h0,");
    let _ = writeln!(out, "    .param .u64 p_y,");
    let _ = writeln!(out, "    .param .u64 p_h_chunks,");
    let _ = writeln!(out, "    .param .u64 p_h_final,");
    let _ = writeln!(out, "    .param .u32 p_seq");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<16>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<44>;");
    let _ = writeln!(out, "    .reg .u64 %rd<28>;");
    let _ = writeln!(out, "    .reg .b32 %rb<20>;");
    let _ = writeln!(out, "    .reg .b32 %rp<8>;");
    let _ = writeln!(out, "    .reg .f32 %fh<32>;"); // permanent H_c [16x64] per warp in FP32!
    let _ = writeln!(out, "    .reg .f32 %fs<16>;"); // S [16x32] / Y_intra [16x32]
    let _ = writeln!(out, "    .reg .f32 %fy<16>;"); // Y_inter [16x32]
    let _ = writeln!(out, "    .reg .f32 %ft<12>;");

    let _ = writeln!(out, "    .shared .align 16 .b8 smem_q[4096];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_k[4096];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_v[4096];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_h[8192];"); // 64x64 half XOR-swizzled
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_g[32];");
    let _ = writeln!(out);

    // Load params & offset to this CTA's (b, h) head = %ctaid.x!
    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_g];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_h0];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_y];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_h_chunks];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_h_final];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_seq];");

    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;"); // bh
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // tid 0..127
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;"); // warp_id 0..3
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;"); // lane 0..31
    let _ = writeln!(out, "    shr.u32 %r6, %r5, 2;"); // group_id 0..7
    let _ = writeln!(out, "    and.b32 %r7, %r5, 3;"); // t 0..3
    let _ = writeln!(out, "    shl.b32 %r8, %r7, 1;"); // t * 2
    let _ = writeln!(out, "    shr.u32 %r9, %r4, 1;"); // w_m (0..1)
    let _ = writeln!(out, "    and.b32 %r10, %r4, 1;"); // w_n (0..1)

    // Head base offsets:
    // Q, K, V, Y: bh * seq * 64 * 4 bytes = bh * seq * 256
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r1, %r0;");
    let _ = writeln!(out, "    mul.lo.u64 %rd9, %rd8, 256;");
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd9;");
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd9;");
    let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd9;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd5, %rd9;");
    // G: bh * seq * 4
    let _ = writeln!(out, "    shl.b64 %rd9, %rd8, 2;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd9;");
    // H0 / H_final: bh * 64 * 64 * 4 = bh * 16384
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r1, 16384;");
    let _ = writeln!(out, "    setp.ne.u64 %p0, %rd4, 0;");
    let _ = writeln!(out, "    @%p0 add.u64 %rd4, %rd4, %rd9;");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd7, 0;");
    let _ = writeln!(out, "    @%p1 add.u64 %rd7, %rd7, %rd9;");
    // H_chunks: num_chunks = (seq + 31) >> 5; offset = bh * num_chunks * 16384
    let _ = writeln!(out, "    add.u32 %r2, %r0, 31;");
    let _ = writeln!(out, "    shr.u32 %r2, %r2, 5;"); // num_chunks
    let _ = writeln!(out, "    setp.ne.u64 %p2, %rd6, 0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r1, %r2;");
    let _ = writeln!(out, "    mul.lo.u64 %rd8, %rd8, 16384;");
    let _ = writeln!(out, "    @%p2 add.u64 %rd6, %rd6, %rd8;");

    // SRAM base pointers
    let _ = writeln!(out, "    mov.u64 %rd10, smem_q;");
    let _ = writeln!(out, "    mov.u64 %rd11, smem_k;");
    let _ = writeln!(out, "    mov.u64 %rd12, smem_v;");
    let _ = writeln!(out, "    mov.u64 %rd13, smem_h;");
    let _ = writeln!(out, "    mov.u64 %rd14, smem_g;");

    // Initialize %fh0..%fh31 from H0 (or 0.0 if p_h0 == 0)!
    // Warp w owns rows w*16 + group_id (+8 for row1), cols n_col*8 + t*2 (+1)
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fh{i}, {zero_hex};");
    }
    let _ = writeln!(out, "    shl.b32 %r11, %r4, 4;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, %r6;"); // h_row0 = warp*16 + group_id
    let _ = writeln!(out, "    add.u32 %r12, %r11, 8;"); // h_row1 = h_row0 + 8
    let _ = writeln!(out, "    @!%p0 bra L_H0_DONE;");
    for (r_idx, r_reg) in [(0_u32, "%r11"), (1, "%r12")] {
        let _ = writeln!(out, "    mul.wide.u32 %rd20, {r_reg}, 256;");
        let _ = writeln!(out, "    mul.wide.u32 %rd21, %r8, 4;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd4, %rd20;");
        for nc in 0_u32..8 {
            let f0 = nc * 4 + r_idx * 2;
            let f1 = f0 + 1;
            let off = nc * 32;
            if off == 0 {
                let _ = writeln!(out, "    ld.global.v2.f32 {{%fh{f0}, %fh{f1}}}, [%rd20];");
            } else {
                let _ = writeln!(
                    out,
                    "    ld.global.v2.f32 {{%fh{f0}, %fh{f1}}}, [%rd20+{off}];"
                );
            }
        }
    }
    let _ = writeln!(out, "L_H0_DONE:");

    // Precompute ldmatrix lane indices (identical to M27 D=64!)
    let _ = writeln!(out, "    and.b32 %r13, %r5, 15;"); // a_row16
    let _ = writeln!(out, "    shr.u32 %r14, %r5, 4;"); // a_sub
    let _ = writeln!(out, "    and.b32 %r15, %r13, 7;"); // a_mod8
    let _ = writeln!(out, "    shl.b32 %r16, %r9, 4;");
    let _ = writeln!(out, "    add.u32 %r16, %r16, %r13;");
    let _ = writeln!(out, "    shl.b32 %r16, %r16, 7;"); // q_row_byte_off (w_m*16 + a_row16) * 128
    let _ = writeln!(out, "    and.b32 %r17, %r5, 7;"); // b_mod8
    let _ = writeln!(out, "    shl.b32 %r18, %r14, 3;");
    let _ = writeln!(out, "    or.b32 %r18, %r18, %r17;"); // b_row16 = ((lane>>4)<<3)|(lane&7)
    let _ = writeln!(out, "    shr.u32 %r19, %r5, 3;");
    let _ = writeln!(out, "    and.b32 %r19, %r19, 1;"); // b_sub = (lane>>3)&1
    let _ = writeln!(out, "    shl.b32 %r20, %r18, 7;"); // k_b_row_byte_off
    let _ = writeln!(out, "    shl.b32 %r21, %r13, 7;"); // v_trans_row_byte_off

    // Local Q row indices for this warp's Y output: %r22 = w_m*16 + group_id, %r23 = +8
    let _ = writeln!(out, "    shl.b32 %r22, %r9, 4;");
    let _ = writeln!(out, "    add.u32 %r22, %r22, %r6;");
    let _ = writeln!(out, "    add.u32 %r23, %r22, 8;");

    let _ = writeln!(out, "    mov.u32 %r24, 0;"); // chunk c = 0
    let _ = writeln!(out, "    mov.u32 %r25, 0;"); // t0 = c * 32

    // ==================== MAIN CHUNK LOOP (`c = 0 .. num_chunks - 1`) ====================
    let _ = writeln!(out, "L_GRTC_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p3, %r24, %r2;");
    let _ = writeln!(out, "    @%p3 bra L_GRTC_DONE;");

    // 1. Save FP32 H_c -> h_chunks[c] (if non-null) AND pack H_c -> half into XOR-swizzled smem_h!
    for (r_idx, r_reg) in [(0_u32, "%r11"), (1, "%r12")] {
        let _ = writeln!(out, "    @!%p2 bra L_HCK_SKIP_{r_idx};");
        let _ = writeln!(out, "    mul.wide.u32 %rd20, %r24, 16384;");
        let _ = writeln!(out, "    mul.wide.u32 %rd21, {r_reg}, 256;");
        let _ = writeln!(out, "    mul.wide.u32 %rd22, %r8, 4;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd22;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd6, %rd20;");
        for nc in 0_u32..8 {
            let f0 = nc * 4 + r_idx * 2;
            let f1 = f0 + 1;
            let off = nc * 32;
            if off == 0 {
                let _ = writeln!(out, "    st.global.v2.f32 [%rd20], {{%fh{f0}, %fh{f1}}};");
            } else {
                let _ = writeln!(
                    out,
                    "    st.global.v2.f32 [%rd20+{off}], {{%fh{f0}, %fh{f1}}};"
                );
            }
        }
        let _ = writeln!(out, "L_HCK_SKIP_{r_idx}:");

        // Pack into XOR-swizzled smem_h[64 x 64 half] (swz_chunk = nc ^ (row & 7), + t*4 B!)
        let _ = writeln!(out, "    and.b32 %r28, {r_reg}, 7;");
        let _ = writeln!(out, "    shl.b32 %r29, {r_reg}, 7;");
        let _ = writeln!(out, "    shl.b32 %r30, %r7, 2;"); // t * 4 B (2 halfs!)
        let _ = writeln!(out, "    add.u32 %r29, %r29, %r30;");
        for nc in 0_u32..8 {
            let f0 = nc * 4 + r_idx * 2;
            let f1 = f0 + 1;
            emit_pack_half2(
                target,
                "%rb0",
                &format!("%fh{f0}"),
                &format!("%fh{f1}"),
                out,
            );
            let _ = writeln!(out, "    xor.b32 %r31, %r28, {nc};");
            let _ = writeln!(out, "    shl.b32 %r31, %r31, 4;");
            let _ = writeln!(out, "    add.u32 %r31, %r29, %r31;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r31;");
            let _ = writeln!(out, "    add.u64 %rd20, %rd13, %rd20;");
            let _ = writeln!(out, "    st.shared.b32 [%rd20], %rb0;");
        }
    }

    // 2. Stage Q, K, V [32 x 64] into XOR-swizzled half SRAM & compute cumulative log_g -> smem_g!
    emit_load_f32_to_swz_half_32x64(target, "Q", "%rd0", "%r25", "%r0", "%rd10", out);
    emit_load_f32_to_swz_half_32x64(target, "K", "%rd1", "%r25", "%r0", "%rd11", out);
    emit_load_f32_to_swz_half_32x64(target, "V", "%rd2", "%r25", "%r0", "%rd12", out);
    emit_compute_chunk_log_g("TC", "%rd3", "%r25", "%r0", "%rd14", None, out);
    let _ = writeln!(out, "    bar.sync 0;");

    // 3. MMA 1: S [16 x 32] = Q [16 x 64] @ K^T [64 x 32]!
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fs{i}, {zero_hex};");
    }
    for dt in 0_u32..4 {
        let c0 = dt * 2;
        let _ = writeln!(out, "    add.u32 %r28, %r14, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r15;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r16, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r28;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd10, %rd20;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, [%rd20];"
        );

        let _ = writeln!(out, "    add.u32 %r28, %r19, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r17;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r20, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd21, %r28;");
        let _ = writeln!(out, "    add.u64 %rd21, %rd11, %rd21;");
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

    // 4. Apply causal exponential decay M[i, j] = (j <= i) ? exp(G_i - G_j) * S[i, j] : 0.0
    //    and pack directly into %rp0..%rp7!
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r22, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd14, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %ft8, [%rd20];"); // G_i0
    let _ = writeln!(out, "    ld.shared.f32 %ft9, [%rd20+32];"); // G_i1 (i0 + 8)
    for nt in 0_u32..4 {
        for sub in 0_u32..2 {
            let col_off = nt * 8 + sub;
            let _ = writeln!(out, "    add.u32 %r28, %r8, {col_off};"); // j in 0..31
            let _ = writeln!(out, "    mul.wide.u32 %rd21, %r28, 4;");
            let _ = writeln!(out, "    add.u64 %rd21, %rd14, %rd21;");
            let _ = writeln!(out, "    ld.shared.f32 %ft0, [%rd21];"); // G_j
            for (i_reg, g_i_reg, s_reg) in [
                ("%r22", "%ft8", nt * 4 + sub),
                ("%r23", "%ft9", nt * 4 + 2 + sub),
            ] {
                let _ = writeln!(out, "    setp.le.u32 %p4, %r28, {i_reg};");
                let _ = writeln!(out, "    sub.f32 %ft1, {g_i_reg}, %ft0;");
                let _ = writeln!(out, "    mul.f32 %ft1, %ft1, {log2e};");
                let _ = writeln!(out, "    ex2.approx.f32 %ft1, %ft1;");
                let _ = writeln!(out, "    mul.f32 %ft1, %fs{s_reg}, %ft1;");
                let _ = writeln!(out, "    selp.f32 %fs{s_reg}, %ft1, {zero_hex}, %p4;");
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
    }

    // 5. MMA 2 (`Y_intra [16x32] = M [16x32] @ V [32x32_wn]`) & MMA 3 (`Y_inter [16x32] = Q [16x64] @ H_c [64x32_wn]`)!
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fs{i}, {zero_hex};"); // Y_intra
        let _ = writeln!(out, "    mov.f32 %fy{i}, {zero_hex};"); // Y_inter
    }
    // MMA 2: 2 16-col chunks of V starting at w_n * 4
    let _ = writeln!(out, "    shl.b32 %r26, %r10, 2;"); // w_n * 4 (chunk base: 0 or 4)
    for loc_dt in 0_u32..2 {
        let _ = writeln!(out, "    add.u32 %r28, %r26, {};", loc_dt * 2);
        let _ = writeln!(out, "    add.u32 %r28, %r28, %r14;");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r15;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r21, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r28;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd12, %rd20;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd20];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd20+2048];"
        );
        for (sub_n, b0a, b1a, b0b, b1b) in [
            (0_u32, "%rb4", "%rb5", "%rb8", "%rb9"),
            (1, "%rb6", "%rb7", "%rb10", "%rb11"),
        ] {
            let ob = (loc_dt * 2 + sub_n) * 4;
            let (d0, d1, d2, d3) = (
                format!("%fs{ob}"),
                format!("%fs{}", ob + 1),
                format!("%fs{}", ob + 2),
                format!("%fs{}", ob + 3),
            );
            emit_mma_k16(
                target, &d0, &d1, &d2, &d3, "%rp0", "%rp1", "%rp2", "%rp3", b0a, b1a, out,
            );
            emit_mma_k16(
                target, &d0, &d1, &d2, &d3, "%rp4", "%rp5", "%rp6", "%rp7", b0b, b1b, out,
            );
        }
    }

    // MMA 3: Y_inter = Q [16x64] @ H_c [64x32_wn] (4 K-steps of 16 over smem_h!)
    for ks in 0_u32..4 {
        let c0 = ks * 2;
        let h_off = ks * 2048;
        let _ = writeln!(out, "    add.u32 %r28, %r14, {c0};");
        let _ = writeln!(out, "    xor.b32 %r28, %r28, %r15;");
        let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r16, %r28;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r28;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd10, %rd20;");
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
            let _ = writeln!(out, "    add.u64 %rd21, %rd13, %rd21;");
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
                    &format!("%fy{ob}"),
                    &format!("%fy{}", ob + 1),
                    &format!("%fy{}", ob + 2),
                    &format!("%fy{}", ob + 3),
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

    // Combine Y = Y_intra + exp(G_i) * Y_inter and store to global p_y!
    let _ = writeln!(out, "    mul.f32 %ft8, %ft8, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %ft8, %ft8;"); // exp(G_i0)
    let _ = writeln!(out, "    mul.f32 %ft9, %ft9, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %ft9, %ft9;"); // exp(G_i1)
    let _ = writeln!(out, "    shl.b32 %r27, %r10, 5;");
    let _ = writeln!(out, "    add.u32 %r27, %r27, %r8;"); // col_base = w_n*32 + t*2
    for (r_idx, loc_r, exp_g) in [(0_u32, "%r22", "%ft8"), (1, "%r23", "%ft9")] {
        let _ = writeln!(out, "    add.u32 %r28, %r25, {loc_r};");
        let _ = writeln!(out, "    setp.lt.u32 %p5, %r28, %r0;");
        let _ = writeln!(out, "    @!%p5 bra L_GRY_SKIP_{r_idx};");
        let _ = writeln!(out, "    mul.wide.u32 %rd20, %r28, 256;");
        let _ = writeln!(out, "    mul.wide.u32 %rd21, %r27, 4;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd5, %rd20;");
        for nc in 0_u32..4 {
            let i0 = nc * 4 + r_idx * 2;
            let i1 = i0 + 1;
            let off = nc * 32;
            let _ = writeln!(out, "    fma.rn.f32 %ft0, {exp_g}, %fy{i0}, %fs{i0};");
            let _ = writeln!(out, "    fma.rn.f32 %ft1, {exp_g}, %fy{i1}, %fs{i1};");
            if off == 0 {
                let _ = writeln!(out, "    st.global.v2.f32 [%rd20], {{%ft0, %ft1}};");
            } else {
                let _ = writeln!(out, "    st.global.v2.f32 [%rd20+{off}], {{%ft0, %ft1}};");
            }
        }
        let _ = writeln!(out, "L_GRY_SKIP_{r_idx}:");
    }

    // 6. Scale smem_k in-place by exp(G_last - G_j) -> MMA 4 updates permanent FP32 %fh0..%fh31!
    let _ = writeln!(out, "    bar.sync 0;");
    // G_last = smem_g[min(31, seq - 1 - t0)] (note: OOB slots have G_j == G_last anyway!)
    let _ = writeln!(out, "    ld.shared.f32 %ft10, [%rd14+124];"); // smem_g[31] == G_last!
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
        let _ = writeln!(out, "    add.u64 %rd20, %rd14, %rd20;");
        let _ = writeln!(out, "    ld.shared.f32 %ft0, [%rd20];"); // G_j
        let _ = writeln!(out, "    sub.f32 %ft0, %ft10, %ft0;");
        let _ = writeln!(out, "    mul.f32 %ft0, %ft0, {log2e};");
        let _ = writeln!(out, "    ex2.approx.f32 %ft0, %ft0;"); // decay_j = exp(G_last - G_j)
        // swz addr in smem_k
        let _ = writeln!(out, "    and.b32 %r31, %r30, 7;");
        let _ = writeln!(out, "    xor.b32 %r31, %r29, %r31;");
        let _ = writeln!(out, "    shl.b32 %r32, %r30, 7;");
        let _ = writeln!(out, "    shl.b32 %r31, %r31, 4;");
        let _ = writeln!(out, "    add.u32 %r32, %r32, %r31;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd21, %r32;");
        let _ = writeln!(out, "    add.u64 %rd21, %rd11, %rd21;");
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

    // Decay %fh0..%fh31 by exp(G_last)!
    let _ = writeln!(out, "    mul.f32 %ft11, %ft10, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %ft11, %ft11;");
    for i in 0..32 {
        let _ = writeln!(out, "    mul.f32 %fh{i}, %fh{i}, %ft11;");
    }

    // MMA 4: %fh[w*16..+15, 0..63] += K_scaled^T [16 x 32] @ V [32 x 64]!
    // K_scaled^T A-operand uses b_row16 (%r18 -> t 0..7 or 8..15), b_sub (%r19 -> d_sub 0 or 1), chunk = w*2 + b_sub!
    let _ = writeln!(out, "    shl.b32 %r28, %r4, 1;"); // warp * 2
    let _ = writeln!(out, "    add.u32 %r28, %r28, %r19;");
    let _ = writeln!(out, "    xor.b32 %r28, %r28, %r17;");
    let _ = writeln!(out, "    shl.b32 %r28, %r28, 4;");
    let _ = writeln!(out, "    add.u32 %r28, %r20, %r28;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r28;");
    let _ = writeln!(out, "    add.u64 %rd22, %rd11, %rd22;"); // smem_k_scaled trans base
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
        let _ = writeln!(out, "    add.u64 %rd23, %rd12, %rd23;");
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
                format!("%fh{ob}"),
                format!("%fh{}", ob + 1),
                format!("%fh{}", ob + 2),
                format!("%fh{}", ob + 3),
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
    let _ = writeln!(out, "    add.u32 %r24, %r24, 1;");
    let _ = writeln!(out, "    add.u32 %r25, %r25, 32;");
    let _ = writeln!(out, "    bra L_GRTC_LOOP;");
    let _ = writeln!(out);

    // Store final H_final if p_h_final != 0
    let _ = writeln!(out, "L_GRTC_DONE:");
    let _ = writeln!(out, "    @!%p1 bra L_GRTC_EXIT;");
    for (r_idx, r_reg) in [(0_u32, "%r11"), (1, "%r12")] {
        let _ = writeln!(out, "    mul.wide.u32 %rd20, {r_reg}, 256;");
        let _ = writeln!(out, "    mul.wide.u32 %rd21, %r8, 4;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd7, %rd20;");
        for nc in 0_u32..8 {
            let f0 = nc * 4 + r_idx * 2;
            let f1 = f0 + 1;
            let off = nc * 32;
            if off == 0 {
                let _ = writeln!(out, "    st.global.v2.f32 [%rd20], {{%fh{f0}, %fh{f1}}};");
            } else {
                let _ = writeln!(
                    out,
                    "    st.global.v2.f32 [%rd20+{off}], {{%fh{f0}, %fh{f1}}};"
                );
            }
        }
    }
    let _ = writeln!(out, "L_GRTC_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Cooperative load of `[32 x 64]` FP32 global tile into `[32 x 64]` FP32 SRAM (`8 KiB`).
/// 128 threads × 4 `v4.f32` = 16 floats/thread! Uses `%r28..%r31`, `%rd20..%rd21`, `%ft0..%ft3`, `%p10`.
fn emit_load_f32_32x64(
    tag: &str,
    g_base_rd: &str,
    t0_r: &str,
    seq_r: &str,
    smem_base_rd: &str,
    out: &mut String,
) {
    let zero_hex = ptx_f32_hex(0.0);
    // 32 rows x 16 float4s = 512 float4s -> 4 passes for 128 threads!
    let _ = writeln!(out, "    shr.u32 %r28, %r3, 4;"); // row_in_pass 0..7
    let _ = writeln!(out, "    and.b32 %r29, %r3, 15;"); // vec4 col 0..15
    for pass in 0_u32..4 {
        let row_add = pass * 8;
        if row_add == 0 {
            let _ = writeln!(out, "    mov.u32 %r30, %r28;");
        } else {
            let _ = writeln!(out, "    add.u32 %r30, %r28, {row_add};");
        }
        let _ = writeln!(out, "    add.u32 %r31, {t0_r}, %r30;");
        let _ = writeln!(out, "    setp.lt.u32 %p10, %r31, {seq_r};");
        let _ = writeln!(out, "    mov.f32 %ft0, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %ft1, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %ft2, {zero_hex};");
        let _ = writeln!(out, "    mov.f32 %ft3, {zero_hex};");
        let _ = writeln!(out, "    @!%p10 bra L_F32LD_{tag}_{pass};");
        let _ = writeln!(out, "    mul.wide.u32 %rd20, %r31, 256;");
        let _ = writeln!(out, "    mul.wide.u32 %rd21, %r29, 16;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
        let _ = writeln!(out, "    add.u64 %rd20, {g_base_rd}, %rd20;");
        let _ = writeln!(
            out,
            "    ld.global.v4.f32 {{%ft0, %ft1, %ft2, %ft3}}, [%rd20];"
        );
        let _ = writeln!(out, "L_F32LD_{tag}_{pass}:");
        let _ = writeln!(out, "    mul.wide.u32 %rd20, %r30, 256;");
        let _ = writeln!(out, "    mul.wide.u32 %rd21, %r29, 16;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
        let _ = writeln!(out, "    add.u64 %rd20, {smem_base_rd}, %rd20;");
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd20], {{%ft0, %ft1, %ft2, %ft3}};"
        );
    }
}

/// Exact FP32 SRAM-Tiled Chunked Gated Linear Recurrence Forward (`C=32, D=64`).
///
/// Thread mapping: `d = tid & 63`, `r_half = tid >> 6` (`0` -> rows `0..31`, `1` -> rows `32..63`),
/// holding `H_c[r_half*32..+31, d]` permanently in `%fh0..%fh31` (`32.1 KiB` SRAM, `<1e-6` accuracy).
fn emit_gated_rec_f32_fwd(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);

    let _ = writeln!(
        out,
        "// Strata M28 Exact FP32 SRAM-Tiled Chunked Gated Linear Recurrence Forward (C=32, D=64)"
    );
    let _ = writeln!(out, ".visible .entry strata_rt_gated_recurrence_f32_fwd(");
    let _ = writeln!(out, "    .param .u64 p_q,");
    let _ = writeln!(out, "    .param .u64 p_k,");
    let _ = writeln!(out, "    .param .u64 p_v,");
    let _ = writeln!(out, "    .param .u64 p_g,");
    let _ = writeln!(out, "    .param .u64 p_h0,");
    let _ = writeln!(out, "    .param .u64 p_y,");
    let _ = writeln!(out, "    .param .u64 p_h_chunks,");
    let _ = writeln!(out, "    .param .u64 p_h_final,");
    let _ = writeln!(out, "    .param .u32 p_seq");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<14>;");
    let _ = writeln!(out, "    .reg .u32 %r<36>;");
    let _ = writeln!(out, "    .reg .u64 %rd<26>;");
    let _ = writeln!(out, "    .reg .f32 %fh<32>;");
    let _ = writeln!(out, "    .reg .f32 %ft<12>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_q[2048];"); // 8 KiB
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_k[2048];"); // 8 KiB
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_v[2048];"); // 8 KiB
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_a[1024];"); // 4 KiB
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_tmp[1024];"); // 4 KiB (16 rows x 64 for Y reduce)
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_g[32];");
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_q];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_k];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_v];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_g];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_h0];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_y];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_h_chunks];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_h_final];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_seq];");

    let _ = writeln!(out, "    mov.u32 %r1, %ctaid.x;"); // bh
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // 0..127
    let _ = writeln!(out, "    and.b32 %r4, %r3, 63;"); // d 0..63
    let _ = writeln!(out, "    shr.u32 %r5, %r3, 6;"); // r_half 0..1
    let _ = writeln!(out, "    shl.b32 %r6, %r5, 5;"); // r_base = 0 or 32
    let _ = writeln!(out, "    add.u32 %r2, %r0, 31;");
    let _ = writeln!(out, "    shr.u32 %r2, %r2, 5;"); // num_chunks

    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r1, %r0;");
    let _ = writeln!(out, "    mul.lo.u64 %rd9, %rd8, 256;");
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd9;");
    let _ = writeln!(out, "    add.u64 %rd1, %rd1, %rd9;");
    let _ = writeln!(out, "    add.u64 %rd2, %rd2, %rd9;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd5, %rd9;");
    let _ = writeln!(out, "    shl.b64 %rd9, %rd8, 2;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r1, 16384;");
    let _ = writeln!(out, "    setp.ne.u64 %p0, %rd4, 0;");
    let _ = writeln!(out, "    @%p0 add.u64 %rd4, %rd4, %rd9;");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd7, 0;");
    let _ = writeln!(out, "    @%p1 add.u64 %rd7, %rd7, %rd9;");
    let _ = writeln!(out, "    setp.ne.u64 %p2, %rd6, 0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r1, %r2;");
    let _ = writeln!(out, "    mul.lo.u64 %rd8, %rd8, 16384;");
    let _ = writeln!(out, "    @%p2 add.u64 %rd6, %rd6, %rd8;");

    let _ = writeln!(out, "    mov.u64 %rd10, smem_q;");
    let _ = writeln!(out, "    mov.u64 %rd11, smem_k;");
    let _ = writeln!(out, "    mov.u64 %rd12, smem_v;");
    let _ = writeln!(out, "    mov.u64 %rd13, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd14, smem_tmp;");
    let _ = writeln!(out, "    mov.u64 %rd15, smem_g;");

    // Load H0 into %fh0..%fh31 (`H[r_base + u, d]`)
    for u in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fh{u}, {zero_hex};");
    }
    let _ = writeln!(out, "    @!%p0 bra L_F32_H0_DONE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r6, 256;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd4, %rd20;");
    for u in 0_u32..32 {
        let off = u * 256;
        if off == 0 {
            let _ = writeln!(out, "    ld.global.f32 %fh{u}, [%rd20];");
        } else {
            let _ = writeln!(out, "    ld.global.f32 %fh{u}, [%rd20+{off}];");
        }
    }
    let _ = writeln!(out, "L_F32_H0_DONE:");

    let _ = writeln!(out, "    mov.u32 %r7, 0;"); // chunk c
    let _ = writeln!(out, "    mov.u32 %r8, 0;"); // t0 = c*32

    let _ = writeln!(out, "L_F32_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p3, %r7, %r2;");
    let _ = writeln!(out, "    @%p3 bra L_F32_DONE;");

    // 1. Save H_c -> h_chunks[c] (if non-null)
    let _ = writeln!(out, "    @!%p2 bra L_F32_HCK_SKIP;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r7, 16384;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r6, 256;");
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd22;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd6, %rd20;");
    for u in 0_u32..32 {
        let off = u * 256;
        if off == 0 {
            let _ = writeln!(out, "    st.global.f32 [%rd20], %fh{u};");
        } else {
            let _ = writeln!(out, "    st.global.f32 [%rd20+{off}], %fh{u};");
        }
    }
    let _ = writeln!(out, "L_F32_HCK_SKIP:");

    // 2. Stage Q, K, V [32 x 64] & cumulative log_g -> smem_g
    emit_load_f32_32x64("FQ", "%rd0", "%r8", "%r0", "%rd10", out);
    emit_load_f32_32x64("FK", "%rd1", "%r8", "%r0", "%rd11", out);
    emit_load_f32_32x64("FV", "%rd2", "%r8", "%r0", "%rd12", out);
    emit_compute_chunk_log_g("F32", "%rd3", "%r8", "%r0", "%rd15", None, out);
    let _ = writeln!(out, "    bar.sync 0;");

    // 3. Compute causal decayed intra-chunk matrix A[i, j] = (j<=i) ? exp(G_i - G_j)*(q_i.k_j) : 0
    //    128 threads -> i = tid >> 2 (0..31), j_grp = tid & 3 (8 cols j_grp*8..+7)!
    let _ = writeln!(out, "    shr.u32 %r9, %r3, 2;"); // i 0..31
    let _ = writeln!(out, "    and.b32 %r10, %r3, 3;");
    let _ = writeln!(out, "    shl.b32 %r10, %r10, 3;"); // j_base = 0, 8, 16, 24
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd15, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %ft8, [%rd20];"); // G_i
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r9, 256;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd10, %rd16;"); // &smem_q[i, 0]
    let _ = writeln!(out, "    mov.u32 %r11, 0;");
    let _ = writeln!(out, "L_FA_J:");
    let _ = writeln!(out, "    setp.ge.u32 %p4, %r11, 8;");
    let _ = writeln!(out, "    @%p4 bra L_FA_DONE;");
    let _ = writeln!(out, "    add.u32 %r12, %r10, %r11;"); // j
    let _ = writeln!(out, "    mov.f32 %ft0, {zero_hex};");
    let _ = writeln!(out, "    setp.gt.u32 %p5, %r12, %r9;"); // j > i -> 0
    let _ = writeln!(out, "    @%p5 bra L_FA_ST;");
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r12, 256;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd11, %rd17;"); // &smem_k[j, 0]
    let _ = writeln!(out, "    mov.u32 %r13, 0;");
    let _ = writeln!(out, "L_FA_D:");
    let _ = writeln!(out, "    setp.ge.u32 %p6, %r13, 256;");
    let _ = writeln!(out, "    @%p6 bra L_FA_D_END;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r13;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd16, %rd20;");
    let _ = writeln!(out, "    add.u64 %rd22, %rd17, %rd20;");
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{%ft1, %ft2, %ft3, %ft4}}, [%rd21];"
    );
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{%ft5, %ft6, %ft7, %ft9}}, [%rd22];"
    );
    let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft1, %ft5, %ft0;");
    let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft2, %ft6, %ft0;");
    let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft3, %ft7, %ft0;");
    let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft4, %ft9, %ft0;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 16;");
    let _ = writeln!(out, "    bra L_FA_D;");
    let _ = writeln!(out, "L_FA_D_END:");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r12, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd15, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %ft1, [%rd20];"); // G_j
    let _ = writeln!(out, "    sub.f32 %ft1, %ft8, %ft1;");
    let _ = writeln!(out, "    mul.f32 %ft1, %ft1, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %ft1, %ft1;");
    let _ = writeln!(out, "    mul.f32 %ft0, %ft0, %ft1;");
    let _ = writeln!(out, "L_FA_ST:");
    let _ = writeln!(out, "    shl.b32 %r14, %r9, 5;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, %r12;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd13, %rd20;");
    let _ = writeln!(out, "    st.shared.f32 [%rd20], %ft0;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, 1;");
    let _ = writeln!(out, "    bra L_FA_J;");
    let _ = writeln!(out, "L_FA_DONE:");
    let _ = writeln!(out, "    bar.sync 0;");

    // 4. Compute Y[i, d] = exp(G_i) * (q_i^T H_c)[d] + (A @ V)[i, d] in 2 16-row halves (using 4 KiB smem_tmp)!
    for half_i in 0_u32..2 {
        let i_base = half_i * 16;
        let _ = writeln!(out, "    mov.u32 %r11, 0;"); // loc 0..15
        let _ = writeln!(out, "L_FY_H{half_i}:");
        let _ = writeln!(out, "    setp.ge.u32 %p4, %r11, 16;");
        let _ = writeln!(out, "    @%p4 bra L_FY_H{half_i}_REDUCE;");
        let _ = writeln!(out, "    add.u32 %r12, %r11, {i_base};"); // i in 0..31
        // Partial dot: sum_{u=0..31} smem_q[i, r_base + u] * %fh{u}
        let _ = writeln!(out, "    mul.wide.u32 %rd16, %r12, 256;");
        let _ = writeln!(out, "    mul.wide.u32 %rd17, %r6, 4;");
        let _ = writeln!(out, "    add.u64 %rd16, %rd16, %rd17;");
        let _ = writeln!(out, "    add.u64 %rd16, %rd10, %rd16;");
        let _ = writeln!(out, "    mov.f32 %ft0, {zero_hex};");
        for u4 in 0_u32..8 {
            let off = u4 * 16;
            if off == 0 {
                let _ = writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%ft1, %ft2, %ft3, %ft4}}, [%rd16];"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%ft1, %ft2, %ft3, %ft4}}, [%rd16+{off}];"
                );
            }
            let b = u4 * 4;
            let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft1, %fh{b}, %ft0;");
            let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft2, %fh{}, %ft0;", b + 1);
            let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft3, %fh{}, %ft0;", b + 2);
            let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft4, %fh{}, %ft0;", b + 3);
        }
        // r_half == 1 stores its half into smem_tmp[loc, d]; r_half == 0 keeps in %ft0? Need bar.sync per half!
        // Store r_half==1 into smem_tmp[loc, d], then after bar.sync r_half==0 adds smem_tmp + A@V -> global!
        // Even cleaner: r_half==1 writes smem_tmp[loc*64 + d] BEFORE barrier; r_half==0 reads it AFTER barrier!
        let _ = writeln!(out, "    setp.eq.u32 %p5, %r5, 1;");
        let _ = writeln!(out, "    @!%p5 bra L_FY_H{half_i}_NEXT;");
        let _ = writeln!(out, "    mul.wide.u32 %rd20, %r11, 256;");
        let _ = writeln!(out, "    mul.wide.u32 %rd21, %r4, 4;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd14, %rd20;");
        let _ = writeln!(out, "    st.shared.f32 [%rd20], %ft0;");
        let _ = writeln!(out, "L_FY_H{half_i}_NEXT:");
        // WAIT: r_half==0 also needs its %ft0 after barrier — store r_half==0? No, just compute r_half==0 AFTER barrier!
        let _ = writeln!(out, "    add.u32 %r11, %r11, 1;");
        let _ = writeln!(out, "    bra L_FY_H{half_i};");

        let _ = writeln!(out, "L_FY_H{half_i}_REDUCE:");
        let _ = writeln!(out, "    bar.sync 0;");
        // Now r_half == 0 computes its own partial + adds smem_tmp[loc, d], multiplies by exp(G_i), adds (A@V)[i,d], stores Y!
        let _ = writeln!(out, "    setp.eq.u32 %p5, %r5, 0;");
        let _ = writeln!(out, "    @!%p5 bra L_FY_H{half_i}_END;");
        let _ = writeln!(out, "    mov.u32 %r11, 0;");
        let _ = writeln!(out, "L_FY_H{half_i}_W:");
        let _ = writeln!(out, "    setp.ge.u32 %p4, %r11, 16;");
        let _ = writeln!(out, "    @%p4 bra L_FY_H{half_i}_END;");
        let _ = writeln!(out, "    add.u32 %r12, %r11, {i_base};"); // i
        let _ = writeln!(out, "    add.u32 %r13, %r8, %r12;"); // global t
        let _ = writeln!(out, "    setp.ge.u32 %p6, %r13, %r0;");
        let _ = writeln!(out, "    @%p6 bra L_FY_H{half_i}_END;");
        // r_half==0 partial (rows 0..31)
        let _ = writeln!(out, "    mul.wide.u32 %rd16, %r12, 256;");
        let _ = writeln!(out, "    add.u64 %rd16, %rd10, %rd16;");
        let _ = writeln!(out, "    mov.f32 %ft0, {zero_hex};");
        for u4 in 0_u32..8 {
            let off = u4 * 16;
            if off == 0 {
                let _ = writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%ft1, %ft2, %ft3, %ft4}}, [%rd16];"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%ft1, %ft2, %ft3, %ft4}}, [%rd16+{off}];"
                );
            }
            let b = u4 * 4;
            let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft1, %fh{b}, %ft0;");
            let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft2, %fh{}, %ft0;", b + 1);
            let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft3, %fh{}, %ft0;", b + 2);
            let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft4, %fh{}, %ft0;", b + 3);
        }
        // Add r_half==1 partial from smem_tmp[loc, d]
        let _ = writeln!(out, "    mul.wide.u32 %rd20, %r11, 256;");
        let _ = writeln!(out, "    mul.wide.u32 %rd21, %r4, 4;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd14, %rd20;");
        let _ = writeln!(out, "    ld.shared.f32 %ft5, [%rd20];");
        let _ = writeln!(out, "    add.f32 %ft0, %ft0, %ft5;");
        // Scale by exp(G_i)
        let _ = writeln!(out, "    mul.wide.u32 %rd20, %r12, 4;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd15, %rd20;");
        let _ = writeln!(out, "    ld.shared.f32 %ft5, [%rd20];");
        let _ = writeln!(out, "    mul.f32 %ft5, %ft5, {log2e};");
        let _ = writeln!(out, "    ex2.approx.f32 %ft5, %ft5;");
        let _ = writeln!(out, "    mul.f32 %ft0, %ft0, %ft5;");
        // Add intra-chunk sum_{j=0..i} A[i, j] * V[j, d]
        let _ = writeln!(out, "    mul.wide.u32 %rd17, %r12, 128;"); // &smem_a[i, 0]
        let _ = writeln!(out, "    add.u64 %rd17, %rd13, %rd17;");
        let _ = writeln!(out, "    mul.wide.u32 %rd18, %r4, 4;");
        let _ = writeln!(out, "    add.u64 %rd18, %rd12, %rd18;"); // &smem_v[0, d]
        let _ = writeln!(out, "    mov.u32 %r14, 0;");
        let _ = writeln!(out, "L_FY_H{half_i}_AV:");
        let _ = writeln!(out, "    setp.gt.u32 %p7, %r14, %r12;");
        let _ = writeln!(out, "    @%p7 bra L_FY_H{half_i}_ST;");
        let _ = writeln!(out, "    mul.wide.u32 %rd20, %r14, 4;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd17, %rd20;");
        let _ = writeln!(out, "    ld.shared.f32 %ft1, [%rd20];");
        let _ = writeln!(out, "    mul.wide.u32 %rd21, %r14, 256;");
        let _ = writeln!(out, "    add.u64 %rd21, %rd18, %rd21;");
        let _ = writeln!(out, "    ld.shared.f32 %ft2, [%rd21];");
        let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft1, %ft2, %ft0;");
        let _ = writeln!(out, "    add.u32 %r14, %r14, 1;");
        let _ = writeln!(out, "    bra L_FY_H{half_i}_AV;");
        let _ = writeln!(out, "L_FY_H{half_i}_ST:");
        let _ = writeln!(out, "    mul.wide.u32 %rd20, %r13, 256;");
        let _ = writeln!(out, "    mul.wide.u32 %rd21, %r4, 4;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd5, %rd20;");
        let _ = writeln!(out, "    st.global.f32 [%rd20], %ft0;");
        let _ = writeln!(out, "    add.u32 %r11, %r11, 1;");
        let _ = writeln!(out, "    bra L_FY_H{half_i}_W;");
        let _ = writeln!(out, "L_FY_H{half_i}_END:");
        let _ = writeln!(out, "    bar.sync 0;");
    }

    // 5. Update %fh0..%fh31: H_{c+1}[r, d] = exp(G_last)*H_c[r, d] + sum_j exp(G_last-G_j)*K[j, r]*V[j, d]!
    let _ = writeln!(out, "    ld.shared.f32 %ft8, [%rd15+124];"); // G_last
    let _ = writeln!(out, "    mul.f32 %ft9, %ft8, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %ft9, %ft9;");
    for u in 0..32 {
        let _ = writeln!(out, "    mul.f32 %fh{u}, %fh{u}, %ft9;");
    }
    let _ = writeln!(out, "    mov.u32 %r11, 0;"); // j = 0..31
    let _ = writeln!(out, "L_FH_UPD:");
    let _ = writeln!(out, "    setp.ge.u32 %p4, %r11, 32;");
    let _ = writeln!(out, "    @%p4 bra L_FH_DONE;");
    let _ = writeln!(out, "    add.u32 %r12, %r8, %r11;");
    let _ = writeln!(out, "    setp.ge.u32 %p5, %r12, %r0;");
    let _ = writeln!(out, "    @%p5 bra L_FH_DONE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd15, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %ft0, [%rd20];"); // G_j
    let _ = writeln!(out, "    sub.f32 %ft0, %ft8, %ft0;");
    let _ = writeln!(out, "    mul.f32 %ft0, %ft0, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %ft0, %ft0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r11, 256;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd20, %rd21;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd12, %rd21;");
    let _ = writeln!(out, "    ld.shared.f32 %ft5, [%rd21];"); // V[j, d]
    let _ = writeln!(out, "    mul.f32 %ft5, %ft5, %ft0;"); // v_scaled
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd22;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd11, %rd20;"); // &smem_k[j, r_base]
    for u4 in 0_u32..8 {
        let off = u4 * 16;
        if off == 0 {
            let _ = writeln!(
                out,
                "    ld.shared.v4.f32 {{%ft1, %ft2, %ft3, %ft4}}, [%rd20];"
            );
        } else {
            let _ = writeln!(
                out,
                "    ld.shared.v4.f32 {{%ft1, %ft2, %ft3, %ft4}}, [%rd20+{off}];"
            );
        }
        let b = u4 * 4;
        let _ = writeln!(out, "    fma.rn.f32 %fh{b}, %ft1, %ft5, %fh{b};");
        let _ = writeln!(
            out,
            "    fma.rn.f32 %fh{}, %ft2, %ft5, %fh{};",
            b + 1,
            b + 1
        );
        let _ = writeln!(
            out,
            "    fma.rn.f32 %fh{}, %ft3, %ft5, %fh{};",
            b + 2,
            b + 2
        );
        let _ = writeln!(
            out,
            "    fma.rn.f32 %fh{}, %ft4, %ft5, %fh{};",
            b + 3,
            b + 3
        );
    }
    let _ = writeln!(out, "    add.u32 %r11, %r11, 1;");
    let _ = writeln!(out, "    bra L_FH_UPD;");
    let _ = writeln!(out, "L_FH_DONE:");

    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 1;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, 32;");
    let _ = writeln!(out, "    bra L_F32_LOOP;");
    let _ = writeln!(out);

    // Store H_final
    let _ = writeln!(out, "L_F32_DONE:");
    let _ = writeln!(out, "    @!%p1 bra L_F32_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r6, 256;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd7, %rd20;");
    for u in 0_u32..32 {
        let off = u * 256;
        if off == 0 {
            let _ = writeln!(out, "    st.global.f32 [%rd20], %fh{u};");
        } else {
            let _ = writeln!(out, "    st.global.f32 [%rd20+{off}], %fh{u};");
        }
    }
    let _ = writeln!(out, "L_F32_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Single-Pass Reverse-Chunk Fused SRAM Recomputed Backward (`C=32, D=64`).
///
/// Computes exact `(dQ, dK, dV, dG, dH0)` with ZERO `O(T*C)` HBM using saved `h_chunks` (`O(T/32)` states).
/// Grid: `(batch * heads, 1, 1)`, Block: `(128, 1, 1)`.
fn emit_gated_rec_f32_bwd(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let log2e = ptx_f32_hex(std::f32::consts::LOG2_E);

    let _ = writeln!(
        out,
        "// Strata M28 Fused SRAM Chunked Gated Linear Recurrence Exact Recomputed Backward (C=32, D=64)"
    );
    let _ = writeln!(out, ".visible .entry strata_rt_gated_recurrence_f32_bwd(");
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
    let _ = writeln!(out, "    .reg .u32 %r<38>;");
    let _ = writeln!(out, "    .reg .u64 %rd<32>;");
    let _ = writeln!(out, "    .reg .f32 %fh<32>;"); // H_c[r_base..+31, d] (or row-major!)
    let _ = writeln!(out, "    .reg .f32 %fdh<32>;"); // dH[r_base..+31, d]
    let _ = writeln!(out, "    .reg .f32 %ft<14>;");

    // 4 x 8 KiB = 32 KiB for Q, K, V, dY + 2 x 4 KiB for A, dS + 384 B for g/rawg/dG = 40.4 KiB (<= 48 KiB!)
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_q[2048];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_k[2048];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_v[2048];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_dy[2048];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_a[1024];"); // A[i,j]
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_ds[1024];"); // dS[i,j]
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_g[32];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_rawg[32];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_dG[32];"); // dL/dG_i
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_red[128];"); // 64-col partial reduce scratch
    let _ = writeln!(out);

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
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // 0..127
    let _ = writeln!(out, "    and.b32 %r4, %r3, 63;"); // d 0..63
    let _ = writeln!(out, "    shr.u32 %r5, %r3, 6;"); // r_half 0..1
    let _ = writeln!(out, "    shl.b32 %r6, %r5, 5;"); // r_base 0 or 32
    let _ = writeln!(out, "    add.u32 %r2, %r0, 31;");
    let _ = writeln!(out, "    shr.u32 %r2, %r2, 5;"); // num_chunks
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r2, 0;");
    let _ = writeln!(out, "    @%p0 bra L_BD_EXIT;");

    // Head base offsets
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r1, %r0;");
    let _ = writeln!(out, "    mul.lo.u64 %rd13, %rd12, 256;");
    for rd in [0, 1, 2, 5, 7, 8, 9] {
        let _ = writeln!(out, "    add.u64 %rd{rd}, %rd{rd}, %rd13;");
    }
    let _ = writeln!(out, "    shl.b64 %rd13, %rd12, 2;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd13;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r1, 16384;");
    let _ = writeln!(out, "    setp.ne.u64 %p0, %rd6, 0;");
    let _ = writeln!(out, "    @%p0 add.u64 %rd6, %rd6, %rd13;");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd11, 0;");
    let _ = writeln!(out, "    @%p1 add.u64 %rd11, %rd11, %rd13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r1, %r2;");
    let _ = writeln!(out, "    mul.lo.u64 %rd12, %rd12, 16384;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd4, %rd12;"); // h_chunks head base

    // SRAM pointers (%rd12..%rd19)
    let _ = writeln!(out, "    mov.u64 %rd12, smem_q;");
    let _ = writeln!(out, "    mov.u64 %rd13, smem_k;");
    let _ = writeln!(out, "    mov.u64 %rd14, smem_v;");
    let _ = writeln!(out, "    mov.u64 %rd15, smem_dy;");
    let _ = writeln!(out, "    mov.u64 %rd16, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd17, smem_ds;");
    let _ = writeln!(out, "    mov.u64 %rd18, smem_g;");
    let _ = writeln!(out, "    mov.u64 %rd19, smem_dG;");
    let _ = writeln!(out, "    mov.u64 %rd25, smem_rawg;");
    let _ = writeln!(out, "    mov.u64 %rd26, smem_red;");

    // Initialize %fdh0..%fdh31 from dh_final (or 0.0)!
    for u in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fdh{u}, {zero_hex};");
    }
    let _ = writeln!(out, "    @!%p0 bra L_BD_DHF_DONE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r6, 256;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd6, %rd20;");
    for u in 0_u32..32 {
        let off = u * 256;
        if off == 0 {
            let _ = writeln!(out, "    ld.global.f32 %fdh{u}, [%rd20];");
        } else {
            let _ = writeln!(out, "    ld.global.f32 %fdh{u}, [%rd20+{off}];");
        }
    }
    let _ = writeln!(out, "L_BD_DHF_DONE:");

    // Reverse chunk loop: c = num_chunks - 1 down to 0
    let _ = writeln!(out, "    sub.u32 %r7, %r2, 1;");

    let _ = writeln!(out, "L_BD_LOOP:");
    let _ = writeln!(out, "    shl.b32 %r8, %r7, 5;"); // t0 = c * 32
    // chunk_len = min(32, seq - t0), last_idx = chunk_len - 1!
    let _ = writeln!(out, "    sub.u32 %r34, %r0, %r8;");
    let _ = writeln!(out, "    min.u32 %r34, %r34, 32;"); // chunk_len in 1..32
    let _ = writeln!(out, "    sub.u32 %r35, %r34, 1;"); // last_idx in 0..31

    // 1. Load saved H_c[r_base..+31, d] -> %fh0..%fh31
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r7, 16384;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r6, 256;");
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd22;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd4, %rd20;");
    for u in 0_u32..32 {
        let off = u * 256;
        if off == 0 {
            let _ = writeln!(out, "    ld.global.f32 %fh{u}, [%rd20];");
        } else {
            let _ = writeln!(out, "    ld.global.f32 %fh{u}, [%rd20+{off}];");
        }
    }

    // 2. Stage Q, K, V, dY [32 x 64], log_g -> smem_g, raw g -> smem_rawg, zero smem_dG[32]!
    emit_load_f32_32x64("BQ", "%rd0", "%r8", "%r0", "%rd12", out);
    emit_load_f32_32x64("BK", "%rd1", "%r8", "%r0", "%rd13", out);
    emit_load_f32_32x64("BV", "%rd2", "%r8", "%r0", "%rd14", out);
    emit_load_f32_32x64("BDY", "%rd5", "%r8", "%r0", "%rd15", out);
    emit_compute_chunk_log_g("BWD", "%rd3", "%r8", "%r0", "%rd18", Some("%rd25"), out);
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r3, 32;");
    let _ = writeln!(out, "    @!%p2 bra L_BD_ZDG;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd19, %rd20;");
    let _ = writeln!(out, "    st.shared.f32 [%rd20], {zero_hex};");
    let _ = writeln!(out, "L_BD_ZDG:");
    let _ = writeln!(out, "    bar.sync 0;");

    // 3. Recompute A[i,j] & dS[i,j] in SRAM + accumulate intra-chunk dG contributions!
    //    128 threads: i = tid >> 2 (0..31), j_base = (tid & 3) * 8 (8 cols/thread).
    let _ = writeln!(out, "    shr.u32 %r9, %r3, 2;"); // i
    let _ = writeln!(out, "    and.b32 %r10, %r3, 3;");
    let _ = writeln!(out, "    shl.b32 %r10, %r10, 3;"); // j_base
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd18, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %ft10, [%rd20];"); // G_i
    let _ = writeln!(out, "    mov.u32 %r11, 0;");
    let _ = writeln!(out, "L_BD_AJ:");
    let _ = writeln!(out, "    setp.ge.u32 %p3, %r11, 8;");
    let _ = writeln!(out, "    @%p3 bra L_BD_AJ_DONE;");
    let _ = writeln!(out, "    add.u32 %r12, %r10, %r11;"); // j
    let _ = writeln!(out, "    mov.f32 %ft0, {zero_hex};"); // A_ij
    let _ = writeln!(out, "    mov.f32 %ft11, {zero_hex};"); // dS_ij
    let _ = writeln!(out, "    setp.gt.u32 %p4, %r12, %r9;"); // j > i
    let _ = writeln!(out, "    setp.ge.u32 %p5, %r9, %r34;"); // i >= chunk_len
    let _ = writeln!(out, "    or.pred %p4, %p4, %p5;");
    let _ = writeln!(out, "    @%p4 bra L_BD_AJ_ST;");
    // Compute S_ij = dot(q_i, k_j) -> %ft0 AND dA_ij = dot(dY_i, v_j) -> %ft11
    let _ = writeln!(out, "    mul.wide.u32 %rd27, %r9, 256;"); // row i byte off
    let _ = writeln!(out, "    mul.wide.u32 %rd28, %r12, 256;"); // row j byte off
    let _ = writeln!(out, "    mov.u32 %r13, 0;");
    let _ = writeln!(out, "L_BD_AD:");
    let _ = writeln!(out, "    setp.ge.u32 %p6, %r13, 256;");
    let _ = writeln!(out, "    @%p6 bra L_BD_AD_END;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r13;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd27, %rd20;");
    let _ = writeln!(out, "    add.u64 %rd22, %rd28, %rd20;");
    let _ = writeln!(out, "    add.u64 %rd23, %rd12, %rd21;");
    let _ = writeln!(out, "    add.u64 %rd24, %rd13, %rd22;");
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{%ft1, %ft2, %ft3, %ft4}}, [%rd23];"
    );
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{%ft5, %ft6, %ft7, %ft8}}, [%rd24];"
    );
    let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft1, %ft5, %ft0;");
    let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft2, %ft6, %ft0;");
    let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft3, %ft7, %ft0;");
    let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft4, %ft8, %ft0;");
    let _ = writeln!(out, "    add.u64 %rd23, %rd15, %rd21;");
    let _ = writeln!(out, "    add.u64 %rd24, %rd14, %rd22;");
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{%ft1, %ft2, %ft3, %ft4}}, [%rd23];"
    );
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{%ft5, %ft6, %ft7, %ft8}}, [%rd24];"
    );
    let _ = writeln!(out, "    fma.rn.f32 %ft11, %ft1, %ft5, %ft11;");
    let _ = writeln!(out, "    fma.rn.f32 %ft11, %ft2, %ft6, %ft11;");
    let _ = writeln!(out, "    fma.rn.f32 %ft11, %ft3, %ft7, %ft11;");
    let _ = writeln!(out, "    fma.rn.f32 %ft11, %ft4, %ft8, %ft11;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 16;");
    let _ = writeln!(out, "    bra L_BD_AD;");
    let _ = writeln!(out, "L_BD_AD_END:");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r12, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd18, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %ft1, [%rd20];"); // G_j
    let _ = writeln!(out, "    sub.f32 %ft1, %ft10, %ft1;");
    let _ = writeln!(out, "    mul.f32 %ft1, %ft1, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %ft1, %ft1;"); // M_ij = exp(G_i - G_j)
    let _ = writeln!(out, "    mul.f32 %ft0, %ft0, %ft1;"); // A_ij = M_ij * S_ij
    // dG_intra term = dA_ij * A_ij (+ to dG[i], - to dG[j] when j < i)
    let _ = writeln!(out, "    mul.f32 %ft2, %ft11, %ft0;");
    let _ = writeln!(out, "    mul.f32 %ft11, %ft11, %ft1;"); // dS_ij = M_ij * dA_ij
    let _ = writeln!(out, "    setp.lt.u32 %p7, %r12, %r9;"); // strictly j < i (j==i cancels!)
    let _ = writeln!(out, "    @!%p7 bra L_BD_AJ_ST;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd19, %rd20;");
    let _ = writeln!(out, "    atom.shared.add.f32 %ft3, [%rd20], %ft2;");
    let _ = writeln!(out, "    neg.f32 %ft2, %ft2;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r12, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd19, %rd21;");
    let _ = writeln!(out, "    atom.shared.add.f32 %ft3, [%rd21], %ft2;");
    let _ = writeln!(out, "L_BD_AJ_ST:");
    let _ = writeln!(out, "    shl.b32 %r14, %r9, 5;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, %r12;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd16, %rd20;");
    let _ = writeln!(out, "    add.u64 %rd22, %rd17, %rd20;");
    let _ = writeln!(out, "    st.shared.f32 [%rd21], %ft0;"); // smem_a[i, j]
    let _ = writeln!(out, "    st.shared.f32 [%rd22], %ft11;"); // smem_ds[i, j]
    let _ = writeln!(out, "    add.u32 %r11, %r11, 1;");
    let _ = writeln!(out, "    bra L_BD_AJ;");
    let _ = writeln!(out, "L_BD_AJ_DONE:");
    let _ = writeln!(out, "    bar.sync 0;");

    // 4. Inter-chunk dG term for H_c: +exp(G_last) * <dH, H_c> -> dG[last_idx]!
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r35, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd18, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %ft12, [%rd20];"); // G_last
    let _ = writeln!(out, "    mul.f32 %ft13, %ft12, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %ft13, %ft13;"); // exp(G_last)
    let _ = writeln!(out, "    mov.f32 %ft0, {zero_hex};");
    for u in 0..32 {
        let _ = writeln!(out, "    fma.rn.f32 %ft0, %fdh{u}, %fh{u}, %ft0;");
    }
    let _ = writeln!(out, "    mul.f32 %ft0, %ft0, %ft13;");
    // Warp-reduce %ft0 -> 4 atom.shared.add.f32 into smem_dG[last_idx]!
    for mask in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft1, %ft0, {mask}, 0x1f, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %ft0, %ft0, %ft1;");
    }
    let _ = writeln!(out, "    and.b32 %r14, %r3, 31;");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r14, 0;");
    let _ = writeln!(out, "    @!%p3 bra L_BD_DGH_DONE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r35, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd19, %rd20;");
    let _ = writeln!(out, "    atom.shared.add.f32 %ft2, [%rd20], %ft0;");
    let _ = writeln!(out, "L_BD_DGH_DONE:");

    // 5. Compute dQ[i, r], dK[j, r], dV[j, d], AND remaining inter-chunk dG terms!
    //    Notice how cleanly our `(r_half, d)` mapping computes ALL THREE!
    //    For each timestep `idx = 0 .. chunk_len-1`:
    //    a) dQ_inter[idx, r] = exp(G_idx) * sum_d H_c[r, d] * dY[idx, d]
    //       AND dG_y[idx] += exp(G_idx) * sum_r q[idx, r] * (H_c @ dY[idx])[r] = sum_r dQ_inter[idx, r] * q[idx, r]!
    //       WAIT A SECOND!! LOOK AT THAT IDENTITY!!
    //       `e^{G_i} <dY_i, q_i^T H_c> == <dQ_inter[i], q_i>`!!
    //       AND `e^{G_last - G_j} <dH, k_j v_j^T> == <dV_inter[j], v_j>` (where `dV_inter[j, d] = e^{G_last-G_j} (k_j^T dH)[d]`)!!
    //       OH!! THAT SAVES AN ENTIRE MATRIX PASS!!
    let _ = writeln!(out, "    mov.u32 %r11, 0;"); // idx = 0 .. chunk_len-1
    let _ = writeln!(out, "L_BD_T:");
    let _ = writeln!(out, "    setp.ge.u32 %p3, %r11, %r34;");
    let _ = writeln!(out, "    @%p3 bra L_BD_T_DONE;");
    let _ = writeln!(out, "    add.u32 %r12, %r8, %r11;"); // global t = t0 + idx
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd18, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %ft9, [%rd20];"); // G_idx
    let _ = writeln!(out, "    mul.f32 %ft10, %ft9, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %ft10, %ft10;"); // exp(G_idx)
    let _ = writeln!(out, "    sub.f32 %ft11, %ft12, %ft9;");
    let _ = writeln!(out, "    mul.f32 %ft11, %ft11, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %ft11, %ft11;"); // exp(G_last - G_idx)

    // --- 5a: dV[idx, d] = exp(G_last - G_idx) * (k_idx^T dH)[d] + sum_{i>=idx} A[i, idx] * dY[i, d] ---
    // Thread (r_half, d) computes partial dot: sum_{u=0..31} smem_k[idx, r_base+u] * %fdh{u} -> %ft0
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r11, 256;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd13, %rd20;");
    let _ = writeln!(out, "    mov.f32 %ft0, {zero_hex};");
    for u4 in 0_u32..8 {
        let off = u4 * 16;
        if off == 0 {
            let _ = writeln!(
                out,
                "    ld.shared.v4.f32 {{%ft1, %ft2, %ft3, %ft4}}, [%rd20];"
            );
        } else {
            let _ = writeln!(
                out,
                "    ld.shared.v4.f32 {{%ft1, %ft2, %ft3, %ft4}}, [%rd20+{off}];"
            );
        }
        let b = u4 * 4;
        let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft1, %fdh{b}, %ft0;");
        let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft2, %fdh{}, %ft0;", b + 1);
        let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft3, %fdh{}, %ft0;", b + 2);
        let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft4, %fdh{}, %ft0;", b + 3);
    }
    // Store partial into smem_red[r_half*64 + d] -> bar.sync -> r_half==0 finishes dV[idx, d] & dG_kv[idx]!
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd26, %rd20;");
    let _ = writeln!(out, "    st.shared.f32 [%rd20], %ft0;");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p4, %r5, 0;");
    let _ = writeln!(out, "    @!%p4 bra L_BD_DV_DONE;");
    let _ = writeln!(out, "    ld.shared.f32 %ft1, [%rd20+256];"); // r_half==1 partial
    let _ = writeln!(out, "    add.f32 %ft0, %ft0, %ft1;");
    let _ = writeln!(out, "    mul.f32 %ft0, %ft0, %ft11;"); // dV_inter[idx, d]
    // dG_kv[idx] = sum_d dV_inter[idx, d] * V[idx, d] (+ to dG[last_idx], - to dG[idx] when idx < last_idx)
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r11, 256;");
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd21, %rd22;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd14, %rd21;");
    let _ = writeln!(out, "    ld.shared.f32 %ft2, [%rd21];"); // V[idx, d]
    let _ = writeln!(out, "    mul.f32 %ft2, %ft0, %ft2;");
    for mask in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft3, %ft2, {mask}, 0x1f, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %ft2, %ft2, %ft3;");
    }
    let _ = writeln!(out, "    and.b32 %r14, %r3, 31;");
    let _ = writeln!(out, "    setp.eq.u32 %p5, %r14, 0;");
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r11, %r35;"); // idx < last_idx
    let _ = writeln!(out, "    and.pred %p5, %p5, %p6;");
    let _ = writeln!(out, "    @!%p5 bra L_BD_DGKV_DONE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r35, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd19, %rd21;");
    let _ = writeln!(out, "    atom.shared.add.f32 %ft3, [%rd21], %ft2;");
    let _ = writeln!(out, "    neg.f32 %ft2, %ft2;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd19, %rd21;");
    let _ = writeln!(out, "    atom.shared.add.f32 %ft3, [%rd21], %ft2;");
    let _ = writeln!(out, "L_BD_DGKV_DONE:");
    // Add intra-chunk sum_{i=idx..chunk_len-1} A[i, idx] * dY[i, d]
    let _ = writeln!(out, "    mov.u32 %r13, %r11;");
    let _ = writeln!(out, "L_BD_DV_INTRA:");
    let _ = writeln!(out, "    setp.ge.u32 %p5, %r13, %r34;");
    let _ = writeln!(out, "    @%p5 bra L_BD_DV_ST;");
    let _ = writeln!(out, "    shl.b32 %r14, %r13, 5;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, %r11;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd16, %rd21;");
    let _ = writeln!(out, "    ld.shared.f32 %ft1, [%rd21];"); // A[i, idx]
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r13, 256;");
    let _ = writeln!(out, "    mul.wide.u32 %rd23, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd22, %rd22, %rd23;");
    let _ = writeln!(out, "    add.u64 %rd22, %rd15, %rd22;");
    let _ = writeln!(out, "    ld.shared.f32 %ft2, [%rd22];"); // dY[i, d]
    let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft1, %ft2, %ft0;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 1;");
    let _ = writeln!(out, "    bra L_BD_DV_INTRA;");
    let _ = writeln!(out, "L_BD_DV_ST:");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r12, 256;");
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd21, %rd22;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd9, %rd21;");
    let _ = writeln!(out, "    st.global.f32 [%rd21], %ft0;");
    let _ = writeln!(out, "L_BD_DV_DONE:");
    let _ = writeln!(out, "    bar.sync 0;");

    // --- 5b: dQ[idx, r] = exp(G_idx) * (H_c @ dY[idx])[r] + sum_{j<=idx} dS[idx, j] * k[j, r] ---
    // --- 5c: dK[idx, r] = exp(G_last - G_idx) * (dH @ v[idx])[r] + sum_{i>=idx} dS[i, idx] * q[i, r] ---
    // Note: H_c[r, d] & dH[r, d] are stored across `d=0..63`! So for each `u = 0..31` (row `r = r_base+u`),
    // warp-reduce over d (2 warps = 64 threads!) gives BOTH `(H_c @ dY[idx])[r]` AND `(dH @ v[idx])[r]`!
    // Load scalar dY[idx, d] -> %ft6 and V[idx, d] -> %ft7 ONCE per idx!
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r11, 256;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd15, %rd20;");
    let _ = writeln!(out, "    add.u64 %rd22, %rd14, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %ft6, [%rd21];"); // dY[idx, d]
    let _ = writeln!(out, "    ld.shared.f32 %ft7, [%rd22];"); // V[idx, d]
    // Zero smem_red[0..127]: [0..63] = dQ_inter[r], [64..127] = dK_inter[r]!
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd26, %rd20;");
    let _ = writeln!(out, "    st.shared.f32 [%rd20], {zero_hex};");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    and.b32 %r14, %r3, 31;"); // lane
    let _ = writeln!(out, "    setp.eq.u32 %p4, %r14, 0;");
    for u in 0_u32..32 {
        let _ = writeln!(out, "    mul.f32 %ft0, %fh{u}, %ft6;");
        let _ = writeln!(out, "    mul.f32 %ft1, %fdh{u}, %ft7;");
        for mask in [16_u32, 8, 4, 2, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft2, %ft0, {mask}, 0x1f, 0xffffffff;"
            );
            let _ = writeln!(out, "    add.f32 %ft0, %ft0, %ft2;");
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft3, %ft1, {mask}, 0x1f, 0xffffffff;"
            );
            let _ = writeln!(out, "    add.f32 %ft1, %ft1, %ft3;");
        }
        let _ = writeln!(out, "    @!%p4 bra L_BD_U{u};");
        let _ = writeln!(out, "    add.u32 %r15, %r6, {u};"); // r = r_base + u in 0..63
        let _ = writeln!(out, "    mul.wide.u32 %rd20, %r15, 4;");
        let _ = writeln!(out, "    add.u64 %rd21, %rd26, %rd20;");
        let _ = writeln!(out, "    atom.shared.add.f32 %ft2, [%rd21], %ft0;");
        let _ = writeln!(out, "    atom.shared.add.f32 %ft3, [%rd21+256], %ft1;");
        let _ = writeln!(out, "L_BD_U{u}:");
    }
    let _ = writeln!(out, "    bar.sync 0;");

    // Now r_half==0 (threads 0..63, r = %r4) finishes dQ[idx, r] & dG_y[idx],
    // AND r_half==1 (threads 64..127, r = %r4) finishes dK[idx, r] IN PARALLEL!!
    let _ = writeln!(out, "    setp.eq.u32 %p4, %r5, 0;");
    let _ = writeln!(out, "    @!%p4 bra L_BD_DK_PATH;");
    // --- dQ[idx, r] path (r_half == 0) ---
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd26, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %ft0, [%rd20];");
    let _ = writeln!(out, "    mul.f32 %ft0, %ft0, %ft10;"); // dQ_inter[idx, r]
    // dG_y[idx] += <dQ_inter[idx], q[idx]>
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r11, 256;");
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd21, %rd22;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd12, %rd21;");
    let _ = writeln!(out, "    ld.shared.f32 %ft1, [%rd21];"); // q[idx, r]
    let _ = writeln!(out, "    mul.f32 %ft1, %ft0, %ft1;");
    for mask in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft2, %ft1, {mask}, 0x1f, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %ft1, %ft1, %ft2;");
    }
    let _ = writeln!(out, "    @!%p4 bra L_BD_DGY_SKIP;");
    let _ = writeln!(out, "    and.b32 %r14, %r3, 31;");
    let _ = writeln!(out, "    setp.eq.u32 %p5, %r14, 0;");
    let _ = writeln!(out, "    @!%p5 bra L_BD_DGY_SKIP;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd19, %rd21;");
    let _ = writeln!(out, "    atom.shared.add.f32 %ft2, [%rd21], %ft1;");
    let _ = writeln!(out, "L_BD_DGY_SKIP:");
    // Add intra-chunk sum_{j=0..idx} dS[idx, j] * k[j, r]
    let _ = writeln!(out, "    mov.u32 %r13, 0;");
    let _ = writeln!(out, "L_BD_DQ_INTRA:");
    let _ = writeln!(out, "    setp.gt.u32 %p5, %r13, %r11;");
    let _ = writeln!(out, "    @%p5 bra L_BD_DQ_ST;");
    let _ = writeln!(out, "    shl.b32 %r14, %r11, 5;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, %r13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd17, %rd21;");
    let _ = writeln!(out, "    ld.shared.f32 %ft1, [%rd21];"); // dS[idx, j]
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r13, 256;");
    let _ = writeln!(out, "    mul.wide.u32 %rd23, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd22, %rd22, %rd23;");
    let _ = writeln!(out, "    add.u64 %rd22, %rd13, %rd22;");
    let _ = writeln!(out, "    ld.shared.f32 %ft2, [%rd22];"); // k[j, r]
    let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft1, %ft2, %ft0;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 1;");
    let _ = writeln!(out, "    bra L_BD_DQ_INTRA;");
    let _ = writeln!(out, "L_BD_DQ_ST:");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r12, 256;");
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd21, %rd22;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd7, %rd21;");
    let _ = writeln!(out, "    st.global.f32 [%rd21], %ft0;");
    let _ = writeln!(out, "    bra L_BD_DQK_DONE;");

    // --- dK[idx, r] path (r_half == 1) ---
    let _ = writeln!(out, "L_BD_DK_PATH:");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd26, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %ft0, [%rd20+256];");
    let _ = writeln!(out, "    mul.f32 %ft0, %ft0, %ft11;"); // dK_inter[idx, r]
    let _ = writeln!(out, "    mov.u32 %r13, %r11;");
    let _ = writeln!(out, "L_BD_DK_INTRA:");
    let _ = writeln!(out, "    setp.ge.u32 %p5, %r13, %r34;");
    let _ = writeln!(out, "    @%p5 bra L_BD_DK_ST;");
    let _ = writeln!(out, "    shl.b32 %r14, %r13, 5;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, %r11;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd17, %rd21;");
    let _ = writeln!(out, "    ld.shared.f32 %ft1, [%rd21];"); // dS[i, idx]
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r13, 256;");
    let _ = writeln!(out, "    mul.wide.u32 %rd23, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd22, %rd22, %rd23;");
    let _ = writeln!(out, "    add.u64 %rd22, %rd12, %rd22;");
    let _ = writeln!(out, "    ld.shared.f32 %ft2, [%rd22];"); // q[i, r]
    let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft1, %ft2, %ft0;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, 1;");
    let _ = writeln!(out, "    bra L_BD_DK_INTRA;");
    let _ = writeln!(out, "L_BD_DK_ST:");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r12, 256;");
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd21, %rd22;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd8, %rd21;");
    let _ = writeln!(out, "    st.global.f32 [%rd21], %ft0;");
    let _ = writeln!(out, "L_BD_DQK_DONE:");
    let _ = writeln!(out, "    bar.sync 0;");

    let _ = writeln!(out, "    add.u32 %r11, %r11, 1;");
    let _ = writeln!(out, "    bra L_BD_T;");
    let _ = writeln!(out, "L_BD_T_DONE:");

    // 6. Suffix-sum smem_dG[0..chunk_len-1] in warp 0 (reverse scan via shfl.sync.down.b32) & divide by g!
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r3, 32;");
    let _ = writeln!(out, "    @!%p3 bra L_BD_SFX_DONE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd19, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %ft0, [%rd21];"); // dL/dG_r (0 for r >= chunk_len)
    for delta in [1_u32, 2, 4, 8, 16] {
        let _ = writeln!(
            out,
            "    shfl.sync.down.b32 %ft1, %ft0, {delta}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.u32 %r14, %r3, {delta};");
        let _ = writeln!(out, "    setp.lt.u32 %p4, %r14, 32;");
        let _ = writeln!(out, "    @%p4 add.f32 %ft0, %ft0, %ft1;");
    }
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r3, %r34;");
    let _ = writeln!(out, "    @!%p4 bra L_BD_SFX_DONE;");
    let _ = writeln!(out, "    add.u64 %rd22, %rd25, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %ft1, [%rd22];"); // raw g_r
    let _ = writeln!(out, "    div.rn.f32 %ft0, %ft0, %ft1;"); // dL/dg_r = suffix_sum / g_r!
    let _ = writeln!(out, "    add.u32 %r14, %r8, %r3;"); // global t
    let _ = writeln!(out, "    mul.wide.u32 %rd23, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd23, %rd10, %rd23;");
    let _ = writeln!(out, "    st.global.f32 [%rd23], %ft0;");
    let _ = writeln!(out, "L_BD_SFX_DONE:");

    // 7. Propagate dH_c = exp(G_last) * dH_{c+1} + sum_{i=0..chunk_len-1} (exp(G_i) * q_i) * dY_i^T!
    for u in 0..32 {
        let _ = writeln!(out, "    mul.f32 %fdh{u}, %fdh{u}, %ft13;");
    }
    let _ = writeln!(out, "    mov.u32 %r11, 0;");
    let _ = writeln!(out, "L_BD_DH_UPD:");
    let _ = writeln!(out, "    setp.ge.u32 %p3, %r11, %r34;");
    let _ = writeln!(out, "    @%p3 bra L_BD_DH_DONE;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd18, %rd20;");
    let _ = writeln!(out, "    ld.shared.f32 %ft0, [%rd20];");
    let _ = writeln!(out, "    mul.f32 %ft0, %ft0, {log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %ft0, %ft0;"); // exp(G_i)
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r11, 256;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd20, %rd21;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd15, %rd21;");
    let _ = writeln!(out, "    ld.shared.f32 %ft5, [%rd21];"); // dY[i, d]
    let _ = writeln!(out, "    mul.f32 %ft5, %ft5, %ft0;"); // exp(G_i) * dY[i, d]
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd22;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd12, %rd20;"); // &smem_q[i, r_base]
    for u4 in 0_u32..8 {
        let off = u4 * 16;
        if off == 0 {
            let _ = writeln!(
                out,
                "    ld.shared.v4.f32 {{%ft1, %ft2, %ft3, %ft4}}, [%rd20];"
            );
        } else {
            let _ = writeln!(
                out,
                "    ld.shared.v4.f32 {{%ft1, %ft2, %ft3, %ft4}}, [%rd20+{off}];"
            );
        }
        let b = u4 * 4;
        let _ = writeln!(out, "    fma.rn.f32 %fdh{b}, %ft1, %ft5, %fdh{b};");
        let _ = writeln!(
            out,
            "    fma.rn.f32 %fdh{}, %ft2, %ft5, %fdh{};",
            b + 1,
            b + 1
        );
        let _ = writeln!(
            out,
            "    fma.rn.f32 %fdh{}, %ft3, %ft5, %fdh{};",
            b + 2,
            b + 2
        );
        let _ = writeln!(
            out,
            "    fma.rn.f32 %fdh{}, %ft4, %ft5, %fdh{};",
            b + 3,
            b + 3
        );
    }
    let _ = writeln!(out, "    add.u32 %r11, %r11, 1;");
    let _ = writeln!(out, "    bra L_BD_DH_UPD;");
    let _ = writeln!(out, "L_BD_DH_DONE:");

    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r7, 0;");
    let _ = writeln!(out, "    @%p3 bra L_BD_DONE;");
    let _ = writeln!(out, "    sub.u32 %r7, %r7, 1;");
    let _ = writeln!(out, "    bra L_BD_LOOP;");
    let _ = writeln!(out);

    // Store dH0 if p_dh0 != 0
    let _ = writeln!(out, "L_BD_DONE:");
    let _ = writeln!(out, "    @!%p1 bra L_BD_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r6, 256;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd21;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd11, %rd20;");
    for u in 0_u32..32 {
        let off = u * 256;
        if off == 0 {
            let _ = writeln!(out, "    st.global.f32 [%rd20], %fdh{u};");
        } else {
            let _ = writeln!(out, "    st.global.f32 [%rd20+{off}], %fdh{u};");
        }
    }
    let _ = writeln!(out, "L_BD_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
