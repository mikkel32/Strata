//! Milestone 46 — Vectorized `h2` (64-ch/pass, 128B full-cache-line) & `h4` (4-halfs/lane `v2.b32`,
//! 256B/warp, HW-split) ConvNeXt-V2 Super-Block PTX Kernels.
//!
//! Eliminates scalar 2-byte `b16` half-cache-line loads, runtime `@is_half` loop branches, and FP32
//! `d_dw` HBM round-trips on ALL standard ConvNeXt-V2 half/bf16 stages (`C=64, 128, 256, 512, 1024`,
//! `C4=256, 512, 1024, 2048, 4096`), targeting `< 14.5 ms` Stage-1 on RTX 2070 SUPER (`>= 4.3x` vs
//! PyTorch 2.6 AMP) and `>= 1.8x-2.5x` vs Linux `torch.compile(max-autotune)` on NVIDIA L4 (`sm_89`).

use std::fmt::Write;

use crate::emit_convnext::emit_tanh_gelu_inline;
use crate::emit_gemm::ptx_f32_hex;
use crate::target::PtxTarget;

/// Emit all M46 vectorized half/bf16 ConvNeXt-V2 super-block kernels.
pub(crate) fn emit_convnext_vec_kernels(target: PtxTarget, out: &mut String) {
    emit_gelu_grn_stats_h4(target, out);
    out.push('\n');
    emit_grn_sqrt_inv_mean(out);
    out.push('\n');
    emit_gelu_grn_apply_h4(target, out);
    out.push('\n');
    emit_gelu_grn_bwd_stats_h4(target, out);
    out.push('\n');
    emit_grn_bwd_coeff_dg(out);
    out.push('\n');
    emit_gelu_grn_bwd_dx_h4(target, out);
    out.push('\n');
    emit_dwconv7_ln_fwd_h2(target, out);
    out.push('\n');
    emit_dwconv7_ln_bwd_prep_h2(target, out);
    out.push('\n');
    emit_dwconv7_bwd_dx_h2(target, out);
    out.push('\n');
    emit_dwconv7_bwd_dw_h2(target, out);
}

/// Unpack a `.b32` holding 2 half/bf16 values into two `.f32` registers `(lo, hi)`.
fn emit_unpack_h2(target: PtxTarget, src_b32: &str, dst_lo: &str, dst_hi: &str, out: &mut String) {
    let _ = writeln!(out, "    mov.b32 {{%rh0, %rh1}}, {src_b32};");
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cvt.f32.bf16 {dst_lo}, %rh0;");
        let _ = writeln!(out, "    cvt.f32.bf16 {dst_hi}, %rh1;");
    } else {
        let _ = writeln!(out, "    cvt.f32.f16 {dst_lo}, %rh0;");
        let _ = writeln!(out, "    cvt.f32.f16 {dst_hi}, %rh1;");
    }
}

/// Pack two `.f32` registers `(lo, hi)` into a `.b32` holding 2 half/bf16 values.
fn emit_pack_h2(target: PtxTarget, dst_b32: &str, src_lo: &str, src_hi: &str, out: &mut String) {
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cvt.rn.bf16x2.f32 {dst_b32}, {src_hi}, {src_lo};");
    } else {
        let _ = writeln!(out, "    cvt.rn.f16.f32 %rh0, {src_lo};");
        let _ = writeln!(out, "    cvt.rn.f16.f32 %rh1, {src_hi};");
        let _ = writeln!(out, "    mov.b32 {dst_b32}, {{%rh0, %rh1}};");
    }
}

struct SmemWLoad<'a> {
    tid: &'a str,
    c0: &'a str,
    w_ptr: &'a str,
    smem_w_ptr: &'a str,
    u_tmps: [&'a str; 4],
    rd_tmp: &'a str,
    f_tmp: &'a str,
    p_tmp: &'a str,
    flip: bool,
    lbl: &'a str,
}

/// Cooperative loader for `49 x 64` FP32 depthwise weights (`w[c0..c0+64, 0..49]` -> `smem_w[tap*64 + c_loc]`).
fn emit_load_smem_w_49x64(cfg: SmemWLoad<'_>, out: &mut String) {
    let SmemWLoad {
        tid,
        c0,
        w_ptr,
        smem_w_ptr,
        u_tmps: [r_idx, r_cloc, r_tap, r_tmp],
        rd_tmp,
        f_tmp,
        p_tmp,
        flip,
        lbl,
    } = cfg;
    // 49 * 64 = 3136 elements across 256 threads (~12.25 iters/thread).
    // Exact magic reciprocal for `/ 49` on 0..3136: M = ceil(2^32 / 49) = 87652394.
    let _ = writeln!(out, "    mov.u32 {r_idx}, {tid};");
    let _ = writeln!(out, "{lbl}_WL:");
    let _ = writeln!(out, "    setp.lt.u32 {p_tmp}, {r_idx}, 3136;");
    let _ = writeln!(out, "    @!{p_tmp} bra {lbl}_WLD;");
    let _ = writeln!(out, "    mul.hi.u32 {r_cloc}, {r_idx}, 87652394;");
    let _ = writeln!(out, "    mul.lo.u32 {r_tmp}, {r_cloc}, 49;");
    let _ = writeln!(out, "    sub.u32 {r_tap}, {r_idx}, {r_tmp};");
    let _ = writeln!(out, "    add.u32 {r_tmp}, {c0}, {r_cloc};");
    let _ = writeln!(out, "    mad.lo.u32 {r_tmp}, {r_tmp}, 49, {r_tap};");
    let _ = writeln!(out, "    mul.wide.u32 {rd_tmp}, {r_tmp}, 4;");
    let _ = writeln!(out, "    add.u64 {rd_tmp}, {w_ptr}, {rd_tmp};");
    let _ = writeln!(out, "    ld.global.f32 {f_tmp}, [{rd_tmp}];");
    if flip {
        let _ = writeln!(out, "    sub.u32 {r_tap}, 48, {r_tap};");
    }
    let _ = writeln!(out, "    shl.b32 {r_tmp}, {r_tap}, 6;");
    let _ = writeln!(out, "    add.u32 {r_tmp}, {r_tmp}, {r_cloc};");
    let _ = writeln!(out, "    mul.wide.u32 {rd_tmp}, {r_tmp}, 4;");
    let _ = writeln!(out, "    add.u64 {rd_tmp}, {smem_w_ptr}, {rd_tmp};");
    let _ = writeln!(out, "    st.shared.f32 [{rd_tmp}], {f_tmp};");
    let _ = writeln!(out, "    add.u32 {r_idx}, {r_idx}, 256;");
    let _ = writeln!(out, "    bra {lbl}_WL;");
    let _ = writeln!(out, "{lbl}_WLD:");
}

/// M46 Vectorized `v2.b32` (4 halfs/lane = 256B/warp) HW-Split GELU+GRN Spatial L2^2 Reduction.
///
/// Requires `C4 % 128 == 0` and half/bf16 input. `gx_sq_out` must be zeroed prior to launch.
/// Grid: `(C4 / 128, N, hw_splits)`, Block: `(32, 8, 1)`.
fn emit_gelu_grn_stats_h4(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M46 Vectorized v2.b32 HW-Split GELU+GRN Spatial SqSum (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_convnext_gelu_grn_stats_h4(");
    let _ = writeln!(out, "    .param .u64 p_x_pre,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_gx_sq_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_hw,");
    let _ = writeln!(out, "    .param .u32 p_c4,");
    let _ = writeln!(out, "    .param .u32 p_hw_chunk");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .b32 %rb<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<8>;");
    let _ = writeln!(out, "    .reg .f32 %fb<4>;");
    let _ = writeln!(out, "    .reg .f32 %fsq<4>;");
    let _ = writeln!(out, "    .reg .f32 %fx<4>;");
    let _ = writeln!(out, "    .reg .f32 %ft<6>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_s[4096];"); // 8 warps * 32 lanes * 4 f32

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x_pre];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_gx_sq_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_hw];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_c4];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_hw_chunk];");
    let _ = writeln!(out, "    setp.ne.u64 %p0, %rd1, 0;");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;"); // c_blk (128 ch/blk)
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;"); // n
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.z;"); // hw_split_id
    let _ = writeln!(out, "    mov.u32 %r7, %tid.x;"); // lane 0..31
    let _ = writeln!(out, "    mov.u32 %r8, %tid.y;"); // warp 0..7
    let _ = writeln!(out, "    shl.b32 %r9, %r4, 7;"); // c_blk * 128
    let _ = writeln!(out, "    shl.b32 %r10, %r7, 2;"); // lane * 4
    let _ = writeln!(out, "    add.u32 %r9, %r9, %r10;"); // c0 = c_blk*128 + lane*4

    for j in 0_u32..4 {
        let _ = writeln!(out, "    mov.f32 %fb{j}, {zero};");
        let _ = writeln!(out, "    mov.f32 %fsq{j}, {zero};");
    }
    let _ = writeln!(out, "    @!%p0 bra L_GHS4_NOB;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd1, %rd3;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%rd3];"
    );
    let _ = writeln!(out, "L_GHS4_NOB:");

    let _ = writeln!(out, "    mul.lo.u32 %r11, %r6, %r3;"); // p_start = split * hw_chunk
    let _ = writeln!(out, "    add.u32 %r12, %r11, %r3;");
    let _ = writeln!(out, "    min.u32 %r12, %r12, %r1;"); // p_end
    let _ = writeln!(out, "    add.u32 %r13, %r11, %r8;"); // p = p_start + warp
    let _ = writeln!(out, "    mul.lo.u32 %r14, %r5, %r1;"); // n * HW

    let _ = writeln!(out, "L_GHS4_LOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r13, %r12;");
    let _ = writeln!(out, "    @!%p1 bra L_GHS4_RED;");
    let _ = writeln!(out, "    add.u32 %r15, %r14, %r13;");
    let _ = writeln!(out, "    mad.lo.u32 %r15, %r15, %r2, %r9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r15, 2;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd3;");
    let _ = writeln!(out, "    ld.global.v2.b32 {{%rb0, %rb1}}, [%rd3];");
    emit_unpack_h2(target, "%rb0", "%fx0", "%fx1", out);
    emit_unpack_h2(target, "%rb1", "%fx2", "%fx3", out);
    for j in 0_u32..4 {
        let _ = writeln!(out, "    add.f32 %fx{j}, %fx{j}, %fb{j};");
        emit_tanh_gelu_inline(
            &format!("%fx{j}"),
            "%ft0",
            None,
            ["%ft1", "%ft2", "%ft3", "%ft4"],
            out,
        );
        let _ = writeln!(out, "    fma.rn.f32 %fsq{j}, %ft0, %ft0, %fsq{j};");
    }
    let _ = writeln!(out, "    add.u32 %r13, %r13, 8;");
    let _ = writeln!(out, "    bra L_GHS4_LOOP;");

    // Reduce 8 warps in SRAM -> 4x fire-and-forget red.global.add.f32 into gx_sq[n, c0..c0+3]
    let _ = writeln!(out, "L_GHS4_RED:");
    let _ = writeln!(out, "    mov.u64 %rd4, smem_s;");
    let _ = writeln!(out, "    shl.b32 %r11, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, %r7;"); // warp*32 + lane
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r11, 16;"); // * 4 f32
    let _ = writeln!(out, "    add.u64 %rd5, %rd4, %rd5;");
    let _ = writeln!(
        out,
        "    st.shared.v4.f32 [%rd5], {{%fsq0, %fsq1, %fsq2, %fsq3}};"
    );
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r8, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_GHS4_EXIT;");
    for w in 1_u32..8 {
        let off = w * 512; // 32 lanes * 16 B
        let _ = writeln!(
            out,
            "    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd5+{off}];"
        );
        for j in 0_u32..4 {
            let _ = writeln!(out, "    add.f32 %fsq{j}, %fsq{j}, %fx{j};");
        }
    }
    let _ = writeln!(out, "    mad.lo.u32 %r15, %r5, %r2, %r9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r15, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd2, %rd6;");
    for j in 0_u32..4 {
        let off = j * 4;
        let _ = writeln!(out, "    red.global.add.f32 [%rd6+{off}], %fsq{j};");
    }
    let _ = writeln!(out, "L_GHS4_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Single-launch `gx[n,c] = sqrt(gx_sq[n,c] + eps)` + `inv_mean[n] = 1/(mean_c(gx) + eps)`.
/// Grid: `(N, 1, 1)`, Block: `(256, 1, 1)`.
fn emit_grn_sqrt_inv_mean(out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_rt_convnext_grn_sqrt_inv_mean(");
    let _ = writeln!(out, "    .param .u64 p_gx_inout,");
    let _ = writeln!(out, "    .param .u64 p_inv_mean_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_c4,");
    let _ = writeln!(out, "    .param .f32 p_eps");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<9>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    .reg .f32 %f<5>;");
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_r[32];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_gx_inout];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_inv_mean_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_c4];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_eps];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_GSIM_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;");
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;");
    let _ = writeln!(out, "    mul.lo.u32 %r6, %r2, %r1;");
    let _ = writeln!(out, "    mov.f32 %f1, {zero};");
    let _ = writeln!(out, "    mov.u32 %r7, %r3;");
    let _ = writeln!(out, "L_GSIM_L:");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r7, %r1;");
    let _ = writeln!(out, "    @!%p1 bra L_GSIM_R;");
    let _ = writeln!(out, "    add.u32 %r8, %r6, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd2, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd2];");
    let _ = writeln!(out, "    add.f32 %f2, %f2, %f0;");
    let _ = writeln!(out, "    sqrt.rn.f32 %f2, %f2;");
    let _ = writeln!(out, "    st.global.f32 [%rd2], %f2;");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 256;");
    let _ = writeln!(out, "    bra L_GSIM_L;");
    let _ = writeln!(out, "L_GSIM_R:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2, %f1, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    }
    let _ = writeln!(out, "    mov.u64 %rd3, smem_r;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r5, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_GSIM_S;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd3, %rd4;");
    let _ = writeln!(out, "    st.shared.f32 [%rd4], %f1;");
    let _ = writeln!(out, "L_GSIM_S:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r3, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_GSIM_EXIT;");
    let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd3];");
    for w in 1_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd3+{}];", w * 4);
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    }
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f3, %r1;");
    let _ = writeln!(out, "    div.rn.f32 %f1, %f1, %f3;");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f0;");
    let _ = writeln!(out, "    rcp.rn.f32 %f1, %f1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd4;");
    let _ = writeln!(out, "    st.global.f32 [%rd4], %f1;");
    let _ = writeln!(out, "L_GSIM_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M46 Vectorized `v2.b32` (4 halfs/lane = 256B/warp) Bias + Tanh-GELU + GRN Apply Forward.
///
/// Grid: `(C4 / 128, ceil(HW / 256), N)`, Block: `(32, 8, 1)`.
fn emit_gelu_grn_apply_h4(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let one = ptx_f32_hex(1.0);
    let _ = writeln!(
        out,
        "// Strata M46 Vectorized v2.b32 Bias + Tanh-GELU + GRN Apply (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_convnext_gelu_grn_apply_h4(");
    let _ = writeln!(out, "    .param .u64 p_x_pre,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_gx,");
    let _ = writeln!(out, "    .param .u64 p_inv_mean,");
    let _ = writeln!(out, "    .param .u64 p_gamma,");
    let _ = writeln!(out, "    .param .u64 p_beta,");
    let _ = writeln!(out, "    .param .u64 p_y_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_hw,");
    let _ = writeln!(out, "    .param .u32 p_c4");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .b32 %rb<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %fb<4>;");
    let _ = writeln!(out, "    .reg .f32 %fsc<4>;");
    let _ = writeln!(out, "    .reg .f32 %fbt<4>;");
    let _ = writeln!(out, "    .reg .f32 %fx<4>;");
    let _ = writeln!(out, "    .reg .f32 %ft<6>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x_pre];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_gx];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_inv_mean];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_gamma];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_beta];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_y_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_hw];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_c4];");
    let _ = writeln!(out, "    setp.ne.u64 %p0, %rd1, 0;");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;");
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.z;");
    let _ = writeln!(out, "    mov.u32 %r7, %tid.x;");
    let _ = writeln!(out, "    mov.u32 %r8, %tid.y;");
    let _ = writeln!(out, "    shl.b32 %r9, %r4, 7;");
    let _ = writeln!(out, "    shl.b32 %r10, %r7, 2;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, %r10;"); // c0

    for j in 0_u32..4 {
        let _ = writeln!(out, "    mov.f32 %fb{j}, {zero};");
    }
    let _ = writeln!(out, "    @!%p0 bra L_GHA4_NOB;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd7;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%rd7];"
    );
    let _ = writeln!(out, "L_GHA4_NOB:");

    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %ft5, [%rd7];"); // inv_mean[n]
    let _ = writeln!(out, "    mad.lo.u32 %r11, %r6, %r2, %r9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd7;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd7];"
    ); // gx
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd4, %rd7;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd5, %rd7;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fsc0, %fsc1, %fsc2, %fsc3}}, [%rd8];"
    ); // gamma
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fbt0, %fbt1, %fbt2, %fbt3}}, [%rd9];"
    ); // beta
    for j in 0_u32..4 {
        let _ = writeln!(out, "    mul.f32 %ft0, %fx{j}, %ft5;");
        let _ = writeln!(out, "    fma.rn.f32 %fsc{j}, %ft0, %fsc{j}, {one};");
    }

    let _ = writeln!(out, "    shl.b32 %r12, %r5, 8;");
    let _ = writeln!(out, "    add.u32 %r13, %r12, 256;");
    let _ = writeln!(out, "    min.u32 %r13, %r13, %r1;");
    let _ = writeln!(out, "    add.u32 %r12, %r12, %r8;"); // p
    let _ = writeln!(out, "    mul.lo.u32 %r14, %r6, %r1;"); // n * HW

    let _ = writeln!(out, "L_GHA4_LOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r12, %r13;");
    let _ = writeln!(out, "    @!%p1 bra L_GHA4_EXIT;");
    let _ = writeln!(out, "    add.u32 %r15, %r14, %r12;");
    let _ = writeln!(out, "    mad.lo.u32 %r15, %r15, %r2, %r9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r15, 2;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd0, %rd7;");
    let _ = writeln!(out, "    ld.global.v2.b32 {{%rb0, %rb1}}, [%rd8];");
    emit_unpack_h2(target, "%rb0", "%fx0", "%fx1", out);
    emit_unpack_h2(target, "%rb1", "%fx2", "%fx3", out);
    for j in 0_u32..4 {
        let _ = writeln!(out, "    add.f32 %fx{j}, %fx{j}, %fb{j};");
        emit_tanh_gelu_inline(
            &format!("%fx{j}"),
            "%ft0",
            None,
            ["%ft1", "%ft2", "%ft3", "%ft4"],
            out,
        );
        let _ = writeln!(out, "    fma.rn.f32 %fx{j}, %ft0, %fsc{j}, %fbt{j};");
    }
    emit_pack_h2(target, "%rb0", "%fx0", "%fx1", out);
    emit_pack_h2(target, "%rb1", "%fx2", "%fx3", out);
    let _ = writeln!(out, "    add.u64 %rd9, %rd6, %rd7;");
    let _ = writeln!(out, "    st.global.v2.b32 [%rd9], {{%rb0, %rb1}};");
    let _ = writeln!(out, "    add.u32 %r12, %r12, 8;");
    let _ = writeln!(out, "    bra L_GHA4_LOOP;");

    let _ = writeln!(out, "L_GHA4_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M46 Vectorized `v2.b32` HW-Split GRN Backward Pass 1 (`adot[n,c]` & `dbeta[c]`).
///
/// `adot_out` & `dbeta_out` must be zeroed prior to launch.
/// Grid: `(C4 / 128, N, hw_splits)`, Block: `(32, 8, 1)`.
fn emit_gelu_grn_bwd_stats_h4(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M46 Vectorized v2.b32 HW-Split GRN Bwd Stats (target={})",
        target.sm_str()
    );
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_convnext_gelu_grn_bwd_stats_h4("
    );
    let _ = writeln!(out, "    .param .u64 p_dy,");
    let _ = writeln!(out, "    .param .u64 p_x_pre,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_adot_out,");
    let _ = writeln!(out, "    .param .u64 p_dbeta_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_hw,");
    let _ = writeln!(out, "    .param .u32 p_c4,");
    let _ = writeln!(out, "    .param .u32 p_hw_chunk");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .b32 %rb<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %fb<4>;");
    let _ = writeln!(out, "    .reg .f32 %fa<4>;");
    let _ = writeln!(out, "    .reg .f32 %fdb<4>;");
    let _ = writeln!(out, "    .reg .f32 %fx<4>;");
    let _ = writeln!(out, "    .reg .f32 %fdy<4>;");
    let _ = writeln!(out, "    .reg .f32 %ft<6>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_s[8192];"); // 2 * 8 * 32 * 4 f32

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dy];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_x_pre];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_adot_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_dbeta_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_hw];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_c4];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_hw_chunk];");
    let _ = writeln!(out, "    setp.ne.u64 %p0, %rd2, 0;");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;");
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.z;");
    let _ = writeln!(out, "    mov.u32 %r7, %tid.x;");
    let _ = writeln!(out, "    mov.u32 %r8, %tid.y;");
    let _ = writeln!(out, "    shl.b32 %r9, %r4, 7;");
    let _ = writeln!(out, "    shl.b32 %r10, %r7, 2;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, %r10;"); // c0

    for j in 0_u32..4 {
        let _ = writeln!(out, "    mov.f32 %fb{j}, {zero};");
        let _ = writeln!(out, "    mov.f32 %fa{j}, {zero};");
        let _ = writeln!(out, "    mov.f32 %fdb{j}, {zero};");
    }
    let _ = writeln!(out, "    @!%p0 bra L_GBS4_NOB;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd2, %rd5;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%rd5];"
    );
    let _ = writeln!(out, "L_GBS4_NOB:");

    let _ = writeln!(out, "    mul.lo.u32 %r11, %r6, %r3;");
    let _ = writeln!(out, "    add.u32 %r12, %r11, %r3;");
    let _ = writeln!(out, "    min.u32 %r12, %r12, %r1;");
    let _ = writeln!(out, "    add.u32 %r13, %r11, %r8;");
    let _ = writeln!(out, "    mul.lo.u32 %r14, %r5, %r1;");

    let _ = writeln!(out, "L_GBS4_LOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r13, %r12;");
    let _ = writeln!(out, "    @!%p1 bra L_GBS4_RED;");
    let _ = writeln!(out, "    add.u32 %r15, %r14, %r13;");
    let _ = writeln!(out, "    mad.lo.u32 %r15, %r15, %r2, %r9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r15, 2;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd5;");
    let _ = writeln!(out, "    ld.global.v2.b32 {{%rb0, %rb1}}, [%rd6];");
    let _ = writeln!(out, "    ld.global.v2.b32 {{%rb2, %rb3}}, [%rd7];");
    emit_unpack_h2(target, "%rb0", "%fdy0", "%fdy1", out);
    emit_unpack_h2(target, "%rb1", "%fdy2", "%fdy3", out);
    emit_unpack_h2(target, "%rb2", "%fx0", "%fx1", out);
    emit_unpack_h2(target, "%rb3", "%fx2", "%fx3", out);
    for j in 0_u32..4 {
        let _ = writeln!(out, "    add.f32 %fx{j}, %fx{j}, %fb{j};");
        emit_tanh_gelu_inline(
            &format!("%fx{j}"),
            "%ft0",
            None,
            ["%ft1", "%ft2", "%ft3", "%ft4"],
            out,
        );
        let _ = writeln!(out, "    fma.rn.f32 %fa{j}, %fdy{j}, %ft0, %fa{j};");
        let _ = writeln!(out, "    add.f32 %fdb{j}, %fdb{j}, %fdy{j};");
    }
    let _ = writeln!(out, "    add.u32 %r13, %r13, 8;");
    let _ = writeln!(out, "    bra L_GBS4_LOOP;");

    let _ = writeln!(out, "L_GBS4_RED:");
    let _ = writeln!(out, "    mov.u64 %rd5, smem_s;");
    let _ = writeln!(out, "    shl.b32 %r11, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r11, 16;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd5, %rd6;");
    let _ = writeln!(
        out,
        "    st.shared.v4.f32 [%rd6], {{%fa0, %fa1, %fa2, %fa3}};"
    );
    let _ = writeln!(
        out,
        "    st.shared.v4.f32 [%rd6+4096], {{%fdb0, %fdb1, %fdb2, %fdb3}};"
    );
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r8, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_GBS4_EXIT;");
    for w in 1_u32..8 {
        let off = w * 512;
        let _ = writeln!(
            out,
            "    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd6+{off}];"
        );
        let _ = writeln!(
            out,
            "    ld.shared.v4.f32 {{%fdy0, %fdy1, %fdy2, %fdy3}}, [%rd6+{}];",
            4096 + off
        );
        for j in 0_u32..4 {
            let _ = writeln!(out, "    add.f32 %fa{j}, %fa{j}, %fx{j};");
            let _ = writeln!(out, "    add.f32 %fdb{j}, %fdb{j}, %fdy{j};");
        }
    }
    let _ = writeln!(out, "    mad.lo.u32 %r15, %r5, %r2, %r9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r15, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd4, %rd8;");
    for j in 0_u32..4 {
        let off = j * 4;
        let _ = writeln!(out, "    red.global.add.f32 [%rd7+{off}], %fa{j};");
        let _ = writeln!(out, "    red.global.add.f32 [%rd8+{off}], %fdb{j};");
    }
    let _ = writeln!(out, "L_GBS4_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// GRN Backward Pass 2 + `dgamma` accumulation (`Grid=(N, 1, 1)`, `Block=(256, 1, 1)`).
fn emit_grn_bwd_coeff_dg(out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_rt_convnext_grn_bwd_coeff_dg(");
    let _ = writeln!(out, "    .param .u64 p_adot,");
    let _ = writeln!(out, "    .param .u64 p_gx,");
    let _ = writeln!(out, "    .param .u64 p_inv_mean,");
    let _ = writeln!(out, "    .param .u64 p_gamma,");
    let _ = writeln!(out, "    .param .u64 p_coeff_out,");
    let _ = writeln!(out, "    .param .u64 p_dgamma_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_c4");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<9>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<9>;");
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_r[32];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_adot];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_gx];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_inv_mean];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_gamma];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_coeff_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd10, [p_dgamma_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_c4];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_GBCG_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;");
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;");

    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd2, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd5];"); // inv_mean[n]
    let _ = writeln!(out, "    mul.lo.u32 %r6, %r2, %r1;");
    let _ = writeln!(out, "    mov.f32 %f1, {zero};");
    let _ = writeln!(out, "    mov.u32 %r7, %r3;");
    let _ = writeln!(out, "L_GBCG_S:");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r7, %r1;");
    let _ = writeln!(out, "    @!%p1 bra L_GBCG_R;");
    let _ = writeln!(out, "    add.u32 %r8, %r6, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd5;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd3, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd6];"); // adot
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd7];"); // gx
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd9];"); // gamma
    let _ = writeln!(out, "    mul.f32 %f6, %f3, %f0;"); // nx = gx * inv_mean
    let _ = writeln!(out, "    mul.f32 %f7, %f2, %f6;"); // adot * nx -> dgamma contribution!
    let _ = writeln!(out, "    add.u64 %rd11, %rd10, %rd8;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd11], %f7;");
    let _ = writeln!(out, "    mul.f32 %f2, %f2, %f4;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f2, %f6, %f1;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 256;");
    let _ = writeln!(out, "    bra L_GBCG_S;");

    let _ = writeln!(out, "L_GBCG_R:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2, %f1, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    }
    let _ = writeln!(out, "    mov.u64 %rd9, smem_r;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r5, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_GBCG_B1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd9, %rd5;");
    let _ = writeln!(out, "    st.shared.f32 [%rd5], %f1;");
    let _ = writeln!(out, "L_GBCG_B1:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd9];");
    for w in 1_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd9+{}];", w * 4);
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    }
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f5, %r1;");
    let _ = writeln!(out, "    div.rn.f32 %f1, %f1, %f5;");
    let _ = writeln!(out, "    mov.u32 %r7, %r3;");
    let _ = writeln!(out, "L_GBCG_W:");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r7, %r1;");
    let _ = writeln!(out, "    @!%p1 bra L_GBCG_EXIT;");
    let _ = writeln!(out, "    add.u32 %r8, %r6, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd5;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd6];");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd7];");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd8];");
    let _ = writeln!(out, "    mul.f32 %f2, %f2, %f4;");
    let _ = writeln!(out, "    sub.f32 %f2, %f2, %f1;");
    let _ = writeln!(out, "    mul.f32 %f2, %f2, %f0;");
    let _ = writeln!(out, "    div.rn.f32 %f2, %f2, %f3;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd4, %rd5;");
    let _ = writeln!(out, "    st.global.f32 [%rd6], %f2;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 256;");
    let _ = writeln!(out, "    bra L_GBCG_W;");
    let _ = writeln!(out, "L_GBCG_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M46 Vectorized `v2.b32` (4 halfs/lane) GRN + GELU Bwd Pass 3 (`dx_pre`, `dbias1`, `y_recomp`).
///
/// Grid: `(C4 / 128, ceil(HW / 256), N)`, Block: `(32, 8, 1)`.
fn emit_gelu_grn_bwd_dx_h4(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let one = ptx_f32_hex(1.0);
    let _ = writeln!(
        out,
        "// Strata M46 Vectorized v2.b32 GRN+GELU Bwd dx + dbias + y_recomp (target={})",
        target.sm_str()
    );
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_convnext_gelu_grn_bwd_dx_h4("
    );
    let _ = writeln!(out, "    .param .u64 p_dy,");
    let _ = writeln!(out, "    .param .u64 p_x_pre,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_gx,");
    let _ = writeln!(out, "    .param .u64 p_inv_mean,");
    let _ = writeln!(out, "    .param .u64 p_gamma,");
    let _ = writeln!(out, "    .param .u64 p_beta,");
    let _ = writeln!(out, "    .param .u64 p_dx_coeff,");
    let _ = writeln!(out, "    .param .u64 p_dx_out,");
    let _ = writeln!(out, "    .param .u64 p_dbias_out,");
    let _ = writeln!(out, "    .param .u64 p_y_recomp_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_hw,");
    let _ = writeln!(out, "    .param .u32 p_c4");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .b32 %rb<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<15>;");
    let _ = writeln!(out, "    .reg .f32 %fb<4>;");
    let _ = writeln!(out, "    .reg .f32 %fsc<4>;");
    let _ = writeln!(out, "    .reg .f32 %fbt<4>;");
    let _ = writeln!(out, "    .reg .f32 %fc<4>;");
    let _ = writeln!(out, "    .reg .f32 %fdb<4>;");
    let _ = writeln!(out, "    .reg .f32 %fx<4>;");
    let _ = writeln!(out, "    .reg .f32 %fdy<4>;");
    let _ = writeln!(out, "    .reg .f32 %fyr<4>;");
    let _ = writeln!(out, "    .reg .f32 %ft<8>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_db[4096];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dy];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_x_pre];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_gx];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_inv_mean];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_gamma];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_beta];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_dx_coeff];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_dx_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd9, [p_dbias_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd10, [p_y_recomp_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_hw];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_c4];");
    let _ = writeln!(out, "    setp.ne.u64 %p0, %rd2, 0;");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd9, 0;");
    let _ = writeln!(out, "    setp.ne.u64 %p2, %rd10, 0;");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;");
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.z;");
    let _ = writeln!(out, "    mov.u32 %r7, %tid.x;");
    let _ = writeln!(out, "    mov.u32 %r8, %tid.y;");
    let _ = writeln!(out, "    shl.b32 %r9, %r4, 7;");
    let _ = writeln!(out, "    shl.b32 %r10, %r7, 2;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, %r10;"); // c0

    for j in 0_u32..4 {
        let _ = writeln!(out, "    mov.f32 %fb{j}, {zero};");
        let _ = writeln!(out, "    mov.f32 %fdb{j}, {zero};");
    }
    let _ = writeln!(out, "    @!%p0 bra L_GBDX4_NOB;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd2, %rd11;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%rd11];"
    );
    let _ = writeln!(out, "L_GBDX4_NOB:");

    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd4, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %ft7, [%rd11];"); // inv_mean
    let _ = writeln!(out, "    mad.lo.u32 %r11, %r6, %r2, %r9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd3, %rd11;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd7, %rd11;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd12];"
    ); // gx
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fc0, %fc1, %fc2, %fc3}}, [%rd13];"
    ); // dx_coeff
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd5, %rd11;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd6, %rd11;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fsc0, %fsc1, %fsc2, %fsc3}}, [%rd12];"
    ); // gamma
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%fbt0, %fbt1, %fbt2, %fbt3}}, [%rd13];"
    ); // beta
    for j in 0_u32..4 {
        let _ = writeln!(out, "    mul.f32 %ft0, %fx{j}, %ft7;");
        let _ = writeln!(out, "    fma.rn.f32 %fsc{j}, %ft0, %fsc{j}, {one};");
    }

    let _ = writeln!(out, "    shl.b32 %r12, %r5, 8;");
    let _ = writeln!(out, "    add.u32 %r13, %r12, 256;");
    let _ = writeln!(out, "    min.u32 %r13, %r13, %r1;");
    let _ = writeln!(out, "    add.u32 %r12, %r12, %r8;");
    let _ = writeln!(out, "    mul.lo.u32 %r14, %r6, %r1;");

    let _ = writeln!(out, "L_GBDX4_LOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r12, %r13;");
    let _ = writeln!(out, "    @!%p3 bra L_GBDX4_DB;");
    let _ = writeln!(out, "    add.u32 %r15, %r14, %r12;");
    let _ = writeln!(out, "    mad.lo.u32 %r15, %r15, %r2, %r9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r15, 2;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd0, %rd11;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd1, %rd11;");
    let _ = writeln!(out, "    ld.global.v2.b32 {{%rb0, %rb1}}, [%rd12];");
    let _ = writeln!(out, "    ld.global.v2.b32 {{%rb2, %rb3}}, [%rd13];");
    emit_unpack_h2(target, "%rb0", "%fdy0", "%fdy1", out);
    emit_unpack_h2(target, "%rb1", "%fdy2", "%fdy3", out);
    emit_unpack_h2(target, "%rb2", "%fx0", "%fx1", out);
    emit_unpack_h2(target, "%rb3", "%fx2", "%fx3", out);
    for j in 0_u32..4 {
        let _ = writeln!(out, "    add.f32 %fx{j}, %fx{j}, %fb{j};");
        emit_tanh_gelu_inline(
            &format!("%fx{j}"),
            "%ft0",
            Some("%ft1"),
            ["%ft2", "%ft3", "%ft4", "%ft5"],
            out,
        );
        let _ = writeln!(out, "    fma.rn.f32 %fyr{j}, %ft0, %fsc{j}, %fbt{j};");
        let _ = writeln!(out, "    mul.f32 %ft2, %fdy{j}, %fsc{j};");
        let _ = writeln!(out, "    fma.rn.f32 %ft2, %ft0, %fc{j}, %ft2;");
        let _ = writeln!(out, "    mul.f32 %fx{j}, %ft2, %ft1;");
        let _ = writeln!(out, "    add.f32 %fdb{j}, %fdb{j}, %fx{j};");
    }
    let _ = writeln!(out, "    @!%p2 bra L_GBDX4_NOYR;");
    emit_pack_h2(target, "%rb0", "%fyr0", "%fyr1", out);
    emit_pack_h2(target, "%rb1", "%fyr2", "%fyr3", out);
    let _ = writeln!(out, "    add.u64 %rd12, %rd10, %rd11;");
    let _ = writeln!(out, "    st.global.v2.b32 [%rd12], {{%rb0, %rb1}};");
    let _ = writeln!(out, "L_GBDX4_NOYR:");
    emit_pack_h2(target, "%rb2", "%fx0", "%fx1", out);
    emit_pack_h2(target, "%rb3", "%fx2", "%fx3", out);
    let _ = writeln!(out, "    add.u64 %rd13, %rd8, %rd11;");
    let _ = writeln!(out, "    st.global.v2.b32 [%rd13], {{%rb2, %rb3}};");
    let _ = writeln!(out, "    add.u32 %r12, %r12, 8;");
    let _ = writeln!(out, "    bra L_GBDX4_LOOP;");

    let _ = writeln!(out, "L_GBDX4_DB:");
    let _ = writeln!(out, "    @!%p1 bra L_GBDX4_EXIT;");
    let _ = writeln!(out, "    mov.u64 %rd14, smem_db;");
    let _ = writeln!(out, "    shl.b32 %r11, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r11, 16;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd14, %rd11;");
    let _ = writeln!(
        out,
        "    st.shared.v4.f32 [%rd12], {{%fdb0, %fdb1, %fdb2, %fdb3}};"
    );
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r8, 0;");
    let _ = writeln!(out, "    @!%p3 bra L_GBDX4_EXIT;");
    for w in 1_u32..8 {
        let off = w * 512;
        let _ = writeln!(
            out,
            "    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd12+{off}];"
        );
        for j in 0_u32..4 {
            let _ = writeln!(out, "    add.f32 %fdb{j}, %fdb{j}, %fx{j};");
        }
    }
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd9, %rd11;");
    for j in 0_u32..4 {
        let off = j * 4;
        let _ = writeln!(out, "    red.global.add.f32 [%rd11+{off}], %fdb{j};");
    }
    let _ = writeln!(out, "L_GBDX4_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M46 Vectorized 64-Channel/Pass (`b32` = 2 halfs/lane = 128B full cache line!) Halo-Tiled
/// `4x8` `7x7` DWConv + Exact 2-Pass LayerNorm Forward for `is_half && (C == 64 || C == 128)`.
///
/// Grid: `(ceil(W / 8), ceil(H / 4), N)`, Block: `(256, 1, 1)` (8 warps, 4 pixels/warp).
/// SRAM: `smem_halo[17920]` (`140 x 64` halfs) + `smem_w[12544]` (`49 x 64` f32) = `29.75 KiB` (2 CTAs/SM!).
fn emit_dwconv7_ln_fwd_h2(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M46 Vectorized 64-ch/pass b32 4x8 Halo 7x7 DWConv+LN Fwd (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_convnext_dwconv7_ln_fwd_h2(");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_w,");
    let _ = writeln!(out, "    .param .u64 p_b,");
    let _ = writeln!(out, "    .param .u64 p_gamma,");
    let _ = writeln!(out, "    .param .u64 p_beta,");
    let _ = writeln!(out, "    .param .u64 p_y_out,");
    let _ = writeln!(out, "    .param .u64 p_mean_out,");
    let _ = writeln!(out, "    .param .u64 p_rstd_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_h,");
    let _ = writeln!(out, "    .param .u32 p_w_dim,");
    let _ = writeln!(out, "    .param .u32 p_c,");
    let _ = writeln!(out, "    .param .f32 p_eps");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<10>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .b32 %rb<6>;");
    let _ = writeln!(out, "    .reg .u32 %r<34>;");
    let _ = writeln!(out, "    .reg .u64 %rd<16>;");
    let _ = writeln!(out, "    .reg .f32 %f<26>;");
    // 4 pixels x 2 ch/lane x 2 passes (C <= 128) = 16 f32 regs (ZERO smem_dw!)
    let _ = writeln!(out, "    .reg .f32 %fd<16>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_halo[17920];"); // 140 * 32 * b32
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_w[12544];"); // 49 * 64 * f32

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_w];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_b];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_gamma];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_beta];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_y_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_mean_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_rstd_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_h];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_w_dim];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_c];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_eps];");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd2, 0;");

    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.z;"); // n
    let _ = writeln!(out, "    setp.ge.u32 %p9, %r5, %r0;");
    let _ = writeln!(out, "    @%p9 bra L_DFH2_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, 2;"); // oh_base
    let _ = writeln!(out, "    mov.u32 %r7, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r7, %r7, 3;"); // ow_base
    let _ = writeln!(out, "    mov.u32 %r8, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r9, %r8, 5;"); // warp 0..7
    let _ = writeln!(out, "    and.b32 %r10, %r8, 31;"); // lane 0..31
    let _ = writeln!(out, "    shl.b32 %r33, %r10, 1;"); // lane * 2 (0,2..62)

    let _ = writeln!(out, "    shr.u32 %r11, %r9, 1;"); // oh 0..3
    let _ = writeln!(out, "    and.b32 %r12, %r9, 1;");
    let _ = writeln!(out, "    shl.b32 %r12, %r12, 2;"); // ow0 0 or 4
    let _ = writeln!(out, "    add.u32 %r13, %r6, %r11;"); // gh
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r13, %r1;");
    let _ = writeln!(out, "    add.u32 %r14, %r7, %r12;"); // gw0
    let _ = writeln!(out, "    mul.lo.u32 %r15, %r5, %r1;"); // n * H
    let _ = writeln!(out, "    add.u32 %r16, %r15, %r13;");
    let _ = writeln!(out, "    mad.lo.u32 %r16, %r16, %r2, %r14;"); // pix0_lin
    let _ = writeln!(out, "    mul.lo.u32 %r17, %r16, %r3;"); // pix0_elem_base

    let _ = writeln!(out, "    mov.u64 %rd8, smem_halo;");
    let _ = writeln!(out, "    mov.u64 %rd14, smem_w;");
    let _ = writeln!(out, "    mov.f32 %f1, {zero};"); // sum pix0
    let _ = writeln!(out, "    mov.f32 %f2, {zero};"); // sum pix1
    let _ = writeln!(out, "    mov.f32 %f3, {zero};"); // sum pix2
    let _ = writeln!(out, "    mov.f32 %f4, {zero};"); // sum pix3

    // 2 passes of 64 channels (c0 = 0, 64) for C=128 (1 pass for C=64)!
    let _ = writeln!(out, "    mov.u32 %r19, 0;");
    let _ = writeln!(out, "    mov.u32 %r32, 0;");
    let _ = writeln!(out, "L_DFH2_C0:");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r19, %r3;");
    let _ = writeln!(out, "    @!%p5 bra L_DFH2_LN;");
    let _ = writeln!(out, "    add.u32 %r20, %r19, %r33;"); // c = c0 + lane*2

    emit_load_smem_w_49x64(
        SmemWLoad {
            tid: "%r8",
            c0: "%r19",
            w_ptr: "%rd1",
            smem_w_ptr: "%rd14",
            u_tmps: ["%r21", "%r22", "%r23", "%r24"],
            rd_tmp: "%rd10",
            f_tmp: "%f5",
            p_tmp: "%p6",
            flip: false,
            lbl: "L_DFH2",
        },
        out,
    );

    // Load-balanced 140-pixel halo: each warp loads 64 channels via 128B full-cache-line `ld.global.b32`!
    let _ = writeln!(out, "    mov.u32 %r21, %r9;");
    let _ = writeln!(out, "L_DFH2_HL:");
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r21, 140;");
    let _ = writeln!(out, "    @!%p6 bra L_DFH2_LDONE;");
    let _ = writeln!(out, "    mul.hi.u32 %r22, %r21, 306783379;");
    let _ = writeln!(out, "    mul.lo.u32 %r24, %r22, 14;");
    let _ = writeln!(out, "    sub.u32 %r23, %r21, %r24;");
    let _ = writeln!(out, "    add.u32 %r28, %r6, %r22;");
    let _ = writeln!(out, "    sub.u32 %r28, %r28, 3;");
    let _ = writeln!(out, "    add.u32 %r29, %r7, %r23;");
    let _ = writeln!(out, "    sub.u32 %r29, %r29, 3;");
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r28, %r1;");
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r29, %r2;");
    let _ = writeln!(out, "    and.pred %p6, %p6, %p4;");
    let _ = writeln!(out, "    mov.b32 %rb0, 0;");
    let _ = writeln!(out, "    @!%p6 bra L_DFH2_LST;");
    let _ = writeln!(out, "    add.u32 %r18, %r15, %r28;");
    let _ = writeln!(out, "    mad.lo.u32 %r18, %r18, %r2, %r29;");
    let _ = writeln!(out, "    mad.lo.u32 %r18, %r18, %r3, %r20;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r18, 2;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd0, %rd10;");
    let _ = writeln!(out, "    ld.global.b32 %rb0, [%rd10];");
    let _ = writeln!(out, "L_DFH2_LST:");
    let _ = writeln!(out, "    shl.b32 %r24, %r21, 5;");
    let _ = writeln!(out, "    add.u32 %r24, %r24, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r24, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd8, %rd10;");
    let _ = writeln!(out, "    st.shared.b32 [%rd10], %rb0;");
    let _ = writeln!(out, "    add.u32 %r21, %r21, 8;");
    let _ = writeln!(out, "    bra L_DFH2_HL;");

    let _ = writeln!(out, "L_DFH2_LDONE:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    @!%p3 bra L_DFH2_NEXT;");

    // Init 4 pixels x 2 channels = 8 accumulators (%f7..10 ch_lo, %f11..14 ch_hi)
    let _ = writeln!(out, "    mov.f32 %f5, {zero};");
    let _ = writeln!(out, "    mov.f32 %f6, {zero};");
    let _ = writeln!(out, "    @!%p1 bra L_DFH2_NOB;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd2, %rd10;");
    let _ = writeln!(out, "    ld.global.v2.f32 {{%f5, %f6}}, [%rd10];");
    let _ = writeln!(out, "L_DFH2_NOB:");
    for p in 0_u32..4 {
        let _ = writeln!(out, "    mov.f32 %f{}, %f5;", 7 + p);
        let _ = writeln!(out, "    mov.f32 %f{}, %f6;", 11 + p);
    }

    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r33, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd14, %rd11;"); // &smem_w[0, lane*2]
    let _ = writeln!(out, "    mov.u32 %r25, 0;");
    let _ = writeln!(out, "L_DFH2_KH:");
    let _ = writeln!(out, "    setp.lt.u32 %p7, %r25, 7;");
    let _ = writeln!(out, "    @!%p7 bra L_DFH2_KHD;");
    let _ = writeln!(out, "    add.u32 %r26, %r11, %r25;");
    let _ = writeln!(out, "    mad.lo.u32 %r26, %r26, 14, %r12;");
    let _ = writeln!(out, "    shl.b32 %r26, %r26, 5;");
    let _ = writeln!(out, "    add.u32 %r26, %r26, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r26, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd8, %rd12;");
    // Sliding window of 4 packed half2 values in %rb0..%rb3!
    let _ = writeln!(out, "    ld.shared.b32 %rb0, [%rd12];");
    let _ = writeln!(out, "    ld.shared.b32 %rb1, [%rd12+128];");
    let _ = writeln!(out, "    ld.shared.b32 %rb2, [%rd12+256];");
    for kw in 0_u32..7 {
        let b0 = kw % 4;
        let b1 = (kw + 1) % 4;
        let b2 = (kw + 2) % 4;
        let b3 = (kw + 3) % 4;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %rb{b3}, [%rd12+{}];",
            (kw + 3) * 128
        );
        let _ = writeln!(
            out,
            "    ld.shared.v2.f32 {{%f23, %f24}}, [%rd11+{}];",
            kw * 256
        );
        for (p, br) in [(0_u32, b0), (1, b1), (2, b2), (3, b3)] {
            emit_unpack_h2(target, &format!("%rb{br}"), "%f15", "%f16", out);
            let _ = writeln!(out, "    fma.rn.f32 %f{}, %f15, %f23, %f{};", 7 + p, 7 + p);
            let _ = writeln!(
                out,
                "    fma.rn.f32 %f{}, %f16, %f24, %f{};",
                11 + p,
                11 + p
            );
        }
    }
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, 1792;"); // 7 * 64 * 4 B
    let _ = writeln!(out, "    add.u32 %r25, %r25, 1;");
    let _ = writeln!(out, "    bra L_DFH2_KH;");

    let _ = writeln!(out, "L_DFH2_KHD:");
    // Save 8 outputs into %fd0..7 (pass 0) or %fd8..15 (pass 1) & accumulate per-pixel sums
    for p in 0_u32..4 {
        let _ = writeln!(out, "    add.f32 %f15, %f{}, %f{};", 7 + p, 11 + p);
        let _ = writeln!(out, "    add.f32 %f{}, %f{}, %f15;", 1 + p, 1 + p);
    }
    let _ = writeln!(out, "    setp.eq.u32 %p7, %r32, 0;");
    let _ = writeln!(out, "    @!%p7 bra L_DFH2_S1;");
    for p in 0_u32..4 {
        let _ = writeln!(out, "    mov.f32 %fd{}, %f{};", p * 2, 7 + p);
        let _ = writeln!(out, "    mov.f32 %fd{}, %f{};", p * 2 + 1, 11 + p);
    }
    let _ = writeln!(out, "    bra L_DFH2_NEXT;");
    let _ = writeln!(out, "L_DFH2_S1:");
    for p in 0_u32..4 {
        let _ = writeln!(out, "    mov.f32 %fd{}, %f{};", 8 + p * 2, 7 + p);
        let _ = writeln!(out, "    mov.f32 %fd{}, %f{};", 8 + p * 2 + 1, 11 + p);
    }

    let _ = writeln!(out, "L_DFH2_NEXT:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r19, %r19, 64;");
    let _ = writeln!(out, "    add.u32 %r32, %r32, 1;");
    let _ = writeln!(out, "    bra L_DFH2_C0;");

    // ---- PASS 2: Register-Resident LayerNorm over 1 or 2 passes (64 or 128 ch) ----
    let _ = writeln!(out, "L_DFH2_LN:");
    let _ = writeln!(out, "    @!%p3 bra L_DFH2_EXIT;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f15, %r3;");
    let _ = writeln!(out, "    rcp.rn.f32 %f15, %f15;"); // 1 / C
    let _ = writeln!(out, "    setp.gt.u32 %p8, %r3, 64;"); // has pass 1?

    // Mean & var for all 4 pixels in %f1..4 (mean) and %f16..19 (rstd)
    for p in 0_u32..4 {
        let mf = 1 + p;
        for off in [16_u32, 8, 4, 2, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %f16, %f{mf}, {off}, 31, 0xffffffff;"
            );
            let _ = writeln!(out, "    add.f32 %f{mf}, %f{mf}, %f16;");
        }
        let _ = writeln!(out, "    mul.f32 %f{mf}, %f{mf}, %f15;"); // mean[p]
    }
    for p in 0_u32..4 {
        let mf = 1 + p;
        let vf = 16 + p;
        let _ = writeln!(out, "    sub.f32 %f5, %fd{}, %f{mf};", p * 2);
        let _ = writeln!(out, "    sub.f32 %f6, %fd{}, %f{mf};", p * 2 + 1);
        let _ = writeln!(out, "    mul.f32 %f{vf}, %f5, %f5;");
        let _ = writeln!(out, "    fma.rn.f32 %f{vf}, %f6, %f6, %f{vf};");
        let _ = writeln!(out, "    @!%p8 bra L_DFH2_V1_{p};");
        let _ = writeln!(out, "    sub.f32 %f5, %fd{}, %f{mf};", 8 + p * 2);
        let _ = writeln!(out, "    sub.f32 %f6, %fd{}, %f{mf};", 8 + p * 2 + 1);
        let _ = writeln!(out, "    fma.rn.f32 %f{vf}, %f5, %f5, %f{vf};");
        let _ = writeln!(out, "    fma.rn.f32 %f{vf}, %f6, %f6, %f{vf};");
        let _ = writeln!(out, "L_DFH2_V1_{p}:");
        for off in [16_u32, 8, 4, 2, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %f5, %f{vf}, {off}, 31, 0xffffffff;"
            );
            let _ = writeln!(out, "    add.f32 %f{vf}, %f{vf}, %f5;");
        }
        let _ = writeln!(out, "    fma.rn.f32 %f{vf}, %f{vf}, %f15, %f0;");
        let _ = writeln!(out, "    rsqrt.approx.f32 %f{vf}, %f{vf};"); // rstd[p]
    }

    // Lane 0 writes mean & rstd for valid pixels
    let _ = writeln!(out, "    setp.eq.u32 %p5, %r10, 0;");
    let _ = writeln!(out, "    @!%p5 bra L_DFH2_OUT;");
    for p in 0_u32..4 {
        let _ = writeln!(out, "    add.u32 %r21, %r14, {p};");
        let _ = writeln!(out, "    setp.lt.u32 %p6, %r21, %r2;");
        let _ = writeln!(out, "    @!%p6 bra L_DFH2_MS_{p};");
        let _ = writeln!(out, "    add.u32 %r22, %r16, {p};");
        let _ = writeln!(out, "    mul.wide.u32 %rd10, %r22, 4;");
        let _ = writeln!(out, "    add.u64 %rd11, %rd6, %rd10;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd7, %rd10;");
        let _ = writeln!(out, "    st.global.f32 [%rd11], %f{};", 1 + p);
        let _ = writeln!(out, "    st.global.f32 [%rd12], %f{};", 16 + p);
        let _ = writeln!(out, "L_DFH2_MS_{p}:");
    }

    // Write normalized outputs via coalesced 128B `st.global.b32`!
    let _ = writeln!(out, "L_DFH2_OUT:");
    for pass in 0_u32..2 {
        if pass == 1 {
            let _ = writeln!(out, "    @!%p8 bra L_DFH2_EXIT;");
        }
        let c_off = pass * 64;
        let _ = writeln!(out, "    add.u32 %r20, %r33, {c_off};");
        let _ = writeln!(out, "    mul.wide.u32 %rd10, %r20, 4;");
        let _ = writeln!(out, "    add.u64 %rd11, %rd3, %rd10;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd4, %rd10;");
        let _ = writeln!(out, "    ld.global.v2.f32 {{%f20, %f21}}, [%rd11];"); // gamma0, gamma1
        let _ = writeln!(out, "    ld.global.v2.f32 {{%f22, %f23}}, [%rd12];"); // beta0, beta1
        for p in 0_u32..4 {
            let _ = writeln!(out, "    add.u32 %r21, %r14, {p};");
            let _ = writeln!(out, "    setp.lt.u32 %p6, %r21, %r2;");
            let _ = writeln!(out, "    @!%p6 bra L_DFH2_OS_{pass}_{p};");
            let d0 = pass * 8 + p * 2;
            let d1 = d0 + 1;
            let _ = writeln!(out, "    sub.f32 %f5, %fd{d0}, %f{};", 1 + p);
            let _ = writeln!(out, "    mul.f32 %f5, %f5, %f{};", 16 + p);
            let _ = writeln!(out, "    fma.rn.f32 %f5, %f5, %f20, %f22;");
            let _ = writeln!(out, "    sub.f32 %f6, %fd{d1}, %f{};", 1 + p);
            let _ = writeln!(out, "    mul.f32 %f6, %f6, %f{};", 16 + p);
            let _ = writeln!(out, "    fma.rn.f32 %f6, %f6, %f21, %f23;");
            emit_pack_h2(target, "%rb0", "%f5", "%f6", out);
            let _ = writeln!(out, "    mad.lo.u32 %r22, %r3, {p}, %r17;");
            let _ = writeln!(out, "    add.u32 %r22, %r22, %r20;");
            let _ = writeln!(out, "    mul.wide.u32 %rd10, %r22, 2;");
            let _ = writeln!(out, "    add.u64 %rd10, %rd5, %rd10;");
            let _ = writeln!(out, "    st.global.b32 [%rd10], %rb0;");
            let _ = writeln!(out, "L_DFH2_OS_{pass}_{p}:");
        }
    }

    let _ = writeln!(out, "L_DFH2_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M46 Vectorized 64-ch/pass `b32` DWConv+LN Backward Prep (recomputes DWConv in 2 passes & outputs
/// compact half/bf16 `d_dw_h` + `dgamma`/`dbeta`, cutting `d_dw` HBM traffic 2x!).
///
/// Grid: `(ceil(W / 8), ceil(H / 4), N)`, Block: `(256, 1, 1)`. Requires `is_half && (C==64 || C==128)`.
fn emit_dwconv7_ln_bwd_prep_h2(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M46 Vectorized 64-ch/pass b32 DWConv+LN Bwd Prep -> half d_dw (target={})",
        target.sm_str()
    );
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_convnext_dwconv7_ln_bwd_prep_h2("
    );
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_w,");
    let _ = writeln!(out, "    .param .u64 p_b,");
    let _ = writeln!(out, "    .param .u64 p_dy,");
    let _ = writeln!(out, "    .param .u64 p_gamma,");
    let _ = writeln!(out, "    .param .u64 p_mean,");
    let _ = writeln!(out, "    .param .u64 p_rstd,");
    let _ = writeln!(out, "    .param .u64 p_d_dw_h_out,");
    let _ = writeln!(out, "    .param .u64 p_dgamma_out,");
    let _ = writeln!(out, "    .param .u64 p_dbeta_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_h,");
    let _ = writeln!(out, "    .param .u32 p_w_dim,");
    let _ = writeln!(out, "    .param .u32 p_c");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<10>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .b32 %rb<6>;");
    let _ = writeln!(out, "    .reg .u32 %r<34>;");
    let _ = writeln!(out, "    .reg .u64 %rd<18>;");
    let _ = writeln!(out, "    .reg .f32 %f<30>;");
    let _ = writeln!(out, "    .reg .f32 %fd<16>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_halo[17920];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_w[12544];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_w];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_b];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_dy];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_gamma];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_mean];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_rstd];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_d_dw_h_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_dgamma_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd9, [p_dbeta_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_h];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_w_dim];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_c];");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd2, 0;");

    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.z;");
    let _ = writeln!(out, "    setp.ge.u32 %p9, %r5, %r0;");
    let _ = writeln!(out, "    @%p9 bra L_DBP2_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, 2;");
    let _ = writeln!(out, "    mov.u32 %r7, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r7, %r7, 3;");
    let _ = writeln!(out, "    mov.u32 %r8, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r9, %r8, 5;");
    let _ = writeln!(out, "    and.b32 %r10, %r8, 31;");
    let _ = writeln!(out, "    shl.b32 %r33, %r10, 1;");

    let _ = writeln!(out, "    shr.u32 %r11, %r9, 1;");
    let _ = writeln!(out, "    and.b32 %r12, %r9, 1;");
    let _ = writeln!(out, "    shl.b32 %r12, %r12, 2;");
    let _ = writeln!(out, "    add.u32 %r13, %r6, %r11;");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r13, %r1;");
    let _ = writeln!(out, "    add.u32 %r14, %r7, %r12;");
    let _ = writeln!(out, "    mul.lo.u32 %r15, %r5, %r1;");
    let _ = writeln!(out, "    add.u32 %r16, %r15, %r13;");
    let _ = writeln!(out, "    mad.lo.u32 %r16, %r16, %r2, %r14;");
    let _ = writeln!(out, "    mul.lo.u32 %r17, %r16, %r3;");

    let _ = writeln!(out, "    mov.u64 %rd10, smem_halo;");
    let _ = writeln!(out, "    mov.u64 %rd11, smem_w;");

    // Pass 1: Recompute DWConv into %fd0..15 in 2 passes of 64 ch
    let _ = writeln!(out, "    mov.u32 %r19, 0;");
    let _ = writeln!(out, "    mov.u32 %r32, 0;");
    let _ = writeln!(out, "L_DBP2_C0:");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r19, %r3;");
    let _ = writeln!(out, "    @!%p5 bra L_DBP2_LN;");
    let _ = writeln!(out, "    add.u32 %r20, %r19, %r33;");

    emit_load_smem_w_49x64(
        SmemWLoad {
            tid: "%r8",
            c0: "%r19",
            w_ptr: "%rd1",
            smem_w_ptr: "%rd11",
            u_tmps: ["%r21", "%r22", "%r23", "%r24"],
            rd_tmp: "%rd12",
            f_tmp: "%f0",
            p_tmp: "%p6",
            flip: false,
            lbl: "L_DBP2",
        },
        out,
    );

    let _ = writeln!(out, "    mov.u32 %r21, %r9;");
    let _ = writeln!(out, "L_DBP2_HL:");
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r21, 140;");
    let _ = writeln!(out, "    @!%p6 bra L_DBP2_LDONE;");
    let _ = writeln!(out, "    mul.hi.u32 %r22, %r21, 306783379;");
    let _ = writeln!(out, "    mul.lo.u32 %r24, %r22, 14;");
    let _ = writeln!(out, "    sub.u32 %r23, %r21, %r24;");
    let _ = writeln!(out, "    add.u32 %r28, %r6, %r22;");
    let _ = writeln!(out, "    sub.u32 %r28, %r28, 3;");
    let _ = writeln!(out, "    add.u32 %r29, %r7, %r23;");
    let _ = writeln!(out, "    sub.u32 %r29, %r29, 3;");
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r28, %r1;");
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r29, %r2;");
    let _ = writeln!(out, "    and.pred %p6, %p6, %p4;");
    let _ = writeln!(out, "    mov.b32 %rb0, 0;");
    let _ = writeln!(out, "    @!%p6 bra L_DBP2_LST;");
    let _ = writeln!(out, "    add.u32 %r18, %r15, %r28;");
    let _ = writeln!(out, "    mad.lo.u32 %r18, %r18, %r2, %r29;");
    let _ = writeln!(out, "    mad.lo.u32 %r18, %r18, %r3, %r20;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r18, 2;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd0, %rd12;");
    let _ = writeln!(out, "    ld.global.b32 %rb0, [%rd12];");
    let _ = writeln!(out, "L_DBP2_LST:");
    let _ = writeln!(out, "    shl.b32 %r24, %r21, 5;");
    let _ = writeln!(out, "    add.u32 %r24, %r24, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r24, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd10, %rd12;");
    let _ = writeln!(out, "    st.shared.b32 [%rd12], %rb0;");
    let _ = writeln!(out, "    add.u32 %r21, %r21, 8;");
    let _ = writeln!(out, "    bra L_DBP2_HL;");

    let _ = writeln!(out, "L_DBP2_LDONE:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    @!%p3 bra L_DBP2_NEXT;");

    let _ = writeln!(out, "    mov.f32 %f0, {zero};");
    let _ = writeln!(out, "    mov.f32 %f1, {zero};");
    let _ = writeln!(out, "    @!%p1 bra L_DBP2_NOB;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd2, %rd12;");
    let _ = writeln!(out, "    ld.global.v2.f32 {{%f0, %f1}}, [%rd12];");
    let _ = writeln!(out, "L_DBP2_NOB:");
    for p in 0_u32..4 {
        let _ = writeln!(out, "    mov.f32 %f{}, %f0;", 2 + p);
        let _ = writeln!(out, "    mov.f32 %f{}, %f1;", 6 + p);
    }
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r33, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd11, %rd13;");
    let _ = writeln!(out, "    mov.u32 %r25, 0;");
    let _ = writeln!(out, "L_DBP2_KH:");
    let _ = writeln!(out, "    setp.lt.u32 %p7, %r25, 7;");
    let _ = writeln!(out, "    @!%p7 bra L_DBP2_KHD;");
    let _ = writeln!(out, "    add.u32 %r26, %r11, %r25;");
    let _ = writeln!(out, "    mad.lo.u32 %r26, %r26, 14, %r12;");
    let _ = writeln!(out, "    shl.b32 %r26, %r26, 5;");
    let _ = writeln!(out, "    add.u32 %r26, %r26, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r26, 4;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd10, %rd14;");
    let _ = writeln!(out, "    ld.shared.b32 %rb0, [%rd14];");
    let _ = writeln!(out, "    ld.shared.b32 %rb1, [%rd14+128];");
    let _ = writeln!(out, "    ld.shared.b32 %rb2, [%rd14+256];");
    for kw in 0_u32..7 {
        let b0 = kw % 4;
        let b1 = (kw + 1) % 4;
        let b2 = (kw + 2) % 4;
        let b3 = (kw + 3) % 4;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %rb{b3}, [%rd14+{}];",
            (kw + 3) * 128
        );
        let _ = writeln!(
            out,
            "    ld.shared.v2.f32 {{%f10, %f11}}, [%rd13+{}];",
            kw * 256
        );
        for (p, br) in [(0_u32, b0), (1, b1), (2, b2), (3, b3)] {
            emit_unpack_h2(target, &format!("%rb{br}"), "%f12", "%f13", out);
            let _ = writeln!(out, "    fma.rn.f32 %f{}, %f12, %f10, %f{};", 2 + p, 2 + p);
            let _ = writeln!(out, "    fma.rn.f32 %f{}, %f13, %f11, %f{};", 6 + p, 6 + p);
        }
    }
    let _ = writeln!(out, "    add.u64 %rd13, %rd13, 1792;");
    let _ = writeln!(out, "    add.u32 %r25, %r25, 1;");
    let _ = writeln!(out, "    bra L_DBP2_KH;");

    let _ = writeln!(out, "L_DBP2_KHD:");
    let _ = writeln!(out, "    setp.eq.u32 %p7, %r32, 0;");
    let _ = writeln!(out, "    @!%p7 bra L_DBP2_S1;");
    for p in 0_u32..4 {
        let _ = writeln!(out, "    mov.f32 %fd{}, %f{};", p * 2, 2 + p);
        let _ = writeln!(out, "    mov.f32 %fd{}, %f{};", p * 2 + 1, 6 + p);
    }
    let _ = writeln!(out, "    bra L_DBP2_NEXT;");
    let _ = writeln!(out, "L_DBP2_S1:");
    for p in 0_u32..4 {
        let _ = writeln!(out, "    mov.f32 %fd{}, %f{};", 8 + p * 2, 2 + p);
        let _ = writeln!(out, "    mov.f32 %fd{}, %f{};", 8 + p * 2 + 1, 6 + p);
    }
    let _ = writeln!(out, "L_DBP2_NEXT:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r19, %r19, 64;");
    let _ = writeln!(out, "    add.u32 %r32, %r32, 1;");
    let _ = writeln!(out, "    bra L_DBP2_C0;");

    // ---- PASS 2: LayerNorm Backward + CTA-Reduced dgamma/dbeta + Compact Half d_dw_h ----
    let _ = writeln!(out, "L_DBP2_LN:");
    let _ = writeln!(out, "    @!%p3 bra L_DBP2_EXIT;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f0, %r3;");
    let _ = writeln!(out, "    rcp.rn.f32 %f0, %f0;"); // 1 / C
    let _ = writeln!(out, "    setp.gt.u32 %p8, %r3, 64;");

    // Load mean[0..3] (%f1..4) and rstd[0..3] (%f5..8)
    for p in 0_u32..4 {
        let _ = writeln!(out, "    mov.f32 %f{}, {zero};", 1 + p);
        let _ = writeln!(out, "    mov.f32 %f{}, {zero};", 5 + p);
        let _ = writeln!(out, "    add.u32 %r21, %r14, {p};");
        let _ = writeln!(out, "    setp.lt.u32 %p6, %r21, %r2;");
        let _ = writeln!(out, "    @!%p6 bra L_DBP2_MR_{p};");
        let _ = writeln!(out, "    add.u32 %r22, %r16, {p};");
        let _ = writeln!(out, "    mul.wide.u32 %rd12, %r22, 4;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd5, %rd12;");
        let _ = writeln!(out, "    add.u64 %rd14, %rd6, %rd12;");
        let _ = writeln!(out, "    ld.global.f32 %f{}, [%rd13];", 1 + p);
        let _ = writeln!(out, "    ld.global.f32 %f{}, [%rd14];", 5 + p);
        let _ = writeln!(out, "L_DBP2_MR_{p}:");
    }

    // Load gamma for pass 0 (%f20,%f21) and pass 1 (%f22,%f23)
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r33, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd4, %rd12;");
    let _ = writeln!(out, "    ld.global.v2.f32 {{%f20, %f21}}, [%rd13];");
    let _ = writeln!(out, "    mov.f32 %f22, {zero};");
    let _ = writeln!(out, "    mov.f32 %f23, {zero};");
    let _ = writeln!(out, "    @!%p8 bra L_DBP2_G1;");
    let _ = writeln!(out, "    ld.global.v2.f32 {{%f22, %f23}}, [%rd13+256];");
    let _ = writeln!(out, "L_DBP2_G1:");

    // Accumulate dgamma & dbeta across the 4 pixels owned by this warp! (%f24..27 pass 0, reuse for pass 1)
    // First compute per-pixel dot1 = sum(dy*gamma) (%f9..12) and dot2 = sum(dy*gamma*xhat) (%f13..16),
    // and replace %fd0..15 with xhat = (dw - mean)*rstd!
    for p in 0_u32..4 {
        let _ = writeln!(out, "    mov.f32 %f{}, {zero};", 9 + p);
        let _ = writeln!(out, "    mov.f32 %f{}, {zero};", 13 + p);
        let _ = writeln!(out, "    add.u32 %r21, %r14, {p};");
        let _ = writeln!(out, "    setp.lt.u32 %p6, %r21, %r2;");
        let _ = writeln!(out, "    @!%p6 bra L_DBP2_P1_{p};");
        let _ = writeln!(out, "    mad.lo.u32 %r22, %r3, {p}, %r17;");
        let _ = writeln!(out, "    add.u32 %r22, %r22, %r33;");
        let _ = writeln!(out, "    mul.wide.u32 %rd12, %r22, 2;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd3, %rd12;");
        let _ = writeln!(out, "    ld.global.b32 %rb0, [%rd13];");
        emit_unpack_h2(target, "%rb0", "%f17", "%f18", out);
        // xhat0, xhat1 for pass 0
        let _ = writeln!(out, "    sub.f32 %fd{}, %fd{}, %f{};", p * 2, p * 2, 1 + p);
        let _ = writeln!(out, "    mul.f32 %fd{}, %fd{}, %f{};", p * 2, p * 2, 5 + p);
        let _ = writeln!(
            out,
            "    sub.f32 %fd{}, %fd{}, %f{};",
            p * 2 + 1,
            p * 2 + 1,
            1 + p
        );
        let _ = writeln!(
            out,
            "    mul.f32 %fd{}, %fd{}, %f{};",
            p * 2 + 1,
            p * 2 + 1,
            5 + p
        );
        let _ = writeln!(out, "    mul.f32 %f19, %f17, %f20;"); // dy0*g0
        let _ = writeln!(out, "    add.f32 %f{}, %f{}, %f19;", 9 + p, 9 + p);
        let _ = writeln!(
            out,
            "    fma.rn.f32 %f{}, %f19, %fd{}, %f{};",
            13 + p,
            p * 2,
            13 + p
        );
        let _ = writeln!(out, "    mul.f32 %f19, %f18, %f21;"); // dy1*g1
        let _ = writeln!(out, "    add.f32 %f{}, %f{}, %f19;", 9 + p, 9 + p);
        let _ = writeln!(
            out,
            "    fma.rn.f32 %f{}, %f19, %fd{}, %f{};",
            13 + p,
            p * 2 + 1,
            13 + p
        );

        // Pass 1 (if C == 128)
        let _ = writeln!(out, "    @!%p8 bra L_DBP2_P1_{p};");
        let _ = writeln!(out, "    ld.global.b32 %rb1, [%rd13+128];"); // +64 halfs = 128 B
        emit_unpack_h2(target, "%rb1", "%f17", "%f18", out);
        let _ = writeln!(
            out,
            "    sub.f32 %fd{}, %fd{}, %f{};",
            8 + p * 2,
            8 + p * 2,
            1 + p
        );
        let _ = writeln!(
            out,
            "    mul.f32 %fd{}, %fd{}, %f{};",
            8 + p * 2,
            8 + p * 2,
            5 + p
        );
        let _ = writeln!(
            out,
            "    sub.f32 %fd{}, %fd{}, %f{};",
            8 + p * 2 + 1,
            8 + p * 2 + 1,
            1 + p
        );
        let _ = writeln!(
            out,
            "    mul.f32 %fd{}, %fd{}, %f{};",
            8 + p * 2 + 1,
            8 + p * 2 + 1,
            5 + p
        );
        let _ = writeln!(out, "    mul.f32 %f19, %f17, %f22;");
        let _ = writeln!(out, "    add.f32 %f{}, %f{}, %f19;", 9 + p, 9 + p);
        let _ = writeln!(
            out,
            "    fma.rn.f32 %f{}, %f19, %fd{}, %f{};",
            13 + p,
            8 + p * 2,
            13 + p
        );
        let _ = writeln!(out, "    mul.f32 %f19, %f18, %f23;");
        let _ = writeln!(out, "    add.f32 %f{}, %f{}, %f19;", 9 + p, 9 + p);
        let _ = writeln!(
            out,
            "    fma.rn.f32 %f{}, %f19, %fd{}, %f{};",
            13 + p,
            8 + p * 2 + 1,
            13 + p
        );
        let _ = writeln!(out, "L_DBP2_P1_{p}:");
        for off in [16_u32, 8, 4, 2, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %f17, %f{}, {off}, 31, 0xffffffff;",
                9 + p
            );
            let _ = writeln!(out, "    add.f32 %f{}, %f{}, %f17;", 9 + p, 9 + p);
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %f18, %f{}, {off}, 31, 0xffffffff;",
                13 + p
            );
            let _ = writeln!(out, "    add.f32 %f{}, %f{}, %f18;", 13 + p, 13 + p);
        }
        let _ = writeln!(out, "    mul.f32 %f{}, %f{}, %f0;", 9 + p, 9 + p); // dot1 / C
        let _ = writeln!(out, "    mul.f32 %f{}, %f{}, %f0;", 13 + p, 13 + p); // dot2 / C
    }

    // Write compact half `d_dw_h` + accumulate warp-local dgamma/dbeta (4x fewer atomics!)
    for pass in 0_u32..2 {
        if pass == 1 {
            let _ = writeln!(out, "    @!%p8 bra L_DBP2_EXIT;");
        }
        let g0 = if pass == 0 { "%f20" } else { "%f22" };
        let g1 = if pass == 0 { "%f21" } else { "%f23" };
        let _ = writeln!(out, "    mov.f32 %f24, {zero};"); // dg0
        let _ = writeln!(out, "    mov.f32 %f25, {zero};"); // dg1
        let _ = writeln!(out, "    mov.f32 %f26, {zero};"); // db0
        let _ = writeln!(out, "    mov.f32 %f27, {zero};"); // db1
        let c_off = pass * 64;
        for p in 0_u32..4 {
            let _ = writeln!(out, "    add.u32 %r21, %r14, {p};");
            let _ = writeln!(out, "    setp.lt.u32 %p6, %r21, %r2;");
            let _ = writeln!(out, "    @!%p6 bra L_DBP2_ST_{pass}_{p};");
            let _ = writeln!(out, "    mad.lo.u32 %r22, %r3, {p}, %r17;");
            let _ = writeln!(out, "    add.u32 %r22, %r22, %r33;");
            if c_off > 0 {
                let _ = writeln!(out, "    add.u32 %r22, %r22, {c_off};");
            }
            let _ = writeln!(out, "    mul.wide.u32 %rd12, %r22, 2;");
            let _ = writeln!(out, "    add.u64 %rd13, %rd3, %rd12;");
            let _ = writeln!(out, "    ld.global.b32 %rb0, [%rd13];");
            emit_unpack_h2(target, "%rb0", "%f17", "%f18", out);
            let d0 = pass * 8 + p * 2;
            let d1 = d0 + 1;
            let _ = writeln!(out, "    fma.rn.f32 %f24, %f17, %fd{d0}, %f24;");
            let _ = writeln!(out, "    fma.rn.f32 %f25, %f18, %fd{d1}, %f25;");
            let _ = writeln!(out, "    add.f32 %f26, %f26, %f17;");
            let _ = writeln!(out, "    add.f32 %f27, %f27, %f18;");
            // d_dw = (dy * gamma - dot1/C - xhat * dot2/C) * rstd
            let _ = writeln!(out, "    mul.f32 %f17, %f17, {g0};");
            let _ = writeln!(
                out,
                "    fma.rn.f32 %f19, %fd{d0}, %f{}, %f{};",
                13 + p,
                9 + p
            );
            let _ = writeln!(out, "    sub.f32 %f17, %f17, %f19;");
            let _ = writeln!(out, "    mul.f32 %f17, %f17, %f{};", 5 + p);
            let _ = writeln!(out, "    mul.f32 %f18, %f18, {g1};");
            let _ = writeln!(
                out,
                "    fma.rn.f32 %f19, %fd{d1}, %f{}, %f{};",
                13 + p,
                9 + p
            );
            let _ = writeln!(out, "    sub.f32 %f18, %f18, %f19;");
            let _ = writeln!(out, "    mul.f32 %f18, %f18, %f{};", 5 + p);
            emit_pack_h2(target, "%rb0", "%f17", "%f18", out);
            let _ = writeln!(out, "    add.u64 %rd14, %rd7, %rd12;");
            let _ = writeln!(out, "    st.global.b32 [%rd14], %rb0;");
            let _ = writeln!(out, "L_DBP2_ST_{pass}_{p}:");
        }
        let _ = writeln!(out, "    add.u32 %r20, %r33, {c_off};");
        let _ = writeln!(out, "    mul.wide.u32 %rd12, %r20, 4;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd8, %rd12;");
        let _ = writeln!(out, "    add.u64 %rd14, %rd9, %rd12;");
        let _ = writeln!(out, "    red.global.add.f32 [%rd13], %f24;");
        let _ = writeln!(out, "    red.global.add.f32 [%rd13+4], %f25;");
        let _ = writeln!(out, "    red.global.add.f32 [%rd14], %f26;");
        let _ = writeln!(out, "    red.global.add.f32 [%rd14+4], %f27;");
    }

    let _ = writeln!(out, "L_DBP2_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M46 Vectorized 64-ch/pass `b32` Transposed `7x7` DWConv Backward `dX` (reads half `d_dw_h`, writes half `dx_out`).
///
/// Grid: `(ceil(W / 8), ceil(H / 4), N * (C / 64))`, Block: `(256, 1, 1)`.
fn emit_dwconv7_bwd_dx_h2(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M46 Vectorized 64-ch/pass b32 7x7 DWConv Backward dX (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_convnext_dwconv7_bwd_dx_h2(");
    let _ = writeln!(out, "    .param .u64 p_d_dw_h,");
    let _ = writeln!(out, "    .param .u64 p_w,");
    let _ = writeln!(out, "    .param .u64 p_dx_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_h,");
    let _ = writeln!(out, "    .param .u32 p_w_dim,");
    let _ = writeln!(out, "    .param .u32 p_c,");
    let _ = writeln!(out, "    .param .u32 p_c_tiles");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<8>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .b32 %rb<6>;");
    let _ = writeln!(out, "    .reg .u32 %r<32>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<16>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_halo[17920];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_w[12544];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_d_dw_h];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_w];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_dx_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_h];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_w_dim];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_c];");
    let _ = writeln!(out, "    ld.param.u32 %r4, [p_c_tiles];");

    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.z;");
    let _ = writeln!(out, "    div.u32 %r7, %r6, %r4;"); // n
    let _ = writeln!(out, "    rem.u32 %r8, %r6, %r4;"); // c_tile64
    let _ = writeln!(out, "    setp.ge.u32 %p7, %r7, %r0;");
    let _ = writeln!(out, "    @%p7 bra L_DXH2_EXIT;");
    let _ = writeln!(out, "    shl.b32 %r8, %r8, 6;"); // c0 = c_tile64 * 64
    let _ = writeln!(out, "    mov.u32 %r9, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r9, %r9, 2;"); // oh_base
    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r10, %r10, 3;"); // ow_base

    let _ = writeln!(out, "    mov.u32 %r11, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r12, %r11, 5;"); // warp 0..7
    let _ = writeln!(out, "    and.b32 %r13, %r11, 31;"); // lane 0..31
    let _ = writeln!(out, "    shl.b32 %r31, %r13, 1;"); // lane * 2
    let _ = writeln!(out, "    add.u32 %r14, %r8, %r31;"); // c = c0 + lane*2
    let _ = writeln!(out, "    mul.lo.u32 %r15, %r7, %r1;");
    let _ = writeln!(out, "    mov.u64 %rd3, smem_halo;");
    let _ = writeln!(out, "    mov.u64 %rd8, smem_w;");

    emit_load_smem_w_49x64(
        SmemWLoad {
            tid: "%r11",
            c0: "%r8",
            w_ptr: "%rd1",
            smem_w_ptr: "%rd8",
            u_tmps: ["%r16", "%r17", "%r18", "%r19"],
            rd_tmp: "%rd4",
            f_tmp: "%f0",
            p_tmp: "%p2",
            flip: true,
            lbl: "L_DXH2",
        },
        out,
    );

    let _ = writeln!(out, "    mov.u32 %r16, %r12;");
    let _ = writeln!(out, "L_DXH2_HL:");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r16, 140;");
    let _ = writeln!(out, "    @!%p2 bra L_DXH2_LDONE;");
    let _ = writeln!(out, "    mul.hi.u32 %r17, %r16, 306783379;");
    let _ = writeln!(out, "    mul.lo.u32 %r19, %r17, 14;");
    let _ = writeln!(out, "    sub.u32 %r18, %r16, %r19;");
    let _ = writeln!(out, "    add.u32 %r28, %r9, %r17;");
    let _ = writeln!(out, "    sub.u32 %r28, %r28, 3;");
    let _ = writeln!(out, "    add.u32 %r29, %r10, %r18;");
    let _ = writeln!(out, "    sub.u32 %r29, %r29, 3;");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r28, %r1;");
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r29, %r2;");
    let _ = writeln!(out, "    and.pred %p4, %p4, %p3;");
    let _ = writeln!(out, "    mov.b32 %rb0, 0;");
    let _ = writeln!(out, "    @!%p4 bra L_DXH2_LST;");
    let _ = writeln!(out, "    add.u32 %r19, %r15, %r28;");
    let _ = writeln!(out, "    mad.lo.u32 %r19, %r19, %r2, %r29;");
    let _ = writeln!(out, "    mad.lo.u32 %r19, %r19, %r3, %r14;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r19, 2;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd4;");
    let _ = writeln!(out, "    ld.global.b32 %rb0, [%rd4];");
    let _ = writeln!(out, "L_DXH2_LST:");
    let _ = writeln!(out, "    shl.b32 %r20, %r16, 5;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, %r13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd3, %rd4;");
    let _ = writeln!(out, "    st.shared.b32 [%rd4], %rb0;");
    let _ = writeln!(out, "    add.u32 %r16, %r16, 8;");
    let _ = writeln!(out, "    bra L_DXH2_HL;");

    let _ = writeln!(out, "L_DXH2_LDONE:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    shr.u32 %r21, %r12, 1;");
    let _ = writeln!(out, "    and.b32 %r22, %r12, 1;");
    let _ = writeln!(out, "    shl.b32 %r22, %r22, 2;");
    let _ = writeln!(out, "    add.u32 %r23, %r9, %r21;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r23, %r1;");
    let _ = writeln!(out, "    @!%p2 bra L_DXH2_EXIT;");

    for f in 1_u32..9 {
        let _ = writeln!(out, "    mov.f32 %f{f}, {zero};");
    }
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r31, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd8, %rd5;");
    let _ = writeln!(out, "    mov.u32 %r25, 0;");
    let _ = writeln!(out, "L_DXH2_KH:");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r25, 7;");
    let _ = writeln!(out, "    @!%p5 bra L_DXH2_KHD;");
    let _ = writeln!(out, "    add.u32 %r26, %r21, %r25;");
    let _ = writeln!(out, "    mad.lo.u32 %r26, %r26, 14, %r22;");
    let _ = writeln!(out, "    shl.b32 %r26, %r26, 5;");
    let _ = writeln!(out, "    add.u32 %r26, %r26, %r13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r26, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd3, %rd6;");
    let _ = writeln!(out, "    ld.shared.b32 %rb0, [%rd6];");
    let _ = writeln!(out, "    ld.shared.b32 %rb1, [%rd6+128];");
    let _ = writeln!(out, "    ld.shared.b32 %rb2, [%rd6+256];");
    for rw in 0_u32..7 {
        let b0 = rw % 4;
        let b1 = (rw + 1) % 4;
        let b2 = (rw + 2) % 4;
        let b3 = (rw + 3) % 4;
        let _ = writeln!(out, "    ld.shared.b32 %rb{b3}, [%rd6+{}];", (rw + 3) * 128);
        let _ = writeln!(
            out,
            "    ld.shared.v2.f32 {{%f9, %f10}}, [%rd5+{}];",
            rw * 256
        );
        for (p, br) in [(0_u32, b0), (1, b1), (2, b2), (3, b3)] {
            emit_unpack_h2(target, &format!("%rb{br}"), "%f11", "%f12", out);
            let _ = writeln!(out, "    fma.rn.f32 %f{}, %f11, %f9, %f{};", 1 + p, 1 + p);
            let _ = writeln!(out, "    fma.rn.f32 %f{}, %f12, %f10, %f{};", 5 + p, 5 + p);
        }
    }
    let _ = writeln!(out, "    add.u64 %rd5, %rd5, 1792;");
    let _ = writeln!(out, "    add.u32 %r25, %r25, 1;");
    let _ = writeln!(out, "    bra L_DXH2_KH;");

    let _ = writeln!(out, "L_DXH2_KHD:");
    let _ = writeln!(out, "    add.u32 %r24, %r10, %r22;");
    let _ = writeln!(out, "    add.u32 %r26, %r15, %r23;");
    let _ = writeln!(out, "    mul.lo.u32 %r26, %r26, %r2;");
    for p in 0_u32..4 {
        let _ = writeln!(out, "    add.u32 %r27, %r24, {p};");
        let _ = writeln!(out, "    setp.lt.u32 %p4, %r27, %r2;");
        let _ = writeln!(out, "    @!%p4 bra L_DXH2_ST_{p};");
        emit_pack_h2(
            target,
            "%rb0",
            &format!("%f{}", 1 + p),
            &format!("%f{}", 5 + p),
            out,
        );
        let _ = writeln!(out, "    add.u32 %r30, %r26, %r27;");
        let _ = writeln!(out, "    mad.lo.u32 %r30, %r30, %r3, %r14;");
        let _ = writeln!(out, "    mul.wide.u32 %rd6, %r30, 2;");
        let _ = writeln!(out, "    add.u64 %rd6, %rd2, %rd6;");
        let _ = writeln!(out, "    st.global.b32 [%rd6], %rb0;");
        let _ = writeln!(out, "L_DXH2_ST_{p}:");
    }

    let _ = writeln!(out, "L_DXH2_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// M46 Vectorized 64-ch/pass `b32` Sliding-Register `7x7` DWConv Backward `dW` + `db` (reads half `x` & `d_dw_h`!).
///
/// Grid: `(C / 64, N, h_splits)`, Block: `(256, 1, 1)` (warps 0..6 own `kh=0..6`, warp 7 owns `db`, 2 ch/lane!).
fn emit_dwconv7_bwd_dw_h2(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M46 Vectorized 64-ch/pass b32 Sliding-Reg 7x7 DWConv Bwd dW+db (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_convnext_dwconv7_bwd_dw_h2(");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_d_dw_h,");
    let _ = writeln!(out, "    .param .u64 p_dw_out,");
    let _ = writeln!(out, "    .param .u64 p_db_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_h,");
    let _ = writeln!(out, "    .param .u32 p_w_dim,");
    let _ = writeln!(out, "    .param .u32 p_c");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<7>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .b32 %rb<8>;");
    let _ = writeln!(out, "    .reg .u32 %r<26>;");
    let _ = writeln!(out, "    .reg .u64 %rd<8>;");
    let _ = writeln!(out, "    .reg .f32 %fa<7>;"); // ch_lo dW[0..6]
    let _ = writeln!(out, "    .reg .f32 %fb<7>;"); // ch_hi dW[0..6]
    let _ = writeln!(out, "    .reg .f32 %ft<4>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_g[8192];"); // 64 pix * 32 lanes * b32

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_d_dw_h];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_dw_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_db_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_h];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_w_dim];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_c];");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;"); // c_tile64
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;"); // n
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.z;"); // h_split_id
    let _ = writeln!(out, "    mov.u32 %r22, %nctaid.z;"); // h_splits
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_DWH2_EXIT;");

    let _ = writeln!(out, "    mov.u32 %r8, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r9, %r8, 5;"); // warp 0..7 (0..6 = kh, 7 = db)
    let _ = writeln!(out, "    and.b32 %r10, %r8, 31;"); // lane 0..31
    let _ = writeln!(out, "    shl.b32 %r11, %r4, 6;");
    let _ = writeln!(out, "    shl.b32 %r23, %r10, 1;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, %r23;"); // c = c_tile64*64 + lane*2
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r9, 7;"); // is_kh_warp
    let _ = writeln!(out, "    setp.ne.u64 %p3, %rd3, 0;"); // has_db

    for k in 0_u32..7 {
        let _ = writeln!(out, "    mov.f32 %fa{k}, {zero};");
        let _ = writeln!(out, "    mov.f32 %fb{k}, {zero};");
    }
    let _ = writeln!(out, "    mul.lo.u32 %r12, %r5, %r1;"); // n * H
    let _ = writeln!(out, "    mov.u64 %rd5, smem_g;");

    // Outer loop over output rows `oh = h_split_id, h_split_id + h_splits, ... < H`
    let _ = writeln!(out, "L_DWH2_OH:");
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r6, %r1;");
    let _ = writeln!(out, "    @!%p4 bra L_DWH2_STORE;");
    let _ = writeln!(out, "    add.u32 %r13, %r12, %r6;");
    let _ = writeln!(out, "    mul.lo.u32 %r13, %r13, %r2;"); // (n*H + oh) * W

    let _ = writeln!(out, "    add.u32 %r14, %r6, %r9;");
    let _ = writeln!(out, "    sub.u32 %r14, %r14, 3;"); // ih = oh + kh - 3
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r14, %r1;"); // ih valid
    let _ = writeln!(out, "    add.u32 %r15, %r12, %r14;");
    let _ = writeln!(out, "    mul.lo.u32 %r15, %r15, %r2;"); // (n*H + ih) * W

    let _ = writeln!(out, "    mov.u32 %r16, 0;"); // ow0 = 0, 64, ...
    let _ = writeln!(out, "L_DWH2_CH:");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r16, %r2;");
    let _ = writeln!(out, "    @!%p5 bra L_DWH2_OHN;");
    let _ = writeln!(out, "    sub.u32 %r17, %r2, %r16;");
    let _ = writeln!(out, "    min.u32 %r17, %r17, 64;"); // chunk_len

    // Stage `d_dw_h[n, oh, ow0..ow0+chunk_len, c..c+1]` into `smem_g` (all 8 warps cooperatively!)
    let _ = writeln!(out, "    mov.u32 %r18, %r9;");
    let _ = writeln!(out, "L_DWH2_LDG:");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r18, %r17;");
    let _ = writeln!(out, "    @!%p5 bra L_DWH2_GDONE;");
    let _ = writeln!(out, "    add.u32 %r19, %r16, %r18;");
    let _ = writeln!(out, "    add.u32 %r19, %r13, %r19;");
    let _ = writeln!(out, "    mad.lo.u32 %r19, %r19, %r3, %r11;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r19, 2;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd4;");
    let _ = writeln!(out, "    ld.global.b32 %rb7, [%rd4];");
    let _ = writeln!(out, "    shl.b32 %r20, %r18, 5;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd5, %rd4;");
    let _ = writeln!(out, "    st.shared.b32 [%rd4], %rb7;");
    let _ = writeln!(out, "    add.u32 %r18, %r18, 8;");
    let _ = writeln!(out, "    bra L_DWH2_LDG;");

    let _ = writeln!(out, "L_DWH2_GDONE:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    @%p2 bra L_DWH2_KH;");
    // Warp 7: db accumulation
    let _ = writeln!(out, "    @!%p3 bra L_DWH2_CHN;");
    let _ = writeln!(out, "    mov.u32 %r18, 0;");
    let _ = writeln!(out, "L_DWH2_DBL:");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r18, %r17;");
    let _ = writeln!(out, "    @!%p5 bra L_DWH2_CHN;");
    let _ = writeln!(out, "    shl.b32 %r20, %r18, 5;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd5, %rd4;");
    let _ = writeln!(out, "    ld.shared.b32 %rb7, [%rd4];");
    emit_unpack_h2(target, "%rb7", "%ft0", "%ft1", out);
    let _ = writeln!(out, "    add.f32 %fa0, %fa0, %ft0;");
    let _ = writeln!(out, "    add.f32 %fb0, %fb0, %ft1;");
    let _ = writeln!(out, "    add.u32 %r18, %r18, 1;");
    let _ = writeln!(out, "    bra L_DWH2_DBL;");

    // Warps 0..6: 7-tap packed half2 sliding window in %rb0..%rb6!
    let _ = writeln!(out, "L_DWH2_KH:");
    let _ = writeln!(out, "    @!%p4 bra L_DWH2_CHN;");
    for p in 0_u32..6 {
        let _ = writeln!(out, "    add.u32 %r19, %r16, {p};");
        let _ = writeln!(out, "    sub.u32 %r19, %r19, 3;");
        let _ = writeln!(out, "    setp.lt.u32 %p5, %r19, %r2;");
        let _ = writeln!(out, "    mov.b32 %rb{p}, 0;");
        let _ = writeln!(out, "    @!%p5 bra L_DWH2_PR_{p};");
        let _ = writeln!(out, "    add.u32 %r20, %r15, %r19;");
        let _ = writeln!(out, "    mad.lo.u32 %r20, %r20, %r3, %r11;");
        let _ = writeln!(out, "    mul.wide.u32 %rd4, %r20, 2;");
        let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd4;");
        let _ = writeln!(out, "    ld.global.b32 %rb{p}, [%rd4];");
        let _ = writeln!(out, "L_DWH2_PR_{p}:");
    }

    let _ = writeln!(out, "    mov.u32 %r18, 0;");
    let _ = writeln!(out, "L_DWH2_J:");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r18, %r17;");
    let _ = writeln!(out, "    @!%p5 bra L_DWH2_CHN;");
    let _ = writeln!(out, "    add.u32 %r19, %r16, %r18;");
    let _ = writeln!(out, "    add.u32 %r19, %r19, 3;");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r19, %r2;");
    let _ = writeln!(out, "    mov.b32 %rb6, 0;");
    let _ = writeln!(out, "    @!%p5 bra L_DWH2_GX;");
    let _ = writeln!(out, "    add.u32 %r20, %r15, %r19;");
    let _ = writeln!(out, "    mad.lo.u32 %r20, %r20, %r3, %r11;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r20, 2;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd4;");
    let _ = writeln!(out, "    ld.global.b32 %rb6, [%rd4];");
    let _ = writeln!(out, "L_DWH2_GX:");
    let _ = writeln!(out, "    shl.b32 %r20, %r18, 5;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd5, %rd4;");
    let _ = writeln!(out, "    ld.shared.b32 %rb7, [%rd4];");
    emit_unpack_h2(target, "%rb7", "%ft0", "%ft1", out); // g_lo, g_hi
    for kw in 0_u32..7 {
        emit_unpack_h2(target, &format!("%rb{kw}"), "%ft2", "%ft3", out);
        let _ = writeln!(out, "    fma.rn.f32 %fa{kw}, %ft2, %ft0, %fa{kw};");
        let _ = writeln!(out, "    fma.rn.f32 %fb{kw}, %ft3, %ft1, %fb{kw};");
    }
    for k in 0_u32..6 {
        let _ = writeln!(out, "    mov.b32 %rb{k}, %rb{};", k + 1);
    }
    let _ = writeln!(out, "    add.u32 %r18, %r18, 1;");
    let _ = writeln!(out, "    bra L_DWH2_J;");

    let _ = writeln!(out, "L_DWH2_CHN:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r16, %r16, 64;");
    let _ = writeln!(out, "    bra L_DWH2_CH;");

    let _ = writeln!(out, "L_DWH2_OHN:");
    let _ = writeln!(out, "    add.u32 %r6, %r6, %r22;");
    let _ = writeln!(out, "    bra L_DWH2_OH;");

    let _ = writeln!(out, "L_DWH2_STORE:");
    let _ = writeln!(out, "    @%p2 bra L_DWH2_STDW;");
    let _ = writeln!(out, "    @!%p3 bra L_DWH2_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd3, %rd4;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd4], %fa0;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd4+4], %fb0;");
    let _ = writeln!(out, "    bra L_DWH2_EXIT;");

    let _ = writeln!(out, "L_DWH2_STDW:");
    let _ = writeln!(out, "    mul.lo.u32 %r21, %r11, 49;");
    let _ = writeln!(out, "    mad.lo.u32 %r21, %r9, 7, %r21;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r21, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd2, %rd4;");
    for kw in 0_u32..7 {
        let _ = writeln!(out, "    red.global.add.f32 [%rd4+{}], %fa{kw};", kw * 4);
        let _ = writeln!(
            out,
            "    red.global.add.f32 [%rd4+{}], %fb{kw};",
            196 + kw * 4 // +49 f32 for ch+1
        );
    }
    let _ = writeln!(out, "L_DWH2_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
