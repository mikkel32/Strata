//! Milestone 41 — Fused ConvNeXt-V2 Vision Kernels (Channels-Last NHWC, Zero-HBM Intermediates):
//!
//! 1. `strata_rt_convnext_dwconv7_ln_fwd`: Halo-tiled `2x4` SRAM `7x7` Depthwise Conv2d + exact
//!    2-pass SRAM LayerNorm (NHWC, `0` HBM intermediate for `C <= 1024`, `0` NCHW transposes).
//! 2. `strata_rt_convnext_dwconv7_ln_bwd_prep`: Recomputes `7x7` DWConv in SRAM + exact LN backward
//!    (`d_dw`, `dgamma`, `dbeta`) with `0` saved DWConv activation buffer!
//! 3. `strata_rt_convnext_dwconv7_bwd_dx`: Halo-tiled `4x8` SRAM transposed `7x7` DWConv (`0` atomics,
//!    100% coalesced NHWC `dX`).
//! 4. `strata_rt_convnext_dwconv7_bwd_dw`: Spatial-tiled register-accumulated exact `dW[C, 49]` + `dbias[C]`.
//! 5. `strata_rt_convnext_gelu_grn_stats` + `strata_rt_convnext_grn_mean` +
//!    `strata_rt_convnext_gelu_grn_apply`: Fused Bias + Tanh-GELU + Global Response Normalization (GRN).
//! 6. `strata_rt_convnext_gelu_grn_bwd_stats` + `strata_rt_convnext_grn_bwd_coeff` +
//!    `strata_rt_convnext_gelu_grn_bwd_dx`: Exact fused GRN + GELU backward with on-the-fly `y_grn`
//!    recomputation eliminating `[N, H, W, 4C]` GRN activation storage!

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M41 ConvNeXt-V2 vision kernels.
pub fn emit_convnext_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_convnext_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M41 ConvNeXt-V2 vision kernels into the vision runtime module.
pub(crate) fn emit_convnext_kernels(target: PtxTarget, out: &mut String) {
    emit_dwconv7_fwd(target, out);
    out.push('\n');
    emit_dwconv7_ln_fwd(target, out);
    out.push('\n');
    emit_dwconv7_ln_bwd_prep(target, out);
    out.push('\n');
    emit_dwconv7_bwd_dx(target, out);
    out.push('\n');
    emit_dwconv7_bwd_dw(target, out);
    out.push('\n');
    emit_gelu_grn_stats(target, out);
    out.push('\n');
    emit_grn_inv_mean(out);
    out.push('\n');
    emit_gelu_grn_apply(target, out);
    out.push('\n');
    emit_gelu_grn_bwd_stats(target, out);
    out.push('\n');
    emit_grn_bwd_coeff(out);
    out.push('\n');
    emit_gelu_grn_bwd_dx(target, out);
    out.push('\n');
    crate::emit_convnext_vec::emit_convnext_vec_kernels(target, out);
}

struct ElemIo<'a> {
    ptr: &'a str,
    idx: &'a str,
    is_half: &'a str,
    tmp_rd: &'a str,
    tmp_rh: &'a str,
}

fn emit_load_elem_f32(
    target: PtxTarget,
    dst_f: &str,
    io: ElemIo<'_>,
    lbl_prefix: &str,
    out: &mut String,
) {
    let ElemIo {
        ptr: ptr_reg,
        idx: elem_idx,
        is_half: is_half_pred,
        tmp_rd,
        tmp_rh,
    } = io;
    let _ = writeln!(out, "    @{is_half_pred} bra {lbl_prefix}_H;");
    let _ = writeln!(out, "    mul.wide.u32 {tmp_rd}, {elem_idx}, 4;");
    let _ = writeln!(out, "    add.u64 {tmp_rd}, {ptr_reg}, {tmp_rd};");
    let _ = writeln!(out, "    ld.global.f32 {dst_f}, [{tmp_rd}];");
    let _ = writeln!(out, "    bra {lbl_prefix}_D;");
    let _ = writeln!(out, "{lbl_prefix}_H:");
    let _ = writeln!(out, "    mul.wide.u32 {tmp_rd}, {elem_idx}, 2;");
    let _ = writeln!(out, "    add.u64 {tmp_rd}, {ptr_reg}, {tmp_rd};");
    let _ = writeln!(out, "    ld.global.b16 {tmp_rh}, [{tmp_rd}];");
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cvt.f32.bf16 {dst_f}, {tmp_rh};");
    } else {
        let _ = writeln!(out, "    cvt.f32.f16 {dst_f}, {tmp_rh};");
    }
    let _ = writeln!(out, "{lbl_prefix}_D:");
}

fn emit_store_elem_f32(
    target: PtxTarget,
    src_f: &str,
    io: ElemIo<'_>,
    lbl_prefix: &str,
    out: &mut String,
) {
    let ElemIo {
        ptr: ptr_reg,
        idx: elem_idx,
        is_half: is_half_pred,
        tmp_rd,
        tmp_rh,
    } = io;
    let _ = writeln!(out, "    @{is_half_pred} bra {lbl_prefix}_H;");
    let _ = writeln!(out, "    mul.wide.u32 {tmp_rd}, {elem_idx}, 4;");
    let _ = writeln!(out, "    add.u64 {tmp_rd}, {ptr_reg}, {tmp_rd};");
    let _ = writeln!(out, "    st.global.f32 [{tmp_rd}], {src_f};");
    let _ = writeln!(out, "    bra {lbl_prefix}_D;");
    let _ = writeln!(out, "{lbl_prefix}_H:");
    let _ = writeln!(out, "    mul.wide.u32 {tmp_rd}, {elem_idx}, 2;");
    let _ = writeln!(out, "    add.u64 {tmp_rd}, {ptr_reg}, {tmp_rd};");
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cvt.rn.bf16.f32 {tmp_rh}, {src_f};");
    } else {
        let _ = writeln!(out, "    cvt.rn.f16.f32 {tmp_rh}, {src_f};");
    }
    let _ = writeln!(out, "    st.global.b16 [{tmp_rd}], {tmp_rh};");
    let _ = writeln!(out, "{lbl_prefix}_D:");
}

/// Emit exact tanh-GELU `g = 0.5 * u * (1 + tanh(k * (u + c * u^3)))` and optional derivative
/// `dg = 0.5 * (1 + th) + 0.5 * u * (1 - th^2) * k * (1 + 3*c*u^2)` into registers.
pub(crate) fn emit_tanh_gelu_inline(
    u: &str,
    g_out: &str,
    dg_out: Option<&str>,
    tmps: [&str; 4],
    out: &mut String,
) {
    let [t0, t1, t2, t3] = tmps;
    let half = ptx_f32_hex(0.5);
    let one = ptx_f32_hex(1.0);
    let c_gelu = ptx_f32_hex(0.044_715);
    let three_c = ptx_f32_hex(3.0 * 0.044_715);
    let k_sqrt2pi = ptx_f32_hex(0.797_884_6);
    let neg_2log2e = ptx_f32_hex(-2.0 * std::f32::consts::LOG2_E);
    let clamp_hi = ptx_f32_hex(10.0);
    let clamp_lo = ptx_f32_hex(-10.0);

    // t0 = u^2, t1 = k * (u + c * u^3)
    let _ = writeln!(out, "    mul.f32 {t0}, {u}, {u};");
    let _ = writeln!(out, "    fma.rn.f32 {t1}, {t0}, {c_gelu}, {one};");
    let _ = writeln!(out, "    mul.f32 {t1}, {t1}, {u};");
    let _ = writeln!(out, "    mul.f32 {t1}, {t1}, {k_sqrt2pi};");
    // Clamp argument to [-10, 10] so exp(-2*z) never overflows to Inf -> NaN!
    let _ = writeln!(out, "    min.f32 {t2}, {t1}, {clamp_hi};");
    let _ = writeln!(out, "    max.f32 {t2}, {t2}, {clamp_lo};");
    // th = tanh(z) = 2 / (1 + exp(-2*z)) - 1
    let _ = writeln!(out, "    mul.f32 {t2}, {t2}, {neg_2log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 {t2}, {t2};");
    let _ = writeln!(out, "    add.f32 {t2}, {t2}, {one};");
    let _ = writeln!(out, "    rcp.rn.f32 {t2}, {t2};"); // sig = 1/(1+e^-2z) = 0.5*(1+th)
    // g = u * sig  (EXACTLY 0.5 * u * (1 + th)!)
    let _ = writeln!(out, "    mul.f32 {g_out}, {u}, {t2};");
    if let Some(dg) = dg_out {
        // 1 - th^2 = 4 * sig * (1 - sig) -> 0.5 * (1 - th^2) = 2 * sig * (1 - sig)
        // dg = sig + u * (2 * sig * (1 - sig)) * k * (1 + 3*c*u^2)
        let two = ptx_f32_hex(2.0);
        let _ = writeln!(out, "    sub.f32 {t3}, {one}, {t2};"); // 1 - sig
        let _ = writeln!(out, "    mul.f32 {t3}, {t3}, {t2};"); // sig*(1-sig)
        let _ = writeln!(out, "    mul.f32 {t3}, {t3}, {two};"); // 2*sig*(1-sig)
        let _ = writeln!(out, "    fma.rn.f32 {t1}, {t0}, {three_c}, {one};"); // 1 + 3c u^2
        let _ = writeln!(out, "    mul.f32 {t1}, {t1}, {k_sqrt2pi};");
        let _ = writeln!(out, "    mul.f32 {t3}, {t3}, {t1};");
        let _ = writeln!(out, "    fma.rn.f32 {dg}, {u}, {t3}, {t2};");
        let _ = half;
    }
}

struct SmemWLoad<'a> {
    tid: &'a str,
    c0: &'a str,
    c_dim: &'a str,
    w_ptr: &'a str,
    smem_w_ptr: &'a str,
    u_tmps: [&'a str; 4],
    rd_tmp: &'a str,
    f_tmp: &'a str,
    p_tmp: &'a str,
    flip: bool,
    lbl: &'a str,
}

/// Cooperative coalesced loader: loads `w[c0..c0+32, 0..49]` into `smem_w[tap*32 + c_loc]`.
/// When `flip == true`, stores into `smem_w[(48 - tap)*32 + c_loc]` for transposed backward `dX`!
fn emit_load_smem_w_49x32(cfg: SmemWLoad<'_>, out: &mut String) {
    let SmemWLoad {
        tid,
        c0,
        c_dim,
        w_ptr,
        smem_w_ptr,
        u_tmps: [r_idx, r_cloc, r_tap, r_tmp],
        rd_tmp,
        f_tmp,
        p_tmp,
        flip,
        lbl,
    } = cfg;
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(out, "    mov.u32 {r_idx}, {tid};");
    let _ = writeln!(out, "{lbl}_WL:");
    let _ = writeln!(out, "    setp.lt.u32 {p_tmp}, {r_idx}, 1568;");
    let _ = writeln!(out, "    @!{p_tmp} bra {lbl}_WLD;");
    // Exact magic reciprocal for `/ 49` on 0..1568: M = ceil(2^32 / 49) = 87652394 (0 div/rem!)
    let _ = writeln!(out, "    mul.hi.u32 {r_cloc}, {r_idx}, 87652394;");
    let _ = writeln!(out, "    mul.lo.u32 {r_tmp}, {r_cloc}, 49;");
    let _ = writeln!(out, "    sub.u32 {r_tap}, {r_idx}, {r_tmp};");
    let _ = writeln!(out, "    add.u32 {r_tmp}, {c0}, {r_cloc};");
    let _ = writeln!(out, "    setp.lt.u32 {p_tmp}, {r_tmp}, {c_dim};");
    let _ = writeln!(out, "    mov.f32 {f_tmp}, {zero};");
    let _ = writeln!(out, "    @!{p_tmp} bra {lbl}_WST;");
    let _ = writeln!(out, "    mad.lo.u32 {r_tmp}, {r_tmp}, 49, {r_tap};");
    let _ = writeln!(out, "    mul.wide.u32 {rd_tmp}, {r_tmp}, 4;");
    let _ = writeln!(out, "    add.u64 {rd_tmp}, {w_ptr}, {rd_tmp};");
    let _ = writeln!(out, "    ld.global.f32 {f_tmp}, [{rd_tmp}];");
    let _ = writeln!(out, "{lbl}_WST:");
    if flip {
        let _ = writeln!(out, "    sub.u32 {r_tap}, 48, {r_tap};");
    }
    let _ = writeln!(out, "    shl.b32 {r_tmp}, {r_tap}, 5;");
    let _ = writeln!(out, "    add.u32 {r_tmp}, {r_tmp}, {r_cloc};");
    let _ = writeln!(out, "    mul.wide.u32 {rd_tmp}, {r_tmp}, 4;");
    let _ = writeln!(out, "    add.u64 {rd_tmp}, {smem_w_ptr}, {rd_tmp};");
    let _ = writeln!(out, "    st.shared.f32 [{rd_tmp}], {f_tmp};");
    let _ = writeln!(out, "    add.u32 {r_idx}, {r_idx}, 256;");
    let _ = writeln!(out, "    bra {lbl}_WL;");
    let _ = writeln!(out, "{lbl}_WLD:");
}

/// Standalone Halo-Tiled `4x8` SRAM `7x7` Depthwise Conv2d Forward + Optional Bias (NHWC).
///
/// Grid: `(ceil(W / 8), ceil(H / 4), N * ceil(C / 32))`, Block: `(256, 1, 1)`.
/// Total SRAM: `17,920 + 6,272 = 24,192 B` (`23.6 KiB` -> `2` CTAs/SM, 0 global weight loads!).
fn emit_dwconv7_fwd(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata Standalone 4x8 Halo-Tiled SRAM 7x7 DWConv Forward NHWC (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_convnext_dwconv7_fwd(");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_w,");
    let _ = writeln!(out, "    .param .u64 p_b,");
    let _ = writeln!(out, "    .param .u64 p_y_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_h,");
    let _ = writeln!(out, "    .param .u32 p_w_dim,");
    let _ = writeln!(out, "    .param .u32 p_c,");
    let _ = writeln!(out, "    .param .u32 p_c_tiles,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<9>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<32>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<12>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_halo[17920];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_w[6272];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_w];");
    let _ = writeln!(out, "    ld.param.u64 %rd9, [p_b];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_y_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_h];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_w_dim];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_c];");
    let _ = writeln!(out, "    ld.param.u32 %r4, [p_c_tiles];");
    let _ = writeln!(out, "    ld.param.u32 %r5, [p_is_half];");
    let _ = writeln!(out, "    setp.ne.u32 %p0, %r5, 0;");
    let _ = writeln!(out, "    setp.ne.u64 %p8, %rd9, 0;");

    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.z;");
    let _ = writeln!(out, "    div.u32 %r7, %r6, %r4;"); // n
    let _ = writeln!(out, "    rem.u32 %r8, %r6, %r4;"); // c_tile
    let _ = writeln!(out, "    setp.ge.u32 %p7, %r7, %r0;");
    let _ = writeln!(out, "    @%p7 bra L_CNXDWF_EXIT;");
    let _ = writeln!(out, "    shl.b32 %r8, %r8, 5;"); // c0 = c_tile * 32
    let _ = writeln!(out, "    mov.u32 %r9, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r9, %r9, 2;"); // oh_base
    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r10, %r10, 3;"); // ow_base

    let _ = writeln!(out, "    mov.u32 %r11, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r12, %r11, 5;");
    let _ = writeln!(out, "    and.b32 %r13, %r11, 31;");
    let _ = writeln!(out, "    add.u32 %r14, %r8, %r13;"); // c
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r14, %r3;");

    let _ = writeln!(out, "    mul.lo.u32 %r15, %r7, %r1;"); // n * H
    let _ = writeln!(out, "    mov.u64 %rd3, smem_halo;");
    let _ = writeln!(out, "    mov.u64 %rd8, smem_w;");

    emit_load_smem_w_49x32(
        SmemWLoad {
            tid: "%r11",
            c0: "%r8",
            c_dim: "%r3",
            w_ptr: "%rd1",
            smem_w_ptr: "%rd8",
            u_tmps: ["%r16", "%r17", "%r18", "%r19"],
            rd_tmp: "%rd4",
            f_tmp: "%f0",
            p_tmp: "%p2",
            flip: false,
            lbl: "L_CNXDWF",
        },
        out,
    );

    // Load 140-pixel halo (10x14) of x into smem_halo across all 8 warps!
    let _ = writeln!(out, "    mov.u32 %r16, %r12;");
    let _ = writeln!(out, "L_CNXDWF_HL:");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r16, 140;");
    let _ = writeln!(out, "    @!%p2 bra L_CNXDWF_LOAD_DONE;");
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
    let _ = writeln!(out, "    and.pred %p4, %p4, %p1;");
    let _ = writeln!(out, "    mov.f32 %f0, {zero};");
    let _ = writeln!(out, "    @!%p4 bra L_CNXDWF_LST;");
    let _ = writeln!(out, "    add.u32 %r19, %r15, %r28;");
    let _ = writeln!(out, "    mad.lo.u32 %r19, %r19, %r2, %r29;");
    let _ = writeln!(out, "    mad.lo.u32 %r19, %r19, %r3, %r14;");
    emit_load_elem_f32(
        target,
        "%f0",
        ElemIo {
            ptr: "%rd0",
            idx: "%r19",
            is_half: "%p0",
            tmp_rd: "%rd4",
            tmp_rh: "%rh0",
        },
        "L_CNXDWF_LD",
        out,
    );
    let _ = writeln!(out, "L_CNXDWF_LST:");
    let _ = writeln!(out, "    shl.b32 %r20, %r16, 5;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, %r13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd3, %rd4;");
    let _ = writeln!(out, "    st.shared.f32 [%rd4], %f0;");
    let _ = writeln!(out, "    add.u32 %r16, %r16, 8;");
    let _ = writeln!(out, "    bra L_CNXDWF_HL;");

    let _ = writeln!(out, "L_CNXDWF_LOAD_DONE:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    @!%p1 bra L_CNXDWF_EXIT;");

    let _ = writeln!(out, "    shr.u32 %r21, %r12, 1;");
    let _ = writeln!(out, "    and.b32 %r22, %r12, 1;");
    let _ = writeln!(out, "    shl.b32 %r22, %r22, 2;");
    let _ = writeln!(out, "    add.u32 %r23, %r9, %r21;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r23, %r1;");
    let _ = writeln!(out, "    @!%p2 bra L_CNXDWF_EXIT;");

    // Initialize 4 horizontal pixel accumulators to optional bias b[c] (or 0.0):
    let _ = writeln!(out, "    mov.f32 %f10, {zero};");
    let _ = writeln!(out, "    @!%p8 bra L_CNXDWF_NOBIAS;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd9, %rd4;");
    let _ = writeln!(out, "    ld.global.f32 %f10, [%rd4];");
    let _ = writeln!(out, "L_CNXDWF_NOBIAS:");
    let _ = writeln!(out, "    mov.f32 %f1, %f10;");
    let _ = writeln!(out, "    mov.f32 %f2, %f10;");
    let _ = writeln!(out, "    mov.f32 %f3, %f10;");
    let _ = writeln!(out, "    mov.f32 %f4, %f10;");

    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r13, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd8, %rd5;");
    let _ = writeln!(out, "    mov.u32 %r25, 0;");
    let _ = writeln!(out, "L_CNXDWF_KH:");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r25, 7;");
    let _ = writeln!(out, "    @!%p5 bra L_CNXDWF_KH_DONE;");
    let _ = writeln!(out, "    add.u32 %r26, %r21, %r25;");
    let _ = writeln!(out, "    mad.lo.u32 %r26, %r26, 14, %r22;");
    let _ = writeln!(out, "    shl.b32 %r26, %r26, 5;");
    let _ = writeln!(out, "    add.u32 %r26, %r26, %r13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r26, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd3, %rd6;");
    let _ = writeln!(out, "    ld.shared.f32 %f5, [%rd6];");
    let _ = writeln!(out, "    ld.shared.f32 %f6, [%rd6+128];");
    let _ = writeln!(out, "    ld.shared.f32 %f7, [%rd6+256];");
    for rw in 0_u32..7 {
        let r0 = 5 + (rw % 4);
        let r1 = 5 + ((rw + 1) % 4);
        let r2 = 5 + ((rw + 2) % 4);
        let r3 = 5 + ((rw + 3) % 4);
        let _ = writeln!(out, "    ld.shared.f32 %f{r3}, [%rd6+{}];", (rw + 3) * 128);
        let _ = writeln!(out, "    ld.shared.f32 %f9, [%rd5+{}];", rw * 128);
        let _ = writeln!(out, "    fma.rn.f32 %f1, %f{r0}, %f9, %f1;");
        let _ = writeln!(out, "    fma.rn.f32 %f2, %f{r1}, %f9, %f2;");
        let _ = writeln!(out, "    fma.rn.f32 %f3, %f{r2}, %f9, %f3;");
        let _ = writeln!(out, "    fma.rn.f32 %f4, %f{r3}, %f9, %f4;");
    }
    let _ = writeln!(out, "    add.u64 %rd5, %rd5, 896;");
    let _ = writeln!(out, "    add.u32 %r25, %r25, 1;");
    let _ = writeln!(out, "    bra L_CNXDWF_KH;");

    let _ = writeln!(out, "L_CNXDWF_KH_DONE:");
    let _ = writeln!(out, "    add.u32 %r24, %r10, %r22;");
    let _ = writeln!(out, "    add.u32 %r26, %r15, %r23;");
    let _ = writeln!(out, "    mul.lo.u32 %r26, %r26, %r2;");
    for p in 0_u32..4 {
        let acc_f = 1 + p;
        let _ = writeln!(out, "    add.u32 %r27, %r24, {p};");
        let _ = writeln!(out, "    setp.lt.u32 %p4, %r27, %r2;");
        let _ = writeln!(out, "    @!%p4 bra L_CNXDWF_STD_{p};");
        let _ = writeln!(out, "    add.u32 %r30, %r26, %r27;");
        let _ = writeln!(out, "    mad.lo.u32 %r30, %r30, %r3, %r14;");
        emit_store_elem_f32(
            target,
            &format!("%f{acc_f}"),
            ElemIo {
                ptr: "%rd2",
                idx: "%r30",
                is_half: "%p0",
                tmp_rd: "%rd6",
                tmp_rh: "%rh0",
            },
            &format!("L_CNXDWF_ST_{p}"),
            out,
        );
        let _ = writeln!(out, "L_CNXDWF_STD_{p}:");
    }

    let _ = writeln!(out, "L_CNXDWF_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Fused Halo-Tiled `4x8` SRAM `7x7` Depthwise Conv2d + Exact 2-Pass LayerNorm Forward (NHWC).
///
/// Grid: `(ceil(W / 8), ceil(H / 4), N)`, Block: `(256, 1, 1)` = `8` warps (`4` adjacent pixels/warp!).
/// - `smem_halo`: `10 * 14 * 32 * 4 = 17,920 B` (`2.3x` less halo traffic than `2x4`!).
/// - `smem_w`: `49 * 32 * 4 = 6,272 B` (coalesced weight load ONCE per 32-ch chunk, `4x` register reuse!).
/// - Register-resident `DWConv -> LayerNorm` (`%fd0..15`) for `C <= 128` (`0 B` `smem_dw`, `2` CTAs/SM!).
///
/// Total SRAM = `24,192 B` (`23.6 KiB`, fits `2` active CTAs/SM on default `48 KiB` carveout!).
fn emit_dwconv7_ln_fwd(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M41 Roofline 4x8 Halo-Tiled SRAM 7x7 DWConv + LayerNorm Fwd NHWC (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_convnext_dwconv7_ln_fwd(");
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
    let _ = writeln!(out, "    .param .f32 p_eps,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<12>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<36>;");
    let _ = writeln!(out, "    .reg .u64 %rd<16>;");
    let _ = writeln!(out, "    .reg .f32 %f<20>;");
    let _ = writeln!(out, "    .reg .f32 %fd<16>;");
    // 17,920 + 6,272 = 24,192 B (23.6 KiB -> 2 CTAs/SM on default 48 KiB carveout = 2x occupancy!)
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_halo[17920];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_w[6272];");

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
    let _ = writeln!(out, "    ld.param.u32 %r4, [p_is_half];");

    let _ = writeln!(out, "    setp.ne.u32 %p0, %r4, 0;"); // is_half
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd2, 0;"); // has_bias
    let _ = writeln!(out, "    setp.le.u32 %p2, %r3, 128;"); // use_reg_dw (0 smem_dw!)

    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.z;"); // n
    let _ = writeln!(out, "    setp.ge.u32 %p9, %r5, %r0;");
    let _ = writeln!(out, "    @%p9 bra L_CNXF_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, 2;"); // oh_base = ctaid.y * 4
    let _ = writeln!(out, "    mov.u32 %r7, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r7, %r7, 3;"); // ow_base = ctaid.x * 8
    let _ = writeln!(out, "    mov.u32 %r8, %tid.x;"); // 0..255
    let _ = writeln!(out, "    shr.u32 %r9, %r8, 5;"); // warp 0..7
    let _ = writeln!(out, "    and.b32 %r10, %r8, 31;"); // lane 0..31

    // Warp %r9 owns 4 horizontally adjacent pixels: oh = warp >> 1 (0..3), ow0 = (warp & 1) * 4 (0 or 4)
    let _ = writeln!(out, "    shr.u32 %r11, %r9, 1;"); // oh (0..3)
    let _ = writeln!(out, "    and.b32 %r12, %r9, 1;");
    let _ = writeln!(out, "    shl.b32 %r12, %r12, 2;"); // ow0 (0 or 4)
    let _ = writeln!(out, "    add.u32 %r13, %r6, %r11;"); // gh
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r13, %r1;"); // gh_valid
    let _ = writeln!(out, "    add.u32 %r14, %r7, %r12;"); // gw0

    let _ = writeln!(out, "    mul.lo.u32 %r15, %r5, %r1;"); // n * H
    let _ = writeln!(out, "    add.u32 %r16, %r15, %r13;");
    let _ = writeln!(out, "    mad.lo.u32 %r16, %r16, %r2, %r14;"); // pix0_lin = (n*H + gh)*W + gw0
    let _ = writeln!(out, "    mul.lo.u32 %r17, %r16, %r3;"); // pix0_elem_base = pix0_lin * C

    let _ = writeln!(out, "    mov.u64 %rd8, smem_halo;");
    let _ = writeln!(out, "    mov.u64 %rd14, smem_w;");
    // 4 running sums across C for pixels ow0+0..3!
    let _ = writeln!(out, "    mov.f32 %f1, {zero};");
    let _ = writeln!(out, "    mov.f32 %f2, {zero};");
    let _ = writeln!(out, "    mov.f32 %f3, {zero};");
    let _ = writeln!(out, "    mov.f32 %f4, {zero};");

    // ---- PASS 1: Channel-chunked (32 ch/iter) 4x8 Halo-Tiled 7x7 DWConv ----
    let _ = writeln!(out, "    mov.u32 %r19, 0;"); // c0 = 0
    let _ = writeln!(out, "    mov.u32 %r32, 0;"); // c_iter = 0..3
    let _ = writeln!(out, "L_CNXF_C0:");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r19, %r3;");
    let _ = writeln!(out, "    @!%p5 bra L_CNXF_LN;");
    let _ = writeln!(out, "    add.u32 %r20, %r19, %r10;"); // c = c0 + lane
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r20, %r3;"); // c_valid

    // 1a. Coalesced load of w[c0..c0+31, 0..48] into smem_w[tap*32 + c_loc]
    emit_load_smem_w_49x32(
        SmemWLoad {
            tid: "%r8",
            c0: "%r19",
            c_dim: "%r3",
            w_ptr: "%rd1",
            smem_w_ptr: "%rd14",
            u_tmps: ["%r21", "%r22", "%r23", "%r24"],
            rd_tmp: "%rd10",
            f_tmp: "%f5",
            p_tmp: "%p6",
            flip: false,
            lbl: "L_CNXF",
        },
        out,
    );

    // 1b. Load-balanced 10x14=140 halo load across all 8 warps (17-18 pixels/warp instead of 28!)
    let _ = writeln!(out, "    mov.u32 %r21, %r9;"); // idx = warp, warp+8, ... < 140
    let _ = writeln!(out, "L_CNXF_HL:");
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r21, 140;");
    let _ = writeln!(out, "    @!%p6 bra L_CNXF_LOAD_DONE;");
    // Exact magic / 14 on 0..139: M = ceil(2^32 / 14) = 306783379
    let _ = writeln!(out, "    mul.hi.u32 %r22, %r21, 306783379;"); // hr
    let _ = writeln!(out, "    mul.lo.u32 %r24, %r22, 14;");
    let _ = writeln!(out, "    sub.u32 %r23, %r21, %r24;"); // hs
    let _ = writeln!(out, "    add.u32 %r28, %r6, %r22;");
    let _ = writeln!(out, "    sub.u32 %r28, %r28, 3;"); // in_h
    let _ = writeln!(out, "    add.u32 %r29, %r7, %r23;");
    let _ = writeln!(out, "    sub.u32 %r29, %r29, 3;"); // in_w
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r28, %r1;");
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r29, %r2;");
    let _ = writeln!(out, "    and.pred %p6, %p6, %p4;");
    let _ = writeln!(out, "    and.pred %p6, %p6, %p5;");
    let _ = writeln!(out, "    mov.f32 %f5, {zero};");
    let _ = writeln!(out, "    @!%p6 bra L_CNXF_LST;");
    let _ = writeln!(out, "    add.u32 %r18, %r15, %r28;");
    let _ = writeln!(out, "    mad.lo.u32 %r18, %r18, %r2, %r29;");
    let _ = writeln!(out, "    mad.lo.u32 %r18, %r18, %r3, %r20;");
    emit_load_elem_f32(
        target,
        "%f5",
        ElemIo {
            ptr: "%rd0",
            idx: "%r18",
            is_half: "%p0",
            tmp_rd: "%rd10",
            tmp_rh: "%rh0",
        },
        "L_CNXF_LX",
        out,
    );
    let _ = writeln!(out, "L_CNXF_LST:");
    let _ = writeln!(out, "    shl.b32 %r24, %r21, 5;");
    let _ = writeln!(out, "    add.u32 %r24, %r24, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r24, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd8, %rd10;");
    let _ = writeln!(out, "    st.shared.f32 [%rd10], %f5;");
    let _ = writeln!(out, "    add.u32 %r21, %r21, 8;");
    let _ = writeln!(out, "    bra L_CNXF_HL;");

    let _ = writeln!(out, "L_CNXF_LOAD_DONE:");
    let _ = writeln!(out, "    bar.sync 0;");

    // 1c. Compute 4 adjacent pixels (ow0 + 0..3) simultaneously with 4x weight reuse from smem_w!
    let _ = writeln!(out, "    and.pred %p6, %p3, %p5;");
    let _ = writeln!(out, "    @!%p6 bra L_CNXF_C0_NEXT;");

    let _ = writeln!(out, "    mov.f32 %f6, {zero};");
    let _ = writeln!(out, "    @!%p1 bra L_CNXF_NOB;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd2, %rd10;");
    let _ = writeln!(out, "    ld.global.f32 %f6, [%rd10];");
    let _ = writeln!(out, "L_CNXF_NOB:");
    let _ = writeln!(out, "    mov.f32 %f7, %f6;"); // acc0
    let _ = writeln!(out, "    mov.f32 %f8, %f6;"); // acc1
    let _ = writeln!(out, "    mov.f32 %f9, %f6;"); // acc2
    let _ = writeln!(out, "    mov.f32 %f10, %f6;"); // acc3

    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r10, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd14, %rd11;"); // &smem_w[0, lane]
    let _ = writeln!(out, "    mov.u32 %r25, 0;"); // kh = 0..7
    let _ = writeln!(out, "L_CNXF_KH:");
    let _ = writeln!(out, "    setp.lt.u32 %p7, %r25, 7;");
    let _ = writeln!(out, "    @!%p7 bra L_CNXF_KH_DONE;");
    let _ = writeln!(out, "    add.u32 %r26, %r11, %r25;"); // oh + kh
    let _ = writeln!(out, "    mad.lo.u32 %r26, %r26, 14, %r12;"); // (oh+kh)*14 + ow0
    let _ = writeln!(out, "    shl.b32 %r26, %r26, 5;");
    let _ = writeln!(out, "    add.u32 %r26, %r26, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r26, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd8, %rd12;"); // &smem_halo[oh+kh, ow0, lane]
    let _ = writeln!(out, "    ld.shared.f32 %f11, [%rd12];");
    let _ = writeln!(out, "    ld.shared.f32 %f12, [%rd12+128];");
    let _ = writeln!(out, "    ld.shared.f32 %f13, [%rd12+256];");
    for kw in 0_u32..7 {
        let r0 = 11 + (kw % 4);
        let r1 = 11 + ((kw + 1) % 4);
        let r2 = 11 + ((kw + 2) % 4);
        let r3 = 11 + ((kw + 3) % 4);
        let _ = writeln!(out, "    ld.shared.f32 %f{r3}, [%rd12+{}];", (kw + 3) * 128);
        let _ = writeln!(out, "    ld.shared.f32 %f15, [%rd11+{}];", kw * 128);
        let _ = writeln!(out, "    fma.rn.f32 %f7, %f{r0}, %f15, %f7;");
        let _ = writeln!(out, "    fma.rn.f32 %f8, %f{r1}, %f15, %f8;");
        let _ = writeln!(out, "    fma.rn.f32 %f9, %f{r2}, %f15, %f9;");
        let _ = writeln!(out, "    fma.rn.f32 %f10, %f{r3}, %f15, %f10;");
    }
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, 896;");
    let _ = writeln!(out, "    add.u32 %r25, %r25, 1;");
    let _ = writeln!(out, "    bra L_CNXF_KH;");

    let _ = writeln!(out, "L_CNXF_KH_DONE:");
    // Save 4 pixels into registers %fd<16> (if C <= 128 -> ZERO smem_dw!) or y_out (if C > 128)
    for p in 0_u32..4 {
        let acc_f = 7 + p;
        let sum_f = 1 + p;
        let _ = writeln!(out, "    add.u32 %r27, %r14, {p};");
        let _ = writeln!(out, "    setp.lt.u32 %p7, %r27, %r2;");
        let _ = writeln!(out, "    @%p7 add.f32 %f{sum_f}, %f{sum_f}, %f{acc_f};");
    }
    let _ = writeln!(out, "    @!%p2 bra L_CNXF_ST_HBM;");
    for k in 0_u32..4 {
        let _ = writeln!(out, "    setp.eq.u32 %p8, %r32, {k};");
        for p in 0_u32..4 {
            let _ = writeln!(out, "    @%p8 mov.f32 %fd{}, %f{};", k * 4 + p, 7 + p);
        }
    }
    let _ = writeln!(out, "    bra L_CNXF_C0_NEXT;");

    let _ = writeln!(out, "L_CNXF_ST_HBM:");
    for p in 0_u32..4 {
        let acc_f = 7 + p;
        let _ = writeln!(out, "    add.u32 %r27, %r14, {p};");
        let _ = writeln!(out, "    setp.lt.u32 %p7, %r27, %r2;");
        let _ = writeln!(out, "    @!%p7 bra L_CNXF_ST_DONE_{p};");
        let _ = writeln!(out, "    mad.lo.u32 %r28, {p}, %r3, %r17;");
        let _ = writeln!(out, "    add.u32 %r28, %r28, %r20;");
        emit_store_elem_f32(
            target,
            &format!("%f{acc_f}"),
            ElemIo {
                ptr: "%rd5",
                idx: "%r28",
                is_half: "%p0",
                tmp_rd: "%rd10",
                tmp_rh: "%rh0",
            },
            &format!("L_CNXF_STTMP_{p}"),
            out,
        );
        let _ = writeln!(out, "L_CNXF_ST_DONE_{p}:");
    }

    let _ = writeln!(out, "L_CNXF_C0_NEXT:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r19, %r19, 32;");
    let _ = writeln!(out, "    add.u32 %r32, %r32, 1;");
    let _ = writeln!(out, "    bra L_CNXF_C0;");

    // ---- PASS 2: Register-Resident Exact 2-Pass LayerNorm over the 4 pixels! ----
    let _ = writeln!(out, "L_CNXF_LN:");
    let _ = writeln!(out, "    @!%p3 bra L_CNXF_EXIT;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f16, %r3;"); // (f32)C
    for p in 0_u32..4 {
        let sum_f = 1 + p;
        let _ = writeln!(out, "    add.u32 %r27, %r14, {p};");
        let _ = writeln!(out, "    setp.lt.u32 %p7, %r27, %r2;");
        let _ = writeln!(out, "    @!%p7 bra L_CNXF_LN_P_DONE_{p};");
        for off in [16_u32, 8, 4, 2, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %f15, %f{sum_f}, {off}, 31, 0xffffffff;"
            );
            let _ = writeln!(out, "    add.f32 %f{sum_f}, %f{sum_f}, %f15;");
        }
        let _ = writeln!(out, "    div.rn.f32 %f17, %f{sum_f}, %f16;"); // mean
        let _ = writeln!(out, "    mov.f32 %f18, {zero};"); // var_sum
        let _ = writeln!(out, "    mad.lo.u32 %r29, {p}, %r3, %r17;"); // global pixel elem base

        // Pass 2a: Exact variance — fast register unroll when C <= 128!
        let _ = writeln!(out, "    @!%p2 bra L_CNXF_VH_{p};");
        for k in 0_u32..4 {
            let fd = k * 4 + p;
            let _ = writeln!(out, "    add.u32 %r19, %r10, {};", k * 32);
            let _ = writeln!(out, "    setp.lt.u32 %p5, %r19, %r3;");
            let _ = writeln!(out, "    sub.f32 %f5, %fd{fd}, %f17;");
            let _ = writeln!(out, "    @%p5 fma.rn.f32 %f18, %f5, %f5, %f18;");
        }
        let _ = writeln!(out, "    bra L_CNXF_VR_{p};");

        let _ = writeln!(out, "L_CNXF_VH_{p}:");
        let _ = writeln!(out, "    mov.u32 %r19, %r10;");
        let _ = writeln!(out, "L_CNXF_VHL_{p}:");
        let _ = writeln!(out, "    setp.lt.u32 %p5, %r19, %r3;");
        let _ = writeln!(out, "    @!%p5 bra L_CNXF_VR_{p};");
        let _ = writeln!(out, "    add.u32 %r30, %r29, %r19;");
        emit_load_elem_f32(
            target,
            "%f5",
            ElemIo {
                ptr: "%rd5",
                idx: "%r30",
                is_half: "%p0",
                tmp_rd: "%rd10",
                tmp_rh: "%rh0",
            },
            &format!("L_CNXF_LV_{p}"),
            out,
        );
        let _ = writeln!(out, "    sub.f32 %f5, %f5, %f17;");
        let _ = writeln!(out, "    fma.rn.f32 %f18, %f5, %f5, %f18;");
        let _ = writeln!(out, "    add.u32 %r19, %r19, 32;");
        let _ = writeln!(out, "    bra L_CNXF_VHL_{p};");

        let _ = writeln!(out, "L_CNXF_VR_{p}:");
        for off in [16_u32, 8, 4, 2, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %f15, %f18, {off}, 31, 0xffffffff;"
            );
            let _ = writeln!(out, "    add.f32 %f18, %f18, %f15;");
        }
        let _ = writeln!(out, "    div.rn.f32 %f18, %f18, %f16;");
        let _ = writeln!(out, "    add.f32 %f18, %f18, %f0;");
        let _ = writeln!(out, "    sqrt.rn.f32 %f18, %f18;");
        let _ = writeln!(out, "    rcp.rn.f32 %f19, %f18;"); // rstd

        let _ = writeln!(out, "    setp.eq.u32 %p5, %r10, 0;");
        let _ = writeln!(out, "    @!%p5 bra L_CNXF_NL_{p};");
        let _ = writeln!(out, "    add.u32 %r31, %r16, {p};");
        let _ = writeln!(out, "    mul.wide.u32 %rd10, %r31, 4;");
        let _ = writeln!(out, "    add.u64 %rd11, %rd6, %rd10;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd7, %rd10;");
        let _ = writeln!(out, "    st.global.f32 [%rd11], %f17;");
        let _ = writeln!(out, "    st.global.f32 [%rd12], %f19;");

        // Pass 2b: Normalize + affine + store y_out — register unroll when C <= 128!
        let _ = writeln!(out, "L_CNXF_NL_{p}:");
        let _ = writeln!(out, "    @!%p2 bra L_CNXF_NH_{p};");
        for k in 0_u32..4 {
            let fd = k * 4 + p;
            let _ = writeln!(out, "    add.u32 %r19, %r10, {};", k * 32);
            let _ = writeln!(out, "    setp.lt.u32 %p5, %r19, %r3;");
            let _ = writeln!(out, "    @!%p5 bra L_CNXF_RN_{p}_{k};");
            let _ = writeln!(out, "    mul.wide.u32 %rd10, %r19, 4;");
            let _ = writeln!(out, "    add.u64 %rd11, %rd3, %rd10;");
            let _ = writeln!(out, "    add.u64 %rd12, %rd4, %rd10;");
            let _ = writeln!(out, "    ld.global.f32 %f11, [%rd11];");
            let _ = writeln!(out, "    ld.global.f32 %f12, [%rd12];");
            let _ = writeln!(out, "    sub.f32 %f5, %fd{fd}, %f17;");
            let _ = writeln!(out, "    mul.f32 %f5, %f5, %f19;");
            let _ = writeln!(out, "    fma.rn.f32 %f5, %f5, %f11, %f12;");
            let _ = writeln!(out, "    add.u32 %r30, %r29, %r19;");
            emit_store_elem_f32(
                target,
                "%f5",
                ElemIo {
                    ptr: "%rd5",
                    idx: "%r30",
                    is_half: "%p0",
                    tmp_rd: "%rd10",
                    tmp_rh: "%rh0",
                },
                &format!("L_CNXF_STR_{p}_{k}"),
                out,
            );
            let _ = writeln!(out, "L_CNXF_RN_{p}_{k}:");
        }
        let _ = writeln!(out, "    bra L_CNXF_LN_P_DONE_{p};");

        let _ = writeln!(out, "L_CNXF_NH_{p}:");
        let _ = writeln!(out, "    mov.u32 %r19, %r10;");
        let _ = writeln!(out, "L_CNXF_NLOOP_{p}:");
        let _ = writeln!(out, "    setp.lt.u32 %p5, %r19, %r3;");
        let _ = writeln!(out, "    @!%p5 bra L_CNXF_LN_P_DONE_{p};");
        let _ = writeln!(out, "    add.u32 %r30, %r29, %r19;");
        emit_load_elem_f32(
            target,
            "%f5",
            ElemIo {
                ptr: "%rd5",
                idx: "%r30",
                is_half: "%p0",
                tmp_rd: "%rd10",
                tmp_rh: "%rh0",
            },
            &format!("L_CNXF_LN2_{p}"),
            out,
        );
        let _ = writeln!(out, "    mul.wide.u32 %rd10, %r19, 4;");
        let _ = writeln!(out, "    add.u64 %rd11, %rd3, %rd10;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd4, %rd10;");
        let _ = writeln!(out, "    ld.global.f32 %f11, [%rd11];");
        let _ = writeln!(out, "    ld.global.f32 %f12, [%rd12];");
        let _ = writeln!(out, "    sub.f32 %f5, %f5, %f17;");
        let _ = writeln!(out, "    mul.f32 %f5, %f5, %f19;");
        let _ = writeln!(out, "    fma.rn.f32 %f5, %f5, %f11, %f12;");
        let _ = writeln!(out, "    add.u32 %r30, %r29, %r19;");
        emit_store_elem_f32(
            target,
            "%f5",
            ElemIo {
                ptr: "%rd5",
                idx: "%r30",
                is_half: "%p0",
                tmp_rd: "%rd10",
                tmp_rh: "%rh0",
            },
            &format!("L_CNXF_STY_{p}"),
            out,
        );
        let _ = writeln!(out, "    add.u32 %r19, %r19, 32;");
        let _ = writeln!(out, "    bra L_CNXF_NLOOP_{p};");
        let _ = writeln!(out, "L_CNXF_LN_P_DONE_{p}:");
    }

    let _ = writeln!(out, "L_CNXF_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Fused Roofline `4x8` Backward Prep: Recomputes `7x7` DWConv in SRAM + Exact LN Backward (`d_dw`, `dgamma`, `dbeta`).
///
/// Grid: `(ceil(W / 8), ceil(H / 4), N)`, Block: `(256, 1, 1)` (`4` pixels/warp -> `4x` weight reuse + `4x` fewer atomics!).
fn emit_dwconv7_ln_bwd_prep(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M41 Roofline 4x8 7x7 DWConv Recompute + LayerNorm Backward (target={})",
        target.sm_str()
    );
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_convnext_dwconv7_ln_bwd_prep("
    );
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_w,");
    let _ = writeln!(out, "    .param .u64 p_b,");
    let _ = writeln!(out, "    .param .u64 p_dy,");
    let _ = writeln!(out, "    .param .u64 p_gamma,");
    let _ = writeln!(out, "    .param .u64 p_mean,");
    let _ = writeln!(out, "    .param .u64 p_rstd,");
    let _ = writeln!(out, "    .param .u64 p_d_dw_out,");
    let _ = writeln!(out, "    .param .u64 p_dgamma_out,");
    let _ = writeln!(out, "    .param .u64 p_dbeta_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_h,");
    let _ = writeln!(out, "    .param .u32 p_w_dim,");
    let _ = writeln!(out, "    .param .u32 p_c,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<12>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<36>;");
    let _ = writeln!(out, "    .reg .u64 %rd<16>;");
    let _ = writeln!(out, "    .reg .f32 %f<32>;");
    let _ = writeln!(out, "    .reg .f32 %fx<16>;");
    // 17,920 + 6,272 = 24,192 B (23.6 KiB -> 2 CTAs/SM on default 48 KiB carveout = 2x occupancy!)
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_halo[17920];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_w[6272];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_w];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_b];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_dy];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_gamma];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_mean];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_rstd];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_d_dw_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_dgamma_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd9, [p_dbeta_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_h];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_w_dim];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_c];");
    let _ = writeln!(out, "    ld.param.u32 %r4, [p_is_half];");

    let _ = writeln!(out, "    setp.ne.u32 %p0, %r4, 0;");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd2, 0;");
    let _ = writeln!(out, "    setp.le.u32 %p2, %r3, 128;"); // register-resident x_hat!

    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.z;");
    let _ = writeln!(out, "    setp.ge.u32 %p9, %r5, %r0;");
    let _ = writeln!(out, "    @%p9 bra L_CNXBP_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, 2;"); // oh_base
    let _ = writeln!(out, "    mov.u32 %r7, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r7, %r7, 3;"); // ow_base
    let _ = writeln!(out, "    mov.u32 %r8, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r9, %r8, 5;"); // warp 0..7
    let _ = writeln!(out, "    and.b32 %r10, %r8, 31;"); // lane 0..31
    let _ = writeln!(out, "    shr.u32 %r11, %r9, 1;"); // oh 0..3
    let _ = writeln!(out, "    and.b32 %r12, %r9, 1;");
    let _ = writeln!(out, "    shl.b32 %r12, %r12, 2;"); // ow0 0 or 4
    let _ = writeln!(out, "    add.u32 %r13, %r6, %r11;"); // gh
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r13, %r1;"); // gh_valid
    let _ = writeln!(out, "    add.u32 %r14, %r7, %r12;"); // gw0

    let _ = writeln!(out, "    mul.lo.u32 %r15, %r5, %r1;");
    let _ = writeln!(out, "    add.u32 %r16, %r15, %r13;");
    let _ = writeln!(out, "    mad.lo.u32 %r16, %r16, %r2, %r14;"); // pix0_lin
    let _ = writeln!(out, "    mul.lo.u32 %r17, %r16, %r3;"); // pix0_elem_base

    // Preload mean[0..3] (%f0..%f3) and rstd[0..3] (%f4..%f7) for the 4 pixels!
    for p in 0_u32..4 {
        let mf = p;
        let rf = 4 + p;
        let _ = writeln!(out, "    mov.f32 %f{mf}, {zero};");
        let _ = writeln!(out, "    mov.f32 %f{rf}, {zero};");
        let _ = writeln!(out, "    add.u32 %r27, %r14, {p};");
        let _ = writeln!(out, "    setp.lt.u32 %p7, %r27, %r2;");
        let _ = writeln!(out, "    and.pred %p7, %p7, %p3;");
        let _ = writeln!(out, "    @!%p7 bra L_CNXBP_SMR_{p};");
        let _ = writeln!(out, "    add.u32 %r28, %r16, {p};");
        let _ = writeln!(out, "    mul.wide.u32 %rd10, %r28, 4;");
        let _ = writeln!(out, "    add.u64 %rd11, %rd5, %rd10;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd6, %rd10;");
        let _ = writeln!(out, "    ld.global.f32 %f{mf}, [%rd11];");
        let _ = writeln!(out, "    ld.global.f32 %f{rf}, [%rd12];");
        let _ = writeln!(out, "L_CNXBP_SMR_{p}:");
    }

    // dot1[0..3] = %f8..%f11, dot2[0..3] = %f12..%f15
    for k in 8_u32..16 {
        let _ = writeln!(out, "    mov.f32 %f{k}, {zero};");
    }

    let _ = writeln!(out, "    mov.u32 %r19, 0;");
    let _ = writeln!(out, "    mov.u32 %r32, 0;"); // c_iter = 0..3
    let _ = writeln!(out, "L_CNXBP_C0:");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r19, %r3;");
    let _ = writeln!(out, "    @!%p5 bra L_CNXBP_PASS2;");
    let _ = writeln!(out, "    add.u32 %r20, %r19, %r10;"); // c
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r20, %r3;");

    // 1a. Coalesced load of w into smem_w
    let _ = writeln!(out, "    mov.u64 %rd14, smem_w;");
    emit_load_smem_w_49x32(
        SmemWLoad {
            tid: "%r8",
            c0: "%r19",
            c_dim: "%r3",
            w_ptr: "%rd1",
            smem_w_ptr: "%rd14",
            u_tmps: ["%r21", "%r22", "%r23", "%r24"],
            rd_tmp: "%rd10",
            f_tmp: "%f16",
            p_tmp: "%p6",
            flip: false,
            lbl: "L_CNXBP",
        },
        out,
    );

    // 1b. Load-balanced 140-pixel halo load across all 8 warps!
    let _ = writeln!(out, "    mov.u64 %rd13, smem_halo;");
    let _ = writeln!(out, "    mov.u32 %r21, %r9;");
    let _ = writeln!(out, "L_CNXBP_HL:");
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r21, 140;");
    let _ = writeln!(out, "    @!%p6 bra L_CNXBP_LOAD_DONE;");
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
    let _ = writeln!(out, "    and.pred %p6, %p6, %p5;");
    let _ = writeln!(out, "    mov.f32 %f16, {zero};");
    let _ = writeln!(out, "    @!%p6 bra L_CNXBP_LST;");
    let _ = writeln!(out, "    add.u32 %r18, %r15, %r28;");
    let _ = writeln!(out, "    mad.lo.u32 %r18, %r18, %r2, %r29;");
    let _ = writeln!(out, "    mad.lo.u32 %r18, %r18, %r3, %r20;");
    emit_load_elem_f32(
        target,
        "%f16",
        ElemIo {
            ptr: "%rd0",
            idx: "%r18",
            is_half: "%p0",
            tmp_rd: "%rd10",
            tmp_rh: "%rh0",
        },
        "L_CNXBP_LX",
        out,
    );
    let _ = writeln!(out, "L_CNXBP_LST:");
    let _ = writeln!(out, "    shl.b32 %r24, %r21, 5;");
    let _ = writeln!(out, "    add.u32 %r24, %r24, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r24, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd13, %rd10;");
    let _ = writeln!(out, "    st.shared.f32 [%rd10], %f16;");
    let _ = writeln!(out, "    add.u32 %r21, %r21, 8;");
    let _ = writeln!(out, "    bra L_CNXBP_HL;");

    let _ = writeln!(out, "L_CNXBP_LOAD_DONE:");
    let _ = writeln!(out, "    bar.sync 0;");

    // 1c. Recompute 4 pixels with 4x weight reuse from smem_w!
    let _ = writeln!(out, "    mov.f32 %f28, {zero};");
    let _ = writeln!(out, "    mov.f32 %f29, {zero};");
    let _ = writeln!(out, "    and.pred %p6, %p3, %p5;");
    let _ = writeln!(out, "    @!%p6 bra L_CNXBP_REDUCE_GB;");

    let _ = writeln!(out, "    mov.f32 %f16, {zero};");
    let _ = writeln!(out, "    @!%p1 bra L_CNXBP_NOB;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd2, %rd10;");
    let _ = writeln!(out, "    ld.global.f32 %f16, [%rd10];");
    let _ = writeln!(out, "L_CNXBP_NOB:");
    let _ = writeln!(out, "    mov.f32 %f17, %f16;");
    let _ = writeln!(out, "    mov.f32 %f18, %f16;");
    let _ = writeln!(out, "    mov.f32 %f19, %f16;");
    let _ = writeln!(out, "    mov.f32 %f20, %f16;");

    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r10, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd14, %rd11;");
    let _ = writeln!(out, "    mov.u32 %r25, 0;");
    let _ = writeln!(out, "L_CNXBP_KH:");
    let _ = writeln!(out, "    setp.lt.u32 %p7, %r25, 7;");
    let _ = writeln!(out, "    @!%p7 bra L_CNXBP_KH_DONE;");
    let _ = writeln!(out, "    add.u32 %r26, %r11, %r25;");
    let _ = writeln!(out, "    mad.lo.u32 %r26, %r26, 14, %r12;");
    let _ = writeln!(out, "    shl.b32 %r26, %r26, 5;");
    let _ = writeln!(out, "    add.u32 %r26, %r26, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r26, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd13, %rd12;");
    let _ = writeln!(out, "    ld.shared.f32 %f21, [%rd12];");
    let _ = writeln!(out, "    ld.shared.f32 %f22, [%rd12+128];");
    let _ = writeln!(out, "    ld.shared.f32 %f23, [%rd12+256];");
    for kw in 0_u32..7 {
        let r0 = 21 + (kw % 4);
        let r1 = 21 + ((kw + 1) % 4);
        let r2 = 21 + ((kw + 2) % 4);
        let r3 = 21 + ((kw + 3) % 4);
        let _ = writeln!(out, "    ld.shared.f32 %f{r3}, [%rd12+{}];", (kw + 3) * 128);
        let _ = writeln!(out, "    ld.shared.f32 %f25, [%rd11+{}];", kw * 128);
        let _ = writeln!(out, "    fma.rn.f32 %f17, %f{r0}, %f25, %f17;");
        let _ = writeln!(out, "    fma.rn.f32 %f18, %f{r1}, %f25, %f18;");
        let _ = writeln!(out, "    fma.rn.f32 %f19, %f{r2}, %f25, %f19;");
        let _ = writeln!(out, "    fma.rn.f32 %f20, %f{r3}, %f25, %f20;");
    }
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, 896;");
    let _ = writeln!(out, "    add.u32 %r25, %r25, 1;");
    let _ = writeln!(out, "    bra L_CNXBP_KH;");

    let _ = writeln!(out, "L_CNXBP_KH_DONE:");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd4, %rd10;");
    let _ = writeln!(out, "    ld.global.f32 %f26, [%rd10];"); // gamma

    for p in 0_u32..4 {
        let acc_f = 17 + p;
        let mf = p;
        let rf = 4 + p;
        let d1f = 8 + p;
        let d2f = 12 + p;
        let _ = writeln!(out, "    add.u32 %r27, %r14, {p};");
        let _ = writeln!(out, "    setp.lt.u32 %p7, %r27, %r2;");
        let _ = writeln!(out, "    @!%p7 bra L_CNXBP_P_DONE_{p};");
        let _ = writeln!(out, "    sub.f32 %f{acc_f}, %f{acc_f}, %f{mf};");
        let _ = writeln!(out, "    mul.f32 %f{acc_f}, %f{acc_f}, %f{rf};"); // x_hat
        let _ = writeln!(out, "    mad.lo.u32 %r28, {p}, %r3, %r17;");
        let _ = writeln!(out, "    add.u32 %r28, %r28, %r20;");
        emit_load_elem_f32(
            target,
            "%f27",
            ElemIo {
                ptr: "%rd3",
                idx: "%r28",
                is_half: "%p0",
                tmp_rd: "%rd10",
                tmp_rh: "%rh0",
            },
            &format!("L_CNXBP_LDY_{p}"),
            out,
        );
        let _ = writeln!(out, "    mul.f32 %f25, %f27, %f26;");
        let _ = writeln!(out, "    add.f32 %f{d1f}, %f{d1f}, %f25;");
        let _ = writeln!(out, "    fma.rn.f32 %f{d2f}, %f25, %f{acc_f}, %f{d2f};");
        let _ = writeln!(out, "    fma.rn.f32 %f28, %f27, %f{acc_f}, %f28;");
        let _ = writeln!(out, "    add.f32 %f29, %f29, %f27;");
        let _ = writeln!(out, "    @%p2 bra L_CNXBP_P_DONE_{p};");
        let _ = writeln!(out, "    mul.wide.u32 %rd10, %r28, 4;");
        let _ = writeln!(out, "    add.u64 %rd10, %rd7, %rd10;");
        let _ = writeln!(out, "    st.global.f32 [%rd10], %f{acc_f};");
        let _ = writeln!(out, "L_CNXBP_P_DONE_{p}:");
    }
    let _ = writeln!(out, "    @!%p2 bra L_CNXBP_REDUCE_GB;");
    for k in 0_u32..4 {
        let _ = writeln!(out, "    setp.eq.u32 %p8, %r32, {k};");
        for p in 0_u32..4 {
            let _ = writeln!(out, "    @%p8 mov.f32 %fx{}, %f{};", k * 4 + p, 17 + p);
        }
    }

    // Reduce dgamma (%f28) and dbeta (%f29) across the 8 warps via dead smem_halo! (32x fewer atomics!)
    let _ = writeln!(out, "L_CNXBP_REDUCE_GB:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    shl.b32 %r27, %r9, 5;");
    let _ = writeln!(out, "    add.u32 %r27, %r27, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r27, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd13, %rd10;");
    let _ = writeln!(out, "    st.shared.f32 [%rd11], %f28;");
    let _ = writeln!(out, "    st.shared.f32 [%rd11+1024], %f29;");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p6, %r9, 0;");
    let _ = writeln!(out, "    and.pred %p6, %p6, %p5;");
    let _ = writeln!(out, "    @!%p6 bra L_CNXBP_C0_NEXT;");
    let _ = writeln!(out, "    mov.f32 %f28, {zero};");
    let _ = writeln!(out, "    mov.f32 %f29, {zero};");
    for w in 0_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f30, [%rd11+{}];", w * 128);
        let _ = writeln!(out, "    ld.shared.f32 %f31, [%rd11+{}];", 1024 + w * 128);
        let _ = writeln!(out, "    add.f32 %f28, %f28, %f30;");
        let _ = writeln!(out, "    add.f32 %f29, %f29, %f31;");
    }
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd8, %rd10;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd9, %rd10;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd11], %f28;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd12], %f29;");

    let _ = writeln!(out, "L_CNXBP_C0_NEXT:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r19, %r19, 32;");
    let _ = writeln!(out, "    add.u32 %r32, %r32, 1;");
    let _ = writeln!(out, "    bra L_CNXBP_C0;");

    // Pass 2: Register-resident warp-reduce dot1/dot2 + exact FP32 d_dw!
    let _ = writeln!(out, "L_CNXBP_PASS2:");
    let _ = writeln!(out, "    @!%p3 bra L_CNXBP_EXIT;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f30, %r3;");
    let _ = writeln!(out, "    rcp.rn.f32 %f30, %f30;");

    for p in 0_u32..4 {
        let rf = 4 + p;
        let d1f = 8 + p;
        let d2f = 12 + p;
        let _ = writeln!(out, "    add.u32 %r27, %r14, {p};");
        let _ = writeln!(out, "    setp.lt.u32 %p7, %r27, %r2;");
        let _ = writeln!(out, "    @!%p7 bra L_CNXBP_P2_DONE_{p};");
        for off in [16_u32, 8, 4, 2, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %f31, %f{d1f}, {off}, 31, 0xffffffff;"
            );
            let _ = writeln!(out, "    add.f32 %f{d1f}, %f{d1f}, %f31;");
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %f31, %f{d2f}, {off}, 31, 0xffffffff;"
            );
            let _ = writeln!(out, "    add.f32 %f{d2f}, %f{d2f}, %f31;");
        }
        let _ = writeln!(out, "    mul.f32 %f{d1f}, %f{d1f}, %f30;");
        let _ = writeln!(out, "    mul.f32 %f{d2f}, %f{d2f}, %f30;");
        let _ = writeln!(out, "    mad.lo.u32 %r29, {p}, %r3, %r17;");

        let _ = writeln!(out, "    @!%p2 bra L_CNXBP_P2H_{p};");
        for k in 0_u32..4 {
            let fx = k * 4 + p;
            let _ = writeln!(out, "    add.u32 %r19, %r10, {};", k * 32);
            let _ = writeln!(out, "    setp.lt.u32 %p5, %r19, %r3;");
            let _ = writeln!(out, "    @!%p5 bra L_CNXBP_P2R_{p}_{k};");
            let _ = writeln!(out, "    add.u32 %r30, %r29, %r19;");
            emit_load_elem_f32(
                target,
                "%f22",
                ElemIo {
                    ptr: "%rd3",
                    idx: "%r30",
                    is_half: "%p0",
                    tmp_rd: "%rd10",
                    tmp_rh: "%rh0",
                },
                &format!("L_CNXBP_LDR_{p}_{k}"),
                out,
            );
            let _ = writeln!(out, "    mul.wide.u32 %rd10, %r19, 4;");
            let _ = writeln!(out, "    add.u64 %rd10, %rd4, %rd10;");
            let _ = writeln!(out, "    ld.global.f32 %f23, [%rd10];");
            let _ = writeln!(out, "    mul.f32 %f24, %f22, %f23;");
            let _ = writeln!(out, "    fma.rn.f32 %f25, %fx{fx}, %f{d2f}, %f{d1f};");
            let _ = writeln!(out, "    sub.f32 %f24, %f24, %f25;");
            let _ = writeln!(out, "    mul.f32 %f24, %f24, %f{rf};");
            let _ = writeln!(out, "    mul.wide.u32 %rd10, %r30, 4;");
            let _ = writeln!(out, "    add.u64 %rd10, %rd7, %rd10;");
            let _ = writeln!(out, "    st.global.f32 [%rd10], %f24;");
            let _ = writeln!(out, "L_CNXBP_P2R_{p}_{k}:");
        }
        let _ = writeln!(out, "    bra L_CNXBP_P2_DONE_{p};");

        let _ = writeln!(out, "L_CNXBP_P2H_{p}:");
        let _ = writeln!(out, "    mov.u32 %r19, %r10;");
        let _ = writeln!(out, "L_CNXBP_P2L_{p}:");
        let _ = writeln!(out, "    setp.lt.u32 %p5, %r19, %r3;");
        let _ = writeln!(out, "    @!%p5 bra L_CNXBP_P2_DONE_{p};");
        let _ = writeln!(out, "    add.u32 %r30, %r29, %r19;");
        let _ = writeln!(out, "    mul.wide.u32 %rd10, %r30, 4;");
        let _ = writeln!(out, "    add.u64 %rd10, %rd7, %rd10;");
        let _ = writeln!(out, "    ld.global.f32 %f21, [%rd10];");
        emit_load_elem_f32(
            target,
            "%f22",
            ElemIo {
                ptr: "%rd3",
                idx: "%r30",
                is_half: "%p0",
                tmp_rd: "%rd10",
                tmp_rh: "%rh0",
            },
            &format!("L_CNXBP_LDY2_{p}"),
            out,
        );
        let _ = writeln!(out, "    mul.wide.u32 %rd10, %r19, 4;");
        let _ = writeln!(out, "    add.u64 %rd10, %rd4, %rd10;");
        let _ = writeln!(out, "    ld.global.f32 %f23, [%rd10];");
        let _ = writeln!(out, "    mul.f32 %f24, %f22, %f23;");
        let _ = writeln!(out, "    fma.rn.f32 %f25, %f21, %f{d2f}, %f{d1f};");
        let _ = writeln!(out, "    sub.f32 %f24, %f24, %f25;");
        let _ = writeln!(out, "    mul.f32 %f24, %f24, %f{rf};");
        let _ = writeln!(out, "    mul.wide.u32 %rd10, %r30, 4;");
        let _ = writeln!(out, "    add.u64 %rd10, %rd7, %rd10;");
        let _ = writeln!(out, "    st.global.f32 [%rd10], %f24;");
        let _ = writeln!(out, "    add.u32 %r19, %r19, 32;");
        let _ = writeln!(out, "    bra L_CNXBP_P2L_{p};");
        let _ = writeln!(out, "L_CNXBP_P2_DONE_{p}:");
    }

    let _ = writeln!(out, "L_CNXBP_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Halo-Tiled `4x8` SRAM Transposed `7x7` Depthwise Conv Backward `dX` (NHWC, 0 atomics, `smem_w`!).
///
/// Grid: `(ceil(W / 8), ceil(H / 4), N * ceil(C / 32))`, Block: `(256, 1, 1)`.
/// Total SRAM: `17,920 + 6,272 = 24,192 B` (`23.6 KiB` -> `2` CTAs/SM, 0 global weight loads!).
fn emit_dwconv7_bwd_dx(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M41 Roofline 4x8 Halo-Tiled SRAM 7x7 DWConv Backward dX (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_convnext_dwconv7_bwd_dx(");
    let _ = writeln!(out, "    .param .u64 p_d_dw,");
    let _ = writeln!(out, "    .param .u64 p_w,");
    let _ = writeln!(out, "    .param .u64 p_dx_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_h,");
    let _ = writeln!(out, "    .param .u32 p_w_dim,");
    let _ = writeln!(out, "    .param .u32 p_c,");
    let _ = writeln!(out, "    .param .u32 p_c_tiles,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<8>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<32>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<12>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_halo[17920];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_w[6272];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_d_dw];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_w];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_dx_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_h];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_w_dim];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_c];");
    let _ = writeln!(out, "    ld.param.u32 %r4, [p_c_tiles];");
    let _ = writeln!(out, "    ld.param.u32 %r5, [p_is_half];");
    let _ = writeln!(out, "    setp.ne.u32 %p0, %r5, 0;");

    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.z;");
    let _ = writeln!(out, "    div.u32 %r7, %r6, %r4;"); // n
    let _ = writeln!(out, "    rem.u32 %r8, %r6, %r4;"); // c_tile
    let _ = writeln!(out, "    setp.ge.u32 %p7, %r7, %r0;");
    let _ = writeln!(out, "    @%p7 bra L_CNXDX_EXIT;");
    let _ = writeln!(out, "    shl.b32 %r8, %r8, 5;"); // c0 = c_tile * 32
    let _ = writeln!(out, "    mov.u32 %r9, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r9, %r9, 2;"); // oh_base
    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r10, %r10, 3;"); // ow_base

    let _ = writeln!(out, "    mov.u32 %r11, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r12, %r11, 5;"); // warp 0..7
    let _ = writeln!(out, "    and.b32 %r13, %r11, 31;"); // lane 0..31
    let _ = writeln!(out, "    add.u32 %r14, %r8, %r13;"); // c = c0 + lane
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r14, %r3;");

    let _ = writeln!(out, "    mul.lo.u32 %r15, %r7, %r1;"); // n * H
    let _ = writeln!(out, "    mov.u64 %rd3, smem_halo;");
    let _ = writeln!(out, "    mov.u64 %rd8, smem_w;");

    // Coalesced load of flipped w[c0..c0+31, 48 - tap] into smem_w[tap*32 + c_loc]
    emit_load_smem_w_49x32(
        SmemWLoad {
            tid: "%r11",
            c0: "%r8",
            c_dim: "%r3",
            w_ptr: "%rd1",
            smem_w_ptr: "%rd8",
            u_tmps: ["%r16", "%r17", "%r18", "%r19"],
            rd_tmp: "%rd4",
            f_tmp: "%f0",
            p_tmp: "%p2",
            flip: true,
            lbl: "L_CNXDX",
        },
        out,
    );

    // Load-balanced 140-pixel halo of FP32 d_dw across all 8 warps!
    let _ = writeln!(out, "    mov.u32 %r16, %r12;");
    let _ = writeln!(out, "L_CNXDX_HL:");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r16, 140;");
    let _ = writeln!(out, "    @!%p2 bra L_CNXDX_LOAD_DONE;");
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
    let _ = writeln!(out, "    and.pred %p4, %p4, %p1;");
    let _ = writeln!(out, "    mov.f32 %f0, {zero};");
    let _ = writeln!(out, "    @!%p4 bra L_CNXDX_LST;");
    let _ = writeln!(out, "    add.u32 %r19, %r15, %r28;");
    let _ = writeln!(out, "    mad.lo.u32 %r19, %r19, %r2, %r29;");
    let _ = writeln!(out, "    mad.lo.u32 %r19, %r19, %r3, %r14;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r19, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd0, %rd4;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd4];");
    let _ = writeln!(out, "L_CNXDX_LST:");
    let _ = writeln!(out, "    shl.b32 %r20, %r16, 5;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, %r13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd3, %rd4;");
    let _ = writeln!(out, "    st.shared.f32 [%rd4], %f0;");
    let _ = writeln!(out, "    add.u32 %r16, %r16, 8;");
    let _ = writeln!(out, "    bra L_CNXDX_HL;");

    let _ = writeln!(out, "L_CNXDX_LOAD_DONE:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    @!%p1 bra L_CNXDX_EXIT;");

    // Each of the 8 warps computes 4 adjacent horizontal pixels: oh = warp >> 1, ow0 = (warp & 1)*4!
    let _ = writeln!(out, "    shr.u32 %r21, %r12, 1;"); // oh 0..3
    let _ = writeln!(out, "    and.b32 %r22, %r12, 1;");
    let _ = writeln!(out, "    shl.b32 %r22, %r22, 2;"); // ow0 0 or 4
    let _ = writeln!(out, "    add.u32 %r23, %r9, %r21;"); // gh
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r23, %r1;");
    let _ = writeln!(out, "    @!%p2 bra L_CNXDX_EXIT;");

    let _ = writeln!(out, "    mov.f32 %f1, {zero};");
    let _ = writeln!(out, "    mov.f32 %f2, {zero};");
    let _ = writeln!(out, "    mov.f32 %f3, {zero};");
    let _ = writeln!(out, "    mov.f32 %f4, {zero};");

    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r13, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd8, %rd5;"); // &smem_w[0, lane]
    let _ = writeln!(out, "    mov.u32 %r25, 0;");
    let _ = writeln!(out, "L_CNXDX_KH:");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r25, 7;");
    let _ = writeln!(out, "    @!%p5 bra L_CNXDX_KH_DONE;");
    let _ = writeln!(out, "    add.u32 %r26, %r21, %r25;");
    let _ = writeln!(out, "    mad.lo.u32 %r26, %r26, 14, %r22;");
    let _ = writeln!(out, "    shl.b32 %r26, %r26, 5;");
    let _ = writeln!(out, "    add.u32 %r26, %r26, %r13;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r26, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd3, %rd6;");
    let _ = writeln!(out, "    ld.shared.f32 %f5, [%rd6];");
    let _ = writeln!(out, "    ld.shared.f32 %f6, [%rd6+128];");
    let _ = writeln!(out, "    ld.shared.f32 %f7, [%rd6+256];");
    for rw in 0_u32..7 {
        let r0 = 5 + (rw % 4);
        let r1 = 5 + ((rw + 1) % 4);
        let r2 = 5 + ((rw + 2) % 4);
        let r3 = 5 + ((rw + 3) % 4);
        let _ = writeln!(out, "    ld.shared.f32 %f{r3}, [%rd6+{}];", (rw + 3) * 128);
        let _ = writeln!(out, "    ld.shared.f32 %f9, [%rd5+{}];", rw * 128);
        let _ = writeln!(out, "    fma.rn.f32 %f1, %f{r0}, %f9, %f1;");
        let _ = writeln!(out, "    fma.rn.f32 %f2, %f{r1}, %f9, %f2;");
        let _ = writeln!(out, "    fma.rn.f32 %f3, %f{r2}, %f9, %f3;");
        let _ = writeln!(out, "    fma.rn.f32 %f4, %f{r3}, %f9, %f4;");
    }
    let _ = writeln!(out, "    add.u64 %rd5, %rd5, 896;");
    let _ = writeln!(out, "    add.u32 %r25, %r25, 1;");
    let _ = writeln!(out, "    bra L_CNXDX_KH;");

    let _ = writeln!(out, "L_CNXDX_KH_DONE:");
    let _ = writeln!(out, "    add.u32 %r24, %r10, %r22;"); // gw0
    let _ = writeln!(out, "    add.u32 %r26, %r15, %r23;"); // n*H + gh
    let _ = writeln!(out, "    mul.lo.u32 %r26, %r26, %r2;"); // (n*H + gh)*W
    for p in 0_u32..4 {
        let acc_f = 1 + p;
        let _ = writeln!(out, "    add.u32 %r27, %r24, {p};");
        let _ = writeln!(out, "    setp.lt.u32 %p4, %r27, %r2;");
        let _ = writeln!(out, "    @!%p4 bra L_CNXDX_STD_{p};");
        let _ = writeln!(out, "    add.u32 %r30, %r26, %r27;");
        let _ = writeln!(out, "    mad.lo.u32 %r30, %r30, %r3, %r14;");
        emit_store_elem_f32(
            target,
            &format!("%f{acc_f}"),
            ElemIo {
                ptr: "%rd2",
                idx: "%r30",
                is_half: "%p0",
                tmp_rd: "%rd6",
                tmp_rh: "%rh0",
            },
            &format!("L_CNXDX_ST_{p}"),
            out,
        );
        let _ = writeln!(out, "L_CNXDX_STD_{p}:");
    }

    let _ = writeln!(out, "L_CNXDX_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Roofline Sliding-Register `7x7` Depthwise Conv Backward `dW[C, 49]` + `dbias[C]`.
///
/// Grid: `(ceil(C / 32), H, N)`, Block: `(256, 1, 1)` = `8` warps (`kh = 0..6` + warp `7` for `dbias`!).
/// Reads `d_dw` ONCE into `8 KiB` SRAM `smem_dy[64, 32]` (49x less `d_dw` HBM traffic!) and streams
/// each input row `ih = oh + kh - 3` through a 7-register sliding window (`7` FMAs/load, 100% L2!).
fn emit_dwconv7_bwd_dw(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M41 Roofline Sliding-Register 7x7 DWConv Backward dW + dbias (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_convnext_dwconv7_bwd_dw(");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_d_dw,");
    let _ = writeln!(out, "    .param .u64 p_dw_out,");
    let _ = writeln!(out, "    .param .u64 p_db_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_h,");
    let _ = writeln!(out, "    .param .u32 p_w_dim,");
    let _ = writeln!(out, "    .param .u32 p_c,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<8>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<26>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<18>;");
    // 64 pixels * 32 channels * 4 B = 8,192 B SRAM -> 100% occupancy!
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_dy[8192];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_d_dw];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_dw_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_db_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_h];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_w_dim];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_c];");
    let _ = writeln!(out, "    ld.param.u32 %r4, [p_is_half];");
    let _ = writeln!(out, "    setp.ne.u32 %p0, %r4, 0;"); // is_half

    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.x;"); // c_tile
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.y;"); // oh_start
    let _ = writeln!(out, "    mov.u32 %r22, %nctaid.y;"); // oh_stride
    let _ = writeln!(out, "    mov.u32 %r7, %ctaid.z;"); // n (0..N-1)
    let _ = writeln!(out, "    setp.ge.u32 %p7, %r7, %r0;");
    let _ = writeln!(out, "    @%p7 bra L_CNXDW_EXIT;");
    let _ = writeln!(out, "    setp.ge.u32 %p7, %r6, %r1;");
    let _ = writeln!(out, "    @%p7 bra L_CNXDW_EXIT;");

    let _ = writeln!(out, "    mov.u32 %r8, %tid.x;"); // 0..255
    let _ = writeln!(out, "    shr.u32 %r9, %r8, 5;"); // warp 0..7 (0..6 = kh, 7 = dbias)
    let _ = writeln!(out, "    and.b32 %r10, %r8, 31;"); // lane 0..31
    let _ = writeln!(out, "    shl.b32 %r11, %r5, 5;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, %r10;"); // c = c0 + lane
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r11, %r3;"); // c_valid

    let _ = writeln!(out, "    setp.lt.u32 %p2, %r9, 7;"); // is_kh_warp
    let _ = writeln!(out, "    setp.ne.u64 %p3, %rd3, 0;"); // has_bias
    let _ = writeln!(out, "    mul.lo.u32 %r13, %r7, %r1;"); // n * H
    let _ = writeln!(out, "    mov.u64 %rd5, smem_dy;");

    // 7 accumulators %f0..%f6 (warp 7 reuses %f0 for dbias!) accumulated across ALL grid-strided rows!
    for k in 0_u32..7 {
        let _ = writeln!(out, "    mov.f32 %f{k}, {zero};");
    }

    // Outer grid-stride row loop over oh = ctaid.y, ctaid.y + nctaid.y, ... < H (cuts atomics 7x-14x!)
    let _ = writeln!(out, "L_CNXDW_OH:");
    let _ = writeln!(out, "    setp.lt.u32 %p7, %r6, %r1;");
    let _ = writeln!(out, "    @!%p7 bra L_CNXDW_STORE;");
    let _ = writeln!(out, "    add.u32 %r12, %r6, %r9;");
    let _ = writeln!(out, "    sub.u32 %r12, %r12, 3;"); // ih = oh + kh - 3
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r12, %r1;"); // ih_valid
    let _ = writeln!(out, "    and.pred %p4, %p4, %p2;");
    let _ = writeln!(out, "    and.pred %p4, %p4, %p1;"); // kh_active
    let _ = writeln!(out, "    add.u32 %r14, %r13, %r6;");
    let _ = writeln!(out, "    mul.lo.u32 %r14, %r14, %r2;"); // dy_row_base = (n*H + oh)*W
    let _ = writeln!(out, "    add.u32 %r15, %r13, %r12;");
    let _ = writeln!(out, "    mul.lo.u32 %r15, %r15, %r2;"); // x_row_base = (n*H + ih)*W

    // Stream ow in chunks of 64 pixels!
    let _ = writeln!(out, "    mov.u32 %r16, 0;"); // ow0 = 0
    let _ = writeln!(out, "L_CNXDW_CH:");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r16, %r2;");
    let _ = writeln!(out, "    @!%p5 bra L_CNXDW_OH_NEXT;");
    let _ = writeln!(out, "    sub.u32 %r17, %r2, %r16;");
    let _ = writeln!(out, "    min.u32 %r17, %r17, 64;"); // chunk_len

    // All 8 warps cooperatively load chunk_len pixels of d_dw into smem_dy[j*32 + lane]!
    let _ = writeln!(out, "    mov.u32 %r18, %r9;"); // j = warp, warp+8, ...
    let _ = writeln!(out, "L_CNXDW_LDY:");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r18, %r17;");
    let _ = writeln!(out, "    @!%p5 bra L_CNXDW_LDY_DONE;");
    let _ = writeln!(out, "    mov.f32 %f7, {zero};");
    let _ = writeln!(out, "    @!%p1 bra L_CNXDW_STDY;");
    let _ = writeln!(out, "    add.u32 %r19, %r16, %r18;"); // ow
    let _ = writeln!(out, "    add.u32 %r19, %r14, %r19;");
    let _ = writeln!(out, "    mad.lo.u32 %r19, %r19, %r3, %r11;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r19, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd4;");
    let _ = writeln!(out, "    ld.global.f32 %f7, [%rd4];");
    let _ = writeln!(out, "L_CNXDW_STDY:");
    let _ = writeln!(out, "    shl.b32 %r20, %r18, 5;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd5, %rd4;");
    let _ = writeln!(out, "    st.shared.f32 [%rd4], %f7;");
    let _ = writeln!(out, "    add.u32 %r18, %r18, 8;");
    let _ = writeln!(out, "    bra L_CNXDW_LDY;");

    let _ = writeln!(out, "L_CNXDW_LDY_DONE:");
    let _ = writeln!(out, "    bar.sync 0;");

    // Branch: warp 7 -> dbias; warps 0..6 -> sliding 7-register window!
    let _ = writeln!(out, "    @%p2 bra L_CNXDW_KH_WORK;");
    let _ = writeln!(out, "    and.pred %p5, %p3, %p1;");
    let _ = writeln!(out, "    @!%p5 bra L_CNXDW_CH_NEXT;");
    let _ = writeln!(out, "    mov.u32 %r18, 0;");
    let _ = writeln!(out, "L_CNXDW_DB:");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r18, %r17;");
    let _ = writeln!(out, "    @!%p5 bra L_CNXDW_CH_NEXT;");
    let _ = writeln!(out, "    shl.b32 %r20, %r18, 5;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd5, %rd4;");
    let _ = writeln!(out, "    ld.shared.f32 %f7, [%rd4];");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f7;");
    let _ = writeln!(out, "    add.u32 %r18, %r18, 1;");
    let _ = writeln!(out, "    bra L_CNXDW_DB;");

    // Warps 0..6: Preload initial 6 window pixels x0..x5 (%f8..%f13) = X[n, ih, ow0 + k - 3, c]
    let _ = writeln!(out, "L_CNXDW_KH_WORK:");
    let _ = writeln!(out, "    @!%p4 bra L_CNXDW_CH_NEXT;");
    for k in 0_u32..6 {
        let xf = 8 + k;
        let _ = writeln!(out, "    add.u32 %r19, %r16, {k};");
        let _ = writeln!(out, "    sub.u32 %r19, %r19, 3;");
        let _ = writeln!(out, "    setp.lt.u32 %p5, %r19, %r2;");
        let _ = writeln!(out, "    mov.f32 %f{xf}, {zero};");
        let _ = writeln!(out, "    @!%p5 bra L_CNXDW_PRE_{k};");
        let _ = writeln!(out, "    add.u32 %r20, %r15, %r19;");
        let _ = writeln!(out, "    mad.lo.u32 %r20, %r20, %r3, %r11;");
        emit_load_elem_f32(
            target,
            &format!("%f{xf}"),
            ElemIo {
                ptr: "%rd0",
                idx: "%r20",
                is_half: "%p0",
                tmp_rd: "%rd4",
                tmp_rh: "%rh0",
            },
            &format!("L_CNXDW_LP_{k}"),
            out,
        );
        let _ = writeln!(out, "L_CNXDW_PRE_{k}:");
    }

    // Stream j = 0 .. chunk_len: 1 new X load + 1 SRAM dy load -> 7 FMAs in registers!
    let _ = writeln!(out, "    mov.u32 %r18, 0;");
    let _ = writeln!(out, "L_CNXDW_J:");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r18, %r17;");
    let _ = writeln!(out, "    @!%p5 bra L_CNXDW_CH_NEXT;");
    let _ = writeln!(out, "    add.u32 %r19, %r16, %r18;");
    let _ = writeln!(out, "    add.u32 %r19, %r19, 3;"); // iw = ow0 + j + 3
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r19, %r2;");
    let _ = writeln!(out, "    mov.f32 %f14, {zero};");
    let _ = writeln!(out, "    @!%p5 bra L_CNXDW_GOTX;");
    let _ = writeln!(out, "    add.u32 %r20, %r15, %r19;");
    let _ = writeln!(out, "    mad.lo.u32 %r20, %r20, %r3, %r11;");
    emit_load_elem_f32(
        target,
        "%f14",
        ElemIo {
            ptr: "%rd0",
            idx: "%r20",
            is_half: "%p0",
            tmp_rd: "%rd4",
            tmp_rh: "%rh0",
        },
        "L_CNXDW_LXJ",
        out,
    );
    let _ = writeln!(out, "L_CNXDW_GOTX:");
    let _ = writeln!(out, "    shl.b32 %r20, %r18, 5;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, %r10;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd5, %rd4;");
    let _ = writeln!(out, "    ld.shared.f32 %f15, [%rd4];"); // g = d_dw[ow]
    for kw in 0_u32..7 {
        let xf = 8 + kw;
        let _ = writeln!(out, "    fma.rn.f32 %f{kw}, %f{xf}, %f15, %f{kw};");
    }
    // Shift sliding window: x0..x5 <- x1..x6
    for k in 0_u32..6 {
        let _ = writeln!(out, "    mov.f32 %f{}, %f{};", 8 + k, 9 + k);
    }
    let _ = writeln!(out, "    add.u32 %r18, %r18, 1;");
    let _ = writeln!(out, "    bra L_CNXDW_J;");

    let _ = writeln!(out, "L_CNXDW_CH_NEXT:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r16, %r16, 64;");
    let _ = writeln!(out, "    bra L_CNXDW_CH;");

    let _ = writeln!(out, "L_CNXDW_OH_NEXT:");
    let _ = writeln!(out, "    add.u32 %r6, %r6, %r22;");
    let _ = writeln!(out, "    bra L_CNXDW_OH;");

    // Write CTA-accumulated partials ONCE per CTA to global dW[c, kh*7 + kw] and db[c]
    let _ = writeln!(out, "L_CNXDW_STORE:");
    let _ = writeln!(out, "    @%p2 bra L_CNXDW_ST_DW;");
    let _ = writeln!(out, "    and.pred %p5, %p3, %p1;");
    let _ = writeln!(out, "    @!%p5 bra L_CNXDW_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd3, %rd4;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd4], %f0;");
    let _ = writeln!(out, "    bra L_CNXDW_EXIT;");

    let _ = writeln!(out, "L_CNXDW_ST_DW:");
    let _ = writeln!(out, "    @!%p1 bra L_CNXDW_EXIT;");
    let _ = writeln!(out, "    mul.lo.u32 %r21, %r11, 49;");
    let _ = writeln!(out, "    mad.lo.u32 %r21, %r9, 7, %r21;"); // c*49 + kh*7
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r21, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd2, %rd4;");
    for kw in 0_u32..7 {
        let _ = writeln!(out, "    red.global.add.f32 [%rd4+{}], %f{kw};", kw * 4);
    }

    let _ = writeln!(out, "L_CNXDW_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Fused Bias + Tanh-GELU + Spatial L2 Norm (`Gx[n, c] = sqrt(sum_{hw} GELU(x+b)^2 + eps)`).
///
/// Grid: `(ceil(C4 / 32), N, 1)`, Block: `(32, 8, 1)`.
fn emit_gelu_grn_stats(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M41 Fused Bias + Tanh-GELU + GRN Spatial L2 Norm Gx (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_convnext_gelu_grn_stats(");
    let _ = writeln!(out, "    .param .u64 p_x_pre,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_gx_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_hw,");
    let _ = writeln!(out, "    .param .u32 p_c4,");
    let _ = writeln!(out, "    .param .f32 p_eps,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<14>;");
    let _ = writeln!(out, "    .reg .u64 %rd<8>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_s[1024];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x_pre];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_gx_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_hw];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_c4];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_eps];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_is_half];");
    let _ = writeln!(out, "    setp.ne.u32 %p0, %r3, 0;");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd1, 0;");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;"); // n
    let _ = writeln!(out, "    mov.u32 %r6, %tid.x;"); // lane 0..31
    let _ = writeln!(out, "    mov.u32 %r7, %tid.y;"); // warp 0..7
    let _ = writeln!(out, "    shl.b32 %r8, %r4, 5;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, %r6;"); // c
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r8, %r2;");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r5, %r0;");
    let _ = writeln!(out, "    @!%p3 bra L_GRNS_EXIT;");
    let _ = writeln!(out, "    mov.f32 %f2, {zero};"); // sq_sum
    let _ = writeln!(out, "    @!%p2 bra L_GRNS_RED;");

    let _ = writeln!(out, "    mov.f32 %f1, {zero};"); // bias
    let _ = writeln!(out, "    @!%p1 bra L_GRNS_NOB;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd1, %rd3;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd3];");
    let _ = writeln!(out, "L_GRNS_NOB:");

    let _ = writeln!(out, "    mul.lo.u32 %r9, %r5, %r1;"); // n * HW
    let _ = writeln!(out, "    mov.u32 %r10, %r7;"); // p = warp
    let _ = writeln!(out, "L_GRNS_LOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r10, %r1;");
    let _ = writeln!(out, "    @!%p3 bra L_GRNS_RED;");
    let _ = writeln!(out, "    add.u32 %r11, %r9, %r10;");
    let _ = writeln!(out, "    mad.lo.u32 %r11, %r11, %r2, %r8;");
    emit_load_elem_f32(
        target,
        "%f3",
        ElemIo {
            ptr: "%rd0",
            idx: "%r11",
            is_half: "%p0",
            tmp_rd: "%rd3",
            tmp_rh: "%rh0",
        },
        "L_GRNS_LX",
        out,
    );
    let _ = writeln!(out, "    add.f32 %f3, %f3, %f1;"); // u = x_pre + bias
    emit_tanh_gelu_inline("%f3", "%f4", None, ["%f5", "%f6", "%f7", "%f8"], out);
    let _ = writeln!(out, "    fma.rn.f32 %f2, %f4, %f4, %f2;");
    let _ = writeln!(out, "    add.u32 %r10, %r10, 8;");
    let _ = writeln!(out, "    bra L_GRNS_LOOP;");

    let _ = writeln!(out, "L_GRNS_RED:");
    let _ = writeln!(out, "    mov.u64 %rd4, smem_s;");
    let _ = writeln!(out, "    shl.b32 %r12, %r7, 5;");
    let _ = writeln!(out, "    add.u32 %r12, %r12, %r6;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r12, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd4, %rd3;");
    let _ = writeln!(out, "    st.shared.f32 [%rd5], %f2;");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r7, 0;");
    let _ = writeln!(out, "    and.pred %p3, %p3, %p2;");
    let _ = writeln!(out, "    @!%p3 bra L_GRNS_EXIT;");
    let _ = writeln!(out, "    mov.f32 %f2, {zero};");
    for w in 0_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd5+{}];", w * 128);
        let _ = writeln!(out, "    add.f32 %f2, %f2, %f3;");
    }
    let _ = writeln!(out, "    add.f32 %f2, %f2, %f0;");
    let _ = writeln!(out, "    sqrt.rn.f32 %f2, %f2;"); // Gx[n, c] = sqrt(sum(g^2) + eps)
    let _ = writeln!(out, "    mad.lo.u32 %r13, %r5, %r2, %r8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd3, %r13, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd2, %rd3;");
    let _ = writeln!(out, "    st.global.f32 [%rd3], %f2;");

    let _ = writeln!(out, "L_GRNS_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Compute `inv_mean_gx[n] = 1.0 / (mean_c(Gx[n, :]) + eps)` (`Grid=(N, 1, 1)`, `Block=(256, 1, 1)`).
fn emit_grn_inv_mean(out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_rt_convnext_grn_inv_mean(");
    let _ = writeln!(out, "    .param .u64 p_gx,");
    let _ = writeln!(out, "    .param .u64 p_inv_mean_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_c4,");
    let _ = writeln!(out, "    .param .f32 p_eps");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<8>;");
    let _ = writeln!(out, "    .reg .u64 %rd<6>;");
    let _ = writeln!(out, "    .reg .f32 %f<5>;");
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_r[32];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_gx];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_inv_mean_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_c4];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_eps];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_GRNM_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;");
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;");

    let _ = writeln!(out, "    mul.lo.u32 %r6, %r2, %r1;");
    let _ = writeln!(out, "    mov.f32 %f1, {zero};");
    let _ = writeln!(out, "    mov.u32 %r7, %r3;");
    let _ = writeln!(out, "L_GRNM_L:");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r7, %r1;");
    let _ = writeln!(out, "    @!%p1 bra L_GRNM_R;");
    let _ = writeln!(out, "    add.u32 %r0, %r6, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r0, 4;");
    let _ = writeln!(out, "    add.u64 %rd2, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd2];");
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 256;");
    let _ = writeln!(out, "    bra L_GRNM_L;");

    let _ = writeln!(out, "L_GRNM_R:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2, %f1, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    }
    let _ = writeln!(out, "    mov.u64 %rd3, smem_r;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r5, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_GRNM_S;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd3, %rd4;");
    let _ = writeln!(out, "    st.shared.f32 [%rd4], %f1;");
    let _ = writeln!(out, "L_GRNM_S:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r3, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_GRNM_EXIT;");
    let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd3];");
    for w in 1_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd3+{}];", w * 4);
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    }
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f3, %r1;");
    let _ = writeln!(out, "    div.rn.f32 %f1, %f1, %f3;"); // mean(Gx)
    let _ = writeln!(out, "    add.f32 %f1, %f1, %f0;"); // mean(Gx) + eps
    let _ = writeln!(out, "    rcp.rn.f32 %f1, %f1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd4, %rd1, %rd4;");
    let _ = writeln!(out, "    st.global.f32 [%rd4], %f1;");

    let _ = writeln!(out, "L_GRNM_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Fused Bias + Tanh-GELU + GRN Apply (`y = g * (1 + gamma * Gx * inv_mean_gx) + beta`).
///
/// Grid: `(ceil(C4 / 32), ceil(HW / 8), N)`, Block: `(32, 8, 1)`.
fn emit_gelu_grn_apply(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let one = ptx_f32_hex(1.0);
    let _ = writeln!(
        out,
        "// Strata M41 Fused Bias + Tanh-GELU + GRN Apply Fwd (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_convnext_gelu_grn_apply(");
    let _ = writeln!(out, "    .param .u64 p_x_pre,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_gx,");
    let _ = writeln!(out, "    .param .u64 p_inv_mean,");
    let _ = writeln!(out, "    .param .u64 p_gamma,");
    let _ = writeln!(out, "    .param .u64 p_beta,");
    let _ = writeln!(out, "    .param .u64 p_y_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_hw,");
    let _ = writeln!(out, "    .param .u32 p_c4,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<15>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<12>;");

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
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_is_half];");
    let _ = writeln!(out, "    setp.ne.u32 %p0, %r3, 0;");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd1, 0;");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;"); // hw tile of 256 pixels!
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.z;"); // n
    let _ = writeln!(out, "    shl.b32 %r7, %r4, 5;");
    let _ = writeln!(out, "    mov.u32 %r8, %tid.x;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, %r8;"); // c
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r7, %r2;");
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r6, %r0;");
    let _ = writeln!(out, "    and.pred %p2, %p2, %p4;");
    let _ = writeln!(out, "    @!%p2 bra L_GRNA_EXIT;");

    // Load bias, gx[n,c], inv_mean[n], gamma[c], beta[c] ONCE per 256 pixels!
    let _ = writeln!(out, "    mov.f32 %f0, {zero};");
    let _ = writeln!(out, "    @!%p1 bra L_GRNA_NOB;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd7];");
    let _ = writeln!(out, "L_GRNA_NOB:");
    let _ = writeln!(out, "    mad.lo.u32 %r10, %r6, %r2, %r7;"); // n*C4 + c
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r10, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd7];"); // gx
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd7];"); // inv_mean
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd4, %rd7;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd5, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd8];"); // gamma
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd9];"); // beta
    let _ = writeln!(out, "    mul.f32 %f5, %f1, %f2;"); // nx
    let _ = writeln!(out, "    fma.rn.f32 %f5, %f5, %f3, {one};"); // scale

    let _ = writeln!(out, "    shl.b32 %r12, %r5, 8;"); // p_start = ctaid.y * 256
    let _ = writeln!(out, "    add.u32 %r13, %r12, 256;");
    let _ = writeln!(out, "    min.u32 %r13, %r13, %r1;"); // p_end = min(p_start+256, HW)
    let _ = writeln!(out, "    mov.u32 %r8, %tid.y;");
    let _ = writeln!(out, "    add.u32 %r9, %r12, %r8;"); // p = p_start + tid.y
    let _ = writeln!(out, "    mul.lo.u32 %r14, %r6, %r1;"); // n * HW
    let _ = writeln!(out, "L_GRNA_LOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r9, %r13;");
    let _ = writeln!(out, "    @!%p3 bra L_GRNA_EXIT;");
    let _ = writeln!(out, "    add.u32 %r11, %r14, %r9;"); // n*HW + p
    let _ = writeln!(out, "    mad.lo.u32 %r11, %r11, %r2, %r7;"); // elem
    emit_load_elem_f32(
        target,
        "%f6",
        ElemIo {
            ptr: "%rd0",
            idx: "%r11",
            is_half: "%p0",
            tmp_rd: "%rd7",
            tmp_rh: "%rh0",
        },
        "L_GRNA_LX",
        out,
    );
    let _ = writeln!(out, "    add.f32 %f6, %f6, %f0;");
    emit_tanh_gelu_inline("%f6", "%f7", None, ["%f8", "%f9", "%f10", "%f11"], out);
    let _ = writeln!(out, "    fma.rn.f32 %f7, %f7, %f5, %f4;"); // y = g * scale + beta
    emit_store_elem_f32(
        target,
        "%f7",
        ElemIo {
            ptr: "%rd6",
            idx: "%r11",
            is_half: "%p0",
            tmp_rd: "%rd7",
            tmp_rh: "%rh0",
        },
        "L_GRNA_SY",
        out,
    );
    let _ = writeln!(out, "    add.u32 %r9, %r9, 8;");
    let _ = writeln!(out, "    bra L_GRNA_LOOP;");

    let _ = writeln!(out, "L_GRNA_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Fused GRN + GELU Backward Pass 1: computes `a_dot[n, c] = sum_p (dy * g)`, `dgamma[c]`, `dbeta[c]`.
///
/// Grid: `(ceil(C4 / 32), N, 1)`, Block: `(32, 8, 1)`. Caller zeroes `dgamma` and `dbeta`.
fn emit_gelu_grn_bwd_stats(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M41 Fused GRN + GELU Bwd Pass 1 (a_dot, dgamma, dbeta; target={})",
        target.sm_str()
    );
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_convnext_gelu_grn_bwd_stats("
    );
    let _ = writeln!(out, "    .param .u64 p_dy,");
    let _ = writeln!(out, "    .param .u64 p_x_pre,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_gx,");
    let _ = writeln!(out, "    .param .u64 p_inv_mean,");
    let _ = writeln!(out, "    .param .u64 p_adot_out,");
    let _ = writeln!(out, "    .param .u64 p_dgamma_out,");
    let _ = writeln!(out, "    .param .u64 p_dbeta_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_hw,");
    let _ = writeln!(out, "    .param .u32 p_c4,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<14>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<12>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_s[2048];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dy];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_x_pre];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_gx];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_inv_mean];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_adot_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_dgamma_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_dbeta_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_hw];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_c4];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_is_half];");
    let _ = writeln!(out, "    setp.ne.u32 %p0, %r3, 0;");
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd2, 0;");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;"); // n
    let _ = writeln!(out, "    mov.u32 %r6, %tid.x;"); // lane
    let _ = writeln!(out, "    mov.u32 %r7, %tid.y;"); // warp
    let _ = writeln!(out, "    shl.b32 %r8, %r4, 5;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, %r6;"); // c
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r8, %r2;");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r5, %r0;");
    let _ = writeln!(out, "    @!%p3 bra L_GRNBS_EXIT;");
    let _ = writeln!(out, "    mov.f32 %f1, {zero};"); // adot_acc
    let _ = writeln!(out, "    mov.f32 %f2, {zero};"); // dbeta_acc
    let _ = writeln!(out, "    @!%p2 bra L_GRNBS_RED;");

    let _ = writeln!(out, "    mov.f32 %f0, {zero};"); // bias
    let _ = writeln!(out, "    @!%p1 bra L_GRNBS_NOB;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd8];");
    let _ = writeln!(out, "L_GRNBS_NOB:");

    let _ = writeln!(out, "    mul.lo.u32 %r9, %r5, %r1;");
    let _ = writeln!(out, "    mov.u32 %r10, %r7;");
    let _ = writeln!(out, "L_GRNBS_LOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r10, %r1;");
    let _ = writeln!(out, "    @!%p3 bra L_GRNBS_RED;");
    let _ = writeln!(out, "    add.u32 %r11, %r9, %r10;");
    let _ = writeln!(out, "    mad.lo.u32 %r11, %r11, %r2, %r8;");
    emit_load_elem_f32(
        target,
        "%f3",
        ElemIo {
            ptr: "%rd0",
            idx: "%r11",
            is_half: "%p0",
            tmp_rd: "%rd8",
            tmp_rh: "%rh0",
        },
        "L_GRNBS_LDY",
        out,
    );
    emit_load_elem_f32(
        target,
        "%f4",
        ElemIo {
            ptr: "%rd1",
            idx: "%r11",
            is_half: "%p0",
            tmp_rd: "%rd8",
            tmp_rh: "%rh0",
        },
        "L_GRNBS_LX",
        out,
    );
    let _ = writeln!(out, "    add.f32 %f4, %f4, %f0;");
    emit_tanh_gelu_inline("%f4", "%f5", None, ["%f6", "%f7", "%f8", "%f9"], out);
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f3, %f5, %f1;"); // dy * g
    let _ = writeln!(out, "    add.f32 %f2, %f2, %f3;"); // dy
    let _ = writeln!(out, "    add.u32 %r10, %r10, 8;");
    let _ = writeln!(out, "    bra L_GRNBS_LOOP;");

    let _ = writeln!(out, "L_GRNBS_RED:");
    let _ = writeln!(out, "    mov.u64 %rd9, smem_s;");
    let _ = writeln!(out, "    shl.b32 %r12, %r7, 5;");
    let _ = writeln!(out, "    add.u32 %r12, %r12, %r6;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r12, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd9, %rd8;");
    let _ = writeln!(out, "    st.shared.f32 [%rd10], %f1;");
    let _ = writeln!(out, "    st.shared.f32 [%rd10+1024], %f2;");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r7, 0;");
    let _ = writeln!(out, "    and.pred %p3, %p3, %p2;");
    let _ = writeln!(out, "    @!%p3 bra L_GRNBS_EXIT;");
    let _ = writeln!(out, "    mov.f32 %f1, {zero};");
    let _ = writeln!(out, "    mov.f32 %f2, {zero};");
    for w in 0_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f3, [%rd10+{}];", w * 128);
        let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd10+{}];", 1024 + w * 128);
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f3;");
        let _ = writeln!(out, "    add.f32 %f2, %f2, %f4;");
    }
    let _ = writeln!(out, "    mad.lo.u32 %r13, %r5, %r2, %r8;"); // n*C4 + c
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r13, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd5, %rd8;");
    let _ = writeln!(out, "    st.global.f32 [%rd9], %f1;"); // a_dot[n, c]
    // dgamma[c] += a_dot * gx * inv_mean
    let _ = writeln!(out, "    add.u64 %rd9, %rd3, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd9];"); // gx
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd4, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd8];"); // inv_mean
    let _ = writeln!(out, "    mul.f32 %f3, %f3, %f4;"); // nx
    let _ = writeln!(out, "    mul.f32 %f3, %f1, %f3;"); // a_dot * nx
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd6, %rd8;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd7, %rd8;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd9], %f3;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd11], %f2;");

    let _ = writeln!(out, "L_GRNBS_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// GRN Backward Pass 2: `dx_coeff[n, c] = (A[n,c]*gamma[c] - mean_k(A[n,k]*gamma[k]*Nx[n,k])) * inv_mean[n] / Gx[n,c]`.
///
/// Grid: `(N, 1, 1)`, Block: `(256, 1, 1)`.
fn emit_grn_bwd_coeff(out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_rt_convnext_grn_bwd_coeff(");
    let _ = writeln!(out, "    .param .u64 p_adot,");
    let _ = writeln!(out, "    .param .u64 p_gx,");
    let _ = writeln!(out, "    .param .u64 p_inv_mean,");
    let _ = writeln!(out, "    .param .u64 p_gamma,");
    let _ = writeln!(out, "    .param .u64 p_coeff_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_c4");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<9>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .reg .f32 %f<8>;");
    let _ = writeln!(out, "    .shared .align 4 .b8 smem_r[32];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_adot];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_gx];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_inv_mean];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_gamma];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_coeff_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_c4];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;"); // n
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_GRNBC_EXIT;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r4, %r3, 5;");
    let _ = writeln!(out, "    and.b32 %r5, %r3, 31;");

    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd2, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd5];"); // inv_mean[n]

    let _ = writeln!(out, "    mul.lo.u32 %r6, %r2, %r1;"); // n * C4
    let _ = writeln!(out, "    mov.f32 %f1, {zero};"); // sum_k(A*gamma*Nx)
    let _ = writeln!(out, "    mov.u32 %r7, %r3;");
    let _ = writeln!(out, "L_GRNBC_S:");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r7, %r1;");
    let _ = writeln!(out, "    @!%p1 bra L_GRNBC_R;");
    let _ = writeln!(out, "    add.u32 %r8, %r6, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd5;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd6];"); // adot
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd7];"); // gx
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd8];"); // gamma
    let _ = writeln!(out, "    mul.f32 %f2, %f2, %f4;"); // d_nx = adot * gamma
    let _ = writeln!(out, "    mul.f32 %f3, %f3, %f0;"); // nx = gx * inv_mean
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f2, %f3, %f1;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 256;");
    let _ = writeln!(out, "    bra L_GRNBC_S;");

    let _ = writeln!(out, "L_GRNBC_R:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2, %f1, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    }
    let _ = writeln!(out, "    mov.u64 %rd9, smem_r;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r5, 0;");
    let _ = writeln!(out, "    @!%p1 bra L_GRNBC_B1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd9, %rd5;");
    let _ = writeln!(out, "    st.shared.f32 [%rd5], %f1;");
    let _ = writeln!(out, "L_GRNBC_B1:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd9];");
    for w in 1_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd9+{}];", w * 4);
        let _ = writeln!(out, "    add.f32 %f1, %f1, %f2;");
    }
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f5, %r1;");
    let _ = writeln!(out, "    div.rn.f32 %f1, %f1, %f5;"); // S[n] = (1/C4) * sum_k(d_nx * nx)

    let _ = writeln!(out, "    mov.u32 %r7, %r3;");
    let _ = writeln!(out, "L_GRNBC_W:");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r7, %r1;");
    let _ = writeln!(out, "    @!%p1 bra L_GRNBC_EXIT;");
    let _ = writeln!(out, "    add.u32 %r8, %r6, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd5;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd8;");
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd6];"); // adot
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd7];"); // gx
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd8];"); // gamma
    let _ = writeln!(out, "    fma.rn.f32 %f2, %f2, %f4, {zero};"); // d_nx = adot * gamma
    let _ = writeln!(out, "    sub.f32 %f2, %f2, %f1;"); // d_nx - S[n]
    let _ = writeln!(out, "    mul.f32 %f2, %f2, %f0;"); // d_gx = (d_nx - S[n]) * inv_mean
    let _ = writeln!(out, "    div.rn.f32 %f2, %f2, %f3;"); // dx_coeff = d_gx / gx
    let _ = writeln!(out, "    add.u64 %rd6, %rd4, %rd5;");
    let _ = writeln!(out, "    st.global.f32 [%rd6], %f2;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 256;");
    let _ = writeln!(out, "    bra L_GRNBC_W;");

    let _ = writeln!(out, "L_GRNBC_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Fused GRN + GELU Backward Pass 3: exact `dx_pre`, optional `dbias1` reduction, AND optional
/// on-the-fly `y_grn_recompute` output (so `y_grn` is NEVER saved during forward -> 4x less 4C VRAM!).
///
/// Grid: `(ceil(C4 / 32), ceil(HW / 8), N)`, Block: `(32, 8, 1)`.
fn emit_gelu_grn_bwd_dx(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let one = ptx_f32_hex(1.0);
    let _ = writeln!(
        out,
        "// Strata M41 Fused GRN + GELU Bwd Pass 3 (dx_pre + dbias + y_grn recompute; target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_convnext_gelu_grn_bwd_dx(");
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
    let _ = writeln!(out, "    .param .u32 p_c4,");
    let _ = writeln!(out, "    .param .u32 p_is_half");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<7>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<15>;");
    let _ = writeln!(out, "    .reg .f32 %f<17>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_db[1024];");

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
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_is_half];");
    let _ = writeln!(out, "    setp.ne.u32 %p0, %r3, 0;"); // is_half
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd2, 0;"); // has_bias
    let _ = writeln!(out, "    setp.ne.u64 %p2, %rd9, 0;"); // has_dbias
    let _ = writeln!(out, "    setp.ne.u64 %p3, %rd10, 0;"); // has_y_recomp

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;"); // hw tile of 256 pixels!
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.z;"); // n
    let _ = writeln!(out, "    mov.u32 %r7, %tid.x;"); // lane
    let _ = writeln!(out, "    mov.u32 %r8, %tid.y;"); // warp
    let _ = writeln!(out, "    shl.b32 %r9, %r4, 5;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, %r7;"); // c

    let _ = writeln!(out, "    setp.lt.u32 %p4, %r9, %r2;"); // c_valid
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r6, %r0;"); // n_valid
    let _ = writeln!(out, "    and.pred %p5, %p4, %p6;");
    let _ = writeln!(out, "    mov.f32 %f15, {zero};"); // running dbias sum over 32 pixels/warp!
    let _ = writeln!(out, "    @!%p5 bra L_GRNBDX_DB;");

    // Load per-channel parameters ONCE per 256 pixels!
    let _ = writeln!(out, "    mov.f32 %f0, {zero};");
    let _ = writeln!(out, "    @!%p1 bra L_GRNBDX_NOB;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd2, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd11];");
    let _ = writeln!(out, "L_GRNBDX_NOB:");

    let _ = writeln!(out, "    mad.lo.u32 %r11, %r6, %r2, %r9;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd3, %rd11;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd7, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd12];"); // gx
    let _ = writeln!(out, "    ld.global.f32 %f2, [%rd13];"); // dx_coeff
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd4, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd11];"); // inv_mean
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd5, %rd11;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd6, %rd11;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd12];"); // gamma
    let _ = writeln!(out, "    ld.global.f32 %f5, [%rd13];"); // beta
    let _ = writeln!(out, "    mul.f32 %f6, %f1, %f3;"); // nx
    let _ = writeln!(out, "    fma.rn.f32 %f6, %f6, %f4, {one};"); // scale

    let _ = writeln!(out, "    shl.b32 %r13, %r5, 8;"); // p_start = ctaid.y * 256
    let _ = writeln!(out, "    add.u32 %r14, %r13, 256;");
    let _ = writeln!(out, "    min.u32 %r14, %r14, %r1;"); // p_end
    let _ = writeln!(out, "    add.u32 %r10, %r13, %r8;"); // p
    let _ = writeln!(out, "    mul.lo.u32 %r15, %r6, %r1;"); // n * HW
    let _ = writeln!(out, "L_GRNBDX_LOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r10, %r14;");
    let _ = writeln!(out, "    @!%p5 bra L_GRNBDX_DB;");

    let _ = writeln!(out, "    add.u32 %r12, %r15, %r10;");
    let _ = writeln!(out, "    mad.lo.u32 %r12, %r12, %r2, %r9;");
    emit_load_elem_f32(
        target,
        "%f7",
        ElemIo {
            ptr: "%rd0",
            idx: "%r12",
            is_half: "%p0",
            tmp_rd: "%rd11",
            tmp_rh: "%rh0",
        },
        "L_GRNBDX_LDY",
        out,
    );
    emit_load_elem_f32(
        target,
        "%f8",
        ElemIo {
            ptr: "%rd1",
            idx: "%r12",
            is_half: "%p0",
            tmp_rd: "%rd11",
            tmp_rh: "%rh0",
        },
        "L_GRNBDX_LX",
        out,
    );
    let _ = writeln!(out, "    add.f32 %f8, %f8, %f0;");
    emit_tanh_gelu_inline(
        "%f8",
        "%f9",
        Some("%f10"),
        ["%f11", "%f12", "%f13", "%f14"],
        out,
    );
    let _ = writeln!(out, "    @!%p3 bra L_GRNBDX_NOYR;");
    let _ = writeln!(out, "    fma.rn.f32 %f11, %f9, %f6, %f5;");
    emit_store_elem_f32(
        target,
        "%f11",
        ElemIo {
            ptr: "%rd10",
            idx: "%r12",
            is_half: "%p0",
            tmp_rd: "%rd11",
            tmp_rh: "%rh0",
        },
        "L_GRNBDX_SYR",
        out,
    );
    let _ = writeln!(out, "L_GRNBDX_NOYR:");
    let _ = writeln!(out, "    mul.f32 %f11, %f7, %f6;");
    let _ = writeln!(out, "    fma.rn.f32 %f11, %f9, %f2, %f11;");
    let _ = writeln!(out, "    mul.f32 %f16, %f11, %f10;");
    let _ = writeln!(out, "    add.f32 %f15, %f15, %f16;"); // accumulate dbias across 32 pixels!
    emit_store_elem_f32(
        target,
        "%f16",
        ElemIo {
            ptr: "%rd8",
            idx: "%r12",
            is_half: "%p0",
            tmp_rd: "%rd11",
            tmp_rh: "%rh0",
        },
        "L_GRNBDX_SDX",
        out,
    );
    let _ = writeln!(out, "    add.u32 %r10, %r10, 8;");
    let _ = writeln!(out, "    bra L_GRNBDX_LOOP;");

    // Optional CTA-reduced dbias1 accumulation (8x fewer atomics!)
    let _ = writeln!(out, "L_GRNBDX_DB:");
    let _ = writeln!(out, "    @!%p2 bra L_GRNBDX_EXIT;");
    let _ = writeln!(out, "    mov.u64 %rd14, smem_db;");
    let _ = writeln!(out, "    shl.b32 %r11, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, %r7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r11, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd14, %rd11;");
    let _ = writeln!(out, "    st.shared.f32 [%rd12], %f15;");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    setp.eq.u32 %p5, %r8, 0;");
    let _ = writeln!(out, "    and.pred %p5, %p5, %p4;");
    let _ = writeln!(out, "    and.pred %p5, %p5, %p6;");
    let _ = writeln!(out, "    @!%p5 bra L_GRNBDX_EXIT;");
    let _ = writeln!(out, "    mov.f32 %f15, {zero};");
    for w in 0_u32..8 {
        let _ = writeln!(out, "    ld.shared.f32 %f11, [%rd12+{}];", w * 128);
        let _ = writeln!(out, "    add.f32 %f15, %f15, %f11;");
    }
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd9, %rd11;");
    let _ = writeln!(out, "    red.global.add.f32 [%rd11], %f15;");

    let _ = writeln!(out, "L_GRNBDX_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
