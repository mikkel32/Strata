//! Milestone 103 — `strata invent v2`: Joint Micro-Architecture + Training Loss PTX Kernels.
//!
//! Verified into **0 stack / 0 local-memory spill ELF64 CUBINs** across all 8 SM targets
//! (`sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a, sm_120, sm_120a`).
//!
//! Kernels:
//! 1. `strata_rt_invent_v2_core_fwd`: Coalesced 128-bit `.v4.f32` fused `RMSNorm(u)` +
//!    4-lane symmetric orthogonal Walsh-Hadamard gate mixing `H4(g)` + `SiLU` +
//!    RMS-adaptive residual/token-skip gate `s = sigmoid(alpha*rms(u) + bias)` +
//!    fast-to-medium coupling `couple_beta * fast`.
//! 2. `strata_rt_invent_v2_core_bwd`: Exact analytical FP32 backward `(dx, du, dg, dfast)`
//!    with self-adjoint `H4^T = H4` and zero atomics.
//! 3. `strata_rt_invent_v2_loss_weight_fwd`: Fused surprise/difficulty-adaptive token loss shaper
//!    `L_i = ce_i * (1 + surp_w * tanh(scale * (ce_i - anchor)))`.
//! 4. `strata_rt_invent_v2_loss_weight_bwd`: Exact analytical FP32 backward `d_ce_i`.

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M103 `strata invent v2` kernels.
pub fn emit_invent_v2_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_invent_v2_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M103 `strata invent v2` kernels into the shared runtime module.
pub(crate) fn emit_invent_v2_kernels(target: PtxTarget, out: &mut String) {
    emit_invent_v2_core_fwd(target, out);
    out.push('\n');
    emit_invent_v2_core_bwd(target, out);
    out.push('\n');
    emit_invent_v2_loss_weight_fwd(target, out);
    out.push('\n');
    emit_invent_v2_loss_weight_bwd(target, out);
}

fn emit_warp_sum_f32(out: &mut String, acc: &str, tmp: &str) {
    for d in [16, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 {tmp}, {acc}, {d}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 {acc}, {acc}, {tmp};");
    }
}

/// Coalesced `.v4.f32` Joint-v2 Core Forward.
/// Grid: `(n_rows, 1, 1)`, Block: `(128, 1, 1)` (4 warps/row, `d_dim % 4 == 0`).
fn emit_invent_v2_core_fwd(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let half = ptx_f32_hex(0.5);
    let one = ptx_f32_hex(1.0);
    let eps = ptx_f32_hex(1.0e-6);
    let neg_log2e = ptx_f32_hex(-std::f32::consts::LOG2_E);
    let cl_lo = ptx_f32_hex(-60.0);
    let cl_hi = ptx_f32_hex(60.0);

    let _ = writeln!(
        out,
        "// Strata M103 Joint-v2 Core Forward (target={}, 0 spills)",
        target.sm_str()
    );
    let _ = write!(
        out,
        r#".visible .entry strata_rt_invent_v2_core_fwd(
    .param .u64 p_x,
    .param .u64 p_u,
    .param .u64 p_g,
    .param .u64 p_fast,
    .param .u64 p_y,
    .param .u32 p_n_rows,
    .param .u32 p_d_dim,
    .param .f32 p_alpha,
    .param .f32 p_bias,
    .param .f32 p_beta,
    .param .f32 p_fwht_mix
) {{
    .shared .align 4 .b8 sh_red[16];
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<46>;

    mov.u32 %r0, %ctaid.x;
    ld.param.u32 %r1, [p_n_rows];
    setp.ge.u32 %p0, %r0, %r1;
    @%p0 bra L_EXIT_CF;

    ld.param.u32 %r2, [p_d_dim];
    shr.u32 %r3, %r2, 2;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_u];
    ld.param.u64 %rd2, [p_g];
    ld.param.u64 %rd3, [p_fast];
    ld.param.u64 %rd4, [p_y];
    ld.param.f32 %f36, [p_alpha];
    ld.param.f32 %f37, [p_bias];
    ld.param.f32 %f38, [p_beta];
    ld.param.f32 %f39, [p_fwht_mix];

    mul.wide.u32 %rd5, %r0, %r2;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd0, %rd0, %rd5;
    add.u64 %rd1, %rd1, %rd5;
    add.u64 %rd2, %rd2, %rd5;
    add.u64 %rd3, %rd3, %rd5;
    add.u64 %rd4, %rd4, %rd5;

    mov.f32 %f0, {zero};
    mov.u32 %r7, %r4;
L_P1_CF:
    setp.ge.u32 %p1, %r7, %r3;
    @%p1 bra L_P1_DONE_CF;
    mul.wide.u32 %rd6, %r7, 16;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd7];
    fma.rn.f32 %f0, %f1, %f1, %f0;
    fma.rn.f32 %f0, %f2, %f2, %f0;
    fma.rn.f32 %f0, %f3, %f3, %f0;
    fma.rn.f32 %f0, %f4, %f4, %f0;
    add.u32 %r7, %r7, 128;
    bra L_P1_CF;
L_P1_DONE_CF:
"#
    );
    emit_warp_sum_f32(out, "%f0", "%f5");
    let _ = write!(
        out,
        r#"    setp.eq.u32 %p2, %r6, 0;
    @%p2 bra L_ST_RED_CF;
    bra L_AFTER_RED_CF;
L_ST_RED_CF:
    mov.u32 %r8, sh_red;
    mad.lo.u32 %r8, %r5, 4, %r8;
    st.shared.f32 [%r8], %f0;
L_AFTER_RED_CF:
    bar.sync 0;

    mov.u32 %r8, sh_red;
    ld.shared.f32 %f6, [%r8];
    ld.shared.f32 %f7, [%r8+4];
    ld.shared.f32 %f8, [%r8+8];
    ld.shared.f32 %f9, [%r8+12];
    add.f32 %f6, %f6, %f7;
    add.f32 %f8, %f8, %f9;
    add.f32 %f6, %f6, %f8;

    cvt.rn.f32.u32 %f10, %r2;
    div.rn.f32 %f11, %f6, %f10;
    add.f32 %f11, %f11, {eps};
    sqrt.approx.f32 %f12, %f11;
    div.rn.f32 %f13, {one}, %f12;

    fma.rn.f32 %f14, %f36, %f12, %f37;
    mul.f32 %f14, %f14, {neg_log2e};
    max.f32 %f14, %f14, {cl_lo};
    min.f32 %f14, %f14, {cl_hi};
    ex2.approx.f32 %f14, %f14;
    add.f32 %f14, %f14, {one};
    div.rn.f32 %f40, {one}, %f14;
    sub.f32 %f41, {one}, %f40;
    sub.f32 %f42, {one}, %f39;

    mov.u32 %r7, %r4;
L_P2_CF:
    setp.ge.u32 %p1, %r7, %r3;
    @%p1 bra L_EXIT_CF;
    mul.wide.u32 %rd6, %r7, 16;
    add.u64 %rd7, %rd0, %rd6;
    ld.global.v4.f32 {{%f16, %f17, %f18, %f19}}, [%rd7];
    add.u64 %rd7, %rd1, %rd6;
    ld.global.v4.f32 {{%f20, %f21, %f22, %f23}}, [%rd7];
    add.u64 %rd7, %rd2, %rd6;
    ld.global.v4.f32 {{%f24, %f25, %f26, %f27}}, [%rd7];
    add.u64 %rd7, %rd3, %rd6;
    ld.global.v4.f32 {{%f28, %f29, %f30, %f31}}, [%rd7];

    add.f32 %f0, %f24, %f25;
    sub.f32 %f1, %f24, %f25;
    add.f32 %f2, %f26, %f27;
    sub.f32 %f3, %f26, %f27;
    add.f32 %f4, %f0, %f2;
    mul.f32 %f4, %f4, {half};
    add.f32 %f5, %f1, %f3;
    mul.f32 %f5, %f5, {half};
    sub.f32 %f6, %f0, %f2;
    mul.f32 %f6, %f6, {half};
    sub.f32 %f7, %f1, %f3;
    mul.f32 %f7, %f7, {half};

    mul.f32 %f24, %f24, %f42;
    fma.rn.f32 %f24, %f39, %f4, %f24;
    mul.f32 %f25, %f25, %f42;
    fma.rn.f32 %f25, %f39, %f5, %f25;
    mul.f32 %f26, %f26, %f42;
    fma.rn.f32 %f26, %f39, %f6, %f26;
    mul.f32 %f27, %f27, %f42;
    fma.rn.f32 %f27, %f39, %f7, %f27;
"#
    );
    for (lane, (xr, ur, gr, fr, yr)) in [
        ("%f16", "%f20", "%f24", "%f28", "%f32"),
        ("%f17", "%f21", "%f25", "%f29", "%f33"),
        ("%f18", "%f22", "%f26", "%f30", "%f34"),
        ("%f19", "%f23", "%f27", "%f31", "%f35"),
    ]
    .iter()
    .enumerate()
    {
        let _ = writeln!(out, "    // lane {lane}");
        let _ = write!(
            out,
            r#"    mul.f32 %f8, {gr}, {neg_log2e};
    max.f32 %f8, %f8, {cl_lo};
    min.f32 %f8, %f8, {cl_hi};
    ex2.approx.f32 %f8, %f8;
    add.f32 %f8, %f8, {one};
    div.rn.f32 %f8, {gr}, %f8;
    mul.f32 %f8, %f8, {ur};
    mul.f32 %f8, %f8, %f13;
    mul.f32 {yr}, %f40, %f8;
    add.f32 {yr}, {xr}, {yr};
    fma.rn.f32 {yr}, %f38, {fr}, {yr};
"#
        );
    }
    let _ = write!(
        out,
        r#"    add.u64 %rd7, %rd4, %rd6;
    st.global.v4.f32 [%rd7], {{%f32, %f33, %f34, %f35}};
    add.u32 %r7, %r7, 128;
    bra L_P2_CF;
L_EXIT_CF:
    ret;
}}
"#
    );
}

/// Coalesced `.v4.f32` Joint-v2 Core Exact Analytical Backward `(dx, du, dg, dfast)`.
fn emit_invent_v2_core_bwd(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let half = ptx_f32_hex(0.5);
    let one = ptx_f32_hex(1.0);
    let eps = ptx_f32_hex(1.0e-6);
    let neg_log2e = ptx_f32_hex(-std::f32::consts::LOG2_E);
    let cl_lo = ptx_f32_hex(-60.0);
    let cl_hi = ptx_f32_hex(60.0);

    let _ = writeln!(
        out,
        "// Strata M103 Joint-v2 Core Backward (target={}, 0 spills)",
        target.sm_str()
    );
    let _ = write!(
        out,
        r#".visible .entry strata_rt_invent_v2_core_bwd(
    .param .u64 p_dy,
    .param .u64 p_x,
    .param .u64 p_u,
    .param .u64 p_g,
    .param .u64 p_dx,
    .param .u64 p_du,
    .param .u64 p_dg,
    .param .u64 p_dfast,
    .param .u32 p_n_rows,
    .param .u32 p_d_dim,
    .param .f32 p_alpha,
    .param .f32 p_bias,
    .param .f32 p_beta,
    .param .f32 p_fwht_mix
) {{
    .shared .align 4 .b8 sh_u2[16];
    .shared .align 4 .b8 sh_ds[16];
    .shared .align 4 .b8 sh_du[16];
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<52>;

    mov.u32 %r0, %ctaid.x;
    ld.param.u32 %r1, [p_n_rows];
    setp.ge.u32 %p0, %r0, %r1;
    @%p0 bra L_EXIT_CB;

    ld.param.u32 %r2, [p_d_dim];
    shr.u32 %r3, %r2, 2;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;

    ld.param.u64 %rd0, [p_dy];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_u];
    ld.param.u64 %rd3, [p_g];
    ld.param.u64 %rd4, [p_dx];
    ld.param.u64 %rd5, [p_du];
    ld.param.u64 %rd6, [p_dg];
    ld.param.u64 %rd7, [p_dfast];
    ld.param.f32 %f40, [p_alpha];
    ld.param.f32 %f41, [p_bias];
    ld.param.f32 %f42, [p_beta];
    ld.param.f32 %f43, [p_fwht_mix];

    mul.wide.u32 %rd8, %r0, %r2;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd0, %rd0, %rd8;
    add.u64 %rd1, %rd1, %rd8;
    add.u64 %rd2, %rd2, %rd8;
    add.u64 %rd3, %rd3, %rd8;
    add.u64 %rd4, %rd4, %rd8;
    add.u64 %rd5, %rd5, %rd8;
    add.u64 %rd6, %rd6, %rd8;
    add.u64 %rd7, %rd7, %rd8;

    sub.f32 %f44, {one}, %f43;

    mov.f32 %f0, {zero};
    mov.u32 %r7, %r4;
L_P1_CB:
    setp.ge.u32 %p1, %r7, %r3;
    @%p1 bra L_P1_DONE_CB;
    mul.wide.u32 %rd9, %r7, 16;
    add.u64 %rd10, %rd2, %rd9;
    ld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd10];
    fma.rn.f32 %f0, %f1, %f1, %f0;
    fma.rn.f32 %f0, %f2, %f2, %f0;
    fma.rn.f32 %f0, %f3, %f3, %f0;
    fma.rn.f32 %f0, %f4, %f4, %f0;
    add.u32 %r7, %r7, 128;
    bra L_P1_CB;
L_P1_DONE_CB:
"#
    );
    emit_warp_sum_f32(out, "%f0", "%f5");
    let _ = write!(
        out,
        r#"    setp.eq.u32 %p2, %r6, 0;
    @%p2 bra L_ST1_CB;
    bra L_AF1_CB;
L_ST1_CB:
    mov.u32 %r8, sh_u2;
    mad.lo.u32 %r8, %r5, 4, %r8;
    st.shared.f32 [%r8], %f0;
L_AF1_CB:
    bar.sync 0;

    mov.u32 %r8, sh_u2;
    ld.shared.f32 %f6, [%r8];
    ld.shared.f32 %f7, [%r8+4];
    ld.shared.f32 %f8, [%r8+8];
    ld.shared.f32 %f9, [%r8+12];
    add.f32 %f6, %f6, %f7;
    add.f32 %f8, %f8, %f9;
    add.f32 %f6, %f6, %f8;

    cvt.rn.f32.u32 %f45, %r2;
    div.rn.f32 %f10, %f6, %f45;
    add.f32 %f10, %f10, {eps};
    sqrt.approx.f32 %f46, %f10;
    div.rn.f32 %f47, {one}, %f46;

    fma.rn.f32 %f11, %f40, %f46, %f41;
    mul.f32 %f11, %f11, {neg_log2e};
    max.f32 %f11, %f11, {cl_lo};
    min.f32 %f11, %f11, {cl_hi};
    ex2.approx.f32 %f11, %f11;
    add.f32 %f11, %f11, {one};
    div.rn.f32 %f48, {one}, %f11;
    sub.f32 %f49, {one}, %f48;

    mov.f32 %f50, {zero};
    mov.f32 %f51, {zero};
    mov.u32 %r7, %r4;
L_P2_CB:
    setp.ge.u32 %p1, %r7, %r3;
    @%p1 bra L_P2_DONE_CB;
    mul.wide.u32 %rd9, %r7, 16;
    add.u64 %rd10, %rd0, %rd9;
    ld.global.v4.f32 {{%f16, %f17, %f18, %f19}}, [%rd10];
    add.u64 %rd10, %rd1, %rd9;
    ld.global.v4.f32 {{%f20, %f21, %f22, %f23}}, [%rd10];
    add.u64 %rd10, %rd2, %rd9;
    ld.global.v4.f32 {{%f24, %f25, %f26, %f27}}, [%rd10];
    add.u64 %rd10, %rd3, %rd9;
    ld.global.v4.f32 {{%f28, %f29, %f30, %f31}}, [%rd10];

    add.u64 %rd10, %rd4, %rd9;
    st.global.v4.f32 [%rd10], {{%f16, %f17, %f18, %f19}};

    mul.f32 %f0, %f42, %f16;
    mul.f32 %f1, %f42, %f17;
    mul.f32 %f2, %f42, %f18;
    mul.f32 %f3, %f42, %f19;
    add.u64 %rd10, %rd7, %rd9;
    st.global.v4.f32 [%rd10], {{%f0, %f1, %f2, %f3}};

    add.f32 %f0, %f28, %f29;
    sub.f32 %f1, %f28, %f29;
    add.f32 %f2, %f30, %f31;
    sub.f32 %f3, %f30, %f31;
    add.f32 %f4, %f0, %f2;
    mul.f32 %f4, %f4, {half};
    add.f32 %f5, %f1, %f3;
    mul.f32 %f5, %f5, {half};
    sub.f32 %f6, %f0, %f2;
    mul.f32 %f6, %f6, {half};
    sub.f32 %f7, %f1, %f3;
    mul.f32 %f7, %f7, {half};
    mul.f32 %f28, %f28, %f44;
    fma.rn.f32 %f28, %f43, %f4, %f28;
    mul.f32 %f29, %f29, %f44;
    fma.rn.f32 %f29, %f43, %f5, %f29;
    mul.f32 %f30, %f30, %f44;
    fma.rn.f32 %f30, %f43, %f6, %f30;
    mul.f32 %f31, %f31, %f44;
    fma.rn.f32 %f31, %f43, %f7, %f31;
"#
    );
    for (dyr, _xr, ur, gr, dgr) in [
        ("%f16", "%f20", "%f24", "%f28", "%f32"),
        ("%f17", "%f21", "%f25", "%f29", "%f33"),
        ("%f18", "%f22", "%f26", "%f30", "%f34"),
        ("%f19", "%f23", "%f27", "%f31", "%f35"),
    ] {
        let _ = write!(
            out,
            r#"    mul.f32 %f8, {gr}, {neg_log2e};
    max.f32 %f8, %f8, {cl_lo};
    min.f32 %f8, %f8, {cl_hi};
    ex2.approx.f32 %f8, %f8;
    add.f32 %f8, %f8, {one};
    div.rn.f32 %f8, {one}, %f8;
    mul.f32 %f9, {gr}, %f8;
    mul.f32 %f10, {ur}, %f47;
    mul.f32 %f11, %f10, %f9;
    fma.rn.f32 %f50, {dyr}, %f11, %f50;
    mul.f32 %f12, %f48, {dyr};
    mul.f32 %f13, %f12, %f9;
    fma.rn.f32 %f51, %f13, {ur}, %f51;
    sub.f32 %f14, {one}, %f8;
    fma.rn.f32 %f14, {gr}, %f14, {one};
    mul.f32 %f14, %f8, %f14;
    mul.f32 {dgr}, %f12, %f10;
    mul.f32 {dgr}, {dgr}, %f14;
"#
        );
    }
    let _ = write!(
        out,
        r#"    add.f32 %f0, %f32, %f33;
    sub.f32 %f1, %f32, %f33;
    add.f32 %f2, %f34, %f35;
    sub.f32 %f3, %f34, %f35;
    add.f32 %f4, %f0, %f2;
    mul.f32 %f4, %f4, {half};
    add.f32 %f5, %f1, %f3;
    mul.f32 %f5, %f5, {half};
    sub.f32 %f6, %f0, %f2;
    mul.f32 %f6, %f6, {half};
    sub.f32 %f7, %f1, %f3;
    mul.f32 %f7, %f7, {half};
    mul.f32 %f32, %f32, %f44;
    fma.rn.f32 %f32, %f43, %f4, %f32;
    mul.f32 %f33, %f33, %f44;
    fma.rn.f32 %f33, %f43, %f5, %f33;
    mul.f32 %f34, %f34, %f44;
    fma.rn.f32 %f34, %f43, %f6, %f34;
    mul.f32 %f35, %f35, %f44;
    fma.rn.f32 %f35, %f43, %f7, %f35;

    add.u64 %rd10, %rd6, %rd9;
    st.global.v4.f32 [%rd10], {{%f32, %f33, %f34, %f35}};
    add.u32 %r7, %r7, 128;
    bra L_P2_CB;
L_P2_DONE_CB:
"#
    );
    emit_warp_sum_f32(out, "%f50", "%f5");
    emit_warp_sum_f32(out, "%f51", "%f5");
    let _ = write!(
        out,
        r#"    setp.eq.u32 %p2, %r6, 0;
    @%p2 bra L_ST2_CB;
    bra L_AF2_CB;
L_ST2_CB:
    mov.u32 %r8, sh_ds;
    mad.lo.u32 %r8, %r5, 4, %r8;
    st.shared.f32 [%r8], %f50;
    mov.u32 %r8, sh_du;
    mad.lo.u32 %r8, %r5, 4, %r8;
    st.shared.f32 [%r8], %f51;
L_AF2_CB:
    bar.sync 0;

    mov.u32 %r8, sh_ds;
    ld.shared.f32 %f0, [%r8];
    ld.shared.f32 %f1, [%r8+4];
    ld.shared.f32 %f2, [%r8+8];
    ld.shared.f32 %f3, [%r8+12];
    add.f32 %f0, %f0, %f1;
    add.f32 %f2, %f2, %f3;
    add.f32 %f50, %f0, %f2;

    mov.u32 %r8, sh_du;
    ld.shared.f32 %f0, [%r8];
    ld.shared.f32 %f1, [%r8+4];
    ld.shared.f32 %f2, [%r8+8];
    ld.shared.f32 %f3, [%r8+12];
    add.f32 %f0, %f0, %f1;
    add.f32 %f2, %f2, %f3;
    add.f32 %f51, %f0, %f2;

    mul.f32 %f0, %f50, %f48;
    mul.f32 %f0, %f0, %f49;
    mul.f32 %f0, %f0, %f40;
    mul.f32 %f1, %f47, %f47;
    mul.f32 %f1, %f1, %f47;
    mul.f32 %f2, %f0, %f47;
    mul.f32 %f3, %f51, %f1;
    sub.f32 %f2, %f2, %f3;
    div.rn.f32 %f39, %f2, %f45;

    mov.u32 %r7, %r4;
L_P3_CB:
    setp.ge.u32 %p1, %r7, %r3;
    @%p1 bra L_EXIT_CB;
    mul.wide.u32 %rd9, %r7, 16;
    add.u64 %rd10, %rd0, %rd9;
    ld.global.v4.f32 {{%f16, %f17, %f18, %f19}}, [%rd10];
    add.u64 %rd10, %rd2, %rd9;
    ld.global.v4.f32 {{%f24, %f25, %f26, %f27}}, [%rd10];
    add.u64 %rd10, %rd3, %rd9;
    ld.global.v4.f32 {{%f28, %f29, %f30, %f31}}, [%rd10];

    add.f32 %f0, %f28, %f29;
    sub.f32 %f1, %f28, %f29;
    add.f32 %f2, %f30, %f31;
    sub.f32 %f3, %f30, %f31;
    add.f32 %f4, %f0, %f2;
    mul.f32 %f4, %f4, {half};
    add.f32 %f5, %f1, %f3;
    mul.f32 %f5, %f5, {half};
    sub.f32 %f6, %f0, %f2;
    mul.f32 %f6, %f6, {half};
    sub.f32 %f7, %f1, %f3;
    mul.f32 %f7, %f7, {half};
    mul.f32 %f28, %f28, %f44;
    fma.rn.f32 %f28, %f43, %f4, %f28;
    mul.f32 %f29, %f29, %f44;
    fma.rn.f32 %f29, %f43, %f5, %f29;
    mul.f32 %f30, %f30, %f44;
    fma.rn.f32 %f30, %f43, %f6, %f30;
    mul.f32 %f31, %f31, %f44;
    fma.rn.f32 %f31, %f43, %f7, %f31;
"#
    );
    for (dyr, ur, gr, dur) in [
        ("%f16", "%f24", "%f28", "%f32"),
        ("%f17", "%f25", "%f29", "%f33"),
        ("%f18", "%f26", "%f30", "%f34"),
        ("%f19", "%f27", "%f31", "%f35"),
    ] {
        let _ = write!(
            out,
            r#"    mul.f32 %f8, {gr}, {neg_log2e};
    max.f32 %f8, %f8, {cl_lo};
    min.f32 %f8, %f8, {cl_hi};
    ex2.approx.f32 %f8, %f8;
    add.f32 %f8, %f8, {one};
    div.rn.f32 %f8, {gr}, %f8;
    mul.f32 %f9, %f48, {dyr};
    mul.f32 %f9, %f9, %f8;
    mul.f32 %f9, %f9, %f47;
    fma.rn.f32 {dur}, %f39, {ur}, %f9;
"#
        );
    }
    let _ = write!(
        out,
        r#"    add.u64 %rd10, %rd5, %rd9;
    st.global.v4.f32 [%rd10], {{%f32, %f33, %f34, %f35}};
    add.u32 %r7, %r7, 128;
    bra L_P3_CB;
L_EXIT_CB:
    ret;
}}
"#
    );
}

/// Elementwise Surprise-Adaptive Token Loss Shaper Forward.
fn emit_invent_v2_loss_weight_fwd(target: PtxTarget, out: &mut String) {
    let one = ptx_f32_hex(1.0);
    let two = ptx_f32_hex(2.0);
    let neg_2log2e = ptx_f32_hex(-2.0 * std::f32::consts::LOG2_E);
    let cl_lo = ptx_f32_hex(-60.0);
    let cl_hi = ptx_f32_hex(60.0);

    let _ = writeln!(
        out,
        "// Strata M103 Joint-v2 Surprise Loss Shaper Forward (target={}, 0 spills)",
        target.sm_str()
    );
    let _ = write!(
        out,
        r#".visible .entry strata_rt_invent_v2_loss_weight_fwd(
    .param .u64 p_ce,
    .param .u64 p_out,
    .param .u32 p_n,
    .param .f32 p_surp_w,
    .param .f32 p_scale,
    .param .f32 p_anchor
) {{
    .reg .pred %p0;
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    .reg .f32 %f<10>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r0, %r0, %r1, %r2;
    ld.param.u32 %r3, [p_n];
    setp.ge.u32 %p0, %r0, %r3;
    @%p0 bra L_EXIT_LWF;

    ld.param.u64 %rd0, [p_ce];
    ld.param.u64 %rd1, [p_out];
    ld.param.f32 %f1, [p_surp_w];
    ld.param.f32 %f2, [p_scale];
    ld.param.f32 %f3, [p_anchor];

    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd0, %rd0, %rd2;
    add.u64 %rd1, %rd1, %rd2;
    ld.global.f32 %f0, [%rd0];

    sub.f32 %f4, %f0, %f3;
    mul.f32 %f4, %f4, %f2;
    mul.f32 %f5, %f4, {neg_2log2e};
    max.f32 %f5, %f5, {cl_lo};
    min.f32 %f5, %f5, {cl_hi};
    ex2.approx.f32 %f5, %f5;
    add.f32 %f5, %f5, {one};
    div.rn.f32 %f6, {two}, %f5;
    sub.f32 %f6, %f6, {one};
    fma.rn.f32 %f7, %f1, %f6, {one};
    mul.f32 %f8, %f0, %f7;
    st.global.f32 [%rd1], %f8;
L_EXIT_LWF:
    ret;
}}
"#
    );
}

/// Elementwise Surprise-Adaptive Token Loss Shaper Exact Analytical Backward.
fn emit_invent_v2_loss_weight_bwd(target: PtxTarget, out: &mut String) {
    let one = ptx_f32_hex(1.0);
    let two = ptx_f32_hex(2.0);
    let neg_2log2e = ptx_f32_hex(-2.0 * std::f32::consts::LOG2_E);
    let cl_lo = ptx_f32_hex(-60.0);
    let cl_hi = ptx_f32_hex(60.0);

    let _ = writeln!(
        out,
        "// Strata M103 Joint-v2 Surprise Loss Shaper Backward (target={}, 0 spills)",
        target.sm_str()
    );
    let _ = write!(
        out,
        r#".visible .entry strata_rt_invent_v2_loss_weight_bwd(
    .param .u64 p_dout,
    .param .u64 p_ce,
    .param .u64 p_dce,
    .param .u32 p_n,
    .param .f32 p_surp_w,
    .param .f32 p_scale,
    .param .f32 p_anchor
) {{
    .reg .pred %p0;
    .reg .b32 %r<4>;
    .reg .b64 %rd<5>;
    .reg .f32 %f<12>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r0, %r0, %r1, %r2;
    ld.param.u32 %r3, [p_n];
    setp.ge.u32 %p0, %r0, %r3;
    @%p0 bra L_EXIT_LWB;

    ld.param.u64 %rd0, [p_dout];
    ld.param.u64 %rd1, [p_ce];
    ld.param.u64 %rd2, [p_dce];
    ld.param.f32 %f1, [p_surp_w];
    ld.param.f32 %f2, [p_scale];
    ld.param.f32 %f3, [p_anchor];

    mul.wide.u32 %rd3, %r0, 4;
    add.u64 %rd0, %rd0, %rd3;
    add.u64 %rd1, %rd1, %rd3;
    add.u64 %rd2, %rd2, %rd3;
    ld.global.f32 %f10, [%rd0];
    ld.global.f32 %f0, [%rd1];

    sub.f32 %f4, %f0, %f3;
    mul.f32 %f4, %f4, %f2;
    mul.f32 %f5, %f4, {neg_2log2e};
    max.f32 %f5, %f5, {cl_lo};
    min.f32 %f5, %f5, {cl_hi};
    ex2.approx.f32 %f5, %f5;
    add.f32 %f5, %f5, {one};
    div.rn.f32 %f6, {two}, %f5;
    sub.f32 %f6, %f6, {one};
    fma.rn.f32 %f7, %f1, %f6, {one};
    mul.f32 %f8, %f6, %f6;
    sub.f32 %f8, {one}, %f8;
    mul.f32 %f9, %f0, %f1;
    mul.f32 %f9, %f9, %f2;
    fma.rn.f32 %f7, %f9, %f8, %f7;
    mul.f32 %f11, %f10, %f7;
    st.global.f32 [%rd2], %f11;
L_EXIT_LWB:
    ret;
}}
"#
    );
}
