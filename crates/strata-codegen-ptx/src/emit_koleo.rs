//! Milestone 34 / 37 — Warp-Parallel Vectorized (`v4.f32`) DINOv3 KoLeo Uniformity Regularizer.
//!
//! Computes exact KoLeo loss & exact nearest-neighbor gradient (pushing BOTH sample `i` AND
//! its nearest neighbor `j*(i)` apart!) in ONE single kernel launch with **ZERO `[N, N]` HBM**:
//!   `L_koleo = -(1 / N) * sum_{i=0}^{N-1} log(min_{j != i} ||X_hat[i] - X_hat[j]||_2 + eps)`
//!
//! M37 Breakthroughs:
//! - Grid: `(N, 1, 1)`, Block: `(128, 1, 1)` (`4` warps per sample `i`).
//! - Caches `X_hat[i]` in `smem_xi[8192]` (`D <= 2048`) via coalesced `v4.f32` (for `D % 4 == 0`).
//! - Each of the `4` warps independently searches `j = warp_id, warp_id + 4, ...` (`j != i`) using
//!   `ld.global.v4.f32` and pure in-warp `shfl.sync.bfly.b32` reductions — **ZERO `bar.sync 0`
//!   inside the `j` loop** (eliminating `2*N` barriers -> `1` single barrier at the end!).

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing the M37 KoLeo uniformity regularizer kernel.
pub fn emit_koleo_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_koleo_kernels(&mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M37 KoLeo uniformity kernels (`strata_rt_koleo_fwd_bwd`).
pub(crate) fn emit_koleo_kernels(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let inf_hex = ptx_f32_hex(1e30);
    let min_sq_hex = ptx_f32_hex(1e-12);
    let min_d_hex = ptx_f32_hex(1e-8);
    let neg_one_hex = ptx_f32_hex(-1.0);
    let ln2_hex = ptx_f32_hex(std::f32::consts::LN_2);

    let _ = writeln!(out, ".visible .entry strata_rt_koleo_fwd_bwd(");
    let _ = writeln!(out, "    .param .u64 p_x_hat,");
    let _ = writeln!(out, "    .param .u64 p_dx_hat,");
    let _ = writeln!(out, "    .param .u64 p_loss_out,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_d,");
    let _ = writeln!(out, "    .param .f32 p_eps,");
    let _ = writeln!(out, "    .param .u32 p_need_grad");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<6>;");
    let _ = writeln!(out, "    .reg .u32 %r<18>;");
    let _ = writeln!(out, "    .reg .u64 %rd<14>;");
    let _ = writeln!(out, "    .reg .f32 %f<20>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_xi[8192];"); // up to D=2048
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_best_sq[4];");
    let _ = writeln!(out, "    .shared .align 16 .u32 smem_best_j[4];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x_hat];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_dx_hat];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_loss_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_eps];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_need_grad];");

    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;"); // i
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r3, %r0;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r0, 2;");
    let _ = writeln!(out, "    or.pred %p0, %p0, %p1;");
    let _ = writeln!(out, "    @%p0 bra L_KL_EXIT;");

    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;"); // tid 0..127
    let _ = writeln!(out, "    shr.u32 %r5, %r4, 5;"); // warp 0..3
    let _ = writeln!(out, "    and.b32 %r6, %r4, 31;"); // lane 0..31

    let _ = writeln!(out, "    mov.u64 %rd3, smem_xi;");
    let _ = writeln!(out, "    mov.u64 %rd4, smem_best_sq;");
    let _ = writeln!(out, "    mov.u64 %rd13, smem_best_j;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r3, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd5, %rd5, 2;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;"); // &x_hat[i, 0]

    // p2 = (D <= 2048); p3 = ((D & 3) == 0 && D <= 2048) for fast v4.f32 path!
    let _ = writeln!(out, "    setp.le.u32 %p2, %r1, 2048;");
    let _ = writeln!(out, "    and.b32 %r10, %r1, 3;");
    let _ = writeln!(out, "    setp.eq.u32 %p3, %r10, 0;");
    let _ = writeln!(out, "    and.pred %p3, %p3, %p2;");

    let _ = writeln!(out, "    @!%p2 bra L_KL_SEARCH;");
    let _ = writeln!(out, "    mov.u32 %r7, %r4;");
    let _ = writeln!(out, "L_KL_CACHE:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r7, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_KL_CSYNC;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd6, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd8];");
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd7;");
    let _ = writeln!(out, "    st.shared.f32 [%rd8], %f1;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 128;");
    let _ = writeln!(out, "    bra L_KL_CACHE;");
    let _ = writeln!(out, "L_KL_CSYNC:");
    let _ = writeln!(out, "    bar.sync 0;");

    // ---- Warp-Parallel Nearest-Neighbor Search (4 warps stride j += 4, ZERO bar.sync inside!) ----
    let _ = writeln!(out, "L_KL_SEARCH:");
    let _ = writeln!(out, "    mov.f32 %f2, {inf_hex};"); // warp best_sq
    let _ = writeln!(out, "    mov.u32 %r8, 0;"); // warp best_j
    let _ = writeln!(out, "    mov.u32 %r9, %r5;"); // j = warp_id
    let _ = writeln!(out, "    shr.u32 %r11, %r1, 2;"); // d_vec4 = D / 4

    let _ = writeln!(out, "L_KL_JLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r9, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_KL_WARP_REDUCE;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r9, %r3;");
    let _ = writeln!(out, "    @%p0 bra L_KL_JNEXT;");

    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r9, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd9, %rd9, 2;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd0, %rd9;"); // &x_hat[j, 0]
    let _ = writeln!(out, "    mov.f32 %f3, {zero_hex};");

    // Fast v4.f32 path (128-bit coalesced loads, 32 lanes * 4 = 128 floats/iter!)
    let _ = writeln!(out, "    @!%p3 bra L_KL_SCALAR_INIT;");
    let _ = writeln!(out, "    mov.u32 %r7, %r6;"); // lane 0..31
    let _ = writeln!(out, "L_KL_V4LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r7, %r11;");
    let _ = writeln!(out, "    @%p0 bra L_KL_DRED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r7, 16;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd7;");
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd8];"
    );
    let _ = writeln!(out, "    add.u64 %rd8, %rd9, %rd7;");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%f16, %f17, %f18, %f19}}, [%rd8];"
    );
    let _ = writeln!(out, "    sub.f32 %f12, %f12, %f16;");
    let _ = writeln!(out, "    fma.rn.f32 %f3, %f12, %f12, %f3;");
    let _ = writeln!(out, "    sub.f32 %f13, %f13, %f17;");
    let _ = writeln!(out, "    fma.rn.f32 %f3, %f13, %f13, %f3;");
    let _ = writeln!(out, "    sub.f32 %f14, %f14, %f18;");
    let _ = writeln!(out, "    fma.rn.f32 %f3, %f14, %f14, %f3;");
    let _ = writeln!(out, "    sub.f32 %f15, %f15, %f19;");
    let _ = writeln!(out, "    fma.rn.f32 %f3, %f15, %f15, %f3;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 32;");
    let _ = writeln!(out, "    bra L_KL_V4LOOP;");

    // General scalar fallback (unaligned D or D > 2048)
    let _ = writeln!(out, "L_KL_SCALAR_INIT:");
    let _ = writeln!(out, "    mov.u32 %r7, %r6;");
    let _ = writeln!(out, "L_KL_DLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r7, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_KL_DRED;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r7, 4;");
    let _ = writeln!(out, "    @!%p2 bra L_KL_LDG;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd7;");
    let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd8];");
    let _ = writeln!(out, "    bra L_KL_LDJ;");
    let _ = writeln!(out, "L_KL_LDG:");
    let _ = writeln!(out, "    add.u64 %rd8, %rd6, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd8];");
    let _ = writeln!(out, "L_KL_LDJ:");
    let _ = writeln!(out, "    add.u64 %rd8, %rd9, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f5, [%rd8];");
    let _ = writeln!(out, "    sub.f32 %f4, %f4, %f5;");
    let _ = writeln!(out, "    fma.rn.f32 %f3, %f4, %f4, %f3;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 32;");
    let _ = writeln!(out, "    bra L_KL_DLOOP;");

    // Pure in-warp reduction (ZERO bar.sync!)
    let _ = writeln!(out, "L_KL_DRED:");
    for off in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f4, %f3, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f3, %f3, %f4;");
    }
    let _ = writeln!(out, "    setp.lt.f32 %p0, %f3, %f2;");
    let _ = writeln!(out, "    selp.f32 %f2, %f3, %f2, %p0;");
    let _ = writeln!(out, "    selp.u32 %r8, %r9, %r8, %p0;");

    let _ = writeln!(out, "L_KL_JNEXT:");
    let _ = writeln!(out, "    add.u32 %r9, %r9, 4;");
    let _ = writeln!(out, "    bra L_KL_JLOOP;");

    // ONE single CTA-wide 4-warp min reduction!
    let _ = writeln!(out, "L_KL_WARP_REDUCE:");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r6, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_KL_WR_SYNC;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd4, %rd7;");
    let _ = writeln!(out, "    st.shared.f32 [%rd8], %f2;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd13, %rd7;");
    let _ = writeln!(out, "    st.shared.u32 [%rd8], %r8;");
    let _ = writeln!(out, "L_KL_WR_SYNC:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    ld.shared.f32 %f2, [%rd4];");
    let _ = writeln!(out, "    ld.shared.u32 %r8, [%rd13];");
    for w in 1_u32..4 {
        let off = w * 4;
        let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd4+{off}];");
        let _ = writeln!(out, "    ld.shared.u32 %r12, [%rd13+{off}];");
        let _ = writeln!(out, "    setp.lt.f32 %p0, %f4, %f2;");
        let _ = writeln!(out, "    selp.f32 %f2, %f4, %f2, %p0;");
        let _ = writeln!(out, "    selp.u32 %r8, %r12, %r8, %p0;");
    }

    // Compute d_min = sqrt(max(best_sq, 1e-12)), loss_i = -ln(d_min + eps) / N
    let _ = writeln!(out, "    max.f32 %f2, %f2, {min_sq_hex};");
    let _ = writeln!(out, "    sqrt.rn.f32 %f6, %f2;"); // d_min
    let _ = writeln!(out, "    add.f32 %f7, %f6, %f0;"); // d_min + eps
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f8, %r0;"); // N

    let _ = writeln!(out, "    setp.eq.u32 %p0, %r4, 0;");
    let _ = writeln!(out, "    @!%p0 bra L_KL_GRAD;");
    let _ = writeln!(out, "    lg2.approx.f32 %f9, %f7;");
    let _ = writeln!(out, "    mul.f32 %f9, %f9, {ln2_hex};");
    let _ = writeln!(out, "    neg.f32 %f9, %f9;");
    let _ = writeln!(out, "    div.rn.f32 %f9, %f9, %f8;");
    let _ = writeln!(out, "    atom.global.add.f32 %f10, [%rd2], %f9;");

    // Exact gradient push on BOTH i and best_j
    let _ = writeln!(out, "L_KL_GRAD:");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r2, 0;");
    let _ = writeln!(out, "    @%p0 bra L_KL_EXIT;");
    let _ = writeln!(out, "    max.f32 %f11, %f6, {min_d_hex};");
    let _ = writeln!(out, "    mul.f32 %f11, %f11, %f7;");
    let _ = writeln!(out, "    mul.f32 %f11, %f11, %f8;");
    let _ = writeln!(out, "    div.rn.f32 %f11, {neg_one_hex}, %f11;"); // coeff

    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r8, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd9, %rd9, 2;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd0, %rd9;"); // &x_hat[best_j, 0]
    let _ = writeln!(out, "    add.u64 %rd11, %rd1, %rd5;"); // &dx_hat[i, 0]
    let _ = writeln!(out, "    add.u64 %rd12, %rd1, %rd9;"); // &dx_hat[best_j, 0]

    let _ = writeln!(out, "    mov.u32 %r7, %r4;");
    let _ = writeln!(out, "L_KL_GLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r7, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_KL_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r7, 4;");
    let _ = writeln!(out, "    @!%p2 bra L_KL_GLDG;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd7;");
    let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd8];");
    let _ = writeln!(out, "    bra L_KL_GLDJ;");
    let _ = writeln!(out, "L_KL_GLDG:");
    let _ = writeln!(out, "    add.u64 %rd8, %rd6, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f4, [%rd8];");
    let _ = writeln!(out, "L_KL_GLDJ:");
    let _ = writeln!(out, "    add.u64 %rd8, %rd10, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f5, [%rd8];");
    let _ = writeln!(out, "    sub.f32 %f4, %f4, %f5;");
    let _ = writeln!(out, "    mul.f32 %f4, %f4, %f11;");
    let _ = writeln!(out, "    neg.f32 %f5, %f4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd11, %rd7;");
    let _ = writeln!(out, "    atom.global.add.f32 %f12, [%rd8], %f4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd12, %rd7;");
    let _ = writeln!(out, "    atom.global.add.f32 %f12, [%rd8], %f5;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, 128;");
    let _ = writeln!(out, "    bra L_KL_GLOOP;");

    let _ = writeln!(out, "L_KL_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
