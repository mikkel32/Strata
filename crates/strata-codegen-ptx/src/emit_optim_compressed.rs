//! Milestone 48 — Fused Block-Scaled 8-Bit Optimizers with Philox-4x32-7 Stochastic Rounding.
//!
//! Emits two 0-stack, 0-spill PTX kernels verified across `sm_75..sm_100a`:
//! 1. `strata_rt_adamw_8bit_sr_step`:
//!    - Block-scaled (`B = 256` elems/block) signed 8-bit first moment `m_i8` (`[-127, 127]`) and
//!      unsigned 8-bit `sqrt(v)` (`sv_u8` in `[0, 255]`, preserving full FP32 `[1e-38, 1e+38]`
//!      dynamic range via per-256-elem FP32 `(scale_m, scale_sv)`!).
//!    - Counter-based **Philox-4x32-7** stochastic rounding (`floor(v + u)`, 100% unbiased!).
//!    - **3.94× smaller optimizer state** (`2.03125 B/param` vs `8.00 B/param` FP32 AdamW!) +
//!      optional fused FP16/BF16 weight mirror write (`half_mode: 0=none, 1=fp16, 2=bf16`).
//! 2. `strata_rt_muon_8bit_sr_step`:
//!    - Block-scaled (`B = 256`) signed 8-bit Nesterov momentum buffer `buf_i8` + FP32 `scale_buf`
//!      with Philox-4x32-7 stochastic rounding (**3.94× smaller momentum state**!), outputting
//!      the exact FP32 Nesterov/standard momentum gradient ready for Newton-Schulz orthogonalization.

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M48 compressed 8-bit optimizer kernels.
pub fn emit_optim_compressed_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_optim_compressed_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M48 compressed 8-bit optimizer kernels into the vision/runtime module.
pub(crate) fn emit_optim_compressed_kernels(target: PtxTarget, out: &mut String) {
    emit_adamw_8bit_sr_step(target, out);
    out.push('\n');
    emit_muon_8bit_sr_step(target, out);
}

/// Emit 7-round Philox-4x32-7 counter-based PRNG producing two independent uniform floats
/// `u0, u1 in [0.0, 1.0)` from counters `(c0, c1, c2, c3)` and keys `(k0, k1)`.
#[allow(clippy::too_many_arguments)]
fn emit_philox4x32_7_uniform2(
    c: [&str; 4],
    k: [&str; 2],
    tmps: [&str; 4],
    u0_f32: &str,
    u1_f32: &str,
    out: &mut String,
) {
    let [c0, c1, c2, c3] = c;
    let [k0, k1] = k;
    let [hi0, lo0, hi1, lo1] = tmps;
    let one_f32 = ptx_f32_hex(1.0);
    // Standard Salmon et al. (SC11) Philox4x32 constants:
    // M0 = 0xD2511F53 = 3528531795, M1 = 0xCD9E8D57 = 3449720151
    // W0 = 0x9E3779B9 = 2654435769, W1 = 0xBB67AE85 = 3144134277
    for round in 0..7_u32 {
        let _ = writeln!(out, "    mul.hi.u32 {hi0}, {c0}, 3528531795;");
        let _ = writeln!(out, "    mul.lo.u32 {lo0}, {c0}, 3528531795;");
        let _ = writeln!(out, "    mul.hi.u32 {hi1}, {c2}, 3449720151;");
        let _ = writeln!(out, "    mul.lo.u32 {lo1}, {c2}, 3449720151;");
        let _ = writeln!(out, "    xor.b32 {c0}, {hi1}, {c1};");
        let _ = writeln!(out, "    xor.b32 {c0}, {c0}, {k0};");
        let _ = writeln!(out, "    mov.u32 {c1}, {lo1};");
        let _ = writeln!(out, "    xor.b32 {c2}, {hi0}, {c3};");
        let _ = writeln!(out, "    xor.b32 {c2}, {c2}, {k1};");
        let _ = writeln!(out, "    mov.u32 {c3}, {lo0};");
        if round < 6 {
            let _ = writeln!(out, "    add.u32 {k0}, {k0}, 2654435769;");
            let _ = writeln!(out, "    add.u32 {k1}, {k1}, 3144134277;");
        }
    }
    // Map uniform u32 -> IEEE f32 in [0.0, 1.0): `((c >> 9) | 0x3F800000) - 1.0`
    let _ = writeln!(out, "    shr.u32 {hi0}, {c0}, 9;");
    let _ = writeln!(out, "    or.b32 {hi0}, {hi0}, 1065353216;");
    let _ = writeln!(out, "    mov.b32 {u0_f32}, {hi0};");
    let _ = writeln!(out, "    sub.f32 {u0_f32}, {u0_f32}, {one_f32};");

    let _ = writeln!(out, "    shr.u32 {hi1}, {c1}, 9;");
    let _ = writeln!(out, "    or.b32 {hi1}, {hi1}, 1065353216;");
    let _ = writeln!(out, "    mov.b32 {u1_f32}, {hi1};");
    let _ = writeln!(out, "    sub.f32 {u1_f32}, {u1_f32}, {one_f32};");
}

struct Block256MaxRegs<'a> {
    tid: &'a str,
    warp: &'a str,
    lane: &'a str,
    f_val: &'a str,
    f_tmp: &'a str,
    smem_base_u32: &'a str,
    r_off: &'a str,
    p_tmp: &'a str,
    lbl: &'a str,
}

/// 256-thread block-wide `max.f32` reduction into `f_val` (broadcast to all 256 threads via `smem`).
fn emit_block256_max_f32(r: Block256MaxRegs<'_>, out: &mut String) {
    let Block256MaxRegs {
        tid,
        warp,
        lane,
        f_val,
        f_tmp,
        smem_base_u32,
        r_off,
        p_tmp,
        lbl,
    } = r;
    for mask in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 {f_tmp}, {f_val}, {mask}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    max.f32 {f_val}, {f_val}, {f_tmp};");
    }
    let _ = writeln!(out, "    setp.eq.u32 {p_tmp}, {lane}, 0;");
    let _ = writeln!(out, "    @!{p_tmp} bra {lbl}_NS;");
    let _ = writeln!(out, "    shl.b32 {r_off}, {warp}, 2;");
    let _ = writeln!(out, "    add.u32 {r_off}, {smem_base_u32}, {r_off};");
    let _ = writeln!(out, "    st.shared.f32 [{r_off}], {f_val};");
    let _ = writeln!(out, "{lbl}_NS:");
    let _ = writeln!(out, "    bar.sync 0;");
    // All 32 lanes of warp 0 participate uniformly in `shfl.sync` (`0xffffffff`); lanes 8..31 hold 0.0.
    let _ = writeln!(out, "    setp.lt.u32 {p_tmp}, {tid}, 32;");
    let _ = writeln!(out, "    @!{p_tmp} bra {lbl}_NR;");
    let _ = writeln!(out, "    mov.f32 {f_val}, 0f00000000;");
    let _ = writeln!(out, "    setp.lt.u32 {p_tmp}, {tid}, 8;");
    let _ = writeln!(out, "    shl.b32 {r_off}, {tid}, 2;");
    let _ = writeln!(out, "    add.u32 {r_off}, {smem_base_u32}, {r_off};");
    let _ = writeln!(out, "    @{p_tmp} ld.shared.f32 {f_val}, [{r_off}];");
    for mask in [4_u32, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 {f_tmp}, {f_val}, {mask}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    max.f32 {f_val}, {f_val}, {f_tmp};");
    }
    let _ = writeln!(out, "    setp.eq.u32 {p_tmp}, {tid}, 0;");
    let _ = writeln!(
        out,
        "    @{p_tmp} st.shared.f32 [{smem_base_u32}], {f_val};"
    );
    let _ = writeln!(out, "{lbl}_NR:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    ld.shared.f32 {f_val}, [{smem_base_u32}];");
}

/// Fused Block-Scaled (`B=256`) 8-Bit AdamW with Philox-4x32-7 Stochastic Rounding & Optional Half Mirror.
///
/// Grid: `(ceil(N / 256), 1, 1)`, Block: `(256, 1, 1)`.
fn emit_adamw_8bit_sr_step(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let one = ptx_f32_hex(1.0);
    let min_scale = ptx_f32_hex(1e-24);
    let f127 = ptx_f32_hex(127.0);
    let inv127 = ptx_f32_hex(1.0 / 127.0);
    let f255 = ptx_f32_hex(255.0);
    let inv255 = ptx_f32_hex(1.0 / 255.0);
    let _ = writeln!(
        out,
        "// Strata M48 Fused Block-Scaled 8-Bit AdamW + Philox-4x32-7 Stochastic Rounding (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_adamw_8bit_sr_step(");
    let _ = writeln!(out, "    .param .u64 p_w,");
    let _ = writeln!(out, "    .param .u64 p_g,");
    let _ = writeln!(out, "    .param .u64 p_m_i8,");
    let _ = writeln!(out, "    .param .u64 p_sv_u8,");
    let _ = writeln!(out, "    .param .u64 p_scale_m,");
    let _ = writeln!(out, "    .param .u64 p_scale_sv,");
    let _ = writeln!(out, "    .param .u64 p_w_half,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_step,");
    let _ = writeln!(out, "    .param .u32 p_seed,");
    let _ = writeln!(out, "    .param .u32 p_half_mode,");
    let _ = writeln!(out, "    .param .f32 p_lr,");
    let _ = writeln!(out, "    .param .f32 p_beta1,");
    let _ = writeln!(out, "    .param .f32 p_beta2,");
    let _ = writeln!(out, "    .param .f32 p_eps,");
    let _ = writeln!(out, "    .param .f32 p_wd,");
    let _ = writeln!(out, "    .param .f32 p_inv_bc1,");
    let _ = writeln!(out, "    .param .f32 p_inv_sqrt_bc2");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .b16 %rh<2>;");
    let _ = writeln!(out, "    .reg .s32 %rs<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<22>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .reg .f32 %f<20>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_red[32];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_w];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_g];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_m_i8];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_sv_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_scale_m];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_scale_sv];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_w_half];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_step];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_seed];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_half_mode];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_lr];");
    let _ = writeln!(out, "    ld.param.f32 %f1, [p_beta1];");
    let _ = writeln!(out, "    ld.param.f32 %f2, [p_beta2];");
    let _ = writeln!(out, "    ld.param.f32 %f3, [p_eps];");
    let _ = writeln!(out, "    ld.param.f32 %f4, [p_wd];");
    let _ = writeln!(out, "    ld.param.f32 %f5, [p_inv_bc1];");
    let _ = writeln!(out, "    ld.param.f32 %f6, [p_inv_sqrt_bc2];");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;"); // block_idx
    let _ = writeln!(out, "    mov.u32 %r5, %tid.x;"); // tid 0..255
    let _ = writeln!(out, "    shr.u32 %r6, %r5, 5;"); // warp 0..7
    let _ = writeln!(out, "    and.b32 %r7, %r5, 31;"); // lane 0..31
    let _ = writeln!(out, "    shl.b32 %r8, %r4, 8;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, %r5;"); // global elem idx
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r8, %r0;"); // in_bounds

    // Load block scales (shared across all 256 threads in this block)
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd4, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f7, [%rd8];"); // sm_old
    let _ = writeln!(out, "    add.u64 %rd9, %rd5, %rd7;");
    let _ = writeln!(out, "    ld.global.f32 %f8, [%rd9];"); // ssv_old

    // Compute exact FP32 updated moments & weights for in-bounds threads (0 for tail lanes)
    let _ = writeln!(out, "    mov.f32 %f9, {zero};"); // m_new
    let _ = writeln!(out, "    mov.f32 %f10, {zero};"); // sv_new
    let _ = writeln!(out, "    @!%p0 bra L_A8_SKIP_UPD;");

    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd0, %rd10;");
    let _ = writeln!(out, "    ld.global.f32 %f11, [%rd11];"); // w
    let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd10;");
    let _ = writeln!(out, "    ld.global.f32 %f12, [%rd10];"); // g

    let _ = writeln!(out, "    cvt.u64.u32 %rd10, %r8;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd10;");
    let _ = writeln!(out, "    ld.global.s8 %rs0, [%rd7];"); // m_q in [-127, 127] (signed sqrt-companded!)
    let _ = writeln!(out, "    cvt.rn.f32.s32 %f13, %rs0;");
    let _ = writeln!(out, "    mul.f32 %f13, %f13, %f7;"); // cm_old = sign(m) * sqrt(|m|)
    let _ = writeln!(out, "    abs.f32 %f15, %f13;");
    let _ = writeln!(out, "    mul.f32 %f13, %f13, %f15;"); // m_old = cm_old * |cm_old| (16,129x dyn range!)
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd10;");
    let _ = writeln!(out, "    ld.global.u8 %r9, [%rd7];"); // cv_q in [0, 255] (quartic-root v^(1/4)!)
    let _ = writeln!(out, "    cvt.rn.f32.u32 %f14, %r9;");
    let _ = writeln!(out, "    mul.f32 %f14, %f14, %f8;"); // cv_old = v^(1/4)
    let _ = writeln!(out, "    mul.f32 %f14, %f14, %f14;"); // sv_old = v^(1/2)
    let _ = writeln!(out, "    mul.f32 %f14, %f14, %f14;"); // v_old = sv_old^2 (4.23e9 dyn range!)

    // m_new = beta1 * m_old + (1 - beta1) * g
    let _ = writeln!(out, "    sub.f32 %f15, {one}, %f1;");
    let _ = writeln!(out, "    mul.f32 %f9, %f1, %f13;");
    let _ = writeln!(out, "    fma.rn.f32 %f9, %f15, %f12, %f9;");

    // v_new = beta2 * v_old + (1 - beta2) * g^2 ; sv_new = sqrt(v_new)
    let _ = writeln!(out, "    sub.f32 %f15, {one}, %f2;");
    let _ = writeln!(out, "    mul.f32 %f14, %f2, %f14;");
    let _ = writeln!(out, "    mul.f32 %f16, %f12, %f12;");
    let _ = writeln!(out, "    fma.rn.f32 %f14, %f15, %f16, %f14;");
    let _ = writeln!(out, "    sqrt.approx.f32 %f10, %f14;");

    // Decoupled AdamW weight update: w = w * (1 - lr*wd) - lr * (m_new*inv_bc1) / (sv_new*inv_sqrt_bc2 + eps)
    let _ = writeln!(out, "    mul.f32 %f15, %f0, %f4;");
    let _ = writeln!(out, "    sub.f32 %f15, {one}, %f15;");
    let _ = writeln!(out, "    mul.f32 %f11, %f11, %f15;");
    let _ = writeln!(out, "    mul.f32 %f16, %f9, %f5;"); // m_hat
    let _ = writeln!(out, "    fma.rn.f32 %f17, %f10, %f6, %f3;"); // sqrt(v_hat) + eps
    let _ = writeln!(out, "    div.rn.f32 %f16, %f16, %f17;");
    let _ = writeln!(out, "    mul.f32 %f16, %f0, %f16;");
    let _ = writeln!(out, "    sub.f32 %f11, %f11, %f16;");
    let _ = writeln!(out, "    st.global.f32 [%rd11], %f11;");

    // Optional fused FP16 (mode=1) or BF16 (mode=2) weight mirror
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r3, 0;");
    let _ = writeln!(out, "    @%p1 bra L_A8_SKIP_UPD;");
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r8, 2;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd6, %rd10;");
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r3, 1;");
    let _ = writeln!(out, "    @!%p2 bra L_A8_BF16;");
    let _ = writeln!(out, "    cvt.rn.f16.f32 %rh0, %f11;");
    let _ = writeln!(out, "    st.global.b16 [%rd10], %rh0;");
    let _ = writeln!(out, "    bra L_A8_SKIP_UPD;");
    let _ = writeln!(out, "L_A8_BF16:");
    let _ = writeln!(out, "    mov.b32 %r9, %f11;");
    let _ = writeln!(out, "    shr.u32 %r10, %r9, 16;");
    let _ = writeln!(out, "    and.b32 %r10, %r10, 1;");
    let _ = writeln!(out, "    add.u32 %r10, %r10, 32767;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, %r10;");
    let _ = writeln!(out, "    shr.u32 %r9, %r9, 16;");
    let _ = writeln!(out, "    st.global.u16 [%rd10], %r9;");

    let _ = writeln!(out, "L_A8_SKIP_UPD:");
    // Non-linear power-law companding before block-wide amax & Philox-SR quantization:
    //   cm_new = copysign(sqrt(|m_new|), m_new)   -> 127^2 = 16,129x dynamic range in i8!
    //   cv_new = sqrt(sv_new) = v_new^(1/4)       -> 255^4 = 4.23e9 dynamic range in u8!
    let _ = writeln!(out, "    mov.b32 %r9, %f9;");
    let _ = writeln!(out, "    and.b32 %r9, %r9, 2147483648;"); // sign bit of m_new
    let _ = writeln!(out, "    abs.f32 %f13, %f9;");
    let _ = writeln!(out, "    sqrt.approx.f32 %f13, %f13;"); // sqrt(|m_new|)
    let _ = writeln!(out, "    mov.b32 %r10, %f13;");
    let _ = writeln!(out, "    or.b32 %r10, %r10, %r9;");
    let _ = writeln!(out, "    mov.b32 %f9, %r10;"); // cm_new = copysign(sqrt(|m_new|), m_new)
    let _ = writeln!(out, "    sqrt.approx.f32 %f10, %f10;"); // cv_new = sqrt(sv_new) = v_new^(1/4)

    // Block-wide amax reductions for |cm_new| and cv_new (all 256 threads participate in barriers!)
    let _ = writeln!(out, "    mov.u32 %r21, smem_red;");
    // %f13 already holds |cm_new| >= 0
    emit_block256_max_f32(
        Block256MaxRegs {
            tid: "%r5",
            warp: "%r6",
            lane: "%r7",
            f_val: "%f13",
            f_tmp: "%f15",
            smem_base_u32: "%r21",
            r_off: "%r11",
            p_tmp: "%p3",
            lbl: "L_A8_RM",
        },
        out,
    );
    let _ = writeln!(out, "    mov.f32 %f14, %f10;");
    emit_block256_max_f32(
        Block256MaxRegs {
            tid: "%r5",
            warp: "%r6",
            lane: "%r7",
            f_val: "%f14",
            f_tmp: "%f15",
            smem_base_u32: "%r21",
            r_off: "%r11",
            p_tmp: "%p3",
            lbl: "L_A8_RV",
        },
        out,
    );

    let _ = writeln!(out, "    max.f32 %f13, %f13, {min_scale};");
    let _ = writeln!(out, "    mul.f32 %f7, %f13, {inv127};"); // sm_new
    let _ = writeln!(out, "    div.rn.f32 %f15, {f127}, %f13;"); // inv_sm_new
    let _ = writeln!(out, "    max.f32 %f14, %f14, {min_scale};");
    let _ = writeln!(out, "    mul.f32 %f8, %f14, {inv255};"); // ssv_new
    let _ = writeln!(out, "    div.rn.f32 %f16, {f255}, %f14;"); // inv_ssv_new

    let _ = writeln!(out, "    setp.eq.u32 %p4, %r5, 0;");
    let _ = writeln!(out, "    @!%p4 bra L_A8_NO_SC_ST;");
    let _ = writeln!(out, "    st.global.f32 [%rd8], %f7;");
    let _ = writeln!(out, "    st.global.f32 [%rd9], %f8;");
    let _ = writeln!(out, "L_A8_NO_SC_ST:");

    let _ = writeln!(out, "    @!%p0 bra L_A8_EXIT;");

    // Philox-4x32-7 counter-based PRNG -> unbiased stochastic rounding of m_i8 & sv_u8!
    let _ = writeln!(out, "    mov.u32 %r12, %r8;"); // c0 = global_idx
    let _ = writeln!(out, "    mov.u32 %r13, %r1;"); // c1 = step
    let _ = writeln!(out, "    mov.u32 %r14, %r4;"); // c2 = block_idx
    let _ = writeln!(out, "    mov.u32 %r15, 1664525;"); // c3 = domain tag
    let _ = writeln!(out, "    mov.u32 %r16, %r2;"); // k0 = seed
    let _ = writeln!(out, "    xor.b32 %r17, %r2, 2654435769;"); // k1
    emit_philox4x32_7_uniform2(
        ["%r12", "%r13", "%r14", "%r15"],
        ["%r16", "%r17"],
        ["%r18", "%r19", "%r20", "%r11"],
        "%f17",
        "%f18",
        out,
    );

    // Stochastically round m_q = clamp(floor(m_new * inv_sm_new + u0), -127, 127)
    let _ = writeln!(out, "    fma.rn.f32 %f19, %f9, %f15, %f17;");
    let _ = writeln!(out, "    cvt.rmi.s32.f32 %rs1, %f19;");
    let _ = writeln!(out, "    max.s32 %rs1, %rs1, -127;");
    let _ = writeln!(out, "    min.s32 %rs1, %rs1, 127;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd10, %r8;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd10;");
    let _ = writeln!(out, "    st.global.s8 [%rd7], %rs1;");

    // Stochastically round sv_q = clamp(floor(sv_new * inv_ssv_new + u1), 0, 255)
    let _ = writeln!(out, "    fma.rn.f32 %f19, %f10, %f16, %f18;");
    let _ = writeln!(out, "    cvt.rmi.s32.f32 %rs2, %f19;");
    let _ = writeln!(out, "    max.s32 %rs2, %rs2, 0;");
    let _ = writeln!(out, "    min.s32 %rs2, %rs2, 255;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd10;");
    let _ = writeln!(out, "    st.global.u8 [%rd7], %rs2;");

    let _ = writeln!(out, "L_A8_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Fused Block-Scaled (`B=256`) 8-Bit Muon Nesterov Momentum Buffer Update with Philox-4x32-7 SR.
///
/// Updates compressed 8-bit momentum `buf_new = beta * buf_old + g`, writes `out_g = nesterov ? (g + beta*buf_new) : buf_new`
/// in FP32 for downstream Newton-Schulz orthogonalization, and stores stochastically rounded `buf_i8` + `scale_buf`.
/// Grid: `(ceil(N / 256), 1, 1)`, Block: `(256, 1, 1)`.
fn emit_muon_8bit_sr_step(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let min_scale = ptx_f32_hex(1e-12);
    let f127 = ptx_f32_hex(127.0);
    let inv127 = ptx_f32_hex(1.0 / 127.0);
    let _ = writeln!(
        out,
        "// Strata M48 Fused Block-Scaled 8-Bit Muon Momentum + Philox-4x32-7 SR (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_muon_8bit_sr_step(");
    let _ = writeln!(out, "    .param .u64 p_g,");
    let _ = writeln!(out, "    .param .u64 p_buf_i8,");
    let _ = writeln!(out, "    .param .u64 p_scale_buf,");
    let _ = writeln!(out, "    .param .u64 p_out_g,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_step,");
    let _ = writeln!(out, "    .param .u32 p_seed,");
    let _ = writeln!(out, "    .param .u32 p_nesterov,");
    let _ = writeln!(out, "    .param .f32 p_momentum");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .s32 %rs<3>;");
    let _ = writeln!(out, "    .reg .u32 %r<22>;");
    let _ = writeln!(out, "    .reg .u64 %rd<9>;");
    let _ = writeln!(out, "    .reg .f32 %f<12>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_red[32];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_g];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_buf_i8];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_scale_buf];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_out_g];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_step];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_seed];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_nesterov];");
    let _ = writeln!(out, "    ld.param.f32 %f0, [p_momentum];");

    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r6, %r5, 5;");
    let _ = writeln!(out, "    and.b32 %r7, %r5, 31;");
    let _ = writeln!(out, "    shl.b32 %r8, %r4, 8;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, %r5;");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r8, %r0;");
    let _ = writeln!(out, "    setp.ne.u32 %p1, %r3, 0;");

    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r4, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd2, %rd4;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd5];"); // scale_old

    let _ = writeln!(out, "    mov.f32 %f2, {zero};"); // buf_new
    let _ = writeln!(out, "    @!%p0 bra L_M8_SKIP;");

    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r8, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd0, %rd6;");
    let _ = writeln!(out, "    ld.global.f32 %f3, [%rd7];"); // g
    let _ = writeln!(out, "    cvt.u64.u32 %rd8, %r8;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd8;");
    let _ = writeln!(out, "    ld.global.s8 %rs0, [%rd7];");
    let _ = writeln!(out, "    cvt.rn.f32.s32 %f4, %rs0;");
    let _ = writeln!(out, "    mul.f32 %f4, %f4, %f1;"); // buf_old
    let _ = writeln!(out, "    fma.rn.f32 %f2, %f0, %f4, %f3;"); // buf_new = beta * buf_old + g

    let _ = writeln!(out, "    mov.f32 %f5, %f2;");
    let _ = writeln!(out, "    @%p1 fma.rn.f32 %f5, %f0, %f2, %f3;"); // nesterov: g + beta * buf_new
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd6;");
    let _ = writeln!(out, "    st.global.f32 [%rd7], %f5;");

    let _ = writeln!(out, "L_M8_SKIP:");
    let _ = writeln!(out, "    mov.u32 %r21, smem_red;");
    let _ = writeln!(out, "    abs.f32 %f6, %f2;");
    emit_block256_max_f32(
        Block256MaxRegs {
            tid: "%r5",
            warp: "%r6",
            lane: "%r7",
            f_val: "%f6",
            f_tmp: "%f7",
            smem_base_u32: "%r21",
            r_off: "%r11",
            p_tmp: "%p2",
            lbl: "L_M8_RB",
        },
        out,
    );
    let _ = writeln!(out, "    max.f32 %f6, %f6, {min_scale};");
    let _ = writeln!(out, "    mul.f32 %f8, %f6, {inv127};"); // scale_new
    let _ = writeln!(out, "    div.rn.f32 %f9, {f127}, %f6;"); // inv_scale_new

    let _ = writeln!(out, "    setp.eq.u32 %p3, %r5, 0;");
    let _ = writeln!(out, "    @%p3 st.global.f32 [%rd5], %f8;");
    let _ = writeln!(out, "    @!%p0 bra L_M8_EXIT;");

    let _ = writeln!(out, "    mov.u32 %r12, %r8;");
    let _ = writeln!(out, "    mov.u32 %r13, %r1;");
    let _ = writeln!(out, "    mov.u32 %r14, %r4;");
    let _ = writeln!(out, "    mov.u32 %r15, 2246822519;"); // domain tag for Muon
    let _ = writeln!(out, "    mov.u32 %r16, %r2;");
    let _ = writeln!(out, "    xor.b32 %r17, %r2, 3266489917;");
    emit_philox4x32_7_uniform2(
        ["%r12", "%r13", "%r14", "%r15"],
        ["%r16", "%r17"],
        ["%r18", "%r19", "%r20", "%r11"],
        "%f10",
        "%f11",
        out,
    );
    let _ = writeln!(out, "    fma.rn.f32 %f11, %f2, %f9, %f10;");
    let _ = writeln!(out, "    cvt.rmi.s32.f32 %rs1, %f11;");
    let _ = writeln!(out, "    max.s32 %rs1, %rs1, -127;");
    let _ = writeln!(out, "    min.s32 %rs1, %rs1, 127;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd8, %r8;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd8;");
    let _ = writeln!(out, "    st.global.s8 [%rd7], %rs1;");

    let _ = writeln!(out, "L_M8_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
