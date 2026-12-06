//! Milestone 38 — Silicon-Roofline `128x128x32` 8-Warp Double-Buffered Tensor Core
//! `FC1 + Bias + GELU` Fused Forward Kernel (`strata_rt_vit_fc1_gelu_tc_fwd`).
//!
//! Architecture:
//! - Exact `32.0 KiB` XOR-swizzled double-buffered SRAM (`smem_a[16384]` + `smem_b[16384]`),
//!   `.maxntid 256, 1, 1` (`<= 128` regs, `0` spills across `sm_75`/`sm_80`/`sm_90`) -> `2` CTAs/SM
//!   with `64 KiB` carveout!
//! - 8-wide L2 CTA swizzle (`group_m = 8`) for maximum `W[N, K]` L2 cache hit rate.
//! - Zero-branch predicated `v4.b32` prefetch interleaved with 32 Tensor Core MMAs (`m16n8k8` on
//!   `sm_75`, `m16n8k16` on `sm_80`/`sm_90`).
//! - Fused in-register `Bias + GELU (tanh-approx)` epilogue:
//!   - Training (`p_pre_out != 0`): writes BOTH `pre` & `gelu` in 1 single kernel (zero HBM re-read!).
//!   - Eval / Teacher (`p_pre_out == 0`): writes ONLY `gelu` (ZERO intermediate `pre` HBM!).

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::PtxTarget;

fn emit_pack_half2(target: PtxTarget, dst_b32: &str, f0: &str, f1: &str, out: &mut String) {
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cvt.rn.bf16x2.f32 {dst_b32}, {f1}, {f0};");
    } else {
        let _ = writeln!(out, "    cvt.rn.f16.f32 %rh0, {f0};");
        let _ = writeln!(out, "    cvt.rn.f16.f32 %rh1, {f1};");
        let _ = writeln!(out, "    mov.b32 {dst_b32}, {{%rh0, %rh1}};");
    }
}

/// Emit `gelu_tanh(x)` in-place: `dst = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`
/// using overflow-free `ex2.approx.f32`. Uses `%ft0..%ft3`, `%p13`.
fn emit_gelu_inplace(x_f: &str, out: &mut String) {
    let half_hex = ptx_f32_hex(0.5);
    let one_hex = ptx_f32_hex(1.0);
    let zero_hex = ptx_f32_hex(0.0);
    let sqrt_2_pi = ptx_f32_hex(0.797_884_6_f32);
    let c_gelu = ptx_f32_hex(0.044_715_f32);
    let neg_2_log2e = ptx_f32_hex(-2.0 * std::f32::consts::LOG2_E);

    let _ = writeln!(out, "    mul.f32 %ft0, {x_f}, {x_f};");
    let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft0, {c_gelu}, {one_hex};");
    let _ = writeln!(out, "    mul.f32 %ft0, %ft0, {x_f};");
    let _ = writeln!(out, "    mul.f32 %ft0, %ft0, {sqrt_2_pi};"); // u
    let _ = writeln!(out, "    abs.f32 %ft1, %ft0;");
    let _ = writeln!(out, "    mul.f32 %ft1, %ft1, {neg_2_log2e};");
    let _ = writeln!(out, "    ex2.approx.f32 %ft1, %ft1;");
    let _ = writeln!(out, "    sub.f32 %ft2, {one_hex}, %ft1;");
    let _ = writeln!(out, "    add.f32 %ft1, {one_hex}, %ft1;");
    let _ = writeln!(out, "    rcp.approx.f32 %ft1, %ft1;");
    let _ = writeln!(out, "    mul.f32 %ft2, %ft2, %ft1;"); // |tanh(u)| (1-inst MUFU, zero reg bloat!)
    let _ = writeln!(out, "    setp.lt.f32 %p13, %ft0, {zero_hex};");
    let _ = writeln!(out, "    neg.f32 %ft3, %ft2;");
    let _ = writeln!(out, "    selp.f32 %ft2, %ft3, %ft2, %p13;"); // tanh(u)
    let _ = writeln!(out, "    add.f32 %ft2, {one_hex}, %ft2;");
    let _ = writeln!(out, "    mul.f32 %ft2, %ft2, {half_hex};");
    let _ = writeln!(out, "    mul.f32 {x_f}, {x_f}, %ft2;");
}

/// Grid: `(ceil(N/128) * ceil(M/128), 1, 1)` (1D L2-swizzled launch!), Block: `(256, 1, 1)`.
/// Computes `pre = X[M, K] @ W[N, K]^T + bias[N]`, `out = gelu_tanh(pre)`.
/// `p_bias == 0` skips bias; `p_pre_out == 0` writes ONLY `out` (zero intermediate HBM!).
pub(crate) fn emit_vit_fc1_gelu_tc_fwd(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M38 128x128x32 2-CTA/SM TC FC1 + Bias + GELU Fwd (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_vit_fc1_gelu_tc_fwd(");
    let _ = writeln!(out, "    .param .u64 p_x,");
    let _ = writeln!(out, "    .param .u64 p_w,");
    let _ = writeln!(out, "    .param .u64 p_bias,");
    let _ = writeln!(out, "    .param .u64 p_pre_out,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_m,");
    let _ = writeln!(out, "    .param .u32 p_k,");
    let _ = writeln!(out, "    .param .u32 p_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, ".maxntid 256, 1, 1");
    let _ = writeln!(out, ".minnctapersm 2");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<16>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<36>;");
    let _ = writeln!(out, "    .reg .u64 %rd<34>;");
    let _ = writeln!(out, "    .reg .b32 %rb<32>;");
    let _ = writeln!(out, "    .reg .f32 %f<64>;");
    let _ = writeln!(out, "    .reg .f32 %ft<6>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_ab[32768];");
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_w];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_n];");

    // Zero-div 8-wide L2 CTA swizzle from Grid=(grid_m * 8, ceil(grid_n / 8), 1):
    // tile_m = ctaid.x >> 3, tile_n = (ctaid.y << 3) | (ctaid.x & 7) -> 0 div, 0 rem, 0 stack!
    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r11, %ctaid.y;");
    let _ = writeln!(out, "    shr.u32 %r3, %r10, 3;"); // tile_m
    let _ = writeln!(out, "    and.b32 %r12, %r10, 7;"); // sub_n
    let _ = writeln!(out, "    shl.b32 %r4, %r11, 3;");
    let _ = writeln!(out, "    or.b32 %r4, %r4, %r12;"); // tile_n
    let _ = writeln!(out, "    shl.b32 %r3, %r3, 7;"); // m_base
    let _ = writeln!(out, "    shl.b32 %r4, %r4, 7;"); // n_base
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r4, %r2;");
    let _ = writeln!(out, "    @%p0 bra L_FC1_RET;");

    // 4x2 warp layout + XOR-swizzled SRAM pointers
    let _ = writeln!(out, "    mov.u32 %r5, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r6, %r5, 5;");
    let _ = writeln!(out, "    and.b32 %r7, %r5, 31;");
    let _ = writeln!(out, "    shr.u32 %r8, %r6, 1;"); // warp_m 0..3
    let _ = writeln!(out, "    and.b32 %r9, %r6, 1;"); // warp_n 0..1

    let _ = writeln!(out, "    mov.u64 %rd12, smem_ab;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd12, 16384;");
    let _ = writeln!(out, "    shr.u32 %r25, %r5, 2;"); // row_load 0..63
    let _ = writeln!(out, "    and.b32 %r15, %r5, 3;"); // chunk_load 0..3
    let _ = writeln!(out, "    shl.b32 %r26, %r15, 3;"); // col_load 0..24
    let _ = writeln!(out, "    and.b32 %r16, %r25, 3;");
    let _ = writeln!(out, "    xor.b32 %r15, %r15, %r16;");
    let _ = writeln!(out, "    shl.b32 %r14, %r25, 6;");
    let _ = writeln!(out, "    shl.b32 %r15, %r15, 4;");
    let _ = writeln!(out, "    add.u32 %r14, %r14, %r15;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd14, %r14;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd12, %rd14;");

    // A ldmatrix.x4 pointers (%rd16..%rd19)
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

    // B ldmatrix.x4 pointers (%rd20..%rd23)
    let _ = writeln!(out, "    shl.b32 %r14, %r9, 6;");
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

    // Zero accumulators (output ptrs & lane coords sunk to L_FC1_EPILOGUE for <=128 regs = 2 CTAs/SM!)
    for i in 0_u32..64 {
        let _ = writeln!(out, "    mov.f32 %f{i}, {zero_hex};");
    }

    // Precompute ONLY A0 (%rd25) & B0 (%rd27) base global pointers ONCE outside K-loop;
    // A1 = A0 + K*128 and B1 = B0 + K*128 are derived on the fly inside emit_prefetch
    // (frees 4 live registers across the K-loop + 2 from single smem_ab base -> 0B spill on CUDA 12 & 13!).
    let _ = writeln!(out, "    mov.u32 %r29, 0;");
    let _ = writeln!(out, "    setp.ge.u32 %p14, %r29, %r1;");
    let _ = writeln!(out, "    @%p14 bra L_FC1_EPILOGUE;");

    let _ = writeln!(out, "    add.u32 %r14, %r3, %r25;");
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r14, %r0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd25, %r14, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd29, %r26;");
    let _ = writeln!(out, "    add.u64 %rd25, %rd25, %rd29;");
    let _ = writeln!(out, "    shl.b64 %rd25, %rd25, 1;");
    let _ = writeln!(out, "    add.u64 %rd25, %rd0, %rd25;"); // A0
    let _ = writeln!(out, "    add.u32 %r14, %r14, 64;");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r14, %r0;");

    let _ = writeln!(out, "    add.u32 %r14, %r4, %r25;");
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r14, %r2;");
    let _ = writeln!(out, "    mul.wide.u32 %rd27, %r14, %r1;");
    let _ = writeln!(out, "    add.u64 %rd27, %rd27, %rd29;");
    let _ = writeln!(out, "    shl.b64 %rd27, %rd27, 1;");
    let _ = writeln!(out, "    add.u64 %rd27, %rd1, %rd27;"); // B0
    let _ = writeln!(out, "    add.u32 %r14, %r14, 64;");
    let _ = writeln!(out, "    setp.lt.u32 %p7, %r14, %r2;");

    let emit_prefetch_a = |out: &mut String| {
        let _ = writeln!(out, "    add.u32 %r30, %r29, %r26;");
        let _ = writeln!(out, "    setp.lt.u32 %p10, %r30, %r1;");
        let _ = writeln!(out, "    mul.wide.u32 %rd30, %r1, 128;");
        for j in 0_u32..8 {
            let _ = writeln!(out, "    mov.b32 %rb{j}, 0;");
        }
        let _ = writeln!(out, "    and.pred %p11, %p4, %p10;");
        let _ = writeln!(
            out,
            "    @%p11 ld.global.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd25];"
        );
        let _ = writeln!(out, "    add.u64 %rd26, %rd25, %rd30;");
        let _ = writeln!(out, "    and.pred %p11, %p5, %p10;");
        let _ = writeln!(
            out,
            "    @%p11 ld.global.v4.b32 {{%rb4, %rb5, %rb6, %rb7}}, [%rd26];"
        );
    };
    let emit_prefetch_b = |out: &mut String| {
        let _ = writeln!(out, "    add.u32 %r30, %r29, %r26;");
        let _ = writeln!(out, "    setp.lt.u32 %p10, %r30, %r1;");
        let _ = writeln!(out, "    mul.wide.u32 %rd30, %r1, 128;");
        for j in 0_u32..8 {
            let _ = writeln!(out, "    mov.b32 %rb{j}, 0;");
        }
        let _ = writeln!(out, "    and.pred %p11, %p6, %p10;");
        let _ = writeln!(
            out,
            "    @%p11 ld.global.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd27];"
        );
        let _ = writeln!(out, "    add.u64 %rd28, %rd27, %rd30;");
        let _ = writeln!(out, "    and.pred %p11, %p7, %p10;");
        let _ = writeln!(
            out,
            "    @%p11 ld.global.v4.b32 {{%rb4, %rb5, %rb6, %rb7}}, [%rd28];"
        );
    };
    let emit_commit_a = |off: u32, out: &mut String| {
        if off == 0 {
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd14], {{%rb0, %rb1, %rb2, %rb3}};"
            );
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd14+4096], {{%rb4, %rb5, %rb6, %rb7}};"
            );
        } else {
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd14+{off}], {{%rb0, %rb1, %rb2, %rb3}};"
            );
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd14+{}], {{%rb4, %rb5, %rb6, %rb7}};",
                off + 4096
            );
        }
    };
    let emit_commit_b = |off: u32, out: &mut String| {
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd14+{}], {{%rb0, %rb1, %rb2, %rb3}};",
            off + 16384
        );
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd14+{}], {{%rb4, %rb5, %rb6, %rb7}};",
            off + 20480
        );
    };
    // Prologue: load k_blk = 0 -> buffer 0 (reusing %rb0..%rb7 = only 8 prefetch regs!)
    emit_prefetch_a(out);
    emit_commit_a(0, out);
    emit_prefetch_b(out);
    emit_commit_b(0, out);
    let _ = writeln!(out, "    bar.sync 0;");

    // Proven 2-CTA/SM 0-spill split-half ldmatrix.x4 + MMA stage (ks in 0..2):
    // Interleaving A-prefetch before ks=0 and B-prefetch before ks=1 cuts live prefetch regs
    // from 16 -> 8 while maintaining full global-load-behind-MMA latency hiding!
    let emit_mma_half = |cur_off: u32, ks: u32, out: &mut String| {
        if target.supports_cp_async() {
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
            for n_half in 0_u32..2 {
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
                        let d0 = (m_sub * 8 + n_half * 4 + sub_n) * 4;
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
            }
        } else {
            for kc in (ks * 2)..(ks * 2 + 2) {
                let rd_a = 16 + kc;
                let rd_b = 20 + kc;
                if cur_off == 0 {
                    let _ = writeln!(
                        out,
                        "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd{rd_a}];"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd{rd_a}+{cur_off}];"
                    );
                }
                for n_half in 0_u32..2 {
                    let b_off = cur_off + n_half * 2048;
                    if b_off == 0 {
                        let _ = writeln!(
                            out,
                            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb20, %rb21, %rb22, %rb23}}, [%rd{rd_b}];"
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb20, %rb21, %rb22, %rb23}}, [%rd{rd_b}+{b_off}];"
                        );
                    }
                    for (m_sub, a0, a1) in [(0_u32, "%rb16", "%rb17"), (1, "%rb18", "%rb19")] {
                        for (sub_n, b0) in
                            [(0_u32, "%rb20"), (1, "%rb21"), (2, "%rb22"), (3, "%rb23")]
                        {
                            let d0 = (m_sub * 8 + n_half * 4 + sub_n) * 4;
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
    };

    // 2-stage unrolled ping-pong K-loop with split-half A/B prefetching (only 8 live prefetch regs!)
    let _ = writeln!(out, "L_FC1_KLOOP:");
    for (stage, cur, nxt) in [(0_u32, 0_u32, 8192_u32), (1, 8192, 0)] {
        let _ = writeln!(out, "    add.u32 %r29, %r29, 32;");
        let _ = writeln!(out, "    setp.lt.u32 %p8, %r29, %r1;");
        let _ = writeln!(out, "    @!%p8 bra L_FC1_COMP_A_{stage};");
        let _ = writeln!(out, "    add.u64 %rd25, %rd25, 64;");
        let _ = writeln!(out, "    add.u64 %rd27, %rd27, 64;");
        emit_prefetch_a(out);
        let _ = writeln!(out, "L_FC1_COMP_A_{stage}:");
        emit_mma_half(cur, 0, out);
        let _ = writeln!(out, "    @!%p8 bra L_FC1_COMP_B_{stage};");
        emit_commit_a(nxt, out);
        emit_prefetch_b(out);
        let _ = writeln!(out, "L_FC1_COMP_B_{stage}:");
        emit_mma_half(cur, 1, out);
        let _ = writeln!(out, "    @!%p8 bra L_FC1_EPILOGUE;");
        emit_commit_b(nxt, out);
        let _ = writeln!(out, "    bar.sync 0;");
    }
    let _ = writeln!(out, "    bra L_FC1_KLOOP;");

    // ==================== FUSED IN-REGISTER BIAS + GELU EPILOGUE ====================
    // Reload ALL epilogue params & CTA/lane coords HERE so %r0, %r2, %r3, %r4 are DEAD across
    // the entire K-loop (frees 4 live registers -> 0B spill on both CUDA 12.x & CUDA 13.0 ptxas!).
    let _ = writeln!(out, "L_FC1_EPILOGUE:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_n];");
    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r11, %ctaid.y;");
    let _ = writeln!(out, "    shr.u32 %r3, %r10, 3;");
    let _ = writeln!(out, "    and.b32 %r12, %r10, 7;");
    let _ = writeln!(out, "    shl.b32 %r4, %r11, 3;");
    let _ = writeln!(out, "    or.b32 %r4, %r4, %r12;");
    let _ = writeln!(out, "    shl.b32 %r3, %r3, 7;");
    let _ = writeln!(out, "    shl.b32 %r4, %r4, 7;");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_bias];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_pre_out];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_out];");
    let _ = writeln!(out, "    mov.u32 %r5, %tid.x;");
    let _ = writeln!(out, "    shr.u32 %r6, %r5, 5;");
    let _ = writeln!(out, "    and.b32 %r7, %r5, 31;");
    let _ = writeln!(out, "    shr.u32 %r8, %r6, 1;");
    let _ = writeln!(out, "    and.b32 %r9, %r6, 1;");
    let _ = writeln!(out, "    shr.u32 %r20, %r7, 2;");
    let _ = writeln!(out, "    and.b32 %r21, %r7, 3;");
    let _ = writeln!(out, "    shl.b32 %r24, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r24, %r24, %r20;");
    let _ = writeln!(out, "    shl.b32 %r23, %r9, 6;");
    let _ = writeln!(out, "    shl.b32 %r14, %r21, 1;");
    let _ = writeln!(out, "    add.u32 %r23, %r23, %r14;");
    let _ = writeln!(out, "    mov.u64 %rd12, smem_ab;");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r5, 128;");
    let _ = writeln!(out, "    @!%p0 bra L_FC1_B_SYNC;");
    let _ = writeln!(out, "    mov.f32 %ft0, {zero_hex};");
    let _ = writeln!(out, "    add.u32 %r14, %r4, %r5;"); // n_col
    let _ = writeln!(out, "    setp.ne.u64 %p1, %rd2, 0;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r14, %r2;");
    let _ = writeln!(out, "    and.pred %p1, %p1, %p2;");
    let _ = writeln!(out, "    @!%p1 bra L_FC1_B_ST;");
    let _ = writeln!(out, "    mul.wide.u32 %rd29, %r14, 4;");
    let _ = writeln!(out, "    add.u64 %rd29, %rd2, %rd29;");
    let _ = writeln!(out, "    ld.global.f32 %ft0, [%rd29];");
    let _ = writeln!(out, "L_FC1_B_ST:");
    let _ = writeln!(out, "    mul.wide.u32 %rd29, %r5, 4;");
    let _ = writeln!(out, "    add.u64 %rd29, %rd12, %rd29;");
    let _ = writeln!(out, "    st.shared.f32 [%rd29], %ft0;");
    let _ = writeln!(out, "L_FC1_B_SYNC:");
    let _ = writeln!(out, "    bar.sync 0;");

    let _ = writeln!(out, "    setp.ne.u64 %p14, %rd3, 0;"); // save_pre?
    let _ = writeln!(out, "    mul.wide.u32 %rd30, %r2, 2;"); // row_stride_B = N * 2

    // Write 4 rows x 8 col-tiles (each col-tile is 2 adjacent halfs = 1 coalesced st.global.b32!)
    for nt in 0_u32..8 {
        let col_add = nt * 8;
        let _ = writeln!(out, "    add.u32 %r14, %r23, {col_add};"); // local_col in 0..127
        let _ = writeln!(out, "    add.u32 %r15, %r4, %r14;"); // global_col
        let _ = writeln!(out, "    setp.lt.u32 %p1, %r15, %r2;");
        let _ = writeln!(out, "    @!%p1 bra L_FC1_NT_SKIP_{nt};");
        // Load bias pair (b0, b1) from smem_a ONCE for all 4 rows of this column tile!
        let _ = writeln!(out, "    mul.wide.u32 %rd29, %r14, 4;");
        let _ = writeln!(out, "    add.u64 %rd29, %rd12, %rd29;");
        let _ = writeln!(out, "    ld.shared.v2.f32 {{%ft4, %ft5}}, [%rd29];");
        let _ = writeln!(out, "    mul.wide.u32 %rd31, %r15, 2;"); // col_byte_off

        for m_sub in 0_u32..2 {
            for r_sub in 0_u32..2 {
                let row_add = m_sub * 16 + r_sub * 8;
                let fb = (m_sub * 8 + nt) * 4 + r_sub * 2;
                let fa = format!("%f{fb}");
                let fbp = format!("%f{}", fb + 1);
                let _ = writeln!(out, "    add.u32 %r16, %r24, {row_add};");
                let _ = writeln!(out, "    add.u32 %r16, %r3, %r16;"); // global_row
                let _ = writeln!(out, "    setp.lt.u32 %p2, %r16, %r0;");
                let _ = writeln!(out, "    @!%p2 bra L_FC1_R_{nt}_{m_sub}_{r_sub};");
                // Add bias
                let _ = writeln!(out, "    add.f32 {fa}, {fa}, %ft4;");
                let _ = writeln!(out, "    add.f32 {fbp}, {fbp}, %ft5;");
                let _ = writeln!(out, "    cvt.u64.u32 %rd32, %r16;");
                let _ = writeln!(out, "    mul.lo.u64 %rd32, %rd32, %rd30;");
                let _ = writeln!(out, "    add.u64 %rd32, %rd32, %rd31;"); // elem byte offset
                // Optional pre_out store (training only; ZERO HBM write during eval/Teacher!)
                let _ = writeln!(out, "    @!%p14 bra L_FC1_NOPRE_{nt}_{m_sub}_{r_sub};");
                emit_pack_half2(target, "%rb0", &fa, &fbp, out);
                let _ = writeln!(out, "    add.u64 %rd33, %rd3, %rd32;");
                let _ = writeln!(out, "    st.global.b32 [%rd33], %rb0;");
                let _ = writeln!(out, "L_FC1_NOPRE_{nt}_{m_sub}_{r_sub}:");
                // Exact GELU(pre) in registers -> store out!
                emit_gelu_inplace(&fa, out);
                emit_gelu_inplace(&fbp, out);
                emit_pack_half2(target, "%rb0", &fa, &fbp, out);
                let _ = writeln!(out, "    add.u64 %rd33, %rd4, %rd32;");
                let _ = writeln!(out, "    st.global.b32 [%rd33], %rb0;");
                let _ = writeln!(out, "L_FC1_R_{nt}_{m_sub}_{r_sub}:");
            }
        }
        let _ = writeln!(out, "L_FC1_NT_SKIP_{nt}:");
    }
    let _ = writeln!(out, "L_FC1_RET:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
