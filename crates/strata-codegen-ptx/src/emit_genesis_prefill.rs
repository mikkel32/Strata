//! Milestone 95 — Zero-Sync Batched GPU Prefill PTX Kernels for `GENESIS-3`
//! (`#![forbid(unsafe_code)]`, `0` stack / `0` spills across `sm_75..sm_100a`).
//!
//! Eliminates all ~72 synchronous WDDM host round-trips from `GpuGenesisWorker` prompt prefill,
//! collapsing 25–128-token IDE FIM prompt prefill from ~84 ms to `< 15 ms` on RTX 2070 SUPER while
//! leaving updated SSM/Conv1d states in place on GPU for `380+ tok/s` CUDA-Graphed `M = 1` decode.

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;

/// Append all 8 batched zero-sync GENESIS prefill PTX kernels to `out`.
pub(crate) fn emit_genesis_prefill_kernels(out: &mut String) {
    emit_engram_add_batched(out);
    out.push('\n');
    emit_rec_prep_batched(out);
    out.push('\n');
    emit_htd_to_td(out);
    out.push('\n');
    emit_conv1d_batched(out);
    out.push('\n');
    emit_ttt_prep_batched(out);
    out.push('\n');
    emit_ln32_transpose_batched(out);
    out.push('\n');
    emit_swiglu_scale_batched(out);
    out.push('\n');
    emit_resid_scale_batched(out);
}

fn emit_warp_reduce_sum(out: &mut String, val: &str, tmp: &str) {
    for off in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "\tshfl.sync.bfly.b32 {tmp}, {val}, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "\tadd.f32 {val}, {val}, {tmp};");
    }
}

fn emit_sigmoid_clamped(out: &mut String, dst: &str, x: &str, tmp: &str) {
    let neg_log2e = ptx_f32_hex(-std::f32::consts::LOG2_E);
    let one = ptx_f32_hex(1.0);
    let lo = ptx_f32_hex(-20.0);
    let hi = ptx_f32_hex(20.0);
    let _ = writeln!(out, "\tmax.f32 {tmp}, {x}, {lo};");
    let _ = writeln!(out, "\tmin.f32 {tmp}, {tmp}, {hi};");
    let _ = writeln!(out, "\tmul.f32 {tmp}, {tmp}, {neg_log2e};");
    let _ = writeln!(out, "\tex2.approx.f32 {tmp}, {tmp};");
    let _ = writeln!(out, "\tadd.f32 {tmp}, {one}, {tmp};");
    let _ = writeln!(out, "\trcp.rn.f32 {dst}, {tmp};");
}

/// Batched Layer-2 Engram gated residual add: `x[ti, col] += sigmoid(eng_gate[ti, col] + gate_b[col]) * eng_proj[ti, col]`.
fn emit_engram_add_batched(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_genesis_engram_add_batched(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_eng_proj,\n\
         \t.param .u64 p_eng_gate,\n\
         \t.param .u64 p_gate_b,\n\
         \t.param .u32 p_total,\n\
         \t.param .u32 p_d\n\
         )\n\
         {{\n\
         \t.reg .pred %p<2>;\n\
         \t.reg .u32 %r<7>;\n\
         \t.reg .u64 %rd<10>;\n\
         \t.reg .f32 %f<6>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_eng_proj];\n\
         \tld.param.u64 %rd2, [p_eng_gate];\n\
         \tld.param.u64 %rd3, [p_gate_b];\n\
         \tld.param.u32 %r0, [p_total];\n\
         \tld.param.u32 %r1, [p_d];\n\
         \tmov.u32 %r2, %ctaid.x;\n\
         \tmov.u32 %r3, %ntid.x;\n\
         \tmov.u32 %r4, %tid.x;\n\
         \tmad.lo.u32 %r5, %r2, %r3, %r4;\n\
         \tsetp.ge.u32 %p0, %r5, %r0;\n\
         \t@%p0 bra L_EAB_DONE;\n\
         \trem.u32 %r6, %r5, %r1;\n\
         \tmul.wide.u32 %rd4, %r5, 4;\n\
         \tmul.wide.u32 %rd5, %r6, 4;\n\
         \tadd.u64 %rd6, %rd0, %rd4;\n\
         \tadd.u64 %rd7, %rd1, %rd4;\n\
         \tadd.u64 %rd8, %rd2, %rd4;\n\
         \tadd.u64 %rd9, %rd3, %rd5;\n\
         \tld.global.f32 %f0, [%rd6];\n\
         \tld.global.f32 %f1, [%rd7];\n\
         \tld.global.f32 %f2, [%rd8];\n\
         \tld.global.f32 %f3, [%rd9];\n\
         \tadd.f32 %f2, %f2, %f3;"
    );
    emit_sigmoid_clamped(out, "%f4", "%f2", "%f5");
    let _ = writeln!(
        out,
        "\tfma.rn.f32 %f0, %f4, %f1, %f0;\n\
         \tst.global.f32 [%rd6], %f0;\n\
         L_EAB_DONE:\n\
         \tret;\n\
         }}"
    );
}

/// Batched recurrence prep (`grid = (d/64, t, 1)`, `block = (64, 1, 1)`):
/// computes per-head gate `g = sigmoid(n1 @ gw^T + gb)*0.33 + 0.65`, `RMSNorm64 * 0.25` on Q & K,
/// and transposes `[T, H*64] -> [H, T, 64]` directly on GPU.
fn emit_rec_prep_batched(out: &mut String) {
    let eps_hex = ptx_f32_hex(1e-6_f32);
    let inv64_hex = ptx_f32_hex(1.0_f32 / 64.0_f32);
    let qk_scale_hex = ptx_f32_hex(0.25_f32);
    let g_span_hex = ptx_f32_hex(0.33_f32);
    let g_base_hex = ptx_f32_hex(0.65_f32);
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_genesis_rec_prep_batched(\n\
         \t.param .u64 p_n1,\n\
         \t.param .u64 p_q_in,\n\
         \t.param .u64 p_k_in,\n\
         \t.param .u64 p_v_in,\n\
         \t.param .u64 p_gw,\n\
         \t.param .u64 p_gb,\n\
         \t.param .u64 p_q_out,\n\
         \t.param .u64 p_k_out,\n\
         \t.param .u64 p_v_out,\n\
         \t.param .u64 p_g_out,\n\
         \t.param .u32 p_t,\n\
         \t.param .u32 p_d\n\
         )\n\
         {{\n\
         \t.shared .align 4 .f32 sh_rp[8];\n\
         \t.reg .pred %p<4>;\n\
         \t.reg .u32 %r<16>;\n\
         \t.reg .u64 %rd<22>;\n\
         \t.reg .f32 %f<16>;\n\
         \tld.param.u64 %rd0, [p_n1];\n\
         \tld.param.u64 %rd1, [p_q_in];\n\
         \tld.param.u64 %rd2, [p_k_in];\n\
         \tld.param.u64 %rd3, [p_v_in];\n\
         \tld.param.u64 %rd4, [p_gw];\n\
         \tld.param.u64 %rd5, [p_gb];\n\
         \tld.param.u64 %rd6, [p_q_out];\n\
         \tld.param.u64 %rd7, [p_k_out];\n\
         \tld.param.u64 %rd8, [p_v_out];\n\
         \tld.param.u64 %rd9, [p_g_out];\n\
         \tld.param.u32 %r0, [p_t];\n\
         \tld.param.u32 %r1, [p_d];\n\
         \tmov.u32 %r2, %tid.x;   // 0..63\n\
         \tand.b32 %r3, %r2, 31;  // lane\n\
         \tshr.u32 %r4, %r2, 5;   // warp 0..1\n\
         \tmov.u32 %r5, %ctaid.x; // hi\n\
         \tmov.u32 %r6, %ctaid.y; // ti\n\
         \t// Gate dot: gw[hi, :] . n1[ti, :]\n\
         \tmul.wide.u32 %rd10, %r6, %r1;\n\
         \tshl.b64 %rd10, %rd10, 2;\n\
         \tadd.u64 %rd11, %rd0, %rd10; // &n1[ti, 0]\n\
         \tmul.wide.u32 %rd12, %r5, %r1;\n\
         \tshl.b64 %rd12, %rd12, 2;\n\
         \tadd.u64 %rd12, %rd4, %rd12; // &gw[hi, 0]\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tmov.u32 %r7, %r2;\n\
         L_RPB_DOT:\n\
         \tsetp.ge.u32 %p0, %r7, %r1;\n\
         \t@%p0 bra L_RPB_DOT_DN;\n\
         \tmul.wide.u32 %rd13, %r7, 4;\n\
         \tadd.u64 %rd14, %rd11, %rd13;\n\
         \tadd.u64 %rd15, %rd12, %rd13;\n\
         \tld.global.f32 %f1, [%rd14];\n\
         \tld.global.f32 %f2, [%rd15];\n\
         \tfma.rn.f32 %f0, %f1, %f2, %f0;\n\
         \tadd.u32 %r7, %r7, 64;\n\
         \tbra L_RPB_DOT;\n\
         L_RPB_DOT_DN:"
    );
    emit_warp_reduce_sum(out, "%f0", "%f3");
    let _ = writeln!(
        out,
        "\t// Load Q/K/V[ti * d + hi * 64 + tid]\n\
         \tshl.b32 %r8, %r5, 6;\n\
         \tadd.u32 %r8, %r8, %r2;\n\
         \tmul.wide.u32 %rd13, %r8, 4;\n\
         \tadd.u64 %rd13, %rd10, %rd13; // byte offset in [T, D]\n\
         \tadd.u64 %rd14, %rd1, %rd13;\n\
         \tadd.u64 %rd15, %rd2, %rd13;\n\
         \tadd.u64 %rd16, %rd3, %rd13;\n\
         \tld.global.f32 %f4, [%rd14];\n\
         \tld.global.f32 %f5, [%rd15];\n\
         \tld.global.f32 %f6, [%rd16];\n\
         \tmul.f32 %f7, %f4, %f4;\n\
         \tmul.f32 %f8, %f5, %f5;"
    );
    emit_warp_reduce_sum(out, "%f7", "%f3");
    emit_warp_reduce_sum(out, "%f8", "%f3");
    let _ = writeln!(
        out,
        "\tsetp.ne.u32 %p1, %r3, 0;\n\
         \t@%p1 bra L_RPB_BAR;\n\
         \tshl.b32 %r9, %r4, 2;\n\
         \tmov.u32 %r10, sh_rp;\n\
         \tadd.u32 %r10, %r10, %r9;\n\
         \tst.shared.f32 [%r10 + 0], %f0;\n\
         \tst.shared.f32 [%r10 + 8], %f7;\n\
         \tst.shared.f32 [%r10 + 16], %f8;\n\
         L_RPB_BAR:\n\
         \tbar.sync 0;\n\
         \t// Output index in [H, T, 64]: (hi * t + ti) * 64 + tid\n\
         \tmad.lo.u32 %r11, %r5, %r0, %r6; // hi * t + ti\n\
         \tsetp.ne.u32 %p2, %r2, 0;\n\
         \t@%p2 bra L_RPB_NORM;\n\
         \tld.shared.f32 %f0, [sh_rp + 0];\n\
         \tld.shared.f32 %f1, [sh_rp + 4];\n\
         \tadd.f32 %f0, %f0, %f1;\n\
         \tmul.wide.u32 %rd17, %r5, 4;\n\
         \tadd.u64 %rd17, %rd5, %rd17;\n\
         \tld.global.f32 %f2, [%rd17];\n\
         \tadd.f32 %f0, %f0, %f2;"
    );
    emit_sigmoid_clamped(out, "%f9", "%f0", "%f3");
    let _ = writeln!(
        out,
        "\tfma.rn.f32 %f9, %f9, {g_span_hex}, {g_base_hex};\n\
         \tmul.wide.u32 %rd18, %r11, 4;\n\
         \tadd.u64 %rd18, %rd9, %rd18;\n\
         \tst.global.f32 [%rd18], %f9;\n\
         L_RPB_NORM:\n\
         \tld.shared.f32 %f7, [sh_rp + 8];\n\
         \tld.shared.f32 %f1, [sh_rp + 12];\n\
         \tadd.f32 %f7, %f7, %f1;\n\
         \tfma.rn.f32 %f7, %f7, {inv64_hex}, {eps_hex};\n\
         \trsqrt.approx.f32 %f10, %f7;\n\
         \tmul.f32 %f11, %f7, 0f3f000000;\n\
         \tmul.f32 %f12, %f10, %f10;\n\
         \tmul.f32 %f11, %f11, %f12;\n\
         \tsub.f32 %f11, 0f3fc00000, %f11;\n\
         \tmul.f32 %f10, %f10, %f11;\n\
         \tmul.f32 %f10, %f10, {qk_scale_hex};\n\
         \tmul.f32 %f4, %f4, %f10;\n\
         \tld.shared.f32 %f8, [sh_rp + 16];\n\
         \tld.shared.f32 %f1, [sh_rp + 20];\n\
         \tadd.f32 %f8, %f8, %f1;\n\
         \tfma.rn.f32 %f8, %f8, {inv64_hex}, {eps_hex};\n\
         \trsqrt.approx.f32 %f10, %f8;\n\
         \tmul.f32 %f11, %f8, 0f3f000000;\n\
         \tmul.f32 %f12, %f10, %f10;\n\
         \tmul.f32 %f11, %f11, %f12;\n\
         \tsub.f32 %f11, 0f3fc00000, %f11;\n\
         \tmul.f32 %f10, %f10, %f11;\n\
         \tmul.f32 %f10, %f10, {qk_scale_hex};\n\
         \tmul.f32 %f5, %f5, %f10;\n\
         \tshl.b32 %r12, %r11, 6;\n\
         \tadd.u32 %r12, %r12, %r2;\n\
         \tmul.wide.u32 %rd19, %r12, 4;\n\
         \tadd.u64 %rd20, %rd6, %rd19;\n\
         \tst.global.f32 [%rd20], %f4;\n\
         \tadd.u64 %rd20, %rd7, %rd19;\n\
         \tst.global.f32 [%rd20], %f5;\n\
         \tadd.u64 %rd20, %rd8, %rd19;\n\
         \tst.global.f32 [%rd20], %f6;\n\
         \tret;\n\
         }}"
    );
}

/// Transpose `[H, T, HD]` -> `[T, H * HD]` directly on GPU.
fn emit_htd_to_td(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_genesis_htd_to_td(\n\
         \t.param .u64 p_src,\n\
         \t.param .u64 p_dst,\n\
         \t.param .u32 p_h,\n\
         \t.param .u32 p_t,\n\
         \t.param .u32 p_hd\n\
         )\n\
         {{\n\
         \t.reg .pred %p<2>;\n\
         \t.reg .u32 %r<14>;\n\
         \t.reg .u64 %rd<6>;\n\
         \t.reg .f32 %f<2>;\n\
         \tld.param.u64 %rd0, [p_src];\n\
         \tld.param.u64 %rd1, [p_dst];\n\
         \tld.param.u32 %r0, [p_h];\n\
         \tld.param.u32 %r1, [p_t];\n\
         \tld.param.u32 %r2, [p_hd];\n\
         \tmul.lo.u32 %r3, %r0, %r2;  // d = h * hd\n\
         \tmul.lo.u32 %r4, %r3, %r1;  // total\n\
         \tmov.u32 %r5, %ctaid.x;\n\
         \tmov.u32 %r6, %ntid.x;\n\
         \tmov.u32 %r7, %tid.x;\n\
         \tmad.lo.u32 %r8, %r5, %r6, %r7;\n\
         \tsetp.ge.u32 %p0, %r8, %r4;\n\
         \t@%p0 bra L_HTD_DONE;\n\
         \tdiv.u32 %r9, %r8, %r3;     // ti\n\
         \trem.u32 %r10, %r8, %r3;    // col = hi * hd + j\n\
         \tdiv.u32 %r11, %r10, %r2;   // hi\n\
         \trem.u32 %r12, %r10, %r2;   // j\n\
         \tmad.lo.u32 %r13, %r11, %r1, %r9; // hi * t + ti\n\
         \tmad.lo.u32 %r13, %r13, %r2, %r12;\n\
         \tmul.wide.u32 %rd2, %r13, 4;\n\
         \tadd.u64 %rd2, %rd0, %rd2;\n\
         \tld.global.f32 %f0, [%rd2];\n\
         \tmul.wide.u32 %rd3, %r8, 4;\n\
         \tadd.u64 %rd3, %rd1, %rd3;\n\
         \tst.global.f32 [%rd3], %f0;\n\
         L_HTD_DONE:\n\
         \tret;\n\
         }}"
    );
}

/// Batched causal `Conv1d(k=4)` + `SiLU` residual + `k_src`/`v_src` causal shift (`grid = (d/256, 1, 1)`).
fn emit_conv1d_batched(out: &mut String) {
    let scale_hex = ptx_f32_hex(0.30_f32);
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_genesis_conv1d_batched(\n\
         \t.param .u64 p_n1,\n\
         \t.param .u64 p_tok_emb,\n\
         \t.param .u64 p_cw,\n\
         \t.param .u64 p_cb,\n\
         \t.param .u64 p_conv_st,\n\
         \t.param .u64 p_hmix,\n\
         \t.param .u64 p_ksrc,\n\
         \t.param .u64 p_vsrc,\n\
         \t.param .u32 p_t,\n\
         \t.param .u32 p_d,\n\
         \t.param .u32 p_b_ttt\n\
         )\n\
         {{\n\
         \t.reg .pred %p<5>;\n\
         \t.reg .u32 %r<12>;\n\
         \t.reg .u64 %rd<22>;\n\
         \t.reg .f32 %f<16>;\n\
         \tld.param.u64 %rd0, [p_n1];\n\
         \tld.param.u64 %rd1, [p_tok_emb];\n\
         \tld.param.u64 %rd2, [p_cw];\n\
         \tld.param.u64 %rd3, [p_cb];\n\
         \tld.param.u64 %rd4, [p_conv_st];\n\
         \tld.param.u64 %rd5, [p_hmix];\n\
         \tld.param.u64 %rd6, [p_ksrc];\n\
         \tld.param.u64 %rd7, [p_vsrc];\n\
         \tld.param.u32 %r0, [p_t];\n\
         \tld.param.u32 %r1, [p_d];\n\
         \tld.param.u32 %r2, [p_b_ttt];\n\
         \tmov.u32 %r3, %ctaid.x;\n\
         \tmov.u32 %r4, %ntid.x;\n\
         \tmov.u32 %r5, %tid.x;\n\
         \tmad.lo.u32 %r6, %r3, %r4, %r5; // channel i\n\
         \tsetp.ge.u32 %p0, %r6, %r1;\n\
         \t@%p0 bra L_CVB_DONE;\n\
         \tmul.wide.u32 %rd8, %r6, 4;\n\
         \tmul.wide.u32 %rd9, %r1, 4; // d_bytes\n\
         \tadd.u64 %rd10, %rd4, %rd8;\n\
         \tld.global.f32 %f0, [%rd10];         // c0\n\
         \tadd.u64 %rd11, %rd10, %rd9;\n\
         \tld.global.f32 %f1, [%rd11];         // c1\n\
         \tadd.u64 %rd12, %rd11, %rd9;\n\
         \tld.global.f32 %f2, [%rd12];         // c2\n\
         \tadd.u64 %rd13, %rd12, %rd9;\n\
         \tld.global.f32 %f4, [%rd13];         // prev_h\n\
         \tmul.wide.u32 %rd14, %r6, 16;\n\
         \tadd.u64 %rd14, %rd2, %rd14;\n\
         \tld.global.v4.f32 {{%f5, %f6, %f7, %f8}}, [%rd14];\n\
         \tadd.u64 %rd15, %rd3, %rd8;\n\
         \tld.global.f32 %f9, [%rd15];         // cb[i]\n\
         \tsetp.eq.u32 %p1, %r2, 1;            // b_ttt == 1\n\
         \tmov.u32 %r7, 0;\n\
         L_CVB_LOOP1:\n\
         \tsetp.ge.u32 %p2, %r7, %r0;\n\
         \t@%p2 bra L_CVB_SAVE;\n\
         \tmul.wide.u32 %rd16, %r7, %r1;\n\
         \tshl.b64 %rd16, %rd16, 2;\n\
         \tadd.u64 %rd16, %rd16, %rd8; // (ti * d + i) * 4\n\
         \tadd.u64 %rd17, %rd0, %rd16;\n\
         \tld.global.f32 %f3, [%rd17]; // c3\n\
         \tmov.f32 %f10, %f9;\n\
         \tfma.rn.f32 %f10, %f5, %f0, %f10;\n\
         \tfma.rn.f32 %f10, %f6, %f1, %f10;\n\
         \tfma.rn.f32 %f10, %f7, %f2, %f10;\n\
         \tfma.rn.f32 %f10, %f8, %f3, %f10;"
    );
    emit_sigmoid_clamped(out, "%f11", "%f10", "%f12");
    let _ = writeln!(
        out,
        "\tmul.f32 %f11, %f10, %f11;\n\
         \tfma.rn.f32 %f13, %f11, {scale_hex}, %f3; // h_mix\n\
         \tadd.u64 %rd18, %rd5, %rd16;\n\
         \tst.global.f32 [%rd18], %f13;\n\
         \t@!%p1 bra L_CVB_SHIFT;\n\
         \tadd.u64 %rd19, %rd6, %rd16;\n\
         \tst.global.f32 [%rd19], %f4;\n\
         \tadd.u64 %rd20, %rd1, %rd16;\n\
         \tld.global.f32 %f14, [%rd20];\n\
         \tadd.u64 %rd21, %rd7, %rd16;\n\
         \tst.global.f32 [%rd21], %f14;\n\
         L_CVB_SHIFT:\n\
         \tmov.f32 %f0, %f1;\n\
         \tmov.f32 %f1, %f2;\n\
         \tmov.f32 %f2, %f3;\n\
         \tmov.f32 %f4, %f13;\n\
         \tadd.u32 %r7, %r7, 1;\n\
         \tbra L_CVB_LOOP1;\n\
         L_CVB_SAVE:\n\
         \tst.global.f32 [%rd10], %f0;\n\
         \tst.global.f32 [%rd11], %f1;\n\
         \tst.global.f32 [%rd12], %f2;\n\
         \tst.global.f32 [%rd13], %f4;\n\
         \t@%p1 bra L_CVB_DONE;\n\
         \t// b_ttt > 1: causal delayed pairs k_src[ti] = hmix[ti - b_ttt - 1], v_src[ti] = tok_emb[ti - b_ttt]\n\
         \tmov.u32 %r7, 0;\n\
         L_CVB_LOOP2:\n\
         \tsetp.ge.u32 %p2, %r7, %r0;\n\
         \t@%p2 bra L_CVB_DONE;\n\
         \tmul.wide.u32 %rd16, %r7, %r1;\n\
         \tshl.b64 %rd16, %rd16, 2;\n\
         \tadd.u64 %rd16, %rd16, %rd8;\n\
         \tsetp.gt.u32 %p3, %r7, %r2;\n\
         \t@%p3 bra L_CVB_L2_VAL;\n\
         \tmov.f32 %f14, 0f00000000;\n\
         \tadd.u64 %rd19, %rd6, %rd16;\n\
         \tst.global.f32 [%rd19], %f14;\n\
         \tadd.u64 %rd21, %rd7, %rd16;\n\
         \tst.global.f32 [%rd21], %f14;\n\
         \tbra L_CVB_L2_NEXT;\n\
         L_CVB_L2_VAL:\n\
         \tsub.u32 %r8, %r7, %r2;      // ti - b_ttt\n\
         \tsub.u32 %r9, %r8, 1;        // ti - b_ttt - 1\n\
         \tmul.wide.u32 %rd17, %r9, %r1;\n\
         \tshl.b64 %rd17, %rd17, 2;\n\
         \tadd.u64 %rd17, %rd17, %rd8;\n\
         \tadd.u64 %rd18, %rd5, %rd17;\n\
         \tld.global.f32 %f14, [%rd18];\n\
         \tadd.u64 %rd19, %rd6, %rd16;\n\
         \tst.global.f32 [%rd19], %f14;\n\
         \tmul.wide.u32 %rd17, %r8, %r1;\n\
         \tshl.b64 %rd17, %rd17, 2;\n\
         \tadd.u64 %rd17, %rd17, %rd8;\n\
         \tadd.u64 %rd20, %rd1, %rd17;\n\
         \tld.global.f32 %f15, [%rd20];\n\
         \tadd.u64 %rd21, %rd7, %rd16;\n\
         \tst.global.f32 [%rd21], %f15;\n\
         L_CVB_L2_NEXT:\n\
         \tadd.u32 %r7, %r7, 1;\n\
         \tbra L_CVB_LOOP2;\n\
         L_CVB_DONE:\n\
         \tret;\n\
         }}"
    );
}

/// Batched TTT input prep (`grid = (H, T, 1)`, `block = (32, 1, 1)`):
/// L2-normalizes Q/K/V into `[H, T, 32]` and computes dual-timescale `(eta, lam)` in `[H, T]`.
fn emit_ttt_prep_batched(out: &mut String) {
    let eps_hex = ptx_f32_hex(1e-10_f32);
    let lam_min_fast = ptx_f32_hex(0.94_f32);
    let lam_span_fast = ptx_f32_hex(0.992_f32 - 0.94_f32);
    let lam_min_slow = ptx_f32_hex(0.9992_f32);
    let lam_span_slow = ptx_f32_hex(0.99998_f32 - 0.9992_f32);
    let lam_min_v2 = ptx_f32_hex(0.95_f32);
    let lam_span_v2 = ptx_f32_hex(0.992_f32 - 0.95_f32);
    let lam_min_leg = ptx_f32_hex(0.994_f32);
    let lam_span_leg = ptx_f32_hex(0.9998_f32 - 0.994_f32);
    let eta_leg = ptx_f32_hex(0.10_f32);
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_genesis_ttt_prep_batched(\n\
         \t.param .u64 p_q_proj,\n\
         \t.param .u64 p_k_proj,\n\
         \t.param .u64 p_v_proj,\n\
         \t.param .u64 p_hmix,\n\
         \t.param .u64 p_eta_w,\n\
         \t.param .u64 p_eta_b,\n\
         \t.param .u64 p_lam_w,\n\
         \t.param .u64 p_lam_b,\n\
         \t.param .u64 p_ttt_q,\n\
         \t.param .u64 p_ttt_k,\n\
         \t.param .u64 p_ttt_v,\n\
         \t.param .u64 p_ttt_eta,\n\
         \t.param .u64 p_ttt_lam,\n\
         \t.param .u32 p_t,\n\
         \t.param .u32 p_d,\n\
         \t.param .u32 p_base_pos,\n\
         \t.param .u32 p_b_ttt,\n\
         \t.param .u32 p_flags,\n\
         \t.param .f32 p_eta_fast,\n\
         \t.param .f32 p_eta_slow\n\
         )\n\
         {{\n\
         \t// p_flags bits: bit0=plasticity, bit1=is_v2, bit2=dual_timescale\n\
         \t.reg .pred %p<8>;\n\
         \t.reg .u32 %r<18>;\n\
         \t.reg .u64 %rd<22>;\n\
         \t.reg .f32 %f<20>;\n\
         \tld.param.u64 %rd0, [p_q_proj];\n\
         \tld.param.u64 %rd1, [p_k_proj];\n\
         \tld.param.u64 %rd2, [p_v_proj];\n\
         \tld.param.u64 %rd3, [p_hmix];\n\
         \tld.param.u64 %rd4, [p_eta_w];\n\
         \tld.param.u64 %rd5, [p_eta_b];\n\
         \tld.param.u64 %rd6, [p_lam_w];\n\
         \tld.param.u64 %rd7, [p_lam_b];\n\
         \tld.param.u64 %rd8, [p_ttt_q];\n\
         \tld.param.u64 %rd9, [p_ttt_k];\n\
         \tld.param.u64 %rd10, [p_ttt_v];\n\
         \tld.param.u64 %rd11, [p_ttt_eta];\n\
         \tld.param.u64 %rd12, [p_ttt_lam];\n\
         \tld.param.u32 %r0, [p_t];\n\
         \tld.param.u32 %r1, [p_d];\n\
         \tld.param.u32 %r2, [p_base_pos];\n\
         \tld.param.u32 %r3, [p_b_ttt];\n\
         \tld.param.u32 %r4, [p_flags];\n\
         \tld.param.f32 %f14, [p_eta_fast];\n\
         \tld.param.f32 %f15, [p_eta_slow];\n\
         \tmov.u32 %r5, %tid.x;   // lane 0..31\n\
         \tmov.u32 %r6, %ctaid.x; // hi\n\
         \tmov.u32 %r7, %ctaid.y; // ti\n\
         \t// Source offset in [T, D]: (ti * d + hi * 32 + lane) * 4\n\
         \tmul.lo.u32 %r8, %r7, %r1;\n\
         \tshl.b32 %r9, %r6, 5;\n\
         \tadd.u32 %r10, %r8, %r9;\n\
         \tadd.u32 %r10, %r10, %r5;\n\
         \tmul.wide.u32 %rd13, %r10, 4;\n\
         \t// Dest offset in [H, T, 32]: ((hi * t + ti) * 32 + lane) * 4\n\
         \tmad.lo.u32 %r11, %r6, %r0, %r7; // hi * t + ti\n\
         \tshl.b32 %r12, %r11, 5;\n\
         \tadd.u32 %r12, %r12, %r5;\n\
         \tmul.wide.u32 %rd14, %r12, 4;\n\
         \t// L2-norm Q\n\
         \tadd.u64 %rd15, %rd0, %rd13;\n\
         \tld.global.f32 %f0, [%rd15];\n\
         \tmul.f32 %f1, %f0, %f0;"
    );
    emit_warp_reduce_sum(out, "%f1", "%f2");
    let _ = writeln!(
        out,
        "\tadd.f32 %f1, %f1, {eps_hex};\n\
         \trsqrt.approx.f32 %f3, %f1;\n\
         \tmul.f32 %f4, %f1, 0f3f000000;\n\
         \tmul.f32 %f5, %f3, %f3;\n\
         \tmul.f32 %f4, %f4, %f5;\n\
         \tsub.f32 %f4, 0f3fc00000, %f4;\n\
         \tmul.f32 %f3, %f3, %f4;\n\
         \tmul.f32 %f0, %f0, %f3;\n\
         \tadd.u64 %rd15, %rd8, %rd14;\n\
         \tst.global.f32 [%rd15], %f0;\n\
         \t// Determine valid plasticity flag\n\
         \tand.b32 %r13, %r4, 1;\n\
         \tsetp.eq.u32 %p0, %r13, 0;\n\
         \t@%p0 bra L_TPB_ZERO;\n\
         \tand.b32 %r14, %r4, 2; // is_v2\n\
         \tsetp.eq.u32 %p1, %r14, 0;\n\
         \t@%p1 bra L_TPB_PLASTIC;\n\
         \tsetp.gt.u32 %p2, %r3, 1; // b_ttt > 1\n\
         \t@!%p2 bra L_TPB_V2_B1;\n\
         \tsetp.gt.u32 %p3, %r7, %r3; // ti > b_ttt\n\
         \t@%p3 bra L_TPB_PLASTIC;\n\
         \tbra L_TPB_ZERO;\n\
         L_TPB_V2_B1:\n\
         \tadd.u32 %r15, %r2, %r7;\n\
         \tsetp.gt.u32 %p3, %r15, 0;\n\
         \t@%p3 bra L_TPB_PLASTIC;\n\
         L_TPB_ZERO:\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tadd.u64 %rd15, %rd9, %rd14;\n\
         \tst.global.f32 [%rd15], %f0;\n\
         \tadd.u64 %rd15, %rd10, %rd14;\n\
         \tst.global.f32 [%rd15], %f0;\n\
         \tsetp.ne.u32 %p4, %r5, 0;\n\
         \t@%p4 bra L_TPB_DONE;\n\
         \tmul.wide.u32 %rd16, %r11, 4;\n\
         \tadd.u64 %rd17, %rd11, %rd16;\n\
         \tst.global.f32 [%rd17], %f0;\n\
         \tmov.f32 %f1, 0f3f800000;\n\
         \tadd.u64 %rd17, %rd12, %rd16;\n\
         \tst.global.f32 [%rd17], %f1;\n\
         \tbra L_TPB_DONE;\n\
         L_TPB_PLASTIC:\n\
         \t// L2-norm K\n\
         \tadd.u64 %rd15, %rd1, %rd13;\n\
         \tld.global.f32 %f0, [%rd15];\n\
         \tmul.f32 %f1, %f0, %f0;"
    );
    emit_warp_reduce_sum(out, "%f1", "%f2");
    let _ = writeln!(
        out,
        "\tadd.f32 %f1, %f1, {eps_hex};\n\
         \trsqrt.approx.f32 %f3, %f1;\n\
         \tmul.f32 %f4, %f1, 0f3f000000;\n\
         \tmul.f32 %f5, %f3, %f3;\n\
         \tmul.f32 %f4, %f4, %f5;\n\
         \tsub.f32 %f4, 0f3fc00000, %f4;\n\
         \tmul.f32 %f3, %f3, %f4;\n\
         \tmul.f32 %f0, %f0, %f3;\n\
         \tadd.u64 %rd15, %rd9, %rd14;\n\
         \tst.global.f32 [%rd15], %f0;\n\
         \t// L2-norm V\n\
         \tadd.u64 %rd15, %rd2, %rd13;\n\
         \tld.global.f32 %f0, [%rd15];\n\
         \tmul.f32 %f1, %f0, %f0;"
    );
    emit_warp_reduce_sum(out, "%f1", "%f2");
    let _ = writeln!(
        out,
        "\tadd.f32 %f1, %f1, {eps_hex};\n\
         \trsqrt.approx.f32 %f3, %f1;\n\
         \tmul.f32 %f4, %f1, 0f3f000000;\n\
         \tmul.f32 %f5, %f3, %f3;\n\
         \tmul.f32 %f4, %f4, %f5;\n\
         \tsub.f32 %f4, 0f3fc00000, %f4;\n\
         \tmul.f32 %f3, %f3, %f4;\n\
         \tmul.f32 %f0, %f0, %f3;\n\
         \tadd.u64 %rd15, %rd10, %rd14;\n\
         \tst.global.f32 [%rd15], %f0;\n\
         \t// Dot products for eta & lam against hmix[ti, :]\n\
         \tmul.wide.u32 %rd16, %r8, 4;\n\
         \tadd.u64 %rd16, %rd3, %rd16; // &hmix[ti, 0]\n\
         \tmul.wide.u32 %rd17, %r6, %r1;\n\
         \tshl.b64 %rd17, %rd17, 2;\n\
         \tadd.u64 %rd18, %rd4, %rd17; // &eta_w[hi, 0]\n\
         \tadd.u64 %rd19, %rd6, %rd17; // &lam_w[hi, 0]\n\
         \tmov.f32 %f6, 0f00000000;\n\
         \tmov.f32 %f7, 0f00000000;\n\
         \tmov.u32 %r16, %r5;\n\
         L_TPB_DOT:\n\
         \tsetp.ge.u32 %p5, %r16, %r1;\n\
         \t@%p5 bra L_TPB_DOT_DN;\n\
         \tmul.wide.u32 %rd20, %r16, 4;\n\
         \tadd.u64 %rd21, %rd16, %rd20;\n\
         \tld.global.f32 %f8, [%rd21];\n\
         \tadd.u64 %rd21, %rd18, %rd20;\n\
         \tld.global.f32 %f9, [%rd21];\n\
         \tadd.u64 %rd21, %rd19, %rd20;\n\
         \tld.global.f32 %f10, [%rd21];\n\
         \tfma.rn.f32 %f6, %f8, %f9, %f6;\n\
         \tfma.rn.f32 %f7, %f8, %f10, %f7;\n\
         \tadd.u32 %r16, %r16, 32;\n\
         \tbra L_TPB_DOT;\n\
         L_TPB_DOT_DN:"
    );
    emit_warp_reduce_sum(out, "%f6", "%f2");
    emit_warp_reduce_sum(out, "%f7", "%f2");
    let _ = writeln!(
        out,
        "\tsetp.ne.u32 %p4, %r5, 0;\n\
         \t@%p4 bra L_TPB_DONE;\n\
         \tmul.wide.u32 %rd20, %r6, 4;\n\
         \tadd.u64 %rd21, %rd5, %rd20;\n\
         \tld.global.f32 %f8, [%rd21];\n\
         \tadd.f32 %f6, %f6, %f8;\n\
         \tadd.u64 %rd21, %rd7, %rd20;\n\
         \tld.global.f32 %f9, [%rd21];\n\
         \tadd.f32 %f7, %f7, %f9;"
    );
    emit_sigmoid_clamped(out, "%f6", "%f6", "%f2");
    emit_sigmoid_clamped(out, "%f7", "%f7", "%f2");
    let _ = writeln!(
        out,
        "\tand.b32 %r17, %r4, 4; // dual\n\
         \tsetp.ne.u32 %p6, %r17, 0;\n\
         \t@%p6 bra L_TPB_DUAL;\n\
         \tand.b32 %r17, %r4, 2; // is_v2\n\
         \tsetp.ne.u32 %p7, %r17, 0;\n\
         \t@%p7 bra L_TPB_V2_ONLY;\n\
         \tmul.f32 %f6, %f6, {eta_leg};\n\
         \tfma.rn.f32 %f7, %f7, {lam_span_leg}, {lam_min_leg};\n\
         \tbra L_TPB_ST_G;\n\
         L_TPB_V2_ONLY:\n\
         \tmul.f32 %f6, %f6, %f14;\n\
         \tfma.rn.f32 %f7, %f7, {lam_span_v2}, {lam_min_v2};\n\
         \tbra L_TPB_ST_G;\n\
         L_TPB_DUAL:\n\
         \tshr.u32 %r17, %r1, 6; // half_h = d / 64\n\
         \tsetp.ge.u32 %p7, %r6, %r17;\n\
         \t@%p7 bra L_TPB_SLOW;\n\
         \tmul.f32 %f6, %f6, %f14;\n\
         \tfma.rn.f32 %f7, %f7, {lam_span_fast}, {lam_min_fast};\n\
         \tbra L_TPB_ST_G;\n\
         L_TPB_SLOW:\n\
         \tmul.f32 %f6, %f6, %f15;\n\
         \tfma.rn.f32 %f7, %f7, {lam_span_slow}, {lam_min_slow};\n\
         L_TPB_ST_G:\n\
         \tmul.wide.u32 %rd16, %r11, 4;\n\
         \tadd.u64 %rd17, %rd11, %rd16;\n\
         \tst.global.f32 [%rd17], %f6;\n\
         \tadd.u64 %rd17, %rd12, %rd16;\n\
         \tst.global.f32 [%rd17], %f7;\n\
         L_TPB_DONE:\n\
         \tret;\n\
         }}"
    );
}

/// Fused batched `LayerNorm(32)` + `[H, T, 32] -> [T, H*32]` transpose (`grid = (H, T, 1)`, `block = (32, 1, 1)`).
fn emit_ln32_transpose_batched(out: &mut String) {
    let inv32 = ptx_f32_hex(1.0_f32 / 32.0_f32);
    let eps = ptx_f32_hex(1e-6_f32);
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_genesis_ln32_transpose_batched(\n\
         \t.param .u64 p_src,\n\
         \t.param .u64 p_nw,\n\
         \t.param .u64 p_nb,\n\
         \t.param .u64 p_dst,\n\
         \t.param .u32 p_h,\n\
         \t.param .u32 p_t\n\
         )\n\
         {{\n\
         \t.reg .u32 %r<10>;\n\
         \t.reg .u64 %rd<10>;\n\
         \t.reg .f32 %f<10>;\n\
         \tld.param.u64 %rd0, [p_src];\n\
         \tld.param.u64 %rd1, [p_nw];\n\
         \tld.param.u64 %rd2, [p_nb];\n\
         \tld.param.u64 %rd3, [p_dst];\n\
         \tld.param.u32 %r0, [p_h];\n\
         \tld.param.u32 %r1, [p_t];\n\
         \tmov.u32 %r2, %tid.x;   // lane 0..31\n\
         \tmov.u32 %r3, %ctaid.x; // hi\n\
         \tmov.u32 %r4, %ctaid.y; // ti\n\
         \tmad.lo.u32 %r5, %r3, %r1, %r4; // hi * t + ti\n\
         \tshl.b32 %r5, %r5, 5;\n\
         \tadd.u32 %r5, %r5, %r2;\n\
         \tmul.wide.u32 %rd4, %r5, 4;\n\
         \tadd.u64 %rd5, %rd0, %rd4;\n\
         \tld.global.f32 %f0, [%rd5];\n\
         \tmov.f32 %f1, %f0;"
    );
    emit_warp_reduce_sum(out, "%f1", "%f2");
    let _ = writeln!(
        out,
        "\tmul.f32 %f1, %f1, {inv32};\n\
         \tsub.f32 %f3, %f0, %f1;\n\
         \tmul.f32 %f4, %f3, %f3;"
    );
    emit_warp_reduce_sum(out, "%f4", "%f2");
    let _ = writeln!(
        out,
        "\tfma.rn.f32 %f4, %f4, {inv32}, {eps};\n\
         \trsqrt.approx.f32 %f5, %f4;\n\
         \tmul.f32 %f6, %f4, 0f3f000000;\n\
         \tmul.f32 %f7, %f5, %f5;\n\
         \tmul.f32 %f6, %f6, %f7;\n\
         \tsub.f32 %f6, 0f3fc00000, %f6;\n\
         \tmul.f32 %f5, %f5, %f6;\n\
         \tmul.f32 %f3, %f3, %f5;\n\
         \tmul.wide.u32 %rd6, %r2, 4;\n\
         \tadd.u64 %rd7, %rd1, %rd6;\n\
         \tld.global.f32 %f8, [%rd7];\n\
         \tadd.u64 %rd7, %rd2, %rd6;\n\
         \tld.global.f32 %f9, [%rd7];\n\
         \tfma.rn.f32 %f3, %f3, %f8, %f9;\n\
         \t// dst[ti * (h * 32) + hi * 32 + lane]\n\
         \tshl.b32 %r6, %r0, 5;\n\
         \tmul.lo.u32 %r7, %r4, %r6;\n\
         \tshl.b32 %r8, %r3, 5;\n\
         \tadd.u32 %r7, %r7, %r8;\n\
         \tadd.u32 %r7, %r7, %r2;\n\
         \tmul.wide.u32 %rd8, %r7, 4;\n\
         \tadd.u64 %rd9, %rd3, %rd8;\n\
         \tst.global.f32 [%rd9], %f3;\n\
         \tret;\n\
         }}"
    );
}

/// Batched in-place row-scaled SwiGLU: `g[ti, j] = silu(g[ti, j] * sg[j]) * (u[ti, j] * su[j])`.
/// When `p_sg == 0` or `p_su == 0`, the corresponding scale defaults to `1.0`.
fn emit_swiglu_scale_batched(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_genesis_swiglu_scale_batched(\n\
         \t.param .u64 p_g,\n\
         \t.param .u64 p_u,\n\
         \t.param .u64 p_sg,\n\
         \t.param .u64 p_su,\n\
         \t.param .u32 p_total,\n\
         \t.param .u32 p_f\n\
         )\n\
         {{\n\
         \t.reg .pred %p<4>;\n\
         \t.reg .u32 %r<7>;\n\
         \t.reg .u64 %rd<10>;\n\
         \t.reg .f32 %f<8>;\n\
         \tld.param.u64 %rd0, [p_g];\n\
         \tld.param.u64 %rd1, [p_u];\n\
         \tld.param.u64 %rd2, [p_sg];\n\
         \tld.param.u64 %rd3, [p_su];\n\
         \tld.param.u32 %r0, [p_total];\n\
         \tld.param.u32 %r1, [p_f];\n\
         \tmov.u32 %r2, %ctaid.x;\n\
         \tmov.u32 %r3, %ntid.x;\n\
         \tmov.u32 %r4, %tid.x;\n\
         \tmad.lo.u32 %r5, %r2, %r3, %r4;\n\
         \tsetp.ge.u32 %p0, %r5, %r0;\n\
         \t@%p0 bra L_SSB_DONE;\n\
         \trem.u32 %r6, %r5, %r1;\n\
         \tmul.wide.u32 %rd4, %r5, 4;\n\
         \tmul.wide.u32 %rd5, %r6, 4;\n\
         \tadd.u64 %rd6, %rd0, %rd4;\n\
         \tadd.u64 %rd7, %rd1, %rd4;\n\
         \tld.global.f32 %f0, [%rd6];\n\
         \tld.global.f32 %f1, [%rd7];\n\
         \tsetp.ne.u64 %p1, %rd2, 0;\n\
         \t@!%p1 bra L_SSB_SU;\n\
         \tadd.u64 %rd8, %rd2, %rd5;\n\
         \tld.global.f32 %f2, [%rd8];\n\
         \tmul.f32 %f0, %f0, %f2;\n\
         L_SSB_SU:\n\
         \tsetp.ne.u64 %p2, %rd3, 0;\n\
         \t@!%p2 bra L_SSB_ACT;\n\
         \tadd.u64 %rd9, %rd3, %rd5;\n\
         \tld.global.f32 %f3, [%rd9];\n\
         \tmul.f32 %f1, %f1, %f3;\n\
         L_SSB_ACT:"
    );
    emit_sigmoid_clamped(out, "%f4", "%f0", "%f5");
    let _ = writeln!(
        out,
        "\tmul.f32 %f4, %f0, %f4;\n\
         \tmul.f32 %f4, %f4, %f1;\n\
         \tst.global.f32 [%rd6], %f4;\n\
         L_SSB_DONE:\n\
         \tret;\n\
         }}"
    );
}

/// Batched scaled residual add with optional per-column scale vector:
/// `x[ti, col] += res_scale * add[ti, col] * (scale_vec != 0 ? scale_vec[col] : 1.0)`.
fn emit_resid_scale_batched(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_genesis_resid_scale_batched(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_add,\n\
         \t.param .u64 p_scales,\n\
         \t.param .f32 p_res_scale,\n\
         \t.param .u32 p_total,\n\
         \t.param .u32 p_d\n\
         )\n\
         {{\n\
         \t.reg .pred %p<3>;\n\
         \t.reg .u32 %r<7>;\n\
         \t.reg .u64 %rd<9>;\n\
         \t.reg .f32 %f<5>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_add];\n\
         \tld.param.u64 %rd2, [p_scales];\n\
         \tld.param.f32 %f3, [p_res_scale];\n\
         \tld.param.u32 %r0, [p_total];\n\
         \tld.param.u32 %r1, [p_d];\n\
         \tmov.u32 %r2, %ctaid.x;\n\
         \tmov.u32 %r3, %ntid.x;\n\
         \tmov.u32 %r4, %tid.x;\n\
         \tmad.lo.u32 %r5, %r2, %r3, %r4;\n\
         \tsetp.ge.u32 %p0, %r5, %r0;\n\
         \t@%p0 bra L_RSB_DONE;\n\
         \tmul.wide.u32 %rd3, %r5, 4;\n\
         \tadd.u64 %rd4, %rd0, %rd3;\n\
         \tadd.u64 %rd5, %rd1, %rd3;\n\
         \tld.global.f32 %f0, [%rd4];\n\
         \tld.global.f32 %f1, [%rd5];\n\
         \tsetp.ne.u64 %p1, %rd2, 0;\n\
         \t@!%p1 bra L_RSB_ADD;\n\
         \trem.u32 %r6, %r5, %r1;\n\
         \tmul.wide.u32 %rd6, %r6, 4;\n\
         \tadd.u64 %rd7, %rd2, %rd6;\n\
         \tld.global.f32 %f2, [%rd7];\n\
         \tmul.f32 %f1, %f1, %f2;\n\
         L_RSB_ADD:\n\
         \tfma.rn.f32 %f0, %f3, %f1, %f0;\n\
         \tst.global.f32 [%rd4], %f0;\n\
         L_RSB_DONE:\n\
         \tret;\n\
         }}"
    );
}
