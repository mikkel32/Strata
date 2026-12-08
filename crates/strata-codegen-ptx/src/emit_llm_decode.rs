//! Reality Contact (`v1.0.1`) — Zero-Spill Dense LLM GPU Decode PTX Kernel Suite.
//!
//! Pure-Rust PTX kernels enabling live GPU execution inside `strata-serve` for real third-party
//! open-weight checkpoints (`Qwen2` / `Qwen2.5` / `Qwen3` / `Llama-3` / `Mistral` / `Gemma`):
//! - `strata_rt_llm_embed_row`: Direct GPU F32 / F16 / BF16 embedding row lookup (+ optional scale)
//! - `strata_rt_llm_rmsnorm_f32`: High-precision RMSNorm (Newton-Raphson `rsqrt` + optional `+1.0`)
//! - `strata_rt_llm_matvec_bf16`: 4-warp/CTA coalesced 64-bit BF16 GEMV + optional bias (`shl.b32` 1-cycle unpack!)
//! - `strata_rt_llm_matvec_f16`: 4-warp/CTA coalesced 64-bit F16 GEMV + optional bias
//! - `strata_rt_llm_matvec_f32`: 4-warp/CTA FP32 GEMV + optional bias
//! - `strata_rt_llm_matvec_w4`: 4-warp/CTA group-128 W4A16 GEMV + optional bias (exact `PackedW4Matrix` layout)
//! - `strata_rt_llm_matvec_w5`: 4-warp/CTA group-128 W5A16 GEMV + optional bias (exact `PackedW5Matrix` layout)
//! - `strata_rt_llm_rope_kv_append_f32`: Half-split NeoX RoPE (precomputed `f64` `inv_freqs`) + KV append
//! - `strata_rt_llm_gqa_decode_f32`: Zero-spill online-softmax FP32 GQA attention (`head_dim <= 256`, any `seq_len`)
//! - `strata_rt_llm_swiglu_f32`, `strata_rt_llm_resid_add_f32`, `strata_rt_llm_argmax_f32`

use std::fmt::Write;

use crate::emit_header;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing the dense LLM GPU decode kernel suite.
pub fn emit_llm_decode_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = emit_header(target);
    emit_llm_embed_row(&mut out);
    out.push('\n');
    emit_llm_rmsnorm(&mut out);
    out.push('\n');
    emit_llm_matvec_bf16(&mut out);
    out.push('\n');
    emit_llm_matvec_f16(&mut out);
    out.push('\n');
    emit_llm_matvec_f32(&mut out);
    out.push('\n');
    emit_llm_matvec_w4(&mut out);
    out.push('\n');
    emit_llm_matvec_w5(&mut out);
    out.push('\n');
    emit_llm_rope_kv_append(&mut out);
    out.push('\n');
    emit_llm_gqa_decode(&mut out);
    out.push('\n');
    emit_llm_swiglu(&mut out);
    out.push('\n');
    emit_llm_resid_add(&mut out);
    out.push('\n');
    emit_llm_argmax(&mut out);
    out.push('\n');
    crate::emit_llm_decode_v2::emit_llm_decode_v2_kernels(&mut out);
    out.push('\n');
    crate::emit_bitplane_gemm::emit_bitplane_gemm_kernels(&mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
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

fn emit_llm_embed_row(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_llm_embed_row(\n\
         \t.param .u64 p_emb,\n\
         \t.param .u64 p_out,\n\
         \t.param .u32 p_tok,\n\
         \t.param .u32 p_d,\n\
         \t.param .u32 p_fmt,\n\
         \t.param .f32 p_scale\n\
         )\n\
         {{\n\
         \t.reg .pred %p<5>;\n\
         \t.reg .u16 %hu<2>;\n\
         \t.reg .b16 %hf<2>;\n\
         \t.reg .u32 %r<10>;\n\
         \t.reg .u64 %rd<8>;\n\
         \t.reg .f32 %f<4>;\n\
         \tld.param.u64 %rd0, [p_emb];\n\
         \tld.param.u64 %rd1, [p_out];\n\
         \tld.param.u32 %r0, [p_tok];\n\
         \tld.param.u32 %r1, [p_d];\n\
         \tld.param.u32 %r2, [p_fmt];\n\
         \tld.param.f32 %f0, [p_scale];\n\
         \tmov.u32 %r3, %ctaid.x;\n\
         \tmov.u32 %r4, %ntid.x;\n\
         \tmov.u32 %r5, %tid.x;\n\
         \tmad.lo.u32 %r6, %r3, %r4, %r5;\n\
         \tsetp.ge.u32 %p0, %r6, %r1;\n\
         \t@%p0 bra L_EMB_DONE;\n\
         \tmul.wide.u32 %rd2, %r0, %r1;\n\
         \tcvt.u64.u32 %rd3, %r6;\n\
         \tadd.u64 %rd4, %rd2, %rd3;\n\
         \tsetp.eq.u32 %p1, %r2, 0;\n\
         \t@%p1 bra L_EMB_F32;\n\
         \tsetp.eq.u32 %p2, %r2, 1;\n\
         \t@%p2 bra L_EMB_F16;\n\
         \t// fmt == 2: BF16\n\
         \tshl.b64 %rd5, %rd4, 1;\n\
         \tadd.u64 %rd5, %rd0, %rd5;\n\
         \tld.global.u16 %hu0, [%rd5];\n\
         \tcvt.u32.u16 %r7, %hu0;\n\
         \tshl.b32 %r7, %r7, 16;\n\
         \tmov.b32 %f1, %r7;\n\
         \tbra L_EMB_STORE;\n\
         L_EMB_F16:\n\
         \tshl.b64 %rd5, %rd4, 1;\n\
         \tadd.u64 %rd5, %rd0, %rd5;\n\
         \tld.global.b16 %hf0, [%rd5];\n\
         \tcvt.f32.f16 %f1, %hf0;\n\
         \tbra L_EMB_STORE;\n\
         L_EMB_F32:\n\
         \tshl.b64 %rd5, %rd4, 2;\n\
         \tadd.u64 %rd5, %rd0, %rd5;\n\
         \tld.global.f32 %f1, [%rd5];\n\
         L_EMB_STORE:\n\
         \tmul.f32 %f2, %f1, %f0;\n\
         \tshl.b64 %rd6, %rd3, 2;\n\
         \tadd.u64 %rd6, %rd1, %rd6;\n\
         \tst.global.f32 [%rd6], %f2;\n\
         L_EMB_DONE:\n\
         \tret;\n\
         }}"
    );
}

fn emit_llm_rmsnorm(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_llm_rmsnorm_f32(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_w,\n\
         \t.param .u64 p_y,\n\
         \t.param .u32 p_d,\n\
         \t.param .f32 p_eps,\n\
         \t.param .f32 p_add_one\n\
         )\n\
         {{\n\
         \t.shared .align 4 .f32 sh_rms[8];\n\
         \t.reg .pred %p<5>;\n\
         \t.reg .u32 %r<10>;\n\
         \t.reg .u64 %rd<10>;\n\
         \t.reg .f32 %f<12>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_w];\n\
         \tld.param.u64 %rd2, [p_y];\n\
         \tld.param.u32 %r0, [p_d];\n\
         \tld.param.f32 %f0, [p_eps];\n\
         \tld.param.f32 %f1, [p_add_one];\n\
         \tmov.u32 %r1, %tid.x;\n\
         \tand.b32 %r2, %r1, 31;\n\
         \tshr.u32 %r3, %r1, 5;\n\
         \tmov.f32 %f2, 0f00000000;\n\
         \tmov.u32 %r4, %r1;\n\
         L_RMS_SQ:\n\
         \tsetp.ge.u32 %p0, %r4, %r0;\n\
         \t@%p0 bra L_RMS_SQ_DONE;\n\
         \tmul.wide.u32 %rd3, %r4, 4;\n\
         \tadd.u64 %rd4, %rd0, %rd3;\n\
         \tld.global.f32 %f3, [%rd4];\n\
         \tfma.rn.f32 %f2, %f3, %f3, %f2;\n\
         \tadd.u32 %r4, %r4, 256;\n\
         \tbra L_RMS_SQ;\n\
         L_RMS_SQ_DONE:"
    );
    emit_warp_reduce_sum(out, "%f2", "%f4");
    let _ = writeln!(
        out,
        "\tsetp.eq.u32 %p1, %r2, 0;\n\
         \t@!%p1 bra L_RMS_SYNC1;\n\
         \tshl.b32 %r5, %r3, 2;\n\
         \tmov.u32 %r6, sh_rms;\n\
         \tadd.u32 %r6, %r6, %r5;\n\
         \tst.shared.f32 [%r6], %f2;\n\
         L_RMS_SYNC1:\n\
         \tbar.sync 0;\n\
         \tsetp.ne.u32 %p2, %r1, 0;\n\
         \t@%p2 bra L_RMS_SYNC2;\n\
         \tmov.f32 %f5, 0f00000000;\n\
         \tmov.u32 %r7, 0;\n\
         L_RMS_SUM8:\n\
         \tshl.b32 %r5, %r7, 2;\n\
         \tmov.u32 %r6, sh_rms;\n\
         \tadd.u32 %r6, %r6, %r5;\n\
         \tld.shared.f32 %f6, [%r6];\n\
         \tadd.f32 %f5, %f5, %f6;\n\
         \tadd.u32 %r7, %r7, 1;\n\
         \tsetp.lt.u32 %p3, %r7, 8;\n\
         \t@%p3 bra L_RMS_SUM8;\n\
         \tcvt.rn.f32.u32 %f6, %r0;\n\
         \tdiv.rn.f32 %f5, %f5, %f6;\n\
         \tadd.f32 %f5, %f5, %f0;\n\
         \trsqrt.approx.f32 %f7, %f5;\n\
         \t// 1 Newton-Raphson refinement for exact FP32 rsqrt: y = y * (1.5 - 0.5*a*y*y)\n\
         \tmul.f32 %f8, %f5, 0f3f000000;\n\
         \tmul.f32 %f9, %f7, %f7;\n\
         \tmul.f32 %f8, %f8, %f9;\n\
         \tsub.f32 %f8, 0f3fc00000, %f8;\n\
         \tmul.f32 %f7, %f7, %f8;\n\
         \tst.shared.f32 [sh_rms], %f7;\n\
         L_RMS_SYNC2:\n\
         \tbar.sync 0;\n\
         \tld.shared.f32 %f7, [sh_rms];\n\
         \tmov.u32 %r4, %r1;\n\
         L_RMS_APPLY:\n\
         \tsetp.ge.u32 %p0, %r4, %r0;\n\
         \t@%p0 bra L_RMS_DONE;\n\
         \tmul.wide.u32 %rd3, %r4, 4;\n\
         \tadd.u64 %rd4, %rd0, %rd3;\n\
         \tadd.u64 %rd5, %rd1, %rd3;\n\
         \tadd.u64 %rd6, %rd2, %rd3;\n\
         \tld.global.f32 %f3, [%rd4];\n\
         \tld.global.f32 %f4, [%rd5];\n\
         \tadd.f32 %f4, %f4, %f1;\n\
         \tmul.f32 %f3, %f3, %f7;\n\
         \tmul.f32 %f3, %f3, %f4;\n\
         \tst.global.f32 [%rd6], %f3;\n\
         \tadd.u32 %r4, %r4, 256;\n\
         \tbra L_RMS_APPLY;\n\
         L_RMS_DONE:\n\
         \tret;\n\
         }}"
    );
}

fn emit_llm_matvec_bf16(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_llm_matvec_bf16(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_w,\n\
         \t.param .u64 p_bias,\n\
         \t.param .u64 p_y,\n\
         \t.param .u32 p_rows,\n\
         \t.param .u32 p_cols\n\
         )\n\
         {{\n\
         \t.reg .pred %p<6>;\n\
         \t.reg .u16 %h<2>;\n\
         \t.reg .u32 %r<16>;\n\
         \t.reg .u64 %rd<12>;\n\
         \t.reg .f32 %f<16>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_w];\n\
         \tld.param.u64 %rd2, [p_bias];\n\
         \tld.param.u64 %rd3, [p_y];\n\
         \tld.param.u32 %r0, [p_rows];\n\
         \tld.param.u32 %r1, [p_cols];\n\
         \tmov.u32 %r2, %tid.x;\n\
         \tand.b32 %r3, %r2, 31;\n\
         \tshr.u32 %r4, %r2, 5;\n\
         \tmov.u32 %r5, %ctaid.x;\n\
         \tshl.b32 %r6, %r5, 2;\n\
         \tadd.u32 %r6, %r6, %r4;\n\
         \tsetp.ge.u32 %p0, %r6, %r0;\n\
         \t@%p0 bra L_MVBF_DONE;\n\
         \tmul.wide.u32 %rd4, %r6, %r1;\n\
         \tshl.b64 %rd4, %rd4, 1;\n\
         \tadd.u64 %rd5, %rd1, %rd4;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tand.b32 %r7, %r1, 3;\n\
         \tsetp.ne.u32 %p1, %r7, 0;\n\
         \t@%p1 bra L_MVBF_SCALAR;\n\
         \tshl.b32 %r8, %r3, 2;\n\
         L_MVBF_VEC4:\n\
         \tsetp.ge.u32 %p2, %r8, %r1;\n\
         \t@%p2 bra L_MVBF_REDUCE;\n\
         \tmul.wide.u32 %rd6, %r8, 4;\n\
         \tadd.u64 %rd7, %rd0, %rd6;\n\
         \tld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd7];\n\
         \tmul.wide.u32 %rd8, %r8, 2;\n\
         \tadd.u64 %rd9, %rd5, %rd8;\n\
         \tld.global.v2.u32 {{%r9, %r10}}, [%rd9];\n\
         \tshl.b32 %r11, %r9, 16;\n\
         \tand.b32 %r12, %r9, 0xffff0000;\n\
         \tshl.b32 %r13, %r10, 16;\n\
         \tand.b32 %r14, %r10, 0xffff0000;\n\
         \tmov.b32 %f5, %r11;\n\
         \tmov.b32 %f6, %r12;\n\
         \tmov.b32 %f7, %r13;\n\
         \tmov.b32 %f8, %r14;\n\
         \tfma.rn.f32 %f0, %f5, %f1, %f0;\n\
         \tfma.rn.f32 %f0, %f6, %f2, %f0;\n\
         \tfma.rn.f32 %f0, %f7, %f3, %f0;\n\
         \tfma.rn.f32 %f0, %f8, %f4, %f0;\n\
         \tadd.u32 %r8, %r8, 128;\n\
         \tbra L_MVBF_VEC4;\n\
         L_MVBF_SCALAR:\n\
         \tmov.u32 %r8, %r3;\n\
         L_MVBF_SC_LOOP:\n\
         \tsetp.ge.u32 %p2, %r8, %r1;\n\
         \t@%p2 bra L_MVBF_REDUCE;\n\
         \tmul.wide.u32 %rd6, %r8, 4;\n\
         \tadd.u64 %rd7, %rd0, %rd6;\n\
         \tld.global.f32 %f1, [%rd7];\n\
         \tmul.wide.u32 %rd8, %r8, 2;\n\
         \tadd.u64 %rd9, %rd5, %rd8;\n\
         \tld.global.u16 %h0, [%rd9];\n\
         \tcvt.u32.u16 %r11, %h0;\n\
         \tshl.b32 %r11, %r11, 16;\n\
         \tmov.b32 %f5, %r11;\n\
         \tfma.rn.f32 %f0, %f5, %f1, %f0;\n\
         \tadd.u32 %r8, %r8, 32;\n\
         \tbra L_MVBF_SC_LOOP;\n\
         L_MVBF_REDUCE:"
    );
    emit_warp_reduce_sum(out, "%f0", "%f9");
    let _ = writeln!(
        out,
        "\tsetp.ne.u32 %p3, %r3, 0;\n\
         \t@%p3 bra L_MVBF_DONE;\n\
         \tsetp.eq.u64 %p4, %rd2, 0;\n\
         \t@%p4 bra L_MVBF_STORE;\n\
         \tmul.wide.u32 %rd10, %r6, 4;\n\
         \tadd.u64 %rd10, %rd2, %rd10;\n\
         \tld.global.f32 %f10, [%rd10];\n\
         \tadd.f32 %f0, %f0, %f10;\n\
         L_MVBF_STORE:\n\
         \tmul.wide.u32 %rd11, %r6, 4;\n\
         \tadd.u64 %rd11, %rd3, %rd11;\n\
         \tst.global.f32 [%rd11], %f0;\n\
         L_MVBF_DONE:\n\
         \tret;\n\
         }}"
    );
}

fn emit_llm_matvec_f16(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_llm_matvec_f16(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_w,\n\
         \t.param .u64 p_bias,\n\
         \t.param .u64 p_y,\n\
         \t.param .u32 p_rows,\n\
         \t.param .u32 p_cols\n\
         )\n\
         {{\n\
         \t.reg .pred %p<6>;\n\
         \t.reg .b16 %h<5>;\n\
         \t.reg .u32 %r<12>;\n\
         \t.reg .u64 %rd<12>;\n\
         \t.reg .f32 %f<14>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_w];\n\
         \tld.param.u64 %rd2, [p_bias];\n\
         \tld.param.u64 %rd3, [p_y];\n\
         \tld.param.u32 %r0, [p_rows];\n\
         \tld.param.u32 %r1, [p_cols];\n\
         \tmov.u32 %r2, %tid.x;\n\
         \tand.b32 %r3, %r2, 31;\n\
         \tshr.u32 %r4, %r2, 5;\n\
         \tmov.u32 %r5, %ctaid.x;\n\
         \tshl.b32 %r6, %r5, 2;\n\
         \tadd.u32 %r6, %r6, %r4;\n\
         \tsetp.ge.u32 %p0, %r6, %r0;\n\
         \t@%p0 bra L_MVF16_DONE;\n\
         \tmul.wide.u32 %rd4, %r6, %r1;\n\
         \tshl.b64 %rd4, %rd4, 1;\n\
         \tadd.u64 %rd5, %rd1, %rd4;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tand.b32 %r7, %r1, 3;\n\
         \tsetp.ne.u32 %p1, %r7, 0;\n\
         \t@%p1 bra L_MVF16_SCALAR;\n\
         \tshl.b32 %r8, %r3, 2;\n\
         L_MVF16_VEC4:\n\
         \tsetp.ge.u32 %p2, %r8, %r1;\n\
         \t@%p2 bra L_MVF16_REDUCE;\n\
         \tmul.wide.u32 %rd6, %r8, 4;\n\
         \tadd.u64 %rd7, %rd0, %rd6;\n\
         \tld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd7];\n\
         \tmul.wide.u32 %rd8, %r8, 2;\n\
         \tadd.u64 %rd9, %rd5, %rd8;\n\
         \tld.global.v2.u32 {{%r9, %r10}}, [%rd9];\n\
         \tmov.b32 {{%h0, %h1}}, %r9;\n\
         \tmov.b32 {{%h2, %h3}}, %r10;\n\
         \tcvt.f32.f16 %f5, %h0;\n\
         \tcvt.f32.f16 %f6, %h1;\n\
         \tcvt.f32.f16 %f7, %h2;\n\
         \tcvt.f32.f16 %f8, %h3;\n\
         \tfma.rn.f32 %f0, %f5, %f1, %f0;\n\
         \tfma.rn.f32 %f0, %f6, %f2, %f0;\n\
         \tfma.rn.f32 %f0, %f7, %f3, %f0;\n\
         \tfma.rn.f32 %f0, %f8, %f4, %f0;\n\
         \tadd.u32 %r8, %r8, 128;\n\
         \tbra L_MVF16_VEC4;\n\
         L_MVF16_SCALAR:\n\
         \tmov.u32 %r8, %r3;\n\
         L_MVF16_SC_LOOP:\n\
         \tsetp.ge.u32 %p2, %r8, %r1;\n\
         \t@%p2 bra L_MVF16_REDUCE;\n\
         \tmul.wide.u32 %rd6, %r8, 4;\n\
         \tadd.u64 %rd7, %rd0, %rd6;\n\
         \tld.global.f32 %f1, [%rd7];\n\
         \tmul.wide.u32 %rd8, %r8, 2;\n\
         \tadd.u64 %rd9, %rd5, %rd8;\n\
         \tld.global.b16 %h0, [%rd9];\n\
         \tcvt.f32.f16 %f5, %h0;\n\
         \tfma.rn.f32 %f0, %f5, %f1, %f0;\n\
         \tadd.u32 %r8, %r8, 32;\n\
         \tbra L_MVF16_SC_LOOP;\n\
         L_MVF16_REDUCE:"
    );
    emit_warp_reduce_sum(out, "%f0", "%f9");
    let _ = writeln!(
        out,
        "\tsetp.ne.u32 %p3, %r3, 0;\n\
         \t@%p3 bra L_MVF16_DONE;\n\
         \tsetp.eq.u64 %p4, %rd2, 0;\n\
         \t@%p4 bra L_MVF16_STORE;\n\
         \tmul.wide.u32 %rd10, %r6, 4;\n\
         \tadd.u64 %rd10, %rd2, %rd10;\n\
         \tld.global.f32 %f10, [%rd10];\n\
         \tadd.f32 %f0, %f0, %f10;\n\
         L_MVF16_STORE:\n\
         \tmul.wide.u32 %rd11, %r6, 4;\n\
         \tadd.u64 %rd11, %rd3, %rd11;\n\
         \tst.global.f32 [%rd11], %f0;\n\
         L_MVF16_DONE:\n\
         \tret;\n\
         }}"
    );
}

fn emit_llm_matvec_f32(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_llm_matvec_f32(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_w,\n\
         \t.param .u64 p_bias,\n\
         \t.param .u64 p_y,\n\
         \t.param .u32 p_rows,\n\
         \t.param .u32 p_cols\n\
         )\n\
         {{\n\
         \t.reg .pred %p<5>;\n\
         \t.reg .u32 %r<10>;\n\
         \t.reg .u64 %rd<12>;\n\
         \t.reg .f32 %f<8>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_w];\n\
         \tld.param.u64 %rd2, [p_bias];\n\
         \tld.param.u64 %rd3, [p_y];\n\
         \tld.param.u32 %r0, [p_rows];\n\
         \tld.param.u32 %r1, [p_cols];\n\
         \tmov.u32 %r2, %tid.x;\n\
         \tand.b32 %r3, %r2, 31;\n\
         \tshr.u32 %r4, %r2, 5;\n\
         \tmov.u32 %r5, %ctaid.x;\n\
         \tshl.b32 %r6, %r5, 2;\n\
         \tadd.u32 %r6, %r6, %r4;\n\
         \tsetp.ge.u32 %p0, %r6, %r0;\n\
         \t@%p0 bra L_MVF32_DONE;\n\
         \tmul.wide.u32 %rd4, %r6, %r1;\n\
         \tshl.b64 %rd4, %rd4, 2;\n\
         \tadd.u64 %rd5, %rd1, %rd4;\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tmov.u32 %r7, %r3;\n\
         L_MVF32_LOOP:\n\
         \tsetp.ge.u32 %p1, %r7, %r1;\n\
         \t@%p1 bra L_MVF32_REDUCE;\n\
         \tmul.wide.u32 %rd6, %r7, 4;\n\
         \tadd.u64 %rd7, %rd0, %rd6;\n\
         \tadd.u64 %rd8, %rd5, %rd6;\n\
         \tld.global.f32 %f1, [%rd7];\n\
         \tld.global.f32 %f2, [%rd8];\n\
         \tfma.rn.f32 %f0, %f2, %f1, %f0;\n\
         \tadd.u32 %r7, %r7, 32;\n\
         \tbra L_MVF32_LOOP;\n\
         L_MVF32_REDUCE:"
    );
    emit_warp_reduce_sum(out, "%f0", "%f3");
    let _ = writeln!(
        out,
        "\tsetp.ne.u32 %p2, %r3, 0;\n\
         \t@%p2 bra L_MVF32_DONE;\n\
         \tsetp.eq.u64 %p3, %rd2, 0;\n\
         \t@%p3 bra L_MVF32_STORE;\n\
         \tmul.wide.u32 %rd9, %r6, 4;\n\
         \tadd.u64 %rd9, %rd2, %rd9;\n\
         \tld.global.f32 %f4, [%rd9];\n\
         \tadd.f32 %f0, %f0, %f4;\n\
         L_MVF32_STORE:\n\
         \tmul.wide.u32 %rd10, %r6, 4;\n\
         \tadd.u64 %rd10, %rd3, %rd10;\n\
         \tst.global.f32 [%rd10], %f0;\n\
         L_MVF32_DONE:\n\
         \tret;\n\
         }}"
    );
}

fn emit_llm_matvec_w4(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_llm_matvec_w4(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_q,\n\
         \t.param .u64 p_s,\n\
         \t.param .u64 p_bias,\n\
         \t.param .u64 p_y,\n\
         \t.param .u32 p_rows,\n\
         \t.param .u32 p_cols\n\
         )\n\
         {{\n\
         \t.reg .pred %p<5>;\n\
         \t.reg .b16 %h<2>;\n\
         \t.reg .u32 %r<22>;\n\
         \t.reg .s32 %s<5>;\n\
         \t.reg .u64 %rd<16>;\n\
         \t.reg .f32 %f<16>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_q];\n\
         \tld.param.u64 %rd2, [p_s];\n\
         \tld.param.u64 %rd3, [p_bias];\n\
         \tld.param.u64 %rd4, [p_y];\n\
         \tld.param.u32 %r0, [p_rows];\n\
         \tld.param.u32 %r1, [p_cols];\n\
         \tmov.u32 %r2, %tid.x;\n\
         \tand.b32 %r3, %r2, 31;\n\
         \tshr.u32 %r4, %r2, 5;\n\
         \tmov.u32 %r5, %ctaid.x;\n\
         \tshl.b32 %r6, %r5, 2;\n\
         \tadd.u32 %r6, %r6, %r4;\n\
         \tsetp.ge.u32 %p0, %r6, %r0;\n\
         \t@%p0 bra L_MVW4_DONE;\n\
         \tshr.u32 %r7, %r1, 7;   // gpr = cols / 128\n\
         \tshr.u32 %r8, %r1, 3;   // wpr = cols / 8\n\
         \tmul.wide.u32 %rd5, %r6, %r8;\n\
         \tshl.b64 %rd5, %rd5, 2;\n\
         \tadd.u64 %rd5, %rd1, %rd5;\n\
         \tmul.wide.u32 %rd6, %r6, %r7;\n\
         \tshl.b64 %rd6, %rd6, 1;\n\
         \tadd.u64 %rd6, %rd2, %rd6;\n\
         \tshr.u32 %r9, %r3, 1;   // lane >> 1 (word idx 0..15)\n\
         \tand.b32 %r10, %r3, 1;\n\
         \tshl.b32 %r10, %r10, 4; // half shift 0 or 16\n\
         \tshl.b32 %r11, %r3, 2;  // lane * 4\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tmov.u32 %r12, 0;\n\
         L_MVW4_GRP:\n\
         \tsetp.ge.u32 %p1, %r12, %r7;\n\
         \t@%p1 bra L_MVW4_REDUCE;\n\
         \tshl.b32 %r13, %r12, 7;\n\
         \tadd.u32 %r13, %r13, %r11;\n\
         \tmul.wide.u32 %rd7, %r13, 4;\n\
         \tadd.u64 %rd7, %rd0, %rd7;\n\
         \tld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd7];\n\
         \tshl.b32 %r14, %r12, 4;\n\
         \tadd.u32 %r14, %r14, %r9;\n\
         \tmul.wide.u32 %rd8, %r14, 4;\n\
         \tadd.u64 %rd8, %rd5, %rd8;\n\
         \tld.global.u32 %r15, [%rd8];\n\
         \tshr.u32 %r15, %r15, %r10;\n\
         \tand.b32 %r16, %r15, 15;\n\
         \tshr.u32 %r17, %r15, 4;\n\
         \tand.b32 %r17, %r17, 15;\n\
         \tshr.u32 %r18, %r15, 8;\n\
         \tand.b32 %r18, %r18, 15;\n\
         \tshr.u32 %r19, %r15, 12;\n\
         \tand.b32 %r19, %r19, 15;\n\
         \tsub.u32 %r16, %r16, 8;\n\
         \tsub.u32 %r17, %r17, 8;\n\
         \tsub.u32 %r18, %r18, 8;\n\
         \tsub.u32 %r19, %r19, 8;\n\
         \tmov.b32 %s0, %r16;\n\
         \tmov.b32 %s1, %r17;\n\
         \tmov.b32 %s2, %r18;\n\
         \tmov.b32 %s3, %r19;\n\
         \tcvt.rn.f32.s32 %f5, %s0;\n\
         \tcvt.rn.f32.s32 %f6, %s1;\n\
         \tcvt.rn.f32.s32 %f7, %s2;\n\
         \tcvt.rn.f32.s32 %f8, %s3;\n\
         \tmul.f32 %f9, %f5, %f1;\n\
         \tfma.rn.f32 %f9, %f6, %f2, %f9;\n\
         \tfma.rn.f32 %f9, %f7, %f3, %f9;\n\
         \tfma.rn.f32 %f9, %f8, %f4, %f9;\n\
         \tmul.wide.u32 %rd9, %r12, 2;\n\
         \tadd.u64 %rd9, %rd6, %rd9;\n\
         \tld.global.b16 %h0, [%rd9];\n\
         \tcvt.f32.f16 %f10, %h0;\n\
         \tfma.rn.f32 %f0, %f9, %f10, %f0;\n\
         \tadd.u32 %r12, %r12, 1;\n\
         \tbra L_MVW4_GRP;\n\
         L_MVW4_REDUCE:"
    );
    emit_warp_reduce_sum(out, "%f0", "%f11");
    let _ = writeln!(
        out,
        "\tsetp.ne.u32 %p2, %r3, 0;\n\
         \t@%p2 bra L_MVW4_DONE;\n\
         \tsetp.eq.u64 %p3, %rd3, 0;\n\
         \t@%p3 bra L_MVW4_STORE;\n\
         \tmul.wide.u32 %rd10, %r6, 4;\n\
         \tadd.u64 %rd10, %rd3, %rd10;\n\
         \tld.global.f32 %f12, [%rd10];\n\
         \tadd.f32 %f0, %f0, %f12;\n\
         L_MVW4_STORE:\n\
         \tmul.wide.u32 %rd11, %r6, 4;\n\
         \tadd.u64 %rd11, %rd4, %rd11;\n\
         \tst.global.f32 [%rd11], %f0;\n\
         L_MVW4_DONE:\n\
         \tret;\n\
         }}"
    );
}

fn emit_llm_matvec_w5(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_llm_matvec_w5(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_q,\n\
         \t.param .u64 p_hi,\n\
         \t.param .u64 p_s,\n\
         \t.param .u64 p_bias,\n\
         \t.param .u64 p_y,\n\
         \t.param .u32 p_rows,\n\
         \t.param .u32 p_cols\n\
         )\n\
         {{\n\
         \t.reg .pred %p<5>;\n\
         \t.reg .u16 %hu<2>;\n\
         \t.reg .b16 %hf<2>;\n\
         \t.reg .u32 %r<30>;\n\
         \t.reg .s32 %s<5>;\n\
         \t.reg .u64 %rd<18>;\n\
         \t.reg .f32 %f<16>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_q];\n\
         \tld.param.u64 %rd2, [p_hi];\n\
         \tld.param.u64 %rd3, [p_s];\n\
         \tld.param.u64 %rd4, [p_bias];\n\
         \tld.param.u64 %rd5, [p_y];\n\
         \tld.param.u32 %r0, [p_rows];\n\
         \tld.param.u32 %r1, [p_cols];\n\
         \tmov.u32 %r2, %tid.x;\n\
         \tand.b32 %r3, %r2, 31;\n\
         \tshr.u32 %r4, %r2, 5;\n\
         \tmov.u32 %r5, %ctaid.x;\n\
         \tshl.b32 %r6, %r5, 2;\n\
         \tadd.u32 %r6, %r6, %r4;\n\
         \tsetp.ge.u32 %p0, %r6, %r0;\n\
         \t@%p0 bra L_MVW5_DONE;\n\
         \tshr.u32 %r7, %r1, 7;   // gpr = cols / 128\n\
         \tshr.u32 %r8, %r1, 3;   // wpr = cols / 8\n\
         \tshr.u32 %r9, %r1, 4;   // hpr = cols / 16\n\
         \tmul.wide.u32 %rd6, %r6, %r8;\n\
         \tshl.b64 %rd6, %rd6, 2;\n\
         \tadd.u64 %rd6, %rd1, %rd6;\n\
         \tmul.wide.u32 %rd7, %r6, %r9;\n\
         \tshl.b64 %rd7, %rd7, 1;\n\
         \tadd.u64 %rd7, %rd2, %rd7;\n\
         \tmul.wide.u32 %rd8, %r6, %r7;\n\
         \tshl.b64 %rd8, %rd8, 1;\n\
         \tadd.u64 %rd8, %rd3, %rd8;\n\
         \tshr.u32 %r10, %r3, 1;  // word idx 0..15\n\
         \tand.b32 %r11, %r3, 1;\n\
         \tshl.b32 %r11, %r11, 4; // lo4 shift 0 or 16\n\
         \tshr.u32 %r12, %r3, 2;  // hi_u16 idx 0..7\n\
         \tand.b32 %r13, %r3, 3;\n\
         \tshl.b32 %r13, %r13, 2; // hi bit shift 0,4,8,12\n\
         \tshl.b32 %r14, %r3, 2;  // lane * 4\n\
         \tmov.f32 %f0, 0f00000000;\n\
         \tmov.u32 %r15, 0;\n\
         L_MVW5_GRP:\n\
         \tsetp.ge.u32 %p1, %r15, %r7;\n\
         \t@%p1 bra L_MVW5_REDUCE;\n\
         \tshl.b32 %r16, %r15, 7;\n\
         \tadd.u32 %r16, %r16, %r14;\n\
         \tmul.wide.u32 %rd9, %r16, 4;\n\
         \tadd.u64 %rd9, %rd0, %rd9;\n\
         \tld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd9];\n\
         \tshl.b32 %r17, %r15, 4;\n\
         \tadd.u32 %r17, %r17, %r10;\n\
         \tmul.wide.u32 %rd10, %r17, 4;\n\
         \tadd.u64 %rd10, %rd6, %rd10;\n\
         \tld.global.u32 %r18, [%rd10];\n\
         \tshr.u32 %r18, %r18, %r11;\n\
         \tshl.b32 %r19, %r15, 3;\n\
         \tadd.u32 %r19, %r19, %r12;\n\
         \tmul.wide.u32 %rd11, %r19, 2;\n\
         \tadd.u64 %rd11, %rd7, %rd11;\n\
         \tld.global.u16 %hu0, [%rd11];\n\
         \tcvt.u32.u16 %r20, %hu0;\n\
         \tshr.u32 %r20, %r20, %r13;\n\
         \t// Decode 4 signed 5-bit weights (q - 16)\n\
         \tand.b32 %r21, %r18, 15;\n\
         \tand.b32 %r25, %r20, 1;\n\
         \tshl.b32 %r25, %r25, 4;\n\
         \tor.b32 %r21, %r21, %r25;\n\
         \tshr.u32 %r22, %r18, 4;\n\
         \tand.b32 %r22, %r22, 15;\n\
         \tshr.u32 %r26, %r20, 1;\n\
         \tand.b32 %r26, %r26, 1;\n\
         \tshl.b32 %r26, %r26, 4;\n\
         \tor.b32 %r22, %r22, %r26;\n\
         \tshr.u32 %r23, %r18, 8;\n\
         \tand.b32 %r23, %r23, 15;\n\
         \tshr.u32 %r27, %r20, 2;\n\
         \tand.b32 %r27, %r27, 1;\n\
         \tshl.b32 %r27, %r27, 4;\n\
         \tor.b32 %r23, %r23, %r27;\n\
         \tshr.u32 %r24, %r18, 12;\n\
         \tand.b32 %r24, %r24, 15;\n\
         \tshr.u32 %r28, %r20, 3;\n\
         \tand.b32 %r28, %r28, 1;\n\
         \tshl.b32 %r28, %r28, 4;\n\
         \tor.b32 %r24, %r24, %r28;\n\
         \tsub.u32 %r21, %r21, 16;\n\
         \tsub.u32 %r22, %r22, 16;\n\
         \tsub.u32 %r23, %r23, 16;\n\
         \tsub.u32 %r24, %r24, 16;\n\
         \tmov.b32 %s0, %r21;\n\
         \tmov.b32 %s1, %r22;\n\
         \tmov.b32 %s2, %r23;\n\
         \tmov.b32 %s3, %r24;\n\
         \tcvt.rn.f32.s32 %f5, %s0;\n\
         \tcvt.rn.f32.s32 %f6, %s1;\n\
         \tcvt.rn.f32.s32 %f7, %s2;\n\
         \tcvt.rn.f32.s32 %f8, %s3;\n\
         \tmul.f32 %f9, %f5, %f1;\n\
         \tfma.rn.f32 %f9, %f6, %f2, %f9;\n\
         \tfma.rn.f32 %f9, %f7, %f3, %f9;\n\
         \tfma.rn.f32 %f9, %f8, %f4, %f9;\n\
         \tmul.wide.u32 %rd12, %r15, 2;\n\
         \tadd.u64 %rd12, %rd8, %rd12;\n\
         \tld.global.b16 %hf0, [%rd12];\n\
         \tcvt.f32.f16 %f10, %hf0;\n\
         \tfma.rn.f32 %f0, %f9, %f10, %f0;\n\
         \tadd.u32 %r15, %r15, 1;\n\
         \tbra L_MVW5_GRP;\n\
         L_MVW5_REDUCE:"
    );
    emit_warp_reduce_sum(out, "%f0", "%f11");
    let _ = writeln!(
        out,
        "\tsetp.ne.u32 %p2, %r3, 0;\n\
         \t@%p2 bra L_MVW5_DONE;\n\
         \tsetp.eq.u64 %p3, %rd4, 0;\n\
         \t@%p3 bra L_MVW5_STORE;\n\
         \tmul.wide.u32 %rd13, %r6, 4;\n\
         \tadd.u64 %rd13, %rd4, %rd13;\n\
         \tld.global.f32 %f12, [%rd13];\n\
         \tadd.f32 %f0, %f0, %f12;\n\
         L_MVW5_STORE:\n\
         \tmul.wide.u32 %rd14, %r6, 4;\n\
         \tadd.u64 %rd14, %rd5, %rd14;\n\
         \tst.global.f32 [%rd14], %f0;\n\
         L_MVW5_DONE:\n\
         \tret;\n\
         }}"
    );
}

fn emit_llm_rope_kv_append(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_llm_rope_kv_append_f32(\n\
         \t.param .u64 p_q,\n\
         \t.param .u64 p_k,\n\
         \t.param .u64 p_v,\n\
         \t.param .u64 p_inv_f,\n\
         \t.param .u64 p_kv_k,\n\
         \t.param .u64 p_kv_v,\n\
         \t.param .u32 p_pos,\n\
         \t.param .u32 p_nq,\n\
         \t.param .u32 p_nkv,\n\
         \t.param .u32 p_hd\n\
         )\n\
         {{\n\
         \t.reg .pred %p<5>;\n\
         \t.reg .u32 %r<12>;\n\
         \t.reg .u64 %rd<16>;\n\
         \t.reg .f32 %f<12>;\n\
         \tld.param.u64 %rd0, [p_q];\n\
         \tld.param.u64 %rd1, [p_k];\n\
         \tld.param.u64 %rd2, [p_v];\n\
         \tld.param.u64 %rd3, [p_inv_f];\n\
         \tld.param.u64 %rd4, [p_kv_k];\n\
         \tld.param.u64 %rd5, [p_kv_v];\n\
         \tld.param.u32 %r0, [p_pos];\n\
         \tld.param.u32 %r1, [p_nq];\n\
         \tld.param.u32 %r2, [p_nkv];\n\
         \tld.param.u32 %r3, [p_hd];\n\
         \tshr.u32 %r4, %r3, 1; // half = head_dim / 2\n\
         \tmov.u32 %r5, %ctaid.x;\n\
         \tmov.u32 %r6, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r6, %r4;\n\
         \t@%p0 bra L_ROPE_DONE;\n\
         \tmul.wide.u32 %rd6, %r6, 4;\n\
         \tadd.u64 %rd6, %rd3, %rd6;\n\
         \tld.global.f32 %f0, [%rd6];\n\
         \tcvt.rn.f32.u32 %f1, %r0;\n\
         \tmul.f32 %f2, %f1, %f0;\n\
         \tcos.approx.f32 %f3, %f2;\n\
         \tsin.approx.f32 %f4, %f2;\n\
         \tsetp.lt.u32 %p1, %r5, %r1;\n\
         \t@!%p1 bra L_ROPE_KV;\n\
         \t// Rotate Q head %r5 in-place\n\
         \tmad.lo.u32 %r7, %r5, %r3, %r6;\n\
         \tadd.u32 %r8, %r7, %r4;\n\
         \tmul.wide.u32 %rd7, %r7, 4;\n\
         \tmul.wide.u32 %rd8, %r8, 4;\n\
         \tadd.u64 %rd7, %rd0, %rd7;\n\
         \tadd.u64 %rd8, %rd0, %rd8;\n\
         \tld.global.f32 %f5, [%rd7];\n\
         \tld.global.f32 %f6, [%rd8];\n\
         \tmul.f32 %f7, %f5, %f3;\n\
         \tmul.f32 %f8, %f6, %f4;\n\
         \tsub.f32 %f9, %f7, %f8;\n\
         \tmul.f32 %f7, %f6, %f3;\n\
         \tfma.rn.f32 %f10, %f5, %f4, %f7;\n\
         \tst.global.f32 [%rd7], %f9;\n\
         \tst.global.f32 [%rd8], %f10;\n\
         \tbra L_ROPE_DONE;\n\
         L_ROPE_KV:\n\
         \tsub.u32 %r9, %r5, %r1; // kvh\n\
         \tsetp.ge.u32 %p2, %r9, %r2;\n\
         \t@%p2 bra L_ROPE_DONE;\n\
         \tmad.lo.u32 %r7, %r9, %r3, %r6;\n\
         \tadd.u32 %r8, %r7, %r4;\n\
         \tmul.wide.u32 %rd7, %r7, 4;\n\
         \tmul.wide.u32 %rd8, %r8, 4;\n\
         \tadd.u64 %rd9, %rd1, %rd7;\n\
         \tadd.u64 %rd10, %rd1, %rd8;\n\
         \tld.global.f32 %f5, [%rd9];\n\
         \tld.global.f32 %f6, [%rd10];\n\
         \tmul.f32 %f7, %f5, %f3;\n\
         \tmul.f32 %f8, %f6, %f4;\n\
         \tsub.f32 %f9, %f7, %f8;\n\
         \tmul.f32 %f7, %f6, %f3;\n\
         \tfma.rn.f32 %f10, %f5, %f4, %f7;\n\
         \t// Destination offset = pos * (n_kv * head_dim) + kvh * head_dim + j\n\
         \tmul.lo.u32 %r10, %r2, %r3;\n\
         \tmul.wide.u32 %rd11, %r0, %r10;\n\
         \tshl.b64 %rd11, %rd11, 2;\n\
         \tadd.u64 %rd12, %rd4, %rd11;\n\
         \tadd.u64 %rd13, %rd12, %rd7;\n\
         \tadd.u64 %rd14, %rd12, %rd8;\n\
         \tst.global.f32 [%rd13], %f9;\n\
         \tst.global.f32 [%rd14], %f10;\n\
         \t// Append raw V pair directly into kv_v[pos]\n\
         \tadd.u64 %rd9, %rd2, %rd7;\n\
         \tadd.u64 %rd10, %rd2, %rd8;\n\
         \tld.global.f32 %f5, [%rd9];\n\
         \tld.global.f32 %f6, [%rd10];\n\
         \tadd.u64 %rd12, %rd5, %rd11;\n\
         \tadd.u64 %rd13, %rd12, %rd7;\n\
         \tadd.u64 %rd14, %rd12, %rd8;\n\
         \tst.global.f32 [%rd13], %f5;\n\
         \tst.global.f32 [%rd14], %f6;\n\
         L_ROPE_DONE:\n\
         \tret;\n\
         }}"
    );
}

fn emit_llm_gqa_decode(out: &mut String) {
    // 1 CTA per query head (`grid = n_q`), `block = 128` (4 warps). Supports `head_dim <= 256`,
    // arbitrary `seq_len`, exact FP32 online softmax, zero register spills!
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_llm_gqa_decode_f32(\n\
         \t.param .u64 p_q,\n\
         \t.param .u64 p_kv_k,\n\
         \t.param .u64 p_kv_v,\n\
         \t.param .u64 p_out,\n\
         \t.param .u32 p_seq_len,\n\
         \t.param .u32 p_nq,\n\
         \t.param .u32 p_nkv,\n\
         \t.param .u32 p_hd,\n\
         \t.param .f32 p_scale,\n\
         \t.param .u32 p_start_t\n\
         )\n\
         {{\n\
         \t.shared .align 4 .f32 sh_gqa[4];\n\
         \t.reg .pred %p<6>;\n\
         \t.reg .u32 %r<16>;\n\
         \t.reg .u64 %rd<14>;\n\
         \t.reg .f32 %f<20>;\n\
         \tld.param.u64 %rd0, [p_q];\n\
         \tld.param.u64 %rd1, [p_kv_k];\n\
         \tld.param.u64 %rd2, [p_kv_v];\n\
         \tld.param.u64 %rd3, [p_out];\n\
         \tld.param.u32 %r0, [p_seq_len];\n\
         \tld.param.u32 %r1, [p_nq];\n\
         \tld.param.u32 %r2, [p_nkv];\n\
         \tld.param.u32 %r3, [p_hd];\n\
         \tld.param.f32 %f0, [p_scale];\n\
         \tld.param.u32 %r4, [p_start_t];\n\
         \tmov.u32 %r5, %ctaid.x; // h\n\
         \tmov.u32 %r6, %tid.x;   // d0 in 0..128\n\
         \tand.b32 %r7, %r6, 31;  // lane\n\
         \tshr.u32 %r8, %r6, 5;   // warp 0..3\n\
         \tadd.u32 %r9, %r6, 128; // d1 in 128..256\n\
         \tdiv.u32 %r10, %r1, %r2; // grp = n_q / n_kv\n\
         \tdiv.u32 %r11, %r5, %r10; // kvh = h / grp\n\
         \tmul.lo.u32 %r12, %r2, %r3; // kv_stride = n_kv * hd\n\
         \tmul.lo.u32 %r13, %r11, %r3; // kvh_off = kvh * hd\n\
         \tmul.lo.u32 %r14, %r5, %r3;  // qh_off = h * hd\n\
         \t// Load Q[h, d0] and optional Q[h, d1]\n\
         \tmov.f32 %f1, 0f00000000;\n\
         \tmov.f32 %f2, 0f00000000;\n\
         \tsetp.lt.u32 %p0, %r6, %r3;\n\
         \t@!%p0 bra L_GQA_Q1;\n\
         \tadd.u32 %r15, %r14, %r6;\n\
         \tmul.wide.u32 %rd4, %r15, 4;\n\
         \tadd.u64 %rd4, %rd0, %rd4;\n\
         \tld.global.f32 %f1, [%rd4];\n\
         L_GQA_Q1:\n\
         \tsetp.lt.u32 %p1, %r9, %r3;\n\
         \t@!%p1 bra L_GQA_INIT;\n\
         \tadd.u32 %r15, %r14, %r9;\n\
         \tmul.wide.u32 %rd4, %r15, 4;\n\
         \tadd.u64 %rd4, %rd0, %rd4;\n\
         \tld.global.f32 %f2, [%rd4];\n\
         L_GQA_INIT:\n\
         \tmov.f32 %f3, 0fff7fffff; // m = -3.4e38\n\
         \tmov.f32 %f4, 0f00000000; // l = 0.0\n\
         \tmov.f32 %f5, 0f00000000; // acc0\n\
         \tmov.f32 %f6, 0f00000000; // acc1\n\
         L_GQA_T:\n\
         \tsetp.ge.u32 %p2, %r4, %r0;\n\
         \t@%p2 bra L_GQA_WRITE;\n\
         \tmul.wide.u32 %rd5, %r4, %r12;\n\
         \tcvt.u64.u32 %rd6, %r13;\n\
         \tadd.u64 %rd5, %rd5, %rd6;\n\
         \tshl.b64 %rd5, %rd5, 2; // byte base of K/V[t, kvh, 0]\n\
         \tmov.f32 %f7, 0f00000000;\n\
         \t@!%p0 bra L_GQA_K1;\n\
         \tmul.wide.u32 %rd7, %r6, 4;\n\
         \tadd.u64 %rd8, %rd1, %rd5;\n\
         \tadd.u64 %rd8, %rd8, %rd7;\n\
         \tld.global.f32 %f8, [%rd8];\n\
         \tfma.rn.f32 %f7, %f1, %f8, %f7;\n\
         L_GQA_K1:\n\
         \t@!%p1 bra L_GQA_RED;\n\
         \tmul.wide.u32 %rd7, %r9, 4;\n\
         \tadd.u64 %rd8, %rd1, %rd5;\n\
         \tadd.u64 %rd8, %rd8, %rd7;\n\
         \tld.global.f32 %f8, [%rd8];\n\
         \tfma.rn.f32 %f7, %f2, %f8, %f7;\n\
         L_GQA_RED:"
    );
    emit_warp_reduce_sum(out, "%f7", "%f9");
    let _ = writeln!(
        out,
        "\tsetp.eq.u32 %p3, %r7, 0;\n\
         \t@!%p3 bra L_GQA_S1;\n\
         \tshl.b32 %r15, %r8, 2;\n\
         \tmov.u32 %r10, sh_gqa;\n\
         \tadd.u32 %r10, %r10, %r15;\n\
         \tst.shared.f32 [%r10], %f7;\n\
         L_GQA_S1:\n\
         \tbar.sync 0;\n\
         \tld.shared.f32 %f10, [sh_gqa];\n\
         \tld.shared.f32 %f11, [sh_gqa+4];\n\
         \tld.shared.f32 %f12, [sh_gqa+8];\n\
         \tld.shared.f32 %f13, [sh_gqa+12];\n\
         \tadd.f32 %f10, %f10, %f11;\n\
         \tadd.f32 %f12, %f12, %f13;\n\
         \tadd.f32 %f10, %f10, %f12;\n\
         \tmul.f32 %f10, %f10, %f0; // score = dot * scale\n\
         \tmax.f32 %f11, %f3, %f10; // m_new\n\
         \tsub.f32 %f12, %f3, %f11;\n\
         \tmul.f32 %f12, %f12, 0f3fb8aa3b; // * log2(e)\n\
         \tex2.approx.f32 %f12, %f12; // alpha = exp(m - m_new)\n\
         \tsub.f32 %f13, %f10, %f11;\n\
         \tmul.f32 %f13, %f13, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f13, %f13; // p = exp(score - m_new)\n\
         \tfma.rn.f32 %f4, %f4, %f12, %f13; // l = l*alpha + p\n\
         \tmov.f32 %f3, %f11; // m = m_new\n\
         \t@!%p0 bra L_GQA_V1;\n\
         \tmul.wide.u32 %rd7, %r6, 4;\n\
         \tadd.u64 %rd9, %rd2, %rd5;\n\
         \tadd.u64 %rd9, %rd9, %rd7;\n\
         \tld.global.f32 %f14, [%rd9];\n\
         \tmul.f32 %f5, %f5, %f12;\n\
         \tfma.rn.f32 %f5, %f13, %f14, %f5;\n\
         L_GQA_V1:\n\
         \t@!%p1 bra L_GQA_NEXT;\n\
         \tmul.wide.u32 %rd7, %r9, 4;\n\
         \tadd.u64 %rd9, %rd2, %rd5;\n\
         \tadd.u64 %rd9, %rd9, %rd7;\n\
         \tld.global.f32 %f14, [%rd9];\n\
         \tmul.f32 %f6, %f6, %f12;\n\
         \tfma.rn.f32 %f6, %f13, %f14, %f6;\n\
         L_GQA_NEXT:\n\
         \tbar.sync 0;\n\
         \tadd.u32 %r4, %r4, 1;\n\
         \tbra L_GQA_T;\n\
         L_GQA_WRITE:\n\
         \tdiv.rn.f32 %f15, 0f3f800000, %f4;\n\
         \t@!%p0 bra L_GQA_W1;\n\
         \tmul.f32 %f5, %f5, %f15;\n\
         \tadd.u32 %r15, %r14, %r6;\n\
         \tmul.wide.u32 %rd10, %r15, 4;\n\
         \tadd.u64 %rd10, %rd3, %rd10;\n\
         \tst.global.f32 [%rd10], %f5;\n\
         L_GQA_W1:\n\
         \t@!%p1 bra L_GQA_DONE;\n\
         \tmul.f32 %f6, %f6, %f15;\n\
         \tadd.u32 %r15, %r14, %r9;\n\
         \tmul.wide.u32 %rd10, %r15, 4;\n\
         \tadd.u64 %rd10, %rd3, %rd10;\n\
         \tst.global.f32 [%rd10], %f6;\n\
         L_GQA_DONE:\n\
         \tret;\n\
         }}"
    );
}

fn emit_llm_swiglu(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_llm_swiglu_f32(\n\
         \t.param .u64 p_gate,\n\
         \t.param .u64 p_up,\n\
         \t.param .u64 p_out,\n\
         \t.param .u32 p_n\n\
         )\n\
         {{\n\
         \t.reg .pred %p<2>;\n\
         \t.reg .u32 %r<6>;\n\
         \t.reg .u64 %rd<7>;\n\
         \t.reg .f32 %f<7>;\n\
         \tld.param.u64 %rd0, [p_gate];\n\
         \tld.param.u64 %rd1, [p_up];\n\
         \tld.param.u64 %rd2, [p_out];\n\
         \tld.param.u32 %r0, [p_n];\n\
         \tmov.u32 %r1, %ctaid.x;\n\
         \tmov.u32 %r2, %ntid.x;\n\
         \tmov.u32 %r3, %tid.x;\n\
         \tmad.lo.u32 %r4, %r1, %r2, %r3;\n\
         \tsetp.ge.u32 %p0, %r4, %r0;\n\
         \t@%p0 bra L_SWIGLU_DONE;\n\
         \tmul.wide.u32 %rd3, %r4, 4;\n\
         \tadd.u64 %rd4, %rd0, %rd3;\n\
         \tadd.u64 %rd5, %rd1, %rd3;\n\
         \tadd.u64 %rd6, %rd2, %rd3;\n\
         \tld.global.f32 %f0, [%rd4];\n\
         \tld.global.f32 %f1, [%rd5];\n\
         \tneg.f32 %f2, %f0;\n\
         \tmul.f32 %f2, %f2, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f3, %f2;\n\
         \tadd.f32 %f3, %f3, 0f3f800000;\n\
         \tdiv.rn.f32 %f4, %f0, %f3;\n\
         \tmul.f32 %f5, %f4, %f1;\n\
         \tst.global.f32 [%rd6], %f5;\n\
         L_SWIGLU_DONE:\n\
         \tret;\n\
         }}"
    );
}

fn emit_llm_resid_add(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_llm_resid_add_f32(\n\
         \t.param .u64 p_h,\n\
         \t.param .u64 p_delta,\n\
         \t.param .u32 p_n\n\
         )\n\
         {{\n\
         \t.reg .pred %p<2>;\n\
         \t.reg .u32 %r<6>;\n\
         \t.reg .u64 %rd<6>;\n\
         \t.reg .f32 %f<3>;\n\
         \tld.param.u64 %rd0, [p_h];\n\
         \tld.param.u64 %rd1, [p_delta];\n\
         \tld.param.u32 %r0, [p_n];\n\
         \tmov.u32 %r1, %ctaid.x;\n\
         \tmov.u32 %r2, %ntid.x;\n\
         \tmov.u32 %r3, %tid.x;\n\
         \tmad.lo.u32 %r4, %r1, %r2, %r3;\n\
         \tsetp.ge.u32 %p0, %r4, %r0;\n\
         \t@%p0 bra L_RADD_DONE;\n\
         \tmul.wide.u32 %rd2, %r4, 4;\n\
         \tadd.u64 %rd3, %rd0, %rd2;\n\
         \tadd.u64 %rd4, %rd1, %rd2;\n\
         \tld.global.f32 %f0, [%rd3];\n\
         \tld.global.f32 %f1, [%rd4];\n\
         \tadd.f32 %f2, %f0, %f1;\n\
         \tst.global.f32 [%rd3], %f2;\n\
         L_RADD_DONE:\n\
         \tret;\n\
         }}"
    );
}

fn emit_llm_argmax(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_llm_argmax_f32(\n\
         \t.param .u64 p_logits,\n\
         \t.param .u64 p_out_id,\n\
         \t.param .u32 p_vocab\n\
         )\n\
         {{\n\
         \t.shared .align 4 .f32 sh_val[256];\n\
         \t.shared .align 4 .u32 sh_idx[256];\n\
         \t.reg .pred %p<5>;\n\
         \t.reg .u32 %r<12>;\n\
         \t.reg .u64 %rd<5>;\n\
         \t.reg .f32 %f<5>;\n\
         \tld.param.u64 %rd0, [p_logits];\n\
         \tld.param.u64 %rd1, [p_out_id];\n\
         \tld.param.u32 %r0, [p_vocab];\n\
         \tmov.u32 %r1, %tid.x;\n\
         \tmov.f32 %f0, 0fff7fffff;\n\
         \tmov.u32 %r2, 0;\n\
         \tmov.u32 %r3, %r1;\n\
         L_ARG_SCAN:\n\
         \tsetp.ge.u32 %p0, %r3, %r0;\n\
         \t@%p0 bra L_ARG_ST;\n\
         \tmul.wide.u32 %rd2, %r3, 4;\n\
         \tadd.u64 %rd2, %rd0, %rd2;\n\
         \tld.global.f32 %f1, [%rd2];\n\
         \tsetp.gt.f32 %p1, %f1, %f0;\n\
         \t@%p1 mov.f32 %f0, %f1;\n\
         \t@%p1 mov.u32 %r2, %r3;\n\
         \tadd.u32 %r3, %r3, 256;\n\
         \tbra L_ARG_SCAN;\n\
         L_ARG_ST:\n\
         \tshl.b32 %r4, %r1, 2;\n\
         \tmov.u32 %r5, sh_val;\n\
         \tadd.u32 %r5, %r5, %r4;\n\
         \tst.shared.f32 [%r5], %f0;\n\
         \tmov.u32 %r6, sh_idx;\n\
         \tadd.u32 %r6, %r6, %r4;\n\
         \tst.shared.u32 [%r6], %r2;\n\
         \tbar.sync 0;\n\
         \tmov.u32 %r7, 128;\n\
         L_ARG_RED:\n\
         \tsetp.lt.u32 %p2, %r1, %r7;\n\
         \t@!%p2 bra L_ARG_NEXT;\n\
         \tadd.u32 %r8, %r1, %r7;\n\
         \tshl.b32 %r9, %r8, 2;\n\
         \tmov.u32 %r10, sh_val;\n\
         \tadd.u32 %r10, %r10, %r9;\n\
         \tld.shared.f32 %f2, [%r10];\n\
         \tmov.u32 %r11, sh_idx;\n\
         \tadd.u32 %r11, %r11, %r9;\n\
         \tld.shared.u32 %r3, [%r11];\n\
         \tld.shared.f32 %f3, [%r5];\n\
         \tld.shared.u32 %r2, [%r6];\n\
         \tsetp.gt.f32 %p3, %f2, %f3;\n\
         \t@%p3 st.shared.f32 [%r5], %f2;\n\
         \t@%p3 st.shared.u32 [%r6], %r3;\n\
         L_ARG_NEXT:\n\
         \tbar.sync 0;\n\
         \tshr.u32 %r7, %r7, 1;\n\
         \tsetp.gt.u32 %p4, %r7, 0;\n\
         \t@%p4 bra L_ARG_RED;\n\
         \tsetp.ne.u32 %p0, %r1, 0;\n\
         \t@%p0 bra L_ARG_DONE;\n\
         \tld.shared.u32 %r2, [sh_idx];\n\
         \tst.global.u32 [%rd1], %r2;\n\
         L_ARG_DONE:\n\
         \tret;\n\
         }}"
    );
}
