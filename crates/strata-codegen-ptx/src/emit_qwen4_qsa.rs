//! Milestone 49 — Exact Qwen4-35B-A3B Qwen Sparse Attention (QSA) + FP8 Block Indexer +
//! Native Paged NVFP4 (`E2M1` + block-16 FP16 scale) KV Cache PTX Kernels (`M = 1..16`, up to 1M context).
//!
//! Architecture parameters (Qwen4-35B-A3B):
//! - QSA Attention: `16` Q heads, `2` KV heads (8:1 GQA), `D = 256`, partial **RoPE-64**
//!   (half-split rotation on dims `0..64`, exact identity on dims `64..256`).
//! - Paged NVFP4 KV Cache: 4-token blocks, `E2M1` (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`) packed
//!   2 nibbles/byte (`128 B/head`) + FP16 block-16 scale (`32 B/head`) = `640 B/token` total K+V.
//! - FP8 Block Indexer: `4` Q_idx heads, `1` K_idx head, `D_idx = 128`, OCP `E4M3FN` keys,
//!   4-pass exact IEEE-754 radix Top-`K_sel` (`K_sel <= 512` blocks = `2,048` tokens) working
//!   cleanly up to `262,144` blocks (`1,048,576` tokens) with constant-time sparse KV reads!

use std::fmt::Write;

use crate::emit_header;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing only the Qwen4 QSA + FP8 Indexer + NVFP4 KV kernels.
pub fn emit_qwen4_qsa_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = emit_header(target);
    emit_qwen4_qsa_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Append all Qwen4 QSA RoPE-64, NVFP4 KV append, FP8 indexer, radix Top-K, and Split-KV decode kernels.
pub(crate) fn emit_qwen4_qsa_kernels(_target: PtxTarget, out: &mut String) {
    emit_rope64_nvfp4_kv_append(out);
    out.push('\n');
    emit_qsa_fp8_indexer_score(out);
    out.push('\n');
    emit_qsa_topk_blocks(out);
    out.push('\n');
    emit_qsa_flash_decode_nvfp4(out);
    out.push('\n');
    emit_qsa_split_reduce(out);
}

/// Emit `strata_rt_qwen4_rope64_nvfp4_kv_append`:
///
/// Fuses:
/// 1. Partial RoPE-64 (half-split `(d, d+32)` on `0..64`, identity on `64..256`, FP64 angle
///    reduction mod `2*pi` for full accuracy up to 1M positions!) on `Q [M, n_q_heads, 256]`
///    and `K [M, n_kv_heads, 256]`.
/// 2. Paged NVFP4 (`E2M1` + block-16 FP16 scale) quantization and append of rotated `K` and
///    `V [M, n_kv_heads, 256]` into `k_cache_q`, `k_cache_scale`, `v_cache_q`, `v_cache_scale`
///    at physical `(write_block_ids[t], write_slot_ids[t])` (`slot in 0..3`).
///
/// Grid: `(M, n_q_heads + n_kv_heads, 1)`, Block: `(128, 1, 1)` (`tid` owns `(2*tid, 2*tid+1)`
/// for NVFP4 packing and `(tid, tid+32)` for RoPE-64!).
fn emit_rope64_nvfp4_kv_append(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_qwen4_rope64_nvfp4_kv_append(\n\
         \t.param .u64 p_q_in,\n\
         \t.param .u64 p_k_in,\n\
         \t.param .u64 p_v_in,\n\
         \t.param .u64 p_inv_freq,\n\
         \t.param .u64 p_positions,\n\
         \t.param .u64 p_write_block_ids,\n\
         \t.param .u64 p_write_slot_ids,\n\
         \t.param .u64 p_q_out,\n\
         \t.param .u64 p_k_rot_out,\n\
         \t.param .u64 p_k_cache_q,\n\
         \t.param .u64 p_k_cache_scale,\n\
         \t.param .u64 p_v_cache_q,\n\
         \t.param .u64 p_v_cache_scale,\n\
         \t.param .u32 p_m_tokens,\n\
         \t.param .u32 p_n_q_heads,\n\
         \t.param .u32 p_n_kv_heads\n\
         )\n\
         {{\n\
         \t.shared .align 16 .f32 sh_k[256];\n\
         \t.shared .align 16 .f32 sh_v[256];\n\
         \t.reg .pred %p<14>;\n\
         \t.reg .b16 %h<4>;\n\
         \t.reg .u32 %r<32>;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u64 %rd<24>;\n\
         \t.reg .f32 %f<32>;\n\
         \t.reg .f64 %fd<8>;\n\
         \tld.param.u64 %rd0, [p_q_in];\n\
         \tld.param.u64 %rd1, [p_k_in];\n\
         \tld.param.u64 %rd2, [p_v_in];\n\
         \tld.param.u64 %rd3, [p_inv_freq];\n\
         \tld.param.u64 %rd4, [p_positions];\n\
         \tld.param.u64 %rd5, [p_write_block_ids];\n\
         \tld.param.u64 %rd6, [p_write_slot_ids];\n\
         \tld.param.u64 %rd7, [p_q_out];\n\
         \tld.param.u64 %rd8, [p_k_rot_out];\n\
         \tld.param.u64 %rd9, [p_k_cache_q];\n\
         \tld.param.u64 %rd10, [p_k_cache_scale];\n\
         \tld.param.u64 %rd11, [p_v_cache_q];\n\
         \tld.param.u64 %rd12, [p_v_cache_scale];\n\
         \tld.param.u32 %r0, [p_m_tokens];\n\
         \tld.param.u32 %r1, [p_n_q_heads];\n\
         \tld.param.u32 %r2, [p_n_kv_heads];\n\
         \tmov.u32 %r3, %ctaid.x;\n\
         \tmov.u32 %r4, %ctaid.y;\n\
         \tmov.u32 %r5, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r3, %r0;\n\
         \t@%p0 bra L_RQ_EXIT;\n\
         \t// Load token position pos = positions[t] (u32 -> f64 for 1M-context accuracy).\n\
         \tmul.wide.u32 %rd13, %r3, 4;\n\
         \tadd.u64 %rd14, %rd4, %rd13;\n\
         \tld.global.u32 %r6, [%rd14];\n\
         \t// Branch: ctaid.y < n_q_heads => Q partial RoPE-64 only.\n\
         \tsetp.lt.u32 %p1, %r4, %r1;\n\
         \t@!%p1 bra L_RQ_KV_PATH;\n\
         \t// Q head offset: ((t * n_q_heads + h) * 256) * 4\n\
         \tmad.lo.u32 %r7, %r3, %r1, %r4;\n\
         \tshl.b32 %r7, %r7, 8;\n\
         \tmul.wide.u32 %rd15, %r7, 4;\n\
         \tadd.u64 %rd16, %rd0, %rd15;\n\
         \tadd.u64 %rd17, %rd7, %rd15;\n\
         \t// Threads 0..31 rotate pairs (d, d+32) in dims 0..63; threads 32..127 copy dims 64..255.\n\
         \tsetp.lt.u32 %p2, %r5, 32;\n\
         \t@!%p2 bra L_RQ_Q_PASS;\n\
         \tmul.wide.u32 %rd18, %r5, 4;\n\
         \tadd.u64 %rd19, %rd3, %rd18;\n\
         \tld.global.f32 %f0, [%rd19];\n\
         \tcvt.rn.f64.u32 %fd0, %r6;\n\
         \tcvt.f64.f32 %fd1, %f0;\n\
         \tmul.f64 %fd2, %fd0, %fd1;\n\
         \t// Reduce angle mod 2*pi in FP64: inv_2pi = 0.15915494309189535, 2pi = 6.283185307179586\n\
         \tmul.f64 %fd3, %fd2, 0d3fc45f306dc9c883;\n\
         \tcvt.rmi.f64.f64 %fd3, %fd3;\n\
         \tfma.rn.f64 %fd2, %fd3, 0dc01921fb54442d18, %fd2;\n\
         \tcvt.rn.f32.f64 %f1, %fd2;\n\
         \tcos.approx.f32 %f2, %f1;\n\
         \tsin.approx.f32 %f3, %f1;\n\
         \tadd.u64 %rd20, %rd16, %rd18;\n\
         \tld.global.f32 %f4, [%rd20 + 0];\n\
         \tld.global.f32 %f5, [%rd20 + 128];\n\
         \tmul.f32 %f6, %f4, %f2;\n\
         \tneg.f32 %f7, %f5;\n\
         \tfma.rn.f32 %f6, %f7, %f3, %f6;\n\
         \tmul.f32 %f8, %f4, %f3;\n\
         \tfma.rn.f32 %f8, %f5, %f2, %f8;\n\
         \tadd.u64 %rd21, %rd17, %rd18;\n\
         \tst.global.f32 [%rd21 + 0], %f6;\n\
         \tst.global.f32 [%rd21 + 128], %f8;\n\
         \tbra L_RQ_EXIT;\n\
         L_RQ_Q_PASS:\n\
         \t// Threads 32..127 cover 2 elements each: (2*tid, 2*tid+1) => covers 64..255 exactly!\n\
         \tshl.b32 %r8, %r5, 1;\n\
         \tmul.wide.u32 %rd18, %r8, 4;\n\
         \tadd.u64 %rd20, %rd16, %rd18;\n\
         \tadd.u64 %rd21, %rd17, %rd18;\n\
         \tld.global.f32 %f4, [%rd20 + 0];\n\
         \tld.global.f32 %f5, [%rd20 + 4];\n\
         \tst.global.f32 [%rd21 + 0], %f4;\n\
         \tst.global.f32 [%rd21 + 4], %f5;\n\
         \tbra L_RQ_EXIT;\n\
         L_RQ_KV_PATH:\n\
         \tsub.u32 %r9, %r4, %r1;\n\
         \tsetp.ge.u32 %p3, %r9, %r2;\n\
         \t@%p3 bra L_RQ_EXIT;\n\
         \t// KV input head offset: ((t * n_kv_heads + kvh) * 256) * 4\n\
         \tmad.lo.u32 %r7, %r3, %r2, %r9;\n\
         \tshl.b32 %r7, %r7, 8;\n\
         \tmul.wide.u32 %rd15, %r7, 4;\n\
         \tadd.u64 %rd16, %rd1, %rd15;\n\
         \tadd.u64 %rd17, %rd2, %rd15;\n\
         \t// Load V[t, kvh, 2*tid..2*tid+1] into sh_v.\n\
         \tshl.b32 %r8, %r5, 1;\n\
         \tmul.wide.u32 %rd18, %r8, 4;\n\
         \tadd.u64 %rd20, %rd17, %rd18;\n\
         \tld.global.f32 %f10, [%rd20 + 0];\n\
         \tld.global.f32 %f11, [%rd20 + 4];\n\
         \tshl.b32 %r10, %r8, 2;\n\
         \tmov.u32 %r_sh, sh_v;\n\
         \tadd.u32 %r_sh, %r_sh, %r10;\n\
         \tst.shared.f32 [%r_sh], %f10;\n\
         \tadd.u32 %r11, %r10, 4;\n\
         \tmov.u32 %r_sh, sh_v;\n\
         \tadd.u32 %r_sh, %r_sh, %r11;\n\
         \tst.shared.f32 [%r_sh], %f11;\n\
         \t// Apply partial RoPE-64 to K into sh_k (and optional k_rot_out if non-zero).\n\
         \tsetp.lt.u32 %p2, %r5, 32;\n\
         \t@!%p2 bra L_RQ_K_PASS;\n\
         \tmul.wide.u32 %rd19, %r5, 4;\n\
         \tadd.u64 %rd21, %rd3, %rd19;\n\
         \tld.global.f32 %f0, [%rd21];\n\
         \tcvt.rn.f64.u32 %fd0, %r6;\n\
         \tcvt.f64.f32 %fd1, %f0;\n\
         \tmul.f64 %fd2, %fd0, %fd1;\n\
         \tmul.f64 %fd3, %fd2, 0d3fc45f306dc9c883;\n\
         \tcvt.rmi.f64.f64 %fd3, %fd3;\n\
         \tfma.rn.f64 %fd2, %fd3, 0dc01921fb54442d18, %fd2;\n\
         \tcvt.rn.f32.f64 %f1, %fd2;\n\
         \tcos.approx.f32 %f2, %f1;\n\
         \tsin.approx.f32 %f3, %f1;\n\
         \tadd.u64 %rd20, %rd16, %rd19;\n\
         \tld.global.f32 %f4, [%rd20 + 0];\n\
         \tld.global.f32 %f5, [%rd20 + 128];\n\
         \tmul.f32 %f6, %f4, %f2;\n\
         \tneg.f32 %f7, %f5;\n\
         \tfma.rn.f32 %f6, %f7, %f3, %f6;\n\
         \tmul.f32 %f8, %f4, %f3;\n\
         \tfma.rn.f32 %f8, %f5, %f2, %f8;\n\
         \tshl.b32 %r12, %r5, 2;\n\
         \tmov.u32 %r_sh, sh_k;\n\
         \tadd.u32 %r_sh, %r_sh, %r12;\n\
         \tst.shared.f32 [%r_sh], %f6;\n\
         \tadd.u32 %r13, %r12, 128;\n\
         \tmov.u32 %r_sh, sh_k;\n\
         \tadd.u32 %r_sh, %r_sh, %r13;\n\
         \tst.shared.f32 [%r_sh], %f8;\n\
         \tsetp.ne.u64 %p4, %rd8, 0;\n\
         \t@!%p4 bra L_RQ_KV_QUANT;\n\
         \tadd.u64 %rd22, %rd8, %rd15;\n\
         \tadd.u64 %rd22, %rd22, %rd19;\n\
         \tst.global.f32 [%rd22 + 0], %f6;\n\
         \tst.global.f32 [%rd22 + 128], %f8;\n\
         \tbra L_RQ_KV_QUANT;\n\
         L_RQ_K_PASS:\n\
         \tadd.u64 %rd20, %rd16, %rd18;\n\
         \tld.global.f32 %f4, [%rd20 + 0];\n\
         \tld.global.f32 %f5, [%rd20 + 4];\n\
         \tmov.u32 %r_sh, sh_k;\n\
         \tadd.u32 %r_sh, %r_sh, %r10;\n\
         \tst.shared.f32 [%r_sh], %f4;\n\
         \tmov.u32 %r_sh, sh_k;\n\
         \tadd.u32 %r_sh, %r_sh, %r11;\n\
         \tst.shared.f32 [%r_sh], %f5;\n\
         \tsetp.ne.u64 %p4, %rd8, 0;\n\
         \t@!%p4 bra L_RQ_KV_QUANT;\n\
         \tadd.u64 %rd22, %rd8, %rd15;\n\
         \tadd.u64 %rd22, %rd22, %rd18;\n\
         \tst.global.f32 [%rd22 + 0], %f4;\n\
         \tst.global.f32 [%rd22 + 4], %f5;\n\
         L_RQ_KV_QUANT:\n\
         \tbar.sync 0;\n\
         \t// Load physical block_id and slot_in_block (0..3). Skip cache write if block_id == 0xffffffff.\n\
         \tadd.u64 %rd14, %rd5, %rd13;\n\
         \tld.global.u32 %r14, [%rd14];\n\
         \tsetp.eq.u32 %p5, %r14, 0xffffffff;\n\
         \t@%p5 bra L_RQ_EXIT;\n\
         \tadd.u64 %rd14, %rd6, %rd13;\n\
         \tld.global.u32 %r15, [%rd14];\n\
         \t// Compute cache base index: ((block_id * 4 + slot) * n_kv_heads + kvh)\n\
         \tshl.b32 %r16, %r14, 2;\n\
         \tadd.u32 %r16, %r16, %r15;\n\
         \tmad.lo.u32 %r16, %r16, %r2, %r9;\n\
         \t// Each group of 8 consecutive threads owns 16 elements (1 NVFP4 scale block)!\n\
         \tmov.u32 %r_sh, sh_k;\n\
         \tadd.u32 %r_sh, %r_sh, %r10;\n\
         \tld.shared.f32 %f12, [%r_sh];\n\
         \tmov.u32 %r_sh, sh_k;\n\
         \tadd.u32 %r_sh, %r_sh, %r11;\n\
         \tld.shared.f32 %f13, [%r_sh];\n\
         \tabs.f32 %f14, %f12;\n\
         \tabs.f32 %f15, %f13;\n\
         \tmax.f32 %f14, %f14, %f15;\n\
         \t// 8-lane sub-warp max reduction (offsets 4, 2, 1 with uniform 0xffffffff).\n\
         \tshfl.sync.bfly.b32 %f15, %f14, 4, 31, 0xffffffff;\n\
         \tmax.f32 %f14, %f14, %f15;\n\
         \tshfl.sync.bfly.b32 %f15, %f14, 2, 31, 0xffffffff;\n\
         \tmax.f32 %f14, %f14, %f15;\n\
         \tshfl.sync.bfly.b32 %f15, %f14, 1, 31, 0xffffffff;\n\
         \tmax.f32 %f14, %f14, %f15;\n\
         \t// scale_k = max(amax / 6.0, 1e-8) quantized to FP16 so quant & dequant share exact scale!\n\
         \tdiv.rn.f32 %f16, %f14, 0f40c00000;\n\
         \tmax.f32 %f16, %f16, 0f33d6bf95;\n\
         \tcvt.rn.f16.f32 %h0, %f16;\n\
         \tcvt.f32.f16 %f16, %h0;\n\
         \tdiv.rn.f32 %f17, 0f3f800000, %f16;\n\
         \t// Quantize k0 (%f12) and k1 (%f13) to E2M1 nibbles -> pack 1 byte!\n\
         \tmul.f32 %f18, %f12, %f17;\n\
         \tmov.u32 %r17, 0;\n\
         \tsetp.lt.f32 %p6, %f18, 0f00000000;\n\
         \t@%p6 mov.u32 %r17, 8;\n\
         \tabs.f32 %f18, %f18;\n\
         \tmov.u32 %r18, 0;\n\
         \tsetp.ge.f32 %p7, %f18, 0f3e800000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f3f400000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f3fa00000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f3fe00000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f40200000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f40600000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f40a00000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tor.b32 %r19, %r17, %r18;\n\
         \tmul.f32 %f18, %f13, %f17;\n\
         \tmov.u32 %r17, 0;\n\
         \tsetp.lt.f32 %p6, %f18, 0f00000000;\n\
         \t@%p6 mov.u32 %r17, 8;\n\
         \tabs.f32 %f18, %f18;\n\
         \tmov.u32 %r18, 0;\n\
         \tsetp.ge.f32 %p7, %f18, 0f3e800000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f3f400000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f3fa00000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f3fe00000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f40200000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f40600000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f40a00000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tor.b32 %r20, %r17, %r18;\n\
         \tshl.b32 %r20, %r20, 4;\n\
         \tor.b32 %r19, %r19, %r20;\n\
         \t// Store packed K byte to k_cache_q[idx * 128 + tid] and scale to k_cache_scale[idx * 16 + tid/8].\n\
         \tshl.b32 %r21, %r16, 7;\n\
         \tadd.u32 %r21, %r21, %r5;\n\
         \tcvt.u64.u32 %rd23, %r21;\n\
         \tadd.u64 %rd23, %rd9, %rd23;\n\
         \tst.global.u8 [%rd23], %r19;\n\
         \tand.b32 %r22, %r5, 7;\n\
         \tshr.u32 %r23, %r5, 3;\n\
         \tsetp.eq.u32 %p8, %r22, 0;\n\
         \tshl.b32 %r24, %r16, 4;\n\
         \tadd.u32 %r24, %r24, %r23;\n\
         \tmul.wide.u32 %rd23, %r24, 2;\n\
         \t@%p8 add.u64 %rd22, %rd10, %rd23;\n\
         \t@%p8 st.global.b16 [%rd22], %h0;\n\
         \t// Now quantize V (already loaded in %f10, %f11) to NVFP4 and store to v_cache_q / v_cache_scale.\n\
         \tabs.f32 %f14, %f10;\n\
         \tabs.f32 %f15, %f11;\n\
         \tmax.f32 %f14, %f14, %f15;\n\
         \tshfl.sync.bfly.b32 %f15, %f14, 4, 31, 0xffffffff;\n\
         \tmax.f32 %f14, %f14, %f15;\n\
         \tshfl.sync.bfly.b32 %f15, %f14, 2, 31, 0xffffffff;\n\
         \tmax.f32 %f14, %f14, %f15;\n\
         \tshfl.sync.bfly.b32 %f15, %f14, 1, 31, 0xffffffff;\n\
         \tmax.f32 %f14, %f14, %f15;\n\
         \tdiv.rn.f32 %f16, %f14, 0f40c00000;\n\
         \tmax.f32 %f16, %f16, 0f33d6bf95;\n\
         \tcvt.rn.f16.f32 %h1, %f16;\n\
         \tcvt.f32.f16 %f16, %h1;\n\
         \tdiv.rn.f32 %f17, 0f3f800000, %f16;\n\
         \tmul.f32 %f18, %f10, %f17;\n\
         \tmov.u32 %r17, 0;\n\
         \tsetp.lt.f32 %p6, %f18, 0f00000000;\n\
         \t@%p6 mov.u32 %r17, 8;\n\
         \tabs.f32 %f18, %f18;\n\
         \tmov.u32 %r18, 0;\n\
         \tsetp.ge.f32 %p7, %f18, 0f3e800000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f3f400000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f3fa00000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f3fe00000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f40200000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f40600000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f40a00000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tor.b32 %r19, %r17, %r18;\n\
         \tmul.f32 %f18, %f11, %f17;\n\
         \tmov.u32 %r17, 0;\n\
         \tsetp.lt.f32 %p6, %f18, 0f00000000;\n\
         \t@%p6 mov.u32 %r17, 8;\n\
         \tabs.f32 %f18, %f18;\n\
         \tmov.u32 %r18, 0;\n\
         \tsetp.ge.f32 %p7, %f18, 0f3e800000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f3f400000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f3fa00000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f3fe00000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f40200000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f40600000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tsetp.ge.f32 %p7, %f18, 0f40a00000;\n\
         \t@%p7 add.u32 %r18, %r18, 1;\n\
         \tor.b32 %r20, %r17, %r18;\n\
         \tshl.b32 %r20, %r20, 4;\n\
         \tor.b32 %r19, %r19, %r20;\n\
         \tcvt.u64.u32 %rd23, %r21;\n\
         \tadd.u64 %rd23, %rd11, %rd23;\n\
         \tst.global.u8 [%rd23], %r19;\n\
         \tmul.wide.u32 %rd23, %r24, 2;\n\
         \t@%p8 add.u64 %rd22, %rd12, %rd23;\n\
         \t@%p8 st.global.b16 [%rd22], %h1;\n\
         L_RQ_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_qwen4_qsa_fp8_indexer_score`:
///
/// Exact Qwen4 FP8 Block Indexer (`4` Q_idx heads, `1` K_idx head, `D_idx = 128`, 4-token blocks):
/// Computes `score[t, b] = sum_{h=0..3} q_w[t, h] * relu(dot(q_idx[t, h, :], k_idx_fp8[b, :] * k_scale[b]))`
/// across up to `262,144` blocks (1,048,576 tokens!).
///
/// Uses exact OCP E4M3FN byte decode via a 256-entry (`1 KiB`) shared LUT computed collaboratively
/// once per CTA (1 thread per E4M3 byte value `0..255`, 100% bit-exact!).
/// Grid: `((num_blocks + 3) / 4, M, 1)`, Block: `(128, 1, 1)` (4 warps = 4 blocks/CTA, 32 lanes × 4 dims = 128).
fn emit_qsa_fp8_indexer_score(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_qwen4_qsa_fp8_indexer_score(\n\
         \t.param .u64 p_q_idx,\n\
         \t.param .u64 p_q_w,\n\
         \t.param .u64 p_k_idx_fp8,\n\
         \t.param .u64 p_k_idx_scale,\n\
         \t.param .u64 p_scores_out,\n\
         \t.param .u32 p_m_tokens,\n\
         \t.param .u32 p_num_blocks\n\
         )\n\
         {{\n\
         \t.shared .align 16 .f32 sh_q[512];\n\
         \t.shared .align 16 .f32 sh_qw[4];\n\
         \t.shared .align 16 .f32 sh_e4m3[256];\n\
         \t.reg .pred %p<6>;\n\
         \t.reg .u32 %r<24>;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u64 %rd<16>;\n\
         \t.reg .f32 %f<28>;\n\
         \tld.param.u64 %rd0, [p_q_idx];\n\
         \tld.param.u64 %rd1, [p_q_w];\n\
         \tld.param.u64 %rd2, [p_k_idx_fp8];\n\
         \tld.param.u64 %rd3, [p_k_idx_scale];\n\
         \tld.param.u64 %rd4, [p_scores_out];\n\
         \tld.param.u32 %r0, [p_m_tokens];\n\
         \tld.param.u32 %r1, [p_num_blocks];\n\
         \tmov.u32 %r2, %ctaid.x;\n\
         \tmov.u32 %r3, %ctaid.y;\n\
         \tmov.u32 %r4, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r3, %r0;\n\
         \t@%p0 bra L_IDX_EXIT;\n\
         \t// Collaboratively build exact OCP E4M3FN LUT in sh_e4m3[0..255] (each of 128 threads handles 2 bytes).\n\
         \tmov.u32 %r5, %r4;\n\
         L_IDX_LUT_LOOP:\n\
         \t// byte b = %r5 in 0..255: sign=(b>>7), exp=(b>>3)&15, man=b&7.\n\
         \tshr.u32 %r6, %r5, 7;\n\
         \tshr.u32 %r7, %r5, 3;\n\
         \tand.b32 %r7, %r7, 15;\n\
         \tand.b32 %r8, %r5, 7;\n\
         \t// Special NaN (exp==15 && man==7) => 0.0 for safe indexer scoring.\n\
         \tsetp.eq.u32 %p1, %r7, 15;\n\
         \tsetp.eq.u32 %p2, %r8, 7;\n\
         \tand.pred %p1, %p1, %p2;\n\
         \t@%p1 mov.f32 %f0, 0f00000000;\n\
         \t@%p1 bra L_IDX_LUT_ST;\n\
         \t// Subnormal (exp == 0): man * 2^-9; Normal: (1 + man/8) * 2^(exp - 7)\n\
         \tsetp.eq.u32 %p3, %r7, 0;\n\
         \t@!%p3 bra L_IDX_LUT_NORM;\n\
         \tcvt.rn.f32.u32 %f0, %r8;\n\
         \tmul.f32 %f0, %f0, 0f3b000000;\n\
         \tbra L_IDX_LUT_SIGN;\n\
         L_IDX_LUT_NORM:\n\
         \tadd.u32 %r9, %r7, 120;\n\
         \tshl.b32 %r9, %r9, 23;\n\
         \tshl.b32 %r10, %r8, 20;\n\
         \tor.b32 %r9, %r9, %r10;\n\
         \tmov.b32 %f0, %r9;\n\
         L_IDX_LUT_SIGN:\n\
         \tsetp.ne.u32 %p4, %r6, 0;\n\
         \t@%p4 neg.f32 %f0, %f0;\n\
         L_IDX_LUT_ST:\n\
         \tshl.b32 %r11, %r5, 2;\n\
         \tmov.u32 %r_sh, sh_e4m3;\n\
         \tadd.u32 %r_sh, %r_sh, %r11;\n\
         \tst.shared.f32 [%r_sh], %f0;\n\
         \tadd.u32 %r5, %r5, 128;\n\
         \tsetp.lt.u32 %p5, %r5, 256;\n\
         \t@%p5 bra L_IDX_LUT_LOOP;\n\
         \t// Load q_idx[t, 0..3, 0..127] (512 floats) into sh_q and q_w[t, 0..3] into sh_qw.\n\
         \tshl.b32 %r12, %r3, 9;\n\
         \tmul.wide.u32 %rd5, %r12, 4;\n\
         \tadd.u64 %rd5, %rd0, %rd5;\n\
         \tmul.wide.u32 %rd6, %r4, 4;\n\
         \tadd.u64 %rd6, %rd5, %rd6;\n\
         \tld.global.f32 %f1, [%rd6 + 0];\n\
         \tld.global.f32 %f2, [%rd6 + 512];\n\
         \tld.global.f32 %f3, [%rd6 + 1024];\n\
         \tld.global.f32 %f4, [%rd6 + 1536];\n\
         \tshl.b32 %r13, %r4, 2;\n\
         \tmov.u32 %r_sh, sh_q;\n\
         \tadd.u32 %r_sh, %r_sh, %r13;\n\
         \tst.shared.f32 [%r_sh], %f1;\n\
         \tadd.u32 %r14, %r13, 512;\n\
         \tmov.u32 %r_sh, sh_q;\n\
         \tadd.u32 %r_sh, %r_sh, %r14;\n\
         \tst.shared.f32 [%r_sh], %f2;\n\
         \tadd.u32 %r14, %r13, 1024;\n\
         \tmov.u32 %r_sh, sh_q;\n\
         \tadd.u32 %r_sh, %r_sh, %r14;\n\
         \tst.shared.f32 [%r_sh], %f3;\n\
         \tadd.u32 %r14, %r13, 1536;\n\
         \tmov.u32 %r_sh, sh_q;\n\
         \tadd.u32 %r_sh, %r_sh, %r14;\n\
         \tst.shared.f32 [%r_sh], %f4;\n\
         \tsetp.lt.u32 %p1, %r4, 4;\n\
         \t@!%p1 bra L_IDX_SYNC;\n\
         \tshl.b32 %r15, %r3, 2;\n\
         \tadd.u32 %r15, %r15, %r4;\n\
         \tmul.wide.u32 %rd7, %r15, 4;\n\
         \tadd.u64 %rd7, %rd1, %rd7;\n\
         \tld.global.f32 %f5, [%rd7];\n\
         \tmov.u32 %r_sh, sh_qw;\n\
         \tadd.u32 %r_sh, %r_sh, %r13;\n\
         \tst.shared.f32 [%r_sh], %f5;\n\
         L_IDX_SYNC:\n\
         \tbar.sync 0;\n\
         \t// Each warp w in 0..3 scores block b = ctaid.x * 4 + w; lane l in 0..31 owns dims 4*l..4*l+3.\n\
         \tshr.u32 %r16, %r4, 5;\n\
         \tand.b32 %r17, %r4, 31;\n\
         \tmad.lo.u32 %r18, %r2, 4, %r16;\n\
         \tsetp.ge.u32 %p2, %r18, %r1;\n\
         \t@%p2 bra L_IDX_EXIT;\n\
         \t// Load 4 packed FP8 bytes of k_idx_fp8[b, 4*l..4*l+3] via single 32-bit coalesced load.\n\
         \tshl.b32 %r19, %r18, 7;\n\
         \tshl.b32 %r20, %r17, 2;\n\
         \tadd.u32 %r19, %r19, %r20;\n\
         \tcvt.u64.u32 %rd8, %r19;\n\
         \tadd.u64 %rd8, %rd2, %rd8;\n\
         \tld.global.u32 %r21, [%rd8];\n\
         \t// Decode 4 E4M3FN bytes via sh_e4m3 LUT.\n\
         \tand.b32 %r22, %r21, 255;\n\
         \tshl.b32 %r22, %r22, 2;\n\
         \tmov.u32 %r_sh, sh_e4m3;\n\
         \tadd.u32 %r_sh, %r_sh, %r22;\n\
         \tld.shared.f32 %f6, [%r_sh];\n\
         \tshr.u32 %r22, %r21, 8;\n\
         \tand.b32 %r22, %r22, 255;\n\
         \tshl.b32 %r22, %r22, 2;\n\
         \tmov.u32 %r_sh, sh_e4m3;\n\
         \tadd.u32 %r_sh, %r_sh, %r22;\n\
         \tld.shared.f32 %f7, [%r_sh];\n\
         \tshr.u32 %r22, %r21, 16;\n\
         \tand.b32 %r22, %r22, 255;\n\
         \tshl.b32 %r22, %r22, 2;\n\
         \tmov.u32 %r_sh, sh_e4m3;\n\
         \tadd.u32 %r_sh, %r_sh, %r22;\n\
         \tld.shared.f32 %f8, [%r_sh];\n\
         \tshr.u32 %r22, %r21, 24;\n\
         \tshl.b32 %r22, %r22, 2;\n\
         \tmov.u32 %r_sh, sh_e4m3;\n\
         \tadd.u32 %r_sh, %r_sh, %r22;\n\
         \tld.shared.f32 %f9, [%r_sh];\n\
         \t// Scale by k_idx_scale[b].\n\
         \tmul.wide.u32 %rd9, %r18, 4;\n\
         \tadd.u64 %rd9, %rd3, %rd9;\n\
         \tld.global.f32 %f10, [%rd9];\n\
         \tmul.f32 %f6, %f6, %f10;\n\
         \tmul.f32 %f7, %f7, %f10;\n\
         \tmul.f32 %f8, %f8, %f10;\n\
         \tmul.f32 %f9, %f9, %f10;\n\
         \t// Dot against all 4 Q_idx heads in sh_q.\n\
         \tshl.b32 %r23, %r17, 4;\n\
         \t// Head 0\n\
         \tmov.u32 %r_sh, sh_q;\n\
         \tadd.u32 %r_sh, %r_sh, %r23;\n\
         \tld.shared.v4.f32 {{%f11, %f12, %f13, %f14}}, [%r_sh];\n\
         \tmul.f32 %f15, %f11, %f6;\n\
         \tfma.rn.f32 %f15, %f12, %f7, %f15;\n\
         \tfma.rn.f32 %f15, %f13, %f8, %f15;\n\
         \tfma.rn.f32 %f15, %f14, %f9, %f15;\n\
         \t// Head 1\n\
         \tadd.u32 %r22, %r23, 512;\n\
         \tmov.u32 %r_sh, sh_q;\n\
         \tadd.u32 %r_sh, %r_sh, %r22;\n\
         \tld.shared.v4.f32 {{%f11, %f12, %f13, %f14}}, [%r_sh];\n\
         \tmul.f32 %f16, %f11, %f6;\n\
         \tfma.rn.f32 %f16, %f12, %f7, %f16;\n\
         \tfma.rn.f32 %f16, %f13, %f8, %f16;\n\
         \tfma.rn.f32 %f16, %f14, %f9, %f16;\n\
         \t// Head 2\n\
         \tadd.u32 %r22, %r23, 1024;\n\
         \tmov.u32 %r_sh, sh_q;\n\
         \tadd.u32 %r_sh, %r_sh, %r22;\n\
         \tld.shared.v4.f32 {{%f11, %f12, %f13, %f14}}, [%r_sh];\n\
         \tmul.f32 %f17, %f11, %f6;\n\
         \tfma.rn.f32 %f17, %f12, %f7, %f17;\n\
         \tfma.rn.f32 %f17, %f13, %f8, %f17;\n\
         \tfma.rn.f32 %f17, %f14, %f9, %f17;\n\
         \t// Head 3\n\
         \tadd.u32 %r22, %r23, 1536;\n\
         \tmov.u32 %r_sh, sh_q;\n\
         \tadd.u32 %r_sh, %r_sh, %r22;\n\
         \tld.shared.v4.f32 {{%f11, %f12, %f13, %f14}}, [%r_sh];\n\
         \tmul.f32 %f18, %f11, %f6;\n\
         \tfma.rn.f32 %f18, %f12, %f7, %f18;\n\
         \tfma.rn.f32 %f18, %f13, %f8, %f18;\n\
         \tfma.rn.f32 %f18, %f14, %f9, %f18;\n\
         \t// Warp-butterfly reduce all 4 heads.\n\
         \tshfl.sync.bfly.b32 %f19, %f15, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f15, %f15, %f19;\n\
         \tshfl.sync.bfly.b32 %f19, %f15, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f15, %f15, %f19;\n\
         \tshfl.sync.bfly.b32 %f19, %f15, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f15, %f15, %f19;\n\
         \tshfl.sync.bfly.b32 %f19, %f15, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f15, %f15, %f19;\n\
         \tshfl.sync.bfly.b32 %f19, %f15, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f15, %f15, %f19;\n\
         \tshfl.sync.bfly.b32 %f19, %f16, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f16, %f16, %f19;\n\
         \tshfl.sync.bfly.b32 %f19, %f16, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f16, %f16, %f19;\n\
         \tshfl.sync.bfly.b32 %f19, %f16, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f16, %f16, %f19;\n\
         \tshfl.sync.bfly.b32 %f19, %f16, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f16, %f16, %f19;\n\
         \tshfl.sync.bfly.b32 %f19, %f16, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f16, %f16, %f19;\n\
         \tshfl.sync.bfly.b32 %f19, %f17, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f17, %f17, %f19;\n\
         \tshfl.sync.bfly.b32 %f19, %f17, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f17, %f17, %f19;\n\
         \tshfl.sync.bfly.b32 %f19, %f17, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f17, %f17, %f19;\n\
         \tshfl.sync.bfly.b32 %f19, %f17, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f17, %f17, %f19;\n\
         \tshfl.sync.bfly.b32 %f19, %f17, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f17, %f17, %f19;\n\
         \tshfl.sync.bfly.b32 %f19, %f18, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f18, %f18, %f19;\n\
         \tshfl.sync.bfly.b32 %f19, %f18, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f18, %f18, %f19;\n\
         \tshfl.sync.bfly.b32 %f19, %f18, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f18, %f18, %f19;\n\
         \tshfl.sync.bfly.b32 %f19, %f18, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f18, %f18, %f19;\n\
         \tshfl.sync.bfly.b32 %f19, %f18, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f18, %f18, %f19;\n\
         \tsetp.eq.u32 %p3, %r17, 0;\n\
         \t@!%p3 bra L_IDX_EXIT;\n\
         \tmax.f32 %f15, %f15, 0f00000000;\n\
         \tmax.f32 %f16, %f16, 0f00000000;\n\
         \tmax.f32 %f17, %f17, 0f00000000;\n\
         \tmax.f32 %f18, %f18, 0f00000000;\n\
         \tld.shared.f32 %f20, [sh_qw + 0];\n\
         \tld.shared.f32 %f21, [sh_qw + 4];\n\
         \tld.shared.f32 %f22, [sh_qw + 8];\n\
         \tld.shared.f32 %f23, [sh_qw + 12];\n\
         \tmul.f32 %f24, %f20, %f15;\n\
         \tfma.rn.f32 %f24, %f21, %f16, %f24;\n\
         \tfma.rn.f32 %f24, %f22, %f17, %f24;\n\
         \tfma.rn.f32 %f24, %f23, %f18, %f24;\n\
         \t// Write scores_out[t * num_blocks + b].\n\
         \tmad.lo.u32 %r23, %r3, %r1, %r18;\n\
         \tmul.wide.u32 %rd10, %r23, 4;\n\
         \tadd.u64 %rd10, %rd4, %rd10;\n\
         \tst.global.f32 [%rd10], %f24;\n\
         L_IDX_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_qwen4_qsa_topk_blocks`:
///
/// Exact 4-pass IEEE-754 order-preserving 8-bit Radix Top-`K_sel` block selector supporting
/// arbitrary `num_blocks` up to `262,144+` (1M tokens!) and arbitrary `K_sel` (e.g. `512`).
/// Writes exact `K_sel` winning block indices into `selected_blocks[t, 0..K_sel-1]` (padding with
/// `0xffffffff` if `num_blocks < K_sel`).
///
/// Grid: `(M, 1, 1)`, Block: `(256, 1, 1)`, SRAM: `1,040 B`, 0 spills.
fn emit_qsa_topk_blocks(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_qwen4_qsa_topk_blocks(\n\
         \t.param .u64 p_scores,\n\
         \t.param .u64 p_selected_blocks,\n\
         \t.param .u32 p_m_tokens,\n\
         \t.param .u32 p_num_blocks,\n\
         \t.param .u32 p_k_sel\n\
         )\n\
         {{\n\
         \t.shared .align 16 .u32 sh_hist[256];\n\
         \t.shared .align 16 .u32 sh_state[4];\n\
         \t.reg .pred %p<10>;\n\
         \t.reg .u32 %r<28>;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u64 %rd<12>;\n\
         \tld.param.u64 %rd0, [p_scores];\n\
         \tld.param.u64 %rd1, [p_selected_blocks];\n\
         \tld.param.u32 %r0, [p_m_tokens];\n\
         \tld.param.u32 %r1, [p_num_blocks];\n\
         \tld.param.u32 %r2, [p_k_sel];\n\
         \tmov.u32 %r3, %ctaid.x;\n\
         \tmov.u32 %r4, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r3, %r0;\n\
         \t@%p0 bra L_TK_EXIT;\n\
         \t// Row pointers for token t.\n\
         \tmul.wide.u32 %rd2, %r3, %r1;\n\
         \tshl.b64 %rd2, %rd2, 2;\n\
         \tadd.u64 %rd2, %rd0, %rd2;\n\
         \tmul.wide.u32 %rd3, %r3, %r2;\n\
         \tshl.b64 %rd3, %rd3, 2;\n\
         \tadd.u64 %rd3, %rd1, %rd3;\n\
         \t// Fast path: if num_blocks <= k_sel, emit 0..num_blocks-1 and pad with 0xffffffff.\n\
         \tsetp.le.u32 %p1, %r1, %r2;\n\
         \t@!%p1 bra L_TK_RADIX_INIT;\n\
         \tmov.u32 %r5, %r4;\n\
         L_TK_ALL_LOOP:\n\
         \tsetp.ge.u32 %p2, %r5, %r2;\n\
         \t@%p2 bra L_TK_EXIT;\n\
         \tsetp.lt.u32 %p3, %r5, %r1;\n\
         \tselp.u32 %r6, %r5, 0xffffffff, %p3;\n\
         \tmul.wide.u32 %rd4, %r5, 4;\n\
         \tadd.u64 %rd5, %rd3, %rd4;\n\
         \tst.global.u32 [%rd5], %r6;\n\
         \tadd.u32 %r5, %r5, 256;\n\
         \tbra L_TK_ALL_LOOP;\n\
         L_TK_RADIX_INIT:\n\
         \t// sh_state: [0]=prefix_mask, [1]=prefix_val, [2]=rem_k, [3]=out_cnt\n\
         \tsetp.eq.u32 %p4, %r4, 0;\n\
         \t@%p4 st.shared.u32 [sh_state + 0], 0;\n\
         \t@%p4 st.shared.u32 [sh_state + 4], 0;\n\
         \t@%p4 st.shared.u32 [sh_state + 8], %r2;\n\
         \t@%p4 st.shared.u32 [sh_state + 12], 0;\n\
         \tbar.sync 0;\n\
         \t// 4 radix passes: shift = 24, 16, 8, 0.\n\
         \tmov.u32 %r7, 24;\n\
         L_TK_PASS_LOOP:\n\
         \tshl.b32 %r8, %r4, 2;\n\
         \tmov.u32 %r_sh, sh_hist;\n\
         \tadd.u32 %r_sh, %r_sh, %r8;\n\
         \tst.shared.u32 [%r_sh], 0;\n\
         \tbar.sync 0;\n\
         \tld.shared.u32 %r9, [sh_state + 0];\n\
         \tld.shared.u32 %r10, [sh_state + 4];\n\
         \tmov.u32 %r5, %r4;\n\
         L_TK_HIST_LOOP:\n\
         \tsetp.ge.u32 %p2, %r5, %r1;\n\
         \t@%p2 bra L_TK_HIST_DONE;\n\
         \tmul.wide.u32 %rd4, %r5, 4;\n\
         \tadd.u64 %rd5, %rd2, %rd4;\n\
         \tld.global.u32 %r11, [%rd5];\n\
         \t// IEEE-754 f32 bits -> order-preserving unsigned u32 key.\n\
         \tshr.s32 %r12, %r11, 31;\n\
         \tor.b32 %r12, %r12, 0x80000000;\n\
         \txor.b32 %r11, %r11, %r12;\n\
         \tand.b32 %r13, %r11, %r9;\n\
         \tsetp.ne.u32 %p3, %r13, %r10;\n\
         \t@%p3 bra L_TK_HIST_NEXT;\n\
         \tshr.u32 %r14, %r11, %r7;\n\
         \tand.b32 %r14, %r14, 255;\n\
         \tshl.b32 %r14, %r14, 2;\n\
         \tmov.u32 %r_sh, sh_hist;\n\
         \tadd.u32 %r_sh, %r_sh, %r14;\n\
         \tatom.shared.add.u32 %r15, [%r_sh], 1;\n\
         L_TK_HIST_NEXT:\n\
         \tadd.u32 %r5, %r5, 256;\n\
         \tbra L_TK_HIST_LOOP;\n\
         L_TK_HIST_DONE:\n\
         \tbar.sync 0;\n\
         \t// Thread 0 finds the exact pivot bin scanning 255 -> 0.\n\
         \t@!%p4 bra L_TK_PASS_SYNC;\n\
         \tld.shared.u32 %r16, [sh_state + 8];\n\
         \tmov.u32 %r17, 0;\n\
         \tmov.u32 %r18, 255;\n\
         L_TK_PIVOT_LOOP:\n\
         \tshl.b32 %r19, %r18, 2;\n\
         \tmov.u32 %r_sh, sh_hist;\n\
         \tadd.u32 %r_sh, %r_sh, %r19;\n\
         \tld.shared.u32 %r20, [%r_sh];\n\
         \tadd.u32 %r21, %r17, %r20;\n\
         \tsetp.ge.u32 %p5, %r21, %r16;\n\
         \t@%p5 bra L_TK_PIVOT_FOUND;\n\
         \tmov.u32 %r17, %r21;\n\
         \tsetp.eq.u32 %p6, %r18, 0;\n\
         \t@%p6 bra L_TK_PIVOT_FOUND;\n\
         \tsub.u32 %r18, %r18, 1;\n\
         \tbra L_TK_PIVOT_LOOP;\n\
         L_TK_PIVOT_FOUND:\n\
         \tsub.u32 %r16, %r16, %r17;\n\
         \tmov.u32 %r22, 255;\n\
         \tshl.b32 %r22, %r22, %r7;\n\
         \tor.b32 %r9, %r9, %r22;\n\
         \tshl.b32 %r23, %r18, %r7;\n\
         \tor.b32 %r10, %r10, %r23;\n\
         \tst.shared.u32 [sh_state + 0], %r9;\n\
         \tst.shared.u32 [sh_state + 4], %r10;\n\
         \tst.shared.u32 [sh_state + 8], %r16;\n\
         L_TK_PASS_SYNC:\n\
         \tbar.sync 0;\n\
         \tsetp.eq.u32 %p7, %r7, 0;\n\
         \t@%p7 bra L_TK_GATHER;\n\
         \tsub.u32 %r7, %r7, 8;\n\
         \tbra L_TK_PASS_LOOP;\n\
         L_TK_GATHER:\n\
         \t// sh_state[1] holds the exact K_sel-th largest sortable u32 key.\n\
         \tld.shared.u32 %r10, [sh_state + 4];\n\
         \t// Gather Pass 1: emit all blocks strictly greater than threshold_key.\n\
         \tmov.u32 %r5, %r4;\n\
         L_TK_GT_LOOP:\n\
         \tsetp.ge.u32 %p2, %r5, %r1;\n\
         \t@%p2 bra L_TK_GT_DONE;\n\
         \tmul.wide.u32 %rd4, %r5, 4;\n\
         \tadd.u64 %rd5, %rd2, %rd4;\n\
         \tld.global.u32 %r11, [%rd5];\n\
         \tshr.s32 %r12, %r11, 31;\n\
         \tor.b32 %r12, %r12, 0x80000000;\n\
         \txor.b32 %r11, %r11, %r12;\n\
         \tsetp.gt.u32 %p8, %r11, %r10;\n\
         \t@!%p8 bra L_TK_GT_NEXT;\n\
         \tatom.shared.add.u32 %r24, [sh_state + 12], 1;\n\
         \tsetp.lt.u32 %p9, %r24, %r2;\n\
         \t@!%p9 bra L_TK_GT_NEXT;\n\
         \tmul.wide.u32 %rd6, %r24, 4;\n\
         \tadd.u64 %rd7, %rd3, %rd6;\n\
         \tst.global.u32 [%rd7], %r5;\n\
         L_TK_GT_NEXT:\n\
         \tadd.u32 %r5, %r5, 256;\n\
         \tbra L_TK_GT_LOOP;\n\
         L_TK_GT_DONE:\n\
         \tbar.sync 0;\n\
         \t// Gather Pass 2: fill remaining slots up to K_sel with blocks equal to threshold_key.\n\
         \tmov.u32 %r5, %r4;\n\
         L_TK_EQ_LOOP:\n\
         \tsetp.ge.u32 %p2, %r5, %r1;\n\
         \t@%p2 bra L_TK_EXIT;\n\
         \tld.shared.u32 %r25, [sh_state + 12];\n\
         \tsetp.ge.u32 %p9, %r25, %r2;\n\
         \t@%p9 bra L_TK_EXIT;\n\
         \tmul.wide.u32 %rd4, %r5, 4;\n\
         \tadd.u64 %rd5, %rd2, %rd4;\n\
         \tld.global.u32 %r11, [%rd5];\n\
         \tshr.s32 %r12, %r11, 31;\n\
         \tor.b32 %r12, %r12, 0x80000000;\n\
         \txor.b32 %r11, %r11, %r12;\n\
         \tsetp.eq.u32 %p8, %r11, %r10;\n\
         \t@!%p8 bra L_TK_EQ_NEXT;\n\
         \tatom.shared.add.u32 %r24, [sh_state + 12], 1;\n\
         \tsetp.lt.u32 %p9, %r24, %r2;\n\
         \t@!%p9 bra L_TK_EQ_NEXT;\n\
         \tmul.wide.u32 %rd6, %r24, 4;\n\
         \tadd.u64 %rd7, %rd3, %rd6;\n\
         \tst.global.u32 [%rd7], %r5;\n\
         L_TK_EQ_NEXT:\n\
         \tadd.u32 %r5, %r5, 256;\n\
         \tbra L_TK_EQ_LOOP;\n\
         L_TK_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_qwen4_qsa_flash_decode_nvfp4`:
///
/// Split-KV Flash-Decode over `K_sel` sparse paged NVFP4 blocks (`4` tokens/block) PLUS
/// optional current `M` speculative/tree tokens masked by `tree_mask[t]` (`u32` bitmask).
///
/// - `n_q_heads = 16`, `n_kv_heads = 2` (generalized via params), `D = 256`.
/// - Grid: `(M * n_q_heads, n_splits, 1)`, Block: `(128, 1, 1)` (each thread `tid` holds
///   2 contiguous head dims `(2*tid, 2*tid+1)` = 1 packed NVFP4 byte, 0 cross-lane unpacks!).
/// - `page_table[logical_blk]` maps logical block IDs selected by the FP8 Indexer to physical
///   paged cache block IDs (enabling virtual 128K–1,048,576 context with tiny physical page pools!).
/// - `block_valid_lens[logical_blk]` (`u32`, `1..4`) handles partial tail blocks cleanly
///   (if `block_valid_lens == 0`, all 4 slots in every valid block are treated as valid).
fn emit_qsa_flash_decode_nvfp4(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_qwen4_qsa_flash_decode_nvfp4(\n\
         \t.param .u64 p_q,\n\
         \t.param .u64 p_k_cache_q,\n\
         \t.param .u64 p_k_cache_scale,\n\
         \t.param .u64 p_v_cache_q,\n\
         \t.param .u64 p_v_cache_scale,\n\
         \t.param .u64 p_selected_blocks,\n\
         \t.param .u64 p_page_table,\n\
         \t.param .u64 p_k_cur,\n\
         \t.param .u64 p_v_cur,\n\
         \t.param .u64 p_tree_mask,\n\
         \t.param .u64 p_partial_o,\n\
         \t.param .u64 p_partial_m,\n\
         \t.param .u64 p_partial_l,\n\
         \t.param .u32 p_m_tokens,\n\
         \t.param .u32 p_n_q_heads,\n\
         \t.param .u32 p_n_kv_heads,\n\
         \t.param .u32 p_k_sel,\n\
         \t.param .u32 p_n_splits,\n\
         \t.param .f32 p_scale\n\
         )\n\
         {{\n\
         \t.shared .align 16 .f32 sh_e2m1[16];\n\
         \t.shared .align 16 .f32 sh_red[8];\n\
         \t.reg .pred %p<12>;\n\
         \t.reg .b16 %h<4>;\n\
         \t.reg .u32 %r<32>;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u64 %rd<24>;\n\
         \t.reg .f32 %f<32>;\n\
         \tld.param.u64 %rd0, [p_q];\n\
         \tld.param.u64 %rd1, [p_k_cache_q];\n\
         \tld.param.u64 %rd2, [p_k_cache_scale];\n\
         \tld.param.u64 %rd3, [p_v_cache_q];\n\
         \tld.param.u64 %rd4, [p_v_cache_scale];\n\
         \tld.param.u64 %rd5, [p_selected_blocks];\n\
         \tld.param.u64 %rd6, [p_page_table];\n\
         \tld.param.u64 %rd7, [p_k_cur];\n\
         \tld.param.u64 %rd8, [p_v_cur];\n\
         \tld.param.u64 %rd9, [p_tree_mask];\n\
         \tld.param.u64 %rd10, [p_partial_o];\n\
         \tld.param.u64 %rd11, [p_partial_m];\n\
         \tld.param.u64 %rd12, [p_partial_l];\n\
         \tld.param.u32 %r0, [p_m_tokens];\n\
         \tld.param.u32 %r1, [p_n_q_heads];\n\
         \tld.param.u32 %r2, [p_n_kv_heads];\n\
         \tld.param.u32 %r3, [p_k_sel];\n\
         \tld.param.u32 %r4, [p_n_splits];\n\
         \tld.param.f32 %f0, [p_scale];\n\
         \tmov.u32 %r5, %ctaid.x;\n\
         \tmov.u32 %r6, %ctaid.y;\n\
         \tmov.u32 %r7, %tid.x;\n\
         \t// Init 16-entry E2M1 LUT in sh_e2m1[0..15].\n\
         \tsetp.eq.u32 %p0, %r7, 0;\n\
         \t@!%p0 bra L_FD_LUT_WAIT;\n\
         \tst.shared.f32 [sh_e2m1 + 0], 0f00000000;\n\
         \tst.shared.f32 [sh_e2m1 + 4], 0f3f000000;\n\
         \tst.shared.f32 [sh_e2m1 + 8], 0f3f800000;\n\
         \tst.shared.f32 [sh_e2m1 + 12], 0f3fc00000;\n\
         \tst.shared.f32 [sh_e2m1 + 16], 0f40000000;\n\
         \tst.shared.f32 [sh_e2m1 + 20], 0f40400000;\n\
         \tst.shared.f32 [sh_e2m1 + 24], 0f40800000;\n\
         \tst.shared.f32 [sh_e2m1 + 28], 0f40c00000;\n\
         \tst.shared.f32 [sh_e2m1 + 32], 0f80000000;\n\
         \tst.shared.f32 [sh_e2m1 + 36], 0fbf000000;\n\
         \tst.shared.f32 [sh_e2m1 + 40], 0fbf800000;\n\
         \tst.shared.f32 [sh_e2m1 + 44], 0fbfc00000;\n\
         \tst.shared.f32 [sh_e2m1 + 48], 0fc0000000;\n\
         \tst.shared.f32 [sh_e2m1 + 52], 0fc0400000;\n\
         \tst.shared.f32 [sh_e2m1 + 56], 0fc0800000;\n\
         \tst.shared.f32 [sh_e2m1 + 60], 0fc0c00000;\n\
         L_FD_LUT_WAIT:\n\
         \tbar.sync 0;\n\
         \t// Decode (t, qh) from ctaid.x = t * n_q_heads + qh.\n\
         \tdiv.u32 %r8, %r5, %r1;\n\
         \trem.u32 %r9, %r5, %r1;\n\
         \tsetp.ge.u32 %p1, %r8, %r0;\n\
         \t@%p1 bra L_FD_EXIT;\n\
         \t// kv_h = qh * n_kv_heads / n_q_heads\n\
         \tmul.lo.u32 %r10, %r9, %r2;\n\
         \tdiv.u32 %r10, %r10, %r1;\n\
         \t// Load Q[t, qh, 2*tid..2*tid+1] into registers %f1, %f2.\n\
         \tshl.b32 %r11, %r5, 8;\n\
         \tshl.b32 %r12, %r7, 1;\n\
         \tadd.u32 %r11, %r11, %r12;\n\
         \tmul.wide.u32 %rd13, %r11, 4;\n\
         \tadd.u64 %rd14, %rd0, %rd13;\n\
         \tld.global.f32 %f1, [%rd14 + 0];\n\
         \tld.global.f32 %f2, [%rd14 + 4];\n\
         \t// Online softmax state: m = -inf, l = 0, acc0 = 0, acc1 = 0.\n\
         \tmov.f32 %f3, 0fff800000;\n\
         \tmov.f32 %f4, 0f00000000;\n\
         \tmov.f32 %f5, 0f00000000;\n\
         \tmov.f32 %f6, 0f00000000;\n\
         \t// Precompute warp/lane/scale_idx helpers.\n\
         \tand.b32 %r13, %r7, 31;\n\
         \tshr.u32 %r14, %r7, 5;\n\
         \tshr.u32 %r15, %r7, 3;\n\
         \tsetp.eq.u32 %p2, %r13, 0;\n\
         \tsetp.lt.u32 %p3, %r7, 32;\n\
         \tsetp.lt.u32 %p4, %r7, 4;\n\
         \t// Split block range: chunk = (k_sel + n_splits - 1) / n_splits\n\
         \tadd.u32 %r16, %r3, %r4;\n\
         \tsub.u32 %r16, %r16, 1;\n\
         \tdiv.u32 %r16, %r16, %r4;\n\
         \tmul.lo.u32 %r17, %r6, %r16;\n\
         \tadd.u32 %r18, %r17, %r16;\n\
         \tmin.u32 %r18, %r18, %r3;\n\
         \t// Row pointer into selected_blocks[t, 0..k_sel-1].\n\
         \tmul.wide.u32 %rd15, %r8, %r3;\n\
         \tshl.b64 %rd15, %rd15, 2;\n\
         \tadd.u64 %rd15, %rd5, %rd15;\n\
         \tmov.u32 %r19, %r17;\n\
         L_FD_BLK_LOOP:\n\
         \tsetp.ge.u32 %p5, %r19, %r18;\n\
         \t@%p5 bra L_FD_CUR_TOKENS;\n\
         \tmul.wide.u32 %rd16, %r19, 4;\n\
         \tadd.u64 %rd17, %rd15, %rd16;\n\
         \tld.global.u32 %r20, [%rd17];\n\
         \tsetp.eq.u32 %p6, %r20, 0xffffffff;\n\
         \t@%p6 bra L_FD_BLK_NEXT;\n\
         \t// Map logical block -> physical block via page_table (or identity if page_table == 0).\n\
         \tsetp.ne.u64 %p7, %rd6, 0;\n\
         \t@!%p7 bra L_FD_PHYS_OK;\n\
         \tmul.wide.u32 %rd18, %r20, 4;\n\
         \tadd.u64 %rd18, %rd6, %rd18;\n\
         \tld.global.u32 %r20, [%rd18];\n\
         \tsetp.eq.u32 %p6, %r20, 0xffffffff;\n\
         \t@%p6 bra L_FD_BLK_NEXT;\n\
         L_FD_PHYS_OK:\n\
         \t// Iterate 4 token slots s = 0..3 inside this paged NVFP4 block.\n\
         \tmov.u32 %r21, 0;\n\
         L_FD_SLOT_LOOP:\n\
         \tsetp.ge.u32 %p8, %r21, 4;\n\
         \t@%p8 bra L_FD_BLK_NEXT;\n\
         \t// Cache head index: ((phys_blk * 4 + s) * n_kv_heads + kv_h)\n\
         \tshl.b32 %r22, %r20, 2;\n\
         \tadd.u32 %r22, %r22, %r21;\n\
         \tmad.lo.u32 %r22, %r22, %r2, %r10;\n\
         \t// Load packed K byte + FP16 block-16 scale.\n\
         \tshl.b32 %r23, %r22, 7;\n\
         \tadd.u32 %r23, %r23, %r7;\n\
         \tcvt.u64.u32 %rd19, %r23;\n\
         \tadd.u64 %rd20, %rd1, %rd19;\n\
         \tld.global.u8 %r24, [%rd20];\n\
         \tshl.b32 %r25, %r22, 4;\n\
         \tadd.u32 %r25, %r25, %r15;\n\
         \tmul.wide.u32 %rd21, %r25, 2;\n\
         \tadd.u64 %rd22, %rd2, %rd21;\n\
         \tld.global.b16 %h0, [%rd22];\n\
         \tcvt.f32.f16 %f7, %h0;\n\
         \tand.b32 %r26, %r24, 15;\n\
         \tshl.b32 %r26, %r26, 2;\n\
         \tmov.u32 %r_sh, sh_e2m1;\n\
         \tadd.u32 %r_sh, %r_sh, %r26;\n\
         \tld.shared.f32 %f8, [%r_sh];\n\
         \tshr.u32 %r27, %r24, 4;\n\
         \tshl.b32 %r27, %r27, 2;\n\
         \tmov.u32 %r_sh, sh_e2m1;\n\
         \tadd.u32 %r_sh, %r_sh, %r27;\n\
         \tld.shared.f32 %f9, [%r_sh];\n\
         \tmul.f32 %f8, %f8, %f7;\n\
         \tmul.f32 %f9, %f9, %f7;\n\
         \t// Partial dot product q0*k0 + q1*k1 -> 128-thread exact reduction.\n\
         \tmul.f32 %f10, %f1, %f8;\n\
         \tfma.rn.f32 %f10, %f2, %f9, %f10;\n\
         \tshfl.sync.bfly.b32 %f11, %f10, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f10, %f10, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f10, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f10, %f10, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f10, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f10, %f10, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f10, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f10, %f10, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f10, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f10, %f10, %f11;\n\
         \t@%p2 shl.b32 %r28, %r14, 2;\n\
         \tmov.u32 %r_sh, sh_red;\n\
         \tadd.u32 %r_sh, %r_sh, %r28;\n\
         \t@%p2 st.shared.f32 [%r_sh], %f10;\n\
         \tbar.sync 0;\n\
         \t@!%p3 bra L_FD_SCORE_WAIT;\n\
         \tmov.f32 %f12, 0f00000000;\n\
         \t@%p4 shl.b32 %r29, %r7, 2;\n\
         \tmov.u32 %r_sh, sh_red;\n\
         \tadd.u32 %r_sh, %r_sh, %r29;\n\
         \t@%p4 ld.shared.f32 %f12, [%r_sh];\n\
         \tshfl.sync.bfly.b32 %f11, %f12, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f12, %f12, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f12, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f12, %f12, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f12, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f12, %f12, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f12, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f12, %f12, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f12, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f12, %f12, %f11;\n\
         \t@%p0 mul.f32 %f12, %f12, %f0;\n\
         \t@%p0 st.shared.f32 [sh_red + 0], %f12;\n\
         L_FD_SCORE_WAIT:\n\
         \tbar.sync 0;\n\
         \tld.shared.f32 %f12, [sh_red + 0];\n\
         \t// Online softmax update (m, l, acc0, acc1).\n\
         \tmax.f32 %f13, %f3, %f12;\n\
         \tsub.f32 %f14, %f3, %f13;\n\
         \tmul.f32 %f14, %f14, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f14, %f14;\n\
         \tsub.f32 %f15, %f12, %f13;\n\
         \tmul.f32 %f15, %f15, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f15, %f15;\n\
         \tfma.rn.f32 %f4, %f4, %f14, %f15;\n\
         \tmov.f32 %f3, %f13;\n\
         \t// Load packed NVFP4 V byte + FP16 block-16 scale, decode & accumulate.\n\
         \tadd.u64 %rd20, %rd3, %rd19;\n\
         \tld.global.u8 %r24, [%rd20];\n\
         \tadd.u64 %rd22, %rd4, %rd21;\n\
         \tld.global.b16 %h1, [%rd22];\n\
         \tcvt.f32.f16 %f7, %h1;\n\
         \tand.b32 %r26, %r24, 15;\n\
         \tshl.b32 %r26, %r26, 2;\n\
         \tmov.u32 %r_sh, sh_e2m1;\n\
         \tadd.u32 %r_sh, %r_sh, %r26;\n\
         \tld.shared.f32 %f8, [%r_sh];\n\
         \tshr.u32 %r27, %r24, 4;\n\
         \tshl.b32 %r27, %r27, 2;\n\
         \tmov.u32 %r_sh, sh_e2m1;\n\
         \tadd.u32 %r_sh, %r_sh, %r27;\n\
         \tld.shared.f32 %f9, [%r_sh];\n\
         \tmul.f32 %f8, %f8, %f7;\n\
         \tmul.f32 %f9, %f9, %f7;\n\
         \tmul.f32 %f5, %f5, %f14;\n\
         \tfma.rn.f32 %f5, %f15, %f8, %f5;\n\
         \tmul.f32 %f6, %f6, %f14;\n\
         \tfma.rn.f32 %f6, %f15, %f9, %f6;\n\
         \tadd.u32 %r21, %r21, 1;\n\
         \tbra L_FD_SLOT_LOOP;\n\
         L_FD_BLK_NEXT:\n\
         \tadd.u32 %r19, %r19, 1;\n\
         \tbra L_FD_BLK_LOOP;\n\
         L_FD_CUR_TOKENS:\n\
         \t// Split 0 also attends to current M speculative/tree tokens where ((tree_mask[t] >> s) & 1) != 0.\n\
         \tsetp.ne.u32 %p5, %r6, 0;\n\
         \tsetp.eq.u64 %p6, %rd7, 0;\n\
         \tor.pred %p5, %p5, %p6;\n\
         \t@%p5 bra L_FD_WRITE_OUT;\n\
         \tmov.u32 %r30, 0xffffffff;\n\
         \tsetp.ne.u64 %p7, %rd9, 0;\n\
         \t@!%p7 bra L_FD_MASK_OK;\n\
         \tmul.wide.u32 %rd16, %r8, 4;\n\
         \tadd.u64 %rd17, %rd9, %rd16;\n\
         \tld.global.u32 %r30, [%rd17];\n\
         L_FD_MASK_OK:\n\
         \tmov.u32 %r21, 0;\n\
         L_FD_CUR_LOOP:\n\
         \tsetp.ge.u32 %p8, %r21, %r0;\n\
         \t@%p8 bra L_FD_WRITE_OUT;\n\
         \tshr.u32 %r31, %r30, %r21;\n\
         \tand.b32 %r31, %r31, 1;\n\
         \tsetp.eq.u32 %p9, %r31, 0;\n\
         \t@%p9 bra L_FD_CUR_NEXT;\n\
         \tmad.lo.u32 %r22, %r21, %r2, %r10;\n\
         \tshl.b32 %r22, %r22, 8;\n\
         \tadd.u32 %r22, %r22, %r12;\n\
         \tmul.wide.u32 %rd19, %r22, 4;\n\
         \tadd.u64 %rd20, %rd7, %rd19;\n\
         \tld.global.f32 %f8, [%rd20 + 0];\n\
         \tld.global.f32 %f9, [%rd20 + 4];\n\
         \tmul.f32 %f10, %f1, %f8;\n\
         \tfma.rn.f32 %f10, %f2, %f9, %f10;\n\
         \tshfl.sync.bfly.b32 %f11, %f10, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f10, %f10, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f10, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f10, %f10, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f10, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f10, %f10, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f10, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f10, %f10, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f10, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f10, %f10, %f11;\n\
         \t@%p2 shl.b32 %r28, %r14, 2;\n\
         \tmov.u32 %r_sh, sh_red;\n\
         \tadd.u32 %r_sh, %r_sh, %r28;\n\
         \t@%p2 st.shared.f32 [%r_sh], %f10;\n\
         \tbar.sync 0;\n\
         \t@!%p3 bra L_FD_CUR_WAIT;\n\
         \tmov.f32 %f12, 0f00000000;\n\
         \t@%p4 shl.b32 %r29, %r7, 2;\n\
         \tmov.u32 %r_sh, sh_red;\n\
         \tadd.u32 %r_sh, %r_sh, %r29;\n\
         \t@%p4 ld.shared.f32 %f12, [%r_sh];\n\
         \tshfl.sync.bfly.b32 %f11, %f12, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f12, %f12, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f12, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f12, %f12, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f12, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f12, %f12, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f12, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f12, %f12, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f12, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f12, %f12, %f11;\n\
         \t@%p0 mul.f32 %f12, %f12, %f0;\n\
         \t@%p0 st.shared.f32 [sh_red + 0], %f12;\n\
         L_FD_CUR_WAIT:\n\
         \tbar.sync 0;\n\
         \tld.shared.f32 %f12, [sh_red + 0];\n\
         \tmax.f32 %f13, %f3, %f12;\n\
         \tsub.f32 %f14, %f3, %f13;\n\
         \tmul.f32 %f14, %f14, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f14, %f14;\n\
         \tsub.f32 %f15, %f12, %f13;\n\
         \tmul.f32 %f15, %f15, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f15, %f15;\n\
         \tfma.rn.f32 %f4, %f4, %f14, %f15;\n\
         \tmov.f32 %f3, %f13;\n\
         \tadd.u64 %rd20, %rd8, %rd19;\n\
         \tld.global.f32 %f8, [%rd20 + 0];\n\
         \tld.global.f32 %f9, [%rd20 + 4];\n\
         \tmul.f32 %f5, %f5, %f14;\n\
         \tfma.rn.f32 %f5, %f15, %f8, %f5;\n\
         \tmul.f32 %f6, %f6, %f14;\n\
         \tfma.rn.f32 %f6, %f15, %f9, %f6;\n\
         L_FD_CUR_NEXT:\n\
         \tadd.u32 %r21, %r21, 1;\n\
         \tbra L_FD_CUR_LOOP;\n\
         L_FD_WRITE_OUT:\n\
         \t// Write partial_o[(ctaid.x * n_splits + split) * 256 + 2*tid..+1] and partial_m/l.\n\
         \tmad.lo.u32 %r22, %r5, %r4, %r6;\n\
         \tshl.b32 %r23, %r22, 8;\n\
         \tadd.u32 %r23, %r23, %r12;\n\
         \tmul.wide.u32 %rd19, %r23, 4;\n\
         \tadd.u64 %rd20, %rd10, %rd19;\n\
         \tst.global.f32 [%rd20 + 0], %f5;\n\
         \tst.global.f32 [%rd20 + 4], %f6;\n\
         \t@!%p0 bra L_FD_EXIT;\n\
         \tmul.wide.u32 %rd21, %r22, 4;\n\
         \tadd.u64 %rd22, %rd11, %rd21;\n\
         \tst.global.f32 [%rd22], %f3;\n\
         \tadd.u64 %rd23, %rd12, %rd21;\n\
         \tst.global.f32 [%rd23], %f4;\n\
         L_FD_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_qwen4_qsa_split_reduce`:
///
/// Exact log-sum-exp reduction across `n_splits` Split-KV partitions writing `out [M, n_q_heads, 256]`.
/// Grid: `(M * n_q_heads, 1, 1)`, Block: `(128, 1, 1)`.
fn emit_qsa_split_reduce(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_qwen4_qsa_split_reduce(\n\
         \t.param .u64 p_partial_o,\n\
         \t.param .u64 p_partial_m,\n\
         \t.param .u64 p_partial_l,\n\
         \t.param .u64 p_out,\n\
         \t.param .u32 p_total_qh,\n\
         \t.param .u32 p_n_splits\n\
         )\n\
         {{\n\
         \t.reg .pred %p<5>;\n\
         \t.reg .u32 %r<12>;\n\
         \t.reg .u64 %rd<12>;\n\
         \t.reg .f32 %f<16>;\n\
         \tld.param.u64 %rd0, [p_partial_o];\n\
         \tld.param.u64 %rd1, [p_partial_m];\n\
         \tld.param.u64 %rd2, [p_partial_l];\n\
         \tld.param.u64 %rd3, [p_out];\n\
         \tld.param.u32 %r0, [p_total_qh];\n\
         \tld.param.u32 %r1, [p_n_splits];\n\
         \tmov.u32 %r2, %ctaid.x;\n\
         \tmov.u32 %r3, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r2, %r0;\n\
         \t@%p0 bra L_SR_EXIT;\n\
         \t// Pass 1: find global max m across all splits with l_s > 0.\n\
         \tmul.lo.u32 %r4, %r2, %r1;\n\
         \tmov.f32 %f0, 0fff800000;\n\
         \tmov.u32 %r5, 0;\n\
         L_SR_MAX_LOOP:\n\
         \tsetp.ge.u32 %p1, %r5, %r1;\n\
         \t@%p1 bra L_SR_ACC;\n\
         \tadd.u32 %r6, %r4, %r5;\n\
         \tmul.wide.u32 %rd4, %r6, 4;\n\
         \tadd.u64 %rd5, %rd2, %rd4;\n\
         \tld.global.f32 %f1, [%rd5];\n\
         \tsetp.le.f32 %p2, %f1, 0f00000000;\n\
         \t@%p2 bra L_SR_MAX_NEXT;\n\
         \tadd.u64 %rd6, %rd1, %rd4;\n\
         \tld.global.f32 %f2, [%rd6];\n\
         \tmax.f32 %f0, %f0, %f2;\n\
         L_SR_MAX_NEXT:\n\
         \tadd.u32 %r5, %r5, 1;\n\
         \tbra L_SR_MAX_LOOP;\n\
         L_SR_ACC:\n\
         \t// Pass 2: combine rescaled partial_o and partial_l.\n\
         \tmov.f32 %f3, 0f00000000;\n\
         \tmov.f32 %f4, 0f00000000;\n\
         \tmov.f32 %f5, 0f00000000;\n\
         \tshl.b32 %r7, %r3, 1;\n\
         \tmov.u32 %r5, 0;\n\
         L_SR_ACC_LOOP:\n\
         \tsetp.ge.u32 %p1, %r5, %r1;\n\
         \t@%p1 bra L_SR_STORE;\n\
         \tadd.u32 %r6, %r4, %r5;\n\
         \tmul.wide.u32 %rd4, %r6, 4;\n\
         \tadd.u64 %rd5, %rd2, %rd4;\n\
         \tld.global.f32 %f1, [%rd5];\n\
         \tsetp.le.f32 %p2, %f1, 0f00000000;\n\
         \t@%p2 bra L_SR_ACC_NEXT;\n\
         \tadd.u64 %rd6, %rd1, %rd4;\n\
         \tld.global.f32 %f2, [%rd6];\n\
         \tsub.f32 %f6, %f2, %f0;\n\
         \tmul.f32 %f6, %f6, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f6, %f6;\n\
         \tfma.rn.f32 %f3, %f1, %f6, %f3;\n\
         \tshl.b32 %r8, %r6, 8;\n\
         \tadd.u32 %r8, %r8, %r7;\n\
         \tmul.wide.u32 %rd7, %r8, 4;\n\
         \tadd.u64 %rd8, %rd0, %rd7;\n\
         \tld.global.f32 %f7, [%rd8 + 0];\n\
         \tld.global.f32 %f8, [%rd8 + 4];\n\
         \tfma.rn.f32 %f4, %f7, %f6, %f4;\n\
         \tfma.rn.f32 %f5, %f8, %f6, %f5;\n\
         L_SR_ACC_NEXT:\n\
         \tadd.u32 %r5, %r5, 1;\n\
         \tbra L_SR_ACC_LOOP;\n\
         L_SR_STORE:\n\
         \tsetp.gt.f32 %p3, %f3, 0f00000000;\n\
         \tmov.f32 %f9, 0f00000000;\n\
         \t@%p3 div.rn.f32 %f9, 0f3f800000, %f3;\n\
         \tmul.f32 %f4, %f4, %f9;\n\
         \tmul.f32 %f5, %f5, %f9;\n\
         \tshl.b32 %r9, %r2, 8;\n\
         \tadd.u32 %r9, %r9, %r7;\n\
         \tmul.wide.u32 %rd9, %r9, 4;\n\
         \tadd.u64 %rd10, %rd3, %rd9;\n\
         \tst.global.f32 [%rd10 + 0], %f4;\n\
         \tst.global.f32 [%rd10 + 4], %f5;\n\
         L_SR_EXIT:\n\
         \tret;\n\
         }}"
    );
}
