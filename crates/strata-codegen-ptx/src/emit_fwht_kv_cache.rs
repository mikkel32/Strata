//! Milestone 71 — KV Cache Singularity: In-Register `FWHT`-Rotated 2-Bit (`Q2_KV`) & 4-Bit (`Q4_KV`)
//! Paged FlashDecode GQA + Compact 16-Byte Key Bounding-Box Page Summary Scoring.
//!
//! Mathematical identity (exact, zero per-token inverse FWHT during decode!):
//! Let `H = H_128 / sqrt(128)` be the normalized orthogonal Walsh-Hadamard transform (`H^T = H`, `H^2 = I`).
//! - Attention logits: `(H q)^T (H k_t) = q^T H^T H k_t = q^T k_t`.
//! - Attention output: `H (sum_t a_t (H v_t)) = sum_t a_t (H^2 v_t) = sum_t a_t v_t`.
//!
//! Every kernel runs strictly 1 warp (32 lanes x 4 floats = `head_dim = 128`) or 256 threads/CTA
//! with **0 stack / 0 register spills** across `sm_75`, `sm_80`, `sm_89`, `sm_90`, `sm_90a`, `sm_100a`.

use std::fmt::Write;

use crate::emit_header;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX module for Milestone 71 `FWHT`-rotated paged KV quantization,
/// fused paged FlashDecode GQA (`Q4_KV` and `Q2_KV`), and 16-byte page summary scoring.
pub fn emit_fwht_kv_cache_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = emit_header(target);
    emit_fwht_kv_cache_kernels(&mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Append all Milestone 71 `FWHT`-rotated paged KV kernels to an existing PTX buffer.
pub(crate) fn emit_fwht_kv_cache_kernels(out: &mut String) {
    emit_fwht_kv_quant_pack(out, false);
    out.push('\n');
    emit_fwht_kv_quant_pack(out, true);
    out.push('\n');
    emit_fwht_kv_paged_attn(out, false);
    out.push('\n');
    emit_fwht_kv_paged_attn(out, true);
    out.push('\n');
    emit_kv_page_summary_score(out);
}

/// Emit in-register deterministic Rademacher sign flip `D = diag(s)` (`s in {-1, +1}^128`)
/// using 4 SHA-256 fractional-sqrt 32-bit constants (zero memory reads, 100% orthogonal `D^2 = I`).
/// Together with `FWHT_128`, `R = H D` (forward) and `R^T = D H` (inverse) prevent constructive
/// interference on structured real-LLM bias channels (e.g., Qwen2.5 `k_proj.bias`) while preserving
/// exact inner products `(R q)^T (R k) = q^T k` and outputs `R^T (sum a_t R v_t) = sum a_t v_t`!
fn emit_warp_rademacher_sign_flip(
    out: &mut String,
    lane_reg: &str,
    v: [&str; 4],
    tmp_r0: &str,
    tmp_r1: &str,
) {
    let masks: [u32; 4] = [0x6A09_E667, 0xBB67_AE85, 0x3C6E_F372, 0xA54F_F53A];
    for (reg, mask) in v.iter().zip(masks.iter()) {
        let _ = writeln!(out, "\tmov.u32 {tmp_r0}, {mask};");
        let _ = writeln!(out, "\tshr.u32 {tmp_r0}, {tmp_r0}, {lane_reg};");
        let _ = writeln!(out, "\tshl.b32 {tmp_r0}, {tmp_r0}, 31;");
        let _ = writeln!(out, "\tmov.b32 {tmp_r1}, {reg};");
        let _ = writeln!(out, "\txor.b32 {tmp_r1}, {tmp_r1}, {tmp_r0};");
        let _ = writeln!(out, "\tmov.b32 {reg}, {tmp_r1};");
    }
}

/// Emit in-register normalized Block-128 `FWHT` (`H_128 / sqrt(128)`) on 4 float registers
/// `[f0, f1, f2, f3]` across a 32-lane warp (`lane = lane_reg`).
/// Scratch: `t0..t3`, `s0..s3`, `u0..u3` (`.f32`), `tmp_r` (`.u32`), `pred` (`.pred`).
#[allow(clippy::too_many_arguments)]
fn emit_warp_fwht128_inline(
    out: &mut String,
    lane_reg: &str,
    v: [&str; 4],
    t: [&str; 4],
    s: [&str; 4],
    u: [&str; 4],
    tmp_r: &str,
    pred: &str,
) {
    // Stage h=1 (within 4-float vector)
    let _ = writeln!(out, "\tadd.f32 {}, {}, {};", t[0], v[0], v[1]);
    let _ = writeln!(out, "\tsub.f32 {}, {}, {};", t[1], v[0], v[1]);
    let _ = writeln!(out, "\tadd.f32 {}, {}, {};", t[2], v[2], v[3]);
    let _ = writeln!(out, "\tsub.f32 {}, {}, {};", t[3], v[2], v[3]);
    // Stage h=2 (within 4-float vector)
    let _ = writeln!(out, "\tadd.f32 {}, {}, {};", v[0], t[0], t[2]);
    let _ = writeln!(out, "\tadd.f32 {}, {}, {};", v[1], t[1], t[3]);
    let _ = writeln!(out, "\tsub.f32 {}, {}, {};", v[2], t[0], t[2]);
    let _ = writeln!(out, "\tsub.f32 {}, {}, {};", v[3], t[1], t[3]);
    // Stages h=4,8,16,32,64 via warp butterfly shuffles
    for delta in [1u32, 2, 4, 8, 16] {
        let _ = writeln!(out, "\tand.b32 {tmp_r}, {lane_reg}, {delta};");
        let _ = writeln!(out, "\tsetp.eq.u32 {pred}, {tmp_r}, 0;");
        for i in 0..4 {
            let _ = writeln!(
                out,
                "\tshfl.sync.bfly.b32 {}, {}, {delta}, 31, 0xffffffff;",
                s[i], v[i]
            );
        }
        for i in 0..4 {
            let _ = writeln!(out, "\tadd.f32 {}, {}, {};", t[i], v[i], s[i]);
            let _ = writeln!(out, "\tsub.f32 {}, {}, {};", u[i], s[i], v[i]);
            let _ = writeln!(out, "\tselp.f32 {}, {}, {}, {pred};", v[i], t[i], u[i]);
        }
    }
    // Scale by 1/sqrt(128) = 0.0883883476 (0f3db504f3)
    for reg in v {
        let _ = writeln!(out, "\tmul.f32 {reg}, {reg}, 0f3db504f3;");
    }
}

fn emit_warp_reduce_op(out: &mut String, op: &str, val: &str, tmp: &str) {
    for off in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "\tshfl.sync.bfly.b32 {tmp}, {val}, {off}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "\t{op} {val}, {val}, {tmp};");
    }
}

/// Emit `strata_fwht_kv_quant_pack_q4` (4-bit, `is_q2 = false`) or
/// `strata_fwht_kv_quant_pack_q2` (2-bit, `is_q2 = true`).
///
/// Grid: `(num_tokens, n_kv, 1)`, Block: `(32, 1, 1)` (1 warp per `(token, kv_head)`).
/// Inputs:
/// - `p_k_in`, `p_v_in`: `[num_tokens, n_kv, 128]` FP32
/// - `p_dst_page_ids`: `[num_tokens]` u32 physical page ID per token
/// - `p_dst_slots`: `[num_tokens]` u32 slot index in `0..16` per token
/// - `p_k_q_pool`, `p_v_q_pool`: paged packed quantized buffers
///   (`Q4`: `[num_pages, n_kv, 16, 32]` `u16` = `64 B/slot`; `Q2`: `[num_pages, n_kv, 16, 32]` `u8` = `32 B/slot`)
/// - `p_k_sm_pool`, `p_v_sm_pool`: `[num_pages, n_kv, 16]` `u32` packed `(scale_f16, min_f16)` (`4 B/slot`)
/// - `p_n_kv`: u32
/// - `p_use_fwht`: u32 (`0` = unrotated baseline, `!= 0` = exact in-register Block-128 `FWHT`)
fn emit_fwht_kv_quant_pack(out: &mut String, is_q2: bool) {
    let kname = if is_q2 {
        "strata_fwht_kv_quant_pack_q2"
    } else {
        "strata_fwht_kv_quant_pack_q4"
    };
    let tag = if is_q2 { "Q2P" } else { "Q4P" };
    let levels_hex = if is_q2 { "0f40400000" } else { "0f41700000" }; // 3.0f32 vs 15.0f32
    let inv_levels_hex = if is_q2 { "0f3eaaaaab" } else { "0f3d888889" }; // 1/3 vs 1/15
    let slot_bytes_shift: u32 = if is_q2 { 5 } else { 6 }; // 32 B vs 64 B per slot
    let lane_stride_shift: u32 = if is_q2 { 0 } else { 1 }; // 1 B vs 2 B per lane
    let bit_shift_1: u32 = if is_q2 { 2 } else { 4 };
    let bit_shift_2: u32 = if is_q2 { 4 } else { 8 };
    let bit_shift_3: u32 = if is_q2 { 6 } else { 12 };
    let st_op = if is_q2 {
        "st.global.u8"
    } else {
        "st.global.u16"
    };

    let _ = writeln!(
        out,
        ".visible .entry {kname}(\n\
         \t.param .u64 p_k_in,\n\
         \t.param .u64 p_v_in,\n\
         \t.param .u64 p_dst_page_ids,\n\
         \t.param .u64 p_dst_slots,\n\
         \t.param .u64 p_k_q_pool,\n\
         \t.param .u64 p_v_q_pool,\n\
         \t.param .u64 p_k_sm_pool,\n\
         \t.param .u64 p_v_sm_pool,\n\
         \t.param .u64 p_k_mean,\n\
         \t.param .u32 p_n_kv,\n\
         \t.param .u32 p_use_fwht\n\
         )\n\
         {{\n\
         \t.reg .pred %p<5>;\n\
         \t.reg .b16 %h<4>;\n\
         \t.reg .u32 %r<16>;\n\
         \t.reg .u64 %rd<17>;\n\
         \t.reg .f32 %f<24>;\n\
         \tld.param.u64 %rd0, [p_k_in];\n\
         \tld.param.u64 %rd1, [p_v_in];\n\
         \tld.param.u64 %rd2, [p_dst_page_ids];\n\
         \tld.param.u64 %rd3, [p_dst_slots];\n\
         \tld.param.u64 %rd4, [p_k_q_pool];\n\
         \tld.param.u64 %rd5, [p_v_q_pool];\n\
         \tld.param.u64 %rd6, [p_k_sm_pool];\n\
         \tld.param.u64 %rd7, [p_v_sm_pool];\n\
         \tld.param.u64 %rd16, [p_k_mean];\n\
         \tld.param.u32 %r0, [p_n_kv];\n\
         \tld.param.u32 %r1, [p_use_fwht];\n\
         \tmov.u32 %r2, %ctaid.x; // tok_idx\n\
         \tmov.u32 %r3, %ctaid.y; // kv_head\n\
         \tmov.u32 %r4, %tid.x;   // lane 0..31\n\
         \tsetp.ne.u32 %p0, %r1, 0;\n\
         \tsetp.eq.u32 %p2, %r4, 0;\n\
         \tsetp.ne.u64 %p3, %rd16, 0;\n\
         \t// Load page_id and slot_in_page\n\
         \tmul.wide.u32 %rd8, %r2, 4;\n\
         \tadd.u64 %rd9, %rd2, %rd8;\n\
         \tld.global.u32 %r5, [%rd9];\n\
         \tadd.u64 %rd9, %rd3, %rd8;\n\
         \tld.global.u32 %r6, [%rd9];\n\
         \t// Input byte offset = ((tok_idx * n_kv + kv_head) * 128 + lane * 4) * 4\n\
         \tmad.lo.u32 %r7, %r2, %r0, %r3;\n\
         \tshl.b32 %r7, %r7, 7;\n\
         \tshl.b32 %r8, %r4, 2;\n\
         \tadd.u32 %r7, %r7, %r8;\n\
         \tmul.wide.u32 %rd8, %r7, 4;\n\
         \t// Output slot linear idx = ((page_id * n_kv + kv_head) * 16 + slot_in_page)\n\
         \tmad.lo.u32 %r9, %r5, %r0, %r3;\n\
         \tshl.b32 %r9, %r9, 4;\n\
         \tadd.u32 %r9, %r9, %r6;\n\
         \tcvt.u64.u32 %rd10, %r9;\n\
         \tshl.b64 %rd11, %rd10, {slot_bytes_shift};\n\
         \tcvt.u64.u32 %rd12, %r4;\n\
         \tshl.b64 %rd12, %rd12, {lane_stride_shift};\n\
         \tadd.u64 %rd11, %rd11, %rd12;\n\
         \tshl.b64 %rd13, %rd10, 2;"
    );

    // Emit identical K (pass 0) and V (pass 1) quantize+pack pipelines cleanly.
    for (pass, in_rd, q_rd, sm_rd) in [
        (0usize, "%rd0", "%rd4", "%rd6"),
        (1, "%rd1", "%rd5", "%rd7"),
    ] {
        let _ = writeln!(
            out,
            "\t// --- Pass {pass} (0=K, 1=V) ---\n\
             \tadd.u64 %rd14, {in_rd}, %rd8;\n\
             \tld.global.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd14];"
        );
        if pass == 0 {
            let _ = writeln!(
                out,
                "\t@!%p3 bra L_{tag}_NOMEAN;\n\
                 \tshl.b32 %r10, %r3, 7;\n\
                 \tadd.u32 %r10, %r10, %r8;\n\
                 \tmul.wide.u32 %rd14, %r10, 4;\n\
                 \tadd.u64 %rd14, %rd16, %rd14;\n\
                 \tld.global.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd14];\n\
                 \tsub.f32 %f0, %f0, %f4;\n\
                 \tsub.f32 %f1, %f1, %f5;\n\
                 \tsub.f32 %f2, %f2, %f6;\n\
                 \tsub.f32 %f3, %f3, %f7;\n\
                 L_{tag}_NOMEAN:"
            );
        }
        let _ = writeln!(out, "\t@!%p0 bra L_{tag}_NOFWHT_{pass};");
        emit_warp_rademacher_sign_flip(out, "%r4", ["%f0", "%f1", "%f2", "%f3"], "%r10", "%r11");
        emit_warp_fwht128_inline(
            out,
            "%r4",
            ["%f0", "%f1", "%f2", "%f3"],
            ["%f4", "%f5", "%f6", "%f7"],
            ["%f8", "%f9", "%f10", "%f11"],
            ["%f12", "%f13", "%f14", "%f15"],
            "%r10",
            "%p1",
        );
        let _ = writeln!(
            out,
            "L_{tag}_NOFWHT_{pass}:\n\
             \t// Warp-wide min & max over all 128 elements\n\
             \tmin.f32 %f16, %f0, %f1;\n\
             \tmin.f32 %f17, %f2, %f3;\n\
             \tmin.f32 %f16, %f16, %f17;\n\
             \tmax.f32 %f18, %f0, %f1;\n\
             \tmax.f32 %f19, %f2, %f3;\n\
             \tmax.f32 %f18, %f18, %f19;"
        );
        emit_warp_reduce_op(out, "min.f32", "%f16", "%f20");
        emit_warp_reduce_op(out, "max.f32", "%f18", "%f20");
        let _ = writeln!(
            out,
            "\t// Compute f16-rounded scale and min so quantizer & dequantizer match identically\n\
             \tsub.f32 %f19, %f18, %f16;\n\
             \tmul.f32 %f19, %f19, {inv_levels_hex};\n\
             \tmax.f32 %f19, %f19, 0f358637bd; // max(scale, 1e-6f32)\n\
             \tcvt.rn.f16.f32 %h0, %f19;\n\
             \tcvt.rn.f16.f32 %h1, %f16;\n\
             \tcvt.f32.f16 %f21, %h0;\n\
             \tcvt.f32.f16 %f22, %h1;\n\
             \tmax.f32 %f21, %f21, 0f358637bd;\n\
             \trcp.rn.f32 %f23, %f21;\n\
             \t// Quantize 4 lane elements to integer levels in [0, levels]\n\
             \tsub.f32 %f4, %f0, %f22;\n\
             \tmul.f32 %f4, %f4, %f23;\n\
             \tmax.f32 %f4, %f4, 0f00000000;\n\
             \tmin.f32 %f4, %f4, {levels_hex};\n\
             \tcvt.rni.u32.f32 %r10, %f4;\n\
             \tsub.f32 %f5, %f1, %f22;\n\
             \tmul.f32 %f5, %f5, %f23;\n\
             \tmax.f32 %f5, %f5, 0f00000000;\n\
             \tmin.f32 %f5, %f5, {levels_hex};\n\
             \tcvt.rni.u32.f32 %r11, %f5;\n\
             \tsub.f32 %f6, %f2, %f22;\n\
             \tmul.f32 %f6, %f6, %f23;\n\
             \tmax.f32 %f6, %f6, 0f00000000;\n\
             \tmin.f32 %f6, %f6, {levels_hex};\n\
             \tcvt.rni.u32.f32 %r12, %f6;\n\
             \tsub.f32 %f7, %f3, %f22;\n\
             \tmul.f32 %f7, %f7, %f23;\n\
             \tmax.f32 %f7, %f7, 0f00000000;\n\
             \tmin.f32 %f7, %f7, {levels_hex};\n\
             \tcvt.rni.u32.f32 %r13, %f7;\n\
             \tshl.b32 %r11, %r11, {bit_shift_1};\n\
             \tshl.b32 %r12, %r12, {bit_shift_2};\n\
             \tshl.b32 %r13, %r13, {bit_shift_3};\n\
             \tor.b32 %r10, %r10, %r11;\n\
             \tor.b32 %r12, %r12, %r13;\n\
             \tor.b32 %r10, %r10, %r12;\n\
             \tadd.u64 %rd15, {q_rd}, %rd11;\n\
             \t{st_op} [%rd15], %r10;\n\
             \t@!%p2 bra L_{tag}_SKIPSM_{pass};\n\
             \tmov.b32 %r14, {{%h0, %h1}};\n\
             \tadd.u64 %rd15, {sm_rd}, %rd13;\n\
             \tst.global.u32 [%rd15], %r14;\n\
             L_{tag}_SKIPSM_{pass}:"
        );
    }
    let _ = writeln!(out, "\tret;\n}}");
}

/// Emit fused Paged FlashDecode GQA over `FWHT`-rotated `Q4_KV` (`is_q2 = false`) or `Q2_KV` (`is_q2 = true`).
///
/// Grid: `(n_q, 1, 1)`, Block: `(32, 1, 1)` (1 warp per query head, zero shared memory, zero barriers!).
/// Applies `FWHT` ONCE to `Q` at entry, walks active `page_ids[0..num_active_pages]` unpacking
/// `K` & `V` on-the-fly in registers with online softmax, optionally writes raw attention logits to
/// `p_scores_out`, and applies ONE final `FWHT` to `acc / l` before storing `p_out`!
fn emit_fwht_kv_paged_attn(out: &mut String, is_q2: bool) {
    let kname = if is_q2 {
        "strata_fwht_kv_paged_attn_q2"
    } else {
        "strata_fwht_kv_paged_attn_q4"
    };
    let tag = if is_q2 { "Q2A" } else { "Q4A" };
    let ld_op = if is_q2 {
        "ld.global.u8"
    } else {
        "ld.global.u16"
    };
    let slot_bytes_shift: u32 = if is_q2 { 5 } else { 6 }; // 32 B vs 64 B
    let lane_stride_shift: u32 = if is_q2 { 0 } else { 1 }; // 1 B vs 2 B
    let mask_val: u32 = if is_q2 { 3 } else { 15 };
    let sh1: u32 = if is_q2 { 2 } else { 4 };
    let sh2: u32 = if is_q2 { 4 } else { 8 };
    let sh3: u32 = if is_q2 { 6 } else { 12 };

    let _ = writeln!(
        out,
        ".visible .entry {kname}(\n\
         \t.param .u64 p_q,\n\
         \t.param .u64 p_k_q_pool,\n\
         \t.param .u64 p_v_q_pool,\n\
         \t.param .u64 p_k_sm_pool,\n\
         \t.param .u64 p_v_sm_pool,\n\
         \t.param .u64 p_page_ids,\n\
         \t.param .u64 p_page_lens,\n\
         \t.param .u64 p_out,\n\
         \t.param .u64 p_scores_out,\n\
         \t.param .u64 p_k_mean,\n\
         \t.param .u32 p_num_pages,\n\
         \t.param .u32 p_scores_stride,\n\
         \t.param .u32 p_n_q,\n\
         \t.param .u32 p_n_kv,\n\
         \t.param .f32 p_scale,\n\
         \t.param .u32 p_use_fwht\n\
         )\n\
         {{\n\
         \t.reg .pred %p<7>;\n\
         \t.reg .b16 %h<4>;\n\
         \t.reg .u32 %r<22>;\n\
         \t.reg .u64 %rd<23>;\n\
         \t.reg .f32 %f<33>;\n\
         \tld.param.u64 %rd0, [p_q];\n\
         \tld.param.u64 %rd1, [p_k_q_pool];\n\
         \tld.param.u64 %rd2, [p_v_q_pool];\n\
         \tld.param.u64 %rd3, [p_k_sm_pool];\n\
         \tld.param.u64 %rd4, [p_v_sm_pool];\n\
         \tld.param.u64 %rd5, [p_page_ids];\n\
         \tld.param.u64 %rd6, [p_page_lens];\n\
         \tld.param.u64 %rd7, [p_out];\n\
         \tld.param.u64 %rd8, [p_scores_out];\n\
         \tld.param.u64 %rd22, [p_k_mean];\n\
         \tld.param.u32 %r0, [p_num_pages];\n\
         \tld.param.u32 %r1, [p_scores_stride];\n\
         \tld.param.u32 %r2, [p_n_q];\n\
         \tld.param.u32 %r3, [p_n_kv];\n\
         \tld.param.f32 %f24, [p_scale];\n\
         \tld.param.u32 %r4, [p_use_fwht];\n\
         \tmov.u32 %r5, %ctaid.x; // q_head\n\
         \tmov.u32 %r6, %tid.x;   // lane 0..31\n\
         \tdiv.u32 %r7, %r2, %r3; // gqa_ratio\n\
         \tdiv.u32 %r8, %r5, %r7; // kv_head\n\
         \tsetp.ne.u32 %p0, %r4, 0;\n\
         \tsetp.eq.u32 %p2, %r6, 0;\n\
         \tsetp.ne.u64 %p3, %rd8, 0;\n\
         \tsetp.ne.u64 %p6, %rd22, 0;\n\
         \t// Load Q[q_head, lane*4 .. +4]\n\
         \tshl.b32 %r9, %r5, 7;\n\
         \tshl.b32 %r10, %r6, 2;\n\
         \tadd.u32 %r9, %r9, %r10;\n\
         \tmul.wide.u32 %rd9, %r9, 4;\n\
         \tadd.u64 %rd10, %rd0, %rd9;\n\
         \tld.global.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd10];\n\
         \t// Optional exact K-mean dot product (q . k_mean) * scale (ONCE per query head!)\n\
         \tmov.f32 %f31, 0f00000000;\n\
         \t@!%p6 bra L_{tag}_NO_KMEAN;\n\
         \tshl.b32 %r11, %r8, 7;\n\
         \tadd.u32 %r11, %r11, %r10;\n\
         \tmul.wide.u32 %rd10, %r11, 4;\n\
         \tadd.u64 %rd10, %rd22, %rd10;\n\
         \tld.global.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd10];\n\
         \tmul.f32 %f31, %f0, %f4;\n\
         \tfma.rn.f32 %f31, %f1, %f5, %f31;\n\
         \tfma.rn.f32 %f31, %f2, %f6, %f31;\n\
         \tfma.rn.f32 %f31, %f3, %f7, %f31;"
    );
    emit_warp_reduce_op(out, "add.f32", "%f31", "%f32");
    let _ = writeln!(
        out,
        "\tmul.f32 %f31, %f31, %f24;\n\
         L_{tag}_NO_KMEAN:\n\
         \t@!%p0 bra L_{tag}_Q_NOFWHT;"
    );
    emit_warp_rademacher_sign_flip(out, "%r6", ["%f0", "%f1", "%f2", "%f3"], "%r11", "%r12");
    emit_warp_fwht128_inline(
        out,
        "%r6",
        ["%f0", "%f1", "%f2", "%f3"],
        ["%f4", "%f5", "%f6", "%f7"],
        ["%f8", "%f9", "%f10", "%f11"],
        ["%f12", "%f13", "%f14", "%f15"],
        "%r11",
        "%p1",
    );
    let _ = writeln!(
        out,
        "L_{tag}_Q_NOFWHT:\n\
         \t// Online softmax accumulators: acc=[f4..f7], m=f25, l=f26\n\
         \tmov.f32 %f4, 0f00000000;\n\
         \tmov.f32 %f5, 0f00000000;\n\
         \tmov.f32 %f6, 0f00000000;\n\
         \tmov.f32 %f7, 0f00000000;\n\
         \tmov.f32 %f25, 0fff7fffff;\n\
         \tmov.f32 %f26, 0f00000000;\n\
         \t// Precompute lane byte offset inside a slot and scores row base\n\
         \tcvt.u64.u32 %rd11, %r6;\n\
         \tshl.b64 %rd11, %rd11, {lane_stride_shift};\n\
         \tmul.wide.u32 %rd12, %r5, %r1;\n\
         \tshl.b64 %rd12, %rd12, 2;\n\
         \tadd.u64 %rd12, %rd8, %rd12;\n\
         \tmov.u32 %r12, 0; // p_idx = 0..num_pages\n\
         \tmov.u32 %r13, 0; // linear active token counter\n\
         L_{tag}_PAGE_LOOP:\n\
         \tsetp.ge.u32 %p4, %r12, %r0;\n\
         \t@%p4 bra L_{tag}_FINALIZE;\n\
         \tmul.wide.u32 %rd13, %r12, 4;\n\
         \tadd.u64 %rd14, %rd5, %rd13;\n\
         \tld.global.u32 %r14, [%rd14]; // page_id\n\
         \tadd.u64 %rd14, %rd6, %rd13;\n\
         \tld.global.u32 %r15, [%rd14]; // valid_len (1..16)\n\
         \t// base_slot_idx = (page_id * n_kv + kv_head) * 16\n\
         \tmad.lo.u32 %r16, %r14, %r3, %r8;\n\
         \tshl.b32 %r16, %r16, 4;\n\
         \tmov.u32 %r17, 0; // s = 0..valid_len\n\
         L_{tag}_SLOT_LOOP:\n\
         \tsetp.ge.u32 %p5, %r17, %r15;\n\
         \t@%p5 bra L_{tag}_NEXT_PAGE;\n\
         \tadd.u32 %r18, %r16, %r17; // slot_linear_idx\n\
         \tcvt.u64.u32 %rd15, %r18;\n\
         \tshl.b64 %rd16, %rd15, {slot_bytes_shift};\n\
         \tadd.u64 %rd16, %rd16, %rd11;\n\
         \tshl.b64 %rd17, %rd15, 2;\n\
         \t// Load K scale/min & packed K nibbles/crumbs\n\
         \tadd.u64 %rd18, %rd3, %rd17;\n\
         \tld.global.u32 %r19, [%rd18];\n\
         \tmov.b32 {{%h0, %h1}}, %r19;\n\
         \tcvt.f32.f16 %f8, %h0;  // k_scale\n\
         \tcvt.f32.f16 %f9, %h1;  // k_min\n\
         \tadd.u64 %rd18, %rd1, %rd16;\n\
         \t{ld_op} %r20, [%rd18];\n\
         \tand.b32 %r21, %r20, {mask_val};\n\
         \tcvt.rn.f32.u32 %f10, %r21;\n\
         \tfma.rn.f32 %f10, %f10, %f8, %f9;\n\
         \tshr.u32 %r21, %r20, {sh1};\n\
         \tand.b32 %r21, %r21, {mask_val};\n\
         \tcvt.rn.f32.u32 %f11, %r21;\n\
         \tfma.rn.f32 %f11, %f11, %f8, %f9;\n\
         \tshr.u32 %r21, %r20, {sh2};\n\
         \tand.b32 %r21, %r21, {mask_val};\n\
         \tcvt.rn.f32.u32 %f12, %r21;\n\
         \tfma.rn.f32 %f12, %f12, %f8, %f9;\n\
         \tshr.u32 %r21, %r20, {sh3};\n\
         \tand.b32 %r21, %r21, {mask_val};\n\
         \tcvt.rn.f32.u32 %f13, %r21;\n\
         \tfma.rn.f32 %f13, %f13, %f8, %f9;\n\
         \t// Dot product q' . k_hat'\n\
         \tmul.f32 %f14, %f0, %f10;\n\
         \tfma.rn.f32 %f14, %f1, %f11, %f14;\n\
         \tfma.rn.f32 %f14, %f2, %f12, %f14;\n\
         \tfma.rn.f32 %f14, %f3, %f13, %f14;"
    );
    emit_warp_reduce_op(out, "add.f32", "%f14", "%f15");
    let _ = writeln!(
        out,
        "\tfma.rn.f32 %f14, %f14, %f24, %f31; // scaled logit + exact (q . k_mean) * scale\n\
         \t// Optionally store raw logit for direct GPU MSE audit\n\
         \t@!%p3 bra L_{tag}_SKIP_SCORE;\n\
         \t@!%p2 bra L_{tag}_SKIP_SCORE;\n\
         \tmul.wide.u32 %rd19, %r13, 4;\n\
         \tadd.u64 %rd19, %rd12, %rd19;\n\
         \tst.global.f32 [%rd19], %f14;\n\
         L_{tag}_SKIP_SCORE:\n\
         \t// Online softmax update\n\
         \tmax.f32 %f27, %f25, %f14; // m_new\n\
         \tsub.f32 %f28, %f25, %f27;\n\
         \tmul.f32 %f28, %f28, 0f3fb8aa3b; // * log2(e)\n\
         \tex2.approx.f32 %f28, %f28;      // alpha = exp(m_old - m_new)\n\
         \tsub.f32 %f29, %f14, %f27;\n\
         \tmul.f32 %f29, %f29, 0f3fb8aa3b;\n\
         \tex2.approx.f32 %f29, %f29;      // w = exp(score - m_new)\n\
         \tfma.rn.f32 %f26, %f26, %f28, %f29; // l_new = l_old * alpha + w\n\
         \tmov.f32 %f25, %f27;\n\
         \t// Load V scale/min & packed V nibbles/crumbs\n\
         \tadd.u64 %rd18, %rd4, %rd17;\n\
         \tld.global.u32 %r19, [%rd18];\n\
         \tmov.b32 {{%h2, %h3}}, %r19;\n\
         \tcvt.f32.f16 %f8, %h2;  // v_scale\n\
         \tcvt.f32.f16 %f9, %h3;  // v_min\n\
         \tadd.u64 %rd18, %rd2, %rd16;\n\
         \t{ld_op} %r20, [%rd18];\n\
         \tand.b32 %r21, %r20, {mask_val};\n\
         \tcvt.rn.f32.u32 %f10, %r21;\n\
         \tfma.rn.f32 %f10, %f10, %f8, %f9;\n\
         \tshr.u32 %r21, %r20, {sh1};\n\
         \tand.b32 %r21, %r21, {mask_val};\n\
         \tcvt.rn.f32.u32 %f11, %r21;\n\
         \tfma.rn.f32 %f11, %f11, %f8, %f9;\n\
         \tshr.u32 %r21, %r20, {sh2};\n\
         \tand.b32 %r21, %r21, {mask_val};\n\
         \tcvt.rn.f32.u32 %f12, %r21;\n\
         \tfma.rn.f32 %f12, %f12, %f8, %f9;\n\
         \tshr.u32 %r21, %r20, {sh3};\n\
         \tand.b32 %r21, %r21, {mask_val};\n\
         \tcvt.rn.f32.u32 %f13, %r21;\n\
         \tfma.rn.f32 %f13, %f13, %f8, %f9;\n\
         \t// acc = acc * alpha + w * v_hat'\n\
         \tmul.f32 %f4, %f4, %f28;\n\
         \tfma.rn.f32 %f4, %f29, %f10, %f4;\n\
         \tmul.f32 %f5, %f5, %f28;\n\
         \tfma.rn.f32 %f5, %f29, %f11, %f5;\n\
         \tmul.f32 %f6, %f6, %f28;\n\
         \tfma.rn.f32 %f6, %f29, %f12, %f6;\n\
         \tmul.f32 %f7, %f7, %f28;\n\
         \tfma.rn.f32 %f7, %f29, %f13, %f7;\n\
         \tadd.u32 %r17, %r17, 1;\n\
         \tadd.u32 %r13, %r13, 1;\n\
         \tbra L_{tag}_SLOT_LOOP;\n\
         L_{tag}_NEXT_PAGE:\n\
         \tadd.u32 %r12, %r12, 1;\n\
         \tbra L_{tag}_PAGE_LOOP;\n\
         L_{tag}_FINALIZE:\n\
         \t// Normalize by l and apply ONE inverse FWHT (H^2 = I) to recover exact unrotated output!\n\
         \tmax.f32 %f26, %f26, 0f2edbe6ff;\n\
         \trcp.rn.f32 %f30, %f26;\n\
         \tmul.f32 %f4, %f4, %f30;\n\
         \tmul.f32 %f5, %f5, %f30;\n\
         \tmul.f32 %f6, %f6, %f30;\n\
         \tmul.f32 %f7, %f7, %f30;\n\
         \t@!%p0 bra L_{tag}_OUT_NOFWHT;"
    );
    emit_warp_fwht128_inline(
        out,
        "%r6",
        ["%f4", "%f5", "%f6", "%f7"],
        ["%f8", "%f9", "%f10", "%f11"],
        ["%f12", "%f13", "%f14", "%f15"],
        ["%f16", "%f17", "%f18", "%f19"],
        "%r11",
        "%p1",
    );
    emit_warp_rademacher_sign_flip(out, "%r6", ["%f4", "%f5", "%f6", "%f7"], "%r11", "%r12");
    let _ = writeln!(
        out,
        "L_{tag}_OUT_NOFWHT:\n\
         \tadd.u64 %rd20, %rd7, %rd9;\n\
         \tst.global.v4.f32 [%rd20], {{%f4, %f5, %f6, %f7}};\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_kv_page_summary_score`: GPU scoring over up to 1,000,000+ tokens (`65,536+` pages)
/// from compact **16-byte per-page Key bounding-box summaries** permanently resident in GPU VRAM.
///
/// Summary layout (16 bytes = `4 x u32` per `(page_idx, kv_head)`):
/// - `w0`: bits `0..31`  -> sign bits of FWHT box-center `c_d = 0.5*(lo_d + hi_d)` for dims `0..31`
/// - `w1`: bits `0..31`  -> sign bits for dims `32..63`
/// - `w2`: bits `0..31`  -> sign bits for dims `64..95`
/// - `w3` bits `0..15`   -> sign bits for dims `96..111` (112/128 = 87.5% of uniform FWHT energy!)
/// - `w3` bits `16..23`  -> `E5M3` (`f16_bits >> 7`) `center_scale = mean(|c_d|)`
/// - `w3` bits `24..31`  -> `E5M3` (`f16_bits >> 7`) `box_halfwidth = mean(0.5*(hi_d - lo_d))`
///
/// Grid: `(num_pages.div_ceil(256), n_q, 1)`, Block: `(256, 1, 1)`.
fn emit_kv_page_summary_score(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_kv_page_summary_score(\n\
         \t.param .u64 p_q,\n\
         \t.param .u64 p_summaries,\n\
         \t.param .u64 p_scores,\n\
         \t.param .u32 p_num_pages,\n\
         \t.param .u32 p_n_q,\n\
         \t.param .u32 p_n_kv,\n\
         \t.param .u32 p_use_fwht,\n\
         \t.param .f32 p_radius_weight\n\
         )\n\
         {{\n\
         \t.shared .align 16 .f32 sh_q[132];\n\
         \t.reg .pred %p<6>;\n\
         \t.reg .u16 %rh<4>;\n\
         \t.reg .b16 %h<4>;\n\
         \t.reg .u32 %r<20>;\n\
         \t.reg .u64 %rd<12>;\n\
         \t.reg .f32 %f<24>;\n\
         \tld.param.u64 %rd0, [p_q];\n\
         \tld.param.u64 %rd1, [p_summaries];\n\
         \tld.param.u64 %rd2, [p_scores];\n\
         \tld.param.u32 %r0, [p_num_pages];\n\
         \tld.param.u32 %r1, [p_n_q];\n\
         \tld.param.u32 %r2, [p_n_kv];\n\
         \tld.param.u32 %r3, [p_use_fwht];\n\
         \tld.param.f32 %f20, [p_radius_weight];\n\
         \tmov.u32 %r4, %tid.x;   // 0..255\n\
         \tmov.u32 %r5, %ctaid.y; // q_head\n\
         \tmov.u32 %r6, %ctaid.x; // page_tile\n\
         \tdiv.u32 %r7, %r1, %r2; // gqa_ratio\n\
         \tdiv.u32 %r8, %r5, %r7; // kv_head\n\
         \t// Warp 0 loads Q[q_head, 0..128], optionally applies FWHT, writes sh_q[0..128] & sh_q[128]=sum(|q'[0..112]|)\n\
         \tsetp.lt.u32 %p0, %r4, 32;\n\
         \t@!%p0 bra L_SUM_SYNC;\n\
         \tshl.b32 %r9, %r5, 7;\n\
         \tshl.b32 %r10, %r4, 2;\n\
         \tadd.u32 %r9, %r9, %r10;\n\
         \tmul.wide.u32 %rd3, %r9, 4;\n\
         \tadd.u64 %rd3, %rd0, %rd3;\n\
         \tld.global.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd3];\n\
         \tsetp.ne.u32 %p1, %r3, 0;\n\
         \t@!%p1 bra L_SUM_Q_NOFWHT;"
    );
    emit_warp_rademacher_sign_flip(out, "%r4", ["%f0", "%f1", "%f2", "%f3"], "%r11", "%r12");
    emit_warp_fwht128_inline(
        out,
        "%r4",
        ["%f0", "%f1", "%f2", "%f3"],
        ["%f4", "%f5", "%f6", "%f7"],
        ["%f8", "%f9", "%f10", "%f11"],
        ["%f12", "%f13", "%f14", "%f15"],
        "%r11",
        "%p2",
    );
    let _ = writeln!(
        out,
        "L_SUM_Q_NOFWHT:\n\
         \tshl.b32 %r11, %r4, 4; // lane * 16 bytes\n\
         \tmov.u32 %r12, sh_q;\n\
         \tadd.u32 %r12, %r12, %r11;\n\
         \tst.shared.v4.f32 [%r12], {{%f0, %f1, %f2, %f3}};\n\
         \t// Compute sum(|q'[0..112]|): only lanes 0..27 contribute (28 * 4 = 112 dims)\n\
         \tmov.f32 %f16, 0f00000000;\n\
         \tsetp.lt.u32 %p2, %r4, 28;\n\
         \t@!%p2 bra L_SUM_ABS_RED;\n\
         \tabs.f32 %f4, %f0;\n\
         \tabs.f32 %f5, %f1;\n\
         \tabs.f32 %f6, %f2;\n\
         \tabs.f32 %f7, %f3;\n\
         \tadd.f32 %f16, %f4, %f5;\n\
         \tadd.f32 %f16, %f16, %f6;\n\
         \tadd.f32 %f16, %f16, %f7;\n\
         L_SUM_ABS_RED:"
    );
    emit_warp_reduce_op(out, "add.f32", "%f16", "%f17");
    let _ = writeln!(
        out,
        "\tsetp.eq.u32 %p2, %r4, 0;\n\
         \t@!%p2 bra L_SUM_SYNC;\n\
         \tmov.u32 %r12, sh_q;\n\
         \tst.shared.f32 [%r12 + 512], %f16;\n\
         L_SUM_SYNC:\n\
         \tbar.sync 0;\n\
         \t// Each thread scores 1 page\n\
         \tshl.b32 %r9, %r6, 8;\n\
         \tadd.u32 %r9, %r9, %r4; // page_idx\n\
         \tsetp.ge.u32 %p3, %r9, %r0;\n\
         \t@%p3 bra L_SUM_DONE;\n\
         \t// Summary offset = (page_idx * n_kv + kv_head) * 16 bytes\n\
         \tmad.lo.u32 %r10, %r9, %r2, %r8;\n\
         \tcvt.u64.u32 %rd4, %r10;\n\
         \tshl.b64 %rd4, %rd4, 4;\n\
         \tadd.u64 %rd4, %rd1, %rd4;\n\
         \tld.global.v4.u32 {{%r11, %r12, %r13, %r14}}, [%rd4];\n\
         \t// Unpack E5M3 center_scale (bits 16..23) and box_halfwidth (bits 24..31)\n\
         \tshr.u32 %r15, %r14, 16;\n\
         \tand.b32 %r15, %r15, 255;\n\
         \tshl.b32 %r15, %r15, 7;\n\
         \tcvt.u16.u32 %rh0, %r15;\n\
         \tmov.b16 %h0, %rh0;\n\
         \tcvt.f32.f16 %f18, %h0; // center_scale\n\
         \tshr.u32 %r15, %r14, 24;\n\
         \tand.b32 %r15, %r15, 255;\n\
         \tshl.b32 %r15, %r15, 7;\n\
         \tcvt.u16.u32 %rh1, %r15;\n\
         \tmov.b16 %h1, %rh1;\n\
         \tcvt.f32.f16 %f19, %h1; // box_halfwidth\n\
         \tmov.f32 %f21, 0f00000000; // dir_dot\n\
         \tmov.u32 %r16, sh_q;"
    );

    // Loop over the 4 words (32 + 32 + 32 + 16 = 112 dims) cleanly via compact inner loops
    // so PTX size stays tiny and register pressure stays < 28 regs (0 spills!).
    for (w_idx, w_reg, bit_count, base_dim) in [
        (0usize, "%r11", 32u32, 0u32),
        (1usize, "%r12", 32u32, 32u32),
        (2usize, "%r13", 32u32, 64u32),
        (3usize, "%r14", 16u32, 96u32),
    ] {
        let base_off = base_dim * 4;
        let _ = writeln!(
            out,
            "\tmov.u32 %r17, 0;\n\
             \tmov.u32 %r18, {w_reg};\n\
             L_SUM_W{w_idx}:\n\
             \tsetp.ge.u32 %p4, %r17, {bit_count};\n\
             \t@%p4 bra L_SUM_W{w_idx}_END;\n\
             \tshl.b32 %r19, %r17, 2;\n\
             \tadd.u32 %r19, %r19, {base_off};\n\
             \tadd.u32 %r19, %r19, %r16;\n\
             \tld.shared.f32 %f0, [%r19];\n\
             \tand.b32 %r15, %r18, 1;\n\
             \tsetp.ne.u32 %p5, %r15, 0;\n\
             \tneg.f32 %f1, %f0;\n\
             \tselp.f32 %f2, %f0, %f1, %p5;\n\
             \tadd.f32 %f21, %f21, %f2;\n\
             \tshr.u32 %r18, %r18, 1;\n\
             \tadd.u32 %r17, %r17, 1;\n\
             \tbra L_SUM_W{w_idx};\n\
             L_SUM_W{w_idx}_END:"
        );
    }

    let _ = writeln!(
        out,
        "\tld.shared.f32 %f22, [%r16 + 512]; // q_abs_sum\n\
         \tmul.f32 %f21, %f21, %f18;         // dir_dot * center_scale\n\
         \tmul.f32 %f22, %f22, %f19;         // q_abs_sum * box_halfwidth\n\
         \tfma.rn.f32 %f21, %f20, %f22, %f21;\n\
         \tmul.f32 %f21, %f21, 0f3db504f3;   // * 1/sqrt(128)\n\
         \tmad.lo.u32 %r10, %r5, %r0, %r9;\n\
         \tmul.wide.u32 %rd5, %r10, 4;\n\
         \tadd.u64 %rd5, %rd2, %rd5;\n\
         \tst.global.f32 [%rd5], %f21;\n\
         L_SUM_DONE:\n\
         \tret;\n\
         }}"
    );
}
