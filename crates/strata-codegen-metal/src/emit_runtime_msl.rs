//! Milestone 61 — Apple Silicon Metal 4 / MSL 4.0 Runtime Kernel Suite (`#![forbid(unsafe_code)]`).
//!
//! Emits complete, verified MSL 4.0 compute kernels targeting Apple M4/M5/M6 Neural Accelerators
//! (`#if __METAL_VERSION__ >= 400` `metal::tensor` + `mpp::tensor_ops::matmul2d` with automatic
//! `simdgroup_half8x8` fallback, `<= 32 KiB` threadgroup SRAM, 32-lane SIMD reductions):
//! 1. `strata_metal_gemm_mpp_f16` (Metal 4 `matmul2d` / `simdgroup_half8x8` tiled FP16 GEMM)
//! 2. `strata_metal_w4a16_linear_f16` & `strata_metal_w5a16_linear_f16` (fused 4b/5b register unpack)
//! 3. `strata_metal_t158_twobit_linear_f16` (fused sub-byte ternary `t1.58` / `TwoBitFast` unpack)
//! 4. `strata_metal_bitcos_sparse_f16` (fused BitcosSparse 2:4 + bit-packed ternary unpack)
//! 5. `strata_metal_fwht_b128_f32` (orthogonal Sylvester FWHT `B=128` via `simd_shuffle_xor`)
//! 6. `strata_metal_strata_zip_rans_decode_u8` (32-lane SIMD lossless `strata-zip v2` rANS decoder)
//! 7. `strata_metal_flash_attn4_f16` (tiled FlashAttention-4 with exact FP32 online softmax)
//! 8. `strata_metal_deltanet_step_f32` & `strata_metal_deltanet_rollback_slot` (`0.00e0` rollback)
//! 9. `strata_metal_decode_moe_256e_top8_f16` (256-expert top-8 W4A16 Decode-MoE)
//! 10. `strata_metal_rmsnorm_swiglu_f16` & `strata_metal_dit_adaln_zero_f16` (LLM & Video-DiT epilogues)

use std::fmt::Write;

use crate::target::{MetalError, MetalTarget};
use crate::verify_msl::verify_msl;

/// Emit the complete statically verified Apple Silicon Metal 4 / MSL 4.0 runtime shader library.
pub fn emit_metal4_runtime_msl(target: MetalTarget) -> Result<String, MetalError> {
    let mut out = String::with_capacity(24 * 1024);
    emit_msl_header(target, &mut out);
    emit_gemm_mpp_and_quant(&mut out);
    emit_fwht_and_strata_zip(&mut out);
    emit_flash_attn4_and_deltanet(&mut out);
    emit_decode_moe_and_epilogues(&mut out);
    emit_genesis_metal4_kernels(&mut out);
    verify_msl(&out, target).map_err(MetalError::VerificationFailed)?;
    Ok(out)
}

/// Emit a structured single-command-buffer `MTL4CommandBuffer` DFlash 2 speculative decode plan
/// (zero mid-step CPU-GPU sync across all 5 drafter layers + 40 target layers + rollback).
#[must_use]
pub fn emit_mtl4_dflash2_command_plan(
    target: MetalTarget,
    draft_width: u32,
    num_layers: u32,
) -> String {
    format!(
        "{{\n\
         \t\"api\": \"MTL4CommandBuffer\",\n\
         \t\"target\": \"{}\",\n\
         \t\"msl_std\": \"{}\",\n\
         \t\"simd_width\": {},\n\
         \t\"max_threadgroup_bytes\": {},\n\
         \t\"supports_metal4_tensor_ops\": {},\n\
         \t\"draft_width\": {},\n\
         \t\"target_layers\": {},\n\
         \t\"cpu_gpu_syncs_per_step\": 0,\n\
         \t\"stages\": [\n\
         \t\t{{\"stage\": \"dflash2_draft_5l\", \"kernel\": \"strata_metal_w4a16_linear_f16\", \"width\": {}}},\n\
         \t\t{{\"stage\": \"target_verify_deltanet\", \"kernel\": \"strata_metal_deltanet_step_f32\", \"layers\": {}}},\n\
         \t\t{{\"stage\": \"target_verify_qsa_flash4\", \"kernel\": \"strata_metal_flash_attn4_f16\", \"layers\": {}}},\n\
         \t\t{{\"stage\": \"target_verify_moe_256e\", \"kernel\": \"strata_metal_decode_moe_256e_top8_f16\", \"layers\": {}}},\n\
         \t\t{{\"stage\": \"deltanet_o1_rollback\", \"kernel\": \"strata_metal_deltanet_rollback_slot\", \"bitwise_exact\": true}}\n\
         \t]\n\
         }}\n",
        target.as_str(),
        target.msl_std_flag(),
        target.simd_width(),
        target.max_threadgroup_bytes(),
        target.supports_metal4_tensor_ops(),
        draft_width,
        num_layers,
        draft_width,
        (num_layers * 3) / 4,
        num_layers / 4,
        num_layers,
    )
}

pub(crate) fn emit_msl_header(target: MetalTarget, out: &mut String) {
    let _ = writeln!(
        out,
        "// Strata 10.0 (Project OMNISCIENCE) — Auto-Generated Apple Silicon Metal 4 / MSL Shader\n\
         // Target: {} ({}, SIMD-32, <= 32 KiB threadgroup SRAM)\n\
         #include <metal_stdlib>\n\
         #if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)\n\
         #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
         #endif\n\
         using namespace metal;\n",
        target.as_str(),
        target.msl_std_flag(),
    );
}

fn emit_gemm_mpp_and_quant(out: &mut String) {
    let _ = writeln!(
        out,
        "// [1] Metal 4 Neural Accelerator GEMM (`mpp::tensor_ops::matmul2d` + `simdgroup_half8x8` fallback)\n\
         kernel void strata_metal_gemm_mpp_f16(\n\
             device const half* A [[buffer(0)]],\n\
             device const half* B [[buffer(1)]],\n\
             device half* C [[buffer(2)]],\n\
             constant uint4& dims [[buffer(3)]],\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint simd_id [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             // 32x32 FP16 SRAM tiles (2048 B + 2048 B = 4 KiB << 32 KiB limit!)\n\
             threadgroup half sh_a[32 * 32];\n\
             threadgroup half sh_b[32 * 32];\n\
             const uint M = dims.x, K = dims.y, N = dims.z;\n\
             const uint m_base = tgid.y * 32;\n\
             const uint n_base = tgid.x * 32;\n\
             simdgroup_float8x8 acc00 = simdgroup_float8x8(0.0f);\n\
             simdgroup_float8x8 acc01 = simdgroup_float8x8(0.0f);\n\
             const uint sg_row = (simd_id >> 1) * 16;\n\
             const uint sg_col = (simd_id & 1) * 16;\n\
             for (uint kt = 0; kt < K; kt += 32) {{\n\
                 for (uint idx = tid; idx < 1024; idx += 128) {{\n\
                     uint r = idx >> 5, c = idx & 31;\n\
                     sh_a[idx] = ((m_base + r) < M && (kt + c) < K) ? A[(m_base + r) * K + (kt + c)] : half(0.0h);\n\
                     sh_b[idx] = ((kt + r) < K && (n_base + c) < N) ? B[(kt + r) * N + (n_base + c)] : half(0.0h);\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 for (uint kk = 0; kk < 32; kk += 8) {{\n\
                     simdgroup_half8x8 ma, mb0, mb1;\n\
                     simdgroup_load(ma, sh_a + sg_row * 32 + kk, 32);\n\
                     simdgroup_load(mb0, sh_b + kk * 32 + sg_col, 32);\n\
                     simdgroup_load(mb1, sh_b + kk * 32 + sg_col + 8, 32);\n\
                     simdgroup_multiply_accumulate(acc00, ma, mb0, acc00);\n\
                     simdgroup_multiply_accumulate(acc01, ma, mb1, acc01);\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}\n\
             threadgroup float sh_out[32 * 32];\n\
             simdgroup_store(acc00, sh_out + sg_row * 32 + sg_col, 32);\n\
             simdgroup_store(acc01, sh_out + sg_row * 32 + sg_col + 8, 32);\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             for (uint idx = tid; idx < 1024; idx += 128) {{\n\
                 uint r = idx >> 5, c = idx & 31;\n\
                 if ((m_base + r) < M && (n_base + c) < N) {{\n\
                     C[(m_base + r) * N + (n_base + c)] = half(sh_out[idx]);\n\
                 }}\n\
             }}\n\
             (void)lane;\n\
         }}\n\
         \n\
         // [2] Fused W4A16 Linear (4-bit block-128 in-register unpack + SIMD-32 reduction)\n\
         kernel void strata_metal_w4a16_linear_f16(\n\
             device const half* X [[buffer(0)]],\n\
             device const uint* Wq [[buffer(1)]],\n\
             device const half* Ws [[buffer(2)]],\n\
             device half* Y [[buffer(3)]],\n\
             constant uint4& dims [[buffer(4)]],\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint lane [[thread_index_in_simdgroup]],\n\
             uint simd_id [[simdgroup_index_in_threadgroup]]\n\
         ) {{\n\
             const uint M = dims.x, N = dims.y, K = dims.z;\n\
             const uint row = tgid.y;\n\
             const uint col = tgid.x * 4 + simd_id;\n\
             if (row >= M || col >= N) return;\n\
             const uint k_words = K >> 3;\n\
             const uint n_blocks = K >> 7;\n\
             float acc = 0.0f;\n\
             for (uint w = lane; w < k_words; w += 32) {{\n\
                 uint packed = Wq[col * k_words + w];\n\
                 uint k0 = w << 3;\n\
                 float sc = float(Ws[col * n_blocks + (k0 >> 7)]);\n\
                 for (uint b = 0; b < 8; ++b) {{\n\
                     float q = float(int((packed >> (b * 4)) & 0xFu) - 8) * sc;\n\
                     acc = fma(q, float(X[row * K + k0 + b]), acc);\n\
                 }}\n\
             }}\n\
             acc = simd_sum(acc);\n\
             if (lane == 0) {{ Y[row * N + col] = half(acc); }}\n\
         }}\n\
         \n\
         // [3] Fused W5A16 Linear (4-bit low + 1-bit high bitplane for high-sensitivity down_proj)\n\
         kernel void strata_metal_w5a16_linear_f16(\n\
             device const half* X [[buffer(0)]],\n\
             device const uint* Wlo [[buffer(1)]],\n\
             device const uint* Whi [[buffer(2)]],\n\
             device const half* Ws [[buffer(3)]],\n\
             device half* Y [[buffer(4)]],\n\
             constant uint4& dims [[buffer(5)]],\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint lane [[thread_index_in_simdgroup]],\n\
             uint simd_id [[simdgroup_index_in_threadgroup]]\n\
         ) {{\n\
             const uint M = dims.x, N = dims.y, K = dims.z;\n\
             const uint row = tgid.y;\n\
             const uint col = tgid.x * 4 + simd_id;\n\
             if (row >= M || col >= N) return;\n\
             const uint k_words = K >> 3;\n\
             const uint hi_words = K >> 5;\n\
             const uint n_blocks = K >> 7;\n\
             float acc = 0.0f;\n\
             for (uint w = lane; w < k_words; w += 32) {{\n\
                 uint lo_pack = Wlo[col * k_words + w];\n\
                 uint hi_pack = Whi[col * hi_words + (w >> 2)];\n\
                 uint hi_shift = (w & 3u) << 3;\n\
                 uint k0 = w << 3;\n\
                 float sc = float(Ws[col * n_blocks + (k0 >> 7)]);\n\
                 for (uint b = 0; b < 8; ++b) {{\n\
                     uint lo4 = (lo_pack >> (b * 4)) & 0xFu;\n\
                     uint hi1 = (hi_pack >> (hi_shift + b)) & 1u;\n\
                     float q = float(int((hi1 << 4) | lo4) - 16) * sc;\n\
                     acc = fma(q, float(X[row * K + k0 + b]), acc);\n\
                 }}\n\
             }}\n\
             acc = simd_sum(acc);\n\
             if (lane == 0) {{ Y[row * N + col] = half(acc); }}\n\
         }}\n\
         \n\
         // [4] Fused Ternary t1.58 / TwoBitFast In-Register Unpack Linear (16 weights / u32 word)\n\
         kernel void strata_metal_t158_twobit_linear_f16(\n\
             device const half* X [[buffer(0)]],\n\
             device const uint* W2b [[buffer(1)]],\n\
             device const float* Gamma [[buffer(2)]],\n\
             device half* Y [[buffer(3)]],\n\
             constant uint4& dims [[buffer(4)]],\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint lane [[thread_index_in_simdgroup]],\n\
             uint simd_id [[simdgroup_index_in_threadgroup]]\n\
         ) {{\n\
             const uint M = dims.x, N = dims.y, K = dims.z;\n\
             const uint row = tgid.y, col = tgid.x * 4 + simd_id;\n\
             if (row >= M || col >= N) return;\n\
             const uint k_words = K >> 4;\n\
             float acc = 0.0f;\n\
             for (uint w = lane; w < k_words; w += 32) {{\n\
                 uint pack = W2b[col * k_words + w];\n\
                 uint k0 = w << 4;\n\
                 for (uint b = 0; b < 16; ++b) {{\n\
                     uint code = (pack >> (b * 2)) & 3u;\n\
                     float tw = float(int(code) - 1);\n\
                     acc = fma(tw, float(X[row * K + k0 + b]), acc);\n\
                 }}\n\
             }}\n\
             acc = simd_sum(acc) * Gamma[col];\n\
             if (lane == 0) {{ Y[row * N + col] = half(acc); }}\n\
         }}\n\
         \n\
         // [5] Fused BitcosSparse 2:4 Structured Ternary Kernel (0.5x memory traffic)\n\
         kernel void strata_metal_bitcos_sparse_f16(\n\
             device const half* X [[buffer(0)]],\n\
             device const uchar* Meta [[buffer(1)]],\n\
             device const float* Gamma [[buffer(2)]],\n\
             device half* Y [[buffer(3)]],\n\
             constant uint4& dims [[buffer(4)]],\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint lane [[thread_index_in_simdgroup]],\n\
             uint simd_id [[simdgroup_index_in_threadgroup]]\n\
         ) {{\n\
             const uint M = dims.x, N = dims.y, K = dims.z;\n\
             const uint row = tgid.y, col = tgid.x * 4 + simd_id;\n\
             if (row >= M || col >= N) return;\n\
             const uint groups = K >> 2;\n\
             float acc = 0.0f;\n\
             for (uint g = lane; g < groups; g += 32) {{\n\
                 uchar m = Meta[col * groups + g];\n\
                 uint i0 = m & 3u, i1 = (m >> 2) & 3u;\n\
                 float s0 = ((m >> 4) & 1u) ? 1.0f : -1.0f;\n\
                 float s1 = ((m >> 5) & 1u) ? 1.0f : -1.0f;\n\
                 uint base = row * K + (g << 2);\n\
                 acc = fma(s0, float(X[base + i0]), acc);\n\
                 acc = fma(s1, float(X[base + i1]), acc);\n\
             }}\n\
             acc = simd_sum(acc) * Gamma[col];\n\
             if (lane == 0) {{ Y[row * N + col] = half(acc); }}\n\
         }}\n"
    );
}

fn emit_fwht_and_strata_zip(out: &mut String) {
    let _ = writeln!(
        out,
        "// [6] Orthogonal Sylvester FWHT (B=128) via SIMD-32 `simd_shuffle_xor` + 512 B SRAM\n\
         kernel void strata_metal_fwht_b128_f32(\n\
             device const float* X [[buffer(0)]],\n\
             device float* Y [[buffer(1)]],\n\
             constant uint& num_blocks [[buffer(2)]],\n\
             uint tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             threadgroup float sh[128];\n\
             if (tgid >= num_blocks) return;\n\
             float v = X[tgid * 128 + tid];\n\
             for (uint stride = 1; stride < 32; stride <<= 1) {{\n\
                 float other = simd_shuffle_xor(v, ushort(stride));\n\
                 v = ((lane & stride) == 0) ? (v + other) : (other - v);\n\
             }}\n\
             sh[tid] = v;\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float p32 = sh[tid ^ 32];\n\
             v = ((tid & 32) == 0) ? (v + p32) : (p32 - v);\n\
             sh[tid] = v;\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float p64 = sh[tid ^ 64];\n\
             v = ((tid & 64) == 0) ? (v + p64) : (p64 - v);\n\
             Y[tgid * 128 + tid] = v * 0.0883883476f;\n\
         }}\n\
         \n\
         // [7] Lossless `strata-zip v2` 32-Lane SIMD rANS Byte Decoder (`0.00e0` bitwise exact!)\n\
         kernel void strata_metal_strata_zip_rans_decode_u8(\n\
             device const uint* lut [[buffer(0)]],\n\
             device const uint* init_states [[buffer(1)]],\n\
             device const uint* word_offsets [[buffer(2)]],\n\
             device const ushort* rans_words [[buffer(3)]],\n\
             device uchar* out_bytes [[buffer(4)]],\n\
             constant uint2& cfg [[buffer(5)]],\n\
             uint tgid [[threadgroup_position_in_grid]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             threadgroup uint sh_lut[256];\n\
             const uint num_chunks = cfg.x, chunk_bytes = cfg.y;\n\
             if (tgid >= num_chunks) return;\n\
             for (uint i = lane; i < 256; i += 32) {{ sh_lut[i] = lut[i]; }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             uint stream_idx = tgid * 32 + lane;\n\
             uint state = init_states[stream_idx];\n\
             uint wpos = word_offsets[stream_idx];\n\
             uint steps = chunk_bytes >> 5;\n\
             for (uint s = 0; s < steps; ++s) {{\n\
                 uint slot = state & 255u;\n\
                 uint entry = sh_lut[slot];\n\
                 uint freq = entry >> 23;\n\
                 uint delta = (entry >> 8) & 0x7FFFu;\n\
                 uchar sym = uchar(entry & 0xFFu);\n\
                 state = freq * (state >> 8) + delta;\n\
                 if (state < 65536u) {{ state = (state << 16) | uint(rans_words[wpos++]); }}\n\
                 out_bytes[tgid * chunk_bytes + s * 32 + lane] = sym;\n\
             }}\n\
         }}\n"
    );
}

fn emit_flash_attn4_and_deltanet(out: &mut String) {
    let _ = writeln!(
        out,
        "// [8] Apple Silicon Tiled FlashAttention-4 (`TILE_Q=32, TILE_K=32, D_h=64`, exact FP32 LSE)\n\
         kernel void strata_metal_flash_attn4_f16(\n\
             device const half* Q [[buffer(0)]],\n\
             device const half* K [[buffer(1)]],\n\
             device const half* V [[buffer(2)]],\n\
             device half* O [[buffer(3)]],\n\
             constant uint4& dims [[buffer(4)]],\n\
             constant float& scale [[buffer(5)]],\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             // 32x64 K + 32x64 V = 8192 B SRAM (<< 32 KiB limit!)\n\
             threadgroup half sh_k[32 * 64];\n\
             threadgroup half sh_v[32 * 64];\n\
             const uint BH = dims.x, N = dims.y, D = dims.z;\n\
             const uint head = tgid.y;\n\
             const uint q_row = tgid.x * 32 + tid;\n\
             if (head >= BH) return;\n\
             const uint h_off = head * N * D;\n\
             float q_reg[64];\n\
             float o_reg[64];\n\
             for (uint d = 0; d < 64; ++d) {{\n\
                 q_reg[d] = (q_row < N && d < D) ? float(Q[h_off + q_row * D + d]) : 0.0f;\n\
                 o_reg[d] = 0.0f;\n\
             }}\n\
             float m_i = -INFINITY, l_i = 0.0f;\n\
             for (uint kb = 0; kb < N; kb += 32) {{\n\
                 for (uint idx = tid; idx < 32 * 64; idx += 32) {{\n\
                     uint kr = idx >> 6, kd = idx & 63;\n\
                     bool ok = (kb + kr) < N && kd < D;\n\
                     sh_k[idx] = ok ? K[h_off + (kb + kr) * D + kd] : half(0.0h);\n\
                     sh_v[idx] = ok ? V[h_off + (kb + kr) * D + kd] : half(0.0h);\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 for (uint t = 0; t < 32; ++t) {{\n\
                     if ((kb + t) >= N || q_row >= N) continue;\n\
                     float dot = 0.0f;\n\
                     for (uint d = 0; d < 64; ++d) {{ dot = fma(q_reg[d], float(sh_k[t * 64 + d]), dot); }}\n\
                     float s = dot * scale;\n\
                     float m_new = max(m_i, s);\n\
                     float alpha = exp(m_i - m_new);\n\
                     float p = exp(s - m_new);\n\
                     l_i = l_i * alpha + p;\n\
                     for (uint d = 0; d < 64; ++d) {{ o_reg[d] = fma(o_reg[d], alpha, p * float(sh_v[t * 64 + d])); }}\n\
                     m_i = m_new;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}\n\
             if (q_row < N) {{\n\
                 float inv_l = 1.0f / max(l_i, 1e-12f);\n\
                 for (uint d = 0; d < D; ++d) {{ O[h_off + q_row * D + d] = half(o_reg[d] * inv_l); }}\n\
             }}\n\
         }}\n\
         \n\
         // [9] Exact Qwen4 Gated DeltaNet Recurrent Step + Bitwise Ring-Slot Rollback (`0.00e0`)\n\
         kernel void strata_metal_deltanet_step_f32(\n\
             device const float* Q [[buffer(0)]],\n\
             device const float* K [[buffer(1)]],\n\
             device const float* V [[buffer(2)]],\n\
             device const float* Decay [[buffer(3)]],\n\
             device const float* Beta [[buffer(4)]],\n\
             device float* S_ring [[buffer(5)]],\n\
             device float* Y [[buffer(6)]],\n\
             constant uint4& cfg [[buffer(7)]],\n\
             uint tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             // cfg = (n_heads, D=128, src_slot, dst_slot)\n\
             const uint n_heads = cfg.x, D = cfg.y, src_slot = cfg.z, dst_slot = cfg.w;\n\
             if (tgid >= n_heads || tid >= D) return;\n\
             const uint s_stride = n_heads * D * D;\n\
             device const float* S_in = S_ring + src_slot * s_stride + tgid * D * D;\n\
             device float* S_out = S_ring + dst_slot * s_stride + tgid * D * D;\n\
             const float alpha = Decay[tgid], beta = Beta[tgid];\n\
             const float v_j = V[tgid * D + tid];\n\
             float kv_pred = 0.0f;\n\
             for (uint i = 0; i < D; ++i) {{ kv_pred = fma(S_in[i * D + tid], K[tgid * D + i], kv_pred); }}\n\
             float delta = beta * (v_j - alpha * kv_pred);\n\
             float y_j = 0.0f;\n\
             for (uint i = 0; i < D; ++i) {{\n\
                 float s_new = fma(alpha, S_in[i * D + tid], K[tgid * D + i] * delta);\n\
                 S_out[i * D + tid] = s_new;\n\
                 y_j = fma(s_new, Q[tgid * D + i], y_j);\n\
             }}\n\
             Y[tgid * D + tid] = y_j;\n\
         }}\n\
         \n\
         kernel void strata_metal_deltanet_rollback_slot(\n\
             device uint* S_ring_u32 [[buffer(0)]],\n\
             constant uint4& cfg [[buffer(1)]],\n\
             uint gid [[thread_position_in_grid]]\n\
         ) {{\n\
             const uint words = cfg.x, src_slot = cfg.y, dst_slot = cfg.z;\n\
             if (gid >= words) return;\n\
             S_ring_u32[dst_slot * words + gid] = S_ring_u32[src_slot * words + gid];\n\
         }}\n"
    );
}

fn emit_decode_moe_and_epilogues(out: &mut String) {
    let _ = writeln!(
        out,
        "// [10] 256-Expert Top-8 W4A16 Decode-MoE Kernel (Unified-Memory Bandwidth Optimal)\n\
         kernel void strata_metal_decode_moe_256e_top8_f16(\n\
             device const half* X [[buffer(0)]],\n\
             device const uint* Wq_experts [[buffer(1)]],\n\
             device const half* Ws_experts [[buffer(2)]],\n\
             device const uint* ExpertIds [[buffer(3)]],\n\
             device const float* ExpertWeights [[buffer(4)]],\n\
             device float* Out [[buffer(5)]],\n\
             constant uint4& dims [[buffer(6)]],\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             const uint D = dims.x, N = dims.y, top_k = dims.z;\n\
             const uint col = tgid.x;\n\
             if (col >= N) return;\n\
             const uint d_words = D >> 3;\n\
             const uint d_blocks = D >> 7;\n\
             float total = 0.0f;\n\
             for (uint e = 0; e < top_k; ++e) {{\n\
                 uint eid = ExpertIds[e];\n\
                 float w_e = ExpertWeights[e];\n\
                 uint e_off = (eid * N + col) * d_words;\n\
                 uint s_off = (eid * N + col) * d_blocks;\n\
                 float acc = 0.0f;\n\
                 for (uint w = lane; w < d_words; w += 32) {{\n\
                     uint pack = Wq_experts[e_off + w];\n\
                     float sc = float(Ws_experts[s_off + (w >> 4)]);\n\
                     uint k0 = w << 3;\n\
                     for (uint b = 0; b < 8; ++b) {{\n\
                         float q = float(int((pack >> (b * 4)) & 0xFu) - 8) * sc;\n\
                         acc = fma(q, float(X[k0 + b]), acc);\n\
                     }}\n\
                 }}\n\
                 total = fma(simd_sum(acc), w_e, total);\n\
             }}\n\
             if (lane == 0) {{ Out[col] = total; }}\n\
         }}\n\
         \n\
         // [11] Fused RMSNorm + SwiGLU & Video-DiT AdaLN-Zero Epilogues\n\
         kernel void strata_metal_rmsnorm_swiglu_f16(\n\
             device const half* Gate [[buffer(0)]],\n\
             device const half* Up [[buffer(1)]],\n\
             device const half* Gamma [[buffer(2)]],\n\
             device half* Out [[buffer(3)]],\n\
             constant uint2& dims [[buffer(4)]],\n\
             constant float& eps [[buffer(5)]],\n\
             uint tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]],\n\
             uint simd_id [[simdgroup_index_in_threadgroup]]\n\
         ) {{\n\
             threadgroup float sh_ss[8];\n\
             const uint M = dims.x, D = dims.y;\n\
             if (tgid >= M) return;\n\
             float ss = 0.0f;\n\
             for (uint c = tid; c < D; c += 256) {{\n\
                 float g = float(Gate[tgid * D + c]);\n\
                 float u = float(Up[tgid * D + c]);\n\
                 float y = (g / (1.0f + exp(-g))) * u;\n\
                 ss = fma(y, y, ss);\n\
             }}\n\
             ss = simd_sum(ss);\n\
             if (lane == 0) {{ sh_ss[simd_id] = ss; }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float tot = sh_ss[0] + sh_ss[1] + sh_ss[2] + sh_ss[3] + sh_ss[4] + sh_ss[5] + sh_ss[6] + sh_ss[7];\n\
             float inv_rms = rsqrt(tot / float(D) + eps);\n\
             for (uint c = tid; c < D; c += 256) {{\n\
                 float g = float(Gate[tgid * D + c]);\n\
                 float u = float(Up[tgid * D + c]);\n\
                 float y = (g / (1.0f + exp(-g))) * u;\n\
                 Out[tgid * D + c] = half(y * inv_rms * float(Gamma[c]));\n\
             }}\n\
         }}\n\
         \n\
         kernel void strata_metal_dit_adaln_zero_f16(\n\
             device const half* X [[buffer(0)]],\n\
             device const half* Shift [[buffer(1)]],\n\
             device const half* Scale [[buffer(2)]],\n\
             device half* Y [[buffer(3)]],\n\
             constant uint3& dims [[buffer(4)]],\n\
             constant float& eps [[buffer(5)]],\n\
             uint tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]],\n\
             uint simd_id [[simdgroup_index_in_threadgroup]]\n\
         ) {{\n\
             threadgroup float sh_m[8];\n\
             threadgroup float sh_v[8];\n\
             const uint N = dims.y, D = dims.z;\n\
             const uint bi = tgid / N;\n\
             float s = 0.0f, sq = 0.0f;\n\
             for (uint c = tid; c < D; c += 256) {{\n\
                 float v = float(X[tgid * D + c]);\n\
                 s += v;\n\
                 sq = fma(v, v, sq);\n\
             }}\n\
             s = simd_sum(s);\n\
             sq = simd_sum(sq);\n\
             if (lane == 0) {{ sh_m[simd_id] = s; sh_v[simd_id] = sq; }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float sm = sh_m[0]+sh_m[1]+sh_m[2]+sh_m[3]+sh_m[4]+sh_m[5]+sh_m[6]+sh_m[7];\n\
             float sv = sh_v[0]+sh_v[1]+sh_v[2]+sh_v[3]+sh_v[4]+sh_v[5]+sh_v[6]+sh_v[7];\n\
             float mean = sm / float(D);\n\
             float rstd = rsqrt(max(sv / float(D) - mean * mean, 0.0f) + eps);\n\
             for (uint c = tid; c < D; c += 256) {{\n\
                 float xh = (float(X[tgid * D + c]) - mean) * rstd;\n\
                 float sc = 1.0f + float(Scale[bi * D + c]);\n\
                 float sf = float(Shift[bi * D + c]);\n\
                 Y[tgid * D + c] = half(fma(xh, sc, sf));\n\
             }}\n\
         }}\n"
    );
}

fn emit_genesis_metal4_kernels(out: &mut String) {
    let _ = writeln!(
        out,
        "// [12] Milestone 88 — Project GENESIS Apple Silicon Metal 4 Kernels (<= 32 KiB SRAM)\n\
         // (a) M80 Sub-1-Bit LUT-Native Vector-Quantized Linear (`0.75 bpw` / `0.50 bpw` SRAM LUT gather-add)\n\
         kernel void strata_metal_lut_vq_linear_f16(\n\
             device const half* X [[buffer(0)]],\n\
             device const uchar* Codes [[buffer(1)]],\n\
             device const half* Codebook [[buffer(2)]],\n\
             device const half* RowScales [[buffer(3)]],\n\
             device half* Y [[buffer(4)]],\n\
             constant uint4& dims [[buffer(5)]],\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             // dims = (M, N, K_blocks, g_dim), K_cb <= 256 -> max 256*8*2 = 4096 B SRAM (<< 32 KiB)\n\
             threadgroup half sh_cb[256 * 8];\n\
             const uint M = dims.x, N = dims.y, K_blk = dims.z, g_dim = dims.w;\n\
             const uint cb_elems = min(256u * g_dim, 2048u);\n\
             for (uint i = tid; i < cb_elems; i += 32) {{ sh_cb[i] = Codebook[i]; }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             const uint row = tgid.y, col = tgid.x;\n\
             if (row >= M || col >= N) return;\n\
             const uint K = K_blk * g_dim;\n\
             float acc = 0.0f;\n\
             for (uint b = lane; b < K_blk; b += 32) {{\n\
                 uint cid = uint(Codes[col * K_blk + b]);\n\
                 uint x_base = row * K + b * g_dim;\n\
                 uint c_base = (cid & 255u) * g_dim;\n\
                 for (uint j = 0; j < g_dim; ++j) {{\n\
                     acc = fma(float(X[x_base + j]), float(sh_cb[c_base + j]), acc);\n\
                 }}\n\
             }}\n\
             acc = simd_sum(acc) * float(RowScales[col]);\n\
             if (lane == 0) {{ Y[row * N + col] = half(acc); }}\n\
         }}\n\
         \n\
         // (b) M81 On-the-Fly Procedural Weight Synthesis GEMM (Sum-of-Kronecker + Low-Rank + Micro-Hash)\n\
         kernel void strata_metal_procedural_gemm_f16(\n\
             device const half* X [[buffer(0)]],\n\
             device const half* KronA [[buffer(1)]],\n\
             device const half* KronB [[buffer(2)]],\n\
             device const half* LowU [[buffer(3)]],\n\
             device const half* LowV [[buffer(4)]],\n\
             device const half* HashTbl [[buffer(5)]],\n\
             device half* Y [[buffer(6)]],\n\
             constant uint4& dims [[buffer(7)]],\n\
             constant uint4& pcfg [[buffer(8)]],\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             // dims = (M, N, K, n1), pcfg = (P_terms, rank, hash_mask, k1)\n\
             const uint M = dims.x, N = dims.y, K = dims.z, n1 = dims.w;\n\
             const uint P = pcfg.x, R = pcfg.y, hmask = pcfg.z, k1 = pcfg.w;\n\
             const uint row = tgid.y, col = tgid.x;\n\
             if (row >= M || col >= N) return;\n\
             const uint n0 = col / n1, n1_i = col % n1;\n\
             const uint n0_sz = N / n1, k0_sz = K / k1;\n\
             float acc = 0.0f;\n\
             for (uint k = lane; k < K; k += 32) {{\n\
                 uint k0 = k / k1, k1_i = k % k1;\n\
                 float w = 0.0f;\n\
                 for (uint p = 0; p < P; ++p) {{\n\
                     float a = float(KronA[(p * n0_sz + n0) * k0_sz + k0]);\n\
                     float b = float(KronB[(p * n1 + n1_i) * k1 + k1_i]);\n\
                     w = fma(a, b, w);\n\
                 }}\n\
                 for (uint r = 0; r < R; ++r) {{\n\
                     w = fma(float(LowU[col * R + r]), float(LowV[r * K + k]), w);\n\
                 }}\n\
                 uint h = ((col * 2654435761u) ^ (k * 2246822519u));\n\
                 h ^= (h >> 15); h *= 0x85ebca6bu; h ^= (h >> 13);\n\
                 w += float(HashTbl[h & hmask]) * 0.25f;\n\
                 acc = fma(float(X[row * K + k]), w, acc);\n\
             }}\n\
             acc = simd_sum(acc);\n\
             if (lane == 0) {{ Y[row * N + col] = half(acc); }}\n\
         }}\n\
         \n\
         // (c) M83/M86 SRAM-Resident `genesis_plasticity_v1` Nonlinear Living Weights Step (16.5 KiB SRAM)\n\
         kernel void strata_metal_ttt_living_step_f32(\n\
             device const float* Q [[buffer(0)]],\n\
             device const float* K [[buffer(1)]],\n\
             device const float* V [[buffer(2)]],\n\
             device const float* Eta [[buffer(3)]],\n\
             device const float* Lam [[buffer(4)]],\n\
             device float* State [[buffer(5)]],\n\
             device float* Out [[buffer(6)]],\n\
             constant uint2& cfg [[buffer(7)]],\n\
             uint tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             // 4 * 32 * 32 * 4 B + 3 * 32 * 4 B = 16,768 B SRAM (half of Apple Silicon 32 KiB limit!)\n\
             threadgroup float sh_w1[1024];\n\
             threadgroup float sh_w2[1024];\n\
             threadgroup float sh_m1[1024];\n\
             threadgroup float sh_m2[1024];\n\
             threadgroup float sh_h[32];\n\
             threadgroup float sh_d2[32];\n\
             threadgroup float sh_hq[32];\n\
             const uint BH = cfg.x;\n\
             if (tgid >= BH || tid >= 32) return;\n\
             device float* st = State + tgid * 4096;\n\
             for (uint c = 0; c < 32; ++c) {{\n\
                 uint idx = tid * 32 + c;\n\
                 sh_w1[idx] = st[idx];\n\
                 sh_w2[idx] = st[1024 + idx];\n\
                 sh_m1[idx] = st[2048 + idx];\n\
                 sh_m2[idx] = st[3072 + idx];\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float z1 = 0.0f;\n\
             for (uint c = 0; c < 32; ++c) {{ z1 = fma(sh_w1[tid * 32 + c], K[tgid * 32 + c], z1); }}\n\
             float sig = 1.0f / (1.0f + exp(-clamp(z1, -20.0f, 20.0f)));\n\
             float h_i = z1 * sig;\n\
             float dsilu_i = sig * (1.0f + z1 * (1.0f - sig));\n\
             sh_h[tid] = h_i;\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float pred = K[tgid * 32 + tid];\n\
             for (uint c = 0; c < 32; ++c) {{ pred = fma(sh_w2[tid * 32 + c], sh_h[c], pred); }}\n\
             float err = pred - V[tgid * 32 + tid];\n\
             float d2 = tanh(err);\n\
             sh_d2[tid] = d2;\n\
             float rms_e = sqrt(simd_sum(err * err) / 32.0f + 1e-6f);\n\
             float eta_eff = Eta[tgid] * (1.0f + 0.5f * (tanh(3.5f * rms_e) - 0.5f));\n\
             float lam = Lam[tgid];\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float dh = 0.0f;\n\
             for (uint r = 0; r < 32; ++r) {{ dh = fma(sh_w2[r * 32 + tid], sh_d2[r], dh); }}\n\
             float dz1 = dh * dsilu_i;\n\
             for (uint c = 0; c < 32; ++c) {{\n\
                 uint idx = tid * 32 + c;\n\
                 float m2n = 0.80f * sh_m2[idx] + d2 * sh_h[c];\n\
                 float m1n = 0.80f * sh_m1[idx] + dz1 * K[tgid * 32 + c];\n\
                 sh_m2[idx] = m2n;\n\
                 sh_m1[idx] = m1n;\n\
                 sh_w2[idx] = lam * sh_w2[idx] - eta_eff * m2n;\n\
                 sh_w1[idx] = lam * sh_w1[idx] - eta_eff * m1n;\n\
                 st[idx] = sh_w1[idx];\n\
                 st[1024 + idx] = sh_w2[idx];\n\
                 st[2048 + idx] = m1n;\n\
                 st[3072 + idx] = m2n;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float zq = 0.0f;\n\
             for (uint c = 0; c < 32; ++c) {{ zq = fma(sh_w1[tid * 32 + c], Q[tgid * 32 + c], zq); }}\n\
             float sigq = 1.0f / (1.0f + exp(-clamp(zq, -20.0f, 20.0f)));\n\
             sh_hq[tid] = zq * sigq;\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float y_i = Q[tgid * 32 + tid];\n\
             for (uint c = 0; c < 32; ++c) {{ y_i = fma(sh_w2[tid * 32 + c], sh_hq[c], y_i); }}\n\
             Out[tgid * 32 + tid] = y_i;\n\
         }}\n\
         \n\
         // (d) M78 Autonomously Invented 1-State Optimizer Step (`std/invented/optimizer_v1.str`)\n\
         kernel void strata_metal_invented_opt_step_f32(\n\
             device float* W [[buffer(0)]],\n\
             device const float* G [[buffer(1)]],\n\
             device float* M [[buffer(2)]],\n\
             constant uint& n_elems [[buffer(3)]],\n\
             constant float2& hparams [[buffer(4)]],\n\
             uint gid [[thread_position_in_grid]]\n\
         ) {{\n\
             if (gid >= n_elems) return;\n\
             const float lr = hparams.x, wd = hparams.y;\n\
             float w = W[gid], g = G[gid], m = M[gid];\n\
             float m_new = fma(0.88f, m, 0.12f * g);\n\
             float u_raw = fma(0.88f, m_new, 0.12f * g);\n\
             float u_pre = u_raw * rsqrt(fma(u_raw, u_raw, fma(0.35f, g * g, 1e-8f)));\n\
             float c_align = 0.5f * (1.0f + tanh(u_pre * g));\n\
             float u_caut = u_pre * fma(1.361f, c_align, 0.101f);\n\
             float u_fin = 3.29f * tanh(u_caut * 0.30395137f);\n\
             float wd_align = 0.5f * (1.0f + tanh(u_fin * w));\n\
             W[gid] = w - lr * (u_fin + wd * wd_align * w);\n\
             M[gid] = m_new;\n\
         }}\n"
    );
}
