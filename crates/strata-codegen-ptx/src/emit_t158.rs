use std::fmt::Write;

use strata_ir::{EpilogueOp, TileKernel};
use strata_types::DType;

use crate::emit_gemm::{emit_unary_in_reg, ptx_f32_hex, sanitize_symbol};
use crate::emit_t158_sparse::emit_bitcos_sparse_entry;
use crate::target::PtxTarget;

/// Emit warp-speed, zero-division, zero-remainder `t1.58` PTX kernels for all three physical codecs:
///
/// 1. `<name>`: `Radix3x5` (5 trits/byte, ~1.6 bpw) using Barrett reciprocal `/5`
///    (`mul.hi.u32(idx, 0xCCCCCCCD) >> 2`) and a 256-entry precomputed SRAM LUT (zero `div`/`rem`!).
///    - For `out_dtype == F32`: 64x64 / 4x4 register-tiled FP32 GEMM (`<= 1e-5` exact FP32 parity).
///    - For `out_dtype == Bf16`: fused `16x32x32` LUT -> `ldmatrix.x2` + `mma.sync` Tensor Core GEMM.
/// 2. `<name>_twobit`: `TwoBitFast` (4 trits/byte, 2.0 bpw) branchless bit-parallel unpacker
///    using `mul.lo.u32 0x3C00/0x3F80` + 3-input `lop3.b32 0xFE` fused directly into `mma.sync`
///    (`BM=16, BN=32, BK=32`, 2 warps = 64 threads, 256 B packed B tile per K-step).
/// 3. `<name>_bitcos`: `BitcosSparse` warp-cooperative hardware `popc.b32` sparse ternary decoder.
pub(crate) fn emit_t158_gemm_entry(
    kernel: &TileKernel,
    target: PtxTarget,
    bias_param_idx: Option<usize>,
    epilogues: &[&EpilogueOp],
    out: &mut String,
) {
    if kernel.out_dtype == DType::F32 {
        emit_radix3x5_fp32_lut_entry(kernel, target, bias_param_idx, epilogues, out);
    } else {
        emit_radix3x5_mma_lut_entry(kernel, target, bias_param_idx, epilogues, out);
    }
    out.push('\n');
    emit_twobit_mma_entry(kernel, target, bias_param_idx, epilogues, out);
    out.push('\n');
    emit_bitcos_sparse_entry(kernel, target, bias_param_idx, epilogues, out);
}

/// Emit zero-division Barrett `/3` SRAM LUT initialization for all 256 `Radix3x5` bytes.
/// Each byte `b` (0..242) populates 5 consecutive `.u16` entries at `smem_lut[b * 8 + 0..4]`
/// containing either signed `s16` trits `{-1, 0, +1}` (when `as_half == false`) or pre-encoded
/// IEEE-754 FP16/BF16 bit patterns (`0x0000`, `0x3C00`/`0x3F80`, `0xBC00`/`0xBF80`).
/// Uses ZERO `div` and ZERO `rem` instructions (`q = mul.hi.u32(x, 0xAAAAAAAB) >> 1`).
fn emit_init_radix3x5_lut(
    tid_r: &str,
    stride: u32,
    lut_rd: &str,
    as_half: bool,
    target: PtxTarget,
    out: &mut String,
) {
    let pos_hex: u32 = if target.supports_cp_async() {
        0x3F80 // +1.0 bf16
    } else {
        0x3C00 // +1.0 f16
    };
    let neg_hex: u32 = if target.supports_cp_async() {
        0xBF80 // -1.0 bf16
    } else {
        0xBC00 // -1.0 f16
    };
    let iters = 256 / stride;
    let _ = writeln!(
        out,
        "    // Initialize 256-entry Radix3x5 SRAM LUT (ZERO div/rem: Barrett /3 = mul.hi 0xAAAAAAAB >> 1)"
    );
    for it in 0..iters {
        let base_add = it * stride;
        if base_add == 0 {
            let _ = writeln!(out, "    mov.u32 %r40, {tid_r};");
        } else {
            let _ = writeln!(out, "    add.u32 %r40, {tid_r}, {base_add};");
        }
        // Clamp invalid bytes > 242 to 121 (all zero trits).
        let _ = writeln!(out, "    setp.gt.u32 %p17, %r40, 242;");
        let _ = writeln!(out, "    selp.u32 %r41, 121, %r40, %p17;");
        let _ = writeln!(out, "    shl.b32 %r42, %r40, 4;"); // byte * 8 * 2 bytes = byte * 16 B
        let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r42;");
        let _ = writeln!(out, "    add.u64 %rd26, {lut_rd}, %rd26;");
        for slot in 0_u32..5 {
            let off = slot * 2;
            let _ = writeln!(out, "    mul.hi.u32 %r43, %r41, 0xAAAAAAAB;");
            let _ = writeln!(out, "    shr.u32 %r43, %r43, 1;"); // q = cur / 3
            let _ = writeln!(out, "    mul.lo.u32 %r44, %r43, 3;");
            let _ = writeln!(out, "    sub.u32 %r44, %r41, %r44;"); // digit = cur - 3*q in {0,1,2}
            let _ = writeln!(out, "    mov.u32 %r41, %r43;");
            if as_half {
                // digit 0 -> -1.0, digit 1 -> 0.0, digit 2 -> +1.0
                let _ = writeln!(out, "    setp.eq.u32 %p17, %r44, 0;");
                let _ = writeln!(out, "    setp.eq.u32 %p18, %r44, 2;");
                let _ = writeln!(out, "    selp.u32 %r45, {neg_hex}, 0, %p17;");
                let _ = writeln!(out, "    selp.u32 %r45, {pos_hex}, %r45, %p18;");
                let _ = writeln!(out, "    cvt.u16.u32 %rh0, %r45;");
                let _ = writeln!(out, "    st.shared.u16 [%rd26+{off}], %rh0;");
            } else {
                // Store digit-1 as signed 16-bit integer {-1, 0, +1}
                let _ = writeln!(out, "    sub.u32 %r45, %r44, 1;");
                let _ = writeln!(out, "    cvt.u16.u32 %rh0, %r45;");
                let _ = writeln!(out, "    st.shared.u16 [%rd26+{off}], %rh0;");
            }
        }
    }
}

/// Emit Barrett reciprocal `/5` & `%5` using ZERO `div` and ZERO `rem`:
/// `q = mul.hi.u32(idx, 0xCCCCCCCD) >> 2; r = idx - q * 5;` (exact for all `idx < 2^30`).
fn emit_divmod5_barrett(idx_r: &str, q_r: &str, r_r: &str, tmp_r: &str, out: &mut String) {
    let _ = writeln!(out, "    mul.hi.u32 {q_r}, {idx_r}, 0xCCCCCCCD;");
    let _ = writeln!(out, "    shr.u32 {q_r}, {q_r}, 2;");
    let _ = writeln!(out, "    mul.lo.u32 {tmp_r}, {q_r}, 5;");
    let _ = writeln!(out, "    sub.u32 {r_r}, {idx_r}, {tmp_r};");
}

/// Zero-division FP32 `Radix3x5` LUT GEMM (`BM=64, BN=64, BK=16`, `block=(16,16,1)`, `4x4`
/// register micro-tile, exact `<= 1e-5` FP32 parity for arbitrary `(M, K, N)`).
fn emit_radix3x5_fp32_lut_entry(
    kernel: &TileKernel,
    target: PtxTarget,
    bias_param_idx: Option<usize>,
    epilogues: &[&EpilogueOp],
    out: &mut String,
) {
    let _ = writeln!(
        out,
        "// Strata Zero-Div Radix3x5 FP32 LUT kernel: @{} | target={} | t1.58_reg_unpack=true | layout=radix3x5 | zero_div=true | tile=64x64x16 | microtile=4x4 | block=16x16",
        kernel.name,
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry {}(", sanitize_symbol(&kernel.name));
    let _ = writeln!(out, "    .param .u64 param_a,");
    let _ = writeln!(out, "    .param .u64 param_b,");
    if bias_param_idx.is_some() {
        let _ = writeln!(out, "    .param .u64 param_bias,");
    }
    let _ = writeln!(out, "    .param .u64 param_out,");
    let _ = writeln!(out, "    .param .u32 param_m,");
    let _ = writeln!(out, "    .param .u32 param_k,");
    let _ = writeln!(out, "    .param .u32 param_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<22>;");
    let _ = writeln!(out, "    .reg .u16 %rh<4>;");
    let _ = writeln!(out, "    .reg .s32 %rs<8>;");
    let _ = writeln!(out, "    .reg .u32 %r<56>;");
    let _ = writeln!(out, "    .reg .u64 %rd<32>;");
    // %f0..%f15 = 4x4 accumulators, %f16..%f19 = A frag, %f20..%f23 = B unpacked frag, %f24..%f35 = epilogue
    let _ = writeln!(out, "    .reg .f32 %f<36>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_a[4096];"); // [16][64] f32 transposed
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_b_pack[1024];"); // [16][64] u8 packed byte
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_b_slot[1024];"); // [16][64] u8 slot
    let _ = writeln!(out, "    .shared .align 16 .u16 smem_lut[2048];"); // 256 x 8 s16 LUT (4 KB)
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [param_a];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [param_b];");
    if bias_param_idx.is_some() {
        let _ = writeln!(out, "    ld.param.u64 %rd2, [param_bias];");
    }
    let _ = writeln!(out, "    ld.param.u64 %rd3, [param_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [param_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [param_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [param_n];");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.y;");
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, 6;"); // cta_n
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, 6;"); // cta_m
    let _ = writeln!(out, "    shl.b32 %r7, %r4, 4;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, %r3;"); // tid in 0..255
    let _ = writeln!(out, "    mov.u64 %rd4, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd5, smem_b_pack;");
    let _ = writeln!(out, "    mov.u64 %rd6, smem_b_slot;");
    let _ = writeln!(out, "    mov.u64 %rd7, smem_lut;");

    // Initialize 256-entry Radix3x5 SRAM LUT once in parallel across 256 threads!
    emit_init_radix3x5_lut("%r7", 256, "%rd7", false, target, out);
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out);

    // A load coords (`64x16` = 256 float4s): `a_m = tid >> 2` (0..63), `a_k0 = (tid & 3) * 4`.
    let _ = writeln!(out, "    shr.u32 %r8, %r7, 2;");
    let _ = writeln!(out, "    and.b32 %r9, %r7, 3;");
    let _ = writeln!(out, "    shl.b32 %r9, %r9, 2;");
    let _ = writeln!(out, "    add.u32 %r10, %r6, %r8;"); // g_a_m
    let _ = writeln!(out, "    shl.b32 %r11, %r9, 8;");
    let _ = writeln!(out, "    shl.b32 %r12, %r8, 2;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, %r12;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd8, %r11;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd4, %rd8;"); // smem_a_wr base
    // A read base: `smem_a + ty * 16`
    let _ = writeln!(out, "    shl.b32 %r13, %r4, 4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd9, %r13;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd4, %rd9;");
    // B read base: `tx * 4`
    let _ = writeln!(out, "    shl.b32 %r14, %r3, 2;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd10, %r14;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd5, %rd10;"); // smem_b_pack_rd
    let _ = writeln!(out, "    add.u64 %rd12, %rd6, %rd10;"); // smem_b_slot_rd

    // B load coords (`16x64` = 256 x 4 elems): `b_k = tid >> 4` (0..15), `b_n0 = (tid & 15) * 4`.
    let _ = writeln!(out, "    shr.u32 %r15, %r7, 4;"); // b_k
    let _ = writeln!(out, "    and.b32 %r16, %r7, 15;");
    let _ = writeln!(out, "    shl.b32 %r16, %r16, 2;"); // b_n0_local
    let _ = writeln!(out, "    add.u32 %r17, %r5, %r16;"); // g_b_n0
    let _ = writeln!(out, "    shl.b32 %r18, %r15, 6;");
    let _ = writeln!(out, "    add.u32 %r18, %r18, %r16;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r18;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd5, %rd13;"); // smem_b_pack_wr
    let _ = writeln!(out, "    add.u64 %rd15, %rd6, %rd13;"); // smem_b_slot_wr

    let _ = writeln!(out, "    and.b32 %r19, %r1, 3;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r19, 0;"); // K%4 == 0
    let _ = writeln!(out, "    and.b32 %r20, %r2, 3;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r20, 0;"); // N%4 == 0
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r10, %r0;"); // g_a_m < M
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r10, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd17, %r9;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd16, %rd17;");
    let _ = writeln!(out, "    shl.b64 %rd16, %rd16, 2;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd0, %rd16;"); // gmem_a ptr

    let zero_hex = ptx_f32_hex(0.0);
    for acc in 0..16 {
        let _ = writeln!(out, "    mov.f32 %f{acc}, {zero_hex};");
    }
    let _ = writeln!(out, "    mov.u32 %r21, 0;"); // k0 = 0
    let _ = writeln!(out);

    let _ = writeln!(out, "L_R3_K_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p3, %r21, %r1;");
    let _ = writeln!(out, "    @%p3 bra L_R3_K_DONE;");

    // Stage A[g_a_m, k0 + a_k0 .. +3] via 128-bit `ld.global.v4.u32` (with safe scalar edge fallback)
    let _ = writeln!(out, "    add.u32 %r22, %r21, %r9;");
    let _ = writeln!(out, "    add.u32 %r23, %r22, 3;");
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r23, %r1;");
    let _ = writeln!(out, "    and.pred %p5, %p0, %p2;");
    let _ = writeln!(out, "    and.pred %p5, %p5, %p4;");
    let _ = writeln!(out, "    mov.u32 %r24, 0;");
    let _ = writeln!(out, "    mov.u32 %r25, 0;");
    let _ = writeln!(out, "    mov.u32 %r26, 0;");
    let _ = writeln!(out, "    mov.u32 %r27, 0;");
    let _ = writeln!(out, "    @!%p5 bra L_R3_A_SC;");
    let _ = writeln!(
        out,
        "    ld.global.v4.u32 {{%r24, %r25, %r26, %r27}}, [%rd16];"
    );
    let _ = writeln!(out, "    bra L_R3_A_OK;");
    let _ = writeln!(out, "L_R3_A_SC:");
    let _ = writeln!(out, "    @!%p2 bra L_R3_A_OK;");
    for j in 0_u32..4 {
        let off = j * 4;
        let _ = writeln!(out, "    add.u32 %r28, %r22, {j};");
        let _ = writeln!(out, "    setp.lt.u32 %p6, %r28, %r1;");
        let _ = writeln!(out, "    @%p6 ld.global.u32 %r{}, [%rd16+{off}];", 24 + j);
    }
    let _ = writeln!(out, "L_R3_A_OK:");
    for j in 0_u32..4 {
        let off = j * 256;
        let _ = writeln!(out, "    st.shared.u32 [%rd8+{off}], %r{};", 24 + j);
    }

    // Stage 4 packed Radix3x5 weights into SRAM using Barrett `/5` (ZERO `div`/`rem`!)
    let _ = writeln!(out, "    add.u32 %r29, %r21, %r15;"); // b_row = k0 + b_k
    let _ = writeln!(out, "    setp.lt.u32 %p7, %r29, %r1;");
    let _ = writeln!(out, "    mul.lo.u32 %r30, %r29, %r2;");
    let _ = writeln!(out, "    add.u32 %r30, %r30, %r17;"); // linear0 = b_row * N + g_b_n0
    emit_divmod5_barrett("%r30", "%r31", "%r32", "%r33", out); // byte0, slot0
    let _ = writeln!(out, "    cvt.u64.u32 %rd18, %r31;");
    let _ = writeln!(out, "    add.u64 %rd18, %rd1, %rd18;");
    // Load at most 2 consecutive packed bytes covering 4 consecutive trits!
    let _ = writeln!(out, "    mov.u32 %r34, 121;");
    let _ = writeln!(out, "    mov.u32 %r35, 121;");
    let _ = writeln!(out, "    setp.lt.u32 %p8, %r17, %r2;");
    let _ = writeln!(out, "    and.pred %p8, %p7, %p8;");
    let _ = writeln!(out, "    @%p8 ld.global.u8 %r34, [%rd18];");
    let _ = writeln!(out, "    add.u32 %r36, %r32, 3;");
    let _ = writeln!(out, "    setp.ge.u32 %p9, %r36, 5;"); // spans into next packed byte
    let _ = writeln!(out, "    add.u32 %r37, %r17, 3;");
    let _ = writeln!(out, "    setp.lt.u32 %p10, %r37, %r2;");
    let _ = writeln!(out, "    and.pred %p10, %p7, %p10;");
    // Also guard the case where col+1 or col+2 spans into byte+1 while col+3 is OOB
    let _ = writeln!(out, "    mov.u32 %r38, 5;");
    let _ = writeln!(out, "    sub.u32 %r38, %r38, %r32;");
    let _ = writeln!(out, "    add.u32 %r38, %r17, %r38;");
    let _ = writeln!(out, "    setp.lt.u32 %p11, %r38, %r2;");
    let _ = writeln!(out, "    and.pred %p11, %p7, %p11;");
    let _ = writeln!(out, "    and.pred %p11, %p11, %p9;");
    let _ = writeln!(out, "    @%p11 ld.global.u8 %r35, [%rd18+1];");

    for c in 0_u32..4 {
        let _ = writeln!(out, "    add.u32 %r36, %r17, {c};");
        let _ = writeln!(out, "    setp.lt.u32 %p12, %r36, %r2;");
        let _ = writeln!(out, "    and.pred %p12, %p7, %p12;");
        let _ = writeln!(out, "    add.u32 %r37, %r32, {c};");
        let _ = writeln!(out, "    setp.ge.u32 %p13, %r37, 5;");
        let _ = writeln!(out, "    sub.u32 %r38, %r37, 5;");
        let _ = writeln!(out, "    selp.u32 %r39, %r38, %r37, %p13;"); // slot_c in 0..4
        let _ = writeln!(out, "    selp.u32 %r46, %r35, %r34, %p13;"); // byte_c
        let _ = writeln!(out, "    selp.u32 %r46, %r46, 121, %p12;");
        let _ = writeln!(out, "    selp.u32 %r39, %r39, 0, %p12;");
        let _ = writeln!(out, "    st.shared.u8 [%rd14+{c}], %r46;");
        let _ = writeln!(out, "    st.shared.u8 [%rd15+{c}], %r39;");
    }

    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out);

    // ---- 16 UNROLLED 4x4 OUTER PRODUCTS USING ZERO-DIV SRAM LUT UNPACK ----
    for k in 0_u32..16 {
        let a_off = k * 256;
        let b_row_off = k * 64;
        let _ = writeln!(
            out,
            "    ld.shared.v4.f32 {{%f16, %f17, %f18, %f19}}, [%rd9+{a_off}];"
        );
        // Unpack 4 trits in registers via ONE `ld.shared.s16` from `smem_lut` (ZERO div/rem!)
        for c in 0_u32..4 {
            let b_off = b_row_off + c;
            let _ = writeln!(out, "    ld.shared.u8 %r47, [%rd11+{b_off}];");
            let _ = writeln!(out, "    ld.shared.u8 %r48, [%rd12+{b_off}];");
            let _ = writeln!(out, "    shl.b32 %r47, %r47, 3;");
            let _ = writeln!(out, "    add.u32 %r47, %r47, %r48;");
            let _ = writeln!(out, "    shl.b32 %r47, %r47, 1;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd19, %r47;");
            let _ = writeln!(out, "    add.u64 %rd19, %rd7, %rd19;");
            let _ = writeln!(out, "    ld.shared.s16 %rs0, [%rd19];");
            let _ = writeln!(out, "    cvt.rn.f32.s32 %f{}, %rs0;", 20 + c);
        }
        for r in 0..4 {
            for c in 0..4 {
                let _ = writeln!(
                    out,
                    "    fma.rn.f32 %f{}, %f{}, %f{}, %f{};",
                    r * 4 + c,
                    16 + r,
                    20 + c,
                    r * 4 + c
                );
            }
        }
    }

    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r21, %r21, 16;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd16, 64;");
    let _ = writeln!(out, "    bra L_R3_K_LOOP;");
    let _ = writeln!(out);

    // Epilogue & 128-bit vectorized store (`4x4` per thread)
    emit_fp32_4x4_epilogue_store(bias_param_idx.is_some(), epilogues, out);
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

fn emit_fp32_4x4_epilogue_store(has_bias: bool, epilogues: &[&EpilogueOp], out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(out, "L_R3_K_DONE:");
    let _ = writeln!(out, "    shl.b32 %r49, %r4, 2;");
    let _ = writeln!(out, "    add.u32 %r49, %r6, %r49;"); // out_row0
    let _ = writeln!(out, "    shl.b32 %r50, %r3, 2;");
    let _ = writeln!(out, "    add.u32 %r50, %r5, %r50;"); // out_col0
    let _ = writeln!(out, "    add.u32 %r51, %r50, 3;");
    let _ = writeln!(out, "    setp.lt.u32 %p14, %r51, %r2;");
    let _ = writeln!(out, "    and.pred %p14, %p1, %p14;");

    for r in 0_u32..4 {
        let _ = writeln!(out, "    add.u32 %r52, %r49, {r};");
        let _ = writeln!(out, "    setp.lt.u32 %p15, %r52, %r0;");
        let _ = writeln!(out, "    @!%p15 bra L_R3_ST_{r}_DONE;");
        let _ = writeln!(out, "    mul.lo.u32 %r53, %r52, %r2;");
        let _ = writeln!(out, "    add.u32 %r53, %r53, %r50;");
        let _ = writeln!(out, "    mul.wide.u32 %rd20, %r53, 4;");
        for c in 0_u32..4 {
            let acc = format!("%f{}", r * 4 + c);
            if has_bias {
                let off = c * 4;
                let _ = writeln!(out, "    add.u32 %r54, %r50, {c};");
                let _ = writeln!(out, "    setp.lt.u32 %p16, %r54, %r2;");
                let _ = writeln!(out, "    mov.f32 %f24, {zero_hex};");
                let _ = writeln!(out, "    add.u64 %rd21, %rd2, %rd20;");
                let _ = writeln!(out, "    @%p16 ld.global.f32 %f24, [%rd21+{off}];");
                let _ = writeln!(out, "    add.f32 {acc}, {acc}, %f24;");
            }
            for ep in epilogues {
                match ep {
                    EpilogueOp::AddBiasParam { .. } | EpilogueOp::Cast(_) => {}
                    EpilogueOp::AddScalar { scalar } => {
                        let _ = writeln!(
                            out,
                            "    add.f32 {acc}, {acc}, {};",
                            ptx_f32_hex(*scalar as f32)
                        );
                    }
                    EpilogueOp::MulScalar { scalar } => {
                        let _ = writeln!(
                            out,
                            "    mul.f32 {acc}, {acc}, {};",
                            ptx_f32_hex(*scalar as f32)
                        );
                    }
                    EpilogueOp::Unary(u) => emit_unary_in_reg(*u, &acc, "%f25", "%p16", out),
                }
            }
        }
        let f0 = r * 4;
        let _ = writeln!(out, "    add.u64 %rd22, %rd3, %rd20;");
        let _ = writeln!(out, "    @!%p14 bra L_R3_ST_{r}_SC;");
        let _ = writeln!(
            out,
            "    st.global.v4.f32 [%rd22], {{%f{f0}, %f{}, %f{}, %f{}}};",
            f0 + 1,
            f0 + 2,
            f0 + 3
        );
        let _ = writeln!(out, "    bra L_R3_ST_{r}_DONE;");
        let _ = writeln!(out, "L_R3_ST_{r}_SC:");
        for c in 0_u32..4 {
            let off = c * 4;
            let _ = writeln!(out, "    add.u32 %r54, %r50, {c};");
            let _ = writeln!(out, "    setp.lt.u32 %p16, %r54, %r2;");
            let _ = writeln!(
                out,
                "    @%p16 st.global.f32 [%rd22+{off}], %f{};",
                r * 4 + c
            );
        }
        let _ = writeln!(out, "L_R3_ST_{r}_DONE:");
    }
}

/// Fused `Radix3x5` Zero-Div SRAM LUT -> `ldmatrix.x2` + `mma.sync` Tensor Core GEMM
/// (`BM=16, BN=32, BK=32`, 2 warps = 64 threads, lights up ALL 40 SMs even at `M=1`!).
/// Consumes 16-bit FP16 (`sm_75`) / BF16 (`sm_80`/`sm_90`) activations and `Radix3x5` packed
/// weights (~1.6 bpw), unpacking directly into Tensor Core operands via 1-cycle LUT lookups.
fn emit_radix3x5_mma_lut_entry(
    kernel: &TileKernel,
    target: PtxTarget,
    bias_param_idx: Option<usize>,
    epilogues: &[&EpilogueOp],
    out: &mut String,
) {
    let mma_op = if target.supports_cp_async() {
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
    } else {
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
    };
    let _ = writeln!(
        out,
        "// Strata Zero-Div Radix3x5 TensorCore LUT kernel: @{} | target={} | mma={} | t1.58_reg_unpack=true | layout=radix3x5 | zero_div=true | tile=16x32x32 | block=64x1",
        kernel.name,
        target.sm_str(),
        mma_op
    );
    let _ = writeln!(out, ".visible .entry {}(", sanitize_symbol(&kernel.name));
    let _ = writeln!(out, "    .param .u64 param_a,");
    let _ = writeln!(out, "    .param .u64 param_b,");
    if bias_param_idx.is_some() {
        let _ = writeln!(out, "    .param .u64 param_bias,");
    }
    let _ = writeln!(out, "    .param .u64 param_out,");
    let _ = writeln!(out, "    .param .u32 param_m,");
    let _ = writeln!(out, "    .param .u32 param_k,");
    let _ = writeln!(out, "    .param .u32 param_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<22>;");
    let _ = writeln!(out, "    .reg .u16 %rh<12>;");
    let _ = writeln!(out, "    .reg .u32 %r<56>;");
    let _ = writeln!(out, "    .reg .b32 %rb<20>;");
    let _ = writeln!(out, "    .reg .u64 %rd<28>;");
    // %f0..%f7 = 2 m16n8 tiles = 8 FP32 accumulators, %f8..%f19 = epilogue scratch
    let _ = writeln!(out, "    .reg .f32 %f<20>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_a[1024];"); // 16x32 half
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_b_pack[1024];"); // 32x32 u8 packed byte
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_b_slot[1024];"); // 32x32 u8 slot
    let _ = writeln!(out, "    .shared .align 16 .u16 smem_lut[2048];"); // 256 x 8 half LUT (4 KB)
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [param_a];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [param_b];");
    if bias_param_idx.is_some() {
        let _ = writeln!(out, "    ld.param.u64 %rd2, [param_bias];");
    }
    let _ = writeln!(out, "    ld.param.u64 %rd3, [param_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [param_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [param_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [param_n];");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // tid in 0..63
    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r4, %r4, 5;"); // cta_n = ctaid.x * 32
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, 4;"); // cta_m = ctaid.y * 16
    let _ = writeln!(out, "    shr.u32 %r6, %r3, 5;"); // warp_id in 0..1
    let _ = writeln!(out, "    and.b32 %r7, %r3, 31;"); // lane in 0..31
    let _ = writeln!(out, "    shr.u32 %r8, %r7, 2;"); // group_id in 0..7
    let _ = writeln!(out, "    and.b32 %r9, %r7, 3;"); // t_in_group in 0..3
    let _ = writeln!(out, "    mov.u64 %rd4, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd5, smem_b_pack;");
    let _ = writeln!(out, "    mov.u64 %rd6, smem_b_slot;");
    let _ = writeln!(out, "    mov.u64 %rd7, smem_lut;");

    // Initialize 256-entry pre-encoded FP16/BF16 LUT once in parallel (64 threads x 4 entries)!
    emit_init_radix3x5_lut("%r3", 64, "%rd7", true, target, out);
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out);

    // Alignment predicates: p0=(K%8==0), p2=(N%2==0)
    let _ = writeln!(out, "    and.b32 %r10, %r1, 7;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r10, 0;");
    let _ = writeln!(out, "    and.b32 %r11, %r2, 1;");
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r11, 0;");

    // Precompute A ldmatrix pointers (`%rd16..%rd19` for k_chunk 0..3, XOR swizzled).
    let _ = writeln!(out, "    and.b32 %r12, %r7, 15;"); // row in 0..15
    let _ = writeln!(out, "    and.b32 %r13, %r12, 3;");
    let _ = writeln!(out, "    shl.b32 %r14, %r12, 2;");
    for kc in 0_u32..4 {
        let rd_a = 16 + kc;
        if kc == 0 {
            let _ = writeln!(out, "    add.u32 %r15, %r14, %r13;");
        } else {
            let _ = writeln!(out, "    xor.b32 %r16, %r13, {kc};");
            let _ = writeln!(out, "    add.u32 %r15, %r14, %r16;");
        }
        let _ = writeln!(out, "    shl.b32 %r15, %r15, 4;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd{rd_a}, %r15;");
        let _ = writeln!(out, "    add.u64 %rd{rd_a}, %rd4, %rd{rd_a};");
    }

    // A load coords (64 threads x 8 halfs = 16x32): `a_m = tid >> 2` (0..15), `a_kc = tid & 3`.
    let _ = writeln!(out, "    shr.u32 %r17, %r3, 2;");
    let _ = writeln!(out, "    and.b32 %r18, %r3, 3;");
    let _ = writeln!(out, "    shl.b32 %r19, %r18, 3;"); // a_k0
    let _ = writeln!(out, "    and.b32 %r20, %r17, 3;");
    let _ = writeln!(out, "    xor.b32 %r20, %r18, %r20;");
    let _ = writeln!(out, "    shl.b32 %r21, %r17, 2;");
    let _ = writeln!(out, "    add.u32 %r21, %r21, %r20;");
    let _ = writeln!(out, "    shl.b32 %r21, %r21, 4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd8, %r21;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd4, %rd8;"); // smem_a_wr
    let _ = writeln!(out, "    add.u32 %r22, %r5, %r17;"); // g_a_m
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r22, %r0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r22, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd10, %r19;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd9, %rd10;");
    let _ = writeln!(out, "    shl.b64 %rd9, %rd9, 1;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd0, %rd9;"); // gmem_a ptr

    // B load coords (`32x32` = 64 threads x 16 cols? No, 32 rows x 32 cols = 1024 elems -> 2 passes of 8 cols per thread, or 64 threads x 4 cols x 4 passes -> `b_k = tid >> 1` (0..31), `b_n0 = (tid & 1) * 16`!).
    // Each thread loads 16 consecutive cols = AT MOST 4 consecutive packed Radix3x5 bytes (`ceil(16/5)=4`)!
    let _ = writeln!(out, "    shr.u32 %r23, %r3, 1;"); // b_k in 0..31
    let _ = writeln!(out, "    and.b32 %r24, %r3, 1;");
    let _ = writeln!(out, "    shl.b32 %r24, %r24, 4;"); // b_n0_local in {0, 16}
    let _ = writeln!(out, "    add.u32 %r25, %r4, %r24;"); // g_b_n0
    let _ = writeln!(out, "    shl.b32 %r26, %r23, 5;");
    let _ = writeln!(out, "    add.u32 %r26, %r26, %r24;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd11, %r26;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd5, %rd11;"); // smem_b_pack_wr
    let _ = writeln!(out, "    add.u64 %rd13, %rd6, %rd11;"); // smem_b_slot_wr

    // B lane read base: `k0 = t*2`, `col = warp_id*16 + group_id` (`n_sub=0`, `n_sub=1` is `+8`).
    let _ = writeln!(out, "    shl.b32 %r27, %r9, 6;"); // (t*2)*32 = t*64
    let _ = writeln!(out, "    shl.b32 %r28, %r6, 4;");
    let _ = writeln!(out, "    add.u32 %r28, %r28, %r8;"); // warp_id*16 + group_id
    let _ = writeln!(out, "    add.u32 %r27, %r27, %r28;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd14, %r27;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd5, %rd14;"); // smem_b_pack_rd
    let _ = writeln!(out, "    add.u64 %rd20, %rd6, %rd14;"); // smem_b_slot_rd

    let zero_hex = ptx_f32_hex(0.0);
    for acc in 0..8 {
        let _ = writeln!(out, "    mov.f32 %f{acc}, {zero_hex};");
    }
    let _ = writeln!(out, "    mov.u32 %r30, 0;"); // k0 = 0
    let _ = writeln!(out);

    let _ = writeln!(out, "L_R3TC_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p4, %r30, %r1;");
    let _ = writeln!(out, "    @%p4 bra L_R3TC_DONE;");

    // Load A tile (128-bit `ld.global.v4.b32` when aligned, else scalar)
    let _ = writeln!(out, "    add.u32 %r31, %r30, %r19;");
    let _ = writeln!(out, "    add.u32 %r32, %r31, 7;");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r32, %r1;");
    let _ = writeln!(out, "    and.pred %p6, %p0, %p3;");
    let _ = writeln!(out, "    and.pred %p6, %p6, %p5;");
    let _ = writeln!(out, "    @!%p6 bra L_R3TC_A_SC;");
    let _ = writeln!(
        out,
        "    ld.global.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd9];"
    );
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd8], {{%rb0, %rb1, %rb2, %rb3}};"
    );
    let _ = writeln!(out, "    bra L_R3TC_A_OK;");
    let _ = writeln!(out, "L_R3TC_A_SC:");
    for j in 0_u32..8 {
        let off = j * 2;
        let _ = writeln!(out, "    mov.u16 %rh{j}, 0;");
        let _ = writeln!(out, "    add.u32 %r33, %r31, {j};");
        let _ = writeln!(out, "    setp.lt.u32 %p7, %r33, %r1;");
        let _ = writeln!(out, "    and.pred %p7, %p3, %p7;");
        let _ = writeln!(out, "    @%p7 ld.global.u16 %rh{j}, [%rd9+{off}];");
    }
    for p in 0_u32..4 {
        let _ = writeln!(
            out,
            "    mov.b32 %rb{p}, {{%rh{}, %rh{}}};",
            p * 2,
            p * 2 + 1
        );
    }
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd8], {{%rb0, %rb1, %rb2, %rb3}};"
    );
    let _ = writeln!(out, "L_R3TC_A_OK:");

    // Load 16 consecutive Radix3x5 weights (= ONLY 4 packed bytes from HBM!) using Barrett `/5`!
    let _ = writeln!(out, "    add.u32 %r34, %r30, %r23;"); // g_k
    let _ = writeln!(out, "    setp.lt.u32 %p8, %r34, %r1;");
    let _ = writeln!(out, "    mul.lo.u32 %r35, %r34, %r2;");
    let _ = writeln!(out, "    add.u32 %r35, %r35, %r25;"); // linear0
    emit_divmod5_barrett("%r35", "%r36", "%r37", "%r38", out); // byte0, slot0
    let _ = writeln!(out, "    cvt.u64.u32 %rd21, %r36;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd1, %rd21;");
    // Load up to 4 consecutive packed bytes into `%r48..%r51` (each guarded so zero OOB reads!)
    for bi in 0_u32..4 {
        let reg = 48 + bi;
        let _ = writeln!(out, "    mov.u32 %r{reg}, 121;");
        if bi == 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p9, %r25, %r2;");
        } else {
            let _ = writeln!(out, "    mov.u32 %r39, {};", bi * 5);
            let _ = writeln!(out, "    sub.u32 %r39, %r39, %r37;");
            let _ = writeln!(out, "    add.u32 %r39, %r25, %r39;");
            let _ = writeln!(out, "    setp.lt.u32 %p9, %r39, %r2;");
        }
        let _ = writeln!(out, "    and.pred %p9, %p8, %p9;");
        let _ = writeln!(out, "    @%p9 ld.global.u8 %r{reg}, [%rd21+{bi}];");
    }
    // Distribute the 4 packed bytes across 16 contiguous slots in `smem_b_pack` / `smem_b_slot` (ZERO div/rem!)
    let _ = writeln!(out, "    mov.u32 %r46, %r37;"); // cur_slot in 0..4
    let _ = writeln!(out, "    mov.u32 %r47, 0;"); // cur_byte_idx in 0..3
    for c in 0_u32..16 {
        let _ = writeln!(out, "    add.u32 %r39, %r25, {c};");
        let _ = writeln!(out, "    setp.lt.u32 %p10, %r39, %r2;");
        let _ = writeln!(out, "    and.pred %p10, %p8, %p10;");
        // Select packed byte from %r48..%r51 using %r47 (branchless!)
        let _ = writeln!(out, "    setp.eq.u32 %p11, %r47, 1;");
        let _ = writeln!(out, "    selp.u32 %r52, %r49, %r48, %p11;");
        let _ = writeln!(out, "    setp.eq.u32 %p11, %r47, 2;");
        let _ = writeln!(out, "    selp.u32 %r52, %r50, %r52, %p11;");
        let _ = writeln!(out, "    setp.eq.u32 %p11, %r47, 3;");
        let _ = writeln!(out, "    selp.u32 %r52, %r51, %r52, %p11;");
        let _ = writeln!(out, "    selp.u32 %r52, %r52, 121, %p10;");
        let _ = writeln!(out, "    selp.u32 %r53, %r46, 0, %p10;");
        let _ = writeln!(out, "    st.shared.u8 [%rd12+{c}], %r52;");
        let _ = writeln!(out, "    st.shared.u8 [%rd13+{c}], %r53;");
        if c < 15 {
            let _ = writeln!(out, "    add.u32 %r46, %r46, 1;");
            let _ = writeln!(out, "    setp.eq.u32 %p12, %r46, 5;");
            let _ = writeln!(out, "    selp.u32 %r46, 0, %r46, %p12;");
            let _ = writeln!(out, "    add.u32 %r54, %r47, 1;");
            let _ = writeln!(out, "    selp.u32 %r47, %r54, %r47, %p12;");
        }
    }

    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out);

    // ---- UNPACK DIRECTLY FROM 4KB LUT INTO TENSOR CORE `mma.sync` ----
    if target.supports_cp_async() {
        for k_step in 0_u32..2 {
            let rd_a_lo = 16 + k_step * 2;
            let rd_a_hi = rd_a_lo + 1;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%rb8, %rb9}}, [%rd{rd_a_lo}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%rb10, %rb11}}, [%rd{rd_a_hi}];"
            );
            // Unpack n_sub=0 (%rb12,%rb13) and n_sub=1 (%rb14,%rb15) via LUT for k_lo and k_hi
            for (n_sub, col_off, b_lo_r, b_hi_r) in [
                (0_u32, 0_u32, "%rb12", "%rb13"),
                (1_u32, 8_u32, "%rb14", "%rb15"),
            ] {
                let base_lo = (k_step * 16) * 32 + col_off;
                let base_hi = (k_step * 16 + 8) * 32 + col_off;
                emit_lut_pair_to_b32(base_lo, b_lo_r, out);
                emit_lut_pair_to_b32(base_hi, b_hi_r, out);
                let d0 = n_sub * 4;
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%f{d0}, %f{}, %f{}, %f{}}}, {{%rb8, %rb9, %rb10, %rb11}}, {{{b_lo_r}, {b_hi_r}}}, {{%f{d0}, %f{}, %f{}, %f{}}};",
                    d0 + 1,
                    d0 + 2,
                    d0 + 3,
                    d0 + 1,
                    d0 + 2,
                    d0 + 3
                );
            }
        }
    } else {
        for kc in 0_u32..4 {
            let rd_a = 16 + kc;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%rb8, %rb9}}, [%rd{rd_a}];"
            );
            for (n_sub, col_off, b_r) in [(0_u32, 0_u32, "%rb12"), (1_u32, 8_u32, "%rb13")] {
                let base = (kc * 8) * 32 + col_off;
                emit_lut_pair_to_b32(base, b_r, out);
                let d0 = n_sub * 4;
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f{d0}, %f{}, %f{}, %f{}}}, {{%rb8, %rb9}}, {{{b_r}}}, {{%f{d0}, %f{}, %f{}, %f{}}};",
                    d0 + 1,
                    d0 + 2,
                    d0 + 3,
                    d0 + 1,
                    d0 + 2,
                    d0 + 3
                );
            }
        }
    }

    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r30, %r30, 32;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd9, 64;");
    let _ = writeln!(out, "    bra L_R3TC_LOOP;");
    let _ = writeln!(out);

    emit_16x32_mma_epilogue_store(bias_param_idx.is_some(), epilogues, "L_R3TC_DONE", out);
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

fn emit_lut_pair_to_b32(base_off: u32, dst_rb: &str, out: &mut String) {
    let off_k1 = base_off + 32;
    let _ = writeln!(out, "    ld.shared.u8 %r52, [%rd15+{base_off}];");
    let _ = writeln!(out, "    ld.shared.u8 %r53, [%rd20+{base_off}];");
    let _ = writeln!(out, "    shl.b32 %r52, %r52, 3;");
    let _ = writeln!(out, "    add.u32 %r52, %r52, %r53;");
    let _ = writeln!(out, "    shl.b32 %r52, %r52, 1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r52;");
    let _ = writeln!(out, "    add.u64 %rd22, %rd7, %rd22;");
    let _ = writeln!(out, "    ld.shared.u16 %rh8, [%rd22];");

    let _ = writeln!(out, "    ld.shared.u8 %r52, [%rd15+{off_k1}];");
    let _ = writeln!(out, "    ld.shared.u8 %r53, [%rd20+{off_k1}];");
    let _ = writeln!(out, "    shl.b32 %r52, %r52, 3;");
    let _ = writeln!(out, "    add.u32 %r52, %r52, %r53;");
    let _ = writeln!(out, "    shl.b32 %r52, %r52, 1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd22, %r52;");
    let _ = writeln!(out, "    add.u64 %rd22, %rd7, %rd22;");
    let _ = writeln!(out, "    ld.shared.u16 %rh9, [%rd22];");
    let _ = writeln!(out, "    mov.b32 {dst_rb}, {{%rh8, %rh9}};");
}

/// Warp-speed `TwoBitFast` Branchless Bit-Parallel Unpacker fused directly into `mma.sync`!
///
/// - **Geometry:** `BM=32, BN=64, BK=32`, 4 warps = `128` threads (`block=(128,1,1)`), `1x4` warp
///   tiling (`32x16` per warp = `2x2` `m16n8` outer product, 16 FP32 accumulators/thread), double-
///   buffered SRAM (`2 * (2048 B A + 512 B packed B) = 5,120 B` total SRAM -> max SM occupancy!).
/// - **Sub-byte HBM->SRAM->REG:** weights remain packed at 2 bits/weight all the way into registers
///   (1 `ld.global.b32` loads 16 weights/thread = 512 B per K-tile — 8x less traffic than FP16 and
///   16x less traffic than FP32!) and each unpacked B fragment is reused across 2 M-tiles (`32` rows),
///   halving unpack ALU per FLOP!
/// - **Branchless Bit-Parallel Unpack:** unpacks 2 trits directly into `f16x2` (`0x3C00`) / `bf16x2`
///   (`0x3F80`) via `mul.lo.u32` + 3-input `lop3.b32 0xFE` with ZERO `div`, ZERO `rem`, ZERO LUT!
fn emit_twobit_mma_entry(
    kernel: &TileKernel,
    target: PtxTarget,
    bias_param_idx: Option<usize>,
    epilogues: &[&EpilogueOp],
    out: &mut String,
) {
    let mma_op = if target.supports_cp_async() {
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
    } else {
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
    };
    let mag_const = if target.supports_cp_async() {
        "0x3F80" // +1.0 bf16
    } else {
        "0x3C00" // +1.0 f16
    };
    let sym = format!("{}_twobit", sanitize_symbol(&kernel.name));

    let _ = writeln!(
        out,
        "// Strata Warp-Speed TwoBitFast TensorCore kernel: @{} | target={} | mma={} | t1.58_reg_unpack=true | layout=twobit_fast | zero_div=true | tile=32x64x32 | block=128x1 | stages=2",
        sym,
        target.sm_str(),
        mma_op
    );
    let _ = writeln!(out, ".visible .entry {sym}(");
    let _ = writeln!(out, "    .param .u64 param_a,");
    let _ = writeln!(out, "    .param .u64 param_b,");
    if bias_param_idx.is_some() {
        let _ = writeln!(out, "    .param .u64 param_bias,");
    }
    let _ = writeln!(out, "    .param .u64 param_out,");
    let _ = writeln!(out, "    .param .u32 param_m,");
    let _ = writeln!(out, "    .param .u32 param_k,");
    let _ = writeln!(out, "    .param .u32 param_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<22>;");
    let _ = writeln!(out, "    .reg .u16 %rh<8>;");
    let _ = writeln!(out, "    .reg .u32 %r<44>;");
    let _ = writeln!(out, "    .reg .b32 %rb<28>;");
    let _ = writeln!(out, "    .reg .u64 %rd<26>;");
    // %f0..%f15 = 2x2 m16n8 accumulators (m0n0, m0n1, m1n0, m1n1), %f16..%f27 = epilogue scratch
    let _ = writeln!(out, "    .reg .f32 %f<28>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_a[4096];"); // 2 stages x 2048 B (32x32 half)
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_b[1024];"); // 2 stages x 512 B (32x64 packed 2b!)
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [param_a];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [param_b];");
    if bias_param_idx.is_some() {
        let _ = writeln!(out, "    ld.param.u64 %rd2, [param_bias];");
    }
    let _ = writeln!(out, "    ld.param.u64 %rd3, [param_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [param_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [param_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [param_n];");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // tid in 0..127
    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r4, %r4, 6;"); // cta_n = ctaid.x * 64
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, 5;"); // cta_m = ctaid.y * 32
    let _ = writeln!(out, "    shr.u32 %r6, %r3, 5;"); // warp_id in 0..3
    let _ = writeln!(out, "    and.b32 %r7, %r3, 31;"); // lane in 0..31
    let _ = writeln!(out, "    shr.u32 %r8, %r7, 2;"); // group_id in 0..7
    let _ = writeln!(out, "    and.b32 %r9, %r7, 3;"); // t_in_group in 0..3
    let _ = writeln!(out, "    shl.b32 %r10, %r8, 1;"); // bit_shift = group_id * 2 (0..14)

    // Alignment predicates: p0=(K%8==0), p1=(N%16==0), p2=(N%2==0)
    let _ = writeln!(out, "    and.b32 %r11, %r1, 7;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r11, 0;");
    let _ = writeln!(out, "    and.b32 %r12, %r2, 15;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r12, 0;");
    let _ = writeln!(out, "    and.b32 %r13, %r2, 1;");
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r13, 0;");

    let _ = writeln!(out, "    mov.u64 %rd4, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd5, smem_b;");

    // Precompute A `ldmatrix.x4` stage-0 pointers (`%rd16..%rd19`): lane 0..31 directly selects rows 0..31!
    let _ = writeln!(out, "    and.b32 %r15, %r7, 3;");
    let _ = writeln!(out, "    shl.b32 %r16, %r7, 2;");
    for kc in 0_u32..4 {
        let rd_a = 16 + kc;
        if kc == 0 {
            let _ = writeln!(out, "    add.u32 %r17, %r16, %r15;");
        } else {
            let _ = writeln!(out, "    xor.b32 %r18, %r15, {kc};");
            let _ = writeln!(out, "    add.u32 %r17, %r16, %r18;");
        }
        let _ = writeln!(out, "    shl.b32 %r17, %r17, 4;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd{rd_a}, %r17;");
        let _ = writeln!(out, "    add.u64 %rd{rd_a}, %rd4, %rd{rd_a};");
    }

    // Precompute A global & SRAM write pointers (128 threads x 16B = 32x32 half = 2048 B)
    let _ = writeln!(out, "    shr.u32 %r19, %r3, 2;"); // a_m in 0..31
    let _ = writeln!(out, "    and.b32 %r20, %r3, 3;"); // a_kc in 0..3
    let _ = writeln!(out, "    shl.b32 %r21, %r20, 3;"); // a_k0
    let _ = writeln!(out, "    and.b32 %r22, %r19, 3;");
    let _ = writeln!(out, "    xor.b32 %r22, %r20, %r22;");
    let _ = writeln!(out, "    shl.b32 %r23, %r19, 2;");
    let _ = writeln!(out, "    add.u32 %r23, %r23, %r22;");
    let _ = writeln!(out, "    shl.b32 %r23, %r23, 4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd6, %r23;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd4, %rd6;"); // smem_a_wr_stage0
    let _ = writeln!(out, "    add.u32 %r24, %r5, %r19;");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r24, %r0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r24, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd8, %r21;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd8;");
    let _ = writeln!(out, "    shl.b64 %rd7, %rd7, 1;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd0, %rd7;"); // gmem_a ptr

    // Precompute B packed global & SRAM write pointers (128 threads x 1 u32 = 32x64 packed 2-bit = 512 B!)
    // `b_k = tid >> 2` (0..31), `b_w = tid & 3` (0..3 -> cols 0..15, 16..31, 32..47, 48..63).
    let _ = writeln!(out, "    shr.u32 %r25, %r3, 2;"); // b_k in 0..31
    let _ = writeln!(out, "    and.b32 %r26, %r3, 3;"); // b_w in 0..3
    let _ = writeln!(out, "    shl.b32 %r27, %r26, 4;");
    let _ = writeln!(out, "    add.u32 %r27, %r4, %r27;"); // g_b_n0 = cta_n + b_w*16
    let _ = writeln!(out, "    add.u32 %r28, %r27, 15;");
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r28, %r2;");
    let _ = writeln!(out, "    and.pred %p4, %p1, %p4;"); // fast aligned u32 B load ok!
    let _ = writeln!(out, "    shl.b32 %r29, %r3, 2;"); // tid * 4 B inside 512B stage
    let _ = writeln!(out, "    cvt.u64.u32 %rd9, %r29;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd5, %rd9;"); // smem_b_wr_stage0

    // Fast aligned B pointer: row_bytes = N >> 2, col_bytes = g_b_n0 >> 2.
    let _ = writeln!(out, "    shr.u32 %r30, %r2, 2;"); // row_bytes (when N%16==0)
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r25, %r30;");
    let _ = writeln!(out, "    shr.u32 %r31, %r27, 2;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd11, %r31;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd11;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd10;"); // gmem_b_fast ptr at k0=0
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r30, 32;"); // 32 rows stride in packed bytes!

    // B lane read pointer inside stage 0: row `t*2` is `(t*2)*16 = t*32`, plus `warp_id*4`!
    let _ = writeln!(out, "    shl.b32 %r32, %r9, 5;");
    let _ = writeln!(out, "    shl.b32 %r33, %r6, 2;");
    let _ = writeln!(out, "    add.u32 %r32, %r32, %r33;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r32;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd5, %rd13;"); // smem_b_rd_stage0

    let zero_hex = ptx_f32_hex(0.0);
    for acc in 0..16 {
        let _ = writeln!(out, "    mov.f32 %f{acc}, {zero_hex};");
    }
    let _ = writeln!(out, "    mov.u32 %r34, 0;"); // k0 = 0
    let _ = writeln!(out, "    setp.ge.u32 %p5, %r34, %r1;");
    let _ = writeln!(out, "    @%p5 bra L_TB_DONE;");
    let _ = writeln!(out);

    // ---- PROLOGUE: Stage k0 = 0 into stage 0 ----
    emit_tb_prefetch("PRO", 0, 0, target, out);
    emit_tb_commit(0, 0, target, out);
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out);

    // ---- DOUBLE-BUFFERED PING-PONG K-LOOP (1 `bar.sync` per tile, ZERO div/rem, ZERO LUT!) ----
    let _ = writeln!(out, "L_TB_LOOP:");
    emit_tb_half_step(0, 0, 2048, 512, "S0", mag_const, target, out);
    emit_tb_half_step(2048, 512, 0, 0, "S1", mag_const, target, out);
    let _ = writeln!(out, "    bra L_TB_LOOP;");
    let _ = writeln!(out);

    emit_32x64_mma_epilogue_store(bias_param_idx.is_some(), epilogues, "L_TB_DONE", out);
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

#[allow(clippy::too_many_arguments)]
fn emit_tb_half_step(
    cur_a: u32,
    cur_b: u32,
    next_a: u32,
    next_b: u32,
    tag: &str,
    mag_const: &str,
    target: PtxTarget,
    out: &mut String,
) {
    let _ = writeln!(out, "    add.u32 %r34, %r34, 32;");
    let _ = writeln!(out, "    setp.lt.u32 %p15, %r34, %r1;");
    let _ = writeln!(out, "    @!%p15 bra L_TB_COMP_{tag};");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, 64;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd12;");
    emit_tb_prefetch(tag, next_a, next_b, target, out);

    let _ = writeln!(out, "L_TB_COMP_{tag}:");
    if target.supports_cp_async() {
        for k_step in 0_u32..2 {
            let rd_a_lo = 16 + k_step * 2;
            let rd_a_hi = rd_a_lo + 1;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd{rd_a_lo}+{cur_a}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb12, %rb13, %rb14, %rb15}}, [%rd{rd_a_hi}+{cur_a}];"
            );
            emit_tb_unpack_2x8(cur_b + k_step * 256, "%rb16", "%rb18", mag_const, out);
            emit_tb_unpack_2x8(cur_b + k_step * 256 + 128, "%rb17", "%rb19", mag_const, out);
            let _ = writeln!(
                out,
                "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%f0, %f1, %f2, %f3}}, {{%rb8, %rb9, %rb12, %rb13}}, {{%rb16, %rb17}}, {{%f0, %f1, %f2, %f3}};"
            );
            let _ = writeln!(
                out,
                "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%f4, %f5, %f6, %f7}}, {{%rb8, %rb9, %rb12, %rb13}}, {{%rb18, %rb19}}, {{%f4, %f5, %f6, %f7}};"
            );
            let _ = writeln!(
                out,
                "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%f8, %f9, %f10, %f11}}, {{%rb10, %rb11, %rb14, %rb15}}, {{%rb16, %rb17}}, {{%f8, %f9, %f10, %f11}};"
            );
            let _ = writeln!(
                out,
                "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%f12, %f13, %f14, %f15}}, {{%rb10, %rb11, %rb14, %rb15}}, {{%rb18, %rb19}}, {{%f12, %f13, %f14, %f15}};"
            );
        }
    } else {
        for kc in 0_u32..4 {
            let rd_a = 16 + kc;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd{rd_a}+{cur_a}];"
            );
            emit_tb_unpack_2x8(cur_b + kc * 128, "%rb16", "%rb18", mag_const, out);
            let _ = writeln!(
                out,
                "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f0, %f1, %f2, %f3}}, {{%rb8, %rb9}}, {{%rb16}}, {{%f0, %f1, %f2, %f3}};"
            );
            let _ = writeln!(
                out,
                "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f4, %f5, %f6, %f7}}, {{%rb8, %rb9}}, {{%rb18}}, {{%f4, %f5, %f6, %f7}};"
            );
            let _ = writeln!(
                out,
                "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f8, %f9, %f10, %f11}}, {{%rb10, %rb11}}, {{%rb16}}, {{%f8, %f9, %f10, %f11}};"
            );
            let _ = writeln!(
                out,
                "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f12, %f13, %f14, %f15}}, {{%rb10, %rb11}}, {{%rb18}}, {{%f12, %f13, %f14, %f15}};"
            );
        }
    }

    let _ = writeln!(out, "    @!%p15 bra L_TB_DONE;");
    emit_tb_commit(next_a, next_b, target, out);
    let _ = writeln!(out, "    bar.sync 0;");
}

/// Branchless bit-parallel `TwoBitFast` unpacker: unpacks `n_sub=0` (`dst0`) and `n_sub=1` (`dst1`)
/// directly from TWO packed `u32` words in `smem_b` (stride 16 B/row for `BN=64`) into Tensor Core
/// `f16x2` / `bf16x2` registers via `mul.lo.u32` + 3-input `lop3.b32 0xFE` (ZERO `div`/`rem`/`cvt`!).
fn emit_tb_unpack_2x8(b_off: u32, dst0: &str, dst1: &str, mag_const: &str, out: &mut String) {
    let off_k1 = b_off + 16;
    let _ = writeln!(out, "    ld.shared.b32 %rb20, [%rd13+{b_off}];");
    let _ = writeln!(out, "    ld.shared.b32 %rb21, [%rd13+{off_k1}];");
    let _ = writeln!(out, "    shr.b32 %rb20, %rb20, %r10;");
    let _ = writeln!(out, "    shr.b32 %rb21, %rb21, %r10;");
    // Unpack n_sub = 0 from bits 0..1 of %rb20 and %rb21 -> `dst0`
    let _ = writeln!(out, "    and.b32 %rb22, %rb20, 1;");
    let _ = writeln!(out, "    and.b32 %rb23, %rb21, 1;");
    let _ = writeln!(out, "    shl.b32 %rb23, %rb23, 16;");
    let _ = writeln!(out, "    or.b32 %rb22, %rb22, %rb23;");
    let _ = writeln!(out, "    mul.lo.u32 %rb22, %rb22, {mag_const};");
    let _ = writeln!(out, "    and.b32 %rb24, %rb20, 2;");
    let _ = writeln!(out, "    shl.b32 %rb24, %rb24, 14;");
    let _ = writeln!(out, "    and.b32 %rb25, %rb21, 2;");
    let _ = writeln!(out, "    shl.b32 %rb25, %rb25, 30;");
    let _ = writeln!(out, "    lop3.b32 {dst0}, %rb22, %rb24, %rb25, 0xFE;");
    // Unpack n_sub = 1 from bits 16..17 of %rb20 and %rb21 -> `dst1`
    let _ = writeln!(out, "    shr.b32 %rb20, %rb20, 16;");
    let _ = writeln!(out, "    shr.b32 %rb21, %rb21, 16;");
    let _ = writeln!(out, "    and.b32 %rb22, %rb20, 1;");
    let _ = writeln!(out, "    and.b32 %rb23, %rb21, 1;");
    let _ = writeln!(out, "    shl.b32 %rb23, %rb23, 16;");
    let _ = writeln!(out, "    or.b32 %rb22, %rb22, %rb23;");
    let _ = writeln!(out, "    mul.lo.u32 %rb22, %rb22, {mag_const};");
    let _ = writeln!(out, "    and.b32 %rb24, %rb20, 2;");
    let _ = writeln!(out, "    shl.b32 %rb24, %rb24, 14;");
    let _ = writeln!(out, "    and.b32 %rb25, %rb21, 2;");
    let _ = writeln!(out, "    shl.b32 %rb25, %rb25, 30;");
    let _ = writeln!(out, "    lop3.b32 {dst1}, %rb22, %rb24, %rb25, 0xFE;");
}

fn emit_tb_prefetch(tag: &str, a_off: u32, b_off: u32, target: PtxTarget, out: &mut String) {
    // Load A[g_a_m, k0 + a_k0 .. +7] (16 B)
    let _ = writeln!(out, "    add.u32 %r35, %r34, %r21;");
    let _ = writeln!(out, "    add.u32 %r36, %r35, 7;");
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r36, %r1;");
    let _ = writeln!(out, "    and.pred %p7, %p0, %p3;");
    let _ = writeln!(out, "    and.pred %p7, %p7, %p6;");
    if target.supports_cp_async() {
        let _ = writeln!(out, "    add.u64 %rd14, %rd6, {a_off};");
        let _ = writeln!(
            out,
            "    @%p7 cp.async.ca.shared.global [%rd14], [%rd7], 16;"
        );
        let _ = writeln!(out, "    @%p7 bra L_TBA_OK_{tag};");
        for j in 0_u32..8 {
            let off = j * 2;
            let _ = writeln!(out, "    mov.u16 %rh{j}, 0;");
            let _ = writeln!(out, "    add.u32 %r37, %r35, {j};");
            let _ = writeln!(out, "    setp.lt.u32 %p8, %r37, %r1;");
            let _ = writeln!(out, "    and.pred %p8, %p3, %p8;");
            let _ = writeln!(out, "    @%p8 ld.global.u16 %rh{j}, [%rd7+{off}];");
        }
        for p in 0_u32..4 {
            let _ = writeln!(
                out,
                "    mov.b32 %rb{p}, {{%rh{}, %rh{}}};",
                p * 2,
                p * 2 + 1
            );
        }
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd14], {{%rb0, %rb1, %rb2, %rb3}};"
        );
        let _ = writeln!(out, "L_TBA_OK_{tag}:");
    } else {
        for p in 0..4 {
            let _ = writeln!(out, "    mov.b32 %rb{p}, 0;");
        }
        let _ = writeln!(out, "    @!%p7 bra L_TBA_SC_{tag};");
        let _ = writeln!(
            out,
            "    ld.global.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd7];"
        );
        let _ = writeln!(out, "    bra L_TBA_OK_{tag};");
        let _ = writeln!(out, "L_TBA_SC_{tag}:");
        let _ = writeln!(out, "    @!%p3 bra L_TBA_OK_{tag};");
        for j in 0_u32..8 {
            let off = j * 2;
            let _ = writeln!(out, "    mov.u16 %rh{j}, 0;");
            let _ = writeln!(out, "    add.u32 %r37, %r35, {j};");
            let _ = writeln!(out, "    setp.lt.u32 %p8, %r37, %r1;");
            let _ = writeln!(out, "    @%p8 ld.global.u16 %rh{j}, [%rd7+{off}];");
        }
        for p in 0_u32..4 {
            let _ = writeln!(
                out,
                "    mov.b32 %rb{p}, {{%rh{}, %rh{}}};",
                p * 2,
                p * 2 + 1
            );
        }
        let _ = writeln!(out, "L_TBA_OK_{tag}:");
    }

    // Load 16 packed 2-bit B weights (ONLY 1 `u32` = 4 bytes!) into `%rb4` (or `cp.async` 4B on sm_80+)
    let _ = writeln!(out, "    add.u32 %r38, %r34, %r25;"); // g_b_k
    let _ = writeln!(out, "    setp.lt.u32 %p9, %r38, %r1;");
    let _ = writeln!(out, "    and.pred %p10, %p4, %p9;");
    if target.supports_cp_async() {
        let _ = writeln!(out, "    add.u64 %rd15, %rd9, {b_off};");
        let _ = writeln!(
            out,
            "    @%p10 cp.async.ca.shared.global [%rd15], [%rd10], 4;"
        );
        let _ = writeln!(out, "    @%p10 bra L_TBB_OK_{tag};");
        emit_tb_scalar_b_word(tag, out);
        let _ = writeln!(out, "    st.shared.b32 [%rd15], %rb4;");
        let _ = writeln!(out, "L_TBB_OK_{tag}:");
        let _ = writeln!(out, "    cp.async.commit_group;");
    } else {
        let _ = writeln!(out, "    mov.b32 %rb4, 0;");
        let _ = writeln!(out, "    @!%p10 bra L_TBB_SC_{tag};");
        let _ = writeln!(out, "    ld.global.b32 %rb4, [%rd10];");
        let _ = writeln!(out, "    bra L_TBB_OK_{tag};");
        let _ = writeln!(out, "L_TBB_SC_{tag}:");
        emit_tb_scalar_b_word(tag, out);
        let _ = writeln!(out, "L_TBB_OK_{tag}:");
    }
}

/// Safe unaligned/edge fallback assembling 16 packed 2-bit trits into `%rb4` with ZERO `div`/`rem`.
fn emit_tb_scalar_b_word(tag: &str, out: &mut String) {
    let _ = writeln!(out, "    mov.b32 %rb4, 0;");
    let _ = writeln!(out, "    @!%p9 bra L_TBB_SC_END_{tag};");
    let _ = writeln!(out, "    mul.lo.u32 %r39, %r38, %r2;");
    for c in 0_u32..16 {
        let sh_out = c * 2;
        let _ = writeln!(out, "    add.u32 %r40, %r27, {c};");
        let _ = writeln!(out, "    setp.lt.u32 %p11, %r40, %r2;");
        let _ = writeln!(out, "    @!%p11 bra L_TBB_SC_END_{tag};");
        let _ = writeln!(out, "    add.u32 %r41, %r39, %r40;");
        let _ = writeln!(out, "    shr.u32 %r42, %r41, 2;");
        let _ = writeln!(out, "    and.b32 %r43, %r41, 3;");
        let _ = writeln!(out, "    shl.b32 %r43, %r43, 1;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd21, %r42;");
        let _ = writeln!(out, "    add.u64 %rd21, %rd1, %rd21;");
        let _ = writeln!(out, "    ld.global.u8 %r42, [%rd21];");
        let _ = writeln!(out, "    shr.u32 %r42, %r42, %r43;");
        let _ = writeln!(out, "    and.b32 %r42, %r42, 3;");
        if sh_out > 0 {
            let _ = writeln!(out, "    shl.b32 %r42, %r42, {sh_out};");
        }
        let _ = writeln!(out, "    or.b32 %rb4, %rb4, %r42;");
    }
    let _ = writeln!(out, "L_TBB_SC_END_{tag}:");
}

fn emit_tb_commit(a_off: u32, b_off: u32, target: PtxTarget, out: &mut String) {
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cp.async.wait_group 0;");
    } else {
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd6+{a_off}], {{%rb0, %rb1, %rb2, %rb3}};"
        );
        let _ = writeln!(out, "    st.shared.b32 [%rd9+{b_off}], %rb4;");
    }
}

/// Shared epilogue + vectorized store for `16x32` 2-warp Tensor Core kernels (`%f0..%f7`).
fn emit_16x32_mma_epilogue_store(
    has_bias: bool,
    epilogues: &[&EpilogueOp],
    done_label: &str,
    out: &mut String,
) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(out, "{done_label}:");
    // `base_m = cta_m + group_id`, `base_n = cta_n + warp_id*16 + t_in_group*2`.
    let _ = writeln!(out, "    add.u32 %r35, %r5, %r8;");
    let _ = writeln!(out, "    shl.b32 %r36, %r6, 4;");
    let _ = writeln!(out, "    add.u32 %r36, %r4, %r36;");
    let _ = writeln!(out, "    shl.b32 %r37, %r9, 1;");
    let _ = writeln!(out, "    add.u32 %r36, %r36, %r37;");

    for n_sub in 0_u32..2 {
        let d0 = n_sub * 4;
        let col_add = n_sub * 8;
        for half_row in 0_u32..2 {
            let row_add = half_row * 8;
            let fa = d0 + half_row * 2;
            let fb = fa + 1;
            let tag = format!("N{n_sub}_H{half_row}");
            let _ = writeln!(out, "    add.u32 %r38, %r35, {row_add};");
            let _ = writeln!(out, "    setp.lt.u32 %p17, %r38, %r0;");
            let _ = writeln!(out, "    @!%p17 bra L_E16_{tag}_DONE;");
            let _ = writeln!(out, "    add.u32 %r39, %r36, {col_add};");
            let _ = writeln!(out, "    setp.lt.u32 %p18, %r39, %r2;");
            let _ = writeln!(out, "    @!%p18 bra L_E16_{tag}_DONE;");
            let _ = writeln!(out, "    mul.lo.u32 %r40, %r38, %r2;");
            let _ = writeln!(out, "    add.u32 %r40, %r40, %r39;");
            let _ = writeln!(out, "    mul.wide.u32 %rd23, %r40, 4;");
            let _ = writeln!(out, "    add.u32 %r41, %r39, 1;");
            let _ = writeln!(out, "    setp.lt.u32 %p19, %r41, %r2;");

            for (c_off, f_reg, col_pred) in [(0_u32, fa, "%p18"), (4_u32, fb, "%p19")] {
                let acc = format!("%f{f_reg}");
                if has_bias {
                    let _ = writeln!(out, "    mov.f32 %f8, {zero_hex};");
                    let _ = writeln!(out, "    add.u64 %rd24, %rd2, %rd23;");
                    let _ = writeln!(out, "    @{col_pred} ld.global.f32 %f8, [%rd24+{c_off}];");
                    let _ = writeln!(out, "    add.f32 {acc}, {acc}, %f8;");
                }
                for ep in epilogues {
                    match ep {
                        EpilogueOp::AddBiasParam { .. } | EpilogueOp::Cast(_) => {}
                        EpilogueOp::AddScalar { scalar } => {
                            let _ = writeln!(
                                out,
                                "    add.f32 {acc}, {acc}, {};",
                                ptx_f32_hex(*scalar as f32)
                            );
                        }
                        EpilogueOp::MulScalar { scalar } => {
                            let _ = writeln!(
                                out,
                                "    mul.f32 {acc}, {acc}, {};",
                                ptx_f32_hex(*scalar as f32)
                            );
                        }
                        EpilogueOp::Unary(u) => emit_unary_in_reg(*u, &acc, "%f9", "%p20", out),
                    }
                }
            }

            let _ = writeln!(out, "    add.u64 %rd24, %rd3, %rd23;");
            let _ = writeln!(out, "    and.pred %p21, %p2, %p19;");
            let _ = writeln!(out, "    @!%p21 bra L_E16_{tag}_SC;");
            let _ = writeln!(out, "    st.global.v2.f32 [%rd24], {{%f{fa}, %f{fb}}};");
            let _ = writeln!(out, "    bra L_E16_{tag}_DONE;");
            let _ = writeln!(out, "L_E16_{tag}_SC:");
            let _ = writeln!(out, "    st.global.f32 [%rd24], %f{fa};");
            let _ = writeln!(out, "    @%p19 st.global.f32 [%rd24+4], %f{fb};");
            let _ = writeln!(out, "L_E16_{tag}_DONE:");
        }
    }
}

/// Epilogue + vectorized store for `32x64` 4-warp Tensor Core `TwoBitFast` kernel (`%f0..%f15`, `2x2` tiles).
fn emit_32x64_mma_epilogue_store(
    has_bias: bool,
    epilogues: &[&EpilogueOp],
    done_label: &str,
    out: &mut String,
) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(out, "{done_label}:");
    // `base_m = cta_m + group_id`, `base_n = cta_n + warp_id*16 + t_in_group*2`.
    let _ = writeln!(out, "    add.u32 %r35, %r5, %r8;");
    let _ = writeln!(out, "    shl.b32 %r36, %r6, 4;");
    let _ = writeln!(out, "    add.u32 %r36, %r4, %r36;");
    let _ = writeln!(out, "    shl.b32 %r37, %r9, 1;");
    let _ = writeln!(out, "    add.u32 %r36, %r36, %r37;");

    for m_sub in 0_u32..2 {
        for n_sub in 0_u32..2 {
            let d0 = (m_sub * 2 + n_sub) * 4;
            let col_add = n_sub * 8;
            for half_row in 0_u32..2 {
                let row_add = m_sub * 16 + half_row * 8;
                let fa = d0 + half_row * 2;
                let fb = fa + 1;
                let tag = format!("M{m_sub}_N{n_sub}_H{half_row}");
                let _ = writeln!(out, "    add.u32 %r38, %r35, {row_add};");
                let _ = writeln!(out, "    setp.lt.u32 %p17, %r38, %r0;");
                let _ = writeln!(out, "    @!%p17 bra L_E32_{tag}_DONE;");
                let _ = writeln!(out, "    add.u32 %r39, %r36, {col_add};");
                let _ = writeln!(out, "    setp.lt.u32 %p18, %r39, %r2;");
                let _ = writeln!(out, "    @!%p18 bra L_E32_{tag}_DONE;");
                let _ = writeln!(out, "    mul.lo.u32 %r40, %r38, %r2;");
                let _ = writeln!(out, "    add.u32 %r40, %r40, %r39;");
                let _ = writeln!(out, "    mul.wide.u32 %rd23, %r40, 4;");
                let _ = writeln!(out, "    add.u32 %r41, %r39, 1;");
                let _ = writeln!(out, "    setp.lt.u32 %p19, %r41, %r2;");

                for (c_off, f_reg, col_pred) in [(0_u32, fa, "%p18"), (4_u32, fb, "%p19")] {
                    let acc = format!("%f{f_reg}");
                    if has_bias {
                        let _ = writeln!(out, "    mov.f32 %f16, {zero_hex};");
                        let _ = writeln!(out, "    add.u64 %rd24, %rd2, %rd23;");
                        let _ =
                            writeln!(out, "    @{col_pred} ld.global.f32 %f16, [%rd24+{c_off}];");
                        let _ = writeln!(out, "    add.f32 {acc}, {acc}, %f16;");
                    }
                    for ep in epilogues {
                        match ep {
                            EpilogueOp::AddBiasParam { .. } | EpilogueOp::Cast(_) => {}
                            EpilogueOp::AddScalar { scalar } => {
                                let _ = writeln!(
                                    out,
                                    "    add.f32 {acc}, {acc}, {};",
                                    ptx_f32_hex(*scalar as f32)
                                );
                            }
                            EpilogueOp::MulScalar { scalar } => {
                                let _ = writeln!(
                                    out,
                                    "    mul.f32 {acc}, {acc}, {};",
                                    ptx_f32_hex(*scalar as f32)
                                );
                            }
                            EpilogueOp::Unary(u) => {
                                emit_unary_in_reg(*u, &acc, "%f17", "%p20", out)
                            }
                        }
                    }
                }

                let _ = writeln!(out, "    add.u64 %rd24, %rd3, %rd23;");
                let _ = writeln!(out, "    and.pred %p21, %p2, %p19;");
                let _ = writeln!(out, "    @!%p21 bra L_E32_{tag}_SC;");
                let _ = writeln!(out, "    st.global.v2.f32 [%rd24], {{%f{fa}, %f{fb}}};");
                let _ = writeln!(out, "    bra L_E32_{tag}_DONE;");
                let _ = writeln!(out, "L_E32_{tag}_SC:");
                let _ = writeln!(out, "    st.global.f32 [%rd24], %f{fa};");
                let _ = writeln!(out, "    @%p19 st.global.f32 [%rd24+4], %f{fb};");
                let _ = writeln!(out, "L_E32_{tag}_DONE:");
            }
        }
    }
}
