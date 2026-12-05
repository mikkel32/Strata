use std::fmt::Write;

use strata_ir::UnaryOp;

use crate::emit_gemm::{emit_unary_in_reg, ptx_f32_hex, sanitize_symbol};
use crate::target::PtxTarget;

/// Emit Strata's **Crown Jewel Kernel**: Fused Zero-Padding `Jagged` CSR MoE + `t1.58 TwoBitFast`
/// Branchless Register Unpack (`lop3.b32`, zero `div`/`rem`) + Warp-Level Tensor Core (`ldmatrix.x4`
/// + `mma.sync`) with double-buffered XOR-swizzled SRAM (`BM=32, BN=64, BK=32`, `block=(128,1,1)`).
///
/// Combines all four Strata differentiators into one verified PTX kernel:
/// 1. **Zero-padding CSR `Jagged` dispatch:** `expert_id = %ctaid.z`, reads `offsets[e]..offsets[e+1]`,
///    and performs a deadlock-free uniform whole-CTA exit when `cta_m >= expert_tokens` (skipping
///    empty experts and short Zipfian tails with zero wasted work).
/// 2. **Sub-byte `t1.58 TwoBitFast` weights (`2 bits/weight`):** Expert weights travel packed from
///    `HBM -> SRAM -> REG` (`8x` less weight traffic than FP16/BF16, `16x` less than FP32!).
/// 3. **Branchless bit-parallel `lop3.b32` unpack:** Expands 2 trits directly into `f16x2` (`sm_75`)
///    or `bf16x2` (`sm_80`/`sm_90`) with ZERO `div`, ZERO `rem`, and ZERO LUT.
/// 4. **Tensor Core `ldmatrix.x4` + `mma.sync`:** `1x4` warp grid (`32x16` per warp = `2x2` `m16n8`
///    outer product reusing each unpacked B fragment across 32 rows!), `cp.async` on `sm_80`/`sm_90`,
///    and fused in-register activation (`silu`/`relu`/`gelu`/etc.) + `st.global.v2.f32` stores.
///
/// Launch geometry:
/// - `grid = (ceil(D_out / 64), ceil(max_expert_tokens / 32), num_experts)`
/// - `block = (128, 1, 1)` (4 warps, `5,120 B` double-buffered SRAM)
/// - `param_x_half`: `[total_routed, D_in]` FP16 (`sm_75`) or BF16 (`sm_80`/`sm_90`) activations
/// - `param_offsets`: `[num_experts + 1]` CSR `u32` expert offsets
/// - `param_w_twobit`: `[num_experts, ceil(D_in * D_out / 4)]` packed `TwoBitFast` `u8` weights
///   (contiguous per-expert stride `D_in * D_out` elements = `(D_in * D_out) / 4` bytes when `D_out%16==0`)
/// - `param_out`: `[total_routed, D_out]` FP32 output
pub(crate) fn emit_jagged_t158_mma_entry(
    name: &str,
    activation: Option<UnaryOp>,
    target: PtxTarget,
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
    let sym = sanitize_symbol(name);

    let _ = writeln!(
        out,
        "// Strata Crown Jewel Fused Jagged+t1.58+MMA TensorCore MoE: @{} | target={} | mma={} | t1.58_reg_unpack=true | layout=twobit_fast | zero_div=true | tile=32x64x32 | block=128x1 | stages=2 | act={:?}",
        sym,
        target.sm_str(),
        mma_op,
        activation
    );
    let _ = writeln!(out, ".visible .entry {sym}(");
    let _ = writeln!(out, "    .param .u64 param_x_half,");
    let _ = writeln!(out, "    .param .u64 param_offsets,");
    let _ = writeln!(out, "    .param .u64 param_w_twobit,");
    let _ = writeln!(out, "    .param .u64 param_out,");
    let _ = writeln!(out, "    .param .u32 param_d_in,");
    let _ = writeln!(out, "    .param .u32 param_d_out");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<24>;");
    let _ = writeln!(out, "    .reg .u16 %rh<8>;");
    let _ = writeln!(out, "    .reg .u32 %r<48>;");
    let _ = writeln!(out, "    .reg .b32 %rb<28>;");
    let _ = writeln!(out, "    .reg .u64 %rd<28>;");
    // %f0..%f15 = 2x2 m16n8 accumulators, %f16..%f27 = activation epilogue scratch
    let _ = writeln!(out, "    .reg .f32 %f<28>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_a[4096];"); // 2 stages x 2048 B (32x32 half)
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_b[1024];"); // 2 stages x 512 B (32x64 2-bit!)
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [param_x_half];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [param_offsets];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [param_w_twobit];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [param_out];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [param_d_in];"); // K = D_in
    let _ = writeln!(out, "    ld.param.u32 %r2, [param_d_out];"); // N = D_out

    // ---- ZERO-PADDING CSR EXPERT SLICE DISPATCH (UNIFORM EARLY EXIT) ----
    let _ = writeln!(out, "    mov.u32 %r44, %ctaid.z;"); // expert_id
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r44, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd1, %rd20;");
    let _ = writeln!(out, "    ld.global.u32 %r45, [%rd20];"); // start_slot
    let _ = writeln!(out, "    ld.global.u32 %r46, [%rd20+4];"); // end_slot
    let _ = writeln!(out, "    sub.u32 %r0, %r46, %r45;"); // M = expert_tokens
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, 5;"); // cta_m = ctaid.y * 32
    let _ = writeln!(out, "    setp.ge.u32 %p22, %r5, %r0;");
    let _ = writeln!(out, "    @%p22 bra L_JT_EXIT;");
    let _ = writeln!(out);

    // Offset param_x_half and param_out to this expert's CSR start_slot, and compute W[expert_id] base!
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r45, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd21, %rd21, 1;"); // start_slot * D_in * 2 bytes (half)
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd21;");
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r45, %r2;");
    let _ = writeln!(out, "    shl.b64 %rd22, %rd22, 2;"); // start_slot * D_out * 4 bytes (f32)
    let _ = writeln!(out, "    add.u64 %rd3, %rd3, %rd22;");
    // Expert weight element offset = expert_id * D_in * D_out; byte offset = elem_offset >> 2
    // (when each expert is packed independently with byte stride = ceil(D_in * D_out / 4) -> `(D_in*D_out + 3) >> 2`)
    let _ = writeln!(out, "    mul.wide.u32 %rd25, %r1, %r2;"); // D_in * D_out
    let _ = writeln!(out, "    add.u64 %rd25, %rd25, 3;");
    let _ = writeln!(out, "    shr.u64 %rd25, %rd25, 2;"); // expert_packed_bytes = ceil(D_in*D_out / 4)
    let _ = writeln!(out, "    cvt.u64.u32 %rd26, %r44;");
    let _ = writeln!(out, "    mul.lo.u64 %rd25, %rd25, %rd26;");
    let _ = writeln!(out, "    add.u64 %rd1, %rd2, %rd25;"); // %rd1 = W[expert_id] packed TwoBitFast base!

    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // tid in 0..127
    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r4, %r4, 6;"); // cta_n = ctaid.x * 64
    let _ = writeln!(out, "    shr.u32 %r6, %r3, 5;"); // warp_id in 0..3
    let _ = writeln!(out, "    and.b32 %r7, %r3, 31;"); // lane in 0..31
    let _ = writeln!(out, "    shr.u32 %r8, %r7, 2;"); // group_id in 0..7
    let _ = writeln!(out, "    and.b32 %r9, %r7, 3;"); // t_in_group in 0..3
    let _ = writeln!(out, "    shl.b32 %r10, %r8, 1;"); // bit_shift = group_id * 2

    // Alignment predicates: p0=(K%8==0), p1=(N%16==0), p2=(N%2==0)
    let _ = writeln!(out, "    and.b32 %r11, %r1, 7;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r11, 0;");
    let _ = writeln!(out, "    and.b32 %r12, %r2, 15;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r12, 0;");
    let _ = writeln!(out, "    and.b32 %r13, %r2, 1;");
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r13, 0;");

    let _ = writeln!(out, "    mov.u64 %rd4, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd5, smem_b;");

    // Precompute A `ldmatrix.x4` stage-0 pointers (`%rd16..%rd19`): lane 0..31 -> rows 0..31!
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

    // Precompute A global & XOR-swizzled SRAM write pointers (128 threads x 16 B = 32x32 half)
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

    // Precompute B packed TwoBitFast global & SRAM write pointers (128 threads x 4 B = 32x64 2-bit!)
    let _ = writeln!(out, "    shr.u32 %r25, %r3, 2;"); // b_k in 0..31
    let _ = writeln!(out, "    and.b32 %r26, %r3, 3;"); // b_w in 0..3
    let _ = writeln!(out, "    shl.b32 %r27, %r26, 4;");
    let _ = writeln!(out, "    add.u32 %r27, %r4, %r27;"); // g_b_n0 = cta_n + b_w*16
    let _ = writeln!(out, "    add.u32 %r28, %r27, 15;");
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r28, %r2;");
    let _ = writeln!(out, "    and.pred %p4, %p1, %p4;");
    let _ = writeln!(out, "    shl.b32 %r29, %r3, 2;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd9, %r29;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd5, %rd9;"); // smem_b_wr_stage0

    let _ = writeln!(out, "    shr.u32 %r30, %r2, 2;"); // row_bytes (N >> 2)
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r25, %r30;");
    let _ = writeln!(out, "    shr.u32 %r31, %r27, 2;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd11, %r31;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd11;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd10;"); // gmem_b_fast ptr at k0=0
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r30, 32;"); // 32 rows stride in packed bytes

    // B lane read pointer inside stage 0: t*32 + warp_id*4
    let _ = writeln!(out, "    shl.b32 %r32, %r9, 5;");
    let _ = writeln!(out, "    shl.b32 %r33, %r6, 2;");
    let _ = writeln!(out, "    add.u32 %r32, %r32, %r33;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r32;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd5, %rd13;");

    let zero_hex = ptx_f32_hex(0.0);
    for acc in 0..16 {
        let _ = writeln!(out, "    mov.f32 %f{acc}, {zero_hex};");
    }
    let _ = writeln!(out, "    mov.u32 %r34, 0;");
    let _ = writeln!(out, "    setp.ge.u32 %p5, %r34, %r1;");
    let _ = writeln!(out, "    @%p5 bra L_JT_DONE;");
    let _ = writeln!(out);

    // ---- PROLOGUE ----
    emit_jt_prefetch("PRO", 0, 0, target, out);
    emit_jt_commit(0, 0, target, out);
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out);

    // ---- DOUBLE-BUFFERED PING-PONG K-LOOP (1 `bar.sync 0` per tile, ZERO div/rem!) ----
    let _ = writeln!(out, "L_JT_LOOP:");
    emit_jt_half_step(0, 0, 2048, 512, "S0", mag_const, target, out);
    emit_jt_half_step(2048, 512, 0, 0, "S1", mag_const, target, out);
    let _ = writeln!(out, "    bra L_JT_LOOP;");
    let _ = writeln!(out);

    // ---- FUSED IN-REGISTER ACTIVATION & VECTORIZED STORE (`32x64`, 2x2 tiles/warp) ----
    let _ = writeln!(out, "L_JT_DONE:");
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
                let _ = writeln!(out, "    @!%p17 bra L_JTS_{tag}_DONE;");
                let _ = writeln!(out, "    add.u32 %r39, %r36, {col_add};");
                let _ = writeln!(out, "    setp.lt.u32 %p18, %r39, %r2;");
                let _ = writeln!(out, "    @!%p18 bra L_JTS_{tag}_DONE;");
                let _ = writeln!(out, "    mul.lo.u32 %r40, %r38, %r2;");
                let _ = writeln!(out, "    add.u32 %r40, %r40, %r39;");
                let _ = writeln!(out, "    mul.wide.u32 %rd23, %r40, 4;");
                let _ = writeln!(out, "    add.u32 %r41, %r39, 1;");
                let _ = writeln!(out, "    setp.lt.u32 %p19, %r41, %r2;");

                if let Some(act) = activation {
                    emit_unary_in_reg(act, &format!("%f{fa}"), "%f17", "%p20", out);
                    emit_unary_in_reg(act, &format!("%f{fb}"), "%f17", "%p20", out);
                }

                let _ = writeln!(out, "    add.u64 %rd24, %rd3, %rd23;");
                let _ = writeln!(out, "    and.pred %p21, %p2, %p19;");
                let _ = writeln!(out, "    @!%p21 bra L_JTS_{tag}_SC;");
                let _ = writeln!(out, "    st.global.v2.f32 [%rd24], {{%f{fa}, %f{fb}}};");
                let _ = writeln!(out, "    bra L_JTS_{tag}_DONE;");
                let _ = writeln!(out, "L_JTS_{tag}_SC:");
                let _ = writeln!(out, "    st.global.f32 [%rd24], %f{fa};");
                let _ = writeln!(out, "    @%p19 st.global.f32 [%rd24+4], %f{fb};");
                let _ = writeln!(out, "L_JTS_{tag}_DONE:");
            }
        }
    }

    let _ = writeln!(out, "L_JT_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

#[allow(clippy::too_many_arguments)]
fn emit_jt_half_step(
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
    let _ = writeln!(out, "    @!%p15 bra L_JT_COMP_{tag};");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, 64;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd12;");
    emit_jt_prefetch(tag, next_a, next_b, target, out);

    let _ = writeln!(out, "L_JT_COMP_{tag}:");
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
            emit_jt_unpack_2x8(cur_b + k_step * 256, "%rb16", "%rb18", mag_const, out);
            emit_jt_unpack_2x8(cur_b + k_step * 256 + 128, "%rb17", "%rb19", mag_const, out);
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
            emit_jt_unpack_2x8(cur_b + kc * 128, "%rb16", "%rb18", mag_const, out);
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

    let _ = writeln!(out, "    @!%p15 bra L_JT_DONE;");
    emit_jt_commit(next_a, next_b, target, out);
    let _ = writeln!(out, "    bar.sync 0;");
}

fn emit_jt_unpack_2x8(b_off: u32, dst0: &str, dst1: &str, mag_const: &str, out: &mut String) {
    let off_k1 = b_off + 16;
    let _ = writeln!(out, "    ld.shared.b32 %rb20, [%rd13+{b_off}];");
    let _ = writeln!(out, "    ld.shared.b32 %rb21, [%rd13+{off_k1}];");
    let _ = writeln!(out, "    shr.b32 %rb20, %rb20, %r10;");
    let _ = writeln!(out, "    shr.b32 %rb21, %rb21, %r10;");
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

fn emit_jt_prefetch(tag: &str, a_off: u32, b_off: u32, target: PtxTarget, out: &mut String) {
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
        let _ = writeln!(out, "    @%p7 bra L_JTA_OK_{tag};");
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
        let _ = writeln!(out, "L_JTA_OK_{tag}:");
    } else {
        for p in 0..4 {
            let _ = writeln!(out, "    mov.b32 %rb{p}, 0;");
        }
        let _ = writeln!(out, "    @!%p7 bra L_JTA_SC_{tag};");
        let _ = writeln!(
            out,
            "    ld.global.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd7];"
        );
        let _ = writeln!(out, "    bra L_JTA_OK_{tag};");
        let _ = writeln!(out, "L_JTA_SC_{tag}:");
        let _ = writeln!(out, "    @!%p3 bra L_JTA_OK_{tag};");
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
        let _ = writeln!(out, "L_JTA_OK_{tag}:");
    }

    let _ = writeln!(out, "    add.u32 %r38, %r34, %r25;");
    let _ = writeln!(out, "    setp.lt.u32 %p9, %r38, %r1;");
    let _ = writeln!(out, "    and.pred %p10, %p4, %p9;");
    if target.supports_cp_async() {
        let _ = writeln!(out, "    add.u64 %rd15, %rd9, {b_off};");
        let _ = writeln!(
            out,
            "    @%p10 cp.async.ca.shared.global [%rd15], [%rd10], 4;"
        );
        let _ = writeln!(out, "    @%p10 bra L_JTB_OK_{tag};");
        emit_jt_scalar_b_word(tag, out);
        let _ = writeln!(out, "    st.shared.b32 [%rd15], %rb4;");
        let _ = writeln!(out, "L_JTB_OK_{tag}:");
        let _ = writeln!(out, "    cp.async.commit_group;");
    } else {
        let _ = writeln!(out, "    mov.b32 %rb4, 0;");
        let _ = writeln!(out, "    @!%p10 bra L_JTB_SC_{tag};");
        let _ = writeln!(out, "    ld.global.b32 %rb4, [%rd10];");
        let _ = writeln!(out, "    bra L_JTB_OK_{tag};");
        let _ = writeln!(out, "L_JTB_SC_{tag}:");
        emit_jt_scalar_b_word(tag, out);
        let _ = writeln!(out, "L_JTB_OK_{tag}:");
    }
}

fn emit_jt_scalar_b_word(tag: &str, out: &mut String) {
    let _ = writeln!(out, "    mov.b32 %rb4, 0;");
    let _ = writeln!(out, "    @!%p9 bra L_JTB_SC_END_{tag};");
    let _ = writeln!(out, "    mul.lo.u32 %r39, %r38, %r2;");
    for c in 0_u32..16 {
        let sh_out = c * 2;
        let _ = writeln!(out, "    add.u32 %r40, %r27, {c};");
        let _ = writeln!(out, "    setp.lt.u32 %p11, %r40, %r2;");
        let _ = writeln!(out, "    @!%p11 bra L_JTB_SC_END_{tag};");
        let _ = writeln!(out, "    add.u32 %r41, %r39, %r40;");
        let _ = writeln!(out, "    shr.u32 %r42, %r41, 2;");
        let _ = writeln!(out, "    and.b32 %r43, %r41, 3;");
        let _ = writeln!(out, "    shl.b32 %r43, %r43, 1;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd27, %r42;");
        let _ = writeln!(out, "    add.u64 %rd27, %rd1, %rd27;");
        let _ = writeln!(out, "    ld.global.u8 %r42, [%rd27];");
        let _ = writeln!(out, "    shr.u32 %r42, %r42, %r43;");
        let _ = writeln!(out, "    and.b32 %r42, %r42, 3;");
        if sh_out > 0 {
            let _ = writeln!(out, "    shl.b32 %r42, %r42, {sh_out};");
        }
        let _ = writeln!(out, "    or.b32 %rb4, %rb4, %r42;");
    }
    let _ = writeln!(out, "L_JTB_SC_END_{tag}:");
}

fn emit_jt_commit(a_off: u32, b_off: u32, target: PtxTarget, out: &mut String) {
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
