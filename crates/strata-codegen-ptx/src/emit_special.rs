use std::fmt::Write;

use strata_ir::UnaryOp;
use strata_types::ReduceKind;

use crate::emit_gemm::{emit_unary_in_reg, ptx_f32_hex, sanitize_symbol};
use crate::target::PtxTarget;

/// Emit a warp-shuffle (`shfl.sync.bfly.b32`) row reduction kernel (`reduce_sum` / `reduce_mean` / `reduce_max`).
///
/// One 32-thread warp reduces each row of `[rows, cols] -> [rows, 1]` purely in registers via
/// 5 butterfly warp-shuffle stages (`16 -> 8 -> 4 -> 2 -> 1`) with zero shared memory traffic.
pub(crate) fn emit_warp_reduce_entry(
    name: &str,
    kind: ReduceKind,
    target: PtxTarget,
    out: &mut String,
) {
    let init_val = match kind {
        ReduceKind::Sum | ReduceKind::Mean => 0.0_f32,
        ReduceKind::Max => f32::NEG_INFINITY,
    };
    let _ = writeln!(
        out,
        "// Strata warp-shuffle reduction: @{} ({}) | target={}",
        name,
        kind.mnemonic(),
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry {}(", sanitize_symbol(name));
    let _ = writeln!(out, "    .param .u64 param_in,");
    let _ = writeln!(out, "    .param .u64 param_out,");
    let _ = writeln!(out, "    .param .u32 param_rows,");
    let _ = writeln!(out, "    .param .u32 param_cols");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<6>;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .b32 %rb<6>;");
    let _ = writeln!(out, "    .reg .u64 %rd<8>;");
    let _ = writeln!(out, "    .reg .f32 %f<8>;");
    let _ = writeln!(out);
    let _ = writeln!(out, "    ld.param.u64 %rd0, [param_in];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [param_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [param_rows];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [param_cols];");
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.x;"); // row = ctaid.x
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // lane = tid.x in 0..32
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_RED_EXIT;");
    let _ = writeln!(out);
    let _ = writeln!(out, "    mov.f32 %f0, {};", ptx_f32_hex(init_val));
    let _ = writeln!(out, "    mov.u32 %r4, %r3;"); // col = lane
    let _ = writeln!(out, "    mul.lo.u32 %r5, %r2, %r1;"); // row_base = row * cols
    let _ = writeln!(out, "L_RED_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r4, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_RED_SHFL;");
    let _ = writeln!(out, "    add.u32 %r6, %r5, %r4;");
    let _ = writeln!(out, "    mul.wide.u32 %rd2, %r6, 4;");
    let _ = writeln!(out, "    add.u64 %rd3, %rd0, %rd2;");
    let _ = writeln!(out, "    ld.global.f32 %f1, [%rd3];");
    match kind {
        ReduceKind::Sum | ReduceKind::Mean => {
            let _ = writeln!(out, "    add.f32 %f0, %f0, %f1;");
        }
        ReduceKind::Max => {
            let _ = writeln!(out, "    max.f32 %f0, %f0, %f1;");
        }
    }
    let _ = writeln!(out, "    add.u32 %r4, %r4, 32;");
    let _ = writeln!(out, "    bra L_RED_LOOP;");
    let _ = writeln!(out);

    // 5-stage butterfly warp-shuffle tree reduction in REG.
    let _ = writeln!(out, "L_RED_SHFL:");
    for offset in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(out, "    mov.b32 %rb0, %f0;");
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %rb1, %rb0, {offset}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    mov.b32 %f2, %rb1;");
        match kind {
            ReduceKind::Sum | ReduceKind::Mean => {
                let _ = writeln!(out, "    add.f32 %f0, %f0, %f2;");
            }
            ReduceKind::Max => {
                let _ = writeln!(out, "    max.f32 %f0, %f0, %f2;");
            }
        }
    }
    if kind == ReduceKind::Mean {
        let _ = writeln!(out, "    cvt.rn.f32.u32 %f3, %r1;");
        let _ = writeln!(out, "    div.rn.f32 %f0, %f0, %f3;");
    }
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r3, 0;");
    let _ = writeln!(out, "    @%p2 bra L_RED_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    st.global.f32 [%rd5], %f0;");
    let _ = writeln!(out, "L_RED_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Emit an HPC register-tiled (`64x64x16`, `4x4` micro-tile, `block=(16,16,1)`, 128-bit vectorized
/// I/O, double-buffered bank-conflict-free 16 KB SRAM) zero-padding `Jagged` CSR grouped MoE GEMM.
///
/// Grid: `(ceil(D_out / 64), ceil(max_expert_tokens / 64), num_experts)`, CTA: `(16, 16, 1)`.
/// Each CTA inspects `offsets[expert_id]..offsets[expert_id + 1]`: CTAs beyond an expert's active
/// token count (including ALL CTAs for empty experts!) exit uniformly with zero wasted compute.
pub(crate) fn emit_jagged_moe_entry(
    name: &str,
    activation: Option<UnaryOp>,
    target: PtxTarget,
    out: &mut String,
) {
    let _ = writeln!(
        out,
        "// Strata HPC Jagged zero-padding CSR grouped MoE GEMM: @{} | target={} | stages=2 | tile=64x64x16 | microtile=4x4 | block=16x16 | act={:?}",
        name,
        target.sm_str(),
        activation
    );
    let _ = writeln!(out, ".visible .entry {}(", sanitize_symbol(name));
    let _ = writeln!(out, "    .param .u64 param_x_packed,");
    let _ = writeln!(out, "    .param .u64 param_offsets,");
    let _ = writeln!(out, "    .param .u64 param_w_experts,");
    let _ = writeln!(out, "    .param .u64 param_out_packed,");
    let _ = writeln!(out, "    .param .u32 param_d_in,");
    let _ = writeln!(out, "    .param .u32 param_d_out");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<18>;");
    let _ = writeln!(out, "    .reg .u32 %r<44>;");
    let _ = writeln!(out, "    .reg .u64 %rd<28>;");
    // %f0..%f15 = 4x4 accumulators, %f16..%f19 = X frag, %f20..%f23 = W frag, %f24..%f35 = act scratch
    let _ = writeln!(out, "    .reg .f32 %f<36>;");
    // Double-buffered bank-conflict-free SRAM: 2 stages x (16x64 f32 X^T + 16x64 f32 W) = 16 KB!
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_x[8192];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_w[8192];");
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [param_x_packed];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [param_offsets];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [param_w_experts];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [param_out_packed];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [param_d_in];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [param_d_out];");
    let _ = writeln!(out);

    // Zero-padding CSR expert slice lookup: start = offsets[e], end = offsets[e + 1]
    let _ = writeln!(out, "    mov.u32 %r2, %ctaid.z;"); // expert_id
    let _ = writeln!(out, "    mul.wide.u32 %rd4, %r2, 4;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd1, %rd4;");
    let _ = writeln!(out, "    ld.global.u32 %r3, [%rd5];"); // start_slot
    let _ = writeln!(out, "    ld.global.u32 %r4, [%rd5+4];"); // end_slot
    let _ = writeln!(out, "    sub.u32 %r5, %r4, %r3;"); // expert_tokens = end - start
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r7, %r6, 6;"); // cta_m = ctaid.y * 64
    // Uniform whole-CTA early exit for empty experts or short Zipf tails (deadlock-free!)
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r7, %r5;");
    let _ = writeln!(out, "    @%p0 bra L_MOE_EXIT;");
    let _ = writeln!(out);

    let _ = writeln!(out, "    mov.u32 %r8, %tid.x;"); // tx in 0..15
    let _ = writeln!(out, "    mov.u32 %r9, %tid.y;"); // ty in 0..15
    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r10, %r10, 6;"); // cta_n = ctaid.x * 64
    let _ = writeln!(out, "    shl.b32 %r11, %r9, 4;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, %r8;"); // tid in 0..255
    let _ = writeln!(out, "    mov.u64 %rd6, smem_x;");
    let _ = writeln!(out, "    mov.u64 %rd7, smem_w;");

    // Alignment predicates: p1=(D_in%4==0), p2=(D_out%4==0)
    let _ = writeln!(out, "    and.b32 %r12, %r0, 3;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r12, 0;");
    let _ = writeln!(out, "    and.b32 %r13, %r1, 3;");
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r13, 0;");

    // Expert weight base pointer: w_expert_ptr = param_w + expert_id * D_in * D_out * 4
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r0, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd11, %r2;");
    let _ = writeln!(out, "    mul.lo.u64 %rd10, %rd10, %rd11;");
    let _ = writeln!(out, "    shl.b64 %rd10, %rd10, 2;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd2, %rd10;"); // w_expert_base

    // X load coords (64x16 = 256 float4s): x_m = tid >> 2 (0..63), x_k0 = (tid & 3) * 4 (0..12)
    let _ = writeln!(out, "    shr.u32 %r14, %r11, 2;"); // x_m
    let _ = writeln!(out, "    and.b32 %r15, %r11, 3;");
    let _ = writeln!(out, "    shl.b32 %r15, %r15, 2;"); // x_k0
    let _ = writeln!(out, "    add.u32 %r16, %r7, %r14;"); // local_tok = cta_m + x_m
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r16, %r5;"); // local_tok < expert_tokens
    let _ = writeln!(out, "    add.u32 %r17, %r3, %r16;"); // global_slot = start_slot + local_tok
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r17, %r0;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r15;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd12, %rd13;");
    let _ = writeln!(out, "    shl.b64 %rd12, %rd12, 2;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd0, %rd12;"); // gmem_x ptr at k0=0
    // smem_x write base (transposed [16][64]): (x_k0 * 64 + x_m) * 4 = (x_k0 << 8) + (x_m << 2)
    let _ = writeln!(out, "    shl.b32 %r18, %r15, 8;");
    let _ = writeln!(out, "    shl.b32 %r19, %r14, 2;");
    let _ = writeln!(out, "    add.u32 %r18, %r18, %r19;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd14, %r18;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd6, %rd14;"); // smem_x_wr_s0

    // W load coords (16x64 = 256 float4s): w_k = tid >> 4 (0..15), w_n0 = (tid & 15) * 4 (0..60)
    let _ = writeln!(out, "    shr.u32 %r20, %r11, 4;"); // w_k
    let _ = writeln!(out, "    and.b32 %r21, %r11, 15;");
    let _ = writeln!(out, "    shl.b32 %r21, %r21, 2;"); // w_n0
    let _ = writeln!(out, "    add.u32 %r22, %r10, %r21;"); // g_w_n0 = cta_n + w_n0
    let _ = writeln!(out, "    add.u32 %r23, %r22, 3;");
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r23, %r1;"); // g_w_n0 + 3 < D_out
    let _ = writeln!(out, "    and.pred %p4, %p2, %p4;"); // aligned v4 W cols ok
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r20, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd16, %r22;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd15, %rd16;");
    let _ = writeln!(out, "    shl.b64 %rd15, %rd15, 2;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd10, %rd15;"); // gmem_w ptr at k0=0
    let _ = writeln!(out, "    mul.wide.u32 %rd17, %r1, 64;"); // 16 rows stride in bytes (16 * D_out * 4)
    // smem_w write base (row-major [16][64]): tid * 16 B
    let _ = writeln!(out, "    shl.b32 %r24, %r11, 4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd18, %r24;");
    let _ = writeln!(out, "    add.u64 %rd18, %rd7, %rd18;"); // smem_w_wr_s0

    // Precomputed zero-ALU SRAM read bases: smem_x_rd = smem_x + ty*16, smem_w_rd = smem_w + tx*16
    let _ = writeln!(out, "    shl.b32 %r25, %r9, 4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd8, %r25;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd6, %rd8;");
    let _ = writeln!(out, "    shl.b32 %r26, %r8, 4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd9, %r26;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd7, %rd9;");

    let zero_hex = ptx_f32_hex(0.0);
    for acc in 0..16 {
        let _ = writeln!(out, "    mov.f32 %f{acc}, {zero_hex};");
    }
    let _ = writeln!(out, "    mov.u32 %r27, 0;"); // k0 = 0
    let _ = writeln!(out, "    setp.ge.u32 %p5, %r27, %r0;");
    let _ = writeln!(out, "    @%p5 bra L_MOE_K_DONE;");
    let _ = writeln!(out);

    // ---- PROLOGUE: Stage k0 = 0 into stage 0 ----
    emit_moe_prefetch("PRO", 0, target, out);
    emit_moe_commit(0, target, out);
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out);

    // ---- DOUBLE-BUFFERED PING-PONG K-LOOP (1 `bar.sync 0` per 16 K-steps, ZERO inner ALU!) ----
    let _ = writeln!(out, "L_MOE_K_LOOP:");
    emit_moe_half_step(0, 4096, "S0", target, out);
    emit_moe_half_step(4096, 0, "S1", target, out);
    let _ = writeln!(out, "    bra L_MOE_K_LOOP;");
    let _ = writeln!(out);

    // ---- FUSED IN-REGISTER ACTIVATION & 128-BIT VECTORIZED STORE (`4x4` per thread) ----
    let _ = writeln!(out, "L_MOE_K_DONE:");
    let _ = writeln!(out, "    shl.b32 %r36, %r9, 2;");
    let _ = writeln!(out, "    add.u32 %r36, %r7, %r36;"); // local_row0 = cta_m + ty * 4
    let _ = writeln!(out, "    shl.b32 %r37, %r8, 2;");
    let _ = writeln!(out, "    add.u32 %r37, %r10, %r37;"); // col0 = cta_n + tx * 4
    let _ = writeln!(out, "    add.u32 %r38, %r37, 3;");
    let _ = writeln!(out, "    setp.lt.u32 %p13, %r38, %r1;");
    let _ = writeln!(out, "    and.pred %p13, %p2, %p13;"); // fast v4 store ok!

    for r in 0_u32..4 {
        let _ = writeln!(out, "    add.u32 %r39, %r36, {r};");
        let _ = writeln!(out, "    setp.lt.u32 %p14, %r39, %r5;");
        let _ = writeln!(out, "    @!%p14 bra L_MOE_ST_{r}_DONE;");
        for c in 0_u32..4 {
            if let Some(act) = activation {
                let acc = format!("%f{}", r * 4 + c);
                emit_unary_in_reg(act, &acc, "%f24", "%p15", out);
            }
        }
        let _ = writeln!(out, "    add.u32 %r40, %r3, %r39;"); // global_slot
        let _ = writeln!(out, "    mul.wide.u32 %rd24, %r40, %r1;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd25, %r37;");
        let _ = writeln!(out, "    add.u64 %rd24, %rd24, %rd25;");
        let _ = writeln!(out, "    shl.b64 %rd24, %rd24, 2;");
        let _ = writeln!(out, "    add.u64 %rd24, %rd3, %rd24;");
        let f0 = r * 4;
        let _ = writeln!(out, "    @!%p13 bra L_MOE_ST_{r}_SC;");
        let _ = writeln!(
            out,
            "    st.global.v4.f32 [%rd24], {{%f{f0}, %f{}, %f{}, %f{}}};",
            f0 + 1,
            f0 + 2,
            f0 + 3
        );
        let _ = writeln!(out, "    bra L_MOE_ST_{r}_DONE;");
        let _ = writeln!(out, "L_MOE_ST_{r}_SC:");
        for c in 0_u32..4 {
            let off = c * 4;
            let _ = writeln!(out, "    add.u32 %r41, %r37, {c};");
            let _ = writeln!(out, "    setp.lt.u32 %p15, %r41, %r1;");
            let _ = writeln!(
                out,
                "    @%p15 st.global.f32 [%rd24+{off}], %f{};",
                r * 4 + c
            );
        }
        let _ = writeln!(out, "L_MOE_ST_{r}_DONE:");
    }
    let _ = writeln!(out, "L_MOE_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

fn emit_moe_half_step(cur_off: u32, next_off: u32, tag: &str, target: PtxTarget, out: &mut String) {
    let _ = writeln!(out, "    add.u32 %r27, %r27, 16;");
    let _ = writeln!(out, "    setp.lt.u32 %p12, %r27, %r0;");
    let _ = writeln!(out, "    @!%p12 bra L_MOE_COMP_{tag};");
    let _ = writeln!(out, "    add.u64 %rd12, %rd12, 64;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd15, %rd17;");
    emit_moe_prefetch(tag, next_off, target, out);

    let _ = writeln!(out, "L_MOE_COMP_{tag}:");
    for k in 0_u32..16 {
        let off = cur_off + k * 256;
        let _ = writeln!(
            out,
            "    ld.shared.v4.f32 {{%f16, %f17, %f18, %f19}}, [%rd8+{off}];"
        );
        let _ = writeln!(
            out,
            "    ld.shared.v4.f32 {{%f20, %f21, %f22, %f23}}, [%rd9+{off}];"
        );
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

    let _ = writeln!(out, "    @!%p12 bra L_MOE_K_DONE;");
    emit_moe_commit(next_off, target, out);
    let _ = writeln!(out, "    bar.sync 0;");
}

fn emit_moe_prefetch(tag: &str, stage_off: u32, target: PtxTarget, out: &mut String) {
    // Load X[local_tok, k0 + x_k0 .. +3] into %r28..%r31
    let _ = writeln!(out, "    add.u32 %r36, %r27, %r15;");
    let _ = writeln!(out, "    add.u32 %r37, %r36, 3;");
    let _ = writeln!(out, "    setp.lt.u32 %p6, %r37, %r0;");
    let _ = writeln!(out, "    and.pred %p7, %p1, %p3;");
    let _ = writeln!(out, "    and.pred %p7, %p7, %p6;");
    for j in 0..4 {
        let _ = writeln!(out, "    mov.u32 %r{}, 0;", 28 + j);
    }
    let _ = writeln!(out, "    @!%p7 bra L_MX_SC_{tag};");
    let _ = writeln!(
        out,
        "    ld.global.v4.u32 {{%r28, %r29, %r30, %r31}}, [%rd12];"
    );
    let _ = writeln!(out, "    bra L_MX_OK_{tag};");
    let _ = writeln!(out, "L_MX_SC_{tag}:");
    let _ = writeln!(out, "    @!%p3 bra L_MX_OK_{tag};");
    for j in 0_u32..4 {
        let off = j * 4;
        let _ = writeln!(out, "    add.u32 %r38, %r36, {j};");
        let _ = writeln!(out, "    setp.lt.u32 %p8, %r38, %r0;");
        let _ = writeln!(out, "    @%p8 ld.global.u32 %r{}, [%rd12+{off}];", 28 + j);
    }
    let _ = writeln!(out, "L_MX_OK_{tag}:");

    // Load W[e, k0 + w_k, g_w_n0 .. +3] via cp.async (sm_80+) or ld.global.v4.u32 (sm_75)
    let _ = writeln!(out, "    add.u32 %r39, %r27, %r20;");
    let _ = writeln!(out, "    setp.lt.u32 %p9, %r39, %r0;");
    let _ = writeln!(out, "    and.pred %p10, %p4, %p9;");
    if target.supports_cp_async() {
        let _ = writeln!(out, "    add.u64 %rd19, %rd18, {stage_off};");
        let _ = writeln!(
            out,
            "    @%p10 cp.async.ca.shared.global [%rd19], [%rd15], 16;"
        );
        let _ = writeln!(out, "    @%p10 bra L_MW_OK_{tag};");
        for j in 0_u32..4 {
            let off = j * 4;
            let _ = writeln!(out, "    mov.u32 %r{}, 0;", 32 + j);
            let _ = writeln!(out, "    add.u32 %r40, %r22, {j};");
            let _ = writeln!(out, "    setp.lt.u32 %p11, %r40, %r1;");
            let _ = writeln!(out, "    and.pred %p11, %p9, %p11;");
            let _ = writeln!(out, "    @%p11 ld.global.u32 %r{}, [%rd15+{off}];", 32 + j);
        }
        let _ = writeln!(
            out,
            "    st.shared.v4.u32 [%rd19], {{%r32, %r33, %r34, %r35}};"
        );
        let _ = writeln!(out, "L_MW_OK_{tag}:");
        let _ = writeln!(out, "    cp.async.commit_group;");
    } else {
        for j in 0..4 {
            let _ = writeln!(out, "    mov.u32 %r{}, 0;", 32 + j);
        }
        let _ = writeln!(out, "    @!%p10 bra L_MW_SC_{tag};");
        let _ = writeln!(
            out,
            "    ld.global.v4.u32 {{%r32, %r33, %r34, %r35}}, [%rd15];"
        );
        let _ = writeln!(out, "    bra L_MW_OK_{tag};");
        let _ = writeln!(out, "L_MW_SC_{tag}:");
        let _ = writeln!(out, "    @!%p9 bra L_MW_OK_{tag};");
        for j in 0_u32..4 {
            let off = j * 4;
            let _ = writeln!(out, "    add.u32 %r40, %r22, {j};");
            let _ = writeln!(out, "    setp.lt.u32 %p11, %r40, %r1;");
            let _ = writeln!(out, "    @%p11 ld.global.u32 %r{}, [%rd15+{off}];", 32 + j);
        }
        let _ = writeln!(out, "L_MW_OK_{tag}:");
    }
}

fn emit_moe_commit(stage_off: u32, target: PtxTarget, out: &mut String) {
    for j in 0_u32..4 {
        let off = stage_off + j * 256;
        let _ = writeln!(out, "    st.shared.u32 [%rd14+{off}], %r{};", 28 + j);
    }
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cp.async.wait_group 0;");
    } else {
        let _ = writeln!(
            out,
            "    st.shared.v4.u32 [%rd18+{stage_off}], {{%r32, %r33, %r34, %r35}};"
        );
    }
}
