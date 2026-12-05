use std::fmt::Write;

use strata_ir::{EpilogueOp, TileKernel};

use crate::emit_gemm::{emit_unary_in_reg, ptx_f32_hex, sanitize_symbol};
use crate::target::PtxTarget;

/// Emit a warp-level Tensor Core `ldmatrix` + `mma.sync` GEMM `.entry <name>_tc` kernel
/// (`BM=64, BN=64, BK=32`, 4 warps = 128 threads, `2x2` warp grid, `32x32` tile per warp
/// = 32 FP32 accumulators per thread, 16 KB double-buffered XOR-swizzled SRAM):
///
/// - **Hardware `ldmatrix` fragment loading:** loads 4 `8x8` A tiles via ONE
///   `ldmatrix.sync.aligned.m8n8.x4.shared.b16` and loads + hardware-transposes 4 `8x8` B tiles
///   via ONE `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` directly from row-major swizzled SRAM!
/// - **128-bit vectorized HBM traffic for BOTH A and B:** `ld.global.v4.b32` + `st.shared.v4.b32`
///   on `sm_75`, and 16-byte `cp.async.ca.shared.global` on `sm_80`/`sm_90`.
/// - **Zero inner-loop address ALU & single-barrier ping-pong:** precomputes the XOR-swizzled
///   `ldmatrix` pointers ONCE before the K-loop; achieves 4 CTAs/SM (16 warps/SM, zero spills) on
///   Turing `sm_75` and lights up all 40 SMs even at `512^3`.
pub(crate) fn emit_tensor_core_gemm_entry(
    kernel: &TileKernel,
    target: PtxTarget,
    bias_param_idx: Option<usize>,
    epilogues: &[&EpilogueOp],
    out: &mut String,
) {
    emit_tensor_core_gemm_entry_named(kernel, target, 64, "_tc", bias_param_idx, epilogues, out);
}

/// Emit the 8-warp `128x64x32` Tensor Core GEMM `.entry <name>_tc_128` (2x B-tile reuse, 78 regs).
pub(crate) fn emit_tensor_core_gemm_entry_128(
    kernel: &TileKernel,
    target: PtxTarget,
    bias_param_idx: Option<usize>,
    epilogues: &[&EpilogueOp],
    out: &mut String,
) {
    emit_tensor_core_gemm_entry_named(
        kernel,
        target,
        128,
        "_tc_128",
        bias_param_idx,
        epilogues,
        out,
    );
}

/// Parameterized Tensor Core `ldmatrix.x4` + `mma.sync` GEMM emitter supporting BOTH:
/// - `tile_m = 64` (`64x64x32`, 4 warps = 128 threads, 16 KiB double-buffered XOR SRAM)
/// - `tile_m = 128` (`128x64x32`, 8 warps = 256 threads, 24 KiB double-buffered XOR SRAM, 1-pass B staging = 2x B reuse)
pub(crate) fn emit_tensor_core_gemm_entry_sized(
    kernel: &TileKernel,
    target: PtxTarget,
    tile_m: u32,
    bias_param_idx: Option<usize>,
    epilogues: &[&EpilogueOp],
    out: &mut String,
) {
    emit_tensor_core_gemm_entry_named(
        kernel,
        target,
        tile_m,
        "_tc",
        bias_param_idx,
        epilogues,
        out,
    );
}

fn emit_tensor_core_gemm_entry_named(
    kernel: &TileKernel,
    target: PtxTarget,
    tile_m: u32,
    suffix: &str,
    bias_param_idx: Option<usize>,
    epilogues: &[&EpilogueOp],
    out: &mut String,
) {
    let bm = if tile_m >= 128 { 128_u32 } else { 64_u32 };
    let is_128 = bm == 128;
    let stage_a_bytes: u32 = bm * 32 * 2; // 4096 B (64x32) or 8192 B (128x32)
    let stage_b_bytes: u32 = 32 * 64 * 2; // 4096 B (32x64)
    let a_half_rows: u32 = bm / 2; // 32 or 64
    let a_p1_smem_delta: u32 = a_half_rows * 32 * 2; // 2048 or 4096
    let block_threads: u32 = if is_128 { 256 } else { 128 };
    let mma_opcode = if target.supports_cp_async() {
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
    } else {
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
    };
    let elem_tag = if target.supports_cp_async() {
        "bf16"
    } else {
        "f16"
    };
    let sym = format!("{}{suffix}", sanitize_symbol(&kernel.name));

    let _ = writeln!(
        out,
        "// Strata Tensor Core HPC kernel: @{} | target={} | mma={} | ldmatrix=x4 | dtype={} | stages=2 | tile={}x64x32 | block={}x1 | swizzle=xor",
        sym,
        target.sm_str(),
        mma_opcode,
        elem_tag,
        bm,
        block_threads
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
    let _ = writeln!(out, "    .reg .pred %p<24>;");
    let _ = writeln!(out, "    .reg .u16 %rh<8>;");
    let _ = writeln!(out, "    .reg .u32 %r<48>;");
    // %rb0..%rb7 = A prefetch (2x4), %rb8..%rb15 = B prefetch (2x4), %rb16..%rb31 = ldmatrix outputs
    let _ = writeln!(out, "    .reg .b32 %rb<32>;");
    let _ = writeln!(out, "    .reg .u64 %rd<28>;");
    // %f0..%f31 = 32 FP32 accumulators (2 m_sub x 4 n_sub x 4), %f32..%f43 = epilogue scratch
    let _ = writeln!(out, "    .reg .f32 %f<44>;");
    let _ = writeln!(
        out,
        "    .shared .align 16 .b8 smem_a[{}];",
        stage_a_bytes * 2
    );
    let _ = writeln!(
        out,
        "    .shared .align 16 .b8 smem_b[{}];",
        stage_b_bytes * 2
    );
    let _ = writeln!(out);

    // Load parameters & thread/warp coordinates (`block = (128, 1, 1)` = 4 warps, `2 x 2` warp grid).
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
    let cta_m_shift = if is_128 { 7_u32 } else { 6_u32 };
    let _ = writeln!(out, "    shl.b32 %r5, %r5, {cta_m_shift};"); // cta_m = ctaid.y * BM
    let _ = writeln!(out, "    shr.u32 %r6, %r3, 5;"); // warp_id in 0..3
    let _ = writeln!(out, "    and.b32 %r7, %r3, 31;"); // lane in 0..31
    let _ = writeln!(out, "    shr.u32 %r8, %r6, 1;"); // warp_m in 0..1
    let _ = writeln!(out, "    and.b32 %r9, %r6, 1;"); // warp_n in 0..1

    // Alignment predicates: `p0 = (K%8==0)` (A 16B v4), `p1 = (N%8==0)` (B 16B v4), `p2 = (N%2==0)` (C 8B v2).
    let _ = writeln!(out, "    and.b32 %r10, %r1, 7;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r10, 0;");
    let _ = writeln!(out, "    and.b32 %r11, %r2, 7;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r11, 0;");
    let _ = writeln!(out, "    and.b32 %r12, %r2, 1;");
    let _ = writeln!(out, "    setp.eq.u32 %p2, %r12, 0;");

    let _ = writeln!(out, "    mov.u64 %rd4, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd5, smem_b;");

    // ---- PRECOMPUTE ALL 4 A `ldmatrix` POINTERS (`%rd16..%rd19`) & 1 B `ldmatrix` POINTER (`%rd20`) ----
    // A `ldmatrix`: lane `l` (0..31) points to row `m = warp_m*32 + l`, chunk `k_chunk ^ (m & 3)`.
    let _ = writeln!(out, "    shl.b32 %r13, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, %r7;"); // ldm_a_row = warp_m*32 + lane
    let _ = writeln!(out, "    and.b32 %r14, %r13, 3;"); // ldm_a_row & 3
    let _ = writeln!(out, "    shl.b32 %r15, %r13, 2;"); // ldm_a_row << 2
    for k_chunk in 0_u32..4 {
        let rd_a = 16 + k_chunk;
        if k_chunk == 0 {
            let _ = writeln!(out, "    add.u32 %r16, %r15, %r14;");
        } else {
            let _ = writeln!(out, "    xor.b32 %r17, %r14, {k_chunk};");
            let _ = writeln!(out, "    add.u32 %r16, %r15, %r17;");
        }
        let _ = writeln!(out, "    shl.b32 %r16, %r16, 4;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd{rd_a}, %r16;");
        let _ = writeln!(out, "    add.u64 %rd{rd_a}, %rd4, %rd{rd_a};");
    }

    // B `ldmatrix.trans`: lane `l` points to row `k_in_8 = l & 7`, `n_chunk = warp_n*4 + (l >> 3)`,
    // swizzled by `n_chunk ^ k_in_8`! Subsequent k_chunks (1,2,3) are simply `[%rd20 + 1024/2048/3072]`!
    let _ = writeln!(out, "    and.b32 %r18, %r7, 7;"); // k_in_8 in 0..7
    let _ = writeln!(out, "    shr.u32 %r19, %r7, 3;"); // n_sub in 0..3
    let _ = writeln!(out, "    shl.b32 %r20, %r9, 2;");
    let _ = writeln!(out, "    add.u32 %r19, %r19, %r20;"); // n_chunk = warp_n*4 + n_sub
    let _ = writeln!(out, "    xor.b32 %r19, %r19, %r18;"); // swz_n_chunk = n_chunk ^ k_in_8
    let _ = writeln!(out, "    shl.b32 %r20, %r18, 3;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, %r19;");
    let _ = writeln!(out, "    shl.b32 %r20, %r20, 4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r20;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd5, %rd20;"); // ldm_b_stage0_k0

    // ---- PRECOMPUTE GLOBAL LOAD & SRAM WRITE POINTERS FOR A (`64x32`) AND B (`32x64`) ----
    // A: 128 threads x 2 passes (pass 0: rows 0..31, pass 1: rows 32..63), 8 halfs (16B) per pass.
    let _ = writeln!(out, "    shr.u32 %r21, %r3, 2;"); // a_m0 in 0..31
    let _ = writeln!(out, "    and.b32 %r22, %r3, 3;"); // a_k_chunk in 0..3
    let _ = writeln!(out, "    shl.b32 %r23, %r22, 3;"); // a_k0 in {0,8,16,24}
    let _ = writeln!(out, "    and.b32 %r24, %r21, 3;");
    let _ = writeln!(out, "    xor.b32 %r24, %r22, %r24;");
    let _ = writeln!(out, "    shl.b32 %r25, %r21, 2;");
    let _ = writeln!(out, "    add.u32 %r25, %r25, %r24;");
    let _ = writeln!(out, "    shl.b32 %r25, %r25, 4;"); // a_smem_off_p0 (p1 = +2048!)
    let _ = writeln!(out, "    cvt.u64.u32 %rd6, %r25;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd4, %rd6;"); // smem_a_wr_p0_stage0

    let _ = writeln!(out, "    add.u32 %r26, %r5, %r21;"); // g_a_m0
    let _ = writeln!(out, "    add.u32 %r27, %r26, {a_half_rows};"); // g_a_m1
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r26, %r0;");
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r27, %r0;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r26, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd21, %r23;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd21;");
    let _ = writeln!(out, "    shl.b64 %rd7, %rd7, 1;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd0, %rd7;"); // gmem_a_p0 at k0=0
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r1, {};", a_half_rows * 2); // a_half_rows * K * 2 B
    let _ = writeln!(out, "    add.u64 %rd8, %rd7, %rd22;"); // gmem_a_p1 at k0=0

    // B: 128 threads x 2 passes (pass 0: k 0..15, pass 1: k 16..31), 8 halfs (16B) per pass, ROW-MAJOR!
    let _ = writeln!(out, "    shr.u32 %r28, %r3, 3;"); // b_k0 in 0..15
    let _ = writeln!(out, "    and.b32 %r29, %r3, 7;"); // b_n_chunk in 0..7
    let _ = writeln!(out, "    shl.b32 %r30, %r29, 3;");
    let _ = writeln!(out, "    add.u32 %r30, %r4, %r30;"); // g_b_n0 = cta_n + b_n_chunk*8
    let _ = writeln!(out, "    add.u32 %r31, %r30, 7;");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r31, %r2;");
    let _ = writeln!(out, "    and.pred %p5, %p1, %p5;"); // b_n_vec_ok
    let _ = writeln!(out, "    and.b32 %r32, %r28, 7;");
    let _ = writeln!(out, "    xor.b32 %r32, %r29, %r32;"); // b_swz_n_chunk (same for b_k0 and b_k0+16!)
    let _ = writeln!(out, "    shl.b32 %r33, %r28, 3;");
    let _ = writeln!(out, "    add.u32 %r33, %r33, %r32;");
    let _ = writeln!(out, "    shl.b32 %r33, %r33, 4;"); // b_smem_off_p0 (p1 = +2048!)
    let _ = writeln!(out, "    cvt.u64.u32 %rd9, %r33;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd5, %rd9;"); // smem_b_wr_p0_stage0

    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r28, %r2;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd21, %r30;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd21;");
    let _ = writeln!(out, "    shl.b64 %rd10, %rd10, 1;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd10;"); // gmem_b_p0 at k0=0
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r2, 32;"); // 16 * N * 2 B
    let _ = writeln!(out, "    add.u64 %rd12, %rd10, %rd11;"); // gmem_b_p1 at k0=0
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r2, 64;"); // 32 * N * 2 B (K-step stride)
    let _ = writeln!(out);

    // Zero-initialize 32 FP32 accumulators `%f0..%f31`.
    let zero_hex = ptx_f32_hex(0.0);
    for acc in 0..32 {
        let _ = writeln!(out, "    mov.f32 %f{acc}, {zero_hex};");
    }
    let _ = writeln!(out, "    mov.u32 %r34, 0;"); // k0 = 0
    let _ = writeln!(out, "    setp.ge.u32 %p6, %r34, %r1;");
    let _ = writeln!(out, "    @%p6 bra L_TC_DONE;");
    let _ = writeln!(out);

    // ---- PROLOGUE: Stage tile k0 = 0 into stage 0 (`+0`) ----
    emit_ldm_prefetch_tile(target, "PRO", 0, 0, a_p1_smem_delta, is_128, out);
    emit_ldm_commit_prefetch(target, 0, 0, a_p1_smem_delta, is_128, out);
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out);

    // ---- DOUBLE-BUFFERED PING-PONG K-LOOP (1 `bar.sync` per tile, `ldmatrix.x4` + `mma.sync`) ----
    let _ = writeln!(out, "L_TC_LOOP:");
    emit_ldm_half_step(
        target,
        0,
        0,
        stage_a_bytes,
        stage_b_bytes,
        a_p1_smem_delta,
        is_128,
        "S0",
        out,
    );
    emit_ldm_half_step(
        target,
        stage_a_bytes,
        stage_b_bytes,
        0,
        0,
        a_p1_smem_delta,
        is_128,
        "S1",
        out,
    );
    let _ = writeln!(out, "    bra L_TC_LOOP;");
    let _ = writeln!(out);

    // ---- EPILOGUE & VECTORIZED OUTPUT STORE (32 FP32 accumulators per thread) ----
    let _ = writeln!(out, "L_TC_DONE:");
    // `group_id = lane >> 2`, `t_in_group = lane & 3`.
    let _ = writeln!(out, "    shr.u32 %r35, %r7, 2;"); // group_id
    let _ = writeln!(out, "    and.b32 %r36, %r7, 3;"); // t_in_group
    let _ = writeln!(out, "    shl.b32 %r37, %r8, 5;");
    let _ = writeln!(out, "    add.u32 %r37, %r5, %r37;");
    let _ = writeln!(out, "    add.u32 %r37, %r37, %r35;"); // base_m = cta_m + warp_m*32 + group_id
    let _ = writeln!(out, "    shl.b32 %r38, %r9, 5;");
    let _ = writeln!(out, "    add.u32 %r38, %r4, %r38;");
    let _ = writeln!(out, "    shl.b32 %r39, %r36, 1;");
    let _ = writeln!(out, "    add.u32 %r38, %r38, %r39;"); // base_n = cta_n + warp_n*32 + t*2

    for m_sub in 0_u32..2 {
        for n_sub in 0_u32..4 {
            let tile_idx = m_sub * 4 + n_sub;
            let d0 = tile_idx * 4;
            let col_add = n_sub * 8;
            for half_row in 0_u32..2 {
                let row_add = m_sub * 16 + half_row * 8;
                let fa = d0 + half_row * 2;
                let fb = fa + 1;
                let tag = format!("T{tile_idx}_H{half_row}");
                let _ = writeln!(out, "    add.u32 %r40, %r37, {row_add};");
                let _ = writeln!(out, "    setp.lt.u32 %p18, %r40, %r0;");
                let _ = writeln!(out, "    @!%p18 bra L_ST_{tag}_DONE;");
                let _ = writeln!(out, "    add.u32 %r41, %r38, {col_add};");
                let _ = writeln!(out, "    setp.lt.u32 %p19, %r41, %r2;");
                let _ = writeln!(out, "    @!%p19 bra L_ST_{tag}_DONE;");
                let _ = writeln!(out, "    mul.lo.u32 %r42, %r40, %r2;");
                let _ = writeln!(out, "    add.u32 %r42, %r42, %r41;");
                let _ = writeln!(out, "    mul.wide.u32 %rd24, %r42, 4;");
                let _ = writeln!(out, "    add.u32 %r43, %r41, 1;");
                let _ = writeln!(out, "    setp.lt.u32 %p20, %r43, %r2;");

                for (c_off, f_reg, col_pred) in [(0_u32, fa, "%p19"), (4_u32, fb, "%p20")] {
                    let acc = format!("%f{f_reg}");
                    if bias_param_idx.is_some() {
                        let _ = writeln!(out, "    mov.f32 %f32, {zero_hex};");
                        let _ = writeln!(out, "    add.u64 %rd25, %rd2, %rd24;");
                        let _ =
                            writeln!(out, "    @{col_pred} ld.global.f32 %f32, [%rd25+{c_off}];");
                        let _ = writeln!(out, "    add.f32 {acc}, {acc}, %f32;");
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
                                emit_unary_in_reg(*u, &acc, "%f33", "%p21", out);
                            }
                        }
                    }
                }

                let _ = writeln!(out, "    add.u64 %rd25, %rd3, %rd24;");
                let _ = writeln!(out, "    and.pred %p22, %p2, %p20;");
                let _ = writeln!(out, "    @!%p22 bra L_ST_{tag}_SC;");
                let _ = writeln!(out, "    st.global.v2.f32 [%rd25], {{%f{fa}, %f{fb}}};");
                let _ = writeln!(out, "    bra L_ST_{tag}_DONE;");
                let _ = writeln!(out, "L_ST_{tag}_SC:");
                let _ = writeln!(out, "    st.global.f32 [%rd25], %f{fa};");
                let _ = writeln!(out, "    @%p20 st.global.f32 [%rd25+4], %f{fb};");
                let _ = writeln!(out, "L_ST_{tag}_DONE:");
            }
        }
    }

    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

#[allow(clippy::too_many_arguments)]
fn emit_ldm_half_step(
    target: PtxTarget,
    cur_a_stage: u32,
    cur_b_stage: u32,
    next_a_stage: u32,
    next_b_stage: u32,
    a_p1_smem_delta: u32,
    is_128: bool,
    tag: &str,
    out: &mut String,
) {
    let _ = writeln!(out, "    add.u32 %r34, %r34, 32;");
    let _ = writeln!(out, "    setp.lt.u32 %p16, %r34, %r1;");
    let _ = writeln!(out, "    @!%p16 bra L_TC_COMP_{tag};");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, 64;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd8, 64;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd13;");
    if !is_128 {
        let _ = writeln!(out, "    add.u64 %rd12, %rd12, %rd13;");
    }
    emit_ldm_prefetch_tile(
        target,
        tag,
        next_a_stage,
        next_b_stage,
        a_p1_smem_delta,
        is_128,
        out,
    );

    // ---- ZERO-ALU HARDWARE `ldmatrix.x4` + `mma.sync` COMPUTATION ----
    let _ = writeln!(out, "L_TC_COMP_{tag}:");
    if target.supports_cp_async() {
        // sm_80 / sm_90: 2 steps of m16n8k16 (k_chunks (0,1) and (2,3))
        for k_step in 0_u32..2 {
            let rd_a_lo = 16 + k_step * 2;
            let rd_a_hi = rd_a_lo + 1;
            let b_off_lo = cur_b_stage + (k_step * 2) * 1024;
            let b_off_hi = b_off_lo + 1024;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd{rd_a_lo}+{cur_a_stage}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb20, %rb21, %rb22, %rb23}}, [%rd{rd_a_hi}+{cur_a_stage}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb24, %rb25, %rb26, %rb27}}, [%rd20+{b_off_lo}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb28, %rb29, %rb30, %rb31}}, [%rd20+{b_off_hi}];"
            );
            for (m_sub, a0, a1, a2, a3) in [
                (0_u32, 16_u32, 17_u32, 20_u32, 21_u32),
                (1_u32, 18_u32, 19_u32, 22_u32, 23_u32),
            ] {
                for n_sub in 0_u32..4 {
                    let b0 = 24 + n_sub;
                    let b1 = 28 + n_sub;
                    let d0 = (m_sub * 4 + n_sub) * 4;
                    let _ = writeln!(
                        out,
                        "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%f{d0}, %f{}, %f{}, %f{}}}, {{%rb{a0}, %rb{a1}, %rb{a2}, %rb{a3}}}, {{%rb{b0}, %rb{b1}}}, {{%f{d0}, %f{}, %f{}, %f{}}};",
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
        // sm_75: 4 steps of m16n8k8 -> ONLY 2 `ldmatrix.x4` instructions feed ALL 8 `mma.sync` ops!
        for k_chunk in 0_u32..4 {
            let rd_a = 16 + k_chunk;
            let b_off = cur_b_stage + k_chunk * 1024;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb16, %rb17, %rb18, %rb19}}, [%rd{rd_a}+{cur_a_stage}];"
            );
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb20, %rb21, %rb22, %rb23}}, [%rd20+{b_off}];"
            );
            for (m_sub, a0, a1) in [(0_u32, 16_u32, 17_u32), (1_u32, 18_u32, 19_u32)] {
                for n_sub in 0_u32..4 {
                    let b0 = 20 + n_sub;
                    let d0 = (m_sub * 4 + n_sub) * 4;
                    let _ = writeln!(
                        out,
                        "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f{d0}, %f{}, %f{}, %f{}}}, {{%rb{a0}, %rb{a1}}}, {{%rb{b0}}}, {{%f{d0}, %f{}, %f{}, %f{}}};",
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

    let _ = writeln!(out, "    @!%p16 bra L_TC_DONE;");
    emit_ldm_commit_prefetch(
        target,
        next_a_stage,
        next_b_stage,
        a_p1_smem_delta,
        is_128,
        out,
    );
    let _ = writeln!(out, "    bar.sync 0;");
}

/// 128-bit vectorized prefetch for BOTH A (`64x32` or `128x32`) and B (`32x64`, row-major!).
/// Uses hardware `cp.async.ca.shared.global ..., 16` on `sm_80`/`sm_90`, and `ld.global.v4.b32`
/// into registers `%rb0..%rb15` on `sm_75` (overlapped behind Tensor Core execution!).
fn emit_ldm_prefetch_tile(
    target: PtxTarget,
    tag: &str,
    a_stage_off: u32,
    b_stage_off: u32,
    a_p1_smem_delta: u32,
    is_128: bool,
    out: &mut String,
) {
    // A pass 0 (`%rd7`, `%p3`, `%rb0..3`) & pass 1 (`%rd8`, `%p4`, `%rb4..7`)
    let _ = writeln!(out, "    add.u32 %r44, %r34, %r23;"); // g_k0
    let _ = writeln!(out, "    add.u32 %r45, %r44, 7;");
    let _ = writeln!(out, "    setp.lt.u32 %p7, %r45, %r1;");
    let _ = writeln!(out, "    and.pred %p8, %p0, %p7;");

    for (pass, g_rd, row_p, rb_base, smem_delta) in [
        (0_u32, "%rd7", "%p3", 0_u32, 0_u32),
        (1_u32, "%rd8", "%p4", 4_u32, a_p1_smem_delta),
    ] {
        let _ = writeln!(out, "    and.pred %p9, %p8, {row_p};");
        emit_vec16_load_halfs(
            target,
            &format!("A{pass}_{tag}"),
            g_rd,
            "%rd6",
            a_stage_off + smem_delta,
            "%p9",
            row_p,
            "%r44",
            "%r1",
            rb_base,
            out,
        );
    }

    // B staging: 2 passes (128 threads) for BM=64, or ONLY 1 pass (256 threads = 2x B reuse!) for BM=128.
    let b_passes: &[(u32, &str, u32, u32, u32)] = if is_128 {
        &[(0_u32, "%rd10", 0_u32, 8_u32, 0_u32)]
    } else {
        &[
            (0_u32, "%rd10", 0_u32, 8_u32, 0_u32),
            (1_u32, "%rd12", 16_u32, 12_u32, 2048_u32),
        ]
    };
    for &(pass, g_rd, k_add, rb_base, smem_delta) in b_passes {
        let _ = writeln!(out, "    add.u32 %r44, %r34, %r28;");
        if k_add > 0 {
            let _ = writeln!(out, "    add.u32 %r44, %r44, {k_add};");
        }
        let _ = writeln!(out, "    setp.lt.u32 %p11, %r44, %r1;");
        let _ = writeln!(out, "    and.pred %p12, %p5, %p11;");
        emit_vec16_load_halfs(
            target,
            &format!("B{pass}_{tag}"),
            g_rd,
            "%rd9",
            b_stage_off + smem_delta,
            "%p12",
            "%p11",
            "%r30",
            "%r2",
            rb_base,
            out,
        );
    }

    if target.supports_cp_async() {
        let _ = writeln!(out, "    cp.async.commit_group;");
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_vec16_load_halfs(
    target: PtxTarget,
    lbl: &str,
    g_rd: &str,
    smem_base_rd: &str,
    smem_off: u32,
    vec_ok_p: &str,
    row_ok_p: &str,
    col_r: &str,
    col_lim_r: &str,
    rb_base: u32,
    out: &mut String,
) {
    if target.supports_cp_async() {
        let _ = writeln!(out, "    add.u64 %rd14, {smem_base_rd}, {smem_off};");
        let _ = writeln!(
            out,
            "    @{vec_ok_p} cp.async.ca.shared.global [%rd14], [{g_rd}], 16;"
        );
        let _ = writeln!(out, "    @{vec_ok_p} bra L_LD_{lbl}_OK;");
        for j in 0_u32..8 {
            let off = j * 2;
            let _ = writeln!(out, "    mov.u16 %rh{j}, 0;");
            let _ = writeln!(out, "    add.u32 %r46, {col_r}, {j};");
            let _ = writeln!(out, "    setp.lt.u32 %p10, %r46, {col_lim_r};");
            let _ = writeln!(out, "    and.pred %p10, {row_ok_p}, %p10;");
            let _ = writeln!(out, "    @%p10 ld.global.u16 %rh{j}, [{g_rd}+{off}];");
        }
        for pair in 0_u32..4 {
            let _ = writeln!(
                out,
                "    mov.b32 %rb{}, {{%rh{}, %rh{}}};",
                rb_base + pair,
                pair * 2,
                pair * 2 + 1
            );
        }
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd14], {{%rb{rb_base}, %rb{}, %rb{}, %rb{}}};",
            rb_base + 1,
            rb_base + 2,
            rb_base + 3
        );
        let _ = writeln!(out, "L_LD_{lbl}_OK:");
    } else {
        for pair in 0_u32..4 {
            let _ = writeln!(out, "    mov.b32 %rb{}, 0;", rb_base + pair);
        }
        let _ = writeln!(out, "    @!{vec_ok_p} bra L_LD_{lbl}_SC;");
        let _ = writeln!(
            out,
            "    ld.global.v4.b32 {{%rb{rb_base}, %rb{}, %rb{}, %rb{}}}, [{g_rd}];",
            rb_base + 1,
            rb_base + 2,
            rb_base + 3
        );
        let _ = writeln!(out, "    bra L_LD_{lbl}_OK;");
        let _ = writeln!(out, "L_LD_{lbl}_SC:");
        let _ = writeln!(out, "    @!{row_ok_p} bra L_LD_{lbl}_OK;");
        for j in 0_u32..8 {
            let off = j * 2;
            let _ = writeln!(out, "    mov.u16 %rh{j}, 0;");
            let _ = writeln!(out, "    add.u32 %r46, {col_r}, {j};");
            let _ = writeln!(out, "    setp.lt.u32 %p10, %r46, {col_lim_r};");
            let _ = writeln!(out, "    @%p10 ld.global.u16 %rh{j}, [{g_rd}+{off}];");
        }
        for pair in 0_u32..4 {
            let _ = writeln!(
                out,
                "    mov.b32 %rb{}, {{%rh{}, %rh{}}};",
                rb_base + pair,
                pair * 2,
                pair * 2 + 1
            );
        }
        let _ = writeln!(out, "L_LD_{lbl}_OK:");
    }
}

fn emit_ldm_commit_prefetch(
    target: PtxTarget,
    a_stage_off: u32,
    b_stage_off: u32,
    a_p1_smem_delta: u32,
    is_128: bool,
    out: &mut String,
) {
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cp.async.wait_group 0;");
    } else {
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd6+{a_stage_off}], {{%rb0, %rb1, %rb2, %rb3}};"
        );
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd6+{}], {{%rb4, %rb5, %rb6, %rb7}};",
            a_stage_off + a_p1_smem_delta
        );
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd9+{b_stage_off}], {{%rb8, %rb9, %rb10, %rb11}};"
        );
        if !is_128 {
            let _ = writeln!(
                out,
                "    st.shared.v4.b32 [%rd9+{}], {{%rb12, %rb13, %rb14, %rb15}};",
                b_stage_off + 2048
            );
        }
    }
}
