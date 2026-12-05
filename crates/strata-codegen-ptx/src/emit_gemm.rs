use std::fmt::Write;

use strata_ir::{EpilogueOp, TileKernel, TileOp, UnaryOp};
use strata_types::DType;

use crate::emit_mma::emit_tensor_core_gemm_entry;
use crate::emit_t158::emit_t158_gemm_entry;
use crate::target::PtxTarget;

/// Format an `f32` value as an exact IEEE-754 PTX hexadecimal float literal (`0fXXXXXXXX`).
pub(crate) fn ptx_f32_hex(val: f32) -> String {
    format!("0f{:08X}", val.to_bits())
}

/// Emit high-throughput PTX `.entry` kernel(s) from a verified `TileKernel`.
///
/// - Packed `t1.58` kernels route to `emit_t158_gemm_entry`.
/// - Dense kernels emit a 128x128 CTA / 8x8 thread register-tiled FP32 GEMM (`block=(16,16,1)`)
///   with 128-bit `ld.global.v4.u32`/`st.global.v4.f32`, bank-conflict-free double-buffered SRAM,
///   zero inner-loop address ALU, 1 `bar.sync` per K-tile, and 512 unrolled FMAs per K-tile.
/// - Dense `bf16` kernels additionally emit a warp-level Tensor Core `mma.sync` `.entry <name>_tc`
///   (`128x128x32`, 8 warps = 256 threads, `m16n8k8` on `sm_75`, `m16n8k16` on `sm_80`/`sm_90`).
pub(crate) fn emit_tiled_gemm_entry(kernel: &TileKernel, target: PtxTarget, out: &mut String) {
    let has_t158_unpack = kernel.k_loop_ops.iter().any(|op| {
        matches!(
            op,
            TileOp::UnpackSubByteInReg {
                src_dtype: DType::T1_58,
                ..
            }
        )
    });
    let bias_param_idx: Option<usize> = kernel.epilogue_ops.iter().find_map(|op| match op {
        TileOp::FusedEpilogue {
            op: EpilogueOp::AddBiasParam { param_index },
            ..
        } => Some(*param_index),
        _ => None,
    });
    let epilogues: Vec<&EpilogueOp> = kernel
        .epilogue_ops
        .iter()
        .filter_map(|op| match op {
            TileOp::FusedEpilogue { op, .. } => Some(op),
            _ => None,
        })
        .collect();

    if has_t158_unpack {
        emit_t158_gemm_entry(kernel, target, bias_param_idx, &epilogues, out);
        return;
    }

    emit_dense_reg_tiled_fp32_entry(kernel, target, bias_param_idx, &epilogues, out);

    if kernel.out_dtype == DType::Bf16 {
        out.push('\n');
        emit_tensor_core_gemm_entry(kernel, target, bias_param_idx, &epilogues, out);
    }
}

/// High-throughput 128x128 CTA / 8x8 thread-level register-tiled FP32 GEMM (`BM=128, BN=128, BK=8`,
/// `block=(16,16,1)` = 256 threads, 64 FP32 accumulators per thread):
///
/// - **Strided bank-conflict-free micro-tile ownership:** thread `(tx, ty)` owns rows
///   `[ty*4..ty*4+3]` & `[ty*4+64..ty*4+67]` and cols `[tx*4..tx*4+3]` & `[tx*4+64..tx*4+67]`,
///   so every `ld.shared.v4.f32` across a half-warp hits 32 distinct banks with ZERO bank conflicts
///   and ZERO inner-loop address arithmetic (`[%rd_a + k*512 + 0/256]`, `[%rd_b + k*512 + 0/256]`)!
/// - **128-bit vectorized HBM loads/stores:** every thread issues ONE `ld.global.v4.u32` for A
///   (`128x8 = 256 float4`s) and ONE `ld.global.v4.u32` (or `cp.async.ca.shared.global ..., 16`
///   on `sm_80`/`sm_90`) for B (`8x128 = 256 float4`s) per K-tile, overlapped with 512 unrolled FMAs.
/// - **Double-buffered ping-pong SRAM (16 KB):** only ONE `bar.sync 0` per K-tile.
fn emit_dense_reg_tiled_fp32_entry(
    kernel: &TileKernel,
    target: PtxTarget,
    bias_param_idx: Option<usize>,
    epilogues: &[&EpilogueOp],
    out: &mut String,
) {
    let stage_bytes: u32 = 8 * 128 * 4; // 4096 B per stage (16 KB total double-buffered)

    let _ = writeln!(
        out,
        "// Strata HPC TileIR kernel: @{} | target={} | stages=2 | tile=128x128x8 | microtile=8x8 | block=16x16 | vec=128b | swizzle=strided64",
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
    let _ = writeln!(out, "    .reg .pred %p<20>;");
    let _ = writeln!(out, "    .reg .u32 %r<48>;");
    let _ = writeln!(out, "    .reg .u64 %rd<28>;");
    // %f0..%f63 = 8x8 accumulators (row 0..7 x col 0..7),
    // %f64..%f71 = A frag (8 f32), %f72..%f79 = B frag (8 f32), %f80..%f91 = epilogue temps
    let _ = writeln!(out, "    .reg .f32 %f<92>;");
    let _ = writeln!(
        out,
        "    .shared .align 16 .b8 smem_a[{}];",
        stage_bytes * 2
    );
    let _ = writeln!(
        out,
        "    .shared .align 16 .b8 smem_b[{}];",
        stage_bytes * 2
    );
    let _ = writeln!(out);

    // Load parameters & compute CTA/thread coordinates.
    let _ = writeln!(out, "    ld.param.u64 %rd0, [param_a];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [param_b];");
    if bias_param_idx.is_some() {
        let _ = writeln!(out, "    ld.param.u64 %rd2, [param_bias];");
    }
    let _ = writeln!(out, "    ld.param.u64 %rd3, [param_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [param_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [param_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [param_n];");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // tx in 0..15
    let _ = writeln!(out, "    mov.u32 %r4, %tid.y;"); // ty in 0..15
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.x;");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, 7;"); // cta_n = ctaid.x * 128
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, 7;"); // cta_m = ctaid.y * 128
    let _ = writeln!(out, "    shl.b32 %r7, %r4, 4;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, %r3;"); // tid in 0..255
    let _ = writeln!(out);

    // A global load mapping: `128 x 8` = 256 float4s -> `a_m = tid >> 1` (0..127), `a_k0 = (tid & 1) * 4` (0 or 4).
    let _ = writeln!(out, "    shr.u32 %r8, %r7, 1;"); // a_m in 0..127
    let _ = writeln!(out, "    and.b32 %r9, %r7, 1;");
    let _ = writeln!(out, "    shl.b32 %r9, %r9, 2;"); // a_k0 in {0, 4}
    let _ = writeln!(out, "    add.u32 %r10, %r6, %r8;"); // g_a_m = cta_m + a_m
    // A transposed SRAM stage-0 write base: `smem_a + a_k0 * 512 + a_m * 4` (k+0..3 are +0,+512,+1024,+1536!).
    let _ = writeln!(out, "    mov.u64 %rd4, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd5, smem_b;");
    let _ = writeln!(out, "    shl.b32 %r11, %r9, 9;"); // a_k0 * 512 B
    let _ = writeln!(out, "    shl.b32 %r12, %r8, 2;"); // a_m * 4 B
    let _ = writeln!(out, "    add.u32 %r11, %r11, %r12;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd6, %r11;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd4, %rd6;"); // smem_a_wr_stage0 (stage1 = +4096!)

    // B global load mapping: `8 x 128` = 256 float4s -> `b_k = tid >> 5` (0..7), `b_n_vec = tid & 31` (0..31).
    let _ = writeln!(out, "    shr.u32 %r13, %r7, 5;"); // b_k in 0..7
    let _ = writeln!(out, "    and.b32 %r14, %r7, 31;"); // b_n_vec in 0..31
    let _ = writeln!(out, "    shl.b32 %r15, %r14, 2;");
    let _ = writeln!(out, "    add.u32 %r15, %r5, %r15;"); // g_b_n0 = cta_n + b_n_vec * 4
    // B SRAM stage-0 write base: `smem_b + b_k * 512 + b_n_vec * 16` (16B aligned!).
    let _ = writeln!(out, "    shl.b32 %r16, %r13, 9;");
    let _ = writeln!(out, "    shl.b32 %r17, %r14, 4;");
    let _ = writeln!(out, "    add.u32 %r16, %r16, %r17;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd7, %r16;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd5, %rd7;"); // smem_b_wr_stage0 (stage1 = +4096!)

    // Precompute ZERO-ALU inner-loop SRAM read bases for thread `(tx, ty)`!
    // `rd8 = smem_a + ty * 16` (stage 0), `rd9 = smem_b + tx * 16` (stage 0).
    let _ = writeln!(out, "    shl.b32 %r18, %r4, 4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd8, %r18;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd4, %rd8;"); // smem_a_rd_stage0
    let _ = writeln!(out, "    shl.b32 %r19, %r3, 4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd9, %r19;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd5, %rd9;"); // smem_b_rd_stage0

    // Precompute global A row ptr (`%rd10`) and global B col base (`%rd11`, stride `8*N*4` in `%rd12`).
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r10, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r9;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd13;");
    let _ = writeln!(out, "    shl.b64 %rd10, %rd10, 2;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd0, %rd10;"); // gmem_a ptr at k0 = 0
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r13, %r2;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r15;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd13;");
    let _ = writeln!(out, "    shl.b64 %rd11, %rd11, 2;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd1, %rd11;"); // gmem_b ptr at k0 = 0
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r2, 32;"); // 8 * N * 4 bytes per K-step!

    // Alignment & bounds predicates:
    // `p0 = (K % 4 == 0)`, `p1 = (N % 4 == 0)`, `p2 = (g_a_m < M)`, `p3 = (g_b_n0 + 3 < N)`.
    let _ = writeln!(out, "    and.b32 %r20, %r1, 3;");
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r20, 0;");
    let _ = writeln!(out, "    and.b32 %r21, %r2, 3;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r21, 0;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r10, %r0;");
    let _ = writeln!(out, "    add.u32 %r22, %r15, 3;");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r22, %r2;");
    let _ = writeln!(out, "    and.pred %p11, %p0, %p2;"); // a_align_row_ok
    let _ = writeln!(out, "    and.pred %p12, %p1, %p3;"); // b_align_col_ok
    let _ = writeln!(out);

    // Zero-initialize 8x8 register accumulators `%f0..%f63`.
    let zero_hex = ptx_f32_hex(0.0);
    for acc in 0..64 {
        let _ = writeln!(out, "    mov.f32 %f{acc}, {zero_hex};");
    }
    let _ = writeln!(out, "    mov.u32 %r24, 0;"); // k0 = 0
    let _ = writeln!(out, "    setp.ge.u32 %p4, %r24, %r1;");
    let _ = writeln!(out, "    @%p4 bra L_K_DONE;");
    let _ = writeln!(out);

    // ---- PROLOGUE: Stage tile k0 = 0 into stage 0 (`+0`) ----
    emit_fp32_load_tile(target, "PRO", 0, out);
    if target.supports_cp_async() {
        emit_fp32_store_a_smem(0, out);
        let _ = writeln!(out, "    cp.async.wait_group 0;");
    } else {
        emit_fp32_store_ab_smem(0, out);
    }
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out);

    // ---- DOUBLE-BUFFERED PING-PONG K-LOOP (stage 0 <-> stage 1, 1 `bar.sync` per K-tile, ZERO inner ALU!) ----
    let _ = writeln!(out, "L_K_LOOP:");
    // Half-step 0: compute from stage 0 (`+0`) while prefetching `k0 + 8` into stage 1 (`+4096`)!
    emit_fp32_half_step(target, 0, stage_bytes, "S0", out);
    // Half-step 1: compute from stage 1 (`+4096`) while prefetching `k0 + 8` into stage 0 (`+0`)!
    emit_fp32_half_step(target, stage_bytes, 0, "S1", out);
    let _ = writeln!(out, "    bra L_K_LOOP;");
    let _ = writeln!(out);

    // ---- EPILOGUE & VECTORIZED 128-BIT GLOBAL STORE (`8x8` per thread) ----
    let _ = writeln!(out, "L_K_DONE:");
    // Rows owned: `ty*4 + 0..3` (group 0) and `ty*4 + 64 + 0..3` (group 1).
    // Cols owned: `tx*4 + 0..3` (group 0) and `tx*4 + 64 + 0..3` (group 1).
    let _ = writeln!(out, "    shl.b32 %r34, %r4, 2;");
    let _ = writeln!(out, "    add.u32 %r34, %r6, %r34;"); // row_g0 = cta_m + ty * 4
    let _ = writeln!(out, "    shl.b32 %r35, %r3, 2;");
    let _ = writeln!(out, "    add.u32 %r35, %r5, %r35;"); // col_g0 = cta_n + tx * 4
    let _ = writeln!(out, "    add.u32 %r36, %r35, 3;");
    let _ = writeln!(out, "    setp.lt.u32 %p15, %r36, %r2;");
    let _ = writeln!(out, "    and.pred %p15, %p1, %p15;"); // vec_c0_ok
    let _ = writeln!(out, "    add.u32 %r37, %r35, 67;");
    let _ = writeln!(out, "    setp.lt.u32 %p16, %r37, %r2;");
    let _ = writeln!(out, "    and.pred %p16, %p1, %p16;"); // vec_c1_ok

    for r in 0_u32..8 {
        let row_add = if r < 4 { r } else { 64 + (r - 4) };
        let _ = writeln!(out, "    add.u32 %r38, %r34, {row_add};");
        let _ = writeln!(out, "    setp.lt.u32 %p17, %r38, %r0;");
        let _ = writeln!(out, "    @!%p17 bra L_ST_R{r}_DONE;");
        let _ = writeln!(out, "    mul.lo.u32 %r39, %r38, %r2;");
        let _ = writeln!(out, "    add.u32 %r39, %r39, %r35;");
        let _ = writeln!(out, "    mul.wide.u32 %rd20, %r39, 4;"); // byte offset of (row, col_g0)

        for cg in 0_u32..2 {
            let col_delta = cg * 64;
            let vec_pred = if cg == 0 { "%p15" } else { "%p16" };
            let f_base = r * 8 + cg * 4;
            let cg_byte_off = col_delta * 4;
            if cg == 0 {
                let _ = writeln!(out, "    mov.u64 %rd21, %rd20;");
            } else {
                let _ = writeln!(out, "    add.u64 %rd21, %rd20, {cg_byte_off};");
            }

            // Apply fused epilogue to the 4 columns in this float4 chunk.
            for c in 0_u32..4 {
                let acc = format!("%f{}", f_base + c);
                if bias_param_idx.is_some() {
                    let b_off = c * 4;
                    let col_off = col_delta + c;
                    let _ = writeln!(out, "    add.u32 %r40, %r35, {col_off};");
                    let _ = writeln!(out, "    setp.lt.u32 %p18, %r40, %r2;");
                    let _ = writeln!(out, "    mov.f32 %f80, {zero_hex};");
                    let _ = writeln!(out, "    add.u64 %rd22, %rd2, %rd21;");
                    let _ = writeln!(out, "    @%p18 ld.global.f32 %f80, [%rd22+{b_off}];");
                    let _ = writeln!(out, "    add.f32 {acc}, {acc}, %f80;");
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
                        EpilogueOp::Unary(u) => emit_unary_in_reg(*u, &acc, "%f81", "%p18", out),
                    }
                }
            }

            let _ = writeln!(out, "    add.u64 %rd23, %rd3, %rd21;");
            let _ = writeln!(out, "    @!{vec_pred} bra L_ST_R{r}_G{cg}_SCALAR;");
            let _ = writeln!(
                out,
                "    st.global.v4.f32 [%rd23], {{%f{f_base}, %f{}, %f{}, %f{}}};",
                f_base + 1,
                f_base + 2,
                f_base + 3
            );
            let _ = writeln!(out, "    bra L_ST_R{r}_G{cg}_DONE;");
            let _ = writeln!(out, "L_ST_R{r}_G{cg}_SCALAR:");
            for c in 0_u32..4 {
                let col_off = col_delta + c;
                let byte_off = c * 4;
                let _ = writeln!(out, "    add.u32 %r40, %r35, {col_off};");
                let _ = writeln!(out, "    setp.lt.u32 %p18, %r40, %r2;");
                let _ = writeln!(
                    out,
                    "    @%p18 st.global.f32 [%rd23+{byte_off}], %f{};",
                    f_base + c
                );
            }
            let _ = writeln!(out, "L_ST_R{r}_G{cg}_DONE:");
        }
        let _ = writeln!(out, "L_ST_R{r}_DONE:");
    }

    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

fn emit_fp32_half_step(
    target: PtxTarget,
    cur_stage_off: u32,
    next_stage_off: u32,
    tag: &str,
    out: &mut String,
) {
    let _ = writeln!(out, "    add.u32 %r24, %r24, 8;");
    let _ = writeln!(out, "    setp.lt.u32 %p13, %r24, %r1;"); // has_next
    let _ = writeln!(out, "    @!%p13 bra L_COMP_{tag};");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, 32;"); // A += 8 * 4 B
    let _ = writeln!(out, "    add.u64 %rd11, %rd11, %rd12;"); // B += 8 * N * 4 B
    emit_fp32_load_tile(target, tag, next_stage_off, out);

    // 8 FULLY UNROLLED 8x8 OUTER PRODUCTS = 512 FMAs with ZERO INNER-LOOP ADDRESS ARITHMETIC!
    let _ = writeln!(out, "L_COMP_{tag}:");
    for k in 0_u32..8 {
        let base = cur_stage_off + k * 512;
        let off_hi = base + 256;
        let _ = writeln!(
            out,
            "    ld.shared.v4.f32 {{%f64, %f65, %f66, %f67}}, [%rd8+{base}];"
        );
        let _ = writeln!(
            out,
            "    ld.shared.v4.f32 {{%f68, %f69, %f70, %f71}}, [%rd8+{off_hi}];"
        );
        let _ = writeln!(
            out,
            "    ld.shared.v4.f32 {{%f72, %f73, %f74, %f75}}, [%rd9+{base}];"
        );
        let _ = writeln!(
            out,
            "    ld.shared.v4.f32 {{%f76, %f77, %f78, %f79}}, [%rd9+{off_hi}];"
        );
        for r in 0..8 {
            let fa = 64 + r;
            for c in 0..8 {
                let fb = 72 + c;
                let acc = r * 8 + c;
                let _ = writeln!(out, "    fma.rn.f32 %f{acc}, %f{fa}, %f{fb}, %f{acc};");
            }
        }
    }

    let _ = writeln!(out, "    @!%p13 bra L_K_DONE;");
    if target.supports_cp_async() {
        emit_fp32_store_a_smem(next_stage_off, out);
        let _ = writeln!(out, "    cp.async.wait_group 0;");
    } else {
        emit_fp32_store_ab_smem(next_stage_off, out);
    }
    let _ = writeln!(out, "    bar.sync 0;");
}

fn emit_fp32_load_tile(target: PtxTarget, tag: &str, b_stage_off: u32, out: &mut String) {
    // Load A[g_a_m, k0 + a_k0 .. +3] into %r26..%r29
    let _ = writeln!(out, "    add.u32 %r25, %r24, %r9;");
    let _ = writeln!(out, "    add.u32 %r30, %r25, 3;");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r30, %r1;");
    let _ = writeln!(out, "    and.pred %p6, %p11, %p5;");
    let _ = writeln!(out, "    mov.u32 %r26, 0;");
    let _ = writeln!(out, "    mov.u32 %r27, 0;");
    let _ = writeln!(out, "    mov.u32 %r28, 0;");
    let _ = writeln!(out, "    mov.u32 %r29, 0;");
    let _ = writeln!(out, "    @!%p6 bra L_A_SC_{tag};");
    let _ = writeln!(
        out,
        "    ld.global.v4.u32 {{%r26, %r27, %r28, %r29}}, [%rd10];"
    );
    let _ = writeln!(out, "    bra L_A_OK_{tag};");
    let _ = writeln!(out, "L_A_SC_{tag}:");
    let _ = writeln!(out, "    @!%p2 bra L_A_OK_{tag};");
    for j in 0_u32..4 {
        let dst = 26 + j;
        let off = j * 4;
        let _ = writeln!(out, "    add.u32 %r30, %r25, {j};");
        let _ = writeln!(out, "    setp.lt.u32 %p7, %r30, %r1;");
        let _ = writeln!(out, "    @%p7 ld.global.u32 %r{dst}, [%rd10+{off}];");
    }
    let _ = writeln!(out, "L_A_OK_{tag}:");

    // Load B[k0 + b_k, g_b_n0 .. +3]: `cp.async` 16B directly into SRAM on sm_80+, else `%r30..%r33`
    let _ = writeln!(out, "    add.u32 %r25, %r24, %r13;");
    let _ = writeln!(out, "    setp.lt.u32 %p8, %r25, %r1;");
    let _ = writeln!(out, "    and.pred %p9, %p12, %p8;");
    if target.supports_cp_async() {
        let _ = writeln!(out, "    add.u64 %rd14, %rd7, {b_stage_off};");
        let _ = writeln!(
            out,
            "    @%p9 cp.async.ca.shared.global [%rd14], [%rd11], 16;"
        );
        let _ = writeln!(out, "    @%p9 bra L_B_OK_{tag};");
        let _ = writeln!(out, "    mov.u32 %r30, 0;");
        let _ = writeln!(out, "    mov.u32 %r31, 0;");
        let _ = writeln!(out, "    mov.u32 %r32, 0;");
        let _ = writeln!(out, "    mov.u32 %r33, 0;");
        let _ = writeln!(out, "    @!%p8 bra L_B_ST_{tag};");
        for j in 0_u32..4 {
            let dst = 30 + j;
            let off = j * 4;
            let _ = writeln!(out, "    add.u32 %r41, %r15, {j};");
            let _ = writeln!(out, "    setp.lt.u32 %p10, %r41, %r2;");
            let _ = writeln!(out, "    @%p10 ld.global.u32 %r{dst}, [%rd11+{off}];");
        }
        let _ = writeln!(out, "L_B_ST_{tag}:");
        let _ = writeln!(
            out,
            "    st.shared.v4.u32 [%rd14], {{%r30, %r31, %r32, %r33}};"
        );
        let _ = writeln!(out, "L_B_OK_{tag}:");
        let _ = writeln!(out, "    cp.async.commit_group;");
    } else {
        let _ = writeln!(out, "    mov.u32 %r30, 0;");
        let _ = writeln!(out, "    mov.u32 %r31, 0;");
        let _ = writeln!(out, "    mov.u32 %r32, 0;");
        let _ = writeln!(out, "    mov.u32 %r33, 0;");
        let _ = writeln!(out, "    @!%p9 bra L_B_SC_{tag};");
        let _ = writeln!(
            out,
            "    ld.global.v4.u32 {{%r30, %r31, %r32, %r33}}, [%rd11];"
        );
        let _ = writeln!(out, "    bra L_B_OK_{tag};");
        let _ = writeln!(out, "L_B_SC_{tag}:");
        let _ = writeln!(out, "    @!%p8 bra L_B_OK_{tag};");
        for j in 0_u32..4 {
            let dst = 30 + j;
            let off = j * 4;
            let _ = writeln!(out, "    add.u32 %r41, %r15, {j};");
            let _ = writeln!(out, "    setp.lt.u32 %p10, %r41, %r2;");
            let _ = writeln!(out, "    @%p10 ld.global.u32 %r{dst}, [%rd11+{off}];");
        }
        let _ = writeln!(out, "L_B_OK_{tag}:");
    }
}

fn emit_fp32_store_a_smem(stage_off: u32, out: &mut String) {
    for j in 0_u32..4 {
        let off = stage_off + j * 512;
        let _ = writeln!(out, "    st.shared.u32 [%rd6+{off}], %r{};", 26 + j);
    }
}

fn emit_fp32_store_ab_smem(stage_off: u32, out: &mut String) {
    emit_fp32_store_a_smem(stage_off, out);
    let _ = writeln!(
        out,
        "    st.shared.v4.u32 [%rd7+{stage_off}], {{%r30, %r31, %r32, %r33}};"
    );
}

/// Apply fused epilogue ops in-place to accumulator register `acc`.
pub(crate) fn emit_fused_epilogue_in_reg(
    epilogues: &[&EpilogueOp],
    acc: &str,
    bias_base_rd: &str,
    byte_off_rd: &str,
    tmp_f_base: &str,
    tmp_p: &str,
    out: &mut String,
) {
    for ep in epilogues {
        match ep {
            EpilogueOp::AddBiasParam { .. } => {
                let _ = writeln!(out, "    // fused epilogue: add_bias in REG");
                let _ = writeln!(out, "    add.u64 %rd22, {bias_base_rd}, {byte_off_rd};");
                let _ = writeln!(out, "    ld.global.f32 {tmp_f_base}, [%rd22];");
                let _ = writeln!(out, "    add.f32 {acc}, {acc}, {tmp_f_base};");
            }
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
            EpilogueOp::Unary(u) => emit_unary_in_reg(*u, acc, tmp_f_base, tmp_p, out),
            EpilogueOp::Cast(_) => {}
        }
    }
}

pub(crate) fn emit_unary_in_reg(
    kind: UnaryOp,
    acc: &str,
    tmp_base: &str,
    tmp_p: &str,
    out: &mut String,
) {
    let base_idx: u32 = tmp_base
        .strip_prefix("%f")
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
    let t0 = format!("%f{base_idx}");
    let t1 = format!("%f{}", base_idx + 1);
    let t2 = format!("%f{}", base_idx + 2);
    let t3 = format!("%f{}", base_idx + 3);
    let t4 = format!("%f{}", base_idx + 4);
    let t5 = format!("%f{}", base_idx + 5);
    let t6 = format!("%f{}", base_idx + 6);
    let t7 = format!("%f{}", base_idx + 7);

    match kind {
        UnaryOp::Neg => {
            let _ = writeln!(out, "    neg.f32 {acc}, {acc};");
        }
        UnaryOp::Relu => {
            let _ = writeln!(out, "    max.f32 {acc}, {acc}, {};", ptx_f32_hex(0.0));
        }
        UnaryOp::Exp => {
            let _ = writeln!(
                out,
                "    mul.f32 {t0}, {acc}, {};",
                ptx_f32_hex(std::f32::consts::LOG2_E)
            );
            let _ = writeln!(out, "    ex2.approx.f32 {acc}, {t0};");
        }
        UnaryOp::Log => {
            let _ = writeln!(out, "    lg2.approx.f32 {t0}, {acc};");
            let _ = writeln!(
                out,
                "    mul.f32 {acc}, {t0}, {};",
                ptx_f32_hex(std::f32::consts::LN_2)
            );
        }
        UnaryOp::Rsqrt => {
            let _ = writeln!(out, "    rsqrt.approx.f32 {acc}, {acc};");
        }
        UnaryOp::Sin => {
            let _ = writeln!(out, "    sin.approx.f32 {acc}, {acc};");
        }
        UnaryOp::Cos => {
            let _ = writeln!(out, "    cos.approx.f32 {acc}, {acc};");
        }
        UnaryOp::Tanh => {
            let _ = writeln!(out, "    tanh.approx.f32 {acc}, {acc};");
        }
        UnaryOp::Silu => {
            let _ = writeln!(out, "    neg.f32 {t0}, {acc};");
            let _ = writeln!(
                out,
                "    mul.f32 {t1}, {t0}, {};",
                ptx_f32_hex(std::f32::consts::LOG2_E)
            );
            let _ = writeln!(out, "    ex2.approx.f32 {t2}, {t1};");
            let _ = writeln!(out, "    add.f32 {t3}, {t2}, {};", ptx_f32_hex(1.0));
            let _ = writeln!(out, "    rcp.rn.f32 {t4}, {t3};");
            let _ = writeln!(out, "    mul.f32 {acc}, {acc}, {t4};");
        }
        UnaryOp::Gelu => {
            let _ = writeln!(out, "    mul.f32 {t0}, {acc}, {acc};");
            let _ = writeln!(out, "    mul.f32 {t1}, {t0}, {acc};");
            let _ = writeln!(out, "    mul.f32 {t2}, {t1}, {};", ptx_f32_hex(0.044_715));
            let _ = writeln!(out, "    add.f32 {t3}, {acc}, {t2};");
            let _ = writeln!(out, "    mul.f32 {t4}, {t3}, {};", ptx_f32_hex(0.797_884_6));
            let _ = writeln!(out, "    tanh.approx.f32 {t5}, {t4};");
            let _ = writeln!(out, "    add.f32 {t6}, {t5}, {};", ptx_f32_hex(1.0));
            let _ = writeln!(out, "    mul.f32 {t7}, {acc}, {};", ptx_f32_hex(0.5));
            let _ = writeln!(out, "    mul.f32 {acc}, {t7}, {t6};");
        }
        UnaryOp::GtZero => {
            let _ = writeln!(out, "    setp.gt.f32 {tmp_p}, {acc}, {};", ptx_f32_hex(0.0));
            let _ = writeln!(
                out,
                "    selp.f32 {acc}, {}, {}, {tmp_p};",
                ptx_f32_hex(1.0),
                ptx_f32_hex(0.0)
            );
        }
    }
}

pub(crate) fn emit_unary_in_f0(kind: UnaryOp, out: &mut String) {
    emit_unary_in_reg(kind, "%f0", "%f7", "%p12", out);
}

pub(crate) fn sanitize_symbol(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}
