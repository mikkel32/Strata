use std::fmt::Write;

use strata_ir::{EpilogueOp, TileKernel, TileOp, UnaryOp};
use strata_types::DType;

use crate::target::PtxTarget;

/// Format an `f32` value as an exact IEEE-754 PTX hexadecimal float literal (`0fXXXXXXXX`).
pub(crate) fn ptx_f32_hex(val: f32) -> String {
    format!("0f{:08X}", val.to_bits())
}

/// Emit a complete, executable, shared-memory-tiled GEMM `.entry` kernel from a verified `TileKernel`.
///
/// - Block geometry: `16 x 16 = 256` threads per CTA (every thread computes 1 output element).
/// - On `sm_80` / `sm_90`: double-buffered 2-stage SRAM ring with `cp.async.ca.shared.global`,
///   `cp.async.commit_group`, `cp.async.wait_group 0`, and non-predicated `bar.sync 0`.
/// - On `sm_75`: synchronous `ld.global` + `st.shared` + `bar.sync 0` for local Turing execution.
/// - Supports fused register-level `t1.58` (`Radix3x5`) unpacking directly inside the K-tile inner
///   loop (keeping weights packed across HBM -> SRAM) and fused register epilogues (bias, scalar,
///   ReLU, SiLU, GeLU, Neg, Exp, Tanh).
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

    let stages: u32 = if target.supports_cp_async() {
        kernel.schedule.pipe_stages.clamp(2, 3)
    } else {
        1
    };
    let a_stage_bytes = 16_u32 * 16 * 4; // 1024 B per 16x16 f32 tile
    let b_stage_bytes = if has_t158_unpack {
        16_u32 * 16 // 256 B packed u8 tile
    } else {
        16_u32 * 16 * 4 // 1024 B f32 tile
    };

    let _ = writeln!(
        out,
        "// Strata TileIR kernel: @{} | target={} | stages={} | t1.58_reg_unpack={}",
        kernel.name,
        target.sm_str(),
        stages,
        has_t158_unpack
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
    let _ = writeln!(out, "    .reg .pred %p<16>;");
    let _ = writeln!(out, "    .reg .u32 %r<48>;");
    let _ = writeln!(out, "    .reg .s32 %rs<8>;");
    let _ = writeln!(out, "    .reg .u64 %rd<32>;");
    let _ = writeln!(out, "    .reg .f32 %f<24>;");
    let _ = writeln!(
        out,
        "    .shared .align 16 .b8 smem_a[{}];",
        a_stage_bytes * stages
    );
    let _ = writeln!(
        out,
        "    .shared .align 16 .b8 smem_b[{}];",
        b_stage_bytes * stages
    );
    if has_t158_unpack {
        let _ = writeln!(
            out,
            "    .shared .align 16 .b8 smem_b_slot[{}];",
            b_stage_bytes * stages
        );
    }
    let _ = writeln!(out);

    // Load parameters & thread coordinates.
    let _ = writeln!(out, "    ld.param.u64 %rd0, [param_a];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [param_b];");
    if bias_param_idx.is_some() {
        let _ = writeln!(out, "    ld.param.u64 %rd2, [param_bias];");
    }
    let _ = writeln!(out, "    ld.param.u64 %rd3, [param_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [param_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [param_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [param_n];");
    let _ = writeln!(out);
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %tid.y;");
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.y;");
    let _ = writeln!(out, "    mul.lo.u32 %r7, %r6, 16;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, %r4;"); // row = ctaid.y * 16 + tid.y
    let _ = writeln!(out, "    mul.lo.u32 %r8, %r5, 16;");
    let _ = writeln!(out, "    add.u32 %r8, %r8, %r3;"); // col = ctaid.x * 16 + tid.x
    let _ = writeln!(out, "    mul.lo.u32 %r9, %r4, 16;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, %r3;"); // local_tid = ty * 16 + tx
    let _ = writeln!(out);
    let _ = writeln!(out, "    mov.f32 %f0, {};", ptx_f32_hex(0.0)); // acc = 0.0
    let _ = writeln!(out, "    mov.f32 %f1, {};", ptx_f32_hex(0.0)); // zero constant
    let _ = writeln!(out, "    mov.u32 %r10, 0;"); // k0 = 0
    let _ = writeln!(out, "    mov.u32 %r11, 0;"); // stage_idx = 0
    let _ = writeln!(out, "    mov.u64 %rd4, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd5, smem_b;");
    if has_t158_unpack {
        let _ = writeln!(out, "    mov.u64 %rd6, smem_b_slot;");
    }
    let _ = writeln!(out);

    // K-tile loop.
    let _ = writeln!(out, "L_K_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r10, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_K_DONE;");
    let _ = writeln!(out);

    // Compute active SRAM stage byte offset.
    if stages > 1 {
        let _ = writeln!(out, "    rem.u32 %r12, %r11, {stages};");
    } else {
        let _ = writeln!(out, "    mov.u32 %r12, 0;");
    }
    let _ = writeln!(out, "    mul.lo.u32 %r13, %r12, {a_stage_bytes};");
    let _ = writeln!(out, "    mul.lo.u32 %r14, %r9, 4;");
    let _ = writeln!(out, "    add.u32 %r15, %r13, %r14;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd7, %r15;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd4, %rd7;"); // smem_a dst ptr

    // Stage A[row, k0 + tx]
    let _ = writeln!(out, "    add.u32 %r16, %r10, %r3;"); // a_col = k0 + tx
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r7, %r0;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r16, %r1;");
    let _ = writeln!(out, "    and.pred %p3, %p1, %p2;");
    let _ = writeln!(out, "    mul.lo.u32 %r17, %r7, %r1;");
    let _ = writeln!(out, "    add.u32 %r17, %r17, %r16;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r17, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd0, %rd9;"); // gmem A ptr
    let _ = writeln!(out, "    @!%p3 st.shared.f32 [%rd8], %f1;");
    if target.supports_cp_async() {
        let _ = writeln!(
            out,
            "    @%p3 cp.async.ca.shared.global [%rd8], [%rd10], 4;"
        );
    } else {
        let _ = writeln!(out, "    mov.f32 %f2, %f1;");
        let _ = writeln!(out, "    @%p3 ld.global.f32 %f2, [%rd10];");
        let _ = writeln!(out, "    @%p3 st.shared.f32 [%rd8], %f2;");
    }
    let _ = writeln!(out);

    // Stage B[k0 + ty, col]
    let _ = writeln!(out, "    add.u32 %r18, %r10, %r4;"); // b_row = k0 + ty
    let _ = writeln!(out, "    setp.lt.u32 %p4, %r18, %r1;");
    let _ = writeln!(out, "    setp.lt.u32 %p5, %r8, %r2;");
    let _ = writeln!(out, "    and.pred %p6, %p4, %p5;");
    let _ = writeln!(out, "    mul.lo.u32 %r19, %r18, %r2;");
    let _ = writeln!(out, "    add.u32 %r19, %r19, %r8;"); // linear B index

    if has_t158_unpack {
        // Keep t1.58 weights packed across HBM -> SRAM (1 packed byte + 1 slot byte in SRAM).
        let _ = writeln!(out, "    mul.lo.u32 %r20, %r12, {b_stage_bytes};");
        let _ = writeln!(out, "    add.u32 %r21, %r20, %r9;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd11, %r21;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd5, %rd11;"); // smem_b dst ptr (u8)
        let _ = writeln!(out, "    add.u64 %rd13, %rd6, %rd11;"); // smem_b_slot dst ptr (u8)
        let _ = writeln!(out, "    div.u32 %r22, %r19, 5;"); // byte_idx = linear / 5
        let _ = writeln!(out, "    rem.u32 %r23, %r19, 5;"); // slot = linear % 5
        let _ = writeln!(out, "    cvt.u64.u32 %rd14, %r22;");
        let _ = writeln!(out, "    add.u64 %rd15, %rd1, %rd14;");
        let _ = writeln!(out, "    mov.u32 %r24, 121;"); // digit 1 in all 5 slots -> trit 0
        let _ = writeln!(out, "    mov.u32 %r25, 0;");
        let _ = writeln!(out, "    @%p6 ld.global.u8 %r24, [%rd15];");
        let _ = writeln!(out, "    @%p6 mov.u32 %r25, %r23;");
        let _ = writeln!(out, "    st.shared.u8 [%rd12], %r24;");
        let _ = writeln!(out, "    st.shared.u8 [%rd13], %r25;");
    } else {
        let _ = writeln!(out, "    mul.lo.u32 %r20, %r12, {b_stage_bytes};");
        let _ = writeln!(out, "    add.u32 %r21, %r20, %r14;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd11, %r21;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd5, %rd11;"); // smem_b dst ptr
        let _ = writeln!(out, "    mul.wide.u32 %rd14, %r19, 4;");
        let _ = writeln!(out, "    add.u64 %rd15, %rd1, %rd14;");
        let _ = writeln!(out, "    @!%p6 st.shared.f32 [%rd12], %f1;");
        if target.supports_cp_async() {
            let _ = writeln!(
                out,
                "    @%p6 cp.async.ca.shared.global [%rd12], [%rd15], 4;"
            );
        } else {
            let _ = writeln!(out, "    mov.f32 %f3, %f1;");
            let _ = writeln!(out, "    @%p6 ld.global.f32 %f3, [%rd15];");
            let _ = writeln!(out, "    @%p6 st.shared.f32 [%rd12], %f3;");
        }
    }

    if target.supports_cp_async() {
        let _ = writeln!(out, "    cp.async.commit_group;");
        let _ = writeln!(out, "    cp.async.wait_group 0;");
    }
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out);

    // Inner K-tile dot product loop (p = 0..16) in registers.
    let _ = writeln!(out, "    mov.u32 %r26, 0;");
    let _ = writeln!(out, "L_INNER_K:");
    let _ = writeln!(out, "    setp.ge.u32 %p7, %r26, 16;");
    let _ = writeln!(out, "    @%p7 bra L_INNER_DONE;");

    // Load A[ty, p] from smem_a[stage]
    let _ = writeln!(out, "    mul.lo.u32 %r27, %r4, 16;");
    let _ = writeln!(out, "    add.u32 %r27, %r27, %r26;");
    let _ = writeln!(out, "    mul.lo.u32 %r27, %r27, 4;");
    let _ = writeln!(out, "    add.u32 %r27, %r27, %r13;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd16, %r27;");
    let _ = writeln!(out, "    add.u64 %rd17, %rd4, %rd16;");
    let _ = writeln!(out, "    ld.shared.f32 %f4, [%rd17];");

    // Load B[p, tx] from smem_b[stage] (with fused register-level t1.58 unpack if packed)
    if has_t158_unpack {
        let _ = writeln!(out, "    mul.lo.u32 %r28, %r26, 16;");
        let _ = writeln!(out, "    add.u32 %r28, %r28, %r3;");
        let _ = writeln!(out, "    add.u32 %r28, %r28, %r20;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd18, %r28;");
        let _ = writeln!(out, "    add.u64 %rd19, %rd5, %rd18;");
        let _ = writeln!(out, "    add.u64 %rd20, %rd6, %rd18;");
        let _ = writeln!(out, "    ld.shared.u8 %r29, [%rd19];");
        let _ = writeln!(out, "    ld.shared.u8 %r30, [%rd20];");
        // Fused branchless Radix3x5 base-3 register unpack: digit = (byte / 3^slot) % 3; trit = digit - 1
        let _ = writeln!(out, "    mov.u32 %r31, 1;");
        let _ = writeln!(out, "    setp.eq.u32 %p8, %r30, 1;");
        let _ = writeln!(out, "    selp.u32 %r31, 3, %r31, %p8;");
        let _ = writeln!(out, "    setp.eq.u32 %p8, %r30, 2;");
        let _ = writeln!(out, "    selp.u32 %r31, 9, %r31, %p8;");
        let _ = writeln!(out, "    setp.eq.u32 %p8, %r30, 3;");
        let _ = writeln!(out, "    selp.u32 %r31, 27, %r31, %p8;");
        let _ = writeln!(out, "    setp.eq.u32 %p8, %r30, 4;");
        let _ = writeln!(out, "    selp.u32 %r31, 81, %r31, %p8;");
        let _ = writeln!(out, "    div.u32 %r32, %r29, %r31;");
        let _ = writeln!(out, "    rem.u32 %r33, %r32, 3;");
        let _ = writeln!(out, "    cvt.s32.u32 %rs0, %r33;");
        let _ = writeln!(out, "    sub.s32 %rs1, %rs0, 1;");
        let _ = writeln!(out, "    cvt.rn.f32.s32 %f5, %rs1;");
    } else {
        let _ = writeln!(out, "    mul.lo.u32 %r28, %r26, 16;");
        let _ = writeln!(out, "    add.u32 %r28, %r28, %r3;");
        let _ = writeln!(out, "    mul.lo.u32 %r28, %r28, 4;");
        let _ = writeln!(out, "    add.u32 %r28, %r28, %r20;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd18, %r28;");
        let _ = writeln!(out, "    add.u64 %rd19, %rd5, %rd18;");
        let _ = writeln!(out, "    ld.shared.f32 %f5, [%rd19];");
    }

    let _ = writeln!(out, "    fma.rn.f32 %f0, %f4, %f5, %f0;");
    let _ = writeln!(out, "    add.u32 %r26, %r26, 1;");
    let _ = writeln!(out, "    bra L_INNER_K;");

    let _ = writeln!(out, "L_INNER_DONE:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r10, %r10, 16;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, 1;");
    let _ = writeln!(out, "    bra L_K_LOOP;");
    let _ = writeln!(out);

    // Epilogue & bounds-checked global store.
    let _ = writeln!(out, "L_K_DONE:");
    let _ = writeln!(out, "    setp.lt.u32 %p9, %r7, %r0;");
    let _ = writeln!(out, "    setp.lt.u32 %p10, %r8, %r2;");
    let _ = writeln!(out, "    and.pred %p11, %p9, %p10;");
    let _ = writeln!(out, "    @!%p11 bra L_EXIT;");
    let _ = writeln!(out, "    mul.lo.u32 %r34, %r7, %r2;");
    let _ = writeln!(out, "    add.u32 %r34, %r34, %r8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r34, 4;");

    emit_fused_epilogue_ops(&epilogues, out);

    let _ = writeln!(out, "    add.u64 %rd23, %rd3, %rd21;");
    let _ = writeln!(out, "    st.global.f32 [%rd23], %f0;");
    let _ = writeln!(out, "L_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

pub(crate) fn emit_fused_epilogue_ops(epilogues: &[&EpilogueOp], out: &mut String) {
    for ep in epilogues {
        match ep {
            EpilogueOp::AddBiasParam { .. } => {
                let _ = writeln!(out, "    // fused epilogue: add_bias in REG");
                let _ = writeln!(out, "    add.u64 %rd22, %rd2, %rd21;");
                let _ = writeln!(out, "    ld.global.f32 %f6, [%rd22];");
                let _ = writeln!(out, "    add.f32 %f0, %f0, %f6;");
            }
            EpilogueOp::AddScalar { scalar } => {
                let _ = writeln!(
                    out,
                    "    add.f32 %f0, %f0, {};",
                    ptx_f32_hex(*scalar as f32)
                );
            }
            EpilogueOp::MulScalar { scalar } => {
                let _ = writeln!(
                    out,
                    "    mul.f32 %f0, %f0, {};",
                    ptx_f32_hex(*scalar as f32)
                );
            }
            EpilogueOp::Unary(u) => emit_unary_in_f0(*u, out),
            EpilogueOp::Cast(_) => {
                // Accumulator remains FP32 for host-visible output store.
            }
        }
    }
}

pub(crate) fn emit_unary_in_f0(kind: UnaryOp, out: &mut String) {
    match kind {
        UnaryOp::Neg => {
            let _ = writeln!(out, "    neg.f32 %f0, %f0;");
        }
        UnaryOp::Relu => {
            let _ = writeln!(out, "    max.f32 %f0, %f0, {};", ptx_f32_hex(0.0));
        }
        UnaryOp::Exp => {
            let _ = writeln!(
                out,
                "    mul.f32 %f7, %f0, {};",
                ptx_f32_hex(std::f32::consts::LOG2_E)
            );
            let _ = writeln!(out, "    ex2.approx.f32 %f0, %f7;");
        }
        UnaryOp::Log => {
            let _ = writeln!(out, "    lg2.approx.f32 %f7, %f0;");
            let _ = writeln!(
                out,
                "    mul.f32 %f0, %f7, {};",
                ptx_f32_hex(std::f32::consts::LN_2)
            );
        }
        UnaryOp::Rsqrt => {
            let _ = writeln!(out, "    rsqrt.approx.f32 %f0, %f0;");
        }
        UnaryOp::Sin => {
            let _ = writeln!(out, "    sin.approx.f32 %f0, %f0;");
        }
        UnaryOp::Cos => {
            let _ = writeln!(out, "    cos.approx.f32 %f0, %f0;");
        }
        UnaryOp::Tanh => {
            let _ = writeln!(out, "    tanh.approx.f32 %f0, %f0;");
        }
        UnaryOp::Silu => {
            // silu(x) = x / (1 + exp(-x))
            let _ = writeln!(out, "    // fused epilogue: silu in REG");
            let _ = writeln!(out, "    neg.f32 %f7, %f0;");
            let _ = writeln!(
                out,
                "    mul.f32 %f8, %f7, {};",
                ptx_f32_hex(std::f32::consts::LOG2_E)
            );
            let _ = writeln!(out, "    ex2.approx.f32 %f9, %f8;");
            let _ = writeln!(out, "    add.f32 %f10, %f9, {};", ptx_f32_hex(1.0));
            let _ = writeln!(out, "    rcp.rn.f32 %f11, %f10;");
            let _ = writeln!(out, "    mul.f32 %f0, %f0, %f11;");
        }
        UnaryOp::Gelu => {
            // gelu(x) = 0.5 * x * (1 + tanh(0.7978846 * (x + 0.044715 * x^3)))
            let _ = writeln!(out, "    // fused epilogue: gelu in REG");
            let _ = writeln!(out, "    mul.f32 %f7, %f0, %f0;");
            let _ = writeln!(out, "    mul.f32 %f8, %f7, %f0;");
            let _ = writeln!(out, "    mul.f32 %f9, %f8, {};", ptx_f32_hex(0.044_715));
            let _ = writeln!(out, "    add.f32 %f10, %f0, %f9;");
            let _ = writeln!(out, "    mul.f32 %f11, %f10, {};", ptx_f32_hex(0.797_884_6));
            let _ = writeln!(out, "    tanh.approx.f32 %f12, %f11;");
            let _ = writeln!(out, "    add.f32 %f13, %f12, {};", ptx_f32_hex(1.0));
            let _ = writeln!(out, "    mul.f32 %f14, %f0, {};", ptx_f32_hex(0.5));
            let _ = writeln!(out, "    mul.f32 %f0, %f14, %f13;");
        }
        UnaryOp::GtZero => {
            let _ = writeln!(out, "    setp.gt.f32 %p12, %f0, {};", ptx_f32_hex(0.0));
            let _ = writeln!(
                out,
                "    selp.f32 %f0, {}, {}, %p12;",
                ptx_f32_hex(1.0),
                ptx_f32_hex(0.0)
            );
        }
    }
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
