//! Milestone 20 — Parameterized Autotunable Register-Tiled FP32 GEMM PTX Emitter (`strata_tuned_gemm`).
//!
//! Emits a genuine, schedule-specialized PTX 8.0+ kernel honoring `TuneCandidate`'s exact
//! `(tile_m, tile_n, tile_k, reg_m, reg_n, swizzle_xor)` geometry with cooperative CTA SRAM
//! staging, optional XOR bank-conflict swizzling, and full `(M, K, N)` boundary handling.

use std::fmt::Write;

use strata_opt::TuneCandidate;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit and verify a parameterized tiled GEMM PTX kernel (`strata_tuned_gemm`) for `cand`.
///
/// ABI: `(.param .u64 p_a, .param .u64 p_b, .param .u64 p_c, .param .u32 p_m, .param .u32 p_k, .param .u32 p_n)`
/// Grid: `(ceil(N / tile_n), ceil(M / tile_m), 1)`, Block: `(tile_n / reg_n, tile_m / reg_m, 1)`.
pub fn emit_tunable_gemm_ptx(cand: &TuneCandidate, target: PtxTarget) -> Result<String, PtxError> {
    let bx = cand.block_x();
    let by = cand.block_y();
    let threads = bx * by;
    let rm = cand.reg_m as usize;
    let rn = cand.reg_n as usize;
    let tm = cand.tile_m;
    let tn = cand.tile_n;
    let tk = cand.tile_k;
    let smem_a_elems = tm * tk;
    let smem_b_elems = tk * tn;
    let accum_count = rm * rn;
    let zero_hex = ptx_f32_hex(0.0);

    let mut out = crate::emit_header(target);
    let _ = writeln!(
        out,
        "// Strata M20 Autotuned GEMM: {} | CTA=({tm}x{tn}x{tk}) | reg=({rm}x{rn}) | swizzle={} | target={}",
        cand.name,
        cand.swizzle_xor,
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_tuned_gemm(");
    let _ = writeln!(out, "    .param .u64 p_a,");
    let _ = writeln!(out, "    .param .u64 p_b,");
    let _ = writeln!(out, "    .param .u64 p_c,");
    let _ = writeln!(out, "    .param .u32 p_m,");
    let _ = writeln!(out, "    .param .u32 p_k,");
    let _ = writeln!(out, "    .param .u32 p_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<8>;");
    let _ = writeln!(out, "    .reg .u32 %r<32>;");
    let _ = writeln!(out, "    .reg .u64 %rd<16>;");
    let _ = writeln!(out, "    .reg .f32 %fc<{accum_count}>;");
    let _ = writeln!(out, "    .reg .f32 %fa<{rm}>;");
    let _ = writeln!(out, "    .reg .f32 %fb<{rn}>;");
    let _ = writeln!(out, "    .reg .f32 %ft<4>;");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_a[{smem_a_elems}];");
    let _ = writeln!(out, "    .shared .align 16 .f32 smem_b[{smem_b_elems}];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_a];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_b];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_c];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_m];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_k];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_n];");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // tx
    let _ = writeln!(out, "    mov.u32 %r4, %tid.y;"); // ty
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.y;");
    let _ = writeln!(out, "    mul.lo.u32 %r7, %r6, {tm};"); // cta_row0
    let _ = writeln!(out, "    mul.lo.u32 %r8, %r5, {tn};"); // cta_col0
    let _ = writeln!(out, "    mad.lo.u32 %r9, %r4, {bx}, %r3;"); // flat_tid 0..threads-1
    let _ = writeln!(out, "    mov.u64 %rd3, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd4, smem_b;");

    for i in 0..accum_count {
        let _ = writeln!(out, "    mov.f32 %fc{i}, {zero_hex};");
    }

    let _ = writeln!(out, "    mov.u32 %r10, 0;"); // k0
    let _ = writeln!(out, "L_TG_KLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r10, %r1;");
    let _ = writeln!(out, "    @%p0 bra L_TG_STORE;");

    // Cooperative load of smem_a[tm * tk] (stride = threads)
    let _ = writeln!(out, "    mov.u32 %r11, %r9;");
    let _ = writeln!(out, "L_TG_LDA:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r11, {smem_a_elems};");
    let _ = writeln!(out, "    @%p1 bra L_TG_LDB_INIT;");
    let _ = writeln!(out, "    div.u32 %r12, %r11, {tk};"); // local_r
    let _ = writeln!(out, "    rem.u32 %r13, %r11, {tk};"); // local_k
    let _ = writeln!(out, "    add.u32 %r14, %r7, %r12;"); // g_r
    let _ = writeln!(out, "    add.u32 %r15, %r10, %r13;"); // g_k
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r14, %r0;");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r15, %r1;");
    let _ = writeln!(out, "    and.pred %p4, %p2, %p3;");
    let _ = writeln!(out, "    mov.f32 %ft0, {zero_hex};");
    let _ = writeln!(out, "    @!%p4 bra L_TG_LDA_ST;");
    let _ = writeln!(out, "    mad.lo.u32 %r16, %r14, %r1, %r15;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r16, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd0, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %ft0, [%rd6];");
    let _ = writeln!(out, "L_TG_LDA_ST:");
    if cand.swizzle_xor {
        let mask = tk - 1;
        let _ = writeln!(out, "    and.b32 %r17, %r12, {mask};");
        let _ = writeln!(out, "    xor.b32 %r17, %r13, %r17;");
        let _ = writeln!(out, "    mad.lo.u32 %r18, %r12, {tk}, %r17;");
    } else {
        let _ = writeln!(out, "    mov.u32 %r18, %r11;");
    }
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r18, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd7;");
    let _ = writeln!(out, "    st.shared.f32 [%rd8], %ft0;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, {threads};");
    let _ = writeln!(out, "    bra L_TG_LDA;");

    // Cooperative load of smem_b[tk * tn] (stride = threads)
    let _ = writeln!(out, "L_TG_LDB_INIT:");
    let _ = writeln!(out, "    mov.u32 %r11, %r9;");
    let _ = writeln!(out, "L_TG_LDB:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r11, {smem_b_elems};");
    let _ = writeln!(out, "    @%p1 bra L_TG_SYNC1;");
    let _ = writeln!(out, "    div.u32 %r12, %r11, {tn};"); // local_k
    let _ = writeln!(out, "    rem.u32 %r13, %r11, {tn};"); // local_c
    let _ = writeln!(out, "    add.u32 %r14, %r10, %r12;"); // g_k
    let _ = writeln!(out, "    add.u32 %r15, %r8, %r13;"); // g_c
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r14, %r1;");
    let _ = writeln!(out, "    setp.lt.u32 %p3, %r15, %r2;");
    let _ = writeln!(out, "    and.pred %p4, %p2, %p3;");
    let _ = writeln!(out, "    mov.f32 %ft1, {zero_hex};");
    let _ = writeln!(out, "    @!%p4 bra L_TG_LDB_ST;");
    let _ = writeln!(out, "    mad.lo.u32 %r16, %r14, %r2, %r15;");
    let _ = writeln!(out, "    mul.wide.u32 %rd5, %r16, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd1, %rd5;");
    let _ = writeln!(out, "    ld.global.f32 %ft1, [%rd6];");
    let _ = writeln!(out, "L_TG_LDB_ST:");
    if cand.swizzle_xor {
        let mask = (tn - 1).min(31);
        let _ = writeln!(out, "    and.b32 %r17, %r12, {mask};");
        let _ = writeln!(out, "    xor.b32 %r17, %r13, %r17;");
        let _ = writeln!(out, "    mad.lo.u32 %r18, %r12, {tn}, %r17;");
    } else {
        let _ = writeln!(out, "    mov.u32 %r18, %r11;");
    }
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r18, 4;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd4, %rd7;");
    let _ = writeln!(out, "    st.shared.f32 [%rd8], %ft1;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, {threads};");
    let _ = writeln!(out, "    bra L_TG_LDB;");

    let _ = writeln!(out, "L_TG_SYNC1:");
    let _ = writeln!(out, "    bar.sync 0;");

    // Outer-product register micro-tile loop over `kk in 0..tk`
    let _ = writeln!(out, "    mul.lo.u32 %r20, %r4, {rm};"); // thread_r0 = ty * rm
    let _ = writeln!(out, "    mul.lo.u32 %r21, %r3, {rn};"); // thread_c0 = tx * rn
    let _ = writeln!(out, "    mov.u32 %r22, 0;"); // kk
    let _ = writeln!(out, "L_TG_INNER:");
    let _ = writeln!(out, "    setp.ge.u32 %p5, %r22, {tk};");
    let _ = writeln!(out, "    @%p5 bra L_TG_SYNC2;");

    for i in 0..rm {
        let _ = writeln!(out, "    add.u32 %r23, %r20, {i};");
        if cand.swizzle_xor {
            let mask = tk - 1;
            let _ = writeln!(out, "    and.b32 %r24, %r23, {mask};");
            let _ = writeln!(out, "    xor.b32 %r24, %r22, %r24;");
            let _ = writeln!(out, "    mad.lo.u32 %r25, %r23, {tk}, %r24;");
        } else {
            let _ = writeln!(out, "    mad.lo.u32 %r25, %r23, {tk}, %r22;");
        }
        let _ = writeln!(out, "    mul.wide.u32 %rd9, %r25, 4;");
        let _ = writeln!(out, "    add.u64 %rd10, %rd3, %rd9;");
        let _ = writeln!(out, "    ld.shared.f32 %fa{i}, [%rd10];");
    }
    for j in 0..rn {
        let _ = writeln!(out, "    add.u32 %r23, %r21, {j};");
        if cand.swizzle_xor {
            let mask = (tn - 1).min(31);
            let _ = writeln!(out, "    and.b32 %r24, %r22, {mask};");
            let _ = writeln!(out, "    xor.b32 %r24, %r23, %r24;");
            let _ = writeln!(out, "    mad.lo.u32 %r25, %r22, {tn}, %r24;");
        } else {
            let _ = writeln!(out, "    mad.lo.u32 %r25, %r22, {tn}, %r23;");
        }
        let _ = writeln!(out, "    mul.wide.u32 %rd9, %r25, 4;");
        let _ = writeln!(out, "    add.u64 %rd10, %rd4, %rd9;");
        let _ = writeln!(out, "    ld.shared.f32 %fb{j}, [%rd10];");
    }
    for i in 0..rm {
        for j in 0..rn {
            let acc = i * rn + j;
            let _ = writeln!(out, "    fma.rn.f32 %fc{acc}, %fa{i}, %fb{j}, %fc{acc};");
        }
    }
    let _ = writeln!(out, "    add.u32 %r22, %r22, 1;");
    let _ = writeln!(out, "    bra L_TG_INNER;");

    let _ = writeln!(out, "L_TG_SYNC2:");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r10, %r10, {tk};");
    let _ = writeln!(out, "    bra L_TG_KLOOP;");

    // Store register micro-tile back to global `C` with bounds check
    let _ = writeln!(out, "L_TG_STORE:");
    let _ = writeln!(out, "    mul.lo.u32 %r20, %r4, {rm};");
    let _ = writeln!(out, "    mul.lo.u32 %r21, %r3, {rn};");
    for i in 0..rm {
        let _ = writeln!(out, "    add.u32 %r26, %r7, %r20;");
        let _ = writeln!(out, "    add.u32 %r26, %r26, {i};"); // out_r
        let _ = writeln!(out, "    setp.lt.u32 %p6, %r26, %r0;");
        for j in 0..rn {
            let acc = i * rn + j;
            let lbl = format!("L_ST_SKIP_{i}_{j}");
            let _ = writeln!(out, "    add.u32 %r27, %r8, %r21;");
            let _ = writeln!(out, "    add.u32 %r27, %r27, {j};"); // out_c
            let _ = writeln!(out, "    setp.lt.u32 %p7, %r27, %r2;");
            let _ = writeln!(out, "    and.pred %p7, %p6, %p7;");
            let _ = writeln!(out, "    @!%p7 bra {lbl};");
            let _ = writeln!(out, "    mad.lo.u32 %r28, %r26, %r2, %r27;");
            let _ = writeln!(out, "    mul.wide.u32 %rd11, %r28, 4;");
            let _ = writeln!(out, "    add.u64 %rd12, %rd2, %rd11;");
            let _ = writeln!(out, "    st.global.f32 [%rd12], %fc{acc};");
            let _ = writeln!(out, "{lbl}:");
        }
    }
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");

    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit verified Tensor Core (`ldmatrix.x4` + `mma.sync`) PTX for `cand`
/// (`tile_m = 64` -> `64x64x32` 4 warps, or `tile_m = 128` -> `128x64x32` 8 warps, 2x B reuse).
/// Entry symbol: `strata_tuned_tc_gemm_tc`.
pub fn emit_tunable_tc_gemm_ptx(
    cand: &TuneCandidate,
    target: PtxTarget,
) -> Result<String, PtxError> {
    let kernel = crate::emit_runtime_ops::synthetic_gemm_kernel(
        "strata_tuned_tc_gemm",
        strata_types::DType::Bf16,
        false,
    );
    let mut out = crate::emit_header(target);
    crate::emit_mma::emit_tensor_core_gemm_entry_sized(
        &kernel,
        target,
        cand.tile_m,
        None,
        &[],
        &mut out,
    );
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit verified `t1.58 TwoBitFast` (`lop3.b32`, 0 div/rem, `mma.sync`) PTX for live tuning.
/// Entry symbol: `strata_tuned_t158_twobit`.
pub fn emit_tunable_t158_ptx(_cand: &TuneCandidate, target: PtxTarget) -> Result<String, PtxError> {
    let kernel = crate::emit_runtime_ops::synthetic_gemm_kernel(
        "strata_tuned_t158",
        strata_types::DType::Bf16,
        true,
    );
    let mut out = crate::emit_header(target);
    crate::emit_t158::emit_t158_gemm_entry(&kernel, target, None, &[], &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit verified Crown Jewel `Jagged CSR + t1.58 TwoBitFast + mma.sync` MoE PTX for live tuning.
/// Entry symbol: `strata_tuned_jagged_t158_tc`.
pub fn emit_tunable_jagged_moe_ptx(
    _cand: &TuneCandidate,
    target: PtxTarget,
) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    crate::emit_jagged_t158_mma::emit_jagged_t158_mma_entry(
        "strata_tuned_jagged_t158_tc",
        None,
        target,
        &mut out,
    );
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}
