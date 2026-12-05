//! Milestone 21 — Hopper (`sm_90a`, PTX 8.5) Warp-Group MMA (`wgmma.mma_async`) &
//! TMA 2D Bulk Tensor Copy (`cp.async.bulk.tensor.2d` + `mbarrier`) Code Generator.

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit verified Hopper `sm_90a` PTX 8.5 kernels:
/// 1. `strata_hopper_wgmma_tma_gemm`: TMA 2D bulk tensor async loads into 128B-aligned SRAM
///    synchronized via `mbarrier.init` / `mbarrier.arrive.expect_tx` / `mbarrier.try_wait.parity`
///    feeding warp-group `wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16`.
/// 2. `strata_hopper_t158_wgmma_gemm`: Fused `TwoBitFast` `t1.58` `lop3.b32` (zero `div`/`rem`)
///    SRAM unpack feeding Hopper `wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16`.
pub fn emit_hopper_sm90a_ptx(target: PtxTarget) -> Result<String, PtxError> {
    if !target.supports_wgmma_tma() {
        return Err(PtxError::EmitError(format!(
            "Hopper wgmma + TMA codegen requires `sm_90a` or newer, found `{}`",
            target.sm_str()
        )));
    }
    let mut out = crate::emit_header(target);
    emit_hopper_kernels(&mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

pub(crate) fn emit_hopper_kernels(out: &mut String) {
    emit_hopper_wgmma_tma_gemm(out);
    out.push('\n');
    emit_hopper_t158_wgmma_gemm(out);
}

fn emit_hopper_wgmma_tma_gemm(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M21 Hopper sm_90a Kernel: TMA cp.async.bulk.tensor.2d + mbarrier + wgmma.m64n64k16.f32.bf16.bf16"
    );
    let _ = writeln!(out, ".visible .entry strata_hopper_wgmma_tma_gemm(");
    let _ = writeln!(out, "    .param .u64 p_tma_a,");
    let _ = writeln!(out, "    .param .u64 p_tma_b,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_k_tiles,");
    let _ = writeln!(out, "    .param .u32 p_stride_n");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<6>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<16>;");
    let _ = writeln!(out, "    .reg .f32 %fd<32>;");
    let _ = writeln!(out, "    .shared .align 128 .b8 smem_a[2048];"); // 64x16 bf16
    let _ = writeln!(out, "    .shared .align 128 .b8 smem_b[2048];"); // 16x64 bf16
    let _ = writeln!(out, "    .shared .align 8 .b64 smem_mbar[1];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_tma_a];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_tma_b];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_k_tiles];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_stride_n];");
    let _ = writeln!(out, "    mov.u32 %r2, %tid.x;");
    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r5, %r4, 6;"); // cta_m = ctaid.y * 64
    let _ = writeln!(out, "    shl.b32 %r6, %r3, 6;"); // cta_n = ctaid.x * 64

    // Convert shared memory symbols to CTA-relative u32 addresses for TMA & mbarrier.
    let _ = writeln!(out, "    mov.u64 %rd3, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd4, smem_b;");
    let _ = writeln!(out, "    mov.u64 %rd5, smem_mbar;");
    let _ = writeln!(out, "    cvta.to.shared.u64 %rd6, %rd3;");
    let _ = writeln!(out, "    cvta.to.shared.u64 %rd7, %rd4;");
    let _ = writeln!(out, "    cvta.to.shared.u64 %rd8, %rd5;");
    let _ = writeln!(out, "    cvt.u32.u64 %r7, %rd6;"); // smem_a_u32
    let _ = writeln!(out, "    cvt.u32.u64 %r8, %rd7;"); // smem_b_u32
    let _ = writeln!(out, "    cvt.u32.u64 %r9, %rd8;"); // mbar_u32

    // Encode Hopper 64-bit WGMMA shared-memory matrix descriptors (base >> 4 | LBO | SBO).
    let _ = writeln!(out, "    shr.u64 %rd9, %rd6, 4;");
    let _ = writeln!(out, "    and.b64 %rd9, %rd9, 0x3FFF;");
    let _ = writeln!(out, "    or.b64 %rd9, %rd9, 0x0000001000010000;"); // desc_a
    let _ = writeln!(out, "    shr.u64 %rd10, %rd7, 4;");
    let _ = writeln!(out, "    and.b64 %rd10, %rd10, 0x3FFF;");
    let _ = writeln!(out, "    or.b64 %rd10, %rd10, 0x0000001000010000;"); // desc_b

    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fd{i}, {zero_hex};");
    }

    // Initialize shared mbarrier (1 arrival count for TMA leader thread 0).
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r2, 0;");
    let _ = writeln!(out, "    @%p0 mbarrier.init.shared::cta.b64 [%r9], 1;");
    let _ = writeln!(out, "    bar.sync 0;");

    let _ = writeln!(out, "    mov.u32 %r10, 0;"); // kt = 0
    let _ = writeln!(out, "    mov.u32 %r11, 0;"); // parity = 0
    let _ = writeln!(out, "L_SM90A_KLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r10, %r0;");
    let _ = writeln!(out, "    @%p1 bra L_SM90A_STORE;");
    let _ = writeln!(out, "    shl.b32 %r12, %r10, 4;"); // k_off = kt * 16

    // Thread 0 issues 2D TMA bulk tensor loads into smem_a (2048 B) & smem_b (2048 B).
    let _ = writeln!(out, "    @!%p0 bra L_SM90A_WAIT;");
    let _ = writeln!(
        out,
        "    mbarrier.arrive.expect_tx.shared::cta.b64 %rd11, [%r9], 4096;"
    );
    let _ = writeln!(
        out,
        "    cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r7], [%rd0, {{%r12, %r5}}], [%r9];"
    );
    let _ = writeln!(
        out,
        "    cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r8], [%rd1, {{%r6, %r12}}], [%r9];"
    );

    // All 128 warpgroup threads wait on mbarrier transaction completion.
    let _ = writeln!(out, "L_SM90A_WAIT:");
    let _ = writeln!(
        out,
        "    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r9], %r11;"
    );
    let _ = writeln!(out, "    @!%p2 bra L_SM90A_WAIT;");

    // Hopper Warpgroup asynchronous MMA (m64n64k16, f32 += bf16 * bf16)!
    let _ = writeln!(out, "    wgmma.fence.sync.aligned;");
    let acc_list: Vec<String> = (0..32).map(|i| format!("%fd{i}")).collect();
    let _ = writeln!(
        out,
        "    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {{{}}}, %rd9, %rd10, 1, 1, 1, 0, 0;",
        acc_list.join(", ")
    );
    let _ = writeln!(out, "    wgmma.commit_group.sync.aligned;");
    let _ = writeln!(out, "    wgmma.wait_group.sync.aligned 0;");
    let _ = writeln!(out, "    xor.b32 %r11, %r11, 1;");
    let _ = writeln!(out, "    add.u32 %r10, %r10, 1;");
    let _ = writeln!(out, "    bra L_SM90A_KLOOP;");

    // Store warpgroup distributed accumulator tile to HBM.
    let _ = writeln!(out, "L_SM90A_STORE:");
    let _ = writeln!(out, "    mad.lo.u32 %r13, %r5, %r1, %r6;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, %r2;");
    for i in 0..32 {
        let _ = writeln!(out, "    add.u32 %r14, %r13, {};", i * 128);
        let _ = writeln!(out, "    mul.wide.u32 %rd12, %r14, 4;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd2, %rd12;");
        let _ = writeln!(out, "    st.global.f32 [%rd13], %fd{i};");
    }
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

fn emit_hopper_t158_wgmma_gemm(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M21 Hopper sm_90a Kernel: Fused t1.58 TwoBitFast (lop3.b32, 0 div/rem) -> wgmma.m64n64k16"
    );
    let _ = writeln!(out, ".visible .entry strata_hopper_t158_wgmma_gemm(");
    let _ = writeln!(out, "    .param .u64 p_a_bf16,");
    let _ = writeln!(out, "    .param .u64 p_w_twobit,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_k_tiles");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .b32 %rb<8>;");
    let _ = writeln!(out, "    .reg .u64 %rd<14>;");
    let _ = writeln!(out, "    .reg .f32 %fd<32>;");
    let _ = writeln!(out, "    .shared .align 128 .b8 smem_a[2048];");
    let _ = writeln!(out, "    .shared .align 128 .b8 smem_b[2048];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_a_bf16];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_w_twobit];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_k_tiles];");
    let _ = writeln!(out, "    mov.u32 %r1, %tid.x;");
    let _ = writeln!(out, "    mov.u64 %rd3, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd4, smem_b;");
    let _ = writeln!(out, "    cvta.to.shared.u64 %rd5, %rd3;");
    let _ = writeln!(out, "    cvta.to.shared.u64 %rd6, %rd4;");
    let _ = writeln!(out, "    shr.u64 %rd7, %rd5, 4;");
    let _ = writeln!(out, "    and.b64 %rd7, %rd7, 0x3FFF;");
    let _ = writeln!(out, "    or.b64 %rd7, %rd7, 0x0000001000010000;");
    let _ = writeln!(out, "    shr.u64 %rd8, %rd6, 4;");
    let _ = writeln!(out, "    and.b64 %rd8, %rd8, 0x3FFF;");
    let _ = writeln!(out, "    or.b64 %rd8, %rd8, 0x0000001000010000;");

    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fd{i}, {zero_hex};");
    }

    let _ = writeln!(out, "    mov.u32 %r2, 0;");
    let _ = writeln!(out, "L_HT158_K:");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r2, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_HT158_ST;");
    // Unpack 4 packed 2-bit trits -> 2 bf16x2 words using branchless lop3.b32 (zero div/rem!)
    let _ = writeln!(out, "    shl.b32 %r3, %r2, 8;");
    let _ = writeln!(out, "    add.u32 %r3, %r3, %r1;");
    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r3, 2;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd1, %rd9;");
    let _ = writeln!(out, "    ld.global.u8 %r4, [%rd10];");
    let _ = writeln!(out, "    mov.b32 %rb0, %r4;");
    let _ = writeln!(out, "    mov.b32 %rb1, 0x3F803F80;"); // bf16x2 (+1.0, +1.0)
    let _ = writeln!(out, "    mov.b32 %rb2, 0x80008000;"); // bf16x2 sign mask
    let _ = writeln!(out, "    lop3.b32 %rb3, %rb0, %rb1, %rb2, 0xE8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r1, 4;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd4, %rd11;");
    let _ = writeln!(out, "    st.shared.b32 [%rd12], %rb3;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd0, %rd11;");
    let _ = writeln!(out, "    ld.global.b32 %rb4, [%rd13];");
    let _ = writeln!(out, "    add.u64 %rd12, %rd3, %rd11;");
    let _ = writeln!(out, "    st.shared.b32 [%rd12], %rb4;");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    wgmma.fence.sync.aligned;");
    let acc_list: Vec<String> = (0..32).map(|i| format!("%fd{i}")).collect();
    let _ = writeln!(
        out,
        "    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {{{}}}, %rd7, %rd8, 1, 1, 1, 0, 0;",
        acc_list.join(", ")
    );
    let _ = writeln!(out, "    wgmma.commit_group.sync.aligned;");
    let _ = writeln!(out, "    wgmma.wait_group.sync.aligned 0;");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r2, %r2, 1;");
    let _ = writeln!(out, "    bra L_HT158_K;");

    let _ = writeln!(out, "L_HT158_ST:");
    for i in 0..32 {
        let _ = writeln!(out, "    add.u32 %r5, %r1, {};", i * 128);
        let _ = writeln!(out, "    mul.wide.u32 %rd9, %r5, 4;");
        let _ = writeln!(out, "    add.u64 %rd10, %rd2, %rd9;");
        let _ = writeln!(out, "    st.global.f32 [%rd10], %fd{i};");
    }
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
