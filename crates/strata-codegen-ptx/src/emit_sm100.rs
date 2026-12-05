//! Milestone 21 — Blackwell (`sm_100a`, PTX 8.7) 5th-Gen Tensor Core (`tcgen05`) +
//! Dedicated Tensor Memory (`TMEM`) + Block-Scaled Microscaling FP4 (`mxf4`/`nvf4`) Code Generator.

use std::fmt::Write;

use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit verified Blackwell `sm_100a` PTX 8.7 kernels:
/// 1. `strata_blackwell_tcgen05_bf16_gemm`: `tcgen05.alloc` -> `tcgen05.mma.cta_group::1.kind::f16`
///    -> `tcgen05.commit` -> `mbarrier.try_wait.parity` -> `tcgen05.ld` -> `tcgen05.wait::ld` -> `tcgen05.dealloc`.
/// 2. `strata_blackwell_tcgen05_mxf4_gemm`: Block-scaled `mxf4`/`nvf4` 5th-gen Tensor Core GEMM
///    (`tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::2X`) with TMEM scale-factor descriptors.
pub fn emit_blackwell_sm100a_ptx(target: PtxTarget) -> Result<String, PtxError> {
    if !target.supports_tcgen05_tmem() {
        return Err(PtxError::EmitError(format!(
            "Blackwell tcgen05 + TMEM + mxf4/nvf4 codegen requires `sm_100a`, found `{}`",
            target.sm_str()
        )));
    }
    let mut out = crate::emit_header(target);
    emit_blackwell_kernels(&mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

pub(crate) fn emit_blackwell_kernels(out: &mut String) {
    emit_blackwell_tcgen05_bf16_gemm(out);
    out.push('\n');
    emit_blackwell_tcgen05_mxf4_gemm(out);
}

fn emit_blackwell_tcgen05_bf16_gemm(out: &mut String) {
    let _ = writeln!(
        out,
        "// Strata M21 Blackwell sm_100a Kernel: tcgen05.alloc + tcgen05.mma.kind::f16 + TMEM -> tcgen05.ld + tcgen05.dealloc"
    );
    let _ = writeln!(out, ".visible .entry strata_blackwell_tcgen05_bf16_gemm(");
    let _ = writeln!(out, "    .param .u64 p_a_desc,");
    let _ = writeln!(out, "    .param .u64 p_b_desc,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_idesc,");
    let _ = writeln!(out, "    .param .u32 p_k_tiles");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<6>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .b32 %rb<10>;");
    let _ = writeln!(out, "    .reg .b64 %bd<4>;");
    let _ = writeln!(out, "    .reg .u64 %rd<12>;");
    let _ = writeln!(out, "    .shared .align 128 .b8 smem_a[4096];");
    let _ = writeln!(out, "    .shared .align 128 .b8 smem_b[4096];");
    let _ = writeln!(out, "    .shared .align 4 .u32 smem_tmem_addr[1];");
    let _ = writeln!(out, "    .shared .align 8 .b64 smem_mbar[1];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_a_desc];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_b_desc];");
    let _ = writeln!(out, "    mov.b64 %bd0, %rd0;");
    let _ = writeln!(out, "    mov.b64 %bd1, %rd1;");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_idesc];");
    let _ = writeln!(out, "    mov.b32 %rb4, %r0;");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_k_tiles];");
    let _ = writeln!(out, "    mov.u32 %r2, %tid.x;");

    let _ = writeln!(out, "    mov.u64 %rd3, smem_tmem_addr;");
    let _ = writeln!(out, "    mov.u64 %rd4, smem_mbar;");
    let _ = writeln!(out, "    cvta.to.shared.u64 %rd5, %rd3;");
    let _ = writeln!(out, "    cvta.to.shared.u64 %rd6, %rd4;");
    let _ = writeln!(out, "    cvt.u32.u64 %r3, %rd5;"); // smem_tmem_addr u32
    let _ = writeln!(out, "    cvt.u32.u64 %r4, %rd6;"); // smem_mbar u32

    // 1. Allocate 64 columns (32 KiB) in Blackwell 256 KiB/SM Tensor Memory (TMEM).
    let _ = writeln!(out, "    setp.eq.u32 %p0, %r2, 0;");
    let _ = writeln!(out, "    @%p0 mbarrier.init.shared::cta.b64 [%r4], 1;");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(
        out,
        "    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r3], 64;"
    );
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    ld.shared.u32 %r5, [%rd3];"); // tmem_base_addr
    let _ = writeln!(out, "    mov.b32 %rb5, %r5;");

    // 2. Issue K-loop of 5th-gen Tensor Core MMAs directly accumulating in TMEM!
    let _ = writeln!(out, "    mov.u32 %r6, 0;");
    let _ = writeln!(out, "    mov.u32 %r7, 0;"); // parity
    let _ = writeln!(out, "L_SM100_K:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r1;");
    let _ = writeln!(out, "    @%p1 bra L_SM100_EPILOGUE;");
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r6, 0;"); // enable_input_d on k > 0
    let _ = writeln!(
        out,
        "    tcgen05.mma.cta_group::1.kind::f16 [%rb5], %bd0, %bd1, %rb4, %p2;"
    );
    let _ = writeln!(
        out,
        "    tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%r4];"
    );
    let _ = writeln!(out, "L_SM100_WAIT:");
    let _ = writeln!(
        out,
        "    mbarrier.try_wait.parity.shared::cta.b64 %p3, [%r4], %r7;"
    );
    let _ = writeln!(out, "    @!%p3 bra L_SM100_WAIT;");
    let _ = writeln!(out, "    xor.b32 %r7, %r7, 1;");
    let _ = writeln!(out, "    add.u32 %r6, %r6, 1;");
    let _ = writeln!(out, "    bra L_SM100_K;");

    // 3. Load TMEM accumulator columns into registers -> store HBM -> mandatory tcgen05.dealloc!
    let _ = writeln!(out, "L_SM100_EPILOGUE:");
    let _ = writeln!(
        out,
        "    tcgen05.ld.sync.aligned.32x32b.x4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%r5];"
    );
    let _ = writeln!(out, "    tcgen05.wait::ld.sync.aligned;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r2, 16;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd7;");
    let _ = writeln!(
        out,
        "    st.global.v4.b32 [%rd8], {{%rb0, %rb1, %rb2, %rb3}};"
    );
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(
        out,
        "    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r5, 64;"
    );
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

fn emit_blackwell_tcgen05_mxf4_gemm(out: &mut String) {
    let _ = writeln!(
        out,
        "// Strata M21 Blackwell sm_100a Kernel: Block-Scaled MXFP4/NVFP4 tcgen05.mma.kind::mxf4nvf4.block_scale + TMEM"
    );
    let _ = writeln!(out, ".visible .entry strata_blackwell_tcgen05_mxf4_gemm(");
    let _ = writeln!(out, "    .param .u64 p_a_desc,");
    let _ = writeln!(out, "    .param .u64 p_b_desc,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_idesc,");
    let _ = writeln!(out, "    .param .u32 p_sfa_tmem,");
    let _ = writeln!(out, "    .param .u32 p_sfb_tmem");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<12>;");
    let _ = writeln!(out, "    .reg .b32 %rb<10>;");
    let _ = writeln!(out, "    .reg .b64 %bd<4>;");
    let _ = writeln!(out, "    .reg .u64 %rd<10>;");
    let _ = writeln!(out, "    .shared .align 4 .u32 smem_tmem[1];");
    let _ = writeln!(out, "    .shared .align 8 .b64 smem_mbar[1];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_a_desc];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_b_desc];");
    let _ = writeln!(out, "    mov.b64 %bd0, %rd0;");
    let _ = writeln!(out, "    mov.b64 %bd1, %rd1;");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_idesc];");
    let _ = writeln!(out, "    mov.b32 %rb4, %r0;");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_sfa_tmem];");
    let _ = writeln!(out, "    mov.b32 %rb5, %r1;");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_sfb_tmem];");
    let _ = writeln!(out, "    mov.b32 %rb6, %r2;");
    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mov.u64 %rd3, smem_tmem;");
    let _ = writeln!(out, "    mov.u64 %rd4, smem_mbar;");
    let _ = writeln!(out, "    cvta.to.shared.u64 %rd5, %rd3;");
    let _ = writeln!(out, "    cvta.to.shared.u64 %rd6, %rd4;");
    let _ = writeln!(out, "    cvt.u32.u64 %r4, %rd5;");
    let _ = writeln!(out, "    cvt.u32.u64 %r5, %rd6;");

    let _ = writeln!(out, "    setp.eq.u32 %p0, %r3, 0;");
    let _ = writeln!(out, "    @%p0 mbarrier.init.shared::cta.b64 [%r5], 1;");
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(
        out,
        "    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r4], 64;"
    );
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    ld.shared.u32 %r6, [%rd3];");
    let _ = writeln!(out, "    mov.b32 %rb7, %r6;");
    let _ = writeln!(out, "    setp.eq.u32 %p1, %r3, %r3;"); // true (enable_input_d)
    let _ = writeln!(
        out,
        "    tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::2X [%rb7], %bd0, %bd1, %rb4, [%rb5], [%rb6], %p1;"
    );
    let _ = writeln!(
        out,
        "    tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%r5];"
    );
    let _ = writeln!(out, "L_MXF4_WAIT:");
    let _ = writeln!(
        out,
        "    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r5], 0;"
    );
    let _ = writeln!(out, "    @!%p2 bra L_MXF4_WAIT;");
    let _ = writeln!(
        out,
        "    tcgen05.ld.sync.aligned.32x32b.x4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%r6];"
    );
    let _ = writeln!(out, "    tcgen05.wait::ld.sync.aligned;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r3, 16;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd2, %rd7;");
    let _ = writeln!(
        out,
        "    st.global.v4.b32 [%rd8], {{%rb0, %rb1, %rb2, %rb3}};"
    );
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(
        out,
        "    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 64;"
    );
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
