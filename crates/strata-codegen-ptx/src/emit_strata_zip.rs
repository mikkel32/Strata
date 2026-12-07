//! Milestone 47 — In-Register Lossless GPU Entropy Codec (`strata-zip`)
//!
//! SRAM-Buffered Warp-Coalesced 2-Symbol-Batched 32-Bit (2× ILP) rANS (`M = 256`, `1 KiB` SRAM LUT,
//! `1 KiB`/warp coalesced `v4.u32` SRAM staging window -> `9 KiB` SRAM/CTA, 100% occupancy!):
//! - Each warp bursts its 16B-aligned `rans_words` into a `1 KiB` (`512` `u16` words) SRAM window
//!   via 2 coalesced `ld.global.v4.u32` loads (predicated on exact `chunk_bytes` -> ZERO over-read!),
//!   turning every rANS refill from a 300-cycle HBM stall into a 23-cycle `ld.shared.u16` hit!
//! - 64 independent 32-bit rANS streams per warp (`st0` for elems 0,2; `st1` for elems 1,3) issuing
//!   back-to-back 32-bit-addressed `ld.shared.u32` LUT lookups (2× ILP!) and 2-inst `prmt.b32` BF16.

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M47 `strata-zip` rANS GPU kernels.
pub fn emit_strata_zip_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_strata_zip_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M47/M58 `strata-zip` (`v1` + `v2`) rANS GPU kernels into the vision/runtime module.
pub(crate) fn emit_strata_zip_kernels(target: PtxTarget, out: &mut String) {
    emit_zip_rans_decode_u16(target, out);
    out.push('\n');
    emit_zip_rans_gemv_u16(target, out);
    out.push('\n');
    emit_zip_rans_decode_bytes(target, out);
}

/// Cooperative 256-thread CTA loader for the 256-entry 8-bit rANS LUT (`1 KiB` -> `smem_lut`).
fn emit_load_rans_lut_1k(
    tid: &str,
    lut_ptr: &str,
    smem_base_u32: &str,
    r_val: &str,
    r_off: &str,
    rd_g: &str,
    out: &mut String,
) {
    let _ = writeln!(out, "    shl.b32 {r_off}, {tid}, 2;");
    let _ = writeln!(out, "    cvt.u64.u32 {rd_g}, {r_off};");
    let _ = writeln!(out, "    add.u64 {rd_g}, {lut_ptr}, {rd_g};");
    let _ = writeln!(out, "    ld.global.u32 {r_val}, [{rd_g}];");
    let _ = writeln!(out, "    add.u32 {r_off}, {smem_base_u32}, {r_off};");
    let _ = writeln!(out, "    st.shared.u32 [{r_off}], {r_val};");
    let _ = writeln!(out, "    bar.sync 0;");
}

/// Burst-load up to `1024` bytes (`2 × 512B` coalesced `ld.global.v4.u32`) from `g_wptr` into this
/// warp's `1 KiB` SRAM staging buffer `smem_w_base`, predicated strictly on `g_wptr + lane*16 < g_wend`
/// so ZERO out-of-chunk bytes are wasted over HBM!
#[allow(clippy::too_many_arguments)]
fn emit_stage_warp_words_1k(
    lane_x16: &str,
    smem_w_base: &str,
    g_wptr: &str,
    g_wend: &str,
    rd_addr: &str,
    r_saddr: &str,
    v: [&str; 4],
    p_in: &str,
    out: &mut String,
) {
    let [v0, v1, v2, v3] = v;
    // Pass 0: bytes [0..512)
    let _ = writeln!(out, "    cvt.u64.u32 {rd_addr}, {lane_x16};");
    let _ = writeln!(out, "    add.u64 {rd_addr}, {g_wptr}, {rd_addr};");
    let _ = writeln!(out, "    setp.lt.u64 {p_in}, {rd_addr}, {g_wend};");
    let _ = writeln!(out, "    add.u32 {r_saddr}, {smem_w_base}, {lane_x16};");
    let _ = writeln!(out, "    mov.u32 {v0}, 0;");
    let _ = writeln!(out, "    mov.u32 {v1}, 0;");
    let _ = writeln!(out, "    mov.u32 {v2}, 0;");
    let _ = writeln!(out, "    mov.u32 {v3}, 0;");
    let _ = writeln!(
        out,
        "    @{p_in} ld.global.v4.u32 {{{v0}, {v1}, {v2}, {v3}}}, [{rd_addr}];"
    );
    let _ = writeln!(
        out,
        "    @{p_in} st.shared.v4.u32 [{r_saddr}], {{{v0}, {v1}, {v2}, {v3}}};"
    );
    // Pass 1: bytes [512..1024)
    let _ = writeln!(out, "    add.u64 {rd_addr}, {rd_addr}, 512;");
    let _ = writeln!(out, "    setp.lt.u64 {p_in}, {rd_addr}, {g_wend};");
    let _ = writeln!(
        out,
        "    @{p_in} ld.global.v4.u32 {{{v0}, {v1}, {v2}, {v3}}}, [{rd_addr}];"
    );
    let _ = writeln!(
        out,
        "    @{p_in} st.shared.v4.u32 [{r_saddr}+512], {{{v0}, {v1}, {v2}, {v3}}};"
    );
    let _ = writeln!(out, "    bar.warp.sync 0xffffffff;");
}

struct Dual32StepRegs<'a> {
    st0: &'a str,
    st1: &'a str,
    e0_out: &'a str,
    e1_out: &'a str,
    sbase_u32: &'a str,
    tmps: [&'a str; 4],
}

/// Emit ONE 2×-ILP paired 32-bit rANS symbol step (`st0 -> e0_out`, `st1 -> e1_out`) with
/// back-to-back 32-bit `ld.shared.u32` LUT lookups and 100% full-rate INT32 (zero XU `bfe`!).
/// LUT layout: `(freq << 23) | (delta << 8) | sym`.
fn emit_dual_rans32_step(r: Dual32StepRegs<'_>, out: &mut String) {
    let Dual32StepRegs {
        st0,
        st1,
        e0_out,
        e1_out,
        sbase_u32,
        tmps: [r_a0, r_a1, r_f0, r_d0],
    } = r;
    let _ = writeln!(out, "    and.b32 {r_a0}, {st0}, 255;");
    let _ = writeln!(out, "    and.b32 {r_a1}, {st1}, 255;");
    let _ = writeln!(out, "    mad.lo.u32 {r_a0}, {r_a0}, 4, {sbase_u32};");
    let _ = writeln!(out, "    mad.lo.u32 {r_a1}, {r_a1}, 4, {sbase_u32};");
    let _ = writeln!(out, "    ld.shared.u32 {e0_out}, [{r_a0}];");
    let _ = writeln!(out, "    ld.shared.u32 {e1_out}, [{r_a1}];");

    let _ = writeln!(out, "    shr.u32 {st0}, {st0}, 8;");
    let _ = writeln!(out, "    shr.u32 {r_f0}, {e0_out}, 23;");
    let _ = writeln!(out, "    shr.u32 {r_d0}, {e0_out}, 8;");
    let _ = writeln!(out, "    and.b32 {r_d0}, {r_d0}, 255;");
    let _ = writeln!(out, "    mad.lo.u32 {st0}, {st0}, {r_f0}, {r_d0};");

    let _ = writeln!(out, "    shr.u32 {st1}, {st1}, 8;");
    let _ = writeln!(out, "    shr.u32 {r_f0}, {e1_out}, 23;");
    let _ = writeln!(out, "    shr.u32 {r_d0}, {e1_out}, 8;");
    let _ = writeln!(out, "    and.b32 {r_d0}, {r_d0}, 255;");
    let _ = writeln!(out, "    mad.lo.u32 {st1}, {st1}, {r_f0}, {r_d0};");
}

/// Emit ONE branchless SRAM-backed warp-coalesced `u16` refill check (`if st < 65536`)!
/// Reads directly from this warp's `1 KiB` SRAM window (`ld.shared.u16`) with ZERO HBM latency!
#[allow(clippy::too_many_arguments)]
fn emit_rans32_refill_sram_u16(
    st: &str,
    s_wpos: &str,
    smem_w_base: &str,
    lane_mask_lt: &str,
    r_msk: &str,
    r_rk: &str,
    r_w: &str,
    p_ref: &str,
    out: &mut String,
) {
    let _ = writeln!(out, "    setp.lt.u32 {p_ref}, {st}, 65536;");
    let _ = writeln!(
        out,
        "    vote.sync.ballot.b32 {r_msk}, {p_ref}, 0xffffffff;"
    );
    let _ = writeln!(out, "    and.b32 {r_rk}, {r_msk}, {lane_mask_lt};");
    let _ = writeln!(out, "    popc.b32 {r_rk}, {r_rk};");
    let _ = writeln!(out, "    popc.b32 {r_msk}, {r_msk};");
    let _ = writeln!(out, "    add.u32 {r_rk}, {s_wpos}, {r_rk};");
    let _ = writeln!(out, "    shl.b32 {r_rk}, {r_rk}, 1;");
    let _ = writeln!(out, "    add.u32 {r_rk}, {smem_w_base}, {r_rk};");
    let _ = writeln!(out, "    mov.u32 {r_w}, 0;");
    let _ = writeln!(out, "    @{p_ref} ld.shared.u16 {r_w}, [{r_rk}];");
    let _ = writeln!(out, "    @{p_ref} shl.b32 {st}, {st}, 16;");
    let _ = writeln!(out, "    @{p_ref} or.b32 {st}, {st}, {r_w};");
    let _ = writeln!(out, "    add.u32 {s_wpos}, {s_wpos}, {r_msk};");
}

/// Lossless SRAM-buffered warp-coalesced 2-symbol-batched 32-bit rANS decode -> exact `u16`.
fn emit_zip_rans_decode_u16(target: PtxTarget, out: &mut String) {
    let _ = writeln!(
        out,
        "// Strata M47 SRAM-Buffered 2-Symbol-Batched 32-Bit (2x ILP) rANS Decode u16 (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_zip_rans_decode_u16(");
    let _ = writeln!(out, "    .param .u64 p_lut,");
    let _ = writeln!(out, "    .param .u64 p_init_states,");
    let _ = writeln!(out, "    .param .u64 p_word_offsets,");
    let _ = writeln!(out, "    .param .u64 p_rans_words,");
    let _ = writeln!(out, "    .param .u64 p_low_bytes,");
    let _ = writeln!(out, "    .param .u64 p_out_u16,");
    let _ = writeln!(out, "    .param .u32 p_num_chunks,");
    let _ = writeln!(out, "    .param .u32 p_chunk_elems");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<34>;");
    let _ = writeln!(out, "    .reg .u64 %rd<14>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_lut[1024];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_w[8192];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_lut];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_init_states];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_word_offsets];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_rans_words];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_low_bytes];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_out_u16];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_num_chunks];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_chunk_elems];");

    let _ = writeln!(out, "    mov.u32 %r2, %tid.x;");
    let _ = writeln!(out, "    mov.u32 %r30, smem_lut;");
    emit_load_rans_lut_1k("%r2", "%rd0", "%r30", "%r3", "%r4", "%rd6", out);

    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;");
    let _ = writeln!(out, "    shr.u32 %r4, %r2, 5;"); // warp 0..7
    let _ = writeln!(out, "    and.b32 %r5, %r2, 31;"); // lane 0..31
    let _ = writeln!(out, "    shl.b32 %r7, %r3, 3;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, %r4;"); // chunk_id
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r7, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_ZDEC_EXIT;");

    let _ = writeln!(out, "    mov.u32 %r6, 1;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, %r5;");
    let _ = writeln!(out, "    sub.u32 %r6, %r6, 1;"); // lane_mask_lt
    let _ = writeln!(out, "    shr.u32 %r8, %r1, 7;"); // groups = chunk_elems / 128
    let _ = writeln!(out, "    mov.u32 %r31, smem_w;");
    let _ = writeln!(out, "    shl.b32 %r32, %r4, 10;"); // warp * 1024
    let _ = writeln!(out, "    add.u32 %r31, %r31, %r32;"); // smem_w_base for this warp
    let _ = writeln!(out, "    shl.b32 %r32, %r5, 4;"); // lane * 16

    // Load st0, st1, word_start, word_end
    let _ = writeln!(out, "    shl.b32 %r9, %r7, 6;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, %r5;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd1, %rd6;");
    let _ = writeln!(out, "    ld.global.u32 %r10, [%rd6];"); // st0
    let _ = writeln!(out, "    ld.global.u32 %r11, [%rd6+128];"); // st1
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd2, %rd6;");
    let _ = writeln!(out, "    ld.global.u32 %r12, [%rd6];"); // w_start
    let _ = writeln!(out, "    ld.global.u32 %r13, [%rd6+4];"); // w_end
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r12, 2;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd7;"); // g_wptr
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r13, 2;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd3, %rd12;"); // g_wend

    // Initial 1 KiB burst stage into SRAM
    emit_stage_warp_words_1k(
        "%r32",
        "%r31",
        "%rd7",
        "%rd12",
        "%rd11",
        "%r21",
        ["%r22", "%r23", "%r24", "%r25"],
        "%p1",
        out,
    );
    let _ = writeln!(out, "    mov.u32 %r33, 0;"); // s_wpos = 0

    let _ = writeln!(out, "    mul.lo.u32 %r13, %r7, %r1;");
    let _ = writeln!(out, "    shl.b32 %r14, %r5, 2;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, %r14;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd8, %r13;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd4, %rd8;"); // low_ptr
    let _ = writeln!(out, "    shl.b64 %rd10, %rd8, 1;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd5, %rd10;"); // out_ptr
    let _ = writeln!(out, "    mov.u32 %r15, 0;");

    let _ = writeln!(out, "L_ZDEC_LOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r15, %r8;");
    let _ = writeln!(out, "    @!%p0 bra L_ZDEC_EXIT;");
    // Uniform warp staging refill whenever < 64 u16 words remain in the 512-word SRAM window
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r33, 448;");
    let _ = writeln!(out, "    @!%p1 bra L_ZDEC_NOSTAGE;");
    let _ = writeln!(out, "    and.b32 %r21, %r33, 4294967288;"); // adv = s_wpos & !7
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r21, 2;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd11;");
    let _ = writeln!(out, "    and.b32 %r33, %r33, 7;");
    emit_stage_warp_words_1k(
        "%r32",
        "%r31",
        "%rd7",
        "%rd12",
        "%rd11",
        "%r21",
        ["%r22", "%r23", "%r24", "%r25"],
        "%p1",
        out,
    );
    let _ = writeln!(out, "L_ZDEC_NOSTAGE:");

    let _ = writeln!(out, "    ld.global.u32 %r16, [%rd9];");
    let step_tmps = ["%r21", "%r22", "%r23", "%r24"];
    emit_dual_rans32_step(
        Dual32StepRegs {
            st0: "%r10",
            st1: "%r11",
            e0_out: "%r17",
            e1_out: "%r18",
            sbase_u32: "%r30",
            tmps: step_tmps,
        },
        out,
    );
    emit_dual_rans32_step(
        Dual32StepRegs {
            st0: "%r10",
            st1: "%r11",
            e0_out: "%r19",
            e1_out: "%r20",
            sbase_u32: "%r30",
            tmps: step_tmps,
        },
        out,
    );
    emit_rans32_refill_sram_u16(
        "%r10", "%r33", "%r31", "%r6", "%r21", "%r22", "%r23", "%p1", out,
    );
    emit_rans32_refill_sram_u16(
        "%r11", "%r33", "%r31", "%r6", "%r21", "%r22", "%r23", "%p2", out,
    );

    let _ = writeln!(out, "    prmt.b32 %r21, %r17, %r18, 0x4000;");
    let _ = writeln!(out, "    prmt.b32 %r25, %r16, %r21, 0x7150;");
    let _ = writeln!(out, "    prmt.b32 %r22, %r19, %r20, 0x4000;");
    let _ = writeln!(out, "    prmt.b32 %r26, %r16, %r22, 0x7352;");

    let _ = writeln!(out, "    st.global.v2.u32 [%rd10], {{%r25, %r26}};");
    let _ = writeln!(out, "    add.u64 %rd9, %rd9, 128;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, 256;");
    let _ = writeln!(out, "    add.u32 %r15, %r15, 1;");
    let _ = writeln!(out, "    bra L_ZDEC_LOOP;");

    let _ = writeln!(out, "L_ZDEC_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Fused In-Register SRAM-Buffered 2-Symbol-Batched 32-Bit (2× ILP) rANS Decompress + GEMV.
fn emit_zip_rans_gemv_u16(target: PtxTarget, out: &mut String) {
    let zero = ptx_f32_hex(0.0);
    let _ = writeln!(
        out,
        "// Strata M47 SRAM-Buffered 2-Symbol-Batched 32-Bit (2x ILP) Fused rANS GEMV (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_zip_rans_gemv_u16(");
    let _ = writeln!(out, "    .param .u64 p_lut,");
    let _ = writeln!(out, "    .param .u64 p_init_states,");
    let _ = writeln!(out, "    .param .u64 p_word_offsets,");
    let _ = writeln!(out, "    .param .u64 p_rans_words,");
    let _ = writeln!(out, "    .param .u64 p_low_bytes,");
    let _ = writeln!(out, "    .param .u64 p_x_f32,");
    let _ = writeln!(out, "    .param .u64 p_y_f32,");
    let _ = writeln!(out, "    .param .u32 p_n,");
    let _ = writeln!(out, "    .param .u32 p_k,");
    let _ = writeln!(out, "    .param .u32 p_is_bf16");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<35>;");
    let _ = writeln!(out, "    .reg .u64 %rd<14>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_lut[1024];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_w[8192];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_lut];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_init_states];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_word_offsets];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_rans_words];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_low_bytes];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_x_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_y_f32];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_k];");
    let _ = writeln!(out, "    ld.param.u32 %r27, [p_is_bf16];");
    let _ = writeln!(out, "    setp.ne.u32 %p3, %r27, 0;");

    let _ = writeln!(out, "    mov.u32 %r2, %tid.x;");
    let _ = writeln!(out, "    mov.u32 %r30, smem_lut;");
    let _ = writeln!(out, "    mov.u32 %r31, 0;"); // constant zero for prmt.b32
    emit_load_rans_lut_1k("%r2", "%rd0", "%r30", "%r3", "%r4", "%rd7", out);

    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;");
    let _ = writeln!(out, "    shr.u32 %r4, %r2, 5;");
    let _ = writeln!(out, "    and.b32 %r5, %r2, 31;");
    let _ = writeln!(out, "    shl.b32 %r7, %r3, 3;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, %r4;"); // row n
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r7, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_ZGEMV_EXIT;");

    let _ = writeln!(out, "    mov.u32 %r6, 1;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, %r5;");
    let _ = writeln!(out, "    sub.u32 %r6, %r6, 1;");
    let _ = writeln!(out, "    shr.u32 %r8, %r1, 7;");
    let _ = writeln!(out, "    mov.u32 %r32, smem_w;");
    let _ = writeln!(out, "    shl.b32 %r33, %r4, 10;");
    let _ = writeln!(out, "    add.u32 %r32, %r32, %r33;"); // smem_w_base
    let _ = writeln!(out, "    shl.b32 %r33, %r5, 4;"); // lane * 16
    let _ = writeln!(out, "    shl.b32 %r28, %r5, 2;"); // lane * 4

    // Load st0, st1, w_start, w_end
    let _ = writeln!(out, "    shl.b32 %r9, %r7, 6;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, %r5;");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd1, %rd7;");
    let _ = writeln!(out, "    ld.global.u32 %r10, [%rd7];"); // st0
    let _ = writeln!(out, "    ld.global.u32 %r11, [%rd7+128];"); // st1
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd2, %rd7;");
    let _ = writeln!(out, "    ld.global.u32 %r12, [%rd7];");
    let _ = writeln!(out, "    ld.global.u32 %r13, [%rd7+4];");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r12, 2;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd3, %rd8;"); // g_wptr
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r13, 2;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd3, %rd12;"); // g_wend

    // Initial 1 KiB burst stage into SRAM
    emit_stage_warp_words_1k(
        "%r33",
        "%r32",
        "%rd8",
        "%rd12",
        "%rd11",
        "%r21",
        ["%r22", "%r23", "%r24", "%r25"],
        "%p1",
        out,
    );
    let _ = writeln!(out, "    mov.u32 %r34, 0;"); // s_wpos = 0

    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r7, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd10, %r28;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd9, %rd10;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd4, %rd9;"); // low_ptr
    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r28, 4;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd5, %rd10;"); // x_ptr
    let _ = writeln!(out, "    mov.u32 %r15, 0;");
    let _ = writeln!(out, "    mov.f32 %f0, {zero};");
    let _ = writeln!(out, "    mov.f32 %f1, {zero};");
    let _ = writeln!(out, "    @!%p3 bra L_ZGEMV_F16_LOOP;");

    let step_tmps = ["%r21", "%r22", "%r23", "%r24"];

    // Specialized branchless BF16 inner loop: 2x-unrolled (256 elems/iter, ld.global.v2.u32 low_bytes)!
    let _ = writeln!(out, "L_ZGEMV_BF16_LOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r15, %r8;");
    let _ = writeln!(out, "    @!%p0 bra L_ZGEMV_RED;");
    // Check staging once per 256-elem (8-elem/lane) iteration: max 128 u16 words consumed -> guard at 384!
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r34, 384;");
    let _ = writeln!(out, "    @!%p1 bra L_ZGEMV_B_NS;");
    let _ = writeln!(out, "    and.b32 %r21, %r34, 4294967288;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r21, 2;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd8, %rd11;");
    let _ = writeln!(out, "    and.b32 %r34, %r34, 7;");
    emit_stage_warp_words_1k(
        "%r33",
        "%r32",
        "%rd8",
        "%rd12",
        "%rd11",
        "%r21",
        ["%r22", "%r23", "%r24", "%r25"],
        "%p1",
        out,
    );
    let _ = writeln!(out, "L_ZGEMV_B_NS:");

    // Half 0 (elems 0..3 of this lane)
    let _ = writeln!(out, "    ld.global.u32 %r16, [%rd9];");
    let _ = writeln!(out, "    ld.global.v4.f32 {{%f2, %f3, %f4, %f5}}, [%rd10];");
    emit_dual_rans32_step(
        Dual32StepRegs {
            st0: "%r10",
            st1: "%r11",
            e0_out: "%r17",
            e1_out: "%r18",
            sbase_u32: "%r30",
            tmps: step_tmps,
        },
        out,
    );
    let _ = writeln!(out, "    shl.b32 %r17, %r17, 24;");
    let _ = writeln!(out, "    and.b32 %r21, %r16, 255;");
    let _ = writeln!(out, "    shl.b32 %r21, %r21, 16;");
    let _ = writeln!(out, "    or.b32 %r17, %r17, %r21;");
    let _ = writeln!(out, "    mov.b32 %f6, %r17;");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f6, %f2, %f0;");
    let _ = writeln!(out, "    shl.b32 %r18, %r18, 24;");
    let _ = writeln!(out, "    and.b32 %r22, %r16, 65280;");
    let _ = writeln!(out, "    shl.b32 %r22, %r22, 8;");
    let _ = writeln!(out, "    or.b32 %r18, %r18, %r22;");
    let _ = writeln!(out, "    mov.b32 %f7, %r18;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f7, %f3, %f1;");

    emit_dual_rans32_step(
        Dual32StepRegs {
            st0: "%r10",
            st1: "%r11",
            e0_out: "%r19",
            e1_out: "%r20",
            sbase_u32: "%r30",
            tmps: step_tmps,
        },
        out,
    );
    emit_rans32_refill_sram_u16(
        "%r10", "%r34", "%r32", "%r6", "%r21", "%r22", "%r23", "%p1", out,
    );
    emit_rans32_refill_sram_u16(
        "%r11", "%r34", "%r32", "%r6", "%r21", "%r22", "%r23", "%p2", out,
    );
    let _ = writeln!(out, "    shl.b32 %r19, %r19, 24;");
    let _ = writeln!(out, "    and.b32 %r21, %r16, 16711680;");
    let _ = writeln!(out, "    or.b32 %r19, %r19, %r21;");
    let _ = writeln!(out, "    mov.b32 %f6, %r19;");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f6, %f4, %f0;");
    let _ = writeln!(out, "    shl.b32 %r20, %r20, 24;");
    let _ = writeln!(out, "    shr.u32 %r22, %r16, 8;");
    let _ = writeln!(out, "    and.b32 %r22, %r22, 16711680;");
    let _ = writeln!(out, "    or.b32 %r20, %r20, %r22;");
    let _ = writeln!(out, "    mov.b32 %f7, %r20;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f7, %f5, %f1;");

    let _ = writeln!(out, "    add.u32 %r15, %r15, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r15, %r8;");
    let _ = writeln!(out, "    @!%p0 bra L_ZGEMV_RED;");

    // Half 1 (next 128-elem group, zero staging branch!)
    let _ = writeln!(out, "    ld.global.u32 %r16, [%rd9+128];");
    let _ = writeln!(
        out,
        "    ld.global.v4.f32 {{%f2, %f3, %f4, %f5}}, [%rd10+512];"
    );
    emit_dual_rans32_step(
        Dual32StepRegs {
            st0: "%r10",
            st1: "%r11",
            e0_out: "%r17",
            e1_out: "%r18",
            sbase_u32: "%r30",
            tmps: step_tmps,
        },
        out,
    );
    let _ = writeln!(out, "    shl.b32 %r17, %r17, 24;");
    let _ = writeln!(out, "    and.b32 %r21, %r16, 255;");
    let _ = writeln!(out, "    shl.b32 %r21, %r21, 16;");
    let _ = writeln!(out, "    or.b32 %r17, %r17, %r21;");
    let _ = writeln!(out, "    mov.b32 %f6, %r17;");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f6, %f2, %f0;");
    let _ = writeln!(out, "    shl.b32 %r18, %r18, 24;");
    let _ = writeln!(out, "    and.b32 %r22, %r16, 65280;");
    let _ = writeln!(out, "    shl.b32 %r22, %r22, 8;");
    let _ = writeln!(out, "    or.b32 %r18, %r18, %r22;");
    let _ = writeln!(out, "    mov.b32 %f7, %r18;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f7, %f3, %f1;");

    emit_dual_rans32_step(
        Dual32StepRegs {
            st0: "%r10",
            st1: "%r11",
            e0_out: "%r19",
            e1_out: "%r20",
            sbase_u32: "%r30",
            tmps: step_tmps,
        },
        out,
    );
    emit_rans32_refill_sram_u16(
        "%r10", "%r34", "%r32", "%r6", "%r21", "%r22", "%r23", "%p1", out,
    );
    emit_rans32_refill_sram_u16(
        "%r11", "%r34", "%r32", "%r6", "%r21", "%r22", "%r23", "%p2", out,
    );
    let _ = writeln!(out, "    shl.b32 %r19, %r19, 24;");
    let _ = writeln!(out, "    and.b32 %r21, %r16, 16711680;");
    let _ = writeln!(out, "    or.b32 %r19, %r19, %r21;");
    let _ = writeln!(out, "    mov.b32 %f6, %r19;");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f6, %f4, %f0;");
    let _ = writeln!(out, "    shl.b32 %r20, %r20, 24;");
    let _ = writeln!(out, "    shr.u32 %r22, %r16, 8;");
    let _ = writeln!(out, "    and.b32 %r22, %r22, 16711680;");
    let _ = writeln!(out, "    or.b32 %r20, %r20, %r22;");
    let _ = writeln!(out, "    mov.b32 %f7, %r20;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f7, %f5, %f1;");

    let _ = writeln!(out, "    add.u64 %rd9, %rd9, 256;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, 1024;");
    let _ = writeln!(out, "    add.u32 %r15, %r15, 1;");
    let _ = writeln!(out, "    bra L_ZGEMV_BF16_LOOP;");

    // Specialized IEEE FP16 inner loop
    let _ = writeln!(out, "L_ZGEMV_F16_LOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r15, %r8;");
    let _ = writeln!(out, "    @!%p0 bra L_ZGEMV_RED;");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r34, 448;");
    let _ = writeln!(out, "    @!%p1 bra L_ZGEMV_F_NS;");
    let _ = writeln!(out, "    and.b32 %r21, %r34, 4294967288;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r21, 2;");
    let _ = writeln!(out, "    add.u64 %rd8, %rd8, %rd11;");
    let _ = writeln!(out, "    and.b32 %r34, %r34, 7;");
    emit_stage_warp_words_1k(
        "%r33",
        "%r32",
        "%rd8",
        "%rd12",
        "%rd11",
        "%r21",
        ["%r22", "%r23", "%r24", "%r25"],
        "%p1",
        out,
    );
    let _ = writeln!(out, "L_ZGEMV_F_NS:");

    let _ = writeln!(out, "    ld.global.u32 %r16, [%rd9];");
    let _ = writeln!(out, "    ld.global.v4.f32 {{%f2, %f3, %f4, %f5}}, [%rd10];");

    emit_dual_rans32_step(
        Dual32StepRegs {
            st0: "%r10",
            st1: "%r11",
            e0_out: "%r17",
            e1_out: "%r18",
            sbase_u32: "%r30",
            tmps: step_tmps,
        },
        out,
    );
    emit_dual_rans32_step(
        Dual32StepRegs {
            st0: "%r10",
            st1: "%r11",
            e0_out: "%r19",
            e1_out: "%r20",
            sbase_u32: "%r30",
            tmps: step_tmps,
        },
        out,
    );
    emit_rans32_refill_sram_u16(
        "%r10", "%r34", "%r32", "%r6", "%r21", "%r22", "%r23", "%p1", out,
    );
    emit_rans32_refill_sram_u16(
        "%r11", "%r34", "%r32", "%r6", "%r21", "%r22", "%r23", "%p2", out,
    );

    let _ = writeln!(out, "    prmt.b32 %r21, %r17, %r18, 0x4000;");
    let _ = writeln!(out, "    prmt.b32 %r25, %r16, %r21, 0x7150;");
    let _ = writeln!(out, "    mov.b32 {{%rh0, %rh1}}, %r25;");
    let _ = writeln!(out, "    cvt.f32.f16 %f6, %rh0;");
    let _ = writeln!(out, "    cvt.f32.f16 %f7, %rh1;");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f6, %f2, %f0;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f7, %f3, %f1;");

    let _ = writeln!(out, "    prmt.b32 %r22, %r19, %r20, 0x4000;");
    let _ = writeln!(out, "    prmt.b32 %r26, %r16, %r22, 0x7352;");
    let _ = writeln!(out, "    mov.b32 {{%rh2, %rh3}}, %r26;");
    let _ = writeln!(out, "    cvt.f32.f16 %f6, %rh2;");
    let _ = writeln!(out, "    cvt.f32.f16 %f7, %rh3;");
    let _ = writeln!(out, "    fma.rn.f32 %f0, %f6, %f4, %f0;");
    let _ = writeln!(out, "    fma.rn.f32 %f1, %f7, %f5, %f1;");

    let _ = writeln!(out, "    add.u64 %rd9, %rd9, 128;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, 512;");
    let _ = writeln!(out, "    add.u32 %r15, %r15, 1;");
    let _ = writeln!(out, "    bra L_ZGEMV_F16_LOOP;");

    // Warp reduction -> y[row]
    let _ = writeln!(out, "L_ZGEMV_RED:");
    let _ = writeln!(out, "    add.f32 %f0, %f0, %f1;");
    for mask in [16_u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f8, %f0, {mask}, 31, 0xffffffff;"
        );
        let _ = writeln!(out, "    add.f32 %f0, %f0, %f8;");
    }
    let _ = writeln!(out, "    setp.eq.u32 %p4, %r5, 0;");
    let _ = writeln!(out, "    @!%p4 bra L_ZGEMV_EXIT;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd6, %rd11;");
    let _ = writeln!(out, "    st.global.f32 [%rd11], %f0;");

    let _ = writeln!(out, "L_ZGEMV_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Milestone 58 (`strata-zip v2`): Universal Arbitrary-Byte-Stream GPU-Parallel Lossless rANS
/// Decoder (`FP8 E4M3FN`, `W4/W5` packed blocks/scales, cold paged KV cache blocks, `0.00e0` exact!).
///
/// Each warp decodes one independent `chunk_bytes` chunk (`chunk_bytes % 128 == 0`) using 64
/// independent 32-bit rANS streams (`2x ILP`) with `1 KiB` SRAM LUT + `1 KiB`/warp `v4.u32` SRAM
/// staging window, writing coalesced `u32` (4 decoded bytes per lane = 128B/warp/iter) directly
/// into `out_bytes`!
fn emit_zip_rans_decode_bytes(target: PtxTarget, out: &mut String) {
    let _ = writeln!(
        out,
        "// Strata M58 (strata-zip v2) SRAM-Buffered 2x-ILP rANS Byte-Stream Decoder (target={})",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_zip_rans_decode_bytes(");
    let _ = writeln!(out, "    .param .u64 p_lut,");
    let _ = writeln!(out, "    .param .u64 p_init_states,");
    let _ = writeln!(out, "    .param .u64 p_word_offsets,");
    let _ = writeln!(out, "    .param .u64 p_rans_words,");
    let _ = writeln!(out, "    .param .u64 p_out_bytes,");
    let _ = writeln!(out, "    .param .u32 p_num_chunks,");
    let _ = writeln!(out, "    .param .u32 p_chunk_bytes");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<34>;");
    let _ = writeln!(out, "    .reg .u64 %rd<13>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_lut[1024];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_w[8192];");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_lut];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_init_states];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_word_offsets];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_rans_words];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_out_bytes];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_num_chunks];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_chunk_bytes];");

    let _ = writeln!(out, "    mov.u32 %r2, %tid.x;");
    let _ = writeln!(out, "    mov.u32 %r30, smem_lut;");
    emit_load_rans_lut_1k("%r2", "%rd0", "%r30", "%r3", "%r4", "%rd6", out);

    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;");
    let _ = writeln!(out, "    shr.u32 %r4, %r2, 5;");
    let _ = writeln!(out, "    and.b32 %r5, %r2, 31;");
    let _ = writeln!(out, "    shl.b32 %r7, %r3, 3;");
    let _ = writeln!(out, "    add.u32 %r7, %r7, %r4;");
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r7, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_ZBY_EXIT;");

    let _ = writeln!(out, "    mov.u32 %r6, 1;");
    let _ = writeln!(out, "    shl.b32 %r6, %r6, %r5;");
    let _ = writeln!(out, "    sub.u32 %r6, %r6, 1;");
    let _ = writeln!(out, "    shr.u32 %r8, %r1, 7;");
    let _ = writeln!(out, "    mov.u32 %r31, smem_w;");
    let _ = writeln!(out, "    shl.b32 %r32, %r4, 10;");
    let _ = writeln!(out, "    add.u32 %r31, %r31, %r32;");
    let _ = writeln!(out, "    shl.b32 %r32, %r5, 4;");

    let _ = writeln!(out, "    shl.b32 %r9, %r7, 6;");
    let _ = writeln!(out, "    add.u32 %r9, %r9, %r5;");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r9, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd1, %rd6;");
    let _ = writeln!(out, "    ld.global.u32 %r10, [%rd6];");
    let _ = writeln!(out, "    ld.global.u32 %r11, [%rd6+128];");
    let _ = writeln!(out, "    mul.wide.u32 %rd6, %r7, 4;");
    let _ = writeln!(out, "    add.u64 %rd6, %rd2, %rd6;");
    let _ = writeln!(out, "    ld.global.u32 %r12, [%rd6];");
    let _ = writeln!(out, "    ld.global.u32 %r13, [%rd6+4];");
    let _ = writeln!(out, "    mul.wide.u32 %rd7, %r12, 2;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd3, %rd7;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r13, 2;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd3, %rd12;");

    emit_stage_warp_words_1k(
        "%r32",
        "%r31",
        "%rd7",
        "%rd12",
        "%rd11",
        "%r21",
        ["%r22", "%r23", "%r24", "%r25"],
        "%p1",
        out,
    );
    let _ = writeln!(out, "    mov.u32 %r33, 0;");

    let _ = writeln!(out, "    mul.lo.u32 %r13, %r7, %r1;");
    let _ = writeln!(out, "    shl.b32 %r14, %r5, 2;");
    let _ = writeln!(out, "    add.u32 %r13, %r13, %r14;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd8, %r13;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd4, %rd8;");
    let _ = writeln!(out, "    mov.u32 %r15, 0;");

    let _ = writeln!(out, "L_ZBY_LOOP:");
    let _ = writeln!(out, "    setp.lt.u32 %p0, %r15, %r8;");
    let _ = writeln!(out, "    @!%p0 bra L_ZBY_EXIT;");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r33, 448;");
    let _ = writeln!(out, "    @!%p1 bra L_ZBY_NOSTAGE;");
    let _ = writeln!(out, "    and.b32 %r21, %r33, 4294967288;");
    let _ = writeln!(out, "    mul.wide.u32 %rd11, %r21, 2;");
    let _ = writeln!(out, "    add.u64 %rd7, %rd7, %rd11;");
    let _ = writeln!(out, "    and.b32 %r33, %r33, 7;");
    emit_stage_warp_words_1k(
        "%r32",
        "%r31",
        "%rd7",
        "%rd12",
        "%rd11",
        "%r21",
        ["%r22", "%r23", "%r24", "%r25"],
        "%p1",
        out,
    );
    let _ = writeln!(out, "L_ZBY_NOSTAGE:");

    let step_tmps = ["%r21", "%r22", "%r23", "%r24"];
    emit_dual_rans32_step(
        Dual32StepRegs {
            st0: "%r10",
            st1: "%r11",
            e0_out: "%r17",
            e1_out: "%r18",
            sbase_u32: "%r30",
            tmps: step_tmps,
        },
        out,
    );
    emit_dual_rans32_step(
        Dual32StepRegs {
            st0: "%r10",
            st1: "%r11",
            e0_out: "%r19",
            e1_out: "%r20",
            sbase_u32: "%r30",
            tmps: step_tmps,
        },
        out,
    );
    emit_rans32_refill_sram_u16(
        "%r10", "%r33", "%r31", "%r6", "%r21", "%r22", "%r23", "%p1", out,
    );
    emit_rans32_refill_sram_u16(
        "%r11", "%r33", "%r31", "%r6", "%r21", "%r22", "%r23", "%p2", out,
    );

    // Pack low bytes of (e0=%r17, e1=%r18, e2=%r19, e3=%r20) into one little-endian u32 via prmt!
    let _ = writeln!(out, "    prmt.b32 %r21, %r17, %r18, 0x0040;");
    let _ = writeln!(out, "    prmt.b32 %r22, %r19, %r20, 0x4000;");
    let _ = writeln!(out, "    prmt.b32 %r25, %r21, %r22, 0x7610;");
    let _ = writeln!(out, "    st.global.u32 [%rd10], %r25;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, 128;");
    let _ = writeln!(out, "    add.u32 %r15, %r15, 1;");
    let _ = writeln!(out, "    bra L_ZBY_LOOP;");

    let _ = writeln!(out, "L_ZBY_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
