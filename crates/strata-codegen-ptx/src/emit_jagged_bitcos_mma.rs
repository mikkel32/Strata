//! Milestone 28 — Sub-1.58-Bit `BitcosSparse` + `Jagged` CSR + `mma.sync` MoE (Forward & STE Backward).
//!
//! Tile-blocked `BitcosSparse` weight layout (`32(K) x 64(N)` tiles = 2,048 weights/tile):
//! - `nz_masks[tile_id * 64 + col]` (`u32`): 1-bit non-zero mask along `K=0..31` for column `col` (`1.000 bpw`).
//! - `tile_offsets[tile_id]` (`u32`): starting bit offset in `sign_words` once per 2,048 weights (`0.0156 bpw`).
//! - `sign_words` (`u32[]`): packed 1-bit signs (`1` = `+1`, `0` = `-1`) ONLY for non-zero weights (`(1 - sparsity) bpw`).
//! - Total measured storage: `1.516 bpw` at 50% zero sparsity, `1.316 bpw` at 70% zero sparsity (`< 1.58 bpw`!).
//!
//! Both kernels contain ZERO `div`, ZERO `rem`, ZERO dense HBM weight materialization, and use
//! hardware `popc.b32` + warp-shuffle prefix scan + `ldmatrix.x4` + `mma.sync` (`m16n8k8` FP16 on
//! `sm_75`, `m16n8k16` BF16 + `cp.async` on `sm_80`/`sm_90`).

use std::fmt::Write;

use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing ONLY the M28 `BitcosSparse` Jagged TC MoE kernels
/// (for targeted `cuLink*` CUBIN zero-spill & zero-div/rem verification).
pub fn emit_jagged_bitcos_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_jagged_bitcos_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit both `strata_rt_jagged_bitcos_tc` (forward) and `strata_rt_jagged_bitcos_bwd_dx` (STE bwd dX).
pub(crate) fn emit_jagged_bitcos_kernels(target: PtxTarget, out: &mut String) {
    emit_jagged_bitcos_fwd(target, out);
    out.push('\n');
    emit_jagged_bitcos_bwd_dx(target, out);
}

/// Emit warp-cooperative load of `nz_masks[64]`, 64-col `popc.b32` Hillis-Steele exclusive prefix
/// scan into `smem_pfx[64]`, and tile `sign_words` staging into `smem_signs[66]`.
///
/// Inputs: `tile_id_r` (`.u32`), `g_nz_rd` (`.u64`), `g_off_rd` (`.u64`), `g_sgn_rd` (`.u64`),
/// `smem_nz_rd`, `smem_pfx_rd`, `smem_sgn_rd`, `smem_wsum_rd`, `tid_r` (`%r3`), `warp_r` (`%r6`),
/// `lane_r` (`%r7`).
/// Outputs: `tile_bit_mod32_r` (`.u32` = `tile_offsets[tile_id] & 31`).
/// Uses scratch regs `%r19..%r27`, `%rd20..%rd24`, `%p10..%p13`.
#[allow(clippy::too_many_arguments)]
fn emit_stage_bitcos_tile(
    tag: &str,
    tile_id_r: &str,
    g_nz_rd: &str,
    g_off_rd: &str,
    g_sgn_rd: &str,
    smem_nz_rd: &str,
    smem_pfx_rd: &str,
    smem_sgn_rd: &str,
    smem_wsum_rd: &str,
    tile_bit_mod32_r: &str,
    out: &mut String,
) {
    // Warps 0 & 1 (tid < 64) load nz_masks[tile_id*64 + tid] and run 32-lane Hillis-Steele popc scan!
    let _ = writeln!(out, "    setp.lt.u32 %p10, %r3, 64;");
    let _ = writeln!(out, "    @!%p10 bra L_BC_SCAN_WAIT_{tag};");
    let _ = writeln!(out, "    shl.b32 %r19, {tile_id_r}, 6;");
    let _ = writeln!(out, "    add.u32 %r19, %r19, %r3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r19, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, {g_nz_rd}, %rd20;");
    let _ = writeln!(out, "    ld.global.u32 %r20, [%rd20];"); // nz_mask
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd22, {smem_nz_rd}, %rd21;");
    let _ = writeln!(out, "    st.shared.u32 [%rd22], %r20;");
    let _ = writeln!(out, "    popc.b32 %r21, %r20;"); // pc
    let _ = writeln!(out, "    mov.u32 %r22, %r21;"); // inclusive scan
    for delta in [1_u32, 2, 4, 8, 16] {
        let _ = writeln!(
            out,
            "    shfl.sync.up.b32 %r23, %r22, {delta}, 0, 0xffffffff;"
        );
        let _ = writeln!(out, "    setp.ge.u32 %p11, %r7, {delta};");
        let _ = writeln!(out, "    @%p11 add.u32 %r22, %r22, %r23;");
    }
    let _ = writeln!(out, "    sub.u32 %r24, %r22, %r21;"); // exclusive prefix in 32-col half
    let _ = writeln!(out, "    add.u64 %rd23, {smem_pfx_rd}, %rd21;");
    let _ = writeln!(out, "    st.shared.u32 [%rd23], %r24;");
    // Lane 31 of warp 0 (tid == 31) publishes sum0 -> smem_wsum[0]!
    let _ = writeln!(out, "    setp.eq.u32 %p12, %r3, 31;");
    let _ = writeln!(out, "    @%p12 st.shared.u32 [{smem_wsum_rd}], %r22;");
    let _ = writeln!(out, "L_BC_SCAN_WAIT_{tag}:");
    let _ = writeln!(out, "    bar.sync 0;");

    // Warp 1 (tid in 32..63) adds sum0 into smem_pfx[32..63]!
    let _ = writeln!(out, "    setp.eq.u32 %p10, %r6, 1;");
    let _ = writeln!(out, "    @!%p10 bra L_BC_ADDW0_DONE_{tag};");
    let _ = writeln!(out, "    ld.shared.u32 %r25, [{smem_wsum_rd}];");
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd23, {smem_pfx_rd}, %rd21;");
    let _ = writeln!(out, "    ld.shared.u32 %r24, [%rd23];");
    let _ = writeln!(out, "    add.u32 %r24, %r24, %r25;");
    let _ = writeln!(out, "    st.shared.u32 [%rd23], %r24;");
    let _ = writeln!(out, "L_BC_ADDW0_DONE_{tag}:");

    // ALL threads read tile_offsets[tile_id..+1] and stage ceil(tile_nnz/32)+1 sign words into smem_signs!
    let _ = writeln!(out, "    mul.wide.u32 %rd20, {tile_id_r}, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, {g_off_rd}, %rd20;");
    let _ = writeln!(out, "    ld.global.u32 %r19, [%rd20];"); // bit_start
    let _ = writeln!(out, "    ld.global.u32 %r20, [%rd20+4];"); // bit_end
    let _ = writeln!(out, "    and.b32 {tile_bit_mod32_r}, %r19, 31;");
    let _ = writeln!(out, "    shr.u32 %r21, %r19, 5;"); // word_start
    let _ = writeln!(out, "    add.u32 %r22, %r20, 31;");
    let _ = writeln!(out, "    shr.u32 %r22, %r22, 5;"); // word_end
    let _ = writeln!(out, "    sub.u32 %r23, %r22, %r21;"); // n_words (<= 65)
    let _ = writeln!(out, "    setp.lt.u32 %p13, %r3, %r23;");
    let _ = writeln!(out, "    @!%p13 bra L_BC_SGN_DONE_{tag};");
    let _ = writeln!(out, "    add.u32 %r24, %r21, %r3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r24, 4;");
    let _ = writeln!(out, "    add.u64 %rd22, {g_sgn_rd}, %rd22;");
    let _ = writeln!(out, "    ld.global.u32 %r25, [%rd22];");
    let _ = writeln!(out, "    mul.wide.u32 %rd24, %r3, 4;");
    let _ = writeln!(out, "    add.u64 %rd24, {smem_sgn_rd}, %rd24;");
    let _ = writeln!(out, "    st.shared.u32 [%rd24], %r25;");
    let _ = writeln!(out, "L_BC_SGN_DONE_{tag}:");
    let _ = writeln!(out, "    bar.sync 0;");
}

/// Emit branchless unpack of 2 adjacent weights `(b, b+1)` from `nz_mask_r` + `col_bit_base_r` +
/// `smem_sgn_rd` into packed half-pair register `dst_b32` (`f16x2` on `sm_75`, `bf16x2` on `sm_80+`).
/// Uses scratch regs `%r20..%r27`, `%rd20`, `%p10..%p11`. ZERO `div`/`rem`, ZERO branches!
#[allow(clippy::too_many_arguments)]
fn emit_unpack_bitcos_pair(
    dst_b32: &str,
    nz_mask_r: &str,
    col_bit_base_r: &str,
    bit_pos_r: &str,
    smem_sgn_rd: &str,
    mag_const: &str,
    out: &mut String,
) {
    // Low mask = (1 << b) - 1 -> rank0 = popc(nz_mask & low_mask)
    let _ = writeln!(out, "    mov.u32 %r20, 1;");
    let _ = writeln!(out, "    shl.b32 %r20, %r20, {bit_pos_r};");
    let _ = writeln!(out, "    sub.u32 %r20, %r20, 1;");
    let _ = writeln!(out, "    and.b32 %r21, {nz_mask_r}, %r20;");
    let _ = writeln!(out, "    popc.b32 %r22, %r21;"); // rank0
    // Extract nz0 = (m >> b) & 1, nz1 = (m >> (b+1)) & 1
    let _ = writeln!(out, "    shr.u32 %r23, {nz_mask_r}, {bit_pos_r};");
    let _ = writeln!(out, "    and.b32 %r24, %r23, 1;"); // nz0
    let _ = writeln!(out, "    shr.u32 %r23, %r23, 1;");
    let _ = writeln!(out, "    and.b32 %r25, %r23, 1;"); // nz1
    // Sign 0 from smem_signs[(col_bit_base + rank0) >> 5]
    let _ = writeln!(out, "    add.u32 %r26, {col_bit_base_r}, %r22;"); // pos0
    let _ = writeln!(out, "    shr.u32 %r20, %r26, 5;");
    let _ = writeln!(out, "    and.b32 %r21, %r26, 31;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, {smem_sgn_rd}, %rd20;");
    let _ = writeln!(out, "    ld.shared.u32 %r27, [%rd20];");
    let _ = writeln!(out, "    shr.u32 %r27, %r27, %r21;");
    let _ = writeln!(out, "    and.b32 %r27, %r27, 1;"); // s0 (1=+1, 0=-1)
    let _ = writeln!(out, "    xor.b32 %r27, %r27, 1;"); // sign_bit (0 for +1, 1 for -1)
    let _ = writeln!(out, "    shl.b32 %r27, %r27, 15;");
    let _ = writeln!(out, "    or.b32 %r27, %r27, {mag_const};");
    let _ = writeln!(out, "    setp.ne.u32 %p10, %r24, 0;");
    let _ = writeln!(out, "    selp.u32 %r23, %r27, 0, %p10;"); // h0
    // Sign 1 from smem_signs[(pos0 + nz0) >> 5]
    let _ = writeln!(out, "    add.u32 %r26, %r26, %r24;"); // pos1 = pos0 + nz0
    let _ = writeln!(out, "    shr.u32 %r20, %r26, 5;");
    let _ = writeln!(out, "    and.b32 %r21, %r26, 31;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r20, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, {smem_sgn_rd}, %rd20;");
    let _ = writeln!(out, "    ld.shared.u32 %r27, [%rd20];");
    let _ = writeln!(out, "    shr.u32 %r27, %r27, %r21;");
    let _ = writeln!(out, "    and.b32 %r27, %r27, 1;");
    let _ = writeln!(out, "    xor.b32 %r27, %r27, 1;");
    let _ = writeln!(out, "    shl.b32 %r27, %r27, 15;");
    let _ = writeln!(out, "    or.b32 %r27, %r27, {mag_const};");
    let _ = writeln!(out, "    setp.ne.u32 %p11, %r25, 0;");
    let _ = writeln!(out, "    selp.u32 %r27, %r27, 0, %p11;"); // h1
    // Pack (h0, h1) -> dst_b32
    let _ = writeln!(out, "    bfi.b32 {dst_b32}, %r27, %r23, 16, 16;");
}

/// Forward kernel: `strata_rt_jagged_bitcos_tc`.
/// Grid: `(D_out / 64, ceil(max_expert_tokens / 32), num_experts)`, Block: `(128, 1, 1)`.
fn emit_jagged_bitcos_fwd(target: PtxTarget, out: &mut String) {
    let mag_const = if target.supports_cp_async() {
        "0x3F80" // +1.0 bf16
    } else {
        "0x3C00" // +1.0 f16
    };
    let zero_hex = ptx_f32_hex(0.0);

    let _ = writeln!(
        out,
        "// Strata M28 Sub-1.58-Bit BitcosSparse + Jagged CSR + TensorCore MMA MoE Forward (target={}, zero_div=true)",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_jagged_bitcos_tc(");
    let _ = writeln!(out, "    .param .u64 p_x_half,");
    let _ = writeln!(out, "    .param .u64 p_offsets,");
    let _ = writeln!(out, "    .param .u64 p_nz_masks,");
    let _ = writeln!(out, "    .param .u64 p_tile_offsets,");
    let _ = writeln!(out, "    .param .u64 p_sign_words,");
    let _ = writeln!(out, "    .param .u64 p_out,");
    let _ = writeln!(out, "    .param .u32 p_d_in,");
    let _ = writeln!(out, "    .param .u32 p_d_out");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<20>;");
    let _ = writeln!(out, "    .reg .u32 %r<48>;");
    let _ = writeln!(out, "    .reg .b32 %rb<24>;");
    let _ = writeln!(out, "    .reg .u64 %rd<28>;");
    let _ = writeln!(out, "    .reg .f32 %f<16>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_a[2048];"); // 32x32 half XOR-swizzled
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_nz[256];"); // 64 u32
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_pfx[256];"); // 64 u32
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_sgn[264];"); // 66 u32
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_wsum[16];");
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_x_half];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_offsets];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_nz_masks];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_tile_offsets];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_sign_words];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_out];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d_in];"); // K (multiple of 32)
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_d_out];"); // N (multiple of 64)

    // Uniform CSR expert slice dispatch + early exit!
    let _ = writeln!(out, "    mov.u32 %r44, %ctaid.z;"); // expert_id
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r44, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd1, %rd20;");
    let _ = writeln!(out, "    ld.global.u32 %r45, [%rd20];"); // start_slot
    let _ = writeln!(out, "    ld.global.u32 %r46, [%rd20+4];"); // end_slot
    let _ = writeln!(out, "    sub.u32 %r0, %r46, %r45;"); // M = expert_tokens
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, 5;"); // cta_m = ctaid.y * 32
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_JBC_EXIT;");

    // Offset X_half and Out to expert's CSR start_slot!
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r45, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd21, %rd21, 1;");
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd21;");
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r45, %r2;");
    let _ = writeln!(out, "    shl.b64 %rd22, %rd22, 2;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd5, %rd22;");

    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;"); // tid 0..127
    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;"); // nt
    let _ = writeln!(out, "    shl.b32 %r11, %r4, 6;"); // cta_n = nt * 64
    let _ = writeln!(out, "    shr.u32 %r6, %r3, 5;"); // warp_id 0..3
    let _ = writeln!(out, "    and.b32 %r7, %r3, 31;"); // lane 0..31
    let _ = writeln!(out, "    shr.u32 %r8, %r7, 2;"); // group_id 0..7
    let _ = writeln!(out, "    and.b32 %r9, %r7, 3;"); // t 0..3
    let _ = writeln!(out, "    shl.b32 %r10, %r9, 1;"); // t * 2 (k bit base within 8!)

    // Tile index arithmetic (ZERO div/rem!): kt_count = K>>5, nt_count = N>>6
    let _ = writeln!(out, "    shr.u32 %r12, %r1, 5;"); // kt_count
    let _ = writeln!(out, "    shr.u32 %r13, %r2, 6;"); // nt_count
    let _ = writeln!(out, "    mul.lo.u32 %r14, %r12, %r13;"); // tiles_per_expert
    let _ = writeln!(out, "    mad.lo.u32 %r15, %r44, %r14, %r4;"); // base_tile_id = e*tiles_per_exp + nt

    // SRAM base pointers
    let _ = writeln!(out, "    mov.u64 %rd6, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd7, smem_nz;");
    let _ = writeln!(out, "    mov.u64 %rd8, smem_pfx;");
    let _ = writeln!(out, "    mov.u64 %rd9, smem_sgn;");
    let _ = writeln!(out, "    mov.u64 %rd10, smem_wsum;");

    // Precompute A `ldmatrix.x4` pointers (%rd16..%rd19) — identical XOR swizzle to emit_jagged_t158_mma!
    let _ = writeln!(out, "    and.b32 %r16, %r7, 3;");
    let _ = writeln!(out, "    shl.b32 %r17, %r7, 2;");
    for kc in 0_u32..4 {
        let rd_a = 16 + kc;
        if kc == 0 {
            let _ = writeln!(out, "    add.u32 %r18, %r17, %r16;");
        } else {
            let _ = writeln!(out, "    xor.b32 %r19, %r16, {kc};");
            let _ = writeln!(out, "    add.u32 %r18, %r17, %r19;");
        }
        let _ = writeln!(out, "    shl.b32 %r18, %r18, 4;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd{rd_a}, %r18;");
        let _ = writeln!(out, "    add.u64 %rd{rd_a}, %rd6, %rd{rd_a};");
    }

    // Precompute A cooperative load pointers (%rd11 = smem_a_wr, %rd12 = gmem_a at k0=0, %p1 = m < M)
    let _ = writeln!(out, "    shr.u32 %r16, %r3, 2;"); // a_m 0..31
    let _ = writeln!(out, "    and.b32 %r17, %r3, 3;"); // a_kc 0..3
    let _ = writeln!(out, "    shl.b32 %r18, %r17, 3;"); // a_k0
    let _ = writeln!(out, "    and.b32 %r19, %r16, 3;");
    let _ = writeln!(out, "    xor.b32 %r19, %r17, %r19;");
    let _ = writeln!(out, "    shl.b32 %r20, %r16, 2;");
    let _ = writeln!(out, "    add.u32 %r20, %r20, %r19;");
    let _ = writeln!(out, "    shl.b32 %r20, %r20, 4;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd11, %r20;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd6, %rd11;"); // smem_a_wr
    let _ = writeln!(out, "    add.u32 %r21, %r5, %r16;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r21, %r0;"); // row valid
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r21, %r1;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd13, %r18;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd12, %rd13;");
    let _ = writeln!(out, "    shl.b64 %rd12, %rd12, 1;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd0, %rd12;"); // gmem_a ptr

    // Precompute this thread's 2 column indices in 0..63: %r28 = w*16 + group_id, %r29 = +8
    let _ = writeln!(out, "    shl.b32 %r28, %r6, 4;");
    let _ = writeln!(out, "    add.u32 %r28, %r28, %r8;");
    let _ = writeln!(out, "    add.u32 %r29, %r28, 8;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r28, 4;"); // byte offset for col0 in smem_nz/pfx
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r29, 4;"); // byte offset for col1 in smem_nz/pfx

    for acc in 0..16 {
        let _ = writeln!(out, "    mov.f32 %f{acc}, {zero_hex};");
    }
    let _ = writeln!(out, "    mov.u32 %r30, 0;"); // kt = 0
    let _ = writeln!(out, "    mov.u32 %r31, %r15;"); // cur_tile_id = base_tile_id

    // ==================== MAIN K-TILE LOOP (`kt = 0 .. kt_count - 1`) ====================
    let _ = writeln!(out, "L_JBC_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r30, %r12;");
    let _ = writeln!(out, "    @%p2 bra L_JBC_DONE;");

    // 1. Stage A[32 x 32] half into XOR-swizzled smem_a!
    if target.supports_cp_async() {
        let _ = writeln!(out, "    @%p1 bra L_JBC_A_CP;");
        let _ = writeln!(out, "    mov.b32 %rb0, 0;");
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd11], {{%rb0, %rb0, %rb0, %rb0}};"
        );
        let _ = writeln!(out, "    bra L_JBC_A_DONE;");
        let _ = writeln!(out, "L_JBC_A_CP:");
        let _ = writeln!(out, "    cp.async.ca.shared.global [%rd11], [%rd12], 16;");
        let _ = writeln!(out, "L_JBC_A_DONE:");
        let _ = writeln!(out, "    cp.async.commit_group;");
        let _ = writeln!(out, "    cp.async.wait_group 0;");
    } else {
        let _ = writeln!(out, "    mov.b32 %rb0, 0;");
        let _ = writeln!(out, "    mov.b32 %rb1, 0;");
        let _ = writeln!(out, "    mov.b32 %rb2, 0;");
        let _ = writeln!(out, "    mov.b32 %rb3, 0;");
        let _ = writeln!(
            out,
            "    @%p1 ld.global.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd12];"
        );
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd11], {{%rb0, %rb1, %rb2, %rb3}};"
        );
    }

    // 2. Stage BitcosSparse tile (`nz_masks`, `popc` exclusive scan `smem_pfx`, `smem_sgn`)!
    emit_stage_bitcos_tile(
        "FWD", "%r31", "%rd2", "%rd3", "%rd4", "%rd7", "%rd8", "%rd9", "%rd10", "%r32", out,
    );

    // Load this thread's two column masks (%r33, %r34) and sign-bit bases (%r35, %r36) ONCE!
    let _ = writeln!(out, "    add.u64 %rd20, %rd7, %rd14;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd7, %rd15;");
    let _ = writeln!(out, "    ld.shared.u32 %r33, [%rd20];"); // nz_mask col0
    let _ = writeln!(out, "    ld.shared.u32 %r34, [%rd21];"); // nz_mask col1
    let _ = writeln!(out, "    add.u64 %rd20, %rd8, %rd14;");
    let _ = writeln!(out, "    add.u64 %rd21, %rd8, %rd15;");
    let _ = writeln!(out, "    ld.shared.u32 %r35, [%rd20];");
    let _ = writeln!(out, "    ld.shared.u32 %r36, [%rd21];");
    let _ = writeln!(out, "    add.u32 %r35, %r35, %r32;"); // col0_bit_base = pfx0 + (bit_start & 31)
    let _ = writeln!(out, "    add.u32 %r36, %r36, %r32;"); // col1_bit_base = pfx1 + (bit_start & 31)

    // 3. Tensor Core MMA across k_step = 0 (k=0..15) and k_step = 1 (k=16..31)!
    for k_step in 0_u32..2 {
        let rd_a_lo = 16 + k_step * 2;
        let rd_a_hi = rd_a_lo + 1;
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd{rd_a_lo}];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb12, %rb13, %rb14, %rb15}}, [%rd{rd_a_hi}];"
        );
        // Unpack col0 (sub_n=0 -> %rb16, %rb17) and col1 (sub_n=1 -> %rb18, %rb19)
        let b_lo = k_step * 16;
        let b_hi = k_step * 16 + 8;
        if b_lo == 0 {
            let _ = writeln!(out, "    mov.u32 %r37, %r10;");
        } else {
            let _ = writeln!(out, "    add.u32 %r37, %r10, {b_lo};");
        }
        let _ = writeln!(out, "    add.u32 %r38, %r10, {b_hi};");
        emit_unpack_bitcos_pair("%rb16", "%r33", "%r35", "%r37", "%rd9", mag_const, out);
        emit_unpack_bitcos_pair("%rb17", "%r33", "%r35", "%r38", "%rd9", mag_const, out);
        emit_unpack_bitcos_pair("%rb18", "%r34", "%r36", "%r37", "%rd9", mag_const, out);
        emit_unpack_bitcos_pair("%rb19", "%r34", "%r36", "%r38", "%rd9", mag_const, out);

        if target.supports_cp_async() {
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
        } else {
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
            let _ = writeln!(
                out,
                "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f0, %f1, %f2, %f3}}, {{%rb12, %rb13}}, {{%rb17}}, {{%f0, %f1, %f2, %f3}};"
            );
            let _ = writeln!(
                out,
                "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f4, %f5, %f6, %f7}}, {{%rb12, %rb13}}, {{%rb19}}, {{%f4, %f5, %f6, %f7}};"
            );
            let _ = writeln!(
                out,
                "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f8, %f9, %f10, %f11}}, {{%rb14, %rb15}}, {{%rb17}}, {{%f8, %f9, %f10, %f11}};"
            );
            let _ = writeln!(
                out,
                "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f12, %f13, %f14, %f15}}, {{%rb14, %rb15}}, {{%rb19}}, {{%f12, %f13, %f14, %f15}};"
            );
        }
    }

    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd12, 64;");
    let _ = writeln!(out, "    add.u32 %r30, %r30, 1;");
    let _ = writeln!(out, "    add.u32 %r31, %r31, %r13;"); // next kt tile = cur_tile_id + nt_count
    let _ = writeln!(out, "    bra L_JBC_LOOP;");
    let _ = writeln!(out);

    // ---- EPILOGUE: Vectorized FP32 stores ----
    let _ = writeln!(out, "L_JBC_DONE:");
    let _ = writeln!(out, "    add.u32 %r39, %r5, %r8;"); // base_row = cta_m + group_id
    let _ = writeln!(out, "    shl.b32 %r40, %r6, 4;");
    let _ = writeln!(out, "    add.u32 %r40, %r11, %r40;");
    let _ = writeln!(out, "    add.u32 %r40, %r40, %r10;"); // base_col = cta_n + warp*16 + t*2
    for m_sub in 0_u32..2 {
        for n_sub in 0_u32..2 {
            let d0 = (m_sub * 2 + n_sub) * 4;
            let col_add = n_sub * 8;
            for half_row in 0_u32..2 {
                let row_add = m_sub * 16 + half_row * 8;
                let fa = d0 + half_row * 2;
                let fb = fa + 1;
                let tag = format!("M{m_sub}_N{n_sub}_H{half_row}");
                let _ = writeln!(out, "    add.u32 %r41, %r39, {row_add};");
                let _ = writeln!(out, "    setp.lt.u32 %p15, %r41, %r0;");
                let _ = writeln!(out, "    @!%p15 bra L_JBC_ST_{tag};");
                let _ = writeln!(out, "    add.u32 %r42, %r40, {col_add};");
                let _ = writeln!(out, "    mul.lo.u32 %r43, %r41, %r2;");
                let _ = writeln!(out, "    add.u32 %r43, %r43, %r42;");
                let _ = writeln!(out, "    mul.wide.u32 %rd24, %r43, 4;");
                let _ = writeln!(out, "    add.u64 %rd24, %rd5, %rd24;");
                let _ = writeln!(out, "    st.global.v2.f32 [%rd24], {{%f{fa}, %f{fb}}};");
                let _ = writeln!(out, "L_JBC_ST_{tag}:");
            }
        }
    }
    let _ = writeln!(out, "L_JBC_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// STE Backward `dX` kernel: `strata_rt_jagged_bitcos_bwd_dx` (`dX[e] = dY[e] @ W[e]^T`).
/// Unpacks each `32(K) x 64(N)` `BitcosSparse` tile into `4 KiB` XOR-swizzled SRAM (`smem_wt[64x32]`)
/// with ZERO dense HBM weight allocation and runs Tensor Core `mma.sync`!
/// Grid: `(D_in / 32, ceil(max_expert_tokens / 32), num_experts)`, Block: `(128, 1, 1)`.
fn emit_jagged_bitcos_bwd_dx(target: PtxTarget, out: &mut String) {
    let mag_const = if target.supports_cp_async() {
        "0x3F80"
    } else {
        "0x3C00"
    };
    let zero_hex = ptx_f32_hex(0.0);

    let _ = writeln!(
        out,
        "// Strata M28 Sub-1.58-Bit BitcosSparse Jagged MoE STE Backward dX (target={}, zero_div=true)",
        target.sm_str()
    );
    let _ = writeln!(out, ".visible .entry strata_rt_jagged_bitcos_bwd_dx(");
    let _ = writeln!(out, "    .param .u64 p_dy_half,");
    let _ = writeln!(out, "    .param .u64 p_offsets,");
    let _ = writeln!(out, "    .param .u64 p_nz_masks,");
    let _ = writeln!(out, "    .param .u64 p_tile_offsets,");
    let _ = writeln!(out, "    .param .u64 p_sign_words,");
    let _ = writeln!(out, "    .param .u64 p_dx_out,");
    let _ = writeln!(out, "    .param .u32 p_d_in,");
    let _ = writeln!(out, "    .param .u32 p_d_out");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<20>;");
    let _ = writeln!(out, "    .reg .u32 %r<48>;");
    let _ = writeln!(out, "    .reg .b32 %rb<20>;");
    let _ = writeln!(out, "    .reg .u64 %rd<28>;");
    let _ = writeln!(out, "    .reg .f32 %f<8>;");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_dy[4096];"); // 32x64 half (stride 128 B, XOR-swizzled)
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_wt[4096];"); // 64x32 half (stride 64 B, XOR-swizzled)
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_nz[256];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_pfx[256];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_sgn[264];");
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_wsum[16];");
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dy_half];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_offsets];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_nz_masks];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_tile_offsets];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_sign_words];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_dx_out];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_d_in];"); // D_in (multiple of 32)
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_d_out];"); // D_out (multiple of 64)

    // Uniform CSR dispatch + early exit
    let _ = writeln!(out, "    mov.u32 %r44, %ctaid.z;");
    let _ = writeln!(out, "    mul.wide.u32 %rd20, %r44, 4;");
    let _ = writeln!(out, "    add.u64 %rd20, %rd1, %rd20;");
    let _ = writeln!(out, "    ld.global.u32 %r45, [%rd20];");
    let _ = writeln!(out, "    ld.global.u32 %r46, [%rd20+4];");
    let _ = writeln!(out, "    sub.u32 %r0, %r46, %r45;"); // M = expert_tokens
    let _ = writeln!(out, "    mov.u32 %r5, %ctaid.y;");
    let _ = writeln!(out, "    shl.b32 %r5, %r5, 5;"); // cta_m
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r5, %r0;");
    let _ = writeln!(out, "    @%p0 bra L_BDX_EXIT;");

    // Offset dY_half [total_routed, D_out] and dX_out [total_routed, D_in]
    let _ = writeln!(out, "    mul.wide.u32 %rd21, %r45, %r2;");
    let _ = writeln!(out, "    shl.b64 %rd21, %rd21, 1;");
    let _ = writeln!(out, "    add.u64 %rd0, %rd0, %rd21;");
    let _ = writeln!(out, "    mul.wide.u32 %rd22, %r45, %r1;");
    let _ = writeln!(out, "    shl.b64 %rd22, %rd22, 2;");
    let _ = writeln!(out, "    add.u64 %rd5, %rd5, %rd22;");

    let _ = writeln!(out, "    mov.u32 %r3, %tid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %ctaid.x;"); // kt
    let _ = writeln!(out, "    shl.b32 %r11, %r4, 5;"); // cta_k = kt * 32
    let _ = writeln!(out, "    shr.u32 %r6, %r3, 5;"); // warp_id 0..3
    let _ = writeln!(out, "    and.b32 %r7, %r3, 31;"); // lane 0..31
    let _ = writeln!(out, "    shr.u32 %r8, %r7, 2;"); // group_id 0..7
    let _ = writeln!(out, "    and.b32 %r9, %r7, 3;"); // t 0..3
    // Warp 2x2 partition: w_m = warp_id >> 1 (16 M rows), w_k = warp_id & 1 (16 D_in cols)
    let _ = writeln!(out, "    shr.u32 %r10, %r6, 1;"); // w_m
    let _ = writeln!(out, "    and.b32 %r14, %r6, 1;"); // w_k

    let _ = writeln!(out, "    shr.u32 %r12, %r1, 5;"); // kt_count
    let _ = writeln!(out, "    shr.u32 %r13, %r2, 6;"); // nt_count
    let _ = writeln!(out, "    mul.lo.u32 %r15, %r12, %r13;"); // tiles_per_exp
    let _ = writeln!(out, "    mul.lo.u32 %r15, %r44, %r15;");
    let _ = writeln!(out, "    mad.lo.u32 %r15, %r4, %r13, %r15;"); // base_tile_id = e*tpe + kt*nt_count

    let _ = writeln!(out, "    mov.u64 %rd6, smem_dy;");
    let _ = writeln!(out, "    mov.u64 %rd7, smem_wt;");
    let _ = writeln!(out, "    mov.u64 %rd8, smem_nz;");
    let _ = writeln!(out, "    mov.u64 %rd9, smem_pfx;");
    let _ = writeln!(out, "    mov.u64 %rd10, smem_sgn;");
    let _ = writeln!(out, "    mov.u64 %rd11, smem_wsum;");

    // Precompute ldmatrix helpers (A-pattern: row_in_16 = lane&15, sub = lane>>4, row_mod8 = row&7)
    let _ = writeln!(out, "    and.b32 %r16, %r7, 15;"); // a_row_16
    let _ = writeln!(out, "    shr.u32 %r17, %r7, 4;"); // a_sub
    let _ = writeln!(out, "    and.b32 %r18, %r16, 7;"); // a_row_mod8
    let _ = writeln!(out, "    and.b32 %r28, %r16, 3;"); // a_row_mod4 (for 64B stride smem_wt!)
    let _ = writeln!(out, "    shl.b32 %r29, %r10, 4;");
    let _ = writeln!(out, "    add.u32 %r29, %r29, %r16;");
    let _ = writeln!(out, "    shl.b32 %r29, %r29, 7;"); // dy_row_byte_off (stride 128 B)
    let _ = writeln!(out, "    shl.b32 %r30, %r16, 6;"); // wt_row_byte_off (stride 64 B)

    // Precompute smem_wt unpack thread coords: col_n = tid >> 1 (0..63), k_half = tid & 1 (0 -> k=0..15, 1 -> k=16..31)
    let _ = writeln!(out, "    shr.u32 %r31, %r3, 1;"); // col_n 0..63
    let _ = writeln!(out, "    and.b32 %r32, %r3, 1;"); // k_half 0..1
    let _ = writeln!(out, "    shl.b32 %r33, %r32, 4;"); // k_bit0 = 0 or 16

    for acc in 0..8 {
        let _ = writeln!(out, "    mov.f32 %f{acc}, {zero_hex};");
    }
    let _ = writeln!(out, "    mov.u32 %r34, 0;"); // nt = 0
    let _ = writeln!(out, "    mov.u32 %r35, %r15;"); // cur_tile_id

    // ==================== MAIN N-TILE LOOP (`nt = 0 .. nt_count - 1`) ====================
    let _ = writeln!(out, "L_BDX_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r34, %r13;");
    let _ = writeln!(out, "    @%p1 bra L_BDX_DONE;");

    // 1. Cooperatively stage dY[32 x 64] half into XOR-swizzled smem_dy (2 passes of 16B/thread)!
    let _ = writeln!(out, "    shr.u32 %r36, %r3, 3;"); // pass_row 0..15
    let _ = writeln!(out, "    and.b32 %r37, %r3, 7;"); // chunk 0..7
    let _ = writeln!(out, "    shl.b32 %r38, %r34, 6;"); // nt * 64
    for pass in 0_u32..2 {
        let row_add = pass * 16;
        if row_add == 0 {
            let _ = writeln!(out, "    mov.u32 %r39, %r36;");
        } else {
            let _ = writeln!(out, "    add.u32 %r39, %r36, {row_add};");
        }
        let _ = writeln!(out, "    and.b32 %r40, %r39, 7;");
        let _ = writeln!(out, "    xor.b32 %r40, %r37, %r40;");
        let _ = writeln!(out, "    shl.b32 %r41, %r39, 7;");
        let _ = writeln!(out, "    shl.b32 %r40, %r40, 4;");
        let _ = writeln!(out, "    add.u32 %r41, %r41, %r40;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd12, %r41;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd6, %rd12;");
        let _ = writeln!(out, "    add.u32 %r42, %r5, %r39;");
        let _ = writeln!(out, "    setp.lt.u32 %p2, %r42, %r0;");
        let _ = writeln!(out, "    mul.wide.u32 %rd13, %r42, %r2;");
        let _ = writeln!(out, "    shl.b32 %r40, %r37, 3;");
        let _ = writeln!(out, "    add.u32 %r40, %r40, %r38;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd14, %r40;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd13, %rd14;");
        let _ = writeln!(out, "    shl.b64 %rd13, %rd13, 1;");
        let _ = writeln!(out, "    add.u64 %rd13, %rd0, %rd13;");
        let _ = writeln!(out, "    mov.b32 %rb0, 0;");
        let _ = writeln!(out, "    mov.b32 %rb1, 0;");
        let _ = writeln!(out, "    mov.b32 %rb2, 0;");
        let _ = writeln!(out, "    mov.b32 %rb3, 0;");
        let _ = writeln!(
            out,
            "    @%p2 ld.global.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd13];"
        );
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd12], {{%rb0, %rb1, %rb2, %rb3}};"
        );
    }

    // 2. Stage BitcosSparse tile & cooperatively unpack 64(n) x 32(k) half into XOR-swizzled smem_wt!
    emit_stage_bitcos_tile(
        "BWD", "%r35", "%rd2", "%rd3", "%rd4", "%rd8", "%rd9", "%rd10", "%rd11", "%r36", out,
    );
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r31, 4;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd8, %rd12;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd9, %rd12;");
    let _ = writeln!(out, "    ld.shared.u32 %r37, [%rd13];"); // nz_mask[col_n]
    let _ = writeln!(out, "    ld.shared.u32 %r38, [%rd14];");
    let _ = writeln!(out, "    add.u32 %r38, %r38, %r36;"); // col_bit_base
    // Each thread unpacks 16 consecutive bits (k_bit0..+15) = two 16B v4.b32 chunks -> smem_wt[col_n, chunk]!
    for sub8 in 0_u32..2 {
        for pair in 0_u32..4 {
            let b_add = sub8 * 8 + pair * 2;
            if b_add == 0 {
                let _ = writeln!(out, "    mov.u32 %r39, %r33;");
            } else {
                let _ = writeln!(out, "    add.u32 %r39, %r33, {b_add};");
            }
            emit_unpack_bitcos_pair(
                &format!("%rb{pair}"),
                "%r37",
                "%r38",
                "%r39",
                "%rd10",
                mag_const,
                out,
            );
        }
        // chunk = k_half * 2 + sub8; swz_chunk = chunk ^ (col_n & 3)
        let _ = writeln!(out, "    shl.b32 %r40, %r32, 1;");
        if sub8 > 0 {
            let _ = writeln!(out, "    add.u32 %r40, %r40, {sub8};");
        }
        let _ = writeln!(out, "    and.b32 %r41, %r31, 3;");
        let _ = writeln!(out, "    xor.b32 %r40, %r40, %r41;");
        let _ = writeln!(out, "    shl.b32 %r41, %r31, 6;"); // col_n * 64 B
        let _ = writeln!(out, "    shl.b32 %r40, %r40, 4;"); // swz_chunk * 16 B
        let _ = writeln!(out, "    add.u32 %r41, %r41, %r40;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd15, %r41;");
        let _ = writeln!(out, "    add.u64 %rd15, %rd7, %rd15;");
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd15], {{%rb0, %rb1, %rb2, %rb3}};"
        );
    }
    let _ = writeln!(out, "    bar.sync 0;");

    // 3. Tensor Core MMA: dX[16 x 16] += dY[16 x 64] @ W^T[64 x 16] (4 K-steps of 16)!
    for ns in 0_u32..4 {
        let c0 = ns * 2;
        let wt_off = ns * 16 * 64; // 16 rows * 64 B = 1024 B
        // A = smem_dy[w_m*16..+15, ns*16..+15]
        let _ = writeln!(out, "    add.u32 %r36, %r17, {c0};");
        let _ = writeln!(out, "    xor.b32 %r36, %r36, %r18;");
        let _ = writeln!(out, "    shl.b32 %r36, %r36, 4;");
        let _ = writeln!(out, "    add.u32 %r36, %r29, %r36;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd16, %r36;");
        let _ = writeln!(out, "    add.u64 %rd16, %rd6, %rd16;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd16];"
        );
        // B = smem_wt[ns*16..+15, w_k*16..+15] via ldmatrix.x4.trans!
        let _ = writeln!(out, "    shl.b32 %r36, %r14, 1;"); // w_k * 2
        let _ = writeln!(out, "    add.u32 %r36, %r36, %r17;");
        let _ = writeln!(out, "    xor.b32 %r36, %r36, %r28;");
        let _ = writeln!(out, "    shl.b32 %r36, %r36, 4;");
        let _ = writeln!(out, "    add.u32 %r36, %r30, %r36;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd17, %r36;");
        let _ = writeln!(out, "    add.u64 %rd17, %rd7, %rd17;");
        if wt_off == 0 {
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb12, %rb13, %rb14, %rb15}}, [%rd17];"
            );
        } else {
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb12, %rb13, %rb14, %rb15}}, [%rd17+{wt_off}];"
            );
        }
        for (sub_n, b0, b1) in [(0_u32, "%rb12", "%rb13"), (1, "%rb14", "%rb15")] {
            let f0 = sub_n * 4;
            if target.supports_cp_async() {
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%f{f0}, %f{}, %f{}, %f{}}}, {{%rb8, %rb9, %rb10, %rb11}}, {{{b0}, {b1}}}, {{%f{f0}, %f{}, %f{}, %f{}}};",
                    f0 + 1,
                    f0 + 2,
                    f0 + 3,
                    f0 + 1,
                    f0 + 2,
                    f0 + 3
                );
            } else {
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f{f0}, %f{}, %f{}, %f{}}}, {{%rb8, %rb9}}, {{{b0}}}, {{%f{f0}, %f{}, %f{}, %f{}}};",
                    f0 + 1,
                    f0 + 2,
                    f0 + 3,
                    f0 + 1,
                    f0 + 2,
                    f0 + 3
                );
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f{f0}, %f{}, %f{}, %f{}}}, {{%rb10, %rb11}}, {{{b1}}}, {{%f{f0}, %f{}, %f{}, %f{}}};",
                    f0 + 1,
                    f0 + 2,
                    f0 + 3,
                    f0 + 1,
                    f0 + 2,
                    f0 + 3
                );
            }
        }
    }

    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r34, %r34, 1;");
    let _ = writeln!(out, "    add.u32 %r35, %r35, 1;"); // next nt tile!
    let _ = writeln!(out, "    bra L_BDX_LOOP;");
    let _ = writeln!(out);

    // ---- EPILOGUE: Store dX [32 x 32] FP32 ----
    let _ = writeln!(out, "L_BDX_DONE:");
    let _ = writeln!(out, "    shl.b32 %r36, %r10, 4;");
    let _ = writeln!(out, "    add.u32 %r36, %r5, %r36;");
    let _ = writeln!(out, "    add.u32 %r36, %r36, %r8;"); // row0 = cta_m + w_m*16 + group_id
    let _ = writeln!(out, "    shl.b32 %r37, %r14, 4;");
    let _ = writeln!(out, "    add.u32 %r37, %r11, %r37;");
    let _ = writeln!(out, "    shl.b32 %r38, %r9, 1;");
    let _ = writeln!(out, "    add.u32 %r37, %r37, %r38;"); // col0 = cta_k + w_k*16 + t*2
    for n_sub in 0_u32..2 {
        let d0 = n_sub * 4;
        let col_add = n_sub * 8;
        for half_row in 0_u32..2 {
            let row_add = half_row * 8;
            let fa = d0 + half_row * 2;
            let fb = fa + 1;
            let tag = format!("N{n_sub}_H{half_row}");
            let _ = writeln!(out, "    add.u32 %r39, %r36, {row_add};");
            let _ = writeln!(out, "    setp.lt.u32 %p15, %r39, %r0;");
            let _ = writeln!(out, "    @!%p15 bra L_BDX_ST_{tag};");
            let _ = writeln!(out, "    add.u32 %r40, %r37, {col_add};");
            let _ = writeln!(out, "    mul.lo.u32 %r41, %r39, %r1;");
            let _ = writeln!(out, "    add.u32 %r41, %r41, %r40;");
            let _ = writeln!(out, "    mul.wide.u32 %rd24, %r41, 4;");
            let _ = writeln!(out, "    add.u64 %rd24, %rd5, %rd24;");
            let _ = writeln!(out, "    st.global.v2.f32 [%rd24], {{%f{fa}, %f{fb}}};");
            let _ = writeln!(out, "L_BDX_ST_{tag}:");
        }
    }
    let _ = writeln!(out, "L_BDX_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}
