//! Milestone 33 — Single-Kernel Zero-HBM GPU Multi-Crop Augmentation + Tensor Core Patchify + iBOT Masking.
//!
//! Architecture (`1` CTA = `16` patches, `smem_a[24576]` + `smem_b[4096]` = `28.0 KiB` SRAM -> 2 CTAs/SM):
//! - Forward (`strata_rt_vision_multicrop_patchify_fwd`): Each CTA samples its `16 * P * P` RGB
//!   pixels **EXACTLY ONCE** from raw `uint8` VRAM `[B, H_in, W_in, 3]` (bilinear RRC + hflip +
//!   brightness/contrast/saturation + solarization + ImageNet normalize) straight into XOR-swizzled
//!   `smem_a[24576]`, then sweeps ALL `D / 64` output channel blocks via Tensor Core `mma.sync`
//!   reading `A` purely from SRAM — ZERO intermediate resized RGB tensors ever hit HBM!
//! - Backward: `strata_rt_vision_patchify_bwd_tokens` reduces `d_cls`/`d_reg`/`d_mask_tok`/`d_bias`,
//!   and `strata_rt_vision_patchify_bwd_extract` recomputes each unmasked pixel **EXACTLY ONCE**
//!   directly into `[TotalTokens, K_patch]` half for a single Tensor Core `X^T @ dY` weight gradient.

use std::fmt::Write;

use crate::emit_flash_attn_tc::{emit_mma_k16, emit_pack_half2};
use crate::emit_gemm::ptx_f32_hex;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M33 vision patchify forward & backward kernels.
pub fn emit_vision_patchify_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = crate::emit_header(target);
    emit_vision_patchify_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Emit all M33 multi-crop vision patchify kernels (`fwd`, `bwd_tokens`, `bwd_extract`).
pub(crate) fn emit_vision_patchify_kernels(target: PtxTarget, out: &mut String) {
    emit_vision_multicrop_patchify_fwd(target, out);
    out.push('\n');
    emit_vision_patchify_bwd_tokens(out);
    out.push('\n');
    emit_vision_patchify_bwd_extract(target, out);
}

/// Convert one `f32` register `src_f` into a `.b16` (`f16` on `sm_75`, `bf16` on `sm_80`/`sm_90`)
/// stored into `dst_rh`.
fn emit_cvt_f32_to_half_b16(
    target: PtxTarget,
    dst_rh: &str,
    src_f: &str,
    _tmp_r: &str,
    out: &mut String,
) {
    if target.supports_cp_async() {
        let _ = writeln!(out, "    cvt.rn.bf16.f32 {dst_rh}, {src_f};");
    } else {
        let _ = writeln!(out, "    cvt.rn.f16.f32 {dst_rh}, {src_f};");
    }
}

/// Emit deterministic bilinear sample + color jitter + solarization + ImageNet normalization
/// for ONE pixel `(out_y_r, out_x_r)` using hoisted crop step/base (`f_step_y`, `f_base_y`,
/// `f_step_x`, `f_base_x`, `f_max_y`, `f_max_x`) — ZERO `div.rn.f32` inside the inner pixel loop!
/// Scratch: `%r40..%r49`, `%rd20..%rd25`, `%ft0..%ft13`, `%p10..%p13`.
#[allow(clippy::too_many_arguments)]
fn emit_sample_aug_rgb(
    tag: &str,
    img_base_rd: &str,
    h_in_r: &str,
    w_in_r: &str,
    out_w_r: &str,
    h_flip_r: &str,
    out_y_r: &str,
    out_x_r: &str,
    f_step_y: &str,
    f_base_y: &str,
    f_step_x: &str,
    f_base_x: &str,
    f_max_y: &str,
    f_max_x: &str,
    f_bri: &str,
    f_con: &str,
    f_sat: &str,
    f_sol: &str,
    out_r: &str,
    out_g: &str,
    out_b: &str,
    out: &mut String,
) {
    let half_hex = ptx_f32_hex(0.5);
    let zero_hex = ptx_f32_hex(0.0);
    let one_hex = ptx_f32_hex(1.0);
    let inv255 = ptx_f32_hex(1.0 / 255.0);
    let luma_r = ptx_f32_hex(0.2989);
    let luma_g = ptx_f32_hex(0.5870);
    let luma_b = ptx_f32_hex(0.1140);
    let mean_r = ptx_f32_hex(0.485);
    let mean_g = ptx_f32_hex(0.456);
    let mean_b = ptx_f32_hex(0.406);
    let istd_r = ptx_f32_hex(1.0 / 0.229);
    let istd_g = ptx_f32_hex(1.0 / 0.224);
    let istd_b = ptx_f32_hex(1.0 / 0.225);

    let _ = writeln!(out, "    sub.u32 %r40, {out_w_r}, 1;");
    let _ = writeln!(out, "    sub.u32 %r40, %r40, {out_x_r};");
    let _ = writeln!(out, "    setp.ne.u32 %p10, {h_flip_r}, 0;");
    let _ = writeln!(out, "    selp.u32 %r40, %r40, {out_x_r}, %p10;");

    // Zero divisions: y_src = out_y * step_y + base_y, x_src = eff_x * step_x + base_x!
    let _ = writeln!(out, "    cvt.rn.f32.u32 %ft0, {out_y_r};");
    let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft0, {f_step_y}, {f_base_y};");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %ft2, %r40;");
    let _ = writeln!(out, "    fma.rn.f32 %ft2, %ft2, {f_step_x}, {f_base_x};");

    let _ = writeln!(out, "    sub.u32 %r41, {h_in_r}, 1;");
    let _ = writeln!(out, "    sub.u32 %r42, {w_in_r}, 1;");
    let _ = writeln!(out, "    max.f32 %ft0, %ft0, {zero_hex};");
    let _ = writeln!(out, "    min.f32 %ft0, %ft0, {f_max_y};");
    let _ = writeln!(out, "    max.f32 %ft2, %ft2, {zero_hex};");
    let _ = writeln!(out, "    min.f32 %ft2, %ft2, {f_max_x};");

    let _ = writeln!(out, "    cvt.rmi.u32.f32 %r43, %ft0;");
    let _ = writeln!(out, "    cvt.rmi.u32.f32 %r44, %ft2;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %ft4, %r43;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %ft5, %r44;");
    let _ = writeln!(out, "    sub.f32 %ft4, %ft0, %ft4;");
    let _ = writeln!(out, "    sub.f32 %ft5, %ft2, %ft5;");
    let _ = writeln!(out, "    sub.f32 %ft6, {one_hex}, %ft4;");
    let _ = writeln!(out, "    sub.f32 %ft7, {one_hex}, %ft5;");
    let _ = writeln!(out, "    add.u32 %r45, %r43, 1;");
    let _ = writeln!(out, "    min.u32 %r45, %r45, %r41;");
    let _ = writeln!(out, "    add.u32 %r46, %r44, 1;");
    let _ = writeln!(out, "    min.u32 %r46, %r46, %r42;");

    let _ = writeln!(out, "    mul.lo.u32 %r47, %r43, {w_in_r};");
    let _ = writeln!(out, "    mul.lo.u32 %r48, %r45, {w_in_r};");
    for (idx, row_r, col_r) in [
        (20_u32, "%r47", "%r44"),
        (21, "%r47", "%r46"),
        (22, "%r48", "%r44"),
        (23, "%r48", "%r46"),
    ] {
        let _ = writeln!(out, "    add.u32 %r49, {row_r}, {col_r};");
        let _ = writeln!(out, "    mul.wide.u32 %rd{idx}, %r49, 3;");
        let _ = writeln!(out, "    add.u64 %rd{idx}, {img_base_rd}, %rd{idx};");
    }

    let _ = writeln!(out, "    mul.f32 %ft8, %ft6, %ft7;");
    let _ = writeln!(out, "    mul.f32 %ft9, %ft6, %ft5;");
    let _ = writeln!(out, "    mul.f32 %ft10, %ft4, %ft7;");
    let _ = writeln!(out, "    mul.f32 %ft11, %ft4, %ft5;");

    for (ch, dst) in [(0_u32, out_r), (1, out_g), (2, out_b)] {
        let _ = writeln!(out, "    ld.global.u8 %r49, [%rd20+{ch}];");
        let _ = writeln!(out, "    cvt.rn.f32.u32 %ft12, %r49;");
        let _ = writeln!(out, "    mul.f32 {dst}, %ft12, %ft8;");
        let _ = writeln!(out, "    ld.global.u8 %r49, [%rd21+{ch}];");
        let _ = writeln!(out, "    cvt.rn.f32.u32 %ft12, %r49;");
        let _ = writeln!(out, "    fma.rn.f32 {dst}, %ft12, %ft9, {dst};");
        let _ = writeln!(out, "    ld.global.u8 %r49, [%rd22+{ch}];");
        let _ = writeln!(out, "    cvt.rn.f32.u32 %ft12, %r49;");
        let _ = writeln!(out, "    fma.rn.f32 {dst}, %ft12, %ft10, {dst};");
        let _ = writeln!(out, "    ld.global.u8 %r49, [%rd23+{ch}];");
        let _ = writeln!(out, "    cvt.rn.f32.u32 %ft12, %r49;");
        let _ = writeln!(out, "    fma.rn.f32 {dst}, %ft12, %ft11, {dst};");
        let _ = writeln!(out, "    mul.f32 {dst}, {dst}, {inv255};");
        let _ = writeln!(out, "    mul.f32 {dst}, {dst}, {f_bri};");
        let _ = writeln!(out, "    max.f32 {dst}, {dst}, {zero_hex};");
        let _ = writeln!(out, "    min.f32 {dst}, {dst}, {one_hex};");
        let _ = writeln!(out, "    sub.f32 {dst}, {dst}, {half_hex};");
        let _ = writeln!(out, "    fma.rn.f32 {dst}, {dst}, {f_con}, {half_hex};");
        let _ = writeln!(out, "    max.f32 {dst}, {dst}, {zero_hex};");
        let _ = writeln!(out, "    min.f32 {dst}, {dst}, {one_hex};");
    }

    let _ = writeln!(out, "    mul.f32 %ft12, {out_r}, {luma_r};");
    let _ = writeln!(out, "    fma.rn.f32 %ft12, {out_g}, {luma_g}, %ft12;");
    let _ = writeln!(out, "    fma.rn.f32 %ft12, {out_b}, {luma_b}, %ft12;");
    for dst in [out_r, out_g, out_b] {
        let _ = writeln!(out, "    sub.f32 %ft13, {dst}, %ft12;");
        let _ = writeln!(out, "    fma.rn.f32 {dst}, %ft13, {f_sat}, %ft12;");
        let _ = writeln!(out, "    max.f32 {dst}, {dst}, {zero_hex};");
        let _ = writeln!(out, "    min.f32 {dst}, {dst}, {one_hex};");
    }

    let _ = writeln!(out, "    setp.gt.f32 %p11, {f_sol}, {zero_hex};");
    let _ = writeln!(out, "    @!%p11 bra L_SOL_SKIP_{tag};");
    for dst in [out_r, out_g, out_b] {
        let _ = writeln!(out, "    setp.ge.f32 %p12, {dst}, {f_sol};");
        let _ = writeln!(out, "    sub.f32 %ft13, {one_hex}, {dst};");
        let _ = writeln!(out, "    selp.f32 {dst}, %ft13, {dst}, %p12;");
    }
    let _ = writeln!(out, "L_SOL_SKIP_{tag}:");

    let _ = writeln!(out, "    sub.f32 {out_r}, {out_r}, {mean_r};");
    let _ = writeln!(out, "    mul.f32 {out_r}, {out_r}, {istd_r};");
    let _ = writeln!(out, "    sub.f32 {out_g}, {out_g}, {mean_g};");
    let _ = writeln!(out, "    mul.f32 {out_g}, {out_g}, {istd_g};");
    let _ = writeln!(out, "    sub.f32 {out_b}, {out_b}, {mean_b};");
    let _ = writeln!(out, "    mul.f32 {out_b}, {out_b}, {istd_b};");
}

/// Forward kernel: `strata_rt_vision_multicrop_patchify_fwd`.
///
/// **1 CTA = 16 patches** (`tile_map` uses `tile_patches = 16`, supports `patch_size <= 16` -> `K <= 768`):
/// - Samples every RGB pixel **EXACTLY ONCE** into `smem_a[24576]` (`24` XOR-swizzled `[16, 32]` half blocks).
/// - Sweeps ALL `d_block = 0, 64, 128, ..., D` (`4` warps owning `16_patches x 16_D` each -> `8` FP32 accs/thread!)
///   computing `Patch_emb[16, 64] = smem_a[16, K] @ W[K, 64]` purely on Tensor Cores!
///
/// Grid: `(N_tiles_16, 1, 1)`, Block: `(128, 1, 1)`. Total SRAM: `28,672 B` (`28.0 KiB` < `32 KiB`).
fn emit_vision_multicrop_patchify_fwd(target: PtxTarget, out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let half_hex = ptx_f32_hex(0.5);
    let two_hex = ptx_f32_hex(2.0);
    let neg_one_hex = ptx_f32_hex(-1.0);
    let sentinel_hex = ptx_f32_hex(-1000.0);

    let _ = writeln!(
        out,
        "// Strata M33 Zero-HBM 1-Sample-Per-Pixel Multi-Crop Aug + TC Patchify + iBOT Mask Fwd (target={})",
        target.sm_str()
    );
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_vision_multicrop_patchify_fwd("
    );
    let _ = writeln!(out, "    .param .u64 p_imgs_u8,");
    let _ = writeln!(out, "    .param .u64 p_crop_meta,");
    let _ = writeln!(out, "    .param .u64 p_crop_aug,");
    let _ = writeln!(out, "    .param .u64 p_tile_map,");
    let _ = writeln!(out, "    .param .u64 p_w_half,");
    let _ = writeln!(out, "    .param .u64 p_bias_f32,");
    let _ = writeln!(out, "    .param .u64 p_cls_f32,");
    let _ = writeln!(out, "    .param .u64 p_reg_f32,");
    let _ = writeln!(out, "    .param .u64 p_mask_tok_f32,");
    let _ = writeln!(out, "    .param .u64 p_mask_u8,");
    let _ = writeln!(out, "    .param .u64 p_out_f32,");
    let _ = writeln!(out, "    .param .u64 p_coords_f32,");
    let _ = writeln!(out, "    .param .u32 p_h_in,");
    let _ = writeln!(out, "    .param .u32 p_w_in,");
    let _ = writeln!(out, "    .param .u32 p_patch_size,");
    let _ = writeln!(out, "    .param .u32 p_d_model");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<16>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<60>;");
    let _ = writeln!(out, "    .reg .b32 %rb<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<32>;");
    let _ = writeln!(out, "    .reg .f32 %fa<8>;"); // 4 warps x [16_m x 16_n] = 2 m16n8 = 8 f32 accs!
    let _ = writeln!(out, "    .reg .f32 %fc<18>;");
    let _ = writeln!(out, "    .reg .f32 %ft<16>;");
    // 24 blocks of [16 rows x 32 halfs] XOR-swizzled = 24 * 1024 = 24,576 B!
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_a[24576];");
    // [32 K x 64 D] half XOR-swizzled = 4,096 B!
    let _ = writeln!(out, "    .shared .align 16 .b8 smem_b[4096];");
    let _ = writeln!(out);

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_imgs_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_crop_meta];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_crop_aug];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_tile_map];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_w_half];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_bias_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_cls_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd7, [p_reg_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd8, [p_mask_tok_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd9, [p_mask_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd10, [p_out_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd11, [p_coords_f32];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_h_in];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_w_in];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_patch_size];");
    let _ = writeln!(out, "    ld.param.u32 %r3, [p_d_model];");

    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;"); // tid 0..127
    let _ = writeln!(out, "    shr.u32 %r5, %r4, 5;"); // warp_id 0..3 (each owns 16 D-cols!)
    let _ = writeln!(out, "    and.b32 %r6, %r4, 31;"); // lane 0..31
    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;"); // tile_id

    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r10, 8;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd3, %rd12;");
    let _ = writeln!(out, "    ld.global.u32 %r11, [%rd12];"); // crop_idx
    let _ = writeln!(out, "    ld.global.u32 %r12, [%rd12+4];"); // patch_tile_idx (16 patches/tile)
    let _ = writeln!(out, "    shl.b32 %r13, %r12, 4;"); // patch_base = patch_tile_idx * 16

    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r11, 24;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd1, %rd12;");
    let _ = writeln!(out, "    ld.global.u32 %r14, [%rd12];"); // img_idx
    let _ = writeln!(out, "    ld.global.u32 %r15, [%rd12+4];"); // grid_h
    let _ = writeln!(out, "    ld.global.u32 %r16, [%rd12+8];"); // grid_w
    let _ = writeln!(out, "    ld.global.u32 %r17, [%rd12+12];"); // tok_offset
    let _ = writeln!(out, "    ld.global.u32 %r18, [%rd12+16];"); // num_regs
    let _ = writeln!(out, "    ld.global.u32 %r19, [%rd12+20];"); // h_flip

    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r11, 32;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd2, %rd12;");
    for j in 0_u32..8 {
        let _ = writeln!(out, "    ld.global.f32 %fc{j}, [%rd12+{}];", j * 4);
    }

    let _ = writeln!(out, "    mul.lo.u32 %r20, %r15, %r16;"); // n_patches
    let _ = writeln!(out, "    mul.lo.u32 %r21, %r15, %r2;"); // out_h
    let _ = writeln!(out, "    mul.lo.u32 %r22, %r16, %r2;"); // out_w
    let _ = writeln!(out, "    mul.lo.u32 %r23, %r2, %r2;"); // pix_per_patch = P*P
    let _ = writeln!(out, "    mul.lo.u32 %r24, %r23, 3;"); // k_patch = P*P*3
    let _ = writeln!(out, "    mul.lo.u32 %r25, %r0, %r1;");
    let _ = writeln!(out, "    mul.lo.u32 %r25, %r25, 3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r14, %r25;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd0, %rd13;"); // img_base

    // Write [CLS], R register tokens, and coords once when patch_tile_idx == 0!
    let _ = writeln!(out, "    setp.ne.u32 %p0, %r12, 0;");
    let _ = writeln!(out, "    @%p0 bra L_VP_PCOORDS;");
    let _ = writeln!(out, "    mov.u32 %r25, %r4;");
    let _ = writeln!(out, "L_VP_CLS_DLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r25, %r3;");
    let _ = writeln!(out, "    @%p1 bra L_VP_CLS_COORDS;");
    let _ = writeln!(out, "    mul.wide.u32 %rd14, %r25, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd6, %rd14;");
    let _ = writeln!(out, "    ld.global.f32 %ft0, [%rd15];");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r17, %r3;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd17, %r25;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd16, %rd17;");
    let _ = writeln!(out, "    shl.b64 %rd16, %rd16, 2;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd10, %rd16;");
    let _ = writeln!(out, "    st.global.f32 [%rd16], %ft0;");
    let _ = writeln!(out, "    mov.u32 %r26, 0;");
    let _ = writeln!(out, "L_VP_REG_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r26, %r18;");
    let _ = writeln!(out, "    @%p2 bra L_VP_CLS_NEXTD;");
    let _ = writeln!(out, "    mul.lo.u32 %r27, %r26, %r3;");
    let _ = writeln!(out, "    add.u32 %r27, %r27, %r25;");
    let _ = writeln!(out, "    mul.wide.u32 %rd15, %r27, 4;");
    let _ = writeln!(out, "    add.u64 %rd15, %rd7, %rd15;");
    let _ = writeln!(out, "    ld.global.f32 %ft0, [%rd15];");
    let _ = writeln!(out, "    add.u32 %r28, %r17, 1;");
    let _ = writeln!(out, "    add.u32 %r28, %r28, %r26;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r28, %r3;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd16, %rd17;");
    let _ = writeln!(out, "    shl.b64 %rd16, %rd16, 2;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd10, %rd16;");
    let _ = writeln!(out, "    st.global.f32 [%rd16], %ft0;");
    let _ = writeln!(out, "    add.u32 %r26, %r26, 1;");
    let _ = writeln!(out, "    bra L_VP_REG_LOOP;");
    let _ = writeln!(out, "L_VP_CLS_NEXTD:");
    let _ = writeln!(out, "    add.u32 %r25, %r25, 128;");
    let _ = writeln!(out, "    bra L_VP_CLS_DLOOP;");
    let _ = writeln!(out, "L_VP_CLS_COORDS:");
    let _ = writeln!(out, "    add.u32 %r28, %r18, 1;");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r4, %r28;");
    let _ = writeln!(out, "    @!%p1 bra L_VP_PCOORDS;");
    let _ = writeln!(out, "    add.u32 %r29, %r17, %r4;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r29, 8;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd11, %rd16;");
    let _ = writeln!(out, "    mov.f32 %ft0, {sentinel_hex};");
    let _ = writeln!(out, "    st.global.f32 [%rd16], %ft0;");
    let _ = writeln!(out, "    st.global.f32 [%rd16+4], %ft0;");

    // Emit normalized 2D coords for this tile's 16 patches
    let _ = writeln!(out, "L_VP_PCOORDS:");
    let _ = writeln!(out, "    setp.lt.u32 %p1, %r4, 16;");
    let _ = writeln!(out, "    @!%p1 bra L_VP_ZERO_A;");
    let _ = writeln!(out, "    add.u32 %r25, %r13, %r4;");
    let _ = writeln!(out, "    setp.lt.u32 %p2, %r25, %r20;");
    let _ = writeln!(out, "    @!%p2 bra L_VP_ZERO_A;");
    let _ = writeln!(out, "    div.u32 %r26, %r25, %r16;");
    let _ = writeln!(out, "    rem.u32 %r27, %r25, %r16;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %ft0, %r26;");
    let _ = writeln!(out, "    add.f32 %ft0, %ft0, {half_hex};");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %ft1, %r15;");
    let _ = writeln!(out, "    div.rn.f32 %ft0, %ft0, %ft1;");
    let _ = writeln!(out, "    fma.rn.f32 %ft0, %ft0, {two_hex}, {neg_one_hex};");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %ft2, %r27;");
    let _ = writeln!(out, "    add.f32 %ft2, %ft2, {half_hex};");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %ft3, %r16;");
    let _ = writeln!(out, "    div.rn.f32 %ft2, %ft2, %ft3;");
    let _ = writeln!(out, "    fma.rn.f32 %ft2, %ft2, {two_hex}, {neg_one_hex};");
    let _ = writeln!(out, "    add.u32 %r28, %r17, 1;");
    let _ = writeln!(out, "    add.u32 %r28, %r28, %r18;");
    let _ = writeln!(out, "    add.u32 %r28, %r28, %r25;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r28, 8;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd11, %rd16;");
    let _ = writeln!(out, "    st.global.f32 [%rd16], %ft0;");
    let _ = writeln!(out, "    st.global.f32 [%rd16+4], %ft2;");

    // ---- STEP 1: ZERO smem_a (for unaligned K_patch < 768) & SAMPLE EVERY RGB PIXEL EXACTLY ONCE! ----
    let _ = writeln!(out, "L_VP_ZERO_A:");
    let _ = writeln!(out, "    mov.u64 %rd18, smem_a;");
    let _ = writeln!(out, "    mov.u64 %rd19, smem_b;");
    let _ = writeln!(out, "    add.u32 %r26, %r24, 31;");
    let _ = writeln!(out, "    shr.u32 %r26, %r26, 5;"); // n_kblks = ceil(k_patch / 32)
    let _ = writeln!(out, "    shl.b32 %r27, %r26, 10;"); // used_smem_a_bytes = n_kblks * 1024
    let _ = writeln!(out, "    mov.b32 %rb0, 0;");
    let _ = writeln!(out, "    shl.b32 %r28, %r4, 4;"); // byte_off = tid * 16
    let _ = writeln!(out, "L_VP_ZA_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r28, %r27;");
    let _ = writeln!(out, "    @%p1 bra L_VP_SAMPLE_INIT;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd14, %r28;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd18, %rd14;");
    let _ = writeln!(
        out,
        "    st.shared.v4.b32 [%rd14], {{%rb0, %rb0, %rb0, %rb0}};"
    );
    let _ = writeln!(out, "    add.u32 %r28, %r28, 2048;");
    let _ = writeln!(out, "    bra L_VP_ZA_LOOP;");

    // Cooperative 1-sample-per-pixel loop with hoisted step/base + outer patch loop (0 inner divs for P=16!)
    let _ = writeln!(out, "L_VP_SAMPLE_INIT:");
    let _ = writeln!(out, "    bar.sync 0;");
    // Hoist step_y (%fc11), base_y (%fc12), step_x (%fc13), base_x (%fc14), max_y (%fc15), max_x (%fc16)
    let _ = writeln!(out, "    cvt.rn.f32.u32 %ft0, %r21;");
    let _ = writeln!(out, "    div.rn.f32 %fc11, %fc2, %ft0;");
    let _ = writeln!(out, "    fma.rn.f32 %fc12, %fc11, {half_hex}, %fc0;");
    let _ = writeln!(out, "    sub.f32 %fc12, %fc12, {half_hex};");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %ft0, %r22;");
    let _ = writeln!(out, "    div.rn.f32 %fc13, %fc3, %ft0;");
    let _ = writeln!(out, "    fma.rn.f32 %fc14, %fc13, {half_hex}, %fc1;");
    let _ = writeln!(out, "    sub.f32 %fc14, %fc14, {half_hex};");
    let _ = writeln!(out, "    sub.u32 %r28, %r0, 1;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %fc15, %r28;");
    let _ = writeln!(out, "    sub.u32 %r28, %r1, 1;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %fc16, %r28;");
    let _ = writeln!(out, "    setp.eq.u32 %p6, %r2, 16;"); // fast path for P=16 (zero div/rem!)

    let _ = writeln!(out, "    mov.u32 %r31, 0;"); // local_patch = 0..15
    let _ = writeln!(out, "L_VP_PATCH_OUTER:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r31, 16;");
    let _ = writeln!(out, "    @%p1 bra L_VP_SAMPLE_DONE;");
    let _ = writeln!(out, "    add.u32 %r33, %r13, %r31;"); // global patch_idx
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r33, %r20;");
    let _ = writeln!(out, "    @%p2 bra L_VP_SAMPLE_DONE;");
    let _ = writeln!(out, "    div.u32 %r58, %r33, %r16;"); // py (computed ONCE per patch!)
    let _ = writeln!(out, "    rem.u32 %r59, %r33, %r16;"); // px
    let _ = writeln!(out, "    mul.lo.u32 %r58, %r58, %r2;"); // patch_y0
    let _ = writeln!(out, "    mul.lo.u32 %r59, %r59, %r2;"); // patch_x0
    let _ = writeln!(out, "    and.b32 %r39, %r31, 3;"); // row & 3
    let _ = writeln!(out, "    mov.u32 %r32, %r4;"); // pix_in_patch = tid
    let _ = writeln!(out, "L_VP_PIX_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r32, %r23;");
    let _ = writeln!(out, "    @%p1 bra L_VP_PATCH_NEXT;");
    let _ = writeln!(out, "    @%p6 bra L_VP_P16;");
    let _ = writeln!(out, "    div.u32 %r36, %r32, %r2;");
    let _ = writeln!(out, "    rem.u32 %r37, %r32, %r2;");
    let _ = writeln!(out, "    bra L_VP_PDONE;");
    let _ = writeln!(out, "L_VP_P16:");
    let _ = writeln!(out, "    shr.u32 %r36, %r32, 4;");
    let _ = writeln!(out, "    and.b32 %r37, %r32, 15;");
    let _ = writeln!(out, "L_VP_PDONE:");
    let _ = writeln!(out, "    add.u32 %r34, %r58, %r36;"); // out_y
    let _ = writeln!(out, "    add.u32 %r35, %r59, %r37;"); // out_x
    emit_sample_aug_rgb(
        "F1", "%rd13", "%r0", "%r1", "%r22", "%r19", "%r34", "%r35", "%fc11", "%fc12", "%fc13",
        "%fc14", "%fc15", "%fc16", "%fc4", "%fc5", "%fc6", "%fc7", "%fc8", "%fc9", "%fc10", out,
    );
    // Write all 3 channels directly into XOR-swizzled smem_a[k_blk * 1024 + row*64 + swz_chunk*16 + elem*2]!
    let _ = writeln!(out, "    mul.lo.u32 %r38, %r32, 3;"); // k_base = pix * 3
    for (ch, f_src) in [(0_u32, "%fc8"), (1, "%fc9"), (2, "%fc10")] {
        if ch == 0 {
            let _ = writeln!(out, "    mov.u32 %r50, %r38;");
        } else {
            let _ = writeln!(out, "    add.u32 %r50, %r38, {ch};");
        }
        let _ = writeln!(out, "    shr.u32 %r51, %r50, 5;"); // k_blk
        let _ = writeln!(out, "    shr.u32 %r52, %r50, 3;");
        let _ = writeln!(out, "    and.b32 %r52, %r52, 3;"); // chunk (0..3)
        let _ = writeln!(out, "    xor.b32 %r52, %r52, %r39;"); // swz_chunk
        let _ = writeln!(out, "    and.b32 %r53, %r50, 7;"); // elem (0..7)
        let _ = writeln!(out, "    shl.b32 %r51, %r51, 10;");
        let _ = writeln!(out, "    shl.b32 %r54, %r31, 6;");
        let _ = writeln!(out, "    add.u32 %r51, %r51, %r54;");
        let _ = writeln!(out, "    shl.b32 %r52, %r52, 4;");
        let _ = writeln!(out, "    add.u32 %r51, %r51, %r52;");
        let _ = writeln!(out, "    shl.b32 %r53, %r53, 1;");
        let _ = writeln!(out, "    add.u32 %r51, %r51, %r53;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd14, %r51;");
        let _ = writeln!(out, "    add.u64 %rd14, %rd18, %rd14;");
        emit_cvt_f32_to_half_b16(target, "%rh0", f_src, "%r55", out);
        let _ = writeln!(out, "    st.shared.b16 [%rd14], %rh0;");
    }
    let _ = writeln!(out, "    add.u32 %r32, %r32, 128;");
    let _ = writeln!(out, "    bra L_VP_PIX_LOOP;");
    let _ = writeln!(out, "L_VP_PATCH_NEXT:");
    let _ = writeln!(out, "    add.u32 %r31, %r31, 1;");
    let _ = writeln!(out, "    bra L_VP_PATCH_OUTER;");
    let _ = writeln!(out, "L_VP_SAMPLE_DONE:");
    let _ = writeln!(out, "    bar.sync 0;");

    // ---- STEP 2: SWEEP ALL d_block = 0, 64, 128, ..., D PURELY ON TENSOR CORES (ZERO PIXEL RE-SAMPLING!) ----
    // Precompute A ldmatrix.x4 base pointers within a 1024B [16, 32] block (%rd27 = k0..15, %rd28 = k16..31)
    let _ = writeln!(out, "    and.b32 %r31, %r6, 15;"); // row 0..15
    let _ = writeln!(out, "    shr.u32 %r32, %r6, 4;"); // k_half 0..1
    let _ = writeln!(out, "    and.b32 %r33, %r31, 3;");
    let _ = writeln!(out, "    xor.b32 %r34, %r32, %r33;");
    let _ = writeln!(out, "    shl.b32 %r35, %r31, 6;");
    let _ = writeln!(out, "    shl.b32 %r34, %r34, 4;");
    let _ = writeln!(out, "    add.u32 %r34, %r35, %r34;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd27, %r34;");
    let _ = writeln!(out, "    add.u64 %rd27, %rd18, %rd27;");
    let _ = writeln!(out, "    add.u32 %r32, %r32, 2;");
    let _ = writeln!(out, "    xor.b32 %r34, %r32, %r33;");
    let _ = writeln!(out, "    shl.b32 %r34, %r34, 4;");
    let _ = writeln!(out, "    add.u32 %r34, %r35, %r34;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd28, %r34;");
    let _ = writeln!(out, "    add.u64 %rd28, %rd18, %rd28;");

    // B ldmatrix.x4.trans base pointer (%rd29): each of 4 warps owns 16 D-cols (2 chunks = warp*2 + ...)
    // Wait: ldmatrix.x4.trans loads 4 matrices of 8x8 -> lanes 0..7=k0..7 c0, 8..15=k0..7 c1, 16..23=k8..15 c0, 24..31=k8..15 c1!
    // One ldmatrix.x4.trans covers ALL 16 K-rows x 16 D-cols for this warp in ONE instruction!
    let _ = writeln!(out, "    and.b32 %r31, %r6, 7;"); // k_in_8 (0..7)
    let _ = writeln!(out, "    shr.u32 %r32, %r6, 4;"); // k_hi8 (0..1)
    let _ = writeln!(out, "    shl.b32 %r32, %r32, 3;");
    let _ = writeln!(out, "    add.u32 %r31, %r31, %r32;"); // k_row (0..15)
    let _ = writeln!(out, "    shr.u32 %r32, %r6, 3;");
    let _ = writeln!(out, "    and.b32 %r32, %r32, 1;"); // c_sub (0..1)
    let _ = writeln!(out, "    shl.b32 %r33, %r5, 1;");
    let _ = writeln!(out, "    add.u32 %r32, %r33, %r32;"); // chunk = warp_id*2 + c_sub (0..7)
    let _ = writeln!(out, "    and.b32 %r33, %r31, 7;");
    let _ = writeln!(out, "    xor.b32 %r32, %r32, %r33;");
    let _ = writeln!(out, "    shl.b32 %r31, %r31, 7;");
    let _ = writeln!(out, "    shl.b32 %r32, %r32, 4;");
    let _ = writeln!(out, "    add.u32 %r31, %r31, %r32;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd29, %r31;");
    let _ = writeln!(out, "    add.u64 %rd29, %rd19, %rd29;");

    // tok_patch_base = tok_offset + 1 + num_regs (%r36)
    let _ = writeln!(out, "    add.u32 %r36, %r17, 1;");
    let _ = writeln!(out, "    add.u32 %r36, %r36, %r18;");

    // Outer loop over d_block = 0, 64, 128, ... < D (%r9)
    let _ = writeln!(out, "    mov.u32 %r9, 0;");
    let _ = writeln!(out, "L_VP_DLOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r9, %r3;");
    let _ = writeln!(out, "    @%p1 bra L_VP_EXIT;");

    for i in 0_u32..8 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, {zero_hex};");
    }

    // Inner K-block loop (`%r37` = k_blk = 0..n_kblks)
    let _ = writeln!(out, "    mov.u32 %r37, 0;");
    let _ = writeln!(out, "L_VP_KBLK:");
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r37, %r26;");
    let _ = writeln!(out, "    @%p2 bra L_VP_DEPIL;");

    // Load W[k_blk*32..+32, d_block..+64] into XOR-swizzled smem_b[4096]
    let _ = writeln!(out, "    shl.b32 %r38, %r37, 5;"); // k_base = k_blk * 32
    let _ = writeln!(out, "    shr.u32 %r50, %r4, 3;"); // k_off0 (0..15)
    let _ = writeln!(out, "    and.b32 %r51, %r4, 7;"); // n_chunk (0..7)
    let _ = writeln!(out, "    shl.b32 %r52, %r51, 3;");
    let _ = writeln!(out, "    add.u32 %r52, %r9, %r52;"); // d_col
    for pass in 0_u32..2 {
        let k_add = pass * 16;
        let _ = writeln!(out, "    add.u32 %r53, %r50, {k_add};");
        let _ = writeln!(out, "    and.b32 %r54, %r53, 7;");
        let _ = writeln!(out, "    xor.b32 %r54, %r51, %r54;");
        let _ = writeln!(out, "    shl.b32 %r55, %r53, 7;");
        let _ = writeln!(out, "    shl.b32 %r54, %r54, 4;");
        let _ = writeln!(out, "    add.u32 %r55, %r55, %r54;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd24, %r55;");
        let _ = writeln!(out, "    add.u64 %rd24, %rd19, %rd24;");

        let _ = writeln!(out, "    add.u32 %r53, %r38, %r53;"); // global_k
        let _ = writeln!(out, "    setp.lt.u32 %p3, %r53, %r24;");
        let _ = writeln!(out, "    setp.lt.u32 %p4, %r52, %r3;");
        let _ = writeln!(out, "    and.pred %p3, %p3, %p4;");
        let _ = writeln!(out, "    @!%p3 bra L_VP_BZ_{pass};");
        let _ = writeln!(out, "    mul.wide.u32 %rd25, %r53, %r3;");
        let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r52;");
        let _ = writeln!(out, "    add.u64 %rd25, %rd25, %rd20;");
        let _ = writeln!(out, "    shl.b64 %rd25, %rd25, 1;");
        let _ = writeln!(out, "    add.u64 %rd25, %rd4, %rd25;");
        let _ = writeln!(
            out,
            "    ld.global.v4.b32 {{%rb0, %rb1, %rb2, %rb3}}, [%rd25];"
        );
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd24], {{%rb0, %rb1, %rb2, %rb3}};"
        );
        let _ = writeln!(out, "    bra L_VP_BOK_{pass};");
        let _ = writeln!(out, "L_VP_BZ_{pass}:");
        let _ = writeln!(out, "    mov.b32 %rb0, 0;");
        let _ = writeln!(
            out,
            "    st.shared.v4.b32 [%rd24], {{%rb0, %rb0, %rb0, %rb0}};"
        );
        let _ = writeln!(out, "L_VP_BOK_{pass}:");
    }
    let _ = writeln!(out, "    bar.sync 0;");

    // Read A from smem_a + k_blk * 1024 and B from smem_b -> 2x K16 Tensor Core MMAs!
    let _ = writeln!(out, "    shl.b32 %r50, %r37, 10;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd24, %r50;");
    for k16 in 0_u32..2 {
        let rd_a = 27 + k16;
        let b_off = k16 * 2048;
        let _ = writeln!(out, "    add.u64 %rd25, %rd{rd_a}, %rd24;");
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb4, %rb5, %rb6, %rb7}}, [%rd25];"
        );
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%rb8, %rb9, %rb10, %rb11}}, [%rd29+{b_off}];"
        );
        // %rb8=n0_k0, %rb9=n1_k0, %rb10=n0_k1, %rb11=n1_k1!
        emit_mma_k16(
            target, "%fa0", "%fa1", "%fa2", "%fa3", "%rb4", "%rb5", "%rb6", "%rb7", "%rb8",
            "%rb10", out,
        );
        emit_mma_k16(
            target, "%fa4", "%fa5", "%fa6", "%fa7", "%rb4", "%rb5", "%rb6", "%rb7", "%rb9",
            "%rb11", out,
        );
    }
    let _ = writeln!(out, "    bar.sync 0;");
    let _ = writeln!(out, "    add.u32 %r37, %r37, 1;");
    let _ = writeln!(out, "    bra L_VP_KBLK;");

    // Epilogue for this d_block: + bias, iBOT mask substitute, store out_f32!
    let _ = writeln!(out, "L_VP_DEPIL:");
    let _ = writeln!(out, "    shr.u32 %r50, %r6, 2;"); // group 0..7
    let _ = writeln!(out, "    and.b32 %r51, %r6, 3;"); // t_in_grp 0..3
    let _ = writeln!(out, "    shl.b32 %r52, %r5, 4;"); // warp_id * 16
    let _ = writeln!(out, "    add.u32 %r52, %r9, %r52;");
    let _ = writeln!(out, "    shl.b32 %r53, %r51, 1;");
    let _ = writeln!(out, "    add.u32 %r52, %r52, %r53;"); // base_d

    for n_sub in 0_u32..2 {
        let d0 = n_sub * 4;
        let col_add = n_sub * 8;
        for hr in 0_u32..2 {
            let row_add = hr * 8;
            let fa = d0 + hr * 2;
            let fb = fa + 1;
            let tag = format!("N{n_sub}_H{hr}");
            let _ = writeln!(out, "    add.u32 %r54, %r50, {row_add};");
            let _ = writeln!(out, "    add.u32 %r54, %r13, %r54;"); // patch_idx
            let _ = writeln!(out, "    setp.lt.u32 %p3, %r54, %r20;");
            let _ = writeln!(out, "    @!%p3 bra L_VP_ST_{tag};");
            let _ = writeln!(out, "    add.u32 %r55, %r52, {col_add};"); // d_col
            let _ = writeln!(out, "    setp.lt.u32 %p4, %r55, %r3;");
            let _ = writeln!(out, "    @!%p4 bra L_VP_ST_{tag};");
            let _ = writeln!(out, "    add.u32 %r56, %r36, %r54;"); // tok_idx
            let _ = writeln!(out, "    cvt.u64.u32 %rd20, %r56;");
            let _ = writeln!(out, "    add.u64 %rd20, %rd9, %rd20;");
            let _ = writeln!(out, "    ld.global.u8 %r57, [%rd20];");
            let _ = writeln!(out, "    setp.ne.u32 %p5, %r57, 0;");
            let _ = writeln!(out, "    mul.wide.u32 %rd21, %r55, 4;");
            let _ = writeln!(out, "    add.u64 %rd22, %rd5, %rd21;");
            let _ = writeln!(out, "    ld.global.v2.f32 {{%ft0, %ft1}}, [%rd22];");
            let _ = writeln!(out, "    add.f32 %fa{fa}, %fa{fa}, %ft0;");
            let _ = writeln!(out, "    add.f32 %fa{fb}, %fa{fb}, %ft1;");
            let _ = writeln!(out, "    @!%p5 bra L_VP_NM_{tag};");
            let _ = writeln!(out, "    add.u64 %rd22, %rd8, %rd21;");
            let _ = writeln!(out, "    ld.global.v2.f32 {{%fa{fa}, %fa{fb}}}, [%rd22];");
            let _ = writeln!(out, "L_VP_NM_{tag}:");
            let _ = writeln!(out, "    mul.wide.u32 %rd23, %r56, %r3;");
            let _ = writeln!(out, "    cvt.u64.u32 %rd24, %r55;");
            let _ = writeln!(out, "    add.u64 %rd23, %rd23, %rd24;");
            let _ = writeln!(out, "    shl.b64 %rd23, %rd23, 2;");
            let _ = writeln!(out, "    add.u64 %rd23, %rd10, %rd23;");
            let _ = writeln!(out, "    st.global.v2.f32 [%rd23], {{%fa{fa}, %fa{fb}}};");
            let _ = writeln!(out, "L_VP_ST_{tag}:");
        }
    }
    let _ = writeln!(out, "    add.u32 %r9, %r9, 64;");
    let _ = writeln!(out, "    bra L_VP_DLOOP;");

    let _ = writeln!(out, "L_VP_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Backward Crop-Parallel Token-Parameter Reduction: `strata_rt_vision_patchify_bwd_tokens`.
/// Grid: `(ceil(D / 128), N_crops, 1)`, Block: `(128, 1, 1)` — saturates ALL SMs (1 CTA per crop!).
/// Caller pre-zeros `dbias`, `dcls`, `dreg`, `dmask`; each CTA reduces 1 crop and issues 1 atomic add.
fn emit_vision_patchify_bwd_tokens(out: &mut String) {
    let zero_hex = ptx_f32_hex(0.0);
    let _ = writeln!(out, ".visible .entry strata_rt_vision_patchify_bwd_tokens(");
    let _ = writeln!(out, "    .param .u64 p_dtok_f32,");
    let _ = writeln!(out, "    .param .u64 p_crop_meta,");
    let _ = writeln!(out, "    .param .u64 p_mask_u8,");
    let _ = writeln!(out, "    .param .u64 p_dbias_f32,");
    let _ = writeln!(out, "    .param .u64 p_dcls_f32,");
    let _ = writeln!(out, "    .param .u64 p_dreg_f32,");
    let _ = writeln!(out, "    .param .u64 p_dmask_f32,");
    let _ = writeln!(out, "    .param .u32 p_n_crops,");
    let _ = writeln!(out, "    .param .u32 p_num_regs,");
    let _ = writeln!(out, "    .param .u32 p_d_model");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<5>;");
    let _ = writeln!(out, "    .reg .u32 %r<16>;");
    let _ = writeln!(out, "    .reg .u64 %rd<16>;");
    let _ = writeln!(out, "    .reg .f32 %f<10>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_dtok_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_crop_meta];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_mask_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_dbias_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_dcls_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_dreg_f32];");
    let _ = writeln!(out, "    ld.param.u64 %rd6, [p_dmask_f32];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_n_crops];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_num_regs];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_d_model];");

    let _ = writeln!(out, "    mov.u32 %r3, %ctaid.x;");
    let _ = writeln!(out, "    mov.u32 %r4, %ntid.x;");
    let _ = writeln!(out, "    mov.u32 %r5, %tid.x;");
    let _ = writeln!(out, "    mad.lo.u32 %r3, %r3, %r4, %r5;");
    let _ = writeln!(out, "    mov.u32 %r6, %ctaid.y;"); // crop_idx
    let _ = writeln!(out, "    setp.ge.u32 %p0, %r3, %r2;");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r6, %r0;");
    let _ = writeln!(out, "    or.pred %p0, %p0, %p1;");
    let _ = writeln!(out, "    @%p0 bra L_VBT_EXIT;");

    for i in 0_u32..8 {
        let _ = writeln!(out, "    mov.f32 %f{i}, {zero_hex};");
    }
    let _ = writeln!(out, "    cvt.u64.u32 %rd7, %r3;");
    let _ = writeln!(out, "    shl.b64 %rd7, %rd7, 2;");
    let _ = writeln!(out, "    mul.wide.u32 %rd8, %r2, 4;");

    let _ = writeln!(out, "    mul.wide.u32 %rd9, %r6, 24;");
    let _ = writeln!(out, "    add.u64 %rd9, %rd1, %rd9;");
    let _ = writeln!(out, "    ld.global.u32 %r7, [%rd9+4];");
    let _ = writeln!(out, "    ld.global.u32 %r8, [%rd9+8];");
    let _ = writeln!(out, "    ld.global.u32 %r9, [%rd9+12];");
    let _ = writeln!(out, "    mul.lo.u32 %r10, %r7, %r8;");

    let _ = writeln!(out, "    mul.wide.u32 %rd10, %r9, %r2;");
    let _ = writeln!(out, "    shl.b64 %rd10, %rd10, 2;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd7;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd0, %rd10;");
    let _ = writeln!(out, "    ld.global.f32 %f0, [%rd10];");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd8;");

    for rr in 0_u32..4 {
        let f_reg = 4 + rr;
        let _ = writeln!(out, "    setp.lt.u32 %p1, {rr}, %r1;");
        let _ = writeln!(out, "    @!%p1 bra L_VBT_NOREG_{rr};");
        let _ = writeln!(out, "    ld.global.f32 %f{f_reg}, [%rd10];");
        let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd8;");
        let _ = writeln!(out, "L_VBT_NOREG_{rr}:");
    }

    let _ = writeln!(out, "    add.u32 %r11, %r9, 1;");
    let _ = writeln!(out, "    add.u32 %r11, %r11, %r1;");
    let _ = writeln!(out, "    mov.u32 %r12, 0;");
    let _ = writeln!(out, "L_VBT_PATCH:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r12, %r10;");
    let _ = writeln!(out, "    @%p1 bra L_VBT_STORE;");
    let _ = writeln!(out, "    add.u32 %r13, %r11, %r12;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd11, %r13;");
    let _ = writeln!(out, "    add.u64 %rd11, %rd2, %rd11;");
    let _ = writeln!(out, "    ld.global.u8 %r14, [%rd11];");
    let _ = writeln!(out, "    setp.ne.u32 %p2, %r14, 0;");
    let _ = writeln!(out, "    ld.global.f32 %f8, [%rd10];");
    let _ = writeln!(out, "    @%p2 add.f32 %f2, %f2, %f8;");
    let _ = writeln!(out, "    @!%p2 add.f32 %f1, %f1, %f8;");
    let _ = writeln!(out, "    add.u64 %rd10, %rd10, %rd8;");
    let _ = writeln!(out, "    add.u32 %r12, %r12, 1;");
    let _ = writeln!(out, "    bra L_VBT_PATCH;");

    let _ = writeln!(out, "L_VBT_STORE:");
    let _ = writeln!(out, "    add.u64 %rd12, %rd3, %rd7;");
    let _ = writeln!(out, "    atom.global.add.f32 %f9, [%rd12], %f1;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd4, %rd7;");
    let _ = writeln!(out, "    atom.global.add.f32 %f9, [%rd12], %f0;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd6, %rd7;");
    let _ = writeln!(out, "    atom.global.add.f32 %f9, [%rd12], %f2;");
    for rr in 0_u32..4 {
        let f_reg = 4 + rr;
        let _ = writeln!(out, "    setp.lt.u32 %p1, {rr}, %r1;");
        let _ = writeln!(out, "    @!%p1 bra L_VBT_ST_NR_{rr};");
        let _ = writeln!(out, "    mul.lo.u32 %r14, {rr}, %r2;");
        let _ = writeln!(out, "    add.u32 %r14, %r14, %r3;");
        let _ = writeln!(out, "    mul.wide.u32 %rd12, %r14, 4;");
        let _ = writeln!(out, "    add.u64 %rd12, %rd5, %rd12;");
        let _ = writeln!(out, "    atom.global.add.f32 %f9, [%rd12], %f{f_reg};");
        let _ = writeln!(out, "L_VBT_ST_NR_{rr}:");
    }
    let _ = writeln!(out, "L_VBT_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
}

/// Backward 1-Sample-Per-Pixel Unmasked Patch Extractor: `strata_rt_vision_patchify_bwd_extract`.
///
/// Recomputes each unmasked patch pixel **EXACTLY ONCE** into a transient `[TotalTokens, K_patch]`
/// half tensor (caller pre-zeros buffer so `[CLS]`, register, and masked rows stay 0!) in `< 0.3 ms`,
/// feeding a single Tensor Core GEMM `dW = X^T @ dY` with ZERO resized RGB image materialization!
/// Grid: `(N_tiles_16, 1, 1)`, Block: `(128, 1, 1)`.
fn emit_vision_patchify_bwd_extract(target: PtxTarget, out: &mut String) {
    let half_hex = ptx_f32_hex(0.5);
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_vision_patchify_bwd_extract("
    );
    let _ = writeln!(out, "    .param .u64 p_imgs_u8,");
    let _ = writeln!(out, "    .param .u64 p_crop_meta,");
    let _ = writeln!(out, "    .param .u64 p_crop_aug,");
    let _ = writeln!(out, "    .param .u64 p_tile_map,");
    let _ = writeln!(out, "    .param .u64 p_mask_u8,");
    let _ = writeln!(out, "    .param .u64 p_x_half,");
    let _ = writeln!(out, "    .param .u32 p_h_in,");
    let _ = writeln!(out, "    .param .u32 p_w_in,");
    let _ = writeln!(out, "    .param .u32 p_patch_size");
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "    .reg .pred %p<16>;");
    let _ = writeln!(out, "    .reg .b16 %rh<4>;");
    let _ = writeln!(out, "    .reg .u32 %r<60>;");
    let _ = writeln!(out, "    .reg .u64 %rd<28>;");
    let _ = writeln!(out, "    .reg .f32 %fc<18>;");
    let _ = writeln!(out, "    .reg .f32 %ft<14>;");

    let _ = writeln!(out, "    ld.param.u64 %rd0, [p_imgs_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd1, [p_crop_meta];");
    let _ = writeln!(out, "    ld.param.u64 %rd2, [p_crop_aug];");
    let _ = writeln!(out, "    ld.param.u64 %rd3, [p_tile_map];");
    let _ = writeln!(out, "    ld.param.u64 %rd4, [p_mask_u8];");
    let _ = writeln!(out, "    ld.param.u64 %rd5, [p_x_half];");
    let _ = writeln!(out, "    ld.param.u32 %r0, [p_h_in];");
    let _ = writeln!(out, "    ld.param.u32 %r1, [p_w_in];");
    let _ = writeln!(out, "    ld.param.u32 %r2, [p_patch_size];");

    let _ = writeln!(out, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(out, "    mov.u32 %r10, %ctaid.x;");
    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r10, 8;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd3, %rd12;");
    let _ = writeln!(out, "    ld.global.u32 %r11, [%rd12];");
    let _ = writeln!(out, "    ld.global.u32 %r12, [%rd12+4];");
    let _ = writeln!(out, "    shl.b32 %r13, %r12, 4;"); // patch_base

    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r11, 24;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd1, %rd12;");
    let _ = writeln!(out, "    ld.global.u32 %r14, [%rd12];"); // img_idx
    let _ = writeln!(out, "    ld.global.u32 %r15, [%rd12+4];"); // grid_h
    let _ = writeln!(out, "    ld.global.u32 %r16, [%rd12+8];"); // grid_w
    let _ = writeln!(out, "    ld.global.u32 %r17, [%rd12+12];"); // tok_offset
    let _ = writeln!(out, "    ld.global.u32 %r18, [%rd12+16];"); // num_regs
    let _ = writeln!(out, "    ld.global.u32 %r19, [%rd12+20];"); // h_flip

    let _ = writeln!(out, "    mul.wide.u32 %rd12, %r11, 32;");
    let _ = writeln!(out, "    add.u64 %rd12, %rd2, %rd12;");
    for j in 0_u32..8 {
        let _ = writeln!(out, "    ld.global.f32 %fc{j}, [%rd12+{}];", j * 4);
    }

    let _ = writeln!(out, "    mul.lo.u32 %r20, %r15, %r16;"); // n_patches
    let _ = writeln!(out, "    mul.lo.u32 %r21, %r15, %r2;"); // out_h
    let _ = writeln!(out, "    mul.lo.u32 %r22, %r16, %r2;"); // out_w
    let _ = writeln!(out, "    mul.lo.u32 %r23, %r2, %r2;"); // pix_per_patch
    let _ = writeln!(out, "    mul.lo.u32 %r24, %r23, 3;"); // k_patch
    let _ = writeln!(out, "    add.u32 %r25, %r17, 1;");
    let _ = writeln!(out, "    add.u32 %r25, %r25, %r18;"); // tok_patch_base
    let _ = writeln!(out, "    mul.lo.u32 %r26, %r0, %r1;");
    let _ = writeln!(out, "    mul.lo.u32 %r26, %r26, 3;");
    let _ = writeln!(out, "    mul.wide.u32 %rd13, %r14, %r26;");
    let _ = writeln!(out, "    add.u64 %rd13, %rd0, %rd13;"); // img_base

    // Hoist step/base + max_y/x ONCE per CTA!
    let _ = writeln!(out, "    cvt.rn.f32.u32 %ft0, %r21;");
    let _ = writeln!(out, "    div.rn.f32 %fc11, %fc2, %ft0;");
    let _ = writeln!(out, "    fma.rn.f32 %fc12, %fc11, {half_hex}, %fc0;");
    let _ = writeln!(out, "    sub.f32 %fc12, %fc12, {half_hex};");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %ft0, %r22;");
    let _ = writeln!(out, "    div.rn.f32 %fc13, %fc3, %ft0;");
    let _ = writeln!(out, "    fma.rn.f32 %fc14, %fc13, {half_hex}, %fc1;");
    let _ = writeln!(out, "    sub.f32 %fc14, %fc14, {half_hex};");
    let _ = writeln!(out, "    sub.u32 %r28, %r0, 1;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %fc15, %r28;");
    let _ = writeln!(out, "    sub.u32 %r28, %r1, 1;");
    let _ = writeln!(out, "    cvt.rn.f32.u32 %fc16, %r28;");
    let _ = writeln!(out, "    setp.eq.u32 %p6, %r2, 16;");

    let _ = writeln!(out, "    mov.u32 %r31, 0;"); // local_patch = 0..15
    let _ = writeln!(out, "L_VBE_POUTER:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r31, 16;");
    let _ = writeln!(out, "    @%p1 bra L_VBE_EXIT;");
    let _ = writeln!(out, "    add.u32 %r33, %r13, %r31;"); // patch_idx
    let _ = writeln!(out, "    setp.ge.u32 %p2, %r33, %r20;");
    let _ = writeln!(out, "    @%p2 bra L_VBE_EXIT;");
    let _ = writeln!(out, "    add.u32 %r38, %r25, %r33;"); // tok_idx
    let _ = writeln!(out, "    cvt.u64.u32 %rd14, %r38;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd4, %rd14;");
    let _ = writeln!(out, "    ld.global.u8 %r39, [%rd14];");
    let _ = writeln!(out, "    setp.ne.u32 %p3, %r39, 0;");
    let _ = writeln!(out, "    @%p3 bra L_VBE_PNEXT;"); // skip ENTIRE masked patch in 1 check!
    let _ = writeln!(out, "    div.u32 %r58, %r33, %r16;");
    let _ = writeln!(out, "    rem.u32 %r59, %r33, %r16;");
    let _ = writeln!(out, "    mul.lo.u32 %r58, %r58, %r2;");
    let _ = writeln!(out, "    mul.lo.u32 %r59, %r59, %r2;");
    let _ = writeln!(out, "    mul.wide.u32 %rd16, %r38, %r24;");
    let _ = writeln!(out, "    shl.b64 %rd16, %rd16, 1;");
    let _ = writeln!(out, "    add.u64 %rd16, %rd5, %rd16;"); // row_base_ptr
    let _ = writeln!(out, "    mov.u32 %r32, %r4;");
    let _ = writeln!(out, "L_VBE_LOOP:");
    let _ = writeln!(out, "    setp.ge.u32 %p1, %r32, %r23;");
    let _ = writeln!(out, "    @%p1 bra L_VBE_PNEXT;");
    let _ = writeln!(out, "    @%p6 bra L_VBE_P16;");
    let _ = writeln!(out, "    div.u32 %r36, %r32, %r2;");
    let _ = writeln!(out, "    rem.u32 %r37, %r32, %r2;");
    let _ = writeln!(out, "    bra L_VBE_PDONE;");
    let _ = writeln!(out, "L_VBE_P16:");
    let _ = writeln!(out, "    shr.u32 %r36, %r32, 4;");
    let _ = writeln!(out, "    and.b32 %r37, %r32, 15;");
    let _ = writeln!(out, "L_VBE_PDONE:");
    let _ = writeln!(out, "    add.u32 %r34, %r58, %r36;");
    let _ = writeln!(out, "    add.u32 %r35, %r59, %r37;");
    emit_sample_aug_rgb(
        "EX", "%rd13", "%r0", "%r1", "%r22", "%r19", "%r34", "%r35", "%fc11", "%fc12", "%fc13",
        "%fc14", "%fc15", "%fc16", "%fc4", "%fc5", "%fc6", "%fc7", "%fc8", "%fc9", "%fc10", out,
    );
    let _ = writeln!(out, "    mul.lo.u32 %r50, %r32, 6;");
    let _ = writeln!(out, "    cvt.u64.u32 %rd14, %r50;");
    let _ = writeln!(out, "    add.u64 %rd14, %rd16, %rd14;");
    for (ch, f_src) in [(0_u32, "%fc8"), (1, "%fc9"), (2, "%fc10")] {
        emit_cvt_f32_to_half_b16(target, "%rh0", f_src, "%r55", out);
        let _ = writeln!(out, "    st.global.b16 [%rd14+{}], %rh0;", ch * 2);
    }
    let _ = writeln!(out, "    add.u32 %r32, %r32, 128;");
    let _ = writeln!(out, "    bra L_VBE_LOOP;");
    let _ = writeln!(out, "L_VBE_PNEXT:");
    let _ = writeln!(out, "    add.u32 %r31, %r31, 1;");
    let _ = writeln!(out, "    bra L_VBE_POUTER;");
    let _ = writeln!(out, "L_VBE_EXIT:");
    let _ = writeln!(out, "    ret;");
    let _ = writeln!(out, "}}");
    let _ = emit_pack_half2;
}
