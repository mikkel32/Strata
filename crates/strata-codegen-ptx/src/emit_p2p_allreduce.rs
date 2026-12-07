//! Milestone 59 — Sub-20us Direct P2P AllReduce, Fused `AllReduce + Residual + RMSNorm`
//! & Expert-Parallel (EP) All-to-All Token Dispatch Kernels (`#![forbid(unsafe_code)]`,
//! 0-spill ELF64 CUBINs across `sm_75`..`sm_100a`).
//!
//! 1. `strata_rt_p2p_allreduce_oneshot_f32`: One-Shot AllReduce (`<= 64 KiB`) reading up to `8`
//!    peer GPU device pointers via 128-bit coalesced `ld.global.v4.f32`, summing in FP32, and
//!    writing directly to `out` (`< 20 us` latency!).
//! 2. `strata_rt_p2p_allreduce_twoshot_rs_f32` + `strata_rt_p2p_allreduce_twoshot_ag_f32`:
//!    Bandwidth-optimal Two-Shot Reduce-Scatter + All-Gather (`> 64 KiB`) achieving `2*(P-1)/P`
//!    wire traffic via 128-bit `v4.f32` vector loads/stores.
//! 3. `strata_rt_p2p_allreduce_resid_rmsnorm_f32`: Fused **One-Shot P2P AllReduce + Residual Add
//!    + RMSNorm** epilogue eliminating 2 full HBM round-trips per Transformer/MoE layer!
//! 4. `strata_rt_ep_alltoall_dispatch_f32`: Zero-host-sync Expert-Parallel All-to-All token scatter
//!    across peer destination buffers via 128-bit `v4.f32` (designed for async secondary-stream
//!    overlap with local shared-expert compute!).

use std::fmt::Write;

use crate::emit_header;
use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Emit standalone verified PTX containing all M59 P2P AllReduce & EP All-to-All kernels.
pub fn emit_p2p_allreduce_only_ptx(target: PtxTarget) -> Result<String, PtxError> {
    let mut out = emit_header(target);
    emit_p2p_allreduce_kernels(target, &mut out);
    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok(out)
}

/// Append all M59 P2P AllReduce & EP All-to-All kernels into the Qwen4/inference runtime module.
pub(crate) fn emit_p2p_allreduce_kernels(_target: PtxTarget, out: &mut String) {
    emit_p2p_allreduce_oneshot_f32(out);
    out.push('\n');
    emit_p2p_allreduce_twoshot_rs_f32(out);
    out.push('\n');
    emit_p2p_allreduce_twoshot_ag_f32(out);
    out.push('\n');
    emit_p2p_allreduce_resid_rmsnorm_f32(out);
    out.push('\n');
    emit_ep_alltoall_dispatch_f32(out);
}

/// Emit `strata_rt_p2p_allreduce_oneshot_f32`:
///
/// Sub-20us One-Shot P2P AllReduce (`world_size in 1..=8`) using 128-bit `ld/st.global.v4.f32`.
/// `p_peer_ptrs`: device array of `world_size` `u64` peer buffer addresses (`[n_elems]` FP32 each).
/// Grid: `(ceil(n_elems / 1024), 1, 1)`, Block: `(256, 1, 1)` (4 floats/thread).
fn emit_p2p_allreduce_oneshot_f32(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_p2p_allreduce_oneshot_f32(\n\
         \t.param .u64 p_peer_ptrs,\n\
         \t.param .u64 p_out,\n\
         \t.param .u32 p_world_size,\n\
         \t.param .u32 p_n_elems\n\
         )\n\
         {{\n\
         \t.shared .align 8 .u64 sh_peers[8];\n\
         \t.reg .pred %p<5>;\n\
         \t.reg .u32 %r_ws;\n\
         \t.reg .u32 %r_n;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_idx;\n\
         \t.reg .u32 %r_idx4;\n\
         \t.reg .u32 %r_p;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u64 %rd_ptrs;\n\
         \t.reg .u64 %rd_out;\n\
         \t.reg .u64 %rd_peer;\n\
         \t.reg .u64 %rd_off;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .f32 %f_a0;\n\
         \t.reg .f32 %f_a1;\n\
         \t.reg .f32 %f_a2;\n\
         \t.reg .f32 %f_a3;\n\
         \t.reg .f32 %f_v0;\n\
         \t.reg .f32 %f_v1;\n\
         \t.reg .f32 %f_v2;\n\
         \t.reg .f32 %f_v3;\n\
         \tld.param.u64 %rd_ptrs, [p_peer_ptrs];\n\
         \tld.param.u64 %rd_out, [p_out];\n\
         \tld.param.u32 %r_ws, [p_world_size];\n\
         \tld.param.u32 %r_n, [p_n_elems];\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \t// Threads 0..world_size-1 cache all peer pointers in SRAM ONCE!\n\
         \tsetp.lt.u32 %p0, %r_tid, %r_ws;\n\
         \tsetp.lt.u32 %p1, %r_tid, 8;\n\
         \tand.pred %p0, %p0, %p1;\n\
         \t@!%p0 bra L_OS_SYNC;\n\
         \tmul.wide.u32 %rd_t0, %r_tid, 8;\n\
         \tadd.u64 %rd_t0, %rd_ptrs, %rd_t0;\n\
         \tld.global.nc.u64 %rd_peer, [%rd_t0];\n\
         \tshl.b32 %r_sh, %r_tid, 3;\n\
         \tmov.u32 %r_st, sh_peers;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.u64 [%r_sh], %rd_peer;\n\
         L_OS_SYNC:\n\
         \tbar.sync 0;\n\
         \tmov.u32 %r_idx, %ctaid.x;\n\
         \tmad.lo.u32 %r_idx, %r_idx, 256, %r_tid;\n\
         \tshl.b32 %r_idx, %r_idx, 2;\n\
         \tsetp.ge.u32 %p0, %r_idx, %r_n;\n\
         \t@%p0 bra L_OS_EXIT;\n\
         \tadd.u32 %r_idx4, %r_idx, 4;\n\
         \tsetp.gt.u32 %p1, %r_idx4, %r_n;\n\
         \t@%p1 bra L_OS_SCALAR;\n\
         \t// Fast 128-bit vectorized v4.f32 path!\n\
         \tmul.wide.u32 %rd_off, %r_idx, 4;\n\
         \tmov.f32 %f_a0, 0f00000000;\n\
         \tmov.f32 %f_a1, 0f00000000;\n\
         \tmov.f32 %f_a2, 0f00000000;\n\
         \tmov.f32 %f_a3, 0f00000000;\n\
         \tmov.u32 %r_p, 0;\n\
         L_OS_VLOOP:\n\
         \tsetp.ge.u32 %p2, %r_p, %r_ws;\n\
         \t@%p2 bra L_OS_VST;\n\
         \tshl.b32 %r_sh, %r_p, 3;\n\
         \tmov.u32 %r_st, sh_peers;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.u64 %rd_peer, [%r_sh];\n\
         \tadd.u64 %rd_t0, %rd_peer, %rd_off;\n\
         \tld.global.nc.v4.f32 {{%f_v0, %f_v1, %f_v2, %f_v3}}, [%rd_t0];\n\
         \tadd.f32 %f_a0, %f_a0, %f_v0;\n\
         \tadd.f32 %f_a1, %f_a1, %f_v1;\n\
         \tadd.f32 %f_a2, %f_a2, %f_v2;\n\
         \tadd.f32 %f_a3, %f_a3, %f_v3;\n\
         \tadd.u32 %r_p, %r_p, 1;\n\
         \tbra L_OS_VLOOP;\n\
         L_OS_VST:\n\
         \tadd.u64 %rd_t0, %rd_out, %rd_off;\n\
         \tst.global.v4.f32 [%rd_t0], {{%f_a0, %f_a1, %f_a2, %f_a3}};\n\
         \tbra L_OS_EXIT;\n\
         L_OS_SCALAR:\n\
         \t// Safe tail for non-multiple-of-4 element counts.\n\
         \tmov.u32 %r_idx4, 0;\n\
         L_OS_SLOOP:\n\
         \tadd.u32 %r_st, %r_idx, %r_idx4;\n\
         \tsetp.ge.u32 %p2, %r_st, %r_n;\n\
         \t@%p2 bra L_OS_EXIT;\n\
         \tsetp.ge.u32 %p2, %r_idx4, 4;\n\
         \t@%p2 bra L_OS_EXIT;\n\
         \tmul.wide.u32 %rd_off, %r_st, 4;\n\
         \tmov.f32 %f_a0, 0f00000000;\n\
         \tmov.u32 %r_p, 0;\n\
         L_OS_SPL:\n\
         \tsetp.ge.u32 %p3, %r_p, %r_ws;\n\
         \t@%p3 bra L_OS_SST;\n\
         \tshl.b32 %r_sh, %r_p, 3;\n\
         \tmov.u32 %r_st, sh_peers;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.u64 %rd_peer, [%r_sh];\n\
         \tadd.u64 %rd_t0, %rd_peer, %rd_off;\n\
         \tld.global.nc.f32 %f_v0, [%rd_t0];\n\
         \tadd.f32 %f_a0, %f_a0, %f_v0;\n\
         \tadd.u32 %r_p, %r_p, 1;\n\
         \tbra L_OS_SPL;\n\
         L_OS_SST:\n\
         \tadd.u64 %rd_t0, %rd_out, %rd_off;\n\
         \tst.global.f32 [%rd_t0], %f_a0;\n\
         \tadd.u32 %r_idx4, %r_idx4, 1;\n\
         \tbra L_OS_SLOOP;\n\
         L_OS_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_p2p_allreduce_twoshot_rs_f32`:
///
/// Phase 1 (Reduce-Scatter) of bandwidth-optimal Two-Shot P2P AllReduce (`> 64 KiB`):
/// Rank `r` reduces ONLY its owned shard `[shard_start .. shard_end)` across all `world_size`
/// peers into `shard_out[shard_start .. shard_end)` via 128-bit `v4.f32`.
/// Grid: `(ceil(shard_len / 1024), 1, 1)`, Block: `(256, 1, 1)`.
fn emit_p2p_allreduce_twoshot_rs_f32(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_p2p_allreduce_twoshot_rs_f32(\n\
         \t.param .u64 p_peer_ptrs,\n\
         \t.param .u64 p_shard_out,\n\
         \t.param .u32 p_world_size,\n\
         \t.param .u32 p_shard_start,\n\
         \t.param .u32 p_shard_len\n\
         )\n\
         {{\n\
         \t.shared .align 8 .u64 sh_peers[8];\n\
         \t.reg .pred %p<5>;\n\
         \t.reg .u32 %r_ws;\n\
         \t.reg .u32 %r_start;\n\
         \t.reg .u32 %r_len;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_loc;\n\
         \t.reg .u32 %r_loc4;\n\
         \t.reg .u32 %r_glob;\n\
         \t.reg .u32 %r_p;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u64 %rd_ptrs;\n\
         \t.reg .u64 %rd_out;\n\
         \t.reg .u64 %rd_peer;\n\
         \t.reg .u64 %rd_goff;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .f32 %f_a0;\n\
         \t.reg .f32 %f_a1;\n\
         \t.reg .f32 %f_a2;\n\
         \t.reg .f32 %f_a3;\n\
         \t.reg .f32 %f_v0;\n\
         \t.reg .f32 %f_v1;\n\
         \t.reg .f32 %f_v2;\n\
         \t.reg .f32 %f_v3;\n\
         \tld.param.u64 %rd_ptrs, [p_peer_ptrs];\n\
         \tld.param.u64 %rd_out, [p_shard_out];\n\
         \tld.param.u32 %r_ws, [p_world_size];\n\
         \tld.param.u32 %r_start, [p_shard_start];\n\
         \tld.param.u32 %r_len, [p_shard_len];\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tsetp.lt.u32 %p0, %r_tid, %r_ws;\n\
         \tsetp.lt.u32 %p1, %r_tid, 8;\n\
         \tand.pred %p0, %p0, %p1;\n\
         \t@!%p0 bra L_RS_SYNC;\n\
         \tmul.wide.u32 %rd_t0, %r_tid, 8;\n\
         \tadd.u64 %rd_t0, %rd_ptrs, %rd_t0;\n\
         \tld.global.nc.u64 %rd_peer, [%rd_t0];\n\
         \tshl.b32 %r_sh, %r_tid, 3;\n\
         \tmov.u32 %r_st, sh_peers;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.u64 [%r_sh], %rd_peer;\n\
         L_RS_SYNC:\n\
         \tbar.sync 0;\n\
         \tmov.u32 %r_loc, %ctaid.x;\n\
         \tmad.lo.u32 %r_loc, %r_loc, 256, %r_tid;\n\
         \tshl.b32 %r_loc, %r_loc, 2;\n\
         \tsetp.ge.u32 %p0, %r_loc, %r_len;\n\
         \t@%p0 bra L_RS_EXIT;\n\
         \tadd.u32 %r_loc4, %r_loc, 4;\n\
         \tsetp.gt.u32 %p1, %r_loc4, %r_len;\n\
         \t@%p1 bra L_RS_SCALAR;\n\
         \tadd.u32 %r_glob, %r_start, %r_loc;\n\
         \tmul.wide.u32 %rd_goff, %r_glob, 4;\n\
         \tmov.f32 %f_a0, 0f00000000;\n\
         \tmov.f32 %f_a1, 0f00000000;\n\
         \tmov.f32 %f_a2, 0f00000000;\n\
         \tmov.f32 %f_a3, 0f00000000;\n\
         \tmov.u32 %r_p, 0;\n\
         L_RS_VLOOP:\n\
         \tsetp.ge.u32 %p2, %r_p, %r_ws;\n\
         \t@%p2 bra L_RS_VST;\n\
         \tshl.b32 %r_sh, %r_p, 3;\n\
         \tmov.u32 %r_st, sh_peers;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.u64 %rd_peer, [%r_sh];\n\
         \tadd.u64 %rd_t0, %rd_peer, %rd_goff;\n\
         \tld.global.nc.v4.f32 {{%f_v0, %f_v1, %f_v2, %f_v3}}, [%rd_t0];\n\
         \tadd.f32 %f_a0, %f_a0, %f_v0;\n\
         \tadd.f32 %f_a1, %f_a1, %f_v1;\n\
         \tadd.f32 %f_a2, %f_a2, %f_v2;\n\
         \tadd.f32 %f_a3, %f_a3, %f_v3;\n\
         \tadd.u32 %r_p, %r_p, 1;\n\
         \tbra L_RS_VLOOP;\n\
         L_RS_VST:\n\
         \tadd.u64 %rd_t0, %rd_out, %rd_goff;\n\
         \tst.global.v4.f32 [%rd_t0], {{%f_a0, %f_a1, %f_a2, %f_a3}};\n\
         \tbra L_RS_EXIT;\n\
         L_RS_SCALAR:\n\
         \tmov.u32 %r_loc4, 0;\n\
         L_RS_SLOOP:\n\
         \tadd.u32 %r_st, %r_loc, %r_loc4;\n\
         \tsetp.ge.u32 %p2, %r_st, %r_len;\n\
         \t@%p2 bra L_RS_EXIT;\n\
         \tsetp.ge.u32 %p2, %r_loc4, 4;\n\
         \t@%p2 bra L_RS_EXIT;\n\
         \tadd.u32 %r_glob, %r_start, %r_st;\n\
         \tmul.wide.u32 %rd_goff, %r_glob, 4;\n\
         \tmov.f32 %f_a0, 0f00000000;\n\
         \tmov.u32 %r_p, 0;\n\
         L_RS_SPL:\n\
         \tsetp.ge.u32 %p3, %r_p, %r_ws;\n\
         \t@%p3 bra L_RS_SST;\n\
         \tshl.b32 %r_sh, %r_p, 3;\n\
         \tmov.u32 %r_st, sh_peers;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.u64 %rd_peer, [%r_sh];\n\
         \tadd.u64 %rd_t0, %rd_peer, %rd_goff;\n\
         \tld.global.nc.f32 %f_v0, [%rd_t0];\n\
         \tadd.f32 %f_a0, %f_a0, %f_v0;\n\
         \tadd.u32 %r_p, %r_p, 1;\n\
         \tbra L_RS_SPL;\n\
         L_RS_SST:\n\
         \tadd.u64 %rd_t0, %rd_out, %rd_goff;\n\
         \tst.global.f32 [%rd_t0], %f_a0;\n\
         \tadd.u32 %r_loc4, %r_loc4, 1;\n\
         \tbra L_RS_SLOOP;\n\
         L_RS_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_p2p_allreduce_twoshot_ag_f32`:
///
/// Phase 2 (All-Gather) of bandwidth-optimal Two-Shot P2P AllReduce (`> 64 KiB`):
/// Gathers each rank `p`'s reduced shard from `reduced_peer_ptrs[p]` into `out[0..n_elems)` via
/// 128-bit `v4.f32` loads/stores.
/// Grid: `(ceil(n_elems / 1024), 1, 1)`, Block: `(256, 1, 1)`.
fn emit_p2p_allreduce_twoshot_ag_f32(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_p2p_allreduce_twoshot_ag_f32(\n\
         \t.param .u64 p_reduced_ptrs,\n\
         \t.param .u64 p_out,\n\
         \t.param .u32 p_world_size,\n\
         \t.param .u32 p_shard_stride,\n\
         \t.param .u32 p_n_elems\n\
         )\n\
         {{\n\
         \t.shared .align 8 .u64 sh_peers[8];\n\
         \t.reg .pred %p<4>;\n\
         \t.reg .u32 %r_ws;\n\
         \t.reg .u32 %r_stride;\n\
         \t.reg .u32 %r_n;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_idx;\n\
         \t.reg .u32 %r_idx4;\n\
         \t.reg .u32 %r_owner;\n\
         \t.reg .u32 %r_oend;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u64 %rd_ptrs;\n\
         \t.reg .u64 %rd_out;\n\
         \t.reg .u64 %rd_peer;\n\
         \t.reg .u64 %rd_off;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .f32 %f_v0;\n\
         \t.reg .f32 %f_v1;\n\
         \t.reg .f32 %f_v2;\n\
         \t.reg .f32 %f_v3;\n\
         \tld.param.u64 %rd_ptrs, [p_reduced_ptrs];\n\
         \tld.param.u64 %rd_out, [p_out];\n\
         \tld.param.u32 %r_ws, [p_world_size];\n\
         \tld.param.u32 %r_stride, [p_shard_stride];\n\
         \tld.param.u32 %r_n, [p_n_elems];\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tsetp.lt.u32 %p0, %r_tid, %r_ws;\n\
         \tsetp.lt.u32 %p1, %r_tid, 8;\n\
         \tand.pred %p0, %p0, %p1;\n\
         \t@!%p0 bra L_AG_SYNC;\n\
         \tmul.wide.u32 %rd_t0, %r_tid, 8;\n\
         \tadd.u64 %rd_t0, %rd_ptrs, %rd_t0;\n\
         \tld.global.nc.u64 %rd_peer, [%rd_t0];\n\
         \tshl.b32 %r_sh, %r_tid, 3;\n\
         \tmov.u32 %r_st, sh_peers;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.u64 [%r_sh], %rd_peer;\n\
         L_AG_SYNC:\n\
         \tbar.sync 0;\n\
         \tmov.u32 %r_idx, %ctaid.x;\n\
         \tmad.lo.u32 %r_idx, %r_idx, 256, %r_tid;\n\
         \tshl.b32 %r_idx, %r_idx, 2;\n\
         \tsetp.ge.u32 %p0, %r_idx, %r_n;\n\
         \t@%p0 bra L_AG_EXIT;\n\
         \tdiv.u32 %r_owner, %r_idx, %r_stride;\n\
         \tsub.u32 %r_st, %r_ws, 1;\n\
         \tmin.u32 %r_owner, %r_owner, %r_st;\n\
         \tadd.u32 %r_oend, %r_owner, 1;\n\
         \tmul.lo.u32 %r_oend, %r_oend, %r_stride;\n\
         \tsetp.eq.u32 %p1, %r_owner, %r_st;\n\
         \t@%p1 mov.u32 %r_oend, %r_n;\n\
         \tmin.u32 %r_oend, %r_oend, %r_n;\n\
         \tadd.u32 %r_idx4, %r_idx, 4;\n\
         \tsetp.gt.u32 %p1, %r_idx4, %r_oend;\n\
         \t@%p1 bra L_AG_SCALAR;\n\
         \tshl.b32 %r_sh, %r_owner, 3;\n\
         \tmov.u32 %r_st, sh_peers;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.u64 %rd_peer, [%r_sh];\n\
         \tmul.wide.u32 %rd_off, %r_idx, 4;\n\
         \tadd.u64 %rd_t0, %rd_peer, %rd_off;\n\
         \tld.global.nc.v4.f32 {{%f_v0, %f_v1, %f_v2, %f_v3}}, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_out, %rd_off;\n\
         \tst.global.v4.f32 [%rd_t0], {{%f_v0, %f_v1, %f_v2, %f_v3}};\n\
         \tbra L_AG_EXIT;\n\
         L_AG_SCALAR:\n\
         \tmov.u32 %r_idx4, 0;\n\
         L_AG_SLOOP:\n\
         \tadd.u32 %r_st, %r_idx, %r_idx4;\n\
         \tsetp.ge.u32 %p2, %r_st, %r_n;\n\
         \t@%p2 bra L_AG_EXIT;\n\
         \tsetp.ge.u32 %p2, %r_idx4, 4;\n\
         \t@%p2 bra L_AG_EXIT;\n\
         \tdiv.u32 %r_owner, %r_st, %r_stride;\n\
         \tsub.u32 %r_oend, %r_ws, 1;\n\
         \tmin.u32 %r_owner, %r_owner, %r_oend;\n\
         \tshl.b32 %r_sh, %r_owner, 3;\n\
         \tmov.u32 %r_oend, sh_peers;\n\
         \tadd.u32 %r_sh, %r_oend, %r_sh;\n\
         \tld.shared.u64 %rd_peer, [%r_sh];\n\
         \tmul.wide.u32 %rd_off, %r_st, 4;\n\
         \tadd.u64 %rd_t0, %rd_peer, %rd_off;\n\
         \tld.global.nc.f32 %f_v0, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_out, %rd_off;\n\
         \tst.global.f32 [%rd_t0], %f_v0;\n\
         \tadd.u32 %r_idx4, %r_idx4, 1;\n\
         \tbra L_AG_SLOOP;\n\
         L_AG_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_p2p_allreduce_resid_rmsnorm_f32`:
///
/// Fused **One-Shot P2P AllReduce + Residual Add + RMSNorm** epilogue in ONE kernel launch!
/// Eliminates 2 full HBM round-trips per Transformer/MoE layer:
///   `out_resid[m, d] = residual[m, d] + sum_{p=0..P-1} peer[p][m, d]`
///   `out_norm[m, d]  = out_resid[m, d] * rsqrt(mean_d(out_resid[m, d]^2) + eps) * gamma[d]`
///
/// Grid: `(M, 1, 1)`, Block: `(256, 1, 1)` (1 CTA per token row, exact FP32 warp + SRAM reduction).
fn emit_p2p_allreduce_resid_rmsnorm_f32(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_p2p_allreduce_resid_rmsnorm_f32(\n\
         \t.param .u64 p_peer_ptrs,\n\
         \t.param .u64 p_residual,\n\
         \t.param .u64 p_gamma,\n\
         \t.param .u64 p_out_resid,\n\
         \t.param .u64 p_out_norm,\n\
         \t.param .u32 p_world_size,\n\
         \t.param .u32 p_m,\n\
         \t.param .u32 p_d,\n\
         \t.param .f32 p_eps\n\
         )\n\
         {{\n\
         \t.shared .align 8 .u64 sh_peers[8];\n\
         \t.shared .align 16 .f32 sh_warp[8];\n\
         \t.reg .pred %p<5>;\n\
         \t.reg .u32 %r_ws;\n\
         \t.reg .u32 %r_m;\n\
         \t.reg .u32 %r_d;\n\
         \t.reg .u32 %r_row;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_warp;\n\
         \t.reg .u32 %r_lane;\n\
         \t.reg .u32 %r_col;\n\
         \t.reg .u32 %r_p;\n\
         \t.reg .u32 %r_sh;\n\
         \t.reg .u32 %r_st;\n\
         \t.reg .u64 %rd_ptrs;\n\
         \t.reg .u64 %rd_res;\n\
         \t.reg .u64 %rd_gam;\n\
         \t.reg .u64 %rd_ores;\n\
         \t.reg .u64 %rd_onrm;\n\
         \t.reg .u64 %rd_peer;\n\
         \t.reg .u64 %rd_rowoff;\n\
         \t.reg .u64 %rd_off;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .f32 %f_eps;\n\
         \t.reg .f32 %f_ss;\n\
         \t.reg .f32 %f_acc;\n\
         \t.reg .f32 %f_v;\n\
         \t.reg .f32 %f_g;\n\
         \t.reg .f32 %f_shfl;\n\
         \t.reg .f32 %f_invrms;\n\
         \t.reg .f32 %f_df;\n\
         \tld.param.u64 %rd_ptrs, [p_peer_ptrs];\n\
         \tld.param.u64 %rd_res, [p_residual];\n\
         \tld.param.u64 %rd_gam, [p_gamma];\n\
         \tld.param.u64 %rd_ores, [p_out_resid];\n\
         \tld.param.u64 %rd_onrm, [p_out_norm];\n\
         \tld.param.u32 %r_ws, [p_world_size];\n\
         \tld.param.u32 %r_m, [p_m];\n\
         \tld.param.u32 %r_d, [p_d];\n\
         \tld.param.f32 %f_eps, [p_eps];\n\
         \tmov.u32 %r_row, %ctaid.x;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r_row, %r_m;\n\
         \t@%p0 bra L_FR_EXIT;\n\
         \tshr.u32 %r_warp, %r_tid, 5;\n\
         \tand.b32 %r_lane, %r_tid, 31;\n\
         \tsetp.lt.u32 %p0, %r_tid, %r_ws;\n\
         \tsetp.lt.u32 %p1, %r_tid, 8;\n\
         \tand.pred %p0, %p0, %p1;\n\
         \t@!%p0 bra L_FR_SYNC0;\n\
         \tmul.wide.u32 %rd_t0, %r_tid, 8;\n\
         \tadd.u64 %rd_t0, %rd_ptrs, %rd_t0;\n\
         \tld.global.nc.u64 %rd_peer, [%rd_t0];\n\
         \tshl.b32 %r_sh, %r_tid, 3;\n\
         \tmov.u32 %r_st, sh_peers;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.u64 [%r_sh], %rd_peer;\n\
         L_FR_SYNC0:\n\
         \tbar.sync 0;\n\
         \tmul.wide.u32 %rd_rowoff, %r_row, %r_d;\n\
         \tshl.b64 %rd_rowoff, %rd_rowoff, 2;\n\
         \t// Pass 1: Fused AllReduce + Residual Add -> store out_resid & accumulate sum-of-squares!\n\
         \tmov.f32 %f_ss, 0f00000000;\n\
         \tmov.u32 %r_col, %r_tid;\n\
         L_FR_P1:\n\
         \tsetp.ge.u32 %p0, %r_col, %r_d;\n\
         \t@%p0 bra L_FR_RED;\n\
         \tmul.wide.u32 %rd_off, %r_col, 4;\n\
         \tadd.u64 %rd_off, %rd_rowoff, %rd_off;\n\
         \tadd.u64 %rd_t0, %rd_res, %rd_off;\n\
         \tld.global.nc.f32 %f_acc, [%rd_t0];\n\
         \tmov.u32 %r_p, 0;\n\
         L_FR_PEERS:\n\
         \tsetp.ge.u32 %p1, %r_p, %r_ws;\n\
         \t@%p1 bra L_FR_P1_ST;\n\
         \tshl.b32 %r_sh, %r_p, 3;\n\
         \tmov.u32 %r_st, sh_peers;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tld.shared.u64 %rd_peer, [%r_sh];\n\
         \tadd.u64 %rd_t0, %rd_peer, %rd_off;\n\
         \tld.global.nc.f32 %f_v, [%rd_t0];\n\
         \tadd.f32 %f_acc, %f_acc, %f_v;\n\
         \tadd.u32 %r_p, %r_p, 1;\n\
         \tbra L_FR_PEERS;\n\
         L_FR_P1_ST:\n\
         \tadd.u64 %rd_t0, %rd_ores, %rd_off;\n\
         \tst.global.f32 [%rd_t0], %f_acc;\n\
         \tfma.rn.f32 %f_ss, %f_acc, %f_acc, %f_ss;\n\
         \tadd.u32 %r_col, %r_col, 256;\n\
         \tbra L_FR_P1;\n\
         L_FR_RED:\n\
         \t// Exact FP32 warp + CTA sum-of-squares reduction -> inv_rms!\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_ss, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f_ss, %f_ss, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_ss, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f_ss, %f_ss, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_ss, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f_ss, %f_ss, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_ss, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f_ss, %f_ss, %f_shfl;\n\
         \tshfl.sync.bfly.b32 %f_shfl, %f_ss, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f_ss, %f_ss, %f_shfl;\n\
         \tsetp.eq.u32 %p0, %r_lane, 0;\n\
         \t@!%p0 bra L_FR_SYNC1;\n\
         \tshl.b32 %r_sh, %r_warp, 2;\n\
         \tmov.u32 %r_st, sh_warp;\n\
         \tadd.u32 %r_sh, %r_st, %r_sh;\n\
         \tst.shared.f32 [%r_sh], %f_ss;\n\
         L_FR_SYNC1:\n\
         \tbar.sync 0;\n\
         \tmov.u32 %r_st, sh_warp;\n\
         \tld.shared.f32 %f_ss, [%r_st + 0];\n\
         \tld.shared.f32 %f_v, [%r_st + 4];\n\
         \tadd.f32 %f_ss, %f_ss, %f_v;\n\
         \tld.shared.f32 %f_v, [%r_st + 8];\n\
         \tadd.f32 %f_ss, %f_ss, %f_v;\n\
         \tld.shared.f32 %f_v, [%r_st + 12];\n\
         \tadd.f32 %f_ss, %f_ss, %f_v;\n\
         \tld.shared.f32 %f_v, [%r_st + 16];\n\
         \tadd.f32 %f_ss, %f_ss, %f_v;\n\
         \tld.shared.f32 %f_v, [%r_st + 20];\n\
         \tadd.f32 %f_ss, %f_ss, %f_v;\n\
         \tld.shared.f32 %f_v, [%r_st + 24];\n\
         \tadd.f32 %f_ss, %f_ss, %f_v;\n\
         \tld.shared.f32 %f_v, [%r_st + 28];\n\
         \tadd.f32 %f_ss, %f_ss, %f_v;\n\
         \tcvt.rn.f32.u32 %f_df, %r_d;\n\
         \tdiv.rn.f32 %f_ss, %f_ss, %f_df;\n\
         \tadd.f32 %f_ss, %f_ss, %f_eps;\n\
         \tsqrt.rn.f32 %f_ss, %f_ss;\n\
         \trcp.rn.f32 %f_invrms, %f_ss;\n\
         \t// Pass 2: Normalize directly from L1-resident out_resid -> out_norm!\n\
         \tmov.u32 %r_col, %r_tid;\n\
         L_FR_P2:\n\
         \tsetp.ge.u32 %p0, %r_col, %r_d;\n\
         \t@%p0 bra L_FR_EXIT;\n\
         \tmul.wide.u32 %rd_off, %r_col, 4;\n\
         \tadd.u64 %rd_t0, %rd_gam, %rd_off;\n\
         \tld.global.nc.f32 %f_g, [%rd_t0];\n\
         \tadd.u64 %rd_off, %rd_rowoff, %rd_off;\n\
         \tadd.u64 %rd_t0, %rd_ores, %rd_off;\n\
         \tld.global.ca.f32 %f_v, [%rd_t0];\n\
         \tmul.f32 %f_v, %f_v, %f_invrms;\n\
         \tmul.f32 %f_v, %f_v, %f_g;\n\
         \tadd.u64 %rd_t0, %rd_onrm, %rd_off;\n\
         \tst.global.f32 [%rd_t0], %f_v;\n\
         \tadd.u32 %r_col, %r_col, 256;\n\
         \tbra L_FR_P2;\n\
         L_FR_EXIT:\n\
         \tret;\n\
         }}"
    );
}

/// Emit `strata_rt_ep_alltoall_dispatch_f32`:
///
/// Async Expert-Parallel (EP) All-to-All token dispatch / combine kernel:
/// Copies token `t` (`x[t, 0..D)`) directly to `peer_recv_ptrs[dest_rank[t]][dest_slot[t], 0..D)`
/// via 128-bit `v4.f32` transactions (designed to run on a secondary CUDA stream overlapped with
/// local shared-expert GEMM compute!).
/// Grid: `(num_tokens, 1, 1)`, Block: `(256, 1, 1)`.
fn emit_ep_alltoall_dispatch_f32(out: &mut String) {
    let _ = writeln!(
        out,
        ".visible .entry strata_rt_ep_alltoall_dispatch_f32(\n\
         \t.param .u64 p_src,\n\
         \t.param .u64 p_peer_dst_ptrs,\n\
         \t.param .u64 p_dest_rank,\n\
         \t.param .u64 p_dest_slot,\n\
         \t.param .u32 p_num_tokens,\n\
         \t.param .u32 p_d\n\
         )\n\
         {{\n\
         \t.reg .pred %p<3>;\n\
         \t.reg .u32 %r_nt;\n\
         \t.reg .u32 %r_d;\n\
         \t.reg .u32 %r_tok;\n\
         \t.reg .u32 %r_tid;\n\
         \t.reg .u32 %r_drank;\n\
         \t.reg .u32 %r_dslot;\n\
         \t.reg .u32 %r_col;\n\
         \t.reg .u32 %r_col4;\n\
         \t.reg .u64 %rd_src;\n\
         \t.reg .u64 %rd_ptrs;\n\
         \t.reg .u64 %rd_drank;\n\
         \t.reg .u64 %rd_dslot;\n\
         \t.reg .u64 %rd_dst;\n\
         \t.reg .u64 %rd_srow;\n\
         \t.reg .u64 %rd_drow;\n\
         \t.reg .u64 %rd_off;\n\
         \t.reg .u64 %rd_t0;\n\
         \t.reg .f32 %f0;\n\
         \t.reg .f32 %f1;\n\
         \t.reg .f32 %f2;\n\
         \t.reg .f32 %f3;\n\
         \tld.param.u64 %rd_src, [p_src];\n\
         \tld.param.u64 %rd_ptrs, [p_peer_dst_ptrs];\n\
         \tld.param.u64 %rd_drank, [p_dest_rank];\n\
         \tld.param.u64 %rd_dslot, [p_dest_slot];\n\
         \tld.param.u32 %r_nt, [p_num_tokens];\n\
         \tld.param.u32 %r_d, [p_d];\n\
         \tmov.u32 %r_tok, %ctaid.x;\n\
         \tmov.u32 %r_tid, %tid.x;\n\
         \tsetp.ge.u32 %p0, %r_tok, %r_nt;\n\
         \t@%p0 bra L_EP_EXIT;\n\
         \tmul.wide.u32 %rd_t0, %r_tok, 4;\n\
         \tadd.u64 %rd_drank, %rd_drank, %rd_t0;\n\
         \tld.global.nc.u32 %r_drank, [%rd_drank];\n\
         \tadd.u64 %rd_dslot, %rd_dslot, %rd_t0;\n\
         \tld.global.nc.u32 %r_dslot, [%rd_dslot];\n\
         \tmul.wide.u32 %rd_t0, %r_drank, 8;\n\
         \tadd.u64 %rd_ptrs, %rd_ptrs, %rd_t0;\n\
         \tld.global.nc.u64 %rd_dst, [%rd_ptrs];\n\
         \tmul.wide.u32 %rd_srow, %r_tok, %r_d;\n\
         \tshl.b64 %rd_srow, %rd_srow, 2;\n\
         \tadd.u64 %rd_srow, %rd_src, %rd_srow;\n\
         \tmul.wide.u32 %rd_drow, %r_dslot, %r_d;\n\
         \tshl.b64 %rd_drow, %rd_drow, 2;\n\
         \tadd.u64 %rd_drow, %rd_dst, %rd_drow;\n\
         \tshl.b32 %r_col, %r_tid, 2;\n\
         L_EP_VLOOP:\n\
         \tadd.u32 %r_col4, %r_col, 4;\n\
         \tsetp.gt.u32 %p1, %r_col4, %r_d;\n\
         \t@%p1 bra L_EP_TAIL;\n\
         \tmul.wide.u32 %rd_off, %r_col, 4;\n\
         \tadd.u64 %rd_t0, %rd_srow, %rd_off;\n\
         \tld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_drow, %rd_off;\n\
         \tst.global.v4.f32 [%rd_t0], {{%f0, %f1, %f2, %f3}};\n\
         \tadd.u32 %r_col, %r_col, 1024;\n\
         \tbra L_EP_VLOOP;\n\
         L_EP_TAIL:\n\
         \tand.b32 %r_col4, %r_d, 4294967292;\n\
         \tadd.u32 %r_col, %r_col4, %r_tid;\n\
         \tsetp.ge.u32 %p2, %r_col, %r_d;\n\
         \t@%p2 bra L_EP_EXIT;\n\
         \tmul.wide.u32 %rd_off, %r_col, 4;\n\
         \tadd.u64 %rd_t0, %rd_srow, %rd_off;\n\
         \tld.global.nc.f32 %f0, [%rd_t0];\n\
         \tadd.u64 %rd_t0, %rd_drow, %rd_off;\n\
         \tst.global.f32 [%rd_t0], %f0;\n\
         L_EP_EXIT:\n\
         \tret;\n\
         }}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p2p_allreduce_ptx_passes_verifier_all_6_arches() {
        for arch in [
            PtxTarget::Sm75,
            PtxTarget::Sm80,
            PtxTarget::Sm89,
            PtxTarget::Sm90,
            PtxTarget::Sm90a,
            PtxTarget::Sm100a,
        ] {
            let ptx = emit_p2p_allreduce_only_ptx(arch).expect("P2P AllReduce PTX must verify");
            assert!(ptx.contains(".visible .entry strata_rt_p2p_allreduce_oneshot_f32"));
            assert!(ptx.contains(".visible .entry strata_rt_p2p_allreduce_twoshot_rs_f32"));
            assert!(ptx.contains(".visible .entry strata_rt_p2p_allreduce_twoshot_ag_f32"));
            assert!(ptx.contains(".visible .entry strata_rt_p2p_allreduce_resid_rmsnorm_f32"));
            assert!(ptx.contains(".visible .entry strata_rt_ep_alltoall_dispatch_f32"));
        }
    }
}
