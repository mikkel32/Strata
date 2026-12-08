//! Project GENESIS (`Strata 2.0 / v2.0.0`) Zero-Copy C-ABI CUDA Bridge (Milestones 78–88).

#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::{CStr, c_char};
use std::slice;

use strata_codegen_ptx::{
    InventedOptPtxSpec, PtxTarget, emit_invented_opt_only_ptx, emit_specialized_invented_opt_ptx,
};
use strata_invent::{
    CautionRule, MomentumRule, OptEquation, OptEquationGenerator, OptStateMode, PrecondRule,
    TrustRule, WeightDecayMode, compile_opt_equation_str,
};
use strata_runtime::parse_ptxas_log;

use crate::{raw_stream, with_state};

/// M78 Single-Pass Vectorized (`ld.global.v4.f32`) Multi-Tensor Invented Optimizer Step.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_multi_invented_opt_step(
    param_desc: u64,
    chunk_map: u64,
    sched_f32: u64,
    clip_scale_ptr: u64,
    n_chunks: u32,
    zero_grad: u32,
    modes_packed: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b0 = unsafe { s.borrow_device_ptr(param_desc, 1) };
        let b1 = unsafe { s.borrow_device_ptr(chunk_map, 1) };
        let b2 = unsafe { s.borrow_device_ptr(sched_f32, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.multi_invented_opt_step_async(
            &b0,
            &b1,
            &b2,
            clip_scale_ptr,
            n_chunks,
            zero_grad != 0,
            modes_packed,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M78 6-Arch (`sm_75..sm_100a`) real NVIDIA `cuLink*` ELF64 CUBIN spill audit for BOTH the
/// universal multi-tensor kernel AND the compile-time-specialized zero-branch kernel of `modes`.
///
/// Writes `(max_regs_across_6_arches, total_spills_across_6_arches)` to `out_regs` / `out_spills`.
///
/// # Safety
/// `modes_ptr` must point to 6 `u32` values, `params_ptr` to 8 `f32` values, and `out_regs` /
/// `out_spills` must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_audit_invented_opt_6arch(
    modes_ptr: *const u32,
    params_ptr: *const f32,
    out_regs: *mut u32,
    out_spills: *mut u32,
) -> i32 {
    if modes_ptr.is_null() || params_ptr.is_null() || out_regs.is_null() || out_spills.is_null() {
        return -1;
    }
    let modes_slice = unsafe { slice::from_raw_parts(modes_ptr, 6) };
    let params_slice = unsafe { slice::from_raw_parts(params_ptr, 8) };
    let mut modes = [0u32; 6];
    let mut params = [0.0f32; 8];
    modes.copy_from_slice(modes_slice);
    params.copy_from_slice(params_slice);
    let spec = InventedOptPtxSpec { modes, params };

    with_state(|st| {
        let s = st.session();
        let targets = [
            PtxTarget::Sm75,
            PtxTarget::Sm80,
            PtxTarget::Sm89,
            PtxTarget::Sm90,
            PtxTarget::Sm90a,
            PtxTarget::Sm100a,
        ];
        let mut max_regs = 0u32;
        let mut total_spills = 0u32;
        for &target in &targets {
            let ptx_spec =
                emit_specialized_invented_opt_ptx(&spec, target).map_err(|e| e.to_string())?;
            let (cubin, log) = s
                .compile_ptx_for_target_with_opts(&ptx_spec, target, None)
                .map_err(|e| e.to_string())?;
            if cubin.len() < 4 || &cubin[..4] != b"\x7fELF" {
                return Err(format!("non-ELF CUBIN returned for {}", target.sm_str()));
            }
            let st_spec = parse_ptxas_log(&log);
            max_regs = max_regs.max(st_spec.max_registers);
            total_spills = total_spills
                .saturating_add(st_spec.max_lmem_bytes)
                .saturating_add(st_spec.total_spill_stores)
                .saturating_add(st_spec.total_spill_loads)
                .saturating_add(st_spec.max_stack_frame_bytes);

            let ptx_uni = emit_invented_opt_only_ptx(target).map_err(|e| e.to_string())?;
            let (cubin_u, log_u) = s
                .compile_ptx_for_target_with_opts(&ptx_uni, target, None)
                .map_err(|e| e.to_string())?;
            if cubin_u.len() < 4 || &cubin_u[..4] != b"\x7fELF" {
                return Err(format!("non-ELF universal CUBIN for {}", target.sm_str()));
            }
            let st_u = parse_ptxas_log(&log_u);
            max_regs = max_regs.max(st_u.max_registers);
            total_spills = total_spills
                .saturating_add(st_u.max_lmem_bytes)
                .saturating_add(st_u.total_spill_stores)
                .saturating_add(st_u.total_spill_loads)
                .saturating_add(st_u.max_stack_frame_bytes);
        }
        unsafe {
            *out_regs = max_regs;
            *out_spills = total_spills;
        }
        Ok(())
    })
}

/// M78 Generate `count` canonicalized, 128-bit structurally deduplicated optimizer equations from
/// `crates/strata-invent` into flat caller arrays:
/// - `out_modes`: `count * 6` `u32`
/// - `out_params`: `count * 8` `f32`
/// - `out_hashes`: `count * 2` `u64` (`[hi, lo]`)
///
/// Returns actual generated count (`>= 0`) or negative on error.
///
/// # Safety
/// All output arrays must have capacity for `count` records.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_generate_opt_candidates(
    seed: u64,
    count: u32,
    out_modes: *mut u32,
    out_params: *mut f32,
    out_hashes: *mut u64,
    out_dups_skipped: *mut u32,
) -> i32 {
    if out_modes.is_null()
        || out_params.is_null()
        || out_hashes.is_null()
        || out_dups_skipped.is_null()
    {
        return -1;
    }
    let n = count as usize;
    let mut opt_gen = OptEquationGenerator::new(seed);
    let eqs = opt_gen.generate_unique(n);
    let actual = eqs.len().min(n);
    let modes_out = unsafe { slice::from_raw_parts_mut(out_modes, actual * 6) };
    let params_out = unsafe { slice::from_raw_parts_mut(out_params, actual * 8) };
    let hashes_out = unsafe { slice::from_raw_parts_mut(out_hashes, actual * 2) };
    for (i, eq) in eqs.iter().take(actual).enumerate() {
        let (m, p) = eq.to_ptx_descriptor();
        modes_out[i * 6..(i + 1) * 6].copy_from_slice(&m);
        params_out[i * 8..(i + 1) * 8].copy_from_slice(&p);
        let h = eq.canonical_hash().0;
        hashes_out[i * 2] = (h >> 64) as u64;
        hashes_out[i * 2 + 1] = h as u64;
    }
    unsafe {
        *out_dups_skipped = opt_gen.duplicates_skipped as u32;
    }
    actual as i32
}

/// M78 Export a canonicalized winning optimizer equation directly to a verified `.str` file
/// (`parse -> check_program -> lower_program -> strata_ir::verify` must succeed before writing!).
///
/// # Safety
/// `modes_ptr` (6 `u32`), `params_ptr` (8 `f32`), and NUL-terminated UTF-8 `out_path` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_export_opt_str(
    modes_ptr: *const u32,
    params_ptr: *const f32,
    n_elems: u32,
    out_path: *const c_char,
) -> i32 {
    if modes_ptr.is_null() || params_ptr.is_null() || out_path.is_null() {
        return -1;
    }
    let modes = unsafe { slice::from_raw_parts(modes_ptr, 6) };
    let params = unsafe { slice::from_raw_parts(params_ptr, 8) };
    let Ok(path_str) = (unsafe { CStr::from_ptr(out_path) }).to_str() else {
        return -2;
    };
    let eq = OptEquation {
        name: "strata_invented_optimizer_v1".to_owned(),
        state_mode: match modes[0] {
            1 => OptStateMode::OneStateM,
            _ => OptStateMode::TwoStateMV,
        },
        mom_mode: match modes[1] {
            1 => MomentumRule::NesterovLookahead,
            2 => MomentumRule::DualBetaInterp,
            3 => MomentumRule::GradDiffLookahead,
            _ => MomentumRule::Ema,
        },
        precond_mode: match modes[2] {
            1 => PrecondRule::SmoothSign,
            2 => PrecondRule::HardSign,
            3 => PrecondRule::HybridRmsSign,
            4 => PrecondRule::BeliefVarianceRms,
            5 => PrecondRule::DampedRms,
            6 => PrecondRule::OneStateSelfRms,
            7 => PrecondRule::HybridBeliefSign,
            _ => PrecondRule::AdamRms,
        },
        caution_mode: match modes[3] {
            1 => CautionRule::HardMask,
            2 => CautionRule::FloorMask,
            3 => CautionRule::SoftTanhAlign,
            _ => CautionRule::None,
        },
        trust_mode: match modes[4] {
            1 => TrustRule::SoftRational,
            2 => TrustRule::TanhTrust,
            3 => TrustRule::HardClip,
            _ => TrustRule::None,
        },
        wd_mode: match modes[5] {
            1 => WeightDecayMode::CautiousDecoupled,
            2 => WeightDecayMode::AsymmetricDecoupled,
            _ => WeightDecayMode::Decoupled,
        },
        beta1: params[0],
        beta2: params[1],
        blend: params[2],
        trust_scale: params[3],
        caution_boost: params[4],
        caution_floor: params[5],
        grad_diff_alpha: params[6],
        eps: params[7],
    };
    let Ok((src, _module)) = compile_opt_equation_str(&eq, n_elems.max(16) as usize) else {
        return -3;
    };
    let path = std::path::Path::new(path_str);
    if let Some(parent) = path.parent()
        && let Err(_e) = std::fs::create_dir_all(parent)
    {
        return -4;
    }
    if std::fs::write(path, src).is_err() {
        return -5;
    }
    0
}
