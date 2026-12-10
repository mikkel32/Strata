//! Project GENESIS (`Strata 2.0 / v2.0.0`) Zero-Copy C-ABI CUDA Bridge (Milestones 78–88).

#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::{CStr, c_char};
use std::slice;

use strata_codegen_ptx::{
    InventedOptPtxSpec, PtxTarget, emit_invented_mixer_only_ptx, emit_invented_opt_only_ptx,
    emit_lut_vq_only_ptx, emit_procedural_gemm_only_ptx, emit_specialized_invented_opt_ptx,
    emit_ttt_bwd_only_ptx, emit_ttt_plastic_only_ptx, emit_ttt_sram_only_ptx,
};
use strata_invent::{
    CautionRule, KeyNormRule, LocalMixRule, MixerEquation, MixerEquationGenerator,
    MixerReadoutRule, MixerStateRule, MomentumRule, OptEquation, OptEquationGenerator,
    OptStateMode, PrecondRule, TrustRule, TttPlasticityEquation, TttPlasticityGenerator,
    WeightDecayMode, compile_mixer_equation_str, compile_opt_equation_str,
    compile_ttt_plasticity_str,
};
use strata_opt::{pack_lut_codes_u6_coalesced, pack_lut_codes_u8_coalesced};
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

// =============================================================================
// Milestone 79 — Fused SRAM Sequence-Mixer Forward / Exact Backward & Discovery
// =============================================================================

/// M79 1-Warp SRAM-Resident Sequence-Mixer Forward (`D = 32`).
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_invented_mixer_fwd(
    q: u64,
    k: u64,
    v: u64,
    alpha: u64,
    beta: u64,
    out: u64,
    s_ckpt: u64,
    s_final_ptr: u64,
    bh: u32,
    seq_len: u32,
    state_rule: u32,
    nonlin_c: f32,
    surp_gain: f32,
    skip_gain: f32,
    local_gain: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bq = unsafe { s.borrow_device_ptr(q, 1) };
        let bk = unsafe { s.borrow_device_ptr(k, 1) };
        let bv = unsafe { s.borrow_device_ptr(v, 1) };
        let ba = unsafe { s.borrow_device_ptr(alpha, 1) };
        let bb = unsafe { s.borrow_device_ptr(beta, 1) };
        let bo = unsafe { s.borrow_device_ptr(out, 1) };
        let bck = unsafe { s.borrow_device_ptr(s_ckpt, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.invented_mixer_fwd_async(
            &bq,
            &bk,
            &bv,
            &ba,
            &bb,
            &bo,
            &bck,
            s_final_ptr,
            bh,
            seq_len,
            state_rule,
            nonlin_c,
            surp_gain,
            skip_gain,
            local_gain,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M79 1-Warp Exact Reverse-Mode Sequence-Mixer Backward (`D = 32`).
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_invented_mixer_bwd(
    q: u64,
    k: u64,
    v: u64,
    alpha: u64,
    beta: u64,
    dy: u64,
    s_ckpt: u64,
    dq: u64,
    dk: u64,
    dv: u64,
    dalpha: u64,
    dbeta: u64,
    bh: u32,
    seq_len: u32,
    state_rule: u32,
    nonlin_c: f32,
    surp_gain: f32,
    skip_gain: f32,
    local_gain: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bq = unsafe { s.borrow_device_ptr(q, 1) };
        let bk = unsafe { s.borrow_device_ptr(k, 1) };
        let bv = unsafe { s.borrow_device_ptr(v, 1) };
        let ba = unsafe { s.borrow_device_ptr(alpha, 1) };
        let bb = unsafe { s.borrow_device_ptr(beta, 1) };
        let bdy = unsafe { s.borrow_device_ptr(dy, 1) };
        let bck = unsafe { s.borrow_device_ptr(s_ckpt, 1) };
        let bdq = unsafe { s.borrow_device_ptr(dq, 1) };
        let bdk = unsafe { s.borrow_device_ptr(dk, 1) };
        let bdv = unsafe { s.borrow_device_ptr(dv, 1) };
        let bda = unsafe { s.borrow_device_ptr(dalpha, 1) };
        let bdb = unsafe { s.borrow_device_ptr(dbeta, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.invented_mixer_bwd_async(
            &bq, &bk, &bv, &ba, &bb, &bdy, &bck, &bdq, &bdk, &bdv, &bda, &bdb, bh, seq_len,
            state_rule, nonlin_c, surp_gain, skip_gain, local_gain,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M79 Generate `count` canonicalized, 128-bit deduplicated sequence-mixer equations from
/// `crates/strata-invent::MixerEquationGenerator`.
///
/// # Safety
/// Output buffers must have capacity for `count` records (`4 u32`, `6 f32`, `2 u64`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_generate_mixer_candidates(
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
    let mut mgen = MixerEquationGenerator::new(seed);
    let eqs = mgen.generate_unique(n);
    let actual = eqs.len().min(n);
    let modes_out = unsafe { slice::from_raw_parts_mut(out_modes, actual * 4) };
    let params_out = unsafe { slice::from_raw_parts_mut(out_params, actual * 6) };
    let hashes_out = unsafe { slice::from_raw_parts_mut(out_hashes, actual * 2) };
    for (i, eq) in eqs.iter().take(actual).enumerate() {
        let (m, p) = eq.to_descriptor();
        modes_out[i * 4..(i + 1) * 4].copy_from_slice(&m);
        params_out[i * 6..(i + 1) * 6].copy_from_slice(&p);
        let h = eq.canonical_hash().0;
        hashes_out[i * 2] = (h >> 64) as u64;
        hashes_out[i * 2 + 1] = h as u64;
    }
    unsafe {
        *out_dups_skipped = mgen.duplicates_skipped as u32;
    }
    actual as i32
}

/// M79 Audit `strata_rt_invented_mixer_fwd` & `strata_rt_invented_mixer_bwd` across all 6 SM
/// targets (`sm_75..sm_100a`) via real NVIDIA `cuLink*`, returning `(max_regs, total_spills)`.
///
/// # Safety
/// `out_regs` and `out_spills` must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_audit_invented_mixer_6arch(
    out_regs: *mut u32,
    out_spills: *mut u32,
) -> i32 {
    if out_regs.is_null() || out_spills.is_null() {
        return -1;
    }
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
            let ptx = emit_invented_mixer_only_ptx(target).map_err(|e| e.to_string())?;
            let (cubin, log) = s
                .compile_ptx_for_target_with_opts(&ptx, target, None)
                .map_err(|e| e.to_string())?;
            if cubin.len() < 4 || &cubin[..4] != b"\x7fELF" {
                return Err(format!("non-ELF mixer CUBIN for {}", target.sm_str()));
            }
            let st_m = parse_ptxas_log(&log);
            max_regs = max_regs.max(st_m.max_registers);
            total_spills = total_spills
                .saturating_add(st_m.max_lmem_bytes)
                .saturating_add(st_m.total_spill_stores)
                .saturating_add(st_m.total_spill_loads)
                .saturating_add(st_m.max_stack_frame_bytes);
        }
        unsafe {
            *out_regs = max_regs;
            *out_spills = total_spills;
        }
        Ok(())
    })
}

/// M79 Export a verified winning sequence-mixer `.str` program (`std/invented/mixer_v1.str`).
///
/// # Safety
/// `modes_ptr` (4 `u32`), `params_ptr` (6 `f32`), and NUL-terminated UTF-8 `out_path` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_export_mixer_str(
    modes_ptr: *const u32,
    params_ptr: *const f32,
    d_head: u32,
    out_path: *const c_char,
) -> i32 {
    if modes_ptr.is_null() || params_ptr.is_null() || out_path.is_null() {
        return -1;
    }
    let modes = unsafe { slice::from_raw_parts(modes_ptr, 4) };
    let params = unsafe { slice::from_raw_parts(params_ptr, 6) };
    let Ok(path_str) = (unsafe { CStr::from_ptr(out_path) }).to_str() else {
        return -2;
    };
    let eq = MixerEquation {
        name: "strata_invented_mixer_v1".to_owned(),
        state_rule: match modes[0] {
            1 => MixerStateRule::DeltaRule,
            2 => MixerStateRule::NonlinearTanhDelta,
            3 => MixerStateRule::SurpriseGatedDelta,
            4 => MixerStateRule::SurpriseDecayDelta,
            _ => MixerStateRule::LinearDecay,
        },
        key_norm: match modes[1] {
            1 => KeyNormRule::FwhtL2Norm,
            2 => KeyNormRule::SiluL2Norm,
            3 => KeyNormRule::QuadraticL2Norm,
            _ => KeyNormRule::L2Norm,
        },
        local_mix: match modes[2] {
            1 => LocalMixRule::CausalConv2,
            2 => LocalMixRule::CausalConv4,
            3 => LocalMixRule::FusedLocalAttn4,
            4 => LocalMixRule::Conv4PlusLocalAttn4,
            _ => LocalMixRule::None,
        },
        readout: match modes[3] {
            1 => MixerReadoutRule::SigmoidGateRms,
            2 => MixerReadoutRule::SharpenedSiluGate,
            _ => MixerReadoutRule::SiluGateRms,
        },
        beta_max: params[0],
        nonlin_c: params[1],
        surprise_gain: params[2],
        skip_gain: params[3],
        local_gain: params[4],
        decay_bias: params[5],
    };
    let Ok((src, _module)) = compile_mixer_equation_str(&eq, d_head.max(32) as usize) else {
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

/// M80 Sub-1-Bit LUT-Native Multiplication-Free SRAM Gather-Add Forward (`0.50 / 0.67 / 0.75 bpw`).
///
/// # Safety
/// All non-zero GPU pointers must be valid allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_lut_vq_fwd(
    x_ptr: u64,
    codes_ptr: u64,
    cb_ptr: u64,
    scales_ptr: u64,
    y_ptr: u64,
    y_unscaled_ptr: u64,
    m: u32,
    n: u32,
    k: u32,
    g_dim: u32,
    is_u6: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x_ptr, 1) };
        let bc = unsafe { s.borrow_device_ptr(codes_ptr, 1) };
        let bcb = unsafe { s.borrow_device_ptr(cb_ptr, 1) };
        let bs = unsafe { s.borrow_device_ptr(scales_ptr, 1) };
        let by = unsafe { s.borrow_device_ptr(y_ptr, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.lut_vq_fwd_async(
            &bx,
            &bc,
            &bcb,
            &bs,
            &by,
            y_unscaled_ptr,
            m,
            n,
            k,
            g_dim,
            is_u6 != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M80 Atomic-Free Global STE Backward for Sub-1-Bit LUT-VQ (`dX`, `dC`).
///
/// # Safety
/// All GPU pointers must be valid allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_lut_vq_bwd(
    x_ptr: u64,
    dy_ptr: u64,
    codes_ptr: u64,
    cb_ptr: u64,
    scales_ptr: u64,
    dx_ptr: u64,
    dc_ptr: u64,
    gcode_scratch_ptr: u64,
    m: u32,
    n: u32,
    k: u32,
    g_dim: u32,
    is_u6: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x_ptr, 1) };
        let bdy = unsafe { s.borrow_device_ptr(dy_ptr, 1) };
        let bc = unsafe { s.borrow_device_ptr(codes_ptr, 1) };
        let bcb = unsafe { s.borrow_device_ptr(cb_ptr, 1) };
        let bs = unsafe { s.borrow_device_ptr(scales_ptr, 1) };
        let bdx = unsafe { s.borrow_device_ptr(dx_ptr, 1) };
        let bdc = unsafe { s.borrow_device_ptr(dc_ptr, 1) };
        let bgc = unsafe { s.borrow_device_ptr(gcode_scratch_ptr, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.lut_vq_bwd_async(
            &bx,
            &bdy,
            &bc,
            &bcb,
            &bs,
            &bdx,
            &bdc,
            &bgc,
            m,
            n,
            k,
            g_dim,
            is_u6 != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M80 Pack row-major `u8` codes `[N, G]` into GPU-coalesced `[G_quad, N]` (`is_u6==0`) or
/// exact 6-bit `[G_16, 3, N]` (`is_u6==1`) `u32` buffer on CPU.
///
/// # Safety
/// `indices_ptr` must hold `rows * num_blocks` bytes and `out_packed_ptr` must hold at least
/// `out_capacity_u32` `u32` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_lut_vq_pack_codes(
    indices_ptr: *const u8,
    rows: u32,
    num_blocks: u32,
    is_u6: u32,
    out_packed_ptr: *mut u32,
    out_capacity_u32: u32,
) -> i32 {
    if indices_ptr.is_null() || out_packed_ptr.is_null() {
        return -1;
    }
    let r = rows as usize;
    let g = num_blocks as usize;
    let idx = unsafe { slice::from_raw_parts(indices_ptr, r * g) };
    let packed = if is_u6 != 0 {
        pack_lut_codes_u6_coalesced(idx, r, g)
    } else {
        pack_lut_codes_u8_coalesced(idx, r, g)
    };
    if packed.len() > out_capacity_u32 as usize {
        return -2;
    }
    let out = unsafe { slice::from_raw_parts_mut(out_packed_ptr, packed.len()) };
    out.copy_from_slice(&packed);
    packed.len() as i32
}

/// M80 6-Arch (`sm_75..sm_100a`) real NVIDIA `cuLink*` ELF64 CUBIN spill audit for all LUT-VQ kernels.
///
/// # Safety
/// `out_regs` and `out_spills` must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_audit_lut_vq_6arch(
    out_regs: *mut u32,
    out_spills: *mut u32,
) -> i32 {
    if out_regs.is_null() || out_spills.is_null() {
        return -1;
    }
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
            let ptx = emit_lut_vq_only_ptx(target).map_err(|e| e.to_string())?;
            let (cubin, log) = s
                .compile_ptx_for_target_with_opts(&ptx, target, None)
                .map_err(|e| e.to_string())?;
            if cubin.len() < 4 || &cubin[..4] != b"\x7fELF" {
                return Err(format!("non-ELF LUT-VQ CUBIN for {}", target.sm_str()));
            }
            let st_l = parse_ptxas_log(&log);
            max_regs = max_regs.max(st_l.max_registers);
            total_spills = total_spills
                .saturating_add(st_l.max_lmem_bytes)
                .saturating_add(st_l.total_spill_stores)
                .saturating_add(st_l.total_spill_loads)
                .saturating_add(st_l.max_stack_frame_bytes);
        }
        unsafe {
            *out_regs = max_regs;
            *out_spills = total_spills;
        }
        Ok(())
    })
}

// =============================================================================
// Milestone 81 — On-the-Fly Procedural Weight Synthesis Fwd/Bwd & 6-Arch Audit
// =============================================================================

/// M81 On-the-Fly Procedural Weight Synthesis Forward (`0` dense HBM weight reads!).
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_procedural_gemm_fwd(
    x: u64,
    a: u64,
    b: u64,
    u: u64,
    v: u64,
    theta: u64,
    z_scratch: u64,
    h_scratch: u64,
    y: u64,
    m: u32,
    n1: u32,
    n2: u32,
    k1: u32,
    k2: u32,
    p_terms: u32,
    rank: u32,
    h_len: u32,
    gamma: f32,
    fp16_weights: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x, 1) };
        let ba = unsafe { s.borrow_device_ptr(a, 1) };
        let bb = unsafe { s.borrow_device_ptr(b, 1) };
        let bu = unsafe { s.borrow_device_ptr(u, 1) };
        let bv = unsafe { s.borrow_device_ptr(v, 1) };
        let bt = unsafe { s.borrow_device_ptr(theta, 1) };
        let bz = unsafe { s.borrow_device_ptr(z_scratch, 1) };
        let bh = unsafe { s.borrow_device_ptr(h_scratch, 1) };
        let by = unsafe { s.borrow_device_ptr(y, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.procedural_gemm_fwd_async(
            &bx,
            &ba,
            &bb,
            &bu,
            &bv,
            &bt,
            &bz,
            &bh,
            &by,
            m,
            n1,
            n2,
            k1,
            k2,
            p_terms,
            rank,
            h_len,
            gamma,
            fp16_weights != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M81 Exact Analytical On-the-Fly Micro-Hash Backward (`dX += dY @ W_hash` & `dTheta`).
///
/// # Safety
/// All device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_procedural_hash_bwd(
    x: u64,
    dy: u64,
    theta: u64,
    dx: u64,
    dtheta: u64,
    ghash_scratch: u64,
    m: u32,
    n: u32,
    k: u32,
    h_len: u32,
    gamma: f32,
    need_dx: u32,
    need_dtheta: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x, 1) };
        let bdy = unsafe { s.borrow_device_ptr(dy, 1) };
        let bt = unsafe { s.borrow_device_ptr(theta, 1) };
        let bdx = unsafe { s.borrow_device_ptr(dx, 1) };
        let bdt = unsafe { s.borrow_device_ptr(dtheta, 1) };
        let bgh = unsafe { s.borrow_device_ptr(ghash_scratch, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.procedural_hash_bwd_async(
            &bx,
            &bdy,
            &bt,
            &bdx,
            &bdt,
            &bgh,
            m,
            n,
            k,
            h_len,
            gamma,
            need_dx != 0,
            need_dtheta != 0,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M81 6-Arch (`sm_75..sm_100a`) real NVIDIA `cuLink*` ELF64 CUBIN spill audit for all Procedural GEMM kernels.
///
/// # Safety
/// `out_regs` and `out_spills` must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_audit_procedural_6arch(
    out_regs: *mut u32,
    out_spills: *mut u32,
) -> i32 {
    if out_regs.is_null() || out_spills.is_null() {
        return -1;
    }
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
            let ptx = emit_procedural_gemm_only_ptx(target).map_err(|e| e.to_string())?;
            let (cubin, log) = s
                .compile_ptx_for_target_with_opts(&ptx, target, None)
                .map_err(|e| e.to_string())?;
            if cubin.len() < 4 || &cubin[..4] != b"\x7fELF" {
                return Err(format!("non-ELF Procedural CUBIN for {}", target.sm_str()));
            }
            let st_l = parse_ptxas_log(&log);
            max_regs = max_regs.max(st_l.max_registers);
            total_spills = total_spills
                .saturating_add(st_l.max_lmem_bytes)
                .saturating_add(st_l.total_spill_stores)
                .saturating_add(st_l.total_spill_loads)
                .saturating_add(st_l.max_stack_frame_bytes);
        }
        unsafe {
            *out_regs = max_regs;
            *out_spills = total_spills;
        }
        Ok(())
    })
}

/// M83 Single-Kernel `30 KiB` SRAM-Resident Nonlinear `TTT-MLP` / `TTT-SwiGLU` Forward
/// (`TTT-SGD-Mom` & 2-Step In-SRAM Newton-Schulz `TTT-Muon`).
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_ttt_living_fwd_d32(
    q: u64,
    k: u64,
    v: u64,
    eta: u64,
    lambda: u64,
    state_in: u64,
    out: u64,
    state_out: u64,
    ckpt: u64,
    bh: u32,
    seq_len: u32,
    b_ttt: u32,
    act_mode: u32,
    opt_mode: u32,
    mu: f32,
    ckpt_stride: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bq = unsafe { s.borrow_device_ptr(q, 1) };
        let bk = unsafe { s.borrow_device_ptr(k, 1) };
        let bv = unsafe { s.borrow_device_ptr(v, 1) };
        let be = unsafe { s.borrow_device_ptr(eta, 1) };
        let bl = unsafe { s.borrow_device_ptr(lambda, 1) };
        let bsi = unsafe { s.borrow_device_ptr(state_in, 1) };
        let bo = unsafe { s.borrow_device_ptr(out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.ttt_living_fwd_d32_async(
            &bq,
            &bk,
            &bv,
            &be,
            &bl,
            &bsi,
            &bo,
            state_out,
            ckpt,
            bh,
            seq_len,
            b_ttt,
            act_mode,
            opt_mode,
            mu,
            ckpt_stride,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M83 Vectorized `v4.f32` Fast-Weight State Snapshot & Speculative Rollback (`< 5 us`, `0.00e0`).
///
/// # Safety
/// `src` and `dst` must be valid 16-byte-aligned GPU allocations holding `num_floats` `f32`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_ttt_state_copy(
    src: u64,
    dst: u64,
    num_floats: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bs = unsafe { s.borrow_device_ptr(src, 1) };
        let bd = unsafe { s.borrow_device_ptr(dst, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.ttt_state_copy_async(&bs, &bd, num_floats);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M83 6-Arch (`sm_75..sm_100a`) real NVIDIA `cuLink*` ELF64 CUBIN spill audit for SRAM TTT Forward.
///
/// # Safety
/// `out_regs` and `out_spills` must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_audit_ttt_sram_6arch(
    out_regs: *mut u32,
    out_spills: *mut u32,
) -> i32 {
    if out_regs.is_null() || out_spills.is_null() {
        return -1;
    }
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
            let ptx = emit_ttt_sram_only_ptx(target).map_err(|e| e.to_string())?;
            let (cubin, log) = s
                .compile_ptx_for_target_with_opts(&ptx, target, None)
                .map_err(|e| e.to_string())?;
            if cubin.len() < 4 || &cubin[..4] != b"\x7fELF" {
                return Err(format!("non-ELF TTT SRAM CUBIN for {}", target.sm_str()));
            }
            let st_l = parse_ptxas_log(&log);
            max_regs = max_regs.max(st_l.max_registers);
            total_spills = total_spills
                .saturating_add(st_l.max_lmem_bytes)
                .saturating_add(st_l.total_spill_stores)
                .saturating_add(st_l.total_spill_loads)
                .saturating_add(st_l.max_stack_frame_bytes);
        }
        unsafe {
            *out_regs = max_regs;
            *out_spills = total_spills;
        }
        Ok(())
    })
}

/// M84 Single-Kernel `46.5 KiB` Static-SRAM Exact Second-Order Bilevel TTT Meta-Backward.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_ttt_living_bwd_d32(
    q: u64,
    k: u64,
    v: u64,
    eta: u64,
    lambda: u64,
    ckpt: u64,
    dout: u64,
    dstate_out: u64,
    dq: u64,
    dk: u64,
    dv: u64,
    deta: u64,
    dlambda: u64,
    dstate_in: u64,
    w_scratch: u64,
    bh: u32,
    seq_len: u32,
    b_ttt: u32,
    act_mode: u32,
    opt_mode: u32,
    mu: f32,
    ckpt_stride: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bq = unsafe { s.borrow_device_ptr(q, 1) };
        let bk = unsafe { s.borrow_device_ptr(k, 1) };
        let bv = unsafe { s.borrow_device_ptr(v, 1) };
        let be = unsafe { s.borrow_device_ptr(eta, 1) };
        let bl = unsafe { s.borrow_device_ptr(lambda, 1) };
        let bck = unsafe { s.borrow_device_ptr(ckpt, 1) };
        let bdo = unsafe { s.borrow_device_ptr(dout, 1) };
        let bdq = unsafe { s.borrow_device_ptr(dq, 1) };
        let bdk = unsafe { s.borrow_device_ptr(dk, 1) };
        let bdv = unsafe { s.borrow_device_ptr(dv, 1) };
        let bde = unsafe { s.borrow_device_ptr(deta, 1) };
        let bdl = unsafe { s.borrow_device_ptr(dlambda, 1) };
        let bws = unsafe { s.borrow_device_ptr(w_scratch, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.ttt_living_bwd_d32_async(
            &bq,
            &bk,
            &bv,
            &be,
            &bl,
            &bck,
            &bdo,
            dstate_out,
            &bdq,
            &bdk,
            &bdv,
            &bde,
            &bdl,
            dstate_in,
            &bws,
            bh,
            seq_len,
            b_ttt,
            act_mode,
            opt_mode,
            mu,
            ckpt_stride,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M84 6-Arch (`sm_75..sm_100a`) real NVIDIA `cuLink*` ELF64 CUBIN spill audit for Bilevel TTT Backward.
///
/// # Safety
/// `out_regs` and `out_spills` must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_audit_ttt_bwd_6arch(
    out_regs: *mut u32,
    out_spills: *mut u32,
) -> i32 {
    if out_regs.is_null() || out_spills.is_null() {
        return -1;
    }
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
            let ptx = emit_ttt_bwd_only_ptx(target).map_err(|e| e.to_string())?;
            let (cubin, log) = s
                .compile_ptx_for_target_with_opts(&ptx, target, None)
                .map_err(|e| e.to_string())?;
            if cubin.len() < 4 || &cubin[..4] != b"\x7fELF" {
                return Err(format!("non-ELF TTT Bwd CUBIN for {}", target.sm_str()));
            }
            let st_l = parse_ptxas_log(&log);
            max_regs = max_regs.max(st_l.max_registers);
            total_spills = total_spills
                .saturating_add(st_l.max_lmem_bytes)
                .saturating_add(st_l.total_spill_stores)
                .saturating_add(st_l.total_spill_loads)
                .saturating_add(st_l.max_stack_frame_bytes);
        }
        unsafe {
            *out_regs = max_regs;
            *out_spills = total_spills;
        }
        Ok(())
    })
}

// =============================================================================
// Milestone 86 — Generalized Meta-Invented Plasticity Fwd/Bwd & Discovery FFI
// =============================================================================

/// M86 Generalized Invented-Plasticity `30.5 KiB` SRAM Forward (`D = 32`).
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_ttt_plastic_fwd_d32(
    q: u64,
    k: u64,
    v: u64,
    eta: u64,
    lambda: u64,
    state_in: u64,
    out: u64,
    state_out: u64,
    ckpt: u64,
    bh: u32,
    seq_len: u32,
    b_ttt: u32,
    act_mode: u32,
    ckpt_stride: u32,
    mu: f32,
    err_clip_c: f32,
    surp_gamma: f32,
    surp_beta: f32,
    spec_rho: f32,
    anchor_kappa: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bq = unsafe { s.borrow_device_ptr(q, 1) };
        let bk = unsafe { s.borrow_device_ptr(k, 1) };
        let bv = unsafe { s.borrow_device_ptr(v, 1) };
        let be = unsafe { s.borrow_device_ptr(eta, 1) };
        let bl = unsafe { s.borrow_device_ptr(lambda, 1) };
        let bsi = unsafe { s.borrow_device_ptr(state_in, 1) };
        let bo = unsafe { s.borrow_device_ptr(out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.ttt_plastic_fwd_d32_async(
            &bq,
            &bk,
            &bv,
            &be,
            &bl,
            &bsi,
            &bo,
            state_out,
            ckpt,
            bh,
            seq_len,
            b_ttt,
            act_mode,
            ckpt_stride,
            mu,
            err_clip_c,
            surp_gamma,
            surp_beta,
            spec_rho,
            anchor_kappa,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M86 Generalized Invented-Plasticity `46.5 KiB` SRAM Exact Second-Order Bilevel Backward.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_ttt_plastic_bwd_d32(
    q: u64,
    k: u64,
    v: u64,
    eta: u64,
    lambda: u64,
    state_in: u64,
    ckpt: u64,
    dout: u64,
    dstate_out: u64,
    dq: u64,
    dk: u64,
    dv: u64,
    deta: u64,
    dlambda: u64,
    dstate_in: u64,
    w_scratch: u64,
    bh: u32,
    seq_len: u32,
    b_ttt: u32,
    act_mode: u32,
    ckpt_stride: u32,
    mu: f32,
    err_clip_c: f32,
    surp_gamma: f32,
    surp_beta: f32,
    spec_rho: f32,
    anchor_kappa: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bq = unsafe { s.borrow_device_ptr(q, 1) };
        let bk = unsafe { s.borrow_device_ptr(k, 1) };
        let bv = unsafe { s.borrow_device_ptr(v, 1) };
        let be = unsafe { s.borrow_device_ptr(eta, 1) };
        let bl = unsafe { s.borrow_device_ptr(lambda, 1) };
        let bsi = unsafe { s.borrow_device_ptr(state_in, 1) };
        let bck = unsafe { s.borrow_device_ptr(ckpt, 1) };
        let bdo = unsafe { s.borrow_device_ptr(dout, 1) };
        let bdq = unsafe { s.borrow_device_ptr(dq, 1) };
        let bdk = unsafe { s.borrow_device_ptr(dk, 1) };
        let bdv = unsafe { s.borrow_device_ptr(dv, 1) };
        let bde = unsafe { s.borrow_device_ptr(deta, 1) };
        let bdl = unsafe { s.borrow_device_ptr(dlambda, 1) };
        let bws = unsafe { s.borrow_device_ptr(w_scratch, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.ttt_plastic_bwd_d32_async(
            &bq,
            &bk,
            &bv,
            &be,
            &bl,
            &bsi,
            &bck,
            &bdo,
            dstate_out,
            &bdq,
            &bdk,
            &bdv,
            &bde,
            &bdl,
            dstate_in,
            &bws,
            bh,
            seq_len,
            b_ttt,
            act_mode,
            ckpt_stride,
            mu,
            err_clip_c,
            surp_gamma,
            surp_beta,
            spec_rho,
            anchor_kappa,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M86 Generate `count` algebraically canonicalized, stability-verified unique plasticity rules.
///
/// # Safety
/// Output buffers must have capacity `count` (`out_act`), `count * 6` (`out_params`), `count * 2` (`out_hashes`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_generate_ttt_plastic_candidates(
    seed: u64,
    count: u32,
    out_act: *mut u32,
    out_params: *mut f32,
    out_hashes: *mut u64,
    out_written: *mut u32,
) -> i32 {
    if out_act.is_null() || out_params.is_null() || out_hashes.is_null() || out_written.is_null() {
        return -1;
    }
    let mut generator = TttPlasticityGenerator::new(seed);
    let cands = generator.generate_unique(count as usize);
    let n = cands.len();
    let act_sl = unsafe { slice::from_raw_parts_mut(out_act, n) };
    let par_sl = unsafe { slice::from_raw_parts_mut(out_params, n * 6) };
    let h_sl = unsafe { slice::from_raw_parts_mut(out_hashes, n * 2) };
    for (i, eq) in cands.iter().enumerate() {
        act_sl[i] = eq.act_rule as u32;
        par_sl[i * 6..i * 6 + 6].copy_from_slice(&eq.to_param_array());
        let h = eq.canonical_hash().0;
        h_sl[i * 2] = h as u64;
        h_sl[i * 2 + 1] = (h >> 64) as u64;
    }
    unsafe {
        *out_written = n as u32;
    }
    0
}

/// M86 Compile, IR-verify, and export a winning plasticity equation to a `.str` file!
///
/// # Safety
/// `params_ptr` must point to 6 `f32`s and `out_path` must be a valid NUL-terminated UTF-8 path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_export_ttt_plastic_str(
    act_mode: u32,
    params_ptr: *const f32,
    out_path: *const c_char,
) -> i32 {
    if params_ptr.is_null() || out_path.is_null() {
        return -1;
    }
    let p_sl = unsafe { slice::from_raw_parts(params_ptr, 6) };
    let params = [p_sl[0], p_sl[1], p_sl[2], p_sl[3], p_sl[4], p_sl[5]];
    let eq = TttPlasticityEquation::from_raw(act_mode, params);
    let Ok((src, _module)) = compile_ttt_plasticity_str(&eq) else {
        return -2;
    };
    let Ok(path_str) = unsafe { CStr::from_ptr(out_path) }.to_str() else {
        return -3;
    };
    if let Some(parent) = std::path::Path::new(path_str).parent()
        && let Err(_e) = std::fs::create_dir_all(parent)
    {
        return -4;
    }
    if std::fs::write(path_str, src).is_err() {
        return -5;
    }
    0
}

/// M86 6-Arch (`sm_75..sm_100a`) real NVIDIA `cuLink*` ELF64 CUBIN spill audit for Plasticity Fwd+Bwd.
///
/// # Safety
/// `out_regs` and `out_spills` must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_audit_ttt_plastic_6arch(
    out_regs: *mut u32,
    out_spills: *mut u32,
) -> i32 {
    if out_regs.is_null() || out_spills.is_null() {
        return -1;
    }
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
            let ptx = emit_ttt_plastic_only_ptx(target).map_err(|e| e.to_string())?;
            let (cubin, log) = s
                .compile_ptx_for_target_with_opts(&ptx, target, None)
                .map_err(|e| e.to_string())?;
            if cubin.len() < 4 || &cubin[..4] != b"\x7fELF" {
                return Err(format!("non-ELF TTT Plastic CUBIN for {}", target.sm_str()));
            }
            let st_l = parse_ptxas_log(&log);
            max_regs = max_regs.max(st_l.max_registers);
            total_spills = total_spills
                .saturating_add(st_l.max_lmem_bytes)
                .saturating_add(st_l.total_spill_stores)
                .saturating_add(st_l.total_spill_loads)
                .saturating_add(st_l.max_stack_frame_bytes);
        }
        unsafe {
            *out_regs = max_regs;
            *out_spills = total_spills;
        }
        Ok(())
    })
}

// =============================================================================
// Milestone 97 — Continuous Latent Thought & Adaptive Recurrent Depth FFI
// =============================================================================

/// M97 Fused Continuous Latent-Thought Tick Forward (`h_new`, `p_halt`, `delta_k`, `aux_norms`).
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_latent_thought_tick_fwd(
    h_prev: u64,
    h_0: u64,
    h_delta: u64,
    scale: u64,
    shift: u64,
    w_halt: u64,
    active_mask: u64,
    h_new: u64,
    p_halt: u64,
    delta_k: u64,
    aux_norms: u64,
    n_tok: u32,
    hdim: u32,
    b_halt: f32,
    alpha_anchor: f32,
    gamma_conv: f32,
    eps: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b_hp = unsafe { s.borrow_device_ptr(h_prev, 1) };
        let b_h0 = unsafe { s.borrow_device_ptr(h_0, 1) };
        let b_hd = unsafe { s.borrow_device_ptr(h_delta, 1) };
        let b_sc = unsafe { s.borrow_device_ptr(scale, 1) };
        let b_sh = unsafe { s.borrow_device_ptr(shift, 1) };
        let b_wh = unsafe { s.borrow_device_ptr(w_halt, 1) };
        let b_hn = unsafe { s.borrow_device_ptr(h_new, 1) };
        let b_ph = unsafe { s.borrow_device_ptr(p_halt, 1) };
        let b_dk = unsafe { s.borrow_device_ptr(delta_k, 1) };
        let b_an = unsafe { s.borrow_device_ptr(aux_norms, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.latent_thought_tick_fwd_async(
            &b_hp,
            &b_h0,
            &b_hd,
            &b_sc,
            &b_sh,
            &b_wh,
            active_mask,
            &b_hn,
            &b_ph,
            &b_dk,
            &b_an,
            n_tok,
            hdim,
            b_halt,
            alpha_anchor,
            gamma_conv,
            eps,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M97 Exact Analytical Backward for Continuous Latent-Thought Tick.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_latent_thought_tick_bwd(
    h_prev: u64,
    h_delta: u64,
    h_new: u64,
    scale: u64,
    w_halt: u64,
    p_halt: u64,
    aux_norms: u64,
    dh_new: u64,
    dp_halt: u64,
    ddelta_k: u64,
    dh_prev: u64,
    dh_0: u64,
    dh_delta: u64,
    dscale: u64,
    dshift: u64,
    dw_halt: u64,
    db_halt: u64,
    n_tok: u32,
    hdim: u32,
    alpha_anchor: f32,
    gamma_conv: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b_hp = unsafe { s.borrow_device_ptr(h_prev, 1) };
        let b_hd = unsafe { s.borrow_device_ptr(h_delta, 1) };
        let b_hn = unsafe { s.borrow_device_ptr(h_new, 1) };
        let b_sc = unsafe { s.borrow_device_ptr(scale, 1) };
        let b_wh = unsafe { s.borrow_device_ptr(w_halt, 1) };
        let b_ph = unsafe { s.borrow_device_ptr(p_halt, 1) };
        let b_an = unsafe { s.borrow_device_ptr(aux_norms, 1) };
        let b_dhn = unsafe { s.borrow_device_ptr(dh_new, 1) };
        let b_dph = unsafe { s.borrow_device_ptr(dp_halt, 1) };
        let b_ddk = unsafe { s.borrow_device_ptr(ddelta_k, 1) };
        let b_dhp = unsafe { s.borrow_device_ptr(dh_prev, 1) };
        let b_dh0 = unsafe { s.borrow_device_ptr(dh_0, 1) };
        let b_dhd = unsafe { s.borrow_device_ptr(dh_delta, 1) };
        let b_dsc = unsafe { s.borrow_device_ptr(dscale, 1) };
        let b_dsh = unsafe { s.borrow_device_ptr(dshift, 1) };
        let b_dwh = unsafe { s.borrow_device_ptr(dw_halt, 1) };
        let b_dbh = unsafe { s.borrow_device_ptr(db_halt, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.latent_thought_tick_bwd_async(
            &b_hp,
            &b_hd,
            &b_hn,
            &b_sc,
            &b_wh,
            &b_ph,
            &b_an,
            &b_dhn,
            &b_dph,
            &b_ddk,
            &b_dhp,
            &b_dh0,
            &b_dhd,
            &b_dsc,
            &b_dsh,
            &b_dwh,
            &b_dbh,
            n_tok,
            hdim,
            alpha_anchor,
            gamma_conv,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M97 Exact Stick-Breaking Expected-Depth Mixture + KL Ponder Prior Forward.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_latent_thought_mix_fwd(
    h_stack: u64,
    p_halt: u64,
    q_prior: u64,
    h_out: u64,
    w_out: u64,
    e_ticks: u64,
    kl_out: u64,
    k_max: u32,
    n_tok: u32,
    hdim: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b_hs = unsafe { s.borrow_device_ptr(h_stack, 1) };
        let b_ph = unsafe { s.borrow_device_ptr(p_halt, 1) };
        let b_qp = unsafe { s.borrow_device_ptr(q_prior, 1) };
        let b_ho = unsafe { s.borrow_device_ptr(h_out, 1) };
        let b_wo = unsafe { s.borrow_device_ptr(w_out, 1) };
        let b_et = unsafe { s.borrow_device_ptr(e_ticks, 1) };
        let b_kl = unsafe { s.borrow_device_ptr(kl_out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.latent_thought_mix_fwd_async(
            &b_hs, &b_ph, &b_qp, &b_ho, &b_wo, &b_et, &b_kl, k_max, n_tok, hdim,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M97 Exact Reverse-Scan Analytical Backward for Stick-Breaking Mixture + KL Prior.
///
/// # Safety
/// All non-zero device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_latent_thought_mix_bwd(
    h_stack: u64,
    p_halt: u64,
    w_out: u64,
    q_prior: u64,
    dh_out: u64,
    dw_ext: u64,
    de_ticks: u64,
    dkl: u64,
    dh_stack: u64,
    dp_halt: u64,
    k_max: u32,
    n_tok: u32,
    hdim: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let b_hs = unsafe { s.borrow_device_ptr(h_stack, 1) };
        let b_ph = unsafe { s.borrow_device_ptr(p_halt, 1) };
        let b_wo = unsafe { s.borrow_device_ptr(w_out, 1) };
        let b_qp = unsafe { s.borrow_device_ptr(q_prior, 1) };
        let b_dho = unsafe { s.borrow_device_ptr(dh_out, 1) };
        let b_det = unsafe { s.borrow_device_ptr(de_ticks, 1) };
        let b_dkl = unsafe { s.borrow_device_ptr(dkl, 1) };
        let b_dhs = unsafe { s.borrow_device_ptr(dh_stack, 1) };
        let b_dph = unsafe { s.borrow_device_ptr(dp_halt, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.latent_thought_mix_bwd_async(
            &b_hs, &b_ph, &b_wo, &b_qp, &b_dho, dw_ext, &b_det, &b_dkl, &b_dhs, &b_dph, k_max,
            n_tok, hdim,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

// =============================================================================
// Milestone 98 — Tokenizer-Free Dynamic Entropy Byte-Patching FFI
// =============================================================================

/// M98 1-Warp-Per-Byte FP32 Shannon Entropy `H[n_bytes]`.
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strata_py_byte_entropy_f32(
    logits: u64,
    entropy: u64,
    n_bytes: u32,
    vocab: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bl = unsafe { s.borrow_device_ptr(logits, 1) };
        let be = unsafe { s.borrow_device_ptr(entropy, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.byte_entropy_f32_async(&bl, &be, n_bytes, vocab);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M98 Per-sequence causal dynamic entropy patch boundary scanner.
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_byte_patch_boundaries(
    entropy: u64,
    boundaries: u64,
    patch_counts: u64,
    batch: u32,
    seq_len: u32,
    max_patch_len: u32,
    h_thresh: f32,
    delta_thresh: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let be = unsafe { s.borrow_device_ptr(entropy, 1) };
        let bb = unsafe { s.borrow_device_ptr(boundaries, 1) };
        let bc = unsafe { s.borrow_device_ptr(patch_counts, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.byte_patch_boundaries_async(
            &be,
            &bb,
            &bc,
            batch,
            seq_len,
            max_patch_len,
            h_thresh,
            delta_thresh,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M98 Zero-padding Jagged CSR attention-weighted byte-to-patch pooling forward.
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_byte_csr_pool_fwd(
    x: u64,
    scores: u64,
    offsets: u64,
    out: u64,
    weights: u64,
    num_patches: u32,
    hdim: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x, 1) };
        let bs = unsafe { s.borrow_device_ptr(scores, 1) };
        let bo = unsafe { s.borrow_device_ptr(offsets, 1) };
        let bp = unsafe { s.borrow_device_ptr(out, 1) };
        let bw = unsafe { s.borrow_device_ptr(weights, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .byte_csr_pool_fwd_async(&bx, &bs, &bo, &bp, &bw, num_patches, hdim);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M98 Atomic-free exact analytical backward for CSR byte-to-patch pooling.
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_byte_csr_pool_bwd(
    x: u64,
    weights: u64,
    offsets: u64,
    dp: u64,
    dx: u64,
    dscores: u64,
    num_patches: u32,
    hdim: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x, 1) };
        let bw = unsafe { s.borrow_device_ptr(weights, 1) };
        let bo = unsafe { s.borrow_device_ptr(offsets, 1) };
        let bdp = unsafe { s.borrow_device_ptr(dp, 1) };
        let bdx = unsafe { s.borrow_device_ptr(dx, 1) };
        let bds = unsafe { s.borrow_device_ptr(dscores, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res =
            st.kernels
                .byte_csr_pool_bwd_async(&bx, &bw, &bo, &bdp, &bdx, &bds, num_patches, hdim);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M98 Strictly-causal gated patch-to-byte unpool forward.
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_byte_patch_unpool_fwd(
    x: u64,
    patches: u64,
    gate: u64,
    src_patch: u64,
    y: u64,
    total_bytes: u32,
    hdim: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x, 1) };
        let bp = unsafe { s.borrow_device_ptr(patches, 1) };
        let bg = unsafe { s.borrow_device_ptr(gate, 1) };
        let bsp = unsafe { s.borrow_device_ptr(src_patch, 1) };
        let by = unsafe { s.borrow_device_ptr(y, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res =
            st.kernels
                .byte_patch_unpool_fwd_async(&bx, &bp, &bg, &bsp, &by, total_bytes, hdim);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M98 Exact analytical backward for strictly-causal gated patch-to-byte unpooling.
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_byte_patch_unpool_bwd(
    patches: u64,
    gate: u64,
    src_patch: u64,
    dy: u64,
    dx: u64,
    dp: u64,
    dgate: u64,
    total_bytes: u32,
    num_patches: u32,
    hdim: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bp = unsafe { s.borrow_device_ptr(patches, 1) };
        let bg = unsafe { s.borrow_device_ptr(gate, 1) };
        let bsp = unsafe { s.borrow_device_ptr(src_patch, 1) };
        let bdy = unsafe { s.borrow_device_ptr(dy, 1) };
        let bdx = unsafe { s.borrow_device_ptr(dx, 1) };
        let bdp = unsafe { s.borrow_device_ptr(dp, 1) };
        let bdg = unsafe { s.borrow_device_ptr(dgate, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.byte_patch_unpool_bwd_async(
            &bp,
            &bg,
            &bsp,
            &bdy,
            &bdx,
            &bdp,
            &bdg,
            total_bytes,
            num_patches,
            hdim,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

// =============================================================================
// Milestone 99 — Parallel Masked Block Diffusion (`Strata-DiffEdit`) FFI
// =============================================================================

/// M99 Masked Diffusion ELBO Forward (`loss_out`, `lse_out`).
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_diffedit_elbo_fwd(
    logits: u64,
    targets: u64,
    mask: u64,
    inv_t: u64,
    loss_out: u64,
    lse_out: u64,
    n_tok: u32,
    vocab: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bl = unsafe { s.borrow_device_ptr(logits, 1) };
        let bt = unsafe { s.borrow_device_ptr(targets, 1) };
        let bm = unsafe { s.borrow_device_ptr(mask, 1) };
        let bi = unsafe { s.borrow_device_ptr(inv_t, 1) };
        let blo = unsafe { s.borrow_device_ptr(loss_out, 1) };
        let blse = unsafe { s.borrow_device_ptr(lse_out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .diffedit_elbo_fwd_async(&bl, &bt, &bm, &bi, &blo, &blse, n_tok, vocab);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M99 Masked Diffusion ELBO Exact Backward (`dlogits`).
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_diffedit_elbo_bwd(
    logits: u64,
    targets: u64,
    mask: u64,
    inv_t: u64,
    lse: u64,
    dloss: u64,
    dlogits: u64,
    n_tok: u32,
    vocab: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bl = unsafe { s.borrow_device_ptr(logits, 1) };
        let bt = unsafe { s.borrow_device_ptr(targets, 1) };
        let bm = unsafe { s.borrow_device_ptr(mask, 1) };
        let bi = unsafe { s.borrow_device_ptr(inv_t, 1) };
        let blse = unsafe { s.borrow_device_ptr(lse, 1) };
        let bdl = unsafe { s.borrow_device_ptr(dloss, 1) };
        let bdlg = unsafe { s.borrow_device_ptr(dlogits, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .diffedit_elbo_bwd_async(&bl, &bt, &bm, &bi, &blse, &bdl, &bdlg, n_tok, vocab);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M99 100% GPU Confidence-Ordered Parallel Unmasking Step (`span_len <= 256`).
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_diffedit_conf_remask_step(
    logits: u64,
    tokens: u64,
    conf_out: u64,
    batch: u32,
    span_len: u32,
    vocab: u32,
    mask_id: u32,
    n_unmask: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bl = unsafe { s.borrow_device_ptr(logits, 1) };
        let bt = unsafe { s.borrow_device_ptr(tokens, 1) };
        let bc = unsafe { s.borrow_device_ptr(conf_out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.diffedit_conf_remask_step_async(
            &bl, &bt, &bc, batch, span_len, vocab, mask_id, n_unmask,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M101 Top-2 Sparse L2 Cosine Capsule Router Forward (`strata_rt_neuro_route_fwd`).
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_neuro_route_fwd(
    x: u64,
    keys: u64,
    gates_out: u64,
    n_tok: u32,
    d_dim: u32,
    n_caps: u32,
    scale: f32,
    threshold: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x, 1) };
        let bk = unsafe { s.borrow_device_ptr(keys, 1) };
        let bg = unsafe { s.borrow_device_ptr(gates_out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .neuro_route_fwd_async(&bx, &bk, &bg, n_tok, d_dim, n_caps, scale, threshold);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M101 Sparse Gated Multi-Capsule Residual Fusion Forward (`strata_rt_neuro_capsule_fuse_fwd`).
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_neuro_capsule_fuse_fwd(
    x: u64,
    gates: u64,
    cap_out: u64,
    y: u64,
    n_tok: u32,
    n_caps: u32,
    d_dim: u32,
    alpha: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x, 1) };
        let bg = unsafe { s.borrow_device_ptr(gates, 1) };
        let bc = unsafe { s.borrow_device_ptr(cap_out, 1) };
        let by = unsafe { s.borrow_device_ptr(y, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .neuro_capsule_fuse_fwd_async(&bx, &bg, &bc, &by, n_tok, n_caps, d_dim, alpha);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M101 Atomic-Free Gated Multi-Capsule Residual Fusion Backward (`strata_rt_neuro_capsule_fuse_bwd`).
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_neuro_capsule_fuse_bwd(
    dy: u64,
    gates: u64,
    cap_out: u64,
    dx: u64,
    d_cap_out: u64,
    d_gates: u64,
    n_tok: u32,
    n_caps: u32,
    d_dim: u32,
    alpha: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bdy = unsafe { s.borrow_device_ptr(dy, 1) };
        let bg = unsafe { s.borrow_device_ptr(gates, 1) };
        let bc = unsafe { s.borrow_device_ptr(cap_out, 1) };
        let bdx = unsafe { s.borrow_device_ptr(dx, 1) };
        let bdc = unsafe { s.borrow_device_ptr(d_cap_out, 1) };
        let bdg = unsafe { s.borrow_device_ptr(d_gates, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.neuro_capsule_fuse_bwd_async(
            &bdy, &bg, &bc, &bdx, &bdc, &bdg, n_tok, n_caps, d_dim, alpha,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M102 JEPA + VICReg Invariance & Variance Floor Forward.
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_jepa_vicreg_fwd(
    pred: u64,
    target: u64,
    mean_out: u64,
    std_out: u64,
    loss_out: u64,
    n_rows: u32,
    d_dim: u32,
    var_gamma: f32,
    inv_w: f32,
    var_w: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bp = unsafe { s.borrow_device_ptr(pred, 1) };
        let bt = unsafe { s.borrow_device_ptr(target, 1) };
        let bm = unsafe { s.borrow_device_ptr(mean_out, 1) };
        let bs = unsafe { s.borrow_device_ptr(std_out, 1) };
        let bl = unsafe { s.borrow_device_ptr(loss_out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.jepa_vicreg_fwd_async(
            &bp, &bt, &bm, &bs, &bl, n_rows, d_dim, var_gamma, inv_w, var_w,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M102 JEPA + VICReg Exact Analytical Backward (`d_pred`).
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_jepa_vicreg_bwd(
    pred: u64,
    target: u64,
    mean_in: u64,
    std_in: u64,
    d_pred: u64,
    n_rows: u32,
    d_dim: u32,
    var_gamma: f32,
    inv_w: f32,
    var_w: f32,
    grad_scale: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bp = unsafe { s.borrow_device_ptr(pred, 1) };
        let bt = unsafe { s.borrow_device_ptr(target, 1) };
        let bm = unsafe { s.borrow_device_ptr(mean_in, 1) };
        let bs = unsafe { s.borrow_device_ptr(std_in, 1) };
        let bdp = unsafe { s.borrow_device_ptr(d_pred, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.jepa_vicreg_bwd_async(
            &bp, &bt, &bm, &bs, &bdp, n_rows, d_dim, var_gamma, inv_w, var_w, grad_scale,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M102 Single-CTA `< 25 us` Outcome Value Head `V(h_t)` Forward.
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_jepa_value_head_fwd(
    h: u64,
    w1: u64,
    b1: u64,
    w2: u64,
    b2: u64,
    v_out: u64,
    batch: u32,
    d_in: u32,
    h_dim: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bh = unsafe { s.borrow_device_ptr(h, 1) };
        let bw1 = unsafe { s.borrow_device_ptr(w1, 1) };
        let bb1 = unsafe { s.borrow_device_ptr(b1, 1) };
        let bw2 = unsafe { s.borrow_device_ptr(w2, 1) };
        let bb2 = unsafe { s.borrow_device_ptr(b2, 1) };
        let bv = unsafe { s.borrow_device_ptr(v_out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .jepa_value_head_fwd_async(&bh, &bw1, &bb1, &bw2, &bb2, &bv, batch, d_in, h_dim);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M102 Direct `uint8` 2D Vision Patchifier Forward.
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_mm_vision_patch_u8_fwd(
    img_u8: u64,
    weight: u64,
    bias: u64,
    out: u64,
    batch: u32,
    height: u32,
    width: u32,
    patch: u32,
    d_out: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bi = unsafe { s.borrow_device_ptr(img_u8, 1) };
        let bw = unsafe { s.borrow_device_ptr(weight, 1) };
        let bb = unsafe { s.borrow_device_ptr(bias, 1) };
        let bo = unsafe { s.borrow_device_ptr(out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .mm_vision_patch_u8_fwd_async(&bi, &bw, &bb, &bo, batch, height, width, patch, d_out);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M102 1D Strided Audio/Mel Patchifier Forward.
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_mm_audio_patch_fwd(
    audio: u64,
    weight: u64,
    bias: u64,
    out: u64,
    batch: u32,
    n_ch: u32,
    t_len: u32,
    stride: u32,
    d_out: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let ba = unsafe { s.borrow_device_ptr(audio, 1) };
        let bw = unsafe { s.borrow_device_ptr(weight, 1) };
        let bb = unsafe { s.borrow_device_ptr(bias, 1) };
        let bo = unsafe { s.borrow_device_ptr(out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .mm_audio_patch_fwd_async(&ba, &bw, &bb, &bo, batch, n_ch, t_len, stride, d_out);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M102 1D Strided Audio/Mel Patchifier Backward `d_audio`.
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_mm_audio_patch_bwd_dx(
    dy: u64,
    weight: u64,
    d_audio: u64,
    batch: u32,
    n_ch: u32,
    t_len: u32,
    stride: u32,
    d_out: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bdy = unsafe { s.borrow_device_ptr(dy, 1) };
        let bw = unsafe { s.borrow_device_ptr(weight, 1) };
        let bda = unsafe { s.borrow_device_ptr(d_audio, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .mm_audio_patch_bwd_dx_async(&bdy, &bw, &bda, batch, n_ch, t_len, stride, d_out);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M102 CSR Rust AST / Call-Graph Residual Neighborhood Pool Forward.
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_mm_ast_pool_fwd(
    feat: u64,
    row_off: u64,
    col_idx: u64,
    out: u64,
    n_nodes: u32,
    d_dim: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bf = unsafe { s.borrow_device_ptr(feat, 1) };
        let br = unsafe { s.borrow_device_ptr(row_off, 1) };
        let bc = unsafe { s.borrow_device_ptr(col_idx, 1) };
        let bo = unsafe { s.borrow_device_ptr(out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .mm_ast_pool_fwd_async(&bf, &br, &bc, &bo, n_nodes, d_dim);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M102 CSR Rust AST / Call-Graph Exact Transpose-CSR Backward.
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_mm_ast_pool_bwd(
    dy: u64,
    fwd_row_off: u64,
    t_row_off: u64,
    t_col_idx: u64,
    d_feat: u64,
    n_nodes: u32,
    d_dim: u32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bdy = unsafe { s.borrow_device_ptr(dy, 1) };
        let bfr = unsafe { s.borrow_device_ptr(fwd_row_off, 1) };
        let btr = unsafe { s.borrow_device_ptr(t_row_off, 1) };
        let btc = unsafe { s.borrow_device_ptr(t_col_idx, 1) };
        let bdf = unsafe { s.borrow_device_ptr(d_feat, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .mm_ast_pool_bwd_async(&bdy, &bfr, &btr, &btc, &bdf, n_nodes, d_dim);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M103 `strata invent v2` Discovered Core Forward (`.v4.f32`, 0 spills across 8 SMs).
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_invent_v2_core_fwd(
    x: u64,
    u: u64,
    g: u64,
    fast: u64,
    y: u64,
    n_rows: u32,
    d_dim: u32,
    alpha_gate: f32,
    bias_gate: f32,
    couple_beta: f32,
    fwht_mix: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bx = unsafe { s.borrow_device_ptr(x, 1) };
        let bu = unsafe { s.borrow_device_ptr(u, 1) };
        let bg = unsafe { s.borrow_device_ptr(g, 1) };
        let bf = unsafe { s.borrow_device_ptr(fast, 1) };
        let by = unsafe { s.borrow_device_ptr(y, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.invent_v2_core_fwd_async(
            &bx,
            &bu,
            &bg,
            &bf,
            &by,
            n_rows,
            d_dim,
            alpha_gate,
            bias_gate,
            couple_beta,
            fwht_mix,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M103 `strata invent v2` Discovered Core Exact Analytical Backward.
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_invent_v2_core_bwd(
    dy: u64,
    x: u64,
    u: u64,
    g: u64,
    dx: u64,
    du: u64,
    dg: u64,
    dfast: u64,
    n_rows: u32,
    d_dim: u32,
    alpha_gate: f32,
    bias_gate: f32,
    couple_beta: f32,
    fwht_mix: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bdy = unsafe { s.borrow_device_ptr(dy, 1) };
        let bx = unsafe { s.borrow_device_ptr(x, 1) };
        let bu = unsafe { s.borrow_device_ptr(u, 1) };
        let bg = unsafe { s.borrow_device_ptr(g, 1) };
        let bdx = unsafe { s.borrow_device_ptr(dx, 1) };
        let bdu = unsafe { s.borrow_device_ptr(du, 1) };
        let bdg = unsafe { s.borrow_device_ptr(dg, 1) };
        let bdf = unsafe { s.borrow_device_ptr(dfast, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st.kernels.invent_v2_core_bwd_async(
            &bdy,
            &bx,
            &bu,
            &bg,
            &bdx,
            &bdu,
            &bdg,
            &bdf,
            n_rows,
            d_dim,
            alpha_gate,
            bias_gate,
            couple_beta,
            fwht_mix,
        );
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M103 `strata invent v2` Surprise-Adaptive Token Loss Shaper Forward.
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_invent_v2_loss_weight_fwd(
    ce: u64,
    out: u64,
    n: u32,
    surp_w: f32,
    scale: f32,
    anchor: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bc = unsafe { s.borrow_device_ptr(ce, 1) };
        let bo = unsafe { s.borrow_device_ptr(out, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .invent_v2_loss_weight_fwd_async(&bc, &bo, n, surp_w, scale, anchor);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}

/// M103 `strata invent v2` Surprise-Adaptive Token Loss Shaper Exact Backward.
///
/// # Safety
/// Device pointers must be valid GPU allocations on `stream`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_py_invent_v2_loss_weight_bwd(
    dout: u64,
    ce: u64,
    dce: u64,
    n: u32,
    surp_w: f32,
    scale: f32,
    anchor: f32,
    stream: u64,
) -> i32 {
    with_state(|st| {
        let s = st.session();
        let bd = unsafe { s.borrow_device_ptr(dout, 1) };
        let bc = unsafe { s.borrow_device_ptr(ce, 1) };
        let bdc = unsafe { s.borrow_device_ptr(dce, 1) };
        let prev = st.kernels.active_stream();
        st.kernels.set_active_stream(raw_stream(stream));
        let res = st
            .kernels
            .invent_v2_loss_weight_bwd_async(&bd, &bc, &bdc, n, surp_w, scale, anchor);
        st.kernels.set_active_stream(prev);
        res.map_err(|e| e.to_string())
    })
}
