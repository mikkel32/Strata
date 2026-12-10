//! Milestone 32 — Live Evolutionary Hardware Superoptimizer Runner (`strata-runtime`).
//!
//! Connects `strata_opt::EvolutionarySuperopt` with real NVIDIA `cuLink*` CUBIN compilation,
//! spill pruning, register-occupancy cliff feedback, numerical parity verification, and
//! live `cuEventElapsedTime` benchmarking within a user-specified `--budget-ms` wall-clock cap.

#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::c_void;
use std::path::Path;
use std::ptr;
use std::time::Instant;

use strata_codegen_ptx::emit_superopt_tc_gemm_ptx;
use strata_opt::{
    EvolutionarySuperopt, SuperoptCache, SuperoptCacheEntry, SuperoptConfig, SuperoptObservation,
    evaluate_surrogate,
};

use crate::gpu_ops::GpuKernelLib;
use crate::hw_probe::LiveHardwareProfile;
use crate::{CudaEvent, CudaSession, RuntimeError, parse_ptxas_log};

/// Complete empirical report returned by `superopt_tc_gemm`.
#[derive(Debug, Clone)]
pub struct SuperoptReport {
    pub winner: SuperoptCacheEntry,
    pub cache_hit: bool,
    pub generations_run: usize,
    pub candidates_evaluated: usize,
    pub candidates_pruned_spill: usize,
    pub wall_time_ms: f64,
    pub observations: Vec<SuperoptObservation>,
}

/// Run the live wave-quantized evolutionary superoptimizer for Tensor Core GEMM `(M, K, N)`.
///
/// Honors `budget_ms` (wall-clock budget after completing at least Generation 0), enforces strict
/// `0` register/local-memory spills via `cuLink*`, verifies numerical parity against FP64,
/// times end-to-end execution (including Split-K reduction when `split_k > 1`) via median of
/// `iters` `cuEventElapsedTime` samples after 5 warmups, and caches the winner by device UUID.
#[allow(clippy::too_many_arguments)]
pub fn superopt_tc_gemm(
    session: &CudaSession,
    hw: &LiveHardwareProfile,
    cache_path: &Path,
    m: u32,
    k: u32,
    n: u32,
    budget_ms: u64,
    iters: usize,
    force_retune: bool,
) -> Result<SuperoptReport, RuntimeError> {
    let target = session.device.best_ptx_target().ok_or_else(|| {
        RuntimeError::InvalidArgument(format!(
            "GPU sm_{}{} below minimum sm_75",
            hw.compute_major, hw.compute_minor
        ))
    })?;
    let mut cache = SuperoptCache::load(cache_path).map_err(RuntimeError::InvalidArgument)?;
    if !force_retune && let Some(hit) = cache.find(&hw.device_uuid, "tc_gemm", m, k, n).cloned() {
        return Ok(SuperoptReport {
            winner: hit,
            cache_hit: true,
            generations_run: 0,
            candidates_evaluated: 0,
            candidates_pruned_spill: 0,
            wall_time_ms: 0.0,
            observations: Vec::new(),
        });
    }

    let t_start = Instant::now();
    let (mu, ku, nu) = (m as usize, k as usize, n as usize);
    let a_f32: Vec<f32> = (0..mu * ku)
        .map(|i| (((i * 29 + 7) % 31) as f32 - 15.0) * 0.03125)
        .collect();
    let b_f32: Vec<f32> = (0..ku * nu)
        .map(|i| (((i * 41 + 13) % 29) as f32 - 14.0) * 0.03125)
        .collect();
    let klib = GpuKernelLib::load(session)?;
    let d_a_f32 = session.alloc_and_upload_f32(&a_f32)?;
    let d_b_f32 = session.alloc_and_upload_f32(&b_f32)?;
    let d_a_h = session.alloc_bytes(mu * ku * 2)?;
    let d_b_h = session.alloc_bytes(ku * nu * 2)?;
    let d_c = session.alloc_bytes(mu * nu * 4)?;
    klib.f32_to_half(&d_a_f32, &d_a_h, m * k)?;
    klib.f32_to_half(&d_b_f32, &d_b_h, k * n)?;
    session.synchronize()?;

    // Exact FP64 spot-check reference (8 deterministic coordinates across the output matrix)
    let sample_coords: Vec<(usize, usize)> =
        (0..8).map(|i| ((i * 73) % mu, (i * 101) % nu)).collect();
    let sample_refs: Vec<f32> = sample_coords
        .iter()
        .map(|&(r, c)| {
            let mut acc = 0.0_f64;
            for kk in 0..ku {
                acc += f64::from(a_f32[r * ku + kk]) * f64::from(b_f32[kk * nu + c]);
            }
            acc as f32
        })
        .collect();

    let silicon = hw.to_silicon_spec();
    let mut evo = EvolutionarySuperopt::new(m, k, n, silicon.clone());
    let ev_s = CudaEvent::new_timed(session)?;
    let ev_e = CudaEvent::new_timed(session)?;
    let flops = 2.0 * f64::from(m) * f64::from(k) * f64::from(n);
    let bench_iters = iters.max(20);

    let mut observations = Vec::new();
    let mut pruned_spill = 0_usize;
    let mut generations_run = 0_usize;
    let mut best: Option<(SuperoptConfig, f64, f64, u32, u32, f64)> = None;

    // Reusable partial buffer for Split-K up to 8 (allocated lazily only if needed).
    let mut partial_buf: Option<(u32, crate::DeviceBuffer)> = None;

    let max_gens: usize = 3;
    for gen_idx in 0..max_gens {
        let batch = if gen_idx == 0 {
            evo.seed_generation(8)
        } else {
            if t_start.elapsed().as_millis() as u64 >= budget_ms {
                break;
            }
            evo.evolve_generation(6)
        };
        if batch.is_empty() {
            break;
        }
        generations_run += 1;

        for (cfg, surr) in batch {
            if gen_idx > 0 && t_start.elapsed().as_millis() as u64 >= budget_ms {
                break;
            }
            let ptx = match emit_superopt_tc_gemm_ptx(&cfg, target) {
                Ok(p) => p,
                Err(e) => {
                    let obs = SuperoptObservation {
                        config: cfg,
                        generation: gen_idx,
                        registers_used: 0,
                        spill_bytes: 0,
                        ctas_per_sm: surr.ctas_per_sm,
                        wave_efficiency: surr.wave_efficiency,
                        predicted_us: surr.predicted_us,
                        measured_us: None,
                        achieved_tflops: None,
                        pruned_reason: Some(format!("PTX emit failed: {e}")),
                    };
                    evo.record_observation(&obs);
                    observations.push(obs);
                    continue;
                }
            };
            let max_reg_opt = (cfg.maxrregcount > 0).then_some(cfg.maxrregcount);
            let (cubin, info_log) =
                match session.compile_ptx_for_target_with_opts(&ptx, target, max_reg_opt) {
                    Ok(pair) => pair,
                    Err(e) => {
                        let obs = SuperoptObservation {
                            config: cfg,
                            generation: gen_idx,
                            registers_used: 0,
                            spill_bytes: 0,
                            ctas_per_sm: surr.ctas_per_sm,
                            wave_efficiency: surr.wave_efficiency,
                            predicted_us: surr.predicted_us,
                            measured_us: None,
                            achieved_tflops: None,
                            pruned_reason: Some(format!("cuLink* failed: {e}")),
                        };
                        evo.record_observation(&obs);
                        observations.push(obs);
                        continue;
                    }
                };
            let stats = parse_ptxas_log(&info_log);
            let spill_bytes = stats
                .max_lmem_bytes
                .saturating_add(stats.total_spill_stores)
                .saturating_add(stats.total_spill_loads)
                .saturating_add(stats.max_stack_frame_bytes);
            let refined = evaluate_surrogate(
                &cfg,
                m,
                k,
                n,
                &silicon,
                (stats.max_registers > 0).then_some(stats.max_registers),
                1.0,
            );
            if spill_bytes > 0 {
                pruned_spill += 1;
                let obs = SuperoptObservation {
                    config: cfg,
                    generation: gen_idx,
                    registers_used: stats.max_registers,
                    spill_bytes,
                    ctas_per_sm: refined.ctas_per_sm,
                    wave_efficiency: refined.wave_efficiency,
                    predicted_us: surr.predicted_us,
                    measured_us: None,
                    achieved_tflops: None,
                    pruned_reason: Some(format!(
                        "pruned spill ({spill_bytes} B, {} regs)",
                        stats.max_registers
                    )),
                };
                evo.record_observation(&obs);
                observations.push(obs);
                continue;
            }

            let loaded = session.load_cubin_or_ptx(&cubin, &ptx)?;
            let f_gemm = session.get_function(&loaded, "strata_superopt_tc_gemm")?;
            let f_red = if cfg.split_k > 1 {
                Some(session.get_function(&loaded, "strata_superopt_splitk_reduce")?)
            } else {
                None
            };
            if cfg.split_k > 1 {
                let need_alloc = partial_buf
                    .as_ref()
                    .is_none_or(|(cap_sk, _)| *cap_sk < cfg.split_k);
                if need_alloc {
                    let bytes = (cfg.split_k as usize) * mu * nu * 4;
                    partial_buf = Some((cfg.split_k, session.alloc_bytes(bytes)?));
                }
            }

            let gemm_grid = if cfg.persistent_cta_waves > 0 {
                let resident = hw
                    .sm_count
                    .saturating_mul(cfg.persistent_cta_waves.min(refined.ctas_per_sm).max(1));
                (resident.min(refined.total_tiles.max(1)), 1, 1)
            } else {
                (n.div_ceil(cfg.tile_n), m.div_ceil(cfg.tile_m), cfg.split_k)
            };
            let gemm_block = (cfg.threads_per_block(), 1, 1);

            let out_ptr = if cfg.split_k > 1 {
                partial_buf
                    .as_ref()
                    .map_or(d_c.as_device_ptr(), |(_, buf)| buf.as_device_ptr())
            } else {
                d_c.as_device_ptr()
            };
            let (mut pa, mut pb, mut pout) =
                (d_a_h.as_device_ptr(), d_b_h.as_device_ptr(), out_ptr);
            let (mut pm, mut pk, mut pn) = (m, k, n);
            let mut gemm_params: [*mut c_void; 6] = [
                (&mut pa as *mut u64).cast(),
                (&mut pb as *mut u64).cast(),
                (&mut pout as *mut u64).cast(),
                (&mut pm as *mut u32).cast(),
                (&mut pk as *mut u32).cast(),
                (&mut pn as *mut u32).cast(),
            ];

            let mut p_red_part = out_ptr;
            let mut p_red_out = d_c.as_device_ptr();
            let mut mn_total = m * n;
            let mut sk_val = cfg.split_k;
            let mut red_params: [*mut c_void; 4] = [
                (&mut p_red_part as *mut u64).cast(),
                (&mut p_red_out as *mut u64).cast(),
                (&mut mn_total as *mut u32).cast(),
                (&mut sk_val as *mut u32).cast(),
            ];
            let red_grid = (mn_total.div_ceil(256), 1, 1);

            let mut launch_once = || -> Result<(), RuntimeError> {
                // SAFETY: `f_gemm` belongs to `loaded`, and params match exact `.param` ABI.
                unsafe {
                    session.launch_function_on_stream(
                        f_gemm,
                        gemm_grid,
                        gemm_block,
                        0,
                        ptr::null_mut(),
                        &mut gemm_params,
                    )?;
                }
                if let Some(fr) = f_red {
                    // SAFETY: `fr` belongs to `loaded`, and params match exact `.param` ABI.
                    unsafe {
                        session.launch_function_on_stream(
                            fr,
                            red_grid,
                            (256, 1, 1),
                            0,
                            ptr::null_mut(),
                            &mut red_params,
                        )?;
                    }
                }
                Ok(())
            };

            // Warmup + numerical parity check
            for _ in 0..5 {
                launch_once()?;
            }
            session.synchronize()?;
            let got_c = d_c.copy_to_host_f32(mu * nu)?;
            let mut max_err = 0.0_f32;
            for (&(r, c), &expected) in sample_coords.iter().zip(&sample_refs) {
                max_err = max_err.max((got_c[r * nu + c] - expected).abs());
            }
            if max_err > 5e-2 {
                let obs = SuperoptObservation {
                    config: cfg,
                    generation: gen_idx,
                    registers_used: stats.max_registers,
                    spill_bytes: 0,
                    ctas_per_sm: refined.ctas_per_sm,
                    wave_efficiency: refined.wave_efficiency,
                    predicted_us: surr.predicted_us,
                    measured_us: None,
                    achieved_tflops: None,
                    pruned_reason: Some(format!("parity err {max_err:.2e}")),
                };
                evo.record_observation(&obs);
                observations.push(obs);
                continue;
            }

            // Live hardware event median timing (>= 20 iterations)
            let mut times_us = Vec::with_capacity(bench_iters);
            for _ in 0..bench_iters {
                ev_s.record_default()?;
                launch_once()?;
                ev_e.record_default()?;
                ev_e.synchronize()?;
                times_us.push(f64::from(ev_s.elapsed_ms(&ev_e)?) * 1_000.0);
            }
            times_us.sort_by(|x, y| x.total_cmp(y));
            let med_us = times_us[times_us.len() / 2];
            let tflops = flops / (med_us * 1e6);

            if best
                .as_ref()
                .is_none_or(|(_, bus, _, _, _, _)| med_us < *bus)
            {
                best = Some((
                    cfg.clone(),
                    med_us,
                    tflops,
                    stats.max_registers,
                    refined.ctas_per_sm,
                    refined.wave_efficiency,
                ));
            }
            let obs = SuperoptObservation {
                config: cfg,
                generation: gen_idx,
                registers_used: stats.max_registers,
                spill_bytes: 0,
                ctas_per_sm: refined.ctas_per_sm,
                wave_efficiency: refined.wave_efficiency,
                predicted_us: surr.predicted_us,
                measured_us: Some(med_us),
                achieved_tflops: Some(tflops),
                pruned_reason: None,
            };
            evo.record_observation(&obs);
            observations.push(obs);
        }
    }

    let (win_cfg, win_us, win_tf, win_regs, win_occ, win_weff) = best.ok_or_else(|| {
        RuntimeError::InvalidArgument("superopt found zero valid non-spilling schedules".to_owned())
    })?;
    let entry = SuperoptCacheEntry {
        device_uuid: hw.device_uuid.clone(),
        device_name: hw.device_name.clone(),
        sm_arch: format!("sm_{}{}", hw.compute_major, hw.compute_minor),
        kernel: "tc_gemm".to_owned(),
        m,
        k,
        n,
        winner: win_cfg,
        measured_us: win_us,
        achieved_tflops: win_tf,
        registers_used: win_regs,
        ctas_per_sm: win_occ,
        wave_efficiency: win_weff,
    };
    cache.upsert(entry.clone());
    cache
        .save(cache_path)
        .map_err(RuntimeError::InvalidArgument)?;

    Ok(SuperoptReport {
        winner: entry,
        cache_hit: false,
        generations_run,
        candidates_evaluated: observations.len(),
        candidates_pruned_spill: pruned_spill,
        wall_time_ms: t_start.elapsed().as_secs_f64() * 1e3,
        observations,
    })
}

/// Measure v6.1's hand-tuned default `strata_rt_gemm_tc_splitk(..., split_k=1)` (`64x64x32` sk=1)
/// on identical shape `(M, K, N)` via median of `iters` CUDA events after 5 warmups.
pub fn benchmark_v61_default_tc_gemm(
    session: &CudaSession,
    m: u32,
    k: u32,
    n: u32,
    iters: usize,
) -> Result<(f64, f64), RuntimeError> {
    let klib = GpuKernelLib::load(session)?;
    let (mu, ku, nu) = (m as usize, k as usize, n as usize);
    let d_a = session.alloc_bytes(mu * ku * 2)?;
    let d_b = session.alloc_bytes(ku * nu * 2)?;
    let d_c = session.alloc_bytes(mu * nu * 4)?;
    let ev_s = CudaEvent::new_timed(session)?;
    let ev_e = CudaEvent::new_timed(session)?;
    let bench_iters = iters.max(20);
    for _ in 0..5 {
        klib.gemm_tc_splitk_async(&d_a, &d_b, 0, 0, None, &d_c, m, k, n, 1, 0)?;
    }
    session.synchronize()?;
    let mut times_us = Vec::with_capacity(bench_iters);
    for _ in 0..bench_iters {
        ev_s.record_default()?;
        klib.gemm_tc_splitk_async(&d_a, &d_b, 0, 0, None, &d_c, m, k, n, 1, 0)?;
        ev_e.record_default()?;
        ev_e.synchronize()?;
        times_us.push(f64::from(ev_s.elapsed_ms(&ev_e)?) * 1_000.0);
    }
    times_us.sort_by(|x, y| x.total_cmp(y));
    let med_us = times_us[times_us.len() / 2];
    let flops = 2.0 * f64::from(m) * f64::from(k) * f64::from(n);
    Ok((med_us, flops / (med_us * 1e6)))
}
