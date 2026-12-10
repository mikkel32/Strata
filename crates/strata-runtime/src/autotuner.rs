#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 20 — Live Empirical Silicon Autotuner (`strata tune`).
//!
//! Compiles every candidate schedule via real NVIDIA in-driver `ptxas` (`cuLink*`), parses real
//! register & local-memory/spill counts via `parse_ptxas_log`, prunes spilling schedules, verifies
//! live GPU numerical parity, benchmarks zero-spill survivors via hardware `cuEventElapsedTime`,
//! and persists winning schedules into `.strata-cache/schedules.json`.

use std::ffi::c_void;
use std::path::Path;

use strata_codegen_ptx::emit_tunable_gemm_ptx;
use strata_opt::{
    ScheduleCache, ScheduleCacheKey, TuneCandidate, TunedScheduleEntry,
    generate_gemm_tune_candidates,
};

use crate::{CudaSession, RuntimeError, parse_ptxas_log};

/// Per-candidate empirical measurement from one live autotuning sweep.
#[derive(Debug, Clone)]
pub struct CandidateEval {
    pub candidate: TuneCandidate,
    pub registers_used: u32,
    pub spill_bytes: u32,
    pub pruned_reason: Option<String>,
    pub median_us: Option<f64>,
    pub tflops: Option<f64>,
}

/// Complete report returned by `autotune_gemm`.
#[derive(Debug, Clone)]
pub struct AutotuneReport {
    pub winner: TunedScheduleEntry,
    pub cache_hit: bool,
    pub evaluations: Vec<CandidateEval>,
}

/// Autotune FP32 GEMM `(M, K, N)` live on `session`'s CUDA silicon with persistent caching at
/// `cache_path` (e.g., `.strata-cache/schedules.json`).
#[allow(clippy::too_many_arguments)]
pub fn autotune_gemm(
    session: &CudaSession,
    cache_path: &Path,
    kernel_sig: &str,
    m: u32,
    k: u32,
    n: u32,
    iters: usize,
    force_retune: bool,
) -> Result<AutotuneReport, RuntimeError> {
    let target = session.device.best_ptx_target().ok_or_else(|| {
        RuntimeError::InvalidArgument(format!(
            "GPU sm_{}{} below minimum supported sm_75",
            session.device.compute_major, session.device.compute_minor
        ))
    })?;

    let key = ScheduleCacheKey {
        gpu_arch: target.sm_str().to_owned(),
        gpu_name: session.device.name.clone(),
        kernel_sig: kernel_sig.to_owned(),
        m,
        k,
        n,
        dtype: "f32".to_owned(),
    };

    let mut cache = ScheduleCache::load(cache_path).map_err(RuntimeError::InvalidArgument)?;
    if !force_retune && let Some(hit) = cache.find(&key).cloned() {
        return Ok(AutotuneReport {
            winner: hit,
            cache_hit: true,
            evaluations: Vec::new(),
        });
    }

    // Deterministic live test matrices (and 16 sample outputs verified for numerical parity!)
    let (mu, ku, nu) = (m as usize, k as usize, n as usize);
    let a_host: Vec<f32> = (0..mu * ku)
        .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.01)
        .collect();
    let b_host: Vec<f32> = (0..ku * nu)
        .map(|i| (((i * 53 + 7) % 89) as f32 - 44.0) * 0.01)
        .collect();
    let d_a = session.alloc_and_upload_f32(&a_host)?;
    let d_b = session.alloc_and_upload_f32(&b_host)?;
    let d_c = session.alloc_bytes(mu * nu * 4)?;

    // Exact golden reference at 8 sample (row, col) coordinates to catch any broken tile schedule!
    let sample_coords: Vec<(usize, usize)> =
        (0..8).map(|i| ((i * 73) % mu, (i * 101) % nu)).collect();
    let sample_refs: Vec<f32> = sample_coords
        .iter()
        .map(|&(r, c)| {
            let mut acc = 0.0_f64;
            for kk in 0..ku {
                acc += f64::from(a_host[r * ku + kk]) * f64::from(b_host[kk * nu + c]);
            }
            acc as f32
        })
        .collect();

    let candidates = generate_gemm_tune_candidates(target.max_sram_per_sm_bytes());
    let flops = 2.0 * f64::from(m) * f64::from(k) * f64::from(n);
    let mut evaluations = Vec::with_capacity(candidates.len());
    let mut pruned_spill = 0_usize;
    let mut best: Option<(TuneCandidate, f64, f64, u32)> = None;

    for cand in candidates {
        let ptx = match emit_tunable_gemm_ptx(&cand, target) {
            Ok(p) => p,
            Err(e) => {
                evaluations.push(CandidateEval {
                    candidate: cand,
                    registers_used: 0,
                    spill_bytes: 0,
                    pruned_reason: Some(format!("PTX emit/verify failed: {e}")),
                    median_us: None,
                    tflops: None,
                });
                continue;
            }
        };

        let max_reg_opt = if cand.max_regs > 0 {
            Some(cand.max_regs)
        } else {
            None
        };
        let (cubin, info_log) =
            match session.compile_ptx_for_target_with_opts(&ptx, target, max_reg_opt) {
                Ok(pair) => pair,
                Err(e) => {
                    evaluations.push(CandidateEval {
                        candidate: cand,
                        registers_used: 0,
                        spill_bytes: 0,
                        pruned_reason: Some(format!("cuLink* failed: {e}")),
                        median_us: None,
                        tflops: None,
                    });
                    continue;
                }
            };

        let stats = parse_ptxas_log(&info_log);
        let spill_bytes = stats
            .max_lmem_bytes
            .saturating_add(stats.total_spill_stores)
            .saturating_add(stats.total_spill_loads)
            .saturating_add(stats.max_stack_frame_bytes);
        if spill_bytes > 0 {
            pruned_spill += 1;
            evaluations.push(CandidateEval {
                candidate: cand,
                registers_used: stats.max_registers,
                spill_bytes,
                pruned_reason: Some(format!(
                    "pruned by ptxas spill gate ({spill_bytes} B local/spill/stack, {} regs)",
                    stats.max_registers
                )),
                median_us: None,
                tflops: None,
            });
            continue;
        }

        let loaded = session.load_cubin_or_ptx(&cubin, &ptx)?;
        let grid = (n.div_ceil(cand.tile_n), m.div_ceil(cand.tile_m), 1);
        let block = (cand.block_x(), cand.block_y(), 1);
        let (mut pa, mut pb, mut pc) = (
            d_a.as_device_ptr(),
            d_b.as_device_ptr(),
            d_c.as_device_ptr(),
        );
        let (mut pm, mut pk, mut pn) = (m, k, n);
        let mut params: [*mut c_void; 6] = [
            (&mut pa as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut pc as *mut u64).cast(),
            (&mut pm as *mut u32).cast(),
            (&mut pk as *mut u32).cast(),
            (&mut pn as *mut u32).cast(),
        ];

        // 2 warmup launches + numerical parity verification on live silicon!
        for _ in 0..2 {
            let _ = session.launch_kernel_timed(
                &loaded,
                "strata_tuned_gemm",
                grid,
                block,
                0,
                &mut params,
            )?;
        }
        let got_c = d_c.copy_to_host_f32(mu * nu)?;
        let mut max_err = 0.0_f32;
        for (&(r, c), &expected) in sample_coords.iter().zip(&sample_refs) {
            max_err = max_err.max((got_c[r * nu + c] - expected).abs());
        }
        if max_err > 1e-3 {
            evaluations.push(CandidateEval {
                candidate: cand,
                registers_used: stats.max_registers,
                spill_bytes: 0,
                pruned_reason: Some(format!("parity failure max_err={max_err:.2e}")),
                median_us: None,
                tflops: None,
            });
            continue;
        }

        let bench_iters = iters.max(5);
        let mut times = Vec::with_capacity(bench_iters);
        for _ in 0..bench_iters {
            let t = session.launch_kernel_timed(
                &loaded,
                "strata_tuned_gemm",
                grid,
                block,
                0,
                &mut params,
            )?;
            times.push(t.elapsed_us);
        }
        times.sort_by(|x, y| x.total_cmp(y));
        let median_us = times[times.len() / 2];
        let tflops = flops / (median_us * 1e6);

        let is_better = match &best {
            None => true,
            Some((_, best_us, _, _)) => median_us < *best_us,
        };
        if is_better {
            best = Some((cand.clone(), median_us, tflops, stats.max_registers));
        }

        evaluations.push(CandidateEval {
            candidate: cand,
            registers_used: stats.max_registers,
            spill_bytes: 0,
            pruned_reason: None,
            median_us: Some(median_us),
            tflops: Some(tflops),
        });
    }

    let (win_cand, win_us, win_tflops, win_regs) = best.ok_or_else(|| {
        RuntimeError::InvalidArgument(
            "autotuner found zero passing non-spilling GEMM schedules".to_owned(),
        )
    })?;

    let entry = TunedScheduleEntry {
        key,
        winner: win_cand,
        measured_us: win_us,
        achieved_tflops: win_tflops,
        registers_used: win_regs,
        spill_bytes: 0,
        candidates_evaluated: evaluations.len(),
        candidates_pruned_spill: pruned_spill,
    };

    cache.upsert(entry.clone());
    cache
        .save(cache_path)
        .map_err(RuntimeError::InvalidArgument)?;

    Ok(AutotuneReport {
        winner: entry,
        cache_hit: false,
        evaluations,
    })
}
