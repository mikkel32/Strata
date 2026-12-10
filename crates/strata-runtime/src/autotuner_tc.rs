#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 23 — Live Empirical Silicon Autotuner for Tensor Cores (`mma.sync` 64x64 vs 128x64),
//! Ternary `t1.58 TwoBitFast` (`lop3.b32` + `mma.sync`), and Crown Jewel `Jagged + t1.58 + MMA` MoE.

use std::ffi::c_void;
use std::path::Path;

use strata_codegen_ptx::{
    emit_mma_splitk_only_ptx, emit_tunable_jagged_moe_ptx, emit_tunable_t158_ptx,
    emit_tunable_tc_gemm_ptx,
};
use strata_opt::{
    ScheduleCache, ScheduleCacheKey, TuneCandidate, TunedScheduleEntry,
    generate_jagged_moe_tune_candidates, generate_t158_tune_candidates,
    generate_tc_splitk_candidates, generate_tc_tune_candidates,
};

use crate::autotuner::{AutotuneReport, CandidateEval};
use crate::gpu_ops::GpuKernelLib;
use crate::{CudaSession, RuntimeError, parse_ptxas_log};

/// Autotune Tensor Core (`ldmatrix.x4` + `mma.sync`) GEMM `(M, K, N)` live across BOTH
/// `64x64x32` (4 warps) and `128x64x32` (8 warps, 2x B reuse) tile geometries + register tiers!
#[allow(clippy::too_many_arguments)]
pub fn autotune_tc_gemm(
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
        dtype: "tc_mma".to_owned(),
    };
    let mut cache = ScheduleCache::load(cache_path).map_err(RuntimeError::InvalidArgument)?;
    if !force_retune && let Some(hit) = cache.find(&key).cloned() {
        return Ok(AutotuneReport {
            winner: hit,
            cache_hit: true,
            evaluations: Vec::new(),
        });
    }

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

    let candidates = generate_tc_tune_candidates(target.max_sram_per_sm_bytes());
    let flops = 2.0 * f64::from(m) * f64::from(k) * f64::from(n);
    let mut evaluations = Vec::with_capacity(candidates.len());
    let mut pruned_spill = 0_usize;
    let mut best: Option<(TuneCandidate, f64, f64, u32)> = None;

    for cand in candidates {
        let ptx = match emit_tunable_tc_gemm_ptx(&cand, target) {
            Ok(p) => p,
            Err(e) => {
                evaluations.push(CandidateEval {
                    candidate: cand,
                    registers_used: 0,
                    spill_bytes: 0,
                    pruned_reason: Some(format!("PTX emit failed: {e}")),
                    median_us: None,
                    tflops: None,
                });
                continue;
            }
        };
        let max_reg_opt = (cand.max_regs > 0).then_some(cand.max_regs);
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
                    "pruned by ptxas spill gate ({spill_bytes} B spill, {} regs)",
                    stats.max_registers
                )),
                median_us: None,
                tflops: None,
            });
            continue;
        }

        let loaded = session.load_cubin_or_ptx(&cubin, &ptx)?;
        let bm = if cand.tile_m >= 128 { 128_u32 } else { 64_u32 };
        let threads = if bm == 128 { 256_u32 } else { 128_u32 };
        let grid = (n.div_ceil(64), m.div_ceil(bm), 1);
        let block = (threads, 1, 1);
        let (mut pa, mut pb, mut pc) = (
            d_a_h.as_device_ptr(),
            d_b_h.as_device_ptr(),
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

        for _ in 0..3 {
            let _ = session.launch_kernel_timed(
                &loaded,
                "strata_tuned_tc_gemm_tc",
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
        if max_err > 5e-2 {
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

        let bench_iters = iters.max(10);
        let mut times = Vec::with_capacity(bench_iters);
        for _ in 0..bench_iters {
            let t = session.launch_kernel_timed(
                &loaded,
                "strata_tuned_tc_gemm_tc",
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
        if best.as_ref().is_none_or(|(_, bus, _, _)| median_us < *bus) {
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
        RuntimeError::InvalidArgument("TC autotuner found zero non-spilling schedules".to_owned())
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

/// Autotune `t1.58 TwoBitFast` (`lop3.b32` + `mma.sync`) linear layer `(M, K, N)` live on silicon.
#[allow(clippy::too_many_arguments)]
pub fn autotune_t158_gemm(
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
        dtype: "t1.58_twobit_tc".to_owned(),
    };
    let mut cache = ScheduleCache::load(cache_path).map_err(RuntimeError::InvalidArgument)?;
    if !force_retune && let Some(hit) = cache.find(&key).cloned() {
        return Ok(AutotuneReport {
            winner: hit,
            cache_hit: true,
            evaluations: Vec::new(),
        });
    }

    let (mu, ku, nu) = (m as usize, k as usize, n as usize);
    let a_f32: Vec<f32> = (0..mu * ku)
        .map(|i| (((i * 23 + 5) % 17) as f32 - 8.0) * 0.0625)
        .collect();
    let w_master: Vec<f32> = (0..ku * nu)
        .map(|i| match (i * 13 + 3) % 3 {
            0 => -1.0,
            1 => 0.0,
            _ => 1.0,
        })
        .collect();
    let klib = GpuKernelLib::load(session)?;
    let d_a_f32 = session.alloc_and_upload_f32(&a_f32)?;
    let d_a_h = session.alloc_bytes(mu * ku * 2)?;
    let d_w_f32 = session.alloc_and_upload_f32(&w_master)?;
    let d_w_u8 = session.alloc_bytes((ku * nu).div_ceil(4))?;
    let d_w_ste = session.alloc_bytes(ku * nu * 4)?;
    let d_c = session.alloc_bytes(mu * nu * 4)?;
    klib.f32_to_half(&d_a_f32, &d_a_h, m * k)?;
    klib.quantize_t158_twobit(&d_w_f32, &d_w_u8, &d_w_ste, k * n)?;
    session.synchronize()?;

    let sample_coords: Vec<(usize, usize)> =
        (0..8).map(|i| ((i * 59) % mu, (i * 83) % nu)).collect();
    let sample_refs: Vec<f32> = sample_coords
        .iter()
        .map(|&(r, c)| {
            let mut acc = 0.0_f64;
            for kk in 0..ku {
                acc += f64::from(a_f32[r * ku + kk]) * f64::from(w_master[kk * nu + c]);
            }
            acc as f32
        })
        .collect();

    let candidates = generate_t158_tune_candidates(target.max_sram_per_sm_bytes());
    let flops = 2.0 * f64::from(m) * f64::from(k) * f64::from(n);
    let mut evaluations = Vec::with_capacity(candidates.len());
    let mut pruned_spill = 0_usize;
    let mut best: Option<(TuneCandidate, f64, f64, u32)> = None;

    for cand in candidates {
        let ptx = match emit_tunable_t158_ptx(&cand, target) {
            Ok(p) => p,
            Err(e) => {
                evaluations.push(CandidateEval {
                    candidate: cand,
                    registers_used: 0,
                    spill_bytes: 0,
                    pruned_reason: Some(format!("PTX emit failed: {e}")),
                    median_us: None,
                    tflops: None,
                });
                continue;
            }
        };
        let max_reg_opt = (cand.max_regs > 0).then_some(cand.max_regs);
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
                    "pruned by ptxas spill gate ({spill_bytes} B spill, {} regs)",
                    stats.max_registers
                )),
                median_us: None,
                tflops: None,
            });
            continue;
        }

        let loaded = session.load_cubin_or_ptx(&cubin, &ptx)?;
        let grid = (n.div_ceil(64), m.div_ceil(32), 1);
        let block = (128, 1, 1);
        let (mut pa, mut pb, mut pc) = (
            d_a_h.as_device_ptr(),
            d_w_u8.as_device_ptr(),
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

        for _ in 0..3 {
            let _ = session.launch_kernel_timed(
                &loaded,
                "strata_tuned_t158_twobit",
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
        if max_err > 5e-2 {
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

        let bench_iters = iters.max(10);
        let mut times = Vec::with_capacity(bench_iters);
        for _ in 0..bench_iters {
            let t = session.launch_kernel_timed(
                &loaded,
                "strata_tuned_t158_twobit",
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
        if best.as_ref().is_none_or(|(_, bus, _, _)| median_us < *bus) {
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
            "t1.58 autotuner found zero non-spilling schedules".to_owned(),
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

/// Autotune Crown Jewel `Jagged CSR + t1.58 TwoBitFast + mma.sync` MoE live on silicon.
#[allow(clippy::too_many_arguments)]
pub fn autotune_jagged_t158_moe(
    session: &CudaSession,
    cache_path: &Path,
    kernel_sig: &str,
    total_routed: u32,
    d_in: u32,
    d_out: u32,
    num_experts: u32,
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
        m: total_routed,
        k: d_in,
        n: d_out,
        dtype: format!("jagged_t1.58_e{num_experts}"),
    };
    let mut cache = ScheduleCache::load(cache_path).map_err(RuntimeError::InvalidArgument)?;
    if !force_retune && let Some(hit) = cache.find(&key).cloned() {
        return Ok(AutotuneReport {
            winner: hit,
            cache_hit: true,
            evaluations: Vec::new(),
        });
    }

    let (tr, di, do_u, ne) = (
        total_routed as usize,
        d_in as usize,
        d_out as usize,
        num_experts as usize,
    );
    let mut offsets = Vec::with_capacity(ne + 1);
    let mut acc = 0_u32;
    offsets.push(0);
    for e in 0..ne {
        let rem = total_routed - acc;
        let share = if e + 1 == ne {
            rem
        } else {
            (rem / ((ne - e) as u32)).max(1).min(rem)
        };
        acc += share;
        offsets.push(acc);
    }
    let max_expert_tokens = offsets.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(1);

    let x_f32: Vec<f32> = (0..tr * di)
        .map(|i| (((i * 19 + 3) % 13) as f32 - 6.0) * 0.0625)
        .collect();
    let w_bytes = vec![0x55_u8; (ne * di * do_u).div_ceil(4)]; // all +1 trits -> exact row sum!
    let klib = GpuKernelLib::load(session)?;
    let d_x_f32 = session.alloc_and_upload_f32(&x_f32)?;
    let d_x_h = session.alloc_bytes(tr * di * 2)?;
    let d_off = session.alloc_and_upload_u32(&offsets)?;
    let d_w = session.alloc_and_upload_u8(&w_bytes)?;
    let d_out_buf = session.alloc_bytes(tr * do_u * 4)?;
    klib.f32_to_half(&d_x_f32, &d_x_h, total_routed * d_in)?;
    session.synchronize()?;

    let row0_ref: f32 = x_f32[..di].iter().sum();

    let candidates = generate_jagged_moe_tune_candidates(target.max_sram_per_sm_bytes());
    let flops = 2.0 * f64::from(total_routed) * f64::from(d_in) * f64::from(d_out);
    let mut evaluations = Vec::with_capacity(candidates.len());
    let mut pruned_spill = 0_usize;
    let mut best: Option<(TuneCandidate, f64, f64, u32)> = None;

    for cand in candidates {
        let ptx = match emit_tunable_jagged_moe_ptx(&cand, target) {
            Ok(p) => p,
            Err(e) => {
                evaluations.push(CandidateEval {
                    candidate: cand,
                    registers_used: 0,
                    spill_bytes: 0,
                    pruned_reason: Some(format!("PTX emit failed: {e}")),
                    median_us: None,
                    tflops: None,
                });
                continue;
            }
        };
        let max_reg_opt = (cand.max_regs > 0).then_some(cand.max_regs);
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
                    "pruned by ptxas spill gate ({spill_bytes} B spill, {} regs)",
                    stats.max_registers
                )),
                median_us: None,
                tflops: None,
            });
            continue;
        }

        let loaded = session.load_cubin_or_ptx(&cubin, &ptx)?;
        let grid = (
            d_out.div_ceil(64),
            max_expert_tokens.div_ceil(32),
            num_experts,
        );
        let block = (128, 1, 1);
        let (mut px, mut poff, mut pw, mut po) = (
            d_x_h.as_device_ptr(),
            d_off.as_device_ptr(),
            d_w.as_device_ptr(),
            d_out_buf.as_device_ptr(),
        );
        let (mut pdi, mut pdo) = (d_in, d_out);
        let mut params: [*mut c_void; 6] = [
            (&mut px as *mut u64).cast(),
            (&mut poff as *mut u64).cast(),
            (&mut pw as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pdi as *mut u32).cast(),
            (&mut pdo as *mut u32).cast(),
        ];

        for _ in 0..3 {
            let _ = session.launch_kernel_timed(
                &loaded,
                "strata_tuned_jagged_t158_tc",
                grid,
                block,
                0,
                &mut params,
            )?;
        }
        let got0 = d_out_buf.copy_to_host_f32(1)?[0];
        if (got0 - row0_ref).abs() > 5e-2 {
            evaluations.push(CandidateEval {
                candidate: cand,
                registers_used: stats.max_registers,
                spill_bytes: 0,
                pruned_reason: Some(format!("parity failure got={got0} ref={row0_ref}")),
                median_us: None,
                tflops: None,
            });
            continue;
        }

        let bench_iters = iters.max(10);
        let mut times = Vec::with_capacity(bench_iters);
        for _ in 0..bench_iters {
            let t = session.launch_kernel_timed(
                &loaded,
                "strata_tuned_jagged_t158_tc",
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
        if best.as_ref().is_none_or(|(_, bus, _, _)| median_us < *bus) {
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
            "Jagged MoE autotuner found zero non-spilling schedules".to_owned(),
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

/// M29 Live Silicon Autotuner over Split-K (`1, 2, 4, 8`) + `128x128x32` High-AI Tensor Core GEMM!
#[allow(clippy::too_many_arguments)]
pub fn autotune_tc_splitk_gemm(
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
        dtype: "tc_splitk_mma".to_owned(),
    };
    let mut cache = ScheduleCache::load(cache_path).map_err(RuntimeError::InvalidArgument)?;
    if !force_retune && let Some(hit) = cache.find(&key).cloned() {
        return Ok(AutotuneReport {
            winner: hit,
            cache_hit: true,
            evaluations: Vec::new(),
        });
    }

    let (mu, ku, nu) = (m as usize, k as usize, n as usize);
    let a_f32: Vec<f32> = (0..mu * ku)
        .map(|i| (((i * 23 + 5) % 17) as f32 - 8.0) * 0.0625)
        .collect();
    let b_f32: Vec<f32> = (0..ku * nu)
        .map(|i| (((i * 31 + 11) % 19) as f32 - 9.0) * 0.0625)
        .collect();
    let klib = GpuKernelLib::load(session)?;
    let d_a_f32 = session.alloc_and_upload_f32(&a_f32)?;
    let d_b_f32 = session.alloc_and_upload_f32(&b_f32)?;
    let d_a_h = session.alloc_bytes(mu * ku * 2)?;
    let d_b_h = session.alloc_bytes(ku * nu * 2)?;
    let d_c = session.alloc_bytes(mu * nu * 4)?;
    let d_partial = session.alloc_bytes(8 * mu * nu * 4)?;
    klib.f32_to_half(&d_a_f32, &d_a_h, m * k)?;
    klib.f32_to_half(&d_b_f32, &d_b_h, k * n)?;
    session.synchronize()?;

    let mut ref0 = 0.0_f64;
    for kk in 0..ku {
        ref0 += f64::from(a_f32[kk]) * f64::from(b_f32[kk * nu]);
    }
    let ref0_f32 = ref0 as f32;

    let ptx = emit_mma_splitk_only_ptx(target)
        .map_err(|e| RuntimeError::InvalidArgument(format!("emit_mma_splitk_only_ptx: {e}")))?;
    let candidates = generate_tc_splitk_candidates(target.max_sram_per_sm_bytes());
    let flops = 2.0 * f64::from(m) * f64::from(k) * f64::from(n);
    let ev_s = crate::CudaEvent::new_timed(session)?;
    let ev_e = crate::CudaEvent::new_timed(session)?;
    let mut evaluations = Vec::with_capacity(candidates.len());
    let mut pruned_spill = 0_usize;
    let mut best: Option<(TuneCandidate, f64, f64, u32)> = None;

    for cand in candidates {
        let max_reg_opt = (cand.max_regs > 0).then_some(cand.max_regs);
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
                    "pruned by ptxas spill gate ({spill_bytes} B spill, {} regs)",
                    stats.max_registers
                )),
                median_us: None,
                tflops: None,
            });
            continue;
        }
        let loaded = session.load_cubin_or_ptx(&cubin, &ptx)?;
        let is_128 = cand.tile_m >= 128 && cand.tile_n >= 128;
        let split_k = cand.pipe_stages.max(1);
        let run_once = || -> Result<(), RuntimeError> {
            if is_128 {
                let (mut pa, mut pb, mut po) = (
                    d_a_h.as_device_ptr(),
                    d_b_h.as_device_ptr(),
                    d_c.as_device_ptr(),
                );
                let (mut pm, mut pk, mut pn, mut psilu) = (m, k, n, 0_u32);
                let mut params: [*mut c_void; 7] = [
                    (&mut pa as *mut u64).cast(),
                    (&mut pb as *mut u64).cast(),
                    (&mut po as *mut u64).cast(),
                    (&mut pm as *mut u32).cast(),
                    (&mut pk as *mut u32).cast(),
                    (&mut pn as *mut u32).cast(),
                    (&mut psilu as *mut u32).cast(),
                ];
                unsafe {
                    session.launch_kernel_on_stream(
                        &loaded,
                        "strata_rt_gemm_tc_128x128",
                        (n.div_ceil(128), m.div_ceil(128), 1),
                        (256, 1, 1),
                        0,
                        std::ptr::null_mut(),
                        &mut params,
                    )
                }
            } else {
                let dst = if split_k > 1 {
                    d_partial.as_device_ptr()
                } else {
                    d_c.as_device_ptr()
                };
                let (mut pa, mut pb, mut pbias, mut pres, mut pdst) = (
                    d_a_h.as_device_ptr(),
                    d_b_h.as_device_ptr(),
                    0_u64,
                    0_u64,
                    dst,
                );
                let (mut pm, mut pk, mut pn, mut psk, mut pepi) = (m, k, n, split_k, 0_u32);
                let mut params: [*mut c_void; 10] = [
                    (&mut pa as *mut u64).cast(),
                    (&mut pb as *mut u64).cast(),
                    (&mut pbias as *mut u64).cast(),
                    (&mut pres as *mut u64).cast(),
                    (&mut pdst as *mut u64).cast(),
                    (&mut pm as *mut u32).cast(),
                    (&mut pk as *mut u32).cast(),
                    (&mut pn as *mut u32).cast(),
                    (&mut psk as *mut u32).cast(),
                    (&mut pepi as *mut u32).cast(),
                ];
                unsafe {
                    session.launch_kernel_on_stream(
                        &loaded,
                        "strata_rt_gemm_tc_splitk",
                        (n.div_ceil(64), m.div_ceil(64), split_k),
                        (128, 1, 1),
                        0,
                        std::ptr::null_mut(),
                        &mut params,
                    )?;
                }
                if split_k > 1 {
                    let mut ppart = d_partial.as_device_ptr();
                    let (mut pb2, mut pr2, mut po) = (0_u64, 0_u64, d_c.as_device_ptr());
                    let total = m * n;
                    let (mut ptot, mut pn2, mut psk2, mut pepi2) = (total, n, split_k, 0_u32);
                    let mut rparams: [*mut c_void; 8] = [
                        (&mut ppart as *mut u64).cast(),
                        (&mut pb2 as *mut u64).cast(),
                        (&mut pr2 as *mut u64).cast(),
                        (&mut po as *mut u64).cast(),
                        (&mut ptot as *mut u32).cast(),
                        (&mut pn2 as *mut u32).cast(),
                        (&mut psk2 as *mut u32).cast(),
                        (&mut pepi2 as *mut u32).cast(),
                    ];
                    unsafe {
                        session.launch_kernel_on_stream(
                            &loaded,
                            "strata_rt_splitk_reduce_epilogue",
                            (total.div_ceil(256), 1, 1),
                            (256, 1, 1),
                            0,
                            std::ptr::null_mut(),
                            &mut rparams,
                        )?;
                    }
                }
                Ok(())
            }
        };

        for _ in 0..3 {
            run_once()?;
        }
        session.synchronize()?;
        let got0 = d_c.copy_to_host_f32(1)?[0];
        if (got0 - ref0_f32).abs() > 1e-1 {
            evaluations.push(CandidateEval {
                candidate: cand,
                registers_used: stats.max_registers,
                spill_bytes: 0,
                pruned_reason: Some(format!("parity failure got={got0} ref={ref0_f32}")),
                median_us: None,
                tflops: None,
            });
            continue;
        }
        let bench_iters = iters.max(10);
        let mut times = Vec::with_capacity(bench_iters);
        for _ in 0..bench_iters {
            ev_s.record_default()?;
            run_once()?;
            ev_e.record_default()?;
            ev_e.synchronize()?;
            times.push(f64::from(ev_s.elapsed_ms(&ev_e)?) * 1000.0);
        }
        times.sort_by(|x, y| x.total_cmp(y));
        let median_us = times[times.len() / 2];
        let tflops = flops / (median_us * 1e6);
        if best.as_ref().is_none_or(|(_, bus, _, _)| median_us < *bus) {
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
            "Split-K TC autotuner found zero non-spilling schedules".to_owned(),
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
