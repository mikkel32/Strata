//! Milestone 77 — Millisecond `.str` -> Fused 0-Spill PTX -> Symbolic VJP -> CUDA Graph JIT
//! Evaluator for `strata invent`.
//!
//! Shares ONE [`CudaSession`] and ONE [`GpuKernelLib`] across all mutated AST candidates so each
//! candidate compiles, verifies 0-spill ELF64 CUBINs via NVIDIA `cuLink*`, runs a 3-step NaN &
//! gradient-health smoke check, captures a zero-alloc hardware CUDA Graph, micro-trains on real
//! held-out corpus tokens, and scores strictly by `Intelligence_Per_Joule` in milliseconds!

#![deny(unsafe_op_in_unsafe_fn)]

use std::path::Path;
use std::ptr;
use std::rc::Rc;
use std::time::Instant;

use strata_autodiff::{GradConfig, differentiate};
use strata_codegen_cpu::{TensorData, TensorValue, run_function_f64_inputs, run_function_value};
use strata_invent::{
    CandidateEval, CanonicalHash, InventDomain, InventGraph, MapElitesSearch, MicroBenchDims,
    MutationKind, compile_invent_graph, estimate_graph_footprint_bytes,
};
use strata_ir::verify as verify_ir;
use strata_types::{DType, MemoryTier};

use crate::cuda_graph::{CudaEvent, CudaGraphExec, CudaStream};
use crate::executor::eval_function_gpu_vals_ex;
use crate::executor_fused::{BufferArena, CompiledFusedModule};
use crate::executor_ops::GpuVal;
use crate::gpu_ops::GpuKernelLib;
use crate::{CudaSession, DeviceBuffer, RuntimeError};

/// Summary of an autonomous `strata invent` live GPU discovery run.
#[derive(Debug, Clone)]
pub struct InventRunReport {
    pub gpu_name: String,
    pub domain: InventDomain,
    pub dims: MicroBenchDims,
    pub baseline_val_loss: f64,
    pub candidates_evaluated: usize,
    pub candidates_passed_0spill: usize,
    pub candidates_rejected_spill: usize,
    pub candidates_rejected_health: usize,
    pub duplicates_skipped: usize,
    pub stability_rejected: usize,
    pub occupied_map_elites_bins: usize,
    pub elapsed_secs: f64,
    pub top_elites: Vec<CandidateEval>,
    pub elite_vjp_max_rel_err: f64,
    pub elite_gpu_cpu_max_err: f64,
    pub vram_delta_bytes: i64,
}

/// Real-corpus train/validation feature & one-hot target tensors built strictly from disjoint slices.
#[derive(Debug, Clone)]
struct RealCorpusSplit {
    train_x: Vec<f32>,
    train_s: Vec<f32>,
    train_target: Vec<f32>,
    val_x: Vec<f32>,
    val_s: Vec<f32>,
    val_target: Vec<f32>,
}

/// Deterministic real-text byte/bigrams encoder into `[B, D]` context vectors & `[B, V]` targets
/// using a strict 75% train / 25% held-out validation split (zero overlap!).
fn build_real_corpus_split(corpus_bytes: &[u8], dims: MicroBenchDims) -> RealCorpusSplit {
    let b = dims.batch;
    let d = dims.dim;
    let v = dims.vocab;

    // Fallback to deterministic ASCII prose if file is empty (never panics).
    let src: &[u8] = if corpus_bytes.len() >= 128 {
        corpus_bytes
    } else {
        b"From fairest creatures we desire increase, that thereby beauty's rose might never die. \
          When forty winters shall besiege thy brow and dig deep trenches in thy beauty's field."
    };

    // Map top frequent ASCII bytes into `[0..V)` compact token vocabulary.
    let mut counts = [0usize; 256];
    for &byte in src {
        counts[byte as usize] += 1;
    }
    let mut order: Vec<(usize, u8)> = counts
        .iter()
        .enumerate()
        .map(|(ch, &cnt)| (cnt, ch as u8))
        .collect();
    order.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut lut = [0usize; 256];
    for (rank, &(_, ch)) in order.iter().enumerate() {
        lut[ch as usize] = rank.min(v - 1);
    }

    let tokens: Vec<usize> = src.iter().map(|&ch| lut[ch as usize]).collect();
    let split_idx = ((tokens.len() * 3) / 4)
        .max(16)
        .min(tokens.len().saturating_sub(8));
    let train_toks = &tokens[..split_idx];
    let val_toks = &tokens[split_idx..];

    let encode_window = |toks: &[usize]| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut x = vec![0.0_f32; b * d];
        let mut s = vec![0.0_f32; b * d];
        let mut tgt = vec![0.0_f32; b * v];
        let n = toks.len().saturating_sub(4).max(1);
        for row in 0..b {
            let pos = (row * (n / b.max(1)).max(1)) % n;
            let t0 = toks[pos];
            let t1 = toks[(pos + 1) % toks.len()];
            let t2 = toks[(pos + 2) % toks.len()];
            let t3 = toks[(pos + 3) % toks.len()];
            // Smooth sinusoidal + one-hot spectral embedding of (t0, t1, t2) -> predict t3!
            for col in 0..d {
                let phase_x = ((t2 * 7 + t1 * 3 + col) as f32) * 0.31;
                let phase_s = ((t1 * 5 + t0 * 11 + col) as f32) * 0.27;
                let boost_x = if col == (t2 % d) { 1.0_f32 } else { 0.0 };
                let boost_s = if col == (t1 % d) { 1.0_f32 } else { 0.0 };
                x[row * d + col] = 0.35 * phase_x.sin() + 0.65 * boost_x;
                s[row * d + col] = 0.35 * phase_s.cos() + 0.65 * boost_s;
            }
            tgt[row * v + (t3 % v)] = 1.0_f32;
        }
        (x, s, tgt)
    };

    let (train_x, train_s, train_target) = encode_window(train_toks);
    let (val_x, val_s, val_target) = encode_window(val_toks);
    RealCorpusSplit {
        train_x,
        train_s,
        train_target,
        val_x,
        val_s,
        val_target,
    }
}

/// Deterministic Xavier-scaled weight initializer shared across all candidates for fair scoring.
fn det_init_matrix(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let scale = (1.0_f32 / (rows.max(1) as f32).sqrt()) * 0.5;
    let mut state = seed;
    (0..rows * cols)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((state >> 32) as f32) / (u32::MAX as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

/// Millisecond GPU JIT evaluator reusing ONE [`CudaSession`] and ONE [`GpuKernelLib`].
#[derive(Debug)]
pub struct InventJitEvaluator<'a> {
    session: &'a CudaSession,
    kernels: GpuKernelLib<'a>,
    dims: MicroBenchDims,
    split: RealCorpusSplit,
    w_in_init: Vec<f32>,
    w_mix_init: Vec<f32>,
    w_head_init: Vec<f32>,
    d_train_x: Rc<DeviceBuffer>,
    d_train_s: Rc<DeviceBuffer>,
    d_train_tgt: Rc<DeviceBuffer>,
    d_val_x: Rc<DeviceBuffer>,
    d_val_s: Rc<DeviceBuffer>,
    d_val_tgt: Rc<DeviceBuffer>,
}

impl<'a> InventJitEvaluator<'a> {
    /// Construct a shared-context JIT evaluator backed by real corpus bytes (`75%/25%` split).
    pub fn new(
        session: &'a CudaSession,
        dims: MicroBenchDims,
        corpus_path: Option<&Path>,
    ) -> Result<Self, RuntimeError> {
        let corpus_bytes = match corpus_path {
            Some(p) => std::fs::read(p).unwrap_or_default(),
            None => std::fs::read("examples/data/shakespeare_corpus.txt").unwrap_or_default(),
        };
        let split = build_real_corpus_split(&corpus_bytes, dims);
        let kernels = GpuKernelLib::load(session)?;
        let w_in_init = det_init_matrix(dims.dim, dims.dim, 0x77_0001);
        let w_mix_init = det_init_matrix(dims.dim, dims.dim, 0x77_0002);
        let w_head_init = det_init_matrix(dims.dim, dims.vocab, 0x77_0003);

        let d_train_x = Rc::new(session.alloc_and_upload_f32(&split.train_x)?);
        let d_train_s = Rc::new(session.alloc_and_upload_f32(&split.train_s)?);
        let d_train_tgt = Rc::new(session.alloc_and_upload_f32(&split.train_target)?);
        let d_val_x = Rc::new(session.alloc_and_upload_f32(&split.val_x)?);
        let d_val_s = Rc::new(session.alloc_and_upload_f32(&split.val_s)?);
        let d_val_tgt = Rc::new(session.alloc_and_upload_f32(&split.val_target)?);

        Ok(Self {
            session,
            kernels,
            dims,
            split,
            w_in_init,
            w_mix_init,
            w_head_init,
            d_train_x,
            d_train_s,
            d_train_tgt,
            d_val_x,
            d_val_s,
            d_val_tgt,
        })
    }

    /// Evaluate ONE candidate [`InventGraph`] end-to-end on live GPU:
    /// `.str` -> verified `TensorIR` -> `strata-autodiff` VJP -> 0-spill `cuLink*` CUBIN ->
    /// 3-step NaN/grad-health smoke -> hardware CUDA Graph `micro_steps` train -> held-out val loss.
    pub fn evaluate_candidate(
        &self,
        graph: &InventGraph,
        hash: CanonicalHash,
        mutation: MutationKind,
        baseline_val_loss: f64,
        micro_steps: usize,
    ) -> Result<CandidateEval, RuntimeError> {
        let t_wall = Instant::now();
        let mem_bytes = estimate_graph_footprint_bytes(graph, self.dims);

        let (_src, module) = compile_invent_graph(graph, self.dims)
            .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?;

        // Trainable parameter indices in `invent_loss`: 3 (`w_in`), 4 (`w_mix`), 5 (`w_head`), 6.. (`params`)
        let n_extra = graph.params.len();
        let wrt: Vec<usize> = (3..6 + n_extra).collect();
        let grad_cfg = GradConfig::for_fn("invent_loss").with_wrt(wrt);
        let (grad_module, grad_report) = differentiate(&module, &grad_cfg)
            .map_err(|e| RuntimeError::InvalidArgument(format!("autodiff failed: {e}")))?;
        verify_ir(&grad_module).map_err(|errs| {
            RuntimeError::InvalidArgument(format!("grad IR invalid: {:?}", errs.first()))
        })?;

        let (fused, max_regs, spills_bytes) =
            CompiledFusedModule::compile_audited(self.session, &grad_module, self.kernels.target)?;
        if spills_bytes > 0 {
            let wall = t_wall.elapsed().as_secs_f64().max(1e-6);
            return Ok(CandidateEval {
                hash,
                graph: graph.clone(),
                mutation,
                baseline_val_loss,
                val_loss: f64::INFINITY,
                wall_clock_secs: wall,
                step_us: f64::INFINITY,
                memory_bytes: mem_bytes,
                max_regs,
                spills_bytes,
                intelligence_per_joule: f64::NEG_INFINITY,
                finite_grad_healthy: false,
            });
        }

        // Upload fresh initial weights & AdamW moments for this candidate.
        let mut p_w: Vec<Rc<DeviceBuffer>> = Vec::with_capacity(3 + n_extra);
        let mut p_m: Vec<DeviceBuffer> = Vec::with_capacity(3 + n_extra);
        let mut p_v: Vec<DeviceBuffer> = Vec::with_capacity(3 + n_extra);
        let mut p_shapes: Vec<Vec<usize>> = Vec::with_capacity(3 + n_extra);
        let mut p_lens: Vec<usize> = Vec::with_capacity(3 + n_extra);

        let base_inits: [(&[f32], Vec<usize>); 3] = [
            (&self.w_in_init, vec![self.dims.dim, self.dims.dim]),
            (&self.w_mix_init, vec![self.dims.dim, self.dims.dim]),
            (&self.w_head_init, vec![self.dims.dim, self.dims.vocab]),
        ];
        for (vals, shape) in base_inits {
            p_w.push(Rc::new(self.session.alloc_and_upload_f32(vals)?));
            p_m.push(
                self.session
                    .alloc_and_upload_f32(&vec![0.0_f32; vals.len()])?,
            );
            p_v.push(
                self.session
                    .alloc_and_upload_f32(&vec![0.0_f32; vals.len()])?,
            );
            p_lens.push(vals.len());
            p_shapes.push(shape);
        }
        for p in &graph.params {
            p_w.push(Rc::new(self.session.alloc_and_upload_f32(&[p.init_value])?));
            p_m.push(self.session.alloc_and_upload_f32(&[0.0_f32])?);
            p_v.push(self.session.alloc_and_upload_f32(&[0.0_f32])?);
            p_lens.push(1);
            p_shapes.push(vec![1, 1]);
        }

        let make_args =
            |x: &Rc<DeviceBuffer>, s: &Rc<DeviceBuffer>, tgt: &Rc<DeviceBuffer>| -> Vec<GpuVal> {
                let mut args = Vec::with_capacity(6 + n_extra);
                args.push(GpuVal::F32 {
                    shape: vec![self.dims.batch, self.dims.dim],
                    tier: MemoryTier::Hbm,
                    logical_dtype: DType::F32,
                    buf: Rc::clone(x),
                });
                args.push(GpuVal::F32 {
                    shape: vec![self.dims.batch, self.dims.dim],
                    tier: MemoryTier::Hbm,
                    logical_dtype: DType::F32,
                    buf: Rc::clone(s),
                });
                args.push(GpuVal::F32 {
                    shape: vec![self.dims.batch, self.dims.vocab],
                    tier: MemoryTier::Hbm,
                    logical_dtype: DType::F32,
                    buf: Rc::clone(tgt),
                });
                for (w_buf, sh) in p_w.iter().zip(&p_shapes) {
                    args.push(GpuVal::F32 {
                        shape: sh.clone(),
                        tier: MemoryTier::Hbm,
                        logical_dtype: DType::F32,
                        buf: Rc::clone(w_buf),
                    });
                }
                args
            };

        let train_args = make_args(&self.d_train_x, &self.d_train_s, &self.d_train_tgt);
        let adamw_state = self.session.alloc_and_upload_f32(&[1.0, 1.0, 1.0, 1.0])?;
        let lr = 3e-2_f32;
        let wd = 1e-4_f32;

        // 1. Capture hardware CUDA Graph (Record -> Replay) for zero-overhead micro-training!
        let stream: CudaStream = self.session.create_stream()?;
        let mut arena = BufferArena::new_record();
        let mut dry_launches = 0_u64;
        self.kernels.set_active_stream(stream.raw());
        let dry_out = eval_function_gpu_vals_ex(
            &self.kernels,
            Some(&fused),
            Some(&mut arena),
            &grad_module,
            &grad_report.grad_fn_name,
            &train_args,
            None,
            &mut dry_launches,
        );
        self.kernels.set_active_stream(ptr::null_mut());
        drop(dry_out?);
        stream.synchronize()?;

        let mut arena = arena.into_replay();
        let mut loss_buf_slot: Option<Rc<DeviceBuffer>> = None;
        let mut first_grad_buf: Option<Rc<DeviceBuffer>> = None;
        let mut cap_launches = 0_u64;
        let graph_exec = CudaGraphExec::capture(&stream, |raw_stream| {
            self.kernels.set_active_stream(raw_stream);
            let res = (|| -> Result<(), RuntimeError> {
                let out = eval_function_gpu_vals_ex(
                    &self.kernels,
                    Some(&fused),
                    Some(&mut arena),
                    &grad_module,
                    &grad_report.grad_fn_name,
                    &train_args,
                    None,
                    &mut cap_launches,
                )?;
                let GpuVal::Tuple(elems) = out else {
                    return Err(RuntimeError::InvalidArgument(
                        "grad fn must return tuple".to_owned(),
                    ));
                };
                if let Some(GpuVal::F32 { buf, .. }) = elems.first() {
                    loss_buf_slot = Some(Rc::clone(buf));
                }
                if let Some(GpuVal::F32 { buf, .. }) = elems.get(1) {
                    first_grad_buf = Some(Rc::clone(buf));
                }
                self.kernels.adamw_tick(&adamw_state)?;
                for (((w_b, m_b), v_b), (len, grad_v)) in p_w
                    .iter()
                    .zip(p_m.iter())
                    .zip(p_v.iter())
                    .zip(p_lens.iter().zip(elems.iter().skip(1)))
                {
                    if let GpuVal::F32 { buf: g_b, .. } = grad_v {
                        self.kernels.adamw_step_graph(
                            w_b,
                            g_b,
                            m_b,
                            v_b,
                            &adamw_state,
                            *len as u32,
                            lr,
                            wd,
                        )?;
                    }
                }
                Ok(())
            })();
            self.kernels.set_active_stream(ptr::null_mut());
            res
        })?;

        let loss_buf = loss_buf_slot.ok_or_else(|| {
            RuntimeError::InvalidArgument("captured graph missing loss buffer".to_owned())
        })?;

        // 2. Instant 3-step NaN & gradient-health smoke check!
        let mut healthy = true;
        for _ in 0..3 {
            graph_exec.launch(&stream)?;
        }
        stream.synchronize()?;
        let smoke_loss = loss_buf.copy_to_host_f32(1)?[0];
        if !smoke_loss.is_finite() || smoke_loss > 50.0 {
            healthy = false;
        }
        if healthy && let Some(ref gb) = first_grad_buf {
            let g_sample = gb.copy_to_host_f32(self.dims.dim.min(16))?;
            let mut sq_sum = 0.0_f32;
            for &v in &g_sample {
                if !v.is_finite() {
                    healthy = false;
                    break;
                }
                sq_sum += v * v;
            }
            if sq_sum <= 1e-18 {
                healthy = false;
            }
        }
        if !healthy {
            let wall = t_wall.elapsed().as_secs_f64().max(1e-6);
            return Ok(CandidateEval {
                hash,
                graph: graph.clone(),
                mutation,
                baseline_val_loss,
                val_loss: f64::INFINITY,
                wall_clock_secs: wall,
                step_us: f64::INFINITY,
                memory_bytes: mem_bytes,
                max_regs,
                spills_bytes,
                intelligence_per_joule: f64::NEG_INFINITY,
                finite_grad_healthy: false,
            });
        }

        // 3. Timed CUDA Graph micro-training steps (measuring pure GPU `step_us`)!
        let remaining_steps = micro_steps.saturating_sub(3).max(4);
        let ev0 = CudaEvent::new_timed(self.session)?;
        let ev1 = CudaEvent::new_timed(self.session)?;
        ev0.record(&stream)?;
        for _ in 0..remaining_steps {
            graph_exec.launch(&stream)?;
        }
        ev1.record(&stream)?;
        stream.synchronize()?;
        let step_us = (f64::from(ev0.elapsed_ms(&ev1)?) * 1000.0) / (remaining_steps as f64);

        // 4. Held-out validation loss strictly on disjoint 25% val split!
        let val_args = make_args(&self.d_val_x, &self.d_val_s, &self.d_val_tgt);
        let mut val_launches = 0_u64;
        let val_out = eval_function_gpu_vals_ex(
            &self.kernels,
            Some(&fused),
            None,
            &grad_module,
            "invent_loss",
            &val_args,
            None,
            &mut val_launches,
        )?;
        self.session.synchronize()?;
        let val_loss = match val_out {
            GpuVal::F32 { buf, .. } => f64::from(buf.copy_to_host_f32(1)?[0]),
            _ => f64::INFINITY,
        };
        let wall_secs = t_wall.elapsed().as_secs_f64().max(1e-6);
        let ipj = CandidateEval::compute_ipj(baseline_val_loss, val_loss, wall_secs);

        Ok(CandidateEval {
            hash,
            graph: graph.clone(),
            mutation,
            baseline_val_loss,
            val_loss,
            wall_clock_secs: wall_secs,
            step_us,
            memory_bytes: mem_bytes,
            max_regs,
            spills_bytes,
            intelligence_per_joule: ipj,
            finite_grad_healthy: val_loss.is_finite(),
        })
    }

    /// Verify exact VJP finite-difference parity AND GPU-vs-CPU parity on a surviving elite graph.
    /// Returns `(vjp_max_rel_err, gpu_cpu_max_err)`.
    pub fn verify_elite_vjp_parity(&self, graph: &InventGraph) -> Result<(f64, f64), RuntimeError> {
        let (_src, module) = compile_invent_graph(graph, self.dims)
            .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?;
        let n_extra = graph.params.len();
        let wrt: Vec<usize> = (3..6 + n_extra).collect();
        let (grad_module, grad_report) =
            differentiate(&module, &GradConfig::for_fn("invent_loss").with_wrt(wrt))
                .map_err(|e| RuntimeError::InvalidArgument(format!("autodiff failed: {e}")))?;

        let make_cpu_args = |w_in: &[f32]| -> Vec<TensorValue> {
            let mut v = vec![
                TensorValue {
                    shape: vec![self.dims.batch, self.dims.dim],
                    tier: MemoryTier::Hbm,
                    data: TensorData::F32(self.split.val_x.clone()),
                },
                TensorValue {
                    shape: vec![self.dims.batch, self.dims.dim],
                    tier: MemoryTier::Hbm,
                    data: TensorData::F32(self.split.val_s.clone()),
                },
                TensorValue {
                    shape: vec![self.dims.batch, self.dims.vocab],
                    tier: MemoryTier::Hbm,
                    data: TensorData::F32(self.split.val_target.clone()),
                },
                TensorValue {
                    shape: vec![self.dims.dim, self.dims.dim],
                    tier: MemoryTier::Hbm,
                    data: TensorData::F32(w_in.to_vec()),
                },
                TensorValue {
                    shape: vec![self.dims.dim, self.dims.dim],
                    tier: MemoryTier::Hbm,
                    data: TensorData::F32(self.w_mix_init.clone()),
                },
                TensorValue {
                    shape: vec![self.dims.dim, self.dims.vocab],
                    tier: MemoryTier::Hbm,
                    data: TensorData::F32(self.w_head_init.clone()),
                },
            ];
            for p in &graph.params {
                v.push(TensorValue {
                    shape: vec![1, 1],
                    tier: MemoryTier::Hbm,
                    data: TensorData::F32(vec![p.init_value]),
                });
            }
            v
        };

        let cpu_args = make_cpu_args(&self.w_in_init);
        let cpu_grad_out =
            run_function_value(&grad_module, &grad_report.grad_fn_name, &cpu_args)
                .map_err(|e| RuntimeError::InvalidArgument(format!("CPU oracle failed: {e}")))?;
        let cpu_elems = cpu_grad_out
            .as_tuple()
            .ok_or_else(|| RuntimeError::InvalidArgument("expected tuple from grad fn".into()))?;
        let analytic_dw_in = cpu_elems[1]
            .to_f32_vec()
            .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?;
        let analytic_dw_mix = cpu_elems[2]
            .to_f32_vec()
            .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?;
        let analytic_dw_head = cpu_elems[3]
            .to_f32_vec()
            .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?;
        let cpu_loss = cpu_elems[0]
            .to_f32_vec()
            .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?[0];

        // Exact f64 directional central finite-difference VJP check across ALL weights `(w_in, w_mix, w_head)`:
        // checks `<grad, d> == (L(W + eps*d) - L(W - eps*d)) / (2*eps)` in double precision (eps = 1e-6)
        // along 6 deterministic Rademacher directions (zero f32 cancellation, tests every coordinate!).
        let eps = 1e-6_f64;
        let mut max_rel_err = 0.0_f64;
        let mut rng_state = 0x77_F1D1_0001_u64;
        let mut next_sign = || -> f64 {
            rng_state = rng_state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            if (rng_state >> 63) == 0 { 1.0 } else { -1.0 }
        };
        let mut shapes = vec![
            vec![self.dims.batch, self.dims.dim],
            vec![self.dims.batch, self.dims.dim],
            vec![self.dims.batch, self.dims.vocab],
            vec![self.dims.dim, self.dims.dim],
            vec![self.dims.dim, self.dims.dim],
            vec![self.dims.dim, self.dims.vocab],
        ];
        for _ in &graph.params {
            shapes.push(vec![1, 1]);
        }
        let val_x_f64: Vec<f64> = self.split.val_x.iter().map(|&x| f64::from(x)).collect();
        let val_s_f64: Vec<f64> = self.split.val_s.iter().map(|&x| f64::from(x)).collect();
        let val_t_f64: Vec<f64> = self
            .split
            .val_target
            .iter()
            .map(|&x| f64::from(x))
            .collect();
        let w_in_f64: Vec<f64> = self.w_in_init.iter().map(|&x| f64::from(x)).collect();
        let w_mix_f64: Vec<f64> = self.w_mix_init.iter().map(|&x| f64::from(x)).collect();
        let w_head_f64: Vec<f64> = self.w_head_init.iter().map(|&x| f64::from(x)).collect();

        let eval_f64_loss =
            |w_in: Vec<f64>, w_mix: Vec<f64>, w_head: Vec<f64>| -> Result<f64, RuntimeError> {
                let mut bufs: Vec<Result<Vec<f64>, Vec<i32>>> = vec![
                    Ok(val_x_f64.clone()),
                    Ok(val_s_f64.clone()),
                    Ok(val_t_f64.clone()),
                    Ok(w_in),
                    Ok(w_mix),
                    Ok(w_head),
                ];
                for p in &graph.params {
                    bufs.push(Ok(vec![f64::from(p.init_value)]));
                }
                let out = run_function_f64_inputs(&module, "invent_loss", &shapes, &bufs)
                    .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?;
                Ok(out[0])
            };

        for _probe in 0..6usize {
            let mut w_in_p = w_in_f64.clone();
            let mut w_in_m = w_in_f64.clone();
            let mut w_mix_p = w_mix_f64.clone();
            let mut w_mix_m = w_mix_f64.clone();
            let mut w_head_p = w_head_f64.clone();
            let mut w_head_m = w_head_f64.clone();
            let mut ana_dir = 0.0_f64;
            for i in 0..w_in_p.len() {
                let s = next_sign();
                w_in_p[i] += eps * s;
                w_in_m[i] -= eps * s;
                ana_dir += f64::from(analytic_dw_in[i]) * s;
            }
            for i in 0..w_mix_p.len() {
                let s = next_sign();
                w_mix_p[i] += eps * s;
                w_mix_m[i] -= eps * s;
                ana_dir += f64::from(analytic_dw_mix[i]) * s;
            }
            for i in 0..w_head_p.len() {
                let s = next_sign();
                w_head_p[i] += eps * s;
                w_head_m[i] -= eps * s;
                ana_dir += f64::from(analytic_dw_head[i]) * s;
            }
            let lp = eval_f64_loss(w_in_p, w_mix_p, w_head_p)?;
            let lm = eval_f64_loss(w_in_m, w_mix_m, w_head_m)?;
            let num_dir = (lp - lm) / (2.0 * eps);
            let denom = ana_dir.abs().max(num_dir.abs()).max(1e-4);
            let rel = (ana_dir - num_dir).abs() / denom;
            if rel > max_rel_err {
                max_rel_err = rel;
            }
        }

        // Also compare live GPU loss & gradient against CPU oracle!
        let (fused, _regs, spills) =
            CompiledFusedModule::compile_audited(self.session, &grad_module, self.kernels.target)?;
        if spills > 0 {
            return Err(RuntimeError::InvalidArgument(format!(
                "elite unexpectedly spilled {spills} bytes"
            )));
        }
        let mut gpu_args = vec![
            GpuVal::F32 {
                shape: vec![self.dims.batch, self.dims.dim],
                tier: MemoryTier::Hbm,
                logical_dtype: DType::F32,
                buf: Rc::clone(&self.d_val_x),
            },
            GpuVal::F32 {
                shape: vec![self.dims.batch, self.dims.dim],
                tier: MemoryTier::Hbm,
                logical_dtype: DType::F32,
                buf: Rc::clone(&self.d_val_s),
            },
            GpuVal::F32 {
                shape: vec![self.dims.batch, self.dims.vocab],
                tier: MemoryTier::Hbm,
                logical_dtype: DType::F32,
                buf: Rc::clone(&self.d_val_tgt),
            },
            GpuVal::F32 {
                shape: vec![self.dims.dim, self.dims.dim],
                tier: MemoryTier::Hbm,
                logical_dtype: DType::F32,
                buf: Rc::new(self.session.alloc_and_upload_f32(&self.w_in_init)?),
            },
            GpuVal::F32 {
                shape: vec![self.dims.dim, self.dims.dim],
                tier: MemoryTier::Hbm,
                logical_dtype: DType::F32,
                buf: Rc::new(self.session.alloc_and_upload_f32(&self.w_mix_init)?),
            },
            GpuVal::F32 {
                shape: vec![self.dims.dim, self.dims.vocab],
                tier: MemoryTier::Hbm,
                logical_dtype: DType::F32,
                buf: Rc::new(self.session.alloc_and_upload_f32(&self.w_head_init)?),
            },
        ];
        for p in &graph.params {
            gpu_args.push(GpuVal::F32 {
                shape: vec![1, 1],
                tier: MemoryTier::Hbm,
                logical_dtype: DType::F32,
                buf: Rc::new(self.session.alloc_and_upload_f32(&[p.init_value])?),
            });
        }
        let mut launches = 0_u64;
        let gpu_out = eval_function_gpu_vals_ex(
            &self.kernels,
            Some(&fused),
            None,
            &grad_module,
            &grad_report.grad_fn_name,
            &gpu_args,
            None,
            &mut launches,
        )?;
        self.session.synchronize()?;
        let mut gpu_cpu_err = 0.0_f64;
        if let GpuVal::Tuple(g_elems) = gpu_out {
            if let Some(GpuVal::F32 { buf, .. }) = g_elems.first() {
                let gl = buf.copy_to_host_f32(1)?[0];
                gpu_cpu_err = gpu_cpu_err.max(f64::from((gl - cpu_loss).abs()));
            }
            if let Some(GpuVal::F32 { buf, .. }) = g_elems.get(1) {
                let gdw = buf.copy_to_host_f32(analytic_dw_in.len())?;
                for (&a, &b) in gdw.iter().zip(&analytic_dw_in) {
                    gpu_cpu_err = gpu_cpu_err.max(f64::from((a - b).abs()));
                }
            }
        }
        Ok((max_rel_err, gpu_cpu_err))
    }

    /// Run a complete live GPU autonomous discovery tournament of `budget` unique AST candidates.
    pub fn run_discovery(
        &self,
        domain: InventDomain,
        budget: usize,
        micro_steps: usize,
        seed: u64,
    ) -> Result<InventRunReport, RuntimeError> {
        let t0 = Instant::now();
        let vram_before = self.session.current_vram_bytes() as i64;

        let mut search = MapElitesSearch::new(domain, seed);
        let seeds = search.seed_population();

        // Evaluate Seed 0 first to lock an honest held-out baseline validation loss.
        let Some((base_graph, base_hash, base_arm)) = search.propose_next(&seeds) else {
            return Err(RuntimeError::InvalidArgument(
                "seed population empty".to_owned(),
            ));
        };
        let mut base_eval =
            self.evaluate_candidate(&base_graph, base_hash, base_arm, 0.0, micro_steps)?;
        let baseline_val_loss = base_eval.val_loss;
        base_eval.baseline_val_loss = baseline_val_loss;
        base_eval.intelligence_per_joule = 0.0;

        let mut evaluated = 1usize;
        let mut passed_0spill =
            usize::from(base_eval.spills_bytes == 0 && base_eval.finite_grad_healthy);
        let mut rejected_spill = usize::from(base_eval.spills_bytes > 0);
        let mut rejected_health =
            usize::from(base_eval.spills_bytes == 0 && !base_eval.finite_grad_healthy);
        search.observe(base_eval);

        while evaluated < budget {
            let Some((graph, hash, arm)) = search.propose_next(&seeds) else {
                break;
            };
            let ev = self.evaluate_candidate(&graph, hash, arm, baseline_val_loss, micro_steps)?;
            evaluated += 1;
            if ev.spills_bytes > 0 {
                rejected_spill += 1;
            } else if !ev.finite_grad_healthy {
                rejected_health += 1;
            } else {
                passed_0spill += 1;
            }
            search.observe(ev);
        }

        let top_elites: Vec<CandidateEval> = search.top_elites(5).into_iter().cloned().collect();
        let mut worst_vjp_rel = 0.0_f64;
        let mut worst_gpu_cpu = 0.0_f64;
        for elite in top_elites.iter().take(3) {
            let (rel, gc) = self.verify_elite_vjp_parity(&elite.graph)?;
            worst_vjp_rel = worst_vjp_rel.max(rel);
            worst_gpu_cpu = worst_gpu_cpu.max(gc);
        }

        let vram_after = self.session.current_vram_bytes() as i64;
        Ok(InventRunReport {
            gpu_name: self.session.device.name.clone(),
            domain,
            dims: self.dims,
            baseline_val_loss,
            candidates_evaluated: evaluated,
            candidates_passed_0spill: passed_0spill,
            candidates_rejected_spill: rejected_spill,
            candidates_rejected_health: rejected_health,
            duplicates_skipped: search.duplicates_skipped,
            stability_rejected: search.stability_rejected,
            occupied_map_elites_bins: search.occupied_bins(),
            elapsed_secs: t0.elapsed().as_secs_f64(),
            top_elites,
            elite_vjp_max_rel_err: worst_vjp_rel,
            elite_gpu_cpu_max_err: worst_gpu_cpu,
            vram_delta_bytes: vram_after - vram_before,
        })
    }
}
