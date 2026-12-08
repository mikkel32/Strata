use std::collections::{BTreeMap, HashMap};

use strata_ir::{
    BinaryOp, BlockId, Function, FunctionBuilder, Inst, Module, ModuleBuilder, Op, Terminator,
    UnaryOp, ValueId, ValueOrigin, verify,
};
use strata_syntax::Span;
use strata_types::{DType, MemoryTier, TensorType, ValueType};

use crate::error::AutodiffError;
use crate::remat::{
    RematPlan, SavedTensorInfo, plan_rematerialization_with_regions, simulate_saved_activation_hbm,
};
use crate::trace::flatten_forward;
use crate::vjp_ops::collect_backward_dependencies;

#[derive(Debug, Clone)]
pub struct GradConfig {
    pub target_fn: String,
    /// Optional explicit parameter indices to differentiate with respect to.
    /// When empty, differentiates with respect to every differentiable (`f32`/`bf16`/`t1.58`) parameter.
    pub wrt_params: Vec<usize>,
    /// Optional static HBM activation budget in bytes triggering selective rematerialization.
    pub vram_cap_bytes: Option<u64>,
    /// Concrete dimension bindings used for static HBM sizing when differentiating generic functions.
    pub concrete_dims: BTreeMap<String, u64>,
}

impl GradConfig {
    #[must_use]
    pub fn for_fn(name: impl Into<String>) -> Self {
        Self {
            target_fn: name.into(),
            wrt_params: Vec::new(),
            vram_cap_bytes: None,
            concrete_dims: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn with_vram_cap(mut self, bytes: u64) -> Self {
        self.vram_cap_bytes = Some(bytes);
        self
    }

    #[must_use]
    pub fn with_wrt(mut self, params: Vec<usize>) -> Self {
        self.wrt_params = params;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GradReport {
    pub grad_fn_name: String,
    pub wrt_param_names: Vec<String>,
    pub saved_tensors: Vec<SavedTensorInfo>,
    pub rematerialized_count: usize,
    pub baseline_hbm_bytes: u64,
    pub optimized_hbm_bytes: u64,
    pub simulated_peak_saved_hbm_bytes: u64,
}

/// Pure `TensorIR -> TensorIR` reverse-mode VJP compiler pass with optional VRAM-budget rematerialization.
///
/// Emits a new verified function `@<target>_grad` returning `(forward_value, dparam_0, dparam_1, ...)`
/// inside the returned `Module`, verifying both input and output IR via `strata_ir::verify`.
pub fn differentiate(
    module: &Module,
    config: &GradConfig,
) -> Result<(Module, GradReport), AutodiffError> {
    verify(module).map_err(AutodiffError::InputVerificationFailed)?;

    let (_, target_fn) = module
        .find_function(&config.target_fn)
        .ok_or_else(|| AutodiffError::FunctionNotFound(config.target_fn.clone()))?;

    let ret_tensor = module
        .type_of(target_fn.ret_type)
        .ok_or_else(|| {
            AutodiffError::UnsupportedReturnType(
                "autodiff target must return a single floating-point Tensor".to_owned(),
            )
        })?
        .clone();
    if !ret_tensor.dtype.is_compute_capable() {
        return Err(AutodiffError::UnsupportedReturnType(format!(
            "output dtype `{}` is not floating-point",
            ret_tensor.dtype
        )));
    }

    // Resolve wrt parameter indices.
    let wrt_indices: Vec<usize> = if config.wrt_params.is_empty() {
        target_fn
            .params
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                let ty = module.type_of(p.ty)?;
                ty.dtype.is_differentiable().then_some(i)
            })
            .collect()
    } else {
        for &idx in &config.wrt_params {
            let Some(p) = target_fn.params.get(idx) else {
                return Err(AutodiffError::InvalidWrtParam {
                    index: idx,
                    param_count: target_fn.params.len(),
                });
            };
            let ty = module
                .type_of(p.ty)
                .ok_or_else(|| AutodiffError::Internal("missing param type".to_owned()))?;
            if !ty.dtype.is_differentiable() {
                return Err(AutodiffError::NonDifferentiableParam {
                    name: p.name.clone(),
                });
            }
        }
        config.wrt_params.clone()
    };

    // Step 1: Flatten helper calls and bounded loops into a pure straight-line forward SSA trace.
    let (flat_mod, flat_fn, checkpoint_regions) =
        flatten_forward(module, target_fn, &config.concrete_dims)?;

    // Step 2: Determine which forward values are needed by backward VJP rules and plan rematerialization.
    let needed_by_bwd = collect_backward_dependencies(&flat_mod, &flat_fn);
    let remat_plan = plan_rematerialization_with_regions(
        &flat_mod,
        &flat_fn,
        &needed_by_bwd,
        config.vram_cap_bytes,
        &config.concrete_dims,
        &checkpoint_regions,
    );

    // Step 3: Build the combined forward + backward value-and-grad function in a verified Module.
    let mut mb = ModuleBuilder::from_module(module)?;
    let grad_fn_name = format!("{}_grad", target_fn.name);

    // Compute exact gradient return types (for t1.58 params, STE gradient has f32 dtype).
    let mut grad_ret_elems = vec![ret_tensor.clone()];
    let mut wrt_param_names = Vec::with_capacity(wrt_indices.len());
    for &pidx in &wrt_indices {
        let p = &flat_fn.params[pidx];
        let pty = flat_mod
            .type_of(p.ty)
            .ok_or_else(|| AutodiffError::Internal("missing flat param type".to_owned()))?;
        let grad_dtype = match pty.dtype {
            DType::F32
            | DType::Fp8E4m3
            | DType::Fp8E5m2
            | DType::T1_58
            | DType::U2
            | DType::Fp4
            | DType::BitPlane { .. }
            | DType::ProceduralWeight { .. } => DType::F32,
            DType::Bf16 => DType::Bf16,
            DType::I32 => {
                return Err(AutodiffError::NonDifferentiableParam {
                    name: p.name.clone(),
                });
            }
        };
        grad_ret_elems.push(pty.with_dtype(grad_dtype));
        wrt_param_names.push(p.name.clone());
    }

    let full_ret_vty = if grad_ret_elems.len() == 1 {
        ValueType::Tensor(grad_ret_elems[0].clone())
    } else {
        ValueType::Tuple(grad_ret_elems.clone())
    };
    let full_ret_tid = mb.intern_value_type(full_ret_vty)?;

    let mut fb = FunctionBuilder::new(
        grad_fn_name.clone(),
        flat_fn.dim_params.clone(),
        full_ret_tid,
        flat_fn.span,
    );

    let mut fwd_map: HashMap<ValueId, ValueId> = HashMap::new();
    for p in &flat_fn.params {
        let pty = flat_mod
            .type_of(p.ty)
            .ok_or_else(|| AutodiffError::Internal("missing param type".to_owned()))?
            .clone();
        let tid = mb.intern_type(pty)?;
        let vid = fb.add_param(p.name.clone(), tid, p.span)?;
        fwd_map.insert(p.value, vid);
    }

    let entry = flat_fn
        .blocks
        .get(BlockId(0))
        .ok_or_else(|| AutodiffError::Internal("flat forward missing bb0".to_owned()))?;

    // Emit the forward pass.
    for &iid in &entry.insts {
        let inst = flat_fn
            .insts
            .get(iid)
            .ok_or_else(|| AutodiffError::Internal("missing flat inst".to_owned()))?;
        let new_vid = clone_inst_with_map(&flat_mod, &flat_fn, inst, &fwd_map, &mut mb, &mut fb)?;
        fwd_map.insert(inst.result, new_vid);
    }
    let fwd_inst_count = entry.insts.len();

    let Terminator::Return(flat_ret_id) = entry.terminator;
    let emitted_ret_val = *fwd_map
        .get(&flat_ret_id)
        .ok_or_else(|| AutodiffError::Internal("missing mapped forward output".to_owned()))?;

    // Seed adjoint of forward output = ones(ret_tensor.shape) in ret_tensor.tier.
    let mut ctx = VjpContext {
        flat_mod: &flat_mod,
        flat_fn: &flat_fn,
        mb: &mut mb,
        fb: &mut fb,
        fwd_map,
        remat_cache: HashMap::new(),
        remat_plan: &remat_plan,
        adjoints: HashMap::new(),
    };

    let seed_tid = ctx.mb.intern_type(ret_tensor.clone())?;
    let seed_val = ctx
        .fb
        .emit(Op::Fill { scalar: 1.0 }, seed_tid, flat_fn.span)?;
    ctx.adjoints.insert(flat_ret_id, seed_val);

    let region_starts: std::collections::HashSet<usize> =
        checkpoint_regions.iter().map(|r| r.inst_start).collect();

    // Reverse sweep over forward instructions (clearing region-local `remat_cache` at each
    // checkpoint boundary so rematerialized activations drop cleanly between stacked layers!).
    for (idx, &iid) in entry.insts.iter().enumerate().rev() {
        let inst = flat_fn.insts.get(iid).ok_or_else(|| {
            AutodiffError::Internal("missing flat inst in reverse sweep".to_owned())
        })?;
        if let Some(dy) = ctx.adjoints.get(&inst.result).copied() {
            ctx.emit_vjp_for_inst(inst, dy)?;
        }
        if region_starts.contains(&idx) {
            ctx.remat_cache.clear();
        }
    }

    // Collect output + parameter gradients (zero-filling any unused wrt param).
    let mut ret_values = vec![emitted_ret_val];
    for (&pidx, expected_grad_ty) in wrt_indices.iter().zip(grad_ret_elems.iter().skip(1)) {
        let p = &flat_fn.params[pidx];
        let g = if let Some(adj) = ctx.adjoints.get(&p.value).copied() {
            ctx.match_dtype(adj, expected_grad_ty, p.span)?
        } else {
            let ztid = ctx.mb.intern_type(expected_grad_ty.clone())?;
            ctx.fb.emit(Op::Fill { scalar: 0.0 }, ztid, p.span)?
        };
        ret_values.push(g);
    }

    let final_ret = if ret_values.len() == 1 {
        ret_values[0]
    } else {
        ctx.fb.emit(
            Op::MakeTuple {
                elements: ret_values,
            },
            full_ret_tid,
            flat_fn.span,
        )?
    };

    let grad_fn = fb.finish(final_ret)?;
    mb.add_function(grad_fn.clone())?;
    let out_mod = mb.finish()?;

    let simulated_peak_saved_hbm_bytes =
        simulate_saved_activation_hbm(&out_mod, &grad_fn, fwd_inst_count, &config.concrete_dims);

    let report = GradReport {
        grad_fn_name,
        wrt_param_names,
        saved_tensors: remat_plan.saved_info,
        rematerialized_count: remat_plan.rematerialize.len(),
        baseline_hbm_bytes: remat_plan.baseline_hbm_bytes,
        optimized_hbm_bytes: remat_plan.optimized_hbm_bytes,
        simulated_peak_saved_hbm_bytes,
    };

    Ok((out_mod, report))
}

pub(crate) struct VjpContext<'a> {
    pub(crate) flat_mod: &'a Module,
    pub(crate) flat_fn: &'a Function,
    pub(crate) mb: &'a mut ModuleBuilder,
    pub(crate) fb: &'a mut FunctionBuilder,
    pub(crate) fwd_map: HashMap<ValueId, ValueId>,
    pub(crate) remat_cache: HashMap<ValueId, ValueId>,
    pub(crate) remat_plan: &'a RematPlan,
    pub(crate) adjoints: HashMap<ValueId, ValueId>,
}

impl<'a> VjpContext<'a> {
    pub(crate) fn flat_value_ty(&self, vid: ValueId) -> Result<ValueType, AutodiffError> {
        let tid = self
            .flat_fn
            .values
            .get(vid)
            .ok_or_else(|| AutodiffError::Internal(format!("missing flat value {vid}")))?
            .ty;
        self.flat_mod
            .value_type_of(tid)
            .cloned()
            .ok_or_else(|| AutodiffError::Internal(format!("missing flat value type {vid}")))
    }

    pub(crate) fn emitted_value_ty(&self, vid: ValueId) -> Result<ValueType, AutodiffError> {
        let tid = self
            .fb
            .value_type_id(vid)
            .ok_or_else(|| AutodiffError::Internal(format!("missing emitted value {vid}")))?;
        self.mb
            .value_type_of(tid)
            .cloned()
            .ok_or_else(|| AutodiffError::Internal(format!("missing emitted value type {vid}")))
    }

    pub(crate) fn flat_tensor_ty(&self, vid: ValueId) -> Result<TensorType, AutodiffError> {
        let tid = self
            .flat_fn
            .values
            .get(vid)
            .ok_or_else(|| AutodiffError::Internal(format!("missing flat value {vid}")))?
            .ty;
        self.flat_mod
            .type_of(tid)
            .cloned()
            .ok_or_else(|| AutodiffError::Internal(format!("non-tensor flat value {vid}")))
    }

    pub(crate) fn emitted_tensor_ty(&self, vid: ValueId) -> Result<TensorType, AutodiffError> {
        let tid = self
            .fb
            .value_type_id(vid)
            .ok_or_else(|| AutodiffError::Internal(format!("missing emitted value {vid}")))?;
        self.mb
            .value_type_of(tid)
            .and_then(ValueType::as_tensor)
            .cloned()
            .ok_or_else(|| AutodiffError::Internal(format!("non-tensor emitted value {vid}")))
    }

    /// Retrieve a forward value inside the backward pass, rematerializing it on demand
    /// if the VRAM-budget solver excluded it from the saved activation set.
    pub(crate) fn get_fwd_for_bwd(&mut self, orig_vid: ValueId) -> Result<ValueId, AutodiffError> {
        if !self.remat_plan.rematerialize.contains(&orig_vid) {
            return self.fwd_map.get(&orig_vid).copied().ok_or_else(|| {
                AutodiffError::Internal(format!("missing forward value {orig_vid}"))
            });
        }
        if let Some(&cached) = self.remat_cache.get(&orig_vid) {
            return Ok(cached);
        }
        let vdef = self
            .flat_fn
            .values
            .get(orig_vid)
            .ok_or_else(|| AutodiffError::Internal(format!("missing flat val {orig_vid}")))?;
        let ValueOrigin::Inst(iid) = vdef.origin else {
            return self
                .fwd_map
                .get(&orig_vid)
                .copied()
                .ok_or_else(|| AutodiffError::Internal(format!("missing param {orig_vid}")));
        };
        let inst = self
            .flat_fn
            .insts
            .get(iid)
            .ok_or_else(|| AutodiffError::Internal(format!("missing inst {iid}")))?;

        // Recursively materialize dependencies first.
        let mut local_map = HashMap::new();
        for dep in crate::remat::op_operands(&inst.op) {
            let resolved = self.get_fwd_for_bwd(dep)?;
            local_map.insert(dep, resolved);
        }
        let remat_vid = clone_inst_with_map(
            self.flat_mod,
            self.flat_fn,
            inst,
            &local_map,
            self.mb,
            self.fb,
        )?;
        self.remat_cache.insert(orig_vid, remat_vid);
        Ok(remat_vid)
    }

    /// Accumulate a backward gradient contribution `grad` into `target_orig_vid`,
    /// handling DAG fan-out across any memory tier (`REG`, `SRAM`, `HBM`) cleanly.
    pub(crate) fn accumulate_grad(
        &mut self,
        target_orig_vid: ValueId,
        grad: ValueId,
        span: Span,
    ) -> Result<(), AutodiffError> {
        let Some(existing) = self.adjoints.get(&target_orig_vid).copied() else {
            self.adjoints.insert(target_orig_vid, grad);
            return Ok(());
        };
        let existing_vty = self.emitted_value_ty(existing)?;
        if let ValueType::Jagged(jty) = existing_vty {
            let tid = self.mb.intern_value_type(ValueType::Jagged(jty))?;
            let summed = self.fb.emit(
                Op::Binary {
                    kind: BinaryOp::Add,
                    lhs: existing,
                    rhs: grad,
                },
                tid,
                span,
            )?;
            self.adjoints.insert(target_orig_vid, summed);
            return Ok(());
        }
        let ty = self.emitted_tensor_ty(existing)?;
        let grad_matched = self.match_dtype(grad, &ty, span)?;
        let summed = match ty.tier {
            MemoryTier::Reg => {
                let tid = self.mb.intern_type(ty)?;
                self.fb.emit(
                    Op::Binary {
                        kind: BinaryOp::Add,
                        lhs: existing,
                        rhs: grad_matched,
                    },
                    tid,
                    span,
                )?
            }
            MemoryTier::Sram | MemoryTier::Tmem => {
                let tier = ty.tier;
                let reg_ty = ty.with_tier(MemoryTier::Reg);
                let reg_tid = self.mb.intern_type(reg_ty)?;
                let tier_tid = self.mb.intern_type(ty)?;
                let a = self.fb.emit(
                    Op::MoveTier {
                        src: existing,
                        from: tier,
                        to: MemoryTier::Reg,
                    },
                    reg_tid,
                    span,
                )?;
                let b = self.fb.emit(
                    Op::MoveTier {
                        src: grad_matched,
                        from: tier,
                        to: MemoryTier::Reg,
                    },
                    reg_tid,
                    span,
                )?;
                let sum = self.fb.emit(
                    Op::Binary {
                        kind: BinaryOp::Add,
                        lhs: a,
                        rhs: b,
                    },
                    reg_tid,
                    span,
                )?;
                self.fb.emit(
                    Op::MoveTier {
                        src: sum,
                        from: MemoryTier::Reg,
                        to: tier,
                    },
                    tier_tid,
                    span,
                )?
            }
            MemoryTier::Hbm => {
                let sram_ty = ty.with_tier(MemoryTier::Sram);
                let reg_ty = ty.with_tier(MemoryTier::Reg);
                let hbm_tid = self.mb.intern_type(ty)?;
                let sram_tid = self.mb.intern_type(sram_ty)?;
                let reg_tid = self.mb.intern_type(reg_ty)?;
                let a_s = self.fb.emit(
                    Op::MoveTier {
                        src: existing,
                        from: MemoryTier::Hbm,
                        to: MemoryTier::Sram,
                    },
                    sram_tid,
                    span,
                )?;
                let a_r = self.fb.emit(
                    Op::MoveTier {
                        src: a_s,
                        from: MemoryTier::Sram,
                        to: MemoryTier::Reg,
                    },
                    reg_tid,
                    span,
                )?;
                let b_s = self.fb.emit(
                    Op::MoveTier {
                        src: grad_matched,
                        from: MemoryTier::Hbm,
                        to: MemoryTier::Sram,
                    },
                    sram_tid,
                    span,
                )?;
                let b_r = self.fb.emit(
                    Op::MoveTier {
                        src: b_s,
                        from: MemoryTier::Sram,
                        to: MemoryTier::Reg,
                    },
                    reg_tid,
                    span,
                )?;
                let sum_r = self.fb.emit(
                    Op::Binary {
                        kind: BinaryOp::Add,
                        lhs: a_r,
                        rhs: b_r,
                    },
                    reg_tid,
                    span,
                )?;
                let sum_s = self.fb.emit(
                    Op::MoveTier {
                        src: sum_r,
                        from: MemoryTier::Reg,
                        to: MemoryTier::Sram,
                    },
                    sram_tid,
                    span,
                )?;
                self.fb.emit(
                    Op::MoveTier {
                        src: sum_s,
                        from: MemoryTier::Sram,
                        to: MemoryTier::Hbm,
                    },
                    hbm_tid,
                    span,
                )?
            }
        };
        self.adjoints.insert(target_orig_vid, summed);
        Ok(())
    }

    pub(crate) fn match_dtype(
        &mut self,
        val: ValueId,
        target: &TensorType,
        span: Span,
    ) -> Result<ValueId, AutodiffError> {
        let cur = self.emitted_tensor_ty(val)?;
        if cur.dtype == target.dtype {
            return Ok(val);
        }
        match cur.tier {
            MemoryTier::Reg => {
                let tid = self.mb.intern_type(cur.with_dtype(target.dtype))?;
                Ok(self.fb.emit(
                    Op::Cast {
                        input: val,
                        target: target.dtype,
                    },
                    tid,
                    span,
                )?)
            }
            MemoryTier::Sram | MemoryTier::Tmem => {
                let tier = cur.tier;
                let r_in = self.mb.intern_type(cur.with_tier(MemoryTier::Reg))?;
                let r_out = self
                    .mb
                    .intern_type(cur.with_tier(MemoryTier::Reg).with_dtype(target.dtype))?;
                let s_out = self.mb.intern_type(cur.with_dtype(target.dtype))?;
                let reg = self.fb.emit(
                    Op::MoveTier {
                        src: val,
                        from: tier,
                        to: MemoryTier::Reg,
                    },
                    r_in,
                    span,
                )?;
                let casted = self.fb.emit(
                    Op::Cast {
                        input: reg,
                        target: target.dtype,
                    },
                    r_out,
                    span,
                )?;
                Ok(self.fb.emit(
                    Op::MoveTier {
                        src: casted,
                        from: MemoryTier::Reg,
                        to: tier,
                    },
                    s_out,
                    span,
                )?)
            }
            MemoryTier::Hbm => {
                let s_in = self.mb.intern_type(cur.with_tier(MemoryTier::Sram))?;
                let r_in = self.mb.intern_type(cur.with_tier(MemoryTier::Reg))?;
                let r_out = self
                    .mb
                    .intern_type(cur.with_tier(MemoryTier::Reg).with_dtype(target.dtype))?;
                let s_out = self
                    .mb
                    .intern_type(cur.with_tier(MemoryTier::Sram).with_dtype(target.dtype))?;
                let h_out = self.mb.intern_type(cur.with_dtype(target.dtype))?;
                let s = self.fb.emit(
                    Op::MoveTier {
                        src: val,
                        from: MemoryTier::Hbm,
                        to: MemoryTier::Sram,
                    },
                    s_in,
                    span,
                )?;
                let r = self.fb.emit(
                    Op::MoveTier {
                        src: s,
                        from: MemoryTier::Sram,
                        to: MemoryTier::Reg,
                    },
                    r_in,
                    span,
                )?;
                let c = self.fb.emit(
                    Op::Cast {
                        input: r,
                        target: target.dtype,
                    },
                    r_out,
                    span,
                )?;
                let cs = self.fb.emit(
                    Op::MoveTier {
                        src: c,
                        from: MemoryTier::Reg,
                        to: MemoryTier::Sram,
                    },
                    s_out,
                    span,
                )?;
                Ok(self.fb.emit(
                    Op::MoveTier {
                        src: cs,
                        from: MemoryTier::Sram,
                        to: MemoryTier::Hbm,
                    },
                    h_out,
                    span,
                )?)
            }
        }
    }

    pub(crate) fn emit_fill_val(
        &mut self,
        vty: &ValueType,
        like_emitted: ValueId,
        scalar: f64,
        span: Span,
    ) -> Result<ValueId, AutodiffError> {
        match vty {
            ValueType::Tensor(t) => self.emit_fill_reg(t, scalar, span),
            ValueType::Jagged(j) => {
                let tid = self.mb.intern_value_type(ValueType::Jagged(j.clone()))?;
                Ok(self.fb.emit(
                    Op::JaggedFill {
                        like: like_emitted,
                        scalar,
                    },
                    tid,
                    span,
                )?)
            }
            ValueType::Tuple(_) => Err(AutodiffError::Internal(
                "cannot fill scalar for tuple type".to_owned(),
            )),
        }
    }

    pub(crate) fn emit_bin_val(
        &mut self,
        kind: BinaryOp,
        lhs: ValueId,
        rhs: ValueId,
        vty: &ValueType,
        span: Span,
    ) -> Result<ValueId, AutodiffError> {
        match vty {
            ValueType::Tensor(t) => self.emit_bin_reg(kind, lhs, rhs, t, span),
            ValueType::Jagged(j) => {
                let tid = self.mb.intern_value_type(ValueType::Jagged(j.clone()))?;
                Ok(self.fb.emit(Op::Binary { kind, lhs, rhs }, tid, span)?)
            }
            ValueType::Tuple(_) => Err(AutodiffError::Internal(
                "cannot emit binary op for tuple type".to_owned(),
            )),
        }
    }

    pub(crate) fn emit_unary_val(
        &mut self,
        kind: UnaryOp,
        input: ValueId,
        vty: &ValueType,
        span: Span,
    ) -> Result<ValueId, AutodiffError> {
        match vty {
            ValueType::Tensor(t) => self.emit_unary_reg(kind, input, t, span),
            ValueType::Jagged(j) => {
                let tid = self.mb.intern_value_type(ValueType::Jagged(j.clone()))?;
                Ok(self.fb.emit(Op::Unary { kind, input }, tid, span)?)
            }
            ValueType::Tuple(_) => Err(AutodiffError::Internal(
                "cannot emit unary op for tuple type".to_owned(),
            )),
        }
    }

    pub(crate) fn emit_fill_reg(
        &mut self,
        ty: &TensorType,
        scalar: f64,
        span: Span,
    ) -> Result<ValueId, AutodiffError> {
        let tid = self.mb.intern_type(ty.with_tier(MemoryTier::Reg))?;
        Ok(self.fb.emit(Op::Fill { scalar }, tid, span)?)
    }

    pub(crate) fn emit_bin_reg(
        &mut self,
        kind: BinaryOp,
        lhs: ValueId,
        rhs: ValueId,
        ty: &TensorType,
        span: Span,
    ) -> Result<ValueId, AutodiffError> {
        let tid = self.mb.intern_type(ty.with_tier(MemoryTier::Reg))?;
        Ok(self.fb.emit(Op::Binary { kind, lhs, rhs }, tid, span)?)
    }

    pub(crate) fn emit_unary_reg(
        &mut self,
        kind: UnaryOp,
        input: ValueId,
        ty: &TensorType,
        span: Span,
    ) -> Result<ValueId, AutodiffError> {
        let tid = self.mb.intern_type(ty.with_tier(MemoryTier::Reg))?;
        Ok(self.fb.emit(Op::Unary { kind, input }, tid, span)?)
    }
}

pub(crate) fn clone_inst_with_map(
    src_mod: &Module,
    src_fn: &Function,
    inst: &Inst,
    map: &HashMap<ValueId, ValueId>,
    mb: &mut ModuleBuilder,
    fb: &mut FunctionBuilder,
) -> Result<ValueId, AutodiffError> {
    let orig_tid = src_fn
        .values
        .get(inst.result)
        .ok_or_else(|| AutodiffError::Internal("missing result value".to_owned()))?
        .ty;
    let vty = src_mod
        .value_type_of(orig_tid)
        .ok_or_else(|| AutodiffError::Internal("missing result type".to_owned()))?
        .clone();
    let tid = mb.intern_value_type(vty)?;
    let get = |v: ValueId| -> Result<ValueId, AutodiffError> {
        map.get(&v)
            .copied()
            .ok_or_else(|| AutodiffError::Internal(format!("missing mapped operand {v}")))
    };

    let cloned_op = match &inst.op {
        Op::ConstTensor { data } => Op::ConstTensor { data: data.clone() },
        Op::Fill { scalar } => Op::Fill { scalar: *scalar },
        Op::MoveTier { src, from, to } => Op::MoveTier {
            src: get(*src)?,
            from: *from,
            to: *to,
        },
        Op::MatMul { lhs, rhs } => Op::MatMul {
            lhs: get(*lhs)?,
            rhs: get(*rhs)?,
        },
        Op::Binary { kind, lhs, rhs } => Op::Binary {
            kind: *kind,
            lhs: get(*lhs)?,
            rhs: get(*rhs)?,
        },
        Op::Unary { kind, input } => Op::Unary {
            kind: *kind,
            input: get(*input)?,
        },
        Op::Reduce { kind, input, axis } => Op::Reduce {
            kind: *kind,
            input: get(*input)?,
            axis: *axis,
        },
        Op::Broadcast { input, target } => Op::Broadcast {
            input: get(*input)?,
            target: target.clone(),
        },
        Op::Reshape { input, target } => Op::Reshape {
            input: get(*input)?,
            target: target.clone(),
        },
        Op::Transpose { input, dim0, dim1 } => Op::Transpose {
            input: get(*input)?,
            dim0: *dim0,
            dim1: *dim1,
        },
        Op::Slice {
            input,
            axis,
            start,
            len,
        } => Op::Slice {
            input: get(*input)?,
            axis: *axis,
            start: start.clone(),
            len: len.clone(),
        },
        Op::Concat { lhs, rhs, axis } => Op::Concat {
            lhs: get(*lhs)?,
            rhs: get(*rhs)?,
            axis: *axis,
        },
        Op::Gather { src, indices, axis } => Op::Gather {
            src: get(*src)?,
            indices: get(*indices)?,
            axis: *axis,
        },
        Op::ScatterAdd {
            dst,
            indices,
            src,
            axis,
        } => Op::ScatterAdd {
            dst: get(*dst)?,
            indices: get(*indices)?,
            src: get(*src)?,
            axis: *axis,
        },
        Op::Cast { input, target } => Op::Cast {
            input: get(*input)?,
            target: *target,
        },
        Op::UnpackT158 { input, target } => Op::UnpackT158 {
            input: get(*input)?,
            target: *target,
        },
        Op::PackT158 { input } => Op::PackT158 {
            input: get(*input)?,
        },
        Op::PackT158Layout { input, layout } => Op::PackT158Layout {
            input: get(*input)?,
            layout: *layout,
        },
        Op::UnpackSubByte { input, target } => Op::UnpackSubByte {
            input: get(*input)?,
            target: *target,
        },
        Op::PackSubByte { input, target } => Op::PackSubByte {
            input: get(*input)?,
            target: *target,
        },
        Op::RouteTopK { logits, top_k } => Op::RouteTopK {
            logits: get(*logits)?,
            top_k: *top_k,
        },
        Op::JaggedGather {
            src,
            route,
            weighted,
        } => Op::JaggedGather {
            src: get(*src)?,
            route: get(*route)?,
            weighted: *weighted,
        },
        Op::GroupedMatMul { lhs, rhs } => Op::GroupedMatMul {
            lhs: get(*lhs)?,
            rhs: get(*rhs)?,
        },
        Op::GroupedMatMulGradW { lhs, grad_out } => Op::GroupedMatMulGradW {
            lhs: get(*lhs)?,
            grad_out: get(*grad_out)?,
        },
        Op::JaggedScatterAdd {
            src,
            route,
            weighted,
        } => Op::JaggedScatterAdd {
            src: get(*src)?,
            route: get(*route)?,
            weighted: *weighted,
        },
        Op::RouteTopKGrad {
            routed_out,
            grad_y,
            route,
        } => Op::RouteTopKGrad {
            routed_out: get(*routed_out)?,
            grad_y: get(*grad_y)?,
            route: get(*route)?,
        },
        Op::JaggedFill { like, scalar } => Op::JaggedFill {
            like: get(*like)?,
            scalar: *scalar,
        },
        Op::Collective {
            kind,
            input,
            axis,
            world_size,
        } => Op::Collective {
            kind: *kind,
            input: get(*input)?,
            axis: *axis,
            world_size: *world_size,
        },
        Op::Fwht { input, block_size } => Op::Fwht {
            input: get(*input)?,
            block_size: *block_size,
        },
        Op::MakeTuple { elements } => {
            let mut out = Vec::with_capacity(elements.len());
            for &e in elements {
                out.push(get(e)?);
            }
            Op::MakeTuple { elements: out }
        }
        Op::TupleGet { tuple, index } => Op::TupleGet {
            tuple: get(*tuple)?,
            index: *index,
        },
        Op::ForLoop { .. } | Op::Call { .. } => {
            return Err(AutodiffError::Internal(
                "unexpected unflattened Call/ForLoop in flat trace".to_owned(),
            ));
        }
    };
    Ok(fb.emit(cloned_op, tid, inst.span)?)
}
