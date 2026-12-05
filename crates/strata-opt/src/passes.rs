use std::collections::{HashMap, HashSet};

use strata_ir::{
    BlockId, Function, FunctionBuilder, InstId, IrBuildError, Module, ModuleBuilder, Op,
    Terminator, ValueId, ValueOrigin, verify,
};
use strata_types::{DType, MemoryTier};

use crate::rewrite::{direct_operands, rebuild_function, remap_op};

/// Bit-Unpack Sinking pass: guarantees `t1.58` weights remain packed across `HBM <-> SRAM`
/// and unpack strictly at `SRAM -> REG`.
///
/// Rewrites premature `unpack_t158(w_reg)` -> `store_sram` [-> `store_hbm` -> `load_sram`] -> `load_reg`
/// into keeping `w_reg` packed in `t1.58` across memory tiers and emitting `unpack_t158` in `REG`.
pub fn sink_bit_unpack(module: &Module) -> Result<(Module, usize), IrBuildError> {
    verify(module).map_err(IrBuildError::VerificationFailed)?;
    let mut mb = ModuleBuilder::new();
    let mut sunk_count = 0_usize;

    for (_, func) in module.functions.iter() {
        let (new_fn, sunk) = sink_bit_unpack_fn(module, func, &mut mb)?;
        sunk_count += sunk;
        mb.add_function(new_fn)?;
    }

    Ok((mb.finish()?, sunk_count))
}

fn sink_bit_unpack_fn(
    module: &Module,
    func: &Function,
    mb: &mut ModuleBuilder,
) -> Result<(Function, usize), IrBuildError> {
    let entry = func
        .blocks
        .get(BlockId(0))
        .ok_or_else(|| IrBuildError::Internal("missing bb0".to_owned()))?;

    // Map any REG value that came from spilling an unpacked sub-byte tensor back to `(packed_src, target_dtype, is_t158)`.
    let mut packed_origin: HashMap<ValueId, (ValueId, DType, bool)> = HashMap::new();
    for &iid in &entry.insts {
        let Some(inst) = func.insts.get(iid) else {
            continue;
        };
        if let Op::MoveTier {
            src,
            from: MemoryTier::Sram,
            to: MemoryTier::Reg,
        } = &inst.op
            && let Some((packed_src, target_dt, is_t158)) = trace_spilled_unpack(func, *src)
        {
            packed_origin.insert(inst.result, (packed_src, target_dt, is_t158));
        }
    }

    if packed_origin.is_empty() {
        let rebuilt = rebuild_function(module, func, mb, &HashMap::new(), None)?;
        return Ok((rebuilt, 0));
    }

    let ret_vty = module
        .value_type_of(func.ret_type)
        .ok_or_else(|| IrBuildError::Internal("missing ret type".to_owned()))?
        .clone();
    let ret_tid = mb.intern_value_type(ret_vty)?;
    let mut fb = FunctionBuilder::new(
        func.name.clone(),
        func.dim_params.clone(),
        ret_tid,
        func.span,
    );
    fb.set_step_megakernel(func.is_step_megakernel, func.vram_cap_bytes);
    let mut val_map: HashMap<ValueId, ValueId> = HashMap::new();

    for p in &func.params {
        let pty = module
            .value_type_of(p.ty)
            .ok_or_else(|| IrBuildError::Internal("missing param ty".to_owned()))?
            .clone();
        let tid = mb.intern_value_type(pty)?;
        let vid = fb.add_param(p.name.clone(), tid, p.span)?;
        val_map.insert(p.value, vid);
    }

    let mut sunk = 0_usize;
    for &iid in &entry.insts {
        let inst = func
            .insts
            .get(iid)
            .ok_or_else(|| IrBuildError::Internal("missing inst".to_owned()))?;
        let orig_tid = func
            .values
            .get(inst.result)
            .ok_or_else(|| IrBuildError::Internal("missing val".to_owned()))?
            .ty;
        let orig_vty = module
            .value_type_of(orig_tid)
            .ok_or_else(|| IrBuildError::Internal("missing ty".to_owned()))?
            .clone();
        let new_tid = mb.intern_value_type(orig_vty)?;

        if let Some(&(packed_src_orig, target_dt, is_t158)) = packed_origin.get(&inst.result) {
            let packed_mapped = *val_map
                .get(&packed_src_orig)
                .ok_or_else(|| IrBuildError::Internal("missing packed src".to_owned()))?;
            let unpack_op = if is_t158 {
                Op::UnpackT158 {
                    input: packed_mapped,
                    target: target_dt,
                }
            } else {
                Op::UnpackSubByte {
                    input: packed_mapped,
                    target: target_dt,
                }
            };
            let unpacked = fb.emit(unpack_op, new_tid, inst.span)?;
            val_map.insert(inst.result, unpacked);
            sunk += 1;
            continue;
        }

        if matches!(inst.op, Op::ForLoop { .. }) {
            // Preserve functions with loops via standard rebuilder when no sink hits inside loops.
            let rebuilt = rebuild_function(module, func, mb, &HashMap::new(), None)?;
            return Ok((rebuilt, 0));
        }

        let new_op = remap_op(&inst.op, &val_map)?;
        let vid = fb.emit(new_op, new_tid, inst.span)?;
        val_map.insert(inst.result, vid);
    }

    let Terminator::Return(ret_id) = entry.terminator;
    let new_ret = *val_map
        .get(&ret_id)
        .ok_or_else(|| IrBuildError::Internal("missing ret".to_owned()))?;
    Ok((fb.finish(new_ret)?, sunk))
}

/// Trace `SRAM -> HBM -> SRAM -> REG -> Unpack(packed)` or `SRAM -> REG -> Unpack(packed)`.
fn trace_spilled_unpack(func: &Function, sram_val: ValueId) -> Option<(ValueId, DType, bool)> {
    let mut cur = sram_val;
    for _ in 0..4 {
        let vdef = func.values.get(cur)?;
        let ValueOrigin::Inst(iid) = vdef.origin else {
            return None;
        };
        let inst = func.insts.get(iid)?;
        match &inst.op {
            Op::MoveTier { src, .. } => cur = *src,
            Op::UnpackT158 { input, target } => return Some((*input, *target, true)),
            Op::UnpackSubByte { input, target } => return Some((*input, *target, false)),
            _ => return None,
        }
    }
    None
}

/// 2. Redundant `MoveTier` Elimination & Vertical/Epilogue Fusion.
///
/// Eliminates `REG -> SRAM -> REG` and `REG -> SRAM -> HBM -> SRAM -> REG` round-trip spills
/// as well as identity `Cast` ops, keeping fused matmul + bias + elementwise chains strictly in `REG`.
pub fn eliminate_redundant_moves_and_fuse(
    module: &Module,
) -> Result<(Module, usize), IrBuildError> {
    verify(module).map_err(IrBuildError::VerificationFailed)?;
    let mut mb = ModuleBuilder::new();
    let mut eliminated = 0_usize;

    for (_, func) in module.functions.iter() {
        let mut aliases: HashMap<ValueId, ValueId> = HashMap::new();
        if let Some(entry) = func.blocks.get(BlockId(0)) {
            for &iid in &entry.insts {
                let Some(inst) = func.insts.get(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::MoveTier {
                        src,
                        from: MemoryTier::Sram,
                        to: MemoryTier::Reg,
                    } => {
                        if let Some(orig_reg) = trace_reg_roundtrip(func, *src) {
                            aliases.insert(inst.result, orig_reg);
                            eliminated += 1;
                        }
                    }
                    Op::Cast { input, target } => {
                        if let Some(in_ty) =
                            func.values.get(*input).and_then(|v| module.type_of(v.ty))
                            && in_ty.dtype == *target
                        {
                            aliases.insert(inst.result, *input);
                            eliminated += 1;
                        }
                    }
                    _ => {}
                }
            }
        }
        let new_fn = rebuild_function(module, func, &mut mb, &aliases, None)?;
        mb.add_function(new_fn)?;
    }

    Ok((mb.finish()?, eliminated))
}

fn trace_reg_roundtrip(func: &Function, sram_val: ValueId) -> Option<ValueId> {
    let vdef = func.values.get(sram_val)?;
    let ValueOrigin::Inst(iid) = vdef.origin else {
        return None;
    };
    let inst = func.insts.get(iid)?;
    match &inst.op {
        // Case A: REG -> SRAM -> REG
        Op::MoveTier {
            src,
            from: MemoryTier::Reg,
            to: MemoryTier::Sram,
        } => Some(*src),
        // Case B: REG -> SRAM -> HBM -> SRAM -> REG
        Op::MoveTier {
            src: hbm_val,
            from: MemoryTier::Hbm,
            to: MemoryTier::Sram,
        } => {
            let hdef = func.values.get(*hbm_val)?;
            let ValueOrigin::Inst(hiid) = hdef.origin else {
                return None;
            };
            let hinst = func.insts.get(hiid)?;
            let Op::MoveTier {
                src: sram_store,
                from: MemoryTier::Sram,
                to: MemoryTier::Hbm,
            } = &hinst.op
            else {
                return None;
            };
            let sdef = func.values.get(*sram_store)?;
            let ValueOrigin::Inst(siid) = sdef.origin else {
                return None;
            };
            let sinst = func.insts.get(siid)?;
            if let Op::MoveTier {
                src: reg_orig,
                from: MemoryTier::Reg,
                to: MemoryTier::Sram,
            } = &sinst.op
            {
                Some(*reg_orig)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// 3. Common Subexpression Elimination (CSE) on pure SSA instructions.
pub fn cse(module: &Module) -> Result<(Module, usize), IrBuildError> {
    verify(module).map_err(IrBuildError::VerificationFailed)?;
    let mut mb = ModuleBuilder::new();
    let mut deduped = 0_usize;

    for (_, func) in module.functions.iter() {
        let mut seen: HashMap<String, ValueId> = HashMap::new();
        let mut aliases: HashMap<ValueId, ValueId> = HashMap::new();

        if let Some(entry) = func.blocks.get(BlockId(0)) {
            for &iid in &entry.insts {
                let Some(inst) = func.insts.get(iid) else {
                    continue;
                };
                if matches!(inst.op, Op::ForLoop { .. } | Op::Call { .. }) {
                    continue;
                }
                let tid = func.values.get(inst.result).map(|v| v.ty);
                let key = format!("{tid:?}::{:?}", inst.op);
                if let Some(&existing) = seen.get(&key) {
                    aliases.insert(inst.result, existing);
                    deduped += 1;
                } else {
                    seen.insert(key, inst.result);
                }
            }
        }
        let new_fn = rebuild_function(module, func, &mut mb, &aliases, None)?;
        mb.add_function(new_fn)?;
    }

    Ok((mb.finish()?, deduped))
}

/// 4. Dead Code Elimination (DCE) pruning unreachable instructions from `Terminator::Return`.
pub fn dce(module: &Module) -> Result<(Module, usize), IrBuildError> {
    verify(module).map_err(IrBuildError::VerificationFailed)?;
    let mut mb = ModuleBuilder::new();
    let mut removed = 0_usize;

    for (_, func) in module.functions.iter() {
        let entry = func
            .blocks
            .get(BlockId(0))
            .ok_or_else(|| IrBuildError::Internal("missing bb0".to_owned()))?;
        let Terminator::Return(ret_id) = entry.terminator;

        let mut live_vals: HashSet<ValueId> = HashSet::from([ret_id]);
        let mut live_insts: HashSet<InstId> = HashSet::new();
        let mut worklist = vec![ret_id];

        while let Some(vid) = worklist.pop() {
            let Some(vdef) = func.values.get(vid) else {
                continue;
            };
            if let ValueOrigin::Inst(iid) = vdef.origin
                && live_insts.insert(iid)
                && let Some(inst) = func.insts.get(iid)
            {
                if let Op::ForLoop { body, .. } = &inst.op {
                    for &inner_iid in &body.insts {
                        live_insts.insert(inner_iid);
                    }
                }
                for op_vid in direct_operands(func, &inst.op) {
                    if live_vals.insert(op_vid) {
                        worklist.push(op_vid);
                    }
                }
            }
        }

        let before = func.insts.len();
        let after = live_insts.len();
        removed += before.saturating_sub(after);

        let new_fn = rebuild_function(module, func, &mut mb, &HashMap::new(), Some(&live_insts))?;
        mb.add_function(new_fn)?;
    }

    Ok((mb.finish()?, removed))
}
