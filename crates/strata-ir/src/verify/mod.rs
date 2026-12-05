mod ops;

use std::collections::HashSet;
use std::fmt;

use strata_syntax::Span;
use strata_types::{DimVarId, TensorType};

use crate::id::{InstId, TypeId, ValueId};
use crate::ir::{Function, Module, Terminator, ValueOrigin};

/// Structural, SSA, type, shape, bitwidth, or memory-tier violation in `TensorIR`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyError {
    pub function: Option<String>,
    pub span: Option<Span>,
    pub message: String,
}

impl VerifyError {
    pub(crate) fn module_err(message: impl Into<String>) -> Self {
        Self {
            function: None,
            span: None,
            message: message.into(),
        }
    }

    pub(crate) fn fn_err(func: &Function, span: Option<Span>, message: impl Into<String>) -> Self {
        Self {
            function: Some(func.name.clone()),
            span,
            message: message.into(),
        }
    }
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.function {
            Some(name) => write!(f, "IR verify error in `@{name}`: {}", self.message),
            None => write!(f, "IR verify error: {}", self.message),
        }
    }
}

impl std::error::Error for VerifyError {}

/// Strictly verify all `TensorIR` invariants on `module`.
///
/// Every IR builder and transformation pass MUST call this function before returning.
pub fn verify(module: &Module) -> Result<(), Vec<VerifyError>> {
    let mut errors = Vec::new();

    for (ty_id, ty) in module.types.iter() {
        if ty.shape.rank() == 0 {
            errors.push(VerifyError::module_err(format!(
                "{ty_id} has empty shape (rank 0 is illegal)"
            )));
        }
        if ty.shape.has_zero_const() {
            errors.push(VerifyError::module_err(format!(
                "{ty_id} ({ty}) contains a zero-sized dimension"
            )));
        }
    }

    let mut fn_names: HashSet<&str> = HashSet::new();
    for (_, func) in module.functions.iter() {
        if !fn_names.insert(func.name.as_str()) {
            errors.push(VerifyError::fn_err(
                func,
                Some(func.span),
                format!("duplicate function name `{}`", func.name),
            ));
        }
        verify_function(module, func, &mut errors);
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn verify_function(module: &Module, func: &Function, errors: &mut Vec<VerifyError>) {
    let mut seen_dim_ids: HashSet<DimVarId> = HashSet::new();
    for dp in &func.dim_params {
        if !seen_dim_ids.insert(dp.id) {
            errors.push(VerifyError::fn_err(
                func,
                Some(dp.span),
                format!("duplicate dimension parameter id {:?}", dp.id),
            ));
        }
    }

    let ret_ty = match module.types.get(func.ret_type) {
        Some(ty) => Some(ty),
        None => {
            errors.push(VerifyError::fn_err(
                func,
                Some(func.span),
                format!(
                    "return type {} does not exist in module type table",
                    func.ret_type
                ),
            ));
            None
        }
    };

    for (vid, vdef) in func.values.iter() {
        if module.types.get(vdef.ty).is_none() {
            errors.push(VerifyError::fn_err(
                func,
                Some(vdef.span),
                format!("value {vid} references unknown type {}", vdef.ty),
            ));
        }
    }

    let mut defined_values: HashSet<ValueId> = HashSet::new();
    for (idx, param) in func.params.iter().enumerate() {
        if module.types.get(param.ty).is_none() {
            errors.push(VerifyError::fn_err(
                func,
                Some(param.span),
                format!(
                    "param `{}` references unknown type {}",
                    param.name, param.ty
                ),
            ));
        }
        match func.values.get(param.value) {
            Some(vdef) => {
                if vdef.origin != ValueOrigin::Param(idx) {
                    errors.push(VerifyError::fn_err(
                        func,
                        Some(param.span),
                        format!(
                            "param `{}` ({}) has mismatched value origin {:?}",
                            param.name, param.value, vdef.origin
                        ),
                    ));
                }
                if vdef.ty != param.ty {
                    errors.push(VerifyError::fn_err(
                        func,
                        Some(param.span),
                        format!(
                            "param `{}` type {} disagrees with value def type {}",
                            param.name, param.ty, vdef.ty
                        ),
                    ));
                }
            }
            None => {
                errors.push(VerifyError::fn_err(
                    func,
                    Some(param.span),
                    format!(
                        "param `{}` references invalid value {}",
                        param.name, param.value
                    ),
                ));
            }
        }
        if !defined_values.insert(param.value) {
            errors.push(VerifyError::fn_err(
                func,
                Some(param.span),
                format!(
                    "duplicate SSA definition for parameter value {}",
                    param.value
                ),
            ));
        }
    }

    if func.blocks.is_empty() {
        errors.push(VerifyError::fn_err(
            func,
            Some(func.span),
            "function has no basic blocks (entry block bb0 is required)",
        ));
        return;
    }

    let mut seen_insts: HashSet<InstId> = HashSet::new();
    for (block_id, block) in func.blocks.iter() {
        for &inst_id in &block.insts {
            if !seen_insts.insert(inst_id) {
                errors.push(VerifyError::fn_err(
                    func,
                    None,
                    format!("{inst_id} appears more than once in function blocks ({block_id})"),
                ));
                continue;
            }
            let Some(inst) = func.insts.get(inst_id) else {
                errors.push(VerifyError::fn_err(
                    func,
                    None,
                    format!("{block_id} references unknown instruction {inst_id}"),
                ));
                continue;
            };

            ops::verify_inst(module, func, inst_id, inst, &defined_values, errors);

            if !defined_values.insert(inst.result) {
                errors.push(VerifyError::fn_err(
                    func,
                    Some(inst.span),
                    format!("duplicate SSA definition of value {}", inst.result),
                ));
            }
        }

        match block.terminator {
            Terminator::Return(ret_val) => {
                if !defined_values.contains(&ret_val) {
                    errors.push(VerifyError::fn_err(
                        func,
                        Some(func.span),
                        format!("{block_id} returns undefined value {ret_val}"),
                    ));
                } else if let (Some(actual_ty), Some(expected_ty)) =
                    (value_type(module, func, ret_val), ret_ty)
                    && actual_ty != expected_ty
                {
                    errors.push(VerifyError::fn_err(
                        func,
                        Some(func.span),
                        format!(
                            "{block_id} returns {ret_val} of type `{actual_ty}`, but function expects `{expected_ty}`"
                        ),
                    ));
                }
            }
        }
    }
}

pub(crate) fn value_type<'m>(
    module: &'m Module,
    func: &Function,
    vid: ValueId,
) -> Option<&'m TensorType> {
    let ty_id: TypeId = func.values.get(vid)?.ty;
    module.types.get(ty_id)
}

pub(crate) fn require_defined_type<'m>(
    module: &'m Module,
    func: &Function,
    vid: ValueId,
    defined: &HashSet<ValueId>,
    span: Span,
    errors: &mut Vec<VerifyError>,
) -> Option<&'m TensorType> {
    if !defined.contains(&vid) {
        errors.push(VerifyError::fn_err(
            func,
            Some(span),
            format!("use of undefined SSA value {vid} (def-before-use violation)"),
        ));
        return None;
    }
    let Some(ty) = value_type(module, func, vid) else {
        errors.push(VerifyError::fn_err(
            func,
            Some(span),
            format!("SSA value {vid} has missing type entry"),
        ));
        return None;
    };
    Some(ty)
}
