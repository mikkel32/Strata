mod ops;

use std::collections::HashSet;
use std::fmt;

use strata_syntax::Span;
use strata_types::{DimVarId, TensorType, ValueType};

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
        verify_value_type(ty_id, ty, &mut errors);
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

fn verify_value_type(ty_id: TypeId, ty: &ValueType, errors: &mut Vec<VerifyError>) {
    match ty {
        ValueType::Tensor(t) => verify_tensor_type(ty_id, t, errors),
        ValueType::Jagged(j) => {
            if j.num_experts.as_const() == Some(0) || j.top_k.as_const() == Some(0) {
                errors.push(VerifyError::module_err(format!(
                    "{ty_id} ({j}) must have positive num_experts and top_k"
                )));
            }
            if let Some(h) = &j.hidden_dim
                && h.as_const() == Some(0)
            {
                errors.push(VerifyError::module_err(format!(
                    "{ty_id} ({j}) cannot have zero hidden_dim"
                )));
            }
        }
        ValueType::Tuple(elems) => {
            if elems.len() < 2 {
                errors.push(VerifyError::module_err(format!(
                    "{ty_id} tuple must have >= 2 elements, found {}",
                    elems.len()
                )));
            }
            for elem in elems {
                verify_tensor_type(ty_id, elem, errors);
            }
        }
    }
}

fn verify_tensor_type(ty_id: TypeId, ty: &TensorType, errors: &mut Vec<VerifyError>) {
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
        match module.types.get(param.ty) {
            Some(ValueType::Tensor(_)) => {}
            Some(ValueType::Jagged(_) | ValueType::Tuple(_)) => {
                errors.push(VerifyError::fn_err(
                    func,
                    Some(param.span),
                    format!(
                        "param `{}` must be a single Tensor, not a jagged/tuple value",
                        param.name
                    ),
                ));
            }
            None => {
                errors.push(VerifyError::fn_err(
                    func,
                    Some(param.span),
                    format!(
                        "param `{}` references unknown type {}",
                        param.name, param.ty
                    ),
                ));
            }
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
    let loop_vars: HashSet<String> = HashSet::new();

    for (block_id, block) in func.blocks.iter() {
        verify_inst_list(
            module,
            func,
            &block.insts,
            &mut defined_values,
            &mut seen_insts,
            &loop_vars,
            errors,
        );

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
                    && !value_types_compatible(expected_ty, actual_ty)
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

pub(crate) fn verify_inst_list(
    module: &Module,
    func: &Function,
    inst_ids: &[InstId],
    defined_values: &mut HashSet<ValueId>,
    seen_insts: &mut HashSet<InstId>,
    loop_vars: &HashSet<String>,
    errors: &mut Vec<VerifyError>,
) {
    for &inst_id in inst_ids {
        if !seen_insts.insert(inst_id) {
            errors.push(VerifyError::fn_err(
                func,
                None,
                format!("{inst_id} appears more than once in function regions"),
            ));
            continue;
        }
        let Some(inst) = func.insts.get(inst_id) else {
            errors.push(VerifyError::fn_err(
                func,
                None,
                format!("references unknown instruction {inst_id}"),
            ));
            continue;
        };

        ops::verify_inst(
            module,
            func,
            inst_id,
            inst,
            defined_values,
            seen_insts,
            loop_vars,
            errors,
        );

        if !defined_values.insert(inst.result) {
            errors.push(VerifyError::fn_err(
                func,
                Some(inst.span),
                format!("duplicate SSA definition of value {}", inst.result),
            ));
        }
    }
}

pub(crate) fn value_type<'m>(
    module: &'m Module,
    func: &Function,
    vid: ValueId,
) -> Option<&'m ValueType> {
    let ty_id: TypeId = func.values.get(vid)?.ty;
    module.types.get(ty_id)
}

pub(crate) fn require_defined_value_type<'m>(
    module: &'m Module,
    func: &Function,
    vid: ValueId,
    defined: &HashSet<ValueId>,
    span: Span,
    errors: &mut Vec<VerifyError>,
) -> Option<&'m ValueType> {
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

pub(crate) fn require_defined_tensor<'m>(
    module: &'m Module,
    func: &Function,
    vid: ValueId,
    defined: &HashSet<ValueId>,
    span: Span,
    errors: &mut Vec<VerifyError>,
) -> Option<&'m TensorType> {
    let vty = require_defined_value_type(module, func, vid, defined, span, errors)?;
    match vty {
        ValueType::Tensor(t) => Some(t),
        ValueType::Jagged(_) | ValueType::Tuple(_) => {
            errors.push(VerifyError::fn_err(
                func,
                Some(span),
                format!("expected single Tensor operand for {vid}, found `{vty}`"),
            ));
            None
        }
    }
}

pub(crate) fn value_types_compatible(expected: &ValueType, actual: &ValueType) -> bool {
    match (expected, actual) {
        (ValueType::Jagged(e), ValueType::Jagged(a)) => a.matches_annotation(e),
        _ => expected == actual,
    }
}
