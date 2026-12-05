use std::collections::HashMap;
use std::fmt;

use strata_syntax::Span;
use strata_types::{DimParam, TensorType};

use crate::id::{Arena, ArenaOverflowError, BlockId, FuncId, InstId, TypeId, ValueId};
use crate::ir::{
    BasicBlock, FuncParam, Function, Inst, Module, Op, Terminator, ValueDef, ValueOrigin,
};
use crate::verify::{VerifyError, verify};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrBuildError {
    ArenaOverflow(ArenaOverflowError),
    VerificationFailed(Vec<VerifyError>),
    Internal(String),
}

impl From<ArenaOverflowError> for IrBuildError {
    fn from(err: ArenaOverflowError) -> Self {
        Self::ArenaOverflow(err)
    }
}

impl fmt::Display for IrBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ArenaOverflow(err) => write!(f, "{err}"),
            Self::VerificationFailed(errs) => {
                writeln!(f, "TensorIR verification failed ({} error(s)):", errs.len())?;
                for e in errs {
                    writeln!(f, "  - {e}")?;
                }
                Ok(())
            }
            Self::Internal(msg) => write!(f, "internal IR builder error: {msg}"),
        }
    }
}

impl std::error::Error for IrBuildError {}

/// Verified `TensorIR` module builder with structural type interning.
#[derive(Debug, Default)]
pub struct ModuleBuilder {
    types: Arena<TypeId, TensorType>,
    type_intern: HashMap<TensorType, TypeId>,
    functions: Arena<FuncId, Function>,
}

impl ModuleBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn intern_type(&mut self, ty: TensorType) -> Result<TypeId, IrBuildError> {
        if let Some(&existing) = self.type_intern.get(&ty) {
            return Ok(existing);
        }
        let id = self.types.push(ty.clone())?;
        self.type_intern.insert(ty, id);
        Ok(id)
    }

    pub fn add_function(&mut self, func: Function) -> Result<FuncId, IrBuildError> {
        Ok(self.functions.push(func)?)
    }

    /// Finalize the module and run mandatory `strata_ir::verify(&module)` before returning.
    pub fn finish(self) -> Result<Module, IrBuildError> {
        let module = Module {
            types: self.types,
            functions: self.functions,
        };
        verify(&module).map_err(IrBuildError::VerificationFailed)?;
        Ok(module)
    }
}

/// Single-block SSA function builder for Phase 0 `TensorIR`.
#[derive(Debug)]
pub struct FunctionBuilder {
    name: String,
    span: Span,
    dim_params: Vec<DimParam>,
    params: Vec<FuncParam>,
    ret_type: TypeId,
    values: Arena<ValueId, ValueDef>,
    insts: Arena<InstId, Inst>,
    entry_insts: Vec<InstId>,
}

impl FunctionBuilder {
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        dim_params: Vec<DimParam>,
        ret_type: TypeId,
        span: Span,
    ) -> Self {
        Self {
            name: name.into(),
            span,
            dim_params,
            params: Vec::new(),
            ret_type,
            values: Arena::new(),
            insts: Arena::new(),
            entry_insts: Vec::new(),
        }
    }

    pub fn add_param(
        &mut self,
        name: impl Into<String>,
        ty: TypeId,
        span: Span,
    ) -> Result<ValueId, IrBuildError> {
        let param_idx = self.params.len();
        let value = self.values.push(ValueDef {
            ty,
            origin: ValueOrigin::Param(param_idx),
            span,
        })?;
        self.params.push(FuncParam {
            value,
            name: name.into(),
            ty,
            span,
        });
        Ok(value)
    }

    pub fn emit(&mut self, op: Op, ty: TypeId, span: Span) -> Result<ValueId, IrBuildError> {
        let next_inst_id =
            crate::id::ArenaId::from_index(self.insts.len()).ok_or(ArenaOverflowError)?;
        let result = self.values.push(ValueDef {
            ty,
            origin: ValueOrigin::Inst(next_inst_id),
            span,
        })?;
        let inst_id = self.insts.push(Inst { result, op, span })?;
        self.entry_insts.push(inst_id);
        Ok(result)
    }

    pub fn finish(self, return_value: ValueId) -> Result<Function, IrBuildError> {
        let mut blocks: Arena<BlockId, BasicBlock> = Arena::new();
        blocks.push(BasicBlock {
            insts: self.entry_insts,
            terminator: Terminator::Return(return_value),
        })?;
        Ok(Function {
            name: self.name,
            span: self.span,
            dim_params: self.dim_params,
            params: self.params,
            ret_type: self.ret_type,
            values: self.values,
            insts: self.insts,
            blocks,
        })
    }
}
