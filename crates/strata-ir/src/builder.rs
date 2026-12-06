use std::collections::HashMap;
use std::fmt;

use strata_syntax::Span;
use strata_types::{DimExpr, DimParam, TensorType, ValueType};

use crate::id::{Arena, ArenaId, ArenaOverflowError, BlockId, FuncId, InstId, TypeId, ValueId};
use crate::ir::{
    BasicBlock, FuncParam, Function, Inst, LoopBody, Module, Op, Terminator, ValueDef, ValueOrigin,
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
    types: Arena<TypeId, ValueType>,
    type_intern: HashMap<ValueType, TypeId>,
    functions: Arena<FuncId, Function>,
}

impl ModuleBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Initialize a builder seeded with an existing module's types and functions.
    pub fn from_module(module: &Module) -> Result<Self, IrBuildError> {
        let mut builder = Self::new();
        for (_, ty) in module.types.iter() {
            builder.intern_value_type(ty.clone())?;
        }
        for (_, func) in module.functions.iter() {
            builder.add_function(func.clone())?;
        }
        Ok(builder)
    }

    pub fn intern_type(&mut self, ty: TensorType) -> Result<TypeId, IrBuildError> {
        self.intern_value_type(ValueType::Tensor(ty))
    }

    pub fn intern_value_type(&mut self, ty: ValueType) -> Result<TypeId, IrBuildError> {
        if let Some(&existing) = self.type_intern.get(&ty) {
            return Ok(existing);
        }
        let id = self.types.push(ty.clone())?;
        self.type_intern.insert(ty, id);
        Ok(id)
    }

    #[must_use]
    pub fn value_type_of(&self, id: TypeId) -> Option<&ValueType> {
        self.types.get(id)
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopBounds {
    pub start: DimExpr,
    pub end: DimExpr,
    pub step: DimExpr,
}

#[derive(Debug)]
struct ActiveLoop {
    iv: String,
    iter_params: Vec<ValueId>,
    insts: Vec<InstId>,
}

/// Structured SSA function builder supporting nested `ForLoop` regions.
#[derive(Debug)]
pub struct FunctionBuilder {
    name: String,
    is_step_megakernel: bool,
    vram_cap_bytes: Option<u64>,
    span: Span,
    dim_params: Vec<DimParam>,
    params: Vec<FuncParam>,
    ret_type: TypeId,
    values: Arena<ValueId, ValueDef>,
    insts: Arena<InstId, Inst>,
    entry_insts: Vec<InstId>,
    loop_stack: Vec<ActiveLoop>,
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
            is_step_megakernel: false,
            vram_cap_bytes: None,
            span,
            dim_params,
            params: Vec::new(),
            ret_type,
            values: Arena::new(),
            insts: Arena::new(),
            entry_insts: Vec::new(),
            loop_stack: Vec::new(),
        }
    }

    pub fn set_step_megakernel(&mut self, enabled: bool, vram_cap_bytes: Option<u64>) {
        self.is_step_megakernel = enabled;
        self.vram_cap_bytes = vram_cap_bytes;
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
        let next_inst_id = InstId::from_index(self.insts.len()).ok_or(ArenaOverflowError)?;
        let result = self.values.push(ValueDef {
            ty,
            origin: ValueOrigin::Inst(next_inst_id),
            span,
        })?;
        let inst_id = self.insts.push(Inst { result, op, span })?;
        if let Some(active) = self.loop_stack.last_mut() {
            active.insts.push(inst_id);
        } else {
            self.entry_insts.push(inst_id);
        }
        Ok(result)
    }

    /// Open a nested `ForLoop` region, returning the fresh loop-carried parameter `ValueId`s.
    pub fn begin_loop(
        &mut self,
        iv: impl Into<String>,
        init_tys: &[TypeId],
        span: Span,
    ) -> Result<Vec<ValueId>, IrBuildError> {
        let mut iter_params = Vec::with_capacity(init_tys.len());
        for (idx, &ty) in init_tys.iter().enumerate() {
            let vid = self.values.push(ValueDef {
                ty,
                origin: ValueOrigin::LoopParam(idx),
                span,
            })?;
            iter_params.push(vid);
        }
        self.loop_stack.push(ActiveLoop {
            iv: iv.into(),
            iter_params: iter_params.clone(),
            insts: Vec::new(),
        });
        Ok(iter_params)
    }

    /// Close the innermost `ForLoop` region and emit the `Op::ForLoop` instruction.
    pub fn end_loop(
        &mut self,
        bounds: LoopBounds,
        init_args: Vec<ValueId>,
        yield_values: Vec<ValueId>,
        result_ty: TypeId,
        span: Span,
    ) -> Result<ValueId, IrBuildError> {
        let active = self.loop_stack.pop().ok_or_else(|| {
            IrBuildError::Internal("end_loop called with no active loop region".to_owned())
        })?;
        let body = LoopBody {
            iv: active.iv,
            iter_params: active.iter_params,
            insts: active.insts,
            yield_values,
        };
        self.emit(
            Op::ForLoop {
                start: bounds.start,
                end: bounds.end,
                step: bounds.step,
                init_args,
                body,
            },
            result_ty,
            span,
        )
    }

    #[must_use]
    pub fn value_type_id(&self, vid: ValueId) -> Option<TypeId> {
        self.values.get(vid).map(|v| v.ty)
    }

    #[must_use]
    pub fn emitted_entry_inst_count(&self) -> usize {
        self.entry_insts.len()
    }

    pub fn finish(self, return_value: ValueId) -> Result<Function, IrBuildError> {
        if !self.loop_stack.is_empty() {
            return Err(IrBuildError::Internal(
                "function finished with unclosed loop region".to_owned(),
            ));
        }
        let mut blocks: Arena<BlockId, BasicBlock> = Arena::new();
        blocks.push(BasicBlock {
            insts: self.entry_insts,
            terminator: Terminator::Return(return_value),
        })?;
        Ok(Function {
            name: self.name,
            is_step_megakernel: self.is_step_megakernel,
            vram_cap_bytes: self.vram_cap_bytes,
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
