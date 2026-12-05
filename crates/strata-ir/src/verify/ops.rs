use std::collections::{BTreeMap, HashSet};

use strata_syntax::Span;
use strata_types::{DType, DimExpr, DimVarId, MemoryTier, Shape, TensorType};

use crate::id::{FuncId, InstId, ValueId};
use crate::ir::{ConstTensorData, Function, Inst, Module, Op, ValueOrigin};
use crate::verify::{VerifyError, require_defined_type};

pub(crate) fn verify_inst(
    module: &Module,
    func: &Function,
    inst_id: InstId,
    inst: &Inst,
    defined: &HashSet<ValueId>,
    errors: &mut Vec<VerifyError>,
) {
    let mut ctx = InstVerifier {
        module,
        func,
        defined,
        errors,
        span: inst.span,
    };
    ctx.check(inst_id, inst);
}

struct InstVerifier<'a> {
    module: &'a Module,
    func: &'a Function,
    defined: &'a HashSet<ValueId>,
    errors: &'a mut Vec<VerifyError>,
    span: Span,
}

impl<'a> InstVerifier<'a> {
    fn err(&mut self, msg: impl Into<String>) {
        self.errors
            .push(VerifyError::fn_err(self.func, Some(self.span), msg));
    }

    fn operand_ty(&mut self, vid: ValueId) -> Option<&'a TensorType> {
        require_defined_type(
            self.module,
            self.func,
            vid,
            self.defined,
            self.span,
            self.errors,
        )
    }

    fn check(&mut self, inst_id: InstId, inst: &Inst) {
        let Some(res_def) = self.func.values.get(inst.result) else {
            self.err(format!("{inst_id} defines invalid value {}", inst.result));
            return;
        };
        if res_def.origin != ValueOrigin::Inst(inst_id) {
            self.err(format!(
                "result {} of {inst_id} has mismatched origin {:?}",
                inst.result, res_def.origin
            ));
        }
        let Some(res_ty) = self.module.types.get(res_def.ty) else {
            return;
        };

        match &inst.op {
            Op::ConstTensor { data } => self.verify_const_tensor(data, res_ty),
            Op::Fill { scalar } => self.verify_fill(*scalar, res_ty),
            Op::MoveTier { src, from, to } => self.verify_move_tier(*src, *from, *to, res_ty),
            Op::MatMul { lhs, rhs } => self.verify_matmul(*lhs, *rhs, res_ty),
            Op::Binary { kind, lhs, rhs } => {
                self.verify_binary(kind.mnemonic(), *lhs, *rhs, res_ty);
            }
            Op::Unary { kind, input } => self.verify_unary(kind.mnemonic(), *input, res_ty),
            Op::Transpose { input } => self.verify_transpose(*input, res_ty),
            Op::Cast { input, target } => self.verify_cast(*input, *target, res_ty),
            Op::UnpackT158 { input, target } => self.verify_unpack(*input, *target, res_ty),
            Op::PackT158 { input } => self.verify_pack(*input, res_ty),
            Op::Call {
                callee,
                dim_args,
                args,
            } => self.verify_call(*callee, dim_args, args, res_ty),
        }
    }

    fn verify_fill(&mut self, scalar: f64, res_ty: &TensorType) {
        if !scalar.is_finite() {
            self.err("fill scalar must be finite");
        }
        if res_ty.dtype == DType::T1_58 && scalar != -1.0 && scalar != 0.0 && scalar != 1.0 {
            self.err(format!(
                "t1.58 fill scalar must be -1, 0, or 1, found {scalar}"
            ));
        }
    }

    fn verify_move_tier(
        &mut self,
        src: ValueId,
        from: MemoryTier,
        to: MemoryTier,
        res_ty: &TensorType,
    ) {
        let Some(src_ty) = self.operand_ty(src) else {
            return;
        };
        if !from.can_transfer_to(to) {
            self.err(format!(
                "illegal non-adjacent tier transfer `{from} -> {to}`"
            ));
        }
        if src_ty.tier != from {
            self.err(format!(
                "move_tier expected source tier `{from}`, found `{}`",
                src_ty.tier
            ));
        }
        if res_ty.tier != to {
            self.err(format!(
                "move_tier expected result tier `{to}`, found `{}`",
                res_ty.tier
            ));
        }
        if src_ty.dtype != res_ty.dtype || src_ty.shape != res_ty.shape {
            self.err(format!(
                "move_tier cannot change dtype or shape (`{src_ty}` -> `{res_ty}`)"
            ));
        }
    }

    fn verify_matmul(&mut self, lhs: ValueId, rhs: ValueId, res_ty: &TensorType) {
        let lhs_ty = self.operand_ty(lhs);
        let rhs_ty = self.operand_ty(rhs);
        let (Some(lhs_ty), Some(rhs_ty)) = (lhs_ty, rhs_ty) else {
            return;
        };
        for (role, ty) in [("lhs", lhs_ty), ("rhs", rhs_ty), ("result", res_ty)] {
            if ty.tier != MemoryTier::Reg {
                self.err(format!("matmul {role} must be in REG, found `{}`", ty.tier));
            }
            if !ty.dtype.is_compute_capable() {
                self.err(format!(
                    "matmul {role} dtype `{}` is not compute-capable",
                    ty.dtype
                ));
            }
        }
        if lhs_ty.dtype != rhs_ty.dtype || lhs_ty.dtype != res_ty.dtype {
            self.err(format!(
                "matmul dtype mismatch: lhs `{}`, rhs `{}`, result `{}`",
                lhs_ty.dtype, rhs_ty.dtype, res_ty.dtype
            ));
        }
        if lhs_ty.shape.rank() != 2 || rhs_ty.shape.rank() != 2 || res_ty.shape.rank() != 2 {
            self.err(format!(
                "matmul requires rank-2 tensors, found lhs `{}`, rhs `{}`, result `{}`",
                lhs_ty.shape, rhs_ty.shape, res_ty.shape
            ));
            return;
        }
        let expected = Shape::new(vec![
            lhs_ty.shape.dims()[0].clone(),
            rhs_ty.shape.dims()[1].clone(),
        ]);
        if lhs_ty.shape.dims()[1] != rhs_ty.shape.dims()[0] || res_ty.shape != expected {
            self.err(format!(
                "matmul shape invariant violated: `{}` x `{}` -> `{}`",
                lhs_ty.shape, rhs_ty.shape, res_ty.shape
            ));
        }
    }

    fn verify_binary(&mut self, name: &str, lhs: ValueId, rhs: ValueId, res_ty: &TensorType) {
        let lhs_ty = self.operand_ty(lhs);
        let rhs_ty = self.operand_ty(rhs);
        let (Some(lhs_ty), Some(rhs_ty)) = (lhs_ty, rhs_ty) else {
            return;
        };
        for (role, ty) in [("lhs", lhs_ty), ("rhs", rhs_ty), ("result", res_ty)] {
            if ty.tier != MemoryTier::Reg {
                self.err(format!("{name} {role} must be in REG, found `{}`", ty.tier));
            }
            if !ty.dtype.is_compute_capable() {
                self.err(format!(
                    "{name} {role} dtype `{}` is not compute-capable",
                    ty.dtype
                ));
            }
        }
        if lhs_ty != rhs_ty || lhs_ty != res_ty {
            self.err(format!(
                "{name} type mismatch: lhs `{lhs_ty}`, rhs `{rhs_ty}`, result `{res_ty}`"
            ));
        }
    }

    fn verify_unary(&mut self, name: &str, input: ValueId, res_ty: &TensorType) {
        let Some(in_ty) = self.operand_ty(input) else {
            return;
        };
        if in_ty.tier != MemoryTier::Reg || res_ty.tier != MemoryTier::Reg {
            self.err(format!("{name} requires REG operands and result"));
        }
        if !in_ty.dtype.is_compute_capable() {
            self.err(format!(
                "{name} dtype `{}` is not compute-capable",
                in_ty.dtype
            ));
        }
        if in_ty != res_ty {
            self.err(format!(
                "{name} type mismatch: input `{in_ty}`, result `{res_ty}`"
            ));
        }
    }

    fn verify_transpose(&mut self, input: ValueId, res_ty: &TensorType) {
        let Some(in_ty) = self.operand_ty(input) else {
            return;
        };
        if in_ty.tier != MemoryTier::Reg || res_ty.tier != MemoryTier::Reg {
            self.err("transpose requires REG operand and result");
        }
        if in_ty.dtype != res_ty.dtype {
            self.err(format!(
                "transpose cannot change dtype (`{}` -> `{}`)",
                in_ty.dtype, res_ty.dtype
            ));
        }
        if in_ty.shape.rank() != 2 || res_ty.shape.rank() != 2 {
            self.err(format!(
                "transpose requires rank-2 shapes, found `{}` -> `{}`",
                in_ty.shape, res_ty.shape
            ));
            return;
        }
        let expected = Shape::new(vec![
            in_ty.shape.dims()[1].clone(),
            in_ty.shape.dims()[0].clone(),
        ]);
        if res_ty.shape != expected {
            self.err(format!(
                "transpose expected shape `{expected}`, found `{}`",
                res_ty.shape
            ));
        }
    }

    fn verify_cast(&mut self, input: ValueId, target: DType, res_ty: &TensorType) {
        let Some(in_ty) = self.operand_ty(input) else {
            return;
        };
        if in_ty.tier != MemoryTier::Reg || res_ty.tier != MemoryTier::Reg {
            self.err("cast requires REG operand and result");
        }
        if !in_ty.dtype.is_compute_capable() || !target.is_compute_capable() {
            self.err(format!(
                "cast requires compute dtypes, found `{}` -> `{target}`",
                in_ty.dtype
            ));
        }
        if res_ty.dtype != target || res_ty.shape != in_ty.shape {
            self.err(format!(
                "cast result `{res_ty}` disagrees with target `{target}` and shape `{}`",
                in_ty.shape
            ));
        }
    }

    fn verify_unpack(&mut self, input: ValueId, target: DType, res_ty: &TensorType) {
        let Some(in_ty) = self.operand_ty(input) else {
            return;
        };
        if in_ty.tier != MemoryTier::Reg || res_ty.tier != MemoryTier::Reg {
            self.err("unpack_t158 requires REG operand and result");
        }
        if in_ty.dtype != DType::T1_58 || !target.is_compute_capable() {
            self.err(format!(
                "unpack_t158 requires t1.58 -> f32|bf16, found `{}` -> `{target}`",
                in_ty.dtype
            ));
        }
        if res_ty.dtype != target || res_ty.shape != in_ty.shape {
            self.err(format!(
                "unpack_t158 result `{res_ty}` disagrees with target `{target}` and shape `{}`",
                in_ty.shape
            ));
        }
    }

    fn verify_pack(&mut self, input: ValueId, res_ty: &TensorType) {
        let Some(in_ty) = self.operand_ty(input) else {
            return;
        };
        if in_ty.tier != MemoryTier::Reg || res_ty.tier != MemoryTier::Reg {
            self.err("pack_t158 requires REG operand and result");
        }
        if !in_ty.dtype.is_compute_capable() || res_ty.dtype != DType::T1_58 {
            self.err(format!(
                "pack_t158 requires f32|bf16 -> t1.58, found `{}` -> `{}`",
                in_ty.dtype, res_ty.dtype
            ));
        }
        if res_ty.shape != in_ty.shape {
            self.err(format!(
                "pack_t158 cannot change shape (`{}` -> `{}`)",
                in_ty.shape, res_ty.shape
            ));
        }
    }

    fn verify_call(
        &mut self,
        callee: FuncId,
        dim_args: &[DimExpr],
        args: &[ValueId],
        res_ty: &TensorType,
    ) {
        let Some(callee_fn) = self.module.functions.get(callee) else {
            self.err(format!("call targets unknown function {callee}"));
            return;
        };
        if dim_args.len() != callee_fn.dim_params.len() {
            self.err(format!(
                "call to `@{}` passed {} dim arg(s), expected {}",
                callee_fn.name,
                dim_args.len(),
                callee_fn.dim_params.len()
            ));
            return;
        }
        if args.len() != callee_fn.params.len() {
            self.err(format!(
                "call to `@{}` passed {} value arg(s), expected {}",
                callee_fn.name,
                args.len(),
                callee_fn.params.len()
            ));
            return;
        }
        let mut env: BTreeMap<DimVarId, DimExpr> = BTreeMap::new();
        for (dp, da) in callee_fn.dim_params.iter().zip(dim_args) {
            env.insert(dp.id, da.clone());
        }
        for (idx, (param, &arg_val)) in callee_fn.params.iter().zip(args).enumerate() {
            let Some(arg_ty) = self.operand_ty(arg_val) else {
                continue;
            };
            let Some(param_ty) = self.module.types.get(param.ty) else {
                continue;
            };
            match param_ty.substitute(&env) {
                Some(expected) if &expected == arg_ty => {}
                Some(expected) => self.err(format!(
                    "call to `@{}` arg {idx} has type `{arg_ty}`, expected `{expected}`",
                    callee_fn.name
                )),
                None => self.err(format!(
                    "call to `@{}` arg {idx} failed dimension substitution",
                    callee_fn.name
                )),
            }
        }
        if let Some(callee_ret) = self.module.types.get(callee_fn.ret_type) {
            match callee_ret.substitute(&env) {
                Some(expected) if &expected == res_ty => {}
                Some(expected) => self.err(format!(
                    "call to `@{}` result has type `{res_ty}`, expected `{expected}`",
                    callee_fn.name
                )),
                None => self.err(format!(
                    "call to `@{}` failed return dimension substitution",
                    callee_fn.name
                )),
            }
        }
    }

    fn verify_const_tensor(&mut self, data: &ConstTensorData, res_ty: &TensorType) {
        if data.dtype() != res_ty.dtype {
            self.err(format!(
                "const_tensor data dtype `{}` disagrees with result dtype `{}`",
                data.dtype(),
                res_ty.dtype
            ));
        }
        let Some(expected_len) = res_ty.shape.concrete_num_elements() else {
            self.err(format!(
                "const_tensor requires concrete shape, found `{}`",
                res_ty.shape
            ));
            return;
        };
        if data.len() as u64 != expected_len {
            self.err(format!(
                "const_tensor element count {} does not match shape `{}` ({expected_len})",
                data.len(),
                res_ty.shape
            ));
        }
        match data {
            ConstTensorData::F32(vals) => {
                if vals.iter().any(|v| !v.is_finite()) {
                    self.err("const_tensor f32 data contains non-finite value");
                }
            }
            ConstTensorData::Bf16(vals) => {
                if vals.iter().any(|v| !v.is_finite()) {
                    self.err("const_tensor bf16 data contains non-finite value");
                }
            }
            ConstTensorData::T1_58(packed) => {
                if let Err(err) = packed.verify() {
                    self.err(err.to_string());
                }
            }
        }
    }
}
