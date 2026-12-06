use std::collections::{BTreeMap, HashSet};

use strata_syntax::Span;
use strata_types::{
    DType, DimExpr, DimVarId, JaggedType, MemoryTier, ReduceKind, Shape, SliceStart, TensorType,
    ValueType,
};

use crate::id::{FuncId, InstId, ValueId};
use crate::ir::{ConstTensorData, Function, Inst, LoopBody, Module, Op, ValueOrigin};
use crate::verify::{
    VerifyError, require_defined_tensor, require_defined_value_type, verify_inst_list,
};

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_inst(
    module: &Module,
    func: &Function,
    inst_id: InstId,
    inst: &Inst,
    defined: &HashSet<ValueId>,
    seen_insts: &mut HashSet<InstId>,
    loop_vars: &HashSet<String>,
    errors: &mut Vec<VerifyError>,
) {
    let mut ctx = InstVerifier {
        module,
        func,
        defined,
        seen_insts,
        loop_vars,
        errors,
        span: inst.span,
    };
    ctx.check(inst_id, inst);
}

struct InstVerifier<'a> {
    module: &'a Module,
    func: &'a Function,
    defined: &'a HashSet<ValueId>,
    seen_insts: &'a mut HashSet<InstId>,
    loop_vars: &'a HashSet<String>,
    errors: &'a mut Vec<VerifyError>,
    span: Span,
}

impl<'a> InstVerifier<'a> {
    fn err(&mut self, msg: impl Into<String>) {
        self.errors
            .push(VerifyError::fn_err(self.func, Some(self.span), msg));
    }

    fn tensor_operand(&mut self, vid: ValueId) -> Option<&'a TensorType> {
        require_defined_tensor(
            self.module,
            self.func,
            vid,
            self.defined,
            self.span,
            self.errors,
        )
    }

    fn value_operand(&mut self, vid: ValueId) -> Option<&'a ValueType> {
        require_defined_value_type(
            self.module,
            self.func,
            vid,
            self.defined,
            self.span,
            self.errors,
        )
    }

    fn expect_tensor_result<'b>(
        &mut self,
        res: &'b ValueType,
        op_name: &str,
    ) -> Option<&'b TensorType> {
        match res {
            ValueType::Tensor(t) => Some(t),
            ValueType::Jagged(_) | ValueType::Tuple(_) => {
                self.err(format!(
                    "{op_name} must produce a single Tensor, found `{res}`"
                ));
                None
            }
        }
    }

    fn jagged_operand(&mut self, vid: ValueId, op_name: &str) -> Option<&'a JaggedType> {
        let vty = self.value_operand(vid)?;
        match vty {
            ValueType::Jagged(j) => Some(j),
            ValueType::Tensor(_) | ValueType::Tuple(_) => {
                self.err(format!(
                    "{op_name} expected Jagged operand for {vid}, found `{vty}`"
                ));
                None
            }
        }
    }

    fn expect_jagged_result<'b>(
        &mut self,
        res: &'b ValueType,
        op_name: &str,
    ) -> Option<&'b JaggedType> {
        match res {
            ValueType::Jagged(j) => Some(j),
            ValueType::Tensor(_) | ValueType::Tuple(_) => {
                self.err(format!(
                    "{op_name} must produce a Jagged value, found `{res}`"
                ));
                None
            }
        }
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
        let Some(res_vty) = self.module.types.get(res_def.ty) else {
            return;
        };

        match &inst.op {
            Op::ConstTensor { data } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "const_tensor") {
                    self.verify_const_tensor(data, res_ty);
                }
            }
            Op::Fill { scalar } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "fill") {
                    self.verify_fill(*scalar, res_ty);
                }
            }
            Op::MoveTier { src, from, to } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "move_tier") {
                    self.verify_move_tier(*src, *from, *to, res_ty);
                }
            }
            Op::MatMul { lhs, rhs } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "matmul") {
                    self.verify_matmul(*lhs, *rhs, res_ty);
                }
            }
            Op::Binary { kind, lhs, rhs } => match res_vty {
                ValueType::Tensor(res_ty) => {
                    self.verify_binary(kind.mnemonic(), *lhs, *rhs, res_ty)
                }
                ValueType::Jagged(res_j) => {
                    self.verify_jagged_binary(kind.mnemonic(), *lhs, *rhs, res_j);
                }
                ValueType::Tuple(_) => {
                    self.err(format!(
                        "{} cannot produce tuple `{res_vty}`",
                        kind.mnemonic()
                    ));
                }
            },
            Op::Unary { kind, input } => match res_vty {
                ValueType::Tensor(res_ty) => self.verify_unary(kind.mnemonic(), *input, res_ty),
                ValueType::Jagged(res_j) => {
                    self.verify_jagged_unary(kind.mnemonic(), *input, res_j)
                }
                ValueType::Tuple(_) => {
                    self.err(format!(
                        "{} cannot produce tuple `{res_vty}`",
                        kind.mnemonic()
                    ));
                }
            },
            Op::Reduce { kind, input, axis } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, kind.mnemonic()) {
                    self.verify_reduce(*kind, *input, *axis, res_ty);
                }
            }
            Op::Broadcast { input, target } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "broadcast") {
                    self.verify_broadcast(*input, target, res_ty);
                }
            }
            Op::Reshape { input, target } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "reshape") {
                    self.verify_reshape(*input, target, res_ty);
                }
            }
            Op::Transpose { input, dim0, dim1 } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "transpose") {
                    self.verify_transpose(*input, *dim0, *dim1, res_ty);
                }
            }
            Op::Slice {
                input,
                axis,
                start,
                len,
            } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "slice") {
                    self.verify_slice(*input, *axis, start, len, res_ty);
                }
            }
            Op::Concat { lhs, rhs, axis } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "concat") {
                    self.verify_concat(*lhs, *rhs, *axis, res_ty);
                }
            }
            Op::Gather { src, indices, axis } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "gather") {
                    self.verify_gather(*src, *indices, *axis, res_ty);
                }
            }
            Op::ScatterAdd {
                dst,
                indices,
                src,
                axis,
            } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "scatter_add") {
                    self.verify_scatter_add(*dst, *indices, *src, *axis, res_ty);
                }
            }
            Op::Cast { input, target } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "cast") {
                    self.verify_cast(*input, *target, res_ty);
                }
            }
            Op::UnpackT158 { input, target } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "unpack_t158") {
                    self.verify_unpack(*input, *target, res_ty);
                }
            }
            Op::PackT158 { input } | Op::PackT158Layout { input, .. } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "pack_t158") {
                    self.verify_pack(*input, res_ty);
                }
            }
            Op::UnpackSubByte { input, target } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "unpack_subbyte") {
                    self.verify_unpack_subbyte(*input, *target, res_ty);
                }
            }
            Op::PackSubByte { input, target } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "pack_subbyte") {
                    self.verify_pack_subbyte(*input, *target, res_ty);
                }
            }
            Op::RouteTopK { logits, top_k } => {
                if let Some(res_j) = self.expect_jagged_result(res_vty, "route_topk") {
                    self.verify_route_topk(*logits, *top_k, res_j);
                }
            }
            Op::JaggedGather { src, route, .. } => {
                if let Some(res_j) = self.expect_jagged_result(res_vty, "jagged_gather") {
                    self.verify_jagged_gather(*src, *route, res_j);
                }
            }
            Op::GroupedMatMul { lhs, rhs } => {
                if let Some(res_j) = self.expect_jagged_result(res_vty, "grouped_matmul") {
                    self.verify_grouped_matmul(*lhs, *rhs, res_j);
                }
            }
            Op::GroupedMatMulGradW { lhs, grad_out } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "grouped_matmul_grad_w") {
                    self.verify_grouped_matmul_grad_w(*lhs, *grad_out, res_ty);
                }
            }
            Op::JaggedScatterAdd { src, route, .. } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "jagged_scatter_add") {
                    self.verify_jagged_scatter_add(*src, *route, res_ty);
                }
            }
            Op::RouteTopKGrad {
                routed_out,
                grad_y,
                route,
            } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "route_topk_grad") {
                    self.verify_route_topk_grad(*routed_out, *grad_y, *route, res_ty);
                }
            }
            Op::JaggedFill { like, scalar } => {
                if let Some(res_j) = self.expect_jagged_result(res_vty, "jagged_fill") {
                    self.verify_jagged_fill(*like, *scalar, res_j);
                }
            }
            Op::Collective {
                kind,
                input,
                axis,
                world_size,
            } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, kind.mnemonic()) {
                    self.verify_collective(*kind, *input, *axis, *world_size, res_ty);
                }
            }
            Op::Fwht { input, block_size } => {
                if let Some(res_ty) = self.expect_tensor_result(res_vty, "fwht") {
                    if !matches!(block_size, 32 | 64 | 128) {
                        self.err(format!(
                            "fwht block_size must be 32, 64, or 128, found {block_size}"
                        ));
                    }
                    if let Some(in_ty) = self.tensor_operand(*input) {
                        if in_ty.tier != MemoryTier::Reg {
                            self.err(format!("fwht requires REG input, found {}", in_ty.tier));
                        }
                        if !in_ty.dtype.is_compute_capable() {
                            self.err(format!(
                                "fwht requires compute dtype (f32/bf16), found {}",
                                in_ty.dtype
                            ));
                        }
                        if in_ty != res_ty {
                            self.err(format!(
                                "fwht output type `{res_ty}` must match input type `{in_ty}`"
                            ));
                        }
                        match in_ty.shape.dims().last() {
                            None => self.err("fwht requires tensor rank >= 1"),
                            Some(last) => {
                                if strata_types::DimExpr::checked_div(
                                    last.clone(),
                                    strata_types::DimExpr::constant(u64::from(*block_size)),
                                )
                                .is_none()
                                {
                                    self.err(format!(
                                        "fwht inner dimension `{last}` is not divisible by block_size {block_size}"
                                    ));
                                }
                            }
                        }
                    }
                }
            }
            Op::MakeTuple { elements } => self.verify_make_tuple(elements, res_vty),
            Op::TupleGet { tuple, index } => self.verify_tuple_get(*tuple, *index, res_vty),
            Op::ForLoop {
                start,
                end,
                step,
                init_args,
                body,
            } => self.verify_for_loop(start, end, step, init_args, body, res_vty),
            Op::Call {
                callee,
                dim_args,
                args,
            } => self.verify_call(*callee, dim_args, args, res_vty),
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
        let Some(src_ty) = self.tensor_operand(src) else {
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
        let lhs_ty = self.tensor_operand(lhs);
        let rhs_ty = self.tensor_operand(rhs);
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
        let rank = lhs_ty.shape.rank();
        if rank < 2 || rhs_ty.shape.rank() != rank || res_ty.shape.rank() != rank {
            self.err(format!(
                "matmul requires matching rank >= 2 tensors, found lhs `{}`, rhs `{}`, result `{}`",
                lhs_ty.shape, rhs_ty.shape, res_ty.shape
            ));
            return;
        }
        let batch = &lhs_ty.shape.dims()[..rank - 2];
        let mut expected_dims = batch.to_vec();
        expected_dims.push(lhs_ty.shape.dims()[rank - 2].clone());
        expected_dims.push(rhs_ty.shape.dims()[rank - 1].clone());
        let expected = Shape::new(expected_dims);
        if batch != &rhs_ty.shape.dims()[..rank - 2]
            || lhs_ty.shape.dims()[rank - 1] != rhs_ty.shape.dims()[rank - 2]
            || res_ty.shape != expected
        {
            self.err(format!(
                "matmul shape invariant violated: `{}` x `{}` -> `{}`",
                lhs_ty.shape, rhs_ty.shape, res_ty.shape
            ));
        }
    }

    fn verify_binary(&mut self, name: &str, lhs: ValueId, rhs: ValueId, res_ty: &TensorType) {
        let lhs_ty = self.tensor_operand(lhs);
        let rhs_ty = self.tensor_operand(rhs);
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
        let Some(in_ty) = self.tensor_operand(input) else {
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

    fn verify_reduce(
        &mut self,
        kind: ReduceKind,
        input: ValueId,
        axis: usize,
        res_ty: &TensorType,
    ) {
        let Some(in_ty) = self.tensor_operand(input) else {
            return;
        };
        if in_ty.tier != MemoryTier::Reg || res_ty.tier != MemoryTier::Reg {
            self.err(format!("{kind} requires REG operand and result"));
        }
        if !in_ty.dtype.is_compute_capable() {
            self.err(format!(
                "{kind} dtype `{}` is not compute-capable",
                in_ty.dtype
            ));
        }
        let Some(expected_shape) = in_ty.shape.replace_dim(axis, DimExpr::constant(1)) else {
            self.err(format!(
                "{kind} axis {axis} out of bounds for `{}`",
                in_ty.shape
            ));
            return;
        };
        if res_ty.dtype != in_ty.dtype || res_ty.shape != expected_shape {
            self.err(format!(
                "{kind} expected `{}`, found `{res_ty}`",
                in_ty.with_shape(expected_shape)
            ));
        }
    }

    fn verify_broadcast(&mut self, input: ValueId, target: &Shape, res_ty: &TensorType) {
        let Some(in_ty) = self.tensor_operand(input) else {
            return;
        };
        if in_ty.tier != MemoryTier::Reg || res_ty.tier != MemoryTier::Reg {
            self.err("broadcast requires REG operand and result");
        }
        if in_ty.shape.rank() != target.rank() {
            self.err(format!(
                "broadcast rank mismatch: `{}` -> `{target}`",
                in_ty.shape
            ));
            return;
        }
        for (s, d) in in_ty.shape.dims().iter().zip(target.dims()) {
            if s != d && s.as_const() != Some(1) {
                self.err(format!("broadcast cannot expand `{s}` to `{d}`"));
            }
        }
        if res_ty.dtype != in_ty.dtype || &res_ty.shape != target {
            self.err(format!(
                "broadcast result `{res_ty}` disagrees with target `{target}`"
            ));
        }
    }

    fn verify_reshape(&mut self, input: ValueId, target: &Shape, res_ty: &TensorType) {
        let Some(in_ty) = self.tensor_operand(input) else {
            return;
        };
        if in_ty.tier != MemoryTier::Reg || res_ty.tier != MemoryTier::Reg {
            self.err("reshape requires REG operand and result");
        }
        if in_ty.shape.total_elements_expr() != target.total_elements_expr() {
            self.err(format!(
                "reshape element count mismatch: `{}` -> `{target}`",
                in_ty.shape
            ));
        }
        if res_ty.dtype != in_ty.dtype || &res_ty.shape != target {
            self.err(format!(
                "reshape result `{res_ty}` disagrees with target `{target}`"
            ));
        }
    }

    fn verify_transpose(&mut self, input: ValueId, dim0: usize, dim1: usize, res_ty: &TensorType) {
        let Some(in_ty) = self.tensor_operand(input) else {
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
        if dim0 == dim1 {
            self.err(format!("transpose axes must be distinct (both {dim0})"));
            return;
        }
        let Some(expected) = in_ty.shape.swap_dims(dim0, dim1) else {
            self.err(format!(
                "transpose axes ({dim0}, {dim1}) out of bounds for `{}`",
                in_ty.shape
            ));
            return;
        };
        if res_ty.shape != expected {
            self.err(format!(
                "transpose expected shape `{expected}`, found `{}`",
                res_ty.shape
            ));
        }
    }

    fn verify_slice(
        &mut self,
        input: ValueId,
        axis: usize,
        start: &SliceStart,
        len: &DimExpr,
        res_ty: &TensorType,
    ) {
        let Some(in_ty) = self.tensor_operand(input) else {
            return;
        };
        if in_ty.tier != MemoryTier::Reg || res_ty.tier != MemoryTier::Reg {
            self.err("slice requires REG operand and result");
        }
        if let SliceStart::LoopVar { var, .. } = start
            && !self.loop_vars.contains(var)
        {
            self.err(format!("slice references unbound loop variable `{var}`"));
        }
        if len.as_const() == Some(0) {
            self.err("slice length must be >= 1");
        }
        let Some(expected) = in_ty.shape.replace_dim(axis, len.clone()) else {
            self.err(format!(
                "slice axis {axis} out of bounds for `{}`",
                in_ty.shape
            ));
            return;
        };
        if let (SliceStart::Const(s), Some(l), Some(limit)) =
            (start, len.as_const(), in_ty.shape.dims()[axis].as_const())
            && s.saturating_add(l) > limit
        {
            self.err(format!(
                "slice [{s}..{}) out of bounds for axis length {limit}",
                s + l
            ));
        }
        if res_ty.dtype != in_ty.dtype || res_ty.shape != expected {
            self.err(format!(
                "slice expected `{}`, found `{res_ty}`",
                in_ty.with_shape(expected)
            ));
        }
    }

    fn verify_concat(&mut self, lhs: ValueId, rhs: ValueId, axis: usize, res_ty: &TensorType) {
        let lhs_ty = self.tensor_operand(lhs);
        let rhs_ty = self.tensor_operand(rhs);
        let (Some(lhs_ty), Some(rhs_ty)) = (lhs_ty, rhs_ty) else {
            return;
        };
        if lhs_ty.tier != MemoryTier::Reg
            || rhs_ty.tier != MemoryTier::Reg
            || res_ty.tier != MemoryTier::Reg
        {
            self.err("concat requires REG operands and result");
        }
        if lhs_ty.dtype != rhs_ty.dtype || lhs_ty.dtype != res_ty.dtype {
            self.err("concat operands and result must share dtype");
        }
        if lhs_ty.shape.rank() != rhs_ty.shape.rank() || axis >= lhs_ty.shape.rank() {
            self.err("concat rank or axis invariant violated");
            return;
        }
        for i in 0..lhs_ty.shape.rank() {
            if i != axis && lhs_ty.shape.dims()[i] != rhs_ty.shape.dims()[i] {
                self.err(format!("concat non-concat axis {i} mismatch"));
            }
        }
        let sum = DimExpr::sum(
            lhs_ty.shape.dims()[axis].clone(),
            rhs_ty.shape.dims()[axis].clone(),
        );
        if let Some(expected) = lhs_ty.shape.replace_dim(axis, sum)
            && res_ty.shape != expected
        {
            self.err(format!(
                "concat expected shape `{expected}`, found `{}`",
                res_ty.shape
            ));
        }
    }

    fn verify_gather(&mut self, src: ValueId, indices: ValueId, axis: usize, res_ty: &TensorType) {
        let src_ty = self.tensor_operand(src);
        let idx_ty = self.tensor_operand(indices);
        let (Some(src_ty), Some(idx_ty)) = (src_ty, idx_ty) else {
            return;
        };
        if src_ty.tier != MemoryTier::Reg
            || idx_ty.tier != MemoryTier::Reg
            || res_ty.tier != MemoryTier::Reg
        {
            self.err("gather requires REG operands and result");
        }
        if idx_ty.dtype != DType::I32 || idx_ty.shape.rank() != 1 {
            self.err(format!("gather indices must be 1D i32, found `{idx_ty}`"));
            return;
        }
        let Some(expected) = src_ty
            .shape
            .replace_dim(axis, idx_ty.shape.dims()[0].clone())
        else {
            self.err(format!(
                "gather axis {axis} out of bounds for `{}`",
                src_ty.shape
            ));
            return;
        };
        if res_ty.dtype != src_ty.dtype || res_ty.shape != expected {
            self.err(format!(
                "gather expected `{}`, found `{res_ty}`",
                src_ty.with_shape(expected)
            ));
        }
    }

    fn verify_scatter_add(
        &mut self,
        dst: ValueId,
        indices: ValueId,
        src: ValueId,
        axis: usize,
        res_ty: &TensorType,
    ) {
        let dst_ty = self.tensor_operand(dst);
        let idx_ty = self.tensor_operand(indices);
        let src_ty = self.tensor_operand(src);
        let (Some(dst_ty), Some(idx_ty), Some(src_ty)) = (dst_ty, idx_ty, src_ty) else {
            return;
        };
        if dst_ty.tier != MemoryTier::Reg
            || idx_ty.tier != MemoryTier::Reg
            || src_ty.tier != MemoryTier::Reg
            || res_ty.tier != MemoryTier::Reg
        {
            self.err("scatter_add requires REG operands and result");
        }
        if !dst_ty.dtype.is_compute_capable() || dst_ty.dtype != src_ty.dtype {
            self.err("scatter_add requires matching float dtype on dst and src");
        }
        if idx_ty.dtype != DType::I32 || idx_ty.shape.rank() != 1 {
            self.err(format!(
                "scatter_add indices must be 1D i32, found `{idx_ty}`"
            ));
            return;
        }
        let Some(expected_src) = dst_ty
            .shape
            .replace_dim(axis, idx_ty.shape.dims()[0].clone())
        else {
            self.err(format!("scatter_add axis {axis} out of bounds"));
            return;
        };
        if src_ty.shape != expected_src || res_ty != dst_ty {
            self.err("scatter_add shape invariant violated");
        }
    }

    fn verify_cast(&mut self, input: ValueId, target: DType, res_ty: &TensorType) {
        let Some(in_ty) = self.tensor_operand(input) else {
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
        let Some(in_ty) = self.tensor_operand(input) else {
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
        let Some(in_ty) = self.tensor_operand(input) else {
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

    fn verify_make_tuple(&mut self, elements: &[ValueId], res_vty: &ValueType) {
        let mut elem_tys = Vec::with_capacity(elements.len());
        for &eid in elements {
            let Some(ty) = self.tensor_operand(eid) else {
                return;
            };
            elem_tys.push(ty.clone());
        }
        let expected = ValueType::Tuple(elem_tys);
        if res_vty != &expected {
            self.err(format!(
                "make_tuple expected `{expected}`, found `{res_vty}`"
            ));
        }
    }

    fn verify_tuple_get(&mut self, tuple: ValueId, index: usize, res_vty: &ValueType) {
        let Some(tuple_vty) = self.value_operand(tuple) else {
            return;
        };
        let Some(elems) = tuple_vty.as_tuple() else {
            self.err(format!(
                "tuple_get operand {tuple} is not a tuple (`{tuple_vty}`)"
            ));
            return;
        };
        let Some(elem_ty) = elems.get(index) else {
            self.err(format!(
                "tuple_get index {index} out of bounds for {}-tuple",
                elems.len()
            ));
            return;
        };
        if res_vty != &ValueType::Tensor(elem_ty.clone()) {
            self.err(format!("tuple_get expected `{elem_ty}`, found `{res_vty}`"));
        }
    }

    fn verify_for_loop(
        &mut self,
        start: &DimExpr,
        end: &DimExpr,
        step: &DimExpr,
        init_args: &[ValueId],
        body: &LoopBody,
        res_vty: &ValueType,
    ) {
        if step.as_const() == Some(0) {
            self.err("for loop step must be >= 1");
        }
        if let (Some(s), Some(e)) = (start.as_const(), end.as_const())
            && e < s
        {
            self.err(format!("for loop end ({e}) < start ({s})"));
        }
        if init_args.is_empty() {
            self.err("for loop must have at least 1 init arg");
            return;
        }
        if body.iter_params.len() != init_args.len() || body.yield_values.len() != init_args.len() {
            self.err("for loop init_args, iter_params, and yield_values lengths must match");
            return;
        }

        let mut init_tys = Vec::with_capacity(init_args.len());
        for &arg in init_args {
            let Some(ty) = self.tensor_operand(arg) else {
                return;
            };
            init_tys.push(ty.clone());
        }

        let mut inner_defined = self.defined.clone();
        for (idx, (&param_vid, init_ty)) in body.iter_params.iter().zip(&init_tys).enumerate() {
            let Some(vdef) = self.func.values.get(param_vid) else {
                self.err(format!("for loop iter_param {param_vid} does not exist"));
                return;
            };
            if vdef.origin != ValueOrigin::LoopParam(idx) {
                self.err(format!(
                    "for loop iter_param {param_vid} has invalid origin"
                ));
            }
            if self.module.types.get(vdef.ty) != Some(&ValueType::Tensor(init_ty.clone())) {
                self.err(format!(
                    "for loop iter_param {param_vid} type disagrees with init_arg {idx}"
                ));
            }
            if !inner_defined.insert(param_vid) {
                self.err(format!(
                    "for loop iter_param {param_vid} shadows existing SSA value"
                ));
            }
        }

        let mut inner_loop_vars = self.loop_vars.clone();
        inner_loop_vars.insert(body.iv.clone());

        verify_inst_list(
            self.module,
            self.func,
            &body.insts,
            &mut inner_defined,
            self.seen_insts,
            &inner_loop_vars,
            self.errors,
        );

        for (idx, (&yv, init_ty)) in body.yield_values.iter().zip(&init_tys).enumerate() {
            if let Some(y_ty) = require_defined_tensor(
                self.module,
                self.func,
                yv,
                &inner_defined,
                self.span,
                self.errors,
            ) && y_ty != init_ty
            {
                self.err(format!(
                    "for loop yield {idx} has type `{y_ty}`, expected `{init_ty}`"
                ));
            }
        }

        let expected_res = if init_tys.len() == 1 {
            ValueType::Tensor(init_tys[0].clone())
        } else {
            ValueType::Tuple(init_tys)
        };
        if res_vty != &expected_res {
            self.err(format!(
                "for loop result `{res_vty}` disagrees with `{expected_res}`"
            ));
        }
    }

    fn verify_call(
        &mut self,
        callee: FuncId,
        dim_args: &[DimExpr],
        args: &[ValueId],
        res_vty: &ValueType,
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
            let Some(arg_ty) = self.tensor_operand(arg_val) else {
                continue;
            };
            let Some(ValueType::Tensor(param_ty)) = self.module.types.get(param.ty) else {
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
                Some(expected) if &expected == res_vty => {}
                Some(expected) => self.err(format!(
                    "call to `@{}` result has type `{res_vty}`, expected `{expected}`",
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
            ConstTensorData::Fp8E4m3(vals) => {
                if vals.iter().any(|v| !v.to_f32().is_finite()) {
                    self.err("const_tensor fp8_e4m3 data contains non-finite value");
                }
            }
            ConstTensorData::Fp8E5m2(vals) => {
                if vals.iter().any(|v| !v.to_f32().is_finite()) {
                    self.err("const_tensor fp8_e5m2 data contains non-finite value");
                }
            }
            ConstTensorData::T1_58(packed) => {
                if let Err(err) = packed.verify() {
                    self.err(err.to_string());
                }
            }
            ConstTensorData::U2(_) | ConstTensorData::Fp4(_) | ConstTensorData::I32(_) => {}
        }
    }

    fn verify_unpack_subbyte(&mut self, input: ValueId, target: DType, res_ty: &TensorType) {
        let Some(in_ty) = self.tensor_operand(input) else {
            return;
        };
        if in_ty.tier != MemoryTier::Reg || res_ty.tier != MemoryTier::Reg {
            self.err("unpack_subbyte requires REG operand and result");
        }
        if !in_ty.dtype.is_sub_byte() || !target.is_compute_capable() {
            self.err(format!(
                "unpack_subbyte requires sub-byte -> compute dtype, found `{}` -> `{target}`",
                in_ty.dtype
            ));
        }
        if res_ty.dtype != target || res_ty.shape != in_ty.shape {
            self.err("unpack_subbyte result dtype/shape mismatch");
        }
    }

    fn verify_pack_subbyte(&mut self, input: ValueId, target: DType, res_ty: &TensorType) {
        let Some(in_ty) = self.tensor_operand(input) else {
            return;
        };
        if in_ty.tier != MemoryTier::Reg || res_ty.tier != MemoryTier::Reg {
            self.err("pack_subbyte requires REG operand and result");
        }
        if !in_ty.dtype.is_compute_capable() || !target.is_sub_byte() {
            self.err(format!(
                "pack_subbyte requires compute -> sub-byte dtype, found `{}` -> `{target}`",
                in_ty.dtype
            ));
        }
        if res_ty.dtype != target || res_ty.shape != in_ty.shape {
            self.err("pack_subbyte result dtype/shape mismatch");
        }
    }

    fn verify_jagged_binary(&mut self, name: &str, lhs: ValueId, rhs: ValueId, res_j: &JaggedType) {
        let lj = self.jagged_operand(lhs, name);
        let rj = self.jagged_operand(rhs, name);
        let (Some(lj), Some(rj)) = (lj, rj) else {
            return;
        };
        if lj.tier != MemoryTier::Reg || rj.tier != MemoryTier::Reg || res_j.tier != MemoryTier::Reg
        {
            self.err(format!("{name} on Jagged requires REG tier"));
        }
        if !lj.dtype.is_compute_capable() || lj.hidden_dim.is_none() {
            self.err(format!("{name} requires float Jagged with hidden_dim"));
        }
        if !lj.matches_annotation(rj) || !lj.matches_annotation(res_j) {
            self.err(format!(
                "{name} Jagged type mismatch: `{lj}`, `{rj}` -> `{res_j}`"
            ));
        }
    }

    fn verify_jagged_unary(&mut self, name: &str, input: ValueId, res_j: &JaggedType) {
        let Some(ij) = self.jagged_operand(input, name) else {
            return;
        };
        if ij.tier != MemoryTier::Reg || res_j.tier != MemoryTier::Reg {
            self.err(format!("{name} on Jagged requires REG tier"));
        }
        if !ij.dtype.is_compute_capable() || ij.hidden_dim.is_none() {
            self.err(format!("{name} requires float Jagged with hidden_dim"));
        }
        if !ij.matches_annotation(res_j) {
            self.err(format!("{name} Jagged type mismatch: `{ij}` -> `{res_j}`"));
        }
    }

    fn verify_route_topk(&mut self, logits: ValueId, top_k: usize, res_j: &JaggedType) {
        let Some(lty) = self.tensor_operand(logits) else {
            return;
        };
        if lty.tier != MemoryTier::Reg || res_j.tier != MemoryTier::Reg {
            self.err("route_topk requires REG operand and result");
        }
        if !lty.dtype.is_compute_capable() || lty.shape.rank() != 2 || top_k == 0 {
            self.err("route_topk requires 2D float logits and top_k >= 1");
            return;
        }
        if res_j.dtype != lty.dtype
            || res_j.num_experts != lty.shape.dims()[1]
            || res_j.hidden_dim.is_some()
            || res_j.top_k != DimExpr::constant(top_k as u64)
        {
            self.err(format!(
                "route_topk result `{res_j}` disagrees with logits `{lty}`"
            ));
        }
    }

    fn verify_jagged_gather(&mut self, src: ValueId, route: ValueId, res_j: &JaggedType) {
        let sty = self.tensor_operand(src);
        let rj = self.jagged_operand(route, "jagged_gather");
        let (Some(sty), Some(rj)) = (sty, rj) else {
            return;
        };
        if sty.tier != MemoryTier::Reg
            || rj.tier != MemoryTier::Reg
            || res_j.tier != MemoryTier::Reg
        {
            self.err("jagged_gather requires REG operands and result");
        }
        if sty.shape.rank() != 2 || rj.hidden_dim.is_some() || sty.dtype != rj.dtype {
            self.err("jagged_gather requires 2D tokens and matching routing plan");
            return;
        }
        let expected = rj.with_hidden(sty.shape.dims()[1].clone());
        if !res_j.matches_annotation(&expected) {
            self.err(format!(
                "jagged_gather expected `{expected}`, found `{res_j}`"
            ));
        }
    }

    fn verify_grouped_matmul(&mut self, lhs: ValueId, rhs: ValueId, res_j: &JaggedType) {
        let lj = self.jagged_operand(lhs, "grouped_matmul");
        let rty = self.tensor_operand(rhs);
        let (Some(lj), Some(rty)) = (lj, rty) else {
            return;
        };
        if lj.tier != MemoryTier::Reg
            || rty.tier != MemoryTier::Reg
            || res_j.tier != MemoryTier::Reg
        {
            self.err("grouped_matmul requires REG operands and result");
        }
        let Some(d_in) = &lj.hidden_dim else {
            self.err("grouped_matmul requires Jagged tensor with hidden_dim");
            return;
        };
        if rty.shape.rank() != 3 || !rty.dtype.is_compute_capable() || lj.dtype != rty.dtype {
            self.err("grouped_matmul requires 3D float expert weights [E, D_in, D_out]");
            return;
        }
        if rty.shape.dims()[0] != lj.num_experts || &rty.shape.dims()[1] != d_in {
            self.err("grouped_matmul expert/hidden dimension mismatch");
        }
        let expected = lj.with_hidden(rty.shape.dims()[2].clone());
        if !res_j.matches_annotation(&expected) {
            self.err(format!(
                "grouped_matmul expected `{expected}`, found `{res_j}`"
            ));
        }
    }

    fn verify_grouped_matmul_grad_w(
        &mut self,
        lhs: ValueId,
        grad_out: ValueId,
        res_ty: &TensorType,
    ) {
        let lj = self.jagged_operand(lhs, "grouped_matmul_grad_w");
        let gj = self.jagged_operand(grad_out, "grouped_matmul_grad_w");
        let (Some(lj), Some(gj)) = (lj, gj) else {
            return;
        };
        let (Some(d_in), Some(d_out)) = (&lj.hidden_dim, &gj.hidden_dim) else {
            self.err("grouped_matmul_grad_w requires hidden_dim on both operands");
            return;
        };
        if lj.tier != MemoryTier::Reg
            || gj.tier != MemoryTier::Reg
            || res_ty.tier != MemoryTier::Reg
        {
            self.err("grouped_matmul_grad_w requires REG operands and result");
        }
        let expected = TensorType::new(
            lj.dtype,
            Shape::new(vec![lj.num_experts.clone(), d_in.clone(), d_out.clone()]),
            MemoryTier::Reg,
        );
        if lj.num_experts != gj.num_experts
            || lj.top_k != gj.top_k
            || lj.dtype != gj.dtype
            || res_ty != &expected
        {
            self.err(format!(
                "grouped_matmul_grad_w expected `{expected}`, found `{res_ty}`"
            ));
        }
    }

    fn verify_jagged_scatter_add(&mut self, src: ValueId, route: ValueId, res_ty: &TensorType) {
        let sj = self.jagged_operand(src, "jagged_scatter_add");
        let rj = self.jagged_operand(route, "jagged_scatter_add");
        let (Some(sj), Some(rj)) = (sj, rj) else {
            return;
        };
        if sj.tier != MemoryTier::Reg
            || rj.tier != MemoryTier::Reg
            || res_ty.tier != MemoryTier::Reg
        {
            self.err("jagged_scatter_add requires REG operands and result");
        }
        let Some(d_out) = &sj.hidden_dim else {
            self.err("jagged_scatter_add src must carry hidden features");
            return;
        };
        if rj.hidden_dim.is_some()
            || sj.dtype != rj.dtype
            || sj.num_experts != rj.num_experts
            || sj.top_k != rj.top_k
        {
            self.err("jagged_scatter_add routing/dtype mismatch");
            return;
        }
        if res_ty.dtype != sj.dtype || res_ty.shape.rank() != 2 || &res_ty.shape.dims()[1] != d_out
        {
            self.err(format!(
                "jagged_scatter_add result shape/dtype mismatch `{res_ty}`"
            ));
        }
    }

    fn verify_route_topk_grad(
        &mut self,
        routed_out: ValueId,
        grad_y: ValueId,
        route: ValueId,
        res_ty: &TensorType,
    ) {
        let roj = self.jagged_operand(routed_out, "route_topk_grad");
        let gy = self.tensor_operand(grad_y);
        let rj = self.jagged_operand(route, "route_topk_grad");
        let (Some(roj), Some(gy), Some(rj)) = (roj, gy, rj) else {
            return;
        };
        if roj.tier != MemoryTier::Reg
            || gy.tier != MemoryTier::Reg
            || rj.tier != MemoryTier::Reg
            || res_ty.tier != MemoryTier::Reg
        {
            self.err("route_topk_grad requires REG operands and result");
        }
        if gy.shape.rank() != 2 || roj.hidden_dim.as_ref() != Some(&gy.shape.dims()[1]) {
            self.err("route_topk_grad grad_y shape disagrees with routed_out");
            return;
        }
        let expected = TensorType::new(
            gy.dtype,
            Shape::new(vec![gy.shape.dims()[0].clone(), rj.num_experts.clone()]),
            MemoryTier::Reg,
        );
        if res_ty != &expected {
            self.err(format!(
                "route_topk_grad expected `{expected}`, found `{res_ty}`"
            ));
        }
    }

    fn verify_jagged_fill(&mut self, like: ValueId, scalar: f64, res_j: &JaggedType) {
        let Some(lj) = self.jagged_operand(like, "jagged_fill") else {
            return;
        };
        if !scalar.is_finite() {
            self.err("jagged_fill scalar must be finite");
        }
        if !lj.matches_annotation(res_j) || lj.hidden_dim.is_none() {
            self.err("jagged_fill result must match `like` jagged tensor with hidden_dim");
        }
    }

    fn verify_collective(
        &mut self,
        kind: strata_types::CollectiveOp,
        input: ValueId,
        axis: usize,
        world_size: u32,
        res_ty: &TensorType,
    ) {
        let Some(ity) = self.tensor_operand(input) else {
            return;
        };
        let name = kind.mnemonic();
        if ity.tier != MemoryTier::Hbm || res_ty.tier != MemoryTier::Hbm {
            self.err(format!(
                "{name} operates strictly in HBM tier (got input={}, result={})",
                ity.tier, res_ty.tier
            ));
        }
        if !ity.dtype.is_compute_capable() {
            self.err(format!(
                "{name} requires compute-capable dtype, found `{}`",
                ity.dtype
            ));
        }
        if world_size == 0 {
            self.err(format!("{name} requires world_size >= 1"));
            return;
        }
        if !matches!(kind, strata_types::CollectiveOp::AllReduce) && axis >= ity.shape.rank() {
            self.err(format!(
                "{name} axis {axis} out of range for rank {}",
                ity.shape.rank()
            ));
            return;
        }
        let mut expected_dims = ity.shape.dims().to_vec();
        let w_expr = DimExpr::constant(u64::from(world_size));
        match kind {
            strata_types::CollectiveOp::AllReduce => {}
            strata_types::CollectiveOp::ReduceScatter => {
                if let Some(dim) = expected_dims.get_mut(axis) {
                    if let Some(div) = DimExpr::checked_div(dim.clone(), w_expr) {
                        *dim = div;
                    } else {
                        self.err(format!(
                            "reduce_scatter axis {axis} dim `{dim}` not divisible by world_size {world_size}"
                        ));
                        return;
                    }
                }
            }
            strata_types::CollectiveOp::AllGather => {
                if let Some(dim) = expected_dims.get_mut(axis) {
                    *dim = DimExpr::product(dim.clone(), w_expr);
                }
            }
            strata_types::CollectiveOp::AllToAll => {
                if let Some(dim) = expected_dims.get(axis)
                    && DimExpr::checked_div(dim.clone(), w_expr).is_none()
                {
                    self.err(format!(
                        "all_to_all axis {axis} dim `{dim}` not divisible by world_size {world_size}"
                    ));
                    return;
                }
            }
        }
        let expected = TensorType::new(ity.dtype, Shape::new(expected_dims), MemoryTier::Hbm);
        if res_ty != &expected {
            self.err(format!("{name} expected `{expected}`, found `{res_ty}`"));
        }
    }
}
