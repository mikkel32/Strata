use std::collections::HashSet;

use strata_ir::{BinaryOp, BlockId, ConstTensorData, Function, Inst, Module, Op, UnaryOp, ValueId};
use strata_types::{DType, DimExpr, MemoryTier, ReduceKind, Shape, SliceStart, TensorType};

use crate::error::AutodiffError;
use crate::vjp::VjpContext;

/// Determine every forward `ValueId` referenced by the backward VJP of `flat_fn`.
#[must_use]
pub(crate) fn collect_backward_dependencies(
    _module: &Module,
    flat_fn: &Function,
) -> HashSet<ValueId> {
    let mut needed = HashSet::new();
    let Some(entry) = flat_fn.blocks.get(BlockId(0)) else {
        return needed;
    };
    for &iid in &entry.insts {
        let Some(inst) = flat_fn.insts.get(iid) else {
            continue;
        };
        match &inst.op {
            Op::MatMul { lhs, rhs } => {
                needed.insert(*lhs);
                needed.insert(*rhs);
            }
            Op::Binary { kind, lhs, rhs } => match kind {
                BinaryOp::Add | BinaryOp::Sub | BinaryOp::EqMask => {}
                BinaryOp::Mul | BinaryOp::Div => {
                    needed.insert(*lhs);
                    needed.insert(*rhs);
                }
            },
            Op::Unary { kind, input } => match kind {
                UnaryOp::Neg | UnaryOp::GtZero => {}
                UnaryOp::Exp | UnaryOp::Rsqrt | UnaryOp::Tanh => {
                    needed.insert(inst.result);
                }
                UnaryOp::Log
                | UnaryOp::Sin
                | UnaryOp::Cos
                | UnaryOp::Relu
                | UnaryOp::Silu
                | UnaryOp::Gelu => {
                    needed.insert(*input);
                }
            },
            Op::Reduce { kind, input, .. } => match kind {
                ReduceKind::Sum | ReduceKind::Mean => {}
                ReduceKind::Max => {
                    needed.insert(*input);
                    needed.insert(inst.result);
                }
            },
            Op::Gather { indices, .. } | Op::ScatterAdd { indices, .. } => {
                needed.insert(*indices);
            }
            Op::GroupedMatMul { lhs, rhs } => {
                needed.insert(*lhs);
                needed.insert(*rhs);
            }
            Op::JaggedGather { route, .. } => {
                needed.insert(*route);
            }
            Op::JaggedScatterAdd {
                src,
                route,
                weighted,
            } => {
                needed.insert(*route);
                if *weighted {
                    needed.insert(*src);
                }
            }
            Op::ConstTensor { .. }
            | Op::Fill { .. }
            | Op::MoveTier { .. }
            | Op::Broadcast { .. }
            | Op::Reshape { .. }
            | Op::Transpose { .. }
            | Op::Slice { .. }
            | Op::Concat { .. }
            | Op::Cast { .. }
            | Op::UnpackT158 { .. }
            | Op::PackT158 { .. }
            | Op::PackT158Layout { .. }
            | Op::UnpackSubByte { .. }
            | Op::PackSubByte { .. }
            | Op::RouteTopK { .. }
            | Op::GroupedMatMulGradW { .. }
            | Op::RouteTopKGrad { .. }
            | Op::JaggedFill { .. }
            | Op::Collective { .. }
            | Op::Fwht { .. }
            | Op::MakeTuple { .. }
            | Op::TupleGet { .. }
            | Op::ForLoop { .. }
            | Op::Call { .. } => {}
        }
    }
    needed
}

impl<'a> VjpContext<'a> {
    /// Emit exact reverse-mode VJP instructions for `inst` given output cotangent `dy`.
    /// Exhaustively matches every `Op`, `BinaryOp`, `UnaryOp`, and `ReduceKind`.
    pub(crate) fn emit_vjp_for_inst(
        &mut self,
        inst: &Inst,
        dy: ValueId,
    ) -> Result<(), AutodiffError> {
        let span = inst.span;
        match &inst.op {
            Op::ConstTensor { .. } | Op::Fill { .. } => Ok(()),
            Op::MoveTier { src, from, to } => {
                let dy_ty = self.emitted_tensor_ty(dy)?;
                let dst_tid = self.mb.intern_type(dy_ty.with_tier(*from))?;
                let moved = self.fb.emit(
                    Op::MoveTier {
                        src: dy,
                        from: *to,
                        to: *from,
                    },
                    dst_tid,
                    span,
                )?;
                self.accumulate_grad(*src, moved, span)
            }
            Op::MatMul { lhs, rhs } => {
                let lhs_fwd = self.get_fwd_for_bwd(*lhs)?;
                let rhs_fwd = self.get_fwd_for_bwd(*rhs)?;
                let lty = self.flat_tensor_ty(*lhs)?;
                let rty = self.flat_tensor_ty(*rhs)?;
                let rank = lty.shape.rank();

                let rhs_t_shape = rty.shape.swap_dims(rank - 2, rank - 1).ok_or_else(|| {
                    AutodiffError::Internal("matmul rhs transpose failed".to_owned())
                })?;
                let rhs_t_tid = self.mb.intern_type(rty.with_shape(rhs_t_shape))?;
                let rhs_t = self.fb.emit(
                    Op::Transpose {
                        input: rhs_fwd,
                        dim0: rank - 2,
                        dim1: rank - 1,
                    },
                    rhs_t_tid,
                    span,
                )?;
                let dlhs_tid = self.mb.intern_type(lty.clone())?;
                let dlhs = self.fb.emit(
                    Op::MatMul {
                        lhs: dy,
                        rhs: rhs_t,
                    },
                    dlhs_tid,
                    span,
                )?;
                self.accumulate_grad(*lhs, dlhs, span)?;

                let lhs_t_shape = lty.shape.swap_dims(rank - 2, rank - 1).ok_or_else(|| {
                    AutodiffError::Internal("matmul lhs transpose failed".to_owned())
                })?;
                let lhs_t_tid = self.mb.intern_type(lty.with_shape(lhs_t_shape))?;
                let lhs_t = self.fb.emit(
                    Op::Transpose {
                        input: lhs_fwd,
                        dim0: rank - 2,
                        dim1: rank - 1,
                    },
                    lhs_t_tid,
                    span,
                )?;
                let drhs_tid = self.mb.intern_type(rty)?;
                let drhs = self.fb.emit(
                    Op::MatMul {
                        lhs: lhs_t,
                        rhs: dy,
                    },
                    drhs_tid,
                    span,
                )?;
                self.accumulate_grad(*rhs, drhs, span)
            }
            Op::Binary { kind, lhs, rhs } => {
                let ty = self.flat_value_ty(inst.result)?;
                match kind {
                    BinaryOp::Add => {
                        self.accumulate_grad(*lhs, dy, span)?;
                        self.accumulate_grad(*rhs, dy, span)
                    }
                    BinaryOp::Sub => {
                        self.accumulate_grad(*lhs, dy, span)?;
                        let neg_dy = self.emit_unary_val(UnaryOp::Neg, dy, &ty, span)?;
                        self.accumulate_grad(*rhs, neg_dy, span)
                    }
                    BinaryOp::Mul => {
                        let a = self.get_fwd_for_bwd(*lhs)?;
                        let b = self.get_fwd_for_bwd(*rhs)?;
                        let da = self.emit_bin_val(BinaryOp::Mul, dy, b, &ty, span)?;
                        let db = self.emit_bin_val(BinaryOp::Mul, dy, a, &ty, span)?;
                        self.accumulate_grad(*lhs, da, span)?;
                        self.accumulate_grad(*rhs, db, span)
                    }
                    BinaryOp::Div => {
                        let a = self.get_fwd_for_bwd(*lhs)?;
                        let b = self.get_fwd_for_bwd(*rhs)?;
                        // d(a/b)/da = dy / b;  d(a/b)/db = -(dy * a) / (b * b)
                        let da = self.emit_bin_val(BinaryOp::Div, dy, b, &ty, span)?;
                        let num = self.emit_bin_val(BinaryOp::Mul, dy, a, &ty, span)?;
                        let b2 = self.emit_bin_val(BinaryOp::Mul, b, b, &ty, span)?;
                        let ratio = self.emit_bin_val(BinaryOp::Div, num, b2, &ty, span)?;
                        let db = self.emit_unary_val(UnaryOp::Neg, ratio, &ty, span)?;
                        self.accumulate_grad(*lhs, da, span)?;
                        self.accumulate_grad(*rhs, db, span)
                    }
                    BinaryOp::EqMask => Ok(()),
                }
            }
            Op::Unary { kind, input } => {
                let ty = self.flat_value_ty(*input)?;
                let dx = match kind {
                    UnaryOp::Neg => Some(self.emit_unary_val(UnaryOp::Neg, dy, &ty, span)?),
                    UnaryOp::Exp => {
                        let y = self.get_fwd_for_bwd(inst.result)?;
                        Some(self.emit_bin_val(BinaryOp::Mul, dy, y, &ty, span)?)
                    }
                    UnaryOp::Log => {
                        let x = self.get_fwd_for_bwd(*input)?;
                        Some(self.emit_bin_val(BinaryOp::Div, dy, x, &ty, span)?)
                    }
                    UnaryOp::Rsqrt => {
                        // d(x^-0.5)/dx = -0.5 * y^3
                        let y = self.get_fwd_for_bwd(inst.result)?;
                        let y2 = self.emit_bin_val(BinaryOp::Mul, y, y, &ty, span)?;
                        let y3 = self.emit_bin_val(BinaryOp::Mul, y2, y, &ty, span)?;
                        let half = self.emit_fill_val(&ty, y, -0.5, span)?;
                        let scaled = self.emit_bin_val(BinaryOp::Mul, half, y3, &ty, span)?;
                        Some(self.emit_bin_val(BinaryOp::Mul, dy, scaled, &ty, span)?)
                    }
                    UnaryOp::Sin => {
                        let x = self.get_fwd_for_bwd(*input)?;
                        let cx = self.emit_unary_val(UnaryOp::Cos, x, &ty, span)?;
                        Some(self.emit_bin_val(BinaryOp::Mul, dy, cx, &ty, span)?)
                    }
                    UnaryOp::Cos => {
                        let x = self.get_fwd_for_bwd(*input)?;
                        let sx = self.emit_unary_val(UnaryOp::Sin, x, &ty, span)?;
                        let nsx = self.emit_unary_val(UnaryOp::Neg, sx, &ty, span)?;
                        Some(self.emit_bin_val(BinaryOp::Mul, dy, nsx, &ty, span)?)
                    }
                    UnaryOp::Tanh => {
                        let y = self.get_fwd_for_bwd(inst.result)?;
                        let one = self.emit_fill_val(&ty, y, 1.0, span)?;
                        let y2 = self.emit_bin_val(BinaryOp::Mul, y, y, &ty, span)?;
                        let dt = self.emit_bin_val(BinaryOp::Sub, one, y2, &ty, span)?;
                        Some(self.emit_bin_val(BinaryOp::Mul, dy, dt, &ty, span)?)
                    }
                    UnaryOp::Relu => {
                        let x = self.get_fwd_for_bwd(*input)?;
                        let mask = self.emit_unary_val(UnaryOp::GtZero, x, &ty, span)?;
                        Some(self.emit_bin_val(BinaryOp::Mul, dy, mask, &ty, span)?)
                    }
                    UnaryOp::Silu => {
                        // d(x * sig(x))/dx = sig(x) * (1 + x * (1 - sig(x)))
                        let x = self.get_fwd_for_bwd(*input)?;
                        let one = self.emit_fill_val(&ty, x, 1.0, span)?;
                        let nx = self.emit_unary_val(UnaryOp::Neg, x, &ty, span)?;
                        let ex = self.emit_unary_val(UnaryOp::Exp, nx, &ty, span)?;
                        let denom = self.emit_bin_val(BinaryOp::Add, one, ex, &ty, span)?;
                        let sig = self.emit_bin_val(BinaryOp::Div, one, denom, &ty, span)?;
                        let one_minus_sig =
                            self.emit_bin_val(BinaryOp::Sub, one, sig, &ty, span)?;
                        let x_term =
                            self.emit_bin_val(BinaryOp::Mul, x, one_minus_sig, &ty, span)?;
                        let factor = self.emit_bin_val(BinaryOp::Add, one, x_term, &ty, span)?;
                        let dsilu = self.emit_bin_val(BinaryOp::Mul, sig, factor, &ty, span)?;
                        Some(self.emit_bin_val(BinaryOp::Mul, dy, dsilu, &ty, span)?)
                    }
                    UnaryOp::Gelu => {
                        // Exact derivative of 0.5 * x * (1 + tanh(c * (x + k * x^3))).
                        let x = self.get_fwd_for_bwd(*input)?;
                        let half = self.emit_fill_val(&ty, x, 0.5, span)?;
                        let one = self.emit_fill_val(&ty, x, 1.0, span)?;
                        let c_val = self.emit_fill_val(&ty, x, 0.797_884_6, span)?;
                        let k_val = self.emit_fill_val(&ty, x, 0.044_715, span)?;
                        let three_k = self.emit_fill_val(&ty, x, 3.0 * 0.044_715, span)?;

                        let x2 = self.emit_bin_val(BinaryOp::Mul, x, x, &ty, span)?;
                        let x3 = self.emit_bin_val(BinaryOp::Mul, x2, x, &ty, span)?;
                        let kx3 = self.emit_bin_val(BinaryOp::Mul, k_val, x3, &ty, span)?;
                        let poly = self.emit_bin_val(BinaryOp::Add, x, kx3, &ty, span)?;
                        let u = self.emit_bin_val(BinaryOp::Mul, c_val, poly, &ty, span)?;
                        let th = self.emit_unary_val(UnaryOp::Tanh, u, &ty, span)?;

                        let one_plus_th = self.emit_bin_val(BinaryOp::Add, one, th, &ty, span)?;
                        let term1 =
                            self.emit_bin_val(BinaryOp::Mul, half, one_plus_th, &ty, span)?;

                        let th2 = self.emit_bin_val(BinaryOp::Mul, th, th, &ty, span)?;
                        let sech2 = self.emit_bin_val(BinaryOp::Sub, one, th2, &ty, span)?;
                        let three_k_x2 =
                            self.emit_bin_val(BinaryOp::Mul, three_k, x2, &ty, span)?;
                        let dpoly = self.emit_bin_val(BinaryOp::Add, one, three_k_x2, &ty, span)?;
                        let du = self.emit_bin_val(BinaryOp::Mul, c_val, dpoly, &ty, span)?;
                        let half_x = self.emit_bin_val(BinaryOp::Mul, half, x, &ty, span)?;
                        let t2a = self.emit_bin_val(BinaryOp::Mul, half_x, sech2, &ty, span)?;
                        let term2 = self.emit_bin_val(BinaryOp::Mul, t2a, du, &ty, span)?;
                        let dgelu = self.emit_bin_val(BinaryOp::Add, term1, term2, &ty, span)?;
                        Some(self.emit_bin_val(BinaryOp::Mul, dy, dgelu, &ty, span)?)
                    }
                    UnaryOp::GtZero => None,
                };
                if let Some(dx_val) = dx {
                    self.accumulate_grad(*input, dx_val, span)?;
                }
                Ok(())
            }
            Op::Reduce { kind, input, axis } => {
                let in_ty = self.flat_tensor_ty(*input)?;
                let in_tid = self.mb.intern_type(in_ty.clone())?;
                let bcast_dy = self.fb.emit(
                    Op::Broadcast {
                        input: dy,
                        target: in_ty.shape.clone(),
                    },
                    in_tid,
                    span,
                )?;
                let dx = match kind {
                    ReduceKind::Sum => bcast_dy,
                    ReduceKind::Mean => {
                        let axis_dim = in_ty.shape.dims()[*axis].as_const().ok_or_else(|| {
                            AutodiffError::Internal(
                                "reduce_mean autodiff requires concrete reduction dimension"
                                    .to_owned(),
                            )
                        })?;
                        let scale = self.emit_fill_reg(&in_ty, 1.0 / (axis_dim as f64), span)?;
                        self.emit_bin_reg(BinaryOp::Mul, bcast_dy, scale, &in_ty, span)?
                    }
                    ReduceKind::Max => {
                        let x = self.get_fwd_for_bwd(*input)?;
                        let m = self.get_fwd_for_bwd(inst.result)?;
                        let bcast_m = self.fb.emit(
                            Op::Broadcast {
                                input: m,
                                target: in_ty.shape.clone(),
                            },
                            in_tid,
                            span,
                        )?;
                        let mask = self.emit_bin_reg(BinaryOp::EqMask, x, bcast_m, &in_ty, span)?;
                        let red_ty = self.flat_tensor_ty(inst.result)?;
                        let red_tid = self.mb.intern_type(red_ty)?;
                        let cnt = self.fb.emit(
                            Op::Reduce {
                                kind: ReduceKind::Sum,
                                input: mask,
                                axis: *axis,
                            },
                            red_tid,
                            span,
                        )?;
                        let bcast_cnt = self.fb.emit(
                            Op::Broadcast {
                                input: cnt,
                                target: in_ty.shape.clone(),
                            },
                            in_tid,
                            span,
                        )?;
                        let masked =
                            self.emit_bin_reg(BinaryOp::Mul, mask, bcast_dy, &in_ty, span)?;
                        self.emit_bin_reg(BinaryOp::Div, masked, bcast_cnt, &in_ty, span)?
                    }
                };
                self.accumulate_grad(*input, dx, span)
            }
            Op::Broadcast { input, target } => {
                let in_ty = self.flat_tensor_ty(*input)?;
                let mut cur = dy;
                let mut cur_shape = target.clone();
                for axis in 0..in_ty.shape.rank() {
                    if in_ty.shape.dims()[axis].as_const() == Some(1)
                        && target.dims()[axis].as_const() != Some(1)
                    {
                        cur_shape = cur_shape
                            .replace_dim(axis, DimExpr::constant(1))
                            .ok_or_else(|| {
                                AutodiffError::Internal("broadcast VJP axis".to_owned())
                            })?;
                        let tid = self.mb.intern_type(in_ty.with_shape(cur_shape.clone()))?;
                        cur = self.fb.emit(
                            Op::Reduce {
                                kind: ReduceKind::Sum,
                                input: cur,
                                axis,
                            },
                            tid,
                            span,
                        )?;
                    }
                }
                self.accumulate_grad(*input, cur, span)
            }
            Op::Reshape { input, .. } => {
                let in_ty = self.flat_tensor_ty(*input)?;
                let in_tid = self.mb.intern_type(in_ty.clone())?;
                let dx = self.fb.emit(
                    Op::Reshape {
                        input: dy,
                        target: in_ty.shape,
                    },
                    in_tid,
                    span,
                )?;
                self.accumulate_grad(*input, dx, span)
            }
            Op::Transpose { input, dim0, dim1 } => {
                let in_ty = self.flat_tensor_ty(*input)?;
                let in_tid = self.mb.intern_type(in_ty)?;
                let dx = self.fb.emit(
                    Op::Transpose {
                        input: dy,
                        dim0: *dim0,
                        dim1: *dim1,
                    },
                    in_tid,
                    span,
                )?;
                self.accumulate_grad(*input, dx, span)
            }
            Op::Slice {
                input,
                axis,
                start,
                len,
            } => {
                let SliceStart::Const(s) = start else {
                    return Err(AutodiffError::Internal(
                        "unflattened loop slice in VJP".to_owned(),
                    ));
                };
                let l = len.as_const().ok_or_else(|| {
                    AutodiffError::Internal("slice VJP requires concrete slice length".to_owned())
                })?;
                let in_ty = self.flat_tensor_ty(*input)?;
                let zeros = self.emit_fill_reg(&in_ty, 0.0, span)?;
                let mut indices_vec = Vec::with_capacity(l as usize);
                for offset in 0..l {
                    let idx_i32 = i32::try_from(s + offset).map_err(|_| {
                        AutodiffError::Internal("slice index exceeds i32::MAX".to_owned())
                    })?;
                    indices_vec.push(idx_i32);
                }
                let idx_ty = TensorType::new(
                    DType::I32,
                    Shape::new(vec![DimExpr::constant(l)]),
                    MemoryTier::Reg,
                );
                let idx_tid = self.mb.intern_type(idx_ty)?;
                let idx_val = self.fb.emit(
                    Op::ConstTensor {
                        data: ConstTensorData::I32(indices_vec),
                    },
                    idx_tid,
                    span,
                )?;
                let in_tid = self.mb.intern_type(in_ty)?;
                let dx = self.fb.emit(
                    Op::ScatterAdd {
                        dst: zeros,
                        indices: idx_val,
                        src: dy,
                        axis: *axis,
                    },
                    in_tid,
                    span,
                )?;
                self.accumulate_grad(*input, dx, span)
            }
            Op::Concat { lhs, rhs, axis } => {
                let lty = self.flat_tensor_ty(*lhs)?;
                let rty = self.flat_tensor_ty(*rhs)?;
                let lhs_axis = lty.shape.dims()[*axis].clone();
                let rhs_axis = rty.shape.dims()[*axis].clone();
                let lhs_axis_const = lhs_axis.as_const().ok_or_else(|| {
                    AutodiffError::Internal("concat VJP requires concrete lhs axis dim".to_owned())
                })?;

                let ltid = self.mb.intern_type(lty)?;
                let rtid = self.mb.intern_type(rty)?;
                let dlhs = self.fb.emit(
                    Op::Slice {
                        input: dy,
                        axis: *axis,
                        start: SliceStart::Const(0),
                        len: lhs_axis,
                    },
                    ltid,
                    span,
                )?;
                let drhs = self.fb.emit(
                    Op::Slice {
                        input: dy,
                        axis: *axis,
                        start: SliceStart::Const(lhs_axis_const),
                        len: rhs_axis,
                    },
                    rtid,
                    span,
                )?;
                self.accumulate_grad(*lhs, dlhs, span)?;
                self.accumulate_grad(*rhs, drhs, span)
            }
            Op::Gather { src, indices, axis } => {
                let src_ty = self.flat_tensor_ty(*src)?;
                let idx_val = self.get_fwd_for_bwd(*indices)?;
                let zeros = self.emit_fill_reg(&src_ty, 0.0, span)?;
                let src_tid = self.mb.intern_type(src_ty)?;
                let dsrc = self.fb.emit(
                    Op::ScatterAdd {
                        dst: zeros,
                        indices: idx_val,
                        src: dy,
                        axis: *axis,
                    },
                    src_tid,
                    span,
                )?;
                self.accumulate_grad(*src, dsrc, span)
            }
            Op::ScatterAdd {
                dst,
                indices,
                src,
                axis,
            } => {
                let src_ty = self.flat_tensor_ty(*src)?;
                let idx_val = self.get_fwd_for_bwd(*indices)?;
                self.accumulate_grad(*dst, dy, span)?;
                let src_tid = self.mb.intern_type(src_ty)?;
                let dsrc = self.fb.emit(
                    Op::Gather {
                        src: dy,
                        indices: idx_val,
                        axis: *axis,
                    },
                    src_tid,
                    span,
                )?;
                self.accumulate_grad(*src, dsrc, span)
            }
            Op::Cast { input, .. } => {
                let in_ty = self.flat_tensor_ty(*input)?;
                let in_tid = self.mb.intern_type(in_ty.clone())?;
                let dx = self.fb.emit(
                    Op::Cast {
                        input: dy,
                        target: in_ty.dtype,
                    },
                    in_tid,
                    span,
                )?;
                self.accumulate_grad(*input, dx, span)
            }
            // Straight-Through Estimator (STE): pass continuous gradient directly through
            // packed sub-byte (`t1.58`, `u2`, `fp4`) unpack/pack to master floating-point weights.
            Op::UnpackT158 { input, .. } | Op::UnpackSubByte { input, .. } => {
                self.accumulate_grad(*input, dy, span)
            }
            Op::PackT158 { input }
            | Op::PackT158Layout { input, .. }
            | Op::PackSubByte { input, .. } => {
                let in_ty = self.flat_tensor_ty(*input)?;
                let matched = self.match_dtype(dy, &in_ty, span)?;
                self.accumulate_grad(*input, matched, span)
            }
            Op::RouteTopK { .. } => Ok(()),
            Op::JaggedGather {
                src,
                route,
                weighted,
            } => {
                let route_fwd = self.get_fwd_for_bwd(*route)?;
                let src_ty = self.flat_tensor_ty(*src)?;
                let src_tid = self.mb.intern_type(src_ty)?;
                let dsrc = self.fb.emit(
                    Op::JaggedScatterAdd {
                        src: dy,
                        route: route_fwd,
                        weighted: *weighted,
                    },
                    src_tid,
                    span,
                )?;
                self.accumulate_grad(*src, dsrc, span)
            }
            Op::GroupedMatMul { lhs, rhs } => {
                let lhs_fwd = self.get_fwd_for_bwd(*lhs)?;
                let rhs_fwd = self.get_fwd_for_bwd(*rhs)?;
                let lty_v = self.flat_value_ty(*lhs)?;
                let rty = self.flat_tensor_ty(*rhs)?;

                let rhs_t_shape = rty.shape.swap_dims(1, 2).ok_or_else(|| {
                    AutodiffError::Internal("grouped_matmul rhs transpose failed".to_owned())
                })?;
                let rhs_t_tid = self.mb.intern_type(rty.with_shape(rhs_t_shape))?;
                let rhs_t = self.fb.emit(
                    Op::Transpose {
                        input: rhs_fwd,
                        dim0: 1,
                        dim1: 2,
                    },
                    rhs_t_tid,
                    span,
                )?;
                let dlhs_tid = self.mb.intern_value_type(lty_v)?;
                let dlhs = self.fb.emit(
                    Op::GroupedMatMul {
                        lhs: dy,
                        rhs: rhs_t,
                    },
                    dlhs_tid,
                    span,
                )?;
                self.accumulate_grad(*lhs, dlhs, span)?;

                let drhs_tid = self.mb.intern_type(rty)?;
                let drhs = self.fb.emit(
                    Op::GroupedMatMulGradW {
                        lhs: lhs_fwd,
                        grad_out: dy,
                    },
                    drhs_tid,
                    span,
                )?;
                self.accumulate_grad(*rhs, drhs, span)
            }
            Op::JaggedScatterAdd {
                src,
                route,
                weighted,
            } => {
                let route_fwd = self.get_fwd_for_bwd(*route)?;
                let src_vty = self.flat_value_ty(*src)?;
                let src_tid = self.mb.intern_value_type(src_vty)?;
                let dsrc = self.fb.emit(
                    Op::JaggedGather {
                        src: dy,
                        route: route_fwd,
                        weighted: *weighted,
                    },
                    src_tid,
                    span,
                )?;
                self.accumulate_grad(*src, dsrc, span)?;

                if *weighted {
                    // Push exact top-K softmax Jacobian gradient onto the router logits.
                    if let Some(vdef) = self.flat_fn.values.get(*route)
                        && let strata_ir::ValueOrigin::Inst(riid) = vdef.origin
                        && let Some(rinst) = self.flat_fn.insts.get(riid)
                        && let Op::RouteTopK { logits, .. } = rinst.op
                    {
                        let src_fwd = self.get_fwd_for_bwd(*src)?;
                        let logits_ty = self.flat_tensor_ty(logits)?;
                        let logits_tid = self.mb.intern_type(logits_ty)?;
                        let dlogits = self.fb.emit(
                            Op::RouteTopKGrad {
                                routed_out: src_fwd,
                                grad_y: dy,
                                route: route_fwd,
                            },
                            logits_tid,
                            span,
                        )?;
                        self.accumulate_grad(logits, dlogits, span)?;
                    }
                }
                Ok(())
            }
            Op::Collective {
                kind,
                input,
                axis,
                world_size,
            } => {
                let adj_kind = match kind {
                    strata_types::CollectiveOp::AllReduce => strata_types::CollectiveOp::AllReduce,
                    strata_types::CollectiveOp::AllGather => {
                        strata_types::CollectiveOp::ReduceScatter
                    }
                    strata_types::CollectiveOp::ReduceScatter => {
                        strata_types::CollectiveOp::AllGather
                    }
                    strata_types::CollectiveOp::AllToAll => strata_types::CollectiveOp::AllToAll,
                };
                let in_ty = self.flat_tensor_ty(*input)?;
                let in_tid = self.mb.intern_type(in_ty)?;
                let dx = self.fb.emit(
                    Op::Collective {
                        kind: adj_kind,
                        input: dy,
                        axis: *axis,
                        world_size: *world_size,
                    },
                    in_tid,
                    span,
                )?;
                self.accumulate_grad(*input, dx, span)?;
                Ok(())
            }
            Op::Fwht { input, block_size } => {
                // Normalized Hadamard H_B / sqrt(B) is real symmetric & orthogonal: H^T = H.
                let in_ty = self.flat_tensor_ty(*input)?;
                let in_tid = self.mb.intern_type(in_ty)?;
                let dx = self.fb.emit(
                    Op::Fwht {
                        input: dy,
                        block_size: *block_size,
                    },
                    in_tid,
                    span,
                )?;
                self.accumulate_grad(*input, dx, span)?;
                Ok(())
            }
            Op::GroupedMatMulGradW { .. }
            | Op::RouteTopKGrad { .. }
            | Op::JaggedFill { .. }
            | Op::MakeTuple { .. }
            | Op::TupleGet { .. }
            | Op::ForLoop { .. }
            | Op::Call { .. } => Ok(()),
        }
    }
}
