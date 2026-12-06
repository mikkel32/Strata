use std::collections::HashMap;

use strata_types::{
    TernaryLayout, TypedBinaryOp, TypedConstData, TypedExpr, TypedExprKind, TypedFunction,
    TypedPattern, TypedProgram, TypedStmt, TypedUnaryOp, ValueType,
};

use crate::builder::{FunctionBuilder, IrBuildError, LoopBounds, ModuleBuilder};
use crate::id::{ArenaId, FuncId, ValueId};
use crate::ir::{BinaryOp, ConstTensorData, Module, Op, UnaryOp};

/// Lower a type-checked Strata program into strictly verified `TensorIR`.
///
/// Guarantees `strata_ir::verify(&module)` succeeds before returning `Ok(module)`.
pub fn lower_program(program: &TypedProgram) -> Result<Module, IrBuildError> {
    let mut mod_builder = ModuleBuilder::new();
    for func in &program.functions {
        let ir_func = lower_function(&mut mod_builder, func)?;
        mod_builder.add_function(ir_func)?;
    }
    mod_builder.finish()
}

fn lower_function(
    mod_builder: &mut ModuleBuilder,
    func: &TypedFunction,
) -> Result<crate::ir::Function, IrBuildError> {
    let ret_ty = mod_builder.intern_value_type(func.signature.ret_type.clone())?;
    let mut fb = FunctionBuilder::new(
        func.signature.name.clone(),
        func.signature.dim_params.clone(),
        ret_ty,
        func.signature.span,
    );
    fb.set_step_megakernel(
        func.signature.is_step_megakernel,
        func.signature.vram_cap_bytes,
    );
    let mut env: HashMap<String, ValueId> = HashMap::new();

    for param in &func.signature.params {
        let ty_id = mod_builder.intern_type(param.ty.clone())?;
        let vid = fb.add_param(param.name.clone(), ty_id, param.span)?;
        env.insert(param.name.clone(), vid);
    }

    for stmt in &func.stmts {
        lower_stmt(mod_builder, &mut fb, &mut env, stmt)?;
    }

    let ret_val = lower_expr(mod_builder, &mut fb, &env, &func.return_expr)?;
    fb.finish(ret_val)
}

fn lower_stmt(
    mod_builder: &mut ModuleBuilder,
    fb: &mut FunctionBuilder,
    env: &mut HashMap<String, ValueId>,
    stmt: &TypedStmt,
) -> Result<(), IrBuildError> {
    let vid = lower_expr(mod_builder, fb, env, &stmt.value)?;
    match &stmt.pattern {
        TypedPattern::Single(name) => {
            env.insert(name.clone(), vid);
        }
        TypedPattern::Tuple(names) => {
            let elems = stmt.ty.as_tuple().ok_or_else(|| {
                IrBuildError::Internal("tuple pattern without tuple value type".to_owned())
            })?;
            for (idx, (name, elem_ty)) in names.iter().zip(elems).enumerate() {
                let ty_id = mod_builder.intern_type(elem_ty.clone())?;
                let elem_vid = fb.emit(
                    Op::TupleGet {
                        tuple: vid,
                        index: idx,
                    },
                    ty_id,
                    stmt.span,
                )?;
                env.insert(name.clone(), elem_vid);
            }
        }
    }
    Ok(())
}

fn lower_expr(
    mod_builder: &mut ModuleBuilder,
    fb: &mut FunctionBuilder,
    env: &HashMap<String, ValueId>,
    expr: &TypedExpr,
) -> Result<ValueId, IrBuildError> {
    let ty_id = mod_builder.intern_value_type(expr.ty.clone())?;
    match &expr.kind {
        TypedExprKind::Var(name) => env.get(name).copied().ok_or_else(|| {
            IrBuildError::Internal(format!("unbound variable `{name}` during lowering"))
        }),
        TypedExprKind::ConstTensor(data) => {
            let ir_data = match data {
                TypedConstData::F32(v) => ConstTensorData::F32(v.clone()),
                TypedConstData::Bf16(v) => ConstTensorData::Bf16(v.clone()),
                TypedConstData::Fp8E4m3(v) => ConstTensorData::Fp8E4m3(v.clone()),
                TypedConstData::Fp8E5m2(v) => ConstTensorData::Fp8E5m2(v.clone()),
                TypedConstData::T1_58(p) => ConstTensorData::T1_58(p.clone()),
                TypedConstData::U2(p) => ConstTensorData::U2(p.clone()),
                TypedConstData::Fp4(p) => ConstTensorData::Fp4(p.clone()),
                TypedConstData::I32(v) => ConstTensorData::I32(v.clone()),
            };
            fb.emit(Op::ConstTensor { data: ir_data }, ty_id, expr.span)
        }
        TypedExprKind::Fill(scalar) => fb.emit(Op::Fill { scalar: *scalar }, ty_id, expr.span),
        TypedExprKind::Tuple(elems) => {
            let mut ids = Vec::with_capacity(elems.len());
            for elem in elems {
                ids.push(lower_expr(mod_builder, fb, env, elem)?);
            }
            fb.emit(Op::MakeTuple { elements: ids }, ty_id, expr.span)
        }
        TypedExprKind::MoveTier { src, from, to } => {
            let src_id = lower_expr(mod_builder, fb, env, src)?;
            fb.emit(
                Op::MoveTier {
                    src: src_id,
                    from: *from,
                    to: *to,
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::MatMul { lhs, rhs } => {
            let l = lower_expr(mod_builder, fb, env, lhs)?;
            let r = lower_expr(mod_builder, fb, env, rhs)?;
            fb.emit(Op::MatMul { lhs: l, rhs: r }, ty_id, expr.span)
        }
        TypedExprKind::Binary { op, lhs, rhs } => {
            let l = lower_expr(mod_builder, fb, env, lhs)?;
            let r = lower_expr(mod_builder, fb, env, rhs)?;
            let kind = match op {
                TypedBinaryOp::Add => BinaryOp::Add,
                TypedBinaryOp::Sub => BinaryOp::Sub,
                TypedBinaryOp::Mul => BinaryOp::Mul,
                TypedBinaryOp::Div => BinaryOp::Div,
                TypedBinaryOp::EqMask => BinaryOp::EqMask,
            };
            fb.emit(
                Op::Binary {
                    kind,
                    lhs: l,
                    rhs: r,
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::Unary { op, input } => {
            let inp = lower_expr(mod_builder, fb, env, input)?;
            let kind = match op {
                TypedUnaryOp::Neg => UnaryOp::Neg,
                TypedUnaryOp::Exp => UnaryOp::Exp,
                TypedUnaryOp::Log => UnaryOp::Log,
                TypedUnaryOp::Rsqrt => UnaryOp::Rsqrt,
                TypedUnaryOp::Sin => UnaryOp::Sin,
                TypedUnaryOp::Cos => UnaryOp::Cos,
                TypedUnaryOp::Tanh => UnaryOp::Tanh,
                TypedUnaryOp::Relu => UnaryOp::Relu,
                TypedUnaryOp::Silu => UnaryOp::Silu,
                TypedUnaryOp::Gelu => UnaryOp::Gelu,
                TypedUnaryOp::GtZero => UnaryOp::GtZero,
            };
            fb.emit(Op::Unary { kind, input: inp }, ty_id, expr.span)
        }
        TypedExprKind::Reduce { kind, input, axis } => {
            let inp = lower_expr(mod_builder, fb, env, input)?;
            fb.emit(
                Op::Reduce {
                    kind: *kind,
                    input: inp,
                    axis: *axis,
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::Broadcast { input, target } => {
            let inp = lower_expr(mod_builder, fb, env, input)?;
            fb.emit(
                Op::Broadcast {
                    input: inp,
                    target: target.clone(),
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::Reshape { input, target } => {
            let inp = lower_expr(mod_builder, fb, env, input)?;
            fb.emit(
                Op::Reshape {
                    input: inp,
                    target: target.clone(),
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::Transpose { input, dim0, dim1 } => {
            let inp = lower_expr(mod_builder, fb, env, input)?;
            fb.emit(
                Op::Transpose {
                    input: inp,
                    dim0: *dim0,
                    dim1: *dim1,
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::Slice {
            input,
            axis,
            start,
            len,
        } => {
            let inp = lower_expr(mod_builder, fb, env, input)?;
            fb.emit(
                Op::Slice {
                    input: inp,
                    axis: *axis,
                    start: start.clone(),
                    len: len.clone(),
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::Concat { lhs, rhs, axis } => {
            let l = lower_expr(mod_builder, fb, env, lhs)?;
            let r = lower_expr(mod_builder, fb, env, rhs)?;
            fb.emit(
                Op::Concat {
                    lhs: l,
                    rhs: r,
                    axis: *axis,
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::Gather { src, indices, axis } => {
            let s = lower_expr(mod_builder, fb, env, src)?;
            let idx = lower_expr(mod_builder, fb, env, indices)?;
            fb.emit(
                Op::Gather {
                    src: s,
                    indices: idx,
                    axis: *axis,
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::ScatterAdd {
            dst,
            indices,
            src,
            axis,
        } => {
            let d = lower_expr(mod_builder, fb, env, dst)?;
            let idx = lower_expr(mod_builder, fb, env, indices)?;
            let s = lower_expr(mod_builder, fb, env, src)?;
            fb.emit(
                Op::ScatterAdd {
                    dst: d,
                    indices: idx,
                    src: s,
                    axis: *axis,
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::Cast { input, target } => {
            let inp = lower_expr(mod_builder, fb, env, input)?;
            fb.emit(
                Op::Cast {
                    input: inp,
                    target: *target,
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::UnpackT158 { input, target } => {
            let inp = lower_expr(mod_builder, fb, env, input)?;
            fb.emit(
                Op::UnpackT158 {
                    input: inp,
                    target: *target,
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::PackT158 { input, layout } => {
            let inp = lower_expr(mod_builder, fb, env, input)?;
            match layout {
                TernaryLayout::Radix3x5 => fb.emit(Op::PackT158 { input: inp }, ty_id, expr.span),
                TernaryLayout::TwoBitFast | TernaryLayout::BitcosSparse => fb.emit(
                    Op::PackT158Layout {
                        input: inp,
                        layout: *layout,
                    },
                    ty_id,
                    expr.span,
                ),
            }
        }
        TypedExprKind::UnpackSubByte { input, target } => {
            let inp = lower_expr(mod_builder, fb, env, input)?;
            fb.emit(
                Op::UnpackSubByte {
                    input: inp,
                    target: *target,
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::PackSubByte { input, target } => {
            let inp = lower_expr(mod_builder, fb, env, input)?;
            fb.emit(
                Op::PackSubByte {
                    input: inp,
                    target: *target,
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::RouteTopK { logits, top_k } => {
            let l = lower_expr(mod_builder, fb, env, logits)?;
            fb.emit(
                Op::RouteTopK {
                    logits: l,
                    top_k: *top_k,
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::JaggedGather { src, route } => {
            let s = lower_expr(mod_builder, fb, env, src)?;
            let r = lower_expr(mod_builder, fb, env, route)?;
            fb.emit(
                Op::JaggedGather {
                    src: s,
                    route: r,
                    weighted: false,
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::GroupedMatMul { lhs, rhs } => {
            let l = lower_expr(mod_builder, fb, env, lhs)?;
            let r = lower_expr(mod_builder, fb, env, rhs)?;
            fb.emit(Op::GroupedMatMul { lhs: l, rhs: r }, ty_id, expr.span)
        }
        TypedExprKind::JaggedScatterAdd { src, route } => {
            let s = lower_expr(mod_builder, fb, env, src)?;
            let r = lower_expr(mod_builder, fb, env, route)?;
            fb.emit(
                Op::JaggedScatterAdd {
                    src: s,
                    route: r,
                    weighted: true,
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::Collective {
            kind,
            input,
            axis,
            world_size,
        } => {
            let inp = lower_expr(mod_builder, fb, env, input)?;
            fb.emit(
                Op::Collective {
                    kind: *kind,
                    input: inp,
                    axis: *axis,
                    world_size: *world_size,
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::Fwht { input, block_size } => {
            let inp = lower_expr(mod_builder, fb, env, input)?;
            fb.emit(
                Op::Fwht {
                    input: inp,
                    block_size: *block_size,
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::Call {
            callee_index,
            callee_name: _,
            dim_args,
            args,
        } => {
            let callee = FuncId::from_index(*callee_index).ok_or_else(|| {
                IrBuildError::Internal(format!("callee index {callee_index} overflows FuncId"))
            })?;
            let mut arg_ids = Vec::with_capacity(args.len());
            for arg in args {
                arg_ids.push(lower_expr(mod_builder, fb, env, arg)?);
            }
            fb.emit(
                Op::Call {
                    callee,
                    dim_args: dim_args.clone(),
                    args: arg_ids,
                },
                ty_id,
                expr.span,
            )
        }
        TypedExprKind::ForLoop {
            iv,
            start,
            end,
            step,
            inits,
            body_stmts,
            yield_values,
        } => {
            let mut init_args = Vec::with_capacity(inits.len());
            let mut init_tys = Vec::with_capacity(inits.len());
            for (_, init_expr) in inits {
                let vid = lower_expr(mod_builder, fb, env, init_expr)?;
                let ValueType::Tensor(t) = &init_expr.ty else {
                    return Err(IrBuildError::Internal(
                        "for loop init must be a single Tensor".to_owned(),
                    ));
                };
                init_args.push(vid);
                init_tys.push(mod_builder.intern_type(t.clone())?);
            }

            let iter_params = fb.begin_loop(iv.clone(), &init_tys, expr.span)?;
            let mut body_env = env.clone();
            for ((name, _), &pvid) in inits.iter().zip(&iter_params) {
                body_env.insert(name.clone(), pvid);
            }
            for stmt in body_stmts {
                lower_stmt(mod_builder, fb, &mut body_env, stmt)?;
            }
            let mut yield_ids = Vec::with_capacity(yield_values.len());
            for yv in yield_values {
                yield_ids.push(lower_expr(mod_builder, fb, &body_env, yv)?);
            }
            fb.end_loop(
                LoopBounds {
                    start: start.clone(),
                    end: end.clone(),
                    step: step.clone(),
                },
                init_args,
                yield_ids,
                ty_id,
                expr.span,
            )
        }
    }
}
