use std::collections::HashMap;

use strata_types::{
    TypedBinaryOp, TypedConstData, TypedExpr, TypedExprKind, TypedFunction, TypedProgram,
    TypedUnaryOp,
};

use crate::builder::{FunctionBuilder, IrBuildError, ModuleBuilder};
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
    let ret_ty = mod_builder.intern_type(func.signature.ret_type.clone())?;
    let mut fb = FunctionBuilder::new(
        func.signature.name.clone(),
        func.signature.dim_params.clone(),
        ret_ty,
        func.signature.span,
    );
    let mut env: HashMap<String, ValueId> = HashMap::new();

    for param in &func.signature.params {
        let ty_id = mod_builder.intern_type(param.ty.clone())?;
        let vid = fb.add_param(param.name.clone(), ty_id, param.span)?;
        env.insert(param.name.clone(), vid);
    }

    for stmt in &func.stmts {
        let vid = lower_expr(mod_builder, &mut fb, &env, &stmt.value)?;
        env.insert(stmt.name.clone(), vid);
    }

    let ret_val = lower_expr(mod_builder, &mut fb, &env, &func.return_expr)?;
    fb.finish(ret_val)
}

fn lower_expr(
    mod_builder: &mut ModuleBuilder,
    fb: &mut FunctionBuilder,
    env: &HashMap<String, ValueId>,
    expr: &TypedExpr,
) -> Result<ValueId, IrBuildError> {
    let ty_id = mod_builder.intern_type(expr.ty.clone())?;
    match &expr.kind {
        TypedExprKind::Var(name) => env.get(name).copied().ok_or_else(|| {
            IrBuildError::Internal(format!("unbound variable `{name}` during lowering"))
        }),
        TypedExprKind::ConstTensor(data) => {
            let ir_data = match data {
                TypedConstData::F32(v) => ConstTensorData::F32(v.clone()),
                TypedConstData::Bf16(v) => ConstTensorData::Bf16(v.clone()),
                TypedConstData::T1_58(p) => ConstTensorData::T1_58(p.clone()),
            };
            fb.emit(Op::ConstTensor { data: ir_data }, ty_id, expr.span)
        }
        TypedExprKind::Fill(scalar) => fb.emit(Op::Fill { scalar: *scalar }, ty_id, expr.span),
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
                TypedUnaryOp::Relu => UnaryOp::Relu,
                TypedUnaryOp::Silu => UnaryOp::Silu,
                TypedUnaryOp::Gelu => UnaryOp::Gelu,
            };
            fb.emit(Op::Unary { kind, input: inp }, ty_id, expr.span)
        }
        TypedExprKind::Transpose { input } => {
            let inp = lower_expr(mod_builder, fb, env, input)?;
            fb.emit(Op::Transpose { input: inp }, ty_id, expr.span)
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
        TypedExprKind::PackT158 { input } => {
            let inp = lower_expr(mod_builder, fb, env, input)?;
            fb.emit(Op::PackT158 { input: inp }, ty_id, expr.span)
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
    }
}
