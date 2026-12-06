use std::fmt::Write;

use strata_types::DimParam;

use crate::id::InstId;
use crate::ir::{ConstTensorData, Function, Module, Op, Terminator};

/// Format a `TensorIR` module deterministically into human-readable SSA text.
#[must_use]
pub fn print_module(module: &Module) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "module {{");
    for (_, func) in module.functions.iter() {
        print_function(module, func, &mut out);
    }
    let _ = writeln!(out, "}}");
    out
}

fn print_function(module: &Module, func: &Function, out: &mut String) {
    let dim_header = if func.dim_params.is_empty() {
        String::new()
    } else {
        let names = func
            .dim_params
            .iter()
            .map(|d| d.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        format!("<{names}>")
    };

    let params_str = func
        .params
        .iter()
        .map(|p| {
            let ty_str = fmt_type(module, p.ty, &func.dim_params);
            format!("{}: {ty_str}", p.value)
        })
        .collect::<Vec<_>>()
        .join(", ");

    let ret_str = fmt_type(module, func.ret_type, &func.dim_params);
    let prefix = if func.is_step_megakernel {
        "@step "
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "  {prefix}fn @{}{dim_header}({params_str}) -> {ret_str} {{",
        func.name
    );

    for (block_id, block) in func.blocks.iter() {
        let _ = writeln!(out, "  {block_id}:");
        print_inst_list(module, func, &block.insts, 4, out);
        match block.terminator {
            Terminator::Return(val) => {
                let ty_str = func.values.get(val).map_or_else(
                    || "<invalid-ty>".to_owned(),
                    |v| fmt_type(module, v.ty, &func.dim_params),
                );
                let _ = writeln!(out, "    ret {val} : {ty_str}");
            }
        }
    }

    let _ = writeln!(out, "  }}");
}

fn print_inst_list(
    module: &Module,
    func: &Function,
    inst_ids: &[InstId],
    indent: usize,
    out: &mut String,
) {
    let pad = " ".repeat(indent);
    for &inst_id in inst_ids {
        let Some(inst) = func.insts.get(inst_id) else {
            continue;
        };
        let res_ty = func.values.get(inst.result).map_or_else(
            || "<invalid-ty>".to_owned(),
            |v| fmt_type(module, v.ty, &func.dim_params),
        );
        if let Op::ForLoop {
            start,
            end,
            step,
            init_args,
            body,
        } = &inst.op
        {
            let inits = body
                .iter_params
                .iter()
                .zip(init_args)
                .map(|(p, a)| format!("{p} = {a}"))
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(
                out,
                "{pad}{} = for {} in {}..{} step {} init({inits}) -> {res_ty} {{",
                inst.result,
                body.iv,
                start.format_with(&func.dim_params),
                end.format_with(&func.dim_params),
                step.format_with(&func.dim_params)
            );
            print_inst_list(module, func, &body.insts, indent + 2, out);
            let yields = body
                .yield_values
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(out, "{pad}  yield {yields}");
            let _ = writeln!(out, "{pad}}}");
        } else {
            let rhs = fmt_op(module, func, &inst.op);
            let _ = writeln!(out, "{pad}{} = {rhs} : {res_ty}", inst.result);
        }
    }
}

fn fmt_type(module: &Module, ty_id: crate::id::TypeId, dim_params: &[DimParam]) -> String {
    module.types.get(ty_id).map_or_else(
        || format!("<missing {ty_id}>"),
        |t| t.format_with(dim_params),
    )
}

fn fmt_op(module: &Module, func: &Function, op: &Op) -> String {
    match op {
        Op::ConstTensor { data } => match data {
            ConstTensorData::F32(vals) => {
                let elems = vals
                    .iter()
                    .map(|v| format!("{v}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("const_tensor [{elems}]")
            }
            ConstTensorData::Bf16(vals) => {
                let elems = vals
                    .iter()
                    .map(|v| format!("{}", v.to_f32()))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("const_tensor [{elems}]")
            }
            ConstTensorData::Fp8E4m3(vals) => {
                let elems = vals
                    .iter()
                    .map(|v| format!("{}", v.to_f32()))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("const_tensor_fp8_e4m3 [{elems}]")
            }
            ConstTensorData::Fp8E5m2(vals) => {
                let elems = vals
                    .iter()
                    .map(|v| format!("{}", v.to_f32()))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("const_tensor_fp8_e5m2 [{elems}]")
            }
            ConstTensorData::T1_58(packed) => match packed.unpack() {
                Ok(trits) => {
                    let elems = trits
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("const_tensor_t158({}B) [{elems}]", packed.byte_len())
                }
                Err(_) => format!("const_tensor_t158({}B) <invalid>", packed.byte_len()),
            },
            ConstTensorData::U2(packed) => {
                let elems = packed
                    .unpack()
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("const_tensor_u2({}B) [{elems}]", packed.byte_len())
            }
            ConstTensorData::Fp4(packed) => {
                let elems = packed
                    .unpack_f32()
                    .iter()
                    .map(|v| format!("{v}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("const_tensor_fp4({}B) [{elems}]", packed.byte_len())
            }
            ConstTensorData::I32(vals) => {
                let elems = vals
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("const_tensor_i32 [{elems}]")
            }
        },
        Op::Fill { scalar } => format!("fill {scalar}"),
        Op::MoveTier { src, from, to } => format!("move_tier {from}->{to} {src}"),
        Op::MatMul { lhs, rhs } => format!("matmul {lhs}, {rhs}"),
        Op::Binary { kind, lhs, rhs } => format!("{kind} {lhs}, {rhs}"),
        Op::Unary { kind, input } => format!("{kind} {input}"),
        Op::Reduce { kind, input, axis } => format!("{kind} {input}, axis={axis}"),
        Op::Broadcast { input, target } => {
            format!(
                "broadcast<{}> {input}",
                target.format_with(&func.dim_params)
            )
        }
        Op::Reshape { input, target } => {
            format!("reshape<{}> {input}", target.format_with(&func.dim_params))
        }
        Op::Transpose { input, dim0, dim1 } => {
            if (*dim0, *dim1) == (0, 1) {
                format!("transpose {input}")
            } else {
                format!("transpose {input}, {dim0}, {dim1}")
            }
        }
        Op::Slice {
            input,
            axis,
            start,
            len,
        } => format!(
            "slice {input}, axis={axis}, start={start}, len={}",
            len.format_with(&func.dim_params)
        ),
        Op::Concat { lhs, rhs, axis } => format!("concat {lhs}, {rhs}, axis={axis}"),
        Op::Gather { src, indices, axis } => format!("gather {src}, {indices}, axis={axis}"),
        Op::ScatterAdd {
            dst,
            indices,
            src,
            axis,
        } => format!("scatter_add {dst}, {indices}, {src}, axis={axis}"),
        Op::Cast { input, target } => format!("cast<{target}> {input}"),
        Op::UnpackT158 { input, target } => format!("unpack_t158<{target}> {input}"),
        Op::PackT158 { input } => format!("pack_t158 {input}"),
        Op::PackT158Layout { input, layout } => format!("pack_t158.{layout} {input}"),
        Op::UnpackSubByte { input, target } => format!("unpack_subbyte<{target}> {input}"),
        Op::PackSubByte { input, target } => format!("pack_subbyte<{target}> {input}"),
        Op::RouteTopK { logits, top_k } => format!("route_topk {logits}, k={top_k}"),
        Op::JaggedGather {
            src,
            route,
            weighted,
        } => {
            if *weighted {
                format!("jagged_gather.weighted {src}, {route}")
            } else {
                format!("jagged_gather {src}, {route}")
            }
        }
        Op::GroupedMatMul { lhs, rhs } => format!("grouped_matmul {lhs}, {rhs}"),
        Op::GroupedMatMulGradW { lhs, grad_out } => {
            format!("grouped_matmul_grad_w {lhs}, {grad_out}")
        }
        Op::JaggedScatterAdd {
            src,
            route,
            weighted,
        } => {
            if *weighted {
                format!("jagged_scatter_add {src}, {route}")
            } else {
                format!("jagged_scatter_add.unweighted {src}, {route}")
            }
        }
        Op::RouteTopKGrad {
            routed_out,
            grad_y,
            route,
        } => format!("route_topk_grad {routed_out}, {grad_y}, {route}"),
        Op::JaggedFill { like, scalar } => format!("jagged_fill {like}, {scalar}"),
        Op::Collective {
            kind,
            input,
            axis,
            world_size,
        } => match kind {
            strata_types::CollectiveOp::AllReduce => {
                format!("all_reduce {input}, world_size={world_size}")
            }
            strata_types::CollectiveOp::ReduceScatter
            | strata_types::CollectiveOp::AllGather
            | strata_types::CollectiveOp::AllToAll => {
                format!("{kind} {input}, axis={axis}, world_size={world_size}")
            }
        },
        Op::Fwht { input, block_size } => format!("fwht {input}, block_size={block_size}"),
        Op::MakeTuple { elements } => {
            let list = elements
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            format!("make_tuple ({list})")
        }
        Op::TupleGet { tuple, index } => format!("tuple_get {tuple}.{index}"),
        Op::ForLoop { .. } => "for".to_owned(),
        Op::Call {
            callee,
            dim_args,
            args,
        } => {
            let callee_name = module
                .functions
                .get(*callee)
                .map_or("<unknown>", |f| f.name.as_str());
            let dims = if dim_args.is_empty() {
                String::new()
            } else {
                let inner = dim_args
                    .iter()
                    .map(|d| d.format_with(&func.dim_params))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("<{inner}>")
            };
            let arg_list = args
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            format!("call @{callee_name}{dims}({arg_list})")
        }
    }
}
