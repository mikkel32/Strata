use std::fmt::Write;

use strata_types::DimParam;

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
    let _ = writeln!(
        out,
        "  fn @{}{dim_header}({params_str}) -> {ret_str} {{",
        func.name
    );

    for (block_id, block) in func.blocks.iter() {
        let _ = writeln!(out, "  {block_id}:");
        for &inst_id in &block.insts {
            if let Some(inst) = func.insts.get(inst_id) {
                let res_ty = func.values.get(inst.result).map_or_else(
                    || "<invalid-ty>".to_owned(),
                    |v| fmt_type(module, v.ty, &func.dim_params),
                );
                let rhs = fmt_op(module, func, &inst.op);
                let _ = writeln!(out, "    {} = {rhs} : {res_ty}", inst.result);
            }
        }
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
        },
        Op::Fill { scalar } => format!("fill {scalar}"),
        Op::MoveTier { src, from, to } => format!("move_tier {from}->{to} {src}"),
        Op::MatMul { lhs, rhs } => format!("matmul {lhs}, {rhs}"),
        Op::Binary { kind, lhs, rhs } => format!("{kind} {lhs}, {rhs}"),
        Op::Unary { kind, input } => format!("{kind} {input}"),
        Op::Transpose { input } => format!("transpose {input}"),
        Op::Cast { input, target } => format!("cast<{target}> {input}"),
        Op::UnpackT158 { input, target } => format!("unpack_t158<{target}> {input}"),
        Op::PackT158 { input } => format!("pack_t158 {input}"),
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
