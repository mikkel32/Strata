pub mod builder;
pub mod fuzz;
pub mod fuzz_tc;
pub mod id;
pub mod ir;
pub mod lower;
pub mod printer;
pub mod sched;
pub mod tile;
pub mod tile_verify;
pub mod verify;

pub use builder::{FunctionBuilder, IrBuildError, LoopBounds, ModuleBuilder};
pub use fuzz::{FuzzProgram, generate_fuzz_program};
pub use fuzz_tc::generate_tc_fuzz_program;
pub use id::{Arena, ArenaId, ArenaOverflowError, BlockId, FuncId, InstId, TypeId, ValueId};
pub use ir::{
    BasicBlock, BinaryOp, ConstTensorData, FuncParam, Function, Inst, LoopBody, Module, Op,
    Terminator, UnaryOp, ValueDef, ValueOrigin,
};
pub use lower::lower_program;
pub use printer::print_module;
pub use sched::{
    SchedKernel, SchedModule, SchedOp, SchedVerifyError, StageKind, SyncKind, WorkQueueTile,
    print_sched_module, verify_sched_module,
};
pub use strata_types::CollectiveOp;
pub use tile::{
    EpilogueOp, JaggedDispatchPlan, JaggedWorkTile, RegTile, SramRingBuffer, TileBufId, TileKernel,
    TileModule, TileOp, TileParam, TileRegId, TileSchedule, print_tile_module,
    schedule_jagged_work_tiles,
};
pub use tile_verify::{TileVerifyError, verify_jagged_dispatch_plan, verify_tile_module};
pub use verify::{VerifyError, verify};

#[cfg(test)]
mod tests {
    use strata_syntax::{Span, parse};
    use strata_types::{DType, DimExpr, MemoryTier, Shape, TensorType, check_program};

    use crate::builder::{FunctionBuilder, ModuleBuilder};
    use crate::id::{Arena, BlockId, ValueId};
    use crate::ir::{BasicBlock, Function, Inst, Module, Op, Terminator, ValueDef, ValueOrigin};
    use crate::lower::lower_program;
    use crate::verify::verify;

    #[test]
    fn lowers_and_verifies_valid_matmul_program() {
        let src = r#"
            fn f<M, K, N>(
                a: Tensor<f32, [M, K], HBM>,
                b: Tensor<f32, [K, N], HBM>,
            ) -> Tensor<f32, [M, N], HBM> {
                let ar = load_reg(load_sram(a));
                let br = load_reg(load_sram(b));
                let c = relu(matmul(ar, br));
                return store_hbm(store_sram(c));
            }
        "#;
        let ast = parse(src).expect("must parse");
        let typed = check_program(&ast).expect("must typecheck");
        let module = lower_program(&typed).expect("must lower and pass verifier");
        assert!(verify(&module).is_ok());
    }

    #[test]
    fn verifier_rejects_illegal_hbm_to_reg_move_tier() {
        let mut mb = ModuleBuilder::new();
        let ty_hbm = mb
            .intern_type(TensorType::new(
                DType::F32,
                Shape::new(vec![DimExpr::constant(2), DimExpr::constant(2)]),
                MemoryTier::Hbm,
            ))
            .expect("intern");
        let ty_reg = mb
            .intern_type(TensorType::new(
                DType::F32,
                Shape::new(vec![DimExpr::constant(2), DimExpr::constant(2)]),
                MemoryTier::Reg,
            ))
            .expect("intern");
        let mut fb = FunctionBuilder::new("bad_move", vec![], ty_reg, Span::default());
        let p0 = fb.add_param("x", ty_hbm, Span::default()).expect("param");
        let v1 = fb
            .emit(
                Op::MoveTier {
                    src: p0,
                    from: MemoryTier::Hbm,
                    to: MemoryTier::Reg,
                },
                ty_reg,
                Span::default(),
            )
            .expect("emit");
        let func = fb.finish(v1).expect("finish fn");
        mb.add_function(func).expect("add fn");

        let err = mb
            .finish()
            .expect_err("illegal HBM->REG move must fail verification");
        assert!(err.to_string().contains("non-adjacent tier transfer"));
    }

    #[test]
    fn verifier_rejects_matmul_shape_mismatch_and_t158_compute() {
        let mut mb = ModuleBuilder::new();
        let ty_a = mb
            .intern_type(TensorType::new(
                DType::T1_58,
                Shape::new(vec![DimExpr::constant(2), DimExpr::constant(3)]),
                MemoryTier::Reg,
            ))
            .expect("intern");
        let ty_b = mb
            .intern_type(TensorType::new(
                DType::T1_58,
                Shape::new(vec![DimExpr::constant(4), DimExpr::constant(2)]),
                MemoryTier::Reg,
            ))
            .expect("intern");
        let ty_c = mb
            .intern_type(TensorType::new(
                DType::T1_58,
                Shape::new(vec![DimExpr::constant(2), DimExpr::constant(2)]),
                MemoryTier::Reg,
            ))
            .expect("intern");
        let mut fb = FunctionBuilder::new("bad_mm", vec![], ty_c, Span::default());
        let pa = fb.add_param("a", ty_a, Span::default()).expect("p");
        let pb = fb.add_param("b", ty_b, Span::default()).expect("p");
        let v = fb
            .emit(Op::MatMul { lhs: pa, rhs: pb }, ty_c, Span::default())
            .expect("emit");
        let func = fb.finish(v).expect("finish");
        mb.add_function(func).expect("add");

        let err = mb.finish().expect_err("bad matmul must fail verification");
        let msg = err.to_string();
        assert!(msg.contains("not compute-capable"));
        assert!(msg.contains("matmul shape invariant violated"));
    }

    #[test]
    fn verifier_rejects_ssa_use_before_def() {
        let mut types = Arena::new();
        let ty = types
            .push(strata_types::ValueType::Tensor(TensorType::new(
                DType::F32,
                Shape::new(vec![DimExpr::constant(2)]),
                MemoryTier::Reg,
            )))
            .expect("ty");
        let mut values = Arena::new();
        let mut insts = Arena::new();
        let v0 = values
            .push(ValueDef {
                ty,
                origin: ValueOrigin::Inst(crate::id::InstId(0)),
                span: Span::default(),
            })
            .expect("v0");
        // Instruction 0 illegally uses %v1 before %v1 is defined.
        let i0 = insts
            .push(Inst {
                result: v0,
                op: Op::Unary {
                    kind: crate::ir::UnaryOp::Relu,
                    input: ValueId(1),
                },
                span: Span::default(),
            })
            .expect("i0");
        let mut blocks: Arena<BlockId, BasicBlock> = Arena::new();
        blocks
            .push(BasicBlock {
                insts: vec![i0],
                terminator: Terminator::Return(v0),
            })
            .expect("bb");
        let mut functions = Arena::new();
        functions
            .push(Function {
                name: "bad_ssa".to_owned(),
                is_step_megakernel: false,
                vram_cap_bytes: None,
                span: Span::default(),
                dim_params: vec![],
                params: vec![],
                ret_type: ty,
                values,
                insts,
                blocks,
            })
            .expect("fn");
        let module = Module { types, functions };
        let errs = verify(&module).expect_err("use-before-def must fail verification");
        assert!(errs[0].message.contains("def-before-use"));
    }

    #[test]
    fn verifier_rejects_mismatched_return_type_and_const_len() {
        let mut mb = ModuleBuilder::new();
        let ty_2x2 = mb
            .intern_type(TensorType::new(
                DType::F32,
                Shape::new(vec![DimExpr::constant(2), DimExpr::constant(2)]),
                MemoryTier::Reg,
            ))
            .expect("intern");
        let ty_2x2_hbm = mb
            .intern_type(TensorType::new(
                DType::F32,
                Shape::new(vec![DimExpr::constant(2), DimExpr::constant(2)]),
                MemoryTier::Hbm,
            ))
            .expect("intern");
        let mut fb = FunctionBuilder::new("bad_ret_and_const", vec![], ty_2x2_hbm, Span::default());
        // Only 3 floats for a [2, 2] tensor (needs 4) AND returned in REG instead of HBM.
        let v0 = fb
            .emit(
                Op::ConstTensor {
                    data: crate::ir::ConstTensorData::F32(vec![1.0, 2.0, 3.0]),
                },
                ty_2x2,
                Span::default(),
            )
            .expect("emit");
        let func = fb.finish(v0).expect("finish");
        mb.add_function(func).expect("add");

        let err = mb
            .finish()
            .expect_err("bad const length and return tier must fail verification");
        let msg = err.to_string();
        assert!(msg.contains("element count 3 does not match shape `[2, 2]` (4)"));
        assert!(msg.contains("function expects `Tensor<f32, [2, 2], HBM>`"));
    }

    #[test]
    fn warp_balanced_jagged_dispatch_plan_skips_empty_experts_and_balances_warps() {
        let counts = [128_u32, 0, 5, 37, 0, 19];
        let plan = crate::schedule_jagged_work_tiles(&counts, 64, 16, 32, 4);
        assert!(
            crate::verify_jagged_dispatch_plan(&plan, &counts, 64).is_ok(),
            "jagged dispatch plan must pass verifier"
        );
        assert_eq!(plan.active_experts, 4);
        assert!(
            plan.tiles
                .iter()
                .all(|t| t.expert_id != 1 && t.expert_id != 4),
            "empty experts must generate zero tiles"
        );
        // LPT bin-packing guarantees imbalance <= max single tile size (16).
        assert!(
            plan.max_warp_load - plan.min_warp_load <= 16,
            "warp load imbalance too large: max={} min={}",
            plan.max_warp_load,
            plan.min_warp_load
        );
    }
}
