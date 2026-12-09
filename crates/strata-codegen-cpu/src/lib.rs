pub mod error;
pub mod f64_oracle;
pub mod genesis_ops;
pub mod interp;
mod layout_ops;
pub mod moe_ops;
pub mod ops;
pub mod simd_kernels;
pub mod tile_interp;
pub mod value;

pub use error::CpuExecError;
pub use f64_oracle::{run_function_f64, run_function_f64_inputs};
pub use genesis_ops::{
    TttLivingStepOutput, eval_invented_opt_step_cpu, eval_lut_vq_matmul_cpu,
    eval_procedural_gemm_cpu, eval_ttt_living_step_cpu,
};
pub use interp::{run_function, run_function_value, run_main};
pub use tile_interp::run_tile_kernel;
pub use value::{JaggedValue, RuntimeValue, TensorData, TensorValue};

#[cfg(test)]
mod tests {
    use strata_ir::lower_program;
    use strata_syntax::parse;
    use strata_types::{DType, MemoryTier, check_program};

    use crate::interp::run_main;

    #[test]
    fn executes_f32_matmul_bias_relu_with_exact_parity() {
        let src = r#"
            fn main() -> Tensor<f32, [2, 2], HBM> {
                let a = tensor<f32, [2, 3], HBM>([1.0, -2.0, 3.0, -1.0, 4.0, 0.5]);
                let b = tensor<f32, [3, 2], HBM>([0.5, 1.0, 2.0, -1.0, -1.5, 0.5]);
                let bias = tensor<f32, [2, 2], HBM>([0.25, -0.5, 1.0, 0.0]);

                let ar = load_reg(load_sram(a));
                let br = load_reg(load_sram(b));
                let bias_r = load_reg(load_sram(bias));

                let y = relu(ar @ br + bias_r);
                return store_hbm(store_sram(y));
            }
        "#;
        let ast = parse(src).expect("parse");
        let typed = check_program(&ast).expect("typecheck");
        let module = lower_program(&typed).expect("lower");
        let out = run_main(&module).expect("run");

        assert_eq!(out.dtype(), DType::F32);
        assert_eq!(out.shape, vec![2, 2]);
        assert_eq!(out.tier, MemoryTier::Hbm);

        // Reference math:
        // A*B = [
        //   [1*0.5 + (-2)*2 + 3*(-1.5),  1*1 + (-2)*(-1) + 3*0.5],
        //   [(-1)*0.5 + 4*2 + 0.5*(-1.5), (-1)*1 + 4*(-1) + 0.5*0.5]
        // ] = [[-8.0, 4.5], [6.75, -4.75]]
        // + bias = [[-7.75, 4.0], [7.75, -4.75]]
        // relu   = [[0.0, 4.0], [7.75, 0.0]]
        let got = out.to_f32_vec().expect("to_f32");
        let expected = [0.0_f32, 4.0, 7.75, 0.0];
        for (g, e) in got.iter().zip(expected) {
            assert!((g - e).abs() <= 1e-5, "got {g}, expected {e}");
        }
    }

    #[test]
    fn executes_bf16_matmul_silu_within_bf16_oracle_tolerance() {
        let src = r#"
            fn main() -> Tensor<bf16, [2, 2], HBM> {
                let a = tensor<bf16, [2, 2], HBM>([1.5, -0.5, 2.0, 1.0]);
                let b = tensor<bf16, [2, 2], HBM>([0.5, 1.0, -1.0, 0.25]);
                let ar = load_reg(load_sram(a));
                let br = load_reg(load_sram(b));
                let y = silu(matmul(ar, br));
                return store_hbm(store_sram(y));
            }
        "#;
        let ast = parse(src).expect("parse");
        let typed = check_program(&ast).expect("typecheck");
        let module = lower_program(&typed).expect("lower");
        let out = run_main(&module).expect("run");

        assert_eq!(out.dtype(), DType::Bf16);
        assert_eq!(out.storage_bytes(), 8);

        // Reference f32:
        // A*B = [[1.5*0.5 + (-0.5)*(-1.0), 1.5*1.0 + (-0.5)*0.25],
        //        [2.0*0.5 + 1.0*(-1.0),    2.0*1.0 + 1.0*0.25]]
        //     = [[1.25, 1.375], [0.0, 2.25]]
        let raw = [1.25_f32, 1.375, 0.0, 2.25];
        let expected: Vec<f32> = raw.iter().map(|&x| x / (1.0 + (-x).exp())).collect();
        let got = out.to_f32_vec().expect("to_f32");
        for (g, e) in got.iter().zip(expected) {
            assert!(
                (g - e).abs() <= 1e-2,
                "bf16 parity failed: got {g}, expected {e}"
            );
        }
    }

    #[test]
    fn executes_t158_packed_weights_unpack_and_matmul() {
        let src = r#"
            fn ternary_linear<M, K, N>(
                x_hbm: Tensor<f32, [M, K], HBM>,
                w_hbm: Tensor<t1.58, [K, N], HBM>,
            ) -> Tensor<f32, [M, N], HBM> {
                let x_reg = load_reg(load_sram(x_hbm));
                let w_packed_reg = load_reg(load_sram(w_hbm));
                let w_f32_reg = unpack<f32>(w_packed_reg);
                let out_reg = matmul(x_reg, w_f32_reg);
                return store_hbm(store_sram(out_reg));
            }

            fn main() -> Tensor<f32, [2, 2], HBM> {
                let x = tensor<f32, [2, 3], HBM>([2.0, 3.0, 5.0, -1.0, 4.0, 2.0]);
                let w = tensor<t1.58, [3, 2], HBM>([1, -1, 0, 1, -1, 1]);
                return ternary_linear(x, w);
            }
        "#;
        let ast = parse(src).expect("parse");
        let typed = check_program(&ast).expect("typecheck");
        let module = lower_program(&typed).expect("lower");
        let out = run_main(&module).expect("run");

        // W = [[1, -1], [0, 1], [-1, 1]]
        // X*W = [[2*1 + 3*0 + 5*(-1), 2*(-1) + 3*1 + 5*1],
        //        [-1*1 + 4*0 + 2*(-1), -1*(-1) + 4*1 + 2*1]]
        //     = [[-3.0, 6.0], [-3.0, 7.0]]
        let got = out.to_f32_vec().expect("to_f32");
        assert_eq!(got, vec![-3.0, 6.0, -3.0, 7.0]);
    }

    #[test]
    fn executes_gelu_transpose_pack_and_direct_generic_entry() {
        let src = r#"
            fn transposed_gelu<M, N>(x: Tensor<f32, [M, N], HBM>) -> Tensor<f32, [N, M], HBM> {
                let r = load_reg(load_sram(x));
                let t = transpose(r);
                let g = gelu(t);
                return store_hbm(store_sram(g));
            }
        "#;
        let ast = parse(src).expect("parse");
        let typed = check_program(&ast).expect("typecheck");
        let module = lower_program(&typed).expect("lower");

        let input = crate::value::TensorValue {
            shape: vec![2, 3],
            tier: MemoryTier::Hbm,
            data: crate::value::TensorData::F32(vec![-1.0, 0.0, 1.0, 2.0, -2.0, 0.5]),
        };
        let out = crate::interp::run_function(&module, "transposed_gelu", &[input])
            .expect("generic function must execute with concrete arg");
        assert_eq!(out.shape, vec![3, 2]);
        assert_eq!(out.tier, MemoryTier::Hbm);

        let transposed = [-1.0_f32, 2.0, 0.0, -2.0, 1.0, 0.5];
        let got = out.to_f32_vec().expect("to_f32");
        for (g, x) in got.iter().zip(transposed) {
            let expected = 0.5 * x * (1.0 + (0.797_884_6_f32 * (x + 0.044_715 * x * x * x)).tanh());
            assert!((g - expected).abs() <= 1e-5, "got {g}, expected {expected}");
        }
    }
}
