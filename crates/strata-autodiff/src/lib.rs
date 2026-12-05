pub mod error;
pub mod remat;
pub mod trace;
pub mod vjp;
mod vjp_ops;

pub use error::AutodiffError;
pub use remat::{RematPlan, SavedTensorInfo, simulate_saved_activation_hbm};
pub use vjp::{GradConfig, GradReport, differentiate};

#[cfg(test)]
mod tests {
    use strata_codegen_cpu::{
        TensorData, TensorValue, run_function_f64_inputs, run_function_value,
    };
    use strata_ir::{lower_program, verify};
    use strata_syntax::parse;
    use strata_types::{MemoryTier, check_program};

    use crate::{GradConfig, differentiate};

    fn compile(src: &str) -> strata_ir::Module {
        let ast = parse(src).expect("parse");
        let typed = check_program(&ast).expect("typecheck");
        lower_program(&typed).expect("lower")
    }

    fn tensor_f32(shape: Vec<usize>, tier: MemoryTier, vals: Vec<f32>) -> TensorValue {
        TensorValue {
            shape,
            tier,
            data: TensorData::F32(vals),
        }
    }

    /// Central finite-difference check in `f64` against Strata's symbolic `TensorIR` VJP gradient,
    /// verifying relative error `<= 1e-4`.
    fn assert_finite_diff_matches(
        src: &str,
        fn_name: &str,
        inputs: &[TensorValue],
        wrt_indices: &[usize],
        eps: f64,
    ) {
        let fwd_mod = compile(src);
        let cfg = GradConfig::for_fn(fn_name).with_wrt(wrt_indices.to_vec());
        let (grad_mod, report) = differentiate(&fwd_mod, &cfg).expect("differentiate");
        assert!(verify(&grad_mod).is_ok());

        let out_val = run_function_value(&grad_mod, &report.grad_fn_name, inputs)
            .expect("execute value-and-grad");
        let tuple = out_val.as_tuple().expect("value-and-grad returns tuple");
        assert_eq!(tuple.len(), 1 + wrt_indices.len());

        let shapes: Vec<Vec<usize>> = inputs.iter().map(|t| t.shape.clone()).collect();
        let base_bufs: Vec<Result<Vec<f64>, Vec<i32>>> = inputs
            .iter()
            .map(|t| match &t.data {
                TensorData::I32(v) => Err(v.clone()),
                _ => Ok(t
                    .to_f32_vec()
                    .expect("f32")
                    .into_iter()
                    .map(f64::from)
                    .collect()),
            })
            .collect();

        for (slot, &param_idx) in wrt_indices.iter().enumerate() {
            let analytic = tuple[1 + slot].to_f32_vec().expect("analytic grad f32");
            let base = base_bufs[param_idx].as_ref().expect("float param");
            assert_eq!(analytic.len(), base.len());

            for elem_idx in 0..base.len() {
                let mut plus_bufs = base_bufs.clone();
                let mut minus_bufs = base_bufs.clone();

                let mut plus_vals = base.clone();
                plus_vals[elem_idx] += eps;
                let mut minus_vals = base.clone();
                minus_vals[elem_idx] -= eps;

                plus_bufs[param_idx] = Ok(plus_vals);
                minus_bufs[param_idx] = Ok(minus_vals);

                let f_plus = run_function_f64_inputs(&fwd_mod, fn_name, &shapes, &plus_bufs)
                    .expect("f_plus")[0];
                let f_minus = run_function_f64_inputs(&fwd_mod, fn_name, &shapes, &minus_bufs)
                    .expect("f_minus")[0];
                let numeric = (f_plus - f_minus) / (2.0 * eps);
                let got = f64::from(analytic[elem_idx]);
                let denom = numeric.abs().max(got.abs()).max(1e-3);
                let rel_err = (got - numeric).abs() / denom;
                assert!(
                    rel_err <= 1e-4,
                    "finite-diff mismatch in `{fn_name}` param {param_idx}[{elem_idx}]: analytic={got}, numeric={numeric}, rel_err={rel_err}"
                );
            }
        }
    }

    #[test]
    fn finite_diff_all_elementwise_ops() {
        let src = r#"
            fn elem_loss(
                x_hbm: Tensor<f32, [2, 3], HBM>,
                y_hbm: Tensor<f32, [2, 3], HBM>,
            ) -> Tensor<f32, [1, 1], HBM> {
                let x = load_reg(load_sram(x_hbm));
                let y = load_reg(load_sram(y_hbm));
                let pos = add(mul(x, x), fill<f32, [2, 3], REG>(0.75));
                let a = sub(exp(mul(x, fill<f32, [2, 3], REG>(0.2))), log(pos));
                let b = div(add(sin(x), cos(y)), add(rsqrt(pos), fill<f32, [2, 3], REG>(1.5)));
                let c = add(silu(a), add(gelu(b), relu(neg(y))));
                let s0 = reduce_sum(c, 0);
                let s1 = reduce_sum(s0, 1);
                return store_hbm(store_sram(s1));
            }
        "#;
        let x = tensor_f32(
            vec![2, 3],
            MemoryTier::Hbm,
            vec![0.4, -0.3, 0.8, -0.6, 0.2, 0.5],
        );
        let y = tensor_f32(
            vec![2, 3],
            MemoryTier::Hbm,
            vec![-0.5, 0.7, -0.2, 0.9, -0.8, 0.3],
        );
        assert_finite_diff_matches(src, "elem_loss", &[x, y], &[0, 1], 1e-6);
    }

    #[test]
    fn finite_diff_reductions_broadcast_reshape_transpose_slice_concat() {
        let src = r#"
            fn layout_loss(
                a_hbm: Tensor<f32, [2, 4], HBM>,
                b_hbm: Tensor<f32, [2, 2], HBM>,
            ) -> Tensor<f32, [1, 1], HBM> {
                let a = load_reg(load_sram(a_hbm));
                let b = load_reg(load_sram(b_hbm));
                let s = slice(a, 1, 1, 2);
                let cat = concat(s, b, 1);
                let r = reshape<[4, 2]>(cat);
                let t = transpose(r);
                let mean = reduce_mean(t, 1);
                let centered = sub(t, broadcast<[2, 4]>(mean));
                let mx = reduce_max(mul(centered, centered), 1);
                let out = reduce_sum(mx, 0);
                return store_hbm(store_sram(out));
            }
        "#;
        let a = tensor_f32(
            vec![2, 4],
            MemoryTier::Hbm,
            vec![0.3, 1.4, -0.7, 0.4, -0.5, 0.2, 1.5, -0.9],
        );
        let b = tensor_f32(vec![2, 2], MemoryTier::Hbm, vec![0.8, -1.1, 0.6, 0.1]);
        assert_finite_diff_matches(src, "layout_loss", &[a, b], &[0, 1], 1e-6);
    }

    #[test]
    fn finite_diff_gather_scatter_add_and_bounded_for_loop() {
        let src = r#"
            fn loop_gather_loss(
                table_hbm: Tensor<f32, [4, 2], HBM>,
                idx_hbm: Tensor<i32, [3], HBM>,
                w_hbm: Tensor<f32, [2, 2], HBM>,
            ) -> Tensor<f32, [1, 1], HBM> {
                let table = load_reg(load_sram(table_hbm));
                let idx = load_reg(load_sram(idx_hbm));
                let w = load_reg(load_sram(w_hbm));

                let gathered = gather(table, idx, 0);
                let scattered = scatter_add(fill<f32, [4, 2], REG>(0.0), idx, gathered, 0);

                // Bounded for loop accumulating residual projections (DAG fan-out + loop VJP).
                let final_h = for step_i in 0..3 init(h = scattered) {
                    let proj = silu(matmul(h, w));
                    let next = add(h, mul(proj, fill<f32, [4, 2], REG>(0.25)));
                    yield next;
                };
                let sq = mul(final_h, final_h);
                let out = reduce_sum(reduce_sum(sq, 0), 1);
                return store_hbm(store_sram(out));
            }
        "#;
        let table = tensor_f32(
            vec![4, 2],
            MemoryTier::Hbm,
            vec![0.2, -0.4, 0.6, 0.1, -0.3, 0.8, 0.5, -0.2],
        );
        let idx = TensorValue {
            shape: vec![3],
            tier: MemoryTier::Hbm,
            data: TensorData::I32(vec![2, 0, 2]),
        };
        let w = tensor_f32(vec![2, 2], MemoryTier::Hbm, vec![0.3, -0.2, 0.4, 0.5]);
        assert_finite_diff_matches(src, "loop_gather_loss", &[table, idx, w], &[0, 2], 1e-6);
    }

    #[test]
    fn multi_layer_mlp_with_t158_ste_and_vram_cap_rematerialization() {
        let src = r#"
            fn mlp_ste_loss(
                x_hbm: Tensor<f32, [4, 8], HBM>,
                w1_master_hbm: Tensor<f32, [8, 8], HBM>,
                w2_hbm: Tensor<f32, [8, 4], HBM>,
            ) -> Tensor<f32, [1, 1], HBM> {
                let x = load_reg(load_sram(x_hbm));
                let w1_master = load_reg(load_sram(w1_master_hbm));
                let w2 = load_reg(load_sram(w2_hbm));

                // Quantize master weights to t1.58, round-trip via HBM, unpack in REG (STE path).
                let w1_q_hbm = store_hbm(store_sram(pack_t158(w1_master)));
                let w1_eff = unpack<f32>(load_reg(load_sram(w1_q_hbm)));

                let h0 = matmul(x, w1_eff);
                let h1 = silu(h0);
                let h2 = gelu(add(h1, x));
                let h3 = exp(mul(h2, fill<f32, [4, 8], REG>(0.1)));
                let logits = matmul(h3, w2);
                let sq = mul(logits, logits);
                let loss = reduce_mean(reduce_mean(sq, 0), 1);
                return store_hbm(store_sram(loss));
            }
        "#;
        let fwd_mod = compile(src);
        let x = tensor_f32(
            vec![4, 8],
            MemoryTier::Hbm,
            (0..32).map(|i| ((i as f32) * 0.17).sin() * 0.6).collect(),
        );
        let w1 = tensor_f32(
            vec![8, 8],
            MemoryTier::Hbm,
            (0..64)
                .map(|i| match i % 3 {
                    0 => 0.9,
                    1 => -0.8,
                    _ => 0.1,
                })
                .collect(),
        );
        let w2 = tensor_f32(
            vec![8, 4],
            MemoryTier::Hbm,
            (0..32).map(|i| ((i as f32) * 0.23).cos() * 0.4).collect(),
        );
        let args = [x.clone(), w1.clone(), w2.clone()];

        // 1. Differentiate WITHOUT vram_cap (baseline).
        let base_cfg = GradConfig::for_fn("mlp_ste_loss");
        let (base_mod, base_report) = differentiate(&fwd_mod, &base_cfg).expect("baseline grad");
        let base_out = run_function_value(&base_mod, &base_report.grad_fn_name, &args)
            .expect("run baseline grad");

        // 2. Differentiate WITH tight vram_cap forcing rematerialization of cheap activations.
        let cap = base_report.baseline_hbm_bytes / 2;
        let remat_cfg = GradConfig::for_fn("mlp_ste_loss").with_vram_cap(cap);
        let (remat_mod, remat_report) = differentiate(&fwd_mod, &remat_cfg).expect("remat grad");
        let remat_out = run_function_value(&remat_mod, &remat_report.grad_fn_name, &args)
            .expect("run remat grad");

        // Verify VRAM cap demonstrably reduced saved activation HBM.
        assert!(
            remat_report.rematerialized_count > 0,
            "expected rematerialization under cap={cap}, baseline={}",
            base_report.baseline_hbm_bytes
        );
        assert!(
            remat_report.optimized_hbm_bytes <= cap,
            "optimized_hbm_bytes ({}) did not drop <= cap ({cap})",
            remat_report.optimized_hbm_bytes
        );
        assert!(
            remat_report.simulated_peak_saved_hbm_bytes
                < base_report.simulated_peak_saved_hbm_bytes,
            "simulated peak saved HBM must drop: remat={} vs base={}",
            remat_report.simulated_peak_saved_hbm_bytes,
            base_report.simulated_peak_saved_hbm_bytes
        );

        // Verify numerical identity between baseline and rematerialized gradients + non-zero STE grad on w1_master!
        let base_tuple = base_out.as_tuple().expect("base tuple");
        let remat_tuple = remat_out.as_tuple().expect("remat tuple");
        assert_eq!(base_tuple.len(), 4); // (loss, dx, dw1_master, dw2)
        for idx in 0..4 {
            let b = base_tuple[idx].to_f32_vec().expect("b");
            let r = remat_tuple[idx].to_f32_vec().expect("r");
            for (bv, rv) in b.iter().zip(&r) {
                assert!((bv - rv).abs() <= 1e-6, "remat grad diverged: {bv} vs {rv}");
            }
        }
        let dw1 = base_tuple[2].to_f32_vec().expect("dw1");
        assert!(
            dw1.iter().any(|&v| v.abs() > 1e-4),
            "STE gradient to w1_master must be non-zero"
        );

        // Also check finite-difference parity on continuous params x (0) and w2 (2) of the t1.58 MLP!
        assert_finite_diff_matches(src, "mlp_ste_loss", &args, &[0, 2], 1e-6);
    }
}
