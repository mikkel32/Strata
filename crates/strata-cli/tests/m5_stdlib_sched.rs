use std::collections::BTreeMap;
use std::path::PathBuf;

use strata_autodiff::{GradConfig, differentiate};
use strata_cli::compile_source;
use strata_codegen_cpu::{
    TensorData, TensorValue, run_function, run_function_f64_inputs, run_function_value,
};
use strata_codegen_ptx::{PtxTarget, emit_module_ptx, emit_sched_module_ptx, verify_ptx};
use strata_ir::{
    SchedKernel, SchedModule, SchedOp, StageKind, SyncKind, WorkQueueTile, verify,
    verify_sched_module,
};
use strata_opt::lower_to_sched_ir;
use strata_roofline::GpuTarget;
use strata_types::MemoryTier;

fn repo_file(rel: &str) -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
        .to_string_lossy()
        .into_owned()
}

fn tensor_f32(shape: Vec<usize>, vals: Vec<f32>) -> TensorValue {
    TensorValue {
        shape,
        tier: MemoryTier::Hbm,
        data: TensorData::F32(vals),
    }
}

fn verify_finite_diff_matches(
    src: &str,
    fn_name: &str,
    inputs: &[TensorValue],
    wrt_indices: &[usize],
) -> Result<(), String> {
    let fake_path = repo_file("tests/m5_inline.str");
    let fwd_mod =
        compile_source(&fake_path, src, false).map_err(|e| format!("compile stdlib test: {e}"))?;
    let cfg = GradConfig::for_fn(fn_name).with_wrt(wrt_indices.to_vec());
    let (grad_mod, report) =
        differentiate(&fwd_mod, &cfg).map_err(|e| format!("differentiate: {e}"))?;
    verify(&grad_mod).map_err(|e| format!("verify grad_mod: {e:?}"))?;

    let out = run_function_value(&grad_mod, &report.grad_fn_name, inputs)
        .map_err(|e| format!("run grad: {e}"))?;
    let tuple = out.as_tuple().ok_or_else(|| "expected tuple".to_string())?;

    let shapes: Vec<Vec<usize>> = inputs.iter().map(|t| t.shape.clone()).collect();
    let mut base_bufs: Vec<Result<Vec<f64>, Vec<i32>>> = Vec::with_capacity(inputs.len());
    for t in inputs {
        let vals = t.to_f32_vec().map_err(|e| format!("f32 input: {e}"))?;
        base_bufs.push(Ok(vals.into_iter().map(f64::from).collect()));
    }
    let eps = 1e-6_f64;

    for (slot, &param_idx) in wrt_indices.iter().enumerate() {
        let analytic = tuple[1 + slot]
            .to_f32_vec()
            .map_err(|e| format!("grad f32: {e}"))?;
        let base = base_bufs[param_idx]
            .as_ref()
            .map_err(|_| "expected float input".to_string())?;
        for elem_idx in 0..base.len() {
            let mut p = base_bufs.clone();
            let mut m = base_bufs.clone();
            let mut pv = base.clone();
            pv[elem_idx] += eps;
            let mut mv = base.clone();
            mv[elem_idx] -= eps;
            p[param_idx] = Ok(pv);
            m[param_idx] = Ok(mv);

            let f_plus = run_function_f64_inputs(&fwd_mod, fn_name, &shapes, &p)
                .map_err(|e| format!("f_plus: {e}"))?[0];
            let f_minus = run_function_f64_inputs(&fwd_mod, fn_name, &shapes, &m)
                .map_err(|e| format!("f_minus: {e}"))?[0];
            let numeric = (f_plus - f_minus) / (2.0 * eps);
            let got = f64::from(analytic[elem_idx]);
            let denom = numeric.abs().max(got.abs()).max(1e-3);
            let rel_err = (got - numeric).abs() / denom;
            if rel_err > 1e-4 {
                return Err(format!(
                    "finite-diff mismatch in `{fn_name}` param {param_idx}[{elem_idx}]: analytic={got}, numeric={numeric}, rel_err={rel_err}"
                ));
            }
        }
    }
    Ok(())
}

#[test]
fn std_nn_rmsnorm_rope_swiglu_cross_entropy_finite_diff() {
    let src = r#"
        use std::nn;

        fn nn_loss(
            x_hbm: Tensor<f32, [4, 4], HBM>,
            w_norm: Tensor<f32, [1, 4], HBM>,
            cos_hbm: Tensor<f32, [4, 2], HBM>,
            sin_hbm: Tensor<f32, [4, 2], HBM>,
            wg: Tensor<f32, [4, 6], HBM>,
            wu: Tensor<f32, [4, 6], HBM>,
            wd: Tensor<f32, [6, 4], HBM>,
            targets: Tensor<f32, [4, 4], HBM>,
        ) -> Tensor<f32, [1, 1], HBM> {
            let n = nn::rmsnorm(x_hbm, w_norm);
            let r = nn::rope(n, cos_hbm, sin_hbm);
            let f = nn::swiglu(r, wg, wu, wd);
            return nn::cross_entropy(f, targets);
        }
    "#;
    let x = tensor_f32(
        vec![4, 4],
        (0..16)
            .map(|i| ((i as f32) * 0.27).sin() * 0.8 + 0.1)
            .collect(),
    );
    let wn = tensor_f32(vec![1, 4], vec![1.1, 0.9, 1.05, 0.95]);
    let cos_t = tensor_f32(
        vec![4, 2],
        (0..8).map(|i| ((i as f32) * 0.4).cos()).collect(),
    );
    let sin_t = tensor_f32(
        vec![4, 2],
        (0..8).map(|i| ((i as f32) * 0.4).sin()).collect(),
    );
    let wg = tensor_f32(
        vec![4, 6],
        (0..24).map(|i| ((i as f32) * 0.21).cos() * 0.4).collect(),
    );
    let wu = tensor_f32(
        vec![4, 6],
        (0..24).map(|i| ((i as f32) * 0.33).sin() * 0.4).collect(),
    );
    let wd = tensor_f32(
        vec![6, 4],
        (0..24).map(|i| ((i as f32) * 0.19).cos() * 0.4).collect(),
    );
    let targets = tensor_f32(
        vec![4, 4],
        vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    );
    verify_finite_diff_matches(
        src,
        "nn_loss",
        &[x, wn, cos_t, sin_t, wg, wu, wd, targets],
        &[0, 1, 4, 5, 6],
    )
    .expect("nn_loss finite-diff");
}

#[test]
fn std_nn_tiled_flash_attention_matches_naive_attention_forward_and_backward() {
    let src = r#"
        use std::nn;

        fn flash_attn_wrap(
            q: Tensor<f32, [6, 4], HBM>,
            k: Tensor<f32, [6, 4], HBM>,
            v: Tensor<f32, [6, 4], HBM>,
            scale: Tensor<f32, [1, 1], HBM>,
        ) -> Tensor<f32, [6, 4], HBM> {
            return nn::flash_attention<[2]>(q, k, v, scale);
        }

        fn flash_attn_loss(
            q: Tensor<f32, [6, 4], HBM>,
            k: Tensor<f32, [6, 4], HBM>,
            v: Tensor<f32, [6, 4], HBM>,
            scale: Tensor<f32, [1, 1], HBM>,
        ) -> Tensor<f32, [1, 1], HBM> {
            let out = load_reg(load_sram(nn::flash_attention<[2]>(q, k, v, scale)));
            let sq = mul(out, out);
            return store_hbm(store_sram(reduce_sum(reduce_sum(sq, 0), 1)));
        }
    "#;
    let fake_path = repo_file("tests/m5_flash.str");
    let module = compile_source(&fake_path, src, false).expect("compile flash attention");

    let q_v: Vec<f32> = (0..24).map(|i| ((i as f32) * 0.23).sin() * 0.7).collect();
    let k_v: Vec<f32> = (0..24).map(|i| ((i as f32) * 0.31).cos() * 0.7).collect();
    let v_v: Vec<f32> = (0..24).map(|i| ((i as f32) * 0.17).sin() * 0.6).collect();
    let scale = 0.5_f32; // 1 / sqrt(4)

    let args = [
        tensor_f32(vec![6, 4], q_v.clone()),
        tensor_f32(vec![6, 4], k_v.clone()),
        tensor_f32(vec![6, 4], v_v.clone()),
        tensor_f32(vec![1, 1], vec![scale]),
    ];

    let flash_out = run_function(&module, "flash_attn_wrap", &args)
        .expect("run flash_attention")
        .to_f32_vec()
        .expect("f32");

    // Exact naive dense reference: softmax(Q @ K^T * scale) @ V
    let mut naive = vec![0.0_f64; 6 * 4];
    for i in 0..6 {
        let mut scores = [0.0_f64; 6];
        let mut row_max = f64::NEG_INFINITY;
        for j in 0..6 {
            let mut dot = 0.0_f64;
            for d in 0..4 {
                dot += f64::from(q_v[i * 4 + d]) * f64::from(k_v[j * 4 + d]);
            }
            scores[j] = dot * f64::from(scale);
            row_max = row_max.max(scores[j]);
        }
        let mut exps = [0.0_f64; 6];
        let mut denom = 0.0_f64;
        for j in 0..6 {
            exps[j] = (scores[j] - row_max).exp();
            denom += exps[j];
        }
        for d in 0..4 {
            let mut acc = 0.0_f64;
            for j in 0..6 {
                acc += (exps[j] / denom) * f64::from(v_v[j * 4 + d]);
            }
            naive[i * 4 + d] = acc;
        }
    }

    for (idx, (&got, &exp)) in flash_out.iter().zip(&naive).enumerate() {
        assert!(
            (f64::from(got) - exp).abs() <= 1e-5,
            "FlashAttention mismatch at [{idx}]: got={got}, naive={exp}"
        );
    }

    // Verify exact backward gradients through the tiled online-softmax loop!
    verify_finite_diff_matches(src, "flash_attn_loss", &args, &[0, 1, 2])
        .expect("flash_attn_loss finite-diff");
}

#[test]
fn std_optim_adamw_and_muon_newton_schulz_step_and_std_quant_ste() {
    let src = r#"
        use std::optim;
        use std::quant;

        fn test_adamw(
            p: Tensor<f32, [2, 2], HBM>,
            g: Tensor<f32, [2, 2], HBM>,
            m: Tensor<f32, [2, 2], HBM>,
            v: Tensor<f32, [2, 2], HBM>,
            lr: Tensor<f32, [1, 1], HBM>,
            wd: Tensor<f32, [1, 1], HBM>,
        ) -> (Tensor<f32, [2, 2], HBM>, Tensor<f32, [2, 2], HBM>, Tensor<f32, [2, 2], HBM>) {
            return optim::adamw_step(p, g, m, v, lr, wd);
        }

        fn test_muon(
            p: Tensor<f32, [4, 4], HBM>,
            g: Tensor<f32, [4, 4], HBM>,
            mom: Tensor<f32, [4, 4], HBM>,
            lr: Tensor<f32, [1, 1], HBM>,
        ) -> (Tensor<f32, [4, 4], HBM>, Tensor<f32, [4, 4], HBM>) {
            return optim::muon_step(p, g, mom, lr);
        }

        fn test_quant_loss(
            x: Tensor<f32, [2, 4], HBM>,
            w: Tensor<f32, [4, 4], HBM>,
        ) -> Tensor<f32, [1, 1], HBM> {
            let y1 = load_reg(load_sram(quant::ternary_linear(x, w)));
            let y2 = load_reg(load_sram(quant::quantize_fp4_ste(x)));
            let s = add(reduce_sum(reduce_sum(mul(y1, y1), 0), 1), reduce_sum(reduce_sum(mul(y2, y2), 0), 1));
            return store_hbm(store_sram(s));
        }
    "#;
    let fake_path = repo_file("tests/m5_optim.str");
    let module = compile_source(&fake_path, src, false).expect("compile optim/quant");

    // 1. Verify AdamW exact arithmetic.
    let p_in = [1.0_f32, -0.5, 0.25, 2.0];
    let g_in = [0.2_f32, -0.4, 0.1, 0.5];
    let adam_out = run_function_value(
        &module,
        "test_adamw",
        &[
            tensor_f32(vec![2, 2], p_in.to_vec()),
            tensor_f32(vec![2, 2], g_in.to_vec()),
            tensor_f32(vec![2, 2], vec![0.0; 4]),
            tensor_f32(vec![2, 2], vec![0.0; 4]),
            tensor_f32(vec![1, 1], vec![0.01]),
            tensor_f32(vec![1, 1], vec![0.1]),
        ],
    )
    .expect("run adamw");
    let tup = adam_out.as_tuple().expect("tuple");
    let p_new = tup[0].to_f32_vec().expect("p");
    let m_new = tup[1].to_f32_vec().expect("m");
    let v_new = tup[2].to_f32_vec().expect("v");
    for i in 0..4 {
        let em = 0.1 * g_in[i];
        let ev = 0.001 * g_in[i] * g_in[i];
        let ep = p_in[i] * (1.0 - 0.01 * 0.1) - 0.01 * em / (ev + 1e-8).sqrt();
        assert!((m_new[i] - em).abs() <= 1e-5);
        assert!((v_new[i] - ev).abs() <= 1e-6);
        assert!((p_new[i] - ep).abs() <= 1e-5);
    }

    // 2. Verify Muon Newton-Schulz orthogonalized update (`param_new = 0 - 1.0 * x_orth` -> `x_orth = -param_new` is near orthogonal!).
    let grad_mat: Vec<f32> = vec![
        2.0, 0.3, -0.1, 0.2, -0.2, 1.8, 0.4, -0.1, 0.1, -0.3, 1.9, 0.2, -0.1, 0.2, -0.2, 2.1,
    ];
    let muon_out = run_function_value(
        &module,
        "test_muon",
        &[
            tensor_f32(vec![4, 4], vec![0.0; 16]),
            tensor_f32(vec![4, 4], grad_mat),
            tensor_f32(vec![4, 4], vec![0.0; 16]),
            tensor_f32(vec![1, 1], vec![1.0]),
        ],
    )
    .expect("run muon");
    let mtup = muon_out.as_tuple().expect("muon tuple");
    let neg_x_orth = mtup[0].to_f32_vec().expect("x_orth");
    // Check X_orth @ X_orth^T ~ I_4 (Newton-Schulz convergence proof!).
    for i in 0..4 {
        for j in 0..4 {
            let mut dot = 0.0_f32;
            for k in 0..4 {
                dot += neg_x_orth[i * 4 + k] * neg_x_orth[j * 4 + k];
            }
            let target = if i == j { 1.0 } else { 0.0 };
            assert!(
                (dot - target).abs() <= 0.05,
                "Muon Newton-Schulz orthogonality failed at ({i},{j}): got {dot}, target {target}"
            );
        }
    }

    // 3. Verify `std::quant` STE gradients are non-zero.
    let (gmod, rep) = differentiate(&module, &GradConfig::for_fn("test_quant_loss")).expect("diff");
    let gout = run_function_value(
        &gmod,
        &rep.grad_fn_name,
        &[
            tensor_f32(vec![2, 4], vec![0.5, -0.2, 0.8, -0.4, 0.3, 0.7, -0.6, 0.2]),
            tensor_f32(
                vec![4, 4],
                (0..16)
                    .map(|i| if i % 2 == 0 { 0.9 } else { -0.8 })
                    .collect(),
            ),
        ],
    )
    .expect("run quant grad");
    let dw = gout.as_tuple().expect("tuple")[2].to_f32_vec().expect("dw");
    assert!(dw.iter().any(|&v| v.abs() > 1e-4));
}

#[test]
fn sched_ir_step_megakernel_lowering_verification_and_ptx_emission() {
    let example_path = repo_file("examples/megakernel_step.str");
    let src = std::fs::read_to_string(&example_path).expect("read megakernel_step.str");
    let module = compile_source(&example_path, &src, false).expect("compile megakernel_step.str");

    let sched = lower_to_sched_ir(&module, GpuTarget::A100, &BTreeMap::new())
        .expect("lower @step to SchedIR");
    assert!(verify_sched_module(&sched, Some(164 * 1024)).is_ok());
    assert_eq!(sched.kernels.len(), 1);
    assert!(sched.kernels[0].zero_host_sync);
    assert_eq!(sched.kernels[0].vram_cap_bytes, Some(16_384));

    for target in [PtxTarget::Sm80, PtxTarget::Sm90] {
        let ptx = emit_sched_module_ptx(&sched, target).expect("emit megakernel PTX");
        assert!(verify_ptx(&ptx, target).is_ok());
        assert!(ptx.contains(".visible .entry transformer_block_step_megakernel"));
        assert!(ptx.contains("atom.global.add.u32"));
        assert!(ptx.contains("membar.gl;"));
        assert!(ptx.contains("ZERO mid-step host-CPU synchronization"));

        // Full module emission also emits the persistent megakernel alongside standard kernels.
        let full_ptx = emit_module_ptx(&module, target, &BTreeMap::new()).expect("full ptx");
        assert!(verify_ptx(&full_ptx, target).is_ok());
        assert!(full_ptx.contains("transformer_block_step_megakernel"));
    }

    // Negative verifier test: reject missing grid barrier before Backward AND VRAM cap violation!
    let bad_sched = SchedModule {
        kernels: vec![SchedKernel {
            name: "illegal_step".to_owned(),
            target_sms: 108,
            persistent_ctas: 108,
            vram_cap_bytes: Some(100),
            peak_saved_hbm_bytes: 512,
            peak_sram_bytes: 4096,
            rematerialized_ops: 0,
            zero_host_sync: true,
            stages: vec![StageKind::Forward, StageKind::Backward],
            work_queue: vec![WorkQueueTile {
                stage: StageKind::Forward,
                task_id: 0,
                op_label: "mm".to_owned(),
                tile_m: 64,
                tile_n: 64,
                sram_bytes: 4096,
                hbm_bytes: 4096,
                affinity_sm: 0,
                l2_group_id: 0,
                layer_idx: 0,
                deps: Vec::new(),
            }],
            ops: vec![
                SchedOp::ExecuteStage {
                    stage: StageKind::Forward,
                    op_count: 1,
                    sram_bytes: 4096,
                    flops: 1024,
                },
                // Illegal: Backward without preceding GridAtomicBarrier and no ZeroHostSyncMarker!
                SchedOp::ExecuteStage {
                    stage: StageKind::Backward,
                    op_count: 1,
                    sram_bytes: 4096,
                    flops: 1024,
                },
                SchedOp::GridBarrier {
                    barrier_id: 2,
                    sync: SyncKind::GridAtomicBarrier,
                },
                SchedOp::GridBarrier {
                    barrier_id: 1, // Non-monotonic barrier ID!
                    sync: SyncKind::GridAtomicBarrier,
                },
            ],
        }],
    };
    let errs = verify_sched_module(&bad_sched, Some(164 * 1024))
        .expect_err("illegal SchedIR must fail verifier");
    let joined = errs
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(joined.contains("exceeds @step vram_cap"));
    assert!(joined.contains("without preceding GridAtomicBarrier"));
    assert!(joined.contains("strictly monotonic"));
    assert!(joined.contains("ZeroHostSyncMarker"));
}
