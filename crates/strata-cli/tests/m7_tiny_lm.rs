use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use strata_autodiff::{GradConfig, differentiate};
use strata_cli::compile_source;
use strata_codegen_cpu::{
    TensorData, TensorValue, run_function, run_function_f64_inputs, run_function_value,
};
use strata_codegen_ptx::{PtxTarget, emit_module_ptx, verify_ptx};
use strata_ir::verify;
use strata_roofline::{GpuTarget, analyze_function};
use strata_runtime::{CudaSession, detect_cuda_devices};
use strata_types::MemoryTier;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn tensor_f32(shape: Vec<usize>, vals: Vec<f32>) -> TensorValue {
    TensorValue {
        shape,
        tier: MemoryTier::Hbm,
        data: TensorData::F32(vals),
    }
}

fn tensor_i32(shape: Vec<usize>, vals: Vec<i32>) -> TensorValue {
    TensorValue {
        shape,
        tier: MemoryTier::Hbm,
        data: TensorData::I32(vals),
    }
}

fn build_tiny_lm_inputs() -> Vec<TensorValue> {
    let token_ids = tensor_i32(vec![6], vec![0, 1, 2, 3, 4, 5]);
    let emb = tensor_f32(
        vec![8, 4],
        vec![
            0.8, -0.3, 0.5, 0.2, -0.4, 0.9, -0.2, 0.6, 0.3, 0.4, -0.8, 0.5, -0.7, -0.2, 0.6, 0.8,
            0.5, -0.6, 0.3, -0.4, -0.2, 0.7, 0.9, -0.3, 0.6, 0.2, -0.5, -0.7, -0.8, 0.3, 0.4, 0.2,
        ],
    );
    let norm1_w = tensor_f32(vec![1, 4], vec![1.0; 4]);
    let w_q = tensor_f32(
        vec![4, 4],
        vec![
            0.4, -0.2, 0.3, 0.1, -0.1, 0.5, 0.2, -0.3, 0.2, 0.1, -0.4, 0.5, -0.3, 0.4, 0.1, 0.2,
        ],
    );
    let w_k = tensor_f32(
        vec![4, 4],
        vec![
            0.3, 0.2, -0.1, 0.4, -0.2, 0.4, 0.3, 0.1, 0.5, -0.3, 0.2, -0.1, 0.1, 0.3, -0.4, 0.2,
        ],
    );
    let w_v = tensor_f32(
        vec![4, 4],
        vec![
            0.5, 0.1, -0.2, 0.3, 0.2, -0.4, 0.5, 0.1, -0.3, 0.2, 0.4, -0.2, 0.1, 0.5, -0.1, 0.4,
        ],
    );
    let cos_t = tensor_f32(
        vec![6, 2],
        vec![
            1.0, 1.0, 0.540302, 0.995004, -0.416147, 0.980067, -0.989992, 0.955336, -0.653644,
            0.921061, 0.283662, 0.877583,
        ],
    );
    let sin_t = tensor_f32(
        vec![6, 2],
        vec![
            0.0, 0.0, 0.841471, 0.099833, 0.909297, 0.198669, 0.14112, 0.29552, -0.756802,
            0.389418, -0.958924, 0.479426,
        ],
    );
    let scale = tensor_f32(vec![1, 1], vec![0.5]);
    let norm2_w = tensor_f32(vec![1, 4], vec![1.0; 4]);
    let w_router = tensor_f32(
        vec![4, 4],
        vec![
            0.8, -0.3, 0.2, -0.5, -0.4, 0.9, -0.2, 0.3, 0.3, -0.2, 0.7, -0.4, -0.2, 0.4, -0.5, 0.8,
        ],
    );
    let moe_wg = tensor_f32(
        vec![4, 4, 6],
        vec![
            1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, -1.0, 0.0, 0.0,
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0,
            0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ],
    );
    let moe_wu = tensor_f32(
        vec![4, 4, 6],
        vec![
            0.0, 1.0, 0.0, -1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            -1.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0,
            0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0,
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, -1.0,
            0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0,
        ],
    );
    let moe_wd = tensor_f32(vec![4, 6, 4], vec![0.25; 96]);
    let normf_w = tensor_f32(vec![1, 4], vec![1.0; 4]);
    let w_lm = tensor_f32(
        vec![4, 8],
        vec![
            0.2, -0.15, 0.3, -0.25, 0.1, -0.2, 0.25, -0.1, -0.25, 0.2, -0.1, 0.3, -0.2, 0.15, -0.3,
            0.25, 0.15, 0.25, -0.2, 0.1, -0.3, 0.2, 0.1, -0.25, -0.1, -0.2, 0.25, -0.15, 0.3,
            -0.25, 0.2, 0.15,
        ],
    );
    let targets = tensor_f32(
        vec![6, 8],
        vec![
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ],
    );

    vec![
        token_ids, emb, norm1_w, w_q, w_k, w_v, cos_t, sin_t, scale, norm2_w, w_router, moe_wg,
        moe_wu, moe_wd, normf_w, w_lm, targets,
    ]
}

fn load_tiny_lm_module() -> Result<strata_ir::Module, String> {
    let path = repo_root().join("examples/train_tiny_lm.str");
    let src = fs::read_to_string(&path).map_err(|e| format!("read train_tiny_lm.str: {e}"))?;
    let path_str = path.to_string_lossy().into_owned();
    compile_source(&path_str, &src, false)
}

#[test]
fn boss_fight_1_monotonic_loss_decrease_cli_and_full_autodiff_training() {
    // 1A. `strata run examples/train_tiny_lm.str` returns 6 strictly decreasing cross-entropy losses.
    let module = load_tiny_lm_module().expect("compile train_tiny_lm.str");
    let main_losses = run_function(&module, "main", &[])
        .expect("run main")
        .to_f32_vec()
        .expect("f32 losses");
    assert_eq!(main_losses.len(), 6);
    for i in 1..main_losses.len() {
        assert!(
            main_losses[i] < main_losses[i - 1],
            "CLI main() loss did not monotonically decrease at step {i}: {:?}",
            main_losses
        );
    }
    assert!(
        main_losses[0] > 1.5 && main_losses[5] < 0.05,
        "expected strong loss drop from >1.5 to <0.05, got {:?}",
        main_losses
    );

    // 1B. Full end-to-end symbolic autodiff training updating ALL parameters through
    // Embeddings + RMSNorm + QKV + RoPE + FlashAttention + Jagged t1.58 STE MoE + LM Head!
    let trainable_indices = vec![1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14, 15];
    let cfg = GradConfig::for_fn("tiny_lm_step").with_wrt(trainable_indices.clone());
    let (grad_mod, report) = differentiate(&module, &cfg).expect("differentiate tiny_lm_step");
    assert!(verify(&grad_mod).is_ok());

    let mut params = build_tiny_lm_inputs();
    let lr = 0.08_f32;
    let mut losses = Vec::new();
    for _step in 0..6 {
        let out = run_function_value(&grad_mod, &report.grad_fn_name, &params)
            .expect("run tiny_lm_step_grad");
        let tuple = out.as_tuple().expect("grad tuple");
        let loss = tuple[0].to_f32_vec().expect("loss")[0];
        assert!(loss.is_finite(), "non-finite training loss: {loss}");
        losses.push(loss);

        for (slot, &param_idx) in trainable_indices.iter().enumerate() {
            let grad = tuple[1 + slot].to_f32_vec().expect("grad vec");
            let cur = params[param_idx].to_f32_vec().expect("param vec");
            let updated: Vec<f32> = cur.iter().zip(&grad).map(|(&w, &g)| w - lr * g).collect();
            params[param_idx] = tensor_f32(params[param_idx].shape.clone(), updated);
        }
    }

    for i in 1..losses.len() {
        assert!(
            losses[i] < losses[i - 1],
            "Full autodiff LM training loss failed monotonic decrease at step {i}: {:?}",
            losses
        );
    }
}

#[test]
fn boss_fight_2_f64_oracle_forward_and_central_finite_diff_gradient_parity() {
    let module = load_tiny_lm_module().expect("compile train_tiny_lm.str");
    let inputs = build_tiny_lm_inputs();

    // All smooth parameters (excluding i32 token_ids, fixed cos/sin/scale/targets, and quantized t1.58 STE master weights).
    let smooth_wrt = vec![1, 2, 3, 4, 5, 9, 10, 13, 14, 15];
    let all_wrt = vec![1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14, 15];

    let cfg = GradConfig::for_fn("tiny_lm_step").with_wrt(all_wrt.clone());
    let (grad_mod, report) = differentiate(&module, &cfg).expect("differentiate tiny_lm_step");
    assert!(verify(&grad_mod).is_ok());

    let out = run_function_value(&grad_mod, &report.grad_fn_name, &inputs)
        .expect("run tiny_lm_step_grad");
    let tuple = out.as_tuple().expect("tuple");
    let f32_loss = tuple[0].to_f32_vec().expect("f32 loss")[0];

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

    // Forward loss parity vs independent f64 double-precision oracle (<= 1e-5).
    let f64_loss =
        run_function_f64_inputs(&module, "tiny_lm_step", &shapes, &base_bufs).expect("f64 fwd")[0];
    assert!(
        (f64::from(f32_loss) - f64_loss).abs() <= 1e-5,
        "f32 vs f64 forward loss mismatch: f32={f32_loss}, f64={f64_loss}"
    );

    // Central finite-difference check (relative error <= 1e-4) across every smooth parameter!
    let eps = 1e-6_f64;
    for &param_idx in &smooth_wrt {
        let slot = all_wrt.iter().position(|&p| p == param_idx).expect("slot");
        let analytic = tuple[1 + slot].to_f32_vec().expect("grad");
        let base = base_bufs[param_idx].as_ref().expect("float param");
        // Check a representative spread of elements (all elements for small params, strided for 96-elem moe_wd).
        let stride = if base.len() > 32 { 3 } else { 1 };
        for elem_idx in (0..base.len()).step_by(stride) {
            let mut p = base_bufs.clone();
            let mut m = base_bufs.clone();
            let mut pv = base.clone();
            pv[elem_idx] += eps;
            let mut mv = base.clone();
            mv[elem_idx] -= eps;
            p[param_idx] = Ok(pv);
            m[param_idx] = Ok(mv);

            let f_plus =
                run_function_f64_inputs(&module, "tiny_lm_step", &shapes, &p).expect("f_plus")[0];
            let f_minus =
                run_function_f64_inputs(&module, "tiny_lm_step", &shapes, &m).expect("f_minus")[0];
            let numeric = (f_plus - f_minus) / (2.0 * eps);
            let got = f64::from(analytic[elem_idx]);
            let denom = numeric.abs().max(got.abs()).max(1e-3);
            let rel_err = (got - numeric).abs() / denom;
            assert!(
                rel_err <= 1e-4,
                "tiny_lm_step finite-diff mismatch on param {param_idx}[{elem_idx}]: analytic={got}, numeric={numeric}, rel_err={rel_err}"
            );
        }
    }

    // Verify packed t1.58 MoE master weights (params 11 & 12) receive non-zero STE gradients!
    for ste_param in [11_usize, 12] {
        let slot = all_wrt
            .iter()
            .position(|&p| p == ste_param)
            .expect("ste slot");
        let ste_grad = tuple[1 + slot].to_f32_vec().expect("ste grad");
        let l1: f32 = ste_grad.iter().map(|v| v.abs()).sum();
        assert!(
            l1 > 1e-4,
            "t1.58 STE master weight param {ste_param} received near-zero gradient: L1={l1}"
        );
    }
}

#[test]
fn boss_fight_3_vram_cap_rematerialization_cuts_peak_hbm_with_identical_gradients() {
    let module = load_tiny_lm_module().expect("compile train_tiny_lm.str");
    let inputs = build_tiny_lm_inputs();
    let wrt = vec![1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14, 15];

    let cfg_base = GradConfig::for_fn("tiny_lm_step").with_wrt(wrt.clone());
    let (base_mod, base_rep) = differentiate(&module, &cfg_base).expect("base diff");
    assert!(verify(&base_mod).is_ok());

    let tight_cap = 1500_u64;
    let cfg_remat = GradConfig::for_fn("tiny_lm_step")
        .with_wrt(wrt.clone())
        .with_vram_cap(tight_cap);
    let (remat_mod, remat_rep) = differentiate(&module, &cfg_remat).expect("remat diff");
    assert!(verify(&remat_mod).is_ok());

    assert!(
        remat_rep.rematerialized_count > 0,
        "tight vram_cap must trigger rematerialization"
    );
    assert!(
        remat_rep.simulated_peak_saved_hbm_bytes < base_rep.simulated_peak_saved_hbm_bytes,
        "remat peak HBM ({}) must be strictly below baseline ({})",
        remat_rep.simulated_peak_saved_hbm_bytes,
        base_rep.simulated_peak_saved_hbm_bytes
    );
    assert!(
        remat_rep.simulated_peak_saved_hbm_bytes <= tight_cap,
        "remat peak HBM ({}) must stay within vram_cap ({tight_cap})",
        remat_rep.simulated_peak_saved_hbm_bytes
    );

    let out_base =
        run_function_value(&base_mod, &base_rep.grad_fn_name, &inputs).expect("run base grad");
    let out_remat =
        run_function_value(&remat_mod, &remat_rep.grad_fn_name, &inputs).expect("run remat grad");
    let tb = out_base.as_tuple().expect("base tuple");
    let tr = out_remat.as_tuple().expect("remat tuple");
    assert_eq!(tb.len(), tr.len());
    for (slot, (gb, gr)) in tb.iter().zip(tr).enumerate() {
        let vb = gb.to_f32_vec().expect("base f32");
        let vr = gr.to_f32_vec().expect("remat f32");
        for (i, (&a, &b)) in vb.iter().zip(&vr).enumerate() {
            assert!(
                (a - b).abs() <= 1e-6,
                "remat gradient drift at slot {slot}[{i}]: base={a}, remat={b}"
            );
        }
    }
}

#[test]
fn boss_fight_4_and_5_ptx_sm80_sm90_live_jit_and_a100_roofline_t158_vs_bf16() {
    let module = load_tiny_lm_module().expect("compile train_tiny_lm.str");
    let dims = BTreeMap::from([
        ("B".to_owned(), 8_u64),
        ("T".to_owned(), 2048_u64),
        ("D".to_owned(), 1024_u64),
    ]);

    // Criterion 4: Verified PTX emission for sm_80 and sm_90 containing dense GEMM, t1.58 unpack GEMM,
    // Jagged CSR MoE, warp-shuffle reductions, AND persistent @step megakernel!
    for target in [PtxTarget::Sm80, PtxTarget::Sm90] {
        let ptx = emit_module_ptx(&module, target, &dims).expect("emit train_tiny_lm PTX");
        assert!(verify_ptx(&ptx, target).is_ok());
        assert!(ptx.contains(".visible .entry tiny_lm_dense_bf16_ffn("));
        assert!(ptx.contains(".visible .entry tiny_lm_t158_ffn("));
        assert!(ptx.contains("t1.58_reg_unpack=true"));
        assert!(ptx.contains(".visible .entry sparse_ternary_moe_jagged_moe("));
        assert!(ptx.contains(".visible .entry tiny_lm_step_megakernel("));
        assert!(ptx.contains("shfl.sync.bfly.b32"));
    }

    // Bonus live GPU check: when CUDA hardware is present, JIT-compile the entire train_tiny_lm PTX module!
    if let Ok(devs) = detect_cuda_devices()
        && let Some(dev) = devs.first()
        && let Some(gpu_target) = dev.best_ptx_target()
        && let Ok(session) = CudaSession::new(dev.ordinal)
    {
        let gpu_ptx = emit_module_ptx(&module, gpu_target, &dims).expect("emit live GPU PTX");
        let _loaded = session
            .load_ptx(&gpu_ptx)
            .expect("NVIDIA driver must JIT-compile train_tiny_lm.str PTX cleanly");
    }

    // Criterion 5: Static A100 roofline comparison (B=8, T=2048, D=1024) showing packed t1.58
    // cuts HBM traffic and raises arithmetic intensity vs dense BF16 at identical FLOPs.
    let dense = analyze_function(&module, "tiny_lm_dense_bf16_ffn", GpuTarget::A100, &dims)
        .expect("roofline dense");
    let ternary = analyze_function(&module, "tiny_lm_t158_ffn", GpuTarget::A100, &dims)
        .expect("roofline t1.58");

    assert_eq!(dense.total_flops, ternary.total_flops);
    assert!(
        ternary.hbm_bytes_total < dense.hbm_bytes_total,
        "packed t1.58 must move fewer HBM bytes than dense BF16: t1.58={} vs bf16={}",
        ternary.hbm_bytes_total,
        dense.hbm_bytes_total
    );
    assert!(
        ternary.arithmetic_intensity > dense.arithmetic_intensity,
        "packed t1.58 must raise arithmetic intensity vs dense BF16: t1.58={} vs bf16={}",
        ternary.arithmetic_intensity,
        dense.arithmetic_intensity
    );

    // Also verify the CLI `strata roofline examples/train_tiny_lm.str --target a100 --dims B=8,T=2048,D=1024` command.
    let bin = env!("CARGO_BIN_EXE_strata");
    let lm_path = repo_root().join("examples/train_tiny_lm.str");
    let rf_cmd = Command::new(bin)
        .args([
            "roofline",
            lm_path.to_str().expect("utf8"),
            "--target",
            "a100",
            "--dims",
            "B=8,T=2048,D=1024",
        ])
        .output()
        .expect("run strata roofline");
    assert!(
        rf_cmd.status.success(),
        "strata roofline on train_tiny_lm.str failed: {}",
        String::from_utf8_lossy(&rf_cmd.stderr)
    );
    let stdout = String::from_utf8_lossy(&rf_cmd.stdout);
    assert!(stdout.contains("@tiny_lm_dense_bf16_ffn"));
    assert!(stdout.contains("@tiny_lm_t158_ffn"));
    assert!(stdout.contains("A100-80GB-SXM"));
}
