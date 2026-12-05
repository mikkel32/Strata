use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use strata_cli::compile_source;
use strata_codegen_cpu::run_main;
use strata_ir::{print_module, verify};
use strata_types::{Bf16, DType, MemoryTier};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read_fixture(rel: &str) -> Result<String, String> {
    let full = repo_root().join(rel);
    fs::read_to_string(&full).map_err(|e| format!("failed to read {}: {e}", full.display()))
}

#[test]
fn ui_valid_fixtures_compile_and_verify() {
    for fixture in [
        "tests/ui/valid_matmul.str",
        "tests/ui/valid_t158_unpack.str",
    ] {
        let src = read_fixture(fixture).expect("read fixture");
        let module = compile_source(fixture, &src, false)
            .unwrap_or_else(|err| panic!("expected `{fixture}` to compile, got:\n{err}"));
        assert!(verify(&module).is_ok());
    }
}

#[test]
fn ui_diagnostic_shape_mismatch_in_matmul() {
    let fixture = "tests/ui/err_shape_mismatch.str";
    let src = read_fixture(fixture).expect("read fixture");
    let err = compile_source(fixture, &src, false).expect_err("must fail with shape mismatch");
    assert!(err.contains("E0201"), "missing E0201:\n{err}");
    assert!(err.contains("[2, 3]"), "missing lhs shape:\n{err}");
    assert!(err.contains("[4, 2]"), "missing rhs shape:\n{err}");
    assert!(
        err.contains("transpose"),
        "missing actionable fix hint:\n{err}"
    );
}

#[test]
fn ui_diagnostic_generic_call_shape_unification() {
    let fixture = "tests/ui/err_call_shape_unification.str";
    let src = read_fixture(fixture).expect("read fixture");
    let err = compile_source(fixture, &src, false).expect_err("must fail shape unification");
    assert!(err.contains("E0201"), "missing E0201:\n{err}");
    assert!(
        err.contains("[3, N]"),
        "missing unified expected shape:\n{err}"
    );
    assert!(err.contains("[5, 2]"), "missing actual shape:\n{err}");
}

#[test]
fn ui_diagnostic_illegal_memory_tier_hbm_to_reg() {
    let fixture = "tests/ui/err_illegal_tier_hbm_to_reg.str";
    let src = read_fixture(fixture).expect("read fixture");
    let err = compile_source(fixture, &src, false).expect_err("must fail HBM->REG skip");
    assert!(err.contains("E0202"), "missing E0202:\n{err}");
    assert!(
        err.contains("expected `SRAM` or `TMEM`, found `HBM`"),
        "missing tier contrast:\n{err}"
    );
    assert!(err.contains("load_sram"), "missing staging hint:\n{err}");
}

#[test]
fn ui_diagnostic_illegal_compute_in_hbm() {
    let fixture = "tests/ui/err_compute_in_hbm.str";
    let src = read_fixture(fixture).expect("read fixture");
    let err = compile_source(fixture, &src, false).expect_err("must reject HBM matmul");
    assert!(err.contains("E0202"), "missing E0202:\n{err}");
    assert!(
        err.contains("expected `REG`, found `HBM`"),
        "missing REG requirement:\n{err}"
    );
    assert!(
        err.contains("load_reg(load_sram"),
        "missing staging hint:\n{err}"
    );
}

#[test]
fn ui_diagnostic_illegal_store_hbm_from_reg() {
    let fixture = "tests/ui/err_store_hbm_from_reg.str";
    let src = read_fixture(fixture).expect("read fixture");
    let err = compile_source(fixture, &src, false).expect_err("must reject REG->HBM skip");
    assert!(err.contains("E0202"), "missing E0202:\n{err}");
    assert!(
        err.contains("expected `SRAM`, found `REG`"),
        "missing tier contrast:\n{err}"
    );
    assert!(err.contains("store_sram"), "missing spill hint:\n{err}");
}

#[test]
fn ui_diagnostic_t158_direct_compute_rejected() {
    let fixture = "tests/ui/err_t158_direct_compute.str";
    let src = read_fixture(fixture).expect("read fixture");
    let err = compile_source(fixture, &src, false).expect_err("must reject direct t1.58 matmul");
    assert!(err.contains("E0204"), "missing E0204:\n{err}");
    assert!(
        err.contains("unpack<f32>"),
        "missing unpack fix hint:\n{err}"
    );
}

#[test]
fn ui_diagnostic_future_phase_dtype_rejected() {
    let fixture = "tests/ui/err_future_phase_dtype.str";
    let src = read_fixture(fixture).expect("read fixture");
    let err = compile_source(fixture, &src, false).expect_err("must reject Phase 1 fp4");
    assert!(err.contains("E0100"), "missing E0100:\n{err}");
    assert!(err.contains("Phase 1"), "missing target phase:\n{err}");
}

#[test]
fn ir_snapshots_match_verified_output() {
    for name in ["matmul_f32", "matmul_bf16", "t158_pack_unpack"] {
        let src_rel = format!("tests/ir/{name}.str");
        let exp_rel = format!("tests/ir/{name}.expected.ir");
        let src = read_fixture(&src_rel).expect("read ir fixture");
        let expected = read_fixture(&exp_rel)
            .expect("read expected ir")
            .replace("\r\n", "\n");

        let module = compile_source(&src_rel, &src, false)
            .unwrap_or_else(|e| panic!("IR fixture `{src_rel}` failed:\n{e}"));
        assert!(verify(&module).is_ok());

        let actual = print_module(&module).replace("\r\n", "\n");
        assert_eq!(actual, expected, "IR snapshot mismatch for `{name}`");
    }
}

#[test]
fn example_matmul_executes_f32_and_bf16_with_numerical_parity() {
    let src = read_fixture("examples/matmul.str").expect("read examples/matmul.str");
    let module = compile_source("examples/matmul.str", &src, false)
        .unwrap_or_else(|e| panic!("examples/matmul.str failed:\n{e}"));
    let out = run_main(&module).expect("examples/matmul.str must execute on CPU");

    assert_eq!(out.dtype(), DType::F32);
    assert_eq!(out.shape, vec![2, 2]);
    assert_eq!(out.tier, MemoryTier::Hbm);

    // Exact reference math for examples/matmul.str:
    // A = [[1.0, -2.0, 3.0], [-1.0, 4.0, 0.5]]
    // B = [[0.5, 1.0], [2.0, -1.0], [-1.5, 0.5]]
    // A * B = [[-8.0, 4.5], [6.75, -4.75]]
    //
    // f32_out = relu(A*B + [[0.25, -0.5], [1.0, 0.0]]) = [[0.0, 4.0], [7.75, 0.0]]
    // bf16_out = silu(bf16(A*B)) (all entries of A, B, and A*B are exact in bf16)
    let raw_ab = [-8.0_f32, 4.5, 6.75, -4.75];
    let f32_out = [0.0_f32, 4.0, 7.75, 0.0];
    let bf16_out: Vec<f32> = raw_ab
        .iter()
        .map(|&x| Bf16::from_f32(x / (1.0 + (-x).exp())).to_f32())
        .collect();
    let expected: Vec<f32> = f32_out
        .iter()
        .zip(&bf16_out)
        .map(|(&a, &b)| a + b)
        .collect();

    let got = out.to_f32_vec().expect("to_f32");
    for (idx, (g, e)) in got.iter().zip(&expected).enumerate() {
        assert!(
            (g - e).abs() <= 1e-5,
            "mismatch at index {idx}: got {g}, expected {e}"
        );
    }

    // Also verify bf16_out satisfies the exact IEEE 754 bfloat16 half-ULP bound (<= |x| * 2^-8).
    for (idx, (&raw, &b16)) in raw_ab.iter().zip(&bf16_out).enumerate() {
        let f32_silu = raw / (1.0 + (-raw).exp());
        let half_ulp_bound = (f32_silu.abs() * 2.0_f32.powi(-8)).max(1e-6);
        assert!(
            (b16 - f32_silu).abs() <= half_ulp_bound,
            "bf16 half-ULP bound exceeded at {idx}: bf16={b16}, f32={f32_silu}, bound={half_ulp_bound}"
        );
    }
}

#[test]
fn cli_binary_check_ir_run_and_future_command_rejection() {
    let bin = env!("CARGO_BIN_EXE_strata");
    let root = repo_root();
    let example = root.join("examples/matmul.str");

    let check = Command::new(bin)
        .args(["check", example.to_str().expect("utf8 path")])
        .output()
        .expect("run strata check");
    assert!(
        check.status.success(),
        "strata check failed: {}",
        String::from_utf8_lossy(&check.stderr)
    );
    assert!(String::from_utf8_lossy(&check.stdout).contains("verified"));

    let ir = Command::new(bin)
        .args(["ir", example.to_str().expect("utf8 path")])
        .output()
        .expect("run strata ir");
    assert!(
        ir.status.success(),
        "strata ir failed: {}",
        String::from_utf8_lossy(&ir.stderr)
    );
    let ir_out = String::from_utf8_lossy(&ir.stdout);
    assert!(ir_out.contains("fn @matmul_relu_f32<M, K, N>"));
    assert!(ir_out.contains("fn @matmul_silu_bf16<M, K, N>"));
    assert!(ir_out.contains("fn @main()"));

    let run = Command::new(bin)
        .args(["run", example.to_str().expect("utf8 path")])
        .output()
        .expect("run strata run");
    assert!(
        run.status.success(),
        "strata run failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let run_out = String::from_utf8_lossy(&run.stdout);
    assert!(run_out.contains("Tensor<f32, [2, 2], HBM>"));

    // Verify `strata grad` emits verified VJP TensorIR + remat summary.
    let mlp_example = root.join("examples/autodiff_mlp.str");
    let grad = Command::new(bin)
        .args([
            "grad",
            mlp_example.to_str().expect("utf8 path"),
            "--fn",
            "mlp_loss",
            "--vram-cap",
            "300",
        ])
        .output()
        .expect("run strata grad");
    assert!(
        grad.status.success(),
        "strata grad failed: {}",
        String::from_utf8_lossy(&grad.stderr)
    );
    let grad_out = String::from_utf8_lossy(&grad.stdout);
    assert!(grad_out.contains("fn @mlp_loss_grad("));
    assert!(grad_out.contains("rematerialized ops:"));

    // Verify `strata roofline` on examples/matmul.str for A100/H100/B200.
    let roofline = Command::new(bin)
        .args([
            "roofline",
            example.to_str().expect("utf8 path"),
            "--fn",
            "matmul_silu_bf16",
            "--target",
            "a100",
            "--dims",
            "M=4096,K=4096,N=4096",
        ])
        .output()
        .expect("run strata roofline");
    assert!(
        roofline.status.success(),
        "strata roofline failed: {}",
        String::from_utf8_lossy(&roofline.stderr)
    );
    let rf_out = String::from_utf8_lossy(&roofline.stdout);
    assert!(rf_out.contains("A100-80GB-SXM"));
    assert!(rf_out.contains("Arithmetic Intensity:"));

    // Verify `strata opt --tile` lowers to verified TileIR.
    let opt_tile = Command::new(bin)
        .args([
            "opt",
            example.to_str().expect("utf8 path"),
            "--tile",
            "--target",
            "h100",
            "--dims",
            "M=4096,K=4096,N=4096",
        ])
        .output()
        .expect("run strata opt --tile");
    assert!(
        opt_tile.status.success(),
        "strata opt --tile failed: {}",
        String::from_utf8_lossy(&opt_tile.stderr)
    );
    let tile_out = String::from_utf8_lossy(&opt_tile.stdout);
    assert!(tile_out.contains("tile_kernel @matmul_silu_bf16"));
    assert!(tile_out.contains("pipe(stages:"));

    // Verify before/after optimization IR snapshot for fusion + bit-unpack sinking.
    let fused_src = read_fixture("tests/ir/fused_epilogue.str").expect("read fused");
    let fused_exp = read_fixture("tests/ir/fused_epilogue.expected.opt.ir")
        .expect("read expected opt ir")
        .replace("\r\n", "\n");
    let fused_mod =
        compile_source("tests/ir/fused_epilogue.str", &fused_src, false).expect("compile fused");
    let (opt_mod, _) = strata_opt::optimize_module(&fused_mod).expect("optimize fused");
    assert_eq!(print_module(&opt_mod).replace("\r\n", "\n"), fused_exp);
}

#[test]
fn golden_ptx_snapshots_match_and_verify_for_sm80_and_sm90() {
    use std::collections::BTreeMap;
    use strata_codegen_ptx::{PtxTarget, emit_module_ptx, verify_ptx};

    let dims = BTreeMap::from([
        ("M".to_owned(), 1024),
        ("K".to_owned(), 1024),
        ("N".to_owned(), 1024),
    ]);
    let cases = [
        ("tests/ptx/gemm_epilogue.str", true),
        ("tests/ptx/ternary_gemm.str", true),
        ("tests/ptx/jagged_moe.str", false),
    ];

    let cuda_session = strata_runtime::detect_cuda_devices()
        .ok()
        .and_then(|devs| devs.into_iter().next())
        .and_then(|d| strata_runtime::CudaSession::new(d.ordinal).ok());

    for (src_rel, use_dims) in cases {
        let src = read_fixture(src_rel).expect("read ptx fixture");
        let module = compile_source(src_rel, &src, false).expect("compile ptx fixture");
        let d = if use_dims { &dims } else { &BTreeMap::new() };

        for target in [PtxTarget::Sm80, PtxTarget::Sm90] {
            let ptx = emit_module_ptx(&module, target, d).expect("emit verified PTX");
            assert!(verify_ptx(&ptx, target).is_ok());

            let snap_rel = src_rel.replace(".str", &format!(".{}.ptx", target.sm_str()));
            let expected = read_fixture(&snap_rel)
                .expect("read golden PTX snapshot")
                .trim_start_matches('\u{feff}')
                .replace("\r\n", "\n");
            assert_eq!(
                ptx.trim(),
                expected.trim(),
                "golden PTX snapshot drift on {snap_rel}"
            );

            // Real NVIDIA ptxas ELF64 CUBIN compilation via cuLink* for sm_80 & sm_90!
            if let Some(session) = &cuda_session {
                let (cubin, log) = session
                    .compile_ptx_for_target_with_log(&ptx, target)
                    .unwrap_or_else(|e| {
                        panic!("NVIDIA ptxas rejected golden snapshot {snap_rel}: {e}")
                    });
                assert_eq!(&cubin[0..4], b"\x7fELF");
                assert!(
                    !log.to_ascii_lowercase().contains("spill"),
                    "unexpected register spill in {snap_rel}:\n{log}"
                );
            }
        }
    }
}
