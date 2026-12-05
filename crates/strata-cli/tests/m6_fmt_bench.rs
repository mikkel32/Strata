use std::fs;
use std::path::PathBuf;
use std::process::Command;

use strata_cli::compile_source;
use strata_syntax::format_source;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn strata_fmt_is_idempotent_and_preserves_compilability_across_repo() {
    let root = repo_root();
    let targets = [
        "examples/matmul.str",
        "examples/autodiff_mlp.str",
        "examples/moe_jagged.str",
        "examples/megakernel_step.str",
        "examples/train_tiny_lm.str",
        "std/nn.str",
        "std/quant.str",
        "std/optim.str",
        "bench/suites/dense_bf16_gemm.str",
        "bench/suites/ternary_t158_linear.str",
        "bench/suites/sparse_moe_top2.str",
        "bench/suites/transformer_step.str",
    ];

    for rel in targets {
        let full = root.join(rel);
        let src = fs::read_to_string(&full).expect("read .str file");
        let first = format_source(&src).expect("first format_source");
        let second = format_source(&first).expect("second format_source");
        assert_eq!(
            first, second,
            "formatter must be strictly idempotent on {rel}"
        );

        // Formatted code must still parse, typecheck, and verify in TensorIR.
        let path_str = full.to_string_lossy().into_owned();
        compile_source(&path_str, &first, false).expect("formatted code must compile cleanly");
    }

    // Verify `strata fmt --check` passes on canonically formatted std/ and bench/suites/ files.
    let bin = env!("CARGO_BIN_EXE_strata");
    let check_ok = Command::new(bin)
        .args([
            "fmt",
            "--check",
            root.join("std/nn.str").to_str().expect("utf8"),
            root.join("std/quant.str").to_str().expect("utf8"),
            root.join("std/optim.str").to_str().expect("utf8"),
            root.join("bench/suites/dense_bf16_gemm.str")
                .to_str()
                .expect("utf8"),
            root.join("bench/suites/ternary_t158_linear.str")
                .to_str()
                .expect("utf8"),
            root.join("bench/suites/sparse_moe_top2.str")
                .to_str()
                .expect("utf8"),
            root.join("bench/suites/transformer_step.str")
                .to_str()
                .expect("utf8"),
        ])
        .output()
        .expect("run strata fmt --check");
    assert!(
        check_ok.status.success(),
        "strata fmt --check failed: {}",
        String::from_utf8_lossy(&check_ok.stderr)
    );
}

#[test]
fn strata_bench_emits_measured_json_and_markdown_reports() {
    let bin = env!("CARGO_BIN_EXE_strata");
    let root = repo_root();
    let suite_dir = root.join("bench/suites");

    let out_json = Command::new(bin)
        .args([
            "bench",
            suite_dir.to_str().expect("utf8"),
            "--format",
            "json",
            "--target",
            "a100",
            "--iters",
            "2",
        ])
        .output()
        .expect("run strata bench --format json");
    assert!(
        out_json.status.success(),
        "strata bench json failed: {}",
        String::from_utf8_lossy(&out_json.stderr)
    );
    let json_text = String::from_utf8_lossy(&out_json.stdout);
    assert!(json_text.contains("\"name\": \"dense_bf16_gemm\""));
    assert!(json_text.contains("\"name\": \"ternary_t158_linear\""));
    assert!(json_text.contains("\"name\": \"sparse_moe_top2\""));
    assert!(json_text.contains("\"name\": \"transformer_step\""));
    assert!(json_text.contains("\"cpu_oracle_median_us\":"));
    assert!(json_text.contains("\"ptx_bytes\":"));

    let out_md = Command::new(bin)
        .args([
            "bench",
            suite_dir.to_str().expect("utf8"),
            "--format",
            "markdown",
            "--iters",
            "1",
        ])
        .output()
        .expect("run strata bench --format markdown");
    assert!(
        out_md.status.success(),
        "strata bench markdown failed: {}",
        String::from_utf8_lossy(&out_md.stderr)
    );
    let md_text = String::from_utf8_lossy(&out_md.stdout);
    assert!(md_text.contains("# Strata Benchmark Report"));
    assert!(md_text.contains("`dense_bf16_gemm`"));
    assert!(md_text.contains("`ternary_t158_linear`"));
    assert!(md_text.contains("`sparse_moe_top2`"));
    assert!(md_text.contains("`transformer_step`"));
}
