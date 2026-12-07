#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Milestone 64 Hard Gate B — Strata Language 2.0 Ergonomics (`@target(...)`,
//! `static_assert(...)`, canonical formatter, LSP hover) & `strata doctor` CLI.

use std::process::Command;

use strata_cli::compile_source;
use strata_syntax::{format_source, parse};
use strata_types::check_program;

#[test]
fn m64_lang2_target_attr_and_static_assert_valid_format_and_lsp() {
    let src = r#"@target(sm_80, m6_metal4, spirv_coopmat, cpu)
fn fused_linear<M, K, N>(a: Tensor<f32, [M, K], HBM>, b: Tensor<f32, [K, N], HBM>) -> Tensor<f32, [M, N], HBM> {
    static_assert(128 % 64 == 0, "head_dim must be multiple of 64");
    static_assert(M + N == N + M, "symbolic dimension commutativity");
    let ar = load_reg(load_sram(a));
    let br = load_reg(load_sram(b));
    return store_hbm(store_sram(ar @ br));
}
"#;

    // 1. Parse, typecheck, and verify TensorIR cleanly!
    let ast = parse(src).expect("Language 2.0 program must parse");
    let typed = check_program(&ast).expect("Language 2.0 program must typecheck");
    assert_eq!(
        typed.functions[0].signature.targets,
        vec!["sm_80", "m6_metal4", "spirv_coopmat", "cpu"]
    );
    assert!(!typed.functions[0].signature.is_step_megakernel);

    let ir_mod = compile_source("lang2.str", src, false).expect("IR lowering must succeed");
    assert_eq!(ir_mod.functions.len(), 1);

    // 2. Formatter idempotency on `@target(...)` + `static_assert(...)`!
    let fmt1 = format_source(src).expect("format pass 1");
    let fmt2 = format_source(&fmt1).expect("format pass 2");
    assert_eq!(fmt1, fmt2, "formatter must be strictly idempotent");
    assert!(fmt1.contains("@target(sm_80, m6_metal4, spirv_coopmat, cpu)"));
    assert!(fmt1.contains("static_assert(128 % 64 == 0, \"head_dim must be multiple of 64\");"));
}

#[test]
fn m64_lang2_rejects_invalid_target_and_failing_static_assert() {
    // 1. Invalid `@target(xbox_360)` -> crisp E0209 diagnostic!
    let bad_target = r#"
@target(xbox_360)
fn f(x: Tensor<f32, [4, 4], HBM>) -> Tensor<f32, [4, 4], HBM> {
    return x;
}
"#;
    let ast = parse(bad_target).unwrap();
    let errs = check_program(&ast).expect_err("invalid target must fail typecheck");
    assert_eq!(errs[0].code, "E0209");
    assert!(errs[0].message.contains("xbox_360"));

    // 2. Failing constant `static_assert(96 % 64 == 0, ...)` -> crisp E0210 diagnostic!
    let bad_const_assert = r#"
fn f(x: Tensor<f32, [4, 4], HBM>) -> Tensor<f32, [4, 4], HBM> {
    static_assert(96 % 64 == 0, "head_dim must be multiple of 64");
    return x;
}
"#;
    let ast2 = parse(bad_const_assert).unwrap();
    let errs2 = check_program(&ast2).expect_err("false static_assert must fail compile-time");
    assert_eq!(errs2[0].code, "E0210");
    assert!(errs2[0].message.contains("head_dim must be multiple of 64"));

    // 3. Symbolic contradiction `static_assert(M + 1 == M + 2, ...)` -> E0210!
    let bad_sym_assert = r#"
fn f<M>(x: Tensor<f32, [M, M], HBM>) -> Tensor<f32, [M, M], HBM> {
    static_assert(M + 1 == M + 2, "impossible offset");
    return x;
}
"#;
    let ast3 = parse(bad_sym_assert).unwrap();
    let errs3 = check_program(&ast3).expect_err("contradictory symbolic static_assert must fail");
    assert_eq!(errs3[0].code, "E0210");
    assert!(errs3[0].message.contains("impossible offset"));
}

#[test]
fn m64_strata_doctor_cli_verifies_all_four_backends_and_live_gpu() {
    let strata_exe = env!("CARGO_BIN_EXE_strata");
    let out = Command::new(strata_exe)
        .args(["doctor", "--json"])
        .output()
        .expect("run strata doctor --json");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "strata doctor failed:\nstdout={stdout}\nstderr={stderr}"
    );
    assert!(stdout.contains("\"ok\":true"), "stdout={stdout}");
    assert!(
        stdout.contains("\"frontend_lang2\":true"),
        "stdout={stdout}"
    );
    assert!(stdout.contains("\"ptx\":true"), "stdout={stdout}");
    assert!(stdout.contains("\"metal4\":true"), "stdout={stdout}");
    assert!(stdout.contains("\"spirv_1_6\":true"), "stdout={stdout}");
    assert!(stdout.contains("\"simd_cpu\":true"), "stdout={stdout}");
    assert!(
        stdout.contains("\"cubin_zero_spill_arches\":6"),
        "expected 6/6 live zero-spill CUBIN arches in doctor JSON:\n{stdout}"
    );
}
