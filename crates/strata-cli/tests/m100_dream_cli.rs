//! Milestone 100 — `strata dream` CLI & Real Executable Verifier Integration Test.

use std::path::PathBuf;
use std::process::Command;

fn repo_root() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    match manifest.parent().and_then(|p| p.parent()) {
        Some(p) => p.to_path_buf(),
        None => manifest,
    }
}

#[test]
fn m100_strata_dream_cli_help_and_self_test() {
    let bin = env!("CARGO_BIN_EXE_strata");
    let root = repo_root();

    // 1. Help text renders cleanly
    let Ok(help) = Command::new(bin)
        .current_dir(&root)
        .args(["dream", "--help"])
        .output()
    else {
        panic!("failed to execute strata dream --help");
    };
    assert!(
        help.status.success(),
        "strata dream --help failed: {}",
        String::from_utf8_lossy(&help.stderr)
    );
    let stdout = String::from_utf8_lossy(&help.stdout);
    assert!(
        stdout.contains("strata dream") && stdout.contains("--self-test"),
        "unexpected help output: {stdout}"
    );

    // 2. Unknown argument rejected with exit code 2
    let Ok(bad) = Command::new(bin)
        .current_dir(&root)
        .args(["dream", "--bogus-flag"])
        .output()
    else {
        panic!("failed to execute strata dream --bogus-flag");
    };
    assert!(!bad.status.success(), "expected failure on unknown flag");

    // 3. Real Python + Strata TensorIR (`strata check` memory-tier) + Exact Math verifier self-test
    let Ok(st) = Command::new(bin)
        .current_dir(&root)
        .args(["dream", "--self-test"])
        .output()
    else {
        panic!("failed to execute strata dream --self-test");
    };
    let st_out = String::from_utf8_lossy(&st.stdout);
    let st_err = String::from_utf8_lossy(&st.stderr);
    assert!(
        st.status.success(),
        "strata dream --self-test failed:\nstdout={st_out}\nstderr={st_err}"
    );
    assert!(
        st_out.contains("\"self_test\": \"PASS\""),
        "expected PASS in self-test JSON: {st_out}"
    );
    println!("[M100 CLI] strata dream --self-test PASS:\n{st_out}");
}
