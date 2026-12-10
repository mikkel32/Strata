//! Milestone 104 — Unified `Strata-3` Synthesis: Native `.str` IR Verify & Live Rust `GpuGenesisHandle` Parity (`cos >= 0.9999`).

use std::path::PathBuf;

use strata_ir::{lower_program, verify as verify_ir};
use strata_runtime::gpu_genesis::{GpuGenesisHandle, GpuGenesisState};
use strata_runtime::model_loader::StpkFile;
use strata_serve::architectures::LoadedFamilyModel;
use strata_syntax::parse;
use strata_types::check_program;

fn repo_root() -> PathBuf {
    let m = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    match m.parent().and_then(|p| p.parent()) {
        Some(p) => p.to_path_buf(),
        None => m,
    }
}

#[test]
fn m104_strata3_native_str_and_rust_gpu_parity() {
    let root = repo_root();

    // 1. Verify `examples/strata3_native.str` compiles cleanly through syntax -> types -> TensorIR -> verify
    let str_path = root.join("examples/strata3_native.str");
    let src = std::fs::read_to_string(&str_path).unwrap_or_default();
    assert!(!src.is_empty(), "missing examples/strata3_native.str");
    let Ok(prog) = parse(&src) else {
        panic!("examples/strata3_native.str failed parse");
    };
    let Ok(typed) = check_program(&prog) else {
        panic!("examples/strata3_native.str failed typecheck");
    };
    let Ok(module) = lower_program(&typed) else {
        panic!("examples/strata3_native.str failed IR lower");
    };
    assert!(
        verify_ir(&module).is_ok(),
        "examples/strata3_native.str failed IR verify"
    );
    println!(
        "[M104 Native .str] examples/strata3_native.str parsed, typechecked, lowered, & verified ({} fn)",
        module.functions.len()
    );

    // 2. Verify live Rust `GpuGenesisHandle` parity (`cos >= 0.9999`) against PyTorch `Strata3Model`
    let smoke_dir = root.join(".strata-cache/m104_smoke");
    let stpk_path = smoke_dir.join("strata3_smoke.stpk");
    let engram_path = smoke_dir.join("strata3_smoke.engram");
    let ref_bin = smoke_dir.join("ref_last_logits.f32");
    let toks_json = smoke_dir.join("probe_tokens.json");
    if !stpk_path.is_file() || !ref_bin.is_file() {
        println!(
            "[M104 Parity] Smoke artifacts not generated yet; run bench/m104_architecture_verdict.py first."
        );
        return;
    }

    let Ok(stpk) = StpkFile::read_from_path(&stpk_path) else {
        panic!("failed to open {}", stpk_path.display());
    };
    let Ok(fm) = LoadedFamilyModel::from_stpk(&stpk) else {
        panic!("LoadedFamilyModel::from_stpk failed");
    };
    let fresh = fm.new_state();
    let engram_opt = if engram_path.is_file() {
        Some(engram_path.as_path())
    } else {
        None
    };
    let Ok(Some(gg)) = GpuGenesisHandle::try_load(&stpk, engram_opt) else {
        panic!("GpuGenesisHandle::try_load failed on CUDA GPU");
    };

    let toks_str = std::fs::read_to_string(&toks_json).unwrap_or_default();
    let tokens: Vec<u32> = toks_str
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .filter_map(|s| s.trim().parse::<u32>().ok())
        .collect();
    assert!(!tokens.is_empty());

    let gstate = GpuGenesisState {
        ssm_state: fresh.ssm_state,
        conv_state: fresh.conv_state,
        hidden: fresh.hidden,
        logits: fresh.logits,
        seq_len: fresh.seq_len,
        episodic_ctx: fresh.episodic_ctx,
        episodic_ngrams: fresh.episodic_ngrams,
    };
    let Ok(step_res) = gg.step_chunk(&tokens, gstate, false, false) else {
        panic!("GpuGenesisHandle::step_chunk failed");
    };

    let raw_bytes = std::fs::read(&ref_bin).unwrap_or_default();
    assert_eq!(raw_bytes.len(), step_res.last_logits.len() * 4);
    let mut dot = 0.0_f64;
    let mut n_a = 0.0_f64;
    let mut n_b = 0.0_f64;
    let mut max_abs = 0.0_f64;
    for (idx, &chunk) in raw_bytes.as_chunks::<4>().0.iter().enumerate() {
        let py_v = f64::from(f32::from_le_bytes(chunk));
        let rs_v = f64::from(step_res.last_logits[idx]);
        dot += py_v * rs_v;
        n_a += py_v * py_v;
        n_b += rs_v * rs_v;
        max_abs = max_abs.max((py_v - rs_v).abs());
    }
    let cos = dot / (n_a.sqrt() * n_b.sqrt()).max(1e-12);
    let vram_mib = (gg.vram_bytes() as f64) / (1024.0 * 1024.0);
    println!(
        "[M104 Rust GpuGenesisHandle Parity] cos={cos:.7} (>=0.9999) | max_abs={max_abs:.2e} | VRAM={vram_mib:.2} MiB | HostEngram={:.2} MiB",
        (gg.host_engram_bytes() as f64) / (1024.0 * 1024.0)
    );
    assert!(cos >= 0.9999, "PyTorch <-> Rust cosine {cos} < 0.9999!");
}
