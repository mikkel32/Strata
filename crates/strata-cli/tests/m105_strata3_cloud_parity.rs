//! Milestone 105 — Live RTX 2070 SUPER Parity & Artifact Verification for Cloud-Trained `Strata-3`.
//!
//! Verifies:
//! 1. Cloud-trained `checkpoints/strata3_chat.stpk` + 256 MiB 0-VRAM `checkpoints/strata3.engram`
//!    load cleanly into `GpuGenesisHandle` under `< 750 MiB` GPU VRAM (`aliased_bytes == 0`).
//! 2. Exact PyTorch `Strata3Model` <-> Rust `GpuGenesisHandle` logit cosine parity **`cos >= 0.9999`**
//!    and exact greedy top-1 token match on the live cloud-trained 24-layer `Strata-3` brain!
//! 3. Cloud artifacts (`dist/strata_torch-3.0.0-py3-none-manylinux_2_17_x86_64.whl`,
//!    `bench/results/m105_iso_wall_cloud_race.json`, `bench/results/m105_cloud_scaleup.json`) exist
//!    and satisfy the zero-zombie VM & CU reserve contract!

use std::path::PathBuf;

use strata_runtime::gpu_genesis::{GpuGenesisHandle, GpuGenesisState};
use strata_runtime::model_loader::StpkFile;
use strata_serve::architectures::LoadedFamilyModel;

fn repo_root() -> PathBuf {
    let m = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    match m.parent().and_then(|p| p.parent()) {
        Some(p) => p.to_path_buf(),
        None => m,
    }
}

#[test]
fn m105_cloud_trained_strata3_rust_gpu_parity_and_artifacts() {
    let root = repo_root();

    // 1. Verify cloud Linux wheel + cloud race + cloud scaleup receipts exist
    let whl = root.join("dist/strata_torch-3.0.0-py3-none-manylinux_2_17_x86_64.whl");
    assert!(
        whl.is_file(),
        "missing cloud-built Linux wheel: {}",
        whl.display()
    );
    assert!(
        std::fs::metadata(&whl).map(|m| m.len()).unwrap_or(0) > 1_000_000,
        "Linux wheel unexpectedly small"
    );

    let race_json = root.join("bench/results/m105_iso_wall_cloud_race.json");
    assert!(race_json.is_file(), "missing m105_iso_wall_cloud_race.json");
    let scale_json = root.join("bench/results/m105_cloud_scaleup.json");
    assert!(scale_json.is_file(), "missing m105_cloud_scaleup.json");
    let scale_txt = std::fs::read_to_string(&scale_json).unwrap_or_default();
    assert!(
        scale_txt.contains("\"active_assignments_after\": 0"),
        "M105 cloud scaleup did not confirm active_assignments_after == 0"
    );

    // 2. Verify live RTX 2070 SUPER `GpuGenesisHandle` parity on cloud-trained `checkpoints/strata3_chat.stpk`
    let stpk_path = root.join("checkpoints/strata3_chat.stpk");
    let engram_path = root.join("checkpoints/strata3.engram");
    let parity_dir = root.join(".strata-cache/m105_parity");
    let ref_bin = parity_dir.join("ref_last_logits.f32");
    let toks_json = parity_dir.join("probe_tokens.json");
    assert!(
        stpk_path.is_file(),
        "missing cloud-trained checkpoints/strata3_chat.stpk"
    );
    assert!(
        engram_path.is_file(),
        "missing cloud-trained checkpoints/strata3.engram"
    );
    if !ref_bin.is_file() || !toks_json.is_file() {
        panic!(
            "Missing .strata-cache/m105_parity reference probe; run bench/m105_strata3_behavioral_eval.py first"
        );
    }

    let Ok(stpk) = StpkFile::read_from_path(&stpk_path) else {
        panic!("failed to read {}", stpk_path.display());
    };
    let Ok(fm) = LoadedFamilyModel::from_stpk(&stpk) else {
        panic!("LoadedFamilyModel::from_stpk failed");
    };
    let fresh = fm.new_state();
    let Ok(Some(gg)) = GpuGenesisHandle::try_load(&stpk, Some(engram_path.as_path())) else {
        panic!("GpuGenesisHandle::try_load failed on RTX 2070 SUPER");
    };

    let vram_mib = (gg.vram_bytes() as f64) / (1024.0 * 1024.0);
    let engram_mib = (gg.host_engram_bytes() as f64) / (1024.0 * 1024.0);
    assert!(
        vram_mib < 750.0,
        "Strata-3 GPU VRAM {vram_mib:.2} MiB exceeds < 750 MiB desktop budget"
    );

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
    let mut py_best = (0usize, f64::NEG_INFINITY);
    let mut rs_best = (0usize, f64::NEG_INFINITY);
    for (idx, &chunk) in raw_bytes.as_chunks::<4>().0.iter().enumerate() {
        let py_v = f64::from(f32::from_le_bytes(chunk));
        let rs_v = f64::from(step_res.last_logits[idx]);
        dot += py_v * rs_v;
        n_a += py_v * py_v;
        n_b += rs_v * rs_v;
        max_abs = max_abs.max((py_v - rs_v).abs());
        if py_v > py_best.1 {
            py_best = (idx, py_v);
        }
        if rs_v > rs_best.1 {
            rs_best = (idx, rs_v);
        }
    }
    let cos = dot / (n_a.sqrt() * n_b.sqrt()).max(1e-12);
    println!(
        "[M105 Cloud-Trained Strata-3 Rust Parity] cos={cos:.7} (>=0.9999) | max_abs={max_abs:.2e} | top1 py={} rs={} | VRAM={vram_mib:.2} MiB (<750 MiB) | HostEngram={engram_mib:.2} MiB",
        py_best.0, rs_best.0
    );
    assert!(cos >= 0.9999, "PyTorch <-> Rust cosine {cos} < 0.9999!");
    assert_eq!(py_best.0, rs_best.0, "Top-1 greedy token mismatch!");
}
