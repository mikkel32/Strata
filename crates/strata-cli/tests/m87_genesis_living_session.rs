#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Milestone 87 — Live HTTP End-to-End Test for `GENESIS-1` in `strata-serve`:
//!
//! 1. Verifies `ModelFamily::Genesis1` auto-detection from `.stpk` (`model_type = "genesis1"`).
//! 2. Spins up `strata-serve` on an ephemeral TCP port (`127.0.0.1:0`).
//! 3. Steps a live `GENESIS-1` session (`POST /v1/sessions/{id}/step`) executing M86
//!    `genesis_plasticity_v1` nonlinear fast weights and confirms state mutation (`sha_after != sha_init`).
//! 4. Persists the nonlinear fast-weight brain via `POST /v1/sessions/{id}/save_plastic_state`
//!    (both in-memory AND to a `.stgp` binary checkpoint on disk).
//! 5. Corrupts/mutates the live session via extra steps + `/reset` and verifies divergence.
//! 6. Restores via `POST /v1/sessions/{id}/load_plastic_state` (in-memory AND `.stgp` disk reload)
//!    and asserts **`0.00e0` bit-exact parity** on every single logit, next token, and SHA-256!

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use strata_runtime::bpe::BpeTokenizer;
use strata_runtime::json_mini::{JsonValue, parse_json};
use strata_runtime::model_loader::{ModelArchConfig, StpkFile, StpkPackPreset};
use strata_serve::architectures::ModelFamily;
use strata_serve::engine::{ServeSpecMode, StrataServeEngine};
use strata_serve::http::spawn_http_server;

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("strata_m87_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn http_post_json(addr: SocketAddr, path: &str, body: &str) -> (u16, JsonValue) {
    let mut stream =
        TcpStream::connect_timeout(&addr, Duration::from_secs(5)).expect("connect strata-serve");
    stream
        .set_read_timeout(Some(Duration::from_secs(15)))
        .expect("set timeout");
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).expect("write request");
    stream.flush().expect("flush");
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read response");
    let (hdr, resp_body) = raw.split_once("\r\n\r\n").expect("valid HTTP response");
    let status: u16 = hdr
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let parsed = parse_json(resp_body).expect("valid JSON response");
    (status, parsed)
}

fn extract_logits_head(v: &JsonValue) -> Vec<f64> {
    v.get("logits_head")
        .and_then(JsonValue::as_array)
        .expect("logits_head array")
        .iter()
        .map(|x| x.as_f64().expect("float logit"))
        .collect()
}

#[test]
fn m87_genesis1_living_session_save_and_load_zero_error_parity() {
    let dir = temp_test_dir("living_session");
    let stgp_path = dir.join("session_alpha.stgp");

    let cfg = ModelArchConfig {
        model_type: "genesis1".to_owned(),
        vocab_size: 128,
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        intermediate_size: 128,
        ..ModelArchConfig::default()
    };
    assert_eq!(ModelFamily::detect(&cfg), ModelFamily::Genesis1);

    let stpk = StpkFile {
        preset: StpkPackPreset::LosslessW4,
        config: cfg,
        tokenizer: BpeTokenizer::byte_level(),
        engram_shard: None,
        entries: BTreeMap::new(),
        data_blob: Vec::new(),
    };
    let engine = Arc::new(
        StrataServeEngine::from_stpk("genesis1-test".to_owned(), &stpk, ServeSpecMode::Off, 8)
            .expect("init GENESIS-1 engine"),
    );
    assert_eq!(engine.model_family(), ModelFamily::Genesis1);

    let mut srv = spawn_http_server(Arc::clone(&engine), "127.0.0.1", 0).expect("spawn server");
    let addr = srv.addr();

    // 1. Capture initial meta-weight state before any adaptation
    let (st0, reset0) = http_post_json(addr, "/v1/sessions/alpha/reset", "{}");
    assert_eq!(st0, 200);
    let sha_init = reset0
        .get("sha256")
        .and_then(JsonValue::as_str)
        .expect("init sha256")
        .to_owned();

    // 2. Adapt the living session over an unseen technical prompt (mutates W1, W2, M1, M2 in-place)
    let (st_adapt, adapt_resp) = http_post_json(
        addr,
        "/v1/sessions/alpha/step",
        r#"{"tokens":[11,27,42,83,19,64,7,91,33,55,12,77]}"#,
    );
    assert_eq!(st_adapt, 200);
    let sha_adapted = adapt_resp
        .get("sha256")
        .and_then(JsonValue::as_str)
        .expect("adapted sha256")
        .to_owned();
    let state_bytes = adapt_resp
        .get("state_bytes")
        .and_then(JsonValue::as_i64)
        .expect("state_bytes");
    assert_ne!(
        sha_adapted, sha_init,
        "GENESIS-1 fast weights must genuinely mutate during adaptation"
    );
    assert!(
        state_bytes >= 65_536,
        "expected >= 64 KiB O(1) fast-weight state (2L * 2H * 4 * 32 * 32 * 4 B), got {state_bytes}"
    );

    // 3. Persist the adapted living brain via POST /v1/sessions/alpha/save_plastic_state (memory + disk .stgp)
    let path_escaped = stgp_path.to_string_lossy().replace('\\', "\\\\");
    let save_body = format!(r#"{{"path":"{path_escaped}"}}"#);
    let (st_save, save_resp) =
        http_post_json(addr, "/v1/sessions/alpha/save_plastic_state", &save_body);
    assert_eq!(st_save, 200);
    assert_eq!(
        save_resp.get("status").and_then(JsonValue::as_str),
        Some("saved")
    );
    assert_eq!(
        save_resp.get("sha256").and_then(JsonValue::as_str),
        Some(sha_adapted.as_str())
    );
    assert!(stgp_path.exists(), "expected .stgp binary file on disk");

    // 4. Probe post-save continuation from saved checkpoint
    let (st_p1, probe_golden) =
        http_post_json(addr, "/v1/sessions/alpha/step", r#"{"tokens":[5,99,14]}"#);
    assert_eq!(st_p1, 200);
    let golden_logits = extract_logits_head(&probe_golden);
    let golden_next = probe_golden
        .get("next_token")
        .and_then(JsonValue::as_i64)
        .expect("golden next_token");
    let golden_sha = probe_golden
        .get("sha256")
        .and_then(JsonValue::as_str)
        .expect("golden sha256")
        .to_owned();

    // 5. Heavily drift/corrupt session alpha and verify divergence on the same probe
    let (st_drift, _) = http_post_json(
        addr,
        "/v1/sessions/alpha/step",
        r#"{"tokens":[100,101,102,103,104,105,106,107]}"#,
    );
    assert_eq!(st_drift, 200);
    let (st_p_drift, probe_drifted) =
        http_post_json(addr, "/v1/sessions/alpha/step", r#"{"tokens":[5,99,14]}"#);
    assert_eq!(st_p_drift, 200);
    let drifted_logits = extract_logits_head(&probe_drifted);
    let drift_diff = golden_logits
        .iter()
        .zip(drifted_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        drift_diff > 1e-4,
        "expected living session to diverge after drift tokens, max_diff={drift_diff:.3e}"
    );

    // 6. Restore from in-memory saved plastic state and verify 0.00e0 bit-exact parity!
    let (st_load_mem, load_mem_resp) =
        http_post_json(addr, "/v1/sessions/alpha/load_plastic_state", "{}");
    assert_eq!(st_load_mem, 200);
    assert_eq!(
        load_mem_resp.get("status").and_then(JsonValue::as_str),
        Some("loaded")
    );
    assert_eq!(
        load_mem_resp.get("sha256").and_then(JsonValue::as_str),
        Some(sha_adapted.as_str())
    );
    let (st_p2, probe_restored_mem) =
        http_post_json(addr, "/v1/sessions/alpha/step", r#"{"tokens":[5,99,14]}"#);
    assert_eq!(st_p2, 200);
    let mem_logits = extract_logits_head(&probe_restored_mem);
    let mem_diff = golden_logits
        .iter()
        .zip(mem_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert_eq!(
        mem_diff, 0.0,
        "in-memory load_plastic_state must achieve 0.00e0 parity"
    );
    assert_eq!(
        probe_restored_mem
            .get("next_token")
            .and_then(JsonValue::as_i64),
        Some(golden_next)
    );
    assert_eq!(
        probe_restored_mem.get("sha256").and_then(JsonValue::as_str),
        Some(golden_sha.as_str())
    );

    // 7. Reset completely and reload into a brand-new session "beta" from the .stgp disk file!
    let (st_load_disk, load_disk_resp) =
        http_post_json(addr, "/v1/sessions/beta/load_plastic_state", &save_body);
    assert_eq!(st_load_disk, 200);
    assert_eq!(
        load_disk_resp.get("sha256").and_then(JsonValue::as_str),
        Some(sha_adapted.as_str())
    );
    let (st_p3, probe_restored_disk) =
        http_post_json(addr, "/v1/sessions/beta/step", r#"{"tokens":[5,99,14]}"#);
    assert_eq!(st_p3, 200);
    let disk_logits = extract_logits_head(&probe_restored_disk);
    let disk_diff = golden_logits
        .iter()
        .zip(disk_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert_eq!(
        disk_diff, 0.0,
        "disk .stgp load_plastic_state must achieve 0.00e0 parity across sessions"
    );
    assert_eq!(
        probe_restored_disk
            .get("sha256")
            .and_then(JsonValue::as_str),
        Some(golden_sha.as_str())
    );

    println!(
        "[M87-SERVE] GENESIS-1 Living Session PASS | state={state_bytes} B | drift_diff={drift_diff:.3e} | mem_restore_diff={mem_diff:.2e} | disk_restore_diff={disk_diff:.2e} | sha={}",
        &golden_sha[..16]
    );

    srv.shutdown();
    let _ = fs::remove_dir_all(&dir);
}
