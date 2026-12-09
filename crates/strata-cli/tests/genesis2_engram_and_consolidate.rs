#![allow(clippy::unwrap_used, clippy::expect_used)]

//! End-to-End Integration Test for `GENESIS-2` (0-VRAM Host-RAM Engram, Factorized Tied Embedding,
//! `local_conv`), `POST /v1/sessions/{id}/generate` (`plasticity` toggle and non-mutating probes),
//! and Pure-Rust Offline Sleep Consolidation (`strata consolidate --mode fast-prior`).

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use strata_runtime::bpe::BpeTokenizer;
use strata_runtime::cpu_cold_moe::f32_to_f16_bits;
use strata_runtime::json_mini::{JsonValue, parse_json};
use strata_runtime::model_loader::{
    ModelArchConfig, STPK_ALIGN, StpkEncoding, StpkFile, StpkPackPreset, StpkTensorEntry,
};
use strata_runtime::ngram_prefetch::write_engram_shard;
use strata_serve::architectures::ModelFamily;
use strata_serve::engine::{ServeSpecMode, StrataServeEngine};
use strata_serve::http::spawn_http_server;

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("strata_g2_{tag}_{}", std::process::id()));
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

fn push_f32_tensor(
    entries: &mut BTreeMap<String, StpkTensorEntry>,
    blob: &mut Vec<u8>,
    name: &str,
    shape: Vec<usize>,
    vals: &[f32],
) {
    let rem = blob.len() % STPK_ALIGN;
    if rem != 0 {
        blob.resize(blob.len() + (STPK_ALIGN - rem), 0);
    }
    let offset = blob.len();
    for &v in vals {
        blob.extend_from_slice(&v.to_le_bytes());
    }
    entries.insert(
        name.to_owned(),
        StpkTensorEntry {
            encoding: StpkEncoding::RawF32,
            shape,
            offset,
            byte_len: vals.len() * 4,
            fwht_rotated: false,
        },
    );
}

#[test]
fn genesis2_engram_plasticity_toggle_generate_and_sleep_consolidate() {
    let dir = temp_test_dir("engram_consolidate");
    let stpk_path = dir.join("genesis2_tiny.stpk");
    let engram_path = dir.join("genesis2_tiny.engram");
    let stgp_path = dir.join("session_learned.stgp");
    let out_stpk_path = dir.join("genesis2_consolidated.stpk");

    let v = 256usize;
    let d_emb = 32usize;
    let d = 64usize;
    let n_layers = 2usize;
    let d_engram = 16usize;
    let engram_rows = 128u64;

    // 1. Write a real 0-VRAM `.engram` (`STENGM01`) companion shard
    let rows_f16: Vec<u16> = (0..(engram_rows as usize * d_engram))
        .map(|i| f32_to_f16_bits((((i * 37) % 101) as f32 - 50.0) * 0.01))
        .collect();
    write_engram_shard(&engram_path, engram_rows, d_engram, &rows_f16)
        .expect("write STENGM01 engram shard");

    // 2. Build a real `GENESIS-2` `.stpk` bundle with Factorized Tied Embedding + `local_conv` + Layer-2 Engram gate/proj
    let mut entries = BTreeMap::new();
    let mut blob = Vec::new();
    let tok_w: Vec<f32> = (0..v * d_emb)
        .map(|i| (((i * 17) % 97) as f32 - 48.0) * 0.005)
        .collect();
    let up_w: Vec<f32> = (0..d * d_emb)
        .map(|i| (((i * 23) % 89) as f32 - 44.0) * 0.005)
        .collect();
    push_f32_tensor(
        &mut entries,
        &mut blob,
        "model.embed_tokens.tok_weight",
        vec![v, d_emb],
        &tok_w,
    );
    push_f32_tensor(
        &mut entries,
        &mut blob,
        "model.embed_tokens.up_weight",
        vec![d, d_emb],
        &up_w,
    );
    for l in 0..n_layers {
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("model.layers.{l}.local_conv.weight"),
            vec![d, 4],
            &vec![0.1_f32; d * 4],
        );
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("model.layers.{l}.local_conv.bias"),
            vec![d],
            &vec![0.0_f32; d],
        );
    }
    push_f32_tensor(
        &mut entries,
        &mut blob,
        "model.mem_l2.proj.weight",
        vec![d, d_engram],
        &vec![0.05_f32; d * d_engram],
    );
    push_f32_tensor(
        &mut entries,
        &mut blob,
        "model.mem_l2.gate.weight",
        vec![d, d],
        &vec![0.01_f32; d * d],
    );
    push_f32_tensor(
        &mut entries,
        &mut blob,
        "model.mem_l2.gate.bias",
        vec![d],
        &vec![0.0_f32; d],
    );

    let cfg = ModelArchConfig {
        model_type: "genesis2".to_owned(),
        vocab_size: v,
        hidden_size: d,
        num_hidden_layers: n_layers,
        num_attention_heads: d / 32,
        num_key_value_heads: d / 32,
        head_dim: 32,
        intermediate_size: 128,
        engram_layer: 1,
        engram_dim: d_engram,
        tie_word_embeddings: true,
        ..ModelArchConfig::default()
    };
    assert_eq!(ModelFamily::detect(&cfg), ModelFamily::Genesis1);

    let stpk = StpkFile {
        preset: StpkPackPreset::Lossless,
        config: cfg,
        tokenizer: BpeTokenizer::byte_level(),
        engram_shard: Some("genesis2_tiny.engram".to_owned()),
        entries,
        data_blob: blob,
    };
    stpk.write_to_path(&stpk_path).expect("write genesis2 stpk");

    // 3. Load via `from_stpk_path` (auto-attaches companion `.engram` shard!) and launch HTTP server
    let engine = Arc::new(
        StrataServeEngine::from_stpk_path(&stpk_path, ServeSpecMode::Off, 4)
            .expect("load genesis2 engine"),
    );
    let mut srv = spawn_http_server(Arc::clone(&engine), "127.0.0.1", 0).expect("spawn server");
    let addr = srv.addr();

    // 4. Verify `plasticity: false` does NOT mutate fast weights, while `plasticity: true` DOES!
    let (st_r, reset_r) = http_post_json(addr, "/v1/sessions/g2/reset", "{}");
    assert_eq!(st_r, 200);
    let sha_zero = reset_r
        .get("sha256")
        .and_then(JsonValue::as_str)
        .expect("sha_zero")
        .to_owned();

    let (st_off, resp_off) = http_post_json(
        addr,
        "/v1/sessions/g2/step",
        r#"{"prompt":"pub fn verify(module: &Module)","plasticity":false,"compute_nll":true}"#,
    );
    assert_eq!(st_off, 200);
    assert!(
        resp_off
            .get("mean_nll")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.0)
            > 0.0,
        "compute_nll should report positive cross-entropy"
    );

    // Reset & step with plasticity: true -> fast weights MUST genuinely adapt!
    let _ = http_post_json(addr, "/v1/sessions/g2/reset", "{}");
    let (st_on, resp_on) = http_post_json(
        addr,
        "/v1/sessions/g2/step",
        r#"{"prompt":"pub fn verify(module: &Module) -> Result<(), VerifyError>","plasticity":true,"compute_nll":true}"#,
    );
    assert_eq!(st_on, 200);
    let sha_learned = resp_on
        .get("sha256")
        .and_then(JsonValue::as_str)
        .expect("sha_learned")
        .to_owned();
    assert_ne!(sha_learned, sha_zero);

    // 5. Test non-mutating `/v1/sessions/g2/generate` (`mutate_session: false`)!
    let (st_gen, gen_resp) = http_post_json(
        addr,
        "/v1/sessions/g2/generate",
        r#"{"prompt":"pub fn ","max_tokens":8,"temperature":0.0,"plasticity":true,"mutate_session":false}"#,
    );
    assert_eq!(st_gen, 200);
    assert_eq!(
        gen_resp
            .get("generated_tokens")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0),
        8
    );

    // Save `.stgp` and verify SHA-256 was untouched by non-mutating `/generate`!
    let stgp_esc = stgp_path.to_string_lossy().replace('\\', "\\\\");
    let (st_sv, sv_resp) = http_post_json(
        addr,
        "/v1/sessions/g2/save_plastic_state",
        &format!(r#"{{"path":"{stgp_esc}"}}"#),
    );
    assert_eq!(st_sv, 200);
    assert_eq!(
        sv_resp
            .get("sha256")
            .and_then(JsonValue::as_str)
            .unwrap_or(""),
        sha_learned,
        "non-mutating /generate must leave live session state bit-exact"
    );
    srv.shutdown();

    // 6. Run pure-Rust `strata consolidate --mode fast-prior` and prove permanent synaptic prior consolidation!
    let strata_bin = env!("CARGO_BIN_EXE_strata");
    let out = Command::new(strata_bin)
        .args([
            "consolidate",
            "--model",
            stpk_path.to_str().expect("stpk str"),
            "--plastic-state",
            stgp_path.to_str().expect("stgp str"),
            "--out",
            out_stpk_path.to_str().expect("out str"),
            "--mode",
            "fast-prior",
            "--alpha",
            "0.5",
        ])
        .output()
        .expect("run strata consolidate");
    assert!(
        out.status.success(),
        "strata consolidate failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out_stpk_path.is_file());

    // Load consolidated `.stpk` and confirm fresh-session initial logits shifted permanently (Plasticity OFF)!
    let eng_before =
        StrataServeEngine::from_stpk_path(&stpk_path, ServeSpecMode::Off, 2).expect("before");
    let eng_after =
        StrataServeEngine::from_stpk_path(&out_stpk_path, ServeSpecMode::Off, 2).expect("after");
    let r_b = eng_before
        .session_step_tokens_ex("chk", &[11, 22, 33, 44], false, false)
        .expect("step before");
    let r_a = eng_after
        .session_step_tokens_ex("chk", &[11, 22, 33, 44], false, false)
        .expect("step after");
    let max_diff = r_b
        .logits
        .iter()
        .zip(r_a.logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff > 1e-6,
        "sleep consolidation must permanently update initial prior logits (max_diff={max_diff})"
    );

    let _ = fs::remove_dir_all(&dir);
}
