#![allow(clippy::unwrap_used, clippy::expect_used)]

//! End-to-End Integration Test for `GENESIS-3`:
//! 1. Dual-Timescale Working Memory (`model_type = "genesis3"`: fast hippocampal + slow episodic heads).
//! 2. 0-VRAM Host-RAM Session Episodic Index (`STGP0002`) with exact `0.00e0` SHA-256 save & reload.
//! 3. Non-mutating A/B recall proof (`mutate_session: false`) comparing `episodic_cache: false` vs `true`
//!    after ingesting an early private sequence followed by distractor tokens.
//! 4. Pure-Rust `strata consolidate --mode fast-prior` consuming a `STGP0002` living brain cleanly.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use strata_runtime::bpe::BpeTokenizer;
use strata_runtime::json_mini::{JsonValue, parse_json};
use strata_runtime::model_loader::{
    ModelArchConfig, STPK_ALIGN, StpkEncoding, StpkFile, StpkPackPreset, StpkTensorEntry,
};
use strata_serve::architectures::ModelFamily;
use strata_serve::engine::{ServeSpecMode, StrataServeEngine};
use strata_serve::http::spawn_http_server;

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("strata_g3_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn http_post_json(addr: SocketAddr, path: &str, body: &str) -> (u16, JsonValue) {
    let mut stream =
        TcpStream::connect_timeout(&addr, Duration::from_secs(5)).expect("connect strata-serve");
    stream
        .set_read_timeout(Some(Duration::from_secs(120)))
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
fn genesis3_dual_timescale_stgp0002_episodic_recall_and_consolidate() {
    let dir = temp_test_dir("dual_stgp0002");
    let stpk_path = dir.join("genesis3_tiny.stpk");
    let stgp_path = dir.join("session_g3.stgp");
    let out_stpk_path = dir.join("genesis3_consolidated.stpk");

    let v = 256usize;
    let d_emb = 32usize;
    let d = 64usize; // 2 living heads: head 0 = fast hippocampal, head 1 = slow episodic!
    let n_layers = 2usize;

    let mut entries = BTreeMap::new();
    let mut blob = Vec::new();
    let det = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = ((i.wrapping_mul(31).wrapping_add(seed * 97)) % 199) as f32 - 99.0;
                x * scale / 99.0
            })
            .collect()
    };

    push_f32_tensor(
        &mut entries,
        &mut blob,
        "model.embed_tokens.tok_weight",
        vec![v, d_emb],
        &det(v * d_emb, 1, 0.05),
    );
    push_f32_tensor(
        &mut entries,
        &mut blob,
        "model.embed_tokens.up_weight",
        vec![d, d_emb],
        &det(d * d_emb, 2, 0.15),
    );
    push_f32_tensor(
        &mut entries,
        &mut blob,
        "model.norm.weight",
        vec![d],
        &vec![1.0; d],
    );

    for l in 0..n_layers {
        let p = format!("model.layers.{l}");
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("{p}.input_layernorm.weight"),
            vec![d],
            &vec![1.0; d],
        );
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("{p}.post_attention_layernorm.weight"),
            vec![d],
            &vec![1.0; d],
        );
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("{p}.local_conv.weight"),
            vec![d, 4],
            &det(d * 4, 10 + l, 0.1),
        );
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("{p}.local_conv.bias"),
            vec![d],
            &vec![0.0; d],
        );
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("{p}.self_attn.k_proj.weight"),
            vec![d, d],
            &det(d * d, 20 + l, 0.12),
        );
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("{p}.self_attn.v_proj.weight"),
            vec![d, d],
            &det(d * d, 30 + l, 0.12),
        );
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("{p}.self_attn.o_proj.weight"),
            vec![d, d],
            &det(d * d, 40 + l, 0.08),
        );
        let h = d / 32;
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("{p}.plastic.eta_proj.weight"),
            vec![h, d],
            &vec![0.0; h * d],
        );
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("{p}.plastic.eta_proj.bias"),
            vec![h],
            &vec![0.0; h],
        );
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("{p}.plastic.lam_proj.weight"),
            vec![h, d],
            &vec![0.0; h * d],
        );
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("{p}.plastic.lam_proj.bias"),
            vec![h],
            &vec![0.0; h],
        );
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("{p}.plastic.w1_init"),
            vec![h, 32, 32],
            &det(h * 1024, 50 + l, 0.04),
        );
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("{p}.plastic.w2_init"),
            vec![h, 32, 32],
            &det(h * 1024, 60 + l, 0.04),
        );
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("{p}.plastic.ttt_norm.weight"),
            vec![32],
            &[0.25; 32],
        );
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("{p}.plastic.ttt_norm.bias"),
            vec![32],
            &[0.0; 32],
        );
        let d_ffn = 128usize;
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("{p}.mlp.gate_proj.weight"),
            vec![d_ffn, d],
            &det(d_ffn * d, 70 + l, 0.08),
        );
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("{p}.mlp.up_proj.weight"),
            vec![d_ffn, d],
            &det(d_ffn * d, 80 + l, 0.08),
        );
        push_f32_tensor(
            &mut entries,
            &mut blob,
            &format!("{p}.mlp.down_proj.weight"),
            vec![d, d_ffn],
            &det(d * d_ffn, 90 + l, 0.08),
        );
    }

    let cfg = ModelArchConfig {
        model_type: "genesis3".to_owned(),
        vocab_size: v,
        hidden_size: d,
        num_hidden_layers: n_layers,
        num_attention_heads: d / 32,
        num_key_value_heads: d / 32,
        head_dim: 32,
        intermediate_size: 128,
        tie_word_embeddings: true,
        ..ModelArchConfig::default()
    };
    assert_eq!(ModelFamily::detect(&cfg), ModelFamily::Genesis1);

    let stpk = StpkFile {
        preset: StpkPackPreset::Lossless,
        config: cfg,
        tokenizer: BpeTokenizer::byte_level(),
        engram_shard: None,
        entries,
        data_blob: blob,
    };
    stpk.write_to_path(&stpk_path).expect("write genesis3 stpk");

    let engine = Arc::new(
        StrataServeEngine::from_stpk_path(&stpk_path, ServeSpecMode::Off, 4)
            .expect("load genesis3 engine"),
    );
    assert_eq!(engine.model_family(), ModelFamily::Genesis1);
    let mut server_handle =
        spawn_http_server(Arc::clone(&engine), "127.0.0.1", 0).expect("spawn strata-serve HTTP");
    let addr = server_handle.addr();

    // 1. Ingest a secret early sequence + distractors with `episodic_cache: true`!
    let secret = "pub const GENESIS3_SECRET_TOKEN: &str = \"STGP0002_OK\";\n";
    let distractors = "fn filler_compute(x: f32) -> f32 { x * 1.5 + 0.25 }\n".repeat(40);
    let body_step = format!(
        "{{\"prompt\": {}, \"plasticity\": true, \"episodic_cache\": true, \"compute_nll\": true}}",
        JsonValue::Str(format!("{secret}{distractors}")).to_json_string()
    );
    let (st1, r1) = http_post_json(addr, "/v1/sessions/g3/step", &body_step);
    assert_eq!(st1, 200);
    assert!(r1.get("seq_len").and_then(JsonValue::as_i64).unwrap_or(0) > 1500);

    // 2. Save STGP0002 living brain and prove exact 0.00e0 SHA-256 reload!
    let (st_sv, r_sv) = http_post_json(
        addr,
        "/v1/sessions/g3/save_plastic_state",
        &format!(
            "{{\"path\": {}}}",
            JsonValue::Str(stgp_path.to_string_lossy().into_owned()).to_json_string()
        ),
    );
    assert_eq!(st_sv, 200);
    let blob_disk = fs::read(&stgp_path).expect("read STGP0002");
    assert_eq!(
        &blob_disk[..8],
        b"STGP0002",
        "expected STGP0002 magic header"
    );
    let sha_saved = r_sv
        .get("sha256")
        .and_then(JsonValue::as_str)
        .unwrap()
        .to_owned();

    let (st_ld, r_ld) = http_post_json(
        addr,
        "/v1/sessions/g3_reloaded/load_plastic_state",
        &format!(
            "{{\"path\": {}}}",
            JsonValue::Str(stgp_path.to_string_lossy().into_owned()).to_json_string()
        ),
    );
    assert_eq!(st_ld, 200);
    assert_eq!(
        r_ld.get("sha256").and_then(JsonValue::as_str).unwrap(),
        sha_saved,
        "STGP0002 reload must be bit-exact 0.00e0"
    );

    // 3. Non-mutating A/B probe on the EARLY secret snippet: episodic_cache=true MUST crush OFF!
    let (st_off, r_off) = http_post_json(
        addr,
        "/v1/sessions/fresh/generate",
        &format!(
            "{{\"prompt\": {}, \"max_tokens\": 1, \"temperature\": 0.0, \"plasticity\": false, \"episodic_cache\": false, \"mutate_session\": false}}",
            JsonValue::Str(secret.to_owned()).to_json_string()
        ),
    );
    assert_eq!(st_off, 200);
    let ppl_off = r_off.get("prompt_ppl").and_then(JsonValue::as_f64).unwrap();

    let (st_on, r_on) = http_post_json(
        addr,
        "/v1/sessions/g3_reloaded/generate",
        &format!(
            "{{\"prompt\": {}, \"max_tokens\": 1, \"temperature\": 0.0, \"plasticity\": true, \"episodic_cache\": true, \"mutate_session\": false}}",
            JsonValue::Str(secret.to_owned()).to_json_string()
        ),
    );
    assert_eq!(st_on, 200);
    let ppl_on = r_on.get("prompt_ppl").and_then(JsonValue::as_f64).unwrap();
    assert!(
        ppl_on < ppl_off * 0.5,
        "expected GENESIS-3 STGP0002 episodic recall to cut early-secret PPL by >50%: off={ppl_off:.2} vs on={ppl_on:.2}"
    );

    // 4. Verify `strata consolidate --mode fast-prior` accepts `STGP0002` cleanly!
    let strata_exe = env!("CARGO_BIN_EXE_strata");
    let out_cmd = Command::new(strata_exe)
        .args([
            "consolidate",
            "--mode",
            "fast-prior",
            "--model",
            &stpk_path.to_string_lossy(),
            "--plastic-state",
            &stgp_path.to_string_lossy(),
            "--out",
            &out_stpk_path.to_string_lossy(),
            "--alpha",
            "0.40",
        ])
        .output()
        .expect("run strata consolidate on STGP0002");
    assert!(
        out_cmd.status.success(),
        "strata consolidate failed on STGP0002:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out_cmd.stdout),
        String::from_utf8_lossy(&out_cmd.stderr)
    );
    assert!(out_stpk_path.is_file());

    server_handle.shutdown();
    let _ = fs::remove_dir_all(&dir);
}
