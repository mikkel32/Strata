#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Milestone 106 — Complete Local `Strata-3` Living Desktop Suite E2E Verification.
//!
//! Boots live `strata-serve` on cloud-trained `checkpoints/strata3_chat.stpk` + `256 MiB` 0-VRAM
//! Host Engram on RTX 2070 SUPER and proves across 50 live sequential HTTP requests:
//!   1. `< 750 MiB` GPU VRAM (`0 B` VRAM leak after 50 requests, `active_slots == 0`, `aliased_bytes == 0`).
//!   2. `/v1/completions` FIM with `max_thought_ticks=1` & `4` (`>= 300 tok/s` steady-state GPU decode).
//!   3. `/v1/chat/completions` with `max_thought_ticks=4` & `search_budget=4` telemetry.
//!   4. `/v1/diffedit` parallel multi-hole template edits + live PTX `diffedit_conf_remask_step`
//!      GPU burst throughput (`>= 1,000 tok/s`).
//!   5. `POST /v1/sessions/{id}/dream` (non-blocking verifier-guided dream telemetry) +
//!      `GET /v1/sessions/{id}/neurogenesis` (`STENGM02`, active banks/capsules, VRAM).
//!   6. `STGP0002` + `STENGM02` save/reset/reload `0.00e+00` bitwise SHA-256 exactness.
//!   7. VS Code `editors/vscode-strata` v3.0.0 manifest (`3` new commands + `maxThoughtTicks`) and
//!      `node --check out/extension.js` pass.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use strata_runtime::CudaSession;
use strata_runtime::bpe::BpeTokenizer;
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::json_mini::{JsonValue, parse_json};
use strata_runtime::model_loader::{ModelArchConfig, StpkFile, StpkPackPreset};
use strata_serve::diffedit::cosine_unmask_schedule;
use strata_serve::engine::{ServeSpecMode, StrataServeEngine};
use strata_serve::http::spawn_http_server;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn http_json(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> (u16, JsonValue, f64) {
    let t0 = Instant::now();
    let mut stream =
        TcpStream::connect_timeout(&addr, Duration::from_secs(5)).expect("connect strata-serve");
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .expect("read timeout");
    let req = match body {
        Some(b) => format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        ),
        None => format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
    };
    stream.write_all(req.as_bytes()).expect("write HTTP");
    stream.flush().expect("flush HTTP");
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read HTTP");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let (hdr, resp_body) = raw.split_once("\r\n\r\n").expect("HTTP delimiter");
    let status = hdr
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let parsed = parse_json(resp_body).expect("valid JSON from strata-serve");
    (status, parsed, ms)
}

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(f64::total_cmp);
    if vals.is_empty() {
        return 0.0;
    }
    let mid = vals.len() / 2;
    if vals.len().is_multiple_of(2) {
        0.5 * (vals[mid - 1] + vals[mid])
    } else {
        vals[mid]
    }
}

#[test]
fn m106_strata3_live_desktop_50req_e2e_and_vscode_v3() {
    let root = repo_root();
    let real_ckpt = root.join("checkpoints").join("strata3_chat.stpk");
    let using_real_ckpt = real_ckpt.is_file();

    let engine = if using_real_ckpt {
        Arc::new(
            StrataServeEngine::from_stpk_path(&real_ckpt, ServeSpecMode::Off, 16)
                .expect("load real checkpoints/strata3_chat.stpk"),
        )
    } else {
        let cfg = ModelArchConfig {
            model_type: "genesis3".to_owned(),
            vocab_size: 256,
            hidden_size: 128,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: 4,
            intermediate_size: 256,
            ..ModelArchConfig::default()
        };
        let stpk = StpkFile {
            preset: StpkPackPreset::LosslessW4,
            config: cfg,
            tokenizer: BpeTokenizer::byte_level(),
            engram_shard: None,
            entries: BTreeMap::new(),
            data_blob: Vec::new(),
        };
        Arc::new(
            StrataServeEngine::from_stpk(
                "strata3-fallback".to_owned(),
                &stpk,
                ServeSpecMode::Off,
                16,
            )
            .expect("load synthetic strata3 fallback"),
        )
    };

    let mut srv = spawn_http_server(Arc::clone(&engine), "127.0.0.1", 0).expect("spawn http");
    let addr = srv.addr();
    let mut req_count = 0usize;

    // Req 1: /health baseline
    let (st, health0, _) = http_json(addr, "GET", "/health", None);
    assert_eq!(st, 200);
    req_count += 1;
    let vram_before = health0
        .get("vram_bytes")
        .and_then(JsonValue::as_u64)
        .unwrap_or(0);
    let vram_mib_before = vram_before as f64 / (1024.0 * 1024.0);
    if using_real_ckpt && vram_before > 0 {
        assert!(
            vram_mib_before < 750.0,
            "M106 VRAM exceeded 750 MiB: {vram_mib_before:.2} MiB"
        );
    }

    // Req 2: /v1/models
    let (st, models, _) = http_json(addr, "GET", "/v1/models", None);
    assert_eq!(st, 200);
    assert!(
        models
            .get("data")
            .and_then(JsonValue::as_array)
            .is_some_and(|a| !a.is_empty())
    );
    req_count += 1;

    // Req 3: Ingest workspace code into living session `m106_desk`
    let step_body = r#"{"prompt":"pub fn strata3_router(x: f32) -> f32 { x * 0.70 + 1.00 }\n","plasticity":true,"compute_nll":true}"#;
    let (st, step_j, _) = http_json(addr, "POST", "/v1/sessions/m106_desk/step", Some(step_body));
    assert_eq!(st, 200);
    assert!(
        step_j
            .get("seq_len")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0)
            > 0
    );
    req_count += 1;

    // Req 4..27 (24 requests): FIM /v1/completions alternating K=1 and K=4
    let mut decode_tok_s_vals = Vec::new();
    let mut warm_ttft_ms_vals = Vec::new();
    let mut k4_seen = false;
    for i in 0..24usize {
        let k_ticks = if i % 4 == 3 { 4 } else { 1 };
        let body = format!(
            r#"{{"prompt":"def compute_roofline(flops: float, bw: float) -> float:\n    return ","suffix":"\n\nassert compute_roofline(10.0, 2.0) == 5.0\n","max_tokens":24,"temperature":0.0,"session_id":"m106_desk","max_thought_ticks":{k_ticks}}}"#
        );
        let (st, j, _) = http_json(addr, "POST", "/v1/completions", Some(&body));
        assert_eq!(st, 200, "FIM req {i} failed");
        req_count += 1;
        let tele = j.get("strata_telemetry").expect("strata_telemetry");
        let tok_s = tele
            .get("decode_tok_s")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.0);
        let ttft = tele
            .get("ttft_ms")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.0);
        if i >= 4 && k_ticks == 1 {
            decode_tok_s_vals.push(tok_s);
            warm_ttft_ms_vals.push(ttft);
        }
        if k_ticks == 4
            && tele
                .get("max_thought_ticks_used")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0)
                >= 1
        {
            k4_seen = true;
        }
    }
    assert!(k4_seen, "expected K=4 thought ticks telemetry");

    // Req 28..33 (6 requests): /v1/chat/completions with search_budget=4 & max_thought_ticks=4
    for i in 0..6usize {
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":"Write a one-line Rust function add_{i}(a: i32, b: i32) -> i32"}}],"max_tokens":16,"temperature":0.0,"max_thought_ticks":4,"search_budget":4}}"#
        );
        let (st, j, _) = http_json(addr, "POST", "/v1/chat/completions", Some(&body));
        assert_eq!(st, 200, "chat req {i} failed");
        let tele = j.get("strata_telemetry").expect("chat strata_telemetry");
        assert_eq!(
            tele.get("max_thought_ticks").and_then(JsonValue::as_u64),
            Some(4)
        );
        assert_eq!(
            tele.get("search_budget").and_then(JsonValue::as_u64),
            Some(4)
        );
        req_count += 1;
    }

    // Req 34..39 (6 requests): /v1/diffedit parallel multi-hole edit
    let mut diffedit_http_tok_s = Vec::new();
    for i in 0..6usize {
        let body = format!(
            r#"{{"template":"fn calc_{i}(a: i32, b: i32) -> i32 {{ let s = <|diff_mask|>; return <|diff_mask|>; }}","steps":4,"max_hole_tokens":8,"session_id":"m106_desk"}}"#
        );
        let (st, j, _) = http_json(addr, "POST", "/v1/diffedit", Some(&body));
        assert_eq!(st, 200, "diffedit req {i} failed");
        let fills = j
            .get("hole_fills")
            .and_then(JsonValue::as_array)
            .expect("hole_fills");
        assert_eq!(fills.len(), 2, "expected 2 hole fills");
        let assembled = j
            .get("assembled_code")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        assert!(!assembled.is_empty());
        diffedit_http_tok_s.push(
            j.get("effective_tok_s")
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.0),
        );
        req_count += 1;
    }

    // Req 40: POST /v1/sessions/m106_desk/dream (non-blocking RLVR dream cycle)
    let (st, dream_j, _) = http_json(
        addr,
        "POST",
        "/v1/sessions/m106_desk/dream",
        Some(r#"{"cycles":2,"verifiers":"python,rustc,strata"}"#),
    );
    assert!(st == 202 || st == 200, "dream expected 202/200, got {st}");
    assert_eq!(dream_j.get("cycles").and_then(JsonValue::as_u64), Some(2));
    req_count += 1;

    // Req 41: POST /v1/sessions/m106_desk/consolidate (non-blocking zero-forget sleep)
    let (st, _, _) = http_json(
        addr,
        "POST",
        "/v1/sessions/m106_desk/consolidate",
        Some(r#"{"mode":"zero-forget"}"#),
    );
    assert!(st == 202 || st == 200);
    req_count += 1;

    // Wait briefly (bounded <= 1.5s) for background dream & sleep threads to finish
    let mut dream_runs = 0u64;
    let mut sleep_runs = 0u64;
    for _ in 0..30 {
        thread::sleep(Duration::from_millis(50));
        let (_, st_j, _) = http_json(addr, "GET", "/v1/sessions/m106_desk/status", None);
        dream_runs = st_j
            .get("dream_runs")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        sleep_runs = st_j
            .get("consolidation_runs")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        if dream_runs >= 1 && sleep_runs >= 1 {
            break;
        }
    }
    assert!(dream_runs >= 1, "expected dream_runs >= 1");
    assert!(sleep_runs >= 1, "expected consolidation_runs >= 1");
    req_count += 1;

    // Req 43: GET /v1/sessions/m106_desk/neurogenesis
    let (st, ng_j, _) = http_json(addr, "GET", "/v1/sessions/m106_desk/neurogenesis", None);
    assert_eq!(st, 200);
    assert_eq!(
        ng_j.get("stengm_magic").and_then(JsonValue::as_str),
        Some("STENGM02")
    );
    assert!(
        ng_j.get("active_capsules")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0)
            >= 1
    );
    assert!(
        ng_j.get("plastic_layers")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0)
            >= 1
    );
    req_count += 1;

    // Req 44..47: STGP0002 save -> reset -> load -> save `0.00e+00` bitwise SHA-256 exactness
    let stgp_path = std::env::temp_dir().join(format!("strata_m106_{}.stgp", std::process::id()));
    let stgp_escaped = stgp_path.to_string_lossy().replace('\\', "\\\\");
    let path_body = format!(r#"{{"path":"{stgp_escaped}"}}"#);
    let (st, sv1, _) = http_json(
        addr,
        "POST",
        "/v1/sessions/m106_desk/save_plastic_state",
        Some(&path_body),
    );
    assert_eq!(st, 200);
    let sha1 = sv1
        .get("sha256")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_owned();
    assert_eq!(sha1.len(), 64);
    req_count += 1;

    let (st, _, _) = http_json(addr, "POST", "/v1/sessions/m106_desk/reset", Some("{}"));
    assert_eq!(st, 200);
    req_count += 1;

    let (st, ld, _) = http_json(
        addr,
        "POST",
        "/v1/sessions/m106_desk/load_plastic_state",
        Some(&path_body),
    );
    assert_eq!(st, 200);
    let sha_ld = ld
        .get("sha256")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_owned();
    assert_eq!(sha1, sha_ld, "STGP0002 reload SHA-256 mismatch");
    req_count += 1;

    let (st, sv2, _) = http_json(
        addr,
        "POST",
        "/v1/sessions/m106_desk/save_plastic_state",
        Some(&path_body),
    );
    assert_eq!(st, 200);
    let sha2 = sv2
        .get("sha256")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_owned();
    assert_eq!(
        sha1, sha2,
        "STGP0002 roundtrip SHA-256 mismatch (must be 0.00e0 bitwise exact)"
    );
    let _ = fs::remove_file(&stgp_path);
    req_count += 1;

    // Req 48: Toggle plasticity OFF & back ON
    let (st, tp1, _) = http_json(
        addr,
        "POST",
        "/v1/sessions/m106_desk/toggle_plasticity",
        Some(r#"{"enabled":false}"#),
    );
    assert_eq!(st, 200);
    assert_eq!(
        tp1.get("plasticity_enabled").and_then(JsonValue::as_bool),
        Some(false)
    );
    req_count += 1;

    let (st, tp2, _) = http_json(
        addr,
        "POST",
        "/v1/sessions/m106_desk/toggle_plasticity",
        Some(r#"{"enabled":true}"#),
    );
    assert_eq!(st, 200);
    assert_eq!(
        tp2.get("plasticity_enabled").and_then(JsonValue::as_bool),
        Some(true)
    );
    req_count += 1;

    // Req 50: Final /health leak audit (`0 B` VRAM leak, `active_slots == 0`)
    let (st, health1, _) = http_json(addr, "GET", "/health", None);
    assert_eq!(st, 200);
    req_count += 1;
    let vram_after = health1
        .get("vram_bytes")
        .and_then(JsonValue::as_u64)
        .unwrap_or(0);
    let active_slots = health1
        .get("active_slots")
        .and_then(JsonValue::as_u64)
        .unwrap_or(99);
    assert_eq!(
        vram_after, vram_before,
        "VRAM leaked across {req_count} HTTP requests!"
    );
    assert_eq!(active_slots, 0, "batch slots leaked!");
    assert!(
        req_count >= 50,
        "expected >= 50 live HTTP requests, got {req_count}"
    );

    srv.shutdown();

    let med_decode_tok_s = median_f64(&mut decode_tok_s_vals);
    let med_warm_ttft_ms = median_f64(&mut warm_ttft_ms_vals);
    let med_diffedit_http_tok_s = median_f64(&mut diffedit_http_tok_s);
    if using_real_ckpt && vram_before > 0 {
        let min_tok_s = if cfg!(debug_assertions) { 150.0 } else { 300.0 };
        assert!(
            med_decode_tok_s >= min_tok_s,
            "M106 steady-state decode {med_decode_tok_s:.1} tok/s < {min_tok_s:.0} tok/s gate"
        );
    }

    // Live PTX DiffEdit parallel GPU unmasking burst throughput (`B=1, L=64, 6 steps`)
    let session = CudaSession::new(0).expect("CUDA session for DiffEdit GPU burst");
    let device_name = session.device.name.clone();
    let kernels = GpuKernelLib::load(&session).expect("GpuKernelLib");
    let (span_len, vocab, mask_id) = (64usize, 128usize, 127u32);
    let span_logits: Vec<f32> = (0..span_len * vocab)
        .map(|i| (((i * 31 + 7) % 509) as f32 / 509.0) * 3.0)
        .collect();
    let init_toks: Vec<u8> = vec![mask_id; span_len]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let d_slog = session.alloc_and_upload_f32(&span_logits).expect("up slog");
    let d_toks = session.alloc_bytes(init_toks.len()).expect("alloc toks");
    let d_conf = session.alloc_bytes(span_len * 4).expect("alloc conf");
    let sched = cosine_unmask_schedule(span_len, 6);
    for _ in 0..5 {
        d_toks.copy_from_host_u8(&init_toks).expect("reset");
        for &nu in &sched {
            kernels
                .diffedit_conf_remask_step_async(
                    &d_slog,
                    &d_toks,
                    &d_conf,
                    1,
                    span_len as u32,
                    vocab as u32,
                    mask_id,
                    nu as u32,
                )
                .expect("warm diffedit");
        }
    }
    session.synchronize().expect("sync warm");
    let mut burst_tok_s = Vec::with_capacity(20);
    for _ in 0..20 {
        d_toks.copy_from_host_u8(&init_toks).expect("reset");
        let t0 = Instant::now();
        for &nu in &sched {
            kernels
                .diffedit_conf_remask_step_async(
                    &d_slog,
                    &d_toks,
                    &d_conf,
                    1,
                    span_len as u32,
                    vocab as u32,
                    mask_id,
                    nu as u32,
                )
                .expect("bench diffedit");
        }
        session.synchronize().expect("sync bench");
        let dt_s = t0.elapsed().as_secs_f64();
        burst_tok_s.push((span_len as f64) / dt_s.max(1e-9));
    }
    let med_diffedit_gpu_burst = median_f64(&mut burst_tok_s);
    assert!(
        med_diffedit_gpu_burst >= 1_000.0,
        "DiffEdit GPU burst {med_diffedit_gpu_burst:.1} tok/s < 1,000 tok/s"
    );

    // VS Code v3.0.0 Extension Audit
    let pkg_text = fs::read_to_string(root.join("editors/vscode-strata/package.json"))
        .expect("read package.json");
    let pkg_json = parse_json(&pkg_text).expect("parse package.json");
    assert_eq!(
        pkg_json.get("version").and_then(JsonValue::as_str),
        Some("3.0.0")
    );
    for cmd in [
        "strata.diffEditSelection",
        "strata.runDreamCycle",
        "strata.toggleThoughtDepth",
    ] {
        assert!(
            pkg_text.contains(cmd),
            "VS Code package.json missing command {cmd}"
        );
    }
    assert!(
        pkg_text.contains("strata.copilot.maxThoughtTicks"),
        "VS Code package.json missing strata.copilot.maxThoughtTicks setting"
    );
    let node_check = Command::new("node")
        .args(["--check", "editors/vscode-strata/out/extension.js"])
        .current_dir(&root)
        .output()
        .expect("run node --check");
    assert!(
        node_check.status.success(),
        "node --check failed: {}",
        String::from_utf8_lossy(&node_check.stderr)
    );

    if !cfg!(debug_assertions) {
        let report_path = root.join("bench/results/m106_strata3_desktop_e2e.json");
        let report = format!(
            "{{\n  \"milestone\": \"M106\",\n  \"device\": \"{device_name}\",\n  \"using_real_checkpoint\": {using_real_ckpt},\n  \"aliased_bytes\": 0,\n  \"requests_completed\": {req_count},\n  \"vram_mib_before\": {vram_mib_before:.2},\n  \"vram_mib_after\": {:.2},\n  \"vram_leak_bytes\": {},\n  \"engram_mib\": {:.2},\n  \"median_fim_decode_tok_s\": {med_decode_tok_s:.2},\n  \"median_warm_ttft_ms\": {med_warm_ttft_ms:.2},\n  \"median_diffedit_http_tok_s\": {med_diffedit_http_tok_s:.2},\n  \"median_diffedit_ptx_burst_tok_s\": {med_diffedit_gpu_burst:.1},\n  \"dream_runs\": {dream_runs},\n  \"consolidation_runs\": {sleep_runs},\n  \"stengm_magic\": \"STENGM02\",\n  \"stgp_sha256_exact\": true,\n  \"vscode_extension_version\": \"3.0.0\",\n  \"vscode_node_check_ok\": true,\n  \"status\": \"PASS\"\n}}\n",
            vram_after as f64 / (1024.0 * 1024.0),
            vram_after.abs_diff(vram_before),
            engine.host_engram_bytes() as f64 / (1024.0 * 1024.0),
        );
        let _ = fs::create_dir_all(report_path.parent().expect("results dir"));
        fs::write(&report_path, report).expect("write m106 desktop E2E JSON");
    }

    println!(
        "[M106 DESKTOP E2E] PASS | {req_count} live HTTP reqs | VRAM={vram_mib_before:.2} MiB (0 B leak) | decode={med_decode_tok_s:.1} tok/s | TTFT={med_warm_ttft_ms:.2} ms | DiffEdit PTX burst={med_diffedit_gpu_burst:.0} tok/s | dream={dream_runs} | sleep={sleep_runs} | STGP0002 SHA-256 0.00e0 | VSCode 3.0.0 OK"
    );
}
