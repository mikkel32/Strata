//! Milestone 52 — Pure-Rust Multi-Threaded HTTP/1.1 + SSE Server (`strata-serve`).
//!
//! Exposes OpenAI (`/v1/chat/completions`), Anthropic (`/v1/messages`), `/v1/models`,
//! `/metrics` (Prometheus), and `/health` with zero external HTTP frameworks and zero `unsafe`.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use strata_runtime::RuntimeError;
use strata_runtime::json_mini::{JsonValue, parse_json};

use crate::engine::{
    CompletionRequest, GenerateRequest, ReasoningEffort, StrataServeEngine, ToolSpec,
};

static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

/// Running HTTP/1.1 server handle supporting graceful shutdown (ideal for integration tests).
#[derive(Debug)]
pub struct ServerHandle {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl ServerHandle {
    #[must_use]
    pub const fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Signal the accept loop to stop and join the listener thread.
    pub fn shutdown(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(200));
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Bind `host:port` (pass port `0` for an OS-assigned ephemeral port) and start serving in a
/// background accept thread.
pub fn spawn_http_server(
    engine: Arc<StrataServeEngine>,
    host: &str,
    port: u16,
) -> Result<ServerHandle, RuntimeError> {
    let bind_addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| RuntimeError::InvalidArgument(format!("failed to bind `{bind_addr}`: {e}")))?;
    let addr = listener
        .local_addr()
        .map_err(|e| RuntimeError::InvalidArgument(format!("failed to query local_addr: {e}")))?;
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);

    let join = thread::spawn(move || {
        accept_loop(listener, engine, stop_bg);
    });

    Ok(ServerHandle {
        addr,
        stop,
        join: Some(join),
    })
}

/// Bind `host:port` and run the HTTP/1.1 + SSE server synchronously until interrupted.
pub fn serve_blocking(
    engine: Arc<StrataServeEngine>,
    host: &str,
    port: u16,
) -> Result<(), RuntimeError> {
    let bind_addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| RuntimeError::InvalidArgument(format!("failed to bind `{bind_addr}`: {e}")))?;
    let addr = listener
        .local_addr()
        .map_err(|e| RuntimeError::InvalidArgument(format!("failed to query local_addr: {e}")))?;
    println!(
        "strata-serve listening on http://{addr} (model={}, spec={}, max_batch={})",
        engine.model_id,
        engine.spec_mode.as_str(),
        engine.max_batch
    );
    let stop = Arc::new(AtomicBool::new(false));
    accept_loop(listener, engine, stop);
    Ok(())
}

fn accept_loop(listener: TcpListener, engine: Arc<StrataServeEngine>, stop: Arc<AtomicBool>) {
    for incoming in listener.incoming() {
        if stop.load(Ordering::SeqCst) {
            break;
        }
        let Ok(stream) = incoming else {
            continue;
        };
        if stop.load(Ordering::SeqCst) {
            break;
        }
        let eng = Arc::clone(&engine);
        let _ = thread::spawn(move || {
            handle_connection(stream, &eng);
        });
    }
}

fn handle_connection(mut stream: TcpStream, engine: &StrataServeEngine) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(180)));

    let Ok(read_clone) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(read_clone);

    let mut request_line = String::new();
    match reader.read_line(&mut request_line) {
        Ok(0) | Err(_) => return,
        Ok(_) => {}
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        let _ = write_json_response(
            &mut stream,
            400,
            "Bad Request",
            r#"{"error":"malformed request"}"#,
        );
        return;
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_length: usize = 0;
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
            && let Ok(n) = v.trim().parse::<usize>()
        {
            content_length = n.min(32 * 1024 * 1024);
        }
    }

    let mut body = vec![0_u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body).is_err() {
        let _ = write_json_response(
            &mut stream,
            400,
            "Bad Request",
            r#"{"error":"truncated body"}"#,
        );
        return;
    }
    let body_str = String::from_utf8_lossy(&body);

    match (method, path) {
        ("GET", "/health") => {
            let mut m = BTreeMap::new();
            m.insert("status".to_owned(), JsonValue::Str("ok".to_owned()));
            m.insert("model".to_owned(), JsonValue::Str(engine.model_id.clone()));
            m.insert(
                "backend".to_owned(),
                JsonValue::Str(engine.backend_summary()),
            );
            m.insert(
                "vram_bytes".to_owned(),
                JsonValue::Int(engine.gpu_vram_bytes() as i64),
            );
            m.insert(
                "active_slots".to_owned(),
                JsonValue::Int(engine.active_slots() as i64),
            );
            let _ = write_json_response(
                &mut stream,
                200,
                "OK",
                &JsonValue::Object(m).to_json_string(),
            );
        }
        ("GET", "/v1/models") => {
            let mut item = BTreeMap::new();
            item.insert("id".to_owned(), JsonValue::Str(engine.model_id.clone()));
            item.insert("object".to_owned(), JsonValue::Str("model".to_owned()));
            item.insert("owned_by".to_owned(), JsonValue::Str("strata".to_owned()));
            let mut root = BTreeMap::new();
            root.insert("object".to_owned(), JsonValue::Str("list".to_owned()));
            root.insert(
                "data".to_owned(),
                JsonValue::Array(vec![JsonValue::Object(item)]),
            );
            let _ = write_json_response(
                &mut stream,
                200,
                "OK",
                &JsonValue::Object(root).to_json_string(),
            );
        }
        ("GET", "/metrics") => {
            let text = engine.render_prometheus_metrics();
            let _ = write_text_response(
                &mut stream,
                200,
                "OK",
                "text/plain; version=0.0.4; charset=utf-8",
                &text,
            );
        }
        ("POST", "/v1/completions") => handle_openai_completions(&mut stream, engine, &body_str),
        ("POST", "/v1/diffedit") => handle_diffedit(&mut stream, engine, &body_str),
        ("POST", "/v1/chat/completions") => handle_openai_chat(&mut stream, engine, &body_str),
        ("POST", "/v1/messages") => handle_anthropic_messages(&mut stream, engine, &body_str),
        ("POST", "/v1/lora/load") => handle_lora_load(&mut stream, engine, &body_str),
        ("POST", "/v1/lora/unload") => handle_lora_unload(&mut stream, engine, &body_str),
        ("GET", "/v1/lora/list") => handle_lora_list(&mut stream, engine),
        ("GET", p) if p.starts_with("/v1/sessions/") => {
            handle_living_session_get(&mut stream, engine, p);
        }
        ("POST", p) if p.starts_with("/v1/sessions/") => {
            handle_living_session(&mut stream, engine, p, &body_str);
        }
        _ => {
            let _ = write_json_response(
                &mut stream,
                404,
                "Not Found",
                r#"{"error":"route not found"}"#,
            );
        }
    }
}

fn extract_message_content(msg: &JsonValue) -> String {
    let mut out = String::new();
    if let Some(s) = msg.get("content").and_then(JsonValue::as_str) {
        out.push_str(s);
    } else if let Some(blocks) = msg.get("content").and_then(JsonValue::as_array) {
        for b in blocks {
            if let Some(t) = b.get("text").and_then(JsonValue::as_str) {
                out.push_str(t);
            } else if let Some(img_obj) = b.get("image_url") {
                let url_opt = img_obj
                    .as_str()
                    .or_else(|| img_obj.get("url").and_then(JsonValue::as_str));
                if let Some(url) = url_opt
                    && let Ok(enc) = crate::multimodal::ingest_openai_image_url(url, 224, 6, 64)
                {
                    out.push_str(&enc.cache_key_marker);
                }
            }
        }
    }
    out
}

fn extract_prompt_from_messages(json: &JsonValue, engine: &StrataServeEngine) -> String {
    if let Some(p) = json.get("prompt").and_then(JsonValue::as_str)
        && json.get("messages").is_none()
    {
        return p.to_owned();
    }

    let tok = &engine.tokenizer;
    let is_chatml = tok.token_id("<|im_start|>").is_some() && tok.token_id("<|im_end|>").is_some();
    let is_llama3 = !is_chatml
        && tok.token_id("<|start_header_id|>").is_some()
        && tok.token_id("<|eot_id|>").is_some();
    let is_gemma = !is_chatml
        && !is_llama3
        && tok.token_id("<start_of_turn>").is_some()
        && tok.token_id("<end_of_turn>").is_some();

    let mut pairs: Vec<(String, String)> = Vec::new();
    if let Some(sys) = json.get("system").and_then(JsonValue::as_str) {
        pairs.push(("system".to_owned(), sys.to_owned()));
    }
    if let Some(msgs) = json.get("messages").and_then(JsonValue::as_array) {
        for msg in msgs {
            let role = msg
                .get("role")
                .and_then(JsonValue::as_str)
                .unwrap_or("user")
                .to_owned();
            pairs.push((role, extract_message_content(msg)));
        }
    }

    let mut prompt = String::new();
    if is_chatml {
        let has_system = pairs.iter().any(|(r, _)| r == "system");
        if !has_system {
            prompt.push_str("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n");
        }
        for (role, content) in &pairs {
            prompt.push_str("<|im_start|>");
            prompt.push_str(role);
            prompt.push('\n');
            prompt.push_str(content);
            prompt.push_str("<|im_end|>\n");
        }
        prompt.push_str("<|im_start|>assistant\n");
    } else if is_llama3 {
        prompt.push_str("<|begin_of_text|>");
        for (role, content) in &pairs {
            prompt.push_str("<|start_header_id|>");
            prompt.push_str(role);
            prompt.push_str("<|end_header_id|>\n\n");
            prompt.push_str(content);
            prompt.push_str("<|eot_id|>");
        }
        prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    } else if is_gemma {
        for (role, content) in &pairs {
            let g_role = if role == "assistant" {
                "model"
            } else {
                role.as_str()
            };
            prompt.push_str("<start_of_turn>");
            prompt.push_str(g_role);
            prompt.push('\n');
            prompt.push_str(content);
            prompt.push_str("<end_of_turn>\n");
        }
        prompt.push_str("<start_of_turn>model\n");
    } else {
        for (role, content) in &pairs {
            prompt.push_str(role);
            prompt.push_str(": ");
            prompt.push_str(content);
            prompt.push('\n');
        }
    }
    prompt
}

fn extract_stop_sequences(json: &JsonValue) -> Vec<String> {
    let mut stops = Vec::new();
    for key in ["stop", "stop_sequences"] {
        if let Some(val) = json.get(key) {
            if let Some(s) = val.as_str() {
                if !s.is_empty() {
                    stops.push(s.to_owned());
                }
            } else if let Some(arr) = val.as_array() {
                for item in arr {
                    if let Some(s) = item.as_str()
                        && !s.is_empty()
                    {
                        stops.push(s.to_owned());
                    }
                }
            }
        }
    }
    stops
}

fn extract_tools(json: &JsonValue) -> Vec<ToolSpec> {
    let mut out = Vec::new();
    let Some(arr) = json.get("tools").and_then(JsonValue::as_array) else {
        return out;
    };
    for item in arr {
        // Support both OpenAI `{"type":"function","function":{"name":...}}` and Anthropic `{"name":...}`
        let fn_obj = item.get("function").unwrap_or(item);
        let Some(name) = fn_obj.get("name").and_then(JsonValue::as_str) else {
            continue;
        };
        let description = fn_obj
            .get("description")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let schema = fn_obj
            .get("parameters")
            .or_else(|| fn_obj.get("input_schema"));
        let mut required_args = Vec::new();
        if let Some(req) = schema
            .and_then(|s| s.get("required"))
            .and_then(JsonValue::as_array)
        {
            for r in req {
                if let Some(s) = r.as_str() {
                    required_args.push(s.to_owned());
                }
            }
        }
        out.push(ToolSpec {
            name: name.to_owned(),
            description,
            required_args,
        });
    }
    out
}

fn build_generate_request(
    json: &JsonValue,
    engine: &StrataServeEngine,
) -> (GenerateRequest, Vec<String>) {
    let prompt = extract_prompt_from_messages(json, engine);
    let max_tokens = json
        .get("max_tokens")
        .or_else(|| json.get("max_completion_tokens"))
        .and_then(JsonValue::as_u64)
        .unwrap_or(256) as usize;
    let temperature = json
        .get("temperature")
        .and_then(JsonValue::as_f64)
        .unwrap_or(0.0) as f32;
    let top_p = json
        .get("top_p")
        .and_then(JsonValue::as_f64)
        .unwrap_or(0.95) as f32;
    let seed = json.get("seed").and_then(JsonValue::as_u64).unwrap_or(42);
    let reasoning_effort = json
        .get("reasoning_effort")
        .and_then(JsonValue::as_str)
        .map(ReasoningEffort::parse_str)
        .or_else(|| {
            json.get("thinking")
                .and_then(|t| t.get("type"))
                .and_then(JsonValue::as_str)
                .map(|t| {
                    if t == "enabled" {
                        ReasoningEffort::High
                    } else {
                        ReasoningEffort::None
                    }
                })
        })
        .unwrap_or(ReasoningEffort::None);
    let tools = extract_tools(json);
    let stops = extract_stop_sequences(json);
    (
        GenerateRequest {
            prompt,
            max_tokens,
            temperature,
            top_p,
            seed,
            reasoning_effort,
            tools,
        },
        stops,
    )
}

fn handle_openai_completions(stream: &mut TcpStream, engine: &StrataServeEngine, body: &str) {
    let json = match parse_json(body) {
        Ok(v) => v,
        Err(e) => {
            let mut err = BTreeMap::new();
            err.insert("error".to_owned(), JsonValue::Str(e.to_string()));
            let _ = write_json_response(
                stream,
                400,
                "Bad Request",
                &JsonValue::Object(err).to_json_string(),
            );
            return;
        }
    };
    let req_id = format!("cmpl-strata-{}", REQ_SEQ.fetch_add(1, Ordering::Relaxed));
    let model = json
        .get("model")
        .and_then(JsonValue::as_str)
        .unwrap_or(&engine.model_id)
        .to_owned();
    let prompt = json
        .get("prompt")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_owned();
    let suffix = json
        .get("suffix")
        .and_then(JsonValue::as_str)
        .map(ToOwned::to_owned);
    let max_tokens = json
        .get("max_tokens")
        .and_then(JsonValue::as_u64)
        .unwrap_or(48) as usize;
    let temperature = json
        .get("temperature")
        .and_then(JsonValue::as_f64)
        .unwrap_or(0.0) as f32;
    let top_p = json
        .get("top_p")
        .and_then(JsonValue::as_f64)
        .unwrap_or(0.95) as f32;
    let default_rep = if suffix.as_deref().is_some_and(|s| !s.is_empty()) {
        1.12_f32
    } else {
        1.0_f32
    };
    let repetition_penalty = json
        .get("repetition_penalty")
        .and_then(JsonValue::as_f64)
        .map_or(default_rep, |v| v as f32);
    let seed = json.get("seed").and_then(JsonValue::as_u64).unwrap_or(42);
    let stops = extract_stop_sequences(&json);
    let session_id = json
        .get("session_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("copilot")
        .to_owned();
    let plasticity = json.get("plasticity").and_then(JsonValue::as_bool);
    let episodic_cache = json.get("episodic_cache").and_then(JsonValue::as_bool);
    let mutate_session = json
        .get("mutate_session")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let max_thought_ticks = json
        .get("max_thought_ticks")
        .and_then(JsonValue::as_u64)
        .map_or(1, |v| (v as u32).clamp(1, 16));
    let thought_threshold = json
        .get("thought_threshold")
        .and_then(JsonValue::as_f64)
        .map_or(0.85_f32, |v| (v as f32).clamp(0.05, 0.999));
    let search_budget = json
        .get("search_budget")
        .and_then(JsonValue::as_u64)
        .map_or(1_u32, |v| (v as u32).clamp(1, 64));

    let comp_req = CompletionRequest {
        prompt,
        suffix,
        max_tokens,
        temperature,
        top_p,
        repetition_penalty,
        seed,
        stops,
        session_id,
        plasticity,
        episodic_cache,
        mutate_session,
        max_thought_ticks,
        thought_threshold,
    };

    match engine.complete_fim(&comp_req) {
        Ok(resp) => {
            let mut choice = BTreeMap::new();
            choice.insert("text".to_owned(), JsonValue::Str(resp.text));
            choice.insert("index".to_owned(), JsonValue::Int(0));
            choice.insert(
                "finish_reason".to_owned(),
                JsonValue::Str(resp.finish_reason),
            );

            let mut usage = BTreeMap::new();
            usage.insert(
                "prompt_tokens".to_owned(),
                JsonValue::Int(resp.prompt_tokens as i64),
            );
            usage.insert(
                "completion_tokens".to_owned(),
                JsonValue::Int(resp.generated_tokens.len() as i64),
            );
            usage.insert(
                "total_tokens".to_owned(),
                JsonValue::Int((resp.prompt_tokens + resp.generated_tokens.len()) as i64),
            );

            let mut tele = BTreeMap::new();
            tele.insert("ttft_ms".to_owned(), JsonValue::Float(resp.ttft_ms));
            tele.insert("elapsed_ms".to_owned(), JsonValue::Float(resp.elapsed_ms));
            tele.insert(
                "decode_tok_s".to_owned(),
                JsonValue::Float(resp.decode_tok_s),
            );
            tele.insert("vram_mib".to_owned(), JsonValue::Float(resp.vram_mib));
            tele.insert("fim_mode".to_owned(), JsonValue::Bool(resp.fim_mode));
            tele.insert("session_id".to_owned(), JsonValue::Str(resp.session_id));
            tele.insert("plasticity".to_owned(), JsonValue::Bool(resp.plasticity));
            tele.insert(
                "mean_thought_ticks".to_owned(),
                JsonValue::Float(f64::from(resp.mean_thought_ticks)),
            );
            tele.insert(
                "max_thought_ticks_used".to_owned(),
                JsonValue::Int(i64::from(resp.max_thought_ticks_used)),
            );
            tele.insert(
                "search_budget".to_owned(),
                JsonValue::Int(i64::from(search_budget)),
            );
            tele.insert(
                "token_ids".to_owned(),
                JsonValue::Array(
                    resp.generated_tokens
                        .iter()
                        .map(|&t| JsonValue::Int(i64::from(t)))
                        .collect(),
                ),
            );

            let mut root = BTreeMap::new();
            root.insert("id".to_owned(), JsonValue::Str(req_id));
            root.insert(
                "object".to_owned(),
                JsonValue::Str("text_completion".to_owned()),
            );
            root.insert("model".to_owned(), JsonValue::Str(model));
            root.insert(
                "choices".to_owned(),
                JsonValue::Array(vec![JsonValue::Object(choice)]),
            );
            root.insert("usage".to_owned(), JsonValue::Object(usage));
            root.insert("strata_telemetry".to_owned(), JsonValue::Object(tele));

            let _ =
                write_json_response(stream, 200, "OK", &JsonValue::Object(root).to_json_string());
        }
        Err(e) => {
            let mut err = BTreeMap::new();
            err.insert("error".to_owned(), JsonValue::Str(e.to_string()));
            let _ = write_json_response(
                stream,
                503,
                "Service Unavailable",
                &JsonValue::Object(err).to_json_string(),
            );
        }
    }
}

fn handle_openai_chat(stream: &mut TcpStream, engine: &StrataServeEngine, body: &str) {
    let json = match parse_json(body) {
        Ok(v) => v,
        Err(e) => {
            let mut err = BTreeMap::new();
            err.insert("error".to_owned(), JsonValue::Str(e.to_string()));
            let _ = write_json_response(
                stream,
                400,
                "Bad Request",
                &JsonValue::Object(err).to_json_string(),
            );
            return;
        }
    };
    let req_id = format!(
        "chatcmpl-strata-{}",
        REQ_SEQ.fetch_add(1, Ordering::Relaxed)
    );
    let model = json
        .get("model")
        .and_then(JsonValue::as_str)
        .unwrap_or(&engine.model_id)
        .to_owned();
    let is_stream = json
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let max_thought_ticks = json
        .get("max_thought_ticks")
        .and_then(JsonValue::as_u64)
        .map_or(1_u32, |v| (v as u32).clamp(1, 16));
    let search_budget = json
        .get("search_budget")
        .and_then(JsonValue::as_u64)
        .map_or(1_u32, |v| (v as u32).clamp(1, 64));
    let (gen_req, stops) = build_generate_request(&json, engine);

    if is_stream {
        if write_sse_headers(stream).is_err() {
            return;
        }
        let gen_res = engine.generate_stream_with_stops(&gen_req, &stops, |delta| {
            let mut d = BTreeMap::new();
            if delta.is_reasoning {
                d.insert(
                    "reasoning_content".to_owned(),
                    JsonValue::Str(delta.text.clone()),
                );
            } else {
                d.insert("content".to_owned(), JsonValue::Str(delta.text.clone()));
            }
            let mut ch = BTreeMap::new();
            ch.insert("index".to_owned(), JsonValue::Int(0));
            ch.insert("delta".to_owned(), JsonValue::Object(d));
            ch.insert("finish_reason".to_owned(), JsonValue::Null);
            let mut chunk = BTreeMap::new();
            chunk.insert("id".to_owned(), JsonValue::Str(req_id.clone()));
            chunk.insert(
                "object".to_owned(),
                JsonValue::Str("chat.completion.chunk".to_owned()),
            );
            chunk.insert("model".to_owned(), JsonValue::Str(model.clone()));
            chunk.insert(
                "choices".to_owned(),
                JsonValue::Array(vec![JsonValue::Object(ch)]),
            );
            let line = format!("data: {}\n\n", JsonValue::Object(chunk).to_json_string());
            let _ = stream.write_all(line.as_bytes());
            let _ = stream.flush();
        });

        match gen_res {
            Ok(resp) => {
                let mut ch = BTreeMap::new();
                ch.insert("index".to_owned(), JsonValue::Int(0));
                ch.insert("delta".to_owned(), JsonValue::Object(BTreeMap::new()));
                ch.insert(
                    "finish_reason".to_owned(),
                    JsonValue::Str(resp.finish_reason),
                );
                let mut fin = BTreeMap::new();
                fin.insert("id".to_owned(), JsonValue::Str(req_id));
                fin.insert(
                    "object".to_owned(),
                    JsonValue::Str("chat.completion.chunk".to_owned()),
                );
                fin.insert("model".to_owned(), JsonValue::Str(model));
                fin.insert(
                    "choices".to_owned(),
                    JsonValue::Array(vec![JsonValue::Object(ch)]),
                );
                let _ = stream.write_all(
                    format!(
                        "data: {}\n\ndata: [DONE]\n\n",
                        JsonValue::Object(fin).to_json_string()
                    )
                    .as_bytes(),
                );
                let _ = stream.flush();
            }
            Err(e) => {
                let _ = stream.write_all(format!("data: {{\"error\":\"{e}\"}}\n\n").as_bytes());
                let _ = stream.flush();
            }
        }
        return;
    }

    match engine.generate_stream_with_stops(&gen_req, &stops, |_| {}) {
        Ok(resp) => {
            let mut msg = BTreeMap::new();
            msg.insert("role".to_owned(), JsonValue::Str("assistant".to_owned()));
            msg.insert("content".to_owned(), JsonValue::Str(resp.content_text));
            if !resp.reasoning_text.is_empty() {
                msg.insert(
                    "reasoning_content".to_owned(),
                    JsonValue::Str(resp.reasoning_text),
                );
            }
            if !resp.tool_calls.is_empty() {
                let tcs: Vec<JsonValue> = resp
                    .tool_calls
                    .iter()
                    .map(|tc| {
                        let mut fn_m = BTreeMap::new();
                        fn_m.insert("name".to_owned(), JsonValue::Str(tc.name.clone()));
                        fn_m.insert(
                            "arguments".to_owned(),
                            JsonValue::Str(tc.arguments_json.clone()),
                        );
                        let mut obj = BTreeMap::new();
                        obj.insert("id".to_owned(), JsonValue::Str(tc.id.clone()));
                        obj.insert("type".to_owned(), JsonValue::Str("function".to_owned()));
                        obj.insert("function".to_owned(), JsonValue::Object(fn_m));
                        JsonValue::Object(obj)
                    })
                    .collect();
                msg.insert("tool_calls".to_owned(), JsonValue::Array(tcs));
            }

            let mut choice = BTreeMap::new();
            choice.insert("index".to_owned(), JsonValue::Int(0));
            choice.insert("message".to_owned(), JsonValue::Object(msg));
            choice.insert(
                "finish_reason".to_owned(),
                JsonValue::Str(resp.finish_reason),
            );

            let mut usage = BTreeMap::new();
            usage.insert(
                "prompt_tokens".to_owned(),
                JsonValue::Int(resp.prompt_tokens as i64),
            );
            usage.insert(
                "cached_tokens".to_owned(),
                JsonValue::Int(resp.cached_prefix_tokens as i64),
            );
            usage.insert(
                "completion_tokens".to_owned(),
                JsonValue::Int(resp.generated_tokens.len() as i64),
            );
            usage.insert(
                "total_tokens".to_owned(),
                JsonValue::Int((resp.prompt_tokens + resp.generated_tokens.len()) as i64),
            );

            let mut tele = BTreeMap::new();
            tele.insert("ttft_us".to_owned(), JsonValue::Int(resp.ttft_us as i64));
            tele.insert("total_us".to_owned(), JsonValue::Int(resp.total_us as i64));
            tele.insert(
                "spec_drafted".to_owned(),
                JsonValue::Int(resp.spec_drafted as i64),
            );
            tele.insert(
                "spec_accepted".to_owned(),
                JsonValue::Int(resp.spec_accepted as i64),
            );
            tele.insert(
                "max_thought_ticks".to_owned(),
                JsonValue::Int(i64::from(max_thought_ticks)),
            );
            tele.insert(
                "search_budget".to_owned(),
                JsonValue::Int(i64::from(search_budget)),
            );
            tele.insert(
                "token_ids".to_owned(),
                JsonValue::Array(
                    resp.generated_tokens
                        .iter()
                        .map(|&t| JsonValue::Int(i64::from(t)))
                        .collect(),
                ),
            );

            let mut root = BTreeMap::new();
            root.insert("id".to_owned(), JsonValue::Str(req_id));
            root.insert(
                "object".to_owned(),
                JsonValue::Str("chat.completion".to_owned()),
            );
            root.insert("model".to_owned(), JsonValue::Str(model));
            root.insert(
                "choices".to_owned(),
                JsonValue::Array(vec![JsonValue::Object(choice)]),
            );
            root.insert("usage".to_owned(), JsonValue::Object(usage));
            root.insert("strata_telemetry".to_owned(), JsonValue::Object(tele));

            let _ =
                write_json_response(stream, 200, "OK", &JsonValue::Object(root).to_json_string());
        }
        Err(e) => {
            let mut err = BTreeMap::new();
            err.insert("error".to_owned(), JsonValue::Str(e.to_string()));
            let _ = write_json_response(
                stream,
                503,
                "Service Unavailable",
                &JsonValue::Object(err).to_json_string(),
            );
        }
    }
}

fn handle_anthropic_messages(stream: &mut TcpStream, engine: &StrataServeEngine, body: &str) {
    let json = match parse_json(body) {
        Ok(v) => v,
        Err(e) => {
            let mut err = BTreeMap::new();
            err.insert("error".to_owned(), JsonValue::Str(e.to_string()));
            let _ = write_json_response(
                stream,
                400,
                "Bad Request",
                &JsonValue::Object(err).to_json_string(),
            );
            return;
        }
    };
    let msg_id = format!("msg_strata_{}", REQ_SEQ.fetch_add(1, Ordering::Relaxed));
    let model = json
        .get("model")
        .and_then(JsonValue::as_str)
        .unwrap_or(&engine.model_id)
        .to_owned();
    let is_stream = json
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let (gen_req, stops) = build_generate_request(&json, engine);

    if is_stream {
        if write_sse_headers(stream).is_err() {
            return;
        }
        let start_evt = format!(
            "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"{msg_id}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"{model}\",\"content\":[]}}}}\n\n\
             event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n"
        );
        if stream.write_all(start_evt.as_bytes()).is_err() {
            return;
        }
        let _ = stream.flush();

        let gen_res = engine.generate_stream_with_stops(&gen_req, &stops, |delta| {
            let mut d = BTreeMap::new();
            if delta.is_reasoning {
                d.insert(
                    "type".to_owned(),
                    JsonValue::Str("thinking_delta".to_owned()),
                );
                d.insert("thinking".to_owned(), JsonValue::Str(delta.text.clone()));
            } else {
                d.insert("type".to_owned(), JsonValue::Str("text_delta".to_owned()));
                d.insert("text".to_owned(), JsonValue::Str(delta.text.clone()));
            }
            let mut evt = BTreeMap::new();
            evt.insert(
                "type".to_owned(),
                JsonValue::Str("content_block_delta".to_owned()),
            );
            evt.insert("index".to_owned(), JsonValue::Int(0));
            evt.insert("delta".to_owned(), JsonValue::Object(d));
            let chunk = format!(
                "event: content_block_delta\ndata: {}\n\n",
                JsonValue::Object(evt).to_json_string()
            );
            let _ = stream.write_all(chunk.as_bytes());
            let _ = stream.flush();
        });

        let out_tokens = gen_res.as_ref().map_or(0, |r| r.generated_tokens.len());
        let end_evt = format!(
            "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n\
             event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"end_turn\"}},\"usage\":{{\"output_tokens\":{out_tokens}}}}}\n\n\
             event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
        );
        let _ = stream.write_all(end_evt.as_bytes());
        let _ = stream.flush();
        return;
    }

    match engine.generate_stream_with_stops(&gen_req, &stops, |_| {}) {
        Ok(resp) => {
            let mut content = Vec::new();
            if !resp.reasoning_text.is_empty() {
                let mut tb = BTreeMap::new();
                tb.insert("type".to_owned(), JsonValue::Str("thinking".to_owned()));
                tb.insert("thinking".to_owned(), JsonValue::Str(resp.reasoning_text));
                content.push(JsonValue::Object(tb));
            }
            let mut txt = BTreeMap::new();
            txt.insert("type".to_owned(), JsonValue::Str("text".to_owned()));
            txt.insert("text".to_owned(), JsonValue::Str(resp.content_text));
            content.push(JsonValue::Object(txt));

            for tc in &resp.tool_calls {
                let mut tu = BTreeMap::new();
                tu.insert("type".to_owned(), JsonValue::Str("tool_use".to_owned()));
                tu.insert("id".to_owned(), JsonValue::Str(tc.id.clone()));
                tu.insert("name".to_owned(), JsonValue::Str(tc.name.clone()));
                let input_val =
                    parse_json(&tc.arguments_json).unwrap_or(JsonValue::Object(BTreeMap::new()));
                tu.insert("input".to_owned(), input_val);
                content.push(JsonValue::Object(tu));
            }

            let mut usage = BTreeMap::new();
            usage.insert(
                "input_tokens".to_owned(),
                JsonValue::Int(resp.prompt_tokens as i64),
            );
            usage.insert(
                "cache_read_input_tokens".to_owned(),
                JsonValue::Int(resp.cached_prefix_tokens as i64),
            );
            usage.insert(
                "output_tokens".to_owned(),
                JsonValue::Int(resp.generated_tokens.len() as i64),
            );

            let mut root = BTreeMap::new();
            root.insert("id".to_owned(), JsonValue::Str(msg_id));
            root.insert("type".to_owned(), JsonValue::Str("message".to_owned()));
            root.insert("role".to_owned(), JsonValue::Str("assistant".to_owned()));
            root.insert("model".to_owned(), JsonValue::Str(model));
            root.insert("content".to_owned(), JsonValue::Array(content));
            root.insert(
                "stop_reason".to_owned(),
                JsonValue::Str(if resp.tool_calls.is_empty() {
                    "end_turn".to_owned()
                } else {
                    "tool_use".to_owned()
                }),
            );
            root.insert("usage".to_owned(), JsonValue::Object(usage));

            let _ =
                write_json_response(stream, 200, "OK", &JsonValue::Object(root).to_json_string());
        }
        Err(e) => {
            let mut err = BTreeMap::new();
            err.insert("error".to_owned(), JsonValue::Str(e.to_string()));
            let _ = write_json_response(
                stream,
                503,
                "Service Unavailable",
                &JsonValue::Object(err).to_json_string(),
            );
        }
    }
}

fn handle_lora_load(stream: &mut TcpStream, engine: &StrataServeEngine, body: &str) {
    let Ok(json) = parse_json(body) else {
        let _ = write_json_response(stream, 400, "Bad Request", r#"{"error":"invalid JSON"}"#);
        return;
    };
    let adapter_id = json
        .get("adapter_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_owned();
    let rank = json
        .get("rank")
        .and_then(JsonValue::as_i64)
        .map_or(16, |v| v.max(0) as u32);
    let alpha = json
        .get("alpha")
        .and_then(JsonValue::as_f64)
        .unwrap_or(f64::from(rank) * 2.0) as f32;
    let in_features = json
        .get("in_features")
        .and_then(JsonValue::as_i64)
        .map_or(engine.config.hidden_size, |v| v.max(0) as usize);
    let out_features = json
        .get("out_features")
        .and_then(JsonValue::as_i64)
        .map_or(engine.config.hidden_size, |v| v.max(0) as usize);
    let source_path = json
        .get("path")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_owned();

    match engine.lora_registry.load_adapter(
        adapter_id,
        rank,
        alpha,
        in_features,
        out_features,
        source_path,
        Vec::new(),
        Vec::new(),
    ) {
        Ok(info) => {
            let mut m = BTreeMap::new();
            m.insert("status".to_owned(), JsonValue::Str("loaded".to_owned()));
            m.insert("adapter_id".to_owned(), JsonValue::Str(info.adapter_id));
            m.insert(
                "slot_index".to_owned(),
                JsonValue::Int(i64::from(info.slot_index)),
            );
            m.insert("rank".to_owned(), JsonValue::Int(i64::from(info.rank)));
            m.insert(
                "active_adapters".to_owned(),
                JsonValue::Int(engine.lora_registry.len() as i64),
            );
            let _ = write_json_response(stream, 200, "OK", &JsonValue::Object(m).to_json_string());
        }
        Err(e) => {
            let mut err = BTreeMap::new();
            err.insert("error".to_owned(), JsonValue::Str(e.to_string()));
            let _ = write_json_response(
                stream,
                400,
                "Bad Request",
                &JsonValue::Object(err).to_json_string(),
            );
        }
    }
}

fn handle_lora_unload(stream: &mut TcpStream, engine: &StrataServeEngine, body: &str) {
    let Ok(json) = parse_json(body) else {
        let _ = write_json_response(stream, 400, "Bad Request", r#"{"error":"invalid JSON"}"#);
        return;
    };
    let adapter_id = json
        .get("adapter_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    match engine.lora_registry.unload_adapter(adapter_id) {
        Ok(removed) => {
            let mut m = BTreeMap::new();
            m.insert(
                "status".to_owned(),
                JsonValue::Str(if removed { "unloaded" } else { "not_found" }.to_owned()),
            );
            m.insert(
                "adapter_id".to_owned(),
                JsonValue::Str(adapter_id.to_owned()),
            );
            m.insert(
                "active_adapters".to_owned(),
                JsonValue::Int(engine.lora_registry.len() as i64),
            );
            let _ = write_json_response(stream, 200, "OK", &JsonValue::Object(m).to_json_string());
        }
        Err(e) => {
            let mut err = BTreeMap::new();
            err.insert("error".to_owned(), JsonValue::Str(e.to_string()));
            let _ = write_json_response(
                stream,
                500,
                "Internal Server Error",
                &JsonValue::Object(err).to_json_string(),
            );
        }
    }
}

fn handle_lora_list(stream: &mut TcpStream, engine: &StrataServeEngine) {
    let adapters = engine.lora_registry.list_adapters().unwrap_or_default();
    let arr: Vec<JsonValue> = adapters
        .into_iter()
        .map(|a| {
            let mut o = BTreeMap::new();
            o.insert("adapter_id".to_owned(), JsonValue::Str(a.adapter_id));
            o.insert(
                "slot_index".to_owned(),
                JsonValue::Int(i64::from(a.slot_index)),
            );
            o.insert("rank".to_owned(), JsonValue::Int(i64::from(a.rank)));
            o.insert("alpha".to_owned(), JsonValue::Float(f64::from(a.alpha)));
            o.insert("path".to_owned(), JsonValue::Str(a.source_path));
            JsonValue::Object(o)
        })
        .collect();
    let mut root = BTreeMap::new();
    root.insert("count".to_owned(), JsonValue::Int(arr.len() as i64));
    root.insert("adapters".to_owned(), JsonValue::Array(arr));
    let _ = write_json_response(stream, 200, "OK", &JsonValue::Object(root).to_json_string());
}

fn handle_living_session_get(stream: &mut TcpStream, engine: &StrataServeEngine, path: &str) {
    let Some(rest) = path.strip_prefix("/v1/sessions/") else {
        let _ = write_json_response(
            stream,
            404,
            "Not Found",
            r#"{"error":"invalid session route"}"#,
        );
        return;
    };
    let Some((session_id, action)) = rest.split_once('/') else {
        let _ = write_json_response(
            stream,
            404,
            "Not Found",
            r#"{"error":"expected /v1/sessions/{id}/{status|neurogenesis}"}"#,
        );
        return;
    };
    match action {
        "status" => match engine.session_status(session_id) {
            Ok(rep) => {
                let mut m = BTreeMap::new();
                m.insert("status".to_owned(), JsonValue::Str("ok".to_owned()));
                m.insert("session_id".to_owned(), JsonValue::Str(rep.session_id));
                m.insert("exists".to_owned(), JsonValue::Bool(rep.exists));
                m.insert("model_id".to_owned(), JsonValue::Str(rep.model_id));
                m.insert("seq_len".to_owned(), JsonValue::Int(rep.seq_len as i64));
                m.insert(
                    "tokens_ingested".to_owned(),
                    JsonValue::Int(rep.seq_len as i64),
                );
                m.insert(
                    "episodic_entries".to_owned(),
                    JsonValue::Int(rep.episodic_entries as i64),
                );
                m.insert(
                    "stgp_bytes".to_owned(),
                    JsonValue::Int(rep.stgp_bytes as i64),
                );
                m.insert(
                    "plasticity_enabled".to_owned(),
                    JsonValue::Bool(rep.plasticity_enabled),
                );
                m.insert("vram_mib".to_owned(), JsonValue::Float(rep.vram_mib));
                m.insert("engram_mib".to_owned(), JsonValue::Float(rep.engram_mib));
                m.insert(
                    "consolidating".to_owned(),
                    JsonValue::Bool(rep.consolidating),
                );
                m.insert(
                    "consolidation_runs".to_owned(),
                    JsonValue::Int(rep.consolidation_runs as i64),
                );
                m.insert(
                    "last_sleep_summary".to_owned(),
                    JsonValue::Str(rep.last_sleep_summary),
                );
                m.insert("dreaming".to_owned(), JsonValue::Bool(rep.dreaming));
                m.insert(
                    "dream_runs".to_owned(),
                    JsonValue::Int(rep.dream_runs as i64),
                );
                m.insert(
                    "last_dream_summary".to_owned(),
                    JsonValue::Str(rep.last_dream_summary),
                );
                let _ =
                    write_json_response(stream, 200, "OK", &JsonValue::Object(m).to_json_string());
            }
            Err(e) => write_session_error(stream, 400, "Bad Request", &e.to_string()),
        },
        "neurogenesis" => match engine.session_neurogenesis(session_id) {
            Ok(rep) => {
                let mut m = BTreeMap::new();
                m.insert("status".to_owned(), JsonValue::Str("ok".to_owned()));
                m.insert("session_id".to_owned(), JsonValue::Str(rep.session_id));
                m.insert("exists".to_owned(), JsonValue::Bool(rep.exists));
                m.insert("stengm_magic".to_owned(), JsonValue::Str(rep.stengm_magic));
                m.insert(
                    "active_engram_banks".to_owned(),
                    JsonValue::Int(rep.active_engram_banks as i64),
                );
                m.insert(
                    "engram_host_bytes".to_owned(),
                    JsonValue::Int(rep.engram_host_bytes as i64),
                );
                m.insert("engram_mib".to_owned(), JsonValue::Float(rep.engram_mib));
                m.insert(
                    "active_capsules".to_owned(),
                    JsonValue::Int(rep.active_capsules as i64),
                );
                m.insert(
                    "max_capsule_vram_mib".to_owned(),
                    JsonValue::Float(rep.max_capsule_vram_mib),
                );
                m.insert(
                    "plastic_layers".to_owned(),
                    JsonValue::Int(rep.plastic_layers as i64),
                );
                m.insert(
                    "episodic_entries".to_owned(),
                    JsonValue::Int(rep.episodic_entries as i64),
                );
                m.insert("seq_len".to_owned(), JsonValue::Int(rep.seq_len as i64));
                m.insert("vram_mib".to_owned(), JsonValue::Float(rep.vram_mib));
                m.insert(
                    "dream_runs".to_owned(),
                    JsonValue::Int(rep.dream_runs as i64),
                );
                m.insert(
                    "consolidation_runs".to_owned(),
                    JsonValue::Int(rep.consolidation_runs as i64),
                );
                let _ =
                    write_json_response(stream, 200, "OK", &JsonValue::Object(m).to_json_string());
            }
            Err(e) => write_session_error(stream, 400, "Bad Request", &e.to_string()),
        },
        _ => {
            let _ = write_json_response(
                stream,
                404,
                "Not Found",
                r#"{"error":"unknown GET session action (expected status or neurogenesis)"}"#,
            );
        }
    }
}

fn handle_living_session(
    stream: &mut TcpStream,
    engine: &StrataServeEngine,
    path: &str,
    body: &str,
) {
    let Some(rest) = path.strip_prefix("/v1/sessions/") else {
        let _ = write_json_response(
            stream,
            404,
            "Not Found",
            r#"{"error":"invalid session route"}"#,
        );
        return;
    };
    let Some((session_id, action)) = rest.split_once('/') else {
        let _ = write_json_response(
            stream,
            404,
            "Not Found",
            r#"{"error":"expected /v1/sessions/{id}/{save_plastic_state|load_plastic_state|step|reset}"}"#,
        );
        return;
    };

    let json = if body.trim().is_empty() {
        JsonValue::Object(BTreeMap::new())
    } else {
        match parse_json(body) {
            Ok(v) => v,
            Err(_) => {
                let _ =
                    write_json_response(stream, 400, "Bad Request", r#"{"error":"invalid JSON"}"#);
                return;
            }
        }
    };
    let opt_path = json
        .get("path")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from);

    match action {
        "save_plastic_state" => match engine.save_plastic_state(session_id, opt_path.as_deref()) {
            Ok(info) => write_plastic_summary(stream, &info),
            Err(e) => write_session_error(stream, 400, "Bad Request", &e.to_string()),
        },
        "load_plastic_state" => match engine.load_plastic_state(session_id, opt_path.as_deref()) {
            Ok(info) => write_plastic_summary(stream, &info),
            Err(e) => write_session_error(stream, 404, "Not Found", &e.to_string()),
        },
        "reset" => match engine.reset_plastic_session(session_id) {
            Ok(info) => write_plastic_summary(stream, &info),
            Err(e) => write_session_error(stream, 400, "Bad Request", &e.to_string()),
        },
        "step" => {
            let mut tokens: Vec<u32> = Vec::new();
            if let Some(arr) = json.get("tokens").and_then(JsonValue::as_array) {
                for item in arr {
                    if let Some(v) = item.as_i64()
                        && v >= 0
                    {
                        tokens.push(v as u32);
                    }
                }
            } else if let Some(prompt) = json.get("prompt").and_then(JsonValue::as_str) {
                tokens = engine.tokenizer.encode(prompt);
            }
            let plasticity = json
                .get("plasticity")
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            let compute_nll = json
                .get("compute_nll")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let episodic_opt = json.get("episodic_cache").and_then(JsonValue::as_bool);
            let step_res = match episodic_opt {
                Some(ep) => {
                    engine.session_step_tokens_v3(session_id, &tokens, plasticity, ep, compute_nll)
                }
                None => engine.session_step_tokens_ex(session_id, &tokens, plasticity, compute_nll),
            };
            match step_res {
                Ok(res) => {
                    let mut m = BTreeMap::new();
                    m.insert("status".to_owned(), JsonValue::Str("ok".to_owned()));
                    m.insert("session_id".to_owned(), JsonValue::Str(res.session_id));
                    m.insert("seq_len".to_owned(), JsonValue::Int(res.seq_len as i64));
                    m.insert(
                        "tokens_processed".to_owned(),
                        JsonValue::Int(res.tokens_processed as i64),
                    );
                    m.insert("plasticity".to_owned(), JsonValue::Bool(res.plasticity));
                    m.insert(
                        "mean_nll".to_owned(),
                        JsonValue::Float(f64::from(res.mean_nll)),
                    );
                    m.insert(
                        "ppl".to_owned(),
                        JsonValue::Float((f64::from(res.mean_nll).min(20.0)).exp()),
                    );
                    m.insert("elapsed_ms".to_owned(), JsonValue::Float(res.elapsed_ms));
                    m.insert(
                        "tok_s".to_owned(),
                        JsonValue::Float(if res.elapsed_ms > 0.0 {
                            (res.tokens_processed as f64) / (res.elapsed_ms / 1000.0)
                        } else {
                            0.0
                        }),
                    );
                    m.insert(
                        "next_token".to_owned(),
                        JsonValue::Int(i64::from(res.next_token)),
                    );
                    m.insert(
                        "state_bytes".to_owned(),
                        JsonValue::Int(res.state_bytes as i64),
                    );
                    m.insert("sha256".to_owned(), JsonValue::Str(res.sha256));
                    let logit_vals: Vec<JsonValue> = res
                        .logits
                        .iter()
                        .take(32)
                        .map(|&v| JsonValue::Float(f64::from(v)))
                        .collect();
                    m.insert("logits_head".to_owned(), JsonValue::Array(logit_vals));
                    let _ = write_json_response(
                        stream,
                        200,
                        "OK",
                        &JsonValue::Object(m).to_json_string(),
                    );
                }
                Err(e) => write_session_error(stream, 400, "Bad Request", &e.to_string()),
            }
        }
        "generate" => {
            let prompt = json.get("prompt").and_then(JsonValue::as_str).unwrap_or("");
            let max_tokens = json
                .get("max_tokens")
                .and_then(JsonValue::as_i64)
                .map_or(64, |v| v.clamp(1, 512) as usize);
            let temperature = json
                .get("temperature")
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.0) as f32;
            let top_p = json
                .get("top_p")
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.95) as f32;
            let seed = json
                .get("seed")
                .and_then(JsonValue::as_i64)
                .map_or(42, |v| v.max(0) as u64);
            let plasticity = json
                .get("plasticity")
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            let mutate_session = json
                .get("mutate_session")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let episodic_opt = json.get("episodic_cache").and_then(JsonValue::as_bool);
            let gen_res = match episodic_opt {
                Some(ep) => engine.session_generate_v3(
                    session_id,
                    prompt,
                    max_tokens,
                    temperature,
                    top_p,
                    seed,
                    plasticity,
                    ep,
                    mutate_session,
                ),
                None => engine.session_generate(
                    session_id,
                    prompt,
                    max_tokens,
                    temperature,
                    top_p,
                    seed,
                    plasticity,
                    mutate_session,
                ),
            };
            match gen_res {
                Ok(res) => {
                    let mut m = BTreeMap::new();
                    m.insert("status".to_owned(), JsonValue::Str("ok".to_owned()));
                    m.insert("session_id".to_owned(), JsonValue::Str(res.session_id));
                    m.insert("text".to_owned(), JsonValue::Str(res.text));
                    m.insert(
                        "tokens".to_owned(),
                        JsonValue::Array(
                            res.generated_tokens
                                .iter()
                                .map(|&t| JsonValue::Int(i64::from(t)))
                                .collect(),
                        ),
                    );
                    m.insert(
                        "prompt_tokens".to_owned(),
                        JsonValue::Int(res.prompt_tokens as i64),
                    );
                    m.insert(
                        "generated_tokens".to_owned(),
                        JsonValue::Int(res.generated_tokens.len() as i64),
                    );
                    m.insert(
                        "prompt_nll".to_owned(),
                        JsonValue::Float(f64::from(res.prompt_nll)),
                    );
                    m.insert(
                        "prompt_ppl".to_owned(),
                        JsonValue::Float(f64::from(res.prompt_ppl)),
                    );
                    m.insert("seq_len".to_owned(), JsonValue::Int(res.seq_len as i64));
                    m.insert("elapsed_ms".to_owned(), JsonValue::Float(res.elapsed_ms));
                    m.insert("ttft_ms".to_owned(), JsonValue::Float(res.ttft_ms));
                    m.insert(
                        "decode_tok_s".to_owned(),
                        JsonValue::Float(res.decode_tok_s),
                    );
                    m.insert(
                        "tok_s".to_owned(),
                        JsonValue::Float(if res.elapsed_ms > 0.0 {
                            (res.generated_tokens.len() as f64) / (res.elapsed_ms / 1000.0)
                        } else {
                            0.0
                        }),
                    );
                    m.insert("plasticity".to_owned(), JsonValue::Bool(res.plasticity));
                    m.insert(
                        "mutated_session".to_owned(),
                        JsonValue::Bool(res.mutated_session),
                    );
                    let _ = write_json_response(
                        stream,
                        200,
                        "OK",
                        &JsonValue::Object(m).to_json_string(),
                    );
                }
                Err(e) => write_session_error(stream, 400, "Bad Request", &e.to_string()),
            }
        }
        "consolidate" => {
            let mode = json
                .get("mode")
                .and_then(JsonValue::as_str)
                .unwrap_or("zero-forget");
            match engine.trigger_session_consolidate(session_id, mode, opt_path) {
                Ok(res) => {
                    let mut m = BTreeMap::new();
                    m.insert("status".to_owned(), JsonValue::Str(res.status.clone()));
                    m.insert("session_id".to_owned(), JsonValue::Str(res.session_id));
                    m.insert("mode".to_owned(), JsonValue::Str(res.mode));
                    m.insert(
                        "stgp_bytes".to_owned(),
                        JsonValue::Int(res.stgp_bytes as i64),
                    );
                    m.insert("sha256".to_owned(), JsonValue::Str(res.sha256));
                    m.insert(
                        "consolidating".to_owned(),
                        JsonValue::Bool(res.consolidating),
                    );
                    m.insert(
                        "consolidation_runs".to_owned(),
                        JsonValue::Int(res.consolidation_runs as i64),
                    );
                    let (code, reason) = if res.status == "started" {
                        (202, "Accepted")
                    } else {
                        (200, "OK")
                    };
                    let _ = write_json_response(
                        stream,
                        code,
                        reason,
                        &JsonValue::Object(m).to_json_string(),
                    );
                }
                Err(e) => write_session_error(stream, 400, "Bad Request", &e.to_string()),
            }
        }
        "dream" => {
            let cycles = json
                .get("cycles")
                .and_then(JsonValue::as_u64)
                .map_or(2_u32, |v| (v as u32).clamp(1, 16));
            let verifiers = json
                .get("verifiers")
                .and_then(JsonValue::as_str)
                .unwrap_or("python,rustc,strata");
            match engine.trigger_session_dream(session_id, cycles, verifiers) {
                Ok(res) => {
                    let mut m = BTreeMap::new();
                    m.insert("status".to_owned(), JsonValue::Str(res.status.clone()));
                    m.insert("session_id".to_owned(), JsonValue::Str(res.session_id));
                    m.insert("cycles".to_owned(), JsonValue::Int(i64::from(res.cycles)));
                    m.insert("verifiers".to_owned(), JsonValue::Str(res.verifiers));
                    m.insert(
                        "stgp_bytes".to_owned(),
                        JsonValue::Int(res.stgp_bytes as i64),
                    );
                    m.insert("sha256".to_owned(), JsonValue::Str(res.sha256));
                    m.insert("dreaming".to_owned(), JsonValue::Bool(res.dreaming));
                    m.insert(
                        "dream_runs".to_owned(),
                        JsonValue::Int(res.dream_runs as i64),
                    );
                    m.insert(
                        "last_dream_summary".to_owned(),
                        JsonValue::Str(res.last_dream_summary),
                    );
                    let (code, reason) = if res.status == "started" {
                        (202, "Accepted")
                    } else {
                        (200, "OK")
                    };
                    let _ = write_json_response(
                        stream,
                        code,
                        reason,
                        &JsonValue::Object(m).to_json_string(),
                    );
                }
                Err(e) => write_session_error(stream, 400, "Bad Request", &e.to_string()),
            }
        }
        "toggle_plasticity" => {
            let explicit = json
                .get("enabled")
                .or_else(|| json.get("plasticity"))
                .and_then(JsonValue::as_bool);
            match engine.toggle_session_plasticity(session_id, explicit) {
                Ok(enabled) => {
                    let mut m = BTreeMap::new();
                    m.insert("status".to_owned(), JsonValue::Str("ok".to_owned()));
                    m.insert(
                        "session_id".to_owned(),
                        JsonValue::Str(session_id.to_owned()),
                    );
                    m.insert("plasticity_enabled".to_owned(), JsonValue::Bool(enabled));
                    let _ = write_json_response(
                        stream,
                        200,
                        "OK",
                        &JsonValue::Object(m).to_json_string(),
                    );
                }
                Err(e) => write_session_error(stream, 400, "Bad Request", &e.to_string()),
            }
        }
        _ => {
            let _ = write_json_response(
                stream,
                404,
                "Not Found",
                r#"{"error":"unknown session action"}"#,
            );
        }
    }
}

fn write_plastic_summary(
    stream: &mut TcpStream,
    info: &crate::architectures::genesis::PlasticStateSummary,
) {
    let mut m = BTreeMap::new();
    m.insert("status".to_owned(), JsonValue::Str(info.status.clone()));
    m.insert(
        "session_id".to_owned(),
        JsonValue::Str(info.session_id.clone()),
    );
    m.insert(
        "state_bytes".to_owned(),
        JsonValue::Int(info.state_bytes as i64),
    );
    m.insert("seq_len".to_owned(), JsonValue::Int(info.seq_len as i64));
    m.insert("n_layers".to_owned(), JsonValue::Int(info.n_layers as i64));
    m.insert("sha256".to_owned(), JsonValue::Str(info.sha256.clone()));
    let _ = write_json_response(stream, 200, "OK", &JsonValue::Object(m).to_json_string());
}

fn write_session_error(stream: &mut TcpStream, code: u16, reason: &str, msg: &str) {
    let mut err = BTreeMap::new();
    err.insert("error".to_owned(), JsonValue::Str(msg.to_owned()));
    let _ = write_json_response(
        stream,
        code,
        reason,
        &JsonValue::Object(err).to_json_string(),
    );
}

fn write_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    let hdr = "HTTP/1.1 200 OK\r\n\
               Content-Type: text/event-stream\r\n\
               Cache-Control: no-cache\r\n\
               Connection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn handle_diffedit(stream: &mut TcpStream, engine: &StrataServeEngine, body: &str) {
    let json = match parse_json(body) {
        Ok(v) => v,
        Err(e) => {
            let mut err = BTreeMap::new();
            err.insert("error".to_owned(), JsonValue::Str(e.to_string()));
            let _ = write_json_response(
                stream,
                400,
                "Bad Request",
                &JsonValue::Object(err).to_json_string(),
            );
            return;
        }
    };
    let steps = json
        .get("steps")
        .and_then(JsonValue::as_u64)
        .map_or(6, |v| (v as usize).clamp(2, 16));
    let max_hole_tokens = json
        .get("max_hole_tokens")
        .and_then(JsonValue::as_u64)
        .map_or(32, |v| (v as usize).clamp(1, 128));
    let temperature = json
        .get("temperature")
        .and_then(JsonValue::as_f64)
        .unwrap_or(0.0) as f32;
    let session_id = json
        .get("session_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("copilot")
        .to_owned();

    let parsed = if let Some(tmpl) = json.get("template").and_then(JsonValue::as_str) {
        crate::diffedit::parse_diffedit_template(tmpl, max_hole_tokens)
    } else if let Some(arr) = json.get("anchors").and_then(JsonValue::as_array) {
        let anchors: Vec<String> = arr
            .iter()
            .filter_map(JsonValue::as_str)
            .map(ToOwned::to_owned)
            .collect();
        let holes = (0..anchors.len().saturating_sub(1))
            .map(|i| crate::diffedit::DiffEditHole {
                index: i,
                max_tokens: max_hole_tokens,
            })
            .collect();
        Ok((anchors, holes))
    } else {
        Err(strata_runtime::RuntimeError::InvalidArgument(
            "expected `template` (with `<|diff_mask|>`) or `anchors` array".to_owned(),
        ))
    };

    let (anchors, holes) = match parsed {
        Ok(pair) => pair,
        Err(e) => {
            let mut err = BTreeMap::new();
            err.insert("error".to_owned(), JsonValue::Str(e.to_string()));
            let _ = write_json_response(
                stream,
                400,
                "Bad Request",
                &JsonValue::Object(err).to_json_string(),
            );
            return;
        }
    };

    let req = crate::diffedit::DiffEditRequest {
        anchors,
        holes,
        steps,
        session_id,
        temperature,
    };
    match crate::diffedit::run_diffedit(engine, &req) {
        Ok(resp) => {
            let mut root = BTreeMap::new();
            root.insert(
                "assembled_code".to_owned(),
                JsonValue::Str(resp.assembled_code),
            );
            root.insert(
                "hole_fills".to_owned(),
                JsonValue::Array(resp.hole_fills.into_iter().map(JsonValue::Str).collect()),
            );
            root.insert(
                "steps_executed".to_owned(),
                JsonValue::Int(resp.steps_executed as i64),
            );
            root.insert(
                "unmask_schedule".to_owned(),
                JsonValue::Array(
                    resp.unmask_schedule
                        .into_iter()
                        .map(|n| JsonValue::Int(n as i64))
                        .collect(),
                ),
            );
            root.insert(
                "total_tokens_filled".to_owned(),
                JsonValue::Int(resp.total_tokens_filled as i64),
            );
            root.insert("elapsed_ms".to_owned(), JsonValue::Float(resp.elapsed_ms));
            root.insert(
                "effective_tok_s".to_owned(),
                JsonValue::Float(resp.effective_tok_s),
            );
            let _ =
                write_json_response(stream, 200, "OK", &JsonValue::Object(root).to_json_string());
        }
        Err(e) => {
            let mut err = BTreeMap::new();
            err.insert("error".to_owned(), JsonValue::Str(e.to_string()));
            let _ = write_json_response(
                stream,
                503,
                "Service Unavailable",
                &JsonValue::Object(err).to_json_string(),
            );
        }
    }
}

fn write_json_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    body: &str,
) -> std::io::Result<()> {
    write_text_response(
        stream,
        status,
        reason,
        "application/json; charset=utf-8",
        body,
    )
}

fn write_text_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}
