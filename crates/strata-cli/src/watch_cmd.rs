//! Milestone 95 — Pure-Rust Workspace File Watcher (`strata watch`).
//!
//! Continuously (or once with `--once`) streams edited source files from a workspace directory
//! into a live `strata-serve` Living Session (`POST /v1/sessions/{id}/step`) and optionally
//! checkpoints its `STGP0002` plastic state (`POST /v1/sessions/{id}/save_plastic_state`).
//!
//! Zero `unsafe`, zero external crates, zero `unwrap()`/`expect()`/`panic!()`.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use strata_runtime::json_mini::{JsonValue, parse_json};

const DEFAULT_SERVER: &str = "http://127.0.0.1:8080";
const DEFAULT_INTERVAL_MS: u64 = 1000;
const DEFAULT_MAX_FILE_BYTES: usize = 131_072;
const CHUNK_CHARS: usize = 3_000;

const SOURCE_EXTENSIONS: &[&str] = &[
    "rs", "py", "str", "ts", "tsx", "js", "jsx", "sql", "cpp", "cc", "cxx", "c", "h", "hpp", "sh",
    "md", "toml", "json", "yaml", "yml",
];

const IGNORED_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    "checkpoints",
    "dist",
    ".strata-cache",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".venv",
    ".venv-torch",
    "venv",
];

struct WatchConfig {
    dir: PathBuf,
    session_id: String,
    server: String,
    ingest_now: bool,
    once: bool,
    interval_ms: u64,
    stgp_path: Option<PathBuf>,
    max_file_bytes: usize,
    json_out: bool,
}

pub fn cmd_watch(args: &[String]) -> ExitCode {
    let cfg = match parse_watch_args(args) {
        Ok(c) => c,
        Err(msg) => {
            if msg == "HELP" {
                print_watch_usage();
                return ExitCode::SUCCESS;
            }
            eprintln!("error: {msg}");
            print_watch_usage();
            return ExitCode::from(2);
        }
    };

    if !cfg.dir.is_dir() {
        eprintln!(
            "error: watch directory `{}` does not exist or is not a directory",
            cfg.dir.display()
        );
        return ExitCode::from(1);
    }

    let gitignore_patterns = load_gitignore_patterns(&cfg.dir);
    let mut seen_mtimes: BTreeMap<PathBuf, u128> = BTreeMap::new();

    // Baseline scan: if neither `--ingest-now` nor `--once` is passed, record current mtimes
    // and wait for subsequent edits; otherwise ingest the current workspace immediately.
    if !cfg.ingest_now && !cfg.once {
        let initial = scan_workspace_files(&cfg.dir, &gitignore_patterns, cfg.max_file_bytes);
        for (p, mt) in initial {
            seen_mtimes.insert(p, mt);
        }
        println!(
            "[strata watch] tracking {} source file(s) under `{}` -> session `{}` ({})",
            seen_mtimes.len(),
            cfg.dir.display(),
            cfg.session_id,
            cfg.server
        );
    }

    let mut total_files_ingested: usize = 0;
    let mut total_tokens_ingested: u64 = 0;
    let mut last_seq_len: u64 = 0;
    let mut last_sha256 = String::new();

    loop {
        let current = scan_workspace_files(&cfg.dir, &gitignore_patterns, cfg.max_file_bytes);
        let mut changed: Vec<(PathBuf, u128)> = Vec::new();
        for (p, mt) in &current {
            match seen_mtimes.get(p) {
                Some(&prev) if prev == *mt => {}
                _ => changed.push((p.clone(), *mt)),
            }
        }

        let mut cycle_ingested = 0usize;
        for (file_path, mtime) in changed {
            let Ok(content) = fs::read_to_string(&file_path) else {
                continue;
            };
            if content.trim().is_empty() {
                seen_mtimes.insert(file_path, mtime);
                continue;
            }
            let rel = file_path
                .strip_prefix(&cfg.dir)
                .unwrap_or(&file_path)
                .to_string_lossy()
                .replace('\\', "/");

            let chunks = chunk_file_for_ingestion(&rel, &content);
            let mut file_ok = true;
            for chunk in chunks {
                match post_session_step(&cfg.server, &cfg.session_id, &chunk) {
                    Ok((toks, seq_len, sha)) => {
                        total_tokens_ingested = total_tokens_ingested.saturating_add(toks);
                        last_seq_len = seq_len;
                        last_sha256 = sha;
                    }
                    Err(e) => {
                        eprintln!("[strata watch] step failed for `{rel}`: {e}");
                        file_ok = false;
                        break;
                    }
                }
            }
            if file_ok {
                seen_mtimes.insert(file_path, mtime);
                cycle_ingested += 1;
                total_files_ingested += 1;
            } else if cfg.once {
                return ExitCode::from(1);
            }
        }

        if cycle_ingested > 0
            && let Some(stgp) = &cfg.stgp_path
        {
            match post_save_plastic_state(&cfg.server, &cfg.session_id, stgp) {
                Ok((bytes, sha)) => {
                    last_sha256 = sha;
                    if !cfg.json_out {
                        println!(
                            "[strata watch] saved STGP state `{}` ({bytes} B, sha256={})",
                            stgp.display(),
                            &last_sha256[..12.min(last_sha256.len())]
                        );
                    }
                }
                Err(e) => {
                    eprintln!("[strata watch] save_plastic_state failed: {e}");
                    if cfg.once {
                        return ExitCode::from(1);
                    }
                }
            }
        }

        if cfg.once {
            if cfg.json_out {
                let mut m = BTreeMap::new();
                m.insert("status".to_owned(), JsonValue::Str("ok".to_owned()));
                m.insert("session_id".to_owned(), JsonValue::Str(cfg.session_id));
                m.insert(
                    "files_ingested".to_owned(),
                    JsonValue::Int(total_files_ingested as i64),
                );
                m.insert(
                    "tokens_ingested".to_owned(),
                    JsonValue::Int(total_tokens_ingested as i64),
                );
                m.insert("seq_len".to_owned(), JsonValue::Int(last_seq_len as i64));
                m.insert("sha256".to_owned(), JsonValue::Str(last_sha256));
                println!("{}", JsonValue::Object(m).to_json_string());
            } else {
                println!(
                    "[strata watch] ingested {} file(s), {} token(s) into session `{}` (seq_len={}, sha256={})",
                    total_files_ingested,
                    total_tokens_ingested,
                    cfg.session_id,
                    last_seq_len,
                    &last_sha256[..12.min(last_sha256.len())]
                );
            }
            return ExitCode::SUCCESS;
        }

        thread::sleep(Duration::from_millis(cfg.interval_ms));
    }
}

fn parse_watch_args(args: &[String]) -> Result<WatchConfig, String> {
    let mut dir: Option<PathBuf> = None;
    let mut session_id = "workspace".to_owned();
    let mut server = DEFAULT_SERVER.to_owned();
    let mut ingest_now = false;
    let mut once = false;
    let mut interval_ms = DEFAULT_INTERVAL_MS;
    let mut stgp_path: Option<PathBuf> = None;
    let mut max_file_bytes = DEFAULT_MAX_FILE_BYTES;
    let mut json_out = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => return Err("HELP".to_owned()),
            "--session" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "`--session` requires a session ID".to_owned())?;
                session_id = val.clone();
                i += 2;
            }
            "--server" => {
                let val = args.get(i + 1).ok_or_else(|| {
                    "`--server` requires a URL (e.g. http://127.0.0.1:8080)".to_owned()
                })?;
                server = val.clone();
                i += 2;
            }
            "--ingest-now" => {
                ingest_now = true;
                i += 1;
            }
            "--once" => {
                once = true;
                i += 1;
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            "--interval-ms" => {
                let raw = args
                    .get(i + 1)
                    .ok_or_else(|| "`--interval-ms` requires an integer".to_owned())?;
                interval_ms = raw
                    .parse::<u64>()
                    .map_err(|_| format!("invalid `--interval-ms` integer `{raw}`"))?
                    .clamp(100, 60_000);
                i += 2;
            }
            "--stgp-path" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "`--stgp-path` requires a `.stgp` output path".to_owned())?;
                stgp_path = Some(PathBuf::from(val));
                i += 2;
            }
            "--max-file-bytes" => {
                let raw = args
                    .get(i + 1)
                    .ok_or_else(|| "`--max-file-bytes` requires an integer".to_owned())?;
                max_file_bytes = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid `--max-file-bytes` integer `{raw}`"))?
                    .clamp(1024, 4 * 1024 * 1024);
                i += 2;
            }
            arg if arg.starts_with('-') => {
                return Err(format!("unknown option `{arg}` for `strata watch`"));
            }
            positional => {
                if dir.is_some() {
                    return Err(format!("unexpected extra argument `{positional}`"));
                }
                dir = Some(PathBuf::from(positional));
                i += 1;
            }
        }
    }

    let dir = dir.ok_or_else(|| "`strata watch` requires a `<dir>` path".to_owned())?;
    Ok(WatchConfig {
        dir,
        session_id,
        server,
        ingest_now,
        once,
        interval_ms,
        stgp_path,
        max_file_bytes,
        json_out,
    })
}

fn print_watch_usage() {
    println!(
        "USAGE:\n    \
         strata watch <dir> --session <id> [--server http://127.0.0.1:8080] \
         [--ingest-now] [--once] [--interval-ms 1000] [--stgp-path <brain.stgp>] \
         [--max-file-bytes 131072] [--json]"
    );
}

fn load_gitignore_patterns(root: &Path) -> Vec<String> {
    let Ok(text) = fs::read_to_string(root.join(".gitignore")) else {
        return Vec::new();
    };
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with('!'))
        .map(|l| l.trim_start_matches('/').trim_end_matches('/').to_owned())
        .filter(|l| !l.is_empty())
        .collect()
}

fn is_ignored_path(rel: &str, patterns: &[String]) -> bool {
    for seg in rel.split('/') {
        if IGNORED_DIRS.contains(&seg) {
            return true;
        }
        if seg.starts_with(".venv") {
            return true;
        }
    }
    for pat in patterns {
        if let Some(ext) = pat.strip_prefix("*.") {
            if rel.ends_with(&format!(".{ext}")) {
                return true;
            }
        } else if rel == pat
            || rel.starts_with(&format!("{pat}/"))
            || rel.split('/').any(|s| s == pat)
        {
            return true;
        }
    }
    false
}

fn has_source_extension(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    SOURCE_EXTENSIONS
        .iter()
        .any(|s| s.eq_ignore_ascii_case(ext))
}

fn scan_workspace_files(
    root: &Path,
    gitignore: &[String],
    max_file_bytes: usize,
) -> Vec<(PathBuf, u128)> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        let mut children: Vec<PathBuf> =
            entries.filter_map(|e| e.ok().map(|de| de.path())).collect();
        children.sort();
        for p in children {
            let rel = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            if is_ignored_path(&rel, gitignore) {
                continue;
            }
            let Ok(meta) = fs::metadata(&p) else {
                continue;
            };
            if meta.is_dir() {
                stack.push(p);
            } else if meta.is_file()
                && meta.len() as usize <= max_file_bytes
                && has_source_extension(&p)
            {
                let mtime = meta
                    .modified()
                    .unwrap_or(SystemTime::UNIX_EPOCH)
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos());
                out.push((p, mtime));
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn chunk_file_for_ingestion(rel_path: &str, content: &str) -> Vec<String> {
    let header = format!("<|file_sep|>{rel_path}\n");
    if content.len() <= CHUNK_CHARS {
        return vec![format!("{header}{content}\n")];
    }
    let mut chunks = Vec::new();
    let mut cur = header;
    for line in content.lines() {
        if cur.len() + line.len() + 1 > CHUNK_CHARS && !cur.is_empty() {
            chunks.push(cur);
            cur = String::new();
        }
        cur.push_str(line);
        cur.push('\n');
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

fn parse_http_host_port(server: &str) -> Result<String, String> {
    let stripped = server
        .strip_prefix("http://")
        .or_else(|| server.strip_prefix("https://"))
        .unwrap_or(server);
    let host_port = stripped.split('/').next().unwrap_or("").trim();
    if host_port.is_empty() {
        return Err(format!("invalid server URL `{server}`"));
    }
    if host_port.contains(':') {
        Ok(host_port.to_owned())
    } else {
        Ok(format!("{host_port}:80"))
    }
}

fn http_post_json(server: &str, path: &str, body_json: &str) -> Result<JsonValue, String> {
    let addr = parse_http_host_port(server)?;
    let mut stream =
        TcpStream::connect(&addr).map_err(|e| format!("failed to connect to `{addr}`: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

    let req = format!(
        "POST {path} HTTP/1.1\r\n\
         Host: {addr}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {body_json}",
        body_json.len()
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("failed to write HTTP request: {e}"))?;
    let _ = stream.flush();

    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("failed to read HTTP response: {e}"))?;
    let text = String::from_utf8_lossy(&raw);
    let Some((headers, body)) = text.split_once("\r\n\r\n") else {
        return Err("malformed HTTP response (missing header separator)".to_owned());
    };
    let status_line = headers.lines().next().unwrap_or("");
    let status_ok = status_line.contains(" 200 ") || status_line.contains(" 202 ");
    if !status_ok {
        return Err(format!("server returned `{status_line}`: {body}"));
    }
    parse_json(body).map_err(|e| format!("failed to parse JSON response: {e}"))
}

fn post_session_step(
    server: &str,
    session_id: &str,
    text: &str,
) -> Result<(u64, u64, String), String> {
    let mut payload = BTreeMap::new();
    payload.insert("prompt".to_owned(), JsonValue::Str(text.to_owned()));
    payload.insert("plasticity".to_owned(), JsonValue::Bool(true));
    payload.insert("episodic_cache".to_owned(), JsonValue::Bool(true));
    payload.insert("compute_nll".to_owned(), JsonValue::Bool(false));
    let body = JsonValue::Object(payload).to_json_string();
    let resp = http_post_json(server, &format!("/v1/sessions/{session_id}/step"), &body)?;
    let toks = resp
        .get("tokens_processed")
        .and_then(JsonValue::as_u64)
        .unwrap_or(0);
    let seq_len = resp.get("seq_len").and_then(JsonValue::as_u64).unwrap_or(0);
    let sha = resp
        .get("sha256")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_owned();
    Ok((toks, seq_len, sha))
}

fn post_save_plastic_state(
    server: &str,
    session_id: &str,
    stgp_path: &Path,
) -> Result<(u64, String), String> {
    let mut payload = BTreeMap::new();
    payload.insert(
        "path".to_owned(),
        JsonValue::Str(stgp_path.to_string_lossy().into_owned()),
    );
    let body = JsonValue::Object(payload).to_json_string();
    let resp = http_post_json(
        server,
        &format!("/v1/sessions/{session_id}/save_plastic_state"),
        &body,
    )?;
    let bytes = resp
        .get("state_bytes")
        .and_then(JsonValue::as_u64)
        .unwrap_or(0);
    let sha = resp
        .get("sha256")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_owned();
    Ok((bytes, sha))
}
