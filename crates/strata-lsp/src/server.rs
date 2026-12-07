use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::PathBuf;

use crate::analysis::{DocumentAnalysis, analyze_document};
use crate::json::JsonValue;
use crate::protocol::{Position, read_message, uri_to_path, write_message};

/// Stateful Language Server Protocol (LSP 3.17) engine for Strata (`.str`).
#[derive(Debug, Default)]
pub struct LspServer {
    workspace_roots: Vec<PathBuf>,
    documents: HashMap<String, DocumentAnalysis>,
    shutdown_requested: bool,
    should_exit: bool,
}

impl LspServer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn should_exit(&self) -> bool {
        self.should_exit
    }

    /// Process a single incoming JSON-RPC request or notification and return zero or more
    /// outgoing JSON-RPC messages (responses and/or `publishDiagnostics` notifications).
    pub fn handle_message(&mut self, msg: &JsonValue) -> Vec<JsonValue> {
        let Some(method) = msg.get("method").and_then(JsonValue::as_str) else {
            return Vec::new();
        };
        let id = msg.get("id").cloned();
        let params = msg.get("params");

        match method {
            "initialize" => {
                if let Some(p) = params {
                    self.extract_workspace_roots(p);
                }
                let result = JsonValue::obj(vec![
                    (
                        "capabilities",
                        JsonValue::obj(vec![
                            ("textDocumentSync", JsonValue::Int(1)), // Full sync
                            ("hoverProvider", JsonValue::Bool(true)),
                            ("definitionProvider", JsonValue::Bool(true)),
                        ]),
                    ),
                    (
                        "serverInfo",
                        JsonValue::obj(vec![
                            ("name", JsonValue::Str("strata-lsp".to_owned())),
                            (
                                "version",
                                JsonValue::Str(env!("CARGO_PKG_VERSION").to_owned()),
                            ),
                        ]),
                    ),
                ]);
                match id {
                    Some(req_id) => vec![json_response(req_id, result)],
                    None => Vec::new(),
                }
            }
            "initialized" => Vec::new(),
            "shutdown" => {
                self.shutdown_requested = true;
                match id {
                    Some(req_id) => vec![json_response(req_id, JsonValue::Null)],
                    None => Vec::new(),
                }
            }
            "exit" => {
                self.should_exit = true;
                Vec::new()
            }
            "textDocument/didOpen" => {
                let Some(td) = params.and_then(|p| p.get("textDocument")) else {
                    return Vec::new();
                };
                let Some(uri) = td.get("uri").and_then(JsonValue::as_str) else {
                    return Vec::new();
                };
                let Some(text) = td.get("text").and_then(JsonValue::as_str) else {
                    return Vec::new();
                };
                let analysis = analyze_document(uri, text, &self.workspace_roots);
                let notif = publish_diagnostics(uri, analysis.diagnostics.clone());
                self.documents.insert(uri.to_owned(), analysis);
                vec![notif]
            }
            "textDocument/didChange" => {
                let Some(uri) = params
                    .and_then(|p| p.get("textDocument"))
                    .and_then(|t| t.get("uri"))
                    .and_then(JsonValue::as_str)
                else {
                    return Vec::new();
                };
                let Some(text) = params
                    .and_then(|p| p.get("contentChanges"))
                    .and_then(JsonValue::as_array)
                    .and_then(|arr| arr.last())
                    .and_then(|c| c.get("text"))
                    .and_then(JsonValue::as_str)
                else {
                    return Vec::new();
                };
                let analysis = analyze_document(uri, text, &self.workspace_roots);
                let notif = publish_diagnostics(uri, analysis.diagnostics.clone());
                self.documents.insert(uri.to_owned(), analysis);
                vec![notif]
            }
            "textDocument/didClose" => {
                if let Some(uri) = params
                    .and_then(|p| p.get("textDocument"))
                    .and_then(|t| t.get("uri"))
                    .and_then(JsonValue::as_str)
                {
                    self.documents.remove(uri);
                    return vec![publish_diagnostics(uri, Vec::new())];
                }
                Vec::new()
            }
            "textDocument/hover" => {
                let Some(req_id) = id else {
                    return Vec::new();
                };
                let result = self.handle_hover(params).unwrap_or(JsonValue::Null);
                vec![json_response(req_id, result)]
            }
            "textDocument/definition" => {
                let Some(req_id) = id else {
                    return Vec::new();
                };
                let result = self.handle_definition(params).unwrap_or(JsonValue::Null);
                vec![json_response(req_id, result)]
            }
            _ => match id {
                Some(req_id) => vec![json_error(
                    req_id,
                    -32601,
                    format!("method `{method}` not supported"),
                )],
                None => Vec::new(),
            },
        }
    }

    /// Run the blocking JSON-RPC framing loop over any `BufRead`/`Write` transport.
    pub fn run_transport<R: BufRead, W: Write>(
        &mut self,
        reader: &mut R,
        writer: &mut W,
    ) -> Result<(), String> {
        while let Some(msg) = read_message(reader)? {
            let responses = self.handle_message(&msg);
            for out in &responses {
                write_message(writer, out)?;
            }
            if self.should_exit {
                break;
            }
        }
        Ok(())
    }

    fn extract_workspace_roots(&mut self, params: &JsonValue) {
        if let Some(root_uri) = params.get("rootUri").and_then(JsonValue::as_str)
            && let Some(p) = uri_to_path(root_uri)
        {
            self.workspace_roots.push(p);
        }
        if let Some(folders) = params.get("workspaceFolders").and_then(JsonValue::as_array) {
            for folder in folders {
                if let Some(uri) = folder.get("uri").and_then(JsonValue::as_str)
                    && let Some(p) = uri_to_path(uri)
                {
                    self.workspace_roots.push(p);
                }
            }
        }
    }

    fn handle_hover(&self, params: Option<&JsonValue>) -> Option<JsonValue> {
        let (uri, pos) = extract_doc_pos(params?)?;
        let doc = self.documents.get(uri)?;
        let (markdown, range) = doc.hover_at(pos)?;
        Some(JsonValue::obj(vec![
            (
                "contents",
                JsonValue::obj(vec![
                    ("kind", JsonValue::Str("markdown".to_owned())),
                    ("value", JsonValue::Str(markdown)),
                ]),
            ),
            ("range", range.to_json()),
        ]))
    }

    fn handle_definition(&self, params: Option<&JsonValue>) -> Option<JsonValue> {
        let (uri, pos) = extract_doc_pos(params?)?;
        let doc = self.documents.get(uri)?;
        let loc = doc.definition_at(pos)?;
        Some(JsonValue::obj(vec![
            ("uri", JsonValue::Str(loc.uri)),
            ("range", loc.range.to_json()),
        ]))
    }
}

fn extract_doc_pos(params: &JsonValue) -> Option<(&str, Position)> {
    let uri = params.get("textDocument")?.get("uri")?.as_str()?;
    let pos_obj = params.get("position")?;
    let line = pos_obj.get("line")?.as_i64()?;
    let character = pos_obj.get("character")?.as_i64()?;
    let line = u32::try_from(line).ok()?;
    let character = u32::try_from(character).ok()?;
    Some((uri, Position { line, character }))
}

fn json_response(id: JsonValue, result: JsonValue) -> JsonValue {
    JsonValue::obj(vec![
        ("jsonrpc", JsonValue::Str("2.0".to_owned())),
        ("id", id),
        ("result", result),
    ])
}

fn json_error(id: JsonValue, code: i64, message: String) -> JsonValue {
    JsonValue::obj(vec![
        ("jsonrpc", JsonValue::Str("2.0".to_owned())),
        ("id", id),
        (
            "error",
            JsonValue::obj(vec![
                ("code", JsonValue::Int(code)),
                ("message", JsonValue::Str(message)),
            ]),
        ),
    ])
}

fn publish_diagnostics(uri: &str, diagnostics: Vec<JsonValue>) -> JsonValue {
    JsonValue::obj(vec![
        ("jsonrpc", JsonValue::Str("2.0".to_owned())),
        (
            "method",
            JsonValue::Str("textDocument/publishDiagnostics".to_owned()),
        ),
        (
            "params",
            JsonValue::obj(vec![
                ("uri", JsonValue::Str(uri.to_owned())),
                ("diagnostics", JsonValue::Array(diagnostics)),
            ]),
        ),
    ])
}
