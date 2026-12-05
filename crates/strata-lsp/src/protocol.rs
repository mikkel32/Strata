use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use strata_syntax::Span;

use crate::json::{JsonValue, parse_json};

/// 0-based LSP line/character position (UTF-16 code units per LSP 3.17).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Position {
    pub line: u32,
    pub character: u32,
}

/// Half-open LSP source range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Range {
    pub start: Position,
    pub end: Position,
}

impl Position {
    #[must_use]
    pub fn to_json(self) -> JsonValue {
        JsonValue::obj(vec![
            ("line", JsonValue::Int(i64::from(self.line))),
            ("character", JsonValue::Int(i64::from(self.character))),
        ])
    }
}

impl Range {
    #[must_use]
    pub fn to_json(self) -> JsonValue {
        JsonValue::obj(vec![
            ("start", self.start.to_json()),
            ("end", self.end.to_json()),
        ])
    }
}

/// Fast byte-offset <-> LSP UTF-16 `(line, character)` index for a single document.
#[derive(Debug, Clone)]
pub struct LineIndex {
    line_starts: Vec<usize>,
    text_len: usize,
}

impl LineIndex {
    #[must_use]
    pub fn new(text: &str) -> Self {
        let mut line_starts = vec![0];
        for (idx, b) in text.bytes().enumerate() {
            if b == b'\n' {
                line_starts.push(idx + 1);
            }
        }
        Self {
            line_starts,
            text_len: text.len(),
        }
    }

    #[must_use]
    pub fn offset_to_position(&self, text: &str, offset: usize) -> Position {
        let clamped = offset.min(self.text_len);
        let line_idx = match self.line_starts.binary_search(&clamped) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let line_start = self.line_starts[line_idx];
        let slice = text.get(line_start..clamped).unwrap_or("");
        let utf16_col: usize = slice.chars().map(char::len_utf16).sum();
        Position {
            line: line_idx as u32,
            character: utf16_col as u32,
        }
    }

    #[must_use]
    pub fn span_to_range(&self, text: &str, span: Span) -> Range {
        Range {
            start: self.offset_to_position(text, span.start),
            end: self.offset_to_position(text, span.end),
        }
    }

    #[must_use]
    pub fn position_to_offset(&self, text: &str, pos: Position) -> usize {
        let line_idx = (pos.line as usize).min(self.line_starts.len().saturating_sub(1));
        let line_start = self.line_starts[line_idx];
        let line_end = self
            .line_starts
            .get(line_idx + 1)
            .copied()
            .unwrap_or(self.text_len);
        let line_str = text.get(line_start..line_end).unwrap_or("");
        let mut utf16_acc: u32 = 0;
        for (byte_rel, ch) in line_str.char_indices() {
            if utf16_acc >= pos.character {
                return line_start + byte_rel;
            }
            utf16_acc = utf16_acc.saturating_add(ch.len_utf16() as u32);
        }
        line_end
    }
}

/// Read one `Content-Length`-framed JSON-RPC message from `reader`.
/// Returns `Ok(None)` on clean EOF.
pub fn read_message<R: BufRead>(reader: &mut R) -> Result<Option<JsonValue>, String> {
    let mut content_length: Option<usize> = None;
    let mut header_line = String::new();
    let mut saw_any_header = false;

    loop {
        header_line.clear();
        let n = reader
            .read_line(&mut header_line)
            .map_err(|e| format!("failed reading LSP header: {e}"))?;
        if n == 0 {
            if !saw_any_header {
                return Ok(None);
            }
            return Err("unexpected EOF while reading LSP headers".to_owned());
        }
        saw_any_header = true;
        let trimmed = header_line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, val)) = trimmed.split_once(':')
            && name.eq_ignore_ascii_case("Content-Length")
        {
            let len = val
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid Content-Length `{val}`"))?;
            content_length = Some(len);
        }
    }

    let Some(len) = content_length else {
        return Err("missing Content-Length header in LSP message".to_owned());
    };
    let mut body = vec![0_u8; len];
    reader
        .read_exact(&mut body)
        .map_err(|e| format!("failed reading LSP body: {e}"))?;
    let body_str =
        String::from_utf8(body).map_err(|_| "LSP message body is not valid UTF-8".to_owned())?;
    parse_json(&body_str).map(Some)
}

/// Write one `Content-Length`-framed JSON-RPC message to `writer`.
pub fn write_message<W: Write>(writer: &mut W, msg: &JsonValue) -> Result<(), String> {
    let payload = msg.to_json_string();
    write!(
        writer,
        "Content-Length: {}\r\n\r\n{}",
        payload.len(),
        payload
    )
    .map_err(|e| format!("failed writing LSP message: {e}"))?;
    writer
        .flush()
        .map_err(|e| format!("failed flushing LSP output: {e}"))
}

/// Convert a `file://` URI into a local filesystem `PathBuf`.
#[must_use]
pub fn uri_to_path(uri: &str) -> Option<PathBuf> {
    let stripped = uri.strip_prefix("file://")?;
    let normalized = if stripped.starts_with('/') && stripped.as_bytes().get(2) == Some(&b':') {
        // Windows `file:///C:/...` -> `C:/...`
        &stripped[1..]
    } else {
        stripped
    };
    Some(PathBuf::from(normalized.replace("%20", " ")))
}

/// Convert a filesystem `Path` into a `file://` URI.
#[must_use]
pub fn path_to_uri(path: &Path) -> String {
    let s = path.to_string_lossy().replace('\\', "/");
    if s.starts_with('/') {
        format!("file://{s}")
    } else {
        format!("file:///{s}")
    }
}
