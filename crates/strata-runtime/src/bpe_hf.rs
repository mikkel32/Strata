//! HuggingFace `tokenizer.json` (GPT-2/Qwen2/Llama-3 ByteLevel BPE) & GGUF embedded tokenizer
//! parsing, pre-tokenization, and fast binary `.stpk` serialization (`STTK0001`).
//!
//! Zero external crates, zero `unwrap()`/`expect()`/`panic!()`.

use std::collections::{HashMap, HashSet};

use crate::RuntimeError;
use crate::gguf::{GgufFile, GgufValue};
use crate::json_mini::{JsonValue, parse_json};

pub(crate) const STTK_MAGIC: &[u8; 8] = b"STTK0001";

/// Tokenizer encoding mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerMode {
    /// Strata native byte-level BPE (`0..=255` = raw bytes, `256+` = learned merges).
    RawByte,
    /// HuggingFace / GPT-2 / Qwen2 / Llama-3 ByteLevel BPE (`bytes_to_unicode` + regex pre-tokenizer).
    HfByteLevel,
    /// SentencePiece BPE (`▁` space marker + `<0xXX>` byte fallback, used by Llama-2 / Gemma GGUF).
    SentencePiece,
}

/// Added/special token descriptor (matched atomically before pre-tokenization).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddedToken {
    pub content: String,
    pub id: u32,
    pub special: bool,
}

/// Exact GPT-2 `bytes_to_unicode()` lookup table (256 raw bytes -> Unicode scalar values).
#[must_use]
pub(crate) fn gpt2_bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut mapped = [false; 256];
    for b in 0u16..=255 {
        let keep = matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
        if keep {
            table[b as usize] = char::from(b as u8);
            mapped[b as usize] = true;
        }
    }
    let mut next_cp: u32 = 256;
    for b in 0usize..256 {
        if !mapped[b] {
            table[b] = char::from_u32(next_cp).unwrap_or('?');
            next_cp += 1;
        }
    }
    table
}

/// Build inverse GPT-2 `unicode_to_bytes` map.
#[must_use]
pub(crate) fn gpt2_unicode_to_bytes() -> HashMap<char, u8> {
    let fwd = gpt2_bytes_to_unicode();
    let mut inv = HashMap::with_capacity(256);
    for (b, &ch) in fwd.iter().enumerate() {
        inv.insert(ch, b as u8);
    }
    inv
}

/// Decode a GPT-2 ByteLevel vocab piece (e.g. `"Ġhello"`, `"Ċ"`) into its exact raw UTF-8 bytes.
#[must_use]
pub(crate) fn decode_gpt2_piece(piece: &str, u2b: &HashMap<char, u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(piece.len());
    for ch in piece.chars() {
        if let Some(&b) = u2b.get(&ch) {
            out.push(b);
        } else {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    out
}

/// Decode a SentencePiece vocab piece (replacing `▁` with `' '` and `<0xXX>` with raw byte).
#[must_use]
pub(crate) fn decode_spm_piece(piece: &str) -> Vec<u8> {
    if piece.len() == 6
        && piece.starts_with("<0x")
        && piece.ends_with('>')
        && let Ok(b) = u8::from_str_radix(&piece[3..5], 16)
    {
        return vec![b];
    }
    piece.replace('\u{2581}', " ").into_bytes()
}

/// Hand-coded exact equivalent of the Qwen2 / GPT-4 / Llama-3 pre-tokenizer regex:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,max_digits}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
///
/// For Qwen2/Qwen2.5 `max_digits == 1` (`\p{N}`); for Llama-3/cl100k `max_digits == 3` (`\p{N}{1,3}`).
pub(crate) fn pretokenize_byte_level(text: &str, max_digits: u8) -> Vec<&str> {
    let max_d = usize::from(max_digits.max(1));
    let mut chars: Vec<(usize, char)> = text.char_indices().collect();
    if chars.is_empty() {
        return Vec::new();
    }
    let total_len = text.len();
    let end_byte = |idx: usize, chs: &[(usize, char)]| -> usize {
        if idx < chs.len() {
            chs[idx].0
        } else {
            total_len
        }
    };

    let mut pieces = Vec::with_capacity(text.len() / 3 + 1);
    let mut i = 0usize;
    let n = chars.len();

    while i < n {
        let start_b = chars[i].0;
        let c = chars[i].1;

        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c == '\'' && i + 1 < n {
            let c1 = chars[i + 1].1.to_ascii_lowercase();
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                pieces.push(&text[start_b..end_byte(i + 2, &chars)]);
                i += 2;
                continue;
            }
            if i + 2 < n {
                let c2 = chars[i + 2].1.to_ascii_lowercase();
                if matches!((c1, c2), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
                    pieces.push(&text[start_b..end_byte(i + 3, &chars)]);
                    i += 3;
                    continue;
                }
            }
        }

        // Branch 2:
        // - Pure GPT-2 ByteLevel (`max_digit_run == 255`): ` ?\p{L}+` (only optional space attaches to letters!)
        // - Qwen2 / Llama-3 (`max_digit_run != 255`): `[^\r\n\p{L}\p{N}]?\p{L}+`
        let is_gpt2_regex = max_digits == 255;
        if c.is_alphabetic() {
            let mut j = i + 1;
            while j < n && chars[j].1.is_alphabetic() {
                j += 1;
            }
            pieces.push(&text[start_b..end_byte(j, &chars)]);
            i = j;
            continue;
        }
        let letter_prefix_ok = if is_gpt2_regex {
            c == ' '
        } else {
            c != '\r' && c != '\n' && !c.is_numeric()
        };
        if letter_prefix_ok && i + 1 < n && chars[i + 1].1.is_alphabetic() {
            let mut j = i + 2;
            while j < n && chars[j].1.is_alphabetic() {
                j += 1;
            }
            pieces.push(&text[start_b..end_byte(j, &chars)]);
            i = j;
            continue;
        }

        // Branch 3:
        // - Pure GPT-2 ByteLevel (`max_digit_run == 255`): ` ?\p{N}+` (optional leading space attaches to digits!)
        // - Qwen2 / Llama-3 (`max_digit_run != 255`): `\p{N}{1,max_d}`
        if c.is_numeric() || (is_gpt2_regex && c == ' ' && i + 1 < n && chars[i + 1].1.is_numeric())
        {
            let digit_start = if c == ' ' { i + 1 } else { i };
            let mut j = digit_start + 1;
            while j < n && (j - digit_start) < max_d && chars[j].1.is_numeric() {
                j += 1;
            }
            pieces.push(&text[start_b..end_byte(j, &chars)]);
            i = j;
            continue;
        }

        // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n]*` (GPT-2 omits trailing `[\r\n]*` so `}\n` splits cleanly!)
        let is_punct = |ch: char| !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric();
        if is_punct(c) || (c == ' ' && i + 1 < n && is_punct(chars[i + 1].1)) {
            let mut j = if c == ' ' { i + 2 } else { i + 1 };
            while j < n && is_punct(chars[j].1) {
                j += 1;
            }
            if !is_gpt2_regex {
                while j < n && matches!(chars[j].1, '\r' | '\n') {
                    j += 1;
                }
            }
            pieces.push(&text[start_b..end_byte(j, &chars)]);
            i = j;
            continue;
        }

        // Branch 5/6/7: whitespace (`\s*[\r\n]+` | `\s+(?!\S)` | `\s+`)
        if c.is_whitespace() {
            let mut ws_end = i;
            let mut last_nl: Option<usize> = None;
            while ws_end < n && chars[ws_end].1.is_whitespace() {
                if matches!(chars[ws_end].1, '\r' | '\n') {
                    last_nl = Some(ws_end);
                }
                ws_end += 1;
            }
            if let Some(nl_idx) = last_nl {
                let next_i = nl_idx + 1;
                pieces.push(&text[start_b..end_byte(next_i, &chars)]);
                i = next_i;
                continue;
            }
            if ws_end == n {
                pieces.push(&text[start_b..total_len]);
                i = n;
                continue;
            }
            let next_i = if ws_end - i > 1 { ws_end - 1 } else { i + 1 };
            pieces.push(&text[start_b..end_byte(next_i, &chars)]);
            i = next_i;
            continue;
        }

        // Fallback (should be unreachable): consume single scalar.
        pieces.push(&text[start_b..end_byte(i + 1, &chars)]);
        i += 1;
    }

    // Silence unused-mut on chars if needed; clear not needed.
    chars.clear();
    pieces
}

/// Parsed fields for constructing a full HuggingFace or GGUF `BpeTokenizer`.
pub(crate) struct ParsedHfTokenizer {
    pub mode: TokenizerMode,
    pub max_digit_run: u8,
    pub vocab_bytes: Vec<Vec<u8>>,
    pub byte_to_token: [u32; 256],
    pub piece_to_id: HashMap<String, u32>,
    pub pair_to_id: HashMap<(u32, u32), (u32, usize)>,
    pub merges_triples: Vec<(u32, u32, u32)>,
    pub added_tokens: Vec<AddedToken>,
    pub special_ids: HashSet<u32>,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
}

/// Parse a real HuggingFace `tokenizer.json` document into [`ParsedHfTokenizer`].
pub(crate) fn parse_hf_tokenizer_json(text: &str) -> Result<ParsedHfTokenizer, RuntimeError> {
    let root = parse_json(text)?;
    let model = root
        .get("model")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| {
            RuntimeError::InvalidArgument("HF tokenizer.json missing `model`".to_owned())
        })?;
    let vocab_obj = model
        .get("vocab")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| {
            RuntimeError::InvalidArgument("HF tokenizer.json missing `model.vocab`".to_owned())
        })?;

    // Determine max_digit_run from pre_tokenizer regex:
    // - Llama-3 uses `\p{N}{1,3}` (3),
    // - Pure GPT-2 ByteLevel (`"type": "ByteLevel"` + `"use_regex": true`, no `\p{N}` split) uses `\p{N}+` (255),
    // - Qwen2 / default uses single-digit `\p{N}` (1).
    let max_digit_run = if text.contains("\\p{N}{1,3}") {
        3
    } else if root
        .get("pre_tokenizer")
        .and_then(|pt| pt.get("type"))
        .and_then(JsonValue::as_str)
        == Some("ByteLevel")
        && root
            .get("pre_tokenizer")
            .and_then(|pt| pt.get("use_regex"))
            .and_then(JsonValue::as_bool)
            == Some(true)
        && !text.contains("\\p{N}")
    {
        255
    } else {
        1
    };
    let is_spm = root
        .get("decoder")
        .and_then(|d| d.get("type"))
        .and_then(JsonValue::as_str)
        .is_some_and(|t| t == "Metaspace")
        || text.contains("\"Metaspace\"");
    let mode = if is_spm {
        TokenizerMode::SentencePiece
    } else {
        TokenizerMode::HfByteLevel
    };

    let mut max_id = 0usize;
    for v in vocab_obj.values() {
        if let Some(id) = v.as_u64() {
            max_id = max_id.max(id as usize);
        }
    }
    let mut added_tokens = Vec::new();
    let mut special_ids = HashSet::new();
    if let Some(arr) = root.get("added_tokens").and_then(JsonValue::as_array) {
        for item in arr {
            if let (Some(content), Some(id)) = (
                item.get("content").and_then(JsonValue::as_str),
                item.get("id").and_then(JsonValue::as_u64),
            ) {
                let id_u32 = id as u32;
                let special = item
                    .get("special")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false);
                max_id = max_id.max(id as usize);
                if special {
                    special_ids.insert(id_u32);
                }
                added_tokens.push(AddedToken {
                    content: content.to_owned(),
                    id: id_u32,
                    special,
                });
            }
        }
    }
    // Sort added tokens longest-first for greedy atomic matching.
    added_tokens.sort_by(|a, b| b.content.len().cmp(&a.content.len()).then(a.id.cmp(&b.id)));

    let vocab_len = if vocab_obj.is_empty() && added_tokens.is_empty() {
        0
    } else {
        max_id + 1
    };
    let mut vocab_bytes = vec![Vec::new(); vocab_len];
    let mut piece_to_id = HashMap::with_capacity(vocab_obj.len() + added_tokens.len());
    let u2b = gpt2_unicode_to_bytes();

    for (tok_str, id_val) in vocab_obj {
        if let Some(id) = id_val.as_u64() {
            let idx = id as usize;
            piece_to_id.insert(tok_str.clone(), id as u32);
            vocab_bytes[idx] = match mode {
                TokenizerMode::HfByteLevel => decode_gpt2_piece(tok_str, &u2b),
                TokenizerMode::SentencePiece => decode_spm_piece(tok_str),
                TokenizerMode::RawByte => tok_str.as_bytes().to_vec(),
            };
        }
    }
    for at in &added_tokens {
        piece_to_id.insert(at.content.clone(), at.id);
        vocab_bytes[at.id as usize] = at.content.as_bytes().to_vec();
    }

    let b2u = gpt2_bytes_to_unicode();
    let mut byte_to_token = [0u32; 256];
    for (b, &ch) in b2u.iter().enumerate() {
        let s = ch.to_string();
        if let Some(&id) = piece_to_id.get(&s) {
            byte_to_token[b] = id;
        } else {
            let hex = format!("<0x{b:02X}>");
            if let Some(&id) = piece_to_id.get(&hex) {
                byte_to_token[b] = id;
            } else {
                byte_to_token[b] = b as u32;
            }
        }
    }

    let mut pair_to_id = HashMap::new();
    let mut merges_triples = Vec::new();
    if let Some(m_arr) = model.get("merges").and_then(JsonValue::as_array) {
        pair_to_id.reserve(m_arr.len());
        merges_triples.reserve(m_arr.len());
        for (rank, entry) in m_arr.iter().enumerate() {
            let pair_opt: Option<(&str, &str)> = if let Some(s) = entry.as_str() {
                s.split_once(' ')
            } else if let Some(arr) = entry.as_array()
                && arr.len() == 2
            {
                match (arr[0].as_str(), arr[1].as_str()) {
                    (Some(a), Some(b)) => Some((a, b)),
                    _ => None,
                }
            } else {
                None
            };
            if let Some((a_s, b_s)) = pair_opt
                && let (Some(&id_a), Some(&id_b)) = (piece_to_id.get(a_s), piece_to_id.get(b_s))
            {
                let mut merged = String::with_capacity(a_s.len() + b_s.len());
                merged.push_str(a_s);
                merged.push_str(b_s);
                if let Some(&id_m) = piece_to_id.get(&merged) {
                    pair_to_id.entry((id_a, id_b)).or_insert((id_m, rank));
                    merges_triples.push((id_a, id_b, id_m));
                }
            }
        }
    }

    // Detect canonical BOS/EOS special tokens from added_tokens if present.
    let mut bos_token_id = None;
    let mut eos_token_ids = Vec::new();
    for at in &added_tokens {
        match at.content.as_str() {
            "<|im_end|>" | "<|eot_id|>" | "<|end_of_text|>" | "<|endoftext|>" | "</s>"
            | "<end_of_turn>" => {
                if !eos_token_ids.contains(&at.id) {
                    eos_token_ids.push(at.id);
                }
            }
            "<|begin_of_text|>" | "<s>" | "<bos>" if bos_token_id.is_none() => {
                bos_token_id = Some(at.id);
            }
            _ => {}
        }
    }

    Ok(ParsedHfTokenizer {
        mode,
        max_digit_run,
        vocab_bytes,
        byte_to_token,
        piece_to_id,
        pair_to_id,
        merges_triples,
        added_tokens,
        special_ids,
        bos_token_id,
        eos_token_ids,
    })
}

/// Extract an embedded tokenizer directly from GGUF metadata (`tokenizer.ggml.*`).
#[must_use]
pub(crate) fn parse_gguf_tokenizer(gguf: &GgufFile) -> Option<ParsedHfTokenizer> {
    let tokens_arr = gguf.metadata.get("tokenizer.ggml.tokens")?.as_array()?;
    if tokens_arr.is_empty() {
        return None;
    }

    let tok_model = gguf
        .metadata
        .get("tokenizer.ggml.model")
        .and_then(GgufValue::as_str)
        .unwrap_or("gpt2");
    let tok_pre = gguf
        .metadata
        .get("tokenizer.ggml.pre")
        .and_then(GgufValue::as_str)
        .unwrap_or("");
    let mode = if tok_model == "llama" || tok_model == "spm" {
        TokenizerMode::SentencePiece
    } else {
        TokenizerMode::HfByteLevel
    };
    let max_digit_run = if tok_pre.contains("llama") { 3 } else { 1 };

    let token_types = gguf
        .metadata
        .get("tokenizer.ggml.token_type")
        .and_then(GgufValue::as_array);

    let u2b = gpt2_unicode_to_bytes();
    let mut vocab_bytes = Vec::with_capacity(tokens_arr.len());
    let mut piece_to_id = HashMap::with_capacity(tokens_arr.len());
    let mut added_tokens = Vec::new();
    let mut special_ids = HashSet::new();

    for (idx, val) in tokens_arr.iter().enumerate() {
        let s = val.as_str().unwrap_or("");
        let id = idx as u32;
        piece_to_id.insert(s.to_owned(), id);
        // GGUF token_type: 1=normal, 2=unknown, 3=control(special), 4=user_defined, 6=byte
        let ttype = token_types
            .and_then(|arr| arr.get(idx))
            .and_then(GgufValue::as_u64)
            .unwrap_or(1);
        let is_control = ttype == 3;
        let is_user_added = ttype == 4;
        if is_control {
            special_ids.insert(id);
        }
        if (is_control || is_user_added) && !s.is_empty() {
            added_tokens.push(AddedToken {
                content: s.to_owned(),
                id,
                special: is_control,
            });
            vocab_bytes.push(s.as_bytes().to_vec());
        } else {
            let bytes = match mode {
                TokenizerMode::HfByteLevel => decode_gpt2_piece(s, &u2b),
                TokenizerMode::SentencePiece => decode_spm_piece(s),
                TokenizerMode::RawByte => s.as_bytes().to_vec(),
            };
            vocab_bytes.push(bytes);
        }
    }
    added_tokens.sort_by(|a, b| b.content.len().cmp(&a.content.len()).then(a.id.cmp(&b.id)));

    let b2u = gpt2_bytes_to_unicode();
    let mut byte_to_token = [0u32; 256];
    for (b, &ch) in b2u.iter().enumerate() {
        let s = ch.to_string();
        if let Some(&id) = piece_to_id.get(&s) {
            byte_to_token[b] = id;
        } else {
            let hex = format!("<0x{b:02X}>");
            if let Some(&id) = piece_to_id.get(&hex) {
                byte_to_token[b] = id;
            } else {
                byte_to_token[b] = b as u32;
            }
        }
    }

    let mut pair_to_id = HashMap::new();
    let mut merges_triples = Vec::new();
    if let Some(m_arr) = gguf
        .metadata
        .get("tokenizer.ggml.merges")
        .and_then(GgufValue::as_array)
    {
        pair_to_id.reserve(m_arr.len());
        merges_triples.reserve(m_arr.len());
        for (rank, entry) in m_arr.iter().enumerate() {
            if let Some(s) = entry.as_str()
                && let Some((a_s, b_s)) = s.split_once(' ')
                && let (Some(&id_a), Some(&id_b)) = (piece_to_id.get(a_s), piece_to_id.get(b_s))
            {
                let mut merged = String::with_capacity(a_s.len() + b_s.len());
                merged.push_str(a_s);
                merged.push_str(b_s);
                if let Some(&id_m) = piece_to_id.get(&merged) {
                    pair_to_id.entry((id_a, id_b)).or_insert((id_m, rank));
                    merges_triples.push((id_a, id_b, id_m));
                }
            }
        }
    }

    let bos_token_id = gguf
        .metadata
        .get("tokenizer.ggml.bos_token_id")
        .and_then(GgufValue::as_u64)
        .map(|v| v as u32);
    let mut eos_token_ids = Vec::new();
    if let Some(eos) = gguf
        .metadata
        .get("tokenizer.ggml.eos_token_id")
        .and_then(GgufValue::as_u64)
    {
        eos_token_ids.push(eos as u32);
    }
    if let Some(pad) = gguf
        .metadata
        .get("tokenizer.ggml.padding_token_id")
        .and_then(GgufValue::as_u64)
    {
        // Only add padding token as EOS if it is `<|endoftext|>` (Qwen2.5 uses 151643 for both).
        let pid = pad as u32;
        if added_tokens
            .iter()
            .any(|at| at.id == pid && at.content == "<|endoftext|>")
            && !eos_token_ids.contains(&pid)
        {
            eos_token_ids.push(pid);
        }
    }

    Some(ParsedHfTokenizer {
        mode,
        max_digit_run,
        vocab_bytes,
        byte_to_token,
        piece_to_id,
        pair_to_id,
        merges_triples,
        added_tokens,
        special_ids,
        bos_token_id,
        eos_token_ids,
    })
}

/// Serialize full tokenizer state into a compact binary `STTK0001` blob for `.stpk`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub(crate) fn serialize_binary_tokenizer(
    mode: TokenizerMode,
    max_digit_run: u8,
    bos_token_id: Option<u32>,
    eos_token_ids: &[u32],
    vocab_bytes: &[Vec<u8>],
    byte_to_token: &[u32; 256],
    added_tokens: &[AddedToken],
    merges_triples: &[(u32, u32, u32)],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        64 + vocab_bytes.len() * 8 + added_tokens.len() * 24 + merges_triples.len() * 12,
    );
    out.extend_from_slice(STTK_MAGIC);
    let mode_byte = match mode {
        TokenizerMode::RawByte => 0u8,
        TokenizerMode::HfByteLevel => 1u8,
        TokenizerMode::SentencePiece => 2u8,
    };
    out.push(mode_byte);
    out.push(max_digit_run);
    out.push(u8::from(bos_token_id.is_some()));
    out.push(0u8);
    out.extend_from_slice(&bos_token_id.unwrap_or(0).to_le_bytes());

    out.extend_from_slice(&(eos_token_ids.len() as u32).to_le_bytes());
    for &e in eos_token_ids {
        out.extend_from_slice(&e.to_le_bytes());
    }

    out.extend_from_slice(&(vocab_bytes.len() as u32).to_le_bytes());
    for vb in vocab_bytes {
        let len = vb.len().min(u16::MAX as usize) as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&vb[..len as usize]);
    }

    for &bt in byte_to_token {
        out.extend_from_slice(&bt.to_le_bytes());
    }

    out.extend_from_slice(&(added_tokens.len() as u32).to_le_bytes());
    for at in added_tokens {
        out.extend_from_slice(&at.id.to_le_bytes());
        out.push(u8::from(at.special));
        let b = at.content.as_bytes();
        let len = b.len().min(u16::MAX as usize) as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&b[..len as usize]);
    }

    out.extend_from_slice(&(merges_triples.len() as u32).to_le_bytes());
    for &(a, b, m) in merges_triples {
        out.extend_from_slice(&a.to_le_bytes());
        out.extend_from_slice(&b.to_le_bytes());
        out.extend_from_slice(&m.to_le_bytes());
    }
    out
}

/// Deserialize a binary `STTK0001` blob from a `.stpk` bundle in milliseconds.
pub(crate) fn deserialize_binary_tokenizer(data: &[u8]) -> Result<ParsedHfTokenizer, RuntimeError> {
    if data.len() < 20 || &data[0..8] != STTK_MAGIC {
        return Err(RuntimeError::InvalidArgument(
            "invalid STTK0001 tokenizer blob header".to_owned(),
        ));
    }
    let mut pos = 8usize;
    let need = |p: usize, n: usize| -> Result<&[u8], RuntimeError> {
        let end = p
            .checked_add(n)
            .ok_or_else(|| RuntimeError::InvalidArgument("STTK offset overflow".to_owned()))?;
        data.get(p..end)
            .ok_or_else(|| RuntimeError::InvalidArgument("truncated STTK blob".to_owned()))
    };
    let read_u32 = |p: &mut usize| -> Result<u32, RuntimeError> {
        let b = need(*p, 4)?;
        *p += 4;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let read_u16 = |p: &mut usize| -> Result<u16, RuntimeError> {
        let b = need(*p, 2)?;
        *p += 2;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    };

    let hdr = need(pos, 4)?;
    let mode = match hdr[0] {
        0 => TokenizerMode::RawByte,
        1 => TokenizerMode::HfByteLevel,
        2 => TokenizerMode::SentencePiece,
        other => {
            return Err(RuntimeError::InvalidArgument(format!(
                "unknown STTK tokenizer mode {other}"
            )));
        }
    };
    let max_digit_run = hdr[1].max(1);
    let has_bos = hdr[2] != 0;
    pos += 4;

    let bos_raw = read_u32(&mut pos)?;
    let bos_token_id = has_bos.then_some(bos_raw);

    let n_eos = read_u32(&mut pos)? as usize;
    let mut eos_token_ids = Vec::with_capacity(n_eos.min(64));
    for _ in 0..n_eos {
        eos_token_ids.push(read_u32(&mut pos)?);
    }

    let n_vocab = read_u32(&mut pos)? as usize;
    let mut vocab_bytes = Vec::with_capacity(n_vocab);
    for _ in 0..n_vocab {
        let len = read_u16(&mut pos)? as usize;
        let sl = need(pos, len)?;
        pos += len;
        vocab_bytes.push(sl.to_vec());
    }

    let mut byte_to_token = [0u32; 256];
    for slot in &mut byte_to_token {
        *slot = read_u32(&mut pos)?;
    }

    let n_added = read_u32(&mut pos)? as usize;
    let mut added_tokens = Vec::with_capacity(n_added);
    let mut special_ids = HashSet::new();
    let mut piece_to_id = HashMap::with_capacity(n_added);
    for _ in 0..n_added {
        let id = read_u32(&mut pos)?;
        let sp = need(pos, 1)?[0] != 0;
        pos += 1;
        let len = read_u16(&mut pos)? as usize;
        let sl = need(pos, len)?;
        pos += len;
        let content = String::from_utf8(sl.to_vec()).map_err(|_| {
            RuntimeError::InvalidArgument("invalid UTF-8 in STTK added token".to_owned())
        })?;
        if sp {
            special_ids.insert(id);
        }
        piece_to_id.insert(content.clone(), id);
        added_tokens.push(AddedToken {
            content,
            id,
            special: sp,
        });
    }
    added_tokens.sort_by(|a, b| b.content.len().cmp(&a.content.len()).then(a.id.cmp(&b.id)));

    let n_merges = read_u32(&mut pos)? as usize;
    let mut pair_to_id = HashMap::with_capacity(n_merges);
    let mut merges_triples = Vec::with_capacity(n_merges);
    for rank in 0..n_merges {
        let a = read_u32(&mut pos)?;
        let b = read_u32(&mut pos)?;
        let m = read_u32(&mut pos)?;
        pair_to_id.entry((a, b)).or_insert((m, rank));
        merges_triples.push((a, b, m));
    }

    // For SentencePiece mode, rebuild piece_to_id from vocab_bytes for encoding.
    if mode == TokenizerMode::SentencePiece {
        for (idx, vb) in vocab_bytes.iter().enumerate() {
            if let Ok(s) = std::str::from_utf8(vb) {
                piece_to_id.entry(s.to_owned()).or_insert(idx as u32);
            }
        }
    }

    Ok(ParsedHfTokenizer {
        mode,
        max_digit_run,
        vocab_bytes,
        byte_to_token,
        piece_to_id,
        pair_to_id,
        merges_triples,
        added_tokens,
        special_ids,
        bos_token_id,
        eos_token_ids,
    })
}
