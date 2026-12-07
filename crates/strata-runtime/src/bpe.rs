//! Milestone 24 & Reality Contact — Pure-Rust BPE Tokenizer (`BpeTokenizer`).
//!
//! Supports THREE production formats with zero external dependencies and zero `unwrap()`/`panic!()`:
//! 1. **Strata Native Byte-Level BPE (`strata-bpe-v1`)**: Base vocabulary `0..=255` maps 1-to-1 to
//!    raw UTF-8 bytes; learned merges `(a, b) -> new_id` start at `256`.
//! 2. **HuggingFace `tokenizer.json`** (GPT-2 / Qwen2 / Qwen2.5 / Qwen3 / Llama-3 ByteLevel BPE
//!    with `added_tokens` atomic special-token splitting, exact pre-tokenizer, and `STTK0001` binary
//!    serialization inside `.stpk`).
//! 3. **GGUF v2/v3 Embedded Tokenizers** (`tokenizer.ggml.tokens` / `merges` / `token_type`,
//!    supporting both `gpt2` ByteLevel and `llama` SentencePiece).

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::RuntimeError;
use crate::bpe_hf::{
    AddedToken, ParsedHfTokenizer, TokenizerMode, deserialize_binary_tokenizer,
    parse_gguf_tokenizer, parse_hf_tokenizer_json, pretokenize_byte_level,
    serialize_binary_tokenizer,
};
use crate::gguf::GgufFile;

/// Deterministic pure-Rust BPE tokenizer (Strata native + HuggingFace `tokenizer.json` + GGUF).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BpeTokenizer {
    /// Ordered merge list for Strata native byte-level BPE (`(a, b) -> (256 + i)`).
    pub merges: Vec<(u32, u32)>,
    /// Active tokenizer mode (native raw bytes, HF ByteLevel BPE, or SentencePiece BPE).
    mode: TokenizerMode,
    /// Maximum consecutive digit run in ByteLevel pre-tokenizer (`1` for Qwen2, `3` for Llama-3).
    max_digit_run: u8,
    /// Fast pair -> (new_id, priority_rank) lookup.
    pair_to_id: HashMap<(u32, u32), (u32, usize)>,
    /// Ordered `(a, b, merged_id)` triples for compact binary serialization of HF/GGUF tokenizers.
    merges_triples: Vec<(u32, u32, u32)>,
    /// Pre-expanded raw UTF-8 byte string for every token ID `0..vocab_size`.
    vocab_bytes: Vec<Vec<u8>>,
    /// Raw byte `0..=255` -> single-byte token ID in vocabulary.
    byte_to_token: [u32; 256],
    /// Piece string -> token ID (used for special lookup and SentencePiece char encoding).
    piece_to_id: HashMap<String, u32>,
    /// Atomic added/special tokens sorted longest-first for splitting prior to BPE.
    added_tokens: Vec<AddedToken>,
    /// Fast membership set of `special == true` token IDs.
    special_ids: HashSet<u32>,
    /// Optional BOS token ID.
    bos_token_id: Option<u32>,
    /// EOS / stop token IDs (e.g. `<|im_end|>`, `<|endoftext|>`, `<|eot_id|>`).
    eos_token_ids: Vec<u32>,
}

fn identity_byte_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    for (i, slot) in t.iter_mut().enumerate() {
        *slot = i as u32;
    }
    t
}

impl BpeTokenizer {
    fn from_parsed_hf(parsed: ParsedHfTokenizer) -> Self {
        Self {
            merges: Vec::new(),
            mode: parsed.mode,
            max_digit_run: parsed.max_digit_run,
            pair_to_id: parsed.pair_to_id,
            merges_triples: parsed.merges_triples,
            vocab_bytes: parsed.vocab_bytes,
            byte_to_token: parsed.byte_to_token,
            piece_to_id: parsed.piece_to_id,
            added_tokens: parsed.added_tokens,
            special_ids: parsed.special_ids,
            bos_token_id: parsed.bos_token_id,
            eos_token_ids: parsed.eos_token_ids,
        }
    }

    /// Construct a raw byte-level tokenizer (`vocab_size = 256`, zero merges).
    #[must_use]
    pub fn byte_level() -> Self {
        let vocab_bytes = (0_u16..256).map(|b| vec![b as u8]).collect();
        Self {
            merges: Vec::new(),
            mode: TokenizerMode::RawByte,
            max_digit_run: 1,
            pair_to_id: HashMap::new(),
            merges_triples: Vec::new(),
            vocab_bytes,
            byte_to_token: identity_byte_table(),
            piece_to_id: HashMap::new(),
            added_tokens: Vec::new(),
            special_ids: HashSet::new(),
            bos_token_id: None,
            eos_token_ids: Vec::new(),
        }
    }

    /// Construct a Strata native byte-level tokenizer from an ordered list of `(left, right)` merges.
    pub fn from_merges(merges: Vec<(u32, u32)>) -> Result<Self, RuntimeError> {
        let mut vocab_bytes: Vec<Vec<u8>> = (0_u16..256).map(|b| vec![b as u8]).collect();
        let mut pair_to_id = HashMap::with_capacity(merges.len());
        for (rank, &(a, b)) in merges.iter().enumerate() {
            let cur_vocab = vocab_bytes.len() as u32;
            if a >= cur_vocab || b >= cur_vocab {
                return Err(RuntimeError::InvalidArgument(format!(
                    "invalid BPE merge #{rank} ({a}, {b}) for current vocab size {cur_vocab}"
                )));
            }
            let new_id = cur_vocab;
            let mut merged = vocab_bytes[a as usize].clone();
            merged.extend_from_slice(&vocab_bytes[b as usize]);
            vocab_bytes.push(merged);
            pair_to_id.insert((a, b), (new_id, rank));
        }
        Ok(Self {
            merges,
            mode: TokenizerMode::RawByte,
            max_digit_run: 1,
            pair_to_id,
            merges_triples: Vec::new(),
            vocab_bytes,
            byte_to_token: identity_byte_table(),
            piece_to_id: HashMap::new(),
            added_tokens: Vec::new(),
            special_ids: HashSet::new(),
            bos_token_id: None,
            eos_token_ids: Vec::new(),
        })
    }

    /// Parse a HuggingFace `tokenizer.json` string into a full `BpeTokenizer`.
    pub fn from_hf_json_str(text: &str) -> Result<Self, RuntimeError> {
        let parsed = parse_hf_tokenizer_json(text)?;
        Ok(Self::from_parsed_hf(parsed))
    }

    /// Extract an embedded tokenizer from a parsed [`GgufFile`] (`tokenizer.ggml.*`), if present.
    #[must_use]
    pub fn from_gguf(gguf: &GgufFile) -> Option<Self> {
        parse_gguf_tokenizer(gguf).map(Self::from_parsed_hf)
    }

    /// Serialize full HF/GGUF tokenizer state into a compact binary `STTK0001` blob for `.stpk`.
    #[must_use]
    pub fn to_binary_blob(&self) -> Vec<u8> {
        serialize_binary_tokenizer(
            self.mode,
            self.max_digit_run,
            self.bos_token_id,
            &self.eos_token_ids,
            &self.vocab_bytes,
            &self.byte_to_token,
            &self.added_tokens,
            &self.merges_triples,
        )
    }

    /// Deserialize a `BpeTokenizer` from a binary `STTK0001` blob stored in `.stpk`.
    pub fn from_binary_blob(data: &[u8]) -> Result<Self, RuntimeError> {
        let parsed = deserialize_binary_tokenizer(data)?;
        Ok(Self::from_parsed_hf(parsed))
    }

    /// Returns `true` when loaded from a real HuggingFace or GGUF model vocabulary (not raw 256-byte).
    #[must_use]
    pub const fn has_hf_vocab(&self) -> bool {
        !matches!(self.mode, TokenizerMode::RawByte)
    }

    /// Returns `true` if `tok` is marked as a special control token (e.g. `<|im_end|>`).
    #[must_use]
    pub fn is_special_token(&self, tok: u32) -> bool {
        self.special_ids.contains(&tok)
    }

    /// Look up a token ID by exact piece or added-token string (e.g. `"<|im_start|>"`).
    #[must_use]
    pub fn token_id(&self, token_str: &str) -> Option<u32> {
        self.piece_to_id.get(token_str).copied()
    }

    #[must_use]
    pub const fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    #[must_use]
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Train byte-level BPE merges from `corpus_bytes` up to `target_vocab_size` (`>= 256`).
    ///
    /// Uses deterministic tie-breaking (highest frequency, then lowest `(a, b)` pair) so training
    /// is 100% reproducible across platforms.
    pub fn train_from_bytes(
        corpus_bytes: &[u8],
        target_vocab_size: usize,
    ) -> Result<Self, RuntimeError> {
        if target_vocab_size < 256 {
            return Err(RuntimeError::InvalidArgument(format!(
                "BPE target_vocab_size must be >= 256 (got {target_vocab_size})"
            )));
        }
        let num_merges = target_vocab_size - 256;
        if num_merges == 0 || corpus_bytes.len() < 2 {
            return Ok(Self::byte_level());
        }

        let train_slice = &corpus_bytes[..corpus_bytes.len().min(262_144)];
        let mut ids: Vec<u32> = train_slice.iter().map(|&b| u32::from(b)).collect();
        let mut merges = Vec::with_capacity(num_merges);

        for m_idx in 0..num_merges {
            if ids.len() < 2 {
                break;
            }
            let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
            for win in ids.windows(2) {
                *counts.entry((win[0], win[1])).or_insert(0) += 1;
            }
            let mut best_pair: Option<(u32, u32)> = None;
            let mut best_cnt = 1_usize;
            for (pair, cnt) in counts {
                if cnt > best_cnt || (cnt == best_cnt && best_pair.is_some_and(|bp| pair < bp)) {
                    best_cnt = cnt;
                    best_pair = Some(pair);
                }
            }
            let Some((a, b)) = best_pair else {
                break;
            };
            let new_id = (256 + m_idx) as u32;
            merges.push((a, b));

            let mut next_ids = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == a && ids[i + 1] == b {
                    next_ids.push(new_id);
                    i += 2;
                } else {
                    next_ids.push(ids[i]);
                    i += 1;
                }
            }
            ids = next_ids;
        }

        Self::from_merges(merges)
    }

    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab_bytes.len()
    }

    /// Encode arbitrary UTF-8 text into BPE token IDs (matching HF special tokens & pre-tokenizer).
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        match self.mode {
            TokenizerMode::RawByte => self.encode_bytes(text.as_bytes()),
            TokenizerMode::HfByteLevel | TokenizerMode::SentencePiece => self.encode_hf_text(text),
        }
    }

    /// Encode arbitrary bytes into BPE token IDs.
    #[must_use]
    pub fn encode_bytes(&self, bytes: &[u8]) -> Vec<u32> {
        if bytes.is_empty() {
            return Vec::new();
        }
        if !matches!(self.mode, TokenizerMode::RawByte) {
            if let Ok(s) = std::str::from_utf8(bytes) {
                return self.encode_hf_text(s);
            }
            let mut ids: Vec<u32> = bytes
                .iter()
                .map(|&b| self.byte_to_token[b as usize])
                .collect();
            self.apply_bpe_merges(&mut ids);
            return ids;
        }
        if self.merges.is_empty() {
            return bytes.iter().map(|&b| u32::from(b)).collect();
        }
        let mut out = Vec::with_capacity(bytes.len());
        let mut start = 0;
        while start < bytes.len() {
            let mut end = (start + 1).min(bytes.len());
            while end < bytes.len() && (end - start) < 64 && !bytes[end].is_ascii_whitespace() {
                end += 1;
            }
            let mut ids: Vec<u32> = bytes[start..end].iter().map(|&b| u32::from(b)).collect();
            self.apply_bpe_merges(&mut ids);
            out.extend_from_slice(&ids);
            start = end;
        }
        out
    }

    fn encode_hf_text(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(text.len() / 2 + 4);
        let mut rest = text;
        while !rest.is_empty() {
            // Find the earliest occurrence of any added/special token (longest match wins on ties).
            let mut next_match: Option<(usize, usize, u32)> = None;
            for at in &self.added_tokens {
                if at.content.is_empty() {
                    continue;
                }
                if let Some(pos) = rest.find(&at.content) {
                    let better = match next_match {
                        None => true,
                        Some((best_pos, best_len, _)) => {
                            pos < best_pos || (pos == best_pos && at.content.len() > best_len)
                        }
                    };
                    if better {
                        next_match = Some((pos, at.content.len(), at.id));
                        if pos == 0 {
                            // `added_tokens` is already sorted longest-first, so pos==0 is optimal.
                            break;
                        }
                    }
                }
            }

            if let Some((pos, len, tok_id)) = next_match {
                if pos > 0 {
                    self.encode_hf_segment(&rest[..pos], &mut out);
                }
                out.push(tok_id);
                rest = &rest[pos + len..];
            } else {
                self.encode_hf_segment(rest, &mut out);
                break;
            }
        }
        out
    }

    fn encode_hf_segment(&self, seg: &str, out: &mut Vec<u32>) {
        match self.mode {
            TokenizerMode::HfByteLevel => {
                for piece in pretokenize_byte_level(seg, self.max_digit_run) {
                    let mut ids: Vec<u32> = piece
                        .as_bytes()
                        .iter()
                        .map(|&b| self.byte_to_token[b as usize])
                        .collect();
                    self.apply_bpe_merges(&mut ids);
                    out.extend_from_slice(&ids);
                }
            }
            TokenizerMode::SentencePiece => {
                let spm = seg.replace(' ', "\u{2581}");
                let mut ids = Vec::with_capacity(spm.len());
                for ch in spm.chars() {
                    let mut buf = [0u8; 4];
                    let cs = ch.encode_utf8(&mut buf);
                    if let Some(&id) = self.piece_to_id.get(cs) {
                        ids.push(id);
                    } else {
                        for &b in cs.as_bytes() {
                            ids.push(self.byte_to_token[b as usize]);
                        }
                    }
                }
                self.apply_bpe_merges(&mut ids);
                out.extend_from_slice(&ids);
            }
            TokenizerMode::RawByte => {
                out.extend_from_slice(&self.encode_bytes(seg.as_bytes()));
            }
        }
    }

    fn apply_bpe_merges(&self, ids: &mut Vec<u32>) {
        while ids.len() >= 2 {
            let mut best: Option<(usize, u32, (u32, u32))> = None;
            for win in ids.windows(2) {
                let pair = (win[0], win[1]);
                if let Some(&(new_id, rank)) = self.pair_to_id.get(&pair)
                    && best.is_none_or(|(br, _, _)| rank < br)
                {
                    best = Some((rank, new_id, pair));
                }
            }
            let Some((_, new_id, (a, b))) = best else {
                break;
            };
            let mut next = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == a && ids[i + 1] == b {
                    next.push(new_id);
                    i += 2;
                } else {
                    next.push(ids[i]);
                    i += 1;
                }
            }
            *ids = next;
        }
    }

    /// Decode token IDs back into raw bytes (100% lossless inverse of `encode_bytes`).
    #[must_use]
    pub fn decode_bytes(&self, tokens: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(tokens.len() * 2);
        for &tok in tokens {
            if let Some(bytes) = self.vocab_bytes.get(tok as usize) {
                out.extend_from_slice(bytes);
            } else if tok < 256 {
                out.push(tok as u8);
            }
        }
        out
    }

    /// Decode a single token ID into its raw byte sequence.
    #[must_use]
    pub fn decode_token_bytes(&self, tok: u32) -> &[u8] {
        self.vocab_bytes
            .get(tok as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Decode token IDs into a UTF-8 `String`.
    #[must_use]
    pub fn decode(&self, tokens: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(tokens)).into_owned()
    }

    /// Decode token IDs into a UTF-8 `String`, omitting special control tokens (e.g. `<|im_end|>`).
    #[must_use]
    pub fn decode_skip_special(&self, tokens: &[u32]) -> String {
        let mut out = Vec::with_capacity(tokens.len() * 2);
        for &tok in tokens {
            if self.special_ids.contains(&tok) {
                continue;
            }
            if let Some(bytes) = self.vocab_bytes.get(tok as usize) {
                out.extend_from_slice(bytes);
            } else if tok < 256 {
                out.push(tok as u8);
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    /// Persist Strata native byte-level tokenizer deterministically as JSON (`tokenizer.json`).
    pub fn save(&self, path: &Path) -> Result<(), RuntimeError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| {
                RuntimeError::InvalidArgument(format!(
                    "failed creating tokenizer directory `{}`: {e}",
                    parent.display()
                ))
            })?;
        }
        let mut json = String::new();
        let _ = writeln!(json, "{{");
        let _ = writeln!(json, "  \"format\": \"strata-bpe-v1\",");
        let _ = writeln!(json, "  \"vocab_size\": {},", self.vocab_size());
        let _ = writeln!(json, "  \"merges\": [");
        for (i, &(a, b)) in self.merges.iter().enumerate() {
            let comma = if i + 1 < self.merges.len() { "," } else { "" };
            let _ = writeln!(json, "    [{a}, {b}]{comma}");
        }
        let _ = writeln!(json, "  ]");
        let _ = writeln!(json, "}}");
        fs::write(path, json).map_err(|e| {
            RuntimeError::InvalidArgument(format!(
                "failed writing tokenizer `{}`: {e}",
                path.display()
            ))
        })
    }

    /// Load a `BpeTokenizer` from EITHER a real HuggingFace `tokenizer.json` OR a Strata native
    /// `strata-bpe-v1` JSON file.
    pub fn load(path: &Path) -> Result<Self, RuntimeError> {
        let text = fs::read_to_string(path).map_err(|e| {
            RuntimeError::InvalidArgument(format!(
                "failed reading tokenizer `{}`: {e}",
                path.display()
            ))
        })?;
        // Detect real HuggingFace `tokenizer.json` (contains `"model"` + `"vocab"`).
        if text.contains("\"model\"") && text.contains("\"vocab\"") {
            return Self::from_hf_json_str(&text);
        }
        let merges_key = text.find("\"merges\"").ok_or_else(|| {
            RuntimeError::InvalidArgument("tokenizer JSON missing `merges` array".to_owned())
        })?;
        let rest = &text[merges_key..];
        let open = rest.find('[').ok_or_else(|| {
            RuntimeError::InvalidArgument("tokenizer JSON missing `[` for merges".to_owned())
        })?;
        let body = &rest[open + 1..];
        let mut merges = Vec::new();
        let mut pos = 0;
        while let Some(rel_l) = body[pos..].find('[') {
            let l = pos + rel_l;
            let Some(rel_r) = body[l + 1..].find(']') else {
                return Err(RuntimeError::InvalidArgument(
                    "unterminated merge pair `[a, b]` in tokenizer JSON".to_owned(),
                ));
            };
            let r = l + 1 + rel_r;
            let pair_str = body[l + 1..r].trim();
            let mut parts = pair_str.split(',');
            let a_str = parts
                .next()
                .ok_or_else(|| RuntimeError::InvalidArgument("missing merge lhs".to_owned()))?
                .trim();
            let b_str = parts
                .next()
                .ok_or_else(|| RuntimeError::InvalidArgument("missing merge rhs".to_owned()))?
                .trim();
            let a = a_str.parse::<u32>().map_err(|e| {
                RuntimeError::InvalidArgument(format!("invalid merge lhs `{a_str}`: {e}"))
            })?;
            let b = b_str.parse::<u32>().map_err(|e| {
                RuntimeError::InvalidArgument(format!("invalid merge rhs `{b_str}`: {e}"))
            })?;
            merges.push((a, b));
            pos = r + 1;
        }
        Self::from_merges(merges)
    }
}
