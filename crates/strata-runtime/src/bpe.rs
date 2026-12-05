//! Milestone 24 — Pure-Rust Byte-Level BPE Tokenizer (`BpeTokenizer`).
//!
//! Base vocabulary `0..=255` maps 1-to-1 to raw UTF-8 bytes so encoding & decoding are 100%
//! lossless on arbitrary UTF-8 (zero `<unk>` tokens). Learned merges `(a, b) -> new_id` start at
//! token ID `256` and serialize cleanly to deterministic JSON (`tokenizer.json`).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::RuntimeError;

/// Deterministic pure-Rust byte-level BPE tokenizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BpeTokenizer {
    /// Ordered merge list: merge index `i` maps `(a, b) -> (256 + i) as u32`.
    pub merges: Vec<(u32, u32)>,
    /// Fast pair -> (new_id, priority_rank) lookup built from `merges`.
    pair_to_id: HashMap<(u32, u32), (u32, usize)>,
    /// Pre-expanded byte string for every token ID `0..vocab_size`.
    vocab_bytes: Vec<Vec<u8>>,
}

impl BpeTokenizer {
    /// Construct a raw byte-level tokenizer (`vocab_size = 256`, zero merges).
    #[must_use]
    pub fn byte_level() -> Self {
        let vocab_bytes = (0_u16..256).map(|b| vec![b as u8]).collect();
        Self {
            merges: Vec::new(),
            pair_to_id: HashMap::new(),
            vocab_bytes,
        }
    }

    /// Construct a tokenizer from an ordered list of `(left, right)` merge pairs.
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
            pair_to_id,
            vocab_bytes,
        })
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

        // Cap training slice at 256 KiB of corpus bytes so training completes in milliseconds even
        // on multi-gigabyte corpora while capturing all frequent subwords.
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
            let mut best_cnt = 1_usize; // Require count >= 2 to merge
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

    /// Encode arbitrary UTF-8 text into BPE token IDs (100% lossless).
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_bytes(text.as_bytes())
    }

    /// Encode arbitrary bytes into BPE token IDs in greedy merge-rank order.
    #[must_use]
    pub fn encode_bytes(&self, bytes: &[u8]) -> Vec<u32> {
        if bytes.is_empty() {
            return Vec::new();
        }
        if self.merges.is_empty() {
            return bytes.iter().map(|&b| u32::from(b)).collect();
        }
        // Encode in whitespace-delimited chunks (preserving all whitespace bytes) for O(N) speed
        // without changing local subword compression quality.
        let mut out = Vec::with_capacity(bytes.len());
        let mut start = 0;
        while start < bytes.len() {
            let mut end = (start + 1).min(bytes.len());
            while end < bytes.len() && (end - start) < 64 && !bytes[end].is_ascii_whitespace() {
                end += 1;
            }
            self.encode_chunk(&bytes[start..end], &mut out);
            start = end;
        }
        out
    }

    fn encode_chunk(&self, chunk: &[u8], out: &mut Vec<u32>) {
        let mut ids: Vec<u32> = chunk.iter().map(|&b| u32::from(b)).collect();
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
            ids = next;
        }
        out.extend_from_slice(&ids);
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

    /// Decode token IDs into a UTF-8 `String` (lossy only if caller passes truncated multi-byte UTF-8).
    #[must_use]
    pub fn decode(&self, tokens: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(tokens)).into_owned()
    }

    /// Persist tokenizer deterministically as JSON (`tokenizer.json`).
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

    /// Load a `BpeTokenizer` from a `tokenizer.json` file saved by `BpeTokenizer::save`.
    pub fn load(path: &Path) -> Result<Self, RuntimeError> {
        let text = fs::read_to_string(path).map_err(|e| {
            RuntimeError::InvalidArgument(format!(
                "failed reading tokenizer `{}`: {e}",
                path.display()
            ))
        })?;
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
