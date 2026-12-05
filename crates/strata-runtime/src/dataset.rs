//! Binary `u32` token stream and UTF-8 byte-level corpus loader for Strata GPU training.

use std::fs;
use std::path::Path;

use crate::RuntimeError;

/// Contiguous token ID stream (`vocab_size <= 256` for byte-level corpora or arbitrary `u32` IDs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenDataset {
    pub tokens: Vec<u32>,
    pub vocab_size: usize,
}

impl TokenDataset {
    /// Load a binary little-endian `u32` token stream (`.bin` format used by nanoGPT / llm.c).
    pub fn from_u32_file(path: &Path, vocab_size: usize) -> Result<Self, RuntimeError> {
        let bytes = fs::read(path).map_err(|e| {
            RuntimeError::InvalidArgument(format!(
                "failed to read binary token file `{}`: {e}",
                path.display()
            ))
        })?;
        Self::from_u32_bytes(&bytes, vocab_size)
    }

    /// Decode a raw little-endian `u32` byte slice into a validated `TokenDataset`.
    pub fn from_u32_bytes(bytes: &[u8], vocab_size: usize) -> Result<Self, RuntimeError> {
        if !bytes.len().is_multiple_of(4) || bytes.is_empty() {
            return Err(RuntimeError::InvalidArgument(format!(
                "binary u32 token stream must be a non-empty multiple of 4 bytes (got {} B)",
                bytes.len()
            )));
        }
        let mut tokens = Vec::with_capacity(bytes.len() / 4);
        for &chunk in bytes.as_chunks::<4>().0 {
            let id = u32::from_le_bytes(chunk);
            if (id as usize) >= vocab_size {
                return Err(RuntimeError::InvalidArgument(format!(
                    "token id {id} exceeds vocab_size {vocab_size}"
                )));
            }
            tokens.push(id);
        }
        Ok(Self { tokens, vocab_size })
    }

    /// Write tokens as a contiguous little-endian `u32` binary file.
    pub fn write_u32_file(&self, path: &Path) -> Result<(), RuntimeError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| {
                RuntimeError::InvalidArgument(format!(
                    "failed to create directory `{}`: {e}",
                    parent.display()
                ))
            })?;
        }
        let mut bytes = Vec::with_capacity(self.tokens.len() * 4);
        for &tok in &self.tokens {
            bytes.extend_from_slice(&tok.to_le_bytes());
        }
        fs::write(path, bytes).map_err(|e| {
            RuntimeError::InvalidArgument(format!(
                "failed to write binary token file `{}`: {e}",
                path.display()
            ))
        })
    }

    /// Load a UTF-8 text corpus via lossless byte-level tokenization (`vocab_size = 256`).
    pub fn from_text_file(path: &Path) -> Result<Self, RuntimeError> {
        let bytes = fs::read(path).map_err(|e| {
            RuntimeError::InvalidArgument(format!(
                "failed to read text corpus `{}`: {e}",
                path.display()
            ))
        })?;
        Self::from_text_bytes(&bytes)
    }

    /// Auto-detect `.bin` (`u32` stream) vs `.txt` (byte-level UTF-8) by extension.
    pub fn load_auto(path: &Path, vocab_size: usize) -> Result<Self, RuntimeError> {
        if path.extension().and_then(|e| e.to_str()) == Some("bin") {
            Self::from_u32_file(path, vocab_size)
        } else {
            Self::from_text_file(path)
        }
    }

    /// Encode raw UTF-8 bytes into byte-level token IDs `0..255`.
    pub fn from_text_bytes(bytes: &[u8]) -> Result<Self, RuntimeError> {
        if bytes.len() < 2 {
            return Err(RuntimeError::InvalidArgument(
                "corpus must contain at least 2 bytes".to_owned(),
            ));
        }
        let tokens = bytes.iter().map(|&b| u32::from(b)).collect();
        Ok(Self {
            tokens,
            vocab_size: 256,
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Deterministically slice `(inputs, next_token_targets)` of shape `[batch_size * seq_len]`
    /// as `u32` device-ready indices (wrapping cleanly around corpus boundaries).
    pub fn sample_batch(
        &self,
        step: usize,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<(Vec<u32>, Vec<u32>), RuntimeError> {
        if self.tokens.len() <= seq_len {
            return Err(RuntimeError::InvalidArgument(format!(
                "dataset length {} must exceed seq_len {}",
                self.tokens.len(),
                seq_len
            )));
        }
        let span = self.tokens.len() - seq_len;
        let total = batch_size * seq_len;
        let mut inputs = Vec::with_capacity(total);
        let mut targets = Vec::with_capacity(total);
        for b in 0..batch_size {
            // Stride deterministically across distinct corpus windows per batch lane and step.
            let start = (step
                .wrapping_mul(seq_len / 2 + 17)
                .wrapping_add(b.wrapping_mul(span / batch_size.max(1) + 13)))
                % span;
            for t in 0..seq_len {
                inputs.push(self.tokens[start + t]);
                targets.push(self.tokens[start + t + 1]);
            }
        }
        Ok((inputs, targets))
    }
}
