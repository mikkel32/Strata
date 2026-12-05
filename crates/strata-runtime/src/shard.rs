//! Milestone 24 — Streaming Multi-Shard Binary Token Loader (`u32` / `u16` FineWeb/TinyStories format).
//!
//! Discovers a single `.bin` shard or a sorted directory of `*.bin` shards and streams training
//! windows via `File::seek` + `read_exact` without loading multi-gigabyte corpora into host RAM.

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::RuntimeError;

/// On-disk little-endian integer encoding of binary token shards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenShardFormat {
    U32Le,
    U16Le,
}

impl TokenShardFormat {
    #[must_use]
    pub const fn elem_bytes(self) -> u64 {
        match self {
            Self::U32Le => 4,
            Self::U16Le => 2,
        }
    }
}

#[derive(Debug, Clone)]
struct ShardEntry {
    path: PathBuf,
    token_count: u64,
    cumulative_start: u64,
}

/// Streaming zero-full-copy token shard reader across one or more binary `.bin` shards.
#[derive(Debug, Clone)]
pub struct StreamingShardLoader {
    shards: Vec<ShardEntry>,
    format: TokenShardFormat,
    vocab_size: usize,
    total_tokens: u64,
    cursor: u64,
}

impl StreamingShardLoader {
    /// Open either a single `.bin` file or a directory containing sorted `*.bin` shards.
    pub fn open(
        path: &Path,
        format: TokenShardFormat,
        vocab_size: usize,
    ) -> Result<Self, RuntimeError> {
        let mut files = Vec::new();
        if path.is_dir() {
            let entries = fs::read_dir(path).map_err(|e| {
                RuntimeError::InvalidArgument(format!(
                    "failed reading shard directory `{}`: {e}",
                    path.display()
                ))
            })?;
            for entry in entries {
                let ent = entry.map_err(|e| {
                    RuntimeError::InvalidArgument(format!("shard dir entry error: {e}"))
                })?;
                let p = ent.path();
                if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("bin") {
                    files.push(p);
                }
            }
            files.sort();
        } else if path.is_file() {
            files.push(path.to_path_buf());
        } else {
            return Err(RuntimeError::InvalidArgument(format!(
                "shard path `{}` does not exist",
                path.display()
            )));
        }

        if files.is_empty() {
            return Err(RuntimeError::InvalidArgument(format!(
                "no `.bin` token shards found in `{}`",
                path.display()
            )));
        }

        let elem_bytes = format.elem_bytes();
        let mut shards = Vec::with_capacity(files.len());
        let mut total_tokens = 0_u64;
        for fpath in files {
            let meta = fs::metadata(&fpath).map_err(|e| {
                RuntimeError::InvalidArgument(format!(
                    "failed stating shard `{}`: {e}",
                    fpath.display()
                ))
            })?;
            let byte_len = meta.len();
            if byte_len == 0 || !byte_len.is_multiple_of(elem_bytes) {
                return Err(RuntimeError::InvalidArgument(format!(
                    "shard `{}` size ({byte_len} B) is not a positive multiple of {elem_bytes} B",
                    fpath.display()
                )));
            }
            let count = byte_len / elem_bytes;
            shards.push(ShardEntry {
                path: fpath,
                token_count: count,
                cumulative_start: total_tokens,
            });
            total_tokens = total_tokens.saturating_add(count);
        }

        Ok(Self {
            shards,
            format,
            vocab_size,
            total_tokens,
            cursor: 0,
        })
    }

    #[must_use]
    pub const fn total_tokens(&self) -> u64 {
        self.total_tokens
    }

    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    #[must_use]
    pub const fn cursor(&self) -> u64 {
        self.cursor
    }

    /// Restore exact streaming cursor position (used on `--resume` from checkpoint!).
    pub fn set_cursor(&mut self, cursor: u64) {
        if self.total_tokens > 0 {
            self.cursor = cursor % self.total_tokens;
        } else {
            self.cursor = 0;
        }
    }

    /// Stream `count` contiguous tokens starting at global token offset `global_offset`,
    /// wrapping seamlessly across shard boundaries without loading full shards into RAM.
    pub fn read_window(&self, global_offset: u64, count: usize) -> Result<Vec<u32>, RuntimeError> {
        if self.total_tokens == 0 {
            return Err(RuntimeError::InvalidArgument(
                "cannot read from empty shard loader".to_owned(),
            ));
        }
        let elem_bytes = self.format.elem_bytes() as usize;
        let mut out = Vec::with_capacity(count);
        let mut remaining = count;
        let mut cur_global = global_offset % self.total_tokens;

        while remaining > 0 {
            let shard_idx = self
                .shards
                .partition_point(|s| s.cumulative_start + s.token_count <= cur_global)
                .min(self.shards.len() - 1);
            let shard = &self.shards[shard_idx];
            let local_off = cur_global - shard.cumulative_start;
            let avail = (shard.token_count - local_off) as usize;
            let take = remaining.min(avail);

            let mut f = File::open(&shard.path).map_err(|e| {
                RuntimeError::InvalidArgument(format!(
                    "failed opening shard `{}`: {e}",
                    shard.path.display()
                ))
            })?;
            f.seek(SeekFrom::Start(local_off * self.format.elem_bytes()))
                .map_err(|e| {
                    RuntimeError::InvalidArgument(format!(
                        "failed seeking shard `{}`: {e}",
                        shard.path.display()
                    ))
                })?;
            let mut raw = vec![0_u8; take * elem_bytes];
            f.read_exact(&mut raw).map_err(|e| {
                RuntimeError::InvalidArgument(format!(
                    "failed reading {take} tokens from `{}`: {e}",
                    shard.path.display()
                ))
            })?;

            match self.format {
                TokenShardFormat::U32Le => {
                    for &chunk in raw.as_chunks::<4>().0 {
                        let id = u32::from_le_bytes(chunk);
                        if (id as usize) >= self.vocab_size {
                            return Err(RuntimeError::InvalidArgument(format!(
                                "shard token id {id} >= vocab_size {}",
                                self.vocab_size
                            )));
                        }
                        out.push(id);
                    }
                }
                TokenShardFormat::U16Le => {
                    for &chunk in raw.as_chunks::<2>().0 {
                        let id = u32::from(u16::from_le_bytes(chunk));
                        if (id as usize) >= self.vocab_size {
                            return Err(RuntimeError::InvalidArgument(format!(
                                "shard token id {id} >= vocab_size {}",
                                self.vocab_size
                            )));
                        }
                        out.push(id);
                    }
                }
            }

            remaining -= take;
            cur_global = (cur_global + take as u64) % self.total_tokens;
        }
        Ok(out)
    }

    /// Stream the next `(inputs, targets)` micro-batch of shape `[batch_size * seq_len]` and
    /// advance the internal shard cursor deterministically.
    pub fn next_batch(
        &mut self,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<(Vec<u32>, Vec<u32>), RuntimeError> {
        let needed = (batch_size * seq_len + 1) as u64;
        if self.total_tokens < (seq_len as u64 + 1) {
            return Err(RuntimeError::InvalidArgument(format!(
                "total shard tokens ({}) must exceed seq_len ({seq_len})",
                self.total_tokens
            )));
        }
        let window = self.read_window(self.cursor, needed as usize)?;
        self.cursor = (self.cursor + (batch_size * seq_len) as u64) % self.total_tokens;
        let total = batch_size * seq_len;
        let mut inputs = Vec::with_capacity(total);
        let mut targets = Vec::with_capacity(total);
        for b in 0..batch_size {
            let base = b * seq_len;
            for t in 0..seq_len {
                inputs.push(window[base + t]);
                targets.push(window[base + t + 1]);
            }
        }
        Ok((inputs, targets))
    }
}

/// Write a slice of `u32` token IDs to a binary `.bin` shard file (little-endian `u32` or `u16`).
pub fn write_token_shard(
    path: &Path,
    tokens: &[u32],
    format: TokenShardFormat,
) -> Result<(), RuntimeError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            RuntimeError::InvalidArgument(format!(
                "failed creating shard dir `{}`: {e}",
                parent.display()
            ))
        })?;
    }
    let mut bytes = Vec::with_capacity(tokens.len() * (format.elem_bytes() as usize));
    match format {
        TokenShardFormat::U32Le => {
            for &t in tokens {
                bytes.extend_from_slice(&t.to_le_bytes());
            }
        }
        TokenShardFormat::U16Le => {
            for &t in tokens {
                let v = u16::try_from(t).map_err(|_| {
                    RuntimeError::InvalidArgument(format!(
                        "token id {t} exceeds u16 range (65535) for U16Le shard"
                    ))
                })?;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    fs::write(path, bytes).map_err(|e| {
        RuntimeError::InvalidArgument(format!("failed writing shard `{}`: {e}", path.display()))
    })
}
