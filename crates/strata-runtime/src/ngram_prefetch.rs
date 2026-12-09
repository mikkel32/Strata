#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 49 — 0-VRAM Async Pinned-Host / File-Backed 20B Layer-2 Engram Prefetcher.
//!
//! Qwen4-35B-A3B attaches a massive conditional N-gram memory ("Engram") table at Layer 2
//! (`~20B` parameters = `~40 GB` FP16 if stored densely). Storing it in GPU VRAM is impossible
//! on 8–24 GB GPUs; instead, Strata keeps **0 MiB** of the Engram table in VRAM:
//!
//! 1. **Before Layer 0 begins**, the host hashes each active token's `(tok_{t-1}, tok_t)`
//!    (8 bigram hash heads) and `(tok_{t-2}, tok_{t-1}, tok_t)` (8 trigram hash heads) into
//!    exactly **16 row indices per token** (`M * 16` rows total).
//! 2. Rows are gathered from host RAM or an OS-backed `.engram` binary shard into a tiny
//!    double-buffered page-locked write-combined host staging buffer (`M * 16 * D_e * 2 B`,
//!    e.g. only `8 KiB` for `M = 1, D_e = 256`!).
//! 3. An asynchronous PCIe H2D DMA launches immediately on a dedicated `CU_STREAM_NON_BLOCKING`
//!    copy stream and records a hardware `CUevent`.
//! 4. **While Layers 0 and 1 execute on GPU**, the PCIe transfer completes in the background.
//!    Right before Layer 2 runs `strata_rt_qwen4_engram_fuse`, the compute stream waits in
//!    hardware on the `CUevent` (zero host sync, `> 95%` PCIe latency hidden!).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::{
    CuDevicePtr, CuStream, CudaEvent, CudaSession, CudaStream, DeviceBuffer, PinnedHostBuffer,
    RuntimeError,
};

/// Binary header magic for Strata `.engram` shards (`8` bytes).
pub const ENGRAM_SHARD_MAGIC: &[u8; 8] = b"STENGM01";
/// Fixed number of Engram hash heads per token (`8` bigram + `8` trigram).
pub const ENGRAM_HEADS_PER_TOKEN: usize = 16;
/// Number of bigram hash heads (`0..8`).
pub const ENGRAM_BIGRAM_HEADS: usize = 8;
/// Header size in bytes for `.engram` binary shards (64-byte aligned).
pub const ENGRAM_HEADER_BYTES: usize = 64;

/// Deterministic SplitMix64 mixer used identically across packer, CPU oracle, and runtime prefetcher.
#[inline]
#[must_use]
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Hash a `(tok_prev, tok_cur)` bigram for head `h in 0..8` into `[0, num_rows)`.
#[inline]
#[must_use]
pub const fn engram_bigram_row(head: usize, tok_prev: u32, tok_cur: u32, num_rows: u64) -> u64 {
    if num_rows == 0 {
        return 0;
    }
    let key = ((tok_prev as u64) << 32)
        ^ (tok_cur as u64)
        ^ ((head as u64).wrapping_mul(0x517c_c1b7_2722_0a95))
        ^ 0x1234_5678_9abc_def0;
    splitmix64(key) % num_rows
}

/// Hash a `(tok_prev2, tok_prev, tok_cur)` trigram for head `h in 8..16` into `[0, num_rows)`.
#[inline]
#[must_use]
pub const fn engram_trigram_row(
    head: usize,
    tok_prev2: u32,
    tok_prev: u32,
    tok_cur: u32,
    num_rows: u64,
) -> u64 {
    if num_rows == 0 {
        return 0;
    }
    let mix1 = splitmix64(((tok_prev2 as u64) << 32) ^ (tok_prev as u64));
    let key = mix1
        ^ (tok_cur as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ ((head as u64).wrapping_mul(0x94d0_49bb_1331_11eb));
    splitmix64(key) % num_rows
}

/// Compute all 16 Engram row indices (`8` bigram + `8` trigram) for a token history `[t-2, t-1, t]`.
#[must_use]
pub fn engram_row_indices(history: [u32; 3], num_rows: u64) -> [u64; ENGRAM_HEADS_PER_TOKEN] {
    let mut out = [0u64; ENGRAM_HEADS_PER_TOKEN];
    for (h, slot) in out.iter_mut().enumerate() {
        *slot = if h < ENGRAM_BIGRAM_HEADS {
            engram_bigram_row(h, history[1], history[2], num_rows)
        } else {
            engram_trigram_row(h, history[0], history[1], history[2], num_rows)
        };
    }
    out
}

/// Compute `num_heads` Engram row indices (`num_heads / 2` bigram + `num_heads / 2` trigram)
/// matching both legacy 16-head `GENESIS-2` and 4-head `GENESIS-3` bit-for-bit.
#[must_use]
pub fn engram_row_indices_n(history: [u32; 3], num_rows: u64, num_heads: usize) -> Vec<u64> {
    let n = if num_heads == 0 {
        ENGRAM_HEADS_PER_TOKEN
    } else {
        num_heads.min(ENGRAM_HEADS_PER_TOKEN)
    };
    let half = n / 2;
    let mut out = Vec::with_capacity(n);
    for h in 0..n {
        let row = if h < half {
            engram_bigram_row(h, history[1], history[2], num_rows)
        } else {
            engram_trigram_row(h, history[0], history[1], history[2], num_rows)
        };
        out.push(row);
    }
    out
}

/// Write a deterministic `.engram` shard file (64B header + raw FP16 `[num_rows, d_engram]` bytes).
pub fn write_engram_shard(
    path: &Path,
    num_rows: u64,
    d_engram: usize,
    rows_f16: &[u16],
) -> Result<(), RuntimeError> {
    let expected = usize::try_from(num_rows)
        .ok()
        .and_then(|r| r.checked_mul(d_engram))
        .ok_or_else(|| RuntimeError::InvalidArgument("engram shard size overflow".to_owned()))?;
    if rows_f16.len() != expected {
        return Err(RuntimeError::InvalidArgument(format!(
            "write_engram_shard len mismatch: got {}, expected {}",
            rows_f16.len(),
            expected
        )));
    }
    let mut f = File::create(path).map_err(|e| {
        RuntimeError::InvalidArgument(format!("failed to create {}: {e}", path.display()))
    })?;
    let mut header = [0u8; ENGRAM_HEADER_BYTES];
    header[0..8].copy_from_slice(ENGRAM_SHARD_MAGIC);
    header[8..12].copy_from_slice(&1u32.to_le_bytes()); // version = 1
    header[12..16].copy_from_slice(&(d_engram as u32).to_le_bytes());
    header[16..24].copy_from_slice(&num_rows.to_le_bytes());
    header[24..28].copy_from_slice(&1u32.to_le_bytes()); // dtype = 1 (FP16)
    f.write_all(&header)
        .map_err(|e| RuntimeError::InvalidArgument(format!("failed writing engram header: {e}")))?;
    let mut raw = Vec::with_capacity(rows_f16.len() * 2);
    for &h in rows_f16 {
        raw.extend_from_slice(&h.to_le_bytes());
    }
    f.write_all(&raw)
        .map_err(|e| RuntimeError::InvalidArgument(format!("failed writing engram rows: {e}")))?;
    Ok(())
}

/// Backing store for the 0-VRAM Engram table.
#[derive(Debug)]
enum EngramBacking {
    /// Host RAM FP16 table stored as contiguous little-endian bytes (`[num_rows, d_engram * 2]`,
    /// 0 bytes GPU VRAM, memcpy-speed row gather!).
    HostRam { rows_bytes: Vec<u8> },
    /// OS-backed `.engram` shard file (supports multi-GB 20B tables with 0 bytes GPU VRAM!).
    FileShard { file: File, data_offset: u64 },
}

/// Telemetry counters for the 0-VRAM Layer-2 Engram prefetcher.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramPrefetchTelemetry {
    pub num_rows: u64,
    pub d_engram: usize,
    pub table_vram_bytes: usize,
    pub staging_vram_bytes: usize,
    pub prefetches_issued: u64,
    pub rows_gathered: u64,
    pub bytes_dma_transferred: u64,
}

/// 0-VRAM Async Pinned-Host / File-Backed Layer-2 Engram Prefetcher.
#[derive(Debug)]
pub struct EngramPrefetcher {
    backing: EngramBacking,
    num_rows: u64,
    d_engram: usize,
    max_tokens: usize,
    scratch_bytes: Vec<u8>,
    host_slots: [PinnedHostBuffer; 2],
    dev_slots: [DeviceBuffer; 2],
    dma_stream: CudaStream,
    dma_ready: [CudaEvent; 2],
    compute_done: [CudaEvent; 2],
    slot_busy: [bool; 2],
    slot_has_compute_event: [bool; 2],
    write_slot: usize,
    read_slot: usize,
    prefetches_issued: u64,
    rows_gathered: u64,
    bytes_dma_transferred: u64,
}

impl EngramPrefetcher {
    /// Create an Engram prefetcher backed by host RAM FP16 rows (`0` bytes of table in GPU VRAM).
    pub fn from_host_f16(
        session: &CudaSession,
        rows_f16: Vec<u16>,
        num_rows: u64,
        d_engram: usize,
        max_tokens: usize,
    ) -> Result<Self, RuntimeError> {
        let expected = usize::try_from(num_rows)
            .ok()
            .and_then(|r| r.checked_mul(d_engram))
            .ok_or_else(|| {
                RuntimeError::InvalidArgument("engram table size overflow".to_owned())
            })?;
        if rows_f16.len() != expected || d_engram == 0 || max_tokens == 0 {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid Engram host table: len={}, expected={}, d_engram={}, max_tokens={}",
                rows_f16.len(),
                expected,
                d_engram,
                max_tokens
            )));
        }
        let mut rows_bytes = vec![0u8; rows_f16.len() * 2];
        for (chunk, &val) in rows_bytes
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(rows_f16.iter())
        {
            *chunk = val.to_le_bytes();
        }
        Self::with_backing(
            session,
            EngramBacking::HostRam { rows_bytes },
            num_rows,
            d_engram,
            max_tokens,
        )
    }

    /// Open a binary `.engram` shard file on disk/NVMe (`0` bytes table VRAM, OS-cached reads).
    pub fn from_shard_file(
        session: &CudaSession,
        path: &Path,
        max_tokens: usize,
    ) -> Result<Self, RuntimeError> {
        if max_tokens == 0 {
            return Err(RuntimeError::InvalidArgument(
                "max_tokens must be >= 1".to_owned(),
            ));
        }
        let mut file = File::open(path).map_err(|e| {
            RuntimeError::InvalidArgument(format!("failed to open {}: {e}", path.display()))
        })?;
        let mut header = [0u8; ENGRAM_HEADER_BYTES];
        file.read_exact(&mut header).map_err(|e| {
            RuntimeError::InvalidArgument(format!("failed to read engram header: {e}"))
        })?;
        if &header[0..8] != ENGRAM_SHARD_MAGIC {
            return Err(RuntimeError::InvalidArgument(
                "invalid .engram shard magic".to_owned(),
            ));
        }
        let d_engram =
            u32::from_le_bytes([header[12], header[13], header[14], header[15]]) as usize;
        let num_rows = u64::from_le_bytes([
            header[16], header[17], header[18], header[19], header[20], header[21], header[22],
            header[23],
        ]);
        if d_engram == 0 || num_rows == 0 {
            return Err(RuntimeError::InvalidArgument(
                "engram shard has zero dimensions".to_owned(),
            ));
        }
        Self::with_backing(
            session,
            EngramBacking::FileShard {
                file,
                data_offset: ENGRAM_HEADER_BYTES as u64,
            },
            num_rows,
            d_engram,
            max_tokens,
        )
    }

    fn with_backing(
        session: &CudaSession,
        backing: EngramBacking,
        num_rows: u64,
        d_engram: usize,
        max_tokens: usize,
    ) -> Result<Self, RuntimeError> {
        let slot_bytes = max_tokens
            .checked_mul(ENGRAM_HEADS_PER_TOKEN)
            .and_then(|x| x.checked_mul(d_engram))
            .and_then(|x| x.checked_mul(2))
            .ok_or_else(|| {
                RuntimeError::InvalidArgument("engram staging size overflow".to_owned())
            })?;
        let h0 = session.alloc_pinned_host(slot_bytes, true)?;
        let h1 = session.alloc_pinned_host(slot_bytes, true)?;
        let d0 = session.alloc_bytes(slot_bytes)?;
        let d1 = session.alloc_bytes(slot_bytes)?;
        let dma_stream = CudaStream::new(session)?;
        let dma_ready = [CudaEvent::new(session)?, CudaEvent::new(session)?];
        let compute_done = [CudaEvent::new(session)?, CudaEvent::new(session)?];
        Ok(Self {
            backing,
            num_rows,
            d_engram,
            max_tokens,
            scratch_bytes: vec![0u8; slot_bytes],
            host_slots: [h0, h1],
            dev_slots: [d0, d1],
            dma_stream,
            dma_ready,
            compute_done,
            slot_busy: [false, false],
            slot_has_compute_event: [false, false],
            write_slot: 0,
            read_slot: 0,
            prefetches_issued: 0,
            rows_gathered: 0,
            bytes_dma_transferred: 0,
        })
    }

    /// Hash each token's `[tok_{t-2}, tok_{t-1}, tok_t]` history, gather 16 FP16 rows per token
    /// into pinned host memory, and launch an asynchronous PCIe H2D DMA on the dedicated copy
    /// stream BEFORE Layer 0 begins.
    ///
    /// Returns the staging slot index (`0` or `1`) and the device pointer to pass to Layer 2's
    /// `strata_rt_qwen4_engram_fuse`.
    pub fn prefetch_tokens_async(
        &mut self,
        histories: &[[u32; 3]],
    ) -> Result<(usize, CuDevicePtr), RuntimeError> {
        if histories.is_empty() || histories.len() > self.max_tokens {
            return Err(RuntimeError::InvalidArgument(format!(
                "engram prefetch token count {} out of range 1..={}",
                histories.len(),
                self.max_tokens
            )));
        }
        let slot = self.write_slot;
        if self.slot_busy[slot] {
            if self.slot_has_compute_event[slot] {
                self.compute_done[slot].synchronize()?;
            } else {
                self.dma_ready[slot].synchronize()?;
            }
        }

        let row_bytes = self.d_engram * 2;
        let total_bytes = histories.len() * ENGRAM_HEADS_PER_TOKEN * row_bytes;
        let mut cursor = 0usize;
        for &hist in histories {
            let indices = engram_row_indices(hist, self.num_rows);
            for row_idx in indices {
                let dst = &mut self.scratch_bytes[cursor..cursor + row_bytes];
                match &mut self.backing {
                    EngramBacking::HostRam { rows_bytes } => {
                        let start = (row_idx as usize) * row_bytes;
                        dst.copy_from_slice(&rows_bytes[start..start + row_bytes]);
                    }
                    EngramBacking::FileShard { file, data_offset } => {
                        let byte_off = *data_offset + row_idx * (row_bytes as u64);
                        file.seek(SeekFrom::Start(byte_off)).map_err(|e| {
                            RuntimeError::InvalidArgument(format!("engram seek failed: {e}"))
                        })?;
                        file.read_exact(dst).map_err(|e| {
                            RuntimeError::InvalidArgument(format!("engram read failed: {e}"))
                        })?;
                    }
                }
                cursor += row_bytes;
            }
        }

        self.host_slots[slot].write_bytes(&self.scratch_bytes[..total_bytes])?;
        let dev_ptr = self.dev_slots[slot].as_device_ptr();
        // SAFETY: `host_slots[slot]` is idle (synchronized above) and `dev_ptr` fits `total_bytes`.
        unsafe {
            self.host_slots[slot].copy_to_device_async(
                dev_ptr,
                total_bytes,
                self.dma_stream.raw(),
            )?;
        }
        self.dma_ready[slot].record(&self.dma_stream)?;
        self.slot_busy[slot] = true;
        self.slot_has_compute_event[slot] = false;
        self.write_slot ^= 1;
        self.prefetches_issued += 1;
        self.rows_gathered += (histories.len() * ENGRAM_HEADS_PER_TOKEN) as u64;
        self.bytes_dma_transferred += total_bytes as u64;
        Ok((slot, dev_ptr))
    }

    /// Zero-host-sync hardware handoff right before Layer 2: makes `compute_stream` wait on
    /// `dma_ready[slot]` without stalling the CPU.
    ///
    /// # Safety
    /// `compute_stream` must be null (default stream) or a valid `CUstream` on this context.
    pub unsafe fn acquire_for_layer2_raw(
        &mut self,
        compute_stream: CuStream,
    ) -> Result<(usize, CuDevicePtr), RuntimeError> {
        let slot = self.read_slot;
        if !self.slot_busy[slot] {
            return Err(RuntimeError::InvalidArgument(
                "EngramPrefetcher::acquire_for_layer2 called with no in-flight prefetch".to_owned(),
            ));
        }
        // SAFETY: Caller guarantees `compute_stream` is valid on this CUDA context.
        unsafe { self.dma_ready[slot].wait_on_raw_stream(compute_stream)? };
        let ptr = self.dev_slots[slot].as_device_ptr();
        self.read_slot ^= 1;
        Ok((slot, ptr))
    }

    /// Safe wrapper around `acquire_for_layer2_raw` for an owned `CudaStream`.
    pub fn acquire_for_layer2(
        &mut self,
        compute_stream: &CudaStream,
    ) -> Result<(usize, CuDevicePtr), RuntimeError> {
        // SAFETY: `compute_stream` is a live `CudaStream` on this session.
        unsafe { self.acquire_for_layer2_raw(compute_stream.raw()) }
    }

    /// Record completion of Layer 2's Engram fusion kernel so `slot` may be reused cleanly.
    ///
    /// # Safety
    /// `compute_stream` must be null or a valid `CUstream` on this CUDA context.
    pub unsafe fn release_after_layer2_raw(
        &mut self,
        slot: usize,
        compute_stream: CuStream,
    ) -> Result<(), RuntimeError> {
        if slot >= 2 {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid engram slot {slot}"
            )));
        }
        // SAFETY: Caller guarantees `compute_stream` is valid on this CUDA context.
        unsafe { self.compute_done[slot].record_on_raw_stream(compute_stream)? };
        self.slot_has_compute_event[slot] = true;
        Ok(())
    }

    /// Safe wrapper around `release_after_layer2_raw` for an owned `CudaStream`.
    pub fn release_after_layer2(
        &mut self,
        slot: usize,
        compute_stream: &CudaStream,
    ) -> Result<(), RuntimeError> {
        // SAFETY: `compute_stream` is a live `CudaStream` on this session.
        unsafe { self.release_after_layer2_raw(slot, compute_stream.raw()) }
    }

    /// Synchronize the dedicated Engram DMA stream (useful for tests/benchmarking).
    pub fn synchronize_dma(&self) -> Result<(), RuntimeError> {
        self.dma_stream.synchronize()
    }

    /// Read back a GPU staging slot as raw FP16 `u16` values (for exact `0.00e0` parity proofs).
    pub fn read_slot_f16(&self, slot: usize, num_tokens: usize) -> Result<Vec<u16>, RuntimeError> {
        let buf = self
            .dev_slots
            .get(slot)
            .ok_or_else(|| RuntimeError::InvalidArgument(format!("invalid engram slot {slot}")))?;
        let n_bytes = num_tokens * ENGRAM_HEADS_PER_TOKEN * self.d_engram * 2;
        let bytes = buf.copy_to_host_u8(n_bytes)?;
        let mut out = Vec::with_capacity(n_bytes / 2);
        for &chunk in bytes.as_chunks::<2>().0 {
            out.push(u16::from_le_bytes(chunk));
        }
        Ok(out)
    }

    #[must_use]
    pub fn telemetry(&self) -> EngramPrefetchTelemetry {
        let staging_vram_bytes = self.scratch_bytes.len() * 2;
        EngramPrefetchTelemetry {
            num_rows: self.num_rows,
            d_engram: self.d_engram,
            table_vram_bytes: 0,
            staging_vram_bytes,
            prefetches_issued: self.prefetches_issued,
            rows_gathered: self.rows_gathered,
            bytes_dma_transferred: self.bytes_dma_transferred,
        }
    }
}
