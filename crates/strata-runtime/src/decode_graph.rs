//! Milestone 51 — Whole-Model Decode CUDA Graph Pool (`M ∈ {1, 2, 4, 8, 16}`) backed by
//! static pre-allocated GPU scratch buffers (ZERO `cuMemAlloc` during decode!).

use std::collections::BTreeMap;
use std::fmt;

use crate::{CudaGraphExec, CudaSession, CudaStream, DeviceBuffer, RuntimeError};

/// Supported static batch/verify-width buckets for zero-allocation Decode CUDA Graphs.
pub const DECODE_GRAPH_BUCKETS: [u32; 5] = [1, 2, 4, 8, 16];

/// Static pre-allocated GPU workspace & captured CUDA Graph pool for decode/parallel-verify.
///
/// Guarantees **0 `cuMemAlloc` calls** across the entire token-generation lifetime by capturing
/// one reusable `CudaGraphExec` per width bucket (`M ∈ {1, 2, 4, 8, 16}`) over fixed device pointers.
pub struct DecodeCudaGraphPool {
    graphs: BTreeMap<u32, CudaGraphExec>,
    scratch_bytes_allocated: usize,
    replays: u64,
}

impl DecodeCudaGraphPool {
    /// Construct an empty decode graph pool.
    #[must_use]
    pub fn new() -> Self {
        Self {
            graphs: BTreeMap::new(),
            scratch_bytes_allocated: 0,
            replays: 0,
        }
    }

    /// Record static workspace bytes owned by this decode engine for VRAM telemetry.
    pub fn set_static_scratch_bytes(&mut self, bytes: usize) {
        self.scratch_bytes_allocated = bytes;
    }

    /// Capture a whole-model decode step for bucket `m_tokens` (`1, 2, 4, 8, or 16`) on `stream`.
    pub fn capture_bucket<F>(
        &mut self,
        stream: &CudaStream,
        m_tokens: u32,
        body: F,
    ) -> Result<(), RuntimeError>
    where
        F: FnOnce(&CudaStream) -> Result<(), RuntimeError>,
    {
        if !DECODE_GRAPH_BUCKETS.contains(&m_tokens) {
            return Err(RuntimeError::InvalidArgument(format!(
                "unsupported DecodeCudaGraphPool bucket M={m_tokens} (expected one of {:?})",
                DECODE_GRAPH_BUCKETS
            )));
        }
        let exec = CudaGraphExec::capture(stream, |_| body(stream))?;
        self.graphs.insert(m_tokens, exec);
        Ok(())
    }

    /// Replay the captured Decode CUDA Graph for bucket `m_tokens` with ZERO host allocation.
    pub fn launch_bucket(
        &mut self,
        stream: &CudaStream,
        m_tokens: u32,
    ) -> Result<(), RuntimeError> {
        let exec = self.graphs.get(&m_tokens).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!(
                "DecodeCudaGraphPool bucket M={m_tokens} has not been captured"
            ))
        })?;
        exec.launch(stream)?;
        self.replays += 1;
        Ok(())
    }

    /// True if bucket `m_tokens` is captured and ready for zero-overhead replay.
    #[must_use]
    pub fn has_bucket(&self, m_tokens: u32) -> bool {
        self.graphs.contains_key(&m_tokens)
    }

    /// Total number of captured width buckets.
    #[must_use]
    pub fn num_buckets(&self) -> usize {
        self.graphs.len()
    }

    /// Static scratch bytes registered for this pool.
    #[must_use]
    pub const fn static_scratch_bytes(&self) -> usize {
        self.scratch_bytes_allocated
    }

    /// Total number of CUDA Graph replays executed.
    #[must_use]
    pub const fn total_replays(&self) -> u64 {
        self.replays
    }
}

impl Default for DecodeCudaGraphPool {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for DecodeCudaGraphPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DecodeCudaGraphPool")
            .field("buckets", &self.graphs.keys().collect::<Vec<_>>())
            .field("scratch_bytes_allocated", &self.scratch_bytes_allocated)
            .field("replays", &self.replays)
            .finish()
    }
}

/// Pre-allocated static VRAM scratch arena for single-launch Persistent Decode Megakernel execution.
pub struct PersistentDecodeArena {
    pub x_a: DeviceBuffer,
    pub x_b: DeviceBuffer,
    pub h_inter: DeviceBuffer,
    pub barriers: DeviceBuffer,
    pub n_layers: u32,
    pub d_model: u32,
    pub i_dim: u32,
    pub n_ctas: u32,
}

impl PersistentDecodeArena {
    /// Allocate static ping-pong residual buffers + monotonic-epoch barrier scoreboard ONCE.
    pub fn allocate(
        session: &CudaSession,
        n_layers: u32,
        d_model: u32,
        i_dim: u32,
        n_ctas: u32,
    ) -> Result<Self, RuntimeError> {
        let d = d_model as usize;
        let i = i_dim as usize;
        let bar_len = (2 * n_layers + 1) as usize;
        let x_a = session.alloc_and_upload_f32(&vec![0.0f32; d])?;
        let x_b = session.alloc_and_upload_f32(&vec![0.0f32; d])?;
        let h_inter = session.alloc_and_upload_f32(&vec![0.0f32; i])?;
        let barriers = session.alloc_and_upload_u32(&vec![0u32; bar_len])?;
        Ok(Self {
            x_a,
            x_b,
            h_inter,
            barriers,
            n_layers,
            d_model,
            i_dim,
            n_ctas,
        })
    }

    /// Total static VRAM bytes owned by this arena.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.x_a.byte_len()
            + self.x_b.byte_len()
            + self.h_inter.byte_len()
            + self.barriers.byte_len()
    }
}

impl fmt::Debug for PersistentDecodeArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PersistentDecodeArena")
            .field("n_layers", &self.n_layers)
            .field("d_model", &self.d_model)
            .field("i_dim", &self.i_dim)
            .field("n_ctas", &self.n_ctas)
            .field("total_bytes", &self.total_bytes())
            .finish()
    }
}
