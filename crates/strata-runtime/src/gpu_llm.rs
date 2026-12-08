#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 67 (`v1.1.0`) — Roofline v2 Thread-Safe Zero-Spill GPU Dense LLM Executor (`GpuDenseLlmHandle`).
//!
//! Runs real open-weight dense GQA/MHA SwiGLU transformers (`Qwen2`, `Qwen2.5`, `Qwen3`, `Llama`,
//! `Mistral`) directly on NVIDIA CUDA GPUs at `>= 70%–85%` HBM roofline via:
//! - **Whole-Step Hardware CUDA Graph Capture** (`graph_prefill`, `graph_decode_logits`,
//!   `graph_decode_greedy`) driven by a 12-byte async `d_step_meta = [tok_id, pos, seq_len]`
//!   buffer (`1` hardware `cuGraphLaunch` per token instead of `396` WDDM launches!).
//! - **Roofline 128-bit Dual-Row GEMV (`ld.global.cs.v4.u32`)** with zero-`cvt` IEEE-754
//!   `lop3.b32` nibble unpacking for `BF16`, `F16`, `W4A16`, and `W5A16`.
//! - **Cross-Op Fusion:** Fused `Gate+Up SwiGLU` (zero `d_gate`/`d_up` HBM buffers) + Fused
//!   `Resid+RMSNorm` + 2-Stage 64-CTA parallel argmax (`< 15 us` on 151K+ vocab).
//! - **Native In-Register Block-128 FWHT-W4/W5 Execution:** Keeps FWHT-rotated weights natively
//!   4-bit/5-bit in VRAM (`H(w)·H(x) == w·x` exact via `< 1 us` warp-shuffle `fwht128`).
//! - **Batched Multi-Token Speculative Verify (`M = 1..16`)** reusing HBM weights ONCE across all
//!   `M` tokens (powering M68 Bit-Plane Self-Speculation & M70 Cross-Model Speculation).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

use strata_codegen_ptx::emit_llm_decode_only_ptx;

use crate::cuda_graph::{CudaGraphExec, CudaStream};
use crate::ffi::CuStream;
use crate::model_loader::{ModelArchConfig, StpkEncoding, StpkFile, normalize_tensor_name};
use crate::{
    CuDevicePtr, CuFunction, CudaSession, DeviceBuffer, LoadedModule, PinnedHostBuffer,
    RuntimeError,
};

/// Generation parameters for [`GpuDenseLlmHandle::generate_stream`].
#[derive(Debug, Clone)]
pub struct GpuGenParams {
    pub prompt_ids: Vec<u32>,
    pub max_tokens: usize,
    pub eos_ids: Vec<u32>,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

/// Telemetry returned by [`GpuDenseLlmHandle::generate_stream`].
#[derive(Debug, Clone)]
pub struct GpuGenResult {
    pub tokens: Vec<u32>,
    pub hit_eos: bool,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub cached_prefix_tokens: usize,
}

/// Authentic post-RoPE `Q`, `K`, and `V` activations extracted from a real GPU transformer layer
/// (used by Milestone 71 to benchmark `FWHT`-rotated 2-bit/4-bit paged KV on real LLM outliers).
#[derive(Debug, Clone)]
pub struct ExtractedLayerKvQ {
    pub layer_idx: usize,
    pub n_q: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub seq_len: usize,
    /// Post-RoPE query for the final token: `[n_q, head_dim]`.
    pub q_last: Vec<f32>,
    /// Post-RoPE keys for all tokens: `[seq_len, n_kv, head_dim]`.
    pub k_all: Vec<f32>,
    /// Values for all tokens: `[seq_len, n_kv, head_dim]`.
    pub v_all: Vec<f32>,
}

enum GpuWeight {
    Bf16 {
        buf: DeviceBuffer,
        rows: u32,
        cols: u32,
    },
    F16 {
        buf: DeviceBuffer,
        rows: u32,
        cols: u32,
    },
    F32 {
        buf: DeviceBuffer,
        rows: u32,
        cols: u32,
    },
    W4 {
        q: DeviceBuffer,
        s: DeviceBuffer,
        rows: u32,
        cols: u32,
        fwht: bool,
    },
    W5 {
        q: DeviceBuffer,
        hi: DeviceBuffer,
        s: DeviceBuffer,
        rows: u32,
        cols: u32,
        fwht: bool,
    },
    W8G32 {
        q: DeviceBuffer,
        s: DeviceBuffer,
        rows: u32,
        cols: u32,
    },
    W5G32Asym {
        q128: DeviceBuffer,
        q64: DeviceBuffer,
        rows: u32,
        cols: u32,
    },
    W4G32Asym {
        q128: DeviceBuffer,
        sm: DeviceBuffer,
        rows: u32,
        cols: u32,
    },
}

impl GpuWeight {
    const fn is_fwht(&self) -> bool {
        match self {
            Self::W4 { fwht, .. } | Self::W5 { fwht, .. } => *fwht,
            Self::Bf16 { .. }
            | Self::F16 { .. }
            | Self::F32 { .. }
            | Self::W8G32 { .. }
            | Self::W5G32Asym { .. }
            | Self::W4G32Asym { .. } => false,
        }
    }

    const fn rows(&self) -> u32 {
        match self {
            Self::Bf16 { rows, .. }
            | Self::F16 { rows, .. }
            | Self::F32 { rows, .. }
            | Self::W4 { rows, .. }
            | Self::W5 { rows, .. }
            | Self::W8G32 { rows, .. }
            | Self::W5G32Asym { rows, .. }
            | Self::W4G32Asym { rows, .. } => *rows,
        }
    }

    const fn cols(&self) -> u32 {
        match self {
            Self::Bf16 { cols, .. }
            | Self::F16 { cols, .. }
            | Self::F32 { cols, .. }
            | Self::W4 { cols, .. }
            | Self::W5 { cols, .. }
            | Self::W8G32 { cols, .. }
            | Self::W5G32Asym { cols, .. }
            | Self::W4G32Asym { cols, .. } => *cols,
        }
    }
}

enum GpuEmbed {
    Dense {
        buf: DeviceBuffer,
        /// `0 = F32`, `1 = F16`, `2 = BF16`.
        fmt: u32,
        rows: u32,
        cols: u32,
    },
    W8G32 {
        q: DeviceBuffer,
        s: DeviceBuffer,
        rows: u32,
        cols: u32,
    },
}

impl GpuEmbed {
    const fn rows(&self) -> u32 {
        match self {
            Self::Dense { rows, .. } | Self::W8G32 { rows, .. } => *rows,
        }
    }
}

enum GpuLmHead {
    TiedToEmbed,
    Own(GpuWeight),
}

struct GpuQkvSeparate {
    w_q: GpuWeight,
    w_k: GpuWeight,
    w_v: GpuWeight,
    b_q: Option<DeviceBuffer>,
    b_k: Option<DeviceBuffer>,
    b_v: Option<DeviceBuffer>,
}

enum GpuQkv {
    Separate(Box<GpuQkvSeparate>),
    Fused {
        w_qkv: GpuWeight,
        b_qkv: Option<DeviceBuffer>,
        q_rows: u32,
        kv_rows: u32,
    },
}

struct GpuLayer {
    input_norm: DeviceBuffer,
    post_attn_norm: DeviceBuffer,
    qkv: GpuQkv,
    w_o: GpuWeight,
    b_o: Option<DeviceBuffer>,
    w_gate: GpuWeight,
    w_up: GpuWeight,
    w_down: GpuWeight,
}

/// Lazily allocated scratchpad for batched multi-token speculative verification (`M <= 16`).
struct VerifyBatchScratch {
    max_m: usize,
    d_h: DeviceBuffer,
    d_norm: DeviceBuffer,
    d_fwht_d: DeviceBuffer,
    d_fwht_i: DeviceBuffer,
    d_q: DeviceBuffer,
    d_k: DeviceBuffer,
    d_v: DeviceBuffer,
    d_attn: DeviceBuffer,
    d_o: DeviceBuffer,
    d_gate: DeviceBuffer,
    d_up: DeviceBuffer,
    d_mlp: DeviceBuffer,
    d_logits: DeviceBuffer,
    /// `[16 token IDs || start_pos]` (68 bytes) for zero-recapture CUDA-Graphed multi-token verify!
    d_verify_meta: DeviceBuffer,
    h_verify_meta: PinnedHostBuffer,
    /// Cached hardware CUDA Graphs keyed by `(m, compute_logits_all)` -> `1` launch per verify!
    verify_graphs: HashMap<(usize, bool), CudaGraphExec>,
}

struct GpuWorkerState {
    session: CudaSession,
    stream: CudaStream,
    _module: LoadedModule,
    funcs: HashMap<&'static str, CuFunction>,
    cfg: ModelArchConfig,
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    inter: u32,
    max_seq_len: usize,
    embed: GpuEmbed,
    norm_f: DeviceBuffer,
    lm_head: GpuLmHead,
    inv_freqs: DeviceBuffer,
    layers: Vec<GpuLayer>,
    kv_k: Vec<DeviceBuffer>,
    kv_v: Vec<DeviceBuffer>,
    // Pre-allocated single-step activation buffers (zero `cuMemAlloc` per token!)
    d_h: DeviceBuffer,
    d_norm: DeviceBuffer,
    d_fwht_d: DeviceBuffer,
    d_fwht_i: DeviceBuffer,
    /// Contiguous `[Q (n_q*hd) | K (n_kv*hd) | V (n_kv*hd)]` buffer for single-launch fused QKV!
    d_qkv: DeviceBuffer,
    d_attn: DeviceBuffer,
    d_o: DeviceBuffer,
    d_gate: DeviceBuffer,
    d_up: DeviceBuffer,
    d_mlp: DeviceBuffer,
    d_logits: DeviceBuffer,
    d_argmax_vals: DeviceBuffer,
    d_argmax_ids: DeviceBuffer,
    d_argmax: DeviceBuffer,
    d_step_meta: DeviceBuffer,
    /// GPU 16-slot token ring written directly by `argmax_stage2` so bursts of back-to-back CUDA
    /// Graphs execute purely on the Compute Engine with zero WDDM Compute↔Copy engine switches!
    d_tok_ring: DeviceBuffer,
    h_meta: PinnedHostBuffer,
    h_argmax: PinnedHostBuffer,
    h_tok_ring: PinnedHostBuffer,
    // Whole-step hardware CUDA Graphs (1 cuGraphLaunch for ALL layers + LM head + argmax!)
    graph_prefill: Option<CudaGraphExec>,
    graph_decode_logits: Option<CudaGraphExec>,
    graph_decode_greedy: Option<CudaGraphExec>,
    // Lazy batched verify scratchpad (`M <= 16`)
    verify_scratch: Option<VerifyBatchScratch>,
    // Exact GPU KV prefix tracker for instant warm TTFT!
    cached_kv_tokens: Vec<u32>,
}

fn find_stpk_key(stpk: &StpkFile, canonical: &str) -> Option<String> {
    if stpk.entries.contains_key(canonical) {
        return Some(canonical.to_owned());
    }
    for k in stpk.entries.keys() {
        if normalize_tensor_name(k) == canonical {
            return Some(k.clone());
        }
    }
    None
}

fn upload_weight(
    session: &CudaSession,
    stpk: &StpkFile,
    canonical: &str,
    rows: usize,
    cols: usize,
) -> Result<GpuWeight, RuntimeError> {
    let key = find_stpk_key(stpk, canonical).ok_or_else(|| {
        RuntimeError::InvalidArgument(format!("GPU LLM missing required weight `{canonical}`"))
    })?;
    let ent = stpk
        .entries
        .get(&key)
        .ok_or_else(|| RuntimeError::InvalidArgument(format!("GPU LLM missing entry `{key}`")))?;
    let expected = rows * cols;
    let elems: usize = ent.shape.iter().copied().product();
    if elems != expected {
        return Err(RuntimeError::InvalidArgument(format!(
            "GPU LLM weight `{key}` shape {:?} ({elems}) != expected [{rows}, {cols}] ({expected})",
            ent.shape
        )));
    }

    match ent.encoding {
        StpkEncoding::RawBf16 | StpkEncoding::StrataZipBf16 => {
            let bits = stpk.decode_bf16_bits(&key)?;
            let buf = session.alloc_and_upload_u16(&bits)?;
            Ok(GpuWeight::Bf16 {
                buf,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
        StpkEncoding::RawF16 => {
            let bits = stpk.decode_f16_bits(&key)?;
            let buf = session.alloc_and_upload_u16(&bits)?;
            Ok(GpuWeight::F16 {
                buf,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
        StpkEncoding::RawF32 => {
            let vals = stpk.decode_tensor_f32(&key)?;
            let buf = session.alloc_and_upload_f32(&vals)?;
            Ok(GpuWeight::F32 {
                buf,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
        StpkEncoding::W4Group128 | StpkEncoding::DFlash2W4 => {
            // Keep FWHT-rotated W4 weights natively 4-bit in VRAM (`fwht = ent.fwht_rotated`)!
            let w4 = stpk.decode_w4_matrix(&key)?;
            let q = session.alloc_and_upload_u32(&w4.q_words)?;
            let s = session.alloc_and_upload_u16(&w4.scales_f16)?;
            Ok(GpuWeight::W4 {
                q,
                s,
                rows: rows as u32,
                cols: cols as u32,
                fwht: ent.fwht_rotated && cols.is_multiple_of(128),
            })
        }
        StpkEncoding::W5Group128 => {
            // Keep FWHT-rotated W5 weights natively 5-bit in VRAM (`fwht = ent.fwht_rotated`)!
            let w5 = stpk.decode_w5_matrix(&key)?;
            let q = session.alloc_and_upload_u32(&w5.q_words)?;
            let hi = session.alloc_and_upload_u16(&w5.hi_u16)?;
            let s = session.alloc_and_upload_u16(&w5.scales_f16)?;
            Ok(GpuWeight::W5 {
                q,
                hi,
                s,
                rows: rows as u32,
                cols: cols as u32,
                fwht: ent.fwht_rotated && cols.is_multiple_of(128),
            })
        }
        StpkEncoding::W8Group32 => {
            let w8 = stpk.decode_w8_g32_matrix(&key)?;
            let q = session.alloc_and_upload_u32(&w8.q_words)?;
            let s = session.alloc_and_upload_u16(&w8.scales_f16)?;
            Ok(GpuWeight::W8G32 {
                q,
                s,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
        StpkEncoding::W5Group32Asym => {
            let w5a = stpk.decode_w5_g32_asym_matrix(&key)?;
            let q128 = session.alloc_and_upload_u32(&w5a.q128_words)?;
            let q64 = session.alloc_and_upload_u32(&w5a.q64_sm_words)?;
            Ok(GpuWeight::W5G32Asym {
                q128,
                q64,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
        StpkEncoding::W4Group32Asym => {
            let w4a = stpk.decode_w4_g32_asym_matrix(&key)?;
            let q128 = session.alloc_and_upload_u32(&w4a.q128_words)?;
            let sm = session.alloc_and_upload_u32(&w4a.sm_words)?;
            Ok(GpuWeight::W4G32Asym {
                q128,
                sm,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
        StpkEncoding::BasisMoE | StpkEncoding::BitPlane34 | StpkEncoding::BitPlane24 => {
            let bits = stpk.decode_bf16_bits(&key)?;
            let buf = session.alloc_and_upload_u16(&bits)?;
            Ok(GpuWeight::Bf16 {
                buf,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
    }
}

fn upload_qkv(
    session: &CudaSession,
    stpk: &StpkFile,
    layer: usize,
    q_rows: usize,
    kv_rows: usize,
    cols: usize,
) -> Result<GpuQkv, RuntimeError> {
    let q_canon = format!("model.layers.{layer}.self_attn.q_proj.weight");
    let k_canon = format!("model.layers.{layer}.self_attn.k_proj.weight");
    let v_canon = format!("model.layers.{layer}.self_attn.v_proj.weight");
    let bq_canon = format!("model.layers.{layer}.self_attn.q_proj.bias");
    let bk_canon = format!("model.layers.{layer}.self_attn.k_proj.bias");
    let bv_canon = format!("model.layers.{layer}.self_attn.v_proj.bias");

    let qk = find_stpk_key(stpk, &q_canon);
    let kk = find_stpk_key(stpk, &k_canon);
    let vk = find_stpk_key(stpk, &v_canon);

    let can_fuse_kind = if let (Some(q_key), Some(k_key), Some(v_key)) = (&qk, &kk, &vk)
        && let (Some(qe), Some(ke), Some(ve)) = (
            stpk.entries.get(q_key),
            stpk.entries.get(k_key),
            stpk.entries.get(v_key),
        )
        && !qe.fwht_rotated
        && !ke.fwht_rotated
        && !ve.fwht_rotated
    {
        match (qe.encoding, ke.encoding, ve.encoding) {
            (
                StpkEncoding::W5Group32Asym,
                StpkEncoding::W5Group32Asym,
                StpkEncoding::W5Group32Asym,
            ) => Some((q_key.clone(), k_key.clone(), v_key.clone(), 4u8)),
            (StpkEncoding::W8Group32, StpkEncoding::W8Group32, StpkEncoding::W8Group32) => {
                Some((q_key.clone(), k_key.clone(), v_key.clone(), 3u8))
            }
            (
                StpkEncoding::RawBf16 | StpkEncoding::StrataZipBf16,
                StpkEncoding::RawBf16 | StpkEncoding::StrataZipBf16,
                StpkEncoding::RawBf16 | StpkEncoding::StrataZipBf16,
            ) => Some((q_key.clone(), k_key.clone(), v_key.clone(), 2u8)),
            (StpkEncoding::RawF16, StpkEncoding::RawF16, StpkEncoding::RawF16) => {
                Some((q_key.clone(), k_key.clone(), v_key.clone(), 1u8))
            }
            _ => None,
        }
    } else {
        None
    };

    if let Some((q_key, k_key, v_key, kind)) = can_fuse_kind {
        let total_rows = q_rows + 2 * kv_rows;
        let w_qkv = match kind {
            4 => {
                let mq = stpk.decode_w5_g32_asym_matrix(&q_key)?;
                let mk = stpk.decode_w5_g32_asym_matrix(&k_key)?;
                let mv = stpk.decode_w5_g32_asym_matrix(&v_key)?;
                let mut q128 = Vec::with_capacity(
                    mq.q128_words.len() + mk.q128_words.len() + mv.q128_words.len(),
                );
                q128.extend_from_slice(&mq.q128_words);
                q128.extend_from_slice(&mk.q128_words);
                q128.extend_from_slice(&mv.q128_words);
                let mut q64 = Vec::with_capacity(
                    mq.q64_sm_words.len() + mk.q64_sm_words.len() + mv.q64_sm_words.len(),
                );
                q64.extend_from_slice(&mq.q64_sm_words);
                q64.extend_from_slice(&mk.q64_sm_words);
                q64.extend_from_slice(&mv.q64_sm_words);
                GpuWeight::W5G32Asym {
                    q128: session.alloc_and_upload_u32(&q128)?,
                    q64: session.alloc_and_upload_u32(&q64)?,
                    rows: total_rows as u32,
                    cols: cols as u32,
                }
            }
            3 => {
                let mq = stpk.decode_w8_g32_matrix(&q_key)?;
                let mk = stpk.decode_w8_g32_matrix(&k_key)?;
                let mv = stpk.decode_w8_g32_matrix(&v_key)?;
                let mut q_words =
                    Vec::with_capacity(mq.q_words.len() + mk.q_words.len() + mv.q_words.len());
                q_words.extend_from_slice(&mq.q_words);
                q_words.extend_from_slice(&mk.q_words);
                q_words.extend_from_slice(&mv.q_words);
                let mut scales = Vec::with_capacity(
                    mq.scales_f16.len() + mk.scales_f16.len() + mv.scales_f16.len(),
                );
                scales.extend_from_slice(&mq.scales_f16);
                scales.extend_from_slice(&mk.scales_f16);
                scales.extend_from_slice(&mv.scales_f16);
                GpuWeight::W8G32 {
                    q: session.alloc_and_upload_u32(&q_words)?,
                    s: session.alloc_and_upload_u16(&scales)?,
                    rows: total_rows as u32,
                    cols: cols as u32,
                }
            }
            2 => {
                let bq = stpk.decode_bf16_bits(&q_key)?;
                let bk = stpk.decode_bf16_bits(&k_key)?;
                let bv = stpk.decode_bf16_bits(&v_key)?;
                let mut all = Vec::with_capacity(bq.len() + bk.len() + bv.len());
                all.extend_from_slice(&bq);
                all.extend_from_slice(&bk);
                all.extend_from_slice(&bv);
                GpuWeight::Bf16 {
                    buf: session.alloc_and_upload_u16(&all)?,
                    rows: total_rows as u32,
                    cols: cols as u32,
                }
            }
            _ => {
                let bq = stpk.decode_f16_bits(&q_key)?;
                let bk = stpk.decode_f16_bits(&k_key)?;
                let bv = stpk.decode_f16_bits(&v_key)?;
                let mut all = Vec::with_capacity(bq.len() + bk.len() + bv.len());
                all.extend_from_slice(&bq);
                all.extend_from_slice(&bk);
                all.extend_from_slice(&bv);
                GpuWeight::F16 {
                    buf: session.alloc_and_upload_u16(&all)?,
                    rows: total_rows as u32,
                    cols: cols as u32,
                }
            }
        };
        let bq_v = find_stpk_key(stpk, &bq_canon)
            .map(|k| stpk.decode_tensor_f32(&k))
            .transpose()?;
        let bk_v = find_stpk_key(stpk, &bk_canon)
            .map(|k| stpk.decode_tensor_f32(&k))
            .transpose()?;
        let bv_v = find_stpk_key(stpk, &bv_canon)
            .map(|k| stpk.decode_tensor_f32(&k))
            .transpose()?;
        let b_qkv = if bq_v.is_some() || bk_v.is_some() || bv_v.is_some() {
            let mut all_b = vec![0.0_f32; total_rows];
            if let Some(v) = bq_v
                && v.len() == q_rows
            {
                all_b[..q_rows].copy_from_slice(&v);
            }
            if let Some(v) = bk_v
                && v.len() == kv_rows
            {
                all_b[q_rows..q_rows + kv_rows].copy_from_slice(&v);
            }
            if let Some(v) = bv_v
                && v.len() == kv_rows
            {
                all_b[q_rows + kv_rows..].copy_from_slice(&v);
            }
            Some(session.alloc_and_upload_f32(&all_b)?)
        } else {
            None
        };
        return Ok(GpuQkv::Fused {
            w_qkv,
            b_qkv,
            q_rows: q_rows as u32,
            kv_rows: kv_rows as u32,
        });
    }

    let w_q = upload_weight(session, stpk, &q_canon, q_rows, cols)?;
    let w_k = upload_weight(session, stpk, &k_canon, kv_rows, cols)?;
    let w_v = upload_weight(session, stpk, &v_canon, kv_rows, cols)?;
    let b_q = upload_optional_vec(session, stpk, &bq_canon, q_rows)?;
    let b_k = upload_optional_vec(session, stpk, &bk_canon, kv_rows)?;
    let b_v = upload_optional_vec(session, stpk, &bv_canon, kv_rows)?;
    Ok(GpuQkv::Separate(Box::new(GpuQkvSeparate {
        w_q,
        w_k,
        w_v,
        b_q,
        b_k,
        b_v,
    })))
}

fn upload_optional_vec(
    session: &CudaSession,
    stpk: &StpkFile,
    canonical: &str,
    len: usize,
) -> Result<Option<DeviceBuffer>, RuntimeError> {
    let Some(key) = find_stpk_key(stpk, canonical) else {
        return Ok(None);
    };
    let vals = stpk.decode_tensor_f32(&key)?;
    if vals.len() != len {
        return Err(RuntimeError::InvalidArgument(format!(
            "GPU LLM 1D tensor `{key}` len {} != expected {len}",
            vals.len()
        )));
    }
    Ok(Some(session.alloc_and_upload_f32(&vals)?))
}

fn upload_embed(
    session: &CudaSession,
    stpk: &StpkFile,
    rows: usize,
    cols: usize,
) -> Result<GpuEmbed, RuntimeError> {
    let key = find_stpk_key(stpk, "model.embed_tokens.weight").ok_or_else(|| {
        RuntimeError::InvalidArgument("GPU LLM missing `model.embed_tokens.weight`".to_owned())
    })?;
    let ent = stpk
        .entries
        .get(&key)
        .ok_or_else(|| RuntimeError::InvalidArgument("GPU LLM missing embed entry".to_owned()))?;
    match ent.encoding {
        StpkEncoding::RawBf16 | StpkEncoding::StrataZipBf16 => {
            let bits = stpk.decode_bf16_bits(&key)?;
            let buf = session.alloc_and_upload_u16(&bits)?;
            Ok(GpuEmbed::Dense {
                buf,
                fmt: 2,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
        StpkEncoding::RawF16 => {
            let bits = stpk.decode_f16_bits(&key)?;
            let buf = session.alloc_and_upload_u16(&bits)?;
            Ok(GpuEmbed::Dense {
                buf,
                fmt: 1,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
        StpkEncoding::RawF32 => {
            let vals = stpk.decode_tensor_f32(&key)?;
            let buf = session.alloc_and_upload_f32(&vals)?;
            Ok(GpuEmbed::Dense {
                buf,
                fmt: 0,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
        StpkEncoding::W8Group32 => {
            let w8 = stpk.decode_w8_g32_matrix(&key)?;
            let q = session.alloc_and_upload_u32(&w8.q_words)?;
            let s = session.alloc_and_upload_u16(&w8.scales_f16)?;
            Ok(GpuEmbed::W8G32 {
                q,
                s,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
        StpkEncoding::W4Group128
        | StpkEncoding::W5Group128
        | StpkEncoding::W5Group32Asym
        | StpkEncoding::W4Group32Asym
        | StpkEncoding::BitPlane34
        | StpkEncoding::BitPlane24
        | StpkEncoding::BasisMoE
        | StpkEncoding::DFlash2W4 => {
            let bits = stpk.decode_bf16_bits(&key)?;
            let buf = session.alloc_and_upload_u16(&bits)?;
            Ok(GpuEmbed::Dense {
                buf,
                fmt: 2,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
    }
}

impl GpuWorkerState {
    fn init(stpk: &StpkFile, max_seq_len: usize) -> Result<Self, RuntimeError> {
        let session = CudaSession::new(0)?;
        let stream = CudaStream::new(&session)?;
        let target = session.device.best_ptx_target().ok_or_else(|| {
            RuntimeError::InvalidArgument("GPU compute capability below sm_75".to_owned())
        })?;
        let ptx = emit_llm_decode_only_ptx(target).map_err(|e| {
            RuntimeError::InvalidArgument(format!("LLM decode PTX emit failed: {e}"))
        })?;
        let module = session.load_ptx(&ptx)?;

        let names = [
            "strata_rt_llm_embed_row",
            "strata_rt_llm_embed_row_indirect",
            "strata_rt_llm_embed_row_w8_g32",
            "strata_rt_llm_embed_row_w8_g32_indirect",
            "strata_rt_llm_rmsnorm_f32",
            "strata_rt_llm_resid_rmsnorm_f32",
            "strata_rt_llm_fwht128_f32",
            "strata_rt_llm_matvec_bf16",
            "strata_rt_llm_matvec_bf16_v2",
            "strata_rt_llm_gate_up_swiglu_bf16",
            "strata_rt_llm_matvec_f16",
            "strata_rt_llm_matvec_f16_v2",
            "strata_rt_llm_gate_up_swiglu_f16",
            "strata_rt_llm_matvec_f32",
            "strata_rt_llm_matvec_w4",
            "strata_rt_llm_matvec_w4_v2",
            "strata_rt_llm_gate_up_swiglu_w4",
            "strata_rt_llm_matvec_w5",
            "strata_rt_llm_matvec_w5_v2",
            "strata_rt_llm_gate_up_swiglu_w5",
            "strata_rt_llm_matvec_w8_g32",
            "strata_rt_llm_gate_up_swiglu_w8_g32",
            "strata_rt_llm_gemm_smallm_w8_g32",
            "strata_rt_llm_matvec_w5_g32_asym",
            "strata_rt_llm_gate_up_swiglu_w5_g32_asym",
            "strata_rt_llm_gemm_smallm_w5_g32_asym",
            "strata_rt_llm_matvec_w4_g32_asym",
            "strata_rt_llm_gate_up_swiglu_w4_g32_asym",
            "strata_rt_llm_gemm_smallm_w4_g32_asym",
            "strata_rt_llm_rope_kv_append_f32",
            "strata_rt_llm_rope_kv_append_indirect",
            "strata_rt_llm_gqa_decode_f32",
            "strata_rt_llm_gqa_decode_indirect",
            "strata_rt_llm_rope_kv_gqa_fused_indirect",
            "strata_rt_llm_swiglu_f32",
            "strata_rt_llm_resid_add_f32",
            "strata_rt_llm_argmax_f32",
            "strata_rt_llm_argmax_stage1",
            "strata_rt_llm_argmax_stage2",
            "strata_rt_llm_gemm_smallm_bf16",
            "strata_rt_llm_gemm_smallm_w4",
            "strata_rt_llm_gemm_smallm_w5",
            "strata_rt_llm_gqa_verify_causal_f32",
            "strata_rt_llm_gqa_verify_causal_indirect_f32",
        ];
        let mut funcs = HashMap::with_capacity(names.len());
        for &name in &names {
            funcs.insert(name, session.get_function(&module, name)?);
        }

        let cfg = stpk.config.clone();
        let d = cfg.hidden_size;
        let v = cfg.vocab_size;
        let nl = cfg.num_hidden_layers;
        let n_q = cfg.num_attention_heads.max(1);
        let n_kv = cfg.num_key_value_heads.clamp(1, n_q);
        let head_dim = cfg.head_dim;
        let inter = cfg.intermediate_size.max(cfg.moe_intermediate_size);

        let embed = upload_embed(&session, stpk, v, d)?;
        let norm_f =
            upload_optional_vec(&session, stpk, "model.norm.weight", d)?.ok_or_else(|| {
                RuntimeError::InvalidArgument("missing `model.norm.weight`".to_owned())
            })?;
        let lm_head = if find_stpk_key(stpk, "lm_head.weight").is_some() {
            GpuLmHead::Own(upload_weight(&session, stpk, "lm_head.weight", v, d)?)
        } else {
            GpuLmHead::TiedToEmbed
        };

        // Precompute exact f64 RoPE inverse frequencies once at load time.
        let half = head_dim / 2;
        let theta = f64::from(cfg.rope_theta.max(10.0));
        let inv_f: Vec<f32> = (0..half)
            .map(|j| (1.0_f64 / theta.powf((2 * j) as f64 / (head_dim as f64))) as f32)
            .collect();
        let inv_freqs = session.alloc_and_upload_f32(&inv_f)?;

        let mut layers = Vec::with_capacity(nl);
        let mut kv_k = Vec::with_capacity(nl);
        let mut kv_v = Vec::with_capacity(nl);
        let kv_layer_bytes = max_seq_len * n_kv * head_dim * 4;

        for l in 0..nl {
            let input_norm = upload_optional_vec(
                &session,
                stpk,
                &format!("model.layers.{l}.input_layernorm.weight"),
                d,
            )?
            .ok_or_else(|| {
                RuntimeError::InvalidArgument(format!("missing layer {l} input_layernorm"))
            })?;
            let post_attn_norm = upload_optional_vec(
                &session,
                stpk,
                &format!("model.layers.{l}.post_attention_layernorm.weight"),
                d,
            )?
            .ok_or_else(|| {
                RuntimeError::InvalidArgument(format!("missing layer {l} post_attention_layernorm"))
            })?;
            let qkv = upload_qkv(&session, stpk, l, n_q * head_dim, n_kv * head_dim, d)?;
            let w_o = upload_weight(
                &session,
                stpk,
                &format!("model.layers.{l}.self_attn.o_proj.weight"),
                d,
                n_q * head_dim,
            )?;
            let b_o = upload_optional_vec(
                &session,
                stpk,
                &format!("model.layers.{l}.self_attn.o_proj.bias"),
                d,
            )?;
            let w_gate = upload_weight(
                &session,
                stpk,
                &format!("model.layers.{l}.mlp.gate_proj.weight"),
                inter,
                d,
            )?;
            let w_up = upload_weight(
                &session,
                stpk,
                &format!("model.layers.{l}.mlp.up_proj.weight"),
                inter,
                d,
            )?;
            let w_down = upload_weight(
                &session,
                stpk,
                &format!("model.layers.{l}.mlp.down_proj.weight"),
                d,
                inter,
            )?;

            layers.push(GpuLayer {
                input_norm,
                post_attn_norm,
                qkv,
                w_o,
                b_o,
                w_gate,
                w_up,
                w_down,
            });
            kv_k.push(session.alloc_bytes(kv_layer_bytes)?);
            kv_v.push(session.alloc_bytes(kv_layer_bytes)?);
        }

        let d_h = session.alloc_bytes(d * 4)?;
        let d_norm = session.alloc_bytes(d * 4)?;
        let d_fwht_d = session.alloc_bytes(d * 4)?;
        let d_fwht_i = session.alloc_bytes(inter * 4)?;
        let d_qkv = session.alloc_bytes((n_q + 2 * n_kv) * head_dim * 4)?;
        let d_attn = session.alloc_bytes(n_q * head_dim * 4)?;
        let d_o = session.alloc_bytes(d * 4)?;
        let d_gate = session.alloc_bytes(inter * 4)?;
        let d_up = session.alloc_bytes(inter * 4)?;
        let d_mlp = session.alloc_bytes(inter * 4)?;
        let d_logits = session.alloc_bytes(v * 4)?;
        let d_argmax_vals = session.alloc_bytes(64 * 4)?;
        let d_argmax_ids = session.alloc_bytes(64 * 4)?;
        let d_argmax = session.alloc_bytes(4)?;
        let d_step_meta = session.alloc_and_upload_u32(&[0u32, 0u32, 1u32, 0u32])?;
        let d_tok_ring = session.alloc_bytes(32 * 4)?;
        let h_meta = session.alloc_pinned_host(16, true)?;
        let h_argmax = session.alloc_pinned_host(16, false)?;
        let h_tok_ring = session.alloc_pinned_host(128, false)?;

        let mut st = Self {
            session,
            stream,
            _module: module,
            funcs,
            cfg,
            n_q: n_q as u32,
            n_kv: n_kv as u32,
            head_dim: head_dim as u32,
            inter: inter as u32,
            max_seq_len,
            embed,
            norm_f,
            lm_head,
            inv_freqs,
            layers,
            kv_k,
            kv_v,
            d_h,
            d_norm,
            d_fwht_d,
            d_fwht_i,
            d_qkv,
            d_attn,
            d_o,
            d_gate,
            d_up,
            d_mlp,
            d_logits,
            d_argmax_vals,
            d_argmax_ids,
            d_argmax,
            d_step_meta,
            d_tok_ring,
            h_meta,
            h_argmax,
            h_tok_ring,
            graph_prefill: None,
            graph_decode_logits: None,
            graph_decode_greedy: None,
            verify_scratch: None,
            cached_kv_tokens: Vec::new(),
        };

        // Pre-capture whole-step hardware CUDA Graphs (prefill, decode+logits, decode+greedy).
        st.stream.synchronize()?;
        let gp =
            CudaGraphExec::capture(&st.stream, |raw| st.record_step_indirect(raw, false, false))?;
        let gl =
            CudaGraphExec::capture(&st.stream, |raw| st.record_step_indirect(raw, true, false))?;
        let gg =
            CudaGraphExec::capture(&st.stream, |raw| st.record_step_indirect(raw, true, true))?;
        st.graph_prefill = Some(gp);
        st.graph_decode_logits = Some(gl);
        st.graph_decode_greedy = Some(gg);
        Ok(st)
    }

    fn launch_on(
        &self,
        raw_stream: CuStream,
        name: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
    ) -> Result<(), RuntimeError> {
        let &func = self.funcs.get(name).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("missing GPU LLM kernel `{name}`"))
        })?;
        // SAFETY: `func` belongs to `self._module` on `self.session` and `params` match kernel ABI.
        unsafe {
            self.session
                .launch_function_on_stream(func, grid, block, 0, raw_stream, params)
        }
    }

    fn launch_fwht128_on(
        &self,
        raw_stream: CuStream,
        in_ptr: CuDevicePtr,
        out_ptr: CuDevicePtr,
        n: u32,
    ) -> Result<(), RuntimeError> {
        let mut inp = in_ptr;
        let mut outp = out_ptr;
        let mut nu = n;
        let mut args: [*mut c_void; 3] = [
            (&mut inp as *mut CuDevicePtr).cast(),
            (&mut outp as *mut CuDevicePtr).cast(),
            (&mut nu as *mut u32).cast(),
        ];
        self.launch_on(
            raw_stream,
            "strata_rt_llm_fwht128_f32",
            (n / 128, 1, 1),
            (32, 1, 1),
            &mut args,
        )
    }

    fn launch_matvec_raw_on(
        &self,
        raw_stream: CuStream,
        x_ptr: CuDevicePtr,
        w: &GpuWeight,
        bias: Option<&DeviceBuffer>,
        y_ptr: CuDevicePtr,
    ) -> Result<(), RuntimeError> {
        let mut x = x_ptr;
        let mut b: CuDevicePtr = bias.map_or(0, DeviceBuffer::as_device_ptr);
        let mut y = y_ptr;
        match w {
            GpuWeight::Bf16 { buf, rows, cols } => {
                let mut wp = buf.as_device_ptr();
                let mut r = *rows;
                let mut c = *cols;
                let mut args: [*mut c_void; 6] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut wp as *mut CuDevicePtr).cast(),
                    (&mut b as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                if c.is_multiple_of(8) {
                    self.launch_on(
                        raw_stream,
                        "strata_rt_llm_matvec_bf16_v2",
                        (r.div_ceil(16), 1, 1),
                        (256, 1, 1),
                        &mut args,
                    )
                } else {
                    self.launch_on(
                        raw_stream,
                        "strata_rt_llm_matvec_bf16",
                        (r.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        &mut args,
                    )
                }
            }
            GpuWeight::F16 { buf, rows, cols } => {
                let mut wp = buf.as_device_ptr();
                let mut r = *rows;
                let mut c = *cols;
                let mut args: [*mut c_void; 6] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut wp as *mut CuDevicePtr).cast(),
                    (&mut b as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                if c.is_multiple_of(8) {
                    self.launch_on(
                        raw_stream,
                        "strata_rt_llm_matvec_f16_v2",
                        (r.div_ceil(16), 1, 1),
                        (256, 1, 1),
                        &mut args,
                    )
                } else {
                    self.launch_on(
                        raw_stream,
                        "strata_rt_llm_matvec_f16",
                        (r.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        &mut args,
                    )
                }
            }
            GpuWeight::F32 { buf, rows, cols } => {
                let mut wp = buf.as_device_ptr();
                let mut r = *rows;
                let mut c = *cols;
                let mut args: [*mut c_void; 6] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut wp as *mut CuDevicePtr).cast(),
                    (&mut b as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_matvec_f32",
                    (r.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
            GpuWeight::W4 {
                q, s, rows, cols, ..
            } => {
                let mut qp = q.as_device_ptr();
                let mut sp = s.as_device_ptr();
                let mut r = *rows;
                let mut c = *cols;
                let mut args: [*mut c_void; 7] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut qp as *mut CuDevicePtr).cast(),
                    (&mut sp as *mut CuDevicePtr).cast(),
                    (&mut b as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                if c.is_multiple_of(128) {
                    self.launch_on(
                        raw_stream,
                        "strata_rt_llm_matvec_w4_v2",
                        (r.div_ceil(16), 1, 1),
                        (256, 1, 1),
                        &mut args,
                    )
                } else {
                    self.launch_on(
                        raw_stream,
                        "strata_rt_llm_matvec_w4",
                        (r.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        &mut args,
                    )
                }
            }
            GpuWeight::W5 {
                q,
                hi,
                s,
                rows,
                cols,
                ..
            } => {
                let mut qp = q.as_device_ptr();
                let mut hp = hi.as_device_ptr();
                let mut sp = s.as_device_ptr();
                let mut r = *rows;
                let mut c = *cols;
                let mut args: [*mut c_void; 8] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut qp as *mut CuDevicePtr).cast(),
                    (&mut hp as *mut CuDevicePtr).cast(),
                    (&mut sp as *mut CuDevicePtr).cast(),
                    (&mut b as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                if c.is_multiple_of(128) {
                    self.launch_on(
                        raw_stream,
                        "strata_rt_llm_matvec_w5_v2",
                        (r.div_ceil(16), 1, 1),
                        (256, 1, 1),
                        &mut args,
                    )
                } else {
                    self.launch_on(
                        raw_stream,
                        "strata_rt_llm_matvec_w5",
                        (r.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        &mut args,
                    )
                }
            }
            GpuWeight::W8G32 { q, s, rows, cols } => {
                let mut qp = q.as_device_ptr();
                let mut sp = s.as_device_ptr();
                let mut r = *rows;
                let mut c = *cols;
                let mut args: [*mut c_void; 7] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut qp as *mut CuDevicePtr).cast(),
                    (&mut sp as *mut CuDevicePtr).cast(),
                    (&mut b as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_matvec_w8_g32",
                    (r.div_ceil(16), 1, 1),
                    (256, 1, 1),
                    &mut args,
                )
            }
            GpuWeight::W5G32Asym {
                q128,
                q64,
                rows,
                cols,
            } => {
                let mut q128p = q128.as_device_ptr();
                let mut q64p = q64.as_device_ptr();
                let mut r = *rows;
                let mut c = *cols;
                let mut args: [*mut c_void; 7] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut q128p as *mut CuDevicePtr).cast(),
                    (&mut q64p as *mut CuDevicePtr).cast(),
                    (&mut b as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_matvec_w5_g32_asym",
                    (r.div_ceil(16), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
            GpuWeight::W4G32Asym {
                q128,
                sm,
                rows,
                cols,
            } => {
                let mut q128p = q128.as_device_ptr();
                let mut smp = sm.as_device_ptr();
                let mut r = *rows;
                let mut c = *cols;
                let mut args: [*mut c_void; 7] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut q128p as *mut CuDevicePtr).cast(),
                    (&mut smp as *mut CuDevicePtr).cast(),
                    (&mut b as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_matvec_w4_g32_asym",
                    (r.div_ceil(16), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
        }
    }

    fn launch_gate_up_swiglu_on(
        &self,
        raw_stream: CuStream,
        x_ptr: CuDevicePtr,
        x_fwht_ptr: CuDevicePtr,
        w_gate: &GpuWeight,
        w_up: &GpuWeight,
        mlp_ptr: CuDevicePtr,
    ) -> Result<(), RuntimeError> {
        let mut y = mlp_ptr;
        match (w_gate, w_up) {
            (
                GpuWeight::Bf16 {
                    buf: ba,
                    rows: ra,
                    cols: ca,
                },
                GpuWeight::Bf16 { buf: bb, .. },
            ) if ca.is_multiple_of(8) => {
                let mut x = x_ptr;
                let mut wa = ba.as_device_ptr();
                let mut wb = bb.as_device_ptr();
                let mut r = *ra;
                let mut c = *ca;
                let mut args: [*mut c_void; 6] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut wa as *mut CuDevicePtr).cast(),
                    (&mut wb as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_gate_up_swiglu_bf16",
                    (r.div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut args,
                )
            }
            (
                GpuWeight::F16 {
                    buf: ba,
                    rows: ra,
                    cols: ca,
                },
                GpuWeight::F16 { buf: bb, .. },
            ) if ca.is_multiple_of(8) => {
                let mut x = x_ptr;
                let mut wa = ba.as_device_ptr();
                let mut wb = bb.as_device_ptr();
                let mut r = *ra;
                let mut c = *ca;
                let mut args: [*mut c_void; 6] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut wa as *mut CuDevicePtr).cast(),
                    (&mut wb as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_gate_up_swiglu_f16",
                    (r.div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut args,
                )
            }
            (
                GpuWeight::W4 {
                    q: qa,
                    s: sa,
                    rows: ra,
                    cols: ca,
                    fwht: fa,
                },
                GpuWeight::W4 {
                    q: qb,
                    s: sb,
                    fwht: fb,
                    ..
                },
            ) if ca.is_multiple_of(128) && fa == fb => {
                let mut x = if *fa { x_fwht_ptr } else { x_ptr };
                let mut qap = qa.as_device_ptr();
                let mut sap = sa.as_device_ptr();
                let mut qbp = qb.as_device_ptr();
                let mut sbp = sb.as_device_ptr();
                let mut r = *ra;
                let mut c = *ca;
                let mut args: [*mut c_void; 8] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut qap as *mut CuDevicePtr).cast(),
                    (&mut sap as *mut CuDevicePtr).cast(),
                    (&mut qbp as *mut CuDevicePtr).cast(),
                    (&mut sbp as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_gate_up_swiglu_w4",
                    (r.div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut args,
                )
            }
            (
                GpuWeight::W5 {
                    q: qa,
                    hi: hia,
                    s: sa,
                    rows: ra,
                    cols: ca,
                    fwht: fa,
                },
                GpuWeight::W5 {
                    q: qb,
                    hi: hib,
                    s: sb,
                    fwht: fb,
                    ..
                },
            ) if ca.is_multiple_of(128) && fa == fb => {
                let mut x = if *fa { x_fwht_ptr } else { x_ptr };
                let mut qap = qa.as_device_ptr();
                let mut hiap = hia.as_device_ptr();
                let mut sap = sa.as_device_ptr();
                let mut qbp = qb.as_device_ptr();
                let mut hibp = hib.as_device_ptr();
                let mut sbp = sb.as_device_ptr();
                let mut r = *ra;
                let mut c = *ca;
                let mut args: [*mut c_void; 10] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut qap as *mut CuDevicePtr).cast(),
                    (&mut hiap as *mut CuDevicePtr).cast(),
                    (&mut sap as *mut CuDevicePtr).cast(),
                    (&mut qbp as *mut CuDevicePtr).cast(),
                    (&mut hibp as *mut CuDevicePtr).cast(),
                    (&mut sbp as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_gate_up_swiglu_w5",
                    (r.div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut args,
                )
            }
            (
                GpuWeight::W8G32 {
                    q: qa,
                    s: sa,
                    rows: ra,
                    cols: ca,
                },
                GpuWeight::W8G32 { q: qb, s: sb, .. },
            ) if ca.is_multiple_of(32) => {
                let mut x = x_ptr;
                let mut qap = qa.as_device_ptr();
                let mut sap = sa.as_device_ptr();
                let mut qbp = qb.as_device_ptr();
                let mut sbp = sb.as_device_ptr();
                let mut r = *ra;
                let mut c = *ca;
                let mut args: [*mut c_void; 8] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut qap as *mut CuDevicePtr).cast(),
                    (&mut sap as *mut CuDevicePtr).cast(),
                    (&mut qbp as *mut CuDevicePtr).cast(),
                    (&mut sbp as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_gate_up_swiglu_w8_g32",
                    (r.div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut args,
                )
            }
            (
                GpuWeight::W5G32Asym {
                    q128: q128a,
                    q64: q64a,
                    rows: ra,
                    cols: ca,
                },
                GpuWeight::W5G32Asym {
                    q128: q128b,
                    q64: q64b,
                    ..
                },
            ) if ca.is_multiple_of(32) => {
                let mut x = x_ptr;
                let mut p128a = q128a.as_device_ptr();
                let mut p64a = q64a.as_device_ptr();
                let mut p128b = q128b.as_device_ptr();
                let mut p64b = q64b.as_device_ptr();
                let mut r = *ra;
                let mut c = *ca;
                let mut args: [*mut c_void; 8] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut p128a as *mut CuDevicePtr).cast(),
                    (&mut p64a as *mut CuDevicePtr).cast(),
                    (&mut p128b as *mut CuDevicePtr).cast(),
                    (&mut p64b as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_gate_up_swiglu_w5_g32_asym",
                    (r.div_ceil(8), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
            (
                GpuWeight::W4G32Asym {
                    q128: q128a,
                    sm: sma,
                    rows: ra,
                    cols: ca,
                },
                GpuWeight::W4G32Asym {
                    q128: q128b,
                    sm: smb,
                    ..
                },
            ) if ca.is_multiple_of(32) => {
                let mut x = x_ptr;
                let mut p128a = q128a.as_device_ptr();
                let mut psma = sma.as_device_ptr();
                let mut p128b = q128b.as_device_ptr();
                let mut psmb = smb.as_device_ptr();
                let mut r = *ra;
                let mut c = *ca;
                let mut args: [*mut c_void; 8] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut p128a as *mut CuDevicePtr).cast(),
                    (&mut psma as *mut CuDevicePtr).cast(),
                    (&mut p128b as *mut CuDevicePtr).cast(),
                    (&mut psmb as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_gate_up_swiglu_w4_g32_asym",
                    (r.div_ceil(8), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
            _ => {
                let gx = if w_gate.is_fwht() { x_fwht_ptr } else { x_ptr };
                let ux = if w_up.is_fwht() { x_fwht_ptr } else { x_ptr };
                let mut gate_ptr = self.d_gate.as_device_ptr();
                let mut up_ptr = self.d_up.as_device_ptr();
                self.launch_matvec_raw_on(raw_stream, gx, w_gate, None, gate_ptr)?;
                self.launch_matvec_raw_on(raw_stream, ux, w_up, None, up_ptr)?;
                let mut inter_u = self.inter;
                let mut swi_args: [*mut c_void; 4] = [
                    (&mut gate_ptr as *mut CuDevicePtr).cast(),
                    (&mut up_ptr as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut inter_u as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_swiglu_f32",
                    (inter_u.div_ceil(256), 1, 1),
                    (256, 1, 1),
                    &mut swi_args,
                )
            }
        }
    }

    fn launch_resid_rmsnorm_on(
        &self,
        raw_stream: CuStream,
        h_ptr: CuDevicePtr,
        delta_ptr: CuDevicePtr,
        w_ptr: CuDevicePtr,
        y_ptr: CuDevicePtr,
    ) -> Result<(), RuntimeError> {
        let mut hp = h_ptr;
        let mut dp = delta_ptr;
        let mut wp = w_ptr;
        let mut yp = y_ptr;
        let mut du = self.cfg.hidden_size as u32;
        let mut eps_v = self.cfg.rms_norm_eps.max(1e-12);
        let mut add_one = 0.0_f32;
        let mut args: [*mut c_void; 7] = [
            (&mut hp as *mut CuDevicePtr).cast(),
            (&mut dp as *mut CuDevicePtr).cast(),
            (&mut wp as *mut CuDevicePtr).cast(),
            (&mut yp as *mut CuDevicePtr).cast(),
            (&mut du as *mut u32).cast(),
            (&mut eps_v as *mut f32).cast(),
            (&mut add_one as *mut f32).cast(),
        ];
        self.launch_on(
            raw_stream,
            "strata_rt_llm_resid_rmsnorm_f32",
            (1, 1, 1),
            (256, 1, 1),
            &mut args,
        )
    }

    fn launch_argmax_2stage_on(
        &self,
        raw_stream: CuStream,
        logits_ptr: CuDevicePtr,
        out_id_ptr: CuDevicePtr,
        advance_meta: bool,
    ) -> Result<(), RuntimeError> {
        let mut lp = logits_ptr;
        let mut pv = self.d_argmax_vals.as_device_ptr();
        let mut pi = self.d_argmax_ids.as_device_ptr();
        let mut v = self.cfg.vocab_size as u32;
        let mut s1_args: [*mut c_void; 4] = [
            (&mut lp as *mut CuDevicePtr).cast(),
            (&mut pv as *mut CuDevicePtr).cast(),
            (&mut pi as *mut CuDevicePtr).cast(),
            (&mut v as *mut u32).cast(),
        ];
        self.launch_on(
            raw_stream,
            "strata_rt_llm_argmax_stage1",
            (64, 1, 1),
            (256, 1, 1),
            &mut s1_args,
        )?;
        let mut op = out_id_ptr;
        let mut mp: CuDevicePtr = if advance_meta {
            self.d_step_meta.as_device_ptr()
        } else {
            0
        };
        let mut rp: CuDevicePtr = self.d_tok_ring.as_device_ptr();
        let mut n64 = 64u32;
        let mut max_seq_u = self.max_seq_len as u32;
        let mut s2_args: [*mut c_void; 7] = [
            (&mut pv as *mut CuDevicePtr).cast(),
            (&mut pi as *mut CuDevicePtr).cast(),
            (&mut op as *mut CuDevicePtr).cast(),
            (&mut mp as *mut CuDevicePtr).cast(),
            (&mut rp as *mut CuDevicePtr).cast(),
            (&mut n64 as *mut u32).cast(),
            (&mut max_seq_u as *mut u32).cast(),
        ];
        self.launch_on(
            raw_stream,
            "strata_rt_llm_argmax_stage2",
            (1, 1, 1),
            (64, 1, 1),
            &mut s2_args,
        )
    }

    /// Record ONE complete transformer token step using indirect GPU `d_step_meta` for CUDA Graph capture!
    fn record_step_indirect(
        &self,
        raw_stream: CuStream,
        compute_logits: bool,
        include_argmax: bool,
    ) -> Result<(), RuntimeError> {
        self.record_step_indirect_ex(raw_stream, compute_logits, include_argmax, None)
    }

    fn record_step_indirect_ex(
        &self,
        raw_stream: CuStream,
        compute_logits: bool,
        include_argmax: bool,
        stop_after_q_rope_layer: Option<usize>,
    ) -> Result<(), RuntimeError> {
        let d = self.cfg.hidden_size as u32;
        let h_ptr = self.d_h.as_device_ptr();
        let norm_ptr = self.d_norm.as_device_ptr();
        let fwht_d_ptr = self.d_fwht_d.as_device_ptr();
        let fwht_i_ptr = self.d_fwht_i.as_device_ptr();
        let q_bytes = u64::from(self.n_q * self.head_dim) * 4;
        let kv_bytes = u64::from(self.n_kv * self.head_dim) * 4;
        let mut q_ptr = self.d_qkv.as_device_ptr();
        let mut k_ptr = q_ptr + q_bytes;
        let mut v_ptr = k_ptr + kv_bytes;
        let mut attn_ptr = self.d_attn.as_device_ptr();
        let o_ptr = self.d_o.as_device_ptr();
        let mlp_ptr = self.d_mlp.as_device_ptr();
        let mut inv_f_ptr = self.inv_freqs.as_device_ptr();
        let mut meta_ptr = self.d_step_meta.as_device_ptr();

        // 0. Indirect embedding lookup
        match &self.embed {
            GpuEmbed::Dense { buf, fmt, rows, .. } => {
                let mut emb_ptr = buf.as_device_ptr();
                let mut h_p = h_ptr;
                let mut d_u = d;
                let mut vocab_u = *rows;
                let mut fmt_u = *fmt;
                let mut emb_scale = 1.0_f32;
                let mut emb_args: [*mut c_void; 7] = [
                    (&mut emb_ptr as *mut CuDevicePtr).cast(),
                    (&mut h_p as *mut CuDevicePtr).cast(),
                    (&mut meta_ptr as *mut CuDevicePtr).cast(),
                    (&mut d_u as *mut u32).cast(),
                    (&mut vocab_u as *mut u32).cast(),
                    (&mut fmt_u as *mut u32).cast(),
                    (&mut emb_scale as *mut f32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_embed_row_indirect",
                    (d.div_ceil(256), 1, 1),
                    (256, 1, 1),
                    &mut emb_args,
                )?;
            }
            GpuEmbed::W8G32 { q, s, rows, .. } => {
                let mut qp = q.as_device_ptr();
                let mut sp = s.as_device_ptr();
                let mut h_p = h_ptr;
                let mut d_u = d;
                let mut vocab_u = *rows;
                let mut emb_args: [*mut c_void; 6] = [
                    (&mut qp as *mut CuDevicePtr).cast(),
                    (&mut sp as *mut CuDevicePtr).cast(),
                    (&mut h_p as *mut CuDevicePtr).cast(),
                    (&mut meta_ptr as *mut CuDevicePtr).cast(),
                    (&mut d_u as *mut u32).cast(),
                    (&mut vocab_u as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_embed_row_w8_g32_indirect",
                    (d.div_ceil(256), 1, 1),
                    (256, 1, 1),
                    &mut emb_args,
                )?;
            }
        }

        let mut max_seq_u = self.max_seq_len as u32;
        let mut n_q = self.n_q;
        let mut n_kv = self.n_kv;
        let mut hd = self.head_dim;
        let mut attn_scale = 1.0_f32 / (self.head_dim as f32).sqrt();
        let nl = self.layers.len();

        // Layer 0 input RMSNorm (delta = 0)
        if let Some(first) = self.layers.first() {
            self.launch_resid_rmsnorm_on(
                raw_stream,
                h_ptr,
                0,
                first.input_norm.as_device_ptr(),
                norm_ptr,
            )?;
        }

        for (l, layer) in self.layers.iter().enumerate() {
            match &layer.qkv {
                GpuQkv::Fused { w_qkv, b_qkv, .. } => {
                    // Single fused Q+K+V matvec writing directly into contiguous `d_qkv`!
                    self.launch_matvec_raw_on(raw_stream, norm_ptr, w_qkv, b_qkv.as_ref(), q_ptr)?;
                }
                GpuQkv::Separate(sep) => {
                    let GpuQkvSeparate {
                        w_q,
                        w_k,
                        w_v,
                        b_q,
                        b_k,
                        b_v,
                    } = sep.as_ref();
                    if w_q.is_fwht() || w_k.is_fwht() || w_v.is_fwht() {
                        self.launch_fwht128_on(raw_stream, norm_ptr, fwht_d_ptr, d)?;
                    }
                    let xq = if w_q.is_fwht() { fwht_d_ptr } else { norm_ptr };
                    let xk = if w_k.is_fwht() { fwht_d_ptr } else { norm_ptr };
                    let xv = if w_v.is_fwht() { fwht_d_ptr } else { norm_ptr };
                    self.launch_matvec_raw_on(raw_stream, xq, w_q, b_q.as_ref(), q_ptr)?;
                    self.launch_matvec_raw_on(raw_stream, xk, w_k, b_k.as_ref(), k_ptr)?;
                    self.launch_matvec_raw_on(raw_stream, xv, w_v, b_v.as_ref(), v_ptr)?;
                }
            }

            // Fused 1-warp Zero-Barrier RoPE + KV Append + Causal GQA Decode (for hd <= 128)!
            let mut kv_k_ptr = self.kv_k[l].as_device_ptr();
            let mut kv_v_ptr = self.kv_v[l].as_device_ptr();
            if stop_after_q_rope_layer == Some(l) {
                let mut rope_args: [*mut c_void; 11] = [
                    (&mut q_ptr as *mut CuDevicePtr).cast(),
                    (&mut k_ptr as *mut CuDevicePtr).cast(),
                    (&mut v_ptr as *mut CuDevicePtr).cast(),
                    (&mut inv_f_ptr as *mut CuDevicePtr).cast(),
                    (&mut kv_k_ptr as *mut CuDevicePtr).cast(),
                    (&mut kv_v_ptr as *mut CuDevicePtr).cast(),
                    (&mut meta_ptr as *mut CuDevicePtr).cast(),
                    (&mut max_seq_u as *mut u32).cast(),
                    (&mut n_q as *mut u32).cast(),
                    (&mut n_kv as *mut u32).cast(),
                    (&mut hd as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_rope_kv_append_indirect",
                    (n_q + n_kv, 1, 1),
                    (128, 1, 1),
                    &mut rope_args,
                )?;
                return Ok(());
            }
            if hd <= 128 && hd.is_multiple_of(2) {
                let mut fgqa_args: [*mut c_void; 13] = [
                    (&mut q_ptr as *mut CuDevicePtr).cast(),
                    (&mut k_ptr as *mut CuDevicePtr).cast(),
                    (&mut v_ptr as *mut CuDevicePtr).cast(),
                    (&mut inv_f_ptr as *mut CuDevicePtr).cast(),
                    (&mut kv_k_ptr as *mut CuDevicePtr).cast(),
                    (&mut kv_v_ptr as *mut CuDevicePtr).cast(),
                    (&mut attn_ptr as *mut CuDevicePtr).cast(),
                    (&mut meta_ptr as *mut CuDevicePtr).cast(),
                    (&mut max_seq_u as *mut u32).cast(),
                    (&mut n_q as *mut u32).cast(),
                    (&mut n_kv as *mut u32).cast(),
                    (&mut hd as *mut u32).cast(),
                    (&mut attn_scale as *mut f32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_rope_kv_gqa_fused_indirect",
                    (n_q, 1, 1),
                    (128, 1, 1),
                    &mut fgqa_args,
                )?;
            } else {
                let mut rope_args: [*mut c_void; 11] = [
                    (&mut q_ptr as *mut CuDevicePtr).cast(),
                    (&mut k_ptr as *mut CuDevicePtr).cast(),
                    (&mut v_ptr as *mut CuDevicePtr).cast(),
                    (&mut inv_f_ptr as *mut CuDevicePtr).cast(),
                    (&mut kv_k_ptr as *mut CuDevicePtr).cast(),
                    (&mut kv_v_ptr as *mut CuDevicePtr).cast(),
                    (&mut meta_ptr as *mut CuDevicePtr).cast(),
                    (&mut max_seq_u as *mut u32).cast(),
                    (&mut n_q as *mut u32).cast(),
                    (&mut n_kv as *mut u32).cast(),
                    (&mut hd as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_rope_kv_append_indirect",
                    (n_q + n_kv, 1, 1),
                    (128, 1, 1),
                    &mut rope_args,
                )?;
                let mut gqa_args: [*mut c_void; 9] = [
                    (&mut q_ptr as *mut CuDevicePtr).cast(),
                    (&mut kv_k_ptr as *mut CuDevicePtr).cast(),
                    (&mut kv_v_ptr as *mut CuDevicePtr).cast(),
                    (&mut attn_ptr as *mut CuDevicePtr).cast(),
                    (&mut meta_ptr as *mut CuDevicePtr).cast(),
                    (&mut n_q as *mut u32).cast(),
                    (&mut n_kv as *mut u32).cast(),
                    (&mut hd as *mut u32).cast(),
                    (&mut attn_scale as *mut f32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_gqa_decode_indirect",
                    (n_q, 1, 1),
                    (128, 1, 1),
                    &mut gqa_args,
                )?;
            }

            // Output projection -> fused ResidAdd + post_attn RMSNorm!
            let xo = if layer.w_o.is_fwht() {
                self.launch_fwht128_on(raw_stream, attn_ptr, fwht_d_ptr, n_q * hd)?;
                fwht_d_ptr
            } else {
                attn_ptr
            };
            self.launch_matvec_raw_on(raw_stream, xo, &layer.w_o, layer.b_o.as_ref(), o_ptr)?;
            self.launch_resid_rmsnorm_on(
                raw_stream,
                h_ptr,
                o_ptr,
                layer.post_attn_norm.as_device_ptr(),
                norm_ptr,
            )?;

            // Fused Gate+Up SwiGLU (single pass over `norm_ptr` -> `mlp_ptr`)!
            if layer.w_gate.is_fwht() || layer.w_up.is_fwht() {
                self.launch_fwht128_on(raw_stream, norm_ptr, fwht_d_ptr, d)?;
            }
            self.launch_gate_up_swiglu_on(
                raw_stream,
                norm_ptr,
                fwht_d_ptr,
                &layer.w_gate,
                &layer.w_up,
                mlp_ptr,
            )?;

            // Down projection -> fused ResidAdd + NEXT layer input_norm (or final norm_f)!
            let xd = if layer.w_down.is_fwht() {
                self.launch_fwht128_on(raw_stream, mlp_ptr, fwht_i_ptr, self.inter)?;
                fwht_i_ptr
            } else {
                mlp_ptr
            };
            self.launch_matvec_raw_on(raw_stream, xd, &layer.w_down, None, o_ptr)?;

            if l + 1 < nl {
                self.launch_resid_rmsnorm_on(
                    raw_stream,
                    h_ptr,
                    o_ptr,
                    self.layers[l + 1].input_norm.as_device_ptr(),
                    norm_ptr,
                )?;
            } else if compute_logits {
                self.launch_resid_rmsnorm_on(
                    raw_stream,
                    h_ptr,
                    o_ptr,
                    self.norm_f.as_device_ptr(),
                    norm_ptr,
                )?;
            }
        }

        if compute_logits {
            let logits_ptr = self.d_logits.as_device_ptr();
            match &self.lm_head {
                GpuLmHead::Own(w) => {
                    let xl = if w.is_fwht() {
                        self.launch_fwht128_on(raw_stream, norm_ptr, fwht_d_ptr, d)?;
                        fwht_d_ptr
                    } else {
                        norm_ptr
                    };
                    self.launch_matvec_raw_on(raw_stream, xl, w, None, logits_ptr)?;
                }
                GpuLmHead::TiedToEmbed => match &self.embed {
                    GpuEmbed::Dense {
                        buf,
                        fmt,
                        rows,
                        cols,
                    } => {
                        let mut x = norm_ptr;
                        let mut wp = buf.as_device_ptr();
                        let mut b: CuDevicePtr = 0;
                        let mut y = logits_ptr;
                        let mut r = *rows;
                        let mut c = *cols;
                        let mut args: [*mut c_void; 6] = [
                            (&mut x as *mut CuDevicePtr).cast(),
                            (&mut wp as *mut CuDevicePtr).cast(),
                            (&mut b as *mut CuDevicePtr).cast(),
                            (&mut y as *mut CuDevicePtr).cast(),
                            (&mut r as *mut u32).cast(),
                            (&mut c as *mut u32).cast(),
                        ];
                        let (kname, grid_x, block_x) = match *fmt {
                            0 => ("strata_rt_llm_matvec_f32", r.div_ceil(4), 128),
                            1 if c.is_multiple_of(8) => {
                                ("strata_rt_llm_matvec_f16_v2", r.div_ceil(16), 256)
                            }
                            1 => ("strata_rt_llm_matvec_f16", r.div_ceil(4), 128),
                            _ if c.is_multiple_of(8) => {
                                ("strata_rt_llm_matvec_bf16_v2", r.div_ceil(16), 256)
                            }
                            _ => ("strata_rt_llm_matvec_bf16", r.div_ceil(4), 128),
                        };
                        self.launch_on(
                            raw_stream,
                            kname,
                            (grid_x, 1, 1),
                            (block_x, 1, 1),
                            &mut args,
                        )?;
                    }
                    GpuEmbed::W8G32 { q, s, rows, cols } => {
                        let mut x = norm_ptr;
                        let mut qp = q.as_device_ptr();
                        let mut sp = s.as_device_ptr();
                        let mut b: CuDevicePtr = 0;
                        let mut y = logits_ptr;
                        let mut r = *rows;
                        let mut c = *cols;
                        let mut args: [*mut c_void; 7] = [
                            (&mut x as *mut CuDevicePtr).cast(),
                            (&mut qp as *mut CuDevicePtr).cast(),
                            (&mut sp as *mut CuDevicePtr).cast(),
                            (&mut b as *mut CuDevicePtr).cast(),
                            (&mut y as *mut CuDevicePtr).cast(),
                            (&mut r as *mut u32).cast(),
                            (&mut c as *mut u32).cast(),
                        ];
                        self.launch_on(
                            raw_stream,
                            "strata_rt_llm_matvec_w8_g32",
                            (r.div_ceil(16), 1, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }
                },
            }
            if include_argmax {
                self.launch_argmax_2stage_on(
                    raw_stream,
                    logits_ptr,
                    self.d_argmax.as_device_ptr(),
                    true,
                )?;
            }
        }
        Ok(())
    }

    fn upload_step_meta_async(&mut self, tok: u32, pos: usize) -> Result<(), RuntimeError> {
        let pos_u = (pos % self.max_seq_len) as u32;
        let seq_len_u = (pos + 1).min(self.max_seq_len) as u32;
        let mut buf = [0u8; 16];
        buf[0..4].copy_from_slice(&tok.to_le_bytes());
        buf[4..8].copy_from_slice(&pos_u.to_le_bytes());
        buf[8..12].copy_from_slice(&seq_len_u.to_le_bytes());
        buf[12..16].copy_from_slice(&0u32.to_le_bytes());
        self.h_meta.write_bytes(&buf)?;
        // SAFETY: `d_step_meta` is 16 bytes valid on GPU; caller syncs `self.stream` before overwriting `h_meta`.
        unsafe {
            self.h_meta.copy_to_device_async(
                self.d_step_meta.as_device_ptr(),
                16,
                self.stream.raw(),
            )
        }
    }

    /// Execute ONE token via the captured hardware CUDA Graph (`1` launch for ALL layers!).
    fn step_graph_prefill(&mut self, tok: u32, pos: usize) -> Result<(), RuntimeError> {
        self.upload_step_meta_async(tok, pos)?;
        let g = self.graph_prefill.as_ref().ok_or_else(|| {
            RuntimeError::InvalidArgument("prefill CUDA graph not initialized".to_owned())
        })?;
        g.launch(&self.stream)?;
        // Sync after each indirect H2D meta write before next `h_meta` overwrite (prefill only).
        self.stream.synchronize()
    }

    fn step_graph_logits(&mut self, tok: u32, pos: usize) -> Result<(), RuntimeError> {
        self.upload_step_meta_async(tok, pos)?;
        let g = self.graph_decode_logits.as_ref().ok_or_else(|| {
            RuntimeError::InvalidArgument("logits CUDA graph not initialized".to_owned())
        })?;
        g.launch(&self.stream)?;
        self.stream.synchronize()
    }

    fn step_graph_greedy(&mut self, tok: u32, pos: usize) -> Result<u32, RuntimeError> {
        self.upload_step_meta_async(tok, pos)?;
        let g = self.graph_decode_greedy.as_ref().ok_or_else(|| {
            RuntimeError::InvalidArgument("greedy CUDA graph not initialized".to_owned())
        })?;
        g.launch(&self.stream)?;
        // SAFETY: `d_argmax` is 4 bytes valid on GPU; we synchronize `self.stream` before reading `h_argmax`.
        unsafe {
            self.h_argmax.copy_from_device_async(
                self.d_argmax.as_device_ptr(),
                4,
                self.stream.raw(),
            )?;
        }
        self.stream.synchronize()?;
        let b = self.h_argmax.as_bytes();
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn ensure_verify_scratch(&mut self) -> Result<(), RuntimeError> {
        if self.verify_scratch.is_some() {
            return Ok(());
        }
        let m = 16usize;
        let d = self.cfg.hidden_size;
        let inter = self.inter as usize;
        let qd = (self.n_q * self.head_dim) as usize;
        let kvd = (self.n_kv * self.head_dim) as usize;
        let v = self.cfg.vocab_size;
        let s = &self.session;
        self.verify_scratch = Some(VerifyBatchScratch {
            max_m: m,
            d_h: s.alloc_bytes(m * d * 4)?,
            d_norm: s.alloc_bytes(m * d * 4)?,
            d_fwht_d: s.alloc_bytes(m * d * 4)?,
            d_fwht_i: s.alloc_bytes(m * inter * 4)?,
            d_q: s.alloc_bytes(m * qd * 4)?,
            d_k: s.alloc_bytes(m * kvd * 4)?,
            d_v: s.alloc_bytes(m * kvd * 4)?,
            d_attn: s.alloc_bytes(m * qd * 4)?,
            d_o: s.alloc_bytes(m * d * 4)?,
            d_gate: s.alloc_bytes(m * inter * 4)?,
            d_up: s.alloc_bytes(m * inter * 4)?,
            d_mlp: s.alloc_bytes(m * inter * 4)?,
            d_logits: s.alloc_bytes(m * v * 4)?,
            d_verify_meta: s.alloc_bytes(68)?,
            h_verify_meta: s.alloc_pinned_host(68, false)?,
            verify_graphs: HashMap::new(),
        });
        Ok(())
    }

    fn launch_smallm_weight_on(
        &self,
        raw_stream: CuStream,
        x_ptr: CuDevicePtr,
        w: &GpuWeight,
        bias: Option<&DeviceBuffer>,
        y_ptr: CuDevicePtr,
        m: u32,
    ) -> Result<(), RuntimeError> {
        let mut x = x_ptr;
        let mut b: CuDevicePtr = bias.map_or(0, DeviceBuffer::as_device_ptr);
        let mut y = y_ptr;
        let mut mu = m;
        match w {
            GpuWeight::Bf16 { buf, rows, cols } if cols.is_multiple_of(8) => {
                let mut wp = buf.as_device_ptr();
                let mut r = *rows;
                let mut c = *cols;
                let mut args: [*mut c_void; 7] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut wp as *mut CuDevicePtr).cast(),
                    (&mut b as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut mu as *mut u32).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_gemm_smallm_bf16",
                    (r.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
            GpuWeight::W4 {
                q, s, rows, cols, ..
            } if cols.is_multiple_of(128) => {
                let mut qp = q.as_device_ptr();
                let mut sp = s.as_device_ptr();
                let mut r = *rows;
                let mut c = *cols;
                let mut args: [*mut c_void; 8] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut qp as *mut CuDevicePtr).cast(),
                    (&mut sp as *mut CuDevicePtr).cast(),
                    (&mut b as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut mu as *mut u32).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_gemm_smallm_w4",
                    (r.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
            GpuWeight::W5 {
                q,
                hi,
                s,
                rows,
                cols,
                ..
            } if cols.is_multiple_of(128) => {
                let mut qp = q.as_device_ptr();
                let mut hp = hi.as_device_ptr();
                let mut sp = s.as_device_ptr();
                let mut r = *rows;
                let mut c = *cols;
                let mut args: [*mut c_void; 9] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut qp as *mut CuDevicePtr).cast(),
                    (&mut hp as *mut CuDevicePtr).cast(),
                    (&mut sp as *mut CuDevicePtr).cast(),
                    (&mut b as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut mu as *mut u32).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_gemm_smallm_w5",
                    (r.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
            GpuWeight::W8G32 { q, s, rows, cols } if cols.is_multiple_of(32) => {
                let mut qp = q.as_device_ptr();
                let mut sp = s.as_device_ptr();
                let mut r = *rows;
                let mut c = *cols;
                let mut args: [*mut c_void; 8] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut qp as *mut CuDevicePtr).cast(),
                    (&mut sp as *mut CuDevicePtr).cast(),
                    (&mut b as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut mu as *mut u32).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_gemm_smallm_w8_g32",
                    (r.div_ceil(16), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
            GpuWeight::W5G32Asym {
                q128,
                q64,
                rows,
                cols,
            } if cols.is_multiple_of(32) => {
                let mut p128 = q128.as_device_ptr();
                let mut p64 = q64.as_device_ptr();
                let mut r = *rows;
                let mut c = *cols;
                let mut args: [*mut c_void; 8] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut p128 as *mut CuDevicePtr).cast(),
                    (&mut p64 as *mut CuDevicePtr).cast(),
                    (&mut b as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut mu as *mut u32).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_gemm_smallm_w5_g32_asym",
                    (r.div_ceil(16), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
            GpuWeight::W4G32Asym {
                q128,
                sm,
                rows,
                cols,
            } if cols.is_multiple_of(32) => {
                let mut p128 = q128.as_device_ptr();
                let mut psm = sm.as_device_ptr();
                let mut r = *rows;
                let mut c = *cols;
                let mut args: [*mut c_void; 8] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut p128 as *mut CuDevicePtr).cast(),
                    (&mut psm as *mut CuDevicePtr).cast(),
                    (&mut b as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut mu as *mut u32).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_gemm_smallm_w4_g32_asym",
                    (r.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
            _ => {
                // Clean exact per-token fallback for F16/F32/unaligned weights.
                let cols_b = u64::from(w.cols()) * 4;
                let rows_b = u64::from(w.rows()) * 4;
                for mi in 0..u64::from(m) {
                    self.launch_matvec_raw_on(
                        raw_stream,
                        x_ptr + mi * cols_b,
                        w,
                        bias,
                        y_ptr + mi * rows_b,
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Record the ENTIRE `M`-token (`1 <= M <= 16`) causal forward + optional LM head & argmax
    /// using strictly indirect GPU pointers (`d_verify_meta`) so `CudaGraphExec::capture` turns
    /// all 28 layers into **1 single `cuGraphLaunch`** (eliminating 100% of WDDM launch latency!).
    fn record_verify_batch_indirect(
        &self,
        raw_stream: CuStream,
        m: usize,
        compute_logits_all: bool,
    ) -> Result<(), RuntimeError> {
        let sc = self
            .verify_scratch
            .as_ref()
            .ok_or_else(|| RuntimeError::InvalidArgument("verify scratch missing".to_owned()))?;
        let _ = sc.max_m;
        let d = self.cfg.hidden_size as u32;
        let inter = self.inter;
        let qd = self.n_q * self.head_dim;
        let mu = m as u32;

        let h_base = sc.d_h.as_device_ptr();
        let norm_base = sc.d_norm.as_device_ptr();
        let fwht_d_base = sc.d_fwht_d.as_device_ptr();
        let fwht_i_base = sc.d_fwht_i.as_device_ptr();
        let q_base = sc.d_q.as_device_ptr();
        let k_base = sc.d_k.as_device_ptr();
        let v_base = sc.d_v.as_device_ptr();
        let attn_base = sc.d_attn.as_device_ptr();
        let o_base = sc.d_o.as_device_ptr();
        let gate_base = sc.d_gate.as_device_ptr();
        let up_base = sc.d_up.as_device_ptr();
        let mlp_base = sc.d_mlp.as_device_ptr();
        let logits_base = sc.d_logits.as_device_ptr();
        let mut vmeta_ptr = sc.d_verify_meta.as_device_ptr();
        let mut rope_meta_ptr = vmeta_ptr + 60; // `[rope_meta_ptr + 4] == d_verify_meta[16] == start_pos`

        // 0. Batched indirect embedding (`grid = (d.div_ceil(256), M, 1)` -> 1 launch!)
        let mut vocab_rows = self.embed.rows();
        let mut d_u = d;
        match &self.embed {
            GpuEmbed::Dense { buf, fmt, .. } => {
                let mut emb_ptr = buf.as_device_ptr();
                let mut dst = h_base;
                let mut fmt_u = *fmt;
                let mut emb_scale = 1.0_f32;
                let mut args: [*mut c_void; 7] = [
                    (&mut emb_ptr as *mut CuDevicePtr).cast(),
                    (&mut dst as *mut CuDevicePtr).cast(),
                    (&mut vmeta_ptr as *mut CuDevicePtr).cast(),
                    (&mut d_u as *mut u32).cast(),
                    (&mut vocab_rows as *mut u32).cast(),
                    (&mut fmt_u as *mut u32).cast(),
                    (&mut emb_scale as *mut f32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_embed_row_indirect",
                    (d.div_ceil(256), mu, 1),
                    (256, 1, 1),
                    &mut args,
                )?;
            }
            GpuEmbed::W8G32 { q, s, .. } => {
                let mut qp = q.as_device_ptr();
                let mut sp = s.as_device_ptr();
                let mut dst = h_base;
                let mut args: [*mut c_void; 6] = [
                    (&mut qp as *mut CuDevicePtr).cast(),
                    (&mut sp as *mut CuDevicePtr).cast(),
                    (&mut dst as *mut CuDevicePtr).cast(),
                    (&mut vmeta_ptr as *mut CuDevicePtr).cast(),
                    (&mut d_u as *mut u32).cast(),
                    (&mut vocab_rows as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_embed_row_w8_g32_indirect",
                    (d.div_ceil(256), mu, 1),
                    (256, 1, 1),
                    &mut args,
                )?;
            }
        }

        let mut inv_f_ptr = self.inv_freqs.as_device_ptr();
        let mut n_q = self.n_q;
        let mut n_kv = self.n_kv;
        let mut hd = self.head_dim;
        let mut max_seq_u = self.max_seq_len as u32;
        let mut attn_scale = 1.0_f32 / (self.head_dim as f32).sqrt();
        let mut eps_v = self.cfg.rms_norm_eps.max(1e-12);
        let mut add_one = 0.0_f32;
        let nl = self.layers.len();

        for (l, layer) in self.layers.iter().enumerate() {
            // 1. Batched Pre-attn RMSNorm (`grid = (1, M, 1)` -> 1 launch!)
            let mut hp = h_base;
            let mut dp: CuDevicePtr = 0;
            let mut wp = layer.input_norm.as_device_ptr();
            let mut yp = norm_base;
            let mut rn_args: [*mut c_void; 7] = [
                (&mut hp as *mut CuDevicePtr).cast(),
                (&mut dp as *mut CuDevicePtr).cast(),
                (&mut wp as *mut CuDevicePtr).cast(),
                (&mut yp as *mut CuDevicePtr).cast(),
                (&mut d_u as *mut u32).cast(),
                (&mut eps_v as *mut f32).cast(),
                (&mut add_one as *mut f32).cast(),
            ];
            self.launch_on(
                raw_stream,
                "strata_rt_llm_resid_rmsnorm_f32",
                (1, mu, 1),
                (256, 1, 1),
                &mut rn_args,
            )?;

            // 2. QKV projections
            match &layer.qkv {
                GpuQkv::Fused {
                    w_qkv,
                    b_qkv,
                    q_rows,
                    kv_rows,
                } => {
                    let b_base = b_qkv.as_ref().map_or(0, DeviceBuffer::as_device_ptr);
                    let bq_p = b_base;
                    let bk_p = if b_base == 0 {
                        0
                    } else {
                        b_base + u64::from(*q_rows) * 4
                    };
                    let bv_p = if b_base == 0 {
                        0
                    } else {
                        b_base + u64::from(*q_rows + *kv_rows) * 4
                    };
                    self.launch_smallm_row_slice_on(
                        raw_stream, norm_base, w_qkv, 0, *q_rows, bq_p, q_base, mu,
                    )?;
                    self.launch_smallm_row_slice_on(
                        raw_stream, norm_base, w_qkv, *q_rows, *kv_rows, bk_p, k_base, mu,
                    )?;
                    self.launch_smallm_row_slice_on(
                        raw_stream,
                        norm_base,
                        w_qkv,
                        *q_rows + *kv_rows,
                        *kv_rows,
                        bv_p,
                        v_base,
                        mu,
                    )?;
                }
                GpuQkv::Separate(sep) => {
                    let GpuQkvSeparate {
                        w_q,
                        w_k,
                        w_v,
                        b_q,
                        b_k,
                        b_v,
                    } = sep.as_ref();
                    if w_q.is_fwht() || w_k.is_fwht() || w_v.is_fwht() {
                        self.launch_fwht128_on(raw_stream, norm_base, fwht_d_base, mu * d)?;
                    }
                    let xq = if w_q.is_fwht() {
                        fwht_d_base
                    } else {
                        norm_base
                    };
                    let xk = if w_k.is_fwht() {
                        fwht_d_base
                    } else {
                        norm_base
                    };
                    let xv = if w_v.is_fwht() {
                        fwht_d_base
                    } else {
                        norm_base
                    };
                    self.launch_smallm_weight_on(raw_stream, xq, w_q, b_q.as_ref(), q_base, mu)?;
                    self.launch_smallm_weight_on(raw_stream, xk, w_k, b_k.as_ref(), k_base, mu)?;
                    self.launch_smallm_weight_on(raw_stream, xv, w_v, b_v.as_ref(), v_base, mu)?;
                }
            }

            // 3. Batched Indirect RoPE + KV Append (`grid = (n_q + n_kv, M, 1)` -> 1 launch!)
            let mut kv_k_ptr = self.kv_k[l].as_device_ptr();
            let mut kv_v_ptr = self.kv_v[l].as_device_ptr();
            let mut qp = q_base;
            let mut kp = k_base;
            let mut vp = v_base;
            let mut r_args: [*mut c_void; 11] = [
                (&mut qp as *mut CuDevicePtr).cast(),
                (&mut kp as *mut CuDevicePtr).cast(),
                (&mut vp as *mut CuDevicePtr).cast(),
                (&mut inv_f_ptr as *mut CuDevicePtr).cast(),
                (&mut kv_k_ptr as *mut CuDevicePtr).cast(),
                (&mut kv_v_ptr as *mut CuDevicePtr).cast(),
                (&mut rope_meta_ptr as *mut CuDevicePtr).cast(),
                (&mut max_seq_u as *mut u32).cast(),
                (&mut n_q as *mut u32).cast(),
                (&mut n_kv as *mut u32).cast(),
                (&mut hd as *mut u32).cast(),
            ];
            self.launch_on(
                raw_stream,
                "strata_rt_llm_rope_kv_append_indirect",
                (n_q + n_kv, mu, 1),
                (128, 1, 1),
                &mut r_args,
            )?;

            // 4. Batched Indirect Causal Multi-Token GQA Attention (`grid = (n_q, M, 1)`)
            let mut qb = q_base;
            let mut ab = attn_base;
            let mut g_args: [*mut c_void; 9] = [
                (&mut qb as *mut CuDevicePtr).cast(),
                (&mut kv_k_ptr as *mut CuDevicePtr).cast(),
                (&mut kv_v_ptr as *mut CuDevicePtr).cast(),
                (&mut ab as *mut CuDevicePtr).cast(),
                (&mut vmeta_ptr as *mut CuDevicePtr).cast(),
                (&mut n_q as *mut u32).cast(),
                (&mut n_kv as *mut u32).cast(),
                (&mut hd as *mut u32).cast(),
                (&mut attn_scale as *mut f32).cast(),
            ];
            self.launch_on(
                raw_stream,
                "strata_rt_llm_gqa_verify_causal_indirect_f32",
                (n_q, mu, 1),
                (128, 1, 1),
                &mut g_args,
            )?;

            // 5. Batched O projection + Batched Fused ResidAdd + post_attn RMSNorm (`1` launch!)
            let xo = if layer.w_o.is_fwht() {
                self.launch_fwht128_on(raw_stream, attn_base, fwht_d_base, mu * qd)?;
                fwht_d_base
            } else {
                attn_base
            };
            self.launch_smallm_weight_on(
                raw_stream,
                xo,
                &layer.w_o,
                layer.b_o.as_ref(),
                o_base,
                mu,
            )?;
            let mut hp2 = h_base;
            let mut dp2 = o_base;
            let mut wp2 = layer.post_attn_norm.as_device_ptr();
            let mut yp2 = norm_base;
            let mut rn2_args: [*mut c_void; 7] = [
                (&mut hp2 as *mut CuDevicePtr).cast(),
                (&mut dp2 as *mut CuDevicePtr).cast(),
                (&mut wp2 as *mut CuDevicePtr).cast(),
                (&mut yp2 as *mut CuDevicePtr).cast(),
                (&mut d_u as *mut u32).cast(),
                (&mut eps_v as *mut f32).cast(),
                (&mut add_one as *mut f32).cast(),
            ];
            self.launch_on(
                raw_stream,
                "strata_rt_llm_resid_rmsnorm_f32",
                (1, mu, 1),
                (256, 1, 1),
                &mut rn2_args,
            )?;

            // 6. Batched Gate + Up + SwiGLU + Down + ResidAdd
            if layer.w_gate.is_fwht() || layer.w_up.is_fwht() {
                self.launch_fwht128_on(raw_stream, norm_base, fwht_d_base, mu * d)?;
            }
            let xg = if layer.w_gate.is_fwht() {
                fwht_d_base
            } else {
                norm_base
            };
            let xu = if layer.w_up.is_fwht() {
                fwht_d_base
            } else {
                norm_base
            };
            self.launch_smallm_weight_on(raw_stream, xg, &layer.w_gate, None, gate_base, mu)?;
            self.launch_smallm_weight_on(raw_stream, xu, &layer.w_up, None, up_base, mu)?;
            let mut gb = gate_base;
            let mut ub = up_base;
            let mut mb = mlp_base;
            let mut tot_i = mu * inter;
            let mut swi_args: [*mut c_void; 4] = [
                (&mut gb as *mut CuDevicePtr).cast(),
                (&mut ub as *mut CuDevicePtr).cast(),
                (&mut mb as *mut CuDevicePtr).cast(),
                (&mut tot_i as *mut u32).cast(),
            ];
            self.launch_on(
                raw_stream,
                "strata_rt_llm_swiglu_f32",
                (tot_i.div_ceil(256), 1, 1),
                (256, 1, 1),
                &mut swi_args,
            )?;

            let xd = if layer.w_down.is_fwht() {
                self.launch_fwht128_on(raw_stream, mlp_base, fwht_i_base, mu * inter)?;
                fwht_i_base
            } else {
                mlp_base
            };
            self.launch_smallm_weight_on(raw_stream, xd, &layer.w_down, None, o_base, mu)?;
            if l + 1 < nl || compute_logits_all {
                let mut hb = h_base;
                let mut ob = o_base;
                let mut tot_d = mu * d;
                let mut ra_args: [*mut c_void; 3] = [
                    (&mut hb as *mut CuDevicePtr).cast(),
                    (&mut ob as *mut CuDevicePtr).cast(),
                    (&mut tot_d as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_resid_add_f32",
                    (tot_d.div_ceil(256), 1, 1),
                    (256, 1, 1),
                    &mut ra_args,
                )?;
            }
        }

        if !compute_logits_all {
            return Ok(());
        }

        // Final Batched RMSNorm (`1` launch!) + Batched LM Head + 2-Stage Argmax -> `d_tok_ring[0..M]`
        let mut hpf = h_base;
        let mut dpf: CuDevicePtr = 0;
        let mut wpf = self.norm_f.as_device_ptr();
        let mut ypf = norm_base;
        let mut rnf_args: [*mut c_void; 7] = [
            (&mut hpf as *mut CuDevicePtr).cast(),
            (&mut dpf as *mut CuDevicePtr).cast(),
            (&mut wpf as *mut CuDevicePtr).cast(),
            (&mut ypf as *mut CuDevicePtr).cast(),
            (&mut d_u as *mut u32).cast(),
            (&mut eps_v as *mut f32).cast(),
            (&mut add_one as *mut f32).cast(),
        ];
        self.launch_on(
            raw_stream,
            "strata_rt_llm_resid_rmsnorm_f32",
            (1, mu, 1),
            (256, 1, 1),
            &mut rnf_args,
        )?;

        match &self.lm_head {
            GpuLmHead::Own(w) => {
                let xl = if w.is_fwht() {
                    self.launch_fwht128_on(raw_stream, norm_base, fwht_d_base, mu * d)?;
                    fwht_d_base
                } else {
                    norm_base
                };
                self.launch_smallm_weight_on(raw_stream, xl, w, None, logits_base, mu)?;
            }
            GpuLmHead::TiedToEmbed => match &self.embed {
                GpuEmbed::W8G32 { q, s, rows, cols } => {
                    let mut x = norm_base;
                    let mut qp = q.as_device_ptr();
                    let mut sp = s.as_device_ptr();
                    let mut b: CuDevicePtr = 0;
                    let mut y = logits_base;
                    let mut m_u = mu;
                    let mut r = *rows;
                    let mut c = *cols;
                    let mut args: [*mut c_void; 8] = [
                        (&mut x as *mut CuDevicePtr).cast(),
                        (&mut qp as *mut CuDevicePtr).cast(),
                        (&mut sp as *mut CuDevicePtr).cast(),
                        (&mut b as *mut CuDevicePtr).cast(),
                        (&mut y as *mut CuDevicePtr).cast(),
                        (&mut m_u as *mut u32).cast(),
                        (&mut r as *mut u32).cast(),
                        (&mut c as *mut u32).cast(),
                    ];
                    self.launch_on(
                        raw_stream,
                        "strata_rt_llm_gemm_smallm_w8_g32",
                        (r.div_ceil(16), 1, 1),
                        (128, 1, 1),
                        &mut args,
                    )?;
                }
                GpuEmbed::Dense {
                    buf,
                    fmt,
                    rows,
                    cols,
                } => {
                    if *fmt == 2 && cols.is_multiple_of(8) {
                        let mut x = norm_base;
                        let mut wp = buf.as_device_ptr();
                        let mut b: CuDevicePtr = 0;
                        let mut y = logits_base;
                        let mut m_u = mu;
                        let mut r = *rows;
                        let mut c = *cols;
                        let mut args: [*mut c_void; 7] = [
                            (&mut x as *mut CuDevicePtr).cast(),
                            (&mut wp as *mut CuDevicePtr).cast(),
                            (&mut b as *mut CuDevicePtr).cast(),
                            (&mut y as *mut CuDevicePtr).cast(),
                            (&mut m_u as *mut u32).cast(),
                            (&mut r as *mut u32).cast(),
                            (&mut c as *mut u32).cast(),
                        ];
                        self.launch_on(
                            raw_stream,
                            "strata_rt_llm_gemm_smallm_bf16",
                            (r.div_ceil(4), 1, 1),
                            (128, 1, 1),
                            &mut args,
                        )?;
                    } else {
                        let kname = match *fmt {
                            0 => "strata_rt_llm_matvec_f32",
                            1 if cols.is_multiple_of(8) => "strata_rt_llm_matvec_f16_v2",
                            1 => "strata_rt_llm_matvec_f16",
                            _ => "strata_rt_llm_matvec_bf16",
                        };
                        let (gx, bx) = if kname.ends_with("_v2") {
                            (rows.div_ceil(16), 256)
                        } else {
                            (rows.div_ceil(4), 128)
                        };
                        for mi in 0..m {
                            let mut x = norm_base + (mi as u64) * u64::from(d) * 4;
                            let mut wp = buf.as_device_ptr();
                            let mut b: CuDevicePtr = 0;
                            let mut y = logits_base + (mi as u64) * u64::from(*rows) * 4;
                            let mut r = *rows;
                            let mut c = *cols;
                            let mut args: [*mut c_void; 6] = [
                                (&mut x as *mut CuDevicePtr).cast(),
                                (&mut wp as *mut CuDevicePtr).cast(),
                                (&mut b as *mut CuDevicePtr).cast(),
                                (&mut y as *mut CuDevicePtr).cast(),
                                (&mut r as *mut u32).cast(),
                                (&mut c as *mut u32).cast(),
                            ];
                            self.launch_on(raw_stream, kname, (gx, 1, 1), (bx, 1, 1), &mut args)?;
                        }
                    }
                }
            },
        }

        let v = self.cfg.vocab_size;
        let ring_ptr = self.d_tok_ring.as_device_ptr();
        for mi in 0..m {
            let lp = logits_base + (mi as u64) * (v as u64) * 4;
            let dst = ring_ptr + (mi as u64) * 4;
            self.launch_argmax_2stage_on(raw_stream, lp, dst, false)?;
        }
        Ok(())
    }

    /// Batched causal multi-token forward (`1 <= tokens.len() <= 16`) via cached hardware CUDA Graph!
    /// Reuses all HBM weights ONCE across all `M` tokens with **1 single `cuGraphLaunch`**!
    fn run_verify_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_logits_all: bool,
        return_logits: bool,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), RuntimeError> {
        let m = tokens.len();
        if m == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        if m > 16 || start_pos + m > self.max_seq_len {
            return Err(RuntimeError::InvalidArgument(format!(
                "verify_batch invalid m={m} at start_pos={start_pos} (max_m=16, max_seq={})",
                self.max_seq_len
            )));
        }
        self.ensure_verify_scratch()?;

        // Lazily capture hardware CUDA Graph for `(m, compute_logits_all)` ONCE!
        let key = (m, compute_logits_all);
        let needs_capture = self
            .verify_scratch
            .as_ref()
            .is_some_and(|sc| !sc.verify_graphs.contains_key(&key));
        if needs_capture {
            self.stream.synchronize()?;
            let g = CudaGraphExec::capture(&self.stream, |raw| {
                self.record_verify_batch_indirect(raw, m, compute_logits_all)
            })?;
            if let Some(sc) = self.verify_scratch.as_mut() {
                sc.verify_graphs.insert(key, g);
            }
        }

        // Upload `[tokens[0..M], ..., start_pos]` in ONE 68-byte async H2D & replay CUDA Graph!
        let mut meta_bytes = [0u8; 68];
        for (mi, &tok) in tokens.iter().enumerate() {
            meta_bytes[mi * 4..(mi + 1) * 4].copy_from_slice(&tok.to_le_bytes());
        }
        meta_bytes[64..68].copy_from_slice(&(start_pos as u32).to_le_bytes());
        let raw_stream = self.stream.raw();
        let sc = self
            .verify_scratch
            .as_mut()
            .ok_or_else(|| RuntimeError::InvalidArgument("verify scratch missing".to_owned()))?;
        sc.h_verify_meta.write_bytes(&meta_bytes)?;
        // SAFETY: `d_verify_meta` is 68 bytes valid on GPU; synchronized right below.
        unsafe {
            sc.h_verify_meta.copy_to_device_async(
                sc.d_verify_meta.as_device_ptr(),
                68,
                raw_stream,
            )?;
        }
        let graph = sc.verify_graphs.get(&key).ok_or_else(|| {
            RuntimeError::InvalidArgument("verify CUDA graph missing after capture".to_owned())
        })?;
        graph.launch(&self.stream)?;

        if !compute_logits_all {
            self.stream.synchronize()?;
            return Ok((Vec::new(), Vec::new()));
        }

        let ring_ptr = self.d_tok_ring.as_device_ptr();
        // SAFETY: `d_tok_ring` holds 32 u32s (`m <= 16`); synchronized immediately below.
        unsafe {
            self.h_tok_ring
                .copy_from_device_async(ring_ptr, m * 4, raw_stream)?;
        }
        self.stream.synchronize()?;
        let ring_b = self.h_tok_ring.as_bytes();
        let mut argmaxes = Vec::with_capacity(m);
        for mi in 0..m {
            let off = mi * 4;
            argmaxes.push(u32::from_le_bytes([
                ring_b[off],
                ring_b[off + 1],
                ring_b[off + 2],
                ring_b[off + 3],
            ]));
        }

        let v = self.cfg.vocab_size;
        let mut logits_out = Vec::new();
        if return_logits {
            let sc_ref = self.verify_scratch.as_ref().ok_or_else(|| {
                RuntimeError::InvalidArgument("verify scratch missing".to_owned())
            })?;
            let flat = sc_ref.d_logits.copy_to_host_f32(m * v)?;
            logits_out.reserve(m);
            for mi in 0..m {
                logits_out.push(flat[mi * v..(mi + 1) * v].to_vec());
            }
        }
        Ok((argmaxes, logits_out))
    }

    /// Prefill `tokens[start_pos ..]` using batched 16-token chunks (`M=16` weight reuse!) up to the
    /// penultimate token, then run the final token with full logits or greedy argmax.
    fn prefill_tokens_fast(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(), RuntimeError> {
        let mut idx = 0usize;
        while idx < tokens.len() {
            let chunk_len = (tokens.len() - idx).min(16);
            if chunk_len >= 2 {
                let _ = self.run_verify_batch(
                    &tokens[idx..idx + chunk_len],
                    start_pos + idx,
                    false,
                    false,
                )?;
            } else {
                self.step_graph_prefill(tokens[idx], start_pos + idx)?;
            }
            idx += chunk_len;
        }
        Ok(())
    }

    fn run_eval_greedy(
        &mut self,
        prompt_ids: &[u32],
        gen_n: usize,
    ) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
        self.cached_kv_tokens.clear();
        if prompt_ids.is_empty() {
            return Ok((vec![0.0_f32; self.cfg.vocab_size], Vec::new()));
        }
        let n = prompt_ids.len().min(self.max_seq_len);
        if n > 1 {
            self.prefill_tokens_fast(&prompt_ids[..n - 1], 0)?;
        }
        self.step_graph_logits(prompt_ids[n - 1], n - 1)?;
        let step0_logits = self.d_logits.copy_to_host_f32(self.cfg.vocab_size)?;

        // First greedy token from step0_logits (via fast 2-stage GPU argmax)
        self.launch_argmax_2stage_on(
            self.stream.raw(),
            self.d_logits.as_device_ptr(),
            self.d_argmax.as_device_ptr(),
            false,
        )?;
        unsafe {
            self.h_argmax.copy_from_device_async(
                self.d_argmax.as_device_ptr(),
                4,
                self.stream.raw(),
            )?;
        }
        self.stream.synchronize()?;
        let b = self.h_argmax.as_bytes();
        let mut next = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);

        let mut greedy = Vec::with_capacity(gen_n);
        for s in 0..gen_n {
            greedy.push(next);
            if s + 1 < gen_n && n + s < self.max_seq_len {
                next = self.step_graph_greedy(next, n + s)?;
            }
        }
        Ok((step0_logits, greedy))
    }

    /// Launch `w[row_start .. row_start + row_count]` for small-M batched verify with zero extra VRAM.
    #[allow(clippy::too_many_arguments)]
    fn launch_smallm_row_slice_on(
        &self,
        raw_stream: CuStream,
        x_ptr: CuDevicePtr,
        w: &GpuWeight,
        row_start: u32,
        row_count: u32,
        bias_ptr: CuDevicePtr,
        y_ptr: CuDevicePtr,
        m: u32,
    ) -> Result<(), RuntimeError> {
        let mut x = x_ptr;
        let mut b = bias_ptr;
        let mut y = y_ptr;
        let mut mu = m;
        let mut r = row_count;
        match w {
            GpuWeight::W8G32 { q, s, cols, .. } if cols.is_multiple_of(32) => {
                let mut c = *cols;
                let mut qp = q.as_device_ptr() + u64::from(row_start) * u64::from(c);
                let mut sp = s.as_device_ptr() + u64::from(row_start) * u64::from(c / 32) * 2;
                let mut args: [*mut c_void; 8] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut qp as *mut CuDevicePtr).cast(),
                    (&mut sp as *mut CuDevicePtr).cast(),
                    (&mut b as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut mu as *mut u32).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_gemm_smallm_w8_g32",
                    (r.div_ceil(16), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
            GpuWeight::W5G32Asym {
                q128, q64, cols, ..
            } => {
                let mut c = *cols;
                let mut q128p = q128.as_device_ptr() + u64::from(row_start) * u64::from(c / 2);
                let mut q64p = q64.as_device_ptr() + u64::from(row_start) * u64::from(c / 4);
                let mut args: [*mut c_void; 8] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut q128p as *mut CuDevicePtr).cast(),
                    (&mut q64p as *mut CuDevicePtr).cast(),
                    (&mut b as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut mu as *mut u32).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_gemm_smallm_w5_g32_asym",
                    (r.div_ceil(16), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
            GpuWeight::W4G32Asym { q128, sm, cols, .. } if cols.is_multiple_of(32) => {
                let mut c = *cols;
                let mut p128 = q128.as_device_ptr() + u64::from(row_start) * u64::from(c / 2);
                let mut psm = sm.as_device_ptr() + u64::from(row_start) * u64::from(c / 32) * 4;
                let mut args: [*mut c_void; 8] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut p128 as *mut CuDevicePtr).cast(),
                    (&mut psm as *mut CuDevicePtr).cast(),
                    (&mut b as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut mu as *mut u32).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_gemm_smallm_w4_g32_asym",
                    (r.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
            GpuWeight::Bf16 { buf, cols, .. } if cols.is_multiple_of(8) => {
                let mut c = *cols;
                let mut wp = buf.as_device_ptr() + u64::from(row_start) * u64::from(c) * 2;
                let mut args: [*mut c_void; 7] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut wp as *mut CuDevicePtr).cast(),
                    (&mut b as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut mu as *mut u32).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                ];
                self.launch_on(
                    raw_stream,
                    "strata_rt_llm_gemm_smallm_bf16",
                    (r.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
            GpuWeight::F16 { buf, cols, .. } => {
                let c = *cols;
                let wp = buf.as_device_ptr() + u64::from(row_start) * u64::from(c) * 2;
                let kname = if c.is_multiple_of(8) {
                    "strata_rt_llm_matvec_f16_v2"
                } else {
                    "strata_rt_llm_matvec_f16"
                };
                let (gx, bx) = if c.is_multiple_of(8) {
                    (r.div_ceil(16), 256)
                } else {
                    (r.div_ceil(4), 128)
                };
                for mi in 0..u64::from(m) {
                    let mut xm = x_ptr + mi * u64::from(c) * 4;
                    let mut wpm = wp;
                    let mut bm = bias_ptr;
                    let mut ym = y_ptr + mi * u64::from(row_count) * 4;
                    let mut rm = row_count;
                    let mut cm = c;
                    let mut args: [*mut c_void; 6] = [
                        (&mut xm as *mut CuDevicePtr).cast(),
                        (&mut wpm as *mut CuDevicePtr).cast(),
                        (&mut bm as *mut CuDevicePtr).cast(),
                        (&mut ym as *mut CuDevicePtr).cast(),
                        (&mut rm as *mut u32).cast(),
                        (&mut cm as *mut u32).cast(),
                    ];
                    self.launch_on(raw_stream, kname, (gx, 1, 1), (bx, 1, 1), &mut args)?;
                }
                Ok(())
            }
            _ => Err(RuntimeError::InvalidArgument(
                "unsupported weight variant in fused QKV slice".to_owned(),
            )),
        }
    }

    /// Milestone 70: Replay the captured whole-step greedy CUDA Graph `k` times (`1 <= k <= 32`)
    /// with ZERO mid-burst host syncs, returning all `k` drafted greedy token IDs in ONE 128-byte D2H!
    fn run_draft_burst_greedy(
        &mut self,
        anchor_tok: u32,
        start_pos: usize,
        k: usize,
    ) -> Result<Vec<u32>, RuntimeError> {
        let k = k.min(32).min(self.max_seq_len.saturating_sub(start_pos));
        if k == 0 {
            return Ok(Vec::new());
        }
        self.upload_step_meta_async(anchor_tok, start_pos)?;
        let g = self.graph_decode_greedy.as_ref().ok_or_else(|| {
            RuntimeError::InvalidArgument("greedy CUDA graph not initialized".to_owned())
        })?;
        for _ in 0..k {
            g.launch(&self.stream)?;
        }
        let d_ring_ptr = self.d_tok_ring.as_device_ptr();
        // SAFETY: `d_tok_ring` is 128 bytes valid on GPU; synchronized immediately below.
        unsafe {
            self.h_tok_ring
                .copy_from_device_async(d_ring_ptr, 128, self.stream.raw())?;
        }
        self.stream.synchronize()?;
        let ring_bytes = self.h_tok_ring.as_bytes();
        let mut out = Vec::with_capacity(k);
        for i in 0..k {
            let off = i * 4;
            out.push(u32::from_le_bytes([
                ring_bytes[off],
                ring_bytes[off + 1],
                ring_bytes[off + 2],
                ring_bytes[off + 3],
            ]));
        }
        Ok(out)
    }

    /// Milestone 70: Batched verify returning both exact greedy argmax IDs AND post-final-RMSNorm
    /// FP32 hidden states `[M, D]` (zero extra forward pass for Eagle-3 / `draft-fit`!).
    fn run_verify_batch_with_hidden(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), RuntimeError> {
        let (argmaxes, _) = self.run_verify_batch(tokens, start_pos, true, false)?;
        let sc = self
            .verify_scratch
            .as_ref()
            .ok_or_else(|| RuntimeError::InvalidArgument("verify scratch missing".to_owned()))?;
        let d = self.cfg.hidden_size;
        let hidden = sc.d_norm.copy_to_host_f32(tokens.len() * d)?;
        Ok((argmaxes, hidden))
    }

    /// Milestone 70 (`strata draft-fit`): Extract exact frozen target post-norm hidden states `[T, D]`
    /// and top-`top_k` `(ids, logits)` across `tokens` in fast batched GPU chunks.
    fn run_extract_hidden_and_topk(&mut self, tokens: &[u32], top_k: usize) -> ExtractTopKResult {
        self.cached_kv_tokens.clear();
        let t_len = tokens.len().min(self.max_seq_len);
        let d = self.cfg.hidden_size;
        let k = top_k.clamp(1, self.cfg.vocab_size.min(64));
        let mut all_hidden = Vec::with_capacity(t_len * d);
        let mut all_ids = Vec::with_capacity(t_len * k);
        let mut all_logits = Vec::with_capacity(t_len * k);
        let mut pos = 0usize;
        while pos < t_len {
            let chunk = (t_len - pos).min(16);
            let (_, logits_vec) =
                self.run_verify_batch(&tokens[pos..pos + chunk], pos, true, true)?;
            let sc = self.verify_scratch.as_ref().ok_or_else(|| {
                RuntimeError::InvalidArgument("verify scratch missing".to_owned())
            })?;
            let h_chunk = sc.d_norm.copy_to_host_f32(chunk * d)?;
            all_hidden.extend_from_slice(&h_chunk);
            for row in &logits_vec {
                // Fast O(V * k) partial top-k selection (k <= 64, no full O(V log V) sort!)
                let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
                let mut min_val = f32::NEG_INFINITY;
                for (vid, &lv) in row.iter().enumerate() {
                    if best.len() < k || lv > min_val {
                        best.push((lv, vid as u32));
                        if best.len() > k {
                            let mut min_i = 0usize;
                            for j in 1..best.len() {
                                if best[j].0 < best[min_i].0 {
                                    min_i = j;
                                }
                            }
                            best.swap_remove(min_i);
                        }
                        if best.len() == k {
                            min_val = best.iter().map(|x| x.0).fold(f32::INFINITY, f32::min);
                        }
                    }
                }
                best.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                for (lv, vid) in best {
                    all_ids.push(vid);
                    all_logits.push(lv);
                }
            }
            pos += chunk;
        }
        Ok((all_hidden, all_ids, all_logits))
    }

    /// Milestone 70 (`strata draft-fit`): Fetch exact target FP32 embedding vectors `[tokens.len(), D]`.
    fn run_lookup_embeddings(&mut self, tokens: &[u32]) -> Result<Vec<f32>, RuntimeError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_verify_scratch()?;
        let sc = self
            .verify_scratch
            .as_ref()
            .ok_or_else(|| RuntimeError::InvalidArgument("verify scratch missing".to_owned()))?;
        let d = self.cfg.hidden_size;
        let d_u = d as u32;
        let vocab_rows = self.embed.rows();
        let h_base = sc.d_h.as_device_ptr();
        let raw_stream = self.stream.raw();
        let mut out = Vec::with_capacity(tokens.len() * d);
        let mut idx = 0usize;
        while idx < tokens.len() {
            let chunk = (tokens.len() - idx).min(16);
            match &self.embed {
                GpuEmbed::Dense { buf, fmt, .. } => {
                    let mut emb_ptr = buf.as_device_ptr();
                    let mut du = d_u;
                    let mut fmt_u = *fmt;
                    let mut emb_scale = 1.0_f32;
                    for (mi, &tok) in tokens[idx..idx + chunk].iter().enumerate() {
                        let mut tok_c = tok % vocab_rows;
                        let mut dst = h_base + (mi as u64) * u64::from(d_u) * 4;
                        let mut args: [*mut c_void; 6] = [
                            (&mut emb_ptr as *mut CuDevicePtr).cast(),
                            (&mut dst as *mut CuDevicePtr).cast(),
                            (&mut tok_c as *mut u32).cast(),
                            (&mut du as *mut u32).cast(),
                            (&mut fmt_u as *mut u32).cast(),
                            (&mut emb_scale as *mut f32).cast(),
                        ];
                        self.launch_on(
                            raw_stream,
                            "strata_rt_llm_embed_row",
                            (d_u.div_ceil(256), 1, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }
                }
                GpuEmbed::W8G32 { q, s, .. } => {
                    let mut qp = q.as_device_ptr();
                    let mut sp = s.as_device_ptr();
                    let mut du = d_u;
                    for (mi, &tok) in tokens[idx..idx + chunk].iter().enumerate() {
                        let mut tok_c = tok % vocab_rows;
                        let mut dst = h_base + (mi as u64) * u64::from(d_u) * 4;
                        let mut args: [*mut c_void; 5] = [
                            (&mut qp as *mut CuDevicePtr).cast(),
                            (&mut sp as *mut CuDevicePtr).cast(),
                            (&mut dst as *mut CuDevicePtr).cast(),
                            (&mut tok_c as *mut u32).cast(),
                            (&mut du as *mut u32).cast(),
                        ];
                        self.launch_on(
                            raw_stream,
                            "strata_rt_llm_embed_row_w8_g32",
                            (d_u.div_ceil(256), 1, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }
                }
            }
            self.stream.synchronize()?;
            let sc2 = self.verify_scratch.as_ref().ok_or_else(|| {
                RuntimeError::InvalidArgument("verify scratch missing".to_owned())
            })?;
            let chunk_h = sc2.d_h.copy_to_host_f32(chunk * d)?;
            out.extend_from_slice(&chunk_h);
            idx += chunk;
        }
        Ok(out)
    }

    fn run_generate_stream(
        &mut self,
        params: &GpuGenParams,
        tok_tx: &mpsc::Sender<u32>,
    ) -> Result<GpuGenResult, RuntimeError> {
        let prompt_ids = &params.prompt_ids;
        if prompt_ids.is_empty() {
            return Ok(GpuGenResult {
                tokens: Vec::new(),
                hit_eos: false,
                prefill_ms: 0.0,
                decode_ms: 0.0,
                cached_prefix_tokens: 0,
            });
        }
        let t_pre = Instant::now();
        // Reuse exact GPU KV prefix from prior request whenever possible!
        let mut matched = 0usize;
        let max_match = self
            .cached_kv_tokens
            .len()
            .min(prompt_ids.len().saturating_sub(1));
        while matched < max_match && self.cached_kv_tokens[matched] == prompt_ids[matched] {
            matched += 1;
        }
        self.cached_kv_tokens.truncate(matched);

        let usable_prompt = prompt_ids.len().min(self.max_seq_len.saturating_sub(1));
        if usable_prompt > matched + 1 {
            self.prefill_tokens_fast(&prompt_ids[matched..usable_prompt - 1], matched)?;
            self.cached_kv_tokens
                .extend_from_slice(&prompt_ids[matched..usable_prompt - 1]);
        }
        let greedy_mode = params.temperature <= 1e-5;
        let last_tok = prompt_ids[usable_prompt - 1];
        let mut next_tok = if greedy_mode {
            // `step_graph_greedy` also advances GPU `d_step_meta` to `[tok0, usable_prompt, usable_prompt+1]`!
            let tok0 = self.step_graph_greedy(last_tok, usable_prompt - 1)?;
            self.cached_kv_tokens.push(last_tok);
            tok0
        } else {
            self.step_graph_logits(last_tok, usable_prompt - 1)?;
            self.cached_kv_tokens.push(last_tok);
            0
        };
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let t_dec = Instant::now();
        let mut out_tokens = Vec::with_capacity(params.max_tokens);
        let mut hit_eos = false;
        let mut rng_state = params.seed ^ 0x9e37_79b9_7f4a_7c15;

        if greedy_mode && params.max_tokens > 0 {
            if params.eos_ids.contains(&next_tok) {
                hit_eos = true;
            } else {
                out_tokens.push(next_tok);
                let _ = tok_tx.send(next_tok);
                let rem =
                    (params.max_tokens - 1).min(self.max_seq_len.saturating_sub(usable_prompt));
                if rem > 0 {
                    // Zero-Copy-Engine-switch GPU-chained decode bursts (B = 8 tokens per burst =
                    // ~30 ms real-time SSE streaming latency, 8x fewer WDDM Compute↔Copy switches!).
                    // `step_graph_greedy` wrote tok0 at slot 0 and advanced `meta[3]` to 1.
                    let mut ring_pos = 1usize;
                    let mut prev_emitted = next_tok;
                    let mut remaining = rem;
                    let d_ring_ptr = self.d_tok_ring.as_device_ptr();
                    let raw_stream = self.stream.raw();
                    while remaining > 0 {
                        let burst = remaining.min(32);
                        let g = self.graph_decode_greedy.as_ref().ok_or_else(|| {
                            RuntimeError::InvalidArgument(
                                "greedy CUDA graph not initialized".to_owned(),
                            )
                        })?;
                        for _ in 0..burst {
                            g.launch(&self.stream)?;
                        }
                        // Single 128-byte D2H copy after the entire Compute-Engine burst completes!
                        // SAFETY: `d_tok_ring` is 128 bytes valid on GPU; synchronized immediately below.
                        unsafe {
                            self.h_tok_ring
                                .copy_from_device_async(d_ring_ptr, 128, raw_stream)?;
                        }
                        self.stream.synchronize()?;
                        let ring_bytes = self.h_tok_ring.as_bytes();
                        for i in 0..burst {
                            let slot = (ring_pos + i) & 31;
                            let off = slot * 4;
                            let tok = u32::from_le_bytes([
                                ring_bytes[off],
                                ring_bytes[off + 1],
                                ring_bytes[off + 2],
                                ring_bytes[off + 3],
                            ]);
                            self.cached_kv_tokens.push(prev_emitted);
                            if params.eos_ids.contains(&tok) {
                                hit_eos = true;
                                break;
                            }
                            out_tokens.push(tok);
                            let _ = tok_tx.send(tok);
                            prev_emitted = tok;
                        }
                        if hit_eos {
                            break;
                        }
                        ring_pos = (ring_pos + burst) & 31;
                        remaining -= burst;
                    }
                }
            }
        } else {
            for step in 0..params.max_tokens {
                let logits = self.d_logits.copy_to_host_f32(self.cfg.vocab_size)?;
                next_tok =
                    sample_host_top_p(&logits, params.temperature, params.top_p, &mut rng_state);
                if params.eos_ids.contains(&next_tok) {
                    hit_eos = true;
                    break;
                }
                out_tokens.push(next_tok);
                let _ = tok_tx.send(next_tok);

                let next_pos = usable_prompt + step;
                if step + 1 < params.max_tokens && next_pos < self.max_seq_len {
                    self.cached_kv_tokens.push(next_tok);
                    self.step_graph_logits(next_tok, next_pos)?;
                }
            }
        }
        self.stream.synchronize()?;
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

        Ok(GpuGenResult {
            tokens: out_tokens,
            hit_eos,
            prefill_ms,
            decode_ms,
            cached_prefix_tokens: matched,
        })
    }

    fn run_extract_layer_kv_and_q(
        &mut self,
        tokens: &[u32],
        layer_idx: usize,
    ) -> Result<ExtractedLayerKvQ, RuntimeError> {
        if tokens.is_empty() || tokens.len() > self.max_seq_len {
            return Err(RuntimeError::InvalidArgument(format!(
                "extract_layer_kv_and_q requires 1..={} tokens, got {}",
                self.max_seq_len,
                tokens.len()
            )));
        }
        if layer_idx >= self.layers.len() {
            return Err(RuntimeError::InvalidArgument(format!(
                "layer_idx {layer_idx} out of range (num_layers={})",
                self.layers.len()
            )));
        }
        self.cached_kv_tokens.clear();
        self.prefill_tokens_fast(tokens, 0)?;
        self.stream.synchronize()?;

        let seq_len = tokens.len();
        let n_q = self.n_q as usize;
        let n_kv = self.n_kv as usize;
        let head_dim = self.head_dim as usize;
        let kv_elems = seq_len * n_kv * head_dim;
        let k_all = self.kv_k[layer_idx].copy_to_host_f32(kv_elems)?;
        let v_all = self.kv_v[layer_idx].copy_to_host_f32(kv_elems)?;

        // Replay the final token up to `layer_idx` RoPE so `d_qkv[0..n_q*head_dim]` holds exact post-RoPE Q.
        let last_pos = seq_len - 1;
        let last_tok = tokens[last_pos];
        self.upload_step_meta_async(last_tok, last_pos)?;
        self.record_step_indirect_ex(self.stream.raw(), false, false, Some(layer_idx))?;
        self.stream.synchronize()?;
        let q_last = self.d_qkv.copy_to_host_f32(n_q * head_dim)?;

        Ok(ExtractedLayerKvQ {
            layer_idx,
            n_q,
            n_kv,
            head_dim,
            seq_len,
            q_last,
            k_all,
            v_all,
        })
    }
}

fn sample_host_top_p(logits: &[f32], temperature: f32, top_p: f32, state: &mut u64) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    let inv_t = 1.0_f32 / temperature.max(1e-5);
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_l {
            max_l = v;
        }
    }
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(65);
    for (i, &v) in logits.iter().enumerate() {
        let sc = (v - max_l) * inv_t;
        if sc < -20.0 && top.len() >= 64 {
            continue;
        }
        if top.len() < 64 {
            top.push((i as u32, sc));
            if top.len() == 64 {
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
            }
        } else if sc > top[63].1 {
            top[63] = (i as u32, sc);
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
        }
    }
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut probs: Vec<(u32, f32)> = top.into_iter().map(|(id, s)| (id, s.exp())).collect();
    let sum: f32 = probs.iter().map(|x| x.1).sum::<f32>().max(1e-12);
    for p in &mut probs {
        p.1 /= sum;
    }
    let tp = top_p.clamp(0.05, 1.0);
    let mut cum = 0.0_f32;
    let mut keep = 0usize;
    for p in &probs {
        cum += p.1;
        keep += 1;
        if cum >= tp {
            break;
        }
    }
    probs.truncate(keep.max(1));
    let renorm: f32 = probs.iter().map(|x| x.1).sum::<f32>().max(1e-12);
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let u = (((*state >> 40) as f32) / ((1u64 << 24) as f32)) * renorm;
    let mut acc = 0.0_f32;
    for &(id, p) in &probs {
        acc += p;
        if acc >= u {
            return id;
        }
    }
    probs[0].0
}

type EvalGreedyResult = Result<(Vec<f32>, Vec<u32>), RuntimeError>;
type VerifyBatchResult = Result<(Vec<u32>, Vec<Vec<f32>>), RuntimeError>;
type VerifyHiddenResult = Result<(Vec<u32>, Vec<f32>), RuntimeError>;
pub type ExtractTopKResult = Result<(Vec<f32>, Vec<u32>, Vec<f32>), RuntimeError>;

enum GpuCmd {
    EvalGreedy {
        prompt_ids: Vec<u32>,
        gen_n: usize,
        reply: mpsc::Sender<EvalGreedyResult>,
    },
    GenerateStream {
        params: GpuGenParams,
        tok_tx: mpsc::Sender<u32>,
        reply: mpsc::Sender<Result<GpuGenResult, RuntimeError>>,
    },
    PrefillAt {
        tokens: Vec<u32>,
        start_pos: usize,
        reply: mpsc::Sender<Result<(), RuntimeError>>,
    },
    StepGreedyAt {
        tok: u32,
        pos: usize,
        reply: mpsc::Sender<Result<u32, RuntimeError>>,
    },
    DraftBurstGreedy {
        anchor_tok: u32,
        start_pos: usize,
        k: usize,
        reply: mpsc::Sender<Result<Vec<u32>, RuntimeError>>,
    },
    VerifyBatch {
        tokens: Vec<u32>,
        start_pos: usize,
        return_logits: bool,
        reply: mpsc::Sender<VerifyBatchResult>,
    },
    VerifyBatchWithHidden {
        tokens: Vec<u32>,
        start_pos: usize,
        reply: mpsc::Sender<VerifyHiddenResult>,
    },
    ExtractHiddenAndTopK {
        tokens: Vec<u32>,
        top_k: usize,
        reply: mpsc::Sender<ExtractTopKResult>,
    },
    ExtractLayerKvQ {
        tokens: Vec<u32>,
        layer_idx: usize,
        reply: mpsc::Sender<Result<ExtractedLayerKvQ, RuntimeError>>,
    },
    LookupEmbeddings {
        tokens: Vec<u32>,
        reply: mpsc::Sender<Result<Vec<f32>, RuntimeError>>,
    },
    TruncateKv {
        keep_len: usize,
        reply: mpsc::Sender<Result<(), RuntimeError>>,
    },
}

/// Safe, `Send + Sync` handle to a live Roofline v2 GPU Dense LLM worker thread.
#[derive(Debug)]
pub struct GpuDenseLlmHandle {
    tx: Mutex<mpsc::Sender<GpuCmd>>,
    device_name: String,
    vram_bytes: u64,
    max_seq_len: usize,
    decode_graph_nodes: usize,
    hidden_size: usize,
    vocab_size: usize,
}

impl GpuDenseLlmHandle {
    /// Attempt to load `stpk` onto CUDA GPU 0 if it is a supported real dense GQA/MHA SwiGLU
    /// model (`hidden_size >= 128`, `num_experts == 0`, `head_dim <= 256`) and CUDA is available.
    pub fn try_load(stpk: &StpkFile, max_seq_len: usize) -> Result<Option<Self>, RuntimeError> {
        let cfg = &stpk.config;
        let mt = cfg.model_type.to_ascii_lowercase();
        let is_dense_gqa = (mt.contains("qwen2")
            || mt.contains("qwen3")
            || mt.contains("llama")
            || mt.contains("mistral"))
            && !mt.contains("qwen4")
            && cfg.num_experts == 0
            && cfg.kv_lora_rank == 0
            && cfg.ssm_state_size == 0
            && !cfg.rms_norm_add_one
            && !cfg.qk_norm
            && cfg.hidden_size >= 128
            && cfg.head_dim > 0
            && cfg.head_dim <= 256
            && cfg.num_hidden_layers > 0;
        if !is_dense_gqa {
            return Ok(None);
        }
        if find_stpk_key(stpk, "model.layers.0.self_attn.q_proj.weight").is_none()
            || find_stpk_key(stpk, "model.layers.0.mlp.up_proj.weight").is_none()
        {
            return Ok(None);
        }
        let Ok(devs) = crate::detect_cuda_devices() else {
            return Ok(None);
        };
        let Some(dev0) = devs.first() else {
            return Ok(None);
        };
        if dev0.best_ptx_target().is_none() {
            return Ok(None);
        }

        let (cmd_tx, cmd_rx) = mpsc::channel::<GpuCmd>();
        let (init_tx, init_rx) = mpsc::channel::<Result<(String, u64, usize), RuntimeError>>();
        let stpk_owned = stpk.clone();
        let max_seq = max_seq_len.clamp(256, 8192);

        thread::Builder::new()
            .name("strata-gpu-llm".to_owned())
            .spawn(move || {
                let mut worker = match GpuWorkerState::init(&stpk_owned, max_seq) {
                    Ok(w) => {
                        let nodes = w
                            .graph_decode_greedy
                            .as_ref()
                            .map_or(0, CudaGraphExec::node_count);
                        let _ = init_tx.send(Ok((
                            w.session.device.name.clone(),
                            w.session.current_vram_bytes(),
                            nodes,
                        )));
                        w
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };
                drop(stpk_owned);
                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        GpuCmd::EvalGreedy {
                            prompt_ids,
                            gen_n,
                            reply,
                        } => {
                            let res = worker.run_eval_greedy(&prompt_ids, gen_n);
                            let _ = reply.send(res);
                        }
                        GpuCmd::GenerateStream {
                            params,
                            tok_tx,
                            reply,
                        } => {
                            let res = worker.run_generate_stream(&params, &tok_tx);
                            drop(tok_tx);
                            let _ = reply.send(res);
                        }
                        GpuCmd::PrefillAt {
                            tokens,
                            start_pos,
                            reply,
                        } => {
                            let res = worker.prefill_tokens_fast(&tokens, start_pos);
                            let _ = reply.send(res);
                        }
                        GpuCmd::StepGreedyAt { tok, pos, reply } => {
                            let res = worker.step_graph_greedy(tok, pos);
                            let _ = reply.send(res);
                        }
                        GpuCmd::DraftBurstGreedy {
                            anchor_tok,
                            start_pos,
                            k,
                            reply,
                        } => {
                            let res = worker.run_draft_burst_greedy(anchor_tok, start_pos, k);
                            let _ = reply.send(res);
                        }
                        GpuCmd::VerifyBatch {
                            tokens,
                            start_pos,
                            return_logits,
                            reply,
                        } => {
                            let res =
                                worker.run_verify_batch(&tokens, start_pos, true, return_logits);
                            let _ = reply.send(res);
                        }
                        GpuCmd::VerifyBatchWithHidden {
                            tokens,
                            start_pos,
                            reply,
                        } => {
                            let res = worker.run_verify_batch_with_hidden(&tokens, start_pos);
                            let _ = reply.send(res);
                        }
                        GpuCmd::ExtractHiddenAndTopK {
                            tokens,
                            top_k,
                            reply,
                        } => {
                            let res = worker.run_extract_hidden_and_topk(&tokens, top_k);
                            let _ = reply.send(res);
                        }
                        GpuCmd::ExtractLayerKvQ {
                            tokens,
                            layer_idx,
                            reply,
                        } => {
                            let res = worker.run_extract_layer_kv_and_q(&tokens, layer_idx);
                            let _ = reply.send(res);
                        }
                        GpuCmd::LookupEmbeddings { tokens, reply } => {
                            let res = worker.run_lookup_embeddings(&tokens);
                            let _ = reply.send(res);
                        }
                        GpuCmd::TruncateKv { keep_len, reply } => {
                            worker.cached_kv_tokens.truncate(keep_len);
                            let _ = reply.send(Ok(()));
                        }
                    }
                }
            })
            .map_err(|e| {
                RuntimeError::InvalidArgument(format!("failed spawning GPU LLM thread: {e}"))
            })?;

        let hidden_size = cfg.hidden_size;
        let vocab_size = cfg.vocab_size;
        match init_rx.recv() {
            Ok(Ok((device_name, vram_bytes, decode_graph_nodes))) => Ok(Some(Self {
                tx: Mutex::new(cmd_tx),
                device_name,
                vram_bytes,
                max_seq_len: max_seq,
                decode_graph_nodes,
                hidden_size,
                vocab_size,
            })),
            Ok(Err(e)) => Err(e),
            Err(_) => Err(RuntimeError::InvalidArgument(
                "GPU LLM worker exited during init".to_owned(),
            )),
        }
    }

    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    #[must_use]
    pub const fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Number of fused hardware kernel nodes captured inside the whole-step decode CUDA Graph.
    #[must_use]
    pub const fn decode_graph_nodes(&self) -> usize {
        self.decode_graph_nodes
    }

    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Execute ONE exact CUDA-Graphed greedy step at `pos` (`RawW1` zero-overhead fallback).
    pub fn step_greedy_at(&self, tok: u32, pos: usize) -> Result<u32, RuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        {
            let guard = self.tx.lock().map_err(|_| {
                RuntimeError::InvalidArgument("GPU LLM channel mutex poisoned".to_owned())
            })?;
            guard
                .send(GpuCmd::StepGreedyAt {
                    tok,
                    pos,
                    reply: reply_tx,
                })
                .map_err(|_| {
                    RuntimeError::InvalidArgument("GPU LLM worker disconnected".to_owned())
                })?;
        }
        reply_rx
            .recv()
            .map_err(|_| RuntimeError::InvalidArgument("GPU LLM worker dropped reply".to_owned()))?
    }

    /// Replay the captured whole-step greedy CUDA Graph `k` times (`1 <= k <= 32`) with ZERO
    /// mid-burst host syncs, returning `k` drafted greedy token IDs in ONE 128-byte D2H!
    pub fn draft_burst_greedy(
        &self,
        anchor_tok: u32,
        start_pos: usize,
        k: usize,
    ) -> Result<Vec<u32>, RuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        {
            let guard = self.tx.lock().map_err(|_| {
                RuntimeError::InvalidArgument("GPU LLM channel mutex poisoned".to_owned())
            })?;
            guard
                .send(GpuCmd::DraftBurstGreedy {
                    anchor_tok,
                    start_pos,
                    k,
                    reply: reply_tx,
                })
                .map_err(|_| {
                    RuntimeError::InvalidArgument("GPU LLM worker disconnected".to_owned())
                })?;
        }
        reply_rx
            .recv()
            .map_err(|_| RuntimeError::InvalidArgument("GPU LLM worker dropped reply".to_owned()))?
    }

    /// Verify `1..=16` tokens in parallel at `start_pos`, returning `(argmaxes, post_norm_hidden[M*D])`.
    pub fn verify_batch_with_hidden(
        &self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), RuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        {
            let guard = self.tx.lock().map_err(|_| {
                RuntimeError::InvalidArgument("GPU LLM channel mutex poisoned".to_owned())
            })?;
            guard
                .send(GpuCmd::VerifyBatchWithHidden {
                    tokens: tokens.to_vec(),
                    start_pos,
                    reply: reply_tx,
                })
                .map_err(|_| {
                    RuntimeError::InvalidArgument("GPU LLM worker disconnected".to_owned())
                })?;
        }
        reply_rx
            .recv()
            .map_err(|_| RuntimeError::InvalidArgument("GPU LLM worker dropped reply".to_owned()))?
    }

    /// Extract exact frozen target post-norm hidden states `[T, D]` and top-`top_k` `(ids, logits)`.
    pub fn extract_hidden_and_topk(&self, tokens: &[u32], top_k: usize) -> ExtractTopKResult {
        let (reply_tx, reply_rx) = mpsc::channel();
        {
            let guard = self.tx.lock().map_err(|_| {
                RuntimeError::InvalidArgument("GPU LLM channel mutex poisoned".to_owned())
            })?;
            guard
                .send(GpuCmd::ExtractHiddenAndTopK {
                    tokens: tokens.to_vec(),
                    top_k,
                    reply: reply_tx,
                })
                .map_err(|_| {
                    RuntimeError::InvalidArgument("GPU LLM worker disconnected".to_owned())
                })?;
        }
        reply_rx
            .recv()
            .map_err(|_| RuntimeError::InvalidArgument("GPU LLM worker dropped reply".to_owned()))?
    }

    /// Extract authentic post-RoPE `Q` (last token), `K`, and `V` (all tokens) from `layer_idx`.
    pub fn extract_layer_kv_and_q(
        &self,
        tokens: &[u32],
        layer_idx: usize,
    ) -> Result<ExtractedLayerKvQ, RuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        {
            let guard = self.tx.lock().map_err(|_| {
                RuntimeError::InvalidArgument("GPU LLM channel mutex poisoned".to_owned())
            })?;
            guard
                .send(GpuCmd::ExtractLayerKvQ {
                    tokens: tokens.to_vec(),
                    layer_idx,
                    reply: reply_tx,
                })
                .map_err(|_| {
                    RuntimeError::InvalidArgument("GPU LLM worker disconnected".to_owned())
                })?;
        }
        reply_rx
            .recv()
            .map_err(|_| RuntimeError::InvalidArgument("GPU LLM worker dropped reply".to_owned()))?
    }

    /// Fetch exact target FP32 embedding vectors `[tokens.len(), D]` directly from GPU `embed_tokens`.
    pub fn lookup_embeddings(&self, tokens: &[u32]) -> Result<Vec<f32>, RuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        {
            let guard = self.tx.lock().map_err(|_| {
                RuntimeError::InvalidArgument("GPU LLM channel mutex poisoned".to_owned())
            })?;
            guard
                .send(GpuCmd::LookupEmbeddings {
                    tokens: tokens.to_vec(),
                    reply: reply_tx,
                })
                .map_err(|_| {
                    RuntimeError::InvalidArgument("GPU LLM worker disconnected".to_owned())
                })?;
        }
        reply_rx
            .recv()
            .map_err(|_| RuntimeError::InvalidArgument("GPU LLM worker dropped reply".to_owned()))?
    }

    /// Run exact prompt prefill + CUDA-Graphed greedy decode on GPU, returning step-0 FP32 logits & greedy IDs.
    pub fn eval_greedy(
        &self,
        prompt_ids: &[u32],
        gen_n: usize,
    ) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        {
            let guard = self.tx.lock().map_err(|_| {
                RuntimeError::InvalidArgument("GPU LLM channel mutex poisoned".to_owned())
            })?;
            guard
                .send(GpuCmd::EvalGreedy {
                    prompt_ids: prompt_ids.to_vec(),
                    gen_n,
                    reply: reply_tx,
                })
                .map_err(|_| {
                    RuntimeError::InvalidArgument("GPU LLM worker disconnected".to_owned())
                })?;
        }
        reply_rx
            .recv()
            .map_err(|_| RuntimeError::InvalidArgument("GPU LLM worker dropped reply".to_owned()))?
    }

    /// Prefill `tokens` starting at `start_pos` into GPU KV cache (16-token batched chunks).
    pub fn prefill_at(&self, tokens: &[u32], start_pos: usize) -> Result<(), RuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        {
            let guard = self.tx.lock().map_err(|_| {
                RuntimeError::InvalidArgument("GPU LLM channel mutex poisoned".to_owned())
            })?;
            guard
                .send(GpuCmd::PrefillAt {
                    tokens: tokens.to_vec(),
                    start_pos,
                    reply: reply_tx,
                })
                .map_err(|_| {
                    RuntimeError::InvalidArgument("GPU LLM worker disconnected".to_owned())
                })?;
        }
        reply_rx
            .recv()
            .map_err(|_| RuntimeError::InvalidArgument("GPU LLM worker dropped reply".to_owned()))?
    }

    /// Verify `1..=16` candidate tokens in parallel at `start_pos` (reusing all HBM weights ONCE),
    /// returning per-token greedy argmax IDs (and optionally `[M][vocab]` logits).
    pub fn verify_batch(
        &self,
        tokens: &[u32],
        start_pos: usize,
        return_logits: bool,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), RuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        {
            let guard = self.tx.lock().map_err(|_| {
                RuntimeError::InvalidArgument("GPU LLM channel mutex poisoned".to_owned())
            })?;
            guard
                .send(GpuCmd::VerifyBatch {
                    tokens: tokens.to_vec(),
                    start_pos,
                    return_logits,
                    reply: reply_tx,
                })
                .map_err(|_| {
                    RuntimeError::InvalidArgument("GPU LLM worker disconnected".to_owned())
                })?;
        }
        reply_rx
            .recv()
            .map_err(|_| RuntimeError::InvalidArgument("GPU LLM worker dropped reply".to_owned()))?
    }

    /// Roll back the GPU KV prefix cache tracker cleanly to `keep_len` tokens (0.00e0 exact).
    pub fn truncate_kv_cache(&self, keep_len: usize) -> Result<(), RuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        {
            let guard = self.tx.lock().map_err(|_| {
                RuntimeError::InvalidArgument("GPU LLM channel mutex poisoned".to_owned())
            })?;
            guard
                .send(GpuCmd::TruncateKv {
                    keep_len,
                    reply: reply_tx,
                })
                .map_err(|_| {
                    RuntimeError::InvalidArgument("GPU LLM worker disconnected".to_owned())
                })?;
        }
        reply_rx
            .recv()
            .map_err(|_| RuntimeError::InvalidArgument("GPU LLM worker dropped reply".to_owned()))?
    }

    /// Run prompt prefill (with automatic exact GPU KV prefix reuse!) and stream generated tokens.
    pub fn generate_stream<F>(
        &self,
        params: GpuGenParams,
        mut on_token: F,
    ) -> Result<GpuGenResult, RuntimeError>
    where
        F: FnMut(u32),
    {
        let (tok_tx, tok_rx) = mpsc::channel();
        let (reply_tx, reply_rx) = mpsc::channel();
        {
            let guard = self.tx.lock().map_err(|_| {
                RuntimeError::InvalidArgument("GPU LLM channel mutex poisoned".to_owned())
            })?;
            guard
                .send(GpuCmd::GenerateStream {
                    params,
                    tok_tx,
                    reply: reply_tx,
                })
                .map_err(|_| {
                    RuntimeError::InvalidArgument("GPU LLM worker disconnected".to_owned())
                })?;
        }
        while let Ok(tok) = tok_rx.recv() {
            on_token(tok);
        }
        reply_rx
            .recv()
            .map_err(|_| RuntimeError::InvalidArgument("GPU LLM worker dropped reply".to_owned()))?
    }
}
