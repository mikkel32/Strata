#![deny(unsafe_op_in_unsafe_fn)]

//! GPU-Accelerated `GENESIS-1` / `GENESIS-2` Living-Brain Executor (`GpuGenesisHandle`).
//!
//! Runs chunked Tensor Core FP16 slow projections (`strata_rt_gemm_tc_splitk` +
//! `strata_rt_fused_swiglu_tc`) fused with Strata's M86 zero-spill SRAM Living-Weight PTX kernel
//! (`strata_rt_ttt_plastic_fwd_d32`) and optional M49 0-VRAM Host-RAM Layer-2 Engram (`STENGM01`).
//!
//! Designed to ingest multi-megabyte codebases (`> 2M` tokens) into persistent `.stgp` living
//! weights at tens of thousands of tokens/sec on consumer GPUs while serving interactive
//! Plasticity-ON / Plasticity-OFF generation through `strata-serve`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs;
use std::path::Path;
use std::ptr;
use std::sync::Mutex;
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

use crate::cpu_cold_moe::{f16_bits_to_f32, f32_to_f16_bits};
use crate::gpu_genesis_m1::{
    EmbedInitInputs, EngramHostBatch, EngramHostStep, EngramInitInputs, GpuGenesisM1Engine,
    LayerInitInputs,
};
use crate::gpu_ops::GpuKernelLib;
use crate::model_loader::{ModelArchConfig, StpkFile, normalize_tensor_name};
use crate::ngram_prefetch::{
    ENGRAM_HEADER_BYTES, ENGRAM_SHARD_MAGIC, engram_row_indices_n, splitmix64,
};
use crate::{CuDevicePtr, CudaSession, DeviceBuffer, RuntimeError};

/// Fast-weight head dimension (`32x32` nonlinear residual MLP per head, `16 KiB/head` FP32).
pub const GPU_GENESIS_HEAD_DIM: usize = 32;
/// Maximum tokens processed per GPU chunk (`256` balances Tensor Core efficiency & `< 350 MiB` VRAM on 350M).
const MAX_CHUNK_TOKENS: usize = 256;
/// Bounded 0-VRAM Host-RAM session episodic index capacity (~4 MiB host RAM, 0 B GPU VRAM).
const MAX_EPISODIC_KEYS: usize = 262_144;

/// M86 autonomously discovered `genesis_plasticity_v1` constants.
const GENESIS_MU: f32 = 0.80;
const GENESIS_ERR_CLIP_C: f32 = 1.00;
const GENESIS_SURP_GAMMA: f32 = 0.50;
const GENESIS_SURP_BETA: f32 = 3.50;
const GENESIS_SPEC_RHO: f32 = 0.50;
const GENESIS_ANCHOR_KAPPA: f32 = 0.50;
const GENESIS_ETA_MAX_V2: f32 = 0.08;
const GENESIS_LAM_MIN_V2: f32 = 0.95;
const GENESIS_LAM_MAX_V2: f32 = 0.992;
const GENESIS_LAM_MIN_FAST_V3: f32 = 0.94;
const GENESIS_ETA_MAX_SLOW_V3: f32 = 0.025;
const GENESIS_LAM_MIN_SLOW_V3: f32 = 0.9992;
const GENESIS_LAM_MAX_SLOW_V3: f32 = 0.99998;
const GENESIS_ETA_MAX_LEGACY: f32 = 0.10;
const GENESIS_LAM_MIN_LEGACY: f32 = 0.994;
const GENESIS_LAM_MAX_LEGACY: f32 = 0.9998;

/// Serializable session state mirroring `strata-serve::FamilyState` (`STGP0001` / `STGP0002` compatible).
#[derive(Debug, Clone)]
pub struct GpuGenesisState {
    pub ssm_state: Vec<Vec<f32>>,
    pub conv_state: Vec<Vec<f32>>,
    pub hidden: Vec<f32>,
    pub logits: Vec<f32>,
    pub seq_len: usize,
    /// Last 4 token IDs observed in this living session (for strictly causal episodic memory).
    pub episodic_ctx: [u32; 4],
    /// 0-VRAM Host-RAM zero-decay episodic associative index (`key -> [(next_tok, count)]`).
    pub episodic_ngrams: BTreeMap<u64, Vec<(u32, u16)>>,
}

/// Output of advancing a living session on GPU over one or more tokens.
#[derive(Debug, Clone)]
pub struct GpuGenesisStepResult {
    pub last_logits: Vec<f32>,
    pub nll_sum: f64,
    pub nll_count: usize,
    pub state: GpuGenesisState,
}

/// Output of autoregressive GPU generation against a living session.
#[derive(Debug, Clone)]
pub struct GpuGenesisGenResult {
    pub generated_tokens: Vec<u32>,
    pub prompt_nll_sum: f64,
    pub prompt_nll_count: usize,
    pub ttft_ms: f64,
    pub decode_tok_s: f64,
    pub state: GpuGenesisState,
}

enum WorkerCmd {
    StepChunk {
        tokens: Vec<u32>,
        state: GpuGenesisState,
        plasticity: bool,
        episodic_cache: bool,
        record_episodic: bool,
        compute_all_logits: bool,
        reply: mpsc::Sender<Result<GpuGenesisStepResult, RuntimeError>>,
    },
    Generate {
        prompt_tokens: Vec<u32>,
        state: GpuGenesisState,
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        repetition_penalty: f32,
        seed: u64,
        plasticity: bool,
        episodic_cache: bool,
        record_episodic: bool,
        compute_prompt_nll: bool,
        return_updated_state: bool,
        eos_ids: Vec<u32>,
        reply: mpsc::Sender<Result<GpuGenesisGenResult, RuntimeError>>,
    },
    Shutdown,
}

/// Thread-safe handle to a resident CUDA `GENESIS-1` / `GENESIS-2` Living-Brain engine.
#[derive(Debug)]
pub struct GpuGenesisHandle {
    tx: Mutex<mpsc::Sender<WorkerCmd>>,
    device_name: String,
    vram_bytes: u64,
    host_engram_bytes: u64,
    cfg: ModelArchConfig,
    is_v2: bool,
}

impl Drop for GpuGenesisHandle {
    fn drop(&mut self) {
        if let Ok(tx) = self.tx.lock() {
            let _ = tx.send(WorkerCmd::Shutdown);
        }
    }
}

impl GpuGenesisHandle {
    /// Attempt to load a `GENESIS-1` or `GENESIS-2` `.stpk` bundle (+ optional companion `.engram`)
    /// onto the active NVIDIA GPU. Returns `Ok(None)` if no CUDA device is available or if dimensions
    /// are below GPU threshold (`hidden_size < 128`).
    pub fn try_load(
        stpk: &StpkFile,
        engram_path: Option<&Path>,
    ) -> Result<Option<Self>, RuntimeError> {
        let d = stpk.config.hidden_size;
        if d < 128 || !d.is_multiple_of(GPU_GENESIS_HEAD_DIM) {
            return Ok(None);
        }
        let stpk_owned = stpk.clone();
        let engram_owned = engram_path.map(Path::to_path_buf);
        let (init_tx, init_rx) = mpsc::channel::<
            Result<(String, u64, u64, bool, mpsc::Sender<WorkerCmd>), RuntimeError>,
        >();
        let cfg = stpk.config.clone();

        thread::Builder::new()
            .name("strata-gpu-genesis".to_owned())
            .spawn(move || {
                let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
                let worker = match GpuGenesisWorker::init(&stpk_owned, engram_owned.as_deref()) {
                    Ok(w) => w,
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };
                let info = (
                    worker.device_name.clone(),
                    worker.vram_bytes,
                    worker.host_engram_bytes,
                    worker.is_v2,
                    cmd_tx,
                );
                if init_tx.send(Ok(info)).is_err() {
                    return;
                }
                worker.event_loop(cmd_rx);
            })
            .map_err(|e| {
                RuntimeError::InvalidArgument(format!("failed to spawn GPU GENESIS worker: {e}"))
            })?;

        match init_rx.recv() {
            Ok(Ok((device_name, vram_bytes, host_engram_bytes, is_v2, tx))) => Ok(Some(Self {
                tx: Mutex::new(tx),
                device_name,
                vram_bytes,
                host_engram_bytes,
                cfg,
                is_v2,
            })),
            Ok(Err(RuntimeError::DriverNotAvailable(_) | RuntimeError::NoCudaDevice)) => Ok(None),
            Ok(Err(e)) => Err(e),
            Err(_) => Err(RuntimeError::InvalidArgument(
                "GPU GENESIS worker exited during initialization".to_owned(),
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
    pub const fn host_engram_bytes(&self) -> u64 {
        self.host_engram_bytes
    }

    #[must_use]
    pub const fn is_v2(&self) -> bool {
        self.is_v2
    }

    #[must_use]
    pub const fn config(&self) -> &ModelArchConfig {
        &self.cfg
    }

    /// Process an arbitrary slice of tokens on GPU (automatically splitting into `<= 512`-token chunks),
    /// returning updated living weights, final-position logits, and exact next-token NLL over the chunk.
    pub fn step_chunk(
        &self,
        tokens: &[u32],
        state: GpuGenesisState,
        plasticity: bool,
        compute_all_logits: bool,
    ) -> Result<GpuGenesisStepResult, RuntimeError> {
        self.step_chunk_with_episodic(tokens, state, plasticity, false, false, compute_all_logits)
    }

    /// Process tokens on GPU with explicit `GENESIS-3` 0-VRAM episodic cache control.
    pub fn step_chunk_with_episodic(
        &self,
        tokens: &[u32],
        state: GpuGenesisState,
        plasticity: bool,
        episodic_cache: bool,
        record_episodic: bool,
        compute_all_logits: bool,
    ) -> Result<GpuGenesisStepResult, RuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        {
            let guard = self.tx.lock().map_err(|_| {
                RuntimeError::InvalidArgument("GPU GENESIS worker channel poisoned".to_owned())
            })?;
            guard
                .send(WorkerCmd::StepChunk {
                    tokens: tokens.to_vec(),
                    state,
                    plasticity,
                    episodic_cache,
                    record_episodic,
                    compute_all_logits,
                    reply: reply_tx,
                })
                .map_err(|_| {
                    RuntimeError::InvalidArgument("GPU GENESIS worker terminated".to_owned())
                })?;
        }
        reply_rx.recv().map_err(|_| {
            RuntimeError::InvalidArgument("GPU GENESIS worker dropped step reply".to_owned())
        })?
    }

    /// Prefill `prompt_tokens` and autoregressively generate up to `max_new_tokens` on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &self,
        prompt_tokens: &[u32],
        state: GpuGenesisState,
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        plasticity: bool,
        eos_ids: &[u32],
    ) -> Result<GpuGenesisGenResult, RuntimeError> {
        self.generate_with_episodic(
            prompt_tokens,
            state,
            max_new_tokens,
            temperature,
            top_p,
            seed,
            plasticity,
            false,
            false,
            eos_ids,
        )
    }

    /// Autoregressive GPU generation with explicit `GENESIS-3` 0-VRAM episodic recall control.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_episodic(
        &self,
        prompt_tokens: &[u32],
        state: GpuGenesisState,
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        plasticity: bool,
        episodic_cache: bool,
        record_episodic: bool,
        eos_ids: &[u32],
    ) -> Result<GpuGenesisGenResult, RuntimeError> {
        self.generate_with_options(
            prompt_tokens,
            state,
            max_new_tokens,
            temperature,
            top_p,
            1.0,
            seed,
            plasticity,
            episodic_cache,
            record_episodic,
            true,
            true,
            eos_ids,
        )
    }

    /// Autoregressive CUDA-Graphed GPU generation with full Copilot controls (`repetition_penalty`,
    /// optional `compute_prompt_nll = false` for `< 35 ms` warm FIM TTFT, and
    /// `return_updated_state = false` to skip unnecessary `7.7 MiB` D2H on read-only FIM queries).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_options(
        &self,
        prompt_tokens: &[u32],
        state: GpuGenesisState,
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        repetition_penalty: f32,
        seed: u64,
        plasticity: bool,
        episodic_cache: bool,
        record_episodic: bool,
        compute_prompt_nll: bool,
        return_updated_state: bool,
        eos_ids: &[u32],
    ) -> Result<GpuGenesisGenResult, RuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        {
            let guard = self.tx.lock().map_err(|_| {
                RuntimeError::InvalidArgument("GPU GENESIS worker channel poisoned".to_owned())
            })?;
            guard
                .send(WorkerCmd::Generate {
                    prompt_tokens: prompt_tokens.to_vec(),
                    state,
                    max_new_tokens,
                    temperature,
                    top_p,
                    repetition_penalty,
                    seed,
                    plasticity,
                    episodic_cache,
                    record_episodic,
                    compute_prompt_nll,
                    return_updated_state,
                    eos_ids: eos_ids.to_vec(),
                    reply: reply_tx,
                })
                .map_err(|_| {
                    RuntimeError::InvalidArgument("GPU GENESIS worker terminated".to_owned())
                })?;
        }
        reply_rx.recv().map_err(|_| {
            RuntimeError::InvalidArgument("GPU GENESIS worker dropped generate reply".to_owned())
        })?
    }
}

struct GpuHostEngram {
    layer_idx: usize,
    num_rows: u64,
    d_engram: usize,
    num_heads: usize,
    rows_f16: Vec<u16>, // CPU Host RAM (`0 B` GPU VRAM!)
    proj_t_f16: DeviceBuffer,
    gate_t_f16: DeviceBuffer,
    gate_b: Vec<f32>,
}

/// Compact GPU matrix storage: auto-packs exact-ternary `BitcosSparse` weights into `0.25 B/param`
/// `TwoBitFast` bytes (`8×` less VRAM, `0.00e0` quantization error), keeping dense weights in FP16.
enum GpuMat {
    Fp16 {
        w_t_f16: DeviceBuffer,
    },
    Ternary2Bit {
        w_t_u8: DeviceBuffer,
        row_scales: Vec<f32>,
    },
}

enum GpuEmbed {
    Factorized {
        d_emb: usize,
        tok_cpu: Vec<f32>,       // [V, d_emb] on host for instant gather
        tok_t_f16: DeviceBuffer, // [d_emb, V_pad] transposed FP16 for fast TC LM head
        up_f16: DeviceBuffer,    // [d_model, d_emb] FP16 for `normed @ up -> h_bot`
        up_t_f16: DeviceBuffer,  // [d_emb, d_model] FP16 for `e_bot @ up^T -> tok_emb`
        v_pad: usize,
    },
    Dense {
        embed_cpu: Vec<f32>,         // [V, d_model]
        lm_head_t_f16: DeviceBuffer, // [d_model, V_pad]
        v_pad: usize,
    },
}

struct GpuLayer {
    norm1_w: DeviceBuffer,
    norm2_w: DeviceBuffer,
    rec_g_w: Option<Vec<f32>>, // [d/64, d] when `StrataGatedRecurrence` spine layer
    rec_g_b: Option<Vec<f32>>, // [d/64]
    local_conv_w: Option<Vec<f32>>, // [D, 4]
    local_conv_b: Option<Vec<f32>>, // [D]
    q_t_f16: Option<DeviceBuffer>, // [D, D] (None => share k_t_f16)
    k_t_f16: DeviceBuffer,     // [D, D]
    v_t_f16: DeviceBuffer,     // [D, D]
    o_t_f16: DeviceBuffer,     // [D, D]
    eta_w: Vec<f32>,           // [H, D]
    eta_b: Vec<f32>,           // [H]
    lam_w: Vec<f32>,           // [H, D]
    lam_b: Vec<f32>,           // [H]
    ttt_norm_w: Vec<f32>,      // [32]
    ttt_norm_b: Vec<f32>,      // [32]
    gate_w: GpuMat,            // [D, F]
    up_w: GpuMat,              // [D, F]
    down_w: GpuMat,            // [F, D]
}

struct GpuGenesisWorker {
    session: CudaSession,
    device_name: String,
    vram_bytes: u64,
    host_engram_bytes: u64,
    cfg: ModelArchConfig,
    n_heads: usize,
    d_ffn: usize,
    is_v2: bool,
    dual_timescale: bool,
    embed: GpuEmbed,
    norm_f_w: DeviceBuffer,
    layers: Vec<GpuLayer>,
    engram: Option<GpuHostEngram>,
    // Reusable GPU scratch buffers sized for `MAX_CHUNK_TOKENS` (zero per-call cuMemAlloc!)
    d_x: DeviceBuffer,
    d_tok_emb: DeviceBuffer,
    d_norm: DeviceBuffer,
    d_rrms: DeviceBuffer,
    d_a_f16: DeviceBuffer,
    d_b_f16: DeviceBuffer,
    d_q_proj: DeviceBuffer,
    d_k_proj: DeviceBuffer,
    d_v_proj: DeviceBuffer,
    d_ttt_q: DeviceBuffer,
    d_ttt_k: DeviceBuffer,
    d_ttt_v: DeviceBuffer,
    d_ttt_eta: DeviceBuffer,
    d_ttt_lam: DeviceBuffer,
    d_ttt_out: DeviceBuffer,
    d_ttt_st_in: DeviceBuffer,
    d_ttt_st_out: DeviceBuffer,
    d_o_out: DeviceBuffer,
    d_ffn_mid: DeviceBuffer,
    d_ffn_up: DeviceBuffer,
    d_ffn_mid_f16: DeviceBuffer,
    d_ffn_out: DeviceBuffer,
    d_eng_in_f16: DeviceBuffer,
    d_eng_proj: DeviceBuffer,
    d_eng_gate: DeviceBuffer,
    d_h_bot: DeviceBuffer,
    d_h_bot_f16: DeviceBuffer,
    d_logits: DeviceBuffer,
    m1: RefCell<Option<GpuGenesisM1Engine>>,
}

fn load_tensor_opt_rt(
    stpk: &StpkFile,
    candidates: &[String],
    expected_len: usize,
) -> Option<Vec<f32>> {
    for name in candidates {
        if let Ok(v) = stpk.decode_tensor_f32(name)
            && v.len() == expected_len
        {
            return Some(v);
        }
    }
    for raw_name in stpk.entries.keys() {
        let norm = normalize_tensor_name(raw_name);
        if candidates.iter().any(|c| c == &norm)
            && let Ok(v) = stpk.decode_tensor_f32(raw_name)
            && v.len() == expected_len
        {
            return Some(v);
        }
    }
    None
}

fn load_tensor_or_det_rt(
    stpk: &StpkFile,
    candidates: &[String],
    expected_len: usize,
    scale_denom: usize,
    seed: u64,
) -> Vec<f32> {
    if let Some(v) = load_tensor_opt_rt(stpk, candidates, expected_len) {
        return v;
    }
    let scale = (1.0_f32 / (scale_denom.max(1) as f32).sqrt()).min(0.15);
    (0..expected_len)
        .map(|i| {
            let mut x = (i as u64)
                .wrapping_add(seed)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15);
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let u = ((x >> 40) as f32) / (1u64 << 24) as f32;
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn upload_f32(
    session: &CudaSession,
    data: &[f32],
    vram: &mut u64,
) -> Result<DeviceBuffer, RuntimeError> {
    let buf = session.alloc_bytes(data.len() * 4)?;
    buf.copy_from_host_f32(data)?;
    *vram += (data.len() * 4) as u64;
    Ok(buf)
}

/// Transpose `[rows, cols]` row-major FP32 into `[cols, rows_pad]` row-major FP16 on GPU.
fn upload_transposed_f16_padded(
    session: &CudaSession,
    w_row_major: &[f32],
    rows: usize,
    cols: usize,
    rows_pad: usize,
    vram: &mut u64,
) -> Result<DeviceBuffer, RuntimeError> {
    let mut t_bytes = vec![0u8; cols * rows_pad * 2];
    for r in 0..rows {
        let src_row = &w_row_major[r * cols..(r + 1) * cols];
        for (c, &val) in src_row.iter().enumerate().take(cols) {
            let bits = f32_to_f16_bits(val).to_le_bytes();
            let dst = (c * rows_pad + r) * 2;
            t_bytes[dst] = bits[0];
            t_bytes[dst + 1] = bits[1];
        }
    }
    let buf = session.alloc_bytes(t_bytes.len())?;
    buf.copy_from_host_u8(&t_bytes)?;
    *vram += t_bytes.len() as u64;
    Ok(buf)
}

fn upload_f16_row_major(
    session: &CudaSession,
    w: &[f32],
    vram: &mut u64,
) -> Result<DeviceBuffer, RuntimeError> {
    let mut bytes = Vec::with_capacity(w.len() * 2);
    for &v in w {
        bytes.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    let buf = session.alloc_bytes(bytes.len())?;
    buf.copy_from_host_u8(&bytes)?;
    *vram += bytes.len() as u64;
    Ok(buf)
}

/// Detect exact row-scaled ternary (`BitcosLinear` `{-s_r, 0, +s_r}`) weights and pack transposed
/// `[cols_k, rows_n]` directly into `0.25 B/param` `TwoBitFast` (`+1->1, 0->0, -1->3`), falling
/// back seamlessly to FP16 for non-ternary weights.
fn upload_mat_auto_ternary(
    session: &CudaSession,
    w: &[f32],
    rows_n: usize,
    cols_k: usize,
    vram: &mut u64,
) -> Result<GpuMat, RuntimeError> {
    if rows_n >= 128 && cols_k >= 128 && w.len() == rows_n * cols_k {
        let mut row_scales = vec![0.0_f32; rows_n];
        let mut is_ternary = true;
        for (r, sc_slot) in row_scales.iter_mut().enumerate() {
            let row = &w[r * cols_k..(r + 1) * cols_k];
            let mut max_a = 0.0_f32;
            for &val in row {
                let a = val.abs();
                if a > max_a {
                    max_a = a;
                }
            }
            if max_a < 1e-8 {
                *sc_slot = 0.0;
                continue;
            }
            let inv = 1.0 / max_a;
            let mut row_ok = true;
            for &val in row {
                let q = val * inv;
                if (q - q.round()).abs() > 0.025 {
                    row_ok = false;
                    break;
                }
            }
            if !row_ok {
                is_ternary = false;
                break;
            }
            *sc_slot = max_a;
        }
        if is_ternary {
            let total = cols_k * rows_n;
            let n_bytes = total.div_ceil(4);
            let mut packed = vec![0u8; n_bytes];
            for k in 0..cols_k {
                let dst_row = k * rows_n;
                for (r, &sc) in row_scales.iter().enumerate() {
                    let code: u8 = if sc < 1e-8 {
                        0
                    } else {
                        let q = (w[r * cols_k + k] / sc).round();
                        if q > 0.5 {
                            1
                        } else if q < -0.5 {
                            3
                        } else {
                            0
                        }
                    };
                    let flat = dst_row + r;
                    packed[flat >> 2] |= code << ((flat & 3) * 2);
                }
            }
            let buf = session.alloc_bytes(packed.len().max(16))?;
            buf.copy_from_host_u8(&packed)?;
            *vram += packed.len() as u64;
            return Ok(GpuMat::Ternary2Bit {
                w_t_u8: buf,
                row_scales,
            });
        }
    }
    let w_t_f16 = upload_transposed_f16_padded(session, w, rows_n, cols_k, rows_n, vram)?;
    Ok(GpuMat::Fp16 { w_t_f16 })
}

impl GpuGenesisWorker {
    fn init(stpk: &StpkFile, engram_path: Option<&Path>) -> Result<Self, RuntimeError> {
        let session = CudaSession::new(0)?;
        let device_name = session.device.name.clone();
        let cfg = stpk.config.clone();
        let d = cfg.hidden_size;
        let v = cfg.vocab_size;
        let v_pad = v.next_multiple_of(64);
        let n_layers = cfg.num_hidden_layers;
        let n_heads = (d / GPU_GENESIS_HEAD_DIM).max(1);
        let d_ffn = cfg.intermediate_size.max(d);
        let mut vram_bytes: u64 = 0;

        let mut m1_up_cpu: Option<Vec<f32>> = None;
        let mut m1_lm_cpu: Option<Vec<f32>> = None;
        let embed = if let (Some(tok_ent), Some(up_ent)) = (
            stpk.entries.get("model.embed_tokens.tok_weight"),
            stpk.entries.get("model.embed_tokens.up_weight"),
        ) && tok_ent.shape.len() == 2
            && up_ent.shape.len() == 2
            && tok_ent.shape[0] == v
            && up_ent.shape[0] == d
            && tok_ent.shape[1] == up_ent.shape[1]
        {
            let d_emb = tok_ent.shape[1];
            let tok_cpu = stpk.decode_tensor_f32("model.embed_tokens.tok_weight")?;
            let up_cpu = stpk.decode_tensor_f32("model.embed_tokens.up_weight")?;
            let tok_t_f16 =
                upload_transposed_f16_padded(&session, &tok_cpu, v, d_emb, v_pad, &mut vram_bytes)?;
            let up_f16 = upload_f16_row_major(&session, &up_cpu, &mut vram_bytes)?;
            let up_t_f16 =
                upload_transposed_f16_padded(&session, &up_cpu, d, d_emb, d, &mut vram_bytes)?;
            m1_up_cpu = Some(up_cpu);
            GpuEmbed::Factorized {
                d_emb,
                tok_cpu,
                tok_t_f16,
                up_f16,
                up_t_f16,
                v_pad,
            }
        } else {
            let embed_cpu = load_tensor_or_det_rt(
                stpk,
                &["model.embed_tokens.weight".to_owned()],
                v * d,
                d,
                8701,
            );
            let lm_cpu = load_tensor_or_det_rt(
                stpk,
                &[
                    "lm_head.weight".to_owned(),
                    "model.embed_tokens.weight".to_owned(),
                ],
                v * d,
                d,
                8702,
            );
            let lm_head_t_f16 =
                upload_transposed_f16_padded(&session, &lm_cpu, v, d, v_pad, &mut vram_bytes)?;
            m1_lm_cpu = Some(lm_cpu);
            GpuEmbed::Dense {
                embed_cpu,
                lm_head_t_f16,
                v_pad,
            }
        };

        let norm_f_cpu = load_tensor_opt_rt(stpk, &["model.norm.weight".to_owned()], d)
            .unwrap_or_else(|| vec![1.0_f32; d]);
        let norm_f_w = upload_f32(&session, &norm_f_cpu, &mut vram_bytes)?;

        struct TempM1LayerCpu {
            q_cpu: Option<Vec<f32>>,
            k_cpu: Vec<f32>,
            v_cpu: Vec<f32>,
            o_cpu: Vec<f32>,
            gate_cpu: Vec<f32>,
            up_cpu: Vec<f32>,
            down_cpu: Vec<f32>,
        }
        let mut m1_layer_cpus: Vec<TempM1LayerCpu> = Vec::with_capacity(n_layers);
        let mut layers = Vec::with_capacity(n_layers);
        let mut is_v2 = false;
        for l in 0..n_layers {
            let norm1_cpu = load_tensor_opt_rt(
                stpk,
                &[format!("model.layers.{l}.input_layernorm.weight")],
                d,
            )
            .unwrap_or_else(|| vec![1.0_f32; d]);
            let norm2_cpu = load_tensor_opt_rt(
                stpk,
                &[format!("model.layers.{l}.post_attention_layernorm.weight")],
                d,
            )
            .unwrap_or_else(|| vec![1.0_f32; d]);
            let norm1_w = upload_f32(&session, &norm1_cpu, &mut vram_bytes)?;
            let norm2_w = upload_f32(&session, &norm2_cpu, &mut vram_bytes)?;

            let rec_heads = (d / 64).max(1);
            let rec_g_w = if d.is_multiple_of(64) {
                load_tensor_opt_rt(
                    stpk,
                    &[format!("model.layers.{l}.rec.g_proj.weight")],
                    rec_heads * d,
                )
            } else {
                None
            };
            let rec_g_b = if rec_g_w.is_some() {
                is_v2 = true;
                Some(
                    load_tensor_opt_rt(
                        stpk,
                        &[format!("model.layers.{l}.rec.g_proj.bias")],
                        rec_heads,
                    )
                    .unwrap_or_else(|| vec![1.5_f32; rec_heads]),
                )
            } else {
                None
            };
            let is_rec_layer = rec_g_w.is_some();

            let local_conv_w = if is_rec_layer {
                None
            } else {
                load_tensor_opt_rt(
                    stpk,
                    &[format!("model.layers.{l}.local_conv.weight")],
                    d * 4,
                )
            };
            let local_conv_b = if local_conv_w.is_some() {
                is_v2 = true;
                Some(
                    load_tensor_opt_rt(stpk, &[format!("model.layers.{l}.local_conv.bias")], d)
                        .unwrap_or_else(|| vec![0.0_f32; d]),
                )
            } else {
                None
            };

            let k_cpu = load_tensor_or_det_rt(
                stpk,
                &[
                    format!("model.layers.{l}.rec.k_proj.weight"),
                    format!("model.layers.{l}.self_attn.k_proj.weight"),
                ],
                d * d,
                d,
                8711 + l as u64 * 17,
            );
            let k_t_f16 = upload_transposed_f16_padded(&session, &k_cpu, d, d, d, &mut vram_bytes)?;
            let (q_cpu_opt, q_t_f16) = if is_rec_layer {
                let qc = load_tensor_or_det_rt(
                    stpk,
                    &[format!("model.layers.{l}.rec.q_proj.weight")],
                    d * d,
                    d,
                    8710 + l as u64 * 17,
                );
                let qt = upload_transposed_f16_padded(&session, &qc, d, d, d, &mut vram_bytes)?;
                (Some(qc), Some(qt))
            } else if local_conv_w.is_some() {
                match load_tensor_opt_rt(
                    stpk,
                    &[format!("model.layers.{l}.self_attn.q_proj.weight")],
                    d * d,
                ) {
                    Some(qc) => {
                        let qt =
                            upload_transposed_f16_padded(&session, &qc, d, d, d, &mut vram_bytes)?;
                        (Some(qc), Some(qt))
                    }
                    None => (None, None),
                }
            } else {
                let qc = load_tensor_or_det_rt(
                    stpk,
                    &[format!("model.layers.{l}.self_attn.q_proj.weight")],
                    d * d,
                    d,
                    8710 + l as u64 * 17,
                );
                let qt = upload_transposed_f16_padded(&session, &qc, d, d, d, &mut vram_bytes)?;
                (Some(qc), Some(qt))
            };
            let v_cpu = load_tensor_or_det_rt(
                stpk,
                &[
                    format!("model.layers.{l}.rec.v_proj.weight"),
                    format!("model.layers.{l}.self_attn.v_proj.weight"),
                ],
                d * d,
                d,
                8712 + l as u64 * 17,
            );
            let v_t_f16 = upload_transposed_f16_padded(&session, &v_cpu, d, d, d, &mut vram_bytes)?;
            let o_cpu = load_tensor_or_det_rt(
                stpk,
                &[
                    format!("model.layers.{l}.rec.o_proj.weight"),
                    format!("model.layers.{l}.self_attn.o_proj.weight"),
                ],
                d * d,
                d,
                8713 + l as u64 * 17,
            );
            let o_t_f16 = upload_transposed_f16_padded(&session, &o_cpu, d, d, d, &mut vram_bytes)?;

            let eta_w = load_tensor_opt_rt(
                stpk,
                &[format!("model.layers.{l}.plastic.eta_proj.weight")],
                n_heads * d,
            )
            .unwrap_or_else(|| vec![0.0_f32; n_heads * d]);
            let eta_b = load_tensor_opt_rt(
                stpk,
                &[format!("model.layers.{l}.plastic.eta_proj.bias")],
                n_heads,
            )
            .unwrap_or_else(|| vec![0.0_f32; n_heads]);
            let lam_w = load_tensor_opt_rt(
                stpk,
                &[format!("model.layers.{l}.plastic.lam_proj.weight")],
                n_heads * d,
            )
            .unwrap_or_else(|| vec![0.0_f32; n_heads * d]);
            let lam_b = load_tensor_opt_rt(
                stpk,
                &[format!("model.layers.{l}.plastic.lam_proj.bias")],
                n_heads,
            )
            .unwrap_or_else(|| vec![1.2_f32; n_heads]);

            let ttt_norm_w = load_tensor_opt_rt(
                stpk,
                &[format!("model.layers.{l}.plastic.ttt_norm.weight")],
                GPU_GENESIS_HEAD_DIM,
            )
            .unwrap_or_else(|| vec![1.0_f32; GPU_GENESIS_HEAD_DIM]);
            let ttt_norm_b = load_tensor_opt_rt(
                stpk,
                &[format!("model.layers.{l}.plastic.ttt_norm.bias")],
                GPU_GENESIS_HEAD_DIM,
            )
            .unwrap_or_else(|| vec![0.0_f32; GPU_GENESIS_HEAD_DIM]);

            let gate_cpu = load_tensor_or_det_rt(
                stpk,
                &[format!("model.layers.{l}.mlp.gate_proj.weight")],
                d_ffn * d,
                d,
                8730 + l as u64 * 17,
            );
            let up_cpu = load_tensor_or_det_rt(
                stpk,
                &[format!("model.layers.{l}.mlp.up_proj.weight")],
                d_ffn * d,
                d,
                8731 + l as u64 * 17,
            );
            let down_cpu = load_tensor_or_det_rt(
                stpk,
                &[format!("model.layers.{l}.mlp.down_proj.weight")],
                d * d_ffn,
                d_ffn,
                8732 + l as u64 * 17,
            );
            let gate_w = upload_mat_auto_ternary(&session, &gate_cpu, d_ffn, d, &mut vram_bytes)?;
            let up_w = upload_mat_auto_ternary(&session, &up_cpu, d_ffn, d, &mut vram_bytes)?;
            let down_w = upload_mat_auto_ternary(&session, &down_cpu, d, d_ffn, &mut vram_bytes)?;
            m1_layer_cpus.push(TempM1LayerCpu {
                q_cpu: q_cpu_opt,
                k_cpu,
                v_cpu,
                o_cpu,
                gate_cpu,
                up_cpu,
                down_cpu,
            });

            layers.push(GpuLayer {
                norm1_w,
                norm2_w,
                rec_g_w,
                rec_g_b,
                local_conv_w,
                local_conv_b,
                q_t_f16,
                k_t_f16,
                v_t_f16,
                o_t_f16,
                eta_w,
                eta_b,
                lam_w,
                lam_b,
                ttt_norm_w,
                ttt_norm_b,
                gate_w,
                up_w,
                down_w,
            });
        }

        // Optional Layer-2 0-VRAM Host-RAM Engram (`GENESIS-2`).
        let mut host_engram_bytes: u64 = 0;
        let mut m1_engram_cpu: Option<(usize, usize, Vec<f32>, Vec<f32>)> = None;
        let engram = if cfg.engram_dim > 0
            && let Some(ep) = engram_path
            && ep.is_file()
            && let (Some(proj_cpu), Some(gate_w_cpu), Some(gate_b)) = (
                load_tensor_opt_rt(
                    stpk,
                    &["model.mem_l2.proj.weight".to_owned()],
                    d * cfg.engram_dim,
                ),
                load_tensor_opt_rt(stpk, &["model.mem_l2.gate.weight".to_owned()], d * d),
                load_tensor_opt_rt(stpk, &["model.mem_l2.gate.bias".to_owned()], d),
            ) {
            let bytes = fs::read(ep).map_err(|e| {
                RuntimeError::InvalidArgument(format!(
                    "failed reading engram `{}`: {e}",
                    ep.display()
                ))
            })?;
            if bytes.len() < ENGRAM_HEADER_BYTES || &bytes[0..8] != ENGRAM_SHARD_MAGIC {
                return Err(RuntimeError::InvalidArgument(
                    "invalid .engram header (expected STENGM01)".to_owned(),
                ));
            }
            let d_engram =
                u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
            let num_rows = u64::from_le_bytes([
                bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22],
                bytes[23],
            ]);
            let expected_elems = (num_rows as usize).saturating_mul(d_engram);
            let payload = &bytes[ENGRAM_HEADER_BYTES..];
            if payload.len() < expected_elems.saturating_mul(2) {
                return Err(RuntimeError::InvalidArgument(
                    "truncated .engram shard payload".to_owned(),
                ));
            }
            let mut rows_f16 = Vec::with_capacity(expected_elems);
            for &chunk in payload[..expected_elems * 2].as_chunks::<2>().0 {
                rows_f16.push(u16::from_le_bytes(chunk));
            }
            host_engram_bytes = (rows_f16.len() * 2) as u64;
            let hdr_heads =
                u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]) as usize;
            let num_heads = if hdr_heads > 0 {
                hdr_heads
            } else if cfg.engram_heads > 0 {
                cfg.engram_heads
            } else {
                16
            };
            let proj_t_f16 =
                upload_transposed_f16_padded(&session, &proj_cpu, d, d_engram, d, &mut vram_bytes)?;
            let gate_t_f16 =
                upload_transposed_f16_padded(&session, &gate_w_cpu, d, d, d, &mut vram_bytes)?;
            let eng_layer_idx = cfg.engram_layer.min(n_layers.saturating_sub(1));
            m1_engram_cpu = Some((eng_layer_idx, d_engram, proj_cpu, gate_w_cpu));
            Some(GpuHostEngram {
                layer_idx: eng_layer_idx,
                num_rows,
                d_engram,
                num_heads,
                rows_f16,
                proj_t_f16,
                gate_t_f16,
                gate_b,
            })
        } else {
            None
        };

        // Pre-allocate reusable scratch buffers for up to `MAX_CHUNK_TOKENS`.
        let max_t = MAX_CHUNK_TOKENS;
        let max_emb_dim = match &embed {
            GpuEmbed::Factorized { d_emb, .. } => (*d_emb).max(d),
            GpuEmbed::Dense { .. } => d,
        };
        let eng_d = engram.as_ref().map_or(64, |e| e.d_engram.max(64));
        let st_bytes = n_heads * 4 * GPU_GENESIS_HEAD_DIM * GPU_GENESIS_HEAD_DIM * 4;
        let mut alloc_scratch = |bytes: usize| -> Result<DeviceBuffer, RuntimeError> {
            vram_bytes += bytes as u64;
            session.alloc_bytes(bytes.max(16))
        };

        let d_x = alloc_scratch(max_t * d * 4)?;
        let d_tok_emb = alloc_scratch(max_t * d * 4)?;
        let d_norm = alloc_scratch(max_t * d * 4)?;
        let d_rrms = alloc_scratch(max_t * 4)?;
        let d_a_f16 = alloc_scratch(max_t * max_emb_dim * 2)?;
        let d_b_f16 = alloc_scratch(max_t * d * 2)?;
        let d_q_proj = alloc_scratch(max_t * d * 4)?;
        let d_k_proj = alloc_scratch(max_t * d * 4)?;
        let d_v_proj = alloc_scratch(max_t * d * 4)?;
        let d_ttt_q = alloc_scratch(max_t * d * 4)?;
        let d_ttt_k = alloc_scratch(max_t * d * 4)?;
        let d_ttt_v = alloc_scratch(max_t * d * 4)?;
        let d_ttt_eta = alloc_scratch(max_t * n_heads * 4)?;
        let d_ttt_lam = alloc_scratch(max_t * n_heads * 4)?;
        let d_ttt_out = alloc_scratch(max_t * d * 4)?;
        let d_ttt_st_in = alloc_scratch(st_bytes)?;
        let d_ttt_st_out = alloc_scratch(st_bytes)?;
        let d_o_out = alloc_scratch(max_t * d * 4)?;
        let d_ffn_mid = alloc_scratch(max_t * d_ffn * 4)?;
        let d_ffn_up = alloc_scratch(max_t * d_ffn * 4)?;
        let d_ffn_mid_f16 = alloc_scratch(max_t * d_ffn * 2)?;
        let d_ffn_out = alloc_scratch(max_t * d * 4)?;
        let d_eng_in_f16 = alloc_scratch(max_t * eng_d * 2)?;
        let d_eng_proj = alloc_scratch(max_t * d * 4)?;
        let d_eng_gate = alloc_scratch(max_t * d * 4)?;
        let d_h_bot = alloc_scratch(max_t * max_emb_dim * 4)?;
        let d_h_bot_f16 = alloc_scratch(max_t * max_emb_dim * 2)?;
        let d_logits = alloc_scratch(max_t * v_pad * 4)?;

        let dual_timescale = cfg.model_type.to_ascii_lowercase().contains("genesis3");

        // Build Milestone 95 whole-step CUDA-Graphed zero-sync M=1 GPU decoder!
        let m1 = {
            let embed_in = match (&embed, &m1_up_cpu, &m1_lm_cpu) {
                (GpuEmbed::Factorized { d_emb, tok_cpu, .. }, Some(up_cpu), _) => {
                    Some(EmbedInitInputs::Factorized {
                        d_emb: *d_emb,
                        tok_cpu,
                        up_cpu,
                    })
                }
                (GpuEmbed::Dense { .. }, _, Some(lm_cpu)) => {
                    Some(EmbedInitInputs::Dense { lm_cpu })
                }
                _ => None,
            };
            let mut layer_ins: Vec<LayerInitInputs<'_>> = Vec::with_capacity(layers.len());
            for (l, (gl, lc)) in layers.iter().zip(m1_layer_cpus.iter()).enumerate() {
                layer_ins.push(LayerInitInputs {
                    layer_idx: l,
                    norm1_ptr: gl.norm1_w.as_device_ptr(),
                    norm2_ptr: gl.norm2_w.as_device_ptr(),
                    rec_g_w: gl.rec_g_w.as_deref(),
                    rec_g_b: gl.rec_g_b.as_deref(),
                    local_conv_w: gl.local_conv_w.as_deref(),
                    local_conv_b: gl.local_conv_b.as_deref(),
                    q_cpu: lc.q_cpu.as_deref(),
                    k_cpu: &lc.k_cpu,
                    v_cpu: &lc.v_cpu,
                    o_cpu: &lc.o_cpu,
                    eta_w: &gl.eta_w,
                    eta_b: &gl.eta_b,
                    lam_w: &gl.lam_w,
                    lam_b: &gl.lam_b,
                    ttt_norm_w: &gl.ttt_norm_w,
                    ttt_norm_b: &gl.ttt_norm_b,
                    gate_cpu: &lc.gate_cpu,
                    up_cpu: &lc.up_cpu,
                    down_cpu: &lc.down_cpu,
                });
            }
            let eng_in = match (&engram, &m1_engram_cpu) {
                (Some(eg), Some((l_idx, d_eng, pc, gc))) => Some(EngramInitInputs {
                    layer_idx: *l_idx,
                    d_engram: *d_eng,
                    proj_cpu: pc,
                    gate_w_cpu: gc,
                    gate_b: &eg.gate_b,
                }),
                _ => None,
            };
            if let Some(ei) = embed_in {
                GpuGenesisM1Engine::init(
                    &session,
                    stpk,
                    &cfg,
                    n_heads,
                    d_ffn,
                    dual_timescale,
                    norm_f_w.as_device_ptr(),
                    ei,
                    &layer_ins,
                    eng_in,
                    &mut vram_bytes,
                )
                .ok()
                .flatten()
            } else {
                None
            }
        };
        drop(m1_layer_cpus);
        drop(m1_engram_cpu);
        drop(m1_up_cpu);
        drop(m1_lm_cpu);

        Ok(Self {
            session,
            device_name,
            vram_bytes,
            host_engram_bytes,
            cfg,
            n_heads,
            d_ffn,
            is_v2,
            dual_timescale,
            embed,
            norm_f_w,
            layers,
            engram,
            d_x,
            d_tok_emb,
            d_norm,
            d_rrms,
            d_a_f16,
            d_b_f16,
            d_q_proj,
            d_k_proj,
            d_v_proj,
            d_ttt_q,
            d_ttt_k,
            d_ttt_v,
            d_ttt_eta,
            d_ttt_lam,
            d_ttt_out,
            d_ttt_st_in,
            d_ttt_st_out,
            d_o_out,
            d_ffn_mid,
            d_ffn_up,
            d_ffn_mid_f16,
            d_ffn_out,
            d_eng_in_f16,
            d_eng_proj,
            d_eng_gate,
            d_h_bot,
            d_h_bot_f16,
            d_logits,
            m1: RefCell::new(m1),
        })
    }

    fn event_loop(self, rx: mpsc::Receiver<WorkerCmd>) {
        let Ok(ops) = GpuKernelLib::load(&self.session) else {
            return;
        };
        while let Ok(cmd) = rx.recv() {
            match cmd {
                WorkerCmd::Shutdown => break,
                WorkerCmd::StepChunk {
                    tokens,
                    mut state,
                    plasticity,
                    episodic_cache,
                    record_episodic,
                    compute_all_logits,
                    reply,
                } => {
                    let res = self.run_tokens(
                        &ops,
                        &tokens,
                        &mut state,
                        plasticity,
                        episodic_cache,
                        record_episodic,
                        compute_all_logits,
                    );
                    let out = res.map(|(last_logits, nll_sum, nll_count)| GpuGenesisStepResult {
                        last_logits,
                        nll_sum,
                        nll_count,
                        state,
                    });
                    let _ = reply.send(out);
                }
                WorkerCmd::Generate {
                    prompt_tokens,
                    mut state,
                    max_new_tokens,
                    temperature,
                    top_p,
                    repetition_penalty,
                    seed,
                    plasticity,
                    episodic_cache,
                    record_episodic,
                    compute_prompt_nll,
                    return_updated_state,
                    eos_ids,
                    reply,
                } => {
                    let out = self.run_generate(
                        &ops,
                        &prompt_tokens,
                        &mut state,
                        max_new_tokens,
                        temperature,
                        top_p,
                        repetition_penalty,
                        seed,
                        plasticity,
                        episodic_cache,
                        record_episodic,
                        compute_prompt_nll,
                        return_updated_state,
                        &eos_ids,
                    );
                    let _ = reply.send(out.map(
                        |(
                            generated_tokens,
                            prompt_nll_sum,
                            prompt_nll_count,
                            ttft_ms,
                            decode_tok_s,
                        )| {
                            GpuGenesisGenResult {
                                generated_tokens,
                                prompt_nll_sum,
                                prompt_nll_count,
                                ttft_ms,
                                decode_tok_s,
                                state,
                            }
                        },
                    ));
                }
            }
        }
    }

    fn embed_row_for_token(&self, tok: u32) -> &[f32] {
        let v = self.cfg.vocab_size;
        let tid = (tok as usize) % v;
        match &self.embed {
            GpuEmbed::Factorized { d_emb, tok_cpu, .. } => {
                &tok_cpu[tid * *d_emb..(tid + 1) * *d_emb]
            }
            GpuEmbed::Dense { embed_cpu, .. } => {
                let d = self.cfg.hidden_size;
                &embed_cpu[tid * d..(tid + 1) * d]
            }
        }
    }

    fn advance_m1_token_host_meta(
        &self,
        tok: u32,
        state: &mut GpuGenesisState,
        plasticity: bool,
        episodic_cache: bool,
        record_episodic: bool,
    ) -> [u32; 3] {
        let d = self.cfg.hidden_size;
        let mut hist_prev2 = 0u32;
        let mut hist_prev1 = 0u32;
        if !state.conv_state.is_empty() && state.conv_state[0].len() >= 4 * d + 2 {
            hist_prev2 = state.conv_state[0][4 * d].to_bits();
            hist_prev1 = state.conv_state[0][4 * d + 1].to_bits();
        }
        let hist = [hist_prev2, hist_prev1, tok];
        if !state.conv_state.is_empty() && state.conv_state[0].len() >= 4 * d + 2 {
            state.conv_state[0][4 * d] = f32::from_bits(hist_prev1);
            state.conv_state[0][4 * d + 1] = f32::from_bits(tok);
        }
        let abs_pos = state.seq_len;
        if plasticity && episodic_cache && record_episodic && abs_pos >= 3 {
            record_episodic_token(
                &mut state.episodic_ngrams,
                state.episodic_ctx,
                tok,
                abs_pos >= 4,
            );
        }
        state.episodic_ctx[0] = state.episodic_ctx[1];
        state.episodic_ctx[1] = state.episodic_ctx[2];
        state.episodic_ctx[2] = state.episodic_ctx[3];
        state.episodic_ctx[3] = tok;
        state.seq_len += 1;
        hist
    }

    #[allow(clippy::too_many_arguments)]
    fn run_generate(
        &self,
        ops: &GpuKernelLib<'_>,
        prompt_tokens: &[u32],
        state: &mut GpuGenesisState,
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        repetition_penalty: f32,
        seed: u64,
        plasticity: bool,
        episodic_cache: bool,
        record_episodic: bool,
        compute_prompt_nll: bool,
        return_updated_state: bool,
        eos_ids: &[u32],
    ) -> Result<(Vec<u32>, f64, usize, f64, f64), RuntimeError> {
        let t_req = Instant::now();
        let has_m1 = self.m1.borrow().is_some();
        let use_episodic = plasticity && episodic_cache;
        let greedy_gpu_fast =
            temperature <= 1e-4 && !use_episodic && repetition_penalty <= 1.0 + 1e-6;
        let use_gpu_fast_prefill = has_m1 && !compute_prompt_nll && !prompt_tokens.is_empty();

        let mut recent_tokens: Vec<u32> =
            prompt_tokens.iter().rev().take(64).rev().copied().collect();
        let mut states_on_gpu = false;
        let mut fast_next_tok: Option<u32> = None;

        let (mut last_logits, prompt_nll_sum, prompt_nll_count) = if use_gpu_fast_prefill {
            let mut m1_guard = self.m1.borrow_mut();
            let Some(m1) = m1_guard.as_mut() else {
                return Err(RuntimeError::InvalidArgument(
                    "M1 engine missing".to_owned(),
                ));
            };
            m1.upload_states_cached(&self.session, state)?;
            states_on_gpu = true;
            let want_logits = !greedy_gpu_fast;
            let (arg_tok, l_opt) = if prompt_tokens.len() <= 2 {
                let n_p = prompt_tokens.len();
                let mut embed_rows: Vec<&[f32]> = Vec::with_capacity(n_p);
                let mut histories: Vec<[u32; 3]> = Vec::with_capacity(n_p);
                let mut plastic_flags: Vec<bool> = Vec::with_capacity(n_p);
                for &ptok in prompt_tokens {
                    let plastic_this = plasticity && (!self.is_v2 || state.seq_len > 0);
                    let hist = self.advance_m1_token_host_meta(
                        ptok,
                        state,
                        plasticity,
                        episodic_cache,
                        record_episodic,
                    );
                    embed_rows.push(self.embed_row_for_token(ptok));
                    histories.push(hist);
                    plastic_flags.push(plastic_this);
                }
                let eng_arg = self.engram.as_ref().map(|e| EngramHostBatch {
                    rows_f16: e.rows_f16.as_slice(),
                    num_rows: e.num_rows,
                    d_engram: e.d_engram,
                    num_heads: e.num_heads,
                    histories: histories.as_slice(),
                });
                m1.prefill_tokens_m1(
                    &self.session,
                    ops,
                    &embed_rows,
                    eng_arg,
                    &plastic_flags,
                    want_logits,
                )?
            } else {
                self.prefill_batched_zero_sync(
                    ops,
                    m1,
                    prompt_tokens,
                    state,
                    plasticity,
                    episodic_cache,
                    record_episodic,
                    want_logits,
                )?
            };
            let out_logits = if let Some(mut lv) = l_opt {
                if use_episodic && !state.episodic_ngrams.is_empty() {
                    blend_episodic_logits(&state.episodic_ngrams, state.episodic_ctx, &mut lv);
                }
                lv
            } else {
                fast_next_tok = Some(arg_tok);
                state.logits.clone()
            };
            (out_logits, 0.0, 0)
        } else if !prompt_tokens.is_empty() {
            self.run_tokens(
                ops,
                prompt_tokens,
                state,
                plasticity,
                episodic_cache,
                record_episodic,
                compute_prompt_nll,
            )?
        } else {
            (state.logits.clone(), 0.0, 0)
        };

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut ttft_ms = 0.0_f64;
        let mut decode_start: Option<Instant> = None;

        let mut decode_elapsed_s = 0.0_f64;

        if has_m1 && max_new_tokens > 0 {
            let mut m1_guard = self.m1.borrow_mut();
            let Some(m1) = m1_guard.as_mut() else {
                return Err(RuntimeError::InvalidArgument(
                    "M1 engine missing".to_owned(),
                ));
            };
            for step in 0..max_new_tokens {
                let nxt = if let Some(t) = fast_next_tok.take() {
                    t
                } else {
                    if repetition_penalty > 1.0 + 1e-6 && !recent_tokens.is_empty() {
                        apply_repetition_penalty(
                            &mut last_logits,
                            &recent_tokens,
                            repetition_penalty,
                        );
                    }
                    sample_logits(&last_logits, temperature, top_p, seed ^ (step as u64))
                };
                if step == 0 {
                    ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                    decode_start = Some(Instant::now());
                }
                if eos_ids.contains(&nxt) {
                    break;
                }
                generated.push(nxt);
                if recent_tokens.len() >= 64 {
                    recent_tokens.remove(0);
                }
                recent_tokens.push(nxt);

                if step + 1 < max_new_tokens {
                    if !states_on_gpu {
                        m1.upload_states_cached(&self.session, state)?;
                        states_on_gpu = true;
                    }
                    let plastic_this = plasticity && (!self.is_v2 || state.seq_len > 0);
                    let hist = self.advance_m1_token_host_meta(
                        nxt,
                        state,
                        plasticity,
                        episodic_cache,
                        record_episodic,
                    );
                    let eng_arg = self.engram.as_ref().map(|e| EngramHostStep {
                        rows_f16: e.rows_f16.as_slice(),
                        num_rows: e.num_rows,
                        d_engram: e.d_engram,
                        num_heads: e.num_heads,
                        hist,
                    });
                    let want_logits = !greedy_gpu_fast;
                    let (arg_tok, l_opt) = m1.step_token_m1(
                        &self.session,
                        ops,
                        self.embed_row_for_token(nxt),
                        eng_arg,
                        plastic_this,
                        want_logits,
                    )?;
                    if let Some(mut lv) = l_opt {
                        if use_episodic && !state.episodic_ngrams.is_empty() {
                            blend_episodic_logits(
                                &state.episodic_ngrams,
                                state.episodic_ctx,
                                &mut lv,
                            );
                        }
                        last_logits = lv;
                    } else {
                        fast_next_tok = Some(arg_tok);
                    }
                }
            }
            if let Some(ts) = decode_start {
                decode_elapsed_s = ts.elapsed().as_secs_f64();
            }
            if states_on_gpu && return_updated_state {
                m1.download_states(state)?;
            }
        } else {
            for step in 0..max_new_tokens {
                if repetition_penalty > 1.0 + 1e-6 && !recent_tokens.is_empty() {
                    apply_repetition_penalty(&mut last_logits, &recent_tokens, repetition_penalty);
                }
                let nxt = sample_logits(&last_logits, temperature, top_p, seed ^ (step as u64));
                if step == 0 {
                    ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                    decode_start = Some(Instant::now());
                }
                if eos_ids.contains(&nxt) {
                    break;
                }
                generated.push(nxt);
                if recent_tokens.len() >= 64 {
                    recent_tokens.remove(0);
                }
                recent_tokens.push(nxt);
                if step + 1 < max_new_tokens {
                    let (logits_next, _, _) = self.run_tokens(
                        ops,
                        &[nxt],
                        state,
                        plasticity,
                        episodic_cache,
                        record_episodic,
                        false,
                    )?;
                    last_logits = logits_next;
                }
            }
            if let Some(ts) = decode_start {
                decode_elapsed_s = ts.elapsed().as_secs_f64();
            }
        }
        if ttft_ms <= 0.0 {
            ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
        }
        let decode_tokens = generated.len().saturating_sub(1);
        let decode_tok_s = if decode_tokens > 0 && decode_elapsed_s > 1e-9 {
            (decode_tokens as f64) / decode_elapsed_s
        } else {
            0.0
        };
        state.logits = last_logits;
        Ok((
            generated,
            prompt_nll_sum,
            prompt_nll_count,
            ttft_ms,
            decode_tok_s,
        ))
    }

    /// Milestone 95: Zero-sync batched GPU Tensor Core prefill for prompts of arbitrary length.
    ///
    /// Executes all 24 layers on GPU (`m1.stream`) with ZERO intermediate `session.synchronize()`
    /// calls and ZERO intermediate PCIe state transfers, keeping `m1.d_ssm_states`/`d_conv_states`
    /// updated in place on GPU for instant CUDA-Graphed `M = 1` decode!
    #[allow(clippy::too_many_arguments)]
    fn prefill_batched_zero_sync(
        &self,
        ops: &GpuKernelLib<'_>,
        m1: &mut GpuGenesisM1Engine,
        tokens: &[u32],
        state: &mut GpuGenesisState,
        plasticity: bool,
        episodic_cache: bool,
        record_episodic: bool,
        want_logits: bool,
    ) -> Result<(u32, Option<Vec<f32>>), RuntimeError> {
        let d = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let h = self.n_heads;
        let f = self.d_ffn;
        let eps = self.cfg.rms_norm_eps.max(1e-6);
        let res_scale = 1.0_f32 / ((2 * self.layers.len().max(1)) as f32).sqrt();
        let eta_fast = if self.cfg.eta_max_fast > 0.0 {
            self.cfg.eta_max_fast
        } else {
            GENESIS_ETA_MAX_V2
        };
        let eta_slow = if self.cfg.eta_max_slow > 0.0 {
            self.cfg.eta_max_slow
        } else {
            GENESIS_ETA_MAX_SLOW_V3
        };

        let raw_stream = m1.stream.raw();
        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + MAX_CHUNK_TOKENS).min(tokens.len());
            let chunk = &tokens[offset..end];
            let t = chunk.len();
            let base_pos = state.seq_len;
            let b_ttt_use: usize = if t >= 16 { 16 } else { 1 };
            if offset > 0 {
                m1.stream.synchronize()?;
            }

            // Advance host-side token history & episodic n-grams while building Host Engram lookup.
            let mut histories = Vec::with_capacity(t);
            for &tok in chunk {
                histories.push(self.advance_m1_token_host_meta(
                    tok,
                    state,
                    plasticity,
                    episodic_cache,
                    record_episodic,
                ));
            }
            if let Some(eng) = &self.engram {
                let mut gathered_f16 = vec![0u8; t * eng.d_engram * 2];
                let mut acc = vec![0.0_f32; eng.d_engram];
                for (ti, &hist) in histories.iter().enumerate() {
                    acc.fill(0.0);
                    let rids = engram_row_indices_n(hist, eng.num_rows, eng.num_heads);
                    for &rid in &rids {
                        let base = (rid as usize) * eng.d_engram;
                        for (j, slot) in acc.iter_mut().enumerate().take(eng.d_engram) {
                            *slot += f16_bits_to_f32(eng.rows_f16[base + j]);
                        }
                    }
                    let inv_h = 1.0_f32 / (rids.len().max(1) as f32);
                    for (j, &val) in acc.iter().enumerate().take(eng.d_engram) {
                        let b = f32_to_f16_bits(val * inv_h).to_le_bytes();
                        let dst = (ti * eng.d_engram + j) * 2;
                        gathered_f16[dst] = b[0];
                        gathered_f16[dst + 1] = b[1];
                    }
                }
                self.d_eng_in_f16.copy_from_host_u8(&gathered_f16)?;
            }

            // Upload token embeddings (small `[T, d_emb]` FP16 or `[T, d]` FP32).
            match &self.embed {
                GpuEmbed::Factorized { d_emb, tok_cpu, .. } => {
                    let mut e_bot_f16 = Vec::with_capacity(t * *d_emb * 2);
                    for &tok in chunk {
                        let tid = (tok as usize) % v;
                        let row = &tok_cpu[tid * *d_emb..(tid + 1) * *d_emb];
                        for &val in row {
                            e_bot_f16.extend_from_slice(&f32_to_f16_bits(val).to_le_bytes());
                        }
                    }
                    self.d_a_f16.copy_from_host_u8(&e_bot_f16)?;
                }
                GpuEmbed::Dense { embed_cpu, .. } => {
                    let mut host = vec![0.0_f32; t * d];
                    for (ti, &tok) in chunk.iter().enumerate() {
                        let tid = (tok as usize) % v;
                        host[ti * d..(ti + 1) * d]
                            .copy_from_slice(&embed_cpu[tid * d..(tid + 1) * d]);
                    }
                    self.d_tok_emb.copy_from_host_f32(&host)?;
                }
            }

            ops.set_active_stream(raw_stream);
            let chunk_res = (|| -> Result<(), RuntimeError> {
                if let GpuEmbed::Factorized {
                    d_emb, up_t_f16, ..
                } = &self.embed
                {
                    ops.gemm_tc_splitk_async(
                        &self.d_a_f16,
                        up_t_f16,
                        0,
                        0,
                        None,
                        &self.d_tok_emb,
                        t as u32,
                        *d_emb as u32,
                        d as u32,
                        1,
                        0,
                    )?;
                }
                // SAFETY: `d_x` and `d_tok_emb` are both >= `t * d * 4` bytes.
                unsafe {
                    self.session.copy_dtod_async(
                        self.d_x.as_device_ptr(),
                        self.d_tok_emb.as_device_ptr(),
                        t * d * 4,
                        raw_stream,
                    )?;
                }

                let td_u32 = (t * d) as u32;
                let tf_u32 = (t * f) as u32;
                let d_u32 = d as u32;
                let t_u32 = t as u32;
                let f_u32 = f as u32;

                for l in 0..self.layers.len() {
                    // Layer-2 0-VRAM Host Engram fusion on GPU (0 syncs!).
                    if let (Some(eng), Some(m1_eng)) = (&self.engram, &m1.engram)
                        && l == eng.layer_idx
                    {
                        ops.f32_to_half(&self.d_x, &self.d_a_f16, td_u32)?;
                        ops.gemm_tc_splitk_async(
                            &self.d_eng_in_f16,
                            &eng.proj_t_f16,
                            0,
                            0,
                            None,
                            &self.d_eng_proj,
                            t_u32,
                            eng.d_engram as u32,
                            d_u32,
                            1,
                            0,
                        )?;
                        ops.gemm_tc_splitk_async(
                            &self.d_a_f16,
                            &eng.gate_t_f16,
                            0,
                            0,
                            None,
                            &self.d_eng_gate,
                            t_u32,
                            d_u32,
                            d_u32,
                            1,
                            0,
                        )?;
                        let mut px = self.d_x.as_device_ptr();
                        let mut pp = self.d_eng_proj.as_device_ptr();
                        let mut pg = self.d_eng_gate.as_device_ptr();
                        let mut pb = m1_eng.gate_b.as_device_ptr();
                        let mut tot = td_u32;
                        let mut du = d_u32;
                        let mut args: [*mut c_void; 6] = [
                            (&mut px as *mut CuDevicePtr).cast(),
                            (&mut pp as *mut CuDevicePtr).cast(),
                            (&mut pg as *mut CuDevicePtr).cast(),
                            (&mut pb as *mut CuDevicePtr).cast(),
                            (&mut tot as *mut u32).cast(),
                            (&mut du as *mut u32).cast(),
                        ];
                        m1.launch_on(
                            &self.session,
                            raw_stream,
                            "strata_rt_genesis_engram_add_batched",
                            (td_u32.div_ceil(256), 1, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }

                    ops.rmsnorm_fwd(
                        &self.d_x,
                        &self.layers[l].norm1_w,
                        &self.d_norm,
                        &self.d_rrms,
                        t_u32,
                        d_u32,
                        eps,
                    )?;

                    let m1_layer = &m1.layers[l];
                    if let (Some(gw_d), Some(gb_d)) = (&m1_layer.rec_g_w, &m1_layer.rec_g_b) {
                        let h_rec = d / 64;
                        ops.f32_to_half(&self.d_norm, &self.d_a_f16, td_u32)?;
                        let q_w = self.layers[l]
                            .q_t_f16
                            .as_ref()
                            .unwrap_or(&self.layers[l].k_t_f16);
                        ops.gemm_tc_splitk_async(
                            &self.d_a_f16,
                            q_w,
                            0,
                            0,
                            None,
                            &self.d_q_proj,
                            t_u32,
                            d_u32,
                            d_u32,
                            1,
                            0,
                        )?;
                        ops.gemm_tc_splitk_async(
                            &self.d_a_f16,
                            &self.layers[l].k_t_f16,
                            0,
                            0,
                            None,
                            &self.d_k_proj,
                            t_u32,
                            d_u32,
                            d_u32,
                            1,
                            0,
                        )?;
                        ops.gemm_tc_splitk_async(
                            &self.d_a_f16,
                            &self.layers[l].v_t_f16,
                            0,
                            0,
                            None,
                            &self.d_v_proj,
                            t_u32,
                            d_u32,
                            d_u32,
                            1,
                            0,
                        )?;
                        let mut p_n1 = self.d_norm.as_device_ptr();
                        let mut p_qi = self.d_q_proj.as_device_ptr();
                        let mut p_ki = self.d_k_proj.as_device_ptr();
                        let mut p_vi = self.d_v_proj.as_device_ptr();
                        let mut p_gw = gw_d.as_device_ptr();
                        let mut p_gb = gb_d.as_device_ptr();
                        let mut p_qo = self.d_ttt_q.as_device_ptr();
                        let mut p_ko = self.d_ttt_k.as_device_ptr();
                        let mut p_vo = self.d_ttt_v.as_device_ptr();
                        let mut p_go = self.d_ttt_eta.as_device_ptr();
                        let mut tu = t_u32;
                        let mut du = d_u32;
                        let mut rp_args: [*mut c_void; 12] = [
                            (&mut p_n1 as *mut CuDevicePtr).cast(),
                            (&mut p_qi as *mut CuDevicePtr).cast(),
                            (&mut p_ki as *mut CuDevicePtr).cast(),
                            (&mut p_vi as *mut CuDevicePtr).cast(),
                            (&mut p_gw as *mut CuDevicePtr).cast(),
                            (&mut p_gb as *mut CuDevicePtr).cast(),
                            (&mut p_qo as *mut CuDevicePtr).cast(),
                            (&mut p_ko as *mut CuDevicePtr).cast(),
                            (&mut p_vo as *mut CuDevicePtr).cast(),
                            (&mut p_go as *mut CuDevicePtr).cast(),
                            (&mut tu as *mut u32).cast(),
                            (&mut du as *mut u32).cast(),
                        ];
                        m1.launch_on(
                            &self.session,
                            raw_stream,
                            "strata_rt_genesis_rec_prep_batched",
                            (h_rec as u32, t_u32, 1),
                            (64, 1, 1),
                            &mut rp_args,
                        )?;
                        ops.gated_recurrence_fwd_async(
                            &self.d_ttt_q,
                            &self.d_ttt_k,
                            &self.d_ttt_v,
                            &self.d_ttt_eta,
                            m1.d_ssm_states[l].as_device_ptr(),
                            &self.d_ttt_out,
                            0,
                            m1.d_ttt_st_tmp.as_device_ptr(),
                            1,
                            h_rec as u32,
                            t_u32,
                            64,
                            t >= 32,
                        )?;
                        // SAFETY: `d_ttt_st_tmp` >= `ssm_byte_lens[l]`.
                        unsafe {
                            self.session.copy_dtod_async(
                                m1.d_ssm_states[l].as_device_ptr(),
                                m1.d_ttt_st_tmp.as_device_ptr(),
                                m1.ssm_byte_lens[l],
                                raw_stream,
                            )?;
                        }
                        let mut p_src = self.d_ttt_out.as_device_ptr();
                        let mut p_dst = self.d_norm.as_device_ptr();
                        let mut hr = h_rec as u32;
                        let mut tu2 = t_u32;
                        let mut hd64 = 64u32;
                        let mut tr_args: [*mut c_void; 5] = [
                            (&mut p_src as *mut CuDevicePtr).cast(),
                            (&mut p_dst as *mut CuDevicePtr).cast(),
                            (&mut hr as *mut u32).cast(),
                            (&mut tu2 as *mut u32).cast(),
                            (&mut hd64 as *mut u32).cast(),
                        ];
                        m1.launch_on(
                            &self.session,
                            raw_stream,
                            "strata_rt_genesis_htd_to_td",
                            (td_u32.div_ceil(256), 1, 1),
                            (256, 1, 1),
                            &mut tr_args,
                        )?;
                    } else {
                        let is_v2_layer = m1_layer.local_conv_w.is_some();
                        let (hmix_buf, ksrc_buf, vsrc_buf) = if let (Some(cw_d), Some(cb_d)) =
                            (&m1_layer.local_conv_w, &m1_layer.local_conv_b)
                        {
                            let mut p_n1 = self.d_norm.as_device_ptr();
                            let mut p_te = self.d_tok_emb.as_device_ptr();
                            let mut p_cw = cw_d.as_device_ptr();
                            let mut p_cb = cb_d.as_device_ptr();
                            let mut p_cs = m1.d_conv_states[l].as_device_ptr();
                            let mut p_hm = self.d_o_out.as_device_ptr();
                            let mut p_ks = self.d_eng_proj.as_device_ptr();
                            let mut p_vs = self.d_eng_gate.as_device_ptr();
                            let mut tu = t_u32;
                            let mut du = d_u32;
                            let mut bt = b_ttt_use as u32;
                            let mut cv_args: [*mut c_void; 11] = [
                                (&mut p_n1 as *mut CuDevicePtr).cast(),
                                (&mut p_te as *mut CuDevicePtr).cast(),
                                (&mut p_cw as *mut CuDevicePtr).cast(),
                                (&mut p_cb as *mut CuDevicePtr).cast(),
                                (&mut p_cs as *mut CuDevicePtr).cast(),
                                (&mut p_hm as *mut CuDevicePtr).cast(),
                                (&mut p_ks as *mut CuDevicePtr).cast(),
                                (&mut p_vs as *mut CuDevicePtr).cast(),
                                (&mut tu as *mut u32).cast(),
                                (&mut du as *mut u32).cast(),
                                (&mut bt as *mut u32).cast(),
                            ];
                            m1.launch_on(
                                &self.session,
                                raw_stream,
                                "strata_rt_genesis_conv1d_batched",
                                (d_u32.div_ceil(256), 1, 1),
                                (256, 1, 1),
                                &mut cv_args,
                            )?;
                            (&self.d_o_out, &self.d_eng_proj, &self.d_eng_gate)
                        } else {
                            (&self.d_norm, &self.d_norm, &self.d_tok_emb)
                        };

                        ops.f32_to_half(hmix_buf, &self.d_a_f16, td_u32)?;
                        let q_w = self.layers[l]
                            .q_t_f16
                            .as_ref()
                            .unwrap_or(&self.layers[l].k_t_f16);
                        ops.gemm_tc_splitk_async(
                            &self.d_a_f16,
                            q_w,
                            0,
                            0,
                            None,
                            &self.d_q_proj,
                            t_u32,
                            d_u32,
                            d_u32,
                            1,
                            0,
                        )?;
                        if plasticity {
                            ops.f32_to_half(ksrc_buf, &self.d_b_f16, td_u32)?;
                            ops.gemm_tc_splitk_async(
                                &self.d_b_f16,
                                &self.layers[l].k_t_f16,
                                0,
                                0,
                                None,
                                &self.d_k_proj,
                                t_u32,
                                d_u32,
                                d_u32,
                                1,
                                0,
                            )?;
                            ops.f32_to_half(vsrc_buf, &self.d_b_f16, td_u32)?;
                            ops.gemm_tc_splitk_async(
                                &self.d_b_f16,
                                &self.layers[l].v_t_f16,
                                0,
                                0,
                                None,
                                &self.d_v_proj,
                                t_u32,
                                d_u32,
                                d_u32,
                                1,
                                0,
                            )?;
                        }
                        let mut p_qp = self.d_q_proj.as_device_ptr();
                        let mut p_kp = self.d_k_proj.as_device_ptr();
                        let mut p_vp = self.d_v_proj.as_device_ptr();
                        let mut p_hm = hmix_buf.as_device_ptr();
                        let mut p_ew = m1_layer.eta_w.as_device_ptr();
                        let mut p_eb = m1_layer.eta_b.as_device_ptr();
                        let mut p_lw = m1_layer.lam_w.as_device_ptr();
                        let mut p_lb = m1_layer.lam_b.as_device_ptr();
                        let mut p_tq = self.d_ttt_q.as_device_ptr();
                        let mut p_tk = self.d_ttt_k.as_device_ptr();
                        let mut p_tv = self.d_ttt_v.as_device_ptr();
                        let mut p_te = self.d_ttt_eta.as_device_ptr();
                        let mut p_tl = self.d_ttt_lam.as_device_ptr();
                        let mut tu = t_u32;
                        let mut du = d_u32;
                        let mut bp = base_pos as u32;
                        let mut bt = b_ttt_use as u32;
                        let mut fl = u32::from(plasticity)
                            | (u32::from(is_v2_layer) << 1)
                            | (u32::from(self.dual_timescale) << 2);
                        let mut ef = eta_fast;
                        let mut es = eta_slow;
                        let mut tp_args: [*mut c_void; 20] = [
                            (&mut p_qp as *mut CuDevicePtr).cast(),
                            (&mut p_kp as *mut CuDevicePtr).cast(),
                            (&mut p_vp as *mut CuDevicePtr).cast(),
                            (&mut p_hm as *mut CuDevicePtr).cast(),
                            (&mut p_ew as *mut CuDevicePtr).cast(),
                            (&mut p_eb as *mut CuDevicePtr).cast(),
                            (&mut p_lw as *mut CuDevicePtr).cast(),
                            (&mut p_lb as *mut CuDevicePtr).cast(),
                            (&mut p_tq as *mut CuDevicePtr).cast(),
                            (&mut p_tk as *mut CuDevicePtr).cast(),
                            (&mut p_tv as *mut CuDevicePtr).cast(),
                            (&mut p_te as *mut CuDevicePtr).cast(),
                            (&mut p_tl as *mut CuDevicePtr).cast(),
                            (&mut tu as *mut u32).cast(),
                            (&mut du as *mut u32).cast(),
                            (&mut bp as *mut u32).cast(),
                            (&mut bt as *mut u32).cast(),
                            (&mut fl as *mut u32).cast(),
                            (&mut ef as *mut f32).cast(),
                            (&mut es as *mut f32).cast(),
                        ];
                        m1.launch_on(
                            &self.session,
                            raw_stream,
                            "strata_rt_genesis_ttt_prep_batched",
                            (h as u32, t_u32, 1),
                            (32, 1, 1),
                            &mut tp_args,
                        )?;
                        let st_out_ptr = if plasticity {
                            m1.d_ttt_st_tmp.as_device_ptr()
                        } else {
                            0
                        };
                        ops.ttt_plastic_fwd_d32_async(
                            &self.d_ttt_q,
                            &self.d_ttt_k,
                            &self.d_ttt_v,
                            &self.d_ttt_eta,
                            &self.d_ttt_lam,
                            &m1.d_ssm_states[l],
                            &self.d_ttt_out,
                            st_out_ptr,
                            0,
                            h as u32,
                            t_u32,
                            b_ttt_use as u32,
                            0,
                            1,
                            GENESIS_MU,
                            GENESIS_ERR_CLIP_C,
                            GENESIS_SURP_GAMMA,
                            GENESIS_SURP_BETA,
                            GENESIS_SPEC_RHO,
                            GENESIS_ANCHOR_KAPPA,
                        )?;
                        if plasticity {
                            // SAFETY: `d_ttt_st_tmp` matches `ssm_byte_lens[l]`.
                            unsafe {
                                self.session.copy_dtod_async(
                                    m1.d_ssm_states[l].as_device_ptr(),
                                    m1.d_ttt_st_tmp.as_device_ptr(),
                                    m1.ssm_byte_lens[l],
                                    raw_stream,
                                )?;
                            }
                        }
                        let mut p_src = self.d_ttt_out.as_device_ptr();
                        let mut p_nw = m1_layer.ttt_norm_w.as_device_ptr();
                        let mut p_nb = m1_layer.ttt_norm_b.as_device_ptr();
                        let mut p_dst = self.d_norm.as_device_ptr();
                        let mut hu = h as u32;
                        let mut tu2 = t_u32;
                        let mut ln_args: [*mut c_void; 6] = [
                            (&mut p_src as *mut CuDevicePtr).cast(),
                            (&mut p_nw as *mut CuDevicePtr).cast(),
                            (&mut p_nb as *mut CuDevicePtr).cast(),
                            (&mut p_dst as *mut CuDevicePtr).cast(),
                            (&mut hu as *mut u32).cast(),
                            (&mut tu2 as *mut u32).cast(),
                        ];
                        m1.launch_on(
                            &self.session,
                            raw_stream,
                            "strata_rt_genesis_ln32_transpose_batched",
                            (h as u32, t_u32, 1),
                            (32, 1, 1),
                            &mut ln_args,
                        )?;
                    }

                    // Output projection + scaled residual add on GPU.
                    ops.f32_to_half(&self.d_norm, &self.d_a_f16, td_u32)?;
                    ops.gemm_tc_splitk_async(
                        &self.d_a_f16,
                        &self.layers[l].o_t_f16,
                        0,
                        0,
                        None,
                        &self.d_o_out,
                        t_u32,
                        d_u32,
                        d_u32,
                        1,
                        0,
                    )?;
                    let mut px = self.d_x.as_device_ptr();
                    let mut padd = self.d_o_out.as_device_ptr();
                    let mut psc: CuDevicePtr = 0;
                    let mut rsc = res_scale;
                    let mut tot = td_u32;
                    let mut du = d_u32;
                    let mut r1_args: [*mut c_void; 6] = [
                        (&mut px as *mut CuDevicePtr).cast(),
                        (&mut padd as *mut CuDevicePtr).cast(),
                        (&mut psc as *mut CuDevicePtr).cast(),
                        (&mut rsc as *mut f32).cast(),
                        (&mut tot as *mut u32).cast(),
                        (&mut du as *mut u32).cast(),
                    ];
                    m1.launch_on(
                        &self.session,
                        raw_stream,
                        "strata_rt_genesis_resid_scale_batched",
                        (td_u32.div_ceil(256), 1, 1),
                        (256, 1, 1),
                        &mut r1_args,
                    )?;

                    // Pre-FFN RMSNorm + SwiGLU FFN + Down + Scaled Residual on GPU.
                    ops.rmsnorm_fwd(
                        &self.d_x,
                        &self.layers[l].norm2_w,
                        &self.d_norm,
                        &self.d_rrms,
                        t_u32,
                        d_u32,
                        eps,
                    )?;
                    ops.f32_to_half(&self.d_norm, &self.d_a_f16, td_u32)?;
                    match (&self.layers[l].gate_w, &self.layers[l].up_w) {
                        (GpuMat::Fp16 { w_t_f16: g_f16 }, GpuMat::Fp16 { w_t_f16: u_f16 }) => {
                            ops.fused_swiglu_tc_async(
                                &self.d_a_f16,
                                g_f16,
                                u_f16,
                                &self.d_ffn_mid,
                                t_u32,
                                d_u32,
                                f_u32,
                            )?;
                        }
                        (g_mat, u_mat) => {
                            match g_mat {
                                GpuMat::Fp16 { w_t_f16 } => {
                                    ops.gemm_tc_splitk_async(
                                        &self.d_a_f16,
                                        w_t_f16,
                                        0,
                                        0,
                                        None,
                                        &self.d_ffn_mid,
                                        t_u32,
                                        d_u32,
                                        f_u32,
                                        1,
                                        0,
                                    )?;
                                }
                                GpuMat::Ternary2Bit { w_t_u8, .. } => {
                                    ops.t158_twobit_tc(
                                        &self.d_a_f16,
                                        w_t_u8,
                                        &self.d_ffn_mid,
                                        t_u32,
                                        d_u32,
                                        f_u32,
                                    )?;
                                }
                            }
                            match u_mat {
                                GpuMat::Fp16 { w_t_f16 } => {
                                    ops.gemm_tc_splitk_async(
                                        &self.d_a_f16,
                                        w_t_f16,
                                        0,
                                        0,
                                        None,
                                        &self.d_ffn_up,
                                        t_u32,
                                        d_u32,
                                        f_u32,
                                        1,
                                        0,
                                    )?;
                                }
                                GpuMat::Ternary2Bit { w_t_u8, .. } => {
                                    ops.t158_twobit_tc(
                                        &self.d_a_f16,
                                        w_t_u8,
                                        &self.d_ffn_up,
                                        t_u32,
                                        d_u32,
                                        f_u32,
                                    )?;
                                }
                            }
                            let mut pg = self.d_ffn_mid.as_device_ptr();
                            let mut pu = self.d_ffn_up.as_device_ptr();
                            let mut psg = m1_layer.gate_dec.ternary_scales_ptr();
                            let mut psu = m1_layer.up_dec.ternary_scales_ptr();
                            let mut tot_f = tf_u32;
                            let mut fu = f_u32;
                            let mut sw_args: [*mut c_void; 6] = [
                                (&mut pg as *mut CuDevicePtr).cast(),
                                (&mut pu as *mut CuDevicePtr).cast(),
                                (&mut psg as *mut CuDevicePtr).cast(),
                                (&mut psu as *mut CuDevicePtr).cast(),
                                (&mut tot_f as *mut u32).cast(),
                                (&mut fu as *mut u32).cast(),
                            ];
                            m1.launch_on(
                                &self.session,
                                raw_stream,
                                "strata_rt_genesis_swiglu_scale_batched",
                                (tf_u32.div_ceil(256), 1, 1),
                                (256, 1, 1),
                                &mut sw_args,
                            )?;
                        }
                    }

                    ops.f32_to_half(&self.d_ffn_mid, &self.d_ffn_mid_f16, tf_u32)?;
                    match &self.layers[l].down_w {
                        GpuMat::Fp16 { w_t_f16 } => {
                            ops.gemm_tc_splitk_async(
                                &self.d_ffn_mid_f16,
                                w_t_f16,
                                0,
                                0,
                                None,
                                &self.d_ffn_out,
                                t_u32,
                                f_u32,
                                d_u32,
                                1,
                                0,
                            )?;
                        }
                        GpuMat::Ternary2Bit { w_t_u8, .. } => {
                            ops.t158_twobit_tc(
                                &self.d_ffn_mid_f16,
                                w_t_u8,
                                &self.d_ffn_out,
                                t_u32,
                                f_u32,
                                d_u32,
                            )?;
                        }
                    }
                    let mut px2 = self.d_x.as_device_ptr();
                    let mut padd2 = self.d_ffn_out.as_device_ptr();
                    let mut psc2 = m1_layer.down_dec.ternary_scales_ptr();
                    let mut rsc2 = res_scale;
                    let mut tot2 = td_u32;
                    let mut du2 = d_u32;
                    let mut r2_args: [*mut c_void; 6] = [
                        (&mut px2 as *mut CuDevicePtr).cast(),
                        (&mut padd2 as *mut CuDevicePtr).cast(),
                        (&mut psc2 as *mut CuDevicePtr).cast(),
                        (&mut rsc2 as *mut f32).cast(),
                        (&mut tot2 as *mut u32).cast(),
                        (&mut du2 as *mut u32).cast(),
                    ];
                    m1.launch_on(
                        &self.session,
                        raw_stream,
                        "strata_rt_genesis_resid_scale_batched",
                        (td_u32.div_ceil(256), 1, 1),
                        (256, 1, 1),
                        &mut r2_args,
                    )?;
                }

                if end == tokens.len() {
                    // Copy ONLY the final token's hidden row into `m1.d_x` for LM Head + argmax!
                    let last_row_off = ((t - 1) * d * 4) as u64;
                    // SAFETY: `d_x` holds `t * d * 4` bytes; `m1.d_x` holds `d * 4` bytes.
                    unsafe {
                        self.session.copy_dtod_async(
                            m1.d_x.as_device_ptr(),
                            self.d_x.as_device_ptr() + last_row_off,
                            d * 4,
                            raw_stream,
                        )?;
                    }
                }
                Ok(())
            })();
            ops.set_active_stream(ptr::null_mut());
            chunk_res?;
            offset = end;
        }

        m1.finish_lm_head_and_readback(&self.session, want_logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tokens(
        &self,
        ops: &GpuKernelLib<'_>,
        tokens: &[u32],
        state: &mut GpuGenesisState,
        plasticity: bool,
        episodic_cache: bool,
        record_episodic: bool,
        compute_all_logits: bool,
    ) -> Result<(Vec<f32>, f64, usize), RuntimeError> {
        if tokens.is_empty() {
            return Ok((state.logits.clone(), 0.0, 0));
        }
        let mut total_nll = 0.0_f64;
        let mut total_cnt = 0_usize;
        let mut last_logits = state.logits.clone();

        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + MAX_CHUNK_TOKENS).min(tokens.len());
            let chunk = &tokens[offset..end];
            let next_after = tokens.get(end).copied();
            let (logits_last, nll_s, nll_c) = self.run_single_chunk(
                ops,
                chunk,
                next_after,
                state,
                plasticity,
                episodic_cache,
                record_episodic,
                compute_all_logits,
            )?;
            last_logits = logits_last;
            total_nll += nll_s;
            total_cnt += nll_c;
            offset = end;
        }
        state.logits = last_logits.clone();
        Ok((last_logits, total_nll, total_cnt))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_single_chunk(
        &self,
        ops: &GpuKernelLib<'_>,
        tokens: &[u32],
        next_after_chunk: Option<u32>,
        state: &mut GpuGenesisState,
        plasticity: bool,
        episodic_cache: bool,
        record_episodic: bool,
        compute_all_logits: bool,
    ) -> Result<(Vec<f32>, f64, usize), RuntimeError> {
        let t = tokens.len();
        let d = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let h = self.n_heads;
        let f = self.d_ffn;
        let eps = self.cfg.rms_norm_eps.max(1e-6);
        let res_scale = 1.0_f32 / ((2 * self.layers.len().max(1)) as f32).sqrt();
        let base_pos = state.seq_len;

        // 1. Gather token embeddings -> `d_tok_emb` & `d_x` (`[T, D]` FP32).
        let tok_emb_host: Vec<f32> = match &self.embed {
            GpuEmbed::Factorized {
                d_emb,
                tok_cpu,
                up_t_f16,
                ..
            } => {
                let mut e_bot_f16 = Vec::with_capacity(t * *d_emb * 2);
                for &tok in tokens {
                    let tid = (tok as usize) % v;
                    let row = &tok_cpu[tid * *d_emb..(tid + 1) * *d_emb];
                    for &val in row {
                        e_bot_f16.extend_from_slice(&f32_to_f16_bits(val).to_le_bytes());
                    }
                }
                self.d_a_f16.copy_from_host_u8(&e_bot_f16)?;
                ops.gemm_tc_splitk_async(
                    &self.d_a_f16,
                    up_t_f16,
                    0,
                    0,
                    None,
                    &self.d_tok_emb,
                    t as u32,
                    *d_emb as u32,
                    d as u32,
                    1,
                    0,
                )?;
                self.session.synchronize()?;
                self.d_tok_emb.copy_to_host_f32(t * d)?
            }
            GpuEmbed::Dense { embed_cpu, .. } => {
                let mut host = vec![0.0_f32; t * d];
                for (ti, &tok) in tokens.iter().enumerate() {
                    let tid = (tok as usize) % v;
                    host[ti * d..(ti + 1) * d].copy_from_slice(&embed_cpu[tid * d..(tid + 1) * d]);
                }
                self.d_tok_emb.copy_from_host_f32(&host)?;
                host
            }
        };
        self.d_x.copy_from_host_f32(&tok_emb_host)?;

        // Prepare 3-token history for optional Layer-2 0-VRAM Host-RAM Engram.
        let mut hist_prev2 = 0u32;
        let mut hist_prev1 = 0u32;
        if !state.conv_state.is_empty() && state.conv_state[0].len() >= 4 * d + 2 {
            hist_prev2 = state.conv_state[0][4 * d].to_bits();
            hist_prev1 = state.conv_state[0][4 * d + 1].to_bits();
        }
        let mut eng_histories = Vec::with_capacity(t);
        for &tok in tokens {
            eng_histories.push([hist_prev2, hist_prev1, tok]);
            hist_prev2 = hist_prev1;
            hist_prev1 = tok;
        }
        if !state.conv_state.is_empty() && state.conv_state[0].len() >= 4 * d + 2 {
            state.conv_state[0][4 * d] = f32::from_bits(hist_prev2);
            state.conv_state[0][4 * d + 1] = f32::from_bits(hist_prev1);
        }

        let b_ttt_use: usize = if t >= 16 { 16 } else { 1 };
        let mut h_mix_host = vec![0.0_f32; t * d];
        let mut k_src_host = vec![0.0_f32; t * d];
        let mut v_src_host = vec![0.0_f32; t * d];
        let mut ttt_q_host = vec![0.0_f32; h * t * GPU_GENESIS_HEAD_DIM];
        let mut ttt_k_host = vec![0.0_f32; h * t * GPU_GENESIS_HEAD_DIM];
        let mut ttt_v_host = vec![0.0_f32; h * t * GPU_GENESIS_HEAD_DIM];
        let mut ttt_eta_host = vec![0.0_f32; h * t];
        let mut ttt_lam_host = vec![0.0_f32; h * t];
        let mut y_ttt_host = vec![0.0_f32; t * d];
        let mut x_host = tok_emb_host.clone();

        for l in 0..self.layers.len() {
            // Optional `GENESIS-2` Layer-2 0-VRAM Host-RAM Engram Fusion (fused right before `layer_idx`,
            // matching `GenesisScaleModel` and M49 Layer-2 prefetcher!).
            if let Some(eng) = &self.engram
                && l == eng.layer_idx
            {
                let mut gathered_f16 = vec![0u8; t * eng.d_engram * 2];
                let mut acc = vec![0.0_f32; eng.d_engram];
                for (ti, &hist) in eng_histories.iter().enumerate() {
                    acc.fill(0.0);
                    let rids = engram_row_indices_n(hist, eng.num_rows, eng.num_heads);
                    for &rid in &rids {
                        let base = (rid as usize) * eng.d_engram;
                        for (j, slot) in acc.iter_mut().enumerate().take(eng.d_engram) {
                            *slot += f16_bits_to_f32(eng.rows_f16[base + j]);
                        }
                    }
                    let inv_h = 1.0_f32 / (rids.len() as f32);
                    for (j, &val) in acc.iter().enumerate().take(eng.d_engram) {
                        let b = f32_to_f16_bits(val * inv_h).to_le_bytes();
                        let dst = (ti * eng.d_engram + j) * 2;
                        gathered_f16[dst] = b[0];
                        gathered_f16[dst + 1] = b[1];
                    }
                }
                self.d_eng_in_f16.copy_from_host_u8(&gathered_f16)?;
                self.d_x.copy_from_host_f32(&x_host)?;
                ops.f32_to_half(&self.d_x, &self.d_a_f16, (t * d) as u32)?;
                ops.gemm_tc_splitk_async(
                    &self.d_eng_in_f16,
                    &eng.proj_t_f16,
                    0,
                    0,
                    None,
                    &self.d_eng_proj,
                    t as u32,
                    eng.d_engram as u32,
                    d as u32,
                    1,
                    0,
                )?;
                ops.gemm_tc_splitk_async(
                    &self.d_a_f16,
                    &eng.gate_t_f16,
                    0,
                    0,
                    None,
                    &self.d_eng_gate,
                    t as u32,
                    d as u32,
                    d as u32,
                    1,
                    0,
                )?;
                self.session.synchronize()?;
                let ep_host = self.d_eng_proj.copy_to_host_f32(t * d)?;
                let eg_host = self.d_eng_gate.copy_to_host_f32(t * d)?;
                for ti in 0..t {
                    let row = ti * d;
                    for j in 0..d {
                        let g = sigmoid_f32(eg_host[row + j] + eng.gate_b[j]);
                        x_host[row + j] += g * ep_host[row + j];
                    }
                }
                self.d_x.copy_from_host_f32(&x_host)?;
            }

            // 2a. Pre-norm on GPU (`d_x -> d_norm`).
            ops.rmsnorm_fwd(
                &self.d_x,
                &self.layers[l].norm1_w,
                &self.d_norm,
                &self.d_rrms,
                t as u32,
                d as u32,
                eps,
            )?;

            if let (Some(gw), Some(gb)) = (&self.layers[l].rec_g_w, &self.layers[l].rec_g_b) {
                // `GENESIS-2.5` Tier-2 Spine: Tensor Core `StrataGatedRecurrence` (`head_dim=64`)!
                let h_rec = d / 64;
                ops.f32_to_half(&self.d_norm, &self.d_a_f16, (t * d) as u32)?;
                let q_w = self.layers[l]
                    .q_t_f16
                    .as_ref()
                    .unwrap_or(&self.layers[l].k_t_f16);
                ops.gemm_tc_splitk_async(
                    &self.d_a_f16,
                    q_w,
                    0,
                    0,
                    None,
                    &self.d_q_proj,
                    t as u32,
                    d as u32,
                    d as u32,
                    1,
                    0,
                )?;
                ops.gemm_tc_splitk_async(
                    &self.d_a_f16,
                    &self.layers[l].k_t_f16,
                    0,
                    0,
                    None,
                    &self.d_k_proj,
                    t as u32,
                    d as u32,
                    d as u32,
                    1,
                    0,
                )?;
                ops.gemm_tc_splitk_async(
                    &self.d_a_f16,
                    &self.layers[l].v_t_f16,
                    0,
                    0,
                    None,
                    &self.d_v_proj,
                    t as u32,
                    d as u32,
                    d as u32,
                    1,
                    0,
                )?;
                self.session.synchronize()?;
                let n1_host = self.d_norm.copy_to_host_f32(t * d)?;
                let q_proj_host = self.d_q_proj.copy_to_host_f32(t * d)?;
                let k_proj_host = self.d_k_proj.copy_to_host_f32(t * d)?;
                let v_proj_host = self.d_v_proj.copy_to_host_f32(t * d)?;
                let mut rec_g_host = vec![0.0_f32; h_rec * t];
                for hi in 0..h_rec {
                    let h_off = hi * 64;
                    let gw_row = &gw[hi * d..(hi + 1) * d];
                    let gb_val = gb[hi];
                    for ti in 0..t {
                        let dst = (hi * t + ti) * 64;
                        let src = ti * d + h_off;
                        rms_norm_scale_copy_64(
                            &q_proj_host[src..src + 64],
                            0.25,
                            &mut ttt_q_host[dst..dst + 64],
                        );
                        rms_norm_scale_copy_64(
                            &k_proj_host[src..src + 64],
                            0.25,
                            &mut ttt_k_host[dst..dst + 64],
                        );
                        ttt_v_host[dst..dst + 64].copy_from_slice(&v_proj_host[src..src + 64]);
                        let nr = &n1_host[ti * d..(ti + 1) * d];
                        let mut acc = gb_val;
                        for j in 0..d {
                            acc += gw_row[j] * nr[j];
                        }
                        rec_g_host[hi * t + ti] = sigmoid_f32(acc) * 0.33 + 0.65;
                    }
                }
                self.d_ttt_q.copy_from_host_f32(&ttt_q_host)?;
                self.d_ttt_k.copy_from_host_f32(&ttt_k_host)?;
                self.d_ttt_v.copy_from_host_f32(&ttt_v_host)?;
                self.d_ttt_eta.copy_from_host_f32(&rec_g_host)?;
                self.d_ttt_st_in.copy_from_host_f32(&state.ssm_state[l])?;
                ops.gated_recurrence_fwd_async(
                    &self.d_ttt_q,
                    &self.d_ttt_k,
                    &self.d_ttt_v,
                    &self.d_ttt_eta,
                    self.d_ttt_st_in.as_device_ptr(),
                    &self.d_ttt_out,
                    0,
                    self.d_ttt_st_out.as_device_ptr(),
                    1,
                    h_rec as u32,
                    t as u32,
                    64,
                    t >= 32,
                )?;
                self.session.synchronize()?;
                let rec_out_host = self.d_ttt_out.copy_to_host_f32(h_rec * t * 64)?;
                state.ssm_state[l] = self.d_ttt_st_out.copy_to_host_f32(h_rec * 64 * 64)?;
                for ti in 0..t {
                    for hi in 0..h_rec {
                        let src = (hi * t + ti) * 64;
                        let dst = ti * d + hi * 64;
                        y_ttt_host[dst..dst + 64].copy_from_slice(&rec_out_host[src..src + 64]);
                    }
                }
            } else {
                self.session.synchronize()?;
                let n1_host = self.d_norm.copy_to_host_f32(t * d)?;

                // 2b. Causal Conv1d(k=4) + strict causal `(h_mix_{t-1} -> tok_emb_t)` shift.
                let is_v2_layer = self.layers[l].local_conv_w.is_some();
                if let (Some(cw), Some(cb)) =
                    (&self.layers[l].local_conv_w, &self.layers[l].local_conv_b)
                {
                    let cs = &mut state.conv_state[l];
                    let mut prev_h = vec![0.0_f32; d];
                    prev_h.copy_from_slice(&cs[3 * d..4 * d]);
                    for ti in 0..t {
                        let row_off = ti * d;
                        for i in 0..d {
                            let c0 = cs[i];
                            let c1 = cs[d + i];
                            let c2 = cs[2 * d + i];
                            let c3 = n1_host[row_off + i];
                            let w_off = i * 4;
                            let conv_v = cw[w_off] * c0
                                + cw[w_off + 1] * c1
                                + cw[w_off + 2] * c2
                                + cw[w_off + 3] * c3
                                + cb[i];
                            h_mix_host[row_off + i] = c3 + 0.30 * silu_f32(conv_v);
                            cs[i] = c1;
                            cs[d + i] = c2;
                            cs[2 * d + i] = c3;
                        }
                        if b_ttt_use == 1 {
                            k_src_host[row_off..row_off + d].copy_from_slice(&prev_h);
                            v_src_host[row_off..row_off + d]
                                .copy_from_slice(&tok_emb_host[row_off..row_off + d]);
                        }
                        prev_h.copy_from_slice(&h_mix_host[row_off..row_off + d]);
                    }
                    cs[3 * d..4 * d].copy_from_slice(&prev_h);
                    if b_ttt_use > 1 {
                        for ti in 0..t {
                            let row_off = ti * d;
                            if ti > b_ttt_use {
                                let s = (ti - b_ttt_use - 1) * d;
                                k_src_host[row_off..row_off + d]
                                    .copy_from_slice(&h_mix_host[s..s + d]);
                                let sv = (ti - b_ttt_use) * d;
                                v_src_host[row_off..row_off + d]
                                    .copy_from_slice(&tok_emb_host[sv..sv + d]);
                            } else {
                                k_src_host[row_off..row_off + d].fill(0.0);
                                v_src_host[row_off..row_off + d].fill(0.0);
                            }
                        }
                    }
                } else {
                    h_mix_host.copy_from_slice(&n1_host);
                    k_src_host.copy_from_slice(&n1_host);
                    v_src_host.copy_from_slice(&tok_emb_host);
                }

                // 2c. Slow Q/K/V projections on GPU Tensor Cores (`strata_rt_gemm_tc_splitk`).
                self.d_norm.copy_from_host_f32(&h_mix_host)?;
                ops.f32_to_half(&self.d_norm, &self.d_a_f16, (t * d) as u32)?;
                let q_w = self.layers[l]
                    .q_t_f16
                    .as_ref()
                    .unwrap_or(&self.layers[l].k_t_f16);
                ops.gemm_tc_splitk_async(
                    &self.d_a_f16,
                    q_w,
                    0,
                    0,
                    None,
                    &self.d_q_proj,
                    t as u32,
                    d as u32,
                    d as u32,
                    1,
                    0,
                )?;

                if plasticity {
                    self.d_norm.copy_from_host_f32(&k_src_host)?;
                    ops.f32_to_half(&self.d_norm, &self.d_b_f16, (t * d) as u32)?;
                    ops.gemm_tc_splitk_async(
                        &self.d_b_f16,
                        &self.layers[l].k_t_f16,
                        0,
                        0,
                        None,
                        &self.d_k_proj,
                        t as u32,
                        d as u32,
                        d as u32,
                        1,
                        0,
                    )?;
                    self.d_norm.copy_from_host_f32(&v_src_host)?;
                    ops.f32_to_half(&self.d_norm, &self.d_b_f16, (t * d) as u32)?;
                    ops.gemm_tc_splitk_async(
                        &self.d_b_f16,
                        &self.layers[l].v_t_f16,
                        0,
                        0,
                        None,
                        &self.d_v_proj,
                        t as u32,
                        d as u32,
                        d as u32,
                        1,
                        0,
                    )?;
                }
                self.session.synchronize()?;
                let q_proj_host = self.d_q_proj.copy_to_host_f32(t * d)?;
                let k_proj_host = if plasticity {
                    self.d_k_proj.copy_to_host_f32(t * d)?
                } else {
                    Vec::new()
                };
                let v_proj_host = if plasticity {
                    self.d_v_proj.copy_to_host_f32(t * d)?
                } else {
                    Vec::new()
                };

                // 2d. Format `[H, T, 32]` L2-normalized Q/K/V + adaptive (or Dual-Timescale GENESIS-3) `eta`/`lam`.
                let half_h = h / 2;
                let eta_fast_cfg = if self.cfg.eta_max_fast > 0.0 {
                    self.cfg.eta_max_fast
                } else {
                    GENESIS_ETA_MAX_V2
                };
                let eta_slow_cfg = if self.cfg.eta_max_slow > 0.0 {
                    self.cfg.eta_max_slow
                } else {
                    GENESIS_ETA_MAX_SLOW_V3
                };
                for hi in 0..h {
                    let (eta_max, lam_min, lam_max) = if self.dual_timescale && half_h > 0 {
                        if hi >= half_h {
                            (
                                eta_slow_cfg,
                                GENESIS_LAM_MIN_SLOW_V3,
                                GENESIS_LAM_MAX_SLOW_V3,
                            )
                        } else {
                            (eta_fast_cfg, GENESIS_LAM_MIN_FAST_V3, GENESIS_LAM_MAX_V2)
                        }
                    } else if is_v2_layer {
                        (eta_fast_cfg, GENESIS_LAM_MIN_V2, GENESIS_LAM_MAX_V2)
                    } else {
                        (
                            GENESIS_ETA_MAX_LEGACY,
                            GENESIS_LAM_MIN_LEGACY,
                            GENESIS_LAM_MAX_LEGACY,
                        )
                    };
                    let h_off = hi * GPU_GENESIS_HEAD_DIM;
                    let eta_w_row = &self.layers[l].eta_w[hi * d..(hi + 1) * d];
                    let lam_w_row = &self.layers[l].lam_w[hi * d..(hi + 1) * d];
                    let eta_b_val = self.layers[l].eta_b[hi];
                    let lam_b_val = self.layers[l].lam_b[hi];
                    for ti in 0..t {
                        let dst = (hi * t + ti) * GPU_GENESIS_HEAD_DIM;
                        let src = ti * d + h_off;
                        l2_norm_copy_32(
                            &q_proj_host[src..src + 32],
                            &mut ttt_q_host[dst..dst + 32],
                        );
                        let valid = if !plasticity {
                            false
                        } else if is_v2_layer && b_ttt_use > 1 {
                            ti > b_ttt_use
                        } else if is_v2_layer {
                            base_pos + ti > 0
                        } else {
                            true
                        };
                        if valid {
                            l2_norm_copy_32(
                                &k_proj_host[src..src + 32],
                                &mut ttt_k_host[dst..dst + 32],
                            );
                            l2_norm_copy_32(
                                &v_proj_host[src..src + 32],
                                &mut ttt_v_host[dst..dst + 32],
                            );
                            let hm_row = &h_mix_host[ti * d..(ti + 1) * d];
                            let mut er = eta_b_val;
                            let mut lr = lam_b_val;
                            for j in 0..d {
                                let hv = hm_row[j];
                                er += eta_w_row[j] * hv;
                                lr += lam_w_row[j] * hv;
                            }
                            ttt_eta_host[hi * t + ti] = eta_max * sigmoid_f32(er);
                            ttt_lam_host[hi * t + ti] =
                                lam_min + (lam_max - lam_min) * sigmoid_f32(lr);
                        } else {
                            ttt_k_host[dst..dst + 32].fill(0.0);
                            ttt_v_host[dst..dst + 32].fill(0.0);
                            ttt_eta_host[hi * t + ti] = 0.0;
                            ttt_lam_host[hi * t + ti] = 1.0;
                        }
                    }
                }

                // 2e. M86 Living Weights SRAM PTX kernel (`strata_rt_ttt_plastic_fwd_d32`)!
                self.d_ttt_q.copy_from_host_f32(&ttt_q_host)?;
                self.d_ttt_k.copy_from_host_f32(&ttt_k_host)?;
                self.d_ttt_v.copy_from_host_f32(&ttt_v_host)?;
                self.d_ttt_eta.copy_from_host_f32(&ttt_eta_host)?;
                self.d_ttt_lam.copy_from_host_f32(&ttt_lam_host)?;
                self.d_ttt_st_in.copy_from_host_f32(&state.ssm_state[l])?;
                let state_out_ptr = if plasticity {
                    self.d_ttt_st_out.as_device_ptr()
                } else {
                    0
                };
                ops.ttt_plastic_fwd_d32_async(
                    &self.d_ttt_q,
                    &self.d_ttt_k,
                    &self.d_ttt_v,
                    &self.d_ttt_eta,
                    &self.d_ttt_lam,
                    &self.d_ttt_st_in,
                    &self.d_ttt_out,
                    state_out_ptr,
                    0,
                    h as u32,
                    t as u32,
                    b_ttt_use as u32,
                    0,
                    1,
                    GENESIS_MU,
                    GENESIS_ERR_CLIP_C,
                    GENESIS_SURP_GAMMA,
                    GENESIS_SURP_BETA,
                    GENESIS_SPEC_RHO,
                    GENESIS_ANCHOR_KAPPA,
                )?;
                self.session.synchronize()?;
                let ttt_out_host = self
                    .d_ttt_out
                    .copy_to_host_f32(h * t * GPU_GENESIS_HEAD_DIM)?;
                if plasticity {
                    state.ssm_state[l] = self
                        .d_ttt_st_out
                        .copy_to_host_f32(state.ssm_state[l].len())?;
                }

                // 2f. Head LayerNorm(32) + transpose `[H, T, 32] -> [T, D]`.
                let nw = &self.layers[l].ttt_norm_w;
                let nb = &self.layers[l].ttt_norm_b;
                for ti in 0..t {
                    for hi in 0..h {
                        let src = (hi * t + ti) * GPU_GENESIS_HEAD_DIM;
                        let dst = ti * d + hi * GPU_GENESIS_HEAD_DIM;
                        layernorm_copy_32(
                            &ttt_out_host[src..src + 32],
                            nw,
                            nb,
                            &mut y_ttt_host[dst..dst + 32],
                        );
                    }
                }
            }
            self.d_norm.copy_from_host_f32(&y_ttt_host)?;
            ops.f32_to_half(&self.d_norm, &self.d_a_f16, (t * d) as u32)?;
            ops.gemm_tc_splitk_async(
                &self.d_a_f16,
                &self.layers[l].o_t_f16,
                0,
                0,
                None,
                &self.d_o_out,
                t as u32,
                d as u32,
                d as u32,
                1,
                0,
            )?;
            self.session.synchronize()?;
            let add_host = self.d_o_out.copy_to_host_f32(t * d)?;
            for i in 0..t * d {
                x_host[i] += res_scale * add_host[i];
            }
            self.d_x.copy_from_host_f32(&x_host)?;

            // 2g. Pre-FFN RMSNorm + SwiGLU TC GEMM (FP16 or `0.25 B/param` TwoBitFast Ternary) + Down TC GEMM.
            ops.rmsnorm_fwd(
                &self.d_x,
                &self.layers[l].norm2_w,
                &self.d_norm,
                &self.d_rrms,
                t as u32,
                d as u32,
                eps,
            )?;
            ops.f32_to_half(&self.d_norm, &self.d_a_f16, (t * d) as u32)?;
            match (&self.layers[l].gate_w, &self.layers[l].up_w) {
                (GpuMat::Fp16 { w_t_f16: g_f16 }, GpuMat::Fp16 { w_t_f16: u_f16 }) => {
                    ops.fused_swiglu_tc_async(
                        &self.d_a_f16,
                        g_f16,
                        u_f16,
                        &self.d_ffn_mid,
                        t as u32,
                        d as u32,
                        f as u32,
                    )?;
                }
                (g_mat, u_mat) => {
                    let g_scales = match g_mat {
                        GpuMat::Fp16 { w_t_f16 } => {
                            ops.gemm_tc_splitk_async(
                                &self.d_a_f16,
                                w_t_f16,
                                0,
                                0,
                                None,
                                &self.d_ffn_mid,
                                t as u32,
                                d as u32,
                                f as u32,
                                1,
                                0,
                            )?;
                            None
                        }
                        GpuMat::Ternary2Bit { w_t_u8, row_scales } => {
                            ops.t158_twobit_tc(
                                &self.d_a_f16,
                                w_t_u8,
                                &self.d_ffn_mid,
                                t as u32,
                                d as u32,
                                f as u32,
                            )?;
                            Some(row_scales.as_slice())
                        }
                    };
                    let u_scales = match u_mat {
                        GpuMat::Fp16 { w_t_f16 } => {
                            ops.gemm_tc_splitk_async(
                                &self.d_a_f16,
                                w_t_f16,
                                0,
                                0,
                                None,
                                &self.d_ffn_up,
                                t as u32,
                                d as u32,
                                f as u32,
                                1,
                                0,
                            )?;
                            None
                        }
                        GpuMat::Ternary2Bit { w_t_u8, row_scales } => {
                            ops.t158_twobit_tc(
                                &self.d_a_f16,
                                w_t_u8,
                                &self.d_ffn_up,
                                t as u32,
                                d as u32,
                                f as u32,
                            )?;
                            Some(row_scales.as_slice())
                        }
                    };
                    self.session.synchronize()?;
                    let mut g_host = self.d_ffn_mid.copy_to_host_f32(t * f)?;
                    let u_host = self.d_ffn_up.copy_to_host_f32(t * f)?;
                    for ti in 0..t {
                        let base = ti * f;
                        for j in 0..f {
                            let gv = g_host[base + j] * g_scales.map_or(1.0, |s| s[j]);
                            let uv = u_host[base + j] * u_scales.map_or(1.0, |s| s[j]);
                            let sig = 1.0_f32 / (1.0_f32 + (-gv.clamp(-20.0, 20.0)).exp());
                            g_host[base + j] = (gv * sig) * uv;
                        }
                    }
                    self.d_ffn_mid.copy_from_host_f32(&g_host)?;
                }
            }
            ops.f32_to_half(&self.d_ffn_mid, &self.d_ffn_mid_f16, (t * f) as u32)?;
            let down_scales = match &self.layers[l].down_w {
                GpuMat::Fp16 { w_t_f16 } => {
                    ops.gemm_tc_splitk_async(
                        &self.d_ffn_mid_f16,
                        w_t_f16,
                        0,
                        0,
                        None,
                        &self.d_ffn_out,
                        t as u32,
                        f as u32,
                        d as u32,
                        1,
                        0,
                    )?;
                    None
                }
                GpuMat::Ternary2Bit { w_t_u8, row_scales } => {
                    ops.t158_twobit_tc(
                        &self.d_ffn_mid_f16,
                        w_t_u8,
                        &self.d_ffn_out,
                        t as u32,
                        f as u32,
                        d as u32,
                    )?;
                    Some(row_scales.as_slice())
                }
            };
            self.session.synchronize()?;
            let add_ffn = self.d_ffn_out.copy_to_host_f32(t * d)?;
            if let Some(ds) = down_scales {
                for ti in 0..t {
                    let base = ti * d;
                    for j in 0..d {
                        x_host[base + j] += res_scale * ds[j] * add_ffn[base + j];
                    }
                }
            } else {
                for i in 0..t * d {
                    x_host[i] += res_scale * add_ffn[i];
                }
            }

            self.d_x.copy_from_host_f32(&x_host)?;
        }

        // 3. Final RMSNorm + LM Head (compute all T rows if NLL requested, else only final row!).
        state.hidden.copy_from_slice(&x_host[(t - 1) * d..t * d]);
        let rows_for_logits = if compute_all_logits { t } else { 1 };
        if !compute_all_logits {
            self.d_x.copy_from_host_f32(&state.hidden)?;
        }
        ops.rmsnorm_fwd(
            &self.d_x,
            &self.norm_f_w,
            &self.d_norm,
            &self.d_rrms,
            rows_for_logits as u32,
            d as u32,
            eps,
        )?;
        ops.f32_to_half(&self.d_norm, &self.d_a_f16, (rows_for_logits * d) as u32)?;

        let v_pad = match &self.embed {
            GpuEmbed::Factorized {
                d_emb,
                tok_t_f16,
                up_f16,
                v_pad,
                ..
            } => {
                ops.gemm_tc_splitk_async(
                    &self.d_a_f16,
                    up_f16,
                    0,
                    0,
                    None,
                    &self.d_h_bot,
                    rows_for_logits as u32,
                    d as u32,
                    *d_emb as u32,
                    1,
                    0,
                )?;
                ops.f32_to_half(
                    &self.d_h_bot,
                    &self.d_h_bot_f16,
                    (rows_for_logits * *d_emb) as u32,
                )?;
                ops.gemm_tc_splitk_async(
                    &self.d_h_bot_f16,
                    tok_t_f16,
                    0,
                    0,
                    None,
                    &self.d_logits,
                    rows_for_logits as u32,
                    *d_emb as u32,
                    *v_pad as u32,
                    1,
                    0,
                )?;
                *v_pad
            }
            GpuEmbed::Dense {
                lm_head_t_f16,
                v_pad,
                ..
            } => {
                ops.gemm_tc_splitk_async(
                    &self.d_a_f16,
                    lm_head_t_f16,
                    0,
                    0,
                    None,
                    &self.d_logits,
                    rows_for_logits as u32,
                    d as u32,
                    *v_pad as u32,
                    1,
                    0,
                )?;
                *v_pad
            }
        };

        self.session.synchronize()?;
        let mut all_logits = self.d_logits.copy_to_host_f32(rows_for_logits * v_pad)?;

        let use_episodic = plasticity && episodic_cache;
        let do_record = use_episodic && record_episodic;
        let mut nll_sum = 0.0_f64;
        let mut nll_count = 0_usize;

        for (ti, &tok) in tokens.iter().enumerate() {
            let abs_pos = base_pos + ti;
            // Strictly causal: record `prev_ctx -> tok` ONLY when mutating session & prior context exists!
            if do_record && abs_pos >= 3 {
                record_episodic_token(
                    &mut state.episodic_ngrams,
                    state.episodic_ctx,
                    tok,
                    abs_pos >= 4,
                );
            }
            // Shift `tok` into the 4-token context ring `[c0, c1, c2, c3]`
            state.episodic_ctx[0] = state.episodic_ctx[1];
            state.episodic_ctx[1] = state.episodic_ctx[2];
            state.episodic_ctx[2] = state.episodic_ctx[3];
            state.episodic_ctx[3] = tok;

            let row_idx_opt = if compute_all_logits {
                Some(ti)
            } else if ti + 1 == t {
                Some(0)
            } else {
                None
            };
            if let Some(r_idx) = row_idx_opt {
                let row = &mut all_logits[r_idx * v_pad..r_idx * v_pad + v];
                if use_episodic && !state.episodic_ngrams.is_empty() {
                    blend_episodic_logits(&state.episodic_ngrams, state.episodic_ctx, row);
                }
                if compute_all_logits {
                    let target_opt = if ti + 1 < t {
                        Some(tokens[ti + 1] as usize)
                    } else {
                        next_after_chunk.map(|x| x as usize)
                    };
                    if let Some(tgt) = target_opt
                        && tgt < v
                    {
                        nll_sum += cross_entropy_row(row, tgt);
                        nll_count += 1;
                    }
                }
            }
        }
        let last_off = (rows_for_logits - 1) * v_pad;
        let last_logits = all_logits[last_off..last_off + v].to_vec();
        state.seq_len += t;
        Ok((last_logits, nll_sum, nll_count))
    }
}

/// Exact SplitMix64 4-gram and 3-gram context hashes for 0-VRAM session episodic recall.
#[inline]
pub fn episodic_keys_4_and_3(ctx: [u32; 4]) -> (u64, u64) {
    let k01 = (u64::from(ctx[0]) << 32) ^ u64::from(ctx[1]);
    let k23 = (u64::from(ctx[2]) << 32) ^ u64::from(ctx[3]);
    let key4 = splitmix64(k01 ^ splitmix64(k23) ^ 0x4745_4e33_4550_3447) | 1;
    let key3 = splitmix64(
        (u64::from(ctx[1]) << 32)
            ^ u64::from(ctx[2])
            ^ u64::from(ctx[3]).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ 0x4745_4e33_4550_3347,
    ) & !1u64;
    (key4, key3)
}

/// Strictly causal update of the bounded 0-VRAM Host-RAM session episodic associative table.
pub fn record_episodic_token(
    table: &mut BTreeMap<u64, Vec<(u32, u16)>>,
    ctx: [u32; 4],
    next_tok: u32,
    has_4gram: bool,
) {
    let (key4, key3) = episodic_keys_4_and_3(ctx);
    let keys: [Option<u64>; 2] = [if has_4gram { Some(key4) } else { None }, Some(key3)];
    for k_opt in keys {
        let Some(key) = k_opt else { continue };
        if !table.contains_key(&key) && table.len() >= MAX_EPISODIC_KEYS {
            continue;
        }
        let entry = table.entry(key).or_default();
        if let Some((_, cnt)) = entry.iter_mut().find(|(t, _)| *t == next_tok) {
            *cnt = cnt.saturating_add(1);
        } else if entry.len() < 4 {
            entry.push((next_tok, 1));
        } else if let Some(min_slot) = entry.iter_mut().min_by_key(|(_, c)| *c)
            && min_slot.1 <= 1
        {
            *min_slot = (next_tok, 1);
        }
    }
}

/// Exact Neural-Cache log-probability interpolation (`p_eff = (1 - alpha) * p_neural + alpha * p_ep`)
/// over matched 4-gram / 3-gram prior session continuations (0 B GPU VRAM, strictly causal!).
pub fn blend_episodic_logits(
    table: &BTreeMap<u64, Vec<(u32, u16)>>,
    ctx: [u32; 4],
    logits: &mut [f32],
) {
    let (key4, key3) = episodic_keys_4_and_3(ctx);
    let (hits, alpha_cap, smooth) = if let Some(h4) = table.get(&key4) {
        (h4, 0.72_f64, 1.0_f64)
    } else if let Some(h3) = table.get(&key3) {
        (h3, 0.45_f64, 2.0_f64)
    } else {
        return;
    };
    let tot_cnt: f64 = hits.iter().map(|(_, c)| f64::from(*c)).sum();
    if tot_cnt <= 0.0 || logits.is_empty() {
        return;
    }
    let alpha = alpha_cap * (tot_cnt / (tot_cnt + smooth));
    let one_minus = 1.0 - alpha;

    let mut max_v = f32::NEG_INFINITY;
    for &x in logits.iter() {
        if x > max_v {
            max_v = x;
        }
    }
    let mut sum_exp = 0.0_f64;
    for &x in logits.iter() {
        sum_exp += f64::from((x - max_v).exp());
    }
    let lse = f64::from(max_v) + sum_exp.max(1e-30).ln();
    let log_one_minus = one_minus.ln();

    // Scale all neural log-probs by `(1 - alpha)` in log-space, then add `alpha * p_ep` for matched tokens!
    for x in logits.iter_mut() {
        *x = (f64::from(*x) - lse + log_one_minus) as f32;
    }
    for &(tok, cnt) in hits {
        let idx = tok as usize;
        if idx < logits.len() {
            let p_n = f64::from(logits[idx]).exp();
            let p_e = alpha * (f64::from(cnt) / tot_cnt);
            logits[idx] = (p_n + p_e).max(1e-30).ln() as f32;
        }
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x.clamp(-20.0, 20.0)).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

fn rms_norm_scale_copy_64(src: &[f32], scale: f32, dst: &mut [f32]) {
    let mut ss = 0.0_f32;
    for &v in src.iter().take(64) {
        ss += v * v;
    }
    let inv = scale / (ss / 64.0_f32 + 1e-6_f32).sqrt();
    for i in 0..64 {
        dst[i] = src[i] * inv;
    }
}

fn l2_norm_copy_32(src: &[f32], dst: &mut [f32]) {
    let mut ss = 0.0_f32;
    for &v in src.iter().take(GPU_GENESIS_HEAD_DIM) {
        ss += v * v;
    }
    let inv = 1.0_f32 / (ss + 1e-10_f32).sqrt();
    for i in 0..GPU_GENESIS_HEAD_DIM {
        dst[i] = src[i] * inv;
    }
}

fn layernorm_copy_32(src: &[f32], w: &[f32], b: &[f32], dst: &mut [f32]) {
    let mut mean = 0.0_f32;
    for &v in src.iter().take(GPU_GENESIS_HEAD_DIM) {
        mean += v;
    }
    mean /= GPU_GENESIS_HEAD_DIM as f32;
    let mut var = 0.0_f32;
    for &v in src.iter().take(GPU_GENESIS_HEAD_DIM) {
        let diff = v - mean;
        var += diff * diff;
    }
    let inv = 1.0_f32 / (var / (GPU_GENESIS_HEAD_DIM as f32) + 1e-5_f32).sqrt();
    for i in 0..GPU_GENESIS_HEAD_DIM {
        dst[i] = (src[i] - mean) * inv * w[i] + b[i];
    }
}

fn cross_entropy_row(logits: &[f32], target: usize) -> f64 {
    let mut max_v = f32::NEG_INFINITY;
    for &x in logits {
        if x > max_v {
            max_v = x;
        }
    }
    let mut sum_exp = 0.0_f64;
    for &x in logits {
        sum_exp += f64::from((x - max_v).exp());
    }
    let lse = f64::from(max_v) + sum_exp.max(1e-30).ln();
    lse - f64::from(logits[target])
}

fn apply_repetition_penalty(logits: &mut [f32], recent: &[u32], penalty: f32) {
    let p = penalty.clamp(1.0, 2.5);
    for &tok in recent {
        let idx = tok as usize;
        if let Some(slot) = logits.get_mut(idx) {
            if *slot > 0.0 {
                *slot /= p;
            } else {
                *slot *= p;
            }
        }
    }
}

fn sample_logits(logits: &[f32], temperature: f32, top_p: f32, seed: u64) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if temperature <= 1e-4 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return best_idx as u32;
    }
    let inv_t = 1.0_f32 / temperature.max(1e-4);
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        max_l = max_l.max(v * inv_t);
    }
    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, (v * inv_t - max_l).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-12);
    for (_, p) in &mut probs {
        *p /= sum;
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let p_lim = top_p.clamp(0.01, 1.0);
    let mut keep = Vec::new();
    let mut cum = 0.0_f32;
    for (idx, p) in probs {
        keep.push((idx, p));
        cum += p;
        if cum >= p_lim {
            break;
        }
    }
    let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let u = (((x >> 40) as f32) / (1u64 << 24) as f32) * cum;
    let mut run = 0.0_f32;
    for (idx, p) in &keep {
        run += *p;
        if u <= run {
            return *idx as u32;
        }
    }
    keep.first().map_or(0, |(idx, _)| *idx as u32)
}
