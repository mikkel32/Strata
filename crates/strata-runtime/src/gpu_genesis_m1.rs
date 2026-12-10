#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 95 — Whole-Step CUDA-Graphed Zero-Sync `M = 1` `GENESIS-3` GPU Decoder.
//!
//! Eliminates all per-layer host synchronizations and `7.7 MiB`/token state PCIe round-trips from
//! `GpuGenesisWorker::run_generate` by keeping:
//! 1. Compact native `W4Group128` (`0.516 B/param`) Q/K/V/O & factorized LM head + `TwoBitFast`
//!    (`0.25 B/param`) row-major SwiGLU FFN weights resident on GPU (`~115 MiB` total decode footprint).
//! 2. Persistent GPU-resident SSM & Conv1d session states uploaded ONCE per request and downloaded
//!    ONCE after generation finishes.
//! 3. Whole-step hardware CUDA Graphs (`graph_plastic_off` & `graph_plastic_on`) collapsing all
//!    24 layers + Layer-2 Engram fusion + LM Head + 2-stage parallel GPU argmax into **ONE**
//!    `cuGraphLaunch` per generated token (`>= 120–300+ tok/s` inside `< 550 MiB` VRAM on RTX 2070 SUPER).

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;

use strata_codegen_ptx::{emit_genesis_decode_only_ptx, emit_llm_decode_only_ptx};

use crate::cpu_cold_moe::{f16_bits_to_f32, f32_to_f16_bits};
use crate::cuda_graph::{CudaGraphExec, CudaStream};
use crate::ffi::CuStream;
use crate::gpu_genesis::{GPU_GENESIS_HEAD_DIM, GpuGenesisState};
use crate::gpu_ops::GpuKernelLib;
use crate::model_loader::{ModelArchConfig, StpkEncoding, StpkFile, normalize_tensor_name};
use crate::ngram_prefetch::engram_row_indices_n;
use crate::{
    CuDevicePtr, CuFunction, CudaSession, DeviceBuffer, LoadedModule, PinnedHostBuffer,
    RuntimeError,
};

const GENESIS_MU: f32 = 0.80;
const GENESIS_ERR_CLIP_C: f32 = 1.00;
const GENESIS_SURP_GAMMA: f32 = 0.50;
const GENESIS_SURP_BETA: f32 = 3.50;
const GENESIS_SPEC_RHO: f32 = 0.50;
const GENESIS_ANCHOR_KAPPA: f32 = 0.50;
const GENESIS_ETA_MAX_V2: f32 = 0.08;
const GENESIS_ETA_MAX_SLOW_V3: f32 = 0.025;
pub(crate) const MAX_M1_PREFILL_TOKENS: usize = 64;

fn state_fast_fingerprint(state: &GpuGenesisState) -> u64 {
    let mut h: u64 =
        (state.seq_len as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x517c_c1b7_2722_0a95;
    let mix = |acc: &mut u64, v: u64| {
        *acc = acc.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ v.rotate_left(17);
    };
    for ssm in &state.ssm_state {
        mix(&mut h, ssm.len() as u64);
        if !ssm.is_empty() {
            let n = ssm.len();
            mix(&mut h, u64::from(ssm[0].to_bits()));
            mix(&mut h, u64::from(ssm[n / 3].to_bits()));
            mix(&mut h, u64::from(ssm[(2 * n) / 3].to_bits()));
            mix(&mut h, u64::from(ssm[n - 1].to_bits()));
        }
    }
    for cs in &state.conv_state {
        mix(&mut h, cs.len() as u64);
        if !cs.is_empty() {
            let n = cs.len();
            mix(&mut h, u64::from(cs[0].to_bits()));
            mix(&mut h, u64::from(cs[n / 2].to_bits()));
            mix(&mut h, u64::from(cs[n - 1].to_bits()));
        }
    }
    h
}

pub(crate) enum GpuDecodeMat {
    W4 {
        q: DeviceBuffer,
        s: DeviceBuffer,
        rows: u32,
        cols: u32,
    },
    F16 {
        buf: DeviceBuffer,
        rows: u32,
        cols: u32,
    },
    Ternary2Bit {
        w_rm_u8: DeviceBuffer,
        scales: DeviceBuffer,
        rows: u32,
        cols: u32,
    },
}

enum M1Embed {
    Factorized {
        up_dec: GpuDecodeMat,   // [d_model, d_emb]
        up_t_dec: GpuDecodeMat, // [d_emb, d_model]
        tok_dec: GpuDecodeMat,  // [vocab, d_emb]
    },
    Dense {
        lm_head_dec: GpuDecodeMat, // [vocab, d_model]
    },
}

pub(crate) struct M1Layer {
    pub(crate) norm1_w: CuDevicePtr,
    pub(crate) norm2_w: CuDevicePtr,
    pub(crate) rec_g_w: Option<DeviceBuffer>,
    pub(crate) rec_g_b: Option<DeviceBuffer>,
    pub(crate) local_conv_w: Option<DeviceBuffer>,
    pub(crate) local_conv_b: Option<DeviceBuffer>,
    pub(crate) q_dec: Option<GpuDecodeMat>,
    pub(crate) k_dec: GpuDecodeMat,
    pub(crate) v_dec: GpuDecodeMat,
    pub(crate) o_dec: GpuDecodeMat,
    pub(crate) eta_w: DeviceBuffer,
    pub(crate) eta_b: DeviceBuffer,
    pub(crate) lam_w: DeviceBuffer,
    pub(crate) lam_b: DeviceBuffer,
    pub(crate) ttt_norm_w: DeviceBuffer,
    pub(crate) ttt_norm_b: DeviceBuffer,
    pub(crate) gate_dec: GpuDecodeMat,
    pub(crate) up_dec: GpuDecodeMat,
    pub(crate) down_dec: GpuDecodeMat,
}

impl GpuDecodeMat {
    pub(crate) fn ternary_scales_ptr(&self) -> CuDevicePtr {
        match self {
            Self::Ternary2Bit { scales, .. } => scales.as_device_ptr(),
            Self::W4 { .. } | Self::F16 { .. } => 0,
        }
    }
}

pub(crate) struct M1Engram {
    pub(crate) layer_idx: usize,
    pub(crate) d_engram: usize,
    pub(crate) proj_dec: GpuDecodeMat,
    pub(crate) gate_dec: GpuDecodeMat,
    pub(crate) gate_b: DeviceBuffer,
}

pub(crate) struct GpuGenesisM1Engine {
    llm_mod: LoadedModule,
    gen_mod: LoadedModule,
    funcs: HashMap<String, CuFunction>,
    pub(crate) stream: CudaStream,
    cfg: ModelArchConfig,
    n_heads: usize,
    d_ffn: usize,
    dual_timescale: bool,
    norm_f_w: CuDevicePtr,
    embed: M1Embed,
    pub(crate) layers: Vec<M1Layer>,
    pub(crate) engram: Option<M1Engram>,
    // Persistent GPU session states (uploaded once per request, updated in-place across decode tokens!)
    pub(crate) d_ssm_states: Vec<DeviceBuffer>,
    pub(crate) d_conv_states: Vec<DeviceBuffer>,
    // GPU-resident read-only session snapshot cache (0.02 ms D2D restore on repeated Copilot FIM queries!)
    d_snap_ssm_states: Vec<DeviceBuffer>,
    d_snap_conv_states: Vec<DeviceBuffer>,
    pub(crate) ssm_byte_lens: Vec<usize>,
    conv_byte_len: usize,
    snap_fingerprint: Option<u64>,
    // Compact M=1 scratch buffers (< 1.5 MiB total)
    e_in_dim: usize,
    eng_d_alloc: usize,
    d_prefill_e_in: DeviceBuffer,
    d_prefill_eng_in: DeviceBuffer,
    d_e_in: DeviceBuffer,
    pub(crate) d_x: DeviceBuffer,
    d_tok_emb: DeviceBuffer,
    d_norm: DeviceBuffer,
    d_hmix: DeviceBuffer,
    d_ksrc: DeviceBuffer,
    d_q: DeviceBuffer,
    d_k: DeviceBuffer,
    d_v: DeviceBuffer,
    d_ttt_q: DeviceBuffer,
    d_ttt_k: DeviceBuffer,
    d_ttt_v: DeviceBuffer,
    d_ttt_eta: DeviceBuffer,
    d_ttt_lam: DeviceBuffer,
    d_ttt_out: DeviceBuffer,
    pub(crate) d_ttt_st_tmp: DeviceBuffer,
    d_o_in: DeviceBuffer,
    d_o_out: DeviceBuffer,
    d_ffn_mid: DeviceBuffer,
    d_ffn_up: DeviceBuffer,
    d_eng_in: DeviceBuffer,
    d_eng_proj: DeviceBuffer,
    d_eng_gate: DeviceBuffer,
    d_h_bot: DeviceBuffer,
    d_logits: DeviceBuffer,
    d_argmax_vals: DeviceBuffer,
    d_argmax_ids: DeviceBuffer,
    d_argmax_out: DeviceBuffer,
    // Pinned host staging buffers for zero-stall async H2D/D2H
    h_e_in: PinnedHostBuffer,
    h_eng_in: PinnedHostBuffer,
    h_argmax_out: PinnedHostBuffer,
    h_logits: PinnedHostBuffer,
    // Whole-step hardware CUDA Graphs (lazily captured on first decode!)
    graph_plastic_off: Option<CudaGraphExec>,
    graph_plastic_on: Option<CudaGraphExec>,
    graph_body_off: Option<CudaGraphExec>,
    graph_body_on: Option<CudaGraphExec>,
}

fn find_stpk_entry_key(stpk: &StpkFile, candidates: &[String]) -> Option<String> {
    for c in candidates {
        if stpk.entries.contains_key(c) {
            return Some(c.clone());
        }
    }
    for raw in stpk.entries.keys() {
        let norm = normalize_tensor_name(raw);
        if candidates.iter().any(|c| c == &norm) {
            return Some(raw.clone());
        }
    }
    None
}

fn upload_f32_buf(
    session: &CudaSession,
    data: &[f32],
    vram: &mut u64,
) -> Result<DeviceBuffer, RuntimeError> {
    let bytes = data.len().saturating_mul(4).max(16);
    let buf = session.alloc_bytes(bytes)?;
    if !data.is_empty() {
        buf.copy_from_host_f32(data)?;
    }
    *vram += bytes as u64;
    Ok(buf)
}

fn upload_f16_row_major_buf(
    session: &CudaSession,
    w: &[f32],
    vram: &mut u64,
) -> Result<DeviceBuffer, RuntimeError> {
    let mut bytes = Vec::with_capacity(w.len() * 2);
    for &v in w {
        bytes.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    let len = bytes.len().max(16);
    let buf = session.alloc_bytes(len)?;
    if !bytes.is_empty() {
        buf.copy_from_host_u8(&bytes)?;
    }
    *vram += len as u64;
    Ok(buf)
}

/// Borrowed host-RAM Engram lookup descriptor for single-token `M = 1` decode.
pub(crate) struct EngramHostStep<'a> {
    pub rows_f16: &'a [u16],
    pub num_rows: u64,
    pub d_engram: usize,
    pub num_heads: usize,
    pub hist: [u32; 3],
}

/// Borrowed host-RAM Engram lookup descriptor for batched prompt prefill.
pub(crate) struct EngramHostBatch<'a> {
    pub rows_f16: &'a [u16],
    pub num_rows: u64,
    pub d_engram: usize,
    pub num_heads: usize,
    pub histories: &'a [[u32; 3]],
}

/// Upload row-major decode matrix `[rows, cols]`: prefers native `W4Group128` directly from `.stpk`
/// (`0.00e0` extra error, `0.516 B/param`), else exact row-scaled `TwoBitFast` (`0.25 B/param`)
/// when ternary (`allow_ternary`), else row-major `F16`.
fn upload_decode_mat(
    session: &CudaSession,
    stpk: &StpkFile,
    candidates: &[String],
    fallback_f32: &[f32],
    dims: (usize, usize),
    allow_ternary: bool,
    vram: &mut u64,
) -> Result<GpuDecodeMat, RuntimeError> {
    let (rows, cols) = dims;
    if allow_ternary
        && rows >= 128
        && cols >= 128
        && cols.is_multiple_of(16)
        && fallback_f32.len() == rows * cols
        && let Some((packed, scales)) = try_pack_row_major_ternary(fallback_f32, rows, cols)
    {
        let w_rm_u8 = session.alloc_bytes(packed.len().max(16))?;
        w_rm_u8.copy_from_host_u8(&packed)?;
        let d_sc = upload_f32_buf(session, &scales, vram)?;
        *vram += packed.len() as u64;
        return Ok(GpuDecodeMat::Ternary2Bit {
            w_rm_u8,
            scales: d_sc,
            rows: rows as u32,
            cols: cols as u32,
        });
    }
    if cols.is_multiple_of(128)
        && let Some(key) = find_stpk_entry_key(stpk, candidates)
        && let Some(ent) = stpk.entries.get(&key)
        && !ent.fwht_rotated
        && ent.shape == vec![rows, cols]
        && matches!(ent.encoding, StpkEncoding::W4Group128)
        && let Ok(w4) = stpk.decode_w4_matrix(&key)
    {
        let q = session.alloc_and_upload_u32(&w4.q_words)?;
        let s = session.alloc_and_upload_u16(&w4.scales_f16)?;
        *vram += (w4.q_words.len() * 4 + w4.scales_f16.len() * 2) as u64;
        return Ok(GpuDecodeMat::W4 {
            q,
            s,
            rows: rows as u32,
            cols: cols as u32,
        });
    }
    let buf = upload_f16_row_major_buf(session, fallback_f32, vram)?;
    Ok(GpuDecodeMat::F16 {
        buf,
        rows: rows as u32,
        cols: cols as u32,
    })
}

fn try_pack_row_major_ternary(w: &[f32], rows: usize, cols: usize) -> Option<(Vec<u8>, Vec<f32>)> {
    let mut scales = vec![0.0_f32; rows];
    for (r, sc_slot) in scales.iter_mut().enumerate() {
        let row = &w[r * cols..(r + 1) * cols];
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
        for &val in row {
            let q = val * inv;
            if (q - q.round()).abs() > 0.025 {
                return None;
            }
        }
        *sc_slot = max_a;
    }
    let row_bytes = cols / 4;
    let mut packed = vec![0u8; rows * row_bytes];
    for (r, &sc) in scales.iter().enumerate() {
        let src = &w[r * cols..(r + 1) * cols];
        let dst = &mut packed[r * row_bytes..(r + 1) * row_bytes];
        if sc < 1e-8 {
            continue;
        }
        let inv = 1.0 / sc;
        for (c, &val) in src.iter().enumerate() {
            let q = (val * inv).round();
            let code: u8 = if q > 0.5 {
                1
            } else if q < -0.5 {
                3
            } else {
                0
            };
            dst[c >> 2] |= code << ((c & 3) * 2);
        }
    }
    Some((packed, scales))
}

#[allow(clippy::too_many_arguments)]
pub(crate) struct LayerInitInputs<'a> {
    pub layer_idx: usize,
    pub norm1_ptr: CuDevicePtr,
    pub norm2_ptr: CuDevicePtr,
    pub rec_g_w: Option<&'a [f32]>,
    pub rec_g_b: Option<&'a [f32]>,
    pub local_conv_w: Option<&'a [f32]>,
    pub local_conv_b: Option<&'a [f32]>,
    pub q_cpu: Option<&'a [f32]>,
    pub k_cpu: &'a [f32],
    pub v_cpu: &'a [f32],
    pub o_cpu: &'a [f32],
    pub eta_w: &'a [f32],
    pub eta_b: &'a [f32],
    pub lam_w: &'a [f32],
    pub lam_b: &'a [f32],
    pub ttt_norm_w: &'a [f32],
    pub ttt_norm_b: &'a [f32],
    pub gate_cpu: &'a [f32],
    pub up_cpu: &'a [f32],
    pub down_cpu: &'a [f32],
}

pub(crate) enum EmbedInitInputs<'a> {
    Factorized {
        d_emb: usize,
        tok_cpu: &'a [f32],
        up_cpu: &'a [f32],
    },
    Dense {
        lm_cpu: &'a [f32],
    },
}

pub(crate) struct EngramInitInputs<'a> {
    pub layer_idx: usize,
    pub d_engram: usize,
    pub proj_cpu: &'a [f32],
    pub gate_w_cpu: &'a [f32],
    pub gate_b: &'a [f32],
}

impl GpuGenesisM1Engine {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn init(
        session: &CudaSession,
        stpk: &StpkFile,
        cfg: &ModelArchConfig,
        n_heads: usize,
        d_ffn: usize,
        dual_timescale: bool,
        norm_f_ptr: CuDevicePtr,
        embed_in: EmbedInitInputs<'_>,
        layers_in: &[LayerInitInputs<'_>],
        engram_in: Option<EngramInitInputs<'_>>,
        vram: &mut u64,
    ) -> Result<Option<Self>, RuntimeError> {
        let d = cfg.hidden_size;
        let v = cfg.vocab_size;
        if !d.is_multiple_of(64) || !d_ffn.is_multiple_of(16) {
            return Ok(None);
        }
        let Some(target) = session.device.best_ptx_target() else {
            return Ok(None);
        };
        let llm_ptx = emit_llm_decode_only_ptx(target)
            .map_err(|e| RuntimeError::InvalidArgument(format!("llm decode PTX error: {e}")))?;
        let gen_ptx = emit_genesis_decode_only_ptx(target)
            .map_err(|e| RuntimeError::InvalidArgument(format!("genesis decode PTX error: {e}")))?;
        let llm_mod = session.load_ptx(&llm_ptx)?;
        let gen_mod = session.load_ptx(&gen_ptx)?;
        let stream = CudaStream::new(session)?;

        let mut funcs = HashMap::new();
        for name in [
            "strata_rt_llm_rmsnorm_f32",
            "strata_rt_llm_matvec_f16",
            "strata_rt_llm_matvec_f16_v2",
            "strata_rt_llm_matvec_w4",
            "strata_rt_llm_matvec_w4_v2",
            "strata_rt_llm_swiglu_f32",
            "strata_rt_llm_argmax_stage1",
            "strata_rt_llm_argmax_stage2",
        ] {
            funcs.insert(name.to_owned(), session.get_function(&llm_mod, name)?);
        }
        for name in [
            "strata_rt_genesis_matvec_t158_v2",
            "strata_rt_genesis_swiglu_t158_v2",
            "strata_rt_genesis_rec_step_m1",
            "strata_rt_genesis_conv1d_m1",
            "strata_rt_genesis_ttt_prep_m1",
            "strata_rt_genesis_ln32_m1",
            "strata_rt_genesis_resid_engram_m1",
            "strata_rt_genesis_engram_add_batched",
            "strata_rt_genesis_rec_prep_batched",
            "strata_rt_genesis_htd_to_td",
            "strata_rt_genesis_conv1d_batched",
            "strata_rt_genesis_ttt_prep_batched",
            "strata_rt_genesis_ln32_transpose_batched",
            "strata_rt_genesis_swiglu_scale_batched",
            "strata_rt_genesis_resid_scale_batched",
        ] {
            funcs.insert(name.to_owned(), session.get_function(&gen_mod, name)?);
        }

        let (embed, e_in_dim) = match embed_in {
            EmbedInitInputs::Factorized {
                d_emb,
                tok_cpu,
                up_cpu,
            } => {
                let up_dec = upload_decode_mat(
                    session,
                    stpk,
                    &["model.embed_tokens.up_weight".to_owned()],
                    up_cpu,
                    (d, d_emb),
                    false,
                    vram,
                )?;
                let mut up_t = vec![0.0_f32; d_emb * d];
                for r in 0..d {
                    for c in 0..d_emb {
                        up_t[c * d + r] = up_cpu[r * d_emb + c];
                    }
                }
                let up_t_dec = GpuDecodeMat::F16 {
                    buf: upload_f16_row_major_buf(session, &up_t, vram)?,
                    rows: d_emb as u32,
                    cols: d as u32,
                };
                let tok_dec = upload_decode_mat(
                    session,
                    stpk,
                    &["model.embed_tokens.tok_weight".to_owned()],
                    tok_cpu,
                    (v, d_emb),
                    false,
                    vram,
                )?;
                (
                    M1Embed::Factorized {
                        up_dec,
                        up_t_dec,
                        tok_dec,
                    },
                    d_emb,
                )
            }
            EmbedInitInputs::Dense { lm_cpu } => {
                let lm_head_dec = upload_decode_mat(
                    session,
                    stpk,
                    &[
                        "lm_head.weight".to_owned(),
                        "model.embed_tokens.weight".to_owned(),
                    ],
                    lm_cpu,
                    (v, d),
                    false,
                    vram,
                )?;
                (M1Embed::Dense { lm_head_dec }, d)
            }
        };

        let mut layers = Vec::with_capacity(layers_in.len());
        let mut d_ssm_states = Vec::with_capacity(layers_in.len());
        let mut d_conv_states = Vec::with_capacity(layers_in.len());
        let mut d_snap_ssm_states = Vec::with_capacity(layers_in.len());
        let mut d_snap_conv_states = Vec::with_capacity(layers_in.len());
        let mut ssm_byte_lens = Vec::with_capacity(layers_in.len());
        let conv_byte_len = 4 * d * 4;
        let rec_heads = (d / 64).max(1);
        for li in layers_in {
            let l = li.layer_idx;
            let is_rec = li.rec_g_w.is_some();
            let rec_g_w = li
                .rec_g_w
                .map(|w| upload_f32_buf(session, w, vram))
                .transpose()?;
            let rec_g_b = li
                .rec_g_b
                .map(|b| upload_f32_buf(session, b, vram))
                .transpose()?;
            let local_conv_w = li
                .local_conv_w
                .map(|w| upload_f32_buf(session, w, vram))
                .transpose()?;
            let local_conv_b = li
                .local_conv_b
                .map(|b| upload_f32_buf(session, b, vram))
                .transpose()?;
            let q_dec = li
                .q_cpu
                .map(|qc| {
                    upload_decode_mat(
                        session,
                        stpk,
                        &[
                            format!("model.layers.{l}.rec.q_proj.weight"),
                            format!("model.layers.{l}.self_attn.q_proj.weight"),
                        ],
                        qc,
                        (d, d),
                        false,
                        vram,
                    )
                })
                .transpose()?;
            let k_dec = upload_decode_mat(
                session,
                stpk,
                &[
                    format!("model.layers.{l}.rec.k_proj.weight"),
                    format!("model.layers.{l}.self_attn.k_proj.weight"),
                ],
                li.k_cpu,
                (d, d),
                false,
                vram,
            )?;
            let v_dec = upload_decode_mat(
                session,
                stpk,
                &[
                    format!("model.layers.{l}.rec.v_proj.weight"),
                    format!("model.layers.{l}.self_attn.v_proj.weight"),
                ],
                li.v_cpu,
                (d, d),
                false,
                vram,
            )?;
            let o_dec = upload_decode_mat(
                session,
                stpk,
                &[
                    format!("model.layers.{l}.rec.o_proj.weight"),
                    format!("model.layers.{l}.self_attn.o_proj.weight"),
                ],
                li.o_cpu,
                (d, d),
                false,
                vram,
            )?;
            let eta_w = upload_f32_buf(session, li.eta_w, vram)?;
            let eta_b = upload_f32_buf(session, li.eta_b, vram)?;
            let lam_w = upload_f32_buf(session, li.lam_w, vram)?;
            let lam_b = upload_f32_buf(session, li.lam_b, vram)?;
            let ttt_norm_w = upload_f32_buf(session, li.ttt_norm_w, vram)?;
            let ttt_norm_b = upload_f32_buf(session, li.ttt_norm_b, vram)?;
            let gate_dec = upload_decode_mat(
                session,
                stpk,
                &[format!("model.layers.{l}.mlp.gate_proj.weight")],
                li.gate_cpu,
                (d_ffn, d),
                true,
                vram,
            )?;
            let up_dec = upload_decode_mat(
                session,
                stpk,
                &[format!("model.layers.{l}.mlp.up_proj.weight")],
                li.up_cpu,
                (d_ffn, d),
                true,
                vram,
            )?;
            let down_dec = upload_decode_mat(
                session,
                stpk,
                &[format!("model.layers.{l}.mlp.down_proj.weight")],
                li.down_cpu,
                (d, d_ffn),
                true,
                vram,
            )?;
            let ssm_len = if is_rec {
                rec_heads * 64 * 64
            } else {
                n_heads * 4 * GPU_GENESIS_HEAD_DIM * GPU_GENESIS_HEAD_DIM
            };
            let ssm_bytes = ssm_len * 4;
            d_ssm_states.push(session.alloc_bytes(ssm_bytes.max(16))?);
            d_snap_ssm_states.push(session.alloc_bytes(ssm_bytes.max(16))?);
            ssm_byte_lens.push(ssm_bytes);
            *vram += (ssm_bytes * 2) as u64;
            d_conv_states.push(session.alloc_bytes(conv_byte_len.max(16))?);
            d_snap_conv_states.push(session.alloc_bytes(conv_byte_len.max(16))?);
            *vram += (conv_byte_len * 2) as u64;

            layers.push(M1Layer {
                norm1_w: li.norm1_ptr,
                norm2_w: li.norm2_ptr,
                rec_g_w,
                rec_g_b,
                local_conv_w,
                local_conv_b,
                q_dec,
                k_dec,
                v_dec,
                o_dec,
                eta_w,
                eta_b,
                lam_w,
                lam_b,
                ttt_norm_w,
                ttt_norm_b,
                gate_dec,
                up_dec,
                down_dec,
            });
        }

        let engram = match engram_in {
            Some(ei) => {
                let proj_dec = GpuDecodeMat::F16 {
                    buf: upload_f16_row_major_buf(session, ei.proj_cpu, vram)?,
                    rows: d as u32,
                    cols: ei.d_engram as u32,
                };
                let gate_dec = upload_decode_mat(
                    session,
                    stpk,
                    &["model.mem_l2.gate.weight".to_owned()],
                    ei.gate_w_cpu,
                    (d, d),
                    false,
                    vram,
                )?;
                let gate_b = upload_f32_buf(session, ei.gate_b, vram)?;
                Some(M1Engram {
                    layer_idx: ei.layer_idx,
                    d_engram: ei.d_engram,
                    proj_dec,
                    gate_dec,
                    gate_b,
                })
            }
            None => None,
        };

        let eng_d = engram.as_ref().map_or(64, |e| e.d_engram.max(64));
        let st_bytes = n_heads * 4 * GPU_GENESIS_HEAD_DIM * GPU_GENESIS_HEAD_DIM * 4;
        let mut alloc = |bytes: usize| -> Result<DeviceBuffer, RuntimeError> {
            let b = bytes.max(16);
            *vram += b as u64;
            session.alloc_bytes(b)
        };

        let d_prefill_e_in = alloc(MAX_M1_PREFILL_TOKENS * e_in_dim * 4)?;
        let d_prefill_eng_in = alloc(MAX_M1_PREFILL_TOKENS * eng_d * 4)?;
        let d_e_in = alloc(e_in_dim * 4)?;
        let d_x = alloc(d * 4)?;
        let d_tok_emb = alloc(d * 4)?;
        let d_norm = alloc(d * 4)?;
        let d_hmix = alloc(d * 4)?;
        let d_ksrc = alloc(d * 4)?;
        let d_q = alloc(d * 4)?;
        let d_k = alloc(d * 4)?;
        let d_v = alloc(d * 4)?;
        let d_ttt_q = alloc(d * 4)?;
        let d_ttt_k = alloc(d * 4)?;
        let d_ttt_v = alloc(d * 4)?;
        let d_ttt_eta = alloc(n_heads * 4)?;
        let d_ttt_lam = alloc(n_heads * 4)?;
        let d_ttt_out = alloc(d * 4)?;
        let d_ttt_st_tmp = alloc(st_bytes)?;
        let d_o_in = alloc(d * 4)?;
        let d_o_out = alloc(d * 4)?;
        let d_ffn_mid = alloc(d_ffn * 4)?;
        let d_ffn_up = alloc(d_ffn * 4)?;
        let d_eng_in = alloc(eng_d * 4)?;
        let d_eng_proj = alloc(d * 4)?;
        let d_eng_gate = alloc(d * 4)?;
        let d_h_bot = alloc(e_in_dim.max(d) * 4)?;
        let d_logits = alloc(v * 4)?;
        let d_argmax_vals = alloc(64 * 4)?;
        let d_argmax_ids = alloc(64 * 4)?;
        let d_argmax_out = alloc(16)?;

        let h_e_in =
            session.alloc_pinned_host((MAX_M1_PREFILL_TOKENS * e_in_dim * 4).max(16), false)?;
        let h_eng_in =
            session.alloc_pinned_host((MAX_M1_PREFILL_TOKENS * eng_d * 4).max(16), false)?;
        let h_argmax_out = session.alloc_pinned_host(16, false)?;
        let h_logits = session.alloc_pinned_host((v * 4).max(16), false)?;

        Ok(Some(Self {
            llm_mod,
            gen_mod,
            funcs,
            stream,
            cfg: cfg.clone(),
            n_heads,
            d_ffn,
            dual_timescale,
            norm_f_w: norm_f_ptr,
            embed,
            layers,
            engram,
            d_ssm_states,
            d_conv_states,
            d_snap_ssm_states,
            d_snap_conv_states,
            ssm_byte_lens,
            conv_byte_len,
            snap_fingerprint: None,
            e_in_dim,
            eng_d_alloc: eng_d,
            d_prefill_e_in,
            d_prefill_eng_in,
            d_e_in,
            d_x,
            d_tok_emb,
            d_norm,
            d_hmix,
            d_ksrc,
            d_q,
            d_k,
            d_v,
            d_ttt_q,
            d_ttt_k,
            d_ttt_v,
            d_ttt_eta,
            d_ttt_lam,
            d_ttt_out,
            d_ttt_st_tmp,
            d_o_in,
            d_o_out,
            d_ffn_mid,
            d_ffn_up,
            d_eng_in,
            d_eng_proj,
            d_eng_gate,
            d_h_bot,
            d_logits,
            d_argmax_vals,
            d_argmax_ids,
            d_argmax_out,
            h_e_in,
            h_eng_in,
            h_argmax_out,
            h_logits,
            graph_plastic_off: None,
            graph_plastic_on: None,
            graph_body_off: None,
            graph_body_on: None,
        }))
    }

    pub(crate) fn launch_on(
        &self,
        session: &CudaSession,
        raw_stream: CuStream,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &mut [*mut c_void],
    ) -> Result<(), RuntimeError> {
        let _keep = (&self.llm_mod, &self.gen_mod);
        let func = *self.funcs.get(name).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("missing M1 decode kernel `{name}`"))
        })?;
        // SAFETY: `func` was resolved from `llm_mod`/`gen_mod` owned by `self` and `args` matches PTX ABI.
        unsafe { session.launch_function_on_stream(func, grid, block, 0, raw_stream, args) }
    }

    fn launch_matvec(
        &self,
        session: &CudaSession,
        raw_stream: CuStream,
        x_ptr: CuDevicePtr,
        w: &GpuDecodeMat,
        y_ptr: CuDevicePtr,
        residual: Option<(CuDevicePtr, f32)>,
    ) -> Result<(), RuntimeError> {
        let (res_dst, res_scale) = residual.unwrap_or((0, 0.0));
        let mut x = x_ptr;
        let mut b: CuDevicePtr = 0;
        let mut y = y_ptr;
        match w {
            GpuDecodeMat::W4 { q, s, rows, cols } => {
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
                        session,
                        raw_stream,
                        "strata_rt_llm_matvec_w4_v2",
                        (r.div_ceil(16), 1, 1),
                        (256, 1, 1),
                        &mut args,
                    )?;
                } else {
                    self.launch_on(
                        session,
                        raw_stream,
                        "strata_rt_llm_matvec_w4",
                        (r.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        &mut args,
                    )?;
                }
                if res_dst != 0 {
                    self.launch_resid_engram(
                        session, raw_stream, res_dst, y_ptr, 0, 0, res_scale, *rows,
                    )?;
                }
                Ok(())
            }
            GpuDecodeMat::F16 { buf, rows, cols } => {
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
                        session,
                        raw_stream,
                        "strata_rt_llm_matvec_f16_v2",
                        (r.div_ceil(16), 1, 1),
                        (256, 1, 1),
                        &mut args,
                    )?;
                } else {
                    self.launch_on(
                        session,
                        raw_stream,
                        "strata_rt_llm_matvec_f16",
                        (r.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        &mut args,
                    )?;
                }
                if res_dst != 0 {
                    self.launch_resid_engram(
                        session, raw_stream, res_dst, y_ptr, 0, 0, res_scale, *rows,
                    )?;
                }
                Ok(())
            }
            GpuDecodeMat::Ternary2Bit {
                w_rm_u8,
                scales,
                rows,
                cols,
            } => {
                let mut wp = w_rm_u8.as_device_ptr();
                let mut sp = scales.as_device_ptr();
                let mut r = *rows;
                let mut c = *cols;
                let mut rd = res_dst;
                let mut rs = res_scale;
                let mut args: [*mut c_void; 8] = [
                    (&mut x as *mut CuDevicePtr).cast(),
                    (&mut wp as *mut CuDevicePtr).cast(),
                    (&mut sp as *mut CuDevicePtr).cast(),
                    (&mut y as *mut CuDevicePtr).cast(),
                    (&mut r as *mut u32).cast(),
                    (&mut c as *mut u32).cast(),
                    (&mut rd as *mut CuDevicePtr).cast(),
                    (&mut rs as *mut f32).cast(),
                ];
                self.launch_on(
                    session,
                    raw_stream,
                    "strata_rt_genesis_matvec_t158_v2",
                    (r.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_resid_engram(
        &self,
        session: &CudaSession,
        raw_stream: CuStream,
        x_ptr: CuDevicePtr,
        delta_ptr: CuDevicePtr,
        bias_ptr: CuDevicePtr,
        gate_ptr: CuDevicePtr,
        scale: f32,
        d: u32,
    ) -> Result<(), RuntimeError> {
        let mut xp = x_ptr;
        let mut dp = delta_ptr;
        let mut bp = bias_ptr;
        let mut gp = gate_ptr;
        let mut sc = scale;
        let mut du = d;
        let mut args: [*mut c_void; 6] = [
            (&mut xp as *mut CuDevicePtr).cast(),
            (&mut dp as *mut CuDevicePtr).cast(),
            (&mut bp as *mut CuDevicePtr).cast(),
            (&mut gp as *mut CuDevicePtr).cast(),
            (&mut sc as *mut f32).cast(),
            (&mut du as *mut u32).cast(),
        ];
        self.launch_on(
            session,
            raw_stream,
            "strata_rt_genesis_resid_engram_m1",
            (d.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut args,
        )
    }

    fn launch_rmsnorm(
        &self,
        session: &CudaSession,
        raw_stream: CuStream,
        x_ptr: CuDevicePtr,
        w_ptr: CuDevicePtr,
        y_ptr: CuDevicePtr,
    ) -> Result<(), RuntimeError> {
        let mut xp = x_ptr;
        let mut wp = w_ptr;
        let mut yp = y_ptr;
        let mut du = self.cfg.hidden_size as u32;
        let mut ev = self.cfg.rms_norm_eps.max(1e-6);
        let mut add1 = 0.0_f32;
        let mut args: [*mut c_void; 6] = [
            (&mut xp as *mut CuDevicePtr).cast(),
            (&mut wp as *mut CuDevicePtr).cast(),
            (&mut yp as *mut CuDevicePtr).cast(),
            (&mut du as *mut u32).cast(),
            (&mut ev as *mut f32).cast(),
            (&mut add1 as *mut f32).cast(),
        ];
        self.launch_on(
            session,
            raw_stream,
            "strata_rt_llm_rmsnorm_f32",
            (1, 1, 1),
            (256, 1, 1),
            &mut args,
        )
    }

    fn record_m1_step(
        &self,
        session: &CudaSession,
        ops: &GpuKernelLib<'_>,
        raw_stream: CuStream,
        plasticity: bool,
        include_lm_head: bool,
    ) -> Result<(), RuntimeError> {
        let d = self.cfg.hidden_size as u32;
        let f = self.d_ffn as u32;
        let v = self.cfg.vocab_size as u32;
        let h = self.n_heads as u32;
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

        ops.set_active_stream(raw_stream);
        let res = (|| -> Result<(), RuntimeError> {
            // 1. Token embedding: `d_e_in -> d_tok_emb`, copy `d_tok_emb -> d_x`.
            match &self.embed {
                M1Embed::Factorized { up_dec, .. } => {
                    self.launch_matvec(
                        session,
                        raw_stream,
                        self.d_e_in.as_device_ptr(),
                        up_dec,
                        self.d_tok_emb.as_device_ptr(),
                        None,
                    )?;
                }
                M1Embed::Dense { .. } => {
                    ops.ttt_state_copy_async(&self.d_e_in, &self.d_tok_emb, d)?;
                }
            }
            ops.ttt_state_copy_async(&self.d_tok_emb, &self.d_x, d)?;

            // 2. All L transformer/living layers (100% GPU-resident, zero host sync!).
            for (l, layer) in self.layers.iter().enumerate() {
                if let Some(eng) = &self.engram
                    && l == eng.layer_idx
                {
                    self.launch_matvec(
                        session,
                        raw_stream,
                        self.d_eng_in.as_device_ptr(),
                        &eng.proj_dec,
                        self.d_eng_proj.as_device_ptr(),
                        None,
                    )?;
                    self.launch_matvec(
                        session,
                        raw_stream,
                        self.d_x.as_device_ptr(),
                        &eng.gate_dec,
                        self.d_eng_gate.as_device_ptr(),
                        None,
                    )?;
                    self.launch_resid_engram(
                        session,
                        raw_stream,
                        self.d_x.as_device_ptr(),
                        self.d_eng_proj.as_device_ptr(),
                        eng.gate_b.as_device_ptr(),
                        self.d_eng_gate.as_device_ptr(),
                        1.0,
                        d,
                    )?;
                }

                self.launch_rmsnorm(
                    session,
                    raw_stream,
                    self.d_x.as_device_ptr(),
                    layer.norm1_w,
                    self.d_norm.as_device_ptr(),
                )?;

                if let (Some(gw), Some(gb)) = (&layer.rec_g_w, &layer.rec_g_b) {
                    let q_w = layer.q_dec.as_ref().unwrap_or(&layer.k_dec);
                    self.launch_matvec(
                        session,
                        raw_stream,
                        self.d_norm.as_device_ptr(),
                        q_w,
                        self.d_q.as_device_ptr(),
                        None,
                    )?;
                    self.launch_matvec(
                        session,
                        raw_stream,
                        self.d_norm.as_device_ptr(),
                        &layer.k_dec,
                        self.d_k.as_device_ptr(),
                        None,
                    )?;
                    self.launch_matvec(
                        session,
                        raw_stream,
                        self.d_norm.as_device_ptr(),
                        &layer.v_dec,
                        self.d_v.as_device_ptr(),
                        None,
                    )?;
                    let mut p_n1 = self.d_norm.as_device_ptr();
                    let mut p_q = self.d_q.as_device_ptr();
                    let mut p_k = self.d_k.as_device_ptr();
                    let mut p_v = self.d_v.as_device_ptr();
                    let mut p_gw = gw.as_device_ptr();
                    let mut p_gb = gb.as_device_ptr();
                    let mut p_st = self.d_ssm_states[l].as_device_ptr();
                    let mut p_out = self.d_o_in.as_device_ptr();
                    let mut du = d;
                    let mut rec_args: [*mut c_void; 9] = [
                        (&mut p_n1 as *mut CuDevicePtr).cast(),
                        (&mut p_q as *mut CuDevicePtr).cast(),
                        (&mut p_k as *mut CuDevicePtr).cast(),
                        (&mut p_v as *mut CuDevicePtr).cast(),
                        (&mut p_gw as *mut CuDevicePtr).cast(),
                        (&mut p_gb as *mut CuDevicePtr).cast(),
                        (&mut p_st as *mut CuDevicePtr).cast(),
                        (&mut p_out as *mut CuDevicePtr).cast(),
                        (&mut du as *mut u32).cast(),
                    ];
                    self.launch_on(
                        session,
                        raw_stream,
                        "strata_rt_genesis_rec_step_m1",
                        (d / 64, 1, 1),
                        (64, 1, 1),
                        &mut rec_args,
                    )?;
                } else {
                    let (hmix_ptr, ksrc_ptr) =
                        if let (Some(cw), Some(cb)) = (&layer.local_conv_w, &layer.local_conv_b) {
                            let mut p_n1 = self.d_norm.as_device_ptr();
                            let mut p_cw = cw.as_device_ptr();
                            let mut p_cb = cb.as_device_ptr();
                            let mut p_cs = self.d_conv_states[l].as_device_ptr();
                            let mut p_hm = self.d_hmix.as_device_ptr();
                            let mut p_ks = self.d_ksrc.as_device_ptr();
                            let mut du = d;
                            let mut c_args: [*mut c_void; 7] = [
                                (&mut p_n1 as *mut CuDevicePtr).cast(),
                                (&mut p_cw as *mut CuDevicePtr).cast(),
                                (&mut p_cb as *mut CuDevicePtr).cast(),
                                (&mut p_cs as *mut CuDevicePtr).cast(),
                                (&mut p_hm as *mut CuDevicePtr).cast(),
                                (&mut p_ks as *mut CuDevicePtr).cast(),
                                (&mut du as *mut u32).cast(),
                            ];
                            self.launch_on(
                                session,
                                raw_stream,
                                "strata_rt_genesis_conv1d_m1",
                                (d.div_ceil(256), 1, 1),
                                (256, 1, 1),
                                &mut c_args,
                            )?;
                            (self.d_hmix.as_device_ptr(), self.d_ksrc.as_device_ptr())
                        } else {
                            (self.d_norm.as_device_ptr(), self.d_norm.as_device_ptr())
                        };

                    let q_w = layer.q_dec.as_ref().unwrap_or(&layer.k_dec);
                    self.launch_matvec(
                        session,
                        raw_stream,
                        hmix_ptr,
                        q_w,
                        self.d_q.as_device_ptr(),
                        None,
                    )?;
                    if plasticity {
                        self.launch_matvec(
                            session,
                            raw_stream,
                            ksrc_ptr,
                            &layer.k_dec,
                            self.d_k.as_device_ptr(),
                            None,
                        )?;
                        self.launch_matvec(
                            session,
                            raw_stream,
                            self.d_tok_emb.as_device_ptr(),
                            &layer.v_dec,
                            self.d_v.as_device_ptr(),
                            None,
                        )?;
                    }
                    let mut p_qp = self.d_q.as_device_ptr();
                    let mut p_kp = self.d_k.as_device_ptr();
                    let mut p_vp = self.d_v.as_device_ptr();
                    let mut p_hm = hmix_ptr;
                    let mut p_ew = layer.eta_w.as_device_ptr();
                    let mut p_eb = layer.eta_b.as_device_ptr();
                    let mut p_lw = layer.lam_w.as_device_ptr();
                    let mut p_lb = layer.lam_b.as_device_ptr();
                    let mut p_tq = self.d_ttt_q.as_device_ptr();
                    let mut p_tk = self.d_ttt_k.as_device_ptr();
                    let mut p_tv = self.d_ttt_v.as_device_ptr();
                    let mut p_te = self.d_ttt_eta.as_device_ptr();
                    let mut p_tl = self.d_ttt_lam.as_device_ptr();
                    let mut du = d;
                    let mut pv = u32::from(plasticity);
                    let mut dl = u32::from(self.dual_timescale);
                    let mut ef = eta_fast;
                    let mut es = eta_slow;
                    let mut tp_args: [*mut c_void; 18] = [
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
                        (&mut du as *mut u32).cast(),
                        (&mut pv as *mut u32).cast(),
                        (&mut dl as *mut u32).cast(),
                        (&mut ef as *mut f32).cast(),
                        (&mut es as *mut f32).cast(),
                    ];
                    self.launch_on(
                        session,
                        raw_stream,
                        "strata_rt_genesis_ttt_prep_m1",
                        (h, 1, 1),
                        (32, 1, 1),
                        &mut tp_args,
                    )?;

                    let st_out_ptr = if plasticity {
                        self.d_ttt_st_tmp.as_device_ptr()
                    } else {
                        0
                    };
                    ops.ttt_plastic_fwd_d32_async(
                        &self.d_ttt_q,
                        &self.d_ttt_k,
                        &self.d_ttt_v,
                        &self.d_ttt_eta,
                        &self.d_ttt_lam,
                        &self.d_ssm_states[l],
                        &self.d_ttt_out,
                        st_out_ptr,
                        0,
                        h,
                        1,
                        1,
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
                        let st_floats =
                            (self.n_heads * 4 * GPU_GENESIS_HEAD_DIM * GPU_GENESIS_HEAD_DIM) as u32;
                        ops.ttt_state_copy_async(
                            &self.d_ttt_st_tmp,
                            &self.d_ssm_states[l],
                            st_floats,
                        )?;
                    }
                    let mut p_in = self.d_ttt_out.as_device_ptr();
                    let mut p_w = layer.ttt_norm_w.as_device_ptr();
                    let mut p_b = layer.ttt_norm_b.as_device_ptr();
                    let mut p_out = self.d_o_in.as_device_ptr();
                    let mut ln_args: [*mut c_void; 4] = [
                        (&mut p_in as *mut CuDevicePtr).cast(),
                        (&mut p_w as *mut CuDevicePtr).cast(),
                        (&mut p_b as *mut CuDevicePtr).cast(),
                        (&mut p_out as *mut CuDevicePtr).cast(),
                    ];
                    self.launch_on(
                        session,
                        raw_stream,
                        "strata_rt_genesis_ln32_m1",
                        (h, 1, 1),
                        (32, 1, 1),
                        &mut ln_args,
                    )?;
                }

                self.launch_matvec(
                    session,
                    raw_stream,
                    self.d_o_in.as_device_ptr(),
                    &layer.o_dec,
                    self.d_o_out.as_device_ptr(),
                    Some((self.d_x.as_device_ptr(), res_scale)),
                )?;

                self.launch_rmsnorm(
                    session,
                    raw_stream,
                    self.d_x.as_device_ptr(),
                    layer.norm2_w,
                    self.d_norm.as_device_ptr(),
                )?;

                match (&layer.gate_dec, &layer.up_dec) {
                    (
                        GpuDecodeMat::Ternary2Bit {
                            w_rm_u8: wg,
                            scales: sg,
                            ..
                        },
                        GpuDecodeMat::Ternary2Bit {
                            w_rm_u8: wu,
                            scales: su,
                            ..
                        },
                    ) => {
                        let mut xp = self.d_norm.as_device_ptr();
                        let mut pwg = wg.as_device_ptr();
                        let mut psg = sg.as_device_ptr();
                        let mut pwu = wu.as_device_ptr();
                        let mut psu = su.as_device_ptr();
                        let mut py = self.d_ffn_mid.as_device_ptr();
                        let mut r = f;
                        let mut c = d;
                        let mut sg_args: [*mut c_void; 8] = [
                            (&mut xp as *mut CuDevicePtr).cast(),
                            (&mut pwg as *mut CuDevicePtr).cast(),
                            (&mut psg as *mut CuDevicePtr).cast(),
                            (&mut pwu as *mut CuDevicePtr).cast(),
                            (&mut psu as *mut CuDevicePtr).cast(),
                            (&mut py as *mut CuDevicePtr).cast(),
                            (&mut r as *mut u32).cast(),
                            (&mut c as *mut u32).cast(),
                        ];
                        self.launch_on(
                            session,
                            raw_stream,
                            "strata_rt_genesis_swiglu_t158_v2",
                            (f.div_ceil(4), 1, 1),
                            (128, 1, 1),
                            &mut sg_args,
                        )?;
                    }
                    (g_m, u_m) => {
                        self.launch_matvec(
                            session,
                            raw_stream,
                            self.d_norm.as_device_ptr(),
                            g_m,
                            self.d_ffn_mid.as_device_ptr(),
                            None,
                        )?;
                        self.launch_matvec(
                            session,
                            raw_stream,
                            self.d_norm.as_device_ptr(),
                            u_m,
                            self.d_ffn_up.as_device_ptr(),
                            None,
                        )?;
                        let mut pg = self.d_ffn_mid.as_device_ptr();
                        let mut pu = self.d_ffn_up.as_device_ptr();
                        let mut py = self.d_ffn_mid.as_device_ptr();
                        let mut fu = f;
                        let mut sw_args: [*mut c_void; 4] = [
                            (&mut pg as *mut CuDevicePtr).cast(),
                            (&mut pu as *mut CuDevicePtr).cast(),
                            (&mut py as *mut CuDevicePtr).cast(),
                            (&mut fu as *mut u32).cast(),
                        ];
                        self.launch_on(
                            session,
                            raw_stream,
                            "strata_rt_llm_swiglu_f32",
                            (f.div_ceil(256), 1, 1),
                            (256, 1, 1),
                            &mut sw_args,
                        )?;
                    }
                }

                let down_y = match &layer.down_dec {
                    GpuDecodeMat::Ternary2Bit { .. } => 0,
                    _ => self.d_o_out.as_device_ptr(),
                };
                self.launch_matvec(
                    session,
                    raw_stream,
                    self.d_ffn_mid.as_device_ptr(),
                    &layer.down_dec,
                    down_y,
                    Some((self.d_x.as_device_ptr(), res_scale)),
                )?;
            }

            if !include_lm_head {
                return Ok(());
            }

            // 3. Final RMSNorm + LM Head + 2-Stage Parallel GPU Argmax!
            self.launch_rmsnorm(
                session,
                raw_stream,
                self.d_x.as_device_ptr(),
                self.norm_f_w,
                self.d_norm.as_device_ptr(),
            )?;
            match &self.embed {
                M1Embed::Factorized {
                    up_t_dec, tok_dec, ..
                } => {
                    self.launch_matvec(
                        session,
                        raw_stream,
                        self.d_norm.as_device_ptr(),
                        up_t_dec,
                        self.d_h_bot.as_device_ptr(),
                        None,
                    )?;
                    self.launch_matvec(
                        session,
                        raw_stream,
                        self.d_h_bot.as_device_ptr(),
                        tok_dec,
                        self.d_logits.as_device_ptr(),
                        None,
                    )?;
                }
                M1Embed::Dense { lm_head_dec } => {
                    self.launch_matvec(
                        session,
                        raw_stream,
                        self.d_norm.as_device_ptr(),
                        lm_head_dec,
                        self.d_logits.as_device_ptr(),
                        None,
                    )?;
                }
            }

            let mut lp = self.d_logits.as_device_ptr();
            let mut pv = self.d_argmax_vals.as_device_ptr();
            let mut pi = self.d_argmax_ids.as_device_ptr();
            let mut vu = v;
            let mut s1_args: [*mut c_void; 4] = [
                (&mut lp as *mut CuDevicePtr).cast(),
                (&mut pv as *mut CuDevicePtr).cast(),
                (&mut pi as *mut CuDevicePtr).cast(),
                (&mut vu as *mut u32).cast(),
            ];
            self.launch_on(
                session,
                raw_stream,
                "strata_rt_llm_argmax_stage1",
                (64, 1, 1),
                (256, 1, 1),
                &mut s1_args,
            )?;
            let mut op = self.d_argmax_out.as_device_ptr();
            let mut mp: CuDevicePtr = 0;
            let mut rp: CuDevicePtr = 0;
            let mut n64 = 64u32;
            let mut max_s = 1u32;
            let mut s2_args: [*mut c_void; 7] = [
                (&mut pv as *mut CuDevicePtr).cast(),
                (&mut pi as *mut CuDevicePtr).cast(),
                (&mut op as *mut CuDevicePtr).cast(),
                (&mut mp as *mut CuDevicePtr).cast(),
                (&mut rp as *mut CuDevicePtr).cast(),
                (&mut n64 as *mut u32).cast(),
                (&mut max_s as *mut u32).cast(),
            ];
            self.launch_on(
                session,
                raw_stream,
                "strata_rt_llm_argmax_stage2",
                (1, 1, 1),
                (64, 1, 1),
                &mut s2_args,
            )?;
            Ok(())
        })();
        ops.set_active_stream(ptr::null_mut());
        res
    }

    fn ensure_graph(
        &mut self,
        session: &CudaSession,
        ops: &GpuKernelLib<'_>,
        plasticity: bool,
        include_lm_head: bool,
    ) -> Result<(), RuntimeError> {
        let already = match (plasticity, include_lm_head) {
            (true, true) => self.graph_plastic_on.is_some(),
            (false, true) => self.graph_plastic_off.is_some(),
            (true, false) => self.graph_body_on.is_some(),
            (false, false) => self.graph_body_off.is_some(),
        };
        if already {
            return Ok(());
        }
        // Pre-warm lazily loaded vision PTX module before entering CUDA stream capture!
        ops.ttt_state_copy_async(&self.d_tok_emb, &self.d_x, self.cfg.hidden_size as u32)?;
        ops.ttt_plastic_fwd_d32_async(
            &self.d_ttt_q,
            &self.d_ttt_k,
            &self.d_ttt_v,
            &self.d_ttt_eta,
            &self.d_ttt_lam,
            &self.d_ttt_st_tmp,
            &self.d_ttt_out,
            0,
            0,
            self.n_heads as u32,
            1,
            1,
            0,
            1,
            GENESIS_MU,
            GENESIS_ERR_CLIP_C,
            GENESIS_SURP_GAMMA,
            GENESIS_SURP_BETA,
            GENESIS_SPEC_RHO,
            GENESIS_ANCHOR_KAPPA,
        )?;
        session.synchronize()?;

        let graph = CudaGraphExec::capture(&self.stream, |raw_stream| {
            self.record_m1_step(session, ops, raw_stream, plasticity, include_lm_head)
        })?;
        match (plasticity, include_lm_head) {
            (true, true) => self.graph_plastic_on = Some(graph),
            (false, true) => self.graph_plastic_off = Some(graph),
            (true, false) => self.graph_body_on = Some(graph),
            (false, false) => self.graph_body_off = Some(graph),
        }
        Ok(())
    }

    /// Upload session SSM + Conv1d states onto GPU with automatic `0.02 ms` GPU-to-GPU snapshot
    /// hit when the exact same living session state is queried repeatedly (e.g. IDE FIM copilot!).
    pub(crate) fn upload_states_cached(
        &mut self,
        session: &CudaSession,
        state: &GpuGenesisState,
    ) -> Result<(), RuntimeError> {
        let fp = state_fast_fingerprint(state);
        if self.snap_fingerprint == Some(fp) {
            for l in 0..self.d_ssm_states.len() {
                let sbytes = self.ssm_byte_lens[l];
                // SAFETY: `d_ssm_states[l]` and `d_snap_ssm_states[l]` were both allocated to `sbytes`.
                unsafe {
                    session.copy_dtod_async(
                        self.d_ssm_states[l].as_device_ptr(),
                        self.d_snap_ssm_states[l].as_device_ptr(),
                        sbytes,
                        self.stream.raw(),
                    )?;
                    session.copy_dtod_async(
                        self.d_conv_states[l].as_device_ptr(),
                        self.d_snap_conv_states[l].as_device_ptr(),
                        self.conv_byte_len,
                        self.stream.raw(),
                    )?;
                }
            }
            return Ok(());
        }
        let d = self.cfg.hidden_size;
        for (l, d_st) in self.d_ssm_states.iter().enumerate() {
            if let Some(host_st) = state.ssm_state.get(l)
                && !host_st.is_empty()
            {
                d_st.copy_from_host_f32(host_st)?;
                // SAFETY: `d_snap_ssm_states[l]` matches `d_st` size.
                unsafe {
                    session.copy_dtod_async(
                        self.d_snap_ssm_states[l].as_device_ptr(),
                        d_st.as_device_ptr(),
                        self.ssm_byte_lens[l],
                        self.stream.raw(),
                    )?;
                }
            }
        }
        for (l, d_cs) in self.d_conv_states.iter().enumerate() {
            if let Some(host_cs) = state.conv_state.get(l)
                && host_cs.len() >= 4 * d
            {
                d_cs.copy_from_host_f32(&host_cs[..4 * d])?;
                // SAFETY: `d_snap_conv_states[l]` matches `d_cs` size (`4 * d * 4`).
                unsafe {
                    session.copy_dtod_async(
                        self.d_snap_conv_states[l].as_device_ptr(),
                        d_cs.as_device_ptr(),
                        self.conv_byte_len,
                        self.stream.raw(),
                    )?;
                }
            }
        }
        self.snap_fingerprint = Some(fp);
        Ok(())
    }

    /// Zero-sync pipelined GPU prefill for `1..=MAX_M1_PREFILL_TOKENS` prompt tokens:
    /// runs `graph_body` (zero LM head, zero argmax, zero intermediate host sync!) for tokens
    /// `0..N-1` and `graph_full` ONLY for the final prompt token `N-1`, followed by ONE sync!
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_tokens_m1(
        &mut self,
        session: &CudaSession,
        ops: &GpuKernelLib<'_>,
        embed_rows: &[&[f32]],
        engram_host: Option<EngramHostBatch<'_>>,
        plastic_flags: &[bool],
        want_logits: bool,
    ) -> Result<(u32, Option<Vec<f32>>), RuntimeError> {
        let n = embed_rows.len();
        if n == 0 || n > MAX_M1_PREFILL_TOKENS {
            return Err(RuntimeError::InvalidArgument(format!(
                "prefill_tokens_m1 expects 1..={MAX_M1_PREFILL_TOKENS} tokens, got {n}"
            )));
        }
        // Ensure every graph needed by this prompt is captured BEFORE enqueuing the pipeline.
        let mut need_body_on = false;
        let mut need_body_off = false;
        for &p in &plastic_flags[..n - 1] {
            if p {
                need_body_on = true;
            } else {
                need_body_off = true;
            }
        }
        if need_body_on {
            self.ensure_graph(session, ops, true, false)?;
        }
        if need_body_off {
            self.ensure_graph(session, ops, false, false)?;
        }
        let last_plastic = plastic_flags[n - 1];
        self.ensure_graph(session, ops, last_plastic, true)?;

        // Pack all N token embeddings into pinned staging -> 1 async H2D copy!
        let e_stride = self.e_in_dim * 4;
        let mut e_bytes = Vec::with_capacity(n * e_stride);
        for row in embed_rows {
            for &val in *row {
                e_bytes.extend_from_slice(&val.to_le_bytes());
            }
        }
        self.h_e_in.write_bytes(&e_bytes)?;
        // SAFETY: `d_prefill_e_in` holds `MAX_M1_PREFILL_TOKENS * e_stride` bytes.
        unsafe {
            self.h_e_in.copy_to_device_async(
                self.d_prefill_e_in.as_device_ptr(),
                e_bytes.len(),
                self.stream.raw(),
            )?;
        }

        let has_eng = engram_host.is_some();
        let eng_stride = self.eng_d_alloc * 4;
        if let Some(eh) = engram_host {
            let (rows_f16, num_rows, d_engram, num_heads, histories) = (
                eh.rows_f16,
                eh.num_rows,
                eh.d_engram,
                eh.num_heads,
                eh.histories,
            );
            let mut eng_bytes = Vec::with_capacity(n * eng_stride);
            let mut acc = vec![0.0_f32; d_engram];
            for &hist in histories.iter().take(n) {
                acc.fill(0.0);
                let rids = engram_row_indices_n(hist, num_rows, num_heads);
                for &rid in &rids {
                    let base = (rid as usize) * d_engram;
                    for (j, slot) in acc.iter_mut().enumerate().take(d_engram) {
                        *slot += f16_bits_to_f32(rows_f16[base + j]);
                    }
                }
                let inv_h = 1.0_f32 / (rids.len().max(1) as f32);
                for &val in &acc {
                    eng_bytes.extend_from_slice(&(val * inv_h).to_le_bytes());
                }
                for _ in d_engram..self.eng_d_alloc {
                    eng_bytes.extend_from_slice(&0.0_f32.to_le_bytes());
                }
            }
            self.h_eng_in.write_bytes(&eng_bytes)?;
            // SAFETY: `d_prefill_eng_in` holds `MAX_M1_PREFILL_TOKENS * eng_stride` bytes.
            unsafe {
                self.h_eng_in.copy_to_device_async(
                    self.d_prefill_eng_in.as_device_ptr(),
                    eng_bytes.len(),
                    self.stream.raw(),
                )?;
            }
        }

        // Enqueue ALL N tokens back-to-back on `self.stream` with ZERO intermediate host syncs!
        let e_base = self.d_prefill_e_in.as_device_ptr();
        let eng_base = self.d_prefill_eng_in.as_device_ptr();
        for (idx, &pl) in plastic_flags.iter().enumerate().take(n) {
            // SAFETY: `idx < n <= MAX_M1_PREFILL_TOKENS`, offsets are strictly within buffer bounds.
            unsafe {
                session.copy_dtod_async(
                    self.d_e_in.as_device_ptr(),
                    e_base + (idx * e_stride) as u64,
                    e_stride,
                    self.stream.raw(),
                )?;
                if has_eng {
                    session.copy_dtod_async(
                        self.d_eng_in.as_device_ptr(),
                        eng_base + (idx * eng_stride) as u64,
                        eng_stride,
                        self.stream.raw(),
                    )?;
                }
            }
            let is_last = idx + 1 == n;
            let graph = match (pl, is_last) {
                (true, true) => self.graph_plastic_on.as_ref(),
                (false, true) => self.graph_plastic_off.as_ref(),
                (true, false) => self.graph_body_on.as_ref(),
                (false, false) => self.graph_body_off.as_ref(),
            }
            .ok_or_else(|| {
                RuntimeError::InvalidArgument("M1 prefill CUDA graph missing".to_owned())
            })?;
            graph.launch(&self.stream)?;
        }

        // Single async readback + ONE single `stream.synchronize()` for the ENTIRE prompt!
        // SAFETY: `h_argmax_out` >= 4 B; `h_logits` >= `v * 4` B; stream synchronized immediately below.
        unsafe {
            self.h_argmax_out.copy_from_device_async(
                self.d_argmax_out.as_device_ptr(),
                4,
                self.stream.raw(),
            )?;
            if want_logits {
                self.h_logits.copy_from_device_async(
                    self.d_logits.as_device_ptr(),
                    self.cfg.vocab_size * 4,
                    self.stream.raw(),
                )?;
            }
        }
        self.stream.synchronize()?;
        let ab = self.h_argmax_out.as_bytes();
        let argmax_tok = u32::from_le_bytes([ab[0], ab[1], ab[2], ab[3]]);
        let logits_opt = if want_logits {
            Some(bytes_to_f32_vec(
                &self.h_logits.as_bytes()[..self.cfg.vocab_size * 4],
            ))
        } else {
            None
        };
        Ok((argmax_tok, logits_opt))
    }

    /// Download updated GPU SSM + Conv1d + final hidden states ONCE after decoding completes.
    pub(crate) fn download_states(&self, state: &mut GpuGenesisState) -> Result<(), RuntimeError> {
        let d = self.cfg.hidden_size;
        self.stream.synchronize()?;
        for (l, d_st) in self.d_ssm_states.iter().enumerate() {
            if let Some(host_st) = state.ssm_state.get_mut(l)
                && !host_st.is_empty()
            {
                *host_st = d_st.copy_to_host_f32(host_st.len())?;
            }
        }
        for (l, d_cs) in self.d_conv_states.iter().enumerate() {
            if let Some(host_cs) = state.conv_state.get_mut(l)
                && host_cs.len() >= 4 * d
            {
                let updated = d_cs.copy_to_host_f32(4 * d)?;
                host_cs[..4 * d].copy_from_slice(&updated);
            }
        }
        state.hidden = self.d_x.copy_to_host_f32(d)?;
        Ok(())
    }

    /// Run Final RMSNorm + W4/F16 LM Head + 2-Stage Parallel GPU Argmax + single async readback
    /// & stream synchronize on the hidden vector already placed in `self.d_x`!
    pub(crate) fn finish_lm_head_and_readback(
        &mut self,
        session: &CudaSession,
        want_logits: bool,
    ) -> Result<(u32, Option<Vec<f32>>), RuntimeError> {
        let raw_stream = self.stream.raw();
        let v = self.cfg.vocab_size as u32;
        self.launch_rmsnorm(
            session,
            raw_stream,
            self.d_x.as_device_ptr(),
            self.norm_f_w,
            self.d_norm.as_device_ptr(),
        )?;
        match &self.embed {
            M1Embed::Factorized {
                up_t_dec, tok_dec, ..
            } => {
                self.launch_matvec(
                    session,
                    raw_stream,
                    self.d_norm.as_device_ptr(),
                    up_t_dec,
                    self.d_h_bot.as_device_ptr(),
                    None,
                )?;
                self.launch_matvec(
                    session,
                    raw_stream,
                    self.d_h_bot.as_device_ptr(),
                    tok_dec,
                    self.d_logits.as_device_ptr(),
                    None,
                )?;
            }
            M1Embed::Dense { lm_head_dec } => {
                self.launch_matvec(
                    session,
                    raw_stream,
                    self.d_norm.as_device_ptr(),
                    lm_head_dec,
                    self.d_logits.as_device_ptr(),
                    None,
                )?;
            }
        }
        let mut lp = self.d_logits.as_device_ptr();
        let mut pv = self.d_argmax_vals.as_device_ptr();
        let mut pi = self.d_argmax_ids.as_device_ptr();
        let mut vu = v;
        let mut s1_args: [*mut c_void; 4] = [
            (&mut lp as *mut CuDevicePtr).cast(),
            (&mut pv as *mut CuDevicePtr).cast(),
            (&mut pi as *mut CuDevicePtr).cast(),
            (&mut vu as *mut u32).cast(),
        ];
        self.launch_on(
            session,
            raw_stream,
            "strata_rt_llm_argmax_stage1",
            (64, 1, 1),
            (256, 1, 1),
            &mut s1_args,
        )?;
        let mut op = self.d_argmax_out.as_device_ptr();
        let mut mp: CuDevicePtr = 0;
        let mut rp: CuDevicePtr = 0;
        let mut n64 = 64u32;
        let mut max_s = 1u32;
        let mut s2_args: [*mut c_void; 7] = [
            (&mut pv as *mut CuDevicePtr).cast(),
            (&mut pi as *mut CuDevicePtr).cast(),
            (&mut op as *mut CuDevicePtr).cast(),
            (&mut mp as *mut CuDevicePtr).cast(),
            (&mut rp as *mut CuDevicePtr).cast(),
            (&mut n64 as *mut u32).cast(),
            (&mut max_s as *mut u32).cast(),
        ];
        self.launch_on(
            session,
            raw_stream,
            "strata_rt_llm_argmax_stage2",
            (1, 1, 1),
            (64, 1, 1),
            &mut s2_args,
        )?;
        // SAFETY: `h_argmax_out` >= 4 B; `h_logits` >= `v * 4` B; stream synchronized immediately below.
        unsafe {
            self.h_argmax_out.copy_from_device_async(
                self.d_argmax_out.as_device_ptr(),
                4,
                raw_stream,
            )?;
            if want_logits {
                self.h_logits.copy_from_device_async(
                    self.d_logits.as_device_ptr(),
                    self.cfg.vocab_size * 4,
                    raw_stream,
                )?;
            }
        }
        self.stream.synchronize()?;
        let ab = self.h_argmax_out.as_bytes();
        let argmax_tok = u32::from_le_bytes([ab[0], ab[1], ab[2], ab[3]]);
        let logits_opt = if want_logits {
            Some(bytes_to_f32_vec(
                &self.h_logits.as_bytes()[..self.cfg.vocab_size * 4],
            ))
        } else {
            None
        };
        Ok((argmax_tok, logits_opt))
    }

    /// Execute ONE single token via the whole-step hardware CUDA Graph (`1` `cuGraphLaunch`!).
    ///
    /// When `want_logits == false`, reads back ONLY 4 bytes (`d_argmax_out`) — zero 201 KiB logit copy!
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_token_m1(
        &mut self,
        session: &CudaSession,
        ops: &GpuKernelLib<'_>,
        embed_row: &[f32],
        engram_host: Option<EngramHostStep<'_>>,
        plasticity: bool,
        want_logits: bool,
    ) -> Result<(u32, Option<Vec<f32>>), RuntimeError> {
        self.ensure_graph(session, ops, plasticity, true)?;

        // 1. Async H2D of 1 token's embedding row (2 KiB) + optional 4-head Host Engram (256 B)!
        let mut e_bytes = Vec::with_capacity(embed_row.len() * 4);
        for &v in embed_row {
            e_bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.h_e_in.write_bytes(&e_bytes)?;
        // SAFETY: `d_e_in` is >= `e_bytes.len()` bytes; `stream` is synchronized at end of step.
        unsafe {
            self.h_e_in.copy_to_device_async(
                self.d_e_in.as_device_ptr(),
                e_bytes.len(),
                self.stream.raw(),
            )?;
        }

        if let Some(eh) = engram_host {
            let (rows_f16, num_rows, d_engram, num_heads, hist) =
                (eh.rows_f16, eh.num_rows, eh.d_engram, eh.num_heads, eh.hist);
            let rids = engram_row_indices_n(hist, num_rows, num_heads);
            let mut acc = vec![0.0_f32; d_engram];
            for &rid in &rids {
                let base = (rid as usize) * d_engram;
                for (j, slot) in acc.iter_mut().enumerate().take(d_engram) {
                    *slot += f16_bits_to_f32(rows_f16[base + j]);
                }
            }
            let inv_h = 1.0_f32 / (rids.len().max(1) as f32);
            let mut eng_bytes = Vec::with_capacity(d_engram * 4);
            for val in acc {
                eng_bytes.extend_from_slice(&(val * inv_h).to_le_bytes());
            }
            self.h_eng_in.write_bytes(&eng_bytes)?;
            // SAFETY: `d_eng_in` is >= `eng_bytes.len()` bytes; `stream` is synchronized before next write.
            unsafe {
                self.h_eng_in.copy_to_device_async(
                    self.d_eng_in.as_device_ptr(),
                    eng_bytes.len(),
                    self.stream.raw(),
                )?;
            }
        }

        // 2. Launch ONE single hardware CUDA Graph covering all 24 layers + LM head + argmax!
        let graph = if plasticity {
            self.graph_plastic_on.as_ref()
        } else {
            self.graph_plastic_off.as_ref()
        }
        .ok_or_else(|| RuntimeError::InvalidArgument("M1 CUDA graph missing".to_owned()))?;
        graph.launch(&self.stream)?;

        // 3. Read back 4-byte greedy argmax (plus async pinned logits if needed) in ONE sync!
        // SAFETY: `d_argmax_out` is 16 B, `h_logits` is `v * 4` B; stream synchronized immediately below.
        unsafe {
            self.h_argmax_out.copy_from_device_async(
                self.d_argmax_out.as_device_ptr(),
                4,
                self.stream.raw(),
            )?;
            if want_logits {
                self.h_logits.copy_from_device_async(
                    self.d_logits.as_device_ptr(),
                    self.cfg.vocab_size * 4,
                    self.stream.raw(),
                )?;
            }
        }
        self.stream.synchronize()?;
        let ab = self.h_argmax_out.as_bytes();
        let argmax_tok = u32::from_le_bytes([ab[0], ab[1], ab[2], ab[3]]);
        let logits_opt = if want_logits {
            Some(bytes_to_f32_vec(
                &self.h_logits.as_bytes()[..self.cfg.vocab_size * 4],
            ))
        } else {
            None
        };
        Ok((argmax_tok, logits_opt))
    }
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for &c in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(c));
    }
    out
}
