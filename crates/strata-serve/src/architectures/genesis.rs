//! Milestone 87 — `GENESIS-1` Unified Post-Transformer Architecture & Living-Session Persistence
//! (`#![forbid(unsafe_code)]`, zero `unwrap()`/`expect()`/`panic!()`).
//!
//! Combines all three Project GENESIS pillars in `strata-serve`:
//! 1. Slow knowledge projections (Procedural + LUT-VQ packed slow weights)
//! 2. Autonomously invented M86 `genesis_plasticity_v1` 4-axis nonlinear SRAM Living Weights
//!    (`mu=0.80, err_clip_c=1.00, surp_gamma=0.50, surp_beta=3.50, spec_rho=0.50, anchor_kappa=0.50`)
//!    stored per head as `[W1, W2, M1, M2]` (`4 * 32 * 32` FP32 = `16 KiB/head`, strict `O(1)` memory)
//! 3. Persistent Living Sessions (`PlasticSessionStore`) exposing bit-exact (`0.00e0`) binary
//!    save/load (`STGP0001` format + SHA-256 verification) for
//!    `POST /v1/sessions/{id}/save_plastic_state` and `POST /v1/sessions/{id}/load_plastic_state`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Mutex;

use strata_runtime::RuntimeError;
use strata_runtime::cpu_cold_moe::f16_bits_to_f32;
use strata_runtime::model_loader::{ModelArchConfig, StpkFile};
use strata_runtime::ngram_prefetch::{
    ENGRAM_HEADER_BYTES, ENGRAM_SHARD_MAGIC, engram_row_indices_n,
};

use super::{
    FamilyState, load_norm_or_ones, load_tensor_opt, load_tensor_or_det, matvec, rmsnorm, sigmoid,
    silu,
};

/// Fast-weight head dimension (`32x32` nonlinear residual MLP per head, `16 KiB/head` FP32).
pub const GENESIS_HEAD_DIM: usize = 32;
/// Binary magic for bit-exact persisted GENESIS-1/GENESIS-2 living-session plastic states (v1).
pub const PLASTIC_STATE_MAGIC: &[u8; 8] = b"STGP0001";
/// Binary magic for `GENESIS-3` dual-timescale + 0-VRAM episodic living-session state (v2).
pub const PLASTIC_STATE_MAGIC_V2: &[u8; 8] = b"STGP0002";

/// M86 autonomously discovered `genesis_plasticity_v1` constants.
const GENESIS_MU: f32 = 0.80;
const GENESIS_ERR_CLIP_C: f32 = 1.00;
const GENESIS_SURP_GAMMA: f32 = 0.50;
const GENESIS_SURP_BETA: f32 = 3.50;
const GENESIS_SPEC_RHO: f32 = 0.50;
const GENESIS_ANCHOR_KAPPA: f32 = 0.50;
const GENESIS_ETA_MAX_LEGACY: f32 = 0.10;
const GENESIS_LAM_MIN_LEGACY: f32 = 0.994;
const GENESIS_LAM_MAX_LEGACY: f32 = 0.9998;
const GENESIS_ETA_MAX_V2: f32 = 0.08;
const GENESIS_LAM_MIN_V2: f32 = 0.95;
const GENESIS_LAM_MAX_V2: f32 = 0.992;
const GENESIS_LAM_MIN_FAST_V3: f32 = 0.94;
const GENESIS_ETA_MAX_SLOW_V3: f32 = 0.025;
const GENESIS_LAM_MIN_SLOW_V3: f32 = 0.9992;
const GENESIS_LAM_MAX_SLOW_V3: f32 = 0.99998;

/// Optional M49 / `GENESIS-2` 0-VRAM Host-RAM Layer-2 Engram N-Gram table (`STENGM01`).
#[derive(Debug)]
struct HostEngramL2 {
    layer_idx: usize,
    num_rows: u64,
    d_engram: usize,
    num_heads: usize,
    /// Raw FP16 bits `[num_rows * d_engram]` strictly in CPU Host RAM (`0 B` GPU VRAM!).
    rows_f16: Vec<u16>,
    proj: Vec<f32>,   // [d_model, d_engram]
    gate_w: Vec<f32>, // [d_model, d_model]
    gate_b: Vec<f32>, // [d_model]
}

#[derive(Debug)]
enum GenesisEmbed {
    /// Legacy dense embedding + LM head `[V, d]`.
    Dense { embed: Vec<f32>, lm_head: Vec<f32> },
    /// Factorized tied embedding `tok_weight [V, d_emb]` + `up_weight [d, d_emb]`.
    Factorized {
        d_emb: usize,
        tok_weight: Vec<f32>,
        up_weight: Vec<f32>,
    },
}

#[derive(Debug)]
struct Genesis1Layer {
    norm1: Vec<f32>,
    norm2: Vec<f32>,
    /// When `Some`, this layer is a `GENESIS-2.5` Tier-2 `StrataGatedRecurrence` (`head_dim=64`) spine layer.
    rec_g_w: Option<Vec<f32>>, // [d/64, d]
    rec_g_b: Option<Vec<f32>>,      // [d/64]
    local_conv_w: Option<Vec<f32>>, // [d, 4]
    local_conv_b: Option<Vec<f32>>, // [d]
    q_proj: Option<Vec<f32>>,       // [d_inner, d]; None => share `k_proj`
    k_proj: Vec<f32>,               // [d_inner, d]
    v_proj: Vec<f32>,               // [d_inner, d]
    o_proj: Vec<f32>,               // [d, d_inner]
    eta_w: Vec<f32>,                // [n_heads, d]
    eta_b: Vec<f32>,                // [n_heads]
    lam_w: Vec<f32>,                // [n_heads, d]
    lam_b: Vec<f32>,                // [n_heads]
    /// Meta-learned initial fast weights `[n_heads * 32 * 32]` (also consolidation anchor!).
    w1_init: Vec<f32>,
    w2_init: Vec<f32>,
    ttt_norm_w: Vec<f32>, // [32]
    ttt_norm_b: Vec<f32>, // [32]
    gate_proj: Vec<f32>,  // [d_ffn, d]
    up_proj: Vec<f32>,    // [d_ffn, d]
    down_proj: Vec<f32>,  // [d, d_ffn]
}

/// Pure-Rust `GENESIS-1` / `GENESIS-2` executor with live M86 `genesis_plasticity_v1` fast-weight brains.
#[derive(Debug)]
pub struct Genesis1Model {
    pub cfg: ModelArchConfig,
    n_heads: usize,
    d_inner: usize,
    d_ffn: usize,
    embed: GenesisEmbed,
    norm_f: Vec<f32>,
    layers: Vec<Genesis1Layer>,
    engram_l2: Option<HostEngramL2>,
    engram_proj_w: Option<Vec<f32>>,
    engram_gate_w: Option<Vec<f32>>,
    engram_gate_b: Option<Vec<f32>>,
}

impl Genesis1Model {
    pub fn from_stpk(stpk: &StpkFile) -> Result<Self, RuntimeError> {
        let cfg = stpk.config.clone();
        let d = cfg.hidden_size;
        let v = cfg.vocab_size;
        let n_layers = cfg.num_hidden_layers;
        let n_heads = (d / GENESIS_HEAD_DIM).max(1);
        let d_inner = n_heads * GENESIS_HEAD_DIM;
        let d_ffn = cfg.intermediate_size.max(d);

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
            let tok_weight = stpk.decode_tensor_f32("model.embed_tokens.tok_weight")?;
            let up_weight = stpk.decode_tensor_f32("model.embed_tokens.up_weight")?;
            GenesisEmbed::Factorized {
                d_emb,
                tok_weight,
                up_weight,
            }
        } else {
            let emb = load_tensor_or_det(
                stpk,
                &["model.embed_tokens.weight".to_owned()],
                v * d,
                d,
                8701,
            );
            let lm_head = load_tensor_or_det(
                stpk,
                &[
                    "lm_head.weight".to_owned(),
                    "model.embed_tokens.weight".to_owned(),
                ],
                v * d,
                d,
                8702,
            );
            GenesisEmbed::Dense {
                embed: emb,
                lm_head,
            }
        };
        let norm_f = load_norm_or_ones(stpk, &["model.norm.weight".to_owned()], d);

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let norm1 = load_norm_or_ones(
                stpk,
                &[format!("model.layers.{l}.input_layernorm.weight")],
                d,
            );
            let norm2 = load_norm_or_ones(
                stpk,
                &[format!("model.layers.{l}.post_attention_layernorm.weight")],
                d,
            );
            let rec_heads = (d / 64).max(1);
            let rec_g_w = if d.is_multiple_of(64) {
                load_tensor_opt(
                    stpk,
                    &[format!("model.layers.{l}.rec.g_proj.weight")],
                    rec_heads * d,
                )
            } else {
                None
            };
            let rec_g_b = if rec_g_w.is_some() {
                Some(
                    load_tensor_opt(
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
                load_tensor_opt(
                    stpk,
                    &[format!("model.layers.{l}.local_conv.weight")],
                    d * 4,
                )
            };
            let local_conv_b = if local_conv_w.is_some() {
                Some(
                    load_tensor_opt(stpk, &[format!("model.layers.{l}.local_conv.bias")], d)
                        .unwrap_or_else(|| vec![0.0_f32; d]),
                )
            } else {
                None
            };
            let k_proj = load_tensor_or_det(
                stpk,
                &[
                    format!("model.layers.{l}.rec.k_proj.weight"),
                    format!("model.layers.{l}.self_attn.k_proj.weight"),
                ],
                d_inner * d,
                d,
                8711 + l as u64 * 17,
            );
            let q_proj = if is_rec_layer {
                Some(load_tensor_or_det(
                    stpk,
                    &[format!("model.layers.{l}.rec.q_proj.weight")],
                    d_inner * d,
                    d,
                    8710 + l as u64 * 17,
                ))
            } else if local_conv_w.is_some() {
                load_tensor_opt(
                    stpk,
                    &[format!("model.layers.{l}.self_attn.q_proj.weight")],
                    d_inner * d,
                )
            } else {
                Some(load_tensor_or_det(
                    stpk,
                    &[format!("model.layers.{l}.self_attn.q_proj.weight")],
                    d_inner * d,
                    d,
                    8710 + l as u64 * 17,
                ))
            };
            let v_proj = load_tensor_or_det(
                stpk,
                &[
                    format!("model.layers.{l}.rec.v_proj.weight"),
                    format!("model.layers.{l}.self_attn.v_proj.weight"),
                ],
                d_inner * d,
                d,
                8712 + l as u64 * 17,
            );
            let o_proj = load_tensor_or_det(
                stpk,
                &[
                    format!("model.layers.{l}.rec.o_proj.weight"),
                    format!("model.layers.{l}.self_attn.o_proj.weight"),
                ],
                d * d_inner,
                d_inner,
                8713 + l as u64 * 17,
            );
            let eta_w = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.plastic.eta_proj.weight")],
                n_heads * d,
            )
            .unwrap_or_else(|| vec![0.0_f32; n_heads * d]);
            let eta_b = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.plastic.eta_proj.bias")],
                n_heads,
            )
            .unwrap_or_else(|| vec![0.0_f32; n_heads]);
            let lam_w = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.plastic.lam_proj.weight")],
                n_heads * d,
            )
            .unwrap_or_else(|| vec![0.0_f32; n_heads * d]);
            let lam_b = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.plastic.lam_proj.bias")],
                n_heads,
            )
            .unwrap_or_else(|| vec![1.2_f32; n_heads]);

            let mat_elems = n_heads * GENESIS_HEAD_DIM * GENESIS_HEAD_DIM;
            let w1_init = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.plastic.w1_init")],
                mat_elems,
                GENESIS_HEAD_DIM * 16,
                8720 + l as u64 * 17,
            );
            let w2_init = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.plastic.w2_init")],
                mat_elems,
                GENESIS_HEAD_DIM * 16,
                8721 + l as u64 * 17,
            );
            let ttt_norm_w = load_norm_or_ones(
                stpk,
                &[format!("model.layers.{l}.plastic.ttt_norm.weight")],
                GENESIS_HEAD_DIM,
            );
            let ttt_norm_b = load_tensor_opt(
                stpk,
                &[format!("model.layers.{l}.plastic.ttt_norm.bias")],
                GENESIS_HEAD_DIM,
            )
            .unwrap_or_else(|| vec![0.0_f32; GENESIS_HEAD_DIM]);
            let gate_proj = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.mlp.gate_proj.weight")],
                d_ffn * d,
                d,
                8730 + l as u64 * 17,
            );
            let up_proj = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.mlp.up_proj.weight")],
                d_ffn * d,
                d,
                8731 + l as u64 * 17,
            );
            let down_proj = load_tensor_or_det(
                stpk,
                &[format!("model.layers.{l}.mlp.down_proj.weight")],
                d * d_ffn,
                d_ffn,
                8732 + l as u64 * 17,
            );
            layers.push(Genesis1Layer {
                norm1,
                norm2,
                rec_g_w,
                rec_g_b,
                local_conv_w,
                local_conv_b,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                eta_w,
                eta_b,
                lam_w,
                lam_b,
                w1_init,
                w2_init,
                ttt_norm_w,
                ttt_norm_b,
                gate_proj,
                up_proj,
                down_proj,
            });
        }

        let engram_dim = cfg.engram_dim;
        let engram_proj_w = if engram_dim > 0 {
            load_tensor_opt(
                stpk,
                &["model.mem_l2.proj.weight".to_owned()],
                d * engram_dim,
            )
        } else {
            None
        };
        let engram_gate_w = if engram_dim > 0 {
            load_tensor_opt(stpk, &["model.mem_l2.gate.weight".to_owned()], d * d)
        } else {
            None
        };
        let engram_gate_b = if engram_dim > 0 {
            load_tensor_opt(stpk, &["model.mem_l2.gate.bias".to_owned()], d)
        } else {
            None
        };

        Ok(Self {
            cfg,
            n_heads,
            d_inner,
            d_ffn,
            embed,
            norm_f,
            layers,
            engram_l2: None,
            engram_proj_w,
            engram_gate_w,
            engram_gate_b,
        })
    }

    /// Attach a companion 0-VRAM Host-RAM `.engram` (`STENGM01`) shard for `GENESIS-2` Layer-2 memory.
    pub fn attach_engram_shard(&mut self, path: &Path) -> Result<(), RuntimeError> {
        let (Some(proj), Some(gate_w), Some(gate_b)) = (
            self.engram_proj_w.clone(),
            self.engram_gate_w.clone(),
            self.engram_gate_b.clone(),
        ) else {
            return Ok(());
        };
        let bytes = fs::read(path).map_err(|e| {
            RuntimeError::InvalidArgument(format!(
                "failed to read engram shard `{}`: {e}",
                path.display()
            ))
        })?;
        if bytes.len() < ENGRAM_HEADER_BYTES || &bytes[0..8] != ENGRAM_SHARD_MAGIC {
            return Err(RuntimeError::InvalidArgument(
                "invalid .engram shard header (expected STENGM01)".to_owned(),
            ));
        }
        let d_engram = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let num_rows = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let payload = &bytes[ENGRAM_HEADER_BYTES..];
        let expected_elems = (num_rows as usize).saturating_mul(d_engram);
        if payload.len() < expected_elems.saturating_mul(2) {
            return Err(RuntimeError::InvalidArgument(
                "truncated .engram shard payload".to_owned(),
            ));
        }
        let mut rows_f16 = Vec::with_capacity(expected_elems);
        for &chunk in payload[..expected_elems * 2].as_chunks::<2>().0 {
            rows_f16.push(u16::from_le_bytes(chunk));
        }
        let hdr_heads = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]) as usize;
        let num_heads = if hdr_heads > 0 {
            hdr_heads
        } else if self.cfg.engram_heads > 0 {
            self.cfg.engram_heads
        } else {
            16
        };
        let layer_idx = self
            .cfg
            .engram_layer
            .min(self.layers.len().saturating_sub(1));
        self.engram_l2 = Some(HostEngramL2 {
            layer_idx,
            num_rows,
            d_engram,
            num_heads,
            rows_f16,
            proj,
            gate_w,
            gate_b,
        });
        Ok(())
    }

    #[must_use]
    pub fn new_state(&self) -> FamilyState {
        let mut st = FamilyState::new(self.layers.len(), self.cfg.hidden_size, self.cfg.vocab_size);
        let mat = GENESIS_HEAD_DIM * GENESIS_HEAD_DIM;
        let d = self.cfg.hidden_size;
        for (l, layer) in self.layers.iter().enumerate() {
            if layer.rec_g_w.is_some() {
                // `StrataGatedRecurrence` state `[H_rec, 64, 64]` initialized to zeros.
                let h_rec = (d / 64).max(1);
                st.ssm_state[l] = vec![0.0_f32; h_rec * 64 * 64];
            } else {
                // Layout per living layer: `[n_heads, 4, 32, 32]` -> `[W1, W2, M1, M2]` from `(W1_0, W2_0, 0, 0)`.
                let mut s = vec![0.0_f32; self.n_heads * 4 * mat];
                for h in 0..self.n_heads {
                    let h_off = h * 4 * mat;
                    let w_off = h * mat;
                    s[h_off..h_off + mat].copy_from_slice(&layer.w1_init[w_off..w_off + mat]);
                    s[h_off + mat..h_off + 2 * mat]
                        .copy_from_slice(&layer.w2_init[w_off..w_off + mat]);
                }
                st.ssm_state[l] = s;
            }
            // Reserve `[4 * d + 2]` on v2/hybrid layers (and always on layer 0 if engram is configured).
            let conv_len = if layer.local_conv_w.is_some() || (l == 0 && self.cfg.engram_dim > 0) {
                4 * d + 2
            } else {
                d
            };
            st.conv_state[l] = vec![0.0_f32; conv_len];
        }
        st
    }

    pub fn forward_token(&self, tok: u32, pos: usize, state: &mut FamilyState) {
        self.forward_token_with_plasticity(tok, pos, state, true);
    }

    pub fn forward_token_with_plasticity(
        &self,
        tok: u32,
        pos: usize,
        state: &mut FamilyState,
        plasticity: bool,
    ) {
        let d = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps.max(1e-6);
        let tok_idx = (tok as usize) % self.cfg.vocab_size;
        let mut tok_emb = vec![0.0_f32; d];
        match &self.embed {
            GenesisEmbed::Dense { embed, .. } => {
                tok_emb.copy_from_slice(&embed[tok_idx * d..(tok_idx + 1) * d]);
            }
            GenesisEmbed::Factorized {
                d_emb,
                tok_weight,
                up_weight,
            } => {
                let row = &tok_weight[tok_idx * *d_emb..(tok_idx + 1) * *d_emb];
                matvec(up_weight, row, &mut tok_emb, d, *d_emb);
            }
        }
        state.hidden.copy_from_slice(&tok_emb);

        // Track 3-token history `[t-2, t-1, t]` for optional Layer-2 Host-RAM Engram (`GENESIS-2`).
        let mut hist = [0u32, 0u32, tok];
        if !state.conv_state.is_empty() && state.conv_state[0].len() >= 4 * d + 2 {
            hist[0] = state.conv_state[0][4 * d].to_bits();
            hist[1] = state.conv_state[0][4 * d + 1].to_bits();
            state.conv_state[0][4 * d] = f32::from_bits(hist[1]);
            state.conv_state[0][4 * d + 1] = f32::from_bits(tok);
        }

        let mut n1 = vec![0.0_f32; d];
        let mut h_mix = vec![0.0_f32; d];
        let mut prev_h_mix = vec![0.0_f32; d];
        let mut q_all = vec![0.0_f32; self.d_inner];
        let mut k_all = vec![0.0_f32; self.d_inner];
        let mut v_all = vec![0.0_f32; self.d_inner];
        let mut eta_raw = vec![0.0_f32; self.n_heads];
        let mut lam_raw = vec![0.0_f32; self.n_heads];
        let mut y_inner = vec![0.0_f32; self.d_inner];
        let mut o_out = vec![0.0_f32; d];
        let mut gate_buf = vec![0.0_f32; self.d_ffn];
        let mut up_buf = vec![0.0_f32; self.d_ffn];
        let mut ffn_out = vec![0.0_f32; d];

        let res_scale = 1.0_f32 / ((2 * self.layers.len().max(1)) as f32).sqrt();
        let mat = GENESIS_HEAD_DIM * GENESIS_HEAD_DIM;

        for (l, layer) in self.layers.iter().enumerate() {
            // Optional `GENESIS-2` Layer-2 0-VRAM Host-RAM Engram fusion (right before `layer_idx`).
            if let Some(eng) = &self.engram_l2
                && l == eng.layer_idx
            {
                let row_ids = engram_row_indices_n(hist, eng.num_rows, eng.num_heads);
                let mut gathered = vec![0.0_f32; eng.d_engram];
                for &rid in &row_ids {
                    let base = (rid as usize) * eng.d_engram;
                    for (j, slot) in gathered.iter_mut().enumerate().take(eng.d_engram) {
                        *slot += f16_bits_to_f32(eng.rows_f16[base + j]);
                    }
                }
                let inv_h = 1.0_f32 / (row_ids.len() as f32);
                for v in &mut gathered {
                    *v *= inv_h;
                }
                let mut e_proj = vec![0.0_f32; d];
                let mut g_lin = vec![0.0_f32; d];
                matvec(&eng.proj, &gathered, &mut e_proj, d, eng.d_engram);
                matvec(&eng.gate_w, &state.hidden, &mut g_lin, d, d);
                for i in 0..d {
                    let g = sigmoid(g_lin[i] + eng.gate_b[i]);
                    state.hidden[i] += g * e_proj[i];
                }
            }

            rmsnorm(&state.hidden, &layer.norm1, eps, false, &mut n1);
            if let (Some(gw), Some(gb)) = (&layer.rec_g_w, &layer.rec_g_b) {
                // `GENESIS-2.5` Tier-2 Spine: exact `StrataGatedRecurrence` (`head_dim=64`, `g in (0.65, 0.98)`).
                let h_rec = d / 64;
                if let Some(qp) = &layer.q_proj {
                    matvec(qp, &n1, &mut q_all, d, d);
                }
                matvec(&layer.k_proj, &n1, &mut k_all, d, d);
                matvec(&layer.v_proj, &n1, &mut v_all, d, d);
                let mut g_raw = vec![0.0_f32; h_rec];
                matvec(gw, &n1, &mut g_raw, h_rec, d);
                let ssm = &mut state.ssm_state[l];
                for hi in 0..h_rec {
                    let off = hi * 64;
                    let qh = rms_norm_scale_64(&q_all[off..off + 64], 0.25);
                    let kh = rms_norm_scale_64(&k_all[off..off + 64], 0.25);
                    let vh = &v_all[off..off + 64];
                    let gh = sigmoid(g_raw[hi] + gb[hi]) * 0.33 + 0.65;
                    let h_off = hi * 64 * 64;
                    let st_mat = &mut ssm[h_off..h_off + 64 * 64];
                    for r in 0..64 {
                        let kr = kh[r];
                        let row = &mut st_mat[r * 64..(r + 1) * 64];
                        for c in 0..64 {
                            row[c] = gh * row[c] + kr * vh[c];
                        }
                    }
                    let out_h = &mut y_inner[off..off + 64];
                    out_h.fill(0.0);
                    for r in 0..64 {
                        let qr = qh[r];
                        let row = &st_mat[r * 64..(r + 1) * 64];
                        for c in 0..64 {
                            out_h[c] += qr * row[c];
                        }
                    }
                }
                matvec(&layer.o_proj, &y_inner, &mut o_out, d, d);
                for (dst, &val) in state.hidden.iter_mut().zip(o_out.iter()) {
                    *dst += res_scale * val;
                }
            } else {
                let is_v2 = layer.local_conv_w.is_some();
                if let (Some(cw), Some(cb)) = (&layer.local_conv_w, &layer.local_conv_b) {
                    let cs = &mut state.conv_state[l];
                    // Conv1d(k=4): `[t-3, t-2, t-1]` stored in `cs[0..3*d]`, current `n1` is tap 3.
                    for i in 0..d {
                        let c0 = cs[i];
                        let c1 = cs[d + i];
                        let c2 = cs[2 * d + i];
                        let c3 = n1[i];
                        let w_off = i * 4;
                        let conv_v = cw[w_off] * c0
                            + cw[w_off + 1] * c1
                            + cw[w_off + 2] * c2
                            + cw[w_off + 3] * c3
                            + cb[i];
                        h_mix[i] = c3 + 0.30 * silu(conv_v);
                        // Shift conv ring
                        cs[i] = c1;
                        cs[d + i] = c2;
                        cs[2 * d + i] = c3;
                    }
                    prev_h_mix.copy_from_slice(&cs[3 * d..4 * d]);
                    cs[3 * d..4 * d].copy_from_slice(&h_mix);
                } else {
                    h_mix.copy_from_slice(&n1);
                    prev_h_mix.copy_from_slice(&n1);
                }

                if let Some(qp) = &layer.q_proj {
                    matvec(qp, &h_mix, &mut q_all, self.d_inner, d);
                } else {
                    matvec(&layer.k_proj, &h_mix, &mut q_all, self.d_inner, d);
                }
                let do_update = plasticity && (!is_v2 || pos > 0);
                if do_update {
                    matvec(&layer.k_proj, &prev_h_mix, &mut k_all, self.d_inner, d);
                    matvec(&layer.v_proj, &tok_emb, &mut v_all, self.d_inner, d);
                    matvec(&layer.eta_w, &h_mix, &mut eta_raw, self.n_heads, d);
                    matvec(&layer.lam_w, &h_mix, &mut lam_raw, self.n_heads, d);
                }

                let is_dual_v3 = self
                    .cfg
                    .model_type
                    .to_ascii_lowercase()
                    .contains("genesis3");
                let half_h = self.n_heads / 2;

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

                let ssm = &mut state.ssm_state[l];
                for h in 0..self.n_heads {
                    let (eta_max, lam_min, lam_max) = if is_dual_v3 && half_h > 0 {
                        if h >= half_h {
                            (
                                eta_slow_cfg,
                                GENESIS_LAM_MIN_SLOW_V3,
                                GENESIS_LAM_MAX_SLOW_V3,
                            )
                        } else {
                            (eta_fast_cfg, GENESIS_LAM_MIN_FAST_V3, GENESIS_LAM_MAX_V2)
                        }
                    } else if is_v2 {
                        (eta_fast_cfg, GENESIS_LAM_MIN_V2, GENESIS_LAM_MAX_V2)
                    } else {
                        (
                            GENESIS_ETA_MAX_LEGACY,
                            GENESIS_LAM_MIN_LEGACY,
                            GENESIS_LAM_MAX_LEGACY,
                        )
                    };
                    let qh =
                        l2_normalize_32(&q_all[h * GENESIS_HEAD_DIM..(h + 1) * GENESIS_HEAD_DIM]);
                    let h_off = h * 4 * mat;
                    let y_head = if do_update {
                        let kh = l2_normalize_32(
                            &k_all[h * GENESIS_HEAD_DIM..(h + 1) * GENESIS_HEAD_DIM],
                        );
                        let vh = l2_normalize_32(
                            &v_all[h * GENESIS_HEAD_DIM..(h + 1) * GENESIS_HEAD_DIM],
                        );
                        let eta_h = eta_max * sigmoid(eta_raw[h] + layer.eta_b[h]);
                        let lam_h =
                            lam_min + (lam_max - lam_min) * sigmoid(lam_raw[h] + layer.lam_b[h]);
                        let w_off = h * mat;
                        let w1_0 = &layer.w1_init[w_off..w_off + mat];
                        let w2_0 = &layer.w2_init[w_off..w_off + mat];
                        genesis_plasticity_v1_head_step(
                            &qh,
                            &kh,
                            &vh,
                            eta_h,
                            lam_h,
                            w1_0,
                            w2_0,
                            &mut ssm[h_off..h_off + 4 * mat],
                        )
                    } else {
                        genesis_readout_only_head(&qh, &ssm[h_off..h_off + 2 * mat])
                    };
                    let y_norm = layernorm_32(&y_head, &layer.ttt_norm_w, &layer.ttt_norm_b);
                    y_inner[h * GENESIS_HEAD_DIM..(h + 1) * GENESIS_HEAD_DIM]
                        .copy_from_slice(&y_norm);
                }

                matvec(&layer.o_proj, &y_inner, &mut o_out, d, self.d_inner);
                for (dst, &val) in state.hidden.iter_mut().zip(o_out.iter()) {
                    *dst += res_scale * val;
                }
            }

            rmsnorm(&state.hidden, &layer.norm2, eps, false, &mut n1);
            matvec(&layer.gate_proj, &n1, &mut gate_buf, self.d_ffn, d);
            matvec(&layer.up_proj, &n1, &mut up_buf, self.d_ffn, d);
            for (g, &u) in gate_buf.iter_mut().zip(up_buf.iter()) {
                *g = silu(*g) * u;
            }
            matvec(&layer.down_proj, &gate_buf, &mut ffn_out, d, self.d_ffn);
            for (dst, &val) in state.hidden.iter_mut().zip(ffn_out.iter()) {
                *dst += res_scale * val;
            }
        }

        rmsnorm(&state.hidden, &self.norm_f, eps, false, &mut state.normed);
        match &self.embed {
            GenesisEmbed::Dense { lm_head, .. } => {
                matvec(
                    lm_head,
                    &state.normed,
                    &mut state.logits,
                    self.cfg.vocab_size,
                    d,
                );
            }
            GenesisEmbed::Factorized {
                d_emb,
                tok_weight,
                up_weight,
            } => {
                // `h_bot = up_weight^T @ normed` (`[d_emb]`), then `logits = tok_weight @ h_bot` (`[V]`).
                let mut h_bot = vec![0.0_f32; *d_emb];
                for r in 0..d {
                    let nv = state.normed[r];
                    let row = &up_weight[r * *d_emb..(r + 1) * *d_emb];
                    for c in 0..*d_emb {
                        h_bot[c] += row[c] * nv;
                    }
                }
                matvec(
                    tok_weight,
                    &h_bot,
                    &mut state.logits,
                    self.cfg.vocab_size,
                    *d_emb,
                );
            }
        }
        state.seq_len += 1;
    }
}

fn genesis_readout_only_head(
    q: &[f32; GENESIS_HEAD_DIM],
    w12_slice: &[f32],
) -> [f32; GENESIS_HEAD_DIM] {
    const N: usize = GENESIS_HEAD_DIM;
    const MAT: usize = N * N;
    let (w1, w2) = w12_slice.split_at(MAT);
    let mut hq = [0.0_f32; N];
    for r in 0..N {
        let mut acc = 0.0_f32;
        for c in 0..N {
            acc += w1[r * N + c] * q[c];
        }
        hq[r] = silu(acc);
    }
    let mut y = [0.0_f32; N];
    for r in 0..N {
        let mut acc = q[r];
        for c in 0..N {
            acc += w2[r * N + c] * hq[c];
        }
        y[r] = acc;
    }
    y
}

fn rms_norm_scale_64(x: &[f32], scale: f32) -> [f32; 64] {
    let mut ss = 0.0_f32;
    for &v in x.iter().take(64) {
        ss += v * v;
    }
    let inv = scale / (ss / 64.0_f32 + 1e-6_f32).sqrt();
    let mut out = [0.0_f32; 64];
    for i in 0..64 {
        out[i] = x[i] * inv;
    }
    out
}

fn l2_normalize_32(x: &[f32]) -> [f32; GENESIS_HEAD_DIM] {
    let mut ss = 0.0_f32;
    for &v in x.iter().take(GENESIS_HEAD_DIM) {
        ss += v * v;
    }
    let inv = 1.0_f32 / (ss + 1e-10_f32).sqrt();
    let mut out = [0.0_f32; GENESIS_HEAD_DIM];
    for i in 0..GENESIS_HEAD_DIM {
        out[i] = x[i] * inv;
    }
    out
}

fn layernorm_32(x: &[f32; GENESIS_HEAD_DIM], w: &[f32], b: &[f32]) -> [f32; GENESIS_HEAD_DIM] {
    let mut mean = 0.0_f32;
    for &v in x {
        mean += v;
    }
    mean /= GENESIS_HEAD_DIM as f32;
    let mut var = 0.0_f32;
    for &v in x {
        let d = v - mean;
        var += d * d;
    }
    let inv = 1.0_f32 / (var / (GENESIS_HEAD_DIM as f32) + 1e-5_f32).sqrt();
    let mut out = [0.0_f32; GENESIS_HEAD_DIM];
    for i in 0..GENESIS_HEAD_DIM {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
    out
}

/// 2-step Newton-Schulz orthogonalizer on a `32x32` matrix (matches M83/M86 PTX `NS2`).
fn newton_schulz_2_32x32(m: &[f32]) -> [f32; GENESIS_HEAD_DIM * GENESIS_HEAD_DIM] {
    const N: usize = GENESIS_HEAD_DIM;
    const A_C: f32 = 3.4445;
    const B_C: f32 = -4.7750;
    const C_C: f32 = 2.0315;
    let mut norm_sq = 0.0_f32;
    for &v in m.iter().take(N * N) {
        norm_sq += v * v;
    }
    let inv = 1.0_f32 / (norm_sq.sqrt() + 1e-7_f32);
    let mut x = [0.0_f32; N * N];
    for i in 0..N * N {
        x[i] = m[i] * inv;
    }
    let mut a = [0.0_f32; N * N];
    let mut b = [0.0_f32; N * N];
    let mut nxt = [0.0_f32; N * N];
    for _ in 0..2 {
        // A = X @ X^T
        for i in 0..N {
            for j in 0..N {
                let mut acc = 0.0_f32;
                for k in 0..N {
                    acc += x[i * N + k] * x[j * N + k];
                }
                a[i * N + j] = acc;
            }
        }
        // B = b*A + c*(A @ A)
        for i in 0..N {
            for j in 0..N {
                let mut a2 = 0.0_f32;
                for k in 0..N {
                    a2 += a[i * N + k] * a[k * N + j];
                }
                b[i * N + j] = B_C * a[i * N + j] + C_C * a2;
            }
        }
        // X = a*X + B @ X
        for i in 0..N {
            for j in 0..N {
                let mut bx = 0.0_f32;
                for k in 0..N {
                    bx += b[i * N + k] * x[k * N + j];
                }
                nxt[i * N + j] = A_C * x[i * N + j] + bx;
            }
        }
        x = nxt;
    }
    x
}

/// Exact single-token M86 `genesis_plasticity_v1` 4-axis update on one `32x32` fast-weight head.
#[allow(clippy::too_many_arguments)]
fn genesis_plasticity_v1_head_step(
    q: &[f32; GENESIS_HEAD_DIM],
    k: &[f32; GENESIS_HEAD_DIM],
    v: &[f32; GENESIS_HEAD_DIM],
    eta: f32,
    lam: f32,
    w1_0: &[f32],
    w2_0: &[f32],
    head_state: &mut [f32], // [4 * 32 * 32] = [W1, W2, M1, M2]
) -> [f32; GENESIS_HEAD_DIM] {
    const N: usize = GENESIS_HEAD_DIM;
    const MAT: usize = N * N;

    let (w1_slice, rest1) = head_state.split_at_mut(MAT);
    let (w2_slice, rest2) = rest1.split_at_mut(MAT);
    let (m1_slice, m2_slice) = rest2.split_at_mut(MAT);

    // 1. Fast-MLP forward on k: z1 = W1 @ k, h = silu(z1), pred = k + W2 @ h
    let mut z1 = [0.0_f32; N];
    let mut h = [0.0_f32; N];
    for r in 0..N {
        let mut acc = 0.0_f32;
        for c in 0..N {
            acc += w1_slice[r * N + c] * k[c];
        }
        z1[r] = acc;
        h[r] = silu(acc);
    }
    let mut err = [0.0_f32; N];
    let mut err_sq = 0.0_f32;
    for r in 0..N {
        let mut acc = k[r];
        for c in 0..N {
            acc += w2_slice[r * N + c] * h[c];
        }
        let e = acc - v[r];
        err[r] = e;
        err_sq += e * e;
    }

    // Axis A: Huber-tanh error clipping (c = 1.0)
    let mut d2 = [0.0_f32; N];
    for r in 0..N {
        d2[r] = (GENESIS_ERR_CLIP_C * err[r]).tanh() / GENESIS_ERR_CLIP_C;
    }

    // Axis B: Surprise-modulated LR (gamma = 0.50, beta = 3.50)
    let rms_e = (err_sq / (N as f32) + 1e-6_f32).sqrt();
    let surp_fac = 1.0_f32 + GENESIS_SURP_GAMMA * ((GENESIS_SURP_BETA * rms_e).tanh() - 0.5_f32);
    let eta_eff = eta * surp_fac;

    // Backprop through fast MLP: dh = W2^T @ d2, d1 = dh * silu'(z1)
    let mut d1 = [0.0_f32; N];
    for c in 0..N {
        let mut dh = 0.0_f32;
        for r in 0..N {
            dh += w2_slice[r * N + c] * d2[r];
        }
        let s = sigmoid(z1[c].clamp(-20.0, 20.0));
        d1[c] = dh * (s * (1.0_f32 + z1[c] * (1.0_f32 - s)));
    }

    // Update momentum M1, M2
    for r in 0..N {
        for c in 0..N {
            let idx = r * N + c;
            m1_slice[idx] = GENESIS_MU * m1_slice[idx] + d1[r] * k[c];
            m2_slice[idx] = GENESIS_MU * m2_slice[idx] + d2[r] * h[c];
        }
    }

    // Axis C: Momentum-coupled spectral update (rho = 0.50)
    let ns1 = newton_schulz_2_32x32(m1_slice);
    let ns2 = newton_schulz_2_32x32(m2_slice);

    // Axis D: Dual fast/slow synaptic consolidation toward W1_0 / W2_0 (kappa = 0.50)
    let anc = GENESIS_ANCHOR_KAPPA * (1.0_f32 - lam);
    let om_rho = 1.0_f32 - GENESIS_SPEC_RHO;
    for idx in 0..MAT {
        let u1 = om_rho * m1_slice[idx] + GENESIS_SPEC_RHO * ns1[idx];
        let u2 = om_rho * m2_slice[idx] + GENESIS_SPEC_RHO * ns2[idx];
        w1_slice[idx] = lam * w1_slice[idx] + anc * w1_0[idx] - eta_eff * u1;
        w2_slice[idx] = lam * w2_slice[idx] + anc * w2_0[idx] - eta_eff * u2;
    }

    // Fast-MLP readout on query q
    let mut hq = [0.0_f32; N];
    for r in 0..N {
        let mut acc = 0.0_f32;
        for c in 0..N {
            acc += w1_slice[r * N + c] * q[c];
        }
        hq[r] = silu(acc);
    }
    let mut y = [0.0_f32; N];
    for r in 0..N {
        let mut acc = q[r];
        for c in 0..N {
            acc += w2_slice[r * N + c] * hq[c];
        }
        y[r] = acc;
    }
    y
}

// =============================================================================
// Persistent Living-Session Store (`save_plastic_state` / `load_plastic_state`)
// =============================================================================

/// Metadata returned by `save_plastic_state`, `load_plastic_state`, and `reset_plastic_session`.
#[derive(Debug, Clone)]
pub struct PlasticStateSummary {
    pub session_id: String,
    pub state_bytes: usize,
    pub seq_len: usize,
    pub n_layers: usize,
    pub sha256: String,
    pub status: String,
}

/// Output of advancing a persistent living session by one or more tokens.
#[derive(Debug, Clone)]
pub struct PlasticStepResult {
    pub session_id: String,
    pub seq_len: usize,
    pub next_token: u32,
    pub logits: Vec<f32>,
    pub state_bytes: usize,
    pub sha256: String,
    pub mean_nll: f32,
    pub tokens_processed: usize,
    pub elapsed_ms: f64,
    pub plasticity: bool,
}

/// Output of generating text/code from a persistent living session (`POST /v1/sessions/{id}/generate`).
#[derive(Debug, Clone)]
pub struct PlasticGenerateResult {
    pub session_id: String,
    pub prompt_tokens: usize,
    pub generated_tokens: Vec<u32>,
    pub text: String,
    pub prompt_nll: f32,
    pub prompt_ppl: f32,
    pub seq_len: usize,
    pub elapsed_ms: f64,
    pub ttft_ms: f64,
    pub decode_tok_s: f64,
    pub plasticity: bool,
    pub mutated_session: bool,
}

/// Lightweight read-only snapshot of a living session's memory footprint & plasticity state.
#[derive(Debug, Clone)]
pub struct SessionStatusSnapshot {
    pub session_id: String,
    pub exists: bool,
    pub seq_len: usize,
    pub episodic_entries: usize,
    pub stgp_bytes: usize,
    pub plasticity_enabled: bool,
}

#[derive(Debug, Clone)]
struct SavedPlasticSnapshot {
    blob: Vec<u8>,
}

/// Thread-safe living-session store holding active & saved `GENESIS-1` fast-weight brains.
#[derive(Debug, Default)]
pub struct PlasticSessionStore {
    inner: Mutex<PlasticSessionInner>,
}

#[derive(Debug, Default)]
struct PlasticSessionInner {
    live: BTreeMap<String, FamilyState>,
    saved: BTreeMap<String, SavedPlasticSnapshot>,
    plasticity_enabled: BTreeMap<String, bool>,
}

impl PlasticSessionStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inspect a living session without mutating or creating unused sessions.
    pub fn inspect_session(&self, session_id: &str) -> Result<SessionStatusSnapshot, RuntimeError> {
        validate_session_id(session_id)?;
        let guard = self.inner.lock().map_err(|_| {
            RuntimeError::InvalidArgument("plastic session store mutex poisoned".to_owned())
        })?;
        let plasticity_enabled = guard
            .plasticity_enabled
            .get(session_id)
            .copied()
            .unwrap_or(true);
        if let Some(st) = guard.live.get(session_id) {
            let ep_entries: usize = st.episodic_ngrams.values().map(Vec::len).sum();
            let total_floats: usize = st.ssm_state.iter().map(Vec::len).sum::<usize>()
                + st.conv_state.iter().map(Vec::len).sum::<usize>()
                + st.hidden.len()
                + st.logits.len();
            let est_bytes = 28
                + st.ssm_state.len() * 8
                + total_floats * 4
                + if ep_entries > 0 {
                    20 + ep_entries * 14
                } else {
                    0
                };
            Ok(SessionStatusSnapshot {
                session_id: session_id.to_owned(),
                exists: true,
                seq_len: st.seq_len,
                episodic_entries: ep_entries,
                stgp_bytes: est_bytes,
                plasticity_enabled,
            })
        } else {
            Ok(SessionStatusSnapshot {
                session_id: session_id.to_owned(),
                exists: false,
                seq_len: 0,
                episodic_entries: 0,
                stgp_bytes: 0,
                plasticity_enabled,
            })
        }
    }

    /// Query default plasticity enabled state for `session_id` (defaults to `true`).
    #[must_use]
    pub fn plasticity_enabled_for(&self, session_id: &str) -> bool {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.plasticity_enabled.get(session_id).copied())
            .unwrap_or(true)
    }

    /// Explicitly set or toggle live plasticity for `session_id`.
    pub fn set_or_toggle_plasticity(
        &self,
        session_id: &str,
        explicit: Option<bool>,
    ) -> Result<bool, RuntimeError> {
        validate_session_id(session_id)?;
        let mut guard = self.inner.lock().map_err(|_| {
            RuntimeError::InvalidArgument("plastic session store mutex poisoned".to_owned())
        })?;
        let cur = guard
            .plasticity_enabled
            .get(session_id)
            .copied()
            .unwrap_or(true);
        let next = explicit.unwrap_or(!cur);
        guard.plasticity_enabled.insert(session_id.to_owned(), next);
        Ok(next)
    }

    /// Run a closure with mutable access to the live [`FamilyState`] for `session_id`,
    /// initializing it via `init_fn` on first use.
    pub fn with_session_mut<F, R>(
        &self,
        session_id: &str,
        init_fn: F,
        body: impl FnOnce(&mut FamilyState) -> R,
    ) -> Result<R, RuntimeError>
    where
        F: FnOnce() -> FamilyState,
    {
        validate_session_id(session_id)?;
        let mut guard = self.inner.lock().map_err(|_| {
            RuntimeError::InvalidArgument("plastic session store mutex poisoned".to_owned())
        })?;
        let state = guard
            .live
            .entry(session_id.to_owned())
            .or_insert_with(init_fn);
        Ok(body(state))
    }

    /// Clone a live session's [`FamilyState`] (initializing on first use) without mutating it.
    pub fn clone_session_state<F>(
        &self,
        session_id: &str,
        init_fn: F,
    ) -> Result<FamilyState, RuntimeError>
    where
        F: FnOnce() -> FamilyState,
    {
        validate_session_id(session_id)?;
        let mut guard = self.inner.lock().map_err(|_| {
            RuntimeError::InvalidArgument("plastic session store mutex poisoned".to_owned())
        })?;
        let state = guard
            .live
            .entry(session_id.to_owned())
            .or_insert_with(init_fn);
        Ok(state.clone())
    }

    /// Reset a live session back to its freshly initialized meta-weights (`W1_0, W2_0`).
    pub fn reset_session(
        &self,
        session_id: &str,
        fresh_state: FamilyState,
    ) -> Result<PlasticStateSummary, RuntimeError> {
        validate_session_id(session_id)?;
        let blob = encode_plastic_state_bytes(&fresh_state);
        let sha256 = sha256_hex(&blob);
        let summary = PlasticStateSummary {
            session_id: session_id.to_owned(),
            state_bytes: blob.len(),
            seq_len: fresh_state.seq_len,
            n_layers: fresh_state.ssm_state.len(),
            sha256,
            status: "reset".to_owned(),
        };
        let mut guard = self.inner.lock().map_err(|_| {
            RuntimeError::InvalidArgument("plastic session store mutex poisoned".to_owned())
        })?;
        guard.live.insert(session_id.to_owned(), fresh_state);
        Ok(summary)
    }

    /// Persist the session's live nonlinear fast-weight state (in-memory + optional `.stgp` file)
    /// with exact IEEE-754 FP32 bit preservation and SHA-256 verification.
    pub fn save_session(
        &self,
        session_id: &str,
        init_if_missing: impl FnOnce() -> FamilyState,
        file_path: Option<&Path>,
    ) -> Result<PlasticStateSummary, RuntimeError> {
        validate_session_id(session_id)?;
        let mut guard = self.inner.lock().map_err(|_| {
            RuntimeError::InvalidArgument("plastic session store mutex poisoned".to_owned())
        })?;
        let state = guard
            .live
            .entry(session_id.to_owned())
            .or_insert_with(init_if_missing);
        let blob = encode_plastic_state_bytes(state);
        let sha256 = sha256_hex(&blob);
        let seq_len = state.seq_len;
        let n_layers = state.ssm_state.len();
        if let Some(path) = file_path {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|e| {
                    RuntimeError::InvalidArgument(format!(
                        "failed to create parent dir for plastic state `{}`: {e}",
                        path.display()
                    ))
                })?;
            }
            fs::write(path, &blob).map_err(|e| {
                RuntimeError::InvalidArgument(format!(
                    "failed to write plastic state `{}`: {e}",
                    path.display()
                ))
            })?;
        }
        let state_bytes = blob.len();
        guard
            .saved
            .insert(session_id.to_owned(), SavedPlasticSnapshot { blob });
        Ok(PlasticStateSummary {
            session_id: session_id.to_owned(),
            state_bytes,
            seq_len,
            n_layers,
            sha256,
            status: "saved".to_owned(),
        })
    }

    /// Restore a saved nonlinear fast-weight state (from optional `.stgp` file or in-memory store)
    /// into the live session with `0.00e0` bit-exact parity.
    pub fn load_session(
        &self,
        session_id: &str,
        template_fn: impl FnOnce() -> FamilyState,
        file_path: Option<&Path>,
    ) -> Result<PlasticStateSummary, RuntimeError> {
        validate_session_id(session_id)?;
        let mut guard = self.inner.lock().map_err(|_| {
            RuntimeError::InvalidArgument("plastic session store mutex poisoned".to_owned())
        })?;
        let blob = if let Some(path) = file_path {
            fs::read(path).map_err(|e| {
                RuntimeError::InvalidArgument(format!(
                    "failed to read plastic state `{}`: {e}",
                    path.display()
                ))
            })?
        } else if let Some(snap) = guard.saved.get(session_id) {
            snap.blob.clone()
        } else {
            return Err(RuntimeError::InvalidArgument(format!(
                "no saved plastic state found for session `{session_id}`"
            )));
        };

        let sha256 = sha256_hex(&blob);
        let mut restored = template_fn();
        decode_plastic_state_bytes(&blob, &mut restored)?;
        let summary = PlasticStateSummary {
            session_id: session_id.to_owned(),
            state_bytes: blob.len(),
            seq_len: restored.seq_len,
            n_layers: restored.ssm_state.len(),
            sha256: sha256.clone(),
            status: "loaded".to_owned(),
        };
        guard.live.insert(session_id.to_owned(), restored);
        guard
            .saved
            .insert(session_id.to_owned(), SavedPlasticSnapshot { blob });
        Ok(summary)
    }
}

fn validate_session_id(session_id: &str) -> Result<(), RuntimeError> {
    if session_id.is_empty()
        || session_id.len() > 128
        || !session_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
    {
        return Err(RuntimeError::InvalidArgument(format!(
            "invalid session_id `{session_id}` (must be 1..=128 ASCII [A-Za-z0-9._-])"
        )));
    }
    Ok(())
}

/// Encode `FamilyState` fast-weight, conv, and optional `GENESIS-3` 0-VRAM episodic buffers into
/// exact IEEE-754 little-endian binary bytes (`STGP0001` when episodic map is empty, `STGP0002` otherwise).
#[must_use]
pub fn encode_plastic_state_bytes(state: &FamilyState) -> Vec<u8> {
    let n_layers = state.ssm_state.len();
    let has_episodic = !state.episodic_ngrams.is_empty();
    let ep_entries: usize = state.episodic_ngrams.values().map(Vec::len).sum();
    let total_floats: usize = state.ssm_state.iter().map(Vec::len).sum::<usize>()
        + state.conv_state.iter().map(Vec::len).sum::<usize>()
        + state.hidden.len()
        + state.logits.len();
    let mut out = Vec::with_capacity(
        8 + 20
            + n_layers * 8
            + total_floats * 4
            + if has_episodic {
                20 + ep_entries * 14
            } else {
                0
            },
    );
    out.extend_from_slice(if has_episodic {
        PLASTIC_STATE_MAGIC_V2
    } else {
        PLASTIC_STATE_MAGIC
    });
    out.extend_from_slice(&(n_layers as u32).to_le_bytes());
    out.extend_from_slice(&(state.seq_len as u64).to_le_bytes());
    out.extend_from_slice(&(state.hidden.len() as u32).to_le_bytes());
    out.extend_from_slice(&(state.logits.len() as u32).to_le_bytes());
    for l in 0..n_layers {
        let ssm = &state.ssm_state[l];
        let conv = &state.conv_state[l];
        out.extend_from_slice(&(ssm.len() as u32).to_le_bytes());
        out.extend_from_slice(&(conv.len() as u32).to_le_bytes());
        for &v in ssm {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in conv {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    for &v in &state.hidden {
        out.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    for &v in &state.logits {
        out.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    if has_episodic {
        for &c in &state.episodic_ctx {
            out.extend_from_slice(&c.to_le_bytes());
        }
        out.extend_from_slice(&(ep_entries as u32).to_le_bytes());
        for (&key, vals) in &state.episodic_ngrams {
            let mut sorted = vals.clone();
            sorted.sort_unstable_by_key(|&(tok, _)| tok);
            for (tok, cnt) in sorted {
                out.extend_from_slice(&key.to_le_bytes());
                out.extend_from_slice(&tok.to_le_bytes());
                out.extend_from_slice(&cnt.to_le_bytes());
            }
        }
    }
    out
}

/// Decode exact IEEE-754 little-endian binary bytes (`STGP0001` or `STGP0002`) back into `state`
/// (`0.00e0` bitwise parity).
pub fn decode_plastic_state_bytes(
    blob: &[u8],
    state: &mut FamilyState,
) -> Result<(), RuntimeError> {
    if blob.len() < 28 {
        return Err(RuntimeError::InvalidArgument(
            "invalid plastic state binary header (expected STGP0001 or STGP0002)".to_owned(),
        ));
    }
    let is_v2_blob = if &blob[..8] == PLASTIC_STATE_MAGIC {
        false
    } else if &blob[..8] == PLASTIC_STATE_MAGIC_V2 {
        true
    } else {
        return Err(RuntimeError::InvalidArgument(
            "invalid plastic state binary header (expected STGP0001 or STGP0002)".to_owned(),
        ));
    };
    let mut pos = 8usize;
    let read_u16 = |buf: &[u8], p: &mut usize| -> Result<u16, RuntimeError> {
        let end = p.saturating_add(2);
        let slice = buf.get(*p..end).ok_or_else(|| {
            RuntimeError::InvalidArgument("truncated plastic state u16 field".to_owned())
        })?;
        *p = end;
        Ok(u16::from_le_bytes([slice[0], slice[1]]))
    };
    let read_u32 = |buf: &[u8], p: &mut usize| -> Result<u32, RuntimeError> {
        let end = p.saturating_add(4);
        let slice = buf.get(*p..end).ok_or_else(|| {
            RuntimeError::InvalidArgument("truncated plastic state u32 field".to_owned())
        })?;
        *p = end;
        Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    };
    let read_u64 = |buf: &[u8], p: &mut usize| -> Result<u64, RuntimeError> {
        let end = p.saturating_add(8);
        let slice = buf.get(*p..end).ok_or_else(|| {
            RuntimeError::InvalidArgument("truncated plastic state u64 field".to_owned())
        })?;
        *p = end;
        Ok(u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]))
    };
    let read_f32_vec = |buf: &[u8], p: &mut usize, len: usize| -> Result<Vec<f32>, RuntimeError> {
        let nbytes = len.saturating_mul(4);
        let end = p.saturating_add(nbytes);
        let slice = buf.get(*p..end).ok_or_else(|| {
            RuntimeError::InvalidArgument("truncated plastic state float buffer".to_owned())
        })?;
        *p = end;
        let mut v = Vec::with_capacity(len);
        for &chunk in slice.as_chunks::<4>().0 {
            v.push(f32::from_bits(u32::from_le_bytes(chunk)));
        }
        Ok(v)
    };

    let n_layers = read_u32(blob, &mut pos)? as usize;
    let seq_len = read_u64(blob, &mut pos)? as usize;
    let hidden_len = read_u32(blob, &mut pos)? as usize;
    let logits_len = read_u32(blob, &mut pos)? as usize;

    if n_layers != state.ssm_state.len() {
        return Err(RuntimeError::InvalidArgument(format!(
            "plastic state layer count mismatch: blob has {n_layers}, model has {}",
            state.ssm_state.len()
        )));
    }
    for l in 0..n_layers {
        let ssm_len = read_u32(blob, &mut pos)? as usize;
        let conv_len = read_u32(blob, &mut pos)? as usize;
        state.ssm_state[l] = read_f32_vec(blob, &mut pos, ssm_len)?;
        state.conv_state[l] = read_f32_vec(blob, &mut pos, conv_len)?;
    }
    state.hidden = read_f32_vec(blob, &mut pos, hidden_len)?;
    state.logits = read_f32_vec(blob, &mut pos, logits_len)?;
    state.seq_len = seq_len;
    state.episodic_ctx = [0; 4];
    state.episodic_ngrams.clear();
    if is_v2_blob {
        for c in &mut state.episodic_ctx {
            *c = read_u32(blob, &mut pos)?;
        }
        let n_ep = read_u32(blob, &mut pos)? as usize;
        for _ in 0..n_ep {
            let key = read_u64(blob, &mut pos)?;
            let tok = read_u32(blob, &mut pos)?;
            let cnt = read_u16(blob, &mut pos)?;
            state
                .episodic_ngrams
                .entry(key)
                .or_default()
                .push((tok, cnt));
        }
    }
    if pos != blob.len() {
        return Err(RuntimeError::InvalidArgument(format!(
            "trailing bytes in plastic state blob: parsed {pos} / {}",
            blob.len()
        )));
    }
    Ok(())
}

/// Pure-Rust SHA-256 hex digest (FIPS 180-4, zero external crates, zero `unsafe`).
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0_u32; 64];
    for block in padded.as_chunks::<64>().0 {
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let b = &block[i * 4..i * 4 + 4];
            *word = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
    }
    let mut hex = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(hex, "{word:08x}");
    }
    hex
}
