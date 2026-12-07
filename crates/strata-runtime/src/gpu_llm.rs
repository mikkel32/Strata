#![deny(unsafe_op_in_unsafe_fn)]

//! Reality Contact (`v1.0.1`) — Thread-Safe Zero-Spill GPU Dense LLM Executor (`GpuDenseLlmHandle`).
//!
//! Runs real open-weight dense GQA/MHA SwiGLU transformers (`Qwen2`, `Qwen2.5`, `Qwen3`, `Llama`,
//! `Mistral`) directly on NVIDIA CUDA GPUs with zero `cuMemAlloc` during decode, zero weight
//! duplication for tied embeddings, native `BF16` / `F16` / `F32` / `W4A16` / `W5A16` VRAM
//! weights, and built-in exact GPU KV prefix reuse.
//!
//! Owns a dedicated OS worker thread holding the `CudaSession` so callers (including
//! `#![forbid(unsafe_code)]` multi-threaded HTTP servers like `strata-serve`) get a strictly
//! `Send + Sync` safe handle with zero CUDA context-affinity hazards and zero VRAM leaks on drop.

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::Mutex;
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

use strata_codegen_ptx::emit_llm_decode_only_ptx;

use crate::model_loader::{ModelArchConfig, StpkEncoding, StpkFile, normalize_tensor_name};
use crate::{CuDevicePtr, CuFunction, CudaSession, DeviceBuffer, LoadedModule, RuntimeError};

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
    },
    W5 {
        q: DeviceBuffer,
        hi: DeviceBuffer,
        s: DeviceBuffer,
        rows: u32,
        cols: u32,
    },
}

struct GpuEmbed {
    buf: DeviceBuffer,
    /// `0 = F32`, `1 = F16`, `2 = BF16`.
    fmt: u32,
    rows: u32,
    cols: u32,
}

enum GpuLmHead {
    TiedToEmbed,
    Own(GpuWeight),
}

struct GpuLayer {
    input_norm: DeviceBuffer,
    post_attn_norm: DeviceBuffer,
    w_q: GpuWeight,
    w_k: GpuWeight,
    w_v: GpuWeight,
    w_o: GpuWeight,
    b_q: Option<DeviceBuffer>,
    b_k: Option<DeviceBuffer>,
    b_v: Option<DeviceBuffer>,
    b_o: Option<DeviceBuffer>,
    w_gate: GpuWeight,
    w_up: GpuWeight,
    w_down: GpuWeight,
}

struct GpuWorkerState {
    session: CudaSession,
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
    // Pre-allocated KV caches (`[max_seq_len, n_kv * head_dim]` FP32 per layer)
    kv_k: Vec<DeviceBuffer>,
    kv_v: Vec<DeviceBuffer>,
    // Pre-allocated activation scratch buffers (zero `cuMemAlloc` per token!)
    d_h: DeviceBuffer,
    d_norm: DeviceBuffer,
    d_q: DeviceBuffer,
    d_k: DeviceBuffer,
    d_v: DeviceBuffer,
    d_attn: DeviceBuffer,
    d_o: DeviceBuffer,
    d_gate: DeviceBuffer,
    d_up: DeviceBuffer,
    d_mlp: DeviceBuffer,
    d_logits: DeviceBuffer,
    d_argmax: DeviceBuffer,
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

    // If FWHT pre-rotation was applied, decode to exact BF16 once (applies inverse FWHT cleanly).
    if ent.fwht_rotated {
        let bits = stpk.decode_bf16_bits(&key)?;
        let buf = session.alloc_and_upload_u16(&bits)?;
        return Ok(GpuWeight::Bf16 {
            buf,
            rows: rows as u32,
            cols: cols as u32,
        });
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
            let w4 = stpk.decode_w4_matrix(&key)?;
            let q = session.alloc_and_upload_u32(&w4.q_words)?;
            let s = session.alloc_and_upload_u16(&w4.scales_f16)?;
            Ok(GpuWeight::W4 {
                q,
                s,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
        StpkEncoding::W5Group128 => {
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
            })
        }
        StpkEncoding::BasisMoE => {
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
            Ok(GpuEmbed {
                buf,
                fmt: 2,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
        StpkEncoding::RawF16 => {
            let bits = stpk.decode_f16_bits(&key)?;
            let buf = session.alloc_and_upload_u16(&bits)?;
            Ok(GpuEmbed {
                buf,
                fmt: 1,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
        StpkEncoding::RawF32 => {
            let vals = stpk.decode_tensor_f32(&key)?;
            let buf = session.alloc_and_upload_f32(&vals)?;
            Ok(GpuEmbed {
                buf,
                fmt: 0,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
        _ => {
            let bits = stpk.decode_bf16_bits(&key)?;
            let buf = session.alloc_and_upload_u16(&bits)?;
            Ok(GpuEmbed {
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
        let target = session.device.best_ptx_target().ok_or_else(|| {
            RuntimeError::InvalidArgument("GPU compute capability below sm_75".to_owned())
        })?;
        let ptx = emit_llm_decode_only_ptx(target).map_err(|e| {
            RuntimeError::InvalidArgument(format!("LLM decode PTX emit failed: {e}"))
        })?;
        let module = session.load_ptx(&ptx)?;

        let names = [
            "strata_rt_llm_embed_row",
            "strata_rt_llm_rmsnorm_f32",
            "strata_rt_llm_matvec_bf16",
            "strata_rt_llm_matvec_f16",
            "strata_rt_llm_matvec_f32",
            "strata_rt_llm_matvec_w4",
            "strata_rt_llm_matvec_w5",
            "strata_rt_llm_rope_kv_append_f32",
            "strata_rt_llm_gqa_decode_f32",
            "strata_rt_llm_swiglu_f32",
            "strata_rt_llm_resid_add_f32",
            "strata_rt_llm_argmax_f32",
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
            let w_q = upload_weight(
                &session,
                stpk,
                &format!("model.layers.{l}.self_attn.q_proj.weight"),
                n_q * head_dim,
                d,
            )?;
            let w_k = upload_weight(
                &session,
                stpk,
                &format!("model.layers.{l}.self_attn.k_proj.weight"),
                n_kv * head_dim,
                d,
            )?;
            let w_v = upload_weight(
                &session,
                stpk,
                &format!("model.layers.{l}.self_attn.v_proj.weight"),
                n_kv * head_dim,
                d,
            )?;
            let w_o = upload_weight(
                &session,
                stpk,
                &format!("model.layers.{l}.self_attn.o_proj.weight"),
                d,
                n_q * head_dim,
            )?;
            let b_q = upload_optional_vec(
                &session,
                stpk,
                &format!("model.layers.{l}.self_attn.q_proj.bias"),
                n_q * head_dim,
            )?;
            let b_k = upload_optional_vec(
                &session,
                stpk,
                &format!("model.layers.{l}.self_attn.k_proj.bias"),
                n_kv * head_dim,
            )?;
            let b_v = upload_optional_vec(
                &session,
                stpk,
                &format!("model.layers.{l}.self_attn.v_proj.bias"),
                n_kv * head_dim,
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
                w_q,
                w_k,
                w_v,
                w_o,
                b_q,
                b_k,
                b_v,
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
        let d_q = session.alloc_bytes(n_q * head_dim * 4)?;
        let d_k = session.alloc_bytes(n_kv * head_dim * 4)?;
        let d_v = session.alloc_bytes(n_kv * head_dim * 4)?;
        let d_attn = session.alloc_bytes(n_q * head_dim * 4)?;
        let d_o = session.alloc_bytes(d * 4)?;
        let d_gate = session.alloc_bytes(inter * 4)?;
        let d_up = session.alloc_bytes(inter * 4)?;
        let d_mlp = session.alloc_bytes(inter * 4)?;
        let d_logits = session.alloc_bytes(v * 4)?;
        let d_argmax = session.alloc_bytes(4)?;

        Ok(Self {
            session,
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
            d_q,
            d_k,
            d_v,
            d_attn,
            d_o,
            d_gate,
            d_up,
            d_mlp,
            d_logits,
            d_argmax,
            cached_kv_tokens: Vec::new(),
        })
    }

    fn launch(
        &self,
        name: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
    ) -> Result<(), RuntimeError> {
        let &func = self.funcs.get(name).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("missing GPU LLM kernel `{name}`"))
        })?;
        // SAFETY: `func` belongs to `self.module` on `self.session` and `params` match kernel ABI.
        unsafe {
            self.session
                .launch_function_on_stream(func, grid, block, 0, ptr::null_mut(), params)
        }
    }

    fn launch_matvec(
        &self,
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
                self.launch(
                    "strata_rt_llm_matvec_bf16",
                    (r.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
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
                self.launch(
                    "strata_rt_llm_matvec_f16",
                    (r.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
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
                self.launch(
                    "strata_rt_llm_matvec_f32",
                    (r.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
            GpuWeight::W4 { q, s, rows, cols } => {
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
                self.launch(
                    "strata_rt_llm_matvec_w4",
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
                self.launch(
                    "strata_rt_llm_matvec_w5",
                    (r.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
        }
    }

    fn forward_token_gpu(
        &self,
        tok: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<(), RuntimeError> {
        let d = self.cfg.hidden_size as u32;
        let eps = self.cfg.rms_norm_eps.max(1e-12);
        let mut add_one = 0.0_f32;
        let mut tok_clamped = tok % self.embed.rows;
        let mut emb_ptr = self.embed.buf.as_device_ptr();
        let mut h_ptr = self.d_h.as_device_ptr();
        let mut d_u = d;
        let mut fmt = self.embed.fmt;
        let mut emb_scale = 1.0_f32;
        let mut emb_args: [*mut c_void; 6] = [
            (&mut emb_ptr as *mut CuDevicePtr).cast(),
            (&mut h_ptr as *mut CuDevicePtr).cast(),
            (&mut tok_clamped as *mut u32).cast(),
            (&mut d_u as *mut u32).cast(),
            (&mut fmt as *mut u32).cast(),
            (&mut emb_scale as *mut f32).cast(),
        ];
        self.launch(
            "strata_rt_llm_embed_row",
            (d.div_ceil(256), 1, 1),
            (256, 1, 1),
            &mut emb_args,
        )?;

        let mut eps_v = eps;
        let mut norm_ptr = self.d_norm.as_device_ptr();
        let mut q_ptr = self.d_q.as_device_ptr();
        let mut k_ptr = self.d_k.as_device_ptr();
        let mut v_ptr = self.d_v.as_device_ptr();
        let mut attn_ptr = self.d_attn.as_device_ptr();
        let mut o_ptr = self.d_o.as_device_ptr();
        let mut gate_ptr = self.d_gate.as_device_ptr();
        let mut up_ptr = self.d_up.as_device_ptr();
        let mut mlp_ptr = self.d_mlp.as_device_ptr();
        let mut inv_f_ptr = self.inv_freqs.as_device_ptr();
        let mut pos_u = (pos % self.max_seq_len) as u32;
        let mut seq_len_u = (pos + 1).min(self.max_seq_len) as u32;
        let mut n_q = self.n_q;
        let mut n_kv = self.n_kv;
        let mut hd = self.head_dim;
        let mut attn_scale = 1.0_f32 / (self.head_dim as f32).sqrt();
        let mut start_t = 0u32;
        let mut inter_u = self.inter;

        for (l, layer) in self.layers.iter().enumerate() {
            // 1. Pre-attention RMSNorm
            let mut in_w = layer.input_norm.as_device_ptr();
            let mut rms_args: [*mut c_void; 6] = [
                (&mut h_ptr as *mut CuDevicePtr).cast(),
                (&mut in_w as *mut CuDevicePtr).cast(),
                (&mut norm_ptr as *mut CuDevicePtr).cast(),
                (&mut d_u as *mut u32).cast(),
                (&mut eps_v as *mut f32).cast(),
                (&mut add_one as *mut f32).cast(),
            ];
            self.launch(
                "strata_rt_llm_rmsnorm_f32",
                (1, 1, 1),
                (256, 1, 1),
                &mut rms_args,
            )?;

            // 2. Q, K, V projections (+ optional Qwen2 biases)
            self.launch_matvec(norm_ptr, &layer.w_q, layer.b_q.as_ref(), q_ptr)?;
            self.launch_matvec(norm_ptr, &layer.w_k, layer.b_k.as_ref(), k_ptr)?;
            self.launch_matvec(norm_ptr, &layer.w_v, layer.b_v.as_ref(), v_ptr)?;

            // 3. Half-split RoPE + KV cache append
            let mut kv_k_ptr = self.kv_k[l].as_device_ptr();
            let mut kv_v_ptr = self.kv_v[l].as_device_ptr();
            let mut rope_args: [*mut c_void; 10] = [
                (&mut q_ptr as *mut CuDevicePtr).cast(),
                (&mut k_ptr as *mut CuDevicePtr).cast(),
                (&mut v_ptr as *mut CuDevicePtr).cast(),
                (&mut inv_f_ptr as *mut CuDevicePtr).cast(),
                (&mut kv_k_ptr as *mut CuDevicePtr).cast(),
                (&mut kv_v_ptr as *mut CuDevicePtr).cast(),
                (&mut pos_u as *mut u32).cast(),
                (&mut n_q as *mut u32).cast(),
                (&mut n_kv as *mut u32).cast(),
                (&mut hd as *mut u32).cast(),
            ];
            self.launch(
                "strata_rt_llm_rope_kv_append_f32",
                (n_q + n_kv, 1, 1),
                (128, 1, 1),
                &mut rope_args,
            )?;

            // 4. Causal GQA online-softmax decode
            let mut gqa_args: [*mut c_void; 10] = [
                (&mut q_ptr as *mut CuDevicePtr).cast(),
                (&mut kv_k_ptr as *mut CuDevicePtr).cast(),
                (&mut kv_v_ptr as *mut CuDevicePtr).cast(),
                (&mut attn_ptr as *mut CuDevicePtr).cast(),
                (&mut seq_len_u as *mut u32).cast(),
                (&mut n_q as *mut u32).cast(),
                (&mut n_kv as *mut u32).cast(),
                (&mut hd as *mut u32).cast(),
                (&mut attn_scale as *mut f32).cast(),
                (&mut start_t as *mut u32).cast(),
            ];
            self.launch(
                "strata_rt_llm_gqa_decode_f32",
                (n_q, 1, 1),
                (128, 1, 1),
                &mut gqa_args,
            )?;

            // 5. Output projection + residual add
            self.launch_matvec(attn_ptr, &layer.w_o, layer.b_o.as_ref(), o_ptr)?;
            let mut radd_args: [*mut c_void; 3] = [
                (&mut h_ptr as *mut CuDevicePtr).cast(),
                (&mut o_ptr as *mut CuDevicePtr).cast(),
                (&mut d_u as *mut u32).cast(),
            ];
            self.launch(
                "strata_rt_llm_resid_add_f32",
                (d.div_ceil(256), 1, 1),
                (256, 1, 1),
                &mut radd_args,
            )?;

            // 6. Post-attention RMSNorm + SwiGLU MLP + residual add
            let mut post_w = layer.post_attn_norm.as_device_ptr();
            let mut rms2_args: [*mut c_void; 6] = [
                (&mut h_ptr as *mut CuDevicePtr).cast(),
                (&mut post_w as *mut CuDevicePtr).cast(),
                (&mut norm_ptr as *mut CuDevicePtr).cast(),
                (&mut d_u as *mut u32).cast(),
                (&mut eps_v as *mut f32).cast(),
                (&mut add_one as *mut f32).cast(),
            ];
            self.launch(
                "strata_rt_llm_rmsnorm_f32",
                (1, 1, 1),
                (256, 1, 1),
                &mut rms2_args,
            )?;

            self.launch_matvec(norm_ptr, &layer.w_gate, None, gate_ptr)?;
            self.launch_matvec(norm_ptr, &layer.w_up, None, up_ptr)?;
            let mut swi_args: [*mut c_void; 4] = [
                (&mut gate_ptr as *mut CuDevicePtr).cast(),
                (&mut up_ptr as *mut CuDevicePtr).cast(),
                (&mut mlp_ptr as *mut CuDevicePtr).cast(),
                (&mut inter_u as *mut u32).cast(),
            ];
            self.launch(
                "strata_rt_llm_swiglu_f32",
                (inter_u.div_ceil(256), 1, 1),
                (256, 1, 1),
                &mut swi_args,
            )?;
            self.launch_matvec(mlp_ptr, &layer.w_down, None, o_ptr)?;
            self.launch(
                "strata_rt_llm_resid_add_f32",
                (d.div_ceil(256), 1, 1),
                (256, 1, 1),
                &mut radd_args,
            )?;
        }

        if compute_logits {
            // Final RMSNorm + LM head
            let mut nf_w = self.norm_f.as_device_ptr();
            let mut rmsf_args: [*mut c_void; 6] = [
                (&mut h_ptr as *mut CuDevicePtr).cast(),
                (&mut nf_w as *mut CuDevicePtr).cast(),
                (&mut norm_ptr as *mut CuDevicePtr).cast(),
                (&mut d_u as *mut u32).cast(),
                (&mut eps_v as *mut f32).cast(),
                (&mut add_one as *mut f32).cast(),
            ];
            self.launch(
                "strata_rt_llm_rmsnorm_f32",
                (1, 1, 1),
                (256, 1, 1),
                &mut rmsf_args,
            )?;

            let logits_ptr = self.d_logits.as_device_ptr();
            match &self.lm_head {
                GpuLmHead::Own(w) => self.launch_matvec(norm_ptr, w, None, logits_ptr)?,
                GpuLmHead::TiedToEmbed => {
                    let mut x = norm_ptr;
                    let mut wp = self.embed.buf.as_device_ptr();
                    let mut b: CuDevicePtr = 0;
                    let mut y = logits_ptr;
                    let mut r = self.embed.rows;
                    let mut c = self.embed.cols;
                    let mut args: [*mut c_void; 6] = [
                        (&mut x as *mut CuDevicePtr).cast(),
                        (&mut wp as *mut CuDevicePtr).cast(),
                        (&mut b as *mut CuDevicePtr).cast(),
                        (&mut y as *mut CuDevicePtr).cast(),
                        (&mut r as *mut u32).cast(),
                        (&mut c as *mut u32).cast(),
                    ];
                    let kname = match self.embed.fmt {
                        0 => "strata_rt_llm_matvec_f32",
                        1 => "strata_rt_llm_matvec_f16",
                        _ => "strata_rt_llm_matvec_bf16",
                    };
                    self.launch(kname, (r.div_ceil(4), 1, 1), (128, 1, 1), &mut args)?;
                }
            }
        }
        Ok(())
    }

    fn argmax_gpu(&self) -> Result<u32, RuntimeError> {
        let mut lp = self.d_logits.as_device_ptr();
        let mut op = self.d_argmax.as_device_ptr();
        let mut v = self.cfg.vocab_size as u32;
        let mut args: [*mut c_void; 3] = [
            (&mut lp as *mut CuDevicePtr).cast(),
            (&mut op as *mut CuDevicePtr).cast(),
            (&mut v as *mut u32).cast(),
        ];
        self.launch(
            "strata_rt_llm_argmax_f32",
            (1, 1, 1),
            (256, 1, 1),
            &mut args,
        )?;
        let out = self.d_argmax.copy_to_host_u32(1)?;
        Ok(out.first().copied().unwrap_or(0))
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
        for (pos, &tok) in prompt_ids.iter().enumerate() {
            let is_last = pos + 1 == prompt_ids.len();
            self.forward_token_gpu(tok, pos, is_last)?;
        }
        let step0_logits = self.d_logits.copy_to_host_f32(self.cfg.vocab_size)?;
        let mut greedy = Vec::with_capacity(gen_n);
        for s in 0..gen_n {
            let next = self.argmax_gpu()?;
            greedy.push(next);
            if s + 1 < gen_n && prompt_ids.len() + s < self.max_seq_len {
                self.forward_token_gpu(next, prompt_ids.len() + s, true)?;
            }
        }
        Ok((step0_logits, greedy))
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
        for (pos, &tok) in prompt_ids
            .iter()
            .enumerate()
            .take(usable_prompt)
            .skip(matched)
        {
            let is_last = pos + 1 == usable_prompt;
            self.forward_token_gpu(tok, pos, is_last)?;
            self.cached_kv_tokens.push(tok);
        }
        self.session.synchronize()?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let t_dec = Instant::now();
        let mut out_tokens = Vec::with_capacity(params.max_tokens);
        let mut hit_eos = false;
        let mut rng_state = params.seed ^ 0x9e37_79b9_7f4a_7c15;

        for step in 0..params.max_tokens {
            let next_tok = if params.temperature <= 1e-5 {
                self.argmax_gpu()?
            } else {
                let logits = self.d_logits.copy_to_host_f32(self.cfg.vocab_size)?;
                sample_host_top_p(&logits, params.temperature, params.top_p, &mut rng_state)
            };
            if params.eos_ids.contains(&next_tok) {
                hit_eos = true;
                break;
            }
            out_tokens.push(next_tok);
            let _ = tok_tx.send(next_tok);

            let next_pos = usable_prompt + step;
            if step + 1 < params.max_tokens && next_pos < self.max_seq_len {
                self.forward_token_gpu(next_tok, next_pos, true)?;
                self.cached_kv_tokens.push(next_tok);
            }
        }
        self.session.synchronize()?;
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

        Ok(GpuGenResult {
            tokens: out_tokens,
            hit_eos,
            prefill_ms,
            decode_ms,
            cached_prefix_tokens: matched,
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
    // Keep top-64 candidates for fast exact nucleus sampling on 152K+ vocabularies.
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
}

/// Safe, `Send + Sync` handle to a live GPU Dense LLM worker thread.
#[derive(Debug)]
pub struct GpuDenseLlmHandle {
    tx: Mutex<mpsc::Sender<GpuCmd>>,
    device_name: String,
    vram_bytes: u64,
    max_seq_len: usize,
}

impl GpuDenseLlmHandle {
    /// Attempt to load `stpk` onto CUDA GPU 0 if it is a supported real dense GQA/MHA SwiGLU
    /// model (`hidden_size >= 128`, `num_experts == 0`, `head_dim <= 256`) and CUDA is available.
    ///
    /// Returns `Ok(None)` gracefully when the model is synthetic/small, non-dense, or no GPU is present.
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
        // Require real layer-0 weights to exist in `.stpk`.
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
        let (init_tx, init_rx) = mpsc::channel::<Result<(String, u64), RuntimeError>>();
        let stpk_owned = stpk.clone();
        let max_seq = max_seq_len.clamp(256, 8192);

        thread::Builder::new()
            .name("strata-gpu-llm".to_owned())
            .spawn(move || {
                let mut worker = match GpuWorkerState::init(&stpk_owned, max_seq) {
                    Ok(w) => {
                        let _ = init_tx.send(Ok((
                            w.session.device.name.clone(),
                            w.session.current_vram_bytes(),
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
                    }
                }
            })
            .map_err(|e| {
                RuntimeError::InvalidArgument(format!("failed spawning GPU LLM thread: {e}"))
            })?;

        match init_rx.recv() {
            Ok(Ok((device_name, vram_bytes))) => Ok(Some(Self {
                tx: Mutex::new(cmd_tx),
                device_name,
                vram_bytes,
                max_seq_len: max_seq,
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

    /// Run exact prompt prefill + greedy decode on GPU, returning step-0 FP32 logits & greedy IDs.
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
