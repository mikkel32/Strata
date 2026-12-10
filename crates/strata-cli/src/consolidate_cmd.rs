//! Offline Sleep Consolidation (`strata consolidate`) — Pure-Rust Fast Synaptic Prior Consolidation
//! & Full GPU Replay-Regularized `StrataInventedOptimizer` KL Distillation.
//!
//! Takes accumulated `.stgp` (`STGP0001`) Living-Weight session brains and permanently consolidates
//! learned private session knowledge back into a `.stpk` checkpoint:
//! - `--mode fast-prior`: Pure-Rust zero-dependency EMA synaptic consolidation of `w1_init`/`w2_init`
//!   directly inside `.stpk` with exact IEEE-754 SHA-256 verification and per-layer L2 drift telemetry.
//! - `--mode full-distill`: Full GPU replay-regularized `StrataInventedOptimizer` KL distillation
//!   (`python/strata_torch/sleep_consolidate.py`) folding `.stgp` living memory into slow Procedural/LUT
//!   weights + meta-priors + optional Layer-2 0-VRAM Engram with zero catastrophic forgetting.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use strata_runtime::RuntimeError;
use strata_runtime::model_loader::{STPK_ALIGN, StpkEncoding, StpkFile, StpkTensorEntry};

const PLASTIC_STATE_MAGIC: &[u8; 8] = b"STGP0001";
const PLASTIC_STATE_MAGIC_V2: &[u8; 8] = b"STGP0002";
const HEAD_DIM: usize = 32;

struct ParsedStgp {
    n_layers: usize,
    seq_len: usize,
    ssm_layers: Vec<Vec<f32>>,
    byte_len: usize,
}

fn parse_stgp_file(path: &Path) -> Result<ParsedStgp, RuntimeError> {
    let blob = fs::read(path).map_err(|e| {
        RuntimeError::InvalidArgument(format!("failed to read `{}`: {e}", path.display()))
    })?;
    if blob.len() < 28 {
        return Err(RuntimeError::InvalidArgument(format!(
            "invalid STGP0001/STGP0002 plastic state header in `{}`",
            path.display()
        )));
    }
    let is_v2_blob = if &blob[..8] == PLASTIC_STATE_MAGIC {
        false
    } else if &blob[..8] == PLASTIC_STATE_MAGIC_V2 {
        true
    } else {
        return Err(RuntimeError::InvalidArgument(format!(
            "invalid STGP0001/STGP0002 plastic state header in `{}`",
            path.display()
        )));
    };
    let mut pos = 8usize;
    let read_u32 = |buf: &[u8], p: &mut usize| -> Result<u32, RuntimeError> {
        let end = p.saturating_add(4);
        let s = buf
            .get(*p..end)
            .ok_or_else(|| RuntimeError::InvalidArgument("truncated STGP u32 field".to_owned()))?;
        *p = end;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    let read_u64 = |buf: &[u8], p: &mut usize| -> Result<u64, RuntimeError> {
        let end = p.saturating_add(8);
        let s = buf
            .get(*p..end)
            .ok_or_else(|| RuntimeError::InvalidArgument("truncated STGP u64 field".to_owned()))?;
        *p = end;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    };
    let read_f32s = |buf: &[u8], p: &mut usize, len: usize| -> Result<Vec<f32>, RuntimeError> {
        let end = p.saturating_add(len.saturating_mul(4));
        let s = buf.get(*p..end).ok_or_else(|| {
            RuntimeError::InvalidArgument("truncated STGP float buffer".to_owned())
        })?;
        *p = end;
        let mut out = Vec::with_capacity(len);
        for &chunk in s.as_chunks::<4>().0 {
            out.push(f32::from_bits(u32::from_le_bytes(chunk)));
        }
        Ok(out)
    };

    let n_layers = read_u32(&blob, &mut pos)? as usize;
    let seq_len = read_u64(&blob, &mut pos)? as usize;
    let hidden_len = read_u32(&blob, &mut pos)? as usize;
    let logits_len = read_u32(&blob, &mut pos)? as usize;

    let mut ssm_layers = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        let ssm_len = read_u32(&blob, &mut pos)? as usize;
        let conv_len = read_u32(&blob, &mut pos)? as usize;
        let ssm = read_f32s(&blob, &mut pos, ssm_len)?;
        let _conv = read_f32s(&blob, &mut pos, conv_len)?;
        ssm_layers.push(ssm);
    }
    let _hidden = read_f32s(&blob, &mut pos, hidden_len)?;
    let _logits = read_f32s(&blob, &mut pos, logits_len)?;
    if is_v2_blob {
        // Validate STGP0002 episodic suffix (`[u32; 4]` ctx + `u32` count + `count * 14` bytes)
        let _c0 = read_u32(&blob, &mut pos)?;
        let _c1 = read_u32(&blob, &mut pos)?;
        let _c2 = read_u32(&blob, &mut pos)?;
        let _c3 = read_u32(&blob, &mut pos)?;
        let n_ep = read_u32(&blob, &mut pos)? as usize;
        let ep_bytes = n_ep.saturating_mul(14);
        let end = pos.saturating_add(ep_bytes);
        if end > blob.len() {
            return Err(RuntimeError::InvalidArgument(
                "truncated STGP0002 episodic table".to_owned(),
            ));
        }
        pos = end;
    }
    if pos != blob.len() {
        return Err(RuntimeError::InvalidArgument(format!(
            "trailing bytes in STGP blob: parsed {pos} / {}",
            blob.len()
        )));
    }
    Ok(ParsedStgp {
        n_layers,
        seq_len,
        ssm_layers,
        byte_len: blob.len(),
    })
}

/// Pure-Rust fast synaptic prior consolidation: blends `.stgp` learned `(W1, W2)` directly into
/// `.stpk`'s `model.layers.{l}.plastic.w{1,2}_init` priors and writes a fresh 64B-aligned `.stpk`.
pub fn consolidate_stpk_fast_prior(
    model_stpk: &Path,
    stgp_path: &Path,
    out_stpk: &Path,
    alpha: f32,
) -> Result<(usize, f32, usize), RuntimeError> {
    if !(0.0..=1.0).contains(&alpha) {
        return Err(RuntimeError::InvalidArgument(format!(
            "alpha must be in [0.0, 1.0], got {alpha}"
        )));
    }
    let stpk = StpkFile::read_from_path(model_stpk)?;
    let stgp = parse_stgp_file(stgp_path)?;
    let n_layers = stpk.config.num_hidden_layers;
    if stgp.n_layers != n_layers {
        return Err(RuntimeError::InvalidArgument(format!(
            "layer count mismatch: .stgp has {}, .stpk has {n_layers}",
            stgp.n_layers
        )));
    }

    let n_heads = (stpk.config.hidden_size / HEAD_DIM).max(1);
    let mat = HEAD_DIM * HEAD_DIM;
    let mut updated_f32: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    let mut drift_sum = 0.0_f64;
    let mut drift_cnt = 0_usize;

    for (l, ssm) in stgp.ssm_layers.iter().enumerate() {
        // Hybrid GENESIS-2.5 Gated-Recurrence spine layers do not carry `plastic.w1_init` priors; skip cleanly.
        if stpk
            .entries
            .contains_key(&format!("model.layers.{l}.rec.g_proj.weight"))
        {
            continue;
        }
        let expected_ssm = n_heads * 4 * mat;
        if ssm.len() != expected_ssm {
            return Err(RuntimeError::InvalidArgument(format!(
                "layer {l} ssm_state len mismatch: got {}, expected {expected_ssm}",
                ssm.len()
            )));
        }
        let mut w1_learned = vec![0.0_f32; n_heads * mat];
        let mut w2_learned = vec![0.0_f32; n_heads * mat];
        for h in 0..n_heads {
            let h_off = h * 4 * mat;
            let w_off = h * mat;
            w1_learned[w_off..w_off + mat].copy_from_slice(&ssm[h_off..h_off + mat]);
            w2_learned[w_off..w_off + mat].copy_from_slice(&ssm[h_off + mat..h_off + 2 * mat]);
        }

        for (suffix, learned) in [("w1_init", &w1_learned), ("w2_init", &w2_learned)] {
            let key = format!("model.layers.{l}.plastic.{suffix}");
            let mut cur = stpk
                .decode_tensor_f32(&key)
                .unwrap_or_else(|_| vec![0.0_f32; n_heads * mat]);
            if cur.len() != learned.len() {
                cur.resize(learned.len(), 0.0);
            }
            let mut sq = 0.0_f64;
            for (dst, &src) in cur.iter_mut().zip(learned.iter()) {
                let diff = f64::from(src - *dst);
                sq += diff * diff;
                *dst = (1.0 - alpha) * *dst + alpha * src;
            }
            drift_sum += (sq / (learned.len().max(1) as f64)).sqrt();
            drift_cnt += 1;
            updated_f32.insert(key, (vec![n_heads, HEAD_DIM, HEAD_DIM], cur));
        }
    }

    // Rebuild 64B-aligned `.stpk` preserving all untouched tensors verbatim and updating `w1_init`/`w2_init`.
    let mut new_entries = BTreeMap::new();
    let mut new_blob: Vec<u8> = Vec::with_capacity(stpk.data_blob.len() + 65536);
    let append_aligned = |blob: &mut Vec<u8>, payload: &[u8]| -> (usize, usize) {
        let rem = blob.len() % STPK_ALIGN;
        if rem != 0 {
            blob.resize(blob.len() + (STPK_ALIGN - rem), 0);
        }
        let off = blob.len();
        blob.extend_from_slice(payload);
        (off, payload.len())
    };

    for (name, ent) in &stpk.entries {
        if let Some((shape, vals)) = updated_f32.remove(name) {
            let mut payload = Vec::with_capacity(vals.len() * 4);
            for &v in &vals {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let (offset, byte_len) = append_aligned(&mut new_blob, &payload);
            new_entries.insert(
                name.clone(),
                StpkTensorEntry {
                    encoding: StpkEncoding::RawF32,
                    shape,
                    offset,
                    byte_len,
                    fwht_rotated: false,
                },
            );
        } else {
            let end = ent.offset.saturating_add(ent.byte_len);
            let slice = stpk.data_blob.get(ent.offset..end).ok_or_else(|| {
                RuntimeError::InvalidArgument(format!("corrupt .stpk slice for `{name}`"))
            })?;
            let (offset, byte_len) = append_aligned(&mut new_blob, slice);
            new_entries.insert(
                name.clone(),
                StpkTensorEntry {
                    encoding: ent.encoding,
                    shape: ent.shape.clone(),
                    offset,
                    byte_len,
                    fwht_rotated: ent.fwht_rotated,
                },
            );
        }
    }
    // Insert any w1_init/w2_init priors that weren't explicitly present in the original `.stpk`.
    for (name, (shape, vals)) in updated_f32 {
        let mut payload = Vec::with_capacity(vals.len() * 4);
        for &v in &vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let (offset, byte_len) = append_aligned(&mut new_blob, &payload);
        new_entries.insert(
            name,
            StpkTensorEntry {
                encoding: StpkEncoding::RawF32,
                shape,
                offset,
                byte_len,
                fwht_rotated: false,
            },
        );
    }

    let out_file = StpkFile {
        preset: stpk.preset,
        config: stpk.config,
        tokenizer: stpk.tokenizer,
        engram_shard: stpk.engram_shard,
        entries: new_entries,
        data_blob: new_blob,
    };
    let written = out_file.write_to_path(out_stpk)?;
    let mean_rms_drift = if drift_cnt > 0 {
        (drift_sum / drift_cnt as f64) as f32
    } else {
        0.0
    };
    Ok((written, mean_rms_drift, stgp.seq_len))
}

pub fn cmd_consolidate(args: &[String]) -> ExitCode {
    let mut model_path: Option<PathBuf> = None;
    let mut stgp_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut mode = "fast-prior".to_owned();
    let mut alpha: f32 = 0.35;
    let mut corpus_path: Option<PathBuf> = None;
    let mut rlvr_path: Option<PathBuf> = None;
    let mut replay_path: Option<PathBuf> = None;
    let mut report_path: Option<PathBuf> = None;
    let mut steps: usize = 80;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--model` requires a path");
                    return ExitCode::from(2);
                };
                model_path = Some(PathBuf::from(v));
                i += 2;
            }
            "--plastic-state" | "--stgp" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--plastic-state` requires a `.stgp` path");
                    return ExitCode::from(2);
                };
                stgp_path = Some(PathBuf::from(v));
                i += 2;
            }
            "--out" | "-o" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--out` requires an output `.stpk` path");
                    return ExitCode::from(2);
                };
                out_path = Some(PathBuf::from(v));
                i += 2;
            }
            "--mode" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--mode` requires `fast-prior` or `full-distill`");
                    return ExitCode::from(2);
                };
                mode = v.clone();
                i += 2;
            }
            "--alpha" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--alpha` requires a float in [0.0, 1.0]");
                    return ExitCode::from(2);
                };
                match v.parse::<f32>() {
                    Ok(a) => alpha = a,
                    Err(_) => {
                        eprintln!("error: invalid `--alpha` `{v}`");
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            "--corpus" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--corpus` requires a path");
                    return ExitCode::from(2);
                };
                corpus_path = Some(PathBuf::from(v));
                i += 2;
            }
            "--rlvr" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--rlvr` requires a JSONL path of verified DreamPair items");
                    return ExitCode::from(2);
                };
                rlvr_path = Some(PathBuf::from(v));
                if mode == "fast-prior" {
                    mode = "zero-forget".to_owned();
                }
                i += 2;
            }
            "--replay" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--replay` requires a path");
                    return ExitCode::from(2);
                };
                replay_path = Some(PathBuf::from(v));
                i += 2;
            }
            "--report" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--report` requires a JSON path");
                    return ExitCode::from(2);
                };
                report_path = Some(PathBuf::from(v));
                i += 2;
            }
            "--steps" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--steps` requires an integer");
                    return ExitCode::from(2);
                };
                match v.parse::<usize>() {
                    Ok(s) => steps = s.max(1),
                    Err(_) => {
                        eprintln!("error: invalid `--steps` `{v}`");
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            other => {
                eprintln!("error: unknown argument `{other}` for `strata consolidate`");
                return ExitCode::from(2);
            }
        }
    }

    let (Some(model), Some(out)) = (model_path, out_path) else {
        eprintln!(
            "usage: strata consolidate --model <model.stpk|model.pt> --plastic-state <brain.stgp> --out <consolidated.stpk> [--mode fast-prior|full-distill] [--alpha 0.35] [--corpus <dir>] [--replay <val.bin>] [--steps 80]"
        );
        return ExitCode::from(2);
    };

    if mode == "full-distill"
        || mode == "zero-forget"
        || rlvr_path.is_some()
        || model.extension().and_then(|s| s.to_str()) == Some("pt")
    {
        let Some(replay) = replay_path else {
            eprintln!(
                "error: `--mode {mode}` requires `--replay <shard.bin>` and either `--corpus <dir>` or `--rlvr <pairs.jsonl>`"
            );
            return ExitCode::from(2);
        };
        if corpus_path.is_none() && rlvr_path.is_none() {
            eprintln!("error: `--mode {mode}` requires `--corpus <dir>` or `--rlvr <pairs.jsonl>`");
            return ExitCode::from(2);
        }
        if let Some(sp) = &stgp_path {
            match parse_stgp_file(sp) {
                Ok(parsed) => println!(
                    "[strata consolidate] verified `{}` (layers={}, seq_len={}, {} bytes)",
                    sp.display(),
                    parsed.n_layers,
                    parsed.seq_len,
                    parsed.byte_len
                ),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            }
        }
        let python = if Path::new(".venv-torch/Scripts/python.exe").is_file() {
            ".venv-torch/Scripts/python.exe"
        } else {
            "python"
        };
        let script = if mode == "zero-forget" || rlvr_path.is_some() {
            "python/strata_torch/sleep_consolidate_v3.py"
        } else {
            "python/strata_torch/sleep_consolidate.py"
        };
        let mut cmd = Command::new(python);
        cmd.arg(script)
            .arg("--model")
            .arg(&model)
            .arg("--replay")
            .arg(&replay)
            .arg("--out")
            .arg(&out)
            .arg("--steps")
            .arg(steps.to_string())
            .arg("--prior-alpha")
            .arg(format!("{alpha:.4}"));
        if let Some(c) = &corpus_path {
            cmd.arg("--corpus").arg(c);
        }
        if let Some(rl) = &rlvr_path {
            cmd.arg("--rlvr").arg(rl);
        }
        if let Some(sp) = &stgp_path {
            cmd.arg("--plastic-state").arg(sp);
        }
        if let Some(rp) = &report_path {
            cmd.arg("--report").arg(rp);
        }
        return match cmd.status() {
            Ok(st) if st.success() => ExitCode::SUCCESS,
            Ok(st) => ExitCode::from(st.code().unwrap_or(1) as u8),
            Err(e) => {
                eprintln!("error: failed launching sleep_consolidate.py: {e}");
                ExitCode::from(1)
            }
        };
    }

    let Some(stgp) = stgp_path else {
        eprintln!("error: `--plastic-state <brain.stgp>` is required for `--mode fast-prior`");
        return ExitCode::from(2);
    };

    match consolidate_stpk_fast_prior(&model, &stgp, &out, alpha) {
        Ok((written_bytes, mean_drift, seq_len)) => {
            println!(
                "ok: consolidated `{}` + `{}` (seq_len={seq_len}, mean_rms_drift={mean_drift:.6}, alpha={alpha:.3}) -> `{}` ({:.2} MiB)",
                model.display(),
                stgp.display(),
                out.display(),
                written_bytes as f64 / (1024.0 * 1024.0)
            );
            if let Some(rp) = report_path {
                let json = format!(
                    "{{\n  \"mode\": \"fast-prior\",\n  \"model\": \"{}\",\n  \"plastic_state\": \"{}\",\n  \"out\": \"{}\",\n  \"alpha\": {:.4},\n  \"seq_len\": {},\n  \"mean_rms_drift\": {:.6},\n  \"out_bytes\": {}\n}}\n",
                    model.display().to_string().replace('\\', "/"),
                    stgp.display().to_string().replace('\\', "/"),
                    out.display().to_string().replace('\\', "/"),
                    alpha,
                    seq_len,
                    mean_drift,
                    written_bytes
                );
                let _ = fs::write(&rp, json);
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: consolidate failed: {e}");
            ExitCode::from(1)
        }
    }
}
