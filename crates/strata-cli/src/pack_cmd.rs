//! Milestone 52 — `strata pack` CLI subcommand.
//!
//! Packs HuggingFace `.safetensors` (single or sharded `model.safetensors.index.json` +
//! `config.json` + `tokenizer.json`) or `GGUF` v3 checkpoints (+ optional `--dflash2` drafter)
//! into a single 64-byte-aligned `.stpk` bundle (+ optional companion 0-VRAM `.engram` shard).

use std::path::PathBuf;
use std::process::ExitCode;

use strata_runtime::model_loader::{PackOptions, StpkPackPreset, pack_model_to_stpk};

pub fn cmd_pack(rest: &[String]) -> ExitCode {
    let mut model_path: Option<PathBuf> = None;
    let mut dflash2_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut preset = StpkPackPreset::Qwen4FullQuality;
    let mut enable_zip = false;
    let mut enable_fwht = false;
    let mut enable_basis_moe = false;
    let mut basis_moe_rank: usize = 8;

    let mut idx = 0;
    while idx < rest.len() {
        match rest[idx].as_str() {
            "--model" => {
                let Some(val) = rest.get(idx + 1) else {
                    eprintln!(
                        "error: `--model` requires a path to a .safetensors dir/file or .gguf"
                    );
                    return ExitCode::from(2);
                };
                model_path = Some(PathBuf::from(val));
                idx += 2;
            }
            "--dflash2" => {
                let Some(val) = rest.get(idx + 1) else {
                    eprintln!(
                        "error: `--dflash2` requires a path to a DFlash 2 drafter checkpoint"
                    );
                    return ExitCode::from(2);
                };
                dflash2_path = Some(PathBuf::from(val));
                idx += 2;
            }
            "--out" | "-o" => {
                let Some(val) = rest.get(idx + 1) else {
                    eprintln!("error: `--out` requires an output `.stpk` file path");
                    return ExitCode::from(2);
                };
                out_path = Some(PathBuf::from(val));
                idx += 2;
            }
            "--preset" => {
                let Some(val) = rest.get(idx + 1) else {
                    eprintln!(
                        "error: `--preset` requires `qwen4-full-quality`, `lossless-w4`, `w4a16`, or `lossless`"
                    );
                    return ExitCode::from(2);
                };
                match StpkPackPreset::parse_str(val) {
                    Ok(p) => preset = p,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--zip" => {
                enable_zip = true;
                idx += 1;
            }
            "--fwht" => {
                enable_fwht = true;
                idx += 1;
            }
            "--bitplane" => {
                preset = StpkPackPreset::BitPlane34;
                idx += 1;
            }
            "--bitplane-24" => {
                preset = StpkPackPreset::BitPlane24;
                idx += 1;
            }
            "--basis-moe" => {
                enable_basis_moe = true;
                idx += 1;
            }
            "--basis-rank" => {
                let Some(val) = rest.get(idx + 1) else {
                    eprintln!("error: `--basis-rank` requires an integer rank");
                    return ExitCode::from(2);
                };
                match val.parse::<usize>() {
                    Ok(r) if r > 0 => basis_moe_rank = r,
                    _ => {
                        eprintln!("error: invalid `--basis-rank` `{val}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "-h" | "--help" => {
                println!(
                    "USAGE: strata pack --model <path> [--dflash2 <path>] --out <model.stpk> [--preset qwen4-full-quality|lossless-w4|w4a16|lossless|bitplane|bitplane-24] [--bitplane] [--bitplane-24] [--zip] [--fwht] [--basis-moe] [--basis-rank R]"
                );
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("error: unknown option `{other}` for `strata pack`");
                return ExitCode::from(2);
            }
        }
    }

    let Some(model_path) = model_path else {
        eprintln!("error: `strata pack` requires `--model <path>`");
        return ExitCode::from(2);
    };
    let Some(out_path) = out_path else {
        eprintln!("error: `strata pack` requires `--out <model.stpk>`");
        return ExitCode::from(2);
    };

    let opts = PackOptions {
        model_path,
        dflash2_path,
        out_path,
        preset,
        enable_zip,
        enable_fwht,
        enable_basis_moe,
        basis_moe_rank,
    };

    match pack_model_to_stpk(&opts) {
        Ok(rep) => {
            let ratio = rep.original_bytes as f64 / rep.packed_bytes.max(1) as f64;
            println!(
                "ok: packed `{}` ({:?}, preset={}, tensors={}, w4={}, w5={}, w8={}, bitplane={}, zip={}, basis_moe={}, dflash2={}, raw={})",
                rep.out_path.display(),
                rep.source_format,
                preset.as_str(),
                rep.tensor_count,
                rep.w4_tensors,
                rep.w5_tensors,
                rep.w8_tensors,
                rep.bitplane_tensors,
                rep.zip_tensors,
                rep.basis_moe_tensors,
                rep.dflash2_tensors,
                rep.raw_tensors,
            );
            println!(
                "    size: {:.2} MiB -> {:.2} MiB ({:.2}x compression)",
                rep.original_bytes as f64 / (1024.0 * 1024.0),
                rep.packed_bytes as f64 / (1024.0 * 1024.0),
                ratio,
            );
            if let Some(eng) = &rep.engram_shard_path {
                println!(
                    "    engram 0-VRAM shard: `{}` ({:.2} MiB)",
                    eng.display(),
                    rep.engram_bytes as f64 / (1024.0 * 1024.0)
                );
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("pack error: {err}");
            ExitCode::from(1)
        }
    }
}
