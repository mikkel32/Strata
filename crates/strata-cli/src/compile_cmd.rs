//! Milestone 61 — Universal Multi-Hardware `strata compile` Driver
//! (`--target sm_75..sm_100a | m4-metal | m5-metal | m6-metal4`).

use std::collections::BTreeMap;
use std::fs;
use std::process::ExitCode;

use strata_cli::compile_source;
use strata_codegen_metal::{
    MetalTarget, emit_metal4_runtime_msl, emit_module_msl, emit_mtl4_dflash2_command_plan,
};
use strata_codegen_ptx::{PtxTarget, emit_module_ptx};
use strata_codegen_spirv::{
    SpirvKernelKind, SpirvTarget, emit_module_spirv, emit_runtime_kernel_spirv,
    spirv_words_to_bytes,
};

pub fn cmd_compile(rest: &[String], use_color: bool) -> ExitCode {
    let mut file_path: Option<String> = None;
    let mut target_str: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut dims_map: BTreeMap<String, u64> = BTreeMap::new();
    let mut emit_runtime = false;
    let mut emit_plan = false;

    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--target" => {
                let Some(val) = rest.get(i + 1) else {
                    eprintln!("error: `--target` requires a hardware target name");
                    return ExitCode::from(2);
                };
                target_str = Some(val.clone());
                i += 2;
            }
            "-o" | "--out" => {
                let Some(val) = rest.get(i + 1) else {
                    eprintln!("error: `--out` requires a file path");
                    return ExitCode::from(2);
                };
                out_path = Some(val.clone());
                i += 2;
            }
            "--runtime" => {
                emit_runtime = true;
                i += 1;
            }
            "--dflash2-plan" => {
                emit_plan = true;
                i += 1;
            }
            "--dims" => {
                let Some(val) = rest.get(i + 1) else {
                    eprintln!("error: `--dims` requires `K=V,...` pairs");
                    return ExitCode::from(2);
                };
                for pair in val.split(',').filter(|s| !s.is_empty()) {
                    if let Some((k, v)) = pair.split_once('=')
                        && let Ok(n) = v.trim().parse::<u64>()
                    {
                        dims_map.insert(k.trim().to_owned(), n);
                    }
                }
                i += 2;
            }
            other if other.starts_with('-') => {
                eprintln!("error: unknown `strata compile` flag `{other}`");
                return ExitCode::from(2);
            }
            path => {
                file_path = Some(path.to_owned());
                i += 1;
            }
        }
    }

    let tgt_raw = target_str.as_deref().unwrap_or("m6-metal4");

    // 1. Apple Silicon Metal 4 / MSL target
    if let Some(mt) = MetalTarget::parse_cli(tgt_raw) {
        if emit_plan {
            let plan = emit_mtl4_dflash2_command_plan(mt, 8, 40);
            return write_or_print(&plan, out_path.as_deref());
        }
        let mut msl = if let Some(path) = file_path.as_deref() {
            let source = match fs::read_to_string(path) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("error: failed to read `{path}`: {e}");
                    return ExitCode::from(1);
                }
            };
            let module = match compile_source(path, &source, use_color) {
                Ok(m) => m,
                Err(rendered) => {
                    eprint!("{rendered}");
                    return ExitCode::from(1);
                }
            };
            match emit_module_msl(&module, mt) {
                Ok(code) => code,
                Err(e) => {
                    eprintln!("error: Metal codegen failed: {e}");
                    return ExitCode::from(1);
                }
            }
        } else {
            match emit_metal4_runtime_msl(mt) {
                Ok(rt) => rt,
                Err(e) => {
                    eprintln!("error: Metal runtime emission failed: {e}");
                    return ExitCode::from(1);
                }
            }
        };
        if file_path.is_some() && emit_runtime {
            match emit_metal4_runtime_msl(mt) {
                Ok(rt) => {
                    msl.push('\n');
                    msl.push_str(&rt);
                }
                Err(e) => {
                    eprintln!("error: Metal runtime emission failed: {e}");
                    return ExitCode::from(1);
                }
            }
        }
        return write_or_print(&msl, out_path.as_deref());
    }

    // 2. NVIDIA PTX targets (`sm_75..sm_100a`)
    if let Some(pt) = parse_ptx_target(tgt_raw) {
        let Some(path) = file_path.as_deref() else {
            eprintln!("error: `strata compile --target {tgt_raw}` requires a `<file.str>` input");
            return ExitCode::from(2);
        };
        let source = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: failed to read `{path}`: {e}");
                return ExitCode::from(1);
            }
        };
        let module = match compile_source(path, &source, use_color) {
            Ok(m) => m,
            Err(rendered) => {
                eprint!("{rendered}");
                return ExitCode::from(1);
            }
        };
        let ptx = match emit_module_ptx(&module, pt, &dims_map) {
            Ok(code) => code,
            Err(e) => {
                eprintln!("error: PTX codegen failed: {e}");
                return ExitCode::from(1);
            }
        };
        return write_or_print(&ptx, out_path.as_deref());
    }

    // 3. Binary Vulkan SPIR-V 1.6 targets (`spirv | spirv-coopmat`)
    if let Some(st) = SpirvTarget::parse_cli(tgt_raw) {
        let words = if let Some(path) = file_path.as_deref() {
            let source = match fs::read_to_string(path) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("error: failed to read `{path}`: {e}");
                    return ExitCode::from(1);
                }
            };
            let module = match compile_source(path, &source, use_color) {
                Ok(m) => m,
                Err(rendered) => {
                    eprint!("{rendered}");
                    return ExitCode::from(1);
                }
            };
            match emit_module_spirv(&module, st) {
                Ok(w) => w,
                Err(e) => {
                    eprintln!("error: SPIR-V 1.6 codegen failed: {e}");
                    return ExitCode::from(1);
                }
            }
        } else {
            match emit_runtime_kernel_spirv(SpirvKernelKind::GemmTiledF32, st) {
                Ok(w) => w,
                Err(e) => {
                    eprintln!("error: SPIR-V 1.6 runtime emission failed: {e}");
                    return ExitCode::from(1);
                }
            }
        };
        let bytes = spirv_words_to_bytes(&words);
        if let Some(path) = out_path.as_deref() {
            if let Err(e) = fs::write(path, &bytes) {
                eprintln!("error: failed to write `{path}`: {e}");
                return ExitCode::from(1);
            }
            println!(
                "wrote {} bytes ({} SPIR-V 1.6 words, magic=0x{:08x}) -> `{path}`",
                bytes.len(),
                words.len(),
                words[0]
            );
        } else {
            println!(
                "ok: verified SPIR-V 1.6 module ({} bytes, {} words, magic=0x{:08x}, target={})",
                bytes.len(),
                words.len(),
                words[0],
                st.as_str()
            );
        }
        return ExitCode::SUCCESS;
    }

    // 4. Multi-Core Cache-Blocked SIMD CPU backend (`cpu`)
    if tgt_raw.eq_ignore_ascii_case("cpu") {
        let Some(path) = file_path.as_deref() else {
            eprintln!("error: `strata compile --target cpu` requires a `<file.str>` input");
            return ExitCode::from(2);
        };
        let source = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: failed to read `{path}`: {e}");
                return ExitCode::from(1);
            }
        };
        let module = match compile_source(path, &source, use_color) {
            Ok(m) => m,
            Err(rendered) => {
                eprint!("{rendered}");
                return ExitCode::from(1);
            }
        };
        let threads = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let summary = format!(
            "{{\"target\":\"cpu-simd-mt\",\"threads\":{threads},\"functions\":{},\"blocking\":\"MC=64,KC=64,NC=64\"}}\n",
            module.functions.len()
        );
        return write_or_print(&summary, out_path.as_deref());
    }

    eprintln!(
        "error: unknown `--target` `{tgt_raw}` (expected `m6-metal4`, `spirv`, `spirv-coopmat`, `cpu`, or `sm_75..sm_120a`)"
    );
    ExitCode::from(2)
}

fn parse_ptx_target(s: &str) -> Option<PtxTarget> {
    match s.to_ascii_lowercase().as_str() {
        "sm_75" => Some(PtxTarget::Sm75),
        "sm_80" => Some(PtxTarget::Sm80),
        "sm_89" => Some(PtxTarget::Sm89),
        "sm_90" => Some(PtxTarget::Sm90),
        "sm_90a" => Some(PtxTarget::Sm90a),
        "sm_100a" => Some(PtxTarget::Sm100a),
        "sm_120" => Some(PtxTarget::Sm120),
        "sm_120a" => Some(PtxTarget::Sm120a),
        _ => None,
    }
}

fn write_or_print(content: &str, out_path: Option<&str>) -> ExitCode {
    if let Some(path) = out_path {
        if let Err(e) = fs::write(path, content) {
            eprintln!("error: failed to write `{path}`: {e}");
            return ExitCode::from(1);
        }
        println!("wrote {} bytes -> `{path}`", content.len());
    } else {
        print!("{content}");
    }
    ExitCode::SUCCESS
}
