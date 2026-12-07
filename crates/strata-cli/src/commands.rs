use std::collections::BTreeMap;
use std::process::ExitCode;

use strata_cli::{compile_source, render_all};
use strata_codegen_ptx::{PtxTarget, emit_module_ptx};
use strata_ir::{print_module, print_sched_module, print_tile_module};
use strata_opt::{lower_to_sched_ir, lower_to_tile_ir, optimize_module};
use strata_roofline::{GpuTarget, analyze_distributed_overlap, analyze_function};
use strata_syntax::format_source;

pub fn parse_dims_arg(raw: &str) -> Result<BTreeMap<String, u64>, String> {
    let mut map = BTreeMap::new();
    for pair in raw.split(',').filter(|s| !s.is_empty()) {
        let Some((k, v)) = pair.split_once('=') else {
            return Err(format!("expected `DIM=VALUE`, found `{pair}`"));
        };
        let parsed = v
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("invalid positive integer `{v}` for `{k}`"))?;
        map.insert(k.trim().to_owned(), parsed);
    }
    Ok(map)
}

pub fn cmd_roofline(rest: &[String], color: bool) -> ExitCode {
    let mut file_path: Option<String> = None;
    let mut fn_name: Option<String> = None;
    let mut target = GpuTarget::A100;
    let mut dims = BTreeMap::new();
    let mut world_size: u32 = 1;
    let mut use_nvlink = false;
    let mut idx = 0;

    while idx < rest.len() {
        match rest[idx].as_str() {
            "--fn" => {
                let Some(n) = rest.get(idx + 1) else {
                    eprintln!("error: `--fn` requires a function name");
                    return ExitCode::from(2);
                };
                fn_name = Some(n.clone());
                idx += 2;
            }
            "--target" => {
                let Some(t) = rest.get(idx + 1) else {
                    eprintln!("error: `--target` requires `a100`, `h100`, `b200`, or `m6-32gb`");
                    return ExitCode::from(2);
                };
                match GpuTarget::parse_name(t) {
                    Some(parsed) => target = parsed,
                    None => {
                        eprintln!(
                            "error: unknown GPU target `{t}` (expected `a100`, `h100`, `b200`, or `m6-32gb`)"
                        );
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--dims" => {
                let Some(d) = rest.get(idx + 1) else {
                    eprintln!("error: `--dims` requires `M=...,K=...,N=...`");
                    return ExitCode::from(2);
                };
                match parse_dims_arg(d) {
                    Ok(parsed) => dims.extend(parsed),
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--world-size" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--world-size` requires a positive GPU count");
                    return ExitCode::from(2);
                };
                match raw.parse::<u32>() {
                    Ok(w) if w >= 1 => world_size = w,
                    _ => {
                        eprintln!("error: invalid `--world-size` integer `{raw}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--nvlink" => {
                use_nvlink = true;
                idx += 1;
            }
            arg if arg.starts_with('-') => {
                eprintln!("error: unknown option `{arg}` for `strata roofline`");
                return ExitCode::from(2);
            }
            p => {
                file_path = Some(p.to_owned());
                idx += 1;
            }
        }
    }

    let Some(path) = file_path else {
        eprintln!("error: `strata roofline` requires `<file.str>`");
        return ExitCode::from(2);
    };
    let source = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read `{path}`: {e}");
            return ExitCode::from(1);
        }
    };
    let module = match compile_source(&path, &source, color) {
        Ok(m) => m,
        Err(rendered) => {
            eprint!("{rendered}");
            return ExitCode::from(1);
        }
    };

    let targets: Vec<String> = match fn_name {
        Some(n) => vec![n],
        None => match strata_syntax::parse(&source) {
            Ok(local_ast) => local_ast
                .functions
                .into_iter()
                .map(|f| f.name.node)
                .collect(),
            Err(_) => module
                .functions
                .iter()
                .map(|(_, f)| f.name.clone())
                .collect(),
        },
    };

    for name in targets {
        match analyze_function(&module, &name, target, &dims) {
            Ok(report) => {
                println!("{report}");
                if world_size > 1 || use_nvlink {
                    let overlap = analyze_distributed_overlap(
                        &report,
                        target.profile(),
                        world_size.max(1),
                        use_nvlink,
                    );
                    println!("{overlap}");
                }
                if !report.warnings.is_empty() {
                    eprint!("{}", render_all(&report.warnings, &path, &source, color));
                }
            }
            Err(err) => {
                eprintln!("roofline error: {err}");
                return ExitCode::from(1);
            }
        }
    }

    ExitCode::SUCCESS
}

pub fn cmd_opt(rest: &[String], color: bool) -> ExitCode {
    let mut file_path: Option<String> = None;
    let mut emit_tile = false;
    let mut emit_sched = false;
    let mut target = GpuTarget::A100;
    let mut dims = BTreeMap::new();
    let mut idx = 0;

    while idx < rest.len() {
        match rest[idx].as_str() {
            "--tile" => {
                emit_tile = true;
                idx += 1;
            }
            "--sched" => {
                emit_sched = true;
                idx += 1;
            }
            "--target" => {
                let Some(t) = rest.get(idx + 1) else {
                    eprintln!("error: `--target` requires `a100`, `h100`, or `b200`");
                    return ExitCode::from(2);
                };
                match GpuTarget::parse_name(t) {
                    Some(parsed) => target = parsed,
                    None => {
                        eprintln!("error: unknown GPU target `{t}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--dims" => {
                let Some(d) = rest.get(idx + 1) else {
                    eprintln!("error: `--dims` requires `M=...,K=...,N=...`");
                    return ExitCode::from(2);
                };
                match parse_dims_arg(d) {
                    Ok(parsed) => dims.extend(parsed),
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            arg if arg.starts_with('-') => {
                eprintln!("error: unknown option `{arg}` for `strata opt`");
                return ExitCode::from(2);
            }
            p => {
                file_path = Some(p.to_owned());
                idx += 1;
            }
        }
    }

    let Some(path) = file_path else {
        eprintln!("error: `strata opt` requires `<file.str>`");
        return ExitCode::from(2);
    };
    let source = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read `{path}`: {e}");
            return ExitCode::from(1);
        }
    };
    let module = match compile_source(&path, &source, color) {
        Ok(m) => m,
        Err(rendered) => {
            eprint!("{rendered}");
            return ExitCode::from(1);
        }
    };

    let (opt_mod, stats) = match optimize_module(&module) {
        Ok(res) => res,
        Err(e) => {
            eprintln!("opt error: {e}");
            return ExitCode::from(1);
        }
    };
    println!(
        "// strata-opt: unpacks_sunk={}, moves_fused={}, cse_deduped={}, dce_removed={}",
        stats.unpacks_sunk, stats.moves_fused, stats.cse_deduped, stats.dce_removed
    );

    if emit_sched {
        match lower_to_sched_ir(&opt_mod, target, &dims) {
            Ok(sched_mod) => {
                print!("{}", print_sched_module(&sched_mod));
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("sched lowering error: {e}");
                ExitCode::from(1)
            }
        }
    } else if emit_tile {
        match lower_to_tile_ir(&opt_mod, target, &dims) {
            Ok(tile_mod) => {
                print!("{}", print_tile_module(&tile_mod));
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("tile lowering error: {e}");
                ExitCode::from(1)
            }
        }
    } else {
        print!("{}", print_module(&opt_mod));
        ExitCode::SUCCESS
    }
}

pub fn cmd_emit_ptx(rest: &[String], color: bool) -> ExitCode {
    let mut file_path: Option<String> = None;
    let mut target = PtxTarget::Sm80;
    let mut dims = BTreeMap::new();
    let mut verify_cubin = false;
    let mut idx = 0;

    while idx < rest.len() {
        match rest[idx].as_str() {
            "--verify-cubin" => {
                verify_cubin = true;
                idx += 1;
            }
            "--target" => {
                let Some(t) = rest.get(idx + 1) else {
                    eprintln!(
                        "error: `--target` requires `sm_75`, `sm_80`, `sm_90`, `sm_90a`, or `sm_100a`"
                    );
                    return ExitCode::from(2);
                };
                match PtxTarget::parse_name(t) {
                    Some(parsed) => target = parsed,
                    None => {
                        eprintln!(
                            "error: unknown PTX target `{t}` (expected `sm_75`, `sm_80`, `sm_90`, `sm_90a`, or `sm_100a`)"
                        );
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--dims" => {
                let Some(d) = rest.get(idx + 1) else {
                    eprintln!("error: `--dims` requires `M=...,K=...,N=...`");
                    return ExitCode::from(2);
                };
                match parse_dims_arg(d) {
                    Ok(parsed) => dims.extend(parsed),
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            arg if arg.starts_with('-') => {
                eprintln!("error: unknown option `{arg}` for `strata emit-ptx`");
                return ExitCode::from(2);
            }
            p => {
                file_path = Some(p.to_owned());
                idx += 1;
            }
        }
    }

    let Some(path) = file_path else {
        eprintln!("error: `strata emit-ptx` requires `<file.str>`");
        return ExitCode::from(2);
    };
    let source = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read `{path}`: {e}");
            return ExitCode::from(1);
        }
    };
    let module = match compile_source(&path, &source, color) {
        Ok(m) => m,
        Err(rendered) => {
            eprint!("{rendered}");
            return ExitCode::from(1);
        }
    };

    match emit_module_ptx(&module, target, &dims) {
        Ok(ptx) => {
            if verify_cubin {
                let devs = match strata_runtime::detect_cuda_devices() {
                    Ok(d) => d,
                    Err(e) => {
                        eprintln!("cubin verification unavailable (no CUDA driver): {e}");
                        return ExitCode::from(1);
                    }
                };
                let Some(dev) = devs.first() else {
                    eprintln!("cubin verification unavailable: no CUDA device detected");
                    return ExitCode::from(1);
                };
                let session = match strata_runtime::CudaSession::new(dev.ordinal) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("failed to open CUDA session: {e}");
                        return ExitCode::from(1);
                    }
                };
                match session.compile_ptx_for_target_with_log(&ptx, target) {
                    Ok((cubin, log)) => {
                        println!(
                            "ok: NVIDIA ptxas compiled `{path}` -> {} ELF CUBIN ({} bytes)",
                            target.sm_str(),
                            cubin.len()
                        );
                        if !log.trim().is_empty() {
                            println!("{}", log.trim());
                        }
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!(
                            "NVIDIA ptxas CUBIN compilation failed ({}): {e}",
                            target.sm_str()
                        );
                        ExitCode::from(1)
                    }
                }
            } else {
                print!("{ptx}");
                ExitCode::SUCCESS
            }
        }
        Err(err) => {
            eprintln!("PTX emission error: {err}");
            ExitCode::from(1)
        }
    }
}

pub fn cmd_fmt(rest: &[String], color: bool) -> ExitCode {
    let mut check_only = false;
    let mut write_in_place = false;
    let mut files = Vec::new();

    for arg in rest {
        match arg.as_str() {
            "--check" => check_only = true,
            "--write" | "-w" => write_in_place = true,
            other if other.starts_with('-') => {
                eprintln!("error: unknown option `{other}` for `strata fmt`");
                return ExitCode::from(2);
            }
            path => files.push(path.to_owned()),
        }
    }

    if files.is_empty() {
        eprintln!("error: `strata fmt` requires at least one `<file.str>` path");
        return ExitCode::from(2);
    }

    let mut unformatted = 0_usize;
    for path in &files {
        let source = match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: failed to read `{path}`: {e}");
                return ExitCode::from(1);
            }
        };
        let formatted = match format_source(&source) {
            Ok(f) => f,
            Err(diags) => {
                eprint!("{}", render_all(&diags, path, &source, color));
                return ExitCode::from(1);
            }
        };
        let normalized_src = source.replace("\r\n", "\n");
        if check_only {
            if normalized_src != formatted {
                eprintln!("unformatted: `{path}`");
                unformatted += 1;
            }
        } else if write_in_place {
            if normalized_src != formatted
                && let Err(e) = std::fs::write(path, &formatted)
            {
                eprintln!("error: failed to write `{path}`: {e}");
                return ExitCode::from(1);
            }
        } else {
            print!("{formatted}");
        }
    }

    if unformatted > 0 {
        eprintln!(
            "error: {unformatted} file(s) not canonically formatted (run `strata fmt --write <file.str>`)"
        );
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}
