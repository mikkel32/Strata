use std::collections::BTreeMap;
use std::fs;
use std::process::ExitCode;

use strata_cli::compile_source;
use strata_runtime::profiler::profile_function_gpu;
use strata_runtime::{CudaSession, detect_cuda_devices};

use crate::commands::parse_dims_arg;

/// `strata profile <file.str> [--fn <name>] [--dims M=...,K=...,N=...] [--iters N] [--json]`
pub fn cmd_profile(rest: &[String], color: bool) -> ExitCode {
    let mut file_path: Option<String> = None;
    let mut fn_name: Option<String> = None;
    let mut dims: BTreeMap<String, u64> = BTreeMap::new();
    let mut iters: usize = 10;
    let mut as_json = false;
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
            "--dims" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--dims` requires `M=...,K=...,N=...`");
                    return ExitCode::from(2);
                };
                match parse_dims_arg(raw) {
                    Ok(parsed) => dims.extend(parsed),
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--iters" => {
                let Some(raw) = rest.get(idx + 1) else {
                    eprintln!("error: `--iters` requires a positive integer");
                    return ExitCode::from(2);
                };
                match raw.parse::<usize>() {
                    Ok(v) if v >= 1 => iters = v,
                    _ => {
                        eprintln!("error: invalid `--iters` integer `{raw}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--json" => {
                as_json = true;
                idx += 1;
            }
            arg if arg.starts_with('-') => {
                eprintln!("error: unknown option `{arg}` for `strata profile`");
                return ExitCode::from(2);
            }
            p => {
                if file_path.is_some() {
                    eprintln!("error: unexpected extra argument `{p}`");
                    return ExitCode::from(2);
                }
                file_path = Some(p.to_owned());
                idx += 1;
            }
        }
    }

    let Some(path) = file_path else {
        eprintln!("error: `strata profile` requires `<file.str>`");
        return ExitCode::from(2);
    };
    let source = match fs::read_to_string(&path) {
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

    let target_fn = match fn_name {
        Some(n) => n,
        None => module
            .functions
            .iter()
            .last()
            .map(|(_, f)| f.name.clone())
            .unwrap_or_else(|| "main".to_owned()),
    };
    if module.find_function(&target_fn).is_none() {
        eprintln!("error: function `{target_fn}` not found in `{path}`");
        return ExitCode::from(1);
    }

    let devices = match detect_cuda_devices() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("error: CUDA device required for live silicon profiling: {e}");
            return ExitCode::from(1);
        }
    };
    let Some(dev) = devices.first() else {
        eprintln!("error: no CUDA GPU found");
        return ExitCode::from(1);
    };
    let session = match CudaSession::new(dev.ordinal) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to open CUDA session: {e}");
            return ExitCode::from(1);
        }
    };

    match profile_function_gpu(&session, &module, &target_fn, &dims, iters) {
        Ok(report) => {
            if as_json {
                print!("{}", report.to_json());
            } else {
                print!("{report}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("profile error: {e}");
            ExitCode::from(1)
        }
    }
}
