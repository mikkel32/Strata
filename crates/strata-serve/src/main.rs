use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use strata_serve::engine::{ServeSpecMode, StrataServeEngine};
use strata_serve::http::serve_blocking;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut model_path: Option<PathBuf> = None;
    let mut host = "127.0.0.1".to_owned();
    let mut port: u16 = 8080;
    let mut spec_mode = ServeSpecMode::Auto;
    let mut max_batch: usize = 64;

    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "-h" | "--help" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            "--version" => {
                println!("strata-serve 0.9.0 (Strata 9.0 — Project HYPERION)");
                return ExitCode::SUCCESS;
            }
            "--model" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("error: `--model` requires a path to a `.stpk` model bundle");
                    return ExitCode::from(2);
                };
                model_path = Some(PathBuf::from(val));
                idx += 2;
            }
            "--host" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("error: `--host` requires a bind address");
                    return ExitCode::from(2);
                };
                host = val.clone();
                idx += 2;
            }
            "--port" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("error: `--port` requires a u16 port");
                    return ExitCode::from(2);
                };
                match val.parse::<u16>() {
                    Ok(p) => port = p,
                    Err(_) => {
                        eprintln!("error: invalid `--port` `{val}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--spec" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("error: `--spec` requires `auto|dflash2|prompt-lookup|off`");
                    return ExitCode::from(2);
                };
                match ServeSpecMode::parse_str(val) {
                    Ok(m) => spec_mode = m,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--max-batch" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("error: `--max-batch` requires a positive integer");
                    return ExitCode::from(2);
                };
                match val.parse::<usize>() {
                    Ok(n) if n > 0 => max_batch = n,
                    _ => {
                        eprintln!("error: invalid `--max-batch` `{val}`");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            other => {
                eprintln!("error: unknown option `{other}`");
                print_usage();
                return ExitCode::from(2);
            }
        }
    }

    let Some(model) = model_path else {
        eprintln!("error: `strata-serve` requires `--model <model.stpk>`");
        print_usage();
        return ExitCode::from(2);
    };

    let engine = match StrataServeEngine::from_stpk_path(&model, spec_mode, max_batch) {
        Ok(e) => Arc::new(e),
        Err(e) => {
            eprintln!("error loading `{}`: {e}", model.display());
            return ExitCode::from(1);
        }
    };

    match serve_blocking(engine, &host, port) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("server error: {e}");
            ExitCode::from(1)
        }
    }
}

fn print_usage() {
    println!(
        "\
strata-serve 0.9.0 (Strata 9.0 — Pure-Rust OpenAI + Anthropic + Hybrid Prefix Cache Server)

USAGE:
    strata-serve --model <model.stpk> [--host 127.0.0.1] [--port 8080]
                 [--spec auto|dflash2|prompt-lookup|off] [--max-batch 64]

ENDPOINTS:
    POST /v1/chat/completions   OpenAI Chat Completions (SSE streaming + reasoning_effort + tools)
    POST /v1/messages           Anthropic Messages API (SSE streaming + thinking + tool_use)
    GET  /v1/models             Loaded model inventory
    GET  /metrics               Prometheus telemetry (TTFT, prefix cache hits, active slots)
    GET  /health                Liveness & active slot check"
    );
}
