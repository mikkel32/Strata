use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use strata_serve::disagg::spawn_decode_worker;
use strata_serve::engine::{ServeSpecMode, StrataServeEngine};
use strata_serve::http::serve_blocking;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut model_path: Option<PathBuf> = None;
    let mut draft_model_path: Option<PathBuf> = None;
    let mut host = "127.0.0.1".to_owned();
    let mut port: u16 = 8080;
    let mut spec_mode = ServeSpecMode::Auto;
    let mut max_batch: usize = 64;
    let mut tp_size: usize = 1;
    let mut ep_size: usize = 1;
    let mut role = "monolithic".to_owned();
    let mut decode_worker_addr: Option<String> = None;
    let mut eval_tokens: Option<Vec<u32>> = None;
    let mut eval_gen: usize = 8;

    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "-h" | "--help" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            "--version" => {
                println!(
                    "strata-serve 3.0.0 (Strata v3.0.0 — Universal Inference & Living Brain Server)"
                );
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
            "--draft-model" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("error: `--draft-model` requires a path to a `.stpk` draft bundle");
                    return ExitCode::from(2);
                };
                draft_model_path = Some(PathBuf::from(val));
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
            "--tp" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("error: `--tp` requires a positive integer tensor-parallel size");
                    return ExitCode::from(2);
                };
                match val.parse::<usize>() {
                    Ok(n) if (1..=8).contains(&n) => tp_size = n,
                    _ => {
                        eprintln!("error: invalid `--tp` `{val}` (expected 1..=8)");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--ep" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("error: `--ep` requires a positive integer expert-parallel size");
                    return ExitCode::from(2);
                };
                match val.parse::<usize>() {
                    Ok(n) if (1..=8).contains(&n) => ep_size = n,
                    _ => {
                        eprintln!("error: invalid `--ep` `{val}` (expected 1..=8)");
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--role" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("error: `--role` requires `monolithic|prefill|decode`");
                    return ExitCode::from(2);
                };
                match val.as_str() {
                    "monolithic" | "prefill" | "decode" => role = val.clone(),
                    other => {
                        eprintln!(
                            "error: invalid `--role` `{other}` (expected monolithic|prefill|decode)"
                        );
                        return ExitCode::from(2);
                    }
                }
                idx += 2;
            }
            "--decode-worker" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("error: `--decode-worker` requires `<host:port>`");
                    return ExitCode::from(2);
                };
                decode_worker_addr = Some(val.clone());
                idx += 2;
            }
            "--eval-logits" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("error: `--eval-logits` requires comma-separated token IDs");
                    return ExitCode::from(2);
                };
                let mut toks = Vec::new();
                for part in val.split(',').filter(|s| !s.is_empty()) {
                    match part.trim().parse::<u32>() {
                        Ok(t) => toks.push(t),
                        Err(_) => {
                            eprintln!("error: invalid token id `{part}`");
                            return ExitCode::from(2);
                        }
                    }
                }
                if toks.is_empty() {
                    eprintln!("error: `--eval-logits` requires at least one token ID");
                    return ExitCode::from(2);
                }
                eval_tokens = Some(toks);
                idx += 2;
            }
            "--generate" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("error: `--generate` requires a non-negative integer");
                    return ExitCode::from(2);
                };
                match val.parse::<usize>() {
                    Ok(n) => eval_gen = n,
                    Err(_) => {
                        eprintln!("error: invalid `--generate` `{val}`");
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

    let engine = match StrataServeEngine::from_stpk_path_with_draft(
        &model,
        draft_model_path.as_deref(),
        spec_mode,
        max_batch,
    ) {
        Ok(e) => Arc::new(e),
        Err(e) => {
            eprintln!("error loading `{}`: {e}", model.display());
            return ExitCode::from(1);
        }
    };

    if let Some(prompt_ids) = eval_tokens {
        let (logits, greedy_tokens) = engine.eval_family_greedy(&prompt_ids, eval_gen);
        let logits_s: Vec<String> = logits.iter().map(|v| format!("{v:.8}")).collect();
        let toks_s: Vec<String> = greedy_tokens.iter().map(ToString::to_string).collect();
        println!(
            "{{\"family\":\"{}\",\"model_type\":\"{}\",\"logits\":[{}],\"greedy_tokens\":[{}]}}",
            engine.model_family().as_str(),
            engine.config.model_type,
            logits_s.join(","),
            toks_s.join(",")
        );
        return ExitCode::SUCCESS;
    }

    if tp_size > 1
        && let Err(e) = strata_runtime::dist_serve::TpShardingPlan::build(
            tp_size,
            0,
            engine.config.num_attention_heads.max(tp_size),
            engine.config.num_key_value_heads.max(1),
            engine.config.moe_intermediate_size.max(tp_size),
            engine.config.hidden_size,
        )
    {
        eprintln!("warning: TP sharding plan validation note: {e}");
    }
    let _ = (ep_size, decode_worker_addr.as_deref());

    if role == "decode" {
        match spawn_decode_worker(Arc::clone(&engine), &host, port) {
            Ok(handle) => {
                println!(
                    "strata-serve decode worker listening on {} (tp={tp_size}, ep={ep_size})",
                    handle.addr()
                );
                loop {
                    std::thread::park();
                }
            }
            Err(e) => {
                eprintln!("decode worker error: {e}");
                return ExitCode::from(1);
            }
        }
    }

    if eval_tokens.is_none() {
        eprintln!(
            "strata-serve: loaded `{}` | family={} | backend={} | vocab={} | eos={:?}",
            engine.model_id,
            engine.model_family().as_str(),
            engine.backend_summary(),
            engine.tokenizer.vocab_size(),
            engine.effective_eos_ids(),
        );
    }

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
strata-serve 3.0.0 (Strata v3.0.0 — Universal Inference & Living Brain Server)

USAGE:
    strata-serve --model <model.stpk> [--draft-model <draft.stpk>] [--host 127.0.0.1] [--port 8080]
                 [--spec auto|dflash2|prompt-lookup|off] [--max-batch 64]
                 [--tp 1..8] [--ep 1..8] [--role monolithic|prefill|decode]
                 [--decode-worker <host:port>]

ENDPOINTS:
    POST /v1/completions                 OpenAI Completions + native FIM + Latent Thought K (`max_thought_ticks`)
    POST /v1/diffedit                    Parallel Masked Block Diffusion multi-hole edit (`<|diff_mask|>`)
    POST /v1/chat/completions            OpenAI Chat Completions (SSE + reasoning_effort + tools + `search_budget`)
    POST /v1/messages                    Anthropic Messages API (SSE streaming + thinking + tool_use)
    GET  /v1/sessions/{{id}}/status        Live living-session VRAM, Engram, episodic, dream & sleep telemetry
    GET  /v1/sessions/{{id}}/neurogenesis  Elastic STENGM02 multi-bank Engram & bounded neurogenesis capsule telemetry
    POST /v1/sessions/{{id}}/step          Stream workspace tokens into STGP0002 Living Weights
    POST /v1/sessions/{{id}}/generate      Generate from living session (plasticity & mutate_session flags)
    POST /v1/sessions/{{id}}/dream         Trigger non-blocking verifier-guided RLVR dream self-play cycle
    POST /v1/sessions/{{id}}/consolidate   Trigger non-blocking background zero-forgetting sleep
    POST /v1/sessions/{{id}}/toggle_plasticity  Toggle live session plasticity on/off
    POST /v1/sessions/{{id}}/save_plastic_state Persist 0.00e0 IEEE-754 .stgp snapshot + SHA-256
    POST /v1/sessions/{{id}}/load_plastic_state Restore 0.00e0 IEEE-754 .stgp snapshot
    POST /v1/lora/load                   Hot-swap LoRA adapter weights with zero restart
    POST /v1/lora/unload                 Unload LoRA adapter
    GET  /v1/lora/list                   Active LoRA adapters
    GET  /v1/models                      Loaded model inventory
    GET  /metrics                        Prometheus telemetry (TTFT, prefix cache hits, active slots)
    GET  /health                         Liveness & active slot check"
    );
}
