//! Milestone 52 — `strata-serve`: Production Pure-Rust Inference Server (`#![forbid(unsafe_code)]`).
//!
//! Provides:
//! - [`prefix_cache::HybridRadixPrefixCache`]: Radix Trie caching BOTH paged NVFP4 QSA KV blocks
//!   AND exact `0.00e0` bitwise Gated DeltaNet recurrent state snapshots (`< 50 ms` warm TTFT).
//! - [`engine::StrataServeEngine`]: `.stpk` model execution, continuous batching (`max_batch = 64`,
//!   zero slot leaks), speculative decoding (`DFlash 2` + `PromptLookup`), `reasoning_effort`,
//!   guarded JSON tool calling, and Prometheus metrics.
//! - [`http::spawn_http_server`] & [`http::serve_blocking`]: Pure-Rust HTTP/1.1 + SSE server
//!   implementing OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, `/v1/models`,
//!   `/metrics`, and `/health`.

pub mod architectures;
pub mod ast_graph;
pub mod cross_spec;
pub mod diffedit;
pub mod disagg;
pub mod engine;
pub mod grammar;
pub mod http;
pub mod latent_mcts;
pub mod lora;
pub mod multimodal;
pub mod prefix_cache;
pub mod scheduler;
