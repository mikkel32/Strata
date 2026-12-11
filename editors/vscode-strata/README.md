# Strata VS Code Extension & Living Copilot (`editors/vscode-strata`)

Official self-contained Visual Studio Code extension (`v3.0.0`) for **Strata (`.str`)** providing:

- Full TextMate syntax highlighting for memory tiers (`HBM`, `SRAM`, `TMEM`, `REG`), sub-byte types (`t1.58`, `u2`, `fp4`, `fp8`, `bf16`, `f32`, `i32`), `Jagged` routed tensors, `@step` / `@megakernel` / `@target` / `@vram_budget` annotations, and Strata ops.
- Live compiler diagnostics, inferred tensor/roofline hover cards, go-to-definition (including `use std::...` jumps), and canonical formatting (`strata fmt`) powered by `strata-lsp` over a zero-dependency JSON-RPC 2.0 stdio client (`out/extension.js`).
- **Opt-in Local `Strata 3.0` Living Desktop Copilot (`v3.0.0`):**
  - Inline Fill-in-the-Middle (FIM) ghost-text completions backed by local `strata-serve` (`POST /v1/completions` with adaptive Continuous Latent Thought `max_thought_ticks`, `strata.copilot.enabled` defaults to `false`).
  - Parallel Masked Block Diffusion selection editing (`POST /v1/diffedit` via `Strata 3.0: Parallel DiffEdit Selection`).
  - Live synaptic status bar polling `GET /v1/sessions/{id}/status` and `GET /v1/sessions/{id}/neurogenesis`.
  - Command Palette controls: `Strata Copilot: Ingest Workspace Into Living Brain`, `Strata Copilot: Trigger Overnight Zero-Forget Sleep`, `Strata Copilot: Toggle Living Plasticity`, `Strata 3.0: Parallel DiffEdit Selection`, `Strata 3.0: Run Overnight Dream Cycle`, and `Strata 3.0: Toggle Latent Thought Depth`.

## Build & Install Locally

1. From the repository root, build the Rust binaries and package the `.vsix` (no `npm install` required):
   ```bash
   python tools/package_release.py
   ```
2. Install the packaged extension in VS Code:
   ```bash
   code --install-extension dist/strata-lang-3.0.0.vsix
   ```

## Settings

- `strata.lspPath`: path to the `strata-lsp` executable (defaults to auto-detecting `target/release/strata-lsp` or `target/debug/strata-lsp` in the workspace, falling back to `strata-lsp` on `PATH`).
- `strata.cliPath`: path to the `strata` compiler CLI executable (used for formatting and workspace watching).
- `strata.trace.server`: set to `"messages"` or `"verbose"` to inspect JSON-RPC LSP traffic.
- `strata.copilot.enabled`: enable opt-in local `Strata 3.0` / `GENESIS-3` inline FIM ghost-text completions from `strata-serve` (default: `false`).
- `strata.copilot.serverUrl`: base URL of the local `strata-serve` server (default: `http://127.0.0.1:8080`).
- `strata.copilot.sessionId`: persistent living-session ID used for inline completions, workspace ingestion, dreaming, and sleep (default: `workspace`).
- `strata.copilot.maxTokens`: maximum completion tokens requested per inline FIM ghost-text suggestion (default: `48`).
- `strata.copilot.maxThoughtTicks`: adaptive Continuous Latent Thought recurrent tick cap `K` (`1` = fast greedy, `4` = balanced deep thought, `8` = maximum reasoning depth; default: `1`).
