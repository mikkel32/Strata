# Strata VS Code Extension (`editors/vscode-strata`)

Official self-contained Visual Studio Code extension for **Strata (`.str`)** providing:

- Full TextMate syntax highlighting for memory tiers (`HBM`, `SRAM`, `TMEM`, `REG`), sub-byte types (`t1.58`, `u2`, `fp4`, `fp8`, `bf16`, `f32`, `i32`), `Jagged` routed tensors, `@step` / `@megakernel` / `@target` / `@vram_budget` annotations, and Strata ops.
- Live compiler diagnostics, inferred tensor/roofline hover cards, go-to-definition (including `use std::...` jumps), and canonical formatting (`strata fmt`) powered by `strata-lsp` over a zero-dependency JSON-RPC 2.0 stdio client (`out/extension.js`).

## Build & Install Locally

1. From the repository root, build the Rust binaries and package the `.vsix` (no `npm install` required):
   ```bash
   python tools/package_release.py
   ```
2. Install the packaged extension in VS Code:
   ```bash
   code --install-extension dist/strata-lang-1.1.0.vsix
   ```

## Settings

- `strata.lspPath`: path to the `strata-lsp` executable (defaults to auto-detecting `target/release/strata-lsp` or `target/debug/strata-lsp` in the workspace, falling back to `strata-lsp` on `PATH`).
- `strata.cliPath`: path to the `strata` compiler CLI executable (used for formatting).
- `strata.trace.server`: set to `"messages"` or `"verbose"` to inspect JSON-RPC LSP traffic.
