# Strata VS Code Extension (`editors/vscode-strata`)

Official Visual Studio Code extension for **Strata (`.str`)** providing:

- Full TextMate syntax highlighting for memory tiers (`HBM`, `SRAM`, `REG`), sub-byte types (`t1.58`, `u2`, `fp4`, `bf16`, `f32`, `i32`), `Jagged` routed tensors, `@step` / `@megakernel` annotations, and Strata ops.
- Live compiler diagnostics, inferred tensor/roofline hover cards, and go-to-definition (including `use std::...` jumps) powered by `strata-lsp` over stdio JSON-RPC 2.0.

## Build & Install Locally

1. Build the Rust language server from the repository root:
   ```bash
   cargo build --release -p strata-lsp
   ```
2. Compile the TypeScript VS Code extension:
   ```bash
   cd editors/vscode-strata
   npm install
   npm run compile
   ```
3. Launch VS Code in Extension Development Host (`F5` inside `editors/vscode-strata`), or package a `.vsix`:
   ```bash
   npx @vscode/vsce package
   code --install-extension strata-lang-0.2.0.vsix
   ```

## Settings

- `strata.lspPath`: path to the `strata-lsp` executable (defaults to auto-detecting `target/release/strata-lsp` or `target/debug/strata-lsp` in the workspace, falling back to `strata-lsp` on `PATH`).
- `strata.trace.server`: set to `"messages"` or `"verbose"` to inspect LSP traffic.
