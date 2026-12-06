---
name: Bug report
about: Report a compiler bug, incorrect diagnostic, IR/PTX verifier issue, or GPU parity mismatch
title: "[bug]: "
labels: bug
assignees: ""
---

## Summary
A concise description of the bug and what you expected to happen.

## Minimal Reproducer
Paste the smallest `.str` program, CLI command, or Python `strata_torch` snippet that triggers the issue:

```strata
// minimal .str reproducer
```

## Command & Output
```text
# exact command and stderr/stdout (including any ariadne diagnostic or ptxas log)
```

## Environment
- **OS:** (e.g. Ubuntu 24.04, Windows 11)
- **Rust toolchain:** (`rustc --version`)
- **Commit / Tag:** (`git rev-parse --short HEAD`)
- **GPU & Driver (if applicable):** (e.g. RTX 2070 SUPER / A100 / H100, driver version)
- **Python / PyTorch (if using `strata_torch`):**
