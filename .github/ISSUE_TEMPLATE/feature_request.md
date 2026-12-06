---
name: Feature request
about: Propose a new language feature, IR pass, PTX kernel, hardware target, or strata_torch op
title: "[feat]: "
labels: enhancement
assignees: ""
---

## Problem / Motivation
What workload, bottleneck, or language limitation does this address?

## Proposed Design
Describe the surface syntax (`.str`), type/memory-tier rules, IR invariants, or `strata_torch` API changes.

## Verification & Parity Plan
- Expected CPU golden-oracle tolerance (`f32 <= 1e-5`, `bf16 <= 1e-2`, autodiff finite-diff `<= 1e-4`)
- Target architectures (`sm_75`, `sm_80`, `sm_90`, `sm_90a`, `sm_100a`) and zero-spill expectations
- Benchmarks / baselines to compare against
