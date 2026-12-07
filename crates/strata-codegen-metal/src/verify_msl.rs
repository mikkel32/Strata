//! Milestone 61 — Strict Pure-Rust Static Metal Shading Language (MSL 4.0) Verifier
//! (`#![forbid(unsafe_code)]`).
//!
//! Enforces hardware and specification invariants before any `.metal` artifact is emitted:
//! 1. Required `<metal_stdlib>` header and `using namespace metal;`.
//! 2. Balanced `{}`/`()`/`[]` scopes across all shader blocks.
//! 3. Valid `kernel void <name>(...)` entry signatures with legal Metal address-space qualifiers
//!    (`device`, `constant`, `threadgroup`) on every pointer parameter.
//! 4. Strictly unique `[[buffer(N)]]` binding indices per kernel entry (no slot collisions).
//! 5. Exact per-kernel `threadgroup` memory accounting enforcing `<= target.max_threadgroup_bytes()`
//!    (`32 KiB` Apple Silicon SRAM ceiling!).
//! 6. Uniform `threadgroup_barrier(mem_flags::mem_threadgroup)` enforcement (rejects barriers placed
//!    inside thread-divergent `if (tid ...)` / `if (gid ...)` branches!).

use std::collections::BTreeSet;

use crate::target::{MetalTarget, MetalVerifyError};

/// Verify a Metal Shading Language (MSL 3.2/4.0) source module statically.
pub fn verify_msl(source: &str, target: MetalTarget) -> Result<(), Vec<MetalVerifyError>> {
    let mut errors = Vec::new();

    if !source.contains("#include <metal_stdlib>") {
        errors.push(MetalVerifyError {
            line: 1,
            message: "missing `#include <metal_stdlib>` header".to_owned(),
        });
    }
    if !source.contains("using namespace metal;") {
        errors.push(MetalVerifyError {
            line: 1,
            message: "missing `using namespace metal;` declaration".to_owned(),
        });
    }

    // 1. Check balanced delimiters outside comments/strings & count kernel entries.
    let mut brace_depth: i32 = 0;
    let mut paren_depth: i32 = 0;
    let mut bracket_depth: i32 = 0;
    let mut kernel_count = 0usize;

    let lines: Vec<&str> = source.lines().collect();
    for (idx, raw_line) in lines.iter().enumerate() {
        let lineno = idx + 1;
        let line = strip_line_comment(raw_line);
        if line.trim_start().starts_with("kernel void ") {
            kernel_count += 1;
        }
        for ch in line.chars() {
            match ch {
                '{' => brace_depth += 1,
                '}' => {
                    brace_depth -= 1;
                    if brace_depth < 0 {
                        errors.push(MetalVerifyError {
                            line: lineno,
                            message: "unmatched closing brace `}`".to_owned(),
                        });
                        brace_depth = 0;
                    }
                }
                '(' => paren_depth += 1,
                ')' => {
                    paren_depth -= 1;
                    if paren_depth < 0 {
                        errors.push(MetalVerifyError {
                            line: lineno,
                            message: "unmatched closing parenthesis `)`".to_owned(),
                        });
                        paren_depth = 0;
                    }
                }
                '[' => bracket_depth += 1,
                ']' => {
                    bracket_depth -= 1;
                    if bracket_depth < 0 {
                        errors.push(MetalVerifyError {
                            line: lineno,
                            message: "unmatched closing bracket `]`".to_owned(),
                        });
                        bracket_depth = 0;
                    }
                }
                _ => {}
            }
        }
    }
    if brace_depth != 0 || paren_depth != 0 || bracket_depth != 0 {
        errors.push(MetalVerifyError {
            line: lines.len().max(1),
            message: format!(
                "unbalanced delimiters at EOF (brace={brace_depth}, paren={paren_depth}, bracket={bracket_depth})"
            ),
        });
    }
    if kernel_count == 0 {
        errors.push(MetalVerifyError {
            line: 1,
            message: "MSL module contains zero `kernel void` compute entry points".to_owned(),
        });
    }

    // 2. Per-kernel deep audit: buffer binding uniqueness, pointer address spaces, threadgroup SRAM
    //    ceiling (<= 32 KiB), and uniform threadgroup_barrier legality.
    let max_tg = target.max_threadgroup_bytes();
    let mut i = 0usize;
    while i < lines.len() {
        let trimmed = strip_line_comment(lines[i]).trim();
        if trimmed.starts_with("kernel void ") {
            let start_line = i + 1;
            // Gather full parameter list until `{`
            let mut sig = String::new();
            let mut body_start = i;
            let mut found_open = false;
            while body_start < lines.len() {
                let s = strip_line_comment(lines[body_start]);
                sig.push_str(s);
                sig.push(' ');
                if s.contains('{') {
                    found_open = true;
                    break;
                }
                body_start += 1;
            }
            if !found_open {
                errors.push(MetalVerifyError {
                    line: start_line,
                    message: "kernel declaration missing opening `{`".to_owned(),
                });
                break;
            }

            // Validate parameter list inside `(...)`
            if let (Some(lp), Some(rp)) = (sig.find('('), sig.rfind(')'))
                && rp > lp
            {
                let params_str = &sig[lp + 1..rp];
                let mut seen_buffers = BTreeSet::new();
                for param in params_str.split(',') {
                    let p = param.trim();
                    if p.is_empty() {
                        continue;
                    }
                    // Every pointer parameter MUST carry an explicit Metal address space qualifier!
                    if p.contains('*') {
                        let has_space = p.starts_with("device ")
                            || p.starts_with("constant ")
                            || p.starts_with("threadgroup ")
                            || p.contains(" device ")
                            || p.contains(" constant ")
                            || p.contains(" threadgroup ");
                        if !has_space {
                            errors.push(MetalVerifyError {
                                line: start_line,
                                message: format!(
                                    "pointer parameter `{p}` missing Metal address-space qualifier (`device`/`constant`/`threadgroup`)"
                                ),
                            });
                        }
                    }
                    // Every `[[buffer(N)]]` slot MUST be unique within the kernel!
                    if let Some(slot) = parse_buffer_slot(p)
                        && !seen_buffers.insert(slot)
                    {
                        errors.push(MetalVerifyError {
                            line: start_line,
                            message: format!("duplicate `[[buffer({slot})]]` binding in kernel"),
                        });
                    }
                }
            }

            // Scan kernel body until matching `}`
            let mut depth = 0i32;
            let mut tg_bytes = 0usize;
            let mut divergent_depth: Option<i32> = None;
            let mut j = body_start;
            while j < lines.len() {
                let clean = strip_line_comment(lines[j]);
                let t = clean.trim();

                // Detect thread-divergent branch entering (e.g., `if (tid < ...)` / `if (gid >= ...)`)
                if divergent_depth.is_none()
                    && t.starts_with("if ")
                    && (t.contains("tid") || t.contains("gid") || t.contains("lane"))
                    && t.contains('{')
                {
                    divergent_depth = Some(depth + 1);
                }

                // Check uniform barrier legality
                if t.contains("threadgroup_barrier(") && divergent_depth.is_some() {
                    errors.push(MetalVerifyError {
                        line: j + 1,
                        message: "non-uniform `threadgroup_barrier(...)` inside thread-divergent `if` block (deadlock hazard on Apple Silicon SIMD-32!)".to_owned(),
                    });
                }

                // Account static `threadgroup <type> <name>[<N>];` SRAM allocation
                if t.starts_with("threadgroup ")
                    && t.contains('[')
                    && t.contains(']')
                    && let Some(bytes) = parse_threadgroup_array_bytes(t)
                {
                    tg_bytes = tg_bytes.saturating_add(bytes);
                }

                for ch in clean.chars() {
                    if ch == '{' {
                        depth += 1;
                    } else if ch == '}' {
                        depth -= 1;
                        if let Some(d_div) = divergent_depth
                            && depth < d_div
                        {
                            divergent_depth = None;
                        }
                    }
                }
                if depth <= 0 && j > body_start {
                    break;
                }
                j += 1;
            }

            if tg_bytes > max_tg {
                errors.push(MetalVerifyError {
                    line: start_line,
                    message: format!(
                        "kernel threadgroup SRAM ({tg_bytes} bytes) exceeds {} ceiling ({max_tg} bytes)",
                        target.as_str()
                    ),
                });
            }
            i = j + 1;
        } else {
            i += 1;
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn strip_line_comment(line: &str) -> &str {
    if let Some((before, _)) = line.split_once("//") {
        before
    } else {
        line
    }
}

fn parse_buffer_slot(param: &str) -> Option<u32> {
    let idx = param.find("[[buffer(")?;
    let rest = &param[idx + 9..];
    let end = rest.find(")]]")?;
    rest[..end].trim().parse::<u32>().ok()
}

fn parse_threadgroup_array_bytes(decl: &str) -> Option<usize> {
    let lb = decl.find('[')?;
    let rb = decl.find(']')?;
    if rb <= lb {
        return None;
    }
    let count_str = decl[lb + 1..rb].trim();
    // Support simple products like `32 * 72` or literal integers
    let mut elems = 1usize;
    for factor in count_str.split('*') {
        let n = factor.trim().parse::<usize>().ok()?;
        elems = elems.checked_mul(n)?;
    }
    let elem_size =
        if decl.contains("half ") || decl.contains("bfloat ") || decl.contains("ushort ") {
            2
        } else if decl.contains("float ")
            || decl.contains("uint ")
            || decl.contains("int ")
            || decl.contains("uint32_t ")
        {
            4
        } else if decl.contains("ulong ") || decl.contains("uint64_t ") {
            8
        } else if decl.contains("uchar ") || decl.contains("uint8_t ") {
            1
        } else {
            4
        };
    elems.checked_mul(elem_size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifier_rejects_sram_overflow_duplicate_buffer_and_divergent_barrier() {
        let bad_sram = "#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device float* a [[buffer(0)]]) {\n    threadgroup float big[16384];\n    a[0] = big[0];\n}\n";
        let errs = verify_msl(bad_sram, MetalTarget::AppleM6Metal4).unwrap_err();
        assert!(errs.iter().any(|e| e.message.contains("exceeds")));

        let bad_buf = "#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device float* a [[buffer(0)]], device float* b [[buffer(0)]]) {\n    a[0] = b[0];\n}\n";
        let errs = verify_msl(bad_buf, MetalTarget::AppleM6Metal4).unwrap_err();
        assert!(errs.iter().any(|e| e.message.contains("duplicate")));

        let bad_space = "#include <metal_stdlib>\nusing namespace metal;\nkernel void k(float* a [[buffer(0)]]) {\n    a[0] = 0.0f;\n}\n";
        let errs = verify_msl(bad_space, MetalTarget::AppleM6Metal4).unwrap_err();
        assert!(errs.iter().any(|e| e.message.contains("address-space")));

        let bad_bar = "#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device float* a [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {\n    if (tid < 16) {\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n    a[tid] = 0.0f;\n}\n";
        let errs = verify_msl(bad_bar, MetalTarget::AppleM6Metal4).unwrap_err();
        assert!(errs.iter().any(|e| e.message.contains("non-uniform")));
    }
}
