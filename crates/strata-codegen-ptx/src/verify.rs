use std::collections::{HashMap, HashSet};

use crate::target::{PtxTarget, PtxVerifyError};

/// Strict in-tree NVIDIA PTX 8.0+ structural verifier.
///
/// Validates header directives, target ISA legality, balanced braces, typed register bank
/// declarations, defined-before-use virtual register discipline, barrier placement (no
/// thread-divergent predicated `bar.sync`, proper `cp.async` commit/wait/barrier ordering
/// before `ld.shared`), and per-SM shared memory capacity bounds.
pub fn verify_ptx(ptx: &str, target: PtxTarget) -> Result<(), Vec<PtxVerifyError>> {
    let mut errors = Vec::new();
    let mut seen_version = false;
    let mut seen_target = false;
    let mut seen_addr_size = false;
    let mut entry_count = 0_usize;

    let mut brace_depth: i32 = 0;
    let mut in_entry = false;
    let mut declared_regs: HashMap<String, u32> = HashMap::new();
    let mut explicit_regs: HashSet<String> = HashSet::new();
    let mut defined_regs: HashSet<String> = HashSet::new();
    let mut shared_bytes: u64 = 0;
    let mut pending_cp_async = false;
    let mut pending_wait = false;
    let mut pending_barrier = false;

    for (idx, raw_line) in ptx.lines().enumerate() {
        let lineno = idx + 1;
        // Strip line comments (`// ...`)
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }

        // Check header directives before any entry block.
        if !in_entry && brace_depth == 0 {
            if let Some(ver) = line.strip_prefix(".version") {
                let v = ver.trim();
                let major: u32 = v
                    .split('.')
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                if major < 8 {
                    errors.push(PtxVerifyError {
                        line: lineno,
                        message: format!("PTX version `{v}` must be >= 8.0"),
                    });
                }
                seen_version = true;
                continue;
            }
            if let Some(tgt) = line.strip_prefix(".target") {
                let t = tgt.trim();
                if t != target.sm_str() {
                    errors.push(PtxVerifyError {
                        line: lineno,
                        message: format!(
                            "PTX .target `{t}` disagrees with requested `{}`",
                            target.sm_str()
                        ),
                    });
                }
                seen_target = true;
                continue;
            }
            if let Some(bits) = line.strip_prefix(".address_size") {
                if bits.trim() != "64" {
                    errors.push(PtxVerifyError {
                        line: lineno,
                        message: format!("expected `.address_size 64`, found `{}`", bits.trim()),
                    });
                }
                seen_addr_size = true;
                continue;
            }
            if line.contains(".entry ") {
                entry_count += 1;
            }
        }

        // Track braces.
        for ch in line.chars() {
            if ch == '{' {
                brace_depth += 1;
                if brace_depth == 1 {
                    in_entry = true;
                    declared_regs.clear();
                    explicit_regs.clear();
                    defined_regs.clear();
                    shared_bytes = 0;
                    pending_cp_async = false;
                    pending_wait = false;
                    pending_barrier = false;
                }
            } else if ch == '}' {
                brace_depth -= 1;
                if brace_depth < 0 {
                    errors.push(PtxVerifyError {
                        line: lineno,
                        message: "unmatched closing brace `}`".to_owned(),
                    });
                } else if brace_depth == 0 && in_entry {
                    if shared_bytes > target.max_sram_per_sm_bytes() {
                        errors.push(PtxVerifyError {
                            line: lineno,
                            message: format!(
                                "shared memory ({shared_bytes} B) exceeds {} limit ({} B)",
                                target.sm_str(),
                                target.max_sram_per_sm_bytes()
                            ),
                        });
                    }
                    in_entry = false;
                }
            }
        }

        if !in_entry {
            continue;
        }

        // Parse register declarations: `.reg .u32 %r<32>;` or `.reg .pred %p0;`
        if line.starts_with(".reg ") {
            parse_reg_decl(
                line,
                lineno,
                &mut declared_regs,
                &mut explicit_regs,
                &mut errors,
            );
            continue;
        }

        // Parse shared memory allocations: `.shared .align 16 .b8 smem_a[2048];`
        if line.starts_with(".shared ") {
            if let Some(bytes) = parse_shared_bytes(line) {
                shared_bytes = shared_bytes.saturating_add(bytes);
            } else {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: format!("malformed `.shared` declaration: `{line}`"),
                });
            }
            continue;
        }

        // Skip labels, bare braces, and directives.
        if line == "{" || line == "}" || line.ends_with(':') || line.starts_with('.') {
            continue;
        }

        // Strip optional guard predicate `@%p0` / `@!%p0`
        let mut is_predicated = false;
        let mut body = line;
        if let Some(rest) = body.strip_prefix('@') {
            is_predicated = true;
            let mut parts = rest.splitn(2, char::is_whitespace);
            let pred_raw = parts.next().unwrap_or("").trim_start_matches('!');
            check_reg_use(
                pred_raw,
                lineno,
                &declared_regs,
                &explicit_regs,
                &defined_regs,
                &mut errors,
            );
            body = parts.next().unwrap_or("").trim();
        }

        let stmt = body.trim_end_matches(';').trim();
        if stmt.is_empty() {
            continue;
        }

        let mut tokens = stmt.splitn(2, char::is_whitespace);
        let opcode = tokens.next().unwrap_or("");
        let operands_str = tokens.next().unwrap_or("").trim();

        // Target ISA & async barrier sequencing invariants.
        if opcode.starts_with("cp.async.ca.shared.global") {
            if !target.supports_cp_async() {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: format!(
                        "`cp.async` is illegal on target `{}` (requires sm_80+)",
                        target.sm_str()
                    ),
                });
            }
            pending_cp_async = true;
            pending_wait = true;
            pending_barrier = true;
        } else if opcode == "cp.async.commit_group" {
            if !target.supports_cp_async() {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: format!("`cp.async.commit_group` illegal on `{}`", target.sm_str()),
                });
            }
            pending_cp_async = false;
        } else if opcode == "cp.async.wait_group" {
            if pending_cp_async {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: "`cp.async.wait_group` issued before `cp.async.commit_group`"
                        .to_owned(),
                });
            }
            pending_wait = false;
        } else if opcode == "bar.sync" {
            if is_predicated {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: "predicated `bar.sync` can deadlock threads in a CTA".to_owned(),
                });
            }
            if pending_cp_async || pending_wait {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: "`bar.sync` reached with uncommitted/unawaited `cp.async` group"
                        .to_owned(),
                });
            }
            pending_barrier = false;
        } else if opcode.starts_with("ld.shared")
            && (pending_cp_async || pending_wait || pending_barrier)
        {
            errors.push(PtxVerifyError {
                line: lineno,
                message: "`ld.shared` reads SRAM before `cp.async.commit_group` + `wait_group` + `bar.sync`"
                    .to_owned(),
            });
        } else if opcode.contains(".bf16") && !target.supports_cp_async() {
            errors.push(PtxVerifyError {
                line: lineno,
                message: format!(
                    "native `.bf16` instruction illegal on `{}`",
                    target.sm_str()
                ),
            });
        }

        // Virtual register declaration + def-before-use verification.
        if !operands_str.is_empty() {
            let operands: Vec<&str> = operands_str.split(',').map(str::trim).collect();
            let has_dest = !opcode.starts_with("st.")
                && !opcode.starts_with("bra")
                && !opcode.starts_with("bar.")
                && !opcode.starts_with("cp.async")
                && opcode != "ret";

            let src_start = if has_dest { 1 } else { 0 };
            for &op_tok in operands.iter().skip(src_start) {
                for reg in extract_registers(op_tok) {
                    check_reg_use(
                        reg,
                        lineno,
                        &declared_regs,
                        &explicit_regs,
                        &defined_regs,
                        &mut errors,
                    );
                }
            }
            if has_dest && let Some(&dst_tok) = operands.first() {
                for reg in extract_registers(dst_tok) {
                    if !is_declared_reg(reg, &declared_regs, &explicit_regs) {
                        errors.push(PtxVerifyError {
                            line: lineno,
                            message: format!("undeclared destination register `{reg}`"),
                        });
                    } else {
                        defined_regs.insert(reg.to_owned());
                    }
                }
            }
        }
    }

    if !seen_version {
        errors.push(PtxVerifyError {
            line: 1,
            message: "missing `.version` header directive".to_owned(),
        });
    }
    if !seen_target {
        errors.push(PtxVerifyError {
            line: 1,
            message: "missing `.target` header directive".to_owned(),
        });
    }
    if !seen_addr_size {
        errors.push(PtxVerifyError {
            line: 1,
            message: "missing `.address_size 64` header directive".to_owned(),
        });
    }
    if entry_count == 0 {
        errors.push(PtxVerifyError {
            line: 1,
            message: "PTX module contains no `.entry` kernel".to_owned(),
        });
    }
    if brace_depth != 0 {
        errors.push(PtxVerifyError {
            line: ptx.lines().count().max(1),
            message: format!("unbalanced braces at end of PTX module (depth={brace_depth})"),
        });
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn parse_reg_decl(
    line: &str,
    lineno: usize,
    banks: &mut HashMap<String, u32>,
    explicit: &mut HashSet<String>,
    errors: &mut Vec<PtxVerifyError>,
) {
    let trimmed = line.trim_end_matches(';').trim();
    let Some(name_part) = trimmed.split_whitespace().last() else {
        errors.push(PtxVerifyError {
            line: lineno,
            message: format!("malformed `.reg` declaration `{line}`"),
        });
        return;
    };
    if let Some((prefix, rest)) = name_part.split_once('<')
        && let Some(count_str) = rest.strip_suffix('>')
        && let Ok(count) = count_str.parse::<u32>()
    {
        banks.insert(prefix.to_owned(), count);
    } else if name_part.starts_with('%') {
        explicit.insert(name_part.to_owned());
    } else {
        errors.push(PtxVerifyError {
            line: lineno,
            message: format!("invalid register name `{name_part}` in `.reg`"),
        });
    }
}

fn parse_shared_bytes(line: &str) -> Option<u64> {
    let trimmed = line.trim_end_matches(';');
    let elem_bytes: u64 = if trimmed.contains(" .b8 ") || trimmed.contains(" .u8 ") {
        1
    } else if trimmed.contains(" .b16 ") || trimmed.contains(" .u16 ") {
        2
    } else if trimmed.contains(" .f32 ") || trimmed.contains(" .u32 ") || trimmed.contains(" .b32 ")
    {
        4
    } else if trimmed.contains(" .u64 ") || trimmed.contains(" .f64 ") {
        8
    } else {
        return None;
    };
    let open = trimmed.find('[')?;
    let close = trimmed.find(']')?;
    let count: u64 = trimmed[open + 1..close].trim().parse().ok()?;
    Some(elem_bytes.saturating_mul(count))
}

fn extract_registers(tok: &str) -> Vec<&str> {
    let mut regs = Vec::new();
    let bytes = tok.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
            {
                i += 1;
            }
            if i > start + 1 {
                regs.push(&tok[start..i]);
            }
        } else {
            i += 1;
        }
    }
    regs
}

fn is_special_ptx_reg(reg: &str) -> bool {
    matches!(
        reg,
        "%tid.x"
            | "%tid.y"
            | "%tid.z"
            | "%ntid.x"
            | "%ntid.y"
            | "%ntid.z"
            | "%ctaid.x"
            | "%ctaid.y"
            | "%ctaid.z"
            | "%nctaid.x"
            | "%nctaid.y"
            | "%nctaid.z"
            | "%laneid"
            | "%warpid"
            | "%nwarpid"
            | "%smid"
            | "%clock"
            | "%clock64"
    )
}

fn is_declared_reg(reg: &str, banks: &HashMap<String, u32>, explicit: &HashSet<String>) -> bool {
    if is_special_ptx_reg(reg) || explicit.contains(reg) {
        return true;
    }
    // Check `%prefix<N>` bank: split trailing digits from prefix.
    let digit_start = reg
        .rfind(|c: char| !c.is_ascii_digit())
        .map_or(reg.len(), |pos| pos + 1);
    if digit_start < reg.len()
        && let Ok(idx) = reg[digit_start..].parse::<u32>()
        && let Some(&limit) = banks.get(&reg[..digit_start])
    {
        return idx < limit;
    }
    false
}

fn check_reg_use(
    reg: &str,
    lineno: usize,
    banks: &HashMap<String, u32>,
    explicit: &HashSet<String>,
    defined: &HashSet<String>,
    errors: &mut Vec<PtxVerifyError>,
) {
    if is_special_ptx_reg(reg) {
        return;
    }
    if !is_declared_reg(reg, banks, explicit) {
        errors.push(PtxVerifyError {
            line: lineno,
            message: format!("use of undeclared virtual register `{reg}`"),
        });
        return;
    }
    if !defined.contains(reg) {
        errors.push(PtxVerifyError {
            line: lineno,
            message: format!(
                "use of undefined virtual register `{reg}` (def-before-use violation)"
            ),
        });
    }
}
