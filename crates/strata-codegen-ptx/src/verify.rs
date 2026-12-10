use std::collections::{HashMap, HashSet};

use crate::target::{PtxTarget, PtxVerifyError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RegType {
    Pred,
    U16,
    B16,
    U32,
    S32,
    B32,
    U64,
    F32,
    F64,
}

impl RegType {
    fn from_ptx(ty: &str) -> Option<Self> {
        match ty {
            ".pred" => Some(Self::Pred),
            ".u16" => Some(Self::U16),
            ".b16" | ".f16" | ".bf16" => Some(Self::B16),
            ".u32" => Some(Self::U32),
            ".s32" => Some(Self::S32),
            ".b32" | ".f16x2" | ".bf16x2" => Some(Self::B32),
            ".u64" | ".b64" | ".s64" => Some(Self::U64),
            ".f32" => Some(Self::F32),
            ".f64" => Some(Self::F64),
            _ => None,
        }
    }

    const fn is_b32_compatible(self) -> bool {
        matches!(self, Self::B32 | Self::U32 | Self::S32)
    }
}

#[derive(Debug, Clone, Copy)]
struct RegBank {
    count: u32,
    ty: RegType,
}

/// Strict in-tree NVIDIA PTX 8.0+ structural verifier.
///
/// Validates header directives, target ISA legality, balanced braces, typed register bank
/// declarations, defined-before-use virtual register discipline, vectorized `{...}` operands,
/// strict Tensor Core `mma.sync` `.aligned`/shape/operand-count/register-type/SM legality,
/// barrier placement (no thread-divergent predicated `bar.sync`, proper `cp.async`
/// commit/wait/barrier ordering before `ld.shared`), and per-SM shared memory capacity bounds.
pub fn verify_ptx(ptx: &str, target: PtxTarget) -> Result<(), Vec<PtxVerifyError>> {
    let mut errors = Vec::new();
    let mut seen_version = false;
    let mut seen_target = false;
    let mut seen_addr_size = false;
    let mut entry_count = 0_usize;

    let mut brace_depth: i32 = 0;
    let mut in_entry = false;
    let mut declared_regs: HashMap<String, RegBank> = HashMap::new();
    let mut explicit_regs: HashMap<String, RegType> = HashMap::new();
    let mut defined_regs: HashSet<String> = HashSet::new();
    let mut shared_bytes: u64 = 0;
    let mut pending_cp_async = false;
    let mut pending_wait = false;
    let mut wgmma_fenced = false;
    let mut pending_wgmma_commit = false;
    let mut pending_wgmma_wait = false;
    let mut tmem_allocated = false;

    for (idx, raw_line) in ptx.lines().enumerate() {
        let lineno = idx + 1;
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }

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

        // Track block-level entry braces (`{` / `}` or `.entry ... {`),
        // without confusing inline vector operand braces like `{%r0, %r1, %r2, %r3}`.
        if line == "{" || (!in_entry && brace_depth == 0 && line.ends_with('{')) {
            brace_depth += 1;
            if brace_depth == 1 {
                in_entry = true;
                declared_regs.clear();
                explicit_regs.clear();
                defined_regs.clear();
                shared_bytes = 0;
                pending_cp_async = false;
                pending_wait = false;
                wgmma_fenced = false;
                pending_wgmma_commit = false;
                pending_wgmma_wait = false;
                tmem_allocated = false;
            }
            continue;
        }
        if line == "}" {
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
                if tmem_allocated {
                    errors.push(PtxVerifyError {
                        line: lineno,
                        message: "leaked Blackwell TMEM allocation: `tcgen05.alloc` without matching `tcgen05.dealloc` before kernel exit".to_owned(),
                    });
                }
                if pending_wgmma_commit || pending_wgmma_wait {
                    errors.push(PtxVerifyError {
                        line: lineno,
                        message: "uncommitted or unawaited `wgmma.mma_async` group at kernel exit"
                            .to_owned(),
                    });
                }
                in_entry = false;
            }
            continue;
        }

        if !in_entry {
            continue;
        }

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

        if line.ends_with(':') || line.starts_with('.') {
            continue;
        }

        // Verify inline operand braces are balanced on this instruction line.
        let open_b = line.bytes().filter(|&b| b == b'{').count();
        let close_b = line.bytes().filter(|&b| b == b'}').count();
        if open_b != close_b {
            errors.push(PtxVerifyError {
                line: lineno,
                message: format!("unbalanced vector operand braces in `{line}`"),
            });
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
        if opcode.starts_with("cp.async.ca.shared.global")
            || opcode.starts_with("cp.async.cg.shared.global")
        {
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
        } else if opcode == "cp.async.commit_group" {
            if !target.supports_cp_async() {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: format!("`cp.async.commit_group` illegal on `{}`", target.sm_str()),
                });
            }
            pending_cp_async = false;
        } else if opcode == "cp.async.wait_group" || opcode == "cp.async.wait_all" {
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
        } else if opcode.starts_with("ld.shared") && pending_cp_async {
            errors.push(PtxVerifyError {
                line: lineno,
                message: "`ld.shared` reads SRAM while an uncommitted `cp.async` group is pending"
                    .to_owned(),
            });
        } else if opcode.starts_with("cp.async.bulk.tensor") {
            if !target.supports_wgmma_tma() {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: format!(
                        "TMA `{opcode}` requires Hopper `sm_90a`+ (illegal on `{}`)",
                        target.sm_str()
                    ),
                });
            }
        } else if opcode.starts_with("wgmma.") {
            if !target.supports_wgmma_tma() {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: format!(
                        "`{opcode}` requires Hopper `sm_90a`+ (illegal on `{}`)",
                        target.sm_str()
                    ),
                });
            }
            if is_predicated {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: format!("predicated `{opcode}` is illegal across warpgroup"),
                });
            }
            if opcode == "wgmma.fence.sync.aligned" {
                wgmma_fenced = true;
            } else if opcode.starts_with("wgmma.mma_async") {
                if !wgmma_fenced {
                    errors.push(PtxVerifyError {
                        line: lineno,
                        message:
                            "`wgmma.mma_async` issued without preceding `wgmma.fence.sync.aligned`"
                                .to_owned(),
                    });
                }
                pending_wgmma_commit = true;
                pending_wgmma_wait = true;
            } else if opcode == "wgmma.commit_group.sync.aligned" {
                pending_wgmma_commit = false;
            } else if opcode == "wgmma.wait_group.sync.aligned" {
                if pending_wgmma_commit {
                    errors.push(PtxVerifyError {
                        line: lineno,
                        message: "`wgmma.wait_group` issued before `wgmma.commit_group`".to_owned(),
                    });
                }
                pending_wgmma_wait = false;
            }
        } else if opcode.starts_with("tcgen05.") {
            if !target.supports_tcgen05_tmem() {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: format!(
                        "Blackwell 5th-gen Tensor Core `{opcode}` requires `sm_100a` (illegal on `{}`)",
                        target.sm_str()
                    ),
                });
            }
            if is_predicated {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: format!("predicated `{opcode}` is illegal"),
                });
            }
            if opcode.starts_with("tcgen05.alloc") {
                tmem_allocated = true;
            } else if opcode.starts_with("tcgen05.dealloc") {
                if !tmem_allocated {
                    errors.push(PtxVerifyError {
                        line: lineno,
                        message: "`tcgen05.dealloc` issued with no active `tcgen05.alloc`"
                            .to_owned(),
                    });
                }
                tmem_allocated = false;
            } else if (opcode.starts_with("tcgen05.mma") || opcode.starts_with("tcgen05.ld"))
                && !tmem_allocated
            {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: format!("`{opcode}` requires prior `tcgen05.alloc` TMEM allocation"),
                });
            }
        } else if opcode.starts_with("griddepcontrol.") {
            if !target.supports_pdl() {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: format!(
                        "`{opcode}` (Programmatic Dependent Launch) requires sm_90+ (not `{}`)",
                        target.sm_str()
                    ),
                });
            }
            if opcode != "griddepcontrol.launch_dependents" && opcode != "griddepcontrol.wait" {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: format!("unknown `griddepcontrol` modifier `{opcode}`"),
                });
            }
        } else if opcode.contains(".bf16") && !target.supports_cp_async() {
            errors.push(PtxVerifyError {
                line: lineno,
                message: format!(
                    "native `.bf16` instruction illegal on `{}`",
                    target.sm_str()
                ),
            });
        }

        // Strict Tensor Core `mma.sync` and `ldmatrix.sync` validation.
        let operands = split_top_level_operands(operands_str);
        if opcode.starts_with("mma.sync") {
            verify_mma_instruction(
                opcode,
                &operands,
                is_predicated,
                target,
                lineno,
                &declared_regs,
                &explicit_regs,
                &mut errors,
            );
        } else if opcode.starts_with("ldmatrix.sync") {
            if !opcode.starts_with("ldmatrix.sync.aligned.") {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: format!("`{opcode}` must specify `.aligned` modifier"),
                });
            }
            if is_predicated {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: "predicated `ldmatrix.sync` is illegal".to_owned(),
                });
            }
            let expected_n = if opcode.contains(".x4.") {
                4_usize
            } else if opcode.contains(".x2.") {
                2
            } else {
                1
            };
            if let Some(&dst) = operands.first() {
                let regs = extract_registers(dst);
                if !(dst.starts_with('{') && dst.ends_with('}')) || regs.len() != expected_n {
                    errors.push(PtxVerifyError {
                        line: lineno,
                        message: format!(
                            "`{opcode}` expects `{{{expected_n} regs}}` destination, found `{dst}`"
                        ),
                    });
                }
            }
        }

        // Strict `.v2` / `.v4` vectorized load/store operand arity check.
        if (opcode.starts_with("ld.") || opcode.starts_with("st."))
            && (opcode.contains(".v4.") || opcode.contains(".v2."))
        {
            let expected_elems = if opcode.contains(".v4.") { 4 } else { 2 };
            let vec_operand = if opcode.starts_with("ld.") {
                operands.first().copied()
            } else {
                operands.get(1).copied()
            };
            if let Some(vo) = vec_operand {
                let regs = extract_registers(vo);
                if !(vo.starts_with('{') && vo.ends_with('}')) || regs.len() != expected_elems {
                    errors.push(PtxVerifyError {
                        line: lineno,
                        message: format!(
                            "vector instruction `{opcode}` requires `{{{expected_elems} regs}}`, found `{vo}`"
                        ),
                    });
                }
            }
        }

        // Virtual register declaration + def-before-use verification.
        if !operands.is_empty() {
            let has_dest = !opcode.starts_with("st.")
                && !opcode.starts_with("red.")
                && !opcode.starts_with("bra")
                && !opcode.starts_with("bar.")
                && !opcode.starts_with("cp.async")
                && !opcode.starts_with("membar")
                && !opcode.starts_with("fence.")
                && !opcode.starts_with("mbarrier.init")
                && !opcode.starts_with("wgmma.fence")
                && !opcode.starts_with("wgmma.commit_group")
                && !opcode.starts_with("wgmma.wait_group")
                && !opcode.starts_with("tcgen05.alloc")
                && !opcode.starts_with("tcgen05.mma")
                && !opcode.starts_with("tcgen05.commit")
                && !opcode.starts_with("tcgen05.dealloc")
                && !opcode.starts_with("tcgen05.wait")
                && !opcode.starts_with("griddepcontrol.")
                && opcode != "ret";

            let src_start = if has_dest { 1 } else { 0 };
            for &op_tok in operands.iter().skip(src_start) {
                for reg in extract_registers(op_tok) {
                    if is_special_ptx_reg(reg) && !opcode.starts_with("mov.") {
                        errors.push(PtxVerifyError {
                            line: lineno,
                            message: format!(
                                "special register `{reg}` is only legal in `mov.*` (not `{opcode}`)"
                            ),
                        });
                    }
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
                    if lookup_reg_type(reg, &declared_regs, &explicit_regs).is_none() {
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

#[allow(clippy::too_many_arguments)]
fn verify_mma_instruction(
    opcode: &str,
    operands: &[&str],
    is_predicated: bool,
    target: PtxTarget,
    lineno: usize,
    banks: &HashMap<String, RegBank>,
    explicit: &HashMap<String, RegType>,
    errors: &mut Vec<PtxVerifyError>,
) {
    if is_predicated {
        errors.push(PtxVerifyError {
            line: lineno,
            message: "predicated `mma.sync` is illegal (all 32 warp lanes must execute uniformly)"
                .to_owned(),
        });
    }
    if !opcode.starts_with("mma.sync.aligned.") {
        errors.push(PtxVerifyError {
            line: lineno,
            message: format!("`{opcode}` must specify `.aligned` modifier per PTX 8.0+"),
        });
        return;
    }

    let (exp_d, exp_a, exp_b, exp_c, is_block_scaled_fp4) = match opcode {
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32" => {
            (4_usize, 2_usize, 1_usize, 4_usize, false)
        }
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
        | "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" => {
            if !target.supports_cp_async() {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: format!(
                        "`{opcode}` requires sm_80+ (illegal on `{}`)",
                        target.sm_str()
                    ),
                });
            }
            (4, 4, 2, 4, false)
        }
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"
        | "mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32"
        | "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e5m2.f32"
        | "mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32" => {
            if !target.supports_fp8_mma() {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: format!(
                        "FP8 Tensor Core `{opcode}` requires sm_89+ (illegal on `{}`)",
                        target.sm_str()
                    ),
                });
            }
            (4, 4, 2, 4, false)
        }
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3"
        | "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0"
        | "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0" =>
        {
            if !target.supports_sm120_fp4_mma() {
                errors.push(PtxVerifyError {
                    line: lineno,
                    message: format!(
                        "Blackwell block-scaled FP4 Tensor Core `{opcode}` requires `sm_120a` or `sm_100a` (illegal on `{}`)",
                        target.sm_str()
                    ),
                });
            }
            (4, 4, 2, 4, true)
        }
        other => {
            errors.push(PtxVerifyError {
                line: lineno,
                message: format!("unsupported or malformed Tensor Core shape `{other}`"),
            });
            return;
        }
    };

    let expected_operands = if is_block_scaled_fp4 { 8 } else { 4 };
    if operands.len() != expected_operands {
        errors.push(PtxVerifyError {
            line: lineno,
            message: format!(
                "`{opcode}` requires {expected_operands} operand groups, found {}",
                operands.len()
            ),
        });
        return;
    }

    let expected_counts = [
        ("D", exp_d, true),
        ("A", exp_a, false),
        ("B", exp_b, false),
        ("C", exp_c, true),
    ];
    for ((role, exp_n, want_f32), &tok) in expected_counts.iter().zip(operands.iter().take(4)) {
        if !(tok.starts_with('{') && tok.ends_with('}')) {
            errors.push(PtxVerifyError {
                line: lineno,
                message: format!("`{opcode}` {role} operand must be brace-enclosed, found `{tok}`"),
            });
            continue;
        }
        let regs = extract_registers(tok);
        if regs.len() != *exp_n {
            errors.push(PtxVerifyError {
                line: lineno,
                message: format!(
                    "`{opcode}` {role} operand expects {exp_n} register(s), found {}",
                    regs.len()
                ),
            });
        }
        for reg in regs {
            if let Some(rty) = lookup_reg_type(reg, banks, explicit) {
                let ty_ok = if *want_f32 {
                    rty == RegType::F32
                } else {
                    rty.is_b32_compatible()
                };
                if !ty_ok {
                    let expected_desc = if *want_f32 { ".f32" } else { ".b32/.u32" };
                    errors.push(PtxVerifyError {
                        line: lineno,
                        message: format!(
                            "`{opcode}` {role} register `{reg}` has incompatible type `{rty:?}` (expected {expected_desc})"
                        ),
                    });
                }
            }
        }
    }
}

fn split_top_level_operands(s: &str) -> Vec<&str> {
    if s.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut depth = 0_i32;
    let mut start = 0_usize;
    for (idx, b) in s.bytes().enumerate() {
        match b {
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth -= 1,
            b',' if depth == 0 => {
                let piece = s[start..idx].trim();
                if !piece.is_empty() {
                    out.push(piece);
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

fn parse_reg_decl(
    line: &str,
    lineno: usize,
    banks: &mut HashMap<String, RegBank>,
    explicit: &mut HashMap<String, RegType>,
    errors: &mut Vec<PtxVerifyError>,
) {
    let trimmed = line.trim_end_matches(';').trim();
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    if parts.len() < 3 {
        errors.push(PtxVerifyError {
            line: lineno,
            message: format!("malformed `.reg` declaration `{line}`"),
        });
        return;
    }
    let Some(reg_ty) = RegType::from_ptx(parts[1]) else {
        errors.push(PtxVerifyError {
            line: lineno,
            message: format!("unknown `.reg` type `{}` in `{line}`", parts[1]),
        });
        return;
    };
    let name_part = parts[parts.len() - 1];
    if let Some((prefix, rest)) = name_part.split_once('<')
        && let Some(count_str) = rest.strip_suffix('>')
        && let Ok(count) = count_str.parse::<u32>()
    {
        banks.insert(prefix.to_owned(), RegBank { count, ty: reg_ty });
    } else if name_part.starts_with('%') {
        explicit.insert(name_part.to_owned(), reg_ty);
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
    } else if trimmed.contains(" .u64 ") || trimmed.contains(" .f64 ") || trimmed.contains(" .b64 ")
    {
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

fn lookup_reg_type(
    reg: &str,
    banks: &HashMap<String, RegBank>,
    explicit: &HashMap<String, RegType>,
) -> Option<RegType> {
    if is_special_ptx_reg(reg) {
        return Some(RegType::U32);
    }
    if let Some(&ty) = explicit.get(reg) {
        return Some(ty);
    }
    let digit_start = reg
        .rfind(|c: char| !c.is_ascii_digit())
        .map_or(reg.len(), |pos| pos + 1);
    if digit_start < reg.len()
        && let Ok(idx) = reg[digit_start..].parse::<u32>()
        && let Some(bank) = banks.get(&reg[..digit_start])
        && idx < bank.count
    {
        return Some(bank.ty);
    }
    None
}

fn check_reg_use(
    reg: &str,
    lineno: usize,
    banks: &HashMap<String, RegBank>,
    explicit: &HashMap<String, RegType>,
    defined: &HashSet<String>,
    errors: &mut Vec<PtxVerifyError>,
) {
    if is_special_ptx_reg(reg) {
        return;
    }
    if lookup_reg_type(reg, banks, explicit).is_none() {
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
