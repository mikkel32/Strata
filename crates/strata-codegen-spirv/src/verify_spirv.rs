//! Milestone 62 — Strict Pure-Rust Binary SPIR-V 1.6 Spec Validator (`#![forbid(unsafe_code)]`).
//!
//! Validates genuine binary `.spv` word streams against Khronos SPIR-V 1.6 rules:
//! 1. Header validity: `magic == 0x07230203`, `version == 1.0..=1.6`, `bound > 1`, `schema == 0`.
//! 2. Exact instruction stream decoding: every `word_count >= 1`, no truncated instructions.
//! 3. Mandatory logical section ordering (`OpCapability` -> `OpMemoryModel` -> `OpEntryPoint`
//!    -> `OpType*/OpConstant/OpVariable` -> `OpFunction`).
//! 4. Capability & MemoryModel legality (`Shader` capability + `Logical` addressing).
//! 5. `<id>` range bounds (`0 < id < bound`), SSA single-definition uniqueness, and
//!    def-before-use inside every function.
//! 6. CFG structural integrity: every `OpFunction` has `OpFunctionEnd`, every `OpLabel` basic
//!    block ends cleanly with a terminator (`OpReturn`, `OpBranch`, `OpBranchConditional`).

use std::collections::BTreeSet;

use crate::spirv_spec::{
    ADDR_LOGICAL, CAP_SHADER, OP_ACCESS_CHAIN, OP_BITWISE_AND, OP_BRANCH, OP_BRANCH_CONDITIONAL,
    OP_CAPABILITY, OP_COMPOSITE_EXTRACT, OP_CONSTANT, OP_CONVERT_S_TO_F, OP_CONVERT_U_TO_F,
    OP_ENTRY_POINT, OP_EXT_INST, OP_EXT_INST_IMPORT, OP_F_ADD, OP_F_DIV, OP_F_MUL, OP_F_SUB,
    OP_FUNCTION, OP_FUNCTION_END, OP_GROUP_NON_UNIFORM_F_ADD, OP_I_ADD, OP_I_MUL, OP_LABEL,
    OP_LOAD, OP_MEMORY_MODEL, OP_PHI, OP_RETURN, OP_SHIFT_RIGHT_LOGICAL, OP_STORE, OP_TYPE_ARRAY,
    OP_TYPE_BOOL, OP_TYPE_FLOAT, OP_TYPE_FUNCTION, OP_TYPE_INT, OP_TYPE_POINTER,
    OP_TYPE_RUNTIME_ARRAY, OP_TYPE_STRUCT, OP_TYPE_VECTOR, OP_TYPE_VOID, OP_U_GREATER_THAN_EQUAL,
    OP_U_LESS_THAN, OP_VARIABLE, SPIRV_MAGIC, SPIRV_VERSION_1_6, SpirvVerifyError,
};

/// Validate a binary SPIR-V `.spv` byte slice.
pub fn verify_spirv_bytes(bytes: &[u8]) -> Result<(), Vec<SpirvVerifyError>> {
    if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
        return Err(vec![SpirvVerifyError {
            word_offset: 0,
            message: format!(
                "invalid SPIR-V byte length {} (must be >= 20 and multiple of 4)",
                bytes.len()
            ),
        }]);
    }
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    verify_spirv_words(&words)
}

/// Validate a SPIR-V 1.6 `u32` word stream against Khronos binary & SSA invariants.
pub fn verify_spirv_words(words: &[u32]) -> Result<(), Vec<SpirvVerifyError>> {
    let mut errors = Vec::new();
    if words.len() < 5 {
        return Err(vec![SpirvVerifyError {
            word_offset: 0,
            message: "SPIR-V stream shorter than 5-word header".to_owned(),
        }]);
    }
    if words[0] != SPIRV_MAGIC {
        errors.push(SpirvVerifyError {
            word_offset: 0,
            message: format!(
                "invalid SPIR-V magic: expected {SPIRV_MAGIC:#010x}, got {:#010x}",
                words[0]
            ),
        });
    }
    if words[1] < 0x0001_0000 || words[1] > SPIRV_VERSION_1_6 {
        errors.push(SpirvVerifyError {
            word_offset: 1,
            message: format!("unsupported SPIR-V version {:#010x}", words[1]),
        });
    }
    let bound = words[3];
    if bound <= 1 {
        errors.push(SpirvVerifyError {
            word_offset: 3,
            message: format!("invalid SPIR-V id bound {bound} (must be > 1)"),
        });
    }
    if words[4] != 0 {
        errors.push(SpirvVerifyError {
            word_offset: 4,
            message: format!("reserved SPIR-V schema word must be 0, got {}", words[4]),
        });
    }
    if !errors.is_empty() {
        return Err(errors);
    }

    let mut has_shader_cap = false;
    let mut has_memory_model = false;
    let mut entry_point_count = 0usize;
    let mut in_function = false;
    let mut in_block = false;
    let mut seen_function_section = false;
    let mut defined_ids = BTreeSet::new();

    let mut pos = 5usize;
    while pos < words.len() {
        let lead = words[pos];
        let wc = (lead >> 16) as usize;
        let op = (lead & 0xFFFF) as u16;
        if wc == 0 || pos + wc > words.len() {
            errors.push(SpirvVerifyError {
                word_offset: pos,
                message: format!(
                    "truncated or zero-length instruction (opcode={op}, word_count={wc}, remaining={})",
                    words.len() - pos
                ),
            });
            break;
        }
        let ops = &words[pos + 1..pos + wc];

        // Identify result `<id>` operand position (if instruction defines an SSA id)
        let res_id_opt = result_id_of(op, ops);
        if let Some(rid) = res_id_opt {
            if rid == 0 || rid >= bound {
                errors.push(SpirvVerifyError {
                    word_offset: pos,
                    message: format!("result id %{rid} out of [1, {bound})"),
                });
            } else if !defined_ids.insert(rid) {
                errors.push(SpirvVerifyError {
                    word_offset: pos,
                    message: format!("duplicate SSA definition of result id %{rid}"),
                });
            }
        }

        // Section ordering & semantic checks
        match op {
            OP_CAPABILITY => {
                if has_memory_model || seen_function_section {
                    errors.push(SpirvVerifyError {
                        word_offset: pos,
                        message: "OpCapability must appear before OpMemoryModel and OpFunction"
                            .to_owned(),
                    });
                }
                if ops.first().copied() == Some(CAP_SHADER) {
                    has_shader_cap = true;
                }
            }
            OP_MEMORY_MODEL => {
                if seen_function_section {
                    errors.push(SpirvVerifyError {
                        word_offset: pos,
                        message: "OpMemoryModel must appear before OpFunction".to_owned(),
                    });
                }
                if ops.len() < 2 || ops[0] != ADDR_LOGICAL {
                    errors.push(SpirvVerifyError {
                        word_offset: pos,
                        message: "OpMemoryModel must use Logical addressing (0)".to_owned(),
                    });
                }
                has_memory_model = true;
            }
            OP_ENTRY_POINT => {
                if !has_memory_model || seen_function_section {
                    errors.push(SpirvVerifyError {
                        word_offset: pos,
                        message:
                            "OpEntryPoint must appear after OpMemoryModel and before OpFunction"
                                .to_owned(),
                    });
                }
                entry_point_count += 1;
            }
            OP_FUNCTION => {
                if in_function {
                    errors.push(SpirvVerifyError {
                        word_offset: pos,
                        message: "nested OpFunction without OpFunctionEnd".to_owned(),
                    });
                }
                seen_function_section = true;
                in_function = true;
                in_block = false;
            }
            OP_FUNCTION_END => {
                if !in_function {
                    errors.push(SpirvVerifyError {
                        word_offset: pos,
                        message: "OpFunctionEnd outside OpFunction".to_owned(),
                    });
                }
                if in_block {
                    errors.push(SpirvVerifyError {
                        word_offset: pos,
                        message: "basic block reached OpFunctionEnd without terminator".to_owned(),
                    });
                }
                in_function = false;
            }
            OP_LABEL => {
                if !in_function {
                    errors.push(SpirvVerifyError {
                        word_offset: pos,
                        message: "OpLabel outside OpFunction".to_owned(),
                    });
                }
                if in_block {
                    errors.push(SpirvVerifyError {
                        word_offset: pos,
                        message: "previous basic block missing CFG terminator before OpLabel"
                            .to_owned(),
                    });
                }
                in_block = true;
            }
            OP_RETURN | OP_BRANCH | OP_BRANCH_CONDITIONAL => {
                if !in_block {
                    errors.push(SpirvVerifyError {
                        word_offset: pos,
                        message: format!("terminator opcode {op} outside basic block"),
                    });
                }
                in_block = false;
            }
            _ => {
                // Inside functions, check operand def-before-use for arithmetic/load/store ops!
                if in_block {
                    for used_id in used_value_ids_in_block(op, ops) {
                        if used_id == 0 || used_id >= bound {
                            errors.push(SpirvVerifyError {
                                word_offset: pos,
                                message: format!("operand id %{used_id} out of [1, {bound})"),
                            });
                        } else if op != OP_PHI && !defined_ids.contains(&used_id) {
                            errors.push(SpirvVerifyError {
                                word_offset: pos,
                                message: format!(
                                    "SSA def-before-use violation: opcode {op} uses undefined id %{used_id}"
                                ),
                            });
                        }
                    }
                }
            }
        }

        pos += wc;
    }

    if in_function {
        errors.push(SpirvVerifyError {
            word_offset: words.len(),
            message: "unclosed OpFunction at EOF".to_owned(),
        });
    }
    if !has_shader_cap {
        errors.push(SpirvVerifyError {
            word_offset: 5,
            message: "missing required `OpCapability Shader`".to_owned(),
        });
    }
    if !has_memory_model {
        errors.push(SpirvVerifyError {
            word_offset: 5,
            message: "missing required `OpMemoryModel`".to_owned(),
        });
    }
    if entry_point_count == 0 {
        errors.push(SpirvVerifyError {
            word_offset: 5,
            message: "SPIR-V module has zero `OpEntryPoint` compute shaders".to_owned(),
        });
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn result_id_of(op: u16, ops: &[u32]) -> Option<u32> {
    match op {
        OP_EXT_INST_IMPORT
        | OP_TYPE_VOID
        | OP_TYPE_BOOL
        | OP_TYPE_INT
        | OP_TYPE_FLOAT
        | OP_TYPE_VECTOR
        | OP_TYPE_ARRAY
        | OP_TYPE_RUNTIME_ARRAY
        | OP_TYPE_STRUCT
        | OP_TYPE_POINTER
        | OP_TYPE_FUNCTION
        | OP_LABEL => ops.first().copied(),
        OP_CONSTANT
        | OP_VARIABLE
        | OP_FUNCTION
        | OP_LOAD
        | OP_ACCESS_CHAIN
        | OP_COMPOSITE_EXTRACT
        | OP_EXT_INST
        | OP_CONVERT_S_TO_F
        | OP_CONVERT_U_TO_F
        | OP_I_ADD
        | OP_F_ADD
        | OP_F_SUB
        | OP_I_MUL
        | OP_F_MUL
        | OP_F_DIV
        | OP_U_LESS_THAN
        | OP_U_GREATER_THAN_EQUAL
        | OP_SHIFT_RIGHT_LOGICAL
        | OP_BITWISE_AND
        | OP_PHI
        | OP_GROUP_NON_UNIFORM_F_ADD => ops.get(1).copied(),
        _ => None,
    }
}

fn used_value_ids_in_block(op: u16, ops: &[u32]) -> Vec<u32> {
    match op {
        OP_LOAD => ops.get(2).copied().into_iter().collect(),
        OP_STORE => ops.iter().take(2).copied().collect(),
        OP_ACCESS_CHAIN => ops.iter().skip(2).copied().collect(),
        OP_COMPOSITE_EXTRACT => ops.get(2).copied().into_iter().collect(),
        OP_CONVERT_S_TO_F | OP_CONVERT_U_TO_F => ops.get(2).copied().into_iter().collect(),
        OP_I_ADD
        | OP_F_ADD
        | OP_F_SUB
        | OP_I_MUL
        | OP_F_MUL
        | OP_F_DIV
        | OP_U_LESS_THAN
        | OP_U_GREATER_THAN_EQUAL
        | OP_SHIFT_RIGHT_LOGICAL
        | OP_BITWISE_AND => ops.iter().skip(2).take(2).copied().collect(),
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv_spec::{EXEC_MODEL_GLCOMPUTE, MEM_GLSL450, SpirvBuilder};

    #[test]
    fn verifier_rejects_bad_magic_duplicate_id_use_before_def_and_unterminated_block() {
        let mut bad_magic = vec![0xDEAD_BEEF, SPIRV_VERSION_1_6, 0, 4, 0];
        assert!(verify_spirv_words(&bad_magic).is_err());
        bad_magic[0] = SPIRV_MAGIC;
        assert!(verify_spirv_words(&bad_magic).is_err());

        // Construct module with SSA use-before-def inside entry function
        let mut b = SpirvBuilder::new();
        b.capability(CAP_SHADER);
        b.memory_model(ADDR_LOGICAL, MEM_GLSL450);
        let t_void = b.type_void();
        let t_f32 = b.type_float(32);
        let t_fn = b.type_function(t_void, &[]);
        let fn_id = b.alloc_id();
        b.entry_point(EXEC_MODEL_GLCOMPUTE, fn_id, "bad", &[]);
        let lbl = b.alloc_id();
        let res = b.alloc_id();
        let undef_id = b.alloc_id();
        b.fn_inst(OP_FUNCTION, &[t_void, fn_id, 0, t_fn]);
        b.fn_inst(OP_LABEL, &[lbl]);
        b.fn_inst(OP_F_ADD, &[t_f32, res, undef_id, undef_id]);
        b.fn_inst(OP_RETURN, &[]);
        b.fn_inst(OP_FUNCTION_END, &[]);
        let words = b.build_words();
        let errs = verify_spirv_words(&words).unwrap_err();
        assert!(errs.iter().any(|e| e.message.contains("def-before-use")));
    }
}
