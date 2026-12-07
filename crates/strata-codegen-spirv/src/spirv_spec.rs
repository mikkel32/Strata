//! Milestone 62 — Khronos SPIR-V 1.6 Binary Constants, Targets & Typed Word-Stream Builder
//! (`#![forbid(unsafe_code)]`).

use std::fmt;

/// Official Khronos SPIR-V magic number (`0x07230203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// Official SPIR-V 1.6 version word (`(1 << 16) | (6 << 8)`).
pub const SPIRV_VERSION_1_6: u32 = 0x0001_0600;
/// Strata generator ID (`0x5354_0001`).
pub const STRATA_GENERATOR_ID: u32 = 0x5354_0001;

// SPIR-V 1.6 Opcodes
pub const OP_NAME: u16 = 5;
pub const OP_EXTENSION: u16 = 10;
pub const OP_EXT_INST_IMPORT: u16 = 11;
pub const OP_EXT_INST: u16 = 12;
pub const OP_MEMORY_MODEL: u16 = 14;
pub const OP_ENTRY_POINT: u16 = 15;
pub const OP_EXECUTION_MODE: u16 = 16;
pub const OP_CAPABILITY: u16 = 17;
pub const OP_TYPE_VOID: u16 = 19;
pub const OP_TYPE_BOOL: u16 = 20;
pub const OP_TYPE_INT: u16 = 21;
pub const OP_TYPE_FLOAT: u16 = 22;
pub const OP_TYPE_VECTOR: u16 = 23;
pub const OP_TYPE_ARRAY: u16 = 28;
pub const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
pub const OP_TYPE_STRUCT: u16 = 30;
pub const OP_TYPE_POINTER: u16 = 32;
pub const OP_TYPE_FUNCTION: u16 = 33;
pub const OP_CONSTANT: u16 = 43;
pub const OP_FUNCTION: u16 = 54;
pub const OP_FUNCTION_END: u16 = 56;
pub const OP_VARIABLE: u16 = 59;
pub const OP_LOAD: u16 = 61;
pub const OP_STORE: u16 = 62;
pub const OP_ACCESS_CHAIN: u16 = 65;
pub const OP_DECORATE: u16 = 71;
pub const OP_MEMBER_DECORATE: u16 = 72;
pub const OP_COMPOSITE_EXTRACT: u16 = 81;
pub const OP_CONVERT_S_TO_F: u16 = 111;
pub const OP_CONVERT_U_TO_F: u16 = 112;
pub const OP_I_ADD: u16 = 128;
pub const OP_F_ADD: u16 = 129;
pub const OP_F_SUB: u16 = 131;
pub const OP_I_MUL: u16 = 132;
pub const OP_F_MUL: u16 = 133;
pub const OP_F_DIV: u16 = 136;
pub const OP_U_LESS_THAN: u16 = 176;
pub const OP_U_GREATER_THAN_EQUAL: u16 = 175;
pub const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
pub const OP_BITWISE_AND: u16 = 199;
pub const OP_CONTROL_BARRIER: u16 = 224;
pub const OP_PHI: u16 = 245;
pub const OP_LOOP_MERGE: u16 = 246;
pub const OP_SELECTION_MERGE: u16 = 247;
pub const OP_LABEL: u16 = 248;
pub const OP_BRANCH: u16 = 249;
pub const OP_BRANCH_CONDITIONAL: u16 = 250;
pub const OP_RETURN: u16 = 253;
pub const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;

// SPIR-V Capabilities
pub const CAP_SHADER: u32 = 1;
pub const CAP_FLOAT16: u32 = 9;
pub const CAP_INT8: u32 = 39;
pub const CAP_GROUP_NON_UNIFORM: u32 = 61;
pub const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
pub const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
pub const CAP_COOPERATIVE_MATRIX_KHR: u32 = 6022;

// Addressing / Memory Model / Execution / Storage Classes / Decorations
pub const ADDR_LOGICAL: u32 = 0;
pub const MEM_GLSL450: u32 = 1;
pub const EXEC_MODEL_GLCOMPUTE: u32 = 5;
pub const EXEC_MODE_LOCAL_SIZE: u32 = 17;
pub const SC_INPUT: u32 = 1;
pub const SC_WORKGROUP: u32 = 4;
pub const SC_FUNCTION: u32 = 7;
pub const SC_STORAGE_BUFFER: u32 = 12;
pub const DEC_BLOCK: u32 = 2;
pub const DEC_ARRAY_STRIDE: u32 = 6;
pub const DEC_BUILTIN: u32 = 11;
pub const DEC_BINDING: u32 = 33;
pub const DEC_DESCRIPTOR_SET: u32 = 34;
pub const DEC_OFFSET: u32 = 35;
pub const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
pub const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
pub const BUILTIN_WORKGROUP_ID: u32 = 26;
pub const SCOPE_WORKGROUP: u32 = 2;
pub const SCOPE_SUBGROUP: u32 = 3;
pub const SEM_ACQUIRE_RELEASE_WORKGROUP: u32 = 0x108;

/// Supported Vulkan SPIR-V 1.6 compilation profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpirvTarget {
    /// Portable Vulkan 1.3 / SPIR-V 1.6 compute shader (`Shader` + `Float16` + `Int8` + `Subgroup`).
    Vulkan13,
    /// Vulkan 1.3 + `SPV_KHR_cooperative_matrix` (`VK_KHR_cooperative_matrix` for AMD RDNA3/4,
    /// Intel Arc XMX, NVIDIA Vulkan, Qualcomm Adreno).
    Vulkan13CoopMat,
}

impl SpirvTarget {
    #[must_use]
    pub fn parse_cli(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "spirv" | "vulkan" | "spirv1.6" | "vulkan1.3" => Some(Self::Vulkan13),
            "spirv-coopmat" | "vulkan-coopmat" | "rdna" | "arc" => Some(Self::Vulkan13CoopMat),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vulkan13 => "spirv",
            Self::Vulkan13CoopMat => "spirv-coopmat",
        }
    }
}

/// Binary SPIR-V 1.6 validation diagnostic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpirvVerifyError {
    pub word_offset: usize,
    pub message: String,
}

impl fmt::Display for SpirvVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SPIR-V word {}: {}", self.word_offset, self.message)
    }
}

/// Error returned by the SPIR-V 1.6 compiler backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpirvError {
    InputIrInvalid(String),
    VerificationFailed(Vec<SpirvVerifyError>),
}

impl fmt::Display for SpirvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputIrInvalid(m) => write!(f, "invalid input IR for SPIR-V codegen: {m}"),
            Self::VerificationFailed(errs) => {
                writeln!(
                    f,
                    "SPIR-V 1.6 verification failed ({} error(s)):",
                    errs.len()
                )?;
                for e in errs {
                    writeln!(f, "  - {e}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for SpirvError {}

/// Encode an opcode and total word count into the leading SPIR-V instruction word.
#[must_use]
pub const fn encode_op(opcode: u16, word_count: usize) -> u32 {
    ((word_count as u32) << 16) | (opcode as u32)
}

/// Encode a UTF-8 NUL-terminated literal string into little-endian SPIR-V `u32` words.
#[must_use]
pub fn encode_literal_string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    let mut words = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.as_chunks::<4>().0 {
        words.push(u32::from_le_bytes(*chunk));
    }
    words
}

/// Structured SPIR-V 1.6 binary module builder guaranteeing Khronos logical section ordering.
#[derive(Debug, Default)]
pub struct SpirvBuilder {
    next_id: u32,
    capabilities: Vec<u32>,
    extensions: Vec<u32>,
    ext_imports: Vec<u32>,
    memory_model: Vec<u32>,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    debug_names: Vec<u32>,
    annotations: Vec<u32>,
    types_and_globals: Vec<u32>,
    functions: Vec<u32>,
}

impl SpirvBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_id: 1,
            ..Self::default()
        }
    }

    pub fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn push_inst(dst: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
        dst.push(encode_op(opcode, 1 + operands.len()));
        dst.extend_from_slice(operands);
    }

    pub fn capability(&mut self, cap: u32) {
        Self::push_inst(&mut self.capabilities, OP_CAPABILITY, &[cap]);
    }

    pub fn extension(&mut self, name: &str) {
        let words = encode_literal_string(name);
        Self::push_inst(&mut self.extensions, OP_EXTENSION, &words);
    }

    pub fn ext_inst_import(&mut self, name: &str) -> u32 {
        let id = self.alloc_id();
        let mut ops = vec![id];
        ops.extend(encode_literal_string(name));
        Self::push_inst(&mut self.ext_imports, OP_EXT_INST_IMPORT, &ops);
        id
    }

    pub fn memory_model(&mut self, addr: u32, mem: u32) {
        Self::push_inst(&mut self.memory_model, OP_MEMORY_MODEL, &[addr, mem]);
    }

    pub fn entry_point(&mut self, exec_model: u32, func_id: u32, name: &str, interfaces: &[u32]) {
        let mut ops = vec![exec_model, func_id];
        ops.extend(encode_literal_string(name));
        ops.extend_from_slice(interfaces);
        Self::push_inst(&mut self.entry_points, OP_ENTRY_POINT, &ops);
    }

    pub fn execution_mode(&mut self, func_id: u32, mode: u32, literals: &[u32]) {
        let mut ops = vec![func_id, mode];
        ops.extend_from_slice(literals);
        Self::push_inst(&mut self.exec_modes, OP_EXECUTION_MODE, &ops);
    }

    pub fn name(&mut self, target_id: u32, name: &str) {
        let mut ops = vec![target_id];
        ops.extend(encode_literal_string(name));
        Self::push_inst(&mut self.debug_names, OP_NAME, &ops);
    }

    pub fn decorate(&mut self, target_id: u32, decoration: u32, literals: &[u32]) {
        let mut ops = vec![target_id, decoration];
        ops.extend_from_slice(literals);
        Self::push_inst(&mut self.annotations, OP_DECORATE, &ops);
    }

    pub fn member_decorate(
        &mut self,
        struct_id: u32,
        member: u32,
        decoration: u32,
        literals: &[u32],
    ) {
        let mut ops = vec![struct_id, member, decoration];
        ops.extend_from_slice(literals);
        Self::push_inst(&mut self.annotations, OP_MEMBER_DECORATE, &ops);
    }

    pub fn type_void(&mut self) -> u32 {
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_and_globals, OP_TYPE_VOID, &[id]);
        id
    }

    pub fn type_bool(&mut self) -> u32 {
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_and_globals, OP_TYPE_BOOL, &[id]);
        id
    }

    pub fn type_int(&mut self, width: u32, signedness: u32) -> u32 {
        let id = self.alloc_id();
        Self::push_inst(
            &mut self.types_and_globals,
            OP_TYPE_INT,
            &[id, width, signedness],
        );
        id
    }

    pub fn type_float(&mut self, width: u32) -> u32 {
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_and_globals, OP_TYPE_FLOAT, &[id, width]);
        id
    }

    pub fn type_vector(&mut self, comp_ty: u32, count: u32) -> u32 {
        let id = self.alloc_id();
        Self::push_inst(
            &mut self.types_and_globals,
            OP_TYPE_VECTOR,
            &[id, comp_ty, count],
        );
        id
    }

    pub fn type_array(&mut self, elem_ty: u32, len_const_id: u32) -> u32 {
        let id = self.alloc_id();
        Self::push_inst(
            &mut self.types_and_globals,
            OP_TYPE_ARRAY,
            &[id, elem_ty, len_const_id],
        );
        id
    }

    pub fn type_runtime_array(&mut self, elem_ty: u32) -> u32 {
        let id = self.alloc_id();
        Self::push_inst(
            &mut self.types_and_globals,
            OP_TYPE_RUNTIME_ARRAY,
            &[id, elem_ty],
        );
        id
    }

    pub fn type_struct(&mut self, members: &[u32]) -> u32 {
        let id = self.alloc_id();
        let mut ops = vec![id];
        ops.extend_from_slice(members);
        Self::push_inst(&mut self.types_and_globals, OP_TYPE_STRUCT, &ops);
        id
    }

    pub fn type_pointer(&mut self, storage_class: u32, pointee_ty: u32) -> u32 {
        let id = self.alloc_id();
        Self::push_inst(
            &mut self.types_and_globals,
            OP_TYPE_POINTER,
            &[id, storage_class, pointee_ty],
        );
        id
    }

    pub fn type_function(&mut self, ret_ty: u32, params: &[u32]) -> u32 {
        let id = self.alloc_id();
        let mut ops = vec![id, ret_ty];
        ops.extend_from_slice(params);
        Self::push_inst(&mut self.types_and_globals, OP_TYPE_FUNCTION, &ops);
        id
    }

    pub fn constant_u32(&mut self, u32_ty: u32, val: u32) -> u32 {
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_and_globals, OP_CONSTANT, &[u32_ty, id, val]);
        id
    }

    pub fn constant_f32(&mut self, f32_ty: u32, val: f32) -> u32 {
        let id = self.alloc_id();
        Self::push_inst(
            &mut self.types_and_globals,
            OP_CONSTANT,
            &[f32_ty, id, val.to_bits()],
        );
        id
    }

    pub fn global_var(&mut self, ptr_ty: u32, storage_class: u32) -> u32 {
        let id = self.alloc_id();
        Self::push_inst(
            &mut self.types_and_globals,
            OP_VARIABLE,
            &[ptr_ty, id, storage_class],
        );
        id
    }

    pub fn fn_inst(&mut self, opcode: u16, operands: &[u32]) {
        Self::push_inst(&mut self.functions, opcode, operands);
    }

    /// Assemble the complete binary SPIR-V 1.6 word stream (starts with `0x07230203`).
    #[must_use]
    pub fn build_words(self) -> Vec<u32> {
        let mut words = Vec::with_capacity(
            5 + self.capabilities.len()
                + self.extensions.len()
                + self.ext_imports.len()
                + self.memory_model.len()
                + self.entry_points.len()
                + self.exec_modes.len()
                + self.debug_names.len()
                + self.annotations.len()
                + self.types_and_globals.len()
                + self.functions.len(),
        );
        words.push(SPIRV_MAGIC);
        words.push(SPIRV_VERSION_1_6);
        words.push(STRATA_GENERATOR_ID);
        words.push(self.next_id);
        words.push(0); // schema = 0
        words.extend_from_slice(&self.capabilities);
        words.extend_from_slice(&self.extensions);
        words.extend_from_slice(&self.ext_imports);
        words.extend_from_slice(&self.memory_model);
        words.extend_from_slice(&self.entry_points);
        words.extend_from_slice(&self.exec_modes);
        words.extend_from_slice(&self.debug_names);
        words.extend_from_slice(&self.annotations);
        words.extend_from_slice(&self.types_and_globals);
        words.extend_from_slice(&self.functions);
        words
    }
}

/// Convert a SPIR-V `u32` word slice into little-endian `.spv` binary bytes.
#[must_use]
pub fn spirv_words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}
