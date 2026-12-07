//! Zero-dependency pure-Rust HuggingFace `.safetensors` binary reader and writer.
//!
//! Binary layout (per HuggingFace safetensors specification):
//! - Bytes `0..8`: little-endian `u64` byte length `N` of the UTF-8 JSON header.
//! - Bytes `8..8+N`: JSON object mapping each tensor name to
//!   `{"dtype": "F32"|"BF16"|"I32"|"U8", "shape": [...], "data_offsets": [start, end]}`
//!   plus an optional `"__metadata__": { ... }` string map.
//! - Bytes `8+N..`: contiguous little-endian raw tensor data payload.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use strata_types::{Bf16, Fp8E4m3};

use crate::RuntimeError;
use crate::cpu_cold_moe::f16_bits_to_f32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafeDType {
    F32,
    Bf16,
    F16,
    F8E4m3,
    I32,
    U8,
}

impl SafeDType {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::Bf16 => "BF16",
            Self::F16 => "F16",
            Self::F8E4m3 => "F8_E4M3",
            Self::I32 => "I32",
            Self::U8 => "U8",
        }
    }

    #[must_use]
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::Bf16 | Self::F16 => 2,
            Self::F8E4m3 | Self::U8 => 1,
        }
    }

    pub fn parse_str(s: &str) -> Result<Self, RuntimeError> {
        match s {
            "F32" => Ok(Self::F32),
            "BF16" => Ok(Self::Bf16),
            "F16" => Ok(Self::F16),
            "F8_E4M3" => Ok(Self::F8E4m3),
            "I32" => Ok(Self::I32),
            "U8" => Ok(Self::U8),
            other => Err(RuntimeError::InvalidArgument(format!(
                "unsupported safetensors dtype `{other}`"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafeTensorEntry {
    pub dtype: SafeDType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

impl SafeTensorEntry {
    #[must_use]
    pub fn from_f32(shape: Vec<usize>, values: &[f32]) -> Self {
        let mut bytes = Vec::with_capacity(std::mem::size_of_val(values));
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            dtype: SafeDType::F32,
            shape,
            bytes,
        }
    }

    #[must_use]
    pub fn from_bf16(shape: Vec<usize>, values: &[Bf16]) -> Self {
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for &v in values {
            bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        Self {
            dtype: SafeDType::Bf16,
            shape,
            bytes,
        }
    }

    #[must_use]
    pub fn from_i32(shape: Vec<usize>, values: &[i32]) -> Self {
        let mut bytes = Vec::with_capacity(std::mem::size_of_val(values));
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            dtype: SafeDType::I32,
            shape,
            bytes,
        }
    }

    #[must_use]
    pub fn from_u8(shape: Vec<usize>, bytes: Vec<u8>) -> Self {
        Self {
            dtype: SafeDType::U8,
            shape,
            bytes,
        }
    }

    #[must_use]
    pub fn from_f16_bits(shape: Vec<usize>, bits: &[u16]) -> Self {
        let mut bytes = Vec::with_capacity(bits.len() * 2);
        for &b in bits {
            bytes.extend_from_slice(&b.to_le_bytes());
        }
        Self {
            dtype: SafeDType::F16,
            shape,
            bytes,
        }
    }

    /// Decode any supported numeric safetensors dtype (`F32`, `BF16`, `F16`, `F8_E4M3`, `I32`, `U8`) to `Vec<f32>`.
    pub fn to_f32_vec(&self) -> Result<Vec<f32>, RuntimeError> {
        match self.dtype {
            SafeDType::F32 => self.as_f32_vec(),
            SafeDType::Bf16 => Ok(self.as_bf16_vec()?.into_iter().map(Bf16::to_f32).collect()),
            SafeDType::F16 => {
                if !self.bytes.len().is_multiple_of(2) {
                    return Err(RuntimeError::InvalidArgument(
                        "safetensors entry is not valid F16".to_owned(),
                    ));
                }
                let mut out = Vec::with_capacity(self.bytes.len() / 2);
                for &chunk in self.bytes.as_chunks::<2>().0 {
                    out.push(f16_bits_to_f32(u16::from_le_bytes(chunk)));
                }
                Ok(out)
            }
            SafeDType::F8E4m3 => Ok(self
                .bytes
                .iter()
                .map(|&b| Fp8E4m3::from_bits(b).to_f32())
                .collect()),
            SafeDType::I32 => Ok(self.as_i32_vec()?.into_iter().map(|v| v as f32).collect()),
            SafeDType::U8 => Ok(self.bytes.iter().map(|&b| f32::from(b)).collect()),
        }
    }

    pub fn as_f32_vec(&self) -> Result<Vec<f32>, RuntimeError> {
        if self.dtype != SafeDType::F32 || !self.bytes.len().is_multiple_of(4) {
            return Err(RuntimeError::InvalidArgument(
                "safetensors entry is not valid F32".to_owned(),
            ));
        }
        let mut out = Vec::with_capacity(self.bytes.len() / 4);
        for &chunk in self.bytes.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    pub fn as_bf16_vec(&self) -> Result<Vec<Bf16>, RuntimeError> {
        if self.dtype != SafeDType::Bf16 || !self.bytes.len().is_multiple_of(2) {
            return Err(RuntimeError::InvalidArgument(
                "safetensors entry is not valid BF16".to_owned(),
            ));
        }
        let mut out = Vec::with_capacity(self.bytes.len() / 2);
        for &chunk in self.bytes.as_chunks::<2>().0 {
            out.push(Bf16::from_bits(u16::from_le_bytes(chunk)));
        }
        Ok(out)
    }

    pub fn as_i32_vec(&self) -> Result<Vec<i32>, RuntimeError> {
        if self.dtype != SafeDType::I32 || !self.bytes.len().is_multiple_of(4) {
            return Err(RuntimeError::InvalidArgument(
                "safetensors entry is not valid I32".to_owned(),
            ));
        }
        let mut out = Vec::with_capacity(self.bytes.len() / 4);
        for &chunk in self.bytes.as_chunks::<4>().0 {
            out.push(i32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    fn expected_byte_len(&self) -> Result<usize, RuntimeError> {
        let mut elems: usize = 1;
        for &d in &self.shape {
            elems = elems.checked_mul(d).ok_or_else(|| {
                RuntimeError::InvalidArgument("safetensors shape overflow".to_owned())
            })?;
        }
        elems.checked_mul(self.dtype.elem_bytes()).ok_or_else(|| {
            RuntimeError::InvalidArgument("safetensors byte size overflow".to_owned())
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafeTensorsFile {
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, SafeTensorEntry>,
}

/// Encode tensors and metadata into the exact HuggingFace `.safetensors` binary format.
pub fn encode_safetensors(
    tensors: &BTreeMap<String, SafeTensorEntry>,
    metadata: &BTreeMap<String, String>,
) -> Result<Vec<u8>, RuntimeError> {
    let mut header = String::from("{");
    let mut first = true;

    if !metadata.is_empty() {
        first = false;
        header.push_str("\"__metadata__\":{");
        for (idx, (k, v)) in metadata.iter().enumerate() {
            if idx > 0 {
                header.push(',');
            }
            write_json_str(&mut header, k);
            header.push(':');
            write_json_str(&mut header, v);
        }
        header.push('}');
    }

    let mut data_offset: usize = 0;
    let mut total_payload_bytes: usize = 0;
    for (name, entry) in tensors {
        let expected = entry.expected_byte_len()?;
        if entry.bytes.len() != expected {
            return Err(RuntimeError::InvalidArgument(format!(
                "safetensors `{name}` byte length mismatch: expected {expected}, got {}",
                entry.bytes.len()
            )));
        }
        if !first {
            header.push(',');
        }
        first = false;
        let end_offset = data_offset.checked_add(entry.bytes.len()).ok_or_else(|| {
            RuntimeError::InvalidArgument("safetensors payload offset overflow".to_owned())
        })?;
        write_json_str(&mut header, name);
        let _ = write!(
            header,
            ":{{\"dtype\":\"{}\",\"shape\":[",
            entry.dtype.as_str()
        );
        for (i, d) in entry.shape.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            let _ = write!(header, "{d}");
        }
        let _ = write!(header, "],\"data_offsets\":[{data_offset},{end_offset}]}}");
        data_offset = end_offset;
        total_payload_bytes = end_offset;
    }
    header.push('}');

    let header_bytes = header.as_bytes();
    let header_len = header_bytes.len() as u64;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + total_payload_bytes);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(header_bytes);
    for entry in tensors.values() {
        out.extend_from_slice(&entry.bytes);
    }
    Ok(out)
}

/// Write a `.safetensors` checkpoint file atomically to disk.
pub fn write_safetensors(
    path: &Path,
    tensors: &BTreeMap<String, SafeTensorEntry>,
    metadata: &BTreeMap<String, String>,
) -> Result<(), RuntimeError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            RuntimeError::InvalidArgument(format!(
                "failed to create directory `{}`: {e}",
                parent.display()
            ))
        })?;
    }
    let bytes = encode_safetensors(tensors, metadata)?;
    fs::write(path, bytes).map_err(|e| {
        RuntimeError::InvalidArgument(format!(
            "failed to write safetensors `{}`: {e}",
            path.display()
        ))
    })
}

/// Read and strictly validate a `.safetensors` checkpoint file from disk.
pub fn read_safetensors(path: &Path) -> Result<SafeTensorsFile, RuntimeError> {
    let raw = fs::read(path).map_err(|e| {
        RuntimeError::InvalidArgument(format!(
            "failed to read safetensors `{}`: {e}",
            path.display()
        ))
    })?;
    decode_safetensors(&raw)
}

/// Decode and strictly validate `.safetensors` binary bytes.
pub fn decode_safetensors(raw: &[u8]) -> Result<SafeTensorsFile, RuntimeError> {
    if raw.len() < 8 {
        return Err(RuntimeError::InvalidArgument(
            "safetensors file shorter than 8-byte header length".to_owned(),
        ));
    }
    let header_len = u64::from_le_bytes([
        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
    ]) as usize;
    let data_start = 8_usize.checked_add(header_len).ok_or_else(|| {
        RuntimeError::InvalidArgument("safetensors header length overflow".to_owned())
    })?;
    if data_start > raw.len() {
        return Err(RuntimeError::InvalidArgument(
            "safetensors header length exceeds file size".to_owned(),
        ));
    }
    let header_str = std::str::from_utf8(&raw[8..data_start]).map_err(|e| {
        RuntimeError::InvalidArgument(format!("safetensors header is not UTF-8: {e}"))
    })?;
    let payload = &raw[data_start..];

    let mut parser = JsonParser::new(header_str);
    let root = parser.parse_object()?;
    parser.skip_ws();
    if !parser.is_eof() {
        return Err(RuntimeError::InvalidArgument(
            "trailing bytes after safetensors JSON header".to_owned(),
        ));
    }

    let mut metadata = BTreeMap::new();
    let mut tensors = BTreeMap::new();

    for (key, val) in root {
        if key == "__metadata__" {
            let JsonVal::Obj(meta_map) = val else {
                return Err(RuntimeError::InvalidArgument(
                    "`__metadata__` must be a JSON object".to_owned(),
                ));
            };
            for (mk, mv) in meta_map {
                let JsonVal::Str(s) = mv else {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "`__metadata__.{mk}` must be a string"
                    )));
                };
                metadata.insert(mk, s);
            }
            continue;
        }
        let JsonVal::Obj(obj) = val else {
            return Err(RuntimeError::InvalidArgument(format!(
                "safetensors entry `{key}` must be a JSON object"
            )));
        };
        let dtype_str = match obj.get("dtype") {
            Some(JsonVal::Str(s)) => s.as_str(),
            _ => {
                return Err(RuntimeError::InvalidArgument(format!(
                    "safetensors `{key}` missing string `dtype`"
                )));
            }
        };
        let dtype = SafeDType::parse_str(dtype_str)?;
        let shape = match obj.get("shape") {
            Some(JsonVal::Arr(arr)) => {
                let mut dims = Vec::with_capacity(arr.len());
                for item in arr {
                    let JsonVal::Num(n) = item else {
                        return Err(RuntimeError::InvalidArgument(format!(
                            "safetensors `{key}` shape element must be integer"
                        )));
                    };
                    dims.push(*n as usize);
                }
                dims
            }
            _ => {
                return Err(RuntimeError::InvalidArgument(format!(
                    "safetensors `{key}` missing array `shape`"
                )));
            }
        };
        let (off_start, off_end) = match obj.get("data_offsets") {
            Some(JsonVal::Arr(arr)) if arr.len() == 2 => match (&arr[0], &arr[1]) {
                (JsonVal::Num(s), JsonVal::Num(e)) => (*s as usize, *e as usize),
                _ => {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "safetensors `{key}` data_offsets must be [u64, u64]"
                    )));
                }
            },
            _ => {
                return Err(RuntimeError::InvalidArgument(format!(
                    "safetensors `{key}` missing [start, end] `data_offsets`"
                )));
            }
        };
        if off_start > off_end || off_end > payload.len() {
            return Err(RuntimeError::InvalidArgument(format!(
                "safetensors `{key}` data_offsets [{off_start}, {off_end}] out of payload bounds ({})",
                payload.len()
            )));
        }
        let entry = SafeTensorEntry {
            dtype,
            shape,
            bytes: payload[off_start..off_end].to_vec(),
        };
        let expected = entry.expected_byte_len()?;
        if entry.bytes.len() != expected {
            return Err(RuntimeError::InvalidArgument(format!(
                "safetensors `{key}` byte length mismatch: expected {expected}, got {}",
                entry.bytes.len()
            )));
        }
        tensors.insert(key, entry);
    }

    Ok(SafeTensorsFile { metadata, tensors })
}

fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
}

enum JsonVal {
    Str(String),
    Num(u64),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    const fn new(s: &'a str) -> Self {
        Self {
            src: s.as_bytes(),
            pos: 0,
        }
    }

    const fn is_eof(&self) -> bool {
        self.pos >= self.src.len()
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), RuntimeError> {
        self.skip_ws();
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            _ => Err(RuntimeError::InvalidArgument(format!(
                "JSON parse error at byte {}: expected `{}`",
                self.pos, expected as char
            ))),
        }
    }

    fn parse_val(&mut self) -> Result<JsonVal, RuntimeError> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => Ok(JsonVal::Obj(self.parse_object()?)),
            Some(b'[') => Ok(JsonVal::Arr(self.parse_array()?)),
            Some(b'"') => Ok(JsonVal::Str(self.parse_string()?)),
            Some(b'0'..=b'9') => Ok(JsonVal::Num(self.parse_u64()?)),
            _ => Err(RuntimeError::InvalidArgument(format!(
                "JSON parse error at byte {}: unexpected token",
                self.pos
            ))),
        }
    }

    fn parse_object(&mut self) -> Result<BTreeMap<String, JsonVal>, RuntimeError> {
        self.expect_byte(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(map);
        }
        loop {
            self.skip_ws();
            let k = self.parse_string()?;
            self.expect_byte(b':')?;
            let v = self.parse_val()?;
            map.insert(k, v);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(map);
                }
                _ => {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "JSON parse error at byte {}: expected `,` or `}}`",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_array(&mut self) -> Result<Vec<JsonVal>, RuntimeError> {
        self.expect_byte(b'[')?;
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(arr);
        }
        loop {
            arr.push(self.parse_val()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(arr);
                }
                _ => {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "JSON parse error at byte {}: expected `,` or `]`",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, RuntimeError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let Some(esc) = self.peek() else {
                        return Err(RuntimeError::InvalidArgument(
                            "unterminated JSON escape".to_owned(),
                        ));
                    };
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        other => {
                            return Err(RuntimeError::InvalidArgument(format!(
                                "unsupported JSON escape `\\{}`",
                                other as char
                            )));
                        }
                    }
                }
                other => out.push(other as char),
            }
        }
        Err(RuntimeError::InvalidArgument(
            "unterminated JSON string".to_owned(),
        ))
    }

    fn parse_u64(&mut self) -> Result<u64, RuntimeError> {
        self.skip_ws();
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(RuntimeError::InvalidArgument(format!(
                "JSON parse error at byte {start}: expected unsigned integer"
            )));
        }
        let s = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| RuntimeError::InvalidArgument("invalid UTF-8 integer".to_owned()))?;
        s.parse::<u64>()
            .map_err(|e| RuntimeError::InvalidArgument(format!("invalid integer `{s}`: {e}")))
    }
}
