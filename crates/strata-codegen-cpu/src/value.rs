use std::fmt;

use strata_types::{
    Bf16, DType, Fp8E4m3, Fp8E5m2, MemoryTier, PackT158Error, PackedFp4, PackedT158, PackedU2,
};

/// Typed concrete tensor buffer backing `strata-codegen-cpu` execution.
#[derive(Debug, Clone, PartialEq)]
pub enum TensorData {
    F32(Vec<f32>),
    Bf16(Vec<Bf16>),
    Fp8E4m3(Vec<Fp8E4m3>),
    Fp8E5m2(Vec<Fp8E5m2>),
    T1_58(PackedT158),
    U2(PackedU2),
    Fp4(PackedFp4),
    I32(Vec<i32>),
}

impl TensorData {
    #[must_use]
    pub const fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::Bf16(_) => DType::Bf16,
            Self::Fp8E4m3(_) => DType::Fp8E4m3,
            Self::Fp8E5m2(_) => DType::Fp8E5m2,
            Self::T1_58(_) => DType::T1_58,
            Self::U2(_) => DType::U2,
            Self::Fp4(_) => DType::Fp4,
            Self::I32(_) => DType::I32,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::Bf16(v) => v.len(),
            Self::Fp8E4m3(v) => v.len(),
            Self::Fp8E5m2(v) => v.len(),
            Self::T1_58(p) => p.len(),
            Self::U2(p) => p.len(),
            Self::Fp4(p) => p.len(),
            Self::I32(v) => v.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Exact physical byte footprint of this buffer (respecting `TernaryLayout` compression).
    #[must_use]
    pub fn byte_len(&self) -> u64 {
        match self {
            Self::F32(v) => (v.len() as u64) * 4,
            Self::Bf16(v) => (v.len() as u64) * 2,
            Self::Fp8E4m3(v) => v.len() as u64,
            Self::Fp8E5m2(v) => v.len() as u64,
            Self::T1_58(p) => p.byte_len() as u64,
            Self::U2(p) => p.byte_len() as u64,
            Self::Fp4(p) => p.byte_len() as u64,
            Self::I32(v) => (v.len() as u64) * 4,
        }
    }

    /// Convert all elements to `f32` for numerical oracle comparisons and display.
    pub fn to_f32_vec(&self) -> Result<Vec<f32>, PackT158Error> {
        match self {
            Self::F32(v) => Ok(v.clone()),
            Self::Bf16(v) => Ok(v.iter().map(|b| b.to_f32()).collect()),
            Self::Fp8E4m3(v) => Ok(v.iter().map(|b| b.to_f32()).collect()),
            Self::Fp8E5m2(v) => Ok(v.iter().map(|b| b.to_f32()).collect()),
            Self::T1_58(p) => Ok(p.unpack()?.into_iter().map(f32::from).collect()),
            Self::U2(p) => Ok(p.unpack().into_iter().map(f32::from).collect()),
            Self::Fp4(p) => Ok(p.unpack_f32()),
            Self::I32(v) => Ok(v.iter().map(|&i| i as f32).collect()),
        }
    }
}

/// Concrete runtime tensor value tracking shape, memory tier, and exact typed storage.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorValue {
    pub shape: Vec<usize>,
    pub tier: MemoryTier,
    pub data: TensorData,
}

impl TensorValue {
    #[must_use]
    pub const fn dtype(&self) -> DType {
        self.data.dtype()
    }

    #[must_use]
    pub fn num_elements(&self) -> usize {
        self.data.len()
    }

    #[must_use]
    pub fn storage_bytes(&self) -> u64 {
        self.data.byte_len()
    }

    pub fn to_f32_vec(&self) -> Result<Vec<f32>, PackT158Error> {
        self.data.to_f32_vec()
    }
}

impl fmt::Display for TensorValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shape_str = self
            .shape
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(
            f,
            "Tensor<{}, [{shape_str}], {}> ({} bytes)",
            self.dtype(),
            self.tier,
            self.storage_bytes()
        )?;

        if let TensorData::I32(vals) = &self.data {
            write!(f, "[")?;
            for (idx, v) in vals.iter().enumerate() {
                if idx > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{v}")?;
            }
            return write!(f, "]");
        }

        let Ok(vals) = self.to_f32_vec() else {
            return f.write_str("  <corrupt t1.58 buffer>");
        };

        if self.shape.len() == 2 {
            let rows = self.shape[0];
            let cols = self.shape[1];
            writeln!(f, "[")?;
            for r in 0..rows {
                write!(f, "  [")?;
                for c in 0..cols {
                    if c > 0 {
                        write!(f, ", ")?;
                    }
                    let v = vals[r * cols + c];
                    write!(f, "{v:.6}")?;
                }
                writeln!(f, "]")?;
            }
            write!(f, "]")
        } else {
            write!(f, "[")?;
            for (idx, v) in vals.iter().enumerate() {
                if idx > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{v:.6}")?;
            }
            write!(f, "]")
        }
    }
}

/// Zero-padding CSR-packed routed MoE tensor value at runtime.
#[derive(Debug, Clone, PartialEq)]
pub struct JaggedValue {
    pub dtype: DType,
    pub tier: MemoryTier,
    pub num_tokens: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub hidden_dim: Option<usize>,
    pub offsets: Vec<u32>,
    pub token_indices: Vec<u32>,
    pub expert_indices: Vec<u32>,
    pub gates: Vec<f32>,
    pub data: Option<TensorData>,
}

impl JaggedValue {
    /// Active tokens routed to each expert (`offsets[e+1] - offsets[e]`).
    #[must_use]
    pub fn expert_token_counts(&self) -> Vec<u32> {
        (0..self.num_experts)
            .map(|e| self.offsets[e + 1] - self.offsets[e])
            .collect()
    }
}

impl fmt::Display for JaggedValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let counts = self.expert_token_counts();
        match self.hidden_dim {
            Some(d) => write!(
                f,
                "Jagged<{}, [{}, *, {}], top_k: {}, {}> (active_slots={}, counts={:?})",
                self.dtype,
                self.num_experts,
                d,
                self.top_k,
                self.tier,
                self.token_indices.len(),
                counts
            ),
            None => write!(
                f,
                "Jagged<{}, [{}, *], top_k: {}, {}> (active_slots={}, counts={:?})",
                self.dtype,
                self.num_experts,
                self.top_k,
                self.tier,
                self.token_indices.len(),
                counts
            ),
        }
    }
}

/// Top-level runtime value returned by a Strata function or SSA expression.
#[derive(Debug, Clone, PartialEq)]
pub enum RuntimeValue {
    Tensor(TensorValue),
    Jagged(JaggedValue),
    Tuple(Vec<TensorValue>),
}

impl RuntimeValue {
    #[must_use]
    pub fn as_tensor(&self) -> Option<&TensorValue> {
        match self {
            Self::Tensor(t) => Some(t),
            Self::Jagged(_) | Self::Tuple(_) => None,
        }
    }

    #[must_use]
    pub fn as_jagged(&self) -> Option<&JaggedValue> {
        match self {
            Self::Jagged(j) => Some(j),
            Self::Tensor(_) | Self::Tuple(_) => None,
        }
    }

    #[must_use]
    pub fn into_tensor(self) -> Option<TensorValue> {
        match self {
            Self::Tensor(t) => Some(t),
            Self::Jagged(_) | Self::Tuple(_) => None,
        }
    }

    #[must_use]
    pub fn as_tuple(&self) -> Option<&[TensorValue]> {
        match self {
            Self::Tensor(_) | Self::Jagged(_) => None,
            Self::Tuple(elems) => Some(elems),
        }
    }
}

impl fmt::Display for RuntimeValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tensor(t) => write!(f, "{t}"),
            Self::Jagged(j) => write!(f, "{j}"),
            Self::Tuple(elems) => {
                writeln!(f, "(")?;
                for (idx, elem) in elems.iter().enumerate() {
                    writeln!(f, "  [{idx}] {elem}")?;
                }
                write!(f, ")")
            }
        }
    }
}
