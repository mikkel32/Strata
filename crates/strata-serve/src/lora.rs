//! Milestone 58 — Hot-Swappable 64-Adapter Multi-LoRA Registry (`#![forbid(unsafe_code)]`).
//!
//! Manages up to `MAX_CONCURRENT_ADAPTERS` (64) live LoRA adapters with heterogeneous ranks
//! `r in {4, 8, 16, 32, 64}` in `strata-serve`, backing `POST /v1/lora/load`,
//! `POST /v1/lora/unload`, and `GET /v1/lora/list` with zero server restart!

use std::collections::BTreeMap;
use std::sync::Mutex;

use strata_runtime::RuntimeError;

/// Supported heterogeneous LoRA ranks (Punica / S-LoRA BGMV).
pub const ALLOWED_LORA_RANKS: [u32; 5] = [4, 8, 16, 32, 64];
/// Maximum hot-swappable concurrent LoRA adapters resident per server instance.
pub const MAX_CONCURRENT_ADAPTERS: usize = 64;

/// Metadata & flattened weight slabs for a single loaded LoRA adapter.
#[derive(Debug, Clone)]
pub struct LoadedLoraAdapter {
    pub adapter_id: String,
    pub slot_index: u32,
    pub rank: u32,
    pub alpha: f32,
    pub in_features: usize,
    pub out_features: usize,
    pub source_path: String,
    /// Optional host weights (`[rank, in_features]` and `[rank, out_features]`) for CPU/serve delta.
    pub a_weights: Vec<f32>,
    pub b_weights: Vec<f32>,
}

impl LoadedLoraAdapter {
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.alpha / (self.rank.max(1) as f32)
    }

    /// Apply exact LoRA delta `y += (alpha/rank) * (x @ A^T) @ B` for a single hidden vector `x`.
    pub fn apply_delta_f32(&self, x: &[f32], y: &mut [f32]) {
        let r = self.rank as usize;
        if r == 0
            || x.len() < self.in_features
            || y.len() < self.out_features
            || self.a_weights.len() < r * self.in_features
            || self.b_weights.len() < r * self.out_features
        {
            return;
        }
        let sc = self.scale();
        let mut tmp = vec![0.0_f32; r];
        for (ri, t) in tmp.iter_mut().enumerate() {
            let a_row = &self.a_weights[ri * self.in_features..(ri + 1) * self.in_features];
            let mut acc = 0.0_f32;
            for (&xv, &av) in x[..self.in_features].iter().zip(a_row.iter()) {
                acc += xv * av;
            }
            *t = acc * sc;
        }
        for (ri, &tv) in tmp.iter().enumerate() {
            let b_row = &self.b_weights[ri * self.out_features..(ri + 1) * self.out_features];
            for (yv, &bv) in y[..self.out_features].iter_mut().zip(b_row.iter()) {
                *yv += tv * bv;
            }
        }
    }
}

/// Summary descriptor returned by `/v1/lora/list` and `/v1/lora/load`.
#[derive(Debug, Clone)]
pub struct LoraAdapterInfo {
    pub adapter_id: String,
    pub slot_index: u32,
    pub rank: u32,
    pub alpha: f32,
    pub in_features: usize,
    pub out_features: usize,
    pub source_path: String,
}

/// Thread-safe hot-swappable Multi-LoRA registry supporting zero-restart load/unload up to 64 adapters.
#[derive(Debug, Default)]
pub struct LoraRegistry {
    inner: Mutex<LoraRegistryInner>,
}

#[derive(Debug)]
struct LoraRegistryInner {
    adapters: BTreeMap<String, LoadedLoraAdapter>,
    used_slots: [bool; MAX_CONCURRENT_ADAPTERS],
}

impl Default for LoraRegistryInner {
    fn default() -> Self {
        Self {
            adapters: BTreeMap::new(),
            used_slots: [false; MAX_CONCURRENT_ADAPTERS],
        }
    }
}

impl LoraRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Hot-load (or replace) a LoRA adapter with heterogeneous rank `r in {4, 8, 16, 32, 64}`.
    #[allow(clippy::too_many_arguments)]
    pub fn load_adapter(
        &self,
        adapter_id: String,
        rank: u32,
        alpha: f32,
        in_features: usize,
        out_features: usize,
        source_path: String,
        a_weights: Vec<f32>,
        b_weights: Vec<f32>,
    ) -> Result<LoraAdapterInfo, RuntimeError> {
        if adapter_id.is_empty() {
            return Err(RuntimeError::InvalidArgument(
                "LoRA adapter_id must be non-empty".to_owned(),
            ));
        }
        if !ALLOWED_LORA_RANKS.contains(&rank) {
            return Err(RuntimeError::InvalidArgument(format!(
                "unsupported LoRA rank {rank} (expected one of {:?})",
                ALLOWED_LORA_RANKS
            )));
        }
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| RuntimeError::InvalidArgument("LoraRegistry mutex poisoned".to_owned()))?;

        // Reuse existing slot if hot-reloading the same adapter_id, else claim first free slot.
        let slot_index = if let Some(existing) = guard.adapters.get(&adapter_id) {
            existing.slot_index
        } else {
            let Some(free) = guard.used_slots.iter().position(|&used| !used) else {
                return Err(RuntimeError::InvalidArgument(format!(
                    "Multi-LoRA capacity reached ({MAX_CONCURRENT_ADAPTERS} concurrent adapters loaded); unload an adapter first"
                )));
            };
            guard.used_slots[free] = true;
            free as u32
        };

        let info = LoraAdapterInfo {
            adapter_id: adapter_id.clone(),
            slot_index,
            rank,
            alpha,
            in_features,
            out_features,
            source_path: source_path.clone(),
        };
        guard.adapters.insert(
            adapter_id.clone(),
            LoadedLoraAdapter {
                adapter_id,
                slot_index,
                rank,
                alpha,
                in_features,
                out_features,
                source_path,
                a_weights,
                b_weights,
            },
        );
        Ok(info)
    }

    /// Hot-unload a LoRA adapter by `adapter_id`, reclaiming its GPU/slot index immediately.
    pub fn unload_adapter(&self, adapter_id: &str) -> Result<bool, RuntimeError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| RuntimeError::InvalidArgument("LoraRegistry mutex poisoned".to_owned()))?;
        if let Some(removed) = guard.adapters.remove(adapter_id) {
            let idx = removed.slot_index as usize;
            if idx < MAX_CONCURRENT_ADAPTERS {
                guard.used_slots[idx] = false;
            }
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// List all currently active adapters.
    pub fn list_adapters(&self) -> Result<Vec<LoraAdapterInfo>, RuntimeError> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| RuntimeError::InvalidArgument("LoraRegistry mutex poisoned".to_owned()))?;
        Ok(guard
            .adapters
            .values()
            .map(|a| LoraAdapterInfo {
                adapter_id: a.adapter_id.clone(),
                slot_index: a.slot_index,
                rank: a.rank,
                alpha: a.alpha,
                in_features: a.in_features,
                out_features: a.out_features,
                source_path: a.source_path.clone(),
            })
            .collect())
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.lock().map_or(0, |g| g.adapters.len())
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hot_swaps_64_heterogeneous_rank_adapters_cleanly() {
        let reg = LoraRegistry::new();
        for i in 0..MAX_CONCURRENT_ADAPTERS {
            let rank = ALLOWED_LORA_RANKS[i % ALLOWED_LORA_RANKS.len()];
            let info = reg
                .load_adapter(
                    format!("tenant_{i:02}"),
                    rank,
                    (rank * 2) as f32,
                    64,
                    64,
                    format!("adapters/t{i:02}.safetensors"),
                    Vec::new(),
                    Vec::new(),
                )
                .unwrap();
            assert_eq!(info.slot_index, i as u32);
        }
        assert_eq!(reg.len(), 64);
        // 65th distinct adapter is rejected cleanly.
        assert!(
            reg.load_adapter(
                "overflow".to_owned(),
                16,
                32.0,
                64,
                64,
                String::new(),
                Vec::new(),
                Vec::new(),
            )
            .is_err()
        );
        // Unload slot 17 and load a new rank-64 adapter straight into slot 17 with zero restart!
        assert!(reg.unload_adapter("tenant_17").unwrap());
        let recycled = reg
            .load_adapter(
                "tenant_new".to_owned(),
                64,
                128.0,
                64,
                64,
                "new.safetensors".to_owned(),
                Vec::new(),
                Vec::new(),
            )
            .unwrap();
        assert_eq!(recycled.slot_index, 17);
        assert_eq!(reg.len(), 64);
    }
}
