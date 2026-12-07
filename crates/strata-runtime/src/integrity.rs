//! Milestone 55 — Anti-Aliasing Hardware Memory Auditor.
//!
//! Permanently prevents silent weight-buffer aliasing in multi-layer inference and training
//! benchmarks by auditing exact physical address intervals `[base_addr, base_addr + byte_len)`
//! across GPU VRAM, Pinned Host RAM, and Memory-Mapped Disk tiers.

use std::collections::BTreeMap;
use std::fmt;

/// Physical memory tier backing a layer tensor allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemorySpace {
    GpuVram,
    PinnedHostRam,
    MmapDisk,
}

impl MemorySpace {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GpuVram => "gpu_vram",
            Self::PinnedHostRam => "pinned_host_ram",
            Self::MmapDisk => "mmap_disk",
        }
    }

    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::GpuVram),
            1 => Some(Self::PinnedHostRam),
            2 => Some(Self::MmapDisk),
            _ => None,
        }
    }
}

/// A single tensor allocation belonging to a specific model layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerBufferRegion {
    pub layer_idx: u32,
    pub name: String,
    pub space: MemorySpace,
    pub base_addr: u64,
    pub byte_len: u64,
}

/// Detected overlap / aliasing violation between two layer allocations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AliasOverlap {
    pub space: MemorySpace,
    pub layer_a: u32,
    pub name_a: String,
    pub layer_b: u32,
    pub name_b: String,
    pub overlap_start: u64,
    pub overlap_bytes: u64,
}

impl fmt::Display for AliasOverlap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] layer {} (`{}`) overlaps layer {} (`{}`) at 0x{:x} ({} B aliased)",
            self.space.as_str(),
            self.layer_a,
            self.name_a,
            self.layer_b,
            self.name_b,
            self.overlap_start,
            self.overlap_bytes
        )
    }
}

/// Verified physical memory audit report returned by [`verify_distinct_layer_allocations`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocationIntegrityReport {
    pub total_regions: usize,
    pub distinct_layers: usize,
    pub unique_vram_bytes: u64,
    pub unique_host_bytes: u64,
    pub unique_mmap_bytes: u64,
    pub aliased_bytes: u64,
    pub overlaps: Vec<AliasOverlap>,
}

impl AllocationIntegrityReport {
    #[must_use]
    pub const fn total_unique_bytes(&self) -> u64 {
        self.unique_vram_bytes
            .saturating_add(self.unique_host_bytes)
            .saturating_add(self.unique_mmap_bytes)
    }

    #[must_use]
    pub const fn is_strictly_distinct(&self) -> bool {
        self.aliased_bytes == 0 && self.overlaps.is_empty()
    }
}

/// Audit error emitted when allocations are malformed or contain silent weight aliasing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IntegrityError {
    EmptyRegions,
    ZeroLengthOrNull {
        layer_idx: u32,
        name: String,
    },
    AddressOverflow {
        layer_idx: u32,
        name: String,
        base_addr: u64,
        byte_len: u64,
    },
    AliasedMemory {
        report: AllocationIntegrityReport,
    },
}

impl fmt::Display for IntegrityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyRegions => f.write_str("integrity audit received zero layer buffer regions"),
            Self::ZeroLengthOrNull { layer_idx, name } => write!(
                f,
                "integrity audit rejected null or zero-length region at layer {layer_idx} (`{name}`)"
            ),
            Self::AddressOverflow {
                layer_idx,
                name,
                base_addr,
                byte_len,
            } => write!(
                f,
                "integrity audit address overflow at layer {layer_idx} (`{name}`): 0x{base_addr:x} + {byte_len}"
            ),
            Self::AliasedMemory { report } => {
                write!(
                    f,
                    "ANTI-ALIASING VIOLATION: {} aliased bytes across {} overlaps (unique VRAM={} B, host={} B, mmap={} B)",
                    report.aliased_bytes,
                    report.overlaps.len(),
                    report.unique_vram_bytes,
                    report.unique_host_bytes,
                    report.unique_mmap_bytes
                )?;
                for ov in report.overlaps.iter().take(4) {
                    write!(f, "; {ov}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for IntegrityError {}

/// Inspect all layer buffer intervals and compute exact unique bytes & aliasing overlaps without failing.
pub fn audit_layer_allocations(
    regions: &[LayerBufferRegion],
) -> Result<AllocationIntegrityReport, IntegrityError> {
    if regions.is_empty() {
        return Err(IntegrityError::EmptyRegions);
    }

    let mut per_space: BTreeMap<MemorySpace, Vec<(u64, u64, u32, &str)>> = BTreeMap::new();
    let mut layer_set = BTreeMap::<u32, ()>::new();

    for r in regions {
        if r.base_addr == 0 || r.byte_len == 0 {
            return Err(IntegrityError::ZeroLengthOrNull {
                layer_idx: r.layer_idx,
                name: r.name.clone(),
            });
        }
        let end =
            r.base_addr
                .checked_add(r.byte_len)
                .ok_or_else(|| IntegrityError::AddressOverflow {
                    layer_idx: r.layer_idx,
                    name: r.name.clone(),
                    base_addr: r.base_addr,
                    byte_len: r.byte_len,
                })?;
        layer_set.insert(r.layer_idx, ());
        per_space.entry(r.space).or_default().push((
            r.base_addr,
            end,
            r.layer_idx,
            r.name.as_str(),
        ));
    }

    let mut unique_vram_bytes = 0u64;
    let mut unique_host_bytes = 0u64;
    let mut unique_mmap_bytes = 0u64;
    let mut aliased_bytes = 0u64;
    let mut overlaps = Vec::new();

    for (space, mut intervals) in per_space {
        intervals.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut union_bytes = 0u64;
        let mut cur_start = intervals[0].0;
        let mut cur_end = intervals[0].1;
        let mut active_end = intervals[0].1;
        let mut active_layer = intervals[0].2;
        let mut active_name = intervals[0].3;

        for &(s, e, layer, name) in intervals.iter().skip(1) {
            if s < active_end {
                let ov_end = e.min(active_end);
                let ov_len = ov_end.saturating_sub(s);
                aliased_bytes = aliased_bytes.saturating_add(ov_len);
                overlaps.push(AliasOverlap {
                    space,
                    layer_a: active_layer,
                    name_a: active_name.to_owned(),
                    layer_b: layer,
                    name_b: name.to_owned(),
                    overlap_start: s,
                    overlap_bytes: ov_len,
                });
            }
            if s <= cur_end {
                if e > cur_end {
                    cur_end = e;
                }
            } else {
                union_bytes = union_bytes.saturating_add(cur_end.saturating_sub(cur_start));
                cur_start = s;
                cur_end = e;
            }
            if e >= active_end {
                active_end = e;
                active_layer = layer;
                active_name = name;
            }
        }
        union_bytes = union_bytes.saturating_add(cur_end.saturating_sub(cur_start));

        match space {
            MemorySpace::GpuVram => unique_vram_bytes = union_bytes,
            MemorySpace::PinnedHostRam => unique_host_bytes = union_bytes,
            MemorySpace::MmapDisk => unique_mmap_bytes = union_bytes,
        }
    }

    Ok(AllocationIntegrityReport {
        total_regions: regions.len(),
        distinct_layers: layer_set.len(),
        unique_vram_bytes,
        unique_host_bytes,
        unique_mmap_bytes,
        aliased_bytes,
        overlaps,
    })
}

/// Strictly verify that EVERY layer allocation occupies a non-overlapping physical address range
/// (`aliased_bytes == 0`), returning an error if ANY byte is silently aliased.
pub fn verify_distinct_layer_allocations(
    regions: &[LayerBufferRegion],
) -> Result<AllocationIntegrityReport, IntegrityError> {
    let report = audit_layer_allocations(regions)?;
    if !report.is_strictly_distinct() {
        return Err(IntegrityError::AliasedMemory { report });
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinct_multi_tier_allocations_pass() {
        let regions = vec![
            LayerBufferRegion {
                layer_idx: 0,
                name: "l0.moe".to_owned(),
                space: MemorySpace::GpuVram,
                base_addr: 0x1000_0000,
                byte_len: 4096,
            },
            LayerBufferRegion {
                layer_idx: 1,
                name: "l1.moe".to_owned(),
                space: MemorySpace::GpuVram,
                base_addr: 0x1000_1000,
                byte_len: 4096,
            },
            LayerBufferRegion {
                layer_idx: 1,
                name: "l1.cold".to_owned(),
                space: MemorySpace::PinnedHostRam,
                base_addr: 0x1000_0000,
                byte_len: 8192,
            },
        ];
        let rep = verify_distinct_layer_allocations(&regions).unwrap();
        assert!(rep.is_strictly_distinct());
        assert_eq!(rep.unique_vram_bytes, 8192);
        assert_eq!(rep.unique_host_bytes, 8192);
        assert_eq!(rep.aliased_bytes, 0);
        assert_eq!(rep.distinct_layers, 2);
    }

    #[test]
    fn silent_layer_aliasing_is_caught_strictly() {
        let regions = vec![
            LayerBufferRegion {
                layer_idx: 0,
                name: "l0.w".to_owned(),
                space: MemorySpace::GpuVram,
                base_addr: 0x2000_0000,
                byte_len: 16_384,
            },
            LayerBufferRegion {
                layer_idx: 8,
                name: "l8.w_aliased".to_owned(),
                space: MemorySpace::GpuVram,
                base_addr: 0x2000_0000,
                byte_len: 16_384,
            },
        ];
        let err = verify_distinct_layer_allocations(&regions).unwrap_err();
        match err {
            IntegrityError::AliasedMemory { report } => {
                assert_eq!(report.aliased_bytes, 16_384);
                assert_eq!(report.unique_vram_bytes, 16_384);
                assert_eq!(report.overlaps.len(), 1);
            }
            other => panic!("expected AliasedMemory, got {other:?}"),
        }
    }
}
