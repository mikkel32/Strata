//! Milestone 45 — Hardware-Driven L2 Cache Persistence (`sm_80`/`sm_89`/`sm_90`/`sm_100a`).
//!
//! Exploits Ampere/Ada/Hopper/Blackwell persisting L2 cache windows (`CU_LIMIT_PERSISTING_L2_CACHE_SIZE`
//! and `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW` with `CU_ACCESS_PROPERTY_PERSISTING`), critical on
//! massive-L2 / narrow-HBM silicon like NVIDIA L4 (`sm_89`: 48 MiB L2 @ 3,572 GB/s vs 339 GB/s HBM).
//!
//! On Turing (`sm_75`, where `MAX_PERSISTING_L2_CACHE_SIZE == 0`), planning computes exact cache-fit
//! budgets and stream pinning cleanly degrades to a verified no-op without raising driver errors.

#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::c_void;
use std::fmt;

use crate::ffi::{
    CU_ACCESS_PROPERTY_NORMAL, CU_ACCESS_PROPERTY_PERSISTING, CU_ACCESS_PROPERTY_STREAMING,
    CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
    CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
    CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, CuAccessPolicyWindow, CuDevice, CuDevicePtr,
    CuStream, CuStreamAttrValue,
};
use crate::{CudaSession, RuntimeError, check_cu};

/// Hardware L2 persistence capabilities queried from a physical GPU (or synthetic target spec).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L2PersistCaps {
    pub l2_cache_bytes: u64,
    pub max_persisting_l2_bytes: u64,
    pub max_access_policy_window_bytes: u64,
    pub driver_supported: bool,
}

impl L2PersistCaps {
    /// True iff both hardware (`sm_80+`) and the loaded CUDA driver support L2 persistence pinning.
    #[must_use]
    pub const fn is_supported(&self) -> bool {
        self.driver_supported
            && self.max_persisting_l2_bytes > 0
            && self.max_access_policy_window_bytes > 0
    }

    /// Safe default persistence set-aside budget (`min(max_persisting, 75% of total L2)`).
    #[must_use]
    pub const fn recommended_budget_bytes(&self) -> u64 {
        let cap_75 = self.l2_cache_bytes.saturating_mul(3) / 4;
        if self.max_persisting_l2_bytes < cap_75 {
            self.max_persisting_l2_bytes
        } else {
            cap_75
        }
    }

    /// Reference NVIDIA L4 (`sm_89`) L2 persistence capabilities (48 MiB L2, 36 MiB set-aside, 128 MiB window).
    #[must_use]
    pub const fn nvidia_l4_48mib() -> Self {
        Self {
            l2_cache_bytes: 48 * 1024 * 1024,
            max_persisting_l2_bytes: 36 * 1024 * 1024,
            max_access_policy_window_bytes: 128 * 1024 * 1024,
            driver_supported: true,
        }
    }
}

/// A candidate tensor/buffer region eligible for persisting L2 residency.
#[derive(Debug, Clone, PartialEq)]
pub struct L2PinRegion {
    pub name: String,
    pub base_ptr: CuDevicePtr,
    pub num_bytes: u64,
    /// Expected number of reuse reads per step (higher priority = pinned first).
    pub reuse_factor: f32,
    /// Optional explicit hit ratio override (`None` -> auto-computed from budget vs window size).
    pub hit_ratio_override: Option<f32>,
}

/// Planned persisting window assigned to one region inside an `L2PinPlan`.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedL2Window {
    pub name: String,
    pub base_ptr: CuDevicePtr,
    pub window_bytes: u64,
    pub pinned_bytes: u64,
    pub hit_ratio: f32,
    pub reuse_factor: f32,
    pub active: bool,
}

/// Complete L2 persistence residency plan for a training/inference phase.
#[derive(Debug, Clone, PartialEq)]
pub struct L2PinPlan {
    pub caps: L2PersistCaps,
    pub budget_bytes: u64,
    pub allocated_bytes: u64,
    pub windows: Vec<PlannedL2Window>,
}

impl L2PinPlan {
    /// Build a deterministic greedy L2 pinning plan prioritizing highest `reuse_factor` tensors
    /// up to `min(max_persisting_l2_bytes, 75% L2)` (or an explicit `budget_override_bytes`).
    #[must_use]
    pub fn build(
        caps: L2PersistCaps,
        candidates: &[L2PinRegion],
        budget_override_bytes: Option<u64>,
    ) -> Self {
        let max_budget = caps.recommended_budget_bytes();
        let budget_bytes = match budget_override_bytes {
            Some(b) => b.min(caps.max_persisting_l2_bytes),
            None => max_budget,
        };

        let mut indexed: Vec<(usize, &L2PinRegion)> = candidates.iter().enumerate().collect();
        // Sort descending by reuse_factor (tie-break: smaller byte footprint first for more pinned tensors,
        // then original order for strict determinism).
        indexed.sort_by(|(ia, a), (ib, b)| {
            b.reuse_factor
                .total_cmp(&a.reuse_factor)
                .then_with(|| a.num_bytes.cmp(&b.num_bytes))
                .then_with(|| ia.cmp(ib))
        });

        let mut remaining = budget_bytes;
        let mut allocated_bytes: u64 = 0;
        let mut windows = Vec::with_capacity(candidates.len());

        for (_, reg) in indexed {
            if reg.num_bytes == 0 {
                continue;
            }
            if !caps.is_supported() || remaining == 0 {
                windows.push(PlannedL2Window {
                    name: reg.name.clone(),
                    base_ptr: reg.base_ptr,
                    window_bytes: reg.num_bytes,
                    pinned_bytes: 0,
                    hit_ratio: 0.0,
                    reuse_factor: reg.reuse_factor,
                    active: false,
                });
                continue;
            }

            let window_bytes = reg.num_bytes.min(caps.max_access_policy_window_bytes);
            // Only pin if we can keep at least 25% of the window resident (otherwise thrashing).
            let raw_ratio = (remaining as f64 / window_bytes.max(1) as f64).clamp(0.0, 1.0) as f32;
            let hit_ratio = reg
                .hit_ratio_override
                .map(|r| r.clamp(0.0, raw_ratio))
                .unwrap_or(raw_ratio);

            if hit_ratio < 0.25 {
                windows.push(PlannedL2Window {
                    name: reg.name.clone(),
                    base_ptr: reg.base_ptr,
                    window_bytes,
                    pinned_bytes: 0,
                    hit_ratio: 0.0,
                    reuse_factor: reg.reuse_factor,
                    active: false,
                });
                continue;
            }

            let pinned_bytes = ((window_bytes as f64) * f64::from(hit_ratio)).round() as u64;
            let pinned_bytes = pinned_bytes.min(remaining);
            remaining = remaining.saturating_sub(pinned_bytes);
            allocated_bytes = allocated_bytes.saturating_add(pinned_bytes);

            windows.push(PlannedL2Window {
                name: reg.name.clone(),
                base_ptr: reg.base_ptr,
                window_bytes,
                pinned_bytes,
                hit_ratio,
                reuse_factor: reg.reuse_factor,
                active: true,
            });
        }

        Self {
            caps,
            budget_bytes,
            allocated_bytes,
            windows,
        }
    }

    /// Number of candidate regions selected for active L2 persistence.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.windows.iter().filter(|w| w.active).count()
    }

    /// Render a compact JSON summary for telemetry and Python introspection.
    #[must_use]
    pub fn to_json(&self) -> String {
        use std::fmt::Write as _;
        let mut s = String::new();
        let _ = writeln!(s, "{{");
        let _ = writeln!(s, "  \"supported\": {},", self.caps.is_supported());
        let _ = writeln!(s, "  \"l2_cache_bytes\": {},", self.caps.l2_cache_bytes);
        let _ = writeln!(
            s,
            "  \"max_persisting_l2_bytes\": {},",
            self.caps.max_persisting_l2_bytes
        );
        let _ = writeln!(
            s,
            "  \"max_access_policy_window_bytes\": {},",
            self.caps.max_access_policy_window_bytes
        );
        let _ = writeln!(s, "  \"budget_bytes\": {},", self.budget_bytes);
        let _ = writeln!(s, "  \"allocated_bytes\": {},", self.allocated_bytes);
        let _ = writeln!(s, "  \"active_count\": {},", self.active_count());
        let _ = writeln!(s, "  \"windows\": [");
        for (i, w) in self.windows.iter().enumerate() {
            let comma = if i + 1 < self.windows.len() { "," } else { "" };
            let esc = w.name.replace('\\', "\\\\").replace('"', "\\\"");
            let _ = writeln!(
                s,
                "    {{\"name\": \"{esc}\", \"window_bytes\": {}, \"pinned_bytes\": {}, \"hit_ratio\": {:.3}, \"reuse_factor\": {:.2}, \"active\": {}}}{comma}",
                w.window_bytes, w.pinned_bytes, w.hit_ratio, w.reuse_factor, w.active
            );
        }
        let _ = writeln!(s, "  ]");
        let _ = writeln!(s, "}}");
        s
    }
}

impl fmt::Display for L2PinPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "L2PinPlan(supported={}, pinned={:.2}/{:.2} MiB, active={}/{})",
            self.caps.is_supported(),
            self.allocated_bytes as f64 / (1024.0 * 1024.0),
            self.budget_bytes as f64 / (1024.0 * 1024.0),
            self.active_count(),
            self.windows.len()
        )
    }
}

/// Query real L2 cache persistence capabilities from the active CUDA device.
pub fn query_l2_persist_caps(session: &CudaSession) -> Result<L2PersistCaps, RuntimeError> {
    let mut dev: CuDevice = 0;
    check_cu("cuDeviceGet", unsafe {
        (session.inner.api.cu_device_get)(&mut dev, session.device.ordinal)
    })?;

    let get_attr = |attr: i32| -> u64 {
        let mut val: i32 = 0;
        let rc = unsafe { (session.inner.api.cu_device_get_attribute)(&mut val, attr, dev) };
        if rc == 0 && val > 0 { val as u64 } else { 0 }
    };

    let l2_cache_bytes = get_attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE);
    let max_persisting_l2_bytes = get_attr(CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE);
    let max_access_policy_window_bytes =
        get_attr(CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE);
    let driver_supported = session.inner.api.cu_ctx_set_limit.is_some()
        && session.inner.api.cu_stream_set_attribute.is_some();

    Ok(L2PersistCaps {
        l2_cache_bytes,
        max_persisting_l2_bytes,
        max_access_policy_window_bytes,
        driver_supported,
    })
}

/// Reserve `bytes` of L2 cache set-aside for persisting accesses on the active CUDA context.
///
/// Returns `Ok(actual_bytes)` (`0` cleanly when unsupported on `sm_75`).
pub fn set_persisting_l2_limit(session: &CudaSession, bytes: u64) -> Result<u64, RuntimeError> {
    let caps = query_l2_persist_caps(session)?;
    if !caps.is_supported() {
        return Ok(0);
    }
    let clamped = bytes.min(caps.max_persisting_l2_bytes);
    if let Some(f) = session.inner.api.cu_ctx_set_limit {
        check_cu("cuCtxSetLimit(PERSISTING_L2_CACHE_SIZE)", unsafe {
            f(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped as usize)
        })?;
        Ok(clamped)
    } else {
        Ok(0)
    }
}

/// Apply a `CU_ACCESS_PROPERTY_PERSISTING` window on `stream` for `[base_ptr, base_ptr + num_bytes)`.
///
/// Returns `Ok(true)` if the hardware access policy window was armed, or `Ok(false)` on `sm_75`/no-op.
///
/// # Safety
/// `stream` must be a valid CUDA stream handle belonging to the active context (or null for default stream).
pub unsafe fn pin_l2_window_on_stream(
    session: &CudaSession,
    stream: CuStream,
    base_ptr: CuDevicePtr,
    num_bytes: u64,
    hit_ratio: f32,
    streaming_on_miss: bool,
) -> Result<bool, RuntimeError> {
    if base_ptr == 0 || num_bytes == 0 || hit_ratio <= 0.0 {
        return Ok(false);
    }
    let caps = query_l2_persist_caps(session)?;
    if !caps.is_supported() {
        return Ok(false);
    }
    let Some(f) = session.inner.api.cu_stream_set_attribute else {
        return Ok(false);
    };

    let clamped_bytes = num_bytes.min(caps.max_access_policy_window_bytes) as usize;
    let clamped_ratio = hit_ratio.clamp(0.0, 1.0);
    let val = CuStreamAttrValue {
        access_policy_window: CuAccessPolicyWindow {
            base_ptr: base_ptr as *mut c_void,
            num_bytes: clamped_bytes,
            hit_ratio: clamped_ratio,
            hit_prop: CU_ACCESS_PROPERTY_PERSISTING,
            miss_prop: if streaming_on_miss {
                CU_ACCESS_PROPERTY_STREAMING
            } else {
                CU_ACCESS_PROPERTY_NORMAL
            },
        },
        _pad: [0; 4],
    };
    check_cu("cuStreamSetAttribute(ACCESS_POLICY_WINDOW)", unsafe {
        f(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &val)
    })?;
    Ok(true)
}

/// Clear the active access-policy window on `stream` (`num_bytes = 0`), restoring normal L2 eviction.
///
/// # Safety
/// `stream` must be a valid CUDA stream handle belonging to the active context (or null for default stream).
pub unsafe fn clear_l2_window_on_stream(
    session: &CudaSession,
    stream: CuStream,
) -> Result<bool, RuntimeError> {
    let caps = query_l2_persist_caps(session)?;
    if !caps.is_supported() {
        return Ok(false);
    }
    let Some(f) = session.inner.api.cu_stream_set_attribute else {
        return Ok(false);
    };
    let val = CuStreamAttrValue {
        access_policy_window: CuAccessPolicyWindow {
            base_ptr: std::ptr::null_mut(),
            num_bytes: 0,
            hit_ratio: 0.0,
            hit_prop: CU_ACCESS_PROPERTY_NORMAL,
            miss_prop: CU_ACCESS_PROPERTY_NORMAL,
        },
        _pad: [0; 4],
    };
    check_cu("cuStreamSetAttribute(CLEAR_ACCESS_POLICY_WINDOW)", unsafe {
        f(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &val)
    })?;
    Ok(true)
}

/// Safe default-stream wrapper pinning `buf` in L2 cache (`CU_ACCESS_PROPERTY_PERSISTING`).
pub fn pin_l2_window_default_stream(
    session: &CudaSession,
    buf: &crate::DeviceBuffer,
    hit_ratio: f32,
    streaming_on_miss: bool,
) -> Result<bool, RuntimeError> {
    // SAFETY: Null stream handle is the valid default CUDA stream of `session`.
    unsafe {
        pin_l2_window_on_stream(
            session,
            std::ptr::null_mut(),
            buf.as_device_ptr(),
            buf.bytes as u64,
            hit_ratio,
            streaming_on_miss,
        )
    }
}

/// Safe default-stream wrapper clearing the active L2 access-policy window.
pub fn clear_l2_window_default_stream(session: &CudaSession) -> Result<bool, RuntimeError> {
    // SAFETY: Null stream handle is the valid default CUDA stream of `session`.
    unsafe { clear_l2_window_on_stream(session, std::ptr::null_mut()) }
}

/// Reset all persisting L2 cache lines on the active context (`cuCtxResetPersistingL2Cache`).
pub fn reset_persisting_l2_cache(session: &CudaSession) -> Result<bool, RuntimeError> {
    let caps = query_l2_persist_caps(session)?;
    if !caps.is_supported() {
        return Ok(false);
    }
    if let Some(f) = session.inner.api.cu_ctx_reset_persisting_l2_cache {
        check_cu("cuCtxResetPersistingL2Cache", unsafe { f() })?;
        Ok(true)
    } else {
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l4_48mib_plan_prioritizes_high_reuse_tensors_within_36mib_budget() {
        let caps = L2PersistCaps::nvidia_l4_48mib();
        assert!(caps.is_supported());
        assert_eq!(caps.recommended_budget_bytes(), 36 * 1024 * 1024);

        let regions = vec![
            L2PinRegion {
                name: "shared_expert_w".to_owned(),
                base_ptr: 0x1000_0000,
                num_bytes: 16 * 1024 * 1024,
                reuse_factor: 64.0,
                hit_ratio_override: None,
            },
            L2PinRegion {
                name: "kv_fp8_indexer".to_owned(),
                base_ptr: 0x2000_0000,
                num_bytes: 8 * 1024 * 1024,
                reuse_factor: 128.0,
                hit_ratio_override: None,
            },
            L2PinRegion {
                name: "convnext_dw_stage1".to_owned(),
                base_ptr: 0x3000_0000,
                num_bytes: 12 * 1024 * 1024,
                reuse_factor: 32.0,
                hit_ratio_override: None,
            },
            L2PinRegion {
                name: "cold_embedding".to_owned(),
                base_ptr: 0x4000_0000,
                num_bytes: 40 * 1024 * 1024,
                reuse_factor: 2.0,
                hit_ratio_override: None,
            },
        ];

        let plan = L2PinPlan::build(caps, &regions, None);
        assert_eq!(plan.budget_bytes, 36 * 1024 * 1024);
        assert_eq!(plan.allocated_bytes, 36 * 1024 * 1024);
        assert_eq!(plan.active_count(), 3);
        // Priority order: kv_fp8_indexer (128x) -> shared_expert_w (64x) -> convnext_dw_stage1 (32x)
        assert_eq!(plan.windows[0].name, "kv_fp8_indexer");
        assert!(plan.windows[0].active);
        assert_eq!(plan.windows[1].name, "shared_expert_w");
        assert!(plan.windows[1].active);
        assert_eq!(plan.windows[2].name, "convnext_dw_stage1");
        assert!(plan.windows[2].active);
        assert_eq!(plan.windows[3].name, "cold_embedding");
        assert!(!plan.windows[3].active);
    }

    #[test]
    fn turing_sm75_degrades_gracefully_with_zero_pinned() {
        let caps = L2PersistCaps {
            l2_cache_bytes: 4 * 1024 * 1024,
            max_persisting_l2_bytes: 0,
            max_access_policy_window_bytes: 0,
            driver_supported: true,
        };
        assert!(!caps.is_supported());
        let plan = L2PinPlan::build(
            caps,
            &[L2PinRegion {
                name: "w".to_owned(),
                base_ptr: 0x1000,
                num_bytes: 1024 * 1024,
                reuse_factor: 16.0,
                hit_ratio_override: None,
            }],
            None,
        );
        assert_eq!(plan.allocated_bytes, 0);
        assert_eq!(plan.active_count(), 0);
    }
}
