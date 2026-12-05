use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::tile::{
    EpilogueOp, JaggedDispatchPlan, RegTile, SramRingBuffer, TileBufId, TileKernel, TileModule,
    TileOp, TileRegId,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileVerifyError {
    pub kernel: String,
    pub message: String,
}

impl fmt::Display for TileVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "TileIR verify error in `@{}`: {}",
            self.kernel, self.message
        )
    }
}

impl std::error::Error for TileVerifyError {}

/// Exhaustively verify every `TileIR` kernel invariant: schedule bounds, SRAM ring stages,
/// async barrier synchronization, register-only sub-byte unpacking, and MMA fragment shapes.
pub fn verify_tile_module(
    module: &TileModule,
    sram_cap_bytes: Option<u64>,
) -> Result<(), Vec<TileVerifyError>> {
    let mut errors = Vec::new();
    let mut names = HashSet::new();
    for kernel in &module.kernels {
        if !names.insert(kernel.name.as_str()) {
            errors.push(TileVerifyError {
                kernel: kernel.name.clone(),
                message: format!("duplicate tile kernel `{}`", kernel.name),
            });
        }
        verify_tile_kernel(kernel, sram_cap_bytes, &mut errors);
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn verify_tile_kernel(
    k: &TileKernel,
    sram_cap_bytes: Option<u64>,
    errors: &mut Vec<TileVerifyError>,
) {
    let mut err = |msg: String| {
        errors.push(TileVerifyError {
            kernel: k.name.clone(),
            message: msg,
        });
    };

    let s = k.schedule;
    if s.tile_m == 0 || s.tile_n == 0 || s.tile_k == 0 {
        err("tile dimensions (tile_m, tile_n, tile_k) must all be >= 1".to_owned());
    }
    if s.split_k == 0 || s.pipe_stages == 0 || s.warps_per_cta == 0 {
        err("split_k, pipe_stages, and warps_per_cta must all be >= 1".to_owned());
    }

    let mut rings: HashMap<TileBufId, &SramRingBuffer> = HashMap::new();
    for r in &k.sram_rings {
        if rings.insert(r.id, r).is_some() {
            err(format!("duplicate SRAM ring id {}", r.id));
        }
        if r.stages == 0 || r.tile_rows == 0 || r.tile_cols == 0 {
            err(format!(
                "SRAM ring {} must have positive dims and stages",
                r.id
            ));
        }
    }

    if let Some(cap) = sram_cap_bytes {
        let used = k.total_sram_bytes();
        if used > cap {
            err(format!(
                "SRAM working set ({used} bytes) exceeds hardware capacity ({cap} bytes)"
            ));
        }
    }

    let mut regs: HashMap<TileRegId, &RegTile> = HashMap::new();
    for r in &k.reg_tiles {
        if regs.insert(r.id, r).is_some() {
            err(format!("duplicate register tile id {}", r.id));
        }
        if r.rows == 0 || r.cols == 0 {
            err(format!("register tile {} must have positive dims", r.id));
        }
    }

    // Track async copies awaiting synchronization inside the K-tile loop.
    let mut pending_async = false;
    let mut synced_rings: HashSet<TileBufId> = HashSet::new();

    for op in k.k_loop_ops.iter().chain(&k.epilogue_ops) {
        match op {
            TileOp::AsyncCopyHbmToSram {
                param_index,
                dst_ring,
                stage,
            } => {
                let Some(param) = k.params.get(*param_index) else {
                    err(format!(
                        "AsyncCopyHbmToSram invalid param_index {param_index}"
                    ));
                    continue;
                };
                let Some(ring) = rings.get(dst_ring) else {
                    err(format!("AsyncCopyHbmToSram unknown dst_ring {dst_ring}"));
                    continue;
                };
                if *stage >= ring.stages {
                    err(format!(
                        "AsyncCopyHbmToSram stage {stage} out of bounds for {dst_ring} (stages={})",
                        ring.stages
                    ));
                }
                if param.dtype != ring.dtype {
                    err(format!(
                        "AsyncCopyHbmToSram must preserve packed dtype (`{}` -> `{}`); unpack strictly in REG",
                        param.dtype, ring.dtype
                    ));
                }
                pending_async = true;
                synced_rings.remove(dst_ring);
            }
            TileOp::WaitGroup { .. } => {
                pending_async = false;
            }
            TileOp::BarrierSync => {
                if !pending_async {
                    for &bid in rings.keys() {
                        synced_rings.insert(bid);
                    }
                }
            }
            TileOp::LoadSramToReg {
                src_ring,
                stage,
                dst_reg,
            } => {
                let Some(ring) = rings.get(src_ring) else {
                    err(format!("LoadSramToReg unknown src_ring {src_ring}"));
                    continue;
                };
                let Some(reg) = regs.get(dst_reg) else {
                    err(format!("LoadSramToReg unknown dst_reg {dst_reg}"));
                    continue;
                };
                if *stage >= ring.stages {
                    err(format!("LoadSramToReg stage {stage} >= {}", ring.stages));
                }
                if !synced_rings.contains(src_ring) {
                    err(format!(
                        "LoadSramToReg reads {src_ring} without prior WaitGroup + BarrierSync"
                    ));
                }
                if ring.dtype != reg.dtype
                    || ring.tile_rows != reg.rows
                    || ring.tile_cols != reg.cols
                {
                    err(format!(
                        "LoadSramToReg shape/dtype mismatch ({} [{}, {}] -> {} [{}, {}])",
                        ring.dtype, ring.tile_rows, ring.tile_cols, reg.dtype, reg.rows, reg.cols
                    ));
                }
            }
            TileOp::UnpackSubByteInReg {
                src_reg,
                dst_reg,
                src_dtype,
                dst_dtype,
            } => {
                let Some(sreg) = regs.get(src_reg) else {
                    err(format!("UnpackSubByteInReg unknown src_reg {src_reg}"));
                    continue;
                };
                let Some(dreg) = regs.get(dst_reg) else {
                    err(format!("UnpackSubByteInReg unknown dst_reg {dst_reg}"));
                    continue;
                };
                if sreg.dtype != *src_dtype || dreg.dtype != *dst_dtype {
                    err(
                        "UnpackSubByteInReg register dtypes disagree with op annotation".to_owned(),
                    );
                }
                if !src_dtype.is_sub_byte() || !dst_dtype.is_compute_capable() {
                    err(format!(
                        "UnpackSubByteInReg requires sub-byte -> compute dtype, found `{src_dtype}` -> `{dst_dtype}`"
                    ));
                }
                if sreg.rows != dreg.rows || sreg.cols != dreg.cols {
                    err("UnpackSubByteInReg cannot change tile dimensions".to_owned());
                }
            }
            TileOp::TileMma {
                a_reg,
                b_reg,
                acc_reg,
            } => {
                let (Some(a), Some(b), Some(acc)) =
                    (regs.get(a_reg), regs.get(b_reg), regs.get(acc_reg))
                else {
                    err("TileMma references unknown register tile".to_owned());
                    continue;
                };
                if !a.dtype.is_compute_capable()
                    || !b.dtype.is_compute_capable()
                    || !acc.dtype.is_compute_capable()
                {
                    err("TileMma requires compute-capable register tiles".to_owned());
                }
                if a.dtype != b.dtype {
                    err(format!(
                        "TileMma input dtype mismatch: `{}` vs `{}`",
                        a.dtype, b.dtype
                    ));
                }
                if a.cols != b.rows || acc.rows != a.rows || acc.cols != b.cols {
                    err(format!(
                        "TileMma fragment mismatch: [{}, {}] x [{}, {}] -> [{}, {}]",
                        a.rows, a.cols, b.rows, b.cols, acc.rows, acc.cols
                    ));
                }
            }
            TileOp::FusedEpilogue { acc_reg, op } => {
                if !regs.contains_key(acc_reg) {
                    err(format!("FusedEpilogue unknown acc_reg {acc_reg}"));
                }
                match op {
                    EpilogueOp::AddBiasParam { param_index } => {
                        if *param_index >= k.params.len() {
                            err(format!(
                                "FusedEpilogue bias param {param_index} out of bounds"
                            ));
                        }
                    }
                    EpilogueOp::AddScalar { scalar } | EpilogueOp::MulScalar { scalar } => {
                        if !scalar.is_finite() {
                            err("FusedEpilogue scalar must be finite".to_owned());
                        }
                    }
                    EpilogueOp::Unary(_) => {}
                    EpilogueOp::Cast(dt) => {
                        if !dt.is_compute_capable() {
                            err(format!(
                                "FusedEpilogue cast target `{dt}` must be compute dtype"
                            ));
                        }
                    }
                }
            }
            TileOp::StoreRegToSram {
                src_reg,
                dst_ring,
                stage,
            } => {
                let (Some(reg), Some(ring)) = (regs.get(src_reg), rings.get(dst_ring)) else {
                    err("StoreRegToSram unknown reg or ring".to_owned());
                    continue;
                };
                if *stage >= ring.stages {
                    err(format!("StoreRegToSram stage {stage} >= {}", ring.stages));
                }
                if reg.rows != ring.tile_rows || reg.cols != ring.tile_cols {
                    err("StoreRegToSram tile dimensions mismatch".to_owned());
                }
            }
            TileOp::StoreSramToHbm { src_ring, stage } => {
                let Some(ring) = rings.get(src_ring) else {
                    err(format!("StoreSramToHbm unknown src_ring {src_ring}"));
                    continue;
                };
                if *stage >= ring.stages {
                    err(format!("StoreSramToHbm stage {stage} >= {}", ring.stages));
                }
            }
        }
    }
}

/// Verify that a `JaggedDispatchPlan` covers every active expert token exactly once per N-tile,
/// skips empty experts (zero padding), and assigns every tile to a legal warp.
pub fn verify_jagged_dispatch_plan(
    plan: &JaggedDispatchPlan,
    expert_counts: &[u32],
    hidden_out: u32,
) -> Result<(), Vec<TileVerifyError>> {
    let mut errors = Vec::new();
    let n_tiles = hidden_out.div_ceil(plan.tile_n.max(1)).max(1);
    let mut covered: HashMap<(u32, u32), u32> = HashMap::new();

    for tile in &plan.tiles {
        let Some(&ecount) = expert_counts.get(tile.expert_id as usize) else {
            errors.push(TileVerifyError {
                kernel: "jagged_dispatch".to_owned(),
                message: format!("tile references invalid expert {}", tile.expert_id),
            });
            continue;
        };
        if ecount == 0 {
            errors.push(TileVerifyError {
                kernel: "jagged_dispatch".to_owned(),
                message: format!(
                    "zero-token expert {} was illegally dispatched",
                    tile.expert_id
                ),
            });
        }
        if tile.token_count == 0
            || tile.token_count > plan.tile_m
            || tile.token_offset + tile.token_count > ecount
        {
            errors.push(TileVerifyError {
                kernel: "jagged_dispatch".to_owned(),
                message: format!(
                    "expert {} tile [{}..+{}) out of bounds for count {ecount}",
                    tile.expert_id, tile.token_offset, tile.token_count
                ),
            });
        }
        if tile.n_tile_idx >= n_tiles || tile.assigned_warp >= plan.num_warps {
            errors.push(TileVerifyError {
                kernel: "jagged_dispatch".to_owned(),
                message: format!(
                    "tile n_idx={} or warp={} out of bounds",
                    tile.n_tile_idx, tile.assigned_warp
                ),
            });
        }
        *covered
            .entry((tile.expert_id, tile.n_tile_idx))
            .or_insert(0) += tile.token_count;
    }

    for (e_idx, &ecount) in expert_counts.iter().enumerate() {
        for n_idx in 0..n_tiles {
            let got = covered.get(&(e_idx as u32, n_idx)).copied().unwrap_or(0);
            if got != ecount {
                errors.push(TileVerifyError {
                    kernel: "jagged_dispatch".to_owned(),
                    message: format!(
                        "expert {e_idx} n_tile {n_idx} covered {got} tokens, expected {ecount}"
                    ),
                });
            }
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}
