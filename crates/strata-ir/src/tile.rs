use std::fmt::{self, Write};

use strata_types::{DType, DimExpr, DimParam, Shape};

use crate::ir::UnaryOp;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TileBufId(pub u32);

impl fmt::Display for TileBufId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sram{}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TileRegId(pub u32);

impl fmt::Display for TileRegId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "reg{}", self.0)
    }
}

/// Concrete hardware tiling & software-pipelining schedule chosen by roofline auto-search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileSchedule {
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub split_k: u32,
    pub pipe_stages: u32,
    pub warps_per_cta: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileParam {
    pub name: String,
    pub dtype: DType,
    pub shape: Shape,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SramRingBuffer {
    pub id: TileBufId,
    pub name: String,
    pub dtype: DType,
    pub tile_rows: u32,
    pub tile_cols: u32,
    pub stages: u32,
}

impl SramRingBuffer {
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        let elems_per_stage = u64::from(self.tile_rows) * u64::from(self.tile_cols);
        self.dtype.storage_bytes(elems_per_stage) * u64::from(self.stages)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegTile {
    pub id: TileRegId,
    pub name: String,
    pub dtype: DType,
    pub rows: u32,
    pub cols: u32,
}

/// Fused epilogue operation executed directly on register accumulators without HBM round-trips.
#[derive(Debug, Clone, PartialEq)]
pub enum EpilogueOp {
    AddBiasParam { param_index: usize },
    AddScalar { scalar: f64 },
    MulScalar { scalar: f64 },
    Unary(UnaryOp),
    Cast(DType),
}

/// Exhaustively matched `TileIR` operations for async-pipelined tiled GPU execution.
#[derive(Debug, Clone, PartialEq)]
pub enum TileOp {
    AsyncCopyHbmToSram {
        param_index: usize,
        dst_ring: TileBufId,
        stage: u32,
    },
    WaitGroup {
        pending: u32,
    },
    BarrierSync,
    LoadSramToReg {
        src_ring: TileBufId,
        stage: u32,
        dst_reg: TileRegId,
    },
    UnpackSubByteInReg {
        src_reg: TileRegId,
        dst_reg: TileRegId,
        src_dtype: DType,
        dst_dtype: DType,
    },
    TileMma {
        a_reg: TileRegId,
        b_reg: TileRegId,
        acc_reg: TileRegId,
    },
    FusedEpilogue {
        acc_reg: TileRegId,
        op: EpilogueOp,
    },
    StoreRegToSram {
        src_reg: TileRegId,
        dst_ring: TileBufId,
        stage: u32,
    },
    StoreSramToHbm {
        src_ring: TileBufId,
        stage: u32,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct TileKernel {
    pub name: String,
    pub dim_params: Vec<DimParam>,
    pub params: Vec<TileParam>,
    pub out_dtype: DType,
    pub out_shape: Shape,
    pub dim_m: DimExpr,
    pub dim_k: DimExpr,
    pub dim_n: DimExpr,
    pub schedule: TileSchedule,
    pub sram_rings: Vec<SramRingBuffer>,
    pub reg_tiles: Vec<RegTile>,
    pub k_loop_ops: Vec<TileOp>,
    pub epilogue_ops: Vec<TileOp>,
}

impl TileKernel {
    #[must_use]
    pub fn total_sram_bytes(&self) -> u64 {
        self.sram_rings
            .iter()
            .map(SramRingBuffer::total_bytes)
            .sum()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TileModule {
    pub kernels: Vec<TileKernel>,
}

/// Single warp-assigned tile of a zero-padding `Jagged` grouped GEMM (`expert_id` slice).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JaggedWorkTile {
    pub expert_id: u32,
    pub token_offset: u32,
    pub token_count: u32,
    pub n_tile_idx: u32,
    pub assigned_warp: u32,
}

/// Warp-balanced `TileIR` work-distribution schedule across uneven tokens-per-expert loads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JaggedDispatchPlan {
    pub num_experts: u32,
    pub tile_m: u32,
    pub tile_n: u32,
    pub num_warps: u32,
    pub total_tiles: u32,
    pub active_experts: u32,
    pub max_warp_load: u32,
    pub min_warp_load: u32,
    pub tiles: Vec<JaggedWorkTile>,
}

/// Build a zero-padding, warp-balanced LPT (Longest-Processing-Time-first) tile schedule
/// for grouped MoE GEMM with uneven token counts per expert. Empty experts emit zero tiles.
#[must_use]
pub fn schedule_jagged_work_tiles(
    expert_counts: &[u32],
    hidden_out: u32,
    tile_m: u32,
    tile_n: u32,
    num_warps: u32,
) -> JaggedDispatchPlan {
    let tm = tile_m.max(1);
    let tn = tile_n.max(1);
    let warps = num_warps.max(1);
    let n_tiles = hidden_out.div_ceil(tn).max(1);

    let mut raw_tiles = Vec::new();
    let mut active_experts = 0_u32;
    for (e_idx, &count) in expert_counts.iter().enumerate() {
        if count == 0 {
            continue;
        }
        active_experts += 1;
        let mut offset = 0_u32;
        while offset < count {
            let chunk = (count - offset).min(tm);
            for n_idx in 0..n_tiles {
                raw_tiles.push(JaggedWorkTile {
                    expert_id: e_idx as u32,
                    token_offset: offset,
                    token_count: chunk,
                    n_tile_idx: n_idx,
                    assigned_warp: 0,
                });
            }
            offset += chunk;
        }
    }

    // LPT greedy bin-packing: place heaviest token tiles first on the least-loaded warp.
    raw_tiles.sort_by(|a, b| {
        b.token_count
            .cmp(&a.token_count)
            .then_with(|| a.expert_id.cmp(&b.expert_id))
            .then_with(|| a.token_offset.cmp(&b.token_offset))
            .then_with(|| a.n_tile_idx.cmp(&b.n_tile_idx))
    });

    let mut warp_loads = vec![0_u32; warps as usize];
    for tile in &mut raw_tiles {
        let mut best_warp = 0_usize;
        let mut best_load = u32::MAX;
        for (w, &load) in warp_loads.iter().enumerate() {
            if load < best_load {
                best_load = load;
                best_warp = w;
            }
        }
        tile.assigned_warp = best_warp as u32;
        warp_loads[best_warp] = warp_loads[best_warp].saturating_add(tile.token_count);
    }

    let max_warp_load = warp_loads.iter().copied().max().unwrap_or(0);
    let min_warp_load = warp_loads.iter().copied().min().unwrap_or(0);
    JaggedDispatchPlan {
        num_experts: expert_counts.len() as u32,
        tile_m: tm,
        tile_n: tn,
        num_warps: warps,
        total_tiles: raw_tiles.len() as u32,
        active_experts,
        max_warp_load,
        min_warp_load,
        tiles: raw_tiles,
    }
}

/// Format a `TileIR` module deterministically into human-readable tiled schedule text.
#[must_use]
pub fn print_tile_module(module: &TileModule) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "tile_module {{");
    for k in &module.kernels {
        let dims_hdr = if k.dim_params.is_empty() {
            String::new()
        } else {
            let names = k
                .dim_params
                .iter()
                .map(|d| d.name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            format!("<{names}>")
        };
        let params = k
            .params
            .iter()
            .enumerate()
            .map(|(i, p)| {
                format!(
                    "%p{i}: Tensor<{}, {}, HBM>",
                    p.dtype,
                    p.shape.format_with(&k.dim_params)
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(
            out,
            "  tile_kernel @{}{dims_hdr}({params}) -> Tensor<{}, {}, HBM>",
            k.name,
            k.out_dtype,
            k.out_shape.format_with(&k.dim_params)
        );
        let _ = writeln!(
            out,
            "    schedule(tile_m={}, tile_n={}, tile_k={}, split_k={}, pipe(stages: {}), warps={}, sram={}B) {{",
            k.schedule.tile_m,
            k.schedule.tile_n,
            k.schedule.tile_k,
            k.schedule.split_k,
            k.schedule.pipe_stages,
            k.schedule.warps_per_cta,
            k.total_sram_bytes()
        );
        for ring in &k.sram_rings {
            let _ = writeln!(
                out,
                "    sram_ring {} ({}): Tensor<{}, [{}, {}], SRAM> x {} stages ({}B)",
                ring.id,
                ring.name,
                ring.dtype,
                ring.tile_rows,
                ring.tile_cols,
                ring.stages,
                ring.total_bytes()
            );
        }
        for reg in &k.reg_tiles {
            let _ = writeln!(
                out,
                "    reg_tile {} ({}): Tensor<{}, [{}, {}], REG>",
                reg.id, reg.name, reg.dtype, reg.rows, reg.cols
            );
        }
        let _ = writeln!(
            out,
            "    for_k_tile in 0..{} step {} {{",
            k.dim_k.format_with(&k.dim_params),
            k.schedule.tile_k
        );
        for op in &k.k_loop_ops {
            let _ = writeln!(out, "      {}", fmt_tile_op(op));
        }
        let _ = writeln!(out, "    }}");
        let _ = writeln!(out, "    epilogue {{");
        for op in &k.epilogue_ops {
            let _ = writeln!(out, "      {}", fmt_tile_op(op));
        }
        let _ = writeln!(out, "    }}");
        let _ = writeln!(out, "  }}");
    }
    let _ = writeln!(out, "}}");
    out
}

fn fmt_tile_op(op: &TileOp) -> String {
    match op {
        TileOp::AsyncCopyHbmToSram {
            param_index,
            dst_ring,
            stage,
        } => format!("cp.async %p{param_index} -> {dst_ring}[stage {stage}]"),
        TileOp::WaitGroup { pending } => format!("cp.async.wait_group {pending}"),
        TileOp::BarrierSync => "bar.sync".to_owned(),
        TileOp::LoadSramToReg {
            src_ring,
            stage,
            dst_reg,
        } => format!("ld.sram {src_ring}[stage {stage}] -> {dst_reg}"),
        TileOp::UnpackSubByteInReg {
            src_reg,
            dst_reg,
            src_dtype,
            dst_dtype,
        } => format!("unpack.reg<{src_dtype}->{dst_dtype}> {src_reg} -> {dst_reg}"),
        TileOp::TileMma {
            a_reg,
            b_reg,
            acc_reg,
        } => format!("mma.tile {acc_reg} += {a_reg} @ {b_reg}"),
        TileOp::FusedEpilogue { acc_reg, op } => match op {
            EpilogueOp::AddBiasParam { param_index } => {
                format!("epilogue.add_bias {acc_reg}, %p{param_index}")
            }
            EpilogueOp::AddScalar { scalar } => format!("epilogue.add_scalar {acc_reg}, {scalar}"),
            EpilogueOp::MulScalar { scalar } => format!("epilogue.mul_scalar {acc_reg}, {scalar}"),
            EpilogueOp::Unary(u) => format!("epilogue.{u} {acc_reg}"),
            EpilogueOp::Cast(dt) => format!("epilogue.cast<{dt}> {acc_reg}"),
        },
        TileOp::StoreRegToSram {
            src_reg,
            dst_ring,
            stage,
        } => format!("st.sram {src_reg} -> {dst_ring}[stage {stage}]"),
        TileOp::StoreSramToHbm { src_ring, stage } => {
            format!("st.hbm {src_ring}[stage {stage}] -> %out")
        }
    }
}
