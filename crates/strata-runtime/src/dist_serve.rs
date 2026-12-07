//! Milestone 59 — Distributed Multi-GPU Serving Engine (`--tp`, `--ep`, Auto P2P vs NCCL
//! AllReduce Dispatcher & Async Expert-Parallel All-to-All Planner).
//!
//! Provides:
//! - [`AllReduceStrategy`] & [`select_allreduce_strategy`]: Automatically picks **One-Shot P2P**
//!   (`<= 64 KiB`, sub-20us direct peer read), **Two-Shot P2P** (`> 64 KiB` on P2P/NVLink-enabled
//!   nodes with `2*(P-1)/P` wire optimality), or **NCCL** fallback across non-P2P topologies.
//! - [`TpShardingPlan`]: Megatron Tensor-Parallel (`--tp`) column-parallel (`QKV`, `Gate+Up`) &
//!   row-parallel (`O`, `Down`) sharding descriptors paired with fused `AllReduce+RMSNorm`.
//! - [`EpDispatchPlan`]: Expert-Parallel (`--ep`) expert-to-rank partitioning & deterministic
//!   All-to-All token dispatch/combine metadata for secondary-stream overlap with local shared
//!   experts.

use crate::RuntimeError;

/// Exact payload byte threshold separating One-Shot vs Two-Shot P2P AllReduce (`64 KiB`).
pub const P2P_ONESHOT_MAX_BYTES: usize = 64 * 1024;

/// Selected collective strategy for a multi-GPU AllReduce call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllReduceStrategy {
    SingleRankNoOp,
    P2pOneShot,
    P2pTwoShot,
    NcclFallback,
}

impl AllReduceStrategy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SingleRankNoOp => "noop",
            Self::P2pOneShot => "p2p_oneshot",
            Self::P2pTwoShot => "p2p_twoshot",
            Self::NcclFallback => "nccl",
        }
    }
}

/// Automatically select optimal AllReduce path based on payload size, world size, and P2P mesh.
#[must_use]
pub const fn select_allreduce_strategy(
    payload_bytes: usize,
    world_size: usize,
    p2p_accessible: bool,
) -> AllReduceStrategy {
    if world_size <= 1 || payload_bytes == 0 {
        return AllReduceStrategy::SingleRankNoOp;
    }
    if p2p_accessible && world_size <= 8 {
        if payload_bytes <= P2P_ONESHOT_MAX_BYTES {
            AllReduceStrategy::P2pOneShot
        } else {
            AllReduceStrategy::P2pTwoShot
        }
    } else {
        AllReduceStrategy::NcclFallback
    }
}

/// Megatron Tensor-Parallel (`--tp`) layer sharding specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TpShardingPlan {
    pub tp_size: usize,
    pub rank: usize,
    pub local_q_heads: usize,
    pub local_kv_heads: usize,
    pub local_ffn_dim: usize,
    pub hidden_size: usize,
    pub fuse_allreduce_rmsnorm: bool,
}

impl TpShardingPlan {
    pub fn build(
        tp_size: usize,
        rank: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        ffn_dim: usize,
        hidden_size: usize,
    ) -> Result<Self, RuntimeError> {
        if tp_size == 0 || rank >= tp_size {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid TP rank {rank} for tp_size={tp_size}"
            )));
        }
        if !num_q_heads.is_multiple_of(tp_size) || !ffn_dim.is_multiple_of(tp_size) {
            return Err(RuntimeError::InvalidArgument(format!(
                "num_q_heads ({num_q_heads}) and ffn_dim ({ffn_dim}) must be divisible by tp_size={tp_size}"
            )));
        }
        let local_kv_heads = if num_kv_heads >= tp_size && num_kv_heads.is_multiple_of(tp_size) {
            num_kv_heads / tp_size
        } else {
            // Replicate KV heads when GQA kv_heads < tp_size (standard Llama/Qwen GQA TP rule).
            num_kv_heads.max(1)
        };
        Ok(Self {
            tp_size,
            rank,
            local_q_heads: num_q_heads / tp_size,
            local_kv_heads,
            local_ffn_dim: ffn_dim / tp_size,
            hidden_size,
            fuse_allreduce_rmsnorm: tp_size > 1,
        })
    }
}

/// Expert-Parallel (`--ep`) All-to-All token dispatch metadata for async overlap with shared expert.
#[derive(Debug, Clone)]
pub struct EpDispatchPlan {
    pub ep_size: usize,
    pub num_experts: usize,
    pub experts_per_rank: usize,
    /// For each routed token slot `t`, the destination EP rank owning `expert_id[t]`.
    pub dest_ranks: Vec<u32>,
    /// For each routed token slot `t`, the dense receive slot index inside `peer_recv[dest_rank]`.
    pub dest_slots: Vec<u32>,
    /// Number of tokens arriving at each EP rank (`len == ep_size`).
    pub recv_counts: Vec<u32>,
}

impl EpDispatchPlan {
    /// Build a deterministic All-to-All dispatch table from routed `expert_ids`.
    pub fn from_expert_ids(
        ep_size: usize,
        num_experts: usize,
        expert_ids: &[u32],
    ) -> Result<Self, RuntimeError> {
        if ep_size == 0 || num_experts == 0 || !num_experts.is_multiple_of(ep_size) {
            return Err(RuntimeError::InvalidArgument(format!(
                "num_experts ({num_experts}) must be positive and divisible by ep_size ({ep_size})"
            )));
        }
        let experts_per_rank = num_experts / ep_size;
        let mut recv_counts = vec![0_u32; ep_size];
        let mut dest_ranks = Vec::with_capacity(expert_ids.len());
        let mut dest_slots = Vec::with_capacity(expert_ids.len());

        for &eid in expert_ids {
            let rank = ((eid as usize) / experts_per_rank).min(ep_size - 1);
            let slot = recv_counts[rank];
            recv_counts[rank] += 1;
            dest_ranks.push(rank as u32);
            dest_slots.push(slot);
        }
        Ok(Self {
            ep_size,
            num_experts,
            experts_per_rank,
            dest_ranks,
            dest_slots,
            recv_counts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_dispatches_p2p_oneshot_twoshot_and_nccl() {
        assert_eq!(
            select_allreduce_strategy(8192, 4, true),
            AllReduceStrategy::P2pOneShot
        );
        assert_eq!(
            select_allreduce_strategy(65_536, 4, true),
            AllReduceStrategy::P2pOneShot
        );
        assert_eq!(
            select_allreduce_strategy(65_540, 4, true),
            AllReduceStrategy::P2pTwoShot
        );
        assert_eq!(
            select_allreduce_strategy(16_384, 4, false),
            AllReduceStrategy::NcclFallback
        );
        assert_eq!(
            select_allreduce_strategy(16_384, 1, true),
            AllReduceStrategy::SingleRankNoOp
        );
    }

    #[test]
    fn builds_tp_and_ep_plans() {
        let tp = TpShardingPlan::build(4, 2, 32, 8, 8192, 4096).unwrap();
        assert_eq!(tp.local_q_heads, 8);
        assert_eq!(tp.local_kv_heads, 2);
        assert_eq!(tp.local_ffn_dim, 2048);
        assert!(tp.fuse_allreduce_rmsnorm);

        let ep = EpDispatchPlan::from_expert_ids(4, 16, &[0, 5, 11, 15, 2, 7]).unwrap();
        assert_eq!(ep.dest_ranks, vec![0, 1, 2, 3, 0, 1]);
        assert_eq!(ep.dest_slots, vec![0, 0, 0, 0, 1, 1]);
        assert_eq!(ep.recv_counts, vec![2, 2, 1, 1]);
    }
}
