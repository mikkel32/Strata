//! Milestone 102 — Pure-Safe Value-Guided Latent Monte Carlo Tree Search (`L-MCTS`).
//!
//! Uses JEPA outcome value head predictions `V(h_t) in [0, 1]` to allocate compute strictly
//! to promising latent reasoning branches via PUCT selection + early value pruning (`search_budget`).

/// Configuration for `LatentMctsPlanner` (wired to HTTP `search_budget` parameter).
#[derive(Debug, Clone, Copy)]
pub struct LatentMctsConfig {
    /// Total node expansion budget (`1` = standard greedy decode; `8..64` = value-guided tree search).
    pub search_budget: usize,
    /// Branching factor at each expanded node.
    pub branch_factor: usize,
    /// Exploration constant `c_puct` in `Q(s, a) + c_puct * P(s, a) * sqrt(N(s)) / (1 + N(s, a))`.
    pub c_puct: f32,
    /// Early-prune branches whose JEPA outcome value `V(h_t)` falls strictly below `prune_threshold`.
    pub prune_threshold: f32,
}

impl Default for LatentMctsConfig {
    fn default() -> Self {
        Self {
            search_budget: 8,
            branch_factor: 4,
            c_puct: 1.25,
            prune_threshold: 0.18,
        }
    }
}

/// One node in the latent search tree.
#[derive(Debug, Clone)]
pub struct LatentMctsNode {
    pub id: usize,
    pub parent: Option<usize>,
    pub token_id: u32,
    pub prior_prob: f32,
    pub visits: u32,
    pub value_sum: f32,
    pub leaf_value: f32,
    pub pruned: bool,
    pub children: Vec<usize>,
}

impl LatentMctsNode {
    #[must_use]
    pub fn q_value(&self) -> f32 {
        if self.visits == 0 {
            self.leaf_value
        } else {
            self.value_sum / (self.visits as f32)
        }
    }
}

/// Pure-safe PUCT Latent MCTS planner supporting value-guided pruning & deterministic tie-breaking.
#[derive(Debug, Clone)]
pub struct LatentMctsPlanner {
    pub cfg: LatentMctsConfig,
    pub nodes: Vec<LatentMctsNode>,
    pub pruned_count: usize,
}

impl LatentMctsPlanner {
    #[must_use]
    pub fn new(cfg: LatentMctsConfig, root_value: f32) -> Self {
        Self {
            cfg,
            nodes: vec![LatentMctsNode {
                id: 0,
                parent: None,
                token_id: 0,
                prior_prob: 1.0,
                visits: 1,
                value_sum: root_value,
                leaf_value: root_value,
                pruned: false,
                children: Vec::new(),
            }],
            pruned_count: 0,
        }
    }

    /// Select the highest-PUCT unpruned leaf node for expansion.
    #[must_use]
    pub fn select_leaf(&self) -> usize {
        let mut cur = 0usize;
        while let Some(node) = self.nodes.get(cur) {
            if node.children.is_empty() {
                return cur;
            }
            let parent_sqrt = (node.visits.max(1) as f32).sqrt();
            let mut best_child: Option<usize> = None;
            let mut best_score = f32::NEG_INFINITY;
            for &cid in &node.children {
                if let Some(ch) = self.nodes.get(cid) {
                    if ch.pruned {
                        continue;
                    }
                    let u =
                        self.cfg.c_puct * ch.prior_prob * parent_sqrt / (1.0 + (ch.visits as f32));
                    let score = ch.q_value() + u;
                    if score > best_score {
                        best_score = score;
                        best_child = Some(cid);
                    }
                }
            }
            match best_child {
                Some(next) => cur = next,
                None => return cur,
            }
        }
        cur
    }

    /// Expand `parent_id` with `(token_id, prior_prob, jepa_value)` children and backpropagate values.
    pub fn expand_and_backprop(
        &mut self,
        parent_id: usize,
        candidates: &[(u32, f32, f32)],
    ) -> usize {
        let mut added = 0usize;
        let max_keep = self.cfg.branch_factor.max(1);
        for &(tok, prior, val) in candidates.iter().take(max_keep) {
            let pruned = val < self.cfg.prune_threshold && candidates.len() > 1;
            let cid = self.nodes.len();
            self.nodes.push(LatentMctsNode {
                id: cid,
                parent: Some(parent_id),
                token_id: tok,
                prior_prob: prior.clamp(1.0e-5, 1.0),
                visits: 1,
                value_sum: val,
                leaf_value: val,
                pruned,
                children: Vec::new(),
            });
            if pruned {
                self.pruned_count += 1;
            }
            if let Some(p) = self.nodes.get_mut(parent_id) {
                p.children.push(cid);
            }
            self.backprop(parent_id, val);
            added += 1;
        }
        // Guarantee at least one child remains unpruned so search never deadlocks
        if let Some(p) = self.nodes.get(parent_id) {
            let children_copy = p.children.clone();
            if !children_copy.is_empty()
                && children_copy
                    .iter()
                    .all(|&c| self.nodes.get(c).is_some_and(|n| n.pruned))
                && let Some(&best_c) = children_copy.iter().max_by(|&&a, &&b| {
                    let va = self.nodes.get(a).map_or(0.0, |n| n.leaf_value);
                    let vb = self.nodes.get(b).map_or(0.0, |n| n.leaf_value);
                    va.total_cmp(&vb)
                })
                && let Some(n) = self.nodes.get_mut(best_c)
            {
                n.pruned = false;
                self.pruned_count = self.pruned_count.saturating_sub(1);
            }
        }
        added
    }

    fn backprop(&mut self, mut cur: usize, value: f32) {
        while let Some(node) = self.nodes.get_mut(cur) {
            node.visits = node.visits.saturating_add(1);
            node.value_sum += value;
            match node.parent {
                Some(p) => cur = p,
                None => break,
            }
        }
    }

    /// Return the best token path from root to highest-Q leaf.
    #[must_use]
    pub fn best_trajectory(&self) -> Vec<u32> {
        let mut path = Vec::new();
        let mut cur = 0usize;
        while let Some(node) = self.nodes.get(cur) {
            let mut best_c: Option<usize> = None;
            let mut best_q = f32::NEG_INFINITY;
            for &cid in &node.children {
                if let Some(ch) = self.nodes.get(cid)
                    && !ch.pruned
                {
                    let q = ch.q_value();
                    if q > best_q {
                        best_q = q;
                        best_c = Some(cid);
                    }
                }
            }
            match best_c {
                Some(next) => {
                    if let Some(ch) = self.nodes.get(next) {
                        path.push(ch.token_id);
                    }
                    cur = next;
                }
                None => break,
            }
        }
        path
    }
}
