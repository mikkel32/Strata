//! Milestone 102 — Pure-Safe Rust AST & Call-Graph CSR Extractor (`Modality 4`).
//!
//! Extracts structural symbol nodes (`fn`, `struct`, `enum`, `trait`, `impl`, `mod`, `const`)
//! and directed call/containment edges from real Rust `.rs` source into compact CSR tensors
//! `(node_kinds, node_hashes, row_offsets, col_indices, t_row_offsets, t_col_indices)` for
//! M102's zero-spill GPU `strata_rt_mm_ast_pool_{fwd,bwd}` GNN encoder.

use std::collections::BTreeMap;

/// Structural AST node categories encoded as discrete IDs (`0..8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum AstNodeKind {
    Module = 0,
    Function = 1,
    Struct = 2,
    Enum = 3,
    Trait = 4,
    Impl = 5,
    Const = 6,
    CallRef = 7,
}

/// Extracted Rust AST & Call-Graph in forward + transpose CSR representation.
#[derive(Debug, Clone)]
pub struct AstCallGraphCsr {
    pub node_names: Vec<String>,
    pub node_kinds: Vec<u32>,
    pub node_hashes: Vec<u64>,
    pub row_offsets: Vec<u32>,
    pub col_indices: Vec<u32>,
    pub t_row_offsets: Vec<u32>,
    pub t_col_indices: Vec<u32>,
}

fn fnv1a_64(text: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in text.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn extract_ident_after<'a>(line: &'a str, kw: &str) -> Option<&'a str> {
    let pos = line.find(kw)?;
    let rest = line[pos + kw.len()..].trim_start();
    let end = rest
        .bytes()
        .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
        .count();
    if end == 0 { None } else { Some(&rest[..end]) }
}

/// Parse a Rust source file into an AST + Call-Graph forward/transpose CSR tensor bundle.
#[must_use]
pub fn extract_rust_ast_call_graph(module_name: &str, source: &str) -> AstCallGraphCsr {
    let mut node_names = vec![module_name.to_owned()];
    let mut node_kinds = vec![AstNodeKind::Module as u32];
    let mut node_hashes = vec![fnv1a_64(module_name)];
    let mut name_to_id: BTreeMap<String, usize> = BTreeMap::new();
    name_to_id.insert(module_name.to_owned(), 0);

    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut fn_spans: Vec<(usize, usize, usize)> = Vec::new(); // (node_id, start_line, end_line)

    let lines: Vec<&str> = source.lines().collect();
    let mut cur_fn: Option<(usize, usize, i32)> = None;

    for (line_idx, raw_line) in lines.iter().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("//") {
            continue;
        }
        let decl = extract_ident_after(trimmed, "fn ")
            .map(|n| (n, AstNodeKind::Function))
            .or_else(|| extract_ident_after(trimmed, "struct ").map(|n| (n, AstNodeKind::Struct)))
            .or_else(|| extract_ident_after(trimmed, "enum ").map(|n| (n, AstNodeKind::Enum)))
            .or_else(|| extract_ident_after(trimmed, "trait ").map(|n| (n, AstNodeKind::Trait)))
            .or_else(|| extract_ident_after(trimmed, "const ").map(|n| (n, AstNodeKind::Const)))
            .or_else(|| extract_ident_after(trimmed, "impl ").map(|n| (n, AstNodeKind::Impl)));

        if let Some((ident, kind)) = decl {
            let id = if let Some(&existing) = name_to_id.get(ident) {
                existing
            } else {
                let new_id = node_names.len();
                node_names.push(ident.to_owned());
                node_kinds.push(kind as u32);
                node_hashes.push(fnv1a_64(ident));
                name_to_id.insert(ident.to_owned(), new_id);
                new_id
            };
            if id != 0 {
                edges.push((0, id));
                edges.push((id, 0));
            }
            if kind == AstNodeKind::Function {
                if let Some((prev_id, prev_start, _)) = cur_fn.take() {
                    fn_spans.push((prev_id, prev_start, line_idx));
                }
                cur_fn = Some((id, line_idx, 0));
            }
        }
        if let Some((fid, start, mut depth)) = cur_fn {
            for b in trimmed.bytes() {
                if b == b'{' {
                    depth += 1;
                } else if b == b'}' {
                    depth -= 1;
                }
            }
            if depth <= 0 && trimmed.contains('}') {
                fn_spans.push((fid, start, line_idx + 1));
                cur_fn = None;
            } else {
                cur_fn = Some((fid, start, depth));
            }
        }
    }
    if let Some((fid, start, _)) = cur_fn {
        fn_spans.push((fid, start, lines.len()));
    }

    // Extract intra-file function call edges `caller -> callee`
    for &(caller_id, start, end) in &fn_spans {
        let end_clamped = end.min(lines.len());
        for line in &lines[start..end_clamped] {
            let bytes = line.as_bytes();
            let mut i = 0usize;
            while i < bytes.len() {
                if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                    let s = i;
                    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
                    {
                        i += 1;
                    }
                    if i < bytes.len() && bytes[i] == b'(' {
                        let sym = &line[s..i];
                        if let Some(&callee_id) = name_to_id.get(sym)
                            && callee_id != caller_id
                        {
                            edges.push((caller_id, callee_id));
                        }
                    }
                } else {
                    i += 1;
                }
            }
        }
    }

    let n = node_names.len();
    edges.sort_unstable();
    edges.dedup();

    let (row_offsets, col_indices) = build_csr(n, &edges);
    let mut rev_edges: Vec<(usize, usize)> = edges.iter().map(|&(u, v)| (v, u)).collect();
    rev_edges.sort_unstable();
    rev_edges.dedup();
    let (t_row_offsets, t_col_indices) = build_csr(n, &rev_edges);

    AstCallGraphCsr {
        node_names,
        node_kinds,
        node_hashes,
        row_offsets,
        col_indices,
        t_row_offsets,
        t_col_indices,
    }
}

fn build_csr(n: usize, edges: &[(usize, usize)]) -> (Vec<u32>, Vec<u32>) {
    let mut counts = vec![0u32; n];
    for &(u, _) in edges {
        if u < n {
            counts[u] = counts[u].saturating_add(1);
        }
    }
    let mut row_off = Vec::with_capacity(n + 1);
    let mut acc = 0u32;
    row_off.push(0);
    for &c in &counts {
        acc = acc.saturating_add(c);
        row_off.push(acc);
    }
    let mut col_idx = vec![0u32; acc as usize];
    let mut cursor = row_off[..n].to_vec();
    for &(u, v) in edges {
        if u < n {
            let pos = cursor[u] as usize;
            if pos < col_idx.len() {
                col_idx[pos] = v as u32;
                cursor[u] = cursor[u].saturating_add(1);
            }
        }
    }
    (row_off, col_idx)
}
