//! Milestone 22 — Deterministic Seeded Adversarial Differential Compiler Fuzzer Generator.
//!
//! Produces structurally diverse, type-valid, numerically well-conditioned `.str` programs
//! spanning 8 distinct compiler-stressing families: deep fan-out elementwise DAGs,
//! matmul/transpose/reduction chains, layout surgery, bounded `for`-loop recurrences,
//! packed `t1.58` STE graphs, sparse `Jagged` MoE routing, multi-layer remat MLPs,
//! and adversarial prime-shape / self-aliasing / dual-accumulator loop edge cases.

use std::fmt::Write;

/// A deterministically generated `.str` program plus well-conditioned host inputs.
#[derive(Debug, Clone)]
pub struct FuzzProgram {
    pub seed: u64,
    pub family: &'static str,
    pub fn_name: String,
    pub source: String,
    pub arg_shapes: Vec<Vec<usize>>,
    pub arg_values: Vec<Vec<f32>>,
    pub vram_cap_bytes: u64,
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn f32_signed(&mut self, scale: f32) -> f32 {
        let bits = (self.next_u64() & 0xFFFF) as f32 / 65535.0;
        (bits * 2.0 - 1.0) * scale
    }

    fn vec_f32(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.f32_signed(scale)).collect()
    }
}

/// Generate a deterministic valid `.str` program + well-conditioned inputs for `seed`.
#[must_use]
pub fn generate_fuzz_program(seed: u64) -> FuzzProgram {
    let mut rng = Rng::new(seed);
    match seed % 8 {
        0 => gen_deep_fanout_elem(seed, &mut rng),
        1 => gen_matmul_transpose_reduce(seed, &mut rng),
        2 => gen_layout_surgery(seed, &mut rng),
        3 => gen_bounded_for_loop(seed, &mut rng),
        4 => gen_t158_ste_graph(seed, &mut rng),
        5 => gen_jagged_moe_graph(seed, &mut rng),
        6 => gen_multilayer_remat_mlp(seed, &mut rng),
        _ => gen_adversarial_edge_cases(seed, &mut rng),
    }
}

fn gen_deep_fanout_elem(seed: u64, rng: &mut Rng) -> FuzzProgram {
    const UNARIES: [&str; 8] = ["silu", "gelu", "tanh", "relu", "neg", "sin", "cos", "exp"];
    const BINARIES: [&str; 3] = ["add", "sub", "mul"];
    let rows = [2_usize, 3, 4, 6][rng.range(4)];
    let cols = [2_usize, 3, 4, 5][rng.range(4)];
    let depth = 5 + rng.range(6);
    let fn_name = format!("fuzz_elem_{seed}");

    let mut src = format!(
        "fn {fn_name}(\n    x_hbm: Tensor<f32, [{rows}, {cols}], HBM>,\n    y_hbm: Tensor<f32, [{rows}, {cols}], HBM>,\n) -> Tensor<f32, [1, 1], HBM> {{\n    let n0 = load_reg(load_sram(x_hbm));\n    let n1 = load_reg(load_sram(y_hbm));\n"
    );
    let mut count = 2_usize;
    for step in 0..depth {
        let (a, b) = (rng.range(count), rng.range(count));
        match rng.range(5) {
            0 => {
                let op = UNARIES[rng.range(UNARIES.len())];
                if op == "exp" {
                    let _ = writeln!(
                        src,
                        "    let n{count} = exp(mul(tanh(n{a}), fill<f32, [{rows}, {cols}], REG>(0.35)));"
                    );
                } else {
                    let _ = writeln!(src, "    let n{count} = {op}(n{a});");
                }
            }
            1 | 2 => {
                let op = BINARIES[rng.range(BINARIES.len())];
                let _ = writeln!(
                    src,
                    "    let n{count} = mul({op}(n{a}, n{b}), fill<f32, [{rows}, {cols}], REG>(0.5));"
                );
            }
            3 => {
                let _ = writeln!(
                    src,
                    "    let pos{step} = add(mul(n{a}, n{a}), fill<f32, [{rows}, {cols}], REG>(0.85));\n    let n{count} = add(rsqrt(pos{step}), mul(log(pos{step}), fill<f32, [{rows}, {cols}], REG>(0.25)));"
                );
            }
            _ => {
                let _ = writeln!(
                    src,
                    "    let den{step} = add(mul(n{b}, n{b}), fill<f32, [{rows}, {cols}], REG>(1.25));\n    let n{count} = div(n{a}, den{step});"
                );
            }
        }
        count += 1;
    }
    let (last, prev) = (count - 1, count - 2);
    let _ = writeln!(
        src,
        "    let mix = add(add(n{last}, n{prev}), mul(add(n0, n1), fill<f32, [{rows}, {cols}], REG>(0.15)));\n    let s0 = reduce_sum(mix, 0);\n    let s1 = reduce_sum(s0, 1);\n    return store_hbm(store_sram(s1));\n}}"
    );

    FuzzProgram {
        seed,
        family: "deep_fanout_elem",
        fn_name,
        source: src,
        arg_shapes: vec![vec![rows, cols], vec![rows, cols]],
        arg_values: vec![rng.vec_f32(rows * cols, 0.6), rng.vec_f32(rows * cols, 0.6)],
        vram_cap_bytes: (rows * cols * 4 * 2) as u64,
    }
}

fn gen_matmul_transpose_reduce(seed: u64, rng: &mut Rng) -> FuzzProgram {
    let (m, k, n) = (
        [2_usize, 4, 6][rng.range(3)],
        [2_usize, 3, 4][rng.range(3)],
        [2_usize, 3, 4][rng.range(3)],
    );
    let fn_name = format!("fuzz_mm_red_{seed}");
    let act1 = ["silu", "gelu", "tanh"][rng.range(3)];
    let act2 = ["silu", "tanh", "relu"][rng.range(3)];
    let use_trans = rng.range(2) == 0;
    let (b_dims, mm_expr, b_shape) = if use_trans {
        (format!("[{n}, {k}]"), "matmul(a, transpose(b))", vec![n, k])
    } else {
        (format!("[{k}, {n}]"), "matmul(a, b)", vec![k, n])
    };
    let source = format!(
        "fn {fn_name}(
    a_hbm: Tensor<f32, [{m}, {k}], HBM>,
    b_hbm: Tensor<f32, {b_dims}, HBM>,
    bias_hbm: Tensor<f32, [1, {n}], HBM>,
) -> Tensor<f32, [1, 1], HBM> {{
    let a = load_reg(load_sram(a_hbm));
    let b = load_reg(load_sram(b_hbm));
    let bias = load_reg(load_sram(bias_hbm));
    let mm = {mm_expr};
    let h0 = {act1}(add(mm, broadcast<[{m}, {n}]>(bias)));
    let mu = reduce_mean(h0, 1);
    let centered = sub(h0, broadcast<[{m}, {n}]>(mu));
    let var = add(reduce_mean(mul(centered, centered), 1), fill<f32, [{m}, 1], REG>(0.25));
    let norm = mul(centered, broadcast<[{m}, {n}]>(rsqrt(var)));
    let out = {act2}(add(norm, mul(mm, fill<f32, [{m}, {n}], REG>(0.2))));
    let loss = reduce_sum(reduce_sum(mul(out, out), 0), 1);
    return store_hbm(store_sram(loss));
}}\n"
    );
    FuzzProgram {
        seed,
        family: "matmul_transpose_reduce",
        fn_name,
        source,
        arg_shapes: vec![vec![m, k], b_shape, vec![1, n]],
        arg_values: vec![
            rng.vec_f32(m * k, 0.5),
            rng.vec_f32(k * n, 0.5),
            rng.vec_f32(n, 0.3),
        ],
        vram_cap_bytes: (m * n * 4 * 2) as u64,
    }
}

fn gen_layout_surgery(seed: u64, rng: &mut Rng) -> FuzzProgram {
    let r = [2_usize, 4][rng.range(2)];
    let fn_name = format!("fuzz_layout_{seed}");
    let act = ["silu", "gelu", "tanh"][rng.range(3)];
    let source = format!(
        "fn {fn_name}(
    a_hbm: Tensor<f32, [{r}, 4], HBM>,
    b_hbm: Tensor<f32, [{r}, 2], HBM>,
) -> Tensor<f32, [1, 1], HBM> {{
    let a = load_reg(load_sram(a_hbm));
    let b = load_reg(load_sram(b_hbm));
    let s0 = slice(a, 1, 0, 2);
    let s1 = slice(a, 1, 2, 2);
    let mix = add(s0, {act}(s1));
    let cat = concat(mix, b, 1);
    let reshaped = reshape<[4, {r}]>(cat);
    let tr = transpose(reshaped);
    let mu = reduce_mean(tr, 1);
    let diff = sub(tr, broadcast<[{r}, 4]>(mu));
    let sq = mul(diff, diff);
    let row_mx = reduce_max(sq, 1);
    let loss = reduce_sum(add(row_mx, mu), 0);
    return store_hbm(store_sram(loss));
}}\n"
    );
    let mut a_vals = rng.vec_f32(r * 4, 0.55);
    for (i, v) in a_vals.iter_mut().enumerate() {
        *v += (i as f32) * 0.031;
    }
    let mut b_vals = rng.vec_f32(r * 2, 0.55);
    for (i, v) in b_vals.iter_mut().enumerate() {
        *v -= (i as f32) * 0.027;
    }
    FuzzProgram {
        seed,
        family: "layout_surgery",
        fn_name,
        source,
        arg_shapes: vec![vec![r, 4], vec![r, 2]],
        arg_values: vec![a_vals, b_vals],
        vram_cap_bytes: (r * 4 * 4 * 2) as u64,
    }
}

fn gen_bounded_for_loop(seed: u64, rng: &mut Rng) -> FuzzProgram {
    let b = [2_usize, 3, 4][rng.range(3)];
    let d = [2_usize, 4][rng.range(2)];
    let steps = 2 + rng.range(3);
    let act = ["tanh", "silu", "gelu"][rng.range(3)];
    let fn_name = format!("fuzz_loop_{seed}");
    let source = format!(
        "fn {fn_name}(
    x_hbm: Tensor<f32, [{b}, {d}], HBM>,
    w_hbm: Tensor<f32, [{d}, {d}], HBM>,
) -> Tensor<f32, [1, 1], HBM> {{
    let x = load_reg(load_sram(x_hbm));
    let w = load_reg(load_sram(w_hbm));
    let h_final = for t in 0..{steps} init(h = x) {{
        let proj = {act}(matmul(h, w));
        let next = add(mul(h, fill<f32, [{b}, {d}], REG>(0.7)), mul(proj, fill<f32, [{b}, {d}], REG>(0.3)));
        yield next;
    }};
    let loss = reduce_sum(reduce_sum(mul(h_final, h_final), 0), 1);
    return store_hbm(store_sram(loss));
}}\n"
    );
    FuzzProgram {
        seed,
        family: "bounded_for_loop",
        fn_name,
        source,
        arg_shapes: vec![vec![b, d], vec![d, d]],
        arg_values: vec![rng.vec_f32(b * d, 0.5), rng.vec_f32(d * d, 0.4)],
        vram_cap_bytes: (b * d * 4 * 2) as u64,
    }
}

fn gen_t158_ste_graph(seed: u64, rng: &mut Rng) -> FuzzProgram {
    let (m, k, n) = (
        [2_usize, 4][rng.range(2)],
        [4_usize, 6][rng.range(2)],
        [2_usize, 4][rng.range(2)],
    );
    let act = ["silu", "gelu", "tanh"][rng.range(3)];
    let fn_name = format!("fuzz_t158_{seed}");
    let source = format!(
        "fn {fn_name}(
    x_hbm: Tensor<f32, [{m}, {k}], HBM>,
    w_hbm: Tensor<f32, [{k}, {n}], HBM>,
) -> Tensor<f32, [1, 1], HBM> {{
    let x = load_reg(load_sram(x_hbm));
    let w = load_reg(load_sram(w_hbm));
    let w_q = unpack<f32>(pack_t158(w));
    let y = {act}(matmul(x, w_q));
    let loss = reduce_sum(reduce_sum(mul(y, y), 0), 1);
    return store_hbm(store_sram(loss));
}}\n"
    );
    let w_vals: Vec<f32> = (0..k * n)
        .map(|_| match rng.range(3) {
            0 => -0.92 + rng.f32_signed(0.05),
            1 => rng.f32_signed(0.08),
            _ => 0.92 + rng.f32_signed(0.05),
        })
        .collect();
    FuzzProgram {
        seed,
        family: "t158_ste_graph",
        fn_name,
        source,
        arg_shapes: vec![vec![m, k], vec![k, n]],
        arg_values: vec![rng.vec_f32(m * k, 0.5), w_vals],
        vram_cap_bytes: (m * n * 4 * 2) as u64,
    }
}

fn gen_jagged_moe_graph(seed: u64, rng: &mut Rng) -> FuzzProgram {
    let t = [4_usize, 6][rng.range(2)];
    let e = 4_usize;
    let d_in = [4_usize, 6][rng.range(2)];
    let d_out = [4_usize, 6][rng.range(2)];
    let act = ["silu", "gelu", "tanh"][rng.range(3)];
    let fn_name = format!("fuzz_jagged_moe_{seed}");
    let source = format!(
        "fn {fn_name}(
    x_hbm: Tensor<f32, [{t}, {d_in}], HBM>,
    logits_hbm: Tensor<f32, [{t}, {e}], HBM>,
    w_hbm: Tensor<f32, [{e}, {d_in}, {d_out}], HBM>,
) -> Tensor<f32, [1, 1], HBM> {{
    let x = load_reg(load_sram(x_hbm));
    let logits = load_reg(load_sram(logits_hbm));
    let w = load_reg(load_sram(w_hbm));
    let route = route_topk(logits, 2);
    let routed = jagged_gather(x, route);
    let h = {act}(grouped_matmul(routed, w));
    let combined = jagged_scatter_add(h, route);
    let loss = reduce_sum(reduce_sum(mul(combined, combined), 0), 1);
    return store_hbm(store_sram(loss));
}}\n"
    );
    let mut logits = Vec::with_capacity(t * e);
    for tok in 0..t {
        let perm = (tok + rng.range(e)) % e;
        for exp in 0..e {
            logits.push(((exp + perm) % e) as f32 * 0.45 - 0.6 + rng.f32_signed(0.05));
        }
    }
    FuzzProgram {
        seed,
        family: "jagged_moe_graph",
        fn_name,
        source,
        arg_shapes: vec![vec![t, d_in], vec![t, e], vec![e, d_in, d_out]],
        arg_values: vec![
            rng.vec_f32(t * d_in, 0.45),
            logits,
            rng.vec_f32(e * d_in * d_out, 0.35),
        ],
        vram_cap_bytes: (t * d_out * 4 * 2) as u64,
    }
}

fn gen_multilayer_remat_mlp(seed: u64, rng: &mut Rng) -> FuzzProgram {
    let b = [2_usize, 4][rng.range(2)];
    let d = [4_usize, 6][rng.range(2)];
    let act1 = ["silu", "gelu"][rng.range(2)];
    let act2 = ["tanh", "silu"][rng.range(2)];
    let fn_name = format!("fuzz_mlp_{seed}");
    let source = format!(
        "fn {fn_name}(
    x_hbm: Tensor<f32, [{b}, {d}], HBM>,
    w1_hbm: Tensor<f32, [{d}, {d}], HBM>,
    w2_hbm: Tensor<f32, [{d}, {d}], HBM>,
    w3_hbm: Tensor<f32, [{d}, {d}], HBM>,
) -> Tensor<f32, [1, 1], HBM> {{
    let x = load_reg(load_sram(x_hbm));
    let w1 = load_reg(load_sram(w1_hbm));
    let w2 = load_reg(load_sram(w2_hbm));
    let w3 = load_reg(load_sram(w3_hbm));
    let h1 = add(x, {act1}(matmul(x, w1)));
    let rms1 = rsqrt(add(reduce_mean(mul(h1, h1), 1), fill<f32, [{b}, 1], REG>(0.2)));
    let n1 = mul(h1, broadcast<[{b}, {d}]>(rms1));
    let h2 = add(n1, {act2}(matmul(n1, w2)));
    let h3 = add(h2, silu(matmul(h2, w3)));
    let loss = reduce_sum(reduce_sum(mul(h3, h3), 0), 1);
    return store_hbm(store_sram(loss));
}}\n"
    );
    FuzzProgram {
        seed,
        family: "multilayer_remat_mlp",
        fn_name,
        source,
        arg_shapes: vec![vec![b, d], vec![d, d], vec![d, d], vec![d, d]],
        arg_values: vec![
            rng.vec_f32(b * d, 0.5),
            rng.vec_f32(d * d, 0.35),
            rng.vec_f32(d * d, 0.35),
            rng.vec_f32(d * d, 0.35),
        ],
        vram_cap_bytes: (b * d * 4) as u64,
    }
}

fn gen_adversarial_edge_cases(seed: u64, rng: &mut Rng) -> FuzzProgram {
    let m = [3_usize, 5, 7][rng.range(3)];
    let k = [3_usize, 5, 7][rng.range(3)];
    let steps = 2 + rng.range(2);
    let act = ["silu", "gelu", "tanh"][rng.range(3)];
    let fn_name = format!("fuzz_edge_{seed}");
    let source = format!(
        "fn {fn_name}(
    x_hbm: Tensor<f32, [{m}, {k}], HBM>,
    w_hbm: Tensor<f32, [{m}, {m}], HBM>,
) -> Tensor<f32, [1, 1], HBM> {{
    let x = load_reg(load_sram(x_hbm));
    let w = load_reg(load_sram(w_hbm));
    let gram = matmul(x, transpose(x));
    let (a_fin, b_fin) = for t in 0..{steps} init(a = gram, b = w) {{
        let ab = {act}(matmul(a, b));
        let a_next = add(mul(a, fill<f32, [{m}, {m}], REG>(0.65)), mul(ab, fill<f32, [{m}, {m}], REG>(0.25)));
        let b_next = sub(b, mul(tanh(ab), fill<f32, [{m}, {m}], REG>(0.1)));
        yield (a_next, b_next);
    }};
    let diff = sub(a_fin, b_fin);
    let loss = reduce_sum(reduce_sum(mul(diff, diff), 0), 1);
    return store_hbm(store_sram(loss));
}}\n"
    );
    FuzzProgram {
        seed,
        family: "adversarial_edge_cases",
        fn_name,
        source,
        arg_shapes: vec![vec![m, k], vec![m, m]],
        arg_values: vec![rng.vec_f32(m * k, 0.45), rng.vec_f32(m * m, 0.35)],
        vram_cap_bytes: (m * m * 4) as u64,
    }
}
