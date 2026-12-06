//! Milestone 39 — Seeded Adversarial Tensor-Core Differential Compiler Fuzzer Generator.
//!
//! Produces >= 300 deterministic, type-valid, numerically well-conditioned `.str` programs
//! spanning 10 Tensor-Core fusion stress families:
//! 0. `tc_matmul_bias_act_res`   — Prime/unaligned shapes, row/col/scalar broadcast epilogues.
//! 1. `tc_transpose_nt_tn_tt`    — All 4 transpose combos (`NN`/`NT`/`TN`/`TT`) + multi-op epilogue.
//! 2. `tc_t158_ste_prologue`     — In-load `t1.58` STE quantize + transpose + autodiff STE grads.
//! 3. `tc_multi_output_fanout`   — Multi-output TC epilogues (`pre` + `act(pre)`) & fan-out autodiff.
//! 4. `tc_layernorm_mlp_chain`   — Full LayerNorm + FC1+Bias+GELU + FC2+Bias+LayerScale+Residual.
//! 5. `tc_rmsnorm_swiglu_chain`  — Full RMSNorm + SwiGLU FFN + residual + autodiff.
//! 6. `tc_bf16_mixed_precision`  — Explicit `bf16` tensors + casts inside TC prologues & epilogues.
//! 7. `tc_large_128x128_tile`    — `M >= 128, N >= 128` (aligned & prime `137x149`, `257x263`)
//!    exercising the `128x128x32` 8-warp superopt schedule + 2-wave SRAM epilogue!
//! 8. `tc_for_loop_recurrent_tc` — Bounded `for` loops containing fused TC matmul+epilogue steps.
//! 9. `tc_tight_vram_remat`      — Deep 4-layer MLP under tight `vram_cap` forcing remat + CUDA Graph.

use crate::fuzz::FuzzProgram;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(
            seed.wrapping_mul(0x517C_C1B7_2722_0A95)
                .wrapping_add(0x9E37_79B9_7F4A_7C15)
                | 1,
        )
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

    /// Generate a well-conditioned FP16-exactable value (`k / 16.0` in `[-scale, scale]`) so
    /// FP16 TC vs FP32 CPU comparisons stay clean and free of catastrophic cancellation!
    fn f32_signed(&mut self, scale: f32) -> f32 {
        let bits = (self.next_u64() & 0xFFFF) as f32 / 65535.0;
        let raw = (bits * 2.0 - 1.0) * scale;
        (raw * 32.0).round() / 32.0
    }

    fn vec_f32(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.f32_signed(scale)).collect()
    }
}

/// Generate a deterministic Milestone 39 Tensor-Core fuzz program across 10 stress families.
#[must_use]
pub fn generate_tc_fuzz_program(seed: u64) -> FuzzProgram {
    let mut rng = Rng::new(seed);
    match seed % 10 {
        0 => gen_tc_matmul_bias_act_res(seed, &mut rng),
        1 => gen_tc_transpose_modes(seed, &mut rng),
        2 => gen_tc_t158_ste_prologue(seed, &mut rng),
        3 => gen_tc_multi_output_fanout(seed, &mut rng),
        4 => gen_tc_layernorm_mlp(seed, &mut rng),
        5 => gen_tc_rmsnorm_swiglu(seed, &mut rng),
        6 => gen_tc_bf16_mixed(seed, &mut rng),
        7 => gen_tc_large_128x128(seed, &mut rng),
        8 => gen_tc_for_loop_recurrent(seed, &mut rng),
        _ => gen_tc_tight_vram_remat(seed, &mut rng),
    }
}

fn gen_tc_matmul_bias_act_res(seed: u64, rng: &mut Rng) -> FuzzProgram {
    let m = [1_usize, 7, 17, 33, 64, 71][rng.range(6)];
    let k = [3_usize, 8, 19, 32, 41, 64][rng.range(6)];
    let n = [5_usize, 13, 23, 32, 64, 67][rng.range(6)];
    let act = ["gelu", "silu", "tanh", "relu"][rng.range(4)];
    let fn_name = format!("fuzz_tc_epi_{seed}");
    let source = format!(
        "fn {fn_name}(\n\
         \x20   a_hbm: Tensor<f32, [{m}, {k}], HBM>,\n\
         \x20   b_hbm: Tensor<f32, [{k}, {n}], HBM>,\n\
         \x20   bias_hbm: Tensor<f32, [1, {n}], HBM>,\n\
         \x20   col_s_hbm: Tensor<f32, [{m}, 1], HBM>,\n\
         \x20   res_hbm: Tensor<f32, [{m}, {n}], HBM>,\n\
         ) -> Tensor<f32, [1, 1], HBM> {{\n\
         \x20   let a = load_reg(load_sram(a_hbm));\n\
         \x20   let b = load_reg(load_sram(b_hbm));\n\
         \x20   let bias = load_reg(load_sram(bias_hbm));\n\
         \x20   let cs = load_reg(load_sram(col_s_hbm));\n\
         \x20   let res = load_reg(load_sram(res_hbm));\n\
         \x20   let mm = matmul(a, b);\n\
         \x20   let h0 = {act}(add(mm, broadcast<[{m}, {n}]>(bias)));\n\
         \x20   let y = add(mul(h0, broadcast<[{m}, {n}]>(cs)), res);\n\
         \x20   let loss = reduce_mean(reduce_mean(mul(y, y), 1), 0);\n\
         \x20   return store_hbm(store_sram(loss));\n\
         }}\n"
    );
    FuzzProgram {
        seed,
        family: "tc_matmul_bias_act_res",
        fn_name,
        source,
        arg_shapes: vec![vec![m, k], vec![k, n], vec![1, n], vec![m, 1], vec![m, n]],
        arg_values: vec![
            rng.vec_f32(m * k, 0.35),
            rng.vec_f32(k * n, 0.35),
            rng.vec_f32(n, 0.25),
            rng.vec_f32(m, 0.5).into_iter().map(|v| v + 0.75).collect(),
            rng.vec_f32(m * n, 0.3),
        ],
        vram_cap_bytes: (m * n * 4 * 2).max(256) as u64,
    }
}

fn gen_tc_transpose_modes(seed: u64, rng: &mut Rng) -> FuzzProgram {
    let m = [9_usize, 17, 32, 65][rng.range(4)];
    let k = [7_usize, 16, 33, 48][rng.range(4)];
    let n = [11_usize, 24, 37, 64][rng.range(4)];
    let mode = (seed / 10) % 4; // 0=NN, 1=NT, 2=TN, 3=TT
    let act = ["silu", "gelu", "tanh"][rng.range(3)];
    let fn_name = format!("fuzz_tc_tr_{seed}");
    let (a_sh, b_sh, a_decl, b_decl, mm_expr) = match mode {
        0 => (
            vec![m, k],
            vec![k, n],
            format!("[{m}, {k}]"),
            format!("[{k}, {n}]"),
            "matmul(a, b)",
        ),
        1 => (
            vec![m, k],
            vec![n, k],
            format!("[{m}, {k}]"),
            format!("[{n}, {k}]"),
            "matmul(a, transpose(b))",
        ),
        2 => (
            vec![k, m],
            vec![k, n],
            format!("[{k}, {m}]"),
            format!("[{k}, {n}]"),
            "matmul(transpose(a), b)",
        ),
        _ => (
            vec![k, m],
            vec![n, k],
            format!("[{k}, {m}]"),
            format!("[{n}, {k}]"),
            "matmul(transpose(a), transpose(b))",
        ),
    };
    let source = format!(
        "fn {fn_name}(\n\
         \x20   a_hbm: Tensor<f32, {a_decl}, HBM>,\n\
         \x20   b_hbm: Tensor<f32, {b_decl}, HBM>,\n\
         \x20   bias_hbm: Tensor<f32, [1, {n}], HBM>,\n\
         ) -> Tensor<f32, [1, 1], HBM> {{\n\
         \x20   let a = load_reg(load_sram(a_hbm));\n\
         \x20   let b = load_reg(load_sram(b_hbm));\n\
         \x20   let bias = load_reg(load_sram(bias_hbm));\n\
         \x20   let y = {act}(add({mm_expr}, broadcast<[{m}, {n}]>(bias)));\n\
         \x20   let loss = reduce_mean(reduce_mean(mul(y, y), 1), 0);\n\
         \x20   return store_hbm(store_sram(loss));\n\
         }}\n"
    );
    FuzzProgram {
        seed,
        family: "tc_transpose_nt_tn_tt",
        fn_name,
        source,
        arg_shapes: vec![a_sh, b_sh, vec![1, n]],
        arg_values: vec![
            rng.vec_f32(m * k, 0.35),
            rng.vec_f32(k * n, 0.35),
            rng.vec_f32(n, 0.2),
        ],
        vram_cap_bytes: (m * n * 4 * 2).max(256) as u64,
    }
}

fn gen_tc_t158_ste_prologue(seed: u64, rng: &mut Rng) -> FuzzProgram {
    let m = [8_usize, 17, 32, 48][rng.range(4)];
    let k = [8_usize, 19, 32, 40][rng.range(4)];
    let n = [8_usize, 21, 32, 48][rng.range(4)];
    let trans_w = rng.range(2) == 0;
    let act = ["silu", "gelu", "tanh"][rng.range(3)];
    let fn_name = format!("fuzz_tc_t158_{seed}");
    let (w_sh, w_decl, mm_expr) = if trans_w {
        (
            vec![n, k],
            format!("[{n}, {k}]"),
            "matmul(x, transpose(w_q))",
        )
    } else {
        (vec![k, n], format!("[{k}, {n}]"), "matmul(x, w_q)")
    };
    let source = format!(
        "fn {fn_name}(\n\
         \x20   x_hbm: Tensor<f32, [{m}, {k}], HBM>,\n\
         \x20   w_hbm: Tensor<f32, {w_decl}, HBM>,\n\
         \x20   ls_hbm: Tensor<f32, [1, {n}], HBM>,\n\
         ) -> Tensor<f32, [1, 1], HBM> {{\n\
         \x20   let x = load_reg(load_sram(x_hbm));\n\
         \x20   let w = load_reg(load_sram(w_hbm));\n\
         \x20   let ls = load_reg(load_sram(ls_hbm));\n\
         \x20   let w_q = unpack<f32>(pack_t158(w));\n\
         \x20   let h = {act}({mm_expr});\n\
         \x20   let y = mul(h, broadcast<[{m}, {n}]>(ls));\n\
         \x20   let loss = reduce_mean(reduce_mean(mul(y, y), 1), 0);\n\
         \x20   return store_hbm(store_sram(loss));\n\
         }}\n"
    );
    // Keep weights away from +/-0.5 quantization boundary so STE matches cleanly across f16/f32!
    let w_vals: Vec<f32> = (0..k * n)
        .map(|_| match rng.range(3) {
            0 => -0.875 + rng.f32_signed(0.0625),
            1 => rng.f32_signed(0.125),
            _ => 0.875 + rng.f32_signed(0.0625),
        })
        .collect();
    FuzzProgram {
        seed,
        family: "tc_t158_ste_prologue",
        fn_name,
        source,
        arg_shapes: vec![vec![m, k], w_sh, vec![1, n]],
        arg_values: vec![rng.vec_f32(m * k, 0.35), w_vals, rng.vec_f32(n, 0.4)],
        vram_cap_bytes: (m * n * 4 * 2).max(256) as u64,
    }
}

fn gen_tc_multi_output_fanout(seed: u64, rng: &mut Rng) -> FuzzProgram {
    let m = [12_usize, 23, 36, 64][rng.range(4)];
    let k = [12_usize, 19, 32][rng.range(3)];
    let n = [12_usize, 29, 48][rng.range(3)];
    let fn_name = format!("fuzz_tc_multiout_{seed}");
    let source = format!(
        "fn {fn_name}(\n\
         \x20   x_hbm: Tensor<f32, [{m}, {k}], HBM>,\n\
         \x20   w1_hbm: Tensor<f32, [{n}, {k}], HBM>,\n\
         \x20   b1_hbm: Tensor<f32, [1, {n}], HBM>,\n\
         \x20   w2_hbm: Tensor<f32, [{n}, {k}], HBM>,\n\
         ) -> Tensor<f32, [1, 1], HBM> {{\n\
         \x20   let x = load_reg(load_sram(x_hbm));\n\
         \x20   let w1 = load_reg(load_sram(w1_hbm));\n\
         \x20   let b1 = load_reg(load_sram(b1_hbm));\n\
         \x20   let w2 = load_reg(load_sram(w2_hbm));\n\
         \x20   let pre = add(matmul(x, transpose(w1)), broadcast<[{m}, {n}]>(b1));\n\
         \x20   let act = gelu(pre);\n\
         \x20   let out = add(matmul(act, w2), mul(x, fill<f32, [{m}, {k}], REG>(0.25)));\n\
         \x20   let reg = reduce_mean(reduce_mean(mul(pre, pre), 1), 0);\n\
         \x20   let main_l = reduce_mean(reduce_mean(mul(out, out), 1), 0);\n\
         \x20   let loss = add(main_l, mul(reg, fill<f32, [1, 1], REG>(0.1)));\n\
         \x20   return store_hbm(store_sram(loss));\n\
         }}\n"
    );
    FuzzProgram {
        seed,
        family: "tc_multi_output_fanout",
        fn_name,
        source,
        arg_shapes: vec![vec![m, k], vec![n, k], vec![1, n], vec![n, k]],
        arg_values: vec![
            rng.vec_f32(m * k, 0.35),
            rng.vec_f32(n * k, 0.3),
            rng.vec_f32(n, 0.2),
            rng.vec_f32(n * k, 0.3),
        ],
        vram_cap_bytes: (m * n * 4 * 2).max(256) as u64,
    }
}

fn gen_tc_layernorm_mlp(seed: u64, rng: &mut Rng) -> FuzzProgram {
    let t = [8_usize, 19, 32, 48][rng.range(4)];
    let d = [16_usize, 24, 32][rng.range(3)];
    let h = [24_usize, 32, 48][rng.range(3)];
    let fn_name = format!("fuzz_tc_ln_mlp_{seed}");
    let source = format!(
        "fn {fn_name}(\n\
         \x20   x_hbm: Tensor<f32, [{t}, {d}], HBM>,\n\
         \x20   ln_w_hbm: Tensor<f32, [1, {d}], HBM>,\n\
         \x20   ln_b_hbm: Tensor<f32, [1, {d}], HBM>,\n\
         \x20   w1_hbm: Tensor<f32, [{h}, {d}], HBM>,\n\
         \x20   b1_hbm: Tensor<f32, [1, {h}], HBM>,\n\
         \x20   w2_hbm: Tensor<f32, [{d}, {h}], HBM>,\n\
         \x20   b2_hbm: Tensor<f32, [1, {d}], HBM>,\n\
         \x20   ls_hbm: Tensor<f32, [1, {d}], HBM>,\n\
         ) -> Tensor<f32, [1, 1], HBM> {{\n\
         \x20   let x = load_reg(load_sram(x_hbm));\n\
         \x20   let ln_w = load_reg(load_sram(ln_w_hbm));\n\
         \x20   let ln_b = load_reg(load_sram(ln_b_hbm));\n\
         \x20   let w1 = load_reg(load_sram(w1_hbm));\n\
         \x20   let b1 = load_reg(load_sram(b1_hbm));\n\
         \x20   let w2 = load_reg(load_sram(w2_hbm));\n\
         \x20   let b2 = load_reg(load_sram(b2_hbm));\n\
         \x20   let ls = load_reg(load_sram(ls_hbm));\n\
         \x20   let mu = reduce_mean(x, 1);\n\
         \x20   let cen = sub(x, broadcast<[{t}, {d}]>(mu));\n\
         \x20   let var = add(reduce_mean(mul(cen, cen), 1), fill<f32, [{t}, 1], REG>(0.05));\n\
         \x20   let xn = add(mul(mul(cen, broadcast<[{t}, {d}]>(rsqrt(var))), broadcast<[{t}, {d}]>(ln_w)), broadcast<[{t}, {d}]>(ln_b));\n\
         \x20   let fc1 = gelu(add(matmul(xn, transpose(w1)), broadcast<[{t}, {h}]>(b1)));\n\
         \x20   let fc2 = add(matmul(fc1, transpose(w2)), broadcast<[{t}, {d}]>(b2));\n\
         \x20   let y = add(x, mul(fc2, broadcast<[{t}, {d}]>(ls)));\n\
         \x20   let loss = reduce_mean(reduce_mean(mul(y, y), 1), 0);\n\
         \x20   return store_hbm(store_sram(loss));\n\
         }}\n"
    );
    FuzzProgram {
        seed,
        family: "tc_layernorm_mlp_chain",
        fn_name,
        source,
        arg_shapes: vec![
            vec![t, d],
            vec![1, d],
            vec![1, d],
            vec![h, d],
            vec![1, h],
            vec![d, h],
            vec![1, d],
            vec![1, d],
        ],
        arg_values: vec![
            rng.vec_f32(t * d, 0.4),
            vec![1.0; d],
            rng.vec_f32(d, 0.1),
            rng.vec_f32(h * d, 0.25),
            rng.vec_f32(h, 0.1),
            rng.vec_f32(d * h, 0.25),
            rng.vec_f32(d, 0.1),
            vec![0.5; d],
        ],
        vram_cap_bytes: (t * h * 4 * 2).max(512) as u64,
    }
}

fn gen_tc_rmsnorm_swiglu(seed: u64, rng: &mut Rng) -> FuzzProgram {
    let t = [8_usize, 17, 32][rng.range(3)];
    let d = [16_usize, 24, 32][rng.range(3)];
    let h = [16_usize, 32, 48][rng.range(3)];
    let fn_name = format!("fuzz_tc_swiglu_{seed}");
    let source = format!(
        "fn {fn_name}(\n\
         \x20   x_hbm: Tensor<f32, [{t}, {d}], HBM>,\n\
         \x20   rw_hbm: Tensor<f32, [1, {d}], HBM>,\n\
         \x20   wg_hbm: Tensor<f32, [{d}, {h}], HBM>,\n\
         \x20   wu_hbm: Tensor<f32, [{d}, {h}], HBM>,\n\
         \x20   wd_hbm: Tensor<f32, [{h}, {d}], HBM>,\n\
         ) -> Tensor<f32, [1, 1], HBM> {{\n\
         \x20   let x = load_reg(load_sram(x_hbm));\n\
         \x20   let rw = load_reg(load_sram(rw_hbm));\n\
         \x20   let wg = load_reg(load_sram(wg_hbm));\n\
         \x20   let wu = load_reg(load_sram(wu_hbm));\n\
         \x20   let wd = load_reg(load_sram(wd_hbm));\n\
         \x20   let ms = add(reduce_mean(mul(x, x), 1), fill<f32, [{t}, 1], REG>(0.05));\n\
         \x20   let xn = mul(mul(x, broadcast<[{t}, {d}]>(rsqrt(ms))), broadcast<[{t}, {d}]>(rw));\n\
         \x20   let g = silu(matmul(xn, wg));\n\
         \x20   let u = matmul(xn, wu);\n\
         \x20   let y = add(x, matmul(mul(g, u), wd));\n\
         \x20   let loss = reduce_mean(reduce_mean(mul(y, y), 1), 0);\n\
         \x20   return store_hbm(store_sram(loss));\n\
         }}\n"
    );
    FuzzProgram {
        seed,
        family: "tc_rmsnorm_swiglu_chain",
        fn_name,
        source,
        arg_shapes: vec![vec![t, d], vec![1, d], vec![d, h], vec![d, h], vec![h, d]],
        arg_values: vec![
            rng.vec_f32(t * d, 0.4),
            vec![1.0; d],
            rng.vec_f32(d * h, 0.25),
            rng.vec_f32(d * h, 0.25),
            rng.vec_f32(h * d, 0.25),
        ],
        vram_cap_bytes: (t * h * 4 * 2).max(512) as u64,
    }
}

fn gen_tc_bf16_mixed(seed: u64, rng: &mut Rng) -> FuzzProgram {
    let m = [16_usize, 29, 48][rng.range(3)];
    let k = [16_usize, 23, 32][rng.range(3)];
    let n = [16_usize, 31, 48][rng.range(3)];
    let fn_name = format!("fuzz_tc_bf16_{seed}");
    let source = format!(
        "fn {fn_name}(\n\
         \x20   a_hbm: Tensor<f32, [{m}, {k}], HBM>,\n\
         \x20   b_hbm: Tensor<f32, [{n}, {k}], HBM>,\n\
         \x20   bias_hbm: Tensor<f32, [1, {n}], HBM>,\n\
         ) -> Tensor<f32, [1, 1], HBM> {{\n\
         \x20   let a = cast<bf16>(load_reg(load_sram(a_hbm)));\n\
         \x20   let b = cast<bf16>(load_reg(load_sram(b_hbm)));\n\
         \x20   let bias = cast<bf16>(load_reg(load_sram(bias_hbm)));\n\
         \x20   let y_bf = silu(add(matmul(a, transpose(b)), broadcast<[{m}, {n}]>(bias)));\n\
         \x20   let y = cast<f32>(y_bf);\n\
         \x20   let loss = reduce_mean(reduce_mean(mul(y, y), 1), 0);\n\
         \x20   return store_hbm(store_sram(loss));\n\
         }}\n"
    );
    FuzzProgram {
        seed,
        family: "tc_bf16_mixed_precision",
        fn_name,
        source,
        arg_shapes: vec![vec![m, k], vec![n, k], vec![1, n]],
        arg_values: vec![
            rng.vec_f32(m * k, 0.35),
            rng.vec_f32(n * k, 0.35),
            rng.vec_f32(n, 0.2),
        ],
        vram_cap_bytes: (m * n * 4 * 2).max(512) as u64,
    }
}

fn gen_tc_large_128x128(seed: u64, rng: &mut Rng) -> FuzzProgram {
    // Deliberately spans >= 128 (aligned & prime!) and 256x259 on early seeds to exercise the
    // 128x128x32 8-warp 2-wave SRAM epilogue schedule + multi-CTA 8-wide L2 swizzle!
    let (m, k, n) = if seed < 30 {
        (
            [128_usize, 256, 263][rng.range(3)],
            [32_usize, 43][rng.range(2)],
            [128_usize, 256, 259][rng.range(3)],
        )
    } else {
        (
            [128_usize, 137, 149][rng.range(3)],
            [32_usize, 37][rng.range(2)],
            [128_usize, 139, 151][rng.range(3)],
        )
    };
    let act = ["gelu", "silu", "relu"][rng.range(3)];
    let trans_b = rng.range(2) == 0;
    let fn_name = format!("fuzz_tc_128_{seed}");
    let (b_sh, b_decl, mm_expr) = if trans_b {
        (vec![n, k], format!("[{n}, {k}]"), "matmul(a, transpose(b))")
    } else {
        (vec![k, n], format!("[{k}, {n}]"), "matmul(a, b)")
    };
    let source = format!(
        "fn {fn_name}(\n\
         \x20   a_hbm: Tensor<f32, [{m}, {k}], HBM>,\n\
         \x20   b_hbm: Tensor<f32, {b_decl}, HBM>,\n\
         \x20   bias_hbm: Tensor<f32, [1, {n}], HBM>,\n\
         ) -> Tensor<f32, [1, 1], HBM> {{\n\
         \x20   let a = load_reg(load_sram(a_hbm));\n\
         \x20   let b = load_reg(load_sram(b_hbm));\n\
         \x20   let bias = load_reg(load_sram(bias_hbm));\n\
         \x20   let y = {act}(add({mm_expr}, broadcast<[{m}, {n}]>(bias)));\n\
         \x20   let loss = reduce_mean(reduce_mean(mul(y, y), 1), 0);\n\
         \x20   return store_hbm(store_sram(loss));\n\
         }}\n"
    );
    FuzzProgram {
        seed,
        family: "tc_large_128x128_tile",
        fn_name,
        source,
        arg_shapes: vec![vec![m, k], b_sh, vec![1, n]],
        arg_values: vec![
            rng.vec_f32(m * k, 0.25),
            rng.vec_f32(k * n, 0.25),
            rng.vec_f32(n, 0.15),
        ],
        vram_cap_bytes: (m * n * 4 * 2) as u64,
    }
}

fn gen_tc_for_loop_recurrent(seed: u64, rng: &mut Rng) -> FuzzProgram {
    let b = [8_usize, 17, 32][rng.range(3)];
    let d = [8_usize, 19, 32][rng.range(3)];
    let steps = 2 + rng.range(3);
    let act = ["tanh", "silu", "gelu"][rng.range(3)];
    let fn_name = format!("fuzz_tc_loop_{seed}");
    let source = format!(
        "fn {fn_name}(\n\
         \x20   x_hbm: Tensor<f32, [{b}, {d}], HBM>,\n\
         \x20   w_hbm: Tensor<f32, [{d}, {d}], HBM>,\n\
         \x20   bias_hbm: Tensor<f32, [1, {d}], HBM>,\n\
         ) -> Tensor<f32, [1, 1], HBM> {{\n\
         \x20   let x = load_reg(load_sram(x_hbm));\n\
         \x20   let w = load_reg(load_sram(w_hbm));\n\
         \x20   let bias = load_reg(load_sram(bias_hbm));\n\
         \x20   let h_final = for t in 0..{steps} init(h = x) {{\n\
         \x20       let proj = {act}(add(matmul(h, w), broadcast<[{b}, {d}]>(bias)));\n\
         \x20       let next = add(mul(h, fill<f32, [{b}, {d}], REG>(0.75)), mul(proj, fill<f32, [{b}, {d}], REG>(0.25)));\n\
         \x20       yield next;\n\
         \x20   }};\n\
         \x20   let loss = reduce_mean(reduce_mean(mul(h_final, h_final), 1), 0);\n\
         \x20   return store_hbm(store_sram(loss));\n\
         }}\n"
    );
    FuzzProgram {
        seed,
        family: "tc_for_loop_recurrent_tc",
        fn_name,
        source,
        arg_shapes: vec![vec![b, d], vec![d, d], vec![1, d]],
        arg_values: vec![
            rng.vec_f32(b * d, 0.35),
            rng.vec_f32(d * d, 0.25),
            rng.vec_f32(d, 0.15),
        ],
        vram_cap_bytes: (b * d * 4 * 2).max(256) as u64,
    }
}

fn gen_tc_tight_vram_remat(seed: u64, rng: &mut Rng) -> FuzzProgram {
    let m = [16_usize, 25, 32][rng.range(3)];
    let d = [16_usize, 24, 32][rng.range(3)];
    let fn_name = format!("fuzz_tc_remat_{seed}");
    let source = format!(
        "fn {fn_name}(\n\
         \x20   x_hbm: Tensor<f32, [{m}, {d}], HBM>,\n\
         \x20   w1_hbm: Tensor<f32, [{d}, {d}], HBM>,\n\
         \x20   w2_hbm: Tensor<f32, [{d}, {d}], HBM>,\n\
         \x20   w3_hbm: Tensor<f32, [{d}, {d}], HBM>,\n\
         \x20   w4_hbm: Tensor<f32, [{d}, {d}], HBM>,\n\
         ) -> Tensor<f32, [1, 1], HBM> {{\n\
         \x20   let x = load_reg(load_sram(x_hbm));\n\
         \x20   let w1 = load_reg(load_sram(w1_hbm));\n\
         \x20   let w2 = load_reg(load_sram(w2_hbm));\n\
         \x20   let w3 = load_reg(load_sram(w3_hbm));\n\
         \x20   let w4 = load_reg(load_sram(w4_hbm));\n\
         \x20   let h1 = add(x, silu(matmul(x, w1)));\n\
         \x20   let h2 = add(h1, gelu(matmul(h1, w2)));\n\
         \x20   let h3 = add(h2, tanh(matmul(h2, w3)));\n\
         \x20   let h4 = add(h3, silu(matmul(h3, w4)));\n\
         \x20   let loss = reduce_mean(reduce_mean(mul(h4, h4), 1), 0);\n\
         \x20   return store_hbm(store_sram(loss));\n\
         }}\n"
    );
    FuzzProgram {
        seed,
        family: "tc_tight_vram_remat",
        fn_name,
        source,
        arg_shapes: vec![vec![m, d], vec![d, d], vec![d, d], vec![d, d], vec![d, d]],
        arg_values: vec![
            rng.vec_f32(m * d, 0.3),
            rng.vec_f32(d * d, 0.2),
            rng.vec_f32(d * d, 0.2),
            rng.vec_f32(d * d, 0.2),
            rng.vec_f32(d * d, 0.2),
        ],
        // Tight VRAM cap forcing `strata-autodiff` to rematerialize multiple layers!
        vram_cap_bytes: (m * d * 4 * 2) as u64,
    }
}
