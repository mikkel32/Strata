//! Deterministic CPU reference oracle for the multi-layer Sparse Ternary MoE Transformer LM.
//!
//! Used exclusively to prove step-1 forward loss AND parameter gradient numerical parity
//! of `GpuLmTrainer` against an independent pure-Rust CPU calculation.

use std::collections::BTreeMap;

use crate::trainer::GpuLmConfig;

/// Reference forward + backward pass on CPU returning `(mean_loss, named_grads)`.
pub(crate) fn cpu_reference_forward_backward(
    cfg: &GpuLmConfig,
    weights: &BTreeMap<String, Vec<f32>>,
    inputs: &[u32],
    targets: &[u32],
) -> (f32, BTreeMap<String, Vec<f32>>) {
    let bsz = cfg.batch_size;
    let seq = cfg.seq_len;
    let bt = bsz * seq;
    let d = cfg.d_model;
    let heads = cfg.num_heads;
    let hdim = d / heads;
    let e_cnt = cfg.num_experts;
    let d_exp = cfg.d_expert;
    let v = cfg.vocab_size;
    let scale = 1.0 / (hdim as f32).sqrt();
    let eps = 1e-5_f32;

    let mut grads: BTreeMap<String, Vec<f32>> = weights
        .iter()
        .map(|(k, w)| (k.clone(), vec![0.0_f32; w.len()]))
        .collect();

    let Some(emb) = weights.get("emb") else {
        return (0.0, grads);
    };

    // Embedding lookup
    let mut h = vec![0.0_f32; bt * d];
    for (t, &tok) in inputs.iter().enumerate() {
        let off = (tok as usize) * d;
        h[t * d..(t + 1) * d].copy_from_slice(&emb[off..off + d]);
    }

    struct LayerCache {
        h_in: Vec<f32>,
        n1: Vec<f32>,
        rrms1: Vec<f32>,
        q: Vec<f32>,
        k: Vec<f32>,
        v_mat: Vec<f32>,
        attn: Vec<f32>,
        h1: Vec<f32>,
        n2: Vec<f32>,
        rrms2: Vec<f32>,
        top_exp: Vec<[usize; 2]>,
        top_gate: Vec<[f32; 2]>,
        exp_tokens: Vec<Vec<(usize, f32, usize)>>, // per expert: (tok, gate, route_slot)
        exp_x: Vec<Vec<f32>>,
        exp_gate_pre: Vec<Vec<f32>>,
        exp_up_pre: Vec<Vec<f32>>,
        exp_act: Vec<Vec<f32>>,
        exp_y: Vec<Vec<f32>>,
        exp_wg_q: Vec<Vec<f32>>,
        exp_wu_q: Vec<Vec<f32>>,
        exp_wd_q: Vec<Vec<f32>>,
    }

    let mut caches = Vec::with_capacity(cfg.num_layers);

    for l in 0..cfg.num_layers {
        let Some(norm1) = weights.get(&format!("layers.{l}.norm1")) else {
            return (0.0, grads);
        };
        let Some(wq) = weights.get(&format!("layers.{l}.w_q")) else {
            return (0.0, grads);
        };
        let Some(wk) = weights.get(&format!("layers.{l}.w_k")) else {
            return (0.0, grads);
        };
        let Some(wv) = weights.get(&format!("layers.{l}.w_v")) else {
            return (0.0, grads);
        };
        let Some(wo) = weights.get(&format!("layers.{l}.w_o")) else {
            return (0.0, grads);
        };
        let Some(norm2) = weights.get(&format!("layers.{l}.norm2")) else {
            return (0.0, grads);
        };
        let Some(w_router) = weights.get(&format!("layers.{l}.w_router")) else {
            return (0.0, grads);
        };

        let h_in = h.clone();
        let (n1, rrms1) = cpu_rmsnorm_fwd(&h_in, norm1, bt, d, eps);
        let q = cpu_mm(&n1, wq, bt, d, d);
        let k = cpu_mm(&n1, wk, bt, d, d);
        let v_mat = cpu_mm(&n1, wv, bt, d, d);
        let attn = cpu_causal_attn_fwd(&q, &k, &v_mat, bsz, seq, heads, hdim, scale);
        let o = cpu_mm(&attn, wo, bt, d, d);
        let mut h1 = vec![0.0_f32; bt * d];
        for i in 0..(bt * d) {
            h1[i] = h_in[i] + o[i];
        }

        let (n2, rrms2) = cpu_rmsnorm_fwd(&h1, norm2, bt, d, eps);
        let r_logits = cpu_mm(&n2, w_router, bt, d, e_cnt);

        // Top-2 routing
        let mut top_exp = Vec::with_capacity(bt);
        let mut top_gate = Vec::with_capacity(bt);
        let mut exp_tokens: Vec<Vec<(usize, f32, usize)>> = vec![Vec::new(); e_cnt];
        for t in 0..bt {
            let mut b0 = f32::NEG_INFINITY;
            let mut b1 = f32::NEG_INFINITY;
            let mut i0 = 0_usize;
            let mut i1 = 1_usize;
            for e in 0..e_cnt {
                let val = r_logits[t * e_cnt + e];
                if val > b0 {
                    b1 = b0;
                    i1 = i0;
                    b0 = val;
                    i0 = e;
                } else if val > b1 {
                    b1 = val;
                    i1 = e;
                }
            }
            let e1 = (b1 - b0).exp();
            let g0 = 1.0 / (1.0 + e1);
            let g1 = e1 * g0;
            top_exp.push([i0, i1]);
            top_gate.push([g0, g1]);
            exp_tokens[i0].push((t, g0, t * 2));
            exp_tokens[i1].push((t, g1, t * 2 + 1));
        }

        let mut moe_out = vec![0.0_f32; bt * d];
        let mut exp_x = Vec::with_capacity(e_cnt);
        let mut exp_gate_pre = Vec::with_capacity(e_cnt);
        let mut exp_up_pre = Vec::with_capacity(e_cnt);
        let mut exp_act = Vec::with_capacity(e_cnt);
        let mut exp_y = Vec::with_capacity(e_cnt);
        let mut exp_wg_q = Vec::with_capacity(e_cnt);
        let mut exp_wu_q = Vec::with_capacity(e_cnt);
        let mut exp_wd_q = Vec::with_capacity(e_cnt);

        for (e, toks) in exp_tokens.iter().enumerate() {
            let Some(wg) = weights.get(&format!("layers.{l}.experts.{e}.w_g")) else {
                return (0.0, grads);
            };
            let Some(wu) = weights.get(&format!("layers.{l}.experts.{e}.w_u")) else {
                return (0.0, grads);
            };
            let Some(wd) = weights.get(&format!("layers.{l}.experts.{e}.w_d")) else {
                return (0.0, grads);
            };
            let wg_q = quantize_t158_f32(wg);
            let wu_q = quantize_t158_f32(wu);
            let wd_q = quantize_t158_f32(wd);

            let cnt = toks.len();
            if cnt == 0 {
                exp_x.push(Vec::new());
                exp_gate_pre.push(Vec::new());
                exp_up_pre.push(Vec::new());
                exp_act.push(Vec::new());
                exp_y.push(Vec::new());
                exp_wg_q.push(wg_q);
                exp_wu_q.push(wu_q);
                exp_wd_q.push(wd_q);
                continue;
            }
            let mut xe = vec![0.0_f32; cnt * d];
            for (slot, &(tok, _, _)) in toks.iter().enumerate() {
                xe[slot * d..(slot + 1) * d].copy_from_slice(&n2[tok * d..(tok + 1) * d]);
            }
            let gp = cpu_mm(&xe, &wg_q, cnt, d, d_exp);
            let up = cpu_mm(&xe, &wu_q, cnt, d, d_exp);
            let mut act = vec![0.0_f32; cnt * d_exp];
            for i in 0..(cnt * d_exp) {
                let g = gp[i];
                let sig = 1.0 / (1.0 + (-g).exp());
                act[i] = g * sig * up[i];
            }
            let ye = cpu_mm(&act, &wd_q, cnt, d_exp, d);
            for (slot, &(tok, gate, _)) in toks.iter().enumerate() {
                for j in 0..d {
                    moe_out[tok * d + j] += gate * ye[slot * d + j];
                }
            }
            exp_x.push(xe);
            exp_gate_pre.push(gp);
            exp_up_pre.push(up);
            exp_act.push(act);
            exp_y.push(ye);
            exp_wg_q.push(wg_q);
            exp_wu_q.push(wu_q);
            exp_wd_q.push(wd_q);
        }

        h = vec![0.0_f32; bt * d];
        for i in 0..(bt * d) {
            h[i] = h1[i] + moe_out[i];
        }
        caches.push(LayerCache {
            h_in,
            n1,
            rrms1,
            q,
            k,
            v_mat,
            attn,
            h1,
            n2,
            rrms2,
            top_exp,
            top_gate,
            exp_tokens,
            exp_x,
            exp_gate_pre,
            exp_up_pre,
            exp_act,
            exp_y,
            exp_wg_q,
            exp_wu_q,
            exp_wd_q,
        });
    }

    let Some(norm_f) = weights.get("norm_f") else {
        return (0.0, grads);
    };
    let Some(w_lm) = weights.get("w_lm") else {
        return (0.0, grads);
    };
    let (hf, rrms_f) = cpu_rmsnorm_fwd(&h, norm_f, bt, d, eps);
    let logits = cpu_mm(&hf, w_lm, bt, d, v);

    // Cross-entropy forward + backward
    let mut loss = 0.0_f32;
    let mut dlogits = vec![0.0_f32; bt * v];
    let inv_bt = 1.0 / (bt as f32);
    for t in 0..bt {
        let row = &logits[t * v..(t + 1) * v];
        let mut mx = f32::NEG_INFINITY;
        for &val in row {
            if val > mx {
                mx = val;
            }
        }
        let mut sum_e = 0.0_f32;
        for &val in row {
            sum_e += (val - mx).exp();
        }
        let tgt = targets[t] as usize;
        loss += (sum_e.ln() + mx - row[tgt]) * inv_bt;
        for j in 0..v {
            let p = (row[j] - mx).exp() / sum_e;
            dlogits[t * v + j] = (p - if j == tgt { 1.0 } else { 0.0 }) * inv_bt;
        }
    }

    // LM head & final norm backward
    let dw_lm = cpu_mm(&cpu_transpose(&hf, bt, d), &dlogits, d, bt, v);
    if let Some(g) = grads.get_mut("w_lm") {
        g.copy_from_slice(&dw_lm);
    }
    let dhf = cpu_mm(&dlogits, &cpu_transpose(w_lm, d, v), bt, v, d);
    let (mut dh, dnorm_f) = cpu_rmsnorm_bwd(&h, norm_f, &dhf, &rrms_f, bt, d);
    if let Some(g) = grads.get_mut("norm_f") {
        g.copy_from_slice(&dnorm_f);
    }

    // Backprop through Transformer layers in reverse
    for l in (0..cfg.num_layers).rev() {
        let c = &caches[l];
        let Some(norm1) = weights.get(&format!("layers.{l}.norm1")) else {
            return (loss, grads);
        };
        let Some(wq) = weights.get(&format!("layers.{l}.w_q")) else {
            return (loss, grads);
        };
        let Some(wk) = weights.get(&format!("layers.{l}.w_k")) else {
            return (loss, grads);
        };
        let Some(wv) = weights.get(&format!("layers.{l}.w_v")) else {
            return (loss, grads);
        };
        let Some(wo) = weights.get(&format!("layers.{l}.w_o")) else {
            return (loss, grads);
        };
        let Some(norm2) = weights.get(&format!("layers.{l}.norm2")) else {
            return (loss, grads);
        };
        let Some(w_router) = weights.get(&format!("layers.{l}.w_router")) else {
            return (loss, grads);
        };

        // MoE backward
        let mut dn2 = vec![0.0_f32; bt * d];
        let mut dgate_all = vec![0.0_f32; bt * 2];
        for e in 0..e_cnt {
            let toks = &c.exp_tokens[e];
            let cnt = toks.len();
            if cnt == 0 {
                continue;
            }
            let mut dy_exp = vec![0.0_f32; cnt * d];
            for (slot, &(tok, gate, rslot)) in toks.iter().enumerate() {
                let mut dot = 0.0_f32;
                for j in 0..d {
                    let dyv = dh[tok * d + j];
                    dot += dyv * c.exp_y[e][slot * d + j];
                    dy_exp[slot * d + j] = gate * dyv;
                }
                dgate_all[rslot] = dot;
            }
            let dwd = cpu_mm(
                &cpu_transpose(&c.exp_act[e], cnt, d_exp),
                &dy_exp,
                d_exp,
                cnt,
                d,
            );
            if let Some(g) = grads.get_mut(&format!("layers.{l}.experts.{e}.w_d")) {
                g.copy_from_slice(&dwd);
            }
            let dact = cpu_mm(
                &dy_exp,
                &cpu_transpose(&c.exp_wd_q[e], d_exp, d),
                cnt,
                d,
                d_exp,
            );
            let mut dgate_pre = vec![0.0_f32; cnt * d_exp];
            let mut dup_pre = vec![0.0_f32; cnt * d_exp];
            for i in 0..(cnt * d_exp) {
                let gv = c.exp_gate_pre[e][i];
                let uv = c.exp_up_pre[e][i];
                let dyv = dact[i];
                let sig = 1.0 / (1.0 + (-gv).exp());
                dup_pre[i] = dyv * gv * sig;
                dgate_pre[i] = dyv * uv * sig * (1.0 + gv * (1.0 - sig));
            }
            let xe_t = cpu_transpose(&c.exp_x[e], cnt, d);
            let dwg = cpu_mm(&xe_t, &dgate_pre, d, cnt, d_exp);
            let dwu = cpu_mm(&xe_t, &dup_pre, d, cnt, d_exp);
            if let Some(g) = grads.get_mut(&format!("layers.{l}.experts.{e}.w_g")) {
                g.copy_from_slice(&dwg);
            }
            if let Some(g) = grads.get_mut(&format!("layers.{l}.experts.{e}.w_u")) {
                g.copy_from_slice(&dwu);
            }
            let dxe_g = cpu_mm(
                &dgate_pre,
                &cpu_transpose(&c.exp_wg_q[e], d, d_exp),
                cnt,
                d_exp,
                d,
            );
            let dxe_u = cpu_mm(
                &dup_pre,
                &cpu_transpose(&c.exp_wu_q[e], d, d_exp),
                cnt,
                d_exp,
                d,
            );
            for (slot, &(tok, _, _)) in toks.iter().enumerate() {
                for j in 0..d {
                    dn2[tok * d + j] += dxe_g[slot * d + j] + dxe_u[slot * d + j];
                }
            }
        }

        // Router backward
        let mut dr_logits = vec![0.0_f32; bt * e_cnt];
        for t in 0..bt {
            let [e0, e1] = c.top_exp[t];
            let [g0, g1] = c.top_gate[t];
            let dg0 = dgate_all[t * 2];
            let dg1 = dgate_all[t * 2 + 1];
            let dot = g0 * dg0 + g1 * dg1;
            dr_logits[t * e_cnt + e0] = g0 * (dg0 - dot);
            dr_logits[t * e_cnt + e1] = g1 * (dg1 - dot);
        }
        let dw_router = cpu_mm(&cpu_transpose(&c.n2, bt, d), &dr_logits, d, bt, e_cnt);
        if let Some(g) = grads.get_mut(&format!("layers.{l}.w_router")) {
            g.copy_from_slice(&dw_router);
        }
        let dn2_r = cpu_mm(&dr_logits, &cpu_transpose(w_router, d, e_cnt), bt, e_cnt, d);
        for i in 0..(bt * d) {
            dn2[i] += dn2_r[i];
        }

        let (dh1_norm, dnorm2) = cpu_rmsnorm_bwd(&c.h1, norm2, &dn2, &c.rrms2, bt, d);
        if let Some(g) = grads.get_mut(&format!("layers.{l}.norm2")) {
            g.copy_from_slice(&dnorm2);
        }
        let mut dh1 = vec![0.0_f32; bt * d];
        for i in 0..(bt * d) {
            dh1[i] = dh[i] + dh1_norm[i];
        }

        // Attention backward
        let dwo = cpu_mm(&cpu_transpose(&c.attn, bt, d), &dh1, d, bt, d);
        if let Some(g) = grads.get_mut(&format!("layers.{l}.w_o")) {
            g.copy_from_slice(&dwo);
        }
        let dattn = cpu_mm(&dh1, &cpu_transpose(wo, d, d), bt, d, d);
        let (dq, dk, dv) = cpu_causal_attn_bwd(
            &c.q, &c.k, &c.v_mat, &c.attn, &dattn, bsz, seq, heads, hdim, scale,
        );
        let n1_t = cpu_transpose(&c.n1, bt, d);
        if let Some(g) = grads.get_mut(&format!("layers.{l}.w_q")) {
            g.copy_from_slice(&cpu_mm(&n1_t, &dq, d, bt, d));
        }
        if let Some(g) = grads.get_mut(&format!("layers.{l}.w_k")) {
            g.copy_from_slice(&cpu_mm(&n1_t, &dk, d, bt, d));
        }
        if let Some(g) = grads.get_mut(&format!("layers.{l}.w_v")) {
            g.copy_from_slice(&cpu_mm(&n1_t, &dv, d, bt, d));
        }
        let dn1_q = cpu_mm(&dq, &cpu_transpose(wq, d, d), bt, d, d);
        let dn1_k = cpu_mm(&dk, &cpu_transpose(wk, d, d), bt, d, d);
        let dn1_v = cpu_mm(&dv, &cpu_transpose(wv, d, d), bt, d, d);
        let mut dn1 = vec![0.0_f32; bt * d];
        for i in 0..(bt * d) {
            dn1[i] = dn1_q[i] + dn1_k[i] + dn1_v[i];
        }
        let (dh_in_norm, dnorm1) = cpu_rmsnorm_bwd(&c.h_in, norm1, &dn1, &c.rrms1, bt, d);
        if let Some(g) = grads.get_mut(&format!("layers.{l}.norm1")) {
            g.copy_from_slice(&dnorm1);
        }
        dh = vec![0.0_f32; bt * d];
        for i in 0..(bt * d) {
            dh[i] = dh1[i] + dh_in_norm[i];
        }
    }

    // Embedding scatter-add grad
    if let Some(demb) = grads.get_mut("emb") {
        for (t, &tok) in inputs.iter().enumerate() {
            let off = (tok as usize) * d;
            for j in 0..d {
                demb[off + j] += dh[t * d + j];
            }
        }
    }

    (loss, grads)
}

fn quantize_t158_f32(w: &[f32]) -> Vec<f32> {
    w.iter()
        .map(|&v| {
            if v >= 0.5 {
                1.0
            } else if v <= -0.5 {
                -1.0
            } else {
                0.0
            }
        })
        .collect()
}

fn cpu_mm(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            let b_row = &b[p * n..(p + 1) * n];
            let c_row = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                c_row[j] += av * b_row[j];
            }
        }
    }
    out
}

fn cpu_transpose(a: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = a[r * cols + c];
        }
    }
    out
}

fn cpu_rmsnorm_fwd(
    x: &[f32],
    gamma: &[f32],
    rows: usize,
    d: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut y = vec![0.0_f32; rows * d];
    let mut rrms = vec![0.0_f32; rows];
    for r in 0..rows {
        let mut s2 = 0.0_f32;
        for j in 0..d {
            let v = x[r * d + j];
            s2 += v * v;
        }
        let rr = 1.0 / (s2 / (d as f32) + eps).sqrt();
        rrms[r] = rr;
        for j in 0..d {
            y[r * d + j] = x[r * d + j] * rr * gamma[j];
        }
    }
    (y, rrms)
}

fn cpu_rmsnorm_bwd(
    x: &[f32],
    gamma: &[f32],
    dy: &[f32],
    rrms: &[f32],
    rows: usize,
    d: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut dx = vec![0.0_f32; rows * d];
    let mut dgamma = vec![0.0_f32; d];
    for r in 0..rows {
        let rr = rrms[r];
        let mut dot = 0.0_f32;
        for j in 0..d {
            dot += dy[r * d + j] * gamma[j] * x[r * d + j];
        }
        let coeff = dot * rr * rr * rr / (d as f32);
        for j in 0..d {
            let xv = x[r * d + j];
            let dyv = dy[r * d + j];
            dx[r * d + j] = dyv * gamma[j] * rr - coeff * xv;
            dgamma[j] += dyv * xv * rr;
        }
    }
    (dx, dgamma)
}

#[allow(clippy::too_many_arguments)]
fn cpu_causal_attn_fwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    seq: usize,
    heads: usize,
    hdim: usize,
    scale: f32,
) -> Vec<f32> {
    let d = heads * hdim;
    let mut out = vec![0.0_f32; batch * seq * d];
    for b in 0..batch {
        for h in 0..heads {
            let hoff = h * hdim;
            for i in 0..seq {
                let q_off = (b * seq + i) * d + hoff;
                let mut scores = Vec::with_capacity(i + 1);
                let mut mx = f32::NEG_INFINITY;
                for j in 0..=i {
                    let k_off = (b * seq + j) * d + hoff;
                    let mut dot = 0.0_f32;
                    for p in 0..hdim {
                        dot += q[q_off + p] * k[k_off + p];
                    }
                    let s = dot * scale;
                    if s > mx {
                        mx = s;
                    }
                    scores.push(s);
                }
                let mut sum_e = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum_e += *s;
                }
                for (j, &w) in scores.iter().enumerate() {
                    let prob = w / sum_e;
                    let v_off = (b * seq + j) * d + hoff;
                    for p in 0..hdim {
                        out[q_off + p] += prob * v[v_off + p];
                    }
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn cpu_causal_attn_bwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &[f32],
    dout: &[f32],
    batch: usize,
    seq: usize,
    heads: usize,
    hdim: usize,
    scale: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let d = heads * hdim;
    let n = batch * seq * d;
    let mut dq = vec![0.0_f32; n];
    let mut dk = vec![0.0_f32; n];
    let mut dv = vec![0.0_f32; n];
    for b in 0..batch {
        for h in 0..heads {
            let hoff = h * hdim;
            for i in 0..seq {
                let q_off = (b * seq + i) * d + hoff;
                let mut di = 0.0_f32;
                for p in 0..hdim {
                    di += out[q_off + p] * dout[q_off + p];
                }
                let mut scores = Vec::with_capacity(i + 1);
                let mut mx = f32::NEG_INFINITY;
                for j in 0..=i {
                    let k_off = (b * seq + j) * d + hoff;
                    let mut dot = 0.0_f32;
                    for p in 0..hdim {
                        dot += q[q_off + p] * k[k_off + p];
                    }
                    let s = dot * scale;
                    if s > mx {
                        mx = s;
                    }
                    scores.push(s);
                }
                let mut sum_e = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum_e += *s;
                }
                for (j, &w) in scores.iter().enumerate() {
                    let prob = w / sum_e;
                    let k_off = (b * seq + j) * d + hoff;
                    let mut dp = 0.0_f32;
                    for p in 0..hdim {
                        dp += dout[q_off + p] * v[k_off + p];
                    }
                    let ds = prob * (dp - di) * scale;
                    for p in 0..hdim {
                        dq[q_off + p] += ds * k[k_off + p];
                        dk[k_off + p] += ds * q[q_off + p];
                        dv[k_off + p] += prob * dout[q_off + p];
                    }
                }
            }
        }
    }
    (dq, dk, dv)
}
