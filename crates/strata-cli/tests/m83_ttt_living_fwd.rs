//! Milestone 83 Integration Test: Single-Kernel SRAM-Resident Nonlinear `TTT-MLP` / `TTT-SwiGLU`
//! (`TTT-SGD-Mom` & 2-Step In-SRAM Newton-Schulz `TTT-Muon`) + `< 25 us` `0.00e0` Speculative Rollback.

use strata_codegen_ptx::{
    MUON_NS_A, MUON_NS_B, MUON_NS_C, MUON_NS_EPS, PtxTarget, emit_ttt_sram_only_ptx,
};
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::{CudaEvent, CudaSession, CudaStream, parse_ptxas_log};

const D: usize = 32;

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let f = (((s >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        out.push(f * scale);
    }
    out
}

fn sigmoid_f64(x: f64) -> f64 {
    let xc = x.clamp(-20.0, 20.0);
    1.0 / (1.0 + (-xc).exp())
}

fn matvec_f64(m: &[f64; D * D], x: &[f64; D]) -> [f64; D] {
    let mut y = [0.0_f64; D];
    for r in 0..D {
        let mut acc = 0.0;
        for c in 0..D {
            acc += m[r * D + c] * x[c];
        }
        y[r] = acc;
    }
    y
}

fn matmul_f64(a: &[f64; D * D], b: &[f64; D * D], trans_a: bool) -> [f64; D * D] {
    let mut c = [0.0_f64; D * D];
    for i in 0..D {
        for j in 0..D {
            let mut acc = 0.0;
            for k in 0..D {
                let av = if trans_a { a[k * D + i] } else { a[i * D + k] };
                acc += av * b[k * D + j];
            }
            c[i * D + j] = acc;
        }
    }
    c
}

fn muon_ns2_f64(m: &[f64; D * D]) -> [f64; D * D] {
    let norm = m.iter().map(|v| v * v).sum::<f64>().sqrt() + f64::from(MUON_NS_EPS);
    let mut x = [0.0_f64; D * D];
    for i in 0..D * D {
        x[i] = m[i] / norm;
    }
    let a_c = f64::from(MUON_NS_A);
    let b_c = f64::from(MUON_NS_B);
    let c_c = f64::from(MUON_NS_C);
    for _ in 0..2 {
        let a = matmul_f64(&x, &x, true); // X^T @ X
        let a2 = matmul_f64(&a, &a, false);
        let mut b = [0.0_f64; D * D];
        for i in 0..D * D {
            b[i] = b_c * a[i] + c_c * a2[i];
        }
        let xb = matmul_f64(&x, &b, false);
        for i in 0..D * D {
            x[i] = a_c * x[i] + xb[i];
        }
    }
    x
}

/// Exact FP64 CPU golden oracle for M83 Nonlinear TTT-MLP / TTT-SwiGLU (`TTT-SGD-Mom` & `TTT-Muon`).
#[allow(clippy::too_many_arguments)]
fn ttt_living_fwd_cpu_f64(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    eta: &[f32],
    lambda: &[f32],
    state_in: &[f32],
    bh: usize,
    seq_len: usize,
    b_ttt: usize,
    act_mode: u32,
    opt_mode: u32,
    mu: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut out = vec![0.0_f32; bh * seq_len * D];
    let mut state_out = vec![0.0_f32; bh * 4 * D * D];
    let mu64 = f64::from(mu);

    for h in 0..bh {
        let s_off = h * 4 * D * D;
        let mut w1 = [0.0_f64; D * D];
        let mut w2 = [0.0_f64; D * D];
        let mut m1 = [0.0_f64; D * D];
        let mut m2 = [0.0_f64; D * D];
        for i in 0..D * D {
            w1[i] = f64::from(state_in[s_off + i]);
            w2[i] = f64::from(state_in[s_off + D * D + i]);
            m1[i] = f64::from(state_in[s_off + 2 * D * D + i]);
            m2[i] = f64::from(state_in[s_off + 3 * D * D + i]);
        }

        let mut t0 = 0;
        while t0 < seq_len {
            let t1 = (t0 + b_ttt).min(seq_len);
            let bc = (t1 - t0) as f64;
            let mut g1 = [0.0_f64; D * D];
            let mut g2 = [0.0_f64; D * D];
            let mut sum_eta = 0.0_f64;
            let mut sum_lam = 0.0_f64;

            for t in t0..t1 {
                sum_eta += f64::from(eta[h * seq_len + t]);
                sum_lam += f64::from(lambda[h * seq_len + t]);
                let mut kt = [0.0_f64; D];
                let mut vt = [0.0_f64; D];
                for j in 0..D {
                    kt[j] = f64::from(k[(h * seq_len + t) * D + j]);
                    vt[j] = f64::from(v[(h * seq_len + t) * D + j]);
                }
                let z1 = matvec_f64(&w1, &kt);
                let mut hv = [0.0_f64; D];
                if act_mode == 0 {
                    for i in 0..D {
                        hv[i] = z1[i] * sigmoid_f64(z1[i]);
                    }
                } else {
                    for i in 0..16 {
                        hv[i] = z1[i] * sigmoid_f64(z1[i]) * z1[i + 16];
                    }
                }
                let w2h = matvec_f64(&w2, &hv);
                let mut d2 = [0.0_f64; D];
                for i in 0..D {
                    d2[i] = (kt[i] + w2h[i] - vt[i]) / bc;
                }
                for r in 0..D {
                    for c in 0..D {
                        g2[r * D + c] += d2[r] * hv[c];
                    }
                }
                let mut dh = [0.0_f64; D];
                for c in 0..D {
                    let mut acc = 0.0;
                    for r in 0..D {
                        acc += w2[r * D + c] * d2[r];
                    }
                    dh[c] = acc;
                }
                let mut d1 = [0.0_f64; D];
                if act_mode == 0 {
                    for i in 0..D {
                        let s = sigmoid_f64(z1[i]);
                        d1[i] = dh[i] * s * (1.0 + z1[i] * (1.0 - s));
                    }
                } else {
                    for i in 0..16 {
                        let g = z1[i];
                        let u = z1[i + 16];
                        let s = sigmoid_f64(g);
                        let silu = g * s;
                        let silu_p = s * (1.0 + g * (1.0 - s));
                        d1[i] = dh[i] * u * silu_p;
                        d1[i + 16] = dh[i] * silu;
                    }
                }
                for r in 0..D {
                    for c in 0..D {
                        g1[r * D + c] += d1[r] * kt[c];
                    }
                }
            }

            let eta_c = sum_eta / bc;
            let lam_c = sum_lam / bc;
            for i in 0..D * D {
                m1[i] = mu64 * m1[i] + g1[i];
                m2[i] = mu64 * m2[i] + g2[i];
            }
            let (u1, u2) = if opt_mode == 1 {
                (muon_ns2_f64(&m1), muon_ns2_f64(&m2))
            } else {
                (m1, m2)
            };
            for i in 0..D * D {
                w1[i] = lam_c * w1[i] - eta_c * u1[i];
                w2[i] = lam_c * w2[i] - eta_c * u2[i];
            }

            // Causal readout at updated (W1, W2)
            for t in t0..t1 {
                let mut qt = [0.0_f64; D];
                for j in 0..D {
                    qt[j] = f64::from(q[(h * seq_len + t) * D + j]);
                }
                let z1 = matvec_f64(&w1, &qt);
                let mut hv = [0.0_f64; D];
                if act_mode == 0 {
                    for i in 0..D {
                        hv[i] = z1[i] * sigmoid_f64(z1[i]);
                    }
                } else {
                    for i in 0..16 {
                        hv[i] = z1[i] * sigmoid_f64(z1[i]) * z1[i + 16];
                    }
                }
                let w2h = matvec_f64(&w2, &hv);
                for j in 0..D {
                    out[(h * seq_len + t) * D + j] = (qt[j] + w2h[j]) as f32;
                }
            }
            t0 = t1;
        }

        for i in 0..D * D {
            state_out[s_off + i] = w1[i] as f32;
            state_out[s_off + D * D + i] = w2[i] as f32;
            state_out[s_off + 2 * D * D + i] = m1[i] as f32;
            state_out[s_off + 3 * D * D + i] = m2[i] as f32;
        }
    }
    (out, state_out)
}

#[test]
fn m83_6arch_zero_spill_cubins() {
    let session = CudaSession::new(0).expect("CUDA device 0 required for M83");
    let targets = [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm90a,
        PtxTarget::Sm100a,
    ];
    for target in targets {
        let ptx = emit_ttt_sram_only_ptx(target).expect("emit TTT SRAM PTX");
        let (cubin, log) = session
            .compile_ptx_for_target_with_opts(&ptx, target, None)
            .unwrap_or_else(|e| panic!("cuLink failed on {}: {e}", target.sm_str()));
        assert!(cubin.len() >= 4 && &cubin[..4] == b"\x7fELF");
        let st = parse_ptxas_log(&log);
        println!(
            "[M83 6-Arch] {}: {} bytes ELF64, max_regs={}, lmem={}B, spills={}/{}B, stack={}B",
            target.sm_str(),
            cubin.len(),
            st.max_registers,
            st.max_lmem_bytes,
            st.total_spill_stores,
            st.total_spill_loads,
            st.max_stack_frame_bytes
        );
        assert_eq!(
            st.max_lmem_bytes,
            0,
            "lmem spill on {}: {log}",
            target.sm_str()
        );
        assert_eq!(
            st.total_spill_stores,
            0,
            "spill stores on {}: {log}",
            target.sm_str()
        );
        assert_eq!(
            st.total_spill_loads,
            0,
            "spill loads on {}: {log}",
            target.sm_str()
        );
        assert_eq!(
            st.max_stack_frame_bytes,
            0,
            "stack spill on {}: {log}",
            target.sm_str()
        );
    }
}

#[test]
fn m83_gpu_vs_cpu_parity_all_modes_and_speculative_rollback() {
    let session = CudaSession::new(0).expect("CUDA device 0 required");
    let kernels = GpuKernelLib::load(&session).expect("load GpuKernelLib");

    let bh = 4usize;
    let seq_len = 37usize; // intentionally non-multiple of 8/16/32 to verify tail chunks!
    let q = det_vec(bh * seq_len * D, 8301, 0.35);
    let k = det_vec(bh * seq_len * D, 8302, 0.35);
    let v = det_vec(bh * seq_len * D, 8303, 0.35);
    let eta: Vec<f32> = det_vec(bh * seq_len, 8304, 0.03)
        .into_iter()
        .map(|x| 0.05 + x.abs())
        .collect();
    let lambda: Vec<f32> = det_vec(bh * seq_len, 8305, 0.02)
        .into_iter()
        .map(|x| 0.96 + x)
        .collect();
    let state_in = det_vec(bh * 4 * D * D, 8306, 0.12);

    let d_q = session.alloc_and_upload_f32(&q).expect("q");
    let d_k = session.alloc_and_upload_f32(&k).expect("k");
    let d_v = session.alloc_and_upload_f32(&v).expect("v");
    let d_eta = session.alloc_and_upload_f32(&eta).expect("eta");
    let d_lam = session.alloc_and_upload_f32(&lambda).expect("lam");
    let d_sin = session.alloc_and_upload_f32(&state_in).expect("sin");
    let d_out = session.alloc_bytes(bh * seq_len * D * 4).expect("out");
    let d_sout = session.alloc_bytes(bh * 4 * D * D * 4).expect("sout");

    for &(act_mode, opt_mode, b_ttt, mu, label) in &[
        (0u32, 0u32, 1u32, 0.9_f32, "MLP-SiLU + SGD-Mom (b=1)"),
        (0u32, 0u32, 8u32, 0.85_f32, "MLP-SiLU + SGD-Mom (b=8)"),
        (0u32, 0u32, 16u32, 0.9_f32, "MLP-SiLU + SGD-Mom (b=16)"),
        (1u32, 0u32, 16u32, 0.9_f32, "SwiGLU   + SGD-Mom (b=16)"),
        (0u32, 1u32, 16u32, 0.9_f32, "MLP-SiLU + MuonNS2 (b=16)"),
        (1u32, 1u32, 32u32, 0.9_f32, "SwiGLU   + MuonNS2 (b=32)"),
    ] {
        let (y_cpu, s_cpu) = ttt_living_fwd_cpu_f64(
            &q,
            &k,
            &v,
            &eta,
            &lambda,
            &state_in,
            bh,
            seq_len,
            b_ttt as usize,
            act_mode,
            opt_mode,
            mu,
        );
        let n_chunks = seq_len.div_ceil(b_ttt as usize);
        let d_ckpt = session
            .alloc_bytes(bh * n_chunks * 4 * D * D * 4)
            .expect("ckpt");

        kernels
            .ttt_living_fwd_d32_async(
                &d_q,
                &d_k,
                &d_v,
                &d_eta,
                &d_lam,
                &d_sin,
                &d_out,
                d_sout.as_device_ptr(),
                d_ckpt.as_device_ptr(),
                bh as u32,
                seq_len as u32,
                b_ttt,
                act_mode,
                opt_mode,
                mu,
                1,
            )
            .expect("ttt fwd");
        session.synchronize().expect("sync");

        let y_gpu = d_out.copy_to_host_f32(bh * seq_len * D).expect("dl y");
        let s_gpu = d_sout.copy_to_host_f32(bh * 4 * D * D).expect("dl s");
        let y_err = y_gpu
            .iter()
            .zip(y_cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let s_err = s_gpu
            .iter()
            .zip(s_cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        println!("[M83 Parity] {label:<28} | out max_err={y_err:.3e} | state max_err={s_err:.3e}");
        assert!(y_err <= 2e-5, "{label} output parity failed: {y_err:.3e}");
        assert!(s_err <= 2e-5, "{label} state parity failed: {s_err:.3e}");
    }

    // Speculative Snapshot + Mutate + Rollback: 0.00e0 bit-exact parity in < 25 us!
    let n_heads_layer = 32usize; // 32 heads * 4 * 32 * 32 * 4B = 512 KiB full-layer plastic state
    let state_floats = n_heads_layer * 4 * D * D;
    let init_512k = det_vec(state_floats, 8399, 0.15);
    let d_live = session.alloc_and_upload_f32(&init_512k).expect("live");
    let d_snap = session.alloc_bytes(state_floats * 4).expect("snap");
    let d_mut = session
        .alloc_and_upload_f32(&det_vec(state_floats, 9999, 0.5))
        .expect("mut");

    let stream = CudaStream::new(&session).expect("stream");
    kernels.set_active_stream(stream.raw());
    // Snapshot -> overwrite live with speculative draft state -> rollback from snapshot!
    kernels
        .ttt_state_copy_async(&d_live, &d_snap, state_floats as u32)
        .expect("snap");
    kernels
        .ttt_state_copy_async(&d_mut, &d_live, state_floats as u32)
        .expect("mutate");
    kernels
        .ttt_state_copy_async(&d_snap, &d_live, state_floats as u32)
        .expect("rollback");
    stream.synchronize().expect("sync rb");

    let after_rb = d_live.copy_to_host_f32(state_floats).expect("dl rb");
    let rb_err = after_rb
        .iter()
        .zip(init_512k.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert_eq!(
        rb_err, 0.0,
        "speculative rollback must be 0.00e0 bit-exact!"
    );

    // Time pure GPU rollback of 512 KiB state
    for _ in 0..10 {
        kernels
            .ttt_state_copy_async(&d_snap, &d_live, state_floats as u32)
            .expect("warm");
    }
    stream.synchronize().expect("sync w");
    let ev0 = CudaEvent::new_timed(&session).expect("e0");
    let ev1 = CudaEvent::new_timed(&session).expect("e1");
    ev0.record(&stream).expect("r0");
    for _ in 0..100 {
        kernels
            .ttt_state_copy_async(&d_snap, &d_live, state_floats as u32)
            .expect("rb");
    }
    ev1.record(&stream).expect("r1");
    ev1.synchronize().expect("s1");
    let rb_us = (CudaEvent::elapsed_ms(&ev0, &ev1).expect("ms") as f64) * 1000.0 / 100.0;
    println!("[M83 Rollback] 512 KiB (32H) state rollback = {rb_us:.2} us, parity = {rb_err:.2e}");
    assert!(rb_us < 25.0, "rollback {rb_us:.2} us >= 25 us target!");
    kernels.set_active_stream(std::ptr::null_mut());
}
