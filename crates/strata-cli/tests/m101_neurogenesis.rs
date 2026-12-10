//! Milestone 101 — Self-Expanding Lifelong Brain: Elastic Engram (`STENGM02`) & Bounded Neurogenesis.
//!
//! Verifies:
//! 1. Real NVIDIA `cuLink*` ELF64 CUBIN compilation with **0 B stack / 0 spill stores / 0 spill loads**
//!    across all 8 SM targets (`sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a, sm_120, sm_120a`).
//! 2. Live RTX 2070 SUPER GPU parity vs exact FP64 CPU reference (`<= 1e-5`) for `neuro_route_fwd`,
//!    `neuro_capsule_fuse_fwd`, and `neuro_capsule_fuse_bwd` (including exact `0.00e0` base-cone isolation).
//! 3. `STENGM02` Elastic Multi-Bank Zero-VRAM Engram creation, base-bank immutability, multi-bank lookup,
//!    and bit-exact (`0.00e0`) binary disk serialization/deserialization roundtrip.

use std::path::PathBuf;

use strata_codegen_ptx::{PtxTarget, emit_neuro_capsule_only_ptx};
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::neurogenesis::{ElasticEngramBankSet, f32_to_f16_bits};
use strata_runtime::{CudaSession, parse_ptxas_log};

fn f32_to_bytes_unused(_xs: &[f32]) -> usize {
    0
}

#[test]
fn m101_neurogenesis_8arch_0spill_cubins_live_parity_and_stengm02() {
    let Ok(session) = CudaSession::new(0) else {
        panic!("M101 requires live CUDA driver");
    };

    // 1. 8-Arch Real NVIDIA `cuLink*` ELF64 CUBIN Zero-Spill Audit
    let targets = [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm90a,
        PtxTarget::Sm100a,
        PtxTarget::Sm120,
        PtxTarget::Sm120a,
    ];
    for target in targets {
        let Ok(ptx) = emit_neuro_capsule_only_ptx(target) else {
            panic!("emit_neuro_capsule_only_ptx failed for {}", target.sm_str());
        };
        let Ok((cubin, log)) = session.compile_ptx_for_target_with_opts(&ptx, target, None) else {
            panic!("cuLink* failed for {}", target.sm_str());
        };
        assert!(
            cubin.len() >= 4 && &cubin[..4] == b"\x7fELF",
            "non-ELF CUBIN for {}",
            target.sm_str()
        );
        let st = parse_ptxas_log(&log);
        assert_eq!(st.max_stack_frame_bytes, 0, "{} stack > 0", target.sm_str());
        assert_eq!(st.max_lmem_bytes, 0, "{} lmem > 0", target.sm_str());
        assert_eq!(
            st.total_spill_stores,
            0,
            "{} spill stores > 0",
            target.sm_str()
        );
        assert_eq!(
            st.total_spill_loads,
            0,
            "{} spill loads > 0",
            target.sm_str()
        );
        println!(
            "[M101 CUBIN] {:7} ELF64 {:6} B | max_regs={:2} | stack=0 | spills=0/0",
            target.sm_str(),
            cubin.len(),
            st.max_registers
        );
    }

    // 2. Live GPU Parity: neuro_route_fwd + neuro_capsule_fuse_{fwd,bwd}
    let Ok(kernels) = GpuKernelLib::load(&session) else {
        panic!("GpuKernelLib::load failed");
    };
    let n_tok = 16usize;
    let d_dim = 64usize;
    let n_caps = 6usize;
    let scale = 4.0f32;
    let threshold = 0.25f32;
    let alpha = 0.75f32;

    let mut x = vec![0.0f32; n_tok * d_dim];
    let mut keys = vec![0.0f32; n_caps * d_dim];
    let mut cap_out = vec![0.0f32; n_tok * n_caps * d_dim];
    let mut dy = vec![0.0f32; n_tok * d_dim];
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((i as f32 * 0.37).sin() * 0.9) + ((i as f32 * 0.11).cos() * 0.4);
    }
    for (i, v) in keys.iter_mut().enumerate() {
        *v = ((i as f32 * 0.29 + 0.5).cos() * 0.8) - ((i as f32 * 0.17).sin() * 0.3);
    }
    // Make token 0 strongly aligned with capsule 2 and token 1 orthogonal/anti-aligned to all keys!
    for d in 0..d_dim {
        x[d] = keys[2 * d_dim + d];
        x[d_dim + d] = if d < 4 { -10.0 } else { 0.0 };
    }
    for c in 0..n_caps {
        for d in 0..4 {
            keys[c * d_dim + d] = 0.5;
        }
    }
    for (i, v) in cap_out.iter_mut().enumerate() {
        *v = ((i as f32 * 0.19).sin()) * 0.5;
    }
    for (i, v) in dy.iter_mut().enumerate() {
        *v = ((i as f32 * 0.23).cos()) * 0.6;
    }

    // Exact FP64 CPU Reference for neuro_route_fwd
    let mut ref_gates = vec![0.0f64; n_tok * n_caps];
    for i in 0..n_tok {
        let mut x2 = 0.0f64;
        for d in 0..d_dim {
            let xv = f64::from(x[i * d_dim + d]);
            x2 += xv * xv;
        }
        let inv_xn = 1.0 / (x2 + 1.0e-12).sqrt();
        let mut b1_v = 0.0f64;
        let mut b1_i = 0usize;
        let mut b2_v = 0.0f64;
        let mut b2_i = 0usize;
        for c in 0..n_caps {
            let mut dot = 0.0f64;
            let mut k2 = 0.0f64;
            for d in 0..d_dim {
                let xv = f64::from(x[i * d_dim + d]);
                let kv = f64::from(keys[c * d_dim + d]);
                dot += xv * kv;
                k2 += kv * kv;
            }
            let cos = (dot / (k2 + 1.0e-12).sqrt()) * inv_xn;
            let r = ((cos - f64::from(threshold)) * f64::from(scale)).max(0.0);
            if r > b1_v {
                b2_v = b1_v;
                b2_i = b1_i;
                b1_v = r;
                b1_i = c;
            } else if r > b2_v {
                b2_v = r;
                b2_i = c;
            }
        }
        if b1_v > 0.0 {
            let denom = (b1_v + b2_v).max(1.0);
            ref_gates[i * n_caps + b1_i] = b1_v / denom;
            if b2_v > 0.0 {
                ref_gates[i * n_caps + b2_i] = b2_v / denom;
            }
        }
    }

    let Ok(d_x) = session.alloc_and_upload_f32(&x) else {
        panic!("alloc x");
    };
    let Ok(d_keys) = session.alloc_and_upload_f32(&keys) else {
        panic!("alloc keys");
    };
    let Ok(d_gates) = session.alloc_bytes(n_tok * n_caps * 4) else {
        panic!("alloc gates");
    };
    let Ok(d_cap_out) = session.alloc_and_upload_f32(&cap_out) else {
        panic!("alloc cap_out");
    };
    let Ok(d_y) = session.alloc_bytes(n_tok * d_dim * 4) else {
        panic!("alloc y");
    };
    let Ok(d_dy) = session.alloc_and_upload_f32(&dy) else {
        panic!("alloc dy");
    };
    let Ok(d_dx) = session.alloc_bytes(n_tok * d_dim * 4) else {
        panic!("alloc dx");
    };
    let Ok(d_dcap) = session.alloc_bytes(n_tok * n_caps * d_dim * 4) else {
        panic!("alloc dcap");
    };
    let Ok(d_dgates) = session.alloc_bytes(n_tok * n_caps * 4) else {
        panic!("alloc dgates");
    };

    assert!(
        kernels
            .neuro_route_fwd_async(
                &d_x,
                &d_keys,
                &d_gates,
                n_tok as u32,
                d_dim as u32,
                n_caps as u32,
                scale,
                threshold,
            )
            .is_ok()
    );
    assert!(
        kernels
            .neuro_capsule_fuse_fwd_async(
                &d_x,
                &d_gates,
                &d_cap_out,
                &d_y,
                n_tok as u32,
                n_caps as u32,
                d_dim as u32,
                alpha,
            )
            .is_ok()
    );
    assert!(
        kernels
            .neuro_capsule_fuse_bwd_async(
                &d_dy,
                &d_gates,
                &d_cap_out,
                &d_dx,
                &d_dcap,
                &d_dgates,
                n_tok as u32,
                n_caps as u32,
                d_dim as u32,
                alpha,
            )
            .is_ok()
    );
    assert!(session.synchronize().is_ok());

    let _ = f32_to_bytes_unused(&x);
    let gpu_gates = d_gates.copy_to_host_f32(n_tok * n_caps).unwrap_or_default();
    let gpu_y = d_y.copy_to_host_f32(n_tok * d_dim).unwrap_or_default();
    let gpu_dx = d_dx.copy_to_host_f32(n_tok * d_dim).unwrap_or_default();
    let gpu_dcap = d_dcap
        .copy_to_host_f32(n_tok * n_caps * d_dim)
        .unwrap_or_default();
    let gpu_dgates = d_dgates
        .copy_to_host_f32(n_tok * n_caps)
        .unwrap_or_default();

    let route_err = gpu_gates
        .iter()
        .zip(ref_gates.iter())
        .map(|(&g, &r)| (f64::from(g) - r).abs())
        .fold(0.0f64, f64::max);
    // Token 1 must have EXACT 0.0 gates (hard base-cone isolation!)
    let tok1_max_gate = gpu_gates[n_caps..2 * n_caps]
        .iter()
        .copied()
        .fold(0.0f32, f32::max);
    assert_eq!(
        tok1_max_gate, 0.0,
        "base-isolated token leaked capsule gate!"
    );

    // Fuse forward + backward FP64 parity
    let mut fwd_err = 0.0f64;
    let mut dx_err = 0.0f64;
    let mut dcap_err = 0.0f64;
    let mut dgate_err = 0.0f64;
    for i in 0..n_tok {
        for d in 0..d_dim {
            let mut acc = 0.0f64;
            for c in 0..n_caps {
                let g = f64::from(gpu_gates[i * n_caps + c]);
                let co = f64::from(cap_out[(i * n_caps + c) * d_dim + d]);
                acc += g * co;
                let ref_dc = f64::from(alpha) * g * f64::from(dy[i * d_dim + d]);
                dcap_err = dcap_err
                    .max((f64::from(gpu_dcap[(i * n_caps + c) * d_dim + d]) - ref_dc).abs());
            }
            let ref_y = f64::from(x[i * d_dim + d]) + f64::from(alpha) * acc;
            fwd_err = fwd_err.max((f64::from(gpu_y[i * d_dim + d]) - ref_y).abs());
            dx_err =
                dx_err.max((f64::from(gpu_dx[i * d_dim + d]) - f64::from(dy[i * d_dim + d])).abs());
        }
        for c in 0..n_caps {
            let mut dot = 0.0f64;
            for d in 0..d_dim {
                dot +=
                    f64::from(dy[i * d_dim + d]) * f64::from(cap_out[(i * n_caps + c) * d_dim + d]);
            }
            let ref_dg = f64::from(alpha) * dot;
            dgate_err = dgate_err.max((f64::from(gpu_dgates[i * n_caps + c]) - ref_dg).abs());
        }
    }
    println!(
        "[M101 Live GPU Parity] route_err={route_err:.3e} | fuse_fwd={fwd_err:.3e} | dx={dx_err:.3e} | dcap={dcap_err:.3e} | dgate={dgate_err:.3e} | base_iso_gate={tok1_max_gate:.1e}"
    );
    assert!(route_err <= 1e-5, "route_err too high: {route_err}");
    assert!(fwd_err <= 1e-5, "fwd_err too high: {fwd_err}");
    assert!(dx_err <= 1e-6, "dx_err too high: {dx_err}");
    assert!(dcap_err <= 1e-5, "dcap_err too high: {dcap_err}");
    assert!(dgate_err <= 1e-5, "dgate_err too high: {dgate_err}");

    // 3. STENGM02 Elastic Zero-VRAM Multi-Bank Engram Roundtrip (`0.00e0` bitwise parity)
    let Ok(mut banks) = ElasticEngramBankSet::new_with_base(512, 32, 4) else {
        panic!("new_with_base failed");
    };
    banks.banks[0].weights_f16[0] = f32_to_f16_bits(1.25);
    banks.banks[0].weights_f16[33] = f32_to_f16_bits(-0.5);
    let Ok(b1) = banks.spawn_bank(256, 32, 4, "domain_01_rust") else {
        panic!("spawn_bank 1 failed");
    };
    let Ok(b2) = banks.spawn_bank(256, 32, 4, "domain_02_sql") else {
        panic!("spawn_bank 2 failed");
    };
    assert_eq!(b1, 1);
    assert_eq!(b2, 2);
    banks.banks[1].weights_f16[7] = f32_to_f16_bits(0.75);
    banks.banks[2].weights_f16[19] = f32_to_f16_bits(-2.0);
    assert!(banks.banks[0].frozen && !banks.banks[1].frozen);

    let tmp_path: PathBuf = std::env::temp_dir().join("strata_m101_test.stengm02");
    let Ok(written) = banks.save_stengm02(&tmp_path) else {
        panic!("save_stengm02 failed");
    };
    let Ok(reloaded) = ElasticEngramBankSet::load_stengm02(&tmp_path) else {
        panic!("load_stengm02 failed");
    };
    let _ = std::fs::remove_file(&tmp_path);
    assert_eq!(reloaded.banks.len(), 3);
    assert_eq!(reloaded.total_host_bytes(), banks.total_host_bytes());
    for (orig, load) in banks.banks.iter().zip(reloaded.banks.iter()) {
        assert_eq!(orig.bank_id, load.bank_id);
        assert_eq!(orig.salt, load.salt);
        assert_eq!(orig.frozen, load.frozen);
        assert_eq!(orig.domain_tag, load.domain_tag);
        assert_eq!(
            orig.weights_f16, load.weights_f16,
            "0.00e0 bitwise mismatch!"
        );
    }
    let Ok(v_before) = banks.lookup_weighted_f32([11, 22, 33], &[1.0, 0.5, 0.25]) else {
        panic!("lookup_weighted_f32 failed");
    };
    let Ok(v_after) = reloaded.lookup_weighted_f32([11, 22, 33], &[1.0, 0.5, 0.25]) else {
        panic!("reloaded lookup_weighted_f32 failed");
    };
    assert_eq!(
        v_before, v_after,
        "multi-bank lookup mismatch after reload!"
    );
    println!(
        "[M101 STENGM02] 3 elastic banks ({written} B on disk, {} B Host RAM, 0 B GPU VRAM) 0.00e0 bitwise reload PASS!",
        reloaded.total_host_bytes()
    );
}
