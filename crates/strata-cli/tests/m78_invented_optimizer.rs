//! Milestone 78 — Live RTX 2070 SUPER Verification for `strata invent --mode optimizer`.
//!
//! Verifies:
//! 1. `OptEquationGenerator` produces >= 160 strictly unique canonicalized equations with
//!    deduplication active and every candidate passing static stability contracts.
//! 2. `compile_opt_equation_str` emits clean `.str` source verified through
//!    `parse -> check_program -> lower_program -> strata_ir::verify`.
//! 3. ALL 6 NVIDIA SM targets (`sm_75, sm_80, sm_89, sm_90, sm_90a, sm_100a`) compile BOTH the
//!    universal vectorized (`ld.global.v4.f32`) multi-tensor optimizer PTX AND specialized
//!    zero-branch PTX (1-state & 2-state) via real `cuLink*` into ELF64 CUBINs with `0` spills.
//! 4. Live GPU numerical parity (`<= 1e-5`) of `multi_invented_opt_step_async` across ALL 8
//!    preconditioners, 4 momentum rules, 4 caution modes, 4 trust modes, and 3 weight decay modes!

use std::collections::HashSet;

use strata_codegen_ptx::{
    InventedOptPtxSpec, PtxTarget, emit_invented_opt_only_ptx, emit_specialized_invented_opt_ptx,
};
use strata_invent::{
    CautionRule, MomentumRule, OptEquation, OptEquationGenerator, OptStateMode, PrecondRule,
    TrustRule, WeightDecayMode, compile_opt_equation_str,
};
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::{CudaSession, parse_ptxas_log};

fn pack_modes(m: [u32; 6]) -> u32 {
    (m[0] & 0xf)
        | ((m[1] & 0xf) << 4)
        | ((m[2] & 0xf) << 8)
        | ((m[3] & 0xf) << 12)
        | ((m[4] & 0xf) << 16)
        | ((m[5] & 0xf) << 20)
}

#[allow(clippy::too_many_arguments)]
fn cpu_ref_opt_step(
    w: &mut [f32],
    g: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    modes: [u32; 6],
    lr: f32,
    wd: f32,
    b1: f32,
    b2: f32,
    inv_bc1: f32,
    inv_bc2: f32,
    eps: f32,
    blend: f32,
    trust_c: f32,
    c_boost: f32,
    c_floor: f32,
    gd_alpha: f32,
) {
    let one_state = modes[0] == 1;
    let mom_mode = modes[1];
    let pre_mode = modes[2];
    let caut_mode = modes[3];
    let trust_mode = modes[4];
    let wd_mode = modes[5];

    for i in 0..w.len() {
        let wi = f64::from(w[i]);
        let gi = f64::from(g[i]);
        let m_prev = f64::from(m[i]);
        let v_prev = f64::from(v[i]);
        let b1d = f64::from(b1);
        let b2d = f64::from(b2);

        let (m_new, u_raw) = match mom_mode {
            0 => {
                let mn = b1d * m_prev + (1.0 - b1d) * gi;
                (mn, mn * f64::from(inv_bc1))
            }
            1 => {
                let mn = b1d * m_prev + (1.0 - b1d) * gi;
                let ur = (b1d * mn + (1.0 - b1d) * gi) * f64::from(inv_bc1);
                (mn, ur)
            }
            2 => {
                let ur = b1d * m_prev + (1.0 - b1d) * gi;
                let mn = b2d * m_prev + (1.0 - b2d) * gi;
                (mn, ur)
            }
            _ => {
                let mn = b1d * m_prev + (1.0 - b1d) * gi;
                let ur = (mn + f64::from(gd_alpha) * (gi - m_prev)) * f64::from(inv_bc1);
                (mn, ur)
            }
        };

        let mut v_new = v_prev;
        let mut u = match pre_mode {
            0 => {
                v_new = b2d * v_prev + (1.0 - b2d) * gi * gi;
                u_raw / ((v_new * f64::from(inv_bc2)).sqrt() + f64::from(eps))
            }
            1 => (u_raw * f64::from(blend)).tanh(),
            2 => {
                if u_raw > 0.0 {
                    1.0
                } else if u_raw < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }
            3 => {
                v_new = b2d * v_prev + (1.0 - b2d) * gi * gi;
                let r = u_raw / ((v_new * f64::from(inv_bc2)).sqrt() + f64::from(eps));
                (1.0 - f64::from(blend)) * r + f64::from(blend) * r.tanh()
            }
            4 => {
                let d = gi - m_new;
                v_new = b2d * v_prev + (1.0 - b2d) * d * d;
                u_raw / ((v_new * f64::from(inv_bc2)).sqrt() + f64::from(eps))
            }
            5 => {
                v_new = b2d * v_prev + (1.0 - b2d) * gi * gi;
                u_raw
                    / ((v_new * f64::from(inv_bc2)).sqrt()
                        + f64::from(blend) * gi.abs()
                        + f64::from(eps))
            }
            6 => {
                let denom =
                    (u_raw * u_raw + f64::from(blend) * gi * gi + f64::from(eps) * f64::from(eps))
                        .sqrt();
                u_raw / denom
            }
            _ => {
                let d = gi - m_new;
                v_new = b2d * v_prev + (1.0 - b2d) * d * d;
                let r = u_raw / ((v_new * f64::from(inv_bc2)).sqrt() + f64::from(eps));
                (1.0 - f64::from(blend)) * r + f64::from(blend) * r.tanh()
            }
        };

        match caut_mode {
            0 => {}
            1 => {
                u *= if u * gi > 0.0 {
                    f64::from(c_boost)
                } else {
                    0.0
                };
            }
            2 => {
                u *= if u * gi > 0.0 {
                    f64::from(c_boost)
                } else {
                    f64::from(c_floor)
                };
            }
            _ => {
                let prod = u * gi;
                let s = (4.0 * prod / (prod.abs() + f64::from(eps))).tanh();
                let sig = 0.5 * (1.0 + s);
                let gate = f64::from(c_floor) + (f64::from(c_boost) - f64::from(c_floor)) * sig;
                u *= gate;
            }
        }

        match trust_mode {
            0 => {}
            1 => {
                let tc = f64::from(trust_c);
                u = (tc * u) / (tc + u.abs());
            }
            2 => {
                let tc = f64::from(trust_c);
                u = tc * (u / tc).tanh();
            }
            _ => {
                let tc = f64::from(trust_c);
                u = u.clamp(-tc, tc);
            }
        }

        let w_new = match wd_mode {
            0 => wi * (1.0 - f64::from(lr) * f64::from(wd)) - f64::from(lr) * u,
            1 => {
                let wd_eff = if u * wi > 0.0 { f64::from(wd) } else { 0.0 };
                wi - f64::from(lr) * (u + wd_eff * wi)
            }
            _ => {
                let wd_eff = if u * wi > 0.0 {
                    1.25 * f64::from(wd)
                } else {
                    0.5 * f64::from(wd)
                };
                wi - f64::from(lr) * (u + wd_eff * wi)
            }
        };

        w[i] = w_new as f32;
        m[i] = m_new as f32;
        if !one_state {
            v[i] = v_new as f32;
        }
    }
}

#[test]
fn m78_optimizer_space_generates_160_unique_verified_str_equations() {
    let mut opt_gen = OptEquationGenerator::new(0x78_2026);
    let eqs = opt_gen.generate_unique(160);
    assert_eq!(
        eqs.len(),
        160,
        "must generate 160 distinct canonical equations"
    );
    let unique_hashes: HashSet<_> = eqs.iter().map(OptEquation::canonical_hash).collect();
    assert_eq!(unique_hashes.len(), 160);

    // Canonicalizer must deduplicate unused parameter perturbations cleanly!
    let mut a = OptEquation::lion();
    let mut b = OptEquation::lion();
    a.trust_scale = 2.0;
    b.trust_scale = 7.5; // unused when trust_mode == None
    assert_eq!(a.canonical_hash(), b.canonical_hash());

    // Compile all 9 seed families + 15 mutated equations to verified TensorIR!
    for eq in eqs.iter().take(24) {
        let (src, _mod) = compile_opt_equation_str(eq, 64)
            .unwrap_or_else(|e| panic!("failed to compile {} -> {e}", eq.name));
        assert!(src.contains("fn invented_opt_step"));
    }
}

#[test]
fn m78_six_arch_zero_spill_cubins_and_live_gpu_parity_all_modes() {
    let session = CudaSession::new(0).expect("CUDA GPU required");
    let targets = [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm90a,
        PtxTarget::Sm100a,
    ];

    // 1. Audit universal + specialized 1-state + specialized 2-state across ALL 6 NVIDIA arches!
    let specs = [
        (
            "2state_nesterov_belief_cautious",
            InventedOptPtxSpec {
                modes: [0, 1, 7, 2, 1, 1],
                params: [0.9, 0.99, 0.25, 3.0, 1.30, 0.20, 0.0, 1e-8],
            },
        ),
        (
            "1state_nesterov_selfrms_cautious",
            InventedOptPtxSpec {
                modes: [1, 1, 6, 3, 2, 1],
                params: [0.9, 0.0, 0.35, 2.5, 1.30, 0.25, 0.0, 1e-8],
            },
        ),
        (
            "1state_lion_exact",
            InventedOptPtxSpec {
                modes: [1, 2, 2, 0, 0, 0],
                params: [0.9, 0.99, 0.0, 0.0, 1.0, 0.0, 0.0, 1e-8],
            },
        ),
    ];

    for target in targets {
        let ptx_uni = emit_invented_opt_only_ptx(target).expect("emit universal opt PTX");
        let (cubin, log) = session
            .compile_ptx_for_target_with_opts(&ptx_uni, target, None)
            .unwrap_or_else(|e| panic!("cuLink failed universal {}: {e}", target.sm_str()));
        assert_eq!(&cubin[..4], b"\x7fELF");
        let stats = parse_ptxas_log(&log);
        let spills = stats.max_lmem_bytes
            + stats.total_spill_stores
            + stats.total_spill_loads
            + stats.max_stack_frame_bytes;
        assert_eq!(
            spills,
            0,
            "universal invented opt spilled {spills} B on {}:\n{log}",
            target.sm_str()
        );

        for (label, spec) in &specs {
            let ptx_s = emit_specialized_invented_opt_ptx(spec, target).expect("emit spec PTX");
            let (cb, lg) = session
                .compile_ptx_for_target_with_opts(&ptx_s, target, None)
                .unwrap_or_else(|e| panic!("cuLink failed {label} {}: {e}", target.sm_str()));
            assert_eq!(&cb[..4], b"\x7fELF");
            let st = parse_ptxas_log(&lg);
            let sp = st.max_lmem_bytes
                + st.total_spill_stores
                + st.total_spill_loads
                + st.max_stack_frame_bytes;
            assert_eq!(
                sp,
                0,
                "specialized {label} spilled {sp} B on {}:\n{lg}",
                target.sm_str()
            );
        }
    }

    // 2. Live GPU numerical parity (including unaligned tail n = 4103!) across ALL mode combinations!
    let kernels = GpuKernelLib::load(&session).expect("load GpuKernelLib");
    let n = 4103usize; // exercises BOTH 4-wide v4.f32 loop AND scalar tail!
    let test_cases: Vec<OptEquation> = vec![
        OptEquation::adamw(),
        OptEquation::lion(),
        OptEquation {
            name: "c_nesterov_belief_soft".to_owned(),
            state_mode: OptStateMode::TwoStateMV,
            mom_mode: MomentumRule::NesterovLookahead,
            precond_mode: PrecondRule::BeliefVarianceRms,
            caution_mode: CautionRule::SoftTanhAlign,
            trust_mode: TrustRule::SoftRational,
            wd_mode: WeightDecayMode::CautiousDecoupled,
            beta1: 0.9,
            beta2: 0.99,
            blend: 0.0,
            trust_scale: 3.0,
            caution_boost: 1.35,
            caution_floor: 0.2,
            grad_diff_alpha: 0.0,
            eps: 1e-8,
        },
        OptEquation {
            name: "c_graddiff_hybrid_hard".to_owned(),
            state_mode: OptStateMode::TwoStateMV,
            mom_mode: MomentumRule::GradDiffLookahead,
            precond_mode: PrecondRule::HybridRmsSign,
            caution_mode: CautionRule::HardMask,
            trust_mode: TrustRule::TanhTrust,
            wd_mode: WeightDecayMode::AsymmetricDecoupled,
            beta1: 0.88,
            beta2: 0.98,
            blend: 0.3,
            trust_scale: 2.5,
            caution_boost: 1.4,
            caution_floor: 0.0,
            grad_diff_alpha: 0.25,
            eps: 1e-8,
        },
        OptEquation {
            name: "c_damped_floor_clip".to_owned(),
            state_mode: OptStateMode::TwoStateMV,
            mom_mode: MomentumRule::Ema,
            precond_mode: PrecondRule::DampedRms,
            caution_mode: CautionRule::FloorMask,
            trust_mode: TrustRule::HardClip,
            wd_mode: WeightDecayMode::CautiousDecoupled,
            beta1: 0.9,
            beta2: 0.99,
            blend: 0.2,
            trust_scale: 2.0,
            caution_boost: 1.25,
            caution_floor: 0.25,
            grad_diff_alpha: 0.0,
            eps: 1e-8,
        },
        OptEquation {
            name: "c_1state_selfrms".to_owned(),
            state_mode: OptStateMode::OneStateM,
            mom_mode: MomentumRule::NesterovLookahead,
            precond_mode: PrecondRule::OneStateSelfRms,
            caution_mode: CautionRule::FloorMask,
            trust_mode: TrustRule::SoftRational,
            wd_mode: WeightDecayMode::CautiousDecoupled,
            beta1: 0.9,
            beta2: 0.0,
            blend: 0.35,
            trust_scale: 2.5,
            caution_boost: 1.3,
            caution_floor: 0.2,
            grad_diff_alpha: 0.0,
            eps: 1e-8,
        },
        OptEquation {
            name: "c_1state_smoothsign".to_owned(),
            state_mode: OptStateMode::OneStateM,
            mom_mode: MomentumRule::DualBetaInterp,
            precond_mode: PrecondRule::SmoothSign,
            caution_mode: CautionRule::None,
            trust_mode: TrustRule::None,
            wd_mode: WeightDecayMode::Decoupled,
            beta1: 0.9,
            beta2: 0.98,
            blend: 2.5,
            trust_scale: 0.0,
            caution_boost: 1.0,
            caution_floor: 0.0,
            grad_diff_alpha: 0.0,
            eps: 1e-8,
        },
        OptEquation {
            name: "c_hybrid_belief_sign".to_owned(),
            state_mode: OptStateMode::TwoStateMV,
            mom_mode: MomentumRule::GradDiffLookahead,
            precond_mode: PrecondRule::HybridBeliefSign,
            caution_mode: CautionRule::SoftTanhAlign,
            trust_mode: TrustRule::TanhTrust,
            wd_mode: WeightDecayMode::CautiousDecoupled,
            beta1: 0.9,
            beta2: 0.99,
            blend: 0.25,
            trust_scale: 3.0,
            caution_boost: 1.3,
            caution_floor: 0.15,
            grad_diff_alpha: 0.2,
            eps: 1e-8,
        },
    ];

    let mut worst_err = 0.0_f32;
    for eq in &test_cases {
        let (modes, params) = eq.to_ptx_descriptor();
        let mut w_cpu: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.13).sin()) * 0.5).collect();
        let g_cpu: Vec<f32> = (0..n)
            .map(|i| ((i as f32 * 0.37 + 0.5).cos()) * 0.15 + 1e-3)
            .collect();
        let mut m_cpu: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.29).sin()) * 0.05).collect();
        let mut v_cpu: Vec<f32> = (0..n)
            .map(|i| 0.01 + ((i as f32 * 0.17).cos().abs()) * 0.02)
            .collect();

        let d_w = session.alloc_and_upload_f32(&w_cpu).expect("d_w");
        let d_g = session.alloc_and_upload_f32(&g_cpu).expect("d_g");
        let d_m = session.alloc_and_upload_f32(&m_cpu).expect("d_m");
        let d_v = session.alloc_and_upload_f32(&v_cpu).expect("d_v");

        let lr = 3e-3_f32;
        let wd = 1e-2_f32;
        let b1 = params[0];
        let b2 = if params[1] > 0.0 { params[1] } else { 0.99 };
        let step = 5_i32;
        let inv_bc1 = 1.0_f32 / (1.0 - b1.powi(step));
        let inv_bc2 = 1.0_f32 / (1.0 - b2.powi(step));
        let sched = vec![
            lr, wd, b1, b2, inv_bc1, inv_bc2, params[7], params[2], params[3], params[4],
            params[5], params[6], 0.0, 0.0, 0.0, 0.0,
        ];
        let d_sched = session.alloc_and_upload_f32(&sched).expect("d_sched");

        // Build 64-byte param descriptor + chunk_map (`ceil(4103 / 4096) = 2` chunks!)
        let mut desc = vec![0u8; 64];
        desc[0..8].copy_from_slice(&d_w.as_device_ptr().to_le_bytes());
        desc[8..16].copy_from_slice(&d_g.as_device_ptr().to_le_bytes());
        desc[16..24].copy_from_slice(&d_m.as_device_ptr().to_le_bytes());
        let v_ptr = if modes[0] == 1 {
            0u64 // proves 1-state kernel NEVER touches v pointer!
        } else {
            d_v.as_device_ptr()
        };
        desc[24..32].copy_from_slice(&v_ptr.to_le_bytes());
        desc[48..52].copy_from_slice(&(n as u32).to_le_bytes());
        desc[52..56].copy_from_slice(&1u32.to_le_bytes()); // wd_flag=1
        let d_desc = session.alloc_and_upload_u8(&desc).expect("d_desc");

        let n_chunks = (n as u32).div_ceil(4096);
        let mut cmap = Vec::with_capacity((n_chunks as usize) * 8);
        for c in 0..n_chunks {
            cmap.extend_from_slice(&0u32.to_le_bytes());
            cmap.extend_from_slice(&(c * 4096).to_le_bytes());
        }
        let d_cmap = session.alloc_and_upload_u8(&cmap).expect("d_cmap");

        kernels
            .multi_invented_opt_step_async(
                &d_desc,
                &d_cmap,
                &d_sched,
                0,
                n_chunks,
                true,
                pack_modes(modes),
            )
            .expect("launch invented opt");
        session.synchronize().expect("sync");

        cpu_ref_opt_step(
            &mut w_cpu, &g_cpu, &mut m_cpu, &mut v_cpu, modes, lr, wd, b1, b2, inv_bc1, inv_bc2,
            params[7], params[2], params[3], params[4], params[5], params[6],
        );

        let w_gpu = d_w.copy_to_host_f32(n).expect("copy w");
        let m_gpu = d_m.copy_to_host_f32(n).expect("copy m");
        let g_gpu = d_g.copy_to_host_f32(n).expect("copy g");
        for i in 0..n {
            assert_eq!(g_gpu[i], 0.0, "zero_grad failed at {i} for {}", eq.name);
            let ew = (w_gpu[i] - w_cpu[i]).abs();
            let em = (m_gpu[i] - m_cpu[i]).abs();
            worst_err = worst_err.max(ew).max(em);
            assert!(
                ew <= 1e-5 && em <= 1e-5,
                "{}: parity mismatch at {i}: w=({} vs {}), m=({} vs {})",
                eq.name,
                w_gpu[i],
                w_cpu[i],
                m_gpu[i],
                m_cpu[i]
            );
        }
    }
    println!(
        "[M78 6-Arch 0-Spill CUBINs & Live GPU Parity] 6/6 SM targets 0 spills | 8/8 optimizer families PASS (worst_err={worst_err:.2e}, 1-state null-v verified!)"
    );
}
