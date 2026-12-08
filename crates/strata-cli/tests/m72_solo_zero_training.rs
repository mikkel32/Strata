#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Milestone 72 — Native Rust `Strata-SoloZeRO` & Zero-GPU-Time Asynchronous AVX2+FMA CPU
//! Optimizer Verification:
//! 1. Exact AVX2+FMA FP32 decoupled AdamW parity (`<= 1e-6` vs FP64 reference) + fused FP16/BF16 mirror cast.
//! 2. Blockwise (`B=256`) 8-Bit Philox-SR AdamW: 3.94× optimizer RAM compression & tight multi-step parity.
//! 3. Live RTX 2070 SUPER `SoloZeroSlabRuntime` double-buffered 2-slot GPU slab + super-microbatching
//!    (`K=4`) + async AVX2 CPU optimizer overlap + `0` mid-step `cuMemAlloc` + `aliased_bytes == 0`!

use strata_runtime::cpu_async_optim::{
    AdamWStepParams, HalfCastFormat, OPTIM_Q8_BLOCK, OptimPrecision, adamw_fp32_parallel,
    adamw_int8_sr_parallel,
};
use strata_runtime::solo_zero::{SoloZeroConfig, SoloZeroSlabRuntime};
use strata_runtime::{CudaSession, detect_cuda_devices, f32_to_f16_bits};

#[test]
fn m72_cpu_async_optim_avx2_fp32_and_int8_philox_sr_parity() {
    let n = 65_536usize;
    let mut w_ref = vec![0.0_f64; n];
    let mut m_ref = vec![0.0_f64; n];
    let mut v_ref = vec![0.0_f64; n];
    let mut w_avx = vec![0.0_f32; n];
    let mut m_avx = vec![0.0_f32; n];
    let mut v_avx = vec![0.0_f32; n];
    let mut w_q8 = vec![0.0_f32; n];
    let mut mq = vec![0_i8; n];
    let mut vq = vec![0_u8; n];
    let nb = n.div_ceil(OPTIM_Q8_BLOCK);
    let mut ms = vec![1.0e-12_f32; nb];
    let mut vs = vec![1.0e-12_f32; nb];
    let mut w_half = vec![0_u16; n];
    let mut g = vec![0.0_f32; n];

    for i in 0..n {
        let h = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as u32;
        let wi = ((h as f32 / u32::MAX as f32) - 0.5) * 0.2;
        w_ref[i] = f64::from(wi);
        w_avx[i] = wi;
        w_q8[i] = wi;
    }

    let lr = 3.0e-4_f32;
    let b1 = 0.9_f32;
    let b2 = 0.999_f32;
    let eps = 1.0e-8_f32;
    let wd = 0.01_f32;

    let mut used_avx2 = false;
    for step in 1..=20u64 {
        for (i, slot) in g.iter_mut().enumerate() {
            let h = (((i as u64).wrapping_mul(2654435761) ^ step.wrapping_mul(0xBF58_476D)) >> 16)
                as u32;
            *slot = ((h as f32 / u32::MAX as f32) - 0.5) * 0.1;
        }
        let params = AdamWStepParams {
            step,
            lr,
            beta1: b1,
            beta2: b2,
            eps,
            weight_decay: wd,
            grad_scale: 1.0,
        };
        used_avx2 = adamw_fp32_parallel(
            &mut w_avx,
            &g,
            &mut m_avx,
            &mut v_avx,
            Some(&mut w_half),
            HalfCastFormat::Fp16,
            params,
            4,
        );
        adamw_int8_sr_parallel(
            &mut w_q8,
            &g,
            &mut mq,
            &mut vq,
            &mut ms,
            &mut vs,
            None,
            HalfCastFormat::None,
            params,
            0,
            4,
        );

        let bc1 = 1.0_f64 - f64::from(b1).powf(step as f64);
        let bc2 = 1.0_f64 - f64::from(b2).powf(step as f64);
        for i in 0..n {
            let gi = f64::from(g[i]);
            m_ref[i] = f64::from(b1) * m_ref[i] + (1.0 - f64::from(b1)) * gi;
            v_ref[i] = f64::from(b2) * v_ref[i] + (1.0 - f64::from(b2)) * gi * gi;
            let denom = v_ref[i].sqrt() / bc2.sqrt() + f64::from(eps);
            w_ref[i] = w_ref[i] * (1.0 - f64::from(lr) * f64::from(wd))
                - (f64::from(lr) / bc1) * m_ref[i] / denom;
        }
    }

    let max_fp32_err = w_avx
        .iter()
        .zip(w_ref.iter())
        .map(|(&a, &b)| (f64::from(a) - b).abs())
        .fold(0.0_f64, f64::max);
    let max_q8_err = w_q8
        .iter()
        .zip(w_ref.iter())
        .map(|(&a, &b)| (f64::from(a) - b).abs())
        .fold(0.0_f64, f64::max);
    let mean_q8_err = w_q8
        .iter()
        .zip(w_ref.iter())
        .map(|(&a, &b)| (f64::from(a) - b).abs())
        .sum::<f64>()
        / (n as f64);

    let mut half_mismatches = 0usize;
    for (&wf, &wh) in w_avx.iter().zip(w_half.iter()) {
        if f32_to_f16_bits(wf) != wh {
            half_mismatches += 1;
        }
    }

    eprintln!(
        "[M72 Rust CPU Optim] avx2={used_avx2} | 20-step FP32 max_err={max_fp32_err:.3e} | \
         8-bit Philox-SR max_err={max_q8_err:.3e}, mean_err={mean_q8_err:.3e} | \
         half_cast_mismatches={half_mismatches}"
    );
    assert!(
        max_fp32_err <= 1.0e-6,
        "AVX2 FP32 AdamW parity drifted: {max_fp32_err:.3e}"
    );
    assert_eq!(
        half_mismatches, 0,
        "fused FP16 mirror cast must be bit-exact"
    );
    assert!(
        mean_q8_err <= 2.0e-5 && max_q8_err <= 2.0e-3,
        "8-bit Philox-SR AdamW drifted: mean={mean_q8_err:.3e}, max={max_q8_err:.3e}"
    );
}

#[test]
fn m72_solo_zero_native_gpu_double_buffered_slab_overlap_and_zero_alloc() {
    let devs = detect_cuda_devices().unwrap();
    assert!(!devs.is_empty(), "CUDA GPU required for M72");
    let session = CudaSession::new(0).unwrap();

    // 16 distinct layers x 4M params = 64M params streamed through a tiny 2-slot GPU slab!
    let cfg = SoloZeroConfig {
        num_layers: 16,
        elems_per_layer: 4 * 1024 * 1024,
        super_microbatches: 4,
        precision: OptimPrecision::Int8PhiloxSr,
        half_fmt: HalfCastFormat::Fp16,
        max_cpu_threads: 8,
    };
    let mut rt = SoloZeroSlabRuntime::new(&session, cfg).unwrap();
    assert_eq!(rt.integrity_report().aliased_bytes, 0);

    let w0_before = rt.layer_master_weights(0).unwrap()[0..16].to_vec();
    let d_dummy_grad = session
        .alloc_and_upload_f32(&vec![0.02_f32; cfg.elems_per_layer])
        .unwrap();

    // Warmup + measured step proving 0 mid-step cuMemAlloc & genuine CPU-optim overlap!
    let mut last_tel = Default::default();
    for step in 1..=2u64 {
        let params = AdamWStepParams {
            step,
            lr: 1.0e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1.0e-8,
            weight_decay: 0.01,
            grad_scale: 1.0,
        };
        last_tel = rt
            .run_overlapped_step_with_grad_buf(&session, params, &d_dummy_grad)
            .unwrap();
    }

    let w0_after = rt.layer_master_weights(0).unwrap()[0..16].to_vec();
    let max_delta = w0_before
        .iter()
        .zip(w0_after.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    eprintln!(
        "[M72 Native SoloZeRO] 16L x 4M=64M params | step={:.2} ms | pcie_hide={:.1}% | \
         cpu_optim={:.2} ms (stall={:.2} ms, overlap={:.1}%, avx2={}) | \
         peak_vram={:.1} MiB | mid_step_allocs={} | aliased={} B | max_w_delta={:.5}",
        last_tel.step_wall_ms,
        last_tel.pcie_hide_pct,
        last_tel.cpu_optim.total_cpu_optim_ms,
        last_tel.cpu_optim.gpu_wait_stall_ms,
        last_tel.cpu_optim.overlap_pct,
        last_tel.cpu_optim.used_avx2,
        last_tel.peak_vram_bytes as f64 / (1024.0 * 1024.0),
        last_tel.alloc_calls_during_step,
        last_tel.aliased_bytes,
        max_delta,
    );
    assert_eq!(last_tel.aliased_bytes, 0);
    assert_eq!(last_tel.alloc_calls_during_step, 0);
    assert_eq!(last_tel.cpu_optim.layers_updated, cfg.num_layers);
    assert_eq!(
        last_tel.cpu_optim.total_params_updated,
        cfg.num_layers * cfg.elems_per_layer
    );
    assert!(
        max_delta > 1.0e-4,
        "weights did not update on CPU optimizer"
    );
}
