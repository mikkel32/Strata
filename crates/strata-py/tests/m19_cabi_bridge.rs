#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 19 Rust C-ABI Integration Test — invokes `strata-py`'s exported `extern "C"`
//! zero-copy CUDA entrypoints directly on live GPU `CUdeviceptr` + non-blocking `CudaStream`.

use std::ffi::CString;

use strata_py::{
    strata_py_alloc, strata_py_compile_str, strata_py_device_info, strata_py_dtoh_bytes,
    strata_py_f32_to_half, strata_py_flash_attn_bwd, strata_py_flash_attn_fwd, strata_py_free,
    strata_py_free_module, strata_py_htod_bytes, strata_py_init, strata_py_jagged_t158_moe_fwd,
    strata_py_pack_t158_twobit, strata_py_run_compiled_f32, strata_py_sync,
    strata_py_t158_linear_bwd, strata_py_t158_linear_fwd,
};
use strata_runtime::{CudaSession, detect_cuda_devices};

#[test]
fn live_gpu_m19_cabi_zero_copy_stream_bridge() {
    let Ok(devs) = detect_cuda_devices() else {
        return;
    };
    if devs.is_empty() {
        return;
    }
    // Create an external caller CUDA context + non-blocking stream (simulating PyTorch!).
    let ext_session = CudaSession::new(0).expect("caller CUDA session");
    let ext_stream = ext_session
        .create_stream()
        .expect("caller non-blocking stream");
    let stream_u64 = ext_stream.raw() as usize as u64;

    // `strata_py_init` attaches cleanly to the caller's active CUDA context!
    assert_eq!(strata_py_init(0), 0);
    let mut info = [0_i8; 256];
    assert_eq!(
        unsafe { strata_py_device_info(info.as_mut_ptr(), info.len()) },
        0
    );

    // 1. Zero-copy t1.58 pack + Tensor Core linear fwd + STE bwd on caller's `CUstream`!
    let (m, k, n) = (32_usize, 64_usize, 64_usize);
    let x_host: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.08).collect();
    let w_host: Vec<f32> = (0..k * n)
        .map(|i| match i % 3 {
            0 => 0.9,
            1 => 0.0,
            _ => -0.9,
        })
        .collect();
    let dout_host: Vec<f32> = (0..m * n).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();

    let (mut px, mut pxh, mut pw, mut pwu8, mut pwste, mut po, mut pdo, mut pdx, mut pdw) =
        (0_u64, 0, 0, 0, 0, 0, 0, 0, 0);
    unsafe {
        assert_eq!(strata_py_alloc(m * k * 4, &mut px), 0);
        assert_eq!(strata_py_alloc(m * k * 2, &mut pxh), 0);
        assert_eq!(strata_py_alloc(k * n * 4, &mut pw), 0);
        assert_eq!(strata_py_alloc((k * n).div_ceil(4), &mut pwu8), 0);
        assert_eq!(strata_py_alloc(k * n * 4, &mut pwste), 0);
        assert_eq!(strata_py_alloc(m * n * 4, &mut po), 0);
        assert_eq!(strata_py_alloc(m * n * 4, &mut pdo), 0);
        assert_eq!(strata_py_alloc(m * k * 4, &mut pdx), 0);
        assert_eq!(strata_py_alloc(k * n * 4, &mut pdw), 0);

        assert_eq!(
            strata_py_htod_bytes(px, x_host.as_ptr().cast(), m * k * 4),
            0
        );
        assert_eq!(
            strata_py_htod_bytes(pw, w_host.as_ptr().cast(), k * n * 4),
            0
        );
        assert_eq!(
            strata_py_htod_bytes(pdo, dout_host.as_ptr().cast(), m * n * 4),
            0
        );

        assert_eq!(
            strata_py_f32_to_half(px, pxh, (m * k) as u32, stream_u64),
            0
        );
        assert_eq!(
            strata_py_pack_t158_twobit(pw, pwu8, pwste, (k * n) as u32, stream_u64),
            0
        );
        assert_eq!(
            strata_py_t158_linear_fwd(pxh, pwu8, po, m as u32, k as u32, n as u32, stream_u64),
            0
        );
        assert_eq!(
            strata_py_t158_linear_bwd(
                pdo, px, pwste, pdx, pdw, m as u32, k as u32, n as u32, stream_u64
            ),
            0
        );
    }
    ext_stream.synchronize().expect("sync caller stream");

    let mut got_o = vec![0.0_f32; m * n];
    let mut got_dx = vec![0.0_f32; m * k];
    let mut got_dw = vec![0.0_f32; k * n];
    unsafe {
        assert_eq!(
            strata_py_dtoh_bytes(got_o.as_mut_ptr().cast(), po, m * n * 4),
            0
        );
        assert_eq!(
            strata_py_dtoh_bytes(got_dx.as_mut_ptr().cast(), pdx, m * k * 4),
            0
        );
        assert_eq!(
            strata_py_dtoh_bytes(got_dw.as_mut_ptr().cast(), pdw, k * n * 4),
            0
        );
    }

    let w_q: Vec<f32> = w_host
        .iter()
        .map(|&v| {
            if v >= 0.5 {
                1.0
            } else if v <= -0.5 {
                -1.0
            } else {
                0.0
            }
        })
        .collect();
    let mut max_fwd_err = 0.0_f32;
    let mut max_dx_err = 0.0_f32;
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0_f32;
            for kk in 0..k {
                acc += x_host[r * k + kk] * w_q[kk * n + c];
            }
            max_fwd_err = max_fwd_err.max((got_o[r * n + c] - acc).abs());
        }
        for kk in 0..k {
            let mut acc = 0.0_f32;
            for c in 0..n {
                acc += dout_host[r * n + c] * w_q[kk * n + c];
            }
            max_dx_err = max_dx_err.max((got_dx[r * k + kk] - acc).abs());
        }
    }
    assert!(max_fwd_err <= 1e-2, "C-ABI t158 fwd err: {max_fwd_err}");
    assert!(max_dx_err <= 1e-4, "C-ABI t158 dX err: {max_dx_err}");

    // 2. Crown Jewel Jagged t1.58 MoE forward via C-ABI on caller stream
    let offsets = [0_u32, 32_u32];
    let mut p_off = 0_u64;
    unsafe {
        assert_eq!(strata_py_alloc(8, &mut p_off), 0);
        assert_eq!(strata_py_htod_bytes(p_off, offsets.as_ptr().cast(), 8), 0);
        assert_eq!(
            strata_py_jagged_t158_moe_fwd(
                pxh, p_off, pwu8, po, m as u32, k as u32, n as u32, m as u32, 1, stream_u64
            ),
            0
        );
    }
    ext_stream.synchronize().expect("sync jagged");
    let mut got_moe = vec![0.0_f32; m * n];
    unsafe {
        assert_eq!(
            strata_py_dtoh_bytes(got_moe.as_mut_ptr().cast(), po, m * n * 4),
            0
        );
    }
    let moe_diff = got_moe
        .iter()
        .zip(&got_o)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(moe_diff <= 1e-4, "C-ABI Jagged MoE mismatch: {moe_diff}");

    // 3. FlashAttention-2 fwd + bwd via C-ABI on caller stream
    let (b, h, t, d) = (1_u32, 1_u32, 16_u32, 16_u32);
    let qkv_n = (b * h * t * d) as usize;
    let q_host: Vec<f32> = (0..qkv_n).map(|i| ((i % 11) as f32 - 5.0) * 0.08).collect();
    let (mut pq, mut pk, mut pv, mut pao, mut plse, mut padq, mut padk, mut padv) =
        (0_u64, 0, 0, 0, 0, 0, 0, 0);
    unsafe {
        for p in [
            &mut pq, &mut pk, &mut pv, &mut pao, &mut padq, &mut padk, &mut padv,
        ] {
            assert_eq!(strata_py_alloc(qkv_n * 4, p), 0);
        }
        assert_eq!(strata_py_alloc((b * h * t) as usize * 4, &mut plse), 0);
        assert_eq!(
            strata_py_htod_bytes(pq, q_host.as_ptr().cast(), qkv_n * 4),
            0
        );
        assert_eq!(
            strata_py_htod_bytes(pk, q_host.as_ptr().cast(), qkv_n * 4),
            0
        );
        assert_eq!(
            strata_py_htod_bytes(pv, q_host.as_ptr().cast(), qkv_n * 4),
            0
        );
        let scale = 1.0 / (d as f32).sqrt();
        assert_eq!(
            strata_py_flash_attn_fwd(pq, pk, pv, pao, plse, b, t, h, d, scale, stream_u64),
            0
        );
        assert_eq!(
            strata_py_flash_attn_bwd(
                pq, pk, pv, pao, pv, plse, padq, padk, padv, b, t, h, d, scale, stream_u64
            ),
            0
        );
    }

    // 4. Compile & zero-copy run arbitrary `.str` function via C-ABI
    let str_src = r#"
fn add_silu(a_hbm: Tensor<f32, [4, 4], HBM>, b_hbm: Tensor<f32, [4, 4], HBM>) -> Tensor<f32, [4, 4], HBM> {
    let a = load_reg(load_sram(a_hbm));
    let b = load_reg(load_sram(b_hbm));
    return store_hbm(store_sram(silu(add(a, b))));
}
"#;
    let mut handle = 0_u64;
    let fn_c = CString::new("add_silu").expect("cstr");
    let a_vals: Vec<f32> = (0..16).map(|i| i as f32 * 0.1 - 0.5).collect();
    let b_vals: Vec<f32> = (0..16).map(|i| 0.25 - i as f32 * 0.05).collect();
    let (mut pa, mut pb, mut pc) = (0_u64, 0, 0);
    unsafe {
        assert_eq!(
            strata_py_compile_str(str_src.as_ptr().cast(), str_src.len(), &mut handle),
            0
        );
        assert_eq!(strata_py_alloc(64, &mut pa), 0);
        assert_eq!(strata_py_alloc(64, &mut pb), 0);
        assert_eq!(strata_py_alloc(64, &mut pc), 0);
        assert_eq!(strata_py_htod_bytes(pa, a_vals.as_ptr().cast(), 64), 0);
        assert_eq!(strata_py_htod_bytes(pb, b_vals.as_ptr().cast(), 64), 0);
        let in_ptrs = [pa, pb];
        let in_ranks = [2_usize, 2_usize];
        let in_shapes = [4_usize, 4, 4, 4];
        assert_eq!(
            strata_py_run_compiled_f32(
                handle,
                fn_c.as_ptr(),
                2,
                in_ptrs.as_ptr(),
                in_ranks.as_ptr(),
                in_shapes.as_ptr(),
                pc,
                16,
                stream_u64
            ),
            0
        );
    }
    assert_eq!(strata_py_sync(), 0);
    let mut got_c = vec![0.0_f32; 16];
    unsafe {
        assert_eq!(strata_py_dtoh_bytes(got_c.as_mut_ptr().cast(), pc, 64), 0);
        assert_eq!(strata_py_free_module(handle), 0);
        for p in [
            px, pxh, pw, pwu8, pwste, po, pdo, pdx, pdw, p_off, pq, pk, pv, pao, plse, padq, padk,
            padv, pa, pb, pc,
        ] {
            assert_eq!(strata_py_free(p), 0);
        }
    }
    for i in 0..16 {
        let z = a_vals[i] + b_vals[i];
        let expected = z / (1.0 + (-z).exp());
        assert!(
            (got_c[i] - expected).abs() <= 1e-5,
            "compiled .str mismatch at {i}: got={}, expected={expected}",
            got_c[i]
        );
    }
    eprintln!(
        "M19 RUST C-ABI ZERO-COPY BRIDGE PASSED: t158_fwd_err={max_fwd_err:.2e}, t158_dx_err={max_dx_err:.2e}, moe_diff={moe_diff:.2e}"
    );
}
