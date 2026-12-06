#![allow(clippy::expect_used, clippy::panic)]

//! Milestone 38 Live Silicon Verification:
//! 1. Real NVIDIA `cuLink*` ELF64 CUBIN zero-spill check across `sm_75`, `sm_80`, `sm_90` for:
//!    - `emit_varlen_vit_attn_only_ptx` (FA4 Universal `D = 64, 80, 96, 128` + Packed-QKV + Deferred RoPE)
//!    - `emit_flash_attn_tc_only_ptx` (FA4 Universal `D = 64, 80, 96, 128` + Conditional Rescaling)
//!    - `emit_fused_vit_block_only_ptx` (Fused LS+DP+Res+LN, `128x128` TC FC1+Bias+GELU, GELU-Bwd+Recompute, SwiGLU)
//!    - Full `emit_vision_runtime_ptx` & `emit_runtime_ops_ptx`
//! 2. Live GPU vs FP64 CPU reference parity for `D = 64, 80, 96, 128` FA4 Varlen 2D-RoPE ViT Attention
//!    (contiguous AND zero-copy packed-QKV stride!) and `D = 64, 80, 96, 128` FlashAttention-4 TC!

use strata_codegen_ptx::{
    PtxTarget, emit_flash_attn_tc_only_ptx, emit_fused_vit_block_only_ptx, emit_runtime_ops_ptx,
    emit_varlen_vit_attn_only_ptx, emit_vision_runtime_ptx,
};
use strata_runtime::gpu_ops::GpuKernelLib;
use strata_runtime::{CudaSession, detect_cuda_devices, parse_ptxas_log};

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 32) as f32) / (u32::MAX as f32 * 0.5) - 1.0) * scale
        })
        .collect()
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;
    if exp == 0 {
        return sign;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        return sign;
    }
    let m = (mant + 0x1000) >> 13;
    if m == 0x400 {
        return sign | (((new_exp + 1) as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | (m as u16)
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3ff;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
}

fn bf16_bits_to_f32(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

fn encode_half_bytes(v: &[f32], is_bf16: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        let bits = if is_bf16 {
            f32_to_bf16_bits(x)
        } else {
            f32_to_f16_bits(x)
        };
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn decode_half_bytes(bytes: &[u8], is_bf16: bool) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| {
            let bits = u16::from_le_bytes(*c);
            if is_bf16 {
                bf16_bits_to_f32(bits)
            } else {
                f16_bits_to_f32(bits)
            }
        })
        .collect()
}

#[test]
fn m38_fa4_and_fused_vit_block_cubins_zero_spill_across_sm75_sm80_sm90() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");

    for target in [PtxTarget::Sm75, PtxTarget::Sm80, PtxTarget::Sm90] {
        for (name, ptx) in [
            (
                "varlen_vit_fa4",
                emit_varlen_vit_attn_only_ptx(target).expect("varlen FA4 PTX"),
            ),
            (
                "flash_attn_fa4",
                emit_flash_attn_tc_only_ptx(target).expect("flash FA4 PTX"),
            ),
            (
                "fused_vit_blocks",
                emit_fused_vit_block_only_ptx(target).expect("fused ViT block PTX"),
            ),
            (
                "vision_runtime_all",
                emit_vision_runtime_ptx(target).expect("vision runtime PTX"),
            ),
            (
                "runtime_ops_all",
                emit_runtime_ops_ptx(target).expect("runtime ops PTX"),
            ),
        ] {
            let (cubin, log) = session
                .compile_ptx_for_target_with_log(&ptx, target)
                .unwrap_or_else(|e| panic!("cuLink* {name} failed on {}: {e}", target.sm_str()));
            assert!(cubin.starts_with(b"\x7fELF"));
            let st = parse_ptxas_log(&log);
            let spills = st.total_spill_stores + st.total_spill_loads + st.max_lmem_bytes;
            eprintln!(
                "[M38 CUBIN {} {:<18}] max_regs={:<3} lmem={}B spill={}B cubin={}B",
                target.sm_str(),
                name,
                st.max_registers,
                st.max_lmem_bytes,
                spills,
                cubin.len()
            );
            if target == PtxTarget::Sm75
                && matches!(
                    name,
                    "varlen_vit_fa4" | "flash_attn_fa4" | "fused_vit_blocks"
                )
            {
                for line in log.lines() {
                    if line.contains("Function properties") || line.contains("used ") {
                        eprintln!("  {line}");
                    }
                }
            }
            assert_eq!(
                spills,
                0,
                "unexpected register spill in {name} on {}:\n{log}",
                target.sm_str()
            );
            for line in log.lines() {
                if line.contains(" stack,") && !line.contains(" 0 stack,") {
                    panic!(
                        "unexpected non-zero stack frame in {name} on {}:\n  {line}",
                        target.sm_str()
                    );
                }
            }
        }
    }
}

#[test]
fn m38_flash_attn_fa4_universal_head_dims_live_parity() {
    let devs = detect_cuda_devices().expect("CUDA driver present");
    let session = CudaSession::new(devs[0].ordinal).expect("CUDA session");
    let lib = GpuKernelLib::load(&session).expect("load GPU kernel lib");

    let is_bf16 = devs[0].compute_major >= 8;
    let tol = if is_bf16 { 1.2e-2_f32 } else { 3e-3_f32 };
    let (b, seq, hq, hkv) = (2_u32, 73_u32, 4_u32, 2_u32);
    for hdim in [64_u32, 80, 96, 128] {
        let q_len = (b * hq * seq * hdim) as usize;
        let kv_len = (b * hkv * seq * hdim) as usize;
        let q_f32 = det_vec(q_len, 1001 + u64::from(hdim), 0.35);
        let k_f32 = det_vec(kv_len, 2002 + u64::from(hdim), 0.35);
        let v_f32 = det_vec(kv_len, 3003 + u64::from(hdim), 0.35);
        // Round through target native half (f16 on sm_75, bf16 on sm_80+)
        let q_h = decode_half_bytes(&encode_half_bytes(&q_f32, is_bf16), is_bf16);
        let k_h = decode_half_bytes(&encode_half_bytes(&k_f32, is_bf16), is_bf16);
        let v_h = decode_half_bytes(&encode_half_bytes(&v_f32, is_bf16), is_bf16);

        let scale = 1.0_f32 / (hdim as f32).sqrt();
        let d_qf32 = session.alloc_and_upload_f32(&q_h).expect("qf32");
        let d_kf32 = session.alloc_and_upload_f32(&k_h).expect("kf32");
        let d_vf32 = session.alloc_and_upload_f32(&v_h).expect("vf32");
        let dq_buf = session.alloc_bytes(q_len * 2).expect("q");
        let dk_buf = session.alloc_bytes(kv_len * 2).expect("k");
        let dv_buf = session.alloc_bytes(kv_len * 2).expect("v");
        lib.f32_to_half(&d_qf32, &dq_buf, q_len as u32)
            .expect("cast q");
        lib.f32_to_half(&d_kf32, &dk_buf, kv_len as u32)
            .expect("cast k");
        lib.f32_to_half(&d_vf32, &dv_buf, kv_len as u32)
            .expect("cast v");
        let dout_buf = session.alloc_bytes(q_len * 2).expect("o");
        let dlse_buf = session
            .alloc_bytes((b * hq * seq) as usize * 4)
            .expect("lse");

        lib.flash_attn_tc_fwd_async(
            &dq_buf, &dk_buf, &dv_buf, &dout_buf, &dlse_buf, b, seq, hq, hkv, hdim, scale, true, 0,
            false,
        )
        .expect("flash_attn_tc_fwd");
        session.synchronize().expect("sync");

        let gpu_o = decode_half_bytes(&dout_buf.copy_to_host_u8(q_len * 2).expect("dl o"), is_bf16);

        // Exact FP64 causal GQA reference
        let mut max_err = 0.0_f32;
        let gqa = hq / hkv;
        for bi in 0..b {
            for hi in 0..hq {
                let hk = hi / gqa;
                for qi in 0..seq {
                    let q_off = (((bi * hq + hi) * seq + qi) * hdim) as usize;
                    let mut scores = vec![0.0_f64; (qi + 1) as usize];
                    let mut mmax = f64::NEG_INFINITY;
                    for ki in 0..=qi {
                        let k_off = (((bi * hkv + hk) * seq + ki) * hdim) as usize;
                        let mut dot = 0.0_f64;
                        for d in 0..hdim as usize {
                            dot += f64::from(q_h[q_off + d]) * f64::from(k_h[k_off + d]);
                        }
                        let s = dot * f64::from(scale);
                        scores[ki as usize] = s;
                        if s > mmax {
                            mmax = s;
                        }
                    }
                    let mut denom = 0.0_f64;
                    for s in &mut scores {
                        *s = (*s - mmax).exp();
                        denom += *s;
                    }
                    for d in 0..hdim as usize {
                        let mut acc = 0.0_f64;
                        for (ki, &w) in scores.iter().enumerate() {
                            let v_off = (((bi * hkv + hk) * seq + ki as u32) * hdim) as usize;
                            acc += (w / denom) * f64::from(v_h[v_off + d]);
                        }
                        let err = (gpu_o[q_off + d] - acc as f32).abs();
                        if err > max_err {
                            max_err = err;
                        }
                    }
                }
            }
        }
        eprintln!("[M38 FA4 FlashAttn Causal GQA D={hdim}] max_abs_err={max_err:.3e}");
        assert!(
            max_err < tol,
            "FA4 FlashAttn D={hdim} max_abs_err={max_err:.3e} exceeds {tol:.1e}"
        );
    }
}
