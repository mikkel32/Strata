#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Milestone 73 — `Strata-BitTune` Fused DoRA 6-Arch (`sm_75`..`sm_100a`) 0-Spill ELF64 CUBIN
//! Verification (`emit_bittune_only_ptx`).

use strata_codegen_ptx::{PtxTarget, emit_bittune_only_ptx};
use strata_runtime::{CudaSession, detect_cuda_devices};

#[test]
fn m73_bittune_dora_ptx_zero_spill_all_6_arches() {
    let devs = detect_cuda_devices().unwrap();
    assert!(!devs.is_empty(), "CUDA GPU required for M73");
    let session = CudaSession::new(0).unwrap();

    let arches = [
        PtxTarget::Sm75,
        PtxTarget::Sm80,
        PtxTarget::Sm89,
        PtxTarget::Sm90,
        PtxTarget::Sm90a,
        PtxTarget::Sm100a,
    ];
    for arch in arches {
        let ptx = emit_bittune_only_ptx(arch).unwrap();
        for k in [
            "strata_bittune_dora_row_norm_f32",
            "strata_bittune_dora_epilogue_fwd_f32",
            "strata_bittune_dora_epilogue_fwd_f16",
            "strata_bittune_dora_epilogue_bwd_f32",
        ] {
            assert!(ptx.contains(k), "missing BitTune kernel {k} on {arch:?}");
        }
        let (cubin, log) = session.compile_ptx_for_target_with_log(&ptx, arch).unwrap();
        assert!(
            cubin.len() > 256 && &cubin[0..4] == b"\x7fELF",
            "invalid ELF64 CUBIN on {arch:?}"
        );
        for line in log.lines() {
            let lower = line.to_ascii_lowercase();
            assert!(
                !lower.contains("spill stores")
                    || lower.contains("0 bytes spill stores, 0 bytes spill loads"),
                "register spill detected on {arch:?}: {line}"
            );
            assert!(
                !lower.contains("stack frame") || lower.contains("0 bytes stack frame"),
                "stack frame detected on {arch:?}: {line}"
            );
        }
        eprintln!(
            "[M73] {arch:?}: 4 BitTune DoRA kernels verified 0-spill ELF64 CUBIN ({} B)",
            cubin.len()
        );
    }
}
