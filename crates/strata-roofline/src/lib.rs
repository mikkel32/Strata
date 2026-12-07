pub mod analyze;
pub mod hardware;

pub use analyze::{
    Bottleneck, CommOverlapReport, GemmProblem, RooflineError, RooflineReport, ScheduleEval,
    analyze_distributed_overlap, analyze_function, analyze_function_with_profile,
    evaluate_tile_schedule,
};
pub use hardware::{GpuTarget, HardwareProfile, TargetArch};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use strata_ir::lower_program;
    use strata_syntax::parse;
    use strata_types::{DType, check_program};

    use crate::{Bottleneck, GpuTarget, analyze_function};

    #[test]
    fn hardware_profiles_compute_expected_ridge_points() {
        let a100 = GpuTarget::A100.profile();
        let h100 = GpuTarget::H100.profile();
        let b200 = GpuTarget::B200.profile();

        // BF16 Tensor Core ridge points:
        // A100: 312_000 / 2039 ~= 153.0 FLOP/byte
        // H100: 989_000 / 3350 ~= 295.2 FLOP/byte
        // B200: 2_250_000 / 8000 = 281.25 FLOP/byte
        assert!((a100.ridge_point(DType::Bf16) - 153.016).abs() < 0.2);
        assert!((h100.ridge_point(DType::Bf16) - 295.223).abs() < 0.2);
        assert!((b200.ridge_point(DType::Bf16) - 281.25).abs() < 0.1);

        // Apple M6 Metal 4 (12-core GPU Neural Accelerators, 170 GB/s unified memory, 2b/4b/FP8 TensorOps)
        assert_eq!(
            GpuTarget::parse_name("m6-32gb"),
            Some(GpuTarget::AppleM6Metal4)
        );
        let m6 = GpuTarget::AppleM6Metal4.profile();
        assert_eq!(m6.sm_count, 12);
        assert!((m6.hbm_bw_gb_s - 170.0).abs() < 1e-6);
        assert_eq!(GpuTarget::AppleM6Metal4.sm_arch(), "metal4");
        assert!((m6.ridge_point(DType::Fp8E4m3) - (67_200.0 / 170.0)).abs() < 0.1);
        assert!((m6.ridge_point(DType::Fp4) - (134_400.0 / 170.0)).abs() < 0.1);
    }

    #[test]
    fn packed_t158_cuts_hbm_traffic_and_raises_arithmetic_intensity() {
        let src = r#"
            fn dense_bf16<M, K, N>(
                x: Tensor<bf16, [M, K], HBM>,
                w: Tensor<bf16, [K, N], HBM>,
            ) -> Tensor<bf16, [M, N], HBM> {
                let xr = load_reg(load_sram(x));
                let wr = load_reg(load_sram(w));
                return store_hbm(store_sram(matmul(xr, wr)));
            }

            fn ternary_t158<M, K, N>(
                x: Tensor<bf16, [M, K], HBM>,
                w: Tensor<t1.58, [K, N], HBM>,
            ) -> Tensor<bf16, [M, N], HBM> {
                let xr = load_reg(load_sram(x));
                let wr = unpack<bf16>(load_reg(load_sram(w)));
                return store_hbm(store_sram(matmul(xr, wr)));
            }
        "#;
        let ast = parse(src).expect("parse");
        let typed = check_program(&ast).expect("typecheck");
        let module = lower_program(&typed).expect("lower");

        // Decode-like batch M=16, K=4096, N=4096 (strongly weight-bandwidth bound on A100)
        let dims = BTreeMap::from([
            ("M".to_owned(), 16),
            ("K".to_owned(), 4096),
            ("N".to_owned(), 4096),
        ]);
        let dense = analyze_function(&module, "dense_bf16", GpuTarget::A100, &dims).expect("dense");
        let ternary =
            analyze_function(&module, "ternary_t158", GpuTarget::A100, &dims).expect("ternary");

        assert_eq!(dense.total_flops, ternary.total_flops);
        assert!(
            ternary.hbm_bytes_total * 5 < dense.hbm_bytes_total,
            "t1.58 should cut HBM traffic >5x in decode: ternary={}B vs dense={}B",
            ternary.hbm_bytes_total,
            dense.hbm_bytes_total
        );
        assert!(ternary.arithmetic_intensity > dense.arithmetic_intensity * 5.0);
        assert_eq!(dense.bottleneck, Bottleneck::MemoryBound);
        assert!(!dense.warnings.is_empty());
    }
}
