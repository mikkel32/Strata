pub mod check;
pub mod dtype;
pub mod fp8;
pub mod shape;
pub mod subbyte;
pub mod tier;
pub mod ty;

pub use check::check_program;
pub use dtype::{BasePlane, Bf16, DType, PackT158Error, ResidualPlane};
pub use fp8::{DelayedScalingHistory, Fp8E4m3, Fp8E5m2, Fp8Format};
pub use shape::{DimExpr, DimParam, DimVarId, Shape};
pub use subbyte::{FP4_BLOCK_SIZE, PackedFp4, PackedT158, PackedU2, TernaryLayout, TernaryStorage};
pub use tier::MemoryTier;
pub use ty::{
    CollectiveOp, FnParam, FnSignature, JaggedType, ReduceKind, SliceStart, TensorType,
    TypedBinaryOp, TypedConstData, TypedExpr, TypedExprKind, TypedFunction, TypedPattern,
    TypedProgram, TypedStmt, TypedUnaryOp, ValueType,
};

#[cfg(test)]
mod tests {
    use strata_syntax::parse;

    use crate::check::check_program;
    use crate::dtype::{Bf16, DType};
    use crate::shape::{DimExpr, DimVarId};
    use crate::subbyte::{PackedFp4, PackedT158, PackedU2, TernaryLayout};

    #[test]
    fn bf16_round_to_nearest_even_and_special_values() {
        assert_eq!(Bf16::from_f32(0.0).to_bits(), 0x0000);
        assert_eq!(Bf16::from_f32(-0.0).to_bits(), 0x8000);
        assert_eq!(Bf16::from_f32(1.0).to_bits(), 0x3F80);
        assert_eq!(Bf16::from_f32(-2.5).to_f32(), -2.5);

        // Exact midpoint with even LSB (0x3F80_8000) rounds down to even (0x3F80).
        let mid_even = f32::from_bits(0x3F80_8000);
        assert_eq!(Bf16::from_f32(mid_even).to_bits(), 0x3F80);

        // Exact midpoint with odd LSB (0x3F81_8000) rounds up to even (0x3F82).
        let mid_odd = f32::from_bits(0x3F81_8000);
        assert_eq!(Bf16::from_f32(mid_odd).to_bits(), 0x3F82);

        // Overflow produces +/-Inf; NaN remains NaN.
        assert!(Bf16::from_f32(f32::INFINITY).to_f32().is_infinite());
        assert!(
            Bf16::from_f32(f32::NEG_INFINITY)
                .to_f32()
                .is_sign_negative()
        );
        assert!(Bf16::from_f32(f32::NAN).to_f32().is_nan());
    }

    #[test]
    fn t158_pack_unpack_roundtrip_and_byte_budget() {
        let trits: Vec<i8> = vec![-1, 0, 1, 1, -1, 0, 1, -1, 0, 0, 1, -1];
        let packed = PackedT158::pack(&trits).expect("valid trits must pack");
        // 12 trits -> ceil(12 / 5) = 3 bytes
        assert_eq!(packed.byte_len(), 3);
        assert_eq!(DType::T1_58.storage_bytes(12), 3);
        assert_eq!(packed.unpack().expect("valid buffer must unpack"), trits);

        assert!(PackedT158::pack(&[2]).is_err());
        assert!(PackedT158::from_floats_exact(&[0.5]).is_err());
    }

    #[test]
    fn t158_three_layouts_roundtrip_and_bitcos_sub_158_compression() {
        // 60% zero sparsity (> 37.5% threshold): 1600 trits -> 640 nonzeros.
        let mut trits = Vec::with_capacity(1600);
        for i in 0..1600 {
            let v = match i % 5 {
                0 => 1_i8,
                1 => -1_i8,
                _ => 0_i8,
            };
            trits.push(v);
        }
        let r3 = PackedT158::pack_with_layout(&trits, TernaryLayout::Radix3x5)
            .expect("radix3x5 must pack");
        let fast = PackedT158::pack_with_layout(&trits, TernaryLayout::TwoBitFast)
            .expect("twobit_fast must pack");
        let sparse = PackedT158::pack_with_layout(&trits, TernaryLayout::BitcosSparse)
            .expect("bitcos_sparse must pack");

        assert_eq!(r3.unpack().expect("r3 unpack"), trits);
        assert_eq!(fast.unpack().expect("fast unpack"), trits);
        assert_eq!(sparse.unpack().expect("sparse unpack"), trits);
        assert_eq!(
            r3.convert_layout(TernaryLayout::BitcosSparse)
                .expect("convert")
                .unpack()
                .expect("converted unpack"),
            trits
        );

        // Measured bit budgets:
        // Radix3x5 = 1.60 bits/weight, TwoBitFast = 2.00 bits/weight, BitcosSparse = 1.40 bits/weight (< 1.58!)
        assert!((r3.effective_bits_per_weight() - 1.6).abs() < 1e-6);
        assert!((fast.effective_bits_per_weight() - 2.0).abs() < 1e-6);
        assert!(
            sparse.effective_bits_per_weight() < 1.58,
            "BitcosSparse at 60% zero sparsity must beat 1.58 bits/weight, got {}",
            sparse.effective_bits_per_weight()
        );
        assert!(sparse.byte_len() < r3.byte_len());
        assert!(r3.byte_len() < fast.byte_len());
    }

    #[test]
    fn u2_and_fp4_pack_unpack_roundtrip_and_byte_budget() {
        let u2_vals = [0_u8, 1, 2, 3, 3, 2, 1, 0, 2];
        let pu2 = PackedU2::pack(&u2_vals).expect("u2 pack");
        assert_eq!(pu2.byte_len(), 3);
        assert_eq!(DType::U2.storage_bytes(9), 3);
        assert_eq!(pu2.unpack(), u2_vals);

        let fp4_vals: Vec<f32> = vec![
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0,
        ];
        let pfp4 = PackedFp4::quantize_f32(&fp4_vals).expect("fp4 pack");
        // 16 elems -> 8 nibble bytes + 1 FP32 block scale (4 bytes) = 12 bytes
        assert_eq!(pfp4.nibble_bytes(), 8);
        assert_eq!(pfp4.byte_len(), 12);
        assert_eq!(DType::Fp4.storage_bytes(16), 12);
        let decoded = pfp4.unpack_f32();
        for (a, b) in fp4_vals.iter().zip(&decoded) {
            assert!((a - b).abs() < 1e-6, "exact E2M1 grid value {a} != {b}");
        }
    }

    #[test]
    fn symbolic_dim_algebra_canonical_equivalence() {
        let m = DimExpr::var(DimVarId(0));
        let n = DimExpr::var(DimVarId(1));

        // Commutativity and associativity
        assert_eq!(
            DimExpr::sum(m.clone(), n.clone()),
            DimExpr::sum(n.clone(), m.clone())
        );
        assert_eq!(
            DimExpr::product(DimExpr::constant(2), m.clone()),
            DimExpr::product(m.clone(), DimExpr::constant(2))
        );

        // Exact factor cancellation: (2 * M) / 2 == M
        let two_m = DimExpr::product(DimExpr::constant(2), m.clone());
        assert_eq!(
            DimExpr::checked_div(two_m, DimExpr::constant(2)),
            Some(m.clone())
        );

        // Additive cancellation: (M + N) - N == M
        let sum = DimExpr::sum(m.clone(), n.clone());
        assert_eq!(DimExpr::checked_sub(sum, n), Some(m));
    }

    #[test]
    fn rejects_shape_mismatch_in_matmul() {
        let src = r#"
            fn bad(a: Tensor<f32, [2, 3], REG>, b: Tensor<f32, [4, 2], REG>) -> Tensor<f32, [2, 2], REG> {
                return matmul(a, b);
            }
        "#;
        let ast = parse(src).expect("must parse");
        let errs = check_program(&ast).expect_err("inner dim 3 != 4 must fail");
        assert_eq!(errs[0].code, "E0201");
        assert!(errs[0].message.contains("shape mismatch"));
    }

    #[test]
    fn rejects_illegal_hbm_to_reg_tier_skip() {
        let src = r#"
            fn bad(a: Tensor<f32, [2, 2], HBM>) -> Tensor<f32, [2, 2], REG> {
                return load_reg(a);
            }
        "#;
        let ast = parse(src).expect("must parse");
        let errs = check_program(&ast).expect_err("HBM -> REG skip must fail");
        assert_eq!(errs[0].code, "E0202");
        assert!(errs[0].help.as_deref().unwrap_or("").contains("load_sram"));
    }

    #[test]
    fn rejects_direct_t158_matmul() {
        let src = r#"
            fn bad(w: Tensor<t1.58, [2, 2], REG>, x: Tensor<t1.58, [2, 2], REG>) -> Tensor<t1.58, [2, 2], REG> {
                return matmul(w, x);
            }
        "#;
        let ast = parse(src).expect("must parse");
        let errs = check_program(&ast).expect_err("direct t1.58 matmul must fail");
        assert_eq!(errs[0].code, "E0204");
        assert!(errs[0].help.as_deref().unwrap_or("").contains("unpack"));
    }
}
