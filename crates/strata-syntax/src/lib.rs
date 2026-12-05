pub mod ast;
pub mod diagnostic;
pub mod format;
pub mod lexer;
pub mod loader;
pub mod parser;
pub mod span;
pub mod token;

pub use diagnostic::{Diagnostic, DiagnosticLabel, Severity};
pub use format::{format_program, format_source};
pub use lexer::lex;
pub use loader::{parse_with_imports, resolve_use_file};
pub use parser::parse;
pub use span::{Span, Spanned};

#[cfg(test)]
mod tests {
    use crate::ast::{BinaryAstOp, DTypeSyntax, ExprKind, MemoryTierSyntax, Stmt};
    use crate::parser::parse;

    #[test]
    fn parses_generic_matmul_and_pratt_precedence() {
        let src = r#"
            fn f<M, K, N>(
                a: Tensor<f32, [M, K], REG>,
                b: Tensor<f32, [K, N], REG>,
                c: Tensor<f32, [M, N], REG>,
            ) -> Tensor<f32, [M, N], REG> {
                let y = a @ b + c;
                return y;
            }
        "#;
        let prog = parse(src).expect("valid program must parse");
        assert_eq!(prog.functions.len(), 1);
        let func = &prog.functions[0];
        assert_eq!(func.dim_params.len(), 3);
        assert_eq!(func.params[0].ty.dtype.node, DTypeSyntax::F32);
        assert_eq!(func.params[0].ty.tier.node, MemoryTierSyntax::Reg);

        // Verify `a @ b + c` parses as `(a @ b) + c` (higher precedence for `@`).
        let Stmt::Let { value, .. } = &func.body.stmts[0] else {
            panic!("expected let stmt");
        };
        let ExprKind::Binary { op, lhs, .. } = &value.kind else {
            panic!("expected binary expr");
        };
        assert_eq!(*op, BinaryAstOp::Add);
        assert!(matches!(
            lhs.kind,
            ExprKind::Binary {
                op: BinaryAstOp::MatMul,
                ..
            }
        ));
    }

    #[test]
    fn parses_t158_and_symbolic_dim_algebra() {
        let src = r#"
            fn w<M, N>(x: Tensor<t1.58, [M + N, 2 * N], HBM>) -> Tensor<t1.58, [M + N, 2 * N], HBM> {
                return x;
            }
        "#;
        let prog = parse(src).expect("t1.58 and dim algebra must parse");
        assert_eq!(
            prog.functions[0].params[0].ty.dtype.node,
            DTypeSyntax::T1_58
        );
        assert_eq!(prog.functions[0].params[0].ty.shape.dims.len(), 2);
    }

    #[test]
    fn rejects_future_phase_constructs_with_clear_diagnostics() {
        let src_fp8 = "fn f(x: Tensor<fp8, [4, 4], HBM>) -> Tensor<fp8, [4, 4], HBM> { return x; }";
        let errs = parse(src_fp8).expect_err("fp8 must be rejected explicitly");
        let rendered = errs[0].render("test.str", src_fp8, false);
        assert!(rendered.contains("E0100"));
        assert!(rendered.contains("Phase 1"));

        let src_grad =
            "@grad fn f(x: Tensor<f32, [2, 2], HBM>) -> Tensor<f32, [2, 2], HBM> { return x; }";
        let errs = parse(src_grad).expect_err("@grad decorator must be rejected explicitly");
        let rendered = errs[0].render("test.str", src_grad, false);
        assert!(rendered.contains("E0100"));

        let src_step = r#"
            use std::nn;
            @step(vram_cap: 1048576)
            fn train_step(x: Tensor<f32, [2, 2], HBM>) -> Tensor<f32, [2, 2], HBM> {
                return nn::rmsnorm(x, x);
            }
        "#;
        let prog = parse(src_step).expect("@step and use std::nn must parse cleanly");
        assert_eq!(prog.uses.len(), 1);
        assert_eq!(prog.functions[0].attrs.len(), 1);
        assert_eq!(prog.functions[0].attrs[0].vram_cap_bytes, Some(1_048_576));
    }

    #[test]
    fn rejects_unterminated_block_comment() {
        let src = "/* never closed";
        let errs = parse(src).expect_err("unterminated comment must fail");
        assert_eq!(errs[0].code, "E0002");
    }

    #[test]
    fn formatter_is_idempotent_and_preserves_ast_structure() {
        let messy = r#"
// Top file comment
use   std::nn ;
@step( vram_cap : 1048576 )
fn   kernel<M,K,N>(a:Tensor<f32,[M,K],HBM>,b:Tensor<t1.58,[K,N],HBM>,c:Tensor<f32,[M,N],HBM>)->Tensor<f32,[M,N],HBM>{
// load and compute
let a_r=load_reg(load_sram(a));
let w_r=unpack<f32>(load_reg(load_sram(b)));
let acc=for i in 0..2 step 1 init(x=a_r@w_r){
let nx=x+load_reg(load_sram(c));
yield nx;
};
return store_hbm(store_sram(acc));
}
"#;
        let first = crate::format_source(messy).expect("first format");
        let second = crate::format_source(&first).expect("second format");
        assert_eq!(first, second, "formatter must be strictly idempotent");
        assert!(first.contains("// Top file comment"));
        assert!(first.contains("// load and compute"));
        assert!(first.contains("@step(vram_cap: 1048576)"));
        assert!(first.contains("use std::nn;"));
        // Verify formatted output parses with identical function/stmt counts.
        let ast_orig = parse(messy).expect("parse original");
        let ast_fmt = parse(&first).expect("parse formatted");
        assert_eq!(ast_orig.uses.len(), ast_fmt.uses.len());
        assert_eq!(ast_orig.functions.len(), ast_fmt.functions.len());
        assert_eq!(
            ast_orig.functions[0].body.stmts.len(),
            ast_fmt.functions[0].body.stmts.len()
        );
    }
}
