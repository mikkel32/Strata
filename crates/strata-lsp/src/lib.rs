pub mod analysis;
pub mod json;
pub mod protocol;
pub mod server;

pub use json::{JsonValue, parse_json};
pub use protocol::{
    LineIndex, Position, Range, path_to_uri, read_message, uri_to_path, write_message,
};
pub use server::LspServer;

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::path::PathBuf;

    use crate::json::JsonValue;
    use crate::protocol::{path_to_uri, read_message, write_message};
    use crate::server::LspServer;

    fn frame(msg: &JsonValue, buf: &mut Vec<u8>) {
        let _ = write_message(buf, msg);
    }

    #[test]
    fn lsp_end_to_end_initialize_diagnostics_hover_definition_and_shutdown() {
        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("repo root");
        let root_uri = path_to_uri(&repo_root);
        let doc_uri = path_to_uri(&repo_root.join("examples/lsp_test.str"));

        let broken_src = r#"fn bad(x: Tensor<f32, [4, 4], HBM>) -> Tensor<f32, [4, 4], HBM> {
    let y = load_reg(x);
    return y;
}
"#;
        let valid_src = r#"use std::nn;

fn linear_block<M, K, N>(
    x_hbm: Tensor<bf16, [M, K], HBM>,
    w_hbm: Tensor<t1.58, [K, N], HBM>,
    g_hbm: Tensor<f32, [1, K], HBM>,
) -> Tensor<bf16, [M, N], HBM> {
    let x_s = load_sram(x_hbm);
    let x_r = load_reg(x_s);
    let w_r = unpack<bf16>(load_reg(load_sram(w_hbm)));
    let y_r = matmul(x_r, w_r);
    let x_f32_hbm = store_hbm(store_sram(cast<f32>(x_r)));
    let _norm = nn::rmsnorm(x_f32_hbm, g_hbm);
    return store_hbm(store_sram(y_r));
}
"#;

        let mut input = Vec::new();
        // 1. initialize
        frame(
            &JsonValue::obj(vec![
                ("jsonrpc", JsonValue::Str("2.0".to_owned())),
                ("id", JsonValue::Int(1)),
                ("method", JsonValue::Str("initialize".to_owned())),
                (
                    "params",
                    JsonValue::obj(vec![("rootUri", JsonValue::Str(root_uri))]),
                ),
            ]),
            &mut input,
        );
        // 2. didOpen with illegal HBM->REG tier jump
        frame(
            &JsonValue::obj(vec![
                ("jsonrpc", JsonValue::Str("2.0".to_owned())),
                ("method", JsonValue::Str("textDocument/didOpen".to_owned())),
                (
                    "params",
                    JsonValue::obj(vec![(
                        "textDocument",
                        JsonValue::obj(vec![
                            ("uri", JsonValue::Str(doc_uri.clone())),
                            ("languageId", JsonValue::Str("strata".to_owned())),
                            ("version", JsonValue::Int(1)),
                            ("text", JsonValue::Str(broken_src.to_owned())),
                        ]),
                    )]),
                ),
            ]),
            &mut input,
        );
        // 3. didChange to valid program using std::nn and t1.58
        frame(
            &JsonValue::obj(vec![
                ("jsonrpc", JsonValue::Str("2.0".to_owned())),
                (
                    "method",
                    JsonValue::Str("textDocument/didChange".to_owned()),
                ),
                (
                    "params",
                    JsonValue::obj(vec![
                        (
                            "textDocument",
                            JsonValue::obj(vec![
                                ("uri", JsonValue::Str(doc_uri.clone())),
                                ("version", JsonValue::Int(2)),
                            ]),
                        ),
                        (
                            "contentChanges",
                            JsonValue::Array(vec![JsonValue::obj(vec![(
                                "text",
                                JsonValue::Str(valid_src.to_owned()),
                            )])]),
                        ),
                    ]),
                ),
            ]),
            &mut input,
        );
        // 4. hover on function name `linear_block` (line 2, col 5) -> gets signature + A100 roofline
        frame(
            &JsonValue::obj(vec![
                ("jsonrpc", JsonValue::Str("2.0".to_owned())),
                ("id", JsonValue::Int(2)),
                ("method", JsonValue::Str("textDocument/hover".to_owned())),
                (
                    "params",
                    JsonValue::obj(vec![
                        (
                            "textDocument",
                            JsonValue::obj(vec![("uri", JsonValue::Str(doc_uri.clone()))]),
                        ),
                        (
                            "position",
                            JsonValue::obj(vec![
                                ("line", JsonValue::Int(2)),
                                ("character", JsonValue::Int(5)),
                            ]),
                        ),
                    ]),
                ),
            ]),
            &mut input,
        );
        // 5. hover on `x_s` usage in `load_reg(x_s)` (line 8, col 24) -> gets Tensor<bf16, [M, K], SRAM>
        frame(
            &JsonValue::obj(vec![
                ("jsonrpc", JsonValue::Str("2.0".to_owned())),
                ("id", JsonValue::Int(3)),
                ("method", JsonValue::Str("textDocument/hover".to_owned())),
                (
                    "params",
                    JsonValue::obj(vec![
                        (
                            "textDocument",
                            JsonValue::obj(vec![("uri", JsonValue::Str(doc_uri.clone()))]),
                        ),
                        (
                            "position",
                            JsonValue::obj(vec![
                                ("line", JsonValue::Int(8)),
                                ("character", JsonValue::Int(24)),
                            ]),
                        ),
                    ]),
                ),
            ]),
            &mut input,
        );
        // 6. definition on `x_s` -> jumps to line 7 (`let x_s = ...`)
        frame(
            &JsonValue::obj(vec![
                ("jsonrpc", JsonValue::Str("2.0".to_owned())),
                ("id", JsonValue::Int(4)),
                (
                    "method",
                    JsonValue::Str("textDocument/definition".to_owned()),
                ),
                (
                    "params",
                    JsonValue::obj(vec![
                        (
                            "textDocument",
                            JsonValue::obj(vec![("uri", JsonValue::Str(doc_uri.clone()))]),
                        ),
                        (
                            "position",
                            JsonValue::obj(vec![
                                ("line", JsonValue::Int(8)),
                                ("character", JsonValue::Int(24)),
                            ]),
                        ),
                    ]),
                ),
            ]),
            &mut input,
        );
        // 7. definition on `nn::rmsnorm` (line 12, col 20) -> jumps cross-file into `std/nn.str`!
        frame(
            &JsonValue::obj(vec![
                ("jsonrpc", JsonValue::Str("2.0".to_owned())),
                ("id", JsonValue::Int(5)),
                (
                    "method",
                    JsonValue::Str("textDocument/definition".to_owned()),
                ),
                (
                    "params",
                    JsonValue::obj(vec![
                        (
                            "textDocument",
                            JsonValue::obj(vec![("uri", JsonValue::Str(doc_uri))]),
                        ),
                        (
                            "position",
                            JsonValue::obj(vec![
                                ("line", JsonValue::Int(12)),
                                ("character", JsonValue::Int(20)),
                            ]),
                        ),
                    ]),
                ),
            ]),
            &mut input,
        );
        // 8. shutdown + exit
        frame(
            &JsonValue::obj(vec![
                ("jsonrpc", JsonValue::Str("2.0".to_owned())),
                ("id", JsonValue::Int(6)),
                ("method", JsonValue::Str("shutdown".to_owned())),
            ]),
            &mut input,
        );
        frame(
            &JsonValue::obj(vec![
                ("jsonrpc", JsonValue::Str("2.0".to_owned())),
                ("method", JsonValue::Str("exit".to_owned())),
            ]),
            &mut input,
        );

        let mut server = LspServer::new();
        let mut reader = Cursor::new(input);
        let mut output = Vec::new();
        server
            .run_transport(&mut reader, &mut output)
            .expect("run_transport");
        assert!(server.should_exit());

        let mut out_reader = Cursor::new(output);
        let mut msgs = Vec::new();
        while let Some(m) = read_message(&mut out_reader).expect("read response") {
            msgs.push(m);
        }
        assert_eq!(msgs.len(), 8);

        // 1: initialize capabilities
        assert_eq!(
            msgs[0]
                .get("result")
                .and_then(|r| r.get("capabilities"))
                .and_then(|c| c.get("hoverProvider")),
            Some(&JsonValue::Bool(true))
        );

        // 2: broken doc emits diagnostic E0202 (illegal HBM->REG)
        let diags_broken = msgs[1]
            .get("params")
            .and_then(|p| p.get("diagnostics"))
            .and_then(JsonValue::as_array)
            .expect("broken diagnostics");
        assert!(!diags_broken.is_empty());
        assert_eq!(
            diags_broken[0].get("code").and_then(JsonValue::as_str),
            Some("E0202")
        );

        // 3: valid doc emits zero errors (only optional roofline warnings if any)
        let diags_valid = msgs[2]
            .get("params")
            .and_then(|p| p.get("diagnostics"))
            .and_then(JsonValue::as_array)
            .expect("valid diagnostics");
        assert!(
            diags_valid
                .iter()
                .all(|d| d.get("severity").and_then(JsonValue::as_i64) != Some(1)),
            "valid document must have zero error diagnostics"
        );

        // 4: hover on `linear_block` includes signature + A100 static roofline
        let hover_fn = msgs[3]
            .get("result")
            .and_then(|r| r.get("contents"))
            .and_then(|c| c.get("value"))
            .and_then(JsonValue::as_str)
            .expect("fn hover markdown");
        assert!(hover_fn.contains("fn linear_block"));
        assert!(hover_fn.contains("Static Roofline (A100-80GB-SXM)"));
        assert!(hover_fn.contains("Arithmetic Intensity:"));

        // 5: hover on `x_s` includes Tensor<bf16, [M, K], SRAM> + bitwidth + memory tier
        let hover_var = msgs[4]
            .get("result")
            .and_then(|r| r.get("contents"))
            .and_then(|c| c.get("value"))
            .and_then(JsonValue::as_str)
            .expect("var hover markdown");
        assert!(hover_var.contains("Tensor<bf16, [M, K], SRAM>"));
        assert!(hover_var.contains("SRAM"));
        assert!(hover_var.contains("16-bit bfloat16"));

        // 6: go-to-definition on `x_s` points to line 7
        let def_var = msgs[5].get("result").expect("var def");
        assert_eq!(
            def_var
                .get("range")
                .and_then(|r| r.get("start"))
                .and_then(|s| s.get("line"))
                .and_then(JsonValue::as_i64),
            Some(7)
        );

        // 7: go-to-definition on `nn::rmsnorm` jumps cross-file into `std/nn.str`!
        let def_std = msgs[6].get("result").expect("std def");
        let target_uri = def_std
            .get("uri")
            .and_then(JsonValue::as_str)
            .expect("std uri");
        assert!(
            target_uri.ends_with("std/nn.str"),
            "expected cross-file jump to std/nn.str, got {target_uri}"
        );

        // 8: shutdown response
        assert_eq!(msgs[7].get("id"), Some(&JsonValue::Int(6)));
    }
}
