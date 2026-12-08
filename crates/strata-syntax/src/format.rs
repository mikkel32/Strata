use crate::ast::{
    BinaryAstOp, Block, DTypeSyntax, DimAst, DimAstKind, DimBinOp, Expr, ExprKind, FnAttr,
    FnAttrKind, FunctionDecl, GenericArg, JaggedTypeExpr, LetPattern, MemoryTierSyntax, ParamDecl,
    Program, ShapeExpr, Stmt, TensorTypeExpr, TypeExpr, UnaryAstOp, UseDecl,
};
use crate::diagnostic::Diagnostic;
use crate::parser::parse;

/// Format a Strata source file canonically and idempotently while preserving comments.
///
/// Guarantees `format_source(&format_source(src)?)? == format_source(src)?`.
pub fn format_source(source: &str) -> Result<String, Vec<Diagnostic>> {
    let program = parse(source)?;
    let comments = collect_comments(source);
    let mut formatter = Formatter::new(comments);
    formatter.format_program(&program);
    Ok(formatter.finish())
}

/// Format an already-parsed AST without source comment preservation.
#[must_use]
pub fn format_program(program: &Program) -> String {
    let mut formatter = Formatter::new(Vec::new());
    formatter.format_program(program);
    formatter.finish()
}

#[derive(Debug, Clone)]
struct CommentItem {
    start: usize,
    text: String,
}

fn collect_comments(source: &str) -> Vec<CommentItem> {
    let bytes = source.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            i += 1;
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if i < bytes.len() {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            let start = i;
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            let raw = source[start..i].trim_end();
            out.push(CommentItem {
                start,
                text: raw.to_owned(),
            });
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            if i + 1 < bytes.len() {
                i += 2;
            }
            let raw = source[start..i].trim();
            out.push(CommentItem {
                start,
                text: raw.to_owned(),
            });
        } else {
            i += 1;
        }
    }
    out
}

struct Formatter {
    out: String,
    comments: Vec<CommentItem>,
    next_comment: usize,
}

impl Formatter {
    const fn new(comments: Vec<CommentItem>) -> Self {
        Self {
            out: String::new(),
            comments,
            next_comment: 0,
        }
    }

    fn finish(mut self) -> String {
        while !self.out.ends_with('\n') && !self.out.is_empty() {
            self.out.push('\n');
        }
        while self.out.ends_with("\n\n") {
            self.out.pop();
        }
        self.out
    }

    fn push_indent(&mut self, level: usize) {
        for _ in 0..level {
            self.out.push_str("    ");
        }
    }

    fn emit_comments_before(&mut self, byte_pos: usize, indent: usize) -> bool {
        let mut emitted = false;
        while self.next_comment < self.comments.len()
            && self.comments[self.next_comment].start < byte_pos
        {
            let text = self.comments[self.next_comment].text.clone();
            self.next_comment += 1;
            self.push_indent(indent);
            self.out.push_str(&text);
            self.out.push('\n');
            emitted = true;
        }
        emitted
    }

    fn emit_remaining_comments(&mut self, indent: usize) {
        while self.next_comment < self.comments.len() {
            let text = self.comments[self.next_comment].text.clone();
            self.next_comment += 1;
            self.push_indent(indent);
            self.out.push_str(&text);
            self.out.push('\n');
        }
    }

    fn format_program(&mut self, program: &Program) {
        for u in &program.uses {
            self.emit_comments_before(u.span.start, 0);
            self.format_use(u);
            self.out.push('\n');
        }

        if !program.uses.is_empty() && !program.functions.is_empty() {
            self.out.push('\n');
        }

        for (idx, func) in program.functions.iter().enumerate() {
            if idx > 0 {
                self.out.push('\n');
            }
            let item_start = func.attrs.first().map_or(func.span.start, |a| a.span.start);
            self.emit_comments_before(item_start, 0);
            self.format_function(func);
        }

        self.emit_remaining_comments(0);
    }

    fn format_use(&mut self, u: &UseDecl) {
        self.out.push_str("use ");
        for (i, seg) in u.path.iter().enumerate() {
            if i > 0 {
                self.out.push_str("::");
            }
            self.out.push_str(&seg.node);
        }
        self.out.push(';');
    }

    fn format_attr(&mut self, attr: &FnAttr) {
        match attr.kind {
            FnAttrKind::Step => {
                self.out.push_str("@step");
                if let Some(cap) = attr.vram_cap_bytes {
                    self.out.push_str(&format!("(vram_cap: {cap})"));
                }
            }
            FnAttrKind::Megakernel => {
                self.out.push_str("@megakernel");
                if let Some(cap) = attr.vram_cap_bytes {
                    self.out.push_str(&format!("(vram_cap: {cap})"));
                }
            }
            FnAttrKind::VramBudget => {
                let cap = attr.vram_cap_bytes.unwrap_or(0);
                if cap >= 1024 * 1024 && cap.is_multiple_of(1024 * 1024) {
                    self.out
                        .push_str(&format!("@vram_budget({} MiB)", cap / (1024 * 1024)));
                } else if cap >= 1024 && cap.is_multiple_of(1024) {
                    self.out
                        .push_str(&format!("@vram_budget({} KiB)", cap / 1024));
                } else {
                    self.out.push_str(&format!("@vram_budget({cap} B)"));
                }
            }
            FnAttrKind::Target => {
                self.out.push_str("@target(");
                for (i, t) in attr.targets.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.out.push_str(&t.node);
                }
                self.out.push(')');
            }
        }
    }

    fn format_function(&mut self, func: &FunctionDecl) {
        for attr in &func.attrs {
            self.format_attr(attr);
            self.out.push('\n');
        }

        let mut header = String::from("fn ");
        header.push_str(&func.name.node);
        if !func.dim_params.is_empty() {
            header.push('<');
            for (i, dp) in func.dim_params.iter().enumerate() {
                if i > 0 {
                    header.push_str(", ");
                }
                header.push_str(&dp.node);
            }
            header.push('>');
        }

        let formatted_params: Vec<String> = func.params.iter().map(fmt_param).collect();
        let ret_str = fmt_type_expr(&func.ret_type);
        let single_line = format!("{header}({}) -> {ret_str} {{", formatted_params.join(", "));

        if formatted_params.len() <= 2 && single_line.len() <= 96 {
            self.out.push_str(&single_line);
            self.out.push('\n');
        } else {
            self.out.push_str(&header);
            self.out.push_str("(\n");
            for param in &formatted_params {
                self.push_indent(1);
                self.out.push_str(param);
                self.out.push_str(",\n");
            }
            self.out.push_str(") -> ");
            self.out.push_str(&ret_str);
            self.out.push_str(" {\n");
        }

        self.format_block_contents(&func.body, 1);
        self.out.push_str("}\n");
    }

    fn format_block_contents(&mut self, block: &Block, indent: usize) {
        for stmt in &block.stmts {
            let start = match stmt {
                Stmt::Let { span, .. }
                | Stmt::Return { span, .. }
                | Stmt::Yield { span, .. }
                | Stmt::StaticAssert { span, .. } => span.start,
            };
            self.emit_comments_before(start, indent);
            self.format_stmt(stmt, indent);
        }
        self.emit_comments_before(block.span.end, indent);
    }

    fn format_stmt(&mut self, stmt: &Stmt, indent: usize) {
        self.push_indent(indent);
        match stmt {
            Stmt::Let {
                pattern, ty, value, ..
            } => {
                self.out.push_str("let ");
                match pattern {
                    LetPattern::Single(name) => self.out.push_str(&name.node),
                    LetPattern::Tuple(names, _) => {
                        self.out.push('(');
                        for (i, n) in names.iter().enumerate() {
                            if i > 0 {
                                self.out.push_str(", ");
                            }
                            self.out.push_str(&n.node);
                        }
                        self.out.push(')');
                    }
                }
                if let Some(ty_expr) = ty {
                    self.out.push_str(": ");
                    self.out.push_str(&fmt_type_expr(ty_expr));
                }
                self.out.push_str(" = ");
                self.format_expr(value, indent, 0);
                self.out.push_str(";\n");
            }
            Stmt::Return { value, .. } => {
                self.out.push_str("return ");
                self.format_expr(value, indent, 0);
                self.out.push_str(";\n");
            }
            Stmt::Yield { value, .. } => {
                self.out.push_str("yield ");
                self.format_expr(value, indent, 0);
                self.out.push_str(";\n");
            }
            Stmt::StaticAssert {
                lhs,
                modulus,
                op,
                rhs,
                message,
                ..
            } => {
                self.out.push_str("static_assert(");
                self.out.push_str(&fmt_dim(lhs, 0));
                if let Some(m) = modulus {
                    self.out.push_str(" % ");
                    self.out.push_str(&fmt_dim(m, 0));
                }
                self.out.push(' ');
                self.out.push_str(op.as_str());
                self.out.push(' ');
                self.out.push_str(&fmt_dim(rhs, 0));
                self.out.push_str(", \"");
                for ch in message.node.chars() {
                    match ch {
                        '"' => self.out.push_str("\\\""),
                        '\\' => self.out.push_str("\\\\"),
                        _ => self.out.push(ch),
                    }
                }
                self.out.push_str("\");\n");
            }
        }
    }

    fn format_expr(&mut self, expr: &Expr, indent: usize, parent_prec: u8) {
        match &expr.kind {
            ExprKind::Ident(name) => self.out.push_str(name),
            ExprKind::Int(v) => self.out.push_str(&v.to_string()),
            ExprKind::Float(v) => self.out.push_str(&fmt_float(*v)),
            ExprKind::Tuple(elems) => {
                self.out.push('(');
                for (i, e) in elems.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.format_expr(e, indent, 0);
                }
                self.out.push(')');
            }
            ExprKind::Unary { op, operand } => {
                let my_prec = 5;
                let need_parens = my_prec < parent_prec;
                if need_parens {
                    self.out.push('(');
                }
                match op {
                    UnaryAstOp::Neg => self.out.push('-'),
                }
                self.format_expr(operand, indent, my_prec + 1);
                if need_parens {
                    self.out.push(')');
                }
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let (sym, prec) = match op {
                    BinaryAstOp::Add => ("+", 1),
                    BinaryAstOp::Sub => ("-", 1),
                    BinaryAstOp::Mul => ("*", 3),
                    BinaryAstOp::Div => ("/", 3),
                    BinaryAstOp::MatMul => ("@", 3),
                };
                let need_parens = prec < parent_prec;
                if need_parens {
                    self.out.push('(');
                }
                self.format_expr(lhs, indent, prec);
                self.out.push(' ');
                self.out.push_str(sym);
                self.out.push(' ');
                // Right operand requires strictly higher precedence for non-associative/left-assoc ops.
                self.format_expr(rhs, indent, prec + 1);
                if need_parens {
                    self.out.push(')');
                }
            }
            ExprKind::Call {
                callee,
                generic_args,
                args,
            } => {
                self.out.push_str(&callee.node);
                if !generic_args.is_empty() {
                    self.out.push('<');
                    for (i, g) in generic_args.iter().enumerate() {
                        if i > 0 {
                            self.out.push_str(", ");
                        }
                        match g {
                            GenericArg::DType(d) => self.out.push_str(fmt_dtype(d.node)),
                            GenericArg::Shape(s) => self.out.push_str(&fmt_shape(s)),
                        }
                    }
                    self.out.push('>');
                }
                self.out.push('(');
                for (i, arg) in args.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.format_expr(arg, indent, 0);
                }
                self.out.push(')');
            }
            ExprKind::TensorLit { ty, values } => {
                self.out.push_str("tensor<");
                self.out.push_str(fmt_dtype(ty.dtype.node));
                self.out.push_str(", ");
                self.out.push_str(&fmt_shape(&ty.shape));
                self.out.push_str(", ");
                self.out.push_str(fmt_tier(ty.tier.node));
                self.out.push_str(">([");
                for (i, v) in values.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.out.push_str(&fmt_tensor_number(v.node, ty.dtype.node));
                }
                self.out.push_str("])");
            }
            ExprKind::Fill { ty, value } => {
                self.out.push_str("fill<");
                self.out.push_str(fmt_dtype(ty.dtype.node));
                self.out.push_str(", ");
                self.out.push_str(&fmt_shape(&ty.shape));
                self.out.push_str(", ");
                self.out.push_str(fmt_tier(ty.tier.node));
                self.out.push_str(">(");
                self.out
                    .push_str(&fmt_tensor_number(value.node, ty.dtype.node));
                self.out.push(')');
            }
            ExprKind::ForLoop {
                iv,
                start,
                end,
                step,
                inits,
                body,
            } => {
                self.out.push_str("for ");
                self.out.push_str(&iv.node);
                self.out.push_str(" in ");
                self.out.push_str(&fmt_dim(start, 0));
                self.out.push_str("..");
                self.out.push_str(&fmt_dim(end, 0));
                if let Some(st) = step {
                    self.out.push_str(" step ");
                    self.out.push_str(&fmt_dim(st, 0));
                }
                self.out.push_str(" init(");
                for (i, init) in inits.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.out.push_str(&init.name.node);
                    self.out.push_str(" = ");
                    self.format_expr(&init.value, indent, 0);
                }
                self.out.push_str(") {\n");
                self.format_block_contents(body, indent + 1);
                self.push_indent(indent);
                self.out.push('}');
            }
        }
    }
}

fn fmt_param(p: &ParamDecl) -> String {
    format!("{}: {}", p.name.node, fmt_tensor_type(&p.ty))
}

fn fmt_dtype(d: DTypeSyntax) -> &'static str {
    match d {
        DTypeSyntax::F32 => "f32",
        DTypeSyntax::Bf16 => "bf16",
        DTypeSyntax::T1_58 => "t1.58",
        DTypeSyntax::U2 => "u2",
        DTypeSyntax::Fp4 => "fp4",
        DTypeSyntax::Fp8E4m3 => "fp8_e4m3",
        DTypeSyntax::Fp8E5m2 => "fp8_e5m2",
        DTypeSyntax::I32 => "i32",
    }
}

fn fmt_tier(t: MemoryTierSyntax) -> &'static str {
    match t {
        MemoryTierSyntax::Hbm => "HBM",
        MemoryTierSyntax::Sram => "SRAM",
        MemoryTierSyntax::Tmem => "TMEM",
        MemoryTierSyntax::Reg => "REG",
    }
}

fn fmt_shape(shape: &ShapeExpr) -> String {
    let parts: Vec<String> = shape.dims.iter().map(|d| fmt_dim(d, 0)).collect();
    format!("[{}]", parts.join(", "))
}

fn fmt_dim(dim: &DimAst, parent_prec: u8) -> String {
    match &dim.kind {
        DimAstKind::Const(v) => v.to_string(),
        DimAstKind::Var(name) => name.clone(),
        DimAstKind::Binary { op, lhs, rhs } => {
            let (sym, prec) = match op {
                DimBinOp::Add => ("+", 1),
                DimBinOp::Sub => ("-", 1),
                DimBinOp::Mul => ("*", 3),
                DimBinOp::Div => ("/", 3),
            };
            let s = format!("{} {sym} {}", fmt_dim(lhs, prec), fmt_dim(rhs, prec + 1));
            if prec < parent_prec {
                format!("({s})")
            } else {
                s
            }
        }
    }
}

fn fmt_tensor_type(t: &TensorTypeExpr) -> String {
    format!(
        "Tensor<{}, {}, {}>",
        fmt_dtype(t.dtype.node),
        fmt_shape(&t.shape),
        fmt_tier(t.tier.node)
    )
}

fn fmt_jagged_type(j: &JaggedTypeExpr) -> String {
    let mut out = format!(
        "Jagged<{}, [{}, *",
        fmt_dtype(j.dtype.node),
        fmt_dim(&j.num_experts, 0)
    );
    if let Some(d) = &j.hidden_dim {
        out.push_str(", ");
        out.push_str(&fmt_dim(d, 0));
    }
    out.push_str("], top_k: ");
    out.push_str(&fmt_dim(&j.top_k, 0));
    if let Some(tier) = &j.tier {
        out.push_str(", ");
        out.push_str(fmt_tier(tier.node));
    }
    out.push('>');
    out
}

fn fmt_type_expr(ty: &TypeExpr) -> String {
    match ty {
        TypeExpr::Tensor(t) => fmt_tensor_type(t),
        TypeExpr::Jagged(j) => fmt_jagged_type(j),
        TypeExpr::Tuple { elements, .. } => {
            let parts: Vec<String> = elements.iter().map(fmt_tensor_type).collect();
            format!("({})", parts.join(", "))
        }
    }
}

fn fmt_float(v: f64) -> String {
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{s}.0")
    }
}

fn fmt_tensor_number(v: f64, dtype: DTypeSyntax) -> String {
    match dtype {
        DTypeSyntax::I32 | DTypeSyntax::U2 => {
            if v.fract() == 0.0 && v.abs() < 1e15 {
                format!("{}", v as i64)
            } else {
                fmt_float(v)
            }
        }
        DTypeSyntax::T1_58 => {
            if v == -1.0 {
                "-1".to_owned()
            } else if v == 0.0 {
                "0".to_owned()
            } else if v == 1.0 {
                "1".to_owned()
            } else {
                fmt_float(v)
            }
        }
        DTypeSyntax::F32
        | DTypeSyntax::Bf16
        | DTypeSyntax::Fp8E4m3
        | DTypeSyntax::Fp8E5m2
        | DTypeSyntax::Fp4 => fmt_float(v),
    }
}
