use crate::diagnostic::Diagnostic;
use crate::span::Span;
use crate::token::{FutureDType, FutureKeyword, Token, TokenKind};

/// Tokenize a Strata source string into a span-tracked token stream ending with `Eof`.
pub fn lex(source: &str) -> Result<Vec<Token>, Vec<Diagnostic>> {
    let mut lexer = Lexer::new(source);
    lexer.lex_all()
}

struct Lexer<'src> {
    src: &'src str,
    bytes: &'src [u8],
    pos: usize,
    diagnostics: Vec<Diagnostic>,
}

impl<'src> Lexer<'src> {
    fn new(src: &'src str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            diagnostics: Vec::new(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    fn advance(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn lex_all(&mut self) -> Result<Vec<Token>, Vec<Diagnostic>> {
        let mut tokens = Vec::new();
        loop {
            self.skip_whitespace_and_comments();
            let start = self.pos;
            let Some(b) = self.peek() else {
                tokens.push(Token::new(TokenKind::Eof, Span::new(start, start)));
                break;
            };

            let kind = match b {
                b'(' => {
                    self.pos += 1;
                    TokenKind::LParen
                }
                b')' => {
                    self.pos += 1;
                    TokenKind::RParen
                }
                b'{' => {
                    self.pos += 1;
                    TokenKind::LBrace
                }
                b'}' => {
                    self.pos += 1;
                    TokenKind::RBrace
                }
                b'[' => {
                    self.pos += 1;
                    TokenKind::LBracket
                }
                b']' => {
                    self.pos += 1;
                    TokenKind::RBracket
                }
                b'<' => {
                    if self.peek_at(1) == Some(b'=') {
                        self.pos += 2;
                        TokenKind::Le
                    } else {
                        self.pos += 1;
                        TokenKind::LAngle
                    }
                }
                b'>' => {
                    if self.peek_at(1) == Some(b'=') {
                        self.pos += 2;
                        TokenKind::Ge
                    } else {
                        self.pos += 1;
                        TokenKind::RAngle
                    }
                }
                b',' => {
                    self.pos += 1;
                    TokenKind::Comma
                }
                b':' => {
                    if self.peek_at(1) == Some(b':') {
                        self.pos += 2;
                        TokenKind::ColonColon
                    } else {
                        self.pos += 1;
                        TokenKind::Colon
                    }
                }
                b';' => {
                    self.pos += 1;
                    TokenKind::Semicolon
                }
                b'=' => {
                    if self.peek_at(1) == Some(b'=') {
                        self.pos += 2;
                        TokenKind::EqEq
                    } else {
                        self.pos += 1;
                        TokenKind::Eq
                    }
                }
                b'!' if self.peek_at(1) == Some(b'=') => {
                    self.pos += 2;
                    TokenKind::BangEq
                }
                b'+' => {
                    self.pos += 1;
                    TokenKind::Plus
                }
                b'*' => {
                    self.pos += 1;
                    TokenKind::Star
                }
                b'/' => {
                    self.pos += 1;
                    TokenKind::Slash
                }
                b'%' => {
                    self.pos += 1;
                    TokenKind::Percent
                }
                b'"' => {
                    if let Some(s) = self.lex_string(start) {
                        s
                    } else {
                        continue;
                    }
                }
                b'@' => {
                    self.pos += 1;
                    TokenKind::At
                }
                b'-' => {
                    if self.peek_at(1) == Some(b'>') {
                        self.pos += 2;
                        TokenKind::Arrow
                    } else {
                        self.pos += 1;
                        TokenKind::Minus
                    }
                }
                b'.' if self.peek_at(1) == Some(b'.') => {
                    self.pos += 2;
                    TokenKind::DotDot
                }
                b'0'..=b'9' => {
                    if let Some(num) = self.lex_number(start) {
                        num
                    } else {
                        continue;
                    }
                }
                b'a'..=b'z' | b'A'..=b'Z' | b'_' => self.lex_ident_or_keyword(start),
                _ => {
                    let ch = self.src[start..].chars().next().unwrap_or('\u{FFFD}');
                    let end = start + ch.len_utf8();
                    self.pos = end;
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0001",
                            format!("unexpected character `{ch}`"),
                            Span::new(start, end),
                        )
                        .with_label(Span::new(start, end), "unrecognized token")
                        .with_help(
                            "remove or replace this character with valid Strata v0.1 syntax",
                        ),
                    );
                    continue;
                }
            };

            tokens.push(Token::new(kind, Span::new(start, self.pos)));
        }

        if self.diagnostics.is_empty() {
            Ok(tokens)
        } else {
            Err(std::mem::take(&mut self.diagnostics))
        }
    }

    fn skip_whitespace_and_comments(&mut self) {
        loop {
            while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
                self.pos += 1;
            }
            if self.peek() == Some(b'/') && self.peek_at(1) == Some(b'/') {
                self.pos += 2;
                while let Some(b) = self.peek() {
                    self.pos += 1;
                    if b == b'\n' {
                        break;
                    }
                }
                continue;
            }
            if self.peek() == Some(b'/') && self.peek_at(1) == Some(b'*') {
                let comment_start = self.pos;
                self.pos += 2;
                let mut depth: u32 = 1;
                while depth > 0 {
                    match (self.peek(), self.peek_at(1)) {
                        (Some(b'/'), Some(b'*')) => {
                            self.pos += 2;
                            depth += 1;
                        }
                        (Some(b'*'), Some(b'/')) => {
                            self.pos += 2;
                            depth -= 1;
                        }
                        (Some(_), _) => {
                            self.pos += 1;
                        }
                        (None, _) => {
                            self.diagnostics.push(
                                Diagnostic::error(
                                    "E0002",
                                    "unterminated block comment",
                                    Span::new(comment_start, self.pos),
                                )
                                .with_label(
                                    Span::new(comment_start, comment_start + 2),
                                    "block comment starts here",
                                )
                                .with_help("close the block comment with `*/`"),
                            );
                            break;
                        }
                    }
                }
                continue;
            }
            break;
        }
    }

    fn lex_number(&mut self, start: usize) -> Option<TokenKind> {
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }

        let mut is_float = false;
        if self.peek() == Some(b'.') && matches!(self.peek_at(1), Some(b'0'..=b'9')) {
            is_float = true;
            self.pos += 1; // '.'
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_digits_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_digits_start {
                let span = Span::new(start, self.pos);
                self.diagnostics.push(
                    Diagnostic::error("E0003", "missing exponent digits in float literal", span)
                        .with_label(span, "expected at least one digit after exponent")
                        .with_help("write an explicit exponent such as `1e-3` or `2.5e2`"),
                );
                return None;
            }
        }

        let slice = &self.src[start..self.pos];
        let span = Span::new(start, self.pos);
        if is_float {
            match slice.parse::<f64>() {
                Ok(val) if val.is_finite() => Some(TokenKind::Float(val)),
                _ => {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0003",
                            format!("invalid floating-point literal `{slice}`"),
                            span,
                        )
                        .with_label(span, "literal overflows or cannot be represented as f64")
                        .with_help("use a finite floating-point literal"),
                    );
                    None
                }
            }
        } else {
            match slice.parse::<u64>() {
                Ok(val) => Some(TokenKind::Int(val)),
                Err(_) => {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0003",
                            format!("integer literal `{slice}` overflows 64-bit unsigned range"),
                            span,
                        )
                        .with_label(span, "integer out of range")
                        .with_help("use an integer in `0..=18446744073709551615`"),
                    );
                    None
                }
            }
        }
    }

    fn lex_string(&mut self, start: usize) -> Option<TokenKind> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        while let Some(b) = self.peek() {
            if b == b'"' {
                self.pos += 1;
                return Some(TokenKind::StringLit(out));
            }
            if b == b'\n' {
                break;
            }
            if b == b'\\' {
                self.pos += 1;
                match self.advance() {
                    Some(b'"') => out.push('"'),
                    Some(b'\\') => out.push('\\'),
                    Some(b'n') => out.push('\n'),
                    Some(b't') => out.push('\t'),
                    Some(other) => out.push(other as char),
                    None => break,
                }
            } else {
                let ch = self.src[self.pos..].chars().next()?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        let span = Span::new(start, self.pos);
        self.diagnostics.push(
            Diagnostic::error("E0002", "unterminated string literal", span)
                .with_label(span, "missing closing `\"`")
                .with_help("terminate string literals with `\"`"),
        );
        None
    }

    fn lex_ident_or_keyword(&mut self, start: usize) -> TokenKind {
        while matches!(
            self.peek(),
            Some(b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_')
        ) {
            let _ = self.advance();
        }
        let word = &self.src[start..self.pos];

        // Special sub-byte ternary type keyword `t1.58`: match exact `.58`
        // suffix only when not immediately followed by another identifier/digit char.
        if word == "t1"
            && self.src[self.pos..].starts_with(".58")
            && !matches!(
                self.peek_at(3),
                Some(b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'.')
            )
        {
            self.pos += 3;
            return TokenKind::T1_58;
        }

        match word {
            "use" => TokenKind::Use,
            "fn" => TokenKind::Fn,
            "let" => TokenKind::Let,
            "return" => TokenKind::Return,
            "for" => TokenKind::For,
            "in" => TokenKind::In,
            "step" => TokenKind::Step,
            "init" => TokenKind::Init,
            "yield" => TokenKind::Yield,
            "static_assert" => TokenKind::StaticAssert,
            "Tensor" => TokenKind::TensorType,
            "Jagged" => TokenKind::JaggedType,
            "tensor" => TokenKind::TensorLit,
            "fill" => TokenKind::Fill,
            "f32" => TokenKind::F32,
            "bf16" => TokenKind::Bf16,
            "fp8_e4m3" => TokenKind::Fp8E4m3,
            "fp8_e5m2" => TokenKind::Fp8E5m2,
            "u2" => TokenKind::U2,
            "fp4" => TokenKind::Fp4,
            "i32" => TokenKind::I32,
            "HBM" => TokenKind::Hbm,
            "SRAM" => TokenKind::Sram,
            "TMEM" => TokenKind::Tmem,
            "REG" => TokenKind::Reg,
            "fp8" => TokenKind::FutureDType(FutureDType::Fp8),
            "tile" => TokenKind::FutureKeyword(FutureKeyword::Tile),
            _ => TokenKind::Ident(word.to_owned()),
        }
    }
}
