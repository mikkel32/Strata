use ariadne::{Color, Config, Label as AriadneLabel, Report, ReportKind, Source};

use crate::span::Span;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosticLabel {
    pub span: Span,
    pub message: String,
    pub is_primary: bool,
}

/// Structured compiler diagnostic with exact byte spans and actionable fix hints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub code: &'static str,
    pub severity: Severity,
    pub message: String,
    pub span: Span,
    pub labels: Vec<DiagnosticLabel>,
    pub help: Option<String>,
    pub note: Option<String>,
}

impl Diagnostic {
    #[must_use]
    pub fn error(code: &'static str, message: impl Into<String>, span: Span) -> Self {
        Self {
            code,
            severity: Severity::Error,
            message: message.into(),
            span,
            labels: Vec::new(),
            help: None,
            note: None,
        }
    }

    #[must_use]
    pub fn warning(code: &'static str, message: impl Into<String>, span: Span) -> Self {
        Self {
            code,
            severity: Severity::Warning,
            message: message.into(),
            span,
            labels: Vec::new(),
            help: None,
            note: None,
        }
    }

    #[must_use]
    pub fn with_label(mut self, span: Span, message: impl Into<String>) -> Self {
        self.labels.push(DiagnosticLabel {
            span,
            message: message.into(),
            is_primary: true,
        });
        self
    }

    #[must_use]
    pub fn with_secondary_label(mut self, span: Span, message: impl Into<String>) -> Self {
        self.labels.push(DiagnosticLabel {
            span,
            message: message.into(),
            is_primary: false,
        });
        self
    }

    #[must_use]
    pub fn with_help(mut self, help: impl Into<String>) -> Self {
        self.help = Some(help.into());
        self
    }

    #[must_use]
    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.note = Some(note.into());
        self
    }

    /// Render this diagnostic with source context via `ariadne`.
    /// Set `color = false` for deterministic snapshot testing.
    #[must_use]
    pub fn render(&self, filename: &str, source: &str, color: bool) -> String {
        let report_kind = match self.severity {
            Severity::Error => ReportKind::Error,
            Severity::Warning => ReportKind::Warning,
        };
        let primary_color = match self.severity {
            Severity::Error => Color::Red,
            Severity::Warning => Color::Yellow,
        };

        let clamped_primary = clamp_span(self.span, source);
        let mut builder = Report::build(report_kind, (filename, clamped_primary.as_range()))
            .with_config(Config::default().with_color(color))
            .with_code(self.code)
            .with_message(&self.message);

        if self.labels.is_empty() {
            let mut label = AriadneLabel::new((filename, clamped_primary.as_range()))
                .with_message(&self.message);
            if color {
                label = label.with_color(primary_color);
            }
            builder = builder.with_label(label);
        } else {
            for diag_label in &self.labels {
                let range = clamp_span(diag_label.span, source).as_range();
                let mut label =
                    AriadneLabel::new((filename, range)).with_message(&diag_label.message);
                if color {
                    let c = if diag_label.is_primary {
                        primary_color
                    } else {
                        Color::Cyan
                    };
                    label = label.with_color(c);
                }
                builder = builder.with_label(label);
            }
        }

        if let Some(help) = &self.help {
            builder = builder.with_help(help);
        }
        if let Some(note) = &self.note {
            builder = builder.with_note(note);
        }

        let report = builder.finish();
        let mut out = Vec::new();
        // Writing to an in-memory Vec<u8> cannot fail with I/O errors,
        // but we avoid unwrap() and fall back cleanly to the plain message.
        if report
            .write((filename, Source::from(source)), &mut out)
            .is_err()
        {
            return format!("[{}] {}: {}", self.code, filename, self.message);
        }
        String::from_utf8_lossy(&out).into_owned()
    }
}

/// Clamp byte spans onto valid UTF-8 character boundaries inside `source`
/// so diagnostic rendering can never panic on EOF or malformed offsets.
fn clamp_span(span: Span, source: &str) -> Span {
    let len = source.len();
    let mut start = span.start.min(len);
    while start > 0 && !source.is_char_boundary(start) {
        start -= 1;
    }
    let mut end = span.end.min(len).max(start);
    while end < len && !source.is_char_boundary(end) {
        end += 1;
    }
    Span::new(start, end)
}
