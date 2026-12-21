//! Typed compile/parse error model for `wasm/js`.

use core::fmt;

/// Category of parse or compile failure mapped onto standard JS error prototypes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompileErrorKind {
    Syntax,
    Range,
    Internal,
}

/// Structured compile/parse error carrying category, message, and optional byte offset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompileError {
    pub kind: CompileErrorKind,
    pub message: String,
    pub offset: Option<usize>,
}

impl CompileError {
    pub fn syntax(msg: impl Into<String>) -> Self {
        Self {
            kind: CompileErrorKind::Syntax,
            message: msg.into(),
            offset: None,
        }
    }

    pub fn syntax_at(msg: impl Into<String>, offset: usize) -> Self {
        Self {
            kind: CompileErrorKind::Syntax,
            message: msg.into(),
            offset: Some(offset),
        }
    }

    pub fn range(msg: impl Into<String>) -> Self {
        Self {
            kind: CompileErrorKind::Range,
            message: msg.into(),
            offset: None,
        }
    }

    pub fn internal(msg: impl Into<String>) -> Self {
        Self {
            kind: CompileErrorKind::Internal,
            message: msg.into(),
            offset: None,
        }
    }

    /// Classifies a legacy string diagnostic (`"SyntaxError: ..."` / `"RangeError: ..."`)
    /// into a structured [`CompileError`].
    pub fn from_legacy_message(raw: String) -> Self {
        if let Some(rest) = raw.strip_prefix("SyntaxError: ") {
            Self::syntax(rest.to_owned())
        } else if let Some(rest) = raw.strip_prefix("RangeError: ") {
            Self::range(rest.to_owned())
        } else {
            Self::syntax(raw)
        }
    }
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            CompileErrorKind::Syntax => write!(f, "SyntaxError: {}", self.message),
            CompileErrorKind::Range => write!(f, "RangeError: {}", self.message),
            CompileErrorKind::Internal => write!(f, "{}", self.message),
        }
    }
}

impl From<String> for CompileError {
    fn from(s: String) -> Self {
        Self::from_legacy_message(s)
    }
}

impl From<&str> for CompileError {
    fn from(s: &str) -> Self {
        Self::from_legacy_message(s.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_error_classification_and_display() {
        let s = CompileError::from("SyntaxError: unexpected token");
        assert_eq!(s.kind, CompileErrorKind::Syntax);
        assert_eq!(s.message, "unexpected token");
        assert_eq!(s.to_string(), "SyntaxError: unexpected token");

        let r = CompileError::from("RangeError: nesting limit exceeded");
        assert_eq!(r.kind, CompileErrorKind::Range);
        assert_eq!(r.to_string(), "RangeError: nesting limit exceeded");

        let at = CompileError::syntax_at("bad escape", 42);
        assert_eq!(at.offset, Some(42));
    }
}
