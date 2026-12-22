//! Typed compile/parse error model for `wasm/js`.

use core::fmt;

/// Category of parse or compile failure mapped onto standard JS error prototypes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompileErrorKind {
    Syntax,
    Range,
}

/// Structured compile/parse error carrying category and diagnostic message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompileError {
    pub kind: CompileErrorKind,
    pub message: String,
}

/// Convenience result alias for lexer, parser, and WASM compiler passes.
pub type CompileResult<T> = Result<T, CompileError>;

/// Shorthand constructor for a syntax [`CompileError`].
#[inline]
pub fn syntax_err(msg: impl Into<String>) -> CompileError {
    CompileError::syntax(msg)
}

impl CompileError {
    pub fn syntax(msg: impl Into<String>) -> Self {
        Self {
            kind: CompileErrorKind::Syntax,
            message: msg.into(),
        }
    }

    pub fn range(msg: impl Into<String>) -> Self {
        Self {
            kind: CompileErrorKind::Range,
            message: msg.into(),
        }
    }
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            CompileErrorKind::Syntax => write!(f, "SyntaxError: {}", self.message),
            CompileErrorKind::Range => write!(f, "RangeError: {}", self.message),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_error_classification_and_display() {
        let s = CompileError::syntax("unexpected token");
        assert_eq!(s.kind, CompileErrorKind::Syntax);
        assert_eq!(s.message, "unexpected token");
        assert_eq!(s.to_string(), "SyntaxError: unexpected token");

        let r = CompileError::range("nesting limit exceeded");
        assert_eq!(r.kind, CompileErrorKind::Range);
        assert_eq!(r.message, "nesting limit exceeded");
        assert_eq!(r.to_string(), "RangeError: nesting limit exceeded");
    }
}
