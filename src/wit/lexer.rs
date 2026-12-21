//! Lexer for WebAssembly Interface Types (WIT) text files.
//!
//! Handles line comments (`//`), doc comments (`///`), nested block comments
//! (`/* ... /* ... */ ... */`), `%`-escaped identifiers, kebab-case
//! identifiers, semver/integer literals, string literals, and punctuation
//! while enforcing strict DoS limits.

use super::{Span, WitError, WitLimits};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TokenKind {
    // Keywords
    Package,
    Interface,
    World,
    Use,
    As,
    Import,
    Export,
    Include,
    With,
    Type,
    Record,
    Variant,
    Enum,
    Flags,
    Resource,
    Constructor,
    Static,
    Func,
    Async,
    Option,
    Result,
    Tuple,
    List,
    Own,
    Borrow,
    Future,
    Stream,
    Bool,
    U8,
    U16,
    U32,
    U64,
    S8,
    S16,
    S32,
    S64,
    F32,
    F64,
    Char,
    StringKw,
    ErrorContext,
    Underscore,

    // Identifiers & literals
    /// Kebab-case identifier (without any leading `%` escape).
    Ident(String),
    /// `%`-escaped identifier (always treated as an identifier, never a keyword).
    EscapedIdent(String),
    /// Unsigned integer literal.
    Integer(u64),
    /// Quoted string literal (used in stability gates if present).
    StrLit(String),

    // Punctuation
    LBrace,
    RBrace,
    LParen,
    RParen,
    LAngle,
    RAngle,
    Comma,
    Colon,
    Semi,
    Equals,
    Dot,
    Slash,
    At,
    Arrow,
    Star,
    Plus,
    Minus,

    Eof,
}

#[derive(Clone, Debug)]
pub(crate) struct Token {
    pub(crate) kind: TokenKind,
    pub(crate) span: Span,
}

pub(crate) fn lex(src: &str, limits: WitLimits) -> Result<Vec<Token>, WitError> {
    if src.len() > limits.max_bytes {
        return Err(WitError::LimitExceeded("max_bytes"));
    }
    let bytes = src.as_bytes();
    let mut pos = 0usize;
    let mut line = 1u32;
    let mut col = 1u32;
    let mut tokens = Vec::new();

    while pos < bytes.len() {
        let b = bytes[pos];
        match b {
            b' ' | b'\t' | b'\r' => {
                pos += 1;
                col += 1;
            }
            b'\n' => {
                pos += 1;
                line += 1;
                col = 1;
            }
            b'/' if pos + 1 < bytes.len() && bytes[pos + 1] == b'/' => {
                // Line comment or `///` doc comment: skip to EOL.
                pos += 2;
                col += 2;
                while pos < bytes.len() && bytes[pos] != b'\n' {
                    pos += 1;
                    col += 1;
                }
            }
            b'/' if pos + 1 < bytes.len() && bytes[pos + 1] == b'*' => {
                // Nested block comment.
                let start = Span {
                    offset: pos,
                    line,
                    col,
                };
                pos += 2;
                col += 2;
                let mut depth = 1usize;
                while pos < bytes.len() && depth > 0 {
                    if pos + 1 < bytes.len() && bytes[pos] == b'/' && bytes[pos + 1] == b'*' {
                        depth += 1;
                        if depth > limits.max_nesting_depth {
                            return Err(WitError::LimitExceeded("comment nesting depth"));
                        }
                        pos += 2;
                        col += 2;
                    } else if pos + 1 < bytes.len() && bytes[pos] == b'*' && bytes[pos + 1] == b'/'
                    {
                        depth -= 1;
                        pos += 2;
                        col += 2;
                    } else if bytes[pos] == b'\n' {
                        pos += 1;
                        line += 1;
                        col = 1;
                    } else {
                        pos += 1;
                        col += 1;
                    }
                }
                if depth != 0 {
                    return Err(WitError::Syntax {
                        span: start,
                        message: "unterminated block comment".to_owned(),
                    });
                }
            }
            _ => {
                if tokens.len() >= limits.max_tokens {
                    return Err(WitError::LimitExceeded("max_tokens"));
                }
                let span = Span {
                    offset: pos,
                    line,
                    col,
                };
                let kind = match b {
                    b'{' => {
                        pos += 1;
                        col += 1;
                        TokenKind::LBrace
                    }
                    b'}' => {
                        pos += 1;
                        col += 1;
                        TokenKind::RBrace
                    }
                    b'(' => {
                        pos += 1;
                        col += 1;
                        TokenKind::LParen
                    }
                    b')' => {
                        pos += 1;
                        col += 1;
                        TokenKind::RParen
                    }
                    b'<' => {
                        pos += 1;
                        col += 1;
                        TokenKind::LAngle
                    }
                    b'>' => {
                        pos += 1;
                        col += 1;
                        TokenKind::RAngle
                    }
                    b',' => {
                        pos += 1;
                        col += 1;
                        TokenKind::Comma
                    }
                    b':' => {
                        pos += 1;
                        col += 1;
                        TokenKind::Colon
                    }
                    b';' => {
                        pos += 1;
                        col += 1;
                        TokenKind::Semi
                    }
                    b'=' => {
                        pos += 1;
                        col += 1;
                        TokenKind::Equals
                    }
                    b'.' => {
                        pos += 1;
                        col += 1;
                        TokenKind::Dot
                    }
                    b'/' => {
                        pos += 1;
                        col += 1;
                        TokenKind::Slash
                    }
                    b'@' => {
                        pos += 1;
                        col += 1;
                        TokenKind::At
                    }
                    b'*' => {
                        pos += 1;
                        col += 1;
                        TokenKind::Star
                    }
                    b'+' => {
                        pos += 1;
                        col += 1;
                        TokenKind::Plus
                    }
                    b'-' => {
                        if pos + 1 < bytes.len() && bytes[pos + 1] == b'>' {
                            pos += 2;
                            col += 2;
                            TokenKind::Arrow
                        } else {
                            pos += 1;
                            col += 1;
                            TokenKind::Minus
                        }
                    }
                    b'_' if !is_ident_cont(bytes.get(pos + 1).copied()) => {
                        pos += 1;
                        col += 1;
                        TokenKind::Underscore
                    }
                    b'%' => {
                        pos += 1;
                        col += 1;
                        let ident_start = pos;
                        if !is_ident_start(bytes.get(pos).copied()) {
                            return Err(WitError::Syntax {
                                span,
                                message: "expected identifier after `%`".to_owned(),
                            });
                        }
                        while is_ident_cont(bytes.get(pos).copied()) {
                            pos += 1;
                            col += 1;
                        }
                        let raw = &src[ident_start..pos];
                        validate_kebab_ident(raw, span, limits)?;
                        TokenKind::EscapedIdent(raw.to_owned())
                    }
                    b'"' => {
                        pos += 1;
                        col += 1;
                        let mut out = String::new();
                        let mut closed = false;
                        while pos < bytes.len() {
                            let c = bytes[pos];
                            if c == b'"' {
                                pos += 1;
                                col += 1;
                                closed = true;
                                break;
                            }
                            if c == b'\\' {
                                pos += 1;
                                col += 1;
                                if pos >= bytes.len() {
                                    break;
                                }
                                let esc = match bytes[pos] {
                                    b'n' => '\n',
                                    b'r' => '\r',
                                    b't' => '\t',
                                    b'\\' => '\\',
                                    b'"' => '"',
                                    other => {
                                        return Err(WitError::Syntax {
                                            span,
                                            message: format!(
                                                "invalid string escape `\\{}`",
                                                other as char
                                            ),
                                        });
                                    }
                                };
                                out.push(esc);
                                pos += 1;
                                col += 1;
                            } else if c == b'\n' {
                                return Err(WitError::Syntax {
                                    span,
                                    message: "unterminated string literal".to_owned(),
                                });
                            } else {
                                let ch = src[pos..].chars().next().unwrap();
                                out.push(ch);
                                pos += ch.len_utf8();
                                col += 1;
                            }
                            if out.len() > limits.max_ident_bytes {
                                return Err(WitError::LimitExceeded("max_ident_bytes"));
                            }
                        }
                        if !closed {
                            return Err(WitError::Syntax {
                                span,
                                message: "unterminated string literal".to_owned(),
                            });
                        }
                        TokenKind::StrLit(out)
                    }
                    b'0'..=b'9' => {
                        let num_start = pos;
                        while bytes.get(pos).is_some_and(u8::is_ascii_digit) {
                            pos += 1;
                            col += 1;
                        }
                        let n: u64 = src[num_start..pos].parse().map_err(|_| WitError::Syntax {
                            span,
                            message: "integer literal out of range".to_owned(),
                        })?;
                        TokenKind::Integer(n)
                    }
                    b'a'..=b'z' | b'A'..=b'Z' => {
                        let ident_start = pos;
                        while is_ident_cont(bytes.get(pos).copied()) {
                            pos += 1;
                            col += 1;
                        }
                        let raw = &src[ident_start..pos];
                        validate_kebab_ident(raw, span, limits)?;
                        keyword_or_ident(raw)
                    }
                    other => {
                        return Err(WitError::Syntax {
                            span,
                            message: format!("unexpected character `{}`", other as char),
                        });
                    }
                };
                tokens.push(Token { kind, span });
            }
        }
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        span: Span {
            offset: pos,
            line,
            col,
        },
    });
    Ok(tokens)
}

fn is_ident_start(b: Option<u8>) -> bool {
    matches!(b, Some(b'a'..=b'z' | b'A'..=b'Z'))
}

fn is_ident_cont(b: Option<u8>) -> bool {
    matches!(b, Some(b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-'))
}

fn validate_kebab_ident(raw: &str, span: Span, limits: WitLimits) -> Result<(), WitError> {
    if raw.len() > limits.max_ident_bytes {
        return Err(WitError::LimitExceeded("max_ident_bytes"));
    }
    if raw.ends_with('-') || raw.contains("--") {
        return Err(WitError::Syntax {
            span,
            message: format!("invalid WIT kebab-case identifier `{raw}`"),
        });
    }
    Ok(())
}

fn keyword_or_ident(raw: &str) -> TokenKind {
    match raw {
        "package" => TokenKind::Package,
        "interface" => TokenKind::Interface,
        "world" => TokenKind::World,
        "use" => TokenKind::Use,
        "as" => TokenKind::As,
        "import" => TokenKind::Import,
        "export" => TokenKind::Export,
        "include" => TokenKind::Include,
        "with" => TokenKind::With,
        "type" => TokenKind::Type,
        "record" => TokenKind::Record,
        "variant" => TokenKind::Variant,
        "enum" => TokenKind::Enum,
        "flags" => TokenKind::Flags,
        "resource" => TokenKind::Resource,
        "constructor" => TokenKind::Constructor,
        "static" => TokenKind::Static,
        "func" => TokenKind::Func,
        "async" => TokenKind::Async,
        "option" => TokenKind::Option,
        "result" => TokenKind::Result,
        "tuple" => TokenKind::Tuple,
        "list" => TokenKind::List,
        "own" => TokenKind::Own,
        "borrow" => TokenKind::Borrow,
        "future" => TokenKind::Future,
        "stream" => TokenKind::Stream,
        "bool" => TokenKind::Bool,
        "u8" => TokenKind::U8,
        "u16" => TokenKind::U16,
        "u32" => TokenKind::U32,
        "u64" => TokenKind::U64,
        "s8" => TokenKind::S8,
        "s16" => TokenKind::S16,
        "s32" => TokenKind::S32,
        "s64" => TokenKind::S64,
        "f32" => TokenKind::F32,
        "f64" => TokenKind::F64,
        "char" => TokenKind::Char,
        "string" => TokenKind::StringKw,
        "error-context" => TokenKind::ErrorContext,
        _ => TokenKind::Ident(raw.to_owned()),
    }
}
