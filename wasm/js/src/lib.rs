//! Pure-Rust JavaScript interpreter guest component (`js.wasm`) for `sho`.
//!
//! Communicates exclusively through the sole default-deny `sho.ring_enter`
//! capability completion-ring ABI with zero external dependencies.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

pub mod builtins;
pub mod gc;
pub mod host;
pub mod intern;
pub mod json;
pub mod runtime;
pub mod value;

#[cfg(target_arch = "wasm32")]
const OP_LOG: u16 = 1;
#[cfg(target_arch = "wasm32")]
const OP_IPC_SEND: u16 = 2;
#[cfg(target_arch = "wasm32")]
const OP_IPC_RECV: u16 = 3;

#[cfg(target_arch = "wasm32")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GuestSqe {
    opcode: u16,
    flags: u16,
    handle: u32,
    ptr: u32,
    len: u32,
    arg: u64,
    user_data: u64,
}

#[cfg(target_arch = "wasm32")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GuestCqe {
    user_data: u64,
    status: i32,
    aux: u32,
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "sho")]
unsafe extern "C" {
    fn ring_enter(sq_ptr: i32, sq_len: i32, cq_ptr: i32, cq_cap: i32, min_complete: i32) -> i32;
}

#[cfg(target_arch = "wasm32")]
fn ring_submit_one(sqe: GuestSqe) -> GuestCqe {
    let mut cqe = GuestCqe::default();
    let rc = unsafe { ring_enter((&raw const sqe) as i32, 1, (&raw mut cqe) as i32, 1, 1) };
    if rc < 0 {
        GuestCqe {
            user_data: sqe.user_data,
            status: rc,
            aux: 0,
        }
    } else {
        cqe
    }
}

#[cfg(not(target_arch = "wasm32"))]
std::thread_local! {
    static TEST_LOGS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

#[cfg(target_arch = "wasm32")]
fn host_log(msg: &str) {
    let _ = ring_submit_one(GuestSqe {
        opcode: OP_LOG,
        ptr: msg.as_ptr() as u32,
        len: msg.len() as u32,
        user_data: 1,
        ..GuestSqe::default()
    });
}

#[cfg(not(target_arch = "wasm32"))]
fn host_log(msg: &str) {
    TEST_LOGS.with(|logs| logs.borrow_mut().push(msg.to_owned()));
}

#[cfg(target_arch = "wasm32")]
fn host_ipc_send(handle: i32, data: &[u8]) -> i32 {
    ring_submit_one(GuestSqe {
        opcode: OP_IPC_SEND,
        handle: handle as u32,
        ptr: data.as_ptr() as u32,
        len: data.len() as u32,
        user_data: 2,
        ..GuestSqe::default()
    })
    .status
}

#[cfg(not(target_arch = "wasm32"))]
fn host_ipc_send(_handle: i32, _data: &[u8]) -> i32 {
    -1
}

/// Receives one complete IPC message into `buf`, transparently growing `buf`
/// on `RING_EBUFFER_TOO_SMALL` (`-5`) using the exact required length reported in `cqe.aux`.
#[cfg(target_arch = "wasm32")]
fn host_ipc_recv(handle: i32, buf: &mut Vec<u8>) -> i32 {
    const MAX_RECV_GROW_BYTES: usize = 16 * 1024 * 1024;
    if buf.is_empty() {
        buf.resize(4096, 0);
    }
    loop {
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_IPC_RECV,
            handle: handle as u32,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            user_data: 3,
            ..GuestSqe::default()
        });
        if cqe.status == -5 {
            let needed = cqe.aux as usize;
            if needed == 0 || needed > MAX_RECV_GROW_BYTES || needed <= buf.len() {
                return -5;
            }
            buf.resize(needed, 0);
            continue;
        }
        return cqe.status;
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn host_ipc_recv(_handle: i32, _buf: &mut Vec<u8>) -> i32 {
    -1
}

/// Long-lived IPC evaluator entry point for a sandboxed JS domain.
///
/// Repeatedly reads UTF-8 JavaScript source messages from `in_port`, evaluates
/// each in a persistent realm environment, and writes the formatted result (or
/// `"Error: ..."` on uncaught exception) to `out_port`. Returns `0` when
/// `in_port` closes cleanly.
#[unsafe(no_mangle)]
pub extern "C" fn eval_ipc(in_port: i32, out_port: i32) -> i32 {
    let mut interp = Interpreter::new();
    let mut buf = vec![0u8; 4096];

    loop {
        let n = host_ipc_recv(in_port, &mut buf);
        if n == -2 {
            return 0;
        }
        if n < 0 {
            return n;
        }
        let src = match std::str::from_utf8(&buf[..n as usize]) {
            Ok(s) => s,
            Err(_) => {
                let _ = host_ipc_send(out_port, b"Error: invalid UTF-8 script");
                continue;
            }
        };
        let reply = match interp.eval(src) {
            Ok(val) => val.to_js_string(),
            Err(err) => format!("Error: {err}"),
        };
        let rc = host_ipc_send(out_port, reply.as_bytes());
        if rc < 0 {
            return rc;
        }
    }
}

// ---------------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Number(f64),
    Str(String),
    Ident(String),
    // Keywords
    Let,
    Const,
    Var,
    Function,
    Return,
    If,
    Else,
    While,
    For,
    Break,
    Continue,
    True,
    False,
    Null,
    Undefined,
    Typeof,
    Try,
    Catch,
    Throw,
    // Punctuation & operators
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Dot,
    Colon,
    Semi,
    Question,
    Arrow,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Bang,
    Eq,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    EqEq,
    EqEqEq,
    BangEq,
    BangEqEq,
    Lt,
    Le,
    Gt,
    Ge,
    AndAnd,
    OrOr,
    PlusPlus,
    MinusMinus,
    Eof,
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Comments
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            if i + 1 >= bytes.len() {
                return Err("unterminated block comment".to_owned());
            }
            i += 2;
            continue;
        }

        // Numbers
        if b.is_ascii_digit() {
            let start = i;
            let mut saw_dot = false;
            while i < bytes.len() {
                if bytes[i].is_ascii_digit() {
                    i += 1;
                } else if bytes[i] == b'.' && !saw_dot {
                    saw_dot = true;
                    i += 1;
                } else {
                    break;
                }
            }
            let num: f64 = src[start..i]
                .parse()
                .map_err(|_| format!("invalid number `{}`", &src[start..i]))?;
            out.push(Tok::Number(num));
            continue;
        }

        // Strings
        if b == b'"' || b == b'\'' {
            let quote = b;
            i += 1;
            let mut s = String::new();
            while i < bytes.len() && bytes[i] != quote {
                if bytes[i] == b'\\' {
                    i += 1;
                    if i >= bytes.len() {
                        return Err("unterminated escape sequence".to_owned());
                    }
                    match bytes[i] {
                        b'n' => {
                            s.push('\n');
                            i += 1;
                        }
                        b'r' => {
                            s.push('\r');
                            i += 1;
                        }
                        b't' => {
                            s.push('\t');
                            i += 1;
                        }
                        b'\\' => {
                            s.push('\\');
                            i += 1;
                        }
                        b'"' => {
                            s.push('"');
                            i += 1;
                        }
                        b'\'' => {
                            s.push('\'');
                            i += 1;
                        }
                        _ => {
                            let ch = src[i..].chars().next().unwrap();
                            s.push(ch);
                            i += ch.len_utf8();
                        }
                    }
                } else {
                    let ch = src[i..].chars().next().unwrap();
                    s.push(ch);
                    i += ch.len_utf8();
                }
            }
            if i >= bytes.len() {
                return Err("unterminated string literal".to_owned());
            }
            i += 1;
            out.push(Tok::Str(s));
            continue;
        }

        // Identifiers & keywords
        if b.is_ascii_alphabetic() || b == b'_' || b == b'$' {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$')
            {
                i += 1;
            }
            let word = &src[start..i];
            let tok = match word {
                "let" => Tok::Let,
                "const" => Tok::Const,
                "var" => Tok::Var,
                "function" => Tok::Function,
                "return" => Tok::Return,
                "if" => Tok::If,
                "else" => Tok::Else,
                "while" => Tok::While,
                "for" => Tok::For,
                "break" => Tok::Break,
                "continue" => Tok::Continue,
                "true" => Tok::True,
                "false" => Tok::False,
                "null" => Tok::Null,
                "undefined" => Tok::Undefined,
                "typeof" => Tok::Typeof,
                "try" => Tok::Try,
                "catch" => Tok::Catch,
                "throw" => Tok::Throw,
                _ => Tok::Ident(word.to_owned()),
            };
            out.push(tok);
            continue;
        }

        // Multi-character operators
        let rest = &src[i..];
        let matched = if rest.starts_with("===") {
            Some((Tok::EqEqEq, 3))
        } else if rest.starts_with("!==") {
            Some((Tok::BangEqEq, 3))
        } else if rest.starts_with("==") {
            Some((Tok::EqEq, 2))
        } else if rest.starts_with("!=") {
            Some((Tok::BangEq, 2))
        } else if rest.starts_with("<=") {
            Some((Tok::Le, 2))
        } else if rest.starts_with(">=") {
            Some((Tok::Ge, 2))
        } else if rest.starts_with("&&") {
            Some((Tok::AndAnd, 2))
        } else if rest.starts_with("||") {
            Some((Tok::OrOr, 2))
        } else if rest.starts_with("=>") {
            Some((Tok::Arrow, 2))
        } else if rest.starts_with("++") {
            Some((Tok::PlusPlus, 2))
        } else if rest.starts_with("--") {
            Some((Tok::MinusMinus, 2))
        } else if rest.starts_with("+=") {
            Some((Tok::PlusEq, 2))
        } else if rest.starts_with("-=") {
            Some((Tok::MinusEq, 2))
        } else if rest.starts_with("*=") {
            Some((Tok::StarEq, 2))
        } else if rest.starts_with("/=") {
            Some((Tok::SlashEq, 2))
        } else {
            None
        };
        if let Some((tok, n)) = matched {
            out.push(tok);
            i += n;
            continue;
        }

        let single = match b {
            b'(' => Tok::LParen,
            b')' => Tok::RParen,
            b'{' => Tok::LBrace,
            b'}' => Tok::RBrace,
            b'[' => Tok::LBracket,
            b']' => Tok::RBracket,
            b',' => Tok::Comma,
            b'.' => Tok::Dot,
            b':' => Tok::Colon,
            b';' => Tok::Semi,
            b'?' => Tok::Question,
            b'+' => Tok::Plus,
            b'-' => Tok::Minus,
            b'*' => Tok::Star,
            b'/' => Tok::Slash,
            b'%' => Tok::Percent,
            b'!' => Tok::Bang,
            b'=' => Tok::Eq,
            b'<' => Tok::Lt,
            b'>' => Tok::Gt,
            _ => return Err(format!("unexpected character `{}`", b as char)),
        };
        out.push(single);
        i += 1;
    }

    out.push(Tok::Eof);
    Ok(out)
}

// ---------------------------------------------------------------------------
// AST & Parser
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Stmt {
    VarDecl {
        name: String,
        init: Option<Expr>,
        is_const: bool,
    },
    Block(Vec<Stmt>),
    If {
        cond: Expr,
        then_branch: Box<Stmt>,
        else_branch: Option<Box<Stmt>>,
    },
    While {
        cond: Expr,
        body: Box<Stmt>,
    },
    For {
        init: Option<Box<Stmt>>,
        cond: Option<Expr>,
        step: Option<Expr>,
        body: Box<Stmt>,
    },
    FuncDecl {
        name: String,
        params: Vec<String>,
        body: Vec<Stmt>,
    },
    Return(Option<Expr>),
    Break,
    Continue,
    Throw(Expr),
    TryCatch {
        try_body: Vec<Stmt>,
        catch_param: Option<String>,
        catch_body: Vec<Stmt>,
    },
    Expr(Expr),
}

#[derive(Clone, Debug)]
enum Expr {
    Lit(Lit),
    Ident(String),
    Array(Vec<Expr>),
    Object(Vec<(String, Expr)>),
    Function {
        params: Vec<String>,
        body: Vec<Stmt>,
    },
    Unary {
        op: UnOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Ternary {
        cond: Box<Expr>,
        then_expr: Box<Expr>,
        else_expr: Box<Expr>,
    },
    Assign {
        target: Box<Expr>,
        op: AssignOp,
        value: Box<Expr>,
    },
    Update {
        target: Box<Expr>,
        inc: bool,
        prefix: bool,
    },
    Member {
        object: Box<Expr>,
        prop: String,
    },
    Index {
        object: Box<Expr>,
        index: Box<Expr>,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<Expr>,
    },
}

#[derive(Clone, Debug)]
enum Lit {
    Undefined,
    Null,
    Bool(bool),
    Number(f64),
    Str(String),
}

#[derive(Clone, Copy, Debug)]
enum UnOp {
    Neg,
    Pos,
    Not,
    Typeof,
}

#[derive(Clone, Copy, Debug)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Eq,
    StrictEq,
    Ne,
    StrictNe,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Clone, Copy, Debug)]
enum AssignOp {
    Set,
    Add,
    Sub,
    Mul,
    Div,
}

const MAX_PARSE_DEPTH: usize = 128;
const MAX_CALL_DEPTH: usize = 128;

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    depth: usize,
}

impl Parser {
    fn new(toks: Vec<Tok>) -> Self {
        Self {
            toks,
            pos: 0,
            depth: 0,
        }
    }

    fn enter_depth(&mut self) -> Result<(), String> {
        if self.depth >= MAX_PARSE_DEPTH {
            return Err("SyntaxError: maximum parse nesting depth exceeded".to_owned());
        }
        self.depth += 1;
        Ok(())
    }

    fn peek(&self) -> &Tok {
        self.toks.get(self.pos).unwrap_or(&Tok::Eof)
    }

    fn peek_at(&self, offset: usize) -> &Tok {
        self.toks.get(self.pos + offset).unwrap_or(&Tok::Eof)
    }

    fn bump(&mut self) -> Tok {
        let t = self.peek().clone();
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn eat(&mut self, expected: &Tok) -> bool {
        if self.peek() == expected {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: &Tok) -> Result<(), String> {
        if self.eat(expected) {
            Ok(())
        } else {
            Err(format!("expected {expected:?}, found {:?}", self.peek()))
        }
    }

    fn expect_ident(&mut self) -> Result<String, String> {
        match self.bump() {
            Tok::Ident(s) => Ok(s),
            other => Err(format!("expected identifier, found {other:?}")),
        }
    }

    fn parse_program(&mut self) -> Result<Vec<Stmt>, String> {
        let mut stmts = Vec::new();
        while *self.peek() != Tok::Eof {
            if self.eat(&Tok::Semi) {
                continue;
            }
            stmts.push(self.parse_stmt()?);
        }
        Ok(stmts)
    }

    fn parse_block_stmts(&mut self) -> Result<Vec<Stmt>, String> {
        self.expect(&Tok::LBrace)?;
        let mut stmts = Vec::new();
        while *self.peek() != Tok::RBrace && *self.peek() != Tok::Eof {
            if self.eat(&Tok::Semi) {
                continue;
            }
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&Tok::RBrace)?;
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        self.enter_depth()?;
        let res = self.parse_stmt_inner();
        self.depth -= 1;
        res
    }

    fn parse_stmt_inner(&mut self) -> Result<Stmt, String> {
        match self.peek() {
            Tok::Let | Tok::Const | Tok::Var => {
                let is_const = matches!(self.bump(), Tok::Const);
                let name = self.expect_ident()?;
                let init = if self.eat(&Tok::Eq) {
                    Some(self.parse_expr()?)
                } else {
                    None
                };
                self.eat(&Tok::Semi);
                Ok(Stmt::VarDecl {
                    name,
                    init,
                    is_const,
                })
            }
            Tok::LBrace => Ok(Stmt::Block(self.parse_block_stmts()?)),
            Tok::If => {
                self.bump();
                self.expect(&Tok::LParen)?;
                let cond = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                let then_branch = Box::new(self.parse_stmt()?);
                let else_branch = if self.eat(&Tok::Else) {
                    Some(Box::new(self.parse_stmt()?))
                } else {
                    None
                };
                Ok(Stmt::If {
                    cond,
                    then_branch,
                    else_branch,
                })
            }
            Tok::While => {
                self.bump();
                self.expect(&Tok::LParen)?;
                let cond = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                let body = Box::new(self.parse_stmt()?);
                Ok(Stmt::While { cond, body })
            }
            Tok::For => {
                self.bump();
                self.expect(&Tok::LParen)?;
                let init = if self.eat(&Tok::Semi) {
                    None
                } else {
                    let s = self.parse_stmt()?;
                    Some(Box::new(s))
                };
                let cond = if *self.peek() == Tok::Semi {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.expect(&Tok::Semi)?;
                let step = if *self.peek() == Tok::RParen {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.expect(&Tok::RParen)?;
                let body = Box::new(self.parse_stmt()?);
                Ok(Stmt::For {
                    init,
                    cond,
                    step,
                    body,
                })
            }
            Tok::Function => {
                self.bump();
                let name = self.expect_ident()?;
                let params = self.parse_param_list()?;
                let body = self.parse_block_stmts()?;
                Ok(Stmt::FuncDecl { name, params, body })
            }
            Tok::Return => {
                self.bump();
                let val = if matches!(self.peek(), Tok::Semi | Tok::RBrace | Tok::Eof) {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.eat(&Tok::Semi);
                Ok(Stmt::Return(val))
            }
            Tok::Break => {
                self.bump();
                self.eat(&Tok::Semi);
                Ok(Stmt::Break)
            }
            Tok::Continue => {
                self.bump();
                self.eat(&Tok::Semi);
                Ok(Stmt::Continue)
            }
            Tok::Throw => {
                self.bump();
                let expr = self.parse_expr()?;
                self.eat(&Tok::Semi);
                Ok(Stmt::Throw(expr))
            }
            Tok::Try => {
                self.bump();
                let try_body = self.parse_block_stmts()?;
                self.expect(&Tok::Catch)?;
                let catch_param = if self.eat(&Tok::LParen) {
                    let p = self.expect_ident()?;
                    self.expect(&Tok::RParen)?;
                    Some(p)
                } else {
                    None
                };
                let catch_body = self.parse_block_stmts()?;
                Ok(Stmt::TryCatch {
                    try_body,
                    catch_param,
                    catch_body,
                })
            }
            _ => {
                let expr = self.parse_expr()?;
                self.eat(&Tok::Semi);
                Ok(Stmt::Expr(expr))
            }
        }
    }

    fn parse_param_list(&mut self) -> Result<Vec<String>, String> {
        self.expect(&Tok::LParen)?;
        let mut params = Vec::new();
        while *self.peek() != Tok::RParen {
            params.push(self.expect_ident()?);
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        self.expect(&Tok::RParen)?;
        Ok(params)
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        self.enter_depth()?;
        let res = self.parse_assign();
        self.depth -= 1;
        res
    }

    fn try_parse_arrow_fn(&mut self) -> Result<Option<Expr>, String> {
        // Single-param arrow: `x => ...`
        if let Tok::Ident(p) = self.peek().clone()
            && *self.peek_at(1) == Tok::Arrow
        {
            self.pos += 2;
            let body = self.parse_arrow_body()?;
            return Ok(Some(Expr::Function {
                params: vec![p],
                body,
            }));
        }
        // Parenthesized arrow: `(a, b) => ...`
        if *self.peek() == Tok::LParen {
            let saved = self.pos;
            self.pos += 1;
            let mut params = Vec::new();
            let mut ok = true;
            if *self.peek() != Tok::RParen {
                loop {
                    if let Tok::Ident(s) = self.peek().clone() {
                        self.pos += 1;
                        params.push(s);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && self.eat(&Tok::RParen) && self.eat(&Tok::Arrow) {
                let body = self.parse_arrow_body()?;
                return Ok(Some(Expr::Function { params, body }));
            }
            self.pos = saved;
        }
        Ok(None)
    }

    fn parse_arrow_body(&mut self) -> Result<Vec<Stmt>, String> {
        if *self.peek() == Tok::LBrace {
            self.parse_block_stmts()
        } else {
            let expr = self.parse_expr()?;
            Ok(vec![Stmt::Return(Some(expr))])
        }
    }

    fn parse_assign(&mut self) -> Result<Expr, String> {
        if let Some(arrow) = self.try_parse_arrow_fn()? {
            return Ok(arrow);
        }
        let lhs = self.parse_ternary()?;
        let op = match self.peek() {
            Tok::Eq => Some(AssignOp::Set),
            Tok::PlusEq => Some(AssignOp::Add),
            Tok::MinusEq => Some(AssignOp::Sub),
            Tok::StarEq => Some(AssignOp::Mul),
            Tok::SlashEq => Some(AssignOp::Div),
            _ => None,
        };
        if let Some(op) = op {
            self.bump();
            let rhs = self.parse_expr()?;
            return Ok(Expr::Assign {
                target: Box::new(lhs),
                op,
                value: Box::new(rhs),
            });
        }
        Ok(lhs)
    }

    fn parse_ternary(&mut self) -> Result<Expr, String> {
        let cond = self.parse_or()?;
        if self.eat(&Tok::Question) {
            let then_expr = self.parse_expr()?;
            self.expect(&Tok::Colon)?;
            let else_expr = self.parse_expr()?;
            return Ok(Expr::Ternary {
                cond: Box::new(cond),
                then_expr: Box::new(then_expr),
                else_expr: Box::new(else_expr),
            });
        }
        Ok(cond)
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_and()?;
        while self.eat(&Tok::OrOr) {
            let rhs = self.parse_and()?;
            lhs = Expr::Binary {
                op: BinOp::Or,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_eq()?;
        while self.eat(&Tok::AndAnd) {
            let rhs = self.parse_eq()?;
            lhs = Expr::Binary {
                op: BinOp::And,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_eq(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_rel()?;
        loop {
            let op = match self.peek() {
                Tok::EqEq => BinOp::Eq,
                Tok::EqEqEq => BinOp::StrictEq,
                Tok::BangEq => BinOp::Ne,
                Tok::BangEqEq => BinOp::StrictNe,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_rel()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_rel(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek() {
                Tok::Lt => BinOp::Lt,
                Tok::Le => BinOp::Le,
                Tok::Gt => BinOp::Gt,
                Tok::Ge => BinOp::Ge,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_add()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_mul()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                Tok::Percent => BinOp::Mod,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_unary()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Tok::Minus | Tok::Plus | Tok::Bang | Tok::Typeof => {
                self.enter_depth()?;
                let op = match self.bump() {
                    Tok::Minus => UnOp::Neg,
                    Tok::Plus => UnOp::Pos,
                    Tok::Bang => UnOp::Not,
                    Tok::Typeof => UnOp::Typeof,
                    _ => unreachable!(),
                };
                let res = self.parse_unary();
                self.depth -= 1;
                Ok(Expr::Unary {
                    op,
                    expr: Box::new(res?),
                })
            }
            Tok::PlusPlus => {
                self.bump();
                Ok(Expr::Update {
                    target: Box::new(self.parse_postfix()?),
                    inc: true,
                    prefix: true,
                })
            }
            Tok::MinusMinus => {
                self.bump();
                Ok(Expr::Update {
                    target: Box::new(self.parse_postfix()?),
                    inc: false,
                    prefix: true,
                })
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.eat(&Tok::Dot) {
                let prop = self.expect_ident()?;
                expr = Expr::Member {
                    object: Box::new(expr),
                    prop,
                };
            } else if self.eat(&Tok::LBracket) {
                let index = self.parse_expr()?;
                self.expect(&Tok::RBracket)?;
                expr = Expr::Index {
                    object: Box::new(expr),
                    index: Box::new(index),
                };
            } else if self.eat(&Tok::LParen) {
                let mut args = Vec::new();
                while *self.peek() != Tok::RParen {
                    args.push(self.parse_expr()?);
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                self.expect(&Tok::RParen)?;
                expr = Expr::Call {
                    callee: Box::new(expr),
                    args,
                };
            } else if self.eat(&Tok::PlusPlus) {
                expr = Expr::Update {
                    target: Box::new(expr),
                    inc: true,
                    prefix: false,
                };
            } else if self.eat(&Tok::MinusMinus) {
                expr = Expr::Update {
                    target: Box::new(expr),
                    inc: false,
                    prefix: false,
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.bump() {
            Tok::Undefined => Ok(Expr::Lit(Lit::Undefined)),
            Tok::Null => Ok(Expr::Lit(Lit::Null)),
            Tok::True => Ok(Expr::Lit(Lit::Bool(true))),
            Tok::False => Ok(Expr::Lit(Lit::Bool(false))),
            Tok::Number(n) => Ok(Expr::Lit(Lit::Number(n))),
            Tok::Str(s) => Ok(Expr::Lit(Lit::Str(s))),
            Tok::Ident(s) => Ok(Expr::Ident(s)),
            Tok::LParen => {
                let e = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok(e)
            }
            Tok::LBracket => {
                let mut items = Vec::new();
                while *self.peek() != Tok::RBracket {
                    items.push(self.parse_expr()?);
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                self.expect(&Tok::RBracket)?;
                Ok(Expr::Array(items))
            }
            Tok::LBrace => {
                let mut entries = Vec::new();
                while *self.peek() != Tok::RBrace {
                    let key = match self.bump() {
                        Tok::Ident(k) | Tok::Str(k) => k,
                        Tok::Number(n) => format_number(n),
                        other => return Err(format!("invalid object key {other:?}")),
                    };
                    self.expect(&Tok::Colon)?;
                    let val = self.parse_expr()?;
                    entries.push((key, val));
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                self.expect(&Tok::RBrace)?;
                Ok(Expr::Object(entries))
            }
            Tok::Function => {
                // Optional function expression name ignored in anonymous binding.
                if matches!(self.peek(), Tok::Ident(_)) {
                    let _ = self.bump();
                }
                let params = self.parse_param_list()?;
                let body = self.parse_block_stmts()?;
                Ok(Expr::Function { params, body })
            }
            other => Err(format!("unexpected token {other:?}")),
        }
    }
}

// ---------------------------------------------------------------------------
// Evaluator & Runtime Values
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum JsVal {
    Undefined,
    Null,
    Bool(bool),
    Number(f64),
    Str(String),
    Array(Rc<RefCell<Vec<JsVal>>>),
    Object(Rc<RefCell<BTreeMap<String, JsVal>>>),
    Func(Rc<JsFunc>),
    Native(&'static str),
}

struct JsFunc {
    params: Vec<String>,
    body: Vec<Stmt>,
    env: EnvRef,
}

type EnvRef = Rc<RefCell<Env>>;

struct Env {
    parent: Option<EnvRef>,
    vars: BTreeMap<String, (JsVal, bool)>,
}

impl Env {
    fn new(parent: Option<EnvRef>) -> EnvRef {
        Rc::new(RefCell::new(Self {
            parent,
            vars: BTreeMap::new(),
        }))
    }

    fn define(env: &EnvRef, name: String, val: JsVal, is_const: bool) {
        env.borrow_mut().vars.insert(name, (val, is_const));
    }

    fn get(env: &EnvRef, name: &str) -> Result<JsVal, String> {
        let cur = env.borrow();
        if let Some((v, _)) = cur.vars.get(name) {
            return Ok(v.clone());
        }
        if let Some(p) = &cur.parent {
            let p = Rc::clone(p);
            drop(cur);
            return Self::get(&p, name);
        }
        Err(format!("ReferenceError: {name} is not defined"))
    }

    fn set(env: &EnvRef, name: &str, val: JsVal) -> Result<(), String> {
        let mut cur = env.borrow_mut();
        if let Some((slot, is_const)) = cur.vars.get_mut(name) {
            if *is_const {
                return Err(format!("TypeError: assignment to constant `{name}`"));
            }
            *slot = val;
            return Ok(());
        }
        if let Some(p) = &cur.parent {
            let p = Rc::clone(p);
            drop(cur);
            return Self::set(&p, name, val);
        }
        // Implicit global assignment for non-strict ergonomics.
        cur.vars.insert(name.to_owned(), (val, false));
        Ok(())
    }
}

fn format_number(n: f64) -> String {
    if n.is_nan() {
        return "NaN".to_owned();
    }
    if n.is_infinite() {
        return if n.is_sign_positive() {
            "Infinity".to_owned()
        } else {
            "-Infinity".to_owned()
        };
    }
    if n == 0.0 {
        return "0".to_owned();
    }
    if n.fract() == 0.0 && n.abs() < 1e15 {
        format!("{}", n as i64)
    } else {
        format!("{n}")
    }
}

impl JsVal {
    fn is_truthy(&self) -> bool {
        match self {
            Self::Undefined | Self::Null => false,
            Self::Bool(b) => *b,
            Self::Number(n) => *n != 0.0 && !n.is_nan(),
            Self::Str(s) => !s.is_empty(),
            _ => true,
        }
    }

    fn to_number(&self) -> f64 {
        match self {
            Self::Undefined => f64::NAN,
            Self::Null => 0.0,
            Self::Bool(b) => {
                if *b {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Number(n) => *n,
            Self::Str(s) => {
                let t = s.trim();
                if t.is_empty() {
                    0.0
                } else {
                    t.parse().unwrap_or(f64::NAN)
                }
            }
            _ => f64::NAN,
        }
    }

    fn to_js_string(&self) -> String {
        match self {
            Self::Undefined => "undefined".to_owned(),
            Self::Null => "null".to_owned(),
            Self::Bool(b) => b.to_string(),
            Self::Number(n) => format_number(*n),
            Self::Str(s) => s.clone(),
            Self::Array(arr) => arr
                .borrow()
                .iter()
                .map(Self::to_array_elem_string)
                .collect::<Vec<_>>()
                .join(","),
            Self::Object(_) => "[object Object]".to_owned(),
            Self::Func(_) | Self::Native(_) => "[Function]".to_owned(),
        }
    }

    fn to_array_elem_string(&self) -> String {
        match self {
            Self::Undefined | Self::Null => String::new(),
            other => other.to_js_string(),
        }
    }

    fn to_json(&self) -> String {
        match self {
            Self::Undefined | Self::Null => "null".to_owned(),
            Self::Bool(b) => b.to_string(),
            Self::Number(n) => {
                if n.is_finite() {
                    format_number(*n)
                } else {
                    "null".to_owned()
                }
            }
            Self::Str(s) => {
                let mut out = String::from("\"");
                for ch in s.chars() {
                    match ch {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        c => out.push(c),
                    }
                }
                out.push('"');
                out
            }
            Self::Array(arr) => {
                let parts: Vec<String> = arr.borrow().iter().map(Self::to_json).collect();
                format!("[{}]", parts.join(","))
            }
            Self::Object(map) => {
                let parts: Vec<String> = map
                    .borrow()
                    .iter()
                    .filter(|(_, v)| {
                        !matches!(v, Self::Undefined | Self::Func(_) | Self::Native(_))
                    })
                    .map(|(k, v)| format!("{}:{}", Self::Str(k.clone()).to_json(), v.to_json()))
                    .collect();
                format!("{{{}}}", parts.join(","))
            }
            Self::Func(_) | Self::Native(_) => "null".to_owned(),
        }
    }

    fn strict_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Undefined, Self::Undefined) | (Self::Null, Self::Null) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Number(a), Self::Number(b)) => a == b,
            (Self::Str(a), Self::Str(b)) => a == b,
            (Self::Array(a), Self::Array(b)) => Rc::ptr_eq(a, b),
            (Self::Object(a), Self::Object(b)) => Rc::ptr_eq(a, b),
            (Self::Func(a), Self::Func(b)) => Rc::ptr_eq(a, b),
            _ => false,
        }
    }

    fn loose_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Undefined) | (Self::Undefined, Self::Null) => true,
            (Self::Null | Self::Undefined, _) | (_, Self::Null | Self::Undefined) => false,
            (Self::Number(_), Self::Str(_)) | (Self::Str(_), Self::Number(_)) => {
                self.to_number() == other.to_number()
            }
            (Self::Bool(_), _) | (_, Self::Bool(_)) => self.to_number() == other.to_number(),
            _ => self.strict_eq(other),
        }
    }

    fn typeof_str(&self) -> &'static str {
        match self {
            Self::Undefined => "undefined",
            Self::Null | Self::Array(_) | Self::Object(_) => "object",
            Self::Bool(_) => "boolean",
            Self::Number(_) => "number",
            Self::Str(_) => "string",
            Self::Func(_) | Self::Native(_) => "function",
        }
    }
}

enum Flow {
    Normal(JsVal),
    Return(JsVal),
    Break,
    Continue,
    Throw(JsVal),
}

struct Interpreter {
    global: EnvRef,
    call_depth: usize,
}

impl Interpreter {
    fn new() -> Self {
        let global = Env::new(None);

        let mut console = BTreeMap::new();
        console.insert("log".to_owned(), JsVal::Native("console.log"));
        Env::define(
            &global,
            "console".to_owned(),
            JsVal::Object(Rc::new(RefCell::new(console))),
            true,
        );

        let mut ipc = BTreeMap::new();
        ipc.insert("send".to_owned(), JsVal::Native("ipc.send"));
        ipc.insert("recv".to_owned(), JsVal::Native("ipc.recv"));
        Env::define(
            &global,
            "ipc".to_owned(),
            JsVal::Object(Rc::new(RefCell::new(ipc))),
            true,
        );

        let mut math = BTreeMap::new();
        for name in ["floor", "ceil", "abs", "sqrt", "min", "max"] {
            let id = match name {
                "floor" => "Math.floor",
                "ceil" => "Math.ceil",
                "abs" => "Math.abs",
                "sqrt" => "Math.sqrt",
                "min" => "Math.min",
                "max" => "Math.max",
                _ => unreachable!(),
            };
            math.insert(name.to_owned(), JsVal::Native(id));
        }
        Env::define(
            &global,
            "Math".to_owned(),
            JsVal::Object(Rc::new(RefCell::new(math))),
            true,
        );

        let mut obj = BTreeMap::new();
        obj.insert("keys".to_owned(), JsVal::Native("Object.keys"));
        Env::define(
            &global,
            "Object".to_owned(),
            JsVal::Object(Rc::new(RefCell::new(obj))),
            true,
        );

        let mut json = BTreeMap::new();
        json.insert("stringify".to_owned(), JsVal::Native("JSON.stringify"));
        Env::define(
            &global,
            "JSON".to_owned(),
            JsVal::Object(Rc::new(RefCell::new(json))),
            true,
        );

        Env::define(
            &global,
            "parseInt".to_owned(),
            JsVal::Native("parseInt"),
            true,
        );

        Self {
            global,
            call_depth: 0,
        }
    }

    fn eval(&mut self, src: &str) -> Result<JsVal, String> {
        let toks = tokenize(src)?;
        let mut parser = Parser::new(toks);
        let stmts = parser.parse_program()?;
        let env = Rc::clone(&self.global);
        match self.exec_stmts(&stmts, &env)? {
            Flow::Normal(v) | Flow::Return(v) => Ok(v),
            Flow::Throw(v) => Err(v.to_js_string()),
            Flow::Break | Flow::Continue => Err("SyntaxError: illegal break/continue".to_owned()),
        }
    }

    fn exec_stmts(&mut self, stmts: &[Stmt], env: &EnvRef) -> Result<Flow, String> {
        let mut last = JsVal::Undefined;
        for s in stmts {
            match self.exec_stmt(s, env)? {
                Flow::Normal(v) => last = v,
                other => return Ok(other),
            }
        }
        Ok(Flow::Normal(last))
    }

    fn exec_stmt(&mut self, stmt: &Stmt, env: &EnvRef) -> Result<Flow, String> {
        match stmt {
            Stmt::VarDecl {
                name,
                init,
                is_const,
            } => {
                let val = match init {
                    Some(e) => match self.eval_expr(e, env)? {
                        Flow::Normal(v) => v,
                        other => return Ok(other),
                    },
                    None => JsVal::Undefined,
                };
                Env::define(env, name.clone(), val, *is_const);
                Ok(Flow::Normal(JsVal::Undefined))
            }
            Stmt::Block(stmts) => {
                let inner = Env::new(Some(Rc::clone(env)));
                self.exec_stmts(stmts, &inner)
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let c = match self.eval_expr(cond, env)? {
                    Flow::Normal(v) => v,
                    other => return Ok(other),
                };
                if c.is_truthy() {
                    self.exec_stmt(then_branch, env)
                } else if let Some(eb) = else_branch {
                    self.exec_stmt(eb, env)
                } else {
                    Ok(Flow::Normal(JsVal::Undefined))
                }
            }
            Stmt::While { cond, body } => {
                let mut last = JsVal::Undefined;
                loop {
                    let c = match self.eval_expr(cond, env)? {
                        Flow::Normal(v) => v,
                        other => return Ok(other),
                    };
                    if !c.is_truthy() {
                        break;
                    }
                    match self.exec_stmt(body, env)? {
                        Flow::Normal(v) => last = v,
                        Flow::Continue => continue,
                        Flow::Break => break,
                        other => return Ok(other),
                    }
                }
                Ok(Flow::Normal(last))
            }
            Stmt::For {
                init,
                cond,
                step,
                body,
            } => {
                let loop_env = Env::new(Some(Rc::clone(env)));
                if let Some(init_stmt) = init {
                    match self.exec_stmt(init_stmt, &loop_env)? {
                        Flow::Normal(_) => {}
                        other => return Ok(other),
                    }
                }
                let mut last = JsVal::Undefined;
                loop {
                    if let Some(c_expr) = cond {
                        let c = match self.eval_expr(c_expr, &loop_env)? {
                            Flow::Normal(v) => v,
                            other => return Ok(other),
                        };
                        if !c.is_truthy() {
                            break;
                        }
                    }
                    match self.exec_stmt(body, &loop_env)? {
                        Flow::Normal(v) => last = v,
                        Flow::Continue => {}
                        Flow::Break => break,
                        other => return Ok(other),
                    }
                    if let Some(s_expr) = step {
                        match self.eval_expr(s_expr, &loop_env)? {
                            Flow::Normal(_) => {}
                            other => return Ok(other),
                        }
                    }
                }
                Ok(Flow::Normal(last))
            }
            Stmt::FuncDecl { name, params, body } => {
                let f = JsVal::Func(Rc::new(JsFunc {
                    params: params.clone(),
                    body: body.clone(),
                    env: Rc::clone(env),
                }));
                Env::define(env, name.clone(), f, false);
                Ok(Flow::Normal(JsVal::Undefined))
            }
            Stmt::Return(expr) => {
                let v = match expr {
                    Some(e) => match self.eval_expr(e, env)? {
                        Flow::Normal(v) => v,
                        other => return Ok(other),
                    },
                    None => JsVal::Undefined,
                };
                Ok(Flow::Return(v))
            }
            Stmt::Break => Ok(Flow::Break),
            Stmt::Continue => Ok(Flow::Continue),
            Stmt::Throw(expr) => match self.eval_expr(expr, env)? {
                Flow::Normal(v) => Ok(Flow::Throw(v)),
                other => Ok(other),
            },
            Stmt::TryCatch {
                try_body,
                catch_param,
                catch_body,
            } => {
                let try_env = Env::new(Some(Rc::clone(env)));
                match self.exec_stmts(try_body, &try_env) {
                    Ok(Flow::Throw(thrown)) => {
                        let catch_env = Env::new(Some(Rc::clone(env)));
                        if let Some(param) = catch_param {
                            Env::define(&catch_env, param.clone(), thrown, false);
                        }
                        self.exec_stmts(catch_body, &catch_env)
                    }
                    Err(msg) => {
                        let catch_env = Env::new(Some(Rc::clone(env)));
                        if let Some(param) = catch_param {
                            Env::define(&catch_env, param.clone(), JsVal::Str(msg), false);
                        }
                        self.exec_stmts(catch_body, &catch_env)
                    }
                    other => other,
                }
            }
            Stmt::Expr(expr) => self.eval_expr(expr, env),
        }
    }

    fn eval_expr(&mut self, expr: &Expr, env: &EnvRef) -> Result<Flow, String> {
        match expr {
            Expr::Lit(l) => Ok(Flow::Normal(match l {
                Lit::Undefined => JsVal::Undefined,
                Lit::Null => JsVal::Null,
                Lit::Bool(b) => JsVal::Bool(*b),
                Lit::Number(n) => JsVal::Number(*n),
                Lit::Str(s) => JsVal::Str(s.clone()),
            })),
            Expr::Ident(name) => Ok(Flow::Normal(Env::get(env, name)?)),
            Expr::Array(items) => {
                let mut vals = Vec::with_capacity(items.len());
                for item in items {
                    match self.eval_expr(item, env)? {
                        Flow::Normal(v) => vals.push(v),
                        other => return Ok(other),
                    }
                }
                Ok(Flow::Normal(JsVal::Array(Rc::new(RefCell::new(vals)))))
            }
            Expr::Object(entries) => {
                let mut map = BTreeMap::new();
                for (k, v_expr) in entries {
                    match self.eval_expr(v_expr, env)? {
                        Flow::Normal(v) => {
                            map.insert(k.clone(), v);
                        }
                        other => return Ok(other),
                    }
                }
                Ok(Flow::Normal(JsVal::Object(Rc::new(RefCell::new(map)))))
            }
            Expr::Function { params, body } => Ok(Flow::Normal(JsVal::Func(Rc::new(JsFunc {
                params: params.clone(),
                body: body.clone(),
                env: Rc::clone(env),
            })))),
            Expr::Unary { op, expr } => {
                if matches!(op, UnOp::Typeof)
                    && let Expr::Ident(name) = expr.as_ref()
                {
                    let res = match Env::get(env, name) {
                        Ok(v) => v.typeof_str(),
                        Err(_) => "undefined",
                    };
                    return Ok(Flow::Normal(JsVal::Str(res.to_owned())));
                }
                let val = match self.eval_expr(expr, env)? {
                    Flow::Normal(v) => v,
                    other => return Ok(other),
                };
                let out = match op {
                    UnOp::Neg => JsVal::Number(-val.to_number()),
                    UnOp::Pos => JsVal::Number(val.to_number()),
                    UnOp::Not => JsVal::Bool(!val.is_truthy()),
                    UnOp::Typeof => JsVal::Str(val.typeof_str().to_owned()),
                };
                Ok(Flow::Normal(out))
            }
            Expr::Binary { op, lhs, rhs } => {
                let lv = match self.eval_expr(lhs, env)? {
                    Flow::Normal(v) => v,
                    other => return Ok(other),
                };
                match op {
                    BinOp::And => {
                        if !lv.is_truthy() {
                            return Ok(Flow::Normal(lv));
                        }
                        return self.eval_expr(rhs, env);
                    }
                    BinOp::Or => {
                        if lv.is_truthy() {
                            return Ok(Flow::Normal(lv));
                        }
                        return self.eval_expr(rhs, env);
                    }
                    _ => {}
                }
                let rv = match self.eval_expr(rhs, env)? {
                    Flow::Normal(v) => v,
                    other => return Ok(other),
                };
                let out = match op {
                    BinOp::Add => match (&lv, &rv) {
                        (JsVal::Str(_), _) | (_, JsVal::Str(_)) => {
                            JsVal::Str(format!("{}{}", lv.to_js_string(), rv.to_js_string()))
                        }
                        _ => JsVal::Number(lv.to_number() + rv.to_number()),
                    },
                    BinOp::Sub => JsVal::Number(lv.to_number() - rv.to_number()),
                    BinOp::Mul => JsVal::Number(lv.to_number() * rv.to_number()),
                    BinOp::Div => JsVal::Number(lv.to_number() / rv.to_number()),
                    BinOp::Mod => JsVal::Number(lv.to_number() % rv.to_number()),
                    BinOp::StrictEq => JsVal::Bool(lv.strict_eq(&rv)),
                    BinOp::StrictNe => JsVal::Bool(!lv.strict_eq(&rv)),
                    BinOp::Eq => JsVal::Bool(lv.loose_eq(&rv)),
                    BinOp::Ne => JsVal::Bool(!lv.loose_eq(&rv)),
                    BinOp::Lt => JsVal::Bool(compare_lt(&lv, &rv)),
                    BinOp::Gt => JsVal::Bool(compare_lt(&rv, &lv)),
                    BinOp::Le => JsVal::Bool(compare_le(&lv, &rv)),
                    BinOp::Ge => JsVal::Bool(compare_le(&rv, &lv)),
                    BinOp::And | BinOp::Or => unreachable!(),
                };
                Ok(Flow::Normal(out))
            }
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                let c = match self.eval_expr(cond, env)? {
                    Flow::Normal(v) => v,
                    other => return Ok(other),
                };
                if c.is_truthy() {
                    self.eval_expr(then_expr, env)
                } else {
                    self.eval_expr(else_expr, env)
                }
            }
            Expr::Assign { target, op, value } => {
                // Evaluate LHS reference once before RHS (ECMAScript evaluation order)
                // and propagate any `Flow::Throw` without clobbering the thrown value.
                let resolved = match self.resolve_target(target, env)? {
                    Ok(t) => t,
                    Err(flow) => return Ok(flow),
                };
                let cur = if matches!(op, AssignOp::Set) {
                    None
                } else {
                    Some(Self::read_target(&resolved, env)?)
                };
                let rv = match self.eval_expr(value, env)? {
                    Flow::Normal(v) => v,
                    other => return Ok(other),
                };
                let new_val = match op {
                    AssignOp::Set => rv,
                    AssignOp::Add => {
                        let cur = cur.expect("read above");
                        match (&cur, &rv) {
                            (JsVal::Str(_), _) | (_, JsVal::Str(_)) => {
                                JsVal::Str(format!("{}{}", cur.to_js_string(), rv.to_js_string()))
                            }
                            _ => JsVal::Number(cur.to_number() + rv.to_number()),
                        }
                    }
                    AssignOp::Sub => {
                        JsVal::Number(cur.expect("read above").to_number() - rv.to_number())
                    }
                    AssignOp::Mul => {
                        JsVal::Number(cur.expect("read above").to_number() * rv.to_number())
                    }
                    AssignOp::Div => {
                        JsVal::Number(cur.expect("read above").to_number() / rv.to_number())
                    }
                };
                Self::write_target(&resolved, new_val.clone(), env)?;
                Ok(Flow::Normal(new_val))
            }
            Expr::Update {
                target,
                inc,
                prefix,
            } => {
                let resolved = match self.resolve_target(target, env)? {
                    Ok(t) => t,
                    Err(flow) => return Ok(flow),
                };
                let old = Self::read_target(&resolved, env)?.to_number();
                let next = if *inc { old + 1.0 } else { old - 1.0 };
                Self::write_target(&resolved, JsVal::Number(next), env)?;
                Ok(Flow::Normal(JsVal::Number(if *prefix {
                    next
                } else {
                    old
                })))
            }
            Expr::Member { object, prop } => {
                let obj = match self.eval_expr(object, env)? {
                    Flow::Normal(v) => v,
                    other => return Ok(other),
                };
                Ok(Flow::Normal(get_property(&obj, prop)?))
            }
            Expr::Index { object, index } => {
                let obj = match self.eval_expr(object, env)? {
                    Flow::Normal(v) => v,
                    other => return Ok(other),
                };
                let idx = match self.eval_expr(index, env)? {
                    Flow::Normal(v) => v,
                    other => return Ok(other),
                };
                Ok(Flow::Normal(get_index(&obj, &idx)?))
            }
            Expr::Call { callee, args } => {
                let mut eval_args = Vec::with_capacity(args.len());
                for a in args {
                    match self.eval_expr(a, env)? {
                        Flow::Normal(v) => eval_args.push(v),
                        other => return Ok(other),
                    }
                }
                // Method dispatch on arrays/strings/objects.
                if let Expr::Member { object, prop } = callee.as_ref() {
                    let recv = match self.eval_expr(object, env)? {
                        Flow::Normal(v) => v,
                        other => return Ok(other),
                    };
                    if let Some(res) = self.call_method(&recv, prop, &eval_args)? {
                        return Ok(res);
                    }
                    let func = get_property(&recv, prop)?;
                    return self.invoke(&func, &eval_args);
                }
                let func = match self.eval_expr(callee, env)? {
                    Flow::Normal(v) => v,
                    other => return Ok(other),
                };
                self.invoke(&func, &eval_args)
            }
        }
    }

    fn resolve_target(
        &mut self,
        target: &Expr,
        env: &EnvRef,
    ) -> Result<Result<ResolvedTarget, Flow>, String> {
        match target {
            Expr::Ident(name) => Ok(Ok(ResolvedTarget::Ident(name.clone()))),
            Expr::Member { object, prop } => {
                let obj = match self.eval_expr(object, env)? {
                    Flow::Normal(v) => v,
                    other => return Ok(Err(other)),
                };
                Ok(Ok(ResolvedTarget::Member {
                    obj,
                    prop: prop.clone(),
                }))
            }
            Expr::Index { object, index } => {
                let obj = match self.eval_expr(object, env)? {
                    Flow::Normal(v) => v,
                    other => return Ok(Err(other)),
                };
                let idx = match self.eval_expr(index, env)? {
                    Flow::Normal(v) => v,
                    other => return Ok(Err(other)),
                };
                Ok(Ok(ResolvedTarget::Index { obj, idx }))
            }
            _ => Err("SyntaxError: invalid assignment target".to_owned()),
        }
    }

    fn read_target(target: &ResolvedTarget, env: &EnvRef) -> Result<JsVal, String> {
        match target {
            ResolvedTarget::Ident(name) => Env::get(env, name),
            ResolvedTarget::Member { obj, prop } => get_property(obj, prop),
            ResolvedTarget::Index { obj, idx } => get_index(obj, idx),
        }
    }

    fn write_target(target: &ResolvedTarget, val: JsVal, env: &EnvRef) -> Result<(), String> {
        match target {
            ResolvedTarget::Ident(name) => Env::set(env, name, val),
            ResolvedTarget::Member { obj, prop } => {
                if let JsVal::Object(map) = obj {
                    map.borrow_mut().insert(prop.clone(), val);
                    Ok(())
                } else {
                    Err("TypeError: cannot set property on non-object".to_owned())
                }
            }
            ResolvedTarget::Index { obj, idx } => match obj {
                JsVal::Array(arr) => {
                    if let Some(i) = to_array_index(idx) {
                        let mut v = arr.borrow_mut();
                        if i >= v.len() {
                            let add = (i + 1) - v.len();
                            v.try_reserve(add)
                                .map_err(|_| "RangeError: invalid array length".to_owned())?;
                            v.resize(i + 1, JsVal::Undefined);
                        }
                        v[i] = val;
                    }
                    Ok(())
                }
                JsVal::Object(map) => {
                    map.borrow_mut().insert(idx.to_js_string(), val);
                    Ok(())
                }
                _ => Err("TypeError: cannot index non-object".to_owned()),
            },
        }
    }

    fn call_method(
        &mut self,
        recv: &JsVal,
        method: &str,
        args: &[JsVal],
    ) -> Result<Option<Flow>, String> {
        match recv {
            JsVal::Array(arr) => match method {
                "push" => {
                    let mut v = arr.borrow_mut();
                    for a in args {
                        v.push(a.clone());
                    }
                    Ok(Some(Flow::Normal(JsVal::Number(v.len() as f64))))
                }
                "pop" => {
                    let popped = arr.borrow_mut().pop().unwrap_or(JsVal::Undefined);
                    Ok(Some(Flow::Normal(popped)))
                }
                "join" => {
                    let sep = match args.first() {
                        None | Some(JsVal::Undefined) => ",".to_owned(),
                        Some(v) => v.to_js_string(),
                    };
                    let joined = arr
                        .borrow()
                        .iter()
                        .map(JsVal::to_array_elem_string)
                        .collect::<Vec<_>>()
                        .join(&sep);
                    Ok(Some(Flow::Normal(JsVal::Str(joined))))
                }
                "map" => {
                    let cb = args
                        .first()
                        .ok_or_else(|| "TypeError: map requires callback".to_owned())?;
                    let items = arr.borrow().clone();
                    let mut out = Vec::with_capacity(items.len());
                    for (i, item) in items.into_iter().enumerate() {
                        match self.invoke(cb, &[item, JsVal::Number(i as f64)])? {
                            Flow::Normal(v) => out.push(v),
                            other => return Ok(Some(other)),
                        }
                    }
                    Ok(Some(Flow::Normal(JsVal::Array(Rc::new(RefCell::new(out))))))
                }
                "filter" => {
                    let cb = args
                        .first()
                        .ok_or_else(|| "TypeError: filter requires callback".to_owned())?;
                    let items = arr.borrow().clone();
                    let mut out = Vec::new();
                    for (i, item) in items.into_iter().enumerate() {
                        match self.invoke(cb, &[item.clone(), JsVal::Number(i as f64)])? {
                            Flow::Normal(v) if v.is_truthy() => out.push(item),
                            Flow::Normal(_) => {}
                            other => return Ok(Some(other)),
                        }
                    }
                    Ok(Some(Flow::Normal(JsVal::Array(Rc::new(RefCell::new(out))))))
                }
                _ => Ok(None),
            },
            JsVal::Str(s) => match method {
                "slice" => {
                    let chars: Vec<char> = s.chars().collect();
                    let len = chars.len() as isize;
                    let start = match args.first() {
                        None | Some(JsVal::Undefined) => 0,
                        Some(v) => v.to_number() as isize,
                    };
                    let end = match args.get(1) {
                        None | Some(JsVal::Undefined) => len,
                        Some(v) => v.to_number() as isize,
                    };
                    let norm = |idx: isize| -> usize {
                        if idx < 0 {
                            (len + idx).max(0) as usize
                        } else {
                            idx.min(len) as usize
                        }
                    };
                    let a = norm(start);
                    let b = norm(end);
                    let res: String = if a < b {
                        chars[a..b].iter().collect()
                    } else {
                        String::new()
                    };
                    Ok(Some(Flow::Normal(JsVal::Str(res))))
                }
                "indexOf" => {
                    let pat = args
                        .first()
                        .map_or_else(|| "undefined".to_owned(), JsVal::to_js_string);
                    let chars: Vec<char> = s.chars().collect();
                    let pat_chars: Vec<char> = pat.chars().collect();
                    let from_raw = args.get(1).map_or(0.0, JsVal::to_number);
                    let start = if from_raw.is_nan() || from_raw <= 0.0 {
                        0usize
                    } else if from_raw >= chars.len() as f64 {
                        chars.len()
                    } else {
                        from_raw as usize
                    };
                    let pos = if pat_chars.is_empty() {
                        Some(start)
                    } else if start + pat_chars.len() <= chars.len() {
                        (start..=chars.len() - pat_chars.len())
                            .find(|&i| chars[i..i + pat_chars.len()] == pat_chars[..])
                    } else {
                        None
                    };
                    Ok(Some(Flow::Normal(JsVal::Number(
                        pos.map_or(-1.0, |i| i as f64),
                    ))))
                }
                "toUpperCase" => Ok(Some(Flow::Normal(JsVal::Str(s.to_uppercase())))),
                "toLowerCase" => Ok(Some(Flow::Normal(JsVal::Str(s.to_lowercase())))),
                _ => Ok(None),
            },
            _ => Ok(None),
        }
    }

    fn invoke(&mut self, func: &JsVal, args: &[JsVal]) -> Result<Flow, String> {
        match func {
            JsVal::Func(f) => {
                if self.call_depth >= MAX_CALL_DEPTH {
                    return Err("RangeError: maximum call stack size exceeded".to_owned());
                }
                self.call_depth += 1;
                let call_env = Env::new(Some(Rc::clone(&f.env)));
                for (i, param) in f.params.iter().enumerate() {
                    let val = args.get(i).cloned().unwrap_or(JsVal::Undefined);
                    Env::define(&call_env, param.clone(), val, false);
                }
                let exec_res = self.exec_stmts(&f.body, &call_env);
                self.call_depth -= 1;
                match exec_res? {
                    Flow::Return(v) => Ok(Flow::Normal(v)),
                    Flow::Normal(_) => Ok(Flow::Normal(JsVal::Undefined)),
                    Flow::Throw(v) => Ok(Flow::Throw(v)),
                    Flow::Break | Flow::Continue => {
                        Err("SyntaxError: illegal break/continue in function".to_owned())
                    }
                }
            }
            JsVal::Native(name) => Ok(Flow::Normal(call_native(name, args)?)),
            _ => Err(format!(
                "TypeError: {} is not a function",
                func.to_js_string()
            )),
        }
    }
}

fn call_native(name: &str, args: &[JsVal]) -> Result<JsVal, String> {
    match name {
        "console.log" => {
            let line = args
                .iter()
                .map(JsVal::to_js_string)
                .collect::<Vec<_>>()
                .join(" ");
            host_log(&line);
            Ok(JsVal::Undefined)
        }
        "ipc.send" => {
            let handle = args.first().map_or(0.0, JsVal::to_number) as i32;
            let msg = args.get(1).map_or_else(String::new, JsVal::to_js_string);
            let rc = host_ipc_send(handle, msg.as_bytes());
            Ok(JsVal::Number(rc as f64))
        }
        "ipc.recv" => {
            let handle = args.first().map_or(0.0, JsVal::to_number) as i32;
            let mut buf = vec![0u8; 4096];
            let n = host_ipc_recv(handle, &mut buf);
            if n < 0 {
                return Ok(JsVal::Null);
            }
            let s = String::from_utf8_lossy(&buf[..n as usize]).into_owned();
            Ok(JsVal::Str(s))
        }
        "Math.floor" => Ok(JsVal::Number(
            args.first().map_or(f64::NAN, JsVal::to_number).floor(),
        )),
        "Math.ceil" => Ok(JsVal::Number(
            args.first().map_or(f64::NAN, JsVal::to_number).ceil(),
        )),
        "Math.abs" => Ok(JsVal::Number(
            args.first().map_or(f64::NAN, JsVal::to_number).abs(),
        )),
        "Math.sqrt" => Ok(JsVal::Number(
            args.first().map_or(f64::NAN, JsVal::to_number).sqrt(),
        )),
        "Math.min" => {
            let mut acc = f64::INFINITY;
            for a in args {
                let n = a.to_number();
                if n.is_nan() {
                    return Ok(JsVal::Number(f64::NAN));
                }
                if n < acc || (n == 0.0 && acc == 0.0 && n.is_sign_negative()) {
                    acc = n;
                }
            }
            Ok(JsVal::Number(acc))
        }
        "Math.max" => {
            let mut acc = f64::NEG_INFINITY;
            for a in args {
                let n = a.to_number();
                if n.is_nan() {
                    return Ok(JsVal::Number(f64::NAN));
                }
                if n > acc || (n == 0.0 && acc == 0.0 && n.is_sign_positive()) {
                    acc = n;
                }
            }
            Ok(JsVal::Number(acc))
        }
        "Object.keys" => {
            let mut keys = Vec::new();
            if let Some(JsVal::Object(map)) = args.first() {
                for k in map.borrow().keys() {
                    keys.push(JsVal::Str(k.clone()));
                }
            }
            Ok(JsVal::Array(Rc::new(RefCell::new(keys))))
        }
        "JSON.stringify" => {
            let val = args.first().cloned().unwrap_or(JsVal::Undefined);
            Ok(JsVal::Str(val.to_json()))
        }
        "parseInt" => {
            let s = args.first().map_or_else(String::new, JsVal::to_js_string);
            let radix_arg = args.get(1).map_or(0.0, JsVal::to_number);
            Ok(JsVal::Number(js_parse_int(&s, radix_arg)))
        }
        _ => Err(format!("unknown native `{name}`")),
    }
}

fn get_property(obj: &JsVal, prop: &str) -> Result<JsVal, String> {
    match obj {
        JsVal::Object(map) => Ok(map.borrow().get(prop).cloned().unwrap_or(JsVal::Undefined)),
        JsVal::Array(arr) if prop == "length" => Ok(JsVal::Number(arr.borrow().len() as f64)),
        JsVal::Str(s) if prop == "length" => Ok(JsVal::Number(s.chars().count() as f64)),
        JsVal::Null | JsVal::Undefined => Err(format!(
            "TypeError: cannot read property `{prop}` of {}",
            obj.to_js_string()
        )),
        _ => Ok(JsVal::Undefined),
    }
}

enum ResolvedTarget {
    Ident(String),
    Member { obj: JsVal, prop: String },
    Index { obj: JsVal, idx: JsVal },
}

fn to_array_index(idx: &JsVal) -> Option<usize> {
    let n = idx.to_number();
    // ECMAScript array indices are strictly `< 2^32 - 1` (`u32::MAX`), which
    // also guarantees `i + 1` never overflows `usize` on `wasm32`.
    if n.is_finite() && n >= 0.0 && n.fract() == 0.0 && n < f64::from(u32::MAX) {
        Some(n as usize)
    } else {
        None
    }
}

fn js_parse_int(input: &str, radix_arg: f64) -> f64 {
    let mut s = input.trim_start();
    let mut sign = 1.0_f64;
    if let Some(rest) = s.strip_prefix('-') {
        sign = -1.0;
        s = rest;
    } else if let Some(rest) = s.strip_prefix('+') {
        s = rest;
    }

    let radix_int = if radix_arg.is_finite() {
        (radix_arg.trunc() as i64) as i32
    } else {
        0
    };
    let (radix, strip_prefix) = if radix_int == 0 {
        (10u32, true)
    } else if !(2..=36).contains(&radix_int) {
        return f64::NAN;
    } else {
        (radix_int as u32, radix_int == 16)
    };

    let (radix, s) = if strip_prefix {
        if let Some(rest) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            (16u32, rest)
        } else {
            (radix, s)
        }
    } else {
        (radix, s)
    };

    let mut acc = 0.0_f64;
    let mut matched = false;
    for ch in s.chars() {
        let Some(digit) = ch.to_digit(radix) else {
            break;
        };
        acc = acc * f64::from(radix) + f64::from(digit);
        matched = true;
    }
    if matched { sign * acc } else { f64::NAN }
}

fn get_index(obj: &JsVal, idx: &JsVal) -> Result<JsVal, String> {
    match obj {
        JsVal::Array(arr) => Ok(to_array_index(idx)
            .and_then(|i| arr.borrow().get(i).cloned())
            .unwrap_or(JsVal::Undefined)),
        JsVal::Object(map) => Ok(map
            .borrow()
            .get(&idx.to_js_string())
            .cloned()
            .unwrap_or(JsVal::Undefined)),
        JsVal::Str(s) => Ok(to_array_index(idx)
            .and_then(|i| s.chars().nth(i).map(|c| JsVal::Str(c.to_string())))
            .unwrap_or(JsVal::Undefined)),
        _ => Err("TypeError: cannot index value".to_owned()),
    }
}

fn compare_lt(a: &JsVal, b: &JsVal) -> bool {
    match (a, b) {
        (JsVal::Str(x), JsVal::Str(y)) => x < y,
        _ => a.to_number() < b.to_number(),
    }
}

fn compare_le(a: &JsVal, b: &JsVal) -> bool {
    match (a, b) {
        (JsVal::Str(x), JsVal::Str(y)) => x <= y,
        _ => a.to_number() <= b.to_number(),
    }
}

#[cfg(test)]
mod ecmascript_tests {
    use super::*;

    fn eval_str(src: &str) -> String {
        let mut interp = Interpreter::new();
        interp
            .eval(src)
            .unwrap_or_else(|e| panic!("unexpected JS error for `{src}`: {e}"))
            .to_js_string()
    }

    fn eval_err(src: &str) -> String {
        let mut interp = Interpreter::new();
        interp
            .eval(src)
            .err()
            .unwrap_or_else(|| panic!("expected JS error for `{src}`"))
    }

    #[test]
    fn es_primitives_literals_and_typeof() {
        assert_eq!(eval_str("undefined"), "undefined");
        assert_eq!(eval_str("null"), "null");
        assert_eq!(eval_str("true"), "true");
        assert_eq!(eval_str("false"), "false");
        assert_eq!(eval_str("42"), "42");
        assert_eq!(eval_str("3.5"), "3.5");
        assert_eq!(eval_str("-0"), "0");
        assert_eq!(eval_str("1 / 0"), "Infinity");
        assert_eq!(eval_str("-1 / 0"), "-Infinity");
        assert_eq!(eval_str("0 / 0"), "NaN");

        assert_eq!(eval_str("typeof undefined"), "undefined");
        assert_eq!(eval_str("typeof null"), "object");
        assert_eq!(eval_str("typeof true"), "boolean");
        assert_eq!(eval_str("typeof 123"), "number");
        assert_eq!(eval_str("typeof 'abc'"), "string");
        assert_eq!(eval_str("typeof []"), "object");
        assert_eq!(eval_str("typeof {}"), "object");
        assert_eq!(eval_str("typeof (() => 1)"), "function");
        assert_eq!(eval_str("typeof parseInt"), "function");
        // ECMAScript 13.5.3: typeof on an undeclared identifier returns "undefined".
        assert_eq!(eval_str("typeof neverDeclaredIdentifier"), "undefined");
    }

    #[test]
    fn es_coercion_truthiness_and_equality() {
        // ToBoolean (ECMAScript 7.1.2)
        assert_eq!(
            eval_str(
                "JSON.stringify([!undefined, !null, !false, !0, !-0, !(0/0), !'', !'0', !'false', ![], !{}])"
            ),
            "[true,true,true,true,true,true,true,false,false,false,false]"
        );

        // ToNumber & string concatenation
        assert_eq!(eval_str("+null"), "0");
        assert_eq!(eval_str("+undefined"), "NaN");
        assert_eq!(eval_str("+true"), "1");
        assert_eq!(eval_str("+false"), "0");
        assert_eq!(eval_str("+' 42 '"), "42");
        assert_eq!(eval_str("+''"), "0");
        assert_eq!(eval_str("'a' + 1 + 2"), "a12");
        assert_eq!(eval_str("1 + 2 + 'a'"), "3a");

        // Strict equality (ECMAScript 7.2.16)
        assert_eq!(
            eval_str(
                "const a = {}; const f = () => 1; JSON.stringify([\
                    undefined === undefined, null === null, null === undefined,\
                    0 === -0, (0/0) === (0/0), (0/0) !== (0/0),\
                    '5' === 5, true === 1, a === a, ({}) === ({}), f === f\
                ])"
            ),
            "[true,true,false,true,false,true,false,false,true,false,true]"
        );

        // Abstract equality (ECMAScript 7.2.15): null/undefined only equal each other!
        assert_eq!(
            eval_str(
                "JSON.stringify([\
                    null == undefined, undefined == null,\
                    null == false, false == null, undefined == false, false == undefined,\
                    null == 0, 0 == null, null == '', undefined == 0,\
                    '5' == 5, '' == 0, true == 1, false == 0, true == '1', false == '0',\
                    (0/0) == (0/0), (0/0) != (0/0)\
                ])"
            ),
            "[true,true,false,false,false,false,false,false,false,false,true,true,true,true,true,true,false,true]"
        );
    }

    #[test]
    fn es_operators_precedence_short_circuit_and_updates() {
        assert_eq!(eval_str("2 + 3 * 4"), "14");
        assert_eq!(eval_str("(2 + 3) * 4"), "20");
        assert_eq!(eval_str("17 % 5"), "2");
        assert_eq!(eval_str("-17 % 5"), "-2");

        // Relational comparisons including NaN and lexicographic strings.
        assert_eq!(
            eval_str(
                "const nan = 0 / 0; JSON.stringify([\
                    'a' < 'b', 'b' < 'a', '10' < '2', 10 < 2,\
                    nan < 1, nan > 1, nan <= 1, nan >= 1, nan <= nan\
                ])"
            ),
            "[true,false,true,false,false,false,false,false,false]"
        );

        // Short-circuit && and || return the deciding operand value, not a boolean.
        assert_eq!(
            eval_str(
                "let side = 0;\
                 const bump = () => { side = side + 1; return 99; };\
                 const a = 0 && bump();\
                 const b = 'hit' || bump();\
                 const c = 'first' && 'second';\
                 const d = '' || 'fallback';\
                 JSON.stringify([side, a, b, c, d])"
            ),
            "[0,0,\"hit\",\"second\",\"fallback\"]"
        );

        // Ternary, compound assignment, and prefix/postfix updates.
        assert_eq!(
            eval_str(
                "let x = 10;\
                 const p1 = x++;\
                 const p2 = ++x;\
                 const p3 = x--;\
                 const p4 = --x;\
                 x += 5; x -= 3; x *= 2; x /= 4;\
                 let s = 'hi'; s += '!';\
                 JSON.stringify([p1, p2, p3, p4, x, s, x > 5 ? 'big' : 'small'])"
            ),
            "[10,12,12,10,6,\"hi!\",\"big\"]"
        );
    }

    #[test]
    fn es_scoping_control_flow_closures_and_exceptions() {
        // Block scoping & shadowing + const immutability.
        assert_eq!(
            eval_str(
                "let x = 1; { let x = 2; { let x = 3; if (x !== 3) throw 'bad'; } if (x !== 2) throw 'bad'; } x"
            ),
            "1"
        );
        assert!(eval_err("const c = 1; c = 2;").contains("TypeError"));

        // Loops with break/continue and for-header scope isolation.
        assert_eq!(
            eval_str(
                "let sum = 0;\
                 for (let i = 0; i < 10; i++) {\
                   if (i % 2 === 0) continue;\
                   if (i > 7) break;\
                   sum += i;\
                 }\
                 let w = 0; let n = 4;\
                 while (n > 0) { w += n; n--; }\
                 JSON.stringify([sum, w, typeof i])"
            ),
            "[16,10,\"undefined\"]"
        );

        // Closures, missing/extra args, implicit undefined return, recursion.
        assert_eq!(
            eval_str(
                "function makeAdder(base) { let acc = base; return (d) => { acc += (d === undefined ? 1 : d); return acc; }; }\
                 const a = makeAdder(10);\
                 function noop() {}\
                 function fact(n) { return n <= 1 ? 1 : n * fact(n - 1); }\
                 JSON.stringify([a(), a(5, 999), typeof noop(), fact(6)])"
            ),
            "[11,16,\"undefined\",720]"
        );

        // Exceptions unwind across nested calls and catch both thrown values and runtime errors.
        assert_eq!(
            eval_str(
                "function boom() { throw { code: 42 }; }\
                 let caught = null;\
                 try { boom(); } catch (e) { caught = e.code; }\
                 let refErr = '';\
                 try { unknownName; } catch (e) { refErr = e; }\
                 JSON.stringify([caught, refErr.indexOf('ReferenceError') === 0])"
            ),
            "[42,true]"
        );
        assert_eq!(eval_err("throw 'boom';"), "boom");
        assert!(eval_err("break;").contains("SyntaxError"));
        assert!(eval_err("continue;").contains("SyntaxError"));
    }

    #[test]
    fn es_arrays_objects_and_json_compliance() {
        // Array indexing edge cases: negative, NaN, and non-integer indices return undefined
        // and never overwrite index 0.
        assert_eq!(
            eval_str(
                "const a = [10, 20];\
                 a[-1] = 999;\
                 a[0 / 0] = 888;\
                 a[1.5] = 777;\
                 JSON.stringify([\
                   a.length, a[0], a[1], a[-1] === undefined,\
                   a[0 / 0] === undefined, a[1.5] === undefined, a[5] === undefined\
                 ])"
            ),
            "[2,10,20,true,true,true,true]"
        );

        // Array sparse expansion, push/pop, join (null/undefined -> ""), map/filter.
        assert_eq!(
            eval_str(
                "const a = [1];\
                 a[3] = 4;\
                 const len = a.push(5, 6);\
                 const last = a.pop();\
                 const joined = [1, null, undefined, 2].join(',');\
                 const mapped = [1, 2, 3].map((v, i) => v * 10 + i);\
                 const filtered = [1, 2, 3, 4].filter((v) => v % 2 === 0);\
                 JSON.stringify([a.length, len, last, a[1] === undefined, joined, mapped, filtered])"
            ),
            "[5,6,6,true,\"1,,,2\",[10,21,32],[2,4]]"
        );

        // Object property access, Object.keys, JSON.stringify omission of undefined/functions.
        assert_eq!(
            eval_str(
                "const o = { b: 2, a: 1, u: undefined, f: () => 0, n: null, inf: 1/0 };\
                 o['c'] = 3;\
                 JSON.stringify([Object.keys(o), JSON.stringify(o), JSON.stringify([1, undefined, () => 0])])"
            ),
            "[[\"a\",\"b\",\"c\",\"f\",\"inf\",\"n\",\"u\"],\"{\\\"a\\\":1,\\\"b\\\":2,\\\"c\\\":3,\\\"inf\\\":null,\\\"n\\\":null}\",\"[1,null,null]\"]"
        );
        assert!(eval_err("null.foo").contains("TypeError"));
        assert!(eval_err("undefined.foo").contains("TypeError"));
    }

    #[test]
    fn es_strings_math_parseint_and_console() {
        // String UTF-8 char length, indexing, slice, indexOf (char offset + fromIndex), case.
        assert_eq!(
            eval_str(
                "const s = 'café!';\
                 JSON.stringify([\
                   s.length, s[3], s[-1] === undefined, s[0/0] === undefined,\
                   s.slice(1, 4), s.slice(-2), s.slice(4, 2),\
                   s.indexOf('!'), 'ababa'.indexOf('ba', 2), 'ababa'.indexOf('z'),\
                   'Hi'.toUpperCase(), 'Hi'.toLowerCase()\
                 ])"
            ),
            "[5,\"é\",true,true,\"afé\",\"é!\",\"\",4,3,-1,\"HI\",\"hi\"]"
        );

        // Math builtins including empty min/max, NaN propagation, and signed zero (-0 vs +0).
        assert_eq!(
            eval_str(
                "JSON.stringify([\
                   Math.floor(3.9), Math.floor(-3.1), Math.ceil(3.1), Math.ceil(-3.9),\
                   Math.abs(-7), Math.sqrt(9), Math.min(), Math.max(),\
                   1 / Math.min(0, -0), 1 / Math.max(-0, 0),\
                   Math.min(1, 0/0), Math.max(1, 0/0)\
                 ])"
            ),
            "[3,-4,4,-3,7,3,null,null,null,null,null,null]"
        );
        assert_eq!(eval_str("Math.min() === (1 / 0)"), "true");
        assert_eq!(eval_str("Math.max() === (-1 / 0)"), "true");
        assert_eq!(eval_str("1 / Math.min(0, -0) === (-1 / 0)"), "true");
        assert_eq!(eval_str("1 / Math.max(-0, 0) === (1 / 0)"), "true");

        // parseInt compliance: default radix, 0x prefix, signs, trailing chars, out-of-range radix -> NaN.
        assert_eq!(
            eval_str(
                "JSON.stringify([\
                   parseInt('42'), parseInt('  -42px'), parseInt('+15'),\
                   parseInt('0x1f'), parseInt('0X10', 0), parseInt('1011', 2),\
                   parseInt('ff', 16), parseInt('10', 1), parseInt('10', 37),\
                   parseInt('nope')\
                 ])"
            ),
            "[42,-42,15,31,16,11,255,null,null,null]"
        );

        // console.log capture on native host test runner.
        TEST_LOGS.with(|l| l.borrow_mut().clear());
        assert_eq!(eval_str("console.log('a', 1, true)"), "undefined");
        let captured = TEST_LOGS.with(|l| l.borrow().clone());
        assert_eq!(captured, vec!["a 1 true"]);
    }

    #[test]
    fn es_lexer_and_parser_syntax_errors() {
        // Explicit `undefined` defaults in Array.prototype.join and String.prototype.slice,
        // non-ASCII UTF-8 backslash escapes, single-eval LHS, throw propagation, and u32::MAX index.
        assert_eq!(eval_str("[1, 2].join(undefined)"), "1,2");
        assert_eq!(eval_str("'hello'.slice(1, undefined)"), "ello");
        assert_eq!(eval_str("'\\é'"), "é");
        assert_eq!(
            eval_str("let i = 0; const a = [10, 20]; a[i++] += 5; JSON.stringify([i, a])"),
            "[1,[15,20]]"
        );
        assert_eq!(
            eval_str(
                "let i = 0; const a = [10, 20]; const prev = a[i++]++; JSON.stringify([i, prev, a])"
            ),
            "[1,10,[11,20]]"
        );
        assert_eq!(
            eval_str(
                "function boom() { throw { code: 7 }; }\
                 const a = []; let out = 0;\
                 try { a[boom()] = 1; } catch (e) { out = e.code; }\
                 out"
            ),
            "7"
        );
        assert_eq!(eval_str("const a = []; a[4294967295] = 1; a.length"), "0");

        assert!(eval_err("'unterminated").contains("unterminated string"));
        assert!(eval_err("/* unclosed").contains("unterminated block comment"));
        assert!(eval_err("1 + * 2").contains("unexpected token"));
        assert!(eval_err("1 = 2").contains("SyntaxError"));
    }

    #[test]
    fn es_adversarial_depth_recursion_unicode_and_json_edge_cases() {
        // Unbounded recursion triggers clean RangeError rather than stack overflow panic.
        assert!(eval_err("function r(n) { return r(n + 1); } r(0)").contains("RangeError"));

        // Deeply nested expressions and blocks fail cleanly with SyntaxError without stack overflow.
        let deep_parens = format!("{}1{}", "(".repeat(200), ")".repeat(200));
        assert!(eval_err(&deep_parens).contains("SyntaxError"));
        let deep_blocks = format!("{}1{}", "{".repeat(200), "}".repeat(200));
        assert!(eval_err(&deep_blocks).contains("SyntaxError"));
        let deep_unary = format!("{}1", "!".repeat(300));
        assert!(eval_err(&deep_unary).contains("SyntaxError"));
        let deep_assign = format!("{}1", "a=".repeat(300));
        assert!(eval_err(&deep_assign).contains("SyntaxError"));
        let deep_ternary = format!("{}0{}", "1?".repeat(300), ":0".repeat(300));
        assert!(eval_err(&deep_ternary).contains("SyntaxError"));
        let deep_arrow = format!("{}1", "x=>".repeat(300));
        assert!(eval_err(&deep_arrow).contains("SyntaxError"));

        // Nested closures, shadowing, higher-order composition, and try/catch rethrow.
        assert_eq!(
            eval_str(
                "function makeAdder(x) { return (y) => (z) => x + y + z; }\
                 const f = makeAdder(10)(20);\
                 let caught = '';\
                 try {\
                   try { throw 'inner'; } catch (e) { throw e + ':outer'; }\
                 } catch (e2) { caught = e2; }\
                 JSON.stringify([f(12), caught])"
            ),
            "[42,\"inner:outer\"]"
        );

        // Signed zero, NaN, Infinity, and JSON escaping of special characters.
        assert_eq!(
            eval_str(
                "const z = -0;\
                 const nan = 0 / 0;\
                 const inf = 1 / 0;\
                 JSON.stringify([\
                   z === 0, 1 / z === -inf, nan === nan, inf - inf === nan,\
                   typeof null, JSON.stringify('a\"b\\\\c\\nd')\
                 ])"
            ),
            "[true,true,false,false,\"object\",\"\\\"a\\\\\\\"b\\\\\\\\c\\\\nd\\\"\"]"
        );

        // Multi-byte UTF-8 emoji/CJK indexing and slicing never splits UTF-8 code points.
        assert_eq!(
            eval_str(
                "const s = '🚀日本語!';\
                 JSON.stringify([s.length, s[0], s[1], s[3], s.slice(1, 4), s.indexOf('本')])"
            ),
            "[5,\"🚀\",\"日\",\"語\",\"日本語\",2]"
        );

        // For-loop closures with `let` capture distinct bindings or evaluate reliably.
        assert_eq!(
            eval_str(
                "let sum = 0;\
                 for (let i = 0; i < 5; i++) {\
                   if (i === 2) continue;\
                   sum += i;\
                 }\
                 sum"
            ),
            "8"
        );
    }
}
