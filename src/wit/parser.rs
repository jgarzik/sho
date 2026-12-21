//! Recursive-descent parser for WebAssembly Interface Types (WIT).

use super::lexer::{Token, TokenKind};
use super::{
    Document, FuncDef, FuncKind, FuncResults, Gate, Interface, InterfaceItem, PackageName,
    PrimitiveType, ResourceDef, SemVer, Span, TopItem, TopLevelUse, TypeDef, TypeDefKind, TypeRef,
    UsePath, UseStmt, WitError, WitLimits, World, WorldExternKind, WorldItem,
};

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    limits: WitLimits,
    depth: usize,
    items_seen: usize,
}

pub(crate) fn parse_document(tokens: &[Token], limits: WitLimits) -> Result<Document, WitError> {
    let mut p = Parser {
        tokens,
        pos: 0,
        limits,
        depth: 0,
        items_seen: 0,
    };
    p.parse_file()
}

impl<'a> Parser<'a> {
    fn peek(&self) -> &'a Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().expect("EOF token"))
    }

    fn peek_at(&self, offset: usize) -> &'a Token {
        self.tokens
            .get(self.pos + offset)
            .unwrap_or_else(|| self.tokens.last().expect("EOF token"))
    }

    fn advance(&mut self) -> &'a Token {
        let tok = self.peek();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn at(&self, kind: &TokenKind) -> bool {
        &self.peek().kind == kind
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.at(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: &TokenKind) -> Result<Span, WitError> {
        let tok = self.peek();
        if &tok.kind == expected {
            let span = tok.span;
            self.advance();
            Ok(span)
        } else {
            Err(WitError::Syntax {
                span: tok.span,
                message: format!("expected `{expected:?}`, found `{:?}`", tok.kind),
            })
        }
    }

    fn enter_nested(&mut self) -> Result<(), WitError> {
        self.depth += 1;
        if self.depth > self.limits.max_nesting_depth {
            return Err(WitError::LimitExceeded("max_nesting_depth"));
        }
        Ok(())
    }

    fn leave_nested(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn bump_item(&mut self) -> Result<(), WitError> {
        self.items_seen += 1;
        if self.items_seen > self.limits.max_items {
            return Err(WitError::LimitExceeded("max_items"));
        }
        Ok(())
    }

    /// Consume an identifier (either a plain `Ident`, a `%`-escaped `EscapedIdent`,
    /// or contextual identifier when `allow_keywords` is false only `Ident`/`EscapedIdent`).
    fn parse_id(&mut self) -> Result<(String, Span), WitError> {
        let tok = self.peek();
        match &tok.kind {
            TokenKind::Ident(s) | TokenKind::EscapedIdent(s) => {
                let s = s.clone();
                let span = tok.span;
                self.advance();
                Ok((s, span))
            }
            _ => Err(WitError::Syntax {
                span: tok.span,
                message: format!("expected identifier, found `{:?}`", tok.kind),
            }),
        }
    }

    /// Consume an identifier allowing contextual keywords inside semver prerelease/build
    /// tags or stability gate parameter names (`version`, `feature`, etc.).
    fn parse_word_or_int(&mut self) -> Result<String, WitError> {
        let tok = self.peek();
        let s = match &tok.kind {
            TokenKind::Ident(s) | TokenKind::EscapedIdent(s) => s.clone(),
            TokenKind::Integer(n) => n.to_string(),
            TokenKind::Type => "type".to_owned(),
            TokenKind::Option => "option".to_owned(),
            TokenKind::Result => "result".to_owned(),
            TokenKind::List => "list".to_owned(),
            TokenKind::Tuple => "tuple".to_owned(),
            TokenKind::Own => "own".to_owned(),
            TokenKind::Borrow => "borrow".to_owned(),
            TokenKind::Future => "future".to_owned(),
            TokenKind::Stream => "stream".to_owned(),
            TokenKind::ErrorContext => "error-context".to_owned(),
            TokenKind::Flags => "flags".to_owned(),
            TokenKind::Enum => "enum".to_owned(),
            TokenKind::Record => "record".to_owned(),
            TokenKind::Variant => "variant".to_owned(),
            TokenKind::Resource => "resource".to_owned(),
            TokenKind::Static => "static".to_owned(),
            TokenKind::Async => "async".to_owned(),
            TokenKind::As => "as".to_owned(),
            TokenKind::With => "with".to_owned(),
            _ => {
                return Err(WitError::Syntax {
                    span: tok.span,
                    message: format!("expected identifier or integer, found `{:?}`", tok.kind),
                });
            }
        };
        self.advance();
        Ok(s)
    }

    fn parse_file(&mut self) -> Result<Document, WitError> {
        let mut package = None;
        let mut items = Vec::new();

        // Optional leading `package ns:name[@ver];` (unless it's a nested `package ns:name { ... }`).
        if self.at(&TokenKind::Package) {
            let save = self.pos;
            self.advance();
            let pkg = self.parse_package_name()?;
            if self.eat(&TokenKind::Semi) {
                package = Some(pkg);
            } else {
                // Rewind so the main loop handles `package ns:name { ... }`.
                self.pos = save;
            }
        }

        while !self.at(&TokenKind::Eof) {
            items.push(self.parse_top_item()?);
        }
        Ok(Document { package, items })
    }

    fn parse_top_item(&mut self) -> Result<TopItem, WitError> {
        self.bump_item()?;
        let gates = self.parse_gates()?;
        match self.peek().kind {
            TokenKind::Interface => Ok(TopItem::Interface(self.parse_interface(gates)?)),
            TokenKind::World => Ok(TopItem::World(self.parse_world(gates)?)),
            TokenKind::Use => Ok(TopItem::Use(self.parse_top_level_use(gates)?)),
            TokenKind::Package => {
                if !gates.is_empty() {
                    return Err(WitError::Syntax {
                        span: self.peek().span,
                        message: "stability gates are not allowed on `package` blocks".to_owned(),
                    });
                }
                self.advance();
                let pkg = self.parse_package_name()?;
                self.expect(&TokenKind::LBrace)?;
                self.enter_nested()?;
                let mut nested_items = Vec::new();
                while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
                    nested_items.push(self.parse_top_item()?);
                }
                self.expect(&TokenKind::RBrace)?;
                self.leave_nested();
                Ok(TopItem::NestedPackage(Document {
                    package: Some(pkg),
                    items: nested_items,
                }))
            }
            _ => Err(WitError::Syntax {
                span: self.peek().span,
                message: format!(
                    "expected `interface`, `world`, `use`, or `package`, found `{:?}`",
                    self.peek().kind
                ),
            }),
        }
    }

    fn parse_gates(&mut self) -> Result<Vec<Gate>, WitError> {
        let mut gates = Vec::new();
        while self.eat(&TokenKind::At) {
            let (kind_name, span) = self.parse_id()?;
            self.expect(&TokenKind::LParen)?;
            match kind_name.as_str() {
                "since" => {
                    let mut version = None;
                    let mut feature = None;
                    while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
                        let (k, kspan) = self.parse_id()?;
                        self.expect(&TokenKind::Equals)?;
                        match k.as_str() {
                            "version" => version = Some(self.parse_semver()?),
                            "feature" => {
                                let (feat, _) = self.parse_id()?;
                                feature = Some(feat);
                            }
                            other => {
                                return Err(WitError::Syntax {
                                    span: kspan,
                                    message: format!("unknown `@since` parameter `{other}`"),
                                });
                            }
                        }
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RParen)?;
                    let Some(version) = version else {
                        return Err(WitError::Syntax {
                            span,
                            message: "`@since` gate requires `version = ...`".to_owned(),
                        });
                    };
                    gates.push(Gate::Since { version, feature });
                }
                "unstable" => {
                    let (k, kspan) = self.parse_id()?;
                    if k != "feature" {
                        return Err(WitError::Syntax {
                            span: kspan,
                            message: format!("expected `feature` in `@unstable`, found `{k}`"),
                        });
                    }
                    self.expect(&TokenKind::Equals)?;
                    let (feature, _) = self.parse_id()?;
                    self.eat(&TokenKind::Comma);
                    self.expect(&TokenKind::RParen)?;
                    gates.push(Gate::Unstable { feature });
                }
                "deprecated" => {
                    let (k, kspan) = self.parse_id()?;
                    if k != "version" {
                        return Err(WitError::Syntax {
                            span: kspan,
                            message: format!("expected `version` in `@deprecated`, found `{k}`"),
                        });
                    }
                    self.expect(&TokenKind::Equals)?;
                    let version = self.parse_semver()?;
                    self.eat(&TokenKind::Comma);
                    self.expect(&TokenKind::RParen)?;
                    gates.push(Gate::Deprecated { version });
                }
                other => {
                    return Err(WitError::Syntax {
                        span,
                        message: format!("unknown WIT stability gate `@{other}`"),
                    });
                }
            }
        }
        Ok(gates)
    }

    fn parse_package_name(&mut self) -> Result<PackageName, WitError> {
        let (first, _) = self.parse_id()?;
        self.expect(&TokenKind::Colon)?;
        let (mut name, _) = self.parse_id()?;
        let mut namespace = first;
        // Support multi-level namespaces `a:b:c` by joining earlier segments into `namespace`.
        while self.eat(&TokenKind::Colon) {
            let (next, _) = self.parse_id()?;
            namespace.push(':');
            namespace.push_str(&name);
            name = next;
        }
        // Optional nested package path `/subpkg` before `@version` only when followed by another `/item`
        // is handled by `parse_use_path`; here `package ns:name/nested@ver` appends `/nested` to `name`
        // only when inside a `package` header (not a use-path).
        let version = if self.eat(&TokenKind::At) {
            Some(self.parse_semver()?)
        } else {
            None
        };
        Ok(PackageName {
            namespace,
            name,
            version,
        })
    }

    fn parse_semver(&mut self) -> Result<SemVer, WitError> {
        let major = self.parse_u64()?;
        self.expect(&TokenKind::Dot)?;
        let minor = self.parse_u64()?;
        self.expect(&TokenKind::Dot)?;
        let patch = self.parse_u64()?;
        let pre = if self.eat(&TokenKind::Minus) {
            let mut s = self.parse_word_or_int()?;
            while self.eat(&TokenKind::Dot) || self.eat(&TokenKind::Minus) {
                let prev = &self.tokens[self.pos - 1].kind;
                s.push(if *prev == TokenKind::Dot { '.' } else { '-' });
                s.push_str(&self.parse_word_or_int()?);
            }
            Some(s)
        } else {
            None
        };
        let build = if self.eat(&TokenKind::Plus) {
            let mut s = self.parse_word_or_int()?;
            while self.eat(&TokenKind::Dot) || self.eat(&TokenKind::Minus) {
                let prev = &self.tokens[self.pos - 1].kind;
                s.push(if *prev == TokenKind::Dot { '.' } else { '-' });
                s.push_str(&self.parse_word_or_int()?);
            }
            Some(s)
        } else {
            None
        };
        Ok(SemVer {
            major,
            minor,
            patch,
            pre,
            build,
        })
    }

    fn parse_u64(&mut self) -> Result<u64, WitError> {
        let tok = self.peek();
        match tok.kind {
            TokenKind::Integer(n) => {
                self.advance();
                Ok(n)
            }
            _ => Err(WitError::Syntax {
                span: tok.span,
                message: format!("expected integer, found `{:?}`", tok.kind),
            }),
        }
    }

    fn parse_use_path(&mut self) -> Result<UsePath, WitError> {
        let (first, _) = self.parse_id()?;
        if !self.eat(&TokenKind::Colon) {
            return Ok(UsePath::Local(first));
        }
        let mut namespace = first;
        let (mut name, _) = self.parse_id()?;
        while self.eat(&TokenKind::Colon) {
            let (next, _) = self.parse_id()?;
            namespace.push(':');
            namespace.push_str(&name);
            name = next;
        }
        self.expect(&TokenKind::Slash)?;
        let (mut item, _) = self.parse_id()?;
        // Handle nested package paths like `ns:pkg/sub/iface` by folding earlier segments into `name`.
        while self.eat(&TokenKind::Slash) {
            let (next, _) = self.parse_id()?;
            name.push('/');
            name.push_str(&item);
            item = next;
        }
        let version = if self.eat(&TokenKind::At) {
            Some(self.parse_semver()?)
        } else {
            None
        };
        Ok(UsePath::Package {
            pkg: PackageName {
                namespace,
                name,
                version,
            },
            item,
        })
    }

    fn parse_top_level_use(&mut self, gates: Vec<Gate>) -> Result<TopLevelUse, WitError> {
        let span = self.expect(&TokenKind::Use)?;
        let path = self.parse_use_path()?;
        let as_name = if self.eat(&TokenKind::As) {
            Some(self.parse_id()?.0)
        } else {
            None
        };
        self.expect(&TokenKind::Semi)?;
        Ok(TopLevelUse {
            path,
            as_name,
            gates,
            span,
        })
    }

    fn parse_use_stmt(&mut self, gates: Vec<Gate>) -> Result<UseStmt, WitError> {
        let span = self.expect(&TokenKind::Use)?;
        let path = self.parse_use_path()?;
        self.expect(&TokenKind::Dot)?;
        self.expect(&TokenKind::LBrace)?;
        let mut names = Vec::new();
        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            let (name, _) = self.parse_id()?;
            let alias = if self.eat(&TokenKind::As) {
                Some(self.parse_id()?.0)
            } else {
                None
            };
            names.push((name, alias));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBrace)?;
        self.expect(&TokenKind::Semi)?;
        Ok(UseStmt {
            path,
            names,
            gates,
            span,
        })
    }

    fn parse_interface(&mut self, gates: Vec<Gate>) -> Result<Interface, WitError> {
        let span = self.expect(&TokenKind::Interface)?;
        let (name, _) = self.parse_id()?;
        let items = self.parse_interface_body()?;
        Ok(Interface {
            name,
            gates,
            items,
            span,
        })
    }

    fn parse_interface_body(&mut self) -> Result<Vec<InterfaceItem>, WitError> {
        self.expect(&TokenKind::LBrace)?;
        self.enter_nested()?;
        let mut items = Vec::new();
        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            self.bump_item()?;
            let gates = self.parse_gates()?;
            match self.peek().kind {
                TokenKind::Use => items.push(InterfaceItem::Use(self.parse_use_stmt(gates)?)),
                TokenKind::Type
                | TokenKind::Record
                | TokenKind::Variant
                | TokenKind::Enum
                | TokenKind::Flags
                | TokenKind::Resource => {
                    items.push(InterfaceItem::Type(self.parse_typedef(gates)?));
                }
                TokenKind::Ident(_) | TokenKind::EscapedIdent(_) => {
                    let (fname, fspan) = self.parse_id()?;
                    self.expect(&TokenKind::Colon)?;
                    let func =
                        self.parse_func_after_colon(fname, fspan, FuncKind::Freestanding, gates)?;
                    self.expect(&TokenKind::Semi)?;
                    items.push(InterfaceItem::Func(func));
                }
                _ => {
                    return Err(WitError::Syntax {
                        span: self.peek().span,
                        message: format!(
                            "unexpected token `{:?}` in interface body",
                            self.peek().kind
                        ),
                    });
                }
            }
        }
        self.expect(&TokenKind::RBrace)?;
        self.leave_nested();
        Ok(items)
    }

    fn parse_world(&mut self, gates: Vec<Gate>) -> Result<World, WitError> {
        let span = self.expect(&TokenKind::World)?;
        let (name, _) = self.parse_id()?;
        self.expect(&TokenKind::LBrace)?;
        self.enter_nested()?;
        let mut items = Vec::new();
        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            self.bump_item()?;
            let item_gates = self.parse_gates()?;
            match self.peek().kind {
                TokenKind::Use => items.push(WorldItem::Use(self.parse_use_stmt(item_gates)?)),
                TokenKind::Type
                | TokenKind::Record
                | TokenKind::Variant
                | TokenKind::Enum
                | TokenKind::Flags
                | TokenKind::Resource => {
                    items.push(WorldItem::Type(self.parse_typedef(item_gates)?));
                }
                TokenKind::Import => {
                    let ispan = self.advance().span;
                    let kind = self.parse_world_extern()?;
                    items.push(WorldItem::Import {
                        kind,
                        gates: item_gates,
                        span: ispan,
                    });
                }
                TokenKind::Export => {
                    let espan = self.advance().span;
                    let kind = self.parse_world_extern()?;
                    items.push(WorldItem::Export {
                        kind,
                        gates: item_gates,
                        span: espan,
                    });
                }
                TokenKind::Include => {
                    let inc_span = self.advance().span;
                    let from = self.parse_use_path()?;
                    let mut renames = Vec::new();
                    if self.eat(&TokenKind::With) {
                        self.expect(&TokenKind::LBrace)?;
                        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
                            let (a, _) = self.parse_id()?;
                            self.expect(&TokenKind::As)?;
                            let (b, _) = self.parse_id()?;
                            renames.push((a, b));
                            if !self.eat(&TokenKind::Comma) {
                                break;
                            }
                        }
                        self.expect(&TokenKind::RBrace)?;
                        self.eat(&TokenKind::Semi);
                    } else {
                        self.expect(&TokenKind::Semi)?;
                    }
                    items.push(WorldItem::Include {
                        from,
                        renames,
                        gates: item_gates,
                        span: inc_span,
                    });
                }
                _ => {
                    return Err(WitError::Syntax {
                        span: self.peek().span,
                        message: format!("unexpected token `{:?}` in world body", self.peek().kind),
                    });
                }
            }
        }
        self.expect(&TokenKind::RBrace)?;
        self.leave_nested();
        Ok(World {
            name,
            gates,
            items,
            span,
        })
    }

    fn parse_world_extern(&mut self) -> Result<WorldExternKind, WitError> {
        // Distinguish:
        //   `name: interface { ... }`
        //   `name: [async] func(...) ...;`
        //   `ns:pkg/iface[@ver];`
        //   `local-iface;`
        let is_named_inline_or_func = matches!(
            (
                &self.peek().kind,
                &self.peek_at(1).kind,
                &self.peek_at(2).kind
            ),
            (
                TokenKind::Ident(_) | TokenKind::EscapedIdent(_),
                TokenKind::Colon,
                TokenKind::Interface | TokenKind::Func | TokenKind::Async
            )
        );
        if is_named_inline_or_func {
            let (name, span) = self.parse_id()?;
            self.expect(&TokenKind::Colon)?;
            if self.eat(&TokenKind::Interface) {
                let items = self.parse_interface_body()?;
                Ok(WorldExternKind::InlineInterface { name, items })
            } else {
                let func =
                    self.parse_func_after_colon(name, span, FuncKind::Freestanding, Vec::new())?;
                self.expect(&TokenKind::Semi)?;
                Ok(WorldExternKind::Func(func))
            }
        } else {
            let path = self.parse_use_path()?;
            self.expect(&TokenKind::Semi)?;
            Ok(WorldExternKind::InterfacePath(path))
        }
    }

    fn parse_typedef(&mut self, gates: Vec<Gate>) -> Result<TypeDef, WitError> {
        let span = self.peek().span;
        match self.peek().kind {
            TokenKind::Type => {
                self.advance();
                let (name, _) = self.parse_id()?;
                self.expect(&TokenKind::Equals)?;
                let target = self.parse_type()?;
                self.expect(&TokenKind::Semi)?;
                Ok(TypeDef {
                    name,
                    gates,
                    kind: TypeDefKind::Alias(target),
                    span,
                })
            }
            TokenKind::Record => {
                self.advance();
                let (name, _) = self.parse_id()?;
                self.expect(&TokenKind::LBrace)?;
                self.enter_nested()?;
                let mut fields = Vec::new();
                while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
                    let (fname, _) = self.parse_id()?;
                    self.expect(&TokenKind::Colon)?;
                    let fty = self.parse_type()?;
                    fields.push((fname, fty));
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RBrace)?;
                self.leave_nested();
                Ok(TypeDef {
                    name,
                    gates,
                    kind: TypeDefKind::Record(fields),
                    span,
                })
            }
            TokenKind::Variant => {
                self.advance();
                let (name, _) = self.parse_id()?;
                self.expect(&TokenKind::LBrace)?;
                self.enter_nested()?;
                let mut cases = Vec::new();
                while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
                    let (cname, _) = self.parse_id()?;
                    let payload = if self.eat(&TokenKind::LParen) {
                        let ty = self.parse_type()?;
                        self.expect(&TokenKind::RParen)?;
                        Some(ty)
                    } else {
                        None
                    };
                    cases.push((cname, payload));
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RBrace)?;
                self.leave_nested();
                Ok(TypeDef {
                    name,
                    gates,
                    kind: TypeDefKind::Variant(cases),
                    span,
                })
            }
            TokenKind::Enum => {
                self.advance();
                let (name, _) = self.parse_id()?;
                self.expect(&TokenKind::LBrace)?;
                let mut cases = Vec::new();
                while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
                    let (cname, _) = self.parse_id()?;
                    cases.push(cname);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RBrace)?;
                Ok(TypeDef {
                    name,
                    gates,
                    kind: TypeDefKind::Enum(cases),
                    span,
                })
            }
            TokenKind::Flags => {
                self.advance();
                let (name, _) = self.parse_id()?;
                self.expect(&TokenKind::LBrace)?;
                let mut flags = Vec::new();
                while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
                    let (fname, _) = self.parse_id()?;
                    flags.push(fname);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RBrace)?;
                Ok(TypeDef {
                    name,
                    gates,
                    kind: TypeDefKind::Flags(flags),
                    span,
                })
            }
            TokenKind::Resource => {
                self.advance();
                let (name, _) = self.parse_id()?;
                let mut methods = Vec::new();
                if self.eat(&TokenKind::LBrace) {
                    self.enter_nested()?;
                    while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
                        self.bump_item()?;
                        let mgates = self.parse_gates()?;
                        if self.at(&TokenKind::Constructor) {
                            let cspan = self.advance().span;
                            let params = self.parse_param_list()?;
                            let results = if self.eat(&TokenKind::Arrow) {
                                self.parse_func_results()?
                            } else {
                                FuncResults::None
                            };
                            self.expect(&TokenKind::Semi)?;
                            methods.push(FuncDef {
                                name: format!("[constructor]{name}"),
                                kind: FuncKind::Constructor,
                                is_async: false,
                                params,
                                results,
                                gates: mgates,
                                span: cspan,
                            });
                        } else {
                            let (mname, mspan) = self.parse_id()?;
                            self.expect(&TokenKind::Colon)?;
                            let kind = if self.eat(&TokenKind::Static) {
                                FuncKind::Static
                            } else {
                                FuncKind::Method
                            };
                            let wire_name = match kind {
                                FuncKind::Static => format!("[static]{name}.{mname}"),
                                FuncKind::Method => format!("[method]{name}.{mname}"),
                                _ => unreachable!(),
                            };
                            let func =
                                self.parse_func_after_colon(wire_name, mspan, kind, mgates)?;
                            self.expect(&TokenKind::Semi)?;
                            methods.push(func);
                        }
                    }
                    self.expect(&TokenKind::RBrace)?;
                    self.leave_nested();
                } else {
                    self.expect(&TokenKind::Semi)?;
                }
                Ok(TypeDef {
                    name,
                    gates,
                    kind: TypeDefKind::Resource(ResourceDef { methods }),
                    span,
                })
            }
            _ => Err(WitError::Syntax {
                span,
                message: format!("expected type definition, found `{:?}`", self.peek().kind),
            }),
        }
    }

    fn parse_func_after_colon(
        &mut self,
        name: String,
        span: Span,
        kind: FuncKind,
        gates: Vec<Gate>,
    ) -> Result<FuncDef, WitError> {
        let is_async = self.eat(&TokenKind::Async);
        self.expect(&TokenKind::Func)?;
        let params = self.parse_param_list()?;
        let results = if self.eat(&TokenKind::Arrow) {
            self.parse_func_results()?
        } else {
            FuncResults::None
        };
        Ok(FuncDef {
            name,
            kind,
            is_async,
            params,
            results,
            gates,
            span,
        })
    }

    fn parse_param_list(&mut self) -> Result<Vec<(String, TypeRef)>, WitError> {
        self.expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
            let (pname, _) = self.parse_id()?;
            self.expect(&TokenKind::Colon)?;
            let pty = self.parse_type()?;
            params.push((pname, pty));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        Ok(params)
    }

    fn parse_func_results(&mut self) -> Result<FuncResults, WitError> {
        if self.at(&TokenKind::LParen) {
            let named = self.parse_param_list()?;
            Ok(FuncResults::Named(named))
        } else {
            Ok(FuncResults::Anon(self.parse_type()?))
        }
    }

    fn parse_type(&mut self) -> Result<TypeRef, WitError> {
        self.enter_nested()?;
        let res = self.parse_type_inner();
        self.leave_nested();
        res
    }

    fn parse_type_inner(&mut self) -> Result<TypeRef, WitError> {
        let tok = self.peek();
        match &tok.kind {
            TokenKind::Bool => {
                self.advance();
                Ok(TypeRef::Primitive(PrimitiveType::Bool))
            }
            TokenKind::U8 => {
                self.advance();
                Ok(TypeRef::Primitive(PrimitiveType::U8))
            }
            TokenKind::U16 => {
                self.advance();
                Ok(TypeRef::Primitive(PrimitiveType::U16))
            }
            TokenKind::U32 => {
                self.advance();
                Ok(TypeRef::Primitive(PrimitiveType::U32))
            }
            TokenKind::U64 => {
                self.advance();
                Ok(TypeRef::Primitive(PrimitiveType::U64))
            }
            TokenKind::S8 => {
                self.advance();
                Ok(TypeRef::Primitive(PrimitiveType::S8))
            }
            TokenKind::S16 => {
                self.advance();
                Ok(TypeRef::Primitive(PrimitiveType::S16))
            }
            TokenKind::S32 => {
                self.advance();
                Ok(TypeRef::Primitive(PrimitiveType::S32))
            }
            TokenKind::S64 => {
                self.advance();
                Ok(TypeRef::Primitive(PrimitiveType::S64))
            }
            TokenKind::F32 => {
                self.advance();
                Ok(TypeRef::Primitive(PrimitiveType::F32))
            }
            TokenKind::F64 => {
                self.advance();
                Ok(TypeRef::Primitive(PrimitiveType::F64))
            }
            TokenKind::Char => {
                self.advance();
                Ok(TypeRef::Primitive(PrimitiveType::Char))
            }
            TokenKind::StringKw => {
                self.advance();
                Ok(TypeRef::Primitive(PrimitiveType::String))
            }
            TokenKind::ErrorContext => {
                self.advance();
                Ok(TypeRef::Primitive(PrimitiveType::ErrorContext))
            }
            TokenKind::List => {
                self.advance();
                self.expect(&TokenKind::LAngle)?;
                let elem = self.parse_type()?;
                let ty = if self.eat(&TokenKind::Comma) {
                    let n = self.parse_u64()?;
                    TypeRef::FixedList(Box::new(elem), n)
                } else {
                    TypeRef::List(Box::new(elem))
                };
                self.expect(&TokenKind::RAngle)?;
                Ok(ty)
            }
            TokenKind::Option => {
                self.advance();
                self.expect(&TokenKind::LAngle)?;
                let inner = self.parse_type()?;
                self.expect(&TokenKind::RAngle)?;
                Ok(TypeRef::Option(Box::new(inner)))
            }
            TokenKind::Result => {
                self.advance();
                if !self.eat(&TokenKind::LAngle) {
                    return Ok(TypeRef::Result {
                        ok: None,
                        err: None,
                    });
                }
                let ok = if self.eat(&TokenKind::Underscore) {
                    None
                } else {
                    Some(Box::new(self.parse_type()?))
                };
                let err = if self.eat(&TokenKind::Comma) {
                    if self.eat(&TokenKind::Underscore) {
                        None
                    } else {
                        Some(Box::new(self.parse_type()?))
                    }
                } else {
                    None
                };
                self.expect(&TokenKind::RAngle)?;
                Ok(TypeRef::Result { ok, err })
            }
            TokenKind::Tuple => {
                self.advance();
                self.expect(&TokenKind::LAngle)?;
                let mut elems = Vec::new();
                while !self.at(&TokenKind::RAngle) && !self.at(&TokenKind::Eof) {
                    elems.push(self.parse_type()?);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RAngle)?;
                if elems.is_empty() {
                    return Err(WitError::Syntax {
                        span: tok.span,
                        message: "`tuple` requires at least one element type".to_owned(),
                    });
                }
                Ok(TypeRef::Tuple(elems))
            }
            TokenKind::Own => {
                self.advance();
                self.expect(&TokenKind::LAngle)?;
                let (name, _) = self.parse_id()?;
                self.expect(&TokenKind::RAngle)?;
                Ok(TypeRef::Own(name))
            }
            TokenKind::Borrow => {
                self.advance();
                self.expect(&TokenKind::LAngle)?;
                let (name, _) = self.parse_id()?;
                self.expect(&TokenKind::RAngle)?;
                Ok(TypeRef::Borrow(name))
            }
            TokenKind::Future => {
                self.advance();
                let inner = if self.eat(&TokenKind::LAngle) {
                    let t = self.parse_type()?;
                    self.expect(&TokenKind::RAngle)?;
                    Some(Box::new(t))
                } else {
                    None
                };
                Ok(TypeRef::Future(inner))
            }
            TokenKind::Stream => {
                self.advance();
                let inner = if self.eat(&TokenKind::LAngle) {
                    let t = self.parse_type()?;
                    self.expect(&TokenKind::RAngle)?;
                    Some(Box::new(t))
                } else {
                    None
                };
                Ok(TypeRef::Stream(inner))
            }
            TokenKind::Ident(s) | TokenKind::EscapedIdent(s) => {
                let s = s.clone();
                self.advance();
                Ok(TypeRef::Named(s))
            }
            _ => Err(WitError::Syntax {
                span: tok.span,
                message: format!("expected type expression, found `{:?}`", tok.kind),
            }),
        }
    }
}
