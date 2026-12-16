//! ECMA-262 `JSON.parse` and cycle-detecting `JSON.stringify`.

use std::collections::HashSet;

use crate::gc::ObjectKind;
use crate::intern::SYM_TO_JSON;
use crate::runtime::Runtime;
use crate::value::{GcRef, JsResult, JsThrow, JsValue, format_number};

/// Serializes `val` to a JSON string, returning `Ok(None)` when top-level
/// serialization yields `undefined` (e.g. `undefined`, functions, symbols),
/// or `Err(JsThrow)` with `TypeError` set in `rt.pending_exception` on cycles.
pub fn stringify(rt: &mut Runtime, val: JsValue) -> JsResult<Option<String>> {
    let mut stack = HashSet::new();
    stringify_inner(rt, val, &mut stack)
}

fn stringify_inner(
    rt: &mut Runtime,
    mut val: JsValue,
    stack: &mut HashSet<GcRef>,
) -> JsResult<Option<String>> {
    let saved_sp = rt.shadow.sp();
    if rt.shadow.push(val).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    // Call `toJSON()` if present on an object.
    if let Some(obj_ref) = val.as_object_ref() {
        let to_json = match rt.get_property_sym(val, SYM_TO_JSON) {
            Ok(v) => v,
            Err(JsThrow) => {
                rt.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if rt.is_callable(to_json) {
            val = match rt.call_value(to_json, JsValue::from_object(obj_ref), &[]) {
                Ok(v) => v,
                Err(JsThrow) => {
                    rt.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            // Replace root slot with the `toJSON()` result so it stays rooted.
            rt.shadow.set(saved_sp, val);
        }
    }

    let out = stringify_value_rooted(rt, val, stack);
    rt.shadow.pop_to(saved_sp);
    out
}

fn stringify_value_rooted(
    rt: &mut Runtime,
    val: JsValue,
    stack: &mut HashSet<GcRef>,
) -> JsResult<Option<String>> {
    if val.is_null() {
        return Ok(Some("null".to_owned()));
    }
    if let Some(b) = val.as_bool() {
        return Ok(Some(if b { "true" } else { "false" }.to_owned()));
    }
    if let Some(n) = val.as_number() {
        return Ok(Some(if n.is_finite() {
            format_number(n)
        } else {
            "null".to_owned()
        }));
    }
    if let Some(s_ref) = val.as_string_ref() {
        let mut out = String::new();
        rt.heap.get_string(s_ref).write_json_quoted(&mut out);
        return Ok(Some(out));
    }
    if val.is_bigint() {
        rt.throw_type_error("Do not know how to serialize a BigInt");
        return Err(JsThrow);
    }
    if val.is_undefined() || val.is_symbol() {
        return Ok(None);
    }

    let Some(obj_ref) = val.as_object_ref() else {
        return Ok(None);
    };
    if rt.heap.get_object(obj_ref).is_callable() {
        return Ok(None);
    }
    if let ObjectKind::BoxedPrimitive(inner) = rt.heap.get_object(obj_ref).kind {
        return stringify_inner(rt, inner, stack);
    }

    if !stack.insert(obj_ref) {
        rt.throw_type_error("Converting circular structure to JSON");
        return Err(JsThrow);
    }

    let is_arr = match crate::proxy::is_array_checked(rt, val) {
        Ok(b) => b,
        Err(JsThrow) => {
            stack.remove(&obj_ref);
            return Err(JsThrow);
        }
    };
    let res = if is_arr {
        let len_val = match rt.get_property_sym(val, crate::intern::SYM_LENGTH) {
            Ok(v) => v,
            Err(JsThrow) => {
                stack.remove(&obj_ref);
                return Err(JsThrow);
            }
        };
        let len = match rt.to_number(len_val) {
            Ok(n) if n > 0.0 && n.is_finite() => n.min(1_000_000.0) as usize,
            Ok(_) => 0,
            Err(JsThrow) => {
                stack.remove(&obj_ref);
                return Err(JsThrow);
            }
        };
        let mut out = String::from("[");
        for i in 0..len {
            if i > 0 {
                out.push(',');
            }
            let elem = match rt.get_property_val(val, JsValue::from_number(i as f64)) {
                Ok(v) => v,
                Err(JsThrow) => {
                    stack.remove(&obj_ref);
                    return Err(JsThrow);
                }
            };
            match stringify_inner(rt, elem, stack)? {
                Some(s) => out.push_str(&s),
                None => out.push_str("null"),
            }
        }
        out.push(']');
        Ok(Some(out))
    } else {
        // Snapshot own enumerable string property keys (honoring Proxy traps).
        let key_names = match rt.own_enumerable_keys(obj_ref) {
            Ok(k) => k,
            Err(JsThrow) => {
                stack.remove(&obj_ref);
                return Err(JsThrow);
            }
        };
        let keys: Vec<(String, crate::value::SymId)> = key_names
            .into_iter()
            .map(|k| {
                let sym = rt.interner.intern(&k);
                (k, sym)
            })
            .collect();
        let mut out = String::from("{");
        let mut first = true;
        for (key_str, sym) in keys {
            let prop_val = rt.get_property_sym(val, sym)?;
            let serialized = match stringify_inner(rt, prop_val, stack) {
                Ok(v) => v,
                Err(JsThrow) => {
                    stack.remove(&obj_ref);
                    return Err(JsThrow);
                }
            };
            if let Some(serialized) = serialized {
                if !first {
                    out.push(',');
                }
                first = false;
                out.push_str(&escape_json_string(&key_str));
                out.push(':');
                out.push_str(&serialized);
            }
        }
        out.push('}');
        Ok(Some(out))
    };

    stack.remove(&obj_ref);
    res
}

fn escape_json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Parses a JSON string according to RFC 8259 / ECMA-262 into GC-managed [`JsValue`]s.
pub fn parse(rt: &mut Runtime, input: &str) -> JsResult<JsValue> {
    let mut parser = JsonParser {
        src: input,
        bytes: input.as_bytes(),
        pos: 0,
        depth: 0,
    };
    parser.skip_ws();
    let val = match parser.parse_value(rt) {
        Ok(v) => v,
        Err(msg) => {
            rt.throw_syntax_error(&msg);
            return Err(JsThrow);
        }
    };
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        rt.throw_syntax_error("Unexpected trailing characters in JSON");
        return Err(JsThrow);
    }
    Ok(val)
}

const MAX_JSON_DEPTH: usize = 128;

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, rt: &mut Runtime) -> Result<JsValue, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err("JSON nesting depth exceeded".to_owned());
        }
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| "Unexpected end of JSON".to_owned())?;
        match b {
            b'n' => {
                if self.src[self.pos..].starts_with("null") {
                    self.pos += 4;
                    Ok(JsValue::NULL)
                } else {
                    Err("Invalid JSON token".to_owned())
                }
            }
            b't' => {
                if self.src[self.pos..].starts_with("true") {
                    self.pos += 4;
                    Ok(JsValue::TRUE)
                } else {
                    Err("Invalid JSON token".to_owned())
                }
            }
            b'f' => {
                if self.src[self.pos..].starts_with("false") {
                    self.pos += 5;
                    Ok(JsValue::FALSE)
                } else {
                    Err("Invalid JSON token".to_owned())
                }
            }
            b'"' => {
                let s = self.parse_string()?;
                Ok(rt.alloc_string(s))
            }
            b'[' => self.parse_array(rt),
            b'{' => self.parse_object(rt),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(format!("Unexpected character `{}` in JSON", b as char)),
        }
    }

    fn parse_array(&mut self, rt: &mut Runtime) -> Result<JsValue, String> {
        self.pos += 1; // '['
        self.depth += 1;
        let saved_sp = rt.shadow.sp();
        let arr_val = rt.alloc_array(Vec::new());
        if rt.shadow.push(arr_val).is_none() {
            self.depth -= 1;
            return Err("Shadow stack overflow during JSON.parse".to_owned());
        }
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            rt.shadow.pop_to(saved_sp);
            return Ok(arr_val);
        }
        let arr_ref = arr_val.as_object_ref().expect("array object");
        loop {
            let elem = match self.parse_value(rt) {
                Ok(v) => v,
                Err(e) => {
                    self.depth -= 1;
                    rt.shadow.pop_to(saved_sp);
                    return Err(e);
                }
            };
            if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(arr_ref).kind {
                elems.push(elem);
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    self.depth -= 1;
                    rt.shadow.pop_to(saved_sp);
                    return Err("Expected `,` or `]` in JSON array".to_owned());
                }
            }
        }
        self.depth -= 1;
        rt.shadow.pop_to(saved_sp);
        Ok(arr_val)
    }

    fn parse_object(&mut self, rt: &mut Runtime) -> Result<JsValue, String> {
        self.pos += 1; // '{'
        self.depth += 1;
        let saved_sp = rt.shadow.sp();
        let obj_val = rt.alloc_ordinary_object();
        if rt.shadow.push(obj_val).is_none() {
            self.depth -= 1;
            return Err("Shadow stack overflow during JSON.parse".to_owned());
        }
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            rt.shadow.pop_to(saved_sp);
            return Ok(obj_val);
        }
        let obj_ref = obj_val.as_object_ref().expect("ordinary object");
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                self.depth -= 1;
                rt.shadow.pop_to(saved_sp);
                return Err("Expected string key in JSON object".to_owned());
            }
            let key = match self.parse_string() {
                Ok(k) => k.to_property_key_string(),
                Err(e) => {
                    self.depth -= 1;
                    rt.shadow.pop_to(saved_sp);
                    return Err(e);
                }
            };
            self.skip_ws();
            if self.peek() != Some(b':') {
                self.depth -= 1;
                rt.shadow.pop_to(saved_sp);
                return Err("Expected `:` after JSON object key".to_owned());
            }
            self.pos += 1;
            let val = match self.parse_value(rt) {
                Ok(v) => v,
                Err(e) => {
                    self.depth -= 1;
                    rt.shadow.pop_to(saved_sp);
                    return Err(e);
                }
            };
            let sym = rt.interner.intern(&key);
            rt.define_own_data_property(obj_ref, sym, val, crate::gc::PropertyAttrs::DATA_DEFAULT);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    self.depth -= 1;
                    rt.shadow.pop_to(saved_sp);
                    return Err("Expected `,` or `}` in JSON object".to_owned());
                }
            }
        }
        self.depth -= 1;
        rt.shadow.pop_to(saved_sp);
        Ok(obj_val)
    }

    fn parse_string(&mut self) -> Result<crate::js_string::JsString, String> {
        self.pos += 1; // opening '"'
        let mut units: Vec<u16> = Vec::new();
        let mut all_ascii = true;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(if all_ascii {
                    let mut s = String::with_capacity(units.len());
                    for u in units {
                        s.push(u as u8 as char);
                    }
                    crate::js_string::JsString::Ascii(s)
                } else {
                    crate::js_string::JsString::Utf16(units)
                });
            }
            if b < 0x20 {
                return Err("Unescaped control character in JSON string".to_owned());
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self
                    .peek()
                    .ok_or_else(|| "Unterminated JSON escape".to_owned())?;
                self.pos += 1;
                match esc {
                    b'"' => units.push(u16::from(b'"')),
                    b'\\' => units.push(u16::from(b'\\')),
                    b'/' => units.push(u16::from(b'/')),
                    b'b' => units.push(0x0008),
                    b'f' => units.push(0x000C),
                    b'n' => units.push(u16::from(b'\n')),
                    b'r' => units.push(u16::from(b'\r')),
                    b't' => units.push(u16::from(b'\t')),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if code >= 0x80 {
                            all_ascii = false;
                        }
                        units.push(code);
                    }
                    _ => return Err(format!("Invalid JSON escape `\\{}`", esc as char)),
                }
            } else if b < 0x80 {
                units.push(u16::from(b));
                self.pos += 1;
            } else {
                all_ascii = false;
                let ch = self.src[self.pos..].chars().next().unwrap();
                let mut buf = [0u16; 2];
                units.extend_from_slice(ch.encode_utf16(&mut buf));
                self.pos += ch.len_utf8();
            }
        }
        Err("Unterminated JSON string".to_owned())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let Some(slice) = self.bytes.get(self.pos..self.pos + 4) else {
            return Err("Short \\uXXXX escape in JSON".to_owned());
        };
        let mut val = 0u16;
        for &b in slice {
            let d = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => return Err("Invalid hex escape in JSON".to_owned()),
            };
            val = (val << 4) | d;
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err("Invalid JSON number".to_owned()),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("Invalid fractional part in JSON number".to_owned());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("Invalid exponent in JSON number".to_owned());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let n: f64 = self.src[start..self.pos]
            .parse()
            .map_err(|_| "Invalid JSON number".to_owned())?;
        Ok(JsValue::from_number(n))
    }
}
