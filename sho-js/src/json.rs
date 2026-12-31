//! ECMA-262 `JSON.parse` and cycle-detecting `JSON.stringify`.

use crate::fxhash::FxHashSet;
use crate::gc::ObjectKind;
use crate::intern::{SYM_EMPTY, SYM_TO_JSON};
use crate::js_string::{JsString, write_json_quoted_ascii};
use crate::runtime::Runtime;
use crate::value::{GcRef, JsResult, JsThrow, JsValue, SymId, format_number};

/// Serializes `val` to a JSON string, returning `Ok(None)` when top-level
/// serialization yields `undefined` (e.g. `undefined`, functions, symbols),
/// or `Err(JsThrow)` with `TypeError` set in `rt.pending_exception` on cycles.
pub fn stringify(rt: &mut Runtime, val: JsValue) -> JsResult<Option<String>> {
    serialize(rt, val, None, JsValue::UNDEFINED)
}

fn serialize(
    rt: &mut Runtime,
    val: JsValue,
    replacer: Option<JsValue>,
    holder: JsValue,
) -> JsResult<Option<String>> {
    let mut stack = FxHashSet::default();
    let mut out = String::with_capacity(64);
    if stringify_into(
        rt,
        val,
        holder,
        Key::Name(SYM_EMPTY),
        replacer,
        &mut stack,
        &mut out,
    )? {
        Ok(Some(out))
    } else {
        Ok(None)
    }
}

pub(crate) fn stringify_with_options(
    rt: &mut Runtime,
    value: JsValue,
    replacer: JsValue,
    space: JsValue,
) -> JsResult<JsValue> {
    // Coerce boxed values before any user toJSON callbacks run.
    let primitive = match space.as_object_ref().map(|r| &rt.heap.get_object(r).kind) {
        Some(ObjectKind::BoxedPrimitive(inner)) => *inner,
        _ => space,
    };
    let gap = if primitive.is_number() {
        vec![u16::from(b' '); (rt.to_number(space)? as usize).min(10)]
    } else if primitive.is_string() {
        let mut units = rt.to_js_string(space)?.to_utf16_vec();
        units.truncate(10);
        units
    } else {
        Vec::new()
    };
    let text = if rt.is_callable(replacer) {
        rt.with_shadow_scope(|rt| {
            let holder = rt.alloc_ordinary_object();
            rt.root_push(holder)?;
            rt.define_own_data_property(
                holder.as_object_ref().expect("ordinary object"),
                SYM_EMPTY,
                value,
                crate::gc::PropertyAttrs::DATA_DEFAULT,
            );
            serialize(rt, value, Some(replacer), holder)
        })?
    } else {
        stringify(rt, value)?
    };
    let Some(text) = text else {
        return Ok(JsValue::UNDEFINED);
    };
    if gap.is_empty() {
        return Ok(rt.alloc_string(text));
    }
    Ok(rt.alloc_string(indent_json(&text, &gap)))
}

// Format only the emitted JSON so getters and toJSON run once and the
// compact serializer pays no per-member cost. The gap can end in an
// unpaired surrogate after the required ten-code-unit truncation.
fn indent_json(text: &str, gap: &[u16]) -> JsString {
    let mut out = Vec::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    let mut indent = Vec::new();
    let mut quoted = false;
    let mut escaped = false;
    while let Some(ch) = chars.next() {
        if quoted {
            out.extend_from_slice(ch.encode_utf16(&mut [0; 2]));
            if !escaped && ch == '"' {
                quoted = false;
            }
            escaped = !escaped && ch == '\\';
            continue;
        }
        // Outside quoted strings the serializer emits only ASCII.
        match ch {
            '[' | '{' => {
                out.push(ch as u16);
                if matches!(chars.peek(), Some(']' | '}')) {
                    out.push(chars.next().unwrap() as u16);
                    continue;
                }
                indent.extend_from_slice(gap);
            }
            ']' | '}' => indent.truncate(indent.len() - gap.len()),
            ',' => out.push(ch as u16),
            ':' => {
                out.extend(": ".encode_utf16());
                continue;
            }
            _ => {
                quoted = ch == '"';
                out.push(ch as u16);
                continue;
            }
        }
        out.push(u16::from(b'\n'));
        out.extend_from_slice(&indent);
        if matches!(ch, ']' | '}') {
            out.push(ch as u16);
        }
    }
    JsString::from_utf16(out)
}

/// Writes an `i64` in base 10 directly into `out` without intermediate heap
/// allocation.
#[inline]
fn write_i64(n: i64, out: &mut String) {
    let mut buf = [0u8; 24];
    let neg = n < 0;
    let mut v = n.unsigned_abs();
    let mut pos = buf.len();
    if v == 0 {
        pos -= 1;
        buf[pos] = b'0';
    } else {
        while v > 0 {
            pos -= 1;
            buf[pos] = b'0' + (v % 10) as u8;
            v /= 10;
        }
    }
    if neg {
        pos -= 1;
        buf[pos] = b'-';
    }
    // SAFETY: `buf[pos..]` contains strictly ASCII digits and optional leading '-'.
    let s = unsafe { std::str::from_utf8_unchecked(&buf[pos..]) };
    out.push_str(s);
}

/// Parses a canonical ECMA-262 array index (`0..=u32::MAX - 1`, no leading zero
/// except `"0"`).
#[inline]
fn parse_array_index_bytes(b: &[u8]) -> Option<u32> {
    if b.is_empty() || b.len() > 10 || !b[0].is_ascii_digit() {
        return None;
    }
    if b.len() > 1 && b[0] == b'0' {
        return None;
    }
    let mut acc = 0u64;
    for &c in b {
        if !c.is_ascii_digit() {
            return None;
        }
        acc = acc * 10 + u64::from(c - b'0');
    }
    if acc < u64::from(u32::MAX) {
        Some(acc as u32)
    } else {
        None
    }
}

#[inline]
fn write_sym_json_quoted(rt: &Runtime, sym: SymId, out: &mut String) {
    let raw = rt.interner.raw_bytes(sym);
    if raw.is_ascii() {
        // SAFETY: Checked `is_ascii()` above.
        let s = unsafe { std::str::from_utf8_unchecked(raw) };
        write_json_quoted_ascii(s, out);
    } else {
        rt.interner.get_js_string(sym).write_json_quoted(out);
    }
}

enum Key {
    Name(SymId),
    Index(usize),
}

fn stringify_into(
    rt: &mut Runtime,
    mut val: JsValue,
    holder: JsValue,
    key: Key,
    replacer: Option<JsValue>,
    stack: &mut FxHashSet<GcRef>,
    out: &mut String,
) -> JsResult<bool> {
    let mut rt = rt.shadow_scope();
    rt.root_push(val)?;
    let method = if val.as_object_ref().is_some() || val.is_bigint() {
        rt.get_property_sym(val, SYM_TO_JSON)?
    } else {
        JsValue::UNDEFINED
    };
    // Materialize the string key only if user code can observe it.
    if rt.is_callable(method) || replacer.is_some() {
        rt.root_push(method)?;
        let name = match key {
            Key::Name(sym) => rt.interner.get_js_string(sym),
            Key::Index(i) => i.to_string().into(),
        };
        let name = rt.alloc_string(name);
        rt.root_push(name)?;
        if rt.is_callable(method) {
            val = rt.call_value(method, val, &[name])?;
            rt.root_push(val)?;
        }
        if let Some(callback) = replacer {
            val = rt.call_value(callback, holder, &[name, val])?;
            rt.root_push(val)?;
        }
    }
    stringify_value_rooted(&mut rt, val, replacer, stack, out)
}

fn stringify_value_rooted(
    rt: &mut Runtime,
    val: JsValue,
    replacer: Option<JsValue>,
    stack: &mut FxHashSet<GcRef>,
    out: &mut String,
) -> JsResult<bool> {
    if val.is_null() {
        out.push_str("null");
        return Ok(true);
    }
    if let Some(b) = val.as_bool() {
        out.push_str(if b { "true" } else { "false" });
        return Ok(true);
    }
    if let Some(n) = val.as_number() {
        if !n.is_finite() {
            out.push_str("null");
        } else if n == 0.0 {
            out.push('0');
        } else if n.fract() == 0.0 && n.abs() < 1e15 {
            write_i64(n as i64, out);
        } else {
            out.push_str(&format_number(n));
        }
        return Ok(true);
    }
    if let Some(s_ref) = val.as_string_ref() {
        rt.heap.get_string(s_ref).write_json_quoted(out);
        return Ok(true);
    }
    if val.is_bigint() {
        rt.throw_type_error("Do not know how to serialize a BigInt");
        return Err(JsThrow);
    }
    if val.is_undefined() || val.is_symbol() {
        return Ok(false);
    }

    let Some(obj_ref) = val.as_object_ref() else {
        return Ok(false);
    };
    if rt.heap.get_object(obj_ref).is_callable() {
        return Ok(false);
    }
    if let ObjectKind::BoxedPrimitive(inner) = rt.heap.get_object(obj_ref).kind {
        return stringify_value_rooted(rt, inner, replacer, stack, out);
    }

    if stack.len() >= MAX_JSON_DEPTH {
        rt.throw_range_error("JSON nesting depth exceeded");
        return Err(JsThrow);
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
            Ok(n) if n > 0.0 && n.is_finite() => {
                let t = n.trunc();
                if t > 16_777_216.0 {
                    stack.remove(&obj_ref);
                    rt.throw_range_error("Invalid string length");
                    return Err(JsThrow);
                }
                t as usize
            }
            Ok(_) => 0,
            Err(JsThrow) => {
                stack.remove(&obj_ref);
                return Err(JsThrow);
            }
        };
        out.push('[');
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
            match stringify_into(rt, elem, val, Key::Index(i), replacer, stack, out) {
                Ok(true) => {}
                Ok(false) => out.push_str("null"),
                Err(JsThrow) => {
                    stack.remove(&obj_ref);
                    return Err(JsThrow);
                }
            }
        }
        out.push(']');
        Ok(true)
    } else if matches!(rt.heap.get_object(obj_ref).kind, ObjectKind::Ordinary) {
        // Fast path for ordinary objects: snapshot `SymId` + slot metadata from
        // the object's shape without allocating/cloning key `JsString`s or
        // re-interning them. Falls back to `get_property_sym` if a getter or
        // nested `toJSON()` mutates the object's shape mid-traversal.
        let snap_shape = rt.heap.get_object(obj_ref).shape;
        let shape_props = rt.heap.get_object(obj_ref).own_props_vec(&rt.shapes);
        let mut idx_props: Vec<(u32, SymId, usize, bool)> = Vec::new();
        let mut str_props: Vec<(SymId, usize, bool)> = Vec::with_capacity(shape_props.len());
        for p in &shape_props {
            if p.key.is_symbol() || !p.attrs.enumerable() {
                continue;
            }
            let is_acc = p.attrs.is_accessor();
            let raw = rt.interner.raw_bytes(p.key);
            if let Some(idx) = parse_array_index_bytes(raw) {
                idx_props.push((idx, p.key, p.slot as usize, is_acc));
            } else {
                str_props.push((p.key, p.slot as usize, is_acc));
            }
        }
        if !idx_props.is_empty() {
            idx_props.sort_unstable_by_key(|&(idx, _, _, _)| idx);
        }
        out.push('{');
        let mut first = true;
        for (_, sym, slot, is_acc) in idx_props
            .into_iter()
            .chain(str_props.into_iter().map(|(k, s, a)| (0, k, s, a)))
        {
            let prop_val = if !is_acc
                && snap_shape != crate::gc::ShapeTable::DICT
                && rt.heap.get_object(obj_ref).shape == snap_shape
            {
                rt.heap.get_object(obj_ref).slots[slot]
            } else {
                match rt.get_property_sym(val, sym) {
                    Ok(v) => v,
                    Err(JsThrow) => {
                        stack.remove(&obj_ref);
                        return Err(JsThrow);
                    }
                }
            };
            let checkpoint = out.len();
            if !first {
                out.push(',');
            }
            write_sym_json_quoted(rt, sym, out);
            out.push(':');
            match stringify_into(rt, prop_val, val, Key::Name(sym), replacer, stack, out) {
                Ok(true) => {
                    first = false;
                }
                Ok(false) => {
                    out.truncate(checkpoint);
                }
                Err(JsThrow) => {
                    stack.remove(&obj_ref);
                    return Err(JsThrow);
                }
            }
        }
        out.push('}');
        Ok(true)
    } else {
        // Exotic objects (`Proxy`, `HostObject`, `TypedArray`, etc.): honor
        // full `own_enumerable_keys` MOP traps.
        let key_names = match rt.own_enumerable_keys(obj_ref) {
            Ok(k) => k,
            Err(JsThrow) => {
                stack.remove(&obj_ref);
                return Err(JsThrow);
            }
        };
        let keys: Vec<(JsString, SymId)> = key_names
            .into_iter()
            .map(|k| {
                let sym = rt.interner.intern_js_string(&k);
                (k, sym)
            })
            .collect();
        out.push('{');
        let mut first = true;
        for (key_str, sym) in keys {
            let prop_val = match rt.get_property_sym(val, sym) {
                Ok(v) => v,
                Err(JsThrow) => {
                    stack.remove(&obj_ref);
                    return Err(JsThrow);
                }
            };
            let checkpoint = out.len();
            if !first {
                out.push(',');
            }
            key_str.write_json_quoted(out);
            out.push(':');
            match stringify_into(rt, prop_val, val, Key::Name(sym), replacer, stack, out) {
                Ok(true) => {
                    first = false;
                }
                Ok(false) => {
                    out.truncate(checkpoint);
                }
                Err(JsThrow) => {
                    stack.remove(&obj_ref);
                    return Err(JsThrow);
                }
            }
        }
        out.push('}');
        Ok(true)
    };

    stack.remove(&obj_ref);
    res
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

enum ParsedJsonString<'a> {
    AsciiBorrowed(&'a str),
    Owned(JsString),
}

impl<'a> JsonParser<'a> {
    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    #[inline]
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
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(JsValue::NULL)
                } else {
                    Err("Invalid JSON token".to_owned())
                }
            }
            b't' => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(JsValue::TRUE)
                } else {
                    Err("Invalid JSON token".to_owned())
                }
            }
            b'f' => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(JsValue::FALSE)
                } else {
                    Err("Invalid JSON token".to_owned())
                }
            }
            b'"' => {
                let s = match self.parse_string_fast()? {
                    ParsedJsonString::AsciiBorrowed(raw) => {
                        JsString::from_ascii_bytes(raw.as_bytes())
                    }
                    ParsedJsonString::Owned(owned) => owned,
                };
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
        let res = self.parse_array_inner(rt);
        self.depth -= 1;
        res
    }

    fn parse_array_inner(&mut self, rt: &mut Runtime) -> Result<JsValue, String> {
        let mut rt = rt.shadow_scope();
        let arr_val = rt.alloc_array(Vec::new());
        if rt.try_root_push(arr_val).is_none() {
            return Err("Shadow stack overflow during JSON.parse".to_owned());
        }
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(arr_val);
        }
        let arr_ref = arr_val.as_object_ref().expect("array object");
        loop {
            let elem = self.parse_value(&mut rt)?;
            if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(arr_ref).kind {
                elems.push(elem);
            }
            rt.heap.charge_bytes(8);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err("Expected `,` or `]` in JSON array".to_owned()),
            }
        }
        Ok(arr_val)
    }

    fn parse_object(&mut self, rt: &mut Runtime) -> Result<JsValue, String> {
        self.pos += 1; // '{'
        self.depth += 1;
        let res = self.parse_object_inner(rt);
        self.depth -= 1;
        res
    }

    fn parse_object_inner(&mut self, rt: &mut Runtime) -> Result<JsValue, String> {
        let mut rt = rt.shadow_scope();
        let obj_val = rt.alloc_ordinary_object();
        if rt.try_root_push(obj_val).is_none() {
            return Err("Shadow stack overflow during JSON.parse".to_owned());
        }
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(obj_val);
        }
        let obj_ref = obj_val.as_object_ref().expect("ordinary object");
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err("Expected string key in JSON object".to_owned());
            }
            let sym = match self.parse_string_fast()? {
                ParsedJsonString::AsciiBorrowed(raw) => rt.interner.intern(raw),
                ParsedJsonString::Owned(k) => rt.interner.intern_js_string(&k),
            };
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err("Expected `:` after JSON object key".to_owned());
            }
            self.pos += 1;
            let val = self.parse_value(&mut rt)?;
            rt.define_own_data_property(obj_ref, sym, val, crate::gc::PropertyAttrs::DATA_DEFAULT);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err("Expected `,` or `}` in JSON object".to_owned()),
            }
        }
        Ok(obj_val)
    }

    /// Scans an unescaped pure-ASCII JSON string without allocating; falls back
    /// to [`Self::parse_string_slow`] if an escape or non-ASCII byte appears.
    #[inline]
    fn parse_string_fast(&mut self) -> Result<ParsedJsonString<'a>, String> {
        let start = self.pos + 1; // skip opening '"'
        let bytes = self.bytes;
        let mut i = start;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'"' {
                self.pos = i + 1;
                return Ok(ParsedJsonString::AsciiBorrowed(&self.src[start..i]));
            }
            if b < 0x20 {
                return Err("Unescaped control character in JSON string".to_owned());
            }
            if b == b'\\' || b >= 0x80 {
                return self.parse_string_slow(start, i);
            }
            i += 1;
        }
        Err("Unterminated JSON string".to_owned())
    }

    fn parse_string_slow(
        &mut self,
        start: usize,
        first_special: usize,
    ) -> Result<ParsedJsonString<'a>, String> {
        let mut units: Vec<u16> = Vec::with_capacity((first_special - start) + 16);
        for &b in &self.bytes[start..first_special] {
            units.push(u16::from(b));
        }
        self.pos = first_special;
        let mut all_ascii = true;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                let js = if all_ascii {
                    JsString::from_utf16(units)
                } else {
                    JsString::Utf16(units)
                };
                return Ok(ParsedJsonString::Owned(js));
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
        let neg = if self.peek() == Some(b'-') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut int_acc = 0u64;
        let mut int_digits: usize;
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                int_digits = 1;
            }
            Some(b'1'..=b'9') => {
                int_acc = u64::from(self.bytes[self.pos] - b'0');
                int_digits = 1;
                self.pos += 1;
                while let Some(d @ b'0'..=b'9') = self.peek() {
                    if int_digits < 15 {
                        int_acc = int_acc * 10 + u64::from(d - b'0');
                    }
                    int_digits += 1;
                    self.pos += 1;
                }
            }
            _ => return Err("Invalid JSON number".to_owned()),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("Invalid fractional part in JSON number".to_owned());
            }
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
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("Invalid exponent in JSON number".to_owned());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if !is_float && int_digits <= 15 {
            let n = if neg {
                -(int_acc as f64)
            } else {
                int_acc as f64
            };
            return Ok(JsValue::from_number(n));
        }
        let n: f64 = self.src[start..self.pos]
            .parse()
            .map_err(|_| "Invalid JSON number".to_owned())?;
        Ok(JsValue::from_number(n))
    }
}
