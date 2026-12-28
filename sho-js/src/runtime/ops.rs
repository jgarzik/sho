//! ECMAScript abstract type conversions, equality comparisons, and binary/unary operators.

use crate::gc::{JsFunction, ObjectKind};
use crate::intern::{SYM_MESSAGE, SYM_NAME, SYM_TO_STRING, SYM_VALUE_OF, SYM_WK_TO_PRIMITIVE};
use crate::runtime::{Runtime, ToPrimitiveHint};
use crate::value::{
    GcRef, JsResult, JsThrow, JsValue, TAG_BIGINT, TAG_BOOL, TAG_EMPTY, TAG_NULL, TAG_OBJECT,
    TAG_STRING, TAG_SYMBOL, TAG_UNDEFINED, format_number, string_to_number, to_int32, to_uint32,
};

impl Runtime {
    // -----------------------------------------------------------------------
    // ECMAScript Type Conversions & Equality
    // -----------------------------------------------------------------------

    #[inline]
    pub fn is_callable(&self, val: JsValue) -> bool {
        val.as_object_ref()
            .is_some_and(|r| self.heap.get_object(r).is_callable())
    }

    /// ECMA-262 ES2023 `CanBeHeldWeakly(v)`: any Object or non-registered Symbol.
    #[inline]
    pub fn can_be_held_weakly(&self, val: JsValue) -> Option<crate::gc::WeakKey> {
        if let Some(r) = val.as_object_ref() {
            return Some(crate::gc::WeakKey::Object(r));
        }
        if let Some(sym_id) = val.as_symbol_id()
            && !self.symbol_registry_rev.contains_key(&sym_id)
        {
            return Some(crate::gc::WeakKey::Symbol(sym_id));
        }
        None
    }

    pub fn is_constructor(&self, val: JsValue) -> bool {
        let Some(r) = val.as_object_ref() else {
            return false;
        };
        match &self.heap.get_object(r).kind {
            ObjectKind::Function(JsFunction::Compiled(cf)) => cf.is_constructor(),
            ObjectKind::Function(JsFunction::Bytecode(bf)) => bf.is_constructor,
            ObjectKind::Function(JsFunction::Native { is_constructor, .. })
            | ObjectKind::Function(JsFunction::HostExt { is_constructor, .. }) => *is_constructor,
            ObjectKind::Function(JsFunction::Bound(b)) => {
                self.is_constructor(JsValue::from_object(b.target))
            }
            ObjectKind::Proxy(p) => p.is_constructor,
            _ => false,
        }
    }

    #[inline]
    pub fn typeof_str(&self, val: JsValue) -> &'static str {
        if val.is_number() {
            return "number";
        }
        match val.hi_tag() {
            TAG_UNDEFINED => "undefined",
            TAG_NULL => "object",
            TAG_BOOL => "boolean",
            TAG_STRING => "string",
            TAG_BIGINT => "bigint",
            TAG_SYMBOL => "symbol",
            TAG_OBJECT => {
                if self.is_callable(val) {
                    "function"
                } else {
                    "object"
                }
            }
            _ => "undefined",
        }
    }

    #[inline]
    pub fn to_boolean(&self, val: JsValue) -> bool {
        if let Some(i) = val.as_int() {
            return i != 0;
        }
        if val.is_f64() {
            let n = f64::from_bits(val.to_bits());
            return n != 0.0 && !n.is_nan();
        }
        match val.hi_tag() {
            TAG_UNDEFINED | TAG_NULL | TAG_EMPTY => false,
            TAG_BOOL => val.lo_u32() != 0,
            TAG_STRING => !self.heap.get_string(GcRef(val.lo_u32())).is_empty(),
            TAG_BIGINT => !self.heap.get_bigint(GcRef(val.lo_u32())).is_zero(),
            TAG_OBJECT | TAG_SYMBOL => true,
            _ => false,
        }
    }

    /// ECMA-262 `ToPrimitive(val, hint)` honoring `Symbol.toPrimitive`.
    pub fn to_primitive_hint(&mut self, val: JsValue, hint: ToPrimitiveHint) -> JsResult<JsValue> {
        if !val.is_object() {
            return Ok(val);
        }
        let saved_sp = self.shadow.sp();
        self.root_push(val)?;
        let exotic = match self.get_method(val, SYM_WK_TO_PRIMITIVE) {
            Ok(m) => m,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if let Some(method) = exotic {
            if self.root_push(method).is_err() {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
            let hint_val = self.alloc_string(hint.as_str().to_owned());
            let res = self.call_value(method, val, &[hint_val]);
            self.shadow.pop_to(saved_sp);
            let res = res?;
            if !res.is_object() {
                return Ok(res);
            }
            self.throw_type_error("Cannot convert object to primitive value");
            return Err(JsThrow);
        }
        let prefer_string = hint == ToPrimitiveHint::String;
        let methods = if prefer_string {
            [SYM_TO_STRING, SYM_VALUE_OF]
        } else {
            [SYM_VALUE_OF, SYM_TO_STRING]
        };
        for sym in methods {
            let method = match self.get_property_sym(val, sym) {
                Ok(m) => m,
                Err(JsThrow) => {
                    self.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            if self.is_callable(method) {
                let res = match self.call_value(method, val, &[]) {
                    Ok(r) => r,
                    Err(JsThrow) => {
                        self.shadow.pop_to(saved_sp);
                        return Err(JsThrow);
                    }
                };
                if !res.is_object() {
                    self.shadow.pop_to(saved_sp);
                    return Ok(res);
                }
            }
        }
        self.shadow.pop_to(saved_sp);
        self.throw_type_error("Cannot convert object to primitive value");
        Err(JsThrow)
    }

    pub fn to_number(&mut self, val: JsValue) -> JsResult<f64> {
        if let Some(n) = val.as_number() {
            return Ok(n);
        }
        match val.hi_tag() {
            TAG_UNDEFINED => Ok(f64::NAN),
            TAG_NULL => Ok(0.0),
            TAG_BOOL => Ok(if val.lo_u32() != 0 { 1.0 } else { 0.0 }),
            TAG_STRING => {
                let s = self.heap.get_string(GcRef(val.lo_u32()));
                if let Some(ascii) = s.as_ascii_str() {
                    Ok(string_to_number(ascii))
                } else {
                    Ok(string_to_number(&s.to_rust_string_lossy()))
                }
            }
            TAG_BIGINT => {
                self.throw_type_error("Cannot convert a BigInt value to a number");
                Err(JsThrow)
            }
            TAG_SYMBOL => {
                self.throw_type_error("Cannot convert a Symbol value to a number");
                Err(JsThrow)
            }
            TAG_OBJECT => {
                let prim = self.to_primitive_hint(val, ToPrimitiveHint::Number)?;
                self.to_number(prim)
            }
            _ => Ok(f64::NAN),
        }
    }

    /// ECMA-262 `ToNumeric(value)`: returns a Number or BigInt `JsValue`.
    pub fn to_numeric(&mut self, val: JsValue) -> JsResult<JsValue> {
        if val.is_number() || val.is_bigint() {
            return Ok(val);
        }
        let prim = self.to_primitive_hint(val, ToPrimitiveHint::Number)?;
        if prim.is_bigint() {
            return Ok(prim);
        }
        Ok(JsValue::from_number(self.to_number(prim)?))
    }

    /// ECMA-262 `ToBigInt(argument)`.
    pub fn to_bigint(&mut self, val: JsValue) -> JsResult<crate::bigint::JsBigInt> {
        let prim = self.to_primitive_hint(val, ToPrimitiveHint::Number)?;
        if let Some(br) = prim.as_bigint_ref() {
            return Ok(self.heap.get_bigint(br).clone());
        }
        if let Some(b) = prim.as_bool() {
            return Ok(if b {
                crate::bigint::JsBigInt::one()
            } else {
                crate::bigint::JsBigInt::zero()
            });
        }
        if let Some(sr) = prim.as_string_ref() {
            let s = self.heap.get_string(sr).to_rust_string_lossy();
            if let Some(bi) = crate::bigint::JsBigInt::parse_js_string(&s) {
                return Ok(bi);
            }
            self.throw_syntax_error(&format!("Cannot convert {s} to a BigInt"));
            return Err(JsThrow);
        }
        self.throw_type_error("Cannot convert value to a BigInt");
        Err(JsThrow)
    }

    pub fn to_js_string(&mut self, val: JsValue) -> JsResult<crate::js_string::JsString> {
        if let Some(i) = val.as_int() {
            let mut buf = [0u8; 24];
            let s = fmt_i64_stack(i, &mut buf);
            return Ok(crate::js_string::JsString::from_ascii_bytes(s.as_bytes()));
        }
        if val.is_f64() {
            return Ok(crate::js_string::JsString::from_rust(format_number(
                f64::from_bits(val.to_bits()),
            )));
        }
        match val.hi_tag() {
            TAG_UNDEFINED => Ok(crate::js_string::JsString::from_ascii_bytes(b"undefined")),
            TAG_NULL => Ok(crate::js_string::JsString::from_ascii_bytes(b"null")),
            TAG_BOOL => Ok(crate::js_string::JsString::from_ascii_bytes(
                if val.lo_u32() != 0 {
                    b"true" as &[u8]
                } else {
                    b"false"
                },
            )),
            TAG_STRING => Ok(self.heap.get_string(GcRef(val.lo_u32())).clone()),
            TAG_BIGINT => Ok(crate::js_string::JsString::from_rust(
                self.heap
                    .get_bigint(GcRef(val.lo_u32()))
                    .to_radix_string(10),
            )),
            TAG_SYMBOL => {
                self.throw_type_error("Cannot convert a Symbol value to a string");
                Err(JsThrow)
            }
            TAG_OBJECT => {
                let prim = self.to_primitive_hint(val, ToPrimitiveHint::String)?;
                self.to_js_string(prim)
            }
            _ => Ok(crate::js_string::JsString::from_ascii_bytes(b"undefined")),
        }
    }

    pub fn to_string_rust(&mut self, val: JsValue) -> JsResult<String> {
        if let Some(i) = val.as_int() {
            return Ok(i.to_string());
        }
        if val.is_f64() {
            return Ok(format_number(f64::from_bits(val.to_bits())));
        }
        match val.hi_tag() {
            TAG_UNDEFINED => Ok("undefined".to_owned()),
            TAG_NULL => Ok("null".to_owned()),
            TAG_BOOL => Ok(if val.lo_u32() != 0 { "true" } else { "false" }.to_owned()),
            TAG_STRING => Ok(self
                .heap
                .get_string(GcRef(val.lo_u32()))
                .to_rust_string_lossy()),
            TAG_BIGINT => Ok(self
                .heap
                .get_bigint(GcRef(val.lo_u32()))
                .to_radix_string(10)),
            TAG_SYMBOL => {
                self.throw_type_error("Cannot convert a Symbol value to a string");
                Err(JsThrow)
            }
            TAG_OBJECT => {
                let prim = self.to_primitive_hint(val, ToPrimitiveHint::String)?;
                self.to_string_rust(prim)
            }
            _ => Ok("undefined".to_owned()),
        }
    }

    /// Non-throwing display formatting used by `eval_ipc` top-level output and `console.log`.
    pub fn format_display(&mut self, val: JsValue) -> String {
        if let Some(sym_id) = val.as_symbol_id() {
            return self.symbol_descriptive_string(sym_id);
        }
        if self.exiting {
            if let Some(s) = val.as_string_ref() {
                return self.heap.get_string(s).to_rust_string_lossy();
            }
            if let Some(obj_ref) = val.as_object_ref() {
                let obj = self.heap.get_object(obj_ref);
                let read_str = |sym| {
                    obj.lookup_prop(&self.shapes, sym)
                        .filter(|p| !p.attrs.is_accessor())
                        .and_then(|p| obj.slots.get(p.slot as usize))
                        .and_then(|v| v.as_string_ref())
                        .map(|s| self.heap.get_string(s).to_rust_string_lossy())
                };
                match (read_str(SYM_NAME), read_str(SYM_MESSAGE)) {
                    (Some(n), Some(m)) => {
                        return if m.is_empty() { n } else { format!("{n}: {m}") };
                    }
                    (None, Some(m)) => return m,
                    (Some(n), None) => return n,
                    (None, None) => {}
                }
            }
            return "[object Object]".to_owned();
        }
        let saved_sp = self.shadow.sp();
        let saved_exc = self.pending_exception;
        if self.try_root_push(saved_exc).is_none() || self.try_root_push(val).is_none() {
            self.shadow.pop_to(saved_sp);
            return "[object Object]".to_owned();
        }
        self.pending_exception = JsValue::UNDEFINED;
        let out = match self.to_string_rust(val) {
            Ok(s) => s,
            Err(JsThrow) => "[object Object]".to_owned(),
        };
        self.pending_exception = saved_exc;
        self.shadow.pop_to(saved_sp);
        out
    }

    pub fn strict_eq(&self, a: JsValue, b: JsValue) -> bool {
        if a.is_number() && b.is_number() {
            if a.is_int() && b.is_int() {
                return a.to_bits() == b.to_bits();
            }
            return a.as_number().unwrap() == b.as_number().unwrap();
        }
        if a.hi_tag() != b.hi_tag() {
            return false;
        }
        match a.hi_tag() {
            TAG_UNDEFINED | TAG_NULL => true,
            TAG_BOOL | TAG_OBJECT | TAG_SYMBOL => a.to_bits() == b.to_bits(),
            TAG_STRING => {
                self.heap.get_string(GcRef(a.lo_u32())) == self.heap.get_string(GcRef(b.lo_u32()))
            }
            TAG_BIGINT => {
                self.heap.get_bigint(GcRef(a.lo_u32())) == self.heap.get_bigint(GcRef(b.lo_u32()))
            }
            _ => false,
        }
    }

    pub fn same_value(&self, a: JsValue, b: JsValue) -> bool {
        if a.is_number() && b.is_number() {
            if a.is_int() && b.is_int() {
                return a.to_bits() == b.to_bits();
            }
            let na = a.as_number().unwrap();
            let nb = b.as_number().unwrap();
            if na.is_nan() && nb.is_nan() {
                return true;
            }
            return na.to_bits() == nb.to_bits();
        }
        self.strict_eq(a, b)
    }

    #[inline]
    pub fn same_value_zero(&self, a: JsValue, b: JsValue) -> bool {
        if a.to_bits() == b.to_bits() {
            return true;
        }
        if a.is_number() && b.is_number() {
            if a.is_int() && b.is_int() {
                return a.to_bits() == b.to_bits();
            }
            let na = a.as_number().unwrap();
            let nb = b.as_number().unwrap();
            if na.is_nan() && nb.is_nan() {
                return true;
            }
            return na == nb;
        }
        self.strict_eq(a, b)
    }

    /// Computes a deterministic hash strictly consistent with [`Self::same_value_zero`]:
    /// if `same_value_zero(a, b)` is true, `hash_same_value_zero(a) == hash_same_value_zero(b)`.
    #[inline]
    pub fn hash_same_value_zero(&self, v: JsValue) -> u64 {
        #[inline]
        const fn splitmix64(mut x: u64) -> u64 {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        }
        if v.is_number() {
            let bits = if let Some(i) = v.as_int() {
                if i == 0 { 0u64 } else { (i as f64).to_bits() }
            } else {
                let n = v.as_number().unwrap();
                if n.is_nan() {
                    0x7ff8_0000_0000_0000u64
                } else if n == 0.0 {
                    0u64
                } else {
                    n.to_bits()
                }
            };
            return splitmix64(bits ^ 0x4e55_4d42_4552_0001);
        }
        if let Some(s_ref) = v.as_string_ref() {
            let h = self.heap.get_string(s_ref).hash_fnv1a();
            return splitmix64(h ^ 0x5354_5249_4e47_0002);
        }
        if let Some(b_ref) = v.as_bigint_ref() {
            let h = self.heap.get_bigint(b_ref).hash_fnv1a();
            return splitmix64(h ^ 0x4249_4749_4e54_0003);
        }
        splitmix64(v.to_bits())
    }

    pub fn abstract_eq(&mut self, a: JsValue, b: JsValue) -> JsResult<bool> {
        if a.is_number() && b.is_number() {
            return Ok(self.strict_eq(a, b));
        }
        if !a.is_number() && !b.is_number() && a.hi_tag() == b.hi_tag() {
            return Ok(self.strict_eq(a, b));
        }
        if (a.is_null() && b.is_undefined()) || (a.is_undefined() && b.is_null()) {
            return Ok(true);
        }
        if a.is_number() && b.is_string() {
            let nb = self.to_number(b)?;
            return Ok(a.as_number().unwrap() == nb);
        }
        if a.is_string() && b.is_number() {
            let na = self.to_number(a)?;
            return Ok(na == b.as_number().unwrap());
        }
        if let (Some(br), Some(sr)) = (a.as_bigint_ref(), b.as_string_ref()) {
            let s = self.heap.get_string(sr).to_rust_string_lossy();
            return Ok(crate::bigint::JsBigInt::parse_js_string(&s)
                .is_some_and(|bi| *self.heap.get_bigint(br) == bi));
        }
        if let (Some(sr), Some(br)) = (a.as_string_ref(), b.as_bigint_ref()) {
            let s = self.heap.get_string(sr).to_rust_string_lossy();
            return Ok(crate::bigint::JsBigInt::parse_js_string(&s)
                .is_some_and(|bi| bi == *self.heap.get_bigint(br)));
        }
        if let (Some(br), Some(nb)) = (a.as_bigint_ref(), b.as_number()) {
            return Ok(self.heap.get_bigint(br).cmp_f64(nb) == Some(std::cmp::Ordering::Equal));
        }
        if let (Some(na), Some(br)) = (a.as_number(), b.as_bigint_ref()) {
            return Ok(self.heap.get_bigint(br).cmp_f64(na) == Some(std::cmp::Ordering::Equal));
        }
        if let Some(ba) = a.as_bool() {
            let na = JsValue::from_i32(i32::from(ba));
            return self.abstract_eq(na, b);
        }
        if let Some(bb) = b.as_bool() {
            let nb = JsValue::from_i32(i32::from(bb));
            return self.abstract_eq(a, nb);
        }
        if (a.is_string() || a.is_number() || a.is_bigint() || a.is_symbol()) && b.is_object() {
            let pb = self.to_primitive_hint(b, ToPrimitiveHint::Default)?;
            return self.abstract_eq(a, pb);
        }
        if a.is_object() && (b.is_string() || b.is_number() || b.is_bigint() || b.is_symbol()) {
            let pa = self.to_primitive_hint(a, ToPrimitiveHint::Default)?;
            return self.abstract_eq(pa, b);
        }
        Ok(false)
    }

    // -----------------------------------------------------------------------
    // Operators
    // -----------------------------------------------------------------------

    pub fn op_add(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        if let (Some(a), Some(b)) = (lhs.as_number(), rhs.as_number()) {
            return Ok(JsValue::from_number(a + b));
        }
        // Fast zero-temporary paths for common String + String / String + Int50 concatenations.
        if let (Some(ls_ref), Some(rs_ref)) = (lhs.as_string_ref(), rhs.as_string_ref()) {
            let out = self
                .heap
                .get_string(ls_ref)
                .concat(self.heap.get_string(rs_ref));
            return Ok(self.alloc_string(out));
        }
        if let (Some(ls_ref), Some(ri)) = (lhs.as_string_ref(), rhs.as_int()) {
            let mut buf = [0u8; 24];
            let num_s = fmt_i64_stack(ri, &mut buf);
            let out = self.heap.get_string(ls_ref).concat_ascii_str(num_s);
            return Ok(self.alloc_string(out));
        }
        if let (Some(li), Some(rs_ref)) = (lhs.as_int(), rhs.as_string_ref()) {
            let mut buf = [0u8; 24];
            let num_s = fmt_i64_stack(li, &mut buf);
            let out =
                crate::js_string::JsString::prepend_ascii_str(num_s, self.heap.get_string(rs_ref));
            return Ok(self.alloc_string(out));
        }
        let saved_sp = self.shadow.sp();
        let lp = self.to_primitive_hint(lhs, ToPrimitiveHint::Default)?;
        self.root_push(lp)?;
        let rp = match self.to_primitive_hint(rhs, ToPrimitiveHint::Default) {
            Ok(v) => v,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if self.root_push(rp).is_err() {
            self.shadow.pop_to(saved_sp);
            return Err(JsThrow);
        }
        let res = if lp.is_string() || rp.is_string() {
            let ls = self.to_js_string(lp);
            let rs = ls.and_then(|ls| self.to_js_string(rp).map(|rs| (ls, rs)));
            rs.map(|(ls, rs)| {
                let out = ls.concat(&rs);
                self.alloc_string(out)
            })
        } else {
            self.to_numeric(lp).and_then(|a| {
                self.to_numeric(rp).and_then(|b| {
                    if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
                        let sum = self.heap.get_bigint(la).add(self.heap.get_bigint(rb));
                        Ok(self.alloc_bigint(sum))
                    } else if a.is_bigint() || b.is_bigint() {
                        self.throw_type_error(
                            "Cannot mix BigInt and other types, use explicit conversions",
                        );
                        Err(JsThrow)
                    } else {
                        Ok(JsValue::from_number(
                            a.as_number().unwrap() + b.as_number().unwrap(),
                        ))
                    }
                })
            })
        };
        self.shadow.pop_to(saved_sp);
        res
    }

    fn pair_numeric(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<(JsValue, JsValue)> {
        let a = self.to_numeric(lhs)?;
        let saved = self.shadow.sp();
        self.root_push(a)?;
        let b = match self.to_numeric(rhs) {
            Ok(v) => v,
            Err(JsThrow) => {
                self.shadow.pop_to(saved);
                return Err(JsThrow);
            }
        };
        self.shadow.pop_to(saved);
        if a.is_bigint() != b.is_bigint() {
            self.throw_type_error("Cannot mix BigInt and other types, use explicit conversions");
            return Err(JsThrow);
        }
        Ok((a, b))
    }

    pub fn op_neg(&mut self, val: JsValue) -> JsResult<JsValue> {
        let n = self.to_numeric(val)?;
        if let Some(br) = n.as_bigint_ref() {
            let neg = self.heap.get_bigint(br).negate();
            return Ok(self.alloc_bigint(neg));
        }
        Ok(JsValue::from_number(-n.as_number().unwrap()))
    }

    pub fn op_sub(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            let out = self.heap.get_bigint(la).sub(self.heap.get_bigint(rb));
            return Ok(self.alloc_bigint(out));
        }
        Ok(JsValue::from_number(
            a.as_number().unwrap() - b.as_number().unwrap(),
        ))
    }

    pub fn op_mul(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            return match self.heap.get_bigint(la).mul(self.heap.get_bigint(rb)) {
                Ok(out) => Ok(self.alloc_bigint(out)),
                Err(msg) => {
                    self.throw_range_error(msg);
                    Err(JsThrow)
                }
            };
        }
        Ok(JsValue::from_number(
            a.as_number().unwrap() * b.as_number().unwrap(),
        ))
    }

    pub fn op_div(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            return match self.heap.get_bigint(la).div_rem(self.heap.get_bigint(rb)) {
                Ok((q, _)) => Ok(self.alloc_bigint(q)),
                Err(msg) => {
                    self.throw_range_error(msg);
                    Err(JsThrow)
                }
            };
        }
        Ok(JsValue::from_number(
            a.as_number().unwrap() / b.as_number().unwrap(),
        ))
    }

    pub fn op_mod(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            return match self.heap.get_bigint(la).div_rem(self.heap.get_bigint(rb)) {
                Ok((_, r)) => Ok(self.alloc_bigint(r)),
                Err(msg) => {
                    self.throw_range_error(msg);
                    Err(JsThrow)
                }
            };
        }
        Ok(JsValue::from_number(
            a.as_number().unwrap() % b.as_number().unwrap(),
        ))
    }

    pub fn op_pow(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            return match self.heap.get_bigint(la).pow(self.heap.get_bigint(rb)) {
                Ok(out) => Ok(self.alloc_bigint(out)),
                Err(msg) => {
                    self.throw_range_error(msg);
                    Err(JsThrow)
                }
            };
        }
        let a = a.as_number().unwrap();
        let b = b.as_number().unwrap();
        if b.is_nan() {
            return Ok(JsValue::from_number(f64::NAN));
        }
        if b == 0.0 {
            return Ok(JsValue::from_number(1.0));
        }
        if a.abs() == 1.0 && b.is_infinite() {
            return Ok(JsValue::from_number(f64::NAN));
        }
        Ok(JsValue::from_number(a.powf(b)))
    }

    pub fn op_bit_and(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            let out = self.heap.get_bigint(la).bit_and(self.heap.get_bigint(rb));
            return Ok(self.alloc_bigint(out));
        }
        Ok(JsValue::from_i32(
            to_int32(a.as_number().unwrap()) & to_int32(b.as_number().unwrap()),
        ))
    }

    pub fn op_bit_or(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            let out = self.heap.get_bigint(la).bit_or(self.heap.get_bigint(rb));
            return Ok(self.alloc_bigint(out));
        }
        Ok(JsValue::from_i32(
            to_int32(a.as_number().unwrap()) | to_int32(b.as_number().unwrap()),
        ))
    }

    pub fn op_bit_xor(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            let out = self.heap.get_bigint(la).bit_xor(self.heap.get_bigint(rb));
            return Ok(self.alloc_bigint(out));
        }
        Ok(JsValue::from_i32(
            to_int32(a.as_number().unwrap()) ^ to_int32(b.as_number().unwrap()),
        ))
    }

    pub fn op_shl(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            return match self.heap.get_bigint(la).shl(self.heap.get_bigint(rb)) {
                Ok(out) => Ok(self.alloc_bigint(out)),
                Err(msg) => {
                    self.throw_range_error(msg);
                    Err(JsThrow)
                }
            };
        }
        let a = to_int32(a.as_number().unwrap());
        let b = to_uint32(b.as_number().unwrap()) & 0x1f;
        Ok(JsValue::from_i32(a.wrapping_shl(b)))
    }

    pub fn op_shr(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            return match self.heap.get_bigint(la).shr(self.heap.get_bigint(rb)) {
                Ok(out) => Ok(self.alloc_bigint(out)),
                Err(msg) => {
                    self.throw_range_error(msg);
                    Err(JsThrow)
                }
            };
        }
        let a = to_int32(a.as_number().unwrap());
        let b = to_uint32(b.as_number().unwrap()) & 0x1f;
        Ok(JsValue::from_i32(a.wrapping_shr(b)))
    }

    pub fn op_ushr(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if a.is_bigint() || b.is_bigint() {
            self.throw_type_error("BigInts have no unsigned right shift, use >> instead");
            return Err(JsThrow);
        }
        let a = to_uint32(a.as_number().unwrap());
        let b = to_uint32(b.as_number().unwrap()) & 0x1f;
        Ok(JsValue::from_number(f64::from(a.wrapping_shr(b))))
    }

    pub fn op_bit_not(&mut self, val: JsValue) -> JsResult<JsValue> {
        let n = self.to_numeric(val)?;
        if let Some(br) = n.as_bigint_ref() {
            let out = self.heap.get_bigint(br).bit_not();
            return Ok(self.alloc_bigint(out));
        }
        let a = to_int32(n.as_number().unwrap());
        Ok(JsValue::from_i32(!a))
    }

    /// ECMA-262 `AbstractRelationalComparison(x, y, leftFirst)`.
    /// Returns `Some(true)` if `x < y`, `Some(false)` if `!(x < y)`, `None` if `NaN`.
    fn abstract_lt(&mut self, x: JsValue, y: JsValue, left_first: bool) -> JsResult<Option<bool>> {
        let saved_sp = self.shadow.sp();
        let (px, py) = if left_first {
            let px = self.to_primitive_hint(x, ToPrimitiveHint::Number)?;
            self.root_push(px)?;
            let py = match self.to_primitive_hint(y, ToPrimitiveHint::Number) {
                Ok(v) => v,
                Err(JsThrow) => {
                    self.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            (px, py)
        } else {
            let py = self.to_primitive_hint(y, ToPrimitiveHint::Number)?;
            self.root_push(py)?;
            let px = match self.to_primitive_hint(x, ToPrimitiveHint::Number) {
                Ok(v) => v,
                Err(JsThrow) => {
                    self.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            (px, py)
        };
        if self.root_push(if left_first { py } else { px }).is_err() {
            self.shadow.pop_to(saved_sp);
            return Err(JsThrow);
        }
        let res = if let (Some(sx), Some(sy)) = (px.as_string_ref(), py.as_string_ref()) {
            let a = self.heap.get_string(sx);
            let b = self.heap.get_string(sy);
            Ok(Some(a < b))
        } else if let (Some(bx), Some(sy)) = (px.as_bigint_ref(), py.as_string_ref()) {
            let s = self.heap.get_string(sy).to_rust_string_lossy();
            Ok(crate::bigint::JsBigInt::parse_js_string(&s)
                .map(|by| *self.heap.get_bigint(bx) < by))
        } else if let (Some(sx), Some(by)) = (px.as_string_ref(), py.as_bigint_ref()) {
            let s = self.heap.get_string(sx).to_rust_string_lossy();
            Ok(crate::bigint::JsBigInt::parse_js_string(&s)
                .map(|bx| bx < *self.heap.get_bigint(by)))
        } else {
            self.to_numeric(px).and_then(|nx| {
                self.to_numeric(py)
                    .map(|ny| match (nx.as_bigint_ref(), ny.as_bigint_ref()) {
                        (Some(bx), Some(by)) => {
                            Some(self.heap.get_bigint(bx) < self.heap.get_bigint(by))
                        }
                        (Some(bx), None) => self
                            .heap
                            .get_bigint(bx)
                            .cmp_f64(ny.as_number().unwrap())
                            .map(|ord| ord == std::cmp::Ordering::Less),
                        (None, Some(by)) => self
                            .heap
                            .get_bigint(by)
                            .cmp_f64(nx.as_number().unwrap())
                            .map(|ord| ord == std::cmp::Ordering::Greater),
                        (None, None) => {
                            let fx = nx.as_number().unwrap();
                            let fy = ny.as_number().unwrap();
                            if fx.is_nan() || fy.is_nan() {
                                None
                            } else {
                                Some(fx < fy)
                            }
                        }
                    })
            })
        };
        self.shadow.pop_to(saved_sp);
        res
    }

    pub fn op_lt(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<bool> {
        Ok(self.abstract_lt(lhs, rhs, true)?.unwrap_or(false))
    }

    pub fn op_gt(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<bool> {
        Ok(self.abstract_lt(rhs, lhs, false)?.unwrap_or(false))
    }

    pub fn op_le(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<bool> {
        Ok(matches!(self.abstract_lt(rhs, lhs, false)?, Some(false)))
    }

    pub fn op_ge(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<bool> {
        Ok(matches!(self.abstract_lt(lhs, rhs, true)?, Some(false)))
    }
}

/// Formats a signed 64-bit integer into a stack buffer with zero heap allocation.
fn fmt_i64_stack(n: i64, buf: &mut [u8; 24]) -> &str {
    let neg = n < 0;
    let mut u = n.unsigned_abs();
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (u % 10) as u8;
        u /= 10;
        if u == 0 {
            break;
        }
    }
    if neg {
        i -= 1;
        buf[i] = b'-';
    }
    // SAFETY: `buf[i..]` contains only ASCII '-' and '0'..'9'.
    unsafe { std::str::from_utf8_unchecked(&buf[i..]) }
}
