//! Property, descriptor, prototype-chain, enumeration, and global-lexical operations on [`Runtime`].

use crate::ext::HostPropResult;
use crate::fxhash::FxHashSet as HashSet;
use crate::gc::{DICT_MODE_THRESHOLD, JsFunction, ObjectKind, PropertyAttrs};
use crate::intern::{
    SYM_CONFIGURABLE, SYM_DONE, SYM_ENUMERABLE, SYM_GET, SYM_LENGTH, SYM_NEXT, SYM_PROTO,
    SYM_PROTOTYPE, SYM_RETURN, SYM_SET, SYM_VALUE, SYM_WK_HAS_INSTANCE, SYM_WK_ITERATOR,
    SYM_WRITABLE,
};
use crate::js_string::JsString;
use crate::value::{
    GcRef, GcRoot, JsResult, JsThrow, JsValue, SymId, TAG_BIGINT, TAG_BOOL, TAG_OBJECT, TAG_STRING,
    TAG_SYMBOL, number_to_array_index, parse_array_index_str, to_uint32,
};

use super::{Runtime, ToPrimitiveHint};

impl Runtime {
    // -----------------------------------------------------------------------
    // Property & Descriptor Model (Shapes + Prototypes + Accessors)
    // -----------------------------------------------------------------------

    pub fn define_own_data_property(
        &mut self,
        obj_ref: GcRef,
        key: SymId,
        val: JsValue,
        attrs: PropertyAttrs,
    ) {
        self.note_obj_mutated(obj_ref, Some(key));
        let is_index = self
            .interner
            .try_get(key)
            .is_some_and(|s| parse_array_index_str(s).is_some());
        let (is_dict, shape, is_proto) = {
            let obj = self.heap.get_object(obj_ref);
            (obj.is_dict(), obj.shape, obj.is_proto)
        };
        if is_proto {
            self.bump_proto_epoch();
        }
        if is_dict {
            let obj = self.heap.get_object_mut(obj_ref);
            let dict = obj.dict.as_deref_mut().expect("dict mode");
            if let Some(prop) = dict.lookup(key) {
                if prop.attrs != attrs {
                    dict.reconfigure(key, attrs);
                }
                obj.slots[prop.slot as usize] = val;
            } else {
                let slot = dict.add(key, attrs);
                if slot >= obj.slots.len() {
                    obj.slots.resize(slot + 1, JsValue::EMPTY);
                }
                obj.slots[slot] = val;
            }
            if is_index {
                obj.has_index_props = true;
            }
            return;
        }
        if let Some(prop) = self.shapes.lookup(shape, key) {
            let new_shape = if prop.attrs == attrs {
                shape
            } else {
                self.shapes.transition_reconfigure(shape, key, attrs)
            };
            let obj = self.heap.get_object_mut(obj_ref);
            obj.shape = new_shape;
            obj.slots[prop.slot as usize] = val;
            if is_index {
                obj.has_index_props = true;
            }
        } else if self.shapes.get(shape).props.len() >= DICT_MODE_THRESHOLD {
            let obj = self.heap.get_object_mut(obj_ref);
            let slot = obj.to_dict_mode(&self.shapes).add(key, attrs);
            if slot >= obj.slots.len() {
                obj.slots.resize(slot + 1, JsValue::EMPTY);
            }
            obj.slots[slot] = val;
            if is_index {
                obj.has_index_props = true;
            }
        } else if let Some((new_shape, slot)) = self.shapes.try_transition_add(shape, key, attrs) {
            let obj = self.heap.get_object_mut(obj_ref);
            obj.shape = new_shape;
            if slot >= obj.slots.len() {
                obj.slots.resize(slot + 1, JsValue::EMPTY);
            }
            obj.slots[slot] = val;
            if is_index {
                obj.has_index_props = true;
            }
        } else {
            let obj = self.heap.get_object_mut(obj_ref);
            let slot = obj.to_dict_mode(&self.shapes).add(key, attrs);
            if slot >= obj.slots.len() {
                obj.slots.resize(slot + 1, JsValue::EMPTY);
            }
            obj.slots[slot] = val;
            if is_index {
                obj.has_index_props = true;
            }
        }
    }

    pub fn define_own_accessor_property(
        &mut self,
        obj_ref: GcRef,
        key: SymId,
        getter: JsValue,
        setter: JsValue,
        attrs: PropertyAttrs,
    ) {
        self.note_obj_mutated(obj_ref, Some(key));
        let is_index = self
            .interner
            .try_get(key)
            .is_some_and(|s| parse_array_index_str(s).is_some());
        let acc_attrs = PropertyAttrs::accessor(attrs.enumerable(), attrs.configurable());
        let (is_dict, shape, is_proto) = {
            let obj = self.heap.get_object(obj_ref);
            (obj.is_dict(), obj.shape, obj.is_proto)
        };
        if is_proto {
            self.bump_proto_epoch();
        }
        if is_dict {
            let existing = self.heap.get_object(obj_ref).lookup_prop(&self.shapes, key);
            if let Some(prop) = existing {
                let existing_acc =
                    self.heap.get_object(obj_ref).slots[prop.slot as usize].as_accessor_ref();
                if let Some(acc_ref) = existing_acc {
                    let obj = self.heap.get_object_mut(obj_ref);
                    if prop.attrs != acc_attrs {
                        obj.dict
                            .as_deref_mut()
                            .expect("dict mode")
                            .reconfigure(key, acc_attrs);
                    }
                    if is_index {
                        obj.has_index_props = true;
                    }
                    self.heap.set_accessor(acc_ref, getter, setter);
                } else {
                    self.maybe_gc_with_extra(&[getter, setter], &[GcRoot::Object(obj_ref)]);
                    let acc_ref = self.heap.alloc_accessor(getter, setter);
                    let obj = self.heap.get_object_mut(obj_ref);
                    if prop.attrs != acc_attrs {
                        obj.dict
                            .as_deref_mut()
                            .expect("dict mode")
                            .reconfigure(key, acc_attrs);
                    }
                    obj.slots[prop.slot as usize] = JsValue::from_accessor(acc_ref);
                    if is_index {
                        obj.has_index_props = true;
                    }
                }
            } else {
                self.maybe_gc_with_extra(&[getter, setter], &[GcRoot::Object(obj_ref)]);
                let acc_ref = self.heap.alloc_accessor(getter, setter);
                let obj = self.heap.get_object_mut(obj_ref);
                let slot = obj
                    .dict
                    .as_deref_mut()
                    .expect("dict mode")
                    .add(key, acc_attrs);
                if slot >= obj.slots.len() {
                    obj.slots.resize(slot + 1, JsValue::EMPTY);
                }
                obj.slots[slot] = JsValue::from_accessor(acc_ref);
                if is_index {
                    obj.has_index_props = true;
                }
            }
            return;
        }
        if let Some(prop) = self.shapes.lookup(shape, key) {
            let new_shape = if prop.attrs == acc_attrs {
                shape
            } else {
                self.shapes.transition_reconfigure(shape, key, acc_attrs)
            };
            let existing_acc =
                self.heap.get_object(obj_ref).slots[prop.slot as usize].as_accessor_ref();
            if let Some(acc_ref) = existing_acc {
                let obj = self.heap.get_object_mut(obj_ref);
                obj.shape = new_shape;
                if is_index {
                    obj.has_index_props = true;
                }
                self.heap.set_accessor(acc_ref, getter, setter);
            } else {
                self.maybe_gc_with_extra(&[getter, setter], &[GcRoot::Object(obj_ref)]);
                let acc_ref = self.heap.alloc_accessor(getter, setter);
                let obj = self.heap.get_object_mut(obj_ref);
                obj.shape = new_shape;
                obj.slots[prop.slot as usize] = JsValue::from_accessor(acc_ref);
                if is_index {
                    obj.has_index_props = true;
                }
            }
        } else if self.shapes.get(shape).props.len() >= DICT_MODE_THRESHOLD {
            self.maybe_gc_with_extra(&[getter, setter], &[GcRoot::Object(obj_ref)]);
            let acc_ref = self.heap.alloc_accessor(getter, setter);
            let obj = self.heap.get_object_mut(obj_ref);
            let slot = obj.to_dict_mode(&self.shapes).add(key, acc_attrs);
            if slot >= obj.slots.len() {
                obj.slots.resize(slot + 1, JsValue::EMPTY);
            }
            obj.slots[slot] = JsValue::from_accessor(acc_ref);
            if is_index {
                obj.has_index_props = true;
            }
        } else {
            self.maybe_gc_with_extra(&[getter, setter], &[GcRoot::Object(obj_ref)]);
            let acc_ref = self.heap.alloc_accessor(getter, setter);
            if let Some((new_shape, slot)) = self.shapes.try_transition_add(shape, key, acc_attrs) {
                let obj = self.heap.get_object_mut(obj_ref);
                obj.shape = new_shape;
                if slot >= obj.slots.len() {
                    obj.slots.resize(slot + 1, JsValue::EMPTY);
                }
                obj.slots[slot] = JsValue::from_accessor(acc_ref);
                if is_index {
                    obj.has_index_props = true;
                }
            } else {
                let obj = self.heap.get_object_mut(obj_ref);
                let slot = obj.to_dict_mode(&self.shapes).add(key, acc_attrs);
                if slot >= obj.slots.len() {
                    obj.slots.resize(slot + 1, JsValue::EMPTY);
                }
                obj.slots[slot] = JsValue::from_accessor(acc_ref);
                if is_index {
                    obj.has_index_props = true;
                }
            }
        }
    }

    /// Allocates a new unique ES6 Symbol with optional description.
    pub fn alloc_symbol(&mut self, desc: Option<String>) -> JsResult<u32> {
        let id = self.next_symbol_id;
        if id >= SymId::SYMBOL_BIT {
            self.throw_range_error("Maximum symbol table size exceeded");
            return Err(JsThrow);
        }
        self.next_symbol_id = id + 1;
        self.symbol_descriptions.push(desc);
        Ok(id)
    }

    /// Formats `Symbol(desc)` per ECMA-262 `SymbolDescriptiveString`.
    pub fn symbol_descriptive_string(&self, id: u32) -> String {
        let desc = self
            .symbol_descriptions
            .get(id as usize)
            .and_then(Option::as_deref)
            .unwrap_or("");
        format!("Symbol({desc})")
    }

    /// Formats a property key (string or ES6 Symbol) for diagnostics/TypeErrors.
    pub fn format_key(&self, key: SymId) -> String {
        if let Some(sym_id) = key.as_js_symbol() {
            self.symbol_descriptive_string(sym_id)
        } else {
            self.interner.get(key).into_owned()
        }
    }

    /// Converts an arbitrary property key `JsValue` into a [`SymId`] per ECMA-262 `ToPropertyKey`.
    pub fn to_property_key(&mut self, key: JsValue) -> JsResult<SymId> {
        if let Some(s_ref) = key.as_string_ref() {
            let s = self.heap.get_string(s_ref).clone();
            return Ok(self.interner.intern_js_string(&s));
        }
        if let Some(sym_id) = key.as_symbol_id() {
            return Ok(SymId::from_js_symbol(sym_id));
        }
        let prim = self.to_primitive_hint(key, ToPrimitiveHint::String)?;
        if let Some(sym_id) = prim.as_symbol_id() {
            return Ok(SymId::from_js_symbol(sym_id));
        }
        let s = self.to_js_string(prim)?;
        Ok(self.interner.intern_js_string(&s))
    }

    /// Returns the effective prototype chain entry point for any non-nullish value.
    fn prototype_for_value(&self, val: JsValue) -> Option<GcRef> {
        if val.is_number() {
            return Some(self.intrinsics.number_proto);
        }
        match val.hi_tag() {
            TAG_OBJECT => val.as_object_ref(),
            TAG_STRING => Some(self.intrinsics.string_proto),
            TAG_BIGINT => Some(self.intrinsics.bigint_proto),
            TAG_BOOL => Some(self.intrinsics.boolean_proto),
            TAG_SYMBOL => Some(self.intrinsics.symbol_proto),
            _ => None,
        }
    }

    /// Reads property `key` from `val`, invoking any accessor getter with `val` as `this`.
    pub fn get_property_sym(&mut self, val: JsValue, key: SymId) -> JsResult<JsValue> {
        self.get_property_sym_with_receiver(val, key, val)
    }

    /// Reads property `key` starting on `val`, invoking any accessor getter with `receiver` as `this`.
    pub fn get_property_sym_with_receiver(
        &mut self,
        val: JsValue,
        key: SymId,
        receiver: JsValue,
    ) -> JsResult<JsValue> {
        if val.is_nullish() {
            let k = self.format_key(key);
            let what = if val.is_null() { "null" } else { "undefined" };
            self.throw_type_error(&format!("Cannot read properties of {what} (reading '{k}')"));
            return Err(JsThrow);
        }

        // String exotic own properties: `length` and integer character indices.
        if let Some(s_ref) = val.as_string_ref() {
            if key == SYM_LENGTH {
                let len = self.heap.get_string(s_ref).utf16_len();
                return Ok(JsValue::from_number(len as f64));
            }
            if let Some(key_str) = self.interner.try_get(key)
                && let Some(idx) = parse_array_index_str(key_str)
            {
                let ch = self
                    .heap
                    .get_string(s_ref)
                    .code_unit_at(idx)
                    .map(crate::js_string::JsString::from_code_unit);
                if let Some(ch_s) = ch {
                    return Ok(self.alloc_string(ch_s));
                }
            }
        }

        // Array / Proxy / Map / Set exotic own properties.
        if let Some(obj_ref) = val.as_object_ref() {
            if matches!(self.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
                return crate::proxy::proxy_get(self, obj_ref, key, receiver);
            }
            let obj = self.heap.get_object(obj_ref);
            match &obj.kind {
                ObjectKind::Array(elems) => {
                    if key == SYM_LENGTH {
                        return Ok(JsValue::from_number(elems.len() as f64));
                    }
                    if let Some(key_str) = self.interner.try_get(key)
                        && let Some(idx) = parse_array_index_str(key_str)
                        && let Some(elem) = elems.get_val(idx)
                        && !elem.is_empty()
                    {
                        return Ok(elem);
                    }
                }
                ObjectKind::TypedArray(_) => {
                    if let Some(key_str) = self.interner.try_get(key)
                        && let Some(idx) = parse_array_index_str(key_str)
                    {
                        return Ok(crate::typed_array::read_typed_array_elem(
                            self, obj_ref, idx,
                        ));
                    }
                }
                ObjectKind::BoxedPrimitive(inner) if inner.is_string() => {
                    if let Some(key_str) = self.interner.try_get(key)
                        && let Some(idx) = parse_array_index_str(key_str)
                    {
                        let s_ref = inner.as_string_ref().unwrap();
                        let ch = self
                            .heap
                            .get_string(s_ref)
                            .code_unit_at(idx)
                            .map(crate::js_string::JsString::from_code_unit);
                        if let Some(ch_s) = ch {
                            return Ok(self.alloc_string(ch_s));
                        }
                    }
                }
                ObjectKind::HostObject(data) => {
                    let data = *data;
                    if let Some(get_fn) = self
                        .host_classes
                        .get(data.class_id.0 as usize)
                        .and_then(|c| c.get)
                    {
                        let saved = self.shadow.sp();
                        if self.shadow.push(val).is_none() || self.shadow.push(receiver).is_none() {
                            self.shadow.pop_to(saved);
                            self.throw_range_error("Maximum call stack size exceeded");
                            return Err(JsThrow);
                        }
                        let hook_res = get_fn(self, obj_ref, data.payload, key, receiver);
                        self.shadow.pop_to(saved);
                        match hook_res? {
                            HostPropResult::Handled(v) => return Ok(v),
                            HostPropResult::NotHandled => {}
                        }
                    }
                }
                _ => {}
            }
        }

        // Walk the prototype chain.
        let mut cur = self.prototype_for_value(val);
        let mut hops = 0usize;
        while let Some(obj_ref) = cur {
            if hops > 512 {
                break;
            }
            hops += 1;
            if matches!(self.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
                return crate::proxy::proxy_get(self, obj_ref, key, receiver);
            }
            if hops > 1 {
                match &self.heap.get_object(obj_ref).kind {
                    ObjectKind::Array(elems) => {
                        if key == SYM_LENGTH {
                            return Ok(JsValue::from_number(elems.len() as f64));
                        }
                        if let Some(key_str) = self.interner.try_get(key)
                            && let Some(idx) = parse_array_index_str(key_str)
                            && let Some(elem) = elems.get_val(idx)
                            && !elem.is_empty()
                        {
                            return Ok(elem);
                        }
                    }
                    ObjectKind::BoxedPrimitive(inner) if inner.is_string() => {
                        if let Some(key_str) = self.interner.try_get(key)
                            && let Some(idx) = parse_array_index_str(key_str)
                        {
                            let s_ref = inner.as_string_ref().unwrap();
                            if let Some(ch_s) = self
                                .heap
                                .get_string(s_ref)
                                .code_unit_at(idx)
                                .map(crate::js_string::JsString::from_code_unit)
                            {
                                return Ok(self.alloc_string(ch_s));
                            }
                        }
                    }
                    ObjectKind::TypedArray(_) => {
                        if let Some(key_str) = self.interner.try_get(key)
                            && let Some(idx) = parse_array_index_str(key_str)
                        {
                            return Ok(crate::typed_array::read_typed_array_elem(
                                self, obj_ref, idx,
                            ));
                        }
                    }
                    _ => {}
                }
            }
            if hops > 1
                && let ObjectKind::HostObject(data) = self.heap.get_object(obj_ref).kind
                && let Some(get_fn) = self
                    .host_classes
                    .get(data.class_id.0 as usize)
                    .and_then(|c| c.get)
            {
                let saved = self.shadow.sp();
                if self.shadow.push(JsValue::from_object(obj_ref)).is_none()
                    || self.shadow.push(receiver).is_none()
                {
                    self.shadow.pop_to(saved);
                    self.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let hook_res = get_fn(self, obj_ref, data.payload, key, receiver);
                self.shadow.pop_to(saved);
                match hook_res? {
                    HostPropResult::Handled(v) => return Ok(v),
                    HostPropResult::NotHandled => {}
                }
            }
            let (prop_opt, proto) = {
                let o = self.heap.get_object(obj_ref);
                (o.lookup_prop(&self.shapes, key), o.proto())
            };
            if let Some(prop) = prop_opt {
                let slot = self.heap.get_object(obj_ref).slots[prop.slot as usize];
                if !slot.is_special_slot() {
                    return Ok(slot);
                }
                if let Some(acc_ref) = slot.as_accessor_ref() {
                    let (getter, _) = self.heap.get_accessor(acc_ref);
                    if getter.is_undefined() {
                        return Ok(JsValue::UNDEFINED);
                    }
                    return self.call_value(getter, receiver, &[]);
                }
            }
            if key == SYM_PROTO && obj_ref == self.intrinsics.object_proto {
                return Ok(match self.prototype_for_value(receiver) {
                    Some(p) => {
                        if let Some(recv_ref) = receiver.as_object_ref() {
                            match self.heap.get_object(recv_ref).proto() {
                                Some(rp) => JsValue::from_object(rp),
                                None => JsValue::NULL,
                            }
                        } else {
                            JsValue::from_object(p)
                        }
                    }
                    None => JsValue::NULL,
                });
            }
            cur = proto;
        }
        Ok(JsValue::UNDEFINED)
    }

    /// Reads computed property `key_val` from `val` (fast-pathing numeric array/string indexing).
    pub fn get_property_val(&mut self, val: JsValue, key_val: JsValue) -> JsResult<JsValue> {
        if val.is_nullish() {
            let what = if val.is_null() { "null" } else { "undefined" };
            self.throw_type_error(&format!("Cannot read properties of {what}"));
            return Err(JsThrow);
        }
        if let Some(n) = key_val.as_number()
            && let Some(idx) = number_to_array_index(n)
        {
            if let Some(obj_ref) = val.as_object_ref() {
                match &self.heap.get_object(obj_ref).kind {
                    ObjectKind::Array(elems) => {
                        if let Some(v) = elems.get_val(idx)
                            && !v.is_empty()
                        {
                            return Ok(v);
                        }
                    }
                    ObjectKind::TypedArray(_) => {
                        return Ok(crate::typed_array::read_typed_array_elem(
                            self, obj_ref, idx,
                        ));
                    }
                    ObjectKind::BoxedPrimitive(inner) if inner.is_string() => {
                        let s_ref = inner.as_string_ref().unwrap();
                        let ch = self
                            .heap
                            .get_string(s_ref)
                            .code_unit_at(idx)
                            .map(crate::js_string::JsString::from_code_unit);
                        if let Some(ch_s) = ch {
                            return Ok(self.alloc_string(ch_s));
                        }
                    }
                    _ => {}
                }
            }
            if let Some(s_ref) = val.as_string_ref() {
                let ch = self
                    .heap
                    .get_string(s_ref)
                    .code_unit_at(idx)
                    .map(crate::js_string::JsString::from_code_unit);
                if let Some(ch_s) = ch {
                    return Ok(self.alloc_string(ch_s));
                }
            }
        }
        let sym = self.to_property_key(key_val)?;
        self.get_property_sym(val, sym)
    }

    /// Sets property `key` on `val` respecting descriptors, inherited setters,
    /// `writable`, `extensible`, array `length`/indices, Proxy traps, and `strict` mode.
    pub fn set_property_sym(
        &mut self,
        val: JsValue,
        key: SymId,
        new_val: JsValue,
        strict: bool,
    ) -> JsResult<bool> {
        self.set_property_sym_with_receiver(val, key, new_val, val, strict)
    }

    /// Sets property `key` on `val` with explicit `receiver` (ECMA-262 `[[Set]](P, V, Receiver)`).
    pub fn set_property_sym_with_receiver(
        &mut self,
        val: JsValue,
        key: SymId,
        new_val: JsValue,
        receiver: JsValue,
        strict: bool,
    ) -> JsResult<bool> {
        if val.is_nullish() {
            let k = self.format_key(key);
            let what = if val.is_null() { "null" } else { "undefined" };
            self.throw_type_error(&format!("Cannot set properties of {what} (setting '{k}')"));
            return Err(JsThrow);
        }
        let Some(obj_ref) = val.as_object_ref() else {
            if strict {
                self.throw_type_error("Cannot create property on primitive value");
                return Err(JsThrow);
            }
            return Ok(false);
        };

        if matches!(self.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
            let ok = crate::proxy::proxy_set(self, obj_ref, key, new_val, receiver)?;
            if !ok && strict {
                let k = self.format_key(key);
                self.throw_type_error(&format!(
                    "'set' on proxy: trap returned falsish for property '{k}'"
                ));
                return Err(JsThrow);
            }
            return Ok(ok);
        }

        let same_receiver = receiver.to_bits() == val.to_bits();

        // Handle `__proto__` mutation cleanly (only when `Object.prototype` is in chain).
        if key == SYM_PROTO && same_receiver && self.inherits_from_object_proto(obj_ref) {
            let new_proto = if new_val.is_null() {
                None
            } else if let Some(p) = new_val.as_object_ref() {
                if self.is_proto_cycle(obj_ref, p) {
                    self.throw_type_error("Cyclic __proto__ value");
                    return Err(JsThrow);
                }
                Some(p)
            } else {
                return Ok(true);
            };
            if self.heap.get_object(obj_ref).extensible {
                self.set_object_proto(obj_ref, new_proto);
            }
            return Ok(true);
        }

        // Host extension dynamic property write hook.
        if let ObjectKind::HostObject(data) = self.heap.get_object(obj_ref).kind
            && let Some(set_fn) = self
                .host_classes
                .get(data.class_id.0 as usize)
                .and_then(|c| c.set)
        {
            let saved = self.shadow.sp();
            if self.shadow.push(val).is_none()
                || self.shadow.push(new_val).is_none()
                || self.shadow.push(receiver).is_none()
            {
                self.shadow.pop_to(saved);
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let hook_res = set_fn(self, obj_ref, data.payload, key, new_val, receiver, strict);
            self.shadow.pop_to(saved);
            match hook_res? {
                HostPropResult::Handled(ok) => {
                    if !ok && strict {
                        let k = self.format_key(key);
                        self.throw_type_error(&format!("Cannot set property '{k}' on host object"));
                        return Err(JsThrow);
                    }
                    return Ok(ok);
                }
                HostPropResult::NotHandled => {}
            }
        }

        // Boxed String exotic non-writable `length` and character index writes.
        if let ObjectKind::BoxedPrimitive(inner) = self.heap.get_object(obj_ref).kind
            && let Some(s_ref) = inner.as_string_ref()
        {
            let is_str_prop = key == SYM_LENGTH
                || self
                    .interner
                    .try_get(key)
                    .and_then(parse_array_index_str)
                    .is_some_and(|idx| idx < self.heap.get_string(s_ref).utf16_len());
            if is_str_prop {
                if strict {
                    let k = self.format_key(key);
                    self.throw_type_error(&format!(
                        "Cannot assign to read only property '{k}' of String"
                    ));
                    return Err(JsThrow);
                }
                return Ok(false);
            }
        }

        // TypedArray integer-indexed exotic writes.
        if matches!(
            self.heap.get_object(obj_ref).kind,
            ObjectKind::TypedArray(_)
        ) && let Some(key_str) = self.interner.try_get(key)
            && let Some(idx) = parse_array_index_str(key_str)
        {
            crate::typed_array::write_typed_array_elem(self, obj_ref, idx, new_val)?;
            return Ok(true);
        }

        // Array exotic `length` and numeric element writes (when receiver is this array).
        if same_receiver && self.heap.get_object(obj_ref).is_array() {
            if key == SYM_LENGTH {
                let (frozen_elements, sealed_elements) = {
                    let o = self.heap.get_object(obj_ref);
                    (o.frozen_elements, o.sealed_elements)
                };
                if frozen_elements {
                    if strict {
                        self.throw_type_error(
                            "Cannot assign to read only property 'length' of Array",
                        );
                        return Err(JsThrow);
                    }
                    return Ok(false);
                }
                let n = self.to_number(new_val)?;
                let new_len = to_uint32(n);
                if f64::from(new_len) != n {
                    self.throw_range_error("Invalid array length");
                    return Err(JsThrow);
                }
                let new_len = new_len as usize;
                if let ObjectKind::Array(elems) = &mut self.heap.get_object_mut(obj_ref).kind {
                    if new_len < elems.len() {
                        if sealed_elements {
                            // Cannot delete non-configurable elements on a sealed array.
                            let min_len = match elems.as_boxed_slice() {
                                Some(slice) => slice
                                    .iter()
                                    .rposition(|v| !v.is_empty())
                                    .map_or(0, |last| last + 1),
                                None => elems.len(),
                            };
                            if new_len < min_len {
                                elems.truncate(min_len);
                                if strict {
                                    self.throw_type_error(
                                        "Cannot delete non-configurable element of sealed Array",
                                    );
                                    return Err(JsThrow);
                                }
                                return Ok(false);
                            }
                        }
                        elems.truncate(new_len);
                    } else if new_len > elems.len() {
                        let add = new_len - elems.len();
                        if elems.try_reserve(add).is_err() {
                            self.throw_range_error("Invalid array length");
                            return Err(JsThrow);
                        }
                        elems.resize(new_len, JsValue::EMPTY);
                    }
                }
                return Ok(true);
            }
            if let Some(key_str) = self.interner.try_get(key)
                && let Some(idx) = parse_array_index_str(key_str)
            {
                let has_own_desc = {
                    let o = self.heap.get_object(obj_ref);
                    o.has_index_props && o.lookup_prop(&self.shapes, key).is_some()
                };
                if !has_own_desc {
                    return self.set_array_element(obj_ref, idx, new_val, strict);
                }
            }
        }

        // Check own property first.
        if let Some(prop) = self.heap.get_object(obj_ref).lookup_prop(&self.shapes, key) {
            let slot = self.heap.get_object(obj_ref).slots[prop.slot as usize];
            if !slot.is_special_slot() {
                if !prop.attrs.writable() {
                    if strict {
                        let k = self.format_key(key);
                        self.throw_type_error(&format!(
                            "Cannot assign to read only property '{k}'"
                        ));
                        return Err(JsThrow);
                    }
                    return Ok(false);
                }
                if same_receiver {
                    self.note_obj_mutated(obj_ref, Some(key));
                    let is_proto = self.heap.get_object(obj_ref).is_proto;
                    self.heap.get_object_mut(obj_ref).slots[prop.slot as usize] = new_val;
                    if is_proto {
                        self.bump_proto_epoch();
                    }
                    return Ok(true);
                }
                return self.ordinary_set_on_receiver(receiver, key, new_val, strict);
            }
            if let Some(acc_ref) = slot.as_accessor_ref() {
                let (_, setter) = self.heap.get_accessor(acc_ref);
                if setter.is_undefined() {
                    if strict {
                        let k = self.format_key(key);
                        self.throw_type_error(&format!(
                            "Cannot set property '{k}' which has only a getter"
                        ));
                        return Err(JsThrow);
                    }
                    return Ok(false);
                }
                self.call_value(setter, receiver, &[new_val])?;
                return Ok(true);
            }
        }

        // Check prototype chain for inherited setters, Proxy traps, or non-writable data properties.
        let mut cur = self.heap.get_object(obj_ref).proto();
        let mut hops = 0usize;
        while let Some(proto_ref) = cur {
            if hops > 512 {
                break;
            }
            hops += 1;
            if matches!(self.heap.get_object(proto_ref).kind, ObjectKind::Proxy(_)) {
                let ok = crate::proxy::proxy_set(self, proto_ref, key, new_val, receiver)?;
                if !ok && strict {
                    let k = self.format_key(key);
                    self.throw_type_error(&format!(
                        "'set' on proxy: trap returned falsish for property '{k}'"
                    ));
                    return Err(JsThrow);
                }
                return Ok(ok);
            }
            if let ObjectKind::HostObject(data) = self.heap.get_object(proto_ref).kind
                && let Some(set_fn) = self
                    .host_classes
                    .get(data.class_id.0 as usize)
                    .and_then(|c| c.set)
            {
                let saved = self.shadow.sp();
                if self.shadow.push(JsValue::from_object(proto_ref)).is_none()
                    || self.shadow.push(new_val).is_none()
                    || self.shadow.push(receiver).is_none()
                {
                    self.shadow.pop_to(saved);
                    self.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let hook_res = set_fn(
                    self,
                    proto_ref,
                    data.payload,
                    key,
                    new_val,
                    receiver,
                    strict,
                );
                self.shadow.pop_to(saved);
                match hook_res? {
                    HostPropResult::Handled(ok) => {
                        if !ok && strict {
                            let k = self.format_key(key);
                            self.throw_type_error(&format!(
                                "Cannot set property '{k}' on host object"
                            ));
                            return Err(JsThrow);
                        }
                        return Ok(ok);
                    }
                    HostPropResult::NotHandled => {}
                }
            }
            let (prop_opt, next_proto) = {
                let o = self.heap.get_object(proto_ref);
                (o.lookup_prop(&self.shapes, key), o.proto())
            };
            if let Some(prop) = prop_opt {
                let slot = self.heap.get_object(proto_ref).slots[prop.slot as usize];
                if !slot.is_special_slot() {
                    if !prop.attrs.writable() {
                        if strict {
                            let k = self.format_key(key);
                            self.throw_type_error(&format!(
                                "Cannot assign to read only property '{k}'"
                            ));
                            return Err(JsThrow);
                        }
                        return Ok(false);
                    }
                    break;
                }
                if let Some(acc_ref) = slot.as_accessor_ref() {
                    let (_, setter) = self.heap.get_accessor(acc_ref);
                    if setter.is_undefined() {
                        if strict {
                            let k = self.format_key(key);
                            self.throw_type_error(&format!(
                                "Cannot set property '{k}' which has only a getter"
                            ));
                            return Err(JsThrow);
                        }
                        return Ok(false);
                    }
                    self.call_value(setter, receiver, &[new_val])?;
                    return Ok(true);
                }
            }
            cur = next_proto;
        }

        if !same_receiver {
            return self.ordinary_set_on_receiver(receiver, key, new_val, strict);
        }

        if !self.heap.get_object(obj_ref).extensible {
            if strict {
                let k = self.format_key(key);
                self.throw_type_error(&format!(
                    "Cannot add property '{k}', object is not extensible"
                ));
                return Err(JsThrow);
            }
            return Ok(false);
        }

        self.define_own_data_property(obj_ref, key, new_val, PropertyAttrs::DATA_DEFAULT);
        Ok(true)
    }

    fn ordinary_set_on_receiver(
        &mut self,
        receiver: JsValue,
        key: SymId,
        new_val: JsValue,
        strict: bool,
    ) -> JsResult<bool> {
        let Some(recv_ref) = receiver.as_object_ref() else {
            return Ok(false);
        };
        if matches!(self.heap.get_object(recv_ref).kind, ObjectKind::Proxy(_)) {
            let mut rt = self.shadow_scope();
            let desc = rt.alloc_ordinary_object();
            let desc_ref = desc.as_object_ref().unwrap();
            rt.root(desc)?;
            rt.root(new_val)?;
            let existing = crate::proxy::mop_get_own_property_descriptor(&mut rt, recv_ref, key)?;
            rt.define_own_data_property(desc_ref, SYM_VALUE, new_val, PropertyAttrs::DATA_DEFAULT);
            if existing.is_undefined() {
                rt.define_own_data_property(
                    desc_ref,
                    SYM_WRITABLE,
                    JsValue::TRUE,
                    PropertyAttrs::DATA_DEFAULT,
                );
                rt.define_own_data_property(
                    desc_ref,
                    SYM_ENUMERABLE,
                    JsValue::TRUE,
                    PropertyAttrs::DATA_DEFAULT,
                );
                rt.define_own_data_property(
                    desc_ref,
                    SYM_CONFIGURABLE,
                    JsValue::TRUE,
                    PropertyAttrs::DATA_DEFAULT,
                );
            }
            return crate::proxy::mop_define_own_property(&mut rt, recv_ref, key, desc);
        }
        if let Some(prop) = self
            .heap
            .get_object(recv_ref)
            .lookup_prop(&self.shapes, key)
        {
            let slot = self.heap.get_object(recv_ref).slots[prop.slot as usize];
            if slot.as_accessor_ref().is_some() || !prop.attrs.writable() {
                if strict {
                    let k = self.format_key(key);
                    self.throw_type_error(&format!("Cannot assign to read only property '{k}'"));
                    return Err(JsThrow);
                }
                return Ok(false);
            }
            self.note_obj_mutated(recv_ref, Some(key));
            if self.heap.get_object(recv_ref).is_proto {
                self.bump_proto_epoch();
            }
            self.heap.get_object_mut(recv_ref).slots[prop.slot as usize] = new_val;
            return Ok(true);
        }
        if !self.heap.get_object(recv_ref).extensible {
            if strict {
                let k = self.format_key(key);
                self.throw_type_error(&format!(
                    "Cannot add property '{k}', object is not extensible"
                ));
                return Err(JsThrow);
            }
            return Ok(false);
        }
        self.define_own_data_property(recv_ref, key, new_val, PropertyAttrs::DATA_DEFAULT);
        Ok(true)
    }

    fn set_array_element(
        &mut self,
        obj_ref: GcRef,
        idx: usize,
        new_val: JsValue,
        strict: bool,
    ) -> JsResult<bool> {
        let (extensible, frozen_elements, proto, needs_proto_check) = {
            let o = self.heap.get_object(obj_ref);
            let missing = match &o.kind {
                ObjectKind::Array(elems) => elems.get_val(idx).is_none_or(JsValue::is_empty),
                _ => false,
            };
            (
                o.extensible,
                o.frozen_elements,
                o.proto(),
                missing && o.proto_raw != self.fast_array_proto,
            )
        };
        if needs_proto_check {
            let mut has_indexed_proto = false;
            let mut scan = proto;
            let mut hops = 0usize;
            while let Some(p_ref) = scan {
                hops += 1;
                if hops > 256 {
                    break;
                }
                let p = self.heap.get_object(p_ref);
                if p.has_index_props
                    || matches!(
                        p.kind,
                        ObjectKind::Proxy(_)
                            | ObjectKind::HostObject(_)
                            | ObjectKind::Array(_)
                            | ObjectKind::BoxedPrimitive(_)
                    )
                {
                    has_indexed_proto = true;
                    break;
                }
                scan = p.proto();
            }
            if has_indexed_proto {
                let key = self.interner.intern(&idx.to_string());
                let recv = JsValue::from_object(obj_ref);
                let mut cur = proto;
                let mut steps = 0usize;
                while let Some(p_ref) = cur {
                    steps += 1;
                    if steps > 256 {
                        break;
                    }
                    if matches!(self.heap.get_object(p_ref).kind, ObjectKind::Proxy(_)) {
                        let ok = crate::proxy::proxy_set(self, p_ref, key, new_val, recv)?;
                        if !ok && strict {
                            self.throw_type_error(&format!(
                                "'set' on proxy: trap returned falsish for property '{idx}'"
                            ));
                            return Err(JsThrow);
                        }
                        return Ok(ok);
                    }
                    let (readonly_exotic, found, next_proto) = {
                        let p = self.heap.get_object(p_ref);
                        let readonly_exotic = match &p.kind {
                            ObjectKind::Array(elems) => {
                                p.frozen_elements
                                    && elems.get_val(idx).is_some_and(|v| !v.is_empty())
                            }
                            ObjectKind::BoxedPrimitive(v) => v
                                .as_string_ref()
                                .is_some_and(|sr| idx < self.heap.get_string(sr).utf16_len()),
                            _ => false,
                        };
                        let found = p
                            .lookup_prop(&self.shapes, key)
                            .map(|prop| (prop.attrs, p.slots[prop.slot as usize]));
                        (readonly_exotic, found, p.proto())
                    };
                    if readonly_exotic {
                        if strict {
                            self.throw_type_error(&format!(
                                "Cannot assign to read only property '{idx}'"
                            ));
                            return Err(JsThrow);
                        }
                        return Ok(false);
                    }
                    if let Some((attrs, slot)) = found {
                        if slot.as_accessor_ref().is_none() {
                            if !attrs.writable() {
                                if strict {
                                    self.throw_type_error(&format!(
                                        "Cannot assign to read only property '{idx}'"
                                    ));
                                    return Err(JsThrow);
                                }
                                return Ok(false);
                            }
                            break;
                        }
                        if let Some(acc_ref) = slot.as_accessor_ref() {
                            let (_, setter) = self.heap.get_accessor(acc_ref);
                            if setter.is_undefined() {
                                if strict {
                                    self.throw_type_error(&format!(
                                        "Cannot set property '{idx}' which has only a getter"
                                    ));
                                    return Err(JsThrow);
                                }
                                return Ok(false);
                            }
                            self.call_value(setter, recv, &[new_val])?;
                            return Ok(true);
                        }
                    }
                    cur = next_proto;
                }
            }
        }
        if frozen_elements {
            if strict {
                self.throw_type_error(&format!(
                    "Cannot assign to read only property '{idx}' of Array"
                ));
                return Err(JsThrow);
            }
            return Ok(false);
        }
        if let ObjectKind::Array(elems) = &mut self.heap.get_object_mut(obj_ref).kind {
            if idx == elems.len() {
                if !extensible {
                    if strict {
                        self.throw_type_error("Cannot add element to non-extensible array");
                        return Err(JsThrow);
                    }
                    return Ok(false);
                }
                if elems.try_reserve(1).is_err() {
                    self.throw_range_error("Invalid array length");
                    return Err(JsThrow);
                }
                elems.push(new_val);
                return Ok(true);
            }
            if idx > elems.len() {
                if !extensible {
                    if strict {
                        self.throw_type_error("Cannot add element to non-extensible array");
                        return Err(JsThrow);
                    }
                    return Ok(false);
                }
                let add = (idx + 1) - elems.len();
                if elems.try_reserve(add).is_err() {
                    self.throw_range_error("Invalid array length");
                    return Err(JsThrow);
                }
                elems.resize(idx + 1, JsValue::EMPTY);
            } else if elems.get_val(idx).is_some_and(JsValue::is_empty) && !extensible {
                if strict {
                    self.throw_type_error("Cannot add element to non-extensible array");
                    return Err(JsThrow);
                }
                return Ok(false);
            }
            elems.set_val(idx, new_val);
        }
        Ok(true)
    }

    pub fn set_property_val(
        &mut self,
        val: JsValue,
        key_val: JsValue,
        new_val: JsValue,
        strict: bool,
    ) -> JsResult<bool> {
        if let Some(n) = key_val.as_number()
            && let Some(idx) = number_to_array_index(n)
            && let Some(obj_ref) = val.as_object_ref()
        {
            let obj = self.heap.get_object(obj_ref);
            if obj.is_array() && !obj.has_index_props {
                return self.set_array_element(obj_ref, idx, new_val, strict);
            }
            if matches!(
                self.heap.get_object(obj_ref).kind,
                ObjectKind::TypedArray(_)
            ) {
                crate::typed_array::write_typed_array_elem(self, obj_ref, idx, new_val)?;
                return Ok(true);
            }
        }
        let sym = self.to_property_key(key_val)?;
        self.set_property_sym(val, sym, new_val, strict)
    }

    pub fn delete_property_sym(
        &mut self,
        val: JsValue,
        key: SymId,
        strict: bool,
    ) -> JsResult<bool> {
        if val.is_nullish() {
            self.throw_type_error("Cannot convert undefined or null to object");
            return Err(JsThrow);
        }
        let Some(obj_ref) = val.as_object_ref() else {
            return Ok(true);
        };
        if matches!(self.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
            let ok = crate::proxy::proxy_delete(self, obj_ref, key)?;
            if !ok && strict {
                let k = self.format_key(key);
                self.throw_type_error(&format!(
                    "'deleteProperty' on proxy: trap returned falsish for property '{k}'"
                ));
                return Err(JsThrow);
            }
            return Ok(ok);
        }
        if let ObjectKind::HostObject(data) = self.heap.get_object(obj_ref).kind
            && let Some(del_fn) = self
                .host_classes
                .get(data.class_id.0 as usize)
                .and_then(|c| c.delete)
        {
            let saved = self.shadow.sp();
            if self.shadow.push(val).is_none() {
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let hook_res = del_fn(self, obj_ref, data.payload, key, strict);
            self.shadow.pop_to(saved);
            match hook_res? {
                HostPropResult::Handled(ok) => {
                    if !ok && strict {
                        let k = self.format_key(key);
                        self.throw_type_error(&format!(
                            "Cannot delete property '{k}' of host object"
                        ));
                        return Err(JsThrow);
                    }
                    return Ok(ok);
                }
                HostPropResult::NotHandled => {}
            }
        }
        if self.heap.get_object(obj_ref).is_array() {
            if key == SYM_LENGTH {
                if strict {
                    self.throw_type_error("Cannot delete property 'length' of Array");
                    return Err(JsThrow);
                }
                return Ok(false);
            }
            if let Some(key_str) = self.interner.try_get(key)
                && let Some(idx) = parse_array_index_str(key_str)
            {
                let non_configurable = {
                    let o = self.heap.get_object(obj_ref);
                    o.frozen_elements || o.sealed_elements
                };
                if let ObjectKind::Array(elems) = &mut self.heap.get_object_mut(obj_ref).kind
                    && elems.get_val(idx).is_some_and(|v| !v.is_empty())
                {
                    if non_configurable {
                        if strict {
                            self.throw_type_error(&format!(
                                "Cannot delete property '{idx}' of Array"
                            ));
                            return Err(JsThrow);
                        }
                        return Ok(false);
                    }
                    elems.set_val(idx, JsValue::EMPTY);
                }
                return Ok(true);
            }
        }
        let Some(prop) = self.heap.get_object(obj_ref).lookup_prop(&self.shapes, key) else {
            return Ok(true);
        };
        if !prop.attrs.configurable() {
            if strict {
                let k = self.format_key(key);
                self.throw_type_error(&format!("Cannot delete property '{k}'"));
                return Err(JsThrow);
            }
            return Ok(false);
        }
        self.note_obj_mutated(obj_ref, Some(key));
        let is_proto = self.heap.get_object(obj_ref).is_proto;
        let obj = self.heap.get_object_mut(obj_ref);
        let deleted_slot = obj.to_dict_mode(&self.shapes).delete(key);
        if let Some(s) = deleted_slot {
            obj.slots[s] = JsValue::EMPTY;
        }
        if is_proto {
            self.bump_proto_epoch();
        }
        Ok(true)
    }

    pub fn delete_property_val(
        &mut self,
        val: JsValue,
        key_val: JsValue,
        strict: bool,
    ) -> JsResult<bool> {
        let sym = self.to_property_key(key_val)?;
        self.delete_property_sym(val, sym, strict)
    }

    pub fn has_own_property(&self, obj_ref: GcRef, key: SymId) -> bool {
        let obj = self.heap.get_object(obj_ref);
        if let ObjectKind::Array(elems) = &obj.kind {
            if key == SYM_LENGTH {
                return true;
            }
            if let Some(key_str) = self.interner.try_get(key)
                && let Some(idx) = parse_array_index_str(key_str)
                && elems.get_val(idx).is_some_and(|v| !v.is_empty())
            {
                return true;
            }
        }
        if let ObjectKind::TypedArray(ta) = &obj.kind
            && let Some(key_str) = self.interner.try_get(key)
            && let Some(idx) = parse_array_index_str(key_str)
            && idx < crate::typed_array::typed_array_effective_len(&self.heap, **ta)
        {
            return true;
        }
        if let ObjectKind::BoxedPrimitive(inner) = obj.kind
            && let Some(s_ref) = inner.as_string_ref()
            && let Some(key_str) = self.interner.try_get(key)
            && let Some(idx) = parse_array_index_str(key_str)
            && idx < self.heap.get_string(s_ref).utf16_len()
        {
            return true;
        }
        obj.lookup_prop(&self.shapes, key).is_some()
    }

    pub fn has_property_sym(&self, obj_ref: GcRef, key: SymId) -> bool {
        let mut cur = Some(obj_ref);
        let mut hops = 0usize;
        while let Some(r) = cur {
            if hops > 512 {
                break;
            }
            hops += 1;
            if self.has_own_property(r, key) {
                return true;
            }
            cur = self.heap.get_object(r).proto();
        }
        false
    }

    pub fn in_op(&mut self, key_val: JsValue, rhs: JsValue) -> JsResult<bool> {
        let Some(obj_ref) = rhs.as_object_ref() else {
            self.throw_type_error("Cannot use 'in' operator to search in non-object");
            return Err(JsThrow);
        };
        let sym = self.to_property_key(key_val)?;
        crate::proxy::mop_has_property(self, obj_ref, sym)
    }

    /// ECMA-262 `GetMethod(V, P)`.
    pub fn get_method(&mut self, val: JsValue, key: SymId) -> JsResult<Option<JsValue>> {
        let func = self.get_property_sym(val, key)?;
        if func.is_nullish() {
            return Ok(None);
        }
        if !self.is_callable(func) {
            let k = self.format_key(key);
            self.throw_type_error(&format!("Property '{k}' is not callable"));
            return Err(JsThrow);
        }
        Ok(Some(func))
    }

    /// Allocates an ECMA-262 iterator result object `{ value, done }`.
    pub fn alloc_iter_result(&mut self, value: JsValue, done: bool) -> JsResult<JsValue> {
        let saved_sp = self.shadow.sp();
        if self.shadow.push(value).is_none() {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let res = self.alloc_ordinary_object();
        let res_ref = res.as_object_ref().unwrap();
        self.define_own_data_property(res_ref, SYM_VALUE, value, PropertyAttrs::DATA_DEFAULT);
        self.define_own_data_property(
            res_ref,
            SYM_DONE,
            JsValue::from_bool(done),
            PropertyAttrs::DATA_DEFAULT,
        );
        self.shadow.pop_to(saved_sp);
        Ok(res)
    }

    /// ECMA-262 `GetIterator(obj)` returning `(iterator, nextMethod)`.
    pub fn get_iterator(&mut self, iterable: JsValue) -> JsResult<(JsValue, JsValue)> {
        let saved_sp = self.shadow.sp();
        if self.shadow.push(iterable).is_none() {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let method = match self.get_method(iterable, SYM_WK_ITERATOR) {
            Ok(Some(m)) => m,
            Ok(None) => {
                self.shadow.pop_to(saved_sp);
                self.throw_type_error("Value is not iterable");
                return Err(JsThrow);
            }
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        let res = self.get_iterator_with_method(iterable, method);
        self.shadow.pop_to(saved_sp);
        res
    }

    /// ECMA-262 `GetIterator(obj, sync, method)` using a pre-fetched `@@iterator` method.
    pub fn get_iterator_with_method(
        &mut self,
        iterable: JsValue,
        method: JsValue,
    ) -> JsResult<(JsValue, JsValue)> {
        let saved_sp = self.shadow.sp();
        if self.shadow.push(iterable).is_none() || self.shadow.push(method).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let iter = match self.call_value(method, iterable, &[]) {
            Ok(v) => v,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if !iter.is_object() {
            self.shadow.pop_to(saved_sp);
            self.throw_type_error("Result of the Symbol.iterator method is not an object");
            return Err(JsThrow);
        }
        if self.shadow.push(iter).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let next_method = match self.get_property_sym(iter, SYM_NEXT) {
            Ok(m) => m,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        self.shadow.pop_to(saved_sp);
        Ok((iter, next_method))
    }

    /// ECMA-262 `IteratorStep` + `IteratorValue`: returns `Ok(None)` when done,
    /// `Ok(Some(val))` for each yielded value, or `Err(JsThrow)` on error.
    pub fn iterator_step(
        &mut self,
        iter: JsValue,
        next_method: JsValue,
    ) -> JsResult<Option<JsValue>> {
        // Fast path: stepping an intrinsic ES6 Generator directly avoids
        // allocating a throwaway `{ value, done }` object and two property
        // lookups on every `for...of` / destructuring / spread step.
        if let Some(gen_ref) = iter.as_object_ref()
            && let Some(fn_ref) = next_method.as_object_ref()
            && matches!(
                self.heap.get_object(fn_ref).kind,
                ObjectKind::Function(JsFunction::Native {
                    func: crate::gc::NativeFn::GeneratorProtoNext,
                    ..
                })
            )
            && matches!(self.heap.get_object(gen_ref).kind, ObjectKind::Generator(_))
        {
            let saved_sp = self.shadow.sp();
            if self.shadow.push(iter).is_none() {
                self.shadow.pop_to(saved_sp);
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let step = self.resume_generator_step(
                gen_ref,
                iter,
                crate::gc::GenResumeKind::Next,
                JsValue::UNDEFINED,
            );
            match step {
                Err(JsThrow) => {
                    self.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
                Ok(super::GenStepOutcome::Yielded(v)) => {
                    self.shadow.pop_to(saved_sp);
                    return Ok(Some(v));
                }
                Ok(super::GenStepOutcome::Done(_)) => {
                    self.shadow.pop_to(saved_sp);
                    return Ok(None);
                }
                Ok(super::GenStepOutcome::RawResult(result)) => {
                    // `yield*` delegated a raw inner iterator result object;
                    // inspect `.done` and `.value` via full property semantics.
                    if !result.is_object() {
                        self.shadow.pop_to(saved_sp);
                        self.throw_type_error("Iterator result is not an object");
                        return Err(JsThrow);
                    }
                    if self.shadow.push(result).is_none() {
                        self.shadow.pop_to(saved_sp);
                        self.throw_range_error("Maximum call stack size exceeded");
                        return Err(JsThrow);
                    }
                    let done_val = match self.get_property_sym(result, SYM_DONE) {
                        Ok(v) => v,
                        Err(JsThrow) => {
                            self.shadow.pop_to(saved_sp);
                            return Err(JsThrow);
                        }
                    };
                    if self.to_boolean(done_val) {
                        self.shadow.pop_to(saved_sp);
                        return Ok(None);
                    }
                    let value = match self.get_property_sym(result, SYM_VALUE) {
                        Ok(v) => v,
                        Err(JsThrow) => {
                            self.shadow.pop_to(saved_sp);
                            return Err(JsThrow);
                        }
                    };
                    self.shadow.pop_to(saved_sp);
                    return Ok(Some(value));
                }
            }
        }
        let saved_sp = self.shadow.sp();
        if self.shadow.push(iter).is_none() || self.shadow.push(next_method).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let result = match self.call_value(next_method, iter, &[]) {
            Ok(v) => v,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if !result.is_object() {
            self.shadow.pop_to(saved_sp);
            self.throw_type_error("Iterator result is not an object");
            return Err(JsThrow);
        }
        if self.shadow.push(result).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let done_val = match self.get_property_sym(result, SYM_DONE) {
            Ok(v) => v,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if self.to_boolean(done_val) {
            self.shadow.pop_to(saved_sp);
            return Ok(None);
        }
        let value = match self.get_property_sym(result, SYM_VALUE) {
            Ok(v) => v,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        self.shadow.pop_to(saved_sp);
        Ok(Some(value))
    }

    /// ECMA-262 `IteratorClose(iterator, completion)`.
    ///
    /// When `is_abrupt_throw` is true, any exception thrown by `iterator.return()`
    /// is suppressed and the original `pending_exception` is preserved.
    pub fn iterator_close(&mut self, iter: JsValue, is_abrupt_throw: bool) -> JsResult<()> {
        let saved_sp = self.shadow.sp();
        let saved_exc = self.pending_exception;
        if self.shadow.push(iter).is_none() || self.shadow.push(saved_exc).is_none() {
            self.shadow.pop_to(saved_sp);
            if is_abrupt_throw {
                self.pending_exception = saved_exc;
                return Err(JsThrow);
            }
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        if is_abrupt_throw {
            self.pending_exception = JsValue::UNDEFINED;
        }
        let ret_method = match self.get_method(iter, SYM_RETURN) {
            Ok(m) => m,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                if is_abrupt_throw {
                    self.pending_exception = saved_exc;
                }
                return Err(JsThrow);
            }
        };
        if let Some(method) = ret_method {
            let inner = self.call_value(method, iter, &[]);
            if is_abrupt_throw {
                self.pending_exception = saved_exc;
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
            let inner_val = match inner {
                Ok(v) => v,
                Err(JsThrow) => {
                    self.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            if !inner_val.is_object() {
                self.shadow.pop_to(saved_sp);
                self.throw_type_error("Iterator result is not an object");
                return Err(JsThrow);
            }
        }
        self.shadow.pop_to(saved_sp);
        if is_abrupt_throw {
            self.pending_exception = saved_exc;
            Err(JsThrow)
        } else {
            Ok(())
        }
    }

    /// ECMA-262 `OrdinaryHasInstance(C, O)`.
    pub fn ordinary_has_instance(&mut self, ctor: JsValue, lhs: JsValue) -> JsResult<bool> {
        let Some(ctor_ref) = ctor.as_object_ref() else {
            return Ok(false);
        };
        if !self.heap.get_object(ctor_ref).is_callable() {
            return Ok(false);
        }
        // Unwrap bound functions per ECMA-262 7.3.19 step 2.
        if let ObjectKind::Function(JsFunction::Bound(b)) = &self.heap.get_object(ctor_ref).kind {
            let target = b.target;
            return self.instanceof_op(lhs, JsValue::from_object(target));
        }
        let Some(lhs_ref) = lhs.as_object_ref() else {
            return Ok(false);
        };
        let proto_val = self.get_property_sym(ctor, SYM_PROTOTYPE)?;
        let Some(target_proto) = proto_val.as_object_ref() else {
            self.throw_type_error("Function has non-object prototype in instanceof check");
            return Err(JsThrow);
        };
        let mut cur = self.heap.get_object(lhs_ref).proto();
        let mut hops = 0usize;
        while let Some(p) = cur {
            if p == target_proto {
                return Ok(true);
            }
            if hops > 512 {
                break;
            }
            hops += 1;
            cur = self.heap.get_object(p).proto();
        }
        Ok(false)
    }

    /// ECMA-262 `InstanceofOperator(V, target)` honoring `Symbol.hasInstance`.
    pub fn instanceof_op(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<bool> {
        let Some(ctor_ref) = rhs.as_object_ref() else {
            self.throw_type_error("Right-hand side of 'instanceof' is not an object");
            return Err(JsThrow);
        };
        let saved_sp = self.shadow.sp();
        if self.shadow.push(lhs).is_none() || self.shadow.push(rhs).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let handler = match self.get_method(rhs, SYM_WK_HAS_INSTANCE) {
            Ok(h) => h,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if let Some(method) = handler {
            let res = self.call_value(method, rhs, &[lhs]);
            self.shadow.pop_to(saved_sp);
            return res.map(|v| self.to_boolean(v));
        }
        self.shadow.pop_to(saved_sp);
        if !self.heap.get_object(ctor_ref).is_callable() {
            self.throw_type_error("Right-hand side of 'instanceof' is not callable");
            return Err(JsThrow);
        }
        self.ordinary_has_instance(rhs, lhs)
    }

    pub fn inherits_from_object_proto(&self, obj: GcRef) -> bool {
        let mut cur = Some(obj);
        let mut hops = 0usize;
        while let Some(p) = cur {
            if p == self.intrinsics.object_proto {
                return true;
            }
            if hops > 512 {
                return false;
            }
            hops += 1;
            cur = self.heap.get_object(p).proto();
        }
        false
    }

    pub fn is_proto_cycle(&self, obj: GcRef, new_proto: GcRef) -> bool {
        let mut cur = Some(new_proto);
        let mut hops = 0usize;
        while let Some(p) = cur {
            if p == obj {
                return true;
            }
            if hops > 512 {
                return true;
            }
            hops += 1;
            cur = self.heap.get_object(p).proto();
        }
        false
    }

    /// Collects all own property keys (array indices, string keys, then Symbol
    /// keys) of an ordinary object in ECMA-262 `OrdinaryOwnPropertyKeys` order.
    pub fn ordinary_own_property_keys(&mut self, obj_ref: GcRef) -> JsResult<Vec<SymId>> {
        let mut keys = Vec::new();
        let mut array_indices: Vec<usize> = Vec::new();
        let mut is_array = false;
        let mut host_own_keys = Vec::new();
        match &self.heap.get_object(obj_ref).kind {
            ObjectKind::Array(elems) => {
                is_array = true;
                if let Some(slice) = elems.as_boxed_slice() {
                    for (i, v) in slice.iter().enumerate() {
                        if !v.is_empty() {
                            array_indices.push(i);
                        }
                    }
                } else {
                    array_indices.extend(0..elems.len());
                }
            }
            ObjectKind::TypedArray(ta) => {
                let len = crate::typed_array::typed_array_effective_len(&self.heap, **ta);
                for i in 0..len {
                    array_indices.push(i);
                }
            }
            ObjectKind::BoxedPrimitive(v) => {
                if let Some(sr) = v.as_string_ref() {
                    is_array = true;
                    let len = self.heap.get_string(sr).utf16_len();
                    for i in 0..len {
                        array_indices.push(i);
                    }
                }
            }
            ObjectKind::HostObject(data) => {
                let data = *data;
                if let Some(own_keys_fn) = self
                    .host_classes
                    .get(data.class_id.0 as usize)
                    .and_then(|c| c.own_keys)
                {
                    let saved = self.shadow.sp();
                    if self.shadow.push(JsValue::from_object(obj_ref)).is_none() {
                        self.throw_range_error("Maximum call stack size exceeded");
                        return Err(JsThrow);
                    }
                    let res = own_keys_fn(self, obj_ref, data.payload);
                    self.shadow.pop_to(saved);
                    host_own_keys = res?;
                }
            }
            _ => {}
        }
        let mut idx_props: Vec<(usize, SymId)> = Vec::with_capacity(array_indices.len());
        for i in array_indices {
            let s = i.to_string();
            let sym = self.interner.intern(&s);
            idx_props.push((i, sym));
        }
        let obj = self.heap.get_object(obj_ref);
        let check_idx = obj.has_index_props;
        let need_dedup = !host_own_keys.is_empty() || (!idx_props.is_empty() && check_idx);
        let mut seen: HashSet<SymId> = if need_dedup {
            idx_props.iter().map(|&(_, sym)| sym).collect()
        } else {
            HashSet::default()
        };
        let mut str_props: Vec<SymId> = Vec::new();
        let mut sym_props: Vec<SymId> = Vec::new();
        let mut idx_unsorted = false;
        for sym in host_own_keys {
            if !seen.insert(sym) {
                continue;
            }
            if sym.is_symbol() {
                sym_props.push(sym);
            } else if let Some(s) = self.interner.try_get(sym)
                && let Some(idx) = parse_array_index_str(s)
            {
                idx_props.push((idx, sym));
                idx_unsorted = true;
            } else {
                str_props.push(sym);
            }
        }
        let obj = self.heap.get_object(obj_ref);
        let mut has_length_prop = need_dedup && seen.contains(&SYM_LENGTH);
        obj.for_each_own_prop(&self.shapes, |p| {
            if obj
                .slots
                .get(p.slot as usize)
                .is_some_and(|v| !v.is_empty())
            {
                if need_dedup && !seen.insert(p.key) {
                    return;
                }
                if p.key == SYM_LENGTH {
                    has_length_prop = true;
                }
                if p.key.is_symbol() {
                    sym_props.push(p.key);
                } else if check_idx
                    && let Some(s) = self.interner.try_get(p.key)
                    && let Some(idx) = parse_array_index_str(s)
                {
                    idx_props.push((idx, p.key));
                    idx_unsorted = true;
                } else {
                    str_props.push(p.key);
                }
            }
        });
        if idx_unsorted {
            idx_props.sort_by_key(|&(i, _)| i);
        }
        keys.reserve(idx_props.len() + str_props.len() + sym_props.len() + usize::from(is_array));
        keys.extend(idx_props.into_iter().map(|(_, sym)| sym));
        if is_array && !has_length_prop {
            keys.push(SYM_LENGTH);
        }
        keys.extend(str_props);
        keys.extend(sym_props);
        Ok(keys)
    }

    /// Collects own enumerable string keys (honoring Proxy `ownKeys` and host class hooks) in O(N).
    pub fn own_enumerable_keys(&mut self, obj_ref: GcRef) -> JsResult<Vec<JsString>> {
        if matches!(self.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
            let all = crate::proxy::mop_own_property_keys(self, obj_ref)?;
            let mut out = Vec::new();
            for sym in all {
                if sym.is_symbol() {
                    continue;
                }
                let desc = crate::proxy::mop_get_own_property_descriptor(self, obj_ref, sym)?;
                if !desc.is_undefined() {
                    let en = self.get_property_sym(desc, SYM_ENUMERABLE)?;
                    if self.to_boolean(en) {
                        out.push(self.interner.get_js_string(sym));
                    }
                }
            }
            return Ok(out);
        }
        let mut idx_keys: Vec<(usize, JsString)> = Vec::new();
        let mut host_syms = Vec::new();
        match &self.heap.get_object(obj_ref).kind {
            ObjectKind::Array(elems) => {
                for (i, v) in elems.iter_vals().enumerate() {
                    if !v.is_empty() {
                        idx_keys.push((i, JsString::from(i.to_string())));
                    }
                }
            }
            ObjectKind::TypedArray(ta) => {
                let len = crate::typed_array::typed_array_effective_len(&self.heap, **ta);
                for i in 0..len {
                    idx_keys.push((i, JsString::from(i.to_string())));
                }
            }
            ObjectKind::BoxedPrimitive(v) => {
                if let Some(sr) = v.as_string_ref() {
                    let len = self.heap.get_string(sr).utf16_len();
                    for i in 0..len {
                        idx_keys.push((i, JsString::from(i.to_string())));
                    }
                }
            }
            ObjectKind::HostObject(data) => {
                let data = *data;
                if let Some(own_keys_fn) = self
                    .host_classes
                    .get(data.class_id.0 as usize)
                    .and_then(|c| c.own_keys)
                {
                    let saved = self.shadow.sp();
                    if self.shadow.push(JsValue::from_object(obj_ref)).is_none() {
                        self.throw_range_error("Maximum call stack size exceeded");
                        return Err(JsThrow);
                    }
                    let res = own_keys_fn(self, obj_ref, data.payload);
                    self.shadow.pop_to(saved);
                    host_syms = res?;
                }
            }
            _ => {}
        }

        // Fast O(N) path for standard objects without dynamic host keys or numeric shape keys:
        // own properties have unique keys by construction, so zero HashSet or sorting is needed.
        let obj = self.heap.get_object(obj_ref);
        if host_syms.is_empty() && !obj.has_index_props {
            let mut keys = Vec::with_capacity(idx_keys.len() + obj.prop_count(&self.shapes));
            keys.extend(idx_keys.into_iter().map(|(_, s)| s));
            obj.for_each_own_prop(&self.shapes, |p| {
                if p.attrs.enumerable()
                    && !p.key.is_symbol()
                    && obj
                        .slots
                        .get(p.slot as usize)
                        .is_some_and(|v| !v.is_empty())
                {
                    keys.push(self.interner.get_js_string(p.key));
                }
            });
            return Ok(keys);
        }

        // O(N) merge path when numeric shape keys or dynamic host keys are present.
        let mut seen_idx: HashSet<usize> = idx_keys.iter().map(|&(i, _)| i).collect();
        let mut seen_sym: HashSet<SymId> = HashSet::default();
        let mut str_keys: Vec<JsString> = Vec::new();
        for sym in host_syms {
            if sym.is_symbol() || !seen_sym.insert(sym) {
                continue;
            }
            if let Some(s) = self.interner.try_get(sym)
                && let Some(idx) = parse_array_index_str(s)
            {
                if seen_idx.insert(idx) {
                    idx_keys.push((idx, self.interner.get_js_string(sym)));
                }
            } else {
                str_keys.push(self.interner.get_js_string(sym));
            }
        }
        let check_idx = obj.has_index_props;
        obj.for_each_own_prop(&self.shapes, |p| {
            if p.attrs.enumerable()
                && !p.key.is_symbol()
                && obj
                    .slots
                    .get(p.slot as usize)
                    .is_some_and(|v| !v.is_empty())
            {
                if !seen_sym.insert(p.key) {
                    return;
                }
                if check_idx
                    && let Some(s) = self.interner.try_get(p.key)
                    && let Some(idx) = parse_array_index_str(s)
                {
                    if seen_idx.insert(idx) {
                        idx_keys.push((idx, self.interner.get_js_string(p.key)));
                    }
                } else {
                    str_keys.push(self.interner.get_js_string(p.key));
                }
            }
        });
        idx_keys.sort_by_key(|&(i, _)| i);
        let mut keys = Vec::with_capacity(idx_keys.len() + str_keys.len());
        keys.extend(idx_keys.into_iter().map(|(_, s)| s));
        keys.extend(str_keys);
        Ok(keys)
    }

    /// Collects own enumerable property keys (array indices, string keys, then
    /// enumerable Symbol keys) in ECMA-262 `OwnPropertyKeys` order, honoring Proxies
    /// and `HostObject` dynamic keys in O(N).
    pub fn own_enumerable_property_keys(&mut self, obj_ref: GcRef) -> JsResult<Vec<SymId>> {
        if matches!(self.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
            let all = crate::proxy::mop_own_property_keys(self, obj_ref)?;
            let mut out = Vec::new();
            for sym in all {
                let desc = crate::proxy::mop_get_own_property_descriptor(self, obj_ref, sym)?;
                if !desc.is_undefined() {
                    let en = self.get_property_sym(desc, SYM_ENUMERABLE)?;
                    if self.to_boolean(en) {
                        out.push(sym);
                    }
                }
            }
            return Ok(out);
        }
        let mut idx_keys: Vec<(usize, SymId)> = Vec::new();
        let mut host_syms = Vec::new();
        let live_indices: Vec<usize> = match &self.heap.get_object(obj_ref).kind {
            ObjectKind::Array(elems) => {
                if let Some(slice) = elems.as_boxed_slice() {
                    slice
                        .iter()
                        .enumerate()
                        .filter_map(|(i, v)| (!v.is_empty()).then_some(i))
                        .collect()
                } else {
                    (0..elems.len()).collect()
                }
            }
            ObjectKind::TypedArray(ta) => {
                (0..crate::typed_array::typed_array_effective_len(&self.heap, **ta)).collect()
            }
            ObjectKind::BoxedPrimitive(inner) if inner.is_string() => {
                let s_ref = inner.as_string_ref().unwrap();
                (0..self.heap.get_string(s_ref).utf16_len()).collect()
            }
            ObjectKind::HostObject(data) => {
                let data = *data;
                if let Some(own_keys_fn) = self
                    .host_classes
                    .get(data.class_id.0 as usize)
                    .and_then(|c| c.own_keys)
                {
                    let saved = self.shadow.sp();
                    if self.shadow.push(JsValue::from_object(obj_ref)).is_none() {
                        self.throw_range_error("Maximum call stack size exceeded");
                        return Err(JsThrow);
                    }
                    let res = own_keys_fn(self, obj_ref, data.payload);
                    self.shadow.pop_to(saved);
                    host_syms = res?;
                }
                Vec::new()
            }
            _ => Vec::new(),
        };
        for i in live_indices {
            let s = i.to_string();
            idx_keys.push((i, self.interner.intern(&s)));
        }
        let obj = self.heap.get_object(obj_ref);
        if host_syms.is_empty() && !obj.has_index_props {
            let mut keys = Vec::with_capacity(idx_keys.len() + obj.prop_count(&self.shapes));
            keys.extend(idx_keys.into_iter().map(|(_, sym)| sym));
            let mut sym_keys = Vec::new();
            obj.for_each_own_prop(&self.shapes, |p| {
                if p.attrs.enumerable()
                    && obj
                        .slots
                        .get(p.slot as usize)
                        .is_some_and(|v| !v.is_empty())
                {
                    if p.key.is_symbol() {
                        sym_keys.push(p.key);
                    } else {
                        keys.push(p.key);
                    }
                }
            });
            keys.extend(sym_keys);
            return Ok(keys);
        }

        let mut seen_idx: HashSet<usize> = idx_keys.iter().map(|&(i, _)| i).collect();
        let mut seen_sym: HashSet<SymId> = HashSet::default();
        let mut str_keys: Vec<SymId> = Vec::new();
        let mut sym_keys: Vec<SymId> = Vec::new();
        for sym in host_syms {
            if !seen_sym.insert(sym) {
                continue;
            }
            if sym.is_symbol() {
                sym_keys.push(sym);
            } else if let Some(s) = self.interner.try_get(sym)
                && let Some(idx) = parse_array_index_str(s)
            {
                if seen_idx.insert(idx) {
                    idx_keys.push((idx, sym));
                }
            } else {
                str_keys.push(sym);
            }
        }
        let check_idx = obj.has_index_props;
        obj.for_each_own_prop(&self.shapes, |p| {
            if p.attrs.enumerable()
                && obj
                    .slots
                    .get(p.slot as usize)
                    .is_some_and(|v| !v.is_empty())
            {
                if !seen_sym.insert(p.key) {
                    return;
                }
                if p.key.is_symbol() {
                    sym_keys.push(p.key);
                } else if check_idx
                    && let Some(s) = self.interner.try_get(p.key)
                    && let Some(idx) = parse_array_index_str(s)
                {
                    if seen_idx.insert(idx) {
                        idx_keys.push((idx, p.key));
                    }
                } else {
                    str_keys.push(p.key);
                }
            }
        });
        idx_keys.sort_by_key(|&(i, _)| i);
        let mut keys = Vec::with_capacity(idx_keys.len() + str_keys.len() + sym_keys.len());
        keys.extend(idx_keys.into_iter().map(|(_, sym)| sym));
        keys.extend(str_keys);
        keys.extend(sym_keys);
        Ok(keys)
    }

    /// Collects all own Symbol property keys (enumerable and non-enumerable) in insertion order.
    pub fn own_symbol_keys(&self, obj_ref: GcRef) -> Vec<u32> {
        let obj = self.heap.get_object(obj_ref);
        let mut out = Vec::new();
        obj.for_each_own_prop(&self.shapes, |p| {
            if let Some(sym_id) = p.key.as_js_symbol()
                && obj
                    .slots
                    .get(p.slot as usize)
                    .is_some_and(|v| !v.is_empty())
            {
                out.push(sym_id);
            }
        });
        out
    }

    /// Collects all own + inherited enumerable keys for `for..in` (honoring Proxy traps).
    pub fn for_in_keys(&mut self, val: JsValue) -> JsResult<Vec<JsString>> {
        if val.is_nullish() {
            return Ok(Vec::new());
        }
        let mut seen: HashSet<SymId> = HashSet::default();
        let mut out = Vec::new();
        if let Some(s_ref) = val.as_string_ref() {
            let len = self.heap.get_string(s_ref).utf16_len();
            for i in 0..len {
                let s = i.to_string();
                let sym = self.interner.intern(&s);
                if seen.insert(sym) {
                    out.push(JsString::from(s));
                }
            }
        }
        let mut cur = self.prototype_for_value(val);
        let mut hops = 0usize;
        while let Some(r) = cur {
            if hops > 512 {
                break;
            }
            hops += 1;
            for k in self.own_enumerable_keys(r)? {
                let sym = self.interner.intern_js_string(&k);
                if seen.insert(sym) {
                    out.push(k);
                }
            }
            cur = crate::proxy::mop_get_prototype_of(self, r)?;
        }
        Ok(out)
    }

    /// Implements `Object.defineProperty(obj, key, desc)` (throws `TypeError` on rejection).
    pub fn define_property_from_desc(
        &mut self,
        obj_ref: GcRef,
        key: SymId,
        desc: JsValue,
    ) -> JsResult<()> {
        if !crate::proxy::mop_define_own_property(self, obj_ref, key, desc)? {
            let k = self.format_key(key);
            self.throw_type_error(&format!("Cannot define property '{k}'"));
            return Err(JsThrow);
        }
        Ok(())
    }

    /// Ordinary `[[DefineOwnProperty]]` returning `Ok(false)` on descriptor/extensibility
    /// rejection (throwing only on invalid descriptor objects per `ToPropertyDescriptor`).
    pub fn ordinary_define_own_property(
        &mut self,
        obj_ref: GcRef,
        key: SymId,
        desc: JsValue,
    ) -> JsResult<bool> {
        let Some(desc_ref) = desc.as_object_ref() else {
            self.throw_type_error("Property description must be an object");
            return Err(JsThrow);
        };
        let has_get = crate::proxy::mop_has_property(self, desc_ref, SYM_GET)?;
        let has_set = crate::proxy::mop_has_property(self, desc_ref, SYM_SET)?;
        let has_value = crate::proxy::mop_has_property(self, desc_ref, SYM_VALUE)?;
        let has_writable = crate::proxy::mop_has_property(self, desc_ref, SYM_WRITABLE)?;
        if (has_get || has_set) && (has_value || has_writable) {
            self.throw_type_error(
                "Invalid property descriptor. Cannot both specify accessors and a value or writable attribute",
            );
            return Err(JsThrow);
        }

        // Array exotic `[[DefineOwnProperty]]` for `length` and array indices
        // (ECMA-262 10.4.2.1; required for `Object.defineProperty(arr, ...)` and
        // proxied `Array.prototype` writes forwarded via `ordinary_set_on_receiver`).
        if self.heap.get_object(obj_ref).is_array() && !(has_get || has_set) {
            if key == SYM_LENGTH {
                let (frozen_elements, sealed_elements) = {
                    let o = self.heap.get_object(obj_ref);
                    (o.frozen_elements, o.sealed_elements)
                };
                let has_enum = crate::proxy::mop_has_property(self, desc_ref, SYM_ENUMERABLE)?;
                if has_enum {
                    let v = self.get_property_sym(desc, SYM_ENUMERABLE)?;
                    if self.to_boolean(v) {
                        return Ok(false);
                    }
                }
                let has_conf = crate::proxy::mop_has_property(self, desc_ref, SYM_CONFIGURABLE)?;
                if has_conf {
                    let v = self.get_property_sym(desc, SYM_CONFIGURABLE)?;
                    if self.to_boolean(v) {
                        return Ok(false);
                    }
                }
                if has_writable {
                    let w = self.get_property_sym(desc, SYM_WRITABLE)?;
                    if frozen_elements && self.to_boolean(w) {
                        return Ok(false);
                    }
                }
                if has_value {
                    let val = self.get_property_sym(desc, SYM_VALUE)?;
                    let n = self.to_number(val)?;
                    if !n.is_finite() || n < 0.0 || n.fract() != 0.0 || n > u32::MAX as f64 {
                        self.throw_range_error("Invalid array length");
                        return Err(JsThrow);
                    }
                    let new_len = n as usize;
                    if frozen_elements {
                        let cur_len = match &self.heap.get_object(obj_ref).kind {
                            ObjectKind::Array(e) => e.len(),
                            _ => 0,
                        };
                        return Ok(new_len == cur_len);
                    }
                    if let ObjectKind::Array(elems) = &mut self.heap.get_object_mut(obj_ref).kind {
                        if new_len < elems.len() {
                            if sealed_elements {
                                return Ok(false);
                            }
                            elems.truncate(new_len);
                        } else if new_len > elems.len() {
                            let added = new_len - elems.len();
                            if added > 16_777_216 {
                                self.throw_range_error("Invalid array length");
                                return Err(JsThrow);
                            }
                            elems.resize(new_len, JsValue::EMPTY);
                            self.heap.charge_bytes(added * 8);
                        }
                    }
                }
                if has_writable {
                    let w = self.get_property_sym(desc, SYM_WRITABLE)?;
                    if !self.to_boolean(w) {
                        self.heap.get_object_mut(obj_ref).frozen_elements = true;
                    }
                }
                return Ok(true);
            }
            if let Some(key_str) = self.interner.try_get(key)
                && let Some(idx) = parse_array_index_str(key_str)
            {
                let value = if has_value {
                    self.get_property_sym(desc, SYM_VALUE)?
                } else {
                    match &self.heap.get_object(obj_ref).kind {
                        ObjectKind::Array(elems) => elems
                            .get_val(idx)
                            .filter(|v| !v.is_empty())
                            .unwrap_or(JsValue::UNDEFINED),
                        _ => JsValue::UNDEFINED,
                    }
                };
                return self.set_array_element(obj_ref, idx, value, false);
            }
        }

        let existing = self.heap.get_object(obj_ref).lookup_prop(&self.shapes, key);

        if existing.is_none() && !self.heap.get_object(obj_ref).extensible {
            return Ok(false);
        }

        let enumerable = if crate::proxy::mop_has_property(self, desc_ref, SYM_ENUMERABLE)? {
            let v = self.get_property_sym(desc, SYM_ENUMERABLE)?;
            self.to_boolean(v)
        } else {
            existing.is_some_and(|p| p.attrs.enumerable())
        };
        let configurable = if crate::proxy::mop_has_property(self, desc_ref, SYM_CONFIGURABLE)? {
            let v = self.get_property_sym(desc, SYM_CONFIGURABLE)?;
            self.to_boolean(v)
        } else {
            existing.is_some_and(|p| p.attrs.configurable())
        };

        if let Some(ex) = existing
            && !ex.attrs.configurable()
        {
            if configurable || enumerable != ex.attrs.enumerable() {
                return Ok(false);
            }
            if (has_get || has_set) && !ex.attrs.is_accessor() {
                return Ok(false);
            }
            if (has_value || has_writable) && ex.attrs.is_accessor() {
                return Ok(false);
            }
        }

        if has_get || has_set {
            let saved_sp = self.shadow.sp();
            let getter = if has_get {
                let g = self.get_property_sym(desc, SYM_GET)?;
                if !g.is_undefined() && !self.is_callable(g) {
                    self.throw_type_error("Getter must be a function");
                    return Err(JsThrow);
                }
                g
            } else if let Some(ex) = existing
                && let Some(acc_ref) =
                    self.heap.get_object(obj_ref).slots[ex.slot as usize].as_accessor_ref()
            {
                self.heap.get_accessor(acc_ref).0
            } else {
                JsValue::UNDEFINED
            };
            if self.shadow.push(getter).is_none() {
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let setter = if has_set {
                let s = match self.get_property_sym(desc, SYM_SET) {
                    Ok(v) => v,
                    Err(JsThrow) => {
                        self.shadow.pop_to(saved_sp);
                        return Err(JsThrow);
                    }
                };
                if !s.is_undefined() && !self.is_callable(s) {
                    self.shadow.pop_to(saved_sp);
                    self.throw_type_error("Setter must be a function");
                    return Err(JsThrow);
                }
                s
            } else if let Some(ex) = existing
                && let Some(acc_ref) =
                    self.heap.get_object(obj_ref).slots[ex.slot as usize].as_accessor_ref()
            {
                self.heap.get_accessor(acc_ref).1
            } else {
                JsValue::UNDEFINED
            };
            if let Some(ex) = existing
                && !ex.attrs.configurable()
                && let Some(acc_ref) =
                    self.heap.get_object(obj_ref).slots[ex.slot as usize].as_accessor_ref()
            {
                let (old_g, old_s) = self.heap.get_accessor(acc_ref);
                if (has_get && !self.same_value(old_g, getter))
                    || (has_set && !self.same_value(old_s, setter))
                {
                    self.shadow.pop_to(saved_sp);
                    return Ok(false);
                }
            }
            self.shadow.pop_to(saved_sp);
            self.define_own_accessor_property(
                obj_ref,
                key,
                getter,
                setter,
                PropertyAttrs::accessor(enumerable, configurable),
            );
        } else {
            let writable = if has_writable {
                let w = self.get_property_sym(desc, SYM_WRITABLE)?;
                self.to_boolean(w)
            } else {
                existing.is_some_and(|p| p.attrs.writable())
            };
            let value = if has_value {
                self.get_property_sym(desc, SYM_VALUE)?
            } else if let Some(ex) = existing {
                let s = self.heap.get_object(obj_ref).slots[ex.slot as usize];
                if !s.is_special_slot() {
                    s
                } else {
                    JsValue::UNDEFINED
                }
            } else {
                JsValue::UNDEFINED
            };
            if let Some(ex) = existing
                && !ex.attrs.configurable()
                && !ex.attrs.writable()
            {
                if writable {
                    return Ok(false);
                }
                let old = self.heap.get_object(obj_ref).slots[ex.slot as usize];
                if !old.is_special_slot() && !self.same_value(old, value) {
                    return Ok(false);
                }
            }
            self.define_own_data_property(
                obj_ref,
                key,
                value,
                PropertyAttrs::new(writable, enumerable, configurable),
            );
        }
        Ok(true)
    }

    /// Implements `Object.getOwnPropertyDescriptor(obj, key)`.
    pub fn get_own_property_descriptor(&mut self, obj_ref: GcRef, key: SymId) -> JsValue {
        let Some(prop) = self.heap.get_object(obj_ref).lookup_prop(&self.shapes, key) else {
            // Array length / numeric index descriptors.
            let (frozen_elems, sealed_elems) = {
                let o = self.heap.get_object(obj_ref);
                (o.frozen_elements, o.sealed_elements)
            };
            if let ObjectKind::Array(elems) = &self.heap.get_object(obj_ref).kind {
                if key == SYM_LENGTH {
                    let len = elems.len() as f64;
                    let d = self.alloc_ordinary_object();
                    let dr = d.as_object_ref().unwrap();
                    self.define_own_data_property(
                        dr,
                        SYM_VALUE,
                        JsValue::from_number(len),
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_WRITABLE,
                        JsValue::from_bool(!frozen_elems),
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_ENUMERABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_CONFIGURABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    return d;
                }
                if let Some(key_str) = self.interner.try_get(key)
                    && let Some(idx) = parse_array_index_str(key_str)
                    && let Some(val) = elems.get_val(idx)
                    && !val.is_empty()
                {
                    let d = self.alloc_ordinary_object();
                    let dr = d.as_object_ref().unwrap();
                    self.define_own_data_property(dr, SYM_VALUE, val, PropertyAttrs::DATA_DEFAULT);
                    self.define_own_data_property(
                        dr,
                        SYM_WRITABLE,
                        JsValue::from_bool(!frozen_elems),
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_ENUMERABLE,
                        JsValue::TRUE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_CONFIGURABLE,
                        JsValue::from_bool(!(frozen_elems || sealed_elems)),
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    return d;
                }
            }
            if let ObjectKind::TypedArray(ta) = &self.heap.get_object(obj_ref).kind
                && let Some(key_str) = self.interner.try_get(key)
                && let Some(idx) = parse_array_index_str(key_str)
                && idx < crate::typed_array::typed_array_effective_len(&self.heap, **ta)
            {
                let val = crate::typed_array::read_typed_array_elem(self, obj_ref, idx);
                let d = self.alloc_ordinary_object();
                let dr = d.as_object_ref().unwrap();
                self.define_own_data_property(dr, SYM_VALUE, val, PropertyAttrs::DATA_DEFAULT);
                self.define_own_data_property(
                    dr,
                    SYM_WRITABLE,
                    JsValue::TRUE,
                    PropertyAttrs::DATA_DEFAULT,
                );
                self.define_own_data_property(
                    dr,
                    SYM_ENUMERABLE,
                    JsValue::TRUE,
                    PropertyAttrs::DATA_DEFAULT,
                );
                self.define_own_data_property(
                    dr,
                    SYM_CONFIGURABLE,
                    JsValue::TRUE,
                    PropertyAttrs::DATA_DEFAULT,
                );
                return d;
            }
            if let ObjectKind::BoxedPrimitive(v) = self.heap.get_object(obj_ref).kind
                && let Some(sr) = v.as_string_ref()
            {
                let len = self.heap.get_string(sr).utf16_len();
                if key == SYM_LENGTH {
                    let d = self.alloc_ordinary_object();
                    let dr = d.as_object_ref().unwrap();
                    self.define_own_data_property(
                        dr,
                        SYM_VALUE,
                        JsValue::from_number(len as f64),
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_WRITABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_ENUMERABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_CONFIGURABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    return d;
                }
                if let Some(key_str) = self.interner.try_get(key)
                    && let Some(idx) = parse_array_index_str(key_str)
                    && let Some(cu) = self.heap.get_string(sr).code_unit_at(idx)
                {
                    let mut rt = self.inhibit_gc();
                    let ch = rt.alloc_string(JsString::from_utf16(vec![cu]));
                    let d = rt.alloc_ordinary_object();
                    let dr = d.as_object_ref().unwrap();
                    rt.define_own_data_property(dr, SYM_VALUE, ch, PropertyAttrs::DATA_DEFAULT);
                    rt.define_own_data_property(
                        dr,
                        SYM_WRITABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    rt.define_own_data_property(
                        dr,
                        SYM_ENUMERABLE,
                        JsValue::TRUE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    rt.define_own_data_property(
                        dr,
                        SYM_CONFIGURABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    return d;
                }
            }
            return JsValue::UNDEFINED;
        };
        let slot = self.heap.get_object(obj_ref).slots[prop.slot as usize];
        if slot.is_empty() {
            if let ObjectKind::TypedArray(ta) = &self.heap.get_object(obj_ref).kind
                && let Some(key_str) = self.interner.try_get(key)
                && let Some(idx) = parse_array_index_str(key_str)
                && idx < crate::typed_array::typed_array_effective_len(&self.heap, **ta)
            {
                let val = crate::typed_array::read_typed_array_elem(self, obj_ref, idx);
                let d = self.alloc_ordinary_object();
                let dr = d.as_object_ref().unwrap();
                self.define_own_data_property(dr, SYM_VALUE, val, PropertyAttrs::DATA_DEFAULT);
                self.define_own_data_property(
                    dr,
                    SYM_WRITABLE,
                    JsValue::TRUE,
                    PropertyAttrs::DATA_DEFAULT,
                );
                self.define_own_data_property(
                    dr,
                    SYM_ENUMERABLE,
                    JsValue::TRUE,
                    PropertyAttrs::DATA_DEFAULT,
                );
                self.define_own_data_property(
                    dr,
                    SYM_CONFIGURABLE,
                    JsValue::TRUE,
                    PropertyAttrs::DATA_DEFAULT,
                );
                return d;
            }
            if let ObjectKind::BoxedPrimitive(v) = self.heap.get_object(obj_ref).kind
                && let Some(sr) = v.as_string_ref()
            {
                let len = self.heap.get_string(sr).utf16_len();
                if key == SYM_LENGTH {
                    let d = self.alloc_ordinary_object();
                    let dr = d.as_object_ref().unwrap();
                    self.define_own_data_property(
                        dr,
                        SYM_VALUE,
                        JsValue::from_number(len as f64),
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_WRITABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_ENUMERABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_CONFIGURABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    return d;
                }
                if let Some(key_str) = self.interner.try_get(key)
                    && let Some(idx) = parse_array_index_str(key_str)
                    && let Some(cu) = self.heap.get_string(sr).code_unit_at(idx)
                {
                    let mut rt = self.inhibit_gc();
                    let ch = rt.alloc_string(JsString::from_utf16(vec![cu]));
                    let d = rt.alloc_ordinary_object();
                    let dr = d.as_object_ref().unwrap();
                    rt.define_own_data_property(dr, SYM_VALUE, ch, PropertyAttrs::DATA_DEFAULT);
                    rt.define_own_data_property(
                        dr,
                        SYM_WRITABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    rt.define_own_data_property(
                        dr,
                        SYM_ENUMERABLE,
                        JsValue::TRUE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    rt.define_own_data_property(
                        dr,
                        SYM_CONFIGURABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    return d;
                }
            }
            return JsValue::UNDEFINED;
        }
        let saved_sp = self.shadow.sp();
        let pushed = self.shadow.push(slot).is_some();
        let d = self.alloc_ordinary_object();
        let dr = d.as_object_ref().unwrap();
        if let Some(acc_ref) = slot.as_accessor_ref() {
            let (getter, setter) = self.heap.get_accessor(acc_ref);
            self.define_own_data_property(dr, SYM_GET, getter, PropertyAttrs::DATA_DEFAULT);
            self.define_own_data_property(dr, SYM_SET, setter, PropertyAttrs::DATA_DEFAULT);
        } else {
            self.define_own_data_property(dr, SYM_VALUE, slot, PropertyAttrs::DATA_DEFAULT);
            self.define_own_data_property(
                dr,
                SYM_WRITABLE,
                JsValue::from_bool(prop.attrs.writable()),
                PropertyAttrs::DATA_DEFAULT,
            );
        }
        if pushed {
            self.shadow.pop_to(saved_sp);
        }
        self.define_own_data_property(
            dr,
            SYM_ENUMERABLE,
            JsValue::from_bool(prop.attrs.enumerable()),
            PropertyAttrs::DATA_DEFAULT,
        );
        self.define_own_data_property(
            dr,
            SYM_CONFIGURABLE,
            JsValue::from_bool(prop.attrs.configurable()),
            PropertyAttrs::DATA_DEFAULT,
        );
        d
    }

    // -----------------------------------------------------------------------
    // Global lexical bindings (`let` / `const`)
    // -----------------------------------------------------------------------

    #[inline]
    pub fn sync_global_lex_header(&mut self) {
        if self.vm_active_lex.is_some() {
            self.global_lex_ptr = 0;
            self.global_lex_len = 0;
        } else {
            self.global_lex_ptr = self.global_lex_cells.as_ptr() as usize as u32;
            self.global_lex_len = self.global_lex_cells.len() as u32;
        }
    }

    /// Allocates or returns the stable direct cell index for a top-level
    /// global lexical binding in the main realm. Newly reserved cells start
    /// undeclared (`flags == GLOBAL_LEX_UNDECLARED`, `val == V_EMPTY`) until
    /// `define_global_lex` runs.
    pub fn ensure_global_lex_cell(&mut self, name: SymId) -> u32 {
        if let Some(&idx) = self.global_lex_idx.get(&name) {
            return idx;
        }
        let idx = self.global_lex_cells.len() as u32;
        self.global_lex_cells.push(crate::gc::GlobalLexCell {
            val: JsValue::EMPTY,
            flags: crate::gc::GLOBAL_LEX_UNDECLARED,
        });
        self.global_lex_idx.insert(name, idx);
        self.sync_global_lex_header();
        idx
    }

    #[inline]
    pub fn lookup_global_lex_cell_idx(&self, name: SymId) -> Option<u32> {
        self.global_lex_idx.get(&name).copied()
    }

    #[inline]
    pub fn get_global_lex_entry(&self, name: SymId) -> Option<(JsValue, bool)> {
        if let Some(ref vm_lex) = self.vm_active_lex {
            return vm_lex.get(&name).copied();
        }
        let &idx = self.global_lex_idx.get(&name)?;
        let cell = self.global_lex_cells[idx as usize];
        if cell.flags == crate::gc::GLOBAL_LEX_UNDECLARED {
            return None;
        }
        Some((cell.val, cell.flags == crate::gc::GLOBAL_LEX_CONST))
    }

    pub fn define_global_lex(&mut self, name: SymId, val: JsValue, is_const: bool) {
        if name == crate::intern::SYM_MATH {
            self.fast_math_valid = 0;
            if self.vm_active_lex.is_none() {
                self.math_intact = false;
            }
        }
        if let Some(ref mut vm_lex) = self.vm_active_lex {
            vm_lex.insert(name, (val, is_const));
            return;
        }
        let idx = self.ensure_global_lex_cell(name) as usize;
        self.global_lex_cells[idx] = crate::gc::GlobalLexCell {
            val,
            flags: if is_const {
                crate::gc::GLOBAL_LEX_CONST
            } else {
                crate::gc::GLOBAL_LEX_LET
            },
        };
    }

    pub fn get_global_binding(&mut self, name: SymId) -> JsResult<JsValue> {
        if let Some((val, _)) = self.get_global_lex_entry(name) {
            if val.is_empty() {
                let s = self.interner.get(name).into_owned();
                self.throw_reference_error(&format!("Cannot access '{s}' before initialization"));
                return Err(JsThrow);
            }
            return Ok(val);
        }
        // Single-pass own data property fast path on `globalThis` (avoids double lookup).
        let global_ref = self.global_obj;
        let obj = self.heap.get_object(global_ref);
        if matches!(obj.kind, ObjectKind::Ordinary)
            && let Some(prop) = obj.lookup_prop(&self.shapes, name)
            && !prop.attrs.is_accessor()
        {
            let val = obj.slots[prop.slot as usize];
            if !val.is_special_slot() {
                return Ok(val);
            }
        }
        if self.has_property_sym(global_ref, name) {
            return self.get_property_sym(JsValue::from_object(global_ref), name);
        }
        let s = self.interner.get(name).into_owned();
        self.throw_reference_error(&format!("{s} is not defined"));
        Err(JsThrow)
    }

    pub fn set_global_binding(&mut self, name: SymId, val: JsValue, strict: bool) -> JsResult<()> {
        if let Some(ref mut vm_lex) = self.vm_active_lex {
            if let Some(entry) = vm_lex.get_mut(&name) {
                if entry.0.is_empty() {
                    let s = self.interner.get(name).into_owned();
                    self.throw_reference_error(&format!(
                        "Cannot access '{s}' before initialization"
                    ));
                    return Err(JsThrow);
                }
                if entry.1 {
                    let s = self.interner.get(name).into_owned();
                    self.throw_type_error(&format!("Assignment to constant variable '{s}'"));
                    return Err(JsThrow);
                }
                entry.0 = val;
                return Ok(());
            }
        } else if let Some(&idx) = self.global_lex_idx.get(&name) {
            let cell = &mut self.global_lex_cells[idx as usize];
            if cell.flags != crate::gc::GLOBAL_LEX_UNDECLARED {
                if cell.val.is_empty() {
                    let s = self.interner.get(name).into_owned();
                    self.throw_reference_error(&format!(
                        "Cannot access '{s}' before initialization"
                    ));
                    return Err(JsThrow);
                }
                if cell.flags == crate::gc::GLOBAL_LEX_CONST {
                    let s = self.interner.get(name).into_owned();
                    self.throw_type_error(&format!("Assignment to constant variable '{s}'"));
                    return Err(JsThrow);
                }
                cell.val = val;
                return Ok(());
            }
        }
        if strict && !self.has_property_sym(self.global_obj, name) {
            let s = self.interner.get(name).into_owned();
            self.throw_reference_error(&format!("{s} is not defined"));
            return Err(JsThrow);
        }
        self.set_property_sym(JsValue::from_object(self.global_obj), name, val, strict)?;
        Ok(())
    }
}
