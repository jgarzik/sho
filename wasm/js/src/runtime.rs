//! Core ECMAScript runtime: realm intrinsics, tracing GC root management,
//! prototype/descriptor property semantics, coercions, operators, and calls.

use std::collections::HashMap;

use crate::builtins;
use crate::gc::{
    GenResumeKind, GenStatus, GeneratorData, Heap, JsEnv, JsFunction, JsObject, NativeFn,
    ObjectKind, PropertyAttrs, PropertySlot, ShadowStack, ShapeTable,
};
use crate::host::{call_compiled_js, host_module_unload};
use crate::intern::{
    FIRST_USER_SYMBOL_ID, Interner, SYM_CONFIGURABLE, SYM_CONSTRUCTOR, SYM_DONE, SYM_ENUMERABLE,
    SYM_GET, SYM_LENGTH, SYM_MESSAGE, SYM_NAME, SYM_NEXT, SYM_PROTO, SYM_PROTOTYPE, SYM_RETURN,
    SYM_SET, SYM_SIZE, SYM_TO_STRING, SYM_VALUE, SYM_VALUE_OF, SYM_WK_HAS_INSTANCE,
    SYM_WK_ITERATOR, SYM_WK_TO_PRIMITIVE, SYM_WRITABLE, WELL_KNOWN_SYMBOLS,
};
use crate::value::{
    GcRef, JsResult, JsThrow, JsValue, SymId, TAG_BOOL, TAG_EMPTY, TAG_NULL, TAG_NUMBER,
    TAG_OBJECT, TAG_STRING, TAG_SYMBOL, TAG_UNDEFINED, format_number, number_to_array_index,
    parse_array_index_str, string_to_number, to_int32, to_uint32,
};

const MAX_CALL_DEPTH: usize = 128;

/// Callback invoked by `eval(...)` and `Function(...)` to compile and execute
/// JavaScript source dynamically via `sho.ring_enter`.
pub type EvalCompilerFn = fn(&mut Runtime, &str, bool) -> JsResult<JsValue>;

/// Per-function metadata emitted alongside a compiled JS-to-WASM script module.
#[derive(Clone, Debug)]
pub struct CompiledFuncMeta {
    pub table_slot: u32,
    pub arity: u32,
    pub is_arrow: bool,
    pub is_constructor: bool,
    pub is_strict: bool,
    pub is_generator: bool,
    pub name: String,
}

/// Active dynamically compiled JS-to-WASM script registered in this realm.
#[derive(Clone, Debug)]
pub struct CompiledScript {
    pub mod_id: u32,
    pub funcs: Vec<CompiledFuncMeta>,
    /// Per-script GC-rooted string literal pool (released automatically on unload).
    pub const_strings: Vec<GcRef>,
}

/// Preferred-type hint for ECMA-262 `ToPrimitive(input, preferredType)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToPrimitiveHint {
    Default,
    Number,
    String,
}

impl ToPrimitiveHint {
    #[inline]
    fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Number => "number",
            Self::String => "string",
        }
    }
}

/// Pre-allocated intrinsic prototype references owned by a realm.
#[derive(Clone, Copy)]
pub struct Intrinsics {
    pub object_proto: GcRef,
    pub function_proto: GcRef,
    pub array_proto: GcRef,
    pub string_proto: GcRef,
    pub number_proto: GcRef,
    pub boolean_proto: GcRef,
    pub symbol_proto: GcRef,
    pub error_proto: GcRef,
    pub type_error_proto: GcRef,
    pub reference_error_proto: GcRef,
    pub syntax_error_proto: GcRef,
    pub range_error_proto: GcRef,
    pub uri_error_proto: GcRef,
    pub eval_error_proto: GcRef,
    pub map_proto: GcRef,
    pub set_proto: GcRef,
    pub iterator_proto: GcRef,
    pub array_iterator_proto: GcRef,
    pub string_iterator_proto: GcRef,
    pub map_iterator_proto: GcRef,
    pub set_iterator_proto: GcRef,
    pub generator_function_proto: GcRef,
    pub generator_proto: GcRef,
    pub array_proto_values: GcRef,
}

impl Intrinsics {
    fn all_roots(&self) -> [GcRef; 24] {
        [
            self.object_proto,
            self.function_proto,
            self.array_proto,
            self.string_proto,
            self.number_proto,
            self.boolean_proto,
            self.symbol_proto,
            self.error_proto,
            self.type_error_proto,
            self.reference_error_proto,
            self.syntax_error_proto,
            self.range_error_proto,
            self.uri_error_proto,
            self.eval_error_proto,
            self.map_proto,
            self.set_proto,
            self.iterator_proto,
            self.array_iterator_proto,
            self.string_iterator_proto,
            self.map_iterator_proto,
            self.set_iterator_proto,
            self.generator_function_proto,
            self.generator_proto,
            self.array_proto_values,
        ]
    }
}

/// Complete sandboxed ECMAScript realm runtime.
pub struct Runtime {
    pub heap: Heap,
    pub shapes: ShapeTable,
    pub interner: Interner,
    pub shadow: ShadowStack,
    pub intrinsics: Intrinsics,
    pub global_obj: GcRef,
    pub pending_exception: JsValue,
    pub call_depth: usize,
    pub next_symbol_id: u32,
    pub symbol_descriptions: Vec<Option<String>>,
    /// Global symbol registry (`Symbol.for` / `Symbol.keyFor`).
    pub symbol_registry: HashMap<String, u32>,
    pub symbol_registry_rev: HashMap<u32, String>,
    /// Global lexical bindings (`let` / `const` / `class` declared at top-level
    /// script scope, distinct from `var` properties on `globalThis`).
    pub global_lex: Vec<(SymId, JsValue, bool)>,
    /// Hook for dynamic `eval()` / `Function()` compilation.
    pub eval_compiler: Option<EvalCompilerFn>,
    /// Active dynamically compiled JS scripts indexed by `script_id`.
    pub scripts: Vec<Option<CompiledScript>>,
    /// Stack of `script_id`s currently executing on the call stack (pinned from GC unload).
    pub active_scripts: Vec<u32>,
}

impl Default for Runtime {
    fn default() -> Self {
        Self::new()
    }
}

impl Runtime {
    pub fn new() -> Self {
        let mut heap = Heap::new();
        let shapes = ShapeTable::new();
        let interner = Interner::new();
        let shadow = ShadowStack::new();

        // Allocate intrinsic prototype objects first so all prototypes link cleanly.
        let object_proto = heap.alloc_object(JsObject::new_ordinary(None));
        let function_proto = heap.alloc_object(JsObject::new_function(
            Some(object_proto),
            JsFunction::Native {
                func: NativeFn::ObjectProtoValueOf,
                arity: 0,
                is_constructor: false,
                name: crate::intern::SYM_EMPTY,
            },
        ));
        let array_proto = heap.alloc_object(JsObject::new_array(Some(object_proto), Vec::new()));
        let string_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let number_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let boolean_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let symbol_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let error_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let type_error_proto = heap.alloc_object(JsObject::new_ordinary(Some(error_proto)));
        let reference_error_proto = heap.alloc_object(JsObject::new_ordinary(Some(error_proto)));
        let syntax_error_proto = heap.alloc_object(JsObject::new_ordinary(Some(error_proto)));
        let range_error_proto = heap.alloc_object(JsObject::new_ordinary(Some(error_proto)));
        let uri_error_proto = heap.alloc_object(JsObject::new_ordinary(Some(error_proto)));
        let eval_error_proto = heap.alloc_object(JsObject::new_ordinary(Some(error_proto)));
        let map_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let set_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let iterator_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let array_iterator_proto = heap.alloc_object(JsObject::new_ordinary(Some(iterator_proto)));
        let string_iterator_proto = heap.alloc_object(JsObject::new_ordinary(Some(iterator_proto)));
        let map_iterator_proto = heap.alloc_object(JsObject::new_ordinary(Some(iterator_proto)));
        let set_iterator_proto = heap.alloc_object(JsObject::new_ordinary(Some(iterator_proto)));
        let generator_function_proto =
            heap.alloc_object(JsObject::new_ordinary(Some(function_proto)));
        let generator_proto = heap.alloc_object(JsObject::new_ordinary(Some(iterator_proto)));
        let global_obj = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));

        let intrinsics = Intrinsics {
            object_proto,
            function_proto,
            array_proto,
            string_proto,
            number_proto,
            boolean_proto,
            symbol_proto,
            error_proto,
            type_error_proto,
            reference_error_proto,
            syntax_error_proto,
            range_error_proto,
            uri_error_proto,
            eval_error_proto,
            map_proto,
            set_proto,
            iterator_proto,
            array_iterator_proto,
            string_iterator_proto,
            map_iterator_proto,
            set_iterator_proto,
            generator_function_proto,
            generator_proto,
            // Replaced with the real `Array.prototype.values` function during `install_realm_builtins`.
            array_proto_values: object_proto,
        };

        let mut symbol_descriptions = vec![None; FIRST_USER_SYMBOL_ID as usize];
        for &(id, _, desc) in WELL_KNOWN_SYMBOLS {
            symbol_descriptions[id as usize] = Some(desc.to_owned());
        }

        let mut rt = Self {
            heap,
            shapes,
            interner,
            shadow,
            intrinsics,
            global_obj,
            pending_exception: JsValue::UNDEFINED,
            call_depth: 0,
            next_symbol_id: FIRST_USER_SYMBOL_ID,
            symbol_descriptions,
            symbol_registry: HashMap::new(),
            symbol_registry_rev: HashMap::new(),
            global_lex: Vec::new(),
            eval_compiler: None,
            scripts: Vec::new(),
            active_scripts: Vec::new(),
        };
        builtins::install_realm_builtins(&mut rt);
        rt
    }

    // -----------------------------------------------------------------------
    // Allocation & precise mark-sweep GC
    // -----------------------------------------------------------------------

    #[inline]
    pub fn maybe_gc(&mut self) {
        if self.heap.should_collect() {
            self.gc_collect_with_extra(&[], &[]);
        }
    }

    #[inline]
    fn maybe_gc_with_extra(&mut self, extra_vals: &[JsValue], extra_refs: &[GcRef]) {
        if self.heap.should_collect() {
            self.gc_collect_with_extra(extra_vals, extra_refs);
        }
    }

    /// Runs a full mark-sweep garbage collection from all precise roots
    /// (shadow stack, realm intrinsics, global object, global lexical bindings,
    /// live scripts' constant string pools, and pending exception), returning
    /// freed object count.
    pub fn gc_collect(&mut self) -> usize {
        self.gc_collect_with_extra(&[], &[])
    }

    fn gc_collect_with_extra(&mut self, extra_vals: &[JsValue], extra_refs: &[GcRef]) -> usize {
        let mut roots = Vec::with_capacity(
            self.shadow.sp() + self.global_lex.len() + extra_vals.len() + extra_refs.len() + 32,
        );
        roots.push(self.global_obj);
        roots.extend_from_slice(&self.intrinsics.all_roots());
        if let Some(r) = self.pending_exception.as_gc_ref() {
            roots.push(r);
        }
        self.shadow.for_each_active(|v| {
            if let Some(r) = v.as_gc_ref() {
                roots.push(r);
            }
        });
        for &(_, v, _) in &self.global_lex {
            if let Some(r) = v.as_gc_ref() {
                roots.push(r);
            }
        }
        for script in self.scripts.iter().flatten() {
            roots.extend_from_slice(&script.const_strings);
        }
        for &v in extra_vals {
            if let Some(r) = v.as_gc_ref() {
                roots.push(r);
            }
        }
        roots.extend_from_slice(extra_refs);
        let freed = self.heap.collect(&roots);
        self.unload_dead_scripts();
        freed
    }

    /// Unloads dynamically compiled script modules that are neither on the active
    /// call stack nor referenced by any live compiled JS closure.
    pub fn unload_dead_scripts(&mut self) {
        if self.scripts.is_empty() {
            return;
        }
        let mut live_ids = Vec::new();
        self.heap.collect_live_script_ids(&mut live_ids);
        live_ids.extend_from_slice(&self.active_scripts);
        live_ids.sort_unstable();
        live_ids.dedup();

        for (idx, slot) in self.scripts.iter_mut().enumerate() {
            let sid = idx as u32;
            if let Some(script) = slot
                && live_ids.binary_search(&sid).is_err()
            {
                let _ = host_module_unload(script.mod_id);
                *slot = None;
            }
        }
    }

    pub fn alloc_string(&mut self, s: String) -> JsValue {
        self.maybe_gc();
        JsValue::from_string(self.heap.alloc_string(s))
    }

    pub fn alloc_ordinary_object(&mut self) -> JsValue {
        self.maybe_gc();
        let r = self
            .heap
            .alloc_object(JsObject::new_ordinary(Some(self.intrinsics.object_proto)));
        JsValue::from_object(r)
    }

    pub fn alloc_object_with_proto(&mut self, proto: Option<GcRef>) -> GcRef {
        if let Some(p) = proto {
            self.maybe_gc_with_extra(&[], &[p]);
        } else {
            self.maybe_gc();
        }
        self.heap.alloc_object(JsObject::new_ordinary(proto))
    }

    pub fn alloc_array(&mut self, elems: Vec<JsValue>) -> JsValue {
        self.maybe_gc_with_extra(&elems, &[]);
        let r = self.heap.alloc_object(JsObject::new_array(
            Some(self.intrinsics.array_proto),
            elems,
        ));
        JsValue::from_object(r)
    }

    pub fn alloc_env(&mut self, parent: Option<GcRef>, count: usize) -> GcRef {
        if let Some(p) = parent {
            self.maybe_gc_with_extra(&[], &[p]);
        } else {
            self.maybe_gc();
        }
        self.heap.alloc_env(JsEnv {
            parent,
            slots: vec![JsValue::EMPTY; count],
        })
    }

    pub fn alloc_native_fn(
        &mut self,
        name: &str,
        func: NativeFn,
        arity: u32,
        is_constructor: bool,
    ) -> GcRef {
        let name_sym = self.interner.intern(name);
        let fn_ref = self.heap.alloc_object(JsObject::new_function(
            Some(self.intrinsics.function_proto),
            JsFunction::Native {
                func,
                arity,
                is_constructor,
                name: name_sym,
            },
        ));
        let name_val = JsValue::from_string(self.heap.alloc_string(name.to_owned()));
        self.define_own_data_property(
            fn_ref,
            SYM_LENGTH,
            JsValue::from_number(f64::from(arity)),
            PropertyAttrs::new(false, false, true),
        );
        self.define_own_data_property(
            fn_ref,
            SYM_NAME,
            name_val,
            PropertyAttrs::new(false, false, true),
        );
        fn_ref
    }

    #[allow(clippy::too_many_arguments)]
    pub fn alloc_compiled_fn(
        &mut self,
        script_id: u32,
        table_slot: u32,
        arity: u32,
        env: Option<GcRef>,
        is_arrow: bool,
        is_constructor: bool,
        is_strict: bool,
        is_generator: bool,
        name: &str,
    ) -> GcRef {
        if let Some(e) = env {
            self.maybe_gc_with_extra(&[], &[e]);
        } else {
            self.maybe_gc();
        }
        let name_sym = self.interner.intern(name);
        let fn_proto = if is_generator {
            self.intrinsics.generator_function_proto
        } else {
            self.intrinsics.function_proto
        };
        let fn_ref = self.heap.alloc_object(JsObject::new_function(
            Some(fn_proto),
            JsFunction::Compiled {
                script_id,
                table_slot,
                arity,
                env,
                is_arrow,
                is_constructor: is_constructor && !is_generator,
                is_strict,
                is_generator,
                name: name_sym,
            },
        ));
        let name_val = JsValue::from_string(self.heap.alloc_string(name.to_owned()));
        self.define_own_data_property(
            fn_ref,
            SYM_LENGTH,
            JsValue::from_number(f64::from(arity)),
            PropertyAttrs::new(false, false, true),
        );
        self.define_own_data_property(
            fn_ref,
            SYM_NAME,
            name_val,
            PropertyAttrs::new(false, false, true),
        );
        if is_generator {
            let gen_proto_obj = self.heap.alloc_object(JsObject::new_ordinary(Some(
                self.intrinsics.generator_proto,
            )));
            self.define_own_data_property(
                fn_ref,
                SYM_PROTOTYPE,
                JsValue::from_object(gen_proto_obj),
                PropertyAttrs::new(true, false, false),
            );
        } else if is_constructor {
            let proto_obj = self
                .heap
                .alloc_object(JsObject::new_ordinary(Some(self.intrinsics.object_proto)));
            self.define_own_data_property(
                proto_obj,
                SYM_CONSTRUCTOR,
                JsValue::from_object(fn_ref),
                PropertyAttrs::METHOD_DEFAULT,
            );
            self.define_own_data_property(
                fn_ref,
                SYM_PROTOTYPE,
                JsValue::from_object(proto_obj),
                PropertyAttrs::new(true, false, false),
            );
        }
        fn_ref
    }

    pub fn alloc_error(&mut self, proto: GcRef, name: &str, message: &str) -> JsValue {
        let name_sym = self.interner.intern(name);
        let mut obj = JsObject::new_ordinary(Some(proto));
        obj.kind = ObjectKind::Error { name: name_sym };
        let err_ref = self.heap.alloc_object(obj);
        if !message.is_empty() {
            let msg_val = JsValue::from_string(self.heap.alloc_string(message.to_owned()));
            self.define_own_data_property(
                err_ref,
                SYM_MESSAGE,
                msg_val,
                PropertyAttrs::METHOD_DEFAULT,
            );
        }
        JsValue::from_object(err_ref)
    }

    // -----------------------------------------------------------------------
    // Exception helpers
    // -----------------------------------------------------------------------

    #[inline]
    pub fn throw_value(&mut self, val: JsValue) {
        self.pending_exception = val;
    }

    pub fn throw_error(&mut self, proto: GcRef, name: &str, msg: &str) {
        let err = self.alloc_error(proto, name, msg);
        self.pending_exception = err;
    }

    pub fn throw_type_error(&mut self, msg: &str) {
        self.throw_error(self.intrinsics.type_error_proto, "TypeError", msg);
    }

    pub fn throw_reference_error(&mut self, msg: &str) {
        self.throw_error(self.intrinsics.reference_error_proto, "ReferenceError", msg);
    }

    pub fn throw_syntax_error(&mut self, msg: &str) {
        self.throw_error(self.intrinsics.syntax_error_proto, "SyntaxError", msg);
    }

    pub fn throw_range_error(&mut self, msg: &str) {
        self.throw_error(self.intrinsics.range_error_proto, "RangeError", msg);
    }

    pub fn take_exception(&mut self) -> JsValue {
        let v = self.pending_exception;
        self.pending_exception = JsValue::UNDEFINED;
        v
    }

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
        let shape = self.heap.get_object(obj_ref).shape;
        if let Some(prop) = self.shapes.lookup(shape, key) {
            let new_shape = if prop.attrs == attrs {
                shape
            } else {
                self.shapes.transition_reconfigure(shape, key, attrs)
            };
            let obj = self.heap.get_object_mut(obj_ref);
            obj.shape = new_shape;
            obj.slots[prop.slot as usize] = PropertySlot::Data(val);
        } else {
            let (new_shape, slot) = self.shapes.transition_add(shape, key, attrs);
            let obj = self.heap.get_object_mut(obj_ref);
            obj.shape = new_shape;
            if slot >= obj.slots.len() {
                obj.slots.resize(slot + 1, PropertySlot::Deleted);
            }
            obj.slots[slot] = PropertySlot::Data(val);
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
        let acc_attrs = PropertyAttrs::accessor(attrs.enumerable(), attrs.configurable());
        let shape = self.heap.get_object(obj_ref).shape;
        if let Some(prop) = self.shapes.lookup(shape, key) {
            let new_shape = self.shapes.transition_reconfigure(shape, key, acc_attrs);
            let obj = self.heap.get_object_mut(obj_ref);
            obj.shape = new_shape;
            obj.slots[prop.slot as usize] = PropertySlot::Accessor { getter, setter };
        } else {
            let (new_shape, slot) = self.shapes.transition_add(shape, key, acc_attrs);
            let obj = self.heap.get_object_mut(obj_ref);
            obj.shape = new_shape;
            if slot >= obj.slots.len() {
                obj.slots.resize(slot + 1, PropertySlot::Deleted);
            }
            obj.slots[slot] = PropertySlot::Accessor { getter, setter };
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
            self.interner.get(key).to_owned()
        }
    }

    /// Converts an arbitrary property key `JsValue` into a [`SymId`] per ECMA-262 `ToPropertyKey`.
    pub fn to_property_key(&mut self, key: JsValue) -> JsResult<SymId> {
        if let Some(s_ref) = key.as_string_ref() {
            let s = self.heap.get_string(s_ref).to_owned();
            return Ok(self.interner.intern(&s));
        }
        if let Some(sym_id) = key.as_symbol_id() {
            return Ok(SymId::from_js_symbol(sym_id));
        }
        let prim = self.to_primitive_hint(key, ToPrimitiveHint::String)?;
        if let Some(sym_id) = prim.as_symbol_id() {
            return Ok(SymId::from_js_symbol(sym_id));
        }
        let s = self.to_string_rust(prim)?;
        Ok(self.interner.intern(&s))
    }

    /// Returns the effective prototype chain entry point for any non-nullish value.
    fn prototype_for_value(&self, val: JsValue) -> Option<GcRef> {
        match val.tag {
            TAG_OBJECT => val.as_object_ref(),
            TAG_STRING => Some(self.intrinsics.string_proto),
            TAG_NUMBER => Some(self.intrinsics.number_proto),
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
                let len = self.heap.get_string(s_ref).encode_utf16().count();
                return Ok(JsValue::from_number(len as f64));
            }
            if let Some(key_str) = self.interner.try_get(key)
                && let Some(idx) = parse_array_index_str(key_str)
                && let Some(ch) = self.heap.get_string(s_ref).chars().nth(idx)
            {
                return Ok(self.alloc_string(ch.to_string()));
            }
        }

        // Array exotic own properties: `length` and dense numeric indices.
        if let Some(obj_ref) = val.as_object_ref() {
            let obj = self.heap.get_object(obj_ref);
            match &obj.kind {
                ObjectKind::Array(elems) => {
                    if key == SYM_LENGTH {
                        return Ok(JsValue::from_number(elems.len() as f64));
                    }
                    if let Some(key_str) = self.interner.try_get(key)
                        && let Some(idx) = parse_array_index_str(key_str)
                        && let Some(&elem) = elems.get(idx)
                        && !elem.is_empty()
                    {
                        return Ok(elem);
                    }
                }
                ObjectKind::Map(entries) if key == SYM_SIZE => {
                    return Ok(JsValue::from_number(entries.len() as f64));
                }
                ObjectKind::Set(entries) if key == SYM_SIZE => {
                    return Ok(JsValue::from_number(entries.len() as f64));
                }
                _ => {}
            }
            if key == SYM_PROTO {
                return Ok(match self.heap.get_object(obj_ref).proto {
                    Some(p) => JsValue::from_object(p),
                    None => JsValue::NULL,
                });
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
            let (shape, proto) = {
                let o = self.heap.get_object(obj_ref);
                (o.shape, o.proto)
            };
            if let Some(prop) = self.shapes.lookup(shape, key) {
                let slot = self.heap.get_object(obj_ref).slots[prop.slot as usize];
                match slot {
                    PropertySlot::Data(v) => return Ok(v),
                    PropertySlot::Accessor { getter, .. } => {
                        if getter.is_undefined() {
                            return Ok(JsValue::UNDEFINED);
                        }
                        return self.call_value(getter, receiver, &[]);
                    }
                    PropertySlot::Deleted => {}
                }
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
            if let Some(obj_ref) = val.as_object_ref()
                && let ObjectKind::Array(elems) = &self.heap.get_object(obj_ref).kind
                && let Some(&v) = elems.get(idx)
                && !v.is_empty()
            {
                return Ok(v);
            }
            if let Some(s_ref) = val.as_string_ref()
                && let Some(ch) = self.heap.get_string(s_ref).chars().nth(idx)
            {
                return Ok(self.alloc_string(ch.to_string()));
            }
        }
        let sym = self.to_property_key(key_val)?;
        self.get_property_sym(val, sym)
    }

    /// Sets property `key` on `val` respecting descriptors, inherited setters,
    /// `writable`, `extensible`, array `length`/indices, and `strict` mode.
    pub fn set_property_sym(
        &mut self,
        val: JsValue,
        key: SymId,
        new_val: JsValue,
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

        // Handle `__proto__` mutation cleanly (with cycle check).
        if key == SYM_PROTO {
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
                self.heap.get_object_mut(obj_ref).proto = new_proto;
            }
            return Ok(true);
        }

        // Array exotic `length` and numeric element writes.
        if self.heap.get_object(obj_ref).is_array() {
            if key == SYM_LENGTH {
                let n = self.to_number(new_val)?;
                let new_len = to_uint32(n);
                if f64::from(new_len) != n {
                    self.throw_range_error("Invalid array length");
                    return Err(JsThrow);
                }
                let new_len = new_len as usize;
                if let ObjectKind::Array(elems) = &mut self.heap.get_object_mut(obj_ref).kind {
                    if new_len < elems.len() {
                        elems.truncate(new_len);
                    } else if new_len > elems.len() {
                        let add = new_len - elems.len();
                        if elems.try_reserve(add).is_err() {
                            self.throw_range_error("Invalid array length");
                            return Err(JsThrow);
                        }
                        elems.resize(new_len, JsValue::UNDEFINED);
                    }
                }
                return Ok(true);
            }
            if let Some(key_str) = self.interner.try_get(key)
                && let Some(idx) = parse_array_index_str(key_str)
            {
                return self.set_array_element(obj_ref, idx, new_val, strict);
            }
        }

        // Check own property first.
        let own_shape = self.heap.get_object(obj_ref).shape;
        if let Some(prop) = self.shapes.lookup(own_shape, key) {
            let slot = self.heap.get_object(obj_ref).slots[prop.slot as usize];
            match slot {
                PropertySlot::Data(_) => {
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
                    self.heap.get_object_mut(obj_ref).slots[prop.slot as usize] =
                        PropertySlot::Data(new_val);
                    return Ok(true);
                }
                PropertySlot::Accessor { setter, .. } => {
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
                    self.call_value(setter, val, &[new_val])?;
                    return Ok(true);
                }
                PropertySlot::Deleted => {}
            }
        }

        // Check prototype chain for inherited setters or non-writable data properties.
        let mut cur = self.heap.get_object(obj_ref).proto;
        let mut hops = 0usize;
        while let Some(proto_ref) = cur {
            if hops > 512 {
                break;
            }
            hops += 1;
            let (shape, next_proto) = {
                let o = self.heap.get_object(proto_ref);
                (o.shape, o.proto)
            };
            if let Some(prop) = self.shapes.lookup(shape, key) {
                let slot = self.heap.get_object(proto_ref).slots[prop.slot as usize];
                match slot {
                    PropertySlot::Accessor { setter, .. } => {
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
                        self.call_value(setter, val, &[new_val])?;
                        return Ok(true);
                    }
                    PropertySlot::Data(_) => {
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
                    PropertySlot::Deleted => {}
                }
            }
            cur = next_proto;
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

    fn set_array_element(
        &mut self,
        obj_ref: GcRef,
        idx: usize,
        new_val: JsValue,
        strict: bool,
    ) -> JsResult<bool> {
        let extensible = self.heap.get_object(obj_ref).extensible;
        if let ObjectKind::Array(elems) = &mut self.heap.get_object_mut(obj_ref).kind {
            if idx >= elems.len() {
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
                elems.resize(idx + 1, JsValue::UNDEFINED);
            }
            elems[idx] = new_val;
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
            && self.heap.get_object(obj_ref).is_array()
        {
            return self.set_array_element(obj_ref, idx, new_val, strict);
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
                if let ObjectKind::Array(elems) = &mut self.heap.get_object_mut(obj_ref).kind
                    && idx < elems.len()
                {
                    elems[idx] = JsValue::UNDEFINED;
                }
                return Ok(true);
            }
        }
        let shape = self.heap.get_object(obj_ref).shape;
        let Some(prop) = self.shapes.lookup(shape, key) else {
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
        let (new_shape, deleted_slot) = self.shapes.transition_delete(shape, key);
        let obj = self.heap.get_object_mut(obj_ref);
        obj.shape = new_shape;
        if let Some(s) = deleted_slot {
            obj.slots[s] = PropertySlot::Deleted;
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
                && idx < elems.len()
            {
                return true;
            }
        }
        self.shapes.lookup(obj.shape, key).is_some()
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
            cur = self.heap.get_object(r).proto;
        }
        false
    }

    pub fn in_op(&mut self, key_val: JsValue, rhs: JsValue) -> JsResult<bool> {
        let Some(obj_ref) = rhs.as_object_ref() else {
            self.throw_type_error("Cannot use 'in' operator to search in non-object");
            return Err(JsThrow);
        };
        let sym = self.to_property_key(key_val)?;
        Ok(self.has_property_sym(obj_ref, sym))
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
        if let ObjectKind::Function(JsFunction::Bound { target, .. }) =
            self.heap.get_object(ctor_ref).kind
        {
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
        let mut cur = self.heap.get_object(lhs_ref).proto;
        let mut hops = 0usize;
        while let Some(p) = cur {
            if p == target_proto {
                return Ok(true);
            }
            if hops > 512 {
                break;
            }
            hops += 1;
            cur = self.heap.get_object(p).proto;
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
            cur = self.heap.get_object(p).proto;
        }
        false
    }

    /// Collects own enumerable string keys (array indices first, then shape order).
    pub fn own_enumerable_keys(&self, obj_ref: GcRef) -> Vec<String> {
        let mut keys = Vec::new();
        let obj = self.heap.get_object(obj_ref);
        if let ObjectKind::Array(elems) = &obj.kind {
            for i in 0..elems.len() {
                keys.push(i.to_string());
            }
        }
        let shape = self.shapes.get(obj.shape);
        for p in &shape.props {
            if p.attrs.enumerable()
                && !p.key.is_symbol()
                && !matches!(
                    obj.slots.get(p.slot as usize),
                    None | Some(PropertySlot::Deleted)
                )
            {
                keys.push(self.interner.get(p.key).to_owned());
            }
        }
        keys
    }

    /// Collects own enumerable property keys (array indices, string keys, then
    /// enumerable Symbol keys) in ECMA-262 `OwnPropertyKeys` order.
    pub fn own_enumerable_property_keys(&mut self, obj_ref: GcRef) -> Vec<SymId> {
        let mut keys = Vec::new();
        let arr_len = match &self.heap.get_object(obj_ref).kind {
            ObjectKind::Array(elems) => elems.len(),
            _ => 0,
        };
        for i in 0..arr_len {
            let s = i.to_string();
            keys.push(self.interner.intern(&s));
        }
        let obj = self.heap.get_object(obj_ref);
        let shape = self.shapes.get(obj.shape);
        let mut sym_keys = Vec::new();
        for p in &shape.props {
            if p.attrs.enumerable()
                && !matches!(
                    obj.slots.get(p.slot as usize),
                    None | Some(PropertySlot::Deleted)
                )
            {
                if p.key.is_symbol() {
                    sym_keys.push(p.key);
                } else {
                    keys.push(p.key);
                }
            }
        }
        keys.extend(sym_keys);
        keys
    }

    /// Collects all own Symbol property keys (enumerable and non-enumerable) in insertion order.
    pub fn own_symbol_keys(&self, obj_ref: GcRef) -> Vec<u32> {
        let obj = self.heap.get_object(obj_ref);
        let shape = self.shapes.get(obj.shape);
        let mut out = Vec::new();
        for p in &shape.props {
            if let Some(sym_id) = p.key.as_js_symbol()
                && !matches!(
                    obj.slots.get(p.slot as usize),
                    None | Some(PropertySlot::Deleted)
                )
            {
                out.push(sym_id);
            }
        }
        out
    }

    /// Collects all own + inherited enumerable keys for `for..in`.
    pub fn for_in_keys(&self, val: JsValue) -> Vec<String> {
        if val.is_nullish() {
            return Vec::new();
        }
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        if let Some(s_ref) = val.as_string_ref() {
            let len = self.heap.get_string(s_ref).chars().count();
            for i in 0..len {
                let k = i.to_string();
                seen.insert(k.clone());
                out.push(k);
            }
        }
        let mut cur = self.prototype_for_value(val);
        let mut hops = 0usize;
        while let Some(r) = cur {
            if hops > 512 {
                break;
            }
            hops += 1;
            for k in self.own_enumerable_keys(r) {
                if seen.insert(k.clone()) {
                    out.push(k);
                }
            }
            cur = self.heap.get_object(r).proto;
        }
        out
    }

    /// Implements `Object.defineProperty(obj, key, desc)`.
    pub fn define_property_from_desc(
        &mut self,
        obj_ref: GcRef,
        key: SymId,
        desc: JsValue,
    ) -> JsResult<()> {
        let Some(desc_ref) = desc.as_object_ref() else {
            self.throw_type_error("Property description must be an object");
            return Err(JsThrow);
        };
        let has_get = self.has_property_sym(desc_ref, SYM_GET);
        let has_set = self.has_property_sym(desc_ref, SYM_SET);
        let has_value = self.has_property_sym(desc_ref, SYM_VALUE);
        let has_writable = self.has_property_sym(desc_ref, SYM_WRITABLE);
        if (has_get || has_set) && (has_value || has_writable) {
            self.throw_type_error(
                "Invalid property descriptor. Cannot both specify accessors and a value or writable attribute",
            );
            return Err(JsThrow);
        }

        let shape = self.heap.get_object(obj_ref).shape;
        let existing = self.shapes.lookup(shape, key);

        if existing.is_none() && !self.heap.get_object(obj_ref).extensible {
            self.throw_type_error("Cannot define property on non-extensible object");
            return Err(JsThrow);
        }

        let enumerable = if self.has_property_sym(desc_ref, SYM_ENUMERABLE) {
            let v = self.get_property_sym(desc, SYM_ENUMERABLE)?;
            self.to_boolean(v)
        } else {
            existing.is_some_and(|p| p.attrs.enumerable())
        };
        let configurable = if self.has_property_sym(desc_ref, SYM_CONFIGURABLE) {
            let v = self.get_property_sym(desc, SYM_CONFIGURABLE)?;
            self.to_boolean(v)
        } else {
            existing.is_some_and(|p| p.attrs.configurable())
        };

        if let Some(ex) = existing
            && !ex.attrs.configurable()
        {
            if configurable || enumerable != ex.attrs.enumerable() {
                self.throw_type_error("Cannot redefine non-configurable property");
                return Err(JsThrow);
            }
            if (has_get || has_set) != ex.attrs.is_accessor() {
                self.throw_type_error("Cannot redefine non-configurable property");
                return Err(JsThrow);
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
                && let PropertySlot::Accessor { getter, .. } =
                    self.heap.get_object(obj_ref).slots[ex.slot as usize]
            {
                getter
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
                && let PropertySlot::Accessor { setter, .. } =
                    self.heap.get_object(obj_ref).slots[ex.slot as usize]
            {
                setter
            } else {
                JsValue::UNDEFINED
            };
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
            } else if let Some(ex) = existing
                && let PropertySlot::Data(v) = self.heap.get_object(obj_ref).slots[ex.slot as usize]
            {
                v
            } else {
                JsValue::UNDEFINED
            };
            if let Some(ex) = existing
                && !ex.attrs.configurable()
                && !ex.attrs.writable()
            {
                if writable {
                    self.throw_type_error("Cannot redefine non-configurable property");
                    return Err(JsThrow);
                }
                if let PropertySlot::Data(old) =
                    self.heap.get_object(obj_ref).slots[ex.slot as usize]
                    && !self.same_value(old, value)
                {
                    self.throw_type_error("Cannot redefine non-configurable property");
                    return Err(JsThrow);
                }
            }
            self.define_own_data_property(
                obj_ref,
                key,
                value,
                PropertyAttrs::new(writable, enumerable, configurable),
            );
        }
        Ok(())
    }

    /// Implements `Object.getOwnPropertyDescriptor(obj, key)`.
    pub fn get_own_property_descriptor(&mut self, obj_ref: GcRef, key: SymId) -> JsValue {
        let shape = self.heap.get_object(obj_ref).shape;
        let Some(prop) = self.shapes.lookup(shape, key) else {
            // Array length / numeric index descriptors.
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
                        JsValue::TRUE,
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
                    && let Some(&val) = elems.get(idx)
                {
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
            }
            return JsValue::UNDEFINED;
        };
        let slot = self.heap.get_object(obj_ref).slots[prop.slot as usize];
        let d = self.alloc_ordinary_object();
        let dr = d.as_object_ref().unwrap();
        match slot {
            PropertySlot::Data(v) => {
                self.define_own_data_property(dr, SYM_VALUE, v, PropertyAttrs::DATA_DEFAULT);
                self.define_own_data_property(
                    dr,
                    SYM_WRITABLE,
                    JsValue::from_bool(prop.attrs.writable()),
                    PropertyAttrs::DATA_DEFAULT,
                );
            }
            PropertySlot::Accessor { getter, setter } => {
                self.define_own_data_property(dr, SYM_GET, getter, PropertyAttrs::DATA_DEFAULT);
                self.define_own_data_property(dr, SYM_SET, setter, PropertyAttrs::DATA_DEFAULT);
            }
            PropertySlot::Deleted => return JsValue::UNDEFINED,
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

    pub fn define_global_lex(&mut self, name: SymId, val: JsValue, is_const: bool) {
        if let Some(entry) = self.global_lex.iter_mut().find(|(k, _, _)| *k == name) {
            entry.1 = val;
            entry.2 = is_const;
        } else {
            self.global_lex.push((name, val, is_const));
        }
    }

    pub fn get_global_binding(&mut self, name: SymId) -> JsResult<JsValue> {
        if let Some(&(_, val, _)) = self.global_lex.iter().find(|(k, _, _)| *k == name) {
            if val.is_empty() {
                let s = self.interner.get(name).to_owned();
                self.throw_reference_error(&format!("Cannot access '{s}' before initialization"));
                return Err(JsThrow);
            }
            return Ok(val);
        }
        if self.has_property_sym(self.global_obj, name) {
            return self.get_property_sym(JsValue::from_object(self.global_obj), name);
        }
        let s = self.interner.get(name).to_owned();
        self.throw_reference_error(&format!("{s} is not defined"));
        Err(JsThrow)
    }

    pub fn set_global_binding(&mut self, name: SymId, val: JsValue, strict: bool) -> JsResult<()> {
        if let Some(entry) = self.global_lex.iter_mut().find(|(k, _, _)| *k == name) {
            if entry.1.is_empty() {
                let s = self.interner.get(name).to_owned();
                self.throw_reference_error(&format!("Cannot access '{s}' before initialization"));
                return Err(JsThrow);
            }
            if entry.2 {
                let s = self.interner.get(name).to_owned();
                self.throw_type_error(&format!("Assignment to constant variable '{s}'"));
                return Err(JsThrow);
            }
            entry.1 = val;
            return Ok(());
        }
        if strict && !self.has_property_sym(self.global_obj, name) {
            let s = self.interner.get(name).to_owned();
            self.throw_reference_error(&format!("{s} is not defined"));
            return Err(JsThrow);
        }
        self.set_property_sym(JsValue::from_object(self.global_obj), name, val, strict)?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // ECMAScript Type Conversions & Equality
    // -----------------------------------------------------------------------

    #[inline]
    pub fn is_callable(&self, val: JsValue) -> bool {
        val.as_object_ref()
            .is_some_and(|r| self.heap.get_object(r).is_callable())
    }

    #[inline]
    pub fn typeof_str(&self, val: JsValue) -> &'static str {
        match val.tag {
            TAG_UNDEFINED => "undefined",
            TAG_NULL => "object",
            TAG_BOOL => "boolean",
            TAG_NUMBER => "number",
            TAG_STRING => "string",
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
        match val.tag {
            TAG_UNDEFINED | TAG_NULL | TAG_EMPTY => false,
            TAG_BOOL => val.payload != 0,
            TAG_NUMBER => {
                let n = f64::from_bits(val.payload);
                n != 0.0 && !n.is_nan()
            }
            TAG_STRING => !self.heap.get_string(GcRef(val.payload as u32)).is_empty(),
            TAG_OBJECT | TAG_SYMBOL => true,
            _ => false,
        }
    }

    /// ECMA-262 `ToPrimitive(val, hint)` honoring `Symbol.toPrimitive`.
    pub fn to_primitive_hint(&mut self, val: JsValue, hint: ToPrimitiveHint) -> JsResult<JsValue> {
        let Some(obj_ref) = val.as_object_ref() else {
            return Ok(val);
        };
        let saved_sp = self.shadow.sp();
        if self.shadow.push(val).is_none() {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let exotic = match self.get_method(val, SYM_WK_TO_PRIMITIVE) {
            Ok(m) => m,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if let Some(method) = exotic {
            if self.shadow.push(method).is_none() {
                self.shadow.pop_to(saved_sp);
                self.throw_range_error("Maximum call stack size exceeded");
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
        if let ObjectKind::BoxedPrimitive(inner) = self.heap.get_object(obj_ref).kind {
            self.shadow.pop_to(saved_sp);
            return Ok(inner);
        }
        self.shadow.pop_to(saved_sp);
        self.throw_type_error("Cannot convert object to primitive value");
        Err(JsThrow)
    }

    pub fn to_number(&mut self, val: JsValue) -> JsResult<f64> {
        match val.tag {
            TAG_UNDEFINED => Ok(f64::NAN),
            TAG_NULL => Ok(0.0),
            TAG_BOOL => Ok(if val.payload != 0 { 1.0 } else { 0.0 }),
            TAG_NUMBER => Ok(f64::from_bits(val.payload)),
            TAG_STRING => Ok(string_to_number(
                self.heap.get_string(GcRef(val.payload as u32)),
            )),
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

    pub fn to_string_rust(&mut self, val: JsValue) -> JsResult<String> {
        match val.tag {
            TAG_UNDEFINED => Ok("undefined".to_owned()),
            TAG_NULL => Ok("null".to_owned()),
            TAG_BOOL => Ok(if val.payload != 0 { "true" } else { "false" }.to_owned()),
            TAG_NUMBER => Ok(format_number(f64::from_bits(val.payload))),
            TAG_STRING => Ok(self.heap.get_string(GcRef(val.payload as u32)).to_owned()),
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
        let saved_exc = self.pending_exception;
        match self.to_string_rust(val) {
            Ok(s) => s,
            Err(JsThrow) => {
                self.pending_exception = saved_exc;
                "[object Object]".to_owned()
            }
        }
    }

    pub fn strict_eq(&self, a: JsValue, b: JsValue) -> bool {
        if a.tag != b.tag {
            return false;
        }
        match a.tag {
            TAG_UNDEFINED | TAG_NULL => true,
            TAG_BOOL | TAG_OBJECT | TAG_SYMBOL => a.payload == b.payload,
            TAG_NUMBER => f64::from_bits(a.payload) == f64::from_bits(b.payload),
            TAG_STRING => {
                self.heap.get_string(GcRef(a.payload as u32))
                    == self.heap.get_string(GcRef(b.payload as u32))
            }
            _ => false,
        }
    }

    pub fn same_value(&self, a: JsValue, b: JsValue) -> bool {
        if a.tag != b.tag {
            return false;
        }
        if a.tag == TAG_NUMBER {
            let na = f64::from_bits(a.payload);
            let nb = f64::from_bits(b.payload);
            if na.is_nan() && nb.is_nan() {
                return true;
            }
            return a.payload == b.payload;
        }
        self.strict_eq(a, b)
    }

    pub fn same_value_zero(&self, a: JsValue, b: JsValue) -> bool {
        if a.tag == TAG_NUMBER && b.tag == TAG_NUMBER {
            let na = f64::from_bits(a.payload);
            let nb = f64::from_bits(b.payload);
            if na.is_nan() && nb.is_nan() {
                return true;
            }
            return na == nb;
        }
        self.strict_eq(a, b)
    }

    pub fn abstract_eq(&mut self, a: JsValue, b: JsValue) -> JsResult<bool> {
        if a.tag == b.tag {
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
        if a.is_bool() {
            let na = JsValue::from_number(if a.payload != 0 { 1.0 } else { 0.0 });
            return self.abstract_eq(na, b);
        }
        if b.is_bool() {
            let nb = JsValue::from_number(if b.payload != 0 { 1.0 } else { 0.0 });
            return self.abstract_eq(a, nb);
        }
        if (a.is_string() || a.is_number() || a.is_symbol()) && b.is_object() {
            let pb = self.to_primitive_hint(b, ToPrimitiveHint::Default)?;
            return self.abstract_eq(a, pb);
        }
        if a.is_object() && (b.is_string() || b.is_number() || b.is_symbol()) {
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
        let saved_sp = self.shadow.sp();
        let lp = self.to_primitive_hint(lhs, ToPrimitiveHint::Default)?;
        if self.shadow.push(lp).is_none() {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let rp = match self.to_primitive_hint(rhs, ToPrimitiveHint::Default) {
            Ok(v) => v,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if self.shadow.push(rp).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let res = if lp.is_string() || rp.is_string() {
            let ls = self.to_string_rust(lp);
            let rs = ls.and_then(|ls| self.to_string_rust(rp).map(|rs| (ls, rs)));
            rs.map(|(ls, rs)| {
                let mut out = String::with_capacity(ls.len() + rs.len());
                out.push_str(&ls);
                out.push_str(&rs);
                self.alloc_string(out)
            })
        } else {
            self.to_number(lp)
                .and_then(|a| self.to_number(rp).map(|b| JsValue::from_number(a + b)))
        };
        self.shadow.pop_to(saved_sp);
        res
    }

    pub fn op_sub(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let a = self.to_number(lhs)?;
        let b = self.to_number(rhs)?;
        Ok(JsValue::from_number(a - b))
    }

    pub fn op_mul(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let a = self.to_number(lhs)?;
        let b = self.to_number(rhs)?;
        Ok(JsValue::from_number(a * b))
    }

    pub fn op_div(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let a = self.to_number(lhs)?;
        let b = self.to_number(rhs)?;
        Ok(JsValue::from_number(a / b))
    }

    pub fn op_mod(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let a = self.to_number(lhs)?;
        let b = self.to_number(rhs)?;
        Ok(JsValue::from_number(a % b))
    }

    pub fn op_pow(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let a = self.to_number(lhs)?;
        let b = self.to_number(rhs)?;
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
        let a = to_int32(self.to_number(lhs)?);
        let b = to_int32(self.to_number(rhs)?);
        Ok(JsValue::from_i32(a & b))
    }

    pub fn op_bit_or(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let a = to_int32(self.to_number(lhs)?);
        let b = to_int32(self.to_number(rhs)?);
        Ok(JsValue::from_i32(a | b))
    }

    pub fn op_bit_xor(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let a = to_int32(self.to_number(lhs)?);
        let b = to_int32(self.to_number(rhs)?);
        Ok(JsValue::from_i32(a ^ b))
    }

    pub fn op_shl(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let a = to_int32(self.to_number(lhs)?);
        let b = to_uint32(self.to_number(rhs)?) & 0x1f;
        Ok(JsValue::from_i32(a.wrapping_shl(b)))
    }

    pub fn op_shr(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let a = to_int32(self.to_number(lhs)?);
        let b = to_uint32(self.to_number(rhs)?) & 0x1f;
        Ok(JsValue::from_i32(a.wrapping_shr(b)))
    }

    pub fn op_ushr(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let a = to_uint32(self.to_number(lhs)?);
        let b = to_uint32(self.to_number(rhs)?) & 0x1f;
        Ok(JsValue::from_number(f64::from(a.wrapping_shr(b))))
    }

    pub fn op_bit_not(&mut self, val: JsValue) -> JsResult<JsValue> {
        let a = to_int32(self.to_number(val)?);
        Ok(JsValue::from_i32(!a))
    }

    /// ECMA-262 `AbstractRelationalComparison(x, y, leftFirst)`.
    /// Returns `Some(true)` if `x < y`, `Some(false)` if `!(x < y)`, `None` if `NaN`.
    fn abstract_lt(&mut self, x: JsValue, y: JsValue, left_first: bool) -> JsResult<Option<bool>> {
        let saved_sp = self.shadow.sp();
        let (px, py) = if left_first {
            let px = self.to_primitive_hint(x, ToPrimitiveHint::Number)?;
            if self.shadow.push(px).is_none() {
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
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
            if self.shadow.push(py).is_none() {
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let px = match self.to_primitive_hint(x, ToPrimitiveHint::Number) {
                Ok(v) => v,
                Err(JsThrow) => {
                    self.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            (px, py)
        };
        if self.shadow.push(if left_first { py } else { px }).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let res = if let (Some(sx), Some(sy)) = (px.as_string_ref(), py.as_string_ref()) {
            let a = self.heap.get_string(sx);
            let b = self.heap.get_string(sy);
            Ok(Some(a.encode_utf16().lt(b.encode_utf16())))
        } else {
            self.to_number(px).and_then(|nx| {
                self.to_number(py).map(|ny| {
                    if nx.is_nan() || ny.is_nan() {
                        None
                    } else {
                        Some(nx < ny)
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

    // -----------------------------------------------------------------------
    // Function Call & Construct
    // -----------------------------------------------------------------------

    pub fn call_value(
        &mut self,
        callee: JsValue,
        this_arg: JsValue,
        args: &[JsValue],
    ) -> JsResult<JsValue> {
        let Some(fn_ref) = callee.as_object_ref() else {
            self.throw_type_error("Value is not a function");
            return Err(JsThrow);
        };
        let func = match &self.heap.get_object(fn_ref).kind {
            ObjectKind::Function(f) => f.clone(),
            _ => {
                self.throw_type_error("Object is not a function");
                return Err(JsThrow);
            }
        };
        if self.call_depth >= MAX_CALL_DEPTH {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        self.call_depth += 1;
        let res = match func {
            JsFunction::Native { func, .. } => {
                builtins::call_native(self, func, this_arg, args, false)
            }
            JsFunction::Bound {
                target,
                bound_this,
                bound_args,
            } => {
                let mut combined = Vec::with_capacity(bound_args.len() + args.len());
                combined.extend_from_slice(&bound_args);
                combined.extend_from_slice(args);
                self.call_value(JsValue::from_object(target), bound_this, &combined)
            }
            JsFunction::Compiled {
                script_id,
                table_slot,
                env,
                is_strict,
                is_generator,
                ..
            } => {
                let effective_this = if !is_strict && this_arg.is_nullish() {
                    JsValue::from_object(self.global_obj)
                } else {
                    this_arg
                };
                if is_generator {
                    let saved_sp = self.shadow.sp();
                    let mut root_ok = self.shadow.push(effective_this).is_some()
                        && self.shadow.push(callee).is_some();
                    if let Some(e) = env {
                        root_ok = root_ok && self.shadow.push(JsValue::from_env(e)).is_some();
                    }
                    for &a in args {
                        root_ok = root_ok && self.shadow.push(a).is_some();
                    }
                    if !root_ok {
                        self.shadow.pop_to(saved_sp);
                        self.throw_range_error("Maximum call stack size exceeded");
                        return Err(JsThrow);
                    }
                    let proto_val = match self.get_property_sym(callee, SYM_PROTOTYPE) {
                        Ok(v) => v,
                        Err(JsThrow) => {
                            self.shadow.pop_to(saved_sp);
                            return Err(JsThrow);
                        }
                    };
                    let gen_proto = proto_val
                        .as_object_ref()
                        .unwrap_or(self.intrinsics.generator_proto);
                    let mut obj = JsObject::new_ordinary(Some(gen_proto));
                    obj.kind = ObjectKind::Generator(GeneratorData {
                        script_id,
                        table_slot,
                        status: GenStatus::SuspendedStart,
                        pc: 0,
                        saved_env: env,
                        saved_slots: Vec::new(),
                        this_val: effective_this,
                        args: args.to_vec(),
                        outer_env: env,
                        resume_kind: GenResumeKind::Next,
                        resume_val: JsValue::UNDEFINED,
                        yield_val: JsValue::UNDEFINED,
                        did_yield: false,
                    });
                    let gen_ref = self.heap.alloc_object(obj);
                    self.shadow.pop_to(saved_sp);
                    Ok(JsValue::from_object(gen_ref))
                } else {
                    self.invoke_compiled(script_id, table_slot, effective_this, args, env)
                }
            }
        };
        self.call_depth -= 1;
        res
    }

    pub fn construct_value(&mut self, callee: JsValue, args: &[JsValue]) -> JsResult<JsValue> {
        let Some(fn_ref) = callee.as_object_ref() else {
            self.throw_type_error("Value is not a constructor");
            return Err(JsThrow);
        };
        let func = match &self.heap.get_object(fn_ref).kind {
            ObjectKind::Function(f) => f.clone(),
            _ => {
                self.throw_type_error("Object is not a constructor");
                return Err(JsThrow);
            }
        };
        if self.call_depth >= MAX_CALL_DEPTH {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        self.call_depth += 1;
        let res = match func {
            JsFunction::Native {
                func,
                is_constructor,
                ..
            } => {
                if !is_constructor {
                    self.throw_type_error("Function is not a constructor");
                    Err(JsThrow)
                } else {
                    builtins::call_native(self, func, JsValue::UNDEFINED, args, true)
                }
            }
            JsFunction::Bound {
                target, bound_args, ..
            } => {
                let mut combined = Vec::with_capacity(bound_args.len() + args.len());
                combined.extend_from_slice(&bound_args);
                combined.extend_from_slice(args);
                self.construct_value(JsValue::from_object(target), &combined)
            }
            JsFunction::Compiled {
                script_id,
                table_slot,
                env,
                is_constructor,
                ..
            } => self.construct_compiled(callee, script_id, table_slot, env, is_constructor, args),
        };
        self.call_depth -= 1;
        res
    }

    fn construct_compiled(
        &mut self,
        callee: JsValue,
        script_id: u32,
        table_slot: u32,
        env: Option<GcRef>,
        is_constructor: bool,
        args: &[JsValue],
    ) -> JsResult<JsValue> {
        if !is_constructor {
            self.throw_type_error("Function is not a constructor");
            return Err(JsThrow);
        }
        let saved_sp = self.shadow.sp();
        // Root `args` across the `prototype` property lookup and instance allocation.
        for &a in args {
            if self.shadow.push(a).is_none() {
                self.shadow.pop_to(saved_sp);
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
        }
        let proto_val = match self.get_property_sym(callee, SYM_PROTOTYPE) {
            Ok(v) => v,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        let proto_ref = proto_val
            .as_object_ref()
            .unwrap_or(self.intrinsics.object_proto);
        let instance = JsValue::from_object(self.alloc_object_with_proto(Some(proto_ref)));
        if self.shadow.push(instance).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let ret = self.invoke_compiled(script_id, table_slot, instance, args, env);
        self.shadow.pop_to(saved_sp);
        match ret {
            Ok(v) if v.is_object() => Ok(v),
            Ok(_) => Ok(instance),
            Err(JsThrow) => Err(JsThrow),
        }
    }

    /// Invokes a dynamically compiled JS-to-WASM function via `call_indirect`
    /// with all arguments, `this`, and return slot precisely GC-rooted on `self.shadow`.
    pub fn invoke_compiled(
        &mut self,
        script_id: u32,
        table_slot: u32,
        this_arg: JsValue,
        args: &[JsValue],
        env: Option<GcRef>,
    ) -> JsResult<JsValue> {
        let saved_sp = self.shadow.sp();
        // Reserve [ret_slot, this_slot, args[0..argc]] on the shadow stack.
        let Some(ret_slot) = self.shadow.push(JsValue::UNDEFINED) else {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        };
        let Some(this_slot) = self.shadow.push(this_arg) else {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        };
        let args_base = self.shadow.sp();
        for &a in args {
            if self.shadow.push(a).is_none() {
                self.shadow.pop_to(saved_sp);
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
        }
        // Root the closure environment on the shadow stack as well if present.
        if let Some(env_gcref) = env
            && self.shadow.push(JsValue::from_env(env_gcref)).is_none()
        {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let env_ref = env.map_or(u32::MAX, |r| r.0);
        self.active_scripts.push(script_id);
        let rt_ptr = (self as *mut Runtime) as usize as u32;
        // SAFETY: `rt_ptr` points to this dormant `Runtime`, and `table_slot`
        // was registered for a validated compiled JS function in `scripts[script_id]`.
        let status = unsafe {
            call_compiled_js(
                table_slot,
                rt_ptr,
                ret_slot as u32,
                this_slot as u32,
                args_base as u32,
                args.len() as u32,
                env_ref,
            )
        };
        self.active_scripts.pop();
        let result = self.shadow.get(ret_slot);
        self.shadow.pop_to(saved_sp);
        if status == 0 {
            Ok(result)
        } else {
            Err(JsThrow)
        }
    }

    /// Resumes an ES6 Generator instance via `.next(v)`, `.return(v)`, or `.throw(e)`.
    pub fn resume_generator(
        &mut self,
        gen_val: JsValue,
        kind: GenResumeKind,
        arg_val: JsValue,
    ) -> JsResult<JsValue> {
        let Some(gen_ref) = gen_val.as_object_ref() else {
            self.throw_type_error("Generator.prototype method requires a Generator");
            return Err(JsThrow);
        };
        let (status, script_id, table_slot, outer_env, init_args) =
            match &self.heap.get_object(gen_ref).kind {
                ObjectKind::Generator(g) => (
                    g.status,
                    g.script_id,
                    g.table_slot,
                    g.outer_env,
                    if g.status == GenStatus::SuspendedStart {
                        g.args.clone()
                    } else {
                        Vec::new()
                    },
                ),
                _ => {
                    self.throw_type_error("Generator.prototype method requires a Generator");
                    return Err(JsThrow);
                }
            };

        match status {
            GenStatus::Executing => {
                self.throw_type_error("Generator is already running");
                return Err(JsThrow);
            }
            GenStatus::Completed => {
                return match kind {
                    GenResumeKind::Next => self.alloc_iter_result(JsValue::UNDEFINED, true),
                    GenResumeKind::Return => self.alloc_iter_result(arg_val, true),
                    GenResumeKind::Throw => {
                        self.pending_exception = arg_val;
                        Err(JsThrow)
                    }
                };
            }
            GenStatus::SuspendedStart => {
                if kind == GenResumeKind::Return {
                    if let ObjectKind::Generator(g) = &mut self.heap.get_object_mut(gen_ref).kind {
                        g.status = GenStatus::Completed;
                        g.saved_slots.clear();
                        g.args.clear();
                        g.saved_env = None;
                    }
                    return self.alloc_iter_result(arg_val, true);
                }
                if kind == GenResumeKind::Throw {
                    if let ObjectKind::Generator(g) = &mut self.heap.get_object_mut(gen_ref).kind {
                        g.status = GenStatus::Completed;
                        g.saved_slots.clear();
                        g.args.clear();
                        g.saved_env = None;
                    }
                    self.pending_exception = arg_val;
                    return Err(JsThrow);
                }
            }
            GenStatus::SuspendedYield => {}
        }

        if let ObjectKind::Generator(g) = &mut self.heap.get_object_mut(gen_ref).kind {
            g.status = GenStatus::Executing;
            g.resume_kind = kind;
            g.resume_val = arg_val;
            g.did_yield = false;
            g.yield_val = JsValue::UNDEFINED;
        }

        let call_res = self.invoke_compiled(script_id, table_slot, gen_val, &init_args, outer_env);
        match call_res {
            Err(JsThrow) => {
                if let ObjectKind::Generator(g) = &mut self.heap.get_object_mut(gen_ref).kind {
                    g.status = GenStatus::Completed;
                    g.saved_slots.clear();
                    g.args.clear();
                    g.saved_env = None;
                }
                Err(JsThrow)
            }
            Ok(_) => {
                let (did_yield, out_val) = match &mut self.heap.get_object_mut(gen_ref).kind {
                    ObjectKind::Generator(g) => {
                        let dy = g.did_yield;
                        let val = g.yield_val;
                        g.args.clear();
                        if dy {
                            g.status = GenStatus::SuspendedYield;
                        } else {
                            g.status = GenStatus::Completed;
                            g.saved_slots.clear();
                            g.saved_env = None;
                        }
                        (dy, val)
                    }
                    _ => unreachable!(),
                };
                self.alloc_iter_result(out_val, !did_yield)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json;

    #[test]
    fn js_value_128bit_alignment_and_ieee754_semantics() {
        assert_eq!(std::mem::size_of::<JsValue>(), 16);
        assert_eq!(std::mem::align_of::<JsValue>(), 16);

        let rt = Runtime::new();
        let pos_zero = JsValue::from_number(0.0);
        let neg_zero = JsValue::from_number(-0.0);
        let nan = JsValue::from_number(f64::NAN);

        assert!(rt.strict_eq(pos_zero, neg_zero));
        assert!(!rt.same_value(pos_zero, neg_zero));
        assert!(rt.same_value_zero(pos_zero, neg_zero));
        assert!(!rt.strict_eq(nan, nan));
        assert!(rt.same_value(nan, nan));
        assert!(rt.same_value_zero(nan, nan));
    }

    #[test]
    fn tracing_gc_collects_cycles_and_preserves_shadow_stack_roots() {
        let mut rt = Runtime::new();
        rt.gc_collect();
        let baseline = rt.heap.live_count();

        // Build an unreachable cycle: a.next = b; b.next = a; plus closure env cycle.
        let sym_next = rt.interner.intern("next");
        let a = rt.alloc_ordinary_object();
        let b = rt.alloc_ordinary_object();
        rt.set_property_sym(a, sym_next, b, true).unwrap();
        rt.set_property_sym(b, sym_next, a, true).unwrap();

        let env_ref = rt.alloc_env(None, 2);
        let fn_ref =
            rt.alloc_compiled_fn(0, 99, 1, Some(env_ref), false, true, true, false, "cyclic");
        rt.heap.get_env_mut(env_ref).slots[0] = JsValue::from_object(fn_ref);

        // Build a rooted object chain on the shadow stack that MUST survive GC.
        let saved_sp = rt.shadow.sp();
        let rooted = rt.alloc_ordinary_object();
        let payload = rt.alloc_string("alive".to_owned());
        rt.set_property_sym(rooted, sym_next, payload, true)
            .unwrap();
        rt.shadow.push(rooted).unwrap();

        assert!(rt.heap.live_count() > baseline + 4);
        let freed = rt.gc_collect();
        assert!(
            freed >= 4,
            "unreachable cycle must be reclaimed, freed={freed}"
        );
        assert!(!rt.heap.is_live(a.as_object_ref().unwrap()));
        assert!(!rt.heap.is_live(b.as_object_ref().unwrap()));
        assert!(!rt.heap.is_live(env_ref));
        assert!(!rt.heap.is_live(fn_ref));

        // Rooted object and its string property survived intact.
        assert!(rt.heap.is_live(rooted.as_object_ref().unwrap()));
        let got = rt.get_property_sym(rooted, sym_next).unwrap();
        assert_eq!(rt.to_string_rust(got).unwrap(), "alive");

        // Pop root -> next GC reclaims `rooted` + `"alive"` back to baseline!
        rt.shadow.pop_to(saved_sp);
        let freed2 = rt.gc_collect();
        assert_eq!(freed2, 2);
        assert_eq!(rt.heap.live_count(), baseline);
    }

    #[test]
    fn shapes_prototypes_descriptors_accessors_and_freeze() {
        let mut rt = Runtime::new();
        let sym_x = rt.interner.intern("x");
        let sym_y = rt.interner.intern("y");

        // Two objects constructed with the same property sequence share the exact same ShapeId.
        let o1 = rt.alloc_ordinary_object();
        let o2 = rt.alloc_ordinary_object();
        rt.set_property_sym(o1, sym_x, JsValue::from_i32(1), true)
            .unwrap();
        rt.set_property_sym(o1, sym_y, JsValue::from_i32(2), true)
            .unwrap();
        rt.set_property_sym(o2, sym_x, JsValue::from_i32(10), true)
            .unwrap();
        rt.set_property_sym(o2, sym_y, JsValue::from_i32(20), true)
            .unwrap();
        assert_eq!(
            rt.heap.get_object(o1.as_object_ref().unwrap()).shape,
            rt.heap.get_object(o2.as_object_ref().unwrap()).shape
        );

        // Prototype inheritance & shadowing.
        let child = JsValue::from_object(rt.alloc_object_with_proto(o1.as_object_ref()));
        assert_eq!(
            rt.get_property_sym(child, sym_x).unwrap().as_number(),
            Some(1.0)
        );
        rt.set_property_sym(child, sym_x, JsValue::from_i32(99), true)
            .unwrap();
        assert_eq!(
            rt.get_property_sym(child, sym_x).unwrap().as_number(),
            Some(99.0)
        );
        assert_eq!(
            rt.get_property_sym(o1, sym_x).unwrap().as_number(),
            Some(1.0)
        );

        // Non-writable property rejects writes in strict mode.
        let sym_ro = rt.interner.intern("ro");
        rt.define_own_data_property(
            o1.as_object_ref().unwrap(),
            sym_ro,
            JsValue::from_i32(7),
            PropertyAttrs::new(false, true, false),
        );
        assert!(
            rt.set_property_sym(o1, sym_ro, JsValue::from_i32(8), true)
                .is_err()
        );
        assert_eq!(
            rt.get_property_sym(o1, sym_ro).unwrap().as_number(),
            Some(7.0)
        );
        assert!(rt.delete_property_sym(o1, sym_ro, true).is_err());

        // Error subclass instanceof chain: TypeError -> Error -> Object.
        let te_sym = rt.interner.intern("TypeError");
        let err_sym = rt.interner.intern("Error");
        let te_ctor = rt.get_global_binding(te_sym).unwrap();
        let err_ctor = rt.get_global_binding(err_sym).unwrap();
        let msg = rt.alloc_string("bad".to_owned());
        let te = rt.construct_value(te_ctor, &[msg]).unwrap();
        assert!(rt.instanceof_op(te, te_ctor).unwrap());
        assert!(rt.instanceof_op(te, err_ctor).unwrap());
        assert_eq!(rt.to_string_rust(te).unwrap(), "TypeError: bad");
    }

    #[test]
    fn json_parse_stringify_and_cycle_rejection() {
        let mut rt = Runtime::new();
        let parsed = json::parse(
            &mut rt,
            r#"{"a":1,"b":[true,null,"hi\n\u0041\uD83D\uDE00"],"c":-3.5e1}"#,
        )
        .unwrap();
        let out = json::stringify(&mut rt, parsed).unwrap().unwrap();
        assert_eq!(out, r#"{"a":1,"b":[true,null,"hi\nA😀"],"c":-35}"#);

        // Cycle throws TypeError.
        let cyc = rt.alloc_ordinary_object();
        let sym_self = rt.interner.intern("self");
        rt.set_property_sym(cyc, sym_self, cyc, true).unwrap();
        assert!(json::stringify(&mut rt, cyc).is_err());
        let exc = rt.take_exception();
        assert!(rt.format_display(exc).contains("TypeError"));
    }
}
