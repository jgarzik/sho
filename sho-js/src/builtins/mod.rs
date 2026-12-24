//! ECMAScript standard built-in constructors, prototypes, and global functions.

pub(crate) mod array;
mod collections;
mod function_symbol;
mod iterators;
pub(crate) mod number_math;
mod object;
mod promise;
mod string;
mod weak_refs;

pub(crate) use array::{alloc_rooted_empty_array, push_array_elem};
pub(crate) use collections::{map_delete, map_get, map_has, map_set, set_add, set_delete, set_has};
pub(crate) use object::make_error_instance;

pub(super) const MAX_SAFE_ARRAY_LENGTH: u64 = (1u64 << 53) - 1;
pub(super) const MAX_ARRAY_ALLOC_LEN: usize = 2_097_152;

use crate::gc::{BuiltinFn, FunctionSymbolFn, NativeFn, ObjectKind, PropertyAttrs};
use crate::intern::{SYM_CONSTRUCTOR, SYM_PROTOTYPE, SYM_WK_TO_STRING_TAG};
use crate::runtime::Runtime;
use crate::value::{GcRef, JsResult, JsThrow, JsValue, SymId};

/// Installs all standard realm globals, constructors, and prototype methods onto `rt`.
pub fn install_realm_builtins(rt: &mut Runtime) {
    let mut rt_guard = rt.inhibit_gc();
    let rt: &mut Runtime = &mut rt_guard;
    let global = rt.global_obj;

    // `globalThis`, `undefined`, `NaN`, `Infinity`
    define_data(
        rt,
        global,
        "globalThis",
        JsValue::from_object(global),
        PropertyAttrs::METHOD_DEFAULT,
    );
    define_data(
        rt,
        global,
        "undefined",
        JsValue::UNDEFINED,
        PropertyAttrs::CONST_HIDDEN,
    );
    define_data(
        rt,
        global,
        "NaN",
        JsValue::from_number(f64::NAN),
        PropertyAttrs::CONST_HIDDEN,
    );
    define_data(
        rt,
        global,
        "Infinity",
        JsValue::from_number(f64::INFINITY),
        PropertyAttrs::CONST_HIDDEN,
    );

    let (parse_int_fn, parse_float_fn) = number_math::install_global_numeric_fns(rt, global);
    string::install_global_uri_fns(rt, global);
    function_symbol::install_global_host_fns(rt, global);

    object::install_object_builtins(rt, global);
    let fn_ctor = function_symbol::install_function_builtins(rt, global);
    array::install_array_builtins(rt, global);
    string::install_string_builtins(rt, global);
    number_math::install_number_math_builtins(rt, global, parse_int_fn, parse_float_fn);
    object::install_json_and_error_builtins(rt, global);
    collections::install_collection_builtins(rt, global);
    weak_refs::install_weak_ref_builtins(rt, global);
    iterators::install_iterator_builtins(rt, global);
    function_symbol::install_generator_async_and_symbol_builtins(rt, global, fn_ctor);
    promise::install_promise_builtins(rt, global);

    crate::regexp_builtins::install_regexp_builtins(rt);
    crate::proxy::install_proxy_and_reflect(rt, global);
    crate::date::install_date_builtins(rt, global);
    crate::typed_array::install_typed_array_builtins(rt, global);
    crate::intl::install_intl_builtins(rt, global);
    crate::temporal::install_temporal_builtins(rt, global);
    crate::shadow_realm::install_shadow_realm(rt);
    crate::wasm_api::install_webassembly(rt);

    // Enable inline `Array.prototype.push` and `String.prototype.*` fast paths
    // now that all builtin prototype properties have been installed. Mark
    // `Object.prototype`, `Array.prototype`, and `String.prototype` as `is_proto`
    // so inline SET ICs cannot bypass `note_obj_mutated` invalidation.
    rt.heap.get_object_mut(rt.intrinsics.object_proto).is_proto = true;
    rt.heap.get_object_mut(rt.intrinsics.array_proto).is_proto = true;
    rt.heap.get_object_mut(rt.intrinsics.string_proto).is_proto = true;
    rt.heap
        .get_object_mut(rt.intrinsics.typed_array_proto)
        .is_proto = true;
    for p in rt.intrinsics.typed_array_protos {
        rt.heap.get_object_mut(p).is_proto = true;
    }
    rt.fast_array_proto = rt.intrinsics.array_proto.0;
    rt.fast_string_valid = 1;
    rt.fast_map_proto = rt.intrinsics.map_proto.0;
    rt.fast_set_proto = rt.intrinsics.set_proto.0;
    rt.fast_promise_proto = rt.intrinsics.promise_proto.0;
    rt.fast_ta_valid = 1;
}

impl Runtime {
    /// Allocates a JS built-in function using declarative [`crate::gc::BuiltinMeta`].
    pub(crate) fn alloc_native_builtin<F: BuiltinFn>(&mut self, func: F) -> GcRef {
        let meta = func.meta();
        self.alloc_native_fn(meta.name, func.into(), meta.arity, meta.is_constructor)
    }
}

pub(crate) fn define_to_string_tag(rt: &mut Runtime, obj: GcRef, tag: &str) {
    let val = rt.alloc_string(tag.to_owned());
    rt.define_own_data_property(
        obj,
        SYM_WK_TO_STRING_TAG,
        val,
        PropertyAttrs::new(false, false, true),
    );
}

pub(crate) fn define_data(
    rt: &mut Runtime,
    obj: GcRef,
    name: &str,
    val: JsValue,
    attrs: PropertyAttrs,
) {
    let sym = rt.interner.intern(name);
    rt.define_own_data_property(obj, sym, val, attrs);
}

pub(crate) fn define_method(rt: &mut Runtime, obj: GcRef, name: &str, func: NativeFn, arity: u32) {
    let fn_ref = rt.alloc_native_fn(name, func, arity, false);
    define_data(
        rt,
        obj,
        name,
        JsValue::from_object(fn_ref),
        PropertyAttrs::METHOD_DEFAULT,
    );
}

pub(crate) fn install_method<F: BuiltinFn>(rt: &mut Runtime, obj: GcRef, func: F) {
    let meta = func.meta();
    let fn_ref = rt.alloc_native_fn(meta.name, func.into(), meta.arity, meta.is_constructor);
    define_data(
        rt,
        obj,
        meta.name,
        JsValue::from_object(fn_ref),
        PropertyAttrs::METHOD_DEFAULT,
    );
}

pub(crate) fn install_methods<F: BuiltinFn>(rt: &mut Runtime, obj: GcRef, funcs: &[F]) {
    for &func in funcs {
        install_method(rt, obj, func);
    }
}

pub(crate) fn install_method_alias<F: BuiltinFn>(
    rt: &mut Runtime,
    obj: GcRef,
    prop_name: &str,
    func: F,
    arity: u32,
) {
    define_method(rt, obj, prop_name, func.into(), arity);
}

pub(crate) fn install_getter<F: BuiltinFn>(rt: &mut Runtime, obj: GcRef, prop_name: &str, func: F) {
    let getter = rt.alloc_native_builtin(func);
    let sym = rt.interner.intern(prop_name);
    rt.define_own_accessor_property(
        obj,
        sym,
        JsValue::from_object(getter),
        JsValue::UNDEFINED,
        PropertyAttrs::accessor(false, true),
    );
}

pub(crate) fn install_sym_getter<F: BuiltinFn>(rt: &mut Runtime, obj: GcRef, sym: SymId, func: F) {
    let getter = rt.alloc_native_builtin(func);
    rt.define_own_accessor_property(
        obj,
        sym,
        JsValue::from_object(getter),
        JsValue::UNDEFINED,
        PropertyAttrs::accessor(false, true),
    );
}

pub(crate) fn install_sym_method<F: BuiltinFn>(
    rt: &mut Runtime,
    obj: GcRef,
    sym: SymId,
    func: F,
    attrs: PropertyAttrs,
) {
    let fn_ref = rt.alloc_native_builtin(func);
    rt.define_own_data_property(obj, sym, JsValue::from_object(fn_ref), attrs);
}

pub(crate) fn install_accessor<F: BuiltinFn>(
    rt: &mut Runtime,
    obj: GcRef,
    sym: SymId,
    get_fn: F,
    set_fn: F,
    attrs: PropertyAttrs,
) {
    let getter = rt.alloc_native_builtin(get_fn);
    let setter = rt.alloc_native_builtin(set_fn);
    rt.define_own_accessor_property(
        obj,
        sym,
        JsValue::from_object(getter),
        JsValue::from_object(setter),
        attrs,
    );
}

pub(crate) fn install_global_ctor<F: BuiltinFn>(
    rt: &mut Runtime,
    global: GcRef,
    func: F,
    proto: GcRef,
) -> GcRef {
    let meta = func.meta();
    let ctor = rt.alloc_native_fn(meta.name, func.into(), meta.arity, meta.is_constructor);
    link_ctor_proto(rt, ctor, proto);
    define_data(
        rt,
        global,
        meta.name,
        JsValue::from_object(ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );
    ctor
}

pub(crate) fn link_ctor_proto(rt: &mut Runtime, ctor: GcRef, proto: GcRef) {
    rt.define_own_data_property(
        ctor,
        SYM_PROTOTYPE,
        JsValue::from_object(proto),
        PropertyAttrs::CONST_HIDDEN,
    );
    rt.define_own_data_property(
        proto,
        SYM_CONSTRUCTOR,
        JsValue::from_object(ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );
}

/// Dispatches a built-in native function call inside an RAII [`ShadowScope`]
/// so any temporary roots pushed by native handlers are guaranteed to unwind on
/// every normal return or `?` exception path.
pub fn call_native(
    rt: &mut Runtime,
    func: NativeFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    rt.with_shadow_scope(|rt| call_native_inner(rt, func, this_arg, args, is_construct))
}

fn call_native_inner(
    rt: &mut Runtime,
    func: NativeFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    match func {
        NativeFn::Object(f) => object::call_object_native(rt, f, this_arg, args, is_construct),
        NativeFn::Array(f) => array::call_array_native(rt, f, this_arg, args, is_construct),
        NativeFn::String(f) => string::call_string_native(rt, f, this_arg, args, is_construct),
        NativeFn::NumberMath(f) => {
            number_math::call_number_math_native(rt, f, this_arg, args, is_construct)
        }
        NativeFn::Collection(f) => {
            collections::call_collections_native(rt, f, this_arg, args, is_construct)
        }
        NativeFn::WeakRef(f) => {
            weak_refs::call_weak_refs_native(rt, f, this_arg, args, is_construct)
        }
        NativeFn::Iterator(f) => {
            iterators::call_iterator_native(rt, f, this_arg, args, is_construct)
        }
        NativeFn::FunctionSymbol(f) => {
            function_symbol::call_function_symbol_native(rt, f, this_arg, args, is_construct)
        }
        NativeFn::Promise(f) => promise::call_promise_native(rt, f, this_arg, args, is_construct),
        NativeFn::ShadowRealm(f) => {
            crate::shadow_realm::call_shadow_realm_native(rt, f, this_arg, args, is_construct)
        }
        NativeFn::Wasm(f) => crate::wasm_api::call_wasm_native(rt, f, this_arg, args, is_construct),
        NativeFn::TypedArray(f) => {
            crate::typed_array::call_typed_array_native(rt, f, this_arg, args, is_construct)
        }
        NativeFn::TypedArrayCtor(kind) => {
            crate::typed_array::call_typed_array_ctor(rt, kind, args, is_construct)
        }
        NativeFn::Date(f) => crate::date::call_date_native(rt, f, this_arg, args, is_construct),
        NativeFn::ProxyReflect(f) => crate::proxy::call_proxy_or_reflect(rt, f, args, is_construct),
        NativeFn::RegExp(f) => {
            crate::regexp_builtins::call_regexp_native(rt, f, this_arg, args, is_construct)
        }
        NativeFn::Intl(f) => crate::intl::call_intl_native(rt, f, this_arg, args, is_construct),
        NativeFn::Temporal(f) => {
            crate::temporal::call_temporal_native(rt, f, this_arg, args, is_construct)
        }
    }
}

/// ECMA-262 `ToObject(argument)` for generic `Array.prototype` methods.
pub(super) fn to_object_for_array_method(rt: &mut Runtime, val: JsValue) -> JsResult<JsValue> {
    if val.is_nullish() {
        rt.throw_type_error("Cannot convert undefined or null to object");
        return Err(JsThrow);
    }
    Ok(rt.box_primitive_object(val))
}

pub(super) fn extract_array_elems(rt: &Runtime, val: JsValue) -> Vec<JsValue> {
    if let Some(r) = val.as_object_ref()
        && let ObjectKind::Array(elems) = &rt.heap.get_object(r).kind
    {
        return elems.to_vec();
    }
    Vec::new()
}

/// Installs the opt-in Test262 `$262` host object on `globalThis` when
/// requested by the Test262 harness (`\0TEST262_HOST\n` / `\0RESET_TEST262\n`).
pub fn install_test262_host(rt: &mut Runtime) {
    let host_obj = rt.alloc_object_with_proto(Some(rt.intrinsics.object_proto));
    let saved = rt.shadow.sp();
    if rt.try_root_push(JsValue::from_object(host_obj)).is_none() {
        return;
    }

    let sym_global = rt.interner.intern("global");
    let global_val = JsValue::from_object(rt.global_obj);
    rt.define_own_data_property(
        host_obj,
        sym_global,
        global_val,
        PropertyAttrs::DATA_DEFAULT,
    );

    install_methods(
        rt,
        host_obj,
        &[
            FunctionSymbolFn::Test262EvalScript,
            FunctionSymbolFn::Test262DetachArrayBuffer,
            FunctionSymbolFn::Test262Gc,
        ],
    );

    let sym_262 = rt.interner.intern("$262");
    rt.define_own_data_property(
        rt.global_obj,
        sym_262,
        JsValue::from_object(host_obj),
        PropertyAttrs::DATA_DEFAULT,
    );
    rt.shadow.pop_to(saved);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fxhash::FxHashSet;
    use crate::gc::{
        ArrayFn, CollectionFn, DateFn, IteratorFn, JsFunction, NumberMathFn, ObjectFn, PromiseFn,
        ProxyReflectFn, RegExpFn, ShadowRealmFn, StringFn, TypedArrayFn, WasmFn, WeakRefFn,
    };

    #[test]
    fn realm_installation_covers_every_declarative_builtin_variant() {
        let mut rt = Runtime::new();
        install_test262_host(&mut rt);

        // Collect every `NativeFn` reachable on any live function object in the heap.
        let mut installed: FxHashSet<NativeFn> = FxHashSet::default();
        for obj in rt.heap.iter_live_objects() {
            if let ObjectKind::Function(JsFunction::Native { func, .. }) = obj.kind {
                installed.insert(func);
            }
        }

        // Verify every domain enum's `ALL` slice is non-empty, has sane metadata,
        // and is installed on the realm (plus all 12 concrete TypedArray ctors).
        macro_rules! check_domain {
            ($ty:ty) => {
                assert!(!<$ty>::ALL.is_empty());
                for &v in <$ty>::ALL {
                    let meta = v.meta();
                    assert!(
                        meta.arity <= 7,
                        "unexpected arity {} for {:?}",
                        meta.arity,
                        v
                    );
                    assert!(
                        installed.contains(&NativeFn::from(v)),
                        "builtin {:?} ({:?}) was never installed in Runtime::new()",
                        v,
                        meta.name,
                    );
                }
            };
        }

        check_domain!(ObjectFn);
        check_domain!(ArrayFn);
        check_domain!(StringFn);
        check_domain!(NumberMathFn);
        check_domain!(CollectionFn);
        check_domain!(WeakRefFn);
        check_domain!(IteratorFn);
        check_domain!(FunctionSymbolFn);
        check_domain!(PromiseFn);
        check_domain!(ShadowRealmFn);
        check_domain!(WasmFn);
        check_domain!(TypedArrayFn);
        check_domain!(DateFn);
        check_domain!(ProxyReflectFn);
        check_domain!(RegExpFn);

        for &kind in &crate::typed_array::ALL_TYPED_ARRAY_KINDS {
            assert!(
                installed.contains(&NativeFn::TypedArrayCtor(kind)),
                "TypedArray constructor {:?} missing from realm",
                kind
            );
        }
    }
}
