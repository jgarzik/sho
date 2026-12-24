use super::*;
use crate::gc::DICT_MODE_THRESHOLD;
use crate::json;

#[test]
fn js_value_64bit_nan_boxing_and_ieee754_semantics() {
    assert_eq!(std::mem::size_of::<JsValue>(), 8);
    assert_eq!(std::mem::align_of::<JsValue>(), 8);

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
    // Inhibit automatic GC during dead-cycle assembly so the explicit `gc_collect()`
    // below observes and reclaims the full unreachable graph.
    let sym_next = rt.interner.intern("next");
    let (a, b, env_ref, fn_ref) = {
        let mut rt = rt.inhibit_gc();
        let a = rt.alloc_ordinary_object();
        let b = rt.alloc_ordinary_object();
        rt.set_property_sym(a, sym_next, b, true).unwrap();
        rt.set_property_sym(b, sym_next, a, true).unwrap();

        let env_ref = rt.alloc_env(None, 2);
        let fn_ref = rt.alloc_compiled_fn(
            0,
            99,
            1,
            Some(env_ref),
            false,
            true,
            true,
            false,
            false,
            "cyclic",
        );
        rt.heap.get_env_mut(env_ref).slots[0] = JsValue::from_object(fn_ref);
        (a, b, env_ref, fn_ref)
    };

    // Build a rooted object chain on the shadow stack that MUST survive GC.
    let saved_sp = rt.shadow.sp();
    let rooted = rt.alloc_ordinary_object();
    rt.try_root_push(rooted).unwrap();
    let payload = rt.alloc_string("alive".to_owned());
    rt.set_property_sym(rooted, sym_next, payload, true)
        .unwrap();

    // Ensure dead cycle remained uncollected until explicit gc_collect below.
    let _ = rt.heap.live_count();
    let freed = rt.gc_collect();
    if !rt.heap.gc_stress {
        assert!(
            freed >= 4,
            "unreachable cycle must be reclaimed, freed={freed}"
        );
    }
    assert!(!rt.heap.is_object_live(a.as_object_ref().unwrap()));
    assert!(!rt.heap.is_object_live(b.as_object_ref().unwrap()));
    assert!(!rt.heap.is_env_live(env_ref));
    assert!(!rt.heap.is_object_live(fn_ref));

    // Rooted object and its string property survived intact.
    assert!(rt.heap.is_object_live(rooted.as_object_ref().unwrap()));
    let got = rt.get_property_sym(rooted, sym_next).unwrap();
    assert_eq!(rt.to_string_rust(got).unwrap(), "alive");

    // Pop root -> next GC reclaims `rooted` + `"alive"` back to baseline!
    rt.shadow.pop_to(saved_sp);
    let freed2 = rt.gc_collect();
    assert_eq!(freed2, 2);
    assert_eq!(rt.heap.live_count(), baseline);
}

#[test]
fn boxed_accessor_slots_trace_and_collect_cycles() {
    let mut rt = Runtime::new();
    rt.gc_collect();
    let baseline = rt.heap.live_count();

    let sym_prop = rt.interner.intern("prop");
    let saved_sp = rt.shadow.sp();

    // Rooted object with a boxed accessor whose getter/setter closures close over a string.
    let host = rt.alloc_ordinary_object();
    let host_ref = host.as_object_ref().unwrap();
    rt.try_root_push(host).unwrap();
    let (env_ref, secret, getter_ref, setter_ref, dead_ref, dead_env, dead_get) = {
        let mut rt = rt.inhibit_gc();
        let env_ref = rt.alloc_env(None, 1);
        let secret = rt.alloc_string("kept-via-accessor".to_owned());
        rt.heap.get_env_mut(env_ref).slots[0] = secret;
        let getter_ref = rt.alloc_compiled_fn(
            0,
            10,
            0,
            Some(env_ref),
            false,
            false,
            true,
            false,
            false,
            "get",
        );
        let setter_ref = rt.alloc_compiled_fn(
            0,
            11,
            1,
            Some(env_ref),
            false,
            false,
            true,
            false,
            false,
            "set",
        );
        rt.define_own_accessor_property(
            host_ref,
            sym_prop,
            JsValue::from_object(getter_ref),
            JsValue::from_object(setter_ref),
            PropertyAttrs::new(false, true, true),
        );

        // Unreachable object with an accessor whose getter closes back over the object (cycle).
        let dead = rt.alloc_ordinary_object();
        let dead_ref = dead.as_object_ref().unwrap();
        let dead_env = rt.alloc_env(None, 1);
        rt.heap.get_env_mut(dead_env).slots[0] = dead;
        let dead_get = rt.alloc_compiled_fn(
            0,
            12,
            0,
            Some(dead_env),
            false,
            false,
            true,
            false,
            false,
            "dead",
        );
        rt.define_own_accessor_property(
            dead_ref,
            sym_prop,
            JsValue::from_object(dead_get),
            JsValue::UNDEFINED,
            PropertyAttrs::new(false, true, true),
        );
        (
            env_ref, secret, getter_ref, setter_ref, dead_ref, dead_env, dead_get,
        )
    };

    let acc_ref = rt.heap.get_object(host_ref).slots[0]
        .as_accessor_ref()
        .expect("accessor slot holds HeapObj::Accessor ref");
    let dead_acc_ref = rt.heap.get_object(dead_ref).slots[0]
        .as_accessor_ref()
        .expect("dead accessor slot holds HeapObj::Accessor ref");

    // GC must keep host, its accessor, getter, setter, env, and captured string alive,
    // while reclaiming the dead accessor cycle (object + accessor + getter + name + env).
    let freed = rt.gc_collect();
    assert_eq!(freed, 5);
    assert!(rt.heap.is_object_live(host_ref));
    assert!(rt.heap.is_accessor_live(acc_ref));
    assert!(rt.heap.is_object_live(getter_ref));
    assert!(rt.heap.is_object_live(setter_ref));
    assert!(rt.heap.is_env_live(env_ref));
    assert!(rt.heap.is_string_live(secret.as_string_ref().unwrap()));
    assert!(!rt.heap.is_object_live(dead_ref));
    assert!(!rt.heap.is_accessor_live(dead_acc_ref));
    assert!(!rt.heap.is_object_live(dead_get));
    assert!(!rt.heap.is_env_live(dead_env));

    // Redefining an existing accessor with matching attributes must update in place
    // without leaking new accessor arena entries or shapes.
    let live_before = rt.heap.live_count();
    let shape_before = rt.heap.get_object(host_ref).shape;
    for _ in 0..16 {
        rt.define_own_accessor_property(
            host_ref,
            sym_prop,
            JsValue::from_object(getter_ref),
            JsValue::from_object(setter_ref),
            PropertyAttrs::new(false, true, true),
        );
    }
    assert_eq!(rt.heap.live_count(), live_before);
    assert_eq!(rt.heap.get_object(host_ref).shape, shape_before);
    assert_eq!(
        rt.heap.get_object(host_ref).slots[0].as_accessor_ref(),
        Some(acc_ref)
    );

    // Unroot host -> all live objects (host + accessor + getter + setter + 2 names + env + secret) collected.
    rt.shadow.pop_to(saved_sp);
    let freed2 = rt.gc_collect();
    assert_eq!(freed2, 8);
    assert_eq!(rt.heap.live_count(), baseline);
}

#[test]
fn shapes_prototypes_descriptors_accessors_and_freeze() {
    let mut rt = Runtime::new();
    let sym_x = rt.interner.intern("x");
    let sym_y = rt.interner.intern("y");

    // Two objects constructed with the same property sequence share the exact same ShapeId.
    let mut rt = rt.shadow_scope();
    let o1 = rt.alloc_ordinary_object();
    rt.root(o1).unwrap();
    let o2 = rt.alloc_ordinary_object();
    rt.root(o2).unwrap();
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

    // Negative zero, >15-digit integer precision, escapes, omitted undefineds,
    // and canonical array-index key ordering on ordinary objects.
    let neg_zero = json::parse(&mut rt, "-0").unwrap();
    let nz = neg_zero.as_number().unwrap();
    assert!(nz == 0.0 && nz.is_sign_negative());
    assert_eq!(json::stringify(&mut rt, neg_zero).unwrap().unwrap(), "0");

    let big_int = json::parse(&mut rt, "9007199254740991").unwrap();
    assert_eq!(big_int.as_number(), Some(9_007_199_254_740_991.0));

    let ordered = json::parse(&mut rt, r#"{"b":"x\"y\\z","10":10,"2":2,"0":0}"#).unwrap();
    let sym_skip1 = rt.interner.intern("skip1");
    let sym_skip2 = rt.interner.intern("skip2");
    rt.set_property_sym(ordered, sym_skip1, JsValue::UNDEFINED, true)
        .unwrap();
    rt.set_property_sym(ordered, sym_skip2, JsValue::UNDEFINED, true)
        .unwrap();
    assert_eq!(
        json::stringify(&mut rt, ordered).unwrap().unwrap(),
        r#"{"0":0,"2":2,"10":10,"b":"x\"y\\z"}"#
    );

    // Cycle throws TypeError.
    let cyc = rt.alloc_ordinary_object();
    let sym_self = rt.interner.intern("self");
    rt.set_property_sym(cyc, sym_self, cyc, true).unwrap();
    assert!(json::stringify(&mut rt, cyc).is_err());
    let exc = rt.take_exception();
    assert!(rt.format_display(exc).contains("TypeError"));
}

#[test]
fn json_parse_deep_malformed_shadow_stack_invariance_and_proto() {
    let mut rt = Runtime::new();
    let malformed_cases = [
        format!("{}{{", "[".repeat(120)),
        format!("{}x", "{\"a\":".repeat(127)),
        format!("{}1", "[".repeat(128)),
        format!("{}{}", "[".repeat(256), "]".repeat(256)),
        format!("{}[1,2,3,\"hello\",", "{\"k\":".repeat(64)),
    ];
    let base_sp = rt.shadow.sp();
    for case in &malformed_cases {
        assert!(json::parse(&mut rt, case).is_err());
        let exc = rt.take_exception();
        assert!(
            rt.format_display(exc).contains("SyntaxError"),
            "expected SyntaxError for malformed JSON"
        );
        assert_eq!(
            rt.shadow.sp(),
            base_sp,
            "shadow stack must unwind completely on JSON.parse error"
        );
        rt.gc_collect();
    }

    // Subsequent valid parse + __proto__ own-data-property safety.
    let parsed = json::parse(&mut rt, r#"{"__proto__":{"polluted":true},"ok":[1,2]}"#).unwrap();
    let obj_ref = parsed.as_object_ref().unwrap();
    let sym_proto = rt.interner.intern("__proto__");
    assert!(
        rt.heap
            .get_object(obj_ref)
            .lookup_prop(&rt.shapes, sym_proto)
            .is_some(),
        "__proto__ must be defined as an own data property"
    );
    let sym_polluted = rt.interner.intern("polluted");
    let obj_proto_val = JsValue::from_object(rt.intrinsics.object_proto);
    assert!(
        rt.get_property_sym(obj_proto_val, sym_polluted)
            .unwrap()
            .is_undefined(),
        "Object.prototype must not be polluted"
    );
    assert_eq!(rt.shadow.sp(), base_sp);
}

#[test]
fn ephemeron_weakmap_collects_key_value_cycles_and_preserves_chains() {
    let mut rt = Runtime::new();
    // Root `wm` and `ws` on shadow stack immediately as each is constructed.
    let saved = rt.shadow.sp();
    let wm_sym = rt.interner.intern("WeakMap");
    let wm_ctor = rt.get_global_binding(wm_sym).unwrap();
    let wm = rt.construct_value(wm_ctor, &[]).unwrap();
    let wm_ref = wm.as_object_ref().unwrap();
    rt.try_root_push(wm).unwrap();
    let ws_sym = rt.interner.intern("WeakSet");
    let ws_ctor = rt.get_global_binding(ws_sym).unwrap();
    let ws = rt.construct_value(ws_ctor, &[]).unwrap();
    let ws_ref = ws.as_object_ref().unwrap();
    rt.try_root_push(ws).unwrap();

    // 1. Ephemeron cycle: unreachable key `k` whose value points back to `k`!
    let set_sym = rt.interner.intern("set");
    let add_sym = rt.interner.intern("add");
    let back_sym = rt.interner.intern("back");
    let wm_set = rt.get_property_sym(wm, set_sym).unwrap();
    let ws_add = rt.get_property_sym(ws, add_sym).unwrap();
    // Stabilize GC threshold after intrinsic initialization so all 64
    // ephemeron cycles are collected in the explicit `gc_collect()` below.
    rt.gc_collect();
    let k1 = {
        let mut rt = rt.inhibit_gc();
        for _ in 0..64 {
            let k = rt.alloc_ordinary_object();
            let v = rt.alloc_ordinary_object();
            rt.set_property_sym(v, back_sym, k, true).unwrap();
            rt.call_value(wm_set, wm, &[k, v]).unwrap();
            rt.call_value(ws_add, ws, &[k]).unwrap();
        }
        // 2. Chained ephemeron: live `k1` -> `k2` -> `payload` (only reachable via chain!).
        let k1 = rt.alloc_ordinary_object();
        rt.try_root_push(k1).unwrap();
        let k2 = rt.alloc_ordinary_object();
        let payload = rt.alloc_string("chained-alive".to_owned());
        rt.call_value(wm_set, wm, &[k1, k2]).unwrap();
        rt.call_value(wm_set, wm, &[k2, payload]).unwrap();
        k1
    };

    let freed = rt.gc_collect();
    assert!(
        freed >= 128,
        "ephemeron GC must collect all 64 unreachable key<->value cycles, freed={freed}"
    );
    // Live WeakMap should now contain ONLY k1 and k2 (2 entries); WeakSet should be empty (0)!
    if let ObjectKind::WeakMap(m) = &rt.heap.get_object(wm_ref).kind {
        assert_eq!(m.len(), 2, "only chained live entries remain");
    } else {
        panic!("expected WeakMap");
    }
    if let ObjectKind::WeakSet(s) = &rt.heap.get_object(ws_ref).kind {
        assert_eq!(s.len(), 0, "all unreachable WeakSet keys pruned");
    } else {
        panic!("expected WeakSet");
    }
    // Verify chained payload survived intact!
    let get_sym = rt.interner.intern("get");
    let wm_get = rt.get_property_sym(wm, get_sym).unwrap();
    let got_k2 = rt.call_value(wm_get, wm, &[k1]).unwrap();
    let got_payload = rt.call_value(wm_get, wm, &[got_k2]).unwrap();
    assert_eq!(rt.to_string_rust(got_payload).unwrap(), "chained-alive");

    // Drop `k1` from roots -> entire chain (`k1`, `k2`, `payload`) must now be collected!
    rt.shadow.pop_to(saved + 2);
    let freed2 = rt.gc_collect();
    assert!(freed2 >= 3, "dropping k1 must collect k1, k2, and payload");
    if let ObjectKind::WeakMap(m) = &rt.heap.get_object(wm_ref).kind {
        assert_eq!(m.len(), 0);
    }
    rt.shadow.pop_to(saved);
}

#[test]
fn shadow_scope_and_gc_inhibit_raii_invariants() {
    let mut rt = Runtime::new();
    let base_sp = rt.shadow.sp();

    // ShadowScope automatically restores shadow SP even on `?` early return.
    fn failing_op(rt: &mut Runtime) -> JsResult<()> {
        let mut scope = rt.shadow_scope();
        let obj = scope.alloc_ordinary_object();
        scope.root(obj)?;
        let s = scope.alloc_string("temp");
        scope.root(s)?;
        assert_eq!(scope.shadow.sp(), 2);
        scope.throw_type_error("boom");
        Err(JsThrow)
    }
    assert!(failing_op(&mut rt).is_err());
    assert_eq!(rt.shadow.sp(), base_sp);
    rt.pending_exception = JsValue::UNDEFINED;

    // Nested GcInhibitGuard suppresses automatic `maybe_gc` until outermost drops.
    let collections_before = rt.heap.collections;
    {
        let mut g1 = rt.inhibit_gc();
        g1.heap.charge_bytes(16 * 1024 * 1024);
        g1.maybe_gc();
        assert_eq!(g1.heap.collections, collections_before);
        {
            let mut g2 = g1.inhibit_gc();
            g2.maybe_gc();
            assert_eq!(g2.heap.collections, collections_before);
        }
        // Still inhibited by g1.
        g1.maybe_gc();
        assert_eq!(g1.heap.collections, collections_before);
    }
    // Now uninhibited: `maybe_gc` runs normally.
    rt.maybe_gc();
    assert!(rt.heap.collections > collections_before);
}

#[test]
fn shadow_realm_evaluate_roots_return_value_across_microtask_gc() {
    let mut rt = Runtime::new();
    fn mock_eval(child: &mut Runtime, _src: &str, _strict: bool) -> JsResult<JsValue> {
        // Allocate a fresh unattached string return value and enqueue a microtask
        // that forces a full GC cycle during `child.drain_microtasks()`.
        // Root `ret` and `prom` only while constructing the microtask; once
        // `mock_eval` returns, `shadow_realm_evaluate` must root `ret` itself
        // across `child.drain_microtasks()`.
        child.with_shadow_scope(|child| -> JsResult<JsValue> {
            let ret = child.alloc_string("survived-microtask-gc");
            child.root_push(ret)?;
            let prom = child.alloc_promise(child.intrinsics.promise_proto);
            child.root_push(JsValue::from_object(prom))?;
            child.fulfill_promise(prom, JsValue::UNDEFINED);
            let cb_id = child.register_host_fn(|rt, _, _, _| {
                rt.gc_collect();
                Ok(JsValue::UNDEFINED)
            });
            let cb = JsValue::from_object(child.alloc_host_fn("forceGc", cb_id, 0, false));
            child.perform_promise_then(
                prom,
                cb,
                JsValue::UNDEFINED,
                JsValue::UNDEFINED,
                JsValue::UNDEFINED,
            );
            Ok(ret)
        })
    }
    rt.eval_compiler = Some(mock_eval);
    let mut rt = rt.shadow_scope();
    let sr_val = crate::shadow_realm::shadow_realm_ctor(&mut rt, true).unwrap();
    rt.root(sr_val).unwrap();
    let src_val = rt.alloc_string("ignored");
    rt.root(src_val).unwrap();
    let out = crate::shadow_realm::shadow_realm_evaluate(&mut rt, sr_val, src_val).unwrap();
    assert_eq!(rt.to_string_rust(out).unwrap(), "survived-microtask-gc");
}

#[test]
fn dict_mode_threshold_delete_order_and_single_pass_freeze_seal() {
    let mut rt = Runtime::new();
    let saved = rt.shadow.sp();

    // 1. Adding > DICT_MODE_THRESHOLD keys migrates to dictionary mode in O(1) per key
    //    and preserves exact ES2015 insertion order.
    let big = rt.alloc_ordinary_object();
    let big_ref = big.as_object_ref().unwrap();
    rt.try_root_push(big).unwrap();
    let total = DICT_MODE_THRESHOLD + 40;
    for i in 0..total {
        let sym = rt.interner.intern(&format!("k{i}"));
        rt.set_property_sym(big, sym, JsValue::from_i32(i as i32), true)
            .unwrap();
    }
    assert!(rt.heap.get_object(big_ref).is_dict());
    assert_eq!(rt.heap.get_object(big_ref).shape, ShapeTable::DICT);
    let keys = rt.own_enumerable_keys(big_ref).unwrap();
    assert_eq!(keys.len(), total);
    for (i, k) in keys.iter().enumerate() {
        assert_eq!(k.to_rust_string_lossy(), format!("k{i}"));
    }

    // 2. Deleting a property on a shape-mode object transitions it to dictionary mode;
    //    re-adding the deleted key appends it at the end and reuses the freed slot.
    let small = rt.alloc_ordinary_object();
    let small_ref = small.as_object_ref().unwrap();
    rt.try_root_push(small).unwrap();
    let ka = rt.interner.intern("a");
    let kb = rt.interner.intern("b");
    let kc = rt.interner.intern("c");
    rt.set_property_sym(small, ka, JsValue::from_i32(1), true)
        .unwrap();
    rt.set_property_sym(small, kb, JsValue::from_i32(2), true)
        .unwrap();
    rt.set_property_sym(small, kc, JsValue::from_i32(3), true)
        .unwrap();
    assert!(!rt.heap.get_object(small_ref).is_dict());
    assert!(rt.delete_property_sym(small, kb, true).unwrap());
    assert!(rt.heap.get_object(small_ref).is_dict());
    let slots_len_before = rt.heap.get_object(small_ref).slots.len();
    rt.set_property_sym(small, kb, JsValue::from_i32(22), true)
        .unwrap();
    assert_eq!(
        rt.heap.get_object(small_ref).slots.len(),
        slots_len_before,
        "dict mode must reuse freed property slots"
    );
    let small_keys: Vec<String> = rt
        .own_enumerable_keys(small_ref)
        .unwrap()
        .into_iter()
        .map(|s| s.to_rust_string_lossy())
        .collect();
    assert_eq!(small_keys, vec!["a", "c", "b"]);
    assert_eq!(
        rt.get_property_sym(small, kb).unwrap().as_number(),
        Some(22.0)
    );

    // 3. Single-pass Object.freeze / Object.seal work on both shape-mode and dict-mode objects.
    let sym_object = rt.interner.intern("Object");
    let sym_freeze = rt.interner.intern("freeze");
    let sym_is_frozen = rt.interner.intern("isFrozen");
    let sym_seal = rt.interner.intern("seal");
    let sym_is_sealed = rt.interner.intern("isSealed");
    let sym_p0 = rt.interner.intern("p0");
    let sym_k0 = rt.interner.intern("k0");
    let obj_ctor = rt.get_global_binding(sym_object).unwrap();
    let freeze_fn = rt.get_property_sym(obj_ctor, sym_freeze).unwrap();
    let is_frozen_fn = rt.get_property_sym(obj_ctor, sym_is_frozen).unwrap();
    let seal_fn = rt.get_property_sym(obj_ctor, sym_seal).unwrap();
    let is_sealed_fn = rt.get_property_sym(obj_ctor, sym_is_sealed).unwrap();

    let shaped = rt.alloc_ordinary_object();
    let shaped_ref = shaped.as_object_ref().unwrap();
    rt.try_root_push(shaped).unwrap();
    for i in 0..16 {
        let sym = rt.interner.intern(&format!("p{i}"));
        rt.set_property_sym(shaped, sym, JsValue::from_i32(i), true)
            .unwrap();
    }
    assert!(!rt.heap.get_object(shaped_ref).is_dict());
    rt.call_value(freeze_fn, obj_ctor, &[shaped]).unwrap();
    assert_eq!(
        rt.call_value(is_frozen_fn, obj_ctor, &[shaped])
            .unwrap()
            .as_bool(),
        Some(true)
    );
    assert!(
        rt.set_property_sym(shaped, sym_p0, JsValue::from_i32(99), true)
            .is_err()
    );

    rt.call_value(seal_fn, obj_ctor, &[big]).unwrap();
    assert_eq!(
        rt.call_value(is_sealed_fn, obj_ctor, &[big])
            .unwrap()
            .as_bool(),
        Some(true)
    );
    assert!(rt.delete_property_sym(big, sym_k0, true).is_err());
    rt.call_value(freeze_fn, obj_ctor, &[big]).unwrap();
    assert_eq!(
        rt.call_value(is_frozen_fn, obj_ctor, &[big])
            .unwrap()
            .as_bool(),
        Some(true)
    );

    // 4. All 5 typed GC arenas reclaim unreachable allocations cleanly.
    rt.gc_collect();
    let base_live = rt.heap.live_count();
    {
        let mut rt = rt.inhibit_gc();
        let tmp_obj = rt.alloc_ordinary_object();
        let tmp_str = rt.alloc_string("ephemeral-str");
        let tmp_env = rt.alloc_env(None, 1);
        let tmp_bi = rt.alloc_bigint(crate::bigint::JsBigInt::from_i64(42));
        let tmp_acc = rt
            .heap
            .alloc_accessor(JsValue::UNDEFINED, JsValue::UNDEFINED);
        let _ = (tmp_obj, tmp_str, tmp_env, tmp_bi, tmp_acc);
        assert_eq!(rt.heap.live_count(), base_live + 5);
    }
    assert_eq!(rt.gc_collect(), 5);
    assert_eq!(rt.heap.live_count(), base_live);

    rt.shadow.pop_to(saved);
}

#[test]
fn delazified_script_uses_library_tier_up_weight() {
    let mut rt = Runtime::new();
    let make_script = |is_delazified: bool| CompiledScript {
        mod_id: 1,
        funcs: Vec::new(),
        const_strings: Vec::new(),
        const_syms: Vec::new(),
        const_shapes: Vec::new(),
        prop_ics: Vec::new(),
        fast_ics: Vec::new(),
        const_bigints: Vec::new(),
        template_sites: Vec::new(),
        env_metas: Vec::new(),
        import_cells: Vec::new(),
        import_names: Vec::new(),
        import_namespaces: Vec::new(),
        import_ns_names: Vec::new(),
        module_meta: None,
        module_specifier: None,
        hotness: 0,
        tier_up_threshold: 262_144,
        wasm_bytes: 2048,
        lazy_source: None,
        lazy_funcs: Vec::new(),
        is_delazified,
        #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
        native_code: None,
        #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
        retired_arenas: Vec::new(),
        #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
        clif_module: None,
        #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
        export_slots: Vec::new(),
        #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
        tier2_pending: None,
    };
    rt.register_script(10, make_script(false));
    rt.register_script(11, make_script(true));
    rt.inc_unoptimized_scripts();
    rt.inc_unoptimized_scripts();

    // Small standalone script fast-promotes on 4 cross-entries (4 * 65_536).
    for _ in 0..4 {
        rt.maybe_tier_up_script(10, true, 1);
    }
    assert_eq!(rt.scripts[10].as_ref().unwrap().hotness, u32::MAX);

    // Delazified child script from a larger parent uses library weight (256),
    // avoiding spurious Cranelift compiles on cold harness calls while still
    // promoting once genuinely hot.
    for _ in 0..100 {
        rt.maybe_tier_up_script(11, true, 1);
    }
    assert_eq!(rt.scripts[11].as_ref().unwrap().hotness, 100 * 256);
    assert!(rt.scripts[11].as_ref().unwrap().hotness < 262_144);
}

#[test]
fn gc_stress_exercises_core_builtins_and_collections() {
    let mut rt = Runtime::new();
    rt.heap.gc_stress = true;
    let collections_before = rt.heap.collections;

    rt.with_shadow_scope(|rt| -> JsResult<()> {
        let sym_obj = rt.interner.intern("Object");
        let sym_assign = rt.interner.intern("assign");
        let sym_entries = rt.interner.intern("entries");
        let sym_keys = rt.interner.intern("keys");
        let sym_values = rt.interner.intern("values");
        let sym_push = rt.interner.intern("push");
        let sym_sort = rt.interner.intern("sort");
        let sym_slice = rt.interner.intern("slice");
        let sym_join = rt.interner.intern("join");
        let sym_map = rt.interner.intern("Map");
        let sym_set = rt.interner.intern("Set");
        let sym_get = rt.interner.intern("get");
        let sym_has = rt.interner.intern("has");
        let sym_promise = rt.interner.intern("Promise");
        let sym_resolve = rt.interner.intern("resolve");
        let sym_split = rt.interner.intern("split");
        let sym_replace = rt.interner.intern("replace");

        // Object.assign / Object.keys / Object.values / Object.entries
        let obj_ctor = rt.get_global_binding(sym_obj)?;
        let assign_fn = rt.get_property_sym(obj_ctor, sym_assign)?;
        let entries_fn = rt.get_property_sym(obj_ctor, sym_entries)?;
        let keys_fn = rt.get_property_sym(obj_ctor, sym_keys)?;
        let values_fn = rt.get_property_sym(obj_ctor, sym_values)?;

        let dst = rt.alloc_ordinary_object();
        rt.root_push(dst)?;
        let src = rt.alloc_ordinary_object();
        rt.root_push(src)?;
        for i in 0..12 {
            let k = rt.interner.intern(&format!("k{i}"));
            let v = rt.alloc_string(format!("val-{i}"));
            rt.set_property_sym(src, k, v, true)?;
        }
        rt.call_value(assign_fn, obj_ctor, &[dst, src])?;
        let keys = rt.call_value(keys_fn, obj_ctor, &[dst])?;
        rt.root_push(keys)?;
        let vals = rt.call_value(values_fn, obj_ctor, &[dst])?;
        rt.root_push(vals)?;
        let ents = rt.call_value(entries_fn, obj_ctor, &[dst])?;
        rt.root_push(ents)?;
        let k5 = rt.interner.intern("k5");
        let v5 = rt.get_property_sym(dst, k5)?;
        assert_eq!(rt.to_string_rust(v5)?, "val-5");

        // Array.prototype.push / sort / slice / join
        let arr = rt.alloc_array(Vec::new());
        rt.root_push(arr)?;
        let push_fn = rt.get_property_sym(arr, sym_push)?;
        for s in ["delta", "alpha", "charlie", "bravo", "echo"] {
            let sv = rt.alloc_string(s);
            rt.call_value(push_fn, arr, &[sv])?;
        }
        let sort_fn = rt.get_property_sym(arr, sym_sort)?;
        rt.call_value(sort_fn, arr, &[])?;
        let slice_fn = rt.get_property_sym(arr, sym_slice)?;
        let sliced = rt.call_value(slice_fn, arr, &[JsValue::from_i32(1), JsValue::from_i32(4)])?;
        rt.root_push(sliced)?;
        let join_fn = rt.get_property_sym(sliced, sym_join)?;
        let sep = rt.alloc_string(",");
        let joined = rt.call_value(join_fn, sliced, &[sep])?;
        assert_eq!(rt.to_string_rust(joined)?, "bravo,charlie,delta");

        // String.prototype.split / replace
        rt.root_push(joined)?;
        let split_fn = rt.get_property_sym(joined, sym_split)?;
        let comma = rt.alloc_string(",");
        let parts = rt.call_value(split_fn, joined, &[comma])?;
        rt.root_push(parts)?;
        let replace_fn = rt.get_property_sym(joined, sym_replace)?;
        let needle = rt.alloc_string("charlie");
        rt.root_push(needle)?;
        let repl = rt.alloc_string("CHARLIE");
        let replaced = rt.call_value(replace_fn, joined, &[needle, repl])?;
        assert_eq!(rt.to_string_rust(replaced)?, "bravo,CHARLIE,delta");

        // Map & Set construction + lookup
        let map_ctor = rt.get_global_binding(sym_map)?;
        let map = rt.construct_value(map_ctor, &[ents])?;
        rt.root_push(map)?;
        let map_get = rt.get_property_sym(map, sym_get)?;
        let k7 = rt.alloc_string("k7");
        let v7 = rt.call_value(map_get, map, &[k7])?;
        assert_eq!(rt.to_string_rust(v7)?, "val-7");

        let set_ctor = rt.get_global_binding(sym_set)?;
        let set = rt.construct_value(set_ctor, &[vals])?;
        rt.root_push(set)?;
        let set_has = rt.get_property_sym(set, sym_has)?;
        let needle_v = rt.alloc_string("val-3");
        let has_v = rt.call_value(set_has, set, &[needle_v])?;
        assert_eq!(has_v.as_bool(), Some(true));

        // JSON.stringify + JSON.parse roundtrip
        let json_str = json::stringify(rt, dst)?.expect("json string");
        let parsed = json::parse(rt, &json_str)?;
        rt.root_push(parsed)?;
        let pv = rt.get_property_sym(parsed, k5)?;
        assert_eq!(rt.to_string_rust(pv)?, "val-5");

        // RegExp allocation + exec
        let re = JsValue::from_object(rt.alloc_regexp("([a-z]+)-([0-9]+)", "g", None)?);
        rt.root_push(re)?;
        let exec_sym = rt.interner.intern("exec");
        let exec_fn = rt.get_property_sym(re, exec_sym)?;
        let hay = rt.alloc_string("val-5");
        let m = rt.call_value(exec_fn, re, &[hay])?;
        rt.root_push(m)?;
        let m0 = rt.get_property_val(m, JsValue::from_i32(0))?;
        assert_eq!(rt.to_string_rust(m0)?, "val-5");

        // Promise resolution + microtask drain
        let prom_ctor = rt.get_global_binding(sym_promise)?;
        let resolve_fn = rt.get_property_sym(prom_ctor, sym_resolve)?;
        let msg = rt.alloc_string("resolved-under-stress");
        let p = rt.call_value(resolve_fn, prom_ctor, &[msg])?;
        rt.root_push(p)?;
        rt.drain_microtasks();

        Ok(())
    })
    .unwrap_or_else(|_| {
        let exc = rt.pending_exception;
        let msg = rt
            .to_string_rust(exc)
            .unwrap_or_else(|_| format!("{exc:?}"));
        panic!("gc stress builtins threw: {msg}");
    });

    assert!(
        rt.heap.collections > collections_before + 20,
        "gc_stress must trigger frequent collections (got {})",
        rt.heap.collections - collections_before
    );
}

#[test]
fn native_and_host_ext_calls_unwind_shadow_stack_on_ok_and_throw() {
    let mut rt = Runtime::new();
    let base_sp = rt.shadow.sp();

    // 1. Built-in native calls that push roots without local `pop_to` restore `shadow.sp()` on Ok.
    let sym_obj = rt.interner.intern("Object");
    let sym_keys = rt.interner.intern("keys");
    let obj_ctor = rt.get_global_binding(sym_obj).unwrap();
    let keys_fn = rt.get_property_sym(obj_ctor, sym_keys).unwrap();
    let sample = rt.alloc_ordinary_object();
    let _ = rt.call_value(keys_fn, obj_ctor, &[sample]).unwrap();
    assert_eq!(rt.shadow.sp(), base_sp);

    // 2. Built-in native calls that push roots restore `shadow.sp()` on throw.
    let sym_map = rt.interner.intern("Map");
    let map_ctor = rt.get_global_binding(sym_map).unwrap();
    let bad_entries = rt.alloc_array(vec![JsValue::from_i32(42)]);
    assert!(rt.construct_value(map_ctor, &[bad_entries]).is_err());
    rt.pending_exception = JsValue::UNDEFINED;
    assert_eq!(rt.shadow.sp(), base_sp);

    // 3. HostExt callbacks pushing shadow roots restore `shadow.sp()` on Ok and Err
    //    across both `call_value` and `construct_value`.
    let push_ok_id = rt.register_host_fn(|rt, _this, _args, _is_ctor| {
        let s1 = rt.alloc_string("rooted-a");
        rt.root_push(s1)?;
        let s2 = rt.alloc_string("rooted-b");
        rt.root_push(s2)?;
        Ok(rt.alloc_ordinary_object())
    });
    let push_err_id = rt.register_host_fn(|rt, _this, _args, _is_ctor| {
        let s1 = rt.alloc_string("rooted-err");
        rt.root_push(s1)?;
        rt.throw_type_error("boom");
        Err(JsThrow)
    });
    let ok_fn = JsValue::from_object(rt.alloc_host_fn("okHost", push_ok_id, 0, true));
    rt.root_push(ok_fn).unwrap();
    let err_fn = JsValue::from_object(rt.alloc_host_fn("errHost", push_err_id, 0, true));
    rt.root_push(err_fn).unwrap();
    let rooted_sp = rt.shadow.sp();

    assert!(rt.call_value(ok_fn, JsValue::UNDEFINED, &[]).is_ok());
    assert_eq!(rt.shadow.sp(), rooted_sp);
    assert!(rt.construct_value(ok_fn, &[]).is_ok());
    assert_eq!(rt.shadow.sp(), rooted_sp);

    assert!(rt.call_value(err_fn, JsValue::UNDEFINED, &[]).is_err());
    rt.pending_exception = JsValue::UNDEFINED;
    assert_eq!(rt.shadow.sp(), rooted_sp);
    assert!(rt.construct_value(err_fn, &[]).is_err());
    rt.pending_exception = JsValue::UNDEFINED;
    assert_eq!(rt.shadow.sp(), rooted_sp);

    rt.shadow.pop_to(base_sp);
    assert_eq!(rt.shadow.sp(), base_sp);
}

#[test]
fn async_context_survives_gc_across_promise_microtask_and_timer_queues() {
    let mut rt = Runtime::new();
    let base_sp = rt.shadow.sp();
    let ctx_obj = rt.alloc_ordinary_object();
    let ctx_ref = ctx_obj.as_object_ref().unwrap();
    let prev = rt.set_async_context(ctx_obj);
    assert!(prev.is_undefined());
    let tag_sym = rt.interner.intern("reqId");
    let tag_val = rt.alloc_string("req-42");
    rt.define_own_data_property(ctx_ref, tag_sym, tag_val, PropertyAttrs::DATA_DEFAULT);

    let seen_id = rt.register_host_fn(|rt, _this, _args, _is_ctor| {
        let cur = rt.async_context();
        let sym = rt.interner.intern("reqId");
        let v = rt.get_property_sym(cur, sym)?;
        let out_sym = rt.interner.intern("__seen");
        let g = rt.global_obj;
        rt.define_own_data_property(g, out_sym, v, PropertyAttrs::DATA_DEFAULT);
        Ok(JsValue::UNDEFINED)
    });
    let cb = JsValue::from_object(rt.alloc_host_fn("checkCtx", seen_id, 0, false));
    rt.root_push(cb).unwrap();
    rt.queue_microtask_cb(cb);

    let p = rt.alloc_promise(rt.intrinsics.promise_proto);
    rt.root_push(JsValue::from_object(p)).unwrap();
    rt.perform_promise_then(
        p,
        cb,
        JsValue::UNDEFINED,
        JsValue::UNDEFINED,
        JsValue::UNDEFINED,
    );

    // Clear active slot so the ONLY GC roots to `ctx_obj` are the queued microtask & promise reaction.
    rt.set_async_context(JsValue::UNDEFINED);
    rt.gc_collect();
    rt.gc_collect();

    // Drain microtask -> must observe live `ctx_obj.reqId === "req-42"` and restore UNDEFINED after.
    rt.drain_microtasks();
    assert!(rt.async_context().is_undefined());
    let out_sym = rt.interner.intern("__seen");
    let seen = rt.get_global_binding(out_sym).unwrap();
    assert_eq!(rt.to_string_rust(seen).unwrap(), "req-42");

    // Fulfill promise after another GC -> reaction must still see `"req-42"`.
    rt.define_own_data_property(
        rt.global_obj,
        out_sym,
        JsValue::UNDEFINED,
        PropertyAttrs::DATA_DEFAULT,
    );
    rt.gc_collect();
    rt.fulfill_promise(p, JsValue::UNDEFINED);
    rt.drain_microtasks();
    assert!(rt.async_context().is_undefined());
    let seen2 = rt.get_global_binding(out_sym).unwrap();
    assert_eq!(rt.to_string_rust(seen2).unwrap(), "req-42");
    rt.shadow.pop_to(base_sp);
}

#[test]
fn saved_outer_async_context_survives_gc_during_callback_execution() {
    let mut rt = Runtime::new();
    let base_sp = rt.shadow.sp();

    // Schedule a microtask and a timer while the active async context is UNDEFINED.
    let gc_cb_id = rt.register_host_fn(|rt, _this, _args, _is_ctor| {
        rt.gc_collect();
        // Allocate fresh objects so any swept slot from the saved outer context is reused.
        for _ in 0..8 {
            let _ = rt.alloc_ordinary_object();
        }
        Ok(JsValue::UNDEFINED)
    });
    let gc_cb = JsValue::from_object(rt.alloc_host_fn("triggerGc", gc_cb_id, 0, false));
    rt.root_push(gc_cb).unwrap();
    rt.queue_microtask_cb(gc_cb);
    rt.schedule_timer(gc_cb, Vec::new(), 0, None, true);

    // Install an outer async context held ONLY by `rt.async_ctx.current` (simulating `als.enterWith`).
    let outer = rt.alloc_ordinary_object();
    let outer_ref = outer.as_object_ref().unwrap();
    rt.set_async_context(outer);
    let sym = rt.interner.intern("outerId");
    let val = rt.alloc_string("outer-99");
    rt.define_own_data_property(outer_ref, sym, val, PropertyAttrs::DATA_DEFAULT);

    // Run microtask + timer whose callback triggers GC while `outer` is saved on the call stack.
    rt.drain_microtasks();
    let restored1 = rt.async_context();
    assert!(
        restored1.is_object(),
        "outer async context must remain an object after microtask GC"
    );
    let prop1 = rt.get_property_sym(restored1, sym).unwrap();
    assert_eq!(rt.to_string_rust(prop1).unwrap(), "outer-99");

    rt.run_event_loop().unwrap();
    let restored2 = rt.async_context();
    assert!(
        restored2.is_object(),
        "outer async context must remain an object after timer GC"
    );
    let prop2 = rt.get_property_sym(restored2, sym).unwrap();
    assert_eq!(rt.to_string_rust(prop2).unwrap(), "outer-99");
    rt.shadow.pop_to(base_sp);
}

#[test]
fn generational_nursery_collects_young_cycles_and_preserves_old_to_young_barriers() {
    let mut rt = Runtime::new();
    let base_sp = rt.shadow.sp();

    // 1. Allocate a long-lived container and tenure it via a major GC.
    let old_box = rt.alloc_ordinary_object();
    let old_ref = old_box.as_object_ref().unwrap();
    rt.root_push(old_box).unwrap();
    let old_env = rt
        .heap
        .alloc_env(JsEnv::new(None, vec![JsValue::UNDEFINED]));
    rt.root_push(JsValue::from_env(old_env)).unwrap();
    rt.gc_collect();
    assert!(rt.heap.get_object(old_ref).gc_old);
    assert_eq!(rt.heap.get_object(old_ref).gc_barrier, 1);
    assert!(rt.heap.get_env(old_env).gc_old);
    assert_eq!(rt.heap.get_env(old_env).gc_barrier, 1);

    // 2. Store freshly allocated young objects & strings into the tenured object
    //    and tenured env (triggering Rust write barriers), then drop stack roots.
    let key = rt.interner.intern("child");
    let tag_key = rt.interner.intern("tag");
    {
        let mut g = rt.inhibit_gc();
        let young_child = g.alloc_ordinary_object();
        let young_child_ref = young_child.as_object_ref().unwrap();
        let young_str = g.alloc_string("nursery-survivor");
        g.define_own_data_property(
            young_child_ref,
            tag_key,
            young_str,
            PropertyAttrs::DATA_DEFAULT,
        );
        g.define_own_data_property(old_ref, key, young_child, PropertyAttrs::DATA_DEFAULT);

        let young_env_str = g.alloc_string("env-survivor");
        g.heap.get_env_mut(old_env).slots[0] = young_env_str;

        // Also allocate 200 unreachable young cyclic pairs.
        let a_sym = g.interner.intern("a");
        let b_sym = g.interner.intern("b");
        for _ in 0..200 {
            let a = g.alloc_ordinary_object();
            let b = g.alloc_ordinary_object();
            let ar = a.as_object_ref().unwrap();
            let br = b.as_object_ref().unwrap();
            g.define_own_data_property(ar, b_sym, b, PropertyAttrs::DATA_DEFAULT);
            g.define_own_data_property(br, a_sym, a, PropertyAttrs::DATA_DEFAULT);
        }
    }

    // 3. Minor GC must sweep all 400 dead cyclic objects while keeping both
    //    young children reachable ONLY via the tenured write-barrier containers!
    let minors_before = rt.heap.minor_collections;
    let majors_before = rt.heap.major_collections;
    let freed = rt.gc_collect_minor();
    assert_eq!(rt.heap.minor_collections, minors_before + 1);
    assert_eq!(rt.heap.major_collections, majors_before);
    assert!(
        freed >= 400,
        "expected >= 400 young cycle objects freed, got {freed}"
    );

    let survived_child = rt.get_property_sym(old_box, key).unwrap();
    let survived_tag = rt.get_property_sym(survived_child, tag_key).unwrap();
    assert_eq!(rt.to_string_rust(survived_tag).unwrap(), "nursery-survivor");
    let survived_env_val = rt.heap.get_env(old_env).slots[0];
    assert_eq!(rt.to_string_rust(survived_env_val).unwrap(), "env-survivor");
    // Barriers must be re-armed for future old->young writes.
    assert_eq!(rt.heap.get_object(old_ref).gc_barrier, 1);
    assert_eq!(rt.heap.get_env(old_env).gc_barrier, 1);
    rt.shadow.pop_to(base_sp);
}

#[test]
fn generational_promoted_large_strings_trigger_major_gc() {
    let mut rt = Runtime::new();
    rt.heap.gc_stress = false;
    let base_sp = rt.shadow.sp();
    let cur_slot = rt.root_push(JsValue::UNDEFINED).unwrap();
    let majors_before = rt.heap.major_collections;

    // Repeatedly allocate large strings that survive a minor collection (getting
    // tenured into old gen) and are then overwritten on the next step — mimicking
    // incremental multi-megabyte string concatenation in `regExpUtils.js`.
    let chunk = "x".repeat(2 * 1024 * 1024);
    for _ in 0..16 {
        let s = rt.alloc_string(chunk.clone());
        rt.shadow.set(cur_slot, s);
        rt.maybe_gc();
    }

    assert!(
        rt.heap.major_collections > majors_before,
        "promoted large strings must trigger major GC to avoid old-gen OOM (majors={}, minors={})",
        rt.heap.major_collections,
        rt.heap.minor_collections
    );
    rt.shadow.pop_to(base_sp);
}
