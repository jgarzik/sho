//! Integration stress tests for WebAssembly Core 3.0 WasmGC execution:
//!
//! - Precise native stack-map root preservation across deep recursion and
//!   automatic GC cycles (locals + operand stack slots).
//! - Re-entrant `WASM -> Host -> collect_gc() -> WASM` via direct imports,
//!   `call_indirect`, and `call_ref`.
//! - Cyclic reference-graph collection down to zero live objects.
//! - Exception unwinding (`try_table` / `throw`) carrying WasmGC payloads across
//!   GC cycles.
//! - Hard `max_gc_objects` / `max_gc_bytes` quota enforcement and recovery.
//! - Multi-worker SMP `Kernel` fiber yields holding live WasmGC objects across
//!   preemption and suspension.

use std::sync::Arc;
use std::time::Duration;

use shoken::{
    DomainSpec, Engine, Imports, InstanceConfig, Kernel, LinkError, Store, Trap, Val, ValType,
};

fn compile_wat(wat: &str) -> Arc<shoken::Module> {
    let buf = wast::parser::ParseBuffer::new(wat).expect("lex WAT");
    let mut parsed: wast::Wat<'_> = wast::parser::parse(&buf).expect("parse WAT");
    let bytes = parsed.encode().expect("encode WAT");
    Engine::new().compile(&bytes).expect("compile WAT")
}

/// Deep recursion allocating transient garbage on every frame while holding
/// live structs in BOTH locals and the operand stack across recursive calls
/// that trigger multiple automatic GC cycles.
#[test]
fn precise_stack_maps_preserve_live_gc_refs_across_deep_recursion() {
    let module = compile_wat(
        r#"
        (module
          (type $node (struct (field $val i32) (field $next (ref null $node))))
          (type $arr (array (mut i64)))

          (func $alloc_garbage (param $n i32)
            (local $i i32)
            (loop $l
              (if (i32.lt_s (local.get $i) (local.get $n))
                (then
                  (drop (array.new_default $arr (i32.const 1024)))
                  (local.set $i (i32.add (local.get $i) (i32.const 1)))
                  (br $l)
                )
              )
            )
          )

          (func $add_node_and_sum (param $n (ref $node)) (param $child_sum i32) (result i32)
            (i32.add
              (i32.add
                (struct.get $node $val (local.get $n))
                (struct.get $node $val (ref.as_non_null (struct.get $node $next (local.get $n)))))
              (local.get $child_sum))
          )

          ;; Keeps `$local_node` live in a frame local AND a second freshly allocated
          ;; `$node` live directly on the operand stack across the recursive call.
          (func $build_and_sum (export "build_and_sum") (param $d i32) (result i32)
            (local $local_node (ref null $node))
            (if (i32.le_s (local.get $d) (i32.const 0))
              (then (return (i32.const 0)))
            )
            (local.set $local_node
              (struct.new $node (local.get $d) (ref.null $node)))
            (call $alloc_garbage (i32.const 16))
            ;; Operand stack holds the outer `$node` across `$build_and_sum(d - 1)`.
            (call $add_node_and_sum
              (struct.new $node (i32.mul (local.get $d) (i32.const 10)) (local.get $local_node))
              (call $build_and_sum (i32.sub (local.get $d) (i32.const 1))))
          )
        )
        "#,
    );

    let mut store = Store::new(InstanceConfig {
        max_gc_bytes: 2 * 1024 * 1024,
        ..InstanceConfig::default()
    });
    let inst = store.instantiate(module, &Imports::new()).unwrap();

    // Depth 30 allocates 30 * 16 * 8 KiB = 3.84 MiB of garbage under a 2 MiB
    // hard cap -> MUST trigger multiple automatic GC cycles while 30 frames are active!
    let res = store.call(inst, "build_and_sum", &[Val::I32(30)]).unwrap();
    // Each level `k` contributes `10*k + k = 11*k`. Sum(1..=30) = 465, 465 * 11 = 5115.
    assert_eq!(res, vec![Val::I32(5115)]);
    assert!(
        store.gc_cycles() >= 3,
        "expected >= 3 automatic GC cycles during recursion, got {}",
        store.gc_cycles()
    );

    // After returning, zero objects are rooted -> full collection reclaims everything.
    store.collect_gc();
    assert_eq!(store.gc_live_objects(), 0);
}

/// Host callback re-entrancy (`WASM -> Host -> collect_gc() -> WASM`) across
/// direct host import calls, `call_indirect`, and `call_ref`.
#[test]
fn host_reentrancy_preserves_caller_gc_roots_across_all_call_forms() {
    let module = compile_wat(
        r#"
        (module
          (type $cb (func (param i32) (result i32)))
          (type $box (struct (field $x (mut i32))))

          (import "env" "gc_and_reenter" (func $host_cb (type $cb)))

          (table $t 1 1 funcref)
          (elem (i32.const 0) $host_cb)

          (func $reenter_target (export "reenter_target") (param $n i32) (result i32)
            (local $tmp (ref $box))
            (local.set $tmp (struct.new $box (i32.add (local.get $n) (i32.const 7))))
            (struct.get $box $x (local.get $tmp))
          )

          (func (export "test_all_calls") (result i32)
            (local $a (ref $box))
            (local $b (ref $box))
            (local $c (ref $box))
            (local $sum i32)
            (local.set $a (struct.new $box (i32.const 100)))
            (local.set $b (struct.new $box (i32.const 200)))
            (local.set $c (struct.new $box (i32.const 300)))

            ;; 1. Direct host import call with live struct on operand stack AND in locals.
            (local.set $sum
              (i32.add
                (struct.get $box $x (struct.new $box (i32.const 1)))
                (call $host_cb (i32.const 10))))

            ;; 2. `call_indirect` to host callback.
            (local.set $sum
              (i32.add
                (local.get $sum)
                (call_indirect $t (type $cb) (i32.const 20) (i32.const 0))))

            ;; 3. `call_ref` to host callback.
            (local.set $sum
              (i32.add
                (local.get $sum)
                (call_ref $cb (i32.const 30) (ref.func $host_cb))))

            ;; Verify all three caller locals survived forced GC inside every host call.
            (i32.add
              (local.get $sum)
              (i32.add
                (struct.get $box $x (local.get $a))
                (i32.add
                  (struct.get $box $x (local.get $b))
                  (struct.get $box $x (local.get $c)))))
          )
        )
        "#,
    );

    let mut store = Store::new(InstanceConfig::default());
    let mut imports = Imports::new();
    imports.add_func(
        "env",
        "gc_and_reenter",
        vec![ValType::I32],
        vec![ValType::I32],
        |caller, args, rets| {
            // Force a GC cycle right in the middle of the host callback while
            // caller locals and stack slots are live on the native JIT stack!
            caller.store_mut().collect_gc();
            // Re-enter guest WASM, allocate a struct, then force ANOTHER GC cycle!
            let inst = caller.caller_instance().expect("caller instance");
            let inner = caller
                .store_mut()
                .call(inst, "reenter_target", &[args[0]])
                .expect("reenter_target");
            caller.store_mut().collect_gc();
            rets[0] = inner[0];
            Ok(())
        },
    );

    let inst = store.instantiate(module, &imports).unwrap();
    let res = store.call(inst, "test_all_calls", &[]).unwrap();
    // 1 + (10+7) + (20+7) + (30+7) + 100 + 200 + 300 = 1 + 17 + 27 + 37 + 600 = 682
    assert_eq!(res, vec![Val::I32(682)]);
    assert_eq!(store.gc_cycles(), 6);

    store.collect_gc();
    assert_eq!(store.gc_live_objects(), 0);
}

/// Cyclic WasmGC graphs (struct -> array -> struct -> cycle) survive while
/// rooted and are completely reclaimed once unrooted.
#[test]
fn cyclic_gc_graph_survives_while_rooted_and_reclaims_cleanly() {
    let module = compile_wat(
        r#"
        (module
          (rec
            (type $node (struct (field $id i32) (field $children (mut (ref null $arr)))))
            (type $arr (array (mut (ref null $node))))
          )

          (func (export "make_cycle") (result anyref)
            (local $a (ref $node))
            (local $b (ref $node))
            (local $arr_a (ref $arr))
            (local $arr_b (ref $arr))
            (local.set $a (struct.new $node (i32.const 41) (ref.null $arr)))
            (local.set $b (struct.new $node (i32.const 42) (ref.null $arr)))
            (local.set $arr_a (array.new_fixed $arr 1 (local.get $b)))
            (local.set $arr_b (array.new_fixed $arr 1 (local.get $a)))
            (struct.set $node $children (local.get $a) (local.get $arr_a))
            (struct.set $node $children (local.get $b) (local.get $arr_b))
            (local.get $a)
          )

          (func (export "walk_cycle") (param $r anyref) (result i32)
            (local $a (ref $node))
            (local $b (ref $node))
            (local.set $a (ref.cast (ref $node) (local.get $r)))
            (local.set $b
              (ref.as_non_null
                (array.get $arr
                  (ref.as_non_null (struct.get $node $children (local.get $a)))
                  (i32.const 0))))
            ;; Traverse back from `$b` to `$a` and sum both ids.
            (i32.add
              (struct.get $node $id (local.get $b))
              (struct.get $node $id
                (ref.as_non_null
                  (array.get $arr
                    (ref.as_non_null (struct.get $node $children (local.get $b)))
                    (i32.const 0)))))
          )
        )
        "#,
    );

    let mut store = Store::new(InstanceConfig::default());
    let inst = store.instantiate(module, &Imports::new()).unwrap();
    let res = store.call(inst, "make_cycle", &[]).unwrap();
    let Val::GcRef(Some(root)) = res[0] else {
        panic!("expected GcRef, got {:?}", res[0]);
    };
    assert_eq!(store.gc_live_objects(), 4);

    // Pin root, force GC, confirm all 4 objects in the cycle survive intact.
    store.root_gc_ref(root).unwrap();
    store.collect_gc();
    assert_eq!(store.gc_live_objects(), 4);
    let sum = store
        .call(inst, "walk_cycle", &[Val::GcRef(Some(root))])
        .unwrap();
    assert_eq!(sum, vec![Val::I32(83)]);

    // Unroot and collect: entire cycle drops to 0 live objects.
    store.unroot_gc_ref(root).unwrap();
    store.collect_gc();
    assert_eq!(store.gc_live_objects(), 0);
    assert!(!store.gc_ref_is_live(root));
}

/// Exception unwinding (`try_table` / `throw` / `catch`) carrying WasmGC
/// payloads across forced GC cycles.
#[test]
fn exceptions_preserve_gc_payloads_across_gc_cycles() {
    let module = compile_wat(
        r#"
        (module
          (type $pair (struct (field $a i32) (field $b i32)))
          (tag $e (param (ref $pair)))
          (import "env" "force_gc" (func $force_gc))

          (func $thrower (param $x i32) (param $y i32)
            (throw $e (struct.new $pair (local.get $x) (local.get $y)))
          )

          (func (export "catch_and_gc") (result i32)
            (local $caught (ref null $pair))
            (local.set $caught
              (block $handler (result (ref $pair))
                (try_table (catch $e $handler)
                  (call $thrower (i32.const 19) (i32.const 23))
                )
                (unreachable)
              ))
            (call $force_gc)
            (i32.add
              (struct.get $pair $a (local.get $caught))
              (struct.get $pair $b (local.get $caught)))
          )
        )
        "#,
    );

    let mut store = Store::new(InstanceConfig::default());
    let mut imports = Imports::new();
    imports.add_func("env", "force_gc", vec![], vec![], |caller, _, _| {
        caller.store_mut().collect_gc();
        Ok(())
    });
    let inst = store.instantiate(module, &imports).unwrap();
    let res = store.call(inst, "catch_and_gc", &[]).unwrap();
    assert_eq!(res, vec![Val::I32(42)]);
    assert_eq!(store.gc_cycles(), 1);
    store.collect_gc();
    assert_eq!(store.gc_live_objects(), 0);
}

/// Hard `max_gc_objects` quota traps cleanly without OOM or panic, and
/// releasing garbage lets subsequent allocations succeed.
#[test]
fn gc_quota_exhaustion_traps_cleanly_and_recovers() {
    let module = compile_wat(
        r#"
        (module
          (type $node (struct (field $next (ref null $node))))
          (func (export "alloc_chain") (param $n i32) (result i32)
            (local $head (ref null $node))
            (local $i i32)
            (loop $l
              (if (i32.lt_s (local.get $i) (local.get $n))
                (then
                  (local.set $head (struct.new $node (local.get $head)))
                  (local.set $i (i32.add (local.get $i) (i32.const 1)))
                  (br $l)
                )
              )
            )
            (local.get $i)
          )
        )
        "#,
    );

    let mut store = Store::new(InstanceConfig {
        max_gc_objects: 64,
        ..InstanceConfig::default()
    });
    let inst = store.instantiate(module, &Imports::new()).unwrap();

    // 50 live objects fits within the 64-object quota.
    assert_eq!(
        store.call(inst, "alloc_chain", &[Val::I32(50)]).unwrap(),
        vec![Val::I32(50)]
    );

    // 100 simultaneously live objects MUST trap cleanly on quota exhaustion.
    let err = store
        .call(inst, "alloc_chain", &[Val::I32(100)])
        .unwrap_err();
    assert!(
        matches!(err, LinkError::Trap(Trap::HostError(ref msg)) if msg.contains("quota")),
        "expected WasmGC quota trap, got {err:?}"
    );

    // After the trap unwinds, all prior allocations are unreachable -> GC
    // reclaims them and a fresh 50-object allocation succeeds again!
    store.collect_gc();
    assert_eq!(store.gc_live_objects(), 0);
    assert_eq!(
        store.call(inst, "alloc_chain", &[Val::I32(50)]).unwrap(),
        vec![Val::I32(50)]
    );
}

/// Multi-worker SMP `Kernel` executing concurrent WasmGC domains across
/// fuel-slice preemption yields with strict per-store heap isolation.
#[test]
fn smp_kernel_fibers_preserve_live_gc_objects_across_preemption() {
    let module = compile_wat(
        r#"
        (module
          (type $cell (struct (field $v (mut i32))))
          (type $buf (array (mut i32)))

          (func (export "work") (param $seed i32) (result i32)
            (local $acc (ref $cell))
            (local $arr (ref $buf))
            (local $i i32)
            (local.set $acc (struct.new $cell (local.get $seed)))
            (local.set $arr (array.new_default $buf (i32.const 256)))
            (loop $l
              (if (i32.lt_s (local.get $i) (i32.const 4000))
                (then
                  ;; Allocate transient garbage while mutating `$acc` and `$arr`.
                  (drop (array.new_default $buf (i32.const 64)))
                  (array.set $buf (local.get $arr)
                    (i32.and (local.get $i) (i32.const 255))
                    (local.get $i))
                  (struct.set $cell $v (local.get $acc)
                    (i32.add (struct.get $cell $v (local.get $acc)) (i32.const 1)))
                  (local.set $i (i32.add (local.get $i) (i32.const 1)))
                  (br $l)
                )
              )
            )
            (i32.add
              (struct.get $cell $v (local.get $acc))
              (array.get $buf (local.get $arr) (i32.const 255)))
          )
        )
        "#,
    );

    let kernel = Kernel::new(2);

    let mut handles = Vec::new();
    for seed in 0..8i32 {
        let mut spec = DomainSpec::new(Arc::clone(&module), "work");
        spec.args = vec![Val::I32(seed)];
        spec.config = InstanceConfig {
            fuel_slice: 200,
            max_gc_bytes: 1024 * 1024,
            ..InstanceConfig::default()
        };
        let h = kernel.spawn(spec).unwrap();
        handles.push((seed, h));
    }

    for (seed, h) in handles {
        let outcome = h.join_timeout(Duration::from_secs(10)).unwrap();
        let expected = seed + 4000 + 3839;
        assert_eq!(outcome.result, Ok(vec![Val::I32(expected)]));
        assert!(
            outcome.yields > 0,
            "expected fuel-slice preemption yields during WasmGC loop"
        );
    }
}

/// Regression test for review finding #1: `rt_call_host` must keep caller JIT
/// frames and host args/results rooted while boxing `Val::ExternRef(Some(_))`
/// return values (which may trigger automatic GC).
#[test]
fn rt_call_host_result_boxing_preserves_caller_gc_frames_and_results() {
    let module = compile_wat(
        r#"
        (module
          (type $box (struct (field $v i32)))
          (type $arr (array (mut i64)))
          (import "env" "bounce" (func $bounce (param anyref) (result externref anyref)))

          (func (export "run") (result i32)
            (local $keep (ref $box))
            (local $ret_ext externref)
            (local $ret_any anyref)
            (local.set $keep (struct.new $box (i32.const 42)))
            ;; Push heap usage right up to the 2048-byte GC threshold so boxing
            ;; `Val::ExternRef(Some(7))` in `rt_call_host` triggers `collect_gc()`.
            (drop (array.new_default $arr (i32.const 240)))
            (call $bounce (struct.new $box (i32.const 99)))
            (local.set $ret_any)
            (local.set $ret_ext)
            (if (ref.is_null (local.get $ret_ext))
              (then (unreachable))
            )
            (i32.add
              (struct.get $box $v (local.get $keep))
              (struct.get $box $v (ref.cast (ref $box) (local.get $ret_any))))
          )
        )
        "#,
    );

    let mut store = Store::new(InstanceConfig {
        max_gc_bytes: 2048,
        ..InstanceConfig::default()
    });
    let mut imports = Imports::new();
    imports.add_func(
        "env",
        "bounce",
        vec![ValType::ANYREF],
        vec![ValType::EXTERNREF, ValType::ANYREF],
        |_caller, args, rets| {
            rets[0] = Val::ExternRef(Some(7));
            rets[1] = args[0];
            Ok(())
        },
    );

    let inst = store.instantiate(module, &imports).unwrap();
    let out = store.call(inst, "run", &[]).unwrap();
    assert_eq!(out, vec![Val::I32(141)]);
    assert!(
        store.gc_cycles() >= 1,
        "expected automatic GC during ExternRef result boxing"
    );
}

/// Regression test for review finding #2: oversized `array.new_default` /
/// `array.new` in both runtime instructions and global initializers must fail
/// quota checks BEFORE allocating backing storage.
#[test]
fn oversized_array_new_rejects_before_backing_allocation() {
    let runtime_mod = compile_wat(
        r#"
        (module
          (type $a64 (array (mut i64)))
          (func (export "boom") (result anyref)
            (array.new_default $a64 (i32.const 0x7fffffff))
          )
        )
        "#,
    );
    let mut store = Store::new(InstanceConfig::default());
    let inst = store.instantiate(runtime_mod, &Imports::new()).unwrap();
    let err = store.call(inst, "boom", &[]).unwrap_err();
    assert!(
        matches!(err, LinkError::Trap(Trap::HostError(ref msg)) if msg.contains("quota")),
        "expected quota trap, got {err:?}"
    );

    let const_mod = compile_wat(
        r#"
        (module
          (type $a128 (array (mut v128)))
          (global (ref $a128) (array.new_default $a128 (i32.const 0x7fffffff)))
        )
        "#,
    );
    let mut store2 = Store::new(InstanceConfig::default());
    assert!(matches!(
        store2.instantiate(const_mod, &Imports::new()),
        Err(LinkError::GcQuotaExceeded)
    ));
}

/// Regression test for review finding #3: static AOT rejects WasmGC modules
/// explicitly rather than emitting empty func placeholders or under-sizing `call_args`.
#[test]
fn aot_rejects_wasmgc_modules_explicitly() {
    let buf = wast::parser::ParseBuffer::new(
        r#"
        (module
          (type $s (struct (field i32) (field i32) (field i32) (field i32)
                           (field i32) (field i32) (field i32) (field i32)))
          (func (export "mk") (result anyref)
            (struct.new_default $s)
          )
        )
        "#,
    )
    .unwrap();
    let mut parsed: wast::Wat<'_> = wast::parser::parse(&buf).unwrap();
    let wasm_bytes = parsed.encode().unwrap();
    let tmp = std::env::temp_dir().join("sho_aot_gc_reject_test");
    let err = shoken::aot::emit_builtin_from_bytes("gc_reject", &wasm_bytes, &tmp).unwrap_err();
    assert!(
        matches!(err, shoken::aot::AotError::UnsupportedFeature(_)),
        "expected AotError::UnsupportedFeature, got {err:?}"
    );
}

/// Regression test for review finding #4: boxing multiple `Val::ExternRef`s in
/// `Store::new_exception` and `Store::call` arguments must preserve earlier
/// boxed values and later unrooted `Val::GcRef` inputs across automatic GC.
#[test]
fn boxing_externref_in_new_exception_and_call_args_preserves_siblings() {
    let module = compile_wat(
        r#"
        (module
          (type $box (struct (field $v i32)))
          (type $arr (array (mut i64)))
          (func (export "make_box") (param i32) (result anyref)
            (struct.new $box (local.get 0))
          )
          (func (export "churn") (param i32)
            (drop (array.new_default $arr (local.get 0)))
          )
          (func (export "check_args") (param externref anyref) (result i32)
            (if (ref.is_null (local.get 0))
              (then (unreachable))
            )
            (struct.get $box $v (ref.cast (ref $box) (local.get 1)))
          )
        )
        "#,
    );

    let mut store = Store::new(InstanceConfig {
        max_gc_bytes: 2048,
        ..InstanceConfig::default()
    });
    let inst = store.instantiate(module, &Imports::new()).unwrap();

    // 1. `new_exception` with two ExternRefs when heap is 32 bytes below threshold
    // (32 + 248*8 = 2016 bytes): boxing field 0 hits 2048, boxing field 1 triggers GC!
    let tag = store
        .new_tag(vec![ValType::EXTERNREF, ValType::EXTERNREF])
        .unwrap();
    store.collect_gc();
    store.call(inst, "churn", &[Val::I32(248)]).unwrap();
    let cycles_before_exn = store.gc_cycles();
    let exn = store
        .new_exception(tag, &[Val::ExternRef(Some(11)), Val::ExternRef(Some(22))])
        .unwrap();
    assert!(
        store.gc_cycles() > cycles_before_exn,
        "expected GC during new_exception ExternRef boxing"
    );
    let fields = store.exception_fields(exn).unwrap();
    assert_eq!(
        fields,
        vec![Val::ExternRef(Some(11)), Val::ExternRef(Some(22))]
    );

    // 2. `store.call` with `(ExternRef(Some(5)), unrooted_gc_ref)`:
    // 244*8 + 32 = 1984 (after GC from exn, keep live exn's 64 bytes in mind:
    // 64 + 1984 = 2048, so use 236*8 + 32 = 1920 -> 1920+64 = 1984; + box(48) = 2032;
    // then boxing ExternRef(Some(5)) (32 bytes) -> 2064 > 2048 triggers GC!).
    store.collect_gc();
    store.call(inst, "churn", &[Val::I32(236)]).unwrap();
    let unrooted = store.call(inst, "make_box", &[Val::I32(77)]).unwrap()[0];
    let cycles_before_call = store.gc_cycles();
    let out = store
        .call(inst, "check_args", &[Val::ExternRef(Some(5)), unrooted])
        .unwrap();
    assert!(
        store.gc_cycles() > cycles_before_call,
        "expected GC during store.call ExternRef arg boxing"
    );
    assert_eq!(out, vec![Val::I32(77)]);
}

/// Regression test for review finding #5: `unreachable; array.new_fixed 0 0xffffffff`
/// must validate in O(1) time without looping 2^32 times.
#[test]
fn unreachable_array_new_fixed_u32_max_validates_quickly() {
    use shoken::binary::{
        ArrayType, CompositeType, FieldType, FuncBody, FuncType, Module, StorageType, SubType,
    };
    use shoken::validate::validate_module;

    let mut m = Module::default();
    m.types.push(SubType {
        is_final: true,
        supers: vec![],
        composite: CompositeType::Array(ArrayType {
            element: FieldType {
                storage: StorageType::Val(ValType::I32),
                mutable: false,
            },
        }),
    });
    m.types.push(SubType::func(FuncType {
        params: vec![],
        results: vec![],
    }));
    m.functions.push(1);
    let mut body = vec![shoken::binary::Instr::Unreachable];
    for _ in 0..16 {
        body.push(shoken::binary::Instr::Gc(shoken::GcInstr::ArrayNewFixed {
            type_idx: 0,
            len: u32::MAX,
        }));
        body.push(shoken::binary::Instr::Drop);
    }
    body.push(shoken::binary::Instr::End);
    m.codes.push(FuncBody {
        locals: vec![],
        body,
    });

    let start = std::time::Instant::now();
    validate_module(m).expect("valid unreachable array.new_fixed");
    assert!(
        start.elapsed() < Duration::from_millis(200),
        "unreachable array.new_fixed took too long: {:?}",
        start.elapsed()
    );
}

/// Regression test for review finding #6: `Store::new_func` and `Store::new_tag`
/// reject `HeapType::Concrete` cleanly instead of panicking or aliasing `RecGroupIdx(0)`.
#[test]
fn standalone_host_func_and_tag_reject_concrete_heap_types() {
    use shoken::{HeapType, RefType};

    let mut store = Store::new(InstanceConfig::default());
    let concrete0 = ValType::Ref(RefType::new(true, HeapType::Concrete(0)));
    let concrete3 = ValType::Ref(RefType::new(true, HeapType::Concrete(3)));

    assert!(matches!(
        store.new_func(vec![concrete0], vec![], |_, _, _| Ok(())),
        Err(LinkError::ArgumentTypeMismatch { .. })
    ));
    assert!(matches!(
        store.new_func(vec![], vec![concrete3], |_, _, _| Ok(())),
        Err(LinkError::ArgumentTypeMismatch { .. })
    ));
    assert!(matches!(
        store.new_tag(vec![concrete0]),
        Err(LinkError::ArgumentTypeMismatch { .. })
    ));
}

/// Regression test for review finding #8: host functions and standalone host
/// tags satisfy open `(sub (func ...))` imports and `call_indirect` / `call_ref`.
#[test]
fn host_func_and_tag_link_against_non_final_sub_types_and_call_indirect() {
    let module = compile_wat(
        r#"
        (module
          (type $t1 (sub (func (param i32) (result i32))))
          (type $t2 (sub $t1 (func (param i32) (result i32))))
          (type $etag (sub (func (param i32))))

          (import "env" "add_func_cb" (func $f_sub (type $t2)))
          (import "env" "handle_cb" (func $f_open (type $t1)))
          (import "env" "open_tag" (tag $e (type $etag)))

          (table $t 2 2 funcref)
          (elem (i32.const 0) $f_sub $f_open)

          (func (export "run") (param $x i32) (result i32)
            (local $acc i32)
            (local.set $acc (call_indirect $t (type $t1) (local.get $x) (i32.const 0)))
            (local.set $acc
              (i32.add
                (local.get $acc)
                (call_indirect $t (type $t1) (local.get $x) (i32.const 1))))
            (local.set $acc
              (i32.add
                (local.get $acc)
                (call_ref $t2 (local.get $x) (ref.func $f_sub))))
            (i32.add
              (local.get $acc)
              (block $caught (result i32)
                (try_table (catch $e $caught)
                  (throw $e (i32.const 5))
                )
                (i32.const 0)
              ))
          )
        )
        "#,
    );

    let mut store = Store::new(InstanceConfig::default());
    let handle_cb = store
        .new_func(vec![ValType::I32], vec![ValType::I32], |_, args, rets| {
            rets[0] = Val::I32(args[0].as_i32().unwrap() + 10);
            Ok(())
        })
        .unwrap();
    let open_tag = store.new_tag(vec![ValType::I32]).unwrap();

    let mut imports = Imports::new();
    imports.add_func(
        "env",
        "add_func_cb",
        vec![ValType::I32],
        vec![ValType::I32],
        |_, args, rets| {
            rets[0] = Val::I32(args[0].as_i32().unwrap() * 2);
            Ok(())
        },
    );
    imports.add_func_handle("env", "handle_cb", handle_cb);
    imports.add_tag("env", "open_tag", open_tag);

    let inst = store.instantiate(module, &imports).unwrap();
    let res = store.call(inst, "run", &[Val::I32(7)]).unwrap();
    // (7*2) + (7+10) + (7*2) + 5 = 14 + 17 + 14 + 5 = 50
    assert_eq!(res, vec![Val::I32(50)]);
}

/// Regression test for review finding #9: validator rejects hand-built modules
/// whose `rec_groups` and flat `types` lists disagree.
#[test]
fn validator_rejects_inconsistent_rec_groups_and_types() {
    use shoken::binary::{
        CompositeType, FieldType, Module, RecGroup, StorageType, StructType, SubType,
    };
    use shoken::validate::{ValidateError, validate_module};

    let f_i32 = FieldType {
        storage: StorageType::Val(ValType::I32),
        mutable: false,
    };
    let s1 = SubType {
        is_final: true,
        supers: vec![],
        composite: CompositeType::Struct(StructType {
            fields: vec![f_i32],
        }),
    };
    let s8 = SubType {
        is_final: true,
        supers: vec![],
        composite: CompositeType::Struct(StructType {
            fields: vec![f_i32; 8],
        }),
    };
    let m = Module {
        rec_groups: vec![RecGroup { types: vec![s1] }],
        types: vec![s8],
        ..Module::default()
    };
    assert!(matches!(
        validate_module(m),
        Err(ValidateError::InvalidTypeDefinition(_))
    ));
}
