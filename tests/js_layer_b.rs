//! Layer B (`wasm/js`) steady-state optimization compliance and regression tests.

use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, OnceLock};

use shoken::{CapTable, DomainSpec, Engine, InstanceConfig, Kernel, Module, Val};

fn build_wasm(rel_dir: &str, wasm_name: &str) -> Arc<Module> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let wasm_dir = root.join(rel_dir);
    let manifest = wasm_dir.join("Cargo.toml");
    let output = Command::new("cargo")
        .current_dir(&wasm_dir)
        .args([
            "build",
            "--manifest-path",
            manifest.to_str().unwrap(),
            "--target",
            "wasm32-unknown-unknown",
            "--release",
            "--locked",
        ])
        .output()
        .unwrap_or_else(|e| panic!("build {rel_dir}: {e}"));
    assert!(
        output.status.success(),
        "building {rel_dir} failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let wasm_path = wasm_dir
        .join("target/wasm32-unknown-unknown/release")
        .join(wasm_name);
    let bytes = std::fs::read(&wasm_path).expect("read wasm");
    Engine::new().compile(&bytes).expect("compile wasm")
}

fn js_wasm_module() -> Arc<Module> {
    static JS_MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(JS_MOD.get_or_init(|| build_wasm("wasm/js", "shomado_js.wasm")))
}

fn regexp_wasm_module() -> Arc<Module> {
    static REGEXP_MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(REGEXP_MOD.get_or_init(|| build_wasm("wasm/regexp", "shomado_regexp.wasm")))
}

fn unicode_wasm_module() -> Arc<Module> {
    static UNICODE_MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(UNICODE_MOD.get_or_init(|| build_wasm("wasm/unicode", "shomado_unicode.wasm")))
}

fn eval_batch(scripts: &[&str]) -> Vec<String> {
    let kernel = Kernel::new(1);
    let compiled = js_wasm_module();
    let (in_tx, in_rx) = kernel.create_channel(scripts.len().max(1) + 2, 256 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(scripts.len().max(1) + 2, 256 * 1024);

    let mut caps = CapTable::new();
    caps.set_allow_log(true);
    caps.set_allow_code_load(true);
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut spec = DomainSpec::new(compiled, "eval_ipc")
        .with_linked_module("unicode", unicode_wasm_module())
        .with_linked_module("regexp", regexp_wasm_module());
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    spec.config = InstanceConfig {
        max_memory_pages: 1024,
        ..InstanceConfig::default()
    };

    let handle = kernel.spawn(spec).unwrap();
    for s in scripts {
        in_tx.send_host(s.as_bytes().to_vec()).unwrap();
    }
    drop(in_tx);

    let outcome = handle.join();
    assert_eq!(
        outcome.result,
        Ok(vec![Val::I32(0)]),
        "domain trapped: {:?}",
        outcome.result
    );
    let mut replies = Vec::new();
    while let Ok(msg) = out_rx.recv_host() {
        replies.push(String::from_utf8(msg).unwrap());
    }
    replies
}

fn eval_one(script: &str) -> String {
    eval_batch(&[script]).into_iter().next().unwrap()
}

#[test]
fn prop_cse_invalidation_freeze_delete_proto_and_rhs_rebind() {
    let out = eval_one(
        r#"
        (function() {
            // 1. Freeze mid-loop must invalidate cached writable slot address.
            function testFreeze() {
                "use strict";
                const o = { a: 1, b: 2 };
                let sum = 0;
                let threw = false;
                for (let i = 0; i < 6; i++) {
                    if (i === 3) Object.freeze(o);
                    try {
                        o.a = i;
                    } catch (e) {
                        threw = e instanceof TypeError;
                    }
                    sum += o.a + o.b;
                }
                return [sum, o.a, threw];
            }

            // 2. Delete mid-loop transitions to dict mode and invalidates cache.
            function testDelete() {
                const o = { x: 10, y: 20 };
                let out = [];
                for (let i = 0; i < 5; i++) {
                    if (i === 2) delete o.x;
                    out.push(o.x);
                    o.y += 1;
                }
                return [out.join(","), o.y];
            }

            // 3. Compound assign RHS rebinding object variable must still update old object!
            function testRhsRebind() {
                let o = { x: 10 };
                let o2 = { x: 100 };
                for (let i = 0; i < 4; i++) {
                    if (i === 2) {
                        o.x += (o = o2, 5);
                    } else {
                        o.x += 1;
                    }
                }
                return [o.x, o2.x];
            }

            // 4. Compound assign RHS freezing receiver must throw in strict mode.
            function testCompoundFreezeInRhs() {
                "use strict";
                const o = { x: 1 };
                let threw = false;
                for (let i = 0; i < 4; i++) {
                    try {
                        o.x += (i === 2 ? (Object.freeze(o), 5) : 1);
                    } catch (e) {
                        threw = e instanceof TypeError;
                    }
                }
                return [o.x, threw];
            }

            // 5. Prototype mutation mid-loop (`is_proto` set) must invalidate proto IC.
            function testBecomeProto() {
                const p = { k: 1 };
                let child = null;
                let vals = [];
                for (let i = 0; i < 5; i++) {
                    p.k = i;
                    if (i === 2) child = Object.create(p);
                    vals.push(child ? child.k : -1);
                }
                return vals.join(",");
            }

            // 6. Non-writable property in sloppy mode silently ignores compound write.
            function testNonWritable() {
                const o = {};
                Object.defineProperty(o, "v", { value: 7, writable: false });
                let s = 0;
                for (let i = 0; i < 4; i++) {
                    o.v += 1;
                    s += o.v;
                }
                return [o.v, s];
            }

            // 7. Accessor getter/setter on cached local inside loop.
            function testAccessor() {
                let backing = 0;
                const o = {
                    get v() { return backing; },
                    set v(x) { backing = x * 2; }
                };
                for (let i = 0; i < 4; i++) {
                    o.v += 1;
                }
                return backing;
            }

            return JSON.stringify({
                freeze: testFreeze(),
                del: testDelete(),
                rebind: testRhsRebind(),
                cfreeze: testCompoundFreezeInRhs(),
                proto: testBecomeProto(),
                nw: testNonWritable(),
                acc: testAccessor(),
            });
        })()
        "#,
    );
    assert_eq!(
        out,
        r#"{"freeze":[21,2,true],"del":["10,10,,,",25],"rebind":[101,101],"cfreeze":[3,true],"proto":"-1,-1,2,3,4","nw":[7,28],"acc":30}"#
    );
}

#[test]
fn map_set_fast_paths_respect_proto_mutation_shadowing_and_arg_order() {
    let out = eval_one(
        r#"
        (function() {
            // 1. -0/+0 and NaN SameValueZero semantics on fast paths.
            const m = new Map();
            const s = new Set();
            m.set(-0, "zero");
            m.set(NaN, "nan");
            s.add(-0);
            s.add(NaN);
            const svz = [m.get(0), m.has(NaN), m.get(NaN), s.has(0), s.has(NaN), m.delete(-0), s.delete(NaN), m.size, s.size];

            // 2. Own shadowed property on Map/Set must bypass fast path.
            const m2 = new Map();
            let shadowCalls = 0;
            m2.set = function(k, v) { shadowCalls++; return Map.prototype.set.call(this, k, v * 10); };
            m2.set(1, 5);
            const shadowOk = [shadowCalls, m2.get(1)];

            // 3. Arg mutating Map.prototype.set mid-call: callee was resolved BEFORE arg eval!
            const origSet = Map.prototype.set;
            const m3 = new Map();
            let patchedCalls = 0;
            m3.set("a", (Map.prototype.set = function() { patchedCalls++; return this; }, 42));
            m3.set("b", 99);
            Map.prototype.set = origSet;
            const orderOk = [m3.get("a"), m3.get("b") === undefined, patchedCalls];

            // 4. Custom non-Map object with .get/.set/.has/.delete/.add still works.
            const custom = {
                v: 0,
                get(k) { return k + 1; },
                set(k, v) { this.v = k + v; return this; },
                has(k) { return k === this.v; },
                delete(k) { return k === 9; },
                add(k) { this.v += k; return this; },
            };
            custom.set(3, 4).add(2);
            const customOk = [custom.get(5), custom.has(9), custom.delete(9)];

            return JSON.stringify({ svz, shadowOk, orderOk, customOk });
        })()
        "#,
    );
    assert_eq!(
        out,
        r#"{"svz":["zero",true,"nan",true,true,true,true,1,1],"shadowOk":[1,50],"orderOk":[42,true,1],"customOk":[6,true,true]}"#
    );
}

#[test]
fn promise_direct_then_respects_species_subclass_multi_listeners_and_rejection() {
    let replies = eval_batch(&[
        r#"
        (function() {
            globalThis.__prom_out = [];

            // 1. Multiple .then() listeners on a single pending promise (inline + overflow).
            let res1;
            const p1 = new Promise(r => { res1 = r; });
            p1.then(v => globalThis.__prom_out.push("a:" + v));
            p1.then(v => globalThis.__prom_out.push("b:" + (v + 1)));
            p1.then(v => globalThis.__prom_out.push("c:" + (v + 2)));
            res1(10);

            // 2. Chained direct promises with rejection + recovery.
            Promise.resolve(1)
                .then(v => v + 2)
                .then(() => { throw new Error("boom"); })
                .then(() => 999, e => e.message + ":ok")
                .then(v => globalThis.__prom_out.push(v));

            // 3. Subclass with Symbol.species must use custom constructor.
            let speciesCalls = 0;
            class MyPromise extends Promise {
                static get [Symbol.species]() {
                    speciesCalls++;
                    return MyPromise;
                }
            }
            const mp = MyPromise.resolve(7).then(v => v * 3);
            globalThis.__prom_out.push("isMy:" + (mp instanceof MyPromise));
            globalThis.__prom_out.push("sp:" + speciesCalls);
            mp.then(v => globalThis.__prom_out.push("mp:" + v));

            return "scheduled";
        })()
        "#,
        "JSON.stringify(globalThis.__prom_out)",
    ]);
    assert_eq!(replies[0], "scheduled");
    assert_eq!(
        replies[1],
        r#"["isMy:true","sp:1","a:10","b:11","c:12","mp:21","boom:ok"]"#
    );
}
