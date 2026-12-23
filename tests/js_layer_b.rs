//! Layer B (`wasm/js`) steady-state optimization compliance and regression tests.

mod common;

use common::{eval_js_batch as eval_batch, eval_js_one as eval_one};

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

#[test]
fn dense_unboxed_numeric_arrays_transitions_and_edge_cases() {
    let out = eval_one(
        r#"
        (function() {
            // 1. I32 push, read, write, truthiness (`if (a[i])`), boundaries.
            const a = [];
            a.push(0);
            a.push(1);
            a.push(-2147483648);
            a.push(2147483647);
            let truthyCount = 0;
            for (let i = 0; i < a.length; i++) {
                if (a[i]) truthyCount++;
            }
            const i32Bounds = [a[0], a[1], a[2], a[3], truthyCount];

            // 2. I32 -> F64 transition on -0.0, i32 overflow, NaN, float.
            const b = [];
            for (let i = 0; i < 4; i++) b.push(i);
            b[1] = -0;
            b.push(2147483648); // i32::MAX + 1
            b.push(-2147483649); // i32::MIN - 1
            b.push(NaN);
            b.push(3.5);
            b[0] = 7; // Int50 write into F64 array
            let bTruthy = 0;
            for (let i = 0; i < b.length; i++) {
                if (b[i]) bTruthy++;
            }
            const f64Ok = [
                b[0],
                Object.is(b[1], -0),
                b[4] === 2147483648,
                b[5] === -2147483649,
                Number.isNaN(b[6]),
                b[7],
                bTruthy,
            ];

            // 3. F64 -> BOXED transition + hole deletion + sparse write.
            b.push("hello");
            delete b[2];
            const holeCheck = [2 in b, b[2] === undefined, b[8]];

            // 4. Sparse map preserves holes, dense numeric map stays exact.
            const sparse = [1, , 3];
            const mappedSparse = sparse.map(x => x * 10);
            const sparseOk = [0 in mappedSparse, 1 in mappedSparse, 2 in mappedSparse, mappedSparse[0], mappedSparse[2]];
            const denseMap = [1, 2, 3, 4].filter(x => (x & 1) === 0).map(x => x * 2.5);

            // 5. fill() on fresh array + frozen numeric array rejects writes.
            const filled = new Array(5).fill(9);
            filled[2] = 0;
            Object.freeze(filled);
            let frozeThrew = false;
            try {
                (function() {
                    "use strict";
                    filled[0] = 99;
                })();
            } catch (e) {
                frozeThrew = e instanceof TypeError;
            }

            return JSON.stringify({ i32Bounds, f64Ok, holeCheck, sparseOk, denseMap, filled, frozeThrew });
        })()
        "#,
    );
    assert_eq!(
        out,
        r#"{"i32Bounds":[0,1,-2147483648,2147483647,3],"f64Ok":[7,true,true,true,true,3.5,6],"holeCheck":[false,true,"hello"],"sparseOk":[true,false,true,10,30],"denseMap":[5,10],"filled":[9,9,0,9,9],"frozeThrew":true}"#
    );
}

#[test]
fn global_lex_cells_and_medium_shape_hash_index() {
    let replies = eval_batch(&[
        // 1. Top-level let/const accessed across functions & scripts, plus TDZ & const errors.
        r#"
        const __gConst = { base: 100 };
        let __gLet = 5;
        function readBoth() { return __gConst.base + __gLet; }
        function bumpLet(d) { __gLet = __gLet + d; return __gLet; }
        function tryWriteConst() {
            try { __gConst = 1; return "no-throw"; }
            catch (e) { return e.name; }
        }
        JSON.stringify([readBoth(), bumpLet(7), readBoth(), tryWriteConst()])
        "#,
        // 2. Cross-script reads & writes hitting the same direct global lexical cells.
        r#"
        function crossReadWrite() {
            __gLet = __gLet * 2;
            return __gConst.base + __gLet;
        }
        JSON.stringify([crossReadWrite(), typeof __gLet, typeof __undeclared_var])
        "#,
        // 3. TDZ ReferenceError must still trigger when accessing an uninitialized global lexical.
        r#"
        (function() {
            let tdzErr = "";
            try {
                eval("function f() { return __tdz_x; } f(); let __tdz_x = 1;");
            } catch (e) {
                tdzErr = e.name;
            }
            // 4. Medium shape-mode objects (24 keys, >= SHAPE_HASH_THRESHOLD=8 and < DICT_MODE_THRESHOLD=64)
            //    including lookup, hit/miss, reconfigure, freeze, and delete.
            const o = {};
            for (let i = 0; i < 24; i++) {
                o["k" + i] = i * 3;
            }
            let sum = 0;
            for (let i = 0; i < 24; i++) {
                sum += o["k" + i];
            }
            const miss = o.not_present === undefined;
            Object.defineProperty(o, "k12", { value: 999, writable: false, enumerable: true, configurable: true });
            const afterReconf = o.k12;
            const frozen = Object.freeze({ ...o });
            let frozenThrew = false;
            try {
                (function() { "use strict"; frozen.k15 = 1; })();
            } catch (e) {
                frozenThrew = e instanceof TypeError;
            }
            delete o.k5;
            const afterDelete = [o.k5 === undefined, o.k6, o.k23];
            return JSON.stringify({ tdzErr, sum, miss, afterReconf, frozenK15: frozen.k15, frozenThrew, afterDelete });
        })()
        "#,
    ]);
    assert_eq!(replies[0], r#"[105,12,112,"TypeError"]"#);
    assert_eq!(replies[1], r#"[124,"number","undefined"]"#);
    assert_eq!(
        replies[2],
        r#"{"tdzErr":"ReferenceError","sum":828,"miss":true,"afterReconf":999,"frozenK15":45,"frozenThrew":true,"afterDelete":[true,18,69]}"#
    );
}

#[test]
fn constant_folding_preserves_ieee754_and_ecma262_edge_cases() {
    let out = eval_one(
        r#"
        (function() {
            const negZero = Object.is(-0, -0) && Object.is(-1 * 0, -0) && Object.is(0 / -1, -0);
            const nanOps = [
                Number.isNaN(0 / 0),
                Number.isNaN(1 % 0),
                (0 / 0) === (0 / 0),
                (0 / 0) !== (0 / 0),
                (0 / 0) < 1,
            ];
            const infOps = [1 / 0 === Infinity, -1 / 0 === -Infinity];
            const bitOps = [~0, ~5, -1 >>> 0, 1 << 31, (-1) >> 1, 0xff & 0x0f, 0xf0 | 0x0a, 0xff ^ 0xaa];
            const boolOps = [!0, !1, !null, !false, !true, void 0 === undefined, (2 + 3 * 4) === 14];
            return JSON.stringify({ negZero, nanOps, infOps, bitOps, boolOps });
        })()
        "#,
    );
    assert_eq!(
        out,
        r#"{"negZero":true,"nanOps":[true,true,false,true,false],"infOps":[true,true],"bitOps":[-1,-6,4294967295,-2147483648,-1,15,250,85],"boolOps":[true,false,true,true,false,true,true]}"#
    );
}

#[test]
fn layer_b_optimization_edge_cases() {
    let replies = eval_batch(&[
        r#"
        (function() {
            "use strict";
            // Finding #1a: compound member assign with slot-buffer realloc + GET re-populating shape_loc.
            let a = { x: 10, p1: 1, p2: 2, p3: 3, p4: 4 };
            // Warm up IC + CSE cache.
            for (let i = 0; i < 4; i++) a.x += 1;
            // Grow `a` past inline/heap capacity inside RHS, then read `a.x` to re-populate `shape_loc`.
            a.x += (a.p5 = 5, a.p6 = 6, a.p7 = 7, a.p8 = 8, a.p9 = 9, a.p10 = 10, a.x);
            const reallocOk = a.x === 28 && a.p10 === 10;

            // Finding #1b: compound member assign where RHS freezes `a` then reads `a.x` (must throw TypeError).
            let f = { x: 7, y: 1 };
            for (let i = 0; i < 4; i++) f.x += 1;
            let freezeThrew = false;
            try {
                f.x += (Object.freeze(f), f.x);
            } catch (e) {
                freezeThrew = e instanceof TypeError;
            }
            const freezeOk = freezeThrew && f.x === 11;

            // Finding #1c: compound member assign where RHS deletes `a.x` then reads `a.y`.
            let d = { x: 5, y: 2 };
            for (let i = 0; i < 4; i++) d.x += 1;
            d.x += (delete d.x, d.y);
            const deleteOk = d.x === 11 && Object.prototype.hasOwnProperty.call(d, "x");

            // Finding #2a: `a.x = (a = b, a.x + 10)` must write old_a.x, NOT b.x!
            let o1 = { x: 1 };
            let o2 = { x: 100 };
            let cur = o1;
            // Warm CSE for `cur`
            const warm = cur.x + cur.x;
            cur.x = (cur = o2, cur.x + 10);
            const crossObjOk = warm === 2 && o1.x === 110 && o2.x === 100 && cur === o2;

            // Finding #2b: `a.x = (a = b, 99); a.x` must NOT poison `a`'s CSE cache with `old_a`.
            let p1 = { x: 1 };
            let p2 = { y: 2 };
            let q = p1;
            const w2 = q.x;
            q.x = (q = p2, 99);
            const noPoisonOther = w2 === 1 && p1.x === 99 && q.x === undefined;

            let qNull = { x: 1 };
            const w3 = qNull.x;
            let nullThrew = false;
            qNull.x = (qNull = null, 77);
            try {
                void qNull.x;
            } catch (e) {
                nullThrew = e instanceof TypeError;
            }
            const noPoisonNull = w3 === 1 && nullThrew;

            // Finding #4: Array.prototype.fill must respect non-extensible/sealed sparse arrays and own setters.
            let peThrew = false;
            try {
                const sp = [1, , 3];
                Object.preventExtensions(sp);
                sp.fill(0);
            } catch (e) {
                peThrew = e instanceof TypeError;
            }
            let sealThrew = false;
            try {
                const sp2 = [1, , 3];
                Object.seal(sp2);
                sp2.fill(0);
            } catch (e) {
                sealThrew = e instanceof TypeError;
            }
            let setterHits = [];
            const arrSet = [1, 2, 3];
            Object.defineProperty(arrSet, 1, {
                set(v) { setterHits.push(v); },
                get() { return 99; },
                configurable: true,
            });
            arrSet.fill(42);
            const fillOk = peThrew && sealThrew && setterHits.length === 1 && setterHits[0] === 42 && arrSet[0] === 42 && arrSet[2] === 42;

            // Finding #3: Promise.prototype.then fast fallback roots receiver & callbacks across species GC.
            globalThis.__species_res = null;
            let speciesRan = false;
            const origSpecies = Object.getOwnPropertyDescriptor(Promise, Symbol.species);
            const pr = Promise.resolve(5);
            const child = pr.then(
                (Object.defineProperty(Promise, Symbol.species, {
                    configurable: true,
                    get() {
                        speciesRan = true;
                        // Trigger allocations/GC while `onFul` is only live in `js_rt_promise_then_fast`.
                        const junk = [];
                        for (let i = 0; i < 4000; i++) junk.push({ i });
                        return Promise;
                    },
                }), (v) => { globalThis.__species_res = v * 10; return v * 10; })
            );
            Object.defineProperty(Promise, Symbol.species, origSpecies);

            return JSON.stringify({
                reallocOk,
                freezeOk,
                deleteOk,
                crossObjOk,
                noPoisonOther,
                noPoisonNull,
                fillOk,
                speciesRan,
                childIsPromise: child instanceof Promise,
            });
        })()
        "#,
        "String(globalThis.__species_res)",
    ]);
    assert_eq!(
        replies[0],
        r#"{"reallocOk":true,"freezeOk":true,"deleteOk":true,"crossObjOk":true,"noPoisonOther":true,"noPoisonNull":true,"fillOk":true,"speciesRan":true,"childIsPromise":true}"#
    );
    assert_eq!(replies[1], "50");
}

#[test]
fn eval_self_deleting_getter_survives_gc_on_fast_call_value() {
    let out = eval_one(
        r#"
        (function() {
            // Warm the outer script past the intra-script Tier-2 threshold (262,144 calls)
            // so `unoptimized_scripts` drops to 0 (`fast_call_disabled == 0`).
            function spin(x) { return (x + 1) | 0; }
            let acc = 0;
            for (let i = 0; i < 270000; i++) acc = spin(acc);

            const results = [];
            for (let round = 0; round < 5; round++) {
                // Eval a strict script with a hot warmup fn + a lazy self-deleting getter.
                // After `warm()` promotes this eval script to Tier-2, `fast_call_disabled`
                // returns to 0, so `holder.x` takes `Runtime::call_value`'s `call_compiled_fast`
                // path. Inside `get x()`, deleting `this.x` drops the last reference to the
                // script; the subsequent GC MUST NOT unload the running script!
                const holder = eval(`
                    "use strict";
                    ({
                        warm(x) { return (x + 1) | 0; },
                        get x() {
                            delete this.x;
                            for (let i = 0; i < 20000; i++) ({ a: i, b: "s" + i });
                            const box = { v: "alive_literal_" + ${round} };
                            return box.v + ":ok";
                        }
                    })
                `);
                for (let j = 0; j < 6; j++) holder.warm(j);
                delete holder.warm;
                results.push(holder.x);
            }
            return results.join("|");
        })()
        "#,
    );
    assert_eq!(
        out,
        "alive_literal_0:ok|alive_literal_1:ok|alive_literal_2:ok|alive_literal_3:ok|alive_literal_4:ok"
    );
}

#[test]
fn array_map_gc_accounting_bounded_across_widening() {
    let out = eval_one(
        r#"
        (function() {
            const f = x => x + 0.5;
            let a = new Array(20000).fill(0);
            for (let i = 0; i < 400; i++) {
                a = a.map(f);
            }
            return a.length + ":" + a[0] + ":" + a[19999];
        })()
        "#,
    );
    assert_eq!(out, "20000:200:200");
}

#[test]
fn nested_then_and_map_set_compile_linearly() {
    // 16 nested `.then(() => ...)` levels would compile 2^16 = 65536 times if
    // `emit_promise_then_fast_val` duplicated its argument expressions.
    let mut nested = String::from("Promise.resolve(v + 1)");
    for _ in 0..16 {
        nested = format!("Promise.resolve(v).then(v => {nested})");
    }
    let src = format!(
        r#"
        (function() {{
            globalThis.__nest_out = null;
            const v = 0;
            {nested}.then(res => {{ globalThis.__nest_out = res; }});
            // Also verify 16 nested Map.set calls + exact arg eval order on non-Promise thenable.
            const m = new Map();
            let k = 0;
            const r = m.set(1, m.set(2, m.set(3, m.set(4, m.set(5, m.set(6,
                      m.set(7, m.set(8, m.set(9, m.set(10, m.set(11, m.set(12,
                      m.set(13, m.set(14, m.set(15, m.set(16, 42)))))))))))))))) === m;
            let evalCount = 0;
            const thenable = {{
                then(a) {{ return "argc:" + arguments.length + ":" + a(); }}
            }};
            const tRes = thenable.then((evalCount++, () => "ok"));
            return JSON.stringify({{ mapOk: r && m.size === 16, evalCount, tRes }});
        }})()
        "#
    );
    let replies = eval_batch(&[&src, "String(globalThis.__nest_out)"]);
    assert_eq!(
        replies[0],
        r#"{"mapOk":true,"evalCount":1,"tRes":"argc:1:ok"}"#
    );
    assert_eq!(replies[1], "1");
}

#[test]
fn lazy_per_function_compilation_forced_all_semantics_and_edge_cases() {
    let replies = common::eval_js_frames(&[
        shoken::abi::session::frame_header(shoken::abi::session::REQ_LAZY_FORCE).to_vec(),
        // 1. Closures, sibling reuse, mutation, nested 3-deep lazy functions,
        //    named function expression recursion, arrow lexical `this`/`arguments`.
        br#"(() => {
            let shared = 10;
            function makeAdder(base) {
                const delta = base + shared;
                function mid(step) {
                    const m = delta + step;
                    function leaf(k) {
                        shared += k;
                        return m + k + shared;
                    }
                    return leaf;
                }
                return mid;
            }
            const f1 = makeAdder(5)(2);
            const f2 = makeAdder(3)(1);
            const r1 = f1(1); // shared: 11, m: 17 => 29
            const r2 = f2(2); // delta: 3+10=13, m: 14, shared: 13 => 29
            const fact = function rec(n) {
                if (n <= 1) { return 1; }
                return n * rec(n - 1);
            };
            const obj = {
                v: 7,
                getThisAndArgs(a, b) {
                    const arrow = () => { return this.v + arguments[0] + arguments[1]; };
                    return arrow();
                },
                get doubled() { return this.v * 2; },
            };
            return JSON.stringify({
                r1, r2, shared,
                fact5: fact(5),
                arrowRes: obj.getThisAndArgs(3, 4),
                getterRes: obj.doubled,
            });
        })()"#
            .to_vec(),
        // 2. Constructors, `new.target`, class methods, `super`, `#private`,
        //    direct `eval`, generators, dense `Array.prototype.map`, and early syntax errors.
        br#"(() => {
            function Box(x) {
                this.x = x;
                this.nt = new.target === Box;
            }
            const b = new Box(9);

            class Base {
                greet(n) { return "hi:" + n; }
            }
            class Sub extends Base {
                #secret = 40;
                compute(n) { return this.#secret + n + ":" + super.greet(n); }
            }
            const sub = new Sub();

            function withEval(v) {
                const local = v + 1;
                return eval("local * 3");
            }

            function* countUp(limit) {
                for (let i = 1; i <= limit; i++) {
                    yield i * i;
                }
            }
            const genVals = [];
            for (const x of countUp(4)) genVals.push(x);

            function mapper(x) {
                const t = x * 2;
                return t + 1;
            }
            const mapped = [1, 2, 3, 4].map(mapper);

            let threwSyntax = false;
            try {
                eval("function neverCalled() { let dup = 1; let dup = 2; }");
            } catch (e) {
                threwSyntax = e instanceof SyntaxError;
            }

            return JSON.stringify({
                box: [b.x, b.nt],
                sub: sub.compute(2),
                ev: withEval(5),
                genVals,
                mapped,
                threwSyntax,
            });
        })()"#
            .to_vec(),
        // 3. Async lazy function + microtask drain.
        br#"(() => {
            async function asyncAdd(a, b) {
                const x = await Promise.resolve(a + 10);
                return x + b;
            }
            globalThis.__lazy_async = 0;
            asyncAdd(5, 7).then((v) => { globalThis.__lazy_async = v; });
            return "scheduled";
        })()"#
            .to_vec(),
        b"String(globalThis.__lazy_async)".to_vec(),
        // 4. ES module with lazy exported function reading live binding + `import.meta`.
        common::encode_register_module(
            "/lazy_dep.mjs",
            "export let counter = 1;\nexport function bump(n) { counter += n; return counter; }\n",
        ),
        common::encode_register_module(
            "/lazy_main.mjs",
            "import { counter, bump } from '/lazy_dep.mjs';\nexport function readState(k) {\n  const after = bump(k);\n  return after * 10 + counter + (import.meta.url.endsWith('lazy_main.mjs') ? 1 : 0);\n}\nglobalThis.__lazy_mod = readState(4);\n",
        ),
        common::encode_run_module("/lazy_main.mjs"),
        b"String(globalThis.__lazy_mod)".to_vec(),
        // 5. Repeated calls across heavy GC churn keep nested lazy children alive.
        br#"(() => {
            function outer(x) {
                function inner(y) { return y * 3 + x; }
                return inner(x + 1);
            }
            let sum = 0;
            for (let i = 0; i < 4000; i++) {
                const junk = { a: i, b: i + 1, c: [i, i + 2] };
                sum += outer(junk.a & 7);
            }
            return String(sum);
        })()"#
            .to_vec(),
    ]);
    assert_eq!(replies[0], "ok");
    assert_eq!(
        replies[1],
        r#"{"r1":29,"r2":29,"shared":13,"fact5":120,"arrowRes":14,"getterRes":14}"#
    );
    assert_eq!(
        replies[2],
        r#"{"box":[9,true],"sub":"42:hi:2","ev":18,"genVals":[1,4,9,16],"mapped":[3,5,7,9],"threwSyntax":true}"#
    );
    assert_eq!(replies[3], "scheduled");
    assert_eq!(replies[4], "22");
    assert_eq!(replies[8], "56");
    assert_eq!(replies[9], "68000");
}

#[test]
fn unified_ir_repr_parity_fallbacks_and_suspendable_expressions() {
    let replies = eval_batch(&[
        // 1. Mutated Math.* fallback across Float64, JsVal, Slot, and Discard reprs
        //    (exercises emit_ir_math_unary cold path without self-recursion).
        r#"(() => {
            const origSqrt = Math.sqrt;
            let calls = 0;
            Math.sqrt = function(x) { calls++; return x * 10; };
            try {
                let acc = 0.5;
                acc += Math.sqrt(9);            // Float64 repr (unboxed f64 local)
                const arr = [Math.sqrt(3)];     // Slot repr (array elem)
                const v = Math.sqrt(2);         // JsVal repr
                Math.sqrt(1);                   // Discard repr
                const cond = Math.sqrt(0) ? 1 : 0; // BoolI32 repr
                return JSON.stringify([acc, arr[0], v, cond, calls]);
            } finally {
                Math.sqrt = origSqrt;
            }
        })()"#,
        // 2. Direct fast-reg call fallback under `fast_call_disabled != 0` (via eval)
        //    across Slot, JsVal, BoolI32, and Discard reprs (zero self-recursion).
        r#"eval(`(() => {
            let log = 0;
            function bump(a, b) { log += a; return a + b; }
            const slotVal = [bump(1, 2)][0];
            const jsVal = bump(3, 4);
            const condVal = bump(0, 0) ? "t" : "f";
            bump(5, 6);
            return JSON.stringify([slotVal, jsVal, condVal, log]);
        })()`)"#,
        // 3. `typeof` undeclared vs declared TDZ, `delete`, ES6 NamedEvaluation,
        //    logical assignment short-circuit on `const`, optional chaining `this`,
        //    and `super()` + fields + `super.m()` + tagged template on `super`.
        r#"(() => {
            // typeof undeclared across Slot, JsVal, BoolI32, Discard
            const tSlot = [typeof __never_declared_ir_sym][0];
            const tVal = typeof __never_declared_ir_sym;
            const tCond = (typeof __never_declared_ir_sym) ? true : false;
            typeof __never_declared_ir_sym;
            let tdzThrew = false;
            try {
                (() => {
                    const _ = typeof tdzLocal;
                    let tdzLocal = 1;
                    return _;
                })();
            } catch (e) {
                tdzThrew = e instanceof ReferenceError;
            }

            // delete across member, computed, non-member expr, and ident
            const delObj = { a: 1, b: 2 };
            let sideDel = 0;
            const d1 = delete delObj.a;
            const d2 = [delete delObj["b"]][0];
            const d3 = delete (sideDel++, 123);
            const d4 = delete delObj ? true : false;

            // ES6 NamedEvaluation in discarded statement and value-producing positions
            let fnStmt, fnExpr, clsStmt;
            fnStmt = () => 1;
            const fnExprRes = (fnExpr = function() { return 2; });
            clsStmt = class {};

            // Logical assignment short-circuit on `const` must not eval RHS or throw
            let logSide = 0;
            const c1 = 1;
            const c0 = 0;
            c1 ||= (logSide++, 9);
            c1 ??= (logSide++, 9);
            c0 &&= (logSide++, 9);

            // Optional chaining `this` binding and short-circuiting
            let optSide = 0;
            const nil = null;
            const opt1 = nil?.[optSide++];
            const opt2 = nil?.m(optSide++);
            const rec = { v: 41, inc(d) { return this.v + d; } };
            const opt3 = rec?.inc(1);
            const opt4 = rec.inc?.(2);

            // super() + derived fields + super.m() + tagged template on super
            class Base {
                constructor(x) { this.base = x; }
                fmt(v) { return "B:" + this.base + ":" + v; }
                tag(s, v) { return s[0] + this.base + "/" + v + s[1]; }
            }
            class Sub extends Base {
                #p = 7;
                inst = 10;
                constructor(x) {
                    super(x);
                    this.after = this.inst + this.#p;
                }
                run() {
                    return super.fmt(this.after) + "|" + super.tag`[${this.#p}]`;
                }
            }
            const subOut = new Sub(5).run();

            return JSON.stringify({
                typeofRes: [tSlot, tVal, tCond, tdzThrew],
                delRes: [d1, d2, d3, d4, sideDel, "a" in delObj, "b" in delObj],
                names: [fnStmt.name, fnExpr.name, fnExprRes.name, clsStmt.name],
                constLog: [c1, c0, logSide],
                opt: [opt1 === undefined, opt2 === undefined, optSide, opt3, opt4],
                subOut,
            });
        })()"#,
        // 4. Suspendable generator `yield` inside binary, logical, conditional,
        //    optional member/call, sequence, computed member, and logical assign.
        r#"(() => {
            function* gen() {
                const a = (yield "b1") + (yield "b2");
                const b = (yield "l1") && (yield "l2");
                const c = (yield "n1") ?? (yield "n2");
                const d = (yield "t1") ? (yield "c1") : (yield "a1");
                const obj = { k: 10, m(v) { return this.k + v; } };
                const e = obj[(yield "k1")] + (yield "o1")?.m(yield "o2");
                let x = null;
                x ??= (yield "la1");
                const seq = ((yield "s1"), (yield "s2"));
                return [a, b, c, d, e, x, seq];
            }
            const it = gen();
            const feed = [undefined, 10, 20, true, 7, null, 99, false, "alt", "k", { k: 3, m(v) { return this.k + v; } }, 4, 55, "ignored", "last"];
            let step = it.next();
            const yielded = [];
            let i = 1;
            while (!step.done) {
                yielded.push(step.value);
                step = it.next(feed[i++]);
            }
            return JSON.stringify({ yielded, ret: step.value });
        })()"#,
        // 5. Async `await` inside binary, nullish, conditional, and optional chaining.
        r#"(() => {
            globalThis.__ir_async_out = null;
            async function run() {
                const sum = (await Promise.resolve(12)) + (await Promise.resolve(30));
                const nul = (await Promise.resolve(null)) ?? (await Promise.resolve("ok"));
                const cond = (await Promise.resolve(true)) ? (await Promise.resolve(9)) : 0;
                const opt = (await Promise.resolve(undefined))?.foo;
                globalThis.__ir_async_out = JSON.stringify([sum, nul, cond, opt === undefined]);
            }
            run();
            return "started";
        })()"#,
        "String(globalThis.__ir_async_out)",
    ]);

    assert_eq!(replies[0], "[90.5,30,20,0,5]");
    assert_eq!(replies[1], r#"[3,7,"f",9]"#);
    assert_eq!(
        replies[2],
        r#"{"typeofRes":["undefined","undefined",true,true],"delRes":[true,true,true,false,1,false,false],"names":["fnStmt","fnExpr","fnExpr","clsStmt"],"constLog":[1,0,0],"opt":[true,true,0,42,43],"subOut":"B:5:17|[5/7]"}"#
    );
    assert_eq!(
        replies[3],
        r#"{"yielded":["b1","b2","l1","l2","n1","n2","t1","a1","k1","o1","o2","la1","s1","s2"],"ret":[30,7,99,"alt",17,55,"last"]}"#
    );
    assert_eq!(replies[4], "started");
    assert_eq!(replies[5], r#"[42,"ok",9,true]"#);
}

#[test]
fn compiler_depth_frames_and_calls() {
    // 1. Nested direct calls, JSX-shaped calls, arithmetic-interleaved calls,
    //    and nested Math.sqrt (all previously blew up 2^n and trapped at ~15).
    let mut direct = String::from("0");
    let mut arith = String::from("0");
    let mut math = String::from("16");
    for _ in 0..24 {
        direct = format!("f({direct})");
        arith = format!("f(1 + {arith})");
        math = format!("Math.sqrt({math})");
    }
    let mut jsx = String::from("0");
    for _ in 0..20 {
        jsx = format!("h(\"div\", {{c: {jsx}}})");
    }
    let nested_src = format!(
        r#"(() => {{
            function f(x) {{ return x + 1; }}
            function h(t, p) {{ return {{ t, c: p.c }}; }}
            let n = {jsx}, depth = 0;
            while (typeof n === "object") {{ depth++; n = n.c; }}
            const origSqrt = Math.sqrt;
            // ECMA-262 order: Math.sqrt is resolved before evaluating its argument.
            const orderVal = Math.sqrt((Math.sqrt = (s) => typeof s === "string" ? s.length : 99, 4));
            const patchedStr = Math.sqrt("hello");
            const patchedNum = Math.sqrt(4);
            Math.sqrt = origSqrt;
            // Also exercise slow arm under `new` (fast_call_disabled != 0).
            let side = 0;
            function g(a) {{ return a + 10; }}
            function Ctor() {{
                this.v = g(g((side++, 5)));
            }}
            const inst = new Ctor();
            return JSON.stringify([
                {direct},
                {arith},
                depth,
                {math} > 1 && {math} < 1.0001,
                orderVal,
                patchedStr,
                patchedNum,
                inst.v,
                side,
            ]);
        }})()"#
    );

    // 2. Suspendable async frame depth with 60 `s = s + c * 2 - c;` statements
    //    (must reach >= 35 depth, matching pre-IR baseline) + 30-case generator switch.
    let mut async_body = String::from("let s = 0;");
    for _ in 0..60 {
        async_body.push_str("s = s + c * 2 - c;");
    }
    async_body.push_str("return n > 0 ? await f(n - 1) : s;");
    let mut sw_cases = String::new();
    for k in 0..30 {
        sw_cases.push_str(&format!("case {k}: yield {k}; break;"));
    }
    let async_src = format!(
        r#"(() => {{
            globalThis.__async_depth_out = null;
            let c = 3;
            async function f(n) {{ {async_body} }}
            function* g(x) {{ switch (x) {{ {sw_cases} }} }}
            f(34).then(
                v => {{ globalThis.__async_depth_out = JSON.stringify([v, [...g(17)][0]]); }},
                e => {{ globalThis.__async_depth_out = "ERR:" + e.message; }}
            );
            return "started";
        }})()"#
    );

    // 3. Long flat expression chains on wasm32:
    //    - 1,000-call fluent method chain `b.b(1).b(1)...`
    //    - 300-link Map.set, Set.add, String.slice, 4-arg, spread, a[0][0],
    //      optional ?., curried f()(), and async method chains
    //    - 2,000-term logical chain `b===2 || b===2 || ...`
    //    - 2,000-term arithmetic chain `0+b+b+...`
    //    - 1,000-pair string concat chain `""+b+"x"+...`
    //    - 1,000-link named member chain `a.p.p.p...`
    //    - Catchable RangeError on 200-deep non-flattened `x|0|0|...` (no trap!).
    let mut fluent = String::from("b");
    for _ in 0..1000 {
        fluent.push_str(".b(1)");
    }
    let mut map_set = String::from("new Map()");
    let mut wide_chain = String::from("b");
    let mut elem_chain = String::from("arr");
    let mut opt_chain = String::from("a");
    let mut curried = String::from("f");
    let mut async_chain = String::from("b");
    for i in 0..300 {
        map_set.push_str(&format!(".set({i},{i})"));
        wide_chain.push_str(".w(1,2,3,4)");
        elem_chain.push_str("[0]");
        opt_chain.push_str("?.p");
        curried.push_str("()");
        async_chain.push_str(".b(1)");
    }
    let mut logic = String::from("b===2");
    for _ in 1..2000 {
        logic.push_str("||b===2");
    }
    let mut add = String::from("0");
    for _ in 0..2000 {
        add.push_str("+b");
    }
    let mut str_cat = String::from("\"\"");
    for _ in 0..1000 {
        str_cat.push_str("+b+\"x\"");
    }
    let mut prop_chain = String::from("a");
    for _ in 0..1000 {
        prop_chain.push_str(".p");
    }
    let mut deep_bit = String::from("n");
    for _ in 0..200 {
        deep_bit.push_str("|0");
    }
    let chains_src = format!(
        r#"(() => {{
            let hits = 0, wideHits = 0, curriedHits = 0;
            const b = {{
                b(n) {{ hits += n; return this; }},
                w(a, x, c, d) {{ wideHits += a + x + c + d; return this; }}
            }};
            const f1 = {fluent} === b;
            const mSize = ({map_set}).size;
            const wOk = {wide_chain} === b && wideHits === 3000;
            const arr = [];
            arr[0] = arr;
            const eOk = {elem_chain} === arr;
            const l1 = ((b) => {logic})(0);
            const l2 = ((b) => {logic})(2);
            const a1 = ((b) => {add})(1);
            const s1 = ((b) => {str_cat})("a").length;
            const a = {{}};
            a.p = a;
            const p1 = {prop_chain} === a;
            const o1 = {opt_chain} === a;
            const f = () => {{ curriedHits++; return f; }};
            const cOk = {curried} === f && curriedHits === 300;
            globalThis.__async_chain_ok = false;
            (async () => {{ globalThis.__async_chain_ok = ({async_chain} === b); }})();
            let caught = "none";
            try {{
                new Function("let n = 0; return {deep_bit};");
            }} catch (e) {{
                caught = e.name;
            }}
            return JSON.stringify([f1, hits, mSize, wOk, eOk, l1, l2, a1, s1, p1, o1, cOk, caught]);
        }})()"#
    );

    let replies = eval_batch(&[
        &nested_src,
        &async_src,
        "String(globalThis.__async_depth_out)",
        &chains_src,
        "String(globalThis.__async_chain_ok)",
    ]);
    assert_eq!(replies[0], "[24,48,20,true,2,5,99,25,1]");
    assert_eq!(replies[1], "started");
    assert_eq!(replies[2], "[180,17]");
    assert_eq!(
        replies[3],
        r#"[true,1300,300,true,true,false,true,2000,2000,true,true,true,"RangeError"]"#
    );
    assert_eq!(replies[4], "true");
}

#[test]
fn generational_gc_compiled_write_barriers_survive_minor_collections() {
    // Exercises every compiled WASM inline write-barrier site (monomorphic IC SET,
    // polymorphic IC SET, PropCSE direct slot SET, boxed Array.push & index SET,
    // and hop-0 closure JsEnv SET) storing freshly-allocated young objects/strings
    // into tenured containers across multiple minor nursery collections.
    let script = r#"(() => {
        function churn() {
            for (let i = 0; i < 9000; i++) {
                const a = { k: i };
                const b = { a };
                a.b = b;
            }
        }
        // 1. Allocate long-lived containers and tenure them with a nursery churn.
        const mono = { v: null };
        const polyArr = [{ v: null, a: 1 }, { a: 1, v: null }, { b: 2, v: null }];
        const boxedArr = [{ init: 0 }];
        boxedArr.push({ init: 1 });
        let captured = null;
        const setCap = (x) => { captured = x; };
        const getCap = () => captured;
        churn();

        // 2. Store young objects/strings into tenured containers via compiled fast paths:
        //    - PropCSE loop SET
        for (let i = 0; i < 4; i++) {
            mono.v = { tag: "mono-" + i };
        }
        //    - Polymorphic IC SET
        for (let i = 0; i < polyArr.length; i++) {
            polyArr[i].v = { tag: "poly-" + i };
        }
        //    - Boxed Array index SET and inline push
        boxedArr[0] = { tag: "arr-idx" };
        boxedArr.push({ tag: "arr-push" });
        //    - Hop-0 closure JsEnv SET
        setCap({ tag: "env-cap" });

        // 3. Trigger multiple minor nursery collections to reclaim dead young slots
        //    and verify every tenured->young reference survived intact.
        churn();
        churn();

        return JSON.stringify([
            mono.v.tag,
            polyArr[0].v.tag,
            polyArr[1].v.tag,
            polyArr[2].v.tag,
            boxedArr[0].tag,
            boxedArr[boxedArr.length - 1].tag,
            getCap().tag,
        ]);
    })()"#;
    let reply = eval_batch(&[script]);
    assert_eq!(
        reply[0],
        r#"["mono-3","poly-0","poly-1","poly-2","arr-idx","arr-push","env-cap"]"#
    );
}

#[test]
fn tier0_bytecode_eval_and_lazy_hotness_tierup_preserve_semantics() {
    let replies = common::eval_js_frames(&[
        shoken::abi::session::frame_header(shoken::abi::session::REQ_LAZY_FORCE).to_vec(),
        // 1. Cold Tier-0 direct eval + lazy function that runs cold in Tier-0 then
        //    promotes to compiled WASM across repeated calls, preserving closure state,
        //    constructor instances, and `this` binding identically.
        br#"(() => {
            let shared = 10;
            function acc(delta) {
                shared += delta;
                return shared;
            }
            function Pair(x, y) {
                this.x = x;
                this.y = y;
            }
            const cold1 = acc(1);
            const cold2 = acc(2);
            let sum = 0;
            for (let i = 0; i < 32; i++) {
                sum += acc(1);
            }
            const pCold = new Pair(3, 4);
            let pLast = null;
            for (let i = 0; i < 20; i++) {
                pLast = new Pair(i, i + 1);
            }
            let evalSum = 0;
            for (let i = 0; i < 10; i++) {
                evalSum += eval(i + " + shared");
            }
            return JSON.stringify([cold1, cold2, shared, sum, pCold.x + pCold.y, pLast.x + pLast.y, evalSum]);
        })()"#
            .to_vec(),
    ]);
    assert_eq!(replies[0], "ok");
    // shared starts 10 -> +1=11 (cold1), +2=13 (cold2), then 32 calls: 14..45 (sum=944),
    // final shared=45; evalSum = sum_{i=0..9}(i + 45) = 45 + 450 = 495.
    assert_eq!(replies[1], "[11,13,45,944,7,39,495]");
}

#[test]
fn polymorphic_ic_getters_setters_and_compound_barriers() {
    let script = r#"(() => {
        // 1. Polymorphic prototype getters: mix stateless getter, closure-capturing
        //    getter that triggers minor GC mid-call, and throwing getter across shapes.
        let bias = 7;
        const pStateless = { get v() { return this.x * 2; } };
        const pClosure = {
            get v() {
                let trash = [];
                for (let k = 0; k < 200; k++) trash.push({ k });
                return this.x + bias + trash.length - 200;
            }
        };
        const pThrow = { get v() { throw new RangeError("getter-boom"); } };
        const o1 = Object.create(pStateless); o1.x = 5;
        const o2 = Object.create(pClosure);   o2.x = 11; o2.a = 1;
        const o3 = { v: 100, b: 2 };
        const o4 = { c: 3, v: 200 };
        const o5 = Object.create(pThrow);     o5.d = 4;

        function readV(arr) {
            let s = 0;
            for (let i = 0; i < arr.length; i++) s += arr[i].v;
            return s;
        }
        const mix = [o1, o2, o3, o4];
        let getterSum = 0;
        for (let r = 0; r < 10; r++) getterSum += readV(mix);
        let caughtGetter = false;
        try { readV([o5]); } catch (e) { caughtGetter = e instanceof RangeError; }

        // 2. Polymorphic SET across 4 shapes + megamorphic 5th + strict frozen throw.
        const targets = [
            { z: 0 },
            { a: 1, z: 0 },
            { b: 2, z: 0 },
            { c: 3, z: 0 },
            { d: 4, z: 0 },
        ];
        function writeZ(list, val) {
            "use strict";
            for (let i = 0; i < list.length; i++) list[i].z = val + i;
        }
        writeZ(targets, 10);
        writeZ(targets, 20);
        let caughtFrozen = false;
        try { writeZ([Object.freeze({ e: 5, z: 0 })], 1); } catch (e) { caughtFrozen = e instanceof TypeError; }

        // 3. Compound `+=` on an old-gen object with both numeric and string-concat
        //    values must preserve young string pointers across minor GC.
        const box = { n: 1.5, s: "ok" };
        for (let i = 0; i < 4000; i++) { let _ = { i }; } // promote `box` to old gen
        for (let i = 0; i < 4; i++) {
            box.n += 2.5;
            box.n -= 0.5;
            box.s += 1.5;
        }
        for (let i = 0; i < 4000; i++) { let _ = { i }; } // minor GC after stores

        return JSON.stringify([
            getterSum,
            caughtGetter,
            targets.map(t => t.z),
            caughtFrozen,
            box.n,
            box.s,
        ]);
    })()"#;
    let reply = eval_batch(&[script]);
    assert_eq!(
        reply[0],
        r#"[3280,true,[20,21,22,23,24],true,9.5,"ok1.51.51.51.5"]"#
    );
}

#[test]
fn stateless_closures_outlined_slow_paths_and_fused_env_compound_assign() {
    let script = r#"(() => {
        // 1. Class methods/getters that do not capture outer bindings vs sibling
        //    methods that DO capture outer bindings and super/private fields.
        let outerOffset = 100;
        class Base {
            constructor(v) { this.v = v; }
            get pureVal() { return this.v + 1; }
            pureStep(k) { return this.pureVal + k; }
            get capVal() { return this.v + outerOffset; }
        }
        class Sub extends Base {
            #secret = 5;
            readAll(k) { return super.pureStep(k) + this.#secret + this.capVal; }
        }
        const sub = new Sub(10);
        let classSum = 0;
        for (let i = 0; i < 20; i++) classSum += sub.readAll(i);

        // 2. Fused hop-0 JsEnv compound assign for both numeric and old->young
        //    string concatenation (verifying write barrier across minor GC).
        function makeAcc() {
            let n = 0;
            let s = "h";
            return {
                addNum(x) { n += x; return n; },
                addStr(x) { s += x; return s; },
                read() { return [n, s]; },
            };
        }
        const acc = makeAcc();
        for (let i = 0; i < 4000; i++) { let _ = { i }; } // promote env to old gen
        for (let i = 1; i <= 5; i++) {
            acc.addNum(i);
            acc.addStr(String(i));
        }
        for (let i = 0; i < 4000; i++) { let _ = { i }; } // minor GC after writes

        // 3. Outlined slow paths ($__to_f64_slow, $__binop_slow, $__get_elem_slow,
        //    $__set_elem_slow): object valueOf, string concat, proxy/getter throws.
        let conv = ({ valueOf() { return 3.5; } }) - ({ valueOf() { return 1.25; } });
        let symThrow = false;
        try { const _ = Symbol("x") - 1; } catch (e) { symThrow = e instanceof TypeError; }
        let getThrow = false;
        const pGet = new Proxy({}, { get() { throw new RangeError("get-boom"); } });
        try { const _ = pGet[0]; } catch (e) { getThrow = e instanceof RangeError; }
        let setThrow = false;
        const pSet = new Proxy({}, { set() { throw new RangeError("set-boom"); } });
        try { pSet[0] = 1; } catch (e) { setThrow = e instanceof RangeError; }

        return JSON.stringify([classSum, acc.read(), conv, symThrow, getThrow, setThrow]);
    })()"#;
    let reply = eval_batch(&[script]);
    // Per iter i in 0..20: pureStep(i)=11+i, #secret=5, capVal=110 => 126+i; sum = 20*126 + 190 = 2710.
    assert_eq!(reply[0], r#"[2710,[15,"h12345"],2.25,true,true,true]"#);
}
