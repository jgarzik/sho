//! End-to-end compliance tests for the compiled JS-to-WASM engine (`wasm/js`)
//! running natively on `shoken`'s x86-64-v3 microkernel via capability-gated
//! dynamic WebAssembly loading (`sho.ring_enter`).

mod common;

use std::sync::Arc;

use common::{eval_js_batch as eval_batch, eval_js_one as eval_one, js_domain_spec};
use shoken::{CapTable, InstanceConfig, Kernel, Val};

fn js_wasm_module() -> Arc<shoken::Module> {
    common::js_module()
}

#[test]
fn es_primitives_coercion_equality_and_operators() {
    let replies = eval_batch(&[
        "JSON.stringify([undefined, null, true, false, 42, 3.5, -0, 1/0, -1/0, 0/0])",
        "JSON.stringify([typeof undefined, typeof null, typeof true, typeof 123, typeof 'a', typeof [], typeof {}, typeof (() => 1), typeof parseInt, typeof neverDeclared])",
        "JSON.stringify([!undefined, !null, !false, !0, !-0, !(0/0), !'', !'0', !'false', ![], !{}])",
        "JSON.stringify([+null, +undefined, +true, +false, +' 42 ', +'', 'a' + 1 + 2, 1 + 2 + 'a'])",
        "const a = {}; const f = () => 1; JSON.stringify([undefined === undefined, null === null, null === undefined, 0 === -0, (0/0) === (0/0), (0/0) !== (0/0), '5' === 5, true === 1, a === a, ({}) === ({}), f === f])",
        "JSON.stringify([null == undefined, undefined == null, null == false, false == null, undefined == false, null == 0, 0 == null, null == '', '5' == 5, '' == 0, true == 1, false == 0, true == '1', false == '0', (0/0) == (0/0), (0/0) != (0/0)])",
        "JSON.stringify([2 + 3 * 4, (2 + 3) * 4, 17 % 5, -17 % 5, 2 ** 10, (5 & 3), (5 | 2), (5 ^ 3), (~5), (1 << 4), (-16 >> 2), (-1 >>> 0)])",
        "const n = null; const u = undefined; JSON.stringify([n ?? 'fb', u ?? 'fb', 0 ?? 'fb', '' ?? 'fb', false ?? 'fb', n?.foo, ({a:{b:7}})?.a?.b, n?.()])",
    ]);

    assert_eq!(replies[0], "[null,null,true,false,42,3.5,0,null,null,null]");
    assert_eq!(
        replies[1],
        r#"["undefined","object","boolean","number","string","object","object","function","function","undefined"]"#
    );
    assert_eq!(
        replies[2],
        "[true,true,true,true,true,true,true,false,false,false,false]"
    );
    assert_eq!(replies[3], r#"[0,null,1,0,42,0,"a12","3a"]"#);
    assert_eq!(
        replies[4],
        "[true,true,false,true,false,true,false,false,true,false,true]"
    );
    assert_eq!(
        replies[5],
        "[true,true,false,false,false,false,false,false,true,true,true,true,true,true,false,true]"
    );
    assert_eq!(replies[6], "[14,20,2,-2,1024,1,7,6,-6,16,-4,4294967295]");
    assert_eq!(replies[7], r#"["fb","fb",0,"",false,null,7,null]"#);
}

#[test]
fn es_prototypes_descriptors_accessors_and_freeze() {
    let out = eval_one(
        r#"
        const base = { kind: "base", greet() { return "hi:" + this.name; } };
        const child = Object.create(base);
        child.name = "sho";

        let backing = 10;
        Object.defineProperty(child, "val", {
            get() { return backing * 2; },
            set(v) { backing = v; },
            enumerable: true,
            configurable: true
        });
        const v1 = child.val;
        child.val = 21;
        const v2 = child.val;

        const frozen = Object.freeze({ x: 1 });
        let frozeThrow = false;
        (function() {
            "use strict";
            try { frozen.x = 2; } catch (e) { frozeThrow = e instanceof TypeError; }
        })();

        const d = Object.getOwnPropertyDescriptor(child, "name");
        const lit = {
            _n: 5,
            get n() { return this._n; },
            set n(v) { this._n = v + 1; }
        };
        lit.n = 9;

        JSON.stringify([
            child.kind,
            child.greet(),
            Object.getPrototypeOf(child) === base,
            "kind" in child,
            child.hasOwnProperty("kind"),
            child.hasOwnProperty("name"),
            v1,
            v2,
            frozen.x,
            frozeThrow,
            Object.isFrozen(frozen),
            d.value,
            d.writable,
            lit.n
        ]);
        "#,
    );
    assert_eq!(
        out,
        r#"["base","hi:sho",true,true,false,true,20,42,1,true,true,"sho",true,10]"#
    );
}

#[test]
fn es_classes_inheritance_super_this_call_apply_bind() {
    let out = eval_one(
        r#"
        class Animal {
            constructor(name) {
                this.name = name;
            }
            speak() {
                return this.name + " makes a noise";
            }
            static species() {
                return "fauna";
            }
        }
        class Dog extends Animal {
            constructor(name, breed) {
                super(name);
                this.breed = breed;
            }
            speak() {
                return super.speak() + " (woof)";
            }
            get label() {
                return `${this.name}:${this.breed}`;
            }
        }
        const dog = new Dog("Rex", "Lab");

        function add(a, b) { return this.base + a + b; }
        const ctx = { base: 100 };
        const bound = add.bind(ctx, 20);

        // Lexical `this` in arrow functions
        const counter = {
            n: 5,
            makeArrow() {
                return (d) => this.n + d;
            }
        };
        const fnArrow = counter.makeArrow();

        JSON.stringify([
            dog instanceof Dog,
            dog instanceof Animal,
            dog instanceof Object,
            dog.speak(),
            dog.label,
            Dog.species(),
            add.call(ctx, 1, 2),
            add.apply(ctx, [3, 4]),
            bound(5),
            fnArrow(7)
        ]);
        "#,
    );
    assert_eq!(
        out,
        r#"[true,true,true,"Rex makes a noise (woof)","Rex:Lab","fauna",103,107,125,12]"#
    );
}

#[test]
fn es_control_flow_switch_labels_for_in_of_and_try_finally() {
    let out = eval_one(
        r#"
        // Switch with fallthrough & default
        function sw(x) {
            let r = "";
            switch (x) {
                case 1: r += "a";
                case 2: r += "b"; break;
                default: r += "d";
            }
            return r;
        }

        // Labeled break & continue
        let pairs = 0;
        outer: for (let i = 0; i < 4; i++) {
            for (let j = 0; j < 4; j++) {
                if (j === 2) continue outer;
                if (i === 3) break outer;
                pairs++;
            }
        }

        // do..while
        let dw = 0;
        do { dw++; } while (dw < 3);

        // for..in and for..of
        const obj = { a: 1, b: 2 };
        let inKeys = [];
        for (const k in obj) inKeys.push(k);
        let ofSum = 0;
        for (const v of [10, 20, 30]) ofSum += v;

        // Per-iteration `for (let i = ...)` closure capture (ES6 14.7.4.3)
        const fns = [];
        for (let i = 0; i < 4; i++) {
            fns.push(() => i);
        }
        const captured = fns.map(f => f());

        // try / catch / finally semantics
        let finLog = [];
        function retWithFinally() {
            try { return 10; } finally { finLog.push("f1"); }
        }
        function retOverrideFinally() {
            try { return 10; } finally { return 99; }
        }
        function throwAcrossFinally() {
            try {
                try { throw new RangeError("bad"); } finally { finLog.push("f2"); }
            } catch (e) {
                return (e instanceof RangeError) && (e instanceof Error) && e.message === "bad";
            }
        }
        let breakFin = 0;
        for (let k = 0; k < 5; k++) {
            try { if (k === 2) break; } finally { breakFin++; }
        }

        JSON.stringify([
            sw(1), sw(2), sw(9),
            pairs, dw, inKeys, ofSum, captured,
            retWithFinally(), retOverrideFinally(), throwAcrossFinally(),
            finLog, breakFin
        ]);
        "#,
    );
    assert_eq!(
        out,
        r#"["ab","b","d",6,3,["a","b"],60,[0,1,2,3],10,99,true,["f1","f2"],3]"#
    );
}

#[test]
fn es_destructuring_spread_rest_arguments_map_set_and_json() {
    let out = eval_one(
        r#"
        const [a, , b = 5, ...restArr] = [1, 2, undefined, 4, 5];
        const { x, y: z = 9, ...restObj } = { x: 10, k: 20, m: 30 };
        const merged = [0, ...restArr, 6];
        const mergedObj = { a: 1, ...restObj };

        function sumRest(first, ...others) {
            let s = first;
            for (const n of others) s += n;
            return s + arguments.length;
        }

        const m = new Map();
        m.set("k1", 100);
        m.set("k2", 200);
        const s = new Set([1, 2, 2, 3]);
        s.add(4);

        const parsed = JSON.parse('{"arr":[1,true,null,"ok\\u0021"]}');
        const customJson = JSON.stringify({ toJSON() { return { wrapped: 7 }; } });

        let cycErr = false;
        const cyc = {};
        cyc.self = cyc;
        try { JSON.stringify(cyc); } catch (e) { cycErr = e instanceof TypeError; }

        JSON.stringify([
            a, b, restArr, x, z, restObj, merged, mergedObj,
            sumRest(1, ...[2, 3, 4]),
            m.size, m.get("k2"), s.size, s.has(3),
            parsed.arr[3], customJson, cycErr
        ]);
        "#,
    );
    assert_eq!(
        out,
        r#"[1,5,[4,5],10,9,{"k":20,"m":30},[0,4,5,6],{"a":1,"k":20,"m":30},14,2,200,4,true,"ok!","{\"wrapped\":7}",true]"#
    );
}

#[test]
fn es_eval_function_ctor_cyclic_gc_and_repeated_compile_unload() {
    // 1. Dynamic `eval()` and `new Function()`, plus 120 repeated `eval()` calls
    // exceeding `DEFAULT_MAX_DYNAMIC_MODULES = 64` to prove `OP_MODULE_UNLOAD`
    // recycles module handles and table slots cleanly.
    let out = eval_one(
        r#"
        const dynAdd = new Function("a", "b", "return a * 10 + b;");
        let evalSum = 0;
        for (let i = 0; i < 120; i++) {
            evalSum += eval(i + " + 1");
        }
        // 2. Allocate 2,000 cyclic object graphs so tracing mark-sweep GC runs
        // multiple times without leaking or corrupting live roots.
        let survivor = { tag: "alive", nested: [1, 2, 3] };
        for (let i = 0; i < 2000; i++) {
            let a = { id: i };
            let b = { back: a, arr: [i, i + 1] };
            a.peer = b;
        }
        JSON.stringify([dynAdd(4, 2), evalSum, survivor.tag, survivor.nested.length]);
        "#,
    );
    assert_eq!(out, r#"[42,7260,"alive",3]"#);
}

#[test]
fn es_recursion_limit_and_default_deny_code_load() {
    // 1. Unbounded recursion triggers clean RangeError rather than trap/panic.
    let rec = eval_one("function r(n) { return r(n + 1); } r(0)");
    assert!(
        rec.contains("RangeError"),
        "expected RangeError on deep recursion, got: {rec}"
    );

    // 2. A JS domain WITHOUT `Rights::CODE_LOAD` fails safely without crashing.
    let kernel = Kernel::new(1);
    let compiled = js_wasm_module();
    let (in_tx, in_rx) = kernel.create_channel(2, 64 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(2, 64 * 1024);

    let mut caps = CapTable::new();
    // Intentionally omit `caps.set_allow_code_load(true)`!
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut spec = js_domain_spec(compiled);
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];

    let handle = kernel.spawn(spec).unwrap();
    // Cold straight-line expressions execute in Tier-0 bytecode without needing `CODE_LOAD`.
    in_tx.send_host(b"1 + 2".to_vec()).unwrap();
    // Looped scripts require dynamic WASM compilation and fail safely with capability denial.
    in_tx
        .send_host(b"let s = 0; for (let i = 0; i < 10; i++) s += i; s;".to_vec())
        .unwrap();
    drop(in_tx);

    let outcome = handle.join();
    assert_eq!(outcome.result, Ok(vec![Val::I32(0)]));
    let reply_tier0 = common::decode_session_reply_text(&out_rx.recv_host().unwrap());
    assert_eq!(reply_tier0, "3");
    let reply = common::decode_session_reply_text(&out_rx.recv_host().unwrap());
    assert!(
        reply.starts_with("Error: RangeError:"),
        "expected capability denial error, got: {reply}"
    );
}

#[test]
fn es_gc_rooting_stress_env_unwind_switch_scope_and_finally_return_override() {
    let out = eval_one(
        r#"
        // 1. Aggressive GC rooting across Array.map (>2048 objects), Object.entries, for..in, JSON toJSON
        const big = [];
        for (let i = 0; i < 3000; i++) big.push(i);
        const mapped = big.map(i => ({ v: i }));
        const mapOk = mapped.length === 3000 && mapped[0].v === 0 && mapped[2999].v === 2999;

        const jsonWithGc = JSON.stringify({
            toJSON() {
                for (let i = 0; i < 2500; i++) { const t = { a: i }; }
                return { ok: 77 };
            }
        });

        // 2. `break` / `continue` past a loop iteration with captured `JsEnv`
        function breakCapturedEnv() {
            let outer = 100;
            const bump = () => ++outer;
            const saved = [];
            for (const x of [1, 2, 3]) {
                saved.push(() => x);
                if (x === 2) break;
            }
            return [saved.map(f => f()), bump(), outer];
        }

        // 3. 200 caught throwing `new` calls must NOT leak `call_depth`
        function BadCtor() { throw new Error("ctor-boom"); }
        let caughtNew = 0;
        for (let i = 0; i < 200; i++) {
            try { new BadCtor(); } catch (e) { caughtNew++; }
        }

        // 4. `switch` lexical scope (`let`/`const` do not leak to globalThis)
        function switchScope(v) {
            switch (v) {
                case 1:
                    const localSwitchConst = 55;
                    return localSwitchConst;
            }
            return -1;
        }
        const swVal = switchScope(1);
        const swLeaked = typeof localSwitchConst !== "undefined";

        // 5. `finally` `break` overrides abandoned `return 1` -> function returns `undefined`
        function finallyBreakOverridesReturn() {
            while (true) {
                try { return 1; } finally { break; }
            }
        }

        // 6. Pattern default initializer captures outer variable
        function patternCapture(def) {
            return () => {
                const [a = def] = [];
                return a;
            };
        }

        // 7. Derived class default constructor forwards args & `super` getter sees `this`
        class Parent {
            constructor(a, b) { this.a = a; this.b = b; }
            get sum() { return this.a + this.b; }
        }
        class AutoChild extends Parent {}
        class GetterChild extends Parent {
            get total() { return super.sum * 2; }
        }
        const ac = new AutoChild(3, 4);
        const gc = new GetterChild(5, 6);

        // 8. `for..in` iterates primitive string indices & `JSON.stringify` skips Symbol keys
        const strKeys = [];
        for (const k in "abc") strKeys.push(k);
        const symObj = { a: 1 };
        symObj[Symbol("secret")] = 999;

        JSON.stringify([
            mapOk,
            jsonWithGc,
            breakCapturedEnv(),
            caughtNew,
            swVal,
            swLeaked,
            finallyBreakOverridesReturn() === undefined,
            patternCapture(42)(),
            ac.sum,
            gc.total,
            strKeys,
            JSON.stringify(symObj)
        ]);
        "#,
    );
    assert_eq!(
        out,
        r#"[true,"{\"ok\":77}",[[1,2],101,101],200,55,false,true,42,7,22,["0","1","2"],"{\"a\":1}"]"#
    );
}

#[test]
fn es_symbols_well_known_hooks_and_property_keys() {
    let out = eval_one(
        r#"
        // 1. Symbol uniqueness, descriptions, constructor guard, registry
        const s1 = Symbol("alpha");
        const s2 = Symbol("alpha");
        const sEmpty = Symbol();
        let newSymThrew = false;
        try { new Symbol(); } catch (e) { newSymThrew = e instanceof TypeError; }
        let keyForThrew = false;
        try { Symbol.keyFor("not-a-sym"); } catch (e) { keyForThrew = e instanceof TypeError; }
        const g1 = Symbol.for("shared.key");
        const g2 = Symbol.for("shared.key");

        // 2. Non-collision with literal "@@sym:..." strings and property key separation
        const obj = { "@@sym:1": "str1", "@@sym:13": "str13", a: 1 };
        obj[Symbol.iterator] = "iter";
        obj[s1] = 10;
        Object.defineProperty(obj, s2, { value: 20, enumerable: false, configurable: true });
        const ownNames = Object.getOwnPropertyNames(obj);
        const ownSyms = Object.getOwnPropertySymbols(obj);
        const forInKeys = [];
        for (const k in obj) forInKeys.push(k);

        // Object.assign, spread, and rest copy enumerable Symbol keys only
        const assigned = Object.assign({}, obj);
        const spreaded = { ...obj };
        const { a, ...rested } = obj;

        // 3. ToPropertyKey via [Symbol.toPrimitive] returning a Symbol
        const symKeyHolder = { [Symbol.toPrimitive]() { return s1; } };
        const fromPrimKey = obj[symKeyHolder];

        // 4. [Symbol.toPrimitive] hints ("number", "string", "default")
        const hints = [];
        const custom = {
            [Symbol.toPrimitive](hint) {
                hints.push(hint);
                return hint === "string" ? "hi" : 7;
            }
        };
        const primNum = +custom;
        const primStr = `${custom}`;
        const primDef = custom + 3;
        let badPrimThrew = false;
        try {
            +{ [Symbol.toPrimitive]() { return {}; } };
        } catch (e) {
            badPrimThrew = e instanceof TypeError;
        }

        // 5. [Symbol.toStringTag], [Symbol.hasInstance], [Symbol.isConcatSpreadable]
        const tagged = { [Symbol.toStringTag]: "Widget" };
        const Even = {
            [Symbol.hasInstance](x) {
                return typeof x === "number" && x % 2 === 0;
            }
        };
        const nonSpreadableArr = [2, 3];
        nonSpreadableArr[Symbol.isConcatSpreadable] = false;
        const spreadableLike = { 0: 4, 1: 5, length: 2, [Symbol.isConcatSpreadable]: true };
        const concatted = [1].concat(nonSpreadableArr, spreadableLike);

        // 6. Boxing, String(sym), and prototype
        const boxed = Object(s1);

        JSON.stringify([
            s1 !== s2,
            s1.description,
            sEmpty.description === undefined,
            s1.toString(),
            String(s1),
            newSymThrew,
            keyForThrew,
            g1 === g2,
            Symbol.keyFor(g1),
            Symbol.keyFor(s1) === undefined,
            obj["@@sym:1"],
            obj[Symbol.iterator],
            ownNames.length,
            ownSyms.length,
            ownSyms[0] === Symbol.iterator && ownSyms[1] === s1 && ownSyms[2] === s2,
            forInKeys.length,
            assigned[s1],
            assigned[s2] === undefined,
            spreaded[s1],
            spreaded[s2] === undefined,
            a,
            rested[s1],
            rested[s2] === undefined,
            fromPrimKey,
            hints,
            primNum,
            primStr,
            primDef,
            badPrimThrew,
            Object.prototype.toString.call(tagged),
            Object.prototype.toString.call(new Map()),
            Object.prototype.toString.call(Math),
            Object.prototype.toString.call(s1),
            4 instanceof Even,
            5 instanceof Even,
            concatted,
            boxed == s1,
            boxed.valueOf() === s1,
            Object.getPrototypeOf(s1) === Symbol.prototype
        ]);
        "#,
    );
    assert_eq!(
        out,
        r#"[true,"alpha",true,"Symbol(alpha)","Symbol(alpha)",true,true,true,"shared.key",true,"str1","iter",3,3,true,3,10,true,10,true,1,10,true,10,["number","string","default"],7,"hi",10,true,"[object Widget]","[object Map]","[object Math]","[object Symbol]",true,false,[1,[2,3],4,5],true,true,true]"#
    );
}

#[test]
fn es_iterator_protocol_closing_and_builtin_iterators() {
    let out = eval_one(
        r#"
        // 1. Custom infinite iterable with `.return()` tracking
        let closedCount = 0;
        function makeCounter(limit) {
            return {
                [Symbol.iterator]() {
                    let i = 0;
                    return {
                        next() {
                            if (limit !== null && i >= limit) return { value: undefined, done: true };
                            return { value: ++i, done: false };
                        },
                        return() {
                            closedCount++;
                            return { value: undefined, done: true };
                        }
                    };
                }
            };
        }

        // `for..of` normal completion does NOT call return()
        const fin = [];
        for (const x of makeCounter(3)) fin.push(x);
        const closedAfterNormal = closedCount;

        // `for..of` break DOES call return() on infinite iterator
        const brk = [];
        for (const x of makeCounter(null)) {
            brk.push(x);
            if (x === 3) break;
        }
        const closedAfterBreak = closedCount;

        // `for..of` return DOES call return()
        function earlyRet() {
            for (const x of makeCounter(null)) {
                if (x === 2) return x * 10;
            }
        }
        const retVal = earlyRet();
        const closedAfterReturn = closedCount;

        // Array destructuring of infinite iterator + elision closes iterator
        const [d0, , d2] = makeCounter(null);
        const closedAfterDestruct = closedCount;

        // Destructuring with `...rest` drains finite iterator without calling return()
        const [r0, ...rRest] = makeCounter(4);
        const closedAfterRest = closedCount;

        // Body throw calls return() AND preserves original error even if return() throws
        let closeCalledOnThrow = false;
        let caughtMsg = "";
        try {
            for (const x of {
                [Symbol.iterator]() {
                    return {
                        next() { return { value: 1, done: false }; },
                        return() { closeCalledOnThrow = true; throw new Error("close-err"); }
                    };
                }
            }) {
                throw new Error("body-err");
            }
        } catch (e) {
            caughtMsg = e.message;
        }

        // next() throwing must NOT call return()
        let closeCalledOnNextThrow = false;
        let nextErr = "";
        try {
            for (const x of {
                [Symbol.iterator]() {
                    return {
                        next() { throw new Error("next-err"); },
                        return() { closeCalledOnNextThrow = true; return { done: true }; }
                    };
                }
            }) {}
        } catch (e) {
            nextErr = e.message;
        }

        // Custom iterable in spread, call spread, Array.from, Map, Set
        const spreadArr = [...makeCounter(3)];
        function sum3(a, b, c) { return a + b + c; }
        const callSpread = sum3(...makeCounter(3));
        const fromMapped = Array.from(makeCounter(3), (v, i) => v * 10 + i);
        const mapFromIter = new Map({
            [Symbol.iterator]() {
                let i = 0;
                const data = [["k1", 10], ["k2", 20]];
                return { next() { return i < data.length ? { value: data[i++], done: false } : { done: true }; } };
            }
        });
        const setFromIter = new Set(makeCounter(3));

        // Built-in iterators & %IteratorPrototype%
        const arrKeys = [...["a", "b"].keys()];
        const arrVals = [...["a", "b"].values()];
        const arrEnts = [...["a", "b"].entries()];
        const strChars = [..."a😀b"];
        const mapKeys = [...mapFromIter.keys()];
        const mapVals = [...mapFromIter.values()];
        const mapEnts = [...mapFromIter.entries()];
        const setEnts = [...setFromIter.entries()];
        const setKeys = [...setFromIter.keys()];
        function collectArgs() { return [...arguments]; }
        const argsSpread = collectArgs(7, 8, 9);
        const itProto = Object.getPrototypeOf(Object.getPrototypeOf([].values()));
        const itSelf = [1].values();

        JSON.stringify([
            fin,
            closedAfterNormal,
            brk,
            closedAfterBreak,
            retVal,
            closedAfterReturn,
            [d0, d2],
            closedAfterDestruct,
            [r0, rRest],
            closedAfterRest,
            closeCalledOnThrow,
            caughtMsg,
            closeCalledOnNextThrow,
            nextErr,
            spreadArr,
            callSpread,
            fromMapped,
            arrKeys,
            arrVals,
            arrEnts,
            strChars,
            mapKeys,
            mapVals,
            mapEnts,
            setEnts,
            setKeys,
            argsSpread,
            itSelf[Symbol.iterator]() === itSelf,
            typeof itProto[Symbol.iterator] === "function",
            Object.prototype.toString.call(itSelf),
            Object.prototype.toString.call("x"[Symbol.iterator]()),
            Object.prototype.toString.call(mapFromIter.keys()),
            Object.prototype.toString.call(setFromIter.values())
        ]);
        "#,
    );
    assert_eq!(
        out,
        r#"[[1,2,3],0,[1,2,3],1,20,2,[1,3],3,[1,[2,3,4]],3,true,"body-err",false,"next-err",[1,2,3],6,[10,21,32],[0,1],["a","b"],[[0,"a"],[1,"b"]],["a","😀","b"],["k1","k2"],[10,20],[["k1",10],["k2",20]],[[1,1],[2,2],[3,3]],[1,2,3],[7,8,9],true,true,"[object Array Iterator]","[object String Iterator]","[object Map Iterator]","[object Set Iterator]"]"#
    );
}

#[test]
fn es_generators_yield_delegation_try_finally_and_closures() {
    let out = eval_one(
        r#"
        // 1. Two-way next(v) + nested expression yields + final return value
        function* adder(start) {
            const sum = start + (yield "a") + (yield "b");
            return sum;
        }
        const g1 = adder(10);
        const r1 = [g1.next(), g1.next(5), g1.next(7), g1.next(99)];

        // 2. Generator methods in object literal, class, static, [Symbol.iterator], `this`, arrow `this`, `super`
        class Base {
            tag() { return "B"; }
        }
        class Range extends Base {
            constructor(lo, hi) { super(); this.lo = lo; this.hi = hi; }
            *[Symbol.iterator]() {
                const arrowLo = () => this.lo;
                yield super.tag() + ":" + arrowLo();
                for (let i = this.lo; i <= this.hi; i++) yield i;
            }
            static *pair(x) { yield x; yield x * 2; }
        }
        const objGen = { *g() { yield 1; yield 2; } };
        const rangeVals = [...new Range(2, 4)];
        const staticVals = [...Range.pair(5)];
        const objVals = [...objGen.g()];

        // 3. Constructor guard, re-entrancy guard, SuspendedStart return/throw
        let newGenThrew = false;
        try { new adder(1); } catch (e) { newGenThrew = e instanceof TypeError; }
        let reentThrew = false;
        let selfG;
        function* selfCall() {
            try { selfG.next(); } catch (e) { reentThrew = e instanceof TypeError; }
            yield 1;
        }
        selfG = selfCall();
        selfG.next();

        let bodyRanOnEarlyReturn = false;
        function* neverRun() { bodyRanOnEarlyReturn = true; yield 1; }
        const earlyG = neverRun();
        const earlyRet = earlyG.return(42);
        let earlyThrowCaught = "";
        try { neverRun().throw("boom"); } catch (e) { earlyThrowCaught = e; }

        // 4. try/catch/finally across yields with .throw() and .return()
        function* withTry() {
            try {
                yield "t1";
                yield "t2";
            } catch (e) {
                yield "c:" + e;
            } finally {
                yield "fin";
            }
        }
        const gt = withTry();
        const throwSeq = [gt.next(), gt.throw("E"), gt.next(), gt.next()];

        const gr = withTry();
        const retSeq = [gr.next(), gr.return(99), gr.next()];

        // 5. `yield*` delegation to generator + array + .throw() + .return() + completion value
        function* inner() {
            try {
                const x = yield 10;
                yield x + 1;
                return "inner-done";
            } finally {
                yield "inner-fin";
            }
        }
        function* outer() {
            const ret = yield* inner();
            yield ret;
            yield* [100, 200];
        }
        const go = outer();
        const delSeq = [go.next(), go.next(20), go.next(), go.next(), go.next(), go.next(), go.next()];

        // When inner's `finally` intercepts `.return(777)` with `yield`, a subsequent `.next()`
        // finishes `inner` with `{ value: 777, done: true }`, which becomes the normal result of `yield*`!
        const goRet = outer();
        const delRetSeq = [goRet.next(), goRet.return(777), goRet.next()];

        // When inner does NOT yield in `finally`, `.return(777)` completes `outer` directly!
        function* simpleInner() { yield 1; yield 2; }
        function* simpleOuter() { yield* simpleInner(); yield 99; }
        const goRet2 = simpleOuter();
        const delRetDirect = [goRet2.next(), goRet2.return(777), goRet2.next()];

        // 6. Infinite Fibonacci generator + for..of break running generator's finally + destructuring
        let fibClosed = false;
        function* fib() {
            let a = 0, b = 1;
            try {
                while (true) {
                    yield a;
                    const next = a + b;
                    a = b;
                    b = next;
                }
            } finally {
                fibClosed = true;
            }
        }
        const fibs = [];
        for (const n of fib()) {
            fibs.push(n);
            if (fibs.length === 6) break;
        }
        const [f0, f1, f2, f3] = fib();

        // 7. Closures capturing lexical bindings across yields + GC churn
        function* captureGen() {
            const fns = [];
            for (const x of [1, 2, 3]) {
                fns.push(() => x);
                yield x;
            }
            return fns.map(f => f());
        }
        const cg = captureGen();
        cg.next();
        for (let i = 0; i < 600; i++) ({ a: i, b: [i, i + 1] });
        cg.next();
        cg.next();
        const capResult = cg.next();

        // 8. %GeneratorFunction% constructor & toStringTag
        const GenFn = Object.getPrototypeOf(function* () {}).constructor;
        const dynGen = GenFn("x", "yield x; yield x + 1;");
        const dynVals = [...dynGen(10)];

        JSON.stringify([
            r1,
            rangeVals,
            staticVals,
            objVals,
            newGenThrew,
            reentThrew,
            bodyRanOnEarlyReturn,
            earlyRet,
            earlyThrowCaught,
            throwSeq,
            retSeq,
            delSeq,
            delRetSeq,
            delRetDirect,
            fibs,
            fibClosed,
            [f0, f1, f2, f3],
            capResult,
            dynVals,
            Object.prototype.toString.call(g1),
            g1[Symbol.iterator]() === g1
        ]);
        "#,
    );
    assert_eq!(
        out,
        r#"[[{"value":"a","done":false},{"value":"b","done":false},{"value":22,"done":true},{"done":true}],["B:2",2,3,4],[5,10],[1,2],true,true,false,{"value":42,"done":true},"boom",[{"value":"t1","done":false},{"value":"c:E","done":false},{"value":"fin","done":false},{"done":true}],[{"value":"t1","done":false},{"value":"fin","done":false},{"value":99,"done":true}],[{"value":10,"done":false},{"value":21,"done":false},{"value":"inner-fin","done":false},{"value":"inner-done","done":false},{"value":100,"done":false},{"value":200,"done":false},{"done":true}],[{"value":10,"done":false},{"value":"inner-fin","done":false},{"value":777,"done":false}],[{"value":1,"done":false},{"value":777,"done":true},{"done":true}],[0,1,1,2,3,5],true,[0,1,1,2],{"value":[1,2,3],"done":true},[10,11],"[object Generator]",true]"#
    );
}

#[test]
fn es_promises_microtask_ordering_thenables_and_combinators() {
    let replies = eval_batch(&[
        r#"
        globalThis.log = [];

        // 1. FIFO microtask ordering & sync-before-microtask (including nested eval!)
        log.push("sync1");
        Promise.resolve("m1").then(v => {
            log.push(v);
            return "m3";
        }).then(v => log.push(v));
        eval('Promise.resolve("m2").then(v => log.push(v));');
        log.push("sync2");

        // 2. Single-resolution guard, sync throw, self-cycle TypeError, ctor guards
        let res1 = null, err1 = null, cycleErr = false;
        new Promise((res, rej) => { res(10); res(20); rej(30); }).then(v => { res1 = v; });
        new Promise(() => { throw new Error("exec-boom"); }).catch(e => { err1 = e.message; });
        let selfP;
        selfP = new Promise(res => { Promise.resolve().then(() => res(selfP)); });
        selfP.catch(e => { cycleErr = e instanceof TypeError; });

        let noNewThrew = false;
        try { Promise(() => {}); } catch (e) { noNewThrew = e instanceof TypeError; }

        // 3. Thenable assimilation & throwing getter
        let thenableVal = null, badThenableErr = null;
        Promise.resolve({
            then(res) {
                res({ then(r2) { r2(42); } });
            }
        }).then(v => { thenableVal = v; });
        const badThenable = {};
        Object.defineProperty(badThenable, "then", {
            get() { throw new Error("getter-boom"); }
        });
        Promise.resolve(badThenable).catch(e => { badThenableErr = e.message; });

        // 4. Promise.prototype.finally preserving value & rejection, awaiting async cleanup
        let finLog = [];
        let finFul = null, finRej = null;
        Promise.resolve("ok")
            .finally(() => { finLog.push("f1"); return Promise.resolve("ignored"); })
            .then(v => { finFul = v; });
        Promise.reject("nope")
            .finally(() => { finLog.push("f2"); })
            .catch(e => { finRej = e; });

        // 5. Promise.resolve identity + Promise.all (with generator & out-of-order resolution) + Promise.race
        const origP = Promise.resolve(99);
        const sameP = Promise.resolve(origP) === origP;

        let allEmpty = null, allGen = null, allRej = null, allNonIterRej = false;
        Promise.all([]).then(v => { allEmpty = v; });
        let resolveFirst;
        const slow = new Promise(r => { resolveFirst = r; });
        function* genPromises() {
            yield slow;
            yield Promise.resolve(2);
            yield 3;
        }
        Promise.all(genPromises()).then(v => { allGen = v; });
        resolveFirst(1);
        Promise.all([Promise.resolve(1), Promise.reject("all-fail")]).catch(e => { allRej = e; });
        Promise.all(123).catch(e => { allNonIterRej = e instanceof TypeError; });

        let raceWinner = null;
        let slowRes;
        const slowP = new Promise(r => { slowRes = r; });
        Promise.race([slowP, Promise.resolve("fast")]).then(v => { raceWinner = v; });
        slowRes("slow");

        globalThis.checkPromise = () => JSON.stringify([
            log,
            res1,
            err1,
            cycleErr,
            noNewThrew,
            thenableVal,
            badThenableErr,
            finLog,
            finFul,
            finRej,
            sameP,
            allEmpty,
            allGen,
            allRej,
            allNonIterRej,
            raceWinner,
            Object.prototype.toString.call(origP),
            Promise[Symbol.species] === Promise
        ]);
        "queued"
        "#,
        "checkPromise()",
    ]);
    assert_eq!(replies[0], "queued");
    assert_eq!(
        replies[1],
        r#"[["sync1","sync2","m1","m2","m3"],10,"exec-boom",true,true,42,"getter-boom",["f1","f2"],"ok","nope",true,[],[1,2,3],"all-fail",true,"fast","[object Promise]",true]"#
    );
}

#[test]
fn es_review_regressions_generator_cfg_gc_promise_and_parser() {
    let replies = eval_batch(&[
        r#"
        // 1. Logical assignment &&= ||= ??= with `yield` on RHS inside a generator
        function* logicAssignGen() {
            let a = 1, b = 0, c = null;
            a &&= yield "a";
            b ||= yield "b";
            c ??= yield "c";
            return [a, b, c];
        }
        const gla = logicAssignGen();
        const laSteps = [gla.next().value, gla.next(10).value, gla.next(20).value, gla.next(30).value];

        // 2. Optional chaining calls (`obj?.m()`, `fn?.()`) with `yield` inside a generator
        function* optCallGen(obj, fn) {
            const r1 = obj?.add(yield "x");
            const r2 = null?.add(yield "never");
            const r3 = fn?.(yield "y");
            const r4 = undefined?.(yield "never2");
            return [r1, r2, r3, r4];
        }
        const goc = optCallGen({ base: 5, add(v) { return this.base + v; } }, v => v * 2);
        const ocSteps = [goc.next().value, goc.next(7).value, goc.next(9).value];

        // 3. `super.method()` inside a generator method receives instance `this`, not the Generator
        class BaseThis {
            id() { return this.name; }
        }
        class SubThis extends BaseThis {
            constructor(name) { super(); this.name = name; }
            *gen() { yield super.id(); }
        }
        const superThisVal = new SubThis("ok-this").gen().next().value;

        // 4. `for (let ...)` inside a generator clones env per iteration across `yield`
        function* forLetClosures() {
            const fns = [];
            for (let i = 0; i < 3; i++) {
                yield i;
                fns.push(() => i);
            }
            return fns.map(f => f());
        }
        const gfl = forLetClosures();
        gfl.next(); gfl.next(); gfl.next();
        const forLetRes = gfl.next().value;

        // 5. `switch` containing block-scoped `function` declaration inside a generator
        function* genSwitchFn(k) {
            switch (k) {
                case 1:
                    function helper() { return 42; }
                    yield helper();
                    break;
            }
        }
        const switchFnVal = genSwitchFn(1).next().value;

        // 6. Bare `yield` inside template literal interpolation
        function* tmplYield() { return `v=${yield}!`; }
        const gty = tmplYield();
        const tmplRes = [gty.next().value, gty.next("hi").value];

        // 7. `yield*` reads `.next` once and forwards unfinished IteratorResult verbatim
        let nextGetterCount = 0;
        let valueGetterCount = 0;
        let stepNum = 0;
        const rawRes0 = {
            done: false,
            get value() { valueGetterCount++; return 111; }
        };
        const customIter = {
            [Symbol.iterator]() { return this; },
            get next() {
                nextGetterCount++;
                return () => {
                    stepNum++;
                    if (stepNum === 1) return rawRes0;
                    return { done: true, value: "final" };
                };
            }
        };
        function* delRaw() { return yield* customIter; }
        const gdr = delRaw();
        const dr0 = gdr.next();
        const dr1 = gdr.next();
        const yieldStarRawOk = (dr0 === rawRes0) && nextGetterCount === 1 && valueGetterCount === 0 && dr1.done && dr1.value === "final";

        // 8. `Promise.call(Object.create(Promise.prototype), fn)` throws TypeError,
        //    while `class Sub extends Promise` succeeds via `super(...)`.
        let fakePromiseThrew = false;
        try {
            Promise.call(Object.create(Promise.prototype), () => {});
        } catch (e) {
            fakePromiseThrew = e instanceof TypeError;
        }
        class SubPromise extends Promise {}
        let subVal = null;
        new SubPromise(res => res(77)).then(v => { subVal = v; });

        // 9. `Object.create(proto, props)` honors enumerable Symbol descriptors
        const symKey = Symbol("k");
        const symDescObj = Object.create(null, {
            [symKey]: { value: 99, enumerable: true }
        });
        const symCreateOk = symDescObj[symKey] === 99;

        // 10. `Array.from` reads `Symbol.iterator` only once
        let iterReads = 0;
        const onceIter = {
            get [Symbol.iterator]() {
                iterReads++;
                return function*() { yield 1; yield 2; };
            }
        };
        const fromOnce = Array.from(onceIter);
        const arrayFromOnceOk = iterReads === 1 && fromOnce.length === 2 && fromOnce[1] === 2;

        // 11. `call_depth` does not leak across 150 throwing calls inside Promise.all / custom resolve
        let depthErrCount = 0;
        const throwingP = function(exec) {
            exec(() => { throw new Error("res-err"); }, () => {});
        };
        throwingP.resolve = v => Promise.resolve(v);
        for (let i = 0; i < 150; i++) {
            try { Promise.all.call(throwingP, []); } catch (e) { depthErrCount++; }
        }
        const callDepthHealthy = depthErrCount === 150 && (function id(x) { return x; })(123) === 123;

        // 12. `JSON.parse` malformed \uXXXX before multi-byte UTF-8 throws SyntaxError cleanly
        let jsonBadHexErr = false;
        try { JSON.parse('"\\uaaa😀"'); } catch (e) { jsonBadHexErr = e instanceof SyntaxError; }

        // 13. Sloppy single-statement `function*` is a SyntaxError
        let singleStmtGenErr = false;
        try { eval("if (true) function* g() {}"); } catch (e) { singleStmtGenErr = e instanceof SyntaxError; }

        // 14. GC rooting stress inside `Promise.all` and `Promise.prototype.finally`
        let gcAllSum = 0;
        let gcFinOk = false;
        const gcItems = [];
        for (let i = 0; i < 40; i++) {
            gcItems.push(Promise.resolve({ v: i, pad: "x".repeat(64) }));
        }
        Promise.all(gcItems).then(arr => {
            for (const o of arr) gcAllSum += o.v;
        }).finally(() => {
            const junk = [];
            for (let i = 0; i < 60; i++) junk.push({ n: i, s: "y".repeat(64) });
            return Promise.resolve(junk.length);
        }).then(() => { gcFinOk = true; });

        globalThis.checkRegressions = () => JSON.stringify([
            laSteps,
            ocSteps,
            superThisVal,
            forLetRes,
            switchFnVal,
            tmplRes,
            yieldStarRawOk,
            fakePromiseThrew,
            subVal,
            symCreateOk,
            arrayFromOnceOk,
            callDepthHealthy,
            jsonBadHexErr,
            singleStmtGenErr,
            gcAllSum,
            gcFinOk
        ]);
        "queued"
        "#,
        "checkRegressions()",
    ]);
    assert_eq!(replies[0], "queued");
    assert_eq!(
        replies[1],
        r#"[["a","b","c",[10,20,30]],["x","y",[12,null,18,null]],"ok-this",[0,1,2],42,[null,"v=hi!"],true,true,77,true,true,true,true,true,780,true]"#
    );
}

#[test]
fn es_map_set_live_mutation_during_iteration_and_foreach() {
    let out = eval_one(
        r#"
        // 1. Deleting the current element during Set for..of must visit every element
        const s1 = new Set([1, 2, 3, 4]);
        const visited1 = [];
        for (const x of s1) {
            visited1.push(x);
            s1.delete(x);
        }

        // 2. Deleting a later element skips it; re-adding it visits it at the end
        const s2 = new Set([1, 2, 3, 4]);
        const visited2 = [];
        for (const x of s2) {
            visited2.push(x);
            if (x === 1) {
                s2.delete(2);
                s2.add(2);
            }
        }

        // 3. clear() followed by add() during Set iteration visits the newly added element
        const s3 = new Set([1, 2, 3]);
        const visited3 = [];
        for (const x of s3) {
            visited3.push(x);
            if (x === 1) {
                s3.clear();
                s3.add(99);
            }
        }

        // 4. Map delete + re-set during for..of
        const m1 = new Map([["a", 1], ["b", 2], ["c", 3]]);
        const mVisited = [];
        for (const [k, v] of m1) {
            mVisited.push(k + ":" + v);
            m1.delete(k);
            if (k === "a") m1.set("d", 4);
        }

        // 5. Set.prototype.forEach and Map.prototype.forEach live mutation semantics
        const s4 = new Set([10, 20, 30]);
        const feSet = [];
        s4.forEach(v => {
            feSet.push(v);
            s4.delete(v);
            if (v === 20) s4.add(40);
        });

        const m2 = new Map([["x", 1], ["y", 2], ["z", 3]]);
        const feMap = [];
        m2.forEach((v, k) => {
            feMap.push(k + "=" + v);
            if (k === "x") {
                m2.delete("y");
                m2.set("w", 4);
            }
        });

        // 6. Repeated insert/delete churn with GC triggers keeps .size accurate and compacts tombstones
        const churn = new Set();
        for (let i = 0; i < 400; i++) {
            const obj = { i, s: "pad".repeat(16) };
            churn.add(obj);
            churn.delete(obj);
        }
        churn.add("survivor");
        const churnVals = [...churn];

        JSON.stringify([
            visited1, s1.size,
            visited2,
            visited3, s3.size,
            mVisited, m1.size,
            feSet, s4.size,
            feMap, m2.size,
            churnVals, churn.size
        ]);
        "#,
    );
    assert_eq!(
        out,
        r#"[[1,2,3,4],0,[1,3,4,2],[1,99],1,["a:1","b:2","c:3","d:4"],0,[10,20,30,40],0,["x=1","z=3","w=4"],3,["survivor"],1]"#
    );
}

#[test]
fn es_nan_boxing_int50_overflow_neg_zero_and_bitwise_edge_cases() {
    let out = eval_one(
        r#"
        const INT50_MAX = 562949953421311;  // 2^49 - 1
        const INT50_MIN = -562949953421312; // -2^49

        // 1. Int50 overflow promotion on +, -, ++, --, *, unary -
        const addOv = INT50_MAX + 1;
        const subOv = INT50_MIN - 1;
        let incOv = INT50_MAX;
        const incPre = incOv++;
        let decOv = INT50_MIN;
        const decPre = decOv--;
        const negMin = -INT50_MIN;
        const mulBig = 100000000 * 100000000;

        // 2. Negative zero preservation across unary -, *, /, and Object.is
        const z = 0;
        const negZ1 = -z;
        const negZ2 = (-1) * 0;
        const negZ3 = 0 * (-5);
        const negZ4 = 0 / (-1);
        const negZOk = Object.is(negZ1, -0)
            && !Object.is(negZ1, 0)
            && (negZ1 === 0)
            && Object.is(negZ2, -0)
            && Object.is(negZ3, -0)
            && Object.is(negZ4, -0)
            && (1 / negZ1 === -Infinity);

        // 3. Mixed Int50 / f64 equality & NaN semantics (including hardware QNaN from 0/0)
        const f42 = 41.5 + 0.5;
        const mixedEq = (42 === f42) && Object.is(42, f42) && (42 == f42) && !(42 !== f42);
        const hwNan = 0 / 0;
        const nanOk = Object.is(hwNan, NaN) && !(hwNan === hwNan) && Number.isNaN(hwNan) && Number.isNaN(-hwNan);

        // 4. Bitwise ops on negative and >32-bit Int50 values
        const big = 5000000000; // 0x1_2A05_F200 -> low32 = 0x2A05_F200 = 705032704
        const bitAnd = big & 0xffffffff;
        const bitUshr = (-1) >>> 0;
        const bitShr = (-8) >> 1;
        const bitShl = 1 << 31;
        const bitXor = (-1) ^ 0;

        JSON.stringify([
            addOv,
            subOv,
            incPre,
            incOv,
            decPre,
            decOv,
            negMin,
            mulBig,
            negZOk,
            mixedEq,
            nanOk,
            bitAnd,
            bitUshr,
            bitShr,
            bitShl,
            bitXor
        ]);
        "#,
    );
    assert_eq!(
        out,
        r#"[562949953421312,-562949953421313,562949953421311,562949953421312,-562949953421312,-562949953421313,562949953421312,10000000000000000,true,true,true,705032704,4294967295,-4,-2147483648,-1]"#
    );
}

#[test]
fn es_map_set_hash_index_churn_same_value_zero_and_gc_rebuild() {
    let out = eval_one(
        r#"
        const m = new Map();
        const s = new Set();

        // SameValueZero edge cases: -0.0 === +0.0, NaN === NaN, equal distinct strings,
        // distinct object references, Symbols, and large f64 vs Int50 numbers.
        m.set(-0, 'zero');
        const negZeroOk = m.get(0) === 'zero' && m.has(+0) && m.size === 1;
        m.set(NaN, 'nan1');
        m.set(0 / 0, 'nan2');
        const nanOk = m.get(NaN) === 'nan2' && m.has(NaN);
        const s1 = 'foo' + 'bar';
        const s2 = 'fo' + 'obar';
        m.set(s1, 99);
        const strOk = m.get(s2) === 99;
        const o1 = {};
        const o2 = {};
        m.set(o1, 'a');
        m.set(o2, 'b');
        const objOk = m.get(o1) === 'a' && m.get(o2) === 'b' && m.size === 5;
        const sym = Symbol('k');
        m.set(sym, 7);
        const symOk = m.get(sym) === 7;

        // Heavy insert/delete churn forcing multiple rehashes & GC compaction + lazy rebuild.
        m.clear();
        let acc = 0;
        for (let i = 0; i < 4000; i++) {
            const k = i & 127;
            m.set(k, i);
            s.add(k);
            if ((i & 1) === 0) {
                acc += m.get(k);
                m.delete(k);
                s.delete(k);
            }
            if ((i & 63) === 0) {
                // Allocate garbage to trigger GC compaction of Map/Set tombstones.
                let g = { a: i, b: 'k' + i };
                if (g.a < 0) acc -= 1;
            }
        }
        // Verify insertion order & lookup after GC compaction.
        const order = [];
        for (const [k] of m) order.push(k);
        const sOrder = [];
        for (const v of s) sOrder.push(v);

        JSON.stringify([
            negZeroOk,
            nanOk,
            strOk,
            objOk,
            symOk,
            m.size,
            s.size,
            m.get(1),
            m.has(0),
            s.has(1),
            s.has(0),
            order.length === m.size,
            sOrder.length === s.size,
            acc
        ]);
        "#,
    );
    assert_eq!(
        out,
        r#"[true,true,true,true,true,64,64,3969,false,true,false,true,true,3998000]"#
    );
}

#[test]
fn es_string_ascii_and_unicode_fast_paths_and_concat() {
    let out = eval_one(
        r#"
        const a = 'sho-wasm-' + 42;
        const b = (-7) + '-neg';
        const c = a + ':' + b;
        const asciiOk =
            a === 'sho-wasm-42' &&
            b === '-7-neg' &&
            c.length === 18 &&
            a.slice(4, 8) === 'wasm' &&
            a.slice(-2) === '42' &&
            a.substring(8, 4) === 'wasm' &&
            a.charAt(4) === 'w' &&
            a.charCodeAt(4) === 119 &&
            a.indexOf('wasm') === 4 &&
            a.indexOf('wasm', 5) === -1 &&
            'ababa'.lastIndexOf('ba') === 3 &&
            'ababa'.lastIndexOf('ba', 2) === 1 &&
            a.includes('wasm') &&
            a.startsWith('sho') &&
            a.endsWith('42') &&
            a[4] === 'w';

        const u = 'αβγδ-αβ';
        const uniOk =
            u.length === 7 &&
            u.slice(1, 4) === 'βγδ' &&
            u.substring(4, 1) === 'βγδ' &&
            u.charAt(2) === 'γ' &&
            u.charCodeAt(0) === 945 &&
            u.indexOf('αβ', 1) === 5 &&
            u.lastIndexOf('αβ', 4) === 0;

        JSON.stringify([asciiOk, uniOk]);
        "#,
    );
    assert_eq!(out, r#"[true,true]"#);
}

#[test]
fn es_object_literal_shape_template_and_edge_cases() {
    let out = eval_one(
        r#"
        // Static shape template object literal (including GC-triggering sub-expressions).
        function mkPair(k) {
            const inner = { a: k, b: 's' + k };
            return { x: inner, y: k * 2, z: k + 1 };
        }
        let sum = 0;
        for (let i = 0; i < 500; i++) {
            const p = mkPair(i);
            sum += p.x.a + p.y + p.z;
        }
        // Duplicate keys, __proto__, accessor override, and Object.prototype setter immunity.
        const dup = { a: 1, b: 2, a: 3 };
        const proto = { inherited: 77 };
        const withProto = { k: 5, __proto__: proto, m: 6 };
        const accOver = { get v() { return 1; }, v: 99 };
        Object.defineProperty(Object.prototype, '__sho_test_setter__', {
            set() { throw new Error('must not fire'); },
            configurable: true,
        });
        const ownImm = { __sho_test_setter__: 123 };
        delete Object.prototype.__sho_test_setter__;

        JSON.stringify([
            sum,
            dup.a,
            dup.b,
            Object.keys(dup).join(','),
            withProto.inherited,
            withProto.k + withProto.m,
            accOver.v,
            ownImm.__sho_test_setter__
        ]);
        "#,
    );
    assert_eq!(out, r#"[499500,3,2,"a,b",77,11,99,123]"#);
}

#[test]
fn es2022_regexp_wasm_library_linking_full_compliance() {
    let out = eval_one(
        r#"
        // 1. Literals, flags, source escaping, prototype accessors, Object.prototype.toString
        const re = /(?<word>\w+)-\k<word>/dgi;
        const propsOk =
            re.flags === 'dgi' &&
            re.hasIndices === true &&
            re.global === true &&
            re.ignoreCase === true &&
            re.multiline === false &&
            re.dotAll === false &&
            re.unicode === false &&
            re.sticky === false &&
            RegExp.prototype.source === '(?:)' &&
            RegExp.prototype.global === undefined &&
            Object.prototype.toString.call(re) === '[object RegExp]' &&
            new RegExp('').source === '(?:)' &&
            /a\/b/.source === 'a\\/b';

        // 2. exec, named captures, hasIndices (.indices + .indices.groups), global lastIndex
        const m1 = re.exec('xx Foo-foo yy bar-BAR');
        const m2 = re.exec('xx Foo-foo yy bar-BAR');
        const m3 = re.exec('xx Foo-foo yy bar-BAR');
        const execOk =
            m1[0] === 'Foo-foo' &&
            m1.index === 3 &&
            m1.groups.word === 'Foo' &&
            Object.getPrototypeOf(m1.groups) === null &&
            m1.indices[0][0] === 3 && m1.indices[0][1] === 10 &&
            m1.indices.groups.word[0] === 3 && m1.indices.groups.word[1] === 6 &&
            m2[0] === 'bar-BAR' &&
            m2.groups.word === 'bar' &&
            m3 === null &&
            re.lastIndex === 0;

        // 3. Lookahead, lookbehind, dotAll, multiline, sticky, Unicode surrogates & case folding
        const advOk =
            /(?<=\$)\d+/.exec('price $42')[0] === '42' &&
            /(?<!\$)\d+/.exec('$42 99')[0] === '2' &&
            /a.b/s.test('a\nb') === true &&
            /a.b/.test('a\nb') === false &&
            /^bar$/m.test('foo\nbar\nbaz') === true &&
            /^.$/u.test('\u{1F600}') === true &&
            /^.$/.test('\u{1F600}') === false &&
            /\w/iu.test('\u212A') === true &&
            /\W/iu.test('\u212A') === false;

        // 4. String.prototype.{match, matchAll, replace, replaceAll, search, split}
        const matchAllWords = [...'a1 b22 c333'.matchAll(/(?<k>[a-z])(?<n>\d+)/g)]
            .map(m => m.groups.k + '=' + m.groups.n)
            .join(',');
        const replacedNamed = '2026-12-16'.replace(/(?<y>\d{4})-(?<m>\d{2})-(?<d>\d{2})/, '$<d>/$<m>/$<y>');
        const replacedFn = 'a1 b2'.replace(/(\w)(\d)/g, (m, c, n) => c.toUpperCase() + (Number(n) * 10));
        const splitCaps = 'a1b2c'.split(/(\d)/).join('|');
        const searchIdx = 'hello world'.search(/wor/);
        const strMethodsOk =
            'abc123def456'.match(/\d+/g).join(',') === '123,456' &&
            matchAllWords === 'a=1,b=22,c=333' &&
            replacedNamed === '16/12/2026' &&
            replacedFn === 'A10 B20' &&
            'a-b-c'.replaceAll(/-/g, '_') === 'a_b_c' &&
            'foo'.replace('o', '$$&$&') === 'f$&oo' &&
            splitCaps === 'a|1|b|2|c' &&
            searchIdx === 6;

        // 5. Distinct literal instances per evaluation + GC pressure handle reclamation
        let distinct = true;
        let prev = null;
        for (let i = 0; i < 3000; i++) {
            const cur = /abc/g;
            if (cur === prev) distinct = false;
            prev = cur;
        }

        // 6. RegExp subclassing
        class MyRx extends RegExp {}
        const sub = new MyRx('hi', 'i');
        const subOk = sub instanceof MyRx && sub instanceof RegExp && sub.test('HI');

        // 7. >16,384 global replace matches must not exhaust ShadowStack + deleted array holes
        const bigReplaced = 'a'.repeat(20000).replace(/a/g, 'b');
        const arr = [10, 20, 30];
        delete arr[1];
        const holeOk =
            bigReplaced.length === 20000 &&
            bigReplaced[0] === 'b' &&
            bigReplaced[19999] === 'b' &&
            Object.keys(arr).join(',') === '0,2' &&
            arr.propertyIsEnumerable(1) === false &&
            JSON.stringify(arr) === '[10,null,30]' &&
            ((a, b, c) => b === undefined).apply(null, arr);

        JSON.stringify([propsOk, execOk, advOk, strMethodsOk, distinct, subOk, holeOk]);
        "#,
    );
    assert_eq!(out, r#"[true,true,true,true,true,true,true]"#);
}

#[test]
fn es2017_async_await_microtasks_try_finally_arrows_and_intrinsics() {
    let replies = eval_batch(&[
        r#"
        const out = {};

        // 1. ES2019 1-tick microtask ordering for `await Promise.resolve(x)`
        const ticks = [];
        async function oneTick() {
            ticks.push("a1");
            const v = await Promise.resolve(1);
            ticks.push("a2:" + v);
        }
        oneTick();
        Promise.resolve()
            .then(() => ticks.push("t1"))
            .then(() => ticks.push("t2"));
        out.ticks = ticks;

        // 2. Async function, arrow (single-ident + parenthesized + lexical `this`), object/class methods
        class Base {
            label() { return "base"; }
        }
        class Worker extends Base {
            constructor(prefix) { super(); this.prefix = prefix; }
            async compute(x) {
                const arrow = async y => this.prefix + ":" + (await y);
                const part = await arrow(Promise.resolve(x + 1));
                return super.label() + "/" + part;
            }
            static async twice(n) { return (await n) * 2; }
        }
        const obj = {
            tag: "O",
            async run(v) { return this.tag + (await v); }
        };
        const singleArrow = async x => (await x) + 10;
        const parenArrow = async (a, b = 5) => (await a) + (await b);

        // 3. try/catch/finally across await + rejected promises + parameter default throw rejects promise
        async function withTryCatch(shouldFail) {
            const log = [];
            try {
                log.push("try");
                const v = await (shouldFail ? Promise.reject("boom") : Promise.resolve(7));
                log.push("ok:" + v);
                return log.join(",");
            } catch (e) {
                log.push("catch:" + e);
                return log.join(",") + ":" + (await Promise.resolve("recovered"));
            } finally {
                log.push("fin:" + (await Promise.resolve("done")));
                out[shouldFail ? "finFail" : "finOk"] = log.join(",");
            }
        }
        async function badParam(x = (() => { throw new RangeError("bad-default"); })()) {
            return x;
        }
        async function shortCircuit() {
            const a = true && (await Promise.resolve(10));
            const b = false || (await Promise.resolve(20));
            const c = null ?? (await Promise.resolve(30));
            const d = (await Promise.resolve(true)) ? (await Promise.resolve(4)) : 0;
            return a + b + c + d;
        }

        // 4. AsyncFunction intrinsic, prototype chain, toStringTag, non-constructor guard
        const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
        const dynFn = AsyncFunction("a", "b", "return (await a) * (await b);");
        let newAsyncThrew = false;
        try { new oneTick(); } catch (e) { newAsyncThrew = e instanceof TypeError; }
        let paramInjectThrew = false;
        try { AsyncFunction("a) { return 1; } (function(", ""); } catch (e) { paramInjectThrew = e instanceof SyntaxError; }

        out.intrinsics = [
            AsyncFunction.name,
            AsyncFunction.length,
            Object.getPrototypeOf(AsyncFunction) === Function,
            Object.prototype.toString.call(oneTick),
            Object.prototype.hasOwnProperty.call(oneTick, "prototype"),
            dynFn.name,
            newAsyncThrew,
            paramInjectThrew,
        ];

        // 5. GC pressure across 400 sequential awaits inside a single async loop
        async function gcStress() {
            let acc = 0;
            for (let i = 1; i <= 400; i++) {
                const tmp = { i, arr: [i, i + 1] };
                acc += await Promise.resolve(tmp.i);
            }
            return acc;
        }

        Promise.all([
            new Worker("W").compute(41),
            Worker.twice(Promise.resolve(21)),
            obj.run(Promise.resolve(9)),
            singleArrow(Promise.resolve(5)),
            parenArrow(Promise.resolve(3)),
            withTryCatch(false),
            withTryCatch(true),
            badParam().catch(e => e.name + ":" + e.message),
            shortCircuit(),
            dynFn(Promise.resolve(6), Promise.resolve(7)),
            gcStress(),
        ]).then(res => { out.results = res; });

        globalThis.__asyncOut = () => JSON.stringify(out);
        "#,
        "globalThis.__asyncOut()",
    ]);
    assert_eq!(
        replies[1],
        r#"{"ticks":["a1","a2:1","t1","t2"],"intrinsics":["AsyncFunction",1,true,"[object AsyncFunction]",false,"anonymous",true,true],"finOk":"try,ok:7,fin:done","finFail":"try,catch:boom,fin:done","results":["base/W:42",42,"O9",15,8,"try,ok:7","try,catch:boom:recovered","RangeError:bad-default",64,42,80200]}"#
    );
}

#[test]
fn es2018_async_generators_for_await_of_yield_star_and_close_semantics() {
    let replies = eval_batch(&[
        r#"
        const out = {};

        // 1. Basic async function*, yield awaits promises, return awaits promises, queued next()
        async function* counter(n) {
            for (let i = 1; i <= n; i++) {
                const extra = yield Promise.resolve(i * 10);
                if (extra) yield extra;
            }
            return Promise.resolve("end");
        }
        const g1 = counter(2);
        // Queue three calls concurrently before any microtask settles!
        const p1 = g1.next();
        const p2 = g1.next(99);
        const p3 = g1.next();
        const p4 = g1.next();
        const p5 = g1.next();

        // 2. AsyncGenerator.prototype.return(promise) awaits promise BEFORE finally runs
        const retLog = [];
        async function* withFinally() {
            try {
                yield 1;
                yield 2;
            } finally {
                retLog.push("finally");
            }
        }
        const g2 = withFinally();
        let resolveRet;
        const retPromiseArg = new Promise(r => { resolveRet = r; });
        const g2Seq = (async () => {
            const first = await g2.next();
            const rp = g2.return(retPromiseArg);
            retLog.push("before-resolve");
            resolveRet(777);
            const second = await rp;
            const third = await g2.next();
            return [first, second, third, retLog];
        })();

        // 3. SuspendedStart return(promise) & throw(err) + invalid receiver rejects Promise (no sync throw!)
        async function* neverBody() { out.neverRan = true; yield 1; }
        const g3 = neverBody();
        const g4 = neverBody();
        const AsyncGenProto = Object.getPrototypeOf(g3);
        const badRecv = AsyncGenProto.next.call({}).catch(e => e instanceof TypeError);

        // 4. `for await (const x of ...)` over:
        //    (a) async generator
        //    (b) sync iterable of Promises (`AsyncFromSyncIterator`)
        //    (c) custom `[Symbol.asyncIterator]` with AsyncIteratorClose on break & throw
        const forAwaitTest = (async () => {
            const a = [];
            for await (const x of counter(3)) a.push(x);

            const b = [];
            for await (const x of [Promise.resolve("p"), "q", Promise.resolve("r")]) b.push(x);

            let breakClosed = false;
            let valueAccessedAfterDone = false;
            const custom = {
                [Symbol.asyncIterator]() {
                    let i = 0;
                    return {
                        next() {
                            if (i < 5) return Promise.resolve({ value: ++i, done: false });
                            return Promise.resolve({
                                done: true,
                                get value() { valueAccessedAfterDone = true; return 0; }
                            });
                        },
                        return() {
                            breakClosed = true;
                            return Promise.resolve({ value: undefined, done: true });
                        }
                    };
                }
            };
            const c = [];
            for await (const x of custom) {
                c.push(x);
                if (x === 2) break;
            }
            // Also run custom to completion to verify `.value` is NOT read on `done: true`
            const cAll = [];
            for await (const x of custom) cAll.push(x);

            // Original throw must win over AsyncIteratorClose rejection!
            let throwClosed = false;
            const errIter = {
                [Symbol.asyncIterator]() {
                    return {
                        next() { return Promise.resolve({ value: 1, done: false }); },
                        return() { throwClosed = true; return Promise.reject(new Error("close-err")); }
                    };
                }
            };
            let caught = "";
            try {
                for await (const x of errIter) {
                    throw new Error("body-err:" + x);
                }
            } catch (e) {
                caught = e.message;
            }

            // ES2022 AsyncFromSyncIterator closes sync iterator when awaited value rejects!
            let syncClosedOnRej = false;
            const syncRej = {
                [Symbol.iterator]() {
                    return {
                        next() { return { value: Promise.reject("val-rej"), done: false }; },
                        return() { syncClosedOnRej = true; return { value: undefined, done: true }; }
                    };
                }
            };
            let syncCaught = "";
            try {
                for await (const x of syncRej) {}
            } catch (e) {
                syncCaught = e;
            }

            return { a, b, c, breakClosed, cAll, valueAccessedAfterDone, throwClosed, caught, syncClosedOnRej, syncCaught };
        })();

        // 5. `yield*` inside `async function*` over both async generator & sync array of promises
        async function* innerAg() {
            yield Promise.resolve("i1");
            yield Promise.resolve("i2");
            return "inner-ret";
        }
        async function* outerAg() {
            const r = yield* innerAg();
            yield r;
            yield* [Promise.resolve("s1"), "s2"];
        }
        const yieldStarTest = (async () => {
            const vals = [];
            for await (const v of outerAg()) vals.push(v);
            return vals;
        })();

        // 6. AsyncGeneratorFunction intrinsic, AsyncIteratorPrototype, toStringTags
        const AsyncGenFn = Object.getPrototypeOf(async function* () {}).constructor;
        const dynAg = AsyncGenFn("x", "yield await x; yield (await x) + 1;");
        const AsyncIterProto = Object.getPrototypeOf(AsyncGenProto);
        out.intrinsics = [
            AsyncGenFn.name,
            AsyncGenFn.length,
            Object.getPrototypeOf(AsyncGenFn) === Function,
            Object.prototype.toString.call(counter),
            Object.prototype.toString.call(g1),
            g1[Symbol.asyncIterator]() === g1,
            typeof AsyncIterProto[Symbol.asyncIterator],
            dynAg.name,
        ];
        const dynTest = (async () => {
            const vals = [];
            for await (const v of dynAg(Promise.resolve(50))) vals.push(v);
            return vals;
        })();

        Promise.all([
            Promise.all([p1, p2, p3, p4, p5]),
            g2Seq,
            g3.return(Promise.resolve("early")),
            g4.throw("early-err").catch(e => "rej:" + e),
            badRecv,
            forAwaitTest,
            yieldStarTest,
            dynTest,
        ]).then(res => { out.results = res; });

        // 7. Regression: repeated synchronous `PromiseResolve` throw inside `await` must stay
        //    strictly iterative (zero stack/ShadowStack growth) + GC churn over queued async gen!
        const broken = Promise.resolve(1);
        Object.defineProperty(broken, "constructor", {
            get() { throw new Error("bp"); }
        });
        async function brokenLoopFn() {
            let caught = 0;
            for (let i = 0; i < 600; i++) {
                try { await broken; } catch (e) { if (e.message === "bp") caught++; }
            }
            return caught;
        }
        async function* brokenLoopGen() {
            let caught = 0;
            for (let i = 0; i < 600; i++) {
                try { await broken; } catch (e) { if (e.message === "bp") caught++; }
            }
            yield caught;
        }
        async function* gcBatchGen() {
            for (let i = 0; i < 150; i++) {
                const junk = { i, arr: [i, i + 1, i + 2] };
                yield junk.i;
            }
        }
        const gBatch = gcBatchGen();
        const batchPromises = [];
        for (let i = 0; i < 150; i++) batchPromises.push(gBatch.next());
        Promise.all([
            brokenLoopFn(),
            brokenLoopGen().next().then(r => r.value),
            Promise.all(batchPromises).then(rs => rs.reduce((a, r) => a + r.value, 0)),
        ]).then(res => { out.stress = res; });

        globalThis.__asyncGenOut = () => JSON.stringify(out);
        "#,
        "globalThis.__asyncGenOut()",
    ]);
    assert_eq!(
        replies[1],
        r#"{"intrinsics":["AsyncGeneratorFunction",1,true,"[object AsyncGeneratorFunction]","[object AsyncGenerator]",true,"function","anonymous"],"results":[[{"value":10,"done":false},{"value":99,"done":false},{"value":20,"done":false},{"value":"end","done":true},{"done":true}],[{"value":1,"done":false},{"value":777,"done":true},{"done":true},["before-resolve","finally"]],{"value":"early","done":true},"rej:early-err",true,{"a":[10,20,30],"b":["p","q","r"],"c":[1,2],"breakClosed":true,"cAll":[1,2,3,4,5],"valueAccessedAfterDone":false,"throwClosed":true,"caught":"body-err:1","syncClosedOnRej":true,"syncCaught":"val-rej"},["i1","i2","inner-ret","s1","s2"],[50,51]],"stress":[600,600,11175]}"#
    );
}

#[test]
fn wtf16_js_string_storage_surrogates_and_codepoints() {
    let out = eval_one(
        r#"
        // 1. Astral characters have UTF-16 length 2, O(1) code-unit indexing, and codePointAt
        const grin = "\u{1F600}";
        const astralOk =
            grin.length === 2 &&
            grin.charCodeAt(0) === 0xD83D &&
            grin.charCodeAt(1) === 0xDE00 &&
            grin.codePointAt(0) === 0x1F600 &&
            grin.codePointAt(1) === 0xDE00 &&
            grin.codePointAt(2) === undefined &&
            grin[0].charCodeAt(0) === 0xD83D &&
            grin[1].charCodeAt(0) === 0xDE00 &&
            String.fromCodePoint(0x1F600, 65) === grin + "A" &&
            String.fromCharCode(0xD83D, 0xDE00) === grin;

        // 2. Lone surrogates preserved losslessly through literals, templates, concat, slice, Map, JSON
        const loneHi = "\uD800";
        const loneLo = "\uDC00";
        const paired = loneHi + loneLo;
        const tpl = `a${loneHi}b`;
        const m = new Map([[loneHi, 1], [loneLo, 2], ["\uFFFD", 3]]);
        const loneOk =
            loneHi.length === 1 &&
            loneHi.charCodeAt(0) === 0xD800 &&
            loneLo.charCodeAt(0) === 0xDC00 &&
            loneHi !== loneLo &&
            loneHi !== "\uFFFD" &&
            paired.length === 2 &&
            paired.codePointAt(0) === 0x10000 &&
            tpl.length === 3 &&
            tpl.charCodeAt(1) === 0xD800 &&
            tpl.slice(1, 2) === loneHi &&
            tpl.indexOf(loneHi) === 1 &&
            tpl.lastIndexOf(loneHi) === 1 &&
            tpl.includes(loneHi) &&
            tpl.startsWith(loneHi, 1) &&
            tpl.endsWith(loneHi, 2) &&
            m.get(loneHi) === 1 &&
            m.get(loneLo) === 2 &&
            m.get("\uFFFD") === 3;

        // 3. ES2019 well-formed JSON.stringify + JSON.parse surrogate preservation
        const jsonOk =
            JSON.stringify(loneHi) === '"\\ud800"' &&
            JSON.stringify(loneLo) === '"\\udc00"' &&
            JSON.stringify(paired) === '"' + paired + '"' &&
            JSON.parse('"\\ud800"').charCodeAt(0) === 0xD800 &&
            JSON.parse('"\\ud83d\\ude00"') === grin;

        // 4. UTF-16 code-unit lexicographic comparison (0xD83D < 0xE000, whereas UTF-8 would invert!)
        const cmpOk =
            (grin < "\uE000") === true &&
            ("\uE000" < grin) === false &&
            (loneHi < "\uE000") === true;

        // 5. StringIterator yields full surrogate pairs as 2-unit strings and lone surrogates as 1-unit
        const iterItems = [..."A" + grin + loneHi + "Z"];
        const iterOk =
            iterItems.length === 4 &&
            iterItems[0] === "A" &&
            iterItems[1] === grin &&
            iterItems[2] === loneHi &&
            iterItems[3] === "Z";

        // 6. String.fromCodePoint range validation
        let cpErr = false;
        try { String.fromCodePoint(0x110000); } catch (e) { cpErr = e instanceof RangeError; }

        // 7. RegExp over lone surrogates & astral strings
        const rxOk =
            /^\uD800$/.test(loneHi) === true &&
            /^.$/u.exec(grin)[0] === grin &&
            grin.slice(0, 1).charCodeAt(0) === 0xD83D;

        JSON.stringify([astralOk, loneOk, jsonOk, cmpOk, iterOk, cpErr, rxOk]);
        "#,
    );
    assert_eq!(out, "[true,true,true,true,true,true,true]");
}

#[test]
fn es6_proxy_and_reflect_full_mop_and_invariants() {
    let out = eval_one(
        r#"
        // 1. All 13 Proxy traps + Reflect forwarding
        const log = [];
        const target = function (x, y) { this.sum = x + y; return x * y; };
        target.a = 10;
        const p = new Proxy(target, {
            getPrototypeOf(t) { log.push("getProto"); return Reflect.getPrototypeOf(t); },
            setPrototypeOf(t, proto) { log.push("setProto"); return Reflect.setPrototypeOf(t, proto); },
            isExtensible(t) { log.push("isExt"); return Reflect.isExtensible(t); },
            preventExtensions(t) { log.push("prevExt"); return Reflect.preventExtensions(t); },
            getOwnPropertyDescriptor(t, k) { log.push("getDesc:" + String(k)); return Reflect.getOwnPropertyDescriptor(t, k); },
            defineProperty(t, k, d) { log.push("defProp:" + String(k)); return Reflect.defineProperty(t, k, d); },
            has(t, k) { log.push("has:" + String(k)); return Reflect.has(t, k); },
            get(t, k, r) { log.push("get:" + String(k)); return Reflect.get(t, k, r); },
            set(t, k, v, r) { log.push("set:" + String(k)); return Reflect.set(t, k, v, r); },
            deleteProperty(t, k) { log.push("del:" + String(k)); return Reflect.deleteProperty(t, k); },
            ownKeys(t) { log.push("ownKeys"); return Reflect.ownKeys(t); },
            apply(t, thisArg, args) { log.push("apply"); return Reflect.apply(t, thisArg, args); },
            construct(t, args, nt) { log.push("construct"); return Reflect.construct(t, args, nt); },
        });

        const getA = p.a;
        p.b = 20;
        const hasB = "b" in p;
        const delB = delete p.b;
        const keys = Object.keys(p);
        const callRes = p(6, 7);
        const ctorRes = new p(3, 4);
        const descA = Object.getOwnPropertyDescriptor(p, "a");
        Object.defineProperty(p, "c", { value: 30, enumerable: true, configurable: true, writable: true });
        const protoOk = Object.getPrototypeOf(p) === Function.prototype;
        const extBefore = Object.isExtensible(p);
        Object.preventExtensions(p);
        const extAfter = Object.isExtensible(p);

        const trapsOk =
            typeof p === "function" &&
            getA === 10 &&
            hasB === true &&
            delB === true &&
            keys.includes("a") &&
            callRes === 42 &&
            ctorRes.sum === 7 &&
            descA.value === 10 &&
            p.c === 30 &&
            protoOk &&
            extBefore === true &&
            extAfter === false &&
            log.includes("get:a") &&
            log.includes("set:b") &&
            log.includes("has:b") &&
            log.includes("del:b") &&
            log.includes("ownKeys") &&
            log.includes("apply") &&
            log.includes("construct") &&
            log.includes("getDesc:a") &&
            log.includes("defProp:c") &&
            log.includes("getProto") &&
            log.includes("isExt") &&
            log.includes("prevExt");

        // 2. Proxy.revocable + revoked TypeError + Array.isArray unwrap
        const rev = Proxy.revocable([1, 2], {});
        const arrBefore = Array.isArray(rev.proxy);
        rev.revoke();
        rev.revoke(); // idempotent
        let revGetErr = false, revIsArrErr = false;
        try { rev.proxy.x; } catch (e) { revGetErr = e instanceof TypeError; }
        try { Array.isArray(rev.proxy); } catch (e) { revIsArrErr = e instanceof TypeError; }
        const revOk = arrBefore && revGetErr && revIsArrErr;

        // 3. Proxy invariants enforcement
        const frozen = Object.freeze({ fixed: 99 });
        const badProxy = new Proxy(frozen, {
            get() { return 100; },
            has() { return false; },
            deleteProperty() { return true; },
            isExtensible() { return true; },
            ownKeys() { return []; },
        });
        let invGet = false, invHas = false, invDel = false, invExt = false, invKeys = false;
        try { badProxy.fixed; } catch (e) { invGet = e instanceof TypeError; }
        try { "fixed" in badProxy; } catch (e) { invHas = e instanceof TypeError; }
        try { delete badProxy.fixed; } catch (e) { invDel = e instanceof TypeError; }
        try { Object.isExtensible(badProxy); } catch (e) { invExt = e instanceof TypeError; }
        try { Reflect.ownKeys(badProxy); } catch (e) { invKeys = e instanceof TypeError; }
        const invOk = invGet && invHas && invDel && invExt && invKeys;

        // 4. Reflect.construct with custom newTarget + Reflect.get/set receiver + Reflect.toStringTag
        function Base(v) { this.v = v; }
        function Sub() {}
        Sub.prototype.tag = "sub";
        const inst = Reflect.construct(Base, [55], Sub);
        const recObj = { get x() { return this.y * 2; }, set x(v) { this.y = v + 1; }, y: 3 };
        const altRec = { y: 10 };
        const reflGetRec = Reflect.get(recObj, "x", altRec);
        Reflect.set(recObj, "x", 20, altRec);
        const reflOk =
            inst instanceof Sub &&
            inst.v === 55 &&
            inst.tag === "sub" &&
            reflGetRec === 20 &&
            altRec.y === 21 &&
            Object.prototype.toString.call(Reflect) === "[object Reflect]";

        // 5. Proxy as prototype, for..in, JSON.stringify, Proxy() without new
        const protoProxy = new Proxy({ inherited: 123 }, {
            get(t, k, r) { return k === "magic" ? r.own + 1 : Reflect.get(t, k, r); }
        });
        const child = Object.create(protoProxy);
        child.own = 41;
        const forInCollected = [];
        for (const k in child) forInCollected.push(k);
        let noNewErr = false;
        try { Proxy({}, {}); } catch (e) { noNewErr = e instanceof TypeError; }
        const miscOk =
            child.magic === 42 &&
            child.inherited === 123 &&
            forInCollected.includes("own") &&
            forInCollected.includes("inherited") &&
            JSON.stringify(new Proxy({ a: 1, b: 2 }, {})) === '{"a":1,"b":2}' &&
            noNewErr;

        JSON.stringify([trapsOk, revOk, invOk, reflOk, miscOk]);
        "#,
    );
    assert_eq!(out, "[true,true,true,true,true]");
}

#[test]
fn es6_weakmap_weakset_and_ephemeron_gc() {
    let out = eval_one(
        r#"
        // 1. WeakMap basic ops, iterable constructor, ES2023 non-registered Symbol keys
        const k1 = { id: 1 };
        const k2 = { id: 2 };
        const symLocal = Symbol("local");
        const symReg = Symbol.for("registered");
        const wm = new WeakMap([[k1, "one"], [symLocal, "sym"]]);
        wm.set(k2, "two");
        const wmBasic =
            wm.get(k1) === "one" &&
            wm.get(k2) === "two" &&
            wm.get(symLocal) === "sym" &&
            wm.has(k1) === true &&
            wm.has(123) === false &&
            wm.get(123) === undefined &&
            wm.delete(k1) === true &&
            wm.delete(k1) === false &&
            wm.has(k1) === false &&
            Object.prototype.toString.call(wm) === "[object WeakMap]";

        // Invalid keys throw TypeError on set/add (including registered symbols!)
        let primErr = false, regSymErr = false, noNewWm = false;
        try { wm.set(42, "bad"); } catch (e) { primErr = e instanceof TypeError; }
        try { wm.set(symReg, "bad"); } catch (e) { regSymErr = e instanceof TypeError; }
        try { WeakMap(); } catch (e) { noNewWm = e instanceof TypeError; }

        // 2. WeakSet basic ops + iterable constructor + invalid key rejection
        const ws = new WeakSet([k1, k2, symLocal]);
        const wsBasic =
            ws.has(k1) === true &&
            ws.has(symLocal) === true &&
            ws.has("str") === false &&
            ws.delete(k2) === true &&
            ws.has(k2) === false &&
            ws.add(k2) === ws &&
            ws.has(k2) === true &&
            Object.prototype.toString.call(ws) === "[object WeakSet]";
        let wsBadErr = false, wsRegSymErr = false, noNewWs = false;
        try { ws.add(null); } catch (e) { wsBadErr = e instanceof TypeError; }
        try { ws.add(symReg); } catch (e) { wsRegSymErr = e instanceof TypeError; }
        try { WeakSet(); } catch (e) { noNewWs = e instanceof TypeError; }

        // 3. GC churn over 4,000 unreachable ephemeron key<->value cycles must not leak or corrupt live keys
        for (let i = 0; i < 4000; i++) {
            const tempKey = { i };
            const tempVal = { back: tempKey, data: [i, i + 1] };
            wm.set(tempKey, tempVal);
            ws.add(tempKey);
        }
        const liveAfterGc = wm.get(k2) === "two" && wm.get(symLocal) === "sym" && ws.has(k1) && ws.has(symLocal);

        JSON.stringify([
            wmBasic, primErr, regSymErr, noNewWm,
            wsBasic, wsBadErr, wsRegSymErr, noNewWs,
            liveAfterGc
        ]);
        "#,
    );
    assert_eq!(out, "[true,true,true,true,true,true,true,true,true]");
}

#[test]
fn es2020_bigint_arithmetic_bitwise_and_comparisons() {
    let out = eval_one(
        r#"
        // 1. Literals (decimal, hex, binary, octal, separators) + typeof + huge precision
        const a = 123_456_789_012_345_678_901_234_567_890n;
        const b = 987_654_321_098_765_432_109_876_543_210n;
        const litOk =
            typeof a === "bigint" &&
            0xff_ffn === 65535n &&
            0b1010_0101n === 165n &&
            0o77_7n === 511n &&
            (a + b).toString() === "1111111110111111111011111111100" &&
            (b - a).toString() === "864197532086419753208641975320" &&
            (a * b).toString() === "121932631137021795226185032733622923332237463801111263526900" &&
            (b / a) === 8n &&
            (b % a).toString() === "9000000000900000000090" &&
            (-10n / 3n) === -3n &&
            (-10n % 3n) === -1n &&
            (2n ** 128n).toString(16) === "100000000000000000000000000000000";

        // 2. Two's complement bitwise ops & shifts (including negative shifts & ++)
        let cnt = 9n;
        const post = cnt++;
        const pre = ++cnt;
        const bitOk =
            (~0n) === -1n &&
            (~(-1n)) === 0n &&
            ((-5n) & 3n) === 3n &&
            ((-5n) | 2n) === -5n &&
            ((-5n) ^ 3n) === -8n &&
            (1n << 100n) === (2n ** 100n) &&
            ((1n << 100n) >> 100n) === 1n &&
            ((-1n) >> 1n) === -1n &&
            ((-5n) >> 1n) === -3n &&
            (16n << -2n) === 4n &&
            (4n >> -2n) === 16n &&
            post === 9n &&
            pre === 11n &&
            cnt === 11n;

        // 3. BigInt.asIntN / asUintN + BigInt() + Number(bigint) + Object(bigint)
        const apiOk =
            BigInt.asUintN(8, -1n) === 255n &&
            BigInt.asIntN(8, 255n) === -1n &&
            BigInt.asIntN(64, 2n ** 63n) === -(2n ** 63n) &&
            BigInt.asUintN(0, 123n) === 0n &&
            BigInt("  0x10 ") === 16n &&
            BigInt("") === 0n &&
            BigInt(true) === 1n &&
            BigInt(false) === 0n &&
            BigInt(42) === 42n &&
            Number(9007199254740991n) === 9007199254740991 &&
            Number(2n ** 1025n) === Infinity &&
            Object.prototype.toString.call(1n) === "[object BigInt]" &&
            (255n).toString(16) === "ff" &&
            Object(10n).valueOf() === 10n &&
            (Boolean(0n) === false) &&
            (Boolean(1n) === true);

        // 4. Exact mixed equality & relational comparisons with Number and String
        const cmpOk =
            (1n == 1) === true &&
            (1n === 1) === false &&
            (0n == -0) === true &&
            (1n == "1") === true &&
            (1n == 1.5) === false &&
            (9007199254740993n == 9007199254740992) === false &&
            (9007199254740993n > 9007199254740992) === true &&
            (1n < 1.5) === true &&
            (1.5 < 2n) === true &&
            (1n < Infinity) === true &&
            (1n > -Infinity) === true &&
            (1n < NaN) === false &&
            (1n > NaN) === false &&
            new Set([1n, 1, 1n]).size === 2 &&
            new Map([[1n, "bi"], [1, "num"]]).get(1n) === "bi";

        // 5. Strict TypeErrors / RangeErrors (mixing, unary +, >>>, div 0n, neg exp, new BigInt, JSON)
        let mixAdd = false, unaryPos = false, ushrErr = false, divZero = false;
        let negPow = false, newErr = false, jsonErr = false, floatBi = false;
        try { 1n + 1; } catch (e) { mixAdd = e instanceof TypeError; }
        try { +1n; } catch (e) { unaryPos = e instanceof TypeError; }
        try { 1n >>> 1n; } catch (e) { ushrErr = e instanceof TypeError; }
        try { 1n / 0n; } catch (e) { divZero = e instanceof RangeError; }
        try { 2n ** -1n; } catch (e) { negPow = e instanceof RangeError; }
        try { new BigInt(1); } catch (e) { newErr = e instanceof TypeError; }
        try { JSON.stringify(1n); } catch (e) { jsonErr = e instanceof TypeError; }
        try { BigInt(1.5); } catch (e) { floatBi = e instanceof RangeError; }
        const errsOk = mixAdd && unaryPos && ushrErr && divZero && negPow && newErr && jsonErr && floatBi;

        JSON.stringify([litOk, bitOk, apiOk, cmpOk, errsOk]);
        "#,
    );
    assert_eq!(out, "[true,true,true,true,true]");
}

#[test]
fn es_date_builtin_clock_calendar_and_parsing() {
    let out = eval_one(
        r#"
        // 1. Date.now() / new Date() backed by OP_CLOCK_NOW UTC wall clock
        const nowMs = Date.now();
        const nowDate = new Date();
        const clockOk =
            typeof nowMs === "number" &&
            nowMs > 1_700_000_000_000 &&
            Math.abs(nowDate.getTime() - nowMs) < 5000 &&
            typeof Date() === "string" &&
            nowDate.getTimezoneOffset() === 0 &&
            Object.prototype.toString.call(nowDate) === "[object Date]";

        // 2. Calendar math, leap years, UTC constructors, getters & setters
        const d0 = new Date(0);
        const leap = new Date(Date.UTC(2000, 1, 29, 12, 34, 56, 789));
        const preEpoch = new Date("1969-12-31T23:59:59.500Z");
        const calOk =
            d0.toISOString() === "1970-01-01T00:00:00.000Z" &&
            d0.toUTCString() === "Thu, 01 Jan 1970 00:00:00 GMT" &&
            d0.getUTCDay() === 4 &&
            leap.getUTCFullYear() === 2000 &&
            leap.getUTCMonth() === 1 &&
            leap.getUTCDate() === 29 &&
            leap.getUTCDay() === 2 &&
            leap.getUTCHours() === 12 &&
            leap.getUTCMinutes() === 34 &&
            leap.getUTCSeconds() === 56 &&
            leap.getUTCMilliseconds() === 789 &&
            leap.toISOString() === "2000-02-29T12:34:56.789Z" &&
            preEpoch.getTime() === -500 &&
            preEpoch.getUTCFullYear() === 1969 &&
            preEpoch.getUTCMonth() === 11 &&
            preEpoch.getUTCDate() === 31 &&
            preEpoch.getUTCMilliseconds() === 500;

        // 3. Setters + rollover + invalid date / TimeClip + toJSON + Symbol.toPrimitive
        const m = new Date(Date.UTC(2024, 0, 31, 0, 0, 0, 0));
        m.setUTCMonth(1, 29);
        m.setUTCHours(25, 30, 15, 250); // rolls over into March 1
        const inv = new Date(8.64e15 + 1);
        let isoErr = false;
        try { inv.toISOString(); } catch (e) { isoErr = e instanceof RangeError; }
        const mutOk =
            m.toISOString() === "2024-03-01T01:30:15.250Z" &&
            Number.isNaN(inv.getTime()) &&
            inv.toString() === "Invalid Date" &&
            inv.toJSON() === null &&
            JSON.stringify(d0) === '"1970-01-01T00:00:00.000Z"' &&
            isoErr &&
            (d0 + "") === d0.toString() &&
            (+d0) === 0 &&
            (new Date(Date.UTC(2026, 5, 1)) - new Date(Date.UTC(2026, 5, 1))) === 0;

        // 4. Date.parse ISO-8601 (tz offsets, extended years) + RFC 2822 round-trip
        const parseOk =
            Date.parse("2026-12-16T14:30:00+02:00") === Date.UTC(2026, 11, 16, 12, 30, 0) &&
            Date.parse("2026-12-16") === Date.UTC(2026, 11, 16) &&
            Date.parse(d0.toUTCString()) === 0 &&
            Date.parse(leap.toString()) === Date.UTC(2000, 1, 29, 12, 34, 56) &&
            new Date(Date.UTC(99, 0, 1)).getUTCFullYear() === 1999 &&
            new Date("+010000-01-01T00:00:00.000Z").toISOString() === "+010000-01-01T00:00:00.000Z";

        JSON.stringify([clockOk, calOk, mutOk, parseOk]);
        "#,
    );
    assert_eq!(out, "[true,true,true,true]");
}

#[test]
fn es_arraybuffer_dataview_and_all_typed_arrays() {
    let out = eval_one(
        r#"
        // 1. ArrayBuffer + DataView endianness + all 10 getter/setter pairs
        const ab = new ArrayBuffer(16);
        const dv = new DataView(ab, 2, 14);
        dv.setInt16(0, -1234, false); // big-endian
        dv.setUint32(2, 0x12345678, true); // little-endian
        dv.setFloat32(6, 3.5, true);
        const ab2 = new ArrayBuffer(16);
        const dv2 = new DataView(ab2);
        dv2.setFloat64(0, Math.PI, false);
        dv2.setBigInt64(8, -9007199254740995n, true);
        const dvOk =
            ab.byteLength === 16 &&
            ArrayBuffer.isView(dv) === true &&
            ArrayBuffer.isView(ab) === false &&
            dv.buffer === ab &&
            dv.byteOffset === 2 &&
            dv.byteLength === 14 &&
            dv.getInt16(0, false) === -1234 &&
            dv.getUint8(0) === 0xFB &&
            dv.getUint32(2, true) === 0x12345678 &&
            dv.getFloat32(6, true) === 3.5 &&
            dv2.getFloat64(0, false) === Math.PI &&
            dv2.getBigInt64(8, true) === -9007199254740995n &&
            ab.slice(2, 4).byteLength === 2 &&
            Object.prototype.toString.call(ab) === "[object ArrayBuffer]" &&
            Object.prototype.toString.call(dv) === "[object DataView]";

        // 2. Shared backing buffer aliasing across TypedArrays + Uint8Clamped ties-to-even
        const shared = new ArrayBuffer(8);
        const u8 = new Uint8Array(shared);
        const u32 = new Uint32Array(shared);
        u32[0] = 0x04030201;
        const clamped = new Uint8ClampedArray([-5, 0.5, 1.5, 2.5, 300, NaN]);
        const aliasOk =
            ArrayBuffer.isView(u8) &&
            u8[0] === 1 && u8[1] === 2 && u8[2] === 3 && u8[3] === 4 &&
            u8.BYTES_PER_ELEMENT === 1 &&
            Uint32Array.BYTES_PER_ELEMENT === 4 &&
            clamped[0] === 0 && clamped[1] === 0 && clamped[2] === 2 &&
            clamped[3] === 2 && clamped[4] === 255 && clamped[5] === 0 &&
            Object.prototype.toString.call(u8) === "[object Uint8Array]" &&
            Object.prototype.toString.call(clamped) === "[object Uint8ClampedArray]" &&
            Object.getPrototypeOf(Uint8Array) === Object.getPrototypeOf(Float64Array);

        // 3. All 11 TypedArray constructors + BigInt64Array / BigUint64Array
        const i8 = new Int8Array([-128, 127, 128]);
        const i16 = new Int16Array([-32768, 32767]);
        const u16 = new Uint16Array([0, 65535]);
        const i32 = new Int32Array([-2147483648, 2147483647]);
        const f32 = new Float32Array([1.5, -2.5]);
        const f64 = new Float64Array([Math.E, -0, NaN]);
        const bi64 = new BigInt64Array([-1n, 2n ** 62n]);
        const bu64 = new BigUint64Array([-1n, 42n]);
        const all11Ok =
            i8[0] === -128 && i8[2] === -128 &&
            i16[0] === -32768 && u16[1] === 65535 &&
            i32[0] === -2147483648 && f32[0] === 1.5 &&
            f64[0] === Math.E && Number.isNaN(f64[2]) &&
            bi64[0] === -1n && bi64[1] === (2n ** 62n) &&
            bu64[0] === ((1n << 64n) - 1n) && bu64[1] === 42n;

        // 4. Prototype methods: set (overlapping!), subarray, slice, fill, copyWithin, sort, map/filter/reduce, iterators
        const a = Int32Array.of(10, 2, 100, -5, 3);
        const sorted = a.slice().sort(); // numeric sort: -5, 2, 3, 10, 100!
        const sub = a.subarray(1, 4);
        sub[0] = 99; // aliases `a[1]`!
        const overlap = Uint8Array.from([1, 2, 3, 4, 5]);
        overlap.set(overlap.subarray(0, 3), 2); // [1, 2, 1, 2, 3]
        const cw = Uint8Array.from([1, 2, 3, 4, 5]).copyWithin(0, 3); // [4, 5, 3, 4, 5]
        const mapped = Uint16Array.from([1, 2, 3], x => x * 10);
        const filtered = mapped.filter(x => x >= 20);
        const sum = filtered.reduce((acc, x) => acc + x, 0);
        const spread = [...filtered];
        const methodsOk =
            sorted.join(",") === "-5,2,3,10,100" &&
            a[1] === 99 &&
            overlap.join(",") === "1,2,1,2,3" &&
            cw.join(",") === "4,5,3,4,5" &&
            mapped.join(",") === "10,20,30" &&
            filtered.join(",") === "20,30" &&
            sum === 50 &&
            spread.join(",") === "20,30" &&
            filtered.at(-1) === 30 &&
            filtered.includes(20) === true &&
            filtered.indexOf(30) === 1 &&
            filtered.reverse().join(",") === "30,20" &&
            filtered.fill(7).join(",") === "7,7" &&
            Object.keys(filtered).join(",") === "0,1" &&
            ("0" in filtered) === true &&
            ("2" in filtered) === false;

        // 5. Bounds & type errors
        let dvOob = false, alignErr = false, mixBi = false;
        try { dv.getInt32(12); } catch (e) { dvOob = e instanceof RangeError; }
        try { new Int32Array(ab, 3); } catch (e) { alignErr = e instanceof RangeError; }
        try { new BigInt64Array(new Uint8Array(2)); } catch (e) { mixBi = e instanceof TypeError; }
        const errsOk = dvOob && alignErr && mixBi;

        JSON.stringify([dvOk, aliasOk, all11Ok, methodsOk, errsOk]);
        "#,
    );
    assert_eq!(out, "[true,true,true,true,true]");
}

#[test]
fn es_new_target_tagged_templates_and_direct_eval() {
    let out = eval_one(
        r#"
        // 1. new.target in calls, constructors, derived classes, Reflect.construct, arrows, and SyntaxError
        function Foo() {
            this.nt = new.target;
            this.arrow = () => new.target;
        }
        const callNt = (function f() { return new.target; })();
        const fooInst = new Foo();
        const escapedArrow = fooInst.arrow;
        class Base {
            constructor() {
                this.seen = new.target;
                this.fromEval = eval("new.target");
            }
        }
        class Sub extends Base {}
        const subInst = new Sub();
        const reflInst = Reflect.construct(Base, [], Sub);
        let topLevelNtErr = false;
        try { (0, eval)("new.target"); } catch (e) { topLevelNtErr = e instanceof SyntaxError; }
        const ntOk =
            callNt === undefined &&
            fooInst.nt === Foo &&
            escapedArrow() === Foo &&
            subInst.seen === Sub &&
            subInst.fromEval === Sub &&
            reflInst.seen === Sub &&
            topLevelNtErr;

        // 2. Tagged templates: cooked/raw, frozen identity cache, receiver `this`, ES2018 invalid escape, String.raw
        const seenSites = [];
        function collect(strings, ...vals) {
            seenSites.push(strings);
            return [strings[0], strings.raw[0], vals.join(",")];
        }
        const r1 = collect`a\nb${10 + 1}c`;
        const r2 = (function loop() {
            const arr = [];
            for (let i = 0; i < 2; i++) {
                arr.push((s => s)`cached\t${i}`);
            }
            return arr;
        })();
        const receiver = {
            prefix: "R:",
            tag(s, v) { return this.prefix + s[0] + v + s[1]; }
        };
        const methodRes = receiver.tag`x=${42}!`;
        const badEsc = ((s) => [s[0] === undefined, s.raw[0] === "\\u{xyz}", Object.isFrozen(s), Object.isFrozen(s.raw)])`\u{xyz}`;
        let untaggedBadEscErr = false;
        try { (0, eval)("`\\u{xyz}`"); } catch (e) { untaggedBadEscErr = e instanceof SyntaxError; }
        const rawRes = String.raw`Hi\n${2 + 3}\t!`;
        const rawObj = String.raw({ raw: ["a", "b", "c"] }, 1, 2);
        const tagOk =
            r1[0] === "a\nb" &&
            r1[1] === "a\\nb" &&
            r1[2] === "11" &&
            r2[0] === r2[1] &&
            Object.isFrozen(seenSites[0]) &&
            Object.isFrozen(seenSites[0].raw) &&
            methodRes === "R:x=42!" &&
            badEsc[0] && badEsc[1] && badEsc[2] && badEsc[3] &&
            untaggedBadEscErr &&
            rawRes === "Hi\\n5\\t!" &&
            rawObj === "a1b2c";

        // 3. Direct eval lexical scoping (sloppy + strict + block var hoisting + shadowing + indirect eval + this)
        function sloppyScope(a) {
            let b = 20;
            const c = 3;
            {
                let inner = 7;
                eval("var hoisted = a + b + c + inner; b = 100;");
            }
            return [a, b, hoisted, typeof hoisted];
        }
        const sloppyRes = sloppyScope(10);
        const noGlobalLeak = typeof hoisted === "undefined";

        function strictScope(a) {
            "use strict";
            let b = 5;
            const res = eval("var secret = 99; a + b + secret");
            return [res, typeof secret];
        }
        const strictRes = strictScope(1);

        function evalSelfStrict() {
            let x = 4;
            const r = eval("'use strict'; var hidden = 77; x + hidden");
            return [r, typeof hidden];
        }
        const selfStrictRes = evalSelfStrict();

        function shadowedEval() {
            const eval = (s) => "custom:" + s;
            return eval("1+1");
        }
        globalThis.__indX = "global";
        function indirectEval() {
            let __indX = "local";
            return [(0, eval)("__indX"), eval("__indX")];
        }
        const thisObj = { v: 123, run() { return eval("this.v"); } };
        const evalOk =
            sloppyRes[0] === 10 && sloppyRes[1] === 100 && sloppyRes[2] === 40 && sloppyRes[3] === "number" &&
            noGlobalLeak &&
            strictRes[0] === 105 && strictRes[1] === "undefined" &&
            selfStrictRes[0] === 81 && selfStrictRes[1] === "undefined" &&
            shadowedEval() === "custom:1+1" &&
            indirectEval().join(",") === "global,local" &&
            thisObj.run() === 123;

        JSON.stringify([ntOk, tagOk, evalOk]);
        "#,
    );
    assert_eq!(out, "[true,true,true]");
}

#[test]
fn es2024_unicode_property_escapes_and_v_flag() {
    let out = eval_one(
        r#"
        // 1. \p{} and \P{} via linked shomado_unicode.wasm -> shomado_regexp.wasm -> shomado_js.wasm
        const pLetter = /^\p{Letter}+$/u;
        const pGreek = /^\p{Script=Greek}+$/u;
        const pScxHani = /^\p{scx=Hani}$/u;
        const pNonAscii = /^\P{ASCII}+$/u;
        const pClass = /^[\p{Lu}\p{Nd}]+$/u;
        const propOk =
            pLetter.test("HelloΩé") && !pLetter.test("Hello5") &&
            pGreek.test("αβγΩ") && !pGreek.test("abc") &&
            pScxHani.test("\u3001") &&
            pNonAscii.test("éΩ") && !pNonAscii.test("a") &&
            pClass.test("A7Z0") && !pClass.test("a7");

        // 2. ES2024 `v` flag: unicodeSets getter, flags canonical order, set ops, \q{}, string properties
        const reSub = /^[[a-z]--[aeiou]]+$/v;
        const reInt = /^[\p{ASCII}&&\p{Decimal_Number}]+$/v;
        const reQ = /[\q{a|ab|abc}]/v;
        const reFlag = /^\p{RGI_Emoji_Flag_Sequence}$/v;
        const reVFlags = /abc/gvyi;
        const reNegCi = /^[^\p{Lowercase}]$/iv;
        const reNegPCiU = /^\P{Lowercase}$/iu;
        const reNegPCiV = /^\P{Lowercase}$/iv;
        let uvErr = false, negStrErr = false, badDoubleErr = false;
        try { new RegExp("a", "uv"); } catch (e) { uvErr = e instanceof SyntaxError; }
        try { new RegExp("[^\\q{ab}]", "v"); } catch (e) { negStrErr = e instanceof SyntaxError; }
        try { new RegExp("[a&&b&&]", "v"); } catch (e) { badDoubleErr = e instanceof SyntaxError; }

        const vOk =
            reSub.unicodeSets === true && reSub.unicode === false &&
            reVFlags.flags === "givy" &&
            reSub.test("bcdfg") && !reSub.test("abe") &&
            reInt.test("0123456789") && !reInt.test("a") &&
            reQ.exec("abc")[0] === "abc" &&
            reFlag.test("\u{1F1FA}\u{1F1F8}") && !reFlag.test("US") &&
            !reNegCi.test("A") && !reNegCi.test("a") && reNegCi.test("1") &&
            reNegPCiU.test("a") === true &&
            reNegPCiV.test("a") === false &&
            uvErr && negStrErr && badDoubleErr;

        JSON.stringify([propOk, vOk]);
        "#,
    );
    assert_eq!(out, "[true,true]");
}

#[test]
fn host_timers_and_event_loop_over_op_timeout() {
    let replies = eval_batch(&[
        r#"
        const log = [];
        const t0 = Date.now();
        let elapsed = 0;

        queueMicrotask(() => log.push("micro1"));
        Promise.resolve().then(() => log.push("prom1"));

        const cancelled = setTimeout(() => log.push("NEVER"), 5);
        clearTimeout(cancelled);

        setTimeout((a, b) => {
            log.push("t1:" + (a + b));
            queueMicrotask(() => log.push("t1-micro"));
        }, 15, 20, 22);

        setTimeout(() => {
            elapsed = Date.now() - t0;
            log.push("t2");
        }, 35);

        let count = 0;
        const iv = setInterval(() => {
            count++;
            log.push("iv:" + count);
            if (count === 3) clearInterval(iv);
        }, 8);

        let badMicro = false;
        try { queueMicrotask(123); } catch (e) { badMicro = e instanceof TypeError; }

        log.push("sync");
        globalThis.__timerSummary = () => JSON.stringify({
            badMicro,
            hasSyncFirst: log[0] === "sync",
            hasMicroBeforeTimers: log[1] === "micro1" && log[2] === "prom1",
            noCancelled: !log.includes("NEVER"),
            hasT1Args: log.includes("t1:42"),
            hasT1MicroImmediatelyAfterT1: log.indexOf("t1-micro") === log.indexOf("t1:42") + 1,
            hasAll3Intervals: log.includes("iv:1") && log.includes("iv:2") && log.includes("iv:3") && !log.includes("iv:4"),
            hasT2Last: log[log.length - 1] === "t2",
            realDelayOk: elapsed >= 25,
        });
        "#,
        "globalThis.__timerSummary()",
    ]);
    assert_eq!(
        replies[1],
        r#"{"badMicro":true,"hasSyncFirst":true,"hasMicroBeforeTimers":true,"noCancelled":true,"hasT1Args":true,"hasT1MicroImmediatelyAfterT1":true,"hasAll3Intervals":true,"hasT2Last":true,"realDelayOk":true}"#
    );
}

#[test]
fn es_modules_live_bindings_cycles_reexports_and_dynamic_import() {
    let replies = common::eval_js_frames(&[
        // Register virtual module graph over framed session protocol:
        common::encode_register_module(
            "/counter.mjs",
            "export let count = 1;\nexport function inc() { count += 10; return count; }\nexport default 99;\n",
        ),
        common::encode_register_module(
            "/barrel.mjs",
            "export { count as total, inc } from './counter.mjs';\nexport * from './counter.mjs';\nexport * as counterNs from './counter.mjs';\n",
        ),
        // Mutual recursion across cyclic modules (a.mjs <-> b.mjs):
        common::encode_register_module(
            "/cyc_a.mjs",
            "import { isOdd } from './cyc_b.mjs';\nexport function isEven(n) { return n === 0 ? true : isOdd(n - 1); }\nexport const tagA = 'A:' + isOdd(3);\n",
        ),
        common::encode_register_module(
            "/cyc_b.mjs",
            "import { isEven } from './cyc_a.mjs';\nexport function isOdd(n) { return n === 0 ? false : isEven(n - 1); }\nexport const tagB = 'B:' + isEven(4);\n",
        ),
        common::encode_register_module(
            "/bad_link.mjs",
            "import { nope } from './counter.mjs';\nexport const x = nope;\n",
        ),
        common::encode_register_module("/app/leaf.mjs", "export const leafVal = 777;\n"),
        common::encode_register_module(
            "/app/caller.mjs",
            "export function loadLeafLater() {\n\
                return new Promise((resolve) => {\n\
                    setTimeout(() => import('./leaf.mjs').then(ns => resolve(ns.leafVal)), 1);\n\
                });\n\
            }\n\
            export async function loadLeafAsync() {\n\
                await 0;\n\
                const ns = await import('./leaf.mjs');\n\
                return ns.leafVal;\n\
            }\n",
        ),
        // Entry module testing live bindings, frozen namespace, immutable import error, import.meta, cycles, direct eval, failed-link retry, and async/timer dynamic import():
        common::encode_register_module(
            "/main.mjs",
            "import defVal, { count, inc } from './counter.mjs';\n\
            import * as barrel from './barrel.mjs';\n\
            import { tagA, isEven } from './cyc_a.mjs';\n\
            import { tagB } from './cyc_b.mjs';\n\
            import { loadLeafLater, loadLeafAsync } from './app/caller.mjs';\n\
            const modLocal = 5;\n\
            const before = [defVal, count, barrel.total, barrel.counterNs.count];\n\
            inc();\n\
            const after = [count, barrel.total, barrel.counterNs.count];\n\
            let mutImportErr = false;\n\
            try { count = 0; } catch (e) { mutImportErr = e instanceof TypeError; }\n\
            const nsOk =\n\
                Object.getPrototypeOf(barrel) === null &&\n\
                barrel[Symbol.toStringTag] === 'Module' &&\n\
                Object.isFrozen(barrel) &&\n\
                !('default' in barrel);\n\
            const metaOk = import.meta.url === '/main.mjs';\n\
            const cycOk = tagA === 'A:true' && tagB === 'B:true' && isEven(10) === true;\n\
            const evalOk = eval('modLocal + count + barrel.total') === 27;\n\
            globalThis.__modOut = { before, after, mutImportErr, nsOk, metaOk, cycOk, evalOk };\n\
            import('./counter.mjs').then(ns => {\n\
                globalThis.__modOut.dynOk = ns.default === 99 && ns.count === 11 && ns[Symbol.toStringTag] === 'Module';\n\
            });\n\
            import('./does_not_exist.mjs').catch(e => {\n\
                globalThis.__modOut.dynErr = e instanceof SyntaxError;\n\
            });\n\
            import('./bad_link.mjs').catch(e1 => {\n\
                return import('./bad_link.mjs').catch(e2 => {\n\
                    globalThis.__modOut.badLinkRetryOk = (e1 instanceof SyntaxError) && (e2 instanceof SyntaxError);\n\
                });\n\
            });\n\
            Promise.all([loadLeafLater(), loadLeafAsync()]).then(([v1, v2]) => {\n\
                globalThis.__modOut.lexDynOk = (v1 === 777 && v2 === 777);\n\
            });\n",
        ),
        common::encode_run_module("/main.mjs"),
        b"JSON.stringify(globalThis.__modOut)".to_vec(),
    ]);
    assert_eq!(replies[8], "undefined");
    assert_eq!(
        replies[9],
        r#"{"before":[99,1,1,1],"after":[11,11,11],"mutImportErr":true,"nsOk":true,"metaOk":true,"cycOk":true,"evalOk":true,"dynOk":true,"dynErr":true,"badLinkRetryOk":true,"lexDynOk":true}"#
    );
}

#[test]
fn tc39_shadow_realm_isolation_wrapped_functions_and_import_value() {
    let replies = common::eval_js_frames(&[
        common::encode_register_module(
            "/secret.mjs",
            "let secret = 100;\nexport function addSecret(x) { secret += x; return secret; }\nexport const label = 'realm-mod';\nexport const obj = { leak: true };\n",
        ),
        br#"
        // 1. Isolation: separate globalThis and distinct intrinsics
        globalThis.outerVar = "parent";
        const r = new ShadowRealm();
        r.evaluate("globalThis.outerVar = 'child'; globalThis.onlyInChild = 42;");
        const isoOk =
            globalThis.outerVar === "parent" &&
            typeof globalThis.onlyInChild === "undefined" &&
            r.evaluate("globalThis.outerVar") === "child" &&
            r.evaluate("globalThis.onlyInChild") === 42 &&
            Object.prototype.toString.call(r) === "[object ShadowRealm]";

        // 2. Wrapped functions (bi-directional callbacks!), primitive passthrough, BigInt
        const childApply = r.evaluate("function apply(cb, x) { return cb(x) + 1; } apply");
        const biDirRes = childApply(n => n * 10, 4);
        const biBig = r.evaluate("x => x + 1n")(41n);
        const wrapOk =
            typeof childApply === "function" &&
            childApply.name === "apply" &&
            childApply.length === 2 &&
            biDirRes === 41 &&
            biBig === 42n;

        // 3. Boundary enforcement: non-callable objects & cross-realm throws become caller TypeError; SyntaxError stays SyntaxError
        let objLeakErr = false, runtimeThrowErr = false, syntaxErr = false, noNewErr = false, nonStrErr = false;
        try { r.evaluate("({})"); } catch (e) { objLeakErr = e instanceof TypeError; }
        try { r.evaluate("throw new RangeError('boom')"); } catch (e) { runtimeThrowErr = e instanceof TypeError; }
        try { r.evaluate("function ("); } catch (e) { syntaxErr = e instanceof SyntaxError; }
        try { ShadowRealm(); } catch (e) { noNewErr = e instanceof TypeError; }
        try { r.evaluate(123); } catch (e) { nonStrErr = e instanceof TypeError; }
        const boundaryOk = objLeakErr && runtimeThrowErr && syntaxErr && noNewErr && nonStrErr;

        // 4. Incremental argument GC rooting across large string transfers + GC reclamation
        //    of ephemeral ShadowRealms and wrapped closures.
        const joinLen = r.evaluate("(a, b) => a.length + b.length + (a[0] === 'a' && b[0] === 'b' ? 1 : 0)");
        const bigArgOk = joinLen("aaaa".repeat(700000), "bbbb".repeat(700000)) === 5600001;

        const sink = r.evaluate("(cb) => cb(1)");
        let cbSum = 0;
        for (let i = 0; i < 400; i++) {
            cbSum += sink((x) => x + 1);
        }
        // Surviving wrapped function keeps its ShadowRealm alive after realm ref drops;
        // ephemeral ShadowRealms without live refs get collected without OOM.
        let orphanFn;
        {
            const tmpR = new ShadowRealm();
            orphanFn = tmpR.evaluate("() => 987");
        }
        for (let i = 0; i < 30; i++) {
            new ShadowRealm();
        }
        const gcRealmOk = cbSum === 800 && orphanFn() === 987;

        // 5. ShadowRealm.prototype.importValue (wrapped function, primitive, and rejected non-callable object)
        globalThis.__srRes = { isoOk, wrapOk, boundaryOk, bigArgOk, gcRealmOk };
        Promise.all([
            r.importValue("/secret.mjs", "addSecret").then(fn => fn(23)),
            r.importValue("/secret.mjs", "label"),
            r.importValue("/secret.mjs", "obj").then(() => "leaked", e => e instanceof TypeError),
            r.importValue("/secret.mjs", "missing").then(() => "found", e => e instanceof TypeError),
        ]).then(([v1, v2, v3, v4]) => {
            globalThis.__srRes.impOk = v1 === 123 && v2 === "realm-mod" && v3 === true && v4 === true;
        });
        "#.to_vec(),
        b"JSON.stringify(globalThis.__srRes)".to_vec(),
    ]);
    assert_eq!(
        replies[2],
        r#"{"isoOk":true,"wrapOk":true,"boundaryOk":true,"bigArgOk":true,"gcRealmOk":true,"impOk":true}"#
    );
}

#[test]
fn webassembly_js_api_backed_by_ring_enter() {
    let replies = eval_batch(&[
        r#"
        // Valid WebAssembly binary exporting:
        //   add(i32, i32) -> i32   = a + b
        //   mul64(i64, i64) -> i64 = a * b
        // plus a custom section "meta" containing bytes [1, 2, 3].
        const wasmBytes = new Uint8Array([
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
            // Type section (id=1): 2 types: (i32,i32)->i32 and (i64,i64)->i64
            0x01, 0x0d, 0x02,
            0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f,
            0x60, 0x02, 0x7e, 0x7e, 0x01, 0x7e,
            // Function section (id=3): func 0 -> type 0, func 1 -> type 1
            0x03, 0x03, 0x02, 0x00, 0x01,
            // Export section (id=7): "add" -> func 0, "mul64" -> func 1
            0x07, 0x0f, 0x02,
            0x03, 0x61, 0x64, 0x64, 0x00, 0x00,
            0x05, 0x6d, 0x75, 0x6c, 0x36, 0x34, 0x00, 0x01,
            // Code section (id=10):
            //   body 0: local.get 0, local.get 1, i32.add, end
            //   body 1: local.get 0, local.get 1, i64.mul, end
            0x0a, 0x11, 0x02,
            0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b,
            0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x7e, 0x0b,
            // Custom section (id=0): name="meta", payload=[1,2,3]
            0x00, 0x08, 0x04, 0x6d, 0x65, 0x74, 0x61, 0x01, 0x02, 0x03,
        ]);
        const badBytes = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x99, 0x00, 0x00, 0x00]);

        // 1. validate + synchronous Module / Instance + native x64 execution of i32 & i64 exports
        const valOk = WebAssembly.validate(wasmBytes) === true && WebAssembly.validate(badBytes) === false;
        const mod = new WebAssembly.Module(wasmBytes);
        const exps = WebAssembly.Module.exports(mod);
        const custom = WebAssembly.Module.customSections(mod, "meta");
        const customBytes = new Uint8Array(custom[0]);
        const inst = new WebAssembly.Instance(mod);
        const execOk =
            inst.exports.add(20, 22) === 42 &&
            inst.exports.mul64(1000000000n, 3000000000n) === 3000000000000000000n &&
            exps.length === 2 && exps[0].name === "add" && exps[0].kind === "function" &&
            exps[1].name === "mul64" &&
            WebAssembly.Module.imports(mod).length === 0 &&
            custom.length === 1 && customBytes[0] === 1 && customBytes[2] === 3;

        // 2. CompileError on invalid bytes
        let compErrOk = false;
        try { new WebAssembly.Module(badBytes); } catch (e) { compErrOk = e instanceof WebAssembly.CompileError && e instanceof Error; }

        // 3. Memory, Table, Global
        const mem = new WebAssembly.Memory({ initial: 1, maximum: 2 });
        const dv0 = new Uint8Array(mem.buffer);
        dv0[0] = 0xAB;
        const oldPages = mem.grow(1);
        const dv1 = new Uint8Array(mem.buffer);
        let memMaxErr = false;
        try { mem.grow(1); } catch (e) { memMaxErr = e instanceof RangeError; }

        const tbl = new WebAssembly.Table({ element: "anyfunc", initial: 2, maximum: 4 });
        tbl.set(1, inst.exports.add);
        const oldTblLen = tbl.grow(1, null);

        const g = new WebAssembly.Global({ value: "i32", mutable: true }, 10);
        g.value = 55;
        const gi64 = new WebAssembly.Global({ value: "i64", mutable: false }, 99n);
        let immutErr = false;
        try { gi64.value = 1n; } catch (e) { immutErr = e instanceof TypeError; }

        const objsOk =
            oldPages === 1 && dv1.byteLength === 131072 && dv1[0] === 0xAB && memMaxErr &&
            oldTblLen === 2 && tbl.length === 3 && tbl.get(1)(3, 4) === 7 &&
            g.value === 55 && +g === 55 && gi64.value === 99n && immutErr &&
            Object.prototype.toString.call(WebAssembly) === "[object WebAssembly]";

        // 4. Table bounds checks + externref / funcref / multi-value / catchable traps + v128 TypeError
        let tblHugeErr = false;
        try { new WebAssembly.Table({ initial: 4e9, element: "anyfunc" }); } catch (e) { tblHugeErr = e instanceof RangeError; }
        let tblNegGrowErr = false;
        try { tbl.grow(-1); } catch (e) { tblNegGrowErr = e instanceof RangeError; }
        let tblHugeGrowErr = false;
        try { tbl.grow(4e9); } catch (e) { tblHugeGrowErr = e instanceof RangeError; }
        let tblBadElemErr = false;
        try { tbl.set(0, () => 1); } catch (e) { tblBadElemErr = e instanceof TypeError; }

        // externref Table and Global (default ref.null extern -> JS `undefined`)
        const extTbl = new WebAssembly.Table({ element: "externref", initial: 2, maximum: 4 });
        const extTblInitUndef = extTbl.get(0) === undefined;
        const extMarker = { tag: "dom-node" };
        extTbl.set(0, extMarker);
        extTbl.set(1, null);
        extTbl.grow(1, "grown");
        const extGlb = new WebAssembly.Global({ value: "externref", mutable: true });
        const extGlbInitUndef = extGlb.value === undefined;
        extGlb.value = extMarker;
        const mutI64 = new WebAssembly.Global({ value: "i64", mutable: true });
        let i64SetUndefErr = false;
        try { mutI64.value = undefined; } catch (e) { i64SetUndefErr = e instanceof TypeError; }
        const mutF64 = new WebAssembly.Global({ value: "f64", mutable: true }, 1.5);
        mutF64.value = undefined;
        const extObjOk =
            extTblInitUndef &&
            extTbl.get(0) === extMarker &&
            extTbl.get(1) === null &&
            extTbl.get(2) === "grown" &&
            extGlbInitUndef &&
            extGlb.value === extMarker &&
            i64SetUndefErr &&
            Number.isNaN(mutF64.value);

        // Valid module exporting `idRef(externref) -> externref`, `isNull(externref) -> i32`,
        // and `makeNull() -> externref` (verifying JS `null` <-> `ref.null extern`, JS `undefined` non-null).
        const extRefBytes = new Uint8Array([
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
            0x01, 0x0f, 0x03,
              0x60, 0x01, 0x6f, 0x01, 0x6f,
              0x60, 0x01, 0x6f, 0x01, 0x7f,
              0x60, 0x00, 0x01, 0x6f,
            0x03, 0x04, 0x03, 0x00, 0x01, 0x02,
            0x07, 0x1d, 0x03,
              0x05, 0x69, 0x64, 0x52, 0x65, 0x66, 0x00, 0x00,
              0x06, 0x69, 0x73, 0x4e, 0x75, 0x6c, 0x6c, 0x00, 0x01,
              0x08, 0x6d, 0x61, 0x6b, 0x65, 0x4e, 0x75, 0x6c, 0x6c, 0x00, 0x02,
            0x0a, 0x11, 0x03,
              0x04, 0x00, 0x20, 0x00, 0x0b,
              0x05, 0x00, 0x20, 0x00, 0xd1, 0x0b,
              0x04, 0x00, 0xd0, 0x6f, 0x0b,
        ]);
        const extInst = new WebAssembly.Instance(new WebAssembly.Module(extRefBytes));
        const extRoundTripOk =
            extInst.exports.idRef.length === 1 &&
            extInst.exports.idRef(extMarker) === extMarker &&
            extInst.exports.idRef(null) === null &&
            extInst.exports.idRef(undefined) === undefined &&
            extInst.exports.idRef("hello") === "hello" &&
            extInst.exports.isNull(null) === 1 &&
            extInst.exports.isNull(undefined) === 0 &&
            extInst.exports.isNull(extMarker) === 0 &&
            extInst.exports.makeNull() === null;

        // Untrusted user Wasm attempting to import `"env"::"memory"` MUST fail with LinkError.
        const evilImportBytes = new Uint8Array([
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
            0x02, 0x0f, 0x01,
              0x03, 0x65, 0x6e, 0x76,
              0x06, 0x6d, 0x65, 0x6d, 0x6f, 0x72, 0x79,
              0x02, 0x00, 0x01,
        ]);
        let envImportBlocked = false;
        let missingImportObjTypeErr = false;
        try {
            new WebAssembly.Instance(new WebAssembly.Module(evilImportBytes));
        } catch (e) {
            missingImportObjTypeErr = e instanceof TypeError;
        }
        try {
            new WebAssembly.Instance(new WebAssembly.Module(evilImportBytes), {});
        } catch (e) {
            envImportBlocked = missingImportObjTypeErr && (e instanceof WebAssembly.LinkError);
        }

        // Valid module exporting `idFn(funcref) -> funcref` (0x70) + mutable global storing funcref across GC.
        const fnRefBytes = new Uint8Array([
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
            0x01, 0x0e, 0x03,
              0x60, 0x01, 0x70, 0x01, 0x70,
              0x60, 0x01, 0x70, 0x00,
              0x60, 0x00, 0x01, 0x70,
            0x03, 0x04, 0x03, 0x00, 0x01, 0x02,
            0x06, 0x06, 0x01, 0x70, 0x01, 0xd0, 0x70, 0x0b,
            0x07, 0x17, 0x03,
              0x04, 0x69, 0x64, 0x46, 0x6e, 0x00, 0x00,
              0x05, 0x73, 0x74, 0x6f, 0x72, 0x65, 0x00, 0x01,
              0x04, 0x6c, 0x6f, 0x61, 0x64, 0x00, 0x02,
            0x0a, 0x12, 0x03,
              0x04, 0x00, 0x20, 0x00, 0x0b,
              0x06, 0x00, 0x20, 0x00, 0x24, 0x00, 0x0b,
              0x04, 0x00, 0x23, 0x00, 0x0b,
        ]);
        const fnInst = new WebAssembly.Instance(new WebAssembly.Module(fnRefBytes));
        let fnBadArgErr = false;
        try { fnInst.exports.idFn(() => 1); } catch (e) { fnBadArgErr = e instanceof TypeError; }
        {
            const ephemeralInst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes));
            fnInst.exports.store(ephemeralInst.exports.add);
        }
        for (let i = 0; i < 4000; i++) ({ k: i });
        const loadedFn = fnInst.exports.load();
        const fnRoundTripOk =
            envImportBlocked &&
            fnInst.exports.idFn(inst.exports.add) === inst.exports.add &&
            fnInst.exports.idFn(null) === null &&
            typeof loadedFn === "function" &&
            loadedFn(19, 23) === 42 &&
            fnBadArgErr;

        // Multi-value return `(i32, externref) -> (externref, i32)` + catchable `unreachable` trap.
        const mvTrapBytes = new Uint8Array([
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
            0x01, 0x0b, 0x02,
              0x60, 0x02, 0x7f, 0x6f, 0x02, 0x6f, 0x7f,
              0x60, 0x00, 0x00,
            0x03, 0x03, 0x02, 0x00, 0x01,
            0x07, 0x0f, 0x02,
              0x04, 0x73, 0x77, 0x61, 0x70, 0x00, 0x00,
              0x04, 0x62, 0x6f, 0x6f, 0x6d, 0x00, 0x01,
            0x0a, 0x0c, 0x02,
              0x06, 0x00, 0x20, 0x01, 0x20, 0x00, 0x0b,
              0x03, 0x00, 0x00, 0x0b,
        ]);
        const mvInst = new WebAssembly.Instance(new WebAssembly.Module(mvTrapBytes));
        const mvOut = mvInst.exports.swap(77, extMarker);
        let trapCaught = false;
        try { mvInst.exports.boom(); } catch (e) { trapCaught = e instanceof WebAssembly.RuntimeError; }
        const mvTrapOk = Array.isArray(mvOut) && mvOut.length === 2 && mvOut[0] === extMarker && mvOut[1] === 77 && trapCaught;

        // Unsupported v128 (0x7B) signature still throws TypeError explicitly.
        const v128Bytes = new Uint8Array([
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
            0x01, 0x06, 0x01, 0x60, 0x01, 0x7b, 0x01, 0x7b,
            0x03, 0x02, 0x01, 0x00,
            0x07, 0x08, 0x01, 0x04, 0x69, 0x64, 0x31, 0x32, 0x00, 0x00,
            0x0a, 0x06, 0x01, 0x04, 0x00, 0x20, 0x00, 0x0b,
        ]);
        const v128Inst = new WebAssembly.Instance(new WebAssembly.Module(v128Bytes));
        let v128TypeErr = false;
        try { v128Inst.exports.id12(0); } catch (e) { v128TypeErr = e instanceof TypeError; }

        const boundsOk =
            tblHugeErr && tblNegGrowErr && tblHugeGrowErr && tblBadElemErr &&
            extObjOk && extRoundTripOk && fnRoundTripOk && mvTrapOk && v128TypeErr;

        // 5. GC reclamation of unreachable WebAssembly.Module handles via OP_MODULE_UNLOAD
        //    (DEFAULT_MAX_DYNAMIC_MODULES = 256; allocating 300 ephemeral modules forces GC
        //    reclamation while keeping `liveAdd` alive via WasmExportFn -> mod_ref tracing).
        const liveAdd = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes)).exports.add;
        let gcCount = 0;
        for (let i = 0; i < 300; i++) {
            const tmp = new WebAssembly.Module(wasmBytes);
            if (tmp instanceof WebAssembly.Module) gcCount++;
        }
        const validateAfterGc = WebAssembly.validate(wasmBytes) === true;
        const gcUnloadOk = gcCount === 300 && validateAfterGc && liveAdd(19, 23) === 42 && inst.exports.add(20, 22) === 42;

        // 6. Async compile + instantiate
        globalThis.__wasmRes = { valOk, execOk, compErrOk, objsOk, boundsOk, gcUnloadOk };
        WebAssembly.instantiate(wasmBytes).then(({ module, instance }) => {
            globalThis.__wasmRes.asyncOk =
                module instanceof WebAssembly.Module &&
                instance instanceof WebAssembly.Instance &&
                instance.exports.add(100, 23) === 123;
        });
        "#,
        "JSON.stringify(globalThis.__wasmRes)",
    ]);
    assert_eq!(
        replies[1],
        r#"{"valOk":true,"execOk":true,"compErrOk":true,"objsOk":true,"boundsOk":true,"gcUnloadOk":true,"asyncOk":true}"#
    );
}

#[test]
fn es_wtf16_keys_bigint_asintn_and_generator_new_target() {
    let out = eval_one(
        r#"
        // 1. Lossless WTF-16 lone-surrogate property keys (no collision with U+FFFD or each other)
        const o = {};
        o['\uD800'] = 1;
        o['\uDC00'] = 2;
        o['\uFFFD'] = 3;
        const lit = { '\uD800': 10, '\uDC00': 20 };
        const ownKeys = Object.keys(o);
        const ownNames = Object.getOwnPropertyNames(o);
        const forInKeys = [];
        for (const k in o) forInKeys.push(k);
        const jsonRT = JSON.parse(JSON.stringify(lit));
        const wtf16KeyOk =
            o['\uD800'] === 1 &&
            o['\uDC00'] === 2 &&
            o['\uFFFD'] === 3 &&
            ownKeys.length === 3 &&
            ownKeys[0] === '\uD800' &&
            ownKeys[1] === '\uDC00' &&
            ownKeys[2] === '\uFFFD' &&
            ownNames[0] === '\uD800' &&
            forInKeys[0] === '\uD800' &&
            lit['\uD800'] === 10 &&
            lit['\uDC00'] === 20 &&
            jsonRT['\uD800'] === 10 &&
            jsonRT['\uDC00'] === 20;

        // 2. BigInt.asIntN / asUintN at and above MAX_BIGINT_BITS (1048576)
        let uintHugeNegErr = false;
        try { BigInt.asUintN(2000000, -1n); } catch (e) { uintHugeNegErr = e instanceof RangeError; }
        const bigIntEdgeOk =
            BigInt.asIntN(1048576, -1n) === -1n &&
            BigInt.asIntN(2000000, -1n) === -1n &&
            BigInt.asIntN(2000000, 42n) === 42n &&
            BigInt.asUintN(2000000, 42n) === 42n &&
            BigInt.asIntN(4, -8n) === -8n &&
            BigInt.asIntN(4, -9n) === 7n &&
            BigInt.asIntN(4, 8n) === -8n &&
            uintHugeNegErr;

        // 3. new.target inside a resumed generator / async function must be undefined, not caller's
        class A {
            constructor() {
                const it = (function* () {
                    yield 1;
                    const arrowNt = (() => new.target)();
                    const evalNt = eval('new.target');
                    return [new.target, arrowNt, evalNt];
                })();
                it.next();
                this.genRes = it.next().value;
                this.ownNt = new.target === A;
            }
        }
        const a = new A();
        const genNtOk =
            a.ownNt &&
            a.genRes[0] === undefined &&
            a.genRes[1] === undefined &&
            a.genRes[2] === undefined;

        JSON.stringify([wtf16KeyOk, bigIntEdgeOk, genNtOk]);
        "#,
    );
    assert_eq!(out, "[true,true,true]");
}

#[test]
fn es_typed_array_large_slice_detach_array_seal_freeze_json_and_timer_errors() {
    let replies = eval_batch(&[
        r#"
        'use strict';

        // 1. ArrayBuffer.prototype.slice throws TypeError (never panics) if valueOf detaches buffer
        const wm = new WebAssembly.Memory({ initial: 1 });
        let sliceDetachErr = false;
        try {
            wm.buffer.slice({ valueOf() { wm.grow(1); return 0; } });
        } catch (e) {
            sliceDetachErr = e instanceof TypeError;
        }

        // 2. TypedArray.prototype.set and sort succeed cleanly on >16,384 elements (O(1) shadow stack)
        const srcU8 = new Uint8Array(20000);
        for (let i = 0; i < 20000; i++) srcU8[i] = i & 0xff;
        const dstU8 = new Uint8Array(20000);
        dstU8.set(srcU8);
        const f64 = new Float64Array(20000);
        for (let i = 0; i < 20000; i++) f64[i] = 20000 - i;
        f64.sort();
        const taLargeOk =
            dstU8[0] === 0 && dstU8[12345] === (12345 & 0xff) && dstU8[19999] === (19999 & 0xff) &&
            f64[0] === 1 && f64[19999] === 20000;

        // 3. Object.seal on Array keeps existing elements writable, blocks add/delete/reconfigure
        const sealed = Object.seal([1, 2, 3]);
        sealed[0] = 55;
        let sealDelErr = false, sealPushErr = false, sealPopErr = false;
        try { delete sealed[0]; } catch (e) { sealDelErr = e instanceof TypeError; }
        try { sealed.push(4); } catch (e) { sealPushErr = e instanceof TypeError; }
        try { sealed.pop(); } catch (e) { sealPopErr = e instanceof TypeError; }
        const sealOk =
            sealed[0] === 55 &&
            Object.isSealed(sealed) &&
            !Object.isFrozen(sealed) &&
            sealDelErr && sealPushErr && sealPopErr;

        // 4. Frozen arrays and cached tagged-template arrays reject all Array.prototype mutators
        const frozen = Object.freeze([3, 1, 2]);
        let fPush = false, fPop = false, fShift = false, fUnshift = false, fRev = false, fSort = false, fSplice = false;
        try { frozen.push(4); } catch (e) { fPush = e instanceof TypeError; }
        try { frozen.pop(); } catch (e) { fPop = e instanceof TypeError; }
        try { frozen.shift(); } catch (e) { fShift = e instanceof TypeError; }
        try { frozen.unshift(0); } catch (e) { fUnshift = e instanceof TypeError; }
        try { frozen.reverse(); } catch (e) { fRev = e instanceof TypeError; }
        try { frozen.sort(); } catch (e) { fSort = e instanceof TypeError; }
        try { frozen.splice(0, 1); } catch (e) { fSplice = e instanceof TypeError; }
        function tag(s) {
            let err = false;
            try { s.push('x'); } catch (e) { err = e instanceof TypeError; }
            return err && s.length === 1 && s[0] === 'a';
        }
        const freezeOk =
            fPush && fPop && fShift && fUnshift && fRev && fSort && fSplice &&
            frozen[0] === 3 && tag`a` && tag`a`;

        // 5. JSON.stringify does not silently truncate huge arrays (throws RangeError over hard cap)
        const hugeProxyArr = new Proxy([], {
            get(t, k) { return k === 'length' ? 1e12 : undefined; }
        });
        let jsonRangeErr = false;
        try { JSON.stringify(hugeProxyArr); } catch (e) { jsonRangeErr = e instanceof RangeError; }

        JSON.stringify([sliceDetachErr, taLargeOk, sealOk, freezeOk, jsonRangeErr]);
        "#,
        // 6. Uncaught exception inside setTimeout propagates as Error reply instead of silent success
        "setTimeout(() => { throw new Error('timer-boom'); }, 1); 'scheduled'",
    ]);
    assert_eq!(replies[0], "[true,true,true,true,true]");
    assert!(
        replies[1].starts_with("Error:") && replies[1].contains("timer-boom"),
        "expected timer error reply, got: {}",
        replies[1]
    );
}

#[test]
fn es2022_class_fields_private_members_and_static_blocks() {
    let replies = eval_batch(&[r##"
        // 1. Public & private instance fields, private methods, private getters/setters,
        //    update/compound assignment, optional chaining, and `#x in obj` brand checks
        class Counter {
            label = "cnt";
            uninit;
            #val = 10;
            #step = 2;
            get #doubled() { return this.#val * 2; }
            set #doubled(v) { this.#val = v / 2; }
            #bump(n) {
                this.#val += n;
                return this.#val;
            }
            inc() { return this.#bump(this.#step); }
            incPre() { return ++this.#val; }
            incPost() { return this.#val++; }
            getVal() { return this.#val; }
            getDoubled() { return this.#doubled; }
            setDoubled(v) { this.#doubled = v; }
            static hasPrivate(o) {
                return (#val in o) && (#bump in o) && (#doubled in o);
            }
            static optRead(o) { return o?.#val; }
        }
        const c = new Counter();
        const r1 = [
            c.label === "cnt",
            "uninit" in c && c.uninit === undefined,
            c.getVal() === 10,
            c.inc() === 12,
            c.incPre() === 13,
            c.incPost() === 13 && c.getVal() === 14,
            c.getDoubled() === 28,
            (c.setDoubled(100), c.getVal() === 50),
            Counter.hasPrivate(c) === true,
            Counter.hasPrivate({}) === false,
            Counter.optRead(null) === undefined,
            Counter.optRead(c) === 50,
            Reflect.ownKeys(c).indexOf("#val") === -1,
            Object.getOwnPropertyDescriptor(Counter.prototype, "inc").enumerable === false,
        ].every(Boolean);

        // 2. Static fields, static private fields/methods/accessors, static blocks in source order,
        //    and static private brand isolation on subclasses
        const order = [];
        class BaseStatic {
            static a = (order.push("a"), 1);
            static #secret = (order.push("#secret"), 40);
            static #mul(x) { return x * 2; }
            static get #acc() { return this.#secret + 2; }
            static {
                order.push("block1");
                this.fromBlock = this.#acc;
                this.doubled = this.#mul(this.a);
                this.selfCheck = this === BaseStatic && BaseStatic.#secret === 40;
            }
            static b = (order.push("b"), this.fromBlock + 1);
            static readSecret() { return this.#secret; }
            static hasSecret(o) { return #secret in o; }
        }
        class SubStatic extends BaseStatic {}
        let subPrivErr = false;
        try { SubStatic.readSecret(); } catch (e) { subPrivErr = e instanceof TypeError; }
        const r2 = [
            order.join(",") === "a,#secret,block1,b",
            BaseStatic.fromBlock === 42,
            BaseStatic.doubled === 2,
            BaseStatic.selfCheck === true,
            BaseStatic.b === 43,
            BaseStatic.readSecret() === 40,
            BaseStatic.hasSecret(BaseStatic) === true,
            BaseStatic.hasSecret(SubStatic) === false,
            subPrivErr,
        ].every(Boolean);

        // 3. Computed field keys evaluate once in source order; DefineOwnProperty bypasses prototype setters;
        //    field initializers run before constructor body (and after super() in derived classes)
        const keyLog = [];
        let setterHit = false;
        class ProtoBase {
            set prop(v) { setterHit = true; }
            a = (keyLog.push("base-field"), 1);
            constructor() { keyLog.push("base-ctor:" + this.a); }
        }
        let kIdx = 0;
        class Derived extends ProtoBase {
            ["k" + (++kIdx)] = (keyLog.push("derived-field-k1"), 10);
            prop = 99;
            static ["sk" + (++kIdx)] = (keyLog.push("static-field-sk2"), 20);
            constructor() {
                keyLog.push("derived-before-super");
                super();
                keyLog.push("derived-after-super:" + this.k1 + ":" + this.prop);
            }
        }
        const d1 = new Derived();
        const d2 = new Derived();
        const r3 = [
            !setterHit,
            d1.k1 === 10 && d2.k1 === 10 && kIdx === 2,
            d1.prop === 99 && Derived.sk2 === 20,
            keyLog.join("|") ===
                "static-field-sk2|derived-before-super|base-field|base-ctor:1|derived-field-k1|derived-after-super:10:99|derived-before-super|base-field|base-ctor:1|derived-field-k1|derived-after-super:10:99",
        ].every(Boolean);

        // 4. Nested class private shadowing + outer private capture + distinct class-expression brands
        function makeBox(v) {
            return class {
                #x = v;
                static read(o) { return o.#x; }
                makeInner() {
                    const outer = this;
                    class Inner {
                        #y = 7;
                        sum() { return outer.#x + this.#y; }
                    }
                    return new Inner();
                }
            };
        }
        const B1 = makeBox(100);
        const B2 = makeBox(200);
        const b1 = new B1();
        const b2 = new B2();
        let crossBrandErr = false;
        try { B1.read(b2); } catch (e) { crossBrandErr = e instanceof TypeError; }
        const r4 = B1.read(b1) === 100 && B2.read(b2) === 200 && crossBrandErr && b1.makeInner().sum() === 107;

        // 5. Return-override private stamping & double-init TypeError + derived Array subclassing
        class OverrideBase { constructor(o) { return o; } }
        class Stamper extends OverrideBase {
            #tag = "stamped";
            static read(o) { return o.#tag; }
        }
        const plain = {};
        new Stamper(plain);
        let doubleInitErr = false;
        try { new Stamper(plain); } catch (e) { doubleInitErr = e instanceof TypeError; }
        class MyList extends Array {
            #label = "list";
            getLabel() { return this.#label; }
        }
        const ml = new MyList(10, 20, 30);
        const r5 =
            Stamper.read(plain) === "stamped" &&
            doubleInitErr &&
            ml instanceof MyList &&
            ml instanceof Array &&
            ml.length === 3 &&
            ml[1] === 20 &&
            ml.getLabel() === "list";

        // 6. Early syntax errors rejected at parse time
        const badSources = [
            "class C { #a = 1; #a = 2; }",
            "class C { #constructor() {} }",
            "class C { constructor = 1; }",
            "class C { static prototype = 1; }",
            "class C { #x = 1; m() { delete this.#x; } }",
            "class C { #x = 1; m() { return this.#missing; } }",
            "class C { x = arguments; }",
            "class C { static { arguments; } }",
            "class C { static { return 1; } }",
            "class C { static { await 1; } }",
            "const o = {}; o.#orphan;",
        ];
        const r6 = badSources.every(src => {
            try { eval(src); return false; } catch (e) { return e instanceof SyntaxError; }
        });

        // 7. Fields named `static`, `get`, `set`, `async` + arrow `this` capture in field initializer
        class KwFields {
            static = 1;
            get = 2;
            set = 3;
            async = 4;
            #v = 55;
            bound = () => this.#v + this.static;
        }
        const kw = new KwFields();
        const r7 = kw.static === 1 && kw.get === 2 && kw.set === 3 && kw.async === 4 && kw.bound() === 56;

        JSON.stringify([r1, r2, r3, r4, r5, r6, r7]);
        "##]);
    assert_eq!(replies[0], "[true,true,true,true,true,true,true]");
}

#[test]
fn es2021_weakref_and_finalization_registry() {
    let replies = eval_batch(&[
        // Turn 1: validation, KeepDuringJob within same turn, WeakRef & FinalizationRegistry registration
        r#"
        let nonNewWr = false, primWr = false, regSymWr = false;
        try { WeakRef({}); } catch (e) { nonNewWr = e instanceof TypeError; }
        try { new WeakRef(42); } catch (e) { primWr = e instanceof TypeError; }
        try { new WeakRef(Symbol.for("global")); } catch (e) { regSymWr = e instanceof TypeError; }

        let nonNewFr = false, nonCallFr = false, sameHeldFr = false, regSymFr = false;
        try { FinalizationRegistry(() => {}); } catch (e) { nonNewFr = e instanceof TypeError; }
        try { new FinalizationRegistry(123); } catch (e) { nonCallFr = e instanceof TypeError; }
        const frCheck = new FinalizationRegistry(() => {});
        const sameObj = {};
        try { frCheck.register(sameObj, sameObj); } catch (e) { sameHeldFr = e instanceof TypeError; }
        try { frCheck.register(Symbol.for("global"), "h"); } catch (e) { regSymFr = e instanceof TypeError; }

        // Non-registered symbols are valid weak targets (ES2023 CanBeHeldWeakly)
        const localSym = Symbol("weak-sym");
        const symWr = new WeakRef(localSym);
        const symOk = symWr.deref() === localSym;

        // KeepDuringJob: target created & deref'd in Turn 1 MUST survive GC within Turn 1
        var wr1;
        var heldLog = [];
        var unregToken = {};
        var reg = new FinalizationRegistry(v => heldLog.push(v));
        (function() {
            let ephemeral = { tag: "ephemeral" };
            let cancelled = { tag: "cancelled" };
            wr1 = new WeakRef(ephemeral);
            reg.register(ephemeral, "cleaned-ephemeral");
            reg.register(cancelled, "should-not-run", unregToken);
            // Force allocations inside Turn 1 to trigger GC cycles while kept_objects pins ephemeral
            for (let i = 0; i < 4000; i++) { ({ a: i, b: [i] }); }
        })();
        const keptInSameTurn = wr1.deref() && wr1.deref().tag === "ephemeral";
        const unregTrue = reg.unregister(unregToken) === true;
        const unregFalse = reg.unregister(unregToken) === false;

        const tagsOk =
            WeakRef.prototype[Symbol.toStringTag] === "WeakRef" &&
            FinalizationRegistry.prototype[Symbol.toStringTag] === "FinalizationRegistry" &&
            WeakRef.length === 1 &&
            FinalizationRegistry.length === 1 &&
            FinalizationRegistry.prototype.register.length === 2 &&
            FinalizationRegistry.prototype.unregister.length === 1;

        JSON.stringify([
            nonNewWr && primWr && regSymWr,
            nonNewFr && nonCallFr && sameHeldFr && regSymFr,
            symOk && keptInSameTurn && unregTrue && unregFalse && tagsOk,
        ]);
        "#,
        // Turn 2: kept_objects was cleared at end of Turn 1; allocate to trigger GC so ephemeral is collected
        // and FinalizationRegistry schedules its cleanup microtask for the end of Turn 2.
        r#"
        for (let i = 0; i < 6000; i++) { ({ x: i, y: [i, i + 1] }); }
        JSON.stringify([wr1.deref() === undefined, heldLog.length]);
        "#,
        // Turn 3: after Turn 2's microtask drain, the FinalizationRegistry cleanup callback has run!
        r#"
        JSON.stringify(heldLog);
        "#,
    ]);
    assert_eq!(replies[0], "[true,true,true]");
    assert_eq!(replies[1], "[true,0]");
    assert_eq!(replies[2], r#"["cleaned-ephemeral"]"#);
}

#[test]
fn es2017_shared_array_buffer_and_atomics() {
    let replies = eval_batch(&[
        r#"
        // 1. SharedArrayBuffer fixed + growable + slice + DataView + TypedArray views
        const sab = new SharedArrayBuffer(16);
        const i32 = new Int32Array(sab);
        const dv = new DataView(sab);
        dv.setInt32(0, 0x12345678, true);
        const sabSlice = sab.slice(0, 4);
        const gSab = new SharedArrayBuffer(8, { maxByteLength: 32 });
        gSab.grow(16);
        let shrinkErr = false, overMaxErr = false, nonGrowErr = false, crossBrandErr = false;
        try { gSab.grow(8); } catch (e) { shrinkErr = e instanceof RangeError; }
        try { gSab.grow(64); } catch (e) { overMaxErr = e instanceof RangeError; }
        try { sab.grow(32); } catch (e) { nonGrowErr = e instanceof TypeError; }
        try { Object.getOwnPropertyDescriptor(ArrayBuffer.prototype, "byteLength").get.call(sab); }
        catch (e) { crossBrandErr = e instanceof TypeError; }
        const r1 = [
            sab.byteLength === 16,
            sab.maxByteLength === 16,
            sab.growable === false,
            i32[0] === 0x12345678,
            sabSlice instanceof SharedArrayBuffer && new Int32Array(sabSlice)[0] === 0x12345678,
            gSab.growable === true && gSab.byteLength === 16 && gSab.maxByteLength === 32,
            shrinkErr && overMaxErr && nonGrowErr && crossBrandErr,
            sab[Symbol.toStringTag] === "SharedArrayBuffer",
            Atomics[Symbol.toStringTag] === "Atomics",
        ].every(Boolean);

        // 2. Atomics RMW + load/store + compareExchange on Int32Array & BigInt64Array
        i32[1] = 10;
        const stRet = Atomics.store(i32, 1, 25);
        const addOld = Atomics.add(i32, 1, 5);      // 25 -> 30
        const subOld = Atomics.sub(i32, 1, 12);     // 30 -> 18
        const andOld = Atomics.and(i32, 1, 0x0f);   // 18 (0b10010) & 0b1111 = 2
        const orOld = Atomics.or(i32, 1, 0x10);     // 2 | 16 = 18
        const xorOld = Atomics.xor(i32, 1, 0x03);   // 18 ^ 3 = 17
        const exOld = Atomics.exchange(i32, 1, 99); // 17 -> 99
        const casMiss = Atomics.compareExchange(i32, 1, 42, 100); // 99 (unchanged)
        const casHit = Atomics.compareExchange(i32, 1, 99, 777);  // 99 -> 777
        const loaded = Atomics.load(i32, 1);

        const biSab = new SharedArrayBuffer(16);
        const bi64 = new BigInt64Array(biSab);
        Atomics.store(bi64, 0, 100n);
        const biOld = Atomics.add(bi64, 0, 50n);
        const biCas = Atomics.compareExchange(bi64, 0, 150n, -5n);
        const biFinal = Atomics.load(bi64, 0);

        const r2 = [
            stRet === 25 && addOld === 25 && subOld === 30 && andOld === 18 &&
            orOld === 2 && xorOld === 18 && exOld === 17 &&
            casMiss === 99 && casHit === 99 && loaded === 777,
            biOld === 100n && biCas === 150n && biFinal === -5n,
        ].every(Boolean);

        // 3. Atomics validation, isLockFree, pause, notify, wait, waitAsync
        let floatErr = false, clampedErr = false, oobErr = false, waitNonSabErr = false, waitBlockErr = false;
        try { Atomics.load(new Float32Array(4), 0); } catch (e) { floatErr = e instanceof TypeError; }
        try { Atomics.load(new Uint8ClampedArray(4), 0); } catch (e) { clampedErr = e instanceof TypeError; }
        try { Atomics.load(i32, 99); } catch (e) { oobErr = e instanceof RangeError; }
        try { Atomics.wait(new Int32Array(4), 0, 0); } catch (e) { waitNonSabErr = e instanceof TypeError; }
        const notifyNonSabZero = Atomics.notify(new Int32Array(4), 0, 1) === 0;
        try { Atomics.wait(i32, 1, 777, 1); } catch (e) { waitBlockErr = e instanceof TypeError; }

        const lockFreeOk =
            Atomics.isLockFree(1) === true &&
            Atomics.isLockFree(2) === true &&
            Atomics.isLockFree(4) === true &&
            Atomics.isLockFree(8) === true &&
            Atomics.isLockFree(3) === false &&
            Atomics.isLockFree(16) === false;
        Atomics.pause();
        Atomics.pause(2);
        const notifyZero = Atomics.notify(i32, 1, 1) === 0 && notifyNonSabZero;
        const waNotEq = Atomics.waitAsync(i32, 1, 123, 10);
        const waZero = Atomics.waitAsync(i32, 1, 777, 0);
        var waAsyncVal = "";
        const waAsync = Atomics.waitAsync(i32, 1, 777, 2);
        waAsync.value.then(v => { waAsyncVal = v; });

        const r3 = [
            floatErr && clampedErr && oobErr && waitNonSabErr && waitBlockErr,
            lockFreeOk && notifyZero,
            waNotEq.async === false && waNotEq.value === "not-equal",
            waZero.async === false && waZero.value === "timed-out",
            waAsync.async === true && waAsync.value instanceof Promise,
        ].every(Boolean);

        JSON.stringify([r1, r2, r3]);
        "#,
        "waAsyncVal",
    ]);
    assert_eq!(replies[0], "[true,true,true]");
    assert_eq!(replies[1], "timed-out");
}

#[test]
fn ecma402_intl_foundational_builtins() {
    let replies = eval_batch(&[r#"
        // 1. Intl.getCanonicalLocales, Intl.supportedValuesOf, Intl.Locale
        const canon = Intl.getCanonicalLocales(["EN-us", "en-US", "zh-hans-cn", "iw"]);
        const loc = new Intl.Locale("en-us-u-kn-true-hc-h23", { calendar: "iso8601" });
        const locMax = new Intl.Locale("en").maximize();
        const locMin = locMax.minimize();
        let badTagErr = false, badValKeyErr = false;
        try { Intl.getCanonicalLocales(["not_a_tag!"]); } catch (e) { badTagErr = e instanceof RangeError; }
        try { Intl.supportedValuesOf("unknown"); } catch (e) { badValKeyErr = e instanceof RangeError; }
        const r1 = [
            canon.join(",") === "en-US,zh-Hans-CN,he",
            loc.language === "en" && loc.region === "US" && loc.baseName === "en-US",
            loc.numeric === true && loc.hourCycle === "h23" && loc.calendar === "iso8601",
            locMax.toString() === "en-Latn-US" && locMin.toString() === "en",
            Intl.supportedValuesOf("timeZone").includes("UTC"),
            Intl.supportedValuesOf("calendar").includes("iso8601"),
            badTagErr && badValKeyErr,
            Intl[Symbol.toStringTag] === "Intl",
        ].every(Boolean);

        // 2. Intl.Collator + String.prototype.localeCompare
        const numCol = new Intl.Collator("en-US", { numeric: true });
        const baseCol = new Intl.Collator("en-US", { sensitivity: "base" });
        const upperCol = new Intl.Collator("en-US", { caseFirst: "upper" });
        const files = ["file10", "file2", "file1"].sort(numCol.compare);
        const r2 = [
            numCol.compare === numCol.compare,
            files.join(",") === "file1,file2,file10",
            baseCol.compare("Hello", "hello") === 0,
            upperCol.compare("A", "a") < 0,
            "file2".localeCompare("file10", "en", { numeric: true }) < 0,
            numCol.resolvedOptions().numeric === true,
            Intl.Collator.supportedLocalesOf(["en-US", "fr-FR"]).join(",") === "en-US",
        ].every(Boolean);

        // 3. Intl.NumberFormat + Number/BigInt.prototype.toLocaleString
        const nfDec = new Intl.NumberFormat("en-US");
        const nfUsd = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });
        const nfPct = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 });
        const nfCompact = new Intl.NumberFormat("en-US", { notation: "compact" });
        const nfUnit = new Intl.NumberFormat("en-US", { style: "unit", unit: "kilometer", unitDisplay: "short" });
        const parts = nfUsd.formatToParts(1234.5);
        const r3 = [
            nfDec.format === nfDec.format,
            nfDec.format(1234567.89) === "1,234,567.89",
            nfUsd.format(1234.5) === "$1,234.50",
            nfPct.format(0.256) === "25.6%",
            nfCompact.format(1_500_000) === "1.5M",
            nfUnit.format(42) === "42 km",
            parts.some(p => p.type === "currency" && p.value === "$") &&
                parts.some(p => p.type === "group" && p.value === ","),
            nfDec.formatRange(10, 20) === "10 \u2013 20",
            (12345.6).toLocaleString("en-US") === "12,345.6",
            (9876543n).toLocaleString("en-US") === "9,876,543",
        ].every(Boolean);

        // 4. Intl.DateTimeFormat (UTC + fixed offset + explicit RangeError on non-UTC IANA) + Date.prototype.toLocale*
        const ts = Date.UTC(2025, 0, 15, 14, 30, 45); // Wed Jan 15 2025 14:30:45 UTC
        const dtf = new Intl.DateTimeFormat("en-US", {
            timeZone: "UTC",
            year: "numeric",
            month: "long",
            day: "numeric",
            hour: "2-digit",
            minute: "2-digit",
            hour12: false,
        });
        const dtfOff = new Intl.DateTimeFormat("en-US", {
            timeZone: "+02:00",
            hour: "2-digit",
            minute: "2-digit",
            hour12: false,
        });
        let tzErr = false;
        try { new Intl.DateTimeFormat("en-US", { timeZone: "America/New_York" }); }
        catch (e) { tzErr = e instanceof RangeError; }
        const d = new Date(ts);
        const r4 = [
            dtf.format === dtf.format,
            dtf.format(ts) === "January 15, 2025, 14:30",
            dtfOff.format(ts) === "16:30",
            dtf.formatToParts(ts).some(p => p.type === "month" && p.value === "January"),
            dtf.resolvedOptions().timeZone === "UTC",
            d.toLocaleDateString("en-US", { timeZone: "UTC" }) === "1/15/2025",
            d.toLocaleTimeString("en-US", { timeZone: "UTC", hour12: false }) === "14:30:45",
            tzErr,
        ].every(Boolean);

        // 5. Intl.PluralRules, Intl.ListFormat, Intl.RelativeTimeFormat, Intl.Segmenter
        const prCard = new Intl.PluralRules("en-US");
        const prOrd = new Intl.PluralRules("en-US", { type: "ordinal" });
        const lfAnd = new Intl.ListFormat("en-US", { type: "conjunction", style: "long" });
        const lfOr = new Intl.ListFormat("en-US", { type: "disjunction", style: "long" });
        const rtfAuto = new Intl.RelativeTimeFormat("en-US", { numeric: "auto" });
        const rtfAlways = new Intl.RelativeTimeFormat("en-US", { numeric: "always" });
        const segWord = new Intl.Segmenter("en-US", { granularity: "word" });
        const words = [...segWord.segment("Hello, world!")].filter(s => s.isWordLike).map(s => s.segment);
        const containing = segWord.segment("Hello, world!").containing(8);
        const segGraph = new Intl.Segmenter("en-US", { granularity: "grapheme" });
        const graphs = [...segGraph.segment("e\u0301a")].map(s => s.segment);

        const r5 = [
            prCard.select(1) === "one" && prCard.select(2) === "other",
            prOrd.select(1) === "one" && prOrd.select(2) === "two" && prOrd.select(3) === "few" && prOrd.select(11) === "other",
            lfAnd.format(["a", "b", "c"]) === "a, b, and c",
            lfOr.format(["x", "y"]) === "x or y",
            rtfAuto.format(-1, "day") === "yesterday" && rtfAuto.format(1, "day") === "tomorrow",
            rtfAlways.format(3, "hours") === "in 3 hours" && rtfAlways.format(-2, "days") === "2 days ago",
            words.join(",") === "Hello,world",
            containing.segment === "world" && containing.index === 7 && containing.isWordLike === true,
            graphs.length === 2 && graphs[0] === "e\u0301" && graphs[1] === "a",
        ].every(Boolean);

        JSON.stringify([r1, r2, r3, r4, r5]);
        "#]);
    assert_eq!(replies[0], "[true,true,true,true,true]");
}

#[test]
fn es2026_temporal_foundational_builtins() {
    let replies = eval_batch(&[r#"
        // 1. Temporal.Now & Temporal.Instant & Date.prototype.toTemporalInstant
        const nowInst = Temporal.Now.instant();
        const nowZdt = Temporal.Now.zonedDateTimeISO();
        const nowDate = Temporal.Now.plainDateISO();
        const nowTime = Temporal.Now.plainTimeISO();
        const inst = Temporal.Instant.from("2025-03-15T14:30:45.123456789Z");
        const instPlus = inst.add({ hours: 2, minutes: 30 });
        const instDiff = inst.until(instPlus, { largestUnit: "minute" });
        const instRound = inst.round("second");
        const fromDate = new Date("2025-01-01T00:00:00.000Z").toTemporalInstant();
        let valueOfErr = false;
        try { inst.valueOf(); } catch (e) { valueOfErr = e instanceof TypeError; }
        const r1 = [
            Temporal.Now.timeZoneId() === "UTC",
            nowInst instanceof Temporal.Instant && nowInst.epochMilliseconds > 1700000000000,
            nowZdt instanceof Temporal.ZonedDateTime && nowZdt.timeZoneId === "UTC",
            nowDate instanceof Temporal.PlainDate && nowTime instanceof Temporal.PlainTime,
            inst.toString() === "2025-03-15T14:30:45.123456789Z",
            instPlus.toString() === "2025-03-15T17:00:45.123456789Z",
            instDiff.minutes === 150 && instDiff.seconds === 0,
            instRound.toString() === "2025-03-15T14:30:45Z",
            fromDate.epochNanoseconds === 1735689600000000000n,
            Temporal.Instant.compare(inst, instPlus) === -1,
            inst.equals(Temporal.Instant.fromEpochNanoseconds(inst.epochNanoseconds)),
            valueOfErr,
        ].every(Boolean);

        // 2. Temporal.Duration
        const dur = Temporal.Duration.from("P1Y2M3DT4H5M6.5S");
        const durNeg = dur.negated();
        const durTime = Temporal.Duration.from({ hours: 1, minutes: 30 });
        const durSum = durTime.add({ minutes: 45 });
        let mixedSignErr = false;
        try { new Temporal.Duration(1, -1); } catch (e) { mixedSignErr = e instanceof RangeError; }
        const r2 = [
            dur.years === 1 && dur.months === 2 && dur.days === 3 && dur.hours === 4 &&
                dur.minutes === 5 && dur.seconds === 6 && dur.milliseconds === 500,
            dur.toString() === "P1Y2M3DT4H5M6.5S",
            dur.sign === 1 && !dur.blank,
            durNeg.sign === -1 && durNeg.toString() === "-P1Y2M3DT4H5M6.5S",
            durNeg.abs().toString() === dur.toString(),
            durSum.hours === 2 && durSum.minutes === 15,
            durTime.total("minute") === 90,
            new Temporal.Duration().blank === true,
            mixedSignErr,
        ].every(Boolean);

        // 3. Temporal.PlainDate, PlainTime, PlainDateTime
        const pd = Temporal.PlainDate.from("2024-02-29");
        const pdNextYear = pd.add({ years: 1 }); // constrained to 2025-02-28
        let rejectErr = false;
        try { pd.add({ years: 1 }, { overflow: "reject" }); } catch (e) { rejectErr = e instanceof RangeError; }
        const pt = Temporal.PlainTime.from("23:45:10.25");
        const ptWrap = pt.add({ minutes: 30 }); // wraps to 00:15:10.25
        const pdt = pd.toPlainDateTime(pt);
        const pdtPlus = pdt.add({ hours: 2 });
        const r3 = [
            pd.calendarId === "iso8601" && pd.inLeapYear === true && pd.daysInMonth === 29 && pd.daysInYear === 366,
            pd.dayOfWeek === 4 && pd.dayOfYear === 60 && pd.monthCode === "M02",
            pdNextYear.toString() === "2025-02-28",
            rejectErr,
            pd.until(pdNextYear).days === 365,
            ptWrap.toString() === "00:15:10.25",
            pdt.toString() === "2024-02-29T23:45:10.25",
            pdtPlus.toString() === "2024-03-01T01:45:10.25",
            pdt.toPlainDate().equals(pd) && pdt.toPlainTime().equals(pt),
        ].every(Boolean);

        // 4. Temporal.PlainYearMonth & Temporal.PlainMonthDay
        const ym = Temporal.PlainYearMonth.from("2024-02");
        const ymPlus = ym.add({ months: 13 });
        const md = Temporal.PlainMonthDay.from("07-04");
        const r4 = [
            ym.year === 2024 && ym.month === 2 && ym.daysInMonth === 29 && ym.inLeapYear === true,
            ymPlus.toString() === "2025-03",
            ym.toPlainDate({ day: 15 }).toString() === "2024-02-15",
            md.monthCode === "M07" && md.day === 4 && md.toString() === "07-04",
            md.toPlainDate({ year: 2026 }).toString() === "2026-07-04",
        ].every(Boolean);

        // 5. Temporal.ZonedDateTime (UTC + fixed ±HH:MM offset) + explicit RangeError on non-ISO / non-UTC IANA
        const zdtUtc = Temporal.ZonedDateTime.from("2025-03-15T14:30:00+00:00[UTC]");
        const zdtPlus2 = zdtUtc.withTimeZone("+02:00");
        const zdtSod = zdtPlus2.startOfDay();
        let badCalErr = false, badTzErr = false;
        try { Temporal.PlainDate.from("2025-03-15[u-ca=hebrew]"); } catch (e) { badCalErr = e instanceof RangeError; }
        try { Temporal.ZonedDateTime.from("2025-03-15T14:30:00Z[America/New_York]"); }
        catch (e) { badTzErr = e instanceof RangeError; }
        const r5 = [
            zdtUtc.timeZoneId === "UTC" && zdtUtc.offset === "+00:00" && zdtUtc.hour === 14,
            zdtPlus2.timeZoneId === "+02:00" && zdtPlus2.offset === "+02:00" && zdtPlus2.hour === 16,
            zdtPlus2.epochNanoseconds === zdtUtc.epochNanoseconds,
            zdtPlus2.toString() === "2025-03-15T16:30:00+02:00[+02:00]",
            zdtSod.hour === 0 && zdtSod.minute === 0 && zdtSod.toPlainDate().toString() === "2025-03-15",
            zdtUtc.toInstant().equals(Temporal.Instant.from("2025-03-15T14:30:00Z")),
            badCalErr && badTzErr,
            Temporal[Symbol.toStringTag] === "Temporal",
        ].every(Boolean);

        JSON.stringify([r1, r2, r3, r4, r5]);
        "#]);
    assert_eq!(replies[0], "[true,true,true,true,true]");
}

#[test]
fn fresh_eyes_review_regressions() {
    let replies = eval_batch(&[
        r#"
        function throwsType(fn, Ctor) {
            try { fn(); return false; } catch (e) { return e instanceof Ctor; }
        }

        // 1. Intl UTF-8 timeZone guard + 1e308 percent overflow + PluralRules validation/resolvedOptions
        const prSig = new Intl.PluralRules("en-US", { minimumSignificantDigits: 2, maximumSignificantDigits: 4 }).resolvedOptions();
        const r1 = [
            throwsType(() => new Intl.DateTimeFormat("en-US", { timeZone: "+\u{1F600}" }), RangeError),
            (1e308).toLocaleString("en-US", { style: "percent" }) === "\u221E%",
            throwsType(() => new Intl.PluralRules("en-US", { minimumFractionDigits: 5, maximumFractionDigits: 2 }), RangeError),
            throwsType(() => new Intl.PluralRules("en-US", { minimumSignificantDigits: 5, maximumSignificantDigits: 2 }), RangeError),
            prSig.minimumSignificantDigits === 2 && prSig.maximumSignificantDigits === 4 &&
                prSig.minimumFractionDigits === undefined && prSig.maximumFractionDigits === undefined,
        ].every(Boolean);

        // 2. Temporal overflow, NaN/Inf ctor, roundingIncrement, calendar annotation, conflicting offset
        const maxInst = Temporal.Instant.fromEpochNanoseconds(8640000000000000000000n);
        const r2 = [
            throwsType(() => Temporal.Instant.fromEpochMilliseconds(1e38), RangeError),
            throwsType(() => Temporal.PlainDate.from("2025-01-01").add({ years: 1e15 }), RangeError),
            throwsType(() => new Temporal.PlainDate(NaN, 1, 1), RangeError),
            throwsType(() => new Temporal.PlainTime(Infinity), RangeError),
            throwsType(() => new Temporal.PlainDateTime(2025, NaN, 1), RangeError),
            throwsType(() => new Temporal.PlainYearMonth(NaN, 1), RangeError),
            throwsType(() => new Temporal.PlainMonthDay(1, Infinity), RangeError),
            throwsType(() => Temporal.Duration.from("PT1H").round({ smallestUnit: "second", roundingIncrement: 0 }), RangeError),
            throwsType(() => Temporal.PlainDateTime.from("2025-03-15T12:00:00[u-ca=hebrew]"), RangeError),
            throwsType(() => Temporal.ZonedDateTime.from("2025-03-15T14:00:00+05:00[+02:00]"), RangeError),
            throwsType(() => Temporal.ZonedDateTime.from("2025-03-15T14:00:00+00:00[UTC][u-ca=hebrew]"), RangeError),
            throwsType(() => maxInst.add({ nanoseconds: 1 }), RangeError),
            throwsType(() => maxInst.toZonedDateTimeISO("+00:30").round({ smallestUnit: "hour", roundingMode: "ceil" }), RangeError),
        ].every(Boolean);

        // 3. SharedArrayBuffer.prototype.grow re-checks length after valueOf() & Atomics.waitAsync arg coercion order
        const sab = new SharedArrayBuffer(4, { maxByteLength: 32 });
        const growThrew = throwsType(() => {
            sab.grow({ valueOf() { sab.grow(16); return 8; } });
        }, RangeError);
        const i32 = new Int32Array(new SharedArrayBuffer(16));
        i32[0] = 7;
        const waitRes = Atomics.waitAsync(i32, 0, 7, { valueOf() { i32[0] = 99; return 0; } });
        const r3 = [
            growThrew && sab.byteLength === 16,
            waitRes.async === false && waitRes.value === "not-equal",
        ].every(Boolean);

        // 4. Arrow `super` in static methods, `() => super()` in derived ctor returning custom object, class computed key TDZ
        class Base {
            static label() { return "base-static"; }
            constructor() { return { custom: 42 }; }
        }
        class Sub extends Base {
            static getLabel() { const fn = () => super.label(); return fn(); }
            constructor() { const init = () => super(); init(); }
        }
        const subInst = new Sub();
        const tdzThrew = throwsType(() => {
            const Cls = class Inner { [Inner]() {} };
            return Cls;
        }, ReferenceError);
        const r4 = [
            Sub.getLabel() === "base-static",
            subInst.custom === 42,
            tdzThrew,
        ].every(Boolean);

        // 5. Dense array OOM guard + GC stress over Intl & Atomics.notify
        const oomThrew = throwsType(() => {
            class Huge extends Array { [2147483647] = 1; }
            return new Huge();
        }, RangeError);
        let gcPartsOk = true;
        const nf = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });
        const seg = new Intl.Segmenter("en-US", { granularity: "word" });
        for (let i = 0; i < 400; i++) {
            const parts = nf.formatToParts(12345.67 + i);
            const opts = nf.resolvedOptions();
            const c = seg.segment("alpha beta gamma").containing(6);
            if (parts.length < 3 || opts.currency !== "USD" || c.segment !== "beta") {
                gcPartsOk = false;
                break;
            }
        }
        const wSab = new SharedArrayBuffer(16);
        const wArr = new Int32Array(wSab);
        const waitPromises = [];
        for (let i = 0; i < 64; i++) {
            waitPromises.push(Atomics.waitAsync(wArr, 0, 0).value);
        }
        const woken = Atomics.notify(wArr, 0, 64);
        let allOk = false;
        Promise.all(waitPromises).then(vals => {
            allOk = vals.length === 64 && vals.every(v => v === "ok");
        });
        globalThis.__reviewReg = () => JSON.stringify([r1, r2, r3, r4, oomThrew && gcPartsOk && woken === 64 && allOk]);
        "#,
        "globalThis.__reviewReg()",
    ]);
    assert_eq!(replies[1], "[true,true,true,true,true]");
}

#[test]
fn js_runtime_semantics_and_edge_case_regressions() {
    let replies = eval_batch(&[
        r#"
        function throwsType(fn, Ctor) {
            try { fn(); return false; } catch (e) { return e instanceof Ctor; }
        }

        // #1 & #2: Derived ctor `this` + `super.m()` after `() => super()`, and `run(() => super())` preserving `new.target`
        function runHelper(f) { return f(); }
        class Base1 {
            constructor() { this.nt = new.target; return { tag: "from-base", nt: new.target }; }
            who() { return this.x; }
        }
        class Derived1 extends Base1 {
            constructor() {
                const f = () => super();
                f();
                this.x = 77;
                this.fromSuper = super.who();
            }
        }
        class Base2 {
            constructor() { this.capturedNt = new.target; }
        }
        class Derived2 extends Base2 {
            constructor() {
                runHelper(() => super());
                this.afterRun = true;
            }
        }
        const d1 = new Derived1();
        const d2 = new Derived2();
        const r1 = [
            d1.tag === "from-base" && d1.x === 77 && d1.fromSuper === 77 && d1.nt === Derived1,
            d2 instanceof Derived2 && d2.capturedNt === Derived2 && d2.afterRun === true,
        ].every(Boolean);

        // #3, #6, #7: `static ["prototype"]()` throws TypeError; `new.target` allowed in fields & static blocks;
        // `in_static_block` does not leak into nested function / arrow bodies or params.
        const protoMethodThrew = throwsType(() => {
            class Bad1 { static ["prototype"]() {} }
            return Bad1;
        }, TypeError);
        const protoGetterThrew = throwsType(() => {
            class Bad2 { static get ["prototype"]() { return 1; } }
            return Bad2;
        }, TypeError);
        class NtAndAwait {
            fieldNt = new.target;
            static {
                this.blockNt = new.target;
                function innerFn() { var await = 11; return await; }
                this.fnAwait = innerFn();
                this.arrowAwait = ((await) => await)(22);
            }
        }
        const ntInst = new NtAndAwait();
        const r2 = [
            protoMethodThrew && protoGetterThrew,
            ntInst.fieldNt === undefined && NtAndAwait.blockNt === undefined,
            NtAndAwait.fnAwait === 11 && NtAndAwait.arrowAwait === 22,
        ].every(Boolean);

        // #4, #16, #17: Intl.NumberFormat halfExpand rounding, exact BigInt formatting, multi-level Collator
        const nf0 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
        const nf2 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
        const nf3 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 });
        const big = 12345678901234567891n;
        const colBase = new Intl.Collator("en", { sensitivity: "base" });
        const colDefault = new Intl.Collator("en");
        const r3 = [
            nf0.format(2.5) === "3" && nf0.format(0.5) === "1" && nf0.format(-2.5) === "-3",
            nf3.format(0.0625) === "0.063" && nf2.format(1.125) === "1.13",
            big.toLocaleString("en-US") === "12,345,678,901,234,567,891",
            new Intl.NumberFormat("en-US").format(big) === "12,345,678,901,234,567,891",
            "Aa".localeCompare("ab") === -1,
            ["ab", "Aa"].sort(colDefault.compare).join(",") === "Aa,ab",
            colBase.compare("a", "á") === 0 && colBase.compare("a", "A") === 0,
        ].every(Boolean);

        // #5 & #8: Atomics.waitAsync long timeout (>60s) wakes cleanly via notify; Atomics.load/store recheck detach
        const sab = new SharedArrayBuffer(16);
        const i32 = new Int32Array(sab);
        let longWaitRes = "";
        const longWa = Atomics.waitAsync(i32, 0, 0, 120000);
        longWa.value.then(v => { longWaitRes = v; });
        const wokeLong = Atomics.notify(i32, 0, 1);
        const wm1 = new WebAssembly.Memory({ initial: 1 });
        const ta1 = new Int32Array(wm1.buffer);
        const loadDetachErr = throwsType(() => {
            Atomics.load(ta1, { valueOf() { wm1.grow(1); return 0; } });
        }, TypeError);
        const wm2 = new WebAssembly.Memory({ initial: 1 });
        const ta2 = new Int32Array(wm2.buffer);
        const storeDetachErr = throwsType(() => {
            Atomics.store(ta2, 0, { valueOf() { wm2.grow(1); return 5; } });
        }, TypeError);
        const r4 = [
            longWa.async === true && wokeLong === 1,
            loadDetachErr && storeDetachErr,
        ].every(Boolean);

        // #9: Throwing FinalizationRegistry cleanup callback does not strand remaining cleared cells
        const frSeen = [];
        const fr = new FinalizationRegistry(v => {
            frSeen.push(v);
            if (v === "first") throw new Error("boom");
        });
        {
            let a = {}, b = {};
            fr.register(a, "first");
            fr.register(b, "second");
            a = null;
            b = null;
        }
        // Trigger GC cycles so both targets are collected in the same cycle.
        for (let i = 0; i < 6000; i++) {
            ({ k: i });
        }

        // #11, #12, #13, #14, #15, #18, #19: Temporal fixes
        const dH = Temporal.Duration.from("PT0.0001H");
        const dM = Temporal.Duration.from("PT0.01M");
        const pdAdd = Temporal.PlainDate.from("2020-01-01").add({ hours: 48 });
        const pdSub = Temporal.PlainDate.from("2020-01-03").subtract({ hours: 48 });
        const pdUntilY = Temporal.PlainDate.from("2020-01-01").until("2021-01-01", { largestUnit: "year" });
        const pdUntilM = Temporal.PlainDate.from("2020-01-31").until("2020-03-30", { largestUnit: "month" });
        const r5 = [
            throwsType(() => Temporal.Duration.from({ years: 1, hours: 1 }).round({ smallestUnit: "hour" }), RangeError),
            throwsType(() => Temporal.Duration.from({ months: 2 }).total("day"), RangeError),
            throwsType(() => Temporal.Duration.compare({ years: 1 }, { days: 1 }), RangeError),
            Temporal.Duration.from({ days: 2 }).round("second").toString() === "P2D",
            pdAdd.toString() === "2020-01-03" && pdSub.toString() === "2020-01-01",
            pdUntilY.toString() === "P1Y" && pdUntilM.toString() === "P1M30D",
            throwsType(() => Temporal.Instant.from("2020-01-01T00:00:00Z").until("2020-01-02T00:00:00Z", { largestUnit: "banana" }), RangeError),
            throwsType(() => Temporal.PlainDate.from("2020-01-01").until("2021-01-01", { largestUnit: "banana" }), RangeError),
            dH.milliseconds === 360 && dM.milliseconds === 600,
            throwsType(() => Temporal.Duration.from("P1Y2Y"), RangeError),
            throwsType(() => Temporal.Duration.from("P1D2Y"), RangeError),
            throwsType(() => Temporal.Duration.from("P1DT"), RangeError),
            throwsType(() => Temporal.PlainDate.from("2020-01-01T00:00Z"), RangeError),
            throwsType(() => Temporal.PlainTime.from("12:00:00Z"), RangeError),
        ].every(Boolean);

        globalThis.__extReview = () => JSON.stringify([
            r1,
            r2,
            r3,
            r4 && longWaitRes === "ok",
            r5,
            frSeen.includes("first") && frSeen.includes("second"),
        ]);
        "#,
        "globalThis.__extReview()",
    ]);
    assert_eq!(replies[1], "[true,true,true,true,true,true]");
}

#[test]
fn array_prototype_generic_array_like_methods() {
    let reply = eval_one(
        r#"
        function sliceArgs() {
            return Array.prototype.slice.call(arguments, 1);
        }
        const argsSlice = sliceArgs("drop", "keep1", "keep2");

        // Plain array-like with holes (index 1 missing)
        const sparseLike = { 0: "a", 2: "c", length: 3 };
        const denseLike = { 0: 10, 1: 20, 2: 30, length: 3 };

        // Read-only / iteration generics
        const mapped = Array.prototype.map.call(sparseLike, (v, i) => `${i}:${v}`);
        const filtered = Array.prototype.filter.call(denseLike, v => v >= 20);
        const feSeen = [];
        Array.prototype.forEach.call(sparseLike, (v, i) => feSeen.push(`${i}:${v}`));
        const joined = Array.prototype.join.call(sparseLike, "-");
        const idxOf = Array.prototype.indexOf.call(sparseLike, "c");
        const idxHole = Array.prototype.indexOf.call(sparseLike, undefined);
        const lastIdx = Array.prototype.lastIndexOf.call({ 0: "x", 1: "y", 2: "x", length: 3 }, "x");
        const incHole = Array.prototype.includes.call(sparseLike, undefined);
        const someOk = Array.prototype.some.call(denseLike, v => v === 20);
        const everyOk = Array.prototype.every.call(denseLike, v => v >= 10);
        const red = Array.prototype.reduce.call(denseLike, (a, b) => a + b);
        const redR = Array.prototype.reduceRight.call({ 0: "a", 1: "b", 2: "c", length: 3 }, (a, b) => a + b);
        const found = Array.prototype.find.call(denseLike, v => v > 15);
        const foundIdx = Array.prototype.findIndex.call(denseLike, v => v > 15);
        const foundLast = Array.prototype.findLast.call(denseLike, v => v < 25);
        const foundLastIdx = Array.prototype.findLastIndex.call(denseLike, v => v < 25);
        const atNeg = Array.prototype.at.call(denseLike, -1);
        const flatRes = Array.prototype.flat.call({ 0: [1, 2], 1: [3], length: 2 });
        const flatMapRes = Array.prototype.flatMap.call({ 0: 1, 1: 2, length: 2 }, x => [x, x * 10]);
        const keysRes = Array.from(Array.prototype.keys.call(denseLike));
        const valsRes = Array.from(Array.prototype.values.call(denseLike));
        const entsRes = Array.from(Array.prototype.entries.call({ 0: "k", length: 1 }));

        // Mutating generics
        const pushObj = { 0: "a", length: 1 };
        const pushLen = Array.prototype.push.call(pushObj, "b", "c");
        const popped = Array.prototype.pop.call(pushObj);
        const shifted = Array.prototype.shift.call(pushObj);
        const unshiftLen = Array.prototype.unshift.call(pushObj, "x", "y");

        const revObj = { 0: "a", 2: "c", length: 3 };
        Array.prototype.reverse.call(revObj);
        const revOk = revObj[0] === "c" && !(1 in revObj) && revObj[2] === "a";

        const splObj = { 0: "a", 1: "b", 2: "c", 3: "d", length: 4 };
        const splRemoved = Array.prototype.splice.call(splObj, 1, 2, "X");
        const splOk =
            splRemoved.join(",") === "b,c" &&
            splObj.length === 3 &&
            splObj[0] === "a" && splObj[1] === "X" && splObj[2] === "d" && !(3 in splObj);

        const sortObj = { 0: 30, 1: 5, 2: 100, length: 3 };
        Array.prototype.sort.call(sortObj, (a, b) => a - b);
        const sortOk = sortObj[0] === 5 && sortObj[1] === 30 && sortObj[2] === 100;

        const fillObj = { 0: 1, 1: 2, 2: 3, length: 3 };
        Array.prototype.fill.call(fillObj, 9, 1, 3);
        const fillOk = fillObj[0] === 1 && fillObj[1] === 9 && fillObj[2] === 9;

        const cwObj = { 0: 1, 1: 2, 2: 3, 3: 4, 4: 5, length: 5 };
        Array.prototype.copyWithin.call(cwObj, 0, 3, 5);
        const cwOk = cwObj[0] === 4 && cwObj[1] === 5 && cwObj[2] === 3;

        // ES2023 non-mutating copy generics
        const toRev = Array.prototype.toReversed.call(denseLike);
        const toSrt = Array.prototype.toSorted.call({ 0: 3, 1: 1, 2: 2, length: 3 }, (a, b) => a - b);
        const toSpl = Array.prototype.toSpliced.call(denseLike, 1, 1, 99);
        const withRes = Array.prototype.with.call(denseLike, -1, 77);

        // Strings are array-like too (`Array.prototype.map/values.call("abc", ...)`).
        const strMap = Array.prototype.map.call("abc", c => c.toUpperCase()).join("");
        const strBoxIdx = new String("abc")["0"] === "a";
        const strIter = Array.from(Array.prototype.values.call("abc")).join("");

        // `sort` / `toSorted` never pass `undefined` to comparator and sort it to end.
        let cmpSawUndef = false;
        const undefSorted = [undefined, 3, 1, undefined, 2].sort((a, b) => {
            if (a === undefined || b === undefined) cmpSawUndef = true;
            return a - b;
        });
        const undefSortOk =
            !cmpSawUndef &&
            undefSorted.length === 5 &&
            undefSorted[0] === 1 && undefSorted[1] === 2 && undefSorted[2] === 3 &&
            undefSorted[3] === undefined && undefSorted[4] === undefined;

        // `flat` honors Proxy IsArray and rejects exponential OOM bombs with RangeError.
        const flatProxyOk = Array.prototype.flat.call([new Proxy([1, 2], {}), 3], 1).join(",") === "1,2,3";
        let bomb = [1, 2];
        for (let i = 0; i < 22; i++) bomb = [bomb, bomb];
        let flatBombErr = false;
        try { bomb.flat(Infinity); } catch (e) { flatBombErr = e instanceof RangeError; }

        // Non-nullish primitive/object checks: null/undefined this throws TypeError.
        let nullSliceErr = false;
        try { Array.prototype.slice.call(null); } catch (e) { nullSliceErr = e instanceof TypeError; }

        JSON.stringify({
            argsSlice: argsSlice.join(","),
            mapped: mapped.length === 3 && mapped[0] === "0:a" && !(1 in mapped) && mapped[2] === "2:c",
            filtered: filtered.join(","),
            feSeen: feSeen.join(","),
            joined,
            idxOf,
            idxHole,
            lastIdx,
            incHole,
            someOk,
            everyOk,
            red,
            redR,
            found,
            foundIdx,
            foundLast,
            foundLastIdx,
            atNeg,
            flatRes: flatRes.join(","),
            flatMapRes: flatMapRes.join(","),
            keysRes: keysRes.join(","),
            valsRes: valsRes.join(","),
            entsRes: JSON.stringify(entsRes),
            pushPopShiftUnshift:
                pushLen === 3 && popped === "c" && shifted === "a" &&
                unshiftLen === 3 && pushObj[0] === "x" && pushObj[1] === "y" && pushObj[2] === "b" && pushObj.length === 3,
            revOk,
            splOk,
            sortOk,
            fillOk,
            cwOk,
            toRev: toRev.join(","),
            toSrt: toSrt.join(","),
            toSpl: toSpl.join(","),
            withRes: withRes.join(","),
            strMap,
            strBoxIdx,
            strIter,
            undefSortOk,
            flatProxyOk,
            flatBombErr,
            nullSliceErr,
        });
        "#,
    );
    assert_eq!(
        reply,
        r#"{"argsSlice":"keep1,keep2","mapped":true,"filtered":"20,30","feSeen":"0:a,2:c","joined":"a--c","idxOf":2,"idxHole":-1,"lastIdx":2,"incHole":true,"someOk":true,"everyOk":true,"red":60,"redR":"cba","found":20,"foundIdx":1,"foundLast":20,"foundLastIdx":1,"atNeg":30,"flatRes":"1,2,3","flatMapRes":"1,10,2,20","keysRes":"0,1,2","valsRes":"10,20,30","entsRes":"[[0,\"k\"]]","pushPopShiftUnshift":true,"revOk":true,"splOk":true,"sortOk":true,"fillOk":true,"cwOk":true,"toRev":"30,20,10","toSrt":"1,2,3","toSpl":"10,99,30","withRes":"10,20,77","strMap":"ABC","strBoxIdx":true,"strIter":"abc","undefSortOk":true,"flatProxyOk":true,"flatBombErr":true,"nullSliceErr":true}"#
    );
}

#[test]
fn array_prototype_edge_case_regressions() {
    let reply = eval_one(
        r#"
        // #1: Real arrays over 1,000,000 elements work in slice/indexOf/includes/concat.
        const big = [];
        big[1000000] = 42;
        const bigOk =
            big.length === 1000001 &&
            big.slice(999999, 1000001).length === 2 &&
            big.indexOf(42) === 1000000 &&
            big.includes(42) === true &&
            [].concat(big, [99]).length === 1000002;

        // #2: 500x repeated slice() and flat() on 100k-element array triggers GC instead of OOM.
        const hundredK = new Array(100000);
        hundredK[0] = 1;
        hundredK[99999] = 2;
        let sliceCount = 0;
        for (let i = 0; i < 250; i++) {
            const s = hundredK.slice();
            if (s.length === 100000) sliceCount++;
        }
        let flatCount = 0;
        for (let i = 0; i < 250; i++) {
            const f = hundredK.flat(1);
            if (f.length === 100000) flatCount++;
        }
        const gcRepeatOk = sliceCount === 250 && flatCount === 250;

        // #3: Large sparse arrays never intern holes or crash on indexOf/shift/splice/concat/pop.
        const sp = [];
        sp[900000] = 1;
        const spIdx = sp.indexOf(7);
        const spConcatLen = [].concat(sp).length;
        const spShift = sp.shift();
        const spSplice = sp.splice(0, 1);
        const spPop = sp.pop();
        const sparseOk =
            spIdx === -1 &&
            spConcatLen === 900001 &&
            spShift === undefined &&
            spSplice.length === 1 &&
            !(0 in spSplice) &&
            spPop === 1;

        // #12: Array methods on a Proxy over an Array mutate target properly.
        const targetArr = [1, 2];
        const proxied = new Proxy(targetArr, {});
        const pLen = proxied.push(3, 4);
        const pPop = proxied.pop();
        const pShift = proxied.shift();
        const pUnshift = proxied.unshift(10);
        const pSpl = proxied.splice(1, 1, 20, 21);
        const proxyArrOk =
            pLen === 4 &&
            pPop === 4 &&
            pShift === 1 &&
            pUnshift === 3 &&
            pSpl.join(",") === "2" &&
            targetArr.join(",") === "10,20,21,3";

        // 200-level deep flat(Infinity) succeeds without hitting a 128-level recursion cap.
        let deep = [42];
        for (let i = 0; i < 200; i++) deep = [deep];
        const deepFlatOk = deep.flat(Infinity).join(",") === "42";

        // `Array.prototype.fill.call("abc", "x")` throws TypeError in strict mode.
        let fillStrErr = false;
        try { Array.prototype.fill.call("abc", "x"); } catch (e) { fillStrErr = e instanceof TypeError; }

        // GC rooting during sort comparator & reverse getter/setter under allocation pressure.
        const sortItems = [];
        for (let i = 30; i >= 1; i--) sortItems.push({ v: i, s: "item_" + i });
        sortItems.sort((a, b) => {
            for (let k = 0; k < 20; k++) ({ junk: k });
            return a.v - b.v;
        });
        const sortGcOk = sortItems[0].s === "item_1" && sortItems[29].s === "item_30";

        let revStore = [{ id: "a" }, { id: "b" }];
        const revObj = {
            length: 2,
            get 0() { return revStore[0]; },
            set 0(v) { for (let k = 0; k < 500; k++) ({ junk: k }); revStore[0] = v; },
            get 1() { return revStore[1]; },
            set 1(v) { revStore[1] = v; },
        };
        Array.prototype.reverse.call(revObj);
        const revGcOk = revStore[0].id === "b" && revStore[1].id === "a";

        JSON.stringify({
            bigOk,
            gcRepeatOk,
            sparseOk,
            proxyArrOk,
            deepFlatOk,
            fillStrErr,
            sortGcOk,
            revGcOk,
        });
        "#,
    );
    assert_eq!(
        reply,
        r#"{"bigOk":true,"gcRepeatOk":true,"sparseOk":true,"proxyArrOk":true,"deepFlatOk":true,"fillStrErr":true,"sortGcOk":true,"revGcOk":true}"#
    );
}

#[test]
fn object_own_keys_linear_time_and_index_order() {
    let reply = eval_one(
        r#"
        // #11: O(N) Object.keys / Object.getOwnPropertyNames / Reflect.ownKeys / spread on 2,000 keys.
        const big = {};
        for (let i = 0; i < 2000; i++) big["k" + i] = i;
        const ks = Object.keys(big);
        const names = Object.getOwnPropertyNames(big);
        const own = Reflect.ownKeys(big);
        const cloned = { ...big };
        const linearOk =
            ks.length === 2000 &&
            ks[0] === "k0" &&
            ks[1999] === "k1999" &&
            names.length === 2000 &&
            own.length === 2000 &&
            cloned.k0 === 0 &&
            cloned.k1999 === 1999;

        // Mixed array indices (dense + accessor on hole) + string + symbol stay in ECMA-262 order.
        const sym = Symbol("s");
        const arr = [10, , 30];
        Object.defineProperty(arr, "1", { get() { return 20; }, enumerable: true });
        arr.extra = 40;
        arr[sym] = 50;
        const arrOwn = Reflect.ownKeys(arr);
        const orderOk =
            arrOwn[0] === "0" &&
            arrOwn[1] === "1" &&
            arrOwn[2] === "2" &&
            arrOwn[3] === "length" &&
            arrOwn[4] === "extra" &&
            arrOwn[5] === sym;

        JSON.stringify({ linearOk, orderOk });
        "#,
    );
    assert_eq!(reply, r#"{"linearOk":true,"orderOk":true}"#);
}

#[test]
fn es2020_to_es2025_modern_core_builtins() {
    let reply = eval_one(
        r#"
        // 1. Error cause, Error.isError, AggregateError
        const rootErr = new TypeError("bad type", { cause: { code: 42 } });
        const aggErr = new AggregateError([rootErr, new RangeError("oor")], "many", { cause: "top" });
        const emptyMsgErr = new Error("");
        const noMsgErr = new Error();
        const errProxy = new Proxy(rootErr, {});
        const errOk = [
            rootErr.cause && rootErr.cause.code === 42,
            !Object.getOwnPropertyDescriptor(rootErr, "cause").enumerable,
            Object.getPrototypeOf(TypeError) === Error,
            Object.getPrototypeOf(AggregateError) === Error,
            aggErr instanceof AggregateError && aggErr instanceof Error,
            aggErr.message === "many" && aggErr.cause === "top",
            Array.isArray(aggErr.errors) && aggErr.errors.length === 2 && aggErr.errors[0] === rootErr,
            Object.hasOwn(emptyMsgErr, "message") && !Object.hasOwn(noMsgErr, "message"),
            Error.isError(rootErr) === true,
            Error.isError(aggErr) === true,
            Error.isError(errProxy) === false,
            Error.isError({ name: "Error", message: "fake" }) === false,
            Error.isError(null) === false,
        ].every(Boolean);

        // 2. Object.groupBy & Map.groupBy
        const items = [{ k: "a", v: 1 }, { k: "b", v: 2 }, { k: "a", v: 3 }];
        const og = Object.groupBy(items, (x) => x.k);
        const mg = Map.groupBy([1, 2, 3, 4], (x) => (x % 2 === 0 ? "even" : "odd"));
        const groupOk = [
            Object.getPrototypeOf(og) === null,
            og.a.length === 2 && og.a[0].v === 1 && og.a[1].v === 3,
            og.b.length === 1 && og.b[0].v === 2,
            mg instanceof Map && mg.size === 2,
            mg.get("odd").join(",") === "1,3" && mg.get("even").join(",") === "2,4",
        ].every(Boolean);

        // 3. ES2025 Set methods (including Set-like objects & duplicates)
        const s1 = new Set([1, 2, 3]);
        const s2 = new Set([2, 3, 4]);
        const setLike = {
            size: 3,
            has(v) { return v === 2 || v === 4; },
            keys() { return [2, 2, 4][Symbol.iterator](); },
        };
        const setOk = [
            [...s1.union(s2)].join(",") === "1,2,3,4",
            [...s1.intersection(s2)].join(",") === "2,3",
            [...s1.difference(s2)].join(",") === "1",
            [...s1.symmetricDifference(s2)].join(",") === "1,4",
            [...s1.symmetricDifference(setLike)].join(",") === "1,3,4",
            new Set([2, 3]).isSubsetOf(s1) === true,
            s1.isSubsetOf(s2) === false,
            s1.isSupersetOf(new Set([1, 3])) === true,
            s1.isSupersetOf(s2) === false,
            s1.isDisjointFrom(new Set([4, 5])) === true,
            s1.isDisjointFrom(s2) === false,
        ].every(Boolean);

        // 4. ES2025 Iterator constructor, Iterator.from, and Iterator.prototype helpers
        let directIterErr = false;
        try { new Iterator(); } catch (e) { directIterErr = e instanceof TypeError; }
        class Counter extends Iterator {
            constructor(n) { super(); this.i = 0; this.n = n; }
            next() { return this.i < this.n ? { value: this.i++, done: false } : { value: undefined, done: true }; }
        }
        const fromSub = new Counter(6)
            .drop(1)
            .filter((x) => x % 2 === 1)
            .map((x, idx) => x * 10 + idx)
            .take(2)
            .toArray();
        const plainIter = {
            n: 0,
            closed: false,
            next() { return this.n < 5 ? { value: ++this.n, done: false } : { value: undefined, done: true }; },
            return() { this.closed = true; return { value: undefined, done: true }; },
        };
        const wrapped = Iterator.from(plainIter);
        const found = wrapped.find((x) => x === 3);
        const flatRes = Iterator.from([1, 2]).flatMap((x) => [x, x * 10]).toArray();
        let flatStrErr = false;
        try { Iterator.from([1]).flatMap(() => "ab").toArray(); } catch (e) { flatStrErr = e instanceof TypeError; }
        const reduced = Iterator.from([1, 2, 3, 4]).reduce((a, b) => a + b);
        const fromStr = Iterator.from("hi").toArray();
        let forEachSum = 0;
        Iterator.from([2, 4]).forEach((x, i) => { forEachSum += x + i; });
        const iterOk = [
            directIterErr,
            fromSub.join(",") === "10,31",
            found === 3 && plainIter.closed === true,
            flatRes.join(",") === "1,10,2,20",
            flatStrErr,
            reduced === 10,
            fromStr.join(",") === "h,i",
            forEachSum === 7,
            Iterator.from([2, 4, 6]).every((x) => x % 2 === 0) === true,
            Iterator.from([1, 3, 4]).some((x) => x % 2 === 0) === true,
            Iterator.prototype[Symbol.toStringTag] === "Iterator",
            Iterator.prototype.constructor === Iterator,
        ].every(Boolean);

        JSON.stringify({ errOk, groupOk, setOk, iterOk });
        "#,
    );
    assert_eq!(
        reply,
        r#"{"errOk":true,"groupOk":true,"setOk":true,"iterOk":true}"#
    );
    // Run a two-message eval_batch so microtasks drain between statements
    let replies = eval_batch(&[
        r#"
        let out = {};
        const wr = Promise.withResolvers();
        wr.resolve(99);
        Promise.allSettled([wr.promise, Promise.reject("nope")]).then((r) => {
            out.allSettled =
                r.length === 2 &&
                r[0].status === "fulfilled" && r[0].value === 99 &&
                r[1].status === "rejected" && r[1].reason === "nope";
        });
        Promise.any([Promise.reject("e1"), Promise.resolve("win")]).then((v) => {
            out.anyWin = v === "win";
        });
        Promise.any([Promise.reject("e1"), Promise.reject("e2")]).catch((e) => {
            out.anyFail = e instanceof AggregateError && e.errors.join(",") === "e1,e2";
        });
        Promise.any([]).catch((e) => {
            out.anyEmpty = e instanceof AggregateError && e.errors.length === 0;
        });
        Promise.try((a, b) => a + b, 20, 22).then((v) => {
            out.tryOk = v === 42;
        });
        Promise.try(() => { throw new RangeError("sync-boom"); }).catch((e) => {
            out.tryErr = e instanceof RangeError && e.message === "sync-boom";
        });
        "queued";
        "#,
        r#"JSON.stringify([out.allSettled, out.anyWin, out.anyFail, out.anyEmpty, out.tryOk, out.tryErr]);"#,
    ]);
    assert_eq!(replies[1], "[true,true,true,true,true,true]");
}

#[test]
fn es2023_to_es2025_resizable_buffer_float16_and_typed_array() {
    let reply = eval_one(
        r#"
        // 1. ResizableArrayBuffer + length-tracking TypedArray & DataView + transfer
        const rab = new ArrayBuffer(4, { maxByteLength: 16 });
        const fixedAb = new ArrayBuffer(4);
        const taAuto = new Uint16Array(rab);
        const taSubAuto = taAuto.subarray(1);
        const taFixed = new Uint16Array(rab, 0, 2);
        const dvAuto = new DataView(rab);
        const dvFixed = new DataView(rab, 0, 4);
        taAuto[0] = 11;
        taAuto[1] = 22;
        rab.resize(10);
        const afterGrow =
            rab.byteLength === 10 &&
            rab.maxByteLength === 16 &&
            rab.resizable === true &&
            fixedAb.resizable === false &&
            taAuto.length === 5 &&
            taSubAuto.length === 4 &&
            taFixed.length === 2 &&
            dvAuto.byteLength === 10 &&
            taAuto[0] === 11 && taAuto[1] === 22 && taAuto[2] === 0;
        rab.resize(2);
        let dvOobErr = false;
        try { dvFixed.byteLength; } catch (e) { dvOobErr = e instanceof TypeError; }
        const afterShrink =
            taAuto.length === 1 &&
            taSubAuto.length === 0 &&
            taFixed.length === 0 &&
            taFixed.byteLength === 0 &&
            dvAuto.byteLength === 2 &&
            dvOobErr;

        rab.resize(4);
        taAuto[0] = 0x1234;
        const xfer = rab.transfer(6);
        const xferFixed = xfer.transferToFixedLength(4);
        const xferOk =
            rab.detached === true &&
            rab.byteLength === 0 &&
            rab.maxByteLength === 0 &&
            xfer.detached === true &&
            xferFixed.detached === false &&
            xferFixed.resizable === false &&
            xferFixed.byteLength === 4 &&
            new Uint16Array(xferFixed)[0] === 0x1234;

        // 2. Float16Array, Math.f16round, DataView getFloat16/setFloat16
        const f16 = new Float16Array([1.5, -0, 65504, 65520, 1.0009765625, 5.960464477539063e-8, NaN]);
        const dv16 = new DataView(new ArrayBuffer(4));
        dv16.setFloat16(0, 3.5, true);
        dv16.setFloat16(2, -2.25, false);
        let atomicsF16Err = false;
        try { Atomics.load(f16, 0); } catch (e) { atomicsF16Err = e instanceof TypeError; }
        const f16Ok = [
            Float16Array.BYTES_PER_ELEMENT === 2,
            f16[0] === 1.5,
            Object.is(f16[1], -0),
            f16[2] === 65504,
            f16[3] === Infinity,
            f16[4] === 1.0009765625,
            f16[5] === 5.960464477539063e-8,
            Number.isNaN(f16[6]),
            Math.f16round(1.337) === 1.3369140625,
            Object.is(Math.f16round(-0), -0),
            Math.f16round(100000) === Infinity,
            dv16.getFloat16(0, true) === 3.5,
            dv16.getFloat16(2, false) === -2.25,
            atomicsF16Err,
        ].every(Boolean);

        // 3. ES2023 TypedArray.prototype.{toReversed, toSorted, with, findLast, findLastIndex}
        const orig = new Int32Array([3, 1, 4, 1, 5]);
        const rev = orig.toReversed();
        const srt = orig.toSorted();
        const srtDesc = orig.toSorted((a, b) => b - a);
        const w = orig.with(-1, 99);
        const bi = new BigInt64Array([10n, 20n, 30n]);
        const biW = bi.with(1, 77n);
        let withOobErr = false;
        try { orig.with(10, 1); } catch (e) { withOobErr = e instanceof RangeError; }
        const taEs2023Ok = [
            orig.join(",") === "3,1,4,1,5",
            rev instanceof Int32Array && rev.join(",") === "5,1,4,1,3",
            srt instanceof Int32Array && srt.join(",") === "1,1,3,4,5",
            srtDesc.join(",") === "5,4,3,1,1",
            w instanceof Int32Array && w.join(",") === "3,1,4,1,99",
            biW instanceof BigInt64Array && biW[1] === 77n && bi[1] === 20n,
            orig.findLast((x) => x < 4) === 1,
            orig.findLastIndex((x) => x === 1) === 3,
            orig.findLast((x) => x > 100) === undefined,
            orig.findLastIndex((x) => x > 100) === -1,
            withOobErr,
        ].every(Boolean);

        JSON.stringify({ afterGrow, afterShrink, xferOk, f16Ok, taEs2023Ok });
        "#,
    );
    assert_eq!(
        reply,
        r#"{"afterGrow":true,"afterShrink":true,"xferOk":true,"f16Ok":true,"taEs2023Ok":true}"#
    );
}

#[test]
fn es2025_regexp_escape_modifiers_and_duplicate_named_groups() {
    let reply = eval_one(
        r#"
        // 1. RegExp.escape
        let nonStrErr = false;
        try { RegExp.escape(123); } catch (e) { nonStrErr = e instanceof TypeError; }
        const esc1 = RegExp.escape("foo.bar+baz?");
        const esc2 = RegExp.escape("a-b/c\n\t ");
        const escLead = RegExp.escape("1abc");
        const escSurr = RegExp.escape("\uD800");
        const escapeOk = [
            nonStrErr,
            esc1 === "\\x66oo\\.bar\\+baz\\?",
            esc2 === "\\x61\\x2db\\/c\\n\\t\\x20",
            escLead === "\\x31abc",
            escSurr === "\\ud800",
            new RegExp(RegExp.escape("a.b+c(1)$")).test("a.b+c(1)$"),
            !new RegExp(RegExp.escape("a.b")).test("axb"),
        ].every(Boolean);

        // 2. Inline modifiers `(?ims-ims:...)`
        const reMod1 = /(?i:abc)def/;
        const reMod2 = /(?-i:abc)def/i;
        const reMod3 = /(?s:a.b).c/;
        const reMod4 = /(?m:^mid$)/;
        let badMod1 = false;
        let badMod2 = false;
        try { new RegExp("(?-:a)"); } catch (e) { badMod1 = e instanceof SyntaxError; }
        try { new RegExp("(?i-i:a)"); } catch (e) { badMod2 = e instanceof SyntaxError; }
        const modifiersOk = [
            reMod1.test("ABCdef") === true,
            reMod1.test("ABCDEF") === false,
            reMod2.test("abcDEF") === true,
            reMod2.test("ABCdef") === false,
            reMod3.test("a\nbXc") === true,
            reMod3.test("a\nb\nc") === false,
            reMod4.test("top\nmid\nend") === true,
            badMod1 && badMod2,
        ].every(Boolean);

        // 3. Duplicate named capturing groups across alternatives + `\k<name>` + `d` indices + `$<name>`
        const reDup = /(?:(?<v>[a-z]+)|(?<v>[0-9]+))-\k<v>/d;
        const m1 = reDup.exec("hi-hi");
        const m2 = reDup.exec("42-42");
        const m3 = reDup.exec("hi-42");
        const rep = "42-42".replace(reDup, "[$<v>]");
        let sameAltErr = false;
        try { new RegExp("(?<x>a)(?<x>b)"); } catch (e) { sameAltErr = e instanceof SyntaxError; }
        const dupNamedOk = [
            m1 !== null && m1.groups.v === "hi" && m1.indices.groups.v.join(",") === "0,2",
            m2 !== null && m2.groups.v === "42" && m2.indices.groups.v.join(",") === "0,2",
            m3 === null,
            rep === "[42]",
            sameAltErr,
        ].every(Boolean);

        JSON.stringify({ escapeOk, modifiersOk, dupNamedOk });
        "#,
    );
    assert_eq!(
        reply,
        r#"{"escapeOk":true,"modifiersOk":true,"dupNamedOk":true}"#
    );
}

fn wat_js_array(wat: &str) -> String {
    let buf = wast::parser::ParseBuffer::new(wat).expect("parse buffer");
    let mut ast = wast::parser::parse::<wast::Wat>(&buf).expect("parse wat");
    let bytes = ast.encode().expect("encode wat");
    let nums: Vec<String> = bytes.iter().map(|b| b.to_string()).collect();
    format!("new Uint8Array([{}])", nums.join(","))
}

#[test]
fn webassembly_import_object_shared_resources_and_gc_refs() {
    // 1. JS function imports: scalar, externref, multi-value, re-entrancy, and exception propagation
    let cb_mod = wat_js_array(
        r#"(module
          (import "js" "addScaled" (func $add_scaled (param i32 i64 f64) (result i64)))
          (import "js" "tagObj" (func $tag_obj (param externref i32) (result externref i32)))
          (import "js" "reenter" (func $reenter (param i32) (result i32)))
          (import "js" "boom" (func $boom))
          (func (export "runScalar") (param i32 i64 f64) (result i64)
            (call $add_scaled (local.get 0) (local.get 1) (local.get 2)))
          (func (export "runTag") (param externref i32) (result externref i32)
            (call $tag_obj (local.get 0) (local.get 1)))
          (func (export "runReenter") (param i32) (result i32)
            (i32.add (i32.const 100) (call $reenter (local.get 0))))
          (func (export "doubleIt") (param i32) (result i32)
            (i32.mul (local.get 0) (i32.const 2)))
          (func (export "callBoom")
            (call $boom))
        )"#,
    );

    // 2. Shared Memory, Table, Global (both WebAssembly.Global and auto-boxed primitive) across two instances
    let writer_mod = wat_js_array(
        r#"(module
          (import "env" "mem" (memory 1 4))
          (import "env" "tbl" (table 2 8 funcref))
          (import "env" "extTbl" (table 2 8 externref))
          (import "env" "g" (global $g (mut i32)))
          (import "env" "k" (global $k i32))
          (func $internalSecret (param i32) (result i32)
            (i32.add (local.get 0) (global.get $k)))
          (elem declare func $internalSecret)
          (func (export "writeMem") (param i32 i32)
            (i32.store (local.get 0) (local.get 1)))
          (func (export "growMem") (param i32) (result i32)
            (memory.grow (local.get 0)))
          (func (export "bumpGlobal") (param i32) (result i32)
            (global.set $g (i32.add (global.get $g) (local.get 0)))
            (global.get $g))
          (func (export "installInternal") (param i32)
            (table.set 0 (local.get 0) (ref.func $internalSecret)))
          (func (export "getInternal") (result funcref)
            (ref.func $internalSecret))
          (func (export "setExt") (param i32 externref)
            (table.set 1 (local.get 0) (local.get 1)))
        )"#,
    );

    let reader_mod = wat_js_array(
        r#"(module
          (import "env" "mem" (memory 1 4))
          (import "env" "tbl" (table 2 8 funcref))
          (import "env" "extTbl" (table 2 8 externref))
          (import "env" "g" (global $g (mut i32)))
          (import "env" "bump" (func $bump (param i32) (result i32)))
          (type $i32_to_i32 (func (param i32) (result i32)))
          (func (export "readMem") (param i32) (result i32)
            (i32.load (local.get 0)))
          (func (export "memPages") (result i32)
            (memory.size))
          (func (export "callTable0") (param i32 i32) (result i32)
            (call_indirect 0 (type $i32_to_i32) (local.get 1) (local.get 0)))
          (func (export "getExt") (param i32) (result externref)
            (table.get 1 (local.get 0)))
          (func (export "readAndBump") (param i32) (result i32)
            (drop (call $bump (local.get 0)))
            (global.get $g))
        )"#,
    );

    // 3. Wasm-exported Memory + Global + externref identity for GC reclamation test
    let exported_mod = wat_js_array(
        r#"(module
          (memory (export "mem") 1 3)
          (global (export "cnt") (mut i32) (i32.const 7))
          (func (export "poke") (param i32 i32)
            (i32.store (local.get 0) (local.get 1)))
          (func (export "peek") (param i32) (result i32)
            (i32.load (local.get 0)))
          (func (export "inc") (result i32)
            (global.set 0 (i32.add (global.get 0) (i32.const 1)))
            (global.get 0))
          (func (export "idRef") (param externref) (result externref)
            (local.get 0))
        )"#,
    );

    let script = format!(
        r#"
        // 1. JS function imports, multi-value, re-entrancy, and exact exception propagation
        const thrownErr = new RangeError("exact-js-error-identity");
        let cbInst;
        let throwUndef = false;
        cbInst = new WebAssembly.Instance(new WebAssembly.Module({cb_mod}), {{
            js: {{
                addScaled(a, b, c) {{ return BigInt(a) + b + BigInt(Math.trunc(c)); }},
                tagObj(obj, n) {{ obj.seen = n; return [obj, n + 1]; }},
                reenter(x) {{ return cbInst.exports.doubleIt(x) + 5; }},
                boom() {{ if (throwUndef) throw undefined; throw thrownErr; }},
            }},
        }});
        const marker = {{ name: "m" }};
        const tagOut = cbInst.exports.runTag(marker, 9);
        // In-flight externref pinning: triggering GC during argument 2's valueOf()
        // must not sweep or alias argument 1's newly interned externref handle.
        const gcPinTarget = {{ pinned: "alive" }};
        const gcPinOut = cbInst.exports.runTag(gcPinTarget, {{
            valueOf() {{
                for (let i = 0; i < 4000; i++) ({{ g: i }});
                return 17;
            }},
        }});
        let caughtExact = false;
        try {{
            cbInst.exports.callBoom();
        }} catch (e) {{
            caughtExact = (e === thrownErr);
        }}
        let caughtUndef = false;
        throwUndef = true;
        try {{
            cbInst.exports.callBoom();
        }} catch (e) {{
            caughtUndef = (e === undefined);
        }}
        const jsImportOk = [
            cbInst.exports.runScalar(10, 20n, 3.9) === 33n,
            Array.isArray(tagOut) && tagOut[0] === marker && tagOut[1] === 10 && marker.seen === 9,
            Array.isArray(gcPinOut) && gcPinOut[0] === gcPinTarget && gcPinOut[1] === 18 && gcPinTarget.seen === 17,
            cbInst.exports.runReenter(21) === 147,
            caughtExact && caughtUndef,
        ].every(Boolean);

        // 2. Shared Memory, Table, Global, Wasm-to-Wasm func import, and synthesized internal funcref
        const sharedMem = new WebAssembly.Memory({{ initial: 1, maximum: 4 }});
        const sharedTbl = new WebAssembly.Table({{ element: "funcref", initial: 2, maximum: 8 }});
        const sharedExtTbl = new WebAssembly.Table({{ element: "externref", initial: 2, maximum: 8 }});
        const sharedGlb = new WebAssembly.Global({{ value: "i32", mutable: true }}, 10);

        new Int32Array(sharedMem.buffer)[0] = 12345;
        const writer = new WebAssembly.Instance(new WebAssembly.Module({writer_mod}), {{
            env: {{
                mem: sharedMem,
                tbl: sharedTbl,
                extTbl: sharedExtTbl,
                g: sharedGlb,
                k: 50,
            }},
        }});
        const reader = new WebAssembly.Instance(new WebAssembly.Module({reader_mod}), {{
            env: {{
                mem: sharedMem,
                tbl: sharedTbl,
                extTbl: sharedExtTbl,
                g: sharedGlb,
                bump: writer.exports.bumpGlobal,
            }},
        }});

        const jsWriteSeenByWasm = reader.exports.readMem(0) === 12345;
        writer.exports.writeMem(4, 67890);
        const wasmWriteSeenByOtherAndJs =
            reader.exports.readMem(4) === 67890 &&
            new Int32Array(sharedMem.buffer)[1] === 67890;

        const oldBuf = sharedMem.buffer;
        const prevPages = writer.exports.growMem(1);
        const growDetachedAndVisible =
            prevPages === 1 &&
            oldBuf.detached === true &&
            sharedMem.buffer.byteLength === 131072 &&
            reader.exports.memPages() === 2 &&
            new Int32Array(sharedMem.buffer)[1] === 67890;

        // Global shared across writer, reader, and JS
        const glbSharedOk =
            reader.exports.readAndBump(7) === 17 &&
            sharedGlb.value === 17 &&
            ((sharedGlb.value = 30), writer.exports.bumpGlobal(5) === 35) &&
            sharedGlb.value === 35;

        // Unexported internal Wasm function returned as funcref + installed into shared Table
        writer.exports.installInternal(1);
        const synthDirect = writer.exports.getInternal();
        const synthFromTbl = sharedTbl.get(1);
        const extVal = {{ hello: "table" }};
        writer.exports.setExt(0, extVal);
        const tblAndSynthOk = [
            typeof synthDirect === "function",
            synthDirect === synthFromTbl,
            synthDirect(7) === 57,
            reader.exports.callTable0(1, 9) === 59,
            reader.exports.getExt(0) === extVal,
            sharedExtTbl.get(0) === extVal,
        ].every(Boolean);

        // 3. Wasm-exported Memory & Global
        const expInst = new WebAssembly.Instance(new WebAssembly.Module({exported_mod}));
        expInst.exports.poke(0, 999);
        const expMemView = new Int32Array(expInst.exports.mem.buffer);
        const expRead = expMemView[0] === 999;
        expMemView[2] = 4242;
        const expWrite = expInst.exports.peek(8) === 4242;
        expInst.exports.mem.grow(1);
        const expMemOk = expRead && expWrite && expInst.exports.mem.buffer.byteLength === 131072;
        const expGlbOk =
            expInst.exports.cnt.value === 7 &&
            expInst.exports.inc() === 8 &&
            expInst.exports.cnt.value === 8 &&
            ((expInst.exports.cnt.value = 100), expInst.exports.inc() === 101);

        // 4. Cross-store externref GC reclamation via WASM_CTL_EXTERNREF_LIVE_IDS
        globalThis.__finalized = 0;
        globalThis.__fr = new FinalizationRegistry(() => {{ globalThis.__finalized++; }});
        for (let i = 0; i < 300; i++) {{
            const tmp = {{ idx: i }};
            globalThis.__fr.register(tmp, i);
            expInst.exports.idRef(tmp);
        }}
        globalThis.__phase4Res = {{
            jsImportOk,
            sharedMemOk: jsWriteSeenByWasm && wasmWriteSeenByOtherAndJs && growDetachedAndVisible,
            glbSharedOk,
            tblAndSynthOk,
            expMemOk,
            expGlbOk,
        }};
        "#
    );

    let replies = eval_batch(&[
        &script,
        // Turn 2: trigger GC so unreachable externref-passed objects are swept and FR callbacks queue
        "for (let i = 0; i < 6000; i++) ({ pad: i, arr: [i] }); 'gc-done'",
        // Turn 3: after Turn 2's microtask drain, FinalizationRegistry callbacks have fired
        "JSON.stringify({ ok: globalThis.__phase4Res.jsImportOk && globalThis.__phase4Res.sharedMemOk && globalThis.__phase4Res.glbSharedOk && globalThis.__phase4Res.tblAndSynthOk && globalThis.__phase4Res.expMemOk && globalThis.__phase4Res.expGlbOk && globalThis.__finalized > 0, finalizedCount: globalThis.__finalized, detail: globalThis.__phase4Res })",
    ]);
    assert!(
        replies[2].starts_with(r#"{"ok":true,"#),
        "Phase 4 WebAssembly JS API check failed: {}",
        replies[2]
    );
}

#[test]
fn gc_wasm_and_js_memory_safety_regressions() {
    let mod_111 = wat_js_array(
        r#"(module
            (import "env" "tbl" (table 2 funcref))
            (func $f (export "f") (result i32) (i32.const 111))
            (elem (i32.const 0) $f)
        )"#,
    );
    let mod_222 = wat_js_array(
        r#"(module
            (func (export "g") (result i32) (i32.const 222))
        )"#,
    );
    let mod_two_ext = wat_js_array(
        r#"(module
            (func (export "pair") (param externref externref) (result externref externref)
                (local.get 0) (local.get 1))
        )"#,
    );
    let mod_mem_write = wat_js_array(
        r#"(module
            (import "env" "memory" (memory 1))
            (func (export "write0") (param i32)
                (i32.store (i32.const 0) (local.get 0)))
            (func (export "read0") (result i32)
                (i32.load (i32.const 0)))
        )"#,
    );
    let mod_gen_mv = wat_js_array(
        r#"(module
            (import "env" "memory" (memory 1))
            (import "env" "gen" (func $gen (result i32 i32)))
            (func (export "run") (result i32)
                (drop (call $gen))
                (drop)
                (i32.load (i32.const 0)))
        )"#,
    );
    let mod_wasmgc = wat_js_array(
        r#"(module
            (type $s (struct (field i32)))
            (import "env" "f" (func $f (param i32) (result i32)))
            (func (export "run") (param i32) (result i32)
                (call $f (local.get 0)))
        )"#,
    );
    let mod_cb_loop = wat_js_array(
        r#"(module
            (import "env" "log" (func $log (result i32)))
            (func (export "run") (result i32) (call $log))
        )"#,
    );
    let mod_glb_i32 = wat_js_array(
        r#"(module
            (import "env" "base" (global i32))
            (func (export "get") (result i32) (global.get 0))
        )"#,
    );
    let mod_glb_i64 = wat_js_array(
        r#"(module
            (import "env" "big" (global i64))
            (func (export "get") (result i64) (global.get 0))
        )"#,
    );
    let mod_glb_mut = wat_js_array(
        r#"(module
            (import "env" "m" (global (mut i32)))
            (func (export "get") (result i32) (global.get 0))
        )"#,
    );
    let mod_dup_imp = wat_js_array(
        r#"(module
            (import "env" "f" (func $f1 (param i32) (result i32)))
            (import "env" "f" (func $f2 (param f64) (result f64)))
            (func (export "call1") (param i32) (result i32) (call $f1 (local.get 0)))
            (func (export "call2") (param f64) (result f64) (call $f2 (local.get 0)))
        )"#,
    );

    let script = format!(
        r#"
        const gcChurn = (n = 8000) => {{
            for (let i = 0; i < n; i++) ({{ pad: i, a: [i] }});
        }};

        // #1: Iterator.prototype.reduce keeps accumulator rooted across GC
        const reduceAcc = Array.from({{ length: 20000 }}, (_, i) => i)
            .values()
            .reduce((a, x) => ({{ prev: a ? a.x : -1, x }}), null);
        const f1Ok = reduceAcc && reduceAcc.x === 19999 && reduceAcc.prev === 19998;

        // #2: Set methods keep `has` rooted while `keys` getter triggers GC
        const setInter = new Set([1, 2, 3]).intersection({{
            size: 2,
            get has() {{ return v => v === 2; }},
            get keys() {{
                gcChurn(10000);
                return () => [2][Symbol.iterator]();
            }}
        }});
        const f2Ok = setInter.size === 1 && setInter.has(2);

        // #3: Table funcref wrapper keeps owning module alive (slot not recycled)
        const sharedTbl = new WebAssembly.Table({{ initial: 2, element: "anyfunc" }});
        let fFromTbl;
        {{
            const m1 = new WebAssembly.Module({mod_111});
            new WebAssembly.Instance(m1, {{ env: {{ tbl: sharedTbl }} }});
            gcChurn(8000);
            fFromTbl = sharedTbl.get(0);
        }}
        gcChurn(10000);
        const inst222 = new WebAssembly.Instance(new WebAssembly.Module({mod_222}));
        const f3Ok = fFromTbl() === 111 && inst222.exports.g() === 222 && fFromTbl() === 111;

        // #4: Multi-result (externref, externref) survives GC during result marshaling
        const pairInst = new WebAssembly.Instance(new WebAssembly.Module({mod_two_ext}));
        let f4Ok = true;
        for (let i = 0; i < 6000; i++) {{
            const a = {{ a: i }};
            const b = {{ b: i }};
            const res = pairInst.exports.pair(a, b);
            if (res[0] !== a || res[1] !== b) {{
                f4Ok = false;
                break;
            }}
        }}

        // #6: TypedArray.prototype.copyWithin handles RAB shrink without panicking:
        // length-tracking view clamps cleanly to 0; fixed-length view throws TypeError.
        const rab6a = new ArrayBuffer(8, {{ maxByteLength: 8 }});
        const u6a = new Uint8Array(rab6a);
        const r6a = u6a.copyWithin({{ valueOf() {{ rab6a.resize(0); return 0; }} }}, 1);
        let r6b = false;
        try {{
            const rab6b = new ArrayBuffer(8, {{ maxByteLength: 8 }});
            const u6b = new Uint8Array(rab6b, 0, 8);
            u6b.copyWithin({{ valueOf() {{ rab6b.resize(0); return 0; }} }}, 1);
        }} catch (e) {{
            r6b = e instanceof TypeError;
        }}
        const f6Ok = r6a === u6a && u6a.length === 0 && r6b;

        // #7: Reading memory.buffer preserves JS writes
        const mem7 = new WebAssembly.Memory({{ initial: 1 }});
        new Uint8Array(mem7.buffer)[0] = 42;
        new DataView(mem7.buffer).setUint32(4, 0x12345678, true);
        const f7Ok =
            new Uint8Array(mem7.buffer)[0] === 42 &&
            new DataView(mem7.buffer).getUint32(4, true) === 0x12345678;

        // #8: Typed-array views stay synced after WebAssembly.Memory wrapper is dropped
        function setupMemView() {{
            const memory = new WebAssembly.Memory({{ initial: 1 }});
            const inst = new WebAssembly.Instance(new WebAssembly.Module({mod_mem_write}), {{
                env: {{ memory }},
            }});
            const view = new Int32Array(memory.buffer);
            view[0] = 1;
            return {{ view, write0: inst.exports.write0, read0: inst.exports.read0 }};
        }}
        const mv8 = setupMemView();
        gcChurn(10000);
        mv8.write0(7);
        const viewSawWasm = mv8.view[0] === 7;
        mv8.view[0] = 99;
        const wasmSawView = mv8.read0() === 99;
        const f8Ok = viewSawWasm && wasmSawView;

        // #9: Generator multi-value import writing memory during conversion reaches Wasm
        const mem9 = new WebAssembly.Memory({{ initial: 1 }});
        const inst9 = new WebAssembly.Instance(new WebAssembly.Module({mod_gen_mv}), {{
            env: {{
                memory: mem9,
                *gen() {{
                    new Int32Array(mem9.buffer)[0] = 555;
                    yield 1;
                    yield 2;
                }},
            }},
        }});
        const f9Ok = inst9.exports.run() === 555 && new Int32Array(mem9.buffer)[0] === 555;

        // #10: WasmGC module with leading struct type links JS import & export cleanly
        const inst10 = new WebAssembly.Instance(new WebAssembly.Module({mod_wasmgc}), {{
            env: {{ f: x => x * 2 }},
        }});
        const f10Ok = inst10.exports.run(7) === 14;

        // #11: transfer() / transferToFixedLength() throw TypeError on Wasm memory buffer
        const mem11 = new WebAssembly.Memory({{ initial: 1 }});
        let t11a = false, t11b = false;
        try {{ mem11.buffer.transfer(); }} catch (e) {{ t11a = e instanceof TypeError; }}
        try {{ mem11.buffer.transferToFixedLength(); }} catch (e) {{ t11b = e instanceof TypeError; }}
        const f11Ok = t11a && t11b && mem11.buffer.byteLength === 65536;

        // #12: Moderately large Wasm memory either succeeds or throws catchable RangeError
        const f12Ok = (() => {{
            try {{
                const bigM = new WebAssembly.Memory({{ initial: 340 }});
                return bigM.buffer.byteLength === 340 * 65536;
            }} catch (e) {{
                return e instanceof RangeError;
            }}
        }})();
        gcChurn(4000);

        // #13: Dropping 25x 50-page Wasm memories reclaims host pages (subsequent 10MB alloc works)
        for (let i = 0; i < 25; i++) {{
            (() => new WebAssembly.Memory({{ initial: 50 }}))();
        }}
        const tenMb = new Uint8Array(10 * 1024 * 1024);
        tenMb[tenMb.length - 1] = 77;
        const f13Ok = tenMb[tenMb.length - 1] === 77;

        // #14: Short-lived instances with 1MB closure imports are reclaimed by GC
        const cbMod = new WebAssembly.Module({mod_cb_loop});
        let cbSum = 0;
        for (let i = 0; i < 80; i++) {{
            const reqBuf = new Uint8Array(1024 * 1024);
            reqBuf[0] = i & 0xff;
            const inst = new WebAssembly.Instance(cbMod, {{ env: {{ log: () => reqBuf[0] }} }});
            cbSum += inst.exports.run();
        }}
        const f14Ok = cbSum > 0;

        // #17: Bad global imports throw LinkError (never coerce undefined/string to 0)
        const gMod32 = new WebAssembly.Module({mod_glb_i32});
        const gMod64 = new WebAssembly.Module({mod_glb_i64});
        const gModMut = new WebAssembly.Module({mod_glb_mut});
        const expectLinkErr = fn => {{
            try {{ fn(); return false; }} catch (e) {{ return e instanceof WebAssembly.LinkError; }}
        }};
        const f17Ok =
            expectLinkErr(() => new WebAssembly.Instance(gMod32, {{ env: {{}} }})) &&
            expectLinkErr(() => new WebAssembly.Instance(gMod32, {{ env: {{ base: "x" }} }})) &&
            expectLinkErr(() => new WebAssembly.Instance(gMod64, {{ env: {{ big: undefined }} }})) &&
            expectLinkErr(() => new WebAssembly.Instance(gModMut, {{ env: {{ m: 5 }} }})) &&
            new WebAssembly.Instance(gMod32, {{ env: {{ base: 42 }} }}).exports.get() === 42 &&
            new WebAssembly.Instance(gMod64, {{ env: {{ big: 99n }} }}).exports.get() === 99n;

        // #18: Duplicate import names with different signatures link cleanly
        const dupInst = new WebAssembly.Instance(new WebAssembly.Module({mod_dup_imp}), {{
            env: {{ f: x => x + 1 }},
        }});
        const f18Ok = dupInst.exports.call1(41) === 42 && dupInst.exports.call2(1.5) === 2.5;

        // #19: `arguments` inside destructuring assignment and for-of target
        function fn19a(a) {{ [arguments[0]] = [5]; return arguments[0]; }}
        function fn19b(a) {{ for ([arguments[0]] of [[9]]) {{}} return arguments[0]; }}
        const f19Ok = fn19a(0) === 5 && fn19b(0) === 9;

        // #20: Computed key converted once for anonymous functions & supports Symbol
        let kCalls = 0;
        const kObj = {{ toString() {{ return "k" + kCalls++; }} }};
        const o20a = {{ [kObj]: () => 1 }};
        const kSym = {{ [Symbol.toPrimitive]() {{ return Symbol.iterator; }} }};
        const o20b = {{ [kSym]: () => 2 }};
        const f20Ok =
            kCalls === 1 &&
            typeof o20a.k0 === "function" &&
            o20a.k0.name === "k0" &&
            typeof o20b[Symbol.iterator] === "function" &&
            o20b[Symbol.iterator].name === "[Symbol.iterator]";

        // #21: toExponential and toPrecision round exact ties UP in magnitude
        const f21Ok =
            (12345).toExponential(3) === "1.235e+4" &&
            (25).toPrecision(1) === "3e+1" &&
            (12.5).toPrecision(2) === "13" &&
            (-12.5).toPrecision(2) === "-13" &&
            (99.5).toExponential(1) === "1.0e+2";

        // #22: Distinct Math.random() across realms created in same millisecond
        const sr22 = new ShadowRealm();
        const rMain = Math.random();
        const rChild = sr22.evaluate("Math.random()");
        const f22Ok = rMain !== rChild;

        // Also noted #2: Boxed String own keys and property descriptors
        const bs = Object("abc");
        const bsForIn = [];
        for (const k in bs) bsForIn.push(k);
        const bsDesc1 = Object.getOwnPropertyDescriptor(bs, "1");
        const bsDescLen = Object.getOwnPropertyDescriptor(bs, "length");
        const boxedStrOk =
            JSON.stringify(Object.keys(bs)) === '["0","1","2"]' &&
            JSON.stringify(bsForIn) === '["0","1","2"]' &&
            JSON.stringify(Object.getOwnPropertyNames(bs)) === '["0","1","2","length"]' &&
            bsDesc1 && bsDesc1.value === "b" && bsDesc1.enumerable === true && bsDesc1.writable === false &&
            bsDescLen && bsDescLen.value === 3 && bsDescLen.enumerable === false;

        JSON.stringify({{
            f1Ok, f2Ok, f3Ok, f4Ok, f6Ok, f7Ok, f8Ok, f9Ok, f10Ok, f11Ok,
            f12Ok, f13Ok, f14Ok, f17Ok, f18Ok, f19Ok, f20Ok, f21Ok, f22Ok, boxedStrOk
        }});
        "#,
        mod_111 = mod_111,
        mod_222 = mod_222,
        mod_two_ext = mod_two_ext,
        mod_mem_write = mod_mem_write,
        mod_gen_mv = mod_gen_mv,
        mod_wasmgc = mod_wasmgc,
        mod_cb_loop = mod_cb_loop,
        mod_glb_i32 = mod_glb_i32,
        mod_glb_i64 = mod_glb_i64,
        mod_glb_mut = mod_glb_mut,
        mod_dup_imp = mod_dup_imp,
    );

    let out = eval_one(&script);
    assert_eq!(
        out,
        r#"{"f1Ok":true,"f2Ok":true,"f3Ok":true,"f4Ok":true,"f6Ok":true,"f7Ok":true,"f8Ok":true,"f9Ok":true,"f10Ok":true,"f11Ok":true,"f12Ok":true,"f13Ok":true,"f14Ok":true,"f17Ok":true,"f18Ok":true,"f19Ok":true,"f20Ok":true,"f21Ok":true,"f22Ok":true,"boxedStrOk":true}"#,
        "external review regressions failed: {out}"
    );

    // #22 cross-domain: two domains started back-to-back must not repeat Math.random()
    let r1 = eval_one("String(Math.random())");
    let r2 = eval_one("String(Math.random())");
    assert_ne!(
        r1, r2,
        "Math.random() repeated across separate domains: {r1}"
    );
}

#[test]
fn fatal_import_callback_trap_terminates_domain() {
    let bytes_js = wat_js_array(
        r#"(module
            (import "env" "boom" (func $boom))
            (func (export "run") (call $boom))
        )"#,
    );

    // Spawn a JS domain with a tight 128-page (8 MiB) memory cap so an
    // infallible Rust allocation inside the JS import callback triggers an
    // unrecoverable `unreachable` abort; outer JS `try/catch` must NOT catch it.
    let kernel = Kernel::new(1);
    let (in_tx, in_rx) = kernel.create_channel(4, 64 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(4, 64 * 1024);
    let mut caps = CapTable::new();
    caps.set_allow_code_load(true);
    let h_in = caps.insert(in_rx).expect("insert rx");
    let h_out = caps.insert(out_tx).expect("insert tx");

    let mut spec = js_domain_spec(js_wasm_module());
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    spec.config = InstanceConfig {
        max_memory_pages: 128,
        ..InstanceConfig::default()
    };

    let handle = kernel.spawn(spec).expect("spawn js domain");
    let script = format!(
        r#"
        const inst = new WebAssembly.Instance(new WebAssembly.Module({bytes_js}), {{
            env: {{
                boom() {{
                    // Exhaust the 8 MiB store limit via infallible Heap::alloc growth
                    const arr = [];
                    while (true) arr.push({{ a: 1, b: 2, c: 3, d: 4 }});
                }},
            }},
        }});
        try {{
            inst.exports.run();
            "no-throw";
        }} catch (e) {{
            "caught:" + e.name;
        }}
        "#
    );
    in_tx.send_blocking(script.into_bytes()).expect("send");
    drop(in_tx);

    // The domain must terminate fatally rather than replying with "caught:RuntimeError".
    let reply = out_rx.recv_blocking();
    let outcome = handle.join();
    assert!(
        outcome.result.is_err(),
        "fatal engine abort in JS import callback must terminate domain, got reply={reply:?} outcome={:?}",
        outcome.result
    );
}

#[test]
fn wasm_unicode_and_regexp_abi_parity_handles_and_bounds() {
    use shoken::{Imports, Store};

    let mut store = Store::new(InstanceConfig::default());
    let u_inst = store
        .instantiate(common::unicode_module(), &Imports::new())
        .expect("instantiate shomado_unicode.wasm");
    let mut rx_imports = Imports::new();
    rx_imports.add_instance("unicode", &store, u_inst);
    let rx_inst = store
        .instantiate(common::regexp_module(), &rx_imports)
        .expect("instantiate shomado_regexp.wasm");

    let call_u = |store: &mut Store, name: &str, args: &[Val]| -> Vec<Val> {
        store
            .call(u_inst, name, args)
            .unwrap_or_else(|e| panic!("unicode.{name} failed: {e:?}"))
    };
    let call_rx = |store: &mut Store, name: &str, args: &[Val]| -> Vec<Val> {
        store
            .call(rx_inst, name, args)
            .unwrap_or_else(|e| panic!("regexp.{name} failed: {e:?}"))
    };

    // 1. Unicode WASM ABI: verify valid lookup and that 0x1_0000 never truncates to 0.
    let stage_u_name = |store: &mut Store, s: &str| {
        let bytes = s.as_bytes();
        call_u(store, "u_name_reset", &[Val::I32(bytes.len() as i32)]);
        for chunk in bytes.chunks(8) {
            let mut word = 0u64;
            for (i, &b) in chunk.iter().enumerate() {
                word |= u64::from(b) << (i * 8);
            }
            call_u(
                store,
                "u_name_write_u64",
                &[Val::I64(word as i64), Val::I32(chunk.len() as i32)],
            );
        }
    };
    stage_u_name(&mut store, "ASCII");
    let Val::I32(ascii_id) = call_u(&mut store, "u_lookup_staged", &[Val::I32(0)])[0] else {
        panic!("expected i32");
    };
    assert!(ascii_id >= 0);
    assert_eq!(
        call_u(&mut store, "u_prop_range_count", &[Val::I32(ascii_id)])[0],
        Val::I32(1)
    );
    assert_eq!(
        call_u(
            &mut store,
            "u_prop_range_count",
            &[Val::I32(ascii_id + 0x1_0000)]
        )[0],
        Val::I32(0)
    );
    assert_eq!(
        call_u(
            &mut store,
            "u_prop_range_packed",
            &[Val::I32(ascii_id + 0x1_0000), Val::I32(0)]
        )[0],
        Val::I64(-1)
    );
    assert_eq!(
        call_u(&mut store, "u_is_id_start", &[Val::I32('π' as i32)])[0],
        Val::I32(1)
    );
    assert_eq!(
        call_u(&mut store, "u_is_id_start", &[Val::I32(-1)])[0],
        Val::I32(0)
    );

    // 2. RegExp WASM ABI: positive i64 generational handles, stale/double-free safety, slot reuse.
    let stage_rx = |store: &mut Store, which: i32, s: &str| {
        let units: Vec<u16> = s.encode_utf16().collect();
        assert_eq!(
            call_rx(
                store,
                "rx_buf_reset",
                &[Val::I32(which), Val::I32(units.len() as i32)]
            )[0],
            Val::I32(0)
        );
        for chunk in units.chunks(4) {
            let mut word = 0u64;
            for (i, &u) in chunk.iter().enumerate() {
                word |= u64::from(u) << (i * 16);
            }
            assert_eq!(
                call_rx(
                    store,
                    "rx_buf_write_u64",
                    &[
                        Val::I32(which),
                        Val::I64(word as i64),
                        Val::I32(chunk.len() as i32)
                    ]
                )[0],
                Val::I32(0)
            );
        }
    };

    stage_rx(&mut store, 0, "(?<w>\\w+)-\\k<w>");
    stage_rx(&mut store, 1, "i");
    let Val::I64(h1) = call_rx(&mut store, "rx_compile", &[])[0] else {
        panic!("expected i64 handle");
    };
    assert_eq!(h1, 1i64 << 32); // generation 1, slot 0
    assert_eq!(call_rx(&mut store, "rx_live_count", &[])[0], Val::I32(1));

    stage_rx(&mut store, 2, "Foo-foo");
    assert_eq!(
        call_rx(
            &mut store,
            "rx_exec",
            &[Val::I64(h1), Val::I32(0), Val::I32(0)]
        )[0],
        Val::I32(1)
    );
    stage_rx(&mut store, 2, "nope");
    assert_eq!(
        call_rx(
            &mut store,
            "rx_exec",
            &[Val::I64(h1), Val::I32(0), Val::I32(0)]
        )[0],
        Val::I32(0)
    );

    // Free once -> 0; double-free -> ERR_INVALID_HANDLE (-1).
    assert_eq!(
        call_rx(&mut store, "rx_free", &[Val::I64(h1)])[0],
        Val::I32(0)
    );
    assert_eq!(
        call_rx(&mut store, "rx_free", &[Val::I64(h1)])[0],
        Val::I32(-1)
    );
    assert_eq!(call_rx(&mut store, "rx_live_count", &[])[0], Val::I32(0));

    // Reuse slot 0 -> generation 2; stale h1 free must NOT touch h2!
    stage_rx(&mut store, 0, "bar");
    stage_rx(&mut store, 1, "");
    let Val::I64(h2) = call_rx(&mut store, "rx_compile", &[])[0] else {
        panic!("expected i64 handle");
    };
    assert_eq!(h2, 2i64 << 32);
    assert_eq!(
        call_rx(&mut store, "rx_free", &[Val::I64(h1)])[0],
        Val::I32(-1)
    );
    assert_eq!(call_rx(&mut store, "rx_live_count", &[])[0], Val::I32(1));
    stage_rx(&mut store, 2, "bar");
    assert_eq!(
        call_rx(
            &mut store,
            "rx_exec",
            &[Val::I64(h2), Val::I32(0), Val::I32(0)]
        )[0],
        Val::I32(1)
    );
    assert_eq!(
        call_rx(
            &mut store,
            "rx_exec",
            &[Val::I64(h1), Val::I32(0), Val::I32(0)]
        )[0],
        Val::I32(-1)
    );

    // Syntax error returns ERR_SYNTAX (-3) with populated diagnostic string.
    stage_rx(&mut store, 0, "(unclosed");
    stage_rx(&mut store, 1, "");
    assert_eq!(call_rx(&mut store, "rx_compile", &[])[0], Val::I64(-3));
    let Val::I32(err_len) = call_rx(&mut store, "rx_error_len", &[])[0] else {
        panic!("expected i32");
    };
    assert!(err_len > 0);
}

#[test]
fn js_regexp_handle_limit_reclaims_ephemeral_and_throws_range_error_when_live() {
    let out = eval_one(
        r#"
        // 1. Creating > 4096 ephemeral RegExps succeeds because GC reclaims handles on limit pressure.
        let ephemeralHits = 0;
        for (let i = 0; i < 4500; i++) {
            if (new RegExp("a" + (i & 7)).test("a3")) ephemeralHits++;
        }

        // 2. Retaining > 4096 live RegExps triggers a RangeError (distinct from SyntaxError).
        const live = [];
        let limitErrName = "";
        try {
            for (let i = 0; i < 4200; i++) {
                live.push(new RegExp("x" + i));
            }
        } catch (e) {
            limitErrName = e.name;
        }
        JSON.stringify([ephemeralHits > 500, live.length <= 4096, limitErrName]);
        "#,
    );
    assert_eq!(out, r#"[true,true,"RangeError"]"#);
}

#[test]
fn tier0_bytecode_semantics_promotion_script_liveness_and_no_code_load_fallback() {
    // 1. Entry block-scoped let/const capture and direct-eval lexical capture.
    assert_eq!(
        eval_one("if (true) { const el = { n: 41 }; globalThis.f = () => el.n + 1; } f();"),
        "42"
    );
    assert_eq!(
        eval_one(r#"eval("let k = 3; [1, 2].map(x => x + k).join(',')")"#),
        "4,5"
    );

    // 2. Single-expression template literal ToString conversion cold and after tier-up.
    let pad = " ".repeat(9000);
    assert_eq!(
        eval_one("`${typeof `${5}`}:${`${1}` + 1}:${`${7}`.padStart(3, '0')}`"),
        "string:11:007"
    );
    assert_eq!(
        eval_one(&format!(
            "{pad}function fmt(x) {{ const a = 1; const b = 2; const c = 3; return typeof `${{x}}` + ':' + (`${{x}}` + 1); }} \
             let ok = true; for (let i = 0; i < 20; i++) {{ if (fmt(i) !== 'string:' + i + '1') ok = false; }} ok;"
        )),
        "true"
    );

    // 3. Lazy child direct eval & lazy arrow `arguments` inside a function.
    assert_eq!(
        eval_one(&format!(
            "{pad}(function () {{ var secret = 77; function peek() {{ let a=1,b=2,c=3,d=4; return eval('secret'); }} return peek(); }})()"
        )),
        "77"
    );
    assert_eq!(
        eval_one(&format!(
            "{pad}(function () {{ const g = () => {{ let a=1,b=2,c=3,d=4; return arguments[0] + 1; }}; return g(); }})(41)"
        )),
        "42"
    );

    // 4. Anonymous function name inference in Tier-0 scripts.
    assert_eq!(
        eval_one(
            "const add = (a, b) => a + b; const o = { m: function() {} }; `${add.name}:${o.m.name}`"
        ),
        "add:m"
    );

    // 5. Hot eager Tier-0 arrow closure promotes to WASM and computes recursively.
    assert_eq!(
        eval_one("const fib = (n) => (n < 2 ? n : fib(n - 1) + fib(n - 2)); fib(20);"),
        "6765"
    );

    // 6. Eager Tier-0 closure keeps its registered lazy script alive across major GCs.
    let mk_script = format!(
        "{pad}globalThis.mk = (v) => function () {{ let a = 1; let b = 2; let c = 3; let d = 4; return v + a + b + c + d; }}; 'ok';"
    );
    let gc_churn = "let s = 0; for (let i = 0; i < 60; i++) { const arr = new Array(500).fill(i); s += arr.length + eval('(() => { let x = 0; for (let j = 0; j < 2; j++) x += j; return x; })()'); } s;";
    let liveness_replies = eval_batch(&[&mk_script, gc_churn, "globalThis.mk(32)();"]);
    assert_eq!(liveness_replies[0], "ok");
    assert_eq!(liveness_replies[2], "42");

    // 7. Variable-bound loop inside a lazy function bypasses Tier-0 to WASM/OSR.
    assert_eq!(
        eval_one(&format!(
            "{pad}function sumN(n) {{ let s = 0; for (let i = 0; i < n; i++) s += i; return s; }} sumN(50000);"
        )),
        "1249975000"
    );

    // 7b. Indirect eval global var/function configurability, lazy `fn.length` with
    //     default params, and tenured Map/Set/Array updates with young objects across minor GCs.
    assert_eq!(
        eval_one(&format!(
            "{pad}const indirect = eval; \
             indirect('var gv_del = 1; function gf_del() {{ return 2; }}'); \
             const delOk = (delete globalThis.gv_del) && (delete globalThis.gf_del); \
             function defLen(a, b = 2, c) {{ let x = 1; let y = 2; let z = 3; return a + b + x + y + z; }} \
             const m = new Map(); const s = new Set(); const a = []; \
             for (let i = 0; i < 10000; i++) {{ m.set(i, {{ v: i }}); s.add(i); a.push({{ v: i }}); }} \
             for (let i = 0; i < 10000; i++) {{ m.set(i, {{ v: i + 1 }}); a[i] = {{ v: i + 2 }}; }} \
             `${{delOk}}:${{defLen.length}}:${{m.get(9999).v}}:${{s.has(9999)}}:${{a[9999].v}}`"
        )),
        "true:1:10000:true:10001"
    );

    // 8. Without `CODE_LOAD`, a working Tier-0 lazy function must NOT throw after
    //    crossing the 8-call tier-up threshold; failed promotion stays in Tier-0.
    let kernel = Kernel::new(1);
    let compiled = js_wasm_module();
    let (in_tx, in_rx) = kernel.create_channel(4, 64 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(4, 64 * 1024);

    let mut caps = CapTable::new();
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut spec = js_domain_spec(compiled);
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];

    let handle = kernel.spawn(spec).unwrap();
    let script_no_code_load = format!(
        "{pad}function inc(x) {{ let a = 1; let b = 2; let c = 3; return x + a + b + c; }} \
         inc(0) + inc(1) + inc(2) + inc(3) + inc(4) + inc(5) + inc(6) + inc(7) + inc(8) + inc(9) + inc(10) + inc(11);"
    );
    in_tx.send_host(script_no_code_load.into_bytes()).unwrap();
    drop(in_tx);

    let outcome = handle.join();
    assert_eq!(outcome.result, Ok(vec![Val::I32(0)]));
    let reply = common::decode_session_reply_text(&out_rx.recv_host().unwrap());
    // sum_{i=0..11} (i + 6) = 66 + 72 = 138
    assert_eq!(reply, "138");
}
