//! Pure-Rust native x86-64-v3 Cranelift JavaScript engine (`sho-js`) for
//! `shojs` and `websho`.
//!
//! Compiles ES6+ JavaScript via selective Tier-0 bytecode and direct
//! x86-64-v3 Cranelift Tier-1/Tier-2 machine code in W^X `CodeArena`s using a
//! 64-bit NaN-boxed `JsValue` ABI and a fixed-base `VirtualSlab` generational
//! mark-sweep GC.

pub mod abi;
pub mod ast;
pub mod bigint;
#[cfg(feature = "browser")]
pub mod browser;
pub mod builtins;
pub mod clif_emit;
pub mod clif_ir;
pub mod compiler;
pub mod date;
pub mod error;
pub mod ext;
pub mod feedback;
pub mod fxhash;
pub mod gc;
pub mod host;
pub mod intern;
pub mod intl;
pub mod jit_ssa;
pub mod js_string;
pub mod json;
pub mod lexer;
pub mod modules;
pub mod native_wasm;
pub mod node;
pub mod parser;
pub mod proxy;
pub mod regexp_bridge;
pub mod regexp_builtins;
pub mod rt_abi;
pub mod runtime;
pub mod shadow_realm;
pub mod temporal;
pub mod ts_strip;
pub mod typed_array;
pub mod value;
pub mod vm;
pub mod wasm_api;
pub mod wasm_emit;

#[cfg(test)]
mod compiler_tests {
    use crate::compiler::compile_program_to_wasm;
    use crate::parser::{parse_module, parse_program};
    use crate::runtime::Runtime;

    fn compile_src(src: &str) -> crate::compiler::CompiledProgram {
        let mut rt = Runtime::new();
        let prog = parse_program(src, false).unwrap_or_else(|e| panic!("parse failed: {e}"));
        compile_program_to_wasm(&mut rt, 0, &prog).unwrap_or_else(|e| panic!("compile failed: {e}"))
    }

    #[test]
    fn compiler_emits_valid_wasm_header_for_numeric_loops_and_closures() {
        let compiled = compile_src(
            r#"
            function makeAdder(base) {
                let acc = base;
                return (x) => { acc += x; return acc; };
            }
            const add = makeAdder(10);
            let sum = 0;
            for (let i = 0; i < 100; i++) {
                sum += add(i);
            }
            sum;
            "#,
        );
        assert!(compiled.code_size() > 64);
    }

    #[test]
    fn parser_rejects_syntax_errors_and_excessive_nesting_cleanly() {
        let err_str = parse_program("let s = \"unterminated;", false).unwrap_err();
        assert!(
            err_str.message.contains("unterminated string"),
            "got {err_str}"
        );
        let err_cmt = parse_program("/* unclosed", false).unwrap_err();
        assert!(
            err_cmt.message.contains("unterminated block comment"),
            "got {err_cmt}"
        );
        let err_tail_cmt = parse_program("let x = 1; /* unclosed", false).unwrap_err();
        assert!(
            err_tail_cmt.message.contains("unterminated block comment"),
            "got {err_tail_cmt}"
        );
        assert!(parse_program("1 + * 2", false).is_err());
        assert!(parse_program("1 = 2", false).is_err());
        assert!(parse_program("break;", false).is_err());
        assert!(parse_program("continue;", false).is_err());
        assert!(parse_program("return 1;", false).is_err());
        assert!(parse_program("const x;", false).is_err());

        // Adversarial true syntactic nesting still fails cleanly with SyntaxError.
        let deep_parens = format!("{}1{}", "(".repeat(200), ")".repeat(200));
        assert!(parse_program(&deep_parens, false).is_err());
        let deep_blocks = format!("{}1{}", "{".repeat(200), "}".repeat(200));
        assert!(parse_program(&deep_blocks, false).is_err());
        let deep_arrow = format!("{}1", "x=>".repeat(200));
        assert!(parse_program(&deep_arrow, false).is_err());
        let deep_nested_cons_ternary = format!("{}0{}", "1?".repeat(200), ":0".repeat(200));
        assert!(parse_program(&deep_nested_cons_ternary, false).is_err());

        // Iterative parser paths (unary, assignment, chained alt ternary, else-if,
        // binary, and realistic 60-deep nested expressions like wasm2js bundles)
        // succeed in O(1) stack without hitting MAX_PARSE_DEPTH.
        let deep_unary = format!("{}1", "!".repeat(300));
        assert!(parse_program(&deep_unary, false).is_ok());
        let deep_assign = format!("{}1", "a=".repeat(300));
        assert!(parse_program(&deep_assign, false).is_ok());
        let deep_alt_ternary = format!("{}0", "1?0:".repeat(300));
        assert!(parse_program(&deep_alt_ternary, false).is_ok());
        let mut bounded_else_if = String::from("if (x === 0) { y = 0; }");
        for i in 1..100 {
            bounded_else_if.push_str(&format!(" else if (x === {i}) {{ y = {i}; }}"));
        }
        assert!(parse_program(&bounded_else_if, false).is_ok());
        let mut excessive_else_if = String::from("if (x === 0) { y = 0; }");
        for i in 1..5000 {
            excessive_else_if.push_str(&format!(" else if (x === {i}) {{ y = {i}; }}"));
        }
        let err_if = parse_program(&excessive_else_if, false).unwrap_err();
        assert!(
            err_if.message.contains("maximum nesting depth exceeded"),
            "got {err_if}"
        );
        let nested_60 = format!("{}1{}", "(".repeat(60), ")".repeat(60));
        assert!(parse_program(&nested_60, false).is_ok());
    }

    #[test]
    fn tla_walker_handles_long_chains_and_large_tla_modules_compile() {
        // Long left-nested binary and member/call chains must not overflow stack in `program_has_top_level_await`.
        let mut sum_chain = String::from("export const s = p0");
        for i in 1..5000 {
            sum_chain.push_str(&format!(" + p{i}"));
        }
        sum_chain.push(';');
        let prog_sum = parse_module(&sum_chain).expect("parse long sum module");
        assert!(!crate::modules::program_has_top_level_await(&prog_sum.body));

        let mut call_chain = String::from("export const c = x");
        for _ in 0..5000 {
            call_chain.push_str(".a()");
        }
        call_chain.push(';');
        let prog_call = parse_module(&call_chain).expect("parse long call chain module");
        assert!(!crate::modules::program_has_top_level_await(
            &prog_call.body
        ));

        let sum_with_tla = format!("{sum_chain}\nexport const v = await p0;");
        let prog_sum_tla = parse_module(&sum_with_tla).expect("parse long sum + tla");
        assert!(crate::modules::program_has_top_level_await(
            &prog_sum_tla.body
        ));

        // Large TLA module with >350 top-level `if` statements (>900 CFG blocks)
        // and thousands of top-level calls must compile cleanly without hitting
        // the old 900-block cap or exhausting shadow-stack slots.
        let mut big_tla = String::from("let acc = 0;\n");
        for i in 0..400 {
            big_tla.push_str(&format!("if (acc === {i}) {{ acc = {}; }}\n", i + 1));
        }
        for _ in 0..2000 {
            big_tla.push_str("acc = acc + 1;\n");
        }
        big_tla.push_str("export const done = await Promise.resolve(acc);\n");
        let prog_big = parse_module(&big_tla).expect("parse large TLA module");
        assert!(crate::modules::program_has_top_level_await(&prog_big.body));
        let mut rt = Runtime::new();
        let locals = vec![
            crate::modules::ModuleLocalBinding {
                name: "acc".to_owned(),
                slot: 0,
                is_const: false,
                is_var: false,
            },
            crate::modules::ModuleLocalBinding {
                name: "done".to_owned(),
                slot: 1,
                is_const: true,
                is_var: false,
            },
        ];
        let compiled = crate::compiler::compile_module_to_wasm(&mut rt, 0, &prog_big, &locals)
            .expect("large TLA module must compile");
        assert!(compiled.code_size() > 0);
    }

    #[test]
    fn compiler_handles_classes_destructuring_switch_and_try_finally() {
        let compiled = compile_src(
            r#"
            class Base {
                constructor(v) { this.v = v; }
                getVal() { return this.v; }
            }
            class Child extends Base {
                constructor(v) { super(v * 2); }
                getVal() { return super.getVal() + 1; }
            }
            const { a, b = 10, ...rest } = { a: 1, c: 3 };
            const [x, , ...tail] = [10, 20, 30, 40];
            let out = 0;
            try {
                switch (a) {
                    case 1: out = new Child(x).getVal(); break;
                    default: out = -1;
                }
            } catch (e) {
                out = -2;
            } finally {
                out += b + tail.length + rest.c;
            }
            out;
            "#,
        );
        assert!(compiled.code_size() > 64);
    }

    #[test]
    fn lexer_distinguishes_regexp_literals_from_division_and_validates_early_errors() {
        // Division contexts
        assert!(parse_program("const x = (10) / 2;", false).is_ok());
        assert!(parse_program("const x = { a: 1 } / 2;", false).is_ok());
        assert!(parse_program("const x = function() {} / 2;", false).is_ok());
        assert!(parse_program("let a = 4; a++ / 2;", false).is_ok());
        assert!(parse_program("const obj = { return: 8 }; obj.return / 2;", false).is_ok());
        assert!(parse_program("let x = 10; x /= 2;", false).is_ok());

        // RegExp contexts (including slash inside character class and `=` body)
        assert!(parse_program("if (true) /foo\\/bar/gi;", false).is_ok());
        assert!(parse_program("while (false) /[/]/u;", false).is_ok());
        assert!(parse_program("{ let x = 1; } /=/g;", false).is_ok());
        assert!(parse_program("function f(a = {}) {} /abc/s;", false).is_ok());
        assert!(parse_program("const r = /(?<n>\\d+)/d;", false).is_ok());
        assert!(parse_program("function* g() { yield /hi/i; }", false).is_ok());

        // Compile literal into valid compiled module
        let compiled = compile_src("const r = /(?<w>\\w+)/gi; r;");
        assert!(compiled.code_size() > 0);

        // Early parse-time SyntaxErrors (even in dead code)
        assert!(parse_program("if (false) { /[unclosed/; }", false).is_err());
        assert!(parse_program("function dead() { /a/gg; }", false).is_err());
        assert!(parse_program("function dead() { /a/z; }", false).is_err());
        assert!(parse_program("const bad = /a/\u{005C}u0067;", false).is_err());
    }

    #[test]
    fn gc_sweep_reclaims_regexp_handles_in_shomado_regexp() {
        let mut rt = Runtime::new();
        let before = rt.heap.regexp.live_count();
        {
            let mut rt = rt.inhibit_gc();
            for _ in 0..32 {
                let _ = rt.alloc_regexp("(?<x>a+b)", "gi", None).unwrap();
            }
            assert_eq!(rt.heap.regexp.live_count(), before + 32);
        }
        rt.gc_collect();
        assert_eq!(rt.heap.regexp.live_count(), before);
    }

    #[test]
    fn native_runtimes_have_isolated_regexp_stores() {
        let mut rt_a = Runtime::new();
        let mut rt_b = Runtime::new();
        assert_eq!(rt_a.heap.regexp.live_count(), 0);
        assert_eq!(rt_b.heap.regexp.live_count(), 0);

        {
            let mut rt_a = rt_a.inhibit_gc();
            for _ in 0..8 {
                let _ = rt_a.alloc_regexp("foo+", "g", None).unwrap();
            }
            assert_eq!(rt_a.heap.regexp.live_count(), 8);
            assert_eq!(rt_b.heap.regexp.live_count(), 0);

            let _ = rt_b.alloc_regexp("bar+", "i", None).unwrap();
            assert_eq!(rt_a.heap.regexp.live_count(), 8);
            assert_eq!(rt_b.heap.regexp.live_count(), 1);
        }

        rt_a.gc_collect();
        assert_eq!(rt_a.heap.regexp.live_count(), 0);
        assert_eq!(rt_b.heap.regexp.live_count(), 1);
    }

    #[test]
    fn parser_supports_async_await_and_async_iteration_syntax() {
        // Valid async declarations, expressions, arrows, methods, and for-await-of.
        let valid = [
            "async function f(a, b = 1) { return await a + b; }",
            "async function* g(x) { yield await x; yield* x; }",
            "const f = async function() { return await 1; };",
            "const g = async function* gen() { yield await 2; };",
            "const a1 = async x => await x;",
            "const a2 = async (x, y = 1) => { return await x + y; };",
            "const a3 = async ({ a = 1 }, ...rest) => await a;",
            "const o = { async m() { return await 1; }, async *g() { yield await 2; }, async() {}, async: 3, async };",
            "class C { async m() { return await 1; } async *g() { yield await 2; } static async s() {} static async *sg() {} async() {} }",
            "async function f(xs) { for await (const x of xs) {} for await (let y of xs) {} for await (var z of xs) {} let w; for await (w of xs) {} }",
            // RegExp contexts around async/await
            "async function f() { return await /abc/gi; }",
            "async function f() {} /abc/g;",
            // Non-async uses of contextual `async` / `await`
            "const async = 1; async(2); async\nfunction f() {}",
            "async\n(x);",
            "async;\n() => 1;",
            "async\nx => x;",
            "function sync(await) { return await + 1; }",
            "async function f() { function inner(a = await) { return a; } return inner; }",
            // Parenthesized await as exponentiation base
            "async function f() { return (await 2) ** 3; }",
            "async function f() { return await (2 ** 3); }",
        ];
        for src in valid {
            assert!(
                parse_program(src, false).is_ok(),
                "expected valid JS to parse: {src}"
            );
        }

        // Early SyntaxErrors required by ECMA-262.
        let invalid = [
            "async\n() => 1;",
            "async function f(a = await 1) {}",
            "async function f(a = await) {}",
            "async function f(await) {}",
            "const f = async (a = await 1) => {};",
            "const f = async (a = await) => {};",
            "const f = async (await) => {};",
            "const f = async await => {};",
            "async function f() { let x = await; }",
            "async function f() { let x = a\\u0077ait; }",
            "async function f() { return { await }; }",
            "async function f() { return await 2 ** 3; }",
            "async function f() { const g = (a = await 1) => {}; }",
            "async function* g(a = yield) {}",
            "async function* g(a = await) {}",
            "if (true) async function f() {}",
            "if (true) async function* g() {}",
            "class C { async constructor() {} }",
            "class C { async *constructor() {} }",
            "function f(xs) { for await (const x of xs) {} }",
            "async function f(xs) { for await (const x in xs) {} }",
            "async function f() { for await (let i = 0; i < 1; i++) {} }",
            "async ()\n=> 1;",
            "a\\u0073ync function f() {}",
            "async function f() { a\\u0077ait 1; }",
        ];
        for src in invalid {
            assert!(
                parse_program(src, false).is_err(),
                "expected SyntaxError for: {src}"
            );
        }
    }

    #[test]
    fn compiler_emits_valid_wasm_for_async_await_and_async_generators() {
        let compiled = compile_src(
            r#"
            async function fetchAndSum(xs, base = 0) {
                let total = base;
                try {
                    for await (const x of xs) {
                        if (x < 0) break;
                        total += await x;
                    }
                } catch (e) {
                    total = -1;
                } finally {
                    total += await 0;
                }
                return total;
            }
            const arrow = async (a, b) => (await a) + (await b);
            async function* gen(xs) {
                yield await 1;
                yield* xs;
                return await 2;
            }
            class Svc {
                async run(x) { return await this.work(x); }
                async *stream(xs) { for await (const x of xs) yield x; }
            }
            [fetchAndSum, arrow, gen, Svc];
            "#,
        );
        assert!(compiled.code_size() > 256);
    }
}

#[cfg(test)]
mod native_jit_tests {
    use crate::abi::{runtime_direct_eval_hook, runtime_eval_hook};
    use crate::compiler::eval_script_source;
    use crate::runtime::Runtime;
    use crate::value::JsValue;

    fn make_native_rt() -> Box<Runtime> {
        let mut rt = Box::new(Runtime::new());
        rt.eval_compiler = Some(runtime_eval_hook);
        rt.direct_eval_compiler = Some(runtime_direct_eval_hook);
        rt
    }

    fn eval_str(src: &str) -> String {
        let mut rt = make_native_rt();
        let val = eval_script_source(&mut rt, src, false).unwrap_or_else(|_| {
            let exc = rt.pending_exception;
            panic!("JS threw: {}", rt.format_display(exc));
        });
        rt.run_event_loop().unwrap_or_else(|_| {
            let exc = rt.pending_exception;
            panic!("event loop threw: {}", rt.format_display(exc));
        });
        rt.format_display(val)
    }

    #[test]
    fn native_cranelift_executes_loops_closures_math_and_fast_calls() {
        let out = eval_str(
            r#"
            function makeAdder(base) {
                let acc = base;
                return (x) => { acc += x; return acc; };
            }
            const add = makeAdder(10);
            let sum = 0;
            for (let i = 0; i < 100; i++) {
                sum += add(i);
            }
            function fib(n) {
                if (n <= 1) return n;
                return fib(n - 1) + fib(n - 2);
            }
            const imul = Math.imul(0x1234567, 0x7654321);
            const arr = [1, 2, 3, 4, 5].map(x => x * x).filter(x => x > 5);
            [sum, fib(14), imul, arr.join(",")].join("|");
            "#,
        );
        let expected_imul = 0x1234567i32.wrapping_mul(0x7654321i32);
        assert_eq!(out, format!("167650|377|{expected_imul}|9,16,25"));
    }

    #[test]
    fn native_cranelift_executes_classes_polymorphic_ics_typed_arrays_and_exceptions() {
        let out = eval_str(
            r#"
            class Base {
                #secret;
                constructor(v) { this.v = v; this.#secret = v + 100; }
                getVal() { return this.v + this.#secret; }
            }
            class Child extends Base {
                constructor(v) { super(v * 2); this.tag = "c"; }
                getVal() { return super.getVal() + 1; }
            }
            // Polymorphic property IC across 4 distinct shapes + prototype getter.
            function readX(o) { return o.x; }
            const proto = { get x() { return 40; } };
            const objs = [
                { x: 1 },
                { a: 0, x: 2 },
                { b: 0, c: 0, x: 3 },
                Object.create(proto),
            ];
            let poly = 0;
            for (let i = 0; i < 20; i++) {
                poly += readX(objs[i & 3]);
            }
            const ta = new Int32Array(16);
            for (let i = 0; i < ta.length; i++) ta[i] = i * 3;
            let taSum = 0;
            for (let i = 0; i < ta.length; i++) taSum += ta[i];

            let caught = 0;
            try {
                switch (2) {
                    case 1: caught = 10; break;
                    case 2: throw new Error("boom");
                    default: caught = 20;
                }
            } catch (e) {
                caught = e.message === "boom" ? 7 : -1;
            } finally {
                caught += 100;
            }
            [new Child(5).getVal(), poly, taSum, caught].join("|");
            "#,
        );
        assert_eq!(out, "121|230|360|107");
    }

    #[test]
    fn native_cranelift_executes_generators_async_await_eval_and_delazification() {
        let out = eval_str(
            r#"
            function* gen(n) {
                for (let i = 1; i <= n; i++) {
                    yield i * 10;
                }
                return 999;
            }
            const g = gen(3);
            const gVals = [];
            for (;;) {
                const r = g.next();
                gVals.push(r.value);
                if (r.done) break;
            }
            let asyncRes = 0;
            async function compute(a) {
                const x = await Promise.resolve(a * 2);
                const y = await Promise.resolve(x + 5);
                return y;
            }
            compute(20).then(v => { asyncRes = v; });

            function outer(k) {
                let z = 7;
                return eval("k + z");
            }
            globalThis.__out = () => [gVals.join(","), asyncRes, outer(5)].join("|");
            "ok";
            "#,
        );
        assert_eq!(out, "ok");

        // Run with event loop drain before reading `asyncRes`.
        let mut rt = make_native_rt();
        eval_script_source(
            &mut rt,
            r#"
            globalThis.res = 0;
            async function run() {
                async function* stream() {
                    yield await Promise.resolve(10);
                    yield await Promise.resolve(20);
                    yield await Promise.resolve(30);
                }
                let sum = 0;
                for await (const v of stream()) sum += v;
                globalThis.res = sum;
            }
            run();
            "#,
            false,
        )
        .expect("async script should succeed");
        rt.run_event_loop().expect("event loop should drain");
        let got = eval_script_source(&mut rt, "globalThis.res", false).expect("read res");
        assert_eq!(rt.format_display(got), "60");
    }

    #[test]
    fn native_webassembly_zero_copy_memory_grow_and_js_import_callbacks() {
        let out = eval_str(
            r#"
            // Minimal valid WASM module:
            //   (import "env" "mem" (memory 1 4))
            //   (import "env" "cb" (func $cb (param i32) (result i32)))
            //   (func (export "touch") (param $off i32) (result i32)
            //     (local $v i32)
            //     (local.set $v (i32.load (local.get $off)))
            //     (i32.store (local.get $off) (call $cb (local.get $v)))
            //     (i32.load (local.get $off)))
            const wasmBytes = new Uint8Array([
                0x00,0x61,0x73,0x6d, 0x01,0x00,0x00,0x00,
                // Type section: 1 type (i32) -> i32
                0x01,0x06, 0x01, 0x60, 0x01,0x7f, 0x01,0x7f,
                // Import section: env.mem (memory 1..4), env.cb (func 0)
                0x02,0x16, 0x02,
                  0x03,0x65,0x6e,0x76, 0x03,0x6d,0x65,0x6d, 0x02, 0x01, 0x01, 0x04,
                  0x03,0x65,0x6e,0x76, 0x02,0x63,0x62,       0x00, 0x00,
                // Function section: 1 func of type 0
                0x03,0x02, 0x01, 0x00,
                // Export section: "touch" -> func 1
                0x07,0x09, 0x01, 0x05,0x74,0x6f,0x75,0x63,0x68, 0x00, 0x01,
                // Code section: local i32; local.set 1 (i32.load (local.get 0));
                //   i32.store (local.get 0) (call 0 (local.get 1)); i32.load (local.get 0)
                0x0a,0x1b, 0x01, 0x19, 0x01, 0x01,0x7f,
                  0x20,0x00, 0x28,0x02,0x00, 0x21,0x01,
                  0x20,0x00, 0x20,0x01, 0x10,0x00, 0x36,0x02,0x00,
                  0x20,0x00, 0x28,0x02,0x00,
                0x0b,
            ]);
            const mem = new WebAssembly.Memory({ initial: 1, maximum: 4 });
            const bufBefore = mem.buffer;
            const view = new Int32Array(bufBefore);
            view[0] = 21;
            const mod = new WebAssembly.Module(wasmBytes);
            const inst = new WebAssembly.Instance(mod, {
                env: {
                    mem,
                    cb: (x) => x * 2 + 1,
                },
            });
            const ret = inst.exports.touch(0);
            const seenInView = view[0];
            const oldPages = mem.grow(1);
            const oldDetached = bufBefore.byteLength;
            const newLen = mem.buffer.byteLength;
            const viewAfter = new Int32Array(mem.buffer);
            const preserved = viewAfter[0];
            viewAfter[16384] = 77;
            const grownRet = inst.exports.touch(16384 * 4);
            [ret, seenInView, oldPages, oldDetached, newLen, preserved, grownRet].join("|");
            "#,
        );
        assert_eq!(out, "43|43|1|0|131072|43|155");
    }

    #[test]
    fn native_cranelift_tier2_background_upgrade_patches_func_table_and_preserves_semantics() {
        let mut rt = make_native_rt();
        rt.lazy_parse_config = crate::parser::LazyParseConfig::DISABLED;
        let fn_val = eval_script_source(
            &mut rt,
            r#"
            function hotSum(n) {
                let s = 0;
                for (let i = 0; i < n; i++) s = (s + i) | 0;
                return s;
            }
            hotSum;
            "#,
            false,
        )
        .expect("compile hotSum");
        let fn_ref = fn_val.as_object_ref().expect("function object");
        let (script_id, table_slot) = match rt.heap.get_object(fn_ref).kind {
            crate::gc::ObjectKind::Function(crate::gc::JsFunction::Compiled(cf)) => {
                (cf.script_id, cf.table_slot)
            }
            _ => panic!("expected compiled function"),
        };
        let tier1_ptr = rt.func_table[table_slot as usize];
        assert!(!tier1_ptr.is_null());

        let r1 = rt
            .call_value(fn_val, JsValue::UNDEFINED, &[JsValue::from_i32(100)])
            .expect("tier1 call");
        assert_eq!(r1.as_int(), Some(4950));

        // Force Tier-2 background compilation via threshold crossing.
        for _ in 0..5 {
            rt.maybe_tier_up_script(script_id, true, 1);
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !rt.pending_tier2_scripts.is_empty() {
            rt.poll_pending_tier2();
            if !rt.pending_tier2_scripts.is_empty() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out waiting for Tier-2 background compile"
                );
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }

        let tier2_ptr = rt.func_table[table_slot as usize];
        assert!(!tier2_ptr.is_null());
        assert_ne!(
            tier1_ptr, tier2_ptr,
            "Tier-2 promotion should patch func_table slot to newly compiled CodeArena"
        );
        let script = rt.scripts[script_id as usize].as_ref().unwrap();
        let tier1_retained = script
            .native_code
            .iter()
            .chain(script.retired_arenas.iter())
            .any(|a| {
                let addr = tier1_ptr as usize;
                addr >= a.base() as usize && addr < a.end()
            });
        assert!(
            tier1_retained,
            "Tier-1 arena must remain alive in native_code or retired_arenas until script unload"
        );

        // Invoke again through Tier-2 (now also eligible for fast-ABI dispatch).
        let r2 = rt
            .call_value(fn_val, JsValue::UNDEFINED, &[JsValue::from_i32(100)])
            .expect("tier2 call");
        assert_eq!(r2.as_int(), Some(4950));
    }

    #[test]
    fn single_script_loop_polls_and_enters_tier2_sibling_via_func_table() {
        let mut rt = make_native_rt();
        rt.lazy_parse_config = crate::parser::LazyParseConfig::DISABLED;
        let val = eval_script_source(
            &mut rt,
            r#"
            function innerSum(n) {
                let s = 0;
                for (let i = 0; i < n; i++) s += i;
                return s;
            }
            let total = 0;
            for (let r = 0; r < 60; r++) {
                total += innerSum(5000);
            }
            total;
            "#,
            false,
        )
        .expect("single-script loop");
        assert_eq!(rt.format_display(val), "749850000");
        assert!(
            rt.ssa_tier2_metas
                .values()
                .any(|m| m.ssa_func.name == "innerSum")
                || !rt.pending_tier2_scripts.is_empty(),
            "single-script loop must trigger Tier-2 promotion via loop check"
        );
        // Drain any still-in-flight background compilation and verify `innerSum`
        // actually installs into `ssa_tier2_metas` and executes accurately.
        for _ in 0..2000 {
            rt.poll_pending_tier2();
            if rt.pending_tier2_scripts.is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(
            rt.pending_tier2_scripts.is_empty(),
            "pending Tier-2 background compilation must complete cleanly"
        );
        assert!(
            rt.ssa_tier2_metas
                .values()
                .any(|m| m.ssa_func.name == "innerSum"),
            "innerSum must install into ssa_tier2_metas"
        );
        let t2_val = eval_script_source(&mut rt, "innerSum(5000)", false).expect("tier2 innerSum");
        assert_eq!(rt.format_display(t2_val), "12497500");
    }

    #[test]
    fn native_cranelift_survives_gc_stress() {
        let mut rt = make_native_rt();
        rt.heap.gc_stress = true;
        let val = eval_script_source(
            &mut rt,
            r#"
            function build(n) {
                const out = [];
                for (let i = 0; i < n; i++) {
                    out.push({ idx: i, label: "item-" + i });
                }
                return out.reduce((acc, o) => acc + o.idx, 0);
            }
            build(40);
            "#,
            false,
        )
        .expect("gc stress script should succeed");
        assert_eq!(rt.format_display(val), "780");
        assert!(rt.heap.collections > 0);
    }

    #[test]
    fn native_node_host_runs_fs_tcp_timers_and_proc_over_native_ring() {
        let tmp = std::env::temp_dir().join(format!("sho-native-ring-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("create temp dir");
        let tmp_str = tmp.to_string_lossy().into_owned();

        let mut caps = shoken::CapTable::new();
        caps.set_allow_log(true);
        caps.set_allow_random(true);
        caps.set_max_open_fds(256);
        caps.set_cwd(tmp_str.clone());
        caps.set_argv(vec!["shojs".to_owned(), "test.js".to_owned()]);
        caps.set_env(vec![("SHO_TEST_ENV".to_owned(), "native_ok".to_owned())]);
        caps.set_net_policy(shoken::NetPolicy::loopback_only());
        let mut proc_pol = shoken::ProcPolicy::deny_all();
        proc_pol.allow_spawn = true;
        proc_pol.max_children = 8;
        caps.set_proc_policy(proc_pol);
        let dir_h = caps
            .insert_dir(&tmp, shoken::Rights::FS_ALL)
            .expect("open temp dir")
            .expect("insert dir cap");

        let ring = shoken::NativeRing::new(caps, None).expect("create NativeRing");
        let _io_guard = crate::host::enter_host_io(Box::new(ring));

        let mut rt = make_native_rt();
        let boot = crate::node::NodeBootConfig {
            dirs: vec![(dir_h.raw(), tmp_str.clone())],
            mode: "script".to_owned(),
            ..crate::node::NodeBootConfig::default()
        };
        crate::node::install_node_host(&mut rt, boot).expect("install node host");

        eval_script_source(
            &mut rt,
            r#"
            const fs = require("node:fs");
            const net = require("node:net");
            const cp = require("node:child_process");

            fs.writeFileSync("hello.txt", "hello native ring!");
            const readBack = fs.readFileSync("hello.txt", "utf8");
            const st = fs.statSync("hello.txt");
            const entries = fs.readdirSync(".").join(",");

            const child = cp.spawnSync("/bin/echo", ["from-child"], { encoding: "utf8" });

            globalThis.__result = null;
            const server = net.createServer((sock) => {
                sock.on("data", (chunk) => {
                    sock.end("echo:" + chunk.toString("utf8"));
                });
            });
            server.listen(0, "127.0.0.1", () => {
                const port = server.address().port;
                const client = net.createConnection(port, "127.0.0.1", () => {
                    client.write("ping");
                });
                let reply = "";
                client.on("data", (c) => { reply += c.toString("utf8"); });
                client.on("end", () => {
                    server.close(() => {
                        setTimeout(() => {
                            globalThis.__result = [
                                process.env.SHO_TEST_ENV,
                                readBack,
                                st.size,
                                entries,
                                child.stdout.trim(),
                                reply,
                            ].join("|");
                        }, 5);
                    });
                });
            });
            "#,
            false,
        )
        .unwrap_or_else(|_| {
            let exc = rt.pending_exception;
            panic!("JS threw: {}", rt.format_display(exc));
        });
        rt.run_event_loop().unwrap_or_else(|_| {
            let exc = rt.pending_exception;
            panic!("event loop threw: {}", rt.format_display(exc));
        });
        let got = eval_script_source(&mut rt, "globalThis.__result", false).expect("read result");
        assert_eq!(
            rt.format_display(got),
            "native_ok|hello native ring!|18|hello.txt|from-child|echo:ping"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cooperative_loop_interrupt_enforces_fuel_and_external_cancel_past_try_catch() {
        // 1. `--fuel` interrupts an infinite loop even inside `try { ... } catch {}`.
        let mut rt = Box::new(Runtime::new());
        rt.fuel_remaining = 8192;
        let res = eval_script_source(
            &mut rt,
            "try { while (true) {} } catch (e) { 'swallowed'; }",
            false,
        );
        assert!(res.is_err(), "expected OutOfFuel error");
        let exc = rt.pending_exception;
        assert!(
            rt.format_display(exc).contains("OutOfFuel"),
            "expected OutOfFuel, got {}",
            rt.format_display(exc)
        );

        // 2. `external_cancel` (from another thread, e.g. `worker.terminate()`)
        //    breaks out of a CPU-bound `while (true) {}` promptly.
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let cancel_bg = std::sync::Arc::clone(&cancel);
        let bg = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(10));
            cancel_bg.store(true, std::sync::atomic::Ordering::Release);
        });
        let mut rt2 = Box::new(Runtime::new());
        rt2.external_cancel = Some(cancel);
        let res2 = eval_script_source(&mut rt2, "let n = 0; while (true) { n++; }", false);
        bg.join().unwrap();
        assert!(res2.is_err(), "expected worker termination error");
        let exc2 = rt2.pending_exception;
        assert!(
            rt2.format_display(exc2).contains("Worker terminated"),
            "expected Worker terminated, got {}",
            rt2.format_display(exc2)
        );
    }

    #[test]
    fn tenured_wasm_memory_grow_survives_minor_gc_and_reclaims_pages_on_unload() {
        let mut rt = Box::new(Runtime::new());
        let out = eval_script_source(
            &mut rt,
            r#"
            const mem = new WebAssembly.Memory({ initial: 1, maximum: 4 });
            // Tenure `mem` via heap churn, then grow and trigger minor GC.
            let trash = [];
            for (let i = 0; i < 4000; i++) trash.push({ i });
            trash = null;
            mem.grow(1);
            const u8 = new Uint8Array(mem.buffer);
            u8[65536] = 77;
            let churn = [];
            for (let i = 0; i < 4000; i++) churn.push({ k: i });
            churn = null;
            new Uint8Array(mem.buffer)[65536] + ':' + mem.buffer.byteLength;
            "#,
            false,
        )
        .unwrap_or_else(|_| {
            let exc = rt.pending_exception;
            panic!("JS threw: {}", rt.format_display(exc));
        });
        assert_eq!(rt.format_display(out), "77:131072");

        // Repeatedly instantiate and drop 64 MiB Wasm modules (exceeding the 256 MiB
        // per-thread Store cap if instances/memories leaked across GC cycles).
        let wat_src = r#"(module (memory (export "mem") 1024) (func (export "id") (result i32) (i32.const 1)))"#;
        let buf = wast::parser::ParseBuffer::new(wat_src).expect("parse WAT");
        let mut ast = wast::parser::parse::<wast::Wat>(&buf).expect("parse WAT ast");
        let wasm_bytes = ast.encode().expect("encode WAT");
        let bytes_lit = wasm_bytes
            .iter()
            .map(u8::to_string)
            .collect::<Vec<_>>()
            .join(",");
        for iter in 0..6 {
            let res = eval_script_source(
                &mut rt,
                &format!(
                    "(() => {{ const m = new WebAssembly.Module(new Uint8Array([{bytes_lit}])); \
                     const i = new WebAssembly.Instance(m); return i.exports.id(); }})()"
                ),
                false,
            )
            .unwrap_or_else(|_| {
                let exc = rt.pending_exception;
                panic!("iter {iter} leaked Wasm memory: {}", rt.format_display(exc));
            });
            assert_eq!(rt.format_display(res), "1");
            rt.gc_collect();
        }
    }
}
