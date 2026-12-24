//! Pure-Rust compiled JavaScript-to-WebAssembly guest engine (`shomado_js.wasm`)
//! for the `shoken` x86-64-v3 microkernel.
//!
//! Compiles ES6+ JavaScript directly to validated WebAssembly binaries inside
//! the sandbox, loads them dynamically via capability-gated `sho.ring_enter`
//! opcodes (`OP_MODULE_COMPILE` / `OP_MODULE_INSTANTIATE` / `OP_MODULE_UNLOAD`),
//! and executes them natively on `shoken`'s x86-64-v3 backend using a 64-bit
//! NaN-boxed `JsValue` ABI and a guest-managed arena tracing mark-sweep GC.

pub mod abi;
pub mod ast;
pub mod bigint;
#[cfg(feature = "browser")]
pub mod browser;
pub mod builtins;
pub mod compiler;
pub mod date;
pub mod error;
pub mod ext;
pub mod fxhash;
pub mod gc;
pub mod host;
pub mod intern;
pub mod intl;
pub mod ipc;
pub mod js_string;
pub mod json;
pub mod lexer;
pub mod modules;
pub mod node;
pub mod parser;
pub mod proxy;
pub mod regexp_bridge;
pub mod regexp_builtins;
pub mod rt_abi;
pub mod runtime;
pub mod shadow_realm;
pub(crate) mod slab_alloc;
pub mod temporal;
pub mod ts_strip;
pub mod typed_array;
pub mod value;
pub mod vm;
pub mod wasm_api;
pub mod wasm_emit;

#[cfg(target_arch = "wasm32")]
#[global_allocator]
pub(crate) static GLOBAL_ALLOC: slab_alloc::SmallSlabAlloc = slab_alloc::SmallSlabAlloc::new();

#[cfg(test)]
mod compiler_tests {
    use crate::compiler::compile_program_to_wasm;
    use crate::parser::{parse_module, parse_program};
    use crate::runtime::Runtime;

    fn compile_src(src: &str) -> Vec<u8> {
        let mut rt = Runtime::new();
        let prog = parse_program(src, false).unwrap_or_else(|e| panic!("parse failed: {e}"));
        compile_program_to_wasm(&mut rt, 0, &prog)
            .unwrap_or_else(|e| panic!("compile failed: {e}"))
            .wasm
    }

    #[test]
    fn compiler_emits_valid_wasm_header_for_numeric_loops_and_closures() {
        let wasm = compile_src(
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
        assert!(wasm.starts_with(b"\0asm\x01\x00\x00\x00"));
        assert!(wasm.len() > 64);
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
        assert!(compiled.wasm.starts_with(b"\0asm"));
    }

    #[test]
    fn compiler_handles_classes_destructuring_switch_and_try_finally() {
        let wasm = compile_src(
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
        assert!(wasm.starts_with(b"\0asm\x01\x00\x00\x00"));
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

        // Compile literal into valid WASM module
        let wasm = compile_src("const r = /(?<w>\\w+)/gi; r;");
        assert!(wasm.starts_with(b"\0asm\x01\x00\x00\x00"));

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
        let wasm = compile_src(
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
        assert!(wasm.starts_with(b"\0asm\x01\x00\x00\x00"));
        assert!(wasm.len() > 256);
    }
}
