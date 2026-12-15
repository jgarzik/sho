//! Pure-Rust compiled JavaScript-to-WebAssembly guest engine (`sho_js.wasm`)
//! for the `sho` x86-64-v3 microkernel.
//!
//! Compiles ES6+ JavaScript directly to validated WebAssembly binaries inside
//! the sandbox, loads them dynamically via capability-gated `sho.ring_enter`
//! opcodes (`OP_MODULE_COMPILE` / `OP_MODULE_INSTANTIATE` / `OP_MODULE_UNLOAD`),
//! and executes them natively on `sho`'s x86-64-v3 backend using an aligned
//! 128-bit `JsValue` ABI and a guest-managed arena tracing mark-sweep GC.

pub mod abi;
pub mod ast;
pub mod builtins;
pub mod compiler;
pub mod gc;
pub mod host;
pub mod intern;
pub mod json;
pub mod lexer;
pub mod parser;
pub mod runtime;
pub mod value;
pub mod wasm_emit;

#[cfg(test)]
mod compiler_tests {
    use crate::compiler::compile_program_to_wasm;
    use crate::parser::parse_program;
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
        assert!(parse_program("'unterminated", false).is_err());
        assert!(parse_program("/* unclosed", false).is_err());
        assert!(parse_program("1 + * 2", false).is_err());
        assert!(parse_program("1 = 2", false).is_err());
        assert!(parse_program("break;", false).is_err());
        assert!(parse_program("continue;", false).is_err());
        assert!(parse_program("return 1;", false).is_err());
        assert!(parse_program("const x;", false).is_err());

        let deep_parens = format!("{}1{}", "(".repeat(200), ")".repeat(200));
        assert!(parse_program(&deep_parens, false).is_err());
        let deep_blocks = format!("{}1{}", "{".repeat(200), "}".repeat(200));
        assert!(parse_program(&deep_blocks, false).is_err());
        let deep_unary = format!("{}1", "!".repeat(300));
        assert!(parse_program(&deep_unary, false).is_err());
        let deep_assign = format!("{}1", "a=".repeat(300));
        assert!(parse_program(&deep_assign, false).is_err());
        let deep_ternary = format!("{}0{}", "1?".repeat(300), ":0".repeat(300));
        assert!(parse_program(&deep_ternary, false).is_err());
        let deep_arrow = format!("{}1", "x=>".repeat(300));
        assert!(parse_program(&deep_arrow, false).is_err());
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
}
