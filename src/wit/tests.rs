use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use super::*;
use crate::component::{COMPONENT_PREAMBLE, decode_component};

fn push_leb(out: &mut Vec<u8>, mut v: usize) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn push_str_leb(out: &mut Vec<u8>, s: &str) {
    push_leb(out, s.len());
    out.extend_from_slice(s.as_bytes());
}

fn push_sec(out: &mut Vec<u8>, id: u8, body: &[u8]) {
    out.push(id);
    push_leb(out, body.len());
    out.extend_from_slice(body);
}

#[test]
fn parse_and_resolve_wasi_02_interfaces_and_worlds() {
    // Representative multi-package WASI 0.2 WIT covering io, clocks, filesystem,
    // sockets, http, resources, stability gates, %escaped keywords, and world includes.
    let wit = r#"
package wasi:http@0.2.0;

package wasi:io@0.2.0 {
    interface poll {
        @since(version = 0.2.0)
        resource pollable {
            ready: func() -> bool;
            block: func();
        }
        poll: func(in: list<borrow<pollable>>) -> list<u32>;
    }

    interface streams {
        use poll.{pollable};
        variant stream-error {
            last-operation-failed(string),
            closed,
        }
        resource input-stream {
            read: func(len: u64) -> result<list<u8>, stream-error>;
            blocking-read: func(len: u64) -> result<list<u8>, stream-error>;
            subscribe: func() -> pollable;
        }
        resource output-stream {
            check-write: func() -> result<u64, stream-error>;
            write: func(contents: list<u8>) -> result<_, stream-error>;
            blocking-write-and-flush: func(contents: list<u8>) -> result<_, stream-error>;
            subscribe: func() -> pollable;
        }
    }
}

package wasi:filesystem@0.2.0 {
    interface types {
        use wasi:io/streams@0.2.0.{input-stream, output-stream};
        type filesize = u64;
        flags descriptor-flags {
            read,
            write,
            mutate-directory,
        }
        enum descriptor-type {
            unknown,
            directory,
            regular-file,
            symbolic-link,
        }
        record descriptor-stat {
            %type: descriptor-type,
            size: filesize,
        }
        resource descriptor {
            read-via-stream: func(offset: filesize) -> result<input-stream, u8>;
            write-via-stream: func(offset: filesize) -> result<output-stream, u8>;
            stat: func() -> result<descriptor-stat, u8>;
        }
    }
}

/* Nested /* block comment */ check */
interface types {
    use wasi:io/poll@0.2.0.{pollable};
    use wasi:io/streams@0.2.0.{input-stream, output-stream};

    /// HTTP method enum/variant
    variant method {
        get,
        post,
        other(string),
    }

    enum header-error {
        invalid-syntax,
        forbidden,
        immutable,
    }

    resource fields {
        constructor();
        from-list: static func(entries: list<tuple<string, list<u8>>>) -> result<fields, header-error>;
        get: func(name: string) -> list<list<u8>>;
        append: func(name: string, value: list<u8>) -> result<_, header-error>;
    }

    resource incoming-request {
        method: func() -> method;
        headers: func() -> fields;
        consume: func() -> result<incoming-body>;
    }

    resource incoming-body {
        %stream: func() -> result<input-stream>;
    }

    resource outgoing-response {
        constructor(headers: fields);
        status-code: func() -> u16;
        set-status-code: func(status-code: u16) -> result;
        body: func() -> result<outgoing-body>;
    }

    resource outgoing-body {
        write: func() -> result<output-stream>;
        finish: static func(this: outgoing-body, trailers: option<fields>) -> result<_, string>;
    }

    resource response-outparam {
        set: static func(param: response-outparam, response: result<outgoing-response, string>);
    }

    @unstable(feature = http-async-preview)
    type async-hint = future<result<stream<u8>, string>>;

    @deprecated(version = 0.2.1)
    type fixed-mac = list<u8, 6>;
}

interface incoming-handler {
    use types.{incoming-request, response-outparam};
    handle: func(request: incoming-request, response-out: response-outparam);
}

world base-io {
    import wasi:io/poll@0.2.0;
    import wasi:io/streams@0.2.0;
}

world proxy {
    include base-io;
    import types;
    export incoming-handler;
}
"#;

    let res = Resolve::parse_str(wit).expect("parse and resolve WASI 0.2 WIT");
    let root = &res.packages[res.root_package];
    assert_eq!(
        root.name.as_ref().map(ToString::to_string).as_deref(),
        Some("wasi:http@0.2.0")
    );
    assert!(root.interfaces.contains_key("types"));
    assert!(root.interfaces.contains_key("incoming-handler"));
    let types_iface = &root.interfaces["types"];
    assert!(types_iface.funcs.contains_key("[constructor]fields"));
    assert!(types_iface.funcs.contains_key("[static]fields.from-list"));
    assert!(types_iface.funcs.contains_key("[method]fields.append"));
    assert!(
        types_iface
            .funcs
            .contains_key("[method]incoming-body.stream")
    );

    let proxy = res.select_world(Some("proxy")).expect("select proxy world");
    assert!(proxy.imports.contains_key("wasi:io/poll@0.2.0"));
    assert!(proxy.imports.contains_key("wasi:io/streams@0.2.0"));
    assert!(proxy.imports.contains_key("wasi:http/types@0.2.0"));
    assert!(
        proxy
            .exports
            .contains_key("wasi:http/incoming-handler@0.2.0")
    );
}

#[test]
fn resolve_multi_file_directory_with_deps_and_world_include_renames() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("sho_wit_dir_{}_{nanos}", std::process::id()));
    let dep_dir = dir.join("deps/greeter");
    fs::create_dir_all(&dep_dir).unwrap();

    fs::write(
        dep_dir.join("greeter.wit"),
        r#"
package demo:greeter@1.0.0;

interface api {
    greet: func(who: string) -> string;
}

world base {
    import helper: func(x: u32) -> u32;
}
"#,
    )
    .unwrap();

    fs::write(
        dir.join("types.wit"),
        r#"
package demo:app@0.1.0;

interface local-types {
    record config {
        retries: u32,
    }
}
"#,
    )
    .unwrap();

    fs::write(
        dir.join("world.wit"),
        r#"
package demo:app@0.1.0;

use demo:greeter/api@1.0.0 as greeter-api;

world app {
    include demo:greeter/base@1.0.0 with { helper as host-helper };
    import greeter-api;
    import local-types;
    export run: func() -> result;
}
"#,
    )
    .unwrap();

    let resolved = Resolve::parse_path(&dir).expect("resolve multi-file WIT dir");
    let _ = fs::remove_dir_all(&dir);

    let world = resolved.select_world(None).expect("unique world `app`");
    assert_eq!(world.name, "app");
    assert!(world.imports.contains_key("host-helper"));
    assert!(!world.imports.contains_key("helper"));
    assert!(world.imports.contains_key("demo:greeter/api@1.0.0"));
    assert!(world.imports.contains_key("demo:app/local-types@0.1.0"));
    assert!(world.exports.contains_key("run"));
}

#[test]
fn reject_syntax_errors_cycles_non_resource_borrows_and_limits() {
    // 1. Cyclic `use` across interfaces.
    let cyc_use = r#"
package test:cyc@0.1.0;
interface a {
    use b.{t};
}
interface b {
    use a.{t};
}
"#;
    let err = Resolve::parse_str(cyc_use).unwrap_err();
    assert!(
        err.to_string().contains("cyclic `use`"),
        "unexpected error: {err}"
    );

    // 2. Cyclic `world include`.
    let cyc_world = r#"
package test:cyc@0.1.0;
world w1 { include w2; }
world w2 { include w1; }
"#;
    let err = Resolve::parse_str(cyc_world).unwrap_err();
    assert!(
        err.to_string().contains("cyclic world `include`"),
        "unexpected error: {err}"
    );

    // 3. `borrow<T>` where `T` is not a resource.
    let bad_borrow = r#"
package test:bad@0.1.0;
interface a {
    record not-a-res { x: u32 }
    f: func(r: borrow<not-a-res>);
}
"#;
    let err = Resolve::parse_str(bad_borrow).unwrap_err();
    assert!(
        err.to_string().contains("not a resource"),
        "unexpected error: {err}"
    );

    // 4. Unresolved type reference.
    let unresolved = r#"
package test:bad@0.1.0;
interface a {
    f: func() -> missing-type;
}
"#;
    let err = Resolve::parse_str(unresolved).unwrap_err();
    assert!(
        err.to_string().contains("unresolved type `missing-type`"),
        "unexpected error: {err}"
    );

    // 5. Invalid kebab-case identifier (`foo--bar`).
    let bad_kebab = "package test:bad; interface foo--bar {}";
    let err = parse_wit_str(bad_kebab).unwrap_err();
    assert!(
        err.to_string().contains("kebab-case"),
        "unexpected error: {err}"
    );

    // 6. DoS limit enforcement (nesting depth & max_bytes).
    let deep = "package test:deep; interface a { type t = option<option<option<option<u32>>>>; }";
    let tiny = WitLimits {
        max_nesting_depth: 3,
        ..WitLimits::default()
    };
    assert_eq!(
        parse_wit_str_with_limits(deep, tiny).unwrap_err(),
        WitError::LimitExceeded("max_nesting_depth")
    );
    let tiny_bytes = WitLimits {
        max_bytes: 10,
        ..WitLimits::default()
    };
    assert_eq!(
        parse_wit_str_with_limits(deep, tiny_bytes).unwrap_err(),
        WitError::LimitExceeded("max_bytes")
    );
}

#[test]
fn validate_component_conformance_pass_and_failure_modes() {
    let wit = r#"
package demo:svc@0.2.0;

interface host-api {
    ping: func() -> u32;
}

interface handler {
    handle: func(req: u32, out: u32);
}

world service {
    import host-api;
    export handler;
    export health: func(code: u32) -> u32;
}
"#;
    let resolve = Resolve::parse_str(wit).expect("resolve WIT");

    // Build a minimal valid Component conforming to `demo:svc/service@0.2.0`:
    // imports instance "demo:svc/host-api@0.2.0", exports instance "demo:svc/handler@0.2.0"
    // with member "handle" and func "health" taking 1 param.
    let mut core = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    push_sec(
        &mut core,
        1,
        &[2, 0x60, 2, 0x7f, 0x7f, 0, 0x60, 1, 0x7f, 1, 0x7f],
    );
    push_sec(&mut core, 3, &[2, 0, 1]);
    let mut ce = vec![2];
    push_str_leb(&mut ce, "handle");
    ce.extend_from_slice(&[0x00, 0]);
    push_str_leb(&mut ce, "health");
    ce.extend_from_slice(&[0x00, 1]);
    push_sec(&mut core, 7, &ce);
    push_sec(&mut core, 10, &[2, 2, 0, 0x0b, 4, 0, 0x20, 0, 0x0b]);

    let build_comp = |imp_name: &str, exp_iface: &str, health_params: u8, include_handle: bool| {
        let mut comp = COMPONENT_PREAMBLE.to_vec();
        push_sec(&mut comp, 1, &core);
        push_sec(&mut comp, 2, &[1, 0x00, 0, 0]); // core inst 0

        // Types: 0 = instance{}, 1 = func(a:u32, b:u32), 2 = func(code: u32 ...) -> u32
        let mut tys = vec![3, 0x42, 0];
        tys.extend_from_slice(&[0x40, 2]);
        push_str_leb(&mut tys, "req");
        tys.push(0x79);
        push_str_leb(&mut tys, "out");
        tys.push(0x79);
        tys.extend_from_slice(&[0x01, 0x00]);
        tys.extend_from_slice(&[0x40, health_params]);
        for i in 0..health_params {
            push_str_leb(&mut tys, &format!("p{i}"));
            tys.push(0x79);
        }
        tys.extend_from_slice(&[0x00, 0x79]);
        push_sec(&mut comp, 7, &tys);

        // Import instance 0
        let mut imps = vec![1, 0x01];
        push_str_leb(&mut imps, imp_name);
        imps.extend_from_slice(&[0x05, 0]);
        push_sec(&mut comp, 10, &imps);

        // Alias handle (cf 0) and health (cf 1) from core inst 0.
        let mut al = vec![2, 0x00, 0x00, 0x01, 0];
        push_str_leb(&mut al, "handle");
        al.extend_from_slice(&[0x00, 0x00, 0x01, 0]);
        push_str_leb(&mut al, "health");
        push_sec(&mut comp, 6, &al);

        // Lift cf 0 -> func 0 (type 1), cf 1 -> func 1 (type 2).
        push_sec(&mut comp, 8, &[2, 0x00, 0x00, 0, 0, 1, 0x00, 0x00, 1, 0, 2]);

        // Component instance 1 = FromExports([("handle", Func(0))]) or empty.
        let mut ci = vec![1, 0x01];
        if include_handle {
            ci.extend_from_slice(&[1, 0x00]);
            push_str_leb(&mut ci, "handle");
            ci.extend_from_slice(&[0x01, 0]);
        } else {
            ci.push(0);
        }
        push_sec(&mut comp, 5, &ci);

        // Export instance 1 as exp_iface and func 1 as "health".
        let mut ex = vec![2, 0x01];
        push_str_leb(&mut ex, exp_iface);
        ex.extend_from_slice(&[0x05, 1, 0x00, 0x00]);
        push_str_leb(&mut ex, "health");
        ex.extend_from_slice(&[0x01, 1, 0x00]);
        push_sec(&mut comp, 11, &ex);
        decode_component(&comp).expect("decode test component")
    };

    // 1. Conforming component passes.
    let ok_comp = build_comp("demo:svc/host-api@0.2.0", "demo:svc/handler@0.2.0", 1, true);
    let report = validate_component_against_world(&ok_comp, &resolve, Some("service"))
        .expect("conforming component should pass");
    assert_eq!(report.checked_imports, 1);
    assert_eq!(report.checked_exports, 2);

    // 1b. Unversioned WIT package matches versioned component imports/exports (@0.2.0).
    let unv_wit = wit.replace("@0.2.0", "");
    let unv_resolve = Resolve::parse_str(&unv_wit).expect("resolve unversioned wit");
    let unv_report = validate_component_against_world(&ok_comp, &unv_resolve, Some("service"))
        .expect("versioned component should match unversioned WIT package");
    assert_eq!(unv_report.checked_imports, 1);
    assert_eq!(unv_report.checked_exports, 2);

    // 2. Unexpected import is rejected.
    let bad_imp = build_comp("demo:svc/rogue@0.2.0", "demo:svc/handler@0.2.0", 1, true);
    let errs = validate_component_against_world(&bad_imp, &resolve, None).unwrap_err();
    assert!(matches!(
        &errs[0],
        ConformanceError::UnexpectedImport { name } if name == "demo:svc/rogue@0.2.0"
    ));

    // 3. Missing required export is rejected.
    let bad_exp = build_comp("demo:svc/host-api@0.2.0", "demo:svc/other@0.2.0", 1, true);
    let errs = validate_component_against_world(&bad_exp, &resolve, None).unwrap_err();
    assert!(matches!(
        &errs[0],
        ConformanceError::MissingExport { name } if name == "demo:svc/handler@0.2.0"
    ));

    // 4. Function arity mismatch is rejected.
    let bad_arity = build_comp("demo:svc/host-api@0.2.0", "demo:svc/handler@0.2.0", 2, true);
    let errs = validate_component_against_world(&bad_arity, &resolve, None).unwrap_err();
    assert!(matches!(
        &errs[0],
        ConformanceError::FuncArityMismatch {
            direction: "export",
            expected_params: 1,
            actual_params: 2,
            ..
        }
    ));

    // 5. Missing interface member inside exported instance is rejected.
    let bad_member = build_comp(
        "demo:svc/host-api@0.2.0",
        "demo:svc/handler@0.2.0",
        1,
        false,
    );
    let errs = validate_component_against_world(&bad_member, &resolve, None).unwrap_err();
    assert!(matches!(
        &errs[0],
        ConformanceError::MissingInterfaceMember {
            direction: "export",
            member,
            ..
        } if member == "handle"
    ));

    // 6. Exported instance containing a TYPE named `handle` (not a FUNC) must fail.
    let mut type_not_func = COMPONENT_PREAMBLE.to_vec();
    push_sec(&mut type_not_func, 1, &core);
    push_sec(&mut type_not_func, 2, &[1, 0x00, 0, 0]);
    // Component type 0 = empty instance, type 1 = func (u32) -> u32, type 2 = s32 defined type.
    push_sec(
        &mut type_not_func,
        7,
        &[3, 0x42, 0, 0x40, 1, 1, b'x', 0x79, 0x00, 0x79, 0x79],
    );
    // Import instance 0 as demo:svc/host-api@0.2.0 (type 0).
    let mut imp = vec![1, 0x01];
    push_str_leb(&mut imp, "demo:svc/host-api@0.2.0");
    imp.extend_from_slice(&[0x05, 0]);
    push_sec(&mut type_not_func, 10, &imp);
    let mut al = vec![1, 0x00, 0x00, 0x01, 0];
    push_str_leb(&mut al, "health");
    push_sec(&mut type_not_func, 6, &al);
    push_sec(&mut type_not_func, 8, &[1, 0x00, 0x00, 0, 0, 1]);
    // Component instance 1 = FromExports([("handle", Type(2))]).
    let mut ci = vec![1, 0x01, 1, 0x00];
    push_str_leb(&mut ci, "handle");
    ci.extend_from_slice(&[0x03, 2]);
    push_sec(&mut type_not_func, 5, &ci);
    let mut ex = vec![2, 0x01];
    push_str_leb(&mut ex, "demo:svc/handler@0.2.0");
    ex.extend_from_slice(&[0x05, 1, 0x00, 0x00]);
    push_str_leb(&mut ex, "health");
    ex.extend_from_slice(&[0x01, 0, 0x00]);
    push_sec(&mut type_not_func, 11, &ex);
    let type_only_comp = decode_component(&type_not_func).expect("decode type-only comp");
    let errs = validate_component_against_world(&type_only_comp, &resolve, None).unwrap_err();
    assert!(
        errs.iter().any(|e| matches!(
            e,
            ConformanceError::MissingInterfaceMember {
                direction: "export",
                member,
                ..
            } if member == "handle"
        )),
        "expected MissingInterfaceMember when exported instance only exports a type: {errs:?}"
    );

    // 7. Re-exporting an empty imported instance (instance 0) must fail member validation.
    let mut reexp = COMPONENT_PREAMBLE.to_vec();
    push_sec(&mut reexp, 1, &core);
    push_sec(&mut reexp, 2, &[1, 0x00, 0, 0]);
    push_sec(
        &mut reexp,
        7,
        &[2, 0x42, 0, 0x40, 1, 1, b'x', 0x79, 0x00, 0x79],
    );
    let mut imp2 = vec![1, 0x01];
    push_str_leb(&mut imp2, "demo:svc/host-api@0.2.0");
    imp2.extend_from_slice(&[0x05, 0]);
    push_sec(&mut reexp, 10, &imp2);
    let mut al2 = vec![1, 0x00, 0x00, 0x01, 0];
    push_str_leb(&mut al2, "health");
    push_sec(&mut reexp, 6, &al2);
    push_sec(&mut reexp, 8, &[1, 0x00, 0x00, 0, 0, 1]);
    let mut ex2 = vec![2, 0x01];
    push_str_leb(&mut ex2, "demo:svc/handler@0.2.0");
    ex2.extend_from_slice(&[0x05, 0, 0x00, 0x00]);
    push_str_leb(&mut ex2, "health");
    ex2.extend_from_slice(&[0x01, 0, 0x00]);
    push_sec(&mut reexp, 11, &ex2);
    let reexp_comp = decode_component(&reexp).expect("decode reexport comp");
    let errs = validate_component_against_world(&reexp_comp, &resolve, None).unwrap_err();
    assert!(
        errs.iter().any(|e| matches!(
            e,
            ConformanceError::MissingInterfaceMember {
                direction: "export",
                member,
                ..
            } if member == "handle"
        )),
        "expected MissingInterfaceMember on empty re-exported instance: {errs:?}"
    );
}

#[test]
fn wit_multifile_dir_backfills_package_and_validates_world_and_inline_interfaces() {
    let uniq = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("sho_wit_multifile_{uniq}"));
    let dep_io = dir.join("deps").join("io");
    std::fs::create_dir_all(&dep_io).unwrap();

    // Standard WASI layout: `package.wit` declares package; sibling `.wit` files omit header.
    std::fs::write(dep_io.join("package.wit"), "package wasi:io@0.2.0;\n").unwrap();
    std::fs::write(
        dep_io.join("streams.wit"),
        "interface streams {\n  resource input-stream {\n    read: func(len: u64) -> list<u8>;\n  }\n}\n",
    )
    .unwrap();
    std::fs::write(dir.join("package.wit"), "package demo:app@0.1.0;\n").unwrap();
    std::fs::write(
        dir.join("world.wit"),
        r#"
world base {
  import helper: func(x: u32) -> u32;
}
world app {
  include base with { helper as host-helper };
  resource handle {
    ping: func() -> u32;
  }
  type handle-alias = handle;
  import wasi:io/streams@0.2.0;
  import use-handle: func(h: borrow<handle-alias>);
  export api: interface {
    use wasi:io/streams@0.2.0.{input-stream};
    consume: func(s: borrow<input-stream>) -> u32;
  }
}
"#,
    )
    .unwrap();

    let resolved = Resolve::parse_path(&dir).expect("multi-file dir should resolve");
    let world = resolved.select_world(Some("app")).expect("select app");
    match world.imports.get("host-helper") {
        Some(WorldExtern::Func(f)) => assert_eq!(f.name, "host-helper"),
        other => panic!("expected renamed host-helper func, got {other:?}"),
    }
    assert!(world.imports.contains_key("wasi:io/streams@0.2.0"));
    assert!(world.exports.contains_key("api"));
    let _ = std::fs::remove_dir_all(&dir);

    // Unresolved type inside world-level resource method must be rejected.
    let bad_res_method = r#"
package demo:bad@0.1.0;
world w {
  resource r {
    m: func(x: missing-type);
  }
}
"#;
    assert!(Resolve::parse_str(bad_res_method).is_err());

    // Unresolved type inside inline interface must be rejected.
    let bad_inline = r#"
package demo:bad@0.1.0;
world w {
  export api: interface {
    f: func(x: missing-type);
  }
}
"#;
    assert!(Resolve::parse_str(bad_inline).is_err());
}

#[test]
fn wit_parses_wasi03_error_context_and_checks_async_conformance() {
    let wit = r#"
package demo:wasi03@0.3.0;

interface io {
  copy: async func(src: stream<u8>, done: future<result<_, error-context>>) -> result<u64, error-context>;
}

world svc {
  import io;
  export run: async func(x: u32) -> result<u32, error-context>;
}
"#;
    let resolve = Resolve::parse_str(wit).expect("parse WASI 0.3 WIT");
    let world = resolve.select_world(Some("svc")).expect("select svc world");
    match world.exports.get("run") {
        Some(WorldExtern::Func(f)) => assert!(f.is_async),
        other => panic!("expected async run export, got {other:?}"),
    }

    // Matching component with async func export (0x43) passes conformance.
    let matching_wat = r#"(component
      (core module $m
        (func (export "f") (param i32) (result i32) i32.const 0)
      )
      (core instance $i (instantiate $m))
      (alias core export $i "f" (core func $f))
      (type $empty_inst (instance))
      (import "demo:wasi03/io@0.3.0" (instance $io (type $empty_inst)))
      (type $res (result u32 (error error-context)))
      (type $af (func async (param "x" u32) (result $res)))
      (func $run (type $af) (canon lift (core func $f) async))
      (export "run" (func $run))
    )"#;
    let buf = wast::parser::ParseBuffer::new(matching_wat).unwrap();
    let mut c = wast::parser::parse::<wast::Wat<'_>>(&buf).unwrap();
    let comp = decode_component(&c.encode().unwrap()).unwrap();
    let report = validate_component_against_world(&comp, &resolve, Some("svc"))
        .expect("matching async component must conform");
    assert_eq!(report.checked_exports, 1);

    // Non-async func export (0x40) against WIT `async func` must fail with FuncAsyncMismatch.
    let sync_wat = r#"(component
      (core module $m
        (memory (export "mem") 1)
        (func (export "f") (param i32) (result i32) i32.const 0)
      )
      (core instance $i (instantiate $m))
      (alias core export $i "mem" (core memory $mem))
      (alias core export $i "f" (core func $f))
      (type $empty_inst (instance))
      (import "demo:wasi03/io@0.3.0" (instance $io (type $empty_inst)))
      (type $res (result u32 (error error-context)))
      (type $sf (func (param "x" u32) (result $res)))
      (func $run (type $sf) (canon lift (core func $f) (memory $mem)))
      (export "run" (func $run))
    )"#;
    let buf2 = wast::parser::ParseBuffer::new(sync_wat).unwrap();
    let mut c2 = wast::parser::parse::<wast::Wat<'_>>(&buf2).unwrap();
    let comp2 = decode_component(&c2.encode().unwrap()).unwrap();
    let errs = validate_component_against_world(&comp2, &resolve, Some("svc")).unwrap_err();
    assert!(
        errs.iter().any(|e| matches!(
            e,
            ConformanceError::FuncAsyncMismatch {
                direction: "export",
                expected_async: true,
                actual_async: false,
                ..
            }
        )),
        "expected FuncAsyncMismatch, got {errs:?}"
    );

    // Interface-level async mismatch (exported interface function sync vs WIT `async func`)
    // must also be caught by `validate_component_against_world`.
    let iface_wit = r#"
        package demo:http03@0.3.0;
        interface handler {
            handle: async func(x: u32) -> u32;
        }
        world proxy {
            export handler;
        }
    "#;
    let iface_res = Resolve::parse_str(iface_wit).expect("parse iface_wit");
    let bad_iface_wat = r#"(component
      (core module $m (func (export "h") (param i32) (result i32) local.get 0))
      (core instance $i (instantiate $m))
      (alias core export $i "h" (core func $h))
      (type $sf (func (param "x" u32) (result u32)))
      (func $fl (type $sf) (canon lift (core func $h)))
      (instance $inst (export "handle" (func $fl)))
      (export "demo:http03/handler@0.3.0" (instance $inst))
    )"#;
    let buf3 = wast::parser::ParseBuffer::new(bad_iface_wat).unwrap();
    let mut c3 = wast::parser::parse::<wast::Wat<'_>>(&buf3).unwrap();
    let comp3 = decode_component(&c3.encode().unwrap()).unwrap();
    let errs3 = validate_component_against_world(&comp3, &iface_res, Some("proxy")).unwrap_err();
    assert!(
        errs3.iter().any(|e| matches!(
            e,
            ConformanceError::FuncAsyncMismatch {
                direction: "export",
                expected_async: true,
                actual_async: false,
                ..
            }
        )),
        "expected interface-level FuncAsyncMismatch, got {errs3:?}"
    );
}
