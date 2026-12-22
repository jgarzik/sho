//! WASI Preview 1, Component Model, `node:wasi`, and `shojs serve` CLI tests.

mod common;

use std::fs;

use common::{TempDir, run_shojs};

fn push_wasm_leb(out: &mut Vec<u8>, mut v: u32) {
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

fn push_wasm_sec(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    push_wasm_leb(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

fn push_wasm_str(out: &mut Vec<u8>, s: &str) {
    push_wasm_leb(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

/// Builds a minimal WASI 0.1 binary that writes `"SHO_WASI_CLI\n"` to stdout
/// (fd 1), checks `fd_prestat_get(3)` if `check_preopen`, and exits with `exit_code`.
fn build_minimal_wasi_preview1_wasm(exit_code: u32) -> Vec<u8> {
    let mut m = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    // Type section:
    //   0: (i32, i32, i32, i32) -> (i32)  [fd_write]
    //   1: (i32) -> ()                    [proc_exit]
    //   2: (i32, i32) -> (i32)            [fd_prestat_get]
    //   3: () -> ()                       [_start]
    let types = [
        4, // 4 types
        0x60, 4, 0x7f, 0x7f, 0x7f, 0x7f, 1, 0x7f, // 0
        0x60, 1, 0x7f, 0, // 1
        0x60, 2, 0x7f, 0x7f, 1, 0x7f, // 2
        0x60, 0, 0, // 3
    ];
    push_wasm_sec(&mut m, 1, &types);

    // Import section: fd_write (0), proc_exit (1), fd_prestat_get (2)
    let mut imps = vec![3];
    for &(name, tidx) in &[
        ("fd_write", 0u8),
        ("proc_exit", 1u8),
        ("fd_prestat_get", 2u8),
    ] {
        push_wasm_str(&mut imps, "wasi_snapshot_preview1");
        push_wasm_str(&mut imps, name);
        imps.push(0x00);
        imps.push(tidx);
    }
    push_wasm_sec(&mut m, 2, &imps);

    // Function section: func 3 has type 3
    push_wasm_sec(&mut m, 3, &[1, 3]);
    // Memory section: 1 page
    push_wasm_sec(&mut m, 5, &[1, 0x00, 1]);
    // Export section: "memory" (mem 0), "_start" (func 3)
    let mut exps = vec![2];
    push_wasm_str(&mut exps, "memory");
    exps.extend_from_slice(&[0x02, 0]);
    push_wasm_str(&mut exps, "_start");
    exps.extend_from_slice(&[0x00, 3]);
    push_wasm_sec(&mut m, 7, &exps);

    // Code section: write iov [0x100, 13] to fd 1, call fd_prestat_get(3, 0x200), call proc_exit(exit_code + prestat_err).
    let mut body = vec![0]; // 0 locals
    // i32.store (0x00) 0x100
    body.extend_from_slice(&[0x41, 0x00, 0x41, 0x80, 0x02, 0x36, 0x02, 0x00]); // mem[0] = 0x100
    body.extend_from_slice(&[0x41, 0x04, 0x41, 13, 0x36, 0x02, 0x00]); // mem[4] = 13
    // call fd_write(1, 0, 1, 8); drop
    body.extend_from_slice(&[0x41, 1, 0x41, 0, 0x41, 1, 0x41, 8, 0x10, 0, 0x1a]);
    // call proc_exit(exit_code + fd_prestat_get(3, 0x20))
    body.push(0x41);
    push_wasm_leb(&mut body, exit_code);
    body.extend_from_slice(&[0x41, 3, 0x41, 0x20, 0x10, 2, 0x6a, 0x10, 1]);
    body.push(0x0b); // end
    let mut code = vec![1];
    push_wasm_leb(&mut code, body.len() as u32);
    code.extend_from_slice(&body);
    push_wasm_sec(&mut m, 10, &code);

    // Data section: "SHO_WASI_CLI\n" at offset 0x100
    let msg = b"SHO_WASI_CLI\n";
    let mut data = vec![1, 0x00, 0x41, 0x80, 0x02, 0x0b];
    push_wasm_leb(&mut data, msg.len() as u32);
    data.extend_from_slice(msg);
    push_wasm_sec(&mut m, 11, &data);
    m
}

/// Builds a minimal Component Model binary calling `wasi:cli/stdout@0.2.0::get-stdout`,
/// `wasi:io/streams@0.2.0::[method]output-stream.blocking-write-and-flush`, and
/// `wasi:cli/exit@0.2.0::exit-with-code(11)`.
fn build_minimal_component_wasm() -> Vec<u8> {
    // Core module 0: memory (1 page)
    let mut mem_mod = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    push_wasm_sec(&mut mem_mod, 5, &[1, 0x00, 1]);
    let mut mexp = vec![1];
    push_wasm_str(&mut mexp, "memory");
    mexp.extend_from_slice(&[0x02, 0]);
    push_wasm_sec(&mut mem_mod, 7, &mexp);

    // Core module 1: imports memory + get-stdout + write-flush + exit-with-code, exports run() -> i32
    let mut main_mod = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    let types = [
        3, // 3 types
        0x60, 0, 1, 0x7f, // 0: () -> i32
        0x60, 4, 0x7f, 0x7f, 0x7f, 0x7f, 0, // 1: (i32, i32, i32, i32) -> ()
        0x60, 1, 0x7f, 0, // 2: (i32) -> ()
    ];
    push_wasm_sec(&mut main_mod, 1, &types);
    let mut imps = vec![4];
    push_wasm_str(&mut imps, "mem");
    push_wasm_str(&mut imps, "memory");
    imps.extend_from_slice(&[0x02, 0x00, 1]);
    push_wasm_str(&mut imps, "stdout");
    push_wasm_str(&mut imps, "get-stdout");
    imps.extend_from_slice(&[0x00, 0]);
    push_wasm_str(&mut imps, "streams");
    push_wasm_str(&mut imps, "write");
    imps.extend_from_slice(&[0x00, 1]);
    push_wasm_str(&mut imps, "exit");
    push_wasm_str(&mut imps, "exit-with-code");
    imps.extend_from_slice(&[0x00, 2]);
    push_wasm_sec(&mut main_mod, 2, &imps);
    push_wasm_sec(&mut main_mod, 3, &[1, 0]); // func 3: () -> i32
    let mut exps = vec![1];
    push_wasm_str(&mut exps, "run");
    exps.extend_from_slice(&[0x00, 3]);
    push_wasm_sec(&mut main_mod, 7, &exps);
    // Body: write(get_stdout(), 0x100, 13, 0x200); exit(11); return 0
    let body: &[u8] = &[
        0, // 0 locals
        0x10, 0, // call get-stdout
        0x41, 0x80, 0x02, // 0x100
        0x41, 13, // len=13
        0x41, 0x80, 0x04, // retptr=0x200
        0x10, 1, // call write
        0x41, 11, // code=11
        0x10, 2, // call exit-with-code
        0x41, 0, // return 0
        0x0b,
    ];
    let mut code = vec![1];
    push_wasm_leb(&mut code, body.len() as u32);
    code.extend_from_slice(body);
    push_wasm_sec(&mut main_mod, 10, &code);
    let msg = b"SHO_COMP_CLI\n";
    let mut data = vec![1, 0x00, 0x41, 0x80, 0x02, 0x0b];
    push_wasm_leb(&mut data, msg.len() as u32);
    data.extend_from_slice(msg);
    push_wasm_sec(&mut main_mod, 11, &data);

    // Assemble Component binary.
    let mut comp = shoken::component::COMPONENT_PREAMBLE.to_vec();
    push_wasm_sec(&mut comp, 1, &mem_mod); // core mod 0
    push_wasm_sec(&mut comp, 1, &main_mod); // core mod 1
    push_wasm_sec(&mut comp, 2, &[1, 0x00, 0, 0]); // ci 0 = instantiate mod 0

    // Core memory 0 = ci 0 :: "memory"
    let mut a0 = vec![1, 0x00, 0x02, 0x01, 0];
    push_wasm_str(&mut a0, "memory");
    push_wasm_sec(&mut comp, 6, &a0);

    // Types: 0 = instance {}, 1 = result<_, _>, 2 = func() -> type 1
    push_wasm_sec(
        &mut comp,
        7,
        &[3, 0x42, 0, 0x6a, 0x00, 0x00, 0x40, 0x00, 0x00, 0x01],
    );

    // Imports: instances 0, 1, 2
    let mut cimps = vec![3];
    for iface in [
        "wasi:cli/stdout@0.2.0",
        "wasi:io/streams@0.2.0",
        "wasi:cli/exit@0.2.0",
    ] {
        cimps.push(0x01);
        push_wasm_str(&mut cimps, iface);
        cimps.extend_from_slice(&[0x05, 0]);
    }
    push_wasm_sec(&mut comp, 10, &cimps);

    // Func aliases 0, 1, 2
    let mut a1 = vec![3];
    for &(inst, name) in &[
        (0u8, "get-stdout"),
        (1u8, "[method]output-stream.blocking-write-and-flush"),
        (2u8, "exit-with-code"),
    ] {
        a1.extend_from_slice(&[0x01, 0x00, inst]);
        push_wasm_str(&mut a1, name);
    }
    push_wasm_sec(&mut comp, 6, &a1);

    // Canons: lower funcs 0, 1, 2 with memory 0 -> core funcs 0, 1, 2
    let canons = [
        3, 0x01, 0x00, 0, 1, 0x03, 0, 0x01, 0x00, 1, 1, 0x03, 0, 0x01, 0x00, 2, 1, 0x03, 0,
    ];
    push_wasm_sec(&mut comp, 8, &canons);

    // Core instances 1..=3 (FromExports) + 4 (instantiate mod 1)
    let mut cis = vec![4];
    cis.extend_from_slice(&[0x01, 1]);
    push_wasm_str(&mut cis, "get-stdout");
    cis.extend_from_slice(&[0x00, 0]);
    cis.extend_from_slice(&[0x01, 1]);
    push_wasm_str(&mut cis, "write");
    cis.extend_from_slice(&[0x00, 1]);
    cis.extend_from_slice(&[0x01, 1]);
    push_wasm_str(&mut cis, "exit-with-code");
    cis.extend_from_slice(&[0x00, 2]);
    cis.extend_from_slice(&[0x00, 1, 4]); // instantiate mod 1 with 4 args
    for &(arg_name, ci) in &[("mem", 0u8), ("stdout", 1), ("streams", 2), ("exit", 3)] {
        push_wasm_str(&mut cis, arg_name);
        cis.extend_from_slice(&[0x12, ci]);
    }
    push_wasm_sec(&mut comp, 2, &cis);

    // Core func 3 = ci 4 :: "run"
    let mut a2 = vec![1, 0x00, 0x00, 0x01, 4];
    push_wasm_str(&mut a2, "run");
    push_wasm_sec(&mut comp, 6, &a2);

    // Canon lift core func 3 as type 2 -> component func 3
    push_wasm_sec(&mut comp, 8, &[1, 0x00, 0x00, 3, 0, 2]);

    // Component instance 3 = FromExports { "run" => func 3 }
    let mut cinst = vec![1, 0x01, 1, 0x00];
    push_wasm_str(&mut cinst, "run");
    cinst.extend_from_slice(&[0x01, 3]);
    push_wasm_sec(&mut comp, 5, &cinst);

    // Export "wasi:cli/run@0.2.0" = instance 3
    let mut cexps = vec![1, 0x01];
    push_wasm_str(&mut cexps, "wasi:cli/run@0.2.0");
    cexps.extend_from_slice(&[0x05, 3, 0x00]);
    push_wasm_sec(&mut comp, 11, &cexps);
    comp
}

#[test]
fn shojs_runs_wasi_preview1_and_component_binaries_with_dir_and_sandbox() {
    let dir = std::env::temp_dir().join(format!(
        "shojs_wasi_cli_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let work = dir.join("work");
    fs::create_dir_all(&work).unwrap();
    let p1_path = dir.join("hello_p1.wasm");
    let comp_path = dir.join("hello_comp.wasm");
    fs::write(&p1_path, build_minimal_wasi_preview1_wasm(9)).unwrap();
    fs::write(&comp_path, build_minimal_component_wasm()).unwrap();

    // 1. WASI 0.1 auto-detection + `--dir HOST::GUEST` + exit code 9 (fd_prestat_get(3) == 0).
    let dir_arg = format!("{}::/work", work.display());
    let out1 = run_shojs(&["--dir", &dir_arg, p1_path.to_str().unwrap()], None);
    assert_eq!(
        out1.status.code(),
        Some(9),
        "WASI 0.1 CLI run failed: stderr={}",
        String::from_utf8_lossy(&out1.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out1.stdout), "SHO_WASI_CLI\n");

    // 2. `--deny-all` without `--allow-read`/`--allow-write` must reject `--dir`.
    let out2 = run_shojs(
        &["--deny-all", "--dir", &dir_arg, p1_path.to_str().unwrap()],
        None,
    );
    assert!(!out2.status.success());
    assert!(
        String::from_utf8_lossy(&out2.stderr).contains("--dir denied"),
        "expected --dir denial, got: {}",
        String::from_utf8_lossy(&out2.stderr)
    );

    // 3. `--deny-all --allow-read=<work> --dir <work>::/work` succeeds with RO preopen.
    let allow_r = format!("--allow-read={}", work.display());
    let out3 = run_shojs(
        &[
            "--deny-all",
            &allow_r,
            "--dir",
            &dir_arg,
            p1_path.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(out3.status.code(), Some(9));
    assert_eq!(String::from_utf8_lossy(&out3.stdout), "SHO_WASI_CLI\n");

    // 4. Component Model binary auto-detection + WASI 0.2 stdout + exit-with-code(11).
    let out4 = run_shojs(&[comp_path.to_str().unwrap()], None);
    assert_eq!(
        out4.status.code(),
        Some(11),
        "Component CLI run failed: stderr={}",
        String::from_utf8_lossy(&out4.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out4.stdout), "SHO_COMP_CLI\n");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn node_wasi_builtin_start_initialize_preopens_and_exit_code() {
    let dir = std::env::temp_dir().join(format!(
        "shojs_node_wasi_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    let wasm_path = dir.join("p1.wasm");
    fs::write(&wasm_path, build_minimal_wasi_preview1_wasm(23)).unwrap();

    let script = format!(
        r#"
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {{ WASI }} = require('node:wasi');

(async () => {{
  const bytes = fs.readFileSync({wasm_path:?});
  const mod = await WebAssembly.compile(bytes);
  const wasi = new WASI({{
    version: 'preview1',
    args: ['prog', 'hello'],
    env: {{ FOO: 'bar' }},
    preopens: {{ '/work': {dir_path:?} }},
    returnOnExit: true,
  }});
  const inst = await WebAssembly.instantiate(mod, wasi.getImportObject());
  const code = wasi.start(inst);
  assert.strictEqual(code, 23);
  // Starting a WASI instance twice must throw.
  assert.throws(() => wasi.start(inst));
  console.log('NODE_WASI_OK');
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"#,
        wasm_path = wasm_path.to_string_lossy(),
        dir_path = dir.to_string_lossy()
    );

    let out = run_shojs(&["-e", &script], None);
    let _ = fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "node_wasi_builtin failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("SHO_WASI_CLI\n"), "stdout={stdout:?}");
    assert!(stdout.contains("NODE_WASI_OK\n"), "stdout={stdout:?}");
}

#[test]
fn node_wasi_sandbox_symlink_escape_rights_and_creat_preservation() {
    let base = std::env::temp_dir().join(format!(
        "shojs_node_wasi_sec_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let sandbox = base.join("sandbox");
    fs::create_dir_all(&sandbox).unwrap();
    fs::write(base.join("secret.txt"), "TOP_SECRET").unwrap();
    fs::write(sandbox.join("keep.txt"), "KEEP_ME").unwrap();
    std::os::unix::fs::symlink("../secret.txt", sandbox.join("esc")).unwrap();
    std::os::unix::fs::symlink("keep.txt", sandbox.join("in_link")).unwrap();

    let script = format!(
        r#"
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {{ WASI }} = require('node:wasi');

const wasi = new WASI({{
  version: 'preview1',
  preopens: {{ '/work': {sandbox:?} }},
  returnOnExit: true,
}});
const mem = new WebAssembly.Memory({{ initial: 1 }});
wasi.initialize({{ exports: {{ memory: mem }} }});
const imp = wasi.wasiImport;
const u8 = new Uint8Array(mem.buffer);
const dv = new DataView(mem.buffer);
const writeStr = (off, s) => {{
  const b = Buffer.from(s, 'utf8');
  u8.set(b, off);
  return b.length;
}};

const RIGHT_READ = 2n;
const RIGHT_WRITE = 64n;
const OFLAGS_CREAT = 1;

// 1. Escaping symlink MUST fail with ERRNO_NOTCAPABLE (76) even with LOOKUPFLAGS_SYMLINK_FOLLOW=1.
const escLen = writeStr(0x100, 'esc');
assert.strictEqual(
  imp.path_open(3, 1, 0x100, escLen, 0, RIGHT_READ, 0n, 0, 0x200),
  76
);

// 2. In-sandbox symlink with dirflags=0 (NOFOLLOW) MUST fail with ERRNO_LOOP (32).
const inLen = writeStr(0x120, 'in_link');
assert.strictEqual(
  imp.path_open(3, 0, 0x120, inLen, 0, RIGHT_READ, 0n, 0, 0x200),
  32
);

// 3. OFLAGS_CREAT without OFLAGS_TRUNC MUST preserve existing file contents!
const keepLen = writeStr(0x140, 'keep.txt');
assert.strictEqual(
  imp.path_open(3, 0, 0x140, keepLen, OFLAGS_CREAT, RIGHT_READ | RIGHT_WRITE, 0n, 0, 0x200),
  0
);
const keepFd = dv.getUint32(0x200, true);
assert.strictEqual(imp.fd_close(keepFd), 0);
assert.strictEqual(fs.readFileSync({keep_path:?}, 'utf8'), 'KEEP_ME');

// 4. Out-of-bounds Wasm pointer returns ERRNO_FAULT (21) instead of throwing.
assert.strictEqual(imp.args_sizes_get(0x200000, 0), 21);

// 5. After stripping write/create rights via fd_fdstat_set_rights, OFLAGS_CREAT returns ERRNO_NOTCAPABLE (76).
assert.strictEqual(imp.fd_fdstat_set_rights(3, 1n << 13n, RIGHT_READ), 0);
const newLen = writeStr(0x160, 'denied.txt');
assert.strictEqual(
  imp.path_open(3, 0, 0x160, newLen, OFLAGS_CREAT, RIGHT_READ | RIGHT_WRITE, 0n, 0, 0x200),
  76
);
console.log('NODE_WASI_SEC_OK');
"#,
        sandbox = sandbox.to_string_lossy(),
        keep_path = sandbox.join("keep.txt").to_string_lossy()
    );

    let out = run_shojs(&["-e", &script], None);
    let _ = fs::remove_dir_all(&base);
    assert!(
        out.status.success(),
        "node_wasi_sec failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout), "NODE_WASI_SEC_OK\n");
}

#[test]
fn wasi_cli_and_node_wasi_edge_cases() {
    let base = std::env::temp_dir().join(format!(
        "shojs_wasi_ext_rev_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let work = base.join("work");
    let real_dir = base.join("real_dir");
    fs::create_dir_all(&work).unwrap();
    fs::create_dir_all(&real_dir).unwrap();
    let sym_dir = base.join("sym_dir");
    std::os::unix::fs::symlink(&real_dir, &sym_dir).unwrap();

    // 1. `--dir` on a non-WASI JS entry MUST fail with a configuration error (not silently ignored).
    let dir_flag = format!("{}::/work", work.display());
    let out_dir_js = run_shojs(&["--dir", &dir_flag, "-e", "1+1"], None);
    assert!(!out_dir_js.status.success());
    assert!(
        String::from_utf8_lossy(&out_dir_js.stderr).contains("--dir is only supported"),
        "expected --dir rejection on JS, got: {}",
        String::from_utf8_lossy(&out_dir_js.stderr)
    );

    // 2. Comprehensive `node:wasi` regression checks:
    //    - version: 'unstable' throws RangeError
    //    - stdout redirection option writes to custom fd
    //    - true monotonic nanosecond clock
    //    - lstat(".") on preopen root succeeds
    //    - abs symlink target rejected with ERRNO_NOTCAPABLE (76)
    //    - fd_readdir with deletes between calls does not skip entries
    //    - poll_oneoff, ftruncate, utimens, link, symlink, readlink all work
    //    - repeated start() closes preopen handles cleanly without leaking
    for i in 0..12 {
        fs::write(work.join(format!("del_{i:02}.txt")), "x").unwrap();
    }
    fs::write(work.join("trunc.txt"), "0123456789").unwrap();
    let cap_out = base.join("captured_stdout.txt");
    let p1_path = base.join("p1.wasm");
    fs::write(&p1_path, build_minimal_wasi_preview1_wasm(0)).unwrap();

    let script = format!(
        r#"
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {{ WASI }} = require('node:wasi');

// 1. version: 'unstable' rejected explicitly.
assert.throws(() => new WASI({{ version: 'unstable' }}), RangeError);

// 2. stdout redirection writes guest stdout to custom file descriptor.
const outFd = fs.openSync({cap_out:?}, 'w');
const mod = new WebAssembly.Module(fs.readFileSync({p1_path:?}));
const wasiOut = new WASI({{
  version: 'preview1',
  stdout: outFd,
  preopens: {{ '/work': {work:?} }},
  returnOnExit: true,
}});
const instOut = new WebAssembly.Instance(mod, wasiOut.getImportObject());
assert.strictEqual(wasiOut.start(instOut), 0);
fs.closeSync(outFd);
assert.strictEqual(fs.readFileSync({cap_out:?}, 'utf8'), 'SHO_WASI_CLI\n');

// 3. Repeated start() closes owned preopen dir handles without leaking.
for (let i = 0; i < 16; i++) {{
  const w = new WASI({{ version: 'preview1', preopens: {{ '/w': {work:?} }}, returnOnExit: true }});
  const ins = new WebAssembly.Instance(mod, w.getImportObject());
  assert.strictEqual(w.start(ins), 0);
}}

// 4. Direct WASI syscall checks under node:wasi.
const wasi = new WASI({{ version: 'preview1', preopens: {{ '/work': {work:?} }}, returnOnExit: true }});
const mem = new WebAssembly.Memory({{ initial: 1 }});
wasi.initialize({{ exports: {{ memory: mem }} }});
const imp = wasi.wasiImport;
const u8 = new Uint8Array(mem.buffer);
const dv = new DataView(mem.buffer);
const putStr = (off, s) => {{
  const b = Buffer.from(s, 'utf8');
  u8.set(b, off);
  return b.length;
}};

// 4a. Monotonic clock is non-decreasing and real nanosecond precision.
assert.strictEqual(imp.clock_time_get(1, 0n, 0x100), 0);
const t0 = dv.getBigUint64(0x100, true);
assert.strictEqual(imp.clock_time_get(1, 0n, 0x100), 0);
const t1 = dv.getBigUint64(0x100, true);
assert.ok(t1 >= t0 && t0 > 0n);

// 4b. lstat(".") on preopen root succeeds and returns directory (3).
const dotLen = putStr(0x110, '.');
assert.strictEqual(imp.path_filestat_get(3, 0, 0x110, dotLen, 0x120), 0);
assert.strictEqual(dv.getUint8(0x120 + 16), 3);

// 4c. path_symlink with absolute target rejected with ERRNO_NOTCAPABLE (76).
const absLen = putStr(0x180, '/etc/passwd');
const linkLen = putStr(0x1a0, 'bad');
assert.strictEqual(imp.path_symlink(0x180, absLen, 3, 0x1a0, linkLen), 76);

// 4d. Relative symlink + readlink + hard link + ftruncate + utimens.
const truncLen = putStr(0x1c0, 'trunc.txt');
const symLen = putStr(0x1e0, 'sym_t');
const hardLen = putStr(0x200, 'hard_t');
assert.strictEqual(imp.path_symlink(0x1c0, truncLen, 3, 0x1e0, symLen), 0);
assert.strictEqual(imp.path_readlink(3, 0x1e0, symLen, 0x220, 64, 0x210), 0);
assert.strictEqual(dv.getUint32(0x210, true), truncLen);
assert.strictEqual(imp.path_link(3, 0, 0x1c0, truncLen, 3, 0x200, hardLen), 0);
assert.strictEqual(imp.path_open(3, 0, 0x1c0, truncLen, 0, (1n << 6n) | (1n << 22n) | (1n << 23n), 0n, 0, 0x214), 0);
const tfd = dv.getUint32(0x214, true);
assert.strictEqual(imp.fd_filestat_set_size(tfd, 4n), 0);
assert.strictEqual(imp.fd_filestat_set_times(tfd, 1700000000000000000n, 1700000001000000000n, 5), 0);
assert.strictEqual(imp.fd_close(tfd), 0);
assert.strictEqual(fs.readFileSync({trunc_path:?}, 'utf8'), '0123');

// 4e. poll_oneoff 1ms monotonic clock succeeds.
dv.setBigUint64(0x300, 42n, true);
dv.setUint8(0x308, 0);
dv.setUint32(0x310, 1, true);
dv.setBigUint64(0x318, 1000000n, true);
dv.setUint16(0x328, 0, true);
assert.strictEqual(imp.poll_oneoff(0x300, 0x380, 1, 0x3f0), 0);
assert.strictEqual(dv.getUint32(0x3f0, true), 1);
assert.strictEqual(dv.getBigUint64(0x380, true), 42n);

// 4f. fd_readdir with unlinking entries between small-buffer calls visits all 12 `del_*.txt` files!
let cookie = 0n;
const seen = new Set();
while (true) {{
  assert.strictEqual(imp.fd_readdir(3, 0x400, 80, cookie, 0x3f4), 0);
  const used = dv.getUint32(0x3f4, true);
  if (used === 0) break;
  let pos = 0;
  let anyComplete = false;
  while (pos + 24 <= used) {{
    const nextCookie = dv.getBigUint64(0x400 + pos, true);
    const nlen = dv.getUint32(0x400 + pos + 16, true);
    if (pos + 24 + nlen > used) break;
    const name = Buffer.from(u8.subarray(0x400 + pos + 24, 0x400 + pos + 24 + nlen)).toString('utf8');
    cookie = nextCookie;
    anyComplete = true;
    pos += 24 + nlen;
    if (name.startsWith('del_')) {{
      seen.add(name);
      const nl = putStr(0x600, name);
      assert.strictEqual(imp.path_unlink_file(3, 0x600, nl), 0);
    }}
  }}
  if (!anyComplete || used < 80) break;
}}
assert.strictEqual(seen.size, 12);
assert.strictEqual(imp.fd_close(3), 0);
console.log('EXT_REVIEW_ALL_OK');
"#,
        cap_out = cap_out.to_string_lossy(),
        p1_path = p1_path.to_string_lossy(),
        work = work.to_string_lossy(),
        trunc_path = work.join("trunc.txt").to_string_lossy()
    );

    let out = run_shojs(&["-e", &script], None);
    let _ = fs::remove_dir_all(&base);
    assert!(
        out.status.success(),
        "shojs_wasi_and_node_wasi_external_review_regressions failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.ends_with("EXT_REVIEW_ALL_OK\n"),
        "unexpected stdout: {stdout:?}"
    );
    assert_eq!(stdout.matches("SHO_WASI_CLI\n").count(), 16);
}

#[test]
fn shojs_serve_wasi_http_incoming_handler_component() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpStream;
    use std::process::{Command, Stdio};

    let tmp = TempDir::new("shojs_wasi_http_serve");
    let push_leb = |out: &mut Vec<u8>, mut v: usize| loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    };
    let push_str = |out: &mut Vec<u8>, s: &str| {
        push_leb(out, s.len());
        out.extend_from_slice(s.as_bytes());
    };
    let push_sec = |out: &mut Vec<u8>, id: u8, body: &[u8]| {
        out.push(id);
        push_leb(out, body.len());
        out.extend_from_slice(body);
    };

    // Memory shim core module exporting 1-page memory.
    let mut mem_shim = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    push_sec(&mut mem_shim, 5, &[1, 0x00, 1]);
    let mut ms_exps = vec![1];
    push_str(&mut ms_exps, "memory");
    ms_exps.extend_from_slice(&[0x02, 0]);
    push_sec(&mut mem_shim, 7, &ms_exps);

    // Minimal core module implementing wasi:http/incoming-handler::handle
    // responding 200 OK with body "hello-from-shojs-serve".
    // Encode directly in binary (no wast dependency in shojs).
    let mut core = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    push_sec(
        &mut core,
        1,
        &[
            5, // 5 types
            0x60, 0, 1, 0x7f, // type 0
            0x60, 1, 0x7f, 1, 0x7f, // type 1
            0x60, 2, 0x7f, 0x7f, 0, // type 2
            0x60, 4, 0x7f, 0x7f, 0x7f, 0x7f, 0, // type 3
            0x60, 3, 0x7f, 0x7f, 0x7f, 0, // type 4
        ],
    );
    // Import section (2): 1 memory + 7 funcs
    let mut core_imps = vec![8];
    push_str(&mut core_imps, "env");
    push_str(&mut core_imps, "memory");
    core_imps.extend_from_slice(&[0x02, 0x00, 1]);
    for (m, n, ty) in [
        ("t", "[constructor]fields", 0u8),
        ("t", "[constructor]outgoing-response", 1),
        ("t", "[method]outgoing-response.body", 2),
        ("t", "[method]outgoing-body.write", 2),
        ("t", "[static]outgoing-body.finish", 3),
        ("t", "[static]response-outparam.set", 4),
        ("s", "[method]output-stream.blocking-write-and-flush", 3),
    ] {
        push_str(&mut core_imps, m);
        push_str(&mut core_imps, n);
        core_imps.extend_from_slice(&[0x00, ty]);
    }
    push_sec(&mut core, 2, &core_imps);
    push_sec(&mut core, 3, &[1, 2]);
    let mut core_exps = vec![1];
    push_str(&mut core_exps, "handle");
    core_exps.extend_from_slice(&[0x00, 7]);
    push_sec(&mut core, 7, &core_exps);
    let mut fn_body = vec![
        1, 3, 0x7f, // 3 i32 locals
        0x10, 0, // call [constructor]fields
        0x10, 1, // call [constructor]outgoing-response
        0x22, 2, // local.tee $resp
        0x41, 0x80, 0x02, // i32.const 256 (retptr)
        0x10, 2, // call [method]outgoing-response.body
        0x41, 0x84, 0x02, // i32.const 260
        0x28, 2, 0, // i32.load -> $ob
        0x22, 3, // local.tee $ob
        0x41, 0x80, 0x02, // i32.const 256
        0x10, 3, // call [method]outgoing-body.write
        0x41, 0x84, 0x02, // i32.const 260
        0x28, 2, 0, // i32.load -> $os
        0x41, 0, // ptr = 0 ("hello-from-shojs-serve")
        0x41, 22, // len = 22
        0x41, 0x80, 0x02, // retptr = 256
        0x10, 6, // call blocking-write-and-flush
        0x20, 3, // local.get $ob
        0x41, 0, // has_trailers = 0
        0x41, 0, // trailers = 0
        0x41, 0x80, 0x02, // retptr = 256
        0x10, 4, // call [static]outgoing-body.finish
        0x20, 1, // local.get $outparam
        0x41, 0, // Ok
        0x20, 2, // local.get $resp
        0x10, 5,    // call [static]response-outparam.set
        0x0b, // end
    ];
    let mut code_sec = vec![1];
    push_leb(&mut code_sec, fn_body.len());
    code_sec.append(&mut fn_body);
    push_sec(&mut core, 10, &code_sec);
    let msg = b"hello-from-shojs-serve";
    let mut data_sec = vec![1, 0x00, 0x41, 0, 0x0b];
    push_leb(&mut data_sec, msg.len());
    data_sec.extend_from_slice(msg);
    push_sec(&mut core, 11, &data_sec);

    // Wrap into a Component Model binary exporting wasi:http/incoming-handler@0.2.0.
    let mut comp = vec![0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00];
    push_sec(&mut comp, 1, &mem_shim); // core mod 0
    push_sec(&mut comp, 1, &core); // core mod 1
    push_sec(&mut comp, 2, &[1, 0x00, 0, 0]); // core inst 0 = mem_shim
    let mut ma = vec![1, 0x00, 0x02, 0x01, 0];
    push_str(&mut ma, "memory");
    push_sec(&mut comp, 6, &ma);
    let mut types = vec![2, 0x42, 0, 0x40, 2];
    push_str(&mut types, "req");
    types.push(0x79);
    push_str(&mut types, "out");
    types.push(0x79);
    types.extend_from_slice(&[0x01, 0x00]);
    push_sec(&mut comp, 7, &types);
    let mut imps = vec![2];
    for name in ["wasi:http/types@0.2.0", "wasi:io/streams@0.2.0"] {
        imps.push(0x01);
        push_str(&mut imps, name);
        imps.extend_from_slice(&[0x05, 0]);
    }
    push_sec(&mut comp, 10, &imps);
    let mut aliases = vec![7];
    for (inst, name) in [
        (0u8, "[constructor]fields"),
        (0, "[constructor]outgoing-response"),
        (0, "[method]outgoing-response.body"),
        (0, "[method]outgoing-body.write"),
        (0, "[static]outgoing-body.finish"),
        (0, "[static]response-outparam.set"),
        (1, "[method]output-stream.blocking-write-and-flush"),
    ] {
        aliases.extend_from_slice(&[0x01, 0x00, inst]);
        push_str(&mut aliases, name);
    }
    push_sec(&mut comp, 6, &aliases);
    let mut lowers = vec![7];
    for i in 0u8..7 {
        lowers.extend_from_slice(&[0x01, 0x00, i, 1, 0x03, 0]);
    }
    push_sec(&mut comp, 8, &lowers);
    let mut cis = vec![3];
    cis.extend_from_slice(&[0x01, 6]);
    for (fidx, name) in [
        (0u8, "[constructor]fields"),
        (1, "[constructor]outgoing-response"),
        (2, "[method]outgoing-response.body"),
        (3, "[method]outgoing-body.write"),
        (4, "[static]outgoing-body.finish"),
        (5, "[static]response-outparam.set"),
    ] {
        push_str(&mut cis, name);
        cis.extend_from_slice(&[0x00, fidx]);
    }
    cis.extend_from_slice(&[0x01, 1]);
    push_str(&mut cis, "[method]output-stream.blocking-write-and-flush");
    cis.extend_from_slice(&[0x00, 6]);
    cis.extend_from_slice(&[0x00, 1, 3]);
    push_str(&mut cis, "env");
    cis.extend_from_slice(&[0x12, 0]);
    push_str(&mut cis, "t");
    cis.extend_from_slice(&[0x12, 1]);
    push_str(&mut cis, "s");
    cis.extend_from_slice(&[0x12, 2]);
    push_sec(&mut comp, 2, &cis);
    let mut ah = vec![1, 0x00, 0x00, 0x01, 3];
    push_str(&mut ah, "handle");
    push_sec(&mut comp, 6, &ah);
    push_sec(&mut comp, 8, &[1, 0x00, 0x00, 7, 0, 1]);
    let mut comp_insts = vec![1, 0x01, 1, 0x00];
    push_str(&mut comp_insts, "handle");
    comp_insts.extend_from_slice(&[0x01, 7]);
    push_sec(&mut comp, 5, &comp_insts);
    let mut ex = vec![1, 0x01];
    push_str(&mut ex, "wasi:http/incoming-handler@0.2.0");
    ex.extend_from_slice(&[0x05, 2, 0x00]);
    push_sec(&mut comp, 11, &ex);

    let comp_path = tmp.path().join("http_srv.wasm");
    let core_path = tmp.path().join("core_only.wasm");
    fs::write(&comp_path, &comp).unwrap();
    fs::write(&core_path, &core).unwrap();

    // 1. --serve rejects a non-component core module cleanly.
    let bad = run_shojs(
        &["--serve", "127.0.0.1:0", core_path.to_str().unwrap()],
        None,
    );
    assert!(
        !bad.status.success(),
        "expected --serve to reject core module"
    );
    assert!(
        String::from_utf8_lossy(&bad.stderr).contains("Component Model"),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&bad.stderr)
    );

    // 2. --serve 127.0.0.1:0 launches and answers HTTP/1.1 requests.
    let mut child = Command::new(env!("CARGO_BIN_EXE_shojs"))
        .args(["--serve", "127.0.0.1:0", comp_path.to_str().unwrap()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn shojs --serve");
    let mut stderr = BufReader::new(child.stderr.take().unwrap());
    let mut line = String::new();
    stderr.read_line(&mut line).expect("read listening line");
    let port: u16 = line
        .trim()
        .strip_prefix("listening on http://127.0.0.1:")
        .and_then(|p| p.parse().ok())
        .unwrap_or_else(|| panic!("unexpected --serve stderr line: {line:?}"));

    let mut conn = TcpStream::connect(("127.0.0.1", port)).expect("connect to shojs --serve");
    conn.set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    conn.write_all(b"GET /ping HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut resp = String::new();
    conn.read_to_string(&mut resp).unwrap();
    let _ = child.kill();
    let _ = child.wait();

    assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "resp: {resp:?}");
    assert!(
        resp.ends_with("\r\n\r\nhello-from-shojs-serve"),
        "resp: {resp:?}"
    );

    // 3. --wit standalone parsing & --wit + --serve component conformance check.
    let good_wit = tmp.path().join("proxy.wit");
    fs::write(
        &good_wit,
        r#"
package wasi:http@0.2.0;

package wasi:io@0.2.0 {
    interface streams {
        resource output-stream {
            blocking-write-and-flush: func(contents: list<u8>) -> result;
        }
    }
}

interface types {
    resource fields { constructor(); }
    resource incoming-request {}
    resource outgoing-response {
        constructor(headers: fields);
        body: func() -> result<outgoing-body>;
    }
    resource outgoing-body {
        write: func() -> result<u32>;
        finish: static func(this: outgoing-body, trailers: option<fields>) -> result;
    }
    resource response-outparam {
        set: static func(param: response-outparam, response: result<outgoing-response, u8>);
    }
}

interface incoming-handler {
    use types.{incoming-request, response-outparam};
    handle: func(request: incoming-request, response-out: response-outparam);
}

world proxy {
    import wasi:io/streams@0.2.0;
    import types;
    export incoming-handler;
}
"#,
    )
    .unwrap();

    // 3a. Standalone `--wit` succeeds on valid WIT.
    let wit_ok = run_shojs(
        &["--wit", good_wit.to_str().unwrap(), "--wit-world", "proxy"],
        None,
    );
    assert!(
        wit_ok.status.success(),
        "standalone --wit failed: {}",
        String::from_utf8_lossy(&wit_ok.stderr)
    );

    // 3b. Standalone `--wit` fails on invalid WIT syntax.
    let bad_wit = tmp.path().join("bad.wit");
    fs::write(&bad_wit, "package bad:pkg; world broken { export ??? }").unwrap();
    let wit_bad = run_shojs(&["--wit", bad_wit.to_str().unwrap()], None);
    assert!(!wit_bad.status.success(), "expected invalid WIT to fail");

    // 3c. `--wit` rejects a component that does not conform to a mismatched world.
    let wrong_wit = tmp.path().join("wrong.wit");
    fs::write(
        &wrong_wit,
        r#"
package demo:other@0.1.0;
world minimal {
    export missing-fn: func();
}
"#,
    )
    .unwrap();
    let mismatch = run_shojs(
        &[
            "--wit",
            wrong_wit.to_str().unwrap(),
            comp_path.to_str().unwrap(),
        ],
        None,
    );
    assert!(
        !mismatch.status.success(),
        "expected mismatched component to fail --wit check"
    );
    let err_txt = String::from_utf8_lossy(&mismatch.stderr);
    assert!(
        err_txt.contains("does not conform to WIT world") && err_txt.contains("missing-fn"),
        "unexpected mismatch stderr: {err_txt}"
    );

    // 3d. `--wit` with stdin (`-`) must also enforce conformance instead of bypassing.
    let comp_bytes = fs::read(&comp_path).unwrap();
    let stdin_mismatch = run_shojs(
        &["--wit", wrong_wit.to_str().unwrap(), "-"],
        Some(&comp_bytes),
    );
    assert!(
        !stdin_mismatch.status.success(),
        "expected mismatched stdin component to fail --wit check"
    );
    let stdin_err = String::from_utf8_lossy(&stdin_mismatch.stderr);
    assert!(
        stdin_err.contains("does not conform to WIT world") && stdin_err.contains("missing-fn"),
        "unexpected stdin mismatch stderr: {stdin_err}"
    );
}
