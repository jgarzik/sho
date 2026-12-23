//! End-to-end integration tests for `shomado_wasi.wasm` (`wasm/wasi`) running
//! on `shoken::Kernel`: complete WASI 0.1 (`wasi_snapshot_preview1`) and
//! Component Model (`shoken::component` + Canonical ABI + `wasi:cli`/`io`/`clocks`/`random`).

mod common;

use std::fs;
use std::io::Read;
use std::os::fd::FromRawFd;
use std::path::Path;
use std::sync::Arc;

use shoken::component::{COMPONENT_PREAMBLE, decode_component};
use shoken::{CapTable, DomainSpec, Kernel, Module, Rights, Val};

fn build_and_load_wasi_module() -> Arc<Module> {
    common::wasi_module()
}

fn wat_bytes(src: &str) -> Vec<u8> {
    let buf = wast::parser::ParseBuffer::new(src).expect("lex wat");
    let mut wat = wast::parser::parse::<wast::Wat<'_>>(&buf).expect("parse wat");
    wat.encode().expect("encode wat")
}

fn pipe_pair() -> (std::os::fd::OwnedFd, std::fs::File) {
    let mut fds = [-1i32; 2];
    // SAFETY: `fds` is a valid 2-element `i32` array writable by `pipe2`.
    assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
    // SAFETY: fresh pipe descriptors from `pipe2`.
    let reader = unsafe { std::fs::File::from_raw_fd(fds[0]) };
    // SAFETY: `fds[1]` is the fresh write end returned by `pipe2`.
    let writer = unsafe { std::os::fd::OwnedFd::from_raw_fd(fds[1]) };
    (writer, reader)
}

fn encode_wasi_boot(
    mode: u8,
    export_name: &str,
    preopens: &[(u32, bool, &str)],
    payload: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 + payload.len());
    out.push(mode);
    out.extend_from_slice(&(export_name.len() as u32).to_le_bytes());
    out.extend_from_slice(export_name.as_bytes());
    out.extend_from_slice(&(preopens.len() as u32).to_le_bytes());
    for &(cap, ro, path) in preopens {
        out.extend_from_slice(&cap.to_le_bytes());
        out.push(u8::from(ro));
        out.extend_from_slice(&(path.len() as u32).to_le_bytes());
        out.extend_from_slice(path.as_bytes());
    }
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

struct WasiRunCfg<'a> {
    mode: u8,
    export_name: &'a str,
    payload: &'a [u8],
    argv: Vec<String>,
    env: Vec<(String, String)>,
    cwd: Option<String>,
    preopen_dirs: &'a [(&'a Path, bool, &'a str)],
    allow_random: bool,
    fuel_budget: Option<u64>,
}

fn run_wasi_domain(cfg: WasiRunCfg<'_>) -> (Result<i32, String>, String) {
    run_wasi_domain_with_net(cfg, None)
}

fn run_wasi_domain_with_net(
    cfg: WasiRunCfg<'_>,
    net_policy: Option<shoken::NetPolicy>,
) -> (Result<i32, String>, String) {
    let wasi_mod = build_and_load_wasi_module();
    let kernel = Kernel::new(2);
    let (in_tx, in_rx) = kernel.create_channel(4, 16 * 1024 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(4, 1024 * 1024);
    let (stdout_wr, mut stdout_rd) = pipe_pair();

    let mut caps = CapTable::new();
    caps.set_allow_code_load(true);
    caps.set_allow_random(cfg.allow_random);
    if let Some(policy) = net_policy {
        caps.set_net_policy(policy);
    }
    caps.set_argv(cfg.argv);
    caps.set_env(cfg.env);
    if let Some(c) = cfg.cwd {
        caps.set_cwd(c);
    }
    caps.set_stdout_owned(stdout_wr).unwrap();
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut preopens = Vec::new();
    for &(host_dir, ro, guest_path) in cfg.preopen_dirs {
        let rights = if ro {
            Rights::FS_READ_ONLY
        } else {
            Rights::FS_ALL
        };
        let dh = caps.insert_dir(host_dir, rights).unwrap().unwrap();
        preopens.push((dh.raw(), ro, guest_path));
    }

    let boot = encode_wasi_boot(cfg.mode, cfg.export_name, &preopens, cfg.payload);
    in_tx.send_blocking(boot).unwrap();

    let mut spec = DomainSpec::new(wasi_mod, "wasi_run");
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    if let Some(f) = cfg.fuel_budget {
        spec.config.fuel_budget = f;
    }

    let dom = kernel.spawn(spec).unwrap();
    let reply = out_rx.recv_blocking();
    let outcome = dom.join();
    drop(in_tx);

    let mut captured = String::new();
    let _ = stdout_rd.read_to_string(&mut captured);

    let res = match outcome.result {
        Err(trap) => Err(format!("domain trap: {trap}")),
        Ok(_) => match reply {
            Ok(bytes) if bytes.len() >= 5 => {
                let code = i32::from_le_bytes(bytes[1..5].try_into().unwrap());
                if bytes[0] == 0 {
                    Ok(code)
                } else {
                    Err(String::from_utf8_lossy(&bytes[5..]).into_owned())
                }
            }
            _ => Err("missing reply from shomado_wasi".to_owned()),
        },
    };
    (res, captured)
}

#[test]
fn wasi_preview1_stdio_args_env_clocks_random_and_proc_exit() {
    let guest_wasm = wat_bytes(
        r#"(module
          (import "wasi_snapshot_preview1" "fd_write" (func $fd_write (param i32 i32 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "args_sizes_get" (func $args_sizes_get (param i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "args_get" (func $args_get (param i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "environ_sizes_get" (func $env_sizes_get (param i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "environ_get" (func $env_get (param i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "clock_time_get" (func $clock_time_get (param i32 i64 i32) (result i32)))
          (import "wasi_snapshot_preview1" "clock_res_get" (func $clock_res_get (param i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "random_get" (func $random_get (param i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "sched_yield" (func $sched_yield (result i32)))
          (import "wasi_snapshot_preview1" "proc_exit" (func $proc_exit (param i32)))
          (memory (export "memory") 1)
          (data (i32.const 0x100) "HELLO_WASI\n")
          (func (export "_start")
            ;; 1. Verify args_sizes_get (2 args: "prog", "arg1")
            (if (i32.ne (call $args_sizes_get (i32.const 0x200) (i32.const 0x204)) (i32.const 0))
              (then (call $proc_exit (i32.const 10))))
            (if (i32.ne (i32.load (i32.const 0x200)) (i32.const 2))
              (then (call $proc_exit (i32.const 11))))
            (if (i32.ne (call $args_get (i32.const 0x210) (i32.const 0x240)) (i32.const 0))
              (then (call $proc_exit (i32.const 12))))
            ;; Second arg starts with 'a' ("arg1")
            (if (i32.ne (i32.load8_u (i32.load (i32.const 0x214))) (i32.const 97))
              (then (call $proc_exit (i32.const 13))))

            ;; 2. Verify environ_sizes_get + environ_get ("K=V")
            (if (i32.ne (call $env_sizes_get (i32.const 0x208) (i32.const 0x20c)) (i32.const 0))
              (then (call $proc_exit (i32.const 14))))
            (if (i32.ne (i32.load (i32.const 0x208)) (i32.const 1))
              (then (call $proc_exit (i32.const 15))))
            (if (i32.ne (call $env_get (i32.const 0x220) (i32.const 0x280)) (i32.const 0))
              (then (call $proc_exit (i32.const 16))))
            (if (i32.ne (i32.load8_u (i32.load (i32.const 0x220))) (i32.const 75))
              (then (call $proc_exit (i32.const 17))))

            ;; 3. Clocks (realtime + monotonic + res)
            (if (i32.ne (call $clock_time_get (i32.const 0) (i64.const 0) (i32.const 0x300)) (i32.const 0))
              (then (call $proc_exit (i32.const 18))))
            (if (i64.eq (i64.load (i32.const 0x300)) (i64.const 0))
              (then (call $proc_exit (i32.const 19))))
            (if (i32.ne (call $clock_time_get (i32.const 1) (i64.const 0) (i32.const 0x308)) (i32.const 0))
              (then (call $proc_exit (i32.const 20))))
            (if (i32.ne (call $clock_res_get (i32.const 1) (i32.const 0x310)) (i32.const 0))
              (then (call $proc_exit (i32.const 21))))
            (if (i64.eq (i64.load (i32.const 0x310)) (i64.const 0))
              (then (call $proc_exit (i32.const 22))))

            ;; 4. random_get (32 bytes) + sched_yield
            (if (i32.ne (call $random_get (i32.const 0x320) (i32.const 32)) (i32.const 0))
              (then (call $proc_exit (i32.const 23))))
            (if (i32.ne (call $sched_yield) (i32.const 0))
              (then (call $proc_exit (i32.const 24))))

            ;; 5. fd_write("HELLO_WASI\n") to stdout (fd=1)
            (i32.store (i32.const 0x400) (i32.const 0x100))
            (i32.store (i32.const 0x404) (i32.const 11))
            (if (i32.ne (call $fd_write (i32.const 1) (i32.const 0x400) (i32.const 1) (i32.const 0x410)) (i32.const 0))
              (then (call $proc_exit (i32.const 25))))
            (if (i32.ne (i32.load (i32.const 0x410)) (i32.const 11))
              (then (call $proc_exit (i32.const 26))))

            ;; 6. proc_exit(42)
            (call $proc_exit (i32.const 42))
          )
        )"#,
    );

    let (res, stdout) = run_wasi_domain(WasiRunCfg {
        mode: 0,
        export_name: "_start",
        payload: &guest_wasm,
        argv: vec!["prog".into(), "arg1".into()],
        env: vec![("K".into(), "V".into())],
        cwd: None,
        preopen_dirs: &[],
        allow_random: true,
        fuel_budget: None,
    });
    assert_eq!(res, Ok(42));
    assert_eq!(stdout, "HELLO_WASI\n");
}

#[test]
fn wasi_preview1_filesystem_preopens_sandbox_and_poll_oneoff() {
    let dir = std::env::temp_dir().join(format!(
        "shoken_wasi_p1_fs_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let rw_dir = dir.join("rw");
    let ro_dir = dir.join("ro");
    fs::create_dir_all(&rw_dir).unwrap();
    fs::create_dir_all(&ro_dir).unwrap();
    fs::write(ro_dir.join("seed.txt"), b"seed").unwrap();

    let guest_wasm = wat_bytes(
        r#"(module
          (import "wasi_snapshot_preview1" "fd_prestat_get" (func $prestat_get (param i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "fd_prestat_dir_name" (func $prestat_name (param i32 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "path_open" (func $path_open (param i32 i32 i32 i32 i32 i64 i64 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "fd_write" (func $fd_write (param i32 i32 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "fd_read" (func $fd_read (param i32 i32 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "fd_seek" (func $fd_seek (param i32 i64 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "fd_tell" (func $fd_tell (param i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "fd_filestat_set_size" (func $trunc (param i32 i64) (result i32)))
          (import "wasi_snapshot_preview1" "fd_filestat_get" (func $fstat (param i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "fd_close" (func $fd_close (param i32) (result i32)))
          (import "wasi_snapshot_preview1" "path_create_directory" (func $mkdir (param i32 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "path_symlink" (func $symlink (param i32 i32 i32 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "path_readlink" (func $readlink (param i32 i32 i32 i32 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "path_rename" (func $rename (param i32 i32 i32 i32 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "fd_readdir" (func $readdir (param i32 i32 i32 i64 i32) (result i32)))
          (import "wasi_snapshot_preview1" "path_unlink_file" (func $unlink (param i32 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "path_remove_directory" (func $rmdir (param i32 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "poll_oneoff" (func $poll (param i32 i32 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "proc_exit" (func $proc_exit (param i32)))
          (memory (export "memory") 1)
          (data (i32.const 0x100) "sub")
          (data (i32.const 0x110) "sub/a.txt")
          (data (i32.const 0x120) "sub/b.txt")
          (data (i32.const 0x130) "link.txt")
          (data (i32.const 0x140) "../escape.txt")
          (data (i32.const 0x160) "ABCDEFGH")
          (func (export "_start")
            (local $fd i32)
            ;; 1. Verify preopen fd 3 ("/rw") and fd 4 ("/ro"), fd 5 returns BADF (8).
            (if (i32.ne (call $prestat_get (i32.const 3) (i32.const 0x200)) (i32.const 0))
              (then (call $proc_exit (i32.const 1))))
            (if (i32.ne (i32.load (i32.const 0x204)) (i32.const 3))
              (then (call $proc_exit (i32.const 2))))
            (if (i32.ne (call $prestat_name (i32.const 3) (i32.const 0x210) (i32.const 3)) (i32.const 0))
              (then (call $proc_exit (i32.const 3))))
            (if (i32.ne (i32.load8_u (i32.const 0x211)) (i32.const 114)) ;; 'r'
              (then (call $proc_exit (i32.const 4))))
            (if (i32.ne (call $prestat_get (i32.const 5) (i32.const 0x200)) (i32.const 8))
              (then (call $proc_exit (i32.const 5))))

            ;; 2. mkdir("sub"), open("sub/a.txt", CREAT|TRUNC), write "ABCDEFGH", seek 0, read, truncate 4.
            (if (i32.ne (call $mkdir (i32.const 3) (i32.const 0x100) (i32.const 3)) (i32.const 0))
              (then (call $proc_exit (i32.const 6))))
            (if (i32.ne (call $path_open (i32.const 3) (i32.const 1) (i32.const 0x110) (i32.const 9)
                          (i32.const 9) (i64.const 0x3fffffff) (i64.const 0x3fffffff) (i32.const 0) (i32.const 0x220)) (i32.const 0))
              (then (call $proc_exit (i32.const 7))))
            (local.set $fd (i32.load (i32.const 0x220)))
            (i32.store (i32.const 0x230) (i32.const 0x160))
            (i32.store (i32.const 0x234) (i32.const 8))
            (if (i32.ne (call $fd_write (local.get $fd) (i32.const 0x230) (i32.const 1) (i32.const 0x240)) (i32.const 0))
              (then (call $proc_exit (i32.const 8))))
            (if (i32.ne (call $fd_tell (local.get $fd) (i32.const 0x248)) (i32.const 0))
              (then (call $proc_exit (i32.const 9))))
            (if (i64.ne (i64.load (i32.const 0x248)) (i64.const 8))
              (then (call $proc_exit (i32.const 10))))
            (if (i32.ne (call $trunc (local.get $fd) (i64.const 4)) (i32.const 0))
              (then (call $proc_exit (i32.const 11))))
            (if (i32.ne (call $fstat (local.get $fd) (i32.const 0x300)) (i32.const 0))
              (then (call $proc_exit (i32.const 12))))
            (if (i64.ne (i64.load (i32.const 0x320)) (i64.const 4))
              (then (call $proc_exit (i32.const 13))))
            (if (i32.ne (call $fd_seek (local.get $fd) (i64.const 0) (i32.const 0) (i32.const 0x248)) (i32.const 0))
              (then (call $proc_exit (i32.const 14))))
            (i32.store (i32.const 0x230) (i32.const 0x380))
            (i32.store (i32.const 0x234) (i32.const 16))
            (if (i32.ne (call $fd_read (local.get $fd) (i32.const 0x230) (i32.const 1) (i32.const 0x240)) (i32.const 0))
              (then (call $proc_exit (i32.const 15))))
            (if (i32.ne (i32.load (i32.const 0x240)) (i32.const 4))
              (then (call $proc_exit (i32.const 16))))
            (if (i32.ne (i32.load8_u (i32.const 0x383)) (i32.const 68)) ;; 'D'
              (then (call $proc_exit (i32.const 17))))
            (if (i32.ne (call $fd_close (local.get $fd)) (i32.const 0))
              (then (call $proc_exit (i32.const 18))))

            ;; 3. Symlink + readlink + rename + readdir + unlink + rmdir
            (if (i32.ne (call $symlink (i32.const 0x110) (i32.const 9) (i32.const 3) (i32.const 0x130) (i32.const 8)) (i32.const 0))
              (then (call $proc_exit (i32.const 19))))
            (if (i32.ne (call $readlink (i32.const 3) (i32.const 0x130) (i32.const 8) (i32.const 0x400) (i32.const 64) (i32.const 0x450)) (i32.const 0))
              (then (call $proc_exit (i32.const 20))))
            (if (i32.ne (i32.load (i32.const 0x450)) (i32.const 9))
              (then (call $proc_exit (i32.const 21))))
            (if (i32.ne (call $rename (i32.const 3) (i32.const 0x110) (i32.const 9) (i32.const 3) (i32.const 0x120) (i32.const 9)) (i32.const 0))
              (then (call $proc_exit (i32.const 22))))
            (if (i32.ne (call $readdir (i32.const 3) (i32.const 0x500) (i32.const 256) (i64.const 0) (i32.const 0x454)) (i32.const 0))
              (then (call $proc_exit (i32.const 23))))
            (if (i32.eq (i32.load (i32.const 0x454)) (i32.const 0))
              (then (call $proc_exit (i32.const 24))))
            (if (i32.ne (call $unlink (i32.const 3) (i32.const 0x120) (i32.const 9)) (i32.const 0))
              (then (call $proc_exit (i32.const 25))))
            (if (i32.ne (call $rmdir (i32.const 3) (i32.const 0x100) (i32.const 3)) (i32.const 0))
              (then (call $proc_exit (i32.const 26))))

            ;; 4. Security: "../escape.txt" must be rejected, and write on RO preopen fd 4 must fail (NOTCAPABLE=76).
            (if (i32.eq (call $path_open (i32.const 3) (i32.const 1) (i32.const 0x140) (i32.const 13)
                          (i32.const 1) (i64.const 0x3fffffff) (i64.const 0x3fffffff) (i32.const 0) (i32.const 0x220)) (i32.const 0))
              (then (call $proc_exit (i32.const 27))))
            (if (i32.ne (call $mkdir (i32.const 4) (i32.const 0x100) (i32.const 3)) (i32.const 76))
              (then (call $proc_exit (i32.const 28))))

            ;; 5. poll_oneoff monotonic 1ms relative timer subscription.
            (i64.store (i32.const 0x600) (i64.const 999))  ;; userdata
            (i32.store8 (i32.const 0x608) (i32.const 0))   ;; EVENTTYPE_CLOCK
            (i32.store (i32.const 0x610) (i32.const 1))    ;; CLOCKID_MONOTONIC
            (i64.store (i32.const 0x618) (i64.const 1000000)) ;; 1ms
            (i32.store16 (i32.const 0x628) (i32.const 0))  ;; relative
            (if (i32.ne (call $poll (i32.const 0x600) (i32.const 0x680) (i32.const 1) (i32.const 0x6f0)) (i32.const 0))
              (then (call $proc_exit (i32.const 29))))
            (if (i32.ne (i32.load (i32.const 0x6f0)) (i32.const 1))
              (then (call $proc_exit (i32.const 30))))
            (if (i64.ne (i64.load (i32.const 0x680)) (i64.const 999))
              (then (call $proc_exit (i32.const 31))))
          )
        )"#,
    );

    let (res, _) = run_wasi_domain(WasiRunCfg {
        mode: 0,
        export_name: "_start",
        payload: &guest_wasm,
        argv: vec!["fs_test".into()],
        env: vec![],
        cwd: None,
        preopen_dirs: &[(&rw_dir, false, "/rw"), (&ro_dir, true, "/ro")],
        allow_random: false,
        fuel_budget: None,
    });
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(res, Ok(0));
}

// ---------------------------------------------------------------------------
// Component Model + Canonical ABI + WASI 0.2 (`wasi:cli`, `wasi:io`, `wasi:clocks`, `wasi:random`)
// ---------------------------------------------------------------------------

fn push_leb(out: &mut Vec<u8>, mut v: u32) {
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

fn push_sec(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    push_leb(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

fn push_str_leb(out: &mut Vec<u8>, s: &str) {
    push_leb(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

#[test]
fn component_model_wasi_cli_io_clocks_random_and_guest_resources_end_to_end() {
    let mem_mod = wat_bytes(
        r#"(module
          (memory (export "memory") 1)
          (global $bump (mut i32) (i32.const 0x4000))
          (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32)
            (local $p i32)
            (local.set $p (global.get $bump))
            (global.set $bump (i32.and (i32.add (i32.add (local.get $p) (local.get 3)) (i32.const 7)) (i32.const -8)))
            (local.get $p)
          )
          (func (export "dtor") (param i32)
            (i32.store (i32.const 0x10) (local.get 0))
          )
        )"#,
    );
    let main_mod = wat_bytes(
        r#"(module
          (import "mem" "memory" (memory 1))
          (import "wasi:cli/environment@0.2.0" "get-arguments" (func $get_args (param i32)))
          (import "wasi:cli/stdout@0.2.0" "get-stdout" (func $get_stdout (result i32)))
          (import "wasi:io/streams@0.2.0" "[method]output-stream.blocking-write-and-flush"
            (func $write_flush (param i32 i32 i32 i32)))
          (import "wasi:io/streams@0.2.0" "[resource-drop]output-stream" (func $drop_out (param i32)))
          (import "wasi:clocks/monotonic-clock@0.2.0" "now" (func $mono_now (result i64)))
          (import "wasi:clocks/monotonic-clock@0.2.0" "subscribe-duration" (func $sub_dur (param i64) (result i32)))
          (import "wasi:io/poll@0.2.0" "[method]pollable.block" (func $poll_block (param i32)))
          (import "wasi:io/poll@0.2.0" "[resource-drop]pollable" (func $drop_poll (param i32)))
          (import "wasi:random/random@0.2.0" "get-random-u64" (func $rand_u64 (result i64)))
          (import "wasi:cli/exit@0.2.0" "exit-with-code" (func $exit_code (param i32)))
          (import "res" "new" (func $res_new (param i32) (result i32)))
          (import "res" "rep" (func $res_rep (param i32) (result i32)))
          (import "res" "drop" (func $res_drop (param i32)))
          (data (i32.const 0x100) "COMP:")
          (func (export "run") (result i32)
            (local $out i32)
            (local $t0 i64)
            (local $t1 i64)
            (local $poll i32)
            (local $rh i32)
            (local $arg_ptr i32)
            (local $arg_len i32)

            ;; 1. Guest resource new -> rep -> drop (dtor writes 1234 to mem[0x10])
            (local.set $rh (call $res_new (i32.const 1234)))
            (if (i32.ne (call $res_rep (local.get $rh)) (i32.const 1234))
              (then (return (i32.const 1))))
            (call $res_drop (local.get $rh))
            (if (i32.ne (i32.load (i32.const 0x10)) (i32.const 1234))
              (then (return (i32.const 1))))

            ;; 2. Monotonic clock + subscribe-duration(1ms) + pollable.block
            (local.set $t0 (call $mono_now))
            (local.set $poll (call $sub_dur (i64.const 1000000)))
            (call $poll_block (local.get $poll))
            (call $drop_poll (local.get $poll))
            (local.set $t1 (call $mono_now))
            (if (i64.lt_u (local.get $t1) (local.get $t0))
              (then (return (i32.const 1))))

            ;; 3. Random u64
            (drop (call $rand_u64))

            ;; 4. Fetch argv via Canonical ABI and write "COMP:<arg0>" to stdout.
            (call $get_args (i32.const 0x300))
            (if (i32.lt_u (i32.load (i32.const 0x304)) (i32.const 1))
              (then (return (i32.const 1))))
            (local.set $arg_ptr (i32.load (i32.load (i32.const 0x300))))
            (local.set $arg_len (i32.load (i32.add (i32.load (i32.const 0x300)) (i32.const 4))))

            (local.set $out (call $get_stdout))
            (call $write_flush (local.get $out) (i32.const 0x100) (i32.const 5) (i32.const 0x400))
            (if (i32.ne (i32.load8_u (i32.const 0x400)) (i32.const 0))
              (then (return (i32.const 1))))
            (call $write_flush (local.get $out) (local.get $arg_ptr) (local.get $arg_len) (i32.const 0x400))
            (if (i32.ne (i32.load8_u (i32.const 0x400)) (i32.const 0))
              (then (return (i32.const 1))))
            (call $drop_out (local.get $out))

            ;; 5. Exit cleanly with explicit code 7.
            (call $exit_code (i32.const 7))
            (i32.const 0)
          )
        )"#,
    );

    // Build a valid Component Model binary wiring mem_mod (core mod 0) and main_mod (core mod 1).
    let mut comp = COMPONENT_PREAMBLE.to_vec();

    // Core modules 0 and 1.
    push_sec(&mut comp, 1, &mem_mod);
    push_sec(&mut comp, 1, &main_mod);

    // Core instance 0 = instantiate core module 0 (mem_mod).
    let mut ci0 = Vec::new();
    push_leb(&mut ci0, 1);
    ci0.extend_from_slice(&[0x00, 0, 0]);
    push_sec(&mut comp, 2, &ci0);

    // Core aliases from core instance 0:
    //   core memory 0 = "memory"
    //   core func 0 = "cabi_realloc"
    //   core func 1 = "dtor"
    let mut a0 = Vec::new();
    push_leb(&mut a0, 3);
    a0.extend_from_slice(&[0x00, 0x02, 0x01, 0]);
    push_str_leb(&mut a0, "memory");
    a0.extend_from_slice(&[0x00, 0x00, 0x01, 0]);
    push_str_leb(&mut a0, "cabi_realloc");
    a0.extend_from_slice(&[0x00, 0x00, 0x01, 0]);
    push_str_leb(&mut a0, "dtor");
    push_sec(&mut comp, 6, &a0);

    // Component types:
    //   type 0 = instance {} (empty marker for host interface imports)
    //   type 1 = resource (rep=i32, dtor=core func 1)
    //   type 2 = result<_, _>
    //   type 3 = func () -> type 2
    let mut tys = Vec::new();
    push_leb(&mut tys, 4);
    tys.extend_from_slice(&[0x42, 0]); // type 0: instance {}
    tys.extend_from_slice(&[0x3f, 0x7f, 0x01, 1]); // type 1: resource dtor=1
    tys.extend_from_slice(&[0x6a, 0x00, 0x00]); // type 2: result
    tys.extend_from_slice(&[0x40, 0x00, 0x00, 0x02]); // type 3: func() -> type 2
    push_sec(&mut comp, 7, &tys);

    // Component imports (instances 0..=5):
    //   0: wasi:cli/environment@0.2.0
    //   1: wasi:cli/stdout@0.2.0
    //   2: wasi:io/streams@0.2.0
    //   3: wasi:clocks/monotonic-clock@0.2.0
    //   4: wasi:io/poll@0.2.0
    //   5: wasi:random/random@0.2.0
    //   6: wasi:cli/exit@0.2.0
    let ifaces = [
        "wasi:cli/environment@0.2.0",
        "wasi:cli/stdout@0.2.0",
        "wasi:io/streams@0.2.0",
        "wasi:clocks/monotonic-clock@0.2.0",
        "wasi:io/poll@0.2.0",
        "wasi:random/random@0.2.0",
        "wasi:cli/exit@0.2.0",
    ];
    let mut imps = Vec::new();
    push_leb(&mut imps, ifaces.len() as u32);
    for iface in ifaces {
        imps.push(0x01); // interface externname
        push_str_leb(&mut imps, iface);
        imps.extend_from_slice(&[0x05, 0]); // instance type 0
    }
    push_sec(&mut comp, 10, &imps);

    // Component func aliases from imported instances (component funcs 0..=9):
    let func_aliases: &[(u32, &str)] = &[
        (0, "get-arguments"),
        (1, "get-stdout"),
        (2, "[method]output-stream.blocking-write-and-flush"),
        (2, "[resource-drop]output-stream"),
        (3, "now"),
        (3, "subscribe-duration"),
        (4, "[method]pollable.block"),
        (4, "[resource-drop]pollable"),
        (5, "get-random-u64"),
        (6, "exit-with-code"),
    ];
    let mut a1 = Vec::new();
    push_leb(&mut a1, func_aliases.len() as u32);
    for &(inst_idx, name) in func_aliases {
        a1.extend_from_slice(&[0x01, 0x00]); // sort: func, target: export
        push_leb(&mut a1, inst_idx);
        push_str_leb(&mut a1, name);
    }
    push_sec(&mut comp, 6, &a1);

    // Canons:
    //   core funcs 2..=11: canon lower func 0..=9 with memory 0 + realloc 0
    //   core func 12: canon resource.new type 1
    //   core func 13: canon resource.rep type 1
    //   core func 14: canon resource.drop type 1
    let mut canons = Vec::new();
    push_leb(&mut canons, 13);
    for fidx in 0..10u32 {
        canons.extend_from_slice(&[0x01, 0x00]); // canon lower
        push_leb(&mut canons, fidx);
        push_leb(&mut canons, 2); // 2 opts: memory 0, realloc 0
        canons.extend_from_slice(&[0x03, 0, 0x04, 0]);
    }
    canons.extend_from_slice(&[0x02, 1]); // resource.new type 1 -> core func 12
    canons.extend_from_slice(&[0x04, 1]); // resource.rep type 1 -> core func 13
    canons.extend_from_slice(&[0x03, 1]); // resource.drop type 1 -> core func 14
    push_sec(&mut comp, 8, &canons);

    // Synthetic core instances 1..=8 (FromExports) + core instance 9 (instantiate main_mod).
    let mut cis = Vec::new();
    push_leb(&mut cis, 9);
    // ci 1: environment
    cis.extend_from_slice(&[0x01, 1]);
    push_str_leb(&mut cis, "get-arguments");
    cis.extend_from_slice(&[0x00, 2]);
    // ci 2: stdout
    cis.extend_from_slice(&[0x01, 1]);
    push_str_leb(&mut cis, "get-stdout");
    cis.extend_from_slice(&[0x00, 3]);
    // ci 3: streams
    cis.extend_from_slice(&[0x01, 2]);
    push_str_leb(&mut cis, "[method]output-stream.blocking-write-and-flush");
    cis.extend_from_slice(&[0x00, 4]);
    push_str_leb(&mut cis, "[resource-drop]output-stream");
    cis.extend_from_slice(&[0x00, 5]);
    // ci 4: monotonic-clock
    cis.extend_from_slice(&[0x01, 2]);
    push_str_leb(&mut cis, "now");
    cis.extend_from_slice(&[0x00, 6]);
    push_str_leb(&mut cis, "subscribe-duration");
    cis.extend_from_slice(&[0x00, 7]);
    // ci 5: poll
    cis.extend_from_slice(&[0x01, 2]);
    push_str_leb(&mut cis, "[method]pollable.block");
    cis.extend_from_slice(&[0x00, 8]);
    push_str_leb(&mut cis, "[resource-drop]pollable");
    cis.extend_from_slice(&[0x00, 9]);
    // ci 6: random
    cis.extend_from_slice(&[0x01, 1]);
    push_str_leb(&mut cis, "get-random-u64");
    cis.extend_from_slice(&[0x00, 10]);
    // ci 7: exit
    cis.extend_from_slice(&[0x01, 1]);
    push_str_leb(&mut cis, "exit-with-code");
    cis.extend_from_slice(&[0x00, 11]);
    // ci 8: res (guest resource intrinsics)
    cis.extend_from_slice(&[0x01, 3]);
    push_str_leb(&mut cis, "new");
    cis.extend_from_slice(&[0x00, 12]);
    push_str_leb(&mut cis, "rep");
    cis.extend_from_slice(&[0x00, 13]);
    push_str_leb(&mut cis, "drop");
    cis.extend_from_slice(&[0x00, 14]);
    // ci 9: instantiate core module 1 (`main_mod`) with args!
    let inst_args: &[(&str, u32)] = &[
        ("mem", 0),
        ("wasi:cli/environment@0.2.0", 1),
        ("wasi:cli/stdout@0.2.0", 2),
        ("wasi:io/streams@0.2.0", 3),
        ("wasi:clocks/monotonic-clock@0.2.0", 4),
        ("wasi:io/poll@0.2.0", 5),
        ("wasi:random/random@0.2.0", 6),
        ("wasi:cli/exit@0.2.0", 7),
        ("res", 8),
    ];
    cis.extend_from_slice(&[0x00, 1]); // instantiate core mod 1
    push_leb(&mut cis, inst_args.len() as u32);
    for &(name, ci_idx) in inst_args {
        push_str_leb(&mut cis, name);
        cis.push(0x12);
        push_leb(&mut cis, ci_idx);
    }
    push_sec(&mut comp, 2, &cis);

    // Alias core func 15 = ci 9 :: "run"
    let mut a2 = Vec::new();
    push_leb(&mut a2, 1);
    a2.extend_from_slice(&[0x00, 0x00, 0x01, 9]);
    push_str_leb(&mut a2, "run");
    push_sec(&mut comp, 6, &a2);

    // Canon lift core func 15 as type 3 -> component func 10
    let mut lift = Vec::new();
    push_leb(&mut lift, 1);
    lift.extend_from_slice(&[0x00, 0x00, 15, 0, 3]);
    push_sec(&mut comp, 8, &lift);

    // Component instance 7 = FromExports { "run" => func 10 }
    let mut comp_inst = Vec::new();
    push_leb(&mut comp_inst, 1);
    comp_inst.push(0x01); // FromExports
    push_leb(&mut comp_inst, 1);
    comp_inst.push(0x00); // kebab name
    push_str_leb(&mut comp_inst, "run");
    comp_inst.push(0x01); // sort: func
    push_leb(&mut comp_inst, 10);
    push_sec(&mut comp, 5, &comp_inst);

    // Export "wasi:cli/run@0.2.0" = instance 7
    let mut exps = Vec::new();
    push_leb(&mut exps, 1);
    exps.push(0x01); // interface externname
    push_str_leb(&mut exps, "wasi:cli/run@0.2.0");
    exps.push(0x05); // sort: instance
    push_leb(&mut exps, 7);
    exps.push(0x00);
    push_sec(&mut comp, 11, &exps);

    let decoded = decode_component(&comp).expect("decode component");
    let plan = decoded.encode_plan().expect("encode SHCP plan");

    let (res, stdout) = run_wasi_domain(WasiRunCfg {
        mode: 1,
        export_name: "",
        payload: &plan,
        argv: vec!["hello-component".into()],
        env: vec![("ENV1".into(), "VAL1".into())],
        cwd: Some("/app".into()),
        preopen_dirs: &[],
        allow_random: true,
        fuel_budget: None,
    });
    assert_eq!(res, Ok(7));
    assert_eq!(stdout, "COMP:hello-component");
}

#[test]
fn wasi_preview1_readdir_pagination_dynamic_append_and_poll_clock_validation() {
    let dir = std::env::temp_dir().join(format!(
        "sho_wasi_p1_sec_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    for i in 0..80 {
        fs::write(dir.join(format!("entry_{i:03}.txt")), b"x").unwrap();
    }
    fs::write(dir.join("append.txt"), b"HEAD").unwrap();

    let guest = wat_bytes(
        r#"(module
          (import "wasi_snapshot_preview1" "fd_readdir" (func $fd_readdir (param i32 i32 i32 i64 i32) (result i32)))
          (import "wasi_snapshot_preview1" "path_open" (func $path_open (param i32 i32 i32 i32 i32 i64 i64 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "fd_fdstat_set_flags" (func $set_flags (param i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "fd_write" (func $fd_write (param i32 i32 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "fd_close" (func $fd_close (param i32) (result i32)))
          (import "wasi_snapshot_preview1" "poll_oneoff" (func $poll (param i32 i32 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "proc_exit" (func $proc_exit (param i32)))
          (memory (export "memory") 2)
          (data (i32.const 0x100) "append.txt")
          (data (i32.const 0x120) "_TAIL")
          (func (export "_start")
            (local $cookie i64)
            (local $used i32)
            (local $pos i32)
            (local $namelen i32)
            (local $count i32)
            (local $fd i32)

            ;; 1. Paginate fd_readdir with a small 96-byte buffer until EOF; must see >= 80 entries.
            (block $done
              (loop $lp
                (if (i32.ne (call $fd_readdir (i32.const 3) (i32.const 0x200) (i32.const 96) (local.get $cookie) (i32.const 0x180)) (i32.const 0))
                  (then (call $proc_exit (i32.const 10))))
                (local.set $used (i32.load (i32.const 0x180)))
                (br_if $done (i32.eq (local.get $used) (i32.const 0)))
                (local.set $pos (i32.const 0))
                (block $inner_done
                  (loop $inner
                    (br_if $inner_done (i32.gt_u (i32.add (local.get $pos) (i32.const 24)) (local.get $used)))
                    (local.set $namelen (i32.load (i32.add (i32.const 0x200) (i32.add (local.get $pos) (i32.const 16)))))
                    (br_if $inner_done (i32.gt_u (i32.add (i32.add (local.get $pos) (i32.const 24)) (local.get $namelen)) (local.get $used)))
                    (local.set $cookie (i64.load (i32.add (i32.const 0x200) (local.get $pos))))
                    (local.set $count (i32.add (local.get $count) (i32.const 1)))
                    (local.set $pos (i32.add (i32.add (local.get $pos) (i32.const 24)) (local.get $namelen)))
                    (br $inner)
                  )
                )
                (br_if $done (i32.lt_u (local.get $used) (i32.const 96)))
                (br $lp)
              )
            )
            (if (i32.lt_u (local.get $count) (i32.const 80))
              (then (call $proc_exit (i32.const 11))))

            ;; 2. Open append.txt WITHOUT O_APPEND, then dynamically enable FDFLAGS_APPEND (1)
            ;;    and write "_TAIL" -> file must become "HEAD_TAIL".
            (if (i32.ne (call $path_open (i32.const 3) (i32.const 0) (i32.const 0x100) (i32.const 10)
                          (i32.const 0) (i64.const 0x3fffffff) (i64.const 0x3fffffff) (i32.const 0) (i32.const 0x190)) (i32.const 0))
              (then (call $proc_exit (i32.const 12))))
            (local.set $fd (i32.load (i32.const 0x190)))
            (if (i32.ne (call $set_flags (local.get $fd) (i32.const 1)) (i32.const 0))
              (then (call $proc_exit (i32.const 13))))
            (i32.store (i32.const 0x1a0) (i32.const 0x120))
            (i32.store (i32.const 0x1a4) (i32.const 5))
            (if (i32.ne (call $fd_write (local.get $fd) (i32.const 0x1a0) (i32.const 1) (i32.const 0x1a8)) (i32.const 0))
              (then (call $proc_exit (i32.const 14))))
            (drop (call $fd_close (local.get $fd)))

            ;; 3. poll_oneoff with invalid clock_id=99 (relative, flags=0) must return ERRNO_INVAL (28) in event.error.
            (i64.store (i32.const 0x300) (i64.const 777))
            (i32.store8 (i32.const 0x308) (i32.const 0)) ;; EVENTTYPE_CLOCK
            (i32.store (i32.const 0x310) (i32.const 99)) ;; invalid clock_id
            (i64.store (i32.const 0x318) (i64.const 1000))
            (i32.store16 (i32.const 0x328) (i32.const 0)) ;; relative (no ABSTIME)
            (if (i32.ne (call $poll (i32.const 0x300) (i32.const 0x400) (i32.const 1) (i32.const 0x480)) (i32.const 0))
              (then (call $proc_exit (i32.const 15))))
            (if (i32.ne (i32.load16_u (i32.const 0x408)) (i32.const 28)) ;; ERRNO_INVAL
              (then (call $proc_exit (i32.const 16))))

            (call $proc_exit (i32.const 0))
          )
        )"#,
    );

    let (res, _) = run_wasi_domain(WasiRunCfg {
        mode: 0,
        export_name: "_start",
        payload: &guest,
        argv: vec!["p1_sec".into()],
        env: vec![],
        cwd: None,
        preopen_dirs: &[(&dir, false, "/work")],
        allow_random: false,
        fuel_budget: None,
    });
    let appended = fs::read_to_string(dir.join("append.txt")).unwrap();
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(res, Ok(0));
    assert_eq!(appended, "HEAD_TAIL");
}

#[test]
fn component_model_reentrant_dtor_and_resource_type_confusion_rejection() {
    // Core mod 0: defines memory, exports `dtor` which RE-ENTRANTLY calls `wasi:clocks/monotonic-clock#now`!
    let dtor_mod = wat_bytes(
        r#"(module
          (import "clk" "now" (func $now (result i64)))
          (memory (export "memory") 1)
          (func (export "dtor") (param i32)
            (if (i64.gt_u (call $now) (i64.const 0))
              (then (i32.store (i32.const 0x20) (local.get 0))))
          )
        )"#,
    );
    // Core mod 1: exercises re-entrant dtor, then (when `trigger_bad == 1`) tries to drop a stdout handle via guest dtor.
    let main_mod = |trigger_bad: i32| {
        wat_bytes(&format!(
            r#"(module
              (import "mem" "memory" (memory 1))
              (import "stdout" "get-stdout" (func $get_stdout (result i32)))
              (import "res" "new" (func $res_new (param i32) (result i32)))
              (import "res" "drop" (func $res_drop (param i32)))
              (func (export "run") (result i32)
                (local $rh i32)
                (local $out i32)
                (local.set $rh (call $res_new (i32.const 99)))
                (call $res_drop (local.get $rh))
                (if (i32.ne (i32.load (i32.const 0x20)) (i32.const 99))
                  (then (return (i32.const 1))))
                (if (i32.const {trigger_bad})
                  (then
                    (local.set $out (call $get_stdout))
                    ;; Type confusion attempt: pass host output-stream handle to guest resource.drop!
                    (call $res_drop (local.get $out))
                  )
                )
                (i32.const 0)
              )
            )"#
        ))
    };

    let build_comp = |trigger_bad: i32| {
        let mut comp = COMPONENT_PREAMBLE.to_vec();
        push_sec(&mut comp, 1, &dtor_mod);
        push_sec(&mut comp, 1, &main_mod(trigger_bad));

        // Types: 0=instance{}, 1=result, 2=func()->result
        let mut tys = vec![3, 0x42, 0, 0x6a, 0, 0, 0x40, 0, 0, 1];
        push_sec(&mut comp, 7, &tys);
        tys.clear();

        // Imports: inst 0 = wasi:clocks/monotonic-clock@0.2.0, inst 1 = wasi:cli/stdout@0.2.0
        let mut imps = vec![2];
        for iface in ["wasi:clocks/monotonic-clock@0.2.0", "wasi:cli/stdout@0.2.0"] {
            imps.push(0x01);
            push_str_leb(&mut imps, iface);
            imps.extend_from_slice(&[0x05, 0]);
        }
        push_sec(&mut comp, 10, &imps);

        // Component func aliases: func 0 = now, func 1 = get-stdout
        let mut fa = vec![2, 0x01, 0x00, 0];
        push_str_leb(&mut fa, "now");
        fa.extend_from_slice(&[0x01, 0x00, 1]);
        push_str_leb(&mut fa, "get-stdout");
        push_sec(&mut comp, 6, &fa);

        // Lower func 0 (now) -> core func 0; lower func 1 (get-stdout) -> core func 1
        push_sec(&mut comp, 8, &[2, 0x01, 0x00, 0, 0, 0x01, 0x00, 1, 0]);

        // Core instance 0 = { "now" => core func 0 }
        // Core instance 1 = instantiate mod 0 with { "clk" => ci 0 }
        let mut ci = vec![2, 0x01, 1];
        push_str_leb(&mut ci, "now");
        ci.extend_from_slice(&[0x00, 0]);
        ci.extend_from_slice(&[0x00, 0, 1]);
        push_str_leb(&mut ci, "clk");
        ci.extend_from_slice(&[0x12, 0]);
        push_sec(&mut comp, 2, &ci);

        // Core alias from ci 1: core func 2 = "dtor"
        let mut ca = vec![1, 0x00, 0x00, 0x01, 1];
        push_str_leb(&mut ca, "dtor");
        push_sec(&mut comp, 6, &ca);

        // Type 3 = resource (rep=i32, dtor=core func 2)
        push_sec(&mut comp, 7, &[1, 0x3f, 0x7f, 0x01, 2]);

        // Canon resource.new(3) -> core func 3; resource.drop(3) -> core func 4
        push_sec(&mut comp, 8, &[2, 0x02, 3, 0x03, 3]);

        // Core instance 2 = { "get-stdout" => core func 1 }
        // Core instance 3 = { "new" => core func 3, "drop" => core func 4 }
        // Core instance 4 = instantiate mod 1 with { mem=>1, stdout=>2, res=>3 }
        let mut ci2 = vec![3, 0x01, 1];
        push_str_leb(&mut ci2, "get-stdout");
        ci2.extend_from_slice(&[0x00, 1]);
        ci2.extend_from_slice(&[0x01, 2]);
        push_str_leb(&mut ci2, "new");
        ci2.extend_from_slice(&[0x00, 3]);
        push_str_leb(&mut ci2, "drop");
        ci2.extend_from_slice(&[0x00, 4]);
        ci2.extend_from_slice(&[0x00, 1, 3]);
        for &(n, idx) in &[("mem", 1u8), ("stdout", 2), ("res", 3)] {
            push_str_leb(&mut ci2, n);
            ci2.extend_from_slice(&[0x12, idx]);
        }
        push_sec(&mut comp, 2, &ci2);

        // Core func 5 = ci 4 :: "run"
        let mut ca2 = vec![1, 0x00, 0x00, 0x01, 4];
        push_str_leb(&mut ca2, "run");
        push_sec(&mut comp, 6, &ca2);

        // Canon lift core func 5 as type 2 -> component func 2
        push_sec(&mut comp, 8, &[1, 0x00, 0x00, 5, 0, 2]);

        // Export "run" = func 2
        let mut ex = vec![1, 0x00];
        push_str_leb(&mut ex, "run");
        ex.extend_from_slice(&[0x01, 2, 0x00]);
        push_sec(&mut comp, 11, &ex);

        decode_component(&comp)
            .expect("decode")
            .encode_plan()
            .expect("plan")
    };

    // 1. Re-entrant guest dtor calling monotonic-clock.now succeeds with zero RefCell conflict!
    let (ok_res, _) = run_wasi_domain(WasiRunCfg {
        mode: 1,
        export_name: "run",
        payload: &build_comp(0),
        argv: vec![],
        env: vec![],
        cwd: None,
        preopen_dirs: &[],
        allow_random: false,
        fuel_budget: None,
    });
    assert_eq!(ok_res, Ok(0));

    // 2. Dropping a host stdout stream handle through a guest resource.drop MUST fail!
    let (bad_res, _) = run_wasi_domain(WasiRunCfg {
        mode: 1,
        export_name: "run",
        payload: &build_comp(1),
        argv: vec![],
        env: vec![],
        cwd: None,
        preopen_dirs: &[],
        allow_random: false,
        fuel_budget: None,
    });
    assert!(
        bad_res.is_err(),
        "expected resource type mismatch error, got {bad_res:?}"
    );
}

#[test]
fn wasi_preview1_edge_case_regressions() {
    let dir = std::env::temp_dir().join(format!(
        "sho_wasi_ext_p1_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let ro = dir.join("ro");
    let rw = dir.join("rw");
    fs::create_dir_all(&ro).unwrap();
    fs::create_dir_all(&rw).unwrap();
    fs::write(ro.join("data.txt"), b"HELLO_RO").unwrap();

    // 1. Rust File::open-style rights on RO preopen + lstat(".") + abs symlink rejection + DSYNC/RSYNC.
    let guest = wat_bytes(
        r#"(module
          (import "wasi_snapshot_preview1" "path_open" (func $open (param i32 i32 i32 i32 i32 i64 i64 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "fd_read" (func $read (param i32 i32 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "fd_write" (func $write (param i32 i32 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "fd_close" (func $close (param i32) (result i32)))
          (import "wasi_snapshot_preview1" "path_filestat_get" (func $pstat (param i32 i32 i32 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "path_symlink" (func $symlink (param i32 i32 i32 i32 i32) (result i32)))
          (import "wasi_snapshot_preview1" "proc_exit" (func $exit (param i32)))
          (memory (export "memory") 1)
          (data (i32.const 0x100) "data.txt")
          (data (i32.const 0x110) ".")
          (data (i32.const 0x120) "/etc/passwd")
          (data (i32.const 0x140) "abs_sym")
          (data (i32.const 0x150) "sync.txt")
          (data (i32.const 0x160) "DURABLE")
          (func (export "_start")
            (local $fd i32)
            ;; fd 3 = /ro (readonly), fd 4 = /rw (writable)
            ;; 1. Rust File::open passes RIGHT_FD_READ(2) | RIGHT_FD_SYNC(16) | RIGHT_FD_FILESTAT_SET_TIMES(1<<23) on RO preopen!
            (if (i32.ne (call $open (i32.const 3) (i32.const 1) (i32.const 0x100) (i32.const 8)
                          (i32.const 0) (i64.const 0x00800012) (i64.const 0) (i32.const 0) (i32.const 0x200)) (i32.const 0))
              (then (call $exit (i32.const 1))))
            (local.set $fd (i32.load (i32.const 0x200)))
            (i32.store (i32.const 0x210) (i32.const 0x300))
            (i32.store (i32.const 0x214) (i32.const 16))
            (if (i32.ne (call $read (local.get $fd) (i32.const 0x210) (i32.const 1) (i32.const 0x218)) (i32.const 0))
              (then (call $exit (i32.const 2))))
            (if (i32.ne (i32.load (i32.const 0x218)) (i32.const 8))
              (then (call $exit (i32.const 3))))
            (drop (call $close (local.get $fd)))

            ;; 2. lstat(".") (lookupflags=0) on preopen root succeeds and returns FILETYPE_DIRECTORY (3).
            (if (i32.ne (call $pstat (i32.const 3) (i32.const 0) (i32.const 0x110) (i32.const 1) (i32.const 0x340)) (i32.const 0))
              (then (call $exit (i32.const 4))))
            (if (i32.ne (i32.load8_u (i32.const 0x350)) (i32.const 3))
              (then (call $exit (i32.const 5))))

            ;; 3. path_symlink with absolute target MUST fail with ERRNO_NOTCAPABLE (76).
            (if (i32.ne (call $symlink (i32.const 0x120) (i32.const 11) (i32.const 4) (i32.const 0x140) (i32.const 7)) (i32.const 76))
              (then (call $exit (i32.const 6))))

            ;; 4. FDFLAGS_RSYNC (8) MUST return ERRNO_NOTSUP (58).
            (if (i32.ne (call $open (i32.const 4) (i32.const 0) (i32.const 0x150) (i32.const 8)
                          (i32.const 1) (i64.const 0x3fffffff) (i64.const 0) (i32.const 8) (i32.const 0x200)) (i32.const 58))
              (then (call $exit (i32.const 7))))

            ;; 5. FDFLAGS_DSYNC (2) opens and flushes write via OP_FS_FSYNC cleanly.
            (if (i32.ne (call $open (i32.const 4) (i32.const 0) (i32.const 0x150) (i32.const 8)
                          (i32.const 1) (i64.const 0x3fffffff) (i64.const 0) (i32.const 2) (i32.const 0x200)) (i32.const 0))
              (then (call $exit (i32.const 8))))
            (local.set $fd (i32.load (i32.const 0x200)))
            (i32.store (i32.const 0x210) (i32.const 0x160))
            (i32.store (i32.const 0x214) (i32.const 7))
            (if (i32.ne (call $write (local.get $fd) (i32.const 0x210) (i32.const 1) (i32.const 0x218)) (i32.const 0))
              (then (call $exit (i32.const 9))))
            (drop (call $close (local.get $fd)))
            (call $exit (i32.const 0))
          )
        )"#,
    );
    let (res, _) = run_wasi_domain(WasiRunCfg {
        mode: 0,
        export_name: "_start",
        payload: &guest,
        argv: vec!["ext_p1".into()],
        env: vec![],
        cwd: None,
        preopen_dirs: &[(&ro, true, "/ro"), (&rw, false, "/rw")],
        allow_random: false,
        fuel_budget: None,
    });
    assert_eq!(res, Ok(0));
    assert_eq!(fs::read_to_string(rw.join("sync.txt")).unwrap(), "DURABLE");
    let _ = fs::remove_dir_all(&dir);

    // 2. Reactor module: calling `check` invokes `_initialize` first!
    let reactor = wat_bytes(
        r#"(module
          (import "wasi_snapshot_preview1" "proc_exit" (func $exit (param i32)))
          (memory (export "memory") 1)
          (global $inited (mut i32) (i32.const 0))
          (func (export "_initialize")
            (global.set $inited (i32.const 1))
          )
          (func (export "check")
            (if (i32.ne (global.get $inited) (i32.const 1))
              (then (call $exit (i32.const 1))))
            (call $exit (i32.const 0))
          )
        )"#,
    );
    let (r_res, _) = run_wasi_domain(WasiRunCfg {
        mode: 0,
        export_name: "check",
        payload: &reactor,
        argv: vec![],
        env: vec![],
        cwd: None,
        preopen_dirs: &[],
        allow_random: false,
        fuel_budget: None,
    });
    assert_eq!(r_res, Ok(0));

    // 3. WASI 0.1 module whose `(start)` calls `proc_exit(42)` returns Ok(42).
    let start_mod = wat_bytes(
        r#"(module
          (import "wasi_snapshot_preview1" "proc_exit" (func $exit (param i32)))
          (memory (export "memory") 1)
          (func $begin (call $exit (i32.const 42)))
          (start $begin)
          (func (export "_start"))
        )"#,
    );
    let (s_res, _) = run_wasi_domain(WasiRunCfg {
        mode: 0,
        export_name: "_start",
        payload: &start_mod,
        argv: vec![],
        env: vec![],
        cwd: None,
        preopen_dirs: &[],
        allow_random: false,
        fuel_budget: None,
    });
    assert_eq!(s_res, Ok(42));
}

#[test]
fn component_model_edge_case_regressions() {
    // Tests:
    // 1. Standard `canon resource.drop` on an imported host `output-stream` type!
    // 2. `wasi:cli/terminal-stdout#get-terminal-stdout` + `wasi:random/insecure` + `write-zeroes`.
    // 3. Exporting a non-result `func() -> u32` returning 42 exits Ok(0), not Ok(1).
    // 4. Misspelled export_name fails instead of falling back to `run`.
    let mem_mod = wat_bytes(
        r#"(module
          (memory (export "memory") 1)
        )"#,
    );
    let main_mod = wat_bytes(
        r#"(module
          (import "mem" "memory" (memory 1))
          (import "stdout" "get-stdout" (func $get_stdout (result i32)))
          (import "streams" "drop-out" (func $drop_out (param i32)))
          (import "streams" "write-zeroes" (func $write_zeroes (param i32 i64 i32)))
          (import "term" "get-terminal-stdout" (func $get_term (param i32)))
          (import "insec" "get-insecure-random-u64" (func $insec_u64 (result i64)))
          (func (export "answer") (result i32)
            (local $out i32)
            ;; get-terminal-stdout writes None (discriminant 0) at 0x100
            (i32.store (i32.const 0x100) (i32.const 99))
            (call $get_term (i32.const 0x100))
            (if (i32.ne (i32.load8_u (i32.const 0x100)) (i32.const 0))
              (then (unreachable)))
            ;; insecure random u64 works
            (drop (call $insec_u64))
            ;; get-stdout + write-zeroes(0) + standard `canon resource.drop` on host type!
            (local.set $out (call $get_stdout))
            (call $write_zeroes (local.get $out) (i64.const 0) (i32.const 0x120))
            (if (i32.ne (i32.load8_u (i32.const 0x120)) (i32.const 0))
              (then (unreachable)))
            (call $drop_out (local.get $out))
            (i32.const 42)
          )
        )"#,
    );

    let mut comp = COMPONENT_PREAMBLE.to_vec();
    push_sec(&mut comp, 1, &mem_mod);
    push_sec(&mut comp, 1, &main_mod);

    // Core instance 0 = instantiate mod 0 (mem_mod)
    push_sec(&mut comp, 2, &[1, 0x00, 0, 0]);

    // Core memory 0 = ci 0 :: "memory"
    let mut a0 = vec![1, 0x00, 0x02, 0x01, 0];
    push_str_leb(&mut a0, "memory");
    push_sec(&mut comp, 6, &a0);

    // Types: 0=instance{}, 1=func() -> u32 (0x79)
    push_sec(&mut comp, 7, &[2, 0x42, 0, 0x40, 0x00, 0x00, 0x79]);

    // Imports:
    //   inst 0: wasi:cli/stdout@0.2.0
    //   inst 1: wasi:io/streams@0.2.0
    //   inst 2: wasi:cli/terminal-stdout@0.2.0
    //   inst 3: wasi:random/insecure@0.2.0
    let mut imps = vec![4];
    for iface in [
        "wasi:cli/stdout@0.2.0",
        "wasi:io/streams@0.2.0",
        "wasi:cli/terminal-stdout@0.2.0",
        "wasi:random/insecure@0.2.0",
    ] {
        imps.push(0x01);
        push_str_leb(&mut imps, iface);
        imps.extend_from_slice(&[0x05, 0]);
    }
    push_sec(&mut comp, 10, &imps);

    // Aliases:
    //   comp func 0 = inst 0 :: "get-stdout"
    //   comp func 1 = inst 1 :: "[method]output-stream.write-zeroes"
    //   comp type 2 = inst 1 :: "output-stream"  <-- standard resource type alias!
    //   comp func 2 = inst 2 :: "get-terminal-stdout"
    //   comp func 3 = inst 3 :: "get-insecure-random-u64"
    let mut a1 = vec![5];
    a1.extend_from_slice(&[0x01, 0x00, 0]);
    push_str_leb(&mut a1, "get-stdout");
    a1.extend_from_slice(&[0x01, 0x00, 1]);
    push_str_leb(&mut a1, "[method]output-stream.write-zeroes");
    a1.extend_from_slice(&[0x03, 0x00, 1]);
    push_str_leb(&mut a1, "output-stream");
    a1.extend_from_slice(&[0x01, 0x00, 2]);
    push_str_leb(&mut a1, "get-terminal-stdout");
    a1.extend_from_slice(&[0x01, 0x00, 3]);
    push_str_leb(&mut a1, "get-insecure-random-u64");
    push_sec(&mut comp, 6, &a1);

    // Canons:
    //   core func 0: lower func 0 (get-stdout)
    //   core func 1: lower func 1 (write-zeroes) with memory 0
    //   core func 2: canon resource.drop type 2 (output-stream!)
    //   core func 3: lower func 2 (get-terminal-stdout) with memory 0
    //   core func 4: lower func 3 (get-insecure-random-u64)
    push_sec(
        &mut comp,
        8,
        &[
            5, 0x01, 0x00, 0, 0, 0x01, 0x00, 1, 1, 0x03, 0, 0x03, 2, 0x01, 0x00, 2, 1, 0x03, 0,
            0x01, 0x00, 3, 0,
        ],
    );

    // Core instances:
    //   ci 1 = { "get-stdout" => cf 0 }
    //   ci 2 = { "drop-out" => cf 2, "write-zeroes" => cf 1 }
    //   ci 3 = { "get-terminal-stdout" => cf 3 }
    //   ci 4 = { "get-insecure-random-u64" => cf 4 }
    //   ci 5 = instantiate mod 1
    let mut cis = vec![5];
    cis.extend_from_slice(&[0x01, 1]);
    push_str_leb(&mut cis, "get-stdout");
    cis.extend_from_slice(&[0x00, 0]);
    cis.extend_from_slice(&[0x01, 2]);
    push_str_leb(&mut cis, "drop-out");
    cis.extend_from_slice(&[0x00, 2]);
    push_str_leb(&mut cis, "write-zeroes");
    cis.extend_from_slice(&[0x00, 1]);
    cis.extend_from_slice(&[0x01, 1]);
    push_str_leb(&mut cis, "get-terminal-stdout");
    cis.extend_from_slice(&[0x00, 3]);
    cis.extend_from_slice(&[0x01, 1]);
    push_str_leb(&mut cis, "get-insecure-random-u64");
    cis.extend_from_slice(&[0x00, 4]);
    cis.extend_from_slice(&[0x00, 1, 5]);
    for &(n, idx) in &[
        ("mem", 0u8),
        ("stdout", 1),
        ("streams", 2),
        ("term", 3),
        ("insec", 4),
    ] {
        push_str_leb(&mut cis, n);
        cis.extend_from_slice(&[0x12, idx]);
    }
    push_sec(&mut comp, 2, &cis);

    // Core func 5 = ci 5 :: "answer"
    let mut a2 = vec![1, 0x00, 0x00, 0x01, 5];
    push_str_leb(&mut a2, "answer");
    push_sec(&mut comp, 6, &a2);

    // Canon lift core func 5 as type 1 (func() -> u32) -> comp func 4
    push_sec(&mut comp, 8, &[1, 0x00, 0x00, 5, 0, 1]);

    // Export "answer" = comp func 4, and "run" = comp func 4
    let mut exps = vec![2, 0x00];
    push_str_leb(&mut exps, "answer");
    exps.extend_from_slice(&[0x01, 4, 0x00, 0x00]);
    push_str_leb(&mut exps, "run");
    exps.extend_from_slice(&[0x01, 4, 0x00]);
    push_sec(&mut comp, 11, &exps);

    let plan = decode_component(&comp)
        .expect("decode")
        .encode_plan()
        .expect("plan");

    // Non-result `answer() -> u32` returning 42 MUST exit Ok(0), not Ok(1)!
    let (res, _) = run_wasi_domain(WasiRunCfg {
        mode: 1,
        export_name: "answer",
        payload: &plan,
        argv: vec![],
        env: vec![],
        cwd: None,
        preopen_dirs: &[],
        allow_random: true,
        fuel_budget: None,
    });
    assert_eq!(res, Ok(0));

    // Misspelled export_name MUST error instead of silently running `run`!
    let (bad, _) = run_wasi_domain(WasiRunCfg {
        mode: 1,
        export_name: "answre",
        payload: &plan,
        argv: vec![],
        env: vec![],
        cwd: None,
        preopen_dirs: &[],
        allow_random: true,
        fuel_budget: None,
    });
    assert!(bad.is_err(), "expected missing export error, got {bad:?}");
}

#[test]
fn component_model_nested_composition_and_cross_component_canonical_abi() {
    // Nested Component B ("provider"):
    // - Uses UTF-8 canonical encoding
    // - Exports:
    //   * `init() -> ()` (invoked via Component `start` section!)
    //   * `greet(s: string) -> string`: prepends "hi:" to input string in B's memory
    //   * `sum_rec(r: record { a: u32, b: u64 }) -> u64`: returns (a as u64) + b + init_flag + post_ret_count
    //   * `post_greet(ptr: i32)`: increments post_ret_count when called as post-return
    let provider_core = wat_bytes(
        r#"(module
          (memory (export "memory") 1)
          (global $bump (mut i32) (i32.const 0x2000))
          (global $init_flag (mut i32) (i32.const 0))
          (global $post_ret_calls (mut i32) (i32.const 0))
          (data (i32.const 0x0100) "hi:")

          (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32)
            (local $p i32)
            (local $align i32)
            (local.set $align (local.get 2))
            (if (i32.le_u (local.get $align) (i32.const 1)) (then (local.set $align (i32.const 1))))
            (local.set $p (i32.and (i32.add (global.get $bump) (i32.sub (local.get $align) (i32.const 1))) (i32.sub (i32.const 0) (local.get $align))))
            (global.set $bump (i32.add (local.get $p) (local.get 3)))
            (local.get $p)
          )

          (func (export "init")
            (global.set $init_flag (i32.const 1))
          )

          (func (export "greet") (param $ptr i32) (param $len i32) (result i32)
            ;; Build "hi:" + input at 0x0400, store (ptr, len) pair at 0x0300 and return 0x0300.
            (memory.copy (i32.const 0x0400) (i32.const 0x0100) (i32.const 3))
            (memory.copy (i32.const 0x0403) (local.get $ptr) (local.get $len))
            (i32.store (i32.const 0x0300) (i32.const 0x0400))
            (i32.store (i32.const 0x0304) (i32.add (local.get $len) (i32.const 3)))
            (i32.const 0x0300)
          )

          (func (export "post_greet") (param i32)
            (global.set $post_ret_calls (i32.add (global.get $post_ret_calls) (i32.const 1)))
          )

          (func (export "sum_rec") (param $a i32) (param $b i64) (result i64)
            (i64.add
              (i64.add (i64.extend_i32_u (local.get $a)) (local.get $b))
              (i64.extend_i32_u (i32.add (global.get $init_flag) (global.get $post_ret_calls)))
            )
          )
        )"#,
    );

    let mut comp_b = COMPONENT_PREAMBLE.to_vec();
    push_sec(&mut comp_b, 1, &provider_core); // core mod 0
    push_sec(&mut comp_b, 2, &[1, 0x00, 0, 0]); // core inst 0

    // Core aliases from core inst 0:
    //   mem 0 = "memory"
    //   cf 0 = "cabi_realloc", cf 1 = "init", cf 2 = "greet", cf 3 = "post_greet", cf 4 = "sum_rec"
    let mut b_ca = vec![6];
    b_ca.extend_from_slice(&[0x00, 0x02, 0x01, 0]);
    push_str_leb(&mut b_ca, "memory");
    for name in ["cabi_realloc", "init", "greet", "post_greet", "sum_rec"] {
        b_ca.extend_from_slice(&[0x00, 0x00, 0x01, 0]);
        push_str_leb(&mut b_ca, name);
    }
    push_sec(&mut comp_b, 6, &b_ca);

    // Alias outer record type (count=1, idx=0) -> comp type 0!
    push_sec(&mut comp_b, 6, &[1, 0x03, 0x02, 1, 0]);

    // Comp types:
    //   type 1: func () -> ()
    //   type 2: func (s: string) -> string
    //   type 3: func (r: type 0) -> u64
    let mut b_tys = vec![3];
    // type 1: func () -> none
    b_tys.extend_from_slice(&[0x40, 0x00, 0x01, 0x00]);
    // type 2: func (s: string) -> string
    b_tys.extend_from_slice(&[0x40, 0x01]);
    push_str_leb(&mut b_tys, "s");
    b_tys.extend_from_slice(&[0x73, 0x00, 0x73]);
    // type 3: func (r: type 0) -> u64
    b_tys.extend_from_slice(&[0x40, 0x01]);
    push_str_leb(&mut b_tys, "r");
    b_tys.extend_from_slice(&[0x00, 0x00, 0x77]);
    push_sec(&mut comp_b, 7, &b_tys);

    // Canons:
    //   comp func 0: lift cf 1 (init) as type 1
    //   comp func 1: lift cf 2 (greet) with [utf8, mem 0, realloc cf 0, post-return cf 3] as type 2
    //   comp func 2: lift cf 4 (sum_rec) as type 3
    push_sec(
        &mut comp_b,
        8,
        &[
            3, 0x00, 0x00, 1, 0, 1, 0x00, 0x00, 2, 4, 0x00, 0x03, 0, 0x04, 0, 0x05, 3, 2, 0x00,
            0x00, 4, 0, 3,
        ],
    );

    // Component `start` section: invoke comp func 0 (`init`), 0 args, 0 results.
    push_sec(&mut comp_b, 9, &[0, 0, 0]);

    // Exports: "greet" = func 1, "sum-rec" = func 2
    let mut b_exps = vec![2, 0x00];
    push_str_leb(&mut b_exps, "greet");
    b_exps.extend_from_slice(&[0x01, 1, 0x00, 0x00]);
    push_str_leb(&mut b_exps, "sum-rec");
    b_exps.extend_from_slice(&[0x01, 2, 0x00]);
    push_sec(&mut comp_b, 11, &b_exps);

    // Nested Component A ("consumer"):
    // - Imports "provider" instance with `greet` and `sum-rec`
    // - Uses UTF-16 canonical encoding when lowering `greet` (proving UTF-16 <-> UTF-8 transcoding!)
    // - Calls `greet("sho")` -> expects UTF-16 "hi:sho" (6 code units = 12 bytes)
    // - Calls `sum-rec({ a: 100, b: 200 })` -> expects 100 + 200 + 1 (init) + 1 (post_return) = 302!
    let mem_shim = wat_bytes(
        r#"(module
          (memory (export "memory") 1)
          (global $bump (mut i32) (i32.const 0x4000))
          (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32)
            (local $p i32)
            (local $align i32)
            (local.set $align (local.get 2))
            (if (i32.le_u (local.get $align) (i32.const 1)) (then (local.set $align (i32.const 1))))
            (local.set $p (i32.and (i32.add (global.get $bump) (i32.sub (local.get $align) (i32.const 1))) (i32.sub (i32.const 0) (local.get $align))))
            (global.set $bump (i32.add (local.get $p) (local.get 3)))
            (local.get $p)
          )
        )"#,
    );

    let consumer_core = wat_bytes(
        r#"(module
          (import "mem" "memory" (memory 1))
          (import "prov" "greet" (func $greet (param i32 i32 i32)))
          (import "prov" "sum-rec" (func $sum_rec (param i32 i64) (result i64)))
          ;; UTF-16LE "sho" at 0x0100
          (data (i32.const 0x0100) "\73\00\68\00\6f\00")
          (func (export "run") (result i32)
            (local $p i32)
            (local $l i32)
            (call $greet (i32.const 0x0100) (i32.const 3) (i32.const 0x0200))
            (local.set $p (i32.load (i32.const 0x0200)))
            (local.set $l (i32.load (i32.const 0x0204)))
            (if (i32.ne (local.get $l) (i32.const 6)) (then (return (i32.const 1))))
            (if (i32.ne (i32.load16_u (local.get $p)) (i32.const 104)) (then (return (i32.const 2))))
            (if (i32.ne (i32.load16_u (i32.add (local.get $p) (i32.const 2))) (i32.const 105)) (then (return (i32.const 3))))
            (if (i32.ne (i32.load16_u (i32.add (local.get $p) (i32.const 4))) (i32.const 58)) (then (return (i32.const 4))))
            (if (i32.ne (i32.load16_u (i32.add (local.get $p) (i32.const 6))) (i32.const 115)) (then (return (i32.const 5))))
            (if (i32.ne (i32.load16_u (i32.add (local.get $p) (i32.const 8))) (i32.const 104)) (then (return (i32.const 6))))
            (if (i32.ne (i32.load16_u (i32.add (local.get $p) (i32.const 10))) (i32.const 111)) (then (return (i32.const 7))))
            (if (i64.ne (call $sum_rec (i32.const 100) (i64.const 200)) (i64.const 302))
              (then (return (i32.const 8))))
            (i32.const 0)
          )
        )"#,
    );

    let mut comp_a = COMPONENT_PREAMBLE.to_vec();
    push_sec(&mut comp_a, 1, &mem_shim); // core mod 0
    push_sec(&mut comp_a, 1, &consumer_core); // core mod 1
    push_sec(&mut comp_a, 2, &[1, 0x00, 0, 0]); // core inst 0 (mem_shim)

    // Core aliases from core inst 0: mem 0 = "memory", cf 0 = "cabi_realloc"
    let mut a_ca = vec![2];
    a_ca.extend_from_slice(&[0x00, 0x02, 0x01, 0]);
    push_str_leb(&mut a_ca, "memory");
    a_ca.extend_from_slice(&[0x00, 0x00, 0x01, 0]);
    push_str_leb(&mut a_ca, "cabi_realloc");
    push_sec(&mut comp_a, 6, &a_ca);

    // Types in A: type 0 = instance{}, type 1 = result<_, _>, type 2 = func() -> type 1
    push_sec(
        &mut comp_a,
        7,
        &[3, 0x42, 0, 0x6a, 0x00, 0x00, 0x40, 0x00, 0x00, 0x01],
    );

    // Import "provider" (instance, type 0) -> comp inst 0
    let mut a_imp = vec![1, 0x00];
    push_str_leb(&mut a_imp, "provider");
    a_imp.extend_from_slice(&[0x05, 0]);
    push_sec(&mut comp_a, 10, &a_imp);

    // Aliases from comp inst 0: func 0 = "greet", func 1 = "sum-rec"
    let mut a_al = vec![2];
    a_al.extend_from_slice(&[0x01, 0x00, 0]);
    push_str_leb(&mut a_al, "greet");
    a_al.extend_from_slice(&[0x01, 0x00, 0]);
    push_str_leb(&mut a_al, "sum-rec");
    push_sec(&mut comp_a, 6, &a_al);

    // Lower comp func 0 (greet) with [utf16 (0x01), mem 0, realloc cf 0] -> cf 1
    // Lower comp func 1 (sum-rec) with [] -> cf 2
    push_sec(
        &mut comp_a,
        8,
        &[
            2, 0x01, 0x00, 0, 3, 0x01, 0x03, 0, 0x04, 0, 0x01, 0x00, 1, 0,
        ],
    );

    // Core inst 1 = { "greet" => cf 1, "sum-rec" => cf 2 }
    // Core inst 2 = instantiate core mod 1 with { "mem" => ci 0, "prov" => ci 1 }
    let mut a_ci = vec![2, 0x01, 2];
    push_str_leb(&mut a_ci, "greet");
    a_ci.extend_from_slice(&[0x00, 1]);
    push_str_leb(&mut a_ci, "sum-rec");
    a_ci.extend_from_slice(&[0x00, 2]);
    a_ci.extend_from_slice(&[0x00, 1, 2]);
    push_str_leb(&mut a_ci, "mem");
    a_ci.extend_from_slice(&[0x12, 0]);
    push_str_leb(&mut a_ci, "prov");
    a_ci.extend_from_slice(&[0x12, 1]);
    push_sec(&mut comp_a, 2, &a_ci);

    // Alias cf 3 = core inst 2 :: "run"
    let mut a_r = vec![1, 0x00, 0x00, 0x01, 2];
    push_str_leb(&mut a_r, "run");
    push_sec(&mut comp_a, 6, &a_r);

    // Lift cf 3 as type 2 -> comp func 2
    push_sec(&mut comp_a, 8, &[1, 0x00, 0x00, 3, 0, 2]);

    // Export "run" = comp func 2
    let mut a_ex = vec![1, 0x00];
    push_str_leb(&mut a_ex, "run");
    a_ex.extend_from_slice(&[0x01, 2, 0x00]);
    push_sec(&mut comp_a, 11, &a_ex);

    // Root Component:
    // - Type 0: record { a: u32, b: u64 } (aliased via Outer by comp_b!)
    // - Nested Component 0 = comp_b
    // - Nested Component 1 = comp_a
    // - Instance 0 = instantiate comp 0 with {}
    // - Instance 1 = instantiate comp 1 with { "provider" => instance 0 }
    // - Alias comp func 0 = instance 1 :: "run"
    // - Export "run" = comp func 0
    let mut root = COMPONENT_PREAMBLE.to_vec();
    let mut r_ty = vec![1, 0x72, 2]; // record with 2 fields
    push_str_leb(&mut r_ty, "a");
    r_ty.push(0x79); // u32
    push_str_leb(&mut r_ty, "b");
    r_ty.push(0x77); // u64
    push_sec(&mut root, 7, &r_ty);
    push_sec(&mut root, 4, &comp_b);
    push_sec(&mut root, 4, &comp_a);

    let mut r_inst = vec![2];
    // inst 0: instantiate comp 0 with 0 args
    r_inst.extend_from_slice(&[0x00, 0, 0]);
    // inst 1: instantiate comp 1 with 1 arg ("provider", sort=instance(0x05), idx=0)
    r_inst.extend_from_slice(&[0x00, 1, 1]);
    push_str_leb(&mut r_inst, "provider");
    r_inst.extend_from_slice(&[0x05, 0]);
    push_sec(&mut root, 5, &r_inst);

    // Alias comp func 0 = inst 1 :: "run"
    let mut r_al = vec![1, 0x01, 0x00, 1];
    push_str_leb(&mut r_al, "run");
    push_sec(&mut root, 6, &r_al);

    // Export "run" = comp func 0
    let mut r_ex = vec![1, 0x00];
    push_str_leb(&mut r_ex, "run");
    r_ex.extend_from_slice(&[0x01, 0, 0x00]);
    push_sec(&mut root, 11, &r_ex);

    let plan = decode_component(&root)
        .expect("decode composed root component")
        .encode_plan()
        .expect("encode SHCP v2 plan");

    let (res, _) = run_wasi_domain(WasiRunCfg {
        mode: 1,
        export_name: "",
        payload: &plan,
        argv: vec![],
        env: vec![],
        cwd: None,
        preopen_dirs: &[],
        allow_random: false,
        fuel_budget: None,
    });
    assert_eq!(res, Ok(0), "nested cross-component call failed: {res:?}");
}

#[test]
fn component_model_wasi_filesystem_preopens_io_and_sandbox() {
    let base = std::env::temp_dir().join(format!(
        "shoken_wasi_p2_fs_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let rw_dir = base.join("rw");
    let ro_dir = base.join("ro");
    fs::create_dir_all(&rw_dir).unwrap();
    fs::create_dir_all(&ro_dir).unwrap();
    fs::write(ro_dir.join("ro.txt"), b"readonly").unwrap();

    let mem_shim = wat_bytes(
        r#"(module
          (memory (export "memory") 1)
          (global $bump (mut i32) (i32.const 0x4000))
          (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32)
            (local $p i32)
            (local $align i32)
            (local.set $align (local.get 2))
            (if (i32.le_u (local.get $align) (i32.const 1)) (then (local.set $align (i32.const 1))))
            (local.set $p (i32.and (i32.add (global.get $bump) (i32.sub (local.get $align) (i32.const 1))) (i32.sub (i32.const 0) (local.get $align))))
            (global.set $bump (i32.add (local.get $p) (local.get 3)))
            (local.get $p)
          )
        )"#,
    );

    let main_core = wat_bytes(
        r#"(module
          (import "mem" "memory" (memory 1))
          (import "preopens" "get-directories" (func $get_dirs (param i32)))
          (import "fs" "create-directory-at" (func $mkdir (param i32 i32 i32 i32)))
          (import "fs" "open-at" (func $open_at (param i32 i32 i32 i32 i32 i32 i32)))
          (import "fs" "write" (func $fs_write (param i32 i32 i32 i64 i32)))
          (import "fs" "read" (func $fs_read (param i32 i64 i64 i32)))
          (import "fs" "stat" (func $fs_stat (param i32 i32)))
          (import "fs" "read-via-stream" (func $read_stream (param i32 i64 i32)))
          (import "fs" "read-directory" (func $read_dir (param i32 i32)))
          (import "fs" "read-directory-entry" (func $read_dir_entry (param i32 i32)))
          (import "fs" "symlink-at" (func $symlink_at (param i32 i32 i32 i32 i32 i32)))
          (import "fs" "readlink-at" (func $readlink_at (param i32 i32 i32 i32)))
          (import "fs" "rename-at" (func $rename_at (param i32 i32 i32 i32 i32 i32 i32)))
          (import "fs" "unlink-file-at" (func $unlink_at (param i32 i32 i32 i32)))
          (import "fs" "remove-directory-at" (func $rmdir_at (param i32 i32 i32 i32)))
          (import "fs" "is-same-object" (func $is_same (param i32 i32) (result i32)))
          (import "fs" "drop-desc" (func $drop_desc (param i32)))
          (import "streams" "blocking-read" (func $stream_read (param i32 i64 i32)))
          (import "exit" "exit-with-code" (func $exit_code (param i32)))

          (data (i32.const 0x0100) "sub")
          (data (i32.const 0x0110) "sub/a.txt")
          (data (i32.const 0x0120) "hello-wasi2")
          (data (i32.const 0x0140) "sub/b.txt")
          (data (i32.const 0x0150) "a.txt")
          (data (i32.const 0x0160) "sub/link.txt")
          (data (i32.const 0x0180) "../escape.txt")
          (data (i32.const 0x01a0) "/etc/passwd")

          (func $fail (param $c i32) (result i32)
            (call $exit_code (local.get $c))
            (local.get $c)
          )

          (func (export "run") (result i32)
            (local $list_ptr i32)
            (local $list_len i32)
            (local $rw_dir i32)
            (local $ro_dir i32)
            (local $fd i32)
            (local $st i32)
            (local $ds i32)
            (local $entries i32)

            ;; 1. get-directories -> expect 2 preopens (rw, ro)
            (call $get_dirs (i32.const 0x0200))
            (local.set $list_ptr (i32.load (i32.const 0x0200)))
            (local.set $list_len (i32.load (i32.const 0x0204)))
            (if (i32.ne (local.get $list_len) (i32.const 2)) (then (return (call $fail (i32.const 1)))))
            (local.set $rw_dir (i32.load (local.get $list_ptr)))
            (local.set $ro_dir (i32.load (i32.add (local.get $list_ptr) (i32.const 12))))

            ;; 2. mkdir("sub") in rw_dir -> Ok, in ro_dir -> Err(read-only = 33)
            (call $mkdir (local.get $rw_dir) (i32.const 0x0100) (i32.const 3) (i32.const 0x0220))
            (if (i32.ne (i32.load8_u (i32.const 0x0220)) (i32.const 0)) (then (return (call $fail (i32.const 2)))))
            (call $mkdir (local.get $ro_dir) (i32.const 0x0100) (i32.const 3) (i32.const 0x0220))
            (if (i32.ne (i32.load8_u (i32.const 0x0220)) (i32.const 1)) (then (return (call $fail (i32.const 3)))))
            (if (i32.ne (i32.load8_u (i32.const 0x0221)) (i32.const 33)) (then (return (call $fail (i32.const 4)))))

            ;; 3. Escape attempt "../escape.txt" rejected
            (call $open_at (local.get $rw_dir) (i32.const 0) (i32.const 0x0180) (i32.const 13) (i32.const 1) (i32.const 3) (i32.const 0x0230))
            (if (i32.ne (i32.load8_u (i32.const 0x0230)) (i32.const 1)) (then (return (call $fail (i32.const 5)))))

            ;; 4. Absolute symlink target "/etc/passwd" rejected with not-permitted (31)
            (call $symlink_at (local.get $rw_dir) (i32.const 0x01a0) (i32.const 11) (i32.const 0x0160) (i32.const 12) (i32.const 0x0220))
            (if (i32.ne (i32.load8_u (i32.const 0x0220)) (i32.const 1)) (then (return (call $fail (i32.const 6)))))
            (if (i32.ne (i32.load8_u (i32.const 0x0221)) (i32.const 31)) (then (return (call $fail (i32.const 7)))))

            ;; 5. Open "sub/a.txt" with CREATE|TRUNCATE (9) and READ|WRITE (3)
            (call $open_at (local.get $rw_dir) (i32.const 0) (i32.const 0x0110) (i32.const 9) (i32.const 9) (i32.const 3) (i32.const 0x0230))
            (if (i32.ne (i32.load8_u (i32.const 0x0230)) (i32.const 0)) (then (return (call $fail (i32.const 8)))))
            (local.set $fd (i32.load (i32.const 0x0234)))

            ;; 6. Write "hello-wasi2" (11 bytes) at offset 0 and verify stat size == 11
            (call $fs_write (local.get $fd) (i32.const 0x0120) (i32.const 11) (i64.const 0) (i32.const 0x0240))
            (if (i32.ne (i32.load8_u (i32.const 0x0240)) (i32.const 0)) (then (return (call $fail (i32.const 9)))))
            (if (i64.ne (i64.load (i32.const 0x0248)) (i64.const 11)) (then (return (call $fail (i32.const 10)))))

            (call $fs_stat (local.get $fd) (i32.const 0x0300))
            (if (i32.ne (i32.load8_u (i32.const 0x0300)) (i32.const 0)) (then (return (call $fail (i32.const 11)))))
            ;; descriptor-stat starts at 0x0308: type @ +0 (6=regular), size @ +16 == 11
            (if (i32.ne (i32.load8_u (i32.const 0x0308)) (i32.const 6)) (then (return (call $fail (i32.const 12)))))
            (if (i64.ne (i64.load (i32.const 0x0318)) (i64.const 11)) (then (return (call $fail (i32.const 13)))))

            ;; 7. Read at offset 6 -> "wasi2" (5 bytes)
            (call $fs_read (local.get $fd) (i64.const 16) (i64.const 6) (i32.const 0x0250))
            (if (i32.ne (i32.load8_u (i32.const 0x0250)) (i32.const 0)) (then (return (call $fail (i32.const 14)))))
            (if (i32.ne (i32.load (i32.const 0x0258)) (i32.const 5)) (then (return (call $fail (i32.const 15)))))

            ;; 7b. u64::MAX offset on descriptor.read / descriptor.write must fail with INVALID (12)
            (call $fs_read (local.get $fd) (i64.const 4) (i64.const -1) (i32.const 0x0250))
            (if (i32.ne (i32.load8_u (i32.const 0x0250)) (i32.const 1)) (then (return (call $fail (i32.const 31)))))
            (if (i32.ne (i32.load8_u (i32.const 0x0254)) (i32.const 12)) (then (return (call $fail (i32.const 32)))))
            (call $fs_write (local.get $fd) (i32.const 0x0120) (i32.const 5) (i64.const -1) (i32.const 0x0240))
            (if (i32.ne (i32.load8_u (i32.const 0x0240)) (i32.const 1)) (then (return (call $fail (i32.const 33)))))
            (if (i32.ne (i32.load8_u (i32.const 0x0248)) (i32.const 12)) (then (return (call $fail (i32.const 34)))))

            ;; 7c. OFLAG_DIRECTORY | OFLAG_CREATE (3) rejected with INVALID (12); opening "sub" without OFLAG_DIRECTORY still yields usable Dir cap
            (call $open_at (local.get $rw_dir) (i32.const 0) (i32.const 0x0100) (i32.const 3) (i32.const 3) (i32.const 1) (i32.const 0x0230))
            (if (i32.ne (i32.load8_u (i32.const 0x0230)) (i32.const 1)) (then (return (call $fail (i32.const 35)))))
            (if (i32.ne (i32.load8_u (i32.const 0x0234)) (i32.const 12)) (then (return (call $fail (i32.const 36)))))
            (call $open_at (local.get $rw_dir) (i32.const 0) (i32.const 0x0100) (i32.const 3) (i32.const 0) (i32.const 1) (i32.const 0x0230))
            (if (i32.ne (i32.load8_u (i32.const 0x0230)) (i32.const 0)) (then (return (call $fail (i32.const 37)))))
            (local.set $ds (i32.load (i32.const 0x0234)))
            (call $read_dir (local.get $ds) (i32.const 0x0290))
            (if (i32.ne (i32.load8_u (i32.const 0x0290)) (i32.const 0)) (then (return (call $fail (i32.const 38)))))
            (call $drop_desc (local.get $ds))

            ;; 8. read-via-stream at offset 0 -> read 5 bytes ("hello") via wasi:io/streams
            (call $read_stream (local.get $fd) (i64.const 0) (i32.const 0x0260))
            (if (i32.ne (i32.load8_u (i32.const 0x0260)) (i32.const 0)) (then (return (call $fail (i32.const 16)))))
            (local.set $st (i32.load (i32.const 0x0264)))
            (call $stream_read (local.get $st) (i64.const 5) (i32.const 0x0270))
            (if (i32.ne (i32.load8_u (i32.const 0x0270)) (i32.const 0)) (then (return (call $fail (i32.const 17)))))
            (if (i32.ne (i32.load (i32.const 0x0278)) (i32.const 5)) (then (return (call $fail (i32.const 18)))))

            ;; 9. is-same-object(fd, fd) == 1, is-same-object(fd, rw_dir) == 0
            (if (i32.ne (call $is_same (local.get $fd) (local.get $fd)) (i32.const 1)) (then (return (call $fail (i32.const 19)))))
            (if (i32.ne (call $is_same (local.get $fd) (local.get $rw_dir)) (i32.const 0)) (then (return (call $fail (i32.const 20)))))
            (call $drop_desc (local.get $fd))

            ;; 10. symlink-at("a.txt", "sub/link.txt") + readlink-at("sub/link.txt") -> "a.txt" (len 5)
            (call $symlink_at (local.get $rw_dir) (i32.const 0x0150) (i32.const 5) (i32.const 0x0160) (i32.const 12) (i32.const 0x0220))
            (if (i32.ne (i32.load8_u (i32.const 0x0220)) (i32.const 0)) (then (return (call $fail (i32.const 21)))))
            (call $readlink_at (local.get $rw_dir) (i32.const 0x0160) (i32.const 12) (i32.const 0x0280))
            (if (i32.ne (i32.load8_u (i32.const 0x0280)) (i32.const 0)) (then (return (call $fail (i32.const 22)))))
            (if (i32.ne (i32.load (i32.const 0x0288)) (i32.const 5)) (then (return (call $fail (i32.const 23)))))

            ;; 11. read-directory on rw_dir -> find "sub"
            (call $read_dir (local.get $rw_dir) (i32.const 0x0290))
            (if (i32.ne (i32.load8_u (i32.const 0x0290)) (i32.const 0)) (then (return (call $fail (i32.const 24)))))
            (local.set $ds (i32.load (i32.const 0x0294)))
            (local.set $entries (i32.const 0))
            (block $done
              (loop $lp
                (call $read_dir_entry (local.get $ds) (i32.const 0x02a0))
                (if (i32.ne (i32.load8_u (i32.const 0x02a0)) (i32.const 0)) (then (return (call $fail (i32.const 25)))))
                (br_if $done (i32.eqz (i32.load8_u (i32.const 0x02a4))))
                (local.set $entries (i32.add (local.get $entries) (i32.const 1)))
                (br $lp)
              )
            )
            (if (i32.ne (local.get $entries) (i32.const 1)) (then (return (call $fail (i32.const 26)))))

            ;; 12. rename "sub/a.txt" -> "sub/b.txt", unlink files, rmdir "sub"
            (call $rename_at (local.get $rw_dir) (i32.const 0x0110) (i32.const 9) (local.get $rw_dir) (i32.const 0x0140) (i32.const 9) (i32.const 0x0220))
            (if (i32.ne (i32.load8_u (i32.const 0x0220)) (i32.const 0)) (then (return (call $fail (i32.const 27)))))
            (call $unlink_at (local.get $rw_dir) (i32.const 0x0140) (i32.const 9) (i32.const 0x0220))
            (if (i32.ne (i32.load8_u (i32.const 0x0220)) (i32.const 0)) (then (return (call $fail (i32.const 28)))))
            (call $unlink_at (local.get $rw_dir) (i32.const 0x0160) (i32.const 12) (i32.const 0x0220))
            (if (i32.ne (i32.load8_u (i32.const 0x0220)) (i32.const 0)) (then (return (call $fail (i32.const 29)))))
            (call $rmdir_at (local.get $rw_dir) (i32.const 0x0100) (i32.const 3) (i32.const 0x0220))
            (if (i32.ne (i32.load8_u (i32.const 0x0220)) (i32.const 0)) (then (return (call $fail (i32.const 30)))))

            (i32.const 0)
          )
        )"#,
    );

    let mut comp = COMPONENT_PREAMBLE.to_vec();
    push_sec(&mut comp, 1, &mem_shim); // core mod 0
    push_sec(&mut comp, 1, &main_core); // core mod 1
    push_sec(&mut comp, 2, &[1, 0x00, 0, 0]); // core inst 0 (mem_shim)

    // Core aliases from core inst 0: mem 0, cf 0 = cabi_realloc
    let mut ca = vec![2];
    ca.extend_from_slice(&[0x00, 0x02, 0x01, 0]);
    push_str_leb(&mut ca, "memory");
    ca.extend_from_slice(&[0x00, 0x00, 0x01, 0]);
    push_str_leb(&mut ca, "cabi_realloc");
    push_sec(&mut comp, 6, &ca);

    // Types: 0=instance{}, 1=result<_, _>, 2=func() -> type 1
    push_sec(
        &mut comp,
        7,
        &[3, 0x42, 0, 0x6a, 0x00, 0x00, 0x40, 0x00, 0x00, 0x01],
    );

    // Imports:
    //   inst 0: wasi:filesystem/preopens@0.2.0
    //   inst 1: wasi:filesystem/types@0.2.0
    //   inst 2: wasi:io/streams@0.2.0
    //   inst 3: wasi:cli/exit@0.2.0
    let mut imps = vec![4];
    for iface in [
        "wasi:filesystem/preopens@0.2.0",
        "wasi:filesystem/types@0.2.0",
        "wasi:io/streams@0.2.0",
        "wasi:cli/exit@0.2.0",
    ] {
        imps.push(0x01);
        push_str_leb(&mut imps, iface);
        imps.extend_from_slice(&[0x05, 0]);
    }
    push_sec(&mut comp, 10, &imps);

    // Aliases:
    //   func 0 = preopens::get-directories
    //   type 3 = fs::descriptor
    //   funcs 1..=14 = fs methods
    //   func 15 = streams::[method]input-stream.blocking-read
    //   func 16 = exit::exit-with-code
    let fs_funcs = [
        "[method]descriptor.create-directory-at",
        "[method]descriptor.open-at",
        "[method]descriptor.write",
        "[method]descriptor.read",
        "[method]descriptor.stat",
        "[method]descriptor.read-via-stream",
        "[method]descriptor.read-directory",
        "[method]directory-entry-stream.read-directory-entry",
        "[method]descriptor.symlink-at",
        "[method]descriptor.readlink-at",
        "[method]descriptor.rename-at",
        "[method]descriptor.unlink-file-at",
        "[method]descriptor.remove-directory-at",
        "[method]descriptor.is-same-object",
    ];
    let mut al = vec![(1 + 1 + fs_funcs.len() + 2) as u8];
    al.extend_from_slice(&[0x01, 0x00, 0]);
    push_str_leb(&mut al, "get-directories");
    al.extend_from_slice(&[0x03, 0x00, 1]);
    push_str_leb(&mut al, "descriptor");
    for f in fs_funcs {
        al.extend_from_slice(&[0x01, 0x00, 1]);
        push_str_leb(&mut al, f);
    }
    al.extend_from_slice(&[0x01, 0x00, 2]);
    push_str_leb(&mut al, "[method]input-stream.blocking-read");
    al.extend_from_slice(&[0x01, 0x00, 3]);
    push_str_leb(&mut al, "exit-with-code");
    push_sec(&mut comp, 6, &al);

    // Canons: lower funcs 0..=16 with [mem 0, realloc cf 0] -> cf 1..=17, plus resource.drop type 3 -> cf 18
    let mut canons = vec![18];
    for fidx in 0..=16u8 {
        canons.extend_from_slice(&[0x01, 0x00, fidx, 2, 0x03, 0, 0x04, 0]);
    }
    canons.extend_from_slice(&[0x03, 3]); // resource.drop type 3 -> cf 18
    push_sec(&mut comp, 8, &canons);

    // Core instances:
    //   ci 1 = preopens { "get-directories" => cf 1 }
    //   ci 2 = fs { ... cf 2..=15, "drop-desc" => cf 18 }
    //   ci 3 = streams { "blocking-read" => cf 16 }
    //   ci 4 = exit { "exit-with-code" => cf 17 }
    //   ci 5 = instantiate mod 1
    let mut cis = vec![5];
    cis.extend_from_slice(&[0x01, 1]);
    push_str_leb(&mut cis, "get-directories");
    cis.extend_from_slice(&[0x00, 1]);

    let fs_import_names = [
        "create-directory-at",
        "open-at",
        "write",
        "read",
        "stat",
        "read-via-stream",
        "read-directory",
        "read-directory-entry",
        "symlink-at",
        "readlink-at",
        "rename-at",
        "unlink-file-at",
        "remove-directory-at",
        "is-same-object",
    ];
    cis.extend_from_slice(&[0x01, (fs_import_names.len() + 1) as u8]);
    for (i, n) in fs_import_names.iter().enumerate() {
        push_str_leb(&mut cis, n);
        cis.extend_from_slice(&[0x00, (2 + i) as u8]);
    }
    push_str_leb(&mut cis, "drop-desc");
    cis.extend_from_slice(&[0x00, 18]);

    cis.extend_from_slice(&[0x01, 1]);
    push_str_leb(&mut cis, "blocking-read");
    cis.extend_from_slice(&[0x00, 16]);

    cis.extend_from_slice(&[0x01, 1]);
    push_str_leb(&mut cis, "exit-with-code");
    cis.extend_from_slice(&[0x00, 17]);

    cis.extend_from_slice(&[0x00, 1, 5]);
    for &(n, idx) in &[
        ("mem", 0u8),
        ("preopens", 1),
        ("fs", 2),
        ("streams", 3),
        ("exit", 4),
    ] {
        push_str_leb(&mut cis, n);
        cis.extend_from_slice(&[0x12, idx]);
    }
    push_sec(&mut comp, 2, &cis);

    // Alias cf 19 = ci 5 :: "run"
    let mut ar = vec![1, 0x00, 0x00, 0x01, 5];
    push_str_leb(&mut ar, "run");
    push_sec(&mut comp, 6, &ar);

    // Lift cf 19 as type 2 -> comp func 17
    push_sec(&mut comp, 8, &[1, 0x00, 0x00, 19, 0, 2]);

    // Export "run" = comp func 17
    let mut ex = vec![1, 0x00];
    push_str_leb(&mut ex, "run");
    ex.extend_from_slice(&[0x01, 17, 0x00]);
    push_sec(&mut comp, 11, &ex);

    let plan = decode_component(&comp)
        .expect("decode wasi:filesystem component")
        .encode_plan()
        .expect("encode plan");

    let (res, _) = run_wasi_domain(WasiRunCfg {
        mode: 1,
        export_name: "",
        payload: &plan,
        argv: vec![],
        env: vec![],
        cwd: None,
        preopen_dirs: &[(&rw_dir, false, "/work"), (&ro_dir, true, "/ro")],
        allow_random: false,
        fuel_budget: None,
    });
    let sub_exists = rw_dir.join("sub").exists();
    let _ = fs::remove_dir_all(&base);
    assert_eq!(res, Ok(0), "wasi:filesystem component failed: {res:?}");
    assert!(!sub_exists);
}

#[test]
fn component_model_wasi_sockets_tcp_udp_dns_and_policy_denial() {
    use std::io::Write as _;
    use std::net::{TcpListener, UdpSocket};
    use std::thread;

    // 1. Host TCP echo server on loopback.
    let tcp_srv = TcpListener::bind("127.0.0.1:0").unwrap();
    let tcp_port = tcp_srv.local_addr().unwrap().port();
    let tcp_thread = thread::spawn(move || {
        if let Ok((mut stream, _)) = tcp_srv.accept() {
            let mut buf = [0u8; 64];
            if let Ok(n) = stream.read(&mut buf) {
                let _ = stream.write_all(&buf[..n]);
                let _ = stream.flush();
            }
        }
    });

    // 2. Host UDP echo server on loopback.
    let udp_srv = UdpSocket::bind("127.0.0.1:0").unwrap();
    udp_srv
        .set_read_timeout(Some(std::time::Duration::from_secs(30)))
        .unwrap();
    let udp_port = udp_srv.local_addr().unwrap().port();
    let udp_thread = thread::spawn(move || {
        let mut buf = [0u8; 64];
        if let Ok((n, peer)) = udp_srv.recv_from(&mut buf) {
            let _ = udp_srv.send_to(&buf[..n], peer);
        }
    });

    let mem_shim = wat_bytes(
        r#"(module
          (memory (export "memory") 1)
          (global $bump (mut i32) (i32.const 0x4000))
          (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32)
            (local $p i32)
            (local $align i32)
            (local.set $align (local.get 2))
            (if (i32.le_u (local.get $align) (i32.const 1)) (then (local.set $align (i32.const 1))))
            (local.set $p (i32.and (i32.add (global.get $bump) (i32.sub (local.get $align) (i32.const 1))) (i32.sub (i32.const 0) (local.get $align))))
            (global.set $bump (i32.add (local.get $p) (local.get 3)))
            (local.get $p)
          )
        )"#,
    );

    let main_wat = format!(
        r#"(module
          (import "mem" "memory" (memory 1))
          (import "inet" "instance-network" (func $inst_net (result i32)))
          (import "dns" "resolve-addresses" (func $dns_resolve (param i32 i32 i32 i32)))
          (import "dns" "resolve-next-address" (func $dns_next (param i32 i32)))
          (import "tcpc" "create-tcp-socket" (func $tcp_new (param i32 i32)))
          (import "tcp" "start-connect" (func $tcp_sconn (param i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32)))
          (import "tcp" "finish-connect" (func $tcp_fconn (param i32 i32)))
          (import "tcp" "set-hop-limit" (func $tcp_set_ttl (param i32 i32 i32)))
          (import "tcp" "hop-limit" (func $tcp_get_ttl (param i32 i32)))
          (import "tcp" "remote-address" (func $tcp_peer (param i32 i32)))
          (import "tcp" "drop-tcp" (func $tcp_drop (param i32)))
          (import "udpc" "create-udp-socket" (func $udp_new (param i32 i32)))
          (import "udp" "start-bind" (func $udp_sbind (param i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32)))
          (import "udp" "finish-bind" (func $udp_fbind (param i32 i32)))
          (import "udp" "stream" (func $udp_stream (param i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32)))
          (import "udp" "send" (func $udp_send (param i32 i32 i32 i32)))
          (import "udp" "receive" (func $udp_recv (param i32 i64 i32)))
          (import "udp" "sub-in" (func $udp_sub_in (param i32) (result i32)))
          (import "poll" "block" (func $poll_block (param i32)))
          (import "streams" "write" (func $s_write (param i32 i32 i32 i32)))
          (import "streams" "blocking-read" (func $s_bread (param i32 i64 i32)))
          (import "exit" "exit-with-code" (func $exit_code (param i32)))

          (data (i32.const 0x0100) "localhost")
          (data (i32.const 0x0120) "tcp-ping")
          (data (i32.const 0x0130) "udp-pong")

          (func $fail (param $c i32) (result i32)
            (call $exit_code (local.get $c))
            (local.get $c)
          )

          (func (export "run") (result i32)
            (local $net i32)
            (local $dns_s i32)
            (local $ts i32)
            (local $tin i32)
            (local $tout i32)
            (local $us i32)
            (local $uin i32)
            (local $uout i32)
            (local $p i32)

            (local.set $net (call $inst_net))

            ;; 1. DNS resolve "localhost"
            (call $dns_resolve (local.get $net) (i32.const 0x0100) (i32.const 9) (i32.const 0x0200))
            (if (i32.ne (i32.load8_u (i32.const 0x0200)) (i32.const 0)) (then (return (call $fail (i32.const 1)))))
            (local.set $dns_s (i32.load (i32.const 0x0204)))
            (call $dns_next (local.get $dns_s) (i32.const 0x0210))
            (if (i32.ne (i32.load8_u (i32.const 0x0210)) (i32.const 0)) (then (return (call $fail (i32.const 2)))))
            (if (i32.ne (i32.load8_u (i32.const 0x0212)) (i32.const 1)) (then (return (call $fail (i32.const 3)))))

            ;; 2. Create IPv4 TCP socket, set/get hop-limit=48, connect to 127.0.0.1:tcp_port
            (call $tcp_new (i32.const 0) (i32.const 0x0200))
            (if (i32.ne (i32.load8_u (i32.const 0x0200)) (i32.const 0)) (then (return (call $fail (i32.const 4)))))
            (local.set $ts (i32.load (i32.const 0x0204)))

            (call $tcp_set_ttl (local.get $ts) (i32.const 48) (i32.const 0x0220))
            (if (i32.ne (i32.load8_u (i32.const 0x0220)) (i32.const 0)) (then (return (call $fail (i32.const 5)))))
            (call $tcp_get_ttl (local.get $ts) (i32.const 0x0220))
            (if (i32.ne (i32.load8_u (i32.const 0x0220)) (i32.const 0)) (then (return (call $fail (i32.const 6)))))
            (if (i32.ne (i32.load8_u (i32.const 0x0221)) (i32.const 48)) (then (return (call $fail (i32.const 7)))))

            (call $tcp_sconn
              (local.get $ts) (local.get $net)
              (i32.const 0) (i32.const {tcp_port})
              (i32.const 127) (i32.const 0) (i32.const 0) (i32.const 1)
              (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0)
              (i32.const 0x0220))
            (if (i32.ne (i32.load8_u (i32.const 0x0220)) (i32.const 0)) (then (return (call $fail (i32.const 8)))))
            (call $tcp_fconn (local.get $ts) (i32.const 0x0230))
            (if (i32.ne (i32.load8_u (i32.const 0x0230)) (i32.const 0)) (then (return (call $fail (i32.const 9)))))
            (local.set $tin (i32.load (i32.const 0x0234)))
            (local.set $tout (i32.load (i32.const 0x0238)))

            ;; Verify remote-address port == tcp_port
            (call $tcp_peer (local.get $ts) (i32.const 0x0240))
            (if (i32.ne (i32.load8_u (i32.const 0x0240)) (i32.const 0)) (then (return (call $fail (i32.const 10)))))
            (if (i32.ne (i32.load16_u (i32.const 0x0248)) (i32.const {tcp_port})) (then (return (call $fail (i32.const 11)))))

            ;; Write "tcp-ping" (8 bytes) & blocking-read echoed bytes
            (call $s_write (local.get $tout) (i32.const 0x0120) (i32.const 8) (i32.const 0x0280))
            (if (i32.ne (i32.load8_u (i32.const 0x0280)) (i32.const 0)) (then (return (call $fail (i32.const 12)))))
            (call $s_bread (local.get $tin) (i64.const 16) (i32.const 0x0290))
            (if (i32.ne (i32.load8_u (i32.const 0x0290)) (i32.const 0)) (then (return (call $fail (i32.const 13)))))
            (if (i32.ne (i32.load (i32.const 0x0298)) (i32.const 8)) (then (return (call $fail (i32.const 14)))))
            (call $tcp_drop (local.get $ts))

            ;; 3. UDP bind 127.0.0.1:0, connect stream to 127.0.0.1:udp_port, send & receive "udp-pong"
            (call $udp_new (i32.const 0) (i32.const 0x0200))
            (if (i32.ne (i32.load8_u (i32.const 0x0200)) (i32.const 0)) (then (return (call $fail (i32.const 15)))))
            (local.set $us (i32.load (i32.const 0x0204)))

            (call $udp_sbind
              (local.get $us) (local.get $net)
              (i32.const 0) (i32.const 0)
              (i32.const 127) (i32.const 0) (i32.const 0) (i32.const 1)
              (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0)
              (i32.const 0x0220))
            (if (i32.ne (i32.load8_u (i32.const 0x0220)) (i32.const 0)) (then (return (call $fail (i32.const 16)))))
            (call $udp_fbind (local.get $us) (i32.const 0x0220))
            (if (i32.ne (i32.load8_u (i32.const 0x0220)) (i32.const 0)) (then (return (call $fail (i32.const 17)))))

            (call $udp_stream
              (local.get $us) (i32.const 1)
              (i32.const 0) (i32.const {udp_port})
              (i32.const 127) (i32.const 0) (i32.const 0) (i32.const 1)
              (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0)
              (i32.const 0x02a0))
            (if (i32.ne (i32.load8_u (i32.const 0x02a0)) (i32.const 0)) (then (return (call $fail (i32.const 18)))))
            (local.set $uin (i32.load (i32.const 0x02a4)))
            (local.set $uout (i32.load (i32.const 0x02a8)))

            ;; Outgoing datagram record (44 bytes at 0x0300): ptr=0x0130, len=8, remote=None(0)
            (i32.store (i32.const 0x0300) (i32.const 0x0130))
            (i32.store (i32.const 0x0304) (i32.const 8))
            (i32.store8 (i32.const 0x0308) (i32.const 0))
            (call $udp_send (local.get $uout) (i32.const 0x0300) (i32.const 1) (i32.const 0x0340))
            (if (i32.ne (i32.load8_u (i32.const 0x0340)) (i32.const 0)) (then (return (call $fail (i32.const 19)))))
            (if (i64.ne (i64.load (i32.const 0x0348)) (i64.const 1)) (then (return (call $fail (i32.const 20)))))

            ;; Subscribe + block until datagram arrives, then receive it
            (local.set $p (call $udp_sub_in (local.get $uin)))
            (call $poll_block (local.get $p))
            (call $udp_recv (local.get $uin) (i64.const 4) (i32.const 0x0360))
            (if (i32.ne (i32.load8_u (i32.const 0x0360)) (i32.const 0)) (then (return (call $fail (i32.const 21)))))
            (if (i32.ne (i32.load (i32.const 0x0368)) (i32.const 1)) (then (return (call $fail (i32.const 22)))))

            (i32.const 0)
          )
        )"#
    );
    let main_core = wat_bytes(&main_wat);

    let mut comp = COMPONENT_PREAMBLE.to_vec();
    push_sec(&mut comp, 1, &mem_shim);
    push_sec(&mut comp, 1, &main_core);
    push_sec(&mut comp, 2, &[1, 0x00, 0, 0]); // core inst 0

    let mut ca = vec![2];
    ca.extend_from_slice(&[0x00, 0x02, 0x01, 0]);
    push_str_leb(&mut ca, "memory");
    ca.extend_from_slice(&[0x00, 0x00, 0x01, 0]);
    push_str_leb(&mut ca, "cabi_realloc");
    push_sec(&mut comp, 6, &ca);

    // Types: 0=instance{}, 1=result<_, _>, 2=func() -> type 1
    push_sec(
        &mut comp,
        7,
        &[3, 0x42, 0, 0x6a, 0x00, 0x00, 0x40, 0x00, 0x00, 0x01],
    );

    let ifaces = [
        "wasi:sockets/instance-network@0.2.0",  // inst 0
        "wasi:sockets/ip-name-lookup@0.2.0",    // inst 1
        "wasi:sockets/tcp-create-socket@0.2.0", // inst 2
        "wasi:sockets/tcp@0.2.0",               // inst 3
        "wasi:sockets/udp-create-socket@0.2.0", // inst 4
        "wasi:sockets/udp@0.2.0",               // inst 5
        "wasi:io/poll@0.2.0",                   // inst 6
        "wasi:io/streams@0.2.0",                // inst 7
        "wasi:cli/exit@0.2.0",                  // inst 8
    ];
    let mut imps = vec![ifaces.len() as u8];
    for iface in ifaces {
        imps.push(0x01);
        push_str_leb(&mut imps, iface);
        imps.extend_from_slice(&[0x05, 0]);
    }
    push_sec(&mut comp, 10, &imps);

    let func_aliases: &[(u8, &str)] = &[
        (0, "instance-network"),                                    // f 0 -> cf 1
        (1, "resolve-addresses"),                                   // f 1 -> cf 2
        (1, "[method]resolve-address-stream.resolve-next-address"), // f 2 -> cf 3
        (2, "create-tcp-socket"),                                   // f 3 -> cf 4
        (3, "[method]tcp-socket.start-connect"),                    // f 4 -> cf 5
        (3, "[method]tcp-socket.finish-connect"),                   // f 5 -> cf 6
        (3, "[method]tcp-socket.set-hop-limit"),                    // f 6 -> cf 7
        (3, "[method]tcp-socket.hop-limit"),                        // f 7 -> cf 8
        (3, "[method]tcp-socket.remote-address"),                   // f 8 -> cf 9
        (4, "create-udp-socket"),                                   // f 9 -> cf 10
        (5, "[method]udp-socket.start-bind"),                       // f 10 -> cf 11
        (5, "[method]udp-socket.finish-bind"),                      // f 11 -> cf 12
        (5, "[method]udp-socket.stream"),                           // f 12 -> cf 13
        (5, "[method]outgoing-datagram-stream.send"),               // f 13 -> cf 14
        (5, "[method]incoming-datagram-stream.receive"),            // f 14 -> cf 15
        (5, "[method]incoming-datagram-stream.subscribe"),          // f 15 -> cf 16
        (6, "[method]pollable.block"),                              // f 16 -> cf 17
        (7, "[method]output-stream.write"),                         // f 17 -> cf 18
        (7, "[method]input-stream.blocking-read"),                  // f 18 -> cf 19
        (8, "exit-with-code"),                                      // f 19 -> cf 20
    ];
    let mut al = vec![(func_aliases.len() + 1) as u8];
    for &(inst_idx, name) in func_aliases {
        al.extend_from_slice(&[0x01, 0x00, inst_idx]);
        push_str_leb(&mut al, name);
    }
    // type 3 = tcp::tcp-socket
    al.extend_from_slice(&[0x03, 0x00, 3]);
    push_str_leb(&mut al, "tcp-socket");
    push_sec(&mut comp, 6, &al);

    let mut canons = vec![(func_aliases.len() + 1) as u8];
    for fidx in 0..func_aliases.len() as u8 {
        canons.extend_from_slice(&[0x01, 0x00, fidx, 2, 0x03, 0, 0x04, 0]);
    }
    canons.extend_from_slice(&[0x03, 3]); // resource.drop type 3 -> cf 21
    push_sec(&mut comp, 8, &canons);

    // Core instances:
    //   ci 1 = inet, ci 2 = dns, ci 3 = tcpc, ci 4 = tcp, ci 5 = udpc, ci 6 = udp,
    //   ci 7 = poll, ci 8 = streams, ci 9 = exit, ci 10 = instantiate mod 1
    let mut cis = vec![10];
    let push_ci = |cis: &mut Vec<u8>, entries: &[(&str, u8)]| {
        cis.extend_from_slice(&[0x01, entries.len() as u8]);
        for &(n, cf) in entries {
            push_str_leb(cis, n);
            cis.extend_from_slice(&[0x00, cf]);
        }
    };
    push_ci(&mut cis, &[("instance-network", 1)]);
    push_ci(
        &mut cis,
        &[("resolve-addresses", 2), ("resolve-next-address", 3)],
    );
    push_ci(&mut cis, &[("create-tcp-socket", 4)]);
    push_ci(
        &mut cis,
        &[
            ("start-connect", 5),
            ("finish-connect", 6),
            ("set-hop-limit", 7),
            ("hop-limit", 8),
            ("remote-address", 9),
            ("drop-tcp", 21),
        ],
    );
    push_ci(&mut cis, &[("create-udp-socket", 10)]);
    push_ci(
        &mut cis,
        &[
            ("start-bind", 11),
            ("finish-bind", 12),
            ("stream", 13),
            ("send", 14),
            ("receive", 15),
            ("sub-in", 16),
        ],
    );
    push_ci(&mut cis, &[("block", 17)]);
    push_ci(&mut cis, &[("write", 18), ("blocking-read", 19)]);
    push_ci(&mut cis, &[("exit-with-code", 20)]);

    cis.extend_from_slice(&[0x00, 1, 10]);
    for &(n, idx) in &[
        ("mem", 0u8),
        ("inet", 1),
        ("dns", 2),
        ("tcpc", 3),
        ("tcp", 4),
        ("udpc", 5),
        ("udp", 6),
        ("poll", 7),
        ("streams", 8),
        ("exit", 9),
    ] {
        push_str_leb(&mut cis, n);
        cis.extend_from_slice(&[0x12, idx]);
    }
    push_sec(&mut comp, 2, &cis);

    let mut ar = vec![1, 0x00, 0x00, 0x01, 10];
    push_str_leb(&mut ar, "run");
    push_sec(&mut comp, 6, &ar);
    push_sec(&mut comp, 8, &[1, 0x00, 0x00, 22, 0, 2]);
    let mut ex = vec![1, 0x00];
    push_str_leb(&mut ex, "run");
    ex.extend_from_slice(&[0x01, 20, 0x00]);
    push_sec(&mut comp, 11, &ex);

    let plan = decode_component(&comp)
        .expect("decode wasi:sockets component")
        .encode_plan()
        .expect("encode plan");

    // A. With loopback + DNS + UDP NetPolicy -> full TCP/UDP/DNS round-trip succeeds!
    let mut policy = shoken::NetPolicy::loopback_only();
    policy.allow_dns = true;
    policy.allow_udp = true;
    let (res, _) = run_wasi_domain_with_net(
        WasiRunCfg {
            mode: 1,
            export_name: "",
            payload: &plan,
            argv: vec![],
            env: vec![],
            cwd: None,
            preopen_dirs: &[],
            allow_random: false,
            fuel_budget: None,
        },
        Some(policy),
    );
    assert_eq!(res, Ok(0), "wasi:sockets component failed: {res:?}");
    let _ = tcp_thread.join();
    let _ = udp_thread.join();

    // B. With default-deny NetPolicy -> fails at step 1 (DNS access-denied).
    let (denied, _) = run_wasi_domain_with_net(
        WasiRunCfg {
            mode: 1,
            export_name: "",
            payload: &plan,
            argv: vec![],
            env: vec![],
            cwd: None,
            preopen_dirs: &[],
            allow_random: false,
            fuel_budget: None,
        },
        None,
    );
    assert_eq!(denied, Ok(1), "expected step 1 DNS denial, got {denied:?}");
}

#[test]
fn component_model_wasi_http_outgoing_client_chunked_and_tls_error() {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    // Local loopback HTTP/1.1 server: accepts one POST request, verifies
    // request line, header, and body, then replies with 201 Created,
    // chunked body ("foo" + "bar-baz"), and trailing header `X-Trailer: done`.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind http server");
    let port = listener.local_addr().unwrap().port();
    let srv_thread = std::thread::spawn(move || {
        // Expect 2 connections: 1 plain HTTP, 1 raw TCP connect attempted before
        // HTTPS TLS check (Wait: HTTPS fails before TCP or after TCP connect!
        // Since `execute_http_request` connects TCP then calls `exchange_https`
        // which immediately returns `TLS-protocol-error` when `svc_handle == 0`,
        // accept up to 2 connections cleanly.)
        if let Ok((mut s, _)) = listener.accept() {
            let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(5)));
            let mut req_buf = Vec::new();
            let mut tmp = [0u8; 4096];
            loop {
                match s.read(&mut tmp) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        req_buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n")
                            && req_buf.len() >= pos + 4 + 11
                        {
                            break;
                        }
                    }
                }
            }
            let req_text = String::from_utf8_lossy(&req_buf);
            assert!(
                req_text.starts_with("POST /api/echo?k=1 HTTP/1.1\r\n"),
                "unexpected request line: {req_text:?}"
            );
            assert!(
                req_text.to_ascii_lowercase().contains("x-client: sho-test"),
                "missing x-client header: {req_text:?}"
            );
            assert!(
                req_text.ends_with("hello-world"),
                "missing request body: {req_text:?}"
            );
            let resp = concat!(
                "HTTP/1.1 201 Created\r\n",
                "X-Server: ok\r\n",
                "Transfer-Encoding: chunked\r\n",
                "Connection: close\r\n",
                "\r\n",
                "3\r\nfoo\r\n",
                "7\r\nbar-baz\r\n",
                "0\r\n",
                "X-Trailer: done\r\n",
                "\r\n",
            );
            let _ = s.write_all(resp.as_bytes());
        }
        // Accept second connection from the HTTPS TLS-error check (closes immediately).
        let _ = listener.accept();
    });

    let authority = format!("127.0.0.1:{port}");
    let auth_len = authority.len();

    let mem_shim = wat_bytes(
        r#"(module
          (memory (export "memory") 2)
          (global $bump (mut i32) (i32.const 4096))
          (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32)
            (local $p i32)
            (local.set $p (global.get $bump))
            (global.set $bump (i32.add (local.get $p) (i32.and (i32.add (local.get 3) (i32.const 15)) (i32.const -16))))
            (local.get $p)
          )
        )"#,
    );

    let core = wat_bytes(&format!(
        r#"
(module
  (import "env" "memory" (memory 2))
  (import "http-types" "[constructor]fields" (func $fields_new (result i32)))
  (import "http-types" "[method]fields.append" (func $fields_append (param i32 i32 i32 i32 i32 i32)))
  (import "http-types" "[method]fields.has" (func $fields_has (param i32 i32 i32) (result i32)))
  (import "http-types" "[constructor]outgoing-request" (func $req_new (param i32) (result i32)))
  (import "http-types" "[method]outgoing-request.set-method" (func $req_set_method (param i32 i32 i32 i32) (result i32)))
  (import "http-types" "[method]outgoing-request.set-scheme" (func $req_set_scheme (param i32 i32 i32 i32 i32) (result i32)))
  (import "http-types" "[method]outgoing-request.set-authority" (func $req_set_auth (param i32 i32 i32 i32) (result i32)))
  (import "http-types" "[method]outgoing-request.set-path-with-query" (func $req_set_path (param i32 i32 i32 i32) (result i32)))
  (import "http-types" "[method]outgoing-request.body" (func $req_body (param i32 i32)))
  (import "http-types" "[method]outgoing-body.write" (func $obody_write (param i32 i32)))
  (import "http-types" "[static]outgoing-body.finish" (func $obody_finish (param i32 i32 i32 i32)))
  (import "http-types" "[method]future-incoming-response.subscribe" (func $fresp_sub (param i32) (result i32)))
  (import "http-types" "[method]future-incoming-response.get" (func $fresp_get (param i32 i32)))
  (import "http-types" "[method]incoming-response.status" (func $resp_status (param i32) (result i32)))
  (import "http-types" "[method]incoming-response.headers" (func $resp_headers (param i32) (result i32)))
  (import "http-types" "[method]incoming-response.consume" (func $resp_consume (param i32 i32)))
  (import "http-types" "[method]incoming-body.stream" (func $ibody_stream (param i32 i32)))
  (import "http-types" "[static]incoming-body.finish" (func $ibody_finish (param i32) (result i32)))
  (import "http-types" "[method]future-trailers.get" (func $ftrailers_get (param i32 i32)))
  (import "http-out" "handle" (func $http_handle (param i32 i32 i32 i32)))
  (import "streams" "[method]output-stream.blocking-write-and-flush" (func $out_write (param i32 i32 i32 i32)))
  (import "streams" "[method]input-stream.blocking-read" (func $in_read (param i32 i64 i32)))
  (import "poll" "[method]pollable.block" (func $poll_block (param i32)))
  (import "exit" "exit" (func $exit (param i32)))

  ;; Static strings in memory
  (data (i32.const 0) "x-client")         ;; 0..8
  (data (i32.const 16) "sho-test")        ;; 16..24
  (data (i32.const 32) "host")            ;; 32..36
  (data (i32.const 48) "/api/echo?k=1")   ;; 48..61
  (data (i32.const 80) "hello-world")     ;; 80..91
  (data (i32.const 112) "x-server")       ;; 112..120
  (data (i32.const 128) "x-trailer")      ;; 128..137
  (data (i32.const 160) "{authority}")    ;; 160..160+auth_len

  (func $fail (param $code i32) (result i32)
    (call $exit (local.get $code))
    (local.get $code)
  )

  (func (export "run") (result i32)
    (local $f i32) (local $req i32) (local $ob i32) (local $os i32)
    (local $fut i32) (local $p i32) (local $resp i32) (local $rh i32)
    (local $ib i32) (local $is i32) (local $ft i32) (local $tr i32)
    (local $bptr i32) (local $blen i32)

    ;; 1. Fields CRUD + forbidden header rejection
    (local.set $f (call $fields_new))
    (call $fields_append (local.get $f) (i32.const 0) (i32.const 8) (i32.const 16) (i32.const 8) (i32.const 512))
    (if (i32.ne (i32.load8_u (i32.const 512)) (i32.const 0)) (then (return (call $fail (i32.const 1)))))
    (if (i32.ne (call $fields_has (local.get $f) (i32.const 0) (i32.const 8)) (i32.const 1)) (then (return (call $fail (i32.const 2)))))
    ;; Forbidden header "host" must return Err(Forbidden = 1)
    (call $fields_append (local.get $f) (i32.const 32) (i32.const 4) (i32.const 16) (i32.const 8) (i32.const 512))
    (if (i32.ne (i32.load8_u (i32.const 512)) (i32.const 1)) (then (return (call $fail (i32.const 3)))))
    (if (i32.ne (i32.load8_u (i32.const 513)) (i32.const 1)) (then (return (call $fail (i32.const 4)))))

    ;; 2. Build outgoing-request: POST http://127.0.0.1:<port>/api/echo?k=1
    (local.set $req (call $req_new (local.get $f)))
    (if (i32.ne (call $req_set_method (local.get $req) (i32.const 2) (i32.const 0) (i32.const 0)) (i32.const 0)) (then (return (call $fail (i32.const 5)))))
    (if (i32.ne (call $req_set_scheme (local.get $req) (i32.const 1) (i32.const 0) (i32.const 0) (i32.const 0)) (i32.const 0)) (then (return (call $fail (i32.const 6)))))
    (if (i32.ne (call $req_set_auth (local.get $req) (i32.const 1) (i32.const 160) (i32.const {auth_len})) (i32.const 0)) (then (return (call $fail (i32.const 7)))))
    (if (i32.ne (call $req_set_path (local.get $req) (i32.const 1) (i32.const 48) (i32.const 13)) (i32.const 0)) (then (return (call $fail (i32.const 8)))))

    ;; 3. Take body stream and write "hello-world"
    (call $req_body (local.get $req) (i32.const 512))
    (if (i32.ne (i32.load8_u (i32.const 512)) (i32.const 0)) (then (return (call $fail (i32.const 9)))))
    (local.set $ob (i32.load (i32.const 516)))
    (call $obody_write (local.get $ob) (i32.const 512))
    (if (i32.ne (i32.load8_u (i32.const 512)) (i32.const 0)) (then (return (call $fail (i32.const 10)))))
    (local.set $os (i32.load (i32.const 516)))
    (call $out_write (local.get $os) (i32.const 80) (i32.const 11) (i32.const 512))
    (if (i32.ne (i32.load8_u (i32.const 512)) (i32.const 0)) (then (return (call $fail (i32.const 11)))))

    ;; 4. Call outgoing-handler.handle BEFORE outgoing-body.finish (lazy execution!)
    (call $http_handle (local.get $req) (i32.const 0) (i32.const 0) (i32.const 512))
    (if (i32.ne (i32.load8_u (i32.const 512)) (i32.const 0)) (then (return (call $fail (i32.const 12)))))
    (local.set $fut (i32.load (i32.const 520)))

    ;; 5. Finish outgoing-body
    (call $obody_finish (local.get $ob) (i32.const 0) (i32.const 0) (i32.const 512))
    (if (i32.ne (i32.load8_u (i32.const 512)) (i32.const 0)) (then (return (call $fail (i32.const 13)))))

    ;; 6. Subscribe, block, get response
    (local.set $p (call $fresp_sub (local.get $fut)))
    (call $poll_block (local.get $p))
    (call $fresp_get (local.get $fut) (i32.const 600))
    (if (i32.ne (i32.load8_u (i32.const 600)) (i32.const 1)) (then (return (call $fail (i32.const 14)))))
    (if (i32.ne (i32.load8_u (i32.const 608)) (i32.const 0)) (then (return (call $fail (i32.const 15)))))
    (if (i32.ne (i32.load8_u (i32.const 616)) (i32.const 0)) (then (return (call $fail (i32.const 16)))))
    (local.set $resp (i32.load (i32.const 624)))

    ;; 7. Check status == 201 and headers
    (if (i32.ne (call $resp_status (local.get $resp)) (i32.const 201)) (then (return (call $fail (i32.const 17)))))
    (local.set $rh (call $resp_headers (local.get $resp)))
    (if (i32.ne (call $fields_has (local.get $rh) (i32.const 112) (i32.const 8)) (i32.const 1)) (then (return (call $fail (i32.const 18)))))
    ;; Response headers must be immutable (Err(Immutable = 2))
    (call $fields_append (local.get $rh) (i32.const 0) (i32.const 8) (i32.const 16) (i32.const 8) (i32.const 512))
    (if (i32.ne (i32.load8_u (i32.const 512)) (i32.const 1)) (then (return (call $fail (i32.const 19)))))
    (if (i32.ne (i32.load8_u (i32.const 513)) (i32.const 2)) (then (return (call $fail (i32.const 20)))))

    ;; 8. Consume chunked body -> "foobar-baz" (10 bytes, starts with 'f', ends with 'z')
    (call $resp_consume (local.get $resp) (i32.const 512))
    (if (i32.ne (i32.load8_u (i32.const 512)) (i32.const 0)) (then (return (call $fail (i32.const 21)))))
    (local.set $ib (i32.load (i32.const 516)))
    (call $ibody_stream (local.get $ib) (i32.const 512))
    (if (i32.ne (i32.load8_u (i32.const 512)) (i32.const 0)) (then (return (call $fail (i32.const 22)))))
    (local.set $is (i32.load (i32.const 516)))
    (call $in_read (local.get $is) (i64.const 64) (i32.const 512))
    (if (i32.ne (i32.load8_u (i32.const 512)) (i32.const 0)) (then (return (call $fail (i32.const 23)))))
    (local.set $bptr (i32.load (i32.const 516)))
    (local.set $blen (i32.load (i32.const 520)))
    (if (i32.ne (local.get $blen) (i32.const 10)) (then (return (call $fail (i32.const 24)))))
    (if (i32.ne (i32.load8_u (local.get $bptr)) (i32.const 102)) (then (return (call $fail (i32.const 25))))) ;; 'f'
    (if (i32.ne (i32.load8_u (i32.add (local.get $bptr) (i32.const 9))) (i32.const 122)) (then (return (call $fail (i32.const 26))))) ;; 'z'

    ;; 9. Finish incoming-body -> check trailers contain "x-trailer"
    (local.set $ft (call $ibody_finish (local.get $ib)))
    (call $ftrailers_get (local.get $ft) (i32.const 600))
    (if (i32.ne (i32.load8_u (i32.const 600)) (i32.const 1)) (then (return (call $fail (i32.const 27)))))
    (if (i32.ne (i32.load8_u (i32.const 608)) (i32.const 0)) (then (return (call $fail (i32.const 28)))))
    (if (i32.ne (i32.load8_u (i32.const 616)) (i32.const 0)) (then (return (call $fail (i32.const 29)))))
    (if (i32.ne (i32.load8_u (i32.const 624)) (i32.const 1)) (then (return (call $fail (i32.const 30)))))
    (local.set $tr (i32.load (i32.const 628)))
    (if (i32.ne (call $fields_has (local.get $tr) (i32.const 128) (i32.const 9)) (i32.const 1)) (then (return (call $fail (i32.const 31)))))

    ;; 10. HTTPS request when svc_handle == 0 must return explicit TLS-protocol-error (12)
    (local.set $f (call $fields_new))
    (local.set $req (call $req_new (local.get $f)))
    (drop (call $req_set_scheme (local.get $req) (i32.const 1) (i32.const 1) (i32.const 0) (i32.const 0))) ;; Https = 1
    (drop (call $req_set_auth (local.get $req) (i32.const 1) (i32.const 160) (i32.const {auth_len})))
    (call $http_handle (local.get $req) (i32.const 0) (i32.const 0) (i32.const 512))
    (if (i32.ne (i32.load8_u (i32.const 512)) (i32.const 0)) (then (return (call $fail (i32.const 32)))))
    (local.set $fut (i32.load (i32.const 520)))
    (call $fresp_get (local.get $fut) (i32.const 600))
    (if (i32.ne (i32.load8_u (i32.const 616)) (i32.const 1)) (then (return (call $fail (i32.const 33))))) ;; Err(error-code)
    (if (i32.ne (i32.load8_u (i32.const 624)) (i32.const 12)) (then (return (call $fail (i32.const 34))))) ;; TLS-protocol-error = 12

    (i32.const 0)
  )
)
"#
    ));

    // Build Component importing wasi:http/types, wasi:http/outgoing-handler, streams, poll, exit.
    let mut comp = COMPONENT_PREAMBLE.to_vec();
    push_sec(&mut comp, 1, &mem_shim); // core mod 0
    push_sec(&mut comp, 1, &core); // core mod 1
    push_sec(&mut comp, 2, &[1, 0x00, 0, 0]); // core inst 0 = mem_shim

    // Alias memory 0 + cabi_realloc (core func 0) from core inst 0.
    let mut ca = vec![2];
    ca.extend_from_slice(&[0x00, 0x02, 0x01, 0]);
    push_str_leb(&mut ca, "memory");
    ca.extend_from_slice(&[0x00, 0x00, 0x01, 0]);
    push_str_leb(&mut ca, "cabi_realloc");
    push_sec(&mut comp, 6, &ca);

    // Types: 0=instance{}, 1=result<_, _>, 2=func() -> type 1
    push_sec(
        &mut comp,
        7,
        &[3, 0x42, 0, 0x6a, 0x00, 0x00, 0x40, 0x00, 0x00, 0x01],
    );

    let mut imps = vec![5];
    for name in [
        "wasi:http/types@0.2.0",
        "wasi:http/outgoing-handler@0.2.0",
        "wasi:io/streams@0.2.0",
        "wasi:io/poll@0.2.0",
        "wasi:cli/exit@0.2.0",
    ] {
        imps.push(0x01);
        push_str_leb(&mut imps, name);
        imps.extend_from_slice(&[0x05, 0]);
    }
    push_sec(&mut comp, 10, &imps);

    // 24 component-func aliases (indices 0..24) -> lowered to core funcs 1..25.
    let mut aliases = vec![24];
    for (inst, name) in [
        (0u8, "[constructor]fields"),
        (0, "[method]fields.append"),
        (0, "[method]fields.has"),
        (0, "[constructor]outgoing-request"),
        (0, "[method]outgoing-request.set-method"),
        (0, "[method]outgoing-request.set-scheme"),
        (0, "[method]outgoing-request.set-authority"),
        (0, "[method]outgoing-request.set-path-with-query"),
        (0, "[method]outgoing-request.body"),
        (0, "[method]outgoing-body.write"),
        (0, "[static]outgoing-body.finish"),
        (0, "[method]future-incoming-response.subscribe"),
        (0, "[method]future-incoming-response.get"),
        (0, "[method]incoming-response.status"),
        (0, "[method]incoming-response.headers"),
        (0, "[method]incoming-response.consume"),
        (0, "[method]incoming-body.stream"),
        (0, "[static]incoming-body.finish"),
        (0, "[method]future-trailers.get"),
        (1, "handle"),
        (2, "[method]output-stream.blocking-write-and-flush"),
        (2, "[method]input-stream.blocking-read"),
        (3, "[method]pollable.block"),
        (4, "exit"),
    ] {
        aliases.extend_from_slice(&[0x01, 0x00, inst]);
        push_str_leb(&mut aliases, name);
    }
    push_sec(&mut comp, 6, &aliases);

    // Lower all 24 funcs with Memory(0) + Realloc(0) -> core funcs 1..=24.
    let mut lowers = vec![24];
    for i in 0u8..24 {
        lowers.extend_from_slice(&[0x01, 0x00, i, 2, 0x03, 0, 0x04, 0]);
    }
    push_sec(&mut comp, 8, &lowers);

    // Core instances: 1..5 (one per WASI interface) + 6 (instantiating core module 1).
    let mut cis = vec![6];
    let groups: &[(&str, &[(u8, &str)])] = &[
        (
            "http-types",
            &[
                (1, "[constructor]fields"),
                (2, "[method]fields.append"),
                (3, "[method]fields.has"),
                (4, "[constructor]outgoing-request"),
                (5, "[method]outgoing-request.set-method"),
                (6, "[method]outgoing-request.set-scheme"),
                (7, "[method]outgoing-request.set-authority"),
                (8, "[method]outgoing-request.set-path-with-query"),
                (9, "[method]outgoing-request.body"),
                (10, "[method]outgoing-body.write"),
                (11, "[static]outgoing-body.finish"),
                (12, "[method]future-incoming-response.subscribe"),
                (13, "[method]future-incoming-response.get"),
                (14, "[method]incoming-response.status"),
                (15, "[method]incoming-response.headers"),
                (16, "[method]incoming-response.consume"),
                (17, "[method]incoming-body.stream"),
                (18, "[static]incoming-body.finish"),
                (19, "[method]future-trailers.get"),
            ],
        ),
        ("http-out", &[(20, "handle")]),
        (
            "streams",
            &[
                (21, "[method]output-stream.blocking-write-and-flush"),
                (22, "[method]input-stream.blocking-read"),
            ],
        ),
        ("poll", &[(23, "[method]pollable.block")]),
        ("exit", &[(24, "exit")]),
    ];
    for &(_, entries) in groups {
        cis.push(0x01);
        cis.push(entries.len() as u8);
        for &(fidx, name) in entries {
            push_str_leb(&mut cis, name);
            cis.extend_from_slice(&[0x00, fidx]);
        }
    }
    // Core instance 6 = instantiate core module 1
    cis.extend_from_slice(&[0x00, 1, 6]);
    push_str_leb(&mut cis, "env");
    cis.extend_from_slice(&[0x12, 0]);
    for (idx, &(mod_name, _)) in groups.iter().enumerate() {
        push_str_leb(&mut cis, mod_name);
        cis.extend_from_slice(&[0x12, (idx + 1) as u8]);
    }
    push_sec(&mut comp, 2, &cis);

    // Alias "run" from core instance 6 -> core func 25, lift -> comp func 24, export "run".
    let mut ar = vec![1, 0x00, 0x00, 0x01, 6];
    push_str_leb(&mut ar, "run");
    push_sec(&mut comp, 6, &ar);
    push_sec(&mut comp, 8, &[1, 0x00, 0x00, 25, 0, 2]);
    let mut ex = vec![1, 0x00];
    push_str_leb(&mut ex, "run");
    ex.extend_from_slice(&[0x01, 24, 0x00]);
    push_sec(&mut comp, 11, &ex);

    let plan = decode_component(&comp)
        .expect("decode wasi:http client component")
        .encode_plan()
        .expect("encode plan");

    let policy = shoken::NetPolicy::loopback_only();
    let (res, _) = run_wasi_domain_with_net(
        WasiRunCfg {
            mode: 1,
            export_name: "",
            payload: &plan,
            argv: vec![],
            env: vec![],
            cwd: None,
            preopen_dirs: &[],
            allow_random: false,
            fuel_budget: None,
        },
        Some(policy),
    );
    assert_eq!(res, Ok(0), "wasi:http client component failed: {res:?}");
    let _ = srv_thread.join();
}

/// Build a reusable `wasi:http/incoming-handler@0.2.0` component whose persistent
/// instance increments a request counter across calls and replies with
/// `HTTP 200`, header `x-count: <n>`, and body `ok:<n>:<body_len>`.
fn build_wasi_http_server_component() -> Vec<u8> {
    let mem_shim = wat_bytes(
        r#"(module
          (memory (export "memory") 2)
          (global $bump (mut i32) (i32.const 4096))
          (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32)
            (local $p i32)
            (local.set $p (global.get $bump))
            (global.set $bump (i32.add (local.get $p) (i32.and (i32.add (local.get 3) (i32.const 15)) (i32.const -16))))
            (local.get $p)
          )
        )"#,
    );

    let core = wat_bytes(
        r#"
(module
  (import "env" "memory" (memory 2))
  (import "http-types" "[method]incoming-request.consume" (func $req_consume (param i32 i32)))
  (import "http-types" "[method]incoming-body.stream" (func $ibody_stream (param i32 i32)))
  (import "http-types" "[constructor]fields" (func $fields_new (result i32)))
  (import "http-types" "[method]fields.append" (func $fields_append (param i32 i32 i32 i32 i32 i32)))
  (import "http-types" "[constructor]outgoing-response" (func $resp_new (param i32) (result i32)))
  (import "http-types" "[method]outgoing-response.set-status-code" (func $resp_set_status (param i32 i32) (result i32)))
  (import "http-types" "[method]outgoing-response.body" (func $resp_body (param i32 i32)))
  (import "http-types" "[method]outgoing-body.write" (func $obody_write (param i32 i32)))
  (import "http-types" "[static]outgoing-body.finish" (func $obody_finish (param i32 i32 i32 i32)))
  (import "http-types" "[static]response-outparam.set" (func $outparam_set (param i32 i32 i32)))
  (import "streams" "[method]input-stream.blocking-read" (func $in_read (param i32 i64 i32)))
  (import "streams" "[method]output-stream.blocking-write-and-flush" (func $out_write (param i32 i32 i32 i32)))

  (global $count (mut i32) (i32.const 0))

  (data (i32.const 0) "x-count")    ;; 0..7
  (data (i32.const 16) "ok:0:0")    ;; 16..22 (mutated in-place per request)

  (func (export "handle") (param $req i32) (param $outparam i32)
    (local $n i32) (local $ib i32) (local $is i32) (local $blen i32)
    (local $f i32) (local $resp i32) (local $ob i32) (local $os i32)

    (local.set $n (i32.add (global.get $count) (i32.const 1)))
    (global.set $count (local.get $n))

    ;; Consume incoming request body and measure byte length
    (call $req_consume (local.get $req) (i32.const 512))
    (local.set $ib (i32.load (i32.const 516)))
    (call $ibody_stream (local.get $ib) (i32.const 512))
    (local.set $is (i32.load (i32.const 516)))
    (call $in_read (local.get $is) (i64.const 64) (i32.const 512))
    (if (i32.eq (i32.load8_u (i32.const 512)) (i32.const 0))
      (then (local.set $blen (i32.load (i32.const 520))))
      (else (local.set $blen (i32.const 0)))
    )

    ;; Patch ASCII digits into "ok:<n>:<blen>" at 16..22 and header digit at 32
    (i32.store8 (i32.const 19) (i32.add (i32.const 48) (local.get $n)))
    (i32.store8 (i32.const 21) (i32.add (i32.const 48) (local.get $blen)))
    (i32.store8 (i32.const 32) (i32.add (i32.const 48) (local.get $n)))

    ;; Build outgoing-response with header x-count: <n>
    (local.set $f (call $fields_new))
    (call $fields_append (local.get $f) (i32.const 0) (i32.const 7) (i32.const 32) (i32.const 1) (i32.const 512))
    (local.set $resp (call $resp_new (local.get $f)))
    (drop (call $resp_set_status (local.get $resp) (i32.const 200)))
    (call $resp_body (local.get $resp) (i32.const 512))
    (local.set $ob (i32.load (i32.const 516)))
    (call $obody_write (local.get $ob) (i32.const 512))
    (local.set $os (i32.load (i32.const 516)))
    (call $out_write (local.get $os) (i32.const 16) (i32.const 6) (i32.const 512))
    (call $obody_finish (local.get $ob) (i32.const 0) (i32.const 0) (i32.const 512))

    ;; Deliver response via response-outparam.set(outparam, Ok(resp))
    (call $outparam_set (local.get $outparam) (i32.const 0) (local.get $resp))
  )
)
"#,
    );

    let mut comp = COMPONENT_PREAMBLE.to_vec();
    push_sec(&mut comp, 1, &mem_shim); // core mod 0
    push_sec(&mut comp, 1, &core); // core mod 1
    push_sec(&mut comp, 2, &[1, 0x00, 0, 0]); // core inst 0 = mem_shim

    // Alias memory 0 + cabi_realloc (core func 0) from core inst 0.
    let mut ca = vec![2];
    ca.extend_from_slice(&[0x00, 0x02, 0x01, 0]);
    push_str_leb(&mut ca, "memory");
    ca.extend_from_slice(&[0x00, 0x00, 0x01, 0]);
    push_str_leb(&mut ca, "cabi_realloc");
    push_sec(&mut comp, 6, &ca);

    // Types: 0 = instance{}, 1 = func (param "req" u32) (param "out" u32)
    let mut types = vec![2, 0x42, 0, 0x40, 2];
    push_str_leb(&mut types, "req");
    types.push(0x79); // u32
    push_str_leb(&mut types, "out");
    types.push(0x79); // u32
    types.extend_from_slice(&[0x01, 0x00]); // empty results
    push_sec(&mut comp, 7, &types);

    // Import wasi:http/types@0.2.0 (inst 0) and wasi:io/streams@0.2.0 (inst 1).
    let mut imps = vec![2];
    for name in ["wasi:http/types@0.2.0", "wasi:io/streams@0.2.0"] {
        imps.push(0x01);
        push_str_leb(&mut imps, name);
        imps.extend_from_slice(&[0x05, 0]);
    }
    push_sec(&mut comp, 10, &imps);

    // 12 component-func aliases (0..12) -> lowered to core funcs 1..=12.
    let mut aliases = vec![12];
    for (inst, name) in [
        (0u8, "[method]incoming-request.consume"),
        (0, "[method]incoming-body.stream"),
        (0, "[constructor]fields"),
        (0, "[method]fields.append"),
        (0, "[constructor]outgoing-response"),
        (0, "[method]outgoing-response.set-status-code"),
        (0, "[method]outgoing-response.body"),
        (0, "[method]outgoing-body.write"),
        (0, "[static]outgoing-body.finish"),
        (0, "[static]response-outparam.set"),
        (1, "[method]input-stream.blocking-read"),
        (1, "[method]output-stream.blocking-write-and-flush"),
    ] {
        aliases.extend_from_slice(&[0x01, 0x00, inst]);
        push_str_leb(&mut aliases, name);
    }
    push_sec(&mut comp, 6, &aliases);

    let mut lowers = vec![12];
    for i in 0u8..12 {
        lowers.extend_from_slice(&[0x01, 0x00, i, 2, 0x03, 0, 0x04, 0]);
    }
    push_sec(&mut comp, 8, &lowers);

    // Core instances: 1 = http-types, 2 = streams, 3 = core module 1.
    let mut cis = vec![3];
    cis.push(0x01);
    cis.push(10);
    for (fidx, name) in [
        (1u8, "[method]incoming-request.consume"),
        (2, "[method]incoming-body.stream"),
        (3, "[constructor]fields"),
        (4, "[method]fields.append"),
        (5, "[constructor]outgoing-response"),
        (6, "[method]outgoing-response.set-status-code"),
        (7, "[method]outgoing-response.body"),
        (8, "[method]outgoing-body.write"),
        (9, "[static]outgoing-body.finish"),
        (10, "[static]response-outparam.set"),
    ] {
        push_str_leb(&mut cis, name);
        cis.extend_from_slice(&[0x00, fidx]);
    }
    cis.push(0x01);
    cis.push(2);
    for (fidx, name) in [
        (11u8, "[method]input-stream.blocking-read"),
        (12, "[method]output-stream.blocking-write-and-flush"),
    ] {
        push_str_leb(&mut cis, name);
        cis.extend_from_slice(&[0x00, fidx]);
    }
    cis.extend_from_slice(&[0x00, 1, 3]);
    push_str_leb(&mut cis, "env");
    cis.extend_from_slice(&[0x12, 0]);
    push_str_leb(&mut cis, "http-types");
    cis.extend_from_slice(&[0x12, 1]);
    push_str_leb(&mut cis, "streams");
    cis.extend_from_slice(&[0x12, 2]);
    push_sec(&mut comp, 2, &cis);

    // Alias "handle" from core instance 3 -> core func 13, lift -> comp func 12 (type 1).
    let mut ah = vec![1, 0x00, 0x00, 0x01, 3];
    push_str_leb(&mut ah, "handle");
    push_sec(&mut comp, 6, &ah);
    push_sec(&mut comp, 8, &[1, 0x00, 0x00, 13, 0, 1]);

    // Component instance 2 = FromExports([("handle", Func(12))]).
    let mut comp_insts = vec![1, 0x01, 1, 0x00];
    push_str_leb(&mut comp_insts, "handle");
    comp_insts.extend_from_slice(&[0x01, 12]);
    push_sec(&mut comp, 5, &comp_insts);

    // Export component instance 2 as "wasi:http/incoming-handler@0.2.0".
    let mut ex = vec![1, 0x01];
    push_str_leb(&mut ex, "wasi:http/incoming-handler@0.2.0");
    ex.extend_from_slice(&[0x05, 2, 0x00]);
    push_sec(&mut comp, 11, &ex);
    comp
}

#[test]
fn component_model_wasi_http_incoming_handler_server() {
    use std::io::{Read, Write};
    use std::net::TcpStream;

    let comp = build_wasi_http_server_component();
    let plan = decode_component(&comp)
        .expect("decode wasi:http incoming-handler component")
        .encode_plan()
        .expect("encode plan");

    let wasi_mod = build_and_load_wasi_module();
    let kernel = Kernel::new(2);
    let (in_tx, in_rx) = kernel.create_channel(4, 16 * 1024 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(4, 1024 * 1024);

    let mut caps = CapTable::new();
    caps.set_allow_code_load(true);
    caps.set_net_policy(shoken::NetPolicy::loopback_only());
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    // Boot in BOOT_MODE_COMPONENT_SERVE (2), bind 127.0.0.1:0, max_requests = 3.
    let mut boot = encode_wasi_boot(2, "127.0.0.1:0", &[], &plan);
    boot.extend_from_slice(&0u32.to_le_bytes()); // svc_handle = 0
    boot.push(0u8); // reuse_port = false
    boot.extend_from_slice(&3u32.to_le_bytes()); // max_requests = 3
    in_tx.send_blocking(boot).unwrap();

    let mut spec = DomainSpec::new(wasi_mod, "wasi_run");
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    let dom = kernel.spawn(spec).unwrap();

    // Wait for ready message `[2, port_le2]`.
    let ready = out_rx.recv_blocking().expect("ready message from server");
    assert!(
        ready.len() >= 3 && ready[0] == 2,
        "expected server ready reply, got: {:?}",
        String::from_utf8_lossy(&ready)
    );
    let port = u16::from_le_bytes([ready[1], ready[2]]);
    assert!(port > 0, "ephemeral bound port must be > 0");

    // Request 1: GET /hello (empty body -> "ok:1:0", x-count: 1)
    {
        let mut c = TcpStream::connect(("127.0.0.1", port)).expect("connect req 1");
        c.set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        c.write_all(b"GET /hello HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .unwrap();
        let mut resp = String::new();
        c.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "req1: {resp:?}");
        assert!(resp.contains("x-count: 1\r\n"), "req1: {resp:?}");
        assert!(resp.ends_with("\r\n\r\nok:1:0"), "req1: {resp:?}");
    }

    // Request 2: POST /data with 5-byte body -> persistent instance counter == 2 ("ok:2:5")
    {
        let mut c = TcpStream::connect(("127.0.0.1", port)).expect("connect req 2");
        c.set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        c.write_all(
            b"POST /data HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\nConnection: close\r\n\r\nabcde",
        )
        .unwrap();
        let mut resp = String::new();
        c.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "req2: {resp:?}");
        assert!(resp.contains("x-count: 2\r\n"), "req2: {resp:?}");
        assert!(resp.ends_with("\r\n\r\nok:2:5"), "req2: {resp:?}");
    }

    // Request 3: Expect: 100-continue receives interim 100 Continue before sending upload body.
    {
        let mut c = TcpStream::connect(("127.0.0.1", port)).expect("connect req 3");
        c.set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        c.write_all(
            b"POST /upload HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 4\r\nConnection: close\r\n\r\n",
        )
        .unwrap();
        let mut interim = [0u8; 25];
        c.read_exact(&mut interim).expect("read 100 Continue");
        assert_eq!(&interim, b"HTTP/1.1 100 Continue\r\n\r\n");
        c.write_all(b"wxyz").unwrap();
        let mut resp = String::new();
        c.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "req3: {resp:?}");
        assert!(resp.contains("x-count: 3\r\n"), "req3: {resp:?}");
        assert!(resp.ends_with("\r\n\r\nok:3:4"), "req3: {resp:?}");
    }

    // Server should exit cleanly with status 0 after max_requests = 3.
    let done = out_rx.recv_blocking().expect("done reply");
    let outcome = dom.join();
    drop(in_tx);
    assert!(outcome.result.is_ok(), "server domain trapped: {outcome:?}");
    assert_eq!(done[0], 0, "server returned error: {done:?}");
    assert_eq!(i32::from_le_bytes(done[1..5].try_into().unwrap()), 0);
}

fn run_component_wat(export: &str, wat: &str) -> (i32, std::time::Duration) {
    let buf = wast::parser::ParseBuffer::new(wat).expect("lex component wat");
    let mut parsed = wast::parser::parse::<wast::Wat<'_>>(&buf).expect("parse component wat");
    let comp_bytes = parsed.encode().expect("encode component wat");
    let plan = decode_component(&comp_bytes)
        .expect("decode component")
        .encode_plan()
        .expect("encode SHCP v3 plan");

    let wasi_mod = build_and_load_wasi_module();
    let kernel = Kernel::new(2);
    let (in_tx, in_rx) = kernel.create_channel(4, 16 * 1024 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(4, 1024 * 1024);

    let mut caps = CapTable::new();
    caps.set_allow_code_load(true);
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut boot = encode_wasi_boot(1, export, &[], &plan);
    boot.extend_from_slice(&0u32.to_le_bytes()); // svc_handle = 0
    in_tx.send_blocking(boot).unwrap();

    let t0 = std::time::Instant::now();
    let mut spec = DomainSpec::new(wasi_mod, "wasi_run");
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    let dom = kernel.spawn(spec).unwrap();

    let reply = out_rx.recv_blocking().expect("component reply");
    let elapsed = t0.elapsed();
    let outcome = dom.join();
    drop(in_tx);
    assert!(
        outcome.result.is_ok(),
        "component domain trapped: {outcome:?}"
    );
    assert_eq!(
        reply[0],
        0,
        "component failed: {}",
        String::from_utf8_lossy(&reply[5..])
    );
    let exit_code = i32::from_le_bytes(reply[1..5].try_into().unwrap());
    (exit_code, elapsed)
}

#[test]
fn cm_async_callbacks_streams_futures() {
    // Exercises callback-mode async export (`canon lift ... async (callback $cb)`),
    // task-local `context.{get,set}`, `error-context.{new,debug-message,drop}`,
    // `waitable-set.{new,poll,drop}`, `stream<u8>`, `future<u32>`, and `task.return`
    // across a YIELD -> callback -> EXIT cycle.
    let wat = r#"(component
      (core module $m
        (import "cm" "task_return" (func $task_return (param i32)))
        (import "cm" "ctx_get" (func $ctx_get (result i32)))
        (import "cm" "ctx_set" (func $ctx_set (param i32)))
        (import "cm" "err_new" (func $err_new (param i32 i32) (result i32)))
        (import "cm" "err_msg" (func $err_msg (param i32 i32)))
        (import "cm" "err_drop" (func $err_drop (param i32)))
        (import "cm" "ws_new" (func $ws_new (result i32)))
        (import "cm" "ws_poll" (func $ws_poll (param i32 i32) (result i32)))
        (import "cm" "ws_drop" (func $ws_drop (param i32)))
        (import "cm" "s_new" (func $s_new (result i64)))
        (import "cm" "s_drop_r" (func $s_drop_r (param i32)))
        (import "cm" "s_drop_w" (func $s_drop_w (param i32)))
        (import "cm" "f_new" (func $f_new (result i64)))
        (import "cm" "f_read" (func $f_read (param i32 i32) (result i32)))
        (import "cm" "f_write" (func $f_write (param i32 i32) (result i32)))
        (import "cm" "f_drop_r" (func $f_drop_r (param i32)))
        (import "cm" "f_drop_w" (func $f_drop_w (param i32)))

        (memory (export "mem") 2)
        (data (i32.const 0x100) "async-err-ok")
        (global $bump (mut i32) (i32.const 0x2000))

        (func (export "realloc") (param $op i32) (param $os i32) (param $al i32) (param $ns i32) (result i32)
          (local $p i32)
          (local.set $p (global.get $bump))
          (global.set $bump (i32.add (local.get $p) (i32.add (local.get $ns) (i32.const 16))))
          (local.get $p)
        )

        ;; Entry: sets context slot 0 = 0x1234, yields (callback code = 1).
        (func (export "run") (result i32)
          (call $ctx_set (i32.const 0x1234))
          (i32.const 1) ;; CALLBACK_YIELD
        )

        ;; Callback: verifies context slot 0 == 0x1234, tests error-context round-trip,
        ;; waitable-set poll -> EVENT_NONE, future<u32> async read+write rendezvous,
        ;; and calls task.return(Ok).
        (func (export "cb") (param $ev i32) (param $p1 i32) (param $p2 i32) (result i32)
          (local $ec i32)
          (local $msg_ptr i32)
          (local $msg_len i32)
          (local $ws i32)
          (local $pair i64)
          (local $fr i32)
          (local $fw i32)
          (local $sr i32)
          (local $sw i32)

          ;; 1. Verify context slot persisted across YIELD.
          (if (i32.ne (call $ctx_get) (i32.const 0x1234))
            (then (call $task_return (i32.const 1)) (return (i32.const 0))))

          ;; 2. Error-context round-trip ("async-err-ok", len 12).
          (local.set $ec (call $err_new (i32.const 0x100) (i32.const 12)))
          (call $err_msg (local.get $ec) (i32.const 0x200))
          (local.set $msg_ptr (i32.load (i32.const 0x200)))
          (local.set $msg_len (i32.load (i32.const 0x204)))
          (call $err_drop (local.get $ec))
          (if (i32.or
                (i32.ne (local.get $msg_len) (i32.const 12))
                (i32.ne (i32.load8_u (local.get $msg_ptr)) (i32.const 97))) ;; 'a'
            (then (call $task_return (i32.const 1)) (return (i32.const 0))))

          ;; 3. Waitable-set poll on empty set returns EVENT_NONE (0).
          (local.set $ws (call $ws_new))
          (if (i32.ne (call $ws_poll (local.get $ws) (i32.const 0x210)) (i32.const 0))
            (then (call $task_return (i32.const 1)) (return (i32.const 0))))
          (call $ws_drop (local.get $ws))

          ;; 4. Stream new + drop both ends cleanly.
          (local.set $pair (call $s_new))
          (local.set $sr (i32.wrap_i64 (local.get $pair)))
          (local.set $sw (i32.wrap_i64 (i64.shr_u (local.get $pair) (i64.const 32))))
          (call $s_drop_r (local.get $sr))
          (call $s_drop_w (local.get $sw))

          ;; 5. Future<u32> async read (BLOCKED) followed by async write (COMPLETED) transfers 0xCAFEBABE.
          (local.set $pair (call $f_new))
          (local.set $fr (i32.wrap_i64 (local.get $pair)))
          (local.set $fw (i32.wrap_i64 (i64.shr_u (local.get $pair) (i64.const 32))))
          (i32.store (i32.const 0x220) (i32.const 0))
          (i32.store (i32.const 0x224) (i32.const 0xCAFEBABE))
          (if (i32.ne (call $f_read (local.get $fr) (i32.const 0x220)) (i32.const -1))
            (then (call $task_return (i32.const 1)) (return (i32.const 0))))
          (if (i32.ne (call $f_write (local.get $fw) (i32.const 0x224)) (i32.const 0))
            (then (call $task_return (i32.const 1)) (return (i32.const 0))))
          (if (i32.ne (i32.load (i32.const 0x220)) (i32.const 0xCAFEBABE))
            (then (call $task_return (i32.const 1)) (return (i32.const 0))))
          (call $f_drop_r (local.get $fr))
          (call $f_drop_w (local.get $fw))

          ;; Success: task.return(Ok = 0) and CALLBACK_EXIT = 0.
          (call $task_return (i32.const 0))
          (i32.const 0)
        )
      )

      (core module $shim
        (memory (export "mem") 2)
        (func (export "realloc") (param i32 i32 i32 i32) (result i32) (i32.const 0))
      )
      (core instance $si (instantiate $shim))
      ;; Note: we instantiate $m with its own exported mem/realloc via a tiny two-module pattern.
      (core module $alloc
        (memory (export "mem") 2)
        (global $bump (mut i32) (i32.const 0x2000))
        (func (export "realloc") (param i32 i32 i32 i32) (result i32)
          (local $p i32)
          (local.set $p (global.get $bump))
          (global.set $bump (i32.add (local.get $p) (i32.add (local.get 3) (i32.const 16))))
          (local.get $p)
        )
      )
      (core instance $ai (instantiate $alloc))
      (alias core export $ai "mem" (core memory $mem))
      (alias core export $ai "realloc" (core func $realloc))

      (type $res (result))
      (type $st8 (stream u8))
      (type $fu32 (future u32))
      (type $run_ty (func async (result $res)))

      (core func $tr (canon task.return (result $res)))
      (core func $cg (canon context.get i32 0))
      (core func $cs (canon context.set i32 0))
      (core func $en (canon error-context.new (memory $mem)))
      (core func $em (canon error-context.debug-message (memory $mem) (realloc $realloc)))
      (core func $ed (canon error-context.drop))
      (core func $wsn (canon waitable-set.new))
      (core func $wsp (canon waitable-set.poll (memory $mem)))
      (core func $wsd (canon waitable-set.drop))
      (core func $sn (canon stream.new $st8))
      (core func $sdr (canon stream.drop-readable $st8))
      (core func $sdw (canon stream.drop-writable $st8))
      (core func $fn (canon future.new $fu32))
      (core func $fr (canon future.read $fu32 async (memory $mem)))
      (core func $fw (canon future.write $fu32 async (memory $mem)))
      (core func $fdr (canon future.drop-readable $fu32))
      (core func $fdw (canon future.drop-writable $fu32))

      ;; Re-define core module importing `$mem` from `$ai` so canonical ops and guest share one memory.
      (core module $worker
        (import "env" "mem" (memory 2))
        (import "cm" "task_return" (func $task_return (param i32)))
        (import "cm" "ctx_get" (func $ctx_get (result i32)))
        (import "cm" "ctx_set" (func $ctx_set (param i32)))
        (import "cm" "err_new" (func $err_new (param i32 i32) (result i32)))
        (import "cm" "err_msg" (func $err_msg (param i32 i32)))
        (import "cm" "err_drop" (func $err_drop (param i32)))
        (import "cm" "ws_new" (func $ws_new (result i32)))
        (import "cm" "ws_poll" (func $ws_poll (param i32 i32) (result i32)))
        (import "cm" "ws_drop" (func $ws_drop (param i32)))
        (import "cm" "s_new" (func $s_new (result i64)))
        (import "cm" "s_drop_r" (func $s_drop_r (param i32)))
        (import "cm" "s_drop_w" (func $s_drop_w (param i32)))
        (import "cm" "f_new" (func $f_new (result i64)))
        (import "cm" "f_read" (func $f_read (param i32 i32) (result i32)))
        (import "cm" "f_write" (func $f_write (param i32 i32) (result i32)))
        (import "cm" "f_drop_r" (func $f_drop_r (param i32)))
        (import "cm" "f_drop_w" (func $f_drop_w (param i32)))
        (data (i32.const 0x100) "async-err-ok")

        (func (export "run") (result i32)
          (call $ctx_set (i32.const 0x1234))
          (i32.const 1)
        )
        (func (export "cb") (param i32 i32 i32) (result i32)
          (local $ec i32) (local $mp i32) (local $ml i32) (local $ws i32)
          (local $pair i64) (local $fr i32) (local $fw i32) (local $sr i32) (local $sw i32)
          (if (i32.ne (call $ctx_get) (i32.const 0x1234))
            (then (call $task_return (i32.const 1)) (return (i32.const 0))))
          (local.set $ec (call $err_new (i32.const 0x100) (i32.const 12)))
          (call $err_msg (local.get $ec) (i32.const 0x200))
          (local.set $mp (i32.load (i32.const 0x200)))
          (local.set $ml (i32.load (i32.const 0x204)))
          (call $err_drop (local.get $ec))
          (if (i32.or (i32.ne (local.get $ml) (i32.const 12)) (i32.ne (i32.load8_u (local.get $mp)) (i32.const 97)))
            (then (call $task_return (i32.const 1)) (return (i32.const 0))))
          (local.set $ws (call $ws_new))
          (if (i32.ne (call $ws_poll (local.get $ws) (i32.const 0x210)) (i32.const 0))
            (then (call $task_return (i32.const 1)) (return (i32.const 0))))
          (call $ws_drop (local.get $ws))
          (local.set $pair (call $s_new))
          (local.set $sr (i32.wrap_i64 (local.get $pair)))
          (local.set $sw (i32.wrap_i64 (i64.shr_u (local.get $pair) (i64.const 32))))
          (call $s_drop_r (local.get $sr))
          (call $s_drop_w (local.get $sw))
          (local.set $pair (call $f_new))
          (local.set $fr (i32.wrap_i64 (local.get $pair)))
          (local.set $fw (i32.wrap_i64 (i64.shr_u (local.get $pair) (i64.const 32))))
          (i32.store (i32.const 0x220) (i32.const 0))
          (i32.store (i32.const 0x224) (i32.const 0xCAFEBABE))
          (if (i32.ne (call $f_read (local.get $fr) (i32.const 0x220)) (i32.const -1))
            (then (call $task_return (i32.const 1)) (return (i32.const 0))))
          (if (i32.ne (call $f_write (local.get $fw) (i32.const 0x224)) (i32.const 0))
            (then (call $task_return (i32.const 1)) (return (i32.const 0))))
          (if (i32.ne (i32.load (i32.const 0x220)) (i32.const 0xCAFEBABE))
            (then (call $task_return (i32.const 1)) (return (i32.const 0))))
          (call $f_drop_r (local.get $fr))
          (call $f_drop_w (local.get $fw))
          (call $task_return (i32.const 0))
          (i32.const 0)
        )
      )
      (core instance $env (export "mem" (memory $mem)))
      (core instance $cm
        (export "task_return" (func $tr))
        (export "ctx_get" (func $cg))
        (export "ctx_set" (func $cs))
        (export "err_new" (func $en))
        (export "err_msg" (func $em))
        (export "err_drop" (func $ed))
        (export "ws_new" (func $wsn))
        (export "ws_poll" (func $wsp))
        (export "ws_drop" (func $wsd))
        (export "s_new" (func $sn))
        (export "s_drop_r" (func $sdr))
        (export "s_drop_w" (func $sdw))
        (export "f_new" (func $fn))
        (export "f_read" (func $fr))
        (export "f_write" (func $fw))
        (export "f_drop_r" (func $fdr))
        (export "f_drop_w" (func $fdw))
      )
      (core instance $wi (instantiate $worker (with "env" (instance $env)) (with "cm" (instance $cm))))
      (alias core export $wi "run" (core func $run_core))
      (alias core export $wi "cb" (core func $cb_core))
      (func $run_lifted (type $run_ty) (canon lift (core func $run_core) async (callback $cb_core)))
      (export "run" (func $run_lifted))
    )"#;

    let (code, _) = run_component_wat("run", wat);
    assert_eq!(code, 0);
}

#[test]
fn cm_async_stackful_stream_throughput() {
    // End-to-end test of TWO concurrent stackful async subtasks (`canon lift ... async`
    // without callback, running on shoken cooperative sub-fibers) streaming 1 MiB
    // (2 x 32 chunks x 16 KiB) over `stream<u8>` into a stackful async consumer that
    // multiplexes both streams + subtasks via `waitable-set.wait`, verifying exact
    // byte-level checksums and measuring guest-to-guest `stream<u8>` throughput.
    let wat = r#"(component
      ;; Nested stackful producer component: writes $chunks blocks of 16 KiB filled with $seed
      ;; synchronously to $sw (suspending its shoken sub-fiber until consumer reads), yields
      ;; cooperatively via `thread.yield`, drops $sw, and calls `task.return(total_bytes)`.
      (component $producer_comp
        (type $st8 (stream u8))
        (type $prod_ty (func async (param "sw" $st8) (param "seed" u32) (param "chunks" u32) (result u32)))

        (core module $alloc
          (memory (export "mem") 2)
        )
        (core instance $ai (instantiate $alloc))
        (alias core export $ai "mem" (core memory $mem))

        (core func $tr (canon task.return (result u32)))
        (core func $ty (canon thread.yield))
        (core func $sw_sync (canon stream.write $st8 (memory $mem)))
        (core func $sdw (canon stream.drop-writable $st8))

        (core module $pm
          (import "env" "mem" (memory 2))
          (import "cm" "task_return" (func $task_return (param i32)))
          (import "cm" "yield" (func $yield (result i32)))
          (import "cm" "s_write" (func $s_write (param i32 i32 i32) (result i32)))
          (import "cm" "s_drop_w" (func $s_drop_w (param i32)))

          (func (export "produce") (param $sw i32) (param $seed i32) (param $chunks i32)
            (local $i i32)
            (local $off i32)
            (local $res i32)
            (local $total i32)
            ;; Fill 16 KiB buffer at 0x10000 with $seed byte.
            (memory.fill (i32.const 0x10000) (local.get $seed) (i32.const 16384))
            (loop $l
              (if (i32.lt_u (local.get $i) (local.get $chunks))
                (then
                  (local.set $res (call $s_write (local.get $sw) (i32.const 0x10000) (i32.const 16384)))
                  ;; Low 4 bits must be 0 (COMPLETED), count = res >> 4
                  (if (i32.ne (i32.and (local.get $res) (i32.const 0xF)) (i32.const 0))
                    (then (unreachable)))
                  (local.set $total (i32.add (local.get $total) (i32.shr_u (local.get $res) (i32.const 4))))
                  (drop (call $yield))
                  (local.set $i (i32.add (local.get $i) (i32.const 1)))
                  (br $l)
                )
              )
            )
            (call $s_drop_w (local.get $sw))
            (call $task_return (local.get $total))
          )
        )
        (core instance $env (export "mem" (memory $mem)))
        (core instance $cm
          (export "task_return" (func $tr))
          (export "yield" (func $ty))
          (export "s_write" (func $sw_sync))
          (export "s_drop_w" (func $sdw))
        )
        (core instance $pi (instantiate $pm (with "env" (instance $env)) (with "cm" (instance $cm))))
        (alias core export $pi "produce" (core func $prod_core))
        (func $prod_lifted (type $prod_ty) (canon lift (core func $prod_core) async (memory $mem)))
        (export "produce" (func $prod_lifted))
      )

      (instance $p1 (instantiate $producer_comp))
      (instance $p2 (instantiate $producer_comp))
      (alias export $p1 "produce" (func $produce1))
      (alias export $p2 "produce" (func $produce2))

      (core module $alloc
        (memory (export "mem") 4)
      )
      (core instance $ai (instantiate $alloc))
      (alias core export $ai "mem" (core memory $mem))

      (type $res (result))
      (type $st8 (stream u8))
      (type $run_ty (func async (result $res)))

      (core func $tr (canon task.return (result $res)))
      (core func $call_p1 (canon lower (func $produce1) async (memory $mem)))
      (core func $call_p2 (canon lower (func $produce2) async (memory $mem)))
      (core func $sn (canon stream.new $st8))
      (core func $sr (canon stream.read $st8 async (memory $mem)))
      (core func $sdr (canon stream.drop-readable $st8))
      (core func $sd (canon subtask.drop))
      (core func $wsn (canon waitable-set.new))
      (core func $wsw (canon waitable-set.wait (memory $mem)))
      (core func $wsd (canon waitable-set.drop))
      (core func $wj (canon waitable.join))

      (core module $consumer
        (import "env" "mem" (memory 4))
        (import "cm" "task_return" (func $task_return (param i32)))
        (import "cm" "p1" (func $p1 (param i32 i32 i32 i32) (result i32)))
        (import "cm" "p2" (func $p2 (param i32 i32 i32 i32) (result i32)))
        (import "cm" "s_new" (func $s_new (result i64)))
        (import "cm" "s_read" (func $s_read (param i32 i32 i32) (result i32)))
        (import "cm" "s_drop_r" (func $s_drop_r (param i32)))
        (import "cm" "sub_drop" (func $sub_drop (param i32)))
        (import "cm" "ws_new" (func $ws_new (result i32)))
        (import "cm" "ws_wait" (func $ws_wait (param i32 i32) (result i32)))
        (import "cm" "ws_drop" (func $ws_drop (param i32)))
        (import "cm" "w_join" (func $w_join (param i32 i32)))

        (func (export "run")
          (local $ws i32)
          (local $pair i64)
          (local $r1 i32) (local $w1 i32)
          (local $r2 i32) (local $w2 i32)
          (local $sub1 i32) (local $sub2 i32)
          (local $open i32)
          (local $ev i32) (local $h i32) (local $payload i32)
          (local $st i32) (local $n i32)
          (local $sum1 i64) (local $sum2 i64)
          (local $k i32)
          (local $buf i32)

          (local.set $ws (call $ws_new))
          ;; Create two stream<u8> channels.
          (local.set $pair (call $s_new))
          (local.set $r1 (i32.wrap_i64 (local.get $pair)))
          (local.set $w1 (i32.wrap_i64 (i64.shr_u (local.get $pair) (i64.const 32))))
          (local.set $pair (call $s_new))
          (local.set $r2 (i32.wrap_i64 (local.get $pair)))
          (local.set $w2 (i32.wrap_i64 (i64.shr_u (local.get $pair) (i64.const 32))))

          ;; Spawn TWO concurrent stackful producer subtasks (32 x 16 KiB = 512 KiB each -> 1 MiB total):
          ;; producer 1 fills with byte 3; producer 2 fills with byte 5.
          (local.set $sub1 (i32.shr_u (call $p1 (local.get $w1) (i32.const 3) (i32.const 32) (i32.const 0x100)) (i32.const 4)))
          (local.set $sub2 (i32.shr_u (call $p2 (local.get $w2) (i32.const 5) (i32.const 32) (i32.const 0x104)) (i32.const 4)))

          (call $w_join (local.get $r1) (local.get $ws))
          (call $w_join (local.get $r2) (local.get $ws))
          (call $w_join (local.get $sub1) (local.get $ws))
          (call $w_join (local.get $sub2) (local.get $ws))

          ;; Prime async reads on both streams (r1 -> 0x10000, r2 -> 0x20000).
          (drop (call $s_read (local.get $r1) (i32.const 0x10000) (i32.const 16384)))
          (drop (call $s_read (local.get $r2) (i32.const 0x20000) (i32.const 16384)))
          (local.set $open (i32.const 4)) ;; 2 streams + 2 subtasks

          (loop $wait_loop
            (if (i32.gt_u (local.get $open) (i32.const 0))
              (then
                (local.set $ev (call $ws_wait (local.get $ws) (i32.const 0x200)))
                (local.set $h (i32.load (i32.const 0x200)))
                (local.set $payload (i32.load (i32.const 0x204)))
                ;; EVENT_SUBTASK (1): decrement open when state == SUBTASK_RETURNED (2).
                (if (i32.eq (local.get $ev) (i32.const 1))
                  (then
                    (if (i32.eq (local.get $payload) (i32.const 2))
                      (then
                        (call $sub_drop (local.get $h))
                        (local.set $open (i32.sub (local.get $open) (i32.const 1)))
                      )
                    )
                    (br $wait_loop)
                  )
                )
                ;; EVENT_STREAM_READ (2): sum received bytes and re-issue read until DROPPED (1).
                (if (i32.eq (local.get $ev) (i32.const 2))
                  (then
                    (local.set $st (i32.and (local.get $payload) (i32.const 0xF)))
                    (local.set $n (i32.shr_u (local.get $payload) (i32.const 4)))
                    (local.set $buf (select (i32.const 0x10000) (i32.const 0x20000) (i32.eq (local.get $h) (local.get $r1))))
                    (local.set $k (i32.const 0))
                    (loop $sum_l
                      (if (i32.lt_u (local.get $k) (local.get $n))
                        (then
                          (if (i32.eq (local.get $h) (local.get $r1))
                            (then (local.set $sum1 (i64.add (local.get $sum1) (i64.extend_i32_u (i32.load8_u (i32.add (local.get $buf) (local.get $k)))))))
                            (else (local.set $sum2 (i64.add (local.get $sum2) (i64.extend_i32_u (i32.load8_u (i32.add (local.get $buf) (local.get $k)))))))
                          )
                          (local.set $k (i32.add (local.get $k) (i32.const 1)))
                          (br $sum_l)
                        )
                      )
                    )
                    (if (i32.eq (local.get $st) (i32.const 1))
                      (then
                        (call $s_drop_r (local.get $h))
                        (local.set $open (i32.sub (local.get $open) (i32.const 1)))
                      )
                      (else
                        ;; Re-issue read; if it completes synchronously, handle inline!
                        (block $re_done
                          (loop $re_read
                            (local.set $payload (call $s_read (local.get $h) (local.get $buf) (i32.const 16384)))
                            (br_if $re_done (i32.eq (local.get $payload) (i32.const -1)))
                            (local.set $st (i32.and (local.get $payload) (i32.const 0xF)))
                            (local.set $n (i32.shr_u (local.get $payload) (i32.const 4)))
                            (local.set $k (i32.const 0))
                            (loop $sum_l2
                              (if (i32.lt_u (local.get $k) (local.get $n))
                                (then
                                  (if (i32.eq (local.get $h) (local.get $r1))
                                    (then (local.set $sum1 (i64.add (local.get $sum1) (i64.extend_i32_u (i32.load8_u (i32.add (local.get $buf) (local.get $k)))))))
                                    (else (local.set $sum2 (i64.add (local.get $sum2) (i64.extend_i32_u (i32.load8_u (i32.add (local.get $buf) (local.get $k)))))))
                                  )
                                  (local.set $k (i32.add (local.get $k) (i32.const 1)))
                                  (br $sum_l2)
                                )
                              )
                            )
                            (if (i32.eq (local.get $st) (i32.const 1))
                              (then
                                (call $s_drop_r (local.get $h))
                                (local.set $open (i32.sub (local.get $open) (i32.const 1)))
                                (br $re_done)
                              )
                            )
                            (br $re_read)
                          )
                        )
                      )
                    )
                    (br $wait_loop)
                  )
                )
              )
            )
          )

          (call $ws_drop (local.get $ws))

          ;; Verify exact retptr values (524288 each) and byte sums (524288*3 = 1572864, 524288*5 = 2621440).
          (if (i32.or
                (i32.ne (i32.load (i32.const 0x100)) (i32.const 524288))
                (i32.ne (i32.load (i32.const 0x104)) (i32.const 524288)))
            (then (call $task_return (i32.const 1)) (return)))
          (if (i32.or
                (i64.ne (local.get $sum1) (i64.const 1572864))
                (i64.ne (local.get $sum2) (i64.const 2621440)))
            (then (call $task_return (i32.const 1)) (return)))

          (call $task_return (i32.const 0))
        )
      )

      (core instance $env (export "mem" (memory $mem)))
      (core instance $cm
        (export "task_return" (func $tr))
        (export "p1" (func $call_p1))
        (export "p2" (func $call_p2))
        (export "s_new" (func $sn))
        (export "s_read" (func $sr))
        (export "s_drop_r" (func $sdr))
        (export "sub_drop" (func $sd))
        (export "ws_new" (func $wsn))
        (export "ws_wait" (func $wsw))
        (export "ws_drop" (func $wsd))
        (export "w_join" (func $wj))
      )
      (core instance $ci (instantiate $consumer (with "env" (instance $env)) (with "cm" (instance $cm))))
      (alias core export $ci "run" (core func $run_core))
      (func $run_lifted (type $run_ty) (canon lift (core func $run_core) async (memory $mem)))
      (export "run" (func $run_lifted))
    )"#;

    let (code, elapsed) = run_component_wat("run", wat);
    assert_eq!(code, 0);
    let mib_s = 1.0 / elapsed.as_secs_f64();
    eprintln!(
        "concurrent 2x stackful producer -> stackful consumer 1 MiB stream<u8>: {:?} ({mib_s:.1} MiB/s incl. startup)",
        elapsed
    );
}

#[test]
fn wasi03_core_interfaces() {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    // Sandbox directory for WASI 0.3 filesystem stream read/write/readdir tests.
    let dir = std::env::temp_dir().join(format!(
        "sho_wasi03_fs_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("seed.txt"), b"hello-03").unwrap();

    // Loopback TCP echo server for WASI 0.3 tcp-socket.connect/send/receive.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let echo_port = listener.local_addr().unwrap().port();
    let echo_thread = std::thread::spawn(move || {
        if let Ok((mut s, _)) = listener.accept() {
            let mut buf = [0u8; 6];
            if s.read_exact(&mut buf).is_ok() {
                let mut reply = b"echo:".to_vec();
                reply.extend_from_slice(&buf);
                let _ = s.write_all(&reply);
            }
        }
    });

    // Component importing WASI 0.3 clocks, random, cli/stdout, filesystem, and sockets
    // and exporting `wasi:cli/run@0.3.0#run` as an async function.
    let wat = format!(
        r#"(component
      (type $st8 (stream u8))
      (type $res_unit (result))

      ;; 1. Import wasi:clocks/monotonic-clock@0.3.0
      (type $mc_ty (instance
        (export "now" (func (result u64)))
        (export "get-resolution" (func (result u64)))
        (export "wait-for" (func async (param "how-long" u64)))
      ))
      (import "wasi:clocks/monotonic-clock@0.3.0" (instance $mc (type $mc_ty)))

      ;; 2. Import wasi:clocks/system-clock@0.3.0
      (type $instant (record (field "seconds" s64) (field "nanoseconds" u32)))
      (type $sc_ty (instance
        (export "now" (func (result $instant)))
      ))
      (import "wasi:clocks/system-clock@0.3.0" (instance $sc (type $sc_ty)))

      ;; 3. Import wasi:random/random@0.3.0
      (type $rand_ty (instance
        (export "get-random-u64" (func (result u64)))
      ))
      (import "wasi:random/random@0.3.0" (instance $rnd (type $rand_ty)))

      ;; 4. Import wasi:cli/stdout@0.3.0
      (type $cli_err (enum "io" "illegal-byte-sequence" "pipe" "would-block"))
      (type $cli_res (result (error $cli_err)))
      (type $stdout_ty (instance
        (export "write-via-stream" (func async (param "data" $st8) (result $cli_res)))
      ))
      (import "wasi:cli/stdout@0.3.0" (instance $stdout (type $stdout_ty)))

      ;; 5. Import wasi:filesystem/types@0.3.0 & preopens@0.3.0
      (type $fs_err (enum
        "access" "would-block" "already" "bad-descriptor" "busy" "deadlock" "quota" "exist"
        "file-too-large" "illegal-byte-sequence" "in-progress" "interrupted" "invalid" "io"
        "is-directory" "loop" "too-many-links" "message-size" "name-too-long" "no-device"
        "no-entry" "no-lock" "insufficient-memory" "insufficient-space" "not-directory"
        "not-empty" "not-recoverable" "unsupported" "no-tty" "no-such-device" "overflow"
        "not-permitted" "pipe" "read-only" "invalid-seek" "text-file-busy" "cross-device"
      ))
      (type $fs_res_unit (result (error $fs_err)))
      (type $fs_fut (future $fs_res_unit))
      (type $fs_read_ret (tuple $st8 $fs_fut))
      (type $fs_types_ty (instance
        (export "descriptor" (type (sub resource)))
        (alias outer 1 $st8 (type $st8_i))
        (alias outer 1 $fs_err (type $fs_err_i))
        (alias outer 1 $fs_res_unit (type $fs_res_u_i))
        (alias outer 1 $fs_read_ret (type $fs_rr_i))
        (type $desc_b (borrow 0))
        (type $desc_o (own 0))
        (type $open_res (result $desc_o (error $fs_err_i)))
        (type $pflags (flags "symlink-follow"))
        (type $oflags (flags "create" "directory" "exclusive" "truncate"))
        (type $dflags (flags "read" "write" "file-integrity-sync" "data-integrity-sync" "requested-write-sync" "mutate-directory"))
        (export "[method]descriptor.open-at" (func async (param "self" $desc_b) (param "path-flags" $pflags) (param "path" string) (param "open-flags" $oflags) (param "flags" $dflags) (result $open_res)))
        (export "[method]descriptor.read-via-stream" (func (param "self" $desc_b) (param "offset" u64) (result $fs_rr_i)))
        (export "[method]descriptor.write-via-stream" (func async (param "self" $desc_b) (param "data" $st8_i) (param "offset" u64) (result $fs_res_u_i)))
      ))
      (import "wasi:filesystem/types@0.3.0" (instance $fs_types (type $fs_types_ty)))
      (alias export $fs_types "descriptor" (type $desc))
      (type $desc_own (own $desc))
      (type $preopen_entry (tuple $desc_own string))
      (type $preopen_list (list $preopen_entry))
      (type $preopens_ty (instance
        (alias outer 1 $preopen_list (type $pl))
        (export "get-directories" (func (result $pl)))
      ))
      (import "wasi:filesystem/preopens@0.3.0" (instance $preopens (type $preopens_ty)))

      ;; 6. Import wasi:sockets/types@0.3.0 & ip-name-lookup@0.3.0
      (type $sock_err (enum
        "unknown" "access-denied" "not-supported" "invalid-argument" "out-of-memory" "timeout"
        "concurrency-conflict" "not-in-progress" "would-block" "invalid-state" "new-socket-limit"
        "address-not-bindable" "address-in-use" "remote-unreachable" "connection-refused"
        "connection-reset" "connection-aborted" "datagram-too-large" "name-unresolvable"
        "temporary-resolver-failure" "permanent-resolver-failure"
      ))
      (type $addr_fam (enum "ipv4" "ipv6"))
      (type $ipv4_addr (tuple u8 u8 u8 u8))
      (type $ipv6_addr (tuple u16 u16 u16 u16 u16 u16 u16 u16))
      (type $ipv4_sock (record (field "port" u16) (field "address" $ipv4_addr)))
      (type $ipv6_sock (record (field "port" u16) (field "flow-info" u32) (field "address" $ipv6_addr) (field "scope-id" u32)))
      (type $ip_sock_addr (variant (case "ipv4" $ipv4_sock) (case "ipv6" $ipv6_sock)))
      (type $ip_addr (variant (case "ipv4" $ipv4_addr) (case "ipv6" $ipv6_addr)))
      (type $ip_list (list $ip_addr))
      (type $dns_res (result $ip_list (error $sock_err)))
      (type $sock_res_u (result (error $sock_err)))
      (type $sock_fut (future $sock_res_u))
      (type $sock_rx_ret (tuple $st8 $sock_fut))

      (type $sock_types_ty (instance
        (export "tcp-socket" (type (sub resource)))
        (alias outer 1 $st8 (type $st8_s))
        (alias outer 1 $sock_err (type $se_s))
        (alias outer 1 $addr_fam (type $af_s))
        (alias outer 1 $ip_sock_addr (type $isa_s))
        (alias outer 1 $sock_res_u (type $sru_s))
        (alias outer 1 $sock_rx_ret (type $srx_s))
        (type $tcp_b (borrow 0))
        (type $tcp_o (own 0))
        (type $tcp_create_res (result $tcp_o (error $se_s)))
        (export "[static]tcp-socket.create" (func (param "address-family" $af_s) (result $tcp_create_res)))
        (export "[method]tcp-socket.connect" (func async (param "self" $tcp_b) (param "remote-address" $isa_s) (result $sru_s)))
        (export "[method]tcp-socket.send" (func async (param "self" $tcp_b) (param "data" $st8_s) (result $sru_s)))
        (export "[method]tcp-socket.receive" (func (param "self" $tcp_b) (result $srx_s)))
      ))
      (import "wasi:sockets/types@0.3.0" (instance $sock_types (type $sock_types_ty)))
      (alias export $sock_types "tcp-socket" (type $tcp_res))

      (type $dns_ty (instance
        (alias outer 1 $dns_res (type $dr_i))
        (export "resolve-addresses" (func async (param "host" string) (result $dr_i)))
      ))
      (import "wasi:sockets/ip-name-lookup@0.3.0" (instance $dns (type $dns_ty)))

      ;; Shared linear memory + realloc
      (core module $alloc
        (memory (export "mem") 2)
        (global $bump (mut i32) (i32.const 0x4000))
        (func (export "realloc") (param i32 i32 i32 i32) (result i32)
          (local $p i32)
          (local.set $p (i32.and (i32.add (global.get $bump) (i32.const 7)) (i32.const -8)))
          (global.set $bump (i32.add (local.get $p) (local.get 3)))
          (local.get $p)
        )
      )
      (core instance $ai (instantiate $alloc))
      (alias core export $ai "mem" (core memory $mem))
      (alias core export $ai "realloc" (core func $realloc))

      (alias export $mc "now" (func $mc_now))
      (alias export $mc "wait-for" (func $mc_wait))
      (alias export $sc "now" (func $sc_now))
      (alias export $rnd "get-random-u64" (func $rnd_u64))
      (alias export $stdout "write-via-stream" (func $out_write))
      (alias export $preopens "get-directories" (func $get_dirs))
      (alias export $fs_types "[method]descriptor.open-at" (func $fs_open))
      (alias export $fs_types "[method]descriptor.read-via-stream" (func $fs_read))
      (alias export $fs_types "[method]descriptor.write-via-stream" (func $fs_write))
      (alias export $sock_types "[static]tcp-socket.create" (func $tcp_create))
      (alias export $sock_types "[method]tcp-socket.connect" (func $tcp_connect))
      (alias export $sock_types "[method]tcp-socket.send" (func $tcp_send))
      (alias export $sock_types "[method]tcp-socket.receive" (func $tcp_recv))
      (alias export $dns "resolve-addresses" (func $dns_resolve))

      (core func $c_mc_now (canon lower (func $mc_now)))
      (core func $c_mc_wait (canon lower (func $mc_wait) async))
      (core func $c_sc_now (canon lower (func $sc_now) (memory $mem)))
      (core func $c_rnd (canon lower (func $rnd_u64)))
      (core func $c_out_write (canon lower (func $out_write) async (memory $mem)))
      (core func $c_get_dirs (canon lower (func $get_dirs) (memory $mem) (realloc $realloc)))
      (core func $c_fs_open (canon lower (func $fs_open) async (memory $mem)))
      (core func $c_fs_read (canon lower (func $fs_read) (memory $mem)))
      (core func $c_fs_write (canon lower (func $fs_write) async (memory $mem)))
      (core func $c_desc_drop (canon resource.drop $desc))
      (core func $c_tcp_create (canon lower (func $tcp_create) (memory $mem)))
      (core func $c_tcp_connect (canon lower (func $tcp_connect) async (memory $mem)))
      (core func $c_tcp_send (canon lower (func $tcp_send) async (memory $mem)))
      (core func $c_tcp_recv (canon lower (func $tcp_recv) (memory $mem)))
      (core func $c_tcp_drop (canon resource.drop $tcp_res))
      (core func $c_dns (canon lower (func $dns_resolve) async (memory $mem) (realloc $realloc)))

      (core func $tr (canon task.return (result $res_unit)))
      (core func $sn (canon stream.new $st8))
      (core func $sr (canon stream.read $st8 async (memory $mem)))
      (core func $sw (canon stream.write $st8 async (memory $mem)))
      (core func $sdr (canon stream.drop-readable $st8))
      (core func $sdw (canon stream.drop-writable $st8))
      (core func $fr_fs (canon future.read $fs_fut async (memory $mem)))
      (core func $fdr_fs (canon future.drop-readable $fs_fut))
      (core func $fr_sock (canon future.read $sock_fut async (memory $mem)))
      (core func $fdr_sock (canon future.drop-readable $sock_fut))
      (core func $sd (canon subtask.drop))
      (core func $wsn (canon waitable-set.new))
      (core func $wsw (canon waitable-set.wait (memory $mem)))
      (core func $wsd (canon waitable-set.drop))
      (core func $wj (canon waitable.join))

      (core module $app
        (import "env" "mem" (memory 2))
        (import "w" "mc_now" (func $mc_now (result i64)))
        (import "w" "mc_wait" (func $mc_wait (param i64) (result i32)))
        (import "w" "sc_now" (func $sc_now (param i32)))
        (import "w" "rnd" (func $rnd (result i64)))
        (import "w" "out_write" (func $out_write (param i32 i32) (result i32)))
        (import "w" "get_dirs" (func $get_dirs (param i32)))
        (import "w" "fs_open" (func $fs_open (param i32 i32) (result i32)))
        (import "w" "fs_read" (func $fs_read (param i32 i64 i32)))
        (import "w" "fs_write" (func $fs_write (param i32 i32 i64 i32) (result i32)))
        (import "w" "desc_drop" (func $desc_drop (param i32)))
        (import "w" "tcp_create" (func $tcp_create (param i32 i32)))
        (import "w" "tcp_connect" (func $tcp_connect (param i32 i32) (result i32)))
        (import "w" "tcp_send" (func $tcp_send (param i32 i32 i32) (result i32)))
        (import "w" "tcp_recv" (func $tcp_recv (param i32 i32)))
        (import "w" "tcp_drop" (func $tcp_drop (param i32)))
        (import "w" "dns" (func $dns (param i32 i32 i32) (result i32)))
        (import "cm" "tr" (func $tr (param i32)))
        (import "cm" "sn" (func $sn (result i64)))
        (import "cm" "sr" (func $sr (param i32 i32 i32) (result i32)))
        (import "cm" "sw" (func $sw (param i32 i32 i32) (result i32)))
        (import "cm" "sdr" (func $sdr (param i32)))
        (import "cm" "sdw" (func $sdw (param i32)))
        (import "cm" "fr_fs" (func $fr_fs (param i32 i32) (result i32)))
        (import "cm" "fdr_fs" (func $fdr_fs (param i32)))
        (import "cm" "fr_sock" (func $fr_sock (param i32 i32) (result i32)))
        (import "cm" "fdr_sock" (func $fdr_sock (param i32)))
        (import "cm" "sd" (func $sd (param i32)))
        (import "cm" "wsn" (func $wsn (result i32)))
        (import "cm" "wsw" (func $wsw (param i32 i32) (result i32)))
        (import "cm" "wsd" (func $wsd (param i32)))
        (import "cm" "wj" (func $wj (param i32 i32)))

        (data (i32.const 0x100) "seed.txt")
        (data (i32.const 0x120) "out.txt")
        (data (i32.const 0x140) "wasi03-payload")
        (data (i32.const 0x160) "127.0.0.1")
        (data (i32.const 0x180) "ping03")

        (func (export "run")
          (local $t0 i64) (local $t1 i64)
          (local $ws i32) (local $s1 i32) (local $s2 i32) (local $done i32)
          (local $dirs_ptr i32) (local $dir_h i32) (local $file_h i32)
          (local $pair i64) (local $sr_h i32) (local $sw_h i32) (local $fut_h i32)
          (local $n i32) (local $tcp_h i32) (local $res i32)

          ;; 1. Two concurrent 25ms monotonic-clock.wait-for timers awaited on ONE waitable-set.
          (local.set $t0 (call $mc_now))
          (local.set $ws (call $wsn))
          (local.set $s1 (i32.shr_u (call $mc_wait (i64.const 25000000)) (i32.const 4)))
          (local.set $s2 (i32.shr_u (call $mc_wait (i64.const 25000000)) (i32.const 4)))
          (call $wj (local.get $s1) (local.get $ws))
          (call $wj (local.get $s2) (local.get $ws))
          (loop $tl
            (if (i32.lt_u (local.get $done) (i32.const 2))
              (then
                (drop (call $wsw (local.get $ws) (i32.const 0x200)))
                (if (i32.eq (i32.load (i32.const 0x204)) (i32.const 2))
                  (then
                    (call $sd (i32.load (i32.const 0x200)))
                    (local.set $done (i32.add (local.get $done) (i32.const 1)))
                  )
                )
                (br $tl)
              )
            )
          )
          (call $wsd (local.get $ws))
          (local.set $t1 (call $mc_now))
          ;; Elapsed must be >= 20ms (real kernel timer fired!).
          (if (i64.lt_u (i64.sub (local.get $t1) (local.get $t0)) (i64.const 20000000))
            (then (call $tr (i32.const 1)) (return)))

          ;; 2. System clock + random sanity.
          (call $sc_now (i32.const 0x210))
          (if (i64.le_s (i64.load (i32.const 0x210)) (i64.const 1000000000))
            (then (call $tr (i32.const 1)) (return)))
          (drop (call $rnd))

          ;; 3. CLI stdout.write-via-stream (live multi-chunk streaming AFTER call starts!).
          (local.set $pair (call $sn))
          (local.set $sr_h (i32.wrap_i64 (local.get $pair)))
          (local.set $sw_h (i32.wrap_i64 (i64.shr_u (local.get $pair) (i64.const 32))))
          (local.set $res (call $out_write (local.get $sr_h) (i32.const 0x220)))
          (if (i32.ne (i32.and (local.get $res) (i32.const 0xF)) (i32.const 1))
            (then (call $tr (i32.const 1)) (return)))
          (local.set $s1 (i32.shr_u (local.get $res) (i32.const 4)))
          (drop (call $sw (local.get $sw_h) (i32.const 0x140) (i32.const 7)))
          (drop (call $sw (local.get $sw_h) (i32.const 0x147) (i32.const 7)))
          (call $sdw (local.get $sw_h))
          (call $sd (local.get $s1))

          ;; 4. Filesystem: open seed.txt, read-via-stream ("hello-03"), verify future Ok.
          (call $get_dirs (i32.const 0x230))
          (local.set $dirs_ptr (i32.load (i32.const 0x230)))
          (local.set $dir_h (i32.load (local.get $dirs_ptr)))
          ;; open-at indirect async params tuple at 0x400: (dir_h@0, pflags@4, path_ptr@8, path_len@12, oflags@16, dflags@17)
          (i32.store (i32.const 0x400) (local.get $dir_h))
          (i32.store8 (i32.const 0x404) (i32.const 0))
          (i32.store (i32.const 0x408) (i32.const 0x100))
          (i32.store (i32.const 0x40c) (i32.const 8))
          (i32.store8 (i32.const 0x410) (i32.const 0))
          (i32.store8 (i32.const 0x411) (i32.const 1))
          (if (i32.ne (call $fs_open (i32.const 0x400) (i32.const 0x240)) (i32.const 2))
            (then (call $tr (i32.const 1)) (return)))
          (if (i32.ne (i32.load8_u (i32.const 0x240)) (i32.const 0))
            (then (call $tr (i32.const 1)) (return)))
          (local.set $file_h (i32.load (i32.const 0x244)))
          (call $fs_read (local.get $file_h) (i64.const 0) (i32.const 0x250))
          (local.set $sr_h (i32.load (i32.const 0x250)))
          (local.set $fut_h (i32.load (i32.const 0x254)))
          (local.set $n (i32.shr_u (call $sr (local.get $sr_h) (i32.const 0x300) (i32.const 32)) (i32.const 4)))
          (call $sdr (local.get $sr_h))
          (drop (call $fr_fs (local.get $fut_h) (i32.const 0x258)))
          (call $fdr_fs (local.get $fut_h))
          (call $desc_drop (local.get $file_h))
          (if (i32.or (i32.ne (local.get $n) (i32.const 8)) (i32.ne (i32.load8_u (i32.const 0x300)) (i32.const 104))) ;; 'h'
            (then (call $tr (i32.const 1)) (return)))
          (if (i32.ne (i32.load8_u (i32.const 0x258)) (i32.const 0))
            (then (call $tr (i32.const 1)) (return)))

          ;; 5. Filesystem: create out.txt, live multi-chunk write-via-stream("wasi03-" + "payload").
          (i32.store (i32.const 0x400) (local.get $dir_h))
          (i32.store8 (i32.const 0x404) (i32.const 0))
          (i32.store (i32.const 0x408) (i32.const 0x120))
          (i32.store (i32.const 0x40c) (i32.const 7))
          (i32.store8 (i32.const 0x410) (i32.const 9))
          (i32.store8 (i32.const 0x411) (i32.const 3))
          (if (i32.ne (call $fs_open (i32.const 0x400) (i32.const 0x260)) (i32.const 2))
            (then (call $tr (i32.const 1)) (return)))
          (local.set $file_h (i32.load (i32.const 0x264)))
          (local.set $pair (call $sn))
          (local.set $sr_h (i32.wrap_i64 (local.get $pair)))
          (local.set $sw_h (i32.wrap_i64 (i64.shr_u (local.get $pair) (i64.const 32))))
          (local.set $res (call $fs_write (local.get $file_h) (local.get $sr_h) (i64.const 0) (i32.const 0x268)))
          (if (i32.ne (i32.and (local.get $res) (i32.const 0xF)) (i32.const 1))
            (then (call $tr (i32.const 1)) (return)))
          (local.set $s1 (i32.shr_u (local.get $res) (i32.const 4)))
          (drop (call $sw (local.get $sw_h) (i32.const 0x140) (i32.const 7)))
          (drop (call $sw (local.get $sw_h) (i32.const 0x147) (i32.const 7)))
          (call $sdw (local.get $sw_h))
          (call $sd (local.get $s1))
          (call $desc_drop (local.get $file_h))
          (if (i32.ne (i32.load8_u (i32.const 0x268)) (i32.const 0))
            (then (call $tr (i32.const 1)) (return)))

          ;; 6. DNS resolve-addresses("127.0.0.1") -> Ok(1 IP).
          (drop (call $dns (i32.const 0x160) (i32.const 9) (i32.const 0x270)))
          (if (i32.or (i32.ne (i32.load8_u (i32.const 0x270)) (i32.const 0)) (i32.eq (i32.load (i32.const 0x278)) (i32.const 0)))
            (then (call $tr (i32.const 1)) (return)))

          ;; 7. TCP socket create -> connect(127.0.0.1:{echo_port}) -> send("ping03") -> receive("echo:ping03").
          (call $tcp_create (i32.const 0) (i32.const 0x280))
          (if (i32.ne (i32.load8_u (i32.const 0x280)) (i32.const 0))
            (then (call $tr (i32.const 1)) (return)))
          (local.set $tcp_h (i32.load (i32.const 0x284)))
          ;; connect indirect async params tuple at 0x440:
          ;; (tcp_h@0, variant ipv4 disc=0@4, port@8, 127.0.0.1@10..13), retptr=0x288
          (i32.store (i32.const 0x440) (local.get $tcp_h))
          (i32.store8 (i32.const 0x444) (i32.const 0))
          (i32.store16 (i32.const 0x448) (i32.const {echo_port}))
          (i32.store8 (i32.const 0x44a) (i32.const 127))
          (i32.store8 (i32.const 0x44b) (i32.const 0))
          (i32.store8 (i32.const 0x44c) (i32.const 0))
          (i32.store8 (i32.const 0x44d) (i32.const 1))
          (local.set $res (call $tcp_connect (i32.const 0x440) (i32.const 0x288)))
          (if (i32.ne (i32.and (local.get $res) (i32.const 0xF)) (i32.const 2))
            (then
              (local.set $ws (call $wsn))
              (local.set $s1 (i32.shr_u (local.get $res) (i32.const 4)))
              (call $wj (local.get $s1) (local.get $ws))
              (drop (call $wsw (local.get $ws) (i32.const 0x200)))
              (call $sd (local.get $s1))
              (call $wsd (local.get $ws))
            )
          )
          (if (i32.ne (i32.load8_u (i32.const 0x288)) (i32.const 0))
            (then (call $tr (i32.const 1)) (return)))

          ;; live multi-chunk send("ping" + "03") via stream<u8>
          (local.set $pair (call $sn))
          (local.set $sr_h (i32.wrap_i64 (local.get $pair)))
          (local.set $sw_h (i32.wrap_i64 (i64.shr_u (local.get $pair) (i64.const 32))))
          (local.set $res (call $tcp_send (local.get $tcp_h) (local.get $sr_h) (i32.const 0x290)))
          (if (i32.ne (i32.and (local.get $res) (i32.const 0xF)) (i32.const 1))
            (then (call $tr (i32.const 1)) (return)))
          (local.set $s1 (i32.shr_u (local.get $res) (i32.const 4)))
          (drop (call $sw (local.get $sw_h) (i32.const 0x180) (i32.const 4)))
          (drop (call $sw (local.get $sw_h) (i32.const 0x184) (i32.const 2)))
          (call $sdw (local.get $sw_h))
          (call $sd (local.get $s1))
          (if (i32.ne (i32.load8_u (i32.const 0x290)) (i32.const 0))
            (then (call $tr (i32.const 1)) (return)))

          ;; receive -> "echo:ping03" (11 bytes), waiting via waitable-set if non-blocking recv returns BLOCKED
          (call $tcp_recv (local.get $tcp_h) (i32.const 0x298))
          (local.set $sr_h (i32.load (i32.const 0x298)))
          (local.set $fut_h (i32.load (i32.const 0x29c)))
          (local.set $res (call $sr (local.get $sr_h) (i32.const 0x340) (i32.const 32)))
          (if (i32.eq (local.get $res) (i32.const -1))
            (then
              (local.set $ws (call $wsn))
              (call $wj (local.get $sr_h) (local.get $ws))
              (drop (call $wsw (local.get $ws) (i32.const 0x200)))
              (local.set $res (i32.load (i32.const 0x204)))
              (call $wj (local.get $sr_h) (i32.const 0))
              (call $wsd (local.get $ws))
            )
          )
          (local.set $n (i32.shr_u (local.get $res) (i32.const 4)))
          (call $sdr (local.get $sr_h))
          (drop (call $fr_sock (local.get $fut_h) (i32.const 0x2a0)))
          (call $fdr_sock (local.get $fut_h))
          (call $tcp_drop (local.get $tcp_h))
          (if (i32.or (i32.ne (local.get $n) (i32.const 11)) (i32.ne (i32.load8_u (i32.const 0x340)) (i32.const 101))) ;; 'e'
            (then (call $tr (i32.const 1)) (return)))

          (call $tr (i32.const 0))
        )
      )

      (core instance $env (export "mem" (memory $mem)))
      (core instance $w
        (export "mc_now" (func $c_mc_now))
        (export "mc_wait" (func $c_mc_wait))
        (export "sc_now" (func $c_sc_now))
        (export "rnd" (func $c_rnd))
        (export "out_write" (func $c_out_write))
        (export "get_dirs" (func $c_get_dirs))
        (export "fs_open" (func $c_fs_open))
        (export "fs_read" (func $c_fs_read))
        (export "fs_write" (func $c_fs_write))
        (export "desc_drop" (func $c_desc_drop))
        (export "tcp_create" (func $c_tcp_create))
        (export "tcp_connect" (func $c_tcp_connect))
        (export "tcp_send" (func $c_tcp_send))
        (export "tcp_recv" (func $c_tcp_recv))
        (export "tcp_drop" (func $c_tcp_drop))
        (export "dns" (func $c_dns))
      )
      (core instance $cm
        (export "tr" (func $tr))
        (export "sn" (func $sn))
        (export "sr" (func $sr))
        (export "sw" (func $sw))
        (export "sdr" (func $sdr))
        (export "sdw" (func $sdw))
        (export "fr_fs" (func $fr_fs))
        (export "fdr_fs" (func $fdr_fs))
        (export "fr_sock" (func $fr_sock))
        (export "fdr_sock" (func $fdr_sock))
        (export "sd" (func $sd))
        (export "wsn" (func $wsn))
        (export "wsw" (func $wsw))
        (export "wsd" (func $wsd))
        (export "wj" (func $wj))
      )
      (core instance $app_i (instantiate $app (with "env" (instance $env)) (with "w" (instance $w)) (with "cm" (instance $cm))))
      (alias core export $app_i "run" (core func $run_core))
      (type $run_ty (func async (result $res_unit)))
      (func $run_lifted (type $run_ty) (canon lift (core func $run_core) async (memory $mem)))
      (instance $cli_run (export "run" (func $run_lifted)))
      (export "wasi:cli/run@0.3.0" (instance $cli_run))
    )"#
    );

    let buf = wast::parser::ParseBuffer::new(&wat).expect("lex wasi03 wat");
    let mut parsed = wast::parser::parse::<wast::Wat<'_>>(&buf).expect("parse wasi03 wat");
    let comp_bytes = parsed.encode().expect("encode wasi03 wat");
    let plan = decode_component(&comp_bytes)
        .expect("decode wasi03 component")
        .encode_plan()
        .expect("encode SHCP v3 plan");

    let wasi_mod = build_and_load_wasi_module();
    let kernel = Kernel::new(2);
    let (in_tx, in_rx) = kernel.create_channel(4, 16 * 1024 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(4, 1024 * 1024);

    let mut caps = CapTable::new();
    caps.set_allow_code_load(true);
    caps.set_allow_random(true);
    let mut net = shoken::NetPolicy::loopback_only();
    net.allow_dns = true;
    caps.set_net_policy(net);
    let dir_cap = caps
        .insert_dir(&dir, Rights::FS_ALL)
        .unwrap()
        .unwrap()
        .raw();
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut boot = encode_wasi_boot(1, "", &[(dir_cap, false, "/")], &plan);
    boot.extend_from_slice(&0u32.to_le_bytes()); // svc_handle = 0
    in_tx.send_blocking(boot).unwrap();

    let t0 = std::time::Instant::now();
    let mut spec = DomainSpec::new(wasi_mod, "wasi_run");
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    let dom = kernel.spawn(spec).unwrap();

    let reply = out_rx.recv_blocking().expect("wasi03 reply");
    let elapsed = t0.elapsed();
    let outcome = dom.join();
    drop(in_tx);

    assert!(outcome.result.is_ok(), "wasi03 domain trapped: {outcome:?}");
    assert_eq!(
        reply[0],
        0,
        "wasi03 component failed: {}",
        String::from_utf8_lossy(&reply[5..])
    );
    assert_eq!(i32::from_le_bytes(reply[1..5].try_into().unwrap()), 0);
    let _ = echo_thread.join();
    // Two concurrent 25 ms timers + FS + DNS + TCP echo must finish well under 50 ms overhead!
    assert!(
        elapsed < std::time::Duration::from_millis(250),
        "concurrent 2x25ms timers took too long: {elapsed:?}"
    );
    assert_eq!(
        std::fs::read(dir.join("out.txt")).unwrap(),
        b"wasi03-payload"
    );
    let _ = std::fs::remove_dir_all(&dir);
    eprintln!("WASI 0.3 clocks(2x25ms concurrent)+cli+random+fs+dns+tcp: {elapsed:?}");
}

#[test]
fn wasi03_http_client_and_server() {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};

    // -----------------------------------------------------------------------
    // Part 1: Multiplexed `wasi:http/handler@0.3.0` server (`--serve` path).
    // Each request sleeps 40 ms concurrently via `monotonic-clock.wait-for`,
    // reads the request path + body stream, returns `Ok(response)` via
    // `task.return`, and streams the response body AFTER `task.return`!
    // -----------------------------------------------------------------------
    let server_wat = r#"(component
      (type $t_err (variant (case "dns-timeout") (case "body-size" (option u64))))
      (type $t_res_unit (result (error $t_err)))
      (type $t_hdr_err (enum "invalid-syntax" "forbidden" "immutable"))
      (type $t_res_hdr (result (error $t_hdr_err)))
      (type $t_stream_u8 (stream u8))
      (type $t_opt_stream (option $t_stream_u8))
      (type $t_fut_unit (future $t_res_unit))
      (type $t_opt_str (option string))

      (import "wasi:clocks/monotonic-clock@0.3.0" (instance $mclk
        (export "wait-for" (func async (param "how-long" u64)))
      ))

      (import "wasi:http/types@0.3.0" (instance $htypes
        (export "fields" (type $fields (sub resource)))
        (export "request" (type $request (sub resource)))
        (export "response" (type $response (sub resource)))
        (export "[constructor]fields" (func (result (own $fields))))
        (export "[method]fields.append" (func (param "self" (borrow $fields)) (param "name" string) (param "value" (list u8)) (result $t_res_hdr)))
        (export "[method]request.get-path-with-query" (func (param "self" (borrow $request)) (result $t_opt_str)))
        (export "[static]request.consume-body" (func
          (param "this" (own $request))
          (param "res" (future $t_res_unit))
          (result (tuple $t_stream_u8 (future (result (option (own $fields)) (error $t_err)))))
        ))
        (export "[static]response.new" (func
          (param "headers" (own $fields))
          (param "contents" $t_opt_stream)
          (param "trailers" (future (result (option (own $fields)) (error $t_err))))
          (result (tuple (own $response) $t_fut_unit))
        ))
        (export "[method]response.set-status-code" (func (param "self" (borrow $response)) (param "status-code" u16) (result (result))))
      ))

      (alias export $htypes "fields" (type $fields_t))
      (alias export $htypes "request" (type $request_t))
      (alias export $htypes "response" (type $response_t))
      (type $t_opt_fields (option (own $fields_t)))
      (type $t_res_trailers (result $t_opt_fields (error $t_err)))
      (type $t_fut_trailers (future $t_res_trailers))
      (type $t_res_resp (result (own $response_t) (error $t_err)))

      (core module $mem_mod
        (memory (export "mem") 4)
        (global $hp (mut i32) (i32.const 4096))
        (func (export "realloc") (param $old i32) (param $old_sz i32) (param $align i32) (param $new_sz i32) (result i32)
          (local $p i32) (local $mask i32)
          (local.set $mask (i32.sub (local.get $align) (i32.const 1)))
          (local.set $p (i32.and (i32.add (global.get $hp) (local.get $mask)) (i32.xor (local.get $mask) (i32.const -1))))
          (global.set $hp (i32.add (local.get $p) (local.get $new_sz)))
          (local.get $p)
        )
        (data (i32.const 64) "x-wasi")
        (data (i32.const 80) "0.3")
        (data (i32.const 96) "echo:")
      )
      (core instance $mem_i (instantiate $mem_mod))
      (alias core export $mem_i "mem" (core memory $mem))
      (alias core export $mem_i "realloc" (core func $realloc))

      (alias export $mclk "wait-for" (func $f_wait_for))
      (alias export $htypes "[constructor]fields" (func $f_fields_new))
      (alias export $htypes "[method]fields.append" (func $f_fields_append))
      (alias export $htypes "[method]request.get-path-with-query" (func $f_req_path))
      (alias export $htypes "[static]request.consume-body" (func $f_req_consume))
      (alias export $htypes "[static]response.new" (func $f_resp_new))
      (alias export $htypes "[method]response.set-status-code" (func $f_resp_status))

      ;; Sync-lowered wait-for inside a stackful async handler suspends ONLY this sub-fiber!
      (core func $c_wait_for (canon lower (func $f_wait_for)))
      (core func $c_fields_new (canon lower (func $f_fields_new)))
      (core func $c_fields_append (canon lower (func $f_fields_append) (memory $mem)))
      (core func $c_req_path (canon lower (func $f_req_path) (memory $mem) (realloc $realloc)))
      (core func $c_req_consume (canon lower (func $f_req_consume) (memory $mem)))
      (core func $c_resp_new (canon lower (func $f_resp_new) (memory $mem)))
      (core func $c_resp_status (canon lower (func $f_resp_status)))

      (core func $tr (canon task.return (result $t_res_resp)))
      (core func $sn (canon stream.new $t_stream_u8))
      (core func $sr (canon stream.read $t_stream_u8 (memory $mem)))
      (core func $sw (canon stream.write $t_stream_u8 (memory $mem)))
      (core func $sdr (canon stream.drop-readable $t_stream_u8))
      (core func $sdw (canon stream.drop-writable $t_stream_u8))
      (core func $fn_u (canon future.new $t_fut_unit))
      (core func $fdr_u (canon future.drop-readable $t_fut_unit))
      (core func $fdw_u (canon future.drop-writable $t_fut_unit))
      (core func $fn_t (canon future.new $t_fut_trailers))
      (core func $fdr_t (canon future.drop-readable $t_fut_trailers))
      (core func $fdw_t (canon future.drop-writable $t_fut_trailers))

      (core module $app
        (import "env" "mem" (memory 4))
        (import "env" "realloc" (func $realloc (param i32 i32 i32 i32) (result i32)))
        (import "w" "wait_for" (func $wait_for (param i64)))
        (import "w" "fields_new" (func $fields_new (result i32)))
        (import "w" "fields_append" (func $fields_append (param i32 i32 i32 i32 i32 i32)))
        (import "w" "req_path" (func $req_path (param i32 i32)))
        (import "w" "req_consume" (func $req_consume (param i32 i32 i32)))
        (import "w" "resp_new" (func $resp_new (param i32 i32 i32 i32 i32)))
        (import "w" "resp_status" (func $resp_status (param i32 i32) (result i32)))
        (import "cm" "tr" (func $tr (param i32 i32 i32 i64)))
        (import "cm" "sn" (func $sn (result i64)))
        (import "cm" "sr" (func $sr (param i32 i32 i32) (result i32)))
        (import "cm" "sw" (func $sw (param i32 i32 i32) (result i32)))
        (import "cm" "sdr" (func $sdr (param i32)))
        (import "cm" "sdw" (func $sdw (param i32)))
        (import "cm" "fn_u" (func $fn_u (result i64)))
        (import "cm" "fdr_u" (func $fdr_u (param i32)))
        (import "cm" "fdw_u" (func $fdw_u (param i32)))
        (import "cm" "fn_t" (func $fn_t (result i64)))
        (import "cm" "fdr_t" (func $fdr_t (param i32)))
        (import "cm" "fdw_t" (func $fdw_t (param i32)))

        (func (export "handle") (param $req i32)
          (local $frame i32)
          (local $path_ptr i32) (local $path_len i32)
          (local $body_sr i32) (local $tr_fut i32) (local $body_len i32)
          (local $packed i64) (local $out_sr i32) (local $out_sw i32)
          (local $fh i32) (local $resp i32) (local $done_fut i32)
          (local $fu_r i32) (local $fu_w i32) (local $ft_r i32) (local $ft_w i32)
          (local $out_ptr i32) (local $out_len i32) (local $i i32)

          ;; Allocate isolated 512-byte scratch frame for this concurrent handler!
          (local.set $frame (call $realloc (i32.const 0) (i32.const 0) (i32.const 8) (i32.const 512)))

          ;; 1. Sleep 40 ms concurrently via monotonic-clock.wait-for!
          (call $wait_for (i64.const 40000000))

          ;; 2. Read request path-with-query -> option<string> at frame+0 (12 bytes).
          (call $req_path (local.get $req) (local.get $frame))
          (if (i32.ne (i32.load8_u (local.get $frame)) (i32.const 1)) (then (unreachable)))
          (local.set $path_ptr (i32.load (i32.add (local.get $frame) (i32.const 4))))
          (local.set $path_len (i32.load (i32.add (local.get $frame) (i32.const 8))))

          ;; 3. Consume request body stream into frame+64 (max 64 bytes).
          (local.set $packed (call $fn_u))
          (local.set $fu_r (i32.wrap_i64 (local.get $packed)))
          (local.set $fu_w (i32.wrap_i64 (i64.shr_u (local.get $packed) (i64.const 32))))
          (call $req_consume (local.get $req) (local.get $fu_r) (i32.add (local.get $frame) (i32.const 16)))
          (local.set $body_sr (i32.load (i32.add (local.get $frame) (i32.const 16))))
          (local.set $tr_fut (i32.load (i32.add (local.get $frame) (i32.const 20))))
          (local.set $body_len (i32.shr_u (call $sr (local.get $body_sr) (i32.add (local.get $frame) (i32.const 64)) (i32.const 64)) (i32.const 4)))
          (call $sdr (local.get $body_sr))
          (call $fdr_t (local.get $tr_fut))
          (call $fdw_u (local.get $fu_w))

          ;; 4. Build response headers (`x-wasi: 0.3`) and output stream `(out_sr, out_sw)`.
          (local.set $fh (call $fields_new))
          (call $fields_append (local.get $fh) (i32.const 64) (i32.const 6) (i32.const 80) (i32.const 3) (i32.add (local.get $frame) (i32.const 32)))
          (if (i32.ne (i32.load8_u (i32.add (local.get $frame) (i32.const 32))) (i32.const 0)) (then (unreachable)))

          (local.set $packed (call $sn))
          (local.set $out_sr (i32.wrap_i64 (local.get $packed)))
          (local.set $out_sw (i32.wrap_i64 (i64.shr_u (local.get $packed) (i64.const 32))))

          (local.set $packed (call $fn_t))
          (local.set $ft_r (i32.wrap_i64 (local.get $packed)))
          (local.set $ft_w (i32.wrap_i64 (i64.shr_u (local.get $packed) (i64.const 32))))

          (call $resp_new (local.get $fh) (i32.const 1) (local.get $out_sr) (local.get $ft_r) (i32.add (local.get $frame) (i32.const 40)))
          (local.set $resp (i32.load (i32.add (local.get $frame) (i32.const 40))))
          (local.set $done_fut (i32.load (i32.add (local.get $frame) (i32.const 44))))
          (if (i32.ne (call $resp_status (local.get $resp) (i32.const 201)) (i32.const 0)) (then (unreachable)))

          ;; 5. Format response payload `echo:<path>:<single-digit body_len>` at frame+256.
          (local.set $out_ptr (i32.add (local.get $frame) (i32.const 256)))
          (local.set $out_len (i32.const 0))
          ;; Copy "echo:" (5 bytes at 96)
          (local.set $i (i32.const 0))
          (block $b1 (loop $l1
            (br_if $b1 (i32.ge_u (local.get $i) (i32.const 5)))
            (i32.store8 (i32.add (local.get $out_ptr) (local.get $out_len)) (i32.load8_u (i32.add (i32.const 96) (local.get $i))))
            (local.set $out_len (i32.add (local.get $out_len) (i32.const 1)))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br $l1)
          ))
          ;; Copy path
          (local.set $i (i32.const 0))
          (block $b2 (loop $l2
            (br_if $b2 (i32.ge_u (local.get $i) (local.get $path_len)))
            (i32.store8 (i32.add (local.get $out_ptr) (local.get $out_len)) (i32.load8_u (i32.add (local.get $path_ptr) (local.get $i))))
            (local.set $out_len (i32.add (local.get $out_len) (i32.const 1)))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br $l2)
          ))
          ;; Append ":" + ('0' + body_len)
          (i32.store8 (i32.add (local.get $out_ptr) (local.get $out_len)) (i32.const 58))
          (local.set $out_len (i32.add (local.get $out_len) (i32.const 1)))
          (i32.store8 (i32.add (local.get $out_ptr) (local.get $out_len)) (i32.add (i32.const 48) (local.get $body_len)))
          (local.set $out_len (i32.add (local.get $out_len) (i32.const 1)))

          ;; 6. Call `task.return(Ok(resp))` FIRST, then stream response bytes AFTER returning!
          (call $tr (i32.const 0) (local.get $resp) (i32.const 0) (i64.const 0))
          (drop (call $sw (local.get $out_sw) (local.get $out_ptr) (local.get $out_len)))
          (call $sdw (local.get $out_sw))
          (call $fdr_u (local.get $done_fut))
          (call $fdw_t (local.get $ft_w))
        )
      )

      (core instance $env (export "mem" (memory $mem)) (export "realloc" (func $realloc)))
      (core instance $w
        (export "wait_for" (func $c_wait_for))
        (export "fields_new" (func $c_fields_new))
        (export "fields_append" (func $c_fields_append))
        (export "req_path" (func $c_req_path))
        (export "req_consume" (func $c_req_consume))
        (export "resp_new" (func $c_resp_new))
        (export "resp_status" (func $c_resp_status))
      )
      (core instance $cm
        (export "tr" (func $tr))
        (export "sn" (func $sn))
        (export "sr" (func $sr))
        (export "sw" (func $sw))
        (export "sdr" (func $sdr))
        (export "sdw" (func $sdw))
        (export "fn_u" (func $fn_u))
        (export "fdr_u" (func $fdr_u))
        (export "fdw_u" (func $fdw_u))
        (export "fn_t" (func $fn_t))
        (export "fdr_t" (func $fdr_t))
        (export "fdw_t" (func $fdw_t))
      )
      (core instance $app_i (instantiate $app (with "env" (instance $env)) (with "w" (instance $w)) (with "cm" (instance $cm))))
      (alias core export $app_i "handle" (core func $handle_core))
      (type $handle_ty (func async (param "request" (own $request_t)) (result $t_res_resp)))
      (func $handle_lifted (type $handle_ty) (canon lift (core func $handle_core) async (memory $mem)))
      (instance $handler (export "handle" (func $handle_lifted)))
      (export "wasi:http/handler@0.3.0" (instance $handler))
    )"#;

    let buf = wast::parser::ParseBuffer::new(server_wat).expect("lex http03 server wat");
    let mut parsed = wast::parser::parse::<wast::Wat<'_>>(&buf).expect("parse http03 server wat");
    let server_bytes = parsed.encode().expect("encode http03 server wat");
    let server_plan = decode_component(&server_bytes)
        .expect("decode http03 server component")
        .encode_plan()
        .expect("encode http03 server SHCP v3 plan");

    let wasi_mod = build_and_load_wasi_module();
    let kernel = Kernel::new(2);
    let (in_tx, in_rx) = kernel.create_channel(4, 16 * 1024 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(4, 1024 * 1024);

    let mut caps = CapTable::new();
    caps.set_allow_code_load(true);
    caps.set_net_policy(shoken::NetPolicy::loopback_only());
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    // Boot in BOOT_MODE_COMPONENT_SERVE (2), bind 127.0.0.1:0, max_requests = 4.
    let mut boot = encode_wasi_boot(2, "127.0.0.1:0", &[], &server_plan);
    boot.extend_from_slice(&0u32.to_le_bytes()); // svc_handle = 0
    boot.push(0u8); // reuse_port = false
    boot.extend_from_slice(&4u32.to_le_bytes()); // max_requests = 4
    in_tx.send_blocking(boot).unwrap();

    let mut spec = DomainSpec::new(wasi_mod.clone(), "wasi_run");
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    let dom = kernel.spawn(spec).unwrap();

    let ready = out_rx
        .recv_blocking()
        .expect("ready message from http03 server");
    assert!(
        ready.len() >= 3 && ready[0] == 2,
        "expected server ready reply, got: {:?}",
        String::from_utf8_lossy(&ready)
    );
    let server_port = u16::from_le_bytes([ready[1], ready[2]]);
    assert!(server_port > 0);

    // Fire 4 concurrent HTTP/1.1 POST requests simultaneously against the single worker.
    let cases = [
        ("/a", "hello", "echo:/a:5"),
        ("/b", "world!", "echo:/b:6"),
        ("/c", "1234567", "echo:/c:7"),
        ("/d", "ok", "echo:/d:2"),
    ];
    let t0 = std::time::Instant::now();
    let handles: Vec<_> = cases
        .iter()
        .map(|&(path, body, expected)| {
            std::thread::spawn(move || {
                let mut c = TcpStream::connect(("127.0.0.1", server_port)).expect("connect");
                c.set_read_timeout(Some(std::time::Duration::from_secs(5)))
                    .unwrap();
                let req = format!(
                    "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{server_port}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                c.write_all(req.as_bytes()).unwrap();
                let mut resp = String::new();
                c.read_to_string(&mut resp).unwrap();
                (resp, expected)
            })
        })
        .collect();
    for h in handles {
        let (resp, expected) = h.join().expect("client thread");
        assert!(
            resp.starts_with("HTTP/1.1 201 Created\r\n"),
            "resp: {resp:?}"
        );
        assert!(resp.contains("x-wasi: 0.3\r\n"), "resp: {resp:?}");
        assert!(
            resp.ends_with(&format!("\r\n\r\n{expected}")),
            "resp: {resp:?}"
        );
    }
    let concurrent_elapsed = t0.elapsed();

    let reply = out_rx.recv_blocking().expect("http03 server exit reply");
    let outcome = dom.join();
    drop(in_tx);
    assert!(outcome.result.is_ok(), "http03 server trapped: {outcome:?}");
    assert_eq!(
        reply[0],
        0,
        "http03 server failed: {}",
        String::from_utf8_lossy(&reply[5..])
    );
    // 4 x 40 ms sequential would take >= 160 ms; multiplexed must overlap well below 140 ms!
    assert!(
        concurrent_elapsed < std::time::Duration::from_millis(140),
        "4 concurrent 40 ms WASI 0.3 HTTP handlers did not multiplex: {concurrent_elapsed:?}"
    );
    eprintln!(
        "WASI 0.3 HTTP multiplexed --serve (4x40ms concurrent streaming): {concurrent_elapsed:?}"
    );

    // -----------------------------------------------------------------------
    // Part 2: `wasi:http/client@0.3.0.send` (loopback OK + NetPolicy Err).
    // -----------------------------------------------------------------------
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock http server");
    let mock_port = listener.local_addr().unwrap().port();
    let mock_thread = std::thread::spawn(move || {
        let (mut sock, _) = listener.accept().expect("accept client");
        sock.set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let mut req = vec![0u8; 4096];
        let mut total = 0usize;
        loop {
            let n = sock.read(&mut req[total..]).unwrap_or(0);
            if n == 0 {
                break;
            }
            total += n;
            if let Some(pos) = req[..total].windows(4).position(|w| w == b"\r\n\r\n")
                && total >= pos + 4 + 7
            {
                break;
            }
        }
        let req_str = String::from_utf8_lossy(&req[..total]).into_owned();
        assert!(
            req_str.starts_with("POST /v03-client HTTP/1.1\r\n"),
            "{req_str:?}"
        );
        assert!(req_str.ends_with("ping-03"), "{req_str:?}");
        sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 7\r\nX-Reply: ok\r\n\r\npong-03")
            .unwrap();
    });

    let authority = format!("127.0.0.1:{mock_port}");
    let auth_len = authority.len();
    let client_wat = format!(
        r#"(component
      (type $t_err (variant (case "dns-timeout") (case "body-size" (option u64))))
      (type $t_res_unit (result (error $t_err)))
      (type $t_method (variant (case "get") (case "head") (case "post") (case "other" string)))
      (type $t_scheme (variant (case "HTTP") (case "HTTPS") (case "other" string)))
      (type $t_opt_scheme (option $t_scheme))
      (type $t_opt_str (option string))
      (type $t_stream_u8 (stream u8))
      (type $t_opt_stream (option $t_stream_u8))
      (type $t_fut_unit (future $t_res_unit))

      (import "wasi:http/types@0.3.0" (instance $htypes
        (export "fields" (type $fields (sub resource)))
        (export "request-options" (type $req_opts (sub resource)))
        (export "request" (type $request (sub resource)))
        (export "response" (type $response (sub resource)))
        (export "[constructor]fields" (func (result (own $fields))))
        (export "[static]request.new" (func
          (param "headers" (own $fields))
          (param "contents" $t_opt_stream)
          (param "trailers" (future (result (option (own $fields)) (error $t_err))))
          (param "options" (option (own $req_opts)))
          (result (tuple (own $request) $t_fut_unit))
        ))
        (export "[method]request.set-method" (func (param "self" (borrow $request)) (param "method" $t_method) (result (result))))
        (export "[method]request.set-scheme" (func (param "self" (borrow $request)) (param "scheme" $t_opt_scheme) (result (result))))
        (export "[method]request.set-authority" (func (param "self" (borrow $request)) (param "authority" $t_opt_str) (result (result))))
        (export "[method]request.set-path-with-query" (func (param "self" (borrow $request)) (param "path" $t_opt_str) (result (result))))
        (export "[method]response.get-status-code" (func (param "self" (borrow $response)) (result u16)))
        (export "[static]response.consume-body" (func
          (param "this" (own $response))
          (param "res" (future $t_res_unit))
          (result (tuple $t_stream_u8 (future (result (option (own $fields)) (error $t_err)))))
        ))
      ))

      (alias export $htypes "fields" (type $fields_t))
      (alias export $htypes "request" (type $request_t))
      (alias export $htypes "response" (type $response_t))
      (type $t_res_resp (result (own $response_t) (error $t_err)))
      (type $t_res_trailers (result (option (own $fields_t)) (error $t_err)))
      (type $t_fut_trailers (future $t_res_trailers))

      (import "wasi:http/client@0.3.0" (instance $hclient
        (export "send" (func async (param "request" (own $request_t)) (result $t_res_resp)))
      ))

      (core module $mem_mod
        (memory (export "mem") 2)
        (data (i32.const 64) "{authority}")
        (data (i32.const 128) "/v03-client")
        (data (i32.const 160) "ping-03")
        (data (i32.const 192) "203.0.113.1:80")
        (data (i32.const 224) "pong-03")
      )
      (core instance $mem_i (instantiate $mem_mod))
      (alias core export $mem_i "mem" (core memory $mem))

      (alias export $htypes "[constructor]fields" (func $f_fields_new))
      (alias export $htypes "[static]request.new" (func $f_req_new))
      (alias export $htypes "[method]request.set-method" (func $f_set_method))
      (alias export $htypes "[method]request.set-scheme" (func $f_set_scheme))
      (alias export $htypes "[method]request.set-authority" (func $f_set_auth))
      (alias export $htypes "[method]request.set-path-with-query" (func $f_set_path))
      (alias export $htypes "[method]response.get-status-code" (func $f_resp_status))
      (alias export $htypes "[static]response.consume-body" (func $f_resp_consume))
      (alias export $hclient "send" (func $f_send))

      (core func $c_fields_new (canon lower (func $f_fields_new)))
      (core func $c_req_new (canon lower (func $f_req_new) (memory $mem)))
      (core func $c_set_method (canon lower (func $f_set_method) (memory $mem)))
      (core func $c_set_scheme (canon lower (func $f_set_scheme) (memory $mem)))
      (core func $c_set_auth (canon lower (func $f_set_auth) (memory $mem)))
      (core func $c_set_path (canon lower (func $f_set_path) (memory $mem)))
      (core func $c_resp_status (canon lower (func $f_resp_status)))
      (core func $c_resp_consume (canon lower (func $f_resp_consume) (memory $mem)))
      (core func $c_send (canon lower (func $f_send) async (memory $mem)))

      (type $res_run (result))
      (core func $tr (canon task.return (result $res_run)))
      (core func $sd (canon subtask.drop))
      (core func $wsn (canon waitable-set.new))
      (core func $wj (canon waitable.join))
      (core func $wsw (canon waitable-set.wait (memory $mem)))
      (core func $wsd (canon waitable-set.drop))
      (core func $sn (canon stream.new $t_stream_u8))
      (core func $sr (canon stream.read $t_stream_u8 (memory $mem)))
      (core func $sw_async (canon stream.write $t_stream_u8 async (memory $mem)))
      (core func $sdr (canon stream.drop-readable $t_stream_u8))
      (core func $sdw (canon stream.drop-writable $t_stream_u8))
      (core func $fn_u (canon future.new $t_fut_unit))
      (core func $fdr_u (canon future.drop-readable $t_fut_unit))
      (core func $fdw_u (canon future.drop-writable $t_fut_unit))
      (core func $fn_t (canon future.new $t_fut_trailers))
      (core func $fdr_t (canon future.drop-readable $t_fut_trailers))
      (core func $fdw_t (canon future.drop-writable $t_fut_trailers))

      (core module $app
        (import "env" "mem" (memory 2))
        (import "w" "fields_new" (func $fields_new (result i32)))
        (import "w" "req_new" (func $req_new (param i32 i32 i32 i32 i32 i32 i32)))
        (import "w" "set_method" (func $set_method (param i32 i32 i32 i32) (result i32)))
        (import "w" "set_scheme" (func $set_scheme (param i32 i32 i32 i32 i32) (result i32)))
        (import "w" "set_auth" (func $set_auth (param i32 i32 i32 i32) (result i32)))
        (import "w" "set_path" (func $set_path (param i32 i32 i32 i32) (result i32)))
        (import "w" "resp_status" (func $resp_status (param i32) (result i32)))
        (import "w" "resp_consume" (func $resp_consume (param i32 i32 i32)))
        (import "w" "send" (func $send (param i32 i32) (result i32)))
        (import "cm" "tr" (func $tr (param i32)))
        (import "cm" "sd" (func $sd (param i32)))
        (import "cm" "wsn" (func $wsn (result i32)))
        (import "cm" "wj" (func $wj (param i32 i32)))
        (import "cm" "wsw" (func $wsw (param i32 i32) (result i32)))
        (import "cm" "wsd" (func $wsd (param i32)))
        (import "cm" "sn" (func $sn (result i64)))
        (import "cm" "sr" (func $sr (param i32 i32 i32) (result i32)))
        (import "cm" "sw_async" (func $sw_async (param i32 i32 i32) (result i32)))
        (import "cm" "sdr" (func $sdr (param i32)))
        (import "cm" "sdw" (func $sdw (param i32)))
        (import "cm" "fn_u" (func $fn_u (result i64)))
        (import "cm" "fdr_u" (func $fdr_u (param i32)))
        (import "cm" "fdw_u" (func $fdw_u (param i32)))
        (import "cm" "fn_t" (func $fn_t (result i64)))
        (import "cm" "fdr_t" (func $fdr_t (param i32)))
        (import "cm" "fdw_t" (func $fdw_t (param i32)))

        (func (export "run")
          (local $packed i64) (local $sr_h i32) (local $sw_h i32)
          (local $ft_r i32) (local $ft_w i32) (local $fu_r i32) (local $fu_w i32)
          (local $req i32) (local $done_fut i32) (local $resp i32) (local $resp_sr i32) (local $resp_tr i32)
          (local $n i32) (local $i i32) (local $st i32) (local $sub_h i32) (local $ws i32)

          ;; 1. Build POST http://127.0.0.1:{mock_port}/v03-client streaming body in 2 chunks ("ping" + "-03") AFTER send() starts!
          (local.set $packed (call $sn))
          (local.set $sr_h (i32.wrap_i64 (local.get $packed)))
          (local.set $sw_h (i32.wrap_i64 (i64.shr_u (local.get $packed) (i64.const 32))))

          (local.set $packed (call $fn_t))
          (local.set $ft_r (i32.wrap_i64 (local.get $packed)))
          (local.set $ft_w (i32.wrap_i64 (i64.shr_u (local.get $packed) (i64.const 32))))

          (call $req_new (call $fields_new) (i32.const 1) (local.get $sr_h) (local.get $ft_r) (i32.const 0) (i32.const 0) (i32.const 512))
          (local.set $req (i32.load (i32.const 512)))
          (local.set $done_fut (i32.load (i32.const 516)))
          (drop (call $set_method (local.get $req) (i32.const 2) (i32.const 0) (i32.const 0)))
          (drop (call $set_scheme (local.get $req) (i32.const 1) (i32.const 0) (i32.const 0) (i32.const 0)))
          (drop (call $set_auth (local.get $req) (i32.const 1) (i32.const 64) (i32.const {auth_len})))
          (drop (call $set_path (local.get $req) (i32.const 1) (i32.const 128) (i32.const 11)))

          ;; Send with open body stream -> returns SUBTASK_STARTED (low nibble 1)!
          (local.set $st (call $send (local.get $req) (i32.const 600)))
          (if (i32.ne (i32.and (local.get $st) (i32.const 0xF)) (i32.const 1)) (then (unreachable)))
          (local.set $sub_h (i32.shr_u (local.get $st) (i32.const 4)))
          ;; Stream body in two separate chunks AFTER send() started, then close stream!
          (drop (call $sw_async (local.get $sw_h) (i32.const 160) (i32.const 4)))
          (drop (call $sw_async (local.get $sw_h) (i32.const 164) (i32.const 3)))
          (call $sdw (local.get $sw_h))
          ;; Wait for the non-blocking outbound HTTP subtask to complete before dropping it.
          (local.set $ws (call $wsn))
          (call $wj (local.get $sub_h) (local.get $ws))
          (if (i32.ne (call $wsw (local.get $ws) (i32.const 900)) (i32.const 1)) (then (unreachable)))
          (if (i32.ne (i32.load (i32.const 900)) (local.get $sub_h)) (then (unreachable)))
          (if (i32.ne (i32.load (i32.const 904)) (i32.const 2)) (then (unreachable)))
          (call $wj (local.get $sub_h) (i32.const 0))
          (call $wsd (local.get $ws))
          (call $sd (local.get $sub_h))
          (if (i32.ne (i32.load8_u (i32.const 600)) (i32.const 0)) (then (unreachable)))
          (local.set $resp (i32.load (i32.const 608)))
          (if (i32.ne (call $resp_status (local.get $resp)) (i32.const 200)) (then (unreachable)))

          (local.set $packed (call $fn_u))
          (local.set $fu_r (i32.wrap_i64 (local.get $packed)))
          (local.set $fu_w (i32.wrap_i64 (i64.shr_u (local.get $packed) (i64.const 32))))
          (call $resp_consume (local.get $resp) (local.get $fu_r) (i32.const 700))
          (local.set $resp_sr (i32.load (i32.const 700)))
          (local.set $resp_tr (i32.load (i32.const 704)))
          (local.set $n (i32.shr_u (call $sr (local.get $resp_sr) (i32.const 800) (i32.const 32)) (i32.const 4)))
          (if (i32.ne (local.get $n) (i32.const 7)) (then (unreachable)))
          ;; Verify response bytes == "pong-03" (at 224)
          (local.set $i (i32.const 0))
          (block $b (loop $l
            (br_if $b (i32.ge_u (local.get $i) (i32.const 7)))
            (if (i32.ne (i32.load8_u (i32.add (i32.const 800) (local.get $i))) (i32.load8_u (i32.add (i32.const 224) (local.get $i))))
              (then (unreachable)))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br $l)
          ))
          (call $sdr (local.get $resp_sr))
          (call $fdr_u (local.get $done_fut))
          (call $fdw_u (local.get $fu_w))
          (call $fdr_t (local.get $resp_tr))
          (call $fdw_t (local.get $ft_w))

          ;; 2. Verify NetPolicy::loopback_only() rejects 203.0.113.1:80 with Err(4 = destination-ip-prohibited).
          (call $req_new (call $fields_new) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 512))
          (local.set $req (i32.load (i32.const 512)))
          (local.set $done_fut (i32.load (i32.const 516)))
          (drop (call $set_scheme (local.get $req) (i32.const 1) (i32.const 0) (i32.const 0) (i32.const 0)))
          (drop (call $set_auth (local.get $req) (i32.const 1) (i32.const 192) (i32.const 14)))
          (drop (call $set_path (local.get $req) (i32.const 1) (i32.const 128) (i32.const 11)))
          (if (i32.ne (call $send (local.get $req) (i32.const 600)) (i32.const 2)) (then (unreachable)))
          (if (i32.ne (i32.load8_u (i32.const 600)) (i32.const 1)) (then (unreachable)))
          (if (i32.ne (i32.load8_u (i32.const 608)) (i32.const 4)) (then (unreachable)))
          (call $fdr_u (local.get $done_fut))

          (call $tr (i32.const 0))
        )
      )

      (core instance $env (export "mem" (memory $mem)))
      (core instance $w
        (export "fields_new" (func $c_fields_new))
        (export "req_new" (func $c_req_new))
        (export "set_method" (func $c_set_method))
        (export "set_scheme" (func $c_set_scheme))
        (export "set_auth" (func $c_set_auth))
        (export "set_path" (func $c_set_path))
        (export "resp_status" (func $c_resp_status))
        (export "resp_consume" (func $c_resp_consume))
        (export "send" (func $c_send))
      )
      (core instance $cm
        (export "tr" (func $tr))
        (export "sd" (func $sd))
        (export "wsn" (func $wsn))
        (export "wj" (func $wj))
        (export "wsw" (func $wsw))
        (export "wsd" (func $wsd))
        (export "sn" (func $sn))
        (export "sr" (func $sr))
        (export "sw_async" (func $sw_async))
        (export "sdr" (func $sdr))
        (export "sdw" (func $sdw))
        (export "fn_u" (func $fn_u))
        (export "fdr_u" (func $fdr_u))
        (export "fdw_u" (func $fdw_u))
        (export "fn_t" (func $fn_t))
        (export "fdr_t" (func $fdr_t))
        (export "fdw_t" (func $fdw_t))
      )
      (core instance $app_i (instantiate $app (with "env" (instance $env)) (with "w" (instance $w)) (with "cm" (instance $cm))))
      (alias core export $app_i "run" (core func $run_core))
      (type $run_ty (func async (result $res_run)))
      (func $run_lifted (type $run_ty) (canon lift (core func $run_core) async (memory $mem)))
      (instance $cli_run (export "run" (func $run_lifted)))
      (export "wasi:cli/run@0.3.0" (instance $cli_run))
    )"#
    );

    let buf2 = wast::parser::ParseBuffer::new(&client_wat).expect("lex http03 client wat");
    let mut parsed2 = wast::parser::parse::<wast::Wat<'_>>(&buf2).expect("parse http03 client wat");
    let client_bytes = parsed2.encode().expect("encode http03 client wat");
    let client_plan = decode_component(&client_bytes)
        .expect("decode http03 client component")
        .encode_plan()
        .expect("encode http03 client SHCP v3 plan");

    let (in_tx2, in_rx2) = kernel.create_channel(4, 16 * 1024 * 1024);
    let (out_tx2, out_rx2) = kernel.create_channel(4, 1024 * 1024);
    let mut caps2 = CapTable::new();
    caps2.set_allow_code_load(true);
    caps2.set_net_policy(shoken::NetPolicy::loopback_only());
    let h_in2 = caps2.insert(in_rx2).unwrap();
    let h_out2 = caps2.insert(out_tx2).unwrap();

    let mut boot2 = encode_wasi_boot(1, "", &[], &client_plan);
    boot2.extend_from_slice(&0u32.to_le_bytes());
    in_tx2.send_blocking(boot2).unwrap();

    let mut spec2 = DomainSpec::new(wasi_mod, "wasi_run");
    spec2.caps = caps2;
    spec2.args = vec![Val::I32(h_in2.raw() as i32), Val::I32(h_out2.raw() as i32)];
    let dom2 = kernel.spawn(spec2).unwrap();

    let reply2 = out_rx2.recv_blocking().expect("http03 client reply");
    let outcome2 = dom2.join();
    drop(in_tx2);

    assert!(
        outcome2.result.is_ok(),
        "http03 client trapped: {outcome2:?}"
    );
    assert_eq!(
        reply2[0],
        0,
        "http03 client failed: {}",
        String::from_utf8_lossy(&reply2[5..])
    );
    assert_eq!(i32::from_le_bytes(reply2[1..5].try_into().unwrap()), 0);
    let _ = mock_thread.join();
}

#[test]
fn wasi03_http_outbound_client_does_not_block_concurrent_incoming_requests() {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::{Arc, Condvar, Mutex};

    // Deterministic upstream gate: blocks `/slow-upstream` response until
    // the test confirms a concurrent `/fast` request succeeded on the SAME
    // WASI 0.3 server component instance.
    let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let upstream_listener = TcpListener::bind("127.0.0.1:0").expect("bind upstream mock");
    let upstream_port = upstream_listener.local_addr().unwrap().port();
    let gate_up = Arc::clone(&gate);
    let upstream_thread = std::thread::spawn(move || {
        let (mut sock, _) = upstream_listener.accept().expect("accept upstream");
        sock.set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let mut req = vec![0u8; 4096];
        let mut total = 0usize;
        while total < req.len() {
            let n = sock.read(&mut req[total..]).unwrap_or(0);
            if n == 0 {
                break;
            }
            total += n;
            if req[..total].windows(4).any(|w| w == b"\r\n\r\n") {
                break;
            }
        }
        let req_str = String::from_utf8_lossy(&req[..total]);
        assert!(
            req_str.starts_with("GET /slow-upstream HTTP/1.1\r\n"),
            "unexpected upstream req: {req_str:?}"
        );
        // Notify test that outbound request is in-flight, then wait for release.
        let (lock, cvar) = &*gate_up;
        let mut st = lock.lock().unwrap();
        st.0 = true;
        cvar.notify_all();
        while !st.1 {
            st = cvar.wait(st).unwrap();
        }
        sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\nslow")
            .unwrap();
    });

    let upstream_auth = format!("127.0.0.1:{upstream_port}");
    let upstream_auth_len = upstream_auth.len();
    let server_wat = format!(
        r#"(component
      (type $t_err (variant (case "dns-timeout") (case "body-size" (option u64))))
      (type $t_res_unit (result (error $t_err)))
      (type $t_method (variant (case "get") (case "head") (case "post") (case "other" string)))
      (type $t_scheme (variant (case "HTTP") (case "HTTPS") (case "other" string)))
      (type $t_opt_scheme (option $t_scheme))
      (type $t_opt_str (option string))
      (type $t_stream_u8 (stream u8))
      (type $t_opt_stream (option $t_stream_u8))
      (type $t_fut_unit (future $t_res_unit))

      (import "wasi:http/types@0.3.0" (instance $htypes
        (export "fields" (type $fields (sub resource)))
        (export "request-options" (type $req_opts (sub resource)))
        (export "request" (type $request (sub resource)))
        (export "response" (type $response (sub resource)))
        (export "[constructor]fields" (func (result (own $fields))))
        (export "[static]request.new" (func
          (param "headers" (own $fields))
          (param "contents" $t_opt_stream)
          (param "trailers" (future (result (option (own $fields)) (error $t_err))))
          (param "options" (option (own $req_opts)))
          (result (tuple (own $request) $t_fut_unit))
        ))
        (export "[method]request.get-path-with-query" (func (param "self" (borrow $request)) (result $t_opt_str)))
        (export "[method]request.set-scheme" (func (param "self" (borrow $request)) (param "scheme" $t_opt_scheme) (result (result))))
        (export "[method]request.set-authority" (func (param "self" (borrow $request)) (param "authority" $t_opt_str) (result (result))))
        (export "[method]request.set-path-with-query" (func (param "self" (borrow $request)) (param "path" $t_opt_str) (result (result))))
        (export "[static]response.new" (func
          (param "headers" (own $fields))
          (param "contents" $t_opt_stream)
          (param "trailers" (future (result (option (own $fields)) (error $t_err))))
          (result (tuple (own $response) $t_fut_unit))
        ))
        (export "[method]response.set-status-code" (func (param "self" (borrow $response)) (param "code" u16) (result (result))))
        (export "[static]response.consume-body" (func
          (param "this" (own $response))
          (param "res" (future $t_res_unit))
          (result (tuple $t_stream_u8 (future (result (option (own $fields)) (error $t_err)))))
        ))
      ))

      (alias export $htypes "fields" (type $fields_t))
      (alias export $htypes "request" (type $request_t))
      (alias export $htypes "response" (type $response_t))
      (type $t_res_resp (result (own $response_t) (error $t_err)))
      (type $t_res_trailers (result (option (own $fields_t)) (error $t_err)))
      (type $t_fut_trailers (future $t_res_trailers))

      (import "wasi:http/client@0.3.0" (instance $hclient
        (export "send" (func async (param "request" (own $request_t)) (result $t_res_resp)))
      ))

      (core module $mem_mod
        (memory (export "mem") 2)
        (global $bump (mut i32) (i32.const 4096))
        (func (export "realloc") (param $old i32) (param $old_sz i32) (param $align i32) (param $new_sz i32) (result i32)
          (local $p i32)
          (local.set $p (i32.and (i32.add (global.get $bump) (i32.sub (local.get $align) (i32.const 1))) (i32.xor (i32.sub (local.get $align) (i32.const 1)) (i32.const -1))))
          (global.set $bump (i32.add (local.get $p) (local.get $new_sz)))
          (local.get $p)
        )
        (data (i32.const 64) "{upstream_auth}")
        (data (i32.const 128) "/slow-upstream")
        (data (i32.const 192) "fast")
      )
      (core instance $mem_i (instantiate $mem_mod))
      (alias core export $mem_i "mem" (core memory $mem))
      (alias core export $mem_i "realloc" (core func $realloc))

      (alias export $htypes "[constructor]fields" (func $f_fields_new))
      (alias export $htypes "[static]request.new" (func $f_req_new))
      (alias export $htypes "[method]request.get-path-with-query" (func $f_req_path))
      (alias export $htypes "[method]request.set-scheme" (func $f_set_scheme))
      (alias export $htypes "[method]request.set-authority" (func $f_set_auth))
      (alias export $htypes "[method]request.set-path-with-query" (func $f_set_path))
      (alias export $htypes "[static]response.new" (func $f_resp_new))
      (alias export $htypes "[method]response.set-status-code" (func $f_resp_status))
      (alias export $htypes "[static]response.consume-body" (func $f_resp_consume))
      (alias export $hclient "send" (func $f_send))

      (core func $c_fields_new (canon lower (func $f_fields_new)))
      (core func $c_req_new (canon lower (func $f_req_new) (memory $mem)))
      (core func $c_req_path (canon lower (func $f_req_path) (memory $mem) (realloc $realloc)))
      (core func $c_set_scheme (canon lower (func $f_set_scheme) (memory $mem)))
      (core func $c_set_auth (canon lower (func $f_set_auth) (memory $mem)))
      (core func $c_set_path (canon lower (func $f_set_path) (memory $mem)))
      (core func $c_resp_new (canon lower (func $f_resp_new) (memory $mem)))
      (core func $c_resp_status (canon lower (func $f_resp_status)))
      (core func $c_resp_consume (canon lower (func $f_resp_consume) (memory $mem)))
      (core func $c_send (canon lower (func $f_send) async (memory $mem)))

      (core func $tr (canon task.return (result $t_res_resp) (memory $mem)))
      (core func $sd (canon subtask.drop))
      (core func $wsn (canon waitable-set.new))
      (core func $wj (canon waitable.join))
      (core func $wsw (canon waitable-set.wait (memory $mem)))
      (core func $wsd (canon waitable-set.drop))
      (core func $sn (canon stream.new $t_stream_u8))
      (core func $sr (canon stream.read $t_stream_u8 (memory $mem)))
      (core func $sw (canon stream.write $t_stream_u8 (memory $mem)))
      (core func $sdr (canon stream.drop-readable $t_stream_u8))
      (core func $sdw (canon stream.drop-writable $t_stream_u8))
      (core func $fn_u (canon future.new $t_fut_unit))
      (core func $fdr_u (canon future.drop-readable $t_fut_unit))
      (core func $fdw_u (canon future.drop-writable $t_fut_unit))
      (core func $fn_t (canon future.new $t_fut_trailers))
      (core func $fdr_t (canon future.drop-readable $t_fut_trailers))
      (core func $fdw_t (canon future.drop-writable $t_fut_trailers))

      (core module $app
        (import "env" "mem" (memory 2))
        (import "env" "realloc" (func $realloc (param i32 i32 i32 i32) (result i32)))
        (import "w" "fields_new" (func $fields_new (result i32)))
        (import "w" "req_new" (func $req_new (param i32 i32 i32 i32 i32 i32 i32)))
        (import "w" "req_path" (func $req_path (param i32 i32)))
        (import "w" "set_scheme" (func $set_scheme (param i32 i32 i32 i32 i32) (result i32)))
        (import "w" "set_auth" (func $set_auth (param i32 i32 i32 i32) (result i32)))
        (import "w" "set_path" (func $set_path (param i32 i32 i32 i32) (result i32)))
        (import "w" "resp_new" (func $resp_new (param i32 i32 i32 i32 i32)))
        (import "w" "resp_status" (func $resp_status (param i32 i32) (result i32)))
        (import "w" "resp_consume" (func $resp_consume (param i32 i32 i32)))
        (import "w" "send" (func $send (param i32 i32) (result i32)))
        (import "cm" "tr" (func $tr (param i32 i32 i32 i64)))
        (import "cm" "sd" (func $sd (param i32)))
        (import "cm" "wsn" (func $wsn (result i32)))
        (import "cm" "wj" (func $wj (param i32 i32)))
        (import "cm" "wsw" (func $wsw (param i32 i32) (result i32)))
        (import "cm" "wsd" (func $wsd (param i32)))
        (import "cm" "sn" (func $sn (result i64)))
        (import "cm" "sr" (func $sr (param i32 i32 i32) (result i32)))
        (import "cm" "sw" (func $sw (param i32 i32 i32) (result i32)))
        (import "cm" "sdr" (func $sdr (param i32)))
        (import "cm" "sdw" (func $sdw (param i32)))
        (import "cm" "fn_u" (func $fn_u (result i64)))
        (import "cm" "fdr_u" (func $fdr_u (param i32)))
        (import "cm" "fdw_u" (func $fdw_u (param i32)))
        (import "cm" "fn_t" (func $fn_t (result i64)))
        (import "cm" "fdr_t" (func $fdr_t (param i32)))
        (import "cm" "fdw_t" (func $fdw_t (param i32)))

        (func (export "handle") (param $req i32)
          (local $slot i32) (local $path_ptr i32) (local $first_ch i32)
          (local $out_req i32) (local $out_done i32) (local $st i32) (local $sub_h i32) (local $ws i32)
          (local $up_resp i32) (local $up_sr i32) (local $up_tr i32) (local $n i32)
          (local $packed i64) (local $out_sr i32) (local $out_sw i32)
          (local $fu_r i32) (local $fu_w i32) (local $ft_r i32) (local $ft_w i32)
          (local $resp i32) (local $resp_done i32) (local $body_ptr i32) (local $body_len i32)

          ;; Per-task scratch buffer (256 bytes) so concurrent tasks never alias.
          (local.set $slot (call $realloc (i32.const 0) (i32.const 0) (i32.const 8) (i32.const 256)))

          ;; Inspect path: "/proxy" starts with 'p' (112), "/fast" starts with 'f' (102).
          (call $req_path (local.get $req) (local.get $slot))
          (local.set $path_ptr (i32.load (i32.add (local.get $slot) (i32.const 4))))
          (local.set $first_ch (i32.load8_u (i32.add (local.get $path_ptr) (i32.const 1))))

          (if (i32.eq (local.get $first_ch) (i32.const 112))
            (then
              ;; /proxy -> make async outbound HTTP call to blocked upstream server.
              (call $req_new (call $fields_new) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0) (i32.add (local.get $slot) (i32.const 16)))
              (local.set $out_req (i32.load (i32.add (local.get $slot) (i32.const 16))))
              (local.set $out_done (i32.load (i32.add (local.get $slot) (i32.const 20))))
              (drop (call $set_scheme (local.get $out_req) (i32.const 1) (i32.const 0) (i32.const 0) (i32.const 0)))
              (drop (call $set_auth (local.get $out_req) (i32.const 1) (i32.const 64) (i32.const {upstream_auth_len})))
              (drop (call $set_path (local.get $out_req) (i32.const 1) (i32.const 128) (i32.const 14)))

              (local.set $st (call $send (local.get $out_req) (i32.add (local.get $slot) (i32.const 32))))
              (if (i32.eq (i32.and (local.get $st) (i32.const 0xF)) (i32.const 1))
                (then
                  (local.set $sub_h (i32.shr_u (local.get $st) (i32.const 4)))
                  (local.set $ws (call $wsn))
                  (call $wj (local.get $sub_h) (local.get $ws))
                  (if (i32.ne (call $wsw (local.get $ws) (i32.add (local.get $slot) (i32.const 80))) (i32.const 1))
                    (then (unreachable)))
                  (call $wj (local.get $sub_h) (i32.const 0))
                  (call $wsd (local.get $ws))
                  (call $sd (local.get $sub_h))
                )
              )
              (if (i32.ne (i32.load8_u (i32.add (local.get $slot) (i32.const 32))) (i32.const 0)) (then (unreachable)))
              (local.set $up_resp (i32.load (i32.add (local.get $slot) (i32.const 40))))

              (local.set $packed (call $fn_u))
              (local.set $fu_r (i32.wrap_i64 (local.get $packed)))
              (local.set $fu_w (i32.wrap_i64 (i64.shr_u (local.get $packed) (i64.const 32))))
              (call $resp_consume (local.get $up_resp) (local.get $fu_r) (i32.add (local.get $slot) (i32.const 96)))
              (local.set $up_sr (i32.load (i32.add (local.get $slot) (i32.const 96))))
              (local.set $up_tr (i32.load (i32.add (local.get $slot) (i32.const 100))))
              (local.set $body_ptr (i32.add (local.get $slot) (i32.const 128)))
              (local.set $body_len (i32.shr_u (call $sr (local.get $up_sr) (local.get $body_ptr) (i32.const 64)) (i32.const 4)))
              (call $sdr (local.get $up_sr))
              (call $fdr_t (local.get $up_tr))
              (call $fdw_u (local.get $fu_w))
              (call $fdr_u (local.get $out_done))
            )
            (else
              ;; /fast -> immediate response "fast" without waiting on upstream.
              (local.set $body_ptr (i32.const 192))
              (local.set $body_len (i32.const 4))
            )
          )

          (local.set $packed (call $sn))
          (local.set $out_sr (i32.wrap_i64 (local.get $packed)))
          (local.set $out_sw (i32.wrap_i64 (i64.shr_u (local.get $packed) (i64.const 32))))
          (local.set $packed (call $fn_t))
          (local.set $ft_r (i32.wrap_i64 (local.get $packed)))
          (local.set $ft_w (i32.wrap_i64 (i64.shr_u (local.get $packed) (i64.const 32))))
          (call $resp_new (call $fields_new) (i32.const 1) (local.get $out_sr) (local.get $ft_r) (i32.add (local.get $slot) (i32.const 200)))
          (local.set $resp (i32.load (i32.add (local.get $slot) (i32.const 200))))
          (local.set $resp_done (i32.load (i32.add (local.get $slot) (i32.const 204))))
          (drop (call $resp_status (local.get $resp) (i32.const 200)))

          (call $tr (i32.const 0) (local.get $resp) (i32.const 0) (i64.const 0))
          (drop (call $sw (local.get $out_sw) (local.get $body_ptr) (local.get $body_len)))
          (call $sdw (local.get $out_sw))
          (call $fdr_u (local.get $resp_done))
          (call $fdw_t (local.get $ft_w))
        )
      )

      (core instance $env (export "mem" (memory $mem)) (export "realloc" (func $realloc)))
      (core instance $w
        (export "fields_new" (func $c_fields_new))
        (export "req_new" (func $c_req_new))
        (export "req_path" (func $c_req_path))
        (export "set_scheme" (func $c_set_scheme))
        (export "set_auth" (func $c_set_auth))
        (export "set_path" (func $c_set_path))
        (export "resp_new" (func $c_resp_new))
        (export "resp_status" (func $c_resp_status))
        (export "resp_consume" (func $c_resp_consume))
        (export "send" (func $c_send))
      )
      (core instance $cm
        (export "tr" (func $tr))
        (export "sd" (func $sd))
        (export "wsn" (func $wsn))
        (export "wj" (func $wj))
        (export "wsw" (func $wsw))
        (export "wsd" (func $wsd))
        (export "sn" (func $sn))
        (export "sr" (func $sr))
        (export "sw" (func $sw))
        (export "sdr" (func $sdr))
        (export "sdw" (func $sdw))
        (export "fn_u" (func $fn_u))
        (export "fdr_u" (func $fdr_u))
        (export "fdw_u" (func $fdw_u))
        (export "fn_t" (func $fn_t))
        (export "fdr_t" (func $fdr_t))
        (export "fdw_t" (func $fdw_t))
      )
      (core instance $app_i (instantiate $app (with "env" (instance $env)) (with "w" (instance $w)) (with "cm" (instance $cm))))
      (alias core export $app_i "handle" (core func $handle_core))
      (type $handle_ty (func async (param "request" (own $request_t)) (result $t_res_resp)))
      (func $handle_lifted (type $handle_ty) (canon lift (core func $handle_core) async (memory $mem)))
      (instance $handler (export "handle" (func $handle_lifted)))
      (export "wasi:http/handler@0.3.0" (instance $handler))
    )"#
    );

    let buf = wast::parser::ParseBuffer::new(&server_wat).expect("lex proxy server wat");
    let mut parsed = wast::parser::parse::<wast::Wat<'_>>(&buf).expect("parse proxy server wat");
    let server_bytes = parsed.encode().expect("encode proxy server wat");
    let server_plan = decode_component(&server_bytes)
        .expect("decode proxy server component")
        .encode_plan()
        .expect("encode proxy server SHCP v3 plan");

    let wasi_mod = build_and_load_wasi_module();
    let kernel = Kernel::new(2);
    let (in_tx, in_rx) = kernel.create_channel(4, 16 * 1024 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(4, 1024 * 1024);

    let mut caps = CapTable::new();
    caps.set_allow_code_load(true);
    caps.set_net_policy(shoken::NetPolicy::loopback_only());
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    // Serve exactly 2 requests: `/proxy` (slow outbound HTTP) and `/fast`.
    let mut boot = encode_wasi_boot(2, "127.0.0.1:0", &[], &server_plan);
    boot.extend_from_slice(&0u32.to_le_bytes()); // svc_handle = 0
    boot.push(0u8); // reuse_port = false
    boot.extend_from_slice(&2u32.to_le_bytes()); // max_requests = 2
    in_tx.send_blocking(boot).unwrap();

    let mut spec = DomainSpec::new(wasi_mod, "wasi_run");
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    let dom = kernel.spawn(spec).unwrap();

    let ready = out_rx
        .recv_blocking()
        .expect("ready message from proxy server");
    assert!(ready.len() >= 3 && ready[0] == 2);
    let server_port = u16::from_le_bytes([ready[1], ready[2]]);

    // 1. Fire `/proxy` in a background thread.
    let proxy_client = std::thread::spawn(move || {
        let mut c = TcpStream::connect(("127.0.0.1", server_port)).expect("connect /proxy");
        c.set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let req = format!(
            "GET /proxy HTTP/1.1\r\nHost: 127.0.0.1:{server_port}\r\nConnection: close\r\n\r\n"
        );
        c.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        c.read_to_string(&mut resp).unwrap();
        resp
    });

    // 2. Deterministically wait until the WASI 0.3 outbound `client.send` has
    //    reached the upstream server and is suspended waiting for its reply.
    {
        let (lock, cvar) = &*gate;
        let mut st = lock.lock().unwrap();
        while !st.0 {
            let (next, timeout) = cvar
                .wait_timeout(st, std::time::Duration::from_secs(5))
                .unwrap();
            assert!(
                !timeout.timed_out(),
                "timed out waiting for outbound HTTP request to reach upstream"
            );
            st = next;
        }
    }

    // 3. While the upstream server is STILL HELD CLOSED, send `/fast` to the
    //    SAME WASI 0.3 server component instance and verify it completes!
    let mut fast_sock = TcpStream::connect(("127.0.0.1", server_port)).expect("connect /fast");
    fast_sock
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    let fast_req =
        format!("GET /fast HTTP/1.1\r\nHost: 127.0.0.1:{server_port}\r\nConnection: close\r\n\r\n");
    fast_sock.write_all(fast_req.as_bytes()).unwrap();
    let mut fast_resp = String::new();
    fast_sock.read_to_string(&mut fast_resp).unwrap();
    assert!(
        fast_resp.starts_with("HTTP/1.1 200 OK\r\n") && fast_resp.ends_with("\r\n\r\nfast"),
        "concurrent /fast request failed while outbound HTTP was in flight: {fast_resp:?}"
    );

    // 4. ONLY NOW release the upstream gate and verify `/proxy` completes with "slow".
    {
        let (lock, cvar) = &*gate;
        let mut st = lock.lock().unwrap();
        st.1 = true;
        cvar.notify_all();
    }
    let proxy_resp = proxy_client.join().expect("join /proxy client");
    assert!(
        proxy_resp.starts_with("HTTP/1.1 200 OK\r\n") && proxy_resp.ends_with("\r\n\r\nslow"),
        "proxy response mismatch: {proxy_resp:?}"
    );

    let reply = out_rx.recv_blocking().expect("proxy server exit reply");
    let outcome = dom.join();
    drop(in_tx);
    upstream_thread.join().expect("join upstream");
    assert!(outcome.result.is_ok(), "proxy server trapped: {outcome:?}");
    assert_eq!(
        reply[0],
        0,
        "proxy server failed: {}",
        String::from_utf8_lossy(&reply[5..])
    );
}

#[test]
fn cm_async_abi_conformance() {
    // Tests external review findings #1 (MAX_FLAT_ASYNC_PARAMS = 4 indirect params),
    // #8 (async-lowered host call writing single flat value into retptr), and
    // #13 (sync-lifted `async func` export returning directly without `task.return`).
    let wat = r#"(component
      (type $mc_ty (instance
        (export "now" (func (result u64)))
      ))
      (import "wasi:clocks/monotonic-clock@0.3.0" (instance $mc (type $mc_ty)))
      (alias export $mc "now" (func $mc_now))

      ;; Nested callee with 6 u32 params (> MAX_FLAT_ASYNC_PARAMS = 4) returning their sum.
      (component $callee_comp
        (core module $cm
          (func (export "sum6") (param i32 i32 i32 i32 i32 i32) (result i32)
            (i32.add (local.get 0)
              (i32.add (local.get 1)
                (i32.add (local.get 2)
                  (i32.add (local.get 3)
                    (i32.add (local.get 4) (local.get 5))))))
          )
        )
        (core instance $ci (instantiate $cm))
        (alias core export $ci "sum6" (core func $f))
        (type $ft (func (param "a" u32) (param "b" u32) (param "c" u32) (param "d" u32) (param "e" u32) (param "f" u32) (result u32)))
        (func $lifted (type $ft) (canon lift (core func $f)))
        (export "sum6" (func $lifted))
      )
      (instance $callee (instantiate $callee_comp))
      (alias export $callee "sum6" (func $sum6))

      (core module $mem_m
        (memory (export "mem") 1)
      )
      (core instance $mi (instantiate $mem_m))
      (alias core export $mi "mem" (core memory $mem))

      ;; Async-lower both:
      ;; - $mc_now has 0 params and single flat u64 result -> (param retptr) (result status)
      ;; - $sum6 has 6 flat params (> 4) -> (param params_ptr retptr) (result status)
      (core func $c_mc_now (canon lower (func $mc_now) async (memory $mem)))
      (core func $c_sum6 (canon lower (func $sum6) async (memory $mem)))

      (core module $main_m
        (import "env" "mem" (memory 1))
        (import "w" "mc_now" (func $mc_now (param i32) (result i32)))
        (import "w" "sum6" (func $sum6 (param i32 i32) (result i32)))

        ;; Sync-lifted `async func() -> result`: returns i32 directly (0 = Ok) without `task.return`!
        (func (export "run") (result i32)
          ;; 1. Test #8: async-lowered `monotonic-clock.now` writes u64 into retptr 0x100.
          (i64.store (i32.const 0x100) (i64.const 0))
          (if (i32.ne (call $mc_now (i32.const 0x100)) (i32.const 2))
            (then (return (i32.const 1))))
          (if (i64.eq (i64.load (i32.const 0x100)) (i64.const 0))
            (then (return (i32.const 1))))

          ;; 2. Test #1: async-lowered 6-param cross-component call via indirect tuple at 0x200.
          (i32.store (i32.const 0x200) (i32.const 10))
          (i32.store (i32.const 0x204) (i32.const 20))
          (i32.store (i32.const 0x208) (i32.const 30))
          (i32.store (i32.const 0x20c) (i32.const 40))
          (i32.store (i32.const 0x210) (i32.const 50))
          (i32.store (i32.const 0x214) (i32.const 60))
          (i32.store (i32.const 0x220) (i32.const 0))
          (if (i32.ne (call $sum6 (i32.const 0x200) (i32.const 0x220)) (i32.const 2))
            (then (return (i32.const 1))))
          (if (i32.ne (i32.load (i32.const 0x220)) (i32.const 210))
            (then (return (i32.const 1))))

          (i32.const 0)
        )
      )
      (core instance $env (export "mem" (memory $mem)))
      (core instance $w
        (export "mc_now" (func $c_mc_now))
        (export "sum6" (func $c_sum6))
      )
      (core instance $app (instantiate $main_m (with "env" (instance $env)) (with "w" (instance $w))))
      (alias core export $app "run" (core func $run_core))
      ;; Test #13: `async func` type lifted WITHOUT `async` option!
      (type $res_unit (result))
      (type $run_ty (func async (result $res_unit)))
      (func $run_lifted (type $run_ty) (canon lift (core func $run_core)))
      (instance $cli_run (export "run" (func $run_lifted)))
      (export "wasi:cli/run@0.3.0" (instance $cli_run))
    )"#;

    let buf = wast::parser::ParseBuffer::new(wat).expect("lex abi conformance wat");
    let mut parsed = wast::parser::parse::<wast::Wat<'_>>(&buf).expect("parse abi conformance wat");
    let comp_bytes = parsed.encode().expect("encode abi conformance wat");
    let plan = decode_component(&comp_bytes)
        .expect("decode abi conformance component")
        .encode_plan()
        .expect("encode SHCP v3 plan");

    let wasi_mod = build_and_load_wasi_module();
    let kernel = Kernel::new(2);
    let (in_tx, in_rx) = kernel.create_channel(4, 16 * 1024 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(4, 1024 * 1024);

    let mut caps = CapTable::new();
    caps.set_allow_code_load(true);
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut boot = encode_wasi_boot(1, "", &[], &plan);
    boot.extend_from_slice(&0u32.to_le_bytes());
    in_tx.send_blocking(boot).unwrap();

    let mut spec = DomainSpec::new(wasi_mod, "wasi_run");
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    let dom = kernel.spawn(spec).unwrap();

    let reply = out_rx.recv_blocking().expect("abi conformance reply");
    let outcome = dom.join();
    drop(in_tx);

    assert!(outcome.result.is_ok(), "domain trapped: {outcome:?}");
    assert_eq!(
        reply[0],
        0,
        "abi conformance component failed: {}",
        String::from_utf8_lossy(&reply[5..])
    );
    assert_eq!(i32::from_le_bytes(reply[1..5].try_into().unwrap()), 0);
}

#[test]
fn wasi03_live_streams_and_listen() {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};

    // 1. Seed a directory with a 100 KiB file (> 64 KiB single chunk) + 12 extra files
    //    for incremental `read-via-stream` and `read-directory` streaming (#9).
    let dir = std::env::temp_dir().join(format!(
        "sho-wasi03-live-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let mut big = vec![0x5Au8; 102_400];
    big[0] = b'S';
    big[102_399] = b'E';
    std::fs::write(dir.join("big.bin"), &big).unwrap();
    for i in 0..12 {
        std::fs::write(dir.join(format!("f{i:02}.txt")), b"x").unwrap();
    }

    // 2. Bulk TCP sender (> 64 KiB across a pause without premature EOF, #11):
    //    writes 64 KiB of 'A', pauses 15 ms, writes 66 KiB of 'B' = 133,120 bytes, then closes.
    let bulk_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let bulk_port = bulk_listener.local_addr().unwrap().port();
    let bulk_thread = std::thread::spawn(move || {
        if let Ok((mut s, _)) = bulk_listener.accept() {
            let chunk1 = vec![b'A'; 65_536];
            let chunk2 = vec![b'B'; 67_584];
            let _ = s.write_all(&chunk1);
            std::thread::sleep(std::time::Duration::from_millis(15));
            let _ = s.write_all(&chunk2);
            let _ = s.shutdown(std::net::Shutdown::Both);
        }
    });

    // 3. Control listener for non-blocking `tcp-socket.listen` (#5):
    //    receives the component's ephemeral listen port, then connects TWO clients
    //    sequentially to prove one `stream<tcp-socket>` accepts multiple clients live!
    let ctrl_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let ctrl_port = ctrl_listener.local_addr().unwrap().port();
    let ctrl_thread = std::thread::spawn(move || {
        let (mut ctrl, _) = ctrl_listener.accept().expect("ctrl accept");
        let mut pbuf = [0u8; 2];
        ctrl.read_exact(&mut pbuf).expect("read guest listen port");
        let guest_port = u16::from_le_bytes(pbuf);
        drop(ctrl);

        let mut replies = Vec::new();
        for (req, expected) in [(b"c1", b"ok1"), (b"c2", b"ok2")] {
            let mut s = TcpStream::connect(("127.0.0.1", guest_port)).expect("connect guest tcp");
            s.write_all(req).expect("write client req");
            let _ = s.shutdown(std::net::Shutdown::Write);
            let mut rep = [0u8; 3];
            s.read_exact(&mut rep).expect("read guest reply");
            assert_eq!(&rep, expected);
            replies.push(rep);
        }
        replies.len()
    });

    let wat = format!(
        r#"(component
      (type $st8 (stream u8))
      (type $res_unit (result))

      ;; wasi:cli/stdin@0.3.0 (#12 non-blocking)
      (type $cli_err (enum "io" "illegal-byte-sequence" "pipe" "would-block"))
      (type $cli_res (result (error $cli_err)))
      (type $cli_fut (future $cli_res))
      (type $stdin_ret (tuple $st8 $cli_fut))
      (type $stdin_ty (instance
        (alias outer 1 $stdin_ret (type $sr_i))
        (export "read-via-stream" (func (result $sr_i)))
      ))
      (import "wasi:cli/stdin@0.3.0" (instance $stdin (type $stdin_ty)))

      ;; wasi:filesystem/types@0.3.0 & preopens@0.3.0 (#9 incremental file + dir streams)
      (type $fs_err (enum
        "access" "would-block" "already" "bad-descriptor" "busy" "deadlock" "quota" "exist"
        "file-too-large" "illegal-byte-sequence" "in-progress" "interrupted" "invalid" "io"
        "is-directory" "loop" "too-many-links" "message-size" "name-too-long" "no-device"
        "no-entry" "no-lock" "insufficient-memory" "insufficient-space" "not-directory"
        "not-empty" "not-recoverable" "unsupported" "no-tty" "no-such-device" "overflow"
        "not-permitted" "pipe" "read-only" "invalid-seek" "text-file-busy" "cross-device"
      ))
      (type $desc_type (enum
        "unknown" "block-device" "character-device" "directory"
        "fifo" "symbolic-link" "regular-file" "socket"
      ))
      (type $dir_entry (record (field "type" $desc_type) (field "name" string)))
      (type $st_dir (stream $dir_entry))
      (type $fs_res_unit (result (error $fs_err)))
      (type $fs_fut (future $fs_res_unit))
      (type $fs_read_ret (tuple $st8 $fs_fut))
      (type $fs_dir_ret (tuple $st_dir $fs_fut))
      (type $fs_types_ty (instance
        (export "descriptor" (type (sub resource)))
        (alias outer 1 $st8 (type $st8_i))
        (alias outer 1 $fs_err (type $fs_err_i))
        (alias outer 1 $fs_read_ret (type $fs_rr_i))
        (alias outer 1 $fs_dir_ret (type $fs_dr_i))
        (type $desc_b (borrow 0))
        (type $desc_o (own 0))
        (type $open_res (result $desc_o (error $fs_err_i)))
        (type $pflags (flags "symlink-follow"))
        (type $oflags (flags "create" "directory" "exclusive" "truncate"))
        (type $dflags (flags "read" "write" "file-integrity-sync" "data-integrity-sync" "requested-write-sync" "mutate-directory"))
        (export "[method]descriptor.open-at" (func async (param "self" $desc_b) (param "path-flags" $pflags) (param "path" string) (param "open-flags" $oflags) (param "flags" $dflags) (result $open_res)))
        (export "[method]descriptor.read-via-stream" (func (param "self" $desc_b) (param "offset" u64) (result $fs_rr_i)))
        (export "[method]descriptor.read-directory" (func (param "self" $desc_b) (result $fs_dr_i)))
      ))
      (import "wasi:filesystem/types@0.3.0" (instance $fs_types (type $fs_types_ty)))
      (alias export $fs_types "descriptor" (type $desc))
      (type $desc_own (own $desc))
      (type $preopen_entry (tuple $desc_own string))
      (type $preopen_list (list $preopen_entry))
      (type $preopens_ty (instance
        (alias outer 1 $preopen_list (type $pl))
        (export "get-directories" (func (result $pl)))
      ))
      (import "wasi:filesystem/preopens@0.3.0" (instance $preopens (type $preopens_ty)))

      ;; wasi:sockets/types@0.3.0 (#5 live listen + #11 multi-chunk receive)
      (type $sock_err (enum
        "unknown" "access-denied" "not-supported" "invalid-argument" "out-of-memory" "timeout"
        "concurrency-conflict" "not-in-progress" "would-block" "invalid-state" "new-socket-limit"
        "address-not-bindable" "address-in-use" "remote-unreachable" "connection-refused"
        "connection-reset" "connection-aborted" "datagram-too-large" "name-unresolvable"
        "temporary-resolver-failure" "permanent-resolver-failure"
      ))
      (type $addr_fam (enum "ipv4" "ipv6"))
      (type $ipv4_addr (tuple u8 u8 u8 u8))
      (type $ipv6_addr (tuple u16 u16 u16 u16 u16 u16 u16 u16))
      (type $ipv4_sock (record (field "port" u16) (field "address" $ipv4_addr)))
      (type $ipv6_sock (record (field "port" u16) (field "flow-info" u32) (field "address" $ipv6_addr) (field "scope-id" u32)))
      (type $ip_sock_addr (variant (case "ipv4" $ipv4_sock) (case "ipv6" $ipv6_sock)))
      (type $sock_res_unit (result (error $sock_err)))
      (type $sock_fut (future $sock_res_unit))
      (type $sock_recv_ret (tuple $st8 $sock_fut))
      (type $sock_addr_res (result $ip_sock_addr (error $sock_err)))
      (type $sockets_ty (instance
        (export "tcp-socket" (type (sub resource)))
        (alias outer 1 $st8 (type $st8_i))
        (alias outer 1 $sock_err (type $se_i))
        (alias outer 1 $addr_fam (type $af_i))
        (alias outer 1 $ip_sock_addr (type $isa_i))
        (alias outer 1 $sock_res_unit (type $sru_i))
        (alias outer 1 $sock_recv_ret (type $srr_i))
        (alias outer 1 $sock_addr_res (type $sar_i))
        (type $tcp_b (borrow 0))
        (type $tcp_o (own 0))
        (type $tcp_create_res (result $tcp_o (error $se_i)))
        (type $st_tcp (stream $tcp_o))
        (type $tcp_listen_res (result $st_tcp (error $se_i)))
        (export "[static]tcp-socket.create" (func (param "address-family" $af_i) (result $tcp_create_res)))
        (export "[method]tcp-socket.bind" (func (param "self" $tcp_b) (param "local-address" $isa_i) (result $sru_i)))
        (export "[method]tcp-socket.listen" (func (param "self" $tcp_b) (result $tcp_listen_res)))
        (export "[method]tcp-socket.get-local-address" (func (param "self" $tcp_b) (result $sar_i)))
        (export "[method]tcp-socket.connect" (func async (param "self" $tcp_b) (param "remote-address" $isa_i) (result $sru_i)))
        (export "[method]tcp-socket.send" (func async (param "self" $tcp_b) (param "data" $st8_i) (result $sru_i)))
        (export "[method]tcp-socket.receive" (func (param "self" $tcp_b) (result $srr_i)))
      ))
      (import "wasi:sockets/types@0.3.0" (instance $sockets (type $sockets_ty)))
      (alias export $sockets "tcp-socket" (type $tcp_sock))
      (type $tcp_own (own $tcp_sock))
      (type $st_tcp_outer (stream $tcp_own))

      (core module $mem_mod
        (memory (export "mem") 4)
        (global $hp (mut i32) (i32.const 0x10000))
        (func (export "realloc") (param $o i32) (param $os i32) (param $al i32) (param $ns i32) (result i32)
          (local $p i32)
          (local.set $p (i32.and (i32.add (global.get $hp) (i32.sub (local.get $al) (i32.const 1))) (i32.xor (i32.sub (local.get $al) (i32.const 1)) (i32.const -1))))
          (global.set $hp (i32.add (local.get $p) (local.get $ns)))
          (local.get $p))
      )
      (core instance $mem_i (instantiate $mem_mod))
      (alias core export $mem_i "mem" (core memory $mem))
      (alias core export $mem_i "realloc" (core func $realloc))

      (alias export $stdin "read-via-stream" (func $f_stdin_read))
      (alias export $preopens "get-directories" (func $f_get_dirs))
      (alias export $fs_types "[method]descriptor.open-at" (func $f_fs_open))
      (alias export $fs_types "[method]descriptor.read-via-stream" (func $f_fs_read))
      (alias export $fs_types "[method]descriptor.read-directory" (func $f_fs_readdir))
      (alias export $sockets "[static]tcp-socket.create" (func $f_tcp_create))
      (alias export $sockets "[method]tcp-socket.bind" (func $f_tcp_bind))
      (alias export $sockets "[method]tcp-socket.listen" (func $f_tcp_listen))
      (alias export $sockets "[method]tcp-socket.get-local-address" (func $f_tcp_local))
      (alias export $sockets "[method]tcp-socket.connect" (func $f_tcp_connect))
      (alias export $sockets "[method]tcp-socket.send" (func $f_tcp_send))
      (alias export $sockets "[method]tcp-socket.receive" (func $f_tcp_recv))

      (core func $c_stdin_read (canon lower (func $f_stdin_read) (memory $mem)))
      (core func $c_get_dirs (canon lower (func $f_get_dirs) (memory $mem) (realloc $realloc)))
      (core func $c_fs_open (canon lower (func $f_fs_open) async (memory $mem)))
      (core func $c_fs_read (canon lower (func $f_fs_read) (memory $mem)))
      (core func $c_fs_readdir (canon lower (func $f_fs_readdir) (memory $mem)))
      (core func $c_desc_drop (canon resource.drop $desc))
      (core func $c_tcp_create (canon lower (func $f_tcp_create) (memory $mem)))
      (core func $c_tcp_bind (canon lower (func $f_tcp_bind) (memory $mem)))
      (core func $c_tcp_listen (canon lower (func $f_tcp_listen) (memory $mem)))
      (core func $c_tcp_local (canon lower (func $f_tcp_local) (memory $mem)))
      (core func $c_tcp_connect (canon lower (func $f_tcp_connect) async (memory $mem)))
      (core func $c_tcp_send (canon lower (func $f_tcp_send) async (memory $mem)))
      (core func $c_tcp_recv (canon lower (func $f_tcp_recv) (memory $mem)))
      (core func $c_tcp_drop (canon resource.drop $tcp_sock))

      (core func $tr (canon task.return (result $res_unit)))
      (core func $sn (canon stream.new $st8))
      (core func $sr (canon stream.read $st8 async (memory $mem)))
      (core func $sw (canon stream.write $st8 async (memory $mem)))
      (core func $sdr (canon stream.drop-readable $st8))
      (core func $sdw (canon stream.drop-writable $st8))
      (core func $sr_dir (canon stream.read $st_dir async (memory $mem) (realloc $realloc)))
      (core func $sdr_dir (canon stream.drop-readable $st_dir))
      (core func $sr_tcp (canon stream.read $st_tcp_outer async (memory $mem)))
      (core func $sdr_tcp (canon stream.drop-readable $st_tcp_outer))
      (core func $fr_cli (canon future.read $cli_fut async (memory $mem)))
      (core func $fdr_cli (canon future.drop-readable $cli_fut))
      (core func $fr_fs (canon future.read $fs_fut async (memory $mem)))
      (core func $fdr_fs (canon future.drop-readable $fs_fut))
      (core func $fr_sock (canon future.read $sock_fut async (memory $mem)))
      (core func $fdr_sock (canon future.drop-readable $sock_fut))
      (core func $sd (canon subtask.drop))
      (core func $wsn (canon waitable-set.new))
      (core func $wsw (canon waitable-set.wait (memory $mem)))
      (core func $wsd (canon waitable-set.drop))
      (core func $wj (canon waitable.join))

      (core module $app
        (import "env" "mem" (memory 4))
        (import "w" "stdin_read" (func $stdin_read (param i32)))
        (import "w" "get_dirs" (func $get_dirs (param i32)))
        (import "w" "fs_open" (func $fs_open (param i32 i32) (result i32)))
        (import "w" "fs_read" (func $fs_read (param i32 i64 i32)))
        (import "w" "fs_readdir" (func $fs_readdir (param i32 i32)))
        (import "w" "desc_drop" (func $desc_drop (param i32)))
        (import "w" "tcp_create" (func $tcp_create (param i32 i32)))
        (import "w" "tcp_bind" (func $tcp_bind (param i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32)))
        (import "w" "tcp_listen" (func $tcp_listen (param i32 i32)))
        (import "w" "tcp_local" (func $tcp_local (param i32 i32)))
        (import "w" "tcp_connect" (func $tcp_connect (param i32 i32) (result i32)))
        (import "w" "tcp_send" (func $tcp_send (param i32 i32 i32) (result i32)))
        (import "w" "tcp_recv" (func $tcp_recv (param i32 i32)))
        (import "w" "tcp_drop" (func $tcp_drop (param i32)))
        (import "cm" "tr" (func $tr (param i32)))
        (import "cm" "sn" (func $sn (result i64)))
        (import "cm" "sr" (func $sr (param i32 i32 i32) (result i32)))
        (import "cm" "sw" (func $sw (param i32 i32 i32) (result i32)))
        (import "cm" "sdr" (func $sdr (param i32)))
        (import "cm" "sdw" (func $sdw (param i32)))
        (import "cm" "sr_dir" (func $sr_dir (param i32 i32 i32) (result i32)))
        (import "cm" "sdr_dir" (func $sdr_dir (param i32)))
        (import "cm" "sr_tcp" (func $sr_tcp (param i32 i32 i32) (result i32)))
        (import "cm" "sdr_tcp" (func $sdr_tcp (param i32)))
        (import "cm" "fr_cli" (func $fr_cli (param i32 i32) (result i32)))
        (import "cm" "fdr_cli" (func $fdr_cli (param i32)))
        (import "cm" "fr_fs" (func $fr_fs (param i32 i32) (result i32)))
        (import "cm" "fdr_fs" (func $fdr_fs (param i32)))
        (import "cm" "fr_sock" (func $fr_sock (param i32 i32) (result i32)))
        (import "cm" "fdr_sock" (func $fdr_sock (param i32)))
        (import "cm" "sd" (func $sd (param i32)))
        (import "cm" "wsn" (func $wsn (result i32)))
        (import "cm" "wsw" (func $wsw (param i32 i32) (result i32)))
        (import "cm" "wsd" (func $wsd (param i32)))
        (import "cm" "wj" (func $wj (param i32 i32)))

        (data (i32.const 0x100) "big.bin")
        (data (i32.const 0x110) "ok1ok2")

        ;; Helper: wait for a single async stream.read result if BLOCKED (-1).
        (func $wait_ev (param $h i32) (param $res i32) (result i32)
          (local $ws i32)
          (if (i32.ne (local.get $res) (i32.const -1))
            (then (return (local.get $res))))
          (local.set $ws (call $wsn))
          (call $wj (local.get $h) (local.get $ws))
          (drop (call $wsw (local.get $ws) (i32.const 0x180)))
          (local.set $res (i32.load (i32.const 0x184)))
          (call $wj (local.get $h) (i32.const 0))
          (call $wsd (local.get $ws))
          (local.get $res)
        )

        ;; Helper: connect TCP socket to 127.0.0.1:$port
        (func $connect_loopback (param $sock i32) (param $port i32) (result i32)
          (local $res i32) (local $ws i32) (local $sub i32)
          (i32.store (i32.const 0x400) (local.get $sock))
          (i32.store8 (i32.const 0x404) (i32.const 0))
          (i32.store16 (i32.const 0x408) (local.get $port))
          (i32.store8 (i32.const 0x40a) (i32.const 127))
          (i32.store8 (i32.const 0x40b) (i32.const 0))
          (i32.store8 (i32.const 0x40c) (i32.const 0))
          (i32.store8 (i32.const 0x40d) (i32.const 1))
          (local.set $res (call $tcp_connect (i32.const 0x400) (i32.const 0x420)))
          (if (i32.ne (i32.and (local.get $res) (i32.const 0xF)) (i32.const 2))
            (then
              (local.set $ws (call $wsn))
              (local.set $sub (i32.shr_u (local.get $res) (i32.const 4)))
              (call $wj (local.get $sub) (local.get $ws))
              (drop (call $wsw (local.get $ws) (i32.const 0x180)))
              (call $sd (local.get $sub))
              (call $wsd (local.get $ws))
            )
          )
          (i32.load8_u (i32.const 0x420))
        )

        (func (export "run")
          (local $dir_h i32) (local $file_h i32)
          (local $sr_h i32) (local $sw_h i32) (local $fut_h i32)
          (local $res i32) (local $n i32) (local $total i32) (local $last_b i32)
          (local $sock i32) (local $ctrl i32) (local $accept_sr i32) (local $peer i32)
          (local $port i32) (local $pair i64) (local $sub i32) (local $idx i32)

          ;; A. Non-blocking stdin.read-via-stream (#12)
          (call $stdin_read (i32.const 0x200))
          (local.set $sr_h (i32.load (i32.const 0x200)))
          (local.set $fut_h (i32.load (i32.const 0x204)))
          (call $sdr (local.get $sr_h))
          (drop (call $fr_cli (local.get $fut_h) (i32.const 0x208)))
          (call $fdr_cli (local.get $fut_h))
          (if (i32.ne (i32.load8_u (i32.const 0x208)) (i32.const 0))
            (then (call $tr (i32.const 1)) (return)))

          ;; B. Incremental descriptor.read-via-stream on 100 KiB big.bin in 16 KiB chunks (#9)
          (call $get_dirs (i32.const 0x210))
          (local.set $dir_h (i32.load (i32.load (i32.const 0x210))))
          (i32.store (i32.const 0x400) (local.get $dir_h))
          (i32.store8 (i32.const 0x404) (i32.const 0))
          (i32.store (i32.const 0x408) (i32.const 0x100))
          (i32.store (i32.const 0x40c) (i32.const 7))
          (i32.store8 (i32.const 0x410) (i32.const 0))
          (i32.store8 (i32.const 0x411) (i32.const 1))
          (if (i32.ne (call $fs_open (i32.const 0x400) (i32.const 0x220)) (i32.const 2))
            (then (call $tr (i32.const 1)) (return)))
          (if (i32.ne (i32.load8_u (i32.const 0x220)) (i32.const 0))
            (then (call $tr (i32.const 1)) (return)))
          (local.set $file_h (i32.load (i32.const 0x224)))
          (call $fs_read (local.get $file_h) (i64.const 0) (i32.const 0x228))
          (local.set $sr_h (i32.load (i32.const 0x228)))
          (local.set $fut_h (i32.load (i32.const 0x22c)))
          (local.set $total (i32.const 0))
          (block $done_file (loop $lp_file
            ;; Read 16384 bytes into 0x4000
            (local.set $res (call $sr (local.get $sr_h) (i32.const 0x4000) (i32.const 16384)))
            (local.set $n (i32.shr_u (local.get $res) (i32.const 4)))
            (if (i32.gt_u (local.get $n) (i32.const 0))
              (then
                (if (i32.eq (local.get $total) (i32.const 0))
                  (then
                    (if (i32.ne (i32.load8_u (i32.const 0x4000)) (i32.const 83)) ;; 'S'
                      (then (call $tr (i32.const 1)) (return)))
                  )
                )
                (local.set $last_b (i32.load8_u (i32.add (i32.const 0x4000) (i32.sub (local.get $n) (i32.const 1)))))
                (local.set $total (i32.add (local.get $total) (local.get $n)))
              )
            )
            (br_if $done_file (i32.eq (i32.and (local.get $res) (i32.const 0xF)) (i32.const 1)))
            (br $lp_file)
          ))
          (call $sdr (local.get $sr_h))
          (drop (call $fr_fs (local.get $fut_h) (i32.const 0x230)))
          (call $fdr_fs (local.get $fut_h))
          (call $desc_drop (local.get $file_h))
          (if (i32.or (i32.ne (local.get $total) (i32.const 102400)) (i32.ne (local.get $last_b) (i32.const 69))) ;; 'E'
            (then (call $tr (i32.const 1)) (return)))
          (if (i32.ne (i32.load8_u (i32.const 0x230)) (i32.const 0))
            (then (call $tr (i32.const 1)) (return)))

          ;; C. Incremental descriptor.read-directory reading 3 entries at a time (#9)
          (call $fs_readdir (local.get $dir_h) (i32.const 0x238))
          (local.set $sr_h (i32.load (i32.const 0x238)))
          (local.set $fut_h (i32.load (i32.const 0x23c)))
          (local.set $total (i32.const 0))
          (block $done_dir (loop $lp_dir
            (local.set $res (call $sr_dir (local.get $sr_h) (i32.const 0x3000) (i32.const 3)))
            (local.set $total (i32.add (local.get $total) (i32.shr_u (local.get $res) (i32.const 4))))
            (br_if $done_dir (i32.eq (i32.and (local.get $res) (i32.const 0xF)) (i32.const 1)))
            (br $lp_dir)
          ))
          (call $sdr_dir (local.get $sr_h))
          (drop (call $fr_fs (local.get $fut_h) (i32.const 0x240)))
          (call $fdr_fs (local.get $fut_h))
          (if (i32.or (i32.lt_u (local.get $total) (i32.const 13)) (i32.ne (i32.load8_u (i32.const 0x240)) (i32.const 0)))
            (then (call $tr (i32.const 1)) (return)))

          ;; D. Multi-chunk tcp-socket.receive (> 64 KiB across pause without premature EOF, #11)
          (call $tcp_create (i32.const 0) (i32.const 0x250))
          (local.set $sock (i32.load (i32.const 0x254)))
          (if (i32.ne (call $connect_loopback (local.get $sock) (i32.const {bulk_port})) (i32.const 0))
            (then (call $tr (i32.const 1)) (return)))
          (call $tcp_recv (local.get $sock) (i32.const 0x258))
          (local.set $sr_h (i32.load (i32.const 0x258)))
          (local.set $fut_h (i32.load (i32.const 0x25c)))
          (local.set $total (i32.const 0))
          (block $done_bulk (loop $lp_bulk
            (local.set $res (call $wait_ev (local.get $sr_h) (call $sr (local.get $sr_h) (i32.const 0x4000) (i32.const 32768))))
            (local.set $n (i32.shr_u (local.get $res) (i32.const 4)))
            (if (i32.gt_u (local.get $n) (i32.const 0))
              (then
                (if (i32.eq (local.get $total) (i32.const 0))
                  (then
                    (if (i32.ne (i32.load8_u (i32.const 0x4000)) (i32.const 65)) ;; 'A'
                      (then (call $tr (i32.const 1)) (return)))
                  )
                )
                (local.set $last_b (i32.load8_u (i32.add (i32.const 0x4000) (i32.sub (local.get $n) (i32.const 1)))))
                (local.set $total (i32.add (local.get $total) (local.get $n)))
              )
            )
            (br_if $done_bulk (i32.eq (i32.and (local.get $res) (i32.const 0xF)) (i32.const 1)))
            (br $lp_bulk)
          ))
          (call $sdr (local.get $sr_h))
          (drop (call $fr_sock (local.get $fut_h) (i32.const 0x260)))
          (call $fdr_sock (local.get $fut_h))
          (call $tcp_drop (local.get $sock))
          (if (i32.or (i32.ne (local.get $total) (i32.const 133120)) (i32.ne (local.get $last_b) (i32.const 66))) ;; 'B'
            (then (call $tr (i32.const 1)) (return)))
          (if (i32.ne (i32.load8_u (i32.const 0x260)) (i32.const 0))
            (then (call $tr (i32.const 1)) (return)))

          ;; E. Non-blocking tcp-socket.listen + accepting 2 clients on one stream<tcp-socket> (#5)
          (call $tcp_create (i32.const 0) (i32.const 0x270))
          (local.set $sock (i32.load (i32.const 0x274)))
          ;; bind to 127.0.0.1:0 (sync: 13 flat params + retptr)
          (call $tcp_bind (local.get $sock)
            (i32.const 0) (i32.const 0) (i32.const 127) (i32.const 0) (i32.const 0) (i32.const 1)
            (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0)
            (i32.const 0x278))
          (if (i32.ne (i32.load8_u (i32.const 0x278)) (i32.const 0))
            (then (call $tr (i32.const 1)) (return)))
          ;; listen() MUST return immediately with Ok(stream<tcp-socket>) BEFORE any client connects!
          (call $tcp_listen (local.get $sock) (i32.const 0x280))
          (if (i32.ne (i32.load8_u (i32.const 0x280)) (i32.const 0))
            (then (call $tr (i32.const 1)) (return)))
          (local.set $accept_sr (i32.load (i32.const 0x284)))

          ;; Query bound ephemeral port and send it to ctrl_thread so it connects 2 clients.
          (call $tcp_local (local.get $sock) (i32.const 0x290))
          (if (i32.ne (i32.load8_u (i32.const 0x290)) (i32.const 0))
            (then (call $tr (i32.const 1)) (return)))
          (local.set $port (i32.load16_u (i32.const 0x298)))
          (i32.store16 (i32.const 0x2c0) (local.get $port))

          (call $tcp_create (i32.const 0) (i32.const 0x2c8))
          (local.set $ctrl (i32.load (i32.const 0x2cc)))
          (if (i32.ne (call $connect_loopback (local.get $ctrl) (i32.const {ctrl_port})) (i32.const 0))
            (then (call $tr (i32.const 1)) (return)))
          (local.set $pair (call $sn))
          (local.set $sr_h (i32.wrap_i64 (local.get $pair)))
          (local.set $sw_h (i32.wrap_i64 (i64.shr_u (local.get $pair) (i64.const 32))))
          (local.set $sub (i32.shr_u (call $tcp_send (local.get $ctrl) (local.get $sr_h) (i32.const 0x2d0)) (i32.const 4)))
          (drop (call $sw (local.get $sw_h) (i32.const 0x2c0) (i32.const 2)))
          (call $sdw (local.get $sw_h))
          (call $sd (local.get $sub))
          (call $tcp_drop (local.get $ctrl))

          ;; Accept 2 clients sequentially on the SAME accept_sr!
          (local.set $idx (i32.const 0))
          (block $done_acc (loop $lp_acc
            (br_if $done_acc (i32.ge_u (local.get $idx) (i32.const 2)))
            (local.set $res (call $wait_ev (local.get $accept_sr) (call $sr_tcp (local.get $accept_sr) (i32.const 0x2e0) (i32.const 1))))
            (if (i32.ne (i32.shr_u (local.get $res) (i32.const 4)) (i32.const 1))
              (then (call $tr (i32.const 1)) (return)))
            (local.set $peer (i32.load (i32.const 0x2e0)))
            ;; Read 2-byte request ("c1" / "c2")
            (call $tcp_recv (local.get $peer) (i32.const 0x2e8))
            (local.set $sr_h (i32.load (i32.const 0x2e8)))
            (local.set $fut_h (i32.load (i32.const 0x2ec)))
            (local.set $res (call $wait_ev (local.get $sr_h) (call $sr (local.get $sr_h) (i32.const 0x2f0) (i32.const 16))))
            (if (i32.ne (i32.shr_u (local.get $res) (i32.const 4)) (i32.const 2))
              (then (call $tr (i32.const 1)) (return)))
            (call $sdr (local.get $sr_h))
            (drop (call $fr_sock (local.get $fut_h) (i32.const 0x2f8)))
            (call $fdr_sock (local.get $fut_h))
            ;; Send 3-byte reply ("ok1" at 0x110 or "ok2" at 0x113)
            (local.set $pair (call $sn))
            (local.set $sr_h (i32.wrap_i64 (local.get $pair)))
            (local.set $sw_h (i32.wrap_i64 (i64.shr_u (local.get $pair) (i64.const 32))))
            (local.set $sub (i32.shr_u (call $tcp_send (local.get $peer) (local.get $sr_h) (i32.const 0x300)) (i32.const 4)))
            (drop (call $sw (local.get $sw_h) (i32.add (i32.const 0x110) (i32.mul (local.get $idx) (i32.const 3))) (i32.const 3)))
            (call $sdw (local.get $sw_h))
            (call $sd (local.get $sub))
            (call $tcp_drop (local.get $peer))
            (local.set $idx (i32.add (local.get $idx) (i32.const 1)))
            (br $lp_acc)
          ))
          (call $sdr_tcp (local.get $accept_sr))
          (call $tcp_drop (local.get $sock))

          (call $tr (i32.const 0))
        )
      )

      (core instance $env (export "mem" (memory $mem)))
      (core instance $w
        (export "stdin_read" (func $c_stdin_read))
        (export "get_dirs" (func $c_get_dirs))
        (export "fs_open" (func $c_fs_open))
        (export "fs_read" (func $c_fs_read))
        (export "fs_readdir" (func $c_fs_readdir))
        (export "desc_drop" (func $c_desc_drop))
        (export "tcp_create" (func $c_tcp_create))
        (export "tcp_bind" (func $c_tcp_bind))
        (export "tcp_listen" (func $c_tcp_listen))
        (export "tcp_local" (func $c_tcp_local))
        (export "tcp_connect" (func $c_tcp_connect))
        (export "tcp_send" (func $c_tcp_send))
        (export "tcp_recv" (func $c_tcp_recv))
        (export "tcp_drop" (func $c_tcp_drop))
      )
      (core instance $cm
        (export "tr" (func $tr))
        (export "sn" (func $sn))
        (export "sr" (func $sr))
        (export "sw" (func $sw))
        (export "sdr" (func $sdr))
        (export "sdw" (func $sdw))
        (export "sr_dir" (func $sr_dir))
        (export "sdr_dir" (func $sdr_dir))
        (export "sr_tcp" (func $sr_tcp))
        (export "sdr_tcp" (func $sdr_tcp))
        (export "fr_cli" (func $fr_cli))
        (export "fdr_cli" (func $fdr_cli))
        (export "fr_fs" (func $fr_fs))
        (export "fdr_fs" (func $fdr_fs))
        (export "fr_sock" (func $fr_sock))
        (export "fdr_sock" (func $fdr_sock))
        (export "sd" (func $sd))
        (export "wsn" (func $wsn))
        (export "wsw" (func $wsw))
        (export "wsd" (func $wsd))
        (export "wj" (func $wj))
      )
      (core instance $app_i (instantiate $app (with "env" (instance $env)) (with "w" (instance $w)) (with "cm" (instance $cm))))
      (alias core export $app_i "run" (core func $run_core))
      (type $run_ty (func async (result $res_unit)))
      (func $run_lifted (type $run_ty) (canon lift (core func $run_core) async (memory $mem)))
      (instance $cli_run (export "run" (func $run_lifted)))
      (export "wasi:cli/run@0.3.0" (instance $cli_run))
    )"#
    );

    let buf = wast::parser::ParseBuffer::new(&wat).expect("lex live streams wat");
    let mut parsed = wast::parser::parse::<wast::Wat<'_>>(&buf).expect("parse live streams wat");
    let comp_bytes = parsed.encode().expect("encode live streams wat");
    let plan = decode_component(&comp_bytes)
        .expect("decode live streams component")
        .encode_plan()
        .expect("encode SHCP v3 plan");

    let wasi_mod = build_and_load_wasi_module();
    let kernel = Kernel::new(2);
    let (in_tx, in_rx) = kernel.create_channel(4, 16 * 1024 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(4, 1024 * 1024);

    let mut caps = CapTable::new();
    caps.set_allow_code_load(true);
    let mut net = shoken::NetPolicy::loopback_only();
    net.allow_tcp_listen = true;
    caps.set_net_policy(net);
    let dir_cap = caps
        .insert_dir(&dir, Rights::FS_ALL)
        .unwrap()
        .unwrap()
        .raw();
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut boot = encode_wasi_boot(1, "", &[(dir_cap, false, "/")], &plan);
    boot.extend_from_slice(&0u32.to_le_bytes());
    in_tx.send_blocking(boot).unwrap();

    let mut spec = DomainSpec::new(wasi_mod, "wasi_run");
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    let dom = kernel.spawn(spec).unwrap();

    let reply = out_rx.recv_blocking().expect("live streams reply");
    let outcome = dom.join();
    drop(in_tx);

    assert!(outcome.result.is_ok(), "domain trapped: {outcome:?}");
    assert_eq!(
        reply[0],
        0,
        "live streams component failed: {}",
        String::from_utf8_lossy(&reply[5..])
    );
    assert_eq!(i32::from_le_bytes(reply[1..5].try_into().unwrap()), 0);
    assert_eq!(ctrl_thread.join().expect("ctrl thread"), 2);
    let _ = bulk_thread.join();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cm_async_lifecycle_regressions() {
    use std::io::{Read, Write};
    use std::net::TcpStream;

    // Part 1: Stackful sync->async return + live borrow (#2), sync subtask.cancel (#3),
    // and >550 async subtasks with post-return exit after subtask.drop (#6).
    let wat = r#"(component
      (component $callee
        (core module $mem_mod
          (memory (export "mem") 1)
          (global $dropped (mut i32) (i32.const 0))
          (func (export "dtor") (param $rep i32)
            (global.set $dropped (i32.add (global.get $dropped) (i32.const 1))))
          (func (export "get_dropped") (result i32) (global.get $dropped))
        )
        (core instance $mem_i (instantiate $mem_mod))
        (alias core export $mem_i "mem" (core memory $mem))
        (alias core export $mem_i "dtor" (core func $dtor))
        (alias core export $mem_i "get_dropped" (core func $get_dropped))

        (type $res (resource (rep i32) (dtor (core func $dtor))))
        (core func $res_new (canon resource.new $res))
        (core func $res_rep (canon resource.rep $res))

        (core func $tr_u32 (canon task.return (result u32)))
        (core func $tc (canon task.cancel))
        (core func $ty (canon thread.yield))
        (core func $wsn (canon waitable-set.new))
        (core func $wsd (canon waitable-set.drop))

        (core module $impl
          (import "env" "mem" (memory 1))
          (import "env" "get_dropped" (func $get_dropped (result i32)))
          (import "cm" "res_new" (func $res_new (param i32) (result i32)))
          (import "cm" "res_rep" (func $res_rep (param i32) (result i32)))
          (import "cm" "tr_u32" (func $tr_u32 (param i32)))
          (import "cm" "tc" (func $tc))
          (import "cm" "ty" (func $ty (result i32)))
          (import "cm" "wsn" (func $wsn (result i32)))
          (import "cm" "wsd" (func $wsd (param i32)))

          (global $cancel_ws (mut i32) (i32.const 0))

          (func (export "make_res") (param $v i32) (result i32)
            (call $res_new (local.get $v)))

          ;; Stackful async callee: yields while holding borrowed $res, checks $res
          ;; was NOT prematurely dropped, calls task.return(rep + x), yields again!
          (func (export "compute") (param $rep i32) (param $x i32)
            (drop (call $ty))
            (if (i32.ne (call $get_dropped) (i32.const 0)) (then (unreachable)))
            (call $tr_u32 (i32.add (local.get $rep) (local.get $x)))
            (drop (call $ty))
          )

          ;; Callback-mode cancellable async callee: waits on empty waitable-set until
          ;; EVENT_TASK_CANCELLED (6), then calls task.cancel and exits.
          (func (export "cancellable") (result i32)
            (local $ws i32)
            (local.set $ws (call $wsn))
            (global.set $cancel_ws (local.get $ws))
            (i32.or (i32.const 2) (i32.shl (local.get $ws) (i32.const 4)))
          )
          (func (export "cancellable_cb") (param $ev i32) (param $p1 i32) (param $p2 i32) (result i32)
            (if (i32.eq (local.get $ev) (i32.const 6))
              (then
                (call $wsd (global.get $cancel_ws))
                (call $tc)
                (return (i32.const 0))))
            (i32.or (i32.const 2) (i32.shl (global.get $cancel_ws) (i32.const 4)))
          )

          ;; Callback-mode post-return worker: returns IMMEDIATELY in entry, then
          ;; returns CALLBACK_YIELD (1) so parent drops subtask BEFORE child exits!
          (func (export "post_ret") (param $x i32) (result i32)
            (call $tr_u32 (local.get $x))
            (i32.const 1)
          )
          (func (export "post_ret_cb") (param $ev i32) (param $p1 i32) (param $p2 i32) (result i32)
            (i32.const 0)
          )
        )
        (core instance $env (export "mem" (memory $mem)) (export "get_dropped" (func $get_dropped)))
        (core instance $cm
          (export "res_new" (func $res_new))
          (export "res_rep" (func $res_rep))
          (export "tr_u32" (func $tr_u32))
          (export "tc" (func $tc))
          (export "ty" (func $ty))
          (export "wsn" (func $wsn))
          (export "wsd" (func $wsd))
        )
        (core instance $impl_i (instantiate $impl (with "env" (instance $env)) (with "cm" (instance $cm))))
        (alias core export $impl_i "make_res" (core func $c_make_res))
        (alias core export $impl_i "compute" (core func $c_compute))
        (alias core export $impl_i "cancellable" (core func $c_cancellable))
        (alias core export $impl_i "cancellable_cb" (core func $c_cancellable_cb))
        (alias core export $impl_i "post_ret" (core func $c_post_ret))
        (alias core export $impl_i "post_ret_cb" (core func $c_post_ret_cb))

        (type $own_res (own $res))
        (type $borrow_res (borrow $res))
        (type $make_ty (func (param "v" u32) (result $own_res)))
        (type $compute_ty (func async (param "r" $borrow_res) (param "x" u32) (result u32)))
        (type $cancel_ty (func async))
        (type $post_ret_ty (func async (param "x" u32) (result u32)))

        (func $f_make (type $make_ty) (canon lift (core func $c_make_res)))
        (func $f_compute (type $compute_ty) (canon lift (core func $c_compute) async (memory $mem)))
        (func $f_cancel (type $cancel_ty) (canon lift (core func $c_cancellable) async (callback (core func $c_cancellable_cb))))
        (func $f_post_ret (type $post_ret_ty) (canon lift (core func $c_post_ret) async (callback (core func $c_post_ret_cb))))

        (export "res" (type $res))
        (export "make-res" (func $f_make))
        (export "compute" (func $f_compute))
        (export "cancellable" (func $f_cancel))
        (export "post-ret" (func $f_post_ret))
      )

      (instance $cal (instantiate $callee))
      (alias export $cal "res" (type $cal_res))
      (alias export $cal "make-res" (func $f_make))
      (alias export $cal "compute" (func $f_compute))
      (alias export $cal "cancellable" (func $f_cancel))
      (alias export $cal "post-ret" (func $f_post_ret))

      (core module $mem_mod (memory (export "mem") 1))
      (core instance $mem_i (instantiate $mem_mod))
      (alias core export $mem_i "mem" (core memory $mem))

      (core func $c_make (canon lower (func $f_make)))
      ;; Sync-lowered async callee inside a stackful sub-fiber (#2)!
      (core func $c_compute_sync (canon lower (func $f_compute)))
      (core func $c_cancel_async (canon lower (func $f_cancel) async))
      (core func $c_post_ret_async (canon lower (func $f_post_ret) async (memory $mem)))
      (core func $c_res_drop (canon resource.drop $cal_res))

      (type $res_unit (result))
      (core func $tr (canon task.return (result $res_unit)))
      ;; Sync subtask.cancel (#3)!
      (core func $sc_sync (canon subtask.cancel))
      (core func $sd (canon subtask.drop))
      (core func $ty (canon thread.yield))
      (core func $wsn (canon waitable-set.new))
      (core func $wsw (canon waitable-set.wait (memory $mem)))
      (core func $wsd (canon waitable-set.drop))
      (core func $wj (canon waitable.join))

      (core module $app
        (import "env" "mem" (memory 1))
        (import "cal" "make" (func $make (param i32) (result i32)))
        (import "cal" "compute" (func $compute (param i32 i32) (result i32)))
        (import "cal" "cancellable" (func $cancellable (result i32)))
        (import "cal" "post_ret" (func $post_ret (param i32 i32) (result i32)))
        (import "cal" "res_drop" (func $res_drop (param i32)))
        (import "cm" "tr" (func $tr (param i32)))
        (import "cm" "sc_sync" (func $sc_sync (param i32) (result i32)))
        (import "cm" "sd" (func $sd (param i32)))
        (import "cm" "ty" (func $ty (result i32)))
        (import "cm" "wsn" (func $wsn (result i32)))
        (import "cm" "wsw" (func $wsw (param i32 i32) (result i32)))
        (import "cm" "wsd" (func $wsd (param i32)))
        (import "cm" "wj" (func $wj (param i32 i32)))

        (func (export "run")
          (local $r i32) (local $v i32) (local $st i32) (local $sub i32)
          (local $ws i32) (local $i i32)

          ;; 1. Sync-lowered call to async callee with borrowed resource (#2):
          ;;    MUST return 100 + 42 = 142 (NOT SUBTASK_RETURNED=2)!
          (local.set $r (call $make (i32.const 100)))
          (local.set $v (call $compute (local.get $r) (i32.const 42)))
          (if (i32.ne (local.get $v) (i32.const 142))
            (then (call $tr (i32.const 1)) (return)))
          (call $res_drop (local.get $r))

          ;; 2. Sync subtask.cancel (#3) on a running async subtask:
          ;;    blocks until child calls task.cancel, returns 4 (RETURN_CANCELLED), then drops cleanly.
          (local.set $st (call $cancellable))
          (if (i32.ne (i32.and (local.get $st) (i32.const 0xF)) (i32.const 1))
            (then (call $tr (i32.const 1)) (return)))
          (local.set $sub (i32.shr_u (local.get $st) (i32.const 4)))
          (if (i32.ne (call $sc_sync (local.get $sub)) (i32.const 4))
            (then (call $tr (i32.const 1)) (return)))
          (call $sd (local.get $sub))

          ;; 3. 560 sequential async subtasks (> MAX_TASKS=512) where child exits AFTER
          ;;    parent calls subtask.drop (#6): proves detached child reaping!
          (local.set $ws (call $wsn))
          (local.set $i (i32.const 0))
          (block $done_loop (loop $lp
            (br_if $done_loop (i32.ge_u (local.get $i) (i32.const 560)))
            (local.set $st (call $post_ret (local.get $i) (i32.const 0x100)))
            (if (i32.ne (i32.and (local.get $st) (i32.const 0xF)) (i32.const 2))
              (then
                (local.set $sub (i32.shr_u (local.get $st) (i32.const 4)))
                (call $wj (local.get $sub) (local.get $ws))
                (drop (call $wsw (local.get $ws) (i32.const 0x110)))
                (call $wj (local.get $sub) (i32.const 0))
                (call $sd (local.get $sub))
              )
            )
            (if (i32.ne (i32.load (i32.const 0x100)) (local.get $i))
              (then (call $tr (i32.const 1)) (return)))
            ;; Let child finish its post-return turn and get reaped by reap_if_detached!
            (drop (call $ty))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br $lp)
          ))
          (call $wsd (local.get $ws))

          (call $tr (i32.const 0))
        )
      )

      (core instance $env (export "mem" (memory $mem)))
      (core instance $cal_i
        (export "make" (func $c_make))
        (export "compute" (func $c_compute_sync))
        (export "cancellable" (func $c_cancel_async))
        (export "post_ret" (func $c_post_ret_async))
        (export "res_drop" (func $c_res_drop))
      )
      (core instance $cm
        (export "tr" (func $tr))
        (export "sc_sync" (func $sc_sync))
        (export "sd" (func $sd))
        (export "ty" (func $ty))
        (export "wsn" (func $wsn))
        (export "wsw" (func $wsw))
        (export "wsd" (func $wsd))
        (export "wj" (func $wj))
      )
      (core instance $app_i (instantiate $app (with "env" (instance $env)) (with "cal" (instance $cal_i)) (with "cm" (instance $cm))))
      (alias core export $app_i "run" (core func $run_core))
      (type $run_ty (func async (result $res_unit)))
      (func $run_lifted (type $run_ty) (canon lift (core func $run_core) async (memory $mem)))
      (instance $cli_run (export "run" (func $run_lifted)))
      (export "wasi:cli/run@0.3.0" (instance $cli_run))
    )"#;

    let buf = wast::parser::ParseBuffer::new(wat).expect("lex lifecycle wat");
    let mut parsed = wast::parser::parse::<wast::Wat<'_>>(&buf).expect("parse lifecycle wat");
    let comp_bytes = parsed.encode().expect("encode lifecycle wat");
    let plan = decode_component(&comp_bytes)
        .expect("decode lifecycle component")
        .encode_plan()
        .expect("encode SHCP v3 plan");

    let wasi_mod = build_and_load_wasi_module();
    let kernel = Kernel::new(2);
    let (in_tx, in_rx) = kernel.create_channel(4, 16 * 1024 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(4, 1024 * 1024);

    let mut caps = CapTable::new();
    caps.set_allow_code_load(true);
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut boot = encode_wasi_boot(1, "", &[], &plan);
    boot.extend_from_slice(&0u32.to_le_bytes());
    in_tx.send_blocking(boot).unwrap();

    let mut spec = DomainSpec::new(wasi_mod.clone(), "wasi_run");
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    let dom = kernel.spawn(spec).unwrap();

    let reply = out_rx.recv_blocking().expect("lifecycle reply");
    let outcome = dom.join();
    drop(in_tx);
    assert!(
        outcome.result.is_ok(),
        "lifecycle domain trapped: {outcome:?}"
    );
    assert_eq!(
        reply[0],
        0,
        "lifecycle component failed: {}",
        String::from_utf8_lossy(&reply[5..])
    );
    assert_eq!(i32::from_le_bytes(reply[1..5].try_into().unwrap()), 0);

    // Part 2: `--serve` WASI 0.3 handler calling `request.consume-body` AFTER `task.return` (#14).
    let srv_wat = r#"(component
      (type $t_err (variant (case "dns-timeout") (case "body-size" (option u64))))
      (type $t_res_unit (result (error $t_err)))
      (type $t_stream_u8 (stream u8))
      (type $t_opt_stream (option $t_stream_u8))
      (type $t_fut_unit (future $t_res_unit))

      (import "wasi:http/types@0.3.0" (instance $htypes
        (export "fields" (type $fields (sub resource)))
        (export "request" (type $request (sub resource)))
        (export "response" (type $response (sub resource)))
        (export "[constructor]fields" (func (result (own $fields))))
        (export "[static]request.consume-body" (func
          (param "this" (own $request))
          (param "res" (future $t_res_unit))
          (result (tuple $t_stream_u8 (future (result (option (own $fields)) (error $t_err)))))
        ))
        (export "[static]response.new" (func
          (param "headers" (own $fields))
          (param "contents" $t_opt_stream)
          (param "trailers" (future (result (option (own $fields)) (error $t_err))))
          (result (tuple (own $response) $t_fut_unit))
        ))
      ))

      (alias export $htypes "fields" (type $fields_t))
      (alias export $htypes "request" (type $request_t))
      (alias export $htypes "response" (type $response_t))
      (type $t_opt_fields (option (own $fields_t)))
      (type $t_res_trailers (result $t_opt_fields (error $t_err)))
      (type $t_fut_trailers (future $t_res_trailers))
      (type $t_res_resp (result (own $response_t) (error $t_err)))

      (core module $mem_mod (memory (export "mem") 1))
      (core instance $mem_i (instantiate $mem_mod))
      (alias core export $mem_i "mem" (core memory $mem))

      (alias export $htypes "[constructor]fields" (func $f_fields_new))
      (alias export $htypes "[static]request.consume-body" (func $f_req_consume))
      (alias export $htypes "[static]response.new" (func $f_resp_new))

      (core func $c_fields_new (canon lower (func $f_fields_new)))
      (core func $c_req_consume (canon lower (func $f_req_consume) (memory $mem)))
      (core func $c_resp_new (canon lower (func $f_resp_new) (memory $mem)))

      (core func $tr (canon task.return (result $t_res_resp)))
      (core func $sn (canon stream.new $t_stream_u8))
      (core func $sr (canon stream.read $t_stream_u8 (memory $mem)))
      (core func $sw (canon stream.write $t_stream_u8 (memory $mem)))
      (core func $sdr (canon stream.drop-readable $t_stream_u8))
      (core func $sdw (canon stream.drop-writable $t_stream_u8))
      (core func $fn_u (canon future.new $t_fut_unit))
      (core func $fdr_u (canon future.drop-readable $t_fut_unit))
      (core func $fdw_u (canon future.drop-writable $t_fut_unit))
      (core func $fn_t (canon future.new $t_fut_trailers))
      (core func $fdr_t (canon future.drop-readable $t_fut_trailers))
      (core func $fdw_t (canon future.drop-writable $t_fut_trailers))

      (core module $app
        (import "env" "mem" (memory 1))
        (import "w" "fields_new" (func $fields_new (result i32)))
        (import "w" "req_consume" (func $req_consume (param i32 i32 i32)))
        (import "w" "resp_new" (func $resp_new (param i32 i32 i32 i32 i32)))
        (import "cm" "tr" (func $tr (param i32 i32 i32 i64)))
        (import "cm" "sn" (func $sn (result i64)))
        (import "cm" "sr" (func $sr (param i32 i32 i32) (result i32)))
        (import "cm" "sw" (func $sw (param i32 i32 i32) (result i32)))
        (import "cm" "sdr" (func $sdr (param i32)))
        (import "cm" "sdw" (func $sdw (param i32)))
        (import "cm" "fn_u" (func $fn_u (result i64)))
        (import "cm" "fdr_u" (func $fdr_u (param i32)))
        (import "cm" "fdw_u" (func $fdw_u (param i32)))
        (import "cm" "fn_t" (func $fn_t (result i64)))
        (import "cm" "fdr_t" (func $fdr_t (param i32)))
        (import "cm" "fdw_t" (func $fdw_t (param i32)))

        (func (export "handle") (param $req i32)
          (local $packed i64) (local $out_sr i32) (local $out_sw i32)
          (local $fh i32) (local $resp i32) (local $done_fut i32)
          (local $fu_r i32) (local $fu_w i32) (local $ft_r i32) (local $ft_w i32)
          (local $body_sr i32) (local $tr_fut i32) (local $n i32)

          ;; 1. Construct response and call task.return(Ok(resp)) BEFORE consuming request!
          (local.set $fh (call $fields_new))
          (local.set $packed (call $sn))
          (local.set $out_sr (i32.wrap_i64 (local.get $packed)))
          (local.set $out_sw (i32.wrap_i64 (i64.shr_u (local.get $packed) (i64.const 32))))
          (local.set $packed (call $fn_t))
          (local.set $ft_r (i32.wrap_i64 (local.get $packed)))
          (local.set $ft_w (i32.wrap_i64 (i64.shr_u (local.get $packed) (i64.const 32))))
          (call $resp_new (local.get $fh) (i32.const 1) (local.get $out_sr) (local.get $ft_r) (i32.const 0x100))
          (local.set $resp (i32.load (i32.const 0x100)))
          (local.set $done_fut (i32.load (i32.const 0x104)))
          (call $tr (i32.const 0) (local.get $resp) (i32.const 0) (i64.const 0))

          ;; 2. NOW consume request body AFTER task.return (#14) and echo it into response!
          (local.set $packed (call $fn_u))
          (local.set $fu_r (i32.wrap_i64 (local.get $packed)))
          (local.set $fu_w (i32.wrap_i64 (i64.shr_u (local.get $packed) (i64.const 32))))
          (call $req_consume (local.get $req) (local.get $fu_r) (i32.const 0x110))
          (local.set $body_sr (i32.load (i32.const 0x110)))
          (local.set $tr_fut (i32.load (i32.const 0x114)))
          (local.set $n (i32.shr_u (call $sr (local.get $body_sr) (i32.const 0x200) (i32.const 64)) (i32.const 4)))
          (drop (call $sw (local.get $out_sw) (i32.const 0x200) (local.get $n)))
          (call $sdr (local.get $body_sr))
          (call $sdw (local.get $out_sw))
          (call $fdr_t (local.get $tr_fut))
          (call $fdw_u (local.get $fu_w))
          (call $fdr_u (local.get $done_fut))
          (call $fdw_t (local.get $ft_w))
        )
      )

      (core instance $env (export "mem" (memory $mem)))
      (core instance $w
        (export "fields_new" (func $c_fields_new))
        (export "req_consume" (func $c_req_consume))
        (export "resp_new" (func $c_resp_new))
      )
      (core instance $cm
        (export "tr" (func $tr))
        (export "sn" (func $sn))
        (export "sr" (func $sr))
        (export "sw" (func $sw))
        (export "sdr" (func $sdr))
        (export "sdw" (func $sdw))
        (export "fn_u" (func $fn_u))
        (export "fdr_u" (func $fdr_u))
        (export "fdw_u" (func $fdw_u))
        (export "fn_t" (func $fn_t))
        (export "fdr_t" (func $fdr_t))
        (export "fdw_t" (func $fdw_t))
      )
      (core instance $app_i (instantiate $app (with "env" (instance $env)) (with "w" (instance $w)) (with "cm" (instance $cm))))
      (alias core export $app_i "handle" (core func $handle_core))
      (type $handle_ty (func async (param "request" (own $request_t)) (result $t_res_resp)))
      (func $handle_lifted (type $handle_ty) (canon lift (core func $handle_core) async (memory $mem)))
      (instance $handler (export "handle" (func $handle_lifted)))
      (export "wasi:http/handler@0.3.0" (instance $handler))
    )"#;

    let sbuf = wast::parser::ParseBuffer::new(srv_wat).expect("lex late-consume server wat");
    let mut sparsed =
        wast::parser::parse::<wast::Wat<'_>>(&sbuf).expect("parse late-consume server wat");
    let srv_bytes = sparsed.encode().expect("encode late-consume server wat");
    let srv_plan = decode_component(&srv_bytes)
        .expect("decode late-consume server")
        .encode_plan()
        .expect("encode late-consume plan");

    let (sin_tx, sin_rx) = kernel.create_channel(4, 16 * 1024 * 1024);
    let (sout_tx, sout_rx) = kernel.create_channel(4, 1024 * 1024);
    let mut scaps = CapTable::new();
    scaps.set_allow_code_load(true);
    let mut snet = shoken::NetPolicy::loopback_only();
    snet.allow_tcp_listen = true;
    scaps.set_net_policy(snet);
    let sh_in = scaps.insert(sin_rx).unwrap();
    let sh_out = scaps.insert(sout_tx).unwrap();

    let mut sboot = encode_wasi_boot(2, "127.0.0.1:0", &[], &srv_plan);
    sboot.extend_from_slice(&0u32.to_le_bytes()); // svc_handle = 0
    sboot.push(0u8); // reuse_port = false
    sboot.extend_from_slice(&1u32.to_le_bytes()); // max_requests = 1
    sin_tx.send_blocking(sboot).unwrap();

    let mut sspec = DomainSpec::new(wasi_mod, "wasi_run");
    sspec.caps = scaps;
    sspec.args = vec![Val::I32(sh_in.raw() as i32), Val::I32(sh_out.raw() as i32)];
    let sdom = kernel.spawn(sspec).unwrap();

    let ready = sout_rx.recv_blocking().expect("server ready");
    assert_eq!(ready[0], 2, "expected ready status=2, got {:?}", &ready[..]);
    let port = u16::from_le_bytes(ready[1..3].try_into().unwrap());

    let mut client = TcpStream::connect(("127.0.0.1", port)).expect("connect late-consume server");
    client
        .write_all(b"POST /late HTTP/1.1\r\nHost: localhost\r\nContent-Length: 9\r\nConnection: close\r\n\r\nlate-body")
        .expect("write HTTP request");
    let mut resp_str = String::new();
    client
        .read_to_string(&mut resp_str)
        .expect("read HTTP response");

    let sreply = sout_rx.recv_blocking().expect("server exit reply");
    let soutcome = sdom.join();
    drop(sin_tx);
    assert!(soutcome.result.is_ok(), "server trapped: {soutcome:?}");
    assert_eq!(
        sreply[0],
        0,
        "server error: {}",
        String::from_utf8_lossy(&sreply[5..])
    );
    assert!(
        resp_str.starts_with("HTTP/1.1 200"),
        "unexpected status: {resp_str}"
    );
    assert!(
        resp_str.ends_with("\r\n\r\nlate-body"),
        "expected late-consumed body echoed back, got: {resp_str}"
    );
}

#[test]
fn wasi03_http_rejected_poll_err() {
    use std::net::TcpListener;

    let wasi_mod = build_and_load_wasi_module();
    let kernel = Kernel::new(2);

    // Silent mock server for Case B: accepts the connection, reads the HTTP
    // request, and holds the socket open so PlainReceiving hits EAGAIN and the
    // paired OP_TIMEOUT (first_byte_timeout) hits RING_ELIMIT at 4,095+1.
    let listener_b = TcpListener::bind("127.0.0.1:0").expect("bind server B");
    let port_b = listener_b.local_addr().unwrap().port();
    let (done_b_tx, done_b_rx) = std::sync::mpsc::channel::<()>();
    let srv_b = std::thread::spawn(move || {
        if let Ok((mut sock, _)) = listener_b.accept() {
            let _ = sock.set_read_timeout(Some(std::time::Duration::from_secs(5)));
            let mut req_buf = [0u8; 512];
            let _ = sock.read(&mut req_buf);
            let _ = done_b_rx.recv_timeout(std::time::Duration::from_secs(5));
        }
    });

    let auth_b = format!("127.0.0.1:{port_b}");
    let auth_b_len = auth_b.len();
    let wat = format!(
        r#"(component
      (type $t_err (variant (case "dns-timeout") (case "body-size" (option u64))))
      (type $t_res_unit (result (error $t_err)))
      (type $t_scheme (variant (case "HTTP") (case "HTTPS") (case "other" string)))
      (type $t_opt_scheme (option $t_scheme))
      (type $t_opt_str (option string))
      (type $t_opt_dur (option u64))
      (type $t_stream_u8 (stream u8))
      (type $t_opt_stream (option $t_stream_u8))
      (type $t_fut_unit (future $t_res_unit))

      (import "wasi:io/poll@0.2.0" (instance $poll02
        (export "pollable" (type $pollable (sub resource)))
        (export "[method]pollable.block" (func (param "self" (borrow $pollable))))
      ))
      (alias export $poll02 "pollable" (type $pollable_t))
      (import "wasi:clocks/monotonic-clock@0.2.0" (instance $mclk02
        (export "subscribe-duration" (func (param "when" u64) (result (own $pollable_t))))
      ))
      (import "wasi:clocks/monotonic-clock@0.3.0" (instance $mclk
        (export "wait-for" (func async (param "how-long" u64)))
      ))
      (import "wasi:http/types@0.3.0" (instance $htypes
        (export "fields" (type $fields (sub resource)))
        (export "request-options" (type $req_opts (sub resource)))
        (export "request" (type $request (sub resource)))
        (export "response" (type $response (sub resource)))
        (export "[constructor]fields" (func (result (own $fields))))
        (export "[constructor]request-options" (func (result (own $req_opts))))
        (export "[method]request-options.set-first-byte-timeout" (func (param "self" (borrow $req_opts)) (param "duration" $t_opt_dur) (result (result))))
        (export "[static]request.new" (func
          (param "headers" (own $fields))
          (param "contents" $t_opt_stream)
          (param "trailers" (future (result (option (own $fields)) (error $t_err))))
          (param "options" (option (own $req_opts)))
          (result (tuple (own $request) $t_fut_unit))
        ))
        (export "[method]request.set-scheme" (func (param "self" (borrow $request)) (param "scheme" $t_opt_scheme) (result (result))))
        (export "[method]request.set-authority" (func (param "self" (borrow $request)) (param "authority" $t_opt_str) (result (result))))
        (export "[method]request.set-path-with-query" (func (param "self" (borrow $request)) (param "path" $t_opt_str) (result (result))))
      ))
      (alias export $htypes "request" (type $request_t))
      (alias export $htypes "response" (type $response_t))
      (type $t_res_resp (result (own $response_t) (error $t_err)))

      (import "wasi:http/client@0.3.0" (instance $hclient
        (export "send" (func async (param "request" (own $request_t)) (result $t_res_resp)))
      ))

      (core module $mem_mod
        (memory (export "mem") 2)
        (data (i32.const 96) "{auth_b}")
        (data (i32.const 128) "/partial")
      )
      (core instance $mem_i (instantiate $mem_mod))
      (alias core export $mem_i "mem" (core memory $mem))

      (alias export $poll02 "[method]pollable.block" (func $f_pblock))
      (alias export $mclk02 "subscribe-duration" (func $f_sub_dur))
      (alias export $mclk "wait-for" (func $f_wait_for))
      (alias export $htypes "[constructor]fields" (func $f_fields_new))
      (alias export $htypes "[constructor]request-options" (func $f_opts_new))
      (alias export $htypes "[method]request-options.set-first-byte-timeout" (func $f_set_fbt))
      (alias export $htypes "[static]request.new" (func $f_req_new))
      (alias export $htypes "[method]request.set-scheme" (func $f_set_scheme))
      (alias export $htypes "[method]request.set-authority" (func $f_set_auth))
      (alias export $htypes "[method]request.set-path-with-query" (func $f_set_path))
      (alias export $hclient "send" (func $f_send))

      (core func $c_pblock (canon lower (func $f_pblock)))
      (core func $c_sub_dur (canon lower (func $f_sub_dur)))
      (core func $c_wait_async (canon lower (func $f_wait_for) async))
      (core func $c_fields_new (canon lower (func $f_fields_new)))
      (core func $c_opts_new (canon lower (func $f_opts_new)))
      (core func $c_set_fbt (canon lower (func $f_set_fbt)))
      (core func $c_req_new (canon lower (func $f_req_new) (memory $mem)))
      (core func $c_set_scheme (canon lower (func $f_set_scheme) (memory $mem)))
      (core func $c_set_auth (canon lower (func $f_set_auth) (memory $mem)))
      (core func $c_set_path (canon lower (func $f_set_path) (memory $mem)))
      (core func $c_send (canon lower (func $f_send) async (memory $mem)))

      (core func $tr (canon task.return (result (result))))
      (core func $sc (canon subtask.cancel))
      (core func $sd (canon subtask.drop))
      (core func $wsn (canon waitable-set.new))
      (core func $wj (canon waitable.join))
      (core func $wsw (canon waitable-set.wait (memory $mem)))
      (core func $wsd (canon waitable-set.drop))

      (core module $app
        (import "env" "mem" (memory 2))
        (import "w" "pblock" (func $pblock (param i32)))
        (import "w" "sub_dur" (func $sub_dur (param i64) (result i32)))
        (import "w" "wait_async" (func $wait_async (param i64) (result i32)))
        (import "w" "fields_new" (func $fields_new (result i32)))
        (import "w" "opts_new" (func $opts_new (result i32)))
        (import "w" "set_fbt" (func $set_fbt (param i32 i32 i64) (result i32)))
        (import "w" "req_new" (func $req_new (param i32 i32 i32 i32 i32 i32 i32)))
        (import "w" "set_scheme" (func $set_scheme (param i32 i32 i32 i32 i32) (result i32)))
        (import "w" "set_auth" (func $set_auth (param i32 i32 i32 i32) (result i32)))
        (import "w" "set_path" (func $set_path (param i32 i32 i32 i32) (result i32)))
        (import "w" "send" (func $send (param i32 i32) (result i32)))
        (import "cm" "tr" (func $tr (param i32)))
        (import "cm" "sc" (func $sc (param i32) (result i32)))
        (import "cm" "sd" (func $sd (param i32)))
        (import "cm" "wsn" (func $wsn (result i32)))
        (import "cm" "wj" (func $wj (param i32 i32)))
        (import "cm" "wsw" (func $wsw (param i32 i32) (result i32)))
        (import "cm" "wsd" (func $wsd (param i32)))

        (func (export "run")
          (local $req i32) (local $opts i32) (local $st i32) (local $sub_h i32)
          (local $ws i32) (local $i i32)
          (local $t0 i32) (local $ok1 i32) (local $ok2 i32)

          ;; 1. Deterministically fill all 4,096 pending ring slots with long timers (1 hour;
          ;; cancelled on teardown, long enough never to expire under debug overflow-checks).
          (local.set $t0 (i32.shr_u (call $wait_async (i64.const 3600000000000)) (i32.const 4)))
          (local.set $i (i32.const 1))
          (loop $fill
            (drop (call $wait_async (i64.const 3600000000000)))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br_if $fill (i32.lt_u (local.get $i) (i32.const 4096)))
          )

          ;; Case A: Rejected socket_open/OP_NET_CONNECT under full 4,096 pending ring
          ;; quota -> Err(6) (connection-refused) or Err(7) (connection-terminated).
          (call $req_new (call $fields_new) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 256))
          (local.set $req (i32.load (i32.const 256)))
          (drop (call $set_scheme (local.get $req) (i32.const 1) (i32.const 0) (i32.const 0) (i32.const 0)))
          (drop (call $set_auth (local.get $req) (i32.const 1) (i32.const 96) (i32.const {auth_b_len})))
          (drop (call $set_path (local.get $req) (i32.const 1) (i32.const 128) (i32.const 8)))
          (local.set $st (call $send (local.get $req) (i32.const 320)))
          (local.set $sub_h (i32.shr_u (local.get $st) (i32.const 4)))
          (if (i32.ne (i32.and (local.get $st) (i32.const 0xF)) (i32.const 2))
            (then
              (local.set $ws (call $wsn))
              (call $wj (local.get $sub_h) (local.get $ws))
              (drop (call $wsw (local.get $ws) (i32.const 400)))
              (call $wj (local.get $sub_h) (i32.const 0))
              (call $sd (local.get $sub_h))
              (call $wsd (local.get $ws))
            )
          )
          (local.set $ok1
            (i32.and
              (i32.eq (i32.load8_u (i32.const 320)) (i32.const 1))
              (i32.or
                (i32.eq (i32.load8_u (i32.const 328)) (i32.const 6))
                (i32.eq (i32.load8_u (i32.const 328)) (i32.const 7)))))

          ;; Case B: Rejected OP_TIMEOUT paired with OP_IO_POLL (4,095 pending timers
          ;; + first_byte_timeout). Cancel $t0 and flush via a 1ns pollable.block so
          ;; exactly 1 slot is free: OP_NET_CONNECT (1 SQE) and OP_IO_POLL (1st of 2 SQEs)
          ;; succeed, while the paired OP_TIMEOUT (2nd SQE) hits RING_ELIMIT -> Err(7),
          ;; NOT HTTP_ERR_CONNECTION_READ_TIMEOUT (9).
          (drop (call $sc (local.get $t0)))
          (call $sd (local.get $t0))
          (call $pblock (call $sub_dur (i64.const 1)))
          (local.set $opts (call $opts_new))
          (drop (call $set_fbt (local.get $opts) (i32.const 1) (i64.const 30000000000)))
          (call $req_new (call $fields_new) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 1) (local.get $opts) (i32.const 256))
          (local.set $req (i32.load (i32.const 256)))
          (drop (call $set_scheme (local.get $req) (i32.const 1) (i32.const 0) (i32.const 0) (i32.const 0)))
          (drop (call $set_auth (local.get $req) (i32.const 1) (i32.const 96) (i32.const {auth_b_len})))
          (drop (call $set_path (local.get $req) (i32.const 1) (i32.const 128) (i32.const 8)))
          (local.set $st (call $send (local.get $req) (i32.const 360)))
          (local.set $sub_h (i32.shr_u (local.get $st) (i32.const 4)))
          (if (i32.ne (i32.and (local.get $st) (i32.const 0xF)) (i32.const 2))
            (then
              (local.set $ws (call $wsn))
              (call $wj (local.get $sub_h) (local.get $ws))
              (drop (call $wsw (local.get $ws) (i32.const 400)))
              (call $wj (local.get $sub_h) (i32.const 0))
              (call $sd (local.get $sub_h))
              (call $wsd (local.get $ws))
            )
          )
          (local.set $ok2
            (i32.and
              (i32.eq (i32.load8_u (i32.const 360)) (i32.const 1))
              (i32.eq (i32.load8_u (i32.const 368)) (i32.const 7))))

          (if (i32.and (local.get $ok1) (local.get $ok2))
            (then (call $tr (i32.const 0)))
            (else (call $tr (i32.const 1)))
          )
        )
      )

      (core instance $env (export "mem" (memory $mem)))
      (core instance $w
        (export "pblock" (func $c_pblock))
        (export "sub_dur" (func $c_sub_dur))
        (export "wait_async" (func $c_wait_async))
        (export "fields_new" (func $c_fields_new))
        (export "opts_new" (func $c_opts_new))
        (export "set_fbt" (func $c_set_fbt))
        (export "req_new" (func $c_req_new))
        (export "set_scheme" (func $c_set_scheme))
        (export "set_auth" (func $c_set_auth))
        (export "set_path" (func $c_set_path))
        (export "send" (func $c_send))
      )
      (core instance $cm
        (export "tr" (func $tr))
        (export "sc" (func $sc))
        (export "sd" (func $sd))
        (export "wsn" (func $wsn))
        (export "wj" (func $wj))
        (export "wsw" (func $wsw))
        (export "wsd" (func $wsd))
      )
      (core instance $app_i (instantiate $app (with "env" (instance $env)) (with "w" (instance $w)) (with "cm" (instance $cm))))
      (alias core export $app_i "run" (core func $run_core))
      (type $run_ty (func async (result (result))))
      (func $run_lifted (type $run_ty) (canon lift (core func $run_core) async (memory $mem)))
      (instance $cli_run (export "run" (func $run_lifted)))
      (export "wasi:cli/run@0.3.0" (instance $cli_run))
    )"#
    );

    let buf = wast::parser::ParseBuffer::new(&wat).expect("lex wat");
    let mut parsed = wast::parser::parse::<wast::Wat<'_>>(&buf).expect("parse wat");
    let comp_bytes = parsed.encode().expect("encode wat");
    let plan = decode_component(&comp_bytes)
        .expect("decode component")
        .encode_plan()
        .expect("encode plan");

    let (in_tx, in_rx) = kernel.create_channel(4, 16 * 1024 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(4, 1024 * 1024);
    let mut caps = CapTable::new();
    caps.set_allow_code_load(true);
    caps.set_net_policy(shoken::NetPolicy::loopback_only());
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut boot = encode_wasi_boot(1, "", &[], &plan);
    boot.extend_from_slice(&0u32.to_le_bytes()); // svc_handle = 0
    in_tx.send_blocking(boot).unwrap();

    let mut spec = DomainSpec::new(wasi_mod, "wasi_run");
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    let dom = kernel.spawn(spec).unwrap();

    let reply = out_rx.recv_blocking();
    let outcome = dom.join();
    let _ = done_b_tx.send(());
    let _ = std::net::TcpStream::connect(("127.0.0.1", port_b));
    let _ = srv_b.join();
    drop(in_tx);

    assert!(
        outcome.result.is_ok(),
        "HTTP client under full pending ring quota trapped: {outcome:?}"
    );
    let reply = reply.expect("component reply");
    assert_eq!(
        reply[0],
        0,
        "component failed: {}",
        String::from_utf8_lossy(&reply[5..])
    );
    assert_eq!(i32::from_le_bytes(reply[1..5].try_into().unwrap()), 0);
}

#[test]
fn wasi03_http_cancel_timeout_eof_and_uri_guard() {
    use std::net::TcpListener;

    let wasi_mod = build_and_load_wasi_module();
    let kernel = Kernel::new(2);

    // Silent mock server handling 2 sequential connections (Case 1: timeout,
    // Case 2: subtask.cancel). After reading the request, each connection must
    // observe peer EOF while the component is still alive (before domain exit).
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
    let port = listener.local_addr().unwrap().port();
    let (eof_tx, eof_rx) = std::sync::mpsc::channel::<bool>();
    let srv = std::thread::spawn(move || {
        for _ in 0..2 {
            let Ok((mut sock, _)) = listener.accept() else {
                let _ = eof_tx.send(false);
                return;
            };
            let _ = sock.set_read_timeout(Some(std::time::Duration::from_secs(3)));
            let mut req = [0u8; 512];
            let _ = sock.read(&mut req);
            // Wait for peer FIN (n == 0). The component sleeps 250ms after
            // timeout/cancel before exiting, so EOF arriving within 150ms proves
            // the socket closed during cleanup rather than on domain teardown.
            let _ = sock.set_read_timeout(Some(std::time::Duration::from_millis(200)));
            let mut eof_buf = [0u8; 16];
            let saw_eof = matches!(sock.read(&mut eof_buf), Ok(0));
            let _ = eof_tx.send(saw_eof);
        }
    });

    let auth = format!("127.0.0.1:{port}");
    let auth_len = auth.len();
    let wat = format!(
        r#"(component
      (type $t_err (variant (case "dns-timeout") (case "body-size" (option u64))))
      (type $t_res_unit (result (error $t_err)))
      (type $t_scheme (variant (case "HTTP") (case "HTTPS") (case "other" string)))
      (type $t_opt_scheme (option $t_scheme))
      (type $t_opt_str (option string))
      (type $t_opt_dur (option u64))
      (type $t_stream_u8 (stream u8))
      (type $t_opt_stream (option $t_stream_u8))
      (type $t_fut_unit (future $t_res_unit))

      (import "wasi:clocks/monotonic-clock@0.3.0" (instance $mclk
        (export "wait-for" (func async (param "how-long" u64)))
      ))
      (import "wasi:http/types@0.3.0" (instance $htypes
        (export "fields" (type $fields (sub resource)))
        (export "request-options" (type $req_opts (sub resource)))
        (export "request" (type $request (sub resource)))
        (export "response" (type $response (sub resource)))
        (export "[constructor]fields" (func (result (own $fields))))
        (export "[constructor]request-options" (func (result (own $req_opts))))
        (export "[method]request-options.set-first-byte-timeout" (func (param "self" (borrow $req_opts)) (param "duration" $t_opt_dur) (result (result))))
        (export "[static]request.new" (func
          (param "headers" (own $fields))
          (param "contents" $t_opt_stream)
          (param "trailers" (future (result (option (own $fields)) (error $t_err))))
          (param "options" (option (own $req_opts)))
          (result (tuple (own $request) $t_fut_unit))
        ))
        (export "[method]request.set-scheme" (func (param "self" (borrow $request)) (param "scheme" $t_opt_scheme) (result (result))))
        (export "[method]request.set-authority" (func (param "self" (borrow $request)) (param "authority" $t_opt_str) (result (result))))
        (export "[method]request.set-path-with-query" (func (param "self" (borrow $request)) (param "path" $t_opt_str) (result (result))))
      ))
      (alias export $htypes "request" (type $request_t))
      (alias export $htypes "response" (type $response_t))
      (type $t_res_resp (result (own $response_t) (error $t_err)))

      (import "wasi:http/client@0.3.0" (instance $hclient
        (export "send" (func async (param "request" (own $request_t)) (result $t_res_resp)))
      ))

      (core module $mem_mod
        (memory (export "mem") 2)
        (data (i32.const 64) "{auth}")
        (data (i32.const 128) "/slow")
        (data (i32.const 160) "/ok HTTP/1.1\0d\0aX: 1")
        (data (i32.const 192) "127.0.0.1\0d\0aHost: x")
      )
      (core instance $mem_i (instantiate $mem_mod))
      (alias core export $mem_i "mem" (core memory $mem))

      (alias export $mclk "wait-for" (func $f_wait_for))
      (alias export $htypes "[constructor]fields" (func $f_fields_new))
      (alias export $htypes "[constructor]request-options" (func $f_opts_new))
      (alias export $htypes "[method]request-options.set-first-byte-timeout" (func $f_set_fbt))
      (alias export $htypes "[static]request.new" (func $f_req_new))
      (alias export $htypes "[method]request.set-scheme" (func $f_set_scheme))
      (alias export $htypes "[method]request.set-authority" (func $f_set_auth))
      (alias export $htypes "[method]request.set-path-with-query" (func $f_set_path))
      (alias export $hclient "send" (func $f_send))

      (core func $c_wait (canon lower (func $f_wait_for) async))
      (core func $c_fields_new (canon lower (func $f_fields_new)))
      (core func $c_opts_new (canon lower (func $f_opts_new)))
      (core func $c_set_fbt (canon lower (func $f_set_fbt)))
      (core func $c_req_new (canon lower (func $f_req_new) (memory $mem)))
      (core func $c_set_scheme (canon lower (func $f_set_scheme) (memory $mem)))
      (core func $c_set_auth (canon lower (func $f_set_auth) (memory $mem)))
      (core func $c_set_path (canon lower (func $f_set_path) (memory $mem)))
      (core func $c_send (canon lower (func $f_send) async (memory $mem)))

      (core func $tr (canon task.return (result (result))))
      (core func $sc (canon subtask.cancel))
      (core func $sd (canon subtask.drop))
      (core func $wsn (canon waitable-set.new))
      (core func $wj (canon waitable.join))
      (core func $wsw (canon waitable-set.wait (memory $mem)))
      (core func $wsd (canon waitable-set.drop))

      (core module $app
        (import "env" "mem" (memory 2))
        (import "w" "wait" (func $wait (param i64) (result i32)))
        (import "w" "fields_new" (func $fields_new (result i32)))
        (import "w" "opts_new" (func $opts_new (result i32)))
        (import "w" "set_fbt" (func $set_fbt (param i32 i32 i64) (result i32)))
        (import "w" "req_new" (func $req_new (param i32 i32 i32 i32 i32 i32 i32)))
        (import "w" "set_scheme" (func $set_scheme (param i32 i32 i32 i32 i32) (result i32)))
        (import "w" "set_auth" (func $set_auth (param i32 i32 i32 i32) (result i32)))
        (import "w" "set_path" (func $set_path (param i32 i32 i32 i32) (result i32)))
        (import "w" "send" (func $send (param i32 i32) (result i32)))
        (import "cm" "tr" (func $tr (param i32)))
        (import "cm" "sc" (func $sc (param i32) (result i32)))
        (import "cm" "sd" (func $sd (param i32)))
        (import "cm" "wsn" (func $wsn (result i32)))
        (import "cm" "wj" (func $wj (param i32 i32)))
        (import "cm" "wsw" (func $wsw (param i32 i32) (result i32)))
        (import "cm" "wsd" (func $wsd (param i32)))

        (func $sleep_ms (param $ms i64)
          (local $st i32) (local $sh i32) (local $ws i32)
          (local.set $st (call $wait (i64.mul (local.get $ms) (i64.const 1000000))))
          (if (i32.ne (i32.and (local.get $st) (i32.const 0xF)) (i32.const 2))
            (then
              (local.set $sh (i32.shr_u (local.get $st) (i32.const 4)))
              (local.set $ws (call $wsn))
              (call $wj (local.get $sh) (local.get $ws))
              (drop (call $wsw (local.get $ws) (i32.const 400)))
              (call $wj (local.get $sh) (i32.const 0))
              (call $sd (local.get $sh))
              (call $wsd (local.get $ws))
            )
          )
        )

        (func (export "run")
          (local $req i32) (local $opts i32) (local $st i32) (local $sub_h i32)
          (local $ws i32) (local $ok i32)
          (local.set $ok (i32.const 1))

          ;; 1. Verify set-path-with-query & set-authority reject CRLF smuggling.
          (call $req_new (call $fields_new) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 256))
          (local.set $req (i32.load (i32.const 256)))
          (if (i32.ne (call $set_path (local.get $req) (i32.const 1) (i32.const 160) (i32.const 18)) (i32.const 1))
            (then (local.set $ok (i32.const 0)))
          )
          (if (i32.ne (call $set_auth (local.get $req) (i32.const 1) (i32.const 192) (i32.const 18)) (i32.const 1))
            (then (local.set $ok (i32.const 0)))
          )

          ;; 2. First-byte timeout must close the TCP socket immediately -> Err(9).
          (local.set $opts (call $opts_new))
          (drop (call $set_fbt (local.get $opts) (i32.const 1) (i64.const 40000000)))
          (call $req_new (call $fields_new) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 1) (local.get $opts) (i32.const 256))
          (local.set $req (i32.load (i32.const 256)))
          (drop (call $set_scheme (local.get $req) (i32.const 1) (i32.const 0) (i32.const 0) (i32.const 0)))
          (drop (call $set_auth (local.get $req) (i32.const 1) (i32.const 64) (i32.const {auth_len})))
          (drop (call $set_path (local.get $req) (i32.const 1) (i32.const 128) (i32.const 5)))
          (local.set $st (call $send (local.get $req) (i32.const 320)))
          (local.set $sub_h (i32.shr_u (local.get $st) (i32.const 4)))
          (if (i32.ne (i32.and (local.get $st) (i32.const 0xF)) (i32.const 2))
            (then
              (local.set $ws (call $wsn))
              (call $wj (local.get $sub_h) (local.get $ws))
              (drop (call $wsw (local.get $ws) (i32.const 400)))
              (call $wj (local.get $sub_h) (i32.const 0))
              (call $sd (local.get $sub_h))
              (call $wsd (local.get $ws))
            )
          )
          (if (i32.ne (i32.load8_u (i32.const 320)) (i32.const 1))
            (then (local.set $ok (i32.const 0)))
          )
          (if (i32.ne (i32.load8_u (i32.const 328)) (i32.const 9))
            (then (local.set $ok (i32.const 0)))
          )
          ;; Keep the component alive longer than the server's 200ms EOF timeout.
          (call $sleep_ms (i64.const 250))

          ;; 3. subtask.cancel while awaiting response must also close socket immediately.
          (call $req_new (call $fields_new) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 256))
          (local.set $req (i32.load (i32.const 256)))
          (drop (call $set_scheme (local.get $req) (i32.const 1) (i32.const 0) (i32.const 0) (i32.const 0)))
          (drop (call $set_auth (local.get $req) (i32.const 1) (i32.const 64) (i32.const {auth_len})))
          (drop (call $set_path (local.get $req) (i32.const 1) (i32.const 128) (i32.const 5)))
          (local.set $st (call $send (local.get $req) (i32.const 360)))
          (local.set $sub_h (i32.shr_u (local.get $st) (i32.const 4)))
          (call $sleep_ms (i64.const 30))
          (drop (call $sc (local.get $sub_h)))
          (call $sd (local.get $sub_h))
          (call $sleep_ms (i64.const 250))

          (if (local.get $ok)
            (then (call $tr (i32.const 0)))
            (else (call $tr (i32.const 1)))
          )
        )
      )

      (core instance $env (export "mem" (memory $mem)))
      (core instance $w
        (export "wait" (func $c_wait))
        (export "fields_new" (func $c_fields_new))
        (export "opts_new" (func $c_opts_new))
        (export "set_fbt" (func $c_set_fbt))
        (export "req_new" (func $c_req_new))
        (export "set_scheme" (func $c_set_scheme))
        (export "set_auth" (func $c_set_auth))
        (export "set_path" (func $c_set_path))
        (export "send" (func $c_send))
      )
      (core instance $cm
        (export "tr" (func $tr))
        (export "sc" (func $sc))
        (export "sd" (func $sd))
        (export "wsn" (func $wsn))
        (export "wj" (func $wj))
        (export "wsw" (func $wsw))
        (export "wsd" (func $wsd))
      )
      (core instance $app_i (instantiate $app (with "env" (instance $env)) (with "w" (instance $w)) (with "cm" (instance $cm))))
      (alias core export $app_i "run" (core func $run_core))
      (type $run_ty (func async (result (result))))
      (func $run_lifted (type $run_ty) (canon lift (core func $run_core) async (memory $mem)))
      (instance $cli_run (export "run" (func $run_lifted)))
      (export "wasi:cli/run@0.3.0" (instance $cli_run))
    )"#
    );

    let buf = wast::parser::ParseBuffer::new(&wat).expect("lex wat");
    let mut parsed = wast::parser::parse::<wast::Wat<'_>>(&buf).expect("parse wat");
    let comp_bytes = parsed.encode().expect("encode wat");
    let plan = decode_component(&comp_bytes)
        .expect("decode component")
        .encode_plan()
        .expect("encode plan");

    let (in_tx, in_rx) = kernel.create_channel(4, 16 * 1024 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(4, 1024 * 1024);
    let mut caps = CapTable::new();
    caps.set_allow_code_load(true);
    caps.set_net_policy(shoken::NetPolicy::loopback_only());
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut boot = encode_wasi_boot(1, "", &[], &plan);
    boot.extend_from_slice(&0u32.to_le_bytes());
    in_tx.send_blocking(boot).unwrap();

    let mut spec = DomainSpec::new(wasi_mod, "wasi_run");
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    let dom = kernel.spawn(spec).unwrap();

    let reply = out_rx.recv_blocking();
    let outcome = dom.join();
    let _ = srv.join();
    drop(in_tx);

    assert!(outcome.result.is_ok(), "component trapped: {outcome:?}");
    let reply = reply.expect("component reply");
    assert_eq!(reply[0], 0, "component failed");
    assert_eq!(i32::from_le_bytes(reply[1..5].try_into().unwrap()), 0);
    assert!(
        eof_rx.recv().unwrap(),
        "peer must see TCP EOF immediately on first-byte timeout"
    );
    assert!(
        eof_rx.recv().unwrap(),
        "peer must see TCP EOF immediately on subtask.cancel"
    );
}
