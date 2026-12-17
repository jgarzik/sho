//! Integration tests for capability-gated async host I/O over `sho.ring_enter`
//! (`OP_FS_*`, `OP_NET_*`, `OP_DNS_*`, `OP_PROC_*`, `OP_IO_CLOSE`, `OP_RANDOM_BYTES`).

use std::fs;
use std::io::{Read as _, Write as _};
use std::net::{TcpStream, UdpSocket};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::symlink;
use std::os::unix::net::UnixListener;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

use shoken::{
    CapTable, DomainSpec, Engine, FS_FSYNC_DATA, FS_OPEN_CREATE, FS_OPEN_DIRECTORY, FS_OPEN_READ,
    FS_OPEN_TRUNC, FS_OPEN_WRITE, FS_STAT_NOFOLLOW, FS_STAT_RECORD_SIZE, FS_UNLINK_DIR, Kernel,
    NET_ACCEPT_MULTISHOT, NET_AF_INET, NET_AF_UNIX, NET_MSG_ADDR, NET_OPT_NODELAY,
    NET_OPT_REUSEADDR, NET_SHUT_WR, NET_SOCK_DGRAM, NET_SOCK_STREAM, NET_SOCKOPT_GET,
    NET_SOCKOPT_LOCAL_ADDR, NET_SOCKOPT_PEER_ADDR, NET_SOCKOPT_SET, NetPolicy, OP_CANCEL,
    OP_DNS_RESOLVE, OP_FS_FSYNC, OP_FS_MKDIR, OP_FS_OPENAT, OP_FS_READ, OP_FS_READDIR,
    OP_FS_RENAME, OP_FS_STAT, OP_FS_UNLINK, OP_FS_WRITE, OP_IO_CLOSE, OP_IPC_SEND, OP_NET_ACCEPT,
    OP_NET_BIND, OP_NET_CONNECT, OP_NET_LISTEN, OP_NET_RECV, OP_NET_SEND, OP_NET_SHUTDOWN,
    OP_NET_SOCKET, OP_NET_SOCKOPT, OP_TIMEOUT, RING_ECANCELED, RING_EIO, RING_ENOENT, RING_EPERM,
    RING_MORE, RING_OK, Rights, Val,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("shoken-host-io-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &PathBuf {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn compile_wat(wat: &str) -> Arc<shoken::Module> {
    let wasm = wast::parser::parse::<wast::Wat>(
        &wast::parser::ParseBuffer::new(wat).expect("parse buffer"),
    )
    .expect("parse wat")
    .encode()
    .expect("encode wat");
    Engine::new().compile(&wasm).expect("compile wasm")
}

/// Reusable WAT guest helper that exposes `sho.ring_enter` via exported
/// single-op & batch helpers, plus direct linear memory reads/writes through
/// a programmable sequence in WAT.
#[test]
fn fs_async_io_uring_full_lifecycle_and_escape_defense() {
    let tmp = TempDir::new("fs-lifecycle");
    let jail = tmp.path().join("jail");
    let outside = tmp.path().join("outside.txt");
    fs::create_dir_all(&jail).unwrap();
    fs::write(&outside, b"top-secret").unwrap();
    symlink(&outside, jail.join("escape_link")).unwrap();

    // Guest exercises:
    // 1. OP_FS_MKDIR("sub")
    // 2. OP_FS_OPENAT("sub/hello.txt", READ|WRITE|CREATE|TRUNC)
    // 3. OP_FS_WRITE(file, "hello io_uring!", offset=0)
    // 4. OP_FS_FSYNC(file, FS_FSYNC_DATA)
    // 5. OP_FS_READ(file, offset=6, len=9) -> "io_uring!"
    // 6. OP_FS_STAT(file, path_len=0) -> size == 15
    // 7. OP_FS_STAT(dir, "sub/hello.txt") -> size == 15
    // 8. OP_FS_STAT(dir, "escape_link") -> RING_EPERM (aux == EXDEV)
    // 9. OP_FS_STAT(dir, "escape_link", NOFOLLOW) -> RING_OK (lstat on symlink itself)
    // 10. OP_FS_OPENAT(dir, "../outside.txt", READ) -> RING_EPERM (EXDEV)
    // 11. OP_FS_OPENAT(dir, "escape_link", READ) -> RING_EPERM (EXDEV)
    // 12. OP_FS_RENAME("sub/hello.txt" -> "sub/moved.txt")
    // 13. OP_FS_OPENAT(dir, "sub", READ|DIRECTORY) + OP_FS_READDIR -> finds "moved.txt"
    // 14. OP_FS_UNLINK("sub/moved.txt") + OP_FS_UNLINK("sub", FS_UNLINK_DIR)
    // 15. OP_IO_CLOSE on opened handles
    // Returns 1 on complete success, or negative step code on failure.
    let wat = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 2)

          ;; Strings stored at 0x1000..
          (data (i32.const 0x1000) "sub")
          (data (i32.const 0x1010) "sub/hello.txt")
          (data (i32.const 0x1030) "hello io_uring!")
          (data (i32.const 0x1050) "escape_link")
          (data (i32.const 0x1070) "../outside.txt")
          (data (i32.const 0x1090) "sub/moved.txt")

          ;; Helper: submit 1 SQE at 0x0000 and wait for 1 CQE at 0x0100.
          ;; Returns CQE.status (and CQE.aux is stored at 0x010c).
          ;; Accepted client queue from multishot accept (ud=500):
          ;; head at 0x0300, tail at 0x0304, client handles u32[] at 0x3000..
          (func $wait_ud (param $want_ud i64) (result i32)
            (local $tail i32)
            (local $ud i64)
            (loop $lp
              (if (i32.ne (call $ring_enter (i32.const 0) (i32.const 0) (i32.const 0x0100) (i32.const 1) (i32.const 1)) (i32.const 1))
                (then (return (i32.const -999)))
              )
              (local.set $ud (i64.load (i32.const 0x0100)))
              (if (i64.eq (local.get $ud) (local.get $want_ud))
                (then (return (i32.load (i32.const 0x0108))))
              )
              ;; Stash interleaved multishot accept (ud=500, status=RING_MORE)
              (if (i64.eq (local.get $ud) (i64.const 500))
                (then
                  (if (i32.ne (i32.load (i32.const 0x0108)) (i32.const {RING_MORE}))
                    (then (return (i32.const -82)))
                  )
                  (local.set $tail (i32.load (i32.const 0x0304)))
                  (i32.store (i32.add (i32.const 0x3000) (i32.shl (local.get $tail) (i32.const 2)))
                    (i32.load (i32.const 0x010c)))
                  (i32.store (i32.const 0x0304) (i32.add (local.get $tail) (i32.const 1)))
                  (br $lp)
                )
              )
              (return (i32.const -998))
            )
            (i32.const -997)
          )

          (func $do1 (param $op i32) (param $flags i32) (param $handle i32)
                     (param $ptr i32) (param $len i32) (param $arg i64) (param $ud i64)
                     (result i32)
            (i32.store16 (i32.const 0x0000) (local.get $op))
            (i32.store16 (i32.const 0x0002) (local.get $flags))
            (i32.store   (i32.const 0x0004) (local.get $handle))
            (i32.store   (i32.const 0x0008) (local.get $ptr))
            (i32.store   (i32.const 0x000c) (local.get $len))
            (i64.store   (i32.const 0x0010) (local.get $arg))
            (i64.store   (i32.const 0x0018) (local.get $ud))
            (drop (call $ring_enter (i32.const 0x0000) (i32.const 1) (i32.const 0x0100) (i32.const 0) (i32.const 0)))
            (call $wait_ud (local.get $ud))
          )

          (func $next_accepted (result i32)
            (local $head i32)
            (local $tail i32)
            (local $st i32)
            (local.set $head (i32.load (i32.const 0x0300)))
            (local.set $tail (i32.load (i32.const 0x0304)))
            (if (i32.lt_u (local.get $head) (local.get $tail))
              (then
                (i32.store (i32.const 0x0300) (i32.add (local.get $head) (i32.const 1)))
                (return (i32.load (i32.add (i32.const 0x3000) (i32.shl (local.get $head) (i32.const 2)))))
              )
            )
            (local.set $st (call $wait_ud (i64.const 500)))
            (if (i32.ne (local.get $st) (i32.const {RING_MORE}))
              (then (return (i32.const -82)))
            )
            (i32.load (i32.const 0x010c))
          )

          (func (export "run") (param $dir i32) (result i32)
            (local $st i32)
            (local $file i32)
            (local $sub i32)

            ;; 1. mkdir("sub")
            (local.set $st (call $do1 (i32.const {OP_FS_MKDIR}) (i32.const 0) (local.get $dir)
              (i32.const 0x1000) (i32.const 3) (i64.const 493) (i64.const 1)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -1))))

            ;; 2. openat("sub/hello.txt", READ|WRITE|CREATE|TRUNC)
            (local.set $st (call $do1 (i32.const {OP_FS_OPENAT})
              (i32.const {open_rwct}) (local.get $dir)
              (i32.const 0x1010) (i32.const 13) (i64.const 420) (i64.const 2)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -2))))
            (local.set $file (i32.load (i32.const 0x010c)))

            ;; 3. write("hello io_uring!", offset=0)
            (local.set $st (call $do1 (i32.const {OP_FS_WRITE}) (i32.const 0) (local.get $file)
              (i32.const 0x1030) (i32.const 15) (i64.const 0) (i64.const 3)))
            (if (i32.ne (local.get $st) (i32.const 15)) (then (return (i32.const -3))))

            ;; 4. fsync(file, FS_FSYNC_DATA)
            (local.set $st (call $do1 (i32.const {OP_FS_FSYNC}) (i32.const {FS_FSYNC_DATA}) (local.get $file)
              (i32.const 0) (i32.const 0) (i64.const 0) (i64.const 4)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -4))))

            ;; 5. read(file, offset=6, len=9) into 0x2000 -> "io_uring!"
            (local.set $st (call $do1 (i32.const {OP_FS_READ}) (i32.const 0) (local.get $file)
              (i32.const 0x2000) (i32.const 9) (i64.const 6) (i64.const 5)))
            (if (i32.ne (local.get $st) (i32.const 9)) (then (return (i32.const -5))))
            ;; verify first byte 'i' (105) and last byte '!' (33)
            (if (i32.ne (i32.load8_u (i32.const 0x2000)) (i32.const 105)) (then (return (i32.const -51))))
            (if (i32.ne (i32.load8_u (i32.const 0x2008)) (i32.const 33)) (then (return (i32.const -52))))

            ;; 6. fstat on file handle (desc at 0x0200: path_ptr=0, path_len=0, out_ptr=0x2100, out_len=88)
            (i32.store (i32.const 0x0200) (i32.const 0))
            (i32.store (i32.const 0x0204) (i32.const 0))
            (i32.store (i32.const 0x0208) (i32.const 0x2100))
            (i32.store (i32.const 0x020c) (i32.const {FS_STAT_RECORD_SIZE}))
            (local.set $st (call $do1 (i32.const {OP_FS_STAT}) (i32.const 0) (local.get $file)
              (i32.const 0x0200) (i32.const 16) (i64.const 0) (i64.const 6)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -6))))
            (if (i64.ne (i64.load (i32.const 0x2100)) (i64.const 15)) (then (return (i32.const -61))))

            ;; 7. stat on dir + "sub/hello.txt"
            (i32.store (i32.const 0x0200) (i32.const 0x1010))
            (i32.store (i32.const 0x0204) (i32.const 13))
            (i32.store (i32.const 0x0208) (i32.const 0x2200))
            (i32.store (i32.const 0x020c) (i32.const {FS_STAT_RECORD_SIZE}))
            (local.set $st (call $do1 (i32.const {OP_FS_STAT}) (i32.const 0) (local.get $dir)
              (i32.const 0x0200) (i32.const 16) (i64.const 0) (i64.const 7)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -7))))
            (if (i64.ne (i64.load (i32.const 0x2200)) (i64.const 15)) (then (return (i32.const -71))))

            ;; 8. stat following symlink escape_link -> RING_EPERM (aux == EXDEV = 18)
            (i32.store (i32.const 0x0200) (i32.const 0x1050))
            (i32.store (i32.const 0x0204) (i32.const 11))
            (local.set $st (call $do1 (i32.const {OP_FS_STAT}) (i32.const 0) (local.get $dir)
              (i32.const 0x0200) (i32.const 16) (i64.const 0) (i64.const 8)))
            (if (i32.ne (local.get $st) (i32.const {RING_EPERM})) (then (return (i32.const -8))))
            (if (i32.ne (i32.load (i32.const 0x010c)) (i32.const {exdev})) (then (return (i32.const -81))))

            ;; 9. stat NOFOLLOW on escape_link succeeds (stats the symlink inode itself)
            (local.set $st (call $do1 (i32.const {OP_FS_STAT}) (i32.const {FS_STAT_NOFOLLOW}) (local.get $dir)
              (i32.const 0x0200) (i32.const 16) (i64.const 0) (i64.const 9)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -9))))

            ;; 10. openat("../outside.txt", READ) -> RING_EPERM (EXDEV)
            (local.set $st (call $do1 (i32.const {OP_FS_OPENAT}) (i32.const {FS_OPEN_READ}) (local.get $dir)
              (i32.const 0x1070) (i32.const 14) (i64.const 0) (i64.const 10)))
            (if (i32.ne (local.get $st) (i32.const {RING_EPERM})) (then (return (i32.const -10))))

            ;; 11. openat("escape_link", READ) -> RING_EPERM (EXDEV)
            (local.set $st (call $do1 (i32.const {OP_FS_OPENAT}) (i32.const {FS_OPEN_READ}) (local.get $dir)
              (i32.const 0x1050) (i32.const 11) (i64.const 0) (i64.const 11)))
            (if (i32.ne (local.get $st) (i32.const {RING_EPERM})) (then (return (i32.const -11))))

            ;; Close file before rename/unlink
            (local.set $st (call $do1 (i32.const {OP_IO_CLOSE}) (i32.const 0) (local.get $file)
              (i32.const 0) (i32.const 0) (i64.const 0) (i64.const 12)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -12))))

            ;; 12. rename("sub/hello.txt" -> "sub/moved.txt")
            (i32.store (i32.const 0x0210) (i32.const 0x1010))
            (i32.store (i32.const 0x0214) (i32.const 13))
            (i32.store (i32.const 0x0218) (i32.const 0x1090))
            (i32.store (i32.const 0x021c) (i32.const 13))
            (local.set $st (call $do1 (i32.const {OP_FS_RENAME}) (i32.const 0) (local.get $dir)
              (i32.const 0x0210) (i32.const 16) (i64.extend_i32_u (local.get $dir)) (i64.const 13)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -13))))

            ;; 13. openat("sub", READ|DIRECTORY) + readdir -> 1 entry ("moved.txt", name_len=9)
            (local.set $st (call $do1 (i32.const {OP_FS_OPENAT})
              (i32.const {open_dir}) (local.get $dir)
              (i32.const 0x1000) (i32.const 3) (i64.const 0) (i64.const 14)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -14))))
            (local.set $sub (i32.load (i32.const 0x010c)))

            (local.set $st (call $do1 (i32.const {OP_FS_READDIR}) (i32.const 0) (local.get $sub)
              (i32.const 0x3000) (i32.const 1024) (i64.const 0) (i64.const 15)))
            ;; 12 header bytes + 9 bytes ("moved.txt") == 21 bytes, aux == 1 entry
            (if (i32.ne (local.get $st) (i32.const 21)) (then (return (i32.const -15))))
            (if (i32.ne (i32.load (i32.const 0x010c)) (i32.const 1)) (then (return (i32.const -151))))
            (if (i32.ne (i32.load16_u (i32.const 0x3002)) (i32.const 9)) (then (return (i32.const -152))))
            ;; first char 'm' (109)
            (if (i32.ne (i32.load8_u (i32.const 0x300c)) (i32.const 109)) (then (return (i32.const -153))))

            (local.set $st (call $do1 (i32.const {OP_IO_CLOSE}) (i32.const 0) (local.get $sub)
              (i32.const 0) (i32.const 0) (i64.const 0) (i64.const 16)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -16))))

            ;; 14. unlink("sub/moved.txt") + rmdir("sub")
            (local.set $st (call $do1 (i32.const {OP_FS_UNLINK}) (i32.const 0) (local.get $dir)
              (i32.const 0x1090) (i32.const 13) (i64.const 0) (i64.const 17)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -17))))

            (local.set $st (call $do1 (i32.const {OP_FS_UNLINK}) (i32.const {FS_UNLINK_DIR}) (local.get $dir)
              (i32.const 0x1000) (i32.const 3) (i64.const 0) (i64.const 18)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -18))))

            ;; Unlinking again returns RING_ENOENT with aux == ENOENT (2)
            (local.set $st (call $do1 (i32.const {OP_FS_UNLINK}) (i32.const {FS_UNLINK_DIR}) (local.get $dir)
              (i32.const 0x1000) (i32.const 3) (i64.const 0) (i64.const 19)))
            (if (i32.ne (local.get $st) (i32.const {RING_ENOENT})) (then (return (i32.const -19))))
            (if (i32.ne (i32.load (i32.const 0x010c)) (i32.const {enoent})) (then (return (i32.const -191))))

            (i32.const 1)
          )
        )
        "#,
        open_rwct = FS_OPEN_READ | FS_OPEN_WRITE | FS_OPEN_CREATE | FS_OPEN_TRUNC,
        open_dir = FS_OPEN_READ | FS_OPEN_DIRECTORY,
        exdev = libc::EXDEV,
        enoent = libc::ENOENT,
    );

    let module = compile_wat(&wat);
    let kernel = Kernel::new(2);
    let mut caps = CapTable::new();
    let dir_h = caps.insert_dir(&jail, Rights::FS_ALL).unwrap().unwrap();

    let mut spec = DomainSpec::new(module, "run");
    spec.args = vec![Val::I32(dir_h.raw() as i32)];
    spec.caps = caps;

    let outcome = kernel.spawn(spec).unwrap().join();
    assert_eq!(outcome.result, Ok(vec![Val::I32(1)]));
    assert!(!jail.join("sub").exists());
}

#[test]
fn fs_readonly_rights_enforcement_and_os_errno_in_aux() {
    let tmp = TempDir::new("fs-rights");
    fs::write(tmp.path().join("exist.txt"), b"abc").unwrap();

    let wat = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (data (i32.const 0x1000) "exist.txt")

          (func $do1 (param $op i32) (param $flags i32) (param $handle i32)
                     (param $ptr i32) (param $len i32) (param $arg i64)
                     (result i32)
            (i32.store16 (i32.const 0x0000) (local.get $op))
            (i32.store16 (i32.const 0x0002) (local.get $flags))
            (i32.store   (i32.const 0x0004) (local.get $handle))
            (i32.store   (i32.const 0x0008) (local.get $ptr))
            (i32.store   (i32.const 0x000c) (local.get $len))
            (i64.store   (i32.const 0x0010) (local.get $arg))
            (i64.store   (i32.const 0x0018) (i64.const 42))
            (drop (call $ring_enter (i32.const 0x0000) (i32.const 1) (i32.const 0x0100) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x0108))
          )

          (func (export "run") (param $ro_dir i32) (param $rw_dir i32) (result i32)
            ;; 1. Write-open on read-only dir -> RING_EPERM
            (if (i32.ne (call $do1 (i32.const {OP_FS_OPENAT}) (i32.const {FS_OPEN_WRITE}) (local.get $ro_dir)
                (i32.const 0x1000) (i32.const 9) (i64.const 0)) (i32.const {RING_EPERM}))
              (then (return (i32.const -1))))
            ;; 2. mkdir on read-only dir -> RING_EPERM
            (if (i32.ne (call $do1 (i32.const {OP_FS_MKDIR}) (i32.const 0) (local.get $ro_dir)
                (i32.const 0x1000) (i32.const 9) (i64.const 0)) (i32.const {RING_EPERM}))
              (then (return (i32.const -2))))
            ;; 3. mkdir existing file on rw_dir -> RING_EIO with aux == EEXIST (17)
            (if (i32.ne (call $do1 (i32.const {OP_FS_MKDIR}) (i32.const 0) (local.get $rw_dir)
                (i32.const 0x1000) (i32.const 9) (i64.const 0)) (i32.const {RING_EIO}))
              (then (return (i32.const -3))))
            (if (i32.ne (i32.load (i32.const 0x010c)) (i32.const {eexist}))
              (then (return (i32.const -31))))
            (i32.const 1)
          )
        )
        "#,
        eexist = libc::EEXIST,
    );

    let module = compile_wat(&wat);
    let kernel = Kernel::new(2);
    let mut caps = CapTable::new();
    let ro = caps
        .insert_dir(tmp.path(), Rights::FS_READ_ONLY)
        .unwrap()
        .unwrap();
    let rw = caps
        .insert_dir(tmp.path(), Rights::FS_ALL)
        .unwrap()
        .unwrap();

    let mut spec = DomainSpec::new(module, "run");
    spec.args = vec![Val::I32(ro.raw() as i32), Val::I32(rw.raw() as i32)];
    spec.caps = caps;

    let outcome = kernel.spawn(spec).unwrap().join();
    assert_eq!(outcome.result, Ok(vec![Val::I32(1)]));
}

#[test]
fn fs_async_read_on_pipe_supports_op_cancel_and_domain_teardown() {
    let mut fds = [0i32; 2];
    // SAFETY: Valid 2-element fd array for `pipe2`.
    assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
    // SAFETY: Kernel returned two open fds.
    let rfd = unsafe { OwnedFd::from_raw_fd(fds[0]) };
    let wfd = unsafe { OwnedFd::from_raw_fd(fds[1]) };

    // Guest arms a blocking OP_FS_READ(ud=100) on empty pipe alongside a 10ms OP_TIMEOUT(ud=200),
    // waits for 1 CQE (the timeout), then cancels ud=100 via OP_CANCEL(ud=300) and verifies
    // both RING_ECANCELED(100) and RING_OK(300).
    let wat = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)

          (func (export "run") (param $pipe i32) (result i32)
            (local $n i32)
            ;; SQE 0: OP_FS_READ on empty pipe (offset = u64::MAX, ud = 100)
            (i32.store16 (i32.const 0x0000) (i32.const {OP_FS_READ}))
            (i32.store16 (i32.const 0x0002) (i32.const 0))
            (i32.store   (i32.const 0x0004) (local.get $pipe))
            (i32.store   (i32.const 0x0008) (i32.const 0x2000))
            (i32.store   (i32.const 0x000c) (i32.const 64))
            (i64.store   (i32.const 0x0010) (i64.const -1))
            (i64.store   (i32.const 0x0018) (i64.const 100))

            ;; SQE 1: OP_TIMEOUT 10ms (ud = 200)
            (i32.store16 (i32.const 0x0020) (i32.const {OP_TIMEOUT}))
            (i32.store16 (i32.const 0x0022) (i32.const 0))
            (i32.store   (i32.const 0x0024) (i32.const 0))
            (i32.store   (i32.const 0x0028) (i32.const 0))
            (i32.store   (i32.const 0x002c) (i32.const 0))
            (i64.store   (i32.const 0x0030) (i64.const 10000000))
            (i64.store   (i32.const 0x0038) (i64.const 200))

            (local.set $n (call $ring_enter (i32.const 0x0000) (i32.const 2) (i32.const 0x0100) (i32.const 2) (i32.const 1)))
            (if (i32.ne (local.get $n) (i32.const 1)) (then (return (i32.const -1))))
            (if (i64.ne (i64.load (i32.const 0x0100)) (i64.const 200)) (then (return (i32.const -2))))

            ;; Cancel ud=100 via OP_CANCEL (ud=300)
            (i32.store16 (i32.const 0x0000) (i32.const {OP_CANCEL}))
            (i32.store16 (i32.const 0x0002) (i32.const 0))
            (i32.store   (i32.const 0x0004) (i32.const 0))
            (i32.store   (i32.const 0x0008) (i32.const 0))
            (i32.store   (i32.const 0x000c) (i32.const 0))
            (i64.store   (i32.const 0x0010) (i64.const 100))
            (i64.store   (i32.const 0x0018) (i64.const 300))

            (local.set $n (call $ring_enter (i32.const 0x0000) (i32.const 1) (i32.const 0x0100) (i32.const 4) (i32.const 2)))
            (if (i32.ne (local.get $n) (i32.const 2)) (then (return (i32.const -3))))
            ;; CQE 0: ud=100 RING_ECANCELED; CQE 1: ud=300 RING_OK
            (if (i64.ne (i64.load (i32.const 0x0100)) (i64.const 100)) (then (return (i32.const -4))))
            (if (i32.ne (i32.load (i32.const 0x0108)) (i32.const {RING_ECANCELED})) (then (return (i32.const -5))))
            (if (i64.ne (i64.load (i32.const 0x0110)) (i64.const 300)) (then (return (i32.const -6))))
            (if (i32.ne (i32.load (i32.const 0x0118)) (i32.const {RING_OK})) (then (return (i32.const -7))))
            (i32.const 1)
          )
        )
        "#
    );

    let module = compile_wat(&wat);
    let kernel = Kernel::new(2);
    let mut caps = CapTable::new();
    let pipe_h = caps.insert_pipe_fd(rfd, Rights::FS_READ).unwrap();
    let mut spec = DomainSpec::new(module, "run");
    spec.args = vec![Val::I32(pipe_h.raw() as i32)];
    spec.caps = caps;

    let outcome = kernel
        .spawn(spec)
        .unwrap()
        .join_timeout(Duration::from_secs(5))
        .expect("domain should finish cleanly");
    assert_eq!(outcome.result, Ok(vec![Val::I32(1)]));
    // Keep `wfd` alive until after domain completes so pipe never saw EOF.
    assert!(wfd.as_raw_fd() >= 0);
    drop(wfd);
    drop(kernel);
}

#[test]
fn net_tcp_multishot_accept_sockopt_and_shutdown() {
    let kernel = Kernel::new(2);
    let (tx_port, rx_port) = kernel.create_channel(4, 64);

    let sock_flags = NET_AF_INET | NET_SOCK_STREAM;
    let wat = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 2)

          ;; 127.0.0.1:0 SockAddrWire (8 bytes at 0x1000)
          (data (i32.const 0x1000) "\01\00\00\00\7f\00\00\01")

          ;; Accepted client queue from multishot accept (ud=500):
          ;; head at 0x0300, tail at 0x0304, client handles u32[] at 0x3000..
          (func $wait_ud (param $want_ud i64) (result i32)
            (local $tail i32)
            (local $ud i64)
            (loop $lp
              (if (i32.ne (call $ring_enter (i32.const 0) (i32.const 0) (i32.const 0x0100) (i32.const 1) (i32.const 1)) (i32.const 1))
                (then (return (i32.const -999)))
              )
              (local.set $ud (i64.load (i32.const 0x0100)))
              (if (i64.eq (local.get $ud) (local.get $want_ud))
                (then (return (i32.load (i32.const 0x0108))))
              )
              ;; Stash interleaved multishot accept (ud=500, status=RING_MORE)
              (if (i64.eq (local.get $ud) (i64.const 500))
                (then
                  (if (i32.ne (i32.load (i32.const 0x0108)) (i32.const {RING_MORE}))
                    (then (return (i32.const -82)))
                  )
                  (local.set $tail (i32.load (i32.const 0x0304)))
                  (i32.store (i32.add (i32.const 0x3000) (i32.shl (local.get $tail) (i32.const 2)))
                    (i32.load (i32.const 0x010c)))
                  (i32.store (i32.const 0x0304) (i32.add (local.get $tail) (i32.const 1)))
                  (br $lp)
                )
              )
              (return (i32.const -998))
            )
            (i32.const -997)
          )

          (func $do1 (param $op i32) (param $flags i32) (param $handle i32)
                     (param $ptr i32) (param $len i32) (param $arg i64) (param $ud i64)
                     (result i32)
            (i32.store16 (i32.const 0x0000) (local.get $op))
            (i32.store16 (i32.const 0x0002) (local.get $flags))
            (i32.store   (i32.const 0x0004) (local.get $handle))
            (i32.store   (i32.const 0x0008) (local.get $ptr))
            (i32.store   (i32.const 0x000c) (local.get $len))
            (i64.store   (i32.const 0x0010) (local.get $arg))
            (i64.store   (i32.const 0x0018) (local.get $ud))
            (drop (call $ring_enter (i32.const 0x0000) (i32.const 1) (i32.const 0x0100) (i32.const 0) (i32.const 0)))
            (call $wait_ud (local.get $ud))
          )

          (func $next_accepted (result i32)
            (local $head i32)
            (local $tail i32)
            (local $st i32)
            (local.set $head (i32.load (i32.const 0x0300)))
            (local.set $tail (i32.load (i32.const 0x0304)))
            (if (i32.lt_u (local.get $head) (local.get $tail))
              (then
                (i32.store (i32.const 0x0300) (i32.add (local.get $head) (i32.const 1)))
                (return (i32.load (i32.add (i32.const 0x3000) (i32.shl (local.get $head) (i32.const 2)))))
              )
            )
            (local.set $st (call $wait_ud (i64.const 500)))
            (if (i32.ne (local.get $st) (i32.const {RING_MORE}))
              (then (return (i32.const -82)))
            )
            (i32.load (i32.const 0x010c))
          )

          (func (export "run") (param $port_ch i32) (result i32)
            (local $srv i32)
            (local $cli i32)
            (local $st i32)
            (local $i i32)
            (local $n i32)

            ;; 1. Create IPv4 TCP socket
            (local.set $st (call $do1 (i32.const {OP_NET_SOCKET}) (i32.const {sock_flags}) (i32.const 0)
              (i32.const 0) (i32.const 0) (i64.const 0) (i64.const 1)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -1))))
            (local.set $srv (i32.load (i32.const 0x010c)))

            ;; 2. Set SO_REUSEADDR = 1 and verify via NET_SOCKOPT_GET
            (i32.store (i32.const 0x1100) (i32.const 1))
            (local.set $st (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_SET}) (local.get $srv)
              (i32.const 0x1100) (i32.const 4) (i64.const {NET_OPT_REUSEADDR}) (i64.const 2)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -2))))
            (i32.store (i32.const 0x1104) (i32.const 0))
            (local.set $st (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_GET}) (local.get $srv)
              (i32.const 0x1104) (i32.const 4) (i64.const {NET_OPT_REUSEADDR}) (i64.const 3)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -3))))
            (if (i32.eq (i32.load (i32.const 0x1104)) (i32.const 0)) (then (return (i32.const -31))))

            ;; 3. Bind 127.0.0.1:0 + Listen + getsockname
            (local.set $st (call $do1 (i32.const {OP_NET_BIND}) (i32.const 0) (local.get $srv)
              (i32.const 0x1000) (i32.const 8) (i64.const 0) (i64.const 4)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -4))))

            (local.set $st (call $do1 (i32.const {OP_NET_LISTEN}) (i32.const 0) (local.get $srv)
              (i32.const 0) (i32.const 0) (i64.const 16) (i64.const 5)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -5))))

            (local.set $st (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_LOCAL_ADDR}) (local.get $srv)
              (i32.const 0x1200) (i32.const 28) (i64.const 0) (i64.const 6)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -6))))

            ;; 4. Arm ONE multishot accept SQE (ud = 500) without blocking
            (i32.store16 (i32.const 0x0000) (i32.const {OP_NET_ACCEPT}))
            (i32.store16 (i32.const 0x0002) (i32.const {NET_ACCEPT_MULTISHOT}))
            (i32.store   (i32.const 0x0004) (local.get $srv))
            (i32.store   (i32.const 0x0008) (i32.const 0))
            (i32.store   (i32.const 0x000c) (i32.const 0))
            (i64.store   (i32.const 0x0010) (i64.const 0))
            (i64.store   (i32.const 0x0018) (i64.const 500))
            (drop (call $ring_enter (i32.const 0x0000) (i32.const 1) (i32.const 0x0100) (i32.const 1) (i32.const 0)))

            ;; 5. Send bound 8-byte SockAddrWire to host over IPC so host connects 3 clients
            (local.set $st (call $do1 (i32.const {OP_IPC_SEND}) (i32.const 0) (local.get $port_ch)
              (i32.const 0x1200) (i32.const 8) (i64.const 0) (i64.const 7)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -7))))

            ;; 6. Accept and echo 3 clients from the single armed multishot SQE
            (local.set $i (i32.const 0))
            (block $done
              (loop $lp
                (br_if $done (i32.ge_u (local.get $i) (i32.const 3)))
                (local.set $cli (call $next_accepted))
                (if (i32.le_s (local.get $cli) (i32.const 0)) (then (return (local.get $cli))))

                ;; Set TCP_NODELAY + query peer addr
                (local.set $st (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_SET}) (local.get $cli)
                  (i32.const 0x1100) (i32.const 4) (i64.const {NET_OPT_NODELAY}) (i64.const 10)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -83))))
                (local.set $st (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_PEER_ADDR}) (local.get $cli)
                  (i32.const 0x1300) (i32.const 28) (i64.const 0) (i64.const 11)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -84))))

                ;; Recv payload into 0x2000, echo back, shutdown WR, close client
                (local.set $st (call $do1 (i32.const {OP_NET_RECV}) (i32.const 0) (local.get $cli)
                  (i32.const 0x2000) (i32.const 64) (i64.const 0) (i64.const 12)))
                (if (i32.le_s (local.get $st) (i32.const 0)) (then (return (i32.const -85))))
                (local.set $n (local.get $st))

                (local.set $st (call $do1 (i32.const {OP_NET_SEND}) (i32.const 0) (local.get $cli)
                  (i32.const 0x2000) (local.get $n) (i64.const 0) (i64.const 13)))
                (if (i32.ne (local.get $st) (local.get $n)) (then (return (i32.const -86))))

                (local.set $st (call $do1 (i32.const {OP_NET_SHUTDOWN}) (i32.const {NET_SHUT_WR}) (local.get $cli)
                  (i32.const 0) (i32.const 0) (i64.const 0) (i64.const 14)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -87))))

                (local.set $st (call $do1 (i32.const {OP_IO_CLOSE}) (i32.const 0) (local.get $cli)
                  (i32.const 0) (i32.const 0) (i64.const 0) (i64.const 15)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -88))))

                (local.set $i (i32.add (local.get $i) (i32.const 1)))
                (br $lp)
              )
            )

            ;; 7. Cancel multishot accept (ud=500) and close listening socket
            (i32.store16 (i32.const 0x0000) (i32.const {OP_CANCEL}))
            (i32.store16 (i32.const 0x0002) (i32.const 0))
            (i32.store   (i32.const 0x0004) (i32.const 0))
            (i32.store   (i32.const 0x0008) (i32.const 0))
            (i32.store   (i32.const 0x000c) (i32.const 0))
            (i64.store   (i32.const 0x0010) (i64.const 500))
            (i64.store   (i32.const 0x0018) (i64.const 501))
            (if (i32.ne (call $ring_enter (i32.const 0x0000) (i32.const 1) (i32.const 0x0100) (i32.const 4) (i32.const 2)) (i32.const 2))
              (then (return (i32.const -9))))

            (local.set $st (call $do1 (i32.const {OP_IO_CLOSE}) (i32.const 0) (local.get $srv)
              (i32.const 0) (i32.const 0) (i64.const 0) (i64.const 16)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -10))))
            (i32.const 3)
          )
        )
        "#
    );

    let module = compile_wat(&wat);
    let mut caps = CapTable::new();
    caps.set_net_policy(NetPolicy::loopback_only());
    let ch_h = caps.insert(tx_port).unwrap();
    let mut spec = DomainSpec::new(module, "run");
    spec.args = vec![Val::I32(ch_h.raw() as i32)];
    spec.caps = caps;

    let handle = kernel.spawn(spec).unwrap();

    // Receive bound IPv4 SockAddrWire from guest domain.
    let wire = rx_port.recv_blocking().expect("receive bound addr");
    assert_eq!(wire.len(), 8);
    assert_eq!(wire[0], 1);
    let port = u16::from_le_bytes([wire[2], wire[3]]);
    assert!(port > 0);

    // Connect 3 clients sequentially and verify exact echo!
    for i in 0..3 {
        let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect tcp");
        let msg = format!("ping-{i}");
        s.write_all(msg.as_bytes()).unwrap();
        let mut reply = String::new();
        if let Err(e) = s.read_to_string(&mut reply) {
            let outcome = handle.join_timeout(Duration::from_secs(2));
            panic!("client {i} read failed: {e:?}; domain outcome = {outcome:?}");
        }
        assert_eq!(reply, msg);
    }

    let outcome = handle
        .join_timeout(Duration::from_secs(5))
        .expect("server domain finished");
    assert_eq!(outcome.result, Ok(vec![Val::I32(3)]));
}

#[test]
fn net_udp_sendto_recvfrom_and_unix_domain_socket() {
    let tmp = TempDir::new("net-udp-unix");
    let unix_path = tmp.path().join("echo.sock");
    let unix_listener = UnixListener::bind(&unix_path).expect("bind unix listener");
    let unix_thread = thread::spawn(move || {
        let (mut stream, _) = unix_listener.accept().expect("accept unix");
        let mut buf = [0u8; 32];
        let n = stream.read(&mut buf).expect("read unix");
        assert_eq!(&buf[..n], b"unix-hi");
        stream.write_all(b"unix-ok").expect("write unix");
    });

    let kernel = Kernel::new(2);
    let (tx_port, rx_port) = kernel.create_channel(4, 64);

    let udp_flags = NET_AF_INET | NET_SOCK_DGRAM;
    let unix_flags = NET_AF_UNIX | NET_SOCK_STREAM;
    let unix_bytes = unix_path.to_str().unwrap().as_bytes();
    let mut unix_wire = Vec::with_capacity(4 + unix_bytes.len());
    unix_wire.push(3u8);
    unix_wire.push(0u8);
    unix_wire.extend_from_slice(&(unix_bytes.len() as u16).to_le_bytes());
    unix_wire.extend_from_slice(unix_bytes);
    let unix_wire_lit: String = unix_wire.iter().map(|b| format!("\\{b:02x}")).collect();
    let unix_wire_len = unix_wire.len();

    let wat = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 2)

          ;; 127.0.0.1:0 SockAddrWire (8 bytes at 0x1000)
          (data (i32.const 0x1000) "\01\00\00\00\7f\00\00\01")
          ;; Unix socket wire address at 0x1100
          (data (i32.const 0x1100) "{unix_wire_lit}")
          (data (i32.const 0x1200) "unix-hi")

          ;; Accepted client queue from multishot accept (ud=500):
          ;; head at 0x0300, tail at 0x0304, client handles u32[] at 0x3000..
          (func $wait_ud (param $want_ud i64) (result i32)
            (local $tail i32)
            (local $ud i64)
            (loop $lp
              (if (i32.ne (call $ring_enter (i32.const 0) (i32.const 0) (i32.const 0x0100) (i32.const 1) (i32.const 1)) (i32.const 1))
                (then (return (i32.const -999)))
              )
              (local.set $ud (i64.load (i32.const 0x0100)))
              (if (i64.eq (local.get $ud) (local.get $want_ud))
                (then (return (i32.load (i32.const 0x0108))))
              )
              ;; Stash interleaved multishot accept (ud=500, status=RING_MORE)
              (if (i64.eq (local.get $ud) (i64.const 500))
                (then
                  (if (i32.ne (i32.load (i32.const 0x0108)) (i32.const {RING_MORE}))
                    (then (return (i32.const -82)))
                  )
                  (local.set $tail (i32.load (i32.const 0x0304)))
                  (i32.store (i32.add (i32.const 0x3000) (i32.shl (local.get $tail) (i32.const 2)))
                    (i32.load (i32.const 0x010c)))
                  (i32.store (i32.const 0x0304) (i32.add (local.get $tail) (i32.const 1)))
                  (br $lp)
                )
              )
              (return (i32.const -998))
            )
            (i32.const -997)
          )

          (func $do1 (param $op i32) (param $flags i32) (param $handle i32)
                     (param $ptr i32) (param $len i32) (param $arg i64) (param $ud i64)
                     (result i32)
            (i32.store16 (i32.const 0x0000) (local.get $op))
            (i32.store16 (i32.const 0x0002) (local.get $flags))
            (i32.store   (i32.const 0x0004) (local.get $handle))
            (i32.store   (i32.const 0x0008) (local.get $ptr))
            (i32.store   (i32.const 0x000c) (local.get $len))
            (i64.store   (i32.const 0x0010) (local.get $arg))
            (i64.store   (i32.const 0x0018) (local.get $ud))
            (drop (call $ring_enter (i32.const 0x0000) (i32.const 1) (i32.const 0x0100) (i32.const 0) (i32.const 0)))
            (call $wait_ud (local.get $ud))
          )

          (func $next_accepted (result i32)
            (local $head i32)
            (local $tail i32)
            (local $st i32)
            (local.set $head (i32.load (i32.const 0x0300)))
            (local.set $tail (i32.load (i32.const 0x0304)))
            (if (i32.lt_u (local.get $head) (local.get $tail))
              (then
                (i32.store (i32.const 0x0300) (i32.add (local.get $head) (i32.const 1)))
                (return (i32.load (i32.add (i32.const 0x3000) (i32.shl (local.get $head) (i32.const 2)))))
              )
            )
            (local.set $st (call $wait_ud (i64.const 500)))
            (if (i32.ne (local.get $st) (i32.const {RING_MORE}))
              (then (return (i32.const -82)))
            )
            (i32.load (i32.const 0x010c))
          )

          (func (export "run") (param $port_ch i32) (result i32)
            (local $udp i32)
            (local $unx i32)
            (local $st i32)
            (local $addr_len i32)
            (local $n i32)

            ;; 1. UDP socket + bind 127.0.0.1:0 + send local addr to host
            (local.set $st (call $do1 (i32.const {OP_NET_SOCKET}) (i32.const {udp_flags}) (i32.const 0)
              (i32.const 0) (i32.const 0) (i64.const 0) (i64.const 1)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -1))))
            (local.set $udp (i32.load (i32.const 0x010c)))

            (local.set $st (call $do1 (i32.const {OP_NET_BIND}) (i32.const 0) (local.get $udp)
              (i32.const 0x1000) (i32.const 8) (i64.const 0) (i64.const 2)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -2))))

            (local.set $st (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_LOCAL_ADDR}) (local.get $udp)
              (i32.const 0x1300) (i32.const 28) (i64.const 0) (i64.const 3)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -3))))

            (local.set $st (call $do1 (i32.const {OP_IPC_SEND}) (i32.const 0) (local.get $port_ch)
              (i32.const 0x1300) (i32.const 8) (i64.const 0) (i64.const 4)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -4))))

            ;; 2. UDP recvfrom (NET_MSG_ADDR): addr -> 0x2000 (cap 28), data -> 0x2100 (cap 64)
            (i32.store (i32.const 0x0200) (i32.const 0x2000))
            (i32.store (i32.const 0x0204) (i32.const 28))
            (i32.store (i32.const 0x0208) (i32.const 0x2100))
            (i32.store (i32.const 0x020c) (i32.const 64))
            (local.set $st (call $do1 (i32.const {OP_NET_RECV}) (i32.const {NET_MSG_ADDR}) (local.get $udp)
              (i32.const 0x0200) (i32.const 16) (i64.const 0) (i64.const 5)))
            (if (i32.ne (local.get $st) (i32.const 9)) (then (return (i32.const -5))))
            (local.set $n (local.get $st))
            (local.set $addr_len (i32.load (i32.const 0x010c)))
            (if (i32.ne (local.get $addr_len) (i32.const 8)) (then (return (i32.const -51))))

            ;; 3. UDP sendto peer address at 0x2000 echoing payload at 0x2100
            (i32.store (i32.const 0x0210) (i32.const 0x2000))
            (i32.store (i32.const 0x0214) (local.get $addr_len))
            (i32.store (i32.const 0x0218) (i32.const 0x2100))
            (i32.store (i32.const 0x021c) (local.get $n))
            (local.set $st (call $do1 (i32.const {OP_NET_SEND}) (i32.const {NET_MSG_ADDR}) (local.get $udp)
              (i32.const 0x0210) (i32.const 16) (i64.const 0) (i64.const 6)))
            (if (i32.ne (local.get $st) (i32.const 9)) (then (return (i32.const -6))))

            ;; 4. Unix domain socket connect + send + recv
            (local.set $st (call $do1 (i32.const {OP_NET_SOCKET}) (i32.const {unix_flags}) (i32.const 0)
              (i32.const 0) (i32.const 0) (i64.const 0) (i64.const 7)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -7))))
            (local.set $unx (i32.load (i32.const 0x010c)))

            (local.set $st (call $do1 (i32.const {OP_NET_CONNECT}) (i32.const 0) (local.get $unx)
              (i32.const 0x1100) (i32.const {unix_wire_len}) (i64.const 0) (i64.const 8)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -8))))

            (local.set $st (call $do1 (i32.const {OP_NET_SEND}) (i32.const 0) (local.get $unx)
              (i32.const 0x1200) (i32.const 7) (i64.const 0) (i64.const 9)))
            (if (i32.ne (local.get $st) (i32.const 7)) (then (return (i32.const -9))))

            (local.set $st (call $do1 (i32.const {OP_NET_RECV}) (i32.const 0) (local.get $unx)
              (i32.const 0x2200) (i32.const 32) (i64.const 0) (i64.const 10)))
            (if (i32.ne (local.get $st) (i32.const 7)) (then (return (i32.const -10))))
            ;; Check 'o' (111) and 'k' (107) in "unix-ok"
            (if (i32.ne (i32.load8_u (i32.const 0x2205)) (i32.const 111)) (then (return (i32.const -101))))
            (if (i32.ne (i32.load8_u (i32.const 0x2206)) (i32.const 107)) (then (return (i32.const -102))))

            (i32.const 1)
          )
        )
        "#
    );

    let module = compile_wat(&wat);
    let mut caps = CapTable::new();
    let mut policy = NetPolicy::loopback_only();
    policy.allow_unix = true;
    policy.allowed_unix_prefixes = vec![tmp.path().clone()];
    caps.set_net_policy(policy);
    let ch_h = caps.insert(tx_port).unwrap();
    let mut spec = DomainSpec::new(module, "run");
    spec.args = vec![Val::I32(ch_h.raw() as i32)];
    spec.caps = caps;

    let handle = kernel.spawn(spec).unwrap();

    let wire = rx_port.recv_blocking().expect("receive udp addr");
    let udp_port = u16::from_le_bytes([wire[2], wire[3]]);
    let sock = UdpSocket::bind("127.0.0.1:0").expect("bind host udp");
    sock.send_to(b"hello-udp", ("127.0.0.1", udp_port)).unwrap();
    let mut buf = [0u8; 32];
    let (n, _) = sock.recv_from(&mut buf).expect("recv udp reply");
    assert_eq!(&buf[..n], b"hello-udp");

    unix_thread.join().unwrap();
    let outcome = handle
        .join_timeout(Duration::from_secs(5))
        .expect("udp/unix domain finished");
    assert_eq!(outcome.result, Ok(vec![Val::I32(1)]));
}

#[test]
fn net_policy_default_deny_and_async_dns_resolve() {
    let sock_flags = NET_AF_INET | NET_SOCK_STREAM;
    let wat = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (data (i32.const 0x1000) "localhost")
          ;; 8.8.8.8:53 SockAddrWire (8 bytes at 0x1020)
          (data (i32.const 0x1020) "\01\00\35\00\08\08\08\08")

          (func $do1 (param $op i32) (param $flags i32) (param $handle i32)
                     (param $ptr i32) (param $len i32) (param $arg i64)
                     (result i32)
            (i32.store16 (i32.const 0x0000) (local.get $op))
            (i32.store16 (i32.const 0x0002) (local.get $flags))
            (i32.store   (i32.const 0x0004) (local.get $handle))
            (i32.store   (i32.const 0x0008) (local.get $ptr))
            (i32.store   (i32.const 0x000c) (local.get $len))
            (i64.store   (i32.const 0x0010) (local.get $arg))
            (i64.store   (i32.const 0x0018) (i64.const 1))
            (drop (call $ring_enter (i32.const 0x0000) (i32.const 1) (i32.const 0x0100) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x0108))
          )

          (func (export "check_deny") (result i32)
            ;; socket must be denied
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKET}) (i32.const {sock_flags}) (i32.const 0)
                (i32.const 0) (i32.const 0) (i64.const 0)) (i32.const {RING_EPERM}))
              (then (return (i32.const -1))))
            ;; DNS must be denied
            (i32.store (i32.const 0x0200) (i32.const 0x1000))
            (i32.store (i32.const 0x0204) (i32.const 9))
            (i32.store (i32.const 0x0208) (i32.const 0x2000))
            (i32.store (i32.const 0x020c) (i32.const 256))
            (if (i32.ne (call $do1 (i32.const {OP_DNS_RESOLVE}) (i32.const {NET_AF_INET}) (i32.const 0)
                (i32.const 0x0200) (i32.const 16) (i64.const 80)) (i32.const {RING_EPERM}))
              (then (return (i32.const -2))))
            (i32.const 1)
          )

          (func (export "check_loopback_blocks_external") (result i32)
            (local $s i32)
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKET}) (i32.const {sock_flags}) (i32.const 0)
                (i32.const 0) (i32.const 0) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -1))))
            (local.set $s (i32.load (i32.const 0x010c)))
            ;; Connecting to 8.8.8.8:53 must fail with RING_EPERM under loopback_only
            (if (i32.ne (call $do1 (i32.const {OP_NET_CONNECT}) (i32.const 0) (local.get $s)
                (i32.const 0x1020) (i32.const 8) (i64.const 0)) (i32.const {RING_EPERM}))
              (then (return (i32.const -2))))
            (i32.const 1)
          )

          (func (export "check_dns") (result i32)
            (local $st i32)
            (i32.store (i32.const 0x0200) (i32.const 0x1000))
            (i32.store (i32.const 0x0204) (i32.const 9))
            (i32.store (i32.const 0x0208) (i32.const 0x2000))
            (i32.store (i32.const 0x020c) (i32.const 256))
            (local.set $st (call $do1 (i32.const {OP_DNS_RESOLVE}) (i32.const {NET_AF_INET}) (i32.const 0)
              (i32.const 0x0200) (i32.const 16) (i64.const 443)))
            ;; Expect >= 8 bytes (at least 1 IPv4 address), port == 443, IP == 127.0.0.1
            (if (i32.lt_s (local.get $st) (i32.const 8)) (then (return (i32.const -1))))
            (if (i32.ne (i32.load8_u (i32.const 0x2000)) (i32.const 1)) (then (return (i32.const -2))))
            (if (i32.ne (i32.load16_u (i32.const 0x2002)) (i32.const 443)) (then (return (i32.const -3))))
            (if (i32.ne (i32.load8_u (i32.const 0x2004)) (i32.const 127)) (then (return (i32.const -4))))
            (if (i32.ne (i32.load8_u (i32.const 0x2007)) (i32.const 1)) (then (return (i32.const -5))))
            (i32.const 1)
          )
        )
        "#
    );

    let module = compile_wat(&wat);
    let kernel = Kernel::new(2);

    // 1. Default-deny CapTable::new().
    let out1 = kernel
        .spawn(DomainSpec::new(Arc::clone(&module), "check_deny"))
        .unwrap()
        .join();
    assert_eq!(out1.result, Ok(vec![Val::I32(1)]));

    // 2. loopback_only blocks 8.8.8.8:53.
    let mut spec2 = DomainSpec::new(Arc::clone(&module), "check_loopback_blocks_external");
    spec2.caps.set_net_policy(NetPolicy::loopback_only());
    let out2 = kernel.spawn(spec2).unwrap().join();
    assert_eq!(out2.result, Ok(vec![Val::I32(1)]));

    // 3. allow_all resolves "localhost" via async BlockingPool getaddrinfo.
    let mut spec3 = DomainSpec::new(module, "check_dns");
    spec3.caps.set_net_policy(NetPolicy::allow_all());
    let out3 = kernel.spawn(spec3).unwrap().join();
    assert_eq!(out3.result, Ok(vec![Val::I32(1)]));
}
