//! Integration tests for capability-gated async host I/O over `sho.ring_enter`
//! (`OP_FS_*`, `OP_NET_*`, `OP_DNS_*`, `OP_PROC_*`, `OP_IO_CLOSE`, `OP_RANDOM_BYTES`).

use std::fs;
use std::io::{Read as _, Write as _};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::symlink;
use std::os::unix::net::UnixListener;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

use shoken::abi::{
    FS_FSYNC_DATA, FS_OPEN_APPEND, FS_OPEN_CREATE, FS_OPEN_DIRECTORY, FS_OPEN_READ, FS_OPEN_TRUNC,
    FS_OPEN_WRITE, FS_STAT_NOFOLLOW, FS_STAT_RECORD_SIZE, FS_UNLINK_DIR, FS_WRITE_APPEND,
    FS_WRITE_NONBLOCK, MAX_IO_CHUNK_BYTES, MAX_RANDOM_BYTES, NET_ACCEPT_MULTISHOT, NET_AF_INET,
    NET_AF_INET6, NET_AF_UNIX, NET_MSG_ADDR, NET_OPT_IP_ADD_MEMBERSHIP, NET_OPT_IP_DROP_MEMBERSHIP,
    NET_OPT_IP_MULTICAST_LOOP, NET_OPT_IP_MULTICAST_TTL, NET_OPT_NODELAY, NET_OPT_REUSEADDR,
    NET_SHUT_WR, NET_SOCK_DGRAM, NET_SOCK_STREAM, NET_SOCKOPT_GET, NET_SOCKOPT_LOCAL_ADDR,
    NET_SOCKOPT_PEER_ADDR, NET_SOCKOPT_SET, OP_CANCEL, OP_DNS_RESOLVE, OP_FS_CHMOD, OP_FS_FSYNC,
    OP_FS_MKDIR, OP_FS_OPENAT, OP_FS_READ, OP_FS_READDIR, OP_FS_RENAME, OP_FS_STAT, OP_FS_UNLINK,
    OP_FS_WRITE, OP_IO_CLOSE, OP_IPC_SEND, OP_NET_ACCEPT, OP_NET_BIND, OP_NET_CONNECT,
    OP_NET_LISTEN, OP_NET_RECV, OP_NET_SEND, OP_NET_SHUTDOWN, OP_NET_SOCKET, OP_NET_SOCKOPT,
    OP_PROC_INFO, OP_PROC_KILL, OP_PROC_SPAWN, OP_PROC_WAIT, OP_RANDOM_BYTES, OP_TIMEOUT,
    PROC_INFO_ARGV, PROC_INFO_CWD, PROC_INFO_ENV, PROC_INFO_STDIO, PROC_SPAWN_INHERIT_STDIN,
    PROC_SPAWN_INHERIT_STDOUT, PROC_SPAWN_IPC_CHANNEL, PROC_SPAWN_PIPE_STDIN,
    PROC_SPAWN_PIPE_STDOUT, RING_EBUFFER_TOO_SMALL, RING_ECANCELED, RING_EINVAL, RING_EIO,
    RING_ELIMIT, RING_ENOENT, RING_EPERM, RING_MORE, RING_OK,
};
use shoken::{CapTable, DomainSpec, Engine, Kernel, NetPolicy, ProcPolicy, Rights, Val};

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
            ;; 20 header bytes (d_type, pad, name_len, ino, d_off) + 9 bytes ("moved.txt") == 29 bytes
            (if (i32.ne (local.get $st) (i32.const 29)) (then (return (i32.const -15))))
            (if (i32.ne (i32.load (i32.const 0x010c)) (i32.const 1)) (then (return (i32.const -151))))
            (if (i32.ne (i32.load16_u (i32.const 0x3002)) (i32.const 9)) (then (return (i32.const -152))))
            ;; first char 'm' (109) at offset 20 (0x3014)
            (if (i32.ne (i32.load8_u (i32.const 0x3014)) (i32.const 109)) (then (return (i32.const -153))))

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
    // SAFETY: `fds[1]` is the fresh write end returned by `pipe2`.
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
            ;; For zero-copy guest-DMA OP_FS_READ, OP_CANCEL completes first (ud=300 RING_OK)
            ;; and ud=100 RING_ECANCELED is delivered strictly after the kernel io_uring CQE is reaped.
            (if (i64.ne (i64.load (i32.const 0x0100)) (i64.const 300)) (then (return (i32.const -4))))
            (if (i32.ne (i32.load (i32.const 0x0108)) (i32.const {RING_OK})) (then (return (i32.const -5))))
            (if (i64.ne (i64.load (i32.const 0x0110)) (i64.const 100)) (then (return (i32.const -6))))
            (if (i32.ne (i32.load (i32.const 0x0118)) (i32.const {RING_ECANCELED})) (then (return (i32.const -7))))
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

#[test]
fn proc_info_stdio_and_default_deny_random_bytes() {
    let over_rand = MAX_RANDOM_BYTES + 1;
    let wat = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 3)
          (data (i32.const 0x1000) "from-guest")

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

          (func (export "check_default_deny") (result i32)
            ;; OP_RANDOM_BYTES must be denied by default
            (if (i32.ne (call $do1 (i32.const {OP_RANDOM_BYTES}) (i32.const 0) (i32.const 0)
                (i32.const 0x2000) (i32.const 32) (i64.const 0)) (i32.const {RING_EPERM}))
              (then (return (i32.const -1))))
            ;; argv/env/cwd must be denied by default
            (if (i32.ne (call $do1 (i32.const {OP_PROC_INFO}) (i32.const {PROC_INFO_ARGV}) (i32.const 0)
                (i32.const 0x2000) (i32.const 64) (i64.const 0)) (i32.const {RING_EPERM}))
              (then (return (i32.const -2))))
            (if (i32.ne (call $do1 (i32.const {OP_PROC_INFO}) (i32.const {PROC_INFO_ENV}) (i32.const 0)
                (i32.const 0x2000) (i32.const 64) (i64.const 0)) (i32.const {RING_EPERM}))
              (then (return (i32.const -3))))
            (if (i32.ne (call $do1 (i32.const {OP_PROC_INFO}) (i32.const {PROC_INFO_CWD}) (i32.const 0)
                (i32.const 0x2000) (i32.const 64) (i64.const 0)) (i32.const {RING_EPERM}))
              (then (return (i32.const -4))))
            ;; stdio returns [0, 0, 0]
            (if (i32.ne (call $do1 (i32.const {OP_PROC_INFO}) (i32.const {PROC_INFO_STDIO}) (i32.const 0)
                (i32.const 0x2000) (i32.const 12) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -5))))
            (if (i32.or (i32.load (i32.const 0x2000))
                        (i32.or (i32.load (i32.const 0x2004)) (i32.load (i32.const 0x2008))))
              (then (return (i32.const -51))))
            (i32.const 1)
          )

          (func (export "check_granted") (result i32)
            (local $st i32)
            (local $stdin_h i32)
            (local $stdout_h i32)
            (local $i i32)
            (local $or_acc i32)

            ;; 1. OP_RANDOM_BYTES 4096 bytes succeeds and is non-zero
            (local.set $st (call $do1 (i32.const {OP_RANDOM_BYTES}) (i32.const 0) (i32.const 0)
              (i32.const 0x10000) (i32.const 4096) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -1))))
            (if (i32.ne (i32.load (i32.const 0x010c)) (i32.const 4096)) (then (return (i32.const -11))))
            (local.set $i (i32.const 0))
            (block $rdone
              (loop $rlp
                (br_if $rdone (i32.ge_u (local.get $i) (i32.const 4096)))
                (local.set $or_acc (i32.or (local.get $or_acc)
                  (i32.load8_u (i32.add (i32.const 0x10000) (local.get $i)))))
                (local.set $i (i32.add (local.get $i) (i32.const 1)))
                (br $rlp)
              )
            )
            (if (i32.eqz (local.get $or_acc)) (then (return (i32.const -12))))

            ;; > MAX_RANDOM_BYTES returns RING_EINVAL
            (if (i32.ne (call $do1 (i32.const {OP_RANDOM_BYTES}) (i32.const 0) (i32.const 0)
                (i32.const 0x10000) (i32.const {over_rand}) (i64.const 0)) (i32.const {RING_EINVAL}))
              (then (return (i32.const -13))))

            ;; 2. argv = ["shojs", "app.js"] -> "shojs\0app.js\0" (13 bytes, aux=2)
            (local.set $st (call $do1 (i32.const {OP_PROC_INFO}) (i32.const {PROC_INFO_ARGV}) (i32.const 0)
              (i32.const 0x2000) (i32.const 64) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const 13)) (then (return (i32.const -2))))
            (if (i32.ne (i32.load (i32.const 0x010c)) (i32.const 2)) (then (return (i32.const -21))))

            ;; 3. env = [("A", "1")] -> "A=1\0" (4 bytes, aux=1)
            (local.set $st (call $do1 (i32.const {OP_PROC_INFO}) (i32.const {PROC_INFO_ENV}) (i32.const 0)
              (i32.const 0x2100) (i32.const 64) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const 4)) (then (return (i32.const -3))))
            (if (i32.ne (i32.load (i32.const 0x010c)) (i32.const 1)) (then (return (i32.const -31))))

            ;; 4. cwd = "/app" (4 bytes)
            (local.set $st (call $do1 (i32.const {OP_PROC_INFO}) (i32.const {PROC_INFO_CWD}) (i32.const 0)
              (i32.const 0x2200) (i32.const 64) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const 4)) (then (return (i32.const -4))))

            ;; 5. stdio pipes: read "to-guest" from stdin, write "from-guest" to stdout
            (local.set $st (call $do1 (i32.const {OP_PROC_INFO}) (i32.const {PROC_INFO_STDIO}) (i32.const 0)
              (i32.const 0x2300) (i32.const 12) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -5))))
            (local.set $stdin_h (i32.load (i32.const 0x2300)))
            (local.set $stdout_h (i32.load (i32.const 0x2304)))

            (local.set $st (call $do1 (i32.const {OP_FS_READ}) (i32.const 0) (local.get $stdin_h)
              (i32.const 0x2400) (i32.const 32) (i64.const -1)))
            (if (i32.ne (local.get $st) (i32.const 8)) (then (return (i32.const -6))))

            (local.set $st (call $do1 (i32.const {OP_FS_WRITE}) (i32.const 0) (local.get $stdout_h)
              (i32.const 0x1000) (i32.const 10) (i64.const -1)))
            (if (i32.ne (local.get $st) (i32.const 10)) (then (return (i32.const -7))))
            (i32.const 1)
          )
        )
        "#
    );

    let module = compile_wat(&wat);
    let kernel = Kernel::new(2);

    // 1. Default-deny check.
    let out1 = kernel
        .spawn(DomainSpec::new(Arc::clone(&module), "check_default_deny"))
        .unwrap()
        .join();
    assert_eq!(out1.result, Ok(vec![Val::I32(1)]));

    // 2. Opt-in capabilities + pipe-backed stdin/stdout.
    let mut in_fds = [0i32; 2];
    let mut out_fds = [0i32; 2];
    // SAFETY: Valid 2-element fd arrays for `pipe2`.
    assert_eq!(
        // SAFETY: `in_fds` is a valid 2-element `i32` array writable by `pipe2`.
        unsafe { libc::pipe2(in_fds.as_mut_ptr(), libc::O_CLOEXEC) },
        0
    );
    assert_eq!(
        // SAFETY: `out_fds` is a valid 2-element `i32` array writable by `pipe2`.
        unsafe { libc::pipe2(out_fds.as_mut_ptr(), libc::O_CLOEXEC) },
        0
    );
    // SAFETY: Kernel returned fresh valid pipe fds.
    let (in_r, in_w) = unsafe {
        (
            OwnedFd::from_raw_fd(in_fds[0]),
            OwnedFd::from_raw_fd(in_fds[1]),
        )
    };
    // SAFETY: `out_fds` holds two fresh pipe descriptors returned by `pipe2`.
    let (out_r, out_w) = unsafe {
        (
            OwnedFd::from_raw_fd(out_fds[0]),
            OwnedFd::from_raw_fd(out_fds[1]),
        )
    };

    // Pre-write "to-guest" into stdin pipe.
    let msg = b"to-guest";
    assert_eq!(
        // SAFETY: `in_w` is an open pipe fd and `msg` is a valid readable slice.
        unsafe { libc::write(in_w.as_raw_fd(), msg.as_ptr().cast(), msg.len()) },
        8
    );
    drop(in_w);

    let mut caps = CapTable::new();
    caps.set_allow_random(true);
    caps.set_argv(vec!["shojs".into(), "app.js".into()]);
    caps.set_env(vec![("A".into(), "1".into())]);
    caps.set_cwd("/app");
    caps.set_stdin_owned(in_r).unwrap();
    caps.set_stdout_owned(out_w).unwrap();

    let mut spec2 = DomainSpec::new(module, "check_granted");
    spec2.caps = caps;
    let out2 = kernel.spawn(spec2).unwrap().join();
    assert_eq!(out2.result, Ok(vec![Val::I32(1)]));

    let mut got = [0u8; 32];
    // SAFETY: `out_r` is an open pipe fd and `got` is a valid writable 32-byte buffer.
    let n = unsafe { libc::read(out_r.as_raw_fd(), got.as_mut_ptr().cast(), got.len()) };
    assert_eq!(n, 10);
    assert_eq!(&got[..10], b"from-guest");
}

#[test]
fn proc_spawn_pipes_async_pidfd_wait_and_kill() {
    let pipe_flags = PROC_SPAWN_PIPE_STDIN | PROC_SPAWN_PIPE_STDOUT;
    let wat = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 2)
          (data (i32.const 0x1000) "/bin/cat")
          (data (i32.const 0x1020) "/bin/sleep")
          (data (i32.const 0x1040) "30")
          (data (i32.const 0x1050) "/bin/sh")
          (data (i32.const 0x1060) "hello child!")

          (func $do1 (param $op i32) (param $flags i32) (param $handle i32)
                     (param $ptr i32) (param $len i32) (param $arg i64)
                     (result i32)
            (i32.store16 (i32.const 0x0000) (local.get $op))
            (i32.store16 (i32.const 0x0002) (local.get $flags))
            (i32.store   (i32.const 0x0004) (local.get $handle))
            (i32.store   (i32.const 0x0008) (local.get $ptr))
            (i32.store   (i32.const 0x000c) (local.get $len))
            (i64.store   (i32.const 0x0010) (local.get $arg))
            (i64.store   (i32.const 0x0018) (i64.const 7))
            (drop (call $ring_enter (i32.const 0x0000) (i32.const 1) (i32.const 0x0100) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x0108))
          )

          (func (export "run") (result i32)
            (local $st i32)
            (local $proc_h i32)
            (local $in_h i32)
            (local $out_h i32)

            ;; 1. Spawning disallowed /bin/sh -> RING_EPERM
            (i32.store (i32.const 0x0200) (i32.const 0x1050)) ;; prog_ptr = "/bin/sh"
            (i32.store (i32.const 0x0204) (i32.const 7))
            (i32.store (i32.const 0x0208) (i32.const 0))
            (i32.store (i32.const 0x020c) (i32.const 0))
            (i32.store (i32.const 0x0210) (i32.const 0))
            (i32.store (i32.const 0x0214) (i32.const 0))
            (i32.store (i32.const 0x0218) (i32.const 0))
            (i32.store (i32.const 0x021c) (i32.const 0))
            (i32.store (i32.const 0x0220) (i32.const 0x2000))
            (i32.store (i32.const 0x0224) (i32.const 20))
            (if (i32.ne (call $do1 (i32.const {OP_PROC_SPAWN}) (i32.const 0) (i32.const 0)
                (i32.const 0x0200) (i32.const 40) (i64.const 0)) (i32.const {RING_EPERM}))
              (then (return (i32.const -1))))

            ;; 2. Spawn /bin/cat with stdin + stdout pipes
            (i32.store (i32.const 0x0200) (i32.const 0x1000)) ;; "/bin/cat"
            (i32.store (i32.const 0x0204) (i32.const 8))
            (local.set $st (call $do1 (i32.const {OP_PROC_SPAWN}) (i32.const {pipe_flags}) (i32.const 0)
              (i32.const 0x0200) (i32.const 40) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -2))))
            (local.set $proc_h (i32.load (i32.const 0x2000)))
            (local.set $in_h (i32.load (i32.const 0x2008)))
            (local.set $out_h (i32.load (i32.const 0x200c)))

            ;; Write "hello child!" to child stdin, close stdin to send EOF
            (local.set $st (call $do1 (i32.const {OP_FS_WRITE}) (i32.const 0) (local.get $in_h)
              (i32.const 0x1060) (i32.const 12) (i64.const -1)))
            (if (i32.ne (local.get $st) (i32.const 12)) (then (return (i32.const -3))))

            (local.set $st (call $do1 (i32.const {OP_IO_CLOSE}) (i32.const 0) (local.get $in_h)
              (i32.const 0) (i32.const 0) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -4))))

            ;; Read echoed 12 bytes from child stdout
            (local.set $st (call $do1 (i32.const {OP_FS_READ}) (i32.const 0) (local.get $out_h)
              (i32.const 0x2100) (i32.const 32) (i64.const -1)))
            (if (i32.ne (local.get $st) (i32.const 12)) (then (return (i32.const -5))))
            ;; Check 'h' (104) and '!' (33)
            (if (i32.ne (i32.load8_u (i32.const 0x2100)) (i32.const 104)) (then (return (i32.const -51))))
            (if (i32.ne (i32.load8_u (i32.const 0x210b)) (i32.const 33)) (then (return (i32.const -52))))

            ;; Async pidfd wait -> exit status 0
            (local.set $st (call $do1 (i32.const {OP_PROC_WAIT}) (i32.const 0) (local.get $proc_h)
              (i32.const 0) (i32.const 0) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -6))))
            (if (i32.ne (i32.load (i32.const 0x010c)) (i32.const 0)) (then (return (i32.const -61))))

            (drop (call $do1 (i32.const {OP_IO_CLOSE}) (i32.const 0) (local.get $out_h)
              (i32.const 0) (i32.const 0) (i64.const 0)))
            (drop (call $do1 (i32.const {OP_IO_CLOSE}) (i32.const 0) (local.get $proc_h)
              (i32.const 0) (i32.const 0) (i64.const 0)))

            ;; 3. Spawn `/bin/sleep 30`, kill with SIGKILL (9), async wait -> wait_status == 9
            (i32.store (i32.const 0x0200) (i32.const 0x1020)) ;; "/bin/sleep"
            (i32.store (i32.const 0x0204) (i32.const 10))
            (i32.store (i32.const 0x0208) (i32.const 0x1040)) ;; "30"
            (i32.store (i32.const 0x020c) (i32.const 2))
            (local.set $st (call $do1 (i32.const {OP_PROC_SPAWN}) (i32.const 0) (i32.const 0)
              (i32.const 0x0200) (i32.const 40) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -7))))
            (local.set $proc_h (i32.load (i32.const 0x2000)))

            (local.set $st (call $do1 (i32.const {OP_PROC_KILL}) (i32.const 0) (local.get $proc_h)
              (i32.const 0) (i32.const 0) (i64.const 9)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -8))))

            (local.set $st (call $do1 (i32.const {OP_PROC_WAIT}) (i32.const 0) (local.get $proc_h)
              (i32.const 0) (i32.const 0) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -9))))
            (if (i32.ne (i32.load (i32.const 0x010c)) (i32.const 9)) (then (return (i32.const -91))))

            (i32.const 1)
          )
        )
        "#
    );

    let module = compile_wat(&wat);
    let kernel = Kernel::new(2);
    let mut caps = CapTable::new();
    caps.set_proc_policy(ProcPolicy {
        allow_spawn: true,
        allowed_programs: vec![PathBuf::from("/bin/cat"), PathBuf::from("/bin/sleep")],
        max_children: 4,
        ..ProcPolicy::default()
    });
    let mut spec = DomainSpec::new(module, "run");
    spec.caps = caps;

    let outcome = kernel
        .spawn(spec)
        .unwrap()
        .join_timeout(Duration::from_secs(5))
        .expect("proc spawn/wait/kill domain finished");
    assert_eq!(outcome.result, Ok(vec![Val::I32(1)]));
}

#[test]
fn host_io_security_hardening_regressions() {
    let tmp = TempDir::new("hardening");
    fs::write(tmp.path().join("ok.txt"), b"inside-jail").unwrap();
    fs::create_dir(tmp.path().join("sub")).unwrap();
    // Intra-jail relative symlink pointing back to root `ok.txt`.
    symlink("../ok.txt", tmp.path().join("sub").join("link")).unwrap();
    // Escaping symlink pointing outside the root directory.
    symlink("/etc/hosts", tmp.path().join("escape")).unwrap();

    let tcp4 = NET_AF_INET | NET_SOCK_STREAM;
    let tcp6 = NET_AF_INET6 | NET_SOCK_STREAM;
    let exdev = libc::EXDEV;

    let wat = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 2)
          (data (i32.const 0x1000) "sub/link")
          (data (i32.const 0x1010) "escape")
          (data (i32.const 0x1020) "trailing///")
          (data (i32.const 0x1040) "localhost")
          (data (i32.const 0x1060) "/bin/sleep")
          (data (i32.const 0x1070) "30")
          ;; 0.0.0.0:0 IPv4 SockAddrWire (8 bytes at 0x1100)
          (data (i32.const 0x1100) "\01\00\00\00\00\00\00\00")
          ;; 127.0.0.1:0 IPv4 SockAddrWire (8 bytes at 0x1110)
          (data (i32.const 0x1110) "\01\00\00\00\7f\00\00\01")
          ;; [::ffff:8.8.8.8]:53 IPv6 SockAddrWire (28 bytes at 0x1120)
          (data (i32.const 0x1120) "\02\00\35\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\ff\ff\08\08\08\08\00\00\00\00")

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

          (func (export "run") (param $dir i32) (result i32)
            (local $st i32)
            (local $s4 i32)
            (local $s6 i32)
            (local $p1 i32)
            (local $p2 i32)

            ;; 1. Intra-jail symlink `sub/link -> ../ok.txt` succeeds on OP_FS_STAT (size == 11)
            (i32.store (i32.const 0x0200) (i32.const 0x1000))
            (i32.store (i32.const 0x0204) (i32.const 8))
            (i32.store (i32.const 0x0208) (i32.const 0x2000))
            (i32.store (i32.const 0x020c) (i32.const {FS_STAT_RECORD_SIZE}))
            (local.set $st (call $do1 (i32.const {OP_FS_STAT}) (i32.const 0) (local.get $dir)
              (i32.const 0x0200) (i32.const 16) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -1))))
            (if (i64.ne (i64.load (i32.const 0x2000)) (i64.const 11)) (then (return (i32.const -11))))

            ;; 2. Escaping symlink `escape -> /etc/hosts` still fails with RING_EPERM + EXDEV
            (i32.store (i32.const 0x0200) (i32.const 0x1010))
            (i32.store (i32.const 0x0204) (i32.const 6))
            (local.set $st (call $do1 (i32.const {OP_FS_STAT}) (i32.const 0) (local.get $dir)
              (i32.const 0x0200) (i32.const 16) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_EPERM})) (then (return (i32.const -2))))
            (if (i32.ne (i32.load (i32.const 0x010c)) (i32.const {exdev})) (then (return (i32.const -21))))

            ;; 3. Trailing slashes on mkdir / unlink_dir work cleanly
            (if (i32.ne (call $do1 (i32.const {OP_FS_MKDIR}) (i32.const 0) (local.get $dir)
                (i32.const 0x1020) (i32.const 11) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -3))))
            (if (i32.ne (call $do1 (i32.const {OP_FS_UNLINK}) (i32.const {FS_UNLINK_DIR}) (local.get $dir)
                (i32.const 0x1020) (i32.const 11) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -31))))

            ;; 4. Upper-bit truncation rejected on OP_FS_RENAME (arg > u32::MAX) and OP_DNS_RESOLVE (arg > u16::MAX)
            (i32.store (i32.const 0x0200) (i32.const 0x1000))
            (i32.store (i32.const 0x0204) (i32.const 8))
            (i32.store (i32.const 0x0208) (i32.const 0x1010))
            (i32.store (i32.const 0x020c) (i32.const 6))
            (if (i32.ne (call $do1 (i32.const {OP_FS_RENAME}) (i32.const 0) (local.get $dir)
                (i32.const 0x0200) (i32.const 16) (i64.const 0x100000001)) (i32.const {RING_EINVAL}))
              (then (return (i32.const -4))))

            (i32.store (i32.const 0x0200) (i32.const 0x1040))
            (i32.store (i32.const 0x0204) (i32.const 9))
            (i32.store (i32.const 0x0208) (i32.const 0x2100))
            (i32.store (i32.const 0x020c) (i32.const 64))
            (if (i32.ne (call $do1 (i32.const {OP_DNS_RESOLVE}) (i32.const {NET_AF_INET}) (i32.const 0)
                (i32.const 0x0200) (i32.const 16) (i64.const 70000)) (i32.const {RING_EINVAL}))
              (then (return (i32.const -41))))

            ;; 5. Disallowed IPPROTO_ICMP (1) on OP_NET_SOCKET -> RING_EINVAL
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKET}) (i32.const {tcp4}) (i32.const 0)
                (i32.const 0) (i32.const 0) (i64.const 1)) (i32.const {RING_EINVAL}))
              (then (return (i32.const -5))))

            ;; 6. Unbound OP_NET_LISTEN -> RING_EPERM; bind 0.0.0.0 -> RING_EPERM; bind 127.0.0.1 + listen -> RING_OK
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKET}) (i32.const {tcp4}) (i32.const 0)
                (i32.const 0) (i32.const 0) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -6))))
            (local.set $s4 (i32.load (i32.const 0x010c)))
            (if (i32.ne (call $do1 (i32.const {OP_NET_LISTEN}) (i32.const 0) (local.get $s4)
                (i32.const 0) (i32.const 0) (i64.const 8)) (i32.const {RING_EPERM}))
              (then (return (i32.const -61))))
            (if (i32.ne (call $do1 (i32.const {OP_NET_BIND}) (i32.const 0) (local.get $s4)
                (i32.const 0x1100) (i32.const 8) (i64.const 0)) (i32.const {RING_EPERM}))
              (then (return (i32.const -62))))
            (if (i32.ne (call $do1 (i32.const {OP_NET_BIND}) (i32.const 0) (local.get $s4)
                (i32.const 0x1110) (i32.const 8) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -63))))
            (if (i32.ne (call $do1 (i32.const {OP_NET_LISTEN}) (i32.const 0) (local.get $s4)
                (i32.const 0) (i32.const 0) (i64.const 8)) (i32.const {RING_OK}))
              (then (return (i32.const -64))))

            ;; 7. IPv4-mapped IPv6 [::ffff:8.8.8.8]:53 connect blocked under loopback_only
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKET}) (i32.const {tcp6}) (i32.const 0)
                (i32.const 0) (i32.const 0) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -7))))
            (local.set $s6 (i32.load (i32.const 0x010c)))
            (if (i32.ne (call $do1 (i32.const {OP_NET_CONNECT}) (i32.const 0) (local.get $s6)
                (i32.const 0x1120) (i32.const 28) (i64.const 0)) (i32.const {RING_EPERM}))
              (then (return (i32.const -71))))

            ;; 8. Closing an active Process handle via OP_IO_CLOSE kills + reaps it so max_children=1 allows respawning
            (i32.store (i32.const 0x0200) (i32.const 0x1060))
            (i32.store (i32.const 0x0204) (i32.const 10))
            (i32.store (i32.const 0x0208) (i32.const 0x1070))
            (i32.store (i32.const 0x020c) (i32.const 2))
            (i32.store (i32.const 0x0210) (i32.const 0))
            (i32.store (i32.const 0x0214) (i32.const 0))
            (i32.store (i32.const 0x0218) (i32.const 0))
            (i32.store (i32.const 0x021c) (i32.const 0))
            (i32.store (i32.const 0x0220) (i32.const 0x2200))
            (i32.store (i32.const 0x0224) (i32.const 20))
            (if (i32.ne (call $do1 (i32.const {OP_PROC_SPAWN}) (i32.const 0) (i32.const 0)
                (i32.const 0x0200) (i32.const 40) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -8))))
            (local.set $p1 (i32.load (i32.const 0x2200)))
            (if (i32.ne (call $do1 (i32.const {OP_IO_CLOSE}) (i32.const 0) (local.get $p1)
                (i32.const 0) (i32.const 0) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -81))))
            ;; Spawning a 2nd child succeeds because $p1 was reaped & freed from max_children=1;
            ;; leaving $p2 open tests that domain teardown kills & reaps it cleanly too.
            (if (i32.ne (call $do1 (i32.const {OP_PROC_SPAWN}) (i32.const 0) (i32.const 0)
                (i32.const 0x0200) (i32.const 40) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -82))))
            (local.set $p2 (i32.load (i32.const 0x2200)))
            (if (i32.eqz (local.get $p2)) (then (return (i32.const -83))))

            (i32.const 1)
          )
        )
        "#
    );

    let module = compile_wat(&wat);
    let kernel = Kernel::new(2);
    let mut caps = CapTable::new();
    let dir_h = caps
        .insert_dir(tmp.path(), Rights::FS_ALL)
        .unwrap()
        .unwrap();
    let mut net = NetPolicy::loopback_only();
    net.allow_dns = true;
    caps.set_net_policy(net);
    caps.set_proc_policy(ProcPolicy {
        allow_spawn: true,
        allowed_programs: vec![PathBuf::from("/bin/sleep")],
        max_children: 1,
        ..ProcPolicy::default()
    });
    let mut spec = DomainSpec::new(module, "run");
    spec.args = vec![Val::I32(dir_h.raw() as i32)];
    spec.caps = caps;

    let outcome = kernel
        .spawn(spec)
        .unwrap()
        .join_timeout(Duration::from_secs(5))
        .expect("hardening regressions domain finished");
    assert_eq!(outcome.result, Ok(vec![Val::I32(1)]));
}

#[test]
fn op_io_close_cancels_inflight_socket_recv_and_sends_fin() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind tcp listener");
    let port = listener.local_addr().unwrap().port();
    let port_lo = port & 0xff;
    let port_hi = (port >> 8) & 0xff;

    let peer_thread = thread::spawn(move || {
        for _ in 0..4 {
            let (mut stream, _) = listener.accept().expect("accept client");
            stream
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            let mut buf = [0u8; 16];
            // Must promptly observe FIN (0 bytes) when guest calls OP_IO_CLOSE with pending recv!
            let n = stream.read(&mut buf).expect("peer read fin");
            assert_eq!(n, 0, "expected FIN after guest OP_IO_CLOSE");
        }
    });

    let tcp4 = NET_AF_INET | NET_SOCK_STREAM;
    let wat = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 2)
          ;; 127.0.0.1:port SockAddrWire at 0x1000
          (data (i32.const 0x1000) "\01\00\{port_lo:02x}\{port_hi:02x}\7f\00\00\01")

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
            (drop (call $ring_enter (i32.const 0x0000) (i32.const 1) (i32.const 0x0100) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x0108))
          )

          (func (export "run") (result i32)
            (local $iter i32)
            (local $sock i32)
            (local $n i32)
            (local $got_cancel i32)
            (local $got_close i32)
            (local $ud i64)
            (local $st i32)

            ;; Repeat 4x with max_open_fds=2 to verify close cancels recv AND frees fd quota
            (block $done
              (loop $lp
                (br_if $done (i32.ge_u (local.get $iter) (i32.const 4)))
                (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKET}) (i32.const {tcp4}) (i32.const 0)
                    (i32.const 0) (i32.const 0) (i64.const 0) (i64.const 1)) (i32.const {RING_OK}))
                  (then (return (i32.const -1))))
                (local.set $sock (i32.load (i32.const 0x010c)))

                (if (i32.ne (call $do1 (i32.const {OP_NET_CONNECT}) (i32.const 0) (local.get $sock)
                    (i32.const 0x1000) (i32.const 8) (i64.const 0) (i64.const 2)) (i32.const {RING_OK}))
                  (then (return (i32.const -2))))

                ;; Submit pending OP_NET_RECV (ud=100) without blocking (min_complete=0)
                (i32.store16 (i32.const 0x0000) (i32.const {OP_NET_RECV}))
                (i32.store16 (i32.const 0x0002) (i32.const 0))
                (i32.store   (i32.const 0x0004) (local.get $sock))
                (i32.store   (i32.const 0x0008) (i32.const 0x2000))
                (i32.store   (i32.const 0x000c) (i32.const 64))
                (i64.store   (i32.const 0x0010) (i64.const 0))
                (i64.store   (i32.const 0x0018) (i64.const 100))
                (drop (call $ring_enter (i32.const 0x0000) (i32.const 1) (i32.const 0x0100) (i32.const 0) (i32.const 0)))

                ;; Now call OP_IO_CLOSE (ud=101) while recv is in flight; reap both CQEs!
                (i32.store16 (i32.const 0x0000) (i32.const {OP_IO_CLOSE}))
                (i32.store16 (i32.const 0x0002) (i32.const 0))
                (i32.store   (i32.const 0x0004) (local.get $sock))
                (i32.store   (i32.const 0x0008) (i32.const 0))
                (i32.store   (i32.const 0x000c) (i32.const 0))
                (i64.store   (i32.const 0x0010) (i64.const 0))
                (i64.store   (i32.const 0x0018) (i64.const 101))
                (local.set $n (call $ring_enter (i32.const 0x0000) (i32.const 1) (i32.const 0x0100) (i32.const 2) (i32.const 2)))
                (if (i32.ne (local.get $n) (i32.const 2)) (then (return (i32.const -3))))

                (local.set $got_cancel (i32.const 0))
                (local.set $got_close (i32.const 0))
                ;; Inspect CQE 0
                (local.set $ud (i64.load (i32.const 0x0100)))
                (local.set $st (i32.load (i32.const 0x0108)))
                (if (i64.eq (local.get $ud) (i64.const 100))
                  (then (if (i32.eq (local.get $st) (i32.const {RING_ECANCELED})) (then (local.set $got_cancel (i32.const 1))))))
                (if (i64.eq (local.get $ud) (i64.const 101))
                  (then (if (i32.eq (local.get $st) (i32.const {RING_OK})) (then (local.set $got_close (i32.const 1))))))
                ;; Inspect CQE 1
                (local.set $ud (i64.load (i32.const 0x0110)))
                (local.set $st (i32.load (i32.const 0x0118)))
                (if (i64.eq (local.get $ud) (i64.const 100))
                  (then (if (i32.eq (local.get $st) (i32.const {RING_ECANCELED})) (then (local.set $got_cancel (i32.const 1))))))
                (if (i64.eq (local.get $ud) (i64.const 101))
                  (then (if (i32.eq (local.get $st) (i32.const {RING_OK})) (then (local.set $got_close (i32.const 1))))))
                (if (i32.eqz (i32.and (local.get $got_cancel) (local.get $got_close)))
                  (then (return (i32.const -4))))

                ;; Brief 5ms yield so worker reaps async cancel CQE and drops last Arc<TrackedFd>
                (drop (call $do1 (i32.const {OP_TIMEOUT}) (i32.const 0) (i32.const 0)
                  (i32.const 0) (i32.const 0) (i64.const 5000000) (i64.const 102)))

                (local.set $iter (i32.add (local.get $iter) (i32.const 1)))
                (br $lp)
              )
            )
            (i32.const 1)
          )
        )
        "#
    );

    let module = compile_wat(&wat);
    let kernel = Kernel::new(2);
    let mut caps = CapTable::new();
    caps.set_max_open_fds(2);
    caps.set_net_policy(NetPolicy::loopback_only());
    let mut spec = DomainSpec::new(module, "run");
    spec.caps = caps;

    let outcome = kernel
        .spawn(spec)
        .unwrap()
        .join_timeout(Duration::from_secs(5))
        .expect("op_io_close cancel domain finished");
    assert_eq!(outcome.result, Ok(vec![Val::I32(1)]));
    peer_thread.join().unwrap();
}

#[test]
fn host_io_edge_case_regressions() {
    let tmp = TempDir::new("ext-review");
    let readdir_dir = tmp.path().join("rd");
    fs::create_dir(&readdir_dir).unwrap();
    for i in 0..6 {
        fs::write(readdir_dir.join(format!("f{i}.txt")), b"x").unwrap();
    }
    let unix_dir = tmp.path().join("ux");
    fs::create_dir(&unix_dir).unwrap();
    let outside_sock = tmp.path().join("outside.sock");
    let _outside_listener = UnixListener::bind(&outside_sock).unwrap();
    let evil_link = unix_dir.join("evil.sock");
    symlink(&outside_sock, &evil_link).unwrap();
    let evil_link_str = evil_link.to_string_lossy().to_string();
    let evil_link_len = evil_link_str.len();
    let evil_wire_len = 4 + evil_link_len;
    let evil_len_lo = evil_link_len & 0xff;
    let evil_len_hi = (evil_link_len >> 8) & 0xff;

    let udp_sink = UdpSocket::bind("127.0.0.1:0").unwrap();
    let udp_port = udp_sink.local_addr().unwrap().port();
    let udp_lo = udp_port & 0xff;
    let udp_hi = (udp_port >> 8) & 0xff;

    let idle_tcp = TcpListener::bind("127.0.0.1:0").unwrap();
    let idle_port = idle_tcp.local_addr().unwrap().port();
    let idle_lo = idle_port & 0xff;
    let idle_hi = (idle_port >> 8) & 0xff;
    let _idle_accept = thread::spawn(move || {
        let _conn = idle_tcp.accept().ok();
        thread::sleep(Duration::from_secs(2));
    });

    let tcp4 = NET_AF_INET | NET_SOCK_STREAM;
    let udp4 = NET_AF_INET | NET_SOCK_DGRAM;
    let unix_stream = NET_AF_UNIX | NET_SOCK_STREAM;
    let open_trunc_only = FS_OPEN_READ | FS_OPEN_TRUNC;
    let open_append_only = FS_OPEN_READ | FS_OPEN_APPEND;
    let chunk_1m = MAX_IO_CHUNK_BYTES;

    let wat = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          ;; 24 pages (1.5 MiB) so a 1 MiB recv range is valid in linear memory
          (memory (export "memory") 24)
          (data (i32.const 0x1000) "rd/f0.txt")
          (data (i32.const 0x1020) "rd")
          ;; 127.0.0.1:udp_port at 0x1040
          (data (i32.const 0x1040) "\01\00\{udp_lo:02x}\{udp_hi:02x}\7f\00\00\01")
          ;; 127.0.0.1:idle_port at 0x1050
          (data (i32.const 0x1050) "\01\00\{idle_lo:02x}\{idle_hi:02x}\7f\00\00\01")
          (data (i32.const 0x1060) "ping")
          ;; Unix symlink wire at 0x1100
          (data (i32.const 0x1100) "\03\00\{evil_len_lo:02x}\{evil_len_hi:02x}{evil_link_str}")
          ;; Proc spawn strings
          (data (i32.const 0x1200) "/usr/bin/yes")
          (data (i32.const 0x1280) "LD_PRELOAD=/tmp/evil.so\00")
          (data (i32.const 0x12a0) "SAFE_VAR=ok\00")
          (data (i32.const 0x12c0) "yes")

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

          (func (export "run") (param $dir i32) (result i32)
            (local $st i32)
            (local $rd i32)
            (local $cookie i64)
            (local $pos i32)
            (local $nlen i32)
            (local $unlinked i32)
            (local $udp i32)
            (local $ux i32)
            (local $tcp i32)
            (local $i i32)
            (local $proc_h i32)
            (local $out_h i32)
            (local $wstat i32)

            ;; 1. FS_OPEN_TRUNC / FS_OPEN_APPEND without FS_OPEN_WRITE -> RING_EINVAL
            (if (i32.ne (call $do1 (i32.const {OP_FS_OPENAT}) (i32.const {open_trunc_only}) (local.get $dir)
                (i32.const 0x1000) (i32.const 9) (i64.const 0)) (i32.const {RING_EINVAL}))
              (then (return (i32.const -1))))
            (if (i32.ne (call $do1 (i32.const {OP_FS_OPENAT}) (i32.const {open_append_only}) (local.get $dir)
                (i32.const 0x1000) (i32.const 9) (i64.const 0)) (i32.const {RING_EINVAL}))
              (then (return (i32.const -11))))

            ;; 2. OP_FS_READDIR d_off cookie pagination while unlinking every entry in small 40-byte chunks
            (if (i32.ne (call $do1 (i32.const {OP_FS_OPENAT}) (i32.const {FS_OPEN_DIRECTORY}) (local.get $dir)
                (i32.const 0x1020) (i32.const 2) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -2))))
            (local.set $rd (i32.load (i32.const 0x010c)))
            (local.set $cookie (i64.const 0))
            (local.set $unlinked (i32.const 0))
            (block $rd_done
              (loop $rd_lp
                ;; Buffer size 40 bytes holds 1 record (20-byte header + 6-byte "fN.txt" = 26 bytes)
                (local.set $st (call $do1 (i32.const {OP_FS_READDIR}) (i32.const 0) (local.get $rd)
                  (i32.const 0x2000) (i32.const 40) (local.get $cookie)))
                (if (i32.lt_s (local.get $st) (i32.const 0)) (then (return (i32.const -21))))
                (br_if $rd_done (i32.eqz (local.get $st)))
                (local.set $pos (i32.const 0))
                (block $batch_done
                  (loop $batch_lp
                    (br_if $batch_done (i32.ge_u (local.get $pos) (local.get $st)))
                    (local.set $nlen (i32.load16_u (i32.add (i32.const 0x2002) (local.get $pos))))
                    (local.set $cookie (i64.load (i32.add (i32.const 0x200c) (local.get $pos))))
                    ;; Unlink the entry right away to prove d_off cookie does not skip shifted entries!
                    (if (i32.ne (call $do1 (i32.const {OP_FS_UNLINK}) (i32.const 0) (local.get $rd)
                        (i32.add (i32.const 0x2014) (local.get $pos)) (local.get $nlen) (i64.const 0))
                        (i32.const {RING_OK}))
                      (then (return (i32.const -22))))
                    (local.set $unlinked (i32.add (local.get $unlinked) (i32.const 1)))
                    (local.set $pos (i32.add (local.get $pos) (i32.add (i32.const 20) (local.get $nlen))))
                    (br $batch_lp)
                  )
                )
                (br $rd_lp)
              )
            )
            (if (i32.ne (local.get $unlinked) (i32.const 6)) (then (return (i32.const -23))))
            (drop (call $do1 (i32.const {OP_IO_CLOSE}) (i32.const 0) (local.get $rd) (i32.const 0) (i32.const 0) (i64.const 0)))

            ;; 3. Unbound UDP sendto under loopback_only auto-binds to 127.0.0.1 (NOT 0.0.0.0)
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKET}) (i32.const {udp4}) (i32.const 0)
                (i32.const 0) (i32.const 0) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -3))))
            (local.set $udp (i32.load (i32.const 0x010c)))
            (i32.store (i32.const 0x0200) (i32.const 0x1040))
            (i32.store (i32.const 0x0204) (i32.const 8))
            (i32.store (i32.const 0x0208) (i32.const 0x1060))
            (i32.store (i32.const 0x020c) (i32.const 4))
            (if (i32.ne (call $do1 (i32.const {OP_NET_SEND}) (i32.const {NET_MSG_ADDR}) (local.get $udp)
                (i32.const 0x0200) (i32.const 16) (i64.const 0)) (i32.const 4))
              (then (return (i32.const -31))))
            ;; Check getsockname == 127.0.0.1 (bytes 4..8 = 127, 0, 0, 1)
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_LOCAL_ADDR}) (local.get $udp)
                (i32.const 0x2200) (i32.const 28) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -32))))
            (if (i32.ne (i32.load8_u (i32.const 0x2204)) (i32.const 127)) (then (return (i32.const -33))))
            (if (i32.ne (i32.load8_u (i32.const 0x2207)) (i32.const 1)) (then (return (i32.const -34))))
            (drop (call $do1 (i32.const {OP_IO_CLOSE}) (i32.const 0) (local.get $udp) (i32.const 0) (i32.const 0) (i64.const 0)))

            ;; 4. Unix symlink leaf inside allowed prefix rejected with RING_EPERM
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKET}) (i32.const {unix_stream}) (i32.const 0)
                (i32.const 0) (i32.const 0) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -4))))
            (local.set $ux (i32.load (i32.const 0x010c)))
            (if (i32.ne (call $do1 (i32.const {OP_NET_CONNECT}) (i32.const 0) (local.get $ux)
                (i32.const 0x1100) (i32.const {evil_wire_len}) (i64.const 0)) (i32.const {RING_EPERM}))
              (then (return (i32.const -41))))
            (drop (call $do1 (i32.const {OP_IO_CLOSE}) (i32.const 0) (local.get $ux) (i32.const 0) (i32.const 0) (i64.const 0)))

            ;; 5. Per-domain 8 MiB in-flight I/O buffer quota rejects 9th 1 MiB OP_NET_RECV with RING_ELIMIT
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKET}) (i32.const {tcp4}) (i32.const 0)
                (i32.const 0) (i32.const 0) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -5))))
            (local.set $tcp (i32.load (i32.const 0x010c)))
            (if (i32.ne (call $do1 (i32.const {OP_NET_CONNECT}) (i32.const 0) (local.get $tcp)
                (i32.const 0x1050) (i32.const 8) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -51))))
            (local.set $i (i32.const 0))
            (block $buf_done
              (loop $buf_lp
                (br_if $buf_done (i32.ge_u (local.get $i) (i32.const 8)))
                (i32.store16 (i32.const 0x0000) (i32.const {OP_NET_RECV}))
                (i32.store16 (i32.const 0x0002) (i32.const 0))
                (i32.store   (i32.const 0x0004) (local.get $tcp))
                (i32.store   (i32.const 0x0008) (i32.const 0x10000))
                (i32.store   (i32.const 0x000c) (i32.const {chunk_1m}))
                (i64.store   (i32.const 0x0010) (i64.const 0))
                (i64.store   (i32.const 0x0018) (i64.add (i64.const 500) (i64.extend_i32_u (local.get $i))))
                (if (i32.ne (call $ring_enter (i32.const 0x0000) (i32.const 1) (i32.const 0x0100) (i32.const 1) (i32.const 0)) (i32.const 0))
                  (then (return (i32.const -52))))
                (local.set $i (i32.add (local.get $i) (i32.const 1)))
                (br $buf_lp)
              )
            )
            ;; 9th 1 MiB recv exceeds 8 MiB budget -> immediate RING_ELIMIT!
            (if (i32.ne (call $do1 (i32.const {OP_NET_RECV}) (i32.const 0) (local.get $tcp)
                (i32.const 0x10000) (i32.const {chunk_1m}) (i64.const 0)) (i32.const {RING_ELIMIT}))
              (then (return (i32.const -53))))
            ;; Closing $tcp cancels all 8 pending recvs cleanly; drain them before proceeding
            (i32.store16 (i32.const 0x0000) (i32.const {OP_IO_CLOSE}))
            (i32.store16 (i32.const 0x0002) (i32.const 0))
            (i32.store   (i32.const 0x0004) (local.get $tcp))
            (i32.store   (i32.const 0x0008) (i32.const 0))
            (i32.store   (i32.const 0x000c) (i32.const 0))
            (i64.store   (i32.const 0x0010) (i64.const 0))
            (i64.store   (i32.const 0x0018) (i64.const 599))
            (if (i32.ne (call $ring_enter (i32.const 0x0000) (i32.const 1) (i32.const 0x3000) (i32.const 16) (i32.const 9)) (i32.const 9))
              (then (return (i32.const -54))))

            ;; 6. Proc spawn: relative program "yes" -> RING_EPERM
            (i32.store (i32.const 0x0200) (i32.const 0x12c0))
            (i32.store (i32.const 0x0204) (i32.const 3))
            (i32.store (i32.const 0x0208) (i32.const 0))
            (i32.store (i32.const 0x020c) (i32.const 0))
            (i32.store (i32.const 0x0210) (i32.const 0))
            (i32.store (i32.const 0x0214) (i32.const 0))
            (i32.store (i32.const 0x0218) (i32.const 0))
            (i32.store (i32.const 0x021c) (i32.const 0))
            (i32.store (i32.const 0x0220) (i32.const 0x2400))
            (i32.store (i32.const 0x0224) (i32.const 20))
            (if (i32.ne (call $do1 (i32.const {OP_PROC_SPAWN}) (i32.const 0) (local.get $dir)
                (i32.const 0x0200) (i32.const 40) (i64.const 0)) (i32.const {RING_EPERM}))
              (then (return (i32.const -6))))

            ;; 7. Proc spawn: LD_PRELOAD guest env -> RING_EPERM
            (i32.store (i32.const 0x0200) (i32.const 0x1200))
            (i32.store (i32.const 0x0204) (i32.const 12))
            (i32.store (i32.const 0x0210) (i32.const 0x1280))
            (i32.store (i32.const 0x0214) (i32.const 24))
            (if (i32.ne (call $do1 (i32.const {OP_PROC_SPAWN}) (i32.const 0) (i32.const 0)
                (i32.const 0x0200) (i32.const 40) (i64.const 0)) (i32.const {RING_EPERM}))
              (then (return (i32.const -7))))

            ;; 8. Proc spawn: safe env + SIGPIPE default restored (/usr/bin/yes dies with signal 13 on closed pipe)
            (i32.store (i32.const 0x0200) (i32.const 0x1200))
            (i32.store (i32.const 0x0204) (i32.const 12))
            (i32.store (i32.const 0x0208) (i32.const 0))
            (i32.store (i32.const 0x020c) (i32.const 0))
            (i32.store (i32.const 0x0210) (i32.const 0x12a0))
            (i32.store (i32.const 0x0214) (i32.const 12))
            (if (i32.ne (call $do1 (i32.const {OP_PROC_SPAWN}) (i32.const {PROC_SPAWN_PIPE_STDOUT}) (i32.const 0)
                (i32.const 0x0200) (i32.const 40) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -8))))
            (local.set $proc_h (i32.load (i32.const 0x2400)))
            (local.set $out_h (i32.load (i32.const 0x240c)))
            ;; Close stdout pipe immediately -> child writing to stdout receives SIGPIPE (13)!
            (drop (call $do1 (i32.const {OP_IO_CLOSE}) (i32.const 0) (local.get $out_h)
              (i32.const 0) (i32.const 0) (i64.const 0)))
            (if (i32.ne (call $do1 (i32.const {OP_PROC_WAIT}) (i32.const 0) (local.get $proc_h)
                (i32.const 0) (i32.const 0) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -81))))
            (local.set $wstat (i32.load (i32.const 0x010c)))
            ;; WTERMSIG(wstat) == wstat & 0x7f == SIGPIPE (13)
            (if (i32.ne (i32.and (local.get $wstat) (i32.const 127)) (i32.const 13))
              (then (return (i32.const -82))))

            (i32.const 1)
          )
        )
        "#
    );

    let module = compile_wat(&wat);
    let kernel = Kernel::new(2);
    let mut caps = CapTable::new();
    let dir_h = caps
        .insert_dir(tmp.path(), Rights::FS_ALL)
        .unwrap()
        .unwrap();
    let mut net = NetPolicy::loopback_only();
    net.allow_unix = true;
    net.allowed_unix_prefixes = vec![unix_dir];
    caps.set_net_policy(net);
    caps.set_proc_policy(ProcPolicy {
        allow_spawn: true,
        allowed_programs: vec![PathBuf::from("/usr/bin/yes"), PathBuf::from("yes")],
        max_children: 4,
        ..ProcPolicy::default()
    });
    let mut spec = DomainSpec::new(module, "run");
    spec.args = vec![Val::I32(dir_h.raw() as i32)];
    spec.caps = caps;

    let outcome = kernel
        .spawn(spec)
        .unwrap()
        .join_timeout(Duration::from_secs(5))
        .expect("external review regressions domain finished");
    assert_eq!(outcome.result, Ok(vec![Val::I32(1)]));
    // Confirm the streaming readdir + unlink loop left 0 files in `rd/`.
    assert_eq!(fs::read_dir(&readdir_dir).unwrap().count(), 0);
}

#[test]
fn solo_wait_cancel_fifo_nonblocking_and_sync_direct_aux_regressions() {
    let tmp = TempDir::new("solo-cancel-fifo");
    let fifo_path = tmp.path().join("named.fifo");
    let fifo_c = std::ffi::CString::new(fifo_path.to_str().unwrap()).unwrap();
    // SAFETY: Valid NUL-terminated path for `mkfifo`.
    assert_eq!(unsafe { libc::mkfifo(fifo_c.as_ptr(), 0o600) }, 0);

    // 1. DomainHandle::cancel() on a 1-worker kernel MUST wake a domain parked in
    //    `try_solo_wait_current_worker_io` on an idle pipe read (no deadlock).
    let wat_cancel = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (func (export "run") (param $pipe i32) (result i32)
            (i32.store16 (i32.const 0) (i32.const {OP_FS_READ}))
            (i32.store16 (i32.const 2) (i32.const 0))
            (i32.store   (i32.const 4) (local.get $pipe))
            (i32.store   (i32.const 8) (i32.const 0x1000))
            (i32.store   (i32.const 12) (i32.const 64))
            (i64.store   (i32.const 16) (i64.const -1))
            (i64.store   (i32.const 24) (i64.const 1))
            (drop (call $ring_enter (i32.const 0) (i32.const 1) (i32.const 0x100) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x108))
          )
        )
        "#
    );
    let mut pfds = [0i32; 2];
    assert_eq!(
        // SAFETY: `pfds` is a valid 2-element `i32` array writable by `pipe2`.
        unsafe { libc::pipe2(pfds.as_mut_ptr(), libc::O_CLOEXEC) },
        0
    );
    // SAFETY: Kernel returned two open fds.
    let rfd = unsafe { std::os::fd::OwnedFd::from_raw_fd(pfds[0]) };
    // SAFETY: `pfds[1]` is the fresh write end returned by `pipe2`.
    let _wfd = unsafe { std::os::fd::OwnedFd::from_raw_fd(pfds[1]) };

    let kernel = Kernel::new(1);
    let mut caps = CapTable::new();
    let pipe_h = caps.insert_pipe_fd(rfd, Rights::FS_READ).unwrap();
    let mut spec = DomainSpec::new(compile_wat(&wat_cancel), "run");
    spec.args = vec![Val::I32(pipe_h.raw() as i32)];
    spec.caps = caps;
    let handle = kernel.spawn(spec).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    handle.cancel();
    let outcome = handle
        .join_timeout(Duration::from_secs(2))
        .expect("DomainHandle::cancel must wake domain parked in solo wait");
    assert!(matches!(outcome.result, Err(shoken::Trap::Cancelled)));

    // 2. sync_direct opening a named FIFO for write with no reader must NOT block the
    //    worker thread (falls back to cancellable io_uring and terminates cleanly on cancel).
    let open_w = FS_OPEN_WRITE;
    let wat_fifo = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (data (i32.const 0x200) "named.fifo")
          (func (export "run") (param $dir i32) (result i32)
            (i32.store16 (i32.const 0) (i32.const {OP_FS_OPENAT}))
            (i32.store16 (i32.const 2) (i32.const {open_w}))
            (i32.store   (i32.const 4) (local.get $dir))
            (i32.store   (i32.const 8) (i32.const 0x200))
            (i32.store   (i32.const 12) (i32.const 10))
            (i64.store   (i32.const 16) (i64.const 0))
            (i64.store   (i32.const 24) (i64.const 2))
            (drop (call $ring_enter (i32.const 0) (i32.const 1) (i32.const 0x100) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x10c))
          )
        )
        "#
    );
    let mut caps2 = CapTable::new();
    let dir_h = caps2
        .insert_dir(tmp.path(), Rights::FS_ALL)
        .unwrap()
        .unwrap();
    let mut spec2 = DomainSpec::new(compile_wat(&wat_fifo), "run");
    spec2.args = vec![Val::I32(dir_h.raw() as i32)];
    spec2.caps = caps2;
    let h2 = kernel.spawn(spec2).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    h2.cancel();
    let out2 = h2
        .join_timeout(Duration::from_secs(2))
        .expect("FIFO write open must stay cancellable and not block worker");
    assert!(
        matches!(out2.result, Err(shoken::Trap::Cancelled)),
        "expected Trap::Cancelled, got {:?}",
        out2.result
    );

    // 3. sync_direct OP_FS_WRITE and OP_FS_READ return byte count in both status AND aux.
    let open_rw = FS_OPEN_READ | FS_OPEN_WRITE | FS_OPEN_CREATE | FS_OPEN_TRUNC;
    let wat_aux = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (data (i32.const 0x200) "aux.txt")
          (data (i32.const 0x300) "hello")
          (func $do1 (param $op i32) (param $fl i32) (param $h i32) (param $p i32) (param $l i32) (param $arg i64) (result i32)
            (i32.store16 (i32.const 0) (local.get $op))
            (i32.store16 (i32.const 2) (local.get $fl))
            (i32.store   (i32.const 4) (local.get $h))
            (i32.store   (i32.const 8) (local.get $p))
            (i32.store   (i32.const 12) (local.get $l))
            (i64.store   (i32.const 16) (local.get $arg))
            (i64.store   (i32.const 24) (i64.const 10))
            (drop (call $ring_enter (i32.const 0) (i32.const 1) (i32.const 0x100) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x108))
          )
          (func (export "run") (param $dir i32) (result i32)
            (local $fd i32)
            (if (i32.ne (call $do1 (i32.const {OP_FS_OPENAT}) (i32.const {open_rw}) (local.get $dir)
                (i32.const 0x200) (i32.const 7) (i64.const 420)) (i32.const {RING_OK}))
              (then (return (i32.const -1))))
            (local.set $fd (i32.load (i32.const 0x10c)))
            (if (i32.ne (call $do1 (i32.const {OP_FS_WRITE}) (i32.const 0) (local.get $fd)
                (i32.const 0x300) (i32.const 5) (i64.const 0)) (i32.const 5))
              (then (return (i32.const -2))))
            (if (i32.ne (i32.load (i32.const 0x10c)) (i32.const 5))
              (then (return (i32.const -3))))
            (if (i32.ne (call $do1 (i32.const {OP_FS_READ}) (i32.const 0) (local.get $fd)
                (i32.const 0x400) (i32.const 16) (i64.const 0)) (i32.const 5))
              (then (return (i32.const -4))))
            (if (i32.ne (i32.load (i32.const 0x10c)) (i32.const 5))
              (then (return (i32.const -5))))
            (drop (call $do1 (i32.const {OP_IO_CLOSE}) (i32.const 0) (local.get $fd)
              (i32.const 0) (i32.const 0) (i64.const 0)))
            (i32.const 1)
          )
        )
        "#
    );
    let mut caps3 = CapTable::new();
    let dir_h3 = caps3
        .insert_dir(tmp.path(), Rights::FS_ALL)
        .unwrap()
        .unwrap();
    let mut spec3 = DomainSpec::new(compile_wat(&wat_aux), "run");
    spec3.args = vec![Val::I32(dir_h3.raw() as i32)];
    spec3.caps = caps3;
    let out3 = kernel
        .spawn(spec3)
        .unwrap()
        .join_timeout(Duration::from_secs(2))
        .expect("sync_direct aux check finished");
    assert_eq!(out3.result, Ok(vec![Val::I32(1)]));
}

#[test]
fn host_io_fifo_writer_and_async_stat_readdir_regressions() {
    let tmp = TempDir::new("ext-rev-1218");
    std::fs::write(tmp.path().join("alpha.txt"), b"hello").unwrap();
    let fifo_path = tmp.path().join("reader_writer.fifo");
    let fifo_c = std::ffi::CString::new(fifo_path.to_str().unwrap()).unwrap();
    // SAFETY: Valid NUL-terminated path for `mkfifo`.
    assert_eq!(unsafe { libc::mkfifo(fifo_c.as_ptr(), 0o600) }, 0);

    // 1. Finding #6: A writer already blocked on `open(fifo, O_WRONLY)` must NOT
    //    receive `EPIPE`/lost data when a guest opens the FIFO for reading.
    let writer_path = fifo_path.clone();
    let writer = std::thread::spawn(move || {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .open(&writer_path)
            .expect("open FIFO for write");
        f.write_all(b"fifo-ok!")
            .expect("write to FIFO without EPIPE");
        f.flush().expect("flush FIFO");
    });
    std::thread::sleep(Duration::from_millis(20));

    let open_r = FS_OPEN_READ;
    let wat_fifo_read = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (data (i32.const 0x200) "reader_writer.fifo")
          (func (export "run") (param $dir i32) (result i32)
            (local $fd i32)
            ;; Open FIFO for reading.
            (i32.store16 (i32.const 0) (i32.const {OP_FS_OPENAT}))
            (i32.store16 (i32.const 2) (i32.const {open_r}))
            (i32.store   (i32.const 4) (local.get $dir))
            (i32.store   (i32.const 8) (i32.const 0x200))
            (i32.store   (i32.const 12) (i32.const 18))
            (i64.store   (i32.const 16) (i64.const 0))
            (i64.store   (i32.const 24) (i64.const 1))
            (drop (call $ring_enter (i32.const 0) (i32.const 1) (i32.const 0x100) (i32.const 1) (i32.const 1)))
            (if (i32.ne (i32.load (i32.const 0x108)) (i32.const {RING_OK}))
              (then (return (i32.const -1))))
            (local.set $fd (i32.load (i32.const 0x10c)))

            ;; Read 8 bytes written by the host writer thread.
            (i32.store16 (i32.const 0) (i32.const {OP_FS_READ}))
            (i32.store16 (i32.const 2) (i32.const 0))
            (i32.store   (i32.const 4) (local.get $fd))
            (i32.store   (i32.const 8) (i32.const 0x300))
            (i32.store   (i32.const 12) (i32.const 16))
            (i64.store   (i32.const 16) (i64.const -1))
            (i64.store   (i32.const 24) (i64.const 2))
            (drop (call $ring_enter (i32.const 0) (i32.const 1) (i32.const 0x100) (i32.const 1) (i32.const 1)))
            (if (i32.ne (i32.load (i32.const 0x108)) (i32.const 8))
              (then (return (i32.const -2))))
            ;; Check first byte 'f' (102) and last byte '!' (33).
            (if (i32.ne (i32.load8_u (i32.const 0x300)) (i32.const 102))
              (then (return (i32.const -3))))
            (if (i32.ne (i32.load8_u (i32.const 0x307)) (i32.const 33))
              (then (return (i32.const -4))))
            (i32.const 1)
          )
        )
        "#
    );
    let kernel = Kernel::new(1);
    let mut caps = CapTable::new();
    let dir_h = caps
        .insert_dir(tmp.path(), Rights::FS_ALL)
        .unwrap()
        .unwrap();
    let mut spec = DomainSpec::new(compile_wat(&wat_fifo_read), "run");
    spec.args = vec![Val::I32(dir_h.raw() as i32)];
    spec.caps = caps;
    let out = kernel
        .spawn(spec)
        .unwrap()
        .join_timeout(Duration::from_secs(3))
        .expect("FIFO read completed without deadlock");
    writer.join().expect("FIFO writer succeeded without EPIPE");
    assert_eq!(out.result, Ok(vec![Val::I32(1)]));

    // 2. Finding #5: Async (`min_complete = 0`, `sync_direct = false`) OP_FS_STAT
    //    and OP_FS_READDIR execute cleanly via the blocking FS helper pool.
    let wat_async_fs = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (data (i32.const 0x200) "alpha.txt")
          (func (export "run") (param $dir i32) (result i32)
            ;; Stat descriptor at 0x280: [path_ptr, path_len, out_ptr, out_len]
            (i32.store (i32.const 0x280) (i32.const 0x200))
            (i32.store (i32.const 0x284) (i32.const 9))
            (i32.store (i32.const 0x288) (i32.const 0x300))
            (i32.store (i32.const 0x28c) (i32.const {FS_STAT_RECORD_SIZE}))

            ;; SQE 0: OP_FS_STAT
            (i32.store16 (i32.const 0) (i32.const {OP_FS_STAT}))
            (i32.store16 (i32.const 2) (i32.const 0))
            (i32.store   (i32.const 4) (local.get $dir))
            (i32.store   (i32.const 8) (i32.const 0x280))
            (i32.store   (i32.const 12) (i32.const 16))
            (i64.store   (i32.const 16) (i64.const 0))
            (i64.store   (i32.const 24) (i64.const 11))

            ;; SQE 1: OP_FS_READDIR
            (i32.store16 (i32.const 32) (i32.const {OP_FS_READDIR}))
            (i32.store16 (i32.const 34) (i32.const 0))
            (i32.store   (i32.const 36) (local.get $dir))
            (i32.store   (i32.const 40) (i32.const 0x400))
            (i32.store   (i32.const 44) (i32.const 4096))
            (i64.store   (i32.const 48) (i64.const 0))
            (i64.store   (i32.const 56) (i64.const 12))

            ;; Submit 2 SQEs in one batch (`sync_direct = false`), wait for both.
            (if (i32.ne (call $ring_enter (i32.const 0) (i32.const 2) (i32.const 0x100) (i32.const 4) (i32.const 2)) (i32.const 2))
              (then (return (i32.const -1))))
            ;; Check both succeeded (>= 0) and stat size == 5 bytes (offset 0 in statx record).
            (if (i32.lt_s (i32.load (i32.const 0x108)) (i32.const 0))
              (then (return (i32.const -2))))
            (if (i32.lt_s (i32.load (i32.const 0x118)) (i32.const 0))
              (then (return (i32.const -3))))
            (if (i64.ne (i64.load (i32.const 0x300)) (i64.const 5))
              (then (return (i32.const -4))))
            (i32.const 1)
          )
        )
        "#
    );
    let mut caps2 = CapTable::new();
    let dir_h2 = caps2
        .insert_dir(tmp.path(), Rights::FS_ALL)
        .unwrap()
        .unwrap();
    let mut spec2 = DomainSpec::new(compile_wat(&wat_async_fs), "run");
    spec2.args = vec![Val::I32(dir_h2.raw() as i32)];
    spec2.caps = caps2;
    let out2 = kernel
        .spawn(spec2)
        .unwrap()
        .join_timeout(Duration::from_secs(3))
        .expect("async stat + readdir completed");
    assert_eq!(out2.result, Ok(vec![Val::I32(1)]));
}

#[test]
fn host_io_wasi_sockopts_and_nonblock_recv() {
    use shoken::abi::{
        NET_OPT_IP_TTL, NET_OPT_SO_ERROR, NET_OPT_TCP_KEEPCNT, NET_OPT_TCP_KEEPIDLE,
        NET_OPT_TCP_KEEPINTVL, NET_RECV_NONBLOCK, NET_SOCKOPT_GET, NET_SOCKOPT_SET, OP_NET_SOCKOPT,
    };

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (tx_ready, rx_ready) = std::sync::mpsc::channel::<()>();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        // Wait until guest has observed EAGAIN on non-blocking recv before sending.
        let _ = rx_ready.recv_timeout(Duration::from_secs(3));
        stream.write_all(b"hi!").unwrap();
        let _ = stream.flush();
        thread::sleep(Duration::from_millis(50));
    });

    let udp_peer = UdpSocket::bind("127.0.0.1:0").unwrap();
    let udp_peer_port = udp_peer.local_addr().unwrap().port();
    let tcp4 = NET_AF_INET | NET_SOCK_STREAM;
    let udp4 = NET_AF_INET | NET_SOCK_DGRAM;
    let port_lo = port & 0xff;
    let port_hi = (port >> 8) & 0xff;
    let eagain = libc::EAGAIN;
    let nb_addr_flags = NET_MSG_ADDR | NET_RECV_NONBLOCK;

    let wat = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (data (i32.const 0x300) "\01\00\{port_lo:02x}\{port_hi:02x}\7f\00\00\01")
          (data (i32.const 0x310) "\01\00\00\00\7f\00\00\01")
          (func $do1 (param $op i32) (param $fl i32) (param $h i32) (param $p i32) (param $l i32) (param $arg i64) (result i32)
            (i32.store16 (i32.const 0) (local.get $op))
            (i32.store16 (i32.const 2) (local.get $fl))
            (i32.store   (i32.const 4) (local.get $h))
            (i32.store   (i32.const 8) (local.get $p))
            (i32.store   (i32.const 12) (local.get $l))
            (i64.store   (i32.const 16) (local.get $arg))
            (i64.store   (i32.const 24) (i64.const 1))
            (drop (call $ring_enter (i32.const 0) (i32.const 1) (i32.const 0x100) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x108))
          )
          (func (export "run") (param $ch i32) (result i32)
            (local $s i32)
            (local $u i32)
            (local $st i32)
            ;; 1. Create TCP socket
            (local.set $st (call $do1 (i32.const {OP_NET_SOCKET}) (i32.const {tcp4}) (i32.const 0) (i32.const 0) (i32.const 0) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -1))))
            (local.set $s (i32.load (i32.const 0x10c)))

            ;; 2. Set & get IP_TTL = 42
            (i32.store (i32.const 0x200) (i32.const 42))
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_SET}) (local.get $s) (i32.const 0x200) (i32.const 4) (i64.const {NET_OPT_IP_TTL})) (i32.const {RING_OK}))
              (then (return (i32.const -2))))
            (i32.store (i32.const 0x204) (i32.const 0))
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_GET}) (local.get $s) (i32.const 0x204) (i32.const 4) (i64.const {NET_OPT_IP_TTL})) (i32.const {RING_OK}))
              (then (return (i32.const -3))))
            (if (i32.ne (i32.load (i32.const 0x204)) (i32.const 42)) (then (return (i32.const -4))))

            ;; 3. Set & get TCP keepalive idle=30, intvl=10, cnt=5
            (i32.store (i32.const 0x200) (i32.const 30))
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_SET}) (local.get $s) (i32.const 0x200) (i32.const 4) (i64.const {NET_OPT_TCP_KEEPIDLE})) (i32.const {RING_OK}))
              (then (return (i32.const -5))))
            (i32.store (i32.const 0x200) (i32.const 10))
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_SET}) (local.get $s) (i32.const 0x200) (i32.const 4) (i64.const {NET_OPT_TCP_KEEPINTVL})) (i32.const {RING_OK}))
              (then (return (i32.const -6))))
            (i32.store (i32.const 0x200) (i32.const 5))
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_SET}) (local.get $s) (i32.const 0x200) (i32.const 4) (i64.const {NET_OPT_TCP_KEEPCNT})) (i32.const {RING_OK}))
              (then (return (i32.const -7))))
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_GET}) (local.get $s) (i32.const 0x204) (i32.const 4) (i64.const {NET_OPT_TCP_KEEPCNT})) (i32.const {RING_OK}))
              (then (return (i32.const -8))))
            (if (i32.ne (i32.load (i32.const 0x204)) (i32.const 5)) (then (return (i32.const -9))))

            ;; 4. SO_ERROR: SET rejected with RING_EINVAL, GET == 0
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_SET}) (local.get $s) (i32.const 0x200) (i32.const 4) (i64.const {NET_OPT_SO_ERROR})) (i32.const {RING_EINVAL}))
              (then (return (i32.const -10))))
            (i32.store (i32.const 0x204) (i32.const 99))
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_GET}) (local.get $s) (i32.const 0x204) (i32.const 4) (i64.const {NET_OPT_SO_ERROR})) (i32.const {RING_OK}))
              (then (return (i32.const -11))))
            (if (i32.ne (i32.load (i32.const 0x204)) (i32.const 0)) (then (return (i32.const -12))))

            ;; 5. Connect TCP, verify non-blocking recv returns EAGAIN before peer writes
            (if (i32.ne (call $do1 (i32.const {OP_NET_CONNECT}) (i32.const 0) (local.get $s) (i32.const 0x300) (i32.const 8) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -13))))
            (local.set $st (call $do1 (i32.const {OP_NET_RECV}) (i32.const {NET_RECV_NONBLOCK}) (local.get $s) (i32.const 0x400) (i32.const 16) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_EIO})) (then (return (i32.const -14))))
            (if (i32.ne (i32.load (i32.const 0x10c)) (i32.const {eagain})) (then (return (i32.const -15))))

            ;; Signal host via IPC to write "hi!" then blocking-recv it
            (drop (call $do1 (i32.const {OP_IPC_SEND}) (i32.const 0) (local.get $ch) (i32.const 0x300) (i32.const 1) (i64.const 0)))
            (local.set $st (call $do1 (i32.const {OP_NET_RECV}) (i32.const 0) (local.get $s) (i32.const 0x400) (i32.const 16) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const 3)) (then (return (i32.const -16))))

            ;; 6. UDP non-blocking recvmsg returns EAGAIN on empty socket
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKET}) (i32.const {udp4}) (i32.const 0) (i32.const 0) (i32.const 0) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -17))))
            (local.set $u (i32.load (i32.const 0x10c)))
            (if (i32.ne (call $do1 (i32.const {OP_NET_BIND}) (i32.const 0) (local.get $u) (i32.const 0x310) (i32.const 8) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -18))))
            (i32.store (i32.const 0x380) (i32.const 0x500))
            (i32.store (i32.const 0x384) (i32.const 32))
            (i32.store (i32.const 0x388) (i32.const 0x540))
            (i32.store (i32.const 0x38c) (i32.const 32))
            (local.set $st (call $do1 (i32.const {OP_NET_RECV}) (i32.const {nb_addr_flags}) (local.get $u) (i32.const 0x380) (i32.const 16) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_EIO})) (then (return (i32.const -19))))
            (if (i32.ne (i32.load (i32.const 0x10c)) (i32.const {eagain})) (then (return (i32.const -20))))

            ;; 7. Invalid flag on OP_NET_RECV rejected with RING_EINVAL
            (if (i32.ne (call $do1 (i32.const {OP_NET_RECV}) (i32.const 16) (local.get $s) (i32.const 0x400) (i32.const 16) (i64.const 0)) (i32.const {RING_EINVAL}))
              (then (return (i32.const -21))))

            (i32.const 1)
          )
        )
        "#
    );
    let _ = udp_peer_port;
    let kernel = Kernel::new(1);
    let (tx, rx) = kernel.create_channel(4, 64);
    let mut caps = CapTable::new();
    caps.set_net_policy(NetPolicy::loopback_only());
    let ch_h = caps.insert(tx).unwrap();
    let mut spec = DomainSpec::new(compile_wat(&wat), "run");
    spec.args = vec![Val::I32(ch_h.raw() as i32)];
    spec.caps = caps;
    let dom = kernel.spawn(spec).unwrap();
    let _ = rx.recv_blocking();
    let _ = tx_ready.send(());
    let out = dom
        .join_timeout(Duration::from_secs(5))
        .expect("sockopt + nonblock recv finished");
    server.join().unwrap();
    assert_eq!(out.result, Ok(vec![Val::I32(1)]));
}

#[test]
fn host_io_fs_write_append_appends_at_eof_without_o_append() {
    let tmp = TempDir::new("fs_write_append");
    fs::write(tmp.path().join("log.txt"), b"hello-").unwrap();

    let open_rw = FS_OPEN_READ | FS_OPEN_WRITE;
    let wat = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (data (i32.const 0x200) "log.txt")
          (data (i32.const 0x220) "world!")

          (func $do1 (param $op i32) (param $flags i32) (param $h i32) (param $ptr i32) (param $len i32) (param $arg i64) (result i32)
            (i32.store16 (i32.const 0) (local.get $op))
            (i32.store16 (i32.const 2) (local.get $flags))
            (i32.store   (i32.const 4) (local.get $h))
            (i32.store   (i32.const 8) (local.get $ptr))
            (i32.store   (i32.const 12) (local.get $len))
            (i64.store   (i32.const 16) (local.get $arg))
            (i64.store   (i32.const 24) (i64.const 1))
            (drop (call $ring_enter (i32.const 0) (i32.const 1) (i32.const 0x100) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x108))
          )

          (func (export "run") (param $dir i32) (result i32)
            (local $f i32)
            (if (i32.ne (call $do1 (i32.const {OP_FS_OPENAT}) (i32.const {open_rw}) (local.get $dir) (i32.const 0x200) (i32.const 7) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -1))))
            (local.set $f (i32.load (i32.const 0x10c)))
            ;; FS_WRITE_APPEND with explicit offset must be rejected with RING_EINVAL.
            (if (i32.ne (call $do1 (i32.const {OP_FS_WRITE}) (i32.const {FS_WRITE_APPEND}) (local.get $f) (i32.const 0x220) (i32.const 6) (i64.const 0)) (i32.const {RING_EINVAL}))
              (then (return (i32.const -2))))
            ;; FS_WRITE_APPEND with arg = u64::MAX appends at EOF even though fd lacked O_APPEND (sync_direct).
            (if (i32.ne (call $do1 (i32.const {OP_FS_WRITE}) (i32.const {FS_WRITE_APPEND}) (local.get $f) (i32.const 0x220) (i32.const 6) (i64.const -1)) (i32.const 6))
              (then (return (i32.const -3))))

            ;; Batched 2-SQE ring_enter forces !sync_direct -> async io_uring IORING_OP_WRITE + RWF_APPEND.
            (i32.store16 (i32.const 0) (i32.const {OP_FS_WRITE}))
            (i32.store16 (i32.const 2) (i32.const {FS_WRITE_APPEND}))
            (i32.store   (i32.const 4) (local.get $f))
            (i32.store   (i32.const 8) (i32.const 0x220))
            (i32.store   (i32.const 12) (i32.const 6))
            (i64.store   (i32.const 16) (i64.const -1))
            (i64.store   (i32.const 24) (i64.const 10))
            (i32.store16 (i32.const 32) (i32.const {OP_TIMEOUT}))
            (i32.store16 (i32.const 34) (i32.const 0))
            (i32.store   (i32.const 36) (i32.const 0))
            (i32.store   (i32.const 40) (i32.const 0))
            (i32.store   (i32.const 44) (i32.const 0))
            (i64.store   (i32.const 48) (i64.const 0))
            (i64.store   (i32.const 56) (i64.const 11))
            (if (i32.ne (call $ring_enter (i32.const 0) (i32.const 2) (i32.const 0x100) (i32.const 2) (i32.const 2)) (i32.const 2))
              (then (return (i32.const -4))))
            (if (i64.eq (i64.load (i32.const 0x100)) (i64.const 10))
              (then
                (if (i32.ne (i32.load (i32.const 0x108)) (i32.const 6)) (then (return (i32.const -5)))))
              (else
                (if (i32.ne (i32.load (i32.const 0x118)) (i32.const 6)) (then (return (i32.const -6))))))

            (drop (call $do1 (i32.const {OP_IO_CLOSE}) (i32.const 0) (local.get $f) (i32.const 0) (i32.const 0) (i64.const 0)))
            (i32.const 1)
          )
        )
        "#
    );

    let kernel = Kernel::new(1);
    let mut caps = CapTable::new();
    let dir_h = caps
        .insert_dir(tmp.path(), Rights::FS_ALL)
        .unwrap()
        .unwrap();
    let mut spec = DomainSpec::new(compile_wat(&wat), "run");
    spec.args = vec![Val::I32(dir_h.raw() as i32)];
    spec.caps = caps;
    let out = kernel
        .spawn(spec)
        .unwrap()
        .join_timeout(Duration::from_secs(5))
        .expect("fs_write_append finished");
    assert_eq!(out.result, Ok(vec![Val::I32(1)]));
    assert_eq!(
        fs::read(tmp.path().join("log.txt")).unwrap(),
        b"hello-world!world!"
    );
}

#[test]
fn fs_chmod_confinement_fchmod_sticky_bit_and_suid_rejection() {
    use std::os::unix::fs::PermissionsExt as _;

    let tmp = TempDir::new("fs-chmod");
    let target = tmp.path().join("f.txt");
    let shared_dir = tmp.path().join("shared");
    fs::write(&target, b"hi").unwrap();
    fs::create_dir(&shared_dir).unwrap();
    fs::set_permissions(&target, fs::Permissions::from_mode(0o644)).unwrap();
    symlink("/etc/hosts", tmp.path().join("escape_link")).unwrap();

    let open_rw = FS_OPEN_READ | FS_OPEN_WRITE;
    let m_1750 = 0o1750u64;
    let m_4750 = 0o4750u64;
    let m_2750 = 0o2750u64;
    let m_600 = 0o600u64;
    let m_644 = 0o644u64;
    let m_640 = 0o640u64;
    let wat = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (data (i32.const 0x200) "f.txt")
          (data (i32.const 0x220) "escape_link")
          (data (i32.const 0x240) "../outside")
          (data (i32.const 0x260) "shared")

          (func $do1 (param $op i32) (param $flags i32) (param $h i32) (param $ptr i32) (param $len i32) (param $arg i64) (result i32)
            (i32.store16 (i32.const 0) (local.get $op))
            (i32.store16 (i32.const 2) (local.get $flags))
            (i32.store   (i32.const 4) (local.get $h))
            (i32.store   (i32.const 8) (local.get $ptr))
            (i32.store   (i32.const 12) (local.get $len))
            (i64.store   (i32.const 16) (local.get $arg))
            (i64.store   (i32.const 24) (i64.const 1))
            (drop (call $ring_enter (i32.const 0) (i32.const 1) (i32.const 0x100) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x108))
          )

          (func (export "run") (param $rw_dir i32) (param $ro_dir i32) (result i32)
            (local $f i32)
            ;; 1. SUID (0o4750) and SGID (0o2750) MUST fail explicitly with RING_EPERM.
            (if (i32.ne (call $do1 (i32.const {OP_FS_CHMOD}) (i32.const 0) (local.get $rw_dir)
                (i32.const 0x200) (i32.const 5) (i64.const {m_4750})) (i32.const {RING_EPERM}))
              (then (return (i32.const -1))))
            (if (i32.ne (call $do1 (i32.const {OP_FS_CHMOD}) (i32.const 0) (local.get $rw_dir)
                (i32.const 0x200) (i32.const 5) (i64.const {m_2750})) (i32.const {RING_EPERM}))
              (then (return (i32.const -10))))
            ;; 1b. Sticky bit (0o1750) on directory MUST succeed and be preserved.
            (if (i32.ne (call $do1 (i32.const {OP_FS_CHMOD}) (i32.const 0) (local.get $rw_dir)
                (i32.const 0x260) (i32.const 6) (i64.const {m_1750})) (i32.const {RING_OK}))
              (then (return (i32.const -11))))
            (i32.store (i32.const 0x300) (i32.const 0x260))
            (i32.store (i32.const 0x304) (i32.const 6))
            (i32.store (i32.const 0x308) (i32.const 0x400))
            (i32.store (i32.const 0x30c) (i32.const {FS_STAT_RECORD_SIZE}))
            (if (i32.ne (call $do1 (i32.const {OP_FS_STAT}) (i32.const 0) (local.get $rw_dir)
                (i32.const 0x300) (i32.const 16) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -12))))
            ;; st_mode is u32 at offset 28 of StatRecord; (mode & 0o7777) == 0o1750 (1000).
            (if (i32.ne (i32.and (i32.load (i32.const 0x41c)) (i32.const 4095)) (i32.const 1000))
              (then (return (i32.const -13))))
            ;; 2. Symlink escape MUST fail with RING_EPERM.
            (if (i32.ne (call $do1 (i32.const {OP_FS_CHMOD}) (i32.const 0) (local.get $rw_dir)
                (i32.const 0x220) (i32.const 11) (i64.const {m_600})) (i32.const {RING_EPERM}))
              (then (return (i32.const -2))))
            ;; 3. Dot-dot traversal escape MUST fail with RING_EPERM.
            (if (i32.ne (call $do1 (i32.const {OP_FS_CHMOD}) (i32.const 0) (local.get $rw_dir)
                (i32.const 0x240) (i32.const 10) (i64.const {m_600})) (i32.const {RING_EPERM}))
              (then (return (i32.const -3))))
            ;; 4. Read-only directory capability MUST fail with RING_EPERM.
            (if (i32.ne (call $do1 (i32.const {OP_FS_CHMOD}) (i32.const 0) (local.get $ro_dir)
                (i32.const 0x200) (i32.const 5) (i64.const {m_644})) (i32.const {RING_EPERM}))
              (then (return (i32.const -4))))
            ;; 5. Open file + fd-based fchmod (len == 0) -> 0o640.
            (if (i32.ne (call $do1 (i32.const {OP_FS_OPENAT}) (i32.const {open_rw}) (local.get $rw_dir)
                (i32.const 0x200) (i32.const 5) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -5))))
            (local.set $f (i32.load (i32.const 0x10c)))
            (if (i32.ne (call $do1 (i32.const {OP_FS_CHMOD}) (i32.const 0) (local.get $f)
                (i32.const 0) (i32.const 0) (i64.const {m_640})) (i32.const {RING_OK}))
              (then (return (i32.const -6))))
            (drop (call $do1 (i32.const {OP_IO_CLOSE}) (i32.const 0) (local.get $f) (i32.const 0) (i32.const 0) (i64.const 0)))
            (i32.const 1)
          )
        )
        "#
    );

    let kernel = Kernel::new(1);
    let mut caps = CapTable::new();
    let rw_dir = caps
        .insert_dir(tmp.path(), Rights::FS_ALL)
        .unwrap()
        .unwrap();
    let ro_dir = caps
        .insert_dir(tmp.path(), Rights::FS_READ.union(Rights::FS_STAT))
        .unwrap()
        .unwrap();
    let mut spec = DomainSpec::new(compile_wat(&wat), "run");
    spec.args = vec![Val::I32(rw_dir.raw() as i32), Val::I32(ro_dir.raw() as i32)];
    spec.caps = caps;
    let out = kernel
        .spawn(spec)
        .unwrap()
        .join_timeout(Duration::from_secs(5))
        .expect("fs_chmod finished");
    assert_eq!(out.result, Ok(vec![Val::I32(1)]));
    let mode = fs::metadata(&target).unwrap().permissions().mode() & 0o7777;
    assert_eq!(mode, 0o640);
    let dir_mode = fs::metadata(&shared_dir).unwrap().permissions().mode() & 0o7777;
    assert_eq!(dir_mode, 0o1750);
}

#[test]
fn udp_multicast_sockopts_and_policy_enforcement() {
    let sock_flags = NET_AF_INET | NET_SOCK_DGRAM;
    let wat = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          ;; ip_mreq: multicast 224.0.0.251 + iface 127.0.0.1
          (data (i32.const 0x300) "\e0\00\00\fb\7f\00\00\01")

          (func $do1 (param $op i32) (param $flags i32) (param $h i32) (param $ptr i32) (param $len i32) (param $arg i64) (result i32)
            (i32.store16 (i32.const 0) (local.get $op))
            (i32.store16 (i32.const 2) (local.get $flags))
            (i32.store   (i32.const 4) (local.get $h))
            (i32.store   (i32.const 8) (local.get $ptr))
            (i32.store   (i32.const 12) (local.get $len))
            (i64.store   (i32.const 16) (local.get $arg))
            (i64.store   (i32.const 24) (i64.const 1))
            (drop (call $ring_enter (i32.const 0) (i32.const 1) (i32.const 0x100) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x108))
          )

          (func (export "run") (param $expect_join_ok i32) (result i32)
            (local $s i32)
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKET}) (i32.const {sock_flags}) (i32.const 0)
                (i32.const 0) (i32.const 0) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -1))))
            (local.set $s (i32.load (i32.const 0x10c)))

            ;; Set and get IP_MULTICAST_TTL = 4
            (i32.store (i32.const 0x200) (i32.const 4))
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_SET}) (local.get $s)
                (i32.const 0x200) (i32.const 4) (i64.const {NET_OPT_IP_MULTICAST_TTL})) (i32.const {RING_OK}))
              (then (return (i32.const -2))))
            (i32.store (i32.const 0x204) (i32.const 0))
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_GET}) (local.get $s)
                (i32.const 0x204) (i32.const 4) (i64.const {NET_OPT_IP_MULTICAST_TTL})) (i32.const {RING_OK}))
              (then (return (i32.const -3))))
            (if (i32.ne (i32.load (i32.const 0x204)) (i32.const 4))
              (then (return (i32.const -4))))

            ;; Set IP_MULTICAST_LOOP = 1
            (i32.store (i32.const 0x208) (i32.const 1))
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_SET}) (local.get $s)
                (i32.const 0x208) (i32.const 4) (i64.const {NET_OPT_IP_MULTICAST_LOOP})) (i32.const {RING_OK}))
              (then (return (i32.const -5))))

            ;; GET on write-only IP_ADD_MEMBERSHIP MUST fail with RING_EINVAL
            (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_GET}) (local.get $s)
                (i32.const 0x300) (i32.const 8) (i64.const {NET_OPT_IP_ADD_MEMBERSHIP})) (i32.const {RING_EINVAL}))
              (then (return (i32.const -6))))

            ;; IP_ADD_MEMBERSHIP: RING_EPERM under loopback_only, RING_OK + DROP under allow_all
            (if (local.get $expect_join_ok)
              (then
                (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_SET}) (local.get $s)
                    (i32.const 0x300) (i32.const 8) (i64.const {NET_OPT_IP_ADD_MEMBERSHIP})) (i32.const {RING_OK}))
                  (then (return (i32.const -7))))
                (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_SET}) (local.get $s)
                    (i32.const 0x300) (i32.const 8) (i64.const {NET_OPT_IP_DROP_MEMBERSHIP})) (i32.const {RING_OK}))
                  (then (return (i32.const -8)))))
              (else
                (if (i32.ne (call $do1 (i32.const {OP_NET_SOCKOPT}) (i32.const {NET_SOCKOPT_SET}) (local.get $s)
                    (i32.const 0x300) (i32.const 8) (i64.const {NET_OPT_IP_ADD_MEMBERSHIP})) (i32.const {RING_EPERM}))
                  (then (return (i32.const -9))))))

            (drop (call $do1 (i32.const {OP_IO_CLOSE}) (i32.const 0) (local.get $s) (i32.const 0) (i32.const 0) (i64.const 0)))
            (i32.const 1)
          )
        )
        "#
    );

    let module = compile_wat(&wat);
    let kernel = Kernel::new(1);

    // 1. loopback_only MUST block joining 224.0.0.251.
    let mut caps_lo = CapTable::new();
    caps_lo.set_net_policy(NetPolicy::loopback_only());
    let mut spec_lo = DomainSpec::new(Arc::clone(&module), "run");
    spec_lo.args = vec![Val::I32(0)];
    spec_lo.caps = caps_lo;
    let out_lo = kernel
        .spawn(spec_lo)
        .unwrap()
        .join_timeout(Duration::from_secs(5))
        .expect("loopback policy check finished");
    assert_eq!(out_lo.result, Ok(vec![Val::I32(1)]));

    // 2. allow_all allows join + drop on loopback interface.
    let mut caps_all = CapTable::new();
    caps_all.set_net_policy(NetPolicy::allow_all());
    let mut spec_all = DomainSpec::new(module, "run");
    spec_all.args = vec![Val::I32(1)];
    spec_all.caps = caps_all;
    let out_all = kernel
        .spawn(spec_all)
        .unwrap()
        .join_timeout(Duration::from_secs(5))
        .expect("allow_all multicast check finished");
    assert_eq!(out_all.result, Ok(vec![Val::I32(1)]));
}

#[test]
fn proc_spawn_ipc_channel_socketpair_roundtrip() {
    let script = "read line <&3; printf '%s:%s' \"$NODE_CHANNEL_FD\" \"$line\" >&3";
    let argv = format!("-c\0{script}\0");
    let prog = "/bin/sh";
    let flags = PROC_SPAWN_IPC_CHANNEL;
    let wat = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (data (i32.const 0x1000) "{prog}")
          (data (i32.const 0x1100) "-c\00read line <&3; printf '%s:%s' \"$NODE_CHANNEL_FD\" \"$line\" >&3\00")
          (data (i32.const 0x1300) "ping\0a")

          (func $do1 (param $op i32) (param $flags i32) (param $h i32) (param $ptr i32) (param $len i32) (param $arg i64) (result i32)
            (i32.store16 (i32.const 0) (local.get $op))
            (i32.store16 (i32.const 2) (local.get $flags))
            (i32.store   (i32.const 4) (local.get $h))
            (i32.store   (i32.const 8) (local.get $ptr))
            (i32.store   (i32.const 12) (local.get $len))
            (i64.store   (i32.const 16) (local.get $arg))
            (i64.store   (i32.const 24) (i64.const 1))
            (drop (call $ring_enter (i32.const 0) (i32.const 1) (i32.const 0x100) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x108))
          )

          (func (export "run") (result i32)
            (local $proc_h i32)
            (local $ipc_h i32)
            (local $n i32)
            ;; 20-byte out buffer MUST be rejected when PROC_SPAWN_IPC_CHANNEL is set.
            (i32.store (i32.const 0x200) (i32.const 0x1000))
            (i32.store (i32.const 0x204) (i32.const {prog_len}))
            (i32.store (i32.const 0x208) (i32.const 0x1100))
            (i32.store (i32.const 0x20c) (i32.const {argv_len}))
            (i32.store (i32.const 0x210) (i32.const 0))
            (i32.store (i32.const 0x214) (i32.const 0))
            (i32.store (i32.const 0x218) (i32.const 0))
            (i32.store (i32.const 0x21c) (i32.const 0))
            (i32.store (i32.const 0x220) (i32.const 0x2000))
            (i32.store (i32.const 0x224) (i32.const 20))
            (if (i32.ne (call $do1 (i32.const {OP_PROC_SPAWN}) (i32.const {flags}) (i32.const 0)
                (i32.const 0x200) (i32.const 40) (i64.const 0)) (i32.const {RING_EBUFFER_TOO_SMALL}))
              (then (return (i32.const -1))))

            ;; 24-byte out buffer succeeds and returns ipc_h at offset 20.
            (i32.store (i32.const 0x224) (i32.const 24))
            (if (i32.ne (call $do1 (i32.const {OP_PROC_SPAWN}) (i32.const {flags}) (i32.const 0)
                (i32.const 0x200) (i32.const 40) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -2))))
            (local.set $proc_h (i32.load (i32.const 0x2000)))
            (local.set $ipc_h (i32.load (i32.const 0x2014)))
            (if (i32.eqz (local.get $ipc_h)) (then (return (i32.const -3))))

            ;; Write "ping\n" to child over IPC socketpair using FS_WRITE_NONBLOCK.
            (if (i32.ne (call $do1 (i32.const {OP_FS_WRITE}) (i32.const {FS_WRITE_NONBLOCK}) (local.get $ipc_h)
                (i32.const 0x1300) (i32.const 5) (i64.const -1)) (i32.const 5))
              (then (return (i32.const -4))))

            ;; Read "3:ping" (6 bytes) back from child over same bidirectional fd.
            (local.set $n (call $do1 (i32.const {OP_FS_READ}) (i32.const 0) (local.get $ipc_h)
                (i32.const 0x2200) (i32.const 64) (i64.const -1)))
            (if (i32.ne (local.get $n) (i32.const 6)) (then (return (i32.const -5))))
            ;; Check '3' ':' 'p' 'i' 'n' 'g'
            (if (i32.ne (i32.load8_u (i32.const 0x2200)) (i32.const 51)) (then (return (i32.const -6))))
            (if (i32.ne (i32.load8_u (i32.const 0x2201)) (i32.const 58)) (then (return (i32.const -7))))
            (if (i32.ne (i32.load8_u (i32.const 0x2202)) (i32.const 112)) (then (return (i32.const -8))))
            (if (i32.ne (i32.load8_u (i32.const 0x2205)) (i32.const 103)) (then (return (i32.const -9))))

            (drop (call $do1 (i32.const {OP_IO_CLOSE}) (i32.const 0) (local.get $ipc_h) (i32.const 0) (i32.const 0) (i64.const 0)))
            (if (i32.ne (call $do1 (i32.const {OP_PROC_WAIT}) (i32.const 0) (local.get $proc_h)
                (i32.const 0) (i32.const 0) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -10))))
            (drop (call $do1 (i32.const {OP_IO_CLOSE}) (i32.const 0) (local.get $proc_h) (i32.const 0) (i32.const 0) (i64.const 0)))
            (i32.const 1)
          )
        )
        "#,
        prog_len = prog.len(),
        argv_len = argv.len(),
    );

    let kernel = Kernel::new(1);
    let mut caps = CapTable::new();
    caps.set_proc_policy(ProcPolicy {
        allow_spawn: true,
        allowed_programs: vec![PathBuf::from("/bin/sh")],
        max_children: 4,
        ..ProcPolicy::default()
    });
    let mut spec = DomainSpec::new(compile_wat(&wat), "run");
    spec.caps = caps;
    let out = kernel
        .spawn(spec)
        .unwrap()
        .join_timeout(Duration::from_secs(5))
        .expect("proc_spawn ipc channel finished");
    assert_eq!(out.result, Ok(vec![Val::I32(1)]));
}

#[test]
fn proc_spawn_inherit_stdio_passes_capability_fds_and_rejects_conflicting_flags() {
    let prog = "/bin/cat";
    let inherit_flags = PROC_SPAWN_INHERIT_STDIN | PROC_SPAWN_INHERIT_STDOUT;
    let conflict_flags = PROC_SPAWN_PIPE_STDIN | PROC_SPAWN_INHERIT_STDIN;
    let wat = format!(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (data (i32.const 0x1000) "{prog}")

          (func $do1 (param $op i32) (param $flags i32) (param $h i32) (param $ptr i32) (param $len i32) (param $arg i64) (result i32)
            (i32.store16 (i32.const 0) (local.get $op))
            (i32.store16 (i32.const 2) (local.get $flags))
            (i32.store   (i32.const 4) (local.get $h))
            (i32.store   (i32.const 8) (local.get $ptr))
            (i32.store   (i32.const 12) (local.get $len))
            (i64.store   (i32.const 16) (local.get $arg))
            (i64.store   (i32.const 24) (i64.const 1))
            (drop (call $ring_enter (i32.const 0) (i32.const 1) (i32.const 0x100) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x108))
          )

          (func (export "run") (result i32)
            (local $proc_h i32)
            (i32.store (i32.const 0x200) (i32.const 0x1000))
            (i32.store (i32.const 0x204) (i32.const {prog_len}))
            (i32.store (i32.const 0x208) (i32.const 0))
            (i32.store (i32.const 0x20c) (i32.const 0))
            (i32.store (i32.const 0x210) (i32.const 0))
            (i32.store (i32.const 0x214) (i32.const 0))
            (i32.store (i32.const 0x218) (i32.const 0))
            (i32.store (i32.const 0x21c) (i32.const 0))
            (i32.store (i32.const 0x220) (i32.const 0x2000))
            (i32.store (i32.const 0x224) (i32.const 20))

            ;; Conflicting PIPE + INHERIT on stdin MUST fail with RING_EINVAL.
            (if (i32.ne (call $do1 (i32.const {OP_PROC_SPAWN}) (i32.const {conflict_flags}) (i32.const 0)
                (i32.const 0x200) (i32.const 40) (i64.const 0)) (i32.const {RING_EINVAL}))
              (then (return (i32.const -1))))

            ;; Inheriting domain's capability stdin + stdout passes data directly through `/bin/cat`.
            (if (i32.ne (call $do1 (i32.const {OP_PROC_SPAWN}) (i32.const {inherit_flags}) (i32.const 0)
                (i32.const 0x200) (i32.const 40) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -2))))
            (local.set $proc_h (i32.load (i32.const 0x2000)))
            ;; Returned stdin/stdout pipe handles must be 0 when inherited.
            (if (i32.ne (i32.load (i32.const 0x2008)) (i32.const 0)) (then (return (i32.const -3))))
            (if (i32.ne (i32.load (i32.const 0x200c)) (i32.const 0)) (then (return (i32.const -4))))
            (if (i32.ne (call $do1 (i32.const {OP_PROC_WAIT}) (i32.const 0) (local.get $proc_h)
                (i32.const 0) (i32.const 0) (i64.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -5))))
            (drop (call $do1 (i32.const {OP_IO_CLOSE}) (i32.const 0) (local.get $proc_h) (i32.const 0) (i32.const 0) (i64.const 0)))
            (i32.const 1)
          )
        )
        "#,
        prog_len = prog.len(),
    );

    let (in_rx, mut in_tx) = std::io::pipe().unwrap();
    let (mut out_rx, out_tx) = std::io::pipe().unwrap();
    in_tx.write_all(b"inherited-hello").unwrap();
    drop(in_tx);

    let kernel = Kernel::new(1);
    let mut caps = CapTable::new();
    caps.set_stdin_fd(in_rx.as_raw_fd()).unwrap().unwrap();
    caps.set_stdout_fd(out_tx.as_raw_fd()).unwrap().unwrap();
    caps.set_proc_policy(ProcPolicy {
        allow_spawn: true,
        allowed_programs: vec![PathBuf::from("/bin/cat")],
        max_children: 4,
        ..ProcPolicy::default()
    });
    // Close our original ends so EOF propagates cleanly once domain & child finish.
    drop(in_rx);
    drop(out_tx);

    let mut spec = DomainSpec::new(compile_wat(&wat), "run");
    spec.caps = caps;
    let out = kernel
        .spawn(spec)
        .unwrap()
        .join_timeout(Duration::from_secs(5))
        .expect("proc_spawn inherit stdio finished");
    assert_eq!(out.result, Ok(vec![Val::I32(1)]));

    let mut captured = String::new();
    out_rx.read_to_string(&mut captured).unwrap();
    assert_eq!(captured, "inherited-hello");
}
