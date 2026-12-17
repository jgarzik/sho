//! Integration tests for capability-gated async host I/O over `sho.ring_enter`
//! (`OP_FS_*`, `OP_NET_*`, `OP_DNS_*`, `OP_PROC_*`, `OP_IO_CLOSE`, `OP_RANDOM_BYTES`).

use std::fs;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::symlink;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use shoken::{
    CapTable, DomainSpec, Engine, FS_FSYNC_DATA, FS_OPEN_CREATE, FS_OPEN_DIRECTORY, FS_OPEN_READ,
    FS_OPEN_TRUNC, FS_OPEN_WRITE, FS_STAT_NOFOLLOW, FS_STAT_RECORD_SIZE, FS_UNLINK_DIR, Kernel,
    OP_CANCEL, OP_FS_FSYNC, OP_FS_MKDIR, OP_FS_OPENAT, OP_FS_READ, OP_FS_READDIR, OP_FS_RENAME,
    OP_FS_STAT, OP_FS_UNLINK, OP_FS_WRITE, OP_IO_CLOSE, OP_TIMEOUT, RING_ECANCELED, RING_EIO,
    RING_ENOENT, RING_EPERM, RING_OK, Rights, Val,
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
            (if (i32.ne (call $ring_enter (i32.const 0x0000) (i32.const 1) (i32.const 0x0100) (i32.const 1) (i32.const 1)) (i32.const 1))
              (then (return (i32.const -999)))
            )
            (i32.load (i32.const 0x0108))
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
