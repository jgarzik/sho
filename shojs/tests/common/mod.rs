//! Shared test helpers for `shojs` CLI integration suites.

#![allow(dead_code)]

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) fn shojs_bin() -> &'static str {
    env!("CARGO_BIN_EXE_shojs")
}

pub(crate) struct TempDir(PathBuf);

impl TempDir {
    pub(crate) fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("shojs-test-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    pub(crate) fn path(&self) -> &PathBuf {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(crate) fn run_shojs(args: &[&str], stdin_bytes: Option<&[u8]>) -> Output {
    let mut cmd = Command::new(shojs_bin());
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
    if stdin_bytes.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    let mut child = cmd.spawn().expect("spawn shojs binary");
    if let Some(bytes) = stdin_bytes {
        child
            .stdin
            .take()
            .expect("stdin pipe")
            .write_all(bytes)
            .expect("write stdin");
    }
    child.wait_with_output().expect("wait shojs binary")
}

/// Minimal valid WebAssembly binary exporting `answer() -> i32` (returns 42)
/// and `_start() -> i32` (returns 77).
pub(crate) fn sample_wasm_binary() -> Vec<u8> {
    vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, // type 0: () -> i32
        0x03, 0x03, 0x02, 0x00, 0x00, // func 0, func 1 -> type 0
        // exports: "_start" -> 0, "answer" -> 1
        0x07, 0x13, 0x02, 0x06, b'_', b's', b't', b'a', b'r', b't', 0x00, 0x00, 0x06, b'a', b'n',
        b's', b'w', b'e', b'r', 0x00, 0x01,
        // code: func 0 -> i32.const 77; func 1 -> i32.const 42
        0x0a, 0x0c, 0x02, 0x05, 0x00, 0x41, 0xcd, 0x00, 0x0b, 0x04, 0x00, 0x41, 0x2a, 0x0b,
    ]
}
