//! Pure-Rust host capability service broker for `shojs`.
//!
//! Runs alongside a `shojs` guest domain over a dedicated bounded IPC channel
//! pair (`svc_req` / `svc_rep`), providing audited pure-Rust compression
//! (`flate2` `rust_backend`), cryptography (RustCrypto), TLS 1.2/1.3
//! (`rustls` + in-repo pure-Rust `tls_provider` + `webpki-roots`), host OS stats,
//! and `node:worker_threads` SMP domain spawning without adding any C/`*-sys`
//! crates or ambient guest authority.

mod crypto;
mod os;
mod tls;
mod worker;
mod zlib;

use std::collections::HashMap;
use std::fmt;
use std::io::{self, Write};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rustls::{ClientConfig, ServerConfig};
use shoken::{ChannelEndpoint, ServiceHandler};

use crate::sandbox::SandboxPolicy;

use self::tls::TlsSession;
use self::worker::SpawnedWorker;
use self::zlib::ZlibStreamSession;

pub(crate) use self::worker::{ActiveWorkerLease, WorkerSpawnCtx};

/// Maximum uncompressed/compressed payload produced by a single `zlib` call
/// (15 MiB, strictly within the 16 MiB `svc_rep` IPC channel frame limit).
pub(super) const MAX_ZLIB_OUTPUT_BYTES: usize = 15 * 1024 * 1024;
/// Maximum response frame size sent on `svc_rep` (16 MiB).
const MAX_SVC_REPLY_BYTES: usize = 16 * 1024 * 1024;
/// Maximum concurrent TLS sessions per domain.
const MAX_TLS_SESSIONS: usize = 512;
/// Maximum concurrent streaming zlib sessions per domain.
const MAX_ZLIB_SESSIONS: usize = 256;

// Service request opcodes (u16 LE header).
pub(crate) const SVC_ZLIB_OP: u16 = 1;
pub(crate) const SVC_CRYPTO_HASH: u16 = 2;
pub(crate) const SVC_CRYPTO_HMAC: u16 = 3;
pub(crate) const SVC_CRYPTO_PBKDF2: u16 = 4;
pub(crate) const SVC_CRYPTO_HKDF: u16 = 5;
pub(crate) const SVC_CRYPTO_SCRYPT: u16 = 6;
pub(crate) const SVC_CRYPTO_CIPHER: u16 = 7;
pub(crate) const SVC_CRYPTO_KEYGEN: u16 = 8;
pub(crate) const SVC_CRYPTO_SIGN: u16 = 9;
pub(crate) const SVC_CRYPTO_VERIFY: u16 = 10;
pub(crate) const SVC_CRYPTO_DH: u16 = 11;
pub(crate) const SVC_ZLIB_OPEN: u16 = 12;
pub(crate) const SVC_ZLIB_FEED: u16 = 13;
pub(crate) const SVC_ZLIB_CLOSE: u16 = 14;
pub(crate) const SVC_TLS_CLIENT_NEW: u16 = 20;
pub(crate) const SVC_TLS_SERVER_NEW: u16 = 21;
pub(crate) const SVC_TLS_FEED: u16 = 22;
pub(crate) const SVC_TLS_CLOSE: u16 = 23;
pub(crate) const SVC_WORKER_SPAWN: u16 = 30;
pub(crate) const SVC_WORKER_POST: u16 = 31;
pub(crate) const SVC_WORKER_TERMINATE: u16 = 32;
pub(crate) const SVC_OS_INFO: u16 = 40;
pub(crate) const SVC_CHDIR: u16 = 41;
pub(crate) const SVC_REALPATH: u16 = 42;

// Async event tags emitted on the parent domain's `evt_tx` channel.
pub(crate) const EVT_WORKER_MSG: u8 = 1;
pub(crate) const EVT_WORKER_EXIT: u8 = 2;
pub(crate) const EVT_WORKER_ERR: u8 = 3;

/// Typed host service error converted into an error IPC frame at the broker boundary.
#[derive(Debug)]
pub(super) struct ServiceError(pub(super) String);

impl ServiceError {
    pub(super) fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

impl fmt::Display for ServiceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<String> for ServiceError {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl From<&str> for ServiceError {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

/// Generic bounded session table keyed by non-zero `u32` handles with safe
/// wraparound collision avoidance.
pub(super) struct SessionTable<T> {
    entries: HashMap<u32, T>,
    next_id: u32,
    max_entries: usize,
    limit_err: &'static str,
}

impl<T> SessionTable<T> {
    fn new(max_entries: usize, limit_err: &'static str) -> Self {
        Self {
            entries: HashMap::new(),
            next_id: 1,
            max_entries,
            limit_err,
        }
    }

    pub(super) fn check_capacity(&self) -> Result<(), ServiceError> {
        if self.entries.len() >= self.max_entries {
            return Err(ServiceError::new(self.limit_err));
        }
        Ok(())
    }

    pub(super) fn insert(&mut self, value: T) -> Result<u32, ServiceError> {
        self.check_capacity()?;
        let mut id = self.next_id;
        while id == 0 || self.entries.contains_key(&id) {
            id = id.wrapping_add(1);
        }
        self.next_id = id.wrapping_add(1).max(1);
        self.entries.insert(id, value);
        Ok(id)
    }

    pub(super) fn get_mut(&mut self, id: u32) -> Option<&mut T> {
        self.entries.get_mut(&id)
    }

    pub(super) fn remove(&mut self, id: u32) -> Option<T> {
        self.entries.remove(&id)
    }
}

/// Owned bounded `Vec<u8>` sink preventing single-call decompression/compression
/// bombs. Releases heap capacity immediately on overflow so rejected bombs never
/// leave 15 MiB buffers pinned across live streaming sessions.
pub(super) struct BoundedSink {
    pub(super) buf: Vec<u8>,
    limit: usize,
}

impl BoundedSink {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            buf: Vec::new(),
            limit,
        }
    }

    pub(super) fn take(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.buf)
    }

    pub(super) fn release(&mut self) {
        self.buf = Vec::new();
    }
}

impl Write for BoundedSink {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.buf.len().saturating_add(data.len()) > self.limit {
            self.buf = Vec::new();
            return Err(io::Error::other("output exceeds safety limit"));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Zero-copy bounded writer appending directly into a caller-supplied `Vec<u8>`
/// (such as a pre-prefixed reply buffer) up to `limit` newly written bytes.
pub(super) struct BoundedWriter<'a> {
    out: &'a mut Vec<u8>,
    base_len: usize,
    limit: usize,
}

impl<'a> BoundedWriter<'a> {
    pub(super) fn new(out: &'a mut Vec<u8>, limit: usize) -> Self {
        let base_len = out.len();
        Self {
            out,
            base_len,
            limit,
        }
    }

    fn written(&self) -> usize {
        self.out.len().saturating_sub(self.base_len)
    }
}

impl Write for BoundedWriter<'_> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.written().saturating_add(data.len()) > self.limit {
            self.out.truncate(self.base_len);
            return Err(io::Error::other("output exceeds safety limit"));
        }
        self.out.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Panic-free cursor over a service request payload.
pub(super) struct SliceReader<'a> {
    rest: &'a [u8],
}

impl<'a> SliceReader<'a> {
    pub(super) fn new(buf: &'a [u8]) -> Self {
        Self { rest: buf }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.rest.is_empty()
    }

    pub(super) fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], ServiceError> {
        let (head, tail) = self
            .rest
            .split_at_checked(n)
            .ok_or_else(|| ServiceError::new("unexpected EOF in service request"))?;
        self.rest = tail;
        Ok(head)
    }

    pub(super) fn read_u8(&mut self) -> Result<u8, ServiceError> {
        let (&first, tail) = self
            .rest
            .split_first()
            .ok_or_else(|| ServiceError::new("unexpected EOF in service request"))?;
        self.rest = tail;
        Ok(first)
    }

    pub(super) fn read_u16(&mut self) -> Result<u16, ServiceError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    pub(super) fn read_u32(&mut self) -> Result<u32, ServiceError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(super) fn read_len8_str(&mut self) -> Result<&'a str, ServiceError> {
        let n = usize::from(self.read_u8()?);
        std::str::from_utf8(self.read_bytes(n)?)
            .map_err(|_| ServiceError::new("invalid UTF-8 string"))
    }

    pub(super) fn read_len16_bytes(&mut self) -> Result<&'a [u8], ServiceError> {
        let n = usize::from(self.read_u16()?);
        self.read_bytes(n)
    }

    pub(super) fn read_len32_bytes(&mut self) -> Result<&'a [u8], ServiceError> {
        let n = self.read_u32()? as usize;
        self.read_bytes(n)
    }

    pub(super) fn read_rest(&mut self) -> &'a [u8] {
        std::mem::take(&mut self.rest)
    }
}

/// Per-domain host service state invoked inline via `shoken` `OP_IPC_CALL`
/// (zero OS thread hop) through [`SharedServiceBroker`].
pub(crate) struct HostServiceBroker {
    start: Instant,
    tls_sessions: SessionTable<TlsSession>,
    tls_client_configs: HashMap<[u8; 32], Arc<ClientConfig>>,
    tls_server_configs: HashMap<[u8; 32], Arc<ServerConfig>>,
    tls_plain_scratch: Box<[u8]>,
    zlib_sessions: SessionTable<ZlibStreamSession>,
    workers: HashMap<u32, SpawnedWorker>,
    /// Workers whose guest domains have been stopped via `terminate()` while
    /// their `driver_thread` is still draining buffered events onto `evt_tx`.
    /// Reaped once `finished` flips true or unconditionally on broker shutdown
    /// (after the parent domain closes `evt_rx`), avoiding AB-BA deadlocks when
    /// `evt_tx` is full during `worker.terminate()`.
    draining_workers: Vec<SpawnedWorker>,
    next_worker_id: u32,
    spawn_ctx: Option<WorkerSpawnCtx>,
    parent_evt_tx: Option<ChannelEndpoint>,
    policy: SandboxPolicy,
}

/// Thread-safe handle to a domain's [`HostServiceBroker`] shared between
/// `CapTable::insert_service` (for inline `OP_IPC_CALL` dispatch on worker
/// threads) and `NodeDomain` (for deterministic host-thread teardown after
/// `domain.join()`, avoiding worker-thread join deadlocks under `--workers 1`).
#[derive(Clone)]
pub(crate) struct SharedServiceBroker {
    inner: Arc<Mutex<HostServiceBroker>>,
}

impl SharedServiceBroker {
    pub(crate) fn new(broker: HostServiceBroker) -> Self {
        Self {
            inner: Arc::new(Mutex::new(broker)),
        }
    }

    /// Cancels and joins all child `node:worker_threads` domains and clears
    /// cached host sessions. Must be called from a host/driver thread after the
    /// owning guest domain has exited.
    pub(crate) fn shutdown(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.shutdown();
    }
}

impl ServiceHandler for SharedServiceBroker {
    fn call(&mut self, req: &[u8], out: &mut Vec<u8>) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.dispatch_into(req, out);
    }
}

impl HostServiceBroker {
    pub(crate) fn new(
        start: Instant,
        policy: SandboxPolicy,
        spawn_ctx: Option<WorkerSpawnCtx>,
        parent_evt_tx: Option<ChannelEndpoint>,
    ) -> Self {
        Self {
            start,
            tls_sessions: SessionTable::new(MAX_TLS_SESSIONS, "too many concurrent TLS sessions"),
            tls_client_configs: HashMap::new(),
            tls_server_configs: HashMap::new(),
            tls_plain_scratch: vec![0u8; 32 * 1024].into_boxed_slice(),
            zlib_sessions: SessionTable::new(MAX_ZLIB_SESSIONS, "too many concurrent zlib streams"),
            workers: HashMap::new(),
            draining_workers: Vec::new(),
            next_worker_id: 1,
            spawn_ctx,
            parent_evt_tx,
            policy,
        }
    }

    /// Drops child workers, TLS/zlib sessions, and cached configs on domain teardown.
    pub(crate) fn shutdown(&mut self) {
        self.workers.clear();
        self.draining_workers.clear();
        self.tls_sessions = SessionTable::new(MAX_TLS_SESSIONS, "too many concurrent TLS sessions");
        self.zlib_sessions =
            SessionTable::new(MAX_ZLIB_SESSIONS, "too many concurrent zlib streams");
        self.tls_client_configs.clear();
        self.tls_server_configs.clear();
    }

    pub(crate) fn dispatch_into(&mut self, req: &[u8], out: &mut Vec<u8>) {
        out.clear();
        let Some((hdr, body)) = req.split_at_checked(2) else {
            write_err_frame(out, "malformed service request");
            return;
        };
        let op = u16::from_le_bytes([hdr[0], hdr[1]]);
        // Pre-prefix the reply buffer with status byte `0` (OK) so handlers
        // stream payloads directly into `out` without a second allocation/copy.
        out.push(0u8);
        let res = match op {
            SVC_ZLIB_OP => zlib::handle_zlib(body, out),
            SVC_ZLIB_OPEN => self.handle_zlib_open(body, out),
            SVC_ZLIB_FEED => self.handle_zlib_feed(body, out),
            SVC_ZLIB_CLOSE => self.handle_zlib_close(body),
            SVC_CRYPTO_HASH => crypto::handle_crypto_hash(body, out),
            SVC_CRYPTO_HMAC => crypto::handle_crypto_hmac(body, out),
            SVC_CRYPTO_PBKDF2 => crypto::handle_crypto_pbkdf2(body, out),
            SVC_CRYPTO_HKDF => crypto::handle_crypto_hkdf(body, out),
            SVC_CRYPTO_SCRYPT => crypto::handle_crypto_scrypt(body, out),
            SVC_CRYPTO_CIPHER => crypto::handle_crypto_cipher(body, out),
            SVC_CRYPTO_KEYGEN => crypto::handle_crypto_keygen(body, out),
            SVC_CRYPTO_SIGN => crypto::handle_crypto_sign(body, out),
            SVC_CRYPTO_VERIFY => crypto::handle_crypto_verify(body, out),
            SVC_CRYPTO_DH => crypto::handle_crypto_dh(body, out),
            SVC_TLS_CLIENT_NEW => self.handle_tls_client_new(body, out),
            SVC_TLS_SERVER_NEW => self.handle_tls_server_new(body, out),
            SVC_TLS_FEED => self.handle_tls_feed(body, out),
            SVC_TLS_CLOSE => self.handle_tls_close(body, out),
            SVC_WORKER_SPAWN => self.handle_worker_spawn(body, out),
            SVC_WORKER_POST => self.handle_worker_post(body),
            SVC_WORKER_TERMINATE => self.handle_worker_terminate(body),
            SVC_OS_INFO => {
                self.handle_os_info(out);
                Ok(())
            }
            SVC_CHDIR => self.handle_chdir(body, out),
            SVC_REALPATH => self.handle_realpath(body, out),
            _ => Err(ServiceError::new(format!(
                "unknown host service opcode {op}"
            ))),
        };
        match res {
            Ok(()) => {
                if out.len() > MAX_SVC_REPLY_BYTES {
                    write_err_frame(out, "host service response exceeds maximum IPC frame size");
                }
            }
            Err(err) => write_err_frame(out, &err.0),
        }
    }
}

fn write_err_frame(out: &mut Vec<u8>, msg: &str) {
    out.clear();
    out.reserve(1 + msg.len());
    out.push(1);
    out.extend_from_slice(msg.as_bytes());
}
