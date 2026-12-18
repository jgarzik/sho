//! Pure-Rust host capability service broker for `shojs`.
//!
//! Runs alongside a `shojs` guest domain over a dedicated bounded IPC channel
//! pair (`svc_req` / `svc_rep`), providing audited pure-Rust compression
//! (`flate2` `rust_backend`), cryptography (RustCrypto), TLS 1.2/1.3
//! (`rustls` + in-repo pure-Rust `tls_provider` + `webpki-roots`), host OS stats,
//! and `node:worker_threads` SMP domain spawning without adding any C/`*-sys`
//! crates or ambient guest authority.

use std::collections::HashMap;
use std::fmt;
use std::io::{self, Cursor, Read, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use aes::cipher::{BlockDecryptMut, BlockEncryptMut, KeyIvInit, StreamCipher};
use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes128Gcm, Aes256Gcm};
use cbc::{Decryptor as CbcDecryptor, Encryptor as CbcEncryptor};
use chacha20poly1305::ChaCha20Poly1305;
use ctr::Ctr128BE;
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use flate2::Compression;
use flate2::read::{DeflateDecoder, GzDecoder, ZlibDecoder};
use flate2::write::{DeflateEncoder, GzEncoder, ZlibEncoder};
use hkdf::Hkdf;
use hmac::{Hmac, Mac};
use md5::Md5;
use rand_core::OsRng;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::CryptoProvider;
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{
    ClientConfig, ClientConnection, DigitallySignedStruct, RootCertStore, ServerConfig,
    ServerConnection, SignatureScheme,
};
use sha1::Sha1;
use sha2::{Digest, Sha256, Sha384, Sha512};
use shoken::{ChannelEndpoint, DomainHandle, Kernel};
use x25519_dalek::{PublicKey as X25519Public, StaticSecret as X25519Secret};

use crate::cli::JsModules;
use crate::sandbox::{SandboxPolicy, normalize_lexical_path};

/// Maximum uncompressed/compressed payload produced by a single `zlib` call
/// (15 MiB, strictly within the 16 MiB `svc_rep` IPC channel frame limit).
const MAX_ZLIB_OUTPUT_BYTES: usize = 15 * 1024 * 1024;
/// Maximum response frame size sent on `svc_rep` (16 MiB).
const MAX_SVC_REPLY_BYTES: usize = 16 * 1024 * 1024;
/// Maximum PBKDF2 iteration count permitted per host service call.
const MAX_PBKDF2_ITERATIONS: u32 = 1_000_000;
/// Maximum derived key length for KDF operations.
const MAX_KDF_KEYLEN: usize = 1024;
/// Maximum scrypt work memory (`128 * N * r * p <= 64 MiB`).
const MAX_SCRYPT_MEMORY_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum concurrent TLS sessions per domain.
const MAX_TLS_SESSIONS: usize = 512;
/// Maximum concurrent streaming zlib sessions per domain.
const MAX_ZLIB_SESSIONS: usize = 256;
/// Maximum concurrent worker threads across the entire process tree.
const MAX_WORKERS: usize = 32;
/// Default rustls plaintext buffer cap (4 MiB) so pre-handshake writes >64 KiB
/// succeed while bounding host memory per session.
const TLS_BUFFER_LIMIT_BYTES: usize = 4 * 1024 * 1024;
/// Maximum bytes accumulated per `plain_out` / `cipher_out` buffer in a single
/// `handle_tls_feed` call (4 MiB each, strictly bounded well inside 16 MiB IPC).
const MAX_TLS_FEED_OUTPUT_BYTES: usize = 4 * 1024 * 1024;
/// Bounded per-worker outbound message queue depth.
const MAX_WORKER_OUTBOUND_QUEUE: usize = 1024;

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

/// Cached process-wide WebPKI trust store built once on first TLS client use.
fn default_root_certs() -> Arc<RootCertStore> {
    static STORE: OnceLock<Arc<RootCertStore>> = OnceLock::new();
    Arc::clone(STORE.get_or_init(|| {
        let mut roots = RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        Arc::new(roots)
    }))
}

/// Typed host service error converted into an error IPC frame at the broker boundary.
#[derive(Debug)]
struct ServiceError(String);

impl ServiceError {
    fn new(msg: impl Into<String>) -> Self {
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
struct SessionTable<T> {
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

    fn check_capacity(&self) -> Result<(), ServiceError> {
        if self.entries.len() >= self.max_entries {
            return Err(ServiceError::new(self.limit_err));
        }
        Ok(())
    }

    fn insert(&mut self, value: T) -> Result<u32, ServiceError> {
        self.check_capacity()?;
        let mut id = self.next_id;
        while id == 0 || self.entries.contains_key(&id) {
            id = id.wrapping_add(1);
        }
        self.next_id = id.wrapping_add(1).max(1);
        self.entries.insert(id, value);
        Ok(id)
    }

    fn get_mut(&mut self, id: u32) -> Option<&mut T> {
        self.entries.get_mut(&id)
    }

    fn remove(&mut self, id: u32) -> Option<T> {
        self.entries.remove(&id)
    }
}

#[derive(Debug)]
struct NoCertVerify {
    provider: Arc<CryptoProvider>,
}

impl ServerCertVerifier for NoCertVerify {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

enum TlsSession {
    Client(Box<ClientConnection>),
    Server(Box<ServerConnection>),
}

macro_rules! delegate_tls {
    ($self:expr, $var:ident => $body:expr) => {
        match $self {
            Self::Client($var) => $body,
            Self::Server($var) => $body,
        }
    };
}

impl TlsSession {
    fn read_tls(&mut self, rd: &mut dyn Read) -> io::Result<usize> {
        delegate_tls!(self, c => c.read_tls(rd))
    }

    fn process_new_packets(&mut self) -> Result<rustls::IoState, rustls::Error> {
        delegate_tls!(self, c => c.process_new_packets())
    }

    fn write_plain_some(&mut self, data: &[u8]) -> io::Result<usize> {
        delegate_tls!(self, c => c.writer().write(data))
    }

    fn set_buffer_limit(&mut self, limit: Option<usize>) {
        delegate_tls!(self, c => c.set_buffer_limit(limit))
    }

    fn is_handshaking(&self) -> bool {
        delegate_tls!(self, c => c.is_handshaking())
    }

    fn send_close_notify(&mut self) {
        delegate_tls!(self, c => c.send_close_notify())
    }

    fn wants_write(&self) -> bool {
        delegate_tls!(self, c => c.wants_write())
    }

    fn drain_tls_output(&mut self, out: &mut Vec<u8>, limit: usize) -> Result<(), ServiceError> {
        let mut sink = BoundedSink::new(limit.saturating_sub(out.len()));
        while self.wants_write() {
            let n = delegate_tls!(self, c => c.write_tls(&mut sink))
                .map_err(|e| ServiceError::new(format!("tls write_tls error: {e}")))?;
            if n == 0 {
                break;
            }
        }
        out.extend_from_slice(&sink.buf);
        Ok(())
    }

    fn read_plain_bounded(
        &mut self,
        out: &mut Vec<u8>,
        limit: usize,
    ) -> Result<bool, ServiceError> {
        let mut tmp = [0u8; 16 * 1024];
        loop {
            let res = delegate_tls!(self, c => c.reader().read(&mut tmp));
            match res {
                Ok(0) => return Ok(true),
                Ok(n) => {
                    if out.len().saturating_add(n) > limit {
                        return Err(ServiceError::new(
                            "tls plaintext output exceeds 4 MiB feed limit",
                        ));
                    }
                    out.extend_from_slice(&tmp[..n]);
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(false),
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(true),
                Err(e) => return Err(ServiceError::new(format!("tls plain read error: {e}"))),
            }
        }
    }
}

/// Bounded `Vec<u8>` sink preventing single-call decompression/compression bombs.
struct BoundedSink {
    buf: Vec<u8>,
    limit: usize,
}

impl BoundedSink {
    fn new(limit: usize) -> Self {
        Self {
            buf: Vec::new(),
            limit,
        }
    }

    fn take(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.buf)
    }

    fn clear(&mut self) {
        self.buf.clear();
    }
}

impl Write for BoundedSink {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.buf.len().saturating_add(data.len()) > self.limit {
            self.buf.clear();
            return Err(io::Error::other("output exceeds safety limit"));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

enum ZlibStreamSession {
    GzEnc(Box<GzEncoder<BoundedSink>>),
    GzDec(Box<flate2::write::GzDecoder<BoundedSink>>),
    ZlibEnc(Box<ZlibEncoder<BoundedSink>>),
    ZlibDec(Box<flate2::write::ZlibDecoder<BoundedSink>>),
    DeflateEnc(Box<DeflateEncoder<BoundedSink>>),
    DeflateDec(Box<flate2::write::DeflateDecoder<BoundedSink>>),
}

macro_rules! delegate_zlib_stream {
    ($self:expr, $s:pat_param, $op_label:ident => $body:expr) => {
        match $self {
            Self::GzEnc($s) => {
                let $op_label = "zlib write error";
                $body
            }
            Self::GzDec($s) => {
                let $op_label = "zlib decompress error";
                $body
            }
            Self::ZlibEnc($s) => {
                let $op_label = "zlib write error";
                $body
            }
            Self::ZlibDec($s) => {
                let $op_label = "zlib decompress error";
                $body
            }
            Self::DeflateEnc($s) => {
                let $op_label = "zlib write error";
                $body
            }
            Self::DeflateDec($s) => {
                let $op_label = "zlib decompress error";
                $body
            }
        }
    };
}

impl ZlibStreamSession {
    fn open(mode: u8, level: Compression) -> Result<Self, ServiceError> {
        let sink = BoundedSink::new(MAX_ZLIB_OUTPUT_BYTES);
        match mode {
            0 => Ok(Self::GzEnc(Box::new(GzEncoder::new(sink, level)))),
            1 => Ok(Self::GzDec(Box::new(flate2::write::GzDecoder::new(sink)))),
            2 => Ok(Self::ZlibEnc(Box::new(ZlibEncoder::new(sink, level)))),
            3 => Ok(Self::ZlibDec(Box::new(flate2::write::ZlibDecoder::new(
                sink,
            )))),
            4 => Ok(Self::DeflateEnc(Box::new(DeflateEncoder::new(sink, level)))),
            5 => Ok(Self::DeflateDec(Box::new(
                flate2::write::DeflateDecoder::new(sink),
            ))),
            _ => Err(ServiceError::new(format!("unsupported zlib mode {mode}"))),
        }
    }

    fn feed(&mut self, chunk: &[u8]) -> Result<Vec<u8>, ServiceError> {
        delegate_zlib_stream!(self, s, label => {
            if let Err(e) = s.write_all(chunk) {
                s.get_mut().clear();
                return Err(ServiceError::new(format!("{label}: {e}")));
            }
            Ok(s.get_mut().take())
        })
    }

    fn finish(self, tail: &[u8]) -> Result<Vec<u8>, ServiceError> {
        delegate_zlib_stream!(self, mut s, label => {
            if !tail.is_empty()
                && let Err(e) = s.write_all(tail)
            {
                s.get_mut().clear();
                return Err(ServiceError::new(format!("{label}: {e}")));
            }
            s.finish()
                .map(|sink| sink.buf)
                .map_err(|e| ServiceError::new(format!("zlib finish error: {e}")))
        })
    }
}

/// RAII lease on the process-wide `active_workers` slot. Dropping the lease
/// always decrements `active_workers` exactly once.
pub(crate) struct ActiveWorkerLease {
    counter: Arc<AtomicUsize>,
}

impl ActiveWorkerLease {
    fn try_acquire(counter: &Arc<AtomicUsize>, max: usize) -> Option<Self> {
        let prev = counter.fetch_add(1, Ordering::AcqRel);
        if prev >= max {
            counter.fetch_sub(1, Ordering::AcqRel);
            return None;
        }
        Some(Self {
            counter: Arc::clone(counter),
        })
    }
}

impl Drop for ActiveWorkerLease {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

/// RAII handle owning a spawned `node:worker_threads` domain and all of its
/// host-side helper threads so every thread is deterministically joined on
/// worker completion, explicit `terminate()`, or parent domain shutdown.
struct SpawnedWorker {
    to_worker_queue: Option<mpsc::SyncSender<Vec<u8>>>,
    domain: Option<DomainHandle>,
    tx_thread: Option<JoinHandle<()>>,
    driver_thread: Option<JoinHandle<()>>,
    finished: Arc<AtomicBool>,
}

impl SpawnedWorker {
    /// Cancels/joins the guest domain and its outbound `tx_thread` without
    /// blocking on `driver_thread` (which may be waiting for the parent domain
    /// to drain `evt_rx`).
    fn stop_domain_and_tx(&mut self, cancel: bool, domain_timeout: Duration) {
        self.to_worker_queue.take();
        if let Some(domain) = self.domain.take() {
            if cancel {
                domain.cancel();
            }
            let _ = domain.join_timeout(domain_timeout);
        }
        if let Some(th) = self.tx_thread.take() {
            let _ = th.join();
        }
    }

    fn shutdown(&mut self, cancel: bool, domain_timeout: Duration) {
        self.stop_domain_and_tx(cancel, domain_timeout);
        if let Some(th) = self.driver_thread.take() {
            let _ = th.join();
        }
    }
}

impl Drop for SpawnedWorker {
    fn drop(&mut self) {
        let still_running = !self.finished.load(Ordering::Acquire);
        self.shutdown(still_running, Duration::from_secs(2));
    }
}

/// Shared launch context allowing a running domain to spawn `node:worker_threads`
/// peer domains on the same `shoken::Kernel`.
#[derive(Clone)]
pub(crate) struct WorkerSpawnCtx {
    pub(crate) kernel: Arc<Kernel>,
    pub(crate) modules: JsModules,
    pub(crate) policy: SandboxPolicy,
    pub(crate) fuel: u64,
    pub(crate) conditions: Vec<String>,
    /// Process-wide active worker counter shared across the entire worker tree.
    pub(crate) active_workers: Arc<AtomicUsize>,
}

/// Per-domain host service state running on a lightweight broker thread until
/// the guest domain closes `svc_req_rx`.
pub(crate) struct HostServiceBroker {
    start: Instant,
    tls_sessions: SessionTable<TlsSession>,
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

fn shared_tls_provider() -> Arc<CryptoProvider> {
    static PROVIDER: OnceLock<Arc<CryptoProvider>> = OnceLock::new();
    Arc::clone(PROVIDER.get_or_init(|| Arc::new(crate::tls_provider::provider())))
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
            zlib_sessions: SessionTable::new(MAX_ZLIB_SESSIONS, "too many concurrent zlib streams"),
            workers: HashMap::new(),
            draining_workers: Vec::new(),
            next_worker_id: 1,
            spawn_ctx,
            parent_evt_tx,
            policy,
        }
    }

    /// Serves service requests from `req_rx`, sending responses on `rep_tx`,
    /// until the guest closes `req_rx`.
    pub(crate) fn run_loop(mut self, req_rx: ChannelEndpoint, rep_tx: ChannelEndpoint) {
        while let Ok(req) = req_rx.recv_blocking() {
            let mut resp = self.dispatch(&req);
            if resp.len() > MAX_SVC_REPLY_BYTES {
                resp = err_frame("host service response exceeds maximum IPC frame size");
            }
            if rep_tx.send_blocking(resp).is_err() {
                break;
            }
        }
        // Dropping `self.workers` and `self.draining_workers` triggers RAII
        // `SpawnedWorker::drop` on every remaining worker after the parent
        // domain has closed `svc_req` and `evt_rx`.
        self.workers.clear();
        self.draining_workers.clear();
    }

    fn dispatch(&mut self, req: &[u8]) -> Vec<u8> {
        let Some((hdr, body)) = req.split_at_checked(2) else {
            return err_frame("malformed service request");
        };
        let op = u16::from_le_bytes([hdr[0], hdr[1]]);
        let res = match op {
            SVC_ZLIB_OP => handle_zlib(body),
            SVC_ZLIB_OPEN => self.handle_zlib_open(body),
            SVC_ZLIB_FEED => self.handle_zlib_feed(body),
            SVC_ZLIB_CLOSE => self.handle_zlib_close(body),
            SVC_CRYPTO_HASH => handle_crypto_hash(body),
            SVC_CRYPTO_HMAC => handle_crypto_hmac(body),
            SVC_CRYPTO_PBKDF2 => handle_crypto_pbkdf2(body),
            SVC_CRYPTO_HKDF => handle_crypto_hkdf(body),
            SVC_CRYPTO_SCRYPT => handle_crypto_scrypt(body),
            SVC_CRYPTO_CIPHER => handle_crypto_cipher(body),
            SVC_CRYPTO_KEYGEN => handle_crypto_keygen(body),
            SVC_CRYPTO_SIGN => handle_crypto_sign(body),
            SVC_CRYPTO_VERIFY => handle_crypto_verify(body),
            SVC_CRYPTO_DH => handle_crypto_dh(body),
            SVC_TLS_CLIENT_NEW => self.handle_tls_client_new(body),
            SVC_TLS_SERVER_NEW => self.handle_tls_server_new(body),
            SVC_TLS_FEED => self.handle_tls_feed(body),
            SVC_TLS_CLOSE => self.handle_tls_close(body),
            SVC_WORKER_SPAWN => self.handle_worker_spawn(body),
            SVC_WORKER_POST => self.handle_worker_post(body),
            SVC_WORKER_TERMINATE => self.handle_worker_terminate(body),
            SVC_OS_INFO => Ok(self.handle_os_info()),
            SVC_CHDIR => self.handle_chdir(body),
            SVC_REALPATH => self.handle_realpath(body),
            _ => Err(ServiceError::new(format!(
                "unknown host service opcode {op}"
            ))),
        };
        match res {
            Ok(data) => ok_frame(&data),
            Err(err) => err_frame(&err.0),
        }
    }

    fn handle_tls_client_new(&mut self, body: &[u8]) -> Result<Vec<u8>, ServiceError> {
        self.tls_sessions.check_capacity()?;
        let mut r = SliceReader::new(body);
        let reject_unauth = r.read_u8()? != 0;
        let sni_str = std::str::from_utf8(r.read_len16_bytes()?)
            .map_err(|_| ServiceError::new("invalid UTF-8 SNI"))?
            .to_owned();
        let ca_pem = r.read_len32_bytes()?;
        let alpn_raw = r.read_len16_bytes()?;

        let mut config = if reject_unauth {
            let roots = if !ca_pem.is_empty() {
                // Pin strictly to the caller-supplied CA bundle (matching Node.js).
                let mut custom = RootCertStore::empty();
                let mut cursor = Cursor::new(ca_pem);
                for cert in rustls_pemfile::certs(&mut cursor) {
                    let cert =
                        cert.map_err(|e| ServiceError::new(format!("invalid CA PEM: {e}")))?;
                    custom
                        .add(cert)
                        .map_err(|e| ServiceError::new(format!("failed to add CA cert: {e}")))?;
                }
                Arc::new(custom)
            } else {
                default_root_certs()
            };
            let provider = shared_tls_provider();
            ClientConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .map_err(|e| ServiceError::new(format!("tls config error: {e}")))?
                .with_root_certificates(roots)
                .with_no_client_auth()
        } else {
            let provider = shared_tls_provider();
            ClientConfig::builder_with_provider(Arc::clone(&provider))
                .with_safe_default_protocol_versions()
                .map_err(|e| ServiceError::new(format!("tls config error: {e}")))?
                .dangerous()
                .with_custom_certificate_verifier(Arc::new(NoCertVerify { provider }))
                .with_no_client_auth()
        };
        if !alpn_raw.is_empty() {
            config.alpn_protocols = parse_alpn_protocols(alpn_raw);
        }
        let server_name = ServerName::try_from(sni_str)
            .map_err(|_| ServiceError::new("invalid TLS servername/SNI"))?;
        let conn = ClientConnection::new(Arc::new(config), server_name)
            .map_err(|e| ServiceError::new(format!("tls client init failed: {e}")))?;
        let mut sess = TlsSession::Client(Box::new(conn));
        sess.set_buffer_limit(Some(TLS_BUFFER_LIMIT_BYTES));
        let id = self.tls_sessions.insert(sess)?;
        Ok(id.to_le_bytes().to_vec())
    }

    fn handle_tls_server_new(&mut self, body: &[u8]) -> Result<Vec<u8>, ServiceError> {
        self.tls_sessions.check_capacity()?;
        let mut r = SliceReader::new(body);
        let cert_pem = r.read_len32_bytes()?;
        let key_pem = r.read_len32_bytes()?;
        let alpn_raw = r.read_len16_bytes()?;

        let mut cert_cur = Cursor::new(cert_pem);
        let certs: Vec<CertificateDer<'static>> = rustls_pemfile::certs(&mut cert_cur)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| ServiceError::new(format!("invalid server certificate PEM: {e}")))?;
        if certs.is_empty() {
            return Err(ServiceError::new(
                "no certificates found in server cert PEM",
            ));
        }
        let mut key_cur = Cursor::new(key_pem);
        let key = rustls_pemfile::private_key(&mut key_cur)
            .map_err(|e| ServiceError::new(format!("invalid server private key PEM: {e}")))?
            .ok_or_else(|| ServiceError::new("no private key found in PEM"))?;

        let mut config = ServerConfig::builder_with_provider(shared_tls_provider())
            .with_safe_default_protocol_versions()
            .map_err(|e| ServiceError::new(format!("tls server config error: {e}")))?
            .with_no_client_auth()
            .with_single_cert(certs, key)
            .map_err(|e| ServiceError::new(format!("tls server cert/key mismatch: {e}")))?;
        if !alpn_raw.is_empty() {
            config.alpn_protocols = parse_alpn_protocols(alpn_raw);
        }
        let conn = ServerConnection::new(Arc::new(config))
            .map_err(|e| ServiceError::new(format!("tls server init failed: {e}")))?;
        let mut sess = TlsSession::Server(Box::new(conn));
        sess.set_buffer_limit(Some(TLS_BUFFER_LIMIT_BYTES));
        let id = self.tls_sessions.insert(sess)?;
        Ok(id.to_le_bytes().to_vec())
    }

    fn handle_tls_feed(&mut self, body: &[u8]) -> Result<Vec<u8>, ServiceError> {
        let mut r = SliceReader::new(body);
        let id = r.read_u32()?;
        let plain_in = r.read_len32_bytes()?;
        let cipher_in = r.read_len32_bytes()?;

        let sess = self
            .tls_sessions
            .get_mut(id)
            .ok_or_else(|| ServiceError::new("unknown TLS session handle"))?;

        let mut plain_out = Vec::new();
        let mut peer_eof = false;

        if !cipher_in.is_empty() {
            let mut cur = Cursor::new(cipher_in);
            while (cur.position() as usize) < cipher_in.len() {
                let n = sess
                    .read_tls(&mut cur)
                    .map_err(|e| ServiceError::new(format!("tls read_tls error: {e}")))?;
                if n == 0 {
                    break;
                }
                sess.process_new_packets()
                    .map_err(|e| ServiceError::new(format!("tls handshake/decrypt error: {e}")))?;
                if sess.read_plain_bounded(&mut plain_out, MAX_TLS_FEED_OUTPUT_BYTES)? {
                    peer_eof = true;
                }
            }
        }
        let mut cipher_out = Vec::new();
        sess.drain_tls_output(&mut cipher_out, MAX_TLS_FEED_OUTPUT_BYTES)?;
        if !plain_in.is_empty() {
            let mut off = 0usize;
            while off < plain_in.len() {
                let written = sess
                    .write_plain_some(&plain_in[off..])
                    .map_err(|e| ServiceError::new(format!("tls plain write error: {e}")))?;
                off += written;
                sess.drain_tls_output(&mut cipher_out, MAX_TLS_FEED_OUTPUT_BYTES)?;
                if written == 0 {
                    return Err(ServiceError::new(
                        "tls plain write error: buffer limit exceeded",
                    ));
                }
            }
        }
        sess.drain_tls_output(&mut cipher_out, MAX_TLS_FEED_OUTPUT_BYTES)?;

        let handshake_done = u8::from(!sess.is_handshaking());
        let mut out = Vec::with_capacity(10 + plain_out.len() + cipher_out.len());
        out.push(handshake_done);
        out.push(u8::from(peer_eof));
        out.extend_from_slice(&(plain_out.len() as u32).to_le_bytes());
        out.extend_from_slice(&plain_out);
        out.extend_from_slice(&(cipher_out.len() as u32).to_le_bytes());
        out.extend_from_slice(&cipher_out);
        Ok(out)
    }

    fn handle_tls_close(&mut self, body: &[u8]) -> Result<Vec<u8>, ServiceError> {
        let mut r = SliceReader::new(body);
        let id = r.read_u32()?;
        let mut cipher_out = Vec::new();
        if let Some(mut sess) = self.tls_sessions.remove(id) {
            sess.send_close_notify();
            let _ = sess.drain_tls_output(&mut cipher_out, MAX_TLS_FEED_OUTPUT_BYTES);
        }
        Ok(cipher_out)
    }

    fn reap_finished_workers(&mut self) {
        let mut still_draining = Vec::new();
        for mut w in self.draining_workers.drain(..) {
            if w.finished.load(Ordering::Acquire) {
                w.shutdown(false, Duration::from_millis(50));
            } else {
                still_draining.push(w);
            }
        }
        self.draining_workers = still_draining;

        let done_ids: Vec<u32> = self
            .workers
            .iter()
            .filter_map(|(&id, w)| w.finished.load(Ordering::Acquire).then_some(id))
            .collect();
        for id in done_ids {
            if let Some(mut w) = self.workers.remove(&id) {
                w.shutdown(false, Duration::from_millis(50));
            }
        }
    }

    fn handle_zlib_open(&mut self, body: &[u8]) -> Result<Vec<u8>, ServiceError> {
        self.zlib_sessions.check_capacity()?;
        let mut r = SliceReader::new(body);
        let mode = r.read_u8()?;
        let level_u8 = r.read_u8()?;
        let level = Compression::new(u32::from(level_u8.min(9)));
        let sess = ZlibStreamSession::open(mode, level)?;
        let id = self.zlib_sessions.insert(sess)?;
        Ok(id.to_le_bytes().to_vec())
    }

    fn handle_zlib_feed(&mut self, body: &[u8]) -> Result<Vec<u8>, ServiceError> {
        let mut r = SliceReader::new(body);
        let id = r.read_u32()?;
        let finish = r.read_u8()? != 0;
        let chunk = r.read_rest();
        if finish {
            let sess = self
                .zlib_sessions
                .remove(id)
                .ok_or_else(|| ServiceError::new(format!("unknown zlib session {id}")))?;
            sess.finish(chunk)
        } else {
            let sess = self
                .zlib_sessions
                .get_mut(id)
                .ok_or_else(|| ServiceError::new(format!("unknown zlib session {id}")))?;
            sess.feed(chunk)
        }
    }

    fn handle_zlib_close(&mut self, body: &[u8]) -> Result<Vec<u8>, ServiceError> {
        let mut r = SliceReader::new(body);
        let id = r.read_u32()?;
        self.zlib_sessions.remove(id);
        Ok(Vec::new())
    }

    fn handle_worker_spawn(&mut self, body: &[u8]) -> Result<Vec<u8>, ServiceError> {
        self.reap_finished_workers();
        let Some(ctx) = self.spawn_ctx.clone() else {
            return Err(ServiceError::new(
                "worker_threads not enabled in this domain",
            ));
        };
        if self.workers.len() >= MAX_WORKERS {
            return Err(ServiceError::new(
                "maximum concurrent worker_threads limit exceeded",
            ));
        }
        let lease = ActiveWorkerLease::try_acquire(&ctx.active_workers, MAX_WORKERS)
            .ok_or_else(|| ServiceError::new("maximum concurrent worker_threads limit exceeded"))?;
        let Some(parent_evt) = self.parent_evt_tx.as_ref().and_then(|ep| ep.try_clone()) else {
            return Err(ServiceError::new("parent worker event channel unavailable"));
        };
        let mut r = SliceReader::new(body);
        let is_eval = r.read_u8()? != 0;
        let code_or_path = std::str::from_utf8(r.read_len32_bytes()?)
            .map_err(|_| ServiceError::new("invalid UTF-8 worker entrypoint"))?
            .to_owned();
        let worker_data_json = std::str::from_utf8(r.read_len32_bytes()?)
            .map_err(|_| ServiceError::new("invalid UTF-8 workerData"))?
            .to_owned();
        let worker_cwd = if !r.is_empty() {
            let cwd_bytes = r.read_len32_bytes()?;
            if cwd_bytes.is_empty() {
                None
            } else {
                Some(
                    std::str::from_utf8(cwd_bytes)
                        .map_err(|_| ServiceError::new("invalid UTF-8 worker cwd"))?
                        .to_owned(),
                )
            }
        } else {
            None
        };

        let mut worker_id = self.next_worker_id;
        while worker_id == 0 || self.workers.contains_key(&worker_id) {
            worker_id = worker_id.wrapping_add(1);
        }
        self.next_worker_id = worker_id.wrapping_add(1).max(1);

        let (to_worker_tx, from_parent_rx) = ctx.kernel.create_channel(64, 16 * 1024 * 1024);
        let (from_worker_tx, from_worker_rx) = ctx.kernel.create_channel(64, 16 * 1024 * 1024);

        // Spawn bounded host-side outbound message pump BEFORE launching the
        // worker domain so any failure here drops `lease` cleanly with no
        // running domain to tear down.
        let (to_worker_queue, to_worker_rx) =
            mpsc::sync_channel::<Vec<u8>>(MAX_WORKER_OUTBOUND_QUEUE);
        let tx_thread = std::thread::Builder::new()
            .name(format!("shojs-worker-tx-{worker_id}"))
            .spawn(move || {
                while let Ok(msg) = to_worker_rx.recv() {
                    if to_worker_tx.send_blocking(msg).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| ServiceError::new(format!("failed to spawn worker sender: {e}")))?;

        let launched = match crate::runner::spawn_worker_domain(
            ctx,
            worker_id,
            is_eval,
            code_or_path,
            worker_data_json,
            worker_cwd,
            from_parent_rx,
            from_worker_tx,
            from_worker_rx,
            parent_evt,
            lease,
        ) {
            Ok(h) => h,
            Err(e) => {
                drop(to_worker_queue);
                let _ = tx_thread.join();
                return Err(ServiceError::new(e));
            }
        };

        self.workers.insert(
            worker_id,
            SpawnedWorker {
                to_worker_queue: Some(to_worker_queue),
                domain: Some(launched.domain),
                tx_thread: Some(tx_thread),
                driver_thread: Some(launched.driver_thread),
                finished: launched.finished,
            },
        );
        Ok(worker_id.to_le_bytes().to_vec())
    }

    fn handle_worker_post(&mut self, body: &[u8]) -> Result<Vec<u8>, ServiceError> {
        self.reap_finished_workers();
        let mut r = SliceReader::new(body);
        let worker_id = r.read_u32()?;
        let msg = r.read_rest();
        let w = self
            .workers
            .get(&worker_id)
            .ok_or_else(|| ServiceError::new(format!("unknown worker id {worker_id}")))?;
        let tx = w
            .to_worker_queue
            .as_ref()
            .ok_or_else(|| ServiceError::new("worker postMessage failed: worker channel closed"))?;
        tx.try_send(msg.to_vec()).map_err(|e| match e {
            mpsc::TrySendError::Full(_) => {
                ServiceError::new("worker postMessage failed: outbound queue full")
            }
            mpsc::TrySendError::Disconnected(_) => {
                ServiceError::new("worker postMessage failed: worker channel closed")
            }
        })?;
        Ok(Vec::new())
    }

    fn handle_worker_terminate(&mut self, body: &[u8]) -> Result<Vec<u8>, ServiceError> {
        self.reap_finished_workers();
        let mut r = SliceReader::new(body);
        let worker_id = r.read_u32()?;
        if let Some(mut w) = self.workers.remove(&worker_id) {
            w.stop_domain_and_tx(true, Duration::from_secs(2));
            if w.finished.load(Ordering::Acquire) {
                w.shutdown(false, Duration::from_millis(50));
            } else {
                self.draining_workers.push(w);
            }
        }
        Ok(Vec::new())
    }

    fn handle_os_info(&self) -> Vec<u8> {
        let pid = std::process::id();
        // SAFETY: `getppid`, `getuid`, `getgid` are trivial read-only Linux syscalls.
        let (ppid, uid, gid) = unsafe { (libc::getppid() as u32, libc::getuid(), libc::getgid()) };
        let hostname = read_hostname();
        let homedir = if self.policy.allows_env("HOME") {
            std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_owned())
        } else {
            String::new()
        };
        let tmpdir = if self.policy.allows_env("TMPDIR") {
            std::env::temp_dir().to_string_lossy().into_owned()
        } else {
            "/tmp".to_owned()
        };
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(1);
        let (totalmem, freemem, sys_uptime_sec) = read_sysinfo();
        let rss_bytes = read_proc_rss_bytes();
        let hrtime_ns = self.start.elapsed().as_nanos().min(u64::MAX as u128) as u64;

        format!(
            "{{\"pid\":{pid},\"ppid\":{ppid},\"uid\":{uid},\"gid\":{gid},\"cpus\":{cpus},\"totalmem\":{totalmem},\"freemem\":{freemem},\"uptime\":{sys_uptime_sec},\"rss\":{rss_bytes},\"hrtimeNs\":{hrtime_ns},\"hostname\":{},\"homedir\":{},\"tmpdir\":{}}}",
            json_escape_str(&hostname),
            json_escape_str(&homedir),
            json_escape_str(&tmpdir),
        )
        .into_bytes()
    }

    fn handle_chdir(&self, body: &[u8]) -> Result<Vec<u8>, ServiceError> {
        if self.policy.deny_fs {
            return Err(ServiceError::new(
                "EPERM: filesystem access denied by sandbox policy",
            ));
        }
        let target =
            std::str::from_utf8(body).map_err(|_| ServiceError::new("invalid UTF-8 chdir path"))?;
        let p = std::path::Path::new(target);
        // Check lexical confinement BEFORE hitting the host filesystem so
        // `chdir` cannot act as an existence oracle outside `--allow-read`.
        if !self.policy.allows_read_lexical(&normalize_lexical_path(p)) {
            return Err(ServiceError::new(
                "EPERM: directory outside allowed read roots",
            ));
        }
        let canon = std::fs::canonicalize(p)
            .map_err(|e| ServiceError::new(format!("ENOENT: chdir failed: {e}")))?;
        if !canon.is_dir() {
            return Err(ServiceError::new("ENOTDIR: not a directory"));
        }
        if !self.policy.allows_read(&canon) {
            return Err(ServiceError::new(
                "EPERM: directory outside allowed read roots",
            ));
        }
        Ok(canon.to_string_lossy().into_owned().into_bytes())
    }

    fn handle_realpath(&self, body: &[u8]) -> Result<Vec<u8>, ServiceError> {
        if self.policy.deny_fs {
            return Err(ServiceError::new(
                "EACCES: filesystem access denied by sandbox policy",
            ));
        }
        let target = std::str::from_utf8(body)
            .map_err(|_| ServiceError::new("invalid UTF-8 realpath target"))?;
        let p = std::path::Path::new(target);
        if !self.policy.allows_read_lexical(&normalize_lexical_path(p)) {
            return Err(ServiceError::new("EACCES: path outside allowed read roots"));
        }
        let canon = std::fs::canonicalize(p)
            .map_err(|e| ServiceError::new(format!("ENOENT: realpath failed: {e}")))?;
        if !self.policy.allows_read(&canon) {
            return Err(ServiceError::new(
                "EACCES: resolved symlink escapes allowed read roots",
            ));
        }
        Ok(canon.to_string_lossy().into_owned().into_bytes())
    }
}

fn parse_alpn_protocols(raw: &[u8]) -> Vec<Vec<u8>> {
    raw.split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_vec())
        .collect()
}

fn ok_frame(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + payload.len());
    out.push(0);
    out.extend_from_slice(payload);
    out
}

fn err_frame(msg: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + msg.len());
    out.push(1);
    out.extend_from_slice(msg.as_bytes());
    out
}

fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Panic-free cursor over a service request payload.
struct SliceReader<'a> {
    rest: &'a [u8],
}

impl<'a> SliceReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { rest: buf }
    }

    fn is_empty(&self) -> bool {
        self.rest.is_empty()
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], ServiceError> {
        let (head, tail) = self
            .rest
            .split_at_checked(n)
            .ok_or_else(|| ServiceError::new("unexpected EOF in service request"))?;
        self.rest = tail;
        Ok(head)
    }

    fn read_u8(&mut self) -> Result<u8, ServiceError> {
        let (&first, tail) = self
            .rest
            .split_first()
            .ok_or_else(|| ServiceError::new("unexpected EOF in service request"))?;
        self.rest = tail;
        Ok(first)
    }

    fn read_u16(&mut self) -> Result<u16, ServiceError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, ServiceError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_len8_str(&mut self) -> Result<&'a str, ServiceError> {
        let n = usize::from(self.read_u8()?);
        std::str::from_utf8(self.read_bytes(n)?)
            .map_err(|_| ServiceError::new("invalid UTF-8 string"))
    }

    fn read_len16_bytes(&mut self) -> Result<&'a [u8], ServiceError> {
        let n = usize::from(self.read_u16()?);
        self.read_bytes(n)
    }

    fn read_len32_bytes(&mut self) -> Result<&'a [u8], ServiceError> {
        let n = self.read_u32()? as usize;
        self.read_bytes(n)
    }

    fn read_rest(&mut self) -> &'a [u8] {
        std::mem::take(&mut self.rest)
    }
}

fn read_bounded<R: Read>(mut reader: R) -> Result<Vec<u8>, ServiceError> {
    let mut sink = BoundedSink::new(MAX_ZLIB_OUTPUT_BYTES);
    let mut chunk = [0u8; 16 * 1024];
    loop {
        let n = reader
            .read(&mut chunk)
            .map_err(|e| ServiceError::new(format!("zlib decompress error: {e}")))?;
        if n == 0 {
            return Ok(sink.buf);
        }
        sink.write_all(&chunk[..n])
            .map_err(|_| ServiceError::new("zlib output exceeds 15 MiB safety limit"))?;
    }
}

fn compress_bounded<E: Write>(
    mut enc: E,
    input: &[u8],
    label: &str,
    finish: impl FnOnce(E) -> io::Result<BoundedSink>,
) -> Result<Vec<u8>, ServiceError> {
    enc.write_all(input)
        .map_err(|e| ServiceError::new(format!("{label} write error: {e}")))?;
    finish(enc)
        .map(|sink| sink.buf)
        .map_err(|e| ServiceError::new(format!("{label} finish error: {e}")))
}

fn handle_zlib(body: &[u8]) -> Result<Vec<u8>, ServiceError> {
    let mut r = SliceReader::new(body);
    let mode = r.read_u8()?;
    let level_u8 = r.read_u8()?;
    let input = r.read_rest();
    let level = Compression::new(u32::from(level_u8.min(9)));
    let sink = BoundedSink::new(MAX_ZLIB_OUTPUT_BYTES);
    match mode {
        0 => compress_bounded(GzEncoder::new(sink, level), input, "gzip", |e| e.finish()),
        1 => read_bounded(GzDecoder::new(input)),
        2 => compress_bounded(ZlibEncoder::new(sink, level), input, "deflate", |e| {
            e.finish()
        }),
        3 => read_bounded(ZlibDecoder::new(input)),
        4 => compress_bounded(DeflateEncoder::new(sink, level), input, "deflateRaw", |e| {
            e.finish()
        }),
        5 => read_bounded(DeflateDecoder::new(input)),
        _ => Err(ServiceError::new(format!("unsupported zlib mode {mode}"))),
    }
}

fn normalize_hash_alg(alg: &str) -> String {
    alg.to_ascii_lowercase().replace('-', "")
}

fn handle_crypto_hash(body: &[u8]) -> Result<Vec<u8>, ServiceError> {
    let mut r = SliceReader::new(body);
    let alg = normalize_hash_alg(r.read_len8_str()?);
    let data = r.read_rest();
    match alg.as_str() {
        "md5" => Ok(Md5::digest(data).to_vec()),
        "sha1" => Ok(Sha1::digest(data).to_vec()),
        "sha256" => Ok(Sha256::digest(data).to_vec()),
        "sha384" => Ok(Sha384::digest(data).to_vec()),
        "sha512" => Ok(Sha512::digest(data).to_vec()),
        other => Err(ServiceError::new(format!(
            "Digest method not supported: {other}"
        ))),
    }
}

fn run_hmac<M: Mac + KeyInit>(key: &[u8], data: &[u8]) -> Result<Vec<u8>, ServiceError> {
    let mut mac =
        <M as Mac>::new_from_slice(key).map_err(|_| ServiceError::new("invalid hmac key"))?;
    mac.update(data);
    Ok(mac.finalize().into_bytes().to_vec())
}

fn handle_crypto_hmac(body: &[u8]) -> Result<Vec<u8>, ServiceError> {
    let mut r = SliceReader::new(body);
    let alg = normalize_hash_alg(r.read_len8_str()?);
    let key = r.read_len32_bytes()?;
    let data = r.read_rest();
    match alg.as_str() {
        "md5" => run_hmac::<Hmac<Md5>>(key, data),
        "sha1" => run_hmac::<Hmac<Sha1>>(key, data),
        "sha256" => run_hmac::<Hmac<Sha256>>(key, data),
        "sha384" => run_hmac::<Hmac<Sha384>>(key, data),
        "sha512" => run_hmac::<Hmac<Sha512>>(key, data),
        other => Err(ServiceError::new(format!(
            "HMAC digest not supported: {other}"
        ))),
    }
}

fn handle_crypto_pbkdf2(body: &[u8]) -> Result<Vec<u8>, ServiceError> {
    let mut r = SliceReader::new(body);
    let alg = normalize_hash_alg(r.read_len8_str()?);
    let iterations = r.read_u32()?;
    let keylen = r.read_u32()? as usize;
    if iterations == 0 || iterations > MAX_PBKDF2_ITERATIONS || keylen > MAX_KDF_KEYLEN {
        return Err(ServiceError::new("invalid pbkdf2 parameters"));
    }
    let password = r.read_len32_bytes()?;
    let salt = r.read_rest();
    let mut out = vec![0u8; keylen];
    match alg.as_str() {
        "sha1" => pbkdf2::pbkdf2_hmac::<Sha1>(password, salt, iterations, &mut out),
        "sha256" => pbkdf2::pbkdf2_hmac::<Sha256>(password, salt, iterations, &mut out),
        "sha384" => pbkdf2::pbkdf2_hmac::<Sha384>(password, salt, iterations, &mut out),
        "sha512" => pbkdf2::pbkdf2_hmac::<Sha512>(password, salt, iterations, &mut out),
        other => {
            return Err(ServiceError::new(format!(
                "PBKDF2 digest not supported: {other}"
            )));
        }
    }
    Ok(out)
}

fn handle_crypto_hkdf(body: &[u8]) -> Result<Vec<u8>, ServiceError> {
    let mut r = SliceReader::new(body);
    let alg = normalize_hash_alg(r.read_len8_str()?);
    let keylen = r.read_u32()? as usize;
    if keylen > 65_536 {
        return Err(ServiceError::new("invalid hkdf keylen"));
    }
    let ikm = r.read_len32_bytes()?;
    let salt = r.read_len32_bytes()?;
    let info = r.read_rest();
    let salt_opt = if salt.is_empty() { None } else { Some(salt) };
    let mut out = vec![0u8; keylen];
    match alg.as_str() {
        "sha256" => Hkdf::<Sha256>::new(salt_opt, ikm)
            .expand(info, &mut out)
            .map_err(|_| ServiceError::new("hkdf keylen too large"))?,
        "sha384" => Hkdf::<Sha384>::new(salt_opt, ikm)
            .expand(info, &mut out)
            .map_err(|_| ServiceError::new("hkdf keylen too large"))?,
        "sha512" => Hkdf::<Sha512>::new(salt_opt, ikm)
            .expand(info, &mut out)
            .map_err(|_| ServiceError::new("hkdf keylen too large"))?,
        "sha1" => Hkdf::<Sha1>::new(salt_opt, ikm)
            .expand(info, &mut out)
            .map_err(|_| ServiceError::new("hkdf keylen too large"))?,
        other => {
            return Err(ServiceError::new(format!(
                "HKDF digest not supported: {other}"
            )));
        }
    }
    Ok(out)
}

fn handle_crypto_scrypt(body: &[u8]) -> Result<Vec<u8>, ServiceError> {
    let mut r = SliceReader::new(body);
    let keylen = r.read_u32()? as usize;
    let n = r.read_u32()?;
    let block_size = r.read_u32()?;
    let parallel = r.read_u32()?;
    if keylen > MAX_KDF_KEYLEN || !n.is_power_of_two() || n < 2 || block_size == 0 || parallel == 0
    {
        return Err(ServiceError::new("invalid scrypt parameters"));
    }
    let work_mem = 128u64
        .saturating_mul(u64::from(n))
        .saturating_mul(u64::from(block_size))
        .saturating_mul(u64::from(parallel));
    if work_mem > MAX_SCRYPT_MEMORY_BYTES {
        return Err(ServiceError::new(
            "scrypt memory limit exceeded (max 64 MiB)",
        ));
    }
    let log_n = n.trailing_zeros() as u8;
    let password = r.read_len32_bytes()?;
    let salt = r.read_rest();
    let params = scrypt::Params::new(log_n, block_size, parallel, keylen)
        .map_err(|e| ServiceError::new(format!("invalid scrypt params: {e}")))?;
    let mut out = vec![0u8; keylen];
    scrypt::scrypt(password, salt, &params, &mut out)
        .map_err(|e| ServiceError::new(format!("scrypt failed: {e}")))?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run_aead<C>(
    encrypt: bool,
    alg: &str,
    key_len: usize,
    key: &[u8],
    iv: &[u8],
    aad: &[u8],
    tag: &[u8],
    data: &[u8],
) -> Result<Vec<u8>, ServiceError>
where
    C: Aead + KeyInit,
    aead::Nonce<C>: From<[u8; 12]>,
{
    if key.len() != key_len || iv.len() != 12 {
        return Err(ServiceError::new(format!(
            "{alg} requires {key_len}-byte key and 12-byte iv"
        )));
    }
    let cipher = C::new_from_slice(key).map_err(|_| ServiceError::new("invalid key"))?;
    let iv_arr: [u8; 12] = iv
        .try_into()
        .map_err(|_| ServiceError::new("invalid 12-byte iv"))?;
    let nonce: aead::Nonce<C> = iv_arr.into();
    if encrypt {
        let ct_tag = cipher
            .encrypt(&nonce, Payload { msg: data, aad })
            .map_err(|_| ServiceError::new(format!("{alg} encrypt failed")))?;
        let split = ct_tag
            .len()
            .checked_sub(16)
            .ok_or_else(|| ServiceError::new(format!("{alg} encrypt tag missing")))?;
        let mut out = Vec::with_capacity(ct_tag.len());
        out.extend_from_slice(&ct_tag[split..]);
        out.extend_from_slice(&ct_tag[..split]);
        Ok(out)
    } else {
        if tag.len() != 16 {
            return Err(ServiceError::new(format!(
                "{alg} decrypt requires 16-byte auth tag"
            )));
        }
        let mut combined = Vec::with_capacity(data.len() + 16);
        combined.extend_from_slice(data);
        combined.extend_from_slice(tag);
        cipher
            .decrypt(
                &nonce,
                Payload {
                    msg: &combined,
                    aad,
                },
            )
            .map_err(|_| ServiceError::new("Unsupported state or unable to authenticate data"))
    }
}

fn handle_crypto_cipher(body: &[u8]) -> Result<Vec<u8>, ServiceError> {
    let mut r = SliceReader::new(body);
    let encrypt = r.read_u8()? != 0;
    let alg = r.read_len8_str()?.to_ascii_lowercase();
    let key = r.read_len32_bytes()?;
    let iv = r.read_len32_bytes()?;
    let aad = r.read_len32_bytes()?;
    let tag = r.read_len32_bytes()?;
    let data = r.read_rest();

    match alg.as_str() {
        "aes-128-gcm" => run_aead::<Aes128Gcm>(encrypt, "aes-128-gcm", 16, key, iv, aad, tag, data),
        "aes-256-gcm" => run_aead::<Aes256Gcm>(encrypt, "aes-256-gcm", 32, key, iv, aad, tag, data),
        "chacha20-poly1305" => {
            run_aead::<ChaCha20Poly1305>(encrypt, "chacha20-poly1305", 32, key, iv, aad, tag, data)
        }
        "aes-128-cbc" => run_aes_cbc::<aes::Aes128>(encrypt, key, iv, data, 16),
        "aes-192-cbc" => run_aes_cbc::<aes::Aes192>(encrypt, key, iv, data, 24),
        "aes-256-cbc" => run_aes_cbc::<aes::Aes256>(encrypt, key, iv, data, 32),
        "aes-128-ctr" => run_stream_cipher::<Ctr128BE<aes::Aes128>>(key, iv, data, 16),
        "aes-192-ctr" => run_stream_cipher::<Ctr128BE<aes::Aes192>>(key, iv, data, 24),
        "aes-256-ctr" => run_stream_cipher::<Ctr128BE<aes::Aes256>>(key, iv, data, 32),
        other => Err(ServiceError::new(format!("Unknown cipher: {other}"))),
    }
}

fn run_aes_cbc<C>(
    encrypt: bool,
    key: &[u8],
    iv: &[u8],
    data: &[u8],
    key_len: usize,
) -> Result<Vec<u8>, ServiceError>
where
    C: aes::cipher::BlockCipher + aes::cipher::BlockEncrypt + aes::cipher::BlockDecrypt + KeyInit,
    CbcEncryptor<C>: KeyIvInit,
    CbcDecryptor<C>: KeyIvInit,
{
    if key.len() != key_len || iv.len() != 16 {
        return Err(ServiceError::new("invalid AES-CBC key or iv length"));
    }
    if encrypt {
        let enc = CbcEncryptor::<C>::new_from_slices(key, iv)
            .map_err(|_| ServiceError::new("invalid AES-CBC key/iv"))?;
        let mut buf = vec![0u8; data.len() + 16];
        buf[..data.len()].copy_from_slice(data);
        let out_len = enc
            .encrypt_padded_mut::<aes::cipher::block_padding::Pkcs7>(&mut buf, data.len())
            .map_err(|_| ServiceError::new("AES-CBC pad error"))?
            .len();
        buf.truncate(out_len);
        Ok(buf)
    } else {
        let dec = CbcDecryptor::<C>::new_from_slices(key, iv)
            .map_err(|_| ServiceError::new("invalid AES-CBC key/iv"))?;
        let mut buf = data.to_vec();
        let out_len = dec
            .decrypt_padded_mut::<aes::cipher::block_padding::Pkcs7>(&mut buf)
            .map_err(|_| ServiceError::new("bad decrypt (invalid PKCS#7 padding)"))?
            .len();
        buf.truncate(out_len);
        Ok(buf)
    }
}

fn run_stream_cipher<S: KeyIvInit + StreamCipher>(
    key: &[u8],
    iv: &[u8],
    data: &[u8],
    key_len: usize,
) -> Result<Vec<u8>, ServiceError> {
    if key.len() != key_len || iv.len() != 16 {
        return Err(ServiceError::new("invalid AES-CTR key or iv length"));
    }
    let mut cipher =
        S::new_from_slices(key, iv).map_err(|_| ServiceError::new("invalid AES-CTR key/iv"))?;
    let mut out = data.to_vec();
    cipher.apply_keystream(&mut out);
    Ok(out)
}

fn handle_crypto_keygen(body: &[u8]) -> Result<Vec<u8>, ServiceError> {
    let mut r = SliceReader::new(body);
    let kind = r.read_u8()?;
    match kind {
        0 => {
            let sk = SigningKey::generate(&mut OsRng);
            let vk = sk.verifying_key();
            let mut out = Vec::with_capacity(72);
            out.extend_from_slice(&32u32.to_le_bytes());
            out.extend_from_slice(&sk.to_bytes());
            out.extend_from_slice(&32u32.to_le_bytes());
            out.extend_from_slice(&vk.to_bytes());
            Ok(out)
        }
        1 => {
            let sk = X25519Secret::random_from_rng(OsRng);
            let pk = X25519Public::from(&sk);
            let mut out = Vec::with_capacity(72);
            out.extend_from_slice(&32u32.to_le_bytes());
            out.extend_from_slice(&sk.to_bytes());
            out.extend_from_slice(&32u32.to_le_bytes());
            out.extend_from_slice(pk.as_bytes());
            Ok(out)
        }
        _ => Err(ServiceError::new(format!("unsupported keygen kind {kind}"))),
    }
}

fn handle_crypto_sign(body: &[u8]) -> Result<Vec<u8>, ServiceError> {
    let mut r = SliceReader::new(body);
    let kind = r.read_u8()?;
    if kind != 0 {
        return Err(ServiceError::new("only Ed25519 signing is supported"));
    }
    let priv_bytes = r.read_len32_bytes()?;
    let data = r.read_rest();
    let arr: [u8; 32] = priv_bytes
        .try_into()
        .map_err(|_| ServiceError::new("Ed25519 private key must be 32 bytes"))?;
    let sk = SigningKey::from_bytes(&arr);
    Ok(sk.sign(data).to_bytes().to_vec())
}

fn handle_crypto_verify(body: &[u8]) -> Result<Vec<u8>, ServiceError> {
    let mut r = SliceReader::new(body);
    let kind = r.read_u8()?;
    if kind != 0 {
        return Err(ServiceError::new("only Ed25519 verification is supported"));
    }
    let pub_bytes = r.read_len32_bytes()?;
    let sig_bytes = r.read_len32_bytes()?;
    let data = r.read_rest();
    let pk_arr: [u8; 32] = pub_bytes
        .try_into()
        .map_err(|_| ServiceError::new("Ed25519 public key must be 32 bytes"))?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| ServiceError::new("Ed25519 signature must be 64 bytes"))?;
    let vk = VerifyingKey::from_bytes(&pk_arr)
        .map_err(|_| ServiceError::new("invalid Ed25519 public key"))?;
    let sig = Signature::from_bytes(&sig_arr);
    Ok(vec![u8::from(vk.verify_strict(data, &sig).is_ok())])
}

fn handle_crypto_dh(body: &[u8]) -> Result<Vec<u8>, ServiceError> {
    let mut r = SliceReader::new(body);
    let kind = r.read_u8()?;
    if kind != 1 {
        return Err(ServiceError::new("only X25519 key agreement is supported"));
    }
    let priv_bytes = r.read_len32_bytes()?;
    let pub_bytes = r.read_rest();
    let sk_arr: [u8; 32] = priv_bytes
        .try_into()
        .map_err(|_| ServiceError::new("X25519 private key must be 32 bytes"))?;
    let pk_arr: [u8; 32] = pub_bytes
        .try_into()
        .map_err(|_| ServiceError::new("X25519 public key must be 32 bytes"))?;
    let sk = X25519Secret::from(sk_arr);
    let pk = X25519Public::from(pk_arr);
    Ok(sk.diffie_hellman(&pk).as_bytes().to_vec())
}

fn read_hostname() -> String {
    let mut buf = [0u8; 256];
    // SAFETY: Valid writable stack buffer for `gethostname`.
    if unsafe { libc::gethostname(buf.as_mut_ptr().cast::<libc::c_char>(), buf.len()) } == 0 {
        let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..len]).into_owned()
    } else {
        "localhost".to_owned()
    }
}

fn read_sysinfo() -> (u64, u64, u64) {
    // SAFETY: `libc::sysinfo` is POD and initialized by Linux syscall.
    let mut info: libc::sysinfo = unsafe { std::mem::zeroed() };
    if unsafe { libc::sysinfo(&raw mut info) } == 0 {
        let unit = u64::from(info.mem_unit.max(1));
        let total = info.totalram.saturating_mul(unit);
        let free = info.freeram.saturating_mul(unit);
        let uptime = info.uptime.max(0) as u64;
        (total, free, uptime)
    } else {
        (0, 0, 0)
    }
}

fn read_proc_rss_bytes() -> u64 {
    if let Ok(statm) = std::fs::read_to_string("/proc/self/statm")
        && let Some(rss_pages) = statm.split_whitespace().nth(1)
        && let Ok(pages) = rss_pages.parse::<u64>()
    {
        // SAFETY: `sysconf(_SC_PAGESIZE)` is a read-only POSIX query.
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as u64;
        return pages.saturating_mul(page_size);
    }
    0
}
