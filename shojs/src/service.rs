//! Pure-Rust host capability service broker for `shojs`.
//!
//! Runs alongside a `shojs` guest domain over a dedicated bounded IPC channel
//! pair (`svc_req` / `svc_rep`), providing audited pure-Rust compression
//! (`flate2` `rust_backend`), cryptography (RustCrypto), TLS 1.2/1.3
//! (`rustls` + `oxitls-rustcrypto-provider` + `webpki-roots`), host OS stats,
//! and `node:worker_threads` SMP domain spawning without adding any C/`*-sys`
//! crates or ambient guest authority.

use std::collections::HashMap;
use std::io::{self, Cursor, Read, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use aes::cipher::{BlockDecryptMut, BlockEncryptMut, KeyIvInit, StreamCipher};
use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes128Gcm, Aes256Gcm, Nonce as GcmNonce};
use cbc::{Decryptor as CbcDecryptor, Encryptor as CbcEncryptor};
use chacha20poly1305::{ChaCha20Poly1305, Nonce as ChaChaNonce};
use ctr::Ctr128BE;
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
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
use shoken::{ChannelEndpoint, DomainHandle, Kernel, Module};
use x25519_dalek::{PublicKey as X25519Public, StaticSecret as X25519Secret};

use crate::SandboxPolicy;

/// Maximum uncompressed payload produced by a single `zlib` operation (15 MiB,
/// strictly within the 16 MiB `svc_rep` IPC channel frame limit).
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

// Service request opcodes (u16 LE header).
pub const SVC_ZLIB_OP: u16 = 1;
pub const SVC_CRYPTO_HASH: u16 = 2;
pub const SVC_CRYPTO_HMAC: u16 = 3;
pub const SVC_CRYPTO_PBKDF2: u16 = 4;
pub const SVC_CRYPTO_HKDF: u16 = 5;
pub const SVC_CRYPTO_SCRYPT: u16 = 6;
pub const SVC_CRYPTO_CIPHER: u16 = 7;
pub const SVC_CRYPTO_KEYGEN: u16 = 8;
pub const SVC_CRYPTO_SIGN: u16 = 9;
pub const SVC_CRYPTO_VERIFY: u16 = 10;
pub const SVC_CRYPTO_DH: u16 = 11;
pub const SVC_ZLIB_OPEN: u16 = 12;
pub const SVC_ZLIB_FEED: u16 = 13;
pub const SVC_ZLIB_CLOSE: u16 = 14;
pub const SVC_TLS_CLIENT_NEW: u16 = 20;
pub const SVC_TLS_SERVER_NEW: u16 = 21;
pub const SVC_TLS_FEED: u16 = 22;
pub const SVC_TLS_CLOSE: u16 = 23;
pub const SVC_WORKER_SPAWN: u16 = 30;
pub const SVC_WORKER_POST: u16 = 31;
pub const SVC_WORKER_TERMINATE: u16 = 32;
pub const SVC_OS_INFO: u16 = 40;
pub const SVC_CHDIR: u16 = 41;
pub const SVC_REALPATH: u16 = 42;

// Async event tags emitted on the parent domain's `evt_tx` channel.
pub const EVT_WORKER_MSG: u8 = 1;
pub const EVT_WORKER_EXIT: u8 = 2;
pub const EVT_WORKER_ERR: u8 = 3;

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

impl TlsSession {
    fn read_tls(&mut self, rd: &mut dyn Read) -> io::Result<usize> {
        match self {
            Self::Client(c) => c.read_tls(rd),
            Self::Server(s) => s.read_tls(rd),
        }
    }

    fn process_new_packets(&mut self) -> Result<rustls::IoState, rustls::Error> {
        match self {
            Self::Client(c) => c.process_new_packets(),
            Self::Server(s) => s.process_new_packets(),
        }
    }

    fn write_tls(&mut self, wr: &mut dyn Write) -> io::Result<usize> {
        match self {
            Self::Client(c) => c.write_tls(wr),
            Self::Server(s) => s.write_tls(wr),
        }
    }

    fn write_plain_some(&mut self, data: &[u8]) -> io::Result<usize> {
        match self {
            Self::Client(c) => c.writer().write(data),
            Self::Server(s) => s.writer().write(data),
        }
    }

    fn set_buffer_limit(&mut self, limit: Option<usize>) {
        match self {
            Self::Client(c) => c.set_buffer_limit(limit),
            Self::Server(s) => s.set_buffer_limit(limit),
        }
    }

    fn read_plain(&mut self, out: &mut Vec<u8>) -> (bool, io::Result<()>) {
        let mut tmp = [0u8; 16 * 1024];
        loop {
            let res = match self {
                Self::Client(c) => c.reader().read(&mut tmp),
                Self::Server(s) => s.reader().read(&mut tmp),
            };
            match res {
                Ok(0) => return (true, Ok(())),
                Ok(n) => out.extend_from_slice(&tmp[..n]),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => return (false, Ok(())),
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return (true, Ok(())),
                Err(e) => return (false, Err(e)),
            }
        }
    }

    fn is_handshaking(&self) -> bool {
        match self {
            Self::Client(c) => c.is_handshaking(),
            Self::Server(s) => s.is_handshaking(),
        }
    }

    fn send_close_notify(&mut self) {
        match self {
            Self::Client(c) => c.send_close_notify(),
            Self::Server(s) => s.send_close_notify(),
        }
    }

    fn wants_write(&self) -> bool {
        match self {
            Self::Client(c) => c.wants_write(),
            Self::Server(s) => s.wants_write(),
        }
    }
}

/// Bounded `Vec<u8>` sink preventing single-call decompression bombs in streaming zlib.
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
}

impl Write for BoundedSink {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.buf.len().saturating_add(data.len()) > self.limit {
            return Err(io::Error::other(
                "zlib stream chunk exceeds 15 MiB safety limit",
            ));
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

impl ZlibStreamSession {
    fn open(mode: u8, level: Compression) -> Result<Self, String> {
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
            _ => Err(format!("unsupported zlib mode {mode}")),
        }
    }

    fn feed(&mut self, chunk: &[u8]) -> Result<Vec<u8>, String> {
        match self {
            Self::GzEnc(s) => {
                s.write_all(chunk)
                    .map_err(|e| format!("zlib write error: {e}"))?;
                Ok(s.get_mut().take())
            }
            Self::GzDec(s) => {
                s.write_all(chunk)
                    .map_err(|e| format!("zlib decompress error: {e}"))?;
                Ok(s.get_mut().take())
            }
            Self::ZlibEnc(s) => {
                s.write_all(chunk)
                    .map_err(|e| format!("zlib write error: {e}"))?;
                Ok(s.get_mut().take())
            }
            Self::ZlibDec(s) => {
                s.write_all(chunk)
                    .map_err(|e| format!("zlib decompress error: {e}"))?;
                Ok(s.get_mut().take())
            }
            Self::DeflateEnc(s) => {
                s.write_all(chunk)
                    .map_err(|e| format!("zlib write error: {e}"))?;
                Ok(s.get_mut().take())
            }
            Self::DeflateDec(s) => {
                s.write_all(chunk)
                    .map_err(|e| format!("zlib decompress error: {e}"))?;
                Ok(s.get_mut().take())
            }
        }
    }

    fn finish(self, tail: &[u8]) -> Result<Vec<u8>, String> {
        match self {
            Self::GzEnc(mut s) => {
                if !tail.is_empty() {
                    s.write_all(tail)
                        .map_err(|e| format!("zlib write error: {e}"))?;
                }
                s.finish()
                    .map(|sink| sink.buf)
                    .map_err(|e| format!("zlib finish error: {e}"))
            }
            Self::GzDec(mut s) => {
                if !tail.is_empty() {
                    s.write_all(tail)
                        .map_err(|e| format!("zlib decompress error: {e}"))?;
                }
                s.finish()
                    .map(|sink| sink.buf)
                    .map_err(|e| format!("zlib finish error: {e}"))
            }
            Self::ZlibEnc(mut s) => {
                if !tail.is_empty() {
                    s.write_all(tail)
                        .map_err(|e| format!("zlib write error: {e}"))?;
                }
                s.finish()
                    .map(|sink| sink.buf)
                    .map_err(|e| format!("zlib finish error: {e}"))
            }
            Self::ZlibDec(mut s) => {
                if !tail.is_empty() {
                    s.write_all(tail)
                        .map_err(|e| format!("zlib decompress error: {e}"))?;
                }
                s.finish()
                    .map(|sink| sink.buf)
                    .map_err(|e| format!("zlib finish error: {e}"))
            }
            Self::DeflateEnc(mut s) => {
                if !tail.is_empty() {
                    s.write_all(tail)
                        .map_err(|e| format!("zlib write error: {e}"))?;
                }
                s.finish()
                    .map(|sink| sink.buf)
                    .map_err(|e| format!("zlib finish error: {e}"))
            }
            Self::DeflateDec(mut s) => {
                if !tail.is_empty() {
                    s.write_all(tail)
                        .map_err(|e| format!("zlib decompress error: {e}"))?;
                }
                s.finish()
                    .map(|sink| sink.buf)
                    .map_err(|e| format!("zlib finish error: {e}"))
            }
        }
    }
}

const MAX_WORKER_OUTBOUND_QUEUE: usize = 1024;

struct SpawnedWorker {
    to_worker_queue: mpsc::SyncSender<Vec<u8>>,
    handle: Option<DomainHandle>,
    finished: Arc<AtomicBool>,
}

/// Shared launch context allowing a running domain to spawn `node:worker_threads`
/// peer domains on the same `shoken::Kernel`.
#[derive(Clone)]
pub struct WorkerSpawnCtx {
    pub kernel: Arc<Kernel>,
    pub js_mod: Arc<Module>,
    pub unicode_mod: Arc<Module>,
    pub regexp_mod: Arc<Module>,
    pub policy: SandboxPolicy,
    pub fuel: u64,
    pub conditions: Vec<String>,
    /// Process-wide active worker counter shared across the entire worker tree.
    pub active_workers: Arc<AtomicUsize>,
}

/// Per-domain host service state running on a lightweight broker thread until
/// the guest domain closes `svc_req_rx`.
pub struct HostServiceBroker {
    start: Instant,
    provider: Arc<CryptoProvider>,
    tls_sessions: HashMap<u32, TlsSession>,
    next_tls_id: u32,
    zlib_sessions: HashMap<u32, ZlibStreamSession>,
    next_zlib_id: u32,
    workers: HashMap<u32, SpawnedWorker>,
    next_worker_id: u32,
    spawn_ctx: Option<WorkerSpawnCtx>,
    parent_evt_tx: Option<ChannelEndpoint>,
    policy: SandboxPolicy,
}

impl HostServiceBroker {
    pub fn new(
        start: Instant,
        policy: SandboxPolicy,
        spawn_ctx: Option<WorkerSpawnCtx>,
        parent_evt_tx: Option<ChannelEndpoint>,
    ) -> Self {
        Self {
            start,
            provider: Arc::new(oxitls_rustcrypto_provider::provider()),
            tls_sessions: HashMap::new(),
            next_tls_id: 1,
            zlib_sessions: HashMap::new(),
            next_zlib_id: 1,
            workers: HashMap::new(),
            next_worker_id: 1,
            spawn_ctx,
            parent_evt_tx,
            policy,
        }
    }

    /// Serves service requests from `req_rx`, sending responses on `rep_tx`,
    /// until the guest closes `req_rx`.
    pub fn run_loop(mut self, req_rx: ChannelEndpoint, rep_tx: ChannelEndpoint) {
        while let Ok(req) = req_rx.recv_blocking() {
            let mut resp = self.dispatch(&req);
            if resp.len() > MAX_SVC_REPLY_BYTES {
                resp = err_frame("host service response exceeds maximum IPC frame size");
            }
            if rep_tx.send_blocking(resp).is_err() {
                break;
            }
        }
        // Clean up any lingering worker threads on domain shutdown.
        for (_, mut w) in self.workers.drain() {
            drop(w.to_worker_queue);
            if let Some(h) = w.handle.take() {
                h.cancel();
                let _ = h.join_timeout(Duration::from_secs(2));
            }
        }
    }

    fn dispatch(&mut self, req: &[u8]) -> Vec<u8> {
        if req.len() < 2 {
            return err_frame("malformed service request");
        }
        let op = u16::from_le_bytes([req[0], req[1]]);
        let body = &req[2..];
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
            _ => Err(format!("unknown host service opcode {op}")),
        };
        match res {
            Ok(data) => ok_frame(&data),
            Err(msg) => err_frame(&msg),
        }
    }

    fn handle_tls_client_new(&mut self, body: &[u8]) -> Result<Vec<u8>, String> {
        if self.tls_sessions.len() >= MAX_TLS_SESSIONS {
            return Err("too many concurrent TLS sessions".to_owned());
        }
        let mut r = SliceReader::new(body);
        let reject_unauth = r.read_u8()? != 0;
        let sni_bytes = r.read_len16_bytes()?;
        let sni_str = std::str::from_utf8(sni_bytes)
            .map_err(|_| "invalid UTF-8 SNI")?
            .to_owned();
        let ca_pem = r.read_len32_bytes()?;
        let alpn_raw = r.read_len16_bytes()?;

        let mut config = if reject_unauth {
            let mut roots = RootCertStore::empty();
            if !ca_pem.is_empty() {
                // Pin strictly to the caller-supplied CA bundle (matching Node.js).
                let mut cursor = Cursor::new(ca_pem);
                for cert in rustls_pemfile::certs(&mut cursor) {
                    let cert = cert.map_err(|e| format!("invalid CA PEM: {e}"))?;
                    roots
                        .add(cert)
                        .map_err(|e| format!("failed to add CA cert: {e}"))?;
                }
            } else {
                roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            }
            ClientConfig::builder_with_provider(Arc::clone(&self.provider))
                .with_safe_default_protocol_versions()
                .map_err(|e| format!("tls config error: {e}"))?
                .with_root_certificates(roots)
                .with_no_client_auth()
        } else {
            ClientConfig::builder_with_provider(Arc::clone(&self.provider))
                .with_safe_default_protocol_versions()
                .map_err(|e| format!("tls config error: {e}"))?
                .dangerous()
                .with_custom_certificate_verifier(Arc::new(NoCertVerify {
                    provider: Arc::clone(&self.provider),
                }))
                .with_no_client_auth()
        };
        if !alpn_raw.is_empty() {
            config.alpn_protocols = alpn_raw
                .split(|&b| b == 0)
                .filter(|s| !s.is_empty())
                .map(|s| s.to_vec())
                .collect();
        }
        let server_name =
            ServerName::try_from(sni_str).map_err(|_| "invalid TLS servername/SNI".to_owned())?;
        let conn = ClientConnection::new(Arc::new(config), server_name)
            .map_err(|e| format!("tls client init failed: {e}"))?;
        let mut sess = TlsSession::Client(Box::new(conn));
        sess.set_buffer_limit(Some(TLS_BUFFER_LIMIT_BYTES));
        let id = self.next_tls_id;
        self.next_tls_id = self.next_tls_id.wrapping_add(1).max(1);
        self.tls_sessions.insert(id, sess);
        Ok(id.to_le_bytes().to_vec())
    }

    fn handle_tls_server_new(&mut self, body: &[u8]) -> Result<Vec<u8>, String> {
        if self.tls_sessions.len() >= MAX_TLS_SESSIONS {
            return Err("too many concurrent TLS sessions".to_owned());
        }
        let mut r = SliceReader::new(body);
        let cert_pem = r.read_len32_bytes()?;
        let key_pem = r.read_len32_bytes()?;
        let alpn_raw = r.read_len16_bytes()?;

        let mut cert_cur = Cursor::new(cert_pem);
        let certs: Vec<CertificateDer<'static>> = rustls_pemfile::certs(&mut cert_cur)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("invalid server certificate PEM: {e}"))?;
        if certs.is_empty() {
            return Err("no certificates found in server cert PEM".to_owned());
        }
        let mut key_cur = Cursor::new(key_pem);
        let key = rustls_pemfile::private_key(&mut key_cur)
            .map_err(|e| format!("invalid server private key PEM: {e}"))?
            .ok_or_else(|| "no private key found in PEM".to_owned())?;

        let mut config = ServerConfig::builder_with_provider(Arc::clone(&self.provider))
            .with_safe_default_protocol_versions()
            .map_err(|e| format!("tls server config error: {e}"))?
            .with_no_client_auth()
            .with_single_cert(certs, key)
            .map_err(|e| format!("tls server cert/key mismatch: {e}"))?;
        if !alpn_raw.is_empty() {
            config.alpn_protocols = alpn_raw
                .split(|&b| b == 0)
                .filter(|s| !s.is_empty())
                .map(|s| s.to_vec())
                .collect();
        }
        let conn = ServerConnection::new(Arc::new(config))
            .map_err(|e| format!("tls server init failed: {e}"))?;
        let mut sess = TlsSession::Server(Box::new(conn));
        sess.set_buffer_limit(Some(TLS_BUFFER_LIMIT_BYTES));
        let id = self.next_tls_id;
        self.next_tls_id = self.next_tls_id.wrapping_add(1).max(1);
        self.tls_sessions.insert(id, sess);
        Ok(id.to_le_bytes().to_vec())
    }

    fn handle_tls_feed(&mut self, body: &[u8]) -> Result<Vec<u8>, String> {
        let mut r = SliceReader::new(body);
        let id = r.read_u32()?;
        let plain_in = r.read_len32_bytes()?;
        let cipher_in = r.read_len32_bytes()?;

        let sess = self
            .tls_sessions
            .get_mut(&id)
            .ok_or_else(|| "unknown TLS session handle".to_owned())?;

        let mut plain_out = Vec::new();
        let mut peer_eof = false;

        if !cipher_in.is_empty() {
            let mut cur = Cursor::new(cipher_in);
            while (cur.position() as usize) < cipher_in.len() {
                let n = sess
                    .read_tls(&mut cur)
                    .map_err(|e| format!("tls read_tls error: {e}"))?;
                if n == 0 {
                    break;
                }
                sess.process_new_packets()
                    .map_err(|e| format!("tls handshake/decrypt error: {e}"))?;
                let (eof, rres) = sess.read_plain(&mut plain_out);
                rres.map_err(|e| format!("tls plain read error: {e}"))?;
                if eof {
                    peer_eof = true;
                }
            }
        }
        let mut cipher_out = Vec::new();
        while sess.wants_write() {
            let n = sess
                .write_tls(&mut cipher_out)
                .map_err(|e| format!("tls write_tls error: {e}"))?;
            if n == 0 {
                break;
            }
        }
        if !plain_in.is_empty() {
            let mut off = 0usize;
            while off < plain_in.len() {
                let written = sess
                    .write_plain_some(&plain_in[off..])
                    .map_err(|e| format!("tls plain write error: {e}"))?;
                off += written;
                while sess.wants_write() {
                    let n = sess
                        .write_tls(&mut cipher_out)
                        .map_err(|e| format!("tls write_tls error: {e}"))?;
                    if n == 0 {
                        break;
                    }
                }
                if written == 0 {
                    return Err("tls plain write error: buffer limit exceeded".to_owned());
                }
            }
        }
        while sess.wants_write() {
            let n = sess
                .write_tls(&mut cipher_out)
                .map_err(|e| format!("tls write_tls error: {e}"))?;
            if n == 0 {
                break;
            }
        }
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

    fn handle_tls_close(&mut self, body: &[u8]) -> Result<Vec<u8>, String> {
        let mut r = SliceReader::new(body);
        let id = r.read_u32()?;
        let mut cipher_out = Vec::new();
        if let Some(mut sess) = self.tls_sessions.remove(&id) {
            sess.send_close_notify();
            while sess.wants_write() {
                if sess.write_tls(&mut cipher_out).unwrap_or(0) == 0 {
                    break;
                }
            }
        }
        Ok(cipher_out)
    }

    fn reap_finished_workers(&mut self) {
        let done_ids: Vec<u32> = self
            .workers
            .iter()
            .filter_map(|(&id, w)| w.finished.load(Ordering::Acquire).then_some(id))
            .collect();
        for id in done_ids {
            if let Some(mut w) = self.workers.remove(&id) {
                drop(w.to_worker_queue);
                if let Some(h) = w.handle.take() {
                    let _ = h.join_timeout(Duration::from_millis(50));
                }
            }
        }
    }

    fn handle_zlib_open(&mut self, body: &[u8]) -> Result<Vec<u8>, String> {
        if self.zlib_sessions.len() >= MAX_ZLIB_SESSIONS {
            return Err("too many concurrent zlib streams".to_owned());
        }
        let mut r = SliceReader::new(body);
        let mode = r.read_u8()?;
        let level_u8 = r.read_u8()?;
        let level = Compression::new(u32::from(level_u8.min(9)));
        let sess = ZlibStreamSession::open(mode, level)?;
        let id = self.next_zlib_id;
        self.next_zlib_id = self.next_zlib_id.wrapping_add(1).max(1);
        self.zlib_sessions.insert(id, sess);
        Ok(id.to_le_bytes().to_vec())
    }

    fn handle_zlib_feed(&mut self, body: &[u8]) -> Result<Vec<u8>, String> {
        let mut r = SliceReader::new(body);
        let id = r.read_u32()?;
        let finish = r.read_u8()? != 0;
        let chunk = r.read_rest();
        if finish {
            let sess = self
                .zlib_sessions
                .remove(&id)
                .ok_or_else(|| format!("unknown zlib session {id}"))?;
            sess.finish(chunk)
        } else {
            let sess = self
                .zlib_sessions
                .get_mut(&id)
                .ok_or_else(|| format!("unknown zlib session {id}"))?;
            sess.feed(chunk)
        }
    }

    fn handle_zlib_close(&mut self, body: &[u8]) -> Result<Vec<u8>, String> {
        let mut r = SliceReader::new(body);
        let id = r.read_u32()?;
        self.zlib_sessions.remove(&id);
        Ok(Vec::new())
    }

    fn handle_worker_spawn(&mut self, body: &[u8]) -> Result<Vec<u8>, String> {
        self.reap_finished_workers();
        let Some(ctx) = self.spawn_ctx.clone() else {
            return Err("worker_threads not enabled in this domain".to_owned());
        };
        let prev = ctx.active_workers.fetch_add(1, Ordering::AcqRel);
        if prev >= MAX_WORKERS || self.workers.len() >= MAX_WORKERS {
            ctx.active_workers.fetch_sub(1, Ordering::AcqRel);
            return Err("maximum concurrent worker_threads limit exceeded".to_owned());
        }
        let res = self.handle_worker_spawn_inner(ctx.clone(), body);
        if res.is_err() {
            ctx.active_workers.fetch_sub(1, Ordering::AcqRel);
        }
        res
    }

    fn handle_worker_spawn_inner(
        &mut self,
        ctx: WorkerSpawnCtx,
        body: &[u8],
    ) -> Result<Vec<u8>, String> {
        let Some(parent_evt) = self.parent_evt_tx.as_ref().and_then(|ep| ep.try_clone()) else {
            return Err("parent worker event channel unavailable".to_owned());
        };
        let mut r = SliceReader::new(body);
        let is_eval = r.read_u8()? != 0;
        let code_or_path = std::str::from_utf8(r.read_len32_bytes()?)
            .map_err(|_| "invalid UTF-8 worker entrypoint")?
            .to_owned();
        let worker_data_json = std::str::from_utf8(r.read_len32_bytes()?)
            .map_err(|_| "invalid UTF-8 workerData")?
            .to_owned();
        let worker_cwd = if r.pos < r.buf.len() {
            let cwd_bytes = r.read_len32_bytes()?;
            if cwd_bytes.is_empty() {
                None
            } else {
                Some(
                    std::str::from_utf8(cwd_bytes)
                        .map_err(|_| "invalid UTF-8 worker cwd")?
                        .to_owned(),
                )
            }
        } else {
            None
        };

        let worker_id = self.next_worker_id;
        self.next_worker_id = self.next_worker_id.wrapping_add(1).max(1);

        let (to_worker_tx, from_parent_rx) = ctx.kernel.create_channel(64, 16 * 1024 * 1024);
        let (from_worker_tx, from_worker_rx) = ctx.kernel.create_channel(64, 16 * 1024 * 1024);

        let active_counter = Arc::clone(&ctx.active_workers);
        let domain_handle = crate::spawn_worker_domain(
            ctx,
            worker_id,
            is_eval,
            code_or_path,
            worker_data_json,
            worker_cwd,
            from_parent_rx,
            from_worker_tx,
        )?;

        // Dedicated bounded host-side outbound message pump so `worker.postMessage`
        // can burst >64 messages before a booting worker drains them without
        // blocking the broker thread or allowing unbounded host heap growth.
        let (to_worker_queue, to_worker_rx) =
            mpsc::sync_channel::<Vec<u8>>(MAX_WORKER_OUTBOUND_QUEUE);
        std::thread::Builder::new()
            .name(format!("shojs-worker-tx-{worker_id}"))
            .spawn(move || {
                while let Ok(msg) = to_worker_rx.recv() {
                    if to_worker_tx.send_blocking(msg).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| format!("failed to spawn worker sender: {e}"))?;

        // Forward worker->parent messages into the parent's unified event channel
        // so the parent's `sho.ring_enter` wakes immediately with zero polling.
        let finished = Arc::new(AtomicBool::new(false));
        let finished_bg = Arc::clone(&finished);
        let parent_evt_msg = parent_evt.try_clone();
        std::thread::Builder::new()
            .name(format!("shojs-worker-fwd-{worker_id}"))
            .spawn(move || {
                while let Ok(msg) = from_worker_rx.recv_blocking() {
                    let mut frame = Vec::with_capacity(9 + msg.len());
                    if let Some(rest) = msg.strip_prefix(b"\0WEXIT\n") {
                        let code: i32 = std::str::from_utf8(rest)
                            .ok()
                            .and_then(|s| s.trim().parse().ok())
                            .unwrap_or(1);
                        frame.push(EVT_WORKER_EXIT);
                        frame.extend_from_slice(&worker_id.to_le_bytes());
                        frame.extend_from_slice(&code.to_le_bytes());
                    } else if let Some(rest) = msg.strip_prefix(b"\0WERR\n") {
                        frame.push(EVT_WORKER_ERR);
                        frame.extend_from_slice(&worker_id.to_le_bytes());
                        frame.extend_from_slice(rest);
                    } else {
                        frame.push(EVT_WORKER_MSG);
                        frame.extend_from_slice(&worker_id.to_le_bytes());
                        frame.extend_from_slice(&msg);
                    }
                    if let Some(tx) = &parent_evt_msg
                        && tx.send_blocking(frame).is_err()
                    {
                        break;
                    }
                }
                finished_bg.store(true, Ordering::Release);
                active_counter.fetch_sub(1, Ordering::AcqRel);
            })
            .map_err(|e| format!("failed to spawn worker forwarder: {e}"))?;

        self.workers.insert(
            worker_id,
            SpawnedWorker {
                to_worker_queue,
                handle: Some(domain_handle),
                finished,
            },
        );
        Ok(worker_id.to_le_bytes().to_vec())
    }

    fn handle_worker_post(&mut self, body: &[u8]) -> Result<Vec<u8>, String> {
        self.reap_finished_workers();
        let mut r = SliceReader::new(body);
        let worker_id = r.read_u32()?;
        let msg = r.read_rest();
        let w = self
            .workers
            .get(&worker_id)
            .ok_or_else(|| format!("unknown worker id {worker_id}"))?;
        w.to_worker_queue
            .try_send(msg.to_vec())
            .map_err(|e| match e {
                mpsc::TrySendError::Full(_) => {
                    "worker postMessage failed: outbound queue full".to_owned()
                }
                mpsc::TrySendError::Disconnected(_) => {
                    "worker postMessage failed: worker channel closed".to_owned()
                }
            })?;
        Ok(Vec::new())
    }

    fn handle_worker_terminate(&mut self, body: &[u8]) -> Result<Vec<u8>, String> {
        let mut r = SliceReader::new(body);
        let worker_id = r.read_u32()?;
        if let Some(mut w) = self.workers.remove(&worker_id) {
            drop(w.to_worker_queue);
            if let Some(h) = w.handle.take() {
                h.cancel();
                let _ = h.join_timeout(Duration::from_secs(2));
            }
        }
        Ok(Vec::new())
    }

    fn handle_os_info(&self) -> Vec<u8> {
        let pid = std::process::id();
        // SAFETY: `getppid`, `getuid`, `getgid` are trivial read-only Linux syscalls.
        let (ppid, uid, gid) = unsafe { (libc::getppid() as u32, libc::getuid(), libc::getgid()) };
        let hostname = read_hostname();
        let (homedir, tmpdir) = if self.policy.deny_env {
            (String::new(), "/tmp".to_owned())
        } else {
            (
                std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_owned()),
                std::env::temp_dir().to_string_lossy().into_owned(),
            )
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

    fn handle_chdir(&self, body: &[u8]) -> Result<Vec<u8>, String> {
        if self.policy.deny_fs {
            return Err("EPERM: filesystem access denied by sandbox policy".to_owned());
        }
        let target = std::str::from_utf8(body).map_err(|_| "invalid UTF-8 chdir path")?;
        let p = std::path::Path::new(target);
        // Check lexical confinement BEFORE hitting the host filesystem so
        // `chdir` cannot act as an existence oracle outside `--allow-read`.
        if !self.policy.allow_read.is_empty() {
            let lex = crate::normalize_lexical_path(p);
            if !self
                .policy
                .allow_read
                .iter()
                .any(|root| lex.starts_with(root))
            {
                return Err("EPERM: directory outside allowed read roots".to_owned());
            }
        }
        let canon = std::fs::canonicalize(p).map_err(|e| format!("ENOENT: chdir failed: {e}"))?;
        if !canon.is_dir() {
            return Err("ENOTDIR: not a directory".to_owned());
        }
        if !self.policy.allow_read.is_empty()
            && !self
                .policy
                .allow_read
                .iter()
                .any(|root| canon.starts_with(root))
        {
            return Err("EPERM: directory outside allowed read roots".to_owned());
        }
        Ok(canon.to_string_lossy().into_owned().into_bytes())
    }

    fn handle_realpath(&self, body: &[u8]) -> Result<Vec<u8>, String> {
        if self.policy.deny_fs {
            return Err("EACCES: filesystem access denied by sandbox policy".to_owned());
        }
        let target = std::str::from_utf8(body).map_err(|_| "invalid UTF-8 realpath target")?;
        let p = std::path::Path::new(target);
        if !self.policy.allow_read.is_empty() {
            let lex = crate::normalize_lexical_path(p);
            if !self
                .policy
                .allow_read
                .iter()
                .any(|root| lex.starts_with(root))
            {
                return Err("EACCES: path outside allowed read roots".to_owned());
            }
        }
        let canon =
            std::fs::canonicalize(p).map_err(|e| format!("ENOENT: realpath failed: {e}"))?;
        if !self.policy.allow_read.is_empty()
            && !self
                .policy
                .allow_read
                .iter()
                .any(|root| canon.starts_with(root))
        {
            return Err("EACCES: resolved symlink escapes allowed read roots".to_owned());
        }
        Ok(canon.to_string_lossy().into_owned().into_bytes())
    }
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

struct SliceReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> SliceReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        if self.pos >= self.buf.len() {
            return Err("unexpected EOF in service request".to_owned());
        }
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        if self.pos + 2 > self.buf.len() {
            return Err("unexpected EOF in service request".to_owned());
        }
        let v = u16::from_le_bytes([self.buf[self.pos], self.buf[self.pos + 1]]);
        self.pos += 2;
        Ok(v)
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        if self.pos + 4 > self.buf.len() {
            return Err("unexpected EOF in service request".to_owned());
        }
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "length overflow".to_owned())?;
        if end > self.buf.len() {
            return Err("unexpected EOF in service request".to_owned());
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_len8_str(&mut self) -> Result<&'a str, String> {
        let n = self.read_u8()? as usize;
        std::str::from_utf8(self.read_bytes(n)?).map_err(|_| "invalid UTF-8 string".to_owned())
    }

    fn read_len16_bytes(&mut self) -> Result<&'a [u8], String> {
        let n = self.read_u16()? as usize;
        self.read_bytes(n)
    }

    fn read_len32_bytes(&mut self) -> Result<&'a [u8], String> {
        let n = self.read_u32()? as usize;
        self.read_bytes(n)
    }

    fn read_rest(&mut self) -> &'a [u8] {
        let s = &self.buf[self.pos..];
        self.pos = self.buf.len();
        s
    }
}

fn read_bounded<R: Read>(mut reader: R) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 16 * 1024];
    loop {
        let n = reader
            .read(&mut chunk)
            .map_err(|e| format!("zlib decompress error: {e}"))?;
        if n == 0 {
            return Ok(out);
        }
        if out.len().saturating_add(n) > MAX_ZLIB_OUTPUT_BYTES {
            return Err("zlib output exceeds 15 MiB safety limit".to_owned());
        }
        out.extend_from_slice(&chunk[..n]);
    }
}

fn handle_zlib(body: &[u8]) -> Result<Vec<u8>, String> {
    let mut r = SliceReader::new(body);
    let mode = r.read_u8()?;
    let level_u8 = r.read_u8()?;
    let input = r.read_rest();
    let level = Compression::new(u32::from(level_u8.min(9)));
    match mode {
        0 => {
            let mut enc = GzEncoder::new(Vec::new(), level);
            enc.write_all(input)
                .map_err(|e| format!("gzip write error: {e}"))?;
            enc.finish().map_err(|e| format!("gzip finish error: {e}"))
        }
        1 => read_bounded(GzDecoder::new(input)),
        2 => {
            let mut enc = ZlibEncoder::new(Vec::new(), level);
            enc.write_all(input)
                .map_err(|e| format!("deflate write error: {e}"))?;
            enc.finish()
                .map_err(|e| format!("deflate finish error: {e}"))
        }
        3 => read_bounded(ZlibDecoder::new(input)),
        4 => {
            let mut enc = DeflateEncoder::new(Vec::new(), level);
            enc.write_all(input)
                .map_err(|e| format!("deflateRaw write error: {e}"))?;
            enc.finish()
                .map_err(|e| format!("deflateRaw finish error: {e}"))
        }
        5 => read_bounded(DeflateDecoder::new(input)),
        _ => Err(format!("unsupported zlib mode {mode}")),
    }
}

fn normalize_hash_alg(alg: &str) -> String {
    alg.to_ascii_lowercase().replace('-', "")
}

fn handle_crypto_hash(body: &[u8]) -> Result<Vec<u8>, String> {
    let mut r = SliceReader::new(body);
    let alg = normalize_hash_alg(r.read_len8_str()?);
    let data = r.read_rest();
    match alg.as_str() {
        "md5" => Ok(Md5::digest(data).to_vec()),
        "sha1" => Ok(Sha1::digest(data).to_vec()),
        "sha256" => Ok(Sha256::digest(data).to_vec()),
        "sha384" => Ok(Sha384::digest(data).to_vec()),
        "sha512" => Ok(Sha512::digest(data).to_vec()),
        other => Err(format!("Digest method not supported: {other}")),
    }
}

fn handle_crypto_hmac(body: &[u8]) -> Result<Vec<u8>, String> {
    let mut r = SliceReader::new(body);
    let alg = normalize_hash_alg(r.read_len8_str()?);
    let key = r.read_len32_bytes()?;
    let data = r.read_rest();
    match alg.as_str() {
        "md5" => {
            let mut m = <Hmac<Md5> as Mac>::new_from_slice(key).map_err(|_| "invalid hmac key")?;
            m.update(data);
            Ok(m.finalize().into_bytes().to_vec())
        }
        "sha1" => {
            let mut m = <Hmac<Sha1> as Mac>::new_from_slice(key).map_err(|_| "invalid hmac key")?;
            m.update(data);
            Ok(m.finalize().into_bytes().to_vec())
        }
        "sha256" => {
            let mut m =
                <Hmac<Sha256> as Mac>::new_from_slice(key).map_err(|_| "invalid hmac key")?;
            m.update(data);
            Ok(m.finalize().into_bytes().to_vec())
        }
        "sha384" => {
            let mut m =
                <Hmac<Sha384> as Mac>::new_from_slice(key).map_err(|_| "invalid hmac key")?;
            m.update(data);
            Ok(m.finalize().into_bytes().to_vec())
        }
        "sha512" => {
            let mut m =
                <Hmac<Sha512> as Mac>::new_from_slice(key).map_err(|_| "invalid hmac key")?;
            m.update(data);
            Ok(m.finalize().into_bytes().to_vec())
        }
        other => Err(format!("HMAC digest not supported: {other}")),
    }
}

fn handle_crypto_pbkdf2(body: &[u8]) -> Result<Vec<u8>, String> {
    let mut r = SliceReader::new(body);
    let alg = normalize_hash_alg(r.read_len8_str()?);
    let iterations = r.read_u32()?;
    let keylen = r.read_u32()? as usize;
    if iterations == 0 || iterations > MAX_PBKDF2_ITERATIONS || keylen > MAX_KDF_KEYLEN {
        return Err("invalid pbkdf2 parameters".to_owned());
    }
    let password = r.read_len32_bytes()?;
    let salt = r.read_rest();
    let mut out = vec![0u8; keylen];
    match alg.as_str() {
        "sha1" => pbkdf2::pbkdf2_hmac::<Sha1>(password, salt, iterations, &mut out),
        "sha256" => pbkdf2::pbkdf2_hmac::<Sha256>(password, salt, iterations, &mut out),
        "sha384" => pbkdf2::pbkdf2_hmac::<Sha384>(password, salt, iterations, &mut out),
        "sha512" => pbkdf2::pbkdf2_hmac::<Sha512>(password, salt, iterations, &mut out),
        other => return Err(format!("PBKDF2 digest not supported: {other}")),
    }
    Ok(out)
}

fn handle_crypto_hkdf(body: &[u8]) -> Result<Vec<u8>, String> {
    let mut r = SliceReader::new(body);
    let alg = normalize_hash_alg(r.read_len8_str()?);
    let keylen = r.read_u32()? as usize;
    if keylen > 65_536 {
        return Err("invalid hkdf keylen".to_owned());
    }
    let ikm = r.read_len32_bytes()?;
    let salt = r.read_len32_bytes()?;
    let info = r.read_rest();
    let salt_opt = if salt.is_empty() { None } else { Some(salt) };
    let mut out = vec![0u8; keylen];
    match alg.as_str() {
        "sha256" => Hkdf::<Sha256>::new(salt_opt, ikm)
            .expand(info, &mut out)
            .map_err(|_| "hkdf keylen too large")?,
        "sha384" => Hkdf::<Sha384>::new(salt_opt, ikm)
            .expand(info, &mut out)
            .map_err(|_| "hkdf keylen too large")?,
        "sha512" => Hkdf::<Sha512>::new(salt_opt, ikm)
            .expand(info, &mut out)
            .map_err(|_| "hkdf keylen too large")?,
        "sha1" => Hkdf::<Sha1>::new(salt_opt, ikm)
            .expand(info, &mut out)
            .map_err(|_| "hkdf keylen too large")?,
        other => return Err(format!("HKDF digest not supported: {other}")),
    }
    Ok(out)
}

fn handle_crypto_scrypt(body: &[u8]) -> Result<Vec<u8>, String> {
    let mut r = SliceReader::new(body);
    let keylen = r.read_u32()? as usize;
    let n = r.read_u32()?;
    let block_size = r.read_u32()?;
    let parallel = r.read_u32()?;
    if keylen > MAX_KDF_KEYLEN || !n.is_power_of_two() || n < 2 || block_size == 0 || parallel == 0
    {
        return Err("invalid scrypt parameters".to_owned());
    }
    let work_mem = 128u64
        .saturating_mul(u64::from(n))
        .saturating_mul(u64::from(block_size))
        .saturating_mul(u64::from(parallel));
    if work_mem > MAX_SCRYPT_MEMORY_BYTES {
        return Err("scrypt memory limit exceeded (max 64 MiB)".to_owned());
    }
    let log_n = n.trailing_zeros() as u8;
    let password = r.read_len32_bytes()?;
    let salt = r.read_rest();
    let params = scrypt::Params::new(log_n, block_size, parallel, keylen)
        .map_err(|e| format!("invalid scrypt params: {e}"))?;
    let mut out = vec![0u8; keylen];
    scrypt::scrypt(password, salt, &params, &mut out).map_err(|e| format!("scrypt failed: {e}"))?;
    Ok(out)
}

fn handle_crypto_cipher(body: &[u8]) -> Result<Vec<u8>, String> {
    let mut r = SliceReader::new(body);
    let encrypt = r.read_u8()? != 0;
    let alg = r.read_len8_str()?.to_ascii_lowercase();
    let key = r.read_len32_bytes()?;
    let iv = r.read_len32_bytes()?;
    let aad = r.read_len32_bytes()?;
    let tag = r.read_len32_bytes()?;
    let data = r.read_rest();

    match alg.as_str() {
        "aes-128-gcm" => {
            if key.len() != 16 || iv.len() != 12 {
                return Err("aes-128-gcm requires 16-byte key and 12-byte iv".to_owned());
            }
            let cipher = Aes128Gcm::new_from_slice(key).map_err(|_| "invalid key")?;
            let nonce = GcmNonce::from_slice(iv);
            if encrypt {
                let ct_tag = cipher
                    .encrypt(nonce, Payload { msg: data, aad })
                    .map_err(|_| "aes-128-gcm encrypt failed")?;
                let split = ct_tag.len() - 16;
                let mut out = Vec::with_capacity(ct_tag.len());
                out.extend_from_slice(&ct_tag[split..]);
                out.extend_from_slice(&ct_tag[..split]);
                Ok(out)
            } else {
                if tag.len() != 16 {
                    return Err("aes-128-gcm decrypt requires 16-byte auth tag".to_owned());
                }
                let mut combined = Vec::with_capacity(data.len() + 16);
                combined.extend_from_slice(data);
                combined.extend_from_slice(tag);
                cipher
                    .decrypt(
                        nonce,
                        Payload {
                            msg: &combined,
                            aad,
                        },
                    )
                    .map_err(|_| "Unsupported state or unable to authenticate data".to_owned())
            }
        }
        "aes-256-gcm" => {
            if key.len() != 32 || iv.len() != 12 {
                return Err("aes-256-gcm requires 32-byte key and 12-byte iv".to_owned());
            }
            let cipher = Aes256Gcm::new_from_slice(key).map_err(|_| "invalid key")?;
            let nonce = GcmNonce::from_slice(iv);
            if encrypt {
                let ct_tag = cipher
                    .encrypt(nonce, Payload { msg: data, aad })
                    .map_err(|_| "aes-256-gcm encrypt failed")?;
                let split = ct_tag.len() - 16;
                let mut out = Vec::with_capacity(ct_tag.len());
                out.extend_from_slice(&ct_tag[split..]);
                out.extend_from_slice(&ct_tag[..split]);
                Ok(out)
            } else {
                if tag.len() != 16 {
                    return Err("aes-256-gcm decrypt requires 16-byte auth tag".to_owned());
                }
                let mut combined = Vec::with_capacity(data.len() + 16);
                combined.extend_from_slice(data);
                combined.extend_from_slice(tag);
                cipher
                    .decrypt(
                        nonce,
                        Payload {
                            msg: &combined,
                            aad,
                        },
                    )
                    .map_err(|_| "Unsupported state or unable to authenticate data".to_owned())
            }
        }
        "chacha20-poly1305" => {
            if key.len() != 32 || iv.len() != 12 {
                return Err("chacha20-poly1305 requires 32-byte key and 12-byte iv".to_owned());
            }
            let cipher = ChaCha20Poly1305::new_from_slice(key).map_err(|_| "invalid key")?;
            let nonce = ChaChaNonce::from_slice(iv);
            if encrypt {
                let ct_tag = cipher
                    .encrypt(nonce, Payload { msg: data, aad })
                    .map_err(|_| "chacha20-poly1305 encrypt failed")?;
                let split = ct_tag.len() - 16;
                let mut out = Vec::with_capacity(ct_tag.len());
                out.extend_from_slice(&ct_tag[split..]);
                out.extend_from_slice(&ct_tag[..split]);
                Ok(out)
            } else {
                if tag.len() != 16 {
                    return Err("chacha20-poly1305 decrypt requires 16-byte auth tag".to_owned());
                }
                let mut combined = Vec::with_capacity(data.len() + 16);
                combined.extend_from_slice(data);
                combined.extend_from_slice(tag);
                cipher
                    .decrypt(
                        nonce,
                        Payload {
                            msg: &combined,
                            aad,
                        },
                    )
                    .map_err(|_| "Unsupported state or unable to authenticate data".to_owned())
            }
        }
        "aes-128-cbc" => run_aes_cbc::<aes::Aes128>(encrypt, key, iv, data, 16),
        "aes-192-cbc" => run_aes_cbc::<aes::Aes192>(encrypt, key, iv, data, 24),
        "aes-256-cbc" => run_aes_cbc::<aes::Aes256>(encrypt, key, iv, data, 32),
        "aes-128-ctr" => run_stream_cipher::<Ctr128BE<aes::Aes128>>(key, iv, data, 16),
        "aes-192-ctr" => run_stream_cipher::<Ctr128BE<aes::Aes192>>(key, iv, data, 24),
        "aes-256-ctr" => run_stream_cipher::<Ctr128BE<aes::Aes256>>(key, iv, data, 32),
        other => Err(format!("Unknown cipher: {other}")),
    }
}

fn run_aes_cbc<C>(
    encrypt: bool,
    key: &[u8],
    iv: &[u8],
    data: &[u8],
    key_len: usize,
) -> Result<Vec<u8>, String>
where
    C: aes::cipher::BlockCipher + aes::cipher::BlockEncrypt + aes::cipher::BlockDecrypt + KeyInit,
    CbcEncryptor<C>: KeyIvInit,
    CbcDecryptor<C>: KeyIvInit,
{
    if key.len() != key_len || iv.len() != 16 {
        return Err("invalid AES-CBC key or iv length".to_owned());
    }
    if encrypt {
        let enc =
            CbcEncryptor::<C>::new_from_slices(key, iv).map_err(|_| "invalid AES-CBC key/iv")?;
        let mut buf = vec![0u8; data.len() + 16];
        buf[..data.len()].copy_from_slice(data);
        let out_len = enc
            .encrypt_padded_mut::<aes::cipher::block_padding::Pkcs7>(&mut buf, data.len())
            .map_err(|_| "AES-CBC pad error")?
            .len();
        buf.truncate(out_len);
        Ok(buf)
    } else {
        let dec =
            CbcDecryptor::<C>::new_from_slices(key, iv).map_err(|_| "invalid AES-CBC key/iv")?;
        let mut buf = data.to_vec();
        let out_len = dec
            .decrypt_padded_mut::<aes::cipher::block_padding::Pkcs7>(&mut buf)
            .map_err(|_| "bad decrypt (invalid PKCS#7 padding)")?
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
) -> Result<Vec<u8>, String> {
    if key.len() != key_len || iv.len() != 16 {
        return Err("invalid AES-CTR key or iv length".to_owned());
    }
    let mut cipher = S::new_from_slices(key, iv).map_err(|_| "invalid AES-CTR key/iv")?;
    let mut out = data.to_vec();
    cipher.apply_keystream(&mut out);
    Ok(out)
}

fn handle_crypto_keygen(body: &[u8]) -> Result<Vec<u8>, String> {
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
        _ => Err(format!("unsupported keygen kind {kind}")),
    }
}

fn handle_crypto_sign(body: &[u8]) -> Result<Vec<u8>, String> {
    let mut r = SliceReader::new(body);
    let kind = r.read_u8()?;
    if kind != 0 {
        return Err("only Ed25519 signing is supported".to_owned());
    }
    let priv_bytes = r.read_len32_bytes()?;
    let data = r.read_rest();
    let arr: [u8; 32] = priv_bytes
        .try_into()
        .map_err(|_| "Ed25519 private key must be 32 bytes")?;
    let sk = SigningKey::from_bytes(&arr);
    Ok(sk.sign(data).to_bytes().to_vec())
}

fn handle_crypto_verify(body: &[u8]) -> Result<Vec<u8>, String> {
    let mut r = SliceReader::new(body);
    let kind = r.read_u8()?;
    if kind != 0 {
        return Err("only Ed25519 verification is supported".to_owned());
    }
    let pub_bytes = r.read_len32_bytes()?;
    let sig_bytes = r.read_len32_bytes()?;
    let data = r.read_rest();
    let pk_arr: [u8; 32] = pub_bytes
        .try_into()
        .map_err(|_| "Ed25519 public key must be 32 bytes")?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| "Ed25519 signature must be 64 bytes")?;
    let vk = VerifyingKey::from_bytes(&pk_arr).map_err(|_| "invalid Ed25519 public key")?;
    let sig = Signature::from_bytes(&sig_arr);
    Ok(vec![u8::from(vk.verify(data, &sig).is_ok())])
}

fn handle_crypto_dh(body: &[u8]) -> Result<Vec<u8>, String> {
    let mut r = SliceReader::new(body);
    let kind = r.read_u8()?;
    if kind != 1 {
        return Err("only X25519 key agreement is supported".to_owned());
    }
    let priv_bytes = r.read_len32_bytes()?;
    let pub_bytes = r.read_rest();
    let sk_arr: [u8; 32] = priv_bytes
        .try_into()
        .map_err(|_| "X25519 private key must be 32 bytes")?;
    let pk_arr: [u8; 32] = pub_bytes
        .try_into()
        .map_err(|_| "X25519 public key must be 32 bytes")?;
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
        return pages.saturating_mul(shoken::host_page_size() as u64);
    }
    0
}
