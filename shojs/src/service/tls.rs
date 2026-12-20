//! Pure-Rust TLS 1.2 / 1.3 session management via `rustls` + `crate::tls_provider`.

use std::io::{self, Cursor, Read, Write};
use std::sync::{Arc, OnceLock};

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::CryptoProvider;
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{
    ClientConfig, ClientConnection, DigitallySignedStruct, RootCertStore, ServerConfig,
    ServerConnection, SignatureScheme,
};
use sha2::{Digest, Sha256};

use super::{BoundedWriter, HostServiceBroker, ServiceError, SliceReader};

/// Maximum cached `ClientConfig` / `ServerConfig` entries per broker.
const MAX_CACHED_TLS_CONFIGS: usize = 64;

/// Default rustls plaintext buffer cap (4 MiB) so pre-handshake writes >64 KiB
/// succeed while bounding host memory per session.
const TLS_BUFFER_LIMIT_BYTES: usize = 4 * 1024 * 1024;
/// Maximum bytes accumulated per `plain_out` / `cipher_out` buffer in a single
/// `handle_tls_feed` call: 4 MiB payload plus 128 KiB headroom for TLS record
/// headers, AEAD tags, and handshake messages (still well inside 16 MiB IPC).
const MAX_TLS_FEED_OUTPUT_BYTES: usize = TLS_BUFFER_LIMIT_BYTES + 128 * 1024;

/// Cached process-wide WebPKI trust store built once on first TLS client use.
fn default_root_certs() -> Arc<RootCertStore> {
    static STORE: OnceLock<Arc<RootCertStore>> = OnceLock::new();
    Arc::clone(STORE.get_or_init(|| {
        let mut roots = RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        Arc::new(roots)
    }))
}

fn shared_tls_provider() -> Arc<CryptoProvider> {
    static PROVIDER: OnceLock<Arc<CryptoProvider>> = OnceLock::new();
    Arc::clone(PROVIDER.get_or_init(|| Arc::new(crate::tls_provider::provider())))
}

fn parse_alpn_protocols(raw: &[u8]) -> Vec<Vec<u8>> {
    raw.split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_vec())
        .collect()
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

pub(super) enum TlsSession {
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

    fn drain_tls_output(
        &mut self,
        out: &mut Vec<u8>,
        base_len: usize,
        limit: usize,
    ) -> Result<(), ServiceError> {
        let already = out.len().saturating_sub(base_len);
        let mut writer = BoundedWriter::new(out, limit.saturating_sub(already));
        while self.wants_write() {
            let n = delegate_tls!(self, c => c.write_tls(&mut writer))
                .map_err(|e| ServiceError::new(format!("tls write_tls error: {e}")))?;
            if n == 0 {
                break;
            }
        }
        Ok(())
    }

    fn read_plain_bounded(
        &mut self,
        out: &mut Vec<u8>,
        base_len: usize,
        limit: usize,
        scratch: &mut [u8],
    ) -> Result<bool, ServiceError> {
        loop {
            let res = delegate_tls!(self, c => c.reader().read(scratch));
            match res {
                Ok(0) => return Ok(true),
                Ok(n) => {
                    let cur = out.len().saturating_sub(base_len);
                    if cur.saturating_add(n) > limit {
                        return Err(ServiceError::new(
                            "tls plaintext output exceeds 4 MiB feed limit",
                        ));
                    }
                    out.extend_from_slice(&scratch[..n]);
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(false),
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(true),
                Err(e) => return Err(ServiceError::new(format!("tls plain read error: {e}"))),
            }
        }
    }
}

fn feed_tls_session(
    sess: &mut TlsSession,
    plain_in: &[u8],
    cipher_in: &[u8],
    scratch: &mut [u8],
    out: &mut Vec<u8>,
) -> Result<(), ServiceError> {
    // Stream decrypted plaintext and encrypted ciphertext directly into `out`
    // with in-place u32 length patching (zero intermediate Vec allocations).
    let hdr_pos = out.len();
    out.extend_from_slice(&[0u8; 6]); // [handshake_done, peer_eof, plain_len: u32]
    let plain_start = out.len();
    let mut peer_eof = false;

    if !cipher_in.is_empty() {
        let mut cur = Cursor::new(cipher_in);
        while (cur.position() as usize) < cipher_in.len() {
            let n = sess
                .read_tls(&mut cur)
                .map_err(|e| ServiceError::new(format!("tls read_tls error: {e}")))?;
            if n == 0 {
                return Err(ServiceError::new(
                    "tls read_tls stalled with unread ciphertext",
                ));
            }
            sess.process_new_packets()
                .map_err(|e| ServiceError::new(format!("tls handshake/decrypt error: {e}")))?;
            if sess.read_plain_bounded(out, plain_start, MAX_TLS_FEED_OUTPUT_BYTES, scratch)? {
                peer_eof = true;
            }
        }
    }
    let plain_len = out.len() - plain_start;
    out[hdr_pos + 2..hdr_pos + 6].copy_from_slice(&(plain_len as u32).to_le_bytes());

    let cipher_len_pos = out.len();
    out.extend_from_slice(&[0u8; 4]); // [cipher_len: u32]
    let cipher_start = out.len();
    sess.drain_tls_output(out, cipher_start, MAX_TLS_FEED_OUTPUT_BYTES)?;
    if !plain_in.is_empty() {
        let mut off = 0usize;
        while off < plain_in.len() {
            let written = sess
                .write_plain_some(&plain_in[off..])
                .map_err(|e| ServiceError::new(format!("tls plain write error: {e}")))?;
            off += written;
            sess.drain_tls_output(out, cipher_start, MAX_TLS_FEED_OUTPUT_BYTES)?;
            if written == 0 {
                return Err(ServiceError::new(
                    "tls plain write error: buffer limit exceeded",
                ));
            }
        }
    }
    sess.drain_tls_output(out, cipher_start, MAX_TLS_FEED_OUTPUT_BYTES)?;
    let cipher_len = out.len() - cipher_start;
    out[cipher_len_pos..cipher_len_pos + 4].copy_from_slice(&(cipher_len as u32).to_le_bytes());

    out[hdr_pos] = u8::from(!sess.is_handshaking());
    out[hdr_pos + 1] = u8::from(peer_eof);
    Ok(())
}

fn client_config_cache_key(reject_unauth: bool, ca_pem: &[u8], alpn_raw: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update([u8::from(reject_unauth)]);
    h.update((ca_pem.len() as u64).to_le_bytes());
    h.update(ca_pem);
    h.update((alpn_raw.len() as u64).to_le_bytes());
    h.update(alpn_raw);
    h.finalize().into()
}

fn server_config_cache_key(cert_pem: &[u8], key_pem: &[u8], alpn_raw: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update((cert_pem.len() as u64).to_le_bytes());
    h.update(cert_pem);
    h.update((key_pem.len() as u64).to_le_bytes());
    h.update(key_pem);
    h.update((alpn_raw.len() as u64).to_le_bytes());
    h.update(alpn_raw);
    h.finalize().into()
}

impl HostServiceBroker {
    pub(super) fn handle_tls_client_new(
        &mut self,
        body: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), ServiceError> {
        self.tls_sessions.check_capacity()?;
        let mut r = SliceReader::new(body);
        let reject_unauth = r.read_u8()? != 0;
        let sni_str = std::str::from_utf8(r.read_len16_bytes()?)
            .map_err(|_| ServiceError::new("invalid UTF-8 SNI"))?
            .to_owned();
        let ca_pem = r.read_len32_bytes()?;
        let alpn_raw = r.read_len16_bytes()?;

        let cache_key = client_config_cache_key(reject_unauth, ca_pem, alpn_raw);
        let config = if let Some(cached) = self.tls_client_configs.get(&cache_key) {
            Arc::clone(cached)
        } else {
            let mut config = if reject_unauth {
                let roots = if !ca_pem.is_empty() {
                    // Pin strictly to the caller-supplied CA bundle (matching Node.js).
                    let mut custom = RootCertStore::empty();
                    let mut cursor = Cursor::new(ca_pem);
                    for cert in rustls_pemfile::certs(&mut cursor) {
                        let cert =
                            cert.map_err(|e| ServiceError::new(format!("invalid CA PEM: {e}")))?;
                        custom.add(cert).map_err(|e| {
                            ServiceError::new(format!("failed to add CA cert: {e}"))
                        })?;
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
            let arc = Arc::new(config);
            if self.tls_client_configs.len() >= MAX_CACHED_TLS_CONFIGS {
                self.tls_client_configs.clear();
            }
            self.tls_client_configs.insert(cache_key, Arc::clone(&arc));
            arc
        };

        let server_name = ServerName::try_from(sni_str)
            .map_err(|_| ServiceError::new("invalid TLS servername/SNI"))?;
        let conn = ClientConnection::new(config, server_name)
            .map_err(|e| ServiceError::new(format!("tls client init failed: {e}")))?;
        let mut sess = TlsSession::Client(Box::new(conn));
        sess.set_buffer_limit(Some(TLS_BUFFER_LIMIT_BYTES));
        let id = self.tls_sessions.insert(sess)?;
        out.extend_from_slice(&id.to_le_bytes());
        Ok(())
    }

    pub(super) fn handle_tls_server_new(
        &mut self,
        body: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), ServiceError> {
        self.tls_sessions.check_capacity()?;
        let mut r = SliceReader::new(body);
        let cert_pem = r.read_len32_bytes()?;
        let key_pem = r.read_len32_bytes()?;
        let alpn_raw = r.read_len16_bytes()?;

        let cache_key = server_config_cache_key(cert_pem, key_pem, alpn_raw);
        let config = if let Some(cached) = self.tls_server_configs.get(&cache_key) {
            Arc::clone(cached)
        } else {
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
            let arc = Arc::new(config);
            if self.tls_server_configs.len() >= MAX_CACHED_TLS_CONFIGS {
                self.tls_server_configs.clear();
            }
            self.tls_server_configs.insert(cache_key, Arc::clone(&arc));
            arc
        };

        let conn = ServerConnection::new(config)
            .map_err(|e| ServiceError::new(format!("tls server init failed: {e}")))?;
        let mut sess = TlsSession::Server(Box::new(conn));
        sess.set_buffer_limit(Some(TLS_BUFFER_LIMIT_BYTES));
        let id = self.tls_sessions.insert(sess)?;
        out.extend_from_slice(&id.to_le_bytes());
        Ok(())
    }

    pub(super) fn handle_tls_feed(
        &mut self,
        body: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), ServiceError> {
        let mut r = SliceReader::new(body);
        let id = r.read_u32()?;
        let plain_in = r.read_len32_bytes()?;
        let cipher_in = r.read_len32_bytes()?;

        // Reject oversized plaintext upfront BEFORE mutating TLS state so a
        // >4 MiB write cannot partially enqueue and desynchronize the stream.
        if plain_in.len() > TLS_BUFFER_LIMIT_BYTES {
            return Err(ServiceError::new(
                "tls plain write error: input exceeds 4 MiB feed limit",
            ));
        }

        let sess = self
            .tls_sessions
            .get_mut(id)
            .ok_or_else(|| ServiceError::new("unknown TLS session handle"))?;
        if let Err(err) =
            feed_tls_session(sess, plain_in, cipher_in, &mut self.tls_plain_scratch, out)
        {
            // Evict poisoned/desynced TLS session immediately.
            self.tls_sessions.remove(id);
            return Err(err);
        }
        Ok(())
    }

    pub(super) fn handle_tls_close(
        &mut self,
        body: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), ServiceError> {
        let mut r = SliceReader::new(body);
        let id = r.read_u32()?;
        if let Some(mut sess) = self.tls_sessions.remove(id) {
            sess.send_close_notify();
            let base = out.len();
            let _ = sess.drain_tls_output(out, base, MAX_TLS_FEED_OUTPUT_BYTES);
        }
        Ok(())
    }
}
