//! Pure-Rust HTTP/1.1 + HTTPS fetcher using `sho-http`, `rustls`,
//! `webpki-roots`, and `flate2`, plus `data:`, `about:blank`, and opt-in
//! `file://` support.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use base64ct::{Base64, Encoding};
use flate2::read::{DeflateDecoder, GzDecoder};
use rustls::pki_types::ServerName;
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};
use sho_http::{
    HeadParseOpts, MAX_HTTP_HEADER_BYTES, MAX_SAFE_INT_U64, decode_chunked_complete,
    is_valid_header_name, is_valid_header_value, parse_head,
};

use crate::cookies::CookieJar;
use crate::tls_provider;

/// Maximum response body size accepted by the browser fetcher (16 MiB).
pub const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
/// Maximum HTTP redirect hops followed per request.
const MAX_REDIRECTS: usize = 10;

/// Outgoing browser fetch request.
#[derive(Clone, Debug)]
pub struct FetchRequest {
    pub method: String,
    pub url: String,
    pub headers: BTreeMap<String, String>,
    pub body: Option<String>,
}

/// Decoded HTTP/data/file response returned to the browser engine.
#[derive(Clone, Debug)]
pub struct FetchResponse {
    pub status: u16,
    pub status_text: String,
    pub url: String,
    pub headers: BTreeMap<String, String>,
    pub body_bytes: Vec<u8>,
}

impl FetchResponse {
    /// Decodes [`Self::body_bytes`] to UTF-8 text honoring `Content-Type`
    /// `charset=` (`iso-8859-1` / `latin1` / `windows-1252`, default UTF-8).
    pub fn body_text(&self) -> String {
        let charset = self
            .headers
            .get("content-type")
            .and_then(|ct| extract_charset(ct));
        decode_bytes_with_charset(&self.body_bytes, charset.as_deref())
    }

    /// Returns the lowercase media type (`type/subtype`) from `Content-Type`.
    pub fn media_type(&self) -> Option<String> {
        self.headers
            .get("content-type")
            .map(|ct| {
                ct.split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase()
            })
            .filter(|s| !s.is_empty())
    }
}

/// Host-side HTTP/TLS fetcher sharing a `rustls::ClientConfig`, cookie jar,
/// and security policy (`allow_file`, `timeout`, `user_agent`).
pub struct HttpClient {
    tls_config: Arc<ClientConfig>,
    pub cookies: Arc<Mutex<CookieJar>>,
    pub allow_file: bool,
    pub timeout: Duration,
    pub user_agent: String,
}

impl HttpClient {
    /// Creates a new [`HttpClient`] with Mozilla root CAs (`webpki-roots`)
    /// and the pure-Rust RustCrypto `rustls` `CryptoProvider`.
    pub fn new(
        cookies: Arc<Mutex<CookieJar>>,
        allow_file: bool,
        timeout: Duration,
        user_agent: String,
    ) -> Self {
        let mut roots = RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        let tls_config = ClientConfig::builder_with_provider(Arc::new(tls_provider::provider()))
            .with_safe_default_protocol_versions()
            .expect("valid TLS protocol versions")
            .with_root_certificates(roots)
            .with_no_client_auth();
        Self {
            tls_config: Arc::new(tls_config),
            cookies,
            allow_file,
            timeout,
            user_agent,
        }
    }

    /// Executes `req` for host-initiated top-level navigation (honoring
    /// `self.allow_file`).
    pub fn fetch(&self, req: &FetchRequest) -> Result<FetchResponse, String> {
        self.fetch_with_file_policy(req, self.allow_file)
    }

    /// Executes `req` with an explicit per-request `allow_file_url` policy
    /// (preventing remote `http(s)://` pages from fetching `file://` even
    /// when `--allow-file` is enabled on the CLI).
    pub fn fetch_with_file_policy(
        &self,
        req: &FetchRequest,
        allow_file_url: bool,
    ) -> Result<FetchResponse, String> {
        self.fetch_with_policy_and_timeout(req, allow_file_url, self.timeout)
    }

    /// Executes `req` with an explicit `allow_file_url` policy and per-request
    /// `timeout` deadline (used for subresources such as images so a stalling
    /// server cannot exhaust the enclosing script's timeout).
    pub fn fetch_with_policy_and_timeout(
        &self,
        req: &FetchRequest,
        allow_file_url: bool,
        timeout: Duration,
    ) -> Result<FetchResponse, String> {
        let deadline = Instant::now() + timeout;
        let mut current_url = req.url.trim().to_owned();
        let mut method = req.method.to_ascii_uppercase();
        let mut headers = req.headers.clone();
        let mut body = req.body.clone();

        for _hop in 0..=MAX_REDIRECTS {
            if Instant::now() >= deadline {
                return Err(format!(
                    "HTTP fetch timed out after {} ms",
                    timeout.as_millis()
                ));
            }
            if current_url.eq_ignore_ascii_case("about:blank") {
                return Ok(FetchResponse {
                    status: 200,
                    status_text: "OK".to_owned(),
                    url: "about:blank".to_owned(),
                    headers: BTreeMap::from([("content-type".to_owned(), "text/html".to_owned())]),
                    body_bytes: b"<!doctype html><html><head></head><body></body></html>".to_vec(),
                });
            }
            if let Some(rest) = current_url.strip_prefix("data:") {
                return decode_data_url(&current_url, rest);
            }
            if let Some(file_rest) = current_url.strip_prefix("file://") {
                if !allow_file_url {
                    return Err(
                        "file:// URLs are blocked by default-deny sandbox (pass --allow-file and load from file://)"
                            .to_owned(),
                    );
                }
                return read_file_url(&current_url, file_rest);
            }

            let parsed = parse_http_url(&current_url)?;
            let resp =
                self.fetch_http_once(&parsed, &method, &headers, body.as_deref(), deadline)?;

            if matches!(resp.status, 301 | 302 | 303 | 307 | 308)
                && let Some(loc) = resp.headers.get("location")
            {
                let next_url = resolve_redirect(&parsed, loc)?;
                let next_parsed = parse_http_url(&next_url)?;
                // Drop sensitive credentials when crossing origins or downgrading HTTPS -> HTTP.
                if parsed.origin_key() != next_parsed.origin_key() {
                    headers.retain(|k, _| {
                        !matches!(
                            k.to_ascii_lowercase().as_str(),
                            "authorization" | "proxy-authorization" | "cookie"
                        )
                    });
                }
                current_url = next_url;
                if matches!(resp.status, 301..=303) && method != "GET" && method != "HEAD" {
                    method = "GET".to_owned();
                    body = None;
                }
                continue;
            }
            return Ok(resp);
        }
        Err(format!("too many redirects (>{MAX_REDIRECTS})"))
    }

    fn fetch_http_once(
        &self,
        url: &ParsedHttpUrl,
        method: &str,
        extra_headers: &BTreeMap<String, String>,
        body: Option<&str>,
        deadline: Instant,
    ) -> Result<FetchResponse, String> {
        if !sho_http::is_valid_header_name(method.as_bytes()) {
            return Err(format!("invalid HTTP method: {method}"));
        }

        let addr_str = format!("{}:{}", url.host, url.port);
        let addrs: Vec<SocketAddr> = addr_str
            .to_socket_addrs()
            .map_err(|e| format!("DNS resolution failed for {addr_str}: {e}"))?
            .collect();
        if addrs.is_empty() {
            return Err(format!("no addresses resolved for {addr_str}"));
        }

        // Try every resolved address (handles localhost ::1 -> 127.0.0.1 fallback).
        let tcp = connect_any_with_deadline(&addrs, deadline, &addr_str)?;

        let host_header = if (url.https && url.port == 443) || (!url.https && url.port == 80) {
            url.host.clone()
        } else {
            format!("{}:{}", url.host, url.port)
        };

        let cookie_hdr = self
            .cookies
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .header_for(&url.full, true);

        let mut wire = Vec::with_capacity(512);
        let _ = write!(wire, "{method} {} HTTP/1.1\r\n", url.target);
        let _ = write!(wire, "Host: {host_header}\r\n");
        let _ = write!(wire, "User-Agent: {}\r\n", self.user_agent);
        let _ = write!(wire, "Accept: */*\r\n");
        let _ = write!(wire, "Accept-Encoding: gzip, deflate, identity\r\n");
        let _ = write!(wire, "Connection: close\r\n");
        if !cookie_hdr.is_empty() && is_valid_header_value(cookie_hdr.as_bytes()) {
            let _ = write!(wire, "Cookie: {cookie_hdr}\r\n");
        }
        for (k, v) in extra_headers {
            if is_valid_header_name(k.as_bytes())
                && is_valid_header_value(v.as_bytes())
                && !matches!(
                    k.to_ascii_lowercase().as_str(),
                    "host" | "connection" | "content-length" | "transfer-encoding" | "cookie"
                )
            {
                let _ = write!(wire, "{k}: {v}\r\n");
            }
        }
        if let Some(b) = body {
            let _ = write!(wire, "Content-Length: {}\r\n", b.len());
        }
        wire.extend_from_slice(b"\r\n");
        if let Some(b) = body {
            wire.extend_from_slice(b.as_bytes());
        }

        let rem = remaining_or_timeout(deadline)?;
        let _ = tcp.set_write_timeout(Some(rem));
        let _ = tcp.set_read_timeout(Some(rem));

        let raw_resp = if url.https {
            let sni_host = url.host.trim_start_matches('[').trim_end_matches(']');
            let server_name = ServerName::try_from(sni_host.to_owned())
                .map_err(|_| format!("invalid TLS server name: {}", url.host))?;
            let conn = ClientConnection::new(Arc::clone(&self.tls_config), server_name)
                .map_err(|e| format!("TLS init error: {e}"))?;
            let mut tls = StreamOwned::new(conn, tcp);
            tls.write_all(&wire)
                .map_err(|e| format!("TLS write: {e}"))?;
            tls.flush().map_err(|e| format!("TLS flush: {e}"))?;
            read_bounded_with_deadline(
                &mut tls,
                MAX_BODY_BYTES + MAX_HTTP_HEADER_BYTES,
                deadline,
                |s, dur| {
                    let _ = s.get_ref().set_read_timeout(Some(dur));
                },
            )?
        } else {
            let mut tcp = tcp;
            tcp.write_all(&wire)
                .map_err(|e| format!("HTTP write: {e}"))?;
            tcp.flush().map_err(|e| format!("HTTP flush: {e}"))?;
            read_bounded_with_deadline(
                &mut tcp,
                MAX_BODY_BYTES + MAX_HTTP_HEADER_BYTES,
                deadline,
                |s, dur| {
                    let _ = s.set_read_timeout(Some(dur));
                },
            )?
        };

        let opts = HeadParseOpts {
            is_response: true,
            max_header_bytes: MAX_HTTP_HEADER_BYTES,
            max_headers: 256,
            max_content_length: MAX_SAFE_INT_U64,
            strict_wasi: false,
        };
        let head = parse_head(&raw_resp, opts)
            .map_err(|e| format!("HTTP parse error: {}", e.message()))?
            .ok_or_else(|| "truncated HTTP response headers".to_owned())?;

        let status_text = head
            .status_message
            .map(|(s, e)| String::from_utf8_lossy(&raw_resp[s as usize..e as usize]).into_owned())
            .unwrap_or_default();

        // Store Set-Cookie in the host cookie jar and strip Set-Cookie / Set-Cookie2
        // from response headers exposed to guest JS (Fetch spec forbidden response headers).
        let mut headers = BTreeMap::new();
        {
            let mut jar = self.cookies.lock().unwrap_or_else(|p| p.into_inner());
            for &(ks, vs) in &head.headers {
                let k = String::from_utf8_lossy(&raw_resp[ks.0 as usize..ks.1 as usize])
                    .to_ascii_lowercase();
                let v =
                    String::from_utf8_lossy(&raw_resp[vs.0 as usize..vs.1 as usize]).into_owned();
                if k == "set-cookie" {
                    jar.store(&url.full, &v, true);
                    continue;
                }
                if k == "set-cookie2" {
                    continue;
                }
                headers
                    .entry(k)
                    .and_modify(|prev: &mut String| {
                        prev.push_str(", ");
                        prev.push_str(&v);
                    })
                    .or_insert(v);
            }
        }

        let raw_body = &raw_resp[head.body_offset..];
        let decoded_body = if method == "HEAD" {
            Vec::new()
        } else if head.chunked {
            decode_chunked_complete(raw_body, MAX_BODY_BYTES, MAX_HTTP_HEADER_BYTES)
                .map(|(body, _trailers)| body)
                .map_err(|e| format!("chunked decode error: {e:?}"))?
        } else if let Some(cl) = head.content_length {
            let take = (cl as usize).min(raw_body.len()).min(MAX_BODY_BYTES);
            raw_body[..take].to_vec()
        } else {
            raw_body[..raw_body.len().min(MAX_BODY_BYTES)].to_vec()
        };

        let final_bytes = match headers.get("content-encoding").map(String::as_str) {
            Some(enc) if enc.eq_ignore_ascii_case("gzip") => {
                let mut dec = GzDecoder::new(decoded_body.as_slice());
                read_bounded_plain(&mut dec, MAX_BODY_BYTES)?
            }
            Some(enc) if enc.eq_ignore_ascii_case("deflate") => {
                let mut dec = DeflateDecoder::new(decoded_body.as_slice());
                read_bounded_plain(&mut dec, MAX_BODY_BYTES)?
            }
            _ => decoded_body,
        };

        Ok(FetchResponse {
            status: head.status_code,
            status_text,
            url: url.full.clone(),
            headers,
            body_bytes: final_bytes,
        })
    }
}

fn remaining_or_timeout(deadline: Instant) -> Result<Duration, String> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())
        .ok_or_else(|| "HTTP fetch timed out".to_owned())
}

fn connect_any_with_deadline(
    addrs: &[SocketAddr],
    deadline: Instant,
    label: &str,
) -> Result<TcpStream, String> {
    let mut last_err = None;
    for &addr in addrs {
        let rem = remaining_or_timeout(deadline)?;
        match TcpStream::connect_timeout(&addr, rem) {
            Ok(stream) => return Ok(stream),
            Err(err) => last_err = Some(err),
        }
    }
    Err(format!(
        "connect {label}: {}",
        last_err.map_or_else(|| "unknown error".to_owned(), |e| e.to_string())
    ))
}

fn read_bounded_with_deadline<R: Read>(
    reader: &mut R,
    max_bytes: usize,
    deadline: Instant,
    set_timeout: impl Fn(&mut R, Duration),
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 16 * 1024];
    loop {
        let rem = remaining_or_timeout(deadline)?;
        set_timeout(reader, rem);
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if out.len().saturating_add(n) > max_bytes {
                    return Err(format!("response exceeds maximum size ({max_bytes} bytes)"));
                }
                out.extend_from_slice(&chunk[..n]);
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                return Err("HTTP fetch timed out".to_owned());
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::UnexpectedEof
                    || e.kind() == std::io::ErrorKind::ConnectionReset =>
            {
                break;
            }
            Err(e) => return Err(format!("read error: {e}")),
        }
    }
    Ok(out)
}

fn read_bounded_plain(reader: &mut impl Read, max_bytes: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 16 * 1024];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if out.len().saturating_add(n) > max_bytes {
                    return Err(format!("response exceeds maximum size ({max_bytes} bytes)"));
                }
                out.extend_from_slice(&chunk[..n]);
            }
            Err(e) => return Err(format!("decompress error: {e}")),
        }
    }
    Ok(out)
}

struct ParsedHttpUrl {
    full: String,
    https: bool,
    host: String,
    port: u16,
    target: String,
}

impl ParsedHttpUrl {
    fn origin_key(&self) -> (bool, String, u16) {
        (self.https, self.host.to_ascii_lowercase(), self.port)
    }
}

/// Derives the serialized origin (`scheme://host[:port]` or `"file://"` or
/// `"null"`) authoritatively on the host from a URL string.
pub fn derive_origin(url: &str) -> String {
    let trimmed = url.trim();
    if trimmed.starts_with("file://") {
        return "file://".to_owned();
    }
    let Ok(p) = parse_http_url(trimmed) else {
        return "null".to_owned();
    };
    let scheme = if p.https { "https" } else { "http" };
    let default_port = if p.https { 443 } else { 80 };
    if p.port == default_port {
        format!("{scheme}://{}", p.host.to_ascii_lowercase())
    } else {
        format!("{scheme}://{}:{}", p.host.to_ascii_lowercase(), p.port)
    }
}

fn parse_http_url(raw: &str) -> Result<ParsedHttpUrl, String> {
    let (https, rest) = if let Some(r) = raw.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = raw.strip_prefix("http://") {
        (false, r)
    } else {
        return Err(format!("unsupported URL scheme: {raw}"));
    };
    let rest_no_hash = rest.split('#').next().unwrap_or(rest);
    let (authority, target) = match rest_no_hash.find('/') {
        Some(idx) => (&rest_no_hash[..idx], &rest_no_hash[idx..]),
        None => match rest_no_hash.find('?') {
            Some(idx) => (&rest_no_hash[..idx], &rest_no_hash[idx..]),
            None => (rest_no_hash, "/"),
        },
    };
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let default_port = if https { 443 } else { 80 };
    let (host, port) = if host_port.starts_with('[') {
        let close = host_port
            .find(']')
            .ok_or_else(|| format!("malformed IPv6 host in URL: {raw}"))?;
        let h = host_port[..=close].to_owned();
        let p = if let Some(p_str) = host_port[close + 1..].strip_prefix(':') {
            p_str
                .parse::<u16>()
                .map_err(|_| format!("invalid port in URL: {raw}"))?
        } else {
            default_port
        };
        (h, p)
    } else if let Some((h, p_str)) = host_port.rsplit_once(':') {
        let p = p_str
            .parse::<u16>()
            .map_err(|_| format!("invalid port in URL: {raw}"))?;
        (h.to_owned(), p)
    } else {
        (host_port.to_owned(), default_port)
    };
    if host.is_empty() {
        return Err(format!("missing host in URL: {raw}"));
    }
    if host.bytes().any(|b| b <= 0x20 || b == 0x7F)
        || target.bytes().any(|b| b <= 0x20 || b == 0x7F)
    {
        return Err("URL contains forbidden control or whitespace characters".to_owned());
    }
    let normalized_target = if target.starts_with('?') {
        format!("/{target}")
    } else {
        target.to_owned()
    };
    Ok(ParsedHttpUrl {
        full: raw.to_owned(),
        https,
        host,
        port,
        target: normalized_target,
    })
}

fn resolve_redirect(base: &ParsedHttpUrl, location: &str) -> Result<String, String> {
    let loc = location.trim();
    if loc.bytes().any(|b| b <= 0x20 || b == 0x7F) {
        return Err("redirect Location header contains forbidden characters".to_owned());
    }
    if loc.starts_with("http://") || loc.starts_with("https://") {
        return Ok(loc.to_owned());
    }
    if let Some((prefix, _)) = loc.split_once(':')
        && !prefix.contains('/')
        && !prefix.is_empty()
        && prefix
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        return Err(format!(
            "redirect to unsupported scheme rejected: {prefix}:"
        ));
    }
    let scheme = if base.https { "https" } else { "http" };
    if loc.starts_with("//") {
        return Ok(format!("{scheme}:{loc}"));
    }
    let port_part = if (base.https && base.port == 443) || (!base.https && base.port == 80) {
        String::new()
    } else {
        format!(":{}", base.port)
    };
    if loc.starts_with('/') {
        return Ok(format!("{scheme}://{}{port_part}{loc}", base.host));
    }
    let base_path = base.target.split('?').next().unwrap_or("/");
    let dir = match base_path.rfind('/') {
        Some(idx) => &base_path[..=idx],
        None => "/",
    };
    Ok(format!("{scheme}://{}{port_part}{dir}{loc}", base.host))
}

fn decode_data_url(full_url: &str, rest: &str) -> Result<FetchResponse, String> {
    let (meta, payload) = rest
        .split_once(',')
        .ok_or_else(|| "malformed data: URL (missing comma)".to_owned())?;
    let is_base64 = meta.ends_with(";base64") || meta.eq_ignore_ascii_case("base64");
    let mime = meta
        .strip_suffix(";base64")
        .unwrap_or(meta)
        .trim()
        .to_owned();
    let content_type = if mime.is_empty() {
        "text/plain;charset=US-ASCII".to_owned()
    } else {
        mime
    };
    let bytes = if is_base64 {
        let cleaned: String = payload.chars().filter(|c| !c.is_whitespace()).collect();
        Base64::decode_vec(&cleaned).map_err(|_| "invalid base64 in data: URL".to_owned())?
    } else {
        percent_decode(payload)
    };
    if bytes.len() > MAX_BODY_BYTES {
        return Err("data: URL exceeds maximum body size".to_owned());
    }
    Ok(FetchResponse {
        status: 200,
        status_text: "OK".to_owned(),
        url: full_url.to_owned(),
        headers: BTreeMap::from([("content-type".to_owned(), content_type)]),
        body_bytes: bytes,
    })
}

fn read_file_url(full_url: &str, path_raw: &str) -> Result<FetchResponse, String> {
    let decoded = percent_decode(path_raw.split(['?', '#']).next().unwrap_or(path_raw));
    let path_str = String::from_utf8_lossy(&decoded);
    let path = Path::new(path_str.as_ref());
    let data = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if data.len() > MAX_BODY_BYTES {
        return Err("file exceeds maximum body size".to_owned());
    }
    let mime = match path.extension().and_then(|e| e.to_str()) {
        Some("html" | "htm") => "text/html; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("js" | "mjs") => "application/javascript; charset=utf-8",
        Some("json") => "application/json; charset=utf-8",
        _ => "text/plain; charset=utf-8",
    };
    Ok(FetchResponse {
        status: 200,
        status_text: "OK".to_owned(),
        url: full_url.to_owned(),
        headers: BTreeMap::from([("content-type".to_owned(), mime.to_owned())]),
        body_bytes: data,
    })
}

fn extract_charset(content_type: &str) -> Option<String> {
    for param in content_type.split(';').skip(1) {
        if let Some((k, v)) = param.split_once('=')
            && k.trim().eq_ignore_ascii_case("charset")
        {
            return Some(
                v.trim()
                    .trim_matches(|c| c == '"' || c == '\'')
                    .to_ascii_lowercase(),
            );
        }
    }
    None
}

/// Decodes raw HTTP body bytes honoring common single-byte legacy charsets
/// (`iso-8859-1` / `latin1` / `windows-1252`, default UTF-8).
pub fn decode_bytes_with_charset(bytes: &[u8], charset: Option<&str>) -> String {
    match charset {
        Some("iso-8859-1" | "latin1" | "latin-1" | "windows-1252" | "cp1252" | "us-ascii") => {
            decode_windows_1252(bytes)
        }
        _ => String::from_utf8_lossy(bytes).into_owned(),
    }
}

fn decode_windows_1252(bytes: &[u8]) -> String {
    const C1_TABLE: [char; 32] = [
        '\u{20AC}', '\u{0081}', '\u{201A}', '\u{0192}', '\u{201E}', '\u{2026}', '\u{2020}',
        '\u{2021}', '\u{02C6}', '\u{2030}', '\u{0160}', '\u{2039}', '\u{0152}', '\u{008D}',
        '\u{017D}', '\u{008F}', '\u{0090}', '\u{2018}', '\u{2019}', '\u{201C}', '\u{201D}',
        '\u{2022}', '\u{2013}', '\u{2014}', '\u{02DC}', '\u{2122}', '\u{0161}', '\u{203A}',
        '\u{0153}', '\u{009D}', '\u{017E}', '\u{0178}',
    ];
    let mut out = String::with_capacity(bytes.len());
    for &b in bytes {
        if (0x80..=0x9F).contains(&b) {
            out.push(C1_TABLE[(b - 0x80) as usize]);
        } else {
            out.push(char::from(b));
        }
    }
    out
}

fn percent_decode(input: &str) -> Vec<u8> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{FetchRequest, HttpClient, decode_bytes_with_charset};
    use crate::cookies::CookieJar;
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    #[test]
    fn default_deny_blocks_file_urls_decodes_data_urls_and_rejects_crlf() {
        let client = HttpClient::new(
            Arc::new(Mutex::new(CookieJar::default())),
            false,
            Duration::from_secs(5),
            "ShoWeb/0.1".to_owned(),
        );
        let denied = client.fetch(&FetchRequest {
            method: "GET".to_owned(),
            url: "file:///etc/hosts".to_owned(),
            headers: BTreeMap::new(),
            body: None,
        });
        assert!(denied.is_err());

        let data_plain = client
            .fetch(&FetchRequest {
                method: "GET".to_owned(),
                url: "data:text/html,<h1>Hi%20There</h1>".to_owned(),
                headers: BTreeMap::new(),
                body: None,
            })
            .expect("data url");
        assert_eq!(data_plain.body_text(), "<h1>Hi There</h1>");

        let data_b64 = client
            .fetch(&FetchRequest {
                method: "GET".to_owned(),
                url: "data:text/html;base64,PGI+T0s8L2I+".to_owned(),
                headers: BTreeMap::new(),
                body: None,
            })
            .expect("base64 data url");
        assert_eq!(data_b64.body_text(), "<b>OK</b>");

        // Legacy ISO-8859-1 / Windows-1252 charset decoding preserves accented bytes.
        assert_eq!(
            decode_bytes_with_charset(b"caf\xe9 \x80", Some("iso-8859-1")),
            "café €"
        );

        // CRLF / whitespace injection in URL must be rejected before connecting.
        let crlf_err = client.fetch(&FetchRequest {
            method: "GET".to_owned(),
            url: "http://127.0.0.1:80/ok\r\nX-Injected: 1".to_owned(),
            headers: BTreeMap::new(),
            body: None,
        });
        assert!(crlf_err.is_err());
    }

    #[test]
    fn connect_any_falls_back_across_resolved_addresses() {
        use std::net::TcpListener;
        use std::time::Instant;

        // Bind a live listener and find a closed port for the first address.
        let live = TcpListener::bind("127.0.0.1:0").expect("bind live");
        let live_addr = live.local_addr().expect("live addr");
        let closed = TcpListener::bind("127.0.0.1:0").expect("bind temp");
        let closed_addr = closed.local_addr().expect("closed addr");
        drop(closed);

        let stream = super::connect_any_with_deadline(
            &[closed_addr, live_addr],
            Instant::now() + Duration::from_secs(3),
            "localhost",
        )
        .expect("should fall back to live address");
        assert_eq!(stream.peer_addr().expect("peer"), live_addr);
    }
}
