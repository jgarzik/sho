//! Pure-Rust HTTP/1.1 + HTTPS fetcher using `sho-http`, `rustls`,
//! `webpki-roots`, and `flate2`, plus `data:`, `about:blank`, and opt-in
//! `file://` support.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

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
    pub body: String,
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

    /// Executes `req` over `http://`, `https://`, `data:`, `about:blank`, or
    /// opt-in `file://`, following up to [`MAX_REDIRECTS`] redirects.
    pub fn fetch(&self, req: &FetchRequest) -> Result<FetchResponse, String> {
        let mut current_url = req.url.trim().to_owned();
        let mut method = req.method.to_ascii_uppercase();
        let mut body = req.body.clone();

        for _hop in 0..=MAX_REDIRECTS {
            if current_url.eq_ignore_ascii_case("about:blank") {
                return Ok(FetchResponse {
                    status: 200,
                    status_text: "OK".to_owned(),
                    url: "about:blank".to_owned(),
                    headers: BTreeMap::from([("content-type".to_owned(), "text/html".to_owned())]),
                    body: "<!doctype html><html><head></head><body></body></html>".to_owned(),
                });
            }
            if let Some(rest) = current_url.strip_prefix("data:") {
                return decode_data_url(&current_url, rest);
            }
            if let Some(file_rest) = current_url.strip_prefix("file://") {
                if !self.allow_file {
                    return Err(
                        "file:// URLs are blocked by default-deny sandbox (pass --allow-file to permit)"
                            .to_owned(),
                    );
                }
                return read_file_url(&current_url, file_rest);
            }

            let parsed = parse_http_url(&current_url)?;
            let resp = self.fetch_http_once(&parsed, &method, &req.headers, body.as_deref())?;

            if matches!(resp.status, 301 | 302 | 303 | 307 | 308)
                && let Some(loc) = resp.headers.get("location")
            {
                current_url = resolve_redirect(&parsed, loc)?;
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
    ) -> Result<FetchResponse, String> {
        if !sho_http::is_valid_header_name(method.as_bytes()) {
            return Err(format!("invalid HTTP method: {method}"));
        }

        let addr_str = format!("{}:{}", url.host, url.port);
        let sock_addr = addr_str
            .to_socket_addrs()
            .map_err(|e| format!("DNS resolution failed for {addr_str}: {e}"))?
            .next()
            .ok_or_else(|| format!("no addresses resolved for {addr_str}"))?;

        let tcp = TcpStream::connect_timeout(&sock_addr, self.timeout)
            .map_err(|e| format!("connect {addr_str}: {e}"))?;
        let _ = tcp.set_read_timeout(Some(self.timeout));
        let _ = tcp.set_write_timeout(Some(self.timeout));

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
        if !cookie_hdr.is_empty() {
            let _ = write!(wire, "Cookie: {cookie_hdr}\r\n");
        }
        for (k, v) in extra_headers {
            if is_valid_header_name(k.as_bytes())
                && is_valid_header_value(v.as_bytes())
                && !matches!(
                    k.to_ascii_lowercase().as_str(),
                    "host" | "connection" | "content-length" | "transfer-encoding"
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
            read_bounded(&mut tls, MAX_BODY_BYTES + MAX_HTTP_HEADER_BYTES)?
        } else {
            let mut tcp = tcp;
            tcp.write_all(&wire)
                .map_err(|e| format!("HTTP write: {e}"))?;
            tcp.flush().map_err(|e| format!("HTTP flush: {e}"))?;
            read_bounded(&mut tcp, MAX_BODY_BYTES + MAX_HTTP_HEADER_BYTES)?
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
                read_bounded(&mut dec, MAX_BODY_BYTES)?
            }
            Some(enc) if enc.eq_ignore_ascii_case("deflate") => {
                let mut dec = DeflateDecoder::new(decoded_body.as_slice());
                read_bounded(&mut dec, MAX_BODY_BYTES)?
            }
            _ => decoded_body,
        };

        Ok(FetchResponse {
            status: head.status_code,
            status_text,
            url: url.full.clone(),
            headers,
            body: String::from_utf8_lossy(&final_bytes).into_owned(),
        })
    }
}

fn read_bounded(reader: &mut impl Read, max_bytes: usize) -> Result<Vec<u8>, String> {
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

struct ParsedHttpUrl {
    full: String,
    https: bool,
    host: String,
    port: u16,
    target: String,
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
        body: String::from_utf8_lossy(&bytes).into_owned(),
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
        body: String::from_utf8_lossy(&data).into_owned(),
    })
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
    use super::{FetchRequest, HttpClient};
    use crate::cookies::CookieJar;
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    #[test]
    fn default_deny_blocks_file_urls_and_decodes_data_urls() {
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
        assert_eq!(data_plain.body, "<h1>Hi There</h1>");

        let data_b64 = client
            .fetch(&FetchRequest {
                method: "GET".to_owned(),
                url: "data:text/html;base64,PGI+T0s8L2I+".to_owned(),
                headers: BTreeMap::new(),
                body: None,
            })
            .expect("base64 data url");
        assert_eq!(data_b64.body, "<b>OK</b>");

        // CRLF / whitespace injection in URL must be rejected before connecting.
        let crlf_err = client.fetch(&FetchRequest {
            method: "GET".to_owned(),
            url: "http://127.0.0.1:80/ok\r\nX-Injected: 1".to_owned(),
            headers: BTreeMap::new(),
            body: None,
        });
        assert!(crlf_err.is_err());
    }
}
