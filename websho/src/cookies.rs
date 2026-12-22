//! In-memory RFC 6265 cookie jar supporting host/domain matching, public
//! suffix & IP-literal protection, path prefix matching, `Secure`, `HttpOnly`,
//! `Max-Age`, `Expires`, CRLF injection rejection, and bounded memory quotas.

use std::net::IpAddr;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Maximum `Max-Age` retention per RFC 6265bis (400 days).
const MAX_COOKIE_AGE_SECS: u64 = 400 * 24 * 60 * 60;
/// Maximum serialized byte size of a single cookie (`name + value + attrs`).
const MAX_COOKIE_BYTES: usize = 4 * 1024;
/// Maximum cookies retained per domain.
const MAX_COOKIES_PER_DOMAIN: usize = 150;
/// Maximum total cookie entries across all domains.
const MAX_TOTAL_COOKIES: usize = 4_096;
/// Maximum total memory retained across the entire cookie jar (1 MiB).
const MAX_JAR_BYTES: usize = 1024 * 1024;

/// Common multi-label public suffixes rejected as `Domain=` cookie scopes.
const MULTI_LABEL_PUBLIC_SUFFIXES: &[&str] = &[
    "co.uk",
    "org.uk",
    "gov.uk",
    "ac.uk",
    "me.uk",
    "net.uk",
    "com.au",
    "net.au",
    "org.au",
    "co.nz",
    "co.jp",
    "ne.jp",
    "or.jp",
    "ac.jp",
    "go.jp",
    "com.br",
    "com.cn",
    "net.cn",
    "org.cn",
    "com.hk",
    "com.sg",
    "com.tw",
    "co.kr",
    "co.in",
    "com.mx",
    "com.ar",
    "com.tr",
    "com.pl",
    "co.za",
    "github.io",
    "pages.dev",
    "appspot.com",
    "amazonaws.com",
    "herokuapp.com",
    "cloudfront.net",
];

/// Single stored cookie entry.
#[derive(Clone, Debug)]
pub struct Cookie {
    pub name: String,
    pub value: String,
    pub domain: String,
    pub host_only: bool,
    pub path: String,
    pub secure: bool,
    pub http_only: bool,
    pub expires_at: Option<SystemTime>,
}

impl Cookie {
    fn byte_len(&self) -> usize {
        self.name.len() + self.value.len() + self.domain.len() + self.path.len() + 64
    }
}

/// Origin/path-scoped in-memory cookie jar with strict RFC 6265 hygiene and
/// bounded memory quotas.
#[derive(Default, Debug)]
pub struct CookieJar {
    cookies: Vec<Cookie>,
    total_bytes: usize,
}

impl CookieJar {
    /// Parses a `Set-Cookie` header or `document.cookie` assignment for `url`
    /// (`from_http == false` rejects overwriting `HttpOnly` cookies).
    pub fn store(&mut self, url: &str, raw: &str, from_http: bool) {
        let Some((scheme, host, req_path)) = parse_url_scope(url) else {
            return;
        };
        if has_forbidden_cookie_ctl(raw) {
            return;
        }
        let mut parts = raw.split(';');
        let Some(first) = parts.next() else {
            return;
        };
        let Some((name_raw, val_raw)) = first.split_once('=') else {
            return;
        };
        let name = name_raw.trim();
        let value = val_raw.trim();
        if name.is_empty()
            || !is_valid_cookie_name(name)
            || !is_valid_cookie_value(value)
            || name.len().saturating_add(value.len()) > MAX_COOKIE_BYTES
        {
            return;
        }

        let mut domain = host.to_ascii_lowercase();
        let mut host_only = true;
        let mut path = default_cookie_path(&req_path);
        let mut secure = false;
        let mut http_only = false;
        let mut max_age: Option<i64> = None;
        let mut expires_hdr: Option<SystemTime> = None;

        for attr in parts {
            let attr = attr.trim();
            if attr.is_empty() {
                continue;
            }
            let (k, v) = match attr.split_once('=') {
                Some((k, v)) => (k.trim().to_ascii_lowercase(), Some(v.trim())),
                None => (attr.to_ascii_lowercase(), None),
            };
            match k.as_str() {
                "domain" => {
                    if let Some(d) = v {
                        let d = d.trim_start_matches('.').to_ascii_lowercase();
                        if is_allowed_cookie_domain(&host, &d) {
                            domain = d;
                            host_only = false;
                        } else {
                            // Reject cookies attempting to plant an invalid or public-suffix domain.
                            return;
                        }
                    }
                }
                "path" => {
                    if let Some(p) = v
                        && p.starts_with('/')
                        && !has_forbidden_cookie_ctl(p)
                        && p.len() <= 1024
                    {
                        path = p.to_owned();
                    }
                }
                "secure" => secure = true,
                "httponly" => {
                    if from_http {
                        http_only = true;
                    }
                }
                "max-age" => {
                    if let Some(secs) = v.and_then(|s| s.parse::<i64>().ok()) {
                        max_age = Some(secs);
                    }
                }
                "expires" => {
                    if let Some(date_str) = v
                        && let Some(ts) = parse_http_date(date_str)
                    {
                        expires_hdr = Some(ts);
                    }
                }
                _ => {}
            }
        }

        if secure && scheme != "https" && !from_http {
            return;
        }

        let now = SystemTime::now();
        self.prune_expired(now);

        // RFC 6265 §5.3: Max-Age takes precedence over Expires when both are present.
        let (expired, expires_at) = if let Some(secs) = max_age {
            if secs <= 0 {
                (true, None)
            } else {
                let clamped = (secs as u64).min(MAX_COOKIE_AGE_SECS);
                (false, now.checked_add(Duration::from_secs(clamped)))
            }
        } else if let Some(exp) = expires_hdr {
            if exp <= now {
                (true, None)
            } else {
                let max_exp = now.checked_add(Duration::from_secs(MAX_COOKIE_AGE_SECS));
                let capped = match max_exp {
                    Some(limit) if exp > limit => limit,
                    _ => exp,
                };
                (false, Some(capped))
            }
        } else {
            (false, None)
        };

        let new_cookie = Cookie {
            name: name.to_owned(),
            value: value.to_owned(),
            domain: domain.clone(),
            host_only,
            path: path.clone(),
            secure,
            http_only,
            expires_at,
        };
        let new_bytes = new_cookie.byte_len();
        if new_bytes > MAX_COOKIE_BYTES + 256 {
            return;
        }

        if let Some(pos) = self
            .cookies
            .iter()
            .position(|c| c.name == name && c.domain == domain && c.path == path)
        {
            if !from_http && self.cookies[pos].http_only {
                return;
            }
            let old_bytes = self.cookies[pos].byte_len();
            if expired {
                self.cookies.remove(pos);
                self.total_bytes = self.total_bytes.saturating_sub(old_bytes);
            } else if self.total_bytes.saturating_sub(old_bytes) + new_bytes <= MAX_JAR_BYTES {
                self.total_bytes = self.total_bytes.saturating_sub(old_bytes) + new_bytes;
                self.cookies[pos] = new_cookie;
            }
        } else if !expired {
            let dom_count = self.cookies.iter().filter(|c| c.domain == domain).count();
            if dom_count >= MAX_COOKIES_PER_DOMAIN
                || self.cookies.len() >= MAX_TOTAL_COOKIES
                || self.total_bytes.saturating_add(new_bytes) > MAX_JAR_BYTES
            {
                return;
            }
            self.total_bytes += new_bytes;
            self.cookies.push(new_cookie);
        }
    }

    /// Formats the `Cookie` header or `document.cookie` string for `url`.
    /// When `for_http == false`, omits `HttpOnly` cookies.
    pub fn header_for(&mut self, url: &str, for_http: bool) -> String {
        let Some((scheme, host, path)) = parse_url_scope(url) else {
            return String::new();
        };
        self.prune_expired(SystemTime::now());
        let is_https = scheme == "https";
        let host_lower = host.to_ascii_lowercase();
        let mut matched: Vec<&Cookie> = self
            .cookies
            .iter()
            .filter(|c| {
                if !for_http && c.http_only {
                    return false;
                }
                if c.secure && !is_https {
                    return false;
                }
                let dom_ok = if c.host_only {
                    host_lower == c.domain
                } else {
                    domain_matches(&host_lower, &c.domain)
                };
                dom_ok && path_matches(&path, &c.path)
            })
            .collect();
        matched.sort_by_key(|a| std::cmp::Reverse(a.path.len()));
        matched
            .into_iter()
            .map(|c| format!("{}={}", c.name, c.value))
            .collect::<Vec<_>>()
            .join("; ")
    }

    /// Returns all currently live cookies (for control API inspection).
    pub fn snapshot(&mut self) -> Vec<Cookie> {
        self.prune_expired(SystemTime::now());
        self.cookies.clone()
    }

    fn prune_expired(&mut self, now: SystemTime) {
        let mut freed = 0usize;
        self.cookies.retain(|c| {
            let keep = c.expires_at.is_none_or(|exp| exp > now);
            if !keep {
                freed += c.byte_len();
            }
            keep
        });
        self.total_bytes = self.total_bytes.saturating_sub(freed);
    }
}

fn has_forbidden_cookie_ctl(s: &str) -> bool {
    s.bytes().any(|b| b <= 0x1F || b == 0x7F)
}

fn is_valid_cookie_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b > 0x20 && b < 0x7F && !matches!(b, b';' | b'=' | b',' | b'"' | b'\\'))
}

fn is_valid_cookie_value(val: &str) -> bool {
    val.bytes().all(|b| (0x20..0x7F).contains(&b) && b != b';')
}

fn is_ip_host(host: &str) -> bool {
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    bare.parse::<IpAddr>().is_ok()
}

fn is_public_suffix(domain: &str) -> bool {
    if !domain.contains('.') {
        return true;
    }
    MULTI_LABEL_PUBLIC_SUFFIXES.contains(&domain)
}

fn is_allowed_cookie_domain(req_host: &str, cookie_domain: &str) -> bool {
    if cookie_domain.is_empty() || has_forbidden_cookie_ctl(cookie_domain) {
        return false;
    }
    let host = req_host.to_ascii_lowercase();
    if is_ip_host(&host) || is_ip_host(cookie_domain) {
        return host == cookie_domain;
    }
    if host == cookie_domain {
        return true;
    }
    if is_public_suffix(cookie_domain) {
        return false;
    }
    domain_matches(&host, cookie_domain)
}

/// Parses RFC 7231 / RFC 6265 `Expires` HTTP-dates (IMF-fixdate, RFC 850,
/// and ANSI C `asctime()` formats) into a UTC [`SystemTime`].
pub(crate) fn parse_http_date(raw: &str) -> Option<SystemTime> {
    let tokens: Vec<&str> = raw
        .split(|c: char| !c.is_ascii_alphanumeric() && c != ':')
        .filter(|s| !s.is_empty())
        .collect();
    // Extract (year, month 1..=12, day 1..=31, hour, minute, second).
    let mut year: Option<i32> = None;
    let mut month: Option<u32> = None;
    let mut day: Option<u32> = None;
    let mut hms: Option<(u32, u32, u32)> = None;

    for tok in tokens {
        if hms.is_none() && tok.contains(':') {
            let mut p = tok.split(':');
            let h = p.next()?.parse::<u32>().ok()?;
            let m = p.next()?.parse::<u32>().ok()?;
            let s = p.next()?.parse::<u32>().ok()?;
            if p.next().is_none() && h <= 23 && m <= 59 && s <= 60 {
                hms = Some((h, m, s.min(59)));
                continue;
            }
        }
        if month.is_none()
            && let Some(m) = parse_month(tok)
        {
            month = Some(m);
            continue;
        }
        if tok.bytes().all(|b| b.is_ascii_digit()) {
            if tok.len() == 4 && year.is_none() {
                year = tok.parse::<i32>().ok();
            } else if tok.len() <= 2 {
                let n = tok.parse::<u32>().ok()?;
                if day.is_none() && (1..=31).contains(&n) {
                    day = Some(n);
                } else if year.is_none() {
                    let y = i32::try_from(n).ok()?;
                    year = Some(if y >= 70 { 1900 + y } else { 2000 + y });
                }
            }
        }
    }

    let y = year?;
    let m = month?;
    let d = day?;
    let (hh, mm, ss) = hms?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    if y < 1970 {
        return Some(UNIX_EPOCH);
    }
    let days = days_from_civil(i64::from(y), m, d)?;
    if days < 0 {
        return Some(UNIX_EPOCH);
    }
    let total_secs = (days as u64)
        .checked_mul(86_400)?
        .checked_add(u64::from(hh) * 3_600 + u64::from(mm) * 60 + u64::from(ss))?;
    UNIX_EPOCH.checked_add(Duration::from_secs(total_secs))
}

fn parse_month(tok: &str) -> Option<u32> {
    if tok.len() < 3 {
        return None;
    }
    match tok[..3].to_ascii_lowercase().as_str() {
        "jan" => Some(1),
        "feb" => Some(2),
        "mar" => Some(3),
        "apr" => Some(4),
        "may" => Some(5),
        "jun" => Some(6),
        "jul" => Some(7),
        "aug" => Some(8),
        "sep" => Some(9),
        "oct" => Some(10),
        "nov" => Some(11),
        "dec" => Some(12),
        _ => None,
    }
}

/// Howard Hinnant's civil-from-epoch day count (UTC, 1970-01-01 = 0).
fn days_from_civil(year: i64, month: u32, day: u32) -> Option<i64> {
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = i64::from(month);
    let d = i64::from(day);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

fn parse_url_scope(url: &str) -> Option<(String, String, String)> {
    let (scheme, rest) = url.split_once("://")?;
    let scheme = scheme.to_ascii_lowercase();
    let (authority, path_q) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let host = if host_port.starts_with('[') {
        host_port.split(']').next().unwrap_or(host_port).to_owned() + "]"
    } else {
        host_port
            .split(':')
            .next()
            .unwrap_or(host_port)
            .to_ascii_lowercase()
    };
    if host.is_empty() {
        return None;
    }
    let path = path_q.split(['?', '#']).next().unwrap_or("/").to_owned();
    Some((scheme, host, path))
}

fn default_cookie_path(req_path: &str) -> String {
    if !req_path.starts_with('/') {
        return "/".to_owned();
    }
    match req_path.rfind('/') {
        Some(0) | None => "/".to_owned(),
        Some(idx) => req_path[..idx].to_owned(),
    }
}

fn domain_matches(host: &str, cookie_domain: &str) -> bool {
    let h = host.to_ascii_lowercase();
    let d = cookie_domain.to_ascii_lowercase();
    if h == d {
        return true;
    }
    if is_ip_host(&h) || is_ip_host(&d) {
        return false;
    }
    h.ends_with(&d) && h.as_bytes().get(h.len().saturating_sub(d.len() + 1)) == Some(&b'.')
}

fn path_matches(req_path: &str, cookie_path: &str) -> bool {
    if req_path == cookie_path {
        return true;
    }
    if req_path.starts_with(cookie_path) {
        return cookie_path.ends_with('/')
            || req_path.as_bytes().get(cookie_path.len()) == Some(&b'/');
    }
    false
}

#[cfg(test)]
mod tests {
    use super::CookieJar;

    #[test]
    fn cookie_jar_respects_http_only_path_secure_max_age_expires_public_suffix_and_crlf() {
        let mut jar = CookieJar::default();
        jar.store(
            "https://app.example.test/dashboard/index",
            "sid=secret; HttpOnly; Secure; Path=/dashboard",
            true,
        );
        jar.store(
            "https://app.example.test/dashboard/index",
            "theme=dark; Path=/",
            false,
        );

        assert_eq!(
            jar.header_for("https://app.example.test/dashboard/settings", true),
            "sid=secret; theme=dark"
        );
        assert_eq!(
            jar.header_for("https://app.example.test/dashboard/settings", false),
            "theme=dark"
        );
        assert_eq!(
            jar.header_for("http://app.example.test/dashboard/settings", true),
            "theme=dark"
        );

        // Extreme Max-Age must clamp cleanly without overflowing/panicking.
        jar.store(
            "https://app.example.test/",
            "huge=ok; Max-Age=9223372036854775807; Path=/",
            true,
        );
        assert!(
            jar.header_for("https://app.example.test/", true)
                .contains("huge=ok")
        );

        // Expires in the past deletes an existing cookie.
        jar.store(
            "https://app.example.test/",
            "huge=; Expires=Thu, 01 Jan 1970 00:00:00 GMT; Path=/",
            true,
        );
        assert!(
            !jar.header_for("https://app.example.test/", true)
                .contains("huge=")
        );

        // Public-suffix & single-label Domain cookies must be rejected.
        jar.store("https://evil.com/", "bad=1; Domain=com; Path=/", true);
        jar.store("https://evil.co.uk/", "bad2=1; Domain=co.uk; Path=/", true);
        assert_eq!(jar.header_for("https://bank.com/", true), "");
        assert_eq!(jar.header_for("https://bank.co.uk/", true), "");

        // Partial IP suffix Domain must be rejected.
        jar.store("http://127.0.0.1/", "ipbad=1; Domain=0.1; Path=/", true);
        assert_eq!(jar.header_for("http://127.0.0.1/", true), "");

        // CRLF injection in cookie value must be rejected.
        jar.store("https://app.example.test/", "a=1\r\nX-Injected: yes", false);
        assert!(
            !jar.header_for("https://app.example.test/", true)
                .contains("X-Injected")
        );

        // Max-Age=0 deletes cookie.
        jar.store(
            "https://app.example.test/",
            "theme=gone; Path=/; Max-Age=0",
            false,
        );
        assert_eq!(
            jar.header_for("https://app.example.test/dashboard/settings", false),
            ""
        );
    }
}
