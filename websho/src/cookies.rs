//! In-memory RFC 6265 cookie jar supporting host/domain matching, path prefix
//! matching, `Secure`, `HttpOnly`, and `Max-Age`.

use std::time::{Duration, Instant};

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
    pub expires_at: Option<Instant>,
}

/// Origin/path-scoped in-memory cookie jar.
#[derive(Default, Debug)]
pub struct CookieJar {
    cookies: Vec<Cookie>,
}

impl CookieJar {
    /// Parses a `Set-Cookie` header or `document.cookie` assignment for `url`
    /// (`from_http == false` rejects overwriting `HttpOnly` cookies).
    pub fn store(&mut self, url: &str, raw: &str, from_http: bool) {
        let Some((scheme, host, req_path)) = parse_url_scope(url) else {
            return;
        };
        let mut parts = raw.split(';');
        let Some(first) = parts.next() else {
            return;
        };
        let Some((name_raw, val_raw)) = first.split_once('=') else {
            return;
        };
        let name = name_raw.trim();
        if name.is_empty() {
            return;
        }
        let value = val_raw.trim().to_owned();

        let mut domain = host.to_ascii_lowercase();
        let mut host_only = true;
        let mut path = default_cookie_path(&req_path);
        let mut secure = false;
        let mut http_only = false;
        let mut max_age: Option<i64> = None;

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
                        if !d.is_empty() && domain_matches(&host, &d) {
                            domain = d;
                            host_only = false;
                        }
                    }
                }
                "path" => {
                    if let Some(p) = v
                        && p.starts_with('/')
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
                _ => {}
            }
        }

        if secure && scheme != "https" && !from_http {
            return;
        }

        let now = Instant::now();
        self.prune_expired(now);

        let expired = max_age.is_some_and(|s| s <= 0);
        let expires_at = max_age
            .filter(|&s| s > 0)
            .map(|s| now + Duration::from_secs(s as u64));

        if let Some(pos) = self
            .cookies
            .iter()
            .position(|c| c.name == name && c.domain == domain && c.path == path)
        {
            if !from_http && self.cookies[pos].http_only {
                return;
            }
            if expired {
                self.cookies.remove(pos);
            } else {
                self.cookies[pos] = Cookie {
                    name: name.to_owned(),
                    value,
                    domain,
                    host_only,
                    path,
                    secure,
                    http_only,
                    expires_at,
                };
            }
        } else if !expired && self.cookies.len() < 4_096 {
            self.cookies.push(Cookie {
                name: name.to_owned(),
                value,
                domain,
                host_only,
                path,
                secure,
                http_only,
                expires_at,
            });
        }
    }

    /// Formats the `Cookie` header or `document.cookie` string for `url`.
    /// When `for_http == false`, omits `HttpOnly` cookies.
    pub fn header_for(&mut self, url: &str, for_http: bool) -> String {
        let Some((scheme, host, path)) = parse_url_scope(url) else {
            return String::new();
        };
        self.prune_expired(Instant::now());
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
        self.prune_expired(Instant::now());
        self.cookies.clone()
    }

    fn prune_expired(&mut self, now: Instant) {
        self.cookies
            .retain(|c| c.expires_at.is_none_or(|exp| exp > now));
    }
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
    fn cookie_jar_respects_http_only_path_secure_and_max_age() {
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

        // HTTP over HTTPS sees both; document.cookie hides HttpOnly.
        assert_eq!(
            jar.header_for("https://app.example.test/dashboard/settings", true),
            "sid=secret; theme=dark"
        );
        assert_eq!(
            jar.header_for("https://app.example.test/dashboard/settings", false),
            "theme=dark"
        );
        // HTTP (non-HTTPS) hides Secure cookie.
        assert_eq!(
            jar.header_for("http://app.example.test/dashboard/settings", true),
            "theme=dark"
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
