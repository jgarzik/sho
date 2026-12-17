//! Capability-based sandbox policy mapped directly onto `shoken::CapTable`.

use std::fs;
use std::net::IpAddr;
use std::path::{Component, Path, PathBuf};

use shoken::{CapTable, NetAddrRule, NetPolicy, ProcPolicy, Rights};

use crate::cli::Cli;

/// Resolved capability policy mapped directly onto `shoken`'s default-deny `CapTable`.
#[derive(Clone, Debug, Default)]
pub(crate) struct SandboxPolicy {
    pub(crate) deny_fs: bool,
    pub(crate) deny_net: bool,
    pub(crate) deny_run: bool,
    pub(crate) deny_env: bool,
    pub(crate) allow_read: Vec<PathBuf>,
    pub(crate) allow_write: Vec<PathBuf>,
    pub(crate) allow_net: Vec<String>,
    pub(crate) allow_run: Vec<PathBuf>,
    pub(crate) allow_env: Vec<String>,
    pub(crate) env_files: Vec<PathBuf>,
}

impl SandboxPolicy {
    pub(crate) fn from_cli(cli: &Cli) -> Self {
        let mut allow_read: Vec<PathBuf> = cli
            .allow_read
            .iter()
            .map(|p| fs::canonicalize(p).unwrap_or_else(|_| normalize_lexical_path(p)))
            .collect();
        let allow_write: Vec<PathBuf> = cli
            .allow_write
            .iter()
            .map(|p| fs::canonicalize(p).unwrap_or_else(|_| normalize_lexical_path(p)))
            .collect();
        for w in &allow_write {
            if !allow_read.contains(w) {
                allow_read.push(w.clone());
            }
        }
        Self {
            deny_fs: (cli.deny_all || cli.deny_fs)
                && allow_read.is_empty()
                && allow_write.is_empty(),
            deny_net: (cli.deny_all || cli.deny_net) && cli.allow_net.is_empty(),
            deny_run: (cli.deny_all || cli.deny_run) && cli.allow_run.is_empty(),
            deny_env: (cli.deny_all || cli.deny_env) && cli.allow_env.is_empty(),
            allow_read,
            allow_write,
            allow_net: cli.allow_net.clone(),
            allow_run: cli.allow_run.clone(),
            allow_env: cli.allow_env.clone(),
            env_files: cli.env_file.clone(),
        }
    }

    /// Returns `true` if reading environment variable `key` is permitted.
    pub(crate) fn allows_env(&self, key: &str) -> bool {
        if self.deny_env {
            return false;
        }
        self.allow_env.is_empty() || self.allow_env.iter().any(|allowed| allowed == key)
    }

    /// Returns `true` if reading `path` (lexical or canonical) is permitted.
    pub(crate) fn allows_read(&self, path: &Path) -> bool {
        if self.deny_fs {
            return false;
        }
        if self.allow_read.is_empty() {
            return true;
        }
        self.allow_read.iter().any(|root| path.starts_with(root))
    }

    pub(crate) fn apply_to_caps(
        &self,
        caps: &mut CapTable,
        argv: Vec<String>,
        attach_stdio: bool,
    ) -> Result<Vec<(u32, String, bool)>, String> {
        caps.set_allow_log(true);
        caps.set_allow_code_load(true);
        caps.set_allow_random(true);
        caps.set_argv(argv);

        let cwd = std::env::current_dir()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "/".to_owned());
        caps.set_cwd(cwd);

        // 1. Environment variables (host env + `--env-file`, filtered by `--deny-env`/`--allow-env`).
        if !self.deny_env {
            let mut env_map: Vec<(String, String)> = std::env::vars().collect();
            for env_path in &self.env_files {
                let raw = fs::read_to_string(env_path).map_err(|e| {
                    format!("failed to read --env-file `{}`: {e}", env_path.display())
                })?;
                for (k, v) in parse_env_file(&raw) {
                    if let Some(slot) = env_map.iter_mut().find(|(ek, _)| ek == &k) {
                        slot.1 = v;
                    } else {
                        env_map.push((k, v));
                    }
                }
            }
            if !self.allow_env.is_empty() {
                env_map.retain(|(k, _)| self.allow_env.iter().any(|a| a == k));
            }
            caps.set_env(env_map);
        }

        // 2. Filesystem directory capabilities: `(handle, path, writable)`.
        let mut preopened_dirs: Vec<(u32, String, bool)> = Vec::new();
        if !self.deny_fs {
            if self.allow_read.is_empty() && self.allow_write.is_empty() {
                let h = caps
                    .insert_dir("/", Rights::FS_ALL)
                    .map_err(|e| format!("failed to preopen `/`: {e}"))?
                    .map_err(|e| e.to_string())?;
                preopened_dirs.push((h.raw(), "/".to_owned(), true));
            } else {
                for dir in &self.allow_write {
                    let h = caps
                        .insert_dir(dir, Rights::FS_ALL)
                        .map_err(|e| format!("failed to preopen `{}`: {e}", dir.display()))?
                        .map_err(|e| e.to_string())?;
                    preopened_dirs.push((h.raw(), dir.to_string_lossy().into_owned(), true));
                }
                for dir in &self.allow_read {
                    if self.allow_write.contains(dir) {
                        continue;
                    }
                    let h = caps
                        .insert_dir(dir, Rights::FS_READ_ONLY)
                        .map_err(|e| format!("failed to preopen `{}`: {e}", dir.display()))?
                        .map_err(|e| e.to_string())?;
                    preopened_dirs.push((h.raw(), dir.to_string_lossy().into_owned(), false));
                }
            }
        }

        // 3. Network policy.
        let net_policy = if self.deny_net {
            NetPolicy::deny_all()
        } else if self.allow_net.is_empty() {
            NetPolicy::allow_all()
        } else {
            build_net_policy_from_rules(&self.allow_net)?
        };
        caps.set_net_policy(net_policy);

        // 4. Child-process spawn policy.
        let proc_policy = if self.deny_run {
            ProcPolicy::deny_all()
        } else if self.allow_run.is_empty() {
            ProcPolicy {
                allow_spawn: true,
                allowed_programs: Vec::new(),
                max_children: 32,
                allowed_env_keys: None,
                allow_unsafe_env: true,
            }
        } else {
            ProcPolicy {
                allow_spawn: true,
                allowed_programs: self.allow_run.clone(),
                max_children: 32,
                allowed_env_keys: None,
                allow_unsafe_env: false,
            }
        };
        caps.set_proc_policy(proc_policy);

        // 5. Stdio descriptors (duplicated with O_CLOEXEC).
        if attach_stdio {
            let _ = caps.set_stdin_fd(0);
            let _ = caps.set_stdout_fd(1);
            let _ = caps.set_stderr_fd(2);
        }

        Ok(preopened_dirs)
    }
}

pub(crate) fn parse_env_file(raw: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let body = trimmed.strip_prefix("export ").unwrap_or(trimmed).trim();
        let Some((k, v_raw)) = body.split_once('=') else {
            continue;
        };
        let key = k.trim();
        if key.is_empty() {
            continue;
        }
        let mut val = v_raw.trim().to_owned();
        if ((val.starts_with('"') && val.ends_with('"'))
            || (val.starts_with('\'') && val.ends_with('\'')))
            && val.len() >= 2
        {
            val = val[1..val.len() - 1].to_owned();
        }
        out.push((key.to_owned(), val));
    }
    out
}

pub(crate) fn build_net_policy_from_rules(rules: &[String]) -> Result<NetPolicy, String> {
    let mut pol = NetPolicy::deny_all();
    for raw in rules {
        let s = raw.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("all") || s == "*" {
            return Ok(NetPolicy::allow_all());
        }
        if s.eq_ignore_ascii_case("dns") {
            pol.allow_dns = true;
            continue;
        }
        if s.eq_ignore_ascii_case("udp") {
            pol.allow_udp = true;
            continue;
        }
        if s.eq_ignore_ascii_case("listen") {
            pol.allow_tcp_listen = true;
            continue;
        }
        if let Some(port_raw) = s
            .strip_prefix("listen:")
            .or_else(|| s.strip_prefix("LISTEN:"))
        {
            let port: u16 = port_raw
                .parse()
                .map_err(|_| format!("invalid --allow-net listen port `{s}`"))?;
            pol.allow_tcp_listen = true;
            if !pol.allowed_bind_ports.contains(&port) {
                pol.allowed_bind_ports.push(port);
            }
            continue;
        }
        if s.eq_ignore_ascii_case("loopback") || s.eq_ignore_ascii_case("localhost") {
            pol.allow_tcp_connect = true;
            if s.eq_ignore_ascii_case("localhost") {
                pol.allow_dns = true;
            }
            pol.allowed_connect_addrs.push(NetAddrRule::cidr(
                IpAddr::V4(std::net::Ipv4Addr::new(127, 0, 0, 0)),
                8,
                None,
            ));
            pol.allowed_connect_addrs.push(NetAddrRule::exact(
                IpAddr::V6(std::net::Ipv6Addr::LOCALHOST),
                None,
            ));
            continue;
        }
        if s.starts_with('/') {
            pol.allow_unix = true;
            pol.allowed_unix_prefixes.push(PathBuf::from(s));
            continue;
        }
        if let Some((ip_part, prefix_str)) = s.split_once('/') {
            let ip: IpAddr = ip_part
                .parse()
                .map_err(|_| format!("invalid --allow-net CIDR `{s}`"))?;
            let prefix: u8 = prefix_str
                .parse()
                .map_err(|_| format!("invalid --allow-net prefix `{s}`"))?;
            let max_prefix = if ip.is_ipv4() { 32 } else { 128 };
            if prefix > max_prefix {
                return Err(format!(
                    "invalid --allow-net CIDR prefix `/{prefix}` for {ip} (max {max_prefix})"
                ));
            }
            pol.allow_tcp_connect = true;
            pol.allowed_connect_addrs
                .push(NetAddrRule::cidr(ip, prefix, None));
            continue;
        }
        if let Some((ip_part, port_str)) = s.rsplit_once(':')
            && ((s.starts_with('[') && ip_part.ends_with(']')) || !ip_part.contains(':'))
            && let Ok(port) = port_str.parse::<u16>()
            && let Ok(ip) = ip_part.trim_matches(['[', ']']).parse::<IpAddr>()
        {
            pol.allow_tcp_connect = true;
            pol.allowed_connect_addrs
                .push(NetAddrRule::exact(ip, Some(port)));
            continue;
        }
        let ip: IpAddr = s.trim_matches(['[', ']']).parse().map_err(|_| {
            format!(
                "invalid --allow-net rule `{s}` (use IP, CIDR, IP:PORT, `loopback`, `localhost`, `dns`, `udp`, `listen[:PORT]`, `all`, or `/unix/prefix`)"
            )
        })?;
        pol.allow_tcp_connect = true;
        pol.allowed_connect_addrs.push(NetAddrRule::exact(ip, None));
    }
    Ok(pol)
}

/// Lexically normalizes a filesystem path (resolving `.` and `..` without
/// dereferencing symlinks) so entry module specifiers match guest lexical paths.
pub(crate) fn normalize_lexical_path(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    let mut out = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(s) => out.push(s),
        }
    }
    out
}
