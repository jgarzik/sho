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
    /// Original `(lexical, canonical)` root aliases when `--allow-read` or
    /// `--allow-write` traverses a host symlink (e.g. `/var/run` -> `/run`).
    pub(crate) allow_read_aliases: Vec<(PathBuf, PathBuf)>,
    pub(crate) allow_write: Vec<PathBuf>,
    pub(crate) allow_net: Vec<String>,
    pub(crate) allow_run: Vec<PathBuf>,
    pub(crate) allow_env: Vec<String>,
    pub(crate) env_files: Vec<PathBuf>,
}

impl SandboxPolicy {
    pub(crate) fn from_cli(cli: &Cli) -> Self {
        let mut allow_read = Vec::new();
        let mut allow_read_aliases = Vec::new();
        let mut allow_write = Vec::new();
        for p in &cli.allow_read {
            let lex = normalize_lexical_path(p);
            let canon = fs::canonicalize(p).unwrap_or_else(|_| lex.clone());
            if !allow_read.contains(&canon) {
                allow_read.push(canon.clone());
            }
            if lex != canon && !allow_read_aliases.iter().any(|(l, _)| l == &lex) {
                allow_read_aliases.push((lex, canon));
            }
        }
        for p in &cli.allow_write {
            let lex = normalize_lexical_path(p);
            let canon = fs::canonicalize(p).unwrap_or_else(|_| lex.clone());
            if !allow_write.contains(&canon) {
                allow_write.push(canon.clone());
            }
            if !allow_read.contains(&canon) {
                allow_read.push(canon.clone());
            }
            if lex != canon && !allow_read_aliases.iter().any(|(l, _)| l == &lex) {
                allow_read_aliases.push((lex, canon));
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
            allow_read_aliases,
            allow_write,
            allow_net: cli.allow_net.clone(),
            allow_run: cli.allow_run.clone(),
            allow_env: cli.allow_env.clone(),
            env_files: cli.env_file.clone(),
        }
    }

    /// Returns `true` if any sandbox restriction (deny or explicit allow-list) is active.
    pub(crate) fn is_sandboxed(&self) -> bool {
        self.deny_fs
            || self.deny_net
            || self.deny_run
            || self.deny_env
            || !self.allow_read.is_empty()
            || !self.allow_write.is_empty()
            || !self.allow_net.is_empty()
            || !self.allow_run.is_empty()
            || !self.allow_env.is_empty()
    }

    /// Reconstructs canonical CLI flags representing this sandbox policy so
    /// forked `shojs` children inherit the exact same capability restrictions.
    pub(crate) fn to_cli_args(&self) -> Vec<String> {
        let mut args = Vec::new();
        if self.deny_fs {
            args.push("--deny-fs".to_owned());
        }
        if self.deny_net {
            args.push("--deny-net".to_owned());
        }
        if self.deny_run {
            args.push("--deny-run".to_owned());
        }
        if self.deny_env {
            args.push("--deny-env".to_owned());
        }
        for dir in &self.allow_write {
            args.push(format!("--allow-write={}", dir.to_string_lossy()));
        }
        for dir in &self.allow_read {
            if !self.allow_write.contains(dir) {
                args.push(format!("--allow-read={}", dir.to_string_lossy()));
            }
        }
        for rule in &self.allow_net {
            args.push(format!("--allow-net={rule}"));
        }
        for prog in &self.allow_run {
            args.push(format!("--allow-run={}", prog.to_string_lossy()));
        }
        for key in &self.allow_env {
            args.push(format!("--allow-env={key}"));
        }
        for env_file in &self.env_files {
            args.push(format!("--env-file={}", env_file.to_string_lossy()));
        }
        args
    }

    /// Returns `true` if guest filesystem capabilities overlap `dir` (either an
    /// allowed root contains `dir`, `dir` contains an allowed root, or `/` is
    /// preopened unrestricted).
    pub(crate) fn fs_overlaps_dir(&self, dir: &Path) -> bool {
        if self.deny_fs {
            return false;
        }
        if self.allow_read.is_empty() && self.allow_write.is_empty() {
            return true;
        }
        let lex = normalize_lexical_path(dir);
        let canon = resolve_canonical_prefix(dir);
        let overlaps = |root: &Path| {
            canon.starts_with(root)
                || root.starts_with(&canon)
                || lex.starts_with(root)
                || root.starts_with(&lex)
        };
        self.allow_read.iter().any(|r| overlaps(r))
            || self.allow_write.iter().any(|r| overlaps(r))
            || self
                .allow_read_aliases
                .iter()
                .any(|(l, c)| overlaps(l) || overlaps(c))
    }

    /// Returns `true` if reading environment variable `key` is permitted.
    pub(crate) fn allows_env(&self, key: &str) -> bool {
        if self.deny_env {
            return false;
        }
        self.allow_env.is_empty() || self.allow_env.iter().any(|allowed| allowed == key)
    }

    /// Returns `true` if a lexical path (prior to `fs::canonicalize`) falls
    /// inside an allowed canonical or lexical root.
    pub(crate) fn allows_read_lexical(&self, lex_path: &Path) -> bool {
        if self.deny_fs {
            return false;
        }
        if self.allow_read.is_empty() {
            return true;
        }
        self.allow_read
            .iter()
            .any(|root| lex_path.starts_with(root))
            || self
                .allow_read_aliases
                .iter()
                .any(|(lex_root, _)| lex_path.starts_with(lex_root))
    }

    /// Returns `true` if a canonicalized path falls inside an allowed read root.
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
        self.apply_env_caps(caps)?;

        // 2. Filesystem directory capabilities: `(handle, path, writable)`.
        let preopened_dirs = self.apply_fs_caps(caps)?;

        // 3. Network & child-process spawn policies.
        self.apply_net_and_proc_caps(caps)?;

        // 4. Stdio descriptors (duplicated with O_CLOEXEC).
        if attach_stdio {
            let _ = caps.set_stdin_fd(0);
            let _ = caps.set_stdout_fd(1);
            let _ = caps.set_stderr_fd(2);
        }

        Ok(preopened_dirs)
    }

    fn apply_env_caps(&self, caps: &mut CapTable) -> Result<(), String> {
        if self.deny_env {
            if !self.env_files.is_empty() {
                return Err(
                    "--env-file cannot be combined with --deny-env/--deny-all without --allow-env"
                        .to_owned(),
                );
            }
            return Ok(());
        }
        let mut env_map: Vec<(String, String)> = std::env::vars()
            .filter(|(k, _)| k != "NODE_CHANNEL_FD" && k != "NODE_CHANNEL_SERIALIZATION_MODE")
            .collect();
        for env_path in &self.env_files {
            let raw = fs::read_to_string(env_path)
                .map_err(|e| format!("failed to read --env-file `{}`: {e}", env_path.display()))?;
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
        Ok(())
    }

    fn apply_fs_caps(&self, caps: &mut CapTable) -> Result<Vec<(u32, String, bool)>, String> {
        let mut preopened_dirs: Vec<(u32, String, bool)> = Vec::new();
        if self.deny_fs {
            return Ok(preopened_dirs);
        }
        if self.allow_read.is_empty() && self.allow_write.is_empty() {
            let h = caps
                .insert_dir("/", Rights::FS_ALL)
                .map_err(|e| format!("failed to preopen `/`: {e}"))?
                .map_err(|e| e.to_string())?;
            preopened_dirs.push((h.raw(), "/".to_owned(), true));
            return Ok(preopened_dirs);
        }
        let mut register_dir = |dir: &PathBuf,
                                rights: Rights,
                                writable: bool|
         -> Result<(), String> {
            let h = caps
                .insert_dir(dir, rights)
                .map_err(|e| format!("failed to preopen `{}`: {e}", dir.display()))?
                .map_err(|e| e.to_string())?;
            preopened_dirs.push((h.raw(), dir.to_string_lossy().into_owned(), writable));
            for (lex, canon) in &self.allow_read_aliases {
                if canon == dir {
                    preopened_dirs.push((h.raw(), lex.to_string_lossy().into_owned(), writable));
                }
            }
            Ok(())
        };
        for dir in &self.allow_write {
            register_dir(dir, Rights::FS_ALL, true)?;
        }
        for dir in &self.allow_read {
            if !self.allow_write.contains(dir) {
                register_dir(dir, Rights::FS_READ_ONLY, false)?;
            }
        }
        Ok(preopened_dirs)
    }

    fn apply_net_and_proc_caps(&self, caps: &mut CapTable) -> Result<(), String> {
        let net_policy = if self.deny_net {
            NetPolicy::deny_all()
        } else if self.allow_net.is_empty() {
            NetPolicy::allow_all()
        } else {
            build_net_policy_from_rules(&self.allow_net)?
        };
        caps.set_net_policy(net_policy);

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
        Ok(())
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
        if s.is_empty() {
            return Err(
                "empty --allow-net rule (omit value or pass `--allow-net=all` for unrestricted network access)"
                    .to_owned(),
            );
        }
        if s.eq_ignore_ascii_case("all") || s == "*" {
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

/// Resolves symlinks component-by-component on the raw path (matching kernel
/// path resolution so `symlink/..` resolves `symlink` BEFORE applying `..`),
/// preserving any trailing non-existent components.
pub(crate) fn resolve_canonical_prefix(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    let mut cur = PathBuf::new();
    let mut existing = true;
    for comp in abs.components() {
        match comp {
            Component::Prefix(p) => cur.push(p.as_os_str()),
            Component::RootDir => {
                cur.push(comp.as_os_str());
                existing = true;
            }
            Component::CurDir => {}
            Component::Normal(s) => {
                cur.push(s);
                if existing {
                    if let Ok(canon) = fs::canonicalize(&cur) {
                        cur = canon;
                    } else {
                        existing = false;
                    }
                }
            }
            Component::ParentDir => {
                // Because `cur` is canonicalized whenever `existing == true`,
                // any intermediate symlink was already expanded before popping.
                cur.pop();
                if let Ok(canon) = fs::canonicalize(&cur) {
                    cur = canon;
                    existing = true;
                }
            }
        }
    }
    cur
}
