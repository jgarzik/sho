mod service;
mod tls_provider;

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use clap::{ArgAction, Parser, ValueEnum};
use shoken::{
    CapTable, ChannelEndpoint, DomainHandle, DomainSpec, Engine, InstanceConfig, Kernel, Module,
    NetAddrRule, NetPolicy, ProcPolicy, Rights, Val,
};

use crate::service::{HostServiceBroker, WorkerSpawnCtx};

shoken::include_builtin!(js);
shoken::include_builtin!(regexp);
shoken::include_builtin!(unicode);

/// Compiled-in guest WebAssembly components embedded in this binary.
const KNOWN_BUILTINS: &[&str] = &["js", "regexp", "unicode"];

/// WebAssembly binary magic header (`\0asm`).
const WASM_MAGIC: &[u8; 4] = b"\0asm";

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum InputType {
    Js,
    Commonjs,
    Module,
    Wasm,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct BuiltinOverride {
    name: String,
    path: PathBuf,
}

fn parse_builtin_override(raw: &str) -> Result<BuiltinOverride, String> {
    let Some((name, path)) = raw.split_once('=') else {
        return Err(format!(
            "invalid --builtin `{raw}` (expected `NAME=PATH`, e.g. `js=./shomado_js.wasm`)"
        ));
    };
    validate_builtin_name(name)?;
    if path.is_empty() {
        return Err(format!("missing file path in --builtin `{raw}`"));
    }
    Ok(BuiltinOverride {
        name: name.to_owned(),
        path: PathBuf::from(path),
    })
}

fn validate_builtin_name(name: &str) -> Result<String, String> {
    if KNOWN_BUILTINS.contains(&name) {
        Ok(name.to_owned())
    } else {
        Err(format!(
            "unknown builtin `{name}` (available builtins: {})",
            KNOWN_BUILTINS.join(", ")
        ))
    }
}

fn parse_workers(raw: &str) -> Result<usize, String> {
    let n: usize = raw
        .parse()
        .map_err(|_| format!("invalid --workers integer `{raw}`"))?;
    if n == 0 {
        return Err("--workers must be at least 1".to_owned());
    }
    Ok(n)
}

/// Node-compatible CLI (`shojs`) built on `shoken` and `shomado`.
#[derive(Debug, Parser)]
#[command(
    name = "shojs",
    version = shoken::version(),
    disable_version_flag = true,
    about = "x86-64-v3 WebAssembly microkernel and Node.js-compatible JavaScript runtime",
    override_usage = "shojs [OPTIONS] [ENTRY] [ARGS]..."
)]
struct Cli {
    /// Print version information
    #[arg(short = 'v', long = "version", action = ArgAction::Version)]
    _version: (),

    /// Evaluate JavaScript code (does not print the final expression value)
    #[arg(
        short = 'e',
        long = "eval",
        value_name = "CODE",
        conflicts_with = "print"
    )]
    eval: Option<String>,

    /// Evaluate JavaScript code and print the final result
    #[arg(
        short = 'p',
        long = "print",
        value_name = "CODE",
        conflicts_with = "eval"
    )]
    print: Option<String>,

    /// Preload CommonJS module(s) before executing the entrypoint (repeatable)
    #[arg(short = 'r', long = "require", value_name = "MODULE", action = ArgAction::Append)]
    require: Vec<String>,

    /// Custom package.json export condition(s) (repeatable)
    #[arg(short = 'C', long = "conditions", value_name = "COND", action = ArgAction::Append)]
    conditions: Vec<String>,

    /// Load environment variables from a `.env` file (repeatable)
    #[arg(long = "env-file", value_name = "PATH", action = ArgAction::Append)]
    env_file: Vec<PathBuf>,

    /// Force entrypoint type instead of auto-detecting `.wasm` / `.mjs` / `package.json`
    #[arg(long = "input-type", value_enum, value_name = "TYPE")]
    input_type: Option<InputType>,

    /// Exported function to invoke when executing a raw WebAssembly module
    #[arg(long = "wasm-func", value_name = "EXPORT", default_value = "_start")]
    wasm_func: String,

    /// Maximum execution fuel budget (unlimited if omitted)
    #[arg(long = "fuel", value_name = "N")]
    fuel: Option<u64>,

    /// Number of SMP kernel worker threads
    #[arg(
        long = "workers",
        value_name = "N",
        default_value_t = 2,
        value_parser = parse_workers
    )]
    workers: usize,

    /// Start from a strict default-deny sandbox (selectively re-enable with `--allow-*`)
    #[arg(long = "deny-all")]
    deny_all: bool,

    /// Deny filesystem access (override specific paths with `--allow-read`/`--allow-write`)
    #[arg(long = "deny-fs")]
    deny_fs: bool,

    /// Deny network and DNS access (override targets with `--allow-net`)
    #[arg(long = "deny-net")]
    deny_net: bool,

    /// Deny spawning child processes (override executables with `--allow-run`)
    #[arg(long = "deny-run")]
    deny_run: bool,

    /// Deny environment variable access (override keys with `--allow-env`)
    #[arg(long = "deny-env")]
    deny_env: bool,

    /// Allow read-only filesystem access to directory PATH (repeatable)
    #[arg(long = "allow-read", value_name = "DIR", action = ArgAction::Append)]
    allow_read: Vec<PathBuf>,

    /// Allow read-write filesystem access to directory PATH (repeatable)
    #[arg(long = "allow-write", value_name = "DIR", action = ArgAction::Append)]
    allow_write: Vec<PathBuf>,

    /// Allow network access (`--allow-net` for all, or `--allow-net=RULE` with `IP[:PORT]`, `CIDR`, `loopback`, `/unix`, `dns`, `udp`, `listen[:PORT]`)
    #[arg(
        long = "allow-net",
        value_name = "RULE",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "all",
        action = ArgAction::Append
    )]
    allow_net: Vec<String>,

    /// Allow spawning an absolute executable path (repeatable)
    #[arg(long = "allow-run", value_name = "ABS_PATH", action = ArgAction::Append)]
    allow_run: Vec<PathBuf>,

    /// Allow reading specific environment variable key(s) (repeatable)
    #[arg(long = "allow-env", value_name = "KEY", action = ArgAction::Append)]
    allow_env: Vec<String>,

    /// Disable autoloading all compiled-in modules (currently: js, regexp, unicode)
    #[arg(long = "no-builtins")]
    no_builtins: bool,

    /// Disable autoloading a specific compiled-in module (repeatable)
    #[arg(
        long = "no-builtin",
        value_name = "NAME",
        action = ArgAction::Append,
        value_parser = validate_builtin_name
    )]
    no_builtin: Vec<String>,

    /// Load a builtin module from a `.wasm` file instead of the compiled-in module
    #[arg(
        long = "builtin",
        value_name = "NAME=PATH",
        action = ArgAction::Append,
        value_parser = parse_builtin_override
    )]
    builtin: Vec<BuiltinOverride>,

    /// Script or WebAssembly module path (`-` reads stdin; omit on TTY for REPL),
    /// followed by any arguments forwarded to the script (not parsed as `shojs` flags)
    #[arg(value_name = "ENTRY", trailing_var_arg = true)]
    entry_and_args: Vec<String>,
}

impl Cli {
    fn entry(&self) -> Option<&str> {
        self.entry_and_args.first().map(String::as_str)
    }

    fn script_args(&self) -> &[String] {
        if self.eval.is_some() || self.print.is_some() {
            &self.entry_and_args
        } else {
            self.entry_and_args.get(1..).unwrap_or(&[])
        }
    }
}

/// Resolved capability policy mapped directly onto `shoken`'s default-deny `CapTable`.
#[derive(Clone, Debug, Default)]
pub struct SandboxPolicy {
    pub deny_fs: bool,
    pub deny_net: bool,
    pub deny_run: bool,
    pub deny_env: bool,
    pub allow_read: Vec<PathBuf>,
    pub allow_write: Vec<PathBuf>,
    pub allow_net: Vec<String>,
    pub allow_run: Vec<PathBuf>,
    pub allow_env: Vec<String>,
    pub env_files: Vec<PathBuf>,
}

impl SandboxPolicy {
    fn from_cli(cli: &Cli) -> Self {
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

    fn apply_to_caps(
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

fn parse_env_file(raw: &str) -> Vec<(String, String)> {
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

fn build_net_policy_from_rules(rules: &[String]) -> Result<NetPolicy, String> {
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

struct BuiltinRegistry {
    disable_all: bool,
    disabled: HashSet<String>,
    overrides: HashMap<String, PathBuf>,
}

impl BuiltinRegistry {
    fn from_cli(cli: &Cli) -> Self {
        let disabled = cli.no_builtin.iter().cloned().collect();
        let mut overrides = HashMap::new();
        for ov in &cli.builtin {
            overrides.insert(ov.name.clone(), ov.path.clone());
        }
        Self {
            disable_all: cli.no_builtins,
            disabled,
            overrides,
        }
    }

    fn resolve(&self, name: &str) -> Result<Arc<Module>, String> {
        if let Some(path) = self.overrides.get(name) {
            let bytes = fs::read(path).map_err(|e| {
                format!(
                    "failed to read builtin `{name}` at `{}`: {e}",
                    path.display()
                )
            })?;
            return Engine::new()
                .compile(&bytes)
                .map_err(|e| format!("failed to compile builtin `{name}`: {e}"));
        }
        if self.disable_all || self.disabled.contains(name) {
            return Err(format!(
                "compiled-in module `{name}` is disabled (pass `--builtin {name}=<path.wasm>` to supply one)"
            ));
        }
        match name {
            "js" => Ok(js::compiled_module()),
            "regexp" => Ok(regexp::compiled_module()),
            "unicode" => Ok(unicode::compiled_module()),
            other => Err(format!("unknown builtin module `{other}`")),
        }
    }
}

/// Extracts a top-level string property from a JSON object without matching
/// identically named keys inside nested objects or arrays (e.g., `repository.type`).
fn extract_top_level_json_string(raw: &str, target_key: &str) -> Option<String> {
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    let skip_ws = |i: &mut usize| {
        while *i < bytes.len() && bytes[*i].is_ascii_whitespace() {
            *i += 1;
        }
    };
    let read_str = |i: &mut usize| -> Option<String> {
        if bytes.get(*i) != Some(&b'"') {
            return None;
        }
        *i += 1;
        let mut out = String::new();
        while *i < bytes.len() {
            let b = bytes[*i];
            *i += 1;
            if b == b'"' {
                return Some(out);
            }
            if b == b'\\' {
                let esc = *bytes.get(*i)?;
                *i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = std::str::from_utf8(bytes.get(*i..*i + 4)?).ok()?;
                        *i += 4;
                        let cp = u32::from_str_radix(hex, 16).ok()?;
                        out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                    }
                    other => out.push(other as char),
                }
            } else if b < 0x80 {
                out.push(b as char);
            } else {
                // Multi-byte UTF-8 sequence starting at `*i - 1`; `raw` is already
                // validated UTF-8 so decode one char in O(1).
                let start = *i - 1;
                let ch = raw[start..].chars().next()?;
                out.push(ch);
                *i = start + ch.len_utf8();
            }
        }
        None
    };

    skip_ws(&mut i);
    if bytes.get(i) != Some(&b'{') {
        return None;
    }
    i += 1;
    let mut depth = 1usize;
    let mut expect_key = true;
    loop {
        skip_ws(&mut i);
        if i >= bytes.len() {
            return None;
        }
        if depth == 1 && expect_key && bytes[i] == b'"' {
            let key = read_str(&mut i)?;
            skip_ws(&mut i);
            if bytes.get(i) != Some(&b':') {
                return None;
            }
            i += 1;
            skip_ws(&mut i);
            expect_key = false;
            if key == target_key && bytes.get(i) == Some(&b'"') {
                return read_str(&mut i);
            }
            continue;
        }
        match bytes[i] {
            b'"' => {
                let _ = read_str(&mut i)?;
            }
            b',' if depth == 1 => {
                expect_key = true;
                i += 1;
            }
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth -= 1;
                i += 1;
                if depth == 0 {
                    return None;
                }
            }
            _ => i += 1,
        }
    }
}

/// Checks nearest ancestor `package.json` for top-level `"type": "module"`.
fn nearest_package_is_esm(path: &Path) -> bool {
    let mut cur = path.parent();
    while let Some(dir) = cur {
        let pkg = dir.join("package.json");
        if pkg.is_file() {
            if let Ok(raw) = fs::read_to_string(&pkg)
                && let Some(ty) = extract_top_level_json_string(&raw, "type")
            {
                return ty == "module";
            }
            return false;
        }
        cur = dir.parent();
    }
    false
}

fn detect_input_type(explicit: Option<InputType>, path: Option<&Path>, bytes: &[u8]) -> InputType {
    if let Some(ty) = explicit {
        return ty;
    }
    if let Some(p) = path
        && let Some(ext) = p.extension().and_then(|e| e.to_str())
    {
        if ext.eq_ignore_ascii_case("wasm") {
            return InputType::Wasm;
        }
        if ext.eq_ignore_ascii_case("mjs") {
            return InputType::Module;
        }
        if ext.eq_ignore_ascii_case("cjs") {
            return InputType::Commonjs;
        }
        if ext.eq_ignore_ascii_case("js") && nearest_package_is_esm(p) {
            return InputType::Module;
        }
    }
    if bytes.starts_with(WASM_MAGIC) {
        return InputType::Wasm;
    }
    InputType::Js
}

fn build_node_argv(entry_label: &str, script_args: &[String]) -> Vec<String> {
    let exe = std::env::current_exe()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "shojs".to_owned());
    let mut argv = Vec::with_capacity(2 + script_args.len());
    argv.push(exe);
    if !entry_label.is_empty() {
        argv.push(entry_label.to_owned());
    }
    argv.extend_from_slice(script_args);
    argv
}

fn sanitize_boot_line_value(raw: &str) -> String {
    raw.replace('\r', "\\u000d").replace('\n', "\\u000a")
}

#[allow(clippy::too_many_arguments)]
fn format_node_boot_envelope(
    svc_req: u32,
    svc_rep: u32,
    evt_rx: u32,
    parent_rx: u32,
    parent_tx: u32,
    worker_id: u32,
    worker_data: Option<&str>,
    dirs: &[(u32, String, bool)],
    conditions: &[String],
    preloads: &[String],
    entry_path: Option<&str>,
    mode: &str,
    print_result: bool,
) -> Vec<u8> {
    let mut s = String::from("\0NODE_HOST\n");
    s.push_str(&format!("svc_req={svc_req}\n"));
    s.push_str(&format!("svc_rep={svc_rep}\n"));
    s.push_str(&format!("evt_rx={evt_rx}\n"));
    s.push_str(&format!("parent_rx={parent_rx}\n"));
    s.push_str(&format!("parent_tx={parent_tx}\n"));
    s.push_str(&format!("worker_id={worker_id}\n"));
    if let Some(wd) = worker_data {
        let safe = sanitize_boot_line_value(wd);
        s.push_str(&format!("worker_data={safe}\n"));
    }
    for (h, path, writable) in dirs {
        let safe = sanitize_boot_line_value(path);
        s.push_str(&format!("dir={h}:{safe}\n"));
        if !writable {
            s.push_str(&format!("ro_dir={h}\n"));
        }
    }
    for c in conditions {
        let safe = sanitize_boot_line_value(c);
        s.push_str(&format!("cond={safe}\n"));
    }
    for r in preloads {
        let safe = sanitize_boot_line_value(r);
        s.push_str(&format!("require={safe}\n"));
    }
    if let Some(ep) = entry_path {
        let safe = sanitize_boot_line_value(ep);
        s.push_str(&format!("entry={safe}\n"));
    }
    s.push_str(&format!("mode={mode}\n"));
    s.push_str(&format!("print={}\n", u8::from(print_result)));
    s.into_bytes()
}

/// Spawns a child `node:worker_threads` domain on the same `Kernel`.
#[allow(clippy::too_many_arguments)]
pub fn spawn_worker_domain(
    ctx: WorkerSpawnCtx,
    worker_id: u32,
    is_eval: bool,
    code_or_path: String,
    worker_data_json: String,
    worker_cwd: Option<String>,
    from_parent_rx: ChannelEndpoint,
    from_worker_tx: ChannelEndpoint,
) -> Result<DomainHandle, String> {
    // Validate & read file-backed worker entrypoints BEFORE spawning any
    // domain or service thread, strictly honoring `ctx.policy` FS confinement
    // and the parent domain's `process.chdir()` working directory.
    let (script_body, entry_path, is_esm) = if is_eval {
        (code_or_path.clone(), None, false)
    } else {
        if ctx.policy.deny_fs {
            return Err("EACCES: filesystem access denied by sandbox policy".to_owned());
        }
        let raw_path = Path::new(&code_or_path);
        let joined = if raw_path.is_absolute() {
            raw_path.to_path_buf()
        } else if let Some(ref cwd) = worker_cwd {
            Path::new(cwd).join(raw_path)
        } else {
            raw_path.to_path_buf()
        };
        let lex = normalize_lexical_path(&joined);
        if !ctx.policy.allow_read.is_empty()
            && !ctx.policy.allow_read.iter().any(|r| lex.starts_with(r))
        {
            return Err("EACCES: worker script outside allowed read roots".to_owned());
        }
        let canon = fs::canonicalize(&lex)
            .map_err(|e| format!("failed to resolve worker script `{code_or_path}`: {e}"))?;
        if !ctx.policy.allow_read.is_empty()
            && !ctx.policy.allow_read.iter().any(|r| canon.starts_with(r))
        {
            return Err("EACCES: worker script outside allowed read roots".to_owned());
        }
        let body = fs::read_to_string(&canon)
            .map_err(|e| format!("failed to read worker script `{code_or_path}`: {e}"))?;
        let esm = matches!(
            detect_input_type(None, Some(&canon), body.as_bytes()),
            InputType::Module
        );
        (body, Some(canon.to_string_lossy().into_owned()), esm)
    };

    let (in_tx, in_rx) = ctx.kernel.create_channel(8, 16 * 1024 * 1024);
    let (out_tx, out_rx) = ctx.kernel.create_channel(8, 16 * 1024 * 1024);
    let (svc_req_tx, svc_req_rx) = ctx.kernel.create_channel(16, 16 * 1024 * 1024);
    let (svc_rep_tx, svc_rep_rx) = ctx.kernel.create_channel(16, 16 * 1024 * 1024);
    let (evt_tx, evt_rx) = ctx.kernel.create_channel(64, 16 * 1024 * 1024);

    let mut caps = CapTable::new();
    let argv = build_node_argv(
        if is_eval {
            "[worker eval]"
        } else {
            entry_path.as_deref().unwrap_or(&code_or_path)
        },
        &[],
    );
    let dirs = ctx.policy.apply_to_caps(&mut caps, argv, true)?;
    if let Some(ref cwd) = worker_cwd {
        caps.set_cwd(cwd.clone());
    }
    let h_in = caps.insert(in_rx).map_err(|e| e.to_string())?;
    let h_out = caps.insert(out_tx).map_err(|e| e.to_string())?;
    let h_svc_req = caps.insert(svc_req_tx).map_err(|e| e.to_string())?;
    let h_svc_rep = caps.insert(svc_rep_rx).map_err(|e| e.to_string())?;
    let h_evt_rx = caps.insert(evt_rx).map_err(|e| e.to_string())?;
    let h_parent_rx = caps.insert(from_parent_rx).map_err(|e| e.to_string())?;
    let h_parent_tx = caps
        .insert(
            from_worker_tx
                .try_clone()
                .ok_or_else(|| "failed to clone worker sender".to_owned())?,
        )
        .map_err(|e| e.to_string())?;

    let broker = HostServiceBroker::new(
        Instant::now(),
        ctx.policy.clone(),
        Some(ctx.clone()),
        Some(evt_tx),
    );
    std::thread::Builder::new()
        .name(format!("shojs-worker-svc-{worker_id}"))
        .spawn(move || broker.run_loop(svc_req_rx, svc_rep_tx))
        .map_err(|e| format!("failed to spawn worker service thread: {e}"))?;

    let mut spec = DomainSpec::new(Arc::clone(&ctx.js_mod), "eval_ipc")
        .with_linked_module("unicode", Arc::clone(&ctx.unicode_mod))
        .with_linked_module("regexp", Arc::clone(&ctx.regexp_mod));
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    spec.log_sink = Some(Arc::new(|line: &str| println!("{line}")));
    spec.config = InstanceConfig {
        fuel_budget: ctx.fuel,
        ..InstanceConfig::default()
    };

    let domain_handle = ctx.kernel.spawn(spec).map_err(|e| e.to_string())?;
    let mode = if is_esm {
        "module"
    } else if entry_path.is_some() {
        "commonjs"
    } else {
        "script"
    };
    let boot = format_node_boot_envelope(
        h_svc_req.raw(),
        h_svc_rep.raw(),
        h_evt_rx.raw(),
        h_parent_rx.raw(),
        h_parent_tx.raw(),
        worker_id,
        Some(&worker_data_json),
        &dirs,
        &ctx.conditions,
        &[],
        entry_path.as_deref(),
        mode,
        false,
    );

    // Drive worker boot & exit notification on a tiny monitor thread so parent returns immediately.
    let worker_entry_spec = entry_path.clone();
    std::thread::Builder::new()
        .name(format!("shojs-worker-run-{worker_id}"))
        .spawn(move || {
            let _ = in_tx.send_blocking(boot);
            if let Ok(boot_reply) = out_rx.recv_blocking() {
                let s = String::from_utf8_lossy(&boot_reply);
                if let Some(rest) = s.strip_prefix("\0EXIT") {
                    let code_str = rest.split('\n').next().unwrap_or("0");
                    let _ =
                        from_worker_tx.send_blocking(format!("\0WEXIT\n{code_str}").into_bytes());
                    return;
                } else if let Some(err_msg) = s.strip_prefix("Error: ") {
                    let _ = from_worker_tx.send_blocking(format!("\0WERR\n{err_msg}").into_bytes());
                    let _ = from_worker_tx.send_blocking(b"\0WEXIT\n1".to_vec());
                    return;
                }
            }
            if is_esm && let Some(ref ep) = worker_entry_spec {
                let mut reg = Vec::with_capacity(6 + ep.len() + script_body.len());
                reg.extend_from_slice(b"\0MOD\n");
                reg.extend_from_slice(ep.as_bytes());
                reg.push(b'\n');
                reg.extend_from_slice(script_body.as_bytes());
                let _ = in_tx.send_blocking(reg);
                let _ = out_rx.recv_blocking();
                let _ = in_tx.send_blocking(format!("\0RUN_MOD\n{ep}").into_bytes());
            } else {
                let _ = in_tx.send_blocking(script_body.into_bytes());
            }
            drop(in_tx);
            match out_rx.recv_blocking() {
                Ok(reply) => {
                    let s = String::from_utf8_lossy(&reply);
                    if let Some(rest) = s.strip_prefix("\0EXIT") {
                        let code_str = rest.split('\n').next().unwrap_or("0");
                        let _ = from_worker_tx
                            .send_blocking(format!("\0WEXIT\n{code_str}").into_bytes());
                    } else if let Some(err_msg) = s.strip_prefix("Error: ") {
                        let _ =
                            from_worker_tx.send_blocking(format!("\0WERR\n{err_msg}").into_bytes());
                        let _ = from_worker_tx.send_blocking(b"\0WEXIT\n1".to_vec());
                    } else {
                        let _ = from_worker_tx.send_blocking(b"\0WEXIT\n0".to_vec());
                    }
                }
                Err(_) => {
                    let _ = from_worker_tx.send_blocking(b"\0WEXIT\n1".to_vec());
                }
            }
        })
        .map_err(|e| format!("failed to spawn worker driver: {e}"))?;

    Ok(domain_handle)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => ExitCode::from(code),
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<u8, String> {
    let builtins = BuiltinRegistry::from_cli(&cli);
    let policy = SandboxPolicy::from_cli(&cli);
    let fuel = cli.fuel.unwrap_or(u64::MAX);

    // 1. `-e` / `--eval` or `-p` / `--print` inline JavaScript evaluation.
    if let Some(code) = cli.eval.as_deref().or(cli.print.as_deref()) {
        if cli.input_type == Some(InputType::Wasm) {
            return Err("--eval/--print cannot be combined with `--input-type wasm`".to_owned());
        }
        let argv = build_node_argv("", cli.script_args());
        let print_result = cli.print.is_some();
        let js_mod = builtins.resolve("js")?;
        let unicode_mod = builtins.resolve("unicode")?;
        let regexp_mod = builtins.resolve("regexp")?;
        if cli.input_type == Some(InputType::Module) {
            return run_js_module(
                js_mod,
                unicode_mod,
                regexp_mod,
                None,
                code,
                fuel,
                cli.workers,
                &policy,
                argv,
                &cli.conditions,
                &cli.require,
            );
        }
        return run_js_script(
            js_mod,
            unicode_mod,
            regexp_mod,
            None,
            code,
            print_result,
            fuel,
            cli.workers,
            &policy,
            argv,
            &cli.conditions,
            &cli.require,
        );
    }

    // 2. Explicit file path or `-` (stdin).
    if let Some(entry) = cli.entry() {
        let forwarded = cli.script_args();
        if entry == "-" {
            let mut bytes = Vec::new();
            io::stdin()
                .read_to_end(&mut bytes)
                .map_err(|e| format!("failed to read stdin: {e}"))?;
            let argv = build_node_argv("-", forwarded);
            return run_bytes(
                &builtins,
                cli.input_type,
                None,
                &bytes,
                &cli.wasm_func,
                fuel,
                cli.workers,
                &policy,
                argv,
                &cli.conditions,
                &cli.require,
            );
        }
        let path = Path::new(entry);
        let bytes = fs::read(path).map_err(|e| format!("failed to read `{entry}`: {e}"))?;
        let abs_entry = fs::canonicalize(path).unwrap_or_else(|_| normalize_lexical_path(path));
        let argv = build_node_argv(&abs_entry.to_string_lossy(), forwarded);
        return run_bytes(
            &builtins,
            cli.input_type,
            Some(&abs_entry),
            &bytes,
            &cli.wasm_func,
            fuel,
            cli.workers,
            &policy,
            argv,
            &cli.conditions,
            &cli.require,
        );
    }

    // 3. No positional entrypoint: piped stdin executes; interactive TTY launches REPL.
    if !io::stdin().is_terminal() {
        let mut bytes = Vec::new();
        io::stdin()
            .read_to_end(&mut bytes)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        let argv = build_node_argv("", &[]);
        return run_bytes(
            &builtins,
            cli.input_type,
            None,
            &bytes,
            &cli.wasm_func,
            fuel,
            cli.workers,
            &policy,
            argv,
            &cli.conditions,
            &cli.require,
        );
    }

    if cli.input_type == Some(InputType::Wasm) {
        return Err("cannot start interactive REPL with `--input-type wasm`".to_owned());
    }
    let js_mod = builtins.resolve("js")?;
    let unicode_mod = builtins.resolve("unicode")?;
    let regexp_mod = builtins.resolve("regexp")?;
    run_repl(
        js_mod,
        unicode_mod,
        regexp_mod,
        fuel,
        cli.workers,
        &policy,
        &cli.conditions,
        &cli.require,
    )?;
    Ok(0)
}

#[allow(clippy::too_many_arguments)]
fn run_bytes(
    builtins: &BuiltinRegistry,
    explicit_type: Option<InputType>,
    path: Option<&Path>,
    bytes: &[u8],
    wasm_func: &str,
    fuel: u64,
    workers: usize,
    policy: &SandboxPolicy,
    argv: Vec<String>,
    conditions: &[String],
    preloads: &[String],
) -> Result<u8, String> {
    match detect_input_type(explicit_type, path, bytes) {
        InputType::Wasm => {
            run_wasm_bytes(bytes, wasm_func, fuel, workers)?;
            Ok(0)
        }
        InputType::Js | InputType::Commonjs => {
            let script = std::str::from_utf8(bytes)
                .map_err(|e| format!("script is not valid UTF-8: {e}"))?;
            let js_mod = builtins.resolve("js")?;
            let unicode_mod = builtins.resolve("unicode")?;
            let regexp_mod = builtins.resolve("regexp")?;
            run_js_script(
                js_mod,
                unicode_mod,
                regexp_mod,
                path,
                script,
                false,
                fuel,
                workers,
                policy,
                argv,
                conditions,
                preloads,
            )
        }
        InputType::Module => {
            let script = std::str::from_utf8(bytes)
                .map_err(|e| format!("module is not valid UTF-8: {e}"))?;
            let js_mod = builtins.resolve("js")?;
            let unicode_mod = builtins.resolve("unicode")?;
            let regexp_mod = builtins.resolve("regexp")?;
            run_js_module(
                js_mod,
                unicode_mod,
                regexp_mod,
                path,
                script,
                fuel,
                workers,
                policy,
                argv,
                conditions,
                preloads,
            )
        }
    }
}

fn run_wasm_bytes(bytes: &[u8], export: &str, fuel: u64, workers: usize) -> Result<(), String> {
    let compiled = Engine::new().compile(bytes).map_err(|e| e.to_string())?;
    let kernel = Kernel::new(workers);
    let mut spec = DomainSpec::new(compiled, export);
    spec.caps.set_allow_log(true);
    spec.log_sink = Some(Arc::new(|line: &str| println!("{line}")));
    spec.config = InstanceConfig {
        fuel_budget: fuel,
        ..InstanceConfig::default()
    };

    let outcome = kernel.spawn(spec).map_err(|e| e.to_string())?.join();
    match outcome.result {
        Ok(vals) => {
            if !vals.is_empty() {
                println!("{vals:?}");
            }
            Ok(())
        }
        Err(trap) => Err(format!("error: {trap}")),
    }
}

fn decode_guest_reply(reply: &[u8], print_result: bool) -> Result<u8, String> {
    let s = String::from_utf8_lossy(reply);
    if let Some(rest) = s.strip_prefix("\0EXIT") {
        let (code_str, body) = rest.split_once('\n').unwrap_or((rest, ""));
        let code_i32: i32 = code_str.trim().parse().unwrap_or(0);
        if print_result && !body.is_empty() {
            println!("{body}");
        }
        return Ok((code_i32 & 0xff) as u8);
    }
    if s.starts_with("Error: ") {
        return Err(s.into_owned());
    }
    if print_result {
        println!("{s}");
    }
    Ok(0)
}

#[allow(clippy::too_many_arguments)]
fn run_js_script(
    compiled: Arc<Module>,
    unicode_mod: Arc<Module>,
    regexp_mod: Arc<Module>,
    entry_path: Option<&Path>,
    script: &str,
    print_result: bool,
    fuel: u64,
    workers: usize,
    policy: &SandboxPolicy,
    argv: Vec<String>,
    conditions: &[String],
    preloads: &[String],
) -> Result<u8, String> {
    let kernel = Arc::new(Kernel::new(workers));
    let max_msg = script.len().max(128 * 1024);
    let (in_tx, in_rx) = kernel.create_channel(8, max_msg);
    let (out_tx, out_rx) = kernel.create_channel(8, 4 * 1024 * 1024);
    let (svc_req_tx, svc_req_rx) = kernel.create_channel(16, 16 * 1024 * 1024);
    let (svc_rep_tx, svc_rep_rx) = kernel.create_channel(16, 16 * 1024 * 1024);
    let (evt_tx, evt_rx) = kernel.create_channel(64, 16 * 1024 * 1024);

    let mut caps = CapTable::new();
    let dirs = policy.apply_to_caps(&mut caps, argv, true)?;
    let h_in = caps.insert(in_rx).map_err(|e| e.to_string())?;
    let h_out = caps.insert(out_tx).map_err(|e| e.to_string())?;
    let h_svc_req = caps.insert(svc_req_tx).map_err(|e| e.to_string())?;
    let h_svc_rep = caps.insert(svc_rep_rx).map_err(|e| e.to_string())?;
    let h_evt_rx = caps.insert(evt_rx).map_err(|e| e.to_string())?;

    let spawn_ctx = WorkerSpawnCtx {
        kernel: Arc::clone(&kernel),
        js_mod: Arc::clone(&compiled),
        unicode_mod: Arc::clone(&unicode_mod),
        regexp_mod: Arc::clone(&regexp_mod),
        policy: policy.clone(),
        fuel,
        conditions: conditions.to_vec(),
        active_workers: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
    };
    let broker = HostServiceBroker::new(
        Instant::now(),
        policy.clone(),
        Some(spawn_ctx),
        Some(evt_tx),
    );
    let svc_thread = std::thread::Builder::new()
        .name("shojs-host-svc".to_owned())
        .spawn(move || broker.run_loop(svc_req_rx, svc_rep_tx))
        .map_err(|e| format!("failed to spawn host service thread: {e}"))?;

    let mut spec = DomainSpec::new(compiled, "eval_ipc")
        .with_linked_module("unicode", unicode_mod)
        .with_linked_module("regexp", regexp_mod);
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    spec.log_sink = Some(Arc::new(|line: &str| println!("{line}")));
    spec.config = InstanceConfig {
        fuel_budget: fuel,
        ..InstanceConfig::default()
    };

    let handle = kernel.spawn(spec).map_err(|e| e.to_string())?;
    let entry_str = entry_path.map(|p| p.to_string_lossy().into_owned());
    let boot = format_node_boot_envelope(
        h_svc_req.raw(),
        h_svc_rep.raw(),
        h_evt_rx.raw(),
        0,
        0,
        0,
        None,
        &dirs,
        conditions,
        preloads,
        entry_str.as_deref(),
        if entry_path.is_some() {
            "commonjs"
        } else {
            "script"
        },
        print_result,
    );
    in_tx
        .send_blocking(boot)
        .map_err(|e| format!("failed to boot node host: {e:?}"))?;
    if let Ok(boot_reply) = out_rx.recv_blocking()
        && let Some(early) = check_boot_reply(&boot_reply)
    {
        drop(in_tx);
        let _ = handle.join();
        let _ = svc_thread.join();
        return early;
    }

    in_tx
        .send_blocking(script.as_bytes().to_vec())
        .map_err(|e| format!("failed to send script: {e:?}"))?;
    drop(in_tx);

    let outcome = handle.join();
    let _ = svc_thread.join();
    match outcome.result {
        Ok(_) => {
            if let Ok(reply) = out_rx.recv_host() {
                decode_guest_reply(&reply, print_result)
            } else {
                Ok(0)
            }
        }
        Err(trap) => Err(format!("error: {trap}")),
    }
}

/// Inspects the guest reply to `\0NODE_HOST\n` bootstrap + `-r` preloads.
/// Returns `Some(Result)` when bootstrap exited early (`process.exit`) or threw.
fn check_boot_reply(reply: &[u8]) -> Option<Result<u8, String>> {
    let s = String::from_utf8_lossy(reply);
    if let Some(rest) = s.strip_prefix("\0EXIT") {
        let code_str = rest.split('\n').next().unwrap_or("0").trim();
        let code = code_str.parse::<i32>().unwrap_or(0);
        return Some(Ok((code & 0xff) as u8));
    }
    if s.starts_with("Error: ") {
        return Some(Err(s.into_owned()));
    }
    None
}

/// Scans static relative ESM specifiers (`./...`, `../...`) from `import`/`export`
/// clauses while skipping line and block comments.
fn extract_relative_esm_specifiers(src: &str) -> Vec<String> {
    let bytes = src.as_bytes();
    let mut specs = Vec::new();
    let mut i = 0usize;
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'$';
    let read_quoted = |bytes: &[u8], pos: &mut usize| -> Option<String> {
        let q = *bytes.get(*pos)?;
        if q != b'\'' && q != b'"' {
            return None;
        }
        *pos += 1;
        let start = *pos;
        while *pos < bytes.len() {
            let b = bytes[*pos];
            if b == b'\\' {
                *pos = (*pos + 2).min(bytes.len());
                continue;
            }
            if b == q {
                let s = std::str::from_utf8(&bytes[start..*pos]).ok()?.to_owned();
                *pos += 1;
                return Some(s);
            }
            if b == b'\n' || b == b'\r' {
                return None;
            }
            *pos += 1;
        }
        None
    };

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if b == b'\'' || b == b'"' {
            let _ = read_quoted(bytes, &mut i);
            continue;
        }
        let prev_ok = i == 0 || !is_ident(bytes[i - 1]);
        if prev_ok
            && bytes[i..].starts_with(b"from")
            && !bytes.get(i + 4).is_some_and(|&c| is_ident(c))
        {
            let mut j = i + 4;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if let Some(spec) = read_quoted(bytes, &mut j) {
                if spec.starts_with("./") || spec.starts_with("../") {
                    specs.push(spec);
                }
                i = j;
                continue;
            }
        } else if prev_ok
            && bytes[i..].starts_with(b"import")
            && !bytes.get(i + 6).is_some_and(|&c| is_ident(c))
        {
            let mut j = i + 6;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if matches!(bytes.get(j), Some(b'\'' | b'"'))
                && let Some(spec) = read_quoted(bytes, &mut j)
            {
                if spec.starts_with("./") || spec.starts_with("../") {
                    specs.push(spec);
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
    specs
}

/// Bundles relative static ESM dependencies of `entry_path` on the host so
/// `--deny-fs` / `--deny-all` / narrow `--allow-read` can still load the
/// entry's own module graph without relaxing guest filesystem capabilities.
fn collect_relative_esm_graph(
    entry_path: &Path,
    entry_source: &str,
    bundle: &mut Vec<(String, String)>,
) {
    const MAX_BUNDLED_MODULES: usize = 256;
    let entry_norm = normalize_lexical_path(entry_path);
    let mut visited = HashSet::new();
    visited.insert(entry_norm.to_string_lossy().into_owned());
    let mut queue = std::collections::VecDeque::new();
    queue.push_back((entry_norm, entry_source.to_owned()));

    while let Some((cur_path, cur_src)) = queue.pop_front() {
        let Some(base_dir) = cur_path.parent() else {
            continue;
        };
        for spec in extract_relative_esm_specifiers(&cur_src) {
            if bundle.len() >= MAX_BUNDLED_MODULES {
                return;
            }
            let raw_target = normalize_lexical_path(&base_dir.join(&spec));
            let candidates = [
                raw_target.clone(),
                PathBuf::from(format!("{}.mjs", raw_target.display())),
                PathBuf::from(format!("{}.js", raw_target.display())),
            ];
            let Some(found) = candidates.into_iter().find(|p| p.is_file()) else {
                continue;
            };
            let key = found.to_string_lossy().into_owned();
            if !visited.insert(key.clone()) {
                continue;
            }
            if let Ok(src) = fs::read_to_string(&found) {
                bundle.push((key, src.clone()));
                queue.push_back((found, src));
            }
        }
    }
}

/// Lexically normalizes a filesystem path (resolving `.` and `..` without
/// dereferencing symlinks) so entry module specifiers match guest lexical paths.
pub(crate) fn normalize_lexical_path(path: &Path) -> PathBuf {
    use std::path::Component;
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

#[allow(clippy::too_many_arguments)]
fn run_js_module(
    compiled: Arc<Module>,
    unicode_mod: Arc<Module>,
    regexp_mod: Arc<Module>,
    entry_path: Option<&Path>,
    entry_source: &str,
    fuel: u64,
    workers: usize,
    policy: &SandboxPolicy,
    argv: Vec<String>,
    conditions: &[String],
    preloads: &[String],
) -> Result<u8, String> {
    let entry_spec = if let Some(path) = entry_path {
        normalize_lexical_path(path).to_string_lossy().into_owned()
    } else {
        "/stdin.mjs".to_owned()
    };
    let mut bundle = vec![(entry_spec.clone(), entry_source.to_owned())];
    if let Some(path) = entry_path
        && (policy.deny_fs || !policy.allow_read.is_empty())
    {
        collect_relative_esm_graph(path, entry_source, &mut bundle);
    }

    let max_msg = bundle
        .iter()
        .map(|(k, v)| k.len() + v.len() + 16)
        .max()
        .unwrap_or(128 * 1024)
        .max(128 * 1024);
    let kernel = Arc::new(Kernel::new(workers));
    let (in_tx, in_rx) = kernel.create_channel(bundle.len() + 8, max_msg);
    let (out_tx, out_rx) = kernel.create_channel(bundle.len() + 8, 4 * 1024 * 1024);
    let (svc_req_tx, svc_req_rx) = kernel.create_channel(16, 16 * 1024 * 1024);
    let (svc_rep_tx, svc_rep_rx) = kernel.create_channel(16, 16 * 1024 * 1024);
    let (evt_tx, evt_rx) = kernel.create_channel(64, 16 * 1024 * 1024);

    let mut caps = CapTable::new();
    let dirs = policy.apply_to_caps(&mut caps, argv, true)?;
    let h_in = caps.insert(in_rx).map_err(|e| e.to_string())?;
    let h_out = caps.insert(out_tx).map_err(|e| e.to_string())?;
    let h_svc_req = caps.insert(svc_req_tx).map_err(|e| e.to_string())?;
    let h_svc_rep = caps.insert(svc_rep_rx).map_err(|e| e.to_string())?;
    let h_evt_rx = caps.insert(evt_rx).map_err(|e| e.to_string())?;

    let spawn_ctx = WorkerSpawnCtx {
        kernel: Arc::clone(&kernel),
        js_mod: Arc::clone(&compiled),
        unicode_mod: Arc::clone(&unicode_mod),
        regexp_mod: Arc::clone(&regexp_mod),
        policy: policy.clone(),
        fuel,
        conditions: conditions.to_vec(),
        active_workers: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
    };
    let broker = HostServiceBroker::new(
        Instant::now(),
        policy.clone(),
        Some(spawn_ctx),
        Some(evt_tx),
    );
    let svc_thread = std::thread::Builder::new()
        .name("shojs-host-svc".to_owned())
        .spawn(move || broker.run_loop(svc_req_rx, svc_rep_tx))
        .map_err(|e| format!("failed to spawn host service thread: {e}"))?;

    let mut spec = DomainSpec::new(compiled, "eval_ipc")
        .with_linked_module("unicode", unicode_mod)
        .with_linked_module("regexp", regexp_mod);
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    spec.log_sink = Some(Arc::new(|line: &str| println!("{line}")));
    spec.config = InstanceConfig {
        fuel_budget: fuel,
        ..InstanceConfig::default()
    };

    let handle = kernel.spawn(spec).map_err(|e| e.to_string())?;
    let boot = format_node_boot_envelope(
        h_svc_req.raw(),
        h_svc_rep.raw(),
        h_evt_rx.raw(),
        0,
        0,
        0,
        None,
        &dirs,
        conditions,
        preloads,
        Some(&entry_spec),
        "module",
        false,
    );
    in_tx
        .send_blocking(boot)
        .map_err(|e| format!("failed to boot node host: {e:?}"))?;
    if let Ok(boot_reply) = out_rx.recv_blocking()
        && let Some(early) = check_boot_reply(&boot_reply)
    {
        drop(in_tx);
        let _ = handle.join();
        let _ = svc_thread.join();
        return early;
    }

    for (mod_spec, mod_src) in &bundle {
        let msg = format!("\0MOD\n{mod_spec}\n{mod_src}");
        in_tx
            .send_blocking(msg.into_bytes())
            .map_err(|e| format!("failed to send module `{mod_spec}`: {e:?}"))?;
        let _ = out_rx.recv_blocking();
    }
    let run_msg = format!("\0RUN_MOD\n{entry_spec}");
    in_tx
        .send_blocking(run_msg.into_bytes())
        .map_err(|e| format!("failed to send module entry: {e:?}"))?;
    drop(in_tx);

    let outcome = handle.join();
    let _ = svc_thread.join();
    match outcome.result {
        Ok(_) => {
            if let Ok(reply) = out_rx.recv_host() {
                decode_guest_reply(&reply, false)
            } else {
                Ok(0)
            }
        }
        Err(trap) => Err(format!("error: {trap}")),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_repl(
    compiled: Arc<Module>,
    unicode_mod: Arc<Module>,
    regexp_mod: Arc<Module>,
    fuel: u64,
    workers: usize,
    policy: &SandboxPolicy,
    conditions: &[String],
    preloads: &[String],
) -> Result<(), String> {
    let stdin = io::stdin();
    let out = Arc::new(Mutex::new(io::stdout()));
    let stderr = io::stderr();
    run_repl_io(
        compiled,
        unicode_mod,
        regexp_mod,
        fuel,
        workers,
        stdin.lock(),
        out,
        stderr,
        true,
        policy,
        conditions,
        preloads,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_repl_io<R: BufRead, W: Write + Send + 'static, E: Write>(
    compiled: Arc<Module>,
    unicode_mod: Arc<Module>,
    regexp_mod: Arc<Module>,
    fuel: u64,
    workers: usize,
    mut reader: R,
    out: Arc<Mutex<W>>,
    mut err: E,
    show_banner: bool,
    policy: &SandboxPolicy,
    conditions: &[String],
    preloads: &[String],
) -> Result<(), String> {
    let kernel = Arc::new(Kernel::new(workers));
    let (in_tx, in_rx) = kernel.create_channel(8, 256 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(8, 4 * 1024 * 1024);
    let (svc_req_tx, svc_req_rx) = kernel.create_channel(16, 16 * 1024 * 1024);
    let (svc_rep_tx, svc_rep_rx) = kernel.create_channel(16, 16 * 1024 * 1024);
    let (evt_tx, evt_rx) = kernel.create_channel(64, 16 * 1024 * 1024);

    let mut caps = CapTable::new();
    let dirs = policy.apply_to_caps(&mut caps, build_node_argv("", &[]), false)?;
    let h_in = caps.insert(in_rx).map_err(|e| e.to_string())?;
    let h_out = caps.insert(out_tx).map_err(|e| e.to_string())?;
    let h_svc_req = caps.insert(svc_req_tx).map_err(|e| e.to_string())?;
    let h_svc_rep = caps.insert(svc_rep_rx).map_err(|e| e.to_string())?;
    let h_evt_rx = caps.insert(evt_rx).map_err(|e| e.to_string())?;

    let broker = HostServiceBroker::new(Instant::now(), policy.clone(), None, Some(evt_tx));
    let svc_thread = std::thread::Builder::new()
        .name("shojs-repl-svc".to_owned())
        .spawn(move || broker.run_loop(svc_req_rx, svc_rep_tx))
        .map_err(|e| format!("failed to spawn repl service thread: {e}"))?;

    let mut spec = DomainSpec::new(compiled, "eval_ipc")
        .with_linked_module("unicode", unicode_mod)
        .with_linked_module("regexp", regexp_mod);
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    spec.max_log_total_bytes = usize::MAX;
    spec.max_log_entries = usize::MAX;
    let log_out = Arc::clone(&out);
    spec.log_sink = Some(Arc::new(move |line: &str| {
        if let Ok(mut w) = log_out.lock() {
            let _ = writeln!(w, "{line}");
            let _ = w.flush();
        }
    }));
    spec.config = InstanceConfig {
        fuel_budget: fuel,
        ..InstanceConfig::default()
    };

    let handle = kernel.spawn(spec).map_err(|e| e.to_string())?;
    let boot = format_node_boot_envelope(
        h_svc_req.raw(),
        h_svc_rep.raw(),
        h_evt_rx.raw(),
        0,
        0,
        0,
        None,
        &dirs,
        conditions,
        preloads,
        None,
        "repl",
        false,
    );
    in_tx
        .send_blocking(boot)
        .map_err(|e| format!("failed to boot repl node host: {e:?}"))?;
    if let Ok(boot_reply) = out_rx.recv_blocking()
        && let Some(early) = check_boot_reply(&boot_reply)
    {
        drop(in_tx);
        let _ = handle.join();
        let _ = svc_thread.join();
        return early.map(|_| ());
    }

    if show_banner {
        let mut w = out.lock().unwrap();
        let _ = writeln!(
            w,
            "Welcome to shojs v{} (type `.exit` or Ctrl-D to quit)",
            shoken::version()
        );
    }

    let mut line = String::new();
    loop {
        if show_banner {
            let mut w = out.lock().unwrap();
            let _ = write!(w, "> ");
            let _ = w.flush();
        }
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("failed to read input: {e}"))?;
        if n == 0 {
            if show_banner {
                let mut w = out.lock().unwrap();
                let _ = writeln!(w);
            }
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == ".exit" {
            break;
        }
        if in_tx.send_blocking(trimmed.as_bytes().to_vec()).is_err() {
            break;
        }
        match out_rx.recv_blocking() {
            Ok(reply) => {
                let s = String::from_utf8_lossy(&reply);
                if let Some(rest) = s.strip_prefix("\0EXIT") {
                    if let Some((_, body)) = rest.split_once('\n')
                        && !body.is_empty()
                    {
                        let mut w = out.lock().unwrap();
                        let _ = writeln!(w, "{body}");
                    }
                    break;
                }
                if s.starts_with("Error: ") {
                    let _ = writeln!(err, "{s}");
                } else {
                    let mut w = out.lock().unwrap();
                    let _ = writeln!(w, "{s}");
                }
            }
            Err(_) => break,
        }
    }

    drop(in_tx);
    let outcome = handle.join();
    let _ = svc_thread.join();
    match outcome.result {
        Ok(_) => Ok(()),
        Err(trap) => Err(format!("error: {trap}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiled_in_js_module_is_static_and_executes() {
        let compiled = js::compiled_module();
        let unicode_mod = unicode::compiled_module();
        let regexp_mod = regexp::compiled_module();
        assert!(compiled.is_static());
        assert!(unicode_mod.is_static());
        assert!(regexp_mod.is_static());

        let kernel = Kernel::new(1);
        let (in_tx, in_rx) = kernel.create_channel(4, 64 * 1024);
        let (out_tx, out_rx) = kernel.create_channel(4, 64 * 1024);

        let mut caps = CapTable::new();
        caps.set_allow_log(true);
        caps.set_allow_code_load(true);
        let h_in = caps.insert(in_rx).unwrap();
        let h_out = caps.insert(out_tx).unwrap();

        let mut spec = DomainSpec::new(compiled, "eval_ipc")
            .with_linked_module("unicode", unicode_mod)
            .with_linked_module("regexp", regexp_mod);
        spec.caps = caps;
        spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];

        let handle = kernel.spawn(spec).unwrap();
        in_tx
            .send_host(b"const f = (a, b) => a * b + 1; console.log('ok'); f(6, 7)".to_vec())
            .unwrap();
        drop(in_tx);

        let outcome = handle.join();
        assert!(
            outcome.result.is_ok(),
            "unexpected trap: {:?}",
            outcome.result
        );
        assert_eq!(outcome.logs, vec!["ok".to_owned()]);
        let reply = out_rx.recv_host().expect("js reply");
        assert_eq!(String::from_utf8(reply).unwrap(), "43");
    }

    #[test]
    fn clap_node_style_parsing_and_sandbox_flags() {
        let cli = Cli::try_parse_from(["shojs", "-e", "console.log(1)"]).unwrap();
        assert_eq!(cli.eval.as_deref(), Some("console.log(1)"));
        assert!(cli.print.is_none());
        assert!(cli.entry().is_none());

        let cli = Cli::try_parse_from(["shojs", "-p", "2 + 2"]).unwrap();
        assert_eq!(cli.print.as_deref(), Some("2 + 2"));
        assert!(Cli::try_parse_from(["shojs", "-e", "1", "-p", "2"]).is_err());

        let cli = Cli::try_parse_from([
            "shojs",
            "--fuel",
            "5000",
            "-r",
            "./preload.js",
            "--conditions",
            "production",
            "--deny-net",
            "--allow-read",
            "/tmp",
            "app.js",
            "--fuel",
            "999",
            "-e",
            "ignored",
        ])
        .unwrap();
        assert_eq!(cli.fuel, Some(5000));
        assert_eq!(cli.require, vec!["./preload.js"]);
        assert_eq!(cli.conditions, vec!["production"]);
        assert!(cli.deny_net);
        assert_eq!(cli.allow_read, vec![PathBuf::from("/tmp")]);
        assert_eq!(cli.entry(), Some("app.js"));
        assert_eq!(cli.script_args(), &["--fuel", "999", "-e", "ignored"]);

        let cli = Cli::try_parse_from(["shojs", "--", "-weird.js", "--arg"]).unwrap();
        assert_eq!(cli.entry(), Some("-weird.js"));
        assert_eq!(cli.script_args(), &["--arg"]);

        let cli = Cli::try_parse_from([
            "shojs",
            "--no-builtins",
            "--builtin",
            "js=/tmp/custom.wasm",
            "-p",
            "1",
        ])
        .unwrap();
        assert!(cli.no_builtins);
        assert_eq!(cli.builtin.len(), 1);
        assert_eq!(cli.builtin[0].name, "js");
        assert_eq!(cli.builtin[0].path, PathBuf::from("/tmp/custom.wasm"));

        assert!(Cli::try_parse_from(["shojs", "--no-builtin", "nonexistent"]).is_err());
        assert!(Cli::try_parse_from(["shojs", "--builtin", "nonexistent=/tmp/x.wasm"]).is_err());
        assert!(Cli::try_parse_from(["shojs", "--builtin", "js"]).is_err());
        assert!(Cli::try_parse_from(["shojs", "--workers", "0"]).is_err());
    }

    #[test]
    fn sandbox_policy_attenuates_cap_table_cleanly() {
        let cli = Cli::try_parse_from(["shojs", "--deny-all", "--allow-net=loopback"]).unwrap();
        let pol = SandboxPolicy::from_cli(&cli);
        assert!(pol.deny_fs);
        assert!(!pol.deny_net);
        assert!(pol.deny_run);
        assert!(pol.deny_env);

        let mut caps = CapTable::new();
        let dirs = pol
            .apply_to_caps(&mut caps, vec!["shojs".into()], false)
            .unwrap();
        assert!(dirs.is_empty());
        assert!(caps.env().is_none());
        assert!(!caps.proc_policy().allow_spawn);
        assert!(caps.net_policy().allows_ip_connect(
            true,
            IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            80
        ));
        assert!(!caps.net_policy().allows_ip_connect(
            true,
            IpAddr::V4(std::net::Ipv4Addr::new(8, 8, 8, 8)),
            53
        ));

        // Unbracketed IPv6 with numeric trailing hextet must parse as full IPv6
        // (port = None), while bracketed `[addr]:port` scopes to that port.
        let v6_pol = build_net_policy_from_rules(&[
            "2001:db8::1:2".to_owned(),
            "[2001:db8::3]:443".to_owned(),
        ])
        .unwrap();
        assert!(v6_pol.allows_ip_connect(true, "2001:db8::1:2".parse().unwrap(), 8080));
        assert!(!v6_pol.allows_ip_connect(true, "2001:db8::1".parse().unwrap(), 2));
        assert!(v6_pol.allows_ip_connect(true, "2001:db8::3".parse().unwrap(), 443));
        assert!(!v6_pol.allows_ip_connect(true, "2001:db8::3".parse().unwrap(), 80));
    }

    #[test]
    fn host_service_broker_zlib_crypto_and_os_round_trip() {
        let kernel = Kernel::new(1);
        let (req_tx, req_rx) = kernel.create_channel(8, 1024 * 1024);
        let (rep_tx, rep_rx) = kernel.create_channel(8, 1024 * 1024);
        let broker = HostServiceBroker::new(Instant::now(), SandboxPolicy::default(), None, None);
        let th = std::thread::spawn(move || broker.run_loop(req_rx, rep_tx));

        // 1. Gzip + gunzip round-trip via pure-Rust flate2.
        let mut gz_req = Vec::new();
        gz_req.extend_from_slice(&service::SVC_ZLIB_OP.to_le_bytes());
        gz_req.push(0); // gzip
        gz_req.push(6); // level
        gz_req.extend_from_slice(b"hello pure-rust zlib in shojs!");
        req_tx.send_blocking(gz_req).unwrap();
        let gz_rep = rep_rx.recv_blocking().unwrap();
        assert_eq!(gz_rep[0], 0);
        let compressed = &gz_rep[1..];

        let mut ungz_req = Vec::new();
        ungz_req.extend_from_slice(&service::SVC_ZLIB_OP.to_le_bytes());
        ungz_req.push(1); // gunzip
        ungz_req.push(0);
        ungz_req.extend_from_slice(compressed);
        req_tx.send_blocking(ungz_req).unwrap();
        let ungz_rep = rep_rx.recv_blocking().unwrap();
        assert_eq!(ungz_rep[0], 0);
        assert_eq!(&ungz_rep[1..], b"hello pure-rust zlib in shojs!");

        // 2. SHA-256 hash of "abc".
        let mut h_req = Vec::new();
        h_req.extend_from_slice(&service::SVC_CRYPTO_HASH.to_le_bytes());
        h_req.push(6);
        h_req.extend_from_slice(b"sha256");
        h_req.extend_from_slice(b"abc");
        req_tx.send_blocking(h_req).unwrap();
        let h_rep = rep_rx.recv_blocking().unwrap();
        assert_eq!(h_rep[0], 0);
        assert_eq!(h_rep[1..].len(), 32);
        assert_eq!(h_rep[1], 0xba);
        assert_eq!(h_rep[2], 0x78);

        // 3. OS info.
        req_tx
            .send_blocking(service::SVC_OS_INFO.to_le_bytes().to_vec())
            .unwrap();
        let os_rep = rep_rx.recv_blocking().unwrap();
        assert_eq!(os_rep[0], 0);
        assert!(os_rep.len() > 60);

        drop(req_tx);
        th.join().unwrap();
    }

    #[test]
    fn builtin_registry_respects_no_builtins_and_no_builtin_js() {
        let cli_all = Cli::try_parse_from(["shojs", "--no-builtins"]).unwrap();
        let reg_all = BuiltinRegistry::from_cli(&cli_all);
        let Err(err) = reg_all.resolve("js") else {
            panic!("expected js builtin to be disabled");
        };
        assert!(err.contains("disabled"), "got: {err}");

        let cli_one = Cli::try_parse_from(["shojs", "--no-builtin", "js"]).unwrap();
        let reg_one = BuiltinRegistry::from_cli(&cli_one);
        assert!(reg_one.resolve("js").is_err());
        assert!(reg_one.resolve("regexp").unwrap().is_static());

        let cli_rx = Cli::try_parse_from(["shojs", "--no-builtin", "regexp"]).unwrap();
        let reg_rx = BuiltinRegistry::from_cli(&cli_rx);
        assert!(reg_rx.resolve("regexp").is_err());
        assert!(reg_rx.resolve("js").unwrap().is_static());

        let cli_def = Cli::try_parse_from(["shojs"]).unwrap();
        let reg_def = BuiltinRegistry::from_cli(&cli_def);
        assert!(reg_def.resolve("js").unwrap().is_static());
        assert!(reg_def.resolve("regexp").unwrap().is_static());
        assert!(reg_def.resolve("unicode").unwrap().is_static());
    }

    #[test]
    fn detect_input_type_handles_extension_magic_and_explicit_override() {
        assert_eq!(
            detect_input_type(None, Some(Path::new("mod.wasm")), b""),
            InputType::Wasm
        );
        assert_eq!(
            detect_input_type(None, Some(Path::new("noext")), b"\0asm\x01\0\0\0"),
            InputType::Wasm
        );
        assert_eq!(
            detect_input_type(None, Some(Path::new("app.js")), b"1 + 2"),
            InputType::Js
        );
        assert_eq!(
            detect_input_type(None, Some(Path::new("app.cjs")), b"1 + 2"),
            InputType::Commonjs
        );
        assert_eq!(
            detect_input_type(Some(InputType::Js), Some(Path::new("mod.wasm")), b"1+2"),
            InputType::Js
        );
        assert_eq!(
            detect_input_type(Some(InputType::Wasm), Some(Path::new("x.js")), b""),
            InputType::Wasm
        );
    }

    #[test]
    fn repl_persists_realm_streams_logs_handles_errors_and_exits_on_dot_exit() {
        let input =
            b"let x = 20;\nconsole.log('live', x); x * 2 + 2\nthrow 'boom'\nx + 1\n.exit\nx + 999\n";
        let out = Arc::new(Mutex::new(Vec::new()));
        let mut err = Vec::new();
        let policy = SandboxPolicy::default();
        run_repl_io(
            js::compiled_module(),
            unicode::compiled_module(),
            regexp::compiled_module(),
            u64::MAX,
            1,
            &input[..],
            Arc::clone(&out),
            &mut err,
            false,
            &policy,
            &[],
            &[],
        )
        .expect("repl exited cleanly");
        assert_eq!(
            String::from_utf8(out.lock().unwrap().clone()).unwrap(),
            "undefined\nlive 20\n42\n21\n"
        );
        assert_eq!(String::from_utf8(err).unwrap(), "Error: boom\n");
    }

    #[test]
    fn run_wasm_bytes_executes_without_loading_any_builtins() {
        let wasm: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60, 0x00, 0x01,
            0x7f, 0x03, 0x02, 0x01, 0x00, 0x07, 0x0a, 0x01, 0x06, b'_', b's', b't', b'a', b'r',
            b't', 0x00, 0x00, 0x0a, 0x07, 0x01, 0x05, 0x00, 0x41, 0xcd, 0x00, 0x0b,
        ];
        let cli = Cli::try_parse_from(["shojs", "--no-builtins"]).unwrap();
        let reg = BuiltinRegistry::from_cli(&cli);
        let policy = SandboxPolicy::default();
        run_bytes(
            &reg,
            None,
            None,
            wasm,
            "_start",
            u64::MAX,
            1,
            &policy,
            vec!["shojs".into()],
            &[],
            &[],
        )
        .expect("run wasm");
    }
}
