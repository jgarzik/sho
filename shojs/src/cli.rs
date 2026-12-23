//! CLI argument parsing, error types, builtin module registry, and entrypoint
//! type detection for `shojs`.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::{ArgAction, Parser, ValueEnum};
use shoken::{Engine, Module};

shoken::include_builtin!(js);
shoken::include_builtin!(regexp);
shoken::include_builtin!(unicode);
shoken::include_builtin!(wasi);

pub(crate) type PrecompiledNodeBundle = (u32, fn() -> Arc<Module>, &'static [u8]);

include!(concat!(env!("OUT_DIR"), "/node_bundles.rs"));

/// Compiled-in guest WebAssembly components embedded in this binary.
pub(crate) const KNOWN_BUILTINS: &[&str] = &["js", "regexp", "unicode", "wasi"];

/// WebAssembly binary magic header (`\0asm`).
pub(crate) const WASM_MAGIC: &[u8; 4] = b"\0asm";

/// Typed CLI and runtime error returned by `shojs` entrypoints.
#[derive(Debug)]
pub(crate) enum CliError {
    Io(String),
    Config(String),
    Runtime(String),
    Guest(String),
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) | Self::Config(msg) | Self::Runtime(msg) | Self::Guest(msg) => {
                f.write_str(msg)
            }
        }
    }
}

impl std::error::Error for CliError {}

impl From<String> for CliError {
    fn from(msg: String) -> Self {
        Self::Runtime(msg)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum InputType {
    Js,
    Commonjs,
    Module,
    Wasm,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BuiltinOverride {
    pub(crate) name: String,
    pub(crate) path: PathBuf,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct WasiDirMap {
    pub(crate) host_dir: PathBuf,
    pub(crate) guest_path: String,
}

fn parse_wasi_dir(raw: &str) -> Result<WasiDirMap, String> {
    if raw.is_empty() {
        return Err("empty --dir value (expected `HOST_DIR` or `HOST_DIR::GUEST_PATH`)".to_owned());
    }
    let (host, guest) = match raw.split_once("::") {
        Some((h, g)) => {
            if h.is_empty() || g.is_empty() {
                return Err(format!(
                    "invalid --dir `{raw}` (expected `HOST_DIR::GUEST_PATH`)"
                ));
            }
            (h, g)
        }
        None => (raw, raw),
    };
    Ok(WasiDirMap {
        host_dir: PathBuf::from(host),
        guest_path: guest.to_owned(),
    })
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

pub(crate) const DEFAULT_MAX_MEMORY_MB: usize = 1024;
#[cfg(test)]
pub(crate) const DEFAULT_MAX_MEMORY_PAGES: u32 = (DEFAULT_MAX_MEMORY_MB as u32) * 16;

fn parse_max_memory_mb(raw: &str) -> Result<usize, String> {
    let mb: usize = raw
        .parse()
        .map_err(|_| format!("invalid --max-memory-mb integer `{raw}`"))?;
    if !(16..=4096).contains(&mb) {
        return Err("--max-memory-mb must be between 16 and 4096 MiB".to_owned());
    }
    Ok(mb)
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
pub(crate) struct Cli {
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
    pub(crate) eval: Option<String>,

    /// Evaluate JavaScript code and print the final result
    #[arg(
        short = 'p',
        long = "print",
        value_name = "CODE",
        conflicts_with = "eval"
    )]
    pub(crate) print: Option<String>,

    /// Syntax check the entry script/module without executing it
    #[arg(short = 'c', long = "check", conflicts_with_all = ["eval", "print", "test", "serve", "wit"])]
    pub(crate) check: bool,

    /// Discover and run test files in isolated per-file shoken domains
    #[arg(long = "test", conflicts_with_all = ["eval", "print", "serve"])]
    pub(crate) test: bool,

    /// Filter `node:test` test names matching REGEX when running with `--test`
    #[arg(long = "test-name-pattern", value_name = "REGEX")]
    pub(crate) test_name_pattern: Option<String>,

    /// Maximum number of concurrent isolated test domains for `--test`
    #[arg(
        long = "test-concurrency",
        value_name = "N",
        value_parser = parse_workers
    )]
    pub(crate) test_concurrency: Option<usize>,

    /// Preload CommonJS module(s) before executing the entrypoint (repeatable)
    #[arg(short = 'r', long = "require", value_name = "MODULE", action = ArgAction::Append)]
    pub(crate) require: Vec<String>,

    /// Custom package.json export condition(s) (repeatable)
    #[arg(short = 'C', long = "conditions", value_name = "COND", action = ArgAction::Append)]
    pub(crate) conditions: Vec<String>,

    /// Load environment variables from a `.env` file (repeatable)
    #[arg(long = "env-file", value_name = "PATH", action = ArgAction::Append)]
    pub(crate) env_file: Vec<PathBuf>,

    /// Force entrypoint type instead of auto-detecting `.wasm` / `.mjs` / `package.json`
    #[arg(long = "input-type", value_enum, value_name = "TYPE")]
    pub(crate) input_type: Option<InputType>,

    /// Exported function to invoke when executing a raw WebAssembly module
    #[arg(long = "wasm-func", value_name = "EXPORT", default_value = "_start")]
    pub(crate) wasm_func: String,

    /// Maximum execution fuel budget (unlimited if omitted)
    #[arg(long = "fuel", value_name = "N")]
    pub(crate) fuel: Option<u64>,

    /// Maximum linear memory per guest domain in MiB (16..=4096, default 1024)
    #[arg(
        long = "max-memory-mb",
        value_name = "MB",
        default_value_t = DEFAULT_MAX_MEMORY_MB,
        value_parser = parse_max_memory_mb
    )]
    pub(crate) max_memory_mb: usize,

    /// Number of SMP kernel worker threads
    #[arg(
        long = "workers",
        value_name = "N",
        default_value_t = 1,
        value_parser = parse_workers
    )]
    pub(crate) workers: usize,

    /// Start from a strict default-deny sandbox (selectively re-enable with `--allow-*`)
    #[arg(long = "deny-all")]
    pub(crate) deny_all: bool,

    /// Deny filesystem access (override specific paths with `--allow-read`/`--allow-write`)
    #[arg(long = "deny-fs")]
    pub(crate) deny_fs: bool,

    /// Deny network and DNS access (override targets with `--allow-net`)
    #[arg(long = "deny-net")]
    pub(crate) deny_net: bool,

    /// Deny spawning child processes (override executables with `--allow-run`)
    #[arg(long = "deny-run")]
    pub(crate) deny_run: bool,

    /// Deny environment variable access (override keys with `--allow-env`)
    #[arg(long = "deny-env")]
    pub(crate) deny_env: bool,

    /// Allow read-only filesystem access to directory PATH (repeatable)
    #[arg(long = "allow-read", value_name = "DIR", action = ArgAction::Append)]
    pub(crate) allow_read: Vec<PathBuf>,

    /// Allow read-write filesystem access to directory PATH (repeatable)
    #[arg(long = "allow-write", value_name = "DIR", action = ArgAction::Append)]
    pub(crate) allow_write: Vec<PathBuf>,

    /// Allow network access (`--allow-net` for all, or `--allow-net=RULE` with `IP[:PORT]`, `CIDR`, `loopback`, `/unix`, `dns`, `udp`, `listen[:PORT]`)
    #[arg(
        long = "allow-net",
        value_name = "RULE",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "all",
        action = ArgAction::Append
    )]
    pub(crate) allow_net: Vec<String>,

    /// Allow spawning an absolute executable path (repeatable)
    #[arg(long = "allow-run", value_name = "ABS_PATH", action = ArgAction::Append)]
    pub(crate) allow_run: Vec<PathBuf>,

    /// Allow reading specific environment variable key(s) (repeatable)
    #[arg(long = "allow-env", value_name = "KEY", action = ArgAction::Append)]
    pub(crate) allow_env: Vec<String>,

    /// Preopen a host directory for WASI modules (`HOST_DIR` or `HOST_DIR::GUEST_PATH`, repeatable)
    #[arg(
        long = "dir",
        value_name = "HOST[::GUEST]",
        action = ArgAction::Append,
        value_parser = parse_wasi_dir
    )]
    pub(crate) dir: Vec<WasiDirMap>,

    /// Serve a `wasi:http/incoming-handler` (0.2) or `wasi:http/handler` (0.3) component on `IP:PORT`
    #[arg(long = "serve", value_name = "ADDR")]
    pub(crate) serve: Option<String>,

    /// Parse a WIT file/directory and (when given a component `.wasm`) validate conformance
    #[arg(long = "wit", value_name = "PATH")]
    pub(crate) wit: Option<PathBuf>,

    /// Select a specific WIT world name when validating with `--wit`
    #[arg(long = "wit-world", value_name = "WORLD")]
    pub(crate) wit_world: Option<String>,

    /// Disable autoloading all compiled-in modules (currently: js, regexp, unicode, wasi)
    #[arg(long = "no-builtins")]
    pub(crate) no_builtins: bool,

    /// Disable autoloading a specific compiled-in module (repeatable)
    #[arg(
        long = "no-builtin",
        value_name = "NAME",
        action = ArgAction::Append,
        value_parser = validate_builtin_name
    )]
    pub(crate) no_builtin: Vec<String>,

    /// Load a builtin module from a `.wasm` file instead of the compiled-in module
    #[arg(
        long = "builtin",
        value_name = "NAME=PATH",
        action = ArgAction::Append,
        value_parser = parse_builtin_override
    )]
    pub(crate) builtin: Vec<BuiltinOverride>,

    /// Disable the authenticated persistent disk code cache for dynamic Cranelift Tier-2 code
    #[arg(long = "no-code-cache")]
    pub(crate) no_code_cache: bool,

    /// Disable automatic background Cranelift OSR on hot baseline T1 loops
    #[arg(long = "no-osr")]
    pub(crate) no_osr: bool,

    /// Disable automatic erasable TypeScript type-stripping for `.ts`/`.mts`/`.cts` files
    #[arg(long = "no-strip-types")]
    pub(crate) no_strip_types: bool,

    /// Override the directory used for authenticated persistent code-cache artifacts
    /// (also configurable via `SHO_CODE_CACHE_DIR`)
    #[arg(long = "code-cache-dir", value_name = "DIR")]
    pub(crate) code_cache_dir: Option<PathBuf>,

    /// Script or WebAssembly module path (`-` reads stdin; omit on TTY for REPL),
    /// followed by any arguments forwarded to the script (not parsed as `shojs` flags)
    #[arg(value_name = "ENTRY", trailing_var_arg = true)]
    pub(crate) entry_and_args: Vec<String>,
}

impl Cli {
    pub(crate) fn entry(&self) -> Option<&str> {
        self.entry_and_args.first().map(String::as_str)
    }

    pub(crate) fn script_args(&self) -> &[String] {
        if self.eval.is_some() || self.print.is_some() {
            &self.entry_and_args
        } else {
            self.entry_and_args.get(1..).unwrap_or(&[])
        }
    }

    /// Reconstructs runtime CLI flags (corresponding to Node.js `process.execArgv`)
    /// so `process.execArgv` and `child_process.fork()` propagate preloads,
    /// export conditions, compiler/runtime toggles, and active sandbox flags.
    pub(crate) fn exec_argv(&self, policy: &crate::sandbox::SandboxPolicy) -> Vec<String> {
        let mut out = Vec::new();
        for req in &self.require {
            out.push("-r".to_owned());
            out.push(req.clone());
        }
        for cond in &self.conditions {
            out.push("-C".to_owned());
            out.push(cond.clone());
        }
        if let Some(it) = self.input_type {
            let name = match it {
                InputType::Js => "js",
                InputType::Commonjs => "commonjs",
                InputType::Module => "module",
                InputType::Wasm => "wasm",
            };
            out.push(format!("--input-type={name}"));
        }
        if let Some(fuel) = self.fuel {
            out.push(format!("--fuel={fuel}"));
        }
        if self.max_memory_mb != DEFAULT_MAX_MEMORY_MB {
            out.push(format!("--max-memory-mb={}", self.max_memory_mb));
        }
        if self.workers != 1 {
            out.push(format!("--workers={}", self.workers));
        }
        if self.no_builtins {
            out.push("--no-builtins".to_owned());
        }
        for nb in &self.no_builtin {
            out.push(format!("--no-builtin={nb}"));
        }
        for ov in &self.builtin {
            out.push(format!(
                "--builtin={}={}",
                ov.name,
                ov.path.to_string_lossy()
            ));
        }
        if self.no_code_cache {
            out.push("--no-code-cache".to_owned());
        }
        if self.no_osr {
            out.push("--no-osr".to_owned());
        }
        if self.no_strip_types {
            out.push("--no-strip-types".to_owned());
        }
        if let Some(ref dir) = self.code_cache_dir {
            out.push(format!("--code-cache-dir={}", dir.to_string_lossy()));
        }
        out.extend(policy.to_cli_args());
        out
    }
}

pub(crate) struct BuiltinRegistry {
    disable_all: bool,
    disabled: HashSet<String>,
    overrides: HashMap<String, PathBuf>,
}

/// Resolved bundle of compiled guest modules (`js`, `unicode`, `regexp`, plus
/// optional build-time AOT-compiled Node/Web JS runtime bundles).
#[derive(Clone)]
pub(crate) struct JsModules {
    pub(crate) js: Arc<Module>,
    pub(crate) unicode: Arc<Module>,
    pub(crate) regexp: Arc<Module>,
    pub(crate) node_bundles: Vec<PrecompiledNodeBundle>,
}

impl BuiltinRegistry {
    pub(crate) fn from_cli(cli: &Cli) -> Self {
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

    pub(crate) fn resolve(&self, name: &str) -> Result<Arc<Module>, CliError> {
        if let Some(path) = self.overrides.get(name) {
            let bytes = fs::read(path).map_err(|e| {
                CliError::Io(format!(
                    "failed to read builtin `{name}` at `{}`: {e}",
                    path.display()
                ))
            })?;
            return Engine::new().compile(&bytes).map_err(|e| {
                CliError::Runtime(format!("failed to compile builtin `{name}`: {e}"))
            });
        }
        if self.disable_all || self.disabled.contains(name) {
            return Err(CliError::Config(format!(
                "compiled-in module `{name}` is disabled (pass `--builtin {name}=<path.wasm>` to supply one)"
            )));
        }
        match name {
            "js" => Ok(js::compiled_module()),
            "regexp" => Ok(regexp::compiled_module()),
            "unicode" => Ok(unicode::compiled_module()),
            "wasi" => Ok(wasi::compiled_module()),
            other => Err(CliError::Config(format!(
                "unknown builtin module `{other}`"
            ))),
        }
    }

    pub(crate) fn resolve_js_modules(&self) -> Result<JsModules, CliError> {
        let js_is_builtin = !self.overrides.contains_key("js")
            && !self.disable_all
            && !self.disabled.contains("js");
        Ok(JsModules {
            js: self.resolve("js")?,
            unicode: self.resolve("unicode")?,
            regexp: self.resolve("regexp")?,
            node_bundles: if js_is_builtin {
                compiled_in_node_bundles()
            } else {
                Vec::new()
            },
        })
    }
}

/// Extracts a top-level string property from a JSON object without matching
/// identically named keys inside nested objects or arrays (e.g., `repository.type`).
pub(crate) fn extract_top_level_json_string(raw: &str, target_key: &str) -> Option<String> {
    let raw = raw.strip_prefix('\u{FEFF}').unwrap_or(raw);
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
                    // Reject non-RFC8259 escapes (especially multi-byte UTF-8
                    // lead bytes) so `*i` always remains on a UTF-8 boundary.
                    _ => return None,
                }
            } else if b < 0x80 {
                out.push(b as char);
            } else {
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

/// Returns `true` if UTF-8 JS/TS source contains top-level ES module syntax
/// (`import` or `export` declaration at brace/paren/bracket depth 0, excluding
/// dynamic `import(...)`, `import.meta`, and `import x =`).
///
/// Mirrors Node.js 23+ automatic ESM syntax detection for ambiguous `.js`/`.ts`
/// entrypoints outside `"type": "module"` packages.
pub(crate) fn source_has_top_level_esm_syntax(bytes: &[u8]) -> bool {
    const REGEX_KWS: &[&[u8]] = &[
        b"return",
        b"throw",
        b"case",
        b"yield",
        b"await",
        b"typeof",
        b"void",
        b"delete",
        b"in",
        b"instanceof",
        b"of",
        b"new",
        b"else",
        b"do",
    ];
    let len = bytes.len();
    let mut i = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        3
    } else {
        0
    };
    if i < len && bytes[i..].starts_with(b"#!") {
        while i < len && bytes[i] != b'\n' {
            i += 1;
        }
    }
    let mut depth = 0usize;
    let mut prev_dot = false;
    let mut regex_allowed = true;
    let mut tmpl_braces: Vec<usize> = Vec::new();

    while i < len {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(len);
            continue;
        }
        if b == b'/' && regex_allowed {
            i += 1;
            let mut in_cls = false;
            while i < len {
                let c = bytes[i];
                if c == b'\\' {
                    i = (i + 2).min(len);
                    continue;
                }
                if c == b'[' {
                    in_cls = true;
                } else if c == b']' {
                    in_cls = false;
                } else if c == b'/' && !in_cls {
                    i += 1;
                    while i < len && bytes[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                    break;
                } else if c == b'\n' || c == b'\r' {
                    break;
                }
                i += 1;
            }
            prev_dot = false;
            regex_allowed = false;
            continue;
        }
        if b == b'\'' || b == b'"' {
            i += 1;
            while i < len {
                let c = bytes[i];
                if c == b'\\' {
                    i = (i + 2).min(len);
                    continue;
                }
                if c == b || c == b'\n' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            prev_dot = false;
            regex_allowed = false;
            continue;
        }
        if b == b'`' || (b == b'}' && tmpl_braces.last() == Some(&0)) {
            if b == b'}' {
                tmpl_braces.pop();
            }
            i += 1;
            let mut hit_sub = false;
            while i < len {
                let c = bytes[i];
                if c == b'\\' {
                    i = (i + 2).min(len);
                    continue;
                }
                if c == b'`' {
                    i += 1;
                    break;
                }
                if c == b'$' && i + 1 < len && bytes[i + 1] == b'{' {
                    i += 2;
                    tmpl_braces.push(0);
                    hit_sub = true;
                    break;
                }
                i += 1;
            }
            prev_dot = false;
            regex_allowed = hit_sub;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' || b == b'$' || b >= 0x80 {
            let start = i;
            i += 1;
            while i < len
                && (bytes[i].is_ascii_alphanumeric()
                    || bytes[i] == b'_'
                    || bytes[i] == b'$'
                    || bytes[i] >= 0x80)
            {
                i += 1;
            }
            let ident = &bytes[start..i];
            if depth == 0 && !prev_dot && tmpl_braces.is_empty() {
                let mut j = i;
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let next = bytes.get(j).copied();
                if ident == b"import" && !matches!(next, None | Some(b'(' | b'.')) {
                    // Exclude TypeScript `import x = require(...)`
                    let mut is_ts_eq = false;
                    if next.is_some_and(|c| c.is_ascii_alphabetic() || c == b'_' || c == b'$') {
                        let mut k = j + 1;
                        while k < len
                            && (bytes[k].is_ascii_alphanumeric()
                                || bytes[k] == b'_'
                                || bytes[k] == b'$')
                        {
                            k += 1;
                        }
                        while k < len && bytes[k].is_ascii_whitespace() {
                            k += 1;
                        }
                        if bytes.get(k) == Some(&b'=') {
                            is_ts_eq = true;
                        }
                    }
                    if !is_ts_eq {
                        return true;
                    }
                } else if ident == b"export"
                    && !matches!(next, None | Some(b'=' | b':' | b'.' | b'(' | b'[' | b';'))
                {
                    return true;
                }
            }
            regex_allowed = !prev_dot && REGEX_KWS.contains(&ident);
            prev_dot = false;
            continue;
        }
        if b.is_ascii_digit() {
            while i < len
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
            {
                i += 1;
            }
            prev_dot = false;
            regex_allowed = false;
            continue;
        }
        match b {
            b'{' => {
                if let Some(d) = tmpl_braces.last_mut() {
                    *d += 1;
                }
                depth += 1;
                prev_dot = false;
                regex_allowed = true;
            }
            b'}' => {
                if let Some(d) = tmpl_braces.last_mut()
                    && *d > 0
                {
                    *d -= 1;
                }
                depth = depth.saturating_sub(1);
                prev_dot = false;
                regex_allowed = true;
            }
            b'(' | b'[' => {
                depth += 1;
                prev_dot = false;
                regex_allowed = true;
            }
            b')' | b']' => {
                depth = depth.saturating_sub(1);
                prev_dot = false;
                regex_allowed = false;
            }
            b'.' => {
                prev_dot = true;
                regex_allowed = false;
            }
            _ => {
                prev_dot = false;
                regex_allowed = true;
            }
        }
        i += 1;
    }
    false
}

pub(crate) fn detect_input_type(
    explicit: Option<InputType>,
    path: Option<&Path>,
    bytes: &[u8],
) -> InputType {
    if let Some(ty) = explicit {
        return ty;
    }
    if let Some(p) = path
        && let Some(ext) = p.extension().and_then(|e| e.to_str())
    {
        if ext.eq_ignore_ascii_case("wasm") {
            return InputType::Wasm;
        }
        if ext.eq_ignore_ascii_case("mjs") || ext.eq_ignore_ascii_case("mts") {
            return InputType::Module;
        }
        if ext.eq_ignore_ascii_case("cjs") || ext.eq_ignore_ascii_case("cts") {
            return InputType::Commonjs;
        }
        if (ext.eq_ignore_ascii_case("js") || ext.eq_ignore_ascii_case("ts"))
            && (nearest_package_is_esm(p) || source_has_top_level_esm_syntax(bytes))
        {
            return InputType::Module;
        }
    }
    if bytes.starts_with(WASM_MAGIC) {
        return InputType::Wasm;
    }
    InputType::Js
}

pub(crate) fn build_node_argv(entry_label: &str, script_args: &[String]) -> Vec<String> {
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
