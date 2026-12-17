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
shoken::include_builtin!(node_bundle_0);
shoken::include_builtin!(node_bundle_1);
shoken::include_builtin!(node_bundle_2);
shoken::include_builtin!(node_bundle_3);
shoken::include_builtin!(node_bundle_4);
shoken::include_builtin!(node_bundle_5);
shoken::include_builtin!(node_bundle_6);
shoken::include_builtin!(node_bundle_7);
shoken::include_builtin!(node_bundle_8);
shoken::include_builtin!(node_bundle_9);
shoken::include_builtin!(node_bundle_10);
shoken::include_builtin!(node_bundle_11);
shoken::include_builtin!(node_bundle_12);

pub(crate) type PrecompiledNodeBundle = (u32, fn() -> Arc<Module>, &'static [u8]);

fn compiled_in_node_bundles() -> Vec<PrecompiledNodeBundle> {
    vec![
        (
            0,
            node_bundle_0::compiled_module as fn() -> Arc<Module>,
            include_bytes!(concat!(env!("OUT_DIR"), "/node_bundles/node_bundle_0.meta")),
        ),
        (
            1,
            node_bundle_1::compiled_module as fn() -> Arc<Module>,
            include_bytes!(concat!(env!("OUT_DIR"), "/node_bundles/node_bundle_1.meta")),
        ),
        (
            2,
            node_bundle_2::compiled_module as fn() -> Arc<Module>,
            include_bytes!(concat!(env!("OUT_DIR"), "/node_bundles/node_bundle_2.meta")),
        ),
        (
            3,
            node_bundle_3::compiled_module as fn() -> Arc<Module>,
            include_bytes!(concat!(env!("OUT_DIR"), "/node_bundles/node_bundle_3.meta")),
        ),
        (
            4,
            node_bundle_4::compiled_module as fn() -> Arc<Module>,
            include_bytes!(concat!(env!("OUT_DIR"), "/node_bundles/node_bundle_4.meta")),
        ),
        (
            5,
            node_bundle_5::compiled_module as fn() -> Arc<Module>,
            include_bytes!(concat!(env!("OUT_DIR"), "/node_bundles/node_bundle_5.meta")),
        ),
        (
            6,
            node_bundle_6::compiled_module as fn() -> Arc<Module>,
            include_bytes!(concat!(env!("OUT_DIR"), "/node_bundles/node_bundle_6.meta")),
        ),
        (
            7,
            node_bundle_7::compiled_module as fn() -> Arc<Module>,
            include_bytes!(concat!(env!("OUT_DIR"), "/node_bundles/node_bundle_7.meta")),
        ),
        (
            8,
            node_bundle_8::compiled_module as fn() -> Arc<Module>,
            include_bytes!(concat!(env!("OUT_DIR"), "/node_bundles/node_bundle_8.meta")),
        ),
        (
            9,
            node_bundle_9::compiled_module as fn() -> Arc<Module>,
            include_bytes!(concat!(env!("OUT_DIR"), "/node_bundles/node_bundle_9.meta")),
        ),
        (
            10,
            node_bundle_10::compiled_module as fn() -> Arc<Module>,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/node_bundles/node_bundle_10.meta"
            )),
        ),
        (
            11,
            node_bundle_11::compiled_module as fn() -> Arc<Module>,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/node_bundles/node_bundle_11.meta"
            )),
        ),
        (
            12,
            node_bundle_12::compiled_module as fn() -> Arc<Module>,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/node_bundles/node_bundle_12.meta"
            )),
        ),
    ]
}

/// Compiled-in guest WebAssembly components embedded in this binary.
pub(crate) const KNOWN_BUILTINS: &[&str] = &["js", "regexp", "unicode"];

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

    /// Disable autoloading all compiled-in modules (currently: js, regexp, unicode)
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
