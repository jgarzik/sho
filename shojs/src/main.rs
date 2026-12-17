use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

use clap::{ArgAction, Parser, ValueEnum};
use shoken::{CapTable, DomainSpec, Engine, InstanceConfig, Kernel, Module, Val};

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
    about = "x86-64-v3 WebAssembly microkernel and sandboxed JavaScript runtime",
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

    /// Force entrypoint type instead of auto-detecting `.wasm` vs JavaScript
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
        default_value_t = 1,
        value_parser = parse_workers
    )]
    workers: usize,

    /// Disable autoloading all compiled-in modules (currently: js, regexp)
    #[arg(long = "no-builtins")]
    no_builtins: bool,

    /// Disable autoloading a specific compiled-in module (repeatable, e.g. `js`, `regexp`)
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
    }
    if bytes.starts_with(WASM_MAGIC) {
        return InputType::Wasm;
    }
    InputType::Js
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<(), String> {
    let builtins = BuiltinRegistry::from_cli(&cli);
    let fuel = cli.fuel.unwrap_or(u64::MAX);

    // 1. `-e` / `--eval` or `-p` / `--print` inline JavaScript evaluation.
    if let Some(code) = cli.eval.as_deref().or(cli.print.as_deref()) {
        if cli.input_type == Some(InputType::Wasm) {
            return Err("--eval/--print cannot be combined with `--input-type wasm`".to_owned());
        }
        let _forwarded_args = cli.script_args();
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
            );
        }
        return run_js_script(
            js_mod,
            unicode_mod,
            regexp_mod,
            code,
            print_result,
            fuel,
            cli.workers,
        );
    }

    // 2. Explicit file path or `-` (stdin).
    if let Some(entry) = cli.entry() {
        let _forwarded_args = cli.script_args();
        if entry == "-" {
            let mut bytes = Vec::new();
            io::stdin()
                .read_to_end(&mut bytes)
                .map_err(|e| format!("failed to read stdin: {e}"))?;
            return run_bytes(
                &builtins,
                cli.input_type,
                None,
                &bytes,
                &cli.wasm_func,
                fuel,
                cli.workers,
            );
        }
        let path = Path::new(entry);
        let bytes = fs::read(path).map_err(|e| format!("failed to read `{entry}`: {e}"))?;
        return run_bytes(
            &builtins,
            cli.input_type,
            Some(path),
            &bytes,
            &cli.wasm_func,
            fuel,
            cli.workers,
        );
    }

    // 3. No positional entrypoint: piped stdin executes; interactive TTY launches REPL.
    if !io::stdin().is_terminal() {
        let mut bytes = Vec::new();
        io::stdin()
            .read_to_end(&mut bytes)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        return run_bytes(
            &builtins,
            cli.input_type,
            None,
            &bytes,
            &cli.wasm_func,
            fuel,
            cli.workers,
        );
    }

    if cli.input_type == Some(InputType::Wasm) {
        return Err("cannot start interactive REPL with `--input-type wasm`".to_owned());
    }
    let js_mod = builtins.resolve("js")?;
    let unicode_mod = builtins.resolve("unicode")?;
    let regexp_mod = builtins.resolve("regexp")?;
    run_repl(js_mod, unicode_mod, regexp_mod, fuel, cli.workers)
}

fn run_bytes(
    builtins: &BuiltinRegistry,
    explicit_type: Option<InputType>,
    path: Option<&Path>,
    bytes: &[u8],
    wasm_func: &str,
    fuel: u64,
    workers: usize,
) -> Result<(), String> {
    match detect_input_type(explicit_type, path, bytes) {
        InputType::Wasm => run_wasm_bytes(bytes, wasm_func, fuel, workers),
        InputType::Js => {
            let script = std::str::from_utf8(bytes)
                .map_err(|e| format!("script is not valid UTF-8: {e}"))?;
            let js_mod = builtins.resolve("js")?;
            let unicode_mod = builtins.resolve("unicode")?;
            let regexp_mod = builtins.resolve("regexp")?;
            run_js_script(
                js_mod,
                unicode_mod,
                regexp_mod,
                script,
                false,
                fuel,
                workers,
            )
        }
        InputType::Module => {
            let script = std::str::from_utf8(bytes)
                .map_err(|e| format!("module is not valid UTF-8: {e}"))?;
            let js_mod = builtins.resolve("js")?;
            let unicode_mod = builtins.resolve("unicode")?;
            let regexp_mod = builtins.resolve("regexp")?;
            run_js_module(js_mod, unicode_mod, regexp_mod, path, script, fuel, workers)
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

fn run_js_script(
    compiled: Arc<Module>,
    unicode_mod: Arc<Module>,
    regexp_mod: Arc<Module>,
    script: &str,
    print_result: bool,
    fuel: u64,
    workers: usize,
) -> Result<(), String> {
    let kernel = Kernel::new(workers);
    let max_msg = script.len().max(128 * 1024);
    let (in_tx, in_rx) = kernel.create_channel(4, max_msg);
    let (out_tx, out_rx) = kernel.create_channel(4, 4 * 1024 * 1024);

    let mut caps = CapTable::new();
    caps.set_allow_log(true);
    caps.set_allow_code_load(true);
    caps.set_allow_random(true);
    let h_in = caps.insert(in_rx).map_err(|e| e.to_string())?;
    let h_out = caps.insert(out_tx).map_err(|e| e.to_string())?;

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
    in_tx
        .send_blocking(script.as_bytes().to_vec())
        .map_err(|e| format!("failed to send script: {e:?}"))?;
    drop(in_tx);

    let outcome = handle.join();
    match outcome.result {
        Ok(_) => {
            if let Ok(reply) = out_rx.recv_host() {
                let s = String::from_utf8_lossy(&reply);
                if s.starts_with("Error: ") {
                    return Err(s.into_owned());
                }
                if print_result {
                    println!("{s}");
                }
            }
            Ok(())
        }
        Err(trap) => Err(format!("error: {trap}")),
    }
}

/// Scans `src` for quoted or static-template relative module specifiers
/// (`./...` or `../...`) used by `import`/`export ... from` or `import(...)`
/// while skipping line comments (`//`), block comments (`/* ... */`), and
/// RegExp literals so apostrophes/quotes in comments or regexes cannot desync
/// the scanner.
fn extract_relative_specifiers(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut prev_allows_regex = true;
    while i < bytes.len() {
        let b = bytes[i];
        // Line comment `// ...`
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        // Block comment `/* ... */`
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        // RegExp literal `/pattern/flags`
        if b == b'/' && prev_allows_regex {
            i += 1;
            let mut in_class = false;
            while i < bytes.len() {
                let c = bytes[i];
                if c == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else if c == b'[' {
                    in_class = true;
                    i += 1;
                } else if c == b']' {
                    in_class = false;
                    i += 1;
                } else if c == b'/' && !in_class {
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                    break;
                } else if c == b'\n' || c == b'\r' {
                    break;
                } else {
                    i += 1;
                }
            }
            prev_allows_regex = false;
            continue;
        }
        // Single/double quoted string literal
        if b == b'"' || b == b'\'' {
            let start = i + 1;
            i += 1;
            while i < bytes.len() && bytes[i] != b {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if i < bytes.len() {
                let lit = &src[start..i];
                if lit.starts_with("./") || lit.starts_with("../") {
                    out.push(lit.to_owned());
                }
                i += 1;
            }
            prev_allows_regex = false;
            continue;
        }
        // Template literal `` `...` `` (handles static `` import(`./x.mjs`) ``
        // and skips nested `${ ... }` expressions cleanly)
        if b == b'`' {
            let start = i + 1;
            i += 1;
            let mut has_expr = false;
            while i < bytes.len() && bytes[i] != b'`' {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else if bytes[i] == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                    has_expr = true;
                    i += 2;
                    let mut depth = 1usize;
                    while i < bytes.len() && depth > 0 {
                        match bytes[i] {
                            b'{' => {
                                depth += 1;
                                i += 1;
                            }
                            b'}' => {
                                depth -= 1;
                                i += 1;
                            }
                            b'"' | b'\'' => {
                                let q = bytes[i];
                                i += 1;
                                while i < bytes.len() && bytes[i] != q {
                                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                                        i += 2;
                                    } else {
                                        i += 1;
                                    }
                                }
                                if i < bytes.len() {
                                    i += 1;
                                }
                            }
                            _ => i += 1,
                        }
                    }
                } else {
                    i += 1;
                }
            }
            if i < bytes.len() {
                if !has_expr {
                    let lit = &src[start..i];
                    if lit.starts_with("./") || lit.starts_with("../") {
                        out.push(lit.to_owned());
                    }
                }
                i += 1;
            }
            prev_allows_regex = false;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b.is_ascii_alphanumeric() || b == b'_' || b == b'$' {
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$')
            {
                i += 1;
            }
            let word = &src[start..i];
            prev_allows_regex = matches!(
                word,
                "return"
                    | "throw"
                    | "case"
                    | "delete"
                    | "void"
                    | "typeof"
                    | "yield"
                    | "await"
                    | "in"
                    | "instanceof"
                    | "of"
                    | "new"
                    | "else"
                    | "do"
            );
            continue;
        }
        prev_allows_regex = !matches!(b, b')' | b']' | b'}');
        i += 1;
    }
    out
}

/// Lexically normalizes a filesystem path (resolving `.` and `..` without
/// dereferencing symlinks) so host-bundled module keys match the guest's
/// lexical `resolve_specifier` even when imports traverse symlinked directories.
fn normalize_lexical_path(path: &Path) -> PathBuf {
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

fn collect_disk_module_graph(
    entry_path: &Path,
    entry_source: &str,
) -> Result<(String, Vec<(String, String)>), String> {
    let lex_entry = normalize_lexical_path(entry_path);
    let entry_spec = lex_entry.to_string_lossy().into_owned();
    let mut visited = HashSet::new();
    let mut bundle = Vec::new();
    let mut queue = vec![(lex_entry, entry_spec.clone(), Some(entry_source.to_owned()))];

    while let Some((disk_path, spec, preloaded)) = queue.pop() {
        if !visited.insert(spec.clone()) {
            continue;
        }
        let src = match preloaded {
            Some(s) => s,
            None => fs::read_to_string(&disk_path)
                .map_err(|e| format!("failed to read module `{}`: {e}", disk_path.display()))?,
        };
        if let Some(parent) = disk_path.parent() {
            for rel in extract_relative_specifiers(&src) {
                let candidate = normalize_lexical_path(&parent.join(&rel));
                if candidate.is_file() {
                    let dep_spec = candidate.to_string_lossy().into_owned();
                    if !visited.contains(&dep_spec) {
                        queue.push((candidate, dep_spec, None));
                    }
                }
            }
        }
        bundle.push((spec, src));
    }
    Ok((entry_spec, bundle))
}

fn run_js_module(
    compiled: Arc<Module>,
    unicode_mod: Arc<Module>,
    regexp_mod: Arc<Module>,
    entry_path: Option<&Path>,
    entry_source: &str,
    fuel: u64,
    workers: usize,
) -> Result<(), String> {
    let (entry_spec, bundle) = if let Some(path) = entry_path {
        collect_disk_module_graph(path, entry_source)?
    } else {
        (
            "/stdin.mjs".to_owned(),
            vec![("/stdin.mjs".to_owned(), entry_source.to_owned())],
        )
    };

    let max_msg = bundle
        .iter()
        .map(|(k, v)| k.len() + v.len() + 16)
        .max()
        .unwrap_or(128 * 1024)
        .max(128 * 1024);
    let kernel = Kernel::new(workers);
    let (in_tx, in_rx) = kernel.create_channel(bundle.len() + 4, max_msg);
    let (out_tx, out_rx) = kernel.create_channel(bundle.len() + 4, 4 * 1024 * 1024);

    let mut caps = CapTable::new();
    caps.set_allow_log(true);
    caps.set_allow_code_load(true);
    caps.set_allow_random(true);
    let h_in = caps.insert(in_rx).map_err(|e| e.to_string())?;
    let h_out = caps.insert(out_tx).map_err(|e| e.to_string())?;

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
    match outcome.result {
        Ok(_) => {
            if let Ok(reply) = out_rx.recv_host() {
                let s = String::from_utf8_lossy(&reply);
                if s.starts_with("Error: ") {
                    return Err(s.into_owned());
                }
            }
            Ok(())
        }
        Err(trap) => Err(format!("error: {trap}")),
    }
}

fn run_repl(
    compiled: Arc<Module>,
    unicode_mod: Arc<Module>,
    regexp_mod: Arc<Module>,
    fuel: u64,
    workers: usize,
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
) -> Result<(), String> {
    let kernel = Kernel::new(workers);
    let (in_tx, in_rx) = kernel.create_channel(4, 256 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(4, 4 * 1024 * 1024);

    let mut caps = CapTable::new();
    caps.set_allow_log(true);
    caps.set_allow_code_load(true);
    caps.set_allow_random(true);
    let h_in = caps.insert(in_rx).map_err(|e| e.to_string())?;
    let h_out = caps.insert(out_tx).map_err(|e| e.to_string())?;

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
    fn clap_node_style_parsing_and_trailing_args() {
        // Basic eval and print flags.
        let cli = Cli::try_parse_from(["shojs", "-e", "console.log(1)"]).unwrap();
        assert_eq!(cli.eval.as_deref(), Some("console.log(1)"));
        assert!(cli.print.is_none());
        assert!(cli.entry().is_none());

        let cli = Cli::try_parse_from(["shojs", "-p", "2 + 2"]).unwrap();
        assert_eq!(cli.print.as_deref(), Some("2 + 2"));

        // `-e` and `-p` conflict cleanly.
        assert!(Cli::try_parse_from(["shojs", "-e", "1", "-p", "2"]).is_err());

        // Flags after ENTRY are forwarded verbatim to script `args`, NOT parsed by `shojs`.
        let cli = Cli::try_parse_from([
            "shojs", "--fuel", "5000", "app.js", "--fuel", "999", "-e", "ignored",
        ])
        .unwrap();
        assert_eq!(cli.fuel, Some(5000));
        assert_eq!(cli.entry(), Some("app.js"));
        assert_eq!(cli.script_args(), &["--fuel", "999", "-e", "ignored"]);

        // `--` stops option parsing so dash-prefixed filenames work.
        let cli = Cli::try_parse_from(["shojs", "--", "-weird.js", "--arg"]).unwrap();
        assert_eq!(cli.entry(), Some("-weird.js"));
        assert_eq!(cli.script_args(), &["--arg"]);

        // Builtin disable/override flags + validation.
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

        // Unknown builtin names are rejected at parse time.
        assert!(Cli::try_parse_from(["shojs", "--no-builtin", "nonexistent"]).is_err());
        assert!(Cli::try_parse_from(["shojs", "--builtin", "nonexistent=/tmp/x.wasm"]).is_err());
        assert!(Cli::try_parse_from(["shojs", "--builtin", "js"]).is_err());
        assert!(Cli::try_parse_from(["shojs", "--workers", "0"]).is_err());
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

        // Default allows autoloading compiled-in `js` and `regexp`.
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
        // Minimal valid WASM binary exporting `_start() -> i32` returning 77.
        let wasm: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
            0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, // () -> i32
            0x03, 0x02, 0x01, 0x00, // func 0
            0x07, 0x0a, 0x01, 0x06, b'_', b's', b't', b'a', b'r', b't', 0x00, 0x00, 0x0a, 0x07,
            0x01, 0x05, 0x00, 0x41, 0xcd, 0x00, 0x0b, // i32.const 77 (LEB128)
        ];
        let cli = Cli::try_parse_from(["shojs", "--no-builtins"]).unwrap();
        let reg = BuiltinRegistry::from_cli(&cli);
        // Raw WASM runs cleanly even with `--no-builtins`.
        run_bytes(&reg, None, None, wasm, "_start", u64::MAX, 1).expect("run wasm");
    }
}
