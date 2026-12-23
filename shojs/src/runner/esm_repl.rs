//! Relative ESM graph scanner/bundler, ESM module runner, and interactive REPL.

use std::collections::{HashSet, VecDeque};
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use shoken::Kernel;

use crate::cli::{CliError, JsModules, build_node_argv};
use crate::runner::{
    BootOutcome, GuestReply, NodeDomain, NodeDomainConfig, RunOptions, decode_guest_reply,
    default_log_sink, encode_eval_script_frame, encode_register_module_frame,
    encode_run_module_frame, parse_guest_reply, validate_module_spec,
};
use crate::sandbox::{SandboxPolicy, normalize_lexical_path};

fn is_js_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b == b'$' || b >= 0x80
}

fn is_js_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$' || b >= 0x80
}

fn read_js_quoted_string(bytes: &[u8], pos: &mut usize) -> Option<String> {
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
}

fn skip_js_template_chunk(
    bytes: &[u8],
    pos: &mut usize,
    stack: &mut Vec<usize>,
    regex_allowed: &mut bool,
) {
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'\\' {
            *pos = (*pos + 2).min(bytes.len());
            continue;
        }
        if b == b'`' {
            *pos += 1;
            *regex_allowed = false;
            return;
        }
        if b == b'$' && bytes.get(*pos + 1) == Some(&b'{') {
            *pos += 2;
            stack.push(0);
            *regex_allowed = true;
            return;
        }
        *pos += 1;
    }
}

fn skip_js_regex_literal(bytes: &[u8], pos: &mut usize) {
    *pos += 1;
    let mut in_class = false;
    while *pos < bytes.len() {
        let c = bytes[*pos];
        if c == b'\\' {
            *pos = (*pos + 2).min(bytes.len());
            continue;
        }
        if c == b'[' {
            in_class = true;
        } else if c == b']' {
            in_class = false;
        } else if c == b'/' && !in_class {
            *pos += 1;
            while *pos < bytes.len() && bytes[*pos].is_ascii_alphabetic() {
                *pos += 1;
            }
            break;
        } else if c == b'\n' || c == b'\r' {
            break;
        }
        *pos += 1;
    }
}

/// Scans static relative ESM specifiers (`./...`, `../...`) from `import` and
/// `export ... from` statements while properly skipping comments, string
/// literals, template literals (including nested `${...}` expressions), and
/// regular expression literals.
pub(crate) fn extract_relative_esm_specifiers(src: &str) -> Vec<String> {
    const REGEX_PRECEDING_KEYWORDS: &[&str] = &[
        "return",
        "throw",
        "case",
        "yield",
        "await",
        "typeof",
        "void",
        "delete",
        "in",
        "instanceof",
        "of",
        "new",
        "else",
        "do",
    ];

    let bytes = src.as_bytes();
    let mut specs = Vec::new();
    let mut i = 0usize;
    let mut regex_allowed = true;
    // Tracks active `${ ... }` interpolation brace depths inside template literals.
    let mut template_brace_stack: Vec<usize> = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment.
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment.
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        // RegExp literal (only where a primary expression can start).
        if b == b'/' && regex_allowed {
            skip_js_regex_literal(bytes, &mut i);
            regex_allowed = false;
            continue;
        }
        // String literal.
        if b == b'\'' || b == b'"' {
            let _ = read_js_quoted_string(bytes, &mut i);
            regex_allowed = false;
            continue;
        }
        // Template literal start.
        if b == b'`' {
            i += 1;
            skip_js_template_chunk(bytes, &mut i, &mut template_brace_stack, &mut regex_allowed);
            continue;
        }
        // Track `{` / `}` for nested template literal `${ ... }` expressions.
        if b == b'{' {
            if let Some(depth) = template_brace_stack.last_mut() {
                *depth += 1;
            }
            regex_allowed = true;
            i += 1;
            continue;
        }
        if b == b'}' {
            if let Some(depth) = template_brace_stack.last_mut() {
                if *depth == 0 {
                    template_brace_stack.pop();
                    i += 1;
                    skip_js_template_chunk(
                        bytes,
                        &mut i,
                        &mut template_brace_stack,
                        &mut regex_allowed,
                    );
                    continue;
                }
                *depth -= 1;
            }
            regex_allowed = true;
            i += 1;
            continue;
        }
        // Identifiers & keywords (`from`, `import`, regex-allowing keywords).
        if is_js_ident_start(b) {
            let start = i;
            i += 1;
            while i < bytes.len() && is_js_ident(bytes[i]) {
                i += 1;
            }
            let ident = &bytes[start..i];
            let preceded_by_dot = start > 0 && bytes[start - 1] == b'.';
            if !preceded_by_dot && (ident == b"from" || ident == b"import") {
                let mut j = i;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if matches!(bytes.get(j), Some(b'\'' | b'"'))
                    && let Some(spec) = read_js_quoted_string(bytes, &mut j)
                {
                    if spec.starts_with("./") || spec.starts_with("../") {
                        specs.push(spec);
                    }
                    i = j;
                    regex_allowed = false;
                    continue;
                }
            }
            regex_allowed = !preceded_by_dot
                && std::str::from_utf8(ident)
                    .is_ok_and(|kw| REGEX_PRECEDING_KEYWORDS.contains(&kw));
            continue;
        }
        // Numeric literals.
        if b.is_ascii_digit() {
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.' || bytes[i] == b'_')
            {
                i += 1;
            }
            regex_allowed = false;
            continue;
        }
        // Punctuators.
        regex_allowed = !matches!(b, b')' | b']');
        i += 1;
    }
    specs
}

fn is_allowed_esm_bundle_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("mjs")
                || ext.eq_ignore_ascii_case("js")
                || ext.eq_ignore_ascii_case("cjs")
                || ext.eq_ignore_ascii_case("mts")
                || ext.eq_ignore_ascii_case("ts")
                || ext.eq_ignore_ascii_case("cts")
        })
}

/// Bundles relative static ESM dependencies of `entry_path` on the host so
/// `--deny-fs` / `--deny-all` / narrow `--allow-read` can still load the
/// entry's own module graph without relaxing guest filesystem capabilities.
///
/// Security confinement:
/// - Every candidate is canonicalized and strictly confined to `entry_dir`
///   (blocks `../` traversal and symlink escapes outside `entry_dir`).
/// - Only `.mjs`, `.js`, and `.cjs` files are preloaded.
/// - When `policy` specifies `--allow-read` (i.e. `!policy.deny_fs`),
///   `policy.allows_read` is also enforced on the canonical path.
pub(crate) fn collect_relative_esm_graph(
    entry_path: &Path,
    entry_source: &str,
    policy: &SandboxPolicy,
    bundle: &mut Vec<(String, String)>,
) {
    const MAX_BUNDLED_MODULES: usize = 256;
    let entry_norm = normalize_lexical_path(entry_path);
    let Some(entry_dir) = entry_norm.parent() else {
        return;
    };
    let Ok(entry_dir_canon) = fs::canonicalize(entry_dir) else {
        return;
    };

    let mut visited = HashSet::new();
    visited.insert(entry_norm.to_string_lossy().into_owned());
    let mut queue = VecDeque::new();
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
                PathBuf::from(format!("{}.mts", raw_target.display())),
                PathBuf::from(format!("{}.ts", raw_target.display())),
            ];
            let Some(found) = candidates
                .into_iter()
                .find(|p| is_allowed_esm_bundle_extension(p) && p.is_file())
            else {
                continue;
            };
            let Ok(found_canon) = fs::canonicalize(&found) else {
                continue;
            };
            if !is_allowed_esm_bundle_extension(&found_canon)
                || !found_canon.starts_with(&entry_dir_canon)
            {
                continue;
            }
            if !policy.deny_fs && !policy.allows_read(&found_canon) {
                continue;
            }
            let key = found.to_string_lossy().into_owned();
            if validate_module_spec(&key).is_err() || !visited.insert(key.clone()) {
                continue;
            }
            if let Ok(src) = fs::read_to_string(&found_canon) {
                bundle.push((key, src.clone()));
                queue.push_back((found, src));
            }
        }
    }
}

pub(crate) fn run_js_module(
    modules: JsModules,
    entry_path: Option<&Path>,
    entry_source: &str,
    opts: RunOptions<'_>,
) -> Result<u8, CliError> {
    let entry_spec = if let Some(path) = entry_path {
        normalize_lexical_path(path).to_string_lossy().into_owned()
    } else {
        "/stdin.mjs".to_owned()
    };
    validate_module_spec(&entry_spec)?;

    let mut bundle = vec![(entry_spec.clone(), entry_source.to_owned())];
    if let Some(path) = entry_path
        && (opts.policy.deny_fs || !opts.policy.allow_read.is_empty())
    {
        collect_relative_esm_graph(path, entry_source, opts.policy, &mut bundle);
    }

    let max_msg = bundle
        .iter()
        .map(|(k, v)| k.len() + v.len() + 16)
        .max()
        .unwrap_or(128 * 1024)
        .max(128 * 1024);
    let kernel = Arc::new(Kernel::new(opts.workers));
    let domain = NodeDomain::spawn(NodeDomainConfig {
        kernel,
        modules,
        policy: opts.policy,
        fuel: opts.fuel,
        max_memory_pages: opts.max_memory_pages,
        argv: opts.argv,
        exec_argv: opts.exec_argv.to_vec(),
        cwd_override: None,
        attach_stdio: true,
        stdio_override: None,
        in_slots: bundle.len() + 8,
        in_max_msg: max_msg,
        out_slots: bundle.len() + 8,
        log_sink: default_log_sink(),
        unlimited_logs: false,
        conditions: opts.conditions.to_vec(),
        active_workers: Arc::new(AtomicUsize::new(0)),
        worker_parent_channels: None,
        code_cache: opts.code_cache,
        no_osr: opts.no_osr,
        no_strip_types: opts.no_strip_types,
        test_name_pattern: opts.test_name_pattern.map(str::to_owned),
    })?;

    match domain.boot(
        opts.conditions,
        opts.preloads,
        Some(&entry_spec),
        "module",
        false,
    )? {
        BootOutcome::Ready => {}
        BootOutcome::EarlyExit(early) => return domain.finish_with_trap_check(early),
        BootOutcome::ChannelClosed => {
            return domain.finish_with_trap_check(Err(CliError::Runtime(
                "guest domain exited unexpectedly during bootstrap".to_owned(),
            )));
        }
    }

    for (mod_spec, mod_src) in &bundle {
        let msg = encode_register_module_frame(mod_spec, mod_src);
        if domain.send(msg).is_err() {
            return domain.finish_with_trap_check(Err(CliError::Runtime(
                "guest domain closed while registering ES module".to_owned(),
            )));
        }
        match domain.recv() {
            Ok(reply) => match parse_guest_reply(&reply) {
                GuestReply::Exit { code, .. } => {
                    return domain.finish_with_trap_check(Ok((code & 0xff) as u8));
                }
                GuestReply::Error(err) => {
                    return domain.finish_with_trap_check(Err(CliError::Guest(err)));
                }
                GuestReply::Value(_) => {}
            },
            Err(_) => {
                return domain.finish_with_trap_check(Err(CliError::Runtime(
                    "guest domain exited while registering ES module".to_owned(),
                )));
            }
        }
    }
    domain.send(encode_run_module_frame(&entry_spec))?;

    let (outcome, out_rx) = domain.finish();
    match outcome.result {
        Ok(_) => {
            if let Ok(reply) = out_rx.recv_host() {
                decode_guest_reply(&reply, false)
            } else {
                Ok(0)
            }
        }
        Err(trap) => Err(CliError::Runtime(format!("error: {trap}"))),
    }
}

pub(crate) fn run_repl(modules: JsModules, opts: RunOptions<'_>) -> Result<u8, CliError> {
    let stdin = io::stdin();
    let out = Arc::new(Mutex::new(io::stdout()));
    let stderr = io::stderr();
    run_repl_io(modules, stdin.lock(), out, stderr, true, opts)
}

pub(crate) fn run_repl_io<R: BufRead, W: Write + Send + 'static, E: Write>(
    modules: JsModules,
    mut reader: R,
    out: Arc<Mutex<W>>,
    mut err: E,
    show_banner: bool,
    opts: RunOptions<'_>,
) -> Result<u8, CliError> {
    let log_out = Arc::clone(&out);
    let log_sink: Arc<dyn Fn(&str) + Send + Sync> = Arc::new(move |line: &str| {
        if let Ok(mut w) = log_out.lock() {
            let _ = writeln!(w, "{line}");
            let _ = w.flush();
        }
    });

    let kernel = Arc::new(Kernel::new(opts.workers));
    let domain = NodeDomain::spawn(NodeDomainConfig {
        kernel,
        modules,
        policy: opts.policy,
        fuel: opts.fuel,
        max_memory_pages: opts.max_memory_pages,
        argv: build_node_argv("", &[]),
        exec_argv: opts.exec_argv.to_vec(),
        cwd_override: None,
        attach_stdio: false,
        stdio_override: None,
        in_slots: 8,
        in_max_msg: 256 * 1024,
        out_slots: 8,
        log_sink,
        unlimited_logs: true,
        conditions: opts.conditions.to_vec(),
        active_workers: Arc::new(AtomicUsize::new(0)),
        worker_parent_channels: None,
        code_cache: opts.code_cache,
        no_osr: opts.no_osr,
        no_strip_types: opts.no_strip_types,
        test_name_pattern: opts.test_name_pattern.map(str::to_owned),
    })?;

    match domain.boot(opts.conditions, opts.preloads, None, "repl", false)? {
        BootOutcome::Ready => {}
        BootOutcome::EarlyExit(early) => return domain.finish_with_trap_check(early),
        BootOutcome::ChannelClosed => {
            return domain.finish_with_trap_check(Err(CliError::Runtime(
                "guest domain exited unexpectedly during REPL bootstrap".to_owned(),
            )));
        }
    }

    if show_banner && let Ok(mut w) = out.lock() {
        let _ = writeln!(
            w,
            "Welcome to shojs v{} (type `.exit` or Ctrl-D to quit)",
            shoken::version()
        );
    }

    let mut exit_code = 0u8;
    let mut line = String::new();
    loop {
        if show_banner && let Ok(mut w) = out.lock() {
            let _ = write!(w, "> ");
            let _ = w.flush();
        }
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| CliError::Io(format!("failed to read input: {e}")))?;
        if n == 0 {
            if show_banner && let Ok(mut w) = out.lock() {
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
        if domain.send(encode_eval_script_frame(trimmed)).is_err() {
            break;
        }
        match domain.recv() {
            Ok(reply) => match parse_guest_reply(&reply) {
                GuestReply::Exit { code, body } => {
                    if !body.is_empty()
                        && let Ok(mut w) = out.lock()
                    {
                        let _ = writeln!(w, "{body}");
                    }
                    exit_code = (code & 0xff) as u8;
                    break;
                }
                GuestReply::Error(msg) => {
                    let _ = writeln!(err, "{msg}");
                }
                GuestReply::Value(val) => {
                    if let Ok(mut w) = out.lock() {
                        let _ = writeln!(w, "{val}");
                    }
                }
            },
            Err(_) => break,
        }
    }

    let (outcome, _out_rx) = domain.finish();
    match outcome.result {
        Ok(_) => Ok(exit_code),
        Err(trap) => Err(CliError::Runtime(format!("error: {trap}"))),
    }
}
