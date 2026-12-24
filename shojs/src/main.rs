mod cli;
mod code_cache;
mod runner;
mod sandbox;
mod service;
mod tls_provider;

use std::fs;
use std::io::{self, IsTerminal, Read};
use std::path::Path;
use std::process::ExitCode;

use clap::Parser;

use crate::cli::{BuiltinRegistry, Cli, CliError, InputType, build_node_argv, detect_input_type};
use crate::code_cache::DiskCodeCache;
use crate::runner::{
    RunOptions, check_js_syntax, run_bytes, run_js_module, run_js_script, run_repl, run_test_suite,
    serve_wasi_http,
};
use crate::sandbox::{SandboxPolicy, normalize_lexical_path};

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

fn validate_component_with_wit(
    wit_path: &Path,
    wit_world: Option<&str>,
    entry_name: &str,
    bytes: &[u8],
) -> Result<(), CliError> {
    if !shoken::component::is_component_binary(bytes) {
        return Err(CliError::Config(format!(
            "`{entry_name}` is not a WebAssembly Component Model binary (required by `--wit`)"
        )));
    }
    let resolve = shoken::wit::Resolve::parse_path(wit_path).map_err(|e| {
        CliError::Config(format!("failed to parse WIT `{}`: {e}", wit_path.display()))
    })?;
    let comp = shoken::component::decode_component(bytes)
        .map_err(|e| CliError::Runtime(format!("invalid WebAssembly component: {e}")))?;
    shoken::wit::validate_component_against_world(&comp, &resolve, wit_world).map_err(|errs| {
        let joined = errs
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n  ");
        CliError::Config(format!(
            "component `{entry_name}` does not conform to WIT world:\n  {joined}"
        ))
    })?;
    Ok(())
}

/// Parsed top-level execution mode resolved from CLI flags and stdin TTY state.
#[derive(Debug, PartialEq, Eq)]
enum RunMode<'a> {
    /// Standalone `--wit <PATH>` validation without executing a guest binary.
    WitOnly {
        wit_path: &'a Path,
        wit_world: Option<&'a str>,
    },
    /// `--test [PATHS...]` domain-isolated multi-file test runner.
    Test { paths: &'a [String] },
    /// `-c` / `--check <ENTRY>` parse-only syntax validation without execution.
    Check { entry: &'a str },
    /// `--serve <ADDR>` WASI HTTP incoming-handler server.
    Serve { bind_addr: &'a str, entry: &'a str },
    /// `-e` / `--eval` or `-p` / `--print` inline JavaScript evaluation.
    Eval {
        code: &'a str,
        print_result: bool,
        is_module: bool,
    },
    /// Explicit `-` positional entrypoint or piped non-TTY stdin.
    Stdin {
        argv0: &'a str,
        forwarded: &'a [String],
        validate_wit: bool,
    },
    /// Explicit file path entrypoint.
    File {
        entry: &'a str,
        forwarded: &'a [String],
    },
    /// Interactive JavaScript REPL on a TTY.
    Repl,
}

/// Resolves the single active [`RunMode`] and enforces all cross-flag conflicts
/// upfront before initializing builtins, caches, or domains.
fn resolve_run_mode<'a>(cli: &'a Cli, stdin_is_tty: bool) -> Result<RunMode<'a>, CliError> {
    if cli.wit_world.is_some() && cli.wit.is_none() {
        return Err(CliError::Config(
            "--wit-world requires --wit <PATH>".to_owned(),
        ));
    }

    if cli.test {
        if cli.wit.is_some() {
            return Err(CliError::Config(
                "--test cannot be combined with --wit".to_owned(),
            ));
        }
        return Ok(RunMode::Test {
            paths: &cli.entry_and_args,
        });
    }

    if cli.check {
        let Some(entry) = cli.entry() else {
            return Err(CliError::Config(
                "--check requires a script or module entry path".to_owned(),
            ));
        };
        return Ok(RunMode::Check { entry });
    }

    if let Some(wit_path) = cli.wit.as_deref()
        && cli.serve.is_none()
        && cli.eval.is_none()
        && cli.print.is_none()
        && cli.entry().is_none()
    {
        return Ok(RunMode::WitOnly {
            wit_path,
            wit_world: cli.wit_world.as_deref(),
        });
    }

    if let Some(bind_addr) = cli.serve.as_deref() {
        if cli.eval.is_some() || cli.print.is_some() {
            return Err(CliError::Config(
                "--serve cannot be combined with --eval/--print".to_owned(),
            ));
        }
        let Some(entry) = cli.entry() else {
            return Err(CliError::Config(
                "--serve requires a Component Model .wasm entry path".to_owned(),
            ));
        };
        return Ok(RunMode::Serve { bind_addr, entry });
    }

    if let Some(code) = cli.eval.as_deref().or(cli.print.as_deref()) {
        if cli.wit.is_some() {
            return Err(CliError::Config(
                "--wit cannot be combined with --eval/--print".to_owned(),
            ));
        }
        if cli.input_type == Some(InputType::Wasm) {
            return Err(CliError::Config(
                "--eval/--print cannot be combined with `--input-type wasm`".to_owned(),
            ));
        }
        if !cli.dir.is_empty() {
            return Err(CliError::Config(
                "--dir is only supported when running WASI or Component Model .wasm binaries"
                    .to_owned(),
            ));
        }
        let print_result = cli.print.is_some();
        let is_module = cli.input_type == Some(InputType::Module);
        if print_result && is_module {
            return Err(CliError::Config(
                "--print cannot be combined with `--input-type module`".to_owned(),
            ));
        }
        return Ok(RunMode::Eval {
            code,
            print_result,
            is_module,
        });
    }

    if let Some(entry) = cli.entry() {
        let forwarded = cli.script_args();
        if entry == "-" {
            return Ok(RunMode::Stdin {
                argv0: "-",
                forwarded,
                validate_wit: true,
            });
        }
        return Ok(RunMode::File { entry, forwarded });
    }

    if !stdin_is_tty {
        return Ok(RunMode::Stdin {
            argv0: "",
            forwarded: &[],
            validate_wit: false,
        });
    }

    if cli.input_type == Some(InputType::Wasm) {
        return Err(CliError::Config(
            "cannot start interactive REPL with `--input-type wasm`".to_owned(),
        ));
    }
    if !cli.dir.is_empty() {
        return Err(CliError::Config(
            "--dir is only supported when running WASI or Component Model .wasm binaries"
                .to_owned(),
        ));
    }
    Ok(RunMode::Repl)
}

fn run(cli: Cli) -> Result<u8, CliError> {
    let mode = resolve_run_mode(&cli, io::stdin().is_terminal())?;

    if let RunMode::WitOnly {
        wit_path,
        wit_world,
    } = mode
    {
        let resolve = shoken::wit::Resolve::parse_path(wit_path).map_err(|e| {
            CliError::Config(format!("failed to parse WIT `{}`: {e}", wit_path.display()))
        })?;
        if let Some(world) = wit_world {
            resolve.select_world(Some(world)).map_err(|e| {
                CliError::Config(format!(
                    "WIT world check failed for `{}`: {e}",
                    wit_path.display()
                ))
            })?;
        }
        return Ok(0);
    }

    let builtins = BuiltinRegistry::from_cli(&cli);
    let policy = SandboxPolicy::from_cli(&cli);
    let code_cache =
        DiskCodeCache::from_cli(cli.no_code_cache, &policy, cli.code_cache_dir.as_deref());
    let fuel = cli.fuel.unwrap_or(u64::MAX);
    let max_memory_pages = (cli.max_memory_mb as u32).saturating_mul(16).min(65536);
    let exec_argv = cli.exec_argv(&policy);
    let make_opts = |argv: Vec<String>| RunOptions {
        fuel,
        max_memory_pages,
        workers: cli.workers,
        policy: &policy,
        argv,
        exec_argv: &exec_argv,
        conditions: &cli.conditions,
        preloads: &cli.require,
        code_cache,
        no_osr: cli.no_osr,
        no_strip_types: cli.no_strip_types,
        test_name_pattern: cli.test_name_pattern.as_deref(),
        wasi_dirs: &cli.dir,
    };

    match mode {
        RunMode::WitOnly { .. } => unreachable!(),
        RunMode::Test { paths } => {
            let modules = builtins.resolve_js_modules()?;
            let opts = make_opts(build_node_argv("", &[]));
            run_test_suite(modules, paths, cli.input_type, cli.test_concurrency, opts)
        }
        RunMode::Check { entry } => {
            let path = Path::new(entry);
            let bytes = fs::read(path)
                .map_err(|e| CliError::Io(format!("failed to read `{entry}`: {e}")))?;
            let input_type = detect_input_type(cli.input_type, Some(path), &bytes);
            if input_type == InputType::Wasm {
                return Err(CliError::Config(format!(
                    "`{entry}` is a WebAssembly binary (unsupported with `--check`)"
                )));
            }
            let source = std::str::from_utf8(&bytes)
                .map_err(|e| CliError::Io(format!("script is not valid UTF-8: {e}")))?;
            let abs_entry = fs::canonicalize(path).unwrap_or_else(|_| normalize_lexical_path(path));
            let modules = builtins.resolve_js_modules()?;
            let opts = make_opts(build_node_argv(&abs_entry.to_string_lossy(), &[]));
            check_js_syntax(
                modules,
                Some(&abs_entry),
                input_type == InputType::Module,
                source,
                opts,
            )
        }
        RunMode::Serve { bind_addr, entry } => {
            let path = Path::new(entry);
            let bytes = fs::read(path)
                .map_err(|e| CliError::Io(format!("failed to read `{entry}`: {e}")))?;
            if !shoken::component::is_component_binary(&bytes) {
                return Err(CliError::Config(format!(
                    "`{entry}` is not a WebAssembly Component Model binary"
                )));
            }
            if let Some(wit_path) = cli.wit.as_deref() {
                validate_component_with_wit(wit_path, cli.wit_world.as_deref(), entry, &bytes)?;
            }
            let comp = shoken::component::decode_component(&bytes)
                .map_err(|e| CliError::Runtime(format!("invalid WebAssembly component: {e}")))?;
            let plan = comp.encode_plan().map_err(|e| {
                CliError::Runtime(format!("unsupported WebAssembly component: {e}"))
            })?;
            let wasi_mod = builtins.resolve("wasi")?;
            let abs_entry = fs::canonicalize(path).unwrap_or_else(|_| normalize_lexical_path(path));
            let opts = make_opts(build_node_argv(
                &abs_entry.to_string_lossy(),
                cli.script_args(),
            ));
            serve_wasi_http(wasi_mod, bind_addr, &plan, opts)
        }
        RunMode::Eval {
            code,
            print_result,
            is_module,
        } => {
            let opts = make_opts(build_node_argv("", cli.script_args()));
            let modules = builtins.resolve_js_modules()?;
            if is_module {
                run_js_module(modules, None, code, opts)
            } else {
                run_js_script(modules, None, code, print_result, opts)
            }
        }
        RunMode::Stdin {
            argv0,
            forwarded,
            validate_wit,
        } => {
            let mut bytes = Vec::new();
            io::stdin()
                .read_to_end(&mut bytes)
                .map_err(|e| CliError::Io(format!("failed to read stdin: {e}")))?;
            if validate_wit && let Some(wit_path) = cli.wit.as_deref() {
                validate_component_with_wit(wit_path, cli.wit_world.as_deref(), "-", &bytes)?;
            }
            let opts = make_opts(build_node_argv(argv0, forwarded));
            run_bytes(
                &builtins,
                cli.input_type,
                None,
                &bytes,
                &cli.wasm_func,
                opts,
            )
        }
        RunMode::File { entry, forwarded } => {
            let path = Path::new(entry);
            let bytes = fs::read(path)
                .map_err(|e| CliError::Io(format!("failed to read `{entry}`: {e}")))?;
            if let Some(wit_path) = cli.wit.as_deref() {
                validate_component_with_wit(wit_path, cli.wit_world.as_deref(), entry, &bytes)?;
            }
            let abs_entry = fs::canonicalize(path).unwrap_or_else(|_| normalize_lexical_path(path));
            let opts = make_opts(build_node_argv(&abs_entry.to_string_lossy(), forwarded));
            run_bytes(
                &builtins,
                cli.input_type,
                Some(&abs_entry),
                &bytes,
                &cli.wasm_func,
                opts,
            )
        }
        RunMode::Repl => {
            let modules = builtins.resolve_js_modules()?;
            let opts = make_opts(build_node_argv("", &[]));
            run_repl(modules, opts)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::net::IpAddr;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    use clap::Parser;
    use shoken::{CapTable, DomainSpec, Kernel, Val};

    use crate::cli::{
        BuiltinRegistry, Cli, InputType, JsModules, detect_input_type,
        extract_top_level_json_string,
    };
    use crate::run;
    use crate::runner::{
        RunOptions, collect_relative_esm_graph, extract_relative_esm_specifiers, run_bytes,
        run_repl_io,
    };
    use crate::sandbox::{SandboxPolicy, build_net_policy_from_rules};
    use crate::service::{self, HostServiceBroker};

    fn test_modules() -> JsModules {
        let cli = Cli::try_parse_from(["shojs"]).unwrap();
        BuiltinRegistry::from_cli(&cli)
            .resolve_js_modules()
            .unwrap()
    }

    #[test]
    fn compiled_in_js_module_is_static_and_executes() {
        let mods = test_modules();
        assert!(mods.js.is_static());
        assert!(mods.unicode.is_static());
        assert!(mods.regexp.is_static());
        let cli = Cli::try_parse_from(["shojs"]).unwrap();
        assert!(
            BuiltinRegistry::from_cli(&cli)
                .resolve("wasi")
                .unwrap()
                .is_static()
        );
        assert_eq!(mods.node_bundles.len(), 14);
        for (id, loader, meta) in &mods.node_bundles {
            let m = loader();
            assert!(m.is_static(), "node_bundle_{id} must be static AOT");
            assert!(meta.starts_with(b"SJSM"), "node_bundle_{id} meta magic");
        }

        let kernel = Kernel::new(1);
        let (in_tx, in_rx) = kernel.create_channel(4, 64 * 1024);
        let (out_tx, out_rx) = kernel.create_channel(4, 64 * 1024);

        let mut caps = CapTable::new();
        caps.set_allow_log(true);
        caps.set_allow_code_load(true);
        let h_in = caps.insert(in_rx).unwrap();
        let h_out = caps.insert(out_tx).unwrap();

        let mut spec = DomainSpec::new(mods.js, "eval_ipc")
            .with_linked_module("unicode", mods.unicode)
            .with_linked_module("regexp", mods.regexp);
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
        assert_eq!(
            sho_abi::session::decode_reply(&reply),
            Some(sho_abi::session::SessionReply::Value("43"))
        );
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
    fn sandbox_policy_attenuates_cap_table_and_validates_cidr() {
        let cli = Cli::try_parse_from(["shojs", "--deny-all", "--allow-net=loopback"]).unwrap();
        let pol = SandboxPolicy::from_cli(&cli);
        assert!(pol.deny_fs);
        assert!(!pol.deny_net);
        assert!(pol.deny_run);
        assert!(pol.deny_env);
        assert!(!pol.allows_env("HOME"));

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

        // Out-of-range CIDR prefix lengths and empty `--allow-net` rules must be rejected explicitly.
        assert!(build_net_policy_from_rules(&["".to_owned()]).is_err());
        assert!(build_net_policy_from_rules(&["   ".to_owned()]).is_err());
        assert!(build_net_policy_from_rules(&["10.0.0.0/33".to_owned()]).is_err());
        assert!(build_net_policy_from_rules(&["2001:db8::/129".to_owned()]).is_err());
        assert!(build_net_policy_from_rules(&["10.0.0.0/32".to_owned()]).is_ok());
        assert!(build_net_policy_from_rules(&["2001:db8::/128".to_owned()]).is_ok());

        // Narrow `--allow-env` must gate `HOME` / `TMPDIR`.
        let cli_env = Cli::try_parse_from(["shojs", "--deny-all", "--allow-env", "FOO"]).unwrap();
        let env_pol = SandboxPolicy::from_cli(&cli_env);
        assert!(env_pol.allows_env("FOO"));
        assert!(!env_pol.allows_env("HOME"));
        assert!(!env_pol.allows_env("TMPDIR"));
    }

    #[test]
    fn esm_scanner_skips_templates_regex_comments_and_confines_graph() {
        let src = r#"
            // import './from_line_comment.js';
            /* export * from './from_block_comment.js'; */
            const s1 = "import './from_string.js'";
            const s2 = `import './from_template.js' ${1 + 2} from './still_template.js'`;
            const re = /from '\.\/from_regex\.js'/g;
            const div = 10 / 2;
            import real from './real.mjs';
            export { x } from './nested/dep.js';
        "#;
        assert_eq!(
            extract_relative_esm_specifiers(src),
            vec!["./real.mjs".to_owned(), "./nested/dep.js".to_owned()]
        );

        // Verify `collect_relative_esm_graph` rejects `../` escapes and non-JS files.
        let base = std::env::temp_dir().join(format!("shojs_esm_confine_{}", std::process::id()));
        let app_dir = base.join("app");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&app_dir).unwrap();
        std::fs::write(base.join("secret.js"), "export const s = 1;").unwrap();
        std::fs::write(app_dir.join("data.env"), "SECRET=1").unwrap();
        std::fs::write(app_dir.join("ok.mjs"), "export const ok = 42;").unwrap();
        let entry = app_dir.join("index.mjs");
        let entry_src = r#"
            import '../secret.js';
            import './data.env';
            import './ok.mjs';
        "#;
        std::fs::write(&entry, entry_src).unwrap();

        let policy = SandboxPolicy {
            deny_fs: true,
            ..SandboxPolicy::default()
        };
        let mut bundle = Vec::new();
        collect_relative_esm_graph(&entry, entry_src, &policy, &mut bundle);
        assert_eq!(bundle.len(), 1);
        assert!(bundle[0].0.ends_with("ok.mjs"), "got: {:?}", bundle);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn host_service_broker_zlib_crypto_and_os_round_trip() {
        let mut broker =
            HostServiceBroker::new(Instant::now(), SandboxPolicy::default(), None, None);
        let call = |b: &mut HostServiceBroker, req: &[u8]| -> Vec<u8> {
            let mut out = Vec::new();
            b.dispatch_into(req, &mut out);
            out
        };

        // 1. Gzip + gunzip round-trip via pure-Rust flate2.
        let mut gz_req = Vec::new();
        gz_req.extend_from_slice(&service::SVC_ZLIB_OP.to_le_bytes());
        gz_req.push(0); // gzip
        gz_req.push(6); // level
        gz_req.extend_from_slice(b"hello pure-rust zlib in shojs!");
        let gz_rep = call(&mut broker, &gz_req);
        assert_eq!(gz_rep[0], 0);
        let compressed = &gz_rep[1..];

        let mut ungz_req = Vec::new();
        ungz_req.extend_from_slice(&service::SVC_ZLIB_OP.to_le_bytes());
        ungz_req.push(1); // gunzip
        ungz_req.push(0);
        ungz_req.extend_from_slice(compressed);
        let ungz_rep = call(&mut broker, &ungz_req);
        assert_eq!(ungz_rep[0], 0);
        assert_eq!(&ungz_rep[1..], b"hello pure-rust zlib in shojs!");

        // 2. SHA-256 hash of "abc".
        let mut h_req = Vec::new();
        h_req.extend_from_slice(&service::SVC_CRYPTO_HASH.to_le_bytes());
        h_req.push(6);
        h_req.extend_from_slice(b"sha256");
        h_req.extend_from_slice(b"abc");
        let h_rep = call(&mut broker, &h_req);
        assert_eq!(h_rep[0], 0);
        assert_eq!(h_rep[1..].len(), 32);
        assert_eq!(h_rep[1], 0xba);
        assert_eq!(h_rep[2], 0x78);

        // 3. OS info (unrestricted + `--allow-env`-gated broker check).
        let os_rep = call(&mut broker, &service::SVC_OS_INFO.to_le_bytes());
        assert_eq!(os_rep[0], 0);
        assert!(os_rep.len() > 60);

        let restricted = SandboxPolicy {
            allow_env: vec!["ONLY_ALLOWED".to_owned()],
            ..SandboxPolicy::default()
        };
        let mut broker2 = HostServiceBroker::new(Instant::now(), restricted, None, None);
        let os_rep2 = call(&mut broker2, &service::SVC_OS_INFO.to_le_bytes());
        assert_eq!(os_rep2[0], 0);
        let os_json = std::str::from_utf8(&os_rep2[1..]).unwrap();
        assert!(os_json.contains("\"homedir\":\"\""), "got: {os_json}");
        assert!(os_json.contains("\"tmpdir\":\"/tmp\""), "got: {os_json}");
    }

    #[test]
    fn builtin_registry_respects_no_builtins_and_no_builtin_js() {
        let cli_all = Cli::try_parse_from(["shojs", "--no-builtins"]).unwrap();
        let reg_all = BuiltinRegistry::from_cli(&cli_all);
        let Err(err) = reg_all.resolve("js") else {
            panic!("expected js builtin to be disabled");
        };
        assert!(err.to_string().contains("disabled"), "got: {err}");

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
        let code = run_repl_io(
            test_modules(),
            &input[..],
            Arc::clone(&out),
            &mut err,
            false,
            RunOptions {
                fuel: u64::MAX,
                max_memory_pages: crate::cli::DEFAULT_MAX_MEMORY_PAGES,
                workers: 1,
                policy: &policy,
                argv: vec!["shojs".into()],
                exec_argv: &[],
                conditions: &[],
                preloads: &[],
                code_cache: None,
                no_osr: false,
                no_strip_types: false,
                test_name_pattern: None,
                wasi_dirs: &[],
            },
        )
        .expect("repl exited cleanly");
        assert_eq!(code, 0);
        assert_eq!(
            String::from_utf8(out.lock().unwrap().clone()).unwrap(),
            "undefined\nlive 20\n42\n21\n"
        );
        assert_eq!(String::from_utf8(err).unwrap(), "Error: boom\n");
    }

    #[test]
    fn repl_supports_worker_threads_via_unified_node_domain() {
        let input = concat!(
            "const { Worker } = require('node:worker_threads');\n",
            "const w = new Worker(\"const { parentPort } = require('node:worker_threads'); parentPort.postMessage('repl-worker-ok');\", { eval: true }); w.on('message', (m) => console.log('REPL_MSG:' + m)); w.on('exit', (c) => console.log('REPL_EXIT:' + c));\n",
            ".exit\n"
        );
        let out = Arc::new(Mutex::new(Vec::new()));
        let mut err = Vec::new();
        let policy = SandboxPolicy::default();
        let code = run_repl_io(
            test_modules(),
            input.as_bytes(),
            Arc::clone(&out),
            &mut err,
            false,
            RunOptions {
                fuel: u64::MAX,
                max_memory_pages: crate::cli::DEFAULT_MAX_MEMORY_PAGES,
                workers: 2,
                policy: &policy,
                argv: vec!["shojs".into()],
                exec_argv: &[],
                conditions: &[],
                preloads: &[],
                code_cache: None,
                no_osr: false,
                no_strip_types: false,
                test_name_pattern: None,
                wasi_dirs: &[],
            },
        )
        .expect("repl worker_threads exited cleanly");
        assert_eq!(code, 0);
        let stdout_str = String::from_utf8(out.lock().unwrap().clone()).unwrap();
        assert!(
            err.is_empty(),
            "unexpected REPL stderr: {}",
            String::from_utf8_lossy(&err)
        );
        assert!(
            stdout_str.contains("REPL_MSG:repl-worker-ok"),
            "expected repl worker message in stdout, got: {stdout_str:?}"
        );
        assert!(
            stdout_str.contains("REPL_EXIT:0"),
            "expected repl worker exit 0 in stdout, got: {stdout_str:?}"
        );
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
            RunOptions {
                fuel: u64::MAX,
                max_memory_pages: crate::cli::DEFAULT_MAX_MEMORY_PAGES,
                workers: 1,
                policy: &policy,
                argv: vec!["shojs".into()],
                exec_argv: &[],
                conditions: &[],
                preloads: &[],
                code_cache: None,
                no_osr: false,
                no_strip_types: false,
                test_name_pattern: None,
                wasi_dirs: &[],
            },
        )
        .expect("run wasm");
    }

    #[test]
    fn json_package_extractor_handles_bom_and_rejects_multibyte_escapes() {
        assert_eq!(
            extract_top_level_json_string("\u{FEFF}{\"type\":\"module\"}", "type").as_deref(),
            Some("module")
        );
        // Backslash followed by a multi-byte UTF-8 character must return None
        // rather than slicing mid-codepoint and panicking.
        assert_eq!(
            extract_top_level_json_string("{\"name\":\"\\\u{00E9}\",\"type\":\"module\"}", "type"),
            None
        );
    }

    #[test]
    fn resolve_run_mode_parses_all_variants_and_rejects_conflicts() {
        use crate::{RunMode, resolve_run_mode};

        let c_wit =
            Cli::try_parse_from(["shojs", "--wit", "world.wit", "--wit-world", "w"]).unwrap();
        assert_eq!(
            resolve_run_mode(&c_wit, true).unwrap(),
            RunMode::WitOnly {
                wit_path: Path::new("world.wit"),
                wit_world: Some("w"),
            }
        );

        let c_serve =
            Cli::try_parse_from(["shojs", "--serve", "127.0.0.1:8080", "app.wasm"]).unwrap();
        assert_eq!(
            resolve_run_mode(&c_serve, true).unwrap(),
            RunMode::Serve {
                bind_addr: "127.0.0.1:8080",
                entry: "app.wasm",
            }
        );

        let c_eval = Cli::try_parse_from(["shojs", "-p", "1+2"]).unwrap();
        assert_eq!(
            resolve_run_mode(&c_eval, true).unwrap(),
            RunMode::Eval {
                code: "1+2",
                print_result: true,
                is_module: false,
            }
        );

        let c_stdin = Cli::try_parse_from(["shojs", "-", "--flag"]).unwrap();
        assert_eq!(
            resolve_run_mode(&c_stdin, true).unwrap(),
            RunMode::Stdin {
                argv0: "-",
                forwarded: &["--flag".to_owned()],
                validate_wit: true,
            }
        );

        let c_pipe = Cli::try_parse_from(["shojs"]).unwrap();
        assert_eq!(
            resolve_run_mode(&c_pipe, false).unwrap(),
            RunMode::Stdin {
                argv0: "",
                forwarded: &[],
                validate_wit: false,
            }
        );
        assert_eq!(resolve_run_mode(&c_pipe, true).unwrap(), RunMode::Repl);

        let c_file = Cli::try_parse_from(["shojs", "index.js", "arg1"]).unwrap();
        assert_eq!(
            resolve_run_mode(&c_file, true).unwrap(),
            RunMode::File {
                entry: "index.js",
                forwarded: &["arg1".to_owned()],
            }
        );

        // Cross-flag conflicts must fail upfront before initializing runtime state.
        for bad in [
            &["shojs", "--wit-world", "w"][..],
            &["shojs", "--serve", "127.0.0.1:8080"][..],
            &["shojs", "--serve", "127.0.0.1:8080", "-e", "1", "a.wasm"][..],
            &["shojs", "-e", "1", "--wit", "w.wit"][..],
            &["shojs", "-e", "1", "--input-type", "wasm"][..],
            &["shojs", "-e", "1", "--dir", "."][..],
            &["shojs", "-p", "1", "--input-type", "module"][..],
            &["shojs", "--input-type", "wasm"][..],
            &["shojs", "--dir", "."][..],
        ] {
            let cli = Cli::try_parse_from(bad).unwrap();
            assert!(
                resolve_run_mode(&cli, true).is_err(),
                "expected conflict for {bad:?}"
            );
        }
    }

    #[test]
    fn cli_rejects_print_with_module_and_deny_env_with_env_file() {
        let cli = Cli::try_parse_from(["shojs", "--input-type", "module", "-p", "1 + 1"]).unwrap();
        let err = run(cli).unwrap_err().to_string();
        assert!(err.contains("--print"), "got: {err}");

        let cli2 =
            Cli::try_parse_from(["shojs", "--deny-env", "--env-file", "/tmp/does_not_matter"])
                .unwrap();
        let pol = SandboxPolicy::from_cli(&cli2);
        let mut caps = CapTable::new();
        let err2 = pol
            .apply_to_caps(&mut caps, vec!["shojs".into()], false)
            .unwrap_err();
        assert!(err2.contains("--env-file"), "got: {err2}");
    }

    #[test]
    fn broker_hardens_zlib_eviction_chdir_oracle_and_tls_limits() {
        let base = std::env::temp_dir().join(format!("shojs_broker_audit_{}", std::process::id()));
        let allowed = base.join("allowed");
        let secret_file = base.join("secret.txt");
        let escape_link = allowed.join("escape");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&allowed).unwrap();
        std::fs::write(&secret_file, "topsecret").unwrap();
        std::os::unix::fs::symlink(&secret_file, &escape_link).unwrap();

        let policy = SandboxPolicy {
            allow_read: vec![std::fs::canonicalize(&allowed).unwrap()],
            ..SandboxPolicy::default()
        };
        let mut broker = HostServiceBroker::new(Instant::now(), policy, None, None);
        let call = |b: &mut HostServiceBroker, req: &[u8]| -> Vec<u8> {
            let mut out = Vec::new();
            b.dispatch_into(req, &mut out);
            out
        };

        // 1. Relative chdir/realpath paths are rejected cleanly.
        let mut rel_chdir = service::SVC_CHDIR.to_le_bytes().to_vec();
        rel_chdir.extend_from_slice(b"relative/path");
        let rep = call(&mut broker, &rel_chdir);
        assert_eq!(rep[0], 1);
        assert!(String::from_utf8_lossy(&rep[1..]).contains("EINVAL"));

        // 2. Symlink to a file outside `--allow-read` returns EPERM (not ENOTDIR oracle).
        let mut esc_chdir = service::SVC_CHDIR.to_le_bytes().to_vec();
        esc_chdir.extend_from_slice(escape_link.to_string_lossy().as_bytes());
        let rep = call(&mut broker, &esc_chdir);
        assert_eq!(rep[0], 1);
        let msg = String::from_utf8_lossy(&rep[1..]);
        assert!(msg.contains("EPERM"), "expected EPERM, got: {msg}");

        // 3. Streaming zlib error evicts the poisoned session immediately.
        let mut open_req = service::SVC_ZLIB_OPEN.to_le_bytes().to_vec();
        open_req.extend_from_slice(&[1u8, 0u8]); // gunzip stream
        let open_rep = call(&mut broker, &open_req);
        assert_eq!(open_rep[0], 0);
        let zid = u32::from_le_bytes(open_rep[1..5].try_into().unwrap());

        let mut bad_feed = service::SVC_ZLIB_FEED.to_le_bytes().to_vec();
        bad_feed.extend_from_slice(&zid.to_le_bytes());
        bad_feed.push(0); // finish = false
        bad_feed.extend_from_slice(b"not-valid-gzip-bytes");
        let feed_rep = call(&mut broker, &bad_feed);
        assert_eq!(feed_rep[0], 1);

        // Feeding the evicted session again reports unknown session.
        let feed_rep2 = call(&mut broker, &bad_feed);
        assert_eq!(feed_rep2[0], 1);
        assert!(
            String::from_utf8_lossy(&feed_rep2[1..]).contains("unknown zlib session"),
            "got: {}",
            String::from_utf8_lossy(&feed_rep2[1..])
        );

        // 4. TLS feed rejects >4 MiB plaintext upfront without mutating session.
        let mut tls_new = service::SVC_TLS_CLIENT_NEW.to_le_bytes().to_vec();
        tls_new.push(0); // reject_unauth = false
        tls_new.extend_from_slice(&(9u16).to_le_bytes());
        tls_new.extend_from_slice(b"localhost");
        tls_new.extend_from_slice(&(0u32).to_le_bytes()); // ca_pem
        tls_new.extend_from_slice(&(0u16).to_le_bytes()); // alpn
        let tls_rep = call(&mut broker, &tls_new);
        assert_eq!(tls_rep[0], 0);
        let tid = u32::from_le_bytes(tls_rep[1..5].try_into().unwrap());

        let oversized = vec![b'A'; 4 * 1024 * 1024 + 1];
        let mut tls_feed = Vec::with_capacity(14 + oversized.len());
        tls_feed.extend_from_slice(&service::SVC_TLS_FEED.to_le_bytes());
        tls_feed.extend_from_slice(&tid.to_le_bytes());
        tls_feed.extend_from_slice(&(oversized.len() as u32).to_le_bytes());
        tls_feed.extend_from_slice(&oversized);
        tls_feed.extend_from_slice(&0u32.to_le_bytes());
        let feed_res = call(&mut broker, &tls_feed);
        assert_eq!(feed_res[0], 1);
        assert!(
            String::from_utf8_lossy(&feed_res[1..]).contains("exceeds 4 MiB"),
            "got: {}",
            String::from_utf8_lossy(&feed_res[1..])
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}
