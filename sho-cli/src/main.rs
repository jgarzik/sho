use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use sho::compile::CompiledModule;
use sho::ipc::CapTable;
use sho::kernel::{DomainSpec, Kernel};
use sho::runtime::{InstanceConfig, Val};

sho::include_builtin!(js);

fn print_usage() {
    eprintln!(
        "sho {} - x86-64-v3 WebAssembly microkernel\n\n\
         Usage:\n\
           sho run <module.wasm> [--func <export>] [--fuel <n>] [--workers <n>]\n\
           sho js (-e <code> | <script.js>) [--wasm <sho_js.wasm>] [--fuel <n>]\n\
           sho --version\n\
           sho --help",
        sho::version()
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return ExitCode::SUCCESS;
    }
    if args[0] == "-V" || args[0] == "--version" {
        println!("sho {}", sho::version());
        return ExitCode::SUCCESS;
    }

    let res = match args[0].as_str() {
        "run" => cmd_run(&args[1..]),
        "js" => cmd_js(&args[1..]),
        other => Err(format!("unknown subcommand `{other}` (try `sho --help`)")),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("missing <module.wasm> path".to_owned());
    }
    let path = &args[0];
    let mut export = "_start".to_owned();
    let mut fuel = u64::MAX;
    let mut workers = 1usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--func" => {
                i += 1;
                export = args
                    .get(i)
                    .ok_or_else(|| "--func requires a value".to_owned())?
                    .clone();
            }
            "--fuel" => {
                i += 1;
                fuel = args
                    .get(i)
                    .ok_or_else(|| "--fuel requires a value".to_owned())?
                    .parse()
                    .map_err(|_| "invalid --fuel integer".to_owned())?;
            }
            "--workers" => {
                i += 1;
                workers = args
                    .get(i)
                    .ok_or_else(|| "--workers requires a value".to_owned())?
                    .parse()
                    .map_err(|_| "invalid --workers integer".to_owned())?;
            }
            flag => return Err(format!("unknown option `{flag}`")),
        }
        i += 1;
    }

    let bytes = fs::read(path).map_err(|e| format!("failed to read `{path}`: {e}"))?;
    let compiled = CompiledModule::from_bytes(&bytes).map_err(|e| e.to_string())?;

    let kernel = Kernel::new(workers);
    let mut spec = DomainSpec::new(compiled, export);
    spec.caps.set_allow_log(true);
    spec.config = InstanceConfig {
        fuel_budget: fuel,
        ..InstanceConfig::default()
    };

    let outcome = kernel.spawn(spec).map_err(|e| e.to_string())?.join();
    for line in &outcome.logs {
        println!("{line}");
    }
    match outcome.result {
        Ok(vals) => {
            if !vals.is_empty() {
                println!("{vals:?}");
            }
            Ok(())
        }
        Err(trap) => Err(trap.to_string()),
    }
}

fn cmd_js(args: &[String]) -> Result<(), String> {
    let mut code: Option<String> = None;
    let mut wasm_path: Option<PathBuf> = None;
    let mut fuel = u64::MAX;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-e" | "--eval" => {
                i += 1;
                code = Some(
                    args.get(i)
                        .ok_or_else(|| "-e requires JavaScript code".to_owned())?
                        .clone(),
                );
            }
            "--wasm" => {
                i += 1;
                wasm_path = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "--wasm requires a path".to_owned())?,
                ));
            }
            "--fuel" => {
                i += 1;
                fuel = args
                    .get(i)
                    .ok_or_else(|| "--fuel requires a value".to_owned())?
                    .parse()
                    .map_err(|_| "invalid --fuel integer".to_owned())?;
            }
            arg if !arg.starts_with('-') && code.is_none() => {
                code = Some(
                    fs::read_to_string(arg).map_err(|e| format!("failed to read `{arg}`: {e}"))?,
                );
            }
            flag => return Err(format!("unknown option `{flag}`")),
        }
        i += 1;
    }

    let script = code.ok_or_else(|| "provide `-e <code>` or a `<script.js>` path".to_owned())?;
    let compiled = match wasm_path {
        Some(path) => {
            let bytes =
                fs::read(&path).map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
            CompiledModule::from_bytes(&bytes).map_err(|e| e.to_string())?
        }
        None => js::compiled_module(),
    };

    let kernel = Kernel::new(1);
    let (in_tx, in_rx) = kernel.create_channel(4, 128 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(4, 128 * 1024);

    let mut caps = CapTable::new();
    caps.set_allow_log(true);
    let h_in = caps.insert(in_rx).map_err(|e| e.to_string())?;
    let h_out = caps.insert(out_tx).map_err(|e| e.to_string())?;

    let mut spec = DomainSpec::new(compiled, "eval_ipc");
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    spec.config = InstanceConfig {
        fuel_budget: fuel,
        ..InstanceConfig::default()
    };

    let handle = kernel.spawn(spec).map_err(|e| e.to_string())?;
    in_tx
        .send_host(script.into_bytes())
        .map_err(|e| format!("failed to send script: {e:?}"))?;
    drop(in_tx);

    let outcome = handle.join();
    for line in &outcome.logs {
        println!("{line}");
    }
    match outcome.result {
        Ok(_) => {
            if let Ok(reply) = out_rx.recv_host() {
                let s = String::from_utf8_lossy(&reply);
                if s != "undefined" {
                    println!("{s}");
                }
            }
            Ok(())
        }
        Err(trap) => Err(trap.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiled_in_js_module_is_static_and_executes() {
        let compiled = js::compiled_module();
        assert!(compiled.is_static());

        let kernel = Kernel::new(1);
        let (in_tx, in_rx) = kernel.create_channel(4, 64 * 1024);
        let (out_tx, out_rx) = kernel.create_channel(4, 64 * 1024);

        let mut caps = CapTable::new();
        caps.set_allow_log(true);
        let h_in = caps.insert(in_rx).unwrap();
        let h_out = caps.insert(out_tx).unwrap();

        let mut spec = DomainSpec::new(compiled, "eval_ipc");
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
}
