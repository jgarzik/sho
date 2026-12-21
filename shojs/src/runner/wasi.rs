//! WASI Preview 1, Component Model (WASI 0.2/0.3), HTTP server, and raw WASM runners.

use std::fs;
use std::sync::Arc;
use std::time::Instant;

use shoken::{CapTable, DomainSpec, Engine, InstanceConfig, Kernel, Val};

use crate::cli::{CliError, WasiDirMap};
use crate::runner::{BrokerShutdownGuard, RunOptions, default_log_sink, write_stdout_line};
use crate::sandbox::SandboxPolicy;
use crate::service::{HostServiceBroker, SharedServiceBroker};

fn build_wasi_preopens(
    caps: &mut CapTable,
    policy: &SandboxPolicy,
    wasi_dirs: &[WasiDirMap],
    policy_dirs: Vec<(u32, String, bool)>,
) -> Result<Vec<(u32, bool, String)>, CliError> {
    if !wasi_dirs.is_empty() {
        for (h, _, _) in policy_dirs {
            let _ = caps.revoke(shoken::CapHandle::from_raw(h));
        }
        if policy.deny_fs {
            return Err(CliError::Config(
                "--dir denied by --deny-fs/--deny-all (pass --allow-read or --allow-write)"
                    .to_owned(),
            ));
        }
        let mut mapped = Vec::with_capacity(wasi_dirs.len());
        for dir_map in wasi_dirs {
            let canon = fs::canonicalize(&dir_map.host_dir).map_err(|e| {
                CliError::Config(format!(
                    "failed to open --dir `{}`: {e}",
                    dir_map.host_dir.display()
                ))
            })?;
            if !policy.allows_read(&canon) {
                return Err(CliError::Config(format!(
                    "--dir `{}` is outside allowed filesystem roots",
                    dir_map.host_dir.display()
                )));
            }
            let readonly = !policy.allow_read.is_empty()
                && !policy.allow_write.iter().any(|w| canon.starts_with(w));
            let rights = if readonly {
                shoken::Rights::FS_READ_ONLY
            } else {
                shoken::Rights::FS_ALL
            };
            let h = caps
                .insert_dir(&canon, rights)
                .map_err(|e| {
                    CliError::Config(format!(
                        "failed to preopen --dir `{}`: {e}",
                        dir_map.host_dir.display()
                    ))
                })?
                .map_err(|e| CliError::Runtime(e.to_string()))?;
            mapped.push((h.raw(), readonly, dir_map.guest_path.clone()));
        }
        Ok(mapped)
    } else {
        // Give any symlinked alias path its own kernel `CapHandle` so both the
        // canonical and user-typed paths are exposed as independent preopens
        // without sharing a single closeable handle.
        let mut seen_caps = std::collections::HashSet::with_capacity(policy_dirs.len());
        let mut mapped = Vec::with_capacity(policy_dirs.len());
        for (h, path, writable) in policy_dirs {
            let cap = if seen_caps.insert(h) {
                h
            } else {
                let rights = if writable {
                    shoken::Rights::FS_ALL
                } else {
                    shoken::Rights::FS_READ_ONLY
                };
                match caps.insert_dir(&path, rights) {
                    Ok(Ok(dup_h)) => dup_h.raw(),
                    _ => continue,
                }
            };
            mapped.push((cap, !writable, path));
        }
        Ok(mapped)
    }
}

pub(super) fn run_wasi_bytes(
    wasi_mod: Arc<shoken::Module>,
    mode: u8,
    export: &str,
    payload: &[u8],
    opts: RunOptions<'_>,
) -> Result<u8, CliError> {
    let kernel = Kernel::new(opts.workers);
    let (in_tx, in_rx) = kernel.create_channel(4, (payload.len() + 64 * 1024).max(1024 * 1024));
    let (out_tx, out_rx) = kernel.create_channel(4, 1024 * 1024);

    // Strip leading `shojs` binary name from `build_node_argv` so WASI guests
    // receive `[entry, ...args]` as standard POSIX/WASI `argv`.
    let wasi_argv = if opts.argv.len() > 1 {
        opts.argv[1..].to_vec()
    } else {
        opts.argv.clone()
    };

    let mut caps = CapTable::new();
    caps.set_max_open_fds(4_096);
    let policy_dirs = opts
        .policy
        .apply_to_caps(&mut caps, wasi_argv, true)
        .map_err(CliError::Config)?;
    caps.set_allow_code_load(true);

    let preopens = build_wasi_preopens(&mut caps, opts.policy, opts.wasi_dirs, policy_dirs)?;

    let h_in = caps
        .insert(in_rx)
        .map_err(|e| CliError::Runtime(e.to_string()))?;
    let h_out = caps
        .insert(out_tx)
        .map_err(|e| CliError::Runtime(e.to_string()))?;
    let broker = SharedServiceBroker::new(HostServiceBroker::new(
        Instant::now(),
        opts.policy.clone(),
        None,
        None,
    ));
    let _broker_guard = BrokerShutdownGuard(Some(broker.clone()));
    let h_svc = caps
        .insert_service(broker, 16 * 1024 * 1024, 16 * 1024 * 1024)
        .map_err(|e| CliError::Runtime(e.to_string()))?;

    let mut boot = Vec::with_capacity(72 + payload.len());
    boot.push(mode);
    boot.extend_from_slice(&(export.len() as u32).to_le_bytes());
    boot.extend_from_slice(export.as_bytes());
    boot.extend_from_slice(&(preopens.len() as u32).to_le_bytes());
    for &(cap, ro, ref guest_path) in &preopens {
        boot.extend_from_slice(&cap.to_le_bytes());
        boot.push(u8::from(ro));
        boot.extend_from_slice(&(guest_path.len() as u32).to_le_bytes());
        boot.extend_from_slice(guest_path.as_bytes());
    }
    boot.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    boot.extend_from_slice(payload);
    boot.extend_from_slice(&h_svc.raw().to_le_bytes());
    in_tx
        .send_blocking(boot)
        .map_err(|e| CliError::Runtime(format!("failed to send WASI boot payload: {e:?}")))?;

    let mut spec = DomainSpec::new(wasi_mod, "wasi_run");
    if let Some(cache) = opts.code_cache {
        spec = spec.with_code_cache(cache);
    }
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    spec.max_dynamic_modules = 512;
    spec.max_dynamic_module_bytes = 64 * 1024 * 1024;
    spec.max_dynamic_code_bytes = 128 * 1024 * 1024;
    spec.max_dynamic_instances = 512;
    spec.max_dynamic_instance_bytes = 256 * 1024 * 1024;
    spec.config = InstanceConfig {
        fuel_budget: opts.fuel,
        osr_fuel_threshold: if opts.no_osr {
            0
        } else {
            InstanceConfig::default().osr_fuel_threshold
        },
        ..InstanceConfig::default()
    };

    let dom = kernel
        .spawn(spec)
        .map_err(|e| CliError::Runtime(e.to_string()))?;
    let reply = out_rx.recv_blocking();
    let outcome = dom.join();
    drop(in_tx);
    drop(_broker_guard);

    if let Err(trap) = outcome.result {
        return Err(CliError::Runtime(format!("error: {trap}")));
    }
    match reply {
        Ok(bytes) if bytes.len() >= 5 => {
            let code = i32::from_le_bytes(bytes[1..5].try_into().unwrap());
            if bytes[0] == 0 {
                Ok((code & 0xff) as u8)
            } else {
                Err(CliError::Guest(
                    String::from_utf8_lossy(&bytes[5..]).into_owned(),
                ))
            }
        }
        Ok(_) => Err(CliError::Runtime("malformed WASI runtime reply".to_owned())),
        Err(_) => Err(CliError::Runtime(
            "WASI runtime exited without reply".to_owned(),
        )),
    }
}

pub(crate) fn serve_wasi_http(
    wasi_mod: Arc<shoken::Module>,
    bind_addr: &str,
    plan: &[u8],
    opts: RunOptions<'_>,
) -> Result<u8, CliError> {
    let parsed: std::net::SocketAddr = bind_addr.parse().map_err(|e| {
        CliError::Config(format!(
            "invalid --serve address `{bind_addr}` (expected IP:PORT): {e}"
        ))
    })?;
    let domain_count = if parsed.port() != 0 && opts.workers > 1 {
        opts.workers
    } else {
        1
    };
    let reuse_port = domain_count > 1;
    let kernel = Kernel::new(opts.workers);

    let mut domains: Vec<shoken::DomainHandle> = Vec::with_capacity(domain_count);
    let mut brokers: Vec<BrokerShutdownGuard> = Vec::with_capacity(domain_count);
    let mut out_rxs = Vec::with_capacity(domain_count);
    let mut in_txs = Vec::with_capacity(domain_count);

    let cleanup_spawned = |domains: Vec<shoken::DomainHandle>,
                           brokers: Vec<BrokerShutdownGuard>| {
        for d in &domains {
            d.cancel();
        }
        for d in domains {
            let _ = d.join();
        }
        drop(brokers);
    };

    for _ in 0..domain_count {
        let (in_tx, in_rx) = kernel.create_channel(4, (plan.len() + 64 * 1024).max(1024 * 1024));
        let (out_tx, out_rx) = kernel.create_channel(4, 1024 * 1024);
        let wasi_argv = if opts.argv.len() > 1 {
            opts.argv[1..].to_vec()
        } else {
            opts.argv.clone()
        };
        let mut caps = CapTable::new();
        caps.set_max_open_fds(4_096);
        let policy_dirs = match opts.policy.apply_to_caps(&mut caps, wasi_argv, true) {
            Ok(d) => d,
            Err(e) => {
                cleanup_spawned(domains, brokers);
                return Err(CliError::Config(e));
            }
        };
        caps.set_allow_code_load(true);

        let preopens =
            match build_wasi_preopens(&mut caps, opts.policy, opts.wasi_dirs, policy_dirs) {
                Ok(p) => p,
                Err(e) => {
                    cleanup_spawned(domains, brokers);
                    return Err(e);
                }
            };

        let h_in = match caps.insert(in_rx) {
            Ok(h) => h,
            Err(e) => {
                cleanup_spawned(domains, brokers);
                return Err(CliError::Runtime(e.to_string()));
            }
        };
        let h_out = match caps.insert(out_tx) {
            Ok(h) => h,
            Err(e) => {
                cleanup_spawned(domains, brokers);
                return Err(CliError::Runtime(e.to_string()));
            }
        };
        let broker = SharedServiceBroker::new(HostServiceBroker::new(
            Instant::now(),
            opts.policy.clone(),
            None,
            None,
        ));
        let broker_guard = BrokerShutdownGuard(Some(broker.clone()));
        let h_svc = match caps.insert_service(broker, 16 * 1024 * 1024, 16 * 1024 * 1024) {
            Ok(h) => h,
            Err(e) => {
                drop(broker_guard);
                cleanup_spawned(domains, brokers);
                return Err(CliError::Runtime(e.to_string()));
            }
        };

        let mut boot = Vec::with_capacity(80 + plan.len());
        boot.push(2u8); // BOOT_MODE_COMPONENT_SERVE
        boot.extend_from_slice(&(bind_addr.len() as u32).to_le_bytes());
        boot.extend_from_slice(bind_addr.as_bytes());
        boot.extend_from_slice(&(preopens.len() as u32).to_le_bytes());
        for &(cap, ro, ref guest_path) in &preopens {
            boot.extend_from_slice(&cap.to_le_bytes());
            boot.push(u8::from(ro));
            boot.extend_from_slice(&(guest_path.len() as u32).to_le_bytes());
            boot.extend_from_slice(guest_path.as_bytes());
        }
        boot.extend_from_slice(&(plan.len() as u32).to_le_bytes());
        boot.extend_from_slice(plan);
        boot.extend_from_slice(&h_svc.raw().to_le_bytes());
        boot.push(u8::from(reuse_port));
        boot.extend_from_slice(&0u32.to_le_bytes()); // unlimited requests

        if let Err(e) = in_tx.send_blocking(boot) {
            drop(broker_guard);
            cleanup_spawned(domains, brokers);
            return Err(CliError::Runtime(format!(
                "failed to send WASI serve payload: {e:?}"
            )));
        }

        let mut spec = DomainSpec::new(Arc::clone(&wasi_mod), "wasi_run");
        if let Some(cache) = opts.code_cache.clone() {
            spec = spec.with_code_cache(cache);
        }
        spec.caps = caps;
        spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
        spec.max_dynamic_modules = 512;
        spec.max_dynamic_module_bytes = 64 * 1024 * 1024;
        spec.max_dynamic_code_bytes = 128 * 1024 * 1024;
        spec.max_dynamic_instances = 512;
        spec.max_dynamic_instance_bytes = 256 * 1024 * 1024;
        spec.config = InstanceConfig {
            fuel_budget: opts.fuel,
            osr_fuel_threshold: if opts.no_osr {
                0
            } else {
                InstanceConfig::default().osr_fuel_threshold
            },
            ..InstanceConfig::default()
        };
        let dom = match kernel.spawn(spec) {
            Ok(d) => d,
            Err(e) => {
                drop(broker_guard);
                cleanup_spawned(domains, brokers);
                return Err(CliError::Runtime(e.to_string()));
            }
        };
        domains.push(dom);
        brokers.push(broker_guard);
        out_rxs.push(out_rx);
        in_txs.push(in_tx);
    }

    // Wait for listener readiness (status == 2) or startup error from each domain.
    let mut announced_port = None;
    for rx in &out_rxs {
        match rx.recv_blocking() {
            Ok(bytes) if bytes.len() >= 5 && bytes[0] == 2 => {
                let port = u16::from_le_bytes([bytes[1], bytes[2]]);
                if announced_port.is_none() {
                    announced_port = Some(port);
                    let host_disp = match parsed.ip() {
                        std::net::IpAddr::V4(v4) => v4.to_string(),
                        std::net::IpAddr::V6(v6) => format!("[{v6}]"),
                    };
                    eprintln!("listening on http://{host_disp}:{port}");
                }
            }
            Ok(bytes) if bytes.len() >= 5 && bytes[0] != 0 => {
                cleanup_spawned(domains, brokers);
                return Err(CliError::Guest(
                    String::from_utf8_lossy(&bytes[5..]).into_owned(),
                ));
            }
            _ => {
                cleanup_spawned(domains, brokers);
                return Err(CliError::Runtime(
                    "WASI HTTP server exited before listening".to_owned(),
                ));
            }
        }
    }

    // Wait for all serving domains to exit (e.g., on SIGINT/cancellation).
    let mut exit_err: Option<CliError> = None;
    for dom in domains {
        let outcome = dom.join();
        if let Err(trap) = outcome.result
            && exit_err.is_none()
        {
            exit_err = Some(CliError::Runtime(format!("error: {trap}")));
        }
    }
    drop(in_txs);
    drop(brokers);
    match exit_err {
        Some(e) => Err(e),
        None => Ok(0),
    }
}

pub(crate) fn run_wasm_bytes(
    bytes: &[u8],
    export: &str,
    fuel: u64,
    workers: usize,
    code_cache: Option<Arc<dyn shoken::CodeCache>>,
) -> Result<(), CliError> {
    let mut engine = Engine::new();
    if let Some(cache) = code_cache {
        engine = engine.with_code_cache(cache);
    }
    let compiled = engine
        .compile_optimized(bytes)
        .map_err(|e| CliError::Runtime(e.to_string()))?;
    let kernel = Kernel::new(workers);
    let mut spec = DomainSpec::new(compiled, export);
    spec.caps.set_allow_log(true);
    spec.log_sink = Some(default_log_sink());
    spec.config = InstanceConfig {
        fuel_budget: fuel,
        ..InstanceConfig::default()
    };

    let outcome = kernel
        .spawn(spec)
        .map_err(|e| CliError::Runtime(e.to_string()))?
        .join();
    match outcome.result {
        Ok(vals) => {
            if !vals.is_empty() {
                write_stdout_line(&format!("{vals:?}"));
            }
            Ok(())
        }
        Err(trap) => Err(CliError::Runtime(format!("error: {trap}"))),
    }
}
