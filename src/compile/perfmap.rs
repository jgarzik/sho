//! Optional Linux `perf` JIT symbol map emitter (`/tmp/perf-<pid>.map`).
//!
//! Enabled via `SHO_DEBUG=perfmap`. Emits one line per JIT/AOT function region
//! so `perf record` / `samply` resolve WebAssembly function names directly.

use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::os::unix::fs::OpenOptionsExt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::binary::{ExportKind, ImportDesc};

use super::{CompiledBacking, CompiledModule};

/// Runtime debug flags parsed once from `SHO_DEBUG` (comma-separated).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct DebugFlags {
    /// Write Linux `perf` JIT symbol map entries to `/tmp/perf-<pid>.map`.
    pub(super) perfmap: bool,
    /// Log background Tier-2 and OSR events to stderr.
    pub(super) tierup: bool,
}

pub(super) fn parse_debug_flags(raw: &str) -> Result<DebugFlags, String> {
    let mut flags = DebugFlags::default();
    for token in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match token {
            "perfmap" => flags.perfmap = true,
            "tierup" => flags.tierup = true,
            other => {
                return Err(format!(
                    "unknown SHO_DEBUG flag {other:?} (expected: perfmap, tierup)"
                ));
            }
        }
    }
    Ok(flags)
}

#[inline]
pub(crate) fn debug_tierup() -> bool {
    debug_flags().tierup
}

fn debug_flags() -> &'static DebugFlags {
    static FLAGS: OnceLock<DebugFlags> = OnceLock::new();
    FLAGS.get_or_init(|| match std::env::var("SHO_DEBUG") {
        Ok(raw) => match parse_debug_flags(&raw) {
            Ok(f) => f,
            Err(msg) => {
                let _ = writeln!(
                    std::io::stderr(),
                    "shoken: ignoring invalid SHO_DEBUG: {msg}"
                );
                DebugFlags::default()
            }
        },
        Err(_) => DebugFlags::default(),
    })
}

struct PerfMapWriter {
    file: File,
    emitted_static_bases: HashSet<usize>,
}

fn perfmap_writer() -> Option<&'static Mutex<PerfMapWriter>> {
    static WRITER: OnceLock<Option<Mutex<PerfMapWriter>>> = OnceLock::new();
    WRITER
        .get_or_init(|| {
            if !debug_flags().perfmap {
                return None;
            }
            let path = format!("/tmp/perf-{}.map", std::process::id());
            let file = OpenOptions::new()
                .create(true)
                .append(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&path)
                .ok()?;
            Some(Mutex::new(PerfMapWriter {
                file,
                emitted_static_bases: HashSet::new(),
            }))
        })
        .as_ref()
}

fn sanitize_perfmap_symbol(sym: &str) -> String {
    sym.chars()
        .map(|c| {
            if c.is_ascii_whitespace() || c.is_control() {
                '_'
            } else {
                c
            }
        })
        .collect()
}

pub(super) fn format_perfmap_line(addr: usize, len: usize, symbol: &str) -> String {
    format!("{addr:x} {len:x} {}\n", sanitize_perfmap_symbol(symbol))
}

fn next_perfmap_mod_seq() -> u64 {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    SEQ.fetch_add(1, Ordering::Relaxed)
}

pub(super) fn emit_perfmap_for_module(module: &CompiledModule) {
    let Some(writer_lock) = perfmap_writer() else {
        return;
    };
    let Ok(mut writer) = writer_lock.lock() else {
        return;
    };
    let is_static = matches!(module.backing(), CompiledBacking::Static(_));
    let base = module.arena().base() as usize;
    if is_static && !writer.emitted_static_bases.insert(base) {
        return;
    }

    let seq = next_perfmap_mod_seq();
    let prefix = if is_static { "sho_aot" } else { "sho_jit" };
    let func_count = module.func_count();
    let code_end = module.arena().end();

    // Build per-function display names: prefer export name, then WASM `"name"`
    // custom section name, then import `mod.name`, else `fn_<idx>`.
    let mut names: HashMap<u32, String> = HashMap::new();
    match module.backing() {
        CompiledBacking::Dynamic(d) => {
            let m = d.validated.module();
            let mut imp_func_idx = 0u32;
            for imp in &m.imports {
                if matches!(imp.desc, ImportDesc::Func(_)) {
                    names.insert(imp_func_idx, format!("imp_{}.{}", imp.module, imp.name));
                    imp_func_idx += 1;
                }
            }
            for (idx, name) in &m.func_names {
                names.insert(*idx, name.clone());
            }
            for exp in &m.exports {
                if exp.kind == ExportKind::Func {
                    names.insert(exp.index, exp.name.clone());
                }
            }
        }
        CompiledBacking::Static(s) => {
            let mut imp_func_idx = 0u32;
            for imp in s.imports {
                if matches!(imp.desc, crate::aot::StaticImportDesc::Func(_)) {
                    names.insert(imp_func_idx, format!("imp_{}.{}", imp.module, imp.name));
                    imp_func_idx += 1;
                }
            }
            for exp in s.exports {
                if exp.kind == ExportKind::Func {
                    names.insert(exp.index, exp.name.to_owned());
                }
            }
        }
    }

    let clif_deltas = module.clif_deltas();
    let mut regions: Vec<(usize, String)> = Vec::with_capacity(func_count * 2);
    for i in 0..func_count {
        let Some(ptr) = module.func_ptr(i) else {
            continue;
        };
        let base_label = match names.get(&(i as u32)) {
            Some(n) => format!("{prefix}#{seq}::{n}"),
            None => format!("{prefix}#{seq}::fn_{i}"),
        };
        let delta = clif_deltas.get(i).copied().unwrap_or(0);
        if delta != 0 {
            let body_addr = ptr.wrapping_offset(delta as isize) as usize;
            regions.push((body_addr, base_label.clone()));
            regions.push((ptr as usize, format!("{base_label}::t1_thunk")));
        } else {
            regions.push((ptr as usize, base_label));
        }
    }
    regions.sort_unstable_by_key(|(addr, _)| *addr);
    for (idx, (start, label)) in regions.iter().enumerate() {
        let end = regions
            .get(idx + 1)
            .map_or(code_end, |(next_addr, _)| *next_addr);
        let len = end.saturating_sub(*start);
        if len == 0 {
            continue;
        }
        let line = format_perfmap_line(*start, len, label);
        let _ = writer.file.write_all(line.as_bytes());
    }
    let _ = writer.file.flush();
}
