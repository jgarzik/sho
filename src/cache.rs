//! Authenticated disk code-cache abstraction and flat binary PIC artifact codec.
//!
//! `shoken` stays free of cryptographic crates per `AGENTS.md`: this module
//! defines the [`CodeCache`] trait, composite [`CodeCacheKey`] (module hash,
//! `AOT_ABI_VERSION`, x86-64 CPU feature mask, compiler build fingerprint,
//! compile config hash, and tier), and a strictly bounds-checked binary codec
//! for Cranelift [`PicCompilation`] artifacts. Embedders (`shojs`) implement
//! [`CodeCache`] with HMAC-SHA256 authentication, atomic writes, and bounded
//! disk eviction.
//!
//! All cache operations fail open: any miss, I/O error, MAC failure, ABI/CPU
//! mismatch, or structural validation failure falls back seamlessly to fresh
//! compilation.

use crate::aot::AOT_ABI_VERSION;
use crate::compile::{CompileConfig, PicCompilation};
use crate::memory::{CodeArena, CodeOffset};
use crate::os_ipc::SharedCodeMemfd;
use crate::trap::{TrapCode, TrapSite};
use crate::verify::{VerifyMetadata, VerifyMode, verify_x64_v3};

const CACHE_MAGIC: [u8; 8] = *b"SHOCACHE";
const CACHE_FORMAT_VERSION: u32 = 2;
/// Bump whenever Cranelift PIC codegen changes incompatibly without altering `AOT_ABI_VERSION`.
const CRANELIFT_CODEGEN_EPOCH: u64 = 1;
/// Cranelift Tier-2 optimizing compiler cache tier tag.
pub const CACHE_TIER_CRANELIFT: u8 = 2;
/// `sho-js` Rank-2 JS-SSA Tier-2 PIC kernel cache tier tag.
pub const CACHE_TIER_JS_SSA: u8 = 4;

const HEADER_BYTES: usize = 8 + 4 + 8 + 8 + 8 + 8 + 32 + 4 + 16; // 96 bytes

/// Composite key identifying a cached native PIC compilation artifact.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CodeCacheKey {
    /// 32-byte cryptographic digest (e.g. SHA-256) of raw input `.wasm` bytes.
    pub wasm_hash: [u8; 32],
    /// Runtime `VmCtx`/`RuntimeHelpers`/`TableView` ABI fingerprint (`AOT_ABI_VERSION`).
    pub abi_version: u64,
    /// Host x86-64 CPU feature bitmask required by the emitted machine code.
    pub cpu_features: u64,
    /// Compiler version and codegen epoch fingerprint.
    pub compiler_fingerprint: u64,
    /// Hash of compile/decode configuration affecting codegen semantics.
    pub config_hash: u64,
    /// Compiler tier (`CACHE_TIER_CRANELIFT`).
    pub tier: u8,
}

impl CodeCacheKey {
    /// Builds a [`CodeCacheKey`] for Cranelift Tier-2 compilation of a module
    /// whose raw `.wasm` digest is `wasm_hash`.
    pub fn for_cranelift(wasm_hash: [u8; 32], config: CompileConfig) -> Self {
        Self {
            wasm_hash,
            abi_version: AOT_ABI_VERSION,
            cpu_features: host_cpu_feature_mask(),
            compiler_fingerprint: compiler_build_fingerprint(),
            config_hash: compile_config_hash(config),
            tier: CACHE_TIER_CRANELIFT,
        }
    }

    /// Builds a [`CodeCacheKey`] for a PIC-eligible `sho-js` Rank-2 JS-SSA
    /// native kernel identified by canonical SSA digest `ssa_hash` and
    /// runtime-layout fingerprint `abi_version`.
    pub fn for_js_ssa(ssa_hash: [u8; 32], abi_version: u64) -> Self {
        Self {
            wasm_hash: ssa_hash,
            abi_version,
            cpu_features: host_cpu_feature_mask(),
            compiler_fingerprint: compiler_build_fingerprint(),
            config_hash: 0,
            tier: CACHE_TIER_JS_SSA,
        }
    }

    /// Serializes all key fields canonically in little-endian order (65 bytes)
    /// for embedder filename derivation and MAC domain separation.
    pub fn to_key_bytes(&self) -> [u8; 65] {
        let mut out = [0u8; 65];
        out[0..32].copy_from_slice(&self.wasm_hash);
        out[32..40].copy_from_slice(&self.abi_version.to_le_bytes());
        out[40..48].copy_from_slice(&self.cpu_features.to_le_bytes());
        out[48..56].copy_from_slice(&self.compiler_fingerprint.to_le_bytes());
        out[56..64].copy_from_slice(&self.config_hash.to_le_bytes());
        out[64] = self.tier;
        out
    }
}

/// Embedder-provided persistent (or in-memory) authenticated cache for native
/// PIC compilation artifacts.
///
/// Implementations must be thread-safe and fail-open: returning `None` on
/// misses, corruption, MAC mismatch, or I/O failures, and silently ignoring
/// best-effort `store` errors.
pub trait CodeCache: Send + Sync {
    /// Computes a 32-byte collision-resistant digest (SHA-256) of raw `.wasm` bytes.
    fn hash_wasm(&self, wasm_bytes: &[u8]) -> [u8; 32];

    /// Loads and authenticates a previously stored artifact for `key`.
    fn load(&self, key: &CodeCacheKey) -> Option<Vec<u8>>;

    /// Authenticates and persists `artifact` under `key` (best-effort, fail-open).
    fn store(&self, key: &CodeCacheKey, artifact: &[u8]);

    /// Optional zero-copy cross-process code-sharing fast path: loads a
    /// kernel-sealed read-only [`SharedCodeMemfd`] (`F_SEAL_WRITE | SHRINK |
    /// GROW | SEAL`) paired with its metadata trailer (produced by
    /// [`split_cached_pic_for_shared_memfd`]). Returns `None` by default so
    /// callers fall back seamlessly to [`Self::load`].
    fn load_shared_memfd(&self, _key: &CodeCacheKey) -> Option<(SharedCodeMemfd, Vec<u8>)> {
        None
    }
}

/// Returns a deterministic bitmask of host x86-64-v3 CPU features relevant to
/// Cranelift codegen.
pub fn host_cpu_feature_mask() -> u64 {
    let mut mask = 0u64;
    if std::is_x86_feature_detected!("sse4.2") {
        mask |= 1 << 0;
    }
    if std::is_x86_feature_detected!("popcnt") {
        mask |= 1 << 1;
    }
    if std::is_x86_feature_detected!("avx") {
        mask |= 1 << 2;
    }
    if std::is_x86_feature_detected!("avx2") {
        mask |= 1 << 3;
    }
    if std::is_x86_feature_detected!("bmi1") {
        mask |= 1 << 4;
    }
    if std::is_x86_feature_detected!("bmi2") {
        mask |= 1 << 5;
    }
    if std::is_x86_feature_detected!("fma") {
        mask |= 1 << 6;
    }
    if std::is_x86_feature_detected!("lzcnt") {
        mask |= 1 << 7;
    }
    if std::is_x86_feature_detected!("f16c") {
        mask |= 1 << 8;
    }
    if std::is_x86_feature_detected!("movbe") {
        mask |= 1 << 9;
    }
    mask
}

const fn fnv_mix_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    h
}

const fn fnv_mix_u64(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(0x0000_0100_0000_01b3)
}

/// Deterministic fingerprint of this `shoken` compiler build and Cranelift epoch.
pub const fn compiler_build_fingerprint() -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = fnv_mix_bytes(h, env!("CARGO_PKG_VERSION").as_bytes());
    h = fnv_mix_bytes(h, b"shoken-cranelift-x86_64-v3-speed");
    h = fnv_mix_u64(h, CRANELIFT_CODEGEN_EPOCH);
    h = fnv_mix_u64(h, AOT_ABI_VERSION);
    h
}

/// Deterministic hash of codegen-affecting [`CompileConfig`] options.
///
/// Resource limits (`max_code_bytes`, `decode.*`) do not alter emitted machine
/// code and are enforced independently on decode/load so domains with different
/// remaining quotas share identical cached artifacts cleanly.
pub const fn compile_config_hash(config: CompileConfig) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = fnv_mix_bytes(h, b"pic-speed-guard8g-fuelmem");
    h = fnv_mix_u64(h, if config.epoch_preemption { 1 } else { 0 });
    h
}

/// Encodes a Cranelift [`PicCompilation`] into a self-describing flat binary
/// artifact suitable for authenticated persistence by a [`CodeCache`].
///
/// Returns `None` if any table length overflows `u32` (caller skips caching).
pub(crate) fn encode_cached_pic(key: &CodeCacheKey, pic: &PicCompilation) -> Option<Vec<u8>> {
    // Cranelift PIC artifacts have no T1 EH or GC stack maps.
    if !pic.try_tables.is_empty()
        || !pic.try_spans.is_empty()
        || !pic.catch_clauses.is_empty()
        || !pic.stack_maps.is_empty()
        || !pic.stack_map_offsets.is_empty()
    {
        return None;
    }
    let code_len = u32::try_from(pic.code.len()).ok()?;
    let func_len = u32::try_from(pic.func_offsets.len()).ok()?;
    let delta_len = u32::try_from(pic.clif_deltas.len()).ok()?;
    let traps_len = u32::try_from(pic.traps.len()).ok()?;
    if func_len != delta_len {
        return None;
    }

    let total_bytes = HEADER_BYTES
        .checked_add(pic.code.len())?
        .checked_add(pic.func_offsets.len().checked_mul(4)?)?
        .checked_add(pic.clif_deltas.len().checked_mul(4)?)?
        .checked_add(pic.traps.len().checked_mul(5)?)?;

    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&CACHE_MAGIC);
    out.extend_from_slice(&CACHE_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&key.abi_version.to_le_bytes());
    out.extend_from_slice(&key.cpu_features.to_le_bytes());
    out.extend_from_slice(&key.compiler_fingerprint.to_le_bytes());
    out.extend_from_slice(&key.config_hash.to_le_bytes());
    out.extend_from_slice(&key.wasm_hash);
    out.push(key.tier);
    out.push(u8::from(pic.fuel_in_r13));
    out.push(u8::from(pic.epoch_preemption));
    out.push(0u8);
    out.extend_from_slice(&code_len.to_le_bytes());
    out.extend_from_slice(&func_len.to_le_bytes());
    out.extend_from_slice(&delta_len.to_le_bytes());
    out.extend_from_slice(&traps_len.to_le_bytes());
    debug_assert_eq!(out.len(), HEADER_BYTES);

    out.extend_from_slice(&pic.code);
    for off in &pic.func_offsets {
        let off_u32 = u32::try_from(off.0).ok()?;
        out.extend_from_slice(&off_u32.to_le_bytes());
    }
    for &delta in &pic.clif_deltas {
        out.extend_from_slice(&delta.to_le_bytes());
    }
    for trap in &pic.traps {
        out.extend_from_slice(&trap.pc_off.to_le_bytes());
        out.push(trap.trap_code);
    }
    debug_assert_eq!(out.len(), total_bytes);
    Some(out)
}

/// Decodes and structurally validates a cached [`PicCompilation`] against
/// `expected_key`, `expected_funcs`, and `max_code_bytes`.
///
/// Returns `None` (fail-open) on any header mismatch, truncation, trailing
/// bytes, out-of-bounds offset/delta/trap, or unsorted trap table.
pub(crate) fn decode_cached_pic(
    bytes: &[u8],
    expected_key: &CodeCacheKey,
    expected_funcs: usize,
    num_imported: usize,
    max_code_bytes: usize,
) -> Option<PicCompilation> {
    if bytes.len() < HEADER_BYTES {
        return None;
    }
    if bytes[0..8] != CACHE_MAGIC {
        return None;
    }
    let read_u32 =
        |off: usize| -> u32 { u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) };
    let read_u64 =
        |off: usize| -> u64 { u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()) };

    if read_u32(8) != CACHE_FORMAT_VERSION {
        return None;
    }
    if read_u64(12) != expected_key.abi_version
        || read_u64(20) != expected_key.cpu_features
        || read_u64(28) != expected_key.compiler_fingerprint
        || read_u64(36) != expected_key.config_hash
    {
        return None;
    }
    if bytes[44..76] != expected_key.wasm_hash {
        return None;
    }
    let tier = bytes[76];
    let fuel_in_r13_byte = bytes[77];
    let epoch_preemption_byte = bytes[78];
    let pad = bytes[79];
    if tier != expected_key.tier || fuel_in_r13_byte > 1 || epoch_preemption_byte > 1 || pad != 0 {
        return None;
    }
    // Cranelift frames never save VMCTX at `[rbp - 8]` or pin fuel in `r13`;
    // accepting `fuel_in_r13 = true` would corrupt frame walking on exceptions.
    if tier == CACHE_TIER_CRANELIFT && fuel_in_r13_byte != 0 {
        return None;
    }
    let fuel_in_r13 = fuel_in_r13_byte != 0;
    let epoch_preemption = epoch_preemption_byte != 0;

    let code_len = read_u32(80) as usize;
    let func_len = read_u32(84) as usize;
    let delta_len = read_u32(88) as usize;
    let traps_len = read_u32(92) as usize;

    if code_len == 0
        || code_len > max_code_bytes
        || func_len != expected_funcs
        || delta_len != expected_funcs
        || num_imported > expected_funcs
    {
        return None;
    }
    let expected_total = HEADER_BYTES
        .checked_add(code_len)?
        .checked_add(func_len.checked_mul(4)?)?
        .checked_add(delta_len.checked_mul(4)?)?
        .checked_add(traps_len.checked_mul(5)?)?;
    if bytes.len() != expected_total {
        return None;
    }

    let mut pos = HEADER_BYTES;
    let code = bytes[pos..pos + code_len].to_vec();
    pos += code_len;

    let mut func_offsets = Vec::with_capacity(func_len);
    for _ in 0..func_len {
        let off = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if off >= code_len {
            return None;
        }
        func_offsets.push(CodeOffset(off));
    }

    let mut clif_deltas = Vec::with_capacity(delta_len);
    for (idx, &off) in func_offsets.iter().enumerate() {
        let delta = i32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
        pos += 4;
        if idx < num_imported && delta != 0 {
            return None;
        }
        if delta != 0 {
            let target = (off.0 as i64).checked_add(i64::from(delta))?;
            if target < 0 || (target as usize) >= code_len {
                return None;
            }
        }
        clif_deltas.push(delta);
    }

    let mut traps = Vec::with_capacity(traps_len);
    let mut prev_pc: Option<u32> = None;
    for _ in 0..traps_len {
        let pc_off = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
        let trap_code = bytes[pos + 4];
        pos += 5;
        if (pc_off as usize) >= code_len {
            return None;
        }
        if TrapCode::from_u64(u64::from(trap_code)) == TrapCode::None {
            return None;
        }
        if prev_pc.is_some_and(|p| pc_off <= p) {
            return None;
        }
        prev_pc = Some(pc_off);
        traps.push(TrapSite::new(pc_off, trap_code));
    }
    debug_assert_eq!(pos, bytes.len());

    let pic = PicCompilation {
        code,
        func_offsets,
        clif_deltas,
        traps,
        fuel_in_r13,
        epoch_preemption,
        try_tables: Vec::new(),
        try_spans: Vec::new(),
        catch_clauses: Vec::new(),
        stack_maps: Vec::new(),
        stack_map_offsets: Vec::new(),
        osr_sites: Vec::new(),
    };
    pic.verify(num_imported).ok()?;
    Some(pic)
}

/// Splits an authenticated `SHOCACHE` Cranelift PIC artifact into a sealed
/// read-only [`SharedCodeMemfd`] containing the raw machine code and a compact
/// metadata trailer (`header + func_offsets + clif_deltas + traps`, omitting
/// the code bytes) suitable for zero-copy cross-process sharing over
/// `SCM_RIGHTS`.
///
/// Returns `None` if `artifact` is malformed or `memfd` creation fails.
pub fn split_cached_pic_for_shared_memfd(artifact: &[u8]) -> Option<(SharedCodeMemfd, Vec<u8>)> {
    if artifact.len() < HEADER_BYTES || artifact[0..8] != CACHE_MAGIC {
        return None;
    }
    let read_u32 =
        |off: usize| -> u32 { u32::from_le_bytes(artifact[off..off + 4].try_into().unwrap()) };
    if read_u32(8) != CACHE_FORMAT_VERSION {
        return None;
    }
    let code_len = read_u32(80) as usize;
    let func_len = read_u32(84) as usize;
    let delta_len = read_u32(88) as usize;
    let traps_len = read_u32(92) as usize;
    if code_len == 0 || func_len != delta_len {
        return None;
    }
    let tables_len = func_len
        .checked_mul(4)?
        .checked_add(delta_len.checked_mul(4)?)?
        .checked_add(traps_len.checked_mul(5)?)?;
    let expected_total = HEADER_BYTES
        .checked_add(code_len)?
        .checked_add(tables_len)?;
    if artifact.len() != expected_total {
        return None;
    }
    let code = &artifact[HEADER_BYTES..HEADER_BYTES + code_len];
    let memfd = SharedCodeMemfd::from_code("sho-pic-code", code).ok()?;
    let mut meta = Vec::with_capacity(HEADER_BYTES + tables_len);
    meta.extend_from_slice(&artifact[..HEADER_BYTES]);
    meta.extend_from_slice(&artifact[HEADER_BYTES + code_len..]);
    Some((memfd, meta))
}

/// Validated metadata decoded alongside a [`SharedCodeMemfd`] without copying
/// the executable machine-code pages.
pub(crate) struct DecodedSharedPic {
    pub arena: CodeArena,
    pub func_offsets: Vec<CodeOffset>,
    pub clif_deltas: Vec<i32>,
    pub traps: Vec<TrapSite>,
    pub fuel_in_r13: bool,
    pub epoch_preemption: bool,
}

/// Maps `memfd` as shared `PROT_READ | PROT_EXEC`, validates `meta` against
/// `expected_key`, and runs [`verify_x64_v3`] fail-closed directly over the
/// immutable sealed RX pages (immune to TOCTOU because `F_SEAL_WRITE` is
/// verified before mapping).
pub(crate) fn decode_and_verify_shared_pic_memfd(
    memfd: &SharedCodeMemfd,
    meta: &[u8],
    expected_key: &CodeCacheKey,
    expected_funcs: usize,
    num_imported: usize,
    max_code_bytes: usize,
) -> Option<DecodedSharedPic> {
    if meta.len() < HEADER_BYTES || meta[0..8] != CACHE_MAGIC {
        return None;
    }
    let read_u32 =
        |off: usize| -> u32 { u32::from_le_bytes(meta[off..off + 4].try_into().unwrap()) };
    let read_u64 =
        |off: usize| -> u64 { u64::from_le_bytes(meta[off..off + 8].try_into().unwrap()) };

    if read_u32(8) != CACHE_FORMAT_VERSION {
        return None;
    }
    if read_u64(12) != expected_key.abi_version
        || read_u64(20) != expected_key.cpu_features
        || read_u64(28) != expected_key.compiler_fingerprint
        || read_u64(36) != expected_key.config_hash
    {
        return None;
    }
    if meta[44..76] != expected_key.wasm_hash {
        return None;
    }
    let tier = meta[76];
    let fuel_in_r13_byte = meta[77];
    let epoch_preemption_byte = meta[78];
    let pad = meta[79];
    if tier != expected_key.tier || fuel_in_r13_byte > 1 || epoch_preemption_byte > 1 || pad != 0 {
        return None;
    }
    if tier == CACHE_TIER_CRANELIFT && fuel_in_r13_byte != 0 {
        return None;
    }
    let fuel_in_r13 = fuel_in_r13_byte != 0;
    let epoch_preemption = epoch_preemption_byte != 0;

    let code_len = read_u32(80) as usize;
    let func_len = read_u32(84) as usize;
    let delta_len = read_u32(88) as usize;
    let traps_len = read_u32(92) as usize;
    if code_len == 0
        || code_len != memfd.code_len()
        || code_len > max_code_bytes
        || func_len != expected_funcs
        || delta_len != expected_funcs
        || num_imported > expected_funcs
    {
        return None;
    }
    let expected_meta_len = HEADER_BYTES
        .checked_add(func_len.checked_mul(4)?)?
        .checked_add(delta_len.checked_mul(4)?)?
        .checked_add(traps_len.checked_mul(5)?)?;
    if meta.len() != expected_meta_len {
        return None;
    }

    let mut pos = HEADER_BYTES;
    let mut func_offsets = Vec::with_capacity(func_len);
    for _ in 0..func_len {
        let off = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if off >= code_len {
            return None;
        }
        func_offsets.push(CodeOffset(off));
    }

    let mut clif_deltas = Vec::with_capacity(delta_len);
    for (idx, &off) in func_offsets.iter().enumerate() {
        let delta = i32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap());
        pos += 4;
        if idx < num_imported && delta != 0 {
            return None;
        }
        if delta != 0 {
            let target = (off.0 as i64).checked_add(i64::from(delta))?;
            if target < 0 || (target as usize) >= code_len {
                return None;
            }
        }
        clif_deltas.push(delta);
    }

    let mut traps = Vec::with_capacity(traps_len);
    let mut prev_pc: Option<u32> = None;
    for _ in 0..traps_len {
        let pc_off = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap());
        let trap_code = meta[pos + 4];
        pos += 5;
        if (pc_off as usize) >= code_len {
            return None;
        }
        if TrapCode::from_u64(u64::from(trap_code)) == TrapCode::None {
            return None;
        }
        if prev_pc.is_some_and(|p| pc_off <= p) {
            return None;
        }
        prev_pc = Some(pc_off);
        traps.push(TrapSite::new(pc_off, trap_code));
    }
    debug_assert_eq!(pos, meta.len());

    // Map `MAP_SHARED` `PROT_READ | PROT_EXEC` (re-verifies all 4 seals & size)
    // and run structural x86-64-v3 verification directly on the sealed pages.
    let arena = memfd.to_code_arena().ok()?;
    let mut entries = Vec::with_capacity(func_offsets.len() * 2);
    for (i, off) in func_offsets.iter().enumerate() {
        entries.push(off.0);
        if let Some(&delta) = clif_deltas.get(i)
            && delta != 0
        {
            entries.push(((off.0 as i64) + i64::from(delta)) as usize);
        }
    }
    let trap_pcs: Vec<u32> = traps.iter().map(|t| t.pc_off).collect();
    let verify_meta = VerifyMetadata {
        mode: VerifyMode::Universal,
        entry_offsets: &entries,
        trap_pcs: &trap_pcs,
        stack_map_pcs: &[],
        handler_pcs: &[],
        trusted_trampoline_end: 0,
    };
    verify_x64_v3(arena.as_bytes(), &verify_meta).ok()?;

    Some(DecodedSharedPic {
        arena,
        func_offsets,
        clif_deltas,
        traps,
        fuel_in_r13,
        epoch_preemption,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::{Engine, Imports, Instance, InstanceConfig, Val};

    struct MemCodeCache {
        map: Mutex<HashMap<[u8; 65], Vec<u8>>>,
        hits: AtomicUsize,
        stores: AtomicUsize,
    }

    impl MemCodeCache {
        fn new() -> Self {
            Self {
                map: Mutex::new(HashMap::new()),
                hits: AtomicUsize::new(0),
                stores: AtomicUsize::new(0),
            }
        }
    }

    impl CodeCache for MemCodeCache {
        fn hash_wasm(&self, wasm_bytes: &[u8]) -> [u8; 32] {
            // Simple deterministic 256-bit test hash (production shojs uses SHA-256).
            let mut out = [0u8; 32];
            for (lane, chunk) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let mut h = 0xcbf2_9ce4_8422_2325u64 ^ ((lane as u64).wrapping_mul(0x9e37_79b9));
                h = fnv_mix_bytes(h, wasm_bytes);
                chunk.copy_from_slice(&h.to_le_bytes());
            }
            out
        }

        fn load(&self, key: &CodeCacheKey) -> Option<Vec<u8>> {
            let guard = self.map.lock().unwrap();
            let got = guard.get(&key.to_key_bytes()).cloned();
            if got.is_some() {
                self.hits.fetch_add(1, Ordering::Relaxed);
            }
            got
        }

        fn store(&self, key: &CodeCacheKey, artifact: &[u8]) {
            self.map
                .lock()
                .unwrap()
                .insert(key.to_key_bytes(), artifact.to_vec());
            self.stores.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn cached_pic_codec_roundtrips_and_rejects_corruption() {
        let key = CodeCacheKey::for_cranelift([0x5a; 32], CompileConfig::default());
        let pic = PicCompilation {
            code: vec![0x90, 0x90, 0xc3, 0x0f, 0x0b, 0xc3],
            func_offsets: vec![CodeOffset(0), CodeOffset(5)],
            clif_deltas: vec![0, -2],
            traps: vec![TrapSite::new(3, 1)],
            fuel_in_r13: false,
            epoch_preemption: false,
            try_tables: Vec::new(),
            try_spans: Vec::new(),
            catch_clauses: Vec::new(),
            stack_maps: Vec::new(),
            stack_map_offsets: Vec::new(),
            osr_sites: Vec::new(),
        };
        let encoded = encode_cached_pic(&key, &pic).expect("encode");
        let decoded = decode_cached_pic(&encoded, &key, 2, 1, 1024).expect("decode");
        assert_eq!(decoded.code, pic.code);
        assert_eq!(decoded.func_offsets, pic.func_offsets);
        assert_eq!(decoded.clif_deltas, pic.clif_deltas);
        assert_eq!(decoded.traps.len(), 1);
        assert_eq!(decoded.traps[0].pc_off, 3);

        // Wrong ABI version must fail open.
        let mut wrong_abi = key.clone();
        wrong_abi.abi_version ^= 1;
        assert!(decode_cached_pic(&encoded, &wrong_abi, 2, 1, 1024).is_none());

        // Wrong CPU mask must fail open.
        let mut wrong_cpu = key.clone();
        wrong_cpu.cpu_features ^= 1;
        assert!(decode_cached_pic(&encoded, &wrong_cpu, 2, 1, 1024).is_none());

        // Wrong func count or max_code_bytes must fail open.
        assert!(decode_cached_pic(&encoded, &key, 3, 1, 1024).is_none());
        assert!(decode_cached_pic(&encoded, &key, 2, 1, 4).is_none());

        // Trailing garbage or truncation must fail open.
        let mut extra = encoded.clone();
        extra.push(0);
        assert!(decode_cached_pic(&extra, &key, 2, 1, 1024).is_none());
        assert!(decode_cached_pic(&encoded[..encoded.len() - 1], &key, 2, 1, 1024).is_none());

        // Out-of-bounds func_offset must fail open.
        let mut bad_off = encoded.clone();
        let off_pos = HEADER_BYTES + pic.code.len();
        bad_off[off_pos..off_pos + 4].copy_from_slice(&999u32.to_le_bytes());
        assert!(decode_cached_pic(&bad_off, &key, 2, 1, 1024).is_none());

        // Cranelift tier with `fuel_in_r13 = true` must fail open.
        let mut bad_fuel = encoded.clone();
        bad_fuel[77] = 1;
        assert!(decode_cached_pic(&bad_fuel, &key, 2, 1, 1024).is_none());

        // TrapCode::None (0 or > max) must fail open.
        let mut bad_trap = encoded.clone();
        let trap_code_pos = bad_trap.len() - 1;
        bad_trap[trap_code_pos] = 0;
        assert!(decode_cached_pic(&bad_trap, &key, 2, 1, 1024).is_none());
        bad_trap[trap_code_pos] = 255;
        assert!(decode_cached_pic(&bad_trap, &key, 2, 1, 1024).is_none());

        // Non-zero clif_delta on an imported function slot must fail open.
        let mut bad_imp_delta = encoded.clone();
        let delta0_pos = HEADER_BYTES + pic.code.len() + 2 * 4;
        bad_imp_delta[delta0_pos..delta0_pos + 4].copy_from_slice(&1i32.to_le_bytes());
        assert!(decode_cached_pic(&bad_imp_delta, &key, 2, 1, 1024).is_none());

        // Duplicate trap pc_off must fail open.
        let dup_pic = PicCompilation {
            code: pic.code.clone(),
            func_offsets: pic.func_offsets.clone(),
            clif_deltas: pic.clif_deltas.clone(),
            traps: vec![TrapSite::new(3, 1), TrapSite::new(3, 1)],
            ..pic
        };
        let dup_encoded = encode_cached_pic(&key, &dup_pic).expect("encode dup");
        assert!(decode_cached_pic(&dup_encoded, &key, 2, 1, 1024).is_none());

        // Cached artifact containing a forbidden `syscall` (0F 05) must fail open.
        let bad_code_pic = PicCompilation {
            code: vec![0x0f, 0x05, 0xc3, 0x0f, 0x0b, 0xc3],
            traps: vec![TrapSite::new(3, 1)],
            ..dup_pic
        };
        let bad_code_encoded = encode_cached_pic(&key, &bad_code_pic).expect("encode bad");
        assert!(decode_cached_pic(&bad_code_encoded, &key, 2, 1, 1024).is_none());
    }

    #[test]
    fn engine_compile_optimized_uses_code_cache_and_executes() {
        let wasm: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
            0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, // (i32, i32) -> i32
            0x03, 0x02, 0x01, 0x00, // func 0
            0x07, 0x07, 0x01, 0x03, b'a', b'd', b'd', 0x00, 0x00, // export "add"
            0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b,
        ];
        let cache = Arc::new(MemCodeCache::new());
        let engine = Engine::new().with_code_cache(cache.clone());

        // First compile misses cache and stores artifact.
        let m1 = engine.compile_optimized(wasm).expect("compile 1");
        assert_eq!(cache.stores.load(Ordering::Relaxed), 1);
        assert_eq!(cache.hits.load(Ordering::Relaxed), 0);

        // Second compile hits cache and skips Cranelift compilation.
        let m2 = engine.compile_optimized(wasm).expect("compile 2");
        assert_eq!(cache.stores.load(Ordering::Relaxed), 1);
        assert_eq!(cache.hits.load(Ordering::Relaxed), 1);

        for m in [m1, m2] {
            let mut inst =
                Instance::instantiate(m, &Imports::new(), InstanceConfig::default()).unwrap();
            assert_eq!(
                inst.call("add", &[Val::I32(19), Val::I32(23)]),
                Ok(vec![Val::I32(42)])
            );
        }
    }

    #[test]
    fn shared_memfd_code_cache_roundtrip_and_tampered_code_rejection() {
        struct SharedMemfdCodeCache {
            inner: MemCodeCache,
            shared_hits: AtomicUsize,
            corrupt_syscall: bool,
        }

        impl CodeCache for SharedMemfdCodeCache {
            fn hash_wasm(&self, wasm_bytes: &[u8]) -> [u8; 32] {
                self.inner.hash_wasm(wasm_bytes)
            }

            fn load(&self, key: &CodeCacheKey) -> Option<Vec<u8>> {
                self.inner.load(key)
            }

            fn store(&self, key: &CodeCacheKey, artifact: &[u8]) {
                self.inner.store(key, artifact);
            }

            fn load_shared_memfd(&self, key: &CodeCacheKey) -> Option<(SharedCodeMemfd, Vec<u8>)> {
                let raw = self
                    .inner
                    .map
                    .lock()
                    .unwrap()
                    .get(&key.to_key_bytes())
                    .cloned()?;
                let (memfd, meta) = split_cached_pic_for_shared_memfd(&raw)?;
                if self.corrupt_syscall {
                    // Replace code bytes with a forbidden `syscall` (`0f 05`) of identical length.
                    let mut bad = vec![0x90u8; memfd.code_len()];
                    bad[0] = 0x0f;
                    bad[1] = 0x05;
                    let bad_memfd = SharedCodeMemfd::from_code("bad-code", &bad).ok()?;
                    return Some((bad_memfd, meta));
                }
                self.shared_hits.fetch_add(1, Ordering::Relaxed);
                Some((memfd, meta))
            }
        }

        let wasm: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x07, 0x01, 0x60, 0x02, 0x7f,
            0x7f, 0x01, 0x7f, 0x03, 0x02, 0x01, 0x00, 0x07, 0x07, 0x01, 0x03, b'a', b'd', b'd',
            0x00, 0x00, 0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b,
        ];
        let cache = Arc::new(SharedMemfdCodeCache {
            inner: MemCodeCache::new(),
            shared_hits: AtomicUsize::new(0),
            corrupt_syscall: false,
        });
        let engine = Engine::new().with_code_cache(cache.clone());

        let m1 = engine.compile_optimized(wasm).expect("compile 1");
        assert_eq!(cache.inner.stores.load(Ordering::Relaxed), 1);
        assert_eq!(cache.shared_hits.load(Ordering::Relaxed), 0);

        // Second compile hits `load_shared_memfd` (never falls back to `load`).
        let m2 = engine.compile_optimized(wasm).expect("compile 2");
        assert_eq!(cache.shared_hits.load(Ordering::Relaxed), 1);
        assert_eq!(cache.inner.hits.load(Ordering::Relaxed), 0);

        for m in [m1, m2] {
            let mut inst =
                Instance::instantiate(m, &Imports::new(), InstanceConfig::default()).unwrap();
            assert_eq!(
                inst.call("add", &[Val::I32(100), Val::I32(23)]),
                Ok(vec![Val::I32(123)])
            );
        }

        // Tampered SharedCodeMemfd containing `syscall` MUST be rejected by
        // `decode_and_verify_shared_pic_memfd` and fail open cleanly.
        let key = CodeCacheKey::for_cranelift(cache.hash_wasm(wasm), CompileConfig::default());
        let raw = cache
            .inner
            .map
            .lock()
            .unwrap()
            .get(&key.to_key_bytes())
            .cloned()
            .unwrap();
        let (good_memfd, meta) = split_cached_pic_for_shared_memfd(&raw).unwrap();
        let mut bad_bytes = vec![0x90u8; good_memfd.code_len()];
        bad_bytes[0] = 0x0f;
        bad_bytes[1] = 0x05;
        let bad_memfd = SharedCodeMemfd::from_code("bad", &bad_bytes).unwrap();
        assert!(
            decode_and_verify_shared_pic_memfd(&bad_memfd, &meta, &key, 1, 0, 1024 * 1024)
                .is_none(),
            "SharedCodeMemfd with forbidden syscall must fail verification"
        );
    }
}
