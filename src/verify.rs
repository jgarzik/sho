//! Structural x86-64-v3 native-code verifier for `shoken` WebAssembly artifacts.
//!
//! Performs a fail-closed, CFG-driven reachability pass over emitted machine
//! code BEFORE `CodeArena::publish` (`mprotect(RX)`), static AOT ELF emission,
//! or cached PIC / shared `memfd` loading.
//!
//! Verification enforces two nested levels:
//! - **Level 1 (`VerifyMode::Universal`)** — applied to all `shoken` WASM code
//!   (T1 baseline JIT, Cranelift T2/OSR, cached PIC, and build-time AOT):
//!   1. Strict x86-64-v3 decoding (`1..=15` bytes per instruction, no EVEX/XOP,
//!      no segment overrides, no truncated or unknown encodings).
//!   2. Strict opcode allowlist rejecting `syscall`, `sysenter`, `sysexit`,
//!      `sysret`, `int`/`int3`/`into`/`int1`, `hlt`, `cli`/`sti`, `in`/`out`,
//!      `rdmsr`/`wrmsr`, `rdtsc`/`rdpmc`, `lgdt`/`lidt`/`lldt`/`ltr`,
//!      `mov cr*/dr*`, far `jmp`/`call`/`retf`/`iret`, non-PIC `moffs`, and
//!      RIP-relative memory writes.
//!   3. Zero overlapping instructions across all reachable paths (defeating
//!      variable-length gadget smuggling).
//!   4. Intra-arena control-flow integrity: every direct `jmp`/`jcc`/`call`
//!      and recognized `br_table` jump-table entry targets a verified
//!      instruction boundary inside `[0..code.len())`, and indirect `jmp`/`call`
//!      never uses RIP-relative or absolute-disp32 memory operands.
//!   5. Metadata alignment: every `entry_offset`, `trap_pc`, `stack_map_pc`,
//!      and `handler_pc` lands strictly on a verified instruction start.
//! - **Level 2 (`VerifyMode::T1Strict`)** — additionally applied to T1 baseline
//!   JIT functions outside shared module trampolines/import stubs:
//!   1. Pinned SFI registers `rbx` (`VmCtx`) and `r12` (`mem0_base`) are never
//!      modified by ALU/immediate/arbitrary moves — only by `mov r64, [base+disp]`
//!      frame restores (`[rbp - 8]` / `[rbp - 16]`) or `VmCtx`/table reloads.
//!   2. Memory writes only target `rbp`/`rsp` (frame), `r12` (8 GiB `mem0` slab),
//!      `rbx` (`VmCtx`), or a register proven derived from `rbx`/`r12` within the
//!      current basic block.

use std::fmt;

/// Verification strictness level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyMode {
    /// Universal Level 1 x86-64-v3 structural, opcode-allowlist, and CFI checks.
    Universal,
    /// Level 1 plus Level 2 T1 pinned-register (`rbx`/`r12`) and SFI write checks.
    T1Strict,
}

/// Structural verification failure returned fail-closed before executable publication.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyError {
    EmptyCode,
    InvalidInstruction {
        offset: usize,
        reason: &'static str,
    },
    ForbiddenOpcode {
        offset: usize,
        mnemonic: &'static str,
    },
    ForbiddenPrefix {
        offset: usize,
        prefix: u8,
    },
    ForbiddenRipRelativeWrite {
        offset: usize,
    },
    OverlappingInstruction {
        offset: usize,
    },
    BranchOutOfBounds {
        offset: usize,
        target: i64,
    },
    InvalidJumpTable {
        offset: usize,
        reason: &'static str,
    },
    ForbiddenIndirectControl {
        offset: usize,
        reason: &'static str,
    },
    SfiPinnedRegViolation {
        offset: usize,
        reg: u8,
    },
    SfiUnverifiedWrite {
        offset: usize,
        base_reg: u8,
    },
    MetadataOutOfBounds {
        kind: &'static str,
        offset: usize,
    },
    MetadataMisaligned {
        kind: &'static str,
        offset: usize,
    },
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::EmptyCode => write!(f, "empty native code buffer"),
            Self::InvalidInstruction { offset, reason } => {
                write!(f, "invalid x86-64-v3 instruction at +{offset:#x}: {reason}")
            }
            Self::ForbiddenOpcode { offset, mnemonic } => {
                write!(f, "forbidden x86-64 opcode `{mnemonic}` at +{offset:#x}")
            }
            Self::ForbiddenPrefix { offset, prefix } => {
                write!(f, "forbidden x86-64 prefix {prefix:#04x} at +{offset:#x}")
            }
            Self::ForbiddenRipRelativeWrite { offset } => {
                write!(f, "forbidden RIP-relative memory write at +{offset:#x}")
            }
            Self::OverlappingInstruction { offset } => {
                write!(f, "overlapping instruction boundary at +{offset:#x}")
            }
            Self::BranchOutOfBounds { offset, target } => {
                write!(
                    f,
                    "branch at +{offset:#x} targets out-of-bounds {target:#x}"
                )
            }
            Self::InvalidJumpTable { offset, reason } => {
                write!(f, "invalid jump table at +{offset:#x}: {reason}")
            }
            Self::ForbiddenIndirectControl { offset, reason } => {
                write!(f, "forbidden indirect control at +{offset:#x}: {reason}")
            }
            Self::SfiPinnedRegViolation { offset, reg } => {
                write!(f, "SFI pinned register r{reg} clobbered at +{offset:#x}")
            }
            Self::SfiUnverifiedWrite { offset, base_reg } => {
                write!(
                    f,
                    "SFI unverified memory write through r{base_reg} at +{offset:#x}"
                )
            }
            Self::MetadataOutOfBounds { kind, offset } => {
                write!(f, "{kind} offset +{offset:#x} out of code bounds")
            }
            Self::MetadataMisaligned { kind, offset } => {
                write!(
                    f,
                    "{kind} offset +{offset:#x} does not land on a verified instruction"
                )
            }
        }
    }
}

impl std::error::Error for VerifyError {}

/// Entry points and PC metadata to verify against a compiled code buffer.
pub struct VerifyMetadata<'a> {
    pub mode: VerifyMode,
    pub entry_offsets: &'a [usize],
    pub trap_pcs: &'a [u32],
    pub stack_map_pcs: &'a [u32],
    pub handler_pcs: &'a [u32],
    /// Prefix `[0..trusted_trampoline_end)` containing module-wide trampolines
    /// and import stubs where T1 pinned-register switching is permitted.
    pub trusted_trampoline_end: usize,
}

/// Summary statistics from a successful verification pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VerifyStats {
    pub verified_instructions: usize,
    pub verified_code_bytes: usize,
    pub verified_jump_tables: usize,
}

const REG_RSP: u8 = 4;
const REG_RBP: u8 = 5;
const REG_RBX: u8 = 3;
const REG_R12: u8 = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MemAccess {
    None,
    /// `[rip + disp32]` with resolved absolute offset relative to code start.
    RipRel {
        target: i64,
        is_write: bool,
    },
    /// Absolute `[disp32]` (SIB base=5, mod=0, index=4) — non-PIC.
    AbsDisp32 {
        is_write: bool,
    },
    /// Register-based `[base + index*scale + disp]`.
    Reg {
        base: u8,
        index: Option<u8>,
        scale: u8,
        disp: i32,
        is_write: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlowKind {
    Fallthrough,
    DirectJump(i64),
    CondJump(i64),
    DirectCall(i64),
    IndirectCall,
    IndirectJump { reg: Option<u8> },
    Return,
    Trap,
}

#[derive(Clone, Copy, Debug)]
struct DecodedInst {
    len: usize,
    flow: FlowKind,
    mem: MemAccess,
    /// Destination GPR written by this instruction (if single GPR dest).
    dst_gpr: Option<u8>,
    /// True if instruction is `lea r64, [rip + disp32]`.
    is_lea_rip: bool,
    /// True if instruction is `mov r64, [mem]` (`0x8B` with REX.W).
    is_mov64_load: bool,
    /// True if instruction is `mov r64, r64` (`0x89`/`0x8B` with REX.W, mod=3).
    mov64_src_gpr: Option<u8>,
    /// True if instruction is `movsxd dst, dword [base + idx*4]`.
    is_movsxd_scaled4: bool,
    /// True if instruction is `add r64, r64` (`0x01`/`0x03` with REX.W, mod=3).
    add64_regs: Option<(u8, u8)>,
    /// True if instruction is `lea dst, [base + ...]`.
    is_lea_reg: bool,
    /// True if instruction is `mov r32/r64, imm` or `cmp r32/r64, imm` (for jump-table bound).
    imm_hint: Option<(bool, u32)>,
    /// True if instruction is `cmovcc` (`0F 40..4F`).
    is_cmov: bool,
    /// Bitmask of GPRs clobbered by implicit or multi-dest ops (e.g. `rax`/`rdx` in mul/div).
    extra_written_gprs: u16,
}

impl DecodedInst {
    const fn simple(len: usize, flow: FlowKind) -> Self {
        Self {
            len,
            flow,
            mem: MemAccess::None,
            dst_gpr: None,
            is_lea_rip: false,
            is_mov64_load: false,
            mov64_src_gpr: None,
            is_movsxd_scaled4: false,
            add64_regs: None,
            is_lea_reg: false,
            imm_hint: None,
            is_cmov: false,
            extra_written_gprs: 0,
        }
    }
}

/// Verifies `code` against x86-64-v3 structural, opcode, CFI, and (in
/// `T1Strict` mode) pinned-register SFI invariants.
pub fn verify_x64_v3(code: &[u8], meta: &VerifyMetadata<'_>) -> Result<VerifyStats, VerifyError> {
    if code.is_empty() {
        return Err(VerifyError::EmptyCode);
    }

    // 0 = unvisited, 1 = instruction start, 2 = instruction interior.
    let mut byte_map = vec![0u8; code.len()];
    let mut worklist: Vec<usize> =
        Vec::with_capacity(meta.entry_offsets.len() + meta.handler_pcs.len() + 16);

    for &off in meta.entry_offsets {
        if off >= code.len() {
            return Err(VerifyError::MetadataOutOfBounds {
                kind: "entry",
                offset: off,
            });
        }
        worklist.push(off);
    }
    for &pc in meta.handler_pcs {
        let off = pc as usize;
        if off >= code.len() {
            return Err(VerifyError::MetadataOutOfBounds {
                kind: "catch_handler",
                offset: off,
            });
        }
        worklist.push(off);
    }

    let mut stats = VerifyStats::default();
    // Sliding history of recent instructions in the current straight-line run
    // for jump-table recognition (`lea; movsxd; add; jmp`).
    let mut recent: Vec<(usize, DecodedInst)> = Vec::with_capacity(16);

    while let Some(start_pc) = worklist.pop() {
        if start_pc >= code.len() {
            return Err(VerifyError::BranchOutOfBounds {
                offset: start_pc,
                target: start_pc as i64,
            });
        }
        if byte_map[start_pc] == 1 {
            continue;
        }
        if byte_map[start_pc] == 2 {
            return Err(VerifyError::OverlappingInstruction { offset: start_pc });
        }

        recent.clear();
        let mut pc = start_pc;
        // Per-run T1 SFI bitmask of GPRs proven derived from `rbx`/`r12`.
        let mut sfi_derived: u16 = (1u16 << REG_RBX) | (1u16 << REG_R12);

        loop {
            if pc >= code.len() {
                return Err(VerifyError::InvalidInstruction {
                    offset: pc,
                    reason: "control flow fell off end of code buffer",
                });
            }
            if byte_map[pc] == 1 {
                break;
            }
            if byte_map[pc] == 2 {
                return Err(VerifyError::OverlappingInstruction { offset: pc });
            }

            let inst = decode_one(code, pc)?;
            let next_pc = pc + inst.len;
            if next_pc > code.len() {
                return Err(VerifyError::InvalidInstruction {
                    offset: pc,
                    reason: "instruction extends past end of code buffer",
                });
            }
            for &b in &byte_map[pc + 1..next_pc] {
                if b != 0 {
                    return Err(VerifyError::OverlappingInstruction { offset: pc });
                }
            }
            byte_map[pc] = 1;
            for b in &mut byte_map[pc + 1..next_pc] {
                *b = 2;
            }
            stats.verified_instructions += 1;
            stats.verified_code_bytes += inst.len;

            // Level 1: forbid RIP-relative memory writes and non-PIC abs disp32.
            match inst.mem {
                MemAccess::RipRel { is_write: true, .. } => {
                    return Err(VerifyError::ForbiddenRipRelativeWrite { offset: pc });
                }
                MemAccess::AbsDisp32 { .. } => {
                    return Err(VerifyError::InvalidInstruction {
                        offset: pc,
                        reason: "non-PIC absolute disp32 memory operand",
                    });
                }
                _ => {}
            }

            // Level 2: T1 baseline pinned-register and write-base SFI checks.
            if meta.mode == VerifyMode::T1Strict && pc >= meta.trusted_trampoline_end {
                check_t1_sfi(pc, &inst, &mut sfi_derived)?;
            }

            recent.push((pc, inst));
            if recent.len() > 12 {
                recent.remove(0);
            }

            match inst.flow {
                FlowKind::Fallthrough => {
                    pc = next_pc;
                }
                FlowKind::DirectJump(target) => {
                    let t = check_branch_target(code.len(), pc, target, &byte_map)?;
                    worklist.push(t);
                    break;
                }
                FlowKind::CondJump(target) => {
                    let t = check_branch_target(code.len(), pc, target, &byte_map)?;
                    worklist.push(t);
                    pc = next_pc;
                }
                FlowKind::DirectCall(target) => {
                    let t = check_branch_target(code.len(), pc, target, &byte_map)?;
                    worklist.push(t);
                    // Calls may clobber volatile regs; preserve pinned rbx/r12.
                    sfi_derived = (1u16 << REG_RBX) | (1u16 << REG_R12);
                    pc = next_pc;
                }
                FlowKind::IndirectCall => {
                    match inst.mem {
                        MemAccess::RipRel { .. } | MemAccess::AbsDisp32 { .. } => {
                            return Err(VerifyError::ForbiddenIndirectControl {
                                offset: pc,
                                reason: "indirect call via RIP-relative or absolute address",
                            });
                        }
                        _ => {}
                    }
                    sfi_derived = (1u16 << REG_RBX) | (1u16 << REG_R12);
                    pc = next_pc;
                }
                FlowKind::IndirectJump { reg } => {
                    match inst.mem {
                        MemAccess::RipRel { .. } | MemAccess::AbsDisp32 { .. } => {
                            return Err(VerifyError::ForbiddenIndirectControl {
                                offset: pc,
                                reason: "indirect jmp via RIP-relative or absolute address",
                            });
                        }
                        _ => {}
                    }
                    if let Some(jmp_reg) = reg
                        && let Some(jt_targets) =
                            try_verify_jump_table(code, next_pc, jmp_reg, &recent)?
                    {
                        stats.verified_jump_tables += 1;
                        for t in jt_targets {
                            if byte_map[t] == 2 {
                                return Err(VerifyError::OverlappingInstruction { offset: t });
                            }
                            worklist.push(t);
                        }
                    }
                    break;
                }
                FlowKind::Return | FlowKind::Trap => break,
            }
        }
    }

    // Verify all metadata PCs land strictly on verified instruction boundaries.
    for &off in meta.entry_offsets {
        if byte_map[off] != 1 {
            return Err(VerifyError::MetadataMisaligned {
                kind: "entry",
                offset: off,
            });
        }
    }
    for &pc in meta.trap_pcs {
        let off = pc as usize;
        if off >= code.len() {
            return Err(VerifyError::MetadataOutOfBounds {
                kind: "trap",
                offset: off,
            });
        }
        if byte_map[off] != 1 {
            return Err(VerifyError::MetadataMisaligned {
                kind: "trap",
                offset: off,
            });
        }
    }
    for &pc in meta.stack_map_pcs {
        let off = pc as usize;
        if off >= code.len() {
            return Err(VerifyError::MetadataOutOfBounds {
                kind: "stack_map",
                offset: off,
            });
        }
        if byte_map[off] != 1 {
            return Err(VerifyError::MetadataMisaligned {
                kind: "stack_map",
                offset: off,
            });
        }
    }
    for &pc in meta.handler_pcs {
        let off = pc as usize;
        if byte_map[off] != 1 {
            return Err(VerifyError::MetadataMisaligned {
                kind: "catch_handler",
                offset: off,
            });
        }
    }

    Ok(stats)
}

fn check_branch_target(
    code_len: usize,
    pc: usize,
    target: i64,
    byte_map: &[u8],
) -> Result<usize, VerifyError> {
    if target < 0 || (target as usize) >= code_len {
        return Err(VerifyError::BranchOutOfBounds { offset: pc, target });
    }
    let t = target as usize;
    if byte_map[t] == 2 {
        return Err(VerifyError::OverlappingInstruction { offset: t });
    }
    Ok(t)
}

/// Checks T1 baseline SFI invariants on one decoded instruction:
/// - `rbx` (`VmCtx`) and `r12` (`mem0_base`) are only ever written by
///   `mov r64, [rbp - 8/-16]` (frame restore) or `mov r64, [sfi_derived + disp]`
///   (`VmCtx.mem0_base` / `FuncTableEntry` reload).
/// - Memory writes only address `rbp`/`rsp` (frame) or a register in `sfi_derived`.
fn check_t1_sfi(pc: usize, inst: &DecodedInst, sfi_derived: &mut u16) -> Result<(), VerifyError> {
    // 1. Verify memory write base register.
    if let MemAccess::Reg {
        base,
        is_write: true,
        ..
    } = inst.mem
    {
        let allowed = base == REG_RBP || base == REG_RSP || ((*sfi_derived & (1u16 << base)) != 0);
        if !allowed {
            return Err(VerifyError::SfiUnverifiedWrite {
                offset: pc,
                base_reg: base,
            });
        }
    }

    // 2. Verify pinned registers (`rbx`, `r12`) are never arbitrarily clobbered.
    let mut written_mask = inst.extra_written_gprs;
    if let Some(d) = inst.dst_gpr {
        written_mask |= 1u16 << d;
    }
    for pinned in [REG_RBX, REG_R12] {
        if (written_mask & (1u16 << pinned)) != 0 {
            let valid_reload = inst.is_mov64_load
                && inst.dst_gpr == Some(pinned)
                && match inst.mem {
                    MemAccess::Reg {
                        base: REG_RBP,
                        index: None,
                        disp,
                        is_write: false,
                        ..
                    } => disp == -8 || disp == -16,
                    MemAccess::Reg {
                        base,
                        is_write: false,
                        ..
                    } => (*sfi_derived & (1u16 << base)) != 0,
                    _ => false,
                };
            if !valid_reload {
                return Err(VerifyError::SfiPinnedRegViolation {
                    offset: pc,
                    reg: pinned,
                });
            }
        }
    }

    // 3. Propagate `sfi_derived` conservatively across GPR writes.
    if inst.extra_written_gprs != 0 {
        *sfi_derived &= !inst.extra_written_gprs;
    }
    if let Some(dst) = inst.dst_gpr {
        let derives = if inst.is_mov64_load {
            matches!(
                inst.mem,
                MemAccess::Reg {
                    base,
                    is_write: false,
                    ..
                } if (*sfi_derived & (1u16 << base)) != 0
            )
        } else if let Some(src) = inst.mov64_src_gpr {
            (*sfi_derived & (1u16 << src)) != 0
        } else if inst.is_lea_reg {
            matches!(
                inst.mem,
                MemAccess::Reg { base, .. }
                    if base == REG_RBP || base == REG_RSP || (*sfi_derived & (1u16 << base)) != 0
            )
        } else if let Some((a, b)) = inst.add64_regs {
            ((*sfi_derived & (1u16 << a)) != 0) || ((*sfi_derived & (1u16 << b)) != 0)
        } else {
            false
        };
        if derives {
            *sfi_derived |= 1u16 << dst;
        } else {
            *sfi_derived &= !(1u16 << dst);
        }
    }
    *sfi_derived |= (1u16 << REG_RBX) | (1u16 << REG_R12);
    Ok(())
}

/// Recognizes the T1/Cranelift 4-instruction jump-table sequence:
/// ```text
/// lea    tmp1, [rip + jt_off]          ; jt_off == next_pc
/// movsxd tmp2, dword [tmp1 + idx*4]
/// add    tmp1, tmp2
/// jmp    tmp1
/// ```
/// and validates every `rel32` jump-table target inside `[0..code.len())`.
fn try_verify_jump_table(
    code: &[u8],
    jt_off: usize,
    jmp_reg: u8,
    recent: &[(usize, DecodedInst)],
) -> Result<Option<Vec<usize>>, VerifyError> {
    if recent.len() < 4 {
        return Ok(None);
    }
    let n = recent.len();
    let (_, i_lea) = recent[n - 4];
    let (_, i_mov) = recent[n - 3];
    let (_, i_add) = recent[n - 2];

    if !i_lea.is_lea_rip || i_lea.dst_gpr != Some(jmp_reg) {
        return Ok(None);
    }
    let MemAccess::RipRel {
        target: lea_tgt, ..
    } = i_lea.mem
    else {
        return Ok(None);
    };
    if lea_tgt != jt_off as i64 {
        return Ok(None);
    }
    if !i_mov.is_movsxd_scaled4 {
        return Ok(None);
    }
    let Some(tmp2) = i_mov.dst_gpr else {
        return Ok(None);
    };
    let MemAccess::Reg { base, scale: 4, .. } = i_mov.mem else {
        return Ok(None);
    };
    if base != jmp_reg {
        return Ok(None);
    }
    let Some((a, b)) = i_add.add64_regs else {
        return Ok(None);
    };
    if i_add.dst_gpr != Some(jmp_reg)
        || !((a == jmp_reg && b == tmp2) || (b == jmp_reg && a == tmp2))
    {
        return Ok(None);
    }

    // Infer entry count from the preceding bounds-check window:
    // - T1 emits `mov ecx, len; cmp eax, ecx; jae default` -> `len` entries.
    // - Cranelift emits `cmp idx, len; cmovae ...` -> `len + 1` entries (includes default)
    //   or `cmp idx, len; jae default` -> `len` entries.
    let prefix = &recent[..n - 4];
    let has_cmov = prefix.iter().any(|(_, d)| d.is_cmov);
    let bound = prefix
        .iter()
        .rev()
        .find_map(|(_, d)| d.imm_hint.map(|(_, v)| v));
    let Some(raw_len) = bound else {
        return Err(VerifyError::InvalidJumpTable {
            offset: jt_off,
            reason: "jump table missing preceding bounds check",
        });
    };
    let entry_count = if has_cmov {
        raw_len.saturating_add(1) as usize
    } else {
        raw_len as usize
    };
    let table_bytes = entry_count
        .checked_mul(4)
        .ok_or(VerifyError::InvalidJumpTable {
            offset: jt_off,
            reason: "jump table size overflow",
        })?;
    if jt_off
        .checked_add(table_bytes)
        .is_none_or(|e| e > code.len())
    {
        return Err(VerifyError::InvalidJumpTable {
            offset: jt_off,
            reason: "jump table extends past code buffer",
        });
    }

    let mut targets = Vec::with_capacity(entry_count);
    for i in 0..entry_count {
        let pos = jt_off + i * 4;
        let rel = i32::from_le_bytes([code[pos], code[pos + 1], code[pos + 2], code[pos + 3]]);
        let tgt = (jt_off as i64) + i64::from(rel);
        if tgt < 0 || (tgt as usize) >= code.len() {
            return Err(VerifyError::InvalidJumpTable {
                offset: jt_off,
                reason: "jump table entry targets out of bounds",
            });
        }
        // Reject jump-table entries targeting inside the table itself.
        let t = tgt as usize;
        if t >= jt_off && t < jt_off + table_bytes {
            return Err(VerifyError::InvalidJumpTable {
                offset: jt_off,
                reason: "jump table entry points into table data",
            });
        }
        targets.push(t);
    }
    Ok(Some(targets))
}

// ---------------------------------------------------------------------------
// Pure-Rust x86-64-v3 Instruction Decoder
// ---------------------------------------------------------------------------

struct ModRmInfo {
    reg: u8,
    rm_reg: Option<u8>,
    mem: MemAccess,
    extra_bytes: usize,
}

fn read_u8(code: &[u8], pos: usize, start: usize) -> Result<u8, VerifyError> {
    code.get(pos)
        .copied()
        .ok_or(VerifyError::InvalidInstruction {
            offset: start,
            reason: "truncated instruction",
        })
}

fn read_i8(code: &[u8], pos: usize, start: usize) -> Result<i8, VerifyError> {
    Ok(read_u8(code, pos, start)? as i8)
}

fn read_i32(code: &[u8], pos: usize, start: usize) -> Result<i32, VerifyError> {
    if pos + 4 > code.len() {
        return Err(VerifyError::InvalidInstruction {
            offset: start,
            reason: "truncated disp32/imm32",
        });
    }
    Ok(i32::from_le_bytes([
        code[pos],
        code[pos + 1],
        code[pos + 2],
        code[pos + 3],
    ]))
}

#[allow(clippy::too_many_arguments)]
fn decode_modrm(
    code: &[u8],
    pos: usize,
    start: usize,
    rex_r: u8,
    rex_x: u8,
    rex_b: u8,
    is_write: bool,
    trailing_imm_bytes: usize,
) -> Result<ModRmInfo, VerifyError> {
    let modrm = read_u8(code, pos, start)?;
    let md = modrm >> 6;
    let reg = ((modrm >> 3) & 7) | (rex_r << 3);
    let rm_lo = modrm & 7;
    if md == 3 {
        return Ok(ModRmInfo {
            reg,
            rm_reg: Some(rm_lo | (rex_b << 3)),
            mem: MemAccess::None,
            extra_bytes: 1,
        });
    }

    let mut cur = pos + 1;
    let (base, index, scale, has_rip_rel, has_abs_disp32, disp_size) = if rm_lo == 4 {
        let sib = read_u8(code, cur, start)?;
        cur += 1;
        let sc = 1u8 << (sib >> 6);
        let idx_raw = ((sib >> 3) & 7) | (rex_x << 3);
        let idx = if idx_raw == 4 { None } else { Some(idx_raw) };
        let base_lo = sib & 7;
        if md == 0 && base_lo == 5 {
            if idx.is_none() {
                (0u8, None, sc, false, true, 4usize)
            } else {
                // `[index*scale + disp32]` without base — treat as non-PIC abs disp32.
                (0u8, idx, sc, false, true, 4usize)
            }
        } else {
            let b = base_lo | (rex_b << 3);
            let ds = match md {
                0 => 0,
                1 => 1,
                2 => 4,
                _ => unreachable!(),
            };
            (b, idx, sc, false, false, ds)
        }
    } else if md == 0 && rm_lo == 5 {
        (0u8, None, 1u8, true, false, 4usize)
    } else {
        let b = rm_lo | (rex_b << 3);
        let ds = match md {
            0 => 0,
            1 => 1,
            2 => 4,
            _ => unreachable!(),
        };
        (b, None, 1u8, false, false, ds)
    };

    let disp = match disp_size {
        0 => 0i32,
        1 => i32::from(read_i8(code, cur, start)?),
        4 => read_i32(code, cur, start)?,
        _ => unreachable!(),
    };
    cur += disp_size;

    let mem = if has_rip_rel {
        let inst_end = (cur + trailing_imm_bytes) as i64;
        MemAccess::RipRel {
            target: inst_end + i64::from(disp),
            is_write,
        }
    } else if has_abs_disp32 {
        MemAccess::AbsDisp32 { is_write }
    } else {
        MemAccess::Reg {
            base,
            index,
            scale,
            disp,
            is_write,
        }
    };

    Ok(ModRmInfo {
        reg,
        rm_reg: None,
        mem,
        extra_bytes: cur - pos,
    })
}

fn decode_one(code: &[u8], start: usize) -> Result<DecodedInst, VerifyError> {
    let mut pos = start;
    let mut pfx_66 = false;
    let mut pfx_f2 = false;
    let mut pfx_f3 = false;
    let mut pfx_lock = false;

    // 1. Legacy prefixes (max 4).
    for _ in 0..4 {
        let b = read_u8(code, pos, start)?;
        match b {
            0x66 => {
                pfx_66 = true;
                pos += 1;
            }
            0xF2 => {
                pfx_f2 = true;
                pos += 1;
            }
            0xF3 => {
                pfx_f3 = true;
                pos += 1;
            }
            0xF0 => {
                pfx_lock = true;
                pos += 1;
            }
            // Segment overrides and address-size override are forbidden in x86-64-v3 WASM SFI.
            0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x67 => {
                return Err(VerifyError::ForbiddenPrefix {
                    offset: start,
                    prefix: b,
                });
            }
            _ => break,
        }
    }

    let first = read_u8(code, pos, start)?;

    // Reject EVEX (AVX-512, outside x86-64-v3).
    if first == 0x62 {
        return Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "evex/avx512",
        });
    }

    // 2. VEX 2-byte (`0xC5`) or 3-byte (`0xC4`) prefix (AVX/AVX2/BMI1/BMI2/FMA3/F16C).
    if (first == 0xC4 || first == 0xC5) && !pfx_66 && !pfx_f2 && !pfx_f3 && !pfx_lock {
        let inst = decode_vex(code, pos, start)?;
        if inst.len > 15 {
            return Err(VerifyError::InvalidInstruction {
                offset: start,
                reason: "instruction exceeds 15 bytes",
            });
        }
        return Ok(inst);
    }

    // 3. Optional REX prefix (`0x40..=0x4F`).
    let (has_rex, rex_w, rex_r, rex_x, rex_b) = if (0x40..=0x4F).contains(&first) {
        pos += 1;
        (
            true,
            (first >> 3) & 1 != 0,
            (first >> 2) & 1,
            (first >> 1) & 1,
            first & 1,
        )
    } else {
        (false, false, 0, 0, 0)
    };

    let op = read_u8(code, pos, start)?;
    pos += 1;

    let inst = if op == 0x0F {
        let op2 = read_u8(code, pos, start)?;
        pos += 1;
        if op2 == 0x38 {
            let op3 = read_u8(code, pos, start)?;
            pos += 1;
            decode_0f38(code, pos, start, op3, rex_w, rex_r, rex_x, rex_b)?
        } else if op2 == 0x3A {
            let op3 = read_u8(code, pos, start)?;
            pos += 1;
            decode_0f3a(code, pos, start, op3, rex_r, rex_x, rex_b)?
        } else {
            decode_0f(
                code, pos, start, op2, pfx_66, pfx_f2, pfx_f3, rex_w, rex_r, rex_x, rex_b,
            )?
        }
    } else {
        decode_primary(
            code, pos, start, op, pfx_66, pfx_f2, pfx_f3, pfx_lock, has_rex, rex_w, rex_r, rex_x,
            rex_b,
        )?
    };

    if inst.len > 15 {
        return Err(VerifyError::InvalidInstruction {
            offset: start,
            reason: "instruction exceeds 15 bytes",
        });
    }
    Ok(inst)
}

#[allow(clippy::too_many_arguments)]
fn decode_primary(
    code: &[u8],
    pos: usize,
    start: usize,
    op: u8,
    pfx_66: bool,
    _pfx_f2: bool,
    pfx_f3: bool,
    pfx_lock: bool,
    has_rex: bool,
    rex_w: bool,
    rex_r: u8,
    rex_x: u8,
    rex_b: u8,
) -> Result<DecodedInst, VerifyError> {
    let imm_op_size = |w: bool, p66: bool| -> usize {
        if w {
            4
        } else if p66 {
            2
        } else {
            4
        }
    };

    match op {
        // Explicit forbidden 1-byte opcodes.
        0xCC => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "int3",
        }),
        0xCD => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "int",
        }),
        0xCE => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "into",
        }),
        0xF1 => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "int1",
        }),
        0xF4 => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "hlt",
        }),
        0xFA => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "cli",
        }),
        0xFB => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "sti",
        }),
        0x6C..=0x6F | 0xE4..=0xE7 | 0xEC..=0xEF => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "in/out",
        }),
        0x9A | 0xEA => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "far_jmp/call",
        }),
        0xCA | 0xCB => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "retf",
        }),
        0xCF => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "iret",
        }),
        0xA0..=0xA3 => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "moffs_abs",
        }),
        0xD4..=0xDF => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "x87/bcd",
        }),

        // Standard ALU `op r/m, r` (00,01,08,09,10,11,18,19,20,21,28,29,30,31,38,39)
        // and `op r, r/m` (02,03,0A,0B,12,13,1A,1B,22,23,2A,2B,32,33,3A,3B).
        0x00..=0x03
        | 0x08..=0x0B
        | 0x10..=0x13
        | 0x18..=0x1B
        | 0x20..=0x23
        | 0x28..=0x2B
        | 0x30..=0x33
        | 0x38..=0x3B => {
            let is_cmp = (op & 0xF8) == 0x38;
            let dst_is_rm = (op & 2) == 0;
            let is_write = dst_is_rm && !is_cmp;
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, is_write, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            if !is_cmp {
                d.dst_gpr = if dst_is_rm { m.rm_reg } else { Some(m.reg) };
            }
            if rex_w
                && (op == 0x01 || op == 0x03)
                && let Some(rm) = m.rm_reg
            {
                d.add64_regs = Some((rm, m.reg));
            }
            Ok(d)
        }

        // ALU `op al/rax, imm` (04,05,0C,0D,...,3C,3D).
        0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C => {
            let _ = read_u8(code, pos, start)?;
            let mut d = DecodedInst::simple((pos - start) + 1, FlowKind::Fallthrough);
            if op != 0x3C {
                d.dst_gpr = Some(0);
            } else {
                d.imm_hint = Some((true, u32::from(code[pos])));
            }
            Ok(d)
        }
        0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D => {
            let isz = imm_op_size(rex_w, pfx_66);
            if pos + isz > code.len() {
                return Err(VerifyError::InvalidInstruction {
                    offset: start,
                    reason: "truncated alu imm",
                });
            }
            let mut d = DecodedInst::simple((pos - start) + isz, FlowKind::Fallthrough);
            if op != 0x3D {
                d.dst_gpr = Some(0);
            } else if isz == 4 {
                d.imm_hint = Some((true, read_i32(code, pos, start)? as u32));
            }
            Ok(d)
        }

        // `push r64` (0x50..=0x57), `pop r64` (0x58..=0x5F).
        0x50..=0x57 => Ok(DecodedInst::simple(pos - start, FlowKind::Fallthrough)),
        0x58..=0x5F => {
            let reg = (op & 7) | (rex_b << 3);
            let mut d = DecodedInst::simple(pos - start, FlowKind::Fallthrough);
            d.dst_gpr = Some(reg);
            Ok(d)
        }

        // `movsxd r, r/m32` (0x63).
        0x63 => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = Some(m.reg);
            if rex_w && matches!(m.mem, MemAccess::Reg { scale: 4, .. }) {
                d.is_movsxd_scaled4 = true;
            }
            Ok(d)
        }

        // `push imm32` (0x68), `push imm8` (0x6A).
        0x68 => {
            let isz = if pfx_66 { 2 } else { 4 };
            if pos + isz > code.len() {
                return Err(VerifyError::InvalidInstruction {
                    offset: start,
                    reason: "truncated push imm",
                });
            }
            Ok(DecodedInst::simple(
                (pos - start) + isz,
                FlowKind::Fallthrough,
            ))
        }
        0x6A => {
            let _ = read_u8(code, pos, start)?;
            Ok(DecodedInst::simple(
                (pos - start) + 1,
                FlowKind::Fallthrough,
            ))
        }

        // `imul r, r/m, imm32` (0x69) / `imul r, r/m, imm8` (0x6B).
        0x69 | 0x6B => {
            let isz = if op == 0x6B {
                1
            } else {
                imm_op_size(rex_w, pfx_66)
            };
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, isz)?;
            let total = (pos - start) + m.extra_bytes + isz;
            if start + total > code.len() {
                return Err(VerifyError::InvalidInstruction {
                    offset: start,
                    reason: "truncated imul imm",
                });
            }
            let mut d = DecodedInst::simple(total, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = Some(m.reg);
            Ok(d)
        }

        // `jcc rel8` (0x70..=0x7F).
        0x70..=0x7F => {
            let rel = read_i8(code, pos, start)?;
            let len = (pos - start) + 1;
            let tgt = (start + len) as i64 + i64::from(rel);
            Ok(DecodedInst::simple(len, FlowKind::CondJump(tgt)))
        }

        // Grp1 ALU `r/m, imm` (0x80..=0x83).
        0x80 | 0x81 | 0x83 => {
            let isz = if op == 0x81 {
                imm_op_size(rex_w, pfx_66)
            } else {
                1
            };
            let peek = read_u8(code, pos, start)?;
            let subop = (peek >> 3) & 7;
            let is_cmp = subop == 7;
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, !is_cmp, isz)?;
            let imm_pos = pos + m.extra_bytes;
            let total = (pos - start) + m.extra_bytes + isz;
            if start + total > code.len() {
                return Err(VerifyError::InvalidInstruction {
                    offset: start,
                    reason: "truncated grp1 imm",
                });
            }
            let mut d = DecodedInst::simple(total, FlowKind::Fallthrough);
            d.mem = m.mem;
            if !is_cmp {
                d.dst_gpr = m.rm_reg;
            } else if isz == 1 {
                let v = code[imm_pos] as i8;
                if v >= 0 {
                    d.imm_hint = Some((true, v as u32));
                }
            } else if isz == 4 {
                d.imm_hint = Some((true, read_i32(code, imm_pos, start)? as u32));
            }
            Ok(d)
        }

        // `test r/m, r` (0x84, 0x85).
        0x84 | 0x85 => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            Ok(d)
        }

        // `xchg r/m, r` (0x86, 0x87).
        0x86 | 0x87 => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = Some(m.reg);
            if let Some(rm) = m.rm_reg {
                d.extra_written_gprs |= 1u16 << rm;
            }
            Ok(d)
        }

        // `mov r/m, r` (0x88, 0x89) and `mov r, r/m` (0x8A, 0x8B).
        0x88..=0x8B => {
            let dst_is_rm = (op & 2) == 0;
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, dst_is_rm, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            if dst_is_rm {
                d.dst_gpr = m.rm_reg;
                if rex_w && op == 0x89 && m.rm_reg.is_some() {
                    d.mov64_src_gpr = Some(m.reg);
                }
            } else {
                d.dst_gpr = Some(m.reg);
                if rex_w && op == 0x8B {
                    if let Some(rm) = m.rm_reg {
                        d.mov64_src_gpr = Some(rm);
                    } else {
                        d.is_mov64_load = true;
                    }
                }
            }
            Ok(d)
        }

        // `lea r, m` (0x8D).
        0x8D => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, 0)?;
            if m.rm_reg.is_some() {
                return Err(VerifyError::InvalidInstruction {
                    offset: start,
                    reason: "lea requires memory operand",
                });
            }
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = Some(m.reg);
            match m.mem {
                MemAccess::RipRel { .. } => d.is_lea_rip = true,
                MemAccess::Reg { .. } => d.is_lea_reg = true,
                _ => {}
            }
            Ok(d)
        }

        // `pop r/m64` (0x8F /0).
        0x8F => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, 0)?;
            if (m.reg & 7) != 0 {
                return Err(VerifyError::InvalidInstruction {
                    offset: start,
                    reason: "invalid 0x8F subop",
                });
            }
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = m.rm_reg;
            Ok(d)
        }

        // `nop` / `pause` / `xchg rax, r` (0x90..=0x97).
        0x90 => Ok(DecodedInst::simple(pos - start, FlowKind::Fallthrough)),
        0x91..=0x97 => {
            let reg = (op & 7) | (rex_b << 3);
            let mut d = DecodedInst::simple(pos - start, FlowKind::Fallthrough);
            if !(op == 0x90 && !has_rex) {
                d.dst_gpr = Some(0);
                d.extra_written_gprs |= 1u16 << reg;
            }
            Ok(d)
        }

        // `cbw`/`cwde`/`cdqe` (0x98), `cwd`/`cdq`/`cqo` (0x99).
        0x98 => {
            let mut d = DecodedInst::simple(pos - start, FlowKind::Fallthrough);
            d.dst_gpr = Some(0);
            Ok(d)
        }
        0x99 => {
            let mut d = DecodedInst::simple(pos - start, FlowKind::Fallthrough);
            d.dst_gpr = Some(2); // rdx
            Ok(d)
        }

        // `rep movsb`/`stosb` etc. (0xA4..=0xA5, 0xAA..=0xAB) — only if `F3` or plain string op.
        0xA4 | 0xA5 => {
            let mut d = DecodedInst::simple(pos - start, FlowKind::Fallthrough);
            d.extra_written_gprs = (1 << 6) | (1 << 7) | if pfx_f3 { 1 << 1 } else { 0 };
            d.mem = MemAccess::Reg {
                base: 7, // rdi
                index: None,
                scale: 1,
                disp: 0,
                is_write: true,
            };
            Ok(d)
        }
        0xAA | 0xAB => {
            let mut d = DecodedInst::simple(pos - start, FlowKind::Fallthrough);
            d.extra_written_gprs = (1 << 7) | if pfx_f3 { 1 << 1 } else { 0 };
            d.mem = MemAccess::Reg {
                base: 7,
                index: None,
                scale: 1,
                disp: 0,
                is_write: true,
            };
            Ok(d)
        }

        // `test al/rax, imm` (0xA8, 0xA9).
        0xA8 => {
            let _ = read_u8(code, pos, start)?;
            Ok(DecodedInst::simple(
                (pos - start) + 1,
                FlowKind::Fallthrough,
            ))
        }
        0xA9 => {
            let isz = imm_op_size(rex_w, pfx_66);
            if pos + isz > code.len() {
                return Err(VerifyError::InvalidInstruction {
                    offset: start,
                    reason: "truncated test imm",
                });
            }
            Ok(DecodedInst::simple(
                (pos - start) + isz,
                FlowKind::Fallthrough,
            ))
        }

        // `mov r8, imm8` (0xB0..=0xB7).
        0xB0..=0xB7 => {
            let _ = read_u8(code, pos, start)?;
            let mut d = DecodedInst::simple((pos - start) + 1, FlowKind::Fallthrough);
            d.dst_gpr = Some((op & 7) | (rex_b << 3));
            Ok(d)
        }

        // `mov r32/r64, imm` (0xB8..=0xBF).
        0xB8..=0xBF => {
            let isz = if rex_w {
                8
            } else if pfx_66 {
                2
            } else {
                4
            };
            if pos + isz > code.len() {
                return Err(VerifyError::InvalidInstruction {
                    offset: start,
                    reason: "truncated mov imm",
                });
            }
            let mut d = DecodedInst::simple((pos - start) + isz, FlowKind::Fallthrough);
            d.dst_gpr = Some((op & 7) | (rex_b << 3));
            if isz == 4 {
                d.imm_hint = Some((false, read_i32(code, pos, start)? as u32));
            }
            Ok(d)
        }

        // Shift/rotate Grp2 (0xC0, 0xC1 with imm8; 0xD0..=0xD3 by 1 or cl).
        0xC0 | 0xC1 => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, 1)?;
            let total = (pos - start) + m.extra_bytes + 1;
            if start + total > code.len() {
                return Err(VerifyError::InvalidInstruction {
                    offset: start,
                    reason: "truncated shift imm8",
                });
            }
            let mut d = DecodedInst::simple(total, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = m.rm_reg;
            Ok(d)
        }
        0xD0..=0xD3 => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = m.rm_reg;
            Ok(d)
        }

        // `ret` (0xC3) and `ret imm16` (0xC2).
        0xC3 => Ok(DecodedInst::simple(pos - start, FlowKind::Return)),
        0xC2 => {
            if pos + 2 > code.len() {
                return Err(VerifyError::InvalidInstruction {
                    offset: start,
                    reason: "truncated ret imm16",
                });
            }
            Ok(DecodedInst::simple((pos - start) + 2, FlowKind::Return))
        }

        // `mov r/m, imm` (0xC6 /0, 0xC7 /0).
        0xC6 | 0xC7 => {
            let isz = if op == 0xC6 {
                1
            } else {
                imm_op_size(rex_w, pfx_66)
            };
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, isz)?;
            if (m.reg & 7) != 0 {
                return Err(VerifyError::InvalidInstruction {
                    offset: start,
                    reason: "invalid mov r/m, imm subop",
                });
            }
            let total = (pos - start) + m.extra_bytes + isz;
            if start + total > code.len() {
                return Err(VerifyError::InvalidInstruction {
                    offset: start,
                    reason: "truncated mov r/m, imm",
                });
            }
            let mut d = DecodedInst::simple(total, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = m.rm_reg;
            Ok(d)
        }

        // `leave` (0xC9).
        0xC9 => {
            let mut d = DecodedInst::simple(pos - start, FlowKind::Fallthrough);
            d.extra_written_gprs = (1 << REG_RSP) | (1 << REG_RBP);
            Ok(d)
        }

        // `call rel32` (0xE8), `jmp rel32` (0xE9), `jmp rel8` (0xEB).
        0xE8 => {
            let rel = read_i32(code, pos, start)?;
            let len = (pos - start) + 4;
            let tgt = (start + len) as i64 + i64::from(rel);
            Ok(DecodedInst::simple(len, FlowKind::DirectCall(tgt)))
        }
        0xE9 => {
            let rel = read_i32(code, pos, start)?;
            let len = (pos - start) + 4;
            let tgt = (start + len) as i64 + i64::from(rel);
            Ok(DecodedInst::simple(len, FlowKind::DirectJump(tgt)))
        }
        0xEB => {
            let rel = read_i8(code, pos, start)?;
            let len = (pos - start) + 1;
            let tgt = (start + len) as i64 + i64::from(rel);
            Ok(DecodedInst::simple(len, FlowKind::DirectJump(tgt)))
        }

        // Grp3 (`0xF6` byte, `0xF7` word/dword/qword): test/not/neg/mul/imul/div/idiv.
        0xF6 | 0xF7 => {
            let peek = read_u8(code, pos, start)?;
            let subop = (peek >> 3) & 7;
            let isz = match subop {
                0 | 1 => {
                    if op == 0xF6 {
                        1
                    } else {
                        imm_op_size(rex_w, pfx_66)
                    }
                }
                2..=7 => 0,
                _ => unreachable!(),
            };
            let is_write = matches!(subop, 2 | 3);
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, is_write, isz)?;
            let total = (pos - start) + m.extra_bytes + isz;
            if start + total > code.len() {
                return Err(VerifyError::InvalidInstruction {
                    offset: start,
                    reason: "truncated grp3 imm",
                });
            }
            let mut d = DecodedInst::simple(total, FlowKind::Fallthrough);
            d.mem = m.mem;
            match subop {
                2 | 3 => d.dst_gpr = m.rm_reg,
                4..=7 => d.extra_written_gprs = (1 << 0) | (1 << 2), // rax, rdx
                _ => {}
            }
            Ok(d)
        }

        // Grp4 (`0xFE`: inc/dec r/m8) and Grp5 (`0xFF`: inc/dec/call/jmp/push).
        0xFE => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, 0)?;
            if (m.reg & 7) > 1 {
                return Err(VerifyError::InvalidInstruction {
                    offset: start,
                    reason: "invalid 0xFE subop",
                });
            }
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = m.rm_reg;
            Ok(d)
        }
        0xFF => {
            let peek = read_u8(code, pos, start)?;
            let subop = (peek >> 3) & 7;
            match subop {
                0 | 1 => {
                    let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, 0)?;
                    let mut d =
                        DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
                    d.mem = m.mem;
                    d.dst_gpr = m.rm_reg;
                    Ok(d)
                }
                2 => {
                    if pfx_lock {
                        return Err(VerifyError::ForbiddenPrefix {
                            offset: start,
                            prefix: 0xF0,
                        });
                    }
                    let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, 0)?;
                    let mut d =
                        DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::IndirectCall);
                    d.mem = m.mem;
                    Ok(d)
                }
                3 | 5 => Err(VerifyError::ForbiddenOpcode {
                    offset: start,
                    mnemonic: "far_call/jmp",
                }),
                4 => {
                    if pfx_lock {
                        return Err(VerifyError::ForbiddenPrefix {
                            offset: start,
                            prefix: 0xF0,
                        });
                    }
                    let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, 0)?;
                    let mut d = DecodedInst::simple(
                        (pos - start) + m.extra_bytes,
                        FlowKind::IndirectJump { reg: m.rm_reg },
                    );
                    d.mem = m.mem;
                    Ok(d)
                }
                6 => {
                    let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, 0)?;
                    let mut d =
                        DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
                    d.mem = m.mem;
                    Ok(d)
                }
                _ => Err(VerifyError::InvalidInstruction {
                    offset: start,
                    reason: "invalid 0xFF /7",
                }),
            }
        }

        _ => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "unlisted_primary",
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_0f(
    code: &[u8],
    pos: usize,
    start: usize,
    op2: u8,
    pfx_66: bool,
    pfx_f2: bool,
    pfx_f3: bool,
    rex_w: bool,
    rex_r: u8,
    rex_x: u8,
    rex_b: u8,
) -> Result<DecodedInst, VerifyError> {
    match op2 {
        // Explicit forbidden system/privileged/control opcodes.
        0x05 => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "syscall",
        }),
        0x07 => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "sysret",
        }),
        0x34 => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "sysenter",
        }),
        0x35 => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "sysexit",
        }),
        0x00..=0x03 | 0x06 | 0x08 | 0x09 => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "system/priv",
        }),
        0x20..=0x23 => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "mov_cr/dr",
        }),
        0x30..=0x33 => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "msr/rdtsc/rdpmc",
        }),
        0xA0 | 0xA1 | 0xA8 | 0xA9 | 0xB2 | 0xB4 | 0xB5 => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "seg_reg_op",
        }),

        // `ud2` (explicit trap).
        0x0B => Ok(DecodedInst::simple(pos - start, FlowKind::Trap)),

        // `nop r/m` (`0F 1F`) and `prefetch*` (`0F 18`).
        0x18 | 0x1F => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, 0)?;
            Ok(DecodedInst::simple(
                (pos - start) + m.extra_bytes,
                FlowKind::Fallthrough,
            ))
        }

        // `cmovcc r, r/m` (`0F 40..=0F 4F`).
        0x40..=0x4F => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = Some(m.reg);
            d.is_cmov = true;
            Ok(d)
        }

        // `jcc rel32` (`0F 80..=0F 8F`).
        0x80..=0x8F => {
            let rel = read_i32(code, pos, start)?;
            let len = (pos - start) + 4;
            let tgt = (start + len) as i64 + i64::from(rel);
            Ok(DecodedInst::simple(len, FlowKind::CondJump(tgt)))
        }

        // `setcc r/m8` (`0F 90..=0F 9F`).
        0x90..=0x9F => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = m.rm_reg;
            Ok(d)
        }

        // `bt`/`bts`/`btr`/`btc` (`0F A3/AB/B3/BB`, `0F BA imm8`).
        0xA3 | 0xAB | 0xB3 | 0xBB => {
            let is_write = op2 != 0xA3;
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, is_write, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            if is_write {
                d.dst_gpr = m.rm_reg;
            }
            Ok(d)
        }
        0xBA => {
            let peek = read_u8(code, pos, start)?;
            let subop = (peek >> 3) & 7;
            if subop < 4 {
                return Err(VerifyError::InvalidInstruction {
                    offset: start,
                    reason: "invalid 0F BA subop",
                });
            }
            let is_write = subop != 4;
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, is_write, 1)?;
            let total = (pos - start) + m.extra_bytes + 1;
            if start + total > code.len() {
                return Err(VerifyError::InvalidInstruction {
                    offset: start,
                    reason: "truncated bt imm8",
                });
            }
            let mut d = DecodedInst::simple(total, FlowKind::Fallthrough);
            d.mem = m.mem;
            if is_write {
                d.dst_gpr = m.rm_reg;
            }
            Ok(d)
        }

        // `shld`/`shrd` (`0F A4`/`0F AC` imm8; `0F A5`/`0F AD` cl).
        0xA4 | 0xAC => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, 1)?;
            let total = (pos - start) + m.extra_bytes + 1;
            if start + total > code.len() {
                return Err(VerifyError::InvalidInstruction {
                    offset: start,
                    reason: "truncated shld/shrd imm8",
                });
            }
            let mut d = DecodedInst::simple(total, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = m.rm_reg;
            Ok(d)
        }
        0xA5 | 0xAD => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = m.rm_reg;
            Ok(d)
        }

        // `lfence`/`mfence`/`sfence` (`0F AE /5 /6 /7` with mod=3 only).
        0xAE => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, 0)?;
            if m.rm_reg.is_some() && matches!(m.reg & 7, 5..=7) {
                Ok(DecodedInst::simple(
                    (pos - start) + m.extra_bytes,
                    FlowKind::Fallthrough,
                ))
            } else {
                Err(VerifyError::ForbiddenOpcode {
                    offset: start,
                    mnemonic: "0F_AE_sys",
                })
            }
        }

        // `imul r, r/m` (`0F AF`), `movzx`/`movsx` (`0F B6/B7/BE/BF`),
        // `popcnt` (`F3 0F B8`), `bsf`/`tzcnt` (`0F BC`), `bsr`/`lzcnt` (`0F BD`).
        0xAF | 0xB6 | 0xB7 | 0xB8 | 0xBC | 0xBD | 0xBE | 0xBF => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = Some(m.reg);
            Ok(d)
        }

        // `cmpxchg` (`0F B0/B1`), `xadd` (`0F C0/C1`).
        0xB0 | 0xB1 | 0xC0 | 0xC1 => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = m.rm_reg;
            if op2 == 0xB0 || op2 == 0xB1 {
                d.extra_written_gprs = 1 << 0; // rax
            } else {
                d.extra_written_gprs = 1u16 << m.reg;
            }
            Ok(d)
        }

        // `bswap r32/r64` (`0F C8..=0F CF`).
        0xC8..=0xCF => {
            let mut d = DecodedInst::simple(pos - start, FlowKind::Fallthrough);
            d.dst_gpr = Some((op2 & 7) | (rex_b << 3));
            Ok(d)
        }

        // SSE / SSE2 scalar & packed instructions (modrm, no imm8).
        0x10..=0x17 | 0x28..=0x2F | 0x50..=0x6F | 0x74..=0x76 | 0x7E | 0x7F | 0xD1..=0xFF => {
            let is_mem_store = matches!(op2, 0x11 | 0x13 | 0x17 | 0x29 | 0x2B | 0x7F | 0xD6 | 0xE7)
                || (op2 == 0x7E && (pfx_66 || !pfx_f3))
                || (op2 == 0x11 && (pfx_66 || pfx_f2 || pfx_f3));
            // `0F 7E`: with `66` (or no prefix) is `movd/movq r/m, xmm` (write!);
            // with `F3` is `movq xmm, xmm/m64` (read!).
            let is_write = if op2 == 0x7E {
                !pfx_f3
            } else if op2 == 0xD6 {
                pfx_66 // `66 0F D6` is `movq m64, xmm` (write)
            } else {
                is_mem_store
            };
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, is_write, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            // Instructions whose destination is a GPR: `cvttsd2si`/`cvtsd2si`/`cvttss2si`/
            // `cvtss2si` (0x2C, 0x2D), `movmskps`/`movmskpd` (0x50), `pmovmskb` (0xD7),
            // `movd/movq r, xmm` (66 0F 7E).
            if matches!(op2, 0x2C | 0x2D | 0x50 | 0xD7) {
                d.dst_gpr = Some(m.reg);
            } else if op2 == 0x7E && !pfx_f3 {
                d.dst_gpr = m.rm_reg;
            }
            let _ = (pfx_f2, rex_w);
            Ok(d)
        }

        // SSE / SSE2 with 1-byte immediate (`pshufd`/`pshuflw`/`pshufhw` 0x70,
        // shift groups 0x71..=0x73, `cmpps`/`cmppd`/`cmpss`/`cmpsd` 0xC2,
        // `pinsrw` 0xC4, `pextrw` 0xC5, `shufps`/`shufpd` 0xC6).
        0x70..=0x73 | 0xC2 | 0xC4 | 0xC5 | 0xC6 => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, 1)?;
            let total = (pos - start) + m.extra_bytes + 1;
            if start + total > code.len() {
                return Err(VerifyError::InvalidInstruction {
                    offset: start,
                    reason: "truncated sse imm8",
                });
            }
            let mut d = DecodedInst::simple(total, FlowKind::Fallthrough);
            d.mem = m.mem;
            if op2 == 0xC5 {
                d.dst_gpr = Some(m.reg);
            }
            Ok(d)
        }

        _ => Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "unlisted_0f",
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_0f38(
    code: &[u8],
    pos: usize,
    start: usize,
    op3: u8,
    _rex_w: bool,
    rex_r: u8,
    rex_x: u8,
    rex_b: u8,
) -> Result<DecodedInst, VerifyError> {
    // Reject VMX/invpcid/system 0F 38 opcodes.
    if matches!(op3, 0x80..=0x82 | 0xF8 | 0xF9) {
        return Err(VerifyError::ForbiddenOpcode {
            offset: start,
            mnemonic: "0f38_sys",
        });
    }
    let is_write = op3 == 0xF1; // `movbe m, r`
    let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, is_write, 0)?;
    let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
    d.mem = m.mem;
    if matches!(op3, 0xF0 | 0xF6) {
        d.dst_gpr = Some(m.reg); // `movbe r, m`, `adcx`/`adox`
    }
    Ok(d)
}

fn decode_0f3a(
    code: &[u8],
    pos: usize,
    start: usize,
    op3: u8,
    rex_r: u8,
    rex_x: u8,
    rex_b: u8,
) -> Result<DecodedInst, VerifyError> {
    // `pextrb`/`pextrw`/`pextrd`/`pextrq` (0x14..=0x17) write to r/m (GPR or mem).
    let is_pextr = matches!(op3, 0x14..=0x17);
    let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, is_pextr, 1)?;
    let total = (pos - start) + m.extra_bytes + 1;
    if start + total > code.len() {
        return Err(VerifyError::InvalidInstruction {
            offset: start,
            reason: "truncated 0F 3A imm8",
        });
    }
    let mut d = DecodedInst::simple(total, FlowKind::Fallthrough);
    d.mem = m.mem;
    if is_pextr {
        d.dst_gpr = m.rm_reg;
    }
    Ok(d)
}

fn decode_vex(code: &[u8], pos: usize, start: usize) -> Result<DecodedInst, VerifyError> {
    let lead = code[pos];
    let (map, rex_r, rex_x, rex_b, opcode_pos) = if lead == 0xC5 {
        let b1 = read_u8(code, pos + 1, start)?;
        let r = (!b1 >> 7) & 1;
        (1u8, r, 0u8, 0u8, pos + 2)
    } else {
        let b1 = read_u8(code, pos + 1, start)?;
        let b2 = read_u8(code, pos + 2, start)?;
        let r = (!b1 >> 7) & 1;
        let x = (!b1 >> 6) & 1;
        let b = (!b1 >> 5) & 1;
        let mmmmm = b1 & 0x1F;
        let _ = b2;
        if !(1..=3).contains(&mmmmm) {
            return Err(VerifyError::InvalidInstruction {
                offset: start,
                reason: "invalid VEX opcode map",
            });
        }
        (mmmmm, r, x, b, pos + 3)
    };

    let op = read_u8(code, opcode_pos, start)?;
    let modrm_pos = opcode_pos + 1;

    // `vzeroupper` / `vzeroall` (`C5 .. 77`).
    if map == 1 && op == 0x77 {
        return Ok(DecodedInst::simple(
            opcode_pos + 1 - start,
            FlowKind::Fallthrough,
        ));
    }

    let has_imm8 = match map {
        3 => true, // 0F 3A always has imm8 (including `rorx`, `vpermq`, `vpblend*`, `vround*`)
        1 => matches!(op, 0x70..=0x73 | 0xC2 | 0xC4 | 0xC5 | 0xC6),
        2 => false,
        _ => unreachable!(),
    };
    let imm_bytes = usize::from(has_imm8);
    let is_write = match map {
        1 => matches!(
            op,
            0x11 | 0x13 | 0x17 | 0x29 | 0x2B | 0x7E | 0x7F | 0xD6 | 0xE7
        ),
        2 => matches!(op, 0x2E | 0x2F | 0x8E), // vmaskmov*
        3 => matches!(op, 0x14..=0x17 | 0x19 | 0x39), // vpextr* / vextract*
        _ => false,
    };
    let m = decode_modrm(
        code, modrm_pos, start, rex_r, rex_x, rex_b, is_write, imm_bytes,
    )?;
    let total = (modrm_pos - start) + m.extra_bytes + imm_bytes;
    if start + total > code.len() {
        return Err(VerifyError::InvalidInstruction {
            offset: start,
            reason: "truncated VEX imm8",
        });
    }
    let mut d = DecodedInst::simple(total, FlowKind::Fallthrough);
    d.mem = m.mem;

    // Track GPR destination for BMI1/BMI2 (`andn`, `bextr`, `blsi`, `blsmsk`,
    // `blsr`, `bzhi`, `mulx`, `pdep`, `pext`, `rorx`, `sarx`, `shlx`, `shrx`)
    // and VEX xmm->gpr moves/converts.
    match map {
        1 => {
            if matches!(op, 0x2C | 0x2D | 0x50 | 0xC5 | 0xD7) {
                d.dst_gpr = Some(m.reg);
            } else if op == 0x7E {
                d.dst_gpr = m.rm_reg;
            }
        }
        2 => {
            // BMI1/BMI2 GPR ops live in map 2 (`0F 38`): `F2`..`F7` (`andn`, `bextr`,
            // `blsi`/`blsmsk`/`blsr` [dst=vvvv], `bzhi`, `mulx`, `pdep`, `pext`, `shlx`/`sarx`/`shrx`).
            if matches!(op, 0xF2 | 0xF5 | 0xF6 | 0xF7) {
                d.dst_gpr = Some(m.reg);
                if op == 0xF6 && lead == 0xC4 {
                    let vvvv = (!code[pos + 2] >> 3) & 0x0F;
                    d.extra_written_gprs |= 1u16 << vvvv;
                }
            } else if op == 0xF3 && lead == 0xC4 {
                let vvvv = (!code[pos + 2] >> 3) & 0x0F;
                d.dst_gpr = Some(vvvv);
            }
        }
        3 => {
            if op == 0xF0 {
                d.dst_gpr = Some(m.reg); // `rorx`
            } else if matches!(op, 0x14..=0x17) {
                d.dst_gpr = m.rm_reg; // `vpextr*`
            }
        }
        _ => {}
    }
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x64::{Asm, Cc, Reg};

    fn meta(mode: VerifyMode, entries: &[usize]) -> VerifyMetadata<'_> {
        VerifyMetadata {
            mode,
            entry_offsets: entries,
            trap_pcs: &[],
            stack_map_pcs: &[],
            handler_pcs: &[],
            trusted_trampoline_end: 0,
        }
    }

    #[test]
    fn accepts_valid_pic_and_br_table_code() {
        let mut asm = Asm::with_capacity(128);
        let entry = asm.label();
        let def_lbl = asm.label();
        let case0 = asm.label();
        let case1 = asm.label();
        let tbl = asm.label();

        asm.bind(entry);
        asm.mov_ri32(Reg::Rcx, 2);
        asm.cmp_rr32(Reg::Rax, Reg::Rcx);
        asm.jcc(Cc::Ae, def_lbl);
        asm.lea_rip(Reg::R10, tbl);
        asm.load_s32_scaled4(Reg::R11, Reg::R10, Reg::Rax);
        asm.add_rr64(Reg::R10, Reg::R11);
        asm.jmp_r(Reg::R10);
        asm.bind(tbl);
        asm.emit_jump_table_entry(tbl, case0);
        asm.emit_jump_table_entry(tbl, case1);

        asm.bind(case0);
        asm.mov_ri32(Reg::Rax, 10);
        asm.ret();

        asm.bind(case1);
        asm.mov_ri32(Reg::Rax, 20);
        asm.ret();

        asm.bind(def_lbl);
        asm.mov_ri32(Reg::Rax, 30);
        asm.ret();

        let bytes = asm.try_into_bytes().expect("assemble");
        let stats = verify_x64_v3(&bytes, &meta(VerifyMode::T1Strict, &[0])).expect("verify");
        assert_eq!(stats.verified_jump_tables, 1);
        assert!(stats.verified_instructions >= 10);
    }

    #[test]
    fn rejects_syscall_int_hlt_segment_override_and_evex() {
        // `syscall` (0F 05)
        assert!(matches!(
            verify_x64_v3(&[0x0F, 0x05, 0xC3], &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::ForbiddenOpcode {
                mnemonic: "syscall",
                ..
            })
        ));
        // `int 0x80` (CD 80)
        assert!(matches!(
            verify_x64_v3(&[0xCD, 0x80, 0xC3], &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::ForbiddenOpcode {
                mnemonic: "int",
                ..
            })
        ));
        // reachable `int3` (CC)
        assert!(matches!(
            verify_x64_v3(&[0xCC], &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::ForbiddenOpcode {
                mnemonic: "int3",
                ..
            })
        ));
        // `hlt` (F4)
        assert!(matches!(
            verify_x64_v3(&[0xF4], &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::ForbiddenOpcode {
                mnemonic: "hlt",
                ..
            })
        ));
        // `fs:` segment override (64 48 8B 04 25 ...)
        assert!(matches!(
            verify_x64_v3(&[0x64, 0x90, 0xC3], &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::ForbiddenPrefix { prefix: 0x64, .. })
        ));
        // EVEX prefix (62 ...)
        assert!(matches!(
            verify_x64_v3(
                &[0x62, 0xF1, 0x7C, 0x48, 0x28, 0xC0, 0xC3],
                &meta(VerifyMode::Universal, &[0])
            ),
            Err(VerifyError::ForbiddenOpcode {
                mnemonic: "evex/avx512",
                ..
            })
        ));
    }

    #[test]
    fn rejects_overlapping_gadget_branch_oob_and_rip_write() {
        // Overlapping instruction: `mov eax, 0x050f9090` (B8 90 90 0F 05) + `jmp -4` (EB FA)
        // Jump lands mid-immediate at byte 1 (`90 90 0F 05` = nop; nop; syscall)!
        let gadget = [0xB8, 0x90, 0x90, 0x0F, 0x05, 0xEB, 0xFA];
        assert!(matches!(
            verify_x64_v3(&gadget, &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::OverlappingInstruction { .. })
        ));

        // Direct branch out of bounds: `jmp +0x70`
        let oob = [0xEB, 0x70, 0xC3];
        assert!(matches!(
            verify_x64_v3(&oob, &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::BranchOutOfBounds { .. })
        ));

        // RIP-relative write: `mov [rip + 0], eax` (`89 05 00 00 00 00; ret`)
        let rip_write = [0x89, 0x05, 0x00, 0x00, 0x00, 0x00, 0xC3];
        assert!(matches!(
            verify_x64_v3(&rip_write, &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::ForbiddenRipRelativeWrite { .. })
        ));

        // Indirect jmp through RIP-relative memory (`FF 25 00 00 00 00`)
        let rip_jmp = [0xFF, 0x25, 0x00, 0x00, 0x00, 0x00];
        assert!(matches!(
            verify_x64_v3(&rip_jmp, &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::ForbiddenIndirectControl { .. })
        ));
    }

    #[test]
    fn t1_strict_rejects_pinned_reg_clobber_and_unverified_write() {
        // Clobbering `rbx` with `xor ebx, ebx; ret` (`31 DB C3`)
        assert!(matches!(
            verify_x64_v3(&[0x31, 0xDB, 0xC3], &meta(VerifyMode::T1Strict, &[0])),
            Err(VerifyError::SfiPinnedRegViolation { reg: 3, .. })
        ));
        // Clobbering `r12` with `mov r12d, 1; ret` (`41 BC 01 00 00 00 C3`)
        assert!(matches!(
            verify_x64_v3(
                &[0x41, 0xBC, 0x01, 0x00, 0x00, 0x00, 0xC3],
                &meta(VerifyMode::T1Strict, &[0])
            ),
            Err(VerifyError::SfiPinnedRegViolation { reg: 12, .. })
        ));
        // Arbitrary write to guest-controlled `rax`: `mov [rax], ecx; ret` (`89 08 C3`)
        assert!(matches!(
            verify_x64_v3(&[0x89, 0x08, 0xC3], &meta(VerifyMode::T1Strict, &[0])),
            Err(VerifyError::SfiUnverifiedWrite { base_reg: 0, .. })
        ));
        // Valid write via `rbx`-derived pointer: `mov rax, [rbx + 16]; mov [rax], ecx; ret`
        let valid = [0x48, 0x8B, 0x43, 0x10, 0x89, 0x08, 0xC3];
        verify_x64_v3(&valid, &meta(VerifyMode::T1Strict, &[0])).expect("derived write allowed");
    }

    #[test]
    fn rejects_misaligned_trap_and_stack_map_metadata() {
        // `mov eax, 1; ret` = `B8 01 00 00 00 C3` (instruction starts at 0 and 5).
        let code = [0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3];
        let bad_meta = VerifyMetadata {
            mode: VerifyMode::Universal,
            entry_offsets: &[0],
            trap_pcs: &[2], // interior byte!
            stack_map_pcs: &[],
            handler_pcs: &[],
            trusted_trampoline_end: 0,
        };
        assert!(matches!(
            verify_x64_v3(&code, &bad_meta),
            Err(VerifyError::MetadataMisaligned {
                kind: "trap",
                offset: 2
            })
        ));
    }
}
