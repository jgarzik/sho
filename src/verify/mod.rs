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
//!      `rbx` (`VmCtx`), or a register proven derived from `rbx`/`r12`/`rbp`/`rsp`
//!      within the current basic block.

mod decode;

use std::fmt;

use self::decode::{DecodedInst, FlowKind, MemAccess, decode_one};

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
        opcode: u8,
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
            Self::ForbiddenOpcode {
                offset,
                mnemonic,
                opcode,
            } => write!(
                f,
                "forbidden x86-64 opcode `{mnemonic}` ({opcode:#04x}) at +{offset:#x}"
            ),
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
            Self::SfiUnverifiedWrite { offset, base_reg } => write!(
                f,
                "SFI unverified memory write through r{base_reg} at +{offset:#x}"
            ),
            Self::MetadataOutOfBounds { kind, offset } => {
                write!(f, "{kind} offset +{offset:#x} out of code bounds")
            }
            Self::MetadataMisaligned { kind, offset } => write!(
                f,
                "{kind} offset +{offset:#x} does not land on a verified instruction"
            ),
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

pub(super) const REG_RBX: u8 = 3;
pub(super) const REG_RSP: u8 = 4;
pub(super) const REG_RBP: u8 = 5;
pub(super) const REG_R12: u8 = 12;

const SFI_ROOTS: u16 =
    (1u16 << REG_RBX) | (1u16 << REG_R12) | (1u16 << REG_RBP) | (1u16 << REG_RSP);
const VMCTX_ROOT: u16 = 1u16 << REG_RBX;

struct PendingJumpTable {
    jt_off: usize,
    inferred_count: Option<usize>,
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
    let mut sorted_entries: Vec<usize> = Vec::with_capacity(meta.entry_offsets.len());

    for &off in meta.entry_offsets {
        if off >= code.len() {
            return Err(VerifyError::MetadataOutOfBounds {
                kind: "entry",
                offset: off,
            });
        }
        worklist.push(off);
        sorted_entries.push(off);
    }
    sorted_entries.sort_unstable();
    sorted_entries.dedup();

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
    let mut recent: Vec<(usize, DecodedInst)> = Vec::with_capacity(32);
    let mut pending_jts: Vec<PendingJumpTable> = Vec::new();

    loop {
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
            let mut sfi_derived: u16 = SFI_ROOTS;
            let mut vmctx_derived: u16 = VMCTX_ROOT;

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
                if byte_map[pc] >= 2 {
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
                    check_t1_sfi(pc, &inst, &mut sfi_derived, &mut vmctx_derived)?;
                }

                recent.push((pc, inst));
                if recent.len() > 28 {
                    recent.remove(0);
                }

                match inst.flow {
                    FlowKind::Fallthrough => pc = next_pc,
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
                        sfi_derived = SFI_ROOTS;
                        vmctx_derived = VMCTX_ROOT;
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
                        sfi_derived = SFI_ROOTS;
                        vmctx_derived = VMCTX_ROOT;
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
                            && let Some(pjt) = detect_jump_table(next_pc, jmp_reg, &recent)
                        {
                            pending_jts.push(pjt);
                        }
                        break;
                    }
                    FlowKind::Return | FlowKind::Trap => break,
                }
            }
        }

        // Process deferred jump tables once direct CFG blocks have populated `byte_map`.
        let Some(pjt) = pending_jts.pop() else {
            break;
        };
        let jt_targets = resolve_jump_table(code, &pjt, &mut byte_map, &sorted_entries)?;
        stats.verified_jump_tables += 1;
        for t in jt_targets {
            if byte_map[t] >= 2 {
                return Err(VerifyError::OverlappingInstruction { offset: t });
            }
            if byte_map[t] == 0 {
                worklist.push(t);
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
    if byte_map[t] >= 2 {
        return Err(VerifyError::OverlappingInstruction { offset: t });
    }
    Ok(t)
}

fn check_t1_sfi(
    pc: usize,
    inst: &DecodedInst,
    sfi_derived: &mut u16,
    vmctx_derived: &mut u16,
) -> Result<(), VerifyError> {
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
                        index: None,
                        is_write: false,
                        ..
                    } => (*vmctx_derived & (1u16 << base)) != 0,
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

    if inst.extra_written_gprs != 0 {
        *sfi_derived &= !inst.extra_written_gprs;
        *vmctx_derived &= !inst.extra_written_gprs;
    }
    if let Some(dst) = inst.dst_gpr {
        let derives_sfi = if inst.is_mov64_load {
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
        } else if inst.is_addsub64_imm {
            (*sfi_derived & (1u16 << dst)) != 0
        } else {
            false
        };
        if derives_sfi {
            *sfi_derived |= 1u16 << dst;
        } else {
            *sfi_derived &= !(1u16 << dst);
        }

        // Track pointers derived strictly from trusted `VmCtx` (`rbx`, never
        // from untrusted linear memory `r12` or stack `rbp`/`rsp`).
        let derives_vmctx = if inst.is_mov64_load {
            matches!(
                inst.mem,
                MemAccess::Reg {
                    base,
                    is_write: false,
                    ..
                } if (*vmctx_derived & (1u16 << base)) != 0
            )
        } else if let Some(src) = inst.mov64_src_gpr {
            (*vmctx_derived & (1u16 << src)) != 0
        } else if inst.is_lea_reg {
            matches!(
                inst.mem,
                MemAccess::Reg { base, .. } if (*vmctx_derived & (1u16 << base)) != 0
            )
        } else if let Some((a, b)) = inst.add64_regs {
            ((*vmctx_derived & (1u16 << a)) != 0) || ((*vmctx_derived & (1u16 << b)) != 0)
        } else if inst.is_addsub64_imm {
            (*vmctx_derived & (1u16 << dst)) != 0
        } else {
            false
        };
        if derives_vmctx {
            *vmctx_derived |= 1u16 << dst;
        } else {
            *vmctx_derived &= !(1u16 << dst);
        }
    }
    *sfi_derived |= SFI_ROOTS;
    *vmctx_derived |= VMCTX_ROOT;
    Ok(())
}

/// Recognizes the T1/Cranelift 4-instruction jump-table sequence:
/// `lea tmp1, [rip + jt_off]; movsxd tmp2, dword [tmp1 + idx*4]; add tmp1, tmp2; jmp tmp1`.
fn detect_jump_table(
    jt_off: usize,
    jmp_reg: u8,
    recent: &[(usize, DecodedInst)],
) -> Option<PendingJumpTable> {
    if recent.len() < 4 {
        return None;
    }
    let n = recent.len();
    let (_, i_lea) = recent[n - 4];
    let (_, i_mov) = recent[n - 3];
    let (_, i_add) = recent[n - 2];

    if !i_lea.is_lea_rip || i_lea.dst_gpr != Some(jmp_reg) {
        return None;
    }
    let MemAccess::RipRel {
        target: lea_tgt, ..
    } = i_lea.mem
    else {
        return None;
    };
    if lea_tgt != jt_off as i64 || !i_mov.is_movsxd_scaled4 {
        return None;
    }
    let tmp2 = i_mov.dst_gpr?;
    let MemAccess::Reg { base, scale: 4, .. } = i_mov.mem else {
        return None;
    };
    if base != jmp_reg {
        return None;
    }
    let (a, b) = i_add.add64_regs?;
    if i_add.dst_gpr != Some(jmp_reg)
        || !((a == jmp_reg && b == tmp2) || (b == jmp_reg && a == tmp2))
    {
        return None;
    }

    // Match the preceding bounds check:
    // - Cranelift: `mov size_reg, N; ...; cmp idx_reg, size_reg; cmovb ...` -> `N + 1` entries
    //   (table includes `default_target` at slot `N`).
    // - T1: `mov rcx, N; cmp rax, rcx; jae default` -> `N` entries.
    // - Direct `cmp r, N` -> `N` (or `N + 1` with `cmov` / `ja` / `jbe` AFTER `cmp`).
    let prefix = &recent[..n - 4];
    let mut inferred_count: Option<usize> = None;

    for i in (0..prefix.len()).rev() {
        let (_, d) = prefix[i];
        let after_cmp = &prefix[i + 1..];
        let has_cmov = after_cmp.iter().any(|(_, ad)| ad.is_cmov);
        let has_ja = after_cmp.iter().any(|(_, ad)| ad.is_ja_or_jbe);
        if let Some(v) = d.cmp_imm {
            let cnt = if has_cmov || has_ja {
                v.saturating_add(1) as usize
            } else {
                v as usize
            };
            inferred_count = Some(cnt);
            break;
        }
        if let Some((r1, r2)) = d.cmp_rr_regs {
            // Track live unmodified candidates `(r1, r2)` backwards from `cmp`
            // so a stale earlier `mov_imm` into an overwritten register is ignored.
            let mut live_r1 = true;
            let mut live_r2 = true;
            let mut found = None;
            for (_, md) in prefix[..i].iter().rev() {
                if let Some((mr, mv)) = md.mov_imm_reg
                    && ((live_r1 && mr == r1) || (live_r2 && mr == r2))
                {
                    found = Some(mv);
                    break;
                }
                if let Some(dg) = md.dst_gpr {
                    if dg == r1 {
                        live_r1 = false;
                    }
                    if dg == r2 {
                        live_r2 = false;
                    }
                }
                if (md.extra_written_gprs & (1u16 << r1)) != 0 {
                    live_r1 = false;
                }
                if (md.extra_written_gprs & (1u16 << r2)) != 0 {
                    live_r2 = false;
                }
                if !live_r1 && !live_r2 {
                    break;
                }
            }
            if let Some(v) = found {
                let cnt = if has_cmov || has_ja {
                    v.saturating_add(1) as usize
                } else {
                    v as usize
                };
                inferred_count = Some(cnt);
                break;
            }
        }
    }

    Some(PendingJumpTable {
        jt_off,
        inferred_count,
    })
}

fn resolve_jump_table(
    code: &[u8],
    pjt: &PendingJumpTable,
    byte_map: &mut [u8],
    sorted_entries: &[usize],
) -> Result<Vec<usize>, VerifyError> {
    let jt_off = pjt.jt_off;
    let func_end = match sorted_entries.binary_search(&jt_off) {
        Ok(i) | Err(i) => sorted_entries
            .get(i)
            .copied()
            .filter(|&e| e > jt_off)
            .unwrap_or(code.len()),
    };
    let func_start = match sorted_entries.binary_search(&jt_off) {
        Ok(i) => sorted_entries[i],
        Err(i) if i > 0 => sorted_entries[i - 1],
        Err(_) => 0,
    };

    let max_possible = (func_end.saturating_sub(jt_off)) / 4;
    if let Some(cnt) = pjt.inferred_count {
        if cnt == 0 || cnt > max_possible {
            return Err(VerifyError::InvalidJumpTable {
                offset: jt_off,
                reason: "jump table size exceeds enclosing function bounds",
            });
        }
        let table_end = jt_off + cnt * 4;
        if byte_map[jt_off..table_end].iter().any(|&b| b != 0) {
            return Err(VerifyError::InvalidJumpTable {
                offset: jt_off,
                reason: "jump table data overlaps verified code or another table",
            });
        }
        let mut targets = Vec::with_capacity(cnt);
        for i in 0..cnt {
            let pos = jt_off + i * 4;
            let rel = i32::from_le_bytes([code[pos], code[pos + 1], code[pos + 2], code[pos + 3]]);
            let tgt = (jt_off as i64) + i64::from(rel);
            if tgt < (func_start as i64) || (tgt as usize) >= func_end {
                return Err(VerifyError::InvalidJumpTable {
                    offset: jt_off,
                    reason: "jump table entry targets outside enclosing function",
                });
            }
            let t = tgt as usize;
            if t >= jt_off && t < table_end {
                return Err(VerifyError::InvalidJumpTable {
                    offset: jt_off,
                    reason: "jump table entry points into table data",
                });
            }
            targets.push(t);
        }
        byte_map[jt_off..table_end].fill(3);
        return Ok(targets);
    }

    // Fallback when `mov size_reg, N` was hoisted to a dominating preheader block:
    // scan consecutive `rel32` entries bounded strictly by `[func_start, func_end)`,
    // existing decoded instructions (`byte_map`), `0xCC` padding, and earliest forward target.
    let mut min_forward_end = func_end;
    let mut targets = Vec::new();
    let mut i = 0usize;
    while jt_off + i * 4 + 4 <= min_forward_end {
        let pos = jt_off + i * 4;
        if byte_map[pos..pos + 4].iter().any(|&b| b != 0) || code[pos..pos + 4] == [0xCC; 4] {
            break;
        }
        let rel = i32::from_le_bytes([code[pos], code[pos + 1], code[pos + 2], code[pos + 3]]);
        let tgt = (jt_off as i64) + i64::from(rel);
        if tgt < (func_start as i64) || (tgt as usize) >= func_end {
            break;
        }
        let t = tgt as usize;
        if t == jt_off {
            return Err(VerifyError::InvalidJumpTable {
                offset: jt_off,
                reason: "jump table entry points into table start",
            });
        }
        if t > jt_off && t < min_forward_end {
            min_forward_end = t;
            if pos + 4 > min_forward_end {
                break;
            }
        }
        targets.push(t);
        i += 1;
    }
    if targets.is_empty() {
        return Err(VerifyError::InvalidJumpTable {
            offset: jt_off,
            reason: "empty or unresolvable jump table",
        });
    }
    let table_end = jt_off + targets.len() * 4;
    for &t in &targets {
        if t >= jt_off && t < table_end {
            return Err(VerifyError::InvalidJumpTable {
                offset: jt_off,
                reason: "jump table entry points into table data",
            });
        }
    }
    byte_map[jt_off..table_end].fill(3);
    Ok(targets)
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
        assert!(matches!(
            verify_x64_v3(&[0x0F, 0x05, 0xC3], &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::ForbiddenOpcode {
                mnemonic: "syscall",
                ..
            })
        ));
        assert!(matches!(
            verify_x64_v3(&[0xCD, 0x80, 0xC3], &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::ForbiddenOpcode {
                mnemonic: "int",
                ..
            })
        ));
        assert!(matches!(
            verify_x64_v3(&[0xCC], &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::ForbiddenOpcode {
                mnemonic: "int3",
                ..
            })
        ));
        assert!(matches!(
            verify_x64_v3(&[0xF4], &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::ForbiddenOpcode {
                mnemonic: "hlt",
                ..
            })
        ));
        assert!(matches!(
            verify_x64_v3(&[0x64, 0x90, 0xC3], &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::ForbiddenPrefix { prefix: 0x64, .. })
        ));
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
        let gadget = [0xB8, 0x90, 0x90, 0x0F, 0x05, 0xEB, 0xFA];
        assert!(matches!(
            verify_x64_v3(&gadget, &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::OverlappingInstruction { .. })
        ));

        let oob = [0xEB, 0x70, 0xC3];
        assert!(matches!(
            verify_x64_v3(&oob, &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::BranchOutOfBounds { .. })
        ));

        let rip_write = [0x89, 0x05, 0x00, 0x00, 0x00, 0x00, 0xC3];
        assert!(matches!(
            verify_x64_v3(&rip_write, &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::ForbiddenRipRelativeWrite { .. })
        ));

        let rip_jmp = [0xFF, 0x25, 0x00, 0x00, 0x00, 0x00];
        assert!(matches!(
            verify_x64_v3(&rip_jmp, &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::ForbiddenIndirectControl { .. })
        ));
    }

    #[test]
    fn t1_strict_rejects_pinned_reg_clobber_and_unverified_write() {
        assert!(matches!(
            verify_x64_v3(&[0x31, 0xDB, 0xC3], &meta(VerifyMode::T1Strict, &[0])),
            Err(VerifyError::SfiPinnedRegViolation { reg: 3, .. })
        ));
        assert!(matches!(
            verify_x64_v3(
                &[0x41, 0xBC, 0x01, 0x00, 0x00, 0x00, 0xC3],
                &meta(VerifyMode::T1Strict, &[0])
            ),
            Err(VerifyError::SfiPinnedRegViolation { reg: 12, .. })
        ));
        assert!(matches!(
            verify_x64_v3(&[0x89, 0x08, 0xC3], &meta(VerifyMode::T1Strict, &[0])),
            Err(VerifyError::SfiUnverifiedWrite { base_reg: 0, .. })
        ));
        let valid = [0x48, 0x8B, 0x43, 0x10, 0x89, 0x08, 0xC3];
        verify_x64_v3(&valid, &meta(VerifyMode::T1Strict, &[0])).expect("derived write allowed");

        // `49 90` is `xchg r8, rax` (NOT `nop`); it must clear `rax` from `sfi_derived`.
        let xchg_r8_rax_write = [0x48, 0x8B, 0x43, 0x10, 0x49, 0x90, 0x89, 0x08, 0xC3];
        assert!(matches!(
            verify_x64_v3(&xchg_r8_rax_write, &meta(VerifyMode::T1Strict, &[0])),
            Err(VerifyError::SfiUnverifiedWrite { base_reg: 0, .. })
        ));

        // Reloading `rbx` from `[r12]` (untrusted linear memory) MUST be rejected.
        let reload_rbx_from_r12 = [0x49, 0x8B, 0x1C, 0x24, 0xC3];
        assert!(matches!(
            verify_x64_v3(&reload_rbx_from_r12, &meta(VerifyMode::T1Strict, &[0])),
            Err(VerifyError::SfiPinnedRegViolation { reg: 3, .. })
        ));

        // `F2 0F 38 F1 D8` (`crc32 ebx, eax`) clobbers pinned `rbx` and must fail `T1Strict`.
        let crc32_rbx = [0xF2, 0x0F, 0x38, 0xF1, 0xD8, 0xC3];
        assert!(matches!(
            verify_x64_v3(&crc32_rbx, &meta(VerifyMode::T1Strict, &[0])),
            Err(VerifyError::SfiPinnedRegViolation { reg: 3, .. })
        ));
    }

    #[test]
    fn rejects_prefix_desync_smuggling_maskmov_and_vex_kmov() {
        // `66 48 68` consumes a 4-byte immediate on x86-64 (REX.W overrides 0x66);
        // smuggling `0F 05` (`syscall`) after it must be caught by the verifier.
        let smuggled_syscall = [0x66, 0x48, 0x68, 0x00, 0x00, 0xEB, 0x02, 0x0F, 0x05, 0xC3];
        assert!(matches!(
            verify_x64_v3(&smuggled_syscall, &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::ForbiddenOpcode { .. })
        ));

        // `0x66` operand-size override on near branches/calls/ret must be rejected.
        let pfx66_call = [0x66, 0xE8, 0x00, 0x00, 0x00, 0x00, 0xC3];
        assert!(matches!(
            verify_x64_v3(&pfx66_call, &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::ForbiddenPrefix { prefix: 0x66, .. })
        ));

        // `66 0F F7 C0` (`maskmovdqu`, implicit `[rdi]` write) must be rejected.
        let maskmov = [0x66, 0x0F, 0xF7, 0xC0, 0xC3];
        assert!(matches!(
            verify_x64_v3(&maskmov, &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::ForbiddenOpcode { .. })
        ));

        // `C5 F8 91 05 00 00 00 00` (`kmovw [rip+0], k0`) must be rejected.
        let kmovw_rip = [0xC5, 0xF8, 0x91, 0x05, 0x00, 0x00, 0x00, 0x00, 0xC3];
        assert!(matches!(
            verify_x64_v3(&kmovw_rip, &meta(VerifyMode::Universal, &[0])),
            Err(VerifyError::ForbiddenOpcode { .. })
        ));

        // `VEX.F3.0F 7E` (`vmovq xmm0, [rip+0]`) is a LOAD (pp=2) and must be accepted.
        let vmovq_rip_load = [0xC5, 0xFA, 0x7E, 0x05, 0x00, 0x00, 0x00, 0x00, 0xC3];
        verify_x64_v3(&vmovq_rip_load, &meta(VerifyMode::Universal, &[0]))
            .expect("vmovq RIP-relative load must be allowed");
    }

    #[test]
    fn rejects_misaligned_trap_and_stack_map_metadata() {
        let code = [0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3];
        let bad_meta = VerifyMetadata {
            mode: VerifyMode::Universal,
            entry_offsets: &[0],
            trap_pcs: &[2],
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
