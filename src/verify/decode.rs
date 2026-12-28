//! Pure-Rust x86-64-v3 instruction decoder for [`super::verify_x64_v3`].

use crate::verify::{REG_RBP, REG_RSP, VerifyError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MemAccess {
    None,
    RipRel {
        target: i64,
        is_write: bool,
    },
    AbsDisp32 {
        is_write: bool,
    },
    Reg {
        base: u8,
        index: Option<u8>,
        scale: u8,
        disp: i32,
        is_write: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FlowKind {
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
pub(super) struct DecodedInst {
    pub len: usize,
    pub flow: FlowKind,
    pub mem: MemAccess,
    pub dst_gpr: Option<u8>,
    pub is_lea_rip: bool,
    pub is_mov64_load: bool,
    pub mov64_src_gpr: Option<u8>,
    pub is_movsxd_scaled4: bool,
    pub add64_regs: Option<(u8, u8)>,
    pub is_addsub64_imm: bool,
    pub is_lea_reg: bool,
    pub cmp_imm: Option<u32>,
    pub cmp_rr_regs: Option<(u8, u8)>,
    pub mov_imm_reg: Option<(u8, u32)>,
    pub is_cmov: bool,
    pub is_cmova: bool,
    pub is_ja_or_jbe: bool,
    pub writes_zext32: bool,
    pub is_imm64_lt_8g: bool,
    pub is_valid_rbp_write: bool,
    pub is_valid_rsp_write: bool,
    pub rip_load_bytes: u8,
    pub extra_written_gprs: u16,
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
            is_addsub64_imm: false,
            is_lea_reg: false,
            cmp_imm: None,
            cmp_rr_regs: None,
            mov_imm_reg: None,
            is_cmov: false,
            is_cmova: false,
            is_ja_or_jbe: false,
            writes_zext32: false,
            is_imm64_lt_8g: false,
            is_valid_rbp_write: false,
            is_valid_rsp_write: false,
            rip_load_bytes: 0,
            extra_written_gprs: 0,
        }
    }
}

/// Maps an 8-bit x86-64 register encoding to the underlying 64-bit GPR index.
///
/// Without a REX prefix, encodings `4..=7` address the high-byte registers
/// `ah`, `ch`, `dh`, `bh` (bits 8..15 of `rax`, `rcx`, `rdx`, `rbx`) rather
/// than `spl`, `bpl`, `sil`, `dil`.
#[inline]
const fn gpr8(raw: u8, has_rex: bool) -> u8 {
    if !has_rex && raw >= 4 && raw <= 7 {
        raw - 4
    } else {
        raw
    }
}

fn read_u64(code: &[u8], pos: usize, start: usize) -> Result<u64, VerifyError> {
    if pos + 8 > code.len() {
        return Err(VerifyError::InvalidInstruction {
            offset: start,
            reason: "truncated imm64",
        });
    }
    Ok(u64::from_le_bytes([
        code[pos],
        code[pos + 1],
        code[pos + 2],
        code[pos + 3],
        code[pos + 4],
        code[pos + 5],
        code[pos + 6],
        code[pos + 7],
    ]))
}

struct ModRmInfo {
    reg: u8,
    rm_reg: Option<u8>,
    mem: MemAccess,
    extra_bytes: usize,
}

#[inline]
fn err_op(offset: usize, mnemonic: &'static str, opcode: u8) -> Result<DecodedInst, VerifyError> {
    Err(VerifyError::ForbiddenOpcode {
        offset,
        mnemonic,
        opcode,
    })
}

#[inline]
fn err_inv(offset: usize, reason: &'static str) -> Result<DecodedInst, VerifyError> {
    Err(VerifyError::InvalidInstruction { offset, reason })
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
            (0u8, idx, sc, false, true, 4usize)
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

pub(super) fn decode_one(code: &[u8], start: usize) -> Result<DecodedInst, VerifyError> {
    let mut pos = start;
    let mut pfx_66 = false;
    let mut pfx_f2 = false;
    let mut pfx_f3 = false;
    let mut pfx_lock = false;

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
    if first == 0x62 {
        return err_op(start, "evex/avx512", first);
    }

    if (first == 0xC4 || first == 0xC5) && !pfx_66 && !pfx_f2 && !pfx_f3 && !pfx_lock {
        let inst = decode_vex(code, pos, start)?;
        if inst.len > 15 {
            return err_inv(start, "instruction exceeds 15 bytes");
        }
        return Ok(inst);
    }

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
            decode_0f38(code, pos, start, op3, pfx_f2, rex_r, rex_x, rex_b)?
        } else if op2 == 0x3A {
            let op3 = read_u8(code, pos, start)?;
            pos += 1;
            decode_0f3a(code, pos, start, op3, rex_r, rex_x, rex_b)?
        } else {
            decode_0f(
                code, pos, start, op2, pfx_66, pfx_f2, pfx_f3, has_rex, rex_w, rex_r, rex_x, rex_b,
            )?
        }
    } else {
        decode_primary(
            code, pos, start, op, pfx_66, pfx_f3, pfx_lock, has_rex, rex_w, rex_r, rex_x, rex_b,
        )?
    };

    if inst.len > 15 {
        return err_inv(start, "instruction exceeds 15 bytes");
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
    pfx_f3: bool,
    pfx_lock: bool,
    has_rex: bool,
    rex_w: bool,
    rex_r: u8,
    rex_x: u8,
    rex_b: u8,
) -> Result<DecodedInst, VerifyError> {
    let imm_sz = |w: bool, p66: bool| -> usize { if !w && p66 { 2 } else { 4 } };
    let is_32bit = !rex_w && !pfx_66;

    match op {
        0xCC => err_op(start, "int3", op),
        0xCD => err_op(start, "int", op),
        0xCE => err_op(start, "into", op),
        0xF1 => err_op(start, "int1", op),
        0xF4 => err_op(start, "hlt", op),
        0xFA => err_op(start, "cli", op),
        0xFB => err_op(start, "sti", op),
        0x6C..=0x6F | 0xE4..=0xE7 | 0xEC..=0xEF => err_op(start, "in/out", op),
        0x9A | 0xEA => err_op(start, "far_jmp/call", op),
        0xCA | 0xCB => err_op(start, "retf", op),
        0xCF => err_op(start, "iret", op),
        0xA0..=0xA3 => err_op(start, "moffs_abs", op),
        0xD4..=0xDF => err_op(start, "x87/bcd", op),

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
            let is_byte = (op & 1) == 0;
            let m = decode_modrm(
                code,
                pos,
                start,
                rex_r,
                rex_x,
                rex_b,
                dst_is_rm && !is_cmp,
                0,
            )?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            if matches!(m.mem, MemAccess::RipRel { .. }) {
                d.rip_load_bytes = if is_byte {
                    1
                } else if rex_w {
                    8
                } else if pfx_66 {
                    2
                } else {
                    4
                };
            }
            if !is_cmp {
                let raw_dst = if dst_is_rm { m.rm_reg } else { Some(m.reg) };
                d.dst_gpr = raw_dst.map(|r| if is_byte { gpr8(r, has_rex) } else { r });
                if !is_byte && is_32bit && d.dst_gpr.is_some() {
                    d.writes_zext32 = true;
                }
                // `xor r, r` zeroes `r` (`mov r, 0`).
                if (op == 0x31 || op == 0x33) && m.rm_reg == Some(m.reg) {
                    d.mov_imm_reg = Some((m.reg, 0));
                    if !pfx_66 {
                        d.writes_zext32 = true;
                    }
                }
            } else if let Some(rm) = m.rm_reg {
                d.cmp_rr_regs = Some((rm, m.reg));
            }
            if rex_w
                && (op == 0x01 || op == 0x03)
                && let Some(rm) = m.rm_reg
            {
                d.add64_regs = Some((rm, m.reg));
            }
            Ok(d)
        }

        0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C => {
            let imm = read_u8(code, pos, start)?;
            let mut d = DecodedInst::simple((pos - start) + 1, FlowKind::Fallthrough);
            if op != 0x3C {
                d.dst_gpr = Some(0);
            } else {
                d.cmp_imm = Some(u32::from(imm));
            }
            Ok(d)
        }
        0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D => {
            let isz = imm_sz(rex_w, pfx_66);
            if pos + isz > code.len() {
                return err_inv(start, "truncated alu imm");
            }
            let mut d = DecodedInst::simple((pos - start) + isz, FlowKind::Fallthrough);
            if op != 0x3D {
                d.dst_gpr = Some(0);
                if is_32bit {
                    d.writes_zext32 = true;
                }
            } else if isz == 4 {
                d.cmp_imm = Some(read_i32(code, pos, start)? as u32);
            }
            Ok(d)
        }

        0x50..=0x57 => Ok(DecodedInst::simple(pos - start, FlowKind::Fallthrough)),
        0x58..=0x5F => {
            let reg = (op & 7) | (rex_b << 3);
            let mut d = DecodedInst::simple(pos - start, FlowKind::Fallthrough);
            d.dst_gpr = Some(reg);
            if reg == REG_RBP {
                d.is_valid_rbp_write = true;
            }
            Ok(d)
        }

        0x63 => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = Some(m.reg);
            if matches!(m.mem, MemAccess::RipRel { .. }) {
                d.rip_load_bytes = 4;
            }
            if is_32bit {
                d.writes_zext32 = true;
            }
            if rex_w && matches!(m.mem, MemAccess::Reg { scale: 4, .. }) {
                d.is_movsxd_scaled4 = true;
            }
            Ok(d)
        }

        0x68 => {
            // In 64-bit mode `REX.W` overrides `0x66` on `push imm`, so `66 48 68`
            // consumes a 4-byte sign-extended immediate (matching `imm_sz`).
            let isz = imm_sz(rex_w, pfx_66);
            if pos + isz > code.len() {
                return err_inv(start, "truncated push imm");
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

        0x69 | 0x6B => {
            let isz = if op == 0x6B { 1 } else { imm_sz(rex_w, pfx_66) };
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, isz)?;
            let total = (pos - start) + m.extra_bytes + isz;
            if start + total > code.len() {
                return err_inv(start, "truncated imul imm");
            }
            let mut d = DecodedInst::simple(total, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = Some(m.reg);
            if is_32bit {
                d.writes_zext32 = true;
            }
            if matches!(m.mem, MemAccess::RipRel { .. }) {
                d.rip_load_bytes = if rex_w {
                    8
                } else if pfx_66 {
                    2
                } else {
                    4
                };
            }
            Ok(d)
        }

        0x70..=0x7F => {
            if pfx_66 {
                return Err(VerifyError::ForbiddenPrefix {
                    offset: start,
                    prefix: 0x66,
                });
            }
            let rel = read_i8(code, pos, start)?;
            let len = (pos - start) + 1;
            let mut d = DecodedInst::simple(
                len,
                FlowKind::CondJump((start + len) as i64 + i64::from(rel)),
            );
            d.is_ja_or_jbe = op == 0x76 || op == 0x77;
            Ok(d)
        }

        0x80 | 0x81 | 0x83 => {
            let is_byte = op == 0x80;
            let isz = if op == 0x81 { imm_sz(rex_w, pfx_66) } else { 1 };
            let subop = (read_u8(code, pos, start)? >> 3) & 7;
            let is_cmp = subop == 7;
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, !is_cmp, isz)?;
            let imm_pos = pos + m.extra_bytes;
            let total = (pos - start) + m.extra_bytes + isz;
            if start + total > code.len() {
                return err_inv(start, "truncated grp1 imm");
            }
            let mut d = DecodedInst::simple(total, FlowKind::Fallthrough);
            d.mem = m.mem;
            if is_cmp && matches!(m.mem, MemAccess::RipRel { .. }) {
                d.rip_load_bytes = if is_byte {
                    1
                } else if rex_w {
                    8
                } else if pfx_66 {
                    2
                } else {
                    4
                };
            }
            if !is_cmp {
                d.dst_gpr = m.rm_reg.map(|r| if is_byte { gpr8(r, has_rex) } else { r });
                if !is_byte && is_32bit && d.dst_gpr.is_some() {
                    d.writes_zext32 = true;
                }
                if rex_w && m.rm_reg.is_some() {
                    if subop == 0 || subop == 5 {
                        d.is_addsub64_imm = true;
                    }
                    if m.rm_reg == Some(REG_RSP) && matches!(subop, 0 | 4 | 5) {
                        d.is_valid_rsp_write = true;
                    }
                }
            } else if isz == 1 {
                let v = code[imm_pos] as i8;
                if v >= 0 {
                    d.cmp_imm = Some(v as u32);
                }
            } else if isz == 4 {
                d.cmp_imm = Some(read_i32(code, imm_pos, start)? as u32);
            }
            Ok(d)
        }

        0x84 | 0x85 => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            if matches!(m.mem, MemAccess::RipRel { .. }) {
                d.rip_load_bytes = if op == 0x84 {
                    1
                } else if rex_w {
                    8
                } else if pfx_66 {
                    2
                } else {
                    4
                };
            }
            Ok(d)
        }

        0x86 | 0x87 => {
            let is_byte = op == 0x86;
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = Some(if is_byte { gpr8(m.reg, has_rex) } else { m.reg });
            if let Some(rm) = m.rm_reg {
                let r = if is_byte { gpr8(rm, has_rex) } else { rm };
                d.extra_written_gprs |= 1u16 << r;
            }
            Ok(d)
        }

        0x88..=0x8B => {
            let dst_is_rm = (op & 2) == 0;
            let is_byte = (op & 1) == 0;
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, dst_is_rm, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            if matches!(m.mem, MemAccess::RipRel { .. }) {
                d.rip_load_bytes = if is_byte {
                    1
                } else if rex_w {
                    8
                } else if pfx_66 {
                    2
                } else {
                    4
                };
            }
            if dst_is_rm {
                d.dst_gpr = m.rm_reg.map(|r| if is_byte { gpr8(r, has_rex) } else { r });
                if !is_byte && is_32bit && d.dst_gpr.is_some() {
                    d.writes_zext32 = true;
                }
                if rex_w
                    && op == 0x89
                    && let Some(rm) = m.rm_reg
                {
                    d.mov64_src_gpr = Some(m.reg);
                    if rm == REG_RBP && m.reg == REG_RSP {
                        d.is_valid_rbp_write = true;
                    }
                    if rm == REG_RSP && m.reg == REG_RBP {
                        d.is_valid_rsp_write = true;
                    }
                }
            } else {
                d.dst_gpr = Some(if is_byte { gpr8(m.reg, has_rex) } else { m.reg });
                if !is_byte && is_32bit {
                    d.writes_zext32 = true;
                }
                if rex_w && op == 0x8B {
                    if let Some(rm) = m.rm_reg {
                        d.mov64_src_gpr = Some(rm);
                        if m.reg == REG_RBP && rm == REG_RSP {
                            d.is_valid_rbp_write = true;
                        }
                        if m.reg == REG_RSP && rm == REG_RBP {
                            d.is_valid_rsp_write = true;
                        }
                    } else {
                        d.is_mov64_load = true;
                    }
                }
            }
            Ok(d)
        }

        0x8D => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, 0)?;
            if m.rm_reg.is_some() {
                return err_inv(start, "lea requires memory operand");
            }
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = Some(m.reg);
            if is_32bit {
                d.writes_zext32 = true;
            }
            match m.mem {
                MemAccess::RipRel { .. } => d.is_lea_rip = true,
                MemAccess::Reg { .. } => d.is_lea_reg = true,
                _ => {}
            }
            Ok(d)
        }

        0x8F => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, 0)?;
            if (m.reg & 7) != 0 {
                return err_inv(start, "invalid 0x8F subop");
            }
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = m.rm_reg;
            Ok(d)
        }

        0x90..=0x97 => {
            let reg = (op & 7) | (rex_b << 3);
            let mut d = DecodedInst::simple(pos - start, FlowKind::Fallthrough);
            // Only `0x90` with `REX.B == 0` is a true `nop`; `49 90` (`xchg r8, rax`)
            // writes both `rax` and `r8`.
            if !(op == 0x90 && rex_b == 0) {
                d.dst_gpr = Some(0);
                d.extra_written_gprs |= 1u16 << reg;
            }
            Ok(d)
        }
        0x98 => {
            let mut d = DecodedInst::simple(pos - start, FlowKind::Fallthrough);
            d.dst_gpr = Some(0);
            Ok(d)
        }
        0x99 => {
            let mut d = DecodedInst::simple(pos - start, FlowKind::Fallthrough);
            d.dst_gpr = Some(2);
            Ok(d)
        }

        0xA4 | 0xA5 | 0xAA | 0xAB => {
            let mut d = DecodedInst::simple(pos - start, FlowKind::Fallthrough);
            d.extra_written_gprs =
                (1 << 7) | if op <= 0xA5 { 1 << 6 } else { 0 } | if pfx_f3 { 1 << 1 } else { 0 };
            d.mem = MemAccess::Reg {
                base: 7,
                index: None,
                scale: 1,
                disp: 0,
                is_write: true,
            };
            Ok(d)
        }

        0xA8 => {
            let _ = read_u8(code, pos, start)?;
            Ok(DecodedInst::simple(
                (pos - start) + 1,
                FlowKind::Fallthrough,
            ))
        }
        0xA9 => {
            let isz = imm_sz(rex_w, pfx_66);
            if pos + isz > code.len() {
                return err_inv(start, "truncated test imm");
            }
            Ok(DecodedInst::simple(
                (pos - start) + isz,
                FlowKind::Fallthrough,
            ))
        }

        0xB0..=0xB7 => {
            let _ = read_u8(code, pos, start)?;
            let mut d = DecodedInst::simple((pos - start) + 1, FlowKind::Fallthrough);
            d.dst_gpr = Some(gpr8((op & 7) | (rex_b << 3), has_rex));
            Ok(d)
        }
        0xB8..=0xBF => {
            let isz = if rex_w {
                8
            } else if pfx_66 {
                2
            } else {
                4
            };
            if pos + isz > code.len() {
                return err_inv(start, "truncated mov imm");
            }
            let reg = (op & 7) | (rex_b << 3);
            let mut d = DecodedInst::simple((pos - start) + isz, FlowKind::Fallthrough);
            d.dst_gpr = Some(reg);
            if isz == 4 {
                d.mov_imm_reg = Some((reg, read_i32(code, pos, start)? as u32));
                d.writes_zext32 = true;
            } else if isz == 8 {
                let v = read_u64(code, pos, start)?;
                if v < 0x2_0000_0000 {
                    d.is_imm64_lt_8g = true;
                }
            }
            Ok(d)
        }

        0xC0 | 0xC1 => {
            let is_byte = op == 0xC0;
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, 1)?;
            let total = (pos - start) + m.extra_bytes + 1;
            if start + total > code.len() {
                return err_inv(start, "truncated shift imm8");
            }
            let mut d = DecodedInst::simple(total, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = m.rm_reg.map(|r| if is_byte { gpr8(r, has_rex) } else { r });
            if !is_byte && is_32bit && d.dst_gpr.is_some() {
                d.writes_zext32 = true;
            }
            Ok(d)
        }
        0xD0..=0xD3 => {
            let is_byte = (op & 1) == 0;
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = m.rm_reg.map(|r| if is_byte { gpr8(r, has_rex) } else { r });
            if !is_byte && is_32bit && d.dst_gpr.is_some() {
                d.writes_zext32 = true;
            }
            Ok(d)
        }

        0xC3 => {
            if pfx_66 {
                return Err(VerifyError::ForbiddenPrefix {
                    offset: start,
                    prefix: 0x66,
                });
            }
            Ok(DecodedInst::simple(pos - start, FlowKind::Return))
        }
        0xC2 => {
            if pfx_66 {
                return Err(VerifyError::ForbiddenPrefix {
                    offset: start,
                    prefix: 0x66,
                });
            }
            if pos + 2 > code.len() {
                return err_inv(start, "truncated ret imm16");
            }
            Ok(DecodedInst::simple((pos - start) + 2, FlowKind::Return))
        }

        0xC6 | 0xC7 => {
            let is_byte = op == 0xC6;
            let isz = if is_byte { 1 } else { imm_sz(rex_w, pfx_66) };
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, isz)?;
            if (m.reg & 7) != 0 {
                return err_inv(start, "invalid mov r/m, imm subop");
            }
            let imm_pos = pos + m.extra_bytes;
            let total = (pos - start) + m.extra_bytes + isz;
            if start + total > code.len() {
                return err_inv(start, "truncated mov r/m, imm");
            }
            let mut d = DecodedInst::simple(total, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = m.rm_reg.map(|r| if is_byte { gpr8(r, has_rex) } else { r });
            if op == 0xC7
                && isz == 4
                && let Some(rm) = m.rm_reg
            {
                let v = read_i32(code, imm_pos, start)?;
                d.mov_imm_reg = Some((rm, v as u32));
                if is_32bit {
                    d.writes_zext32 = true;
                } else if rex_w && v >= 0 {
                    d.is_imm64_lt_8g = true;
                }
            }
            Ok(d)
        }

        0xC9 => {
            let mut d = DecodedInst::simple(pos - start, FlowKind::Fallthrough);
            d.extra_written_gprs = (1 << REG_RSP) | (1 << REG_RBP);
            d.is_valid_rbp_write = true;
            d.is_valid_rsp_write = true;
            Ok(d)
        }

        0xE8 => {
            if pfx_66 {
                return Err(VerifyError::ForbiddenPrefix {
                    offset: start,
                    prefix: 0x66,
                });
            }
            let rel = read_i32(code, pos, start)?;
            let len = (pos - start) + 4;
            Ok(DecodedInst::simple(
                len,
                FlowKind::DirectCall((start + len) as i64 + i64::from(rel)),
            ))
        }
        0xE9 => {
            if pfx_66 {
                return Err(VerifyError::ForbiddenPrefix {
                    offset: start,
                    prefix: 0x66,
                });
            }
            let rel = read_i32(code, pos, start)?;
            let len = (pos - start) + 4;
            Ok(DecodedInst::simple(
                len,
                FlowKind::DirectJump((start + len) as i64 + i64::from(rel)),
            ))
        }
        0xEB => {
            if pfx_66 {
                return Err(VerifyError::ForbiddenPrefix {
                    offset: start,
                    prefix: 0x66,
                });
            }
            let rel = read_i8(code, pos, start)?;
            let len = (pos - start) + 1;
            Ok(DecodedInst::simple(
                len,
                FlowKind::DirectJump((start + len) as i64 + i64::from(rel)),
            ))
        }

        0xF6 | 0xF7 => {
            let is_byte = op == 0xF6;
            let subop = (read_u8(code, pos, start)? >> 3) & 7;
            let isz = if subop <= 1 {
                if is_byte { 1 } else { imm_sz(rex_w, pfx_66) }
            } else {
                0
            };
            let m = decode_modrm(
                code,
                pos,
                start,
                rex_r,
                rex_x,
                rex_b,
                matches!(subop, 2 | 3),
                isz,
            )?;
            let total = (pos - start) + m.extra_bytes + isz;
            if start + total > code.len() {
                return err_inv(start, "truncated grp3 imm");
            }
            let mut d = DecodedInst::simple(total, FlowKind::Fallthrough);
            d.mem = m.mem;
            if !matches!(subop, 2 | 3) && matches!(m.mem, MemAccess::RipRel { .. }) {
                d.rip_load_bytes = if is_byte {
                    1
                } else if rex_w {
                    8
                } else if pfx_66 {
                    2
                } else {
                    4
                };
            }
            match subop {
                2 | 3 => {
                    d.dst_gpr = m.rm_reg.map(|r| if is_byte { gpr8(r, has_rex) } else { r });
                    if !is_byte && is_32bit && d.dst_gpr.is_some() {
                        d.writes_zext32 = true;
                    }
                }
                4..=7 => d.extra_written_gprs = (1 << 0) | (1 << 2),
                _ => {}
            }
            Ok(d)
        }

        0xFE => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, 0)?;
            if (m.reg & 7) > 1 {
                return err_inv(start, "invalid 0xFE subop");
            }
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = m.rm_reg.map(|r| gpr8(r, has_rex));
            Ok(d)
        }
        0xFF => {
            let subop = (read_u8(code, pos, start)? >> 3) & 7;
            match subop {
                0 | 1 => {
                    let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, 0)?;
                    let mut d =
                        DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
                    d.mem = m.mem;
                    d.dst_gpr = m.rm_reg;
                    if is_32bit && d.dst_gpr.is_some() {
                        d.writes_zext32 = true;
                    }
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
                3 | 5 => err_op(start, "far_call/jmp", op),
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
                    if matches!(m.mem, MemAccess::RipRel { .. }) {
                        d.rip_load_bytes = 8;
                    }
                    Ok(d)
                }
                _ => err_inv(start, "invalid 0xFF /7"),
            }
        }

        _ => err_op(start, "unlisted_primary", op),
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
    has_rex: bool,
    rex_w: bool,
    rex_r: u8,
    rex_x: u8,
    rex_b: u8,
) -> Result<DecodedInst, VerifyError> {
    let is_32bit = !rex_w && !pfx_66;
    match op2 {
        0x05 => err_op(start, "syscall", op2),
        0x07 => err_op(start, "sysret", op2),
        0x34 => err_op(start, "sysenter", op2),
        0x35 => err_op(start, "sysexit", op2),
        0x00..=0x03 | 0x06 | 0x08 | 0x09 => err_op(start, "system/priv", op2),
        0x20..=0x23 => err_op(start, "mov_cr/dr", op2),
        0x30..=0x33 => err_op(start, "msr/rdtsc/rdpmc", op2),
        0xA0 | 0xA1 | 0xA8 | 0xA9 | 0xB2 | 0xB4 | 0xB5 => err_op(start, "seg_reg_op", op2),

        0x0B => Ok(DecodedInst::simple(pos - start, FlowKind::Trap)),

        0x18 | 0x1F => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, 0)?;
            Ok(DecodedInst::simple(
                (pos - start) + m.extra_bytes,
                FlowKind::Fallthrough,
            ))
        }

        0x40..=0x4F => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = Some(m.reg);
            d.is_cmov = true;
            d.is_cmova = op2 == 0x47;
            if is_32bit {
                d.writes_zext32 = true;
            }
            if matches!(m.mem, MemAccess::RipRel { .. }) {
                d.rip_load_bytes = if rex_w {
                    8
                } else if pfx_66 {
                    2
                } else {
                    4
                };
            }
            Ok(d)
        }

        0x80..=0x8F => {
            if pfx_66 {
                return Err(VerifyError::ForbiddenPrefix {
                    offset: start,
                    prefix: 0x66,
                });
            }
            let rel = read_i32(code, pos, start)?;
            let len = (pos - start) + 4;
            let mut d = DecodedInst::simple(
                len,
                FlowKind::CondJump((start + len) as i64 + i64::from(rel)),
            );
            d.is_ja_or_jbe = op2 == 0x86 || op2 == 0x87;
            Ok(d)
        }

        0x90..=0x9F => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = m.rm_reg.map(|r| gpr8(r, has_rex));
            Ok(d)
        }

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
            let subop = (read_u8(code, pos, start)? >> 3) & 7;
            if subop < 4 {
                return err_inv(start, "invalid 0F BA subop");
            }
            let is_write = subop != 4;
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, is_write, 1)?;
            let total = (pos - start) + m.extra_bytes + 1;
            if start + total > code.len() {
                return err_inv(start, "truncated bt imm8");
            }
            let mut d = DecodedInst::simple(total, FlowKind::Fallthrough);
            d.mem = m.mem;
            if is_write {
                d.dst_gpr = m.rm_reg;
            }
            Ok(d)
        }

        0xA4 | 0xAC => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, 1)?;
            let total = (pos - start) + m.extra_bytes + 1;
            if start + total > code.len() {
                return err_inv(start, "truncated shld/shrd imm8");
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

        0xAE => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, 0)?;
            if m.rm_reg.is_some() && matches!(m.reg & 7, 5..=7) {
                Ok(DecodedInst::simple(
                    (pos - start) + m.extra_bytes,
                    FlowKind::Fallthrough,
                ))
            } else {
                err_op(start, "0F_AE_sys", op2)
            }
        }

        0xAF | 0xB6 | 0xB7 | 0xB8 | 0xBC | 0xBD | 0xBE | 0xBF => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = Some(m.reg);
            if is_32bit || matches!(op2, 0xB6 | 0xB7) {
                d.writes_zext32 = true;
            }
            if matches!(m.mem, MemAccess::RipRel { .. }) {
                d.rip_load_bytes = match op2 {
                    0xB6 | 0xBE => 1,
                    0xB7 | 0xBF => 2,
                    _ if rex_w => 8,
                    _ if pfx_66 => 2,
                    _ => 4,
                };
            }
            Ok(d)
        }

        0xB0 | 0xB1 | 0xC0 | 0xC1 => {
            let is_byte = (op2 & 1) == 0;
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, true, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            d.dst_gpr = m.rm_reg.map(|r| if is_byte { gpr8(r, has_rex) } else { r });
            d.extra_written_gprs = if op2 <= 0xB1 {
                1 << 0
            } else {
                1u16 << if is_byte { gpr8(m.reg, has_rex) } else { m.reg }
            };
            Ok(d)
        }

        0xC8..=0xCF => {
            let mut d = DecodedInst::simple(pos - start, FlowKind::Fallthrough);
            d.dst_gpr = Some((op2 & 7) | (rex_b << 3));
            if is_32bit {
                d.writes_zext32 = true;
            }
            Ok(d)
        }

        0x10..=0x17 | 0x28..=0x2F | 0x50..=0x6F | 0x74..=0x76 | 0x7E | 0x7F | 0xD1..=0xFF => {
            // `maskmovdqu` / `maskmovq` (`0F F7`) implicitly writes `[rdi]` without a memory ModRM.
            if op2 == 0xF7 {
                return err_op(start, "maskmov", op2);
            }
            let is_write = if op2 == 0x7E {
                !pfx_f3
            } else if op2 == 0xD6 {
                pfx_66
            } else {
                matches!(op2, 0x11 | 0x13 | 0x17 | 0x29 | 0x2B | 0x7F | 0xE7)
                    || (op2 == 0x11 && (pfx_66 || pfx_f2 || pfx_f3))
            };
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, is_write, 0)?;
            let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
            d.mem = m.mem;
            if matches!(m.mem, MemAccess::RipRel { .. }) {
                d.rip_load_bytes = if matches!(op2, 0x2E | 0x2F) {
                    if pfx_66 { 8 } else { 4 }
                } else if pfx_f3 || pfx_f2 {
                    if pfx_f2 || (op2 == 0x7E && pfx_f3) {
                        8
                    } else {
                        4
                    }
                } else if matches!(op2, 0x12 | 0x16 | 0x6E | 0x7E) && !pfx_f3 {
                    if rex_w { 8 } else { 4 }
                } else {
                    16
                };
            }
            if matches!(op2, 0x2C | 0x2D | 0x50 | 0xD7) {
                d.dst_gpr = Some(m.reg);
                if !rex_w {
                    d.writes_zext32 = true;
                }
            } else if op2 == 0x7E && !pfx_f3 {
                d.dst_gpr = m.rm_reg;
                if !rex_w && d.dst_gpr.is_some() {
                    d.writes_zext32 = true;
                }
            }
            Ok(d)
        }

        0x70..=0x73 | 0xC2 | 0xC4 | 0xC5 | 0xC6 => {
            let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, false, 1)?;
            let total = (pos - start) + m.extra_bytes + 1;
            if start + total > code.len() {
                return err_inv(start, "truncated sse imm8");
            }
            let mut d = DecodedInst::simple(total, FlowKind::Fallthrough);
            d.mem = m.mem;
            if matches!(m.mem, MemAccess::RipRel { .. }) {
                d.rip_load_bytes = if pfx_f2 {
                    8
                } else if pfx_f3 {
                    4
                } else {
                    16
                };
            }
            if op2 == 0xC5 {
                d.dst_gpr = Some(m.reg);
                d.writes_zext32 = true;
            }
            Ok(d)
        }

        _ => err_op(start, "unlisted_0f", op2),
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_0f38(
    code: &[u8],
    pos: usize,
    start: usize,
    op3: u8,
    pfx_f2: bool,
    rex_r: u8,
    rex_x: u8,
    rex_b: u8,
) -> Result<DecodedInst, VerifyError> {
    if matches!(op3, 0x80..=0x82 | 0xF8 | 0xF9) {
        return err_op(start, "0f38_sys", op3);
    }
    // `F2 0F 38 F0/F1` is `crc32 r, r/m` (read memory, write `m.reg`);
    // without `F2`, `0F 38 F1` is `movbe m, r` (write memory).
    let is_write = op3 == 0xF1 && !pfx_f2;
    let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, is_write, 0)?;
    let mut d = DecodedInst::simple((pos - start) + m.extra_bytes, FlowKind::Fallthrough);
    d.mem = m.mem;
    if matches!(m.mem, MemAccess::RipRel { .. }) {
        d.rip_load_bytes = 16;
    }
    if matches!(op3, 0xF0 | 0xF6) || (op3 == 0xF1 && pfx_f2) {
        d.dst_gpr = Some(m.reg);
    } else if op3 == 0xF1 && !pfx_f2 {
        d.dst_gpr = m.rm_reg;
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
    let is_pextr = matches!(op3, 0x14..=0x17);
    let m = decode_modrm(code, pos, start, rex_r, rex_x, rex_b, is_pextr, 1)?;
    let total = (pos - start) + m.extra_bytes + 1;
    if start + total > code.len() {
        return err_inv(start, "truncated 0F 3A imm8");
    }
    let mut d = DecodedInst::simple(total, FlowKind::Fallthrough);
    d.mem = m.mem;
    if matches!(m.mem, MemAccess::RipRel { .. }) {
        d.rip_load_bytes = 16;
    }
    if is_pextr {
        d.dst_gpr = m.rm_reg;
    } else if matches!(op3, 0x61 | 0x63) {
        // `pcmpestri` / `pcmpistri` implicitly write `rcx`.
        d.extra_written_gprs |= 1 << 1;
    }
    Ok(d)
}

fn decode_vex(code: &[u8], pos: usize, start: usize) -> Result<DecodedInst, VerifyError> {
    let lead = code[pos];
    let (map, pp, vex_w, vex_l, rex_r, rex_x, rex_b, opcode_pos) = if lead == 0xC5 {
        let b1 = read_u8(code, pos + 1, start)?;
        (
            1u8,
            b1 & 3,
            false,
            (b1 >> 2) & 1 != 0,
            (!b1 >> 7) & 1,
            0u8,
            0u8,
            pos + 2,
        )
    } else {
        let b1 = read_u8(code, pos + 1, start)?;
        let b2 = read_u8(code, pos + 2, start)?;
        let mmmmm = b1 & 0x1F;
        if !(1..=3).contains(&mmmmm) {
            return err_inv(start, "invalid VEX opcode map");
        }
        (
            mmmmm,
            b2 & 3,
            (b2 >> 7) & 1 != 0,
            (b2 >> 2) & 1 != 0,
            (!b1 >> 7) & 1,
            (!b1 >> 6) & 1,
            (!b1 >> 5) & 1,
            pos + 3,
        )
    };

    let op = read_u8(code, opcode_pos, start)?;
    let modrm_pos = opcode_pos + 1;

    if map == 1 && op == 0x77 {
        return Ok(DecodedInst::simple(
            opcode_pos + 1 - start,
            FlowKind::Fallthrough,
        ));
    }

    // Strict x86-64-v3 VEX opcode allowlists across all three VEX opcode maps:
    // rejects AVX-512 `k*` mask ops (`kmovw` at map 1 `0x91`), `vmaskmovdqu`
    // (`0xF7` implicit `[rdi]` write), AMX `tilestored` (map 2 `0x4B`),
    // `cmpccxadd` (map 2 `0xE0..=0xEF`), and other non-v3 encodings.
    match map {
        1 => {
            let allowed_map1 = matches!(
                op,
                0x10..=0x17
                    | 0x28..=0x2F
                    | 0x50..=0x76
                    | 0x7E
                    | 0x7F
                    | 0xC2
                    | 0xC4..=0xC6
                    | 0xD0..=0xFE
            ) && op != 0xF7;
            if !allowed_map1 {
                return err_op(start, "vex_map1_disallowed", op);
            }
        }
        2 => {
            let allowed_map2 = matches!(
                op,
                0x00..=0x0F
                    | 0x13
                    | 0x16..=0x1A
                    | 0x1C..=0x1E
                    | 0x20..=0x25
                    | 0x28..=0x2F
                    | 0x30..=0x41
                    | 0x45..=0x47
                    | 0x58..=0x5A
                    | 0x78..=0x79
                    | 0x8C
                    | 0x8E
                    | 0x90..=0x93
                    | 0x96..=0x9F
                    | 0xA6..=0xAF
                    | 0xB6..=0xBF
                    | 0xF2..=0xF3
                    | 0xF5..=0xF7
            );
            if !allowed_map2 {
                return err_op(start, "vex_map2_disallowed", op);
            }
        }
        3 => {
            let allowed_map3 = matches!(
                op,
                0x00..=0x02
                    | 0x04..=0x06
                    | 0x08..=0x0F
                    | 0x14..=0x19
                    | 0x1D
                    | 0x20..=0x22
                    | 0x38..=0x39
                    | 0x40..=0x42
                    | 0x46
                    | 0x4A..=0x4C
                    | 0x60..=0x63
                    | 0xF0
            );
            if !allowed_map3 {
                return err_op(start, "vex_map3_disallowed", op);
            }
        }
        _ => unreachable!(),
    }

    let imm_bytes = usize::from(match map {
        3 => true,
        1 => matches!(op, 0x70..=0x73 | 0xC2 | 0xC4 | 0xC5 | 0xC6),
        2 => false,
        _ => unreachable!(),
    });
    let is_write = match map {
        1 => {
            if op == 0x7E {
                // `VEX.F3.0F 7E` (`pp == 2`) is `vmovq xmm, xmm/m64` (LOAD);
                // `VEX.66.0F 7E` (`pp == 1`) is `vmovd/vmovq r/m, xmm` (STORE).
                pp != 2
            } else {
                matches!(op, 0x11 | 0x13 | 0x17 | 0x29 | 0x2B | 0x7F | 0xD6 | 0xE7)
            }
        }
        2 => matches!(op, 0x2E | 0x2F | 0x8E),
        3 => matches!(op, 0x14..=0x17 | 0x19 | 0x1D | 0x39),
        _ => false,
    };
    let m = decode_modrm(
        code, modrm_pos, start, rex_r, rex_x, rex_b, is_write, imm_bytes,
    )?;
    let total = (modrm_pos - start) + m.extra_bytes + imm_bytes;
    if start + total > code.len() {
        return err_inv(start, "truncated VEX imm8");
    }
    let mut d = DecodedInst::simple(total, FlowKind::Fallthrough);
    d.mem = m.mem;
    if matches!(m.mem, MemAccess::RipRel { .. }) {
        d.rip_load_bytes =
            if map == 2 && matches!(op, 0xF2..=0xF3 | 0xF5..=0xF7) || map == 3 && op == 0xF0 {
                if vex_w { 8 } else { 4 }
            } else if vex_l {
                32
            } else if pp == 3 {
                8
            } else if pp == 2 {
                4
            } else {
                16
            };
    }

    match map {
        1 => {
            if matches!(op, 0x2C | 0x2D | 0x50 | 0xC5 | 0xD7) {
                d.dst_gpr = Some(m.reg);
                if !vex_w {
                    d.writes_zext32 = true;
                }
            } else if op == 0x7E && pp != 2 {
                d.dst_gpr = m.rm_reg;
                if !vex_w && d.dst_gpr.is_some() {
                    d.writes_zext32 = true;
                }
            }
        }
        2 => {
            if matches!(op, 0xF2 | 0xF5 | 0xF6 | 0xF7) {
                d.dst_gpr = Some(m.reg);
                if !vex_w {
                    d.writes_zext32 = true;
                }
                if op == 0xF6 && lead == 0xC4 {
                    let vvvv = (!code[pos + 2] >> 3) & 0x0F;
                    d.extra_written_gprs |= 1u16 << vvvv;
                }
            } else if op == 0xF3 && lead == 0xC4 {
                let vvvv = (!code[pos + 2] >> 3) & 0x0F;
                d.dst_gpr = Some(vvvv);
                if !vex_w {
                    d.writes_zext32 = true;
                }
            }
        }
        3 => {
            if op == 0xF0 {
                d.dst_gpr = Some(m.reg);
                if !vex_w {
                    d.writes_zext32 = true;
                }
            } else if matches!(op, 0x14..=0x17) {
                d.dst_gpr = m.rm_reg;
                if !vex_w && d.dst_gpr.is_some() {
                    d.writes_zext32 = true;
                }
            } else if matches!(op, 0x61 | 0x63) {
                d.extra_written_gprs |= 1 << 1;
            }
        }
        _ => {}
    }
    Ok(d)
}
