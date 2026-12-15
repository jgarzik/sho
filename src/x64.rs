//! Pure-Rust x86-64-v3 machine-code emitter.
//!
//! All instruction encoding is 100% safe Rust into a byte buffer with forward
//! and backward `rel32` branch fixups. Emitted code is published into W^X
//! executable memory by [`crate::memory::CodeArena`].

/// x86-64 general-purpose register encoding (`0..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Reg {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Reg {
    #[inline]
    pub const fn code(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn lo(self) -> u8 {
        (self as u8) & 7
    }

    #[inline]
    pub const fn hi(self) -> u8 {
        (self as u8) >> 3
    }
}

/// x86-64 XMM register encoding (`0..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Xmm {
    Xmm0 = 0,
    Xmm1 = 1,
    Xmm2 = 2,
    Xmm3 = 3,
    Xmm4 = 4,
    Xmm5 = 5,
    Xmm6 = 6,
    Xmm7 = 7,
    Xmm8 = 8,
    Xmm9 = 9,
    Xmm10 = 10,
    Xmm11 = 11,
    Xmm12 = 12,
    Xmm13 = 13,
    Xmm14 = 14,
    Xmm15 = 15,
}

impl Xmm {
    #[inline]
    pub const fn lo(self) -> u8 {
        (self as u8) & 7
    }

    #[inline]
    pub const fn hi(self) -> u8 {
        (self as u8) >> 3
    }
}

/// x86-64 condition code (`0x0..=0xf`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Cc {
    O = 0x0,
    No = 0x1,
    B = 0x2,
    Ae = 0x3,
    E = 0x4,
    Ne = 0x5,
    Be = 0x6,
    A = 0x7,
    S = 0x8,
    Ns = 0x9,
    P = 0xa,
    Np = 0xb,
    L = 0xc,
    Ge = 0xd,
    Le = 0xe,
    G = 0xf,
}

/// SSE4.1 `roundss` / `roundsd` rounding control immediates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RoundMode {
    NearestEven = 0x08,
    Floor = 0x09,
    Ceil = 0x0a,
    Trunc = 0x0b,
}

/// Handle to a branch or call target inside an [`Asm`] buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label(usize);

#[derive(Clone, Copy, Debug)]
enum Fixup {
    Rel32 {
        patch_pos: usize,
        target: Label,
    },
    TableEntry {
        patch_pos: usize,
        base: Label,
        target: Label,
    },
}

/// Errors returned when finalizing x86-64 machine code fixups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsmError {
    UnboundLabel,
    BranchOutOfRange,
}

impl std::fmt::Display for AsmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnboundLabel => write!(f, "unbound x86-64 branch label"),
            Self::BranchOutOfRange => write!(f, "x86-64 branch target out of rel32 range"),
        }
    }
}

impl std::error::Error for AsmError {}

/// Pure-Rust x86-64-v3 machine-code assembler buffer.
#[derive(Default)]
pub struct Asm {
    buf: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
}

impl Asm {
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            buf: Vec::with_capacity(bytes),
            labels: Vec::with_capacity(64),
            fixups: Vec::with_capacity(64),
        }
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn fixup_count(&self) -> usize {
        self.fixups.len()
    }

    #[inline]
    pub fn label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    #[inline]
    pub fn bind(&mut self, label: Label) {
        debug_assert!(self.labels[label.0].is_none(), "label bound twice");
        self.labels[label.0] = Some(self.buf.len());
    }

    /// Returns the bound byte offset of `label`, if already bound.
    #[inline]
    pub fn label_offset(&self, label: Label) -> Option<usize> {
        self.labels[label.0]
    }

    /// Resolves all pending label fixups and returns the assembled machine code,
    /// returning [`AsmError`] instead of panicking on unbound labels or `rel32` overflow.
    pub fn try_finish(&mut self) -> Result<&[u8], AsmError> {
        for fixup in self.fixups.drain(..) {
            match fixup {
                Fixup::Rel32 { patch_pos, target } => {
                    let target_pos = self.labels[target.0].ok_or(AsmError::UnboundLabel)?;
                    let next_rip = patch_pos + 4;
                    let disp = (target_pos as isize) - (next_rip as isize);
                    let rel = i32::try_from(disp).map_err(|_| AsmError::BranchOutOfRange)?;
                    self.buf[patch_pos..patch_pos + 4].copy_from_slice(&rel.to_le_bytes());
                }
                Fixup::TableEntry {
                    patch_pos,
                    base,
                    target,
                } => {
                    let base_pos = self.labels[base.0].ok_or(AsmError::UnboundLabel)?;
                    let target_pos = self.labels[target.0].ok_or(AsmError::UnboundLabel)?;
                    let disp = (target_pos as isize) - (base_pos as isize);
                    let rel = i32::try_from(disp).map_err(|_| AsmError::BranchOutOfRange)?;
                    self.buf[patch_pos..patch_pos + 4].copy_from_slice(&rel.to_le_bytes());
                }
            }
        }
        Ok(&self.buf)
    }

    /// Resolves all pending label fixups and returns the assembled machine code.
    ///
    /// # Panics
    /// Panics if a label is unbound or a displacement overflows `i32`.
    pub fn finish(&mut self) -> &[u8] {
        self.try_finish().expect("valid x64 label fixups")
    }

    /// Consumes the assembler, resolves fixups, and returns the owned code bytes.
    pub fn into_bytes(mut self) -> Vec<u8> {
        let _ = self.finish();
        self.buf
    }

    #[inline]
    fn u8(&mut self, b: u8) {
        self.buf.push(b);
    }

    #[inline]
    fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn rex(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let byte = 0x40 | (u8::from(w) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1);
        if byte != 0x40 {
            self.u8(byte);
        }
    }

    #[inline]
    fn rex_force(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let byte = 0x40 | (u8::from(w) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1);
        self.u8(byte);
    }

    #[inline]
    fn modrm_rr(&mut self, reg: u8, rm: u8) {
        self.u8(0xc0 | ((reg & 7) << 3) | (rm & 7));
    }

    fn modrm_mem(&mut self, reg_lo: u8, base: Reg, disp: i32) {
        let b = base.lo();
        if disp == 0 && b != 5 {
            self.u8(((reg_lo & 7) << 3) | b);
            if b == 4 {
                self.u8(0x24); // SIB for rsp / r12
            }
        } else if let Ok(d8) = i8::try_from(disp) {
            self.u8(0x40 | ((reg_lo & 7) << 3) | b);
            if b == 4 {
                self.u8(0x24);
            }
            self.u8(d8 as u8);
        } else {
            self.u8(0x80 | ((reg_lo & 7) << 3) | b);
            if b == 4 {
                self.u8(0x24);
            }
            self.i32(disp);
        }
    }

    /// Emits ModR/M + SIB for `[base + index * scale + disp]` (`scale` in `{1, 2, 4, 8}`).
    fn modrm_sib(&mut self, reg_lo: u8, base: Reg, index: Reg, scale: u8, disp: i32) {
        debug_assert!(index != Reg::Rsp, "RSP cannot be an x86-64 SIB index");
        let ss = match scale {
            1 => 0u8,
            2 => 1,
            4 => 2,
            8 => 3,
            _ => unreachable!("invalid SIB scale"),
        };
        let sib = (ss << 6) | (index.lo() << 3) | base.lo();
        if disp == 0 && base.lo() != 5 {
            self.u8(((reg_lo & 7) << 3) | 4);
            self.u8(sib);
        } else if let Ok(d8) = i8::try_from(disp) {
            self.u8(0x40 | ((reg_lo & 7) << 3) | 4);
            self.u8(sib);
            self.u8(d8 as u8);
        } else {
            self.u8(0x80 | ((reg_lo & 7) << 3) | 4);
            self.u8(sib);
            self.i32(disp);
        }
    }

    // -----------------------------------------------------------------------
    // Basic stack & control
    // -----------------------------------------------------------------------

    pub fn nop(&mut self) {
        self.u8(0x90);
    }

    pub fn ret(&mut self) {
        self.u8(0xc3);
    }

    pub fn ud2(&mut self) {
        self.u8(0x0f);
        self.u8(0x0b);
    }

    pub fn push(&mut self, r: Reg) {
        self.rex(false, 0, 0, r.hi());
        self.u8(0x50 | r.lo());
    }

    pub fn pop(&mut self, r: Reg) {
        self.rex(false, 0, 0, r.hi());
        self.u8(0x58 | r.lo());
    }

    pub fn jmp(&mut self, target: Label) {
        self.u8(0xe9);
        let patch_pos = self.pos();
        self.i32(0);
        self.fixups.push(Fixup::Rel32 { patch_pos, target });
    }

    pub fn jcc(&mut self, cc: Cc, target: Label) {
        self.u8(0x0f);
        self.u8(0x80 | (cc as u8));
        let patch_pos = self.pos();
        self.i32(0);
        self.fixups.push(Fixup::Rel32 { patch_pos, target });
    }

    pub fn call_label(&mut self, target: Label) {
        self.u8(0xe8);
        let patch_pos = self.pos();
        self.i32(0);
        self.fixups.push(Fixup::Rel32 { patch_pos, target });
    }

    pub fn call_r(&mut self, r: Reg) {
        self.rex(false, 0, 0, r.hi());
        self.u8(0xff);
        self.modrm_rr(2, r.lo());
    }

    pub fn jmp_r(&mut self, r: Reg) {
        self.rex(false, 0, 0, r.hi());
        self.u8(0xff);
        self.modrm_rr(4, r.lo());
    }

    /// `lea dst, [rip + target]`
    pub fn lea_rip(&mut self, dst: Reg, target: Label) {
        self.rex(true, dst.hi(), 0, 0);
        self.u8(0x8d);
        self.u8((dst.lo() << 3) | 5);
        let patch_pos = self.pos();
        self.i32(0);
        self.fixups.push(Fixup::Rel32 { patch_pos, target });
    }

    /// Emits a 32-bit jump-table slot containing `target - base`.
    pub fn emit_jump_table_entry(&mut self, base: Label, target: Label) {
        let patch_pos = self.pos();
        self.i32(0);
        self.fixups.push(Fixup::TableEntry {
            patch_pos,
            base,
            target,
        });
    }

    // -----------------------------------------------------------------------
    // Moves & addressing
    // -----------------------------------------------------------------------

    pub fn mov_rr64(&mut self, dst: Reg, src: Reg) {
        if dst == src {
            return;
        }
        self.rex(true, src.hi(), 0, dst.hi());
        self.u8(0x89);
        self.modrm_rr(src.lo(), dst.lo());
    }

    /// 32-bit move (zero-extends into upper 32 bits of `dst`).
    pub fn mov_rr32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.u8(0x89);
        self.modrm_rr(src.lo(), dst.lo());
    }

    /// `mov r32, imm32` (zero-extends into 64-bit register).
    pub fn mov_ri32(&mut self, dst: Reg, imm: u32) {
        self.rex(false, 0, 0, dst.hi());
        self.u8(0xb8 | dst.lo());
        self.u32(imm);
    }

    /// `movabs r64, imm64`
    pub fn mov_ri64(&mut self, dst: Reg, imm: u64) {
        if let Ok(u32_val) = u32::try_from(imm) {
            self.mov_ri32(dst, u32_val);
            return;
        }
        self.rex(true, 0, 0, dst.hi());
        self.u8(0xb8 | dst.lo());
        self.u64(imm);
    }

    /// `lea dst, [base + disp]`
    pub fn lea(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.u8(0x8d);
        self.modrm_mem(dst.lo(), base, disp);
    }

    /// `mov dst, qword ptr [base + disp]`
    pub fn load64(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.u8(0x8b);
        self.modrm_mem(dst.lo(), base, disp);
    }

    /// `mov dst32, dword ptr [base + disp]` (zero-extends to 64 bits).
    pub fn load32(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.u8(0x8b);
        self.modrm_mem(dst.lo(), base, disp);
    }

    /// `mov qword ptr [base + disp], src`
    pub fn store64(&mut self, base: Reg, disp: i32, src: Reg) {
        self.rex(true, src.hi(), 0, base.hi());
        self.u8(0x89);
        self.modrm_mem(src.lo(), base, disp);
    }

    /// `mov dword ptr [base + disp], src32`
    pub fn store32(&mut self, base: Reg, disp: i32, src: Reg) {
        self.rex(false, src.hi(), 0, base.hi());
        self.u8(0x89);
        self.modrm_mem(src.lo(), base, disp);
    }

    /// `movsxd dst, dword ptr [base + index*4]` (for jump-table lookup).
    pub fn load_s32_scaled4(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.u8(0x63);
        self.modrm_sib(dst.lo(), base, index, 4, 0);
    }

    /// `mov dst, qword ptr [base + index*8]`
    pub fn load64_scaled8(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.u8(0x8b);
        self.modrm_sib(dst.lo(), base, index, 8, 0);
    }

    // Indexed linear-memory loads/stores `[base + index]`

    pub fn load64_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.u8(0x8b);
        self.modrm_sib(dst.lo(), base, index, 1, 0);
    }

    pub fn load32_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.u8(0x8b);
        self.modrm_sib(dst.lo(), base, index, 1, 0);
    }

    pub fn load_u8_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0xb6);
        self.modrm_sib(dst.lo(), base, index, 1, 0);
    }

    pub fn load_u16_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0xb7);
        self.modrm_sib(dst.lo(), base, index, 1, 0);
    }

    pub fn load_s8_32_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0xbe);
        self.modrm_sib(dst.lo(), base, index, 1, 0);
    }

    pub fn load_s16_32_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0xbf);
        self.modrm_sib(dst.lo(), base, index, 1, 0);
    }

    pub fn load_s8_64_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0xbe);
        self.modrm_sib(dst.lo(), base, index, 1, 0);
    }

    pub fn load_s16_64_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0xbf);
        self.modrm_sib(dst.lo(), base, index, 1, 0);
    }

    pub fn load_s32_64_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.u8(0x63);
        self.modrm_sib(dst.lo(), base, index, 1, 0);
    }

    pub fn store64_idx(&mut self, base: Reg, index: Reg, src: Reg) {
        self.rex(true, src.hi(), index.hi(), base.hi());
        self.u8(0x89);
        self.modrm_sib(src.lo(), base, index, 1, 0);
    }

    pub fn store32_idx(&mut self, base: Reg, index: Reg, src: Reg) {
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.u8(0x89);
        self.modrm_sib(src.lo(), base, index, 1, 0);
    }

    pub fn store16_idx(&mut self, base: Reg, index: Reg, src: Reg) {
        self.u8(0x66);
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.u8(0x89);
        self.modrm_sib(src.lo(), base, index, 1, 0);
    }

    pub fn store8_idx(&mut self, base: Reg, index: Reg, src: Reg) {
        if src.code() >= 4 {
            self.rex_force(false, src.hi(), index.hi(), base.hi());
        } else {
            self.rex(false, src.hi(), index.hi(), base.hi());
        }
        self.u8(0x88);
        self.modrm_sib(src.lo(), base, index, 1, 0);
    }

    // -----------------------------------------------------------------------
    // Sign/zero extension register-to-register
    // -----------------------------------------------------------------------

    pub fn movsx_r8_32(&mut self, dst: Reg, src: Reg) {
        if src.code() >= 4 {
            self.rex_force(false, dst.hi(), 0, src.hi());
        } else {
            self.rex(false, dst.hi(), 0, src.hi());
        }
        self.u8(0x0f);
        self.u8(0xbe);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn movsx_r16_32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0xbf);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn movsx_r8_64(&mut self, dst: Reg, src: Reg) {
        self.rex_force(true, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0xbe);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn movsx_r16_64(&mut self, dst: Reg, src: Reg) {
        self.rex(true, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0xbf);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn movsxd_r32_64(&mut self, dst: Reg, src: Reg) {
        self.rex(true, dst.hi(), 0, src.hi());
        self.u8(0x63);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn movzx_r8_32(&mut self, dst: Reg, src: Reg) {
        if src.code() >= 4 {
            self.rex_force(false, dst.hi(), 0, src.hi());
        } else {
            self.rex(false, dst.hi(), 0, src.hi());
        }
        self.u8(0x0f);
        self.u8(0xb6);
        self.modrm_rr(dst.lo(), src.lo());
    }

    // -----------------------------------------------------------------------
    // Integer ALU
    // -----------------------------------------------------------------------

    fn alu_rr(&mut self, w: bool, op: u8, dst: Reg, src: Reg) {
        self.rex(w, src.hi(), 0, dst.hi());
        self.u8(op);
        self.modrm_rr(src.lo(), dst.lo());
    }

    fn alu_ri(&mut self, w: bool, subop: u8, dst: Reg, imm: i32) {
        self.rex(w, 0, 0, dst.hi());
        if let Ok(i8v) = i8::try_from(imm) {
            self.u8(0x83);
            self.modrm_rr(subop, dst.lo());
            self.u8(i8v as u8);
        } else {
            self.u8(0x81);
            self.modrm_rr(subop, dst.lo());
            self.i32(imm);
        }
    }

    pub fn add_rr32(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(false, 0x01, dst, src);
    }
    pub fn add_rr64(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(true, 0x01, dst, src);
    }
    pub fn sub_rr32(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(false, 0x29, dst, src);
    }
    pub fn sub_rr64(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(true, 0x29, dst, src);
    }
    pub fn and_rr32(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(false, 0x21, dst, src);
    }
    pub fn and_rr64(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(true, 0x21, dst, src);
    }
    pub fn or_rr32(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(false, 0x09, dst, src);
    }
    pub fn or_rr64(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(true, 0x09, dst, src);
    }
    pub fn xor_rr32(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(false, 0x31, dst, src);
    }
    pub fn xor_rr64(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(true, 0x31, dst, src);
    }
    pub fn cmp_rr32(&mut self, lhs: Reg, rhs: Reg) {
        self.alu_rr(false, 0x39, lhs, rhs);
    }
    pub fn cmp_rr64(&mut self, lhs: Reg, rhs: Reg) {
        self.alu_rr(true, 0x39, lhs, rhs);
    }
    pub fn test_rr32(&mut self, a: Reg, b: Reg) {
        self.alu_rr(false, 0x85, a, b);
    }
    pub fn test_rr64(&mut self, a: Reg, b: Reg) {
        self.alu_rr(true, 0x85, a, b);
    }

    pub fn add_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(false, 0, dst, imm);
    }
    pub fn add_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(true, 0, dst, imm);
    }
    pub fn sub_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(false, 5, dst, imm);
    }
    pub fn sub_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(true, 5, dst, imm);
    }
    pub fn cmp_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(false, 7, dst, imm);
    }
    pub fn cmp_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(true, 7, dst, imm);
    }
    pub fn and_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(true, 4, dst, imm);
    }

    pub fn imul_rr32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0xaf);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn imul_rr64(&mut self, dst: Reg, src: Reg) {
        self.rex(true, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0xaf);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn cdq(&mut self) {
        self.u8(0x99);
    }

    pub fn cqo(&mut self) {
        self.u8(0x48);
        self.u8(0x99);
    }

    pub fn idiv_r32(&mut self, divisor: Reg) {
        self.rex(false, 0, 0, divisor.hi());
        self.u8(0xf7);
        self.modrm_rr(7, divisor.lo());
    }

    pub fn idiv_r64(&mut self, divisor: Reg) {
        self.rex(true, 0, 0, divisor.hi());
        self.u8(0xf7);
        self.modrm_rr(7, divisor.lo());
    }

    pub fn div_r32(&mut self, divisor: Reg) {
        self.rex(false, 0, 0, divisor.hi());
        self.u8(0xf7);
        self.modrm_rr(6, divisor.lo());
    }

    pub fn div_r64(&mut self, divisor: Reg) {
        self.rex(true, 0, 0, divisor.hi());
        self.u8(0xf7);
        self.modrm_rr(6, divisor.lo());
    }

    fn shift_cl(&mut self, w: bool, subop: u8, dst: Reg) {
        self.rex(w, 0, 0, dst.hi());
        self.u8(0xd3);
        self.modrm_rr(subop, dst.lo());
    }

    pub fn shl_cl32(&mut self, dst: Reg) {
        self.shift_cl(false, 4, dst);
    }
    pub fn shr_cl32(&mut self, dst: Reg) {
        self.shift_cl(false, 5, dst);
    }
    pub fn sar_cl32(&mut self, dst: Reg) {
        self.shift_cl(false, 7, dst);
    }
    pub fn rol_cl32(&mut self, dst: Reg) {
        self.shift_cl(false, 0, dst);
    }
    pub fn ror_cl32(&mut self, dst: Reg) {
        self.shift_cl(false, 1, dst);
    }
    pub fn shl_cl64(&mut self, dst: Reg) {
        self.shift_cl(true, 4, dst);
    }
    pub fn shr_cl64(&mut self, dst: Reg) {
        self.shift_cl(true, 5, dst);
    }
    pub fn sar_cl64(&mut self, dst: Reg) {
        self.shift_cl(true, 7, dst);
    }
    pub fn rol_cl64(&mut self, dst: Reg) {
        self.shift_cl(true, 0, dst);
    }
    pub fn ror_cl64(&mut self, dst: Reg) {
        self.shift_cl(true, 1, dst);
    }

    pub fn setcc(&mut self, cc: Cc, dst: Reg) {
        if dst.code() >= 4 {
            self.rex_force(false, 0, 0, dst.hi());
        }
        self.u8(0x0f);
        self.u8(0x90 | (cc as u8));
        self.modrm_rr(0, dst.lo());
    }

    pub fn cmovcc64(&mut self, cc: Cc, dst: Reg, src: Reg) {
        self.rex(true, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0x40 | (cc as u8));
        self.modrm_rr(dst.lo(), src.lo());
    }

    // x86-64-v3 bit-counting instructions (LZCNT / TZCNT / POPCNT)

    pub fn lzcnt32(&mut self, dst: Reg, src: Reg) {
        self.u8(0xf3);
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0xbd);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn lzcnt64(&mut self, dst: Reg, src: Reg) {
        self.u8(0xf3);
        self.rex(true, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0xbd);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn tzcnt32(&mut self, dst: Reg, src: Reg) {
        self.u8(0xf3);
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0xbc);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn tzcnt64(&mut self, dst: Reg, src: Reg) {
        self.u8(0xf3);
        self.rex(true, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0xbc);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn popcnt32(&mut self, dst: Reg, src: Reg) {
        self.u8(0xf3);
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0xb8);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn popcnt64(&mut self, dst: Reg, src: Reg) {
        self.u8(0xf3);
        self.rex(true, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0xb8);
        self.modrm_rr(dst.lo(), src.lo());
    }

    // -----------------------------------------------------------------------
    // Scalar floating point (SSE2 / SSE4.1)
    // -----------------------------------------------------------------------

    pub fn movd_xr(&mut self, dst: Xmm, src: Reg) {
        self.u8(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0x6e);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn movd_rx(&mut self, dst: Reg, src: Xmm) {
        self.u8(0x66);
        self.rex(false, src.hi(), 0, dst.hi());
        self.u8(0x0f);
        self.u8(0x7e);
        self.modrm_rr(src.lo(), dst.lo());
    }

    pub fn movq_xr(&mut self, dst: Xmm, src: Reg) {
        self.u8(0x66);
        self.rex(true, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0x6e);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn movq_rx(&mut self, dst: Reg, src: Xmm) {
        self.u8(0x66);
        self.rex(true, src.hi(), 0, dst.hi());
        self.u8(0x0f);
        self.u8(0x7e);
        self.modrm_rr(src.lo(), dst.lo());
    }

    fn sse_xx(&mut self, prefix: u8, op: u8, dst: Xmm, src: Xmm) {
        self.u8(prefix);
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(op);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn addss(&mut self, dst: Xmm, src: Xmm) {
        self.sse_xx(0xf3, 0x58, dst, src);
    }
    pub fn subss(&mut self, dst: Xmm, src: Xmm) {
        self.sse_xx(0xf3, 0x5c, dst, src);
    }
    pub fn mulss(&mut self, dst: Xmm, src: Xmm) {
        self.sse_xx(0xf3, 0x59, dst, src);
    }
    pub fn divss(&mut self, dst: Xmm, src: Xmm) {
        self.sse_xx(0xf3, 0x5e, dst, src);
    }
    pub fn sqrtss(&mut self, dst: Xmm, src: Xmm) {
        self.sse_xx(0xf3, 0x51, dst, src);
    }

    pub fn addsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_xx(0xf2, 0x58, dst, src);
    }
    pub fn subsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_xx(0xf2, 0x5c, dst, src);
    }
    pub fn mulsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_xx(0xf2, 0x59, dst, src);
    }
    pub fn divsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_xx(0xf2, 0x5e, dst, src);
    }
    pub fn sqrtsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_xx(0xf2, 0x51, dst, src);
    }

    pub fn ucomiss(&mut self, lhs: Xmm, rhs: Xmm) {
        self.rex(false, lhs.hi(), 0, rhs.hi());
        self.u8(0x0f);
        self.u8(0x2e);
        self.modrm_rr(lhs.lo(), rhs.lo());
    }

    pub fn ucomisd(&mut self, lhs: Xmm, rhs: Xmm) {
        self.u8(0x66);
        self.rex(false, lhs.hi(), 0, rhs.hi());
        self.u8(0x0f);
        self.u8(0x2e);
        self.modrm_rr(lhs.lo(), rhs.lo());
    }

    pub fn roundss(&mut self, dst: Xmm, src: Xmm, mode: RoundMode) {
        self.u8(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0x3a);
        self.u8(0x0a);
        self.modrm_rr(dst.lo(), src.lo());
        self.u8(mode as u8);
    }

    pub fn roundsd(&mut self, dst: Xmm, src: Xmm, mode: RoundMode) {
        self.u8(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0x3a);
        self.u8(0x0b);
        self.modrm_rr(dst.lo(), src.lo());
        self.u8(mode as u8);
    }

    pub fn cvtss2sd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_xx(0xf3, 0x5a, dst, src);
    }

    pub fn cvtsd2ss(&mut self, dst: Xmm, src: Xmm) {
        self.sse_xx(0xf2, 0x5a, dst, src);
    }

    pub fn cvtsi2ss32(&mut self, dst: Xmm, src: Reg) {
        self.u8(0xf3);
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0x2a);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn cvtsi2ss64(&mut self, dst: Xmm, src: Reg) {
        self.u8(0xf3);
        self.rex(true, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0x2a);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn cvtsi2sd32(&mut self, dst: Xmm, src: Reg) {
        self.u8(0xf2);
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0x2a);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn cvtsi2sd64(&mut self, dst: Xmm, src: Reg) {
        self.u8(0xf2);
        self.rex(true, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0x2a);
        self.modrm_rr(dst.lo(), src.lo());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_prologue_epilogue_and_alu() {
        let mut a = Asm::default();
        a.push(Reg::Rbp);
        a.mov_rr64(Reg::Rbp, Reg::Rsp);
        a.sub_ri64(Reg::Rsp, 32);
        a.add_rr32(Reg::Rax, Reg::Rcx);
        a.mov_rr64(Reg::Rsp, Reg::Rbp);
        a.pop(Reg::Rbp);
        a.ret();
        assert_eq!(
            a.finish(),
            &[
                0x55, // push rbp
                0x48, 0x89, 0xe5, // mov rbp, rsp
                0x48, 0x83, 0xec, 0x20, // sub rsp, 32
                0x01, 0xc8, // add eax, ecx
                0x48, 0x89, 0xec, // mov rsp, rbp
                0x5d, // pop rbp
                0xc3, // ret
            ]
        );
    }

    #[test]
    fn encode_sib_and_special_base_registers() {
        let mut a = Asm::default();
        // mov rax, [r12 + rax]  -> REX.W + REX.B = 0x49, 0x8b, ModRM=0x04, SIB=0x04
        a.load64_idx(Reg::Rax, Reg::R12, Reg::Rax);
        // mov rax, [rbp + 0] -> needs mod=01 disp8=0: 48 8b 45 00
        a.load64(Reg::Rax, Reg::Rbp, 0);
        // mov rax, [rsp + 0] -> needs SIB 0x24: 48 8b 04 24
        a.load64(Reg::Rax, Reg::Rsp, 0);
        assert_eq!(
            a.finish(),
            &[
                0x49, 0x8b, 0x04, 0x04, // mov rax, [r12 + rax]
                0x48, 0x8b, 0x45, 0x00, // mov rax, [rbp + 0]
                0x48, 0x8b, 0x04, 0x24, // mov rax, [rsp]
            ]
        );
    }

    #[test]
    fn encode_x86_64_v3_bitops_and_sse41_round() {
        let mut a = Asm::default();
        a.lzcnt32(Reg::Rax, Reg::Rcx);
        a.tzcnt64(Reg::R8, Reg::R9);
        a.popcnt32(Reg::Rdx, Reg::Rsi);
        a.roundsd(Xmm::Xmm0, Xmm::Xmm0, RoundMode::Floor);
        assert_eq!(
            a.finish(),
            &[
                0xf3, 0x0f, 0xbd, 0xc1, // lzcnt eax, ecx
                0xf3, 0x4d, 0x0f, 0xbc, 0xc1, // tzcnt r8, r9
                0xf3, 0x0f, 0xb8, 0xd6, // popcnt edx, esi
                0x66, 0x0f, 0x3a, 0x0b, 0xc0, 0x09, // roundsd xmm0, xmm0, 9
            ]
        );
    }

    #[test]
    fn encode_forward_and_backward_branch_fixups() {
        let mut a = Asm::default();
        let top = a.label();
        let exit = a.label();
        a.bind(top);
        a.jcc(Cc::E, exit); // 6 bytes
        a.jmp(top); // 5 bytes -> disp = -(6 + 5) = -11
        a.bind(exit);
        a.ret();
        let code = a.finish();
        assert_eq!(&code[0..2], &[0x0f, 0x84]);
        assert_eq!(i32::from_le_bytes(code[2..6].try_into().unwrap()), 5);
        assert_eq!(code[6], 0xe9);
        assert_eq!(i32::from_le_bytes(code[7..11].try_into().unwrap()), -11);
        assert_eq!(code[11], 0xc3);
    }

    #[test]
    fn encode_byte_store_with_sil_and_setcc_with_dil() {
        let mut a = Asm::default();
        // store8 [r12 + rax], rsi -> REX=0x41 (B=1 for r12, forced REX for sil!)
        a.store8_idx(Reg::R12, Reg::Rax, Reg::Rsi);
        // setne dil -> 40 0f 95 c7
        a.setcc(Cc::Ne, Reg::Rdi);
        assert_eq!(
            a.finish(),
            &[
                0x41, 0x88, 0x34, 0x04, // mov byte ptr [r12 + rax], sil
                0x40, 0x0f, 0x95, 0xc7, // setne dil
            ]
        );
    }

    #[test]
    fn try_finish_reports_unbound_label_without_panicking() {
        let mut a = Asm::default();
        let unbound = a.label();
        a.jmp(unbound);
        assert_eq!(a.try_finish(), Err(AsmError::UnboundLabel));
    }
}
