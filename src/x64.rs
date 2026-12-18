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
#[allow(dead_code)]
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

/// x86-64 condition code (`0x0..=0xf`).
#[allow(dead_code)]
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

impl Cc {
    /// Returns the logical negation of this condition code (`cc ^ 1`).
    #[inline]
    pub const fn invert(self) -> Cc {
        match self {
            Cc::O => Cc::No,
            Cc::No => Cc::O,
            Cc::B => Cc::Ae,
            Cc::Ae => Cc::B,
            Cc::E => Cc::Ne,
            Cc::Ne => Cc::E,
            Cc::Be => Cc::A,
            Cc::A => Cc::Be,
            Cc::S => Cc::Ns,
            Cc::Ns => Cc::S,
            Cc::P => Cc::Np,
            Cc::Np => Cc::P,
            Cc::L => Cc::Ge,
            Cc::Ge => Cc::L,
            Cc::Le => Cc::G,
            Cc::G => Cc::Le,
        }
    }
}

/// x86-64 SIB index scale factor (`SS` encoding bits `0..=3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[allow(dead_code)]
enum Scale {
    X1 = 0,
    X2 = 1,
    X4 = 2,
    X8 = 3,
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
    ///
    /// Leaves `self.fixups` intact on error so callers can inspect or retry.
    pub fn try_finish(&mut self) -> Result<&[u8], AsmError> {
        self.patch_fixups()?;
        Ok(&self.buf)
    }

    /// Resolves all pending label fixups and consumes `self`, returning the
    /// assembled machine code buffer without copying.
    pub fn try_into_bytes(mut self) -> Result<Vec<u8>, AsmError> {
        self.patch_fixups()?;
        Ok(self.buf)
    }

    fn patch_fixups(&mut self) -> Result<(), AsmError> {
        // Validate every fixup before mutating `self.buf` or clearing `self.fixups`
        // so errors leave `self` unmodified.
        for &fixup in &self.fixups {
            match fixup {
                Fixup::Rel32 { patch_pos, target } => {
                    let target_pos = self.labels[target.0].ok_or(AsmError::UnboundLabel)?;
                    let disp = (target_pos as isize) - ((patch_pos + 4) as isize);
                    i32::try_from(disp).map_err(|_| AsmError::BranchOutOfRange)?;
                }
                Fixup::TableEntry { base, target, .. } => {
                    let base_pos = self.labels[base.0].ok_or(AsmError::UnboundLabel)?;
                    let target_pos = self.labels[target.0].ok_or(AsmError::UnboundLabel)?;
                    let disp = (target_pos as isize) - (base_pos as isize);
                    i32::try_from(disp).map_err(|_| AsmError::BranchOutOfRange)?;
                }
            }
        }
        for fixup in self.fixups.drain(..) {
            match fixup {
                Fixup::Rel32 { patch_pos, target } => {
                    let target_pos = self.labels[target.0].expect("validated above");
                    let disp = (target_pos as isize) - ((patch_pos + 4) as isize);
                    self.buf[patch_pos..patch_pos + 4]
                        .copy_from_slice(&(disp as i32).to_le_bytes());
                }
                Fixup::TableEntry {
                    patch_pos,
                    base,
                    target,
                } => {
                    let base_pos = self.labels[base.0].expect("validated above");
                    let target_pos = self.labels[target.0].expect("validated above");
                    let disp = (target_pos as isize) - (base_pos as isize);
                    self.buf[patch_pos..patch_pos + 4]
                        .copy_from_slice(&(disp as i32).to_le_bytes());
                }
            }
        }
        Ok(())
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

    /// Emits ModR/M + SIB for `[base + index * scale + disp]`.
    fn modrm_sib(&mut self, reg_lo: u8, base: Reg, index: Reg, scale: Scale, disp: i32) {
        debug_assert!(index != Reg::Rsp, "RSP cannot be an x86-64 SIB index");
        let sib = ((scale as u8) << 6) | (index.lo() << 3) | base.lo();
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
        if let Some(pos) = self.labels[target.0] {
            let disp = (pos as isize) - ((self.buf.len() + 2) as isize);
            if let Ok(d8) = i8::try_from(disp) {
                self.u8(0xeb);
                self.u8(d8 as u8);
                return;
            }
        }
        self.u8(0xe9);
        let patch_pos = self.pos();
        self.i32(0);
        self.fixups.push(Fixup::Rel32 { patch_pos, target });
    }

    pub fn jcc(&mut self, cc: Cc, target: Label) {
        if let Some(pos) = self.labels[target.0] {
            let disp = (pos as isize) - ((self.buf.len() + 2) as isize);
            if let Ok(d8) = i8::try_from(disp) {
                self.u8(0x70 | (cc as u8));
                self.u8(d8 as u8);
                return;
            }
        }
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

    /// Emits `call rel32` with a zero placeholder and returns the byte offset of
    /// the 4-byte displacement for external relocation patching.
    pub fn call_rel32_placeholder(&mut self) -> usize {
        self.u8(0xe8);
        let patch_pos = self.pos();
        self.i32(0);
        patch_pos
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
        self.modrm_sib(dst.lo(), base, index, Scale::X4, 0);
    }

    /// `mov dst, qword ptr [base + index*8]` (for table element lookup).
    pub fn load64_scaled8(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.u8(0x8b);
        self.modrm_sib(dst.lo(), base, index, Scale::X8, 0);
    }

    // Indexed linear-memory loads/stores `[base + index + disp]`

    pub fn load64_idx(&mut self, dst: Reg, base: Reg, index: Reg, disp: i32) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.u8(0x8b);
        self.modrm_sib(dst.lo(), base, index, Scale::X1, disp);
    }

    pub fn load32_idx(&mut self, dst: Reg, base: Reg, index: Reg, disp: i32) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.u8(0x8b);
        self.modrm_sib(dst.lo(), base, index, Scale::X1, disp);
    }

    pub fn load_u8_idx(&mut self, dst: Reg, base: Reg, index: Reg, disp: i32) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0xb6);
        self.modrm_sib(dst.lo(), base, index, Scale::X1, disp);
    }

    pub fn load_u16_idx(&mut self, dst: Reg, base: Reg, index: Reg, disp: i32) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0xb7);
        self.modrm_sib(dst.lo(), base, index, Scale::X1, disp);
    }

    pub fn load_s8_32_idx(&mut self, dst: Reg, base: Reg, index: Reg, disp: i32) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0xbe);
        self.modrm_sib(dst.lo(), base, index, Scale::X1, disp);
    }

    pub fn load_s16_32_idx(&mut self, dst: Reg, base: Reg, index: Reg, disp: i32) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0xbf);
        self.modrm_sib(dst.lo(), base, index, Scale::X1, disp);
    }

    pub fn load_s8_64_idx(&mut self, dst: Reg, base: Reg, index: Reg, disp: i32) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0xbe);
        self.modrm_sib(dst.lo(), base, index, Scale::X1, disp);
    }

    pub fn load_s16_64_idx(&mut self, dst: Reg, base: Reg, index: Reg, disp: i32) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0xbf);
        self.modrm_sib(dst.lo(), base, index, Scale::X1, disp);
    }

    pub fn load_s32_64_idx(&mut self, dst: Reg, base: Reg, index: Reg, disp: i32) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.u8(0x63);
        self.modrm_sib(dst.lo(), base, index, Scale::X1, disp);
    }

    pub fn store64_idx(&mut self, base: Reg, index: Reg, disp: i32, src: Reg) {
        self.rex(true, src.hi(), index.hi(), base.hi());
        self.u8(0x89);
        self.modrm_sib(src.lo(), base, index, Scale::X1, disp);
    }

    pub fn store32_idx(&mut self, base: Reg, index: Reg, disp: i32, src: Reg) {
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.u8(0x89);
        self.modrm_sib(src.lo(), base, index, Scale::X1, disp);
    }

    pub fn store16_idx(&mut self, base: Reg, index: Reg, disp: i32, src: Reg) {
        self.u8(0x66);
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.u8(0x89);
        self.modrm_sib(src.lo(), base, index, Scale::X1, disp);
    }

    pub fn store8_idx(&mut self, base: Reg, index: Reg, disp: i32, src: Reg) {
        if src.code() >= 4 {
            self.rex_force(false, src.hi(), index.hi(), base.hi());
        } else {
            self.rex(false, src.hi(), index.hi(), base.hi());
        }
        self.u8(0x88);
        self.modrm_sib(src.lo(), base, index, Scale::X1, disp);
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
    pub fn sub_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(false, 5, dst, imm);
    }
    pub fn and_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(false, 4, dst, imm);
    }
    pub fn or_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(false, 1, dst, imm);
    }
    pub fn xor_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(false, 6, dst, imm);
    }
    pub fn cmp_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(false, 7, dst, imm);
    }
    pub fn add_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(true, 0, dst, imm);
    }
    pub fn sub_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(true, 5, dst, imm);
    }
    pub fn and_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(true, 4, dst, imm);
    }
    pub fn or_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(true, 1, dst, imm);
    }
    pub fn xor_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(true, 6, dst, imm);
    }
    pub fn cmp_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(true, 7, dst, imm);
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

    fn imul_ri(&mut self, w: bool, dst: Reg, src: Reg, imm: i32) {
        self.rex(w, dst.hi(), 0, src.hi());
        if let Ok(i8v) = i8::try_from(imm) {
            self.u8(0x6b);
            self.modrm_rr(dst.lo(), src.lo());
            self.u8(i8v as u8);
        } else {
            self.u8(0x69);
            self.modrm_rr(dst.lo(), src.lo());
            self.i32(imm);
        }
    }

    pub fn imul_ri32(&mut self, dst: Reg, src: Reg, imm: i32) {
        self.imul_ri(false, dst, src, imm);
    }

    pub fn imul_ri64(&mut self, dst: Reg, src: Reg, imm: i32) {
        self.imul_ri(true, dst, src, imm);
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

    fn shift_ri(&mut self, w: bool, subop: u8, dst: Reg, imm: u8) {
        self.rex(w, 0, 0, dst.hi());
        self.u8(0xc1);
        self.modrm_rr(subop, dst.lo());
        self.u8(imm);
    }

    pub fn shl_ri32(&mut self, dst: Reg, imm: u8) {
        self.shift_ri(false, 4, dst, imm);
    }
    pub fn shr_ri32(&mut self, dst: Reg, imm: u8) {
        self.shift_ri(false, 5, dst, imm);
    }
    pub fn sar_ri32(&mut self, dst: Reg, imm: u8) {
        self.shift_ri(false, 7, dst, imm);
    }
    pub fn rol_ri32(&mut self, dst: Reg, imm: u8) {
        self.shift_ri(false, 0, dst, imm);
    }
    pub fn ror_ri32(&mut self, dst: Reg, imm: u8) {
        self.shift_ri(false, 1, dst, imm);
    }
    pub fn shl_ri64(&mut self, dst: Reg, imm: u8) {
        self.shift_ri(true, 4, dst, imm);
    }
    pub fn shr_ri64(&mut self, dst: Reg, imm: u8) {
        self.shift_ri(true, 5, dst, imm);
    }
    pub fn sar_ri64(&mut self, dst: Reg, imm: u8) {
        self.shift_ri(true, 7, dst, imm);
    }
    pub fn rol_ri64(&mut self, dst: Reg, imm: u8) {
        self.shift_ri(true, 0, dst, imm);
    }
    pub fn ror_ri64(&mut self, dst: Reg, imm: u8) {
        self.shift_ri(true, 1, dst, imm);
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

    pub fn addss(&mut self, dst: Xmm, src: Xmm) {
        self.sse2_xx(Some(0xf3), 0x58, dst, src);
    }
    pub fn subss(&mut self, dst: Xmm, src: Xmm) {
        self.sse2_xx(Some(0xf3), 0x5c, dst, src);
    }
    pub fn mulss(&mut self, dst: Xmm, src: Xmm) {
        self.sse2_xx(Some(0xf3), 0x59, dst, src);
    }
    pub fn divss(&mut self, dst: Xmm, src: Xmm) {
        self.sse2_xx(Some(0xf3), 0x5e, dst, src);
    }
    pub fn sqrtss(&mut self, dst: Xmm, src: Xmm) {
        self.sse2_xx(Some(0xf3), 0x51, dst, src);
    }

    pub fn addsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse2_xx(Some(0xf2), 0x58, dst, src);
    }
    pub fn subsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse2_xx(Some(0xf2), 0x5c, dst, src);
    }
    pub fn mulsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse2_xx(Some(0xf2), 0x59, dst, src);
    }
    pub fn divsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse2_xx(Some(0xf2), 0x5e, dst, src);
    }
    pub fn sqrtsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse2_xx(Some(0xf2), 0x51, dst, src);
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
        self.sse2_xx(Some(0xf3), 0x5a, dst, src);
    }

    pub fn cvtsd2ss(&mut self, dst: Xmm, src: Xmm) {
        self.sse2_xx(Some(0xf2), 0x5a, dst, src);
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

    // -----------------------------------------------------------------------
    // 128-bit SIMD (SSE2 / SSSE3 / SSE4.1 / SSE4.2 / AVX2 / FMA3)
    // -----------------------------------------------------------------------

    /// Loads 128 bits unaligned (`movdqu dst, [base + disp]`).
    pub fn movdqu_xm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.u8(0xf3);
        self.rex(false, dst.hi(), 0, base.hi());
        self.u8(0x0f);
        self.u8(0x6f);
        self.modrm_mem(dst.lo(), base, disp);
    }

    /// Stores 128 bits unaligned (`movdqu [base + disp], src`).
    pub fn movdqu_mx(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.u8(0xf3);
        self.rex(false, src.hi(), 0, base.hi());
        self.u8(0x0f);
        self.u8(0x7f);
        self.modrm_mem(src.lo(), base, disp);
    }

    /// Loads 128 bits unaligned from `[base + idx]` (`movdqu dst, [base + idx]`).
    pub fn movdqu_xm_idx(&mut self, dst: Xmm, base: Reg, idx: Reg) {
        self.u8(0xf3);
        self.rex(false, dst.hi(), idx.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0x6f);
        self.modrm_sib(dst.lo(), base, idx, Scale::X1, 0);
    }

    /// Stores 128 bits unaligned to `[base + idx]` (`movdqu [base + idx], src`).
    pub fn movdqu_mx_idx(&mut self, base: Reg, idx: Reg, src: Xmm) {
        self.u8(0xf3);
        self.rex(false, src.hi(), idx.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0x7f);
        self.modrm_sib(src.lo(), base, idx, Scale::X1, 0);
    }

    /// Copies 128-bit XMM register (`movdqa dst, src`).
    pub fn movdqa_xx(&mut self, dst: Xmm, src: Xmm) {
        self.sse2_xx(Some(0x66), 0x6f, dst, src);
    }

    /// Loads low 64 bits and zeroes upper 64 bits (`movq dst, [base + idx]`).
    pub fn movq_xm_idx(&mut self, dst: Xmm, base: Reg, idx: Reg) {
        self.u8(0xf3);
        self.rex(false, dst.hi(), idx.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0x7e);
        self.modrm_sib(dst.lo(), base, idx, Scale::X1, 0);
    }

    /// Loads low 32 bits and zeroes upper 96 bits (`movd dst, [base + idx]`).
    pub fn movd_xm_idx(&mut self, dst: Xmm, base: Reg, idx: Reg) {
        self.u8(0x66);
        self.rex(false, dst.hi(), idx.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0x6e);
        self.modrm_sib(dst.lo(), base, idx, Scale::X1, 0);
    }

    /// Emits `lea dst, [base + disp]` (for computing stack-slot pointers cleanly).
    pub fn lea_mem(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.u8(0x8d);
        self.modrm_mem(dst.lo(), base, disp);
    }

    /// Generic 2-byte SSE (`[prefix] [REX] 0F op /r`) register-to-register emitter.
    #[inline]
    fn sse2_xx(&mut self, prefix: Option<u8>, op: u8, dst: Xmm, src: Xmm) {
        if let Some(p) = prefix {
            self.u8(p);
        }
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(op);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// Generic 3-byte SSE (`66 [REX] 0F 38 op /r`) register-to-register emitter.
    #[inline]
    fn sse38_xx(&mut self, op: u8, dst: Xmm, src: Xmm) {
        self.u8(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0x38);
        self.u8(op);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// Generic 3-byte SSE with imm8 (`66 [REX] 0F 3A op /r ib`) emitter.
    #[inline]
    fn sse3a_xxi(&mut self, op: u8, dst: Xmm, src: Xmm, imm: u8) {
        self.u8(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0x3a);
        self.u8(op);
        self.modrm_rr(dst.lo(), src.lo());
        self.u8(imm);
    }

    /// Generic 128-bit 3-byte VEX (`C4 ...`, L=0) emitter for AVX2 & FMA3 instructions.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn vex3_128(&mut self, pp: u8, map: u8, w: bool, op: u8, dst: Xmm, vvvv: Xmm, src: Xmm) {
        let r = (!dst.hi()) & 1;
        let x = 1u8;
        let b = (!src.hi()) & 1;
        let v = (!vvvv.code()) & 0x0f;
        self.u8(0xc4);
        self.u8((r << 7) | (x << 6) | (b << 5) | (map & 0x1f));
        self.u8((u8::from(w) << 7) | (v << 3) | (pp & 0x03));
        self.u8(op);
        self.modrm_rr(dst.lo(), src.lo());
    }

    // Bitwise vector ops
    pub fn pand(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xdb, d, s);
    }
    pub fn pandn(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xdf, d, s);
    }
    pub fn por(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xeb, d, s);
    }
    pub fn pxor(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xef, d, s);
    }
    pub fn ptest(&mut self, a: Xmm, b: Xmm) {
        self.sse38_xx(0x17, a, b);
    }

    // Packed integer arithmetic & saturation
    pub fn paddb(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xfc, d, s);
    }
    pub fn paddw(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xfd, d, s);
    }
    pub fn paddd(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xfe, d, s);
    }
    pub fn paddq(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xd4, d, s);
    }
    pub fn psubb(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xf8, d, s);
    }
    pub fn psubw(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xf9, d, s);
    }
    pub fn psubd(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xfa, d, s);
    }
    pub fn psubq(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xfb, d, s);
    }
    pub fn paddsb(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xec, d, s);
    }
    pub fn paddsw(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xed, d, s);
    }
    pub fn paddusb(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xdc, d, s);
    }
    pub fn paddusw(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xdd, d, s);
    }
    pub fn psubsb(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xe8, d, s);
    }
    pub fn psubsw(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xe9, d, s);
    }
    pub fn psubusb(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xd8, d, s);
    }
    pub fn psubusw(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xd9, d, s);
    }
    pub fn pmullw(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xd5, d, s);
    }
    pub fn pmulld(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x40, d, s);
    }
    pub fn pmuldq(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x28, d, s);
    }
    pub fn pmuludq(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xf4, d, s);
    }
    pub fn pmulhrsw(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x0b, d, s);
    }
    pub fn pmaddwd(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xf5, d, s);
    }
    pub fn pmaddubsw(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x04, d, s);
    }
    pub fn pavgb(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xe0, d, s);
    }
    pub fn pavgw(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xe3, d, s);
    }
    pub fn pabsb(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x1c, d, s);
    }
    pub fn pabsw(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x1d, d, s);
    }
    pub fn pabsd(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x1e, d, s);
    }

    // Packed min/max
    pub fn pminsb(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x38, d, s);
    }
    pub fn pminub(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xda, d, s);
    }
    pub fn pminsw(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xea, d, s);
    }
    pub fn pminuw(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x3a, d, s);
    }
    pub fn pminsd(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x39, d, s);
    }
    pub fn pminud(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x3b, d, s);
    }
    pub fn pmaxsb(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x3c, d, s);
    }
    pub fn pmaxub(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xde, d, s);
    }
    pub fn pmaxsw(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0xee, d, s);
    }
    pub fn pmaxuw(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x3e, d, s);
    }
    pub fn pmaxsd(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x3d, d, s);
    }
    pub fn pmaxud(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x3f, d, s);
    }

    // Packed integer comparisons
    pub fn pcmpeqb(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0x74, d, s);
    }
    pub fn pcmpeqw(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0x75, d, s);
    }
    pub fn pcmpeqd(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0x76, d, s);
    }
    pub fn pcmpeqq(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x29, d, s);
    }
    pub fn pcmpgtb(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0x64, d, s);
    }
    pub fn pcmpgtw(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0x65, d, s);
    }
    pub fn pcmpgtd(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0x66, d, s);
    }
    pub fn pcmpgtq(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x37, d, s);
    }

    // Packing, unpacking, extending, shuffling
    pub fn packsswb(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0x63, d, s);
    }
    pub fn packuswb(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0x67, d, s);
    }
    pub fn packssdw(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0x6b, d, s);
    }
    pub fn packusdw(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x2b, d, s);
    }
    pub fn punpcklqdq(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0x6c, d, s);
    }
    pub fn pmovsxbw(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x20, d, s);
    }
    pub fn pmovzxbw(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x30, d, s);
    }
    pub fn pmovsxwd(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x23, d, s);
    }
    pub fn pmovzxwd(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x33, d, s);
    }
    pub fn pmovsxdq(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x25, d, s);
    }
    pub fn pmovzxdq(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x35, d, s);
    }
    pub fn pshufb(&mut self, d: Xmm, s: Xmm) {
        self.sse38_xx(0x00, d, s);
    }
    pub fn pshufd(&mut self, d: Xmm, s: Xmm, imm: u8) {
        self.sse2_xx(Some(0x66), 0x70, d, s);
        self.u8(imm);
    }

    // Packed shifts (by XMM count register and by immediate)
    pub fn psllw(&mut self, d: Xmm, cnt: Xmm) {
        self.sse2_xx(Some(0x66), 0xf1, d, cnt);
    }
    pub fn psrlw(&mut self, d: Xmm, cnt: Xmm) {
        self.sse2_xx(Some(0x66), 0xd1, d, cnt);
    }
    pub fn psraw(&mut self, d: Xmm, cnt: Xmm) {
        self.sse2_xx(Some(0x66), 0xe1, d, cnt);
    }
    pub fn pslld(&mut self, d: Xmm, cnt: Xmm) {
        self.sse2_xx(Some(0x66), 0xf2, d, cnt);
    }
    pub fn psrld(&mut self, d: Xmm, cnt: Xmm) {
        self.sse2_xx(Some(0x66), 0xd2, d, cnt);
    }
    pub fn psrad(&mut self, d: Xmm, cnt: Xmm) {
        self.sse2_xx(Some(0x66), 0xe2, d, cnt);
    }
    pub fn psllq(&mut self, d: Xmm, cnt: Xmm) {
        self.sse2_xx(Some(0x66), 0xf3, d, cnt);
    }
    pub fn psrlq(&mut self, d: Xmm, cnt: Xmm) {
        self.sse2_xx(Some(0x66), 0xd3, d, cnt);
    }

    fn pshift_imm(&mut self, op: u8, subop: u8, d: Xmm, imm: u8) {
        self.u8(0x66);
        self.rex(false, 0, 0, d.hi());
        self.u8(0x0f);
        self.u8(op);
        self.modrm_rr(subop, d.lo());
        self.u8(imm);
    }
    pub fn pslld_i(&mut self, d: Xmm, imm: u8) {
        self.pshift_imm(0x72, 6, d, imm);
    }
    pub fn psrld_i(&mut self, d: Xmm, imm: u8) {
        self.pshift_imm(0x72, 2, d, imm);
    }
    pub fn psllq_i(&mut self, d: Xmm, imm: u8) {
        self.pshift_imm(0x73, 6, d, imm);
    }
    pub fn psrlq_i(&mut self, d: Xmm, imm: u8) {
        self.pshift_imm(0x73, 2, d, imm);
    }
    pub fn psrldq_i(&mut self, d: Xmm, imm: u8) {
        self.pshift_imm(0x73, 3, d, imm);
    }

    // Lane extract / insert & bitmasks
    pub fn pmovmskb(&mut self, dst: Reg, src: Xmm) {
        self.u8(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0xd7);
        self.modrm_rr(dst.lo(), src.lo());
    }
    pub fn movmskps(&mut self, dst: Reg, src: Xmm) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0x50);
        self.modrm_rr(dst.lo(), src.lo());
    }
    pub fn movmskpd(&mut self, dst: Reg, src: Xmm) {
        self.u8(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0x50);
        self.modrm_rr(dst.lo(), src.lo());
    }
    pub fn pextrb(&mut self, dst: Reg, src: Xmm, lane: u8) {
        self.u8(0x66);
        self.rex(false, src.hi(), 0, dst.hi());
        self.u8(0x0f);
        self.u8(0x3a);
        self.u8(0x14);
        self.modrm_rr(src.lo(), dst.lo());
        self.u8(lane);
    }
    pub fn pextrw(&mut self, dst: Reg, src: Xmm, lane: u8) {
        self.u8(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0xc5);
        self.modrm_rr(dst.lo(), src.lo());
        self.u8(lane);
    }
    pub fn pextrd(&mut self, dst: Reg, src: Xmm, lane: u8) {
        self.u8(0x66);
        self.rex(false, src.hi(), 0, dst.hi());
        self.u8(0x0f);
        self.u8(0x3a);
        self.u8(0x16);
        self.modrm_rr(src.lo(), dst.lo());
        self.u8(lane);
    }
    pub fn pextrq(&mut self, dst: Reg, src: Xmm, lane: u8) {
        self.u8(0x66);
        self.rex(true, src.hi(), 0, dst.hi());
        self.u8(0x0f);
        self.u8(0x3a);
        self.u8(0x16);
        self.modrm_rr(src.lo(), dst.lo());
        self.u8(lane);
    }
    pub fn pinsrb(&mut self, dst: Xmm, src: Reg, lane: u8) {
        self.u8(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0x3a);
        self.u8(0x20);
        self.modrm_rr(dst.lo(), src.lo());
        self.u8(lane);
    }
    pub fn pinsrw(&mut self, dst: Xmm, src: Reg, lane: u8) {
        self.u8(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0xc4);
        self.modrm_rr(dst.lo(), src.lo());
        self.u8(lane);
    }
    pub fn pinsrd(&mut self, dst: Xmm, src: Reg, lane: u8) {
        self.u8(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0x3a);
        self.u8(0x22);
        self.modrm_rr(dst.lo(), src.lo());
        self.u8(lane);
    }
    pub fn pinsrq(&mut self, dst: Xmm, src: Reg, lane: u8) {
        self.u8(0x66);
        self.rex(true, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0x3a);
        self.u8(0x22);
        self.modrm_rr(dst.lo(), src.lo());
        self.u8(lane);
    }

    // Packed floating-point arithmetic, comparisons, rounding, conversions
    pub fn addps(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(None, 0x58, d, s);
    }
    pub fn subps(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(None, 0x5c, d, s);
    }
    pub fn mulps(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(None, 0x59, d, s);
    }
    pub fn divps(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(None, 0x5e, d, s);
    }
    pub fn sqrtps(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(None, 0x51, d, s);
    }
    pub fn minps(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(None, 0x5d, d, s);
    }
    pub fn maxps(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(None, 0x5f, d, s);
    }
    pub fn cmpps(&mut self, d: Xmm, s: Xmm, imm: u8) {
        self.sse2_xx(None, 0xc2, d, s);
        self.u8(imm);
    }
    pub fn roundps(&mut self, d: Xmm, s: Xmm, mode: RoundMode) {
        self.sse3a_xxi(0x08, d, s, mode as u8);
    }

    pub fn addpd(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0x58, d, s);
    }
    pub fn subpd(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0x5c, d, s);
    }
    pub fn mulpd(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0x59, d, s);
    }
    pub fn divpd(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0x5e, d, s);
    }
    pub fn sqrtpd(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0x51, d, s);
    }
    pub fn minpd(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0x5d, d, s);
    }
    pub fn maxpd(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0x5f, d, s);
    }
    pub fn cmppd(&mut self, d: Xmm, s: Xmm, imm: u8) {
        self.sse2_xx(Some(0x66), 0xc2, d, s);
        self.u8(imm);
    }
    pub fn roundpd(&mut self, d: Xmm, s: Xmm, mode: RoundMode) {
        self.sse3a_xxi(0x09, d, s, mode as u8);
    }

    pub fn cvtdq2ps(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(None, 0x5b, d, s);
    }
    pub fn cvtdq2pd(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0xf3), 0xe6, d, s);
    }
    pub fn cvtps2pd(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(None, 0x5a, d, s);
    }
    pub fn cvtpd2ps(&mut self, d: Xmm, s: Xmm) {
        self.sse2_xx(Some(0x66), 0x5a, d, s);
    }

    // AVX2 / FMA3 (x86-64-v3 guaranteed) 128-bit VEX instructions
    pub fn vpbroadcastb(&mut self, d: Xmm, s: Xmm) {
        self.vex3_128(1, 2, false, 0x78, d, Xmm::Xmm0, s);
    }
    pub fn vpbroadcastw(&mut self, d: Xmm, s: Xmm) {
        self.vex3_128(1, 2, false, 0x79, d, Xmm::Xmm0, s);
    }
    pub fn vpbroadcastd(&mut self, d: Xmm, s: Xmm) {
        self.vex3_128(1, 2, false, 0x58, d, Xmm::Xmm0, s);
    }
    pub fn vpbroadcastq(&mut self, d: Xmm, s: Xmm) {
        self.vex3_128(1, 2, false, 0x59, d, Xmm::Xmm0, s);
    }
    /// `dst = dst + a * b` (`vfmadd231ps dst, a, b`)
    pub fn vfmadd231ps(&mut self, dst: Xmm, a: Xmm, b: Xmm) {
        self.vex3_128(1, 2, false, 0xb8, dst, a, b);
    }
    /// `dst = dst - a * b` (`vfnmadd231ps dst, a, b`)
    pub fn vfnmadd231ps(&mut self, dst: Xmm, a: Xmm, b: Xmm) {
        self.vex3_128(1, 2, false, 0xbc, dst, a, b);
    }
    /// `dst = dst + a * b` (`vfmadd231pd dst, a, b`)
    pub fn vfmadd231pd(&mut self, dst: Xmm, a: Xmm, b: Xmm) {
        self.vex3_128(1, 2, true, 0xb8, dst, a, b);
    }
    /// `dst = dst - a * b` (`vfnmadd231pd dst, a, b`)
    pub fn vfnmadd231pd(&mut self, dst: Xmm, a: Xmm, b: Xmm) {
        self.vex3_128(1, 2, true, 0xbc, dst, a, b);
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
            a.try_finish().expect("valid x64 label fixups"),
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
        a.load64_idx(Reg::Rax, Reg::R12, Reg::Rax, 0);
        // mov rax, [rbp + 0] -> needs mod=01 disp8=0: 48 8b 45 00
        a.load64(Reg::Rax, Reg::Rbp, 0);
        // mov rax, [rsp + 0] -> needs SIB 0x24: 48 8b 04 24
        a.load64(Reg::Rax, Reg::Rsp, 0);
        assert_eq!(
            a.try_finish().expect("valid x64 label fixups"),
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
            a.try_finish().expect("valid x64 label fixups"),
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
        a.jcc(Cc::E, exit); // forward -> 6 bytes (0f 84 rel32)
        a.jmp(top); // backward short -> 2 bytes (eb rel8), disp = -(6 + 2) = -8
        a.jcc(Cc::Ne, top); // backward short -> 2 bytes (75 rel8), disp = -(6 + 2 + 2) = -10
        a.bind(exit);
        a.ret();
        let code = a.try_finish().expect("valid x64 label fixups");
        assert_eq!(&code[0..2], &[0x0f, 0x84]);
        assert_eq!(i32::from_le_bytes(code[2..6].try_into().unwrap()), 4);
        assert_eq!(&code[6..8], &[0xeb, (-8i8) as u8]);
        assert_eq!(&code[8..10], &[0x75, (-10i8) as u8]);
        assert_eq!(code[10], 0xc3);
    }

    #[test]
    fn encode_backward_branch_falls_back_to_rel32_beyond_i8() {
        let mut a = Asm::default();
        let top = a.label();
        a.bind(top);
        for _ in 0..130 {
            a.ret(); // 1-byte filler beyond -128 displacement
        }
        let jmp_pos = a.pos();
        a.jmp(top);
        let jcc_pos = a.pos();
        a.jcc(Cc::L, top);
        let code = a.try_finish().expect("valid x64 label fixups");
        assert_eq!(code[jmp_pos], 0xe9);
        assert_eq!(
            i32::from_le_bytes(code[jmp_pos + 1..jmp_pos + 5].try_into().unwrap()),
            -((jmp_pos + 5) as i32)
        );
        assert_eq!(&code[jcc_pos..jcc_pos + 2], &[0x0f, 0x8c]);
        assert_eq!(
            i32::from_le_bytes(code[jcc_pos + 2..jcc_pos + 6].try_into().unwrap()),
            -((jcc_pos + 6) as i32)
        );
    }

    #[test]
    fn encode_byte_store_with_sil_and_setcc_with_dil() {
        let mut a = Asm::default();
        // store8 [r12 + rax], rsi -> REX=0x41 (B=1 for r12, forced REX for sil!)
        a.store8_idx(Reg::R12, Reg::Rax, 0, Reg::Rsi);
        // setne dil -> 40 0f 95 c7
        a.setcc(Cc::Ne, Reg::Rdi);
        assert_eq!(
            a.try_finish().expect("valid x64 label fixups"),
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

    #[test]
    fn encode_avx2_broadcast_and_fma3_instructions() {
        let mut a = Asm::default();
        // vpbroadcastd xmm0, xmm0 -> c4 e2 79 58 c0
        a.vpbroadcastd(Xmm::Xmm0, Xmm::Xmm0);
        // vfmadd231ps xmm2, xmm0, xmm1 -> c4 e2 79 b8 d1
        a.vfmadd231ps(Xmm::Xmm2, Xmm::Xmm0, Xmm::Xmm1);
        // vfnmadd231pd xmm2, xmm0, xmm1 -> c4 e2 f9 bc d1
        a.vfnmadd231pd(Xmm::Xmm2, Xmm::Xmm0, Xmm::Xmm1);
        assert_eq!(
            a.try_finish().expect("valid x64 label fixups"),
            &[
                0xc4, 0xe2, 0x79, 0x58, 0xc0, // vpbroadcastd xmm0, xmm0
                0xc4, 0xe2, 0x79, 0xb8, 0xd1, // vfmadd231ps xmm2, xmm0, xmm1
                0xc4, 0xe2, 0xf9, 0xbc, 0xd1, // vfnmadd231pd xmm2, xmm0, xmm1
            ]
        );
    }

    #[test]
    fn encode_t1_immediate_alu_shifts_and_disp_sib() {
        let mut a = Asm::default();
        // add r14d, 1 -> 41 83 c6 01
        a.add_ri32(Reg::R14, 1);
        // shl eax, 2 -> c1 e0 02
        a.shl_ri32(Reg::Rax, 2);
        // imul r15, r14, 3 -> 4d 6b fe 03
        a.imul_ri64(Reg::R15, Reg::R14, 3);
        // mov eax, [r12 + rcx + 16] -> 41 8b 44 0c 10
        a.load32_idx(Reg::Rax, Reg::R12, Reg::Rcx, 16);
        assert_eq!(
            a.try_finish().expect("valid x64 label fixups"),
            &[
                0x41, 0x83, 0xc6, 0x01, // add r14d, 1
                0xc1, 0xe0, 0x02, // shl eax, 2
                0x4d, 0x6b, 0xfe, 0x03, // imul r15, r14, 3
                0x41, 0x8b, 0x44, 0x0c, 0x10, // mov eax, [r12 + rcx + 16]
            ]
        );
        assert_eq!(Cc::L.invert(), Cc::Ge);
        assert_eq!(Cc::A.invert(), Cc::Be);
        assert_eq!(Cc::Ae.invert(), Cc::B);
        assert_eq!(Cc::E.invert(), Cc::Ne);
    }
}
