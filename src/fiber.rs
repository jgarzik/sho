//! Lightweight guard-page x86-64 fibers and pure-Rust context switching.
//!
//! Each [`FiberStack`] reserves a stack region protected at its lowest pages by
//! a `PROT_NONE` guard slab plus [`HOST_STACK_HEADROOM_BYTES`] of native
//! headroom via RAII [`MmapRegion`]. Context switches save and restore only the
//! six SysV callee-saved GPRs (`rbx`, `rbp`, `r12`–`r15`) plus `rsp` via
//! machine code emitted by [`crate::x64::Asm`].

use std::sync::OnceLock;

use crate::memory::{CodeArena, CodeOffset, MapKind, MemoryError, MmapRegion, Prot, round_up_page};
use crate::x64::{Asm, Reg};

/// Default usable guest stack size per domain fiber (256 KiB).
pub const DEFAULT_FIBER_STACK_BYTES: usize = 256 * 1024;

/// Guaranteed native stack headroom above the `PROT_NONE` guard page for
/// Rust runtime helpers and host import callbacks (64 KiB).
pub const HOST_STACK_HEADROOM_BYTES: usize = 64 * 1024;

/// `PROT_NONE` guard slab below every fiber stack (64 KiB, zero physical RAM).
const STACK_GUARD_BYTES: usize = 64 * 1024;

/// Strongly-typed virtual address bounds for an active [`FiberStack`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StackBounds {
    pub guard_start: u64,
    pub guard_end: u64,
    pub host_limit: u64,
}

/// Guard-page-protected stack for one preemptible domain fiber.
pub struct FiberStack {
    region: MmapRegion,
    guard_len: usize,
    headroom_len: usize,
}

impl FiberStack {
    /// Allocates a fiber stack with `usable_bytes` of guest stack plus
    /// [`HOST_STACK_HEADROOM_BYTES`] of native headroom above a `PROT_NONE` guard slab.
    pub fn new(usable_bytes: usize) -> Result<Self, MemoryError> {
        let page = crate::host_page_size();
        let guard_len = round_up_page(STACK_GUARD_BYTES.max(page))?;
        let headroom_len = round_up_page(HOST_STACK_HEADROOM_BYTES.max(page))?;
        let aligned_usable = round_up_page(usable_bytes.max(page))?;
        let total_len = guard_len
            .checked_add(headroom_len)
            .and_then(|n| n.checked_add(aligned_usable))
            .ok_or(MemoryError::LimitExceeded)?;

        let mut region = MmapRegion::new(total_len, Prot::ReadWrite, MapKind::PrivateAnon)?;
        // Mark lowest pages `PROT_NONE` so stack overflow faults deterministically.
        // If `protect` fails, `region` automatically unmaps on drop.
        region.protect(0, guard_len, Prot::None)?;

        Ok(Self {
            region,
            guard_len,
            headroom_len,
        })
    }

    /// Returns strongly-typed guard-page and host-headroom bounds for this stack.
    #[inline]
    pub fn bounds(&self) -> StackBounds {
        let base = self.region.as_ptr() as u64;
        StackBounds {
            guard_start: base,
            guard_end: base + self.guard_len as u64,
            host_limit: base + (self.guard_len + self.headroom_len) as u64,
        }
    }

    /// Returns the 16-byte-aligned top address of the usable stack.
    #[inline]
    pub fn top(&self) -> usize {
        self.region.end() & !15
    }

    /// Initializes the top of the stack so the first [`fiber_switch`] invokes `entry(arg)`.
    ///
    /// Returns the initial `saved_rsp` to pass as `load_rsp` to [`fiber_switch`].
    pub fn init_frame(&mut self, entry: extern "C" fn(*mut u8) -> !, arg: *mut u8) -> usize {
        let top = self.top();
        let trampoline = fiber_code().trampoline as usize;
        // Layout downward from `top` (16-byte aligned):
        //   top -  8 : trampoline return address (popped by `ret` -> rsp == top, 16B aligned)
        //   top - 16 : rbx = 0
        //   top - 24 : rbp = 0
        //   top - 32 : r12 = entry
        //   top - 40 : r13 = arg
        //   top - 48 : r14 = 0
        //   top - 56 : r15 = 0  <-- initial saved_rsp
        let slots: [usize; 7] = [
            0,              // r15
            0,              // r14
            arg as usize,   // r13
            entry as usize, // r12
            0,              // rbp
            0,              // rbx
            trampoline,     // return address for `ret`
        ];
        let frame_bytes = std::mem::size_of_val(&slots);
        let sp = top - frame_bytes;
        let offset = sp - self.region.as_ptr() as usize;
        assert!(offset >= self.guard_len, "initial fiber frame enters guard");
        // SAFETY: `[offset, offset + frame_bytes)` lies inside writable stack pages above `guard_len`.
        let dst = unsafe { self.region.as_mut_slice(offset, frame_bytes) };
        let (chunks, rem) = dst.as_chunks_mut::<{ std::mem::size_of::<usize>() }>();
        debug_assert!(rem.is_empty());
        for (chunk, word) in chunks.iter_mut().zip(slots) {
            *chunk = word.to_ne_bytes();
        }
        sp
    }
}

type FiberSwitchFn = unsafe extern "C" fn(save_rsp: *mut usize, load_rsp: usize);

struct FiberCode {
    _arena: CodeArena,
    switch: FiberSwitchFn,
    trampoline: *const u8,
}

// SAFETY: Immutable `CodeArena` function pointers are safe to invoke from any thread.
unsafe impl Send for FiberCode {}
// SAFETY: `FiberCode` holds immutable executable x86-64 fiber-switch code.
unsafe impl Sync for FiberCode {}

fn fiber_code() -> &'static FiberCode {
    static CODE: OnceLock<FiberCode> = OnceLock::new();
    CODE.get_or_init(|| {
        let mut asm = Asm::with_capacity(64);

        let switch_lbl = asm.label();
        asm.bind(switch_lbl);
        // SysV: rdi = save_rsp (*mut usize), rsi = load_rsp (usize)
        asm.push(Reg::Rbx);
        asm.push(Reg::Rbp);
        asm.push(Reg::R12);
        asm.push(Reg::R13);
        asm.push(Reg::R14);
        asm.push(Reg::R15);
        asm.store64(Reg::Rdi, 0, Reg::Rsp);
        asm.mov_rr64(Reg::Rsp, Reg::Rsi);
        asm.pop(Reg::R15);
        asm.pop(Reg::R14);
        asm.pop(Reg::R13);
        asm.pop(Reg::R12);
        asm.pop(Reg::Rbp);
        asm.pop(Reg::Rbx);
        asm.ret();

        let tramp_lbl = asm.label();
        asm.bind(tramp_lbl);
        // Entered with rsp % 16 == 0, r12 = entry_fn, r13 = arg.
        asm.mov_rr64(Reg::Rdi, Reg::R13);
        asm.call_r(Reg::R12);
        asm.ud2();

        let switch_off = CodeOffset(asm.label_offset(switch_lbl).expect("bound switch"));
        let tramp_off = CodeOffset(asm.label_offset(tramp_lbl).expect("bound trampoline"));
        let code = asm.try_finish().expect("valid fiber switch stub");
        let arena = CodeArena::publish(code).expect("publish fiber switch");
        // SAFETY: Emitted `fiber_switch` adheres strictly to SysV x86-64 ABI.
        let switch: FiberSwitchFn = unsafe { arena.fn_ptr(switch_off) };
        let trampoline = arena.ptr_at(tramp_off);
        FiberCode {
            _arena: arena,
            switch,
            trampoline,
        }
    })
}

/// Saves the current stack pointer into `*save_rsp` and resumes `load_rsp`.
///
/// # Safety
/// - `save_rsp` must be valid for writes and `load_rsp` must point to a suspended
///   frame created by [`FiberStack::init_frame`] or a prior [`fiber_switch`].
/// - The owning [`FiberStack`] must outlive any suspended frame on it.
/// - Thread-local state (such as `ACTIVE_TRAP_FRAME`, MXCSR, and x87 FCW) is NOT
///   switched; callers must manage [`crate::trap::TrapFrameGuard`] across switches.
#[inline]
pub unsafe fn fiber_switch(save_rsp: *mut usize, load_rsp: usize) {
    // SAFETY: Guaranteed by caller.
    unsafe { (fiber_code().switch)(save_rsp, load_rsp) }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct PingPong {
        sched_rsp: usize,
        fiber_rsp: usize,
        steps: Vec<u32>,
    }

    extern "C" fn ping_entry(arg: *mut u8) -> ! {
        // SAFETY: Test passes `&raw mut state` and never aliases `state` while the fiber runs.
        let state = unsafe { &mut *arg.cast::<PingPong>() };
        state.steps.push(1);
        // SAFETY: `state.sched_rsp` holds the live scheduler frame saved by `fiber_switch`.
        unsafe { fiber_switch(&raw mut state.fiber_rsp, state.sched_rsp) };
        state.steps.push(3);
        // SAFETY: `state.sched_rsp` holds the live scheduler frame saved by the second switch.
        unsafe { fiber_switch(&raw mut state.fiber_rsp, state.sched_rsp) };
        unreachable!("fiber never resumed after completion");
    }

    #[test]
    fn fiber_round_trip_yield_and_resume() {
        let mut stack = FiberStack::new(64 * 1024).expect("allocate fiber stack");
        let mut state = PingPong {
            sched_rsp: 0,
            fiber_rsp: 0,
            steps: Vec::new(),
        };
        state.fiber_rsp = stack.init_frame(ping_entry, (&raw mut state).cast::<u8>());

        // SAFETY: `state.fiber_rsp` was initialized by `FiberStack::init_frame` on `stack`.
        unsafe { fiber_switch(&raw mut state.sched_rsp, state.fiber_rsp) };
        state.steps.push(2);
        // SAFETY: `state.fiber_rsp` holds the suspended frame yielded by `ping_entry`.
        unsafe { fiber_switch(&raw mut state.sched_rsp, state.fiber_rsp) };
        state.steps.push(4);

        assert_eq!(state.steps, vec![1, 2, 3, 4]);
    }
}
