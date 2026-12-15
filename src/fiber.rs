//! Lightweight guard-page x86-64 fibers and pure-Rust context switching.
//!
//! Each [`FiberStack`] reserves a stack region protected at its lowest page by
//! a `PROT_NONE` guard page so unbounded recursion triggers `SIGSEGV` ->
//! `Trap::CallStackExhausted`. Context switches save and restore only the six
//! SysV callee-saved GPRs (`rbx`, `rbp`, `r12`–`r15`) plus `rsp` via machine
//! code emitted by [`crate::x64::Asm`].

use std::ptr::{self, NonNull};
use std::sync::OnceLock;

use crate::memory::{CodeArena, MemoryError};
use crate::x64::{Asm, Reg};

/// Default usable guest stack size per domain fiber (256 KiB).
pub const DEFAULT_FIBER_STACK_BYTES: usize = 256 * 1024;

/// Guaranteed native stack headroom above the `PROT_NONE` guard page for
/// Rust runtime helpers and host import callbacks (64 KiB).
pub const HOST_STACK_HEADROOM_BYTES: usize = 64 * 1024;

/// `PROT_NONE` guard slab below every fiber stack (64 KiB, zero physical RAM).
const STACK_GUARD_BYTES: usize = 64 * 1024;

/// Guard-page-protected stack for one preemptible domain fiber.
pub struct FiberStack {
    base: NonNull<u8>,
    total_len: usize,
    guard_len: usize,
    headroom_len: usize,
}

// SAFETY: A `FiberStack` is exclusively owned by its domain and only active on
// one worker thread at a time.
unsafe impl Send for FiberStack {}

impl FiberStack {
    /// Allocates a fiber stack with `usable_bytes` of guest stack plus
    /// [`HOST_STACK_HEADROOM_BYTES`] of native headroom above a `PROT_NONE` guard slab.
    pub fn new(usable_bytes: usize) -> Result<Self, MemoryError> {
        let page = crate::host_page_size();
        let guard_len = (STACK_GUARD_BYTES.max(page) + page - 1) & !(page - 1);
        let headroom_len = (HOST_STACK_HEADROOM_BYTES.max(page) + page - 1) & !(page - 1);
        let aligned_usable = (usable_bytes.max(page) + page - 1) & !(page - 1);
        let total_len = guard_len
            .checked_add(headroom_len)
            .and_then(|n| n.checked_add(aligned_usable))
            .ok_or(MemoryError::LimitExceeded)?;

        // SAFETY: Anonymous private RW stack allocation.
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                total_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            return Err(MemoryError::MmapFailed(err));
        }
        let base = NonNull::new(raw.cast::<u8>()).ok_or(MemoryError::MmapFailed(0))?;

        // Mark lowest page `PROT_NONE` so stack overflow faults deterministically.
        // SAFETY: `[base, base + guard_len)` lies inside the mapping.
        let rc = unsafe {
            libc::mprotect(
                base.as_ptr().cast::<libc::c_void>(),
                guard_len,
                libc::PROT_NONE,
            )
        };
        if rc != 0 {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            unsafe {
                libc::munmap(base.as_ptr().cast::<libc::c_void>(), total_len);
            }
            return Err(MemoryError::MprotectFailed(err));
        }

        Ok(Self {
            base,
            total_len,
            guard_len,
            headroom_len,
        })
    }

    /// Returns `(start, end)` addresses of the `PROT_NONE` stack guard page.
    #[inline]
    pub fn guard_range(&self) -> (u64, u64) {
        let start = self.base.as_ptr() as u64;
        (start, start + self.guard_len as u64)
    }

    /// Returns the minimum `rsp` allowed for guest JIT frames, preserving
    /// [`HOST_STACK_HEADROOM_BYTES`] above the `PROT_NONE` guard page for host helpers.
    #[inline]
    pub fn host_stack_limit(&self) -> u64 {
        self.base.as_ptr() as u64 + (self.guard_len + self.headroom_len) as u64
    }

    /// Returns the 16-byte-aligned top address of the usable stack.
    #[inline]
    pub fn top(&self) -> usize {
        (self.base.as_ptr() as usize + self.total_len) & !15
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
        let sp = top - slots.len() * std::mem::size_of::<usize>();
        // SAFETY: `sp` lies inside the writable stack region (`total_len - guard_len >= page`).
        unsafe {
            ptr::copy_nonoverlapping(slots.as_ptr(), sp as *mut usize, slots.len());
        }
        sp
    }
}

impl Drop for FiberStack {
    fn drop(&mut self) {
        // SAFETY: `self.base` was mapped with length `self.total_len`.
        unsafe {
            libc::munmap(self.base.as_ptr().cast::<libc::c_void>(), self.total_len);
        }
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

        let switch_off = asm.label_offset(switch_lbl).expect("bound switch");
        let tramp_off = asm.label_offset(tramp_lbl).expect("bound trampoline");
        let code = asm.finish();
        let arena = CodeArena::publish(code).expect("publish fiber switch");
        // SAFETY: Emitted `fiber_switch` adheres strictly to SysV x86-64 ABI.
        let switch: FiberSwitchFn = unsafe { std::mem::transmute(arena.ptr_at(switch_off)) };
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
/// `save_rsp` must be valid for writes and `load_rsp` must point to a suspended
/// frame created by [`FiberStack::init_frame`] or a prior [`fiber_switch`].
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
        let state = unsafe { &mut *arg.cast::<PingPong>() };
        state.steps.push(1);
        unsafe { fiber_switch(&raw mut state.fiber_rsp, state.sched_rsp) };
        state.steps.push(3);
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

        unsafe { fiber_switch(&raw mut state.sched_rsp, state.fiber_rsp) };
        state.steps.push(2);
        unsafe { fiber_switch(&raw mut state.sched_rsp, state.fiber_rsp) };
        state.steps.push(4);

        assert_eq!(state.steps, vec![1, 2, 3, 4]);
    }
}
