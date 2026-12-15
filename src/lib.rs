//! `sho`: x86-64-v3 WebAssembly microkernel and sandboxed browser substrate.

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
compile_error!("sho targets x86-64-v3 Linux hosts only");

pub mod binary;
pub mod compile;
pub mod fiber;
pub mod ipc;
pub mod kernel;
pub mod memory;
pub mod runtime;
pub mod trap;
pub mod validate;
pub mod x64;

/// Returns the crate version string.
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Returns the host OS virtual memory page size in bytes.
pub fn host_page_size() -> usize {
    // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions and returns a
    // positive page size on Linux.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(size).expect("positive host page size")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_non_empty() {
        assert!(!version().is_empty());
    }

    #[test]
    fn host_page_size_is_power_of_two() {
        let page = host_page_size();
        assert!(page >= 4096 && page.is_power_of_two());
    }
}
