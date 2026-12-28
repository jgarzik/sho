# Linux Two-Tier Isolation & Deployment Guide

`sho` enforces a two-tier isolation architecture across `shoken` and `websho`
(matching modern browser SOTA without C/C++ dependencies):

1. **Micro boundary (in-process WASM SFI + native-code verifier):**
   - Single-mapping W^X `CodeArena`s (`PROT_READ | PROT_WRITE` -> `PROT_READ | PROT_EXEC`).
   - Fail-closed structural x86-64-v3 native-code verifier (`shoken::verify`)
     running before `mprotect(RX)` on all `shoken` WASM code (T1 baseline JIT,
     Cranelift T2/OSR, cached PIC artifacts, and build-time AOT): decodes
     every reachable instruction, enforces an x86-64-v3 opcode allowlist
     (rejecting EVEX, segment overrides, `syscall`, `int`/`int3`, `hlt`,
     privileged/far-jump instructions), validates CFG / jump-table / trap /
     stack-map boundaries, and enforces T1 pinned-register (`rbx`/`r12`) and
     SFI memory-write invariants.
   - 8 GiB / Memory64 `PROT_NONE` guard slabs and default-deny `CapTable`s.

2. **Macro boundary (OS processes + kernel confinement):**
   - `shojs`: keeps Node.js-compatible `CapTable` sandboxing (`--deny-*`,
     `--allow-*`, `--fuel`) with zero extra process-spawn overhead.
   - `websho`: spawns a fresh `execve` child renderer per top-level navigation
     with fresh ASLR, `env_clear()`, `close_range(4..)`, sealed `memfd` SPSC
     ring IPC (`shoken::OsProcessChannel`, `F_SEAL_SHRINK | F_SEAL_GROW |
     F_SEAL_SEAL`), and broker-owned read-only `SharedCodeMemfd` sharing
     (`F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL` transferred
     via `SCM_RIGHTS`). Untrusted renderers never write executable code caches.

## Confinement Layers (`shoken::sandbox`)

Every `websho` renderer enforces:

- **Always-on unprivileged core:**
  - `prctl(PR_SET_DUMPABLE, 0)` (blocks non-root `ptrace` & `/proc/<pid>/mem`).
  - Safe `setrlimit` caps: `RLIMIT_CORE = 0`, `RLIMIT_FSIZE = 0`,
    `RLIMIT_NOFILE = 128`, and post-boot `RLIMIT_CPU` when `--fuel` is set.
    (`RLIMIT_AS` is never set low because 32-bit WASM memories reserve 8 GiB
    `PROT_NONE` virtual guard slabs; `RLIMIT_NPROC` is never set low because
    Linux accounts it per-UID.)
  - `prctl(PR_SET_NO_NEW_PRIVS, 1)` + strict x86-64 `seccomp-bpf` allowlist
    blocking `openat`, `socket`, `execve`, non-thread `clone`/`fork`,
    `io_uring_setup`, `ptrace`, and broad `fcntl` (allowing only read-only
    `fcntl(F_GET_SEALS)` to verify kernel seals on broker-transferred fds).
- **Opportunistic (or `--strict-sandbox` mandatory) kernel isolation:**
  - `unshare(CLONE_NEWUSER | CLONE_NEWNET | CLONE_NEWNS | CLONE_NEWIPC)`
    with unprivileged 1:1 `<uid> <uid> 1` / `<gid> <gid> 1` mapping in
    `/proc/self/{setgroups,uid_map,gid_map}` and full capability drop
    (`PR_CAPBSET_DROP`, `PR_CAP_AMBIENT_CLEAR_ALL`, `capset` v3 to zero).
  - Parent-delegated cgroup v2 (`WEBSHO_CGROUP_DIR`) enabling `+memory +pids`
    in `cgroup.subtree_control` (when permitted) and writing `memory.max`
    (default 1 GiB) and `pids.max` (default 64) into per-child `sho-<pid>`
    sub-cgroups cleaned up automatically on exit. Missing controller files
    fail closed in `--strict-sandbox` and surface `cgroup_err` + stderr
    warning in `BestEffort` mode.

By default (`SandboxMode::BestEffort`), `websho` records active layers in
`SandboxReport` and proceeds with the always-on core + `seccomp-bpf` even on
hosts where unprivileged `CLONE_NEWUSER` is restricted. Pass `--strict-sandbox`
(`SandboxMode::Strict`) to fail closed unless full namespace (and configured
cgroup) isolation is active.

## Unprivileged User Namespaces on Ubuntu 24.04+ (AppArmor)

On Ubuntu 24.04+ with `kernel.apparmor_restrict_unprivileged_userns = 1`,
`unshare(CLONE_NEWUSER | CLONE_NEWNET | CLONE_NEWNS | CLONE_NEWIPC)` still
succeeds and isolates all four namespaces (with AppArmor confining the child
under `unprivileged_userns` as unmapped `overflowuid`), while blocking
in-namespace `CAP_SETUID`/`CAP_SETGID` (`/proc/self/{setgroups,uid_map,gid_map}`).
If you want 1:1 UID/GID maps inside the user namespace (or run on a host where
a stricter AppArmor policy denies `unshare(CLONE_NEWUSER)` itself), install a
minimal profile (adjusting the binary path):

```apparmor
abi <abi/4.0>,
include <tunables/global>

profile websho /usr/local/bin/websho flags=(unconfined) {
  userns,
  include if exists <local/websho>
}
```

Reload AppArmor with `sudo apparmor_parser -r /etc/apparmor.d/websho`.

## Delegating a cgroup v2 Directory (`WEBSHO_CGROUP_DIR`)

To enforce kernel `memory.max` and `pids.max` caps on each renderer child
without running `websho` as root, run inside a delegated systemd user scope.
Because cgroup v2 forbids enabling controllers in `cgroup.subtree_control` on a
non-root cgroup that still directly contains processes ("no internal process
constraint"), move the parent broker into a `broker` leaf sub-cgroup first,
enable `+memory +pids` on the delegated scope directory, and point
`WEBSHO_CGROUP_DIR` at the scope directory:

```bash
# Example via systemd-run with Delegate=yes:
systemd-run --user --scope -p Delegate=yes -- \
  bash -c '
    SCOPE="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
    mkdir -p "$SCOPE/broker"
    echo $$ > "$SCOPE/broker/cgroup.procs"
    echo "+memory +pids" > "$SCOPE/cgroup.subtree_control"
    export WEBSHO_CGROUP_DIR="$SCOPE"
    exec websho --strict-sandbox https://example.com
  '
```
