//! Capability tables and bounded IPC channels.
//!
//! Domains hold zero ambient authority. Every external resource or peer channel
//! is referenced through a generation-checked [`CapHandle`] carrying explicit
//! [`Rights`]. Channels expose one uniform transport abstraction
//! ([`ChannelTransport`]) behind `sho.ring_enter`.

use std::collections::VecDeque;
use std::fmt;
use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::os::fd::{AsRawFd, IntoRawFd, OwnedFd, RawFd};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use crate::io as sys_io;

/// Acquires `m`, recovering transparently if a previous holder panicked so a
/// domain panic never cascades into worker-thread panics or `Kernel::drop`
/// deadlocks.
#[inline]
pub(crate) fn lock_unpoisoned<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Default maximum number of OS file descriptors (files, dirs, sockets, pipes,
/// pidfds) concurrently owned by a single domain's [`CapTable`].
pub const DEFAULT_MAX_OPEN_FDS: usize = 256;

/// Allocates a synthetic [`DomainId`] in the host-reserved upper bit range
/// (`bit 63 = 1`) for host blocking calls and [`crate::CompletionRing`] waiters.
pub(crate) fn alloc_host_waiter_id() -> DomainId {
    static NEXT_HOST_WAITER: AtomicU64 = AtomicU64::new(1u64 << 63);
    DomainId(NEXT_HOST_WAITER.fetch_add(1, Ordering::Relaxed))
}

/// Unique identifier for a scheduled domain inside a kernel instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DomainId(pub u64);

/// Explicit capability permission bitmask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rights(u32);

impl Rights {
    pub const NONE: Self = Self(0);
    pub const SEND: Self = Self(1 << 0);
    pub const RECV: Self = Self(1 << 1);
    pub const LOG: Self = Self(1 << 2);
    pub const CODE_LOAD: Self = Self(1 << 3);

    // Filesystem & stream rights.
    pub const FS_READ: Self = Self(1 << 4);
    pub const FS_WRITE: Self = Self(1 << 5);
    pub const FS_CREATE: Self = Self(1 << 6);
    pub const FS_DELETE: Self = Self(1 << 7);
    pub const FS_STAT: Self = Self(1 << 8);
    pub const FS_OPEN: Self = Self(1 << 9);
    pub const FS_READ_ONLY: Self = Self(Self::FS_READ.0 | Self::FS_STAT.0 | Self::FS_OPEN.0);
    pub const FS_ALL: Self = Self(
        Self::FS_READ.0
            | Self::FS_WRITE.0
            | Self::FS_CREATE.0
            | Self::FS_DELETE.0
            | Self::FS_STAT.0
            | Self::FS_OPEN.0,
    );

    // Networking rights.
    pub const NET_BIND: Self = Self(1 << 10);
    pub const NET_ACCEPT: Self = Self(1 << 11);
    pub const NET_CONNECT: Self = Self(1 << 12);
    pub const NET_SEND: Self = Self(1 << 13);
    pub const NET_RECV: Self = Self(1 << 14);
    pub const NET_CTL: Self = Self(1 << 15);
    pub const NET_ALL: Self = Self(
        Self::NET_BIND.0
            | Self::NET_ACCEPT.0
            | Self::NET_CONNECT.0
            | Self::NET_SEND.0
            | Self::NET_RECV.0
            | Self::NET_CTL.0,
    );

    // Child process rights.
    pub const PROC_WAIT: Self = Self(1 << 16);
    pub const PROC_KILL: Self = Self(1 << 17);
    pub const PROC_ALL: Self = Self(Self::PROC_WAIT.0 | Self::PROC_KILL.0);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline]
    pub const fn contains(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }
}

/// Generation-checked capability handle exposed to 32-bit WASM guests.
///
/// Layout: bits `0..16` store the table slot index; bits `16..31` store a
/// non-zero generation counter (keeping the value positive as an `i32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CapHandle(u32);

impl CapHandle {
    pub const fn from_parts(slot: u16, generation: u16) -> Self {
        let g = (generation & 0x7fff) as u32;
        Self((g << 16) | (slot as u32))
    }

    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    pub const fn raw(self) -> u32 {
        self.0
    }

    pub const fn slot(self) -> usize {
        (self.0 & 0xffff) as usize
    }

    pub const fn generation(self) -> u16 {
        ((self.0 >> 16) & 0x7fff) as u16
    }
}

/// Errors returned by capability table validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapError {
    InvalidHandle,
    StaleHandle,
    InsufficientRights,
    WrongResourceType,
    TableFull,
    FdLimitExceeded,
}

impl fmt::Display for CapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHandle => write!(f, "invalid capability handle"),
            Self::StaleHandle => write!(f, "stale or revoked capability handle"),
            Self::InsufficientRights => write!(f, "insufficient capability rights"),
            Self::WrongResourceType => write!(f, "capability handle refers to wrong resource type"),
            Self::TableFull => write!(f, "capability table full"),
            Self::FdLimitExceeded => write!(f, "domain open file descriptor limit exceeded"),
        }
    }
}

impl std::error::Error for CapError {}

/// IP address/CIDR + optional port filter rule used by [`NetPolicy`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetAddrRule {
    /// Network address (IPv4 or IPv6).
    pub ip: IpAddr,
    /// Prefix length (`0..=32` for IPv4, `0..=128` for IPv6).
    pub prefix_len: u8,
    /// Optional exact port restriction (`None` allows any port).
    pub port: Option<u16>,
}

fn canonicalize_ip(addr: IpAddr) -> IpAddr {
    match addr {
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => IpAddr::V4(v4),
            None => IpAddr::V6(v6),
        },
        v4 => v4,
    }
}

impl NetAddrRule {
    /// Creates a rule matching an exact IP address (and optional port).
    pub const fn exact(ip: IpAddr, port: Option<u16>) -> Self {
        let prefix_len = match ip {
            IpAddr::V4(_) => 32,
            IpAddr::V6(_) => 128,
        };
        Self {
            ip,
            prefix_len,
            port,
        }
    }

    /// Creates a CIDR prefix rule matching any IP in `ip/prefix_len` (and optional port).
    pub const fn cidr(ip: IpAddr, prefix_len: u8, port: Option<u16>) -> Self {
        Self {
            ip,
            prefix_len,
            port,
        }
    }

    /// Returns `true` if `addr` matches this rule's IP/CIDR (ignoring port),
    /// canonicalizing IPv4-mapped IPv6 addresses (`::ffff:a.b.c.d`) on both the
    /// rule and the target address.
    pub fn matches_ip(&self, addr: IpAddr) -> bool {
        let target = canonicalize_ip(addr);
        let (rule_ip, rule_prefix) = match self.ip {
            IpAddr::V6(v6) if self.prefix_len >= 96 => match v6.to_ipv4_mapped() {
                Some(v4) => (IpAddr::V4(v4), (self.prefix_len - 96).min(32)),
                None => (IpAddr::V6(v6), self.prefix_len.min(128)),
            },
            IpAddr::V6(v6) => (IpAddr::V6(v6), self.prefix_len.min(128)),
            IpAddr::V4(v4) => (IpAddr::V4(v4), self.prefix_len.min(32)),
        };
        match (rule_ip, target) {
            (IpAddr::V4(net), IpAddr::V4(t)) => {
                if rule_prefix == 0 {
                    true
                } else if rule_prefix >= 32 {
                    net == t
                } else {
                    let mask = !0u32 << (32 - rule_prefix);
                    (u32::from(net) & mask) == (u32::from(t) & mask)
                }
            }
            (IpAddr::V6(net), IpAddr::V6(t)) => {
                if rule_prefix == 0 {
                    true
                } else if rule_prefix >= 128 {
                    net == t
                } else {
                    let mask = !0u128 << (128 - rule_prefix);
                    (u128::from(net) & mask) == (u128::from(t) & mask)
                }
            }
            _ => false,
        }
    }

    /// Returns `true` if `(addr, port)` matches this rule.
    pub fn matches(&self, addr: IpAddr, port: u16) -> bool {
        if let Some(p) = self.port
            && p != port
        {
            return false;
        }
        self.matches_ip(addr)
    }
}

/// Default-deny network capability policy attached to a domain's [`CapTable`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NetPolicy {
    pub allow_tcp_connect: bool,
    pub allow_tcp_listen: bool,
    pub allow_udp: bool,
    pub allow_unix: bool,
    pub allow_dns: bool,
    /// When non-empty, outbound TCP/UDP destinations must match at least one rule.
    pub allowed_connect_addrs: Vec<NetAddrRule>,
    /// When non-empty, local TCP/UDP bind ports must appear in this list (`0` = ephemeral).
    pub allowed_bind_ports: Vec<u16>,
    /// When non-empty, Unix domain socket paths must start with one of these prefixes.
    pub allowed_unix_prefixes: Vec<PathBuf>,
}

impl NetPolicy {
    /// Strictly default-deny policy permitting no sockets or DNS.
    pub fn deny_all() -> Self {
        Self::default()
    }

    /// Permissive policy allowing TCP, UDP, Unix sockets, and DNS (for Node-compatible apps).
    pub fn allow_all() -> Self {
        Self {
            allow_tcp_connect: true,
            allow_tcp_listen: true,
            allow_udp: true,
            allow_unix: true,
            allow_dns: true,
            allowed_connect_addrs: Vec::new(),
            allowed_bind_ports: Vec::new(),
            allowed_unix_prefixes: Vec::new(),
        }
    }

    /// Loopback-only policy (`127.0.0.0/8` and `::1`) for local testing and sandboxes.
    pub fn loopback_only() -> Self {
        Self {
            allow_tcp_connect: true,
            allow_tcp_listen: true,
            allow_udp: true,
            allow_unix: false,
            allow_dns: false,
            allowed_connect_addrs: vec![
                NetAddrRule::cidr(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 0)), 8, None),
                NetAddrRule::exact(IpAddr::V6(Ipv6Addr::LOCALHOST), None),
            ],
            allowed_bind_ports: Vec::new(),
            allowed_unix_prefixes: Vec::new(),
        }
    }

    /// Validates whether creating a socket of `(domain, sock_type)` is allowed.
    pub fn allows_socket(&self, domain: i32, sock_type: i32) -> bool {
        match (domain, sock_type) {
            (libc::AF_INET | libc::AF_INET6, libc::SOCK_STREAM) => {
                self.allow_tcp_connect || self.allow_tcp_listen
            }
            (libc::AF_INET | libc::AF_INET6, libc::SOCK_DGRAM) => self.allow_udp,
            (libc::AF_UNIX, libc::SOCK_STREAM | libc::SOCK_DGRAM) => self.allow_unix,
            _ => false,
        }
    }

    /// Validates whether connecting/sending to IP `(addr, port)` is allowed.
    pub fn allows_ip_connect(&self, is_tcp: bool, addr: IpAddr, port: u16) -> bool {
        let base_ok = if is_tcp {
            self.allow_tcp_connect
        } else {
            self.allow_udp
        };
        if !base_ok {
            return false;
        }
        if self.allowed_connect_addrs.is_empty() {
            return true;
        }
        self.allowed_connect_addrs
            .iter()
            .any(|rule| rule.matches(addr, port))
    }

    /// Validates whether binding a TCP/UDP socket on `(addr, port)` is allowed.
    pub fn allows_ip_bind(&self, is_tcp: bool, addr: IpAddr, port: u16) -> bool {
        let base_ok = if is_tcp {
            self.allow_tcp_listen
        } else {
            self.allow_udp
        };
        if !base_ok {
            return false;
        }
        if !self.allowed_bind_ports.is_empty() && !self.allowed_bind_ports.contains(&port) {
            return false;
        }
        // When IP allowlist rules are configured (e.g. `loopback_only`), require
        // the bind address itself to match an allowed IP/CIDR (blocking `0.0.0.0`
        // / `::` wildcard binds on all host interfaces).
        if !self.allowed_connect_addrs.is_empty()
            && !self
                .allowed_connect_addrs
                .iter()
                .any(|r| r.matches_ip(addr))
        {
            return false;
        }
        true
    }

    /// Validates and pins a Unix socket `path` strictly beneath an allowed prefix.
    ///
    /// Returns `Ok(None)` when `allowed_unix_prefixes` is empty (`allow_all` mode),
    /// or `Ok(Some((parent_fd, sockaddr, len)))` targeting `/proc/self/fd/<parent_fd>/<leaf>`
    /// when prefix-confined. Fails closed if a prefix cannot be opened or if the leaf
    /// is a symlink.
    pub(crate) fn resolve_unix_path(
        &self,
        path: &Path,
    ) -> Result<Option<(OwnedFd, libc::sockaddr_storage, libc::socklen_t)>, i32> {
        if !self.allow_unix {
            return Err(libc::EPERM);
        }
        // Reject `..` and `.` components so lexical prefix checks cannot be bypassed.
        if path
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::CurDir))
        {
            return Err(libc::EPERM);
        }
        if self.allowed_unix_prefixes.is_empty() {
            return Ok(None);
        }
        let mut last_err = libc::EPERM;
        for prefix in &self.allowed_unix_prefixes {
            if path.strip_prefix(prefix).is_err() {
                continue;
            }
            match sys_io::resolve_unix_path_beneath(prefix, path) {
                Ok(resolved) => return Ok(Some(resolved)),
                Err(e) => last_err = e,
            }
        }
        Err(last_err)
    }

    /// Validates whether binding or connecting to Unix socket `path` is allowed.
    ///
    /// Fails closed when configured prefixes cannot be opened or when the target
    /// leaf is a symlink.
    pub fn allows_unix_path(&self, path: &Path) -> bool {
        self.resolve_unix_path(path).is_ok()
    }
}

/// Default-deny child-process spawning policy attached to a domain's [`CapTable`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProcPolicy {
    pub allow_spawn: bool,
    /// When non-empty, only exact absolute program paths listed here may be spawned.
    pub allowed_programs: Vec<PathBuf>,
    /// Maximum concurrently active child processes owned by the domain (default: 16).
    pub max_children: usize,
    /// Optional allowlist of guest-supplied environment variable names.
    pub allowed_env_keys: Option<Vec<String>>,
    /// Allows dynamic-loader and command-hook env vars (`LD_*`, `BASH_ENV`, `PATH`, etc.).
    /// Strictly `false` by default so guest env cannot defeat `allowed_programs`.
    pub allow_unsafe_env: bool,
}

impl Default for ProcPolicy {
    fn default() -> Self {
        Self {
            allow_spawn: false,
            allowed_programs: Vec::new(),
            max_children: 16,
            allowed_env_keys: None,
            allow_unsafe_env: false,
        }
    }
}

fn is_dangerous_env_key(key: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    if upper.starts_with("LD_") || upper.starts_with("BASH_FUNC_") {
        return true;
    }
    matches!(
        upper.as_str(),
        "GLIBC_TUNABLES"
            | "GCONV_PATH"
            | "GETCONF_DIR"
            | "HOSTALIASES"
            | "LOCALDOMAIN"
            | "LOCPATH"
            | "MALLOC_TRACE"
            | "NIS_PATH"
            | "NLSPATH"
            | "RESOLV_HOST_CONF"
            | "RES_OPTIONS"
            | "IFS"
            | "ENV"
            | "BASH_ENV"
            | "ZDOTDIR"
            | "CDPATH"
            | "GLOBIGNORE"
            | "PYTHONSTARTUP"
            | "PYTHONPATH"
            | "PYTHONHOME"
            | "NODE_OPTIONS"
            | "NODE_PATH"
            | "RUBYOPT"
            | "PERL5OPT"
            | "PERL5LIB"
            | "PERLLIB"
            | "GIT_SSH"
            | "GIT_SSH_COMMAND"
            | "GIT_EXEC_PATH"
            | "GIT_TEMPLATE_DIR"
            | "GIT_CONFIG_PARAMETERS"
            | "GIT_CONFIG_COUNT"
            | "GIT_EXTERNAL_DIFF"
            | "EDITOR"
            | "VISUAL"
            | "PAGER"
            | "SHELL"
            | "PATH"
    )
}

impl ProcPolicy {
    /// Strictly default-deny policy forbidding child process spawning.
    pub fn deny_all() -> Self {
        Self::default()
    }

    /// Returns `true` if `program` is allowed to be spawned under this policy.
    ///
    /// Always requires an absolute path without `..` segments so a guest cannot
    /// resolve a relative executable against a guest-controlled `cwd_fd`.
    pub fn allows_program(&self, program: &Path) -> bool {
        if !self.allow_spawn || !program.is_absolute() {
            return false;
        }
        if program
            .components()
            .any(|c| matches!(c, Component::ParentDir))
        {
            return false;
        }
        if self.allowed_programs.is_empty() {
            return true;
        }
        self.allowed_programs
            .iter()
            .any(|p| p.is_absolute() && p == program)
    }

    /// Returns `true` if guest-supplied environment variable key `key` is permitted.
    pub fn allows_env_key(&self, key: &str) -> bool {
        if key.is_empty() || key.contains('=') || key.contains('\0') {
            return false;
        }
        if !self.allow_unsafe_env && is_dangerous_env_key(key) {
            return false;
        }
        if let Some(allowed) = &self.allowed_env_keys {
            return allowed.iter().any(|k| k == key);
        }
        true
    }
}

/// Errors returned by bounded channel operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelError {
    Empty,
    Full,
    Closed,
    MessageTooLarge,
    /// Queued message length exceeds the caller's receive buffer capacity.
    /// Carries the exact required byte length; the message remains queued.
    BufferTooSmall(usize),
}

/// Callback invoked by a channel to wake a parked domain onto the SMP scheduler.
pub type WakeFn = Arc<dyn Fn(DomainId) + Send + Sync>;

struct ChannelInner {
    queue: VecDeque<Vec<u8>>,
    queued_bytes: usize,
    max_messages: usize,
    max_bytes: usize,
    open_senders: usize,
    open_receivers: usize,
    waiting_senders: VecDeque<(DomainId, WakeFn)>,
    waiting_receivers: VecDeque<(DomainId, WakeFn)>,
}

/// In-process bounded message channel with backpressure and waiter wakeup.
pub struct InProcessChannel {
    inner: Mutex<ChannelInner>,
}

impl InProcessChannel {
    fn new(max_messages: usize, max_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(ChannelInner {
                queue: VecDeque::new(),
                queued_bytes: 0,
                max_messages: max_messages.max(1),
                max_bytes: max_bytes.max(1),
                open_senders: 1,
                open_receivers: 1,
                waiting_senders: VecDeque::new(),
                waiting_receivers: VecDeque::new(),
            }),
        })
    }

    /// Maximum total buffered bytes (and maximum single-message size) for this channel.
    pub fn max_bytes(&self) -> usize {
        lock_unpoisoned(&self.inner).max_bytes
    }

    /// Attempts to enqueue `msg` without blocking.
    ///
    /// If the queue is full and `waiter` is `Some`, registers the waiter while
    /// holding the channel lock so no wakeup can be lost before the caller parks.
    pub fn try_send(
        &self,
        msg: Vec<u8>,
        waiter: Option<(DomainId, WakeFn)>,
    ) -> Result<(), (ChannelError, Vec<u8>)> {
        let wake_targets: Vec<(DomainId, WakeFn)> = {
            let mut inner = lock_unpoisoned(&self.inner);
            if inner.open_receivers == 0 {
                return Err((ChannelError::Closed, msg));
            }
            if msg.len() > inner.max_bytes {
                return Err((ChannelError::MessageTooLarge, msg));
            }
            if inner.queue.len() >= inner.max_messages
                || inner.queued_bytes + msg.len() > inner.max_bytes
            {
                if let Some((dom, wake)) = waiter {
                    if let Some(existing) =
                        inner.waiting_senders.iter_mut().find(|(id, _)| *id == dom)
                    {
                        existing.1 = wake;
                    } else {
                        inner.waiting_senders.push_back((dom, wake));
                    }
                }
                return Err((ChannelError::Full, msg));
            }
            inner.queued_bytes += msg.len();
            inner.queue.push_back(msg);
            // Wake all waiting receivers so a running/short-buffer waiter never
            // starves a sibling receiver sharing the channel.
            inner.waiting_receivers.drain(..).collect()
        };
        for (dom, wake) in wake_targets {
            wake(dom);
        }
        Ok(())
    }

    /// Attempts to dequeue one message without blocking.
    ///
    /// If the queue is empty and `waiter` is `Some`, registers the waiter under
    /// the channel lock so no wakeup can be lost before the caller parks.
    pub fn try_recv(&self, waiter: Option<(DomainId, WakeFn)>) -> Result<Vec<u8>, ChannelError> {
        self.try_recv_bounded(usize::MAX, waiter)
    }

    /// Attempts to dequeue one message whose byte length fits in `max_len`.
    ///
    /// If the head message exceeds `max_len`, leaves it untouched at the front
    /// of the queue and returns `Err(ChannelError::BufferTooSmall(actual_len))`
    /// without waking senders or registering `waiter`.
    pub fn try_recv_bounded(
        &self,
        max_len: usize,
        waiter: Option<(DomainId, WakeFn)>,
    ) -> Result<Vec<u8>, ChannelError> {
        let (msg, wake_targets) = {
            let mut inner = lock_unpoisoned(&self.inner);
            if let Some(front) = inner.queue.front() {
                if front.len() > max_len {
                    (Err(ChannelError::BufferTooSmall(front.len())), Vec::new())
                } else {
                    let msg = inner.queue.pop_front().expect("checked front");
                    inner.queued_bytes -= msg.len();
                    // Wake all waiting senders so freeing a large message unblocks
                    // multiple smaller blocked senders and prevents head-of-line deadlock.
                    let wakes: Vec<_> = inner.waiting_senders.drain(..).collect();
                    (Ok(msg), wakes)
                }
            } else if inner.open_senders == 0 {
                (Err(ChannelError::Closed), Vec::new())
            } else {
                if let Some((dom, wake)) = waiter {
                    if let Some(existing) = inner
                        .waiting_receivers
                        .iter_mut()
                        .find(|(id, _)| *id == dom)
                    {
                        existing.1 = wake;
                    } else {
                        inner.waiting_receivers.push_back((dom, wake));
                    }
                }
                (Err(ChannelError::Empty), Vec::new())
            }
        };
        for (dom, wake) in wake_targets {
            wake(dom);
        }
        msg
    }

    /// Removes any waiting sender or receiver entries belonging to `dom_id`.
    pub fn remove_waiter(&self, dom_id: DomainId) {
        let mut inner = lock_unpoisoned(&self.inner);
        inner.waiting_senders.retain(|(id, _)| *id != dom_id);
        inner.waiting_receivers.retain(|(id, _)| *id != dom_id);
    }

    fn clone_endpoint_counts(&self, rights: Rights) -> bool {
        let mut inner = lock_unpoisoned(&self.inner);
        if rights.contains(Rights::SEND) && inner.open_senders == 0 {
            return false;
        }
        if rights.contains(Rights::RECV) && inner.open_receivers == 0 {
            return false;
        }
        if rights.contains(Rights::SEND) {
            inner.open_senders += 1;
        }
        if rights.contains(Rights::RECV) {
            inner.open_receivers += 1;
        }
        true
    }

    fn close_sender(&self) {
        let wakes: Vec<(DomainId, WakeFn)> = {
            let mut inner = lock_unpoisoned(&self.inner);
            inner.open_senders = inner.open_senders.saturating_sub(1);
            if inner.open_senders == 0 {
                inner.waiting_receivers.drain(..).collect()
            } else {
                Vec::new()
            }
        };
        for (dom, wake) in wakes {
            wake(dom);
        }
    }

    fn close_receiver(&self) {
        let wakes: Vec<(DomainId, WakeFn)> = {
            let mut inner = lock_unpoisoned(&self.inner);
            inner.open_receivers = inner.open_receivers.saturating_sub(1);
            if inner.open_receivers == 0 {
                inner.waiting_senders.drain(..).collect()
            } else {
                Vec::new()
            }
        };
        for (dom, wake) in wakes {
            wake(dom);
        }
    }
}

/// Transport backing a capability-addressed IPC channel behind `sho.ring_enter`.
#[derive(Clone)]
pub enum ChannelTransport {
    InProcess(Arc<InProcessChannel>),
}

/// Directional endpoint for a bounded IPC channel.
pub struct ChannelEndpoint {
    transport: ChannelTransport,
    rights: Rights,
    closed: bool,
}

impl ChannelEndpoint {
    /// Creates a connected `(sender, receiver)` pair with bounded capacity.
    pub fn pair(max_messages: usize, max_bytes: usize) -> (Self, Self) {
        let ch = InProcessChannel::new(max_messages, max_bytes);
        let tx = Self {
            transport: ChannelTransport::InProcess(Arc::clone(&ch)),
            rights: Rights::SEND,
            closed: false,
        };
        let rx = Self {
            transport: ChannelTransport::InProcess(ch),
            rights: Rights::RECV,
            closed: false,
        };
        (tx, rx)
    }

    #[inline]
    pub const fn rights(&self) -> Rights {
        self.rights
    }

    #[inline]
    pub const fn is_closed(&self) -> bool {
        self.closed
    }

    #[inline]
    pub fn transport(&self) -> &ChannelTransport {
        &self.transport
    }

    /// Clones this endpoint (incrementing the underlying open sender/receiver
    /// reference count) if it has not been closed yet.
    pub fn try_clone(&self) -> Option<Self> {
        if self.closed {
            return None;
        }
        match &self.transport {
            ChannelTransport::InProcess(ch) => {
                if !ch.clone_endpoint_counts(self.rights) {
                    return None;
                }
            }
        }
        Some(Self {
            transport: self.transport.clone(),
            rights: self.rights,
            closed: false,
        })
    }

    /// Sends a message directly from host code (non-blocking).
    pub fn send_host(&self, msg: Vec<u8>) -> Result<(), ChannelError> {
        if self.closed || !self.rights.contains(Rights::SEND) {
            return Err(ChannelError::Closed);
        }
        match &self.transport {
            ChannelTransport::InProcess(ch) => ch.try_send(msg, None).map_err(|(e, _)| e),
        }
    }

    /// Sends a message from host code, blocking until queue space is available
    /// or the peer closes.
    pub fn send_blocking(&self, mut msg: Vec<u8>) -> Result<(), ChannelError> {
        if self.closed || !self.rights.contains(Rights::SEND) {
            return Err(ChannelError::Closed);
        }
        let ChannelTransport::InProcess(ch) = &self.transport;
        let waiter_id = alloc_host_waiter_id();
        let notify = Arc::new((Mutex::new(false), Condvar::new()));
        let notify_wake = Arc::clone(&notify);
        let wake: WakeFn = Arc::new(move |_| {
            let (lock, cv) = &*notify_wake;
            *lock_unpoisoned(lock) = true;
            cv.notify_one();
        });
        loop {
            *lock_unpoisoned(&notify.0) = false;
            match ch.try_send(msg, Some((waiter_id, Arc::clone(&wake)))) {
                Ok(()) => return Ok(()),
                Err((ChannelError::Full, returned)) => {
                    msg = returned;
                    let (lock, cv) = &*notify;
                    let mut ready = lock_unpoisoned(lock);
                    while !*ready {
                        ready = cv.wait(ready).unwrap_or_else(|p| p.into_inner());
                    }
                }
                Err((err, _)) => return Err(err),
            }
        }
    }

    /// Receives a message directly from host code (non-blocking).
    pub fn recv_host(&self) -> Result<Vec<u8>, ChannelError> {
        if self.closed || !self.rights.contains(Rights::RECV) {
            return Err(ChannelError::Closed);
        }
        match &self.transport {
            ChannelTransport::InProcess(ch) => ch.try_recv(None),
        }
    }

    /// Receives a message from host code, blocking until a message arrives or
    /// all senders close.
    pub fn recv_blocking(&self) -> Result<Vec<u8>, ChannelError> {
        if self.closed || !self.rights.contains(Rights::RECV) {
            return Err(ChannelError::Closed);
        }
        let ChannelTransport::InProcess(ch) = &self.transport;
        let waiter_id = alloc_host_waiter_id();
        let notify = Arc::new((Mutex::new(false), Condvar::new()));
        let notify_wake = Arc::clone(&notify);
        let wake: WakeFn = Arc::new(move |_| {
            let (lock, cv) = &*notify_wake;
            *lock_unpoisoned(lock) = true;
            cv.notify_one();
        });
        loop {
            *lock_unpoisoned(&notify.0) = false;
            match ch.try_recv(Some((waiter_id, Arc::clone(&wake)))) {
                Ok(msg) => return Ok(msg),
                Err(ChannelError::Empty) => {
                    let (lock, cv) = &*notify;
                    let mut ready = lock_unpoisoned(lock);
                    while !*ready {
                        ready = cv.wait(ready).unwrap_or_else(|p| p.into_inner());
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Explicitly closes this endpoint, waking any peer blocked on the channel.
    pub fn close(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        match &self.transport {
            ChannelTransport::InProcess(ch) => {
                if self.rights.contains(Rights::SEND) {
                    ch.close_sender();
                }
                if self.rights.contains(Rights::RECV) {
                    ch.close_receiver();
                }
            }
        }
    }
}

impl Drop for ChannelEndpoint {
    fn drop(&mut self) {
        self.close();
    }
}

/// Guard that decrements `CapTable::open_fds` when an OS file descriptor is
/// actually closed (either when the last `Arc<TrackedFd>` drops or when an
/// async `IORING_OP_CLOSE` finishes).
pub(crate) struct FdQuotaGuard {
    open_fds: Option<Arc<AtomicUsize>>,
}

impl FdQuotaGuard {
    fn into_open_fds(mut self) -> Arc<AtomicUsize> {
        self.open_fds
            .take()
            .expect("FdQuotaGuard still holds open_fds")
    }
}

impl Drop for FdQuotaGuard {
    fn drop(&mut self) {
        if let Some(open_fds) = self.open_fds.take() {
            open_fds.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// Reference-counted OS file descriptor whose quota slot stays charged in
/// `CapTable::open_fds` until the last `Arc` (including all in-flight `io_uring`
/// operations) actually drops and closes the descriptor.
pub(crate) struct TrackedFd {
    fd: Option<OwnedFd>,
    open_fds: Arc<AtomicUsize>,
}

impl TrackedFd {
    fn from_reserved(fd: OwnedFd, guard: FdQuotaGuard) -> Self {
        Self {
            fd: Some(fd),
            open_fds: guard.into_open_fds(),
        }
    }

    /// Releases the raw descriptor for async `IORING_OP_CLOSE` while transferring
    /// its quota charge to the returned [`FdQuotaGuard`].
    pub(crate) fn into_raw_fd_with_guard(mut self) -> (RawFd, FdQuotaGuard) {
        let fd = self.fd.take().expect("TrackedFd owns fd");
        let guard = FdQuotaGuard {
            open_fds: Some(Arc::clone(&self.open_fds)),
        };
        (fd.into_raw_fd(), guard)
    }

    /// Unwraps the owned descriptor and refunds its quota charge without closing it.
    fn into_owned_fd(mut self) -> OwnedFd {
        let fd = self.fd.take().expect("TrackedFd owns fd");
        self.open_fds.fetch_sub(1, Ordering::Relaxed);
        fd
    }
}

impl AsRawFd for TrackedFd {
    #[inline]
    fn as_raw_fd(&self) -> RawFd {
        self.fd.as_ref().expect("TrackedFd owns fd").as_raw_fd()
    }
}

impl Drop for TrackedFd {
    fn drop(&mut self) {
        if let Some(fd) = self.fd.take() {
            drop(fd);
            self.open_fds.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// Ownership state of an OS descriptor removed from [`CapTable`] for `OP_IO_CLOSE`.
///
/// Keeping the descriptor wrapped in [`CloseFdHandle`] guarantees it stays open
/// (cannot be closed and reused by another worker thread) while the caller
/// performs pre-close steps such as `libc::shutdown(fd, SHUT_RDWR)`.
pub(crate) enum CloseFdHandle {
    /// No in-flight ops hold a reference; caller can hand this directly to `IORING_OP_CLOSE`.
    Exclusive(TrackedFd),
    /// In-flight ops still hold clones of this `Arc<TrackedFd>`; dropping this
    /// handle leaves closing to the last completing/cancelled op.
    Shared(Arc<TrackedFd>),
}

impl CloseFdHandle {
    #[inline]
    pub(crate) fn as_raw_fd(&self) -> RawFd {
        match self {
            Self::Exclusive(fd) => fd.as_raw_fd(),
            Self::Shared(fd) => fd.as_raw_fd(),
        }
    }
}

/// Result of removing an OS descriptor from [`CapTable`] for `OP_IO_CLOSE`.
pub(crate) struct CloseFdOutcome {
    pub handle: CloseFdHandle,
    pub is_socket: bool,
}

/// Typed kernel capability resource stored inside a [`CapTable`] slot.
///
/// OS file descriptors are wrapped in `Arc<TrackedFd>` so in-flight `io_uring`
/// operations can clone a reference, guarantee the descriptor is never closed or
/// reused while the Linux kernel is actively executing an async request on it,
/// and keep the descriptor counted against `max_open_fds` until it truly closes.
/// Synchronous request-reply host service handler invoked inline via
/// `OP_IPC_CALL`.
///
/// Implementations run directly on the calling scheduler worker thread with
/// zero OS thread hop or channel queue allocation while preserving the exact
/// serialized capability boundary behind `sho.ring_enter`.
pub trait ServiceHandler: Send + 'static {
    /// Dispatches one binary request `req`, appending the binary reply into `out`.
    fn call(&mut self, req: &[u8], out: &mut Vec<u8>);
}

pub(crate) struct ServiceEndpoint {
    pub(crate) handler: Box<dyn ServiceHandler>,
    pub(crate) req_scratch: Vec<u8>,
    pub(crate) reply_scratch: Vec<u8>,
    pub(crate) pending_reply: Option<Vec<u8>>,
    pub(crate) max_req_bytes: usize,
    pub(crate) max_resp_bytes: usize,
}

impl ServiceEndpoint {
    pub(crate) fn new(
        handler: impl ServiceHandler,
        max_req_bytes: usize,
        max_resp_bytes: usize,
    ) -> Self {
        Self {
            handler: Box::new(handler),
            req_scratch: Vec::new(),
            reply_scratch: Vec::new(),
            pending_reply: None,
            max_req_bytes: max_req_bytes.clamp(1, i32::MAX as usize),
            max_resp_bytes: max_resp_bytes.clamp(1, i32::MAX as usize),
        }
    }
}

pub(crate) enum CapResource {
    Channel(ChannelEndpoint),
    Service(Arc<Mutex<ServiceEndpoint>>),
    Dir {
        fd: Arc<TrackedFd>,
        is_host_root: bool,
    },
    File {
        fd: Arc<TrackedFd>,
        is_reg: bool,
    },
    Pipe(Arc<TrackedFd>),
    Socket {
        fd: Arc<TrackedFd>,
        domain: i32,
        sock_type: i32,
        bound: bool,
    },
    Process {
        pidfd: Arc<TrackedFd>,
        pid: i32,
        reaped: Arc<AtomicBool>,
    },
}

impl CapResource {
    #[inline]
    fn is_process(&self) -> bool {
        matches!(self, Self::Process { .. })
    }

    fn close(self) {
        match self {
            Self::Channel(mut ep) => ep.close(),
            Self::Process { pidfd, reaped, .. } => {
                // Always kill & synchronously reap any unreaped child on revoke or
                // domain teardown so zombies never leak and `max_children` cannot be bypassed.
                if !reaped.swap(true, Ordering::SeqCst) {
                    sys_io::kill_and_reap_pidfd(pidfd.as_raw_fd());
                }
            }
            Self::Service(_)
            | Self::Dir { .. }
            | Self::File { .. }
            | Self::Pipe(_)
            | Self::Socket { .. } => {}
        }
    }
}

struct CapSlot {
    generation: u16,
    retired: bool,
    rights: Rights,
    resource: Option<CapResource>,
}

/// Per-domain capability table mapping [`CapHandle`]s to bounded IPC endpoints
/// and capability-scoped OS resources (directories, files, pipes, sockets,
/// child processes).
///
/// Strictly default-deny: a freshly constructed [`CapTable::new`] grants zero
/// ambient authority (no log, code-load, CSPRNG, filesystem, network, DNS,
/// process spawn, argv, env, cwd, or stdio access).
pub struct CapTable {
    slots: Vec<CapSlot>,
    /// O(1) free-list of vacated, non-retired slot indices ready for reuse.
    free_slots: Vec<u16>,
    allow_log: bool,
    allow_code_load: bool,
    allow_random: bool,
    max_open_fds: usize,
    open_fds: Arc<AtomicUsize>,
    active_children: usize,
    net_policy: NetPolicy,
    proc_policy: ProcPolicy,
    argv: Option<Vec<String>>,
    env: Option<Vec<(String, String)>>,
    cwd: Option<String>,
    stdin: Option<CapHandle>,
    stdout: Option<CapHandle>,
    stderr: Option<CapHandle>,
}

impl Default for CapTable {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            free_slots: Vec::new(),
            allow_log: false,
            allow_code_load: false,
            allow_random: false,
            max_open_fds: DEFAULT_MAX_OPEN_FDS,
            open_fds: Arc::new(AtomicUsize::new(0)),
            active_children: 0,
            net_policy: NetPolicy::deny_all(),
            proc_policy: ProcPolicy::deny_all(),
            argv: None,
            env: None,
            cwd: None,
            stdin: None,
            stdout: None,
            stderr: None,
        }
    }
}

impl CapTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Grants or revokes permission for the domain to emit `OP_LOG` via `sho.ring_enter`.
    pub fn set_allow_log(&mut self, allow: bool) {
        self.allow_log = allow;
    }

    #[inline]
    pub fn allows_log(&self) -> bool {
        self.allow_log
    }

    /// Grants or revokes permission for the domain to dynamically compile,
    /// instantiate, and unload WebAssembly modules via `sho.ring_enter`.
    pub fn set_allow_code_load(&mut self, allow: bool) {
        self.allow_code_load = allow;
    }

    #[inline]
    pub fn allows_code_load(&self) -> bool {
        self.allow_code_load
    }

    /// Grants or revokes permission for the domain to read OS CSPRNG entropy
    /// via `OP_RANDOM_BYTES` (strictly `false` by default for deterministic sandboxes).
    pub fn set_allow_random(&mut self, allow: bool) {
        self.allow_random = allow;
    }

    #[inline]
    pub fn allows_random(&self) -> bool {
        self.allow_random
    }

    /// Configures the maximum number of concurrently open OS file descriptors
    /// owned by this domain (default: [`DEFAULT_MAX_OPEN_FDS`]).
    pub fn set_max_open_fds(&mut self, max_fds: usize) {
        self.max_open_fds = max_fds;
    }

    #[inline]
    pub fn max_open_fds(&self) -> usize {
        self.max_open_fds
    }

    #[inline]
    pub fn open_fd_count(&self) -> usize {
        self.open_fds.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn active_child_count(&self) -> usize {
        self.active_children
    }

    /// Replaces the domain's network capability policy (default: [`NetPolicy::deny_all`]).
    pub fn set_net_policy(&mut self, policy: NetPolicy) {
        self.net_policy = policy;
    }

    #[inline]
    pub fn net_policy(&self) -> &NetPolicy {
        &self.net_policy
    }

    #[inline]
    pub fn net_policy_mut(&mut self) -> &mut NetPolicy {
        &mut self.net_policy
    }

    /// Replaces the domain's child-process spawn policy (default: [`ProcPolicy::deny_all`]).
    pub fn set_proc_policy(&mut self, policy: ProcPolicy) {
        self.proc_policy = policy;
    }

    #[inline]
    pub fn proc_policy(&self) -> &ProcPolicy {
        &self.proc_policy
    }

    #[inline]
    pub fn proc_policy_mut(&mut self) -> &mut ProcPolicy {
        &mut self.proc_policy
    }

    /// Grants explicit command-line arguments visible to the domain via `OP_PROC_INFO`.
    pub fn set_argv(&mut self, argv: Vec<String>) {
        self.argv = Some(argv);
    }

    #[inline]
    pub fn argv(&self) -> Option<&[String]> {
        self.argv.as_deref()
    }

    /// Grants explicit environment variables visible to the domain via `OP_PROC_INFO`.
    pub fn set_env(&mut self, env: Vec<(String, String)>) {
        self.env = Some(env);
    }

    #[inline]
    pub fn env(&self) -> Option<&[(String, String)]> {
        self.env.as_deref()
    }

    /// Grants an explicit logical working directory string visible via `OP_PROC_INFO`.
    pub fn set_cwd(&mut self, cwd: impl Into<String>) {
        self.cwd = Some(cwd.into());
    }

    #[inline]
    pub fn cwd(&self) -> Option<&str> {
        self.cwd.as_deref()
    }

    #[inline]
    pub fn stdin_handle(&self) -> Option<CapHandle> {
        self.stdin
    }

    #[inline]
    pub fn stdout_handle(&self) -> Option<CapHandle> {
        self.stdout
    }

    #[inline]
    pub fn stderr_handle(&self) -> Option<CapHandle> {
        self.stderr
    }

    /// Atomically reserves one descriptor slot against `max_open_fds` before
    /// submitting an async OS-fd-creating operation (`openat2`, `socket`, `accept`).
    pub(crate) fn reserve_fd_quota(&self) -> Result<FdQuotaGuard, CapError> {
        let mut cur = self.open_fds.load(Ordering::Relaxed);
        loop {
            if cur >= self.max_open_fds {
                return Err(CapError::FdLimitExceeded);
            }
            match self.open_fds.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    return Ok(FdQuotaGuard {
                        open_fds: Some(Arc::clone(&self.open_fds)),
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    fn wrap_fd_or_return(&self, fd: OwnedFd) -> Result<Arc<TrackedFd>, (CapError, OwnedFd)> {
        match self.reserve_fd_quota() {
            Ok(guard) => Ok(Arc::new(TrackedFd::from_reserved(fd, guard))),
            Err(err) => Err((err, fd)),
        }
    }

    fn wrap_fd(&self, fd: OwnedFd) -> Result<Arc<TrackedFd>, CapError> {
        self.wrap_fd_or_return(fd).map_err(|(err, _)| err)
    }

    fn insert_resource_or_return(
        &mut self,
        resource: CapResource,
        rights: Rights,
    ) -> Result<CapHandle, (CapError, CapResource)> {
        let is_proc = resource.is_process();
        if is_proc && self.active_children >= self.proc_policy.max_children {
            return Err((CapError::FdLimitExceeded, resource));
        }
        while let Some(idx) = self.free_slots.pop() {
            let slot = &mut self.slots[idx as usize];
            if slot.resource.is_none() && !slot.retired {
                slot.rights = rights;
                slot.resource = Some(resource);
                if is_proc {
                    self.active_children += 1;
                }
                return Ok(CapHandle::from_parts(idx, slot.generation));
            }
        }
        if self.slots.len() >= u16::MAX as usize {
            return Err((CapError::TableFull, resource));
        }
        let idx = self.slots.len() as u16;
        let generation = 1u16;
        self.slots.push(CapSlot {
            generation,
            retired: false,
            rights,
            resource: Some(resource),
        });
        if is_proc {
            self.active_children += 1;
        }
        Ok(CapHandle::from_parts(idx, generation))
    }

    /// Inserts a typed resource with `rights` into the capability table.
    pub(crate) fn insert_resource(
        &mut self,
        resource: CapResource,
        rights: Rights,
    ) -> Result<CapHandle, CapError> {
        self.insert_resource_or_return(resource, rights)
            .map_err(|(err, _)| err)
    }

    /// Inserts `endpoint` into the table in O(1) amortized time and returns its
    /// unforgeable [`CapHandle`].
    pub fn insert(&mut self, endpoint: ChannelEndpoint) -> Result<CapHandle, CapError> {
        let rights = endpoint.rights();
        self.insert_resource(CapResource::Channel(endpoint), rights)
    }

    /// Inserts a synchronous host [`ServiceHandler`] capability invoked inline
    /// via `OP_IPC_CALL` (`Rights::SEND | Rights::RECV`) with bounded request
    /// and response sizes.
    pub fn insert_service(
        &mut self,
        handler: impl ServiceHandler,
        max_req_bytes: usize,
        max_resp_bytes: usize,
    ) -> Result<CapHandle, CapError> {
        let ep = Arc::new(Mutex::new(ServiceEndpoint::new(
            handler,
            max_req_bytes,
            max_resp_bytes,
        )));
        self.insert_resource(CapResource::Service(ep), Rights::SEND.union(Rights::RECV))
    }

    /// Opens host directory `path` (`O_RDONLY | O_DIRECTORY | O_CLOEXEC`) and
    /// inserts it as a capability-scoped directory root with `rights`.
    pub fn insert_dir(
        &mut self,
        path: impl AsRef<Path>,
        rights: Rights,
    ) -> io::Result<Result<CapHandle, CapError>> {
        let fd = sys_io::open_dir_fd(path.as_ref())?;
        Ok(self.insert_dir_fd(fd, rights))
    }

    /// Inserts an already-open directory `OwnedFd` with `rights`.
    pub fn insert_dir_fd(&mut self, fd: OwnedFd, rights: Rights) -> Result<CapHandle, CapError> {
        let guard = self.reserve_fd_quota()?;
        self.insert_dir_fd_reserved(fd, rights, guard)
    }

    /// Inserts an already-open directory `OwnedFd` adopting a pre-reserved [`FdQuotaGuard`].
    pub(crate) fn insert_dir_fd_reserved(
        &mut self,
        fd: OwnedFd,
        rights: Rights,
        guard: FdQuotaGuard,
    ) -> Result<CapHandle, CapError> {
        let masked = rights.intersection(Rights::FS_ALL);
        let is_host_root = sys_io::is_host_root_fd(fd.as_raw_fd());
        let tracked = Arc::new(TrackedFd::from_reserved(fd, guard));
        self.insert_resource(
            CapResource::Dir {
                fd: tracked,
                is_host_root,
            },
            masked,
        )
    }

    /// Opens an existing subdirectory strictly beneath an existing directory
    /// capability via Linux `openat2(RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS)`
    /// and inserts it with attenuated rights (`parent_rights ∩ requested`).
    pub fn open_subdir(
        &mut self,
        dir_handle: CapHandle,
        rel_path: impl AsRef<Path>,
        rights: Rights,
    ) -> Result<Result<CapHandle, i32>, CapError> {
        let (dir_fd, parent_rights) = {
            let slot = self.validate_slot(dir_handle, Rights::FS_OPEN)?;
            match slot.resource.as_ref().expect("checked present") {
                CapResource::Dir { fd, .. } => (Arc::clone(fd), slot.rights),
                _ => return Err(CapError::WrongResourceType),
            }
        };
        let child_fd = match sys_io::open_subdir_beneath(dir_fd.as_raw_fd(), rel_path.as_ref()) {
            Ok(fd) => fd,
            Err(errno) => return Ok(Err(errno)),
        };
        let attenuated = parent_rights
            .intersection(rights)
            .intersection(Rights::FS_ALL);
        self.insert_dir_fd(child_fd, attenuated).map(Ok)
    }

    /// Inserts an already-open file `OwnedFd` with `rights`, caching whether
    /// it is a regular file (`S_ISREG`) so special files/FIFOs never block
    /// synchronous fast paths.
    pub fn insert_file_fd(&mut self, fd: OwnedFd, rights: Rights) -> Result<CapHandle, CapError> {
        let is_reg = sys_io::fd_is_regular_file(fd.as_raw_fd());
        self.insert_file_fd_with_reg(fd, rights, is_reg)
    }

    /// Inserts an already-open file `OwnedFd` adopting a pre-reserved [`FdQuotaGuard`].
    pub(crate) fn insert_file_fd_reserved(
        &mut self,
        fd: OwnedFd,
        rights: Rights,
        guard: FdQuotaGuard,
    ) -> Result<CapHandle, CapError> {
        let is_reg = sys_io::fd_is_regular_file(fd.as_raw_fd());
        let masked = rights.intersection(Rights::FS_ALL);
        let tracked = Arc::new(TrackedFd::from_reserved(fd, guard));
        self.insert_resource(
            CapResource::File {
                fd: tracked,
                is_reg,
            },
            masked,
        )
    }

    /// Inserts an already-open file `OwnedFd` when `is_reg` (`S_ISREG`) was
    /// already determined by the caller (avoids a duplicate `fstat`).
    pub(crate) fn insert_file_fd_with_reg(
        &mut self,
        fd: OwnedFd,
        rights: Rights,
        is_reg: bool,
    ) -> Result<CapHandle, CapError> {
        let masked = rights.intersection(Rights::FS_ALL);
        let tracked = self.wrap_fd(fd)?;
        self.insert_resource(
            CapResource::File {
                fd: tracked,
                is_reg,
            },
            masked,
        )
    }

    /// Inserts a pipe or stream `OwnedFd` with `rights` (`FS_READ` and/or `FS_WRITE`).
    pub fn insert_pipe_fd(&mut self, fd: OwnedFd, rights: Rights) -> Result<CapHandle, CapError> {
        let masked = rights.intersection(Rights::FS_READ.union(Rights::FS_WRITE));
        let tracked = self.wrap_fd(fd)?;
        self.insert_resource(CapResource::Pipe(tracked), masked)
    }

    /// Duplicates `raw_fd` (`F_DUPFD_CLOEXEC`) and registers it as the domain's
    /// `stdin` capability (`Rights::FS_READ`).
    pub fn set_stdin_fd(&mut self, raw_fd: RawFd) -> io::Result<Result<CapHandle, CapError>> {
        let owned = sys_io::dup_cloexec(raw_fd)?;
        Ok(self.set_stdin_owned(owned))
    }

    /// Registers an owned descriptor as the domain's `stdin` capability (`Rights::FS_READ`).
    pub fn set_stdin_owned(&mut self, fd: OwnedFd) -> Result<CapHandle, CapError> {
        let h = self.insert_pipe_fd(fd, Rights::FS_READ)?;
        self.stdin = Some(h);
        Ok(h)
    }

    /// Duplicates `raw_fd` (`F_DUPFD_CLOEXEC`) and registers it as the domain's
    /// `stdout` capability (`Rights::FS_WRITE`).
    pub fn set_stdout_fd(&mut self, raw_fd: RawFd) -> io::Result<Result<CapHandle, CapError>> {
        let owned = sys_io::dup_cloexec(raw_fd)?;
        Ok(self.set_stdout_owned(owned))
    }

    /// Registers an owned descriptor as the domain's `stdout` capability (`Rights::FS_WRITE`).
    pub fn set_stdout_owned(&mut self, fd: OwnedFd) -> Result<CapHandle, CapError> {
        let h = self.insert_pipe_fd(fd, Rights::FS_WRITE)?;
        self.stdout = Some(h);
        Ok(h)
    }

    /// Duplicates `raw_fd` (`F_DUPFD_CLOEXEC`) and registers it as the domain's
    /// `stderr` capability (`Rights::FS_WRITE`).
    pub fn set_stderr_fd(&mut self, raw_fd: RawFd) -> io::Result<Result<CapHandle, CapError>> {
        let owned = sys_io::dup_cloexec(raw_fd)?;
        Ok(self.set_stderr_owned(owned))
    }

    /// Registers an owned descriptor as the domain's `stderr` capability (`Rights::FS_WRITE`).
    pub fn set_stderr_owned(&mut self, fd: OwnedFd) -> Result<CapHandle, CapError> {
        let h = self.insert_pipe_fd(fd, Rights::FS_WRITE)?;
        self.stderr = Some(h);
        Ok(h)
    }

    /// Inserts an already-open socket `OwnedFd` with `(domain, sock_type, rights)`.
    pub fn insert_socket_fd(
        &mut self,
        fd: OwnedFd,
        domain: i32,
        sock_type: i32,
        rights: Rights,
    ) -> Result<CapHandle, CapError> {
        let guard = self.reserve_fd_quota()?;
        self.insert_socket_fd_reserved(fd, domain, sock_type, rights, guard)
    }

    /// Inserts an already-open socket `OwnedFd` adopting a pre-reserved [`FdQuotaGuard`].
    pub(crate) fn insert_socket_fd_reserved(
        &mut self,
        fd: OwnedFd,
        domain: i32,
        sock_type: i32,
        rights: Rights,
        guard: FdQuotaGuard,
    ) -> Result<CapHandle, CapError> {
        let masked = rights.intersection(Rights::NET_ALL);
        let tracked = Arc::new(TrackedFd::from_reserved(fd, guard));
        self.insert_resource(
            CapResource::Socket {
                fd: tracked,
                domain,
                sock_type,
                bound: false,
            },
            masked,
        )
    }

    /// Inserts a `pidfd`-backed child process handle with `rights`, returning the
    /// still-live `pidfd` on failure so the caller can kill and reap the child
    /// without closing or racing the descriptor.
    pub(crate) fn insert_process_fd_or_return(
        &mut self,
        pidfd: OwnedFd,
        pid: i32,
        rights: Rights,
    ) -> Result<CapHandle, (CapError, OwnedFd)> {
        let masked = rights.intersection(Rights::PROC_ALL);
        let tracked = self.wrap_fd_or_return(pidfd)?;
        self.insert_resource_or_return(
            CapResource::Process {
                pidfd: tracked,
                pid,
                reaped: Arc::new(AtomicBool::new(false)),
            },
            masked,
        )
        .map_err(|(err, res)| match res {
            CapResource::Process { pidfd, .. } => {
                let tracked = Arc::try_unwrap(pidfd)
                    .ok()
                    .expect("freshly created pidfd Arc has single owner");
                (err, tracked.into_owned_fd())
            }
            _ => unreachable!("inserted CapResource::Process"),
        })
    }

    /// Inserts a `pidfd`-backed child process handle with `rights`.
    pub fn insert_process_fd(
        &mut self,
        pidfd: OwnedFd,
        pid: i32,
        rights: Rights,
    ) -> Result<CapHandle, CapError> {
        self.insert_process_fd_or_return(pidfd, pid, rights)
            .map_err(|(err, _)| err)
    }

    fn validate_slot(&self, handle: CapHandle, required: Rights) -> Result<&CapSlot, CapError> {
        // Reject handles with bit 31 set or generation 0 so raw handles cannot alias.
        if (handle.raw() & 0x8000_0000) != 0 || handle.generation() == 0 {
            return Err(CapError::InvalidHandle);
        }
        let slot = self
            .slots
            .get(handle.slot())
            .ok_or(CapError::InvalidHandle)?;
        if slot.retired || slot.generation != handle.generation() || slot.resource.is_none() {
            return Err(CapError::StaleHandle);
        }
        if !slot.rights.contains(required) {
            return Err(CapError::InsufficientRights);
        }
        Ok(slot)
    }

    /// Validates `handle` against raw bit layout, slot bounds, generation, and `required` rights,
    /// returning the backing IPC [`ChannelEndpoint`].
    pub fn get(&self, handle: CapHandle, required: Rights) -> Result<&ChannelEndpoint, CapError> {
        let slot = self.validate_slot(handle, required)?;
        match slot.resource.as_ref().expect("checked present") {
            CapResource::Channel(ep) => Ok(ep),
            _ => Err(CapError::WrongResourceType),
        }
    }

    /// Returns the effective [`Rights`] of a live capability handle.
    pub fn rights_of(&self, handle: CapHandle) -> Result<Rights, CapError> {
        Ok(self.validate_slot(handle, Rights::NONE)?.rights)
    }

    /// Returns the underlying OS file descriptor of a file, directory, pipe,
    /// socket, or process handle if it satisfies `required` rights.
    pub fn raw_fd(&self, handle: CapHandle, required: Rights) -> Result<RawFd, CapError> {
        let slot = self.validate_slot(handle, required)?;
        match slot.resource.as_ref().expect("checked present") {
            CapResource::Dir { fd, .. }
            | CapResource::File { fd, .. }
            | CapResource::Pipe(fd)
            | CapResource::Socket { fd, .. }
            | CapResource::Process { pidfd: fd, .. } => Ok(fd.as_raw_fd()),
            CapResource::Channel(_) | CapResource::Service(_) => Err(CapError::WrongResourceType),
        }
    }

    /// Clones the synchronous [`ServiceEndpoint`] for `handle` if it satisfies
    /// `Rights::SEND | Rights::RECV`.
    pub(crate) fn get_service(
        &self,
        handle: CapHandle,
    ) -> Result<Arc<Mutex<ServiceEndpoint>>, CapError> {
        let slot = self.validate_slot(handle, Rights::SEND.union(Rights::RECV))?;
        match slot.resource.as_ref().expect("checked present") {
            CapResource::Service(ep) => Ok(Arc::clone(ep)),
            _ => Err(CapError::WrongResourceType),
        }
    }

    /// Returns `(domain, sock_type)` for a live socket capability handle.
    pub fn socket_kind(&self, handle: CapHandle) -> Result<(i32, i32), CapError> {
        let slot = self.validate_slot(handle, Rights::NONE)?;
        match slot.resource.as_ref().expect("checked present") {
            CapResource::Socket {
                domain, sock_type, ..
            } => Ok((*domain, *sock_type)),
            _ => Err(CapError::WrongResourceType),
        }
    }

    /// Returns the OS child PID for a live process capability handle.
    pub fn process_pid(&self, handle: CapHandle) -> Result<i32, CapError> {
        let slot = self.validate_slot(handle, Rights::NONE)?;
        match slot.resource.as_ref().expect("checked present") {
            CapResource::Process { pid, .. } => Ok(*pid),
            _ => Err(CapError::WrongResourceType),
        }
    }

    /// Clones the `Arc<TrackedFd>`, effective [`Rights`], and cached
    /// `is_host_root` flag of a directory capability.
    pub(crate) fn get_dir_fd(
        &self,
        handle: CapHandle,
        required: Rights,
    ) -> Result<(Arc<TrackedFd>, Rights, bool), CapError> {
        let slot = self.validate_slot(handle, required)?;
        match slot.resource.as_ref().expect("checked present") {
            CapResource::Dir { fd, is_host_root } => {
                Ok((Arc::clone(fd), slot.rights, *is_host_root))
            }
            _ => Err(CapError::WrongResourceType),
        }
    }

    /// Clones the `Arc<TrackedFd>` of a file or pipe stream capability, returning
    /// `(fd, is_regular_file)`.
    pub(crate) fn get_stream_fd(
        &self,
        handle: CapHandle,
        required: Rights,
    ) -> Result<(Arc<TrackedFd>, bool), CapError> {
        let slot = self.validate_slot(handle, required)?;
        match slot.resource.as_ref().expect("checked present") {
            CapResource::File { fd, is_reg } => Ok((Arc::clone(fd), *is_reg)),
            CapResource::Pipe(fd) => Ok((Arc::clone(fd), false)),
            _ => Err(CapError::WrongResourceType),
        }
    }

    /// Clones the `Arc<TrackedFd>` of a directory or file capability (for `stat`/`fsync`/`utimens`),
    /// returning `(fd, is_dir, is_host_root)`.
    pub(crate) fn get_fs_fd(
        &self,
        handle: CapHandle,
        required: Rights,
    ) -> Result<(Arc<TrackedFd>, bool, bool), CapError> {
        let slot = self.validate_slot(handle, required)?;
        match slot.resource.as_ref().expect("checked present") {
            CapResource::Dir { fd, is_host_root } => Ok((Arc::clone(fd), true, *is_host_root)),
            CapResource::File { fd, .. } => Ok((Arc::clone(fd), false, false)),
            _ => Err(CapError::WrongResourceType),
        }
    }

    /// Clones the `Arc<TrackedFd>` of a file capability (returning `(fd, is_reg)`).
    pub(crate) fn get_file_fd(
        &self,
        handle: CapHandle,
        required: Rights,
    ) -> Result<(Arc<TrackedFd>, bool), CapError> {
        let slot = self.validate_slot(handle, required)?;
        match slot.resource.as_ref().expect("checked present") {
            CapResource::File { fd, is_reg } => Ok((Arc::clone(fd), *is_reg)),
            _ => Err(CapError::WrongResourceType),
        }
    }

    /// Clones the `Arc<TrackedFd>` of a pollable file, pipe, or socket capability,
    /// enforcing read/write rights matching the requested `want_in` / `want_out` poll mask.
    pub(crate) fn get_poll_fd(
        &self,
        handle: CapHandle,
        want_in: bool,
        want_out: bool,
    ) -> Result<Arc<TrackedFd>, CapError> {
        let slot = self.validate_slot(handle, Rights::NONE)?;
        match slot.resource.as_ref().expect("checked present") {
            CapResource::File { fd, .. } | CapResource::Pipe(fd) => {
                if (want_in && !slot.rights.contains(Rights::FS_READ))
                    || (want_out && !slot.rights.contains(Rights::FS_WRITE))
                {
                    return Err(CapError::InsufficientRights);
                }
                Ok(Arc::clone(fd))
            }
            CapResource::Socket { fd, .. } => {
                let can_in = slot.rights.contains(Rights::NET_RECV)
                    || slot.rights.contains(Rights::NET_ACCEPT);
                let can_out = slot.rights.contains(Rights::NET_SEND)
                    || slot.rights.contains(Rights::NET_CONNECT);
                if (want_in && !can_in) || (want_out && !can_out) {
                    return Err(CapError::InsufficientRights);
                }
                Ok(Arc::clone(fd))
            }
            _ => Err(CapError::WrongResourceType),
        }
    }

    /// Clones the `Arc<TrackedFd>` and `(domain, sock_type, bound)` of a live socket capability.
    pub(crate) fn get_socket(
        &self,
        handle: CapHandle,
        required: Rights,
    ) -> Result<(Arc<TrackedFd>, i32, i32, bool), CapError> {
        let slot = self.validate_slot(handle, required)?;
        match slot.resource.as_ref().expect("checked present") {
            CapResource::Socket {
                fd,
                domain,
                sock_type,
                bound,
            } => Ok((Arc::clone(fd), *domain, *sock_type, *bound)),
            _ => Err(CapError::WrongResourceType),
        }
    }

    /// Marks a socket capability as explicitly bound after `OP_NET_BIND` succeeds.
    pub(crate) fn mark_socket_bound(&mut self, handle: CapHandle) {
        if (handle.raw() & 0x8000_0000) != 0 || handle.generation() == 0 {
            return;
        }
        if let Some(slot) = self.slots.get_mut(handle.slot())
            && !slot.retired
            && slot.generation == handle.generation()
            && let Some(CapResource::Socket { bound, .. }) = slot.resource.as_mut()
        {
            *bound = true;
        }
    }

    /// Clones the `Arc<TrackedFd>`, PID, and `reaped` flag of a live child process capability.
    pub(crate) fn get_process(
        &self,
        handle: CapHandle,
        required: Rights,
    ) -> Result<(Arc<TrackedFd>, i32, Arc<AtomicBool>), CapError> {
        let slot = self.validate_slot(handle, required)?;
        match slot.resource.as_ref().expect("checked present") {
            CapResource::Process { pidfd, pid, reaped } => {
                Ok((Arc::clone(pidfd), *pid, Arc::clone(reaped)))
            }
            _ => Err(CapError::WrongResourceType),
        }
    }

    /// Removes a validated slot from the table, advancing its generation (or
    /// retiring it on exhaustion) and updating `active_children` and stdio hooks.
    fn remove_slot(
        &mut self,
        handle: CapHandle,
        reject_channel: bool,
    ) -> Result<CapResource, CapError> {
        if (handle.raw() & 0x8000_0000) != 0 || handle.generation() == 0 {
            return Err(CapError::InvalidHandle);
        }
        let slot_idx = handle.slot();
        let slot = self
            .slots
            .get_mut(slot_idx)
            .ok_or(CapError::InvalidHandle)?;
        if slot.retired || slot.generation != handle.generation() || slot.resource.is_none() {
            return Err(CapError::StaleHandle);
        }
        if reject_channel
            && matches!(
                slot.resource.as_ref(),
                Some(CapResource::Channel(_) | CapResource::Service(_))
            )
        {
            return Err(CapError::WrongResourceType);
        }
        let res = slot.resource.take().expect("checked present");
        let is_proc = res.is_process();
        slot.rights = Rights::NONE;
        if slot.generation >= 0x7fff {
            slot.retired = true;
        } else {
            slot.generation += 1;
            self.free_slots.push(slot_idx as u16);
        }
        if is_proc {
            self.active_children = self.active_children.saturating_sub(1);
        }
        if self.stdin == Some(handle) {
            self.stdin = None;
        }
        if self.stdout == Some(handle) {
            self.stdout = None;
        }
        if self.stderr == Some(handle) {
            self.stderr = None;
        }
        Ok(res)
    }

    /// Removes and returns an OS descriptor resource for explicit `OP_IO_CLOSE`.
    pub(crate) fn take_os_fd_for_close(
        &mut self,
        handle: CapHandle,
    ) -> Result<CloseFdOutcome, CapError> {
        let res = self.remove_slot(handle, true)?;
        let (arc_fd, is_socket) = match res {
            CapResource::Dir { fd, .. } | CapResource::File { fd, .. } | CapResource::Pipe(fd) => {
                (fd, false)
            }
            CapResource::Socket { fd, .. } => (fd, true),
            CapResource::Process { pidfd, reaped, .. } => {
                // Kill and synchronously reap any unreaped child before closing pidfd
                // so guests cannot bypass `max_children` or leak zombies via `OP_IO_CLOSE`.
                if !reaped.swap(true, Ordering::SeqCst) {
                    sys_io::kill_and_reap_pidfd(pidfd.as_raw_fd());
                }
                (pidfd, false)
            }
            CapResource::Channel(_) | CapResource::Service(_) => {
                unreachable!("reject_channel=true")
            }
        };
        let handle = match Arc::try_unwrap(arc_fd) {
            Ok(exclusive) => CloseFdHandle::Exclusive(exclusive),
            Err(shared) => CloseFdHandle::Shared(shared),
        };
        Ok(CloseFdOutcome { handle, is_socket })
    }

    /// Revokes `handle`, closing its resource and advancing the slot generation
    /// (retiring the slot permanently when its 15-bit generation is exhausted).
    pub fn revoke(&mut self, handle: CapHandle) -> Result<(), CapError> {
        let res = self.remove_slot(handle, false)?;
        res.close();
        Ok(())
    }

    /// Closes all owned endpoints and OS descriptors (invoked on domain exit or trap),
    /// terminating and reaping any still-running child processes.
    pub fn close_all(&mut self) {
        self.free_slots.clear();
        self.active_children = 0;
        self.stdin = None;
        self.stdout = None;
        self.stderr = None;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.retired {
                continue;
            }
            if let Some(res) = slot.resource.take() {
                res.close();
                slot.rights = Rights::NONE;
                if slot.generation >= 0x7fff {
                    slot.retired = true;
                    continue;
                }
                slot.generation += 1;
            }
            self.free_slots.push(idx as u16);
        }
    }
}

impl Drop for CapTable {
    fn drop(&mut self) {
        self.close_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_table_enforces_rights_and_stale_generation_revocation() {
        let (tx, rx) = ChannelEndpoint::pair(4, 1024);
        let mut table = CapTable::new();
        let h_tx = table.insert(tx).unwrap();
        let h_rx = table.insert(rx).unwrap();

        assert!(table.get(h_tx, Rights::SEND).is_ok());
        assert_eq!(
            table.get(h_tx, Rights::RECV).err(),
            Some(CapError::InsufficientRights)
        );
        assert!(table.get(h_rx, Rights::RECV).is_ok());

        table.revoke(h_tx).unwrap();
        assert_eq!(
            table.get(h_tx, Rights::SEND).err(),
            Some(CapError::StaleHandle)
        );

        // Reusing the vacated slot must yield a new generation so old handle stays invalid.
        let (tx2, _rx2) = ChannelEndpoint::pair(4, 1024);
        let h_tx2 = table.insert(tx2).unwrap();
        assert_eq!(h_tx2.slot(), h_tx.slot());
        assert_ne!(h_tx2.generation(), h_tx.generation());
        assert_eq!(
            table.get(h_tx, Rights::SEND).err(),
            Some(CapError::StaleHandle)
        );
        assert!(table.get(h_tx2, Rights::SEND).is_ok());
    }

    #[test]
    fn channel_backpressure_and_peer_close_semantics() {
        let (mut tx, rx) = ChannelEndpoint::pair(2, 16);
        tx.send_host(b"hello".to_vec()).unwrap();
        tx.send_host(b"world".to_vec()).unwrap();
        // Queue full (2 messages max).
        assert_eq!(tx.send_host(b"!".to_vec()), Err(ChannelError::Full));
        assert_eq!(rx.recv_host().unwrap(), b"hello");
        // Oversized single message rejected.
        assert_eq!(
            tx.send_host(vec![0u8; 32]),
            Err(ChannelError::MessageTooLarge)
        );
        tx.close();
        assert_eq!(rx.recv_host().unwrap(), b"world");
        assert_eq!(rx.recv_host(), Err(ChannelError::Closed));
    }

    #[test]
    fn cap_table_rejects_bit31_and_retires_exhausted_generation_without_aliasing() {
        let mut table = CapTable::new();
        let (tx0, _rx0) = ChannelEndpoint::pair(1, 16);
        let original = table.insert(tx0).unwrap();

        // Bit 31 set on a valid handle must be rejected as InvalidHandle.
        let forged_bit31 = CapHandle::from_raw(original.raw() | 0x8000_0000);
        assert_eq!(
            table.get(forged_bit31, Rights::SEND).err(),
            Some(CapError::InvalidHandle)
        );
        assert_eq!(table.revoke(forged_bit31), Err(CapError::InvalidHandle));
        // Generation 0 must also be rejected.
        assert_eq!(
            table.get(CapHandle::from_raw(0), Rights::SEND).err(),
            Some(CapError::InvalidHandle)
        );

        // Exhaust all 32,767 generations on slot 0.
        table.revoke(original).unwrap();
        for _ in 2..=0x7fffu16 {
            let (tx, _rx) = ChannelEndpoint::pair(1, 16);
            let h = table.insert(tx).unwrap();
            assert_eq!(h.slot(), 0);
            table.revoke(h).unwrap();
        }
        // Slot 0 is now permanently retired; next insert must allocate slot 1,
        // and the original handle must NEVER alias again.
        let (tx_after, _rx_after) = ChannelEndpoint::pair(1, 16);
        let next = table.insert(tx_after).unwrap();
        assert_eq!(next.slot(), 1);
        assert_eq!(
            table.get(original, Rights::SEND).err(),
            Some(CapError::StaleHandle)
        );
    }

    #[test]
    fn try_recv_bounded_preserves_message_on_short_buffer() {
        let (mut tx, rx) = ChannelEndpoint::pair(2, 64);
        tx.send_host(b"0123456789".to_vec()).unwrap();
        tx.close();
        let ChannelTransport::InProcess(ch) = rx.transport();
        assert_eq!(
            ch.try_recv_bounded(4, None),
            Err(ChannelError::BufferTooSmall(10))
        );
        // Message must remain queued even though sender already closed.
        assert_eq!(ch.try_recv_bounded(10, None).unwrap(), b"0123456789");
        assert_eq!(ch.try_recv_bounded(10, None), Err(ChannelError::Closed));
    }

    #[test]
    fn cap_table_free_list_reuses_slots_across_revoke_and_close_all() {
        let mut table = CapTable::new();
        let mut handles = Vec::new();
        for _ in 0..8 {
            let (tx, _rx) = ChannelEndpoint::pair(1, 16);
            handles.push(table.insert(tx).unwrap());
        }
        table.revoke(handles[3]).unwrap();
        table.revoke(handles[5]).unwrap();
        let (tx_a, _rx_a) = ChannelEndpoint::pair(1, 16);
        let (tx_b, _rx_b) = ChannelEndpoint::pair(1, 16);
        let h_a = table.insert(tx_a).unwrap();
        let h_b = table.insert(tx_b).unwrap();
        assert_eq!(h_a.slot(), 5);
        assert_eq!(h_b.slot(), 3);
        assert_eq!(table.slots.len(), 8);

        table.close_all();
        assert_eq!(
            table.get(h_a, Rights::SEND).err(),
            Some(CapError::StaleHandle)
        );
        // After close_all, all 8 non-retired slots are immediately reusable without growing `slots`.
        for _ in 0..8 {
            let (tx, _rx) = ChannelEndpoint::pair(1, 16);
            let h = table.insert(tx).unwrap();
            assert!(h.slot() < 8);
            assert!(table.get(h, Rights::SEND).is_ok());
        }
        assert_eq!(table.slots.len(), 8);

        // Repeated close_all on already-empty slots must not burn generations or prematurely retire.
        let mut t2 = CapTable::new();
        let (tx, _rx) = ChannelEndpoint::pair(1, 16);
        let h = t2.insert(tx).unwrap();
        t2.revoke(h).unwrap();
        let gen_after_revoke = t2.slots[0].generation;
        for _ in 0..5 {
            t2.close_all();
        }
        assert_eq!(t2.slots[0].generation, gen_after_revoke);
        assert!(!t2.slots[0].retired);

        // Vacated slot at final generation 0x7fff must remain usable once after close_all.
        t2.slots[0].generation = 0x7fff;
        t2.close_all();
        assert!(!t2.slots[0].retired);
        let (tx_final, _rx_final) = ChannelEndpoint::pair(1, 16);
        let h_final = t2.insert(tx_final).unwrap();
        assert_eq!(h_final.slot(), 0);
        assert_eq!(h_final.generation(), 0x7fff);
        t2.close_all();
        assert!(t2.slots[0].retired);
    }

    #[test]
    fn byte_bounded_multiple_blocked_senders_all_wake_on_large_dequeue() {
        let (tx, rx) = ChannelEndpoint::pair(4, 100);
        tx.send_host(vec![0u8; 100]).unwrap();

        let tx1 = tx.try_clone().unwrap();
        let tx2 = tx.try_clone().unwrap();
        let h1 = std::thread::spawn(move || tx1.send_blocking(vec![1u8; 10]).unwrap());
        let h2 = std::thread::spawn(move || tx2.send_blocking(vec![2u8; 10]).unwrap());
        std::thread::sleep(std::time::Duration::from_millis(5));

        // Single dequeue frees 100 bytes; BOTH blocked 10-byte senders must wake and finish.
        assert_eq!(rx.recv_host().unwrap().len(), 100);
        h1.join().unwrap();
        h2.join().unwrap();
        let m1 = rx.recv_host().unwrap();
        let m2 = rx.recv_host().unwrap();
        assert_eq!(m1.len() + m2.len(), 20);
    }

    #[test]
    fn cap_table_default_deny_and_fd_quota_and_subdir_attenuation() {
        let mut table = CapTable::new();
        assert!(!table.allows_log());
        assert!(!table.allows_code_load());
        assert!(!table.allows_random());
        assert_eq!(table.open_fd_count(), 0);
        assert_eq!(table.active_child_count(), 0);
        assert!(table.argv().is_none());
        assert!(table.env().is_none());
        assert!(table.cwd().is_none());
        assert!(table.stdin_handle().is_none());
        assert!(table.stdout_handle().is_none());
        assert!(table.stderr_handle().is_none());
        assert!(!table.net_policy().allow_tcp_connect);
        assert!(!table.net_policy().allow_dns);
        assert!(!table.proc_policy().allow_spawn);

        let base = std::env::temp_dir().join(format!("shoken-cap-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let sub = base.join("sub");
        std::fs::create_dir_all(&sub).unwrap();

        table.set_max_open_fds(2);
        let root = table
            .insert_dir(&base, Rights::FS_READ_ONLY)
            .unwrap()
            .unwrap();
        assert_eq!(table.open_fd_count(), 1);
        assert_eq!(table.rights_of(root).unwrap(), Rights::FS_READ_ONLY);
        // Channel getter rejects a Dir handle with WrongResourceType.
        assert_eq!(
            table.get(root, Rights::NONE).err(),
            Some(CapError::WrongResourceType)
        );

        // Requesting FS_ALL on a read-only parent attenuates to FS_READ_ONLY.
        let sub_h = table
            .open_subdir(root, "sub", Rights::FS_ALL)
            .unwrap()
            .unwrap();
        assert_eq!(table.open_fd_count(), 2);
        assert_eq!(table.rights_of(sub_h).unwrap(), Rights::FS_READ_ONLY);

        // Path escape via `..` fails with EXDEV inside the kernel.
        assert_eq!(
            table.open_subdir(sub_h, "..", Rights::FS_READ_ONLY),
            Ok(Err(libc::EXDEV))
        );

        // 3rd open OS fd hits max_open_fds = 2.
        assert_eq!(
            table.insert_dir(&base, Rights::FS_READ_ONLY).unwrap(),
            Err(CapError::FdLimitExceeded)
        );

        // Revoking frees the fd slot cleanly.
        table.revoke(sub_h).unwrap();
        assert_eq!(table.open_fd_count(), 1);
        table.close_all();
        assert_eq!(table.open_fd_count(), 0);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn net_policy_and_proc_policy_enforce_allowlists() {
        let deny = NetPolicy::deny_all();
        assert!(!deny.allows_socket(libc::AF_INET, libc::SOCK_STREAM));
        assert!(!deny.allows_ip_connect(true, IpAddr::V4(Ipv4Addr::LOCALHOST), 80));
        assert!(!deny.allows_unix_path(Path::new("/tmp/a.sock")));

        let loop_only = NetPolicy::loopback_only();
        assert!(loop_only.allows_socket(libc::AF_INET, libc::SOCK_STREAM));
        assert!(loop_only.allows_ip_connect(true, IpAddr::V4(Ipv4Addr::new(127, 0, 0, 9)), 8080));
        assert!(loop_only.allows_ip_connect(true, IpAddr::V6(Ipv6Addr::LOCALHOST), 8080));
        assert!(!loop_only.allows_ip_connect(true, IpAddr::V4(Ipv4Addr::new(8, 8, 8, 8)), 53));
        // IPv4-mapped IPv6 addresses are canonicalized to IPv4 before policy evaluation.
        let v4_mapped_ext = IpAddr::V6(Ipv4Addr::new(8, 8, 8, 8).to_ipv6_mapped());
        let v4_mapped_lo = IpAddr::V6(Ipv4Addr::LOCALHOST.to_ipv6_mapped());
        assert!(!loop_only.allows_ip_connect(true, v4_mapped_ext, 53));
        assert!(loop_only.allows_ip_connect(true, v4_mapped_lo, 8080));
        // Wildcard binds (`0.0.0.0`, `::`) are denied under `loopback_only`.
        assert!(!loop_only.allows_ip_bind(true, IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0));
        assert!(!loop_only.allows_ip_bind(true, IpAddr::V6(Ipv6Addr::UNSPECIFIED), 0));
        assert!(!loop_only.allows_ip_bind(true, IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1)), 8080));
        assert!(loop_only.allows_ip_bind(true, IpAddr::V4(Ipv4Addr::LOCALHOST), 0));
        assert!(loop_only.allows_ip_bind(true, v4_mapped_lo, 0));

        let unix_base =
            std::env::temp_dir().join(format!("shoken-unix-pol-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&unix_base);
        std::fs::create_dir_all(&unix_base).unwrap();
        let mut custom = NetPolicy::allow_all();
        custom.allowed_bind_ports = vec![0, 8080];
        custom.allowed_unix_prefixes = vec![unix_base.clone()];
        assert!(custom.allows_ip_bind(true, IpAddr::V4(Ipv4Addr::LOCALHOST), 8080));
        assert!(custom.allows_ip_bind(true, IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8080));
        assert!(!custom.allows_ip_bind(true, IpAddr::V4(Ipv4Addr::LOCALHOST), 9090));
        assert!(custom.allows_unix_path(&unix_base.join("app.sock")));
        assert!(!custom.allows_unix_path(&unix_base.join("..").join("escape.sock")));
        assert!(!custom.allows_unix_path(Path::new("/var/run/docker.sock")));
        // Non-existent / unopenable prefix fails closed (never skips RESOLVE_BENEATH).
        let mut missing_prefix = NetPolicy::allow_all();
        missing_prefix.allowed_unix_prefixes = vec![unix_base.join("does-not-exist")];
        assert!(!missing_prefix.allows_unix_path(&unix_base.join("does-not-exist/app.sock")));
        // Symlink leaf inside an allowed prefix is rejected.
        let link_sock = unix_base.join("evil.sock");
        std::os::unix::fs::symlink("/var/run/docker.sock", &link_sock).unwrap();
        assert!(!custom.allows_unix_path(&link_sock));
        let _ = std::fs::remove_dir_all(&unix_base);

        // NetAddrRule written as IPv4-mapped IPv6 canonicalizes its own address and prefix.
        let mapped_rule = NetAddrRule::exact(
            IpAddr::V6(Ipv4Addr::new(10, 0, 0, 5).to_ipv6_mapped()),
            None,
        );
        assert!(mapped_rule.matches_ip(IpAddr::V4(Ipv4Addr::new(10, 0, 0, 5))));
        assert!(mapped_rule.matches_ip(IpAddr::V6(Ipv4Addr::new(10, 0, 0, 5).to_ipv6_mapped())));
        assert!(!mapped_rule.matches_ip(IpAddr::V4(Ipv4Addr::new(10, 0, 0, 6))));
        let mapped_cidr = NetAddrRule::cidr(
            IpAddr::V6(Ipv4Addr::new(10, 0, 0, 0).to_ipv6_mapped()),
            104,
            None,
        );
        assert!(mapped_cidr.matches_ip(IpAddr::V4(Ipv4Addr::new(10, 1, 2, 3))));
        assert!(!mapped_cidr.matches_ip(IpAddr::V4(Ipv4Addr::new(11, 0, 0, 1))));

        let mut pp = ProcPolicy::deny_all();
        assert!(!pp.allows_program(Path::new("/bin/echo")));
        pp.allow_spawn = true;
        pp.allowed_programs = vec![PathBuf::from("/bin/echo"), PathBuf::from("relative_bin")];
        assert!(pp.allows_program(Path::new("/bin/echo")));
        // Relative program paths and `..` segments are rejected even if listed.
        assert!(!pp.allows_program(Path::new("relative_bin")));
        assert!(!pp.allows_program(Path::new("/bin/../bin/echo")));
        assert!(!pp.allows_program(Path::new("/bin/sh")));
        // Dangerous dynamic-loader and command-hook env vars are blocked by default.
        assert!(pp.allows_env_key("MY_APP_FLAG"));
        assert!(!pp.allows_env_key("LD_PRELOAD"));
        assert!(!pp.allows_env_key("ld_library_path"));
        assert!(!pp.allows_env_key("BASH_ENV"));
        assert!(!pp.allows_env_key("GIT_SSH_COMMAND"));
        assert!(!pp.allows_env_key("PATH"));
        pp.allowed_env_keys = Some(vec!["ONLY_THIS".into()]);
        assert!(pp.allows_env_key("ONLY_THIS"));
        assert!(!pp.allows_env_key("MY_APP_FLAG"));
    }

    #[test]
    fn insert_process_fd_or_return_keeps_pidfd_alive_on_limit() {
        let mut caps = CapTable::new();
        caps.set_max_open_fds(0);
        let mut policy = ProcPolicy::deny_all();
        policy.allow_spawn = true;
        policy.max_children = 1;
        caps.set_proc_policy(policy);

        // Open a real fd (pipe) to stand in for a pidfd; verify it stays open
        // and quota stays at 0 when `max_open_fds` rejects insertion.
        let mut fds = [0 as RawFd; 2];
        // SAFETY: Valid 2-int buffer for `pipe2`.
        assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
        // SAFETY: Fresh fds from `pipe2`.
        let (r_fd, _w_fd): (OwnedFd, OwnedFd) = unsafe {
            (
                std::os::fd::FromRawFd::from_raw_fd(fds[0]),
                std::os::fd::FromRawFd::from_raw_fd(fds[1]),
            )
        };
        let (err, returned) = caps
            .insert_process_fd_or_return(r_fd, 12345, Rights::PROC_ALL)
            .unwrap_err();
        assert_eq!(err, CapError::FdLimitExceeded);
        assert_eq!(caps.open_fds.load(Ordering::Relaxed), 0);
        // Returned `OwnedFd` must still be open (`F_GETFD >= 0`).
        // SAFETY: `returned` is a live `OwnedFd`.
        assert!(unsafe { libc::fcntl(returned.as_raw_fd(), libc::F_GETFD) } >= 0);

        // Now allow fds, set `max_children = 0`, and verify `insert_resource_or_return`
        // also returns the live `OwnedFd` and refunds `open_fds`.
        caps.set_max_open_fds(8);
        let mut zero_children = ProcPolicy::deny_all();
        zero_children.allow_spawn = true;
        zero_children.max_children = 0;
        caps.set_proc_policy(zero_children);
        let (err2, returned2) = caps
            .insert_process_fd_or_return(returned, 12345, Rights::PROC_ALL)
            .unwrap_err();
        assert_eq!(err2, CapError::FdLimitExceeded);
        assert_eq!(caps.open_fds.load(Ordering::Relaxed), 0);
        // SAFETY: `returned2` is still a live `OwnedFd`.
        assert!(unsafe { libc::fcntl(returned2.as_raw_fd(), libc::F_GETFD) } >= 0);
    }

    #[test]
    fn take_os_fd_for_close_retains_shared_handle_until_drop() {
        let mut caps = CapTable::new();
        let mut fds = [0 as RawFd; 2];
        // SAFETY: Valid 2-int buffer for `pipe2`.
        assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
        // SAFETY: Fresh fds from `pipe2`.
        let (r_fd, w_fd) = unsafe {
            (
                std::os::fd::FromRawFd::from_raw_fd(fds[0]),
                std::os::fd::FromRawFd::from_raw_fd(fds[1]),
            )
        };
        let h_shared = caps.insert_pipe_fd(r_fd, Rights::FS_READ).unwrap();
        let h_excl = caps.insert_pipe_fd(w_fd, Rights::FS_WRITE).unwrap();

        // Simulate an in-flight io_uring op holding a clone of `Arc<TrackedFd>`.
        let inflight = caps.get_stream_fd(h_shared, Rights::FS_READ).unwrap();
        let outcome = caps.take_os_fd_for_close(h_shared).unwrap();
        assert!(!outcome.is_socket);
        let raw = outcome.handle.as_raw_fd();
        assert!(matches!(outcome.handle, CloseFdHandle::Shared(_)));
        // Even if the in-flight op completes and drops on another worker first,
        // `outcome.handle` keeps `raw` open until `outcome` is dropped!
        drop(inflight);
        // SAFETY: `outcome.handle` still owns a strong `Arc<TrackedFd>`.
        assert!(unsafe { libc::fcntl(raw, libc::F_GETFD) } >= 0);
        drop(outcome);

        // Unshared descriptor returns `Exclusive`.
        let excl = caps.take_os_fd_for_close(h_excl).unwrap();
        assert!(matches!(excl.handle, CloseFdHandle::Exclusive(_)));
    }

    #[test]
    fn lock_unpoisoned_recovers_after_panic() {
        let mtx = Arc::new(Mutex::new(41u32));
        let mtx2 = Arc::clone(&mtx);
        let _ = std::thread::spawn(move || {
            let mut g = mtx2.lock().unwrap();
            *g = 42;
            panic!("intentional poison");
        })
        .join();
        assert!(mtx.lock().is_err());
        assert_eq!(*lock_unpoisoned(&mtx), 42);
    }

    #[test]
    fn fd_quota_guard_transfer_does_not_leak_arc_refcount() {
        let mut caps = CapTable::new();
        assert_eq!(Arc::strong_count(&caps.open_fds), 1);
        let mut fds = [-1i32; 2];
        // SAFETY: Valid 2-element fd array for `pipe2`.
        assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
        // SAFETY: Fresh fds from `pipe2`.
        let (r_fd, w_fd) = unsafe {
            (
                std::os::fd::FromRawFd::from_raw_fd(fds[0]),
                std::os::fd::FromRawFd::from_raw_fd(fds[1]),
            )
        };
        let guard = caps.reserve_fd_quota().unwrap();
        assert_eq!(Arc::strong_count(&caps.open_fds), 2);
        let h_r = caps
            .insert_file_fd_reserved(r_fd, Rights::FS_READ, guard)
            .unwrap();
        // Transfer into TrackedFd must not retain a leaked Arc clone.
        assert_eq!(Arc::strong_count(&caps.open_fds), 2);
        let h_w = caps.insert_pipe_fd(w_fd, Rights::FS_WRITE).unwrap();
        assert_eq!(Arc::strong_count(&caps.open_fds), 3);
        caps.revoke(h_r).unwrap();
        caps.revoke(h_w).unwrap();
        assert_eq!(caps.open_fds.load(Ordering::Relaxed), 0);
        assert_eq!(Arc::strong_count(&caps.open_fds), 1);
    }
}
