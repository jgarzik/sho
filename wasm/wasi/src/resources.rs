//! Canonical ABI bounded resource handle table (`own<T>` / `borrow<T>`).

use std::collections::BTreeMap;

use crate::plan::HostResourceKind;

const MAX_RESOURCES: usize = 8_192;

/// Backing transport for a `wasi:io/streams@0.2.x` input-stream.
#[derive(Clone, Debug)]
pub enum InputStreamKind {
    Fd {
        cap_handle: u32,
        file_offset: Option<u64>,
    },
    Socket {
        cap_handle: u32,
    },
    Memory {
        data: Vec<u8>,
        pos: usize,
    },
}

/// Backing transport for a `wasi:io/streams@0.2.x` output-stream.
#[derive(Clone, Debug)]
pub enum OutputStreamKind {
    Fd {
        cap_handle: u32,
        file_offset: Option<u64>,
        append: bool,
    },
    Socket {
        cap_handle: u32,
    },
    Buffer {
        target_id: u32,
    },
}

/// State machine for a WASI 0.2 TCP socket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TcpState {
    Unbound,
    BindPending(Option<u8>),
    Bound,
    ListenPending(Option<u8>),
    Listening,
    ConnectPending(Option<u8>),
    Connected,
    Closed,
}

/// State machine for a WASI 0.2 UDP socket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UdpState {
    Unbound,
    BindPending(Option<u8>),
    Bound,
    Connected,
    Closed,
}

/// Runtime representation of a resource owned in a component's handle table.
#[derive(Clone, Debug)]
pub enum HostResource {
    /// Guest-defined component resource (`type_id` is globally unique across nested scopes).
    Guest {
        type_id: u32,
        rep: u32,
        dtor_slot: Option<u32>,
    },
    /// `wasi:io/error@0.2.x` error resource.
    IoError { msg: String, fs_errno: Option<u8> },
    /// `wasi:io/streams@0.2.x` input-stream.
    InputStream { kind: InputStreamKind, closed: bool },
    /// `wasi:io/streams@0.2.x` output-stream.
    OutputStream {
        kind: OutputStreamKind,
        closed: bool,
    },
    /// `wasi:io/poll@0.2.x` pollable backed by monotonic deadline or fd readiness.
    Pollable(PollableKind),
    /// `wasi:filesystem/types@0.2.x` file/directory descriptor.
    Descriptor {
        cap_handle: u32,
        flags: u8,
        is_dir: bool,
        owns_cap: bool,
    },
    /// `wasi:filesystem/types@0.2.x` buffered directory-entry iterator.
    DirectoryEntryStream {
        entries: Vec<(u8, String)>,
        pos: usize,
    },
    /// `wasi:sockets/network@0.2.x` capability token.
    Network,
    /// `wasi:sockets/tcp@0.2.x` TCP socket.
    TcpSocket {
        cap_handle: u32,
        family: u8,
        state: TcpState,
        backlog: u64,
    },
    /// `wasi:sockets/udp@0.2.x` UDP socket.
    UdpSocket {
        cap_handle: u32,
        family: u8,
        state: UdpState,
        remote_addr: Option<[u8; 32]>,
    },
    /// `wasi:sockets/udp@0.2.x` incoming datagram stream.
    IncomingDatagramStream { cap_handle: u32, family: u8 },
    /// `wasi:sockets/udp@0.2.x` outgoing datagram stream.
    OutgoingDatagramStream {
        cap_handle: u32,
        family: u8,
        connected: bool,
    },
    /// `wasi:sockets/ip-name-lookup@0.2.x` address resolution iterator.
    ResolveAddressStream {
        addrs: Vec<[u8; 18]>,
        pos: usize,
        err: Option<u8>,
    },
}

impl HostResource {
    pub fn io_error(msg: impl Into<String>) -> Self {
        Self::IoError {
            msg: msg.into(),
            fs_errno: None,
        }
    }

    pub fn fs_io_error(msg: impl Into<String>, fs_errno: u8) -> Self {
        Self::IoError {
            msg: msg.into(),
            fs_errno: Some(fs_errno),
        }
    }

    pub fn matches_host_kind(&self, kind: HostResourceKind) -> bool {
        matches!(
            (kind, self),
            (HostResourceKind::IoError, HostResource::IoError { .. })
                | (HostResourceKind::Pollable, HostResource::Pollable(_))
                | (
                    HostResourceKind::InputStream,
                    HostResource::InputStream { .. }
                )
                | (
                    HostResourceKind::OutputStream,
                    HostResource::OutputStream { .. }
                )
                | (
                    HostResourceKind::Descriptor,
                    HostResource::Descriptor { .. }
                )
                | (
                    HostResourceKind::DirectoryEntryStream,
                    HostResource::DirectoryEntryStream { .. }
                )
                | (HostResourceKind::Network, HostResource::Network)
                | (HostResourceKind::TcpSocket, HostResource::TcpSocket { .. })
                | (HostResourceKind::UdpSocket, HostResource::UdpSocket { .. })
                | (
                    HostResourceKind::IncomingDatagramStream,
                    HostResource::IncomingDatagramStream { .. }
                )
                | (
                    HostResourceKind::OutgoingDatagramStream,
                    HostResource::OutgoingDatagramStream { .. }
                )
                | (
                    HostResourceKind::ResolveAddressStream,
                    HostResource::ResolveAddressStream { .. }
                )
        )
    }
}

#[derive(Clone, Debug)]
pub enum PollableKind {
    MonotonicDeadline(u64),
    FdReady { cap_handle: u32, mask: u16 },
    AlwaysReady,
}

#[derive(Clone, Debug)]
struct ResourceSlot {
    res: HostResource,
    lend_count: u32,
}

/// Bounded Canonical ABI handle table (`handle >= 1`, `0` reserved/invalid).
#[derive(Default)]
pub struct ResourceTable {
    slots: BTreeMap<u32, ResourceSlot>,
    next_id: u32,
}

impl ResourceTable {
    pub fn insert(&mut self, res: HostResource) -> Result<u32, String> {
        if self.slots.len() >= MAX_RESOURCES {
            return Err("component resource table limit exceeded".to_owned());
        }
        let mut id = self.next_id.max(1);
        while self.slots.contains_key(&id) {
            id = id
                .checked_add(1)
                .ok_or_else(|| "component resource handle space exhausted".to_owned())?;
        }
        self.next_id = id.saturating_add(1);
        self.slots.insert(id, ResourceSlot { res, lend_count: 0 });
        Ok(id)
    }

    pub fn get(&self, id: u32) -> Option<&HostResource> {
        self.slots.get(&id).map(|s| &s.res)
    }

    pub fn get_mut(&mut self, id: u32) -> Option<&mut HostResource> {
        self.slots.get_mut(&id).map(|s| &mut s.res)
    }

    pub fn borrow_enter(&mut self, id: u32) -> Result<(), String> {
        let slot = self
            .slots
            .get_mut(&id)
            .ok_or_else(|| format!("invalid resource handle {id}"))?;
        slot.lend_count = slot
            .lend_count
            .checked_add(1)
            .ok_or_else(|| "resource borrow count overflow".to_owned())?;
        Ok(())
    }

    pub fn borrow_exit(&mut self, id: u32) {
        if let Some(slot) = self.slots.get_mut(&id) {
            slot.lend_count = slot.lend_count.saturating_sub(1);
        }
    }

    pub fn drop_handle(&mut self, id: u32) -> Result<HostResource, String> {
        self.drop_matching(id, |_| true)
    }

    pub fn drop_matching<F>(&mut self, id: u32, pred: F) -> Result<HostResource, String>
    where
        F: FnOnce(&HostResource) -> bool,
    {
        let Some(slot) = self.slots.get(&id) else {
            return Err(format!("invalid resource handle {id} on drop"));
        };
        if !pred(&slot.res) {
            return Err(format!("resource handle {id} type mismatch on drop"));
        }
        if slot.lend_count != 0 {
            return Err(format!("cannot drop borrowed resource handle {id}"));
        }
        Ok(self.slots.remove(&id).unwrap().res)
    }
}
