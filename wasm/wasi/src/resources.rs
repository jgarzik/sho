//! Canonical ABI bounded resource handle table (`own<T>` / `borrow<T>`).

use std::collections::{BTreeMap, VecDeque};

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

/// HTTP method representation (`wasi:http/types::method`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HttpMethod {
    Get,
    Head,
    Post,
    Put,
    Delete,
    Connect,
    Options,
    Trace,
    Patch,
    Other(String),
}

impl HttpMethod {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Get => "GET",
            Self::Head => "HEAD",
            Self::Post => "POST",
            Self::Put => "PUT",
            Self::Delete => "DELETE",
            Self::Connect => "CONNECT",
            Self::Options => "OPTIONS",
            Self::Trace => "TRACE",
            Self::Patch => "PATCH",
            Self::Other(s) => s.as_str(),
        }
    }

    pub fn from_token(s: &str) -> Self {
        match s {
            "GET" => Self::Get,
            "HEAD" => Self::Head,
            "POST" => Self::Post,
            "PUT" => Self::Put,
            "DELETE" => Self::Delete,
            "CONNECT" => Self::Connect,
            "OPTIONS" => Self::Options,
            "TRACE" => Self::Trace,
            "PATCH" => Self::Patch,
            other => Self::Other(other.to_owned()),
        }
    }

    pub fn disc(&self) -> u8 {
        match self {
            Self::Get => 0,
            Self::Head => 1,
            Self::Post => 2,
            Self::Put => 3,
            Self::Delete => 4,
            Self::Connect => 5,
            Self::Options => 6,
            Self::Trace => 7,
            Self::Patch => 8,
            Self::Other(_) => 9,
        }
    }
}

/// HTTP scheme representation (`wasi:http/types::scheme`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HttpScheme {
    Http,
    Https,
    Other(String),
}

impl HttpScheme {
    pub fn disc(&self) -> u8 {
        match self {
            Self::Http => 0,
            Self::Https => 1,
            Self::Other(_) => 2,
        }
    }
}

/// Captured outgoing HTTP request parameters pending execution on `future.get()`.
#[derive(Clone, Debug)]
pub struct PendingHttpRequest {
    pub method: HttpMethod,
    pub scheme: Option<HttpScheme>,
    pub authority: Option<String>,
    pub path_with_query: Option<String>,
    pub headers: Vec<(String, Vec<u8>)>,
    pub body_buf_id: u32,
    pub connect_timeout: Option<u64>,
    pub first_byte_timeout: Option<u64>,
    pub between_bytes_timeout: Option<u64>,
}

/// Completed outgoing HTTP response captured by `response-outparam.set`.
#[derive(Clone, Debug)]
pub struct CompletedServerResponse {
    pub status: u16,
    pub headers: Vec<(String, Vec<u8>)>,
    pub body_buf_id: u32,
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
    /// `wasi:filesystem/types@0.2.x` lazy cookie-streaming directory-entry iterator.
    DirectoryEntryStream {
        cap_handle: u32,
        cookie: u64,
        entries: VecDeque<Result<(u8, String), u8>>,
        eof: bool,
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
        remote_addr: Option<[u8; 32]>,
    },
    /// `wasi:sockets/ip-name-lookup@0.2.x` address resolution iterator.
    ResolveAddressStream {
        addrs: Vec<[u8; 18]>,
        pos: usize,
        err: Option<u8>,
    },
    /// `wasi:http/types@0.2.x` header/trailer map.
    HttpFields {
        entries: Vec<(String, Vec<u8>)>,
        immutable: bool,
    },
    /// `wasi:http/types@0.2.x` request timeouts.
    HttpRequestOptions {
        connect_timeout: Option<u64>,
        first_byte_timeout: Option<u64>,
        between_bytes_timeout: Option<u64>,
    },
    /// `wasi:http/types@0.2.x` incoming HTTP request (server-side).
    HttpIncomingRequest {
        method: HttpMethod,
        scheme: Option<HttpScheme>,
        authority: Option<String>,
        path_with_query: Option<String>,
        headers: Vec<(String, Vec<u8>)>,
        body: Option<Vec<u8>>,
        trailers: Option<Vec<(String, Vec<u8>)>>,
    },
    /// `wasi:http/types@0.2.x` outgoing HTTP request (client-side).
    HttpOutgoingRequest {
        method: HttpMethod,
        scheme: Option<HttpScheme>,
        authority: Option<String>,
        path_with_query: Option<String>,
        headers: Vec<(String, Vec<u8>)>,
        body_buf_id: u32,
        body_taken: bool,
    },
    /// `wasi:http/types@0.2.x` incoming HTTP response (client-side).
    HttpIncomingResponse {
        status: u16,
        headers: Vec<(String, Vec<u8>)>,
        body: Option<Vec<u8>>,
        trailers: Option<Vec<(String, Vec<u8>)>>,
    },
    /// `wasi:http/types@0.2.x` outgoing HTTP response (server-side).
    HttpOutgoingResponse {
        status: u16,
        headers: Vec<(String, Vec<u8>)>,
        body_buf_id: u32,
        body_taken: bool,
    },
    /// `wasi:http/types@0.2.x` incoming body resource.
    HttpIncomingBody {
        data: Option<Vec<u8>>,
        trailers: Option<Vec<(String, Vec<u8>)>>,
    },
    /// `wasi:http/types@0.2.x` outgoing body resource.
    HttpOutgoingBody { buf_id: u32, stream_taken: bool },
    /// `wasi:http/types@0.2.x` future trailers.
    HttpFutureTrailers {
        trailers: Option<Vec<(String, Vec<u8>)>>,
        taken: bool,
    },
    /// `wasi:http/types@0.2.x` future incoming response (executes lazily on `get()`).
    HttpFutureIncomingResponse {
        pending: Option<PendingHttpRequest>,
        result: Option<Result<u32, u8>>,
        taken: bool,
    },
    /// `wasi:http/types@0.2.x` server response outparam.
    HttpResponseOutparam { slot_id: u32 },
    /// `wasi:http/types@0.3.x` unified HTTP request resource.
    HttpRequest {
        method: HttpMethod,
        scheme: Option<HttpScheme>,
        authority: Option<String>,
        path_with_query: Option<String>,
        headers: Vec<(String, Vec<u8>)>,
        connect_timeout_ns: Option<u64>,
        first_byte_timeout_ns: Option<u64>,
        between_bytes_timeout_ns: Option<u64>,
        body_bytes: Option<Vec<u8>>,
        body_stream: Option<u32>,
        trailers: Option<Vec<(String, Vec<u8>)>>,
        trailers_future: Option<u32>,
    },
    /// `wasi:http/types@0.3.x` unified HTTP response resource.
    HttpResponse {
        status_code: u16,
        headers: Vec<(String, Vec<u8>)>,
        body_bytes: Option<Vec<u8>>,
        body_stream: Option<u32>,
        trailers: Option<Vec<(String, Vec<u8>)>>,
        trailers_future: Option<u32>,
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
                | (
                    HostResourceKind::HttpFields,
                    HostResource::HttpFields { .. }
                )
                | (
                    HostResourceKind::HttpRequestOptions,
                    HostResource::HttpRequestOptions { .. }
                )
                | (
                    HostResourceKind::HttpIncomingRequest,
                    HostResource::HttpIncomingRequest { .. }
                )
                | (
                    HostResourceKind::HttpOutgoingRequest,
                    HostResource::HttpOutgoingRequest { .. }
                )
                | (
                    HostResourceKind::HttpIncomingResponse,
                    HostResource::HttpIncomingResponse { .. }
                )
                | (
                    HostResourceKind::HttpOutgoingResponse,
                    HostResource::HttpOutgoingResponse { .. }
                )
                | (
                    HostResourceKind::HttpIncomingBody,
                    HostResource::HttpIncomingBody { .. }
                )
                | (
                    HostResourceKind::HttpOutgoingBody,
                    HostResource::HttpOutgoingBody { .. }
                )
                | (
                    HostResourceKind::HttpFutureTrailers,
                    HostResource::HttpFutureTrailers { .. }
                )
                | (
                    HostResourceKind::HttpFutureIncomingResponse,
                    HostResource::HttpFutureIncomingResponse { .. }
                )
                | (
                    HostResourceKind::HttpResponseOutparam,
                    HostResource::HttpResponseOutparam { .. }
                )
                | (
                    HostResourceKind::HttpRequest,
                    HostResource::HttpRequest { .. }
                )
                | (
                    HostResourceKind::HttpResponse,
                    HostResource::HttpResponse { .. }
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
enum ResourceSlot {
    Owned {
        res: Box<HostResource>,
        lend_count: u32,
    },
    Borrow {
        owner: u32,
        lend_count: u32,
    },
}

/// Bounded Canonical ABI handle table (`handle >= 1`, `0` reserved/invalid).
#[derive(Default)]
pub struct ResourceTable {
    slots: BTreeMap<u32, ResourceSlot>,
    next_id: u32,
}

impl ResourceTable {
    fn alloc_id(&mut self) -> Result<u32, String> {
        if self.slots.len() >= MAX_RESOURCES {
            return Err("component resource table limit exceeded".to_owned());
        }
        let mut id = self.next_id.max(1);
        for _ in 0..=MAX_RESOURCES {
            if !self.slots.contains_key(&id) {
                self.next_id = if id == u32::MAX { 1 } else { id + 1 };
                return Ok(id);
            }
            id = if id == u32::MAX { 1 } else { id + 1 };
        }
        Err("component resource handle space exhausted".to_owned())
    }

    pub fn insert(&mut self, res: HostResource) -> Result<u32, String> {
        let id = self.alloc_id()?;
        self.slots.insert(
            id,
            ResourceSlot::Owned {
                res: Box::new(res),
                lend_count: 0,
            },
        );
        Ok(id)
    }

    /// Creates a distinct borrowed handle aliasing `owner` (incrementing
    /// `owner`'s `lend_count`) so a non-defining callee can pass the handle to
    /// host methods or `canon resource.drop` without running the destructor.
    pub fn insert_borrow(&mut self, owner: u32) -> Result<u32, String> {
        if self.resolve_owned_id(owner).is_none() {
            return Err(format!("invalid resource handle {owner}"));
        }
        let id = self.alloc_id()?;
        self.borrow_enter(owner)?;
        self.slots.insert(
            id,
            ResourceSlot::Borrow {
                owner,
                lend_count: 0,
            },
        );
        Ok(id)
    }

    fn resolve_owned_id(&self, mut id: u32) -> Option<u32> {
        for _ in 0..64 {
            match self.slots.get(&id)? {
                ResourceSlot::Owned { .. } => return Some(id),
                ResourceSlot::Borrow { owner, .. } => id = *owner,
            }
        }
        None
    }

    pub fn is_owned(&self, id: u32) -> bool {
        matches!(self.slots.get(&id), Some(ResourceSlot::Owned { .. }))
    }

    pub fn is_borrowed_out(&self, id: u32) -> bool {
        match self.slots.get(&id) {
            Some(ResourceSlot::Owned { lend_count, .. })
            | Some(ResourceSlot::Borrow { lend_count, .. }) => *lend_count != 0,
            None => false,
        }
    }

    pub fn get(&self, id: u32) -> Option<&HostResource> {
        let owned_id = self.resolve_owned_id(id)?;
        match self.slots.get(&owned_id) {
            Some(ResourceSlot::Owned { res, .. }) => Some(res),
            _ => None,
        }
    }

    pub fn get_mut(&mut self, id: u32) -> Option<&mut HostResource> {
        let owned_id = self.resolve_owned_id(id)?;
        match self.slots.get_mut(&owned_id) {
            Some(ResourceSlot::Owned { res, .. }) => Some(res),
            _ => None,
        }
    }

    pub fn borrow_enter(&mut self, id: u32) -> Result<(), String> {
        let slot = self
            .slots
            .get_mut(&id)
            .ok_or_else(|| format!("invalid resource handle {id}"))?;
        let lc = match slot {
            ResourceSlot::Owned { lend_count, .. } | ResourceSlot::Borrow { lend_count, .. } => {
                lend_count
            }
        };
        *lc = lc
            .checked_add(1)
            .ok_or_else(|| "resource borrow count overflow".to_owned())?;
        Ok(())
    }

    pub fn borrow_exit(&mut self, id: u32) {
        if let Some(slot) = self.slots.get_mut(&id) {
            let lc = match slot {
                ResourceSlot::Owned { lend_count, .. }
                | ResourceSlot::Borrow { lend_count, .. } => lend_count,
            };
            *lc = lc.saturating_sub(1);
        }
    }

    /// Reclaims an undropped borrow handle at the end of a cross-component call.
    pub fn release_borrow_handle(&mut self, id: u32) {
        if let Some(ResourceSlot::Borrow { owner, .. }) = self.slots.remove(&id) {
            self.borrow_exit(owner);
        }
    }

    /// Drops an owned handle (rejecting borrow handles and lent handles).
    pub fn drop_handle(&mut self, id: u32) -> Result<HostResource, String> {
        self.drop_matching(id, |_| true)
    }

    /// Drops an owned handle matching `pred` (rejecting borrow handles).
    pub fn drop_matching<F>(&mut self, id: u32, pred: F) -> Result<HostResource, String>
    where
        F: FnOnce(&HostResource) -> bool,
    {
        match self.slots.get(&id) {
            None => return Err(format!("invalid resource handle {id} on drop")),
            Some(ResourceSlot::Borrow { .. }) => {
                return Err(format!(
                    "cannot consume borrowed resource handle {id} as own"
                ));
            }
            Some(ResourceSlot::Owned { res, lend_count }) => {
                if !pred(res) {
                    return Err(format!("resource handle {id} type mismatch on drop"));
                }
                if *lend_count != 0 {
                    return Err(format!("cannot drop borrowed resource handle {id}"));
                }
            }
        }
        match self.slots.remove(&id).unwrap() {
            ResourceSlot::Owned { res, .. } => Ok(*res),
            ResourceSlot::Borrow { .. } => unreachable!(),
        }
    }

    /// Drops either an owned handle (returning `Ok(Some(res))` for destructor/OS
    /// cleanup) or a borrow handle (decrementing the lender's `lend_count` and
    /// returning `Ok(None)` without running the destructor).
    pub fn drop_resource_matching<F>(
        &mut self,
        id: u32,
        pred: F,
    ) -> Result<Option<HostResource>, String>
    where
        F: FnOnce(&HostResource) -> bool,
    {
        let (is_borrow, owner_id) = match self.slots.get(&id) {
            None => return Err(format!("invalid resource handle {id} on drop")),
            Some(ResourceSlot::Owned { res, lend_count }) => {
                if !pred(res) {
                    return Err(format!("resource handle {id} type mismatch on drop"));
                }
                if *lend_count != 0 {
                    return Err(format!("cannot drop borrowed resource handle {id}"));
                }
                (false, 0)
            }
            Some(ResourceSlot::Borrow { owner, lend_count }) => {
                if *lend_count != 0 {
                    return Err(format!("cannot drop borrowed resource handle {id}"));
                }
                let owner_id = *owner;
                let Some(res) = self.get(owner_id) else {
                    return Err(format!("invalid borrowed resource target {owner_id}"));
                };
                if !pred(res) {
                    return Err(format!("resource handle {id} type mismatch on drop"));
                }
                (true, owner_id)
            }
        };
        let removed = self.slots.remove(&id).unwrap();
        if is_borrow {
            self.borrow_exit(owner_id);
            Ok(None)
        } else {
            match removed {
                ResourceSlot::Owned { res, .. } => Ok(Some(*res)),
                ResourceSlot::Borrow { .. } => unreachable!(),
            }
        }
    }
}
