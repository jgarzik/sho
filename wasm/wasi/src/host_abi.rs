//! Typed WASI host-interface binding, pre-resolved `WasiHostOp` dispatch,
//! strict `CanonArgs` decoding, and shared `ResultWriter` helpers for `shomado-wasi`.
//!
//! Every imported WASI function is resolved ONCE at component instantiation /
//! `alias export` time into a [`ResolvedHostOp`], eliminating per-call interface
//! version parsing, `String` cloning, `starts_with` fallbacks, and string matching.

use crate::canon::{
    CanonVal, MAX_FLAT_ASYNC_PARAMS, MAX_FLAT_PARAMS, MAX_FLAT_RESULTS, ResolvedFuncType,
    ResolvedType, flatten_params, flatten_type, read_cabi_string,
};
use crate::component::DispatchStep;
use crate::host::{CoreVal, guest_mem_read, guest_mem_write};
use crate::plan::{HostResourceKind, StringEncoding};

/// Strips `@semver` suffix from a WIT interface name (e.g., `"wasi:cli/stdout@0.2.3"` -> `"wasi:cli/stdout"`).
pub fn strip_interface_version(iface: &str) -> &str {
    iface.split('@').next().unwrap_or(iface)
}

/// WASI preview / release minor version family parsed at import time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WasiVersion {
    V02,
    V03,
}

/// Typed identifier for every supported WASI 0.2 and WASI 0.3 host interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostInterface {
    CliEnvironment,
    CliExit,
    CliStdin,
    CliStdout,
    CliStderr,
    CliTerminalStdin,
    CliTerminalStdout,
    CliTerminalStderr,
    CliTerminalInput,
    CliTerminalOutput,
    ClocksWallClock,
    ClocksMonotonicClock,
    ClocksSystemClock,
    RandomRandom,
    RandomInsecure,
    RandomInsecureSeed,
    IoError,
    IoPoll,
    IoStreams,
    FilesystemPreopens,
    FilesystemTypes,
    SocketsInstanceNetwork,
    SocketsNetwork,
    SocketsTcp,
    SocketsTcpCreateSocket,
    SocketsUdp,
    SocketsUdpCreateSocket,
    SocketsIpNameLookup,
    SocketsTypes,
    HttpTypes,
    HttpOutgoingHandler,
    HttpClient,
    Unknown,
}

impl HostInterface {
    /// Parses a versioned or unversioned WIT interface name once at import time.
    pub fn parse(raw: &str) -> (Self, WasiVersion) {
        let ver = if let Some((_, v)) = raw.split_once('@') {
            if v.starts_with("0.3.") || v == "0.3" {
                WasiVersion::V03
            } else {
                WasiVersion::V02
            }
        } else {
            WasiVersion::V02
        };
        let iface = match strip_interface_version(raw) {
            "wasi:cli/environment" => Self::CliEnvironment,
            "wasi:cli/exit" => Self::CliExit,
            "wasi:cli/stdin" => Self::CliStdin,
            "wasi:cli/stdout" => Self::CliStdout,
            "wasi:cli/stderr" => Self::CliStderr,
            "wasi:cli/terminal-stdin" => Self::CliTerminalStdin,
            "wasi:cli/terminal-stdout" => Self::CliTerminalStdout,
            "wasi:cli/terminal-stderr" => Self::CliTerminalStderr,
            "wasi:cli/terminal-input" => Self::CliTerminalInput,
            "wasi:cli/terminal-output" => Self::CliTerminalOutput,
            "wasi:clocks/wall-clock" => Self::ClocksWallClock,
            "wasi:clocks/monotonic-clock" => Self::ClocksMonotonicClock,
            "wasi:clocks/system-clock" => Self::ClocksSystemClock,
            "wasi:random/random" => Self::RandomRandom,
            "wasi:random/insecure" => Self::RandomInsecure,
            "wasi:random/insecure-seed" => Self::RandomInsecureSeed,
            "wasi:io/error" => Self::IoError,
            "wasi:io/poll" => Self::IoPoll,
            "wasi:io/streams" => Self::IoStreams,
            "wasi:filesystem/preopens" => Self::FilesystemPreopens,
            "wasi:filesystem/types" => Self::FilesystemTypes,
            "wasi:sockets/instance-network" => Self::SocketsInstanceNetwork,
            "wasi:sockets/network" => Self::SocketsNetwork,
            "wasi:sockets/tcp" => Self::SocketsTcp,
            "wasi:sockets/tcp-create-socket" => Self::SocketsTcpCreateSocket,
            "wasi:sockets/udp" => Self::SocketsUdp,
            "wasi:sockets/udp-create-socket" => Self::SocketsUdpCreateSocket,
            "wasi:sockets/ip-name-lookup" => Self::SocketsIpNameLookup,
            "wasi:sockets/types" => Self::SocketsTypes,
            "wasi:http/types" => Self::HttpTypes,
            "wasi:http/outgoing-handler" => Self::HttpOutgoingHandler,
            "wasi:http/client" => Self::HttpClient,
            _ => Self::Unknown,
        };
        (iface, ver)
    }

    /// Resolves a WASI host resource type exported by this interface.
    pub fn host_resource_kind(self, type_name: &str) -> Option<HostResourceKind> {
        match (self, type_name) {
            (Self::IoError, "error") => Some(HostResourceKind::IoError),
            (Self::IoPoll, "pollable") => Some(HostResourceKind::Pollable),
            (Self::IoStreams, "input-stream") => Some(HostResourceKind::InputStream),
            (Self::IoStreams, "output-stream") => Some(HostResourceKind::OutputStream),
            (Self::FilesystemTypes, "descriptor") => Some(HostResourceKind::Descriptor),
            (Self::FilesystemTypes, "directory-entry-stream") => {
                Some(HostResourceKind::DirectoryEntryStream)
            }
            (Self::SocketsNetwork, "network") => Some(HostResourceKind::Network),
            (Self::SocketsTcp | Self::SocketsTypes, "tcp-socket") => {
                Some(HostResourceKind::TcpSocket)
            }
            (Self::SocketsUdp | Self::SocketsTypes, "udp-socket") => {
                Some(HostResourceKind::UdpSocket)
            }
            (Self::SocketsUdp, "incoming-datagram-stream") => {
                Some(HostResourceKind::IncomingDatagramStream)
            }
            (Self::SocketsUdp, "outgoing-datagram-stream") => {
                Some(HostResourceKind::OutgoingDatagramStream)
            }
            (Self::SocketsIpNameLookup, "resolve-address-stream") => {
                Some(HostResourceKind::ResolveAddressStream)
            }
            (Self::HttpTypes, "fields") => Some(HostResourceKind::HttpFields),
            (Self::HttpTypes, "incoming-request") => Some(HostResourceKind::HttpIncomingRequest),
            (Self::HttpTypes, "outgoing-request") => Some(HostResourceKind::HttpOutgoingRequest),
            (Self::HttpTypes, "request-options") => Some(HostResourceKind::HttpRequestOptions),
            (Self::HttpTypes, "response-outparam") => Some(HostResourceKind::HttpResponseOutparam),
            (Self::HttpTypes, "incoming-response") => Some(HostResourceKind::HttpIncomingResponse),
            (Self::HttpTypes, "outgoing-response") => Some(HostResourceKind::HttpOutgoingResponse),
            (Self::HttpTypes, "incoming-body") => Some(HostResourceKind::HttpIncomingBody),
            (Self::HttpTypes, "outgoing-body") => Some(HostResourceKind::HttpOutgoingBody),
            (Self::HttpTypes, "future-trailers") => Some(HostResourceKind::HttpFutureTrailers),
            (Self::HttpTypes, "future-incoming-response") => {
                Some(HostResourceKind::HttpFutureIncomingResponse)
            }
            (Self::HttpTypes, "request") => Some(HostResourceKind::HttpRequest),
            (Self::HttpTypes, "response") => Some(HostResourceKind::HttpResponse),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Pre-resolved typed WASI host operations
// ---------------------------------------------------------------------------

/// Result of resolving `(HostInterface, WasiVersion, name)` once at import/alias time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolvedHostOp {
    Supported(WasiHostOp),
    Unsupported(Box<str>),
}

impl ResolvedHostOp {
    /// Resolves `(iface, version, name)` into a typed [`WasiHostOp`], or retains
    /// a diagnostic label for lazy error-on-call reporting if unsupported.
    pub fn resolve(iface: HostInterface, version: WasiVersion, name: &str) -> Self {
        match WasiHostOp::resolve(iface, version, name) {
            Some(op) => Self::Supported(op),
            None => Self::Unsupported(format!("{iface:?}::{name}").into_boxed_str()),
        }
    }

    pub fn display_label(&self) -> String {
        match self {
            Self::Supported(op) => format!("{op:?}"),
            Self::Unsupported(label) => label.to_string(),
        }
    }
}

/// Top-level typed WASI host operation enum partitioned by owning subsystem.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WasiHostOp {
    Core(CoreOp),
    Fs(FsOp),
    Sockets(SocketsOp),
    Http(HttpOp),
    Wasi03(Wasi03Op),
    Http03(Http03Op),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreOp {
    CliExit,
    CliExitWithCode,
    CliGetArguments,
    CliGetEnvironment,
    CliInitialCwd,
    CliGetStdin,
    CliGetStdout,
    CliGetStderr,
    CliGetTerminal,
    CliDropTerminal,
    MonotonicNow,
    MonotonicResolution,
    MonotonicSubscribeInstant,
    MonotonicSubscribeDuration,
    WallNow,
    WallResolution,
    RandomU64,
    RandomBytes,
    RandomInsecureSeed,
    IoErrorToDebugString,
    IoDropError,
    IoDropPollable,
    IoDropInputStream,
    IoDropOutputStream,
    IoPollableReady,
    IoPollableBlock,
    IoPoll,
    InputStreamRead { blocking: bool },
    InputStreamSkip { blocking: bool },
    InputStreamSubscribe,
    OutputStreamCheckWrite,
    OutputStreamWrite,
    OutputStreamWriteZeroes,
    OutputStreamSplice { blocking: bool },
    OutputStreamFlush,
    OutputStreamSubscribe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FsOp {
    PreopensGetDirectories,
    FilesystemErrorCode,
    DropDescriptor,
    DropDirectoryEntryStream,
    ReadViaStream,
    WriteViaStream,
    AppendViaStream,
    Advise,
    Sync { data_only: bool },
    GetFlags,
    GetType,
    SetSize,
    SetTimes,
    Read,
    Write,
    ReadDirectory,
    ReadDirectoryEntry,
    CreateDirectoryAt,
    Stat,
    StatAt,
    SetTimesAt,
    LinkAt,
    OpenAt,
    ReadlinkAt,
    UnlinkAt { is_dir: bool },
    RenameAt,
    SymlinkAt,
    IsSameObject,
    MetadataHash,
    MetadataHashAt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SocketsOp {
    InstanceNetwork,
    DropNetwork,
    ResolveAddresses,
    ResolveNextAddress,
    ResolveSubscribe,
    DropResolveStream,
    CreateTcpSocket,
    CreateUdpSocket,
    DropTcpSocket,
    TcpStartBind,
    TcpFinishBind,
    TcpStartListen,
    TcpFinishListen,
    TcpStartConnect,
    TcpFinishConnect,
    TcpAccept,
    TcpLocalAddress,
    TcpRemoteAddress,
    TcpIsListening,
    TcpAddressFamily,
    TcpSetListenBacklogSize,
    TcpKeepAliveEnabled,
    TcpSetKeepAliveEnabled,
    TcpKeepAliveIdleTime,
    TcpSetKeepAliveIdleTime,
    TcpKeepAliveInterval,
    TcpSetKeepAliveInterval,
    TcpKeepAliveCount,
    TcpSetKeepAliveCount,
    TcpHopLimit,
    TcpSetHopLimit,
    TcpReceiveBufferSize,
    TcpSetReceiveBufferSize,
    TcpSendBufferSize,
    TcpSetSendBufferSize,
    TcpSubscribe,
    TcpShutdown,
    DropUdpSocket,
    DropIncomingDatagramStream,
    DropOutgoingDatagramStream,
    UdpStartBind,
    UdpFinishBind,
    UdpStream,
    UdpLocalAddress,
    UdpRemoteAddress,
    UdpAddressFamily,
    UdpUnicastHopLimit,
    UdpSetUnicastHopLimit,
    UdpReceiveBufferSize,
    UdpSetReceiveBufferSize,
    UdpSendBufferSize,
    UdpSetSendBufferSize,
    UdpSubscribe,
    IncomingDatagramReceive,
    IncomingDatagramSubscribe,
    OutgoingDatagramCheckSend,
    OutgoingDatagramSend,
    OutgoingDatagramSubscribe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HttpOp {
    OutgoingHandlerHandle,
    HttpErrorCode,
    FieldsNew,
    FieldsFromList,
    FieldsGet,
    FieldsHas,
    FieldsSet,
    FieldsDelete,
    FieldsAppend,
    FieldsEntries,
    FieldsClone,
    DropFields,
    RequestOptionsNew,
    RequestOptionsConnectTimeout,
    RequestOptionsSetConnectTimeout,
    RequestOptionsFirstByteTimeout,
    RequestOptionsSetFirstByteTimeout,
    RequestOptionsBetweenBytesTimeout,
    RequestOptionsSetBetweenBytesTimeout,
    DropRequestOptions,
    OutgoingRequestNew,
    OutgoingRequestBody,
    OutgoingRequestMethod,
    OutgoingRequestSetMethod,
    OutgoingRequestPathWithQuery,
    OutgoingRequestSetPathWithQuery,
    OutgoingRequestScheme,
    OutgoingRequestSetScheme,
    OutgoingRequestAuthority,
    OutgoingRequestSetAuthority,
    OutgoingRequestHeaders,
    DropOutgoingRequest,
    OutgoingBodyWrite,
    OutgoingBodyFinish,
    DropOutgoingBody,
    IncomingResponseStatus,
    IncomingResponseHeaders,
    IncomingResponseConsume,
    DropIncomingResponse,
    IncomingBodyStream,
    IncomingBodyFinish,
    DropIncomingBody,
    FutureTrailersSubscribe,
    FutureTrailersGet,
    DropFutureTrailers,
    FutureIncomingResponseSubscribe,
    FutureIncomingResponseGet,
    DropFutureIncomingResponse,
    IncomingRequestMethod,
    IncomingRequestPathWithQuery,
    IncomingRequestScheme,
    IncomingRequestAuthority,
    IncomingRequestHeaders,
    IncomingRequestConsume,
    DropIncomingRequest,
    OutgoingResponseNew,
    OutgoingResponseStatusCode,
    OutgoingResponseSetStatusCode,
    OutgoingResponseHeaders,
    OutgoingResponseBody,
    DropOutgoingResponse,
    ResponseOutparamSet,
    DropResponseOutparam,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wasi03Op {
    MonotonicNow,
    MonotonicResolution,
    MonotonicWaitFor,
    MonotonicWaitUntil,
    SystemClockNow,
    SystemClockResolution,
    CliStdinReadViaStream,
    CliStdoutWriteViaStream,
    CliStderrWriteViaStream,
    FsReadViaStream,
    FsWriteViaStream,
    FsAppendViaStream,
    FsReadDirectory,
    TcpCreate,
    UdpCreate,
    TcpBind,
    TcpConnect,
    TcpListen,
    TcpSend,
    TcpReceive,
    TcpGetLocalAddress,
    TcpGetRemoteAddress,
    UdpBind,
    UdpSend,
    UdpReceive,
    UdpGetLocalAddress,
    UdpGetRemoteAddress,
    DnsResolveAddresses,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Http03Op {
    ClientSend,
    RequestNew,
    RequestGetMethod,
    RequestSetMethod,
    RequestGetPathWithQuery,
    RequestSetPathWithQuery,
    RequestGetScheme,
    RequestSetScheme,
    RequestGetAuthority,
    RequestSetAuthority,
    RequestGetHeaders,
    RequestConsumeBody,
    DropRequest,
    ResponseNew,
    ResponseGetStatusCode,
    ResponseSetStatusCode,
    ResponseGetHeaders,
    ResponseConsumeBody,
    DropResponse,
}

impl WasiHostOp {
    /// Resolves `(iface, version, name)` into a concrete typed host operation.
    pub fn resolve(iface: HostInterface, version: WasiVersion, name: &str) -> Option<Self> {
        if version == WasiVersion::V03 {
            return Self::resolve_v03(iface, name);
        }
        Self::resolve_v02(iface, name)
    }

    fn resolve_v02(iface: HostInterface, name: &str) -> Option<Self> {
        match iface {
            HostInterface::FilesystemPreopens | HostInterface::FilesystemTypes => {
                resolve_fs_op(iface, name).map(Self::Fs)
            }
            HostInterface::SocketsInstanceNetwork
            | HostInterface::SocketsNetwork
            | HostInterface::SocketsIpNameLookup
            | HostInterface::SocketsTcpCreateSocket
            | HostInterface::SocketsUdpCreateSocket
            | HostInterface::SocketsTcp
            | HostInterface::SocketsUdp => resolve_sockets_op(iface, name).map(Self::Sockets),
            HostInterface::HttpOutgoingHandler | HostInterface::HttpTypes => {
                resolve_http_op(iface, name).map(Self::Http)
            }
            _ => resolve_core_op(iface, name).map(Self::Core),
        }
    }

    fn resolve_v03(iface: HostInterface, name: &str) -> Option<Self> {
        match iface {
            HostInterface::ClocksMonotonicClock => match name {
                "now" => Some(Self::Wasi03(Wasi03Op::MonotonicNow)),
                "get-resolution" | "resolution" => {
                    Some(Self::Wasi03(Wasi03Op::MonotonicResolution))
                }
                "wait-for" => Some(Self::Wasi03(Wasi03Op::MonotonicWaitFor)),
                "wait-until" => Some(Self::Wasi03(Wasi03Op::MonotonicWaitUntil)),
                _ => None,
            },
            HostInterface::ClocksSystemClock | HostInterface::ClocksWallClock => match name {
                "now" => Some(Self::Wasi03(Wasi03Op::SystemClockNow)),
                "get-resolution" | "resolution" => {
                    Some(Self::Wasi03(Wasi03Op::SystemClockResolution))
                }
                _ => None,
            },
            HostInterface::RandomRandom
            | HostInterface::RandomInsecure
            | HostInterface::RandomInsecureSeed
            | HostInterface::CliExit
            | HostInterface::CliTerminalInput
            | HostInterface::CliTerminalOutput
            | HostInterface::CliTerminalStdin
            | HostInterface::CliTerminalStdout
            | HostInterface::CliTerminalStderr => resolve_core_op(iface, name).map(Self::Core),
            HostInterface::CliEnvironment => {
                let mapped = if name == "get-initial-cwd" {
                    "initial-cwd"
                } else {
                    name
                };
                resolve_core_op(iface, mapped).map(Self::Core)
            }
            HostInterface::CliStdin => {
                (name == "read-via-stream").then_some(Self::Wasi03(Wasi03Op::CliStdinReadViaStream))
            }
            HostInterface::CliStdout => (name == "write-via-stream")
                .then_some(Self::Wasi03(Wasi03Op::CliStdoutWriteViaStream)),
            HostInterface::CliStderr => (name == "write-via-stream")
                .then_some(Self::Wasi03(Wasi03Op::CliStderrWriteViaStream)),
            HostInterface::FilesystemPreopens => resolve_fs_op(iface, name).map(Self::Fs),
            HostInterface::FilesystemTypes => match name {
                "[method]descriptor.read-via-stream" => {
                    Some(Self::Wasi03(Wasi03Op::FsReadViaStream))
                }
                "[method]descriptor.write-via-stream" => {
                    Some(Self::Wasi03(Wasi03Op::FsWriteViaStream))
                }
                "[method]descriptor.append-via-stream" => {
                    Some(Self::Wasi03(Wasi03Op::FsAppendViaStream))
                }
                "[method]descriptor.read-directory" => {
                    Some(Self::Wasi03(Wasi03Op::FsReadDirectory))
                }
                _ => resolve_fs_op(iface, name).map(Self::Fs),
            },
            HostInterface::SocketsTypes => match name {
                "[static]tcp-socket.create" => Some(Self::Wasi03(Wasi03Op::TcpCreate)),
                "[static]udp-socket.create" => Some(Self::Wasi03(Wasi03Op::UdpCreate)),
                "[method]tcp-socket.bind" => Some(Self::Wasi03(Wasi03Op::TcpBind)),
                "[method]tcp-socket.connect" => Some(Self::Wasi03(Wasi03Op::TcpConnect)),
                "[method]tcp-socket.listen" => Some(Self::Wasi03(Wasi03Op::TcpListen)),
                "[method]tcp-socket.send" => Some(Self::Wasi03(Wasi03Op::TcpSend)),
                "[method]tcp-socket.receive" => Some(Self::Wasi03(Wasi03Op::TcpReceive)),
                "[method]tcp-socket.get-local-address" => {
                    Some(Self::Wasi03(Wasi03Op::TcpGetLocalAddress))
                }
                "[method]tcp-socket.get-remote-address" => {
                    Some(Self::Wasi03(Wasi03Op::TcpGetRemoteAddress))
                }
                "[method]udp-socket.bind" => Some(Self::Wasi03(Wasi03Op::UdpBind)),
                "[method]udp-socket.send" => Some(Self::Wasi03(Wasi03Op::UdpSend)),
                "[method]udp-socket.receive" => Some(Self::Wasi03(Wasi03Op::UdpReceive)),
                "[method]udp-socket.get-local-address" => {
                    Some(Self::Wasi03(Wasi03Op::UdpGetLocalAddress))
                }
                "[method]udp-socket.get-remote-address" => {
                    Some(Self::Wasi03(Wasi03Op::UdpGetRemoteAddress))
                }
                _ => resolve_sockets_op(HostInterface::SocketsTcp, name)
                    .or_else(|| resolve_sockets_op(HostInterface::SocketsUdp, name))
                    .map(Self::Sockets),
            },
            HostInterface::SocketsIpNameLookup => {
                (name == "resolve-addresses").then_some(Self::Wasi03(Wasi03Op::DnsResolveAddresses))
            }
            HostInterface::HttpClient => {
                (name == "send").then_some(Self::Http03(Http03Op::ClientSend))
            }
            HostInterface::HttpTypes => resolve_http03_types_op(name),
            _ => None,
        }
    }
}

fn resolve_core_op(iface: HostInterface, name: &str) -> Option<CoreOp> {
    Some(match (iface, name) {
        (HostInterface::CliExit, "exit") => CoreOp::CliExit,
        (HostInterface::CliExit, "exit-with-code") => CoreOp::CliExitWithCode,
        (HostInterface::CliEnvironment, "get-arguments") => CoreOp::CliGetArguments,
        (HostInterface::CliEnvironment, "get-environment") => CoreOp::CliGetEnvironment,
        (HostInterface::CliEnvironment, "initial-cwd") => CoreOp::CliInitialCwd,
        (HostInterface::CliStdin, "get-stdin") => CoreOp::CliGetStdin,
        (HostInterface::CliStdout, "get-stdout") => CoreOp::CliGetStdout,
        (HostInterface::CliStderr, "get-stderr") => CoreOp::CliGetStderr,
        (HostInterface::CliTerminalStdin, "get-terminal-stdin")
        | (HostInterface::CliTerminalStdout, "get-terminal-stdout")
        | (HostInterface::CliTerminalStderr, "get-terminal-stderr") => CoreOp::CliGetTerminal,
        (HostInterface::CliTerminalInput, "[resource-drop]terminal-input")
        | (HostInterface::CliTerminalOutput, "[resource-drop]terminal-output") => {
            CoreOp::CliDropTerminal
        }
        (HostInterface::ClocksMonotonicClock, "now") => CoreOp::MonotonicNow,
        (HostInterface::ClocksMonotonicClock, "resolution") => CoreOp::MonotonicResolution,
        (HostInterface::ClocksMonotonicClock, "subscribe-instant") => {
            CoreOp::MonotonicSubscribeInstant
        }
        (HostInterface::ClocksMonotonicClock, "subscribe-duration") => {
            CoreOp::MonotonicSubscribeDuration
        }
        (HostInterface::ClocksWallClock, "now") => CoreOp::WallNow,
        (HostInterface::ClocksWallClock, "resolution") => CoreOp::WallResolution,
        (HostInterface::RandomRandom, "get-random-u64")
        | (HostInterface::RandomInsecure, "get-insecure-random-u64") => CoreOp::RandomU64,
        (HostInterface::RandomRandom, "get-random-bytes")
        | (HostInterface::RandomInsecure, "get-insecure-random-bytes") => CoreOp::RandomBytes,
        (HostInterface::RandomInsecureSeed, "insecure-seed") => CoreOp::RandomInsecureSeed,
        (HostInterface::IoError, "[method]error.to-debug-string") => CoreOp::IoErrorToDebugString,
        (HostInterface::IoError, "[resource-drop]error") => CoreOp::IoDropError,
        (HostInterface::IoPoll, "[resource-drop]pollable") => CoreOp::IoDropPollable,
        (HostInterface::IoPoll, "[method]pollable.ready") => CoreOp::IoPollableReady,
        (HostInterface::IoPoll, "[method]pollable.block") => CoreOp::IoPollableBlock,
        (HostInterface::IoPoll, "poll") => CoreOp::IoPoll,
        (HostInterface::IoStreams, "[resource-drop]input-stream") => CoreOp::IoDropInputStream,
        (HostInterface::IoStreams, "[resource-drop]output-stream") => CoreOp::IoDropOutputStream,
        (HostInterface::IoStreams, "[method]input-stream.read") => {
            CoreOp::InputStreamRead { blocking: false }
        }
        (HostInterface::IoStreams, "[method]input-stream.blocking-read") => {
            CoreOp::InputStreamRead { blocking: true }
        }
        (HostInterface::IoStreams, "[method]input-stream.skip") => {
            CoreOp::InputStreamSkip { blocking: false }
        }
        (HostInterface::IoStreams, "[method]input-stream.blocking-skip") => {
            CoreOp::InputStreamSkip { blocking: true }
        }
        (HostInterface::IoStreams, "[method]input-stream.subscribe") => {
            CoreOp::InputStreamSubscribe
        }
        (HostInterface::IoStreams, "[method]output-stream.check-write") => {
            CoreOp::OutputStreamCheckWrite
        }
        (HostInterface::IoStreams, "[method]output-stream.write")
        | (HostInterface::IoStreams, "[method]output-stream.blocking-write-and-flush") => {
            CoreOp::OutputStreamWrite
        }
        (HostInterface::IoStreams, "[method]output-stream.write-zeroes")
        | (HostInterface::IoStreams, "[method]output-stream.blocking-write-zeroes-and-flush") => {
            CoreOp::OutputStreamWriteZeroes
        }
        (HostInterface::IoStreams, "[method]output-stream.splice") => {
            CoreOp::OutputStreamSplice { blocking: false }
        }
        (HostInterface::IoStreams, "[method]output-stream.blocking-splice") => {
            CoreOp::OutputStreamSplice { blocking: true }
        }
        (HostInterface::IoStreams, "[method]output-stream.flush")
        | (HostInterface::IoStreams, "[method]output-stream.blocking-flush") => {
            CoreOp::OutputStreamFlush
        }
        (HostInterface::IoStreams, "[method]output-stream.subscribe") => {
            CoreOp::OutputStreamSubscribe
        }
        _ => return None,
    })
}

fn resolve_fs_op(iface: HostInterface, name: &str) -> Option<FsOp> {
    Some(match (iface, name) {
        (HostInterface::FilesystemPreopens, "get-directories") => FsOp::PreopensGetDirectories,
        (HostInterface::FilesystemTypes, "filesystem-error-code") => FsOp::FilesystemErrorCode,
        (HostInterface::FilesystemTypes, "[resource-drop]descriptor") => FsOp::DropDescriptor,
        (HostInterface::FilesystemTypes, "[resource-drop]directory-entry-stream") => {
            FsOp::DropDirectoryEntryStream
        }
        (HostInterface::FilesystemTypes, "[method]descriptor.read-via-stream") => {
            FsOp::ReadViaStream
        }
        (HostInterface::FilesystemTypes, "[method]descriptor.write-via-stream") => {
            FsOp::WriteViaStream
        }
        (HostInterface::FilesystemTypes, "[method]descriptor.append-via-stream") => {
            FsOp::AppendViaStream
        }
        (HostInterface::FilesystemTypes, "[method]descriptor.advise") => FsOp::Advise,
        (HostInterface::FilesystemTypes, "[method]descriptor.sync-data") => {
            FsOp::Sync { data_only: true }
        }
        (HostInterface::FilesystemTypes, "[method]descriptor.sync") => {
            FsOp::Sync { data_only: false }
        }
        (HostInterface::FilesystemTypes, "[method]descriptor.get-flags") => FsOp::GetFlags,
        (HostInterface::FilesystemTypes, "[method]descriptor.get-type") => FsOp::GetType,
        (HostInterface::FilesystemTypes, "[method]descriptor.set-size") => FsOp::SetSize,
        (HostInterface::FilesystemTypes, "[method]descriptor.set-times") => FsOp::SetTimes,
        (HostInterface::FilesystemTypes, "[method]descriptor.read") => FsOp::Read,
        (HostInterface::FilesystemTypes, "[method]descriptor.write") => FsOp::Write,
        (HostInterface::FilesystemTypes, "[method]descriptor.read-directory") => {
            FsOp::ReadDirectory
        }
        (HostInterface::FilesystemTypes, "[method]directory-entry-stream.read-directory-entry") => {
            FsOp::ReadDirectoryEntry
        }
        (HostInterface::FilesystemTypes, "[method]descriptor.create-directory-at") => {
            FsOp::CreateDirectoryAt
        }
        (HostInterface::FilesystemTypes, "[method]descriptor.stat") => FsOp::Stat,
        (HostInterface::FilesystemTypes, "[method]descriptor.stat-at") => FsOp::StatAt,
        (HostInterface::FilesystemTypes, "[method]descriptor.set-times-at") => FsOp::SetTimesAt,
        (HostInterface::FilesystemTypes, "[method]descriptor.link-at") => FsOp::LinkAt,
        (HostInterface::FilesystemTypes, "[method]descriptor.open-at") => FsOp::OpenAt,
        (HostInterface::FilesystemTypes, "[method]descriptor.readlink-at") => FsOp::ReadlinkAt,
        (HostInterface::FilesystemTypes, "[method]descriptor.remove-directory-at") => {
            FsOp::UnlinkAt { is_dir: true }
        }
        (HostInterface::FilesystemTypes, "[method]descriptor.unlink-file-at") => {
            FsOp::UnlinkAt { is_dir: false }
        }
        (HostInterface::FilesystemTypes, "[method]descriptor.rename-at") => FsOp::RenameAt,
        (HostInterface::FilesystemTypes, "[method]descriptor.symlink-at") => FsOp::SymlinkAt,
        (HostInterface::FilesystemTypes, "[method]descriptor.is-same-object") => FsOp::IsSameObject,
        (HostInterface::FilesystemTypes, "[method]descriptor.metadata-hash") => FsOp::MetadataHash,
        (HostInterface::FilesystemTypes, "[method]descriptor.metadata-hash-at") => {
            FsOp::MetadataHashAt
        }
        _ => return None,
    })
}

fn resolve_sockets_op(iface: HostInterface, name: &str) -> Option<SocketsOp> {
    Some(match (iface, name) {
        (HostInterface::SocketsInstanceNetwork, "instance-network") => SocketsOp::InstanceNetwork,
        (HostInterface::SocketsNetwork, "[resource-drop]network") => SocketsOp::DropNetwork,
        (HostInterface::SocketsIpNameLookup, "resolve-addresses") => SocketsOp::ResolveAddresses,
        (
            HostInterface::SocketsIpNameLookup,
            "[method]resolve-address-stream.resolve-next-address",
        ) => SocketsOp::ResolveNextAddress,
        (HostInterface::SocketsIpNameLookup, "[method]resolve-address-stream.subscribe") => {
            SocketsOp::ResolveSubscribe
        }
        (HostInterface::SocketsIpNameLookup, "[resource-drop]resolve-address-stream") => {
            SocketsOp::DropResolveStream
        }
        (HostInterface::SocketsTcpCreateSocket, "create-tcp-socket") => SocketsOp::CreateTcpSocket,
        (HostInterface::SocketsUdpCreateSocket, "create-udp-socket") => SocketsOp::CreateUdpSocket,
        (HostInterface::SocketsTcp, "[resource-drop]tcp-socket") => SocketsOp::DropTcpSocket,
        (HostInterface::SocketsTcp, "[method]tcp-socket.start-bind") => SocketsOp::TcpStartBind,
        (HostInterface::SocketsTcp, "[method]tcp-socket.finish-bind") => SocketsOp::TcpFinishBind,
        (HostInterface::SocketsTcp, "[method]tcp-socket.start-listen") => SocketsOp::TcpStartListen,
        (HostInterface::SocketsTcp, "[method]tcp-socket.finish-listen") => {
            SocketsOp::TcpFinishListen
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.start-connect") => {
            SocketsOp::TcpStartConnect
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.finish-connect") => {
            SocketsOp::TcpFinishConnect
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.accept") => SocketsOp::TcpAccept,
        (HostInterface::SocketsTcp, "[method]tcp-socket.local-address") => {
            SocketsOp::TcpLocalAddress
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.remote-address") => {
            SocketsOp::TcpRemoteAddress
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.is-listening") => SocketsOp::TcpIsListening,
        (HostInterface::SocketsTcp, "[method]tcp-socket.address-family") => {
            SocketsOp::TcpAddressFamily
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.set-listen-backlog-size") => {
            SocketsOp::TcpSetListenBacklogSize
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.keep-alive-enabled") => {
            SocketsOp::TcpKeepAliveEnabled
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.set-keep-alive-enabled") => {
            SocketsOp::TcpSetKeepAliveEnabled
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.keep-alive-idle-time") => {
            SocketsOp::TcpKeepAliveIdleTime
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.set-keep-alive-idle-time") => {
            SocketsOp::TcpSetKeepAliveIdleTime
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.keep-alive-interval") => {
            SocketsOp::TcpKeepAliveInterval
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.set-keep-alive-interval") => {
            SocketsOp::TcpSetKeepAliveInterval
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.keep-alive-count") => {
            SocketsOp::TcpKeepAliveCount
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.set-keep-alive-count") => {
            SocketsOp::TcpSetKeepAliveCount
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.hop-limit") => SocketsOp::TcpHopLimit,
        (HostInterface::SocketsTcp, "[method]tcp-socket.set-hop-limit") => {
            SocketsOp::TcpSetHopLimit
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.receive-buffer-size") => {
            SocketsOp::TcpReceiveBufferSize
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.set-receive-buffer-size") => {
            SocketsOp::TcpSetReceiveBufferSize
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.send-buffer-size") => {
            SocketsOp::TcpSendBufferSize
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.set-send-buffer-size") => {
            SocketsOp::TcpSetSendBufferSize
        }
        (HostInterface::SocketsTcp, "[method]tcp-socket.subscribe") => SocketsOp::TcpSubscribe,
        (HostInterface::SocketsTcp, "[method]tcp-socket.shutdown") => SocketsOp::TcpShutdown,
        (HostInterface::SocketsUdp, "[resource-drop]udp-socket") => SocketsOp::DropUdpSocket,
        (HostInterface::SocketsUdp, "[resource-drop]incoming-datagram-stream") => {
            SocketsOp::DropIncomingDatagramStream
        }
        (HostInterface::SocketsUdp, "[resource-drop]outgoing-datagram-stream") => {
            SocketsOp::DropOutgoingDatagramStream
        }
        (HostInterface::SocketsUdp, "[method]udp-socket.start-bind") => SocketsOp::UdpStartBind,
        (HostInterface::SocketsUdp, "[method]udp-socket.finish-bind") => SocketsOp::UdpFinishBind,
        (HostInterface::SocketsUdp, "[method]udp-socket.stream") => SocketsOp::UdpStream,
        (HostInterface::SocketsUdp, "[method]udp-socket.local-address") => {
            SocketsOp::UdpLocalAddress
        }
        (HostInterface::SocketsUdp, "[method]udp-socket.remote-address") => {
            SocketsOp::UdpRemoteAddress
        }
        (HostInterface::SocketsUdp, "[method]udp-socket.address-family") => {
            SocketsOp::UdpAddressFamily
        }
        (HostInterface::SocketsUdp, "[method]udp-socket.unicast-hop-limit") => {
            SocketsOp::UdpUnicastHopLimit
        }
        (HostInterface::SocketsUdp, "[method]udp-socket.set-unicast-hop-limit") => {
            SocketsOp::UdpSetUnicastHopLimit
        }
        (HostInterface::SocketsUdp, "[method]udp-socket.receive-buffer-size") => {
            SocketsOp::UdpReceiveBufferSize
        }
        (HostInterface::SocketsUdp, "[method]udp-socket.set-receive-buffer-size") => {
            SocketsOp::UdpSetReceiveBufferSize
        }
        (HostInterface::SocketsUdp, "[method]udp-socket.send-buffer-size") => {
            SocketsOp::UdpSendBufferSize
        }
        (HostInterface::SocketsUdp, "[method]udp-socket.set-send-buffer-size") => {
            SocketsOp::UdpSetSendBufferSize
        }
        (HostInterface::SocketsUdp, "[method]udp-socket.subscribe") => SocketsOp::UdpSubscribe,
        (HostInterface::SocketsUdp, "[method]incoming-datagram-stream.receive") => {
            SocketsOp::IncomingDatagramReceive
        }
        (HostInterface::SocketsUdp, "[method]incoming-datagram-stream.subscribe") => {
            SocketsOp::IncomingDatagramSubscribe
        }
        (HostInterface::SocketsUdp, "[method]outgoing-datagram-stream.check-send") => {
            SocketsOp::OutgoingDatagramCheckSend
        }
        (HostInterface::SocketsUdp, "[method]outgoing-datagram-stream.send") => {
            SocketsOp::OutgoingDatagramSend
        }
        (HostInterface::SocketsUdp, "[method]outgoing-datagram-stream.subscribe") => {
            SocketsOp::OutgoingDatagramSubscribe
        }
        _ => return None,
    })
}

fn resolve_shared_http_fields_or_options(name: &str) -> Option<HttpOp> {
    Some(match name {
        "[constructor]fields" => HttpOp::FieldsNew,
        "[static]fields.from-list" => HttpOp::FieldsFromList,
        "[method]fields.get" => HttpOp::FieldsGet,
        "[method]fields.has" => HttpOp::FieldsHas,
        "[method]fields.set" => HttpOp::FieldsSet,
        "[method]fields.delete" => HttpOp::FieldsDelete,
        "[method]fields.append" => HttpOp::FieldsAppend,
        "[method]fields.entries" => HttpOp::FieldsEntries,
        "[method]fields.clone" => HttpOp::FieldsClone,
        "[resource-drop]fields" => HttpOp::DropFields,
        "[constructor]request-options" => HttpOp::RequestOptionsNew,
        "[method]request-options.connect-timeout" => HttpOp::RequestOptionsConnectTimeout,
        "[method]request-options.set-connect-timeout" => HttpOp::RequestOptionsSetConnectTimeout,
        "[method]request-options.first-byte-timeout" => HttpOp::RequestOptionsFirstByteTimeout,
        "[method]request-options.set-first-byte-timeout" => {
            HttpOp::RequestOptionsSetFirstByteTimeout
        }
        "[method]request-options.between-bytes-timeout" => {
            HttpOp::RequestOptionsBetweenBytesTimeout
        }
        "[method]request-options.set-between-bytes-timeout" => {
            HttpOp::RequestOptionsSetBetweenBytesTimeout
        }
        "[resource-drop]request-options" => HttpOp::DropRequestOptions,
        _ => return None,
    })
}

fn resolve_http_op(iface: HostInterface, name: &str) -> Option<HttpOp> {
    if iface == HostInterface::HttpOutgoingHandler {
        return (name == "handle").then_some(HttpOp::OutgoingHandlerHandle);
    }
    if iface != HostInterface::HttpTypes {
        return None;
    }
    if let Some(op) = resolve_shared_http_fields_or_options(name) {
        return Some(op);
    }
    Some(match name {
        "http-error-code" => HttpOp::HttpErrorCode,
        "[constructor]outgoing-request" => HttpOp::OutgoingRequestNew,
        "[method]outgoing-request.body" => HttpOp::OutgoingRequestBody,
        "[method]outgoing-request.method" => HttpOp::OutgoingRequestMethod,
        "[method]outgoing-request.set-method" => HttpOp::OutgoingRequestSetMethod,
        "[method]outgoing-request.path-with-query" => HttpOp::OutgoingRequestPathWithQuery,
        "[method]outgoing-request.set-path-with-query" => HttpOp::OutgoingRequestSetPathWithQuery,
        "[method]outgoing-request.scheme" => HttpOp::OutgoingRequestScheme,
        "[method]outgoing-request.set-scheme" => HttpOp::OutgoingRequestSetScheme,
        "[method]outgoing-request.authority" => HttpOp::OutgoingRequestAuthority,
        "[method]outgoing-request.set-authority" => HttpOp::OutgoingRequestSetAuthority,
        "[method]outgoing-request.headers" => HttpOp::OutgoingRequestHeaders,
        "[resource-drop]outgoing-request" => HttpOp::DropOutgoingRequest,
        "[method]outgoing-body.write" => HttpOp::OutgoingBodyWrite,
        "[static]outgoing-body.finish" => HttpOp::OutgoingBodyFinish,
        "[resource-drop]outgoing-body" => HttpOp::DropOutgoingBody,
        "[method]incoming-response.status" => HttpOp::IncomingResponseStatus,
        "[method]incoming-response.headers" => HttpOp::IncomingResponseHeaders,
        "[method]incoming-response.consume" => HttpOp::IncomingResponseConsume,
        "[resource-drop]incoming-response" => HttpOp::DropIncomingResponse,
        "[method]incoming-body.stream" => HttpOp::IncomingBodyStream,
        "[static]incoming-body.finish" => HttpOp::IncomingBodyFinish,
        "[resource-drop]incoming-body" => HttpOp::DropIncomingBody,
        "[method]future-trailers.subscribe" => HttpOp::FutureTrailersSubscribe,
        "[method]future-trailers.get" => HttpOp::FutureTrailersGet,
        "[resource-drop]future-trailers" => HttpOp::DropFutureTrailers,
        "[method]future-incoming-response.subscribe" => HttpOp::FutureIncomingResponseSubscribe,
        "[method]future-incoming-response.get" => HttpOp::FutureIncomingResponseGet,
        "[resource-drop]future-incoming-response" => HttpOp::DropFutureIncomingResponse,
        "[method]incoming-request.method" => HttpOp::IncomingRequestMethod,
        "[method]incoming-request.path-with-query" => HttpOp::IncomingRequestPathWithQuery,
        "[method]incoming-request.scheme" => HttpOp::IncomingRequestScheme,
        "[method]incoming-request.authority" => HttpOp::IncomingRequestAuthority,
        "[method]incoming-request.headers" => HttpOp::IncomingRequestHeaders,
        "[method]incoming-request.consume" => HttpOp::IncomingRequestConsume,
        "[resource-drop]incoming-request" => HttpOp::DropIncomingRequest,
        "[constructor]outgoing-response" => HttpOp::OutgoingResponseNew,
        "[method]outgoing-response.status-code" => HttpOp::OutgoingResponseStatusCode,
        "[method]outgoing-response.set-status-code" => HttpOp::OutgoingResponseSetStatusCode,
        "[method]outgoing-response.headers" => HttpOp::OutgoingResponseHeaders,
        "[method]outgoing-response.body" => HttpOp::OutgoingResponseBody,
        "[resource-drop]outgoing-response" => HttpOp::DropOutgoingResponse,
        "[static]response-outparam.set" => HttpOp::ResponseOutparamSet,
        "[resource-drop]response-outparam" => HttpOp::DropResponseOutparam,
        _ => return None,
    })
}

fn resolve_http03_types_op(name: &str) -> Option<WasiHostOp> {
    if let Some(shared) = resolve_shared_http_fields_or_options(name) {
        return Some(WasiHostOp::Http(shared));
    }
    Some(WasiHostOp::Http03(match name {
        "[static]request.new" => Http03Op::RequestNew,
        "[method]request.get-method" => Http03Op::RequestGetMethod,
        "[method]request.set-method" => Http03Op::RequestSetMethod,
        "[method]request.get-path-with-query" => Http03Op::RequestGetPathWithQuery,
        "[method]request.set-path-with-query" => Http03Op::RequestSetPathWithQuery,
        "[method]request.get-scheme" => Http03Op::RequestGetScheme,
        "[method]request.set-scheme" => Http03Op::RequestSetScheme,
        "[method]request.get-authority" => Http03Op::RequestGetAuthority,
        "[method]request.set-authority" => Http03Op::RequestSetAuthority,
        "[method]request.get-headers" => Http03Op::RequestGetHeaders,
        "[static]request.consume-body" => Http03Op::RequestConsumeBody,
        "[resource-drop]request" => Http03Op::DropRequest,
        "[static]response.new" => Http03Op::ResponseNew,
        "[method]response.get-status-code" => Http03Op::ResponseGetStatusCode,
        "[method]response.set-status-code" => Http03Op::ResponseSetStatusCode,
        "[method]response.get-headers" => Http03Op::ResponseGetHeaders,
        "[static]response.consume-body" => Http03Op::ResponseConsumeBody,
        "[resource-drop]response" => Http03Op::DropResponse,
        _ => return None,
    }))
}

// ---------------------------------------------------------------------------
// Arity validation, typed `CanonArgs`, `ResultWriter`, and `HostCallCtx`
// ---------------------------------------------------------------------------

/// Validates exact expected core argument count against a resolved WIT function
/// signature for both synchronous and asynchronous Canonical ABI lowering.
pub fn validate_host_core_arity(
    sig: &ResolvedFuncType,
    is_async: bool,
    actual_args: usize,
    label: impl FnOnce() -> String,
) -> Result<(), String> {
    let flat_params = flatten_params(&sig.params).len();
    let expected = if is_async {
        let p = if flat_params <= MAX_FLAT_ASYNC_PARAMS {
            flat_params
        } else {
            1
        };
        p + usize::from(sig.result.is_some())
    } else {
        let p = if flat_params <= MAX_FLAT_PARAMS {
            flat_params
        } else {
            1
        };
        let needs_retptr = sig
            .result
            .as_ref()
            .is_some_and(|r| flatten_type(r).len() > MAX_FLAT_RESULTS);
        p + usize::from(needs_retptr)
    };
    if actual_args != expected {
        return Err(format!(
            "host import `{}` core arity mismatch: expected {expected}, got {actual_args}",
            label()
        ));
    }
    Ok(())
}

/// Strict bounds-checked core-argument accessor shared across all WASI host
/// modules (never silently defaults missing arguments to `0`).
#[inline]
pub fn req_u32(args: &[CoreVal], idx: usize) -> Result<u32, String> {
    args.get(idx)
        .map(|v| v.as_i32() as u32)
        .ok_or_else(|| format!("missing required host i32 argument at index {idx}"))
}

/// Strict bounds-checked `u64` core-argument accessor.
#[inline]
pub fn req_u64(args: &[CoreVal], idx: usize) -> Result<u64, String> {
    args.get(idx)
        .map(|v| v.as_i64() as u64)
        .ok_or_else(|| format!("missing required host i64 argument at index {idx}"))
}

/// Bounds-checked typed cursor over flat Canonical ABI `CoreVal` arguments.
#[derive(Clone, Copy, Debug)]
pub struct CanonArgs<'a> {
    raw: &'a [CoreVal],
    pos: usize,
}

impl<'a> CanonArgs<'a> {
    pub fn new(raw: &'a [CoreVal]) -> Self {
        Self { raw, pos: 0 }
    }

    pub fn as_slice(&self) -> &'a [CoreVal] {
        self.raw
    }

    #[inline]
    pub fn u32_at(&self, idx: usize) -> Result<u32, String> {
        req_u32(self.raw, idx)
    }

    #[inline]
    pub fn u64_at(&self, idx: usize) -> Result<u64, String> {
        req_u64(self.raw, idx)
    }

    #[inline]
    pub fn next_u32(&mut self) -> Result<u32, String> {
        let v = req_u32(self.raw, self.pos)?;
        self.pos += 1;
        Ok(v)
    }

    #[inline]
    pub fn next_u64(&mut self) -> Result<u64, String> {
        let v = req_u64(self.raw, self.pos)?;
        self.pos += 1;
        Ok(v)
    }

    #[inline]
    pub fn next_u8(&mut self) -> Result<u8, String> {
        Ok(self.next_u32()? as u8)
    }

    #[inline]
    pub fn next_u16(&mut self) -> Result<u16, String> {
        Ok(self.next_u32()? as u16)
    }

    #[inline]
    pub fn next_bool(&mut self) -> Result<bool, String> {
        Ok(self.next_u32()? != 0)
    }
}

/// Per-call Canonical ABI context passed to every WASI host subsystem dispatcher.
#[derive(Clone, Copy, Debug)]
pub struct HostCallCtx<'a> {
    pub mem_id: Option<u32>,
    pub realloc: Option<u32>,
    pub encoding: StringEncoding,
    pub is_async: bool,
    pub args: CanonArgs<'a>,
}

impl<'a> HostCallCtx<'a> {
    pub fn new(
        mem_id: Option<u32>,
        realloc: Option<u32>,
        encoding: StringEncoding,
        is_async: bool,
        args: &'a [CoreVal],
    ) -> Self {
        Self {
            mem_id,
            realloc,
            encoding,
            is_async,
            args: CanonArgs::new(args),
        }
    }

    pub fn require_mem(&self, op: &str) -> Result<u32, String> {
        self.mem_id
            .ok_or_else(|| format!("missing canonical memory for {op}"))
    }

    pub fn read_string(&self, ptr: u32, len: u32, op: &str) -> Result<String, String> {
        let m = self.require_mem(op)?;
        read_cabi_string(m, self.encoding, ptr, len)
    }

    pub fn read_bytes(&self, ptr: u32, len: usize, op: &str) -> Result<Vec<u8>, String> {
        let m = self.require_mem(op)?;
        let mut buf = vec![0u8; len];
        if len > 0 && !guest_mem_read(m, ptr, &mut buf) {
            return Err(format!("guest memory read fault in {op}"));
        }
        Ok(buf)
    }

    pub fn writer(&self, retptr: u32) -> ResultWriter {
        ResultWriter {
            mem_id: self.mem_id,
            retptr,
        }
    }

    pub fn lower_canon(
        &self,
        retptr: u32,
        ty: ResolvedType,
        val: CanonVal,
        op: &str,
    ) -> Result<DispatchStep, String> {
        let m = self.require_mem(op)?;
        Ok(DispatchStep::lower_canon(
            m,
            self.realloc,
            self.encoding,
            retptr,
            ty,
            val,
        ))
    }
}

/// Shared Canonical ABI linear-memory result writer eliminating duplicated
/// `write_res_*`, `write_sockaddr_*`, and 40-byte HTTP result encoders.
#[derive(Clone, Copy, Debug)]
pub struct ResultWriter {
    pub mem_id: Option<u32>,
    pub retptr: u32,
}

impl ResultWriter {
    pub fn write_bytes(self, bytes: &[u8]) -> Result<(), String> {
        let m = self
            .mem_id
            .ok_or_else(|| "missing canonical memory for retptr write".to_owned())?;
        if !guest_mem_write(m, self.retptr, bytes) {
            return Err("guest memory write fault at retptr".to_owned());
        }
        Ok(())
    }

    pub fn done_bytes(self, bytes: &[u8]) -> Result<DispatchStep, String> {
        self.write_bytes(bytes)?;
        Ok(DispatchStep::Done(Vec::new()))
    }

    pub fn res_unit(self, res: Result<(), u8>) -> Result<DispatchStep, String> {
        let bytes = match res {
            Ok(()) => [0u8, 0u8],
            Err(e) => [1u8, e],
        };
        self.done_bytes(&bytes)
    }

    pub fn ok_u32(self, val: u32) -> Result<DispatchStep, String> {
        let mut ret = [0u8; 8];
        ret[0] = 0;
        ret[4..8].copy_from_slice(&val.to_le_bytes());
        self.done_bytes(&ret)
    }

    pub fn err_u32(self, err: u8) -> Result<DispatchStep, String> {
        let mut ret = [0u8; 8];
        ret[0] = 1;
        ret[4] = err;
        self.done_bytes(&ret)
    }

    pub fn err_unit_u32(self) -> Result<DispatchStep, String> {
        let mut ret = [0u8; 8];
        ret[0] = 1;
        self.done_bytes(&ret)
    }

    pub fn res_u64(self, res: Result<u64, u8>) -> Result<DispatchStep, String> {
        let mut ret = [0u8; 16];
        match res {
            Ok(v) => {
                ret[0] = 0;
                ret[8..16].copy_from_slice(&v.to_le_bytes());
            }
            Err(e) => {
                ret[0] = 1;
                ret[8] = e;
            }
        }
        self.done_bytes(&ret)
    }

    pub fn opt_u64(self, val: Option<u64>) -> Result<DispatchStep, String> {
        let mut ret = [0u8; 16];
        if let Some(v) = val {
            ret[0] = 1;
            ret[8..16].copy_from_slice(&v.to_le_bytes());
        }
        self.done_bytes(&ret)
    }

    pub fn u32_pair(self, a: u32, b: u32) -> Result<DispatchStep, String> {
        let mut out = [0u8; 8];
        out[0..4].copy_from_slice(&a.to_le_bytes());
        out[4..8].copy_from_slice(&b.to_le_bytes());
        self.done_bytes(&out)
    }

    pub fn sockaddr_res(self, res: Result<[u8; 32], u8>) -> Result<DispatchStep, String> {
        let mut out = [0u8; 36];
        match res {
            Ok(addr) => {
                out[0] = 0;
                out[4..36].copy_from_slice(&addr);
            }
            Err(e) => {
                out[0] = 1;
                out[4] = e;
            }
        }
        self.done_bytes(&out)
    }

    /// Writes a 40-byte WASI HTTP `result<own<T>, error-code>` Ok handle.
    pub fn http_ok_handle(self, handle: u32) -> Result<DispatchStep, String> {
        let mut out = [0u8; 40];
        out[0] = 0;
        out[8..12].copy_from_slice(&handle.to_le_bytes());
        self.done_bytes(&out)
    }

    /// Writes a 40-byte WASI HTTP `result<_, error-code>` Err discriminant.
    pub fn http_err(self, code: u8) -> Result<DispatchStep, String> {
        let mut out = [0u8; 40];
        out[0] = 1;
        out[8] = code;
        self.done_bytes(&out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canon::ResolvedType;
    use crate::plan::PlanPrim;

    #[test]
    fn host_interface_parse_versions_and_resources() {
        assert_eq!(
            HostInterface::parse("wasi:cli/stdout@0.2.3"),
            (HostInterface::CliStdout, WasiVersion::V02)
        );
        assert_eq!(
            HostInterface::parse("wasi:http/client@0.3.0-rc-2026-03-15"),
            (HostInterface::HttpClient, WasiVersion::V03)
        );
        assert_eq!(
            HostInterface::parse("wasi:sockets/types@0.3"),
            (HostInterface::SocketsTypes, WasiVersion::V03)
        );
        assert_eq!(
            HostInterface::parse("custom:pkg/unknown@1.0.0"),
            (HostInterface::Unknown, WasiVersion::V02)
        );
        assert_eq!(
            HostInterface::HttpTypes.host_resource_kind("request"),
            Some(HostResourceKind::HttpRequest)
        );
        assert_eq!(
            HostInterface::SocketsTypes.host_resource_kind("tcp-socket"),
            Some(HostResourceKind::TcpSocket)
        );
        assert_eq!(HostInterface::CliStdout.host_resource_kind("fields"), None);
    }

    #[test]
    fn req_args_and_canon_args_cursor_enforce_bounds() {
        let raw = [CoreVal::I32(42), CoreVal::I64(99), CoreVal::I32(1)];
        assert_eq!(req_u32(&raw, 0).unwrap(), 42);
        assert_eq!(req_u64(&raw, 1).unwrap(), 99);
        assert!(req_u32(&raw, 3).is_err());

        let mut args = CanonArgs::new(&raw);
        assert_eq!(args.next_u32().unwrap(), 42);
        assert_eq!(args.next_u64().unwrap(), 99);
        assert!(args.next_bool().unwrap());
        assert!(args.next_u32().is_err());
    }

    #[test]
    fn validate_host_core_arity_sync_and_async() {
        let u32_ty = ResolvedType::Prim(PlanPrim::U32);
        let str_ty = ResolvedType::Prim(PlanPrim::String);

        let sync_sig = ResolvedFuncType {
            is_async: false,
            params: vec![u32_ty.clone(), u32_ty.clone()],
            result: Some(str_ty.clone()),
        };
        assert!(validate_host_core_arity(&sync_sig, false, 3, || "t".to_owned()).is_ok());
        assert!(validate_host_core_arity(&sync_sig, false, 2, || "t".to_owned()).is_err());

        let async_sig = ResolvedFuncType {
            is_async: true,
            params: vec![u32_ty; 5],
            result: Some(str_ty),
        };
        assert!(validate_host_core_arity(&async_sig, true, 2, || "t".to_owned()).is_ok());
        assert!(validate_host_core_arity(&async_sig, true, 6, || "t".to_owned()).is_err());
    }

    #[test]
    fn resolved_host_op_maps_v02_v03_and_shared_operations() {
        assert_eq!(
            ResolvedHostOp::resolve(
                HostInterface::HttpTypes,
                WasiVersion::V03,
                "[constructor]fields"
            ),
            ResolvedHostOp::Supported(WasiHostOp::Http(HttpOp::FieldsNew))
        );
        assert_eq!(
            ResolvedHostOp::resolve(
                HostInterface::HttpTypes,
                WasiVersion::V03,
                "[static]request.new"
            ),
            ResolvedHostOp::Supported(WasiHostOp::Http03(Http03Op::RequestNew))
        );
        assert_eq!(
            ResolvedHostOp::resolve(
                HostInterface::CliEnvironment,
                WasiVersion::V03,
                "get-initial-cwd"
            ),
            ResolvedHostOp::Supported(WasiHostOp::Core(CoreOp::CliInitialCwd))
        );
        assert_eq!(
            ResolvedHostOp::resolve(
                HostInterface::SocketsTypes,
                WasiVersion::V03,
                "[method]tcp-socket.keep-alive-enabled"
            ),
            ResolvedHostOp::Supported(WasiHostOp::Sockets(SocketsOp::TcpKeepAliveEnabled))
        );
        assert_eq!(
            ResolvedHostOp::resolve(
                HostInterface::SocketsTypes,
                WasiVersion::V03,
                "[method]udp-socket.receive"
            ),
            ResolvedHostOp::Supported(WasiHostOp::Wasi03(Wasi03Op::UdpReceive))
        );
        assert!(matches!(
            ResolvedHostOp::resolve(
                HostInterface::HttpTypes,
                WasiVersion::V03,
                "evil-fields-spoof"
            ),
            ResolvedHostOp::Unsupported(_)
        ));
    }
}
