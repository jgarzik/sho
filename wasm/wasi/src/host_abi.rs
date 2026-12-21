//! Typed WASI host-interface binding, strict argument decoding, and unified
//! Canonical ABI host dispatch for `shomado-wasi`.
//!
//! Every imported WASI interface is resolved ONCE at component instantiation /
//! `canon lower` time into `(HostInterface, WasiVersion)` so runtime dispatch
//! never parses `@semver` strings or performs prefix/substring matching.

use crate::canon::{
    MAX_FLAT_ASYNC_PARAMS, MAX_FLAT_PARAMS, MAX_FLAT_RESULTS, ResolvedFuncType, flatten_params,
    flatten_type,
};
use crate::host::CoreVal;
use crate::plan::HostResourceKind;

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

    pub const fn is_filesystem(self) -> bool {
        matches!(self, Self::FilesystemPreopens | Self::FilesystemTypes)
    }

    pub const fn is_sockets(self) -> bool {
        matches!(
            self,
            Self::SocketsInstanceNetwork
                | Self::SocketsNetwork
                | Self::SocketsTcp
                | Self::SocketsTcpCreateSocket
                | Self::SocketsUdp
                | Self::SocketsUdpCreateSocket
                | Self::SocketsIpNameLookup
                | Self::SocketsTypes
        )
    }

    pub const fn is_http(self) -> bool {
        matches!(
            self,
            Self::HttpTypes | Self::HttpOutgoingHandler | Self::HttpClient
        )
    }
}

/// Validates exact expected core argument count against a resolved WIT function
/// signature for both synchronous and asynchronous Canonical ABI lowering.
pub fn validate_host_core_arity(
    sig: &ResolvedFuncType,
    is_async: bool,
    actual_args: usize,
    label: &str,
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
            "host import `{label}` core arity mismatch: expected {expected}, got {actual_args}"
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

/// Returns `true` when `name` is one of the WASI HTTP `fields` or
/// `request-options` operations shared verbatim between WASI 0.2 and WASI 0.3.
pub fn is_shared_http_fields_or_options(name: &str) -> bool {
    matches!(
        name,
        "[constructor]fields"
            | "[static]fields.from-list"
            | "[method]fields.get"
            | "[method]fields.has"
            | "[method]fields.set"
            | "[method]fields.delete"
            | "[method]fields.append"
            | "[method]fields.entries"
            | "[method]fields.clone"
            | "[resource-drop]fields"
            | "[constructor]request-options"
            | "[method]request-options.connect-timeout"
            | "[method]request-options.set-connect-timeout"
            | "[method]request-options.first-byte-timeout"
            | "[method]request-options.set-first-byte-timeout"
            | "[method]request-options.between-bytes-timeout"
            | "[method]request-options.set-between-bytes-timeout"
            | "[resource-drop]request-options"
    )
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
    fn req_args_reject_missing_indices() {
        let args = [CoreVal::I32(42), CoreVal::I64(99)];
        assert_eq!(req_u32(&args, 0).unwrap(), 42);
        assert_eq!(req_u64(&args, 1).unwrap(), 99);
        assert!(req_u32(&args, 2).is_err());
        assert!(req_u64(&args, 5).is_err());
    }

    #[test]
    fn validate_host_core_arity_sync_and_async() {
        let u32_ty = ResolvedType::Prim(PlanPrim::U32);
        let str_ty = ResolvedType::Prim(PlanPrim::String);

        // Sync: 2 flat params, string result (2 flat -> needs retptr) => 3 core args.
        let sync_sig = ResolvedFuncType {
            is_async: false,
            params: vec![u32_ty.clone(), u32_ty.clone()],
            result: Some(str_ty.clone()),
        };
        assert!(validate_host_core_arity(&sync_sig, false, 3, "t").is_ok());
        assert!(validate_host_core_arity(&sync_sig, false, 2, "t").is_err());

        // Async: 5 flat params (> MAX_FLAT_ASYNC_PARAMS=4 -> 1 indirect ptr) + result retptr => 2 core args.
        let async_sig = ResolvedFuncType {
            is_async: true,
            params: vec![u32_ty; 5],
            result: Some(str_ty),
        };
        assert!(validate_host_core_arity(&async_sig, true, 2, "t").is_ok());
        assert!(validate_host_core_arity(&async_sig, true, 6, "t").is_err());
    }

    #[test]
    fn shared_http_fields_and_options_whitelist_is_exact() {
        assert!(is_shared_http_fields_or_options("[constructor]fields"));
        assert!(is_shared_http_fields_or_options("[method]fields.append"));
        assert!(is_shared_http_fields_or_options(
            "[method]request-options.set-connect-timeout"
        ));
        assert!(!is_shared_http_fields_or_options("[static]request.new"));
        assert!(!is_shared_http_fields_or_options("evil-fields-spoof"));
    }
}
