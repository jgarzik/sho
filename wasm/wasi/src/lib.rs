//! Sandboxed pure-Rust WASI 0.1 (`wasi_snapshot_preview1`) and Component Model
//! Canonical ABI (`wasi:cli`, `wasi:io`, `wasi:clocks`, `wasi:random`) guest
//! runtime component for `shoken` / `shomado`.

pub mod async_abi;
pub mod canon;
pub mod component;
pub mod core_scan;
pub mod fs;
pub mod host;
pub mod host_abi;
pub mod http;
pub mod http03;
pub mod ops;
pub mod plan;
pub mod preview1;
pub mod resources;
#[cfg(target_arch = "wasm32")]
mod rt_ctx;
#[cfg(target_arch = "wasm32")]
mod scheduler;
#[cfg(target_arch = "wasm32")]
mod serve;
pub mod sockets;
pub mod stream_io;
#[cfg(target_arch = "wasm32")]
mod trampoline;
pub mod types;
pub mod wasi03;
pub mod wasi_core;

/// Boot payload mode constants sent over `in_handle` to `wasi_run`.
pub const BOOT_MODE_PREVIEW1: u8 = 0;
pub const BOOT_MODE_COMPONENT_PLAN: u8 = 1;
pub const BOOT_MODE_COMPONENT_SERVE: u8 = 2;

/// Thin `wasm32` C-ABI entry points delegating to [`trampoline`],
/// [`scheduler`], and [`serve`].
#[cfg(target_arch = "wasm32")]
mod abi {
    use crate::host::{ipc_recv_all, ipc_send};
    use crate::preview1::{PreopenSpec, read_boot_bytes, read_boot_str, read_boot_u32};
    use crate::scheduler::run_component_plan;
    use crate::serve::serve_component_http;
    use crate::trampoline::{dispatch_guest_import, run_preview1};
    use crate::{BOOT_MODE_COMPONENT_PLAN, BOOT_MODE_COMPONENT_SERVE, BOOT_MODE_PREVIEW1};

    fn send_reply(out_handle: u32, status: u8, exit_code: i32, msg: &str) {
        if out_handle == 0 {
            return;
        }
        let mut out = Vec::with_capacity(5 + msg.len());
        out.push(status);
        out.extend_from_slice(&exit_code.to_le_bytes());
        out.extend_from_slice(msg.as_bytes());
        let _ = ipc_send(out_handle, &out);
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn __sho_wasm_alloc(len: i32) -> i32 {
        let size = (len as usize).max(1);
        let Ok(layout) = core::alloc::Layout::from_size_align(size, 8) else {
            return 0;
        };
        // SAFETY: non-zero size with valid 8-byte alignment.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        ptr as i32
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn __sho_wasm_free(ptr: i32, len: i32) {
        if ptr == 0 {
            return;
        }
        let size = (len as usize).max(1);
        if let Ok(layout) = core::alloc::Layout::from_size_align(size, 8) {
            // SAFETY: matches allocation created by `__sho_wasm_alloc`.
            unsafe { std::alloc::dealloc(ptr as *mut u8, layout) };
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn __sho_wasm_js_import(cb_id: i32, buf_ptr: i32, buf_len: i32) -> i32 {
        let len = buf_len as usize;
        if buf_ptr == 0 || len < 8 {
            return -1;
        }
        // SAFETY: `shoken` allocated `[buf_ptr, buf_ptr + len)` via `__sho_wasm_alloc`.
        let buf = unsafe { core::slice::from_raw_parts_mut(buf_ptr as *mut u8, len) };
        dispatch_guest_import(cb_id, buf)
    }

    fn ensure_indirect_table() {
        fn noop() {}
        let f: fn() = core::hint::black_box(noop);
        f();
    }

    /// Main guest entry point executed inside a `shoken` domain.
    #[unsafe(no_mangle)]
    pub extern "C" fn wasi_run(in_handle: i32, out_handle: i32) -> i32 {
        ensure_indirect_table();
        let in_h = in_handle as u32;
        let out_h = out_handle as u32;
        let boot = match ipc_recv_all(in_h) {
            Ok(b) => b,
            Err(st) => {
                send_reply(
                    out_h,
                    1,
                    1,
                    &format!("failed to receive WASI boot payload ({st})"),
                );
                return 1;
            }
        };
        if boot.is_empty() {
            send_reply(out_h, 1, 1, "empty WASI boot payload");
            return 1;
        }
        let mode = boot[0];
        let mut pos = 1usize;
        let Some(export_name) = read_boot_str(&boot, &mut pos) else {
            send_reply(out_h, 1, 1, "malformed WASI boot export name");
            return 1;
        };
        let Some(preopen_count) = read_boot_u32(&boot, &mut pos) else {
            send_reply(out_h, 1, 1, "malformed WASI boot preopen count");
            return 1;
        };
        let mut preopens = Vec::with_capacity(preopen_count.min(256) as usize);
        for _ in 0..preopen_count {
            let Some(cap_handle) = read_boot_u32(&boot, &mut pos) else {
                send_reply(out_h, 1, 1, "malformed WASI preopen cap");
                return 1;
            };
            let Some(&ro) = boot.get(pos) else {
                send_reply(out_h, 1, 1, "malformed WASI preopen readonly flag");
                return 1;
            };
            pos += 1;
            let Some(guest_path) = read_boot_str(&boot, &mut pos) else {
                send_reply(out_h, 1, 1, "malformed WASI preopen path");
                return 1;
            };
            preopens.push(PreopenSpec {
                cap_handle,
                readonly: ro != 0,
                guest_path,
            });
        }
        let Some(payload) = read_boot_bytes(&boot, &mut pos) else {
            send_reply(out_h, 1, 1, "malformed WASI payload bytes");
            return 1;
        };
        let svc_handle = read_boot_u32(&boot, &mut pos).unwrap_or(0);
        let serve_reuse_port = boot.get(pos).copied().unwrap_or(0) != 0;
        if pos < boot.len() {
            pos += 1;
        }
        let serve_max_requests = read_boot_u32(&boot, &mut pos).unwrap_or(0);

        let result = match mode {
            BOOT_MODE_PREVIEW1 => run_preview1(&export_name, &preopens, payload),
            BOOT_MODE_COMPONENT_PLAN => {
                run_component_plan(&export_name, preopens, svc_handle, payload)
            }
            BOOT_MODE_COMPONENT_SERVE => serve_component_http(
                &export_name,
                preopens,
                svc_handle,
                serve_reuse_port,
                serve_max_requests,
                out_h,
                payload,
            ),
            other => Err(format!("unknown WASI boot mode {other}")),
        };
        match result {
            Ok(code) => {
                send_reply(out_h, 0, code, "");
                code
            }
            Err(msg) => {
                send_reply(out_h, 1, 1, &msg);
                1
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::canon::{
        CanonVal, FlatType, ResolvedType, flatten_type, size_align, validate_and_borrow_resources,
    };
    use crate::core_scan::scan_core_module;
    use crate::host_abi::strip_interface_version;
    use crate::plan::PlanPrim;
    use crate::preview1::Preview1Fn;
    use crate::resources::{HostResource, ResourceTable};
    use crate::types::{
        ERRNO_BADF, ERRNO_NOENT, ERRNO_NOTCAPABLE, FILETYPE_REGULAR_FILE, linux_errno_to_wasi,
        stat88_to_wasi_filestat,
    };

    #[test]
    fn preview1_fn_roundtrip_all_46_entries() {
        for id in 1..=46u32 {
            assert!(Preview1Fn::from_id(id).is_some(), "missing id {id}");
        }
        assert!(Preview1Fn::from_id(0).is_none());
        assert!(Preview1Fn::from_id(47).is_none());
        assert_eq!(Preview1Fn::from_name("fd_write"), Some(Preview1Fn::FdWrite));
        assert_eq!(
            Preview1Fn::from_name("poll_oneoff"),
            Some(Preview1Fn::PollOneoff)
        );
        assert_eq!(
            Preview1Fn::from_name("sock_accept"),
            Some(Preview1Fn::SockAccept)
        );
    }

    #[test]
    fn stat88_and_errno_translation() {
        assert_eq!(linux_errno_to_wasi(2), ERRNO_NOENT);
        assert_eq!(linux_errno_to_wasi(9), ERRNO_BADF);
        assert_eq!(
            crate::types::cqe_to_wasi_errno(crate::host::GuestCqe {
                user_data: 0,
                status: crate::host::RING_EPERM,
                aux: 0
            }),
            ERRNO_NOTCAPABLE
        );

        let mut raw = [0u8; 88];
        raw[0..8].copy_from_slice(&4096u64.to_le_bytes()); // size
        raw[8..16].copy_from_slice(&77u64.to_le_bytes()); // ino
        raw[16..24].copy_from_slice(&99u64.to_le_bytes()); // dev
        raw[24..28].copy_from_slice(&2u32.to_le_bytes()); // nlink
        raw[28..32].copy_from_slice(&0o100644u32.to_le_bytes()); // regular file
        raw[52..60].copy_from_slice(&10i64.to_le_bytes()); // mtime sec
        raw[60..64].copy_from_slice(&500u32.to_le_bytes()); // mtime nsec

        let st = stat88_to_wasi_filestat(&raw);
        assert_eq!(u64::from_le_bytes(st[0..8].try_into().unwrap()), 99);
        assert_eq!(u64::from_le_bytes(st[8..16].try_into().unwrap()), 77);
        assert_eq!(st[16], FILETYPE_REGULAR_FILE);
        assert_eq!(u64::from_le_bytes(st[24..32].try_into().unwrap()), 2);
        assert_eq!(u64::from_le_bytes(st[32..40].try_into().unwrap()), 4096);
        assert_eq!(
            u64::from_le_bytes(st[48..56].try_into().unwrap()),
            10_000_000_500
        );
    }

    #[test]
    fn resource_table_tracks_borrows_and_prevents_drop_while_borrowed() {
        let mut tbl = ResourceTable::default();
        let h = tbl.insert(HostResource::io_error("boom")).expect("insert");
        assert!(h >= 1);
        tbl.borrow_enter(h).unwrap();
        assert!(tbl.drop_handle(h).is_err());
        tbl.borrow_exit(h);
        assert!(tbl.drop_handle(h).is_ok());
        assert!(tbl.drop_handle(h).is_err());
    }

    #[test]
    fn canonical_abi_layout_flattening_and_own_move_semantics() {
        // Record { a: u8, b: u64, c: string } -> align 8, offsets 0, 8, 16 -> size 24.
        let rec = ResolvedType::Record(vec![
            ResolvedType::Prim(PlanPrim::U8),
            ResolvedType::Prim(PlanPrim::U64),
            ResolvedType::Prim(PlanPrim::String),
        ]);
        assert_eq!(size_align(&rec).unwrap(), (24, 8));
        assert_eq!(
            flatten_type(&rec),
            vec![FlatType::I32, FlatType::I64, FlatType::I32, FlatType::I32]
        );

        // Variant [none, f32, i64] -> disc 1, align 8, payload_off 8, size 16, flat [I32, I64].
        let var = ResolvedType::Variant(vec![
            None,
            Some(ResolvedType::Prim(PlanPrim::F32)),
            Some(ResolvedType::Prim(PlanPrim::S64)),
        ]);
        assert_eq!(size_align(&var).unwrap(), (16, 8));
        assert_eq!(flatten_type(&var), vec![FlatType::I32, FlatType::I64]);

        // Flags(40) -> 2 words (8 bytes, align 4).
        assert_eq!(size_align(&ResolvedType::Flags(40)).unwrap(), (8, 4));
        assert_eq!(
            flatten_type(&ResolvedType::Flags(40)),
            vec![FlatType::I32, FlatType::I32]
        );

        use crate::canon::{BorrowGuard, ResourceExpectation, validate_return_resource};
        // Linear move semantics for `Own` and borrow guard for `Borrow`.
        let mut tbl = ResourceTable::default();
        let h = tbl
            .insert(HostResource::Guest {
                type_id: 7,
                rep: 42,
                dtor_slot: None,
            })
            .unwrap();
        let mut vals = vec![CanonVal::Own(h)];
        let mut borrowed = Vec::new();
        let exp_rt = ResourceExpectation::Runtime {
            type_id: 7,
            defining_scope: Some(2),
        };
        let moved = validate_and_borrow_resources(
            &mut tbl,
            1,
            &[ResolvedType::Own(exp_rt)],
            &mut vals,
            &mut borrowed,
        )
        .unwrap();
        let CanonVal::Own(new_h) = vals[0] else {
            unreachable!();
        };
        assert_eq!(moved, vec![new_h]);
        assert_ne!(new_h, h);
        assert!(tbl.get(h).is_none());
        assert!(tbl.get(new_h).is_some());

        // Borrow targeting defining scope lowers `rep` directly (42) and lends `new_h`.
        let mut b_def = vec![CanonVal::Borrow(new_h)];
        let mut b_guards = Vec::new();
        validate_and_borrow_resources(
            &mut tbl,
            2,
            &[ResolvedType::Borrow(exp_rt)],
            &mut b_def,
            &mut b_guards,
        )
        .unwrap();
        assert_eq!(b_def[0], CanonVal::Borrow(42));
        assert_eq!(
            b_guards,
            vec![BorrowGuard::DirectRep {
                owner_handle: new_h
            }]
        );
        assert!(tbl.drop_handle(new_h).is_err());
        tbl.borrow_exit(new_h);

        // Borrow targeting non-defining scope creates a distinct borrow handle that
        // `drop_resource_matching` drops cleanly without dropping the owner.
        let mut b_nondef = vec![CanonVal::Borrow(new_h)];
        let mut b_guards2 = Vec::new();
        validate_and_borrow_resources(
            &mut tbl,
            3,
            &[ResolvedType::Borrow(exp_rt)],
            &mut b_nondef,
            &mut b_guards2,
        )
        .unwrap();
        let CanonVal::Borrow(bh) = b_nondef[0] else {
            unreachable!();
        };
        assert_ne!(bh, new_h);
        assert!(tbl.drop_handle(new_h).is_err());
        // Dropping the borrow handle returns Ok(None) and releases lend_count on owner.
        assert!(tbl.drop_resource_matching(bh, |_| true).unwrap().is_none());
        assert!(!tbl.is_borrowed_out(new_h));

        // Type mismatch rejected (runtime & host resources).
        let mut bad = vec![CanonVal::Borrow(new_h)];
        assert!(
            validate_and_borrow_resources(
                &mut tbl,
                1,
                &[ResolvedType::Borrow(ResourceExpectation::Runtime {
                    type_id: 9,
                    defining_scope: None,
                })],
                &mut bad,
                &mut borrowed
            )
            .is_err()
        );
        assert!(
            validate_and_borrow_resources(
                &mut tbl,
                1,
                &[ResolvedType::Borrow(ResourceExpectation::Host(
                    crate::plan::HostResourceKind::Descriptor
                ))],
                &mut bad,
                &mut borrowed
            )
            .is_err()
        );
        // Returned own<T> is moved to a fresh handle; returned borrow<T> is rejected.
        let mut ret_own = CanonVal::Own(new_h);
        validate_return_resource(&mut tbl, &ResolvedType::Own(exp_rt), &mut ret_own).unwrap();
        let CanonVal::Own(ret_h) = ret_own else {
            unreachable!();
        };
        assert_ne!(ret_h, new_h);
        assert!(tbl.get(new_h).is_none());
        let mut ret_borrow = CanonVal::Borrow(ret_h);
        assert!(
            validate_return_resource(&mut tbl, &ResolvedType::Borrow(exp_rt), &mut ret_borrow)
                .is_err()
        );
    }

    #[test]
    fn wasi_fs_errno_and_descriptor_type_mappings() {
        use crate::fs::{
            FS_ERR_EXIST, FS_ERR_NO_ENTRY, FS_ERR_NOT_DIRECTORY, FS_ERR_NOT_PERMITTED,
            linux_errno_to_fs_error, mode_to_descriptor_type,
        };
        assert_eq!(linux_errno_to_fs_error(1), FS_ERR_NOT_PERMITTED);
        assert_eq!(linux_errno_to_fs_error(2), FS_ERR_NO_ENTRY);
        assert_eq!(linux_errno_to_fs_error(17), FS_ERR_EXIST);
        assert_eq!(linux_errno_to_fs_error(20), FS_ERR_NOT_DIRECTORY);
        assert_eq!(mode_to_descriptor_type(0o040755), 3); // directory
        assert_eq!(mode_to_descriptor_type(0o100644), 6); // regular-file
        assert_eq!(mode_to_descriptor_type(0o120777), 5); // symbolic-link
    }

    #[test]
    fn wasi_sockets_wire_and_errno_mappings() {
        use crate::sockets::{
            SOCK_ERR_ACCESS_DENIED, SOCK_ERR_ADDRESS_IN_USE, SOCK_ERR_CONNECTION_REFUSED,
            SOCK_ERR_WOULD_BLOCK, linux_errno_to_sock_error, wire_to_wasi_ip,
            wire_to_wasi_sockaddr,
        };
        assert_eq!(linux_errno_to_sock_error(13), SOCK_ERR_ACCESS_DENIED);
        assert_eq!(linux_errno_to_sock_error(11), SOCK_ERR_WOULD_BLOCK);
        assert_eq!(linux_errno_to_sock_error(98), SOCK_ERR_ADDRESS_IN_USE);
        assert_eq!(linux_errno_to_sock_error(111), SOCK_ERR_CONNECTION_REFUSED);

        // IPv4 127.0.0.1:8080 wire format: [1, 0, port_lo, port_hi, 127, 0, 0, 1]
        let port = 8080u16.to_le_bytes();
        let v4_wire = [1, 0, port[0], port[1], 127, 0, 0, 1];
        let sa = wire_to_wasi_sockaddr(&v4_wire).expect("v4 sockaddr");
        assert_eq!(sa[0], 0); // ipv4
        assert_eq!(u16::from_le_bytes([sa[4], sa[5]]), 8080);
        assert_eq!(&sa[6..10], &[127, 0, 0, 1]);

        let ip = wire_to_wasi_ip(&v4_wire).expect("v4 ip");
        assert_eq!(ip[0], 0);
        assert_eq!(&ip[2..6], &[127, 0, 0, 1]);
    }

    #[test]
    fn wasi_http_parser_serializer_and_header_validation() {
        use crate::http::{
            is_valid_header_name, is_valid_header_value, parse_authority, parse_http1_request,
            parse_http1_response, serialize_http1_response,
        };

        assert!(is_valid_header_name("x-custom-header"));
        assert!(!is_valid_header_name("bad header"));
        assert!(is_valid_header_value(b"ok-value"));
        assert!(!is_valid_header_value(b"bad\r\nInjected: 1"));

        assert_eq!(
            parse_authority("example.com:8443", 443).unwrap(),
            ("example.com".to_owned(), 8443)
        );
        assert_eq!(
            parse_authority("[::1]:8080", 80).unwrap(),
            ("::1".to_owned(), 8080)
        );
        // Reject malformed authorities: empty host, signed port, non-IPv6 brackets.
        assert!(parse_authority("", 80).is_err());
        assert!(parse_authority(":8080", 80).is_err());
        assert!(parse_authority("[]:8080", 80).is_err());
        assert!(parse_authority("example.com:+80", 80).is_err());
        assert!(parse_authority("[example.com]:80", 80).is_err());

        // Chunked response with trailers
        let raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nX-Test: yes\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\nX-Trail: end\r\n\r\n";
        let (status, hdrs, body, trailers) = parse_http1_response(raw).expect("parse chunked");
        assert_eq!(status, 200);
        assert_eq!(body, b"hello world");
        assert!(hdrs.iter().any(|(k, v)| k == "x-test" && v == b"yes"));
        assert_eq!(
            trailers.unwrap(),
            vec![("x-trail".to_owned(), b"end".to_vec())]
        );

        // Smuggling regressions: bare LF in value, signed chunk size, duplicate TE, missing/dup Host.
        assert!(
            parse_http1_request(b"GET / HTTP/1.1\r\nHost: a\r\nX-A: v\nInjected: 1\r\n\r\n")
                .is_err()
        );
        assert!(
            parse_http1_response(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n+5\r\nhello\r\n0\r\n\r\n"
            )
            .is_err()
        );
        assert!(
            parse_http1_request(
                b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
            )
            .is_err()
        );
        assert!(parse_http1_request(b"GET / HTTP/1.1\r\n\r\n").is_err());
        assert!(parse_http1_request(b"GET / HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n").is_err());

        // RFC 9112 §6.3: HEAD / 204 / 304 responses have empty bodies regardless of Content-Length
        // and serialize_http1_response omits Content-Length & body for 204 and strips hop-by-hop.
        let head_resp = crate::http::parse_http1_response_checked(
            b"HTTP/1.1 200 OK\r\nContent-Length: 9999\r\n\r\n",
            false,
            true,
        )
        .expect("HEAD response with Content-Length > 0");
        assert_eq!(head_resp.0, 200);
        assert!(head_resp.2.is_empty());
        let resp_204 = crate::http::parse_http1_response_checked(
            b"HTTP/1.1 204 No Content\r\n\r\n",
            false,
            false,
        )
        .expect("204 without close_notify");
        assert_eq!(resp_204.0, 204);
        assert!(resp_204.2.is_empty());
        let wire_204 = serialize_http1_response(
            204,
            &[
                ("upgrade".to_owned(), b"websocket".to_vec()),
                ("x-bad".to_owned(), b"a\nb".to_vec()),
                ("x-ok".to_owned(), b"1".to_vec()),
            ],
            b"ignored",
        );
        let wire_204_s = core::str::from_utf8(&wire_204).unwrap();
        assert!(!wire_204_s.contains("Content-Length:"));
        assert!(!wire_204_s.contains("upgrade"));
        assert!(!wire_204_s.contains("x-bad"));
        assert!(wire_204_s.contains("x-ok: 1\r\n"));
        assert!(wire_204_s.ends_with("\r\n\r\n"));

        // RFC 9110 §15.2: client skips interim 1xx (103 Early Hints, 100 Continue) before 200 OK.
        let interim_raw = b"HTTP/1.1 103 Early Hints\r\nLink: </app.js>; rel=preload\r\n\r\nHTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello";
        let (st_final, _, body_final, _) =
            parse_http1_response(interim_raw).expect("skip 1xx interim responses");
        assert_eq!(st_final, 200);
        assert_eq!(body_final, b"hello");

        // Status reason phrases and 304 Content-Length preservation (RFC 9110 §8.6).
        let wire_429 = serialize_http1_response(429, &[], b"slow down");
        assert!(wire_429.starts_with(b"HTTP/1.1 429 Too Many Requests\r\n"));
        let wire_418 = serialize_http1_response(418, &[], b"");
        assert!(wire_418.starts_with(b"HTTP/1.1 418 \r\n"));
        let wire_304 = serialize_http1_response(
            304,
            &[("content-length".to_owned(), b"10240".to_vec())],
            b"ignored",
        );
        let wire_304_s = core::str::from_utf8(&wire_304).unwrap();
        assert!(wire_304_s.contains("Content-Length: 10240\r\n"));
        assert!(wire_304_s.ends_with("\r\n\r\n"));
        let wire_304_nocl = serialize_http1_response(304, &[], b"ignored");
        assert!(
            !core::str::from_utf8(&wire_304_nocl)
                .unwrap()
                .contains("Content-Length:")
        );

        // Outgoing trailers serialize with Transfer-Encoding: chunked and round-trip cleanly.
        let wire_tr = crate::http::serialize_http1_response_with_trailers(
            200,
            &[("content-type".to_owned(), b"application/grpc".to_vec())],
            b"payload",
            Some(&[("grpc-status".to_owned(), b"0".to_vec())]),
        );
        let (st_tr, _, b_tr, tr_out) =
            parse_http1_response(&wire_tr).expect("roundtrip chunked trailers");
        assert_eq!(st_tr, 200);
        assert_eq!(b_tr, b"payload");
        assert_eq!(
            tr_out.expect("trailers"),
            vec![("grpc-status".to_owned(), b"0".to_vec())]
        );

        // Request parse + response serialize round-trip
        let req = parse_http1_request(
            b"POST /api?x=1 HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nContent-Length: 4\r\n\r\nping",
        )
        .expect("parse request");
        assert_eq!(req.method.as_str(), "POST");
        assert_eq!(req.path_with_query, "/api?x=1");
        assert_eq!(req.authority.as_deref(), Some("127.0.0.1:8080"));
        assert_eq!(req.body, b"ping");

        let wire = serialize_http1_response(201, &[("x-ok".to_owned(), b"1".to_vec())], b"done");
        let (s2, h2, b2, _) = parse_http1_response(&wire).expect("roundtrip response");
        assert_eq!(s2, 201);
        assert_eq!(b2, b"done");
        assert!(h2.iter().any(|(k, v)| k == "x-ok" && v == b"1"));

        // RFC 9112 smuggling & truncation rejections:
        // 1. Conflicting duplicate Content-Length
        assert!(
            parse_http1_request(
                b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 4\r\nContent-Length: 5\r\n\r\nhello"
            )
            .is_err()
        );
        // 2. Simultaneous Content-Length + Transfer-Encoding
        assert!(
            parse_http1_request(
                b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 4\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
            )
            .is_err()
        );
        // 3. Whitespace before colon
        assert!(parse_http1_request(b"GET / HTTP/1.1\r\nHost : a\r\n\r\n").is_err());
        // 4. Extra request-line tokens or invalid HTTP version
        assert!(parse_http1_request(b"GET / HTTP/1.1 extra\r\nHost: a\r\n\r\n").is_err());
        assert!(parse_http1_request(b"GET / HTTP/1.9\r\nHost: a\r\n\r\n").is_err());
        // 5. Truncated chunked body missing final CRLF
        assert!(
            parse_http1_response(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n"
            )
            .is_err()
        );
        // 6. Mismatched guest Content-Length header is overridden by exact body.len()
        let wire_cl = serialize_http1_response(
            200,
            &[("content-length".to_owned(), b"999".to_vec())],
            b"hi",
        );
        let (_, h_cl, b_cl, _) = parse_http1_response(&wire_cl).expect("parse sanitized CL");
        assert_eq!(b_cl, b"hi");
        assert!(h_cl.iter().any(|(k, v)| k == "content-length" && v == b"2"));
    }

    #[test]
    fn strip_interface_version_handles_versioned_and_unversioned() {
        assert_eq!(
            strip_interface_version("wasi:cli/stdout@0.2.3"),
            "wasi:cli/stdout"
        );
        assert_eq!(strip_interface_version("wasi:cli/run"), "wasi:cli/run");
    }

    #[test]
    fn scan_core_module_reads_imports_and_exports() {
        // Hand-assembled minimal core module:
        // import "wasi_snapshot_preview1" "proc_exit" (func (type 0))
        // export "_start" (func 1)
        let wasm: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
            0x01, 0x05, 0x01, 0x60, 0x01, 0x7f, 0x00, // type 0: (i32) -> ()
            0x02, 0x24, 0x01, // import section, 1 import
            22, b'w', b'a', b's', b'i', b'_', b's', b'n', b'a', b'p', b's', b'h', b'o', b't', b'_',
            b'p', b'r', b'e', b'v', b'i', b'e', b'w', b'1', // module
            9, b'p', b'r', b'o', b'c', b'_', b'e', b'x', b'i', b't', // name
            0x00, 0x00, // func type 0
            0x07, 0x0a, 0x01, 6, b'_', b's', b't', b'a', b'r', b't', 0x00, 0x01, // export
        ];
        let meta = scan_core_module(wasm).expect("scan");
        assert_eq!(meta.imports.len(), 1);
        assert_eq!(meta.imports[0].module, "wasi_snapshot_preview1");
        assert_eq!(meta.imports[0].name, "proc_exit");
        assert_eq!(meta.exports.len(), 1);
        assert_eq!(meta.exports[0].name, "_start");
    }

    #[test]
    fn async_state_waitable_sets_backpressure_streams_futures_and_error_contexts() {
        use crate::async_abi::{
            AsyncState, BLOCKED, EVENT_FUTURE_READ, EVENT_STREAM_READ, GuestIoBuf,
            RETURN_COMPLETED, RETURN_DROPPED, pack_stream_result,
        };
        use crate::plan::StringEncoding;

        let mut st = AsyncState::new();

        // 1. Error-context creation, lookup, drop, and double-drop rejection.
        let ec = st.error_context_new("boom".to_owned()).unwrap();
        assert_eq!(st.error_context_message(ec).unwrap(), "boom");
        st.error_context_drop(ec).unwrap();
        assert!(st.error_context_drop(ec).is_err());

        // 2. Backpressure inc/dec + underflow rejection.
        st.backpressure_inc(0).unwrap();
        st.backpressure_dec(0).unwrap();
        assert!(st.backpressure_dec(0).is_err());

        // 3. Unit stream rendezvous + drop wakeup + moving stashed event into a WaitableSet.
        let (sr, sw) = st.stream_new(None).unwrap();
        let ws1 = st.waitable_set_new().unwrap();
        let ws2 = st.waitable_set_new().unwrap();
        st.waitable_join(sr, ws1).unwrap();
        let dummy_buf = GuestIoBuf {
            mem_id: None,
            realloc_slot: None,
            encoding: StringEncoding::Utf8,
            ptr: 0,
            len: 5,
        };
        let mut res_tbl = ResourceTable::default();
        assert_eq!(
            st.stream_read(sr, dummy_buf, &mut res_tbl).unwrap(),
            BLOCKED
        );
        // Dropping writable end wakes reader with RETURN_DROPPED in ws1.
        st.stream_drop_writable(sw, &mut res_tbl).unwrap();
        // Moving `sr` from ws1 -> ws2 migrates its queued event to ws2!
        st.waitable_join(sr, ws2).unwrap();
        assert!(st.pop_waitable_set_event(ws1).unwrap().is_none());
        let ev = st
            .pop_waitable_set_event(ws2)
            .unwrap()
            .expect("migrated event");
        assert_eq!(ev.code, EVENT_STREAM_READ);
        assert_eq!(ev.handle, sr);
        assert_eq!(ev.payload, pack_stream_result(RETURN_DROPPED, 0));
        // Dropping ws2 while `sr` is still joined fails; after drop_readable it succeeds.
        assert!(st.waitable_set_drop(ws2).is_err());
        st.stream_drop_readable(sr).unwrap();
        st.waitable_set_drop(ws1).unwrap();
        st.waitable_set_drop(ws2).unwrap();

        // 4. Unit future rendezvous.
        let (fr, fw) = st.future_new(None).unwrap();
        let ws3 = st.waitable_set_new().unwrap();
        st.waitable_join(fr, ws3).unwrap();
        assert_eq!(st.future_read(fr, dummy_buf).unwrap(), BLOCKED);
        assert_eq!(st.future_write(fw, dummy_buf).unwrap(), RETURN_COMPLETED);
        let fev = st
            .pop_waitable_set_event(ws3)
            .unwrap()
            .expect("future event");
        assert_eq!(fev.code, EVENT_FUTURE_READ);
        assert_eq!(fev.handle, fr);
        assert_eq!(fev.payload, RETURN_COMPLETED);
        st.future_drop_readable(fr).unwrap();
        st.future_drop_writable(fw).unwrap();
        st.waitable_set_drop(ws3).unwrap();

        // 5. Finding #7: cancel-read on a waitable-set-joined stream/future whose
        //    completion is already queued on `ws.ready` returns the completed
        //    payload and removes the stale event from `ws`.
        let (sr4, sw4) = st.stream_new(None).unwrap();
        let ws4 = st.waitable_set_new().unwrap();
        st.waitable_join(sr4, ws4).unwrap();
        assert_eq!(
            st.stream_read(sr4, dummy_buf, &mut res_tbl).unwrap(),
            BLOCKED
        );
        // Writer completes 5 unit items -> queues EVENT_STREAM_READ(COMPLETED, 5) on ws4.
        assert_eq!(
            st.stream_write(sw4, dummy_buf).unwrap(),
            pack_stream_result(RETURN_COMPLETED, 5)
        );
        // Guest calls stream.cancel-read before waitable-set.wait -> must get COMPLETED(5),
        // NOT CANCELLED(0), and ws4 must have no stale event left behind!
        assert_eq!(
            st.stream_cancel_read(sr4).unwrap(),
            pack_stream_result(RETURN_COMPLETED, 5)
        );
        assert!(st.pop_waitable_set_event(ws4).unwrap().is_none());
        st.stream_drop_readable(sr4).unwrap();
        st.stream_drop_writable(sw4, &mut res_tbl).unwrap();
        st.waitable_set_drop(ws4).unwrap();

        let (fr4, fw4) = st.future_new(None).unwrap();
        let ws5 = st.waitable_set_new().unwrap();
        st.waitable_join(fr4, ws5).unwrap();
        assert_eq!(st.future_read(fr4, dummy_buf).unwrap(), BLOCKED);
        assert_eq!(st.future_write(fw4, dummy_buf).unwrap(), RETURN_COMPLETED);
        assert_eq!(st.future_cancel_read(fr4).unwrap(), RETURN_COMPLETED);
        assert!(st.pop_waitable_set_event(ws5).unwrap().is_none());
        st.future_drop_readable(fr4).unwrap();
        st.future_drop_writable(fw4).unwrap();
        st.waitable_set_drop(ws5).unwrap();
    }
}
