//! Single source of truth for cross-crate binary contracts in `sho`:
//!
//! - [`ring`]: `sho.ring_enter` opcodes, flags, status codes, and wire structs.
//! - [`broker`]: `HostServiceBroker` `OP_IPC_CALL` service opcodes and event tags.
//! - [`shcp`]: `SHCP` v3 Component Model execution-plan binary tags.
//! - [`dom`]: shared `shomado-dom` handle, error, kind, namespace, and key enums.
//! - [`session`]: framed `eval_ipc` session protocol and guest hook export names.

#![no_std]

pub mod broker;
pub mod dom;
pub mod ring;
pub mod session;
pub mod shcp;

#[cfg(test)]
mod tests {
    use super::{broker, dom, ring, session, shcp};

    fn assert_unique<T: Copy + Eq + core::fmt::Debug>(label: &str, items: &[T]) {
        for i in 0..items.len() {
            for j in (i + 1)..items.len() {
                assert_ne!(
                    items[i], items[j],
                    "duplicate {label} discriminant at indices {i} and {j}: {:?}",
                    items[i]
                );
            }
        }
    }

    #[test]
    fn all_ring_opcodes_status_and_wasm_ctl_are_unique() {
        assert_unique(
            "ring opcode",
            &[
                ring::OP_LOG,
                ring::OP_IPC_SEND,
                ring::OP_IPC_RECV,
                ring::OP_TIMEOUT,
                ring::OP_CANCEL,
                ring::OP_MODULE_COMPILE,
                ring::OP_MODULE_INSTANTIATE,
                ring::OP_MODULE_UNLOAD,
                ring::OP_CLOCK_NOW,
                ring::OP_MODULE_CALL,
                ring::OP_WASM_CTL,
                ring::OP_RANDOM_BYTES,
                ring::OP_IO_CLOSE,
                ring::OP_FS_OPENAT,
                ring::OP_FS_READ,
                ring::OP_FS_WRITE,
                ring::OP_FS_STAT,
                ring::OP_FS_READDIR,
                ring::OP_FS_MKDIR,
                ring::OP_FS_RENAME,
                ring::OP_FS_UNLINK,
                ring::OP_FS_FSYNC,
                ring::OP_NET_SOCKET,
                ring::OP_NET_BIND,
                ring::OP_NET_LISTEN,
                ring::OP_NET_ACCEPT,
                ring::OP_NET_CONNECT,
                ring::OP_NET_SEND,
                ring::OP_NET_RECV,
                ring::OP_NET_SHUTDOWN,
                ring::OP_NET_SOCKOPT,
                ring::OP_DNS_RESOLVE,
                ring::OP_PROC_INFO,
                ring::OP_PROC_SPAWN,
                ring::OP_PROC_WAIT,
                ring::OP_PROC_KILL,
                ring::OP_IPC_CALL,
                ring::OP_IO_POLL,
                ring::OP_FS_TRUNCATE,
                ring::OP_FS_UTIMENS,
                ring::OP_FS_LINK,
                ring::OP_FS_SYMLINK,
                ring::OP_FS_READLINK,
                ring::OP_FS_CHMOD,
            ],
        );
        assert_unique(
            "ring status",
            &[
                ring::RING_MORE,
                ring::RING_OK,
                ring::RING_EPERM,
                ring::RING_ECLOSED,
                ring::RING_EFAULT,
                ring::RING_ELIMIT,
                ring::RING_EBUFFER_TOO_SMALL,
                ring::RING_EINVAL,
                ring::RING_ECANCELED,
                ring::RING_ENOENT,
                ring::RING_ETRAP,
                ring::RING_EIO,
            ],
        );
        assert_unique(
            "wasm_ctl sub-op",
            &[
                ring::WASM_CTL_MEM_NEW,
                ring::WASM_CTL_MEM_GROW,
                ring::WASM_CTL_MEM_READ,
                ring::WASM_CTL_MEM_WRITE,
                ring::WASM_CTL_MEM_SIZE,
                ring::WASM_CTL_TABLE_NEW,
                ring::WASM_CTL_TABLE_GET,
                ring::WASM_CTL_TABLE_SET,
                ring::WASM_CTL_TABLE_GROW,
                ring::WASM_CTL_TABLE_SIZE,
                ring::WASM_CTL_GLOBAL_NEW,
                ring::WASM_CTL_GLOBAL_GET,
                ring::WASM_CTL_GLOBAL_SET,
                ring::WASM_CTL_FUNC_SIG,
                ring::WASM_CTL_EXTERNREF_LIVE_IDS,
                ring::WASM_CTL_INSTANTIATE,
                ring::WASM_CTL_RES_FREE,
                ring::WASM_CTL_OPTIMIZE_MODULE,
                ring::WASM_CTL_LOAD_PRECOMPILED,
                ring::WASM_CTL_OPTIMIZE_MODULE_ASYNC,
                ring::WASM_CTL_FIBER_SPAWN,
                ring::WASM_CTL_FIBER_RESUME,
                ring::WASM_CTL_FIBER_YIELD,
                ring::WASM_CTL_FIBER_DROP,
            ],
        );
    }

    #[test]
    fn all_broker_shcp_and_dom_tags_are_unique_and_roundtrip() {
        assert_unique(
            "broker svc opcode",
            &[
                broker::SVC_ZLIB_OP,
                broker::SVC_CRYPTO_HASH,
                broker::SVC_CRYPTO_HMAC,
                broker::SVC_CRYPTO_PBKDF2,
                broker::SVC_CRYPTO_HKDF,
                broker::SVC_CRYPTO_SCRYPT,
                broker::SVC_CRYPTO_CIPHER,
                broker::SVC_CRYPTO_KEYGEN,
                broker::SVC_CRYPTO_SIGN,
                broker::SVC_CRYPTO_VERIFY,
                broker::SVC_CRYPTO_DH,
                broker::SVC_ZLIB_OPEN,
                broker::SVC_ZLIB_FEED,
                broker::SVC_ZLIB_CLOSE,
                broker::SVC_TLS_CLIENT_NEW,
                broker::SVC_TLS_SERVER_NEW,
                broker::SVC_TLS_FEED,
                broker::SVC_TLS_CLOSE,
                broker::SVC_WORKER_SPAWN,
                broker::SVC_WORKER_POST,
                broker::SVC_WORKER_TERMINATE,
                broker::SVC_OS_INFO,
                broker::SVC_CHDIR,
                broker::SVC_REALPATH,
                broker::SVC_TTY_INFO,
                broker::SVC_TTY_SET_RAW,
                broker::SVC_NET_IF_RESOLVE,
                broker::SVC_TTY_WATCH_RESIZE,
                broker::SVC_BROWSER_FETCH,
                broker::SVC_BROWSER_COOKIE,
                broker::SVC_BROWSER_STORAGE,
                broker::SVC_BROWSER_CONSOLE,
                broker::SVC_BROWSER_NAVIGATE,
                broker::SVC_BROWSER_FONT,
                broker::SVC_BROWSER_IMAGE,
                broker::SVC_BROWSER_PAINT,
            ],
        );
        assert_unique(
            "broker async event tag",
            &[
                broker::EVT_WORKER_MSG,
                broker::EVT_WORKER_EXIT,
                broker::EVT_WORKER_ERR,
                broker::EVT_TTY_RESIZE,
            ],
        );
        assert_unique(
            "shcp item tag",
            &[
                shcp::ITEM_CORE_MODULE,
                shcp::ITEM_CORE_INSTANCE,
                shcp::ITEM_CORE_TYPE,
                shcp::ITEM_NESTED_COMPONENT,
                shcp::ITEM_INSTANCE,
                shcp::ITEM_ALIAS,
                shcp::ITEM_TYPE,
                shcp::ITEM_CANON,
                shcp::ITEM_START,
                shcp::ITEM_IMPORT,
                shcp::ITEM_EXPORT,
            ],
        );
        assert_unique(
            "shcp canon tag",
            &[
                shcp::CANON_LIFT,
                shcp::CANON_LOWER,
                shcp::CANON_RESOURCE_NEW,
                shcp::CANON_RESOURCE_DROP,
                shcp::CANON_RESOURCE_REP,
                shcp::CANON_TASK_CANCEL,
                shcp::CANON_SUBTASK_CANCEL,
                shcp::CANON_TASK_RETURN,
                shcp::CANON_CONTEXT_GET,
                shcp::CANON_CONTEXT_SET,
                shcp::CANON_THREAD_YIELD,
                shcp::CANON_SUBTASK_DROP,
                shcp::CANON_STREAM_NEW,
                shcp::CANON_STREAM_READ,
                shcp::CANON_STREAM_WRITE,
                shcp::CANON_STREAM_CANCEL_READ,
                shcp::CANON_STREAM_CANCEL_WRITE,
                shcp::CANON_STREAM_DROP_READABLE,
                shcp::CANON_STREAM_DROP_WRITABLE,
                shcp::CANON_FUTURE_NEW,
                shcp::CANON_FUTURE_READ,
                shcp::CANON_FUTURE_WRITE,
                shcp::CANON_FUTURE_CANCEL_READ,
                shcp::CANON_FUTURE_CANCEL_WRITE,
                shcp::CANON_FUTURE_DROP_READABLE,
                shcp::CANON_FUTURE_DROP_WRITABLE,
                shcp::CANON_ERROR_CONTEXT_NEW,
                shcp::CANON_ERROR_CONTEXT_DEBUG_MESSAGE,
                shcp::CANON_ERROR_CONTEXT_DROP,
                shcp::CANON_WAITABLE_SET_NEW,
                shcp::CANON_WAITABLE_SET_WAIT,
                shcp::CANON_WAITABLE_SET_POLL,
                shcp::CANON_WAITABLE_SET_DROP,
                shcp::CANON_WAITABLE_JOIN,
                shcp::CANON_BACKPRESSURE_INC,
                shcp::CANON_BACKPRESSURE_DEC,
            ],
        );
        for raw in 0..=15 {
            assert_eq!(dom::GetKey::from_i32(raw).map(|k| k as i32), Some(raw));
        }
        for raw in [-1i64, -2, -3, -4, -5] {
            assert_eq!(dom::DomError::from_i64(raw) as i64, raw);
        }
        assert_unique(
            "session req tag",
            &[
                session::REQ_LAZY_FORCE,
                session::REQ_LAZY_DISABLE,
                session::REQ_RESET,
                session::REQ_RESET_TEST262,
                session::REQ_TEST262_HOST,
                session::REQ_NODE_HOST,
                session::REQ_SET_BASE,
                session::REQ_REGISTER_MODULE,
                session::REQ_RUN_MODULE,
                session::REQ_EVAL_SCRIPT,
                session::REQ_CHECK_SYNTAX,
                session::REQ_BROWSER_HOST,
            ],
        );
        assert_unique(
            "session reply tag",
            &[
                session::REPLY_VALUE,
                session::REPLY_ERROR,
                session::REPLY_EXIT,
            ],
        );
        // Framed EvalScript starting with NUL + control tag decodes as script, not control frame.
        let mut eval_raw = [0u8; 8];
        eval_raw[..2].copy_from_slice(&session::frame_header(session::REQ_EVAL_SCRIPT));
        eval_raw[2..8].copy_from_slice(b"\0\x01junk");
        assert_eq!(
            session::decode_req(&eval_raw),
            Ok(session::SessionReq::EvalScript("\0\x01junk"))
        );
        // Framed CheckSyntax roundtrips module flag, path, and source.
        let mut chk = [0u8; 31];
        chk[..2].copy_from_slice(&session::frame_header(session::REQ_CHECK_SYNTAX));
        chk[2] = 1;
        chk[3..7].copy_from_slice(&(4u32).to_le_bytes());
        chk[7..31].copy_from_slice(b"a.tsconst x: number = 1;");
        assert_eq!(
            session::decode_req(&chk),
            Ok(session::SessionReq::CheckSyntax {
                is_module: true,
                path: "a.ts",
                source: "const x: number = 1;",
            })
        );
        // Framed value starting with `"Error: "` decodes unambiguously as `Value`.
        let mut raw = [0u8; 16];
        raw[..2].copy_from_slice(&session::frame_header(session::REPLY_VALUE));
        raw[2..14].copy_from_slice(b"Error: hello");
        assert_eq!(
            session::decode_reply(&raw[..14]),
            Some(session::SessionReply::Value("Error: hello"))
        );
        // Framed exit preserves negative/positive exit codes and body.
        let mut exit_raw = [0u8; 10];
        exit_raw[..6].copy_from_slice(&session::exit_reply_header(42));
        exit_raw[6..10].copy_from_slice(b"done");
        assert_eq!(
            session::decode_reply(&exit_raw),
            Some(session::SessionReply::Exit {
                code: 42,
                body: "done",
            })
        );
    }
}
