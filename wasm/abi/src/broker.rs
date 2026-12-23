//! `HostServiceBroker` `OP_IPC_CALL` service opcodes and async worker event tags.
//!
//! Shared across `shojs`, `shomado-js`, and `shomado-wasi`.

// Service request opcodes (`u16` little-endian header).
pub const SVC_ZLIB_OP: u16 = 1;
pub const SVC_CRYPTO_HASH: u16 = 2;
pub const SVC_CRYPTO_HMAC: u16 = 3;
pub const SVC_CRYPTO_PBKDF2: u16 = 4;
pub const SVC_CRYPTO_HKDF: u16 = 5;
pub const SVC_CRYPTO_SCRYPT: u16 = 6;
pub const SVC_CRYPTO_CIPHER: u16 = 7;
pub const SVC_CRYPTO_KEYGEN: u16 = 8;
pub const SVC_CRYPTO_SIGN: u16 = 9;
pub const SVC_CRYPTO_VERIFY: u16 = 10;
pub const SVC_CRYPTO_DH: u16 = 11;
pub const SVC_ZLIB_OPEN: u16 = 12;
pub const SVC_ZLIB_FEED: u16 = 13;
pub const SVC_ZLIB_CLOSE: u16 = 14;
pub const SVC_TLS_CLIENT_NEW: u16 = 20;
pub const SVC_TLS_SERVER_NEW: u16 = 21;
pub const SVC_TLS_FEED: u16 = 22;
pub const SVC_TLS_CLOSE: u16 = 23;
pub const SVC_WORKER_SPAWN: u16 = 30;
pub const SVC_WORKER_POST: u16 = 31;
pub const SVC_WORKER_TERMINATE: u16 = 32;
pub const SVC_OS_INFO: u16 = 40;
pub const SVC_CHDIR: u16 = 41;
pub const SVC_REALPATH: u16 = 42;
pub const SVC_TTY_INFO: u16 = 43;
pub const SVC_TTY_SET_RAW: u16 = 44;
pub const SVC_NET_IF_RESOLVE: u16 = 45;
pub const SVC_TTY_WATCH_RESIZE: u16 = 46;
pub const SVC_BROWSER_FETCH: u16 = 50;
pub const SVC_BROWSER_COOKIE: u16 = 51;
pub const SVC_BROWSER_STORAGE: u16 = 52;
pub const SVC_BROWSER_CONSOLE: u16 = 53;
pub const SVC_BROWSER_NAVIGATE: u16 = 54;
pub const SVC_BROWSER_FONT: u16 = 55;
pub const SVC_BROWSER_IMAGE: u16 = 56;
pub const SVC_BROWSER_PAINT: u16 = 57;

// Async event tags emitted on the parent domain's `evt_tx` channel.
pub const EVT_WORKER_MSG: u8 = 1;
pub const EVT_WORKER_EXIT: u8 = 2;
pub const EVT_WORKER_ERR: u8 = 3;
pub const EVT_TTY_RESIZE: u8 = 4;
