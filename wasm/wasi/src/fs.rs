//! WASI 0.2 `wasi:filesystem/types` and `wasi:filesystem/preopens` host
//! interfaces layered directly over `shoken`'s capability-gated `OP_FS_*` ops.

use std::collections::VecDeque;

use crate::canon::read_cabi_string;
use crate::component::{ComponentRuntime, DispatchStep};
use crate::host::{
    CoreVal, FS_FSYNC_DATA, FS_LINK_FOLLOW, FS_OPEN_CREATE, FS_OPEN_DIRECTORY, FS_OPEN_EXCL,
    FS_OPEN_NOFOLLOW, FS_OPEN_READ, FS_OPEN_TRUNC, FS_OPEN_WRITE, FS_STAT_NOFOLLOW, FS_UNLINK_DIR,
    FS_UTIME_NOW, FS_UTIME_OMIT, GuestCqe, GuestSqe, MAX_IO_CHUNK_BYTES, OP_FS_FSYNC, OP_FS_LINK,
    OP_FS_MKDIR, OP_FS_OPENAT, OP_FS_READ, OP_FS_READDIR, OP_FS_READLINK, OP_FS_RENAME, OP_FS_STAT,
    OP_FS_SYMLINK, OP_FS_TRUNCATE, OP_FS_UNLINK, OP_FS_UTIMENS, OP_FS_WRITE, OP_IO_CLOSE,
    RING_EBUFFER_TOO_SMALL, RING_EFAULT, RING_EINVAL, RING_EIO, RING_ELIMIT, RING_ENOENT,
    RING_EPERM, guest_mem_read, ring_submit_one,
};
use crate::host_abi::{HostInterface, req_u32, req_u64};
use crate::plan::StringEncoding;
use crate::resources::{HostResource, InputStreamKind, OutputStreamKind};
use crate::wasi_core::write_retptr;

// `wasi:filesystem/types::error-code` discriminants (WASI 0.2.x).
pub const FS_ERR_ACCESS: u8 = 0;
pub const FS_ERR_WOULD_BLOCK: u8 = 1;
pub const FS_ERR_ALREADY: u8 = 2;
pub const FS_ERR_BAD_DESCRIPTOR: u8 = 3;
pub const FS_ERR_BUSY: u8 = 4;
pub const FS_ERR_DEAD_LOCK: u8 = 5;
pub const FS_ERR_QUOTA: u8 = 6;
pub const FS_ERR_EXIST: u8 = 7;
pub const FS_ERR_FILE_TOO_LARGE: u8 = 8;
pub const FS_ERR_ILLEGAL_BYTE_SEQ: u8 = 9;
pub const FS_ERR_IN_PROGRESS: u8 = 10;
pub const FS_ERR_INTERRUPTED: u8 = 11;
pub const FS_ERR_INVALID: u8 = 12;
pub const FS_ERR_IO: u8 = 13;
pub const FS_ERR_IS_DIRECTORY: u8 = 14;
pub const FS_ERR_LOOP: u8 = 15;
pub const FS_ERR_TOO_MANY_LINKS: u8 = 16;
pub const FS_ERR_MESSAGE_SIZE: u8 = 17;
pub const FS_ERR_NAME_TOO_LONG: u8 = 18;
pub const FS_ERR_NO_DEVICE: u8 = 19;
pub const FS_ERR_NO_ENTRY: u8 = 20;
pub const FS_ERR_NO_LOCK: u8 = 21;
pub const FS_ERR_INSUFFICIENT_MEMORY: u8 = 22;
pub const FS_ERR_INSUFFICIENT_SPACE: u8 = 23;
pub const FS_ERR_NOT_DIRECTORY: u8 = 24;
pub const FS_ERR_NOT_EMPTY: u8 = 25;
pub const FS_ERR_NOT_RECOVERABLE: u8 = 26;
pub const FS_ERR_UNSUPPORTED: u8 = 27;
pub const FS_ERR_NO_TTY: u8 = 28;
pub const FS_ERR_NO_SUCH_DEVICE: u8 = 29;
pub const FS_ERR_OVERFLOW: u8 = 30;
pub const FS_ERR_NOT_PERMITTED: u8 = 31;
pub const FS_ERR_PIPE: u8 = 32;
pub const FS_ERR_READ_ONLY: u8 = 33;
pub const FS_ERR_INVALID_SEEK: u8 = 34;
pub const FS_ERR_TEXT_FILE_BUSY: u8 = 35;
pub const FS_ERR_CROSS_DEVICE: u8 = 36;

// `wasi:filesystem/types::descriptor-type` discriminants.
const DTYPE_UNKNOWN: u8 = 0;
const DTYPE_BLOCK_DEVICE: u8 = 1;
const DTYPE_CHARACTER_DEVICE: u8 = 2;
const DTYPE_DIRECTORY: u8 = 3;
const DTYPE_FIFO: u8 = 4;
const DTYPE_SYMBOLIC_LINK: u8 = 5;
const DTYPE_REGULAR_FILE: u8 = 6;
const DTYPE_SOCKET: u8 = 7;

// `wasi:filesystem/types::descriptor-flags` bits.
pub const DFLAG_READ: u8 = 1 << 0;
pub const DFLAG_WRITE: u8 = 1 << 1;
pub const DFLAG_MUTATE_DIRECTORY: u8 = 1 << 5;

// `wasi:filesystem/types::path-flags` bits.
const PFLAG_SYMLINK_FOLLOW: u8 = 1 << 0;

// `wasi:filesystem/types::open-flags` bits.
const OFLAG_CREATE: u8 = 1 << 0;
const OFLAG_DIRECTORY: u8 = 1 << 1;
const OFLAG_EXCLUSIVE: u8 = 1 << 2;
const OFLAG_TRUNCATE: u8 = 1 << 3;

const MAX_PATH_BYTES: usize = 4_096;

pub fn linux_errno_to_fs_error(errno: u32) -> u8 {
    match errno {
        1 => FS_ERR_NOT_PERMITTED,        // EPERM
        2 => FS_ERR_NO_ENTRY,             // ENOENT
        4 => FS_ERR_INTERRUPTED,          // EINTR
        5 => FS_ERR_IO,                   // EIO
        6 => FS_ERR_NO_SUCH_DEVICE,       // ENXIO
        9 => FS_ERR_BAD_DESCRIPTOR,       // EBADF
        11 => FS_ERR_WOULD_BLOCK,         // EAGAIN
        12 => FS_ERR_INSUFFICIENT_MEMORY, // ENOMEM
        13 => FS_ERR_ACCESS,              // EACCES
        16 => FS_ERR_BUSY,                // EBUSY
        17 => FS_ERR_EXIST,               // EEXIST
        18 => FS_ERR_CROSS_DEVICE,        // EXDEV
        19 => FS_ERR_NO_DEVICE,           // ENODEV
        20 => FS_ERR_NOT_DIRECTORY,       // ENOTDIR
        21 => FS_ERR_IS_DIRECTORY,        // EISDIR
        22 => FS_ERR_INVALID,             // EINVAL
        25 => FS_ERR_NO_TTY,              // ENOTTY
        26 => FS_ERR_TEXT_FILE_BUSY,      // ETXTBSY
        27 => FS_ERR_FILE_TOO_LARGE,      // EFBIG
        28 => FS_ERR_INSUFFICIENT_SPACE,  // ENOSPC
        29 => FS_ERR_INVALID_SEEK,        // ESPIPE
        30 => FS_ERR_READ_ONLY,           // EROFS
        31 => FS_ERR_TOO_MANY_LINKS,      // EMLINK
        32 => FS_ERR_PIPE,                // EPIPE
        35 => FS_ERR_DEAD_LOCK,           // EDEADLK
        36 => FS_ERR_NAME_TOO_LONG,       // ENAMETOOLONG
        37 => FS_ERR_NO_LOCK,             // ENOLCK
        38 | 95 => FS_ERR_UNSUPPORTED,    // ENOSYS / EOPNOTSUPP
        39 => FS_ERR_NOT_EMPTY,           // ENOTEMPTY
        40 => FS_ERR_LOOP,                // ELOOP
        75 => FS_ERR_OVERFLOW,            // EOVERFLOW
        84 => FS_ERR_ILLEGAL_BYTE_SEQ,    // EILSEQ
        90 => FS_ERR_MESSAGE_SIZE,        // EMSGSIZE
        114 => FS_ERR_ALREADY,            // EALREADY
        115 => FS_ERR_IN_PROGRESS,        // EINPROGRESS
        122 => FS_ERR_QUOTA,              // EDQUOT
        131 => FS_ERR_NOT_RECOVERABLE,    // ENOTRECOVERABLE
        _ => FS_ERR_IO,
    }
}

pub fn cqe_to_fs_error(cqe: GuestCqe) -> u8 {
    match cqe.status {
        RING_EPERM => FS_ERR_NOT_PERMITTED,
        RING_ENOENT => FS_ERR_NO_ENTRY,
        RING_EINVAL | RING_EFAULT => FS_ERR_INVALID,
        RING_ELIMIT | RING_EBUFFER_TOO_SMALL => FS_ERR_INSUFFICIENT_MEMORY,
        RING_EIO => linux_errno_to_fs_error(cqe.aux),
        _ => FS_ERR_IO,
    }
}

pub fn mode_to_descriptor_type(mode: u32) -> u8 {
    match mode & 0o170000 {
        0o010000 => DTYPE_FIFO,
        0o020000 => DTYPE_CHARACTER_DEVICE,
        0o040000 => DTYPE_DIRECTORY,
        0o060000 => DTYPE_BLOCK_DEVICE,
        0o100000 => DTYPE_REGULAR_FILE,
        0o120000 => DTYPE_SYMBOLIC_LINK,
        0o140000 => DTYPE_SOCKET,
        _ => DTYPE_UNKNOWN,
    }
}

fn dtype_byte_to_descriptor_type(d_type: u8) -> u8 {
    match d_type {
        1 => DTYPE_FIFO,
        2 => DTYPE_CHARACTER_DEVICE,
        4 => DTYPE_DIRECTORY,
        6 => DTYPE_BLOCK_DEVICE,
        8 => DTYPE_REGULAR_FILE,
        10 => DTYPE_SYMBOLIC_LINK,
        12 => DTYPE_SOCKET,
        _ => DTYPE_UNKNOWN,
    }
}

/// Closes a dropped `Descriptor` resource's kernel handle if it owns it.
pub fn close_dropped_descriptor(res: &HostResource) {
    if let HostResource::Descriptor {
        cap_handle,
        owns_cap: true,
        ..
    } = *res
    {
        let _ = ring_submit_one(GuestSqe {
            opcode: OP_IO_CLOSE,
            handle: cap_handle,
            ..GuestSqe::default()
        });
    }
}

pub fn dispatch_wasi_filesystem(
    rt: &mut ComponentRuntime,
    iface: HostInterface,
    name: &str,
    mem_id: Option<u32>,
    realloc: Option<u32>,
    encoding: StringEncoding,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    match (iface, name) {
        (HostInterface::FilesystemPreopens, "get-directories") => {
            let m = mem_id.ok_or_else(|| "missing memory for get-directories".to_owned())?;
            let retptr = req_u32(args, 0)?;
            let mut items = Vec::with_capacity(rt.preopens.len());
            let specs = rt.preopens.clone();
            for spec in specs {
                let flags = if spec.readonly {
                    DFLAG_READ
                } else {
                    DFLAG_READ | DFLAG_WRITE | DFLAG_MUTATE_DIRECTORY
                };
                let h = rt.resources.insert(HostResource::Descriptor {
                    cap_handle: spec.cap_handle,
                    flags,
                    is_dir: true,
                    owns_cap: false,
                })?;
                items.push((h, spec.guest_path));
            }
            let vals: Vec<crate::canon::CanonVal> = items
                .into_iter()
                .map(|(h, p)| {
                    crate::canon::CanonVal::Tuple(vec![
                        crate::canon::CanonVal::U32(h),
                        crate::canon::CanonVal::String(p),
                    ])
                })
                .collect();
            let ty = crate::canon::ty_list(crate::canon::ResolvedType::Tuple(vec![
                crate::canon::ResolvedType::Prim(crate::plan::PlanPrim::U32),
                crate::canon::ty_string(),
            ]));
            Ok(DispatchStep::lower_canon(
                m,
                realloc,
                encoding,
                retptr,
                ty,
                crate::canon::CanonVal::List(vals),
            ))
        }
        (HostInterface::FilesystemTypes, _) => {
            dispatch_fs_types(rt, name, mem_id, realloc, encoding, args)
        }
        _ => Err(format!(
            "unsupported WASI filesystem interface `{iface:?}::{name}`"
        )),
    }
}

fn dispatch_fs_types(
    rt: &mut ComponentRuntime,
    name: &str,
    mem_id: Option<u32>,
    realloc: Option<u32>,
    encoding: StringEncoding,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    match name {
        "filesystem-error-code" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let code = match rt.resources.get(h) {
                Some(HostResource::IoError { fs_errno, .. }) => *fs_errno,
                _ => return Err(format!("invalid io-error handle {h}")),
            };
            let ret = match code {
                Some(c) => [1u8, c],
                None => [0u8, 0u8],
            };
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[resource-drop]descriptor" => {
            let h = req_u32(args, 0)?;
            if let Some(res) = rt
                .resources
                .drop_resource_matching(h, |r| matches!(r, HostResource::Descriptor { .. }))?
            {
                close_dropped_descriptor(&res);
            }
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[resource-drop]directory-entry-stream" => {
            let h = req_u32(args, 0)?;
            let _ = rt.resources.drop_resource_matching(h, |r| {
                matches!(r, HostResource::DirectoryEntryStream { .. })
            })?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]descriptor.read-via-stream" => {
            let h = req_u32(args, 0)?;
            let offset = req_u64(args, 1)?;
            let retptr = req_u32(args, 2)?;
            let (cap_handle, flags, is_dir) = get_descriptor(rt, h)?;
            if is_dir || (flags & DFLAG_READ) == 0 {
                return write_res_err_u32(
                    mem_id,
                    retptr,
                    if is_dir {
                        FS_ERR_IS_DIRECTORY
                    } else {
                        FS_ERR_BAD_DESCRIPTOR
                    },
                );
            }
            if offset > i64::MAX as u64 {
                return write_res_err_u32(mem_id, retptr, FS_ERR_INVALID);
            }
            let sh = rt.resources.insert(HostResource::InputStream {
                kind: InputStreamKind::Fd {
                    cap_handle,
                    file_offset: Some(offset),
                },
                closed: false,
            })?;
            write_res_ok_u32(mem_id, retptr, sh)
        }
        "[method]descriptor.write-via-stream" => {
            let h = req_u32(args, 0)?;
            let offset = req_u64(args, 1)?;
            let retptr = req_u32(args, 2)?;
            let (cap_handle, flags, is_dir) = get_descriptor(rt, h)?;
            if is_dir || (flags & DFLAG_WRITE) == 0 {
                return write_res_err_u32(
                    mem_id,
                    retptr,
                    if is_dir {
                        FS_ERR_IS_DIRECTORY
                    } else {
                        FS_ERR_BAD_DESCRIPTOR
                    },
                );
            }
            if offset > i64::MAX as u64 {
                return write_res_err_u32(mem_id, retptr, FS_ERR_INVALID);
            }
            let sh = rt.resources.insert(HostResource::OutputStream {
                kind: OutputStreamKind::Fd {
                    cap_handle,
                    file_offset: Some(offset),
                    append: false,
                },
                closed: false,
            })?;
            write_res_ok_u32(mem_id, retptr, sh)
        }
        "[method]descriptor.append-via-stream" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, flags, is_dir) = get_descriptor(rt, h)?;
            if is_dir || (flags & DFLAG_WRITE) == 0 {
                return write_res_err_u32(
                    mem_id,
                    retptr,
                    if is_dir {
                        FS_ERR_IS_DIRECTORY
                    } else {
                        FS_ERR_BAD_DESCRIPTOR
                    },
                );
            }
            let sh = rt.resources.insert(HostResource::OutputStream {
                kind: OutputStreamKind::Fd {
                    cap_handle,
                    file_offset: None,
                    append: true,
                },
                closed: false,
            })?;
            write_res_ok_u32(mem_id, retptr, sh)
        }
        "[method]descriptor.advise" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 4)?;
            let _ = get_descriptor(rt, h)?;
            write_res_unit(mem_id, retptr, Ok(()))
        }
        "[method]descriptor.sync-data" | "[method]descriptor.sync" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, _, _) = get_descriptor(rt, h)?;
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_FSYNC,
                flags: if name == "[method]descriptor.sync-data" {
                    FS_FSYNC_DATA
                } else {
                    0
                },
                handle: cap_handle,
                ..GuestSqe::default()
            });
            let res = if cqe.status < 0 {
                Err(cqe_to_fs_error(cqe))
            } else {
                Ok(())
            };
            write_res_unit(mem_id, retptr, res)
        }
        "[method]descriptor.get-flags" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (_, flags, _) = get_descriptor(rt, h)?;
            write_retptr(mem_id, retptr, &[0u8, flags])?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]descriptor.get-type" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, _, _) = get_descriptor(rt, h)?;
            match stat_cap_raw(cap_handle, None, false) {
                Ok(raw) => {
                    let mode = u32::from_le_bytes(raw[28..32].try_into().unwrap());
                    write_retptr(mem_id, retptr, &[0u8, mode_to_descriptor_type(mode)])?;
                }
                Err(e) => write_retptr(mem_id, retptr, &[1u8, e])?,
            }
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]descriptor.set-size" => {
            let h = req_u32(args, 0)?;
            let size = req_u64(args, 1)?;
            let retptr = req_u32(args, 2)?;
            let (cap_handle, flags, _) = get_descriptor(rt, h)?;
            if (flags & DFLAG_WRITE) == 0 {
                return write_res_unit(mem_id, retptr, Err(FS_ERR_BAD_DESCRIPTOR));
            }
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_TRUNCATE,
                handle: cap_handle,
                arg: size,
                ..GuestSqe::default()
            });
            let res = if cqe.status < 0 {
                Err(cqe_to_fs_error(cqe))
            } else {
                Ok(())
            };
            write_res_unit(mem_id, retptr, res)
        }
        "[method]descriptor.set-times" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 7)?;
            let (cap_handle, _, _) = get_descriptor(rt, h)?;
            let times = match encode_new_timestamps(args, 1, 4) {
                Ok(t) => t,
                Err(e) => return write_res_unit(mem_id, retptr, Err(e)),
            };
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_UTIMENS,
                handle: cap_handle,
                ptr: times.as_ptr() as u32,
                len: 32,
                ..GuestSqe::default()
            });
            let res = if cqe.status < 0 {
                Err(cqe_to_fs_error(cqe))
            } else {
                Ok(())
            };
            write_res_unit(mem_id, retptr, res)
        }
        "[method]descriptor.read" => {
            let m = mem_id.ok_or_else(|| "missing memory for descriptor.read".to_owned())?;
            let h = req_u32(args, 0)?;
            let len = req_u64(args, 1)?.min(MAX_IO_CHUNK_BYTES as u64) as usize;
            let offset = req_u64(args, 2)?;
            let retptr = req_u32(args, 3)?;
            let (cap_handle, flags, is_dir) = get_descriptor(rt, h)?;
            if is_dir || (flags & DFLAG_READ) == 0 || offset > i64::MAX as u64 {
                let mut ret = [0u8; 16];
                ret[0] = 1;
                ret[4] = if is_dir {
                    FS_ERR_IS_DIRECTORY
                } else if (flags & DFLAG_READ) == 0 {
                    FS_ERR_BAD_DESCRIPTOR
                } else {
                    FS_ERR_INVALID
                };
                write_retptr(mem_id, retptr, &ret)?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            let mut buf = vec![0u8; len];
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_READ,
                handle: cap_handle,
                ptr: buf.as_mut_ptr() as u32,
                len: len as u32,
                arg: offset,
                ..GuestSqe::default()
            });
            if cqe.status < 0 {
                let mut ret = [0u8; 16];
                ret[0] = 1;
                ret[4] = cqe_to_fs_error(cqe);
                write_retptr(mem_id, retptr, &ret)?;
                Ok(DispatchStep::Done(Vec::new()))
            } else {
                let n = cqe.status as usize;
                buf.truncate(n);
                let eof = len > 0 && n == 0;
                let ty = crate::canon::ty_result(
                    Some(crate::canon::ResolvedType::Tuple(vec![
                        crate::canon::ty_bytes(),
                        crate::canon::ResolvedType::Prim(crate::plan::PlanPrim::Bool),
                    ])),
                    Some(crate::canon::ResolvedType::Enum(37)),
                );
                let val = crate::canon::CanonVal::Result(Ok(Some(Box::new(
                    crate::canon::CanonVal::Tuple(vec![
                        crate::canon::CanonVal::Bytes(buf),
                        crate::canon::CanonVal::Bool(eof),
                    ]),
                ))));
                Ok(DispatchStep::lower_canon(
                    m,
                    realloc,
                    StringEncoding::Utf8,
                    retptr,
                    ty,
                    val,
                ))
            }
        }
        "[method]descriptor.write" => {
            let m = mem_id.ok_or_else(|| "missing memory for descriptor.write".to_owned())?;
            let h = req_u32(args, 0)?;
            let ptr = req_u32(args, 1)?;
            let len = req_u32(args, 2)? as usize;
            let offset = req_u64(args, 3)?;
            let retptr = req_u32(args, 4)?;
            let (cap_handle, flags, is_dir) = get_descriptor(rt, h)?;
            let mut ret = [0u8; 16];
            if is_dir || (flags & DFLAG_WRITE) == 0 || offset > i64::MAX as u64 {
                ret[0] = 1;
                ret[8] = if is_dir {
                    FS_ERR_IS_DIRECTORY
                } else if (flags & DFLAG_WRITE) == 0 {
                    FS_ERR_BAD_DESCRIPTOR
                } else {
                    FS_ERR_INVALID
                };
                write_retptr(mem_id, retptr, &ret)?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            let chunk = len.min(MAX_IO_CHUNK_BYTES);
            let mut buf = vec![0u8; chunk];
            if chunk > 0 && !guest_mem_read(m, ptr, &mut buf) {
                return Err("guest memory read fault in descriptor.write".to_owned());
            }
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_WRITE,
                handle: cap_handle,
                ptr: buf.as_ptr() as u32,
                len: chunk as u32,
                arg: offset,
                ..GuestSqe::default()
            });
            if cqe.status < 0 {
                ret[0] = 1;
                ret[8] = cqe_to_fs_error(cqe);
            } else {
                ret[0] = 0;
                ret[8..16].copy_from_slice(&(cqe.status as u64).to_le_bytes());
            }
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]descriptor.read-directory" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, _, is_dir) = get_descriptor(rt, h)?;
            if !is_dir {
                return write_res_err_u32(mem_id, retptr, FS_ERR_NOT_DIRECTORY);
            }
            let mut cookie = 0u64;
            let mut entries = VecDeque::new();
            let mut eof = false;
            if let Err(e) = read_next_dir_batch(cap_handle, &mut cookie, &mut entries, &mut eof) {
                return write_res_err_u32(mem_id, retptr, e);
            }
            let sh = rt.resources.insert(HostResource::DirectoryEntryStream {
                cap_handle,
                cookie,
                entries,
                eof,
            })?;
            write_res_ok_u32(mem_id, retptr, sh)
        }
        "[method]directory-entry-stream.read-directory-entry" => {
            let m = mem_id.ok_or_else(|| "missing memory for read-directory-entry".to_owned())?;
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let next: Result<Option<(u8, String)>, u8> = match rt.resources.get_mut(h) {
                Some(HostResource::DirectoryEntryStream {
                    cap_handle,
                    cookie,
                    entries,
                    eof,
                }) => {
                    while entries.is_empty() && !*eof {
                        if let Err(e) = read_next_dir_batch(*cap_handle, cookie, entries, eof) {
                            let mut ret = [0u8; 20];
                            ret[0] = 1;
                            ret[4] = e;
                            write_retptr(mem_id, retptr, &ret)?;
                            return Ok(DispatchStep::Done(Vec::new()));
                        }
                    }
                    match entries.pop_front() {
                        Some(Ok(item)) => Ok(Some(item)),
                        Some(Err(e)) => Err(e),
                        None => Ok(None),
                    }
                }
                _ => return Err(format!("invalid directory-entry-stream handle {h}")),
            };
            match next {
                Ok(entry) => {
                    let rec_ty = crate::canon::ResolvedType::Record(vec![
                        crate::canon::ResolvedType::Enum(8),
                        crate::canon::ty_string(),
                    ]);
                    let ty = crate::canon::ty_result(
                        Some(crate::canon::ty_option(rec_ty)),
                        Some(crate::canon::ResolvedType::Enum(37)),
                    );
                    let opt_val = entry.map(|(dtype, name)| {
                        Box::new(crate::canon::CanonVal::Record(vec![
                            crate::canon::CanonVal::Enum(u32::from(dtype)),
                            crate::canon::CanonVal::String(name),
                        ]))
                    });
                    let val = crate::canon::CanonVal::Result(Ok(Some(Box::new(
                        crate::canon::CanonVal::Option(opt_val),
                    ))));
                    Ok(DispatchStep::lower_canon(
                        m, realloc, encoding, retptr, ty, val,
                    ))
                }
                Err(e) => {
                    let mut ret = [0u8; 20];
                    ret[0] = 1;
                    ret[4] = e;
                    write_retptr(mem_id, retptr, &ret)?;
                    Ok(DispatchStep::Done(Vec::new()))
                }
            }
        }
        "[method]descriptor.create-directory-at" => {
            let h = req_u32(args, 0)?;
            let path_ptr = req_u32(args, 1)?;
            let path_len = req_u32(args, 2)?;
            let retptr = req_u32(args, 3)?;
            let (cap_handle, flags, is_dir) = get_descriptor(rt, h)?;
            if !is_dir || (flags & DFLAG_MUTATE_DIRECTORY) == 0 {
                return write_res_unit(
                    mem_id,
                    retptr,
                    Err(if !is_dir {
                        FS_ERR_NOT_DIRECTORY
                    } else {
                        FS_ERR_READ_ONLY
                    }),
                );
            }
            let path = read_fs_path(mem_id, encoding, path_ptr, path_len)?;
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_MKDIR,
                handle: cap_handle,
                ptr: path.as_ptr() as u32,
                len: path.len() as u32,
                arg: 0o777,
                ..GuestSqe::default()
            });
            write_res_unit(
                mem_id,
                retptr,
                if cqe.status < 0 {
                    Err(cqe_to_fs_error(cqe))
                } else {
                    Ok(())
                },
            )
        }
        "[method]descriptor.stat" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, _, _) = get_descriptor(rt, h)?;
            write_descriptor_stat_result(mem_id, retptr, stat_cap_raw(cap_handle, None, false))
        }
        "[method]descriptor.stat-at" => {
            let h = req_u32(args, 0)?;
            let path_flags = req_u32(args, 1)? as u8;
            let path_ptr = req_u32(args, 2)?;
            let path_len = req_u32(args, 3)?;
            let retptr = req_u32(args, 4)?;
            let (cap_handle, _, is_dir) = get_descriptor(rt, h)?;
            if !is_dir {
                return write_descriptor_stat_result(mem_id, retptr, Err(FS_ERR_NOT_DIRECTORY));
            }
            let path = read_fs_path(mem_id, encoding, path_ptr, path_len)?;
            if path.is_empty() {
                return write_descriptor_stat_result(mem_id, retptr, Err(FS_ERR_NO_ENTRY));
            }
            let nofollow = (path_flags & PFLAG_SYMLINK_FOLLOW) == 0;
            write_descriptor_stat_result(
                mem_id,
                retptr,
                stat_cap_raw(cap_handle, Some(path.as_bytes()), nofollow),
            )
        }
        "[method]descriptor.set-times-at" => {
            let h = req_u32(args, 0)?;
            let path_flags = req_u32(args, 1)? as u8;
            let path_ptr = req_u32(args, 2)?;
            let path_len = req_u32(args, 3)?;
            let retptr = req_u32(args, 10)?;
            let (cap_handle, flags, is_dir) = get_descriptor(rt, h)?;
            if !is_dir || (flags & DFLAG_MUTATE_DIRECTORY) == 0 {
                return write_res_unit(
                    mem_id,
                    retptr,
                    Err(if !is_dir {
                        FS_ERR_NOT_DIRECTORY
                    } else {
                        FS_ERR_READ_ONLY
                    }),
                );
            }
            let path = read_fs_path(mem_id, encoding, path_ptr, path_len)?;
            if path.is_empty() {
                return write_res_unit(mem_id, retptr, Err(FS_ERR_NO_ENTRY));
            }
            let times = match encode_new_timestamps(args, 4, 7) {
                Ok(t) => t,
                Err(e) => return write_res_unit(mem_id, retptr, Err(e)),
            };
            let mut payload = Vec::with_capacity(32 + path.len());
            payload.extend_from_slice(&times);
            payload.extend_from_slice(path.as_bytes());
            let nofollow = (path_flags & PFLAG_SYMLINK_FOLLOW) == 0;
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_UTIMENS,
                flags: if nofollow { FS_STAT_NOFOLLOW } else { 0 },
                handle: cap_handle,
                ptr: payload.as_ptr() as u32,
                len: payload.len() as u32,
                ..GuestSqe::default()
            });
            write_res_unit(
                mem_id,
                retptr,
                if cqe.status < 0 {
                    Err(cqe_to_fs_error(cqe))
                } else {
                    Ok(())
                },
            )
        }
        "[method]descriptor.link-at" => {
            let h = req_u32(args, 0)?;
            let old_pflags = req_u32(args, 1)? as u8;
            let old_ptr = req_u32(args, 2)?;
            let old_len = req_u32(args, 3)?;
            let new_h = req_u32(args, 4)?;
            let new_ptr = req_u32(args, 5)?;
            let new_len = req_u32(args, 6)?;
            let retptr = req_u32(args, 7)?;
            let (old_cap, _, old_is_dir) = get_descriptor(rt, h)?;
            let (new_cap, new_flags, new_is_dir) = get_descriptor(rt, new_h)?;
            if !old_is_dir || !new_is_dir {
                return write_res_unit(mem_id, retptr, Err(FS_ERR_NOT_DIRECTORY));
            }
            if (new_flags & DFLAG_MUTATE_DIRECTORY) == 0 {
                return write_res_unit(mem_id, retptr, Err(FS_ERR_READ_ONLY));
            }
            let old_path = read_fs_path(mem_id, encoding, old_ptr, old_len)?;
            let new_path = read_fs_path(mem_id, encoding, new_ptr, new_len)?;
            let mut desc = [0u8; 16];
            desc[0..4].copy_from_slice(&(old_path.as_ptr() as u32).to_le_bytes());
            desc[4..8].copy_from_slice(&(old_path.len() as u32).to_le_bytes());
            desc[8..12].copy_from_slice(&(new_path.as_ptr() as u32).to_le_bytes());
            desc[12..16].copy_from_slice(&(new_path.len() as u32).to_le_bytes());
            let follow = (old_pflags & PFLAG_SYMLINK_FOLLOW) != 0;
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_LINK,
                flags: if follow { FS_LINK_FOLLOW } else { 0 },
                handle: old_cap,
                ptr: desc.as_ptr() as u32,
                len: 16,
                arg: u64::from(new_cap),
                user_data: 0,
            });
            write_res_unit(
                mem_id,
                retptr,
                if cqe.status < 0 {
                    Err(cqe_to_fs_error(cqe))
                } else {
                    Ok(())
                },
            )
        }
        "[method]descriptor.open-at" => {
            let h = req_u32(args, 0)?;
            let path_flags = req_u32(args, 1)? as u8;
            let path_ptr = req_u32(args, 2)?;
            let path_len = req_u32(args, 3)?;
            let open_flags = req_u32(args, 4)? as u8;
            let desc_flags = req_u32(args, 5)? as u8;
            let retptr = req_u32(args, 6)?;
            let (dir_cap, dir_flags, dir_is_dir) = get_descriptor(rt, h)?;
            if !dir_is_dir {
                return write_res_err_u32(mem_id, retptr, FS_ERR_NOT_DIRECTORY);
            }
            let path = read_fs_path(mem_id, encoding, path_ptr, path_len)?;
            if path.is_empty() {
                return write_res_err_u32(mem_id, retptr, FS_ERR_NO_ENTRY);
            }
            let want_dir = (open_flags & OFLAG_DIRECTORY) != 0;
            if want_dir && (open_flags & (OFLAG_CREATE | OFLAG_TRUNCATE | OFLAG_EXCLUSIVE)) != 0 {
                return write_res_err_u32(mem_id, retptr, FS_ERR_INVALID);
            }
            let want_create = (open_flags & OFLAG_CREATE) != 0;
            if want_create && (dir_flags & DFLAG_MUTATE_DIRECTORY) == 0 {
                return write_res_err_u32(mem_id, retptr, FS_ERR_READ_ONLY);
            }
            let want_write = !want_dir
                && ((desc_flags & DFLAG_WRITE) != 0 || (open_flags & OFLAG_TRUNCATE) != 0);
            if want_write && (dir_flags & DFLAG_WRITE) == 0 {
                return write_res_err_u32(mem_id, retptr, FS_ERR_READ_ONLY);
            }
            let mut kflags = 0u16;
            if want_dir {
                kflags |= FS_OPEN_DIRECTORY;
            } else {
                if (desc_flags & DFLAG_READ) != 0 || !want_write {
                    kflags |= FS_OPEN_READ;
                }
                if want_write {
                    kflags |= FS_OPEN_WRITE;
                }
                if want_create {
                    kflags |= FS_OPEN_CREATE;
                }
                if (open_flags & OFLAG_TRUNCATE) != 0 {
                    kflags |= FS_OPEN_TRUNC;
                }
                if (open_flags & OFLAG_EXCLUSIVE) != 0 {
                    kflags |= FS_OPEN_EXCL;
                }
            }
            if (path_flags & PFLAG_SYMLINK_FOLLOW) == 0 {
                kflags |= FS_OPEN_NOFOLLOW;
            }
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_OPENAT,
                flags: kflags,
                handle: dir_cap,
                ptr: path.as_ptr() as u32,
                len: path.len() as u32,
                arg: 0o666,
                user_data: 0,
            });
            if cqe.status < 0 {
                return write_res_err_u32(mem_id, retptr, cqe_to_fs_error(cqe));
            }
            let mut new_cap = cqe.aux;
            let opened_is_dir = if want_dir {
                true
            } else {
                stat_cap_raw(new_cap, None, false).is_ok_and(|raw| {
                    let mode = u32::from_le_bytes(raw[28..32].try_into().unwrap());
                    mode_to_descriptor_type(mode) == DTYPE_DIRECTORY
                })
            };
            if opened_is_dir && !want_dir {
                let _ = ring_submit_one(GuestSqe {
                    opcode: OP_IO_CLOSE,
                    handle: new_cap,
                    ..GuestSqe::default()
                });
                let dir_kflags = FS_OPEN_DIRECTORY
                    | if (path_flags & PFLAG_SYMLINK_FOLLOW) == 0 {
                        FS_OPEN_NOFOLLOW
                    } else {
                        0
                    };
                let cqe2 = ring_submit_one(GuestSqe {
                    opcode: OP_FS_OPENAT,
                    flags: dir_kflags,
                    handle: dir_cap,
                    ptr: path.as_ptr() as u32,
                    len: path.len() as u32,
                    arg: 0,
                    user_data: 0,
                });
                if cqe2.status < 0 {
                    return write_res_err_u32(mem_id, retptr, cqe_to_fs_error(cqe2));
                }
                new_cap = cqe2.aux;
            }
            let eff_flags = desc_flags & dir_flags;
            let new_h = match rt.resources.insert(HostResource::Descriptor {
                cap_handle: new_cap,
                flags: if eff_flags == 0 && !want_write {
                    DFLAG_READ
                } else {
                    eff_flags
                },
                is_dir: opened_is_dir,
                owns_cap: true,
            }) {
                Ok(id) => id,
                Err(e) => {
                    let _ = ring_submit_one(GuestSqe {
                        opcode: OP_IO_CLOSE,
                        handle: new_cap,
                        ..GuestSqe::default()
                    });
                    return Err(e);
                }
            };
            write_res_ok_u32(mem_id, retptr, new_h)
        }
        "[method]descriptor.readlink-at" => {
            let m = mem_id.ok_or_else(|| "missing memory for readlink-at".to_owned())?;
            let h = req_u32(args, 0)?;
            let path_ptr = req_u32(args, 1)?;
            let path_len = req_u32(args, 2)?;
            let retptr = req_u32(args, 3)?;
            let (cap_handle, _, is_dir) = get_descriptor(rt, h)?;
            if !is_dir {
                let mut ret = [0u8; 12];
                ret[0] = 1;
                ret[4] = FS_ERR_NOT_DIRECTORY;
                write_retptr(mem_id, retptr, &ret)?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            let path = read_fs_path(mem_id, encoding, path_ptr, path_len)?;
            let mut out = vec![0u8; MAX_PATH_BYTES];
            let mut desc = [0u8; 16];
            desc[0..4].copy_from_slice(&(path.as_ptr() as u32).to_le_bytes());
            desc[4..8].copy_from_slice(&(path.len() as u32).to_le_bytes());
            desc[8..12].copy_from_slice(&(out.as_mut_ptr() as u32).to_le_bytes());
            desc[12..16].copy_from_slice(&(out.len() as u32).to_le_bytes());
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_READLINK,
                handle: cap_handle,
                ptr: desc.as_ptr() as u32,
                len: 16,
                ..GuestSqe::default()
            });
            if cqe.status < 0 {
                let mut ret = [0u8; 12];
                ret[0] = 1;
                ret[4] = cqe_to_fs_error(cqe);
                write_retptr(mem_id, retptr, &ret)?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            out.truncate((cqe.status as usize).min(out.len()));
            let Ok(text) = String::from_utf8(out) else {
                let mut ret = [0u8; 12];
                ret[0] = 1;
                ret[4] = FS_ERR_ILLEGAL_BYTE_SEQ;
                write_retptr(mem_id, retptr, &ret)?;
                return Ok(DispatchStep::Done(Vec::new()));
            };
            let ty = crate::canon::ty_result(
                Some(crate::canon::ty_string()),
                Some(crate::canon::ResolvedType::Enum(37)),
            );
            let val = crate::canon::CanonVal::Result(Ok(Some(Box::new(
                crate::canon::CanonVal::String(text),
            ))));
            Ok(DispatchStep::lower_canon(
                m, realloc, encoding, retptr, ty, val,
            ))
        }
        "[method]descriptor.remove-directory-at" | "[method]descriptor.unlink-file-at" => {
            let h = req_u32(args, 0)?;
            let path_ptr = req_u32(args, 1)?;
            let path_len = req_u32(args, 2)?;
            let retptr = req_u32(args, 3)?;
            let (cap_handle, flags, is_dir) = get_descriptor(rt, h)?;
            if !is_dir || (flags & DFLAG_MUTATE_DIRECTORY) == 0 {
                return write_res_unit(
                    mem_id,
                    retptr,
                    Err(if !is_dir {
                        FS_ERR_NOT_DIRECTORY
                    } else {
                        FS_ERR_READ_ONLY
                    }),
                );
            }
            let path = read_fs_path(mem_id, encoding, path_ptr, path_len)?;
            let rm_dir = name == "[method]descriptor.remove-directory-at";
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_UNLINK,
                flags: if rm_dir { FS_UNLINK_DIR } else { 0 },
                handle: cap_handle,
                ptr: path.as_ptr() as u32,
                len: path.len() as u32,
                ..GuestSqe::default()
            });
            write_res_unit(
                mem_id,
                retptr,
                if cqe.status < 0 {
                    Err(cqe_to_fs_error(cqe))
                } else {
                    Ok(())
                },
            )
        }
        "[method]descriptor.rename-at" => {
            let h = req_u32(args, 0)?;
            let old_ptr = req_u32(args, 1)?;
            let old_len = req_u32(args, 2)?;
            let new_h = req_u32(args, 3)?;
            let new_ptr = req_u32(args, 4)?;
            let new_len = req_u32(args, 5)?;
            let retptr = req_u32(args, 6)?;
            let (old_cap, old_flags, old_is_dir) = get_descriptor(rt, h)?;
            let (new_cap, new_flags, new_is_dir) = get_descriptor(rt, new_h)?;
            if !old_is_dir || !new_is_dir {
                return write_res_unit(mem_id, retptr, Err(FS_ERR_NOT_DIRECTORY));
            }
            if (old_flags & DFLAG_MUTATE_DIRECTORY) == 0
                || (new_flags & DFLAG_MUTATE_DIRECTORY) == 0
            {
                return write_res_unit(mem_id, retptr, Err(FS_ERR_READ_ONLY));
            }
            let old_path = read_fs_path(mem_id, encoding, old_ptr, old_len)?;
            let new_path = read_fs_path(mem_id, encoding, new_ptr, new_len)?;
            let mut desc = [0u8; 16];
            desc[0..4].copy_from_slice(&(old_path.as_ptr() as u32).to_le_bytes());
            desc[4..8].copy_from_slice(&(old_path.len() as u32).to_le_bytes());
            desc[8..12].copy_from_slice(&(new_path.as_ptr() as u32).to_le_bytes());
            desc[12..16].copy_from_slice(&(new_path.len() as u32).to_le_bytes());
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_RENAME,
                handle: old_cap,
                ptr: desc.as_ptr() as u32,
                len: 16,
                arg: u64::from(new_cap),
                ..GuestSqe::default()
            });
            write_res_unit(
                mem_id,
                retptr,
                if cqe.status < 0 {
                    Err(cqe_to_fs_error(cqe))
                } else {
                    Ok(())
                },
            )
        }
        "[method]descriptor.symlink-at" => {
            let h = req_u32(args, 0)?;
            let old_ptr = req_u32(args, 1)?;
            let old_len = req_u32(args, 2)?;
            let new_ptr = req_u32(args, 3)?;
            let new_len = req_u32(args, 4)?;
            let retptr = req_u32(args, 5)?;
            let (cap_handle, flags, is_dir) = get_descriptor(rt, h)?;
            if !is_dir || (flags & DFLAG_MUTATE_DIRECTORY) == 0 {
                return write_res_unit(
                    mem_id,
                    retptr,
                    Err(if !is_dir {
                        FS_ERR_NOT_DIRECTORY
                    } else {
                        FS_ERR_READ_ONLY
                    }),
                );
            }
            let target = read_fs_path(mem_id, encoding, old_ptr, old_len)?;
            if target.starts_with('/') {
                return write_res_unit(mem_id, retptr, Err(FS_ERR_NOT_PERMITTED));
            }
            let linkpath = read_fs_path(mem_id, encoding, new_ptr, new_len)?;
            let mut desc = [0u8; 16];
            desc[0..4].copy_from_slice(&(target.as_ptr() as u32).to_le_bytes());
            desc[4..8].copy_from_slice(&(target.len() as u32).to_le_bytes());
            desc[8..12].copy_from_slice(&(linkpath.as_ptr() as u32).to_le_bytes());
            desc[12..16].copy_from_slice(&(linkpath.len() as u32).to_le_bytes());
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_SYMLINK,
                handle: cap_handle,
                ptr: desc.as_ptr() as u32,
                len: 16,
                ..GuestSqe::default()
            });
            write_res_unit(
                mem_id,
                retptr,
                if cqe.status < 0 {
                    Err(cqe_to_fs_error(cqe))
                } else {
                    Ok(())
                },
            )
        }
        "[method]descriptor.is-same-object" => {
            let h1 = req_u32(args, 0)?;
            let h2 = req_u32(args, 1)?;
            let (c1, _, _) = get_descriptor(rt, h1)?;
            let (c2, _, _) = get_descriptor(rt, h2)?;
            let same = match (stat_cap_raw(c1, None, false), stat_cap_raw(c2, None, false)) {
                (Ok(s1), Ok(s2)) => s1[8..24] == s2[8..24],
                _ => false,
            };
            Ok(DispatchStep::Done(vec![CoreVal::I32(i32::from(same))]))
        }
        "[method]descriptor.metadata-hash" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, _, _) = get_descriptor(rt, h)?;
            write_metadata_hash_result(mem_id, retptr, stat_cap_raw(cap_handle, None, false))
        }
        "[method]descriptor.metadata-hash-at" => {
            let h = req_u32(args, 0)?;
            let path_flags = req_u32(args, 1)? as u8;
            let path_ptr = req_u32(args, 2)?;
            let path_len = req_u32(args, 3)?;
            let retptr = req_u32(args, 4)?;
            let (cap_handle, _, is_dir) = get_descriptor(rt, h)?;
            if !is_dir {
                return write_metadata_hash_result(mem_id, retptr, Err(FS_ERR_NOT_DIRECTORY));
            }
            let path = read_fs_path(mem_id, encoding, path_ptr, path_len)?;
            if path.is_empty() {
                return write_metadata_hash_result(mem_id, retptr, Err(FS_ERR_NO_ENTRY));
            }
            let nofollow = (path_flags & PFLAG_SYMLINK_FOLLOW) == 0;
            write_metadata_hash_result(
                mem_id,
                retptr,
                stat_cap_raw(cap_handle, Some(path.as_bytes()), nofollow),
            )
        }
        _ => Err(format!(
            "unsupported WASI filesystem interface `wasi:filesystem/types::{name}`"
        )),
    }
}

pub(crate) fn get_descriptor(rt: &ComponentRuntime, h: u32) -> Result<(u32, u8, bool), String> {
    match rt.resources.get(h) {
        Some(HostResource::Descriptor {
            cap_handle,
            flags,
            is_dir,
            ..
        }) => Ok((*cap_handle, *flags, *is_dir)),
        _ => Err(format!("invalid descriptor handle {h}")),
    }
}

fn read_fs_path(
    mem_id: Option<u32>,
    encoding: StringEncoding,
    ptr: u32,
    len: u32,
) -> Result<String, String> {
    let m = mem_id.ok_or_else(|| "missing canonical memory for filesystem path".to_owned())?;
    let s = read_cabi_string(m, encoding, ptr, len)?;
    if s.len() > MAX_PATH_BYTES {
        return Err("filesystem path exceeds maximum length".to_owned());
    }
    Ok(s)
}

fn write_res_unit(
    mem_id: Option<u32>,
    retptr: u32,
    res: Result<(), u8>,
) -> Result<DispatchStep, String> {
    let bytes = match res {
        Ok(()) => [0u8, 0u8],
        Err(e) => [1u8, e],
    };
    write_retptr(mem_id, retptr, &bytes)?;
    Ok(DispatchStep::Done(Vec::new()))
}

fn write_res_ok_u32(mem_id: Option<u32>, retptr: u32, val: u32) -> Result<DispatchStep, String> {
    let mut ret = [0u8; 8];
    ret[0] = 0;
    ret[4..8].copy_from_slice(&val.to_le_bytes());
    write_retptr(mem_id, retptr, &ret)?;
    Ok(DispatchStep::Done(Vec::new()))
}

fn write_res_err_u32(mem_id: Option<u32>, retptr: u32, err: u8) -> Result<DispatchStep, String> {
    let mut ret = [0u8; 8];
    ret[0] = 1;
    ret[4] = err;
    write_retptr(mem_id, retptr, &ret)?;
    Ok(DispatchStep::Done(Vec::new()))
}

fn stat_cap_raw(cap_handle: u32, rel_path: Option<&[u8]>, nofollow: bool) -> Result<[u8; 88], u8> {
    let mut out = [0u8; 88];
    let (p_ptr, p_len) = match rel_path {
        Some(p) => (p.as_ptr() as u32, p.len() as u32),
        None => (0u32, 0u32),
    };
    let mut desc = [0u8; 16];
    desc[0..4].copy_from_slice(&p_ptr.to_le_bytes());
    desc[4..8].copy_from_slice(&p_len.to_le_bytes());
    desc[8..12].copy_from_slice(&(out.as_mut_ptr() as u32).to_le_bytes());
    desc[12..16].copy_from_slice(&88u32.to_le_bytes());
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_FS_STAT,
        flags: if nofollow { FS_STAT_NOFOLLOW } else { 0 },
        handle: cap_handle,
        ptr: desc.as_ptr() as u32,
        len: 16,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        Err(cqe_to_fs_error(cqe))
    } else {
        Ok(out)
    }
}

fn encode_opt_datetime(out: &mut [u8], sec: i64, nsec: u32) {
    if sec >= 0 {
        out[0] = 1; // Some
        out[8..16].copy_from_slice(&(sec as u64).to_le_bytes());
        out[16..20].copy_from_slice(&nsec.to_le_bytes());
    }
}

fn write_descriptor_stat_result(
    mem_id: Option<u32>,
    retptr: u32,
    res: Result<[u8; 88], u8>,
) -> Result<DispatchStep, String> {
    let mut ret = [0u8; 104];
    match res {
        Ok(raw) => {
            let size = u64::from_le_bytes(raw[0..8].try_into().unwrap());
            let nlink = u32::from_le_bytes(raw[24..28].try_into().unwrap());
            let mode = u32::from_le_bytes(raw[28..32].try_into().unwrap());
            let mtime_sec = i64::from_le_bytes(raw[52..60].try_into().unwrap());
            let mtime_nsec = u32::from_le_bytes(raw[60..64].try_into().unwrap());
            let atime_sec = i64::from_le_bytes(raw[64..72].try_into().unwrap());
            let atime_nsec = u32::from_le_bytes(raw[72..76].try_into().unwrap());
            let ctime_sec = i64::from_le_bytes(raw[76..84].try_into().unwrap());
            let ctime_nsec = u32::from_le_bytes(raw[84..88].try_into().unwrap());

            ret[0] = 0; // Ok
            let st = &mut ret[8..104];
            st[0] = mode_to_descriptor_type(mode);
            st[8..16].copy_from_slice(&u64::from(nlink).to_le_bytes());
            st[16..24].copy_from_slice(&size.to_le_bytes());
            encode_opt_datetime(&mut st[24..48], atime_sec, atime_nsec);
            encode_opt_datetime(&mut st[48..72], mtime_sec, mtime_nsec);
            encode_opt_datetime(&mut st[72..96], ctime_sec, ctime_nsec);
        }
        Err(e) => {
            ret[0] = 1;
            ret[8] = e;
        }
    }
    write_retptr(mem_id, retptr, &ret)?;
    Ok(DispatchStep::Done(Vec::new()))
}

fn write_metadata_hash_result(
    mem_id: Option<u32>,
    retptr: u32,
    res: Result<[u8; 88], u8>,
) -> Result<DispatchStep, String> {
    let mut ret = [0u8; 24];
    match res {
        Ok(raw) => {
            ret[0] = 0;
            // lower = ino (raw[8..16]), upper = dev (raw[16..24])
            ret[8..16].copy_from_slice(&raw[8..16]);
            ret[16..24].copy_from_slice(&raw[16..24]);
        }
        Err(e) => {
            ret[0] = 1;
            ret[8] = e;
        }
    }
    write_retptr(mem_id, retptr, &ret)?;
    Ok(DispatchStep::Done(Vec::new()))
}

fn encode_new_timestamps(args: &[CoreVal], a_idx: usize, m_idx: usize) -> Result<[u8; 32], u8> {
    let decode_one = |base: usize| -> Result<(i64, i64), u8> {
        match req_u32(args, base).map_err(|_| FS_ERR_INVALID)? {
            0 => Ok((0, FS_UTIME_OMIT)),
            1 => Ok((0, FS_UTIME_NOW)),
            2 => {
                let secs = req_u64(args, base + 1).map_err(|_| FS_ERR_INVALID)?;
                let nsecs = req_u32(args, base + 2).map_err(|_| FS_ERR_INVALID)?;
                if nsecs >= 1_000_000_000 {
                    return Err(FS_ERR_INVALID);
                }
                let sec = i64::try_from(secs).map_err(|_| FS_ERR_OVERFLOW)?;
                Ok((sec, i64::from(nsecs)))
            }
            _ => Err(FS_ERR_INVALID),
        }
    };
    let (a_sec, a_nsec) = decode_one(a_idx)?;
    let (m_sec, m_nsec) = decode_one(m_idx)?;
    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&a_sec.to_le_bytes());
    out[8..16].copy_from_slice(&a_nsec.to_le_bytes());
    out[16..24].copy_from_slice(&m_sec.to_le_bytes());
    out[24..32].copy_from_slice(&m_nsec.to_le_bytes());
    Ok(out)
}

/// Reads one kernel `OP_FS_READDIR` batch starting at `*cookie`, appending
/// decoded entries (or `Err(FS_ERR_ILLEGAL_BYTE_SEQ)` for non-UTF-8 filenames)
/// into `out` and setting `*eof = true` when the directory stream ends.
pub(crate) fn read_next_dir_batch(
    cap_handle: u32,
    cookie: &mut u64,
    out: &mut VecDeque<Result<(u8, String), u8>>,
    eof: &mut bool,
) -> Result<(), u8> {
    if *eof {
        return Ok(());
    }
    let mut raw = vec![0u8; 8192];
    loop {
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_FS_READDIR,
            handle: cap_handle,
            ptr: raw.as_mut_ptr() as u32,
            len: raw.len() as u32,
            arg: *cookie,
            ..GuestSqe::default()
        });
        if cqe.status == RING_EBUFFER_TOO_SMALL {
            let needed = (cqe.aux as usize).max(raw.len().saturating_mul(2));
            if needed > MAX_IO_CHUNK_BYTES || raw.len() >= MAX_IO_CHUNK_BYTES {
                return Err(FS_ERR_NAME_TOO_LONG);
            }
            raw.resize(needed.min(MAX_IO_CHUNK_BYTES), 0);
            continue;
        }
        if cqe.status < 0 {
            return Err(cqe_to_fs_error(cqe));
        }
        let n_raw = cqe.status as usize;
        if n_raw == 0 {
            *eof = true;
            return Ok(());
        }
        let mut pos = 0usize;
        let mut progressed = false;
        while pos + 20 <= n_raw {
            let d_type = raw[pos];
            let name_len = u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]) as usize;
            let next_cookie = u64::from_le_bytes(raw[pos + 12..pos + 20].try_into().unwrap());
            let name_start = pos + 20;
            let name_end = name_start.saturating_add(name_len);
            if name_end > n_raw {
                break;
            }
            let name_bytes = &raw[name_start..name_end];
            if name_bytes != b"." && name_bytes != b".." {
                match core::str::from_utf8(name_bytes) {
                    Ok(name_str) => out.push_back(Ok((
                        dtype_byte_to_descriptor_type(d_type),
                        name_str.to_owned(),
                    ))),
                    Err(_) => out.push_back(Err(FS_ERR_ILLEGAL_BYTE_SEQ)),
                }
            }
            *cookie = next_cookie;
            pos = name_end;
            progressed = true;
        }
        if !progressed {
            *eof = true;
        }
        return Ok(());
    }
}
