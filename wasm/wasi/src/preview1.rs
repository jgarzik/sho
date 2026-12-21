//! Complete WASI 0.1 (`wasi_snapshot_preview1`) runtime layered over `sho.ring_enter`.

use std::collections::BTreeMap;

use crate::host::{
    CLOCK_MONOTONIC_NS, CLOCK_MONOTONIC_RES, CLOCK_REALTIME_NS, CLOCK_REALTIME_RES, CoreVal,
    FS_FSYNC_DATA, FS_LINK_FOLLOW, FS_OPEN_APPEND, FS_OPEN_CREATE, FS_OPEN_DIRECTORY, FS_OPEN_EXCL,
    FS_OPEN_NOFOLLOW, FS_OPEN_READ, FS_OPEN_TRUNC, FS_OPEN_WRITE, FS_STAT_NOFOLLOW, FS_UNLINK_DIR,
    FS_UTIME_NOW, FS_UTIME_OMIT, GuestCqe, GuestSqe, IO_POLL_ERR, IO_POLL_HUP, IO_POLL_IN,
    IO_POLL_OUT, IO_POLL_RDHUP, MAX_IO_CHUNK_BYTES, MAX_RANDOM_BYTES, NET_SHUT_RD, NET_SHUT_RDWR,
    NET_SHUT_WR, OP_CANCEL, OP_FS_FSYNC, OP_FS_LINK, OP_FS_MKDIR, OP_FS_OPENAT, OP_FS_READ,
    OP_FS_READDIR, OP_FS_READLINK, OP_FS_RENAME, OP_FS_STAT, OP_FS_SYMLINK, OP_FS_TRUNCATE,
    OP_FS_UNLINK, OP_FS_UTIMENS, OP_FS_WRITE, OP_IO_CLOSE, OP_IO_POLL, OP_NET_ACCEPT, OP_NET_RECV,
    OP_NET_SEND, OP_NET_SHUTDOWN, OP_RANDOM_BYTES, OP_TIMEOUT, PROC_INFO_ARGV, PROC_INFO_ENV,
    RING_EBUFFER_TOO_SMALL, clock_read_u64, guest_mem_read, guest_mem_write, proc_info_bytes,
    proc_stdio_handles, ring_enter, ring_submit_one,
};
use crate::types::*;

/// Maximum simultaneously open WASI file descriptors per context.
pub const MAX_WASI_FDS: usize = 4096;
/// Maximum `poll_oneoff` subscriptions per call.
const MAX_POLL_SUBS: usize = 256;
/// Maximum `iovec` entries per `fd_read`/`fd_write` call.
const MAX_IOVS: usize = 1024;
/// Maximum path length passed across WASI path_* calls.
const MAX_PATH_BYTES: usize = 4096;

#[derive(Clone, Debug)]
pub struct PreopenSpec {
    pub cap_handle: u32,
    pub readonly: bool,
    pub guest_path: String,
}

#[derive(Clone, Debug)]
struct FdEntry {
    cap_handle: u32,
    filetype: u8,
    fdflags: u16,
    rights_base: u64,
    rights_inheriting: u64,
    offset: u64,
    preopen_path: Option<String>,
}

/// Complete `wasi_snapshot_preview1` function identifier for import dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Preview1Fn {
    ArgsGet = 1,
    ArgsSizesGet = 2,
    EnvironGet = 3,
    EnvironSizesGet = 4,
    ClockResGet = 5,
    ClockTimeGet = 6,
    FdAdvise = 7,
    FdAllocate = 8,
    FdClose = 9,
    FdDatasync = 10,
    FdFdstatGet = 11,
    FdFdstatSetFlags = 12,
    FdFdstatSetRights = 13,
    FdFilestatGet = 14,
    FdFilestatSetSize = 15,
    FdFilestatSetTimes = 16,
    FdPread = 17,
    FdPrestatGet = 18,
    FdPrestatDirName = 19,
    FdPwrite = 20,
    FdRead = 21,
    FdReaddir = 22,
    FdRenumber = 23,
    FdSeek = 24,
    FdSync = 25,
    FdTell = 26,
    FdWrite = 27,
    PathCreateDirectory = 28,
    PathFilestatGet = 29,
    PathFilestatSetTimes = 30,
    PathLink = 31,
    PathOpen = 32,
    PathReadlink = 33,
    PathRemoveDirectory = 34,
    PathRename = 35,
    PathSymlink = 36,
    PathUnlinkFile = 37,
    PollOneoff = 38,
    ProcExit = 39,
    ProcRaise = 40,
    SchedYield = 41,
    RandomGet = 42,
    SockAccept = 43,
    SockRecv = 44,
    SockSend = 45,
    SockShutdown = 46,
}

impl Preview1Fn {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "args_get" => Self::ArgsGet,
            "args_sizes_get" => Self::ArgsSizesGet,
            "environ_get" => Self::EnvironGet,
            "environ_sizes_get" => Self::EnvironSizesGet,
            "clock_res_get" => Self::ClockResGet,
            "clock_time_get" => Self::ClockTimeGet,
            "fd_advise" => Self::FdAdvise,
            "fd_allocate" => Self::FdAllocate,
            "fd_close" => Self::FdClose,
            "fd_datasync" => Self::FdDatasync,
            "fd_fdstat_get" => Self::FdFdstatGet,
            "fd_fdstat_set_flags" => Self::FdFdstatSetFlags,
            "fd_fdstat_set_rights" => Self::FdFdstatSetRights,
            "fd_filestat_get" => Self::FdFilestatGet,
            "fd_filestat_set_size" => Self::FdFilestatSetSize,
            "fd_filestat_set_times" => Self::FdFilestatSetTimes,
            "fd_pread" => Self::FdPread,
            "fd_prestat_get" => Self::FdPrestatGet,
            "fd_prestat_dir_name" => Self::FdPrestatDirName,
            "fd_pwrite" => Self::FdPwrite,
            "fd_read" => Self::FdRead,
            "fd_readdir" => Self::FdReaddir,
            "fd_renumber" => Self::FdRenumber,
            "fd_seek" => Self::FdSeek,
            "fd_sync" => Self::FdSync,
            "fd_tell" => Self::FdTell,
            "fd_write" => Self::FdWrite,
            "path_create_directory" => Self::PathCreateDirectory,
            "path_filestat_get" => Self::PathFilestatGet,
            "path_filestat_set_times" => Self::PathFilestatSetTimes,
            "path_link" => Self::PathLink,
            "path_open" => Self::PathOpen,
            "path_readlink" => Self::PathReadlink,
            "path_remove_directory" => Self::PathRemoveDirectory,
            "path_rename" => Self::PathRename,
            "path_symlink" => Self::PathSymlink,
            "path_unlink_file" => Self::PathUnlinkFile,
            "poll_oneoff" => Self::PollOneoff,
            "proc_exit" => Self::ProcExit,
            "proc_raise" => Self::ProcRaise,
            "sched_yield" => Self::SchedYield,
            "random_get" => Self::RandomGet,
            "sock_accept" => Self::SockAccept,
            "sock_recv" => Self::SockRecv,
            "sock_send" => Self::SockSend,
            "sock_shutdown" => Self::SockShutdown,
            _ => return None,
        })
    }

    pub fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            1 => Self::ArgsGet,
            2 => Self::ArgsSizesGet,
            3 => Self::EnvironGet,
            4 => Self::EnvironSizesGet,
            5 => Self::ClockResGet,
            6 => Self::ClockTimeGet,
            7 => Self::FdAdvise,
            8 => Self::FdAllocate,
            9 => Self::FdClose,
            10 => Self::FdDatasync,
            11 => Self::FdFdstatGet,
            12 => Self::FdFdstatSetFlags,
            13 => Self::FdFdstatSetRights,
            14 => Self::FdFilestatGet,
            15 => Self::FdFilestatSetSize,
            16 => Self::FdFilestatSetTimes,
            17 => Self::FdPread,
            18 => Self::FdPrestatGet,
            19 => Self::FdPrestatDirName,
            20 => Self::FdPwrite,
            21 => Self::FdRead,
            22 => Self::FdReaddir,
            23 => Self::FdRenumber,
            24 => Self::FdSeek,
            25 => Self::FdSync,
            26 => Self::FdTell,
            27 => Self::FdWrite,
            28 => Self::PathCreateDirectory,
            29 => Self::PathFilestatGet,
            30 => Self::PathFilestatSetTimes,
            31 => Self::PathLink,
            32 => Self::PathOpen,
            33 => Self::PathReadlink,
            34 => Self::PathRemoveDirectory,
            35 => Self::PathRename,
            36 => Self::PathSymlink,
            37 => Self::PathUnlinkFile,
            38 => Self::PollOneoff,
            39 => Self::ProcExit,
            40 => Self::ProcRaise,
            41 => Self::SchedYield,
            42 => Self::RandomGet,
            43 => Self::SockAccept,
            44 => Self::SockRecv,
            45 => Self::SockSend,
            46 => Self::SockShutdown,
            _ => return None,
        })
    }
}

/// Active WASI Preview 1 execution state bound to one guest module's linear memory.
pub struct WasiPreview1Ctx {
    pub mem_id: u32,
    pub exit_code: Option<i32>,
    fds: BTreeMap<u32, FdEntry>,
    next_fd: u32,
    argv_raw: Option<(Vec<u8>, u32)>,
    env_raw: Option<(Vec<u8>, u32)>,
}

impl WasiPreview1Ctx {
    fn probe_stdio_entry(cap_handle: u32, base_rights: u64) -> FdEntry {
        let mut out = [0u8; 88];
        let mut desc = [0u8; 16];
        desc[8..12].copy_from_slice(&(out.as_mut_ptr() as u32).to_le_bytes());
        desc[12..16].copy_from_slice(&88u32.to_le_bytes());
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_FS_STAT,
            flags: 0,
            handle: cap_handle,
            ptr: desc.as_ptr() as u32,
            len: 16,
            arg: 0,
            user_data: 0,
        });
        let filetype = if cqe.status >= 0 {
            let mode = u32::from_le_bytes(out[28..32].try_into().unwrap());
            mode_to_wasi_filetype(mode)
        } else {
            FILETYPE_UNKNOWN
        };
        let mut rights_base = base_rights;
        if filetype == FILETYPE_REGULAR_FILE {
            rights_base |= RIGHT_FD_SEEK | RIGHT_FD_TELL;
        }
        FdEntry {
            cap_handle,
            filetype,
            fdflags: 0,
            rights_base,
            rights_inheriting: 0,
            offset: 0,
            preopen_path: None,
        }
    }

    pub fn new(preopens: &[PreopenSpec]) -> Self {
        let mut fds = BTreeMap::new();
        let [h_in, h_out, h_err] = proc_stdio_handles();
        if h_in != 0 {
            fds.insert(0, Self::probe_stdio_entry(h_in, RIGHTS_STDIN));
        }
        if h_out != 0 {
            fds.insert(1, Self::probe_stdio_entry(h_out, RIGHTS_STDOUT));
        }
        if h_err != 0 {
            fds.insert(2, Self::probe_stdio_entry(h_err, RIGHTS_STDOUT));
        }

        let mut next_fd = 3u32;
        for po in preopens {
            let rights = if po.readonly {
                RIGHTS_DIR_READONLY
            } else {
                RIGHTS_ALL
            };
            fds.insert(
                next_fd,
                FdEntry {
                    cap_handle: po.cap_handle,
                    filetype: FILETYPE_DIRECTORY,
                    fdflags: 0,
                    rights_base: rights,
                    rights_inheriting: rights,
                    offset: 0,
                    preopen_path: Some(po.guest_path.clone()),
                },
            );
            next_fd += 1;
        }

        Self {
            mem_id: 0,
            exit_code: None,
            fds,
            next_fd,
            argv_raw: None,
            env_raw: None,
        }
    }

    fn alloc_fd(&mut self) -> Result<u32, u16> {
        if self.fds.len() >= MAX_WASI_FDS {
            return Err(ERRNO_MFILE);
        }
        let mut fd = self.next_fd.max(3);
        while self.fds.contains_key(&fd) {
            fd = fd.checked_add(1).ok_or(ERRNO_MFILE)?;
        }
        self.next_fd = fd.saturating_add(1);
        Ok(fd)
    }

    fn read_u32(&self, ptr: u32) -> Result<u32, u16> {
        let mut b = [0u8; 4];
        if !guest_mem_read(self.mem_id, ptr, &mut b) {
            return Err(ERRNO_FAULT);
        }
        Ok(u32::from_le_bytes(b))
    }

    fn write_u32(&self, ptr: u32, v: u32) -> Result<(), u16> {
        if !guest_mem_write(self.mem_id, ptr, &v.to_le_bytes()) {
            return Err(ERRNO_FAULT);
        }
        Ok(())
    }

    fn write_u64(&self, ptr: u32, v: u64) -> Result<(), u16> {
        if !guest_mem_write(self.mem_id, ptr, &v.to_le_bytes()) {
            return Err(ERRNO_FAULT);
        }
        Ok(())
    }

    fn read_path(&self, ptr: u32, len: u32) -> Result<Vec<u8>, u16> {
        let len = len as usize;
        if len == 0 {
            return Err(ERRNO_INVAL);
        }
        if len > MAX_PATH_BYTES {
            return Err(ERRNO_NAMETOOLONG);
        }
        let mut buf = vec![0u8; len];
        if !guest_mem_read(self.mem_id, ptr, &mut buf) {
            return Err(ERRNO_FAULT);
        }
        if buf.contains(&0) {
            return Err(ERRNO_INVAL);
        }
        Ok(buf)
    }

    fn read_iovs(&self, iovs_ptr: u32, iovs_len: u32) -> Result<Vec<(u32, u32)>, u16> {
        let n = iovs_len as usize;
        if n > MAX_IOVS {
            return Err(ERRNO_INVAL);
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u8; n * 8];
        if !guest_mem_read(self.mem_id, iovs_ptr, &mut raw) {
            return Err(ERRNO_FAULT);
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let p = u32::from_le_bytes(raw[i * 8..i * 8 + 4].try_into().unwrap());
            let l = u32::from_le_bytes(raw[i * 8 + 4..i * 8 + 8].try_into().unwrap());
            out.push((p, l));
        }
        Ok(out)
    }

    fn ensure_argv(&mut self) -> &(Vec<u8>, u32) {
        if self.argv_raw.is_none() {
            let data = proc_info_bytes(PROC_INFO_ARGV).unwrap_or_else(|_| (Vec::new(), 0));
            self.argv_raw = Some(data);
        }
        self.argv_raw.as_ref().unwrap()
    }

    fn ensure_env(&mut self) -> &(Vec<u8>, u32) {
        if self.env_raw.is_none() {
            let data = proc_info_bytes(PROC_INFO_ENV).unwrap_or_else(|_| (Vec::new(), 0));
            self.env_raw = Some(data);
        }
        self.env_raw.as_ref().unwrap()
    }

    fn get_fd(&self, fd: u32, req_right: u64) -> Result<&FdEntry, u16> {
        let entry = self.fds.get(&fd).ok_or(ERRNO_BADF)?;
        if req_right != 0 && (entry.rights_base & req_right) != req_right {
            return Err(ERRNO_NOTCAPABLE);
        }
        Ok(entry)
    }

    fn get_dir(&self, fd: u32, req_right: u64) -> Result<&FdEntry, u16> {
        let entry = self.get_fd(fd, req_right)?;
        if entry.filetype != FILETYPE_DIRECTORY {
            return Err(ERRNO_NOTDIR);
        }
        Ok(entry)
    }

    /// Dispatches one WASI Preview 1 import call.
    ///
    /// Returns `Some(errno)` for normal calls, or `None` when `proc_exit`
    /// requests immediate clean termination of the guest module.
    pub fn dispatch(&mut self, func: Preview1Fn, args: &[CoreVal]) -> Option<u16> {
        let a32 = |i: usize| -> Result<u32, u16> {
            args.get(i).map(|v| v.as_i32() as u32).ok_or(ERRNO_INVAL)
        };
        let a64 = |i: usize| -> Result<u64, u16> {
            args.get(i).map(|v| v.as_i64() as u64).ok_or(ERRNO_INVAL)
        };

        if func == Preview1Fn::ProcExit {
            self.exit_code = Some(a32(0).unwrap_or(1) as i32);
            return None;
        }

        let res: Result<(), u16> = (|| -> Result<(), u16> {
            match func {
                Preview1Fn::ArgsSizesGet => self.op_args_sizes_get(a32(0)?, a32(1)?),
                Preview1Fn::ArgsGet => self.op_args_get(a32(0)?, a32(1)?),
                Preview1Fn::EnvironSizesGet => self.op_environ_sizes_get(a32(0)?, a32(1)?),
                Preview1Fn::EnvironGet => self.op_environ_get(a32(0)?, a32(1)?),
                Preview1Fn::ClockResGet => self.op_clock_res_get(a32(0)?, a32(1)?),
                Preview1Fn::ClockTimeGet => self.op_clock_time_get(a32(0)?, a64(1)?, a32(2)?),
                Preview1Fn::FdAdvise => self.op_fd_advise(a32(0)?, a64(1)?, a64(2)?, a32(3)?),
                Preview1Fn::FdAllocate => self.op_fd_allocate(a32(0)?, a64(1)?, a64(2)?),
                Preview1Fn::FdClose => self.op_fd_close(a32(0)?),
                Preview1Fn::FdDatasync => self.op_fd_sync(a32(0)?, true),
                Preview1Fn::FdSync => self.op_fd_sync(a32(0)?, false),
                Preview1Fn::FdFdstatGet => self.op_fd_fdstat_get(a32(0)?, a32(1)?),
                Preview1Fn::FdFdstatSetFlags => {
                    self.op_fd_fdstat_set_flags(a32(0)?, a32(1)? as u16)
                }
                Preview1Fn::FdFdstatSetRights => {
                    self.op_fd_fdstat_set_rights(a32(0)?, a64(1)?, a64(2)?)
                }
                Preview1Fn::FdFilestatGet => self.op_fd_filestat_get(a32(0)?, a32(1)?),
                Preview1Fn::FdFilestatSetSize => self.op_fd_filestat_set_size(a32(0)?, a64(1)?),
                Preview1Fn::FdFilestatSetTimes => {
                    self.op_fd_filestat_set_times(a32(0)?, a64(1)?, a64(2)?, a32(3)? as u16)
                }
                Preview1Fn::FdPread => {
                    self.op_fd_read(a32(0)?, a32(1)?, a32(2)?, Some(a64(3)?), a32(4)?)
                }
                Preview1Fn::FdRead => self.op_fd_read(a32(0)?, a32(1)?, a32(2)?, None, a32(3)?),
                Preview1Fn::FdPwrite => {
                    self.op_fd_write(a32(0)?, a32(1)?, a32(2)?, Some(a64(3)?), a32(4)?)
                }
                Preview1Fn::FdWrite => self.op_fd_write(a32(0)?, a32(1)?, a32(2)?, None, a32(3)?),
                Preview1Fn::FdPrestatGet => self.op_fd_prestat_get(a32(0)?, a32(1)?),
                Preview1Fn::FdPrestatDirName => {
                    self.op_fd_prestat_dir_name(a32(0)?, a32(1)?, a32(2)?)
                }
                Preview1Fn::FdReaddir => {
                    self.op_fd_readdir(a32(0)?, a32(1)?, a32(2)?, a64(3)?, a32(4)?)
                }
                Preview1Fn::FdRenumber => self.op_fd_renumber(a32(0)?, a32(1)?),
                Preview1Fn::FdSeek => {
                    self.op_fd_seek(a32(0)?, a64(1)? as i64, a32(2)? as u8, a32(3)?)
                }
                Preview1Fn::FdTell => self.op_fd_tell(a32(0)?, a32(1)?),
                Preview1Fn::PathCreateDirectory => {
                    self.op_path_create_directory(a32(0)?, a32(1)?, a32(2)?)
                }
                Preview1Fn::PathFilestatGet => {
                    self.op_path_filestat_get(a32(0)?, a32(1)?, a32(2)?, a32(3)?, a32(4)?)
                }
                Preview1Fn::PathFilestatSetTimes => self.op_path_filestat_set_times(
                    a32(0)?,
                    a32(1)?,
                    a32(2)?,
                    a32(3)?,
                    a64(4)?,
                    a64(5)?,
                    a32(6)? as u16,
                ),
                Preview1Fn::PathLink => self.op_path_link(
                    a32(0)?,
                    a32(1)?,
                    a32(2)?,
                    a32(3)?,
                    a32(4)?,
                    a32(5)?,
                    a32(6)?,
                ),
                Preview1Fn::PathOpen => self.op_path_open(
                    a32(0)?,
                    a32(1)?,
                    a32(2)?,
                    a32(3)?,
                    a32(4)? as u16,
                    a64(5)?,
                    a64(6)?,
                    a32(7)? as u16,
                    a32(8)?,
                ),
                Preview1Fn::PathReadlink => {
                    self.op_path_readlink(a32(0)?, a32(1)?, a32(2)?, a32(3)?, a32(4)?, a32(5)?)
                }
                Preview1Fn::PathRemoveDirectory => {
                    self.op_path_unlink(a32(0)?, a32(1)?, a32(2)?, true)
                }
                Preview1Fn::PathUnlinkFile => self.op_path_unlink(a32(0)?, a32(1)?, a32(2)?, false),
                Preview1Fn::PathRename => {
                    self.op_path_rename(a32(0)?, a32(1)?, a32(2)?, a32(3)?, a32(4)?, a32(5)?)
                }
                Preview1Fn::PathSymlink => {
                    self.op_path_symlink(a32(0)?, a32(1)?, a32(2)?, a32(3)?, a32(4)?)
                }
                Preview1Fn::PollOneoff => self.op_poll_oneoff(a32(0)?, a32(1)?, a32(2)?, a32(3)?),
                Preview1Fn::ProcRaise => Err(ERRNO_NOSYS),
                Preview1Fn::SchedYield => {
                    let _ = ring_submit_one(GuestSqe {
                        opcode: OP_TIMEOUT,
                        arg: 0,
                        ..GuestSqe::default()
                    });
                    Ok(())
                }
                Preview1Fn::RandomGet => self.op_random_get(a32(0)?, a32(1)?),
                Preview1Fn::SockAccept => self.op_sock_accept(a32(0)?, a32(1)? as u16, a32(2)?),
                Preview1Fn::SockRecv => {
                    self.op_sock_recv(a32(0)?, a32(1)?, a32(2)?, a32(3)? as u16, a32(4)?, a32(5)?)
                }
                Preview1Fn::SockSend => {
                    self.op_sock_send(a32(0)?, a32(1)?, a32(2)?, a32(3)? as u16, a32(4)?)
                }
                Preview1Fn::SockShutdown => self.op_sock_shutdown(a32(0)?, a32(1)? as u8),
                Preview1Fn::ProcExit => unreachable!(),
            }
        })();
        Some(res.err().unwrap_or(ERRNO_SUCCESS))
    }

    // -----------------------------------------------------------------------
    // Args & Environ
    // -----------------------------------------------------------------------

    fn op_args_sizes_get(&mut self, argc_ptr: u32, buf_size_ptr: u32) -> Result<(), u16> {
        let (buf, count) = self.ensure_argv();
        let len = buf.len() as u32;
        let count = *count;
        self.write_u32(argc_ptr, count)?;
        self.write_u32(buf_size_ptr, len)
    }

    fn op_args_get(&mut self, argv_ptr: u32, buf_ptr: u32) -> Result<(), u16> {
        let raw = self.ensure_argv().0.clone();
        self.write_nul_list(&raw, argv_ptr, buf_ptr)
    }

    fn op_environ_sizes_get(&mut self, count_ptr: u32, buf_size_ptr: u32) -> Result<(), u16> {
        let (buf, count) = self.ensure_env();
        let len = buf.len() as u32;
        let count = *count;
        self.write_u32(count_ptr, count)?;
        self.write_u32(buf_size_ptr, len)
    }

    fn op_environ_get(&mut self, env_ptr: u32, buf_ptr: u32) -> Result<(), u16> {
        let raw = self.ensure_env().0.clone();
        self.write_nul_list(&raw, env_ptr, buf_ptr)
    }

    fn write_nul_list(&self, raw: &[u8], ptr_table: u32, buf_ptr: u32) -> Result<(), u16> {
        if raw.is_empty() {
            return Ok(());
        }
        if !guest_mem_write(self.mem_id, buf_ptr, raw) {
            return Err(ERRNO_FAULT);
        }
        let mut ptrs = Vec::new();
        let mut start = 0usize;
        for (i, &b) in raw.iter().enumerate() {
            if b == 0 {
                let p = buf_ptr.checked_add(start as u32).ok_or(ERRNO_FAULT)?;
                ptrs.extend_from_slice(&p.to_le_bytes());
                start = i + 1;
            }
        }
        if !guest_mem_write(self.mem_id, ptr_table, &ptrs) {
            return Err(ERRNO_FAULT);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Clocks & Random
    // -----------------------------------------------------------------------

    fn op_clock_res_get(&self, id: u32, res_ptr: u32) -> Result<(), u16> {
        let flag = match id {
            CLOCKID_REALTIME => CLOCK_REALTIME_RES,
            CLOCKID_MONOTONIC | CLOCKID_PROCESS_CPUTIME_ID | CLOCKID_THREAD_CPUTIME_ID => {
                CLOCK_MONOTONIC_RES
            }
            _ => return Err(ERRNO_INVAL),
        };
        let ns = clock_read_u64(flag).map_err(cqe_to_wasi_errno)?;
        self.write_u64(res_ptr, ns)
    }

    fn op_clock_time_get(&self, id: u32, _precision: u64, time_ptr: u32) -> Result<(), u16> {
        let flag = match id {
            CLOCKID_REALTIME => CLOCK_REALTIME_NS,
            CLOCKID_MONOTONIC | CLOCKID_PROCESS_CPUTIME_ID | CLOCKID_THREAD_CPUTIME_ID => {
                CLOCK_MONOTONIC_NS
            }
            _ => return Err(ERRNO_INVAL),
        };
        let ns = clock_read_u64(flag).map_err(cqe_to_wasi_errno)?;
        self.write_u64(time_ptr, ns)
    }

    fn op_random_get(&self, buf_ptr: u32, buf_len: u32) -> Result<(), u16> {
        let total = buf_len as usize;
        let mut done = 0usize;
        let mut tmp = vec![0u8; total.min(MAX_RANDOM_BYTES)];
        while done < total {
            let chunk = (total - done).min(MAX_RANDOM_BYTES);
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_RANDOM_BYTES,
                ptr: tmp.as_mut_ptr() as u32,
                len: chunk as u32,
                ..GuestSqe::default()
            });
            if cqe.status < 0 {
                return Err(cqe_to_wasi_errno(cqe));
            }
            let dst = buf_ptr.checked_add(done as u32).ok_or(ERRNO_FAULT)?;
            if !guest_mem_write(self.mem_id, dst, &tmp[..chunk]) {
                return Err(ERRNO_FAULT);
            }
            done += chunk;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // File descriptors & I/O
    // -----------------------------------------------------------------------

    fn op_fd_advise(&self, fd: u32, _off: u64, _len: u64, advice: u32) -> Result<(), u16> {
        if advice > 5 {
            return Err(ERRNO_INVAL);
        }
        let _ = self.get_fd(fd, RIGHT_FD_ADVISE)?;
        Ok(())
    }

    fn op_fd_allocate(&self, fd: u32, offset: u64, len: u64) -> Result<(), u16> {
        let entry = self.get_fd(fd, RIGHT_FD_ALLOCATE)?;
        if entry.filetype != FILETYPE_REGULAR_FILE {
            return Err(ERRNO_INVAL);
        }
        let target = offset.checked_add(len).ok_or(ERRNO_FBIG)?;
        let stat = self.stat_cap(entry.cap_handle, None, false)?;
        let cur_size = u64::from_le_bytes(stat[0..8].try_into().unwrap());
        if target > cur_size {
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_TRUNCATE,
                handle: entry.cap_handle,
                arg: target,
                ..GuestSqe::default()
            });
            if cqe.status < 0 {
                return Err(cqe_to_wasi_errno(cqe));
            }
        }
        Ok(())
    }

    fn op_fd_close(&mut self, fd: u32) -> Result<(), u16> {
        let entry = self.fds.remove(&fd).ok_or(ERRNO_BADF)?;
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_IO_CLOSE,
            handle: entry.cap_handle,
            ..GuestSqe::default()
        });
        if cqe.status < 0 {
            Err(cqe_to_wasi_errno(cqe))
        } else {
            Ok(())
        }
    }

    fn op_fd_sync(&self, fd: u32, datasync: bool) -> Result<(), u16> {
        let right = if datasync {
            RIGHT_FD_DATASYNC
        } else {
            RIGHT_FD_SYNC
        };
        let entry = self.get_fd(fd, right)?;
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_FS_FSYNC,
            flags: if datasync { FS_FSYNC_DATA } else { 0 },
            handle: entry.cap_handle,
            ..GuestSqe::default()
        });
        if cqe.status < 0 {
            Err(cqe_to_wasi_errno(cqe))
        } else {
            Ok(())
        }
    }

    fn op_fd_fdstat_get(&self, fd: u32, stat_ptr: u32) -> Result<(), u16> {
        let entry = self.get_fd(fd, 0)?;
        let mut out = [0u8; 24];
        out[0] = entry.filetype;
        out[2..4].copy_from_slice(&entry.fdflags.to_le_bytes());
        out[8..16].copy_from_slice(&entry.rights_base.to_le_bytes());
        out[16..24].copy_from_slice(&entry.rights_inheriting.to_le_bytes());
        if !guest_mem_write(self.mem_id, stat_ptr, &out) {
            return Err(ERRNO_FAULT);
        }
        Ok(())
    }

    fn op_fd_fdstat_set_flags(&mut self, fd: u32, flags: u16) -> Result<(), u16> {
        if (flags & FDFLAGS_RSYNC) != 0 {
            return Err(ERRNO_NOTSUP);
        }
        let entry = self.fds.get_mut(&fd).ok_or(ERRNO_BADF)?;
        if (entry.rights_base & RIGHT_FD_FDSTAT_SET_FLAGS) == 0 {
            return Err(ERRNO_NOTCAPABLE);
        }
        entry.fdflags = flags;
        Ok(())
    }

    fn op_fd_fdstat_set_rights(
        &mut self,
        fd: u32,
        rights_base: u64,
        rights_inheriting: u64,
    ) -> Result<(), u16> {
        let entry = self.fds.get_mut(&fd).ok_or(ERRNO_BADF)?;
        if (rights_base & !entry.rights_base) != 0
            || (rights_inheriting & !entry.rights_inheriting) != 0
        {
            return Err(ERRNO_NOTCAPABLE);
        }
        entry.rights_base = rights_base;
        entry.rights_inheriting = rights_inheriting;
        Ok(())
    }

    fn stat_cap(
        &self,
        cap_handle: u32,
        path: Option<&[u8]>,
        nofollow: bool,
    ) -> Result<[u8; 88], u16> {
        let mut out = [0u8; 88];
        let (path_ptr, path_len) = match path {
            Some(p) => (p.as_ptr() as u32, p.len() as u32),
            None => (0u32, 0u32),
        };
        let mut desc = [0u8; 16];
        desc[0..4].copy_from_slice(&path_ptr.to_le_bytes());
        desc[4..8].copy_from_slice(&path_len.to_le_bytes());
        desc[8..12].copy_from_slice(&(out.as_mut_ptr() as u32).to_le_bytes());
        desc[12..16].copy_from_slice(&88u32.to_le_bytes());
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_FS_STAT,
            flags: if nofollow { FS_STAT_NOFOLLOW } else { 0 },
            handle: cap_handle,
            ptr: desc.as_ptr() as u32,
            len: 16,
            arg: 0,
            user_data: 0,
        });
        if cqe.status < 0 {
            Err(cqe_to_wasi_errno(cqe))
        } else {
            Ok(out)
        }
    }

    fn op_fd_filestat_get(&self, fd: u32, buf_ptr: u32) -> Result<(), u16> {
        let entry = self.get_fd(fd, RIGHT_FD_FILESTAT_GET)?;
        let filestat = match self.stat_cap(entry.cap_handle, None, false) {
            Ok(raw) => stat88_to_wasi_filestat(&raw),
            Err(_) if fd <= 2 => {
                let mut out = [0u8; 64];
                out[16] = entry.filetype;
                out
            }
            Err(e) => return Err(e),
        };
        if !guest_mem_write(self.mem_id, buf_ptr, &filestat) {
            return Err(ERRNO_FAULT);
        }
        Ok(())
    }

    fn op_fd_filestat_set_size(&self, fd: u32, size: u64) -> Result<(), u16> {
        let entry = self.get_fd(fd, RIGHT_FD_FILESTAT_SET_SIZE)?;
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_FS_TRUNCATE,
            handle: entry.cap_handle,
            arg: size,
            ..GuestSqe::default()
        });
        if cqe.status < 0 {
            Err(cqe_to_wasi_errno(cqe))
        } else {
            Ok(())
        }
    }

    fn encode_utimens(atim: u64, mtim: u64, fst_flags: u16) -> Result<[u8; 32], u16> {
        let atim_set = (fst_flags & FSTFLAGS_ATIM) != 0;
        let atim_now = (fst_flags & FSTFLAGS_ATIM_NOW) != 0;
        let mtim_set = (fst_flags & FSTFLAGS_MTIM) != 0;
        let mtim_now = (fst_flags & FSTFLAGS_MTIM_NOW) != 0;
        if (atim_set && atim_now) || (mtim_set && mtim_now) {
            return Err(ERRNO_INVAL);
        }
        let (a_sec, a_ns): (i64, i64) = if atim_now {
            (0, FS_UTIME_NOW)
        } else if atim_set {
            ((atim / 1_000_000_000) as i64, (atim % 1_000_000_000) as i64)
        } else {
            (0, FS_UTIME_OMIT)
        };
        let (m_sec, m_ns): (i64, i64) = if mtim_now {
            (0, FS_UTIME_NOW)
        } else if mtim_set {
            ((mtim / 1_000_000_000) as i64, (mtim % 1_000_000_000) as i64)
        } else {
            (0, FS_UTIME_OMIT)
        };
        let mut buf = [0u8; 32];
        buf[0..8].copy_from_slice(&a_sec.to_le_bytes());
        buf[8..16].copy_from_slice(&a_ns.to_le_bytes());
        buf[16..24].copy_from_slice(&m_sec.to_le_bytes());
        buf[24..32].copy_from_slice(&m_ns.to_le_bytes());
        Ok(buf)
    }

    fn op_fd_filestat_set_times(
        &self,
        fd: u32,
        atim: u64,
        mtim: u64,
        fst_flags: u16,
    ) -> Result<(), u16> {
        let entry = self.get_fd(fd, RIGHT_FD_FILESTAT_SET_TIMES)?;
        let times = Self::encode_utimens(atim, mtim, fst_flags)?;
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_FS_UTIMENS,
            handle: entry.cap_handle,
            ptr: times.as_ptr() as u32,
            len: 32,
            ..GuestSqe::default()
        });
        if cqe.status < 0 {
            Err(cqe_to_wasi_errno(cqe))
        } else {
            Ok(())
        }
    }

    fn op_fd_read(
        &mut self,
        fd: u32,
        iovs_ptr: u32,
        iovs_len: u32,
        explicit_offset: Option<u64>,
        nread_ptr: u32,
    ) -> Result<(), u16> {
        let req = if explicit_offset.is_some() {
            RIGHT_FD_READ | RIGHT_FD_SEEK
        } else {
            RIGHT_FD_READ
        };
        let (cap_handle, is_reg, cur_off) = {
            let e = self.get_fd(fd, req)?;
            if e.filetype == FILETYPE_DIRECTORY {
                return Err(ERRNO_ISDIR);
            }
            if explicit_offset.is_some() && e.filetype != FILETYPE_REGULAR_FILE {
                return Err(ERRNO_SPIPE);
            }
            (e.cap_handle, e.filetype == FILETYPE_REGULAR_FILE, e.offset)
        };
        let iovs = self.read_iovs(iovs_ptr, iovs_len)?;
        let mut total_read = 0u32;
        let mut off = explicit_offset.unwrap_or(cur_off);

        for (ptr, len) in iovs {
            if len == 0 {
                continue;
            }
            let to_read = (len as usize).min(MAX_IO_CHUNK_BYTES);
            let mut tmp = vec![0u8; to_read];
            let arg = if is_reg { off } else { u64::MAX };
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_READ,
                handle: cap_handle,
                ptr: tmp.as_mut_ptr() as u32,
                len: to_read as u32,
                arg,
                ..GuestSqe::default()
            });
            if cqe.status < 0 {
                if total_read > 0 {
                    break;
                }
                return Err(cqe_to_wasi_errno(cqe));
            }
            let n = cqe.status as usize;
            if n > 0 && !guest_mem_write(self.mem_id, ptr, &tmp[..n]) {
                return Err(ERRNO_FAULT);
            }
            total_read = total_read.saturating_add(n as u32);
            if is_reg {
                off = off.saturating_add(n as u64);
            } else if n > 0 {
                // On pipes/terminals/sockets, return immediately once data arrives
                // so subsequent iovecs cannot deadlock waiting for more input.
                break;
            }
            if n < to_read {
                break;
            }
        }
        if explicit_offset.is_none()
            && is_reg
            && let Some(e) = self.fds.get_mut(&fd)
        {
            e.offset = off;
        }
        self.write_u32(nread_ptr, total_read)
    }

    fn op_fd_write(
        &mut self,
        fd: u32,
        iovs_ptr: u32,
        iovs_len: u32,
        explicit_offset: Option<u64>,
        nwritten_ptr: u32,
    ) -> Result<(), u16> {
        let req = if explicit_offset.is_some() {
            RIGHT_FD_WRITE | RIGHT_FD_SEEK
        } else {
            RIGHT_FD_WRITE
        };
        let (cap_handle, is_reg, is_append, fdflags, cur_off) = {
            let e = self.get_fd(fd, req)?;
            if e.filetype == FILETYPE_DIRECTORY {
                return Err(ERRNO_ISDIR);
            }
            if explicit_offset.is_some() && e.filetype != FILETYPE_REGULAR_FILE {
                return Err(ERRNO_SPIPE);
            }
            (
                e.cap_handle,
                e.filetype == FILETYPE_REGULAR_FILE,
                (e.fdflags & FDFLAGS_APPEND) != 0,
                e.fdflags,
                e.offset,
            )
        };
        let iovs = self.read_iovs(iovs_ptr, iovs_len)?;
        let mut total_written = 0u32;
        let mut off = explicit_offset.unwrap_or(cur_off);

        // Coalesce small iovecs into one write syscall (crucial for Rust/libc stdout).
        let mut combined = Vec::new();
        for &(ptr, len) in &iovs {
            if len == 0 {
                continue;
            }
            let n = (len as usize).min(MAX_IO_CHUNK_BYTES.saturating_sub(combined.len()));
            let start = combined.len();
            combined.resize(start + n, 0);
            if !guest_mem_read(self.mem_id, ptr, &mut combined[start..start + n]) {
                return Err(ERRNO_FAULT);
            }
            if combined.len() >= MAX_IO_CHUNK_BYTES {
                break;
            }
        }
        if !combined.is_empty() {
            let mut append_eof_off: Option<u64> = None;
            let arg = if is_reg && is_append && explicit_offset.is_none() {
                let raw = self.stat_cap(cap_handle, None, false)?;
                let size = u64::from_le_bytes(raw[0..8].try_into().unwrap());
                append_eof_off = Some(size);
                size
            } else if is_reg && !is_append {
                off
            } else {
                u64::MAX
            };
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_WRITE,
                handle: cap_handle,
                ptr: combined.as_ptr() as u32,
                len: combined.len() as u32,
                arg,
                ..GuestSqe::default()
            });
            if cqe.status < 0 {
                return Err(cqe_to_wasi_errno(cqe));
            }
            if is_reg && (fdflags & (FDFLAGS_SYNC | FDFLAGS_DSYNC)) != 0 {
                let sync_flags = if (fdflags & FDFLAGS_SYNC) != 0 {
                    0
                } else {
                    FS_FSYNC_DATA
                };
                let scqe = ring_submit_one(GuestSqe {
                    opcode: OP_FS_FSYNC,
                    flags: sync_flags,
                    handle: cap_handle,
                    ..GuestSqe::default()
                });
                if scqe.status < 0 {
                    return Err(cqe_to_wasi_errno(scqe));
                }
            }
            let n = cqe.status as u32;
            total_written = n;
            if let Some(eof_off) = append_eof_off {
                off = eof_off.saturating_add(u64::from(n));
            } else if is_reg && !is_append {
                off = off.saturating_add(u64::from(n));
            }
        }
        if explicit_offset.is_none()
            && is_reg
            && let Some(e) = self.fds.get_mut(&fd)
        {
            e.offset = off;
        }
        self.write_u32(nwritten_ptr, total_written)
    }

    fn op_fd_prestat_get(&self, fd: u32, buf_ptr: u32) -> Result<(), u16> {
        let entry = self.fds.get(&fd).ok_or(ERRNO_BADF)?;
        let Some(ref path) = entry.preopen_path else {
            return Err(ERRNO_BADF);
        };
        let mut out = [0u8; 8];
        out[0] = PREOPENTYPE_DIR;
        out[4..8].copy_from_slice(&(path.len() as u32).to_le_bytes());
        if !guest_mem_write(self.mem_id, buf_ptr, &out) {
            return Err(ERRNO_FAULT);
        }
        Ok(())
    }

    fn op_fd_prestat_dir_name(&self, fd: u32, path_ptr: u32, path_len: u32) -> Result<(), u16> {
        let entry = self.fds.get(&fd).ok_or(ERRNO_BADF)?;
        let Some(ref path) = entry.preopen_path else {
            return Err(ERRNO_BADF);
        };
        let bytes = path.as_bytes();
        let n = (path_len as usize).min(bytes.len());
        if !guest_mem_write(self.mem_id, path_ptr, &bytes[..n]) {
            return Err(ERRNO_FAULT);
        }
        Ok(())
    }

    fn op_fd_readdir(
        &self,
        fd: u32,
        buf_ptr: u32,
        buf_len: u32,
        cookie: u64,
        bufused_ptr: u32,
    ) -> Result<(), u16> {
        let entry = self.get_dir(fd, RIGHT_FD_READDIR)?;
        let max_out = buf_len as usize;
        if max_out == 0 {
            return self.write_u32(bufused_ptr, 0);
        }
        let mut raw = vec![0u8; max_out.clamp(4096, 64 * 1024)];
        let mut out = Vec::with_capacity(max_out.min(4096));
        let mut cur_cookie = cookie;

        while out.len() < max_out {
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_READDIR,
                handle: entry.cap_handle,
                ptr: raw.as_mut_ptr() as u32,
                len: raw.len() as u32,
                arg: cur_cookie,
                ..GuestSqe::default()
            });
            if cqe.status == RING_EBUFFER_TOO_SMALL {
                let needed = (cqe.aux as usize).max(raw.len().saturating_mul(2));
                if needed > MAX_IO_CHUNK_BYTES || raw.len() >= MAX_IO_CHUNK_BYTES {
                    return Err(ERRNO_NAMETOOLONG);
                }
                raw.resize(needed.min(MAX_IO_CHUNK_BYTES), 0);
                continue;
            }
            if cqe.status < 0 {
                return Err(cqe_to_wasi_errno(cqe));
            }
            let n_raw = cqe.status as usize;
            if n_raw == 0 {
                break;
            }
            let mut pos = 0usize;
            let mut progressed = false;
            while pos + 20 <= n_raw && out.len() < max_out {
                let d_type = raw[pos];
                let name_len = u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]) as usize;
                let ino = u64::from_le_bytes(raw[pos + 4..pos + 12].try_into().unwrap());
                let next_cookie = u64::from_le_bytes(raw[pos + 12..pos + 20].try_into().unwrap());
                pos += 20;
                if pos + name_len > n_raw {
                    break;
                }
                let name = &raw[pos..pos + name_len];
                pos += name_len;
                cur_cookie = next_cookie;
                progressed = true;

                // WASI dirent: 24-byte header + name bytes (may be truncated at `max_out`).
                let mut hdr = [0u8; 24];
                hdr[0..8].copy_from_slice(&next_cookie.to_le_bytes());
                hdr[8..16].copy_from_slice(&ino.to_le_bytes());
                hdr[16..20].copy_from_slice(&(name_len as u32).to_le_bytes());
                hdr[20] = dtype_to_wasi_filetype(d_type);

                let rem = max_out - out.len();
                if rem <= 24 {
                    out.extend_from_slice(&hdr[..rem]);
                    break;
                }
                out.extend_from_slice(&hdr);
                let name_take = (max_out - out.len()).min(name.len());
                out.extend_from_slice(&name[..name_take]);
            }
            if !progressed {
                break;
            }
        }
        if !out.is_empty() && !guest_mem_write(self.mem_id, buf_ptr, &out) {
            return Err(ERRNO_FAULT);
        }
        self.write_u32(bufused_ptr, out.len() as u32)
    }

    fn op_fd_renumber(&mut self, from: u32, to: u32) -> Result<(), u16> {
        if !self.fds.contains_key(&from) || !self.fds.contains_key(&to) {
            return Err(ERRNO_BADF);
        }
        if from == to {
            return Ok(());
        }
        let entry = self.fds.remove(&from).ok_or(ERRNO_BADF)?;
        if let Some(old_to) = self.fds.insert(to, entry) {
            let _ = ring_submit_one(GuestSqe {
                opcode: OP_IO_CLOSE,
                handle: old_to.cap_handle,
                ..GuestSqe::default()
            });
        }
        Ok(())
    }

    fn op_fd_seek(
        &mut self,
        fd: u32,
        offset: i64,
        whence: u8,
        newoffset_ptr: u32,
    ) -> Result<(), u16> {
        let req = if offset == 0 && whence == WHENCE_CUR {
            RIGHT_FD_TELL
        } else {
            RIGHT_FD_SEEK
        };
        let (cap_handle, cur_off) = {
            let entry = self.get_fd(fd, req)?;
            if entry.filetype != FILETYPE_REGULAR_FILE {
                return Err(ERRNO_SPIPE);
            }
            (entry.cap_handle, entry.offset)
        };
        let base: i64 = match whence {
            WHENCE_SET => 0,
            WHENCE_CUR => i64::try_from(cur_off).map_err(|_| ERRNO_INVAL)?,
            WHENCE_END => {
                let raw = self.stat_cap(cap_handle, None, false)?;
                let size = u64::from_le_bytes(raw[0..8].try_into().unwrap());
                i64::try_from(size).map_err(|_| ERRNO_INVAL)?
            }
            _ => return Err(ERRNO_INVAL),
        };
        let next = base.checked_add(offset).ok_or(ERRNO_INVAL)?;
        if next < 0 {
            return Err(ERRNO_INVAL);
        }
        let next_u64 = next as u64;
        if let Some(entry) = self.fds.get_mut(&fd) {
            entry.offset = next_u64;
        }
        self.write_u64(newoffset_ptr, next_u64)
    }

    fn op_fd_tell(&mut self, fd: u32, offset_ptr: u32) -> Result<(), u16> {
        let entry = self.get_fd(fd, RIGHT_FD_TELL)?;
        if entry.filetype != FILETYPE_REGULAR_FILE {
            return Err(ERRNO_SPIPE);
        }
        self.write_u64(offset_ptr, entry.offset)
    }

    // -----------------------------------------------------------------------
    // Path operations
    // -----------------------------------------------------------------------

    fn op_path_create_directory(&self, fd: u32, path_ptr: u32, path_len: u32) -> Result<(), u16> {
        let dir = self.get_dir(fd, RIGHT_PATH_CREATE_DIRECTORY)?;
        let path = self.read_path(path_ptr, path_len)?;
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_FS_MKDIR,
            handle: dir.cap_handle,
            ptr: path.as_ptr() as u32,
            len: path.len() as u32,
            arg: 0o777,
            ..GuestSqe::default()
        });
        if cqe.status < 0 {
            Err(cqe_to_wasi_errno(cqe))
        } else {
            Ok(())
        }
    }

    fn op_path_filestat_get(
        &self,
        fd: u32,
        flags: u32,
        path_ptr: u32,
        path_len: u32,
        buf_ptr: u32,
    ) -> Result<(), u16> {
        let dir = self.get_dir(fd, RIGHT_PATH_FILESTAT_GET)?;
        let path = self.read_path(path_ptr, path_len)?;
        let nofollow = (flags & LOOKUPFLAGS_SYMLINK_FOLLOW) == 0;
        let raw = self.stat_cap(dir.cap_handle, Some(&path), nofollow)?;
        let filestat = stat88_to_wasi_filestat(&raw);
        if !guest_mem_write(self.mem_id, buf_ptr, &filestat) {
            return Err(ERRNO_FAULT);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn op_path_filestat_set_times(
        &self,
        fd: u32,
        flags: u32,
        path_ptr: u32,
        path_len: u32,
        atim: u64,
        mtim: u64,
        fst_flags: u16,
    ) -> Result<(), u16> {
        let dir = self.get_dir(fd, RIGHT_PATH_FILESTAT_SET_TIMES)?;
        let path = self.read_path(path_ptr, path_len)?;
        let times = Self::encode_utimens(atim, mtim, fst_flags)?;
        let mut payload = Vec::with_capacity(32 + path.len());
        payload.extend_from_slice(&times);
        payload.extend_from_slice(&path);
        let nofollow = (flags & LOOKUPFLAGS_SYMLINK_FOLLOW) == 0;
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_FS_UTIMENS,
            flags: if nofollow { FS_STAT_NOFOLLOW } else { 0 },
            handle: dir.cap_handle,
            ptr: payload.as_ptr() as u32,
            len: payload.len() as u32,
            ..GuestSqe::default()
        });
        if cqe.status < 0 {
            Err(cqe_to_wasi_errno(cqe))
        } else {
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn op_path_link(
        &self,
        old_fd: u32,
        old_flags: u32,
        old_path_ptr: u32,
        old_path_len: u32,
        new_fd: u32,
        new_path_ptr: u32,
        new_path_len: u32,
    ) -> Result<(), u16> {
        let old_dir = self.get_dir(old_fd, RIGHT_PATH_LINK_SOURCE)?;
        let new_dir = self.get_dir(new_fd, RIGHT_PATH_LINK_TARGET)?;
        let old_path = self.read_path(old_path_ptr, old_path_len)?;
        let new_path = self.read_path(new_path_ptr, new_path_len)?;
        let mut desc = [0u8; 16];
        desc[0..4].copy_from_slice(&(old_path.as_ptr() as u32).to_le_bytes());
        desc[4..8].copy_from_slice(&(old_path.len() as u32).to_le_bytes());
        desc[8..12].copy_from_slice(&(new_path.as_ptr() as u32).to_le_bytes());
        desc[12..16].copy_from_slice(&(new_path.len() as u32).to_le_bytes());
        let follow = (old_flags & LOOKUPFLAGS_SYMLINK_FOLLOW) != 0;
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_FS_LINK,
            flags: if follow { FS_LINK_FOLLOW } else { 0 },
            handle: old_dir.cap_handle,
            ptr: desc.as_ptr() as u32,
            len: 16,
            arg: u64::from(new_dir.cap_handle),
            user_data: 0,
        });
        if cqe.status < 0 {
            Err(cqe_to_wasi_errno(cqe))
        } else {
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn op_path_open(
        &mut self,
        fd: u32,
        dirflags: u32,
        path_ptr: u32,
        path_len: u32,
        oflags: u16,
        fs_rights_base: u64,
        fs_rights_inheriting: u64,
        fdflags: u16,
        opened_fd_ptr: u32,
    ) -> Result<(), u16> {
        let (dir_cap, dir_inheriting) = {
            let mut req = RIGHT_PATH_OPEN;
            if (oflags & OFLAGS_CREAT) != 0 {
                req |= RIGHT_PATH_CREATE_FILE;
            }
            if (oflags & OFLAGS_TRUNC) != 0 {
                req |= RIGHT_PATH_FILESTAT_SET_SIZE;
            }
            let d = self.get_dir(fd, req)?;
            (d.cap_handle, d.rights_inheriting)
        };
        let path = self.read_path(path_ptr, path_len)?;

        if (fdflags & FDFLAGS_RSYNC) != 0 {
            return Err(ERRNO_NOTSUP);
        }
        let eff_base = fs_rights_base & dir_inheriting;
        let eff_inh = fs_rights_inheriting & dir_inheriting;

        let want_dir = (oflags & OFLAGS_DIRECTORY) != 0;
        let want_write = !want_dir
            && ((eff_base & (RIGHT_FD_WRITE | RIGHT_FD_ALLOCATE | RIGHT_FD_FILESTAT_SET_SIZE))
                != 0
                || (oflags & (OFLAGS_CREAT | OFLAGS_TRUNC)) != 0
                || (fdflags & FDFLAGS_APPEND) != 0);
        let want_read =
            (eff_base & (RIGHT_FD_READ | RIGHT_FD_READDIR)) != 0 || (!want_write && !want_dir);

        let mut open_flags = 0u16;
        if want_dir {
            open_flags |= FS_OPEN_DIRECTORY;
        } else {
            if want_read {
                open_flags |= FS_OPEN_READ;
            }
            if want_write {
                open_flags |= FS_OPEN_WRITE;
            }
            if (oflags & OFLAGS_CREAT) != 0 {
                open_flags |= FS_OPEN_CREATE;
            }
            if (oflags & OFLAGS_TRUNC) != 0 {
                open_flags |= FS_OPEN_TRUNC;
            }
            if (oflags & OFLAGS_EXCL) != 0 {
                open_flags |= FS_OPEN_EXCL;
            }
            if (fdflags & FDFLAGS_APPEND) != 0 {
                open_flags |= FS_OPEN_APPEND;
            }
        }
        if (dirflags & LOOKUPFLAGS_SYMLINK_FOLLOW) == 0 {
            open_flags |= FS_OPEN_NOFOLLOW;
        }

        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_FS_OPENAT,
            flags: open_flags,
            handle: dir_cap,
            ptr: path.as_ptr() as u32,
            len: path.len() as u32,
            arg: 0o666,
            user_data: 0,
        });
        if cqe.status < 0 {
            return Err(cqe_to_wasi_errno(cqe));
        }
        let new_cap = cqe.aux;

        let filetype = if want_dir {
            FILETYPE_DIRECTORY
        } else {
            match self.stat_cap(new_cap, None, false) {
                Ok(raw) => {
                    mode_to_wasi_filetype(u32::from_le_bytes(raw[28..32].try_into().unwrap()))
                }
                Err(_) => FILETYPE_REGULAR_FILE,
            }
        };

        let new_fd = match self.alloc_fd() {
            Ok(f) => f,
            Err(e) => {
                let _ = ring_submit_one(GuestSqe {
                    opcode: OP_IO_CLOSE,
                    handle: new_cap,
                    ..GuestSqe::default()
                });
                return Err(e);
            }
        };

        self.fds.insert(
            new_fd,
            FdEntry {
                cap_handle: new_cap,
                filetype,
                fdflags,
                rights_base: eff_base,
                rights_inheriting: eff_inh,
                offset: 0,
                preopen_path: None,
            },
        );
        self.write_u32(opened_fd_ptr, new_fd)
    }

    fn op_path_readlink(
        &self,
        fd: u32,
        path_ptr: u32,
        path_len: u32,
        buf_ptr: u32,
        buf_len: u32,
        bufused_ptr: u32,
    ) -> Result<(), u16> {
        let dir = self.get_dir(fd, RIGHT_PATH_READLINK)?;
        let path = self.read_path(path_ptr, path_len)?;
        let cap = (buf_len as usize).min(MAX_PATH_BYTES);
        let mut out = vec![0u8; cap.max(1)];
        let mut desc = [0u8; 16];
        desc[0..4].copy_from_slice(&(path.as_ptr() as u32).to_le_bytes());
        desc[4..8].copy_from_slice(&(path.len() as u32).to_le_bytes());
        desc[8..12].copy_from_slice(&(out.as_mut_ptr() as u32).to_le_bytes());
        desc[12..16].copy_from_slice(&(cap as u32).to_le_bytes());
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_FS_READLINK,
            handle: dir.cap_handle,
            ptr: desc.as_ptr() as u32,
            len: 16,
            ..GuestSqe::default()
        });
        if cqe.status < 0 {
            return Err(cqe_to_wasi_errno(cqe));
        }
        let n = (cqe.status as usize).min(cap);
        if n > 0 && !guest_mem_write(self.mem_id, buf_ptr, &out[..n]) {
            return Err(ERRNO_FAULT);
        }
        self.write_u32(bufused_ptr, n as u32)
    }

    fn op_path_unlink(
        &self,
        fd: u32,
        path_ptr: u32,
        path_len: u32,
        is_dir: bool,
    ) -> Result<(), u16> {
        let right = if is_dir {
            RIGHT_PATH_REMOVE_DIRECTORY
        } else {
            RIGHT_PATH_UNLINK_FILE
        };
        let dir = self.get_dir(fd, right)?;
        let path = self.read_path(path_ptr, path_len)?;
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_FS_UNLINK,
            flags: if is_dir { FS_UNLINK_DIR } else { 0 },
            handle: dir.cap_handle,
            ptr: path.as_ptr() as u32,
            len: path.len() as u32,
            ..GuestSqe::default()
        });
        if cqe.status < 0 {
            Err(cqe_to_wasi_errno(cqe))
        } else {
            Ok(())
        }
    }

    fn op_path_rename(
        &self,
        old_fd: u32,
        old_path_ptr: u32,
        old_path_len: u32,
        new_fd: u32,
        new_path_ptr: u32,
        new_path_len: u32,
    ) -> Result<(), u16> {
        let old_dir = self.get_dir(old_fd, RIGHT_PATH_RENAME_SOURCE)?;
        let new_dir = self.get_dir(new_fd, RIGHT_PATH_RENAME_TARGET)?;
        let old_path = self.read_path(old_path_ptr, old_path_len)?;
        let new_path = self.read_path(new_path_ptr, new_path_len)?;
        let mut desc = [0u8; 16];
        desc[0..4].copy_from_slice(&(old_path.as_ptr() as u32).to_le_bytes());
        desc[4..8].copy_from_slice(&(old_path.len() as u32).to_le_bytes());
        desc[8..12].copy_from_slice(&(new_path.as_ptr() as u32).to_le_bytes());
        desc[12..16].copy_from_slice(&(new_path.len() as u32).to_le_bytes());
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_FS_RENAME,
            flags: 0,
            handle: old_dir.cap_handle,
            ptr: desc.as_ptr() as u32,
            len: 16,
            arg: u64::from(new_dir.cap_handle),
            user_data: 0,
        });
        if cqe.status < 0 {
            Err(cqe_to_wasi_errno(cqe))
        } else {
            Ok(())
        }
    }

    fn op_path_symlink(
        &self,
        old_path_ptr: u32,
        old_path_len: u32,
        fd: u32,
        new_path_ptr: u32,
        new_path_len: u32,
    ) -> Result<(), u16> {
        let dir = self.get_dir(fd, RIGHT_PATH_SYMLINK)?;
        let target = self.read_path(old_path_ptr, old_path_len)?;
        if target.starts_with(b"/") {
            return Err(ERRNO_NOTCAPABLE);
        }
        let linkpath = self.read_path(new_path_ptr, new_path_len)?;
        let mut desc = [0u8; 16];
        desc[0..4].copy_from_slice(&(target.as_ptr() as u32).to_le_bytes());
        desc[4..8].copy_from_slice(&(target.len() as u32).to_le_bytes());
        desc[8..12].copy_from_slice(&(linkpath.as_ptr() as u32).to_le_bytes());
        desc[12..16].copy_from_slice(&(linkpath.len() as u32).to_le_bytes());
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_FS_SYMLINK,
            handle: dir.cap_handle,
            ptr: desc.as_ptr() as u32,
            len: 16,
            ..GuestSqe::default()
        });
        if cqe.status < 0 {
            Err(cqe_to_wasi_errno(cqe))
        } else {
            Ok(())
        }
    }

    // -----------------------------------------------------------------------
    // poll_oneoff (multiplexed OP_TIMEOUT + OP_IO_POLL)
    // -----------------------------------------------------------------------

    fn op_poll_oneoff(
        &self,
        in_ptr: u32,
        out_ptr: u32,
        nsubscriptions: u32,
        nevents_ptr: u32,
    ) -> Result<(), u16> {
        let n = nsubscriptions as usize;
        if n == 0 || n > MAX_POLL_SUBS {
            return Err(ERRNO_INVAL);
        }
        let mut raw_subs = vec![0u8; n * 48];
        if !guest_mem_read(self.mem_id, in_ptr, &mut raw_subs) {
            return Err(ERRNO_FAULT);
        }

        let mut immediate_events: Vec<[u8; 32]> = Vec::new();
        let mut sqes: Vec<GuestSqe> = Vec::new();
        let mut meta: Vec<(u64, u8)> = Vec::new(); // (wasi_userdata, eventtype)

        for i in 0..n {
            let s = &raw_subs[i * 48..(i + 1) * 48];
            let userdata = u64::from_le_bytes(s[0..8].try_into().unwrap());
            let tag = s[8];
            match tag {
                EVENTTYPE_CLOCK => {
                    let clock_id = u32::from_le_bytes(s[16..20].try_into().unwrap());
                    let timeout = u64::from_le_bytes(s[24..32].try_into().unwrap());
                    let flags = u16::from_le_bytes(s[40..42].try_into().unwrap());
                    let clk_flag = match clock_id {
                        CLOCKID_REALTIME => CLOCK_REALTIME_NS,
                        CLOCKID_MONOTONIC
                        | CLOCKID_PROCESS_CPUTIME_ID
                        | CLOCKID_THREAD_CPUTIME_ID => CLOCK_MONOTONIC_NS,
                        _ => {
                            immediate_events.push(encode_wasi_event(
                                userdata,
                                ERRNO_INVAL,
                                EVENTTYPE_CLOCK,
                                0,
                                0,
                            ));
                            continue;
                        }
                    };
                    let rel_ns = if (flags & SUBCLOCKFLAGS_ABSTIME) != 0 {
                        let now = clock_read_u64(clk_flag).unwrap_or(0);
                        timeout.saturating_sub(now)
                    } else {
                        timeout
                    };
                    let idx = meta.len() as u64 + 1;
                    meta.push((userdata, EVENTTYPE_CLOCK));
                    sqes.push(GuestSqe {
                        opcode: OP_TIMEOUT,
                        arg: rel_ns,
                        user_data: idx,
                        ..GuestSqe::default()
                    });
                }
                EVENTTYPE_FD_READ | EVENTTYPE_FD_WRITE => {
                    let fd = u32::from_le_bytes(s[16..20].try_into().unwrap());
                    let req = RIGHT_POLL_FD_READWRITE
                        | if tag == EVENTTYPE_FD_READ {
                            RIGHT_FD_READ
                        } else {
                            RIGHT_FD_WRITE
                        };
                    match self.get_fd(fd, req) {
                        Ok(entry) if entry.filetype == FILETYPE_REGULAR_FILE => {
                            // Regular files are always immediately ready for read/write.
                            immediate_events.push(encode_wasi_event(
                                userdata,
                                ERRNO_SUCCESS,
                                tag,
                                1,
                                0,
                            ));
                        }
                        Ok(entry) => {
                            let mask = if tag == EVENTTYPE_FD_READ {
                                IO_POLL_IN | IO_POLL_HUP | IO_POLL_RDHUP | IO_POLL_ERR
                            } else {
                                IO_POLL_OUT | IO_POLL_HUP | IO_POLL_ERR
                            };
                            let idx = meta.len() as u64 + 1;
                            meta.push((userdata, tag));
                            sqes.push(GuestSqe {
                                opcode: OP_IO_POLL,
                                flags: mask,
                                handle: entry.cap_handle,
                                user_data: idx,
                                ..GuestSqe::default()
                            });
                        }
                        Err(e) => {
                            immediate_events.push(encode_wasi_event(userdata, e, tag, 0, 0));
                        }
                    }
                }
                _ => return Err(ERRNO_INVAL),
            }
        }

        let mut events = immediate_events;
        if events.is_empty() && !sqes.is_empty() {
            let mut cqes = vec![GuestCqe::default(); sqes.len()];
            let got = ring_enter(&sqes, &mut cqes, 1);
            if got < 0 {
                return Err(ERRNO_IO);
            }
            let got = got as usize;
            let mut completed_ids = vec![false; sqes.len()];
            for cqe in &cqes[..got] {
                if cqe.user_data >= 1 && (cqe.user_data as usize) <= meta.len() {
                    let slot = (cqe.user_data - 1) as usize;
                    completed_ids[slot] = true;
                    let (wasi_ud, ev_type) = meta[slot];
                    let err = if cqe.status < 0 {
                        cqe_to_wasi_errno(*cqe)
                    } else {
                        ERRNO_SUCCESS
                    };
                    let rwflags = if ev_type != EVENTTYPE_CLOCK
                        && (cqe.aux & ((IO_POLL_HUP | IO_POLL_RDHUP) as u32)) != 0
                    {
                        EVENTRWFLAGS_FD_READWRITE_HANGUP
                    } else {
                        0
                    };
                    events.push(encode_wasi_event(wasi_ud, err, ev_type, 1, rwflags));
                }
            }
            // Cancel and reap all remaining in-flight subscriptions so none leak into later calls.
            let mut cancel_sqes = Vec::new();
            for (slot, &done) in completed_ids.iter().enumerate() {
                if !done {
                    cancel_sqes.push(GuestSqe {
                        opcode: OP_CANCEL,
                        arg: (slot + 1) as u64,
                        user_data: 0x8000_0000 + slot as u64,
                        ..GuestSqe::default()
                    });
                }
            }
            if !cancel_sqes.is_empty() {
                let mut drain_cqes = vec![GuestCqe::default(); cancel_sqes.len() * 2 + 4];
                let _ = ring_enter(&cancel_sqes, &mut drain_cqes, cancel_sqes.len() as u32);
                // Reap any remaining cancelled CQEs until all `sqes.len()` original ops settle.
                let mut remaining = completed_ids.iter().filter(|&&d| !d).count();
                for c in &drain_cqes {
                    if c.user_data >= 1 && (c.user_data as usize) <= meta.len() {
                        let slot = (c.user_data - 1) as usize;
                        if !completed_ids[slot] {
                            completed_ids[slot] = true;
                            remaining = remaining.saturating_sub(1);
                        }
                    }
                }
                while remaining > 0 {
                    let k = ring_enter(&[], &mut drain_cqes, 1);
                    if k <= 0 {
                        break;
                    }
                    for c in &drain_cqes[..k as usize] {
                        if c.user_data >= 1 && (c.user_data as usize) <= meta.len() {
                            let slot = (c.user_data - 1) as usize;
                            if !completed_ids[slot] {
                                completed_ids[slot] = true;
                                remaining = remaining.saturating_sub(1);
                            }
                        }
                    }
                }
            }
        }

        let mut flat = Vec::with_capacity(events.len() * 32);
        for ev in &events {
            flat.extend_from_slice(ev);
        }
        if !flat.is_empty() && !guest_mem_write(self.mem_id, out_ptr, &flat) {
            return Err(ERRNO_FAULT);
        }
        self.write_u32(nevents_ptr, events.len() as u32)
    }

    // -----------------------------------------------------------------------
    // Sockets
    // -----------------------------------------------------------------------

    fn op_sock_accept(&mut self, fd: u32, fdflags: u16, ro_fd_ptr: u32) -> Result<(), u16> {
        let cap_handle = {
            let e = self.get_fd(fd, RIGHT_SOCK_ACCEPT)?;
            if e.filetype != FILETYPE_SOCKET_STREAM {
                return Err(ERRNO_NOTSOCK);
            }
            e.cap_handle
        };
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_NET_ACCEPT,
            handle: cap_handle,
            ..GuestSqe::default()
        });
        if cqe.status < 0 {
            return Err(cqe_to_wasi_errno(cqe));
        }
        let client_cap = cqe.aux;
        let new_fd = match self.alloc_fd() {
            Ok(f) => f,
            Err(e) => {
                let _ = ring_submit_one(GuestSqe {
                    opcode: OP_IO_CLOSE,
                    handle: client_cap,
                    ..GuestSqe::default()
                });
                return Err(e);
            }
        };
        self.fds.insert(
            new_fd,
            FdEntry {
                cap_handle: client_cap,
                filetype: FILETYPE_SOCKET_STREAM,
                fdflags,
                rights_base: RIGHT_FD_READ
                    | RIGHT_FD_WRITE
                    | RIGHT_POLL_FD_READWRITE
                    | RIGHT_SOCK_SHUTDOWN,
                rights_inheriting: 0,
                offset: 0,
                preopen_path: None,
            },
        );
        self.write_u32(ro_fd_ptr, new_fd)
    }

    fn op_sock_recv(
        &self,
        fd: u32,
        ri_data_ptr: u32,
        ri_data_len: u32,
        _ri_flags: u16,
        ro_datalen_ptr: u32,
        ro_flags_ptr: u32,
    ) -> Result<(), u16> {
        let entry = self.get_fd(fd, RIGHT_FD_READ)?;
        if entry.filetype != FILETYPE_SOCKET_STREAM && entry.filetype != FILETYPE_SOCKET_DGRAM {
            return Err(ERRNO_NOTSOCK);
        }
        let iovs = self.read_iovs(ri_data_ptr, ri_data_len)?;
        let mut total = 0u32;
        for (ptr, len) in iovs {
            if len == 0 {
                continue;
            }
            let cap = (len as usize).min(MAX_IO_CHUNK_BYTES);
            let mut buf = vec![0u8; cap];
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_NET_RECV,
                handle: entry.cap_handle,
                ptr: buf.as_mut_ptr() as u32,
                len: cap as u32,
                ..GuestSqe::default()
            });
            if cqe.status < 0 {
                if total > 0 {
                    break;
                }
                return Err(cqe_to_wasi_errno(cqe));
            }
            let n = cqe.status as usize;
            if n > 0 && !guest_mem_write(self.mem_id, ptr, &buf[..n]) {
                return Err(ERRNO_FAULT);
            }
            total = total.saturating_add(n as u32);
            break;
        }
        self.write_u32(ro_datalen_ptr, total)?;
        if !guest_mem_write(self.mem_id, ro_flags_ptr, &0u16.to_le_bytes()) {
            return Err(ERRNO_FAULT);
        }
        Ok(())
    }

    fn op_sock_send(
        &self,
        fd: u32,
        si_data_ptr: u32,
        si_data_len: u32,
        _si_flags: u16,
        ro_datalen_ptr: u32,
    ) -> Result<(), u16> {
        let entry = self.get_fd(fd, RIGHT_FD_WRITE)?;
        if entry.filetype != FILETYPE_SOCKET_STREAM && entry.filetype != FILETYPE_SOCKET_DGRAM {
            return Err(ERRNO_NOTSOCK);
        }
        let iovs = self.read_iovs(si_data_ptr, si_data_len)?;
        let mut combined = Vec::new();
        for (ptr, len) in iovs {
            if len == 0 {
                continue;
            }
            let n = (len as usize).min(MAX_IO_CHUNK_BYTES.saturating_sub(combined.len()));
            let start = combined.len();
            combined.resize(start + n, 0);
            if !guest_mem_read(self.mem_id, ptr, &mut combined[start..start + n]) {
                return Err(ERRNO_FAULT);
            }
            if combined.len() >= MAX_IO_CHUNK_BYTES {
                break;
            }
        }
        let sent = if combined.is_empty() {
            0
        } else {
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_NET_SEND,
                handle: entry.cap_handle,
                ptr: combined.as_ptr() as u32,
                len: combined.len() as u32,
                ..GuestSqe::default()
            });
            if cqe.status < 0 {
                return Err(cqe_to_wasi_errno(cqe));
            }
            cqe.status as u32
        };
        self.write_u32(ro_datalen_ptr, sent)
    }

    fn op_sock_shutdown(&self, fd: u32, how: u8) -> Result<(), u16> {
        let entry = self.get_fd(fd, RIGHT_SOCK_SHUTDOWN)?;
        if entry.filetype != FILETYPE_SOCKET_STREAM && entry.filetype != FILETYPE_SOCKET_DGRAM {
            return Err(ERRNO_NOTSOCK);
        }
        let flags = match how {
            SDFLAGS_RD => NET_SHUT_RD,
            SDFLAGS_WR => NET_SHUT_WR,
            x if x == (SDFLAGS_RD | SDFLAGS_WR) => NET_SHUT_RDWR,
            _ => return Err(ERRNO_INVAL),
        };
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_NET_SHUTDOWN,
            flags,
            handle: entry.cap_handle,
            ..GuestSqe::default()
        });
        if cqe.status < 0 {
            Err(cqe_to_wasi_errno(cqe))
        } else {
            Ok(())
        }
    }
}

fn encode_wasi_event(
    userdata: u64,
    error: u16,
    ev_type: u8,
    nbytes: u64,
    rwflags: u16,
) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&userdata.to_le_bytes());
    out[8..10].copy_from_slice(&error.to_le_bytes());
    out[10] = ev_type;
    out[16..24].copy_from_slice(&nbytes.to_le_bytes());
    out[24..26].copy_from_slice(&rwflags.to_le_bytes());
    out
}

/// Helper to build a `WASM_CTL_INSTANTIATE` positional import request for a
/// Preview 1 guest module, binding every `"wasi_snapshot_preview1"` import to
/// `kind = 1` trampoline callback IDs `Preview1Fn as u32`.
pub fn build_preview1_instantiate_req(
    meta: &crate::core_scan::CoreModuleMeta,
) -> Result<Vec<u8>, String> {
    let mut req = Vec::with_capacity(64 + meta.imports.len() * 32);
    req.extend_from_slice(&(meta.imports.len() as u32).to_le_bytes());
    for imp in &meta.imports {
        if imp.module != "wasi_snapshot_preview1" {
            return Err(format!(
                "unsupported WASI 0.1 import module `{}` (`{}`)",
                imp.module, imp.name
            ));
        }
        if imp.kind != 0x00 {
            return Err(format!(
                "non-function import `wasi_snapshot_preview1::{}`",
                imp.name
            ));
        }
        let Some(pfn) = Preview1Fn::from_name(&imp.name) else {
            return Err(format!(
                "unknown WASI 0.1 import `wasi_snapshot_preview1::{}`",
                imp.name
            ));
        };
        req.extend_from_slice(&(imp.module.len() as u32).to_le_bytes());
        req.extend_from_slice(imp.module.as_bytes());
        req.extend_from_slice(&(imp.name.len() as u32).to_le_bytes());
        req.extend_from_slice(imp.name.as_bytes());
        req.extend_from_slice(&[1u8, 0, 0, 0]); // kind = 1 (re-entrant trampoline)
        req.extend_from_slice(&(pfn as u32).to_le_bytes());
    }
    Ok(req)
}

/// Parses the `PreopenSpec` table from a `wasi_run` boot payload cursor.
pub fn read_boot_u32(bytes: &[u8], pos: &mut usize) -> Option<u32> {
    let end = pos.checked_add(4)?;
    let v = u32::from_le_bytes(bytes.get(*pos..end)?.try_into().ok()?);
    *pos = end;
    Some(v)
}

pub fn read_boot_bytes<'a>(bytes: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    let len = read_boot_u32(bytes, pos)? as usize;
    let end = pos.checked_add(len)?;
    let s = bytes.get(*pos..end)?;
    *pos = end;
    Some(s)
}

pub fn read_boot_str(bytes: &[u8], pos: &mut usize) -> Option<String> {
    core::str::from_utf8(read_boot_bytes(bytes, pos)?)
        .ok()
        .map(str::to_owned)
}

#[allow(dead_code)]
fn _keep_read_u32_used(ctx: &WasiPreview1Ctx) {
    let _ = ctx.read_u32(0);
}
