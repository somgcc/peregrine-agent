//! Windows only: ending a command together with everything it started, and
//! reading output in the system's legacy encoding.
//!
//! Four calls from kernel32 do not justify a bindings crate.

use std::ffi::c_void;
use std::io;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};

/// A job object around a process tree. Kills the tree when dropped. (Unix
/// uses a process group for the same thing.)
pub struct Job {
    _handle: OwnedHandle,
}

#[repr(C)]
#[derive(Default)]
struct BasicLimits {
    process_time: i64,
    job_time: i64,
    flags: u32,
    min_working_set: usize,
    max_working_set: usize,
    active_processes: u32,
    affinity: usize,
    priority: u32,
    scheduling: u32,
}

/// JOBOBJECT_EXTENDED_LIMIT_INFORMATION
#[repr(C)]
#[derive(Default)]
struct ExtendedLimits {
    basic: BasicLimits,
    io_counters: [u64; 6],
    process_memory: usize,
    job_memory: usize,
    peak_process_memory: usize,
    peak_job_memory: usize,
}

const EXTENDED_LIMIT_INFORMATION: i32 = 9;
const KILL_ON_JOB_CLOSE: u32 = 0x2000;

#[link(name = "kernel32")]
extern "system" {
    fn CreateJobObjectW(attributes: *const c_void, name: *const u16) -> RawHandle;
    fn SetInformationJobObject(
        job: RawHandle,
        class: i32,
        info: *const c_void,
        len: u32,
    ) -> i32;
    fn AssignProcessToJobObject(job: RawHandle, process: RawHandle) -> i32;
    fn MultiByteToWideChar(
        code_page: u32,
        flags: u32,
        bytes: *const u8,
        bytes_len: i32,
        wide: *mut u16,
        wide_len: i32,
    ) -> i32;
}

/// Decode text in the system's legacy code page (GBK on Chinese Windows),
/// which cmd and many programs use when their output is a pipe.
pub fn decode_oem(bytes: &[u8]) -> Option<String> {
    const CP_OEMCP: u32 = 1;
    let len = i32::try_from(bytes.len()).ok().filter(|n| *n > 0)?;
    // Every encoded character takes at least one byte.
    let mut wide = vec![0u16; bytes.len()];
    // SAFETY: both pointers are valid for the lengths passed with them.
    let n = unsafe {
        MultiByteToWideChar(CP_OEMCP, 0, bytes.as_ptr(), len, wide.as_mut_ptr(), len)
    };
    let wide = wide.get(..usize::try_from(n).ok()?)?;
    (n > 0).then(|| String::from_utf16_lossy(wide))
}

impl Job {
    /// Put a running process (and all its future children) into a new job.
    pub fn around(process: RawHandle) -> io::Result<Self> {
        // SAFETY: null attributes and name are allowed; the handle is
        // checked before it is owned.
        let job = unsafe {
            let handle = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if handle.is_null() {
                return Err(io::Error::last_os_error());
            }
            OwnedHandle::from_raw_handle(handle)
        };
        let mut limits = ExtendedLimits::default();
        limits.basic.flags = KILL_ON_JOB_CLOSE;
        // SAFETY: `limits` has the layout the class requires and outlives
        // the call; both handles are valid.
        let ok = unsafe {
            SetInformationJobObject(
                job.as_raw_handle(),
                EXTENDED_LIMIT_INFORMATION,
                (&raw const limits).cast(),
                size_of::<ExtendedLimits>() as u32,
            ) != 0
                && AssignProcessToJobObject(job.as_raw_handle(), process) != 0
        };
        if ok {
            Ok(Self { _handle: job })
        } else {
            Err(io::Error::last_os_error())
        }
    }
}
