//! Raw Linux syscalls for the sandbox child: namespaces, mounts,
//! `pivot_root`, capability drop, seccomp, `clone3`, resource limits.
//!
//! Everything here runs in the cloned child before `execve`, so it uses
//! only raw syscalls — no allocation, no Rust std I/O, no locks. The child
//! is a copy-on-write fork of a multithreaded supervisor; touching
//! anything but syscalls there would be unsound.

use std::ffi::CStr;
use std::io;
use std::os::raw::{c_char, c_int, c_ulong, c_void};

/// Write all of `buf` to `fd`, retrying on `EINTR`.
/// # Safety
/// `fd` must be a valid open file descriptor, and `buf` must be valid to read for its length.
pub unsafe fn write_all(fd: c_int, buf: &[u8]) -> io::Result<()> {
    let mut off = 0;
    while off < buf.len() {
        let n = libc::write(
            fd,
            buf.as_ptr().add(off) as *const c_void,
            buf.len() - off,
        );
        if n < 0 {
            let e = io::Error::last_os_error();
            if e.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        off += n as usize;
    }
    Ok(())
}

/// Write `content` to the file at NUL-terminated `path` (open/write/close).
/// Used by the child to write its own uid/gid maps.
/// # Safety
/// `path` must point to a valid NUL-terminated C string.
pub unsafe fn write_file_str(path: *const c_char, content: &[u8]) -> io::Result<()> {
    let fd = libc::open(path, libc::O_WRONLY | libc::O_CLOEXEC);
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let r = write_all(fd, content);
    libc::close(fd);
    r
}

/// Thin `mount(2)` wrapper. `source`, `target`, `fstype`, `data` are
/// NUL-terminated C strings (null pointers where the call takes none).
/// # Safety
/// The pointer arguments must be valid NUL-terminated C strings (or null where the call takes none), and the caller must hold the privileges the mount requires.
pub unsafe fn mount(
    source: *const c_char,
    target: *const c_char,
    fstype: *const c_char,
    flags: c_ulong,
    data: *const c_void,
) -> io::Result<()> {
    if libc::mount(source, target, fstype, flags, data) == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// # Safety
/// `target` must point to a valid NUL-terminated C string naming a mountpoint.
pub unsafe fn umount_detach(target: *const c_char) -> io::Result<()> {
    if libc::umount2(target, libc::MNT_DETACH) == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(target_arch = "x86_64")]
const SYS_PIVOT_ROOT: c_ulong = 155;
#[cfg(target_arch = "aarch64")]
const SYS_PIVOT_ROOT: c_ulong = 41;

/// # Safety
/// Both arguments must point to valid NUL-terminated C strings naming directories, and the caller must be in a mount namespace it may pivot.
pub unsafe fn pivot_root(new_root: *const c_char, put_old: *const c_char) -> io::Result<()> {
    let r = libc::syscall(SYS_PIVOT_ROOT as i64, new_root, put_old);
    if r == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Drop every capability (effective, permitted, inheritable), drop the
/// bounding set, and set no-new-privileges. After this the child cannot
/// regain privilege by execing a setuid binary or a file with capabilities.
/// # Safety
/// Call only in a freshly cloned child that will exec or exit; it drops all capabilities process-wide.
pub unsafe fn drop_privileges() -> io::Result<()> {
    // capset: version 3 header, empty data => no capabilities at all.
    #[repr(C)]
    struct CapHeader {
        version: u32,
        pid: c_int,
    }
    #[repr(C)]
    #[derive(Copy, Clone)]
    struct CapData {
        effective: u32,
        permitted: u32,
        inheritable: u32,
    }
    let header = CapHeader {
        version: 0x2008_0522, // _LINUX_CAPABILITY_VERSION_3
        pid: 0,               // self
    };
    let data = [CapData {
        effective: 0,
        permitted: 0,
        inheritable: 0,
    }; 2];
    #[cfg(target_arch = "x86_64")]
    const SYS_CAPSET: i64 = 126;
    #[cfg(target_arch = "aarch64")]
    const SYS_CAPSET: i64 = 90;
    let r = libc::syscall(
        SYS_CAPSET,
        &header as *const CapHeader,
        data.as_ptr(),
    );
    if r != 0 {
        return Err(io::Error::last_os_error());
    }
    // Bounding set: drop every capability 0..=40.
    for cap in 0..=40 {
        libc::prctl(libc::PR_CAPBSET_DROP, cap as c_ulong, 0, 0, 0);
    }
    if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Apply resource limits in the child (the rlimit fallback used when
/// cgroup v2 controllers are absent, as on this VM).
/// # Safety
/// Call only in a freshly cloned child; it applies process-wide resource limits.
pub unsafe fn set_resource_limits(memory_bytes: u64, pids_max: u64, cpu_seconds: u64) {
    if memory_bytes > 0 {
        let lim = libc::rlimit {
            rlim_cur: memory_bytes,
            rlim_max: memory_bytes,
        };
        libc::setrlimit(libc::RLIMIT_AS, &lim);
    }
    if pids_max > 0 {
        let lim = libc::rlimit {
            rlim_cur: pids_max,
            rlim_max: pids_max,
        };
        libc::setrlimit(libc::RLIMIT_NPROC, &lim);
    }
    if cpu_seconds > 0 {
        let lim = libc::rlimit {
            rlim_cur: cpu_seconds,
            rlim_max: cpu_seconds,
        };
        libc::setrlimit(libc::RLIMIT_CPU, &lim);
    }
}

// ---------------------------------------------------------------- seccomp
//
// A deny-list filter: everything is allowed except the syscalls that would
// let a sandboxed process change the host (mount, module loading, ptrace,
// keyrings, io_uring, BPF, …). Docker's default profile denies the same
// shape of calls; this is the floor, not a full allow-list, so normal
// shells and coreutils keep working.

/// (name, x86_64 nr, aarch64 nr) for every denied syscall.
const DENIED_SYSCALLS: &[(&str, u32, u32)] = &[
    ("mount", 165, 40),
    ("umount2", 166, 39),
    ("pivot_root", 155, 41),
    ("reboot", 169, 142),
    ("init_module", 175, 105),
    ("finit_module", 313, 273),
    ("delete_module", 176, 106),
    ("ptrace", 101, 117),
    ("process_vm_readv", 310, 270),
    ("process_vm_writev", 311, 271),
    ("process_madvise", 440, 276),
    ("process_mrelease", 448, 421),
    ("pidfd_getfd", 438, 438),
    ("bpf", 321, 280),
    ("perf_event_open", 298, 241),
    ("keyctl", 250, 219),
    ("add_key", 248, 217),
    ("request_key", 249, 218),
    ("io_uring_setup", 425, 425),
    ("io_uring_enter", 426, 426),
    ("io_uring_register", 427, 427),
    ("io_setup", 206, 0),
    ("io_destroy", 207, 1),
    ("io_submit", 209, 2),
    ("io_cancel", 210, 3),
    ("io_getevents", 208, 4),
    ("swapon", 167, 224),
    ("swapoff", 168, 225),
    ("sethostname", 170, 120),
    ("setdomainname", 171, 121),
    ("acct", 163, 89),
    ("quotactl", 179, 60),
    ("nfsservctl", 180, 42),
    ("get_kernel_syms", 177, 0),
    ("query_module", 178, 0),
    ("create_module", 174, 0),
    ("uselib", 134, 0),
    ("syslog", 103, 116),
    ("clock_settime", 227, 113),
    ("settimeofday", 164, 170),
    ("adjtimex", 159, 171),
    ("clock_adjtime", 226, 266),
    ("lookup_dcookie", 212, 0),
    ("kexec_load", 246, 104),
    ("kexec_file_load", 320, 294),
    ("open_by_handle_at", 304, 302),
    ("name_to_handle_at", 303, 264),
    ("fanotify_init", 300, 262),
    ("fanotify_mark", 301, 263),
    ("iopl", 172, 31),
    ("ioperm", 173, 101),
    ("migrate_pages", 256, 258),
    ("move_pages", 279, 239),
    ("mbind", 237, 235),
    ("set_mempolicy", 238, 237),
    ("get_mempolicy", 239, 236),
    ("personality", 135, 92),
    ("vhangup", 153, 58),
    ("modify_ldt", 154, 0),
    ("userfaultfd", 282, 282),
    ("memfd_secret", 447, 447),
    ("open_tree", 428, 428),
    ("move_mount", 429, 429),
    ("fsopen", 430, 430),
    ("fsconfig", 431, 431),
    ("fsmount", 432, 432),
    ("fspick", 433, 433),
    ("mount_setattr", 442, 442),
    ("landlock_create_ruleset", 444, 444),
    ("landlock_add_rule", 445, 445),
    ("landlock_restrict_self", 446, 446),
    ("seccomp", 317, 277),
];

/// Build the BPF program for the deny-list. Pure; unit-tested.
pub fn build_seccomp_filter() -> Vec<libc::sock_filter> {
    use libc::*;
    let arch: u32 = if cfg!(target_arch = "x86_64") {
        0xC000_003E // AUDIT_ARCH_X86_64
    } else if cfg!(target_arch = "aarch64") {
        0xC000_00B7 // AUDIT_ARCH_AARCH64
    } else {
        0
    };
    let mut prog: Vec<sock_filter> = vec![
        // Load the arch, kill the process if it is not the native one.
        sock_filter {
            code: (BPF_LD | BPF_W | BPF_ABS) as u16,
            jt: 0,
            jf: 0,
            k: 4, // offsetof(struct seccomp_data, arch)
        },
        sock_filter {
            code: (BPF_JMP | BPF_JEQ | BPF_K) as u16,
            jt: 1,
            jf: 0,
            k: arch,
        },
        sock_filter {
            code: (BPF_RET | BPF_K) as u16,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_KILL_PROCESS,
        },
        // Load the syscall number.
        sock_filter {
            code: (BPF_LD | BPF_W | BPF_ABS) as u16,
            jt: 0,
            jf: 0,
            k: 0, // offsetof(struct seccomp_data, nr)
        },
    ];
    for &(_, x86, arm) in DENIED_SYSCALLS {
        let nr = if cfg!(target_arch = "x86_64") {
            x86
        } else if cfg!(target_arch = "aarch64") {
            arm
        } else {
            0
        };
        if nr == 0 {
            continue; // no such syscall on this arch
        }
        prog.push(sock_filter {
            code: (BPF_JMP | BPF_JEQ | BPF_K) as u16,
            jt: 0,
            jf: 1,
            k: nr,
        });
        prog.push(sock_filter {
            code: (BPF_RET | BPF_K) as u16,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_ERRNO | (libc::EPERM as u32),
        });
    }
    prog.push(sock_filter {
        code: (BPF_RET | BPF_K) as u16,
        jt: 0,
        jf: 0,
        k: SECCOMP_RET_ALLOW,
    });
    prog
}

/// Install the deny-list filter on the calling process.
/// # Safety
/// Installs a process-wide seccomp filter; call only in a child that will exec or exit.
pub unsafe fn install_seccomp() -> io::Result<()> {
    let prog = build_seccomp_filter();
    let fprog = libc::sock_fprog {
        len: prog.len() as u16,
        filter: prog.as_ptr() as *mut libc::sock_filter,
    };
    let r = libc::syscall(
        libc::SYS_seccomp,
        libc::SECCOMP_SET_MODE_FILTER as u64,
        0u64,
        &fprog as *const libc::sock_fprog,
    );
    if r == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

// ---------------------------------------------------------------- clone3

/// `clone3` arguments (Linux 5.3+). Only the fields we use are set.
#[repr(C)]
#[derive(Default)]
pub struct CloneArgs {
    pub flags: u64,
    pub pidfd: u64,
    pub child_tid: u64,
    pub parent_tid: u64,
    pub exit_signal: u64,
    pub stack: u64,
    pub stack_size: u64,
    pub tls: u64,
    pub set_tid: u64,
    pub set_tid_size: u64,
    pub cgroup: u64,
}

/// Call `clone3`. Returns the child pid in the parent, 0 in the child,
/// or an error. With `stack == 0` the child shares the caller's stack
/// (copy-on-write), exactly like `fork`.
/// # Safety
/// `args` must point to a valid `CloneArgs`. The child continues in the caller's address-space copy and must only run async-signal-safe code before exec.
pub unsafe fn clone3(args: &CloneArgs) -> io::Result<libc::pid_t> {
    let r = libc::syscall(
        libc::SYS_clone3,
        args as *const CloneArgs,
        std::mem::size_of::<CloneArgs>(),
    );
    if r < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(r as libc::pid_t)
    }
}

/// Close every fd >= `low` (used by the child to drop the supervisor's
/// inherited fds before exec/park).
/// # Safety
/// Closes every fd >= `low` in the calling process; call only in a child that has already duplicated the fds it needs.
pub unsafe fn close_fds_from(low: c_int) {
    #[cfg(target_arch = "x86_64")]
    const SYS_CLOSE_RANGE: i64 = 436;
    #[cfg(target_arch = "aarch64")]
    const SYS_CLOSE_RANGE: i64 = 436;
    let r = libc::syscall(SYS_CLOSE_RANGE, low as u64, u32::MAX as u64, 0u64);
    if r != 0 {
        // Fall back to a bounded close loop (fds above 1024 leak, but
        // the exec clears CLOEXEC ones anyway).
        for fd in low..1024 {
            libc::close(fd);
        }
    }
}

/// Read a NUL-terminated C string as a Rust `&str` (child-side only;
/// the buffers are fixed-size and always NUL-terminated by construction).
/// # Safety
/// `p` must point to a valid NUL-terminated C string that is valid UTF-8.
pub unsafe fn cstr_to_str<'a>(p: *const c_char) -> &'a str {
    CStr::from_ptr(p).to_str().unwrap_or("")
}
