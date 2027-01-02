//! The sandbox child: everything a cloned child does between `clone3`
//! and `execve` — user-namespace mapping, mount setup, overlayfs,
//! `pivot_root`, capability drop, seccomp, and (for warm-pool entries)
//! parking on a control pipe until a command arrives.
//!
//! The child is a copy-on-write fork of a multithreaded supervisor, so
//! this code uses raw syscalls only: no allocation, no std I/O, no locks.
//! Any failure writes `E <step> <errno>` to the status pipe and exits 1;
//! on success the child writes `R` + `1`/`0` (proc mounted or not) and
//! either execs or parks.
//!
//! The parent passes the descriptor numbers of the child's pipe ends:
//! stdin, stdout, stderr, status (write), control (read, parked children
//! only, else -1).

use crate::linux;
use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_ulong, c_void};

/// Fixed-size, plain-data spec passed from the supervisor to the child.
/// All strings are NUL-terminated byte arrays; the child reads them as
/// C strings. Nothing here allocates or holds a lock.
#[repr(C)]
pub struct ChildSpec {
    pub rootfs: [u8; 512],
    pub run_upper: [u8; 512],
    pub run_work: [u8; 512],
    pub run_merged: [u8; 512],
    pub host_cwd: [u8; 512],
    /// "lowerdir=<rootfs>,upperdir=<upper>,workdir=<work>"
    pub overlay_opts: [u8; 2048],
    /// Shell command for a cold spawn (empty for parked children).
    pub command: [u8; 8192],
    /// Pre-formatted uid_map content, e.g. "0 1000 1".
    pub uid_map: [u8; 64],
    /// Pre-formatted gid_map content.
    pub gid_map: [u8; 64],
    /// 1 = create a user namespace (unprivileged operation).
    pub use_userns: u8,
    /// 1 = park after setup and wait for a command on the control pipe.
    pub parked: u8,
    pub memory_bytes: u64,
    pub pids_max: u64,
    pub cpu_seconds: u64,
}

impl ChildSpec {
    fn fill(buf: &mut [u8], s: &str) -> Result<(), String> {
        let b = s.as_bytes();
        if b.len() + 1 > buf.len() {
            return Err(format!("path too long for child spec: {s}"));
        }
        buf[..b.len()].copy_from_slice(b);
        buf[b.len()] = 0;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        rootfs: &str,
        run_upper: &str,
        run_work: &str,
        run_merged: &str,
        host_cwd: &str,
        overlay_opts: &str,
        command: &str,
        uid_map: &str,
        gid_map: &str,
        use_userns: bool,
        parked: bool,
        memory_bytes: u64,
        pids_max: u64,
        cpu_seconds: u64,
    ) -> Result<Self, String> {
        let mut spec = Self {
            rootfs: [0; 512],
            run_upper: [0; 512],
            run_work: [0; 512],
            run_merged: [0; 512],
            host_cwd: [0; 512],
            overlay_opts: [0; 2048],
            command: [0; 8192],
            uid_map: [0; 64],
            gid_map: [0; 64],
            use_userns: u8::from(use_userns),
            parked: u8::from(parked),
            memory_bytes,
            pids_max,
            cpu_seconds,
        };
        Self::fill(&mut spec.rootfs, rootfs)?;
        Self::fill(&mut spec.run_upper, run_upper)?;
        Self::fill(&mut spec.run_work, run_work)?;
        Self::fill(&mut spec.run_merged, run_merged)?;
        Self::fill(&mut spec.host_cwd, host_cwd)?;
        Self::fill(&mut spec.overlay_opts, overlay_opts)?;
        Self::fill(&mut spec.command, command)?;
        Self::fill(&mut spec.uid_map, uid_map)?;
        Self::fill(&mut spec.gid_map, gid_map)?;
        Ok(spec)
    }
}

/// Append a decimal u32 to `buf` at `pos`; returns the new position.
fn append_u32(buf: &mut [u8], mut pos: usize, mut v: u32) -> usize {
    let mut digits = [0u8; 10];
    let mut n = 0;
    if v == 0 {
        digits[n] = b'0';
        n += 1;
    } else {
        while v > 0 {
            digits[n] = b'0' + (v % 10) as u8;
            v /= 10;
            n += 1;
        }
    }
    while n > 0 {
        n -= 1;
        if pos < buf.len() {
            buf[pos] = digits[n];
            pos += 1;
        }
    }
    pos
}

/// Report a setup failure to the supervisor and exit. Never returns.
/// `errno` is the raw OS error number (or -1 when unknown).
/// # Safety
/// Call only in the cloned child after stdio has been moved to fds 0/1/2/4; it writes to fd 4 and exits.
unsafe fn fail(step: &str, errno: i32) -> ! {
    let mut buf = [0u8; 160];
    buf[0] = b'E';
    buf[1] = b' ';
    let mut pos = 2;
    for &b in step.as_bytes() {
        if pos < buf.len() - 1 {
            buf[pos] = b;
            pos += 1;
        }
    }
    if pos < buf.len() - 1 {
        buf[pos] = b' ';
        pos += 1;
    }
    pos = append_u32(&mut buf, pos, errno as u32);
    if pos < buf.len() {
        buf[pos] = b'\n';
        pos += 1;
    }
    let _ = linux::write_all(4, &buf[..pos]);
    libc::_exit(1);
}

/// Turn an `io::Error` into the errno the child reports.
fn errno_of(e: std::io::Error) -> i32 {
    e.raw_os_error().unwrap_or(-1)
}

/// Join `dir` + "/" + `name` into a stack buffer (NUL-terminated).
/// # Safety
/// `dir` must point to a valid NUL-terminated C string.
unsafe fn join_path(dir: *const u8, name: &str) -> [u8; 1024] {
    let mut buf = [0u8; 1024];
    let mut pos = 0;
    let d = CStr::from_ptr(dir as *const c_char).to_bytes();
    for &b in d {
        if pos < buf.len() - 1 {
            buf[pos] = b;
            pos += 1;
        }
    }
    if pos < buf.len() - 1 {
        buf[pos] = b'/';
        pos += 1;
    }
    for &b in name.as_bytes() {
        if pos < buf.len() - 1 {
            buf[pos] = b;
            pos += 1;
        }
    }
    buf
}

/// The child entry point. Runs in the `clone3` child; never returns.
/// # Safety
/// `spec` must point to a valid `ChildSpec` in the child's copy-on-write address space. Call only in a `clone3` child; never returns.
pub unsafe fn child_main(spec: *const ChildSpec, fds: [c_int; 5]) -> ! {
    let s = &*spec;
    let merged = s.run_merged.as_ptr();

    // Die with the supervisor.
    libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL as c_ulong, 0, 0, 0);
    // Own process group, so the supervisor can kill the whole tree.
    libc::setpgid(0, 0);

    // --- stdio: move the pipe ends to 0/1/2/3/4, drop the rest. Lift each
    // source above 4 first, so no target overwrites one still needed.
    let lift = |fd: c_int| match fd {
        0..=4 => libc::fcntl(fd, libc::F_DUPFD, 5),
        _ => fd,
    };
    let [stdin, stdout, stderr, status, control] = fds.map(lift);
    libc::dup2(stdin, 0);
    libc::dup2(stdout, 1);
    libc::dup2(stderr, 2);
    if s.parked == 1 {
        libc::dup2(control, 3);
    }
    libc::dup2(status, 4);
    linux::close_fds_from(5);

    // --- user namespace mapping (unprivileged operation only).
    if s.use_userns == 1 {
        if let Err(e) = linux::write_file_str(c"/proc/self/setgroups".as_ptr(), b"deny") {
            fail("setgroups", errno_of(e));
        }
        if let Err(e) = linux::write_file_str(c"/proc/self/uid_map".as_ptr(), &s.uid_map) {
            fail("uid_map", errno_of(e));
        }
        if let Err(e) = linux::write_file_str(c"/proc/self/gid_map".as_ptr(), &s.gid_map) {
            fail("gid_map", errno_of(e));
        }
    }

    // --- mounts.
    if let Err(e) = linux::mount(
        c"none".as_ptr(),
        c"/".as_ptr(),
        std::ptr::null(),
        (libc::MS_REC | libc::MS_PRIVATE) as c_ulong,
        std::ptr::null(),
    ) {
        fail("make-rprivate", errno_of(e));
    }
    // Overlay over the static rootfs.
    if let Err(e) = linux::mount(
        c"overlay".as_ptr(),
        merged as *const c_char,
        c"overlay".as_ptr(),
        0,
        s.overlay_opts.as_ptr() as *const c_void,
    ) {
        fail("mount-overlay", errno_of(e));
    }
    // Host /usr, read-only.
    let usr = join_path(merged, "usr");
    if let Err(e) = linux::mount(
        c"/usr".as_ptr(),
        usr.as_ptr() as *const c_char,
        std::ptr::null(),
        (libc::MS_BIND | libc::MS_REC) as c_ulong,
        std::ptr::null(),
    ) {
        fail("bind-usr", errno_of(e));
    }
    if let Err(e) = linux::mount(
        std::ptr::null(),
        usr.as_ptr() as *const c_char,
        std::ptr::null(),
        (libc::MS_BIND | libc::MS_REMOUNT | libc::MS_RDONLY | libc::MS_REC) as c_ulong,
        std::ptr::null(),
    ) {
        fail("bind-usr-ro", errno_of(e));
    }
    // Working directory, read-write.
    let work = join_path(merged, "work");
    if let Err(e) = linux::mount(
        s.host_cwd.as_ptr() as *const c_char,
        work.as_ptr() as *const c_char,
        std::ptr::null(),
        (libc::MS_BIND | libc::MS_REC) as c_ulong,
        std::ptr::null(),
    ) {
        fail("bind-work", errno_of(e));
    }
    // tmpfs /tmp.
    let tmp = join_path(merged, "tmp");
    if let Err(e) = linux::mount(
        c"tmpfs".as_ptr(),
        tmp.as_ptr() as *const c_char,
        c"tmpfs".as_ptr(),
        0,
        c"size=64M,mode=1777".as_ptr() as *const c_void,
    ) {
        fail("mount-tmp", errno_of(e));
    }
    // /proc: best effort — this VM's kernel returns EPERM for proc mounts
    // in a user namespace, so a missing /proc is an expected outcome.
    let proc = join_path(merged, "proc");
    let proc_mounted = linux::mount(
        c"proc".as_ptr(),
        proc.as_ptr() as *const c_char,
        c"proc".as_ptr(),
        0,
        std::ptr::null(),
    )
    .is_ok();
    // Host /sys, read-only (new sysfs mounts are EPERM in a userns).
    let sys = join_path(merged, "sys");
    if linux::mount(
        c"/sys".as_ptr(),
        sys.as_ptr() as *const c_char,
        std::ptr::null(),
        (libc::MS_BIND | libc::MS_REC) as c_ulong,
        std::ptr::null(),
    )
    .is_ok()
    {
        let _ = linux::mount(
            std::ptr::null(),
            sys.as_ptr() as *const c_char,
            std::ptr::null(),
            (libc::MS_BIND | libc::MS_REMOUNT | libc::MS_RDONLY | libc::MS_REC) as c_ulong,
            std::ptr::null(),
        );
    }
    // /dev: tmpfs plus the standard nodes bind-mounted from the host.
    let dev = join_path(merged, "dev");
    if linux::mount(
        c"tmpfs".as_ptr(),
        dev.as_ptr() as *const c_char,
        c"tmpfs".as_ptr(),
        0,
        c"size=1M,mode=755".as_ptr() as *const c_void,
    )
    .is_ok()
    {
        for node in ["null", "zero", "full", "random", "urandom", "tty"] {
            let target = join_path(dev.as_ptr(), node);
            let fd = libc::open(
                target.as_ptr() as *const c_char,
                libc::O_CREAT | libc::O_WRONLY,
                0o600,
            );
            if fd >= 0 {
                libc::close(fd);
                let src = join_path(c"/dev".as_ptr() as *const u8, node);
                let _ = linux::mount(
                    src.as_ptr() as *const c_char,
                    target.as_ptr() as *const c_char,
                    std::ptr::null(),
                    libc::MS_BIND as c_ulong,
                    std::ptr::null(),
                );
            }
        }
    }
    // pivot_root into the overlay. The self-bind MUST be recursive
    // (MS_REC): a plain MS_BIND copies only the overlay itself, not the
    // submounts (/usr, /work, /tmp, /proc, /sys, /dev) layered on it,
    // and pivot_root would land in a bare overlay with no /bin/sh.
    let old = join_path(merged, ".old");
    libc::mkdir(old.as_ptr() as *const c_char, 0o755);
    if let Err(e) = linux::mount(
        merged as *const c_char,
        merged as *const c_char,
        std::ptr::null(),
        (libc::MS_BIND | libc::MS_REC) as c_ulong,
        std::ptr::null(),
    ) {
        fail("bind-merged", errno_of(e));
    }
    if libc::chdir(merged as *const c_char) != 0 {
        fail("chdir-merged", -1);
    }
    if let Err(e) = linux::pivot_root(c".".as_ptr(), c".old".as_ptr()) {
        fail("pivot_root", errno_of(e));
    }
    if libc::chdir(c"/".as_ptr()) != 0 {
        fail("chdir-root", -1);
    }
    if let Err(e) = linux::umount_detach(c"/.old".as_ptr()) {
        fail("umount-old", errno_of(e));
    }
    libc::rmdir(c"/.old".as_ptr());
    if libc::chdir(c"/work".as_ptr()) != 0 {
        fail("chdir-work", -1);
    }
    libc::sethostname(c"peregrine".as_ptr(), 9);

    // --- limits, then drop privilege, then seccomp.
    linux::set_resource_limits(s.memory_bytes, s.pids_max, s.cpu_seconds);
    if let Err(e) = linux::drop_privileges() {
        fail("drop-caps", errno_of(e));
    }
    if let Err(e) = linux::install_seccomp() {
        fail("seccomp", errno_of(e));
    }

    // --- ready. Report to the supervisor, then exec or park.
    let status: [u8; 2] = [b'R', if proc_mounted { b'1' } else { b'0' }];
    if linux::write_all(4, &status).is_err() {
        libc::_exit(1);
    }
    libc::close(4);

    // Command buffer: filled from the control pipe (parked) or the spec.
    let mut cmd_buf = [0u8; 8192];
    let cmd_len: usize = if s.parked == 1 {
        let mut len_buf = [0u8; 4];
        let mut got = 0;
        while got < 4 {
            let n = libc::read(3, len_buf.as_mut_ptr().add(got) as *mut c_void, 4 - got);
            if n <= 0 {
                libc::_exit(0); // supervisor went away
            }
            got += n as usize;
        }
        let len = u32::from_le_bytes(len_buf) as usize;
        if len == 0 || len > 8191 {
            libc::_exit(1);
        }
        let mut got = 0;
        while got < len {
            let n = libc::read(3, cmd_buf.as_mut_ptr().add(got) as *mut c_void, len - got);
            if n <= 0 {
                libc::_exit(1);
            }
            got += n as usize;
        }
        cmd_buf[len] = 0;
        libc::close(3);
        len
    } else {
        let end = s
            .command
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(s.command.len());
        cmd_buf[..end].copy_from_slice(&s.command[..end]);
        end
    };

    // exec /bin/sh -c <cmd>
    let sh = c"/bin/sh".as_ptr();
    let dash_c = c"-c".as_ptr();
    let cmd_ptr = cmd_buf.as_ptr() as *const c_char;
    let _ = cmd_len;
    let argv: [*const c_char; 4] = [sh, dash_c, cmd_ptr, std::ptr::null()];
    let env: [*const c_char; 6] = [
        c"PATH=/usr/bin:/bin".as_ptr(),
        c"HOME=/work".as_ptr(),
        c"TERM=dumb".as_ptr(),
        c"LANG=C.UTF-8".as_ptr(),
        c"USER=root".as_ptr(),
        std::ptr::null(),
    ];
    libc::execve(sh, argv.as_ptr(), env.as_ptr());
    // execve only returns on failure. Report the errno on stderr (the
    // supervisor's stream shows it) so a broken sandbox is diagnosable
    // instead of a bare 127.
    {
        let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
        let mut buf = [0u8; 96];
        let msg = b"sandbox: exec /bin/sh failed, errno ";
        let mut pos = 0;
        for &b in msg {
            buf[pos] = b;
            pos += 1;
        }
        pos = append_u32(&mut buf, pos, errno as u32);
        if pos < buf.len() {
            buf[pos] = b'\n';
            pos += 1;
        }
        let _ = linux::write_all(2, &buf[..pos]);
    }
    libc::_exit(127);
}
