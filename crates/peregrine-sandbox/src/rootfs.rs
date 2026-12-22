//! The minimal rootfs: a static tree of directories and a few config
//! files, prepared once per supervisor. The real binaries come from the
//! host `/usr`, bind-mounted read-only on top of this tree at spawn time,
//! so the rootfs stays tiny and needs no unpacking or image pull.
//!
//! Layout (under `<state_dir>/rootfs`):
//! ```text
//! rootfs/
//!   bin -> usr/bin   lib -> usr/lib   lib64 -> usr/lib64   sbin -> usr/sbin
//!   etc/passwd  etc/group  etc/hosts  etc/resolv.conf  etc/nsswitch.conf
//!   work/  tmp/  proc/  sys/  dev/  run/  var/tmp/
//! ```
//! A per-run overlay (upper + work + merged) is layered over this tree.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Prepare the static rootfs tree idempotently; returns its path.
pub fn prepare_rootfs(state_dir: &Path) -> io::Result<PathBuf> {
    let rootfs = state_dir.join("rootfs");
    for d in [
        "usr", "etc", "work", "tmp", "proc", "sys", "dev", "run", "var/tmp", "root",
    ] {
        fs::create_dir_all(rootfs.join(d))?;
    }
    // usrmerge symlinks: the sandbox's /bin is the host's /usr/bin.
    // EEXIST is fine: concurrent SandboxOps instances prepare the same
    // tree idempotently.
    for (link, target) in [
        ("bin", "usr/bin"),
        ("sbin", "usr/sbin"),
        ("lib", "usr/lib"),
        ("lib64", "usr/lib64"),
    ] {
        let p = rootfs.join(link);
        match fs::symlink_metadata(&p) {
            Ok(_) => {}
            Err(_) =>
            {
                #[cfg(unix)]
                match std::os::unix::fs::symlink(target, &p) {
                    Ok(()) => {}
                    Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                    Err(e) => return Err(e),
                }
            }
        }
    }
    // Static /etc: a root-only identity, no network, no NSS lookups that
    // could reach the host.
    fs::write(rootfs.join("etc/passwd"), "root:x:0:0:root:/root:/bin/sh\n")?;
    fs::write(rootfs.join("etc/group"), "root:x:0:\n")?;
    fs::write(
        rootfs.join("etc/hosts"),
        "127.0.0.1 localhost\n::1 localhost\n",
    )?;
    fs::write(rootfs.join("etc/resolv.conf"), "")?;
    fs::write(
        rootfs.join("etc/nsswitch.conf"),
        "passwd: files\ngroup: files\n",
    )?;
    Ok(rootfs)
}

/// Verify the host can provide the sandbox's binaries: `/usr/bin/sh` must
/// exist (it is bind-mounted read-only into every sandbox). Fails closed.
pub fn check_host_binaries() -> io::Result<()> {
    for p in ["/usr/bin/sh", "/bin/sh", "/usr/bin/cat", "/usr/bin/head"] {
        if !Path::new(p).exists() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("sandbox needs host binary {p}, which is missing"),
            ));
        }
    }
    Ok(())
}

/// Create a fresh per-run overlay working set (upper/work/merged) under
/// `run_dir`. Returns (upper, work, merged).
pub fn prepare_run_dirs(run_dir: &Path) -> io::Result<(PathBuf, PathBuf, PathBuf)> {
    let upper = run_dir.join("upper");
    let work = run_dir.join("work");
    let merged = run_dir.join("merged");
    fs::create_dir_all(&upper)?;
    fs::create_dir_all(&work)?;
    fs::create_dir_all(&merged)?;
    Ok((upper, work, merged))
}

/// Create an independent project workspace. Symlinks are copied as symlinks,
/// never followed; unsupported special files fail closed.
pub fn copy_workspace(source: &Path, destination: &Path) -> io::Result<()> {
    let metadata = fs::symlink_metadata(source)?;
    if !metadata.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "task workspace source must be a directory",
        ));
    }
    fs::create_dir(destination)?;
    copy_directory_contents(source, destination)?;
    fs::set_permissions(destination, metadata.permissions())?;
    Ok(())
}

fn copy_directory_contents(source: &Path, destination: &Path) -> io::Result<()> {
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let source_path = entry.path();
        let destination_path = destination.join(entry.file_name());
        let metadata = fs::symlink_metadata(&source_path)?;
        let kind = metadata.file_type();
        if kind.is_symlink() {
            std::os::unix::fs::symlink(fs::read_link(source_path)?, destination_path)?;
        } else if kind.is_dir() {
            fs::create_dir(&destination_path)?;
            copy_directory_contents(&source_path, &destination_path)?;
            fs::set_permissions(destination_path, metadata.permissions())?;
        } else if kind.is_file() {
            fs::copy(&source_path, &destination_path)?;
            fs::set_permissions(destination_path, metadata.permissions())?;
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "unsupported special file in task workspace: {}",
                    source_path.display()
                ),
            ));
        }
    }
    Ok(())
}
