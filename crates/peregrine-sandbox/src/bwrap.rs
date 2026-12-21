//! The `bwrap` (bubblewrap) backend: one `bwrap` invocation per tool
//! call. Mature and unprivileged where user namespaces are enabled, but
//! one extra exec per call and it needs a working `/proc` mount — which
//! this VM's kernel denies (EPERM), so `/proc` is an empty directory
//! here and `ps` fails inside. Prefer the kiri-style backend.

use std::io;
use std::process::Stdio;

use tokio::process::Command;

use crate::config::SandboxConfig;
use crate::run::{self, SpawnedChild};

/// Fail closed when `bwrap` is not installed.
pub fn check_bwrap() -> io::Result<()> {
    match std::process::Command::new("bwrap")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
    {
        Ok(s) if s.success() => Ok(()),
        Ok(s) => Err(io::Error::other(
            format!("bwrap --version exited {s}"),
        )),
        Err(e) => Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("bwrap is not installed: {e}"),
        )),
    }
}

/// Spawn one tool call under `bwrap`.
pub async fn spawn_bwrap(
    config: &SandboxConfig,
    cmd: &str,
    stdin_data: Option<Vec<u8>>,
) -> io::Result<SpawnedChild> {
    let mut command = Command::new("bwrap");
    // Always create a user namespace, even as root: this VM's kernel
    // denies the loopback RTM_NEWADDR in a net namespace owned by the
    // initial user namespace (EPERM, which bwrap misreports as ECHILD),
    // but allows it when the net namespace is owned by a fresh user
    // namespace where we are root. Mapping our own uid/gid to 0 keeps
    // the host paths we bind-mount accessible.
    command
        .arg("--unshare-user")
        .arg("--uid")
        .arg("0")
        .arg("--gid")
        .arg("0");
    command
        .arg("--unshare-pid")
        .arg("--unshare-net")
        .arg("--unshare-ipc")
        .arg("--unshare-uts")
        .arg("--die-with-parent")
        .arg("--hostname")
        .arg("peregrine")
        .arg("--clearenv")
        .arg("--setenv")
        .arg("PATH")
        .arg("/usr/bin:/bin")
        .arg("--setenv")
        .arg("HOME")
        .arg("/work")
        .arg("--setenv")
        .arg("LANG")
        .arg("C.UTF-8")
        .arg("--setenv")
        .arg("USER")
        .arg("root")
        .arg("--ro-bind")
        .arg("/usr")
        .arg("/usr")
        // bwrap's new root is an empty tmpfs: only what is bound in
        // exists. The host is usrmerged, so recreate the top-level
        // symlinks into /usr, or the dynamic linker (/lib64/ld-linux)
        // and /bin/sh cannot resolve at all.
        .arg("--symlink")
        .arg("usr/bin")
        .arg("/bin")
        .arg("--symlink")
        .arg("usr/lib")
        .arg("/lib")
        .arg("--symlink")
        .arg("usr/lib64")
        .arg("/lib64")
        .arg("--symlink")
        .arg("usr/sbin")
        .arg("/sbin")
        // The static /etc (root-only passwd, no nameservers) so the
        // sandbox has an identity without seeing the host's /etc.
        .arg("--ro-bind")
        .arg(config.rootfs_dir().join("etc"))
        .arg("/etc")
        .arg("--bind")
        .arg(&config.cwd)
        .arg("/work")
        .arg("--tmpfs")
        .arg("/tmp")
        // No --proc: this VM's kernel denies proc mounts in a user
        // namespace (EPERM), and bwrap aborts on a failed --proc. An
        // empty /proc directory instead.
        .arg("--dir")
        .arg("/proc")
        .arg("--ro-bind")
        .arg("/sys")
        .arg("/sys")
        .arg("--dev")
        .arg("/dev")
        .arg("--chdir")
        .arg("/work")
        .arg("--")
        .arg("sh")
        .arg("-c")
        .arg(cmd);
    command
        .stdin(if stdin_data.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0)
        .kill_on_drop(true);
    let mut child = command.spawn().map_err(|e| {
        io::Error::other(
            format!("failed to spawn bwrap: {e}"),
        )
    })?;
    let pid = child.id().map(|p| p as i32).unwrap_or(0);
    if let (Some(data), Some(mut stdin)) = (stdin_data, child.stdin.take()) {
        tokio::spawn(async move {
            use tokio::io::AsyncWriteExt;
            let _ = stdin.write_all(&data).await;
        });
    }
    let stdout = child
        .stdout
        .take()
        .map(|s| Box::new(s) as Box<dyn tokio::io::AsyncRead + Unpin + Send>);
    let stderr = child
        .stderr
        .take()
        .map(|s| Box::new(s) as Box<dyn tokio::io::AsyncRead + Unpin + Send>);
    let exit_rx = run::wait_tokio_child(child);
    Ok(SpawnedChild {
        pid,
        stdout,
        stderr,
        exit_rx: Some(exit_rx),
        run_dir: None,
    })
}
