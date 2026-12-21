//! The `docker` backend: one `docker run --rm` per tool call, network
//! off, read-only image filesystem, the working directory bind-mounted
//! at `/work`. Only usable where a Docker daemon exists; construction
//! fails closed when the `docker` binary is absent, and a run fails
//! closed when the daemon is down. The image must exist locally
//! (`docker pull <image>`); the default is `alpine:latest`.
//!
//! NOTE: this backend is implemented but was not verified live on this
//! machine — Docker is absent here. It is the escape hatch for hosts
//! that already run Docker, not the primary path.

use std::io;
use std::process::Stdio;

use tokio::process::Command;

use crate::config::SandboxConfig;
use crate::run::{self, SpawnedChild};

/// Fail closed when the `docker` binary is not on PATH.
pub fn check_docker() -> io::Result<()> {
    match std::process::Command::new("docker")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
    {
        Ok(s) if s.success() => Ok(()),
        Ok(s) => Err(io::Error::other(
            format!("docker --version exited {s}"),
        )),
        Err(e) => Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("docker is not installed: {e}"),
        )),
    }
}

/// Spawn one tool call under `docker run --rm`.
pub async fn spawn_docker(
    config: &SandboxConfig,
    cmd: &str,
    stdin_data: Option<Vec<u8>>,
) -> io::Result<SpawnedChild> {
    let mut command = Command::new("docker");
    command
        .arg("run")
        .arg("--rm")
        .arg("-i")
        .arg("--network")
        .arg("none")
        .arg("--read-only")
        .arg("--tmpfs")
        .arg("/tmp:rw,size=64m")
        .arg("--tmpfs")
        .arg("/dev/shm:rw")
        .arg("-v")
        .arg(format!("{}:/work:rw", config.cwd.display()))
        .arg("--workdir")
        .arg("/work")
        .arg("--hostname")
        .arg("peregrine")
        .arg("--user")
        .arg("0:0")
        .arg("--memory")
        .arg(format!("{}", config.memory_bytes))
        .arg("--pids-limit")
        .arg(format!("{}", config.pids_max))
        .arg("--cap-drop")
        .arg("ALL")
        .arg(&config.docker_image)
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
            format!("failed to spawn docker: {e}"),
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
