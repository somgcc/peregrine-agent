//! The streaming runtime shared by every backend: a spawned child is a
//! pid, two output pipes, and a wait future. The stream pump mirrors
//! `LocalOps` (line pumps into an mpsc channel, timeout kills the whole
//! process group, exit code reported at the end) so the agent sees the
//! same `CmdChunk` sequence whatever the backend is.
//!
//! Kill-on-drop: a `SpawnedChild` kills its process tree when dropped
//! (like tokio's `kill_on_drop`). The streaming code keeps the child
//! alive inside the stream/future and disarms it once the exit code is
//! known, so a dropped stream kills a live child but a finished one is
//! never signalled again (its pid could be reused).

use std::io;
use std::os::unix::io::{FromRawFd, RawFd};
use std::path::PathBuf;
use std::pin::Pin;
use std::time::Duration;

use futures::Stream;
use peregrine_core::CmdChunk;
use tokio::io::unix::AsyncFd;
use tokio::io::{AsyncBufReadExt, AsyncReadExt};
use tokio::sync::oneshot;

/// Kill a process and its whole process group (the child calls
/// `setpgid(0, 0)`, so the group id is the child's pid). Best effort;
/// errors ignored. A non-positive pid is a no-op (a disarmed child).
pub fn kill_tree(pid: i32) {
    if pid <= 0 {
        return;
    }
    unsafe {
        libc::kill(-pid, libc::SIGKILL);
        libc::kill(pid, libc::SIGKILL);
    }
}

/// A spawned sandboxed process, backend-agnostic. The output pipes and
/// the wait receiver are `Option` so the streaming code can take them out
/// (a `Drop` type cannot be destructured).
pub struct SpawnedChild {
    /// The child's pid (in the supervisor's pid namespace). Its process
    /// group id is the same number. Set to 0 by `disarm` once the child
    /// is known dead, so `Drop` never signals a possibly-reused pid.
    pub pid: i32,
    pub stdout: Option<Box<dyn tokio::io::AsyncRead + Unpin + Send>>,
    pub stderr: Option<Box<dyn tokio::io::AsyncRead + Unpin + Send>>,
    /// Receives the exit code once the child is reaped (`None` = killed
    /// by a signal).
    pub exit_rx: Option<oneshot::Receiver<Option<i32>>>,
    /// Per-run directory to remove after the child is reaped (kiri-style
    /// overlay dirs). `None` for bwrap/docker.
    pub run_dir: Option<PathBuf>,
}

impl SpawnedChild {
    /// The child is known dead; `Drop` must not signal the pid again.
    pub fn disarm(&mut self) {
        self.pid = 0;
    }
}

impl Drop for SpawnedChild {
    fn drop(&mut self) {
        kill_tree(self.pid);
        if let Some(run_dir) = self.run_dir.take() {
            remove_run_dir_on_drop(run_dir);
        }
    }
}

fn remove_run_dir_on_drop(path: PathBuf) {
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(async move {
            let _ = tokio::fs::remove_dir_all(path).await;
        });
    } else {
        let _ = std::fs::remove_dir_all(path);
    }
}

pub(crate) struct RunDirCleanup(Option<PathBuf>);

impl RunDirCleanup {
    pub(crate) fn new(path: Option<PathBuf>) -> Self {
        Self(path)
    }

    pub(crate) fn keep(mut self) {
        self.0.take();
    }

    async fn remove(mut self) {
        if let Some(path) = self.0.take() {
            let _ = tokio::fs::remove_dir_all(path).await;
        }
    }
}

impl Drop for RunDirCleanup {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            remove_run_dir_on_drop(path);
        }
    }
}

/// Wait for a `clone3` child via pidfd, then reap it with `waitpid`.
/// Sends the exit code (`None` when killed by a signal) on the channel.
pub fn wait_clone3_child(pid: i32) -> oneshot::Receiver<Option<i32>> {
    let (tx, rx) = oneshot::channel();
    tokio::spawn(async move {
        let code = wait_clone3(pid).await;
        let _ = tx.send(code);
    });
    rx
}

async fn wait_clone3(pid: i32) -> Option<i32> {
    let pidfd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid as i64, 0) };
    if pidfd < 0 {
        return None;
    }
    // Non-blocking so the reactor can poll it.
    unsafe {
        libc::fcntl(pidfd as RawFd, libc::F_SETFL, libc::O_NONBLOCK);
    }
    let file = unsafe { std::fs::File::from_raw_fd(pidfd as RawFd) };
    // SAFETY: the pidfd is owned by this File, is set non-blocking above,
    // and is never used outside the reactor.
    let afd = match unsafe { AsyncFd::register(file) } {
        Ok(a) => a,
        Err(_) => return None,
    };
    loop {
        let mut guard = match afd.readable().await {
            Ok(g) => g,
            Err(_) => return None,
        };
        let mut status: libc::c_int = 0;
        let r = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
        if r == pid {
            if libc::WIFEXITED(status) {
                return Some(libc::WEXITSTATUS(status));
            }
            return None; // killed by a signal
        }
        if r < 0 {
            return None;
        }
        guard.clear_ready();
    }
}

/// Wait for a tokio-spawned child (bwrap/docker) and report its exit code.
pub fn wait_tokio_child(mut child: tokio::process::Child) -> oneshot::Receiver<Option<i32>> {
    let (tx, rx) = oneshot::channel();
    tokio::spawn(async move {
        let code = child.wait().await.ok().and_then(|s| s.code());
        let _ = tx.send(code);
    });
    rx
}

async fn pump_stream<R>(reader: R, is_stderr: bool, tx: tokio::sync::mpsc::Sender<CmdChunk>)
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    let mut lines = tokio::io::BufReader::new(reader).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let chunk = if is_stderr {
            CmdChunk::Stderr(format!("{line}\n"))
        } else {
            CmdChunk::Stdout(format!("{line}\n"))
        };
        if tx.send(chunk).await.is_err() {
            break;
        }
    }
}

/// Stream a spawned child like `LocalOps` does: line pumps into a channel,
/// a deadline kills the process group, the exit code is the last chunk.
/// The per-run directory (if any) is removed when the stream ends.
/// The child stays alive inside the stream, so dropping the stream kills
/// it; once the exit code is known the child is disarmed.
pub fn stream_child(
    mut child: SpawnedChild,
    timeout: Option<Duration>,
) -> Pin<Box<dyn Stream<Item = CmdChunk> + Send>> {
    Box::pin(async_stream::stream! {
        let pid = child.pid;
        let stdout = child.stdout.take().expect("spawned child has stdout");
        let stderr = child.stderr.take().expect("spawned child has stderr");
        let mut exit_rx = child.exit_rx.take().expect("spawned child has wait channel");
        let run_dir = RunDirCleanup::new(child.run_dir.take());
        let (tx, mut rx) = tokio::sync::mpsc::channel::<CmdChunk>(64);
        {
            let tx = tx.clone();
            tokio::spawn(async move { pump_stream(stdout, false, tx).await });
        }
        {
            let tx = tx.clone();
            tokio::spawn(async move { pump_stream(stderr, true, tx).await });
        }
        drop(tx);
        let deadline = timeout.map(|t| tokio::time::Instant::now() + t);
        let mut timed_out = false;
        loop {
            let next = match deadline {
                Some(d) => match tokio::time::timeout_at(d, rx.recv()).await {
                    Ok(c) => c,
                    Err(_) => {
                        kill_tree(pid);
                        timed_out = true;
                        break;
                    }
                },
                None => rx.recv().await,
            };
            match next {
                Some(chunk) => yield chunk,
                None => break,
            }
        }
        if timed_out {
            let _ = tokio::time::timeout(Duration::from_secs(5), &mut exit_rx).await;
            child.disarm();
            yield CmdChunk::Exit(None);
        } else {
            // The pumps drained, so the child has exited; its code should
            // already be in the channel. Give it a short grace period.
            let code = match tokio::time::timeout(Duration::from_secs(5), &mut exit_rx).await {
                Ok(Ok(c)) => c,
                _ => None,
            };
            child.disarm();
            yield CmdChunk::Exit(code);
        }
        run_dir.remove().await;
        // `child` drops here; it is disarmed, so no signal is sent.
    })
}

/// Collect a child's whole output (used by the file operations).
/// Returns (exit code, stdout, stderr). Kills the child on timeout.
pub async fn collect_child(
    mut child: SpawnedChild,
    timeout: Duration,
) -> io::Result<(Option<i32>, Vec<u8>, Vec<u8>)> {
    let pid = child.pid;
    let mut stdout = child.stdout.take().expect("spawned child has stdout");
    let mut stderr = child.stderr.take().expect("spawned child has stderr");
    let mut exit_rx = child
        .exit_rx
        .take()
        .expect("spawned child has wait channel");
    let run_dir = RunDirCleanup::new(child.run_dir.take());
    let read_and_wait = async {
        let out_fut = async {
            let mut buf = Vec::new();
            stdout.read_to_end(&mut buf).await.map(|_| buf)
        };
        let err_fut = async {
            let mut buf = Vec::new();
            stderr.read_to_end(&mut buf).await.map(|_| buf)
        };
        let (out, err) = tokio::try_join!(out_fut, err_fut)?;
        let code = (&mut exit_rx)
            .await
            .map_err(|_| io::Error::other("sandbox child wait task ended unexpectedly"))?;
        Ok::<_, io::Error>((code, out, err))
    };
    let result = tokio::time::timeout(timeout, read_and_wait).await;
    let result = match result {
        Ok(result) => result,
        Err(_) => {
            kill_tree(pid);
            // Reap the child before releasing its run directory. The
            // wait task owns the pidfd and will finish after SIGKILL.
            let _ = tokio::time::timeout(Duration::from_secs(5), &mut exit_rx).await;
            Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "sandbox command timed out",
            ))
        }
    };
    if result.is_ok()
        || result
            .as_ref()
            .is_err_and(|e| e.kind() == io::ErrorKind::TimedOut)
    {
        child.disarm();
    }
    run_dir.remove().await;
    result
}
