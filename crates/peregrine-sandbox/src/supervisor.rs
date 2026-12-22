//! `SandboxOps`: the Kiri-style supervisor. One long-lived supervisor
//! (this process) spawns each tool call directly with `clone3` — no
//! dockerd, containerd, shim, or runc in the path — or drives `bwrap` /
//! `docker` when asked. Every tool call gets its own mount+pid+net+ipc
//! namespace, an overlay over a pre-unpacked minimal rootfs, and the
//! working directory bind-mounted at `/work`. Network is off by default
//! (no veth pair: veth create+delete is the dominant cost in Kiri's own
//! primitive table).
//!
//! Fail-closed: a sandbox that cannot be built returns an error, never a
//! silent host execution. The only way to run on the host is to select
//! `--sandbox local` explicitly.

use std::collections::HashMap;
use std::fs;
use std::io;
use std::io::{Read, Write};
use std::os::unix::io::{FromRawFd, RawFd};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::{Stream, StreamExt};
use peregrine_core::{CmdChunk, Ops};
use peregrine_tools::local_ops::unified_diff;
use peregrine_tools::{LocalOps, MAX_FILE_BYTES};
use tokio::io::unix::AsyncFd;
use tokio::sync::Mutex;

use crate::child::{
    self, ChildSpec, CHILD_CONTROL_FD, CHILD_STATUS_FD, CHILD_STDERR_FD, CHILD_STDIN_FD,
    CHILD_STDOUT_FD,
};
use crate::config::{SandboxBackend, SandboxConfig, SandboxInfo};
use crate::linux::{self, CloneArgs};
use crate::rootfs;
use crate::run::{self, RunDirCleanup, SpawnedChild};

/// Timeout for a sandboxed file operation (read/write/edit).
const FILE_OP_TIMEOUT: Duration = Duration::from_secs(30);
/// Timeout for the child to report its setup status after `clone3`.
const SPAWN_STATUS_TIMEOUT: Duration = Duration::from_secs(10);

/// A mutex per canonical path, so mutations to the same file serialize
/// while different files mutate in parallel. (Same shape as `LocalOps`.)
#[derive(Default)]
struct FileLocks {
    inner: Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>,
}

impl FileLocks {
    async fn lock(&self, path: &Path) -> tokio::sync::OwnedMutexGuard<()> {
        let entry = {
            let mut map = self.inner.lock().await;
            map.entry(path.to_path_buf()).or_default().clone()
        };
        entry.lock_owned().await
    }
}

/// One parked (pre-built, idle) sandbox. Its namespaces, mounts, and
/// overlay are already built; a tool call only has to send a command on
/// the control pipe and the child execs. Consumed by one checkout, never
/// reused dirty.
struct ParkedEntry {
    pid: i32,
    control_w: fs::File,
    stdout_r: fs::File,
    stderr_r: fs::File,
    run_dir: PathBuf,
}

/// Everything the spawn paths need, shared with the background pool
/// refill task.
struct Inner {
    config: SandboxConfig,
    rootfs: PathBuf,
    use_userns: bool,
    proc_mounted: AtomicBool,
    pool: Mutex<Vec<ParkedEntry>>,
    limit_mechanism: &'static str,
}

/// Run-dir ids are process-wide, not per `SandboxOps`: parallel tests
/// (and parallel agents) share one supervisor process, and two instances
/// starting their counters at 0 would collide on the same run dir.
static NEXT_RUN_ID: AtomicU64 = AtomicU64::new(0);

/// Serializes the `dup3`-to-100-104 + `clone3` sequence. The child ends
/// are positioned at FIXED descriptor numbers (100-104) so the child
/// can find them without a data channel; two threads doing that at once
/// would steal each other's descriptors. The lock is held only across
/// the synchronous fork (a few syscalls, no await inside), never across
/// the status read. The child inherits a copy of the locked mutex and
/// never touches it (it execs or exits), so there is no deadlock.
static SPAWN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub struct SandboxOps {
    inner: Arc<Inner>,
    local: LocalOps,
    locks: FileLocks,
}

impl SandboxOps {
    pub fn new(config: SandboxConfig) -> io::Result<Self> {
        rootfs::check_host_binaries()?;
        let mut config = config;
        let source = LocalOps::new(config.cwd.clone())?;
        let source_cwd = source.cwd().to_path_buf();
        fs::create_dir_all(&config.state_dir)?;
        config.state_dir = config.state_dir.canonicalize()?;
        if config.task_workspace {
            if config.state_dir.starts_with(&source_cwd) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "task workspace state_dir must be outside the source project",
                ));
            }
            let id = NEXT_RUN_ID.fetch_add(1, Ordering::Relaxed);
            let workspace_root = config
                .state_dir
                .join("workspaces")
                .join(format!("{}-{id}", std::process::id()));
            let workspace = workspace_root.join("project");
            fs::create_dir_all(&workspace_root)?;
            if let Err(error) = rootfs::copy_workspace(&source_cwd, &workspace) {
                let _ = fs::remove_dir_all(&workspace_root);
                return Err(error);
            }
            config.cwd = workspace;
        } else {
            config.cwd = source_cwd;
        }
        let local = LocalOps::new(config.cwd.clone())?;
        config.cwd = local.cwd().to_path_buf();
        fs::create_dir_all(config.state_dir.join("runs"))?;
        let rootfs = rootfs::prepare_rootfs(&config.state_dir)?;
        match config.backend {
            SandboxBackend::Bwrap => crate::bwrap::check_bwrap()?,
            SandboxBackend::Docker => crate::docker::check_docker()?,
            SandboxBackend::KiriStyle => {}
        }
        let limit_mechanism = detect_limit_mechanism();
        let use_userns = unsafe { libc::geteuid() } != 0;
        let inner = Arc::new(Inner {
            config,
            rootfs,
            use_userns,
            proc_mounted: AtomicBool::new(false),
            pool: Mutex::new(Vec::new()),
            limit_mechanism,
        });
        Ok(Self {
            inner,
            local,
            locks: FileLocks::default(),
        })
    }

    /// What the sandbox actually enforces, measured at construction and
    /// updated by each spawn. Report it; never silently degrade.
    pub fn info(&self) -> SandboxInfo {
        SandboxInfo {
            backend: self.inner.config.backend,
            limit_mechanism: self.inner.limit_mechanism,
            proc_mounted: self.inner.proc_mounted.load(Ordering::Relaxed),
            user_namespaces: self.inner.use_userns,
        }
    }

    /// Path to the task's effective writable workspace. In isolated task
    /// mode this is a fresh copy; otherwise it is the configured source cwd.
    pub fn workspace_path(&self) -> &Path {
        &self.inner.config.cwd
    }

    /// Fill the warm pool to `config.pool_size`. Cheap (~one cold spawn
    /// per entry); call once before the agent starts.
    pub async fn warm_up(&self) {
        self.inner.refill().await;
    }

    /// The sandbox path for a host path already resolved under the cwd.
    fn sandbox_path(&self, resolved: &Path) -> io::Result<String> {
        let rel = resolved.strip_prefix(self.local.cwd()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::PermissionDenied,
                "path escapes the working directory",
            )
        })?;
        let rel = rel.to_string_lossy();
        if rel.is_empty() {
            Ok("/work".to_string())
        } else {
            Ok(format!("/work/{rel}"))
        }
    }

    /// Read a file through the sandbox (`head -c` in a pooled sandbox).
    async fn read_via_sandbox(&self, sandbox_path: &str) -> io::Result<Vec<u8>> {
        let cmd = format!(
            "head -c {} -- {}",
            MAX_FILE_BYTES + 1,
            shell_quote(sandbox_path)
        );
        let child = self.inner.checkout(&cmd, None).await?;
        let (code, out, err) = run::collect_child(child, FILE_OP_TIMEOUT).await?;
        match code {
            Some(0) => Ok(out),
            Some(c) => Err(io::Error::other(format!(
                "sandbox read failed (exit {c}): {}",
                String::from_utf8_lossy(&err)
            ))),
            None => Err(io::Error::other("sandbox read was killed")),
        }
    }

    /// Write a file through the sandbox (cold spawn; the content travels
    /// on stdin, so a pooled sandbox — whose stdin is /dev/null — cannot
    /// do it).
    async fn write_via_sandbox(&self, sandbox_path: &str, content: &[u8]) -> io::Result<()> {
        let dir = match sandbox_path.rfind('/') {
            Some(0) => "/work".to_string(),
            Some(i) => sandbox_path[..i].to_string(),
            None => "/work".to_string(),
        };
        let cmd = format!(
            "mkdir -p -- {} && cat > {}",
            shell_quote(&dir),
            shell_quote(sandbox_path)
        );
        let child = self
            .inner
            .spawn_cold(&cmd, Some(content.to_vec()), None)
            .await?;
        let (code, _out, err) = run::collect_child(child, FILE_OP_TIMEOUT).await?;
        match code {
            Some(0) => Ok(()),
            Some(c) => Err(io::Error::other(format!(
                "sandbox write failed (exit {c}): {}",
                String::from_utf8_lossy(&err)
            ))),
            None => Err(io::Error::other("sandbox write was killed")),
        }
    }
}

impl Drop for SandboxOps {
    fn drop(&mut self) {
        // Best effort: kill parked children. The peregrine process dying
        // also kills them (PR_SET_PDEATHSIG in the child).
        if let Ok(pool) = self.inner.pool.try_lock() {
            for entry in pool.iter() {
                run::kill_tree(entry.pid);
            }
        }
    }
}

impl Ops for SandboxOps {
    fn read_file(
        &self,
        path: &Path,
        offset: Option<usize>,
        limit: Option<usize>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = io::Result<String>> + Send + '_>> {
        let resolved = self.local.resolve(path);
        Box::pin(async move {
            let path = resolved?;
            let meta = tokio::fs::metadata(&path).await?;
            if meta.len() > MAX_FILE_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::FileTooLarge,
                    format!(
                        "file is {} bytes, over the {} byte cap",
                        meta.len(),
                        MAX_FILE_BYTES
                    ),
                ));
            }
            let sandbox_path = self.sandbox_path(&path)?;
            let bytes = self.read_via_sandbox(&sandbox_path).await?;
            let text = String::from_utf8(bytes).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("file is not valid UTF-8: {e}"),
                )
            })?;
            let lines: Vec<&str> = text.lines().collect();
            let start = offset.unwrap_or(0).min(lines.len());
            let end = match limit {
                Some(n) => (start + n).min(lines.len()),
                None => lines.len(),
            };
            Ok(lines[start..end].join("\n"))
        })
    }

    fn write_file(
        &self,
        path: &Path,
        content: &str,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = io::Result<()>> + Send + '_>> {
        let resolved = self.local.resolve(path);
        let content = content.to_string();
        Box::pin(async move {
            if content.len() as u64 > MAX_FILE_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::FileTooLarge,
                    format!("content is over the {} byte cap", MAX_FILE_BYTES),
                ));
            }
            let path = resolved?;
            let _guard = self.locks.lock(&path).await;
            let sandbox_path = self.sandbox_path(&path)?;
            self.write_via_sandbox(&sandbox_path, content.as_bytes())
                .await
        })
    }

    fn edit_file(
        &self,
        path: &Path,
        edits: &[(String, String)],
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = io::Result<String>> + Send + '_>> {
        let resolved = self.local.resolve(path);
        let edits: Vec<(String, String)> = edits.to_vec();
        Box::pin(async move {
            let path = resolved?;
            let _guard = self.locks.lock(&path).await;
            let sandbox_path = self.sandbox_path(&path)?;
            let bytes = self.read_via_sandbox(&sandbox_path).await?;
            let original = String::from_utf8(bytes).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("file is not valid UTF-8: {e}"),
                )
            })?;
            // Every edit is matched against the ORIGINAL file: each
            // old_text must occur exactly once there.
            for (old, _) in &edits {
                let count = original.matches(old.as_str()).count();
                if count == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::NotFound,
                        format!("old_text not found in file: {old:?}"),
                    ));
                }
                if count > 1 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("old_text is not unique in file (occurs {count} times): {old:?}"),
                    ));
                }
            }
            let mut updated = original.clone();
            for (old, new) in &edits {
                updated = updated.replacen(old.as_str(), new.as_str(), 1);
            }
            self.write_via_sandbox(&sandbox_path, updated.as_bytes())
                .await?;
            Ok(unified_diff(&path, &original, &updated))
        })
    }

    fn run_command(
        &self,
        cmd: &str,
        timeout: Option<Duration>,
    ) -> std::pin::Pin<Box<dyn Stream<Item = CmdChunk> + Send + '_>> {
        let cmd = cmd.to_string();
        let inner = Arc::clone(&self.inner);
        Box::pin(async_stream::stream! {
            let child = match inner.checkout(&cmd, timeout).await {
                Ok(c) => c,
                Err(e) => {
                    yield CmdChunk::Stderr(format!("sandbox spawn failed: {e}\n"));
                    yield CmdChunk::Exit(None);
                    return;
                }
            };
            let mut stream = run::stream_child(child, timeout);
            while let Some(chunk) = stream.next().await {
                yield chunk;
            }
        })
    }
}

// ------------------------------------------------------------------ Inner

impl Inner {
    /// Check out a sandbox for one bash tool call: a warm parked entry
    /// when one is live, else a cold spawn. Refills the pool in the
    /// background after a cold spawn.
    async fn checkout(
        self: &Arc<Self>,
        cmd: &str,
        timeout: Option<Duration>,
    ) -> io::Result<SpawnedChild> {
        match self.config.backend {
            SandboxBackend::KiriStyle => {
                let mut pool = self.pool.lock().await;
                while let Some(entry) = pool.pop() {
                    // Liveness check: a parked child that died is discarded.
                    if unsafe { libc::kill(entry.pid, 0) } == 0 {
                        drop(pool);
                        let child = self.activate_parked(entry, cmd).await;
                        if child.is_ok() {
                            self.refill_background();
                        }
                        return child;
                    }
                    let _ = tokio::fs::remove_dir_all(&entry.run_dir).await;
                }
                drop(pool);
                let child = self.spawn_cold(cmd, None, timeout).await;
                if child.is_ok() {
                    self.refill_background();
                }
                child
            }
            SandboxBackend::Bwrap => crate::bwrap::spawn_bwrap(&self.config, cmd, None).await,
            SandboxBackend::Docker => crate::docker::spawn_docker(&self.config, cmd, None).await,
        }
    }

    /// Spawn a replacement pool entry in the background (kiri-style only).
    fn refill_background(self: &Arc<Self>) {
        if self.config.backend != SandboxBackend::KiriStyle || self.config.pool_size == 0 {
            return;
        }
        let inner = Arc::clone(self);
        tokio::spawn(async move {
            inner.refill().await;
        });
    }

    /// Fill the pool to `pool_size`, stopping on the first spawn failure
    /// (a broken backend must not spin). Kiri-style only: bwrap/docker
    /// spawn cold on every call and have no pool.
    async fn refill(&self) {
        if self.config.backend != SandboxBackend::KiriStyle || self.config.pool_size == 0 {
            return;
        }
        loop {
            let n = self.pool.lock().await.len();
            if n >= self.config.pool_size {
                break;
            }
            match self.spawn_parked().await {
                Ok(entry) => {
                    self.pool.lock().await.push(entry);
                }
                Err(_) => break,
            }
        }
    }

    /// Spawn a parked sandbox (namespaces + mounts + overlay built, then
    /// blocked on the control pipe). Returns the pool entry.
    async fn spawn_parked(&self) -> io::Result<ParkedEntry> {
        let run_dir = self.fresh_run_dir()?;
        let cleanup = RunDirCleanup::new(Some(run_dir.clone()));
        let (upper, work, merged) = rootfs::prepare_run_dirs(&run_dir)?;
        let spec = self.build_spec(&upper, &work, &merged, "", true)?;
        let fork = self.clone3_fork(&spec, false, true)?;
        let (proc_mounted, _status) = match read_status(fork.status_r).await {
            Ok(status) => status,
            Err(error) => {
                run::kill_tree(fork.pid);
                return Err(error);
            }
        };
        self.proc_mounted.store(proc_mounted, Ordering::Relaxed);
        cleanup.keep();
        Ok(ParkedEntry {
            pid: fork.pid,
            control_w: fork.control_w.expect("parked spawn has a control pipe"),
            stdout_r: fork.stdout_r,
            stderr_r: fork.stderr_r,
            run_dir,
        })
    }

    /// Spawn a cold sandbox for one command. `stdin_data` (for file
    /// writes) travels on a pipe the child reads as stdin.
    async fn spawn_cold(
        &self,
        cmd: &str,
        stdin_data: Option<Vec<u8>>,
        timeout: Option<Duration>,
    ) -> io::Result<SpawnedChild> {
        let run_dir = self.fresh_run_dir()?;
        let cleanup = RunDirCleanup::new(Some(run_dir.clone()));
        let (upper, work, merged) = rootfs::prepare_run_dirs(&run_dir)?;
        let cpu_seconds = timeout.map(|t| t.as_secs()).unwrap_or(0);
        let spec = self.build_spec(&upper, &work, &merged, cmd, false)?;
        let spec = ChildSpec {
            cpu_seconds,
            ..spec
        };
        let has_stdin = stdin_data.is_some();
        let fork = self.clone3_fork(&spec, has_stdin, false)?;
        if let (Some(data), Some(w)) = (stdin_data, fork.stdin_w) {
            // Write the content concurrently: a >64 KiB write would block
            // until the child reads, so it must not wait for the status.
            tokio::spawn(async move {
                let mut f = tokio::fs::File::from_std(w);
                let _ = tokio::io::AsyncWriteExt::write_all(&mut f, &data).await;
            });
        }
        let (proc_mounted, _status) = match read_status(fork.status_r).await {
            Ok(status) => status,
            Err(error) => {
                run::kill_tree(fork.pid);
                return Err(error);
            }
        };
        self.proc_mounted.store(proc_mounted, Ordering::Relaxed);
        cleanup.keep();
        Ok(SpawnedChild {
            pid: fork.pid,
            stdout: Some(Box::new(tokio::fs::File::from_std(fork.stdout_r))),
            stderr: Some(Box::new(tokio::fs::File::from_std(fork.stderr_r))),
            exit_rx: Some(run::wait_clone3_child(fork.pid)),
            run_dir: Some(run_dir),
        })
    }

    /// Send a command to a parked sandbox and turn it into a running child.
    async fn activate_parked(&self, entry: ParkedEntry, cmd: &str) -> io::Result<SpawnedChild> {
        let mut control = entry.control_w;
        let bytes = cmd.as_bytes();
        let len = (bytes.len() as u32).to_le_bytes();
        let mut payload = Vec::with_capacity(4 + bytes.len());
        payload.extend_from_slice(&len);
        payload.extend_from_slice(bytes);
        if let Err(e) = control.write_all(&payload) {
            run::kill_tree(entry.pid);
            let _ = tokio::fs::remove_dir_all(&entry.run_dir).await;
            return Err(e);
        }
        drop(control); // the child read the command; close our end
        Ok(SpawnedChild {
            pid: entry.pid,
            stdout: Some(Box::new(tokio::fs::File::from_std(entry.stdout_r))),
            stderr: Some(Box::new(tokio::fs::File::from_std(entry.stderr_r))),
            exit_rx: Some(run::wait_clone3_child(entry.pid)),
            run_dir: Some(entry.run_dir),
        })
    }

    fn fresh_run_dir(&self) -> io::Result<PathBuf> {
        let id = NEXT_RUN_ID.fetch_add(1, Ordering::Relaxed);
        Ok(self
            .config
            .run_dir(&format!("{}-{}", std::process::id(), id)))
    }

    fn build_spec(
        &self,
        upper: &Path,
        work: &Path,
        merged: &Path,
        command: &str,
        parked: bool,
    ) -> io::Result<ChildSpec> {
        let overlay_opts = format!(
            "lowerdir={},upperdir={},workdir={}",
            self.rootfs.display(),
            upper.display(),
            work.display()
        );
        let (uid_map, gid_map) = if self.use_userns {
            (
                format!("0 {} 1", unsafe { libc::geteuid() }),
                format!("0 {} 1", unsafe { libc::getegid() }),
            )
        } else {
            (String::new(), String::new())
        };
        ChildSpec::new(
            &self.rootfs.to_string_lossy(),
            &upper.to_string_lossy(),
            &work.to_string_lossy(),
            &merged.to_string_lossy(),
            &self.config.cwd.to_string_lossy(),
            &overlay_opts,
            command,
            &uid_map,
            &gid_map,
            self.use_userns,
            parked,
            self.config.memory_bytes,
            self.config.pids_max,
            0, // cpu_seconds: set by the caller for cold spawns
        )
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))
    }

    /// Create the pipes, position their ends at fds 100-104, and `clone3`.
    /// In the child this never returns (`child_main` execs or exits).
    /// In the parent it returns the child's pid and the supervisor's ends.
    fn clone3_fork(
        &self,
        spec: &ChildSpec,
        has_stdin: bool,
        parked: bool,
    ) -> io::Result<Clone3Fork> {
        // Serialize the fixed-fd positioning + clone3 (see SPAWN_LOCK).
        let _spawn_guard = SPAWN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut owned: Vec<RawFd> = Vec::new();
        let pipe = |owned: &mut Vec<RawFd>| -> io::Result<(RawFd, RawFd)> {
            let mut fds = [0; 2];
            if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
                return Err(io::Error::last_os_error());
            }
            owned.push(fds[0]);
            owned.push(fds[1]);
            Ok((fds[0], fds[1]))
        };
        let (r_out, w_out) = pipe(&mut owned)?;
        let (r_err, w_err) = pipe(&mut owned)?;
        let (r_stat, w_stat) = pipe(&mut owned)?;
        let (r_in, w_in) = if has_stdin {
            let (r, w) = pipe(&mut owned)?;
            (Some(r), Some(w))
        } else {
            (None, None)
        };
        let (r_ctl, w_ctl) = if parked {
            let (r, w) = pipe(&mut owned)?;
            (Some(r), Some(w))
        } else {
            (None, None)
        };
        // Stdin source: the pipe read end, or /dev/null for a plain run.
        let null_fd = if !has_stdin {
            let fd = unsafe { libc::open(c"/dev/null".as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
            if fd < 0 {
                for fd in owned {
                    unsafe { libc::close(fd) };
                }
                return Err(io::Error::last_os_error());
            }
            owned.push(fd);
            Some(fd)
        } else {
            None
        };
        // Position the child ends at 100-104, then drop the originals.
        let place = |src: RawFd, target: RawFd, owned: &mut Vec<RawFd>| -> io::Result<()> {
            let r = unsafe { libc::dup3(src, target, libc::O_CLOEXEC) };
            if r < 0 {
                return Err(io::Error::last_os_error());
            }
            owned.retain(|&f| f != src);
            unsafe { libc::close(src) };
            Ok(())
        };
        let stdin_src = if has_stdin {
            r_in.unwrap()
        } else {
            null_fd.unwrap()
        };
        if let Err(e) = (|| -> io::Result<()> {
            place(stdin_src, CHILD_STDIN_FD, &mut owned)?;
            place(w_out, CHILD_STDOUT_FD, &mut owned)?;
            place(w_err, CHILD_STDERR_FD, &mut owned)?;
            place(w_stat, CHILD_STATUS_FD, &mut owned)?;
            if let Some(r) = r_ctl {
                place(r, CHILD_CONTROL_FD, &mut owned)?;
            }
            Ok(())
        })() {
            for fd in owned {
                unsafe { libc::close(fd) };
            }
            return Err(e);
        }
        let mut flags: u64 = (libc::CLONE_NEWNS
            | libc::CLONE_NEWPID
            | libc::CLONE_NEWNET
            | libc::CLONE_NEWIPC
            | libc::CLONE_NEWUTS) as u64;
        if self.use_userns {
            flags |= libc::CLONE_NEWUSER as u64;
        }
        let args = CloneArgs {
            flags,
            exit_signal: libc::SIGCHLD as u64,
            ..Default::default()
        };
        let ret = unsafe { linux::clone3(&args) };
        let pid = match ret {
            Ok(0) => unsafe { child::child_main(spec) },
            Ok(pid) => pid,
            Err(e) => {
                for fd in [100, 101, 102, 103, 104] {
                    unsafe { libc::close(fd) };
                }
                for fd in owned {
                    unsafe { libc::close(fd) };
                }
                return Err(e);
            }
        };
        // Parent: drop the 100-104 dups; keep the supervisor's ends.
        for fd in [100, 101, 102, 103, 104] {
            unsafe { libc::close(fd) };
        }
        Ok(Clone3Fork {
            pid,
            stdout_r: unsafe { fs::File::from_raw_fd(r_out) },
            stderr_r: unsafe { fs::File::from_raw_fd(r_err) },
            status_r: unsafe { fs::File::from_raw_fd(r_stat) },
            stdin_w: w_in.map(|fd| unsafe { fs::File::from_raw_fd(fd) }),
            control_w: w_ctl.map(|fd| unsafe { fs::File::from_raw_fd(fd) }),
        })
    }
}

/// The supervisor's ends of a `clone3` spawn.
struct Clone3Fork {
    pid: i32,
    stdout_r: fs::File,
    stderr_r: fs::File,
    status_r: fs::File,
    stdin_w: Option<fs::File>,
    control_w: Option<fs::File>,
}

/// Read the child's 2-byte status report: `R` + proc flag on success,
/// `E <step> <errno>` on a setup failure, EOF if it died first.
async fn read_status(status_r: fs::File) -> io::Result<(bool, Vec<u8>)> {
    unsafe {
        libc::fcntl(
            std::os::unix::io::AsRawFd::as_raw_fd(&status_r),
            libc::F_SETFL,
            libc::O_NONBLOCK,
        );
    }
    // SAFETY: the status pipe read end is owned by this File, is set
    // non-blocking above, and is never used outside the reactor.
    let afd = unsafe { AsyncFd::register(status_r)? };
    let mut buf = [0u8; 512];
    let n = tokio::time::timeout(SPAWN_STATUS_TIMEOUT, async {
        loop {
            let mut guard = afd.readable().await?;
            match afd.get_ref().read(&mut buf) {
                Ok(n) => return Ok::<usize, io::Error>(n),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    guard.clear_ready();
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
    })
    .await
    .map_err(|_| {
        io::Error::new(
            io::ErrorKind::TimedOut,
            "sandbox child did not report status",
        )
    })??;
    if n == 0 {
        return Err(io::Error::other(
            "sandbox child exited before reporting status",
        ));
    }
    match buf[0] {
        b'R' => Ok((n >= 2 && buf[1] == b'1', buf[..n].to_vec())),
        b'E' => Err(io::Error::other(format!(
            "sandbox setup failed: {}",
            String::from_utf8_lossy(&buf[1..n]).trim()
        ))),
        other => Err(io::Error::other(format!(
            "sandbox child sent an unknown status byte: {other}"
        ))),
    }
}

/// Detect how resource limits can be enforced: cgroup v2 controllers
/// when the unified hierarchy exposes them, else `RLIMIT_*` in the child.
fn detect_limit_mechanism() -> &'static str {
    match fs::read_to_string("/sys/fs/cgroup/cgroup.controllers") {
        Ok(controllers) => {
            let has = |name: &str| controllers.split_whitespace().any(|c| c == name);
            if has("memory") && has("pids") && has("cpu") {
                "cgroup-v2"
            } else {
                "rlimit"
            }
        }
        Err(_) => "rlimit",
    }
}

/// POSIX single-quote a string for `sh -c`.
fn shell_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for c in s.chars() {
        if c == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(c);
        }
    }
    out.push('\'');
    out
}
