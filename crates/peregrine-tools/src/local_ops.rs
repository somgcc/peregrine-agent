//! `LocalOps`: the host implementation of `Ops`.
//!
//! Path confinement: every path resolves under the working directory,
//! symlink-aware via canonicalization. Per-file mutation queue: a mutex
//! keyed by canonical path serializes mutations to the same file while
//! different files mutate in parallel.

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use futures::Stream;
use peregrine_core::{CmdChunk, Ops};
use tokio::sync::Mutex;

pub use crate::edit::unified_diff;
use crate::edit::apply_edits;

/// Maximum file size `LocalOps` will read, write, or produce by editing in
/// one call (1 MB).
pub const MAX_FILE_BYTES: u64 = 1_000_000;

/// A mutex per canonical path, so mutations to the same file serialize
/// while different files mutate in parallel.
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

pub struct LocalOps {
    cwd: PathBuf,
    locks: FileLocks,
}

impl LocalOps {
    /// Canonicalize the working directory once; all later resolutions are
    /// checked against it.
    pub fn new(cwd: PathBuf) -> io::Result<Self> {
        Ok(Self {
            cwd: cwd.canonicalize()?,
            locks: FileLocks::default(),
        })
    }

    pub fn cwd(&self) -> &Path {
        &self.cwd
    }

    /// Resolve a path under the working directory, symlink-aware. A path
    /// that does not exist yet resolves through its nearest existing
    /// ancestor (so `write` can create new files in new directories).
    /// Anything escaping the working directory is refused.
    pub fn resolve(&self, path: &Path) -> io::Result<PathBuf> {
        let joined = if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.cwd.join(path)
        };
        let normalized = normalize_lexical(&joined);
        let canonical = match normalized.canonicalize() {
            Ok(p) => p,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                // Walk up to the nearest existing ancestor, then re-append
                // the missing components (which contain no `..` after
                // lexical normalization, so the result stays under the
                // canonical ancestor).
                let mut ancestor = normalized.as_path();
                let mut missing: Vec<std::ffi::OsString> = Vec::new();
                loop {
                    match std::fs::symlink_metadata(ancestor) {
                        Ok(_) => {
                            // Do not treat a dangling symlink as a missing
                            // path component: writes would follow it later.
                            let mut canonical = ancestor.canonicalize()?;
                            for comp in missing.iter().rev() {
                                canonical.push(comp);
                            }
                            break canonical;
                        }
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => return Err(e),
                    }
                    let name = ancestor.file_name().ok_or_else(|| {
                        io::Error::new(io::ErrorKind::NotFound, "path has no existing ancestor")
                    })?;
                    missing.push(name.to_os_string());
                    ancestor = ancestor.parent().ok_or_else(|| {
                        io::Error::new(io::ErrorKind::NotFound, "path has no parent")
                    })?;
                }
            }
            Err(error) => return Err(error),
        };
        if !canonical.starts_with(&self.cwd) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("path escapes the working directory: {}", path.display()),
            ));
        }
        Ok(canonical)
    }
}

impl Ops for LocalOps {
    fn read_file(
        &self,
        path: &Path,
        offset: Option<usize>,
        limit: Option<usize>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = io::Result<String>> + Send + '_>> {
        let resolved = self.resolve(path);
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
            let text = tokio::fs::read_to_string(&path).await?;
            let lines: Vec<&str> = text.lines().collect();
            let start = offset.unwrap_or(0).min(lines.len());
            let end = match limit {
                Some(n) => start.saturating_add(n).min(lines.len()),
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
        let resolved = self.resolve(path);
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
            if let Some(parent) = path.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            tokio::fs::write(&path, content).await
        })
    }

    fn edit_file(
        &self,
        path: &Path,
        edits: &[(String, String)],
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = io::Result<String>> + Send + '_>> {
        let resolved = self.resolve(path);
        let edits: Vec<(String, String)> = edits.to_vec();
        Box::pin(async move {
            let path = resolved?;
            let _guard = self.locks.lock(&path).await;
            let original = tokio::fs::read_to_string(&path).await?;
            let updated = apply_edits(&original, &edits)?;
            tokio::fs::write(&path, &updated).await?;
            Ok(unified_diff(&path, &original, &updated))
        })
    }

    fn run_command(
        &self,
        cmd: &str,
        timeout: Option<Duration>,
    ) -> std::pin::Pin<Box<dyn Stream<Item = CmdChunk> + Send + '_>> {
        let cmd = cmd.to_string();
        let cwd = self.cwd.clone();
        Box::pin(async_stream::stream! {
            let mut child = match spawn_shell(&cmd, &cwd) {
                Ok(c) => c,
                Err(e) => {
                    yield CmdChunk::Stderr(format!("failed to spawn shell: {e}\n"));
                    yield CmdChunk::Exit(None);
                    return;
                }
            };
            let pid = child.id();
            let mut group_guard = ProcessGroupGuard { pid };
            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            let (tx, mut rx) = tokio::sync::mpsc::channel::<CmdChunk>(64);
            if let Some(out) = stdout {
                let tx = tx.clone();
                tokio::spawn(async move { pump_stream(out, false, tx).await });
            }
            if let Some(err) = stderr {
                let tx = tx.clone();
                tokio::spawn(async move { pump_stream(err, true, tx).await });
            }
            drop(tx);
            let deadline = timeout.map(|t| tokio::time::Instant::now() + t);
            loop {
                let next = match deadline {
                    Some(d) => match tokio::time::timeout_at(d, rx.recv()).await {
                        Ok(c) => c,
                        Err(_) => {
                            // Timeout: kill the whole process group.
                            kill_process_group(pid);
                            group_guard.pid = None;
                            let _ = child.kill().await;
                            yield CmdChunk::Exit(None);
                            return;
                        }
                    },
                    None => rx.recv().await,
                };
                match next {
                    Some(chunk) => yield chunk,
                    None => break,
                }
            }
            let status = child.wait().await;
            group_guard.pid = None;
            match status {
                Ok(status) => yield CmdChunk::Exit(status.code()),
                Err(_) => yield CmdChunk::Exit(None),
            }
        })
    }
}

/// Kills the child's whole process group if the stream is dropped before
/// completion (e.g. user Ctrl-C or the agent's outer tool timeout drops the
/// stream). Disarmed on timeout or after the child is reaped so a reused
/// process group id is never signalled later.
struct ProcessGroupGuard {
    pid: Option<u32>,
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        kill_process_group(self.pid);
    }
}

pub async fn pump_stream<R>(
    mut reader: R,
    is_stderr: bool,
    tx: tokio::sync::mpsc::Sender<CmdChunk>,
) where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    let mut buf = [0u8; 8192];
    let mut pending: Vec<u8> = Vec::new();
    loop {
        match tokio::io::AsyncReadExt::read(&mut reader, &mut buf).await {
            Ok(0) => break,
            Ok(n) => {
                pending.extend_from_slice(&buf[..n]);
                let mut start = 0usize;
                while let Some(rel) = pending[start..].iter().position(|&b| b == b'\n') {
                    let nl = start + rel;
                    let mut end = nl;
                    if end > start && pending[end - 1] == b'\r' {
                        end -= 1;
                    }
                    let mut text = String::from_utf8_lossy(&pending[start..end]).into_owned();
                    text.push('\n');
                    let chunk = if is_stderr {
                        CmdChunk::Stderr(text)
                    } else {
                        CmdChunk::Stdout(text)
                    };
                    if tx.send(chunk).await.is_err() {
                        return;
                    }
                    start = nl + 1;
                }
                if start > 0 {
                    pending.drain(..start);
                }
            }
            Err(_) => break,
        }
    }
    if !pending.is_empty() {
        let mut text = String::from_utf8_lossy(&pending).into_owned();
        text.push('\n');
        let chunk = if is_stderr {
            CmdChunk::Stderr(text)
        } else {
            CmdChunk::Stdout(text)
        };
        let _ = tx.send(chunk).await;
    }
}

#[cfg(unix)]
fn spawn_shell(cmd: &str, cwd: &Path) -> io::Result<tokio::process::Child> {
    // kill_on_drop kills the direct shell child; ProcessGroupGuard above
    // kills the whole process group on stream drop.
    tokio::process::Command::new("sh")
        .arg("-c")
        .arg(cmd)
        .current_dir(cwd)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .process_group(0)
        .kill_on_drop(true)
        .spawn()
}

#[cfg(not(unix))]
fn spawn_shell(cmd: &str, cwd: &Path) -> io::Result<tokio::process::Child> {
    // Stock Windows has no `sh`; cmd.exe is the shell that exists.
    tokio::process::Command::new("cmd")
        .arg("/C")
        .arg(cmd)
        .current_dir(cwd)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
}

/// Kill a process group (Unix) so a timed-out command's children die too.
#[cfg(unix)]
fn kill_process_group(pid: Option<u32>) {
    if let Some(pid) = pid {
        unsafe {
            libc::killpg(pid as i32, libc::SIGKILL);
        }
    }
}

#[cfg(not(unix))]
fn kill_process_group(_pid: Option<u32>) {}

/// Resolve `.` and `..` lexically (no filesystem access). The result is
/// absolute when the input is absolute.
fn normalize_lexical(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[tokio::test]
    async fn dangling_symlink_is_not_treated_as_missing_path() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let target = outside.path().join("created.txt");
        std::os::unix::fs::symlink(&target, dir.path().join("link.txt")).unwrap();
        let ops = LocalOps::new(dir.path().to_path_buf()).unwrap();

        assert!(ops
            .write_file(Path::new("link.txt"), "outside")
            .await
            .is_err());
        assert!(!target.exists());
    }

    #[tokio::test]
    async fn edits_match_and_replace_ranges_in_the_original_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("source.txt");
        tokio::fs::write(&path, "first\nsecond\n").await.unwrap();
        let ops = LocalOps::new(dir.path().to_path_buf()).unwrap();

        ops.edit_file(
            Path::new("source.txt"),
            &[
                ("first".to_string(), "second".to_string()),
                ("second".to_string(), "THIRD".to_string()),
            ],
        )
        .await
        .unwrap();

        assert_eq!(
            tokio::fs::read_to_string(path).await.unwrap(),
            "second\nTHIRD\n"
        );
    }

    #[tokio::test]
    async fn overlapping_edit_ranges_fail_without_mutating_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("source.txt");
        tokio::fs::write(&path, "abcdef").await.unwrap();
        let ops = LocalOps::new(dir.path().to_path_buf()).unwrap();

        assert!(ops
            .edit_file(
                Path::new("source.txt"),
                &[
                    ("abc".to_string(), "X".to_string()),
                    ("cde".to_string(), "Y".to_string()),
                ],
            )
            .await
            .is_err());
        assert_eq!(tokio::fs::read_to_string(path).await.unwrap(), "abcdef");
    }

    #[test]
    fn diff_shows_changed_lines_with_context() {
        let old = "a\nb\nc\nd\ne\nf\ng\n";
        let new = "a\nb\nc\nD\ne\nf\ng\n";
        let diff = unified_diff(Path::new("x.txt"), old, new);
        assert!(diff.contains("--- a/x.txt"));
        assert!(diff.contains("+++ b/x.txt"));
        assert!(diff.contains("-d\n"));
        assert!(diff.contains("+D\n"));
        assert!(diff.contains(" c\n"));
        assert!(diff.contains(" e\n"));
    }

    #[test]
    fn diff_of_identical_files_is_empty() {
        let diff = unified_diff(Path::new("x.txt"), "a\nb\n", "a\nb\n");
        assert!(diff.is_empty());
    }

    #[tokio::test]
    async fn read_limit_usize_max_does_not_panic_or_overflow() {
        let dir = tempfile::tempdir().unwrap();
        tokio::fs::write(dir.path().join("a.txt"), "hello\nworld\n")
            .await
            .unwrap();
        let ops = LocalOps::new(dir.path().to_path_buf()).unwrap();
        let out = ops
            .read_file(Path::new("a.txt"), Some(1), Some(usize::MAX))
            .await
            .unwrap();
        assert_eq!(out, "world");
    }

    #[tokio::test]
    async fn bash_output_with_invalid_utf8_keeps_following_lines() {
        use futures::StreamExt;
        let dir = tempfile::tempdir().unwrap();
        let ops = LocalOps::new(dir.path().to_path_buf()).unwrap();
        let mut stream = ops.run_command("printf '\\377\\n'; echo AFTER_MARKER", None);
        let mut all = String::new();
        while let Some(chunk) = stream.next().await {
            match chunk {
                CmdChunk::Stdout(s) | CmdChunk::Stderr(s) => all.push_str(&s),
                CmdChunk::Exit(code) => assert_eq!(code, Some(0)),
            }
        }
        assert!(all.contains('\u{fffd}'), "{all:?}");
        assert!(all.contains("AFTER_MARKER"), "{all:?}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn dropping_bash_stream_kills_background_process_group() {
        use futures::StreamExt;
        let dir = tempfile::tempdir().unwrap();
        let ops = LocalOps::new(dir.path().to_path_buf()).unwrap();
        let mut stream = ops.run_command(
            "sleep 30 & bg=$!; echo BG_PID=$bg; sleep 30",
            Some(Duration::from_secs(60)),
        );
        let mut bg_pid: Option<i32> = None;
        while let Some(chunk) = tokio::time::timeout(Duration::from_secs(5), stream.next())
            .await
            .unwrap()
        {
            if let CmdChunk::Stdout(text) = chunk {
                if let Some(rest) = text.strip_prefix("BG_PID=") {
                    bg_pid = rest.trim().parse().ok();
                    break;
                }
            }
        }
        let bg_pid = bg_pid.expect("shell printed background pid");
        drop(stream);
        let _ = ops;

        let mut exited = false;
        for _ in 0..40 {
            let r = unsafe { libc::kill(bg_pid, 0) };
            if r != 0 {
                exited = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        if !exited {
            unsafe { libc::kill(bg_pid, libc::SIGKILL) };
        }
        assert!(exited, "background child {bg_pid} survived stream drop");
    }
}
