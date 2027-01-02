#![cfg(target_os = "linux")]

//! Integration tests for `SandboxOps`: confinement, network-off,
//! limits, streaming, timeouts, and the file operations. These run
//! against the real sandbox on this machine (kiri-style as root, bwrap
//! as the fallback); the docker backend is only checked to fail closed
//! when docker is absent.

use std::path::Path;
use std::time::{Duration, Instant};

use futures::StreamExt;
use peregrine_core::{CmdChunk, Ops};
use peregrine_sandbox::{SandboxBackend, SandboxConfig, SandboxOps};

/// Run a command through `ops` and collect (stdout, stderr, exit code).
async fn run_collect(
    ops: &SandboxOps,
    cmd: &str,
    timeout: Option<Duration>,
) -> (String, String, Option<i32>) {
    let mut out = String::new();
    let mut err = String::new();
    let mut code = None;
    let mut stream = ops.run_command(cmd, timeout);
    while let Some(chunk) = stream.next().await {
        match chunk {
            CmdChunk::Stdout(s) => out.push_str(&s),
            CmdChunk::Stderr(s) => err.push_str(&s),
            CmdChunk::Exit(c) => code = c,
        }
    }
    (out, err, code)
}


/// The kiri-style backend needs an unprivileged user namespace with
/// capabilities. Ubuntu 24.04+ (incl. GitHub's ubuntu runners) sets
/// `kernel.apparmor_restrict_unprivileged_userns=1`, which strips those
/// capabilities from binaries without an AppArmor profile: child setup
/// then fails at `setgroups` with EACCES and the backend fails closed
/// (bwrap, which ships a profile, is the fallback there). Skip the
/// kiri tests on such hosts instead of failing the whole suite; they
/// still run as root and on unrestricted hosts.
fn kiri_unavailable() -> bool {
    let euid_is_root = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status
                .lines()
                .find(|l| l.starts_with("Uid:"))
                .and_then(|l| l.split_whitespace().nth(2).map(|euid| euid == "0"))
        })
        .unwrap_or(false);
    if euid_is_root {
        return false;
    }
    let restricted = std::fs::read_to_string("/proc/sys/kernel/apparmor_restrict_unprivileged_userns")
        .map(|v| v.trim() == "1")
        .unwrap_or(false);
    let clone_disabled = std::fs::read_to_string("/proc/sys/kernel/unprivileged_userns_clone")
        .map(|v| v.trim() == "0")
        .unwrap_or(false);
    let no_namespaces = std::fs::read_to_string("/proc/sys/user/max_user_namespaces")
        .map(|v| v.trim() == "0")
        .unwrap_or(false);
    restricted || clone_disabled || no_namespaces
}

macro_rules! skip_if_kiri_unavailable {
    () => {
        if kiri_unavailable() {
            eprintln!("skipping: unprivileged user namespaces restricted on this host");
            return;
        }
    };
}

fn kiri_ops(cwd: &Path) -> SandboxOps {
    SandboxOps::new(SandboxConfig::kiri_style(cwd.to_path_buf()))
        .expect("kiri-style SandboxOps builds on this machine")
}

fn bwrap_ops(cwd: &Path) -> SandboxOps {
    SandboxOps::new(SandboxConfig::bwrap(cwd.to_path_buf()))
        .expect("bwrap SandboxOps builds on this machine")
}

#[tokio::test]
async fn kiri_style_runs_bash_and_streams() {
    skip_if_kiri_unavailable!();
    let dir = tempfile::tempdir().unwrap();
    let ops = kiri_ops(dir.path());
    let (out, err, code) = run_collect(&ops, "echo hello; echo oops >&2", None).await;
    assert_eq!(out, "hello\n");
    assert_eq!(err, "oops\n");
    assert_eq!(code, Some(0));
}

#[tokio::test]
async fn kiri_style_sees_only_the_static_etc_passwd() {
    skip_if_kiri_unavailable!();
    let dir = tempfile::tempdir().unwrap();
    let ops = kiri_ops(dir.path());
    let (out, _err, code) = run_collect(&ops, "cat /etc/passwd", None).await;
    assert_eq!(code, Some(0));
    // The sandbox's /etc/passwd is the static file (root only); the
    // host's users (daemon, nobody, …) must not leak through.
    assert_eq!(out, "root:x:0:0:root:/root:/bin/sh\n");
}

#[tokio::test]
async fn kiri_style_cannot_see_the_host_root() {
    skip_if_kiri_unavailable!();
    let dir = tempfile::tempdir().unwrap();
    let ops = kiri_ops(dir.path());
    let (out, _err, code) = run_collect(&ops, "ls /", None).await;
    assert_eq!(code, Some(0));
    assert!(out.contains("work"), "sandbox root should contain /work");
    assert!(
        !out.split_whitespace().any(|e| e == "home"),
        "host /home must not be visible, got: {out}"
    );
}

#[tokio::test]
async fn kiri_style_cannot_write_to_usr_or_sys() {
    skip_if_kiri_unavailable!();
    let dir = tempfile::tempdir().unwrap();
    let ops = kiri_ops(dir.path());
    let (_out, _err, code) = run_collect(&ops, "touch /usr/evil", None).await;
    assert_ne!(code, Some(0), "writing to read-only /usr must fail");
    let (_out, _err, code) = run_collect(&ops, "touch /sys/evil", None).await;
    assert_ne!(code, Some(0), "writing to read-only /sys must fail");
}

#[tokio::test]
async fn kiri_style_seccomp_denies_mount() {
    skip_if_kiri_unavailable!();
    let dir = tempfile::tempdir().unwrap();
    let ops = kiri_ops(dir.path());
    // The mountpoint must exist, or `mount` fails before the syscall.
    let (_out, err, code) = run_collect(
        &ops,
        "mkdir -p /tmp/mnt; mount -t tmpfs none /tmp/mnt",
        None,
    )
    .await;
    assert_ne!(code, Some(0), "mount must be denied by seccomp");
    assert!(
        err.contains("Operation not permitted")
            || err.contains("not permitted")
            || err.contains("permission denied"),
        "mount should fail with EPERM, got stderr: {err}"
    );
}

#[tokio::test]
async fn kiri_style_hostname_is_peregrine() {
    skip_if_kiri_unavailable!();
    let dir = tempfile::tempdir().unwrap();
    let ops = kiri_ops(dir.path());
    let (out, _err, code) = run_collect(&ops, "hostname", None).await;
    assert_eq!(code, Some(0));
    assert_eq!(out, "peregrine\n");
}

#[tokio::test]
async fn kiri_style_network_is_off() {
    skip_if_kiri_unavailable!();
    let dir = tempfile::tempdir().unwrap();
    let ops = kiri_ops(dir.path());
    if !ops.info().proc_mounted {
        // Without /proc there is no routing table to inspect; the net
        // namespace is still empty, but this test cannot observe it.
        return;
    }
    let (out, _err, code) = run_collect(&ops, "cat /proc/net/route", None).await;
    assert_eq!(code, Some(0));
    // A fresh network namespace has no routes: only the header line.
    assert_eq!(
        out.lines().count(),
        1,
        "no routes should exist in the sandbox, got: {out}"
    );
    let (out, _err, code) = run_collect(&ops, "cat /proc/net/dev", None).await;
    assert_eq!(code, Some(0));
    assert!(
        out.contains("lo:"),
        "loopback should be the only interface, got: {out}"
    );
    assert!(
        !out.contains("eth0:"),
        "no eth0 should exist in the sandbox, got: {out}"
    );
}

#[tokio::test]
async fn kiri_style_limits_are_visible() {
    skip_if_kiri_unavailable!();
    let dir = tempfile::tempdir().unwrap();
    let ops = kiri_ops(dir.path());
    if !ops.info().proc_mounted {
        return;
    }
    // RLIMIT_AS (512 MiB) and RLIMIT_NPROC (256) are the fallback when
    // cgroup v2 controllers are absent, as on this VM. Read them from
    // /proc/self/limits (dash's `ulimit -v` is not portable).
    let (out, _err, code) = run_collect(&ops, "cat /proc/self/limits", None).await;
    assert_eq!(code, Some(0));
    let addr = out
        .lines()
        .find(|l| l.starts_with("Max address space"))
        .expect("Max address space line");
    assert!(
        addr.contains("536870912"),
        "RLIMIT_AS should be 512 MiB in bytes, got: {addr}"
    );
    let procs = out
        .lines()
        .find(|l| l.starts_with("Max processes"))
        .expect("Max processes line");
    assert!(
        procs.split_whitespace().any(|w| w == "256"),
        "RLIMIT_NPROC should be 256, got: {procs}"
    );
}

#[tokio::test]
async fn kiri_style_timeout_kills_the_command() {
    skip_if_kiri_unavailable!();
    let dir = tempfile::tempdir().unwrap();
    let ops = kiri_ops(dir.path());
    let start = Instant::now();
    let (_out, _err, code) = run_collect(&ops, "sleep 30", Some(Duration::from_secs(1))).await;
    assert_eq!(code, None, "a timed-out command reports no exit code");
    assert!(
        start.elapsed() < Duration::from_secs(10),
        "timeout must kill promptly, took {:?}",
        start.elapsed()
    );
}

#[tokio::test]
async fn kiri_style_file_roundtrip_through_the_sandbox() {
    skip_if_kiri_unavailable!();
    let dir = tempfile::tempdir().unwrap();
    let ops = kiri_ops(dir.path());
    ops.write_file(Path::new("a.txt"), "one\ntwo\nthree\n")
        .await
        .unwrap();
    // The write lands on the host (the cwd is bind-mounted at /work).
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "one\ntwo\nthree\n"
    );
    let text = ops
        .read_file(Path::new("a.txt"), Some(1), Some(1))
        .await
        .unwrap();
    assert_eq!(text, "two");
    let diff = ops
        .edit_file(
            Path::new("a.txt"),
            &[("two".to_string(), "TWO".to_string())],
        )
        .await
        .unwrap();
    assert!(diff.contains("-two"));
    assert!(diff.contains("+TWO"));
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "one\nTWO\nthree\n"
    );
}

#[tokio::test]
async fn kiri_style_edit_uses_original_ranges_and_lossy_bash_output() {
    skip_if_kiri_unavailable!();
    let dir = tempfile::tempdir().unwrap();
    let ops = kiri_ops(dir.path());
    ops.write_file(Path::new("edit.txt"), "foo bar\n")
        .await
        .unwrap();

    ops.edit_file(
        Path::new("edit.txt"),
        &[
            ("foo".to_string(), "bar".to_string()),
            ("bar".to_string(), "baz".to_string()),
        ],
    )
    .await
    .unwrap();
    assert_eq!(
        std::fs::read_to_string(dir.path().join("edit.txt")).unwrap(),
        "bar baz\n"
    );

    let overlap = ops
        .edit_file(
            Path::new("edit.txt"),
            &[
                ("bar".to_string(), "B".to_string()),
                ("bar baz".to_string(), "C".to_string()),
            ],
        )
        .await;
    assert!(overlap.is_err());
    assert_eq!(
        std::fs::read_to_string(dir.path().join("edit.txt")).unwrap(),
        "bar baz\n"
    );

    let (out, _err, code) = run_collect(
        &ops,
        "printf '\\377\\n'; echo AFTER_SANDBOX_MARKER",
        Some(Duration::from_secs(10)),
    )
    .await;
    assert_eq!(code, Some(0));
    assert!(out.contains("AFTER_SANDBOX_MARKER"), "{out:?}");
}

#[tokio::test]
async fn kiri_style_paths_outside_the_cwd_are_refused() {
    skip_if_kiri_unavailable!();
    let dir = tempfile::tempdir().unwrap();
    let ops = kiri_ops(dir.path());
    assert!(ops
        .read_file(Path::new("../escape.txt"), None, None)
        .await
        .is_err());
    assert!(ops
        .write_file(Path::new("../escape.txt"), "x")
        .await
        .is_err());
    assert!(ops
        .read_file(Path::new("/etc/passwd"), None, None)
        .await
        .is_err());
}

#[tokio::test]
async fn task_workspace_is_fresh_and_does_not_modify_source_project() {
    skip_if_kiri_unavailable!();
    let source = tempfile::tempdir().unwrap();
    let state = tempfile::tempdir().unwrap();
    std::fs::write(source.path().join("input.txt"), "original").unwrap();
    let mut config = SandboxConfig::kiri_style(source.path().to_path_buf()).with_task_workspace();
    config.state_dir = state.path().join("state");
    config.pool_size = 0;
    let ops = SandboxOps::new(config).unwrap();
    let workspace = ops.workspace_path().to_path_buf();

    assert_ne!(workspace, source.path());
    assert_eq!(
        std::fs::read_to_string(workspace.join("input.txt")).unwrap(),
        "original"
    );
    ops.write_file(Path::new("input.txt"), "task change")
        .await
        .unwrap();

    assert_eq!(
        std::fs::read_to_string(source.path().join("input.txt")).unwrap(),
        "original"
    );
    assert_eq!(
        std::fs::read_to_string(workspace.join("input.txt")).unwrap(),
        "task change"
    );
}

#[tokio::test]
async fn kiri_style_warm_pool_serves_commands() {
    skip_if_kiri_unavailable!();
    let dir = tempfile::tempdir().unwrap();
    let ops = kiri_ops(dir.path());
    ops.warm_up().await;
    let (out, _err, code) = run_collect(&ops, "echo warm", None).await;
    assert_eq!(code, Some(0));
    assert_eq!(out, "warm\n");
    // A second command reuses the refilled pool entry.
    let (out, _err, code) = run_collect(&ops, "echo warm2", None).await;
    assert_eq!(code, Some(0));
    assert_eq!(out, "warm2\n");
}

#[tokio::test]
async fn sandbox_info_reports_the_active_mechanism() {
    let dir = tempfile::tempdir().unwrap();
    let ops = kiri_ops(dir.path());
    let info = ops.info();
    assert_eq!(info.backend, SandboxBackend::KiriStyle);
    assert!(
        info.limit_mechanism == "rlimit" || info.limit_mechanism == "cgroup-v2",
        "unexpected limit mechanism: {}",
        info.limit_mechanism
    );
}

#[tokio::test]
async fn bwrap_runs_bash_and_confines_etc_passwd() {
    let dir = tempfile::tempdir().unwrap();
    let ops = bwrap_ops(dir.path());
    let (out, _err, code) = run_collect(&ops, "echo hi", None).await;
    assert_eq!(code, Some(0));
    assert_eq!(out, "hi\n");
    // bwrap gets the same static /etc as the kiri-style backend.
    let (out, _err, code) = run_collect(&ops, "cat /etc/passwd", None).await;
    assert_eq!(code, Some(0));
    assert_eq!(out, "root:x:0:0:root:/root:/bin/sh\n");
    let (out, _err, code) = run_collect(&ops, "hostname", None).await;
    assert_eq!(code, Some(0));
    assert_eq!(out, "peregrine\n");
}

#[tokio::test]
async fn docker_backend_fails_closed_when_docker_is_absent() {
    if std::process::Command::new("docker")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        // Docker exists here; the fail-closed construction is not testable.
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    match SandboxOps::new(SandboxConfig::docker(dir.path().to_path_buf())) {
        Ok(_) => panic!("docker backend must fail closed when docker is absent"),
        Err(err) => assert!(
            err.to_string().contains("docker"),
            "error should name docker, got: {err}"
        ),
    }
}
