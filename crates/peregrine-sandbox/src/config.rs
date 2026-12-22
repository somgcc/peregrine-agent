//! Sandbox configuration: which backend, what limits, how warm the pool is.
//!
//! The design is Kiri-shaped: a single long-lived supervisor (this process)
//! spawns each tool call directly with `clone3` — no dockerd, containerd,
//! shim, or runc in the path — and the sandbox's network is off by default
//! (no veth pair; veth create+delete is the dominant cost in Kiri's own
//! primitive table, ~21 ms of a ~28 ms cold start).

use std::path::PathBuf;
use std::str::FromStr;

/// Which sandbox backend `SandboxOps` drives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxBackend {
    /// Kiri-style: direct `clone3` from the supervisor, namespaces +
    /// overlayfs + cgroup/rlimit + seccomp + capability drop, no helper
    /// binary and no per-call CLI spawn.
    KiriStyle,
    /// `bwrap` (bubblewrap) as the sandbox binary. Mature and unprivileged
    /// where user namespaces are enabled; slower than the direct path by
    /// one exec, and it needs a working `/proc` mount, which this VM's
    /// kernel denies — so on this machine it runs without `/proc`.
    Bwrap,
    /// `docker run --rm` with `--network none`. Only usable where a Docker
    /// daemon exists; construction fails closed when it does not.
    Docker,
}

impl SandboxBackend {
    /// Parse the `--sandbox` CLI value.
    pub fn parse(s: &str) -> Result<Option<Self>, String> {
        match s {
            "local" | "off" => Ok(None),
            "kiri-style" => Ok(Some(SandboxBackend::KiriStyle)),
            "bwrap" => Ok(Some(SandboxBackend::Bwrap)),
            "docker" => Ok(Some(SandboxBackend::Docker)),
            other => Err(format!(
                "unknown --sandbox mode: {other} (local|kiri-style|bwrap|docker|off)"
            )),
        }
    }
}

impl FromStr for SandboxBackend {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)?.ok_or_else(|| "--sandbox local/off selects no backend".to_string())
    }
}

/// Configuration for one `SandboxOps`. All limits are per tool call.
#[derive(Debug, Clone)]
pub struct SandboxConfig {
    /// The agent's working directory on the host. Bind-mounted read-write
    /// at `/work` inside the sandbox unless `task_workspace` is enabled.
    pub cwd: PathBuf,
    /// Copy `cwd` into a fresh per-SandboxOps workspace before execution.
    /// The copied workspace is retained for the caller to inspect/adopt.
    pub task_workspace: bool,
    /// Where the supervisor keeps its rootfs cache and per-run dirs.
    /// Defaults to the system temp dir + `peregrine-sandbox`.
    pub state_dir: PathBuf,
    /// Backend to drive.
    pub backend: SandboxBackend,
    /// Memory limit per tool call (bytes). Default 512 MiB.
    pub memory_bytes: u64,
    /// CPU quota as a fraction of one CPU (0.5 = half a CPU). Enforced by
    /// cgroup `cpu.max` where cgroup v2 controllers exist, otherwise by
    /// `RLIMIT_CPU` (CPU seconds, derived from the call timeout).
    pub cpu_quota: f64,
    /// Max processes per tool call. Default 256.
    pub pids_max: u64,
    /// Network inside the sandbox. Default false: a fresh, empty network
    /// namespace with loopback down and no veth pair. `true` is currently
    /// unsupported and fails closed — a veth per short call is exactly the
    /// cost Kiri's table says to avoid.
    pub network: bool,
    /// Number of parked (pre-built, idle) sandboxes to keep warm. A parked
    /// sandbox has its namespaces, mounts, and overlay already built; a
    /// tool call only has to send the command and exec. 0 = cold only.
    /// Default 2.
    pub pool_size: usize,
    /// Image for the docker backend (must exist locally). Default
    /// `alpine:latest`.
    pub docker_image: String,
}

impl SandboxConfig {
    pub fn new(cwd: PathBuf, backend: SandboxBackend) -> Self {
        Self {
            cwd,
            task_workspace: false,
            state_dir: std::env::temp_dir().join("peregrine-sandbox"),
            backend,
            memory_bytes: 512 * 1024 * 1024,
            cpu_quota: 0.5,
            pids_max: 256,
            network: false,
            pool_size: 2,
            docker_image: "alpine:latest".to_string(),
        }
    }

    pub fn kiri_style(cwd: PathBuf) -> Self {
        Self::new(cwd, SandboxBackend::KiriStyle)
    }

    pub fn bwrap(cwd: PathBuf) -> Self {
        Self::new(cwd, SandboxBackend::Bwrap)
    }

    pub fn docker(cwd: PathBuf) -> Self {
        Self::new(cwd, SandboxBackend::Docker)
    }

    /// Use a fresh writable copy of the input project for this task.
    pub fn with_task_workspace(mut self) -> Self {
        self.task_workspace = true;
        self
    }

    /// Directory holding the prepared minimal rootfs (the overlay lower).
    pub fn rootfs_dir(&self) -> PathBuf {
        self.state_dir.join("rootfs")
    }

    /// Per-run working directory for one sandbox instance.
    pub fn run_dir(&self, id: &str) -> PathBuf {
        self.state_dir.join("runs").join(id)
    }
}

/// What the sandbox actually enforces, measured at construction time.
/// Reported to the user so a degraded backend is never silent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxInfo {
    pub backend: SandboxBackend,
    /// How resource limits are enforced: "cgroup-v2" when the controllers
    /// exist, "rlimit" when they do not (this VM: cgroup v2 is mounted but
    /// exposes no controllers, so rlimits are the mechanism).
    pub limit_mechanism: &'static str,
    /// Whether a fresh `/proc` could be mounted inside the sandbox. This
    /// VM's kernel returns EPERM for proc mounts in a user namespace, so
    /// `/proc` is an empty directory here; `ps` and friends fail inside.
    pub proc_mounted: bool,
    /// Whether user namespaces are used (unprivileged operation). When
    /// running as root the Kiri model is used instead: no user namespace,
    /// namespaces + capability drop + seccomp, like a rootful Docker.
    pub user_namespaces: bool,
}
