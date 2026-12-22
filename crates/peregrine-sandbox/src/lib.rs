//! `peregrine-sandbox`: a Kiri-style fast sandbox for Peregrine.
//!
//! One long-lived supervisor (this process) spawns each tool call
//! directly with `clone3` — no dockerd, containerd, shim, or runc in the
//! path — into its own mount+pid+net+ipc namespace, over an overlayfs
//! layered on a pre-unpacked minimal rootfs, with cgroup/rlimit limits,
//! a seccomp deny-list, and a Docker-default capability drop. Network is
//! off by default (no veth pair: veth create+delete is the dominant cost
//! in Kiri's own primitive table). `bwrap` and `docker` backends exist
//! for hosts where the direct path is unavailable.
//!
//! Honest limits: this is a shared-kernel namespace sandbox, not a
//! gVisor-style user-space kernel or a microVM. It confines a tool call
//! to its working directory and denies host access; it is NOT a sandbox
//! for untrusted or hostile code.
//!
//! `SandboxOps` implements `peregrine_core::Ops`, so tools and the agent
//! see no difference from `LocalOps` except that `bash` is now confined
//! to the working directory.

#[cfg(target_os = "linux")]
pub mod bwrap;
#[cfg(target_os = "linux")]
pub mod child;
pub mod config;
#[cfg(target_os = "linux")]
pub mod docker;
#[cfg(target_os = "linux")]
pub mod linux;
#[cfg(target_os = "linux")]
pub mod rootfs;
#[cfg(target_os = "linux")]
pub mod run;
#[cfg(target_os = "linux")]
pub mod supervisor;

pub use config::{SandboxBackend, SandboxConfig, SandboxInfo};
#[cfg(target_os = "linux")]
pub use supervisor::SandboxOps;

/// Non-Linux stub: the sandbox backends are built on Linux namespaces
/// (clone3/seccomp/overlayfs) and do not exist on macOS/Windows.
/// Construction fails closed with a clear error — never a silent fall
/// back to host execution. Use `--sandbox local` (or `off`) there.
#[cfg(not(target_os = "linux"))]
pub struct SandboxOps {
    config: SandboxConfig,
}

#[cfg(not(target_os = "linux"))]
impl SandboxOps {
    pub fn new(config: SandboxConfig) -> std::io::Result<Self> {
        let _ = config;
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "sandbox backends require Linux (namespaces/seccomp); \
             use --sandbox local or --sandbox off on this platform",
        ))
    }

    pub fn info(&self) -> SandboxInfo {
        SandboxInfo {
            backend: self.config.backend,
            limit_mechanism: "none",
            proc_mounted: false,
            user_namespaces: false,
        }
    }

    pub fn workspace_path(&self) -> &std::path::Path {
        &self.config.cwd
    }

    pub async fn warm_up(&self) {}
}

#[cfg(not(target_os = "linux"))]
impl peregrine_core::Ops for SandboxOps {
    fn read_file(
        &self,
        _path: &std::path::Path,
        _offset: Option<usize>,
        _limit: Option<usize>,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = std::io::Result<String>> + Send + '_>,
    > {
        Box::pin(async { Err(unsupported()) })
    }

    fn write_file(
        &self,
        _path: &std::path::Path,
        _content: &str,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = std::io::Result<()>> + Send + '_>,
    > {
        Box::pin(async { Err(unsupported()) })
    }

    fn edit_file(
        &self,
        _path: &std::path::Path,
        _edits: &[(String, String)],
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = std::io::Result<String>> + Send + '_>,
    > {
        Box::pin(async { Err(unsupported()) })
    }

    fn run_command(
        &self,
        _cmd: &str,
        _timeout: Option<std::time::Duration>,
    ) -> std::pin::Pin<
        Box<dyn futures::Stream<Item = peregrine_core::CmdChunk> + Send + '_>,
    > {
        Box::pin(futures::stream::empty())
    }
}

#[cfg(not(target_os = "linux"))]
fn unsupported() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "sandbox backends require Linux",
    )
}
