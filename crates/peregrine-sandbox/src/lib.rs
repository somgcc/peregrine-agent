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

pub mod bwrap;
pub mod child;
pub mod config;
pub mod docker;
pub mod linux;
pub mod rootfs;
pub mod run;
pub mod supervisor;

pub use config::{SandboxBackend, SandboxConfig, SandboxInfo};
pub use supervisor::SandboxOps;
