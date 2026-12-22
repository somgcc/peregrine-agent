//! Live demo: a bash tool call inside the sandbox (streaming output),
//! then confinement escape attempts that are denied.
//!
//! Run with `cargo run -p peregrine-sandbox --example demo`. The demo
//! creates a temp working directory with a note inside it and a secret
//! file on the host outside it, then shows what the sandbox can and
//! cannot reach.

#[cfg(target_os = "linux")]
mod real {
    use futures::StreamExt;
    use peregrine_core::{CmdChunk, Ops};
    use peregrine_sandbox::{SandboxConfig, SandboxOps};
    use std::time::Duration;

    async fn show(ops: &SandboxOps, label: &str, cmd: &str) {
        println!("$ {cmd}   ({label})");
        let mut stream = ops.run_command(cmd, Some(Duration::from_secs(10)));
        while let Some(chunk) = stream.next().await {
            match chunk {
                CmdChunk::Stdout(s) => print!("  out: {s}"),
                CmdChunk::Stderr(s) => print!("  err: {s}"),
                CmdChunk::Exit(code) => println!("  -> exit {code:?}"),
            }
        }
    }

    pub async fn run() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cwd = dir.path();
        std::fs::write(cwd.join("note.txt"), "hello from the working directory\n").unwrap();
        // A host secret outside the working directory. The sandbox must not
        // be able to read it through any host path.
        let secret = std::env::temp_dir().join("peregrine-demo-secret.txt");
        std::fs::write(&secret, "TOP SECRET — host only\n").unwrap();

        let ops = SandboxOps::new(SandboxConfig::kiri_style(cwd.to_path_buf()))
            .expect("kiri-style SandboxOps");
        ops.warm_up().await;
        let info = ops.info();
        println!(
            "sandbox: {:?} (limits: {}, /proc: {}, user namespaces: {})\n",
            info.backend,
            info.limit_mechanism,
            if info.proc_mounted { "mounted" } else { "unavailable" },
            info.user_namespaces
        );

        show(&ops, "normal tool call, streams live", "echo streaming; cat /work/note.txt").await;
        show(&ops, "host /etc/passwd must NOT leak", "cat /etc/passwd").await;
        show(
            &ops,
            "host secret by host path must NOT be readable",
            &format!("cat {}", secret.display()),
        )
        .await;
        show(&ops, "host root must NOT be visible", "ls /").await;
        show(&ops, "writing to read-only /usr must fail", "touch /usr/evil").await;
        show(&ops, "mount must be denied by seccomp", "mkdir -p /tmp/mnt; mount -t tmpfs none /tmp/mnt").await;
        println!("\ndemo done. The secret is still only on the host:");
        println!("  {}", std::fs::read_to_string(&secret).unwrap().trim());
        let _ = std::fs::remove_file(&secret);
    }


}

#[cfg(target_os = "linux")]
#[tokio::main]
async fn main() {
    real::run().await;
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("this example requires Linux (sandbox namespaces)");
}
