//! Spawn-latency bench: LocalOps baseline vs kiri-style cold vs
//! kiri-style warm pool vs bwrap vs docker (if present).
//!
//! Measures `echo hi` end to end: time to the first output chunk
//! (spawn + exec latency) and time to the Exit chunk (whole call).
//! Run with `cargo run -p peregrine-sandbox --example bench --release`
//! (debug builds are dominated by allocator/runtime overhead; the
//! numbers below are debug numbers unless --release is used).

#[cfg(target_os = "linux")]
mod real {
    use std::time::{Duration, Instant};

    use futures::StreamExt;
    use peregrine_core::{CmdChunk, Ops};
    use peregrine_sandbox::{SandboxBackend, SandboxConfig, SandboxOps};
    use peregrine_tools::LocalOps;

    const ITERS: usize = 50;

    struct Stats {
        first_ms: Vec<f64>,
        total_ms: Vec<f64>,
    }

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = v.len();
        if n % 2 == 1 {
            v[n / 2]
        } else {
            (v[n / 2 - 1] + v[n / 2]) / 2.0
        }
    }

    fn p95(mut v: Vec<f64>) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let idx = ((v.len() as f64) * 0.95).ceil() as usize;
        v[idx.min(v.len() - 1)]
    }

    async fn measure<O: Ops + ?Sized>(ops: &O) -> Stats {
        let mut first_ms = Vec::with_capacity(ITERS);
        let mut total_ms = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            let start = Instant::now();
            let mut stream = ops.run_command("echo hi", Some(Duration::from_secs(10)));
            let mut first = None;
            let mut exit = None;
            while let Some(chunk) = stream.next().await {
                match chunk {
                    CmdChunk::Stdout(_) | CmdChunk::Stderr(_) => {
                        if first.is_none() {
                            first = Some(start.elapsed());
                        }
                    }
                    CmdChunk::Exit(_) => {
                        exit = Some(start.elapsed());
                    }
                }
            }
            let total = exit.unwrap_or_else(|| start.elapsed());
            first_ms.push(first.unwrap_or(total).as_secs_f64() * 1000.0);
            total_ms.push(total.as_secs_f64() * 1000.0);
        }
        Stats { first_ms, total_ms }
    }

    fn print_row(name: &str, s: &Stats) {
        println!(
            "{:<28} first-chunk median {:>7.2} ms  p95 {:>7.2} ms | total median {:>7.2} ms  p95 {:>7.2} ms",
            name,
            median(s.first_ms.clone()),
            p95(s.first_ms.clone()),
            median(s.total_ms.clone()),
            p95(s.total_ms.clone()),
        );
    }

    pub async fn run() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cwd = dir.path().to_path_buf();

        println!("spawn latency (echo hi, {ITERS} iterations, ms)");
        println!("---------------------------------------------------------------");

        // LocalOps baseline (host bash, no sandbox).
        let local = LocalOps::new(cwd.clone()).expect("LocalOps");
        print_row("local (baseline)", &measure(&local).await);

        // Kiri-style, cold (pool disabled).
        let mut cold_cfg = SandboxConfig::kiri_style(cwd.clone());
        cold_cfg.pool_size = 0;
        let cold = SandboxOps::new(cold_cfg).expect("kiri-style cold");
        let cold_stats = measure(&cold).await;
        // Print info after measuring: proc_mounted is only known once a
        // sandbox has actually spawned.
        println!(
            "kiri-style cold: {:?} (limits: {}, /proc: {}, userns: {})",
            cold.info().backend,
            cold.info().limit_mechanism,
            if cold.info().proc_mounted { "mounted" } else { "unavailable" },
            cold.info().user_namespaces
        );
        print_row("kiri-style cold", &cold_stats);

        // Kiri-style, warm pool.
        let mut warm_cfg = SandboxConfig::kiri_style(cwd.clone());
        warm_cfg.pool_size = 4;
        let warm = SandboxOps::new(warm_cfg).expect("kiri-style warm");
        warm.warm_up().await;
        print_row("kiri-style warm (pool 4)", &measure(&warm).await);

        // bwrap.
        match SandboxOps::new(SandboxConfig::bwrap(cwd.clone())) {
            Ok(bwrap) => print_row("bwrap", &measure(&bwrap).await),
            Err(e) => println!("bwrap: unavailable ({e})"),
        }

        // docker, if present.
        match SandboxOps::new(SandboxConfig::docker(cwd.clone())) {
            Ok(docker) => {
                println!(
                    "docker: {:?} (image {})",
                    docker.info().backend,
                    SandboxConfig::docker(cwd.clone()).docker_image
                );
                print_row("docker", &measure(&docker).await);
            }
            Err(e) => println!("docker: absent ({e})"),
        }

        let _ = SandboxBackend::KiriStyle;
        println!("---------------------------------------------------------------");
        println!("targets: cold <= 50 ms median, warm <= 10 ms median.");
        println!("Kiri's 22 ms is a Mac CLI number (mostly CLI startup); it is");
        println!("not a target here. Debug builds inflate every number.");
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
