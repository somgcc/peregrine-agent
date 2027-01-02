//! What does the TUI cost the agent? Runs the same scripted model stream
//! three ways and compares wall time, at two speeds: "burst" (1000 tokens
//! at once, then a pause, already far beyond any real model) and "flood"
//! (no pause at all, the worst case the loop can produce).
//!
//! * no event channel at all (the floor);
//! * the full UI pipeline drawing to a fast sink;
//! * the same pipeline drawing to a terminal that needs 50 ms per write.
//!
//! `cargo run -p peregrine-tui --example overhead --release`

use std::future::Future;
use std::io::{self, Write};
use std::path::Path;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::{Stream, StreamExt};
use peregrine_core::{
    Agent, Budgets, CmdChunk, Guardrails, Hooks, LlmClient, LlmEvent, LlmRequest, Ops, StopReason,
    ToolCtx, ToolRegistry, Usage,
};
use peregrine_tui::headless;

const DELTAS: usize = 200_000;

struct Script {
    paced: bool,
}
impl LlmClient for Script {
    fn stream(&self, _: LlmRequest) -> Pin<Box<dyn Stream<Item = LlmEvent> + Send + '_>> {
        let deltas = (0..DELTAS).map(|i| LlmEvent::TextDelta {
            text: if i % 12 == 11 { "end\n".into() } else { "token ".into() },
        });
        let done = LlmEvent::Done { usage: Usage::default(), stop_reason: StopReason::Stop };
        let events = futures::stream::iter(deltas.chain([done]).enumerate());
        let paced = self.paced;
        Box::pin(events.then(move |(i, event)| async move {
            if paced && i % 1000 == 999 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            event
        }))
    }
}

/// The scripted model calls no tool, so nothing here ever runs.
struct NoOps;
type Fut<'a, T> = Pin<Box<dyn Future<Output = io::Result<T>> + Send + 'a>>;
impl Ops for NoOps {
    fn read_file(&self, _: &Path, _: Option<usize>, _: Option<usize>) -> Fut<'_, String> {
        unreachable!()
    }
    fn write_file(&self, _: &Path, _: &str) -> Fut<'_, ()> {
        unreachable!()
    }
    fn edit_file(&self, _: &Path, _: &[(String, String)]) -> Fut<'_, String> {
        unreachable!()
    }
    fn run_command(
        &self,
        _: &str,
        _: Option<Duration>,
    ) -> Pin<Box<dyn Stream<Item = CmdChunk> + Send + '_>> {
        unreachable!()
    }
}

struct Sink {
    delay: Duration,
    writes: Arc<AtomicU64>,
    bytes: Arc<AtomicU64>,
}
impl Write for Sink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        std::thread::sleep(self.delay);
        self.writes.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(buf.len() as u64, Ordering::Relaxed);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn agent(
    paced: bool,
    tx: Option<tokio::sync::mpsc::Sender<peregrine_core::AgentEvent>>,
    hooks: Hooks,
) -> Agent {
    Agent::new(
        Arc::new(Script { paced }),
        Arc::new(ToolRegistry::new()),
        ToolCtx::new(".".into(), Arc::new(NoOps)),
        "bench".into(),
        vec![],
        Guardrails::new(Budgets::default(), true),
        hooks,
        tx,
    )
}

fn row(name: &str, took: Duration, extra: String) {
    println!(
        "  {name:<22} {:>7.1} ms   {:>6.2} M tokens/s   {extra}",
        took.as_secs_f64() * 1e3,
        DELTAS as f64 / took.as_secs_f64() / 1e6
    );
}

#[tokio::main]
async fn main() {
    for round in 0..6 {
        let paced = round < 3;
        println!("{}", if paced { "burst" } else { "flood" });
        let start = Instant::now();
        let mut bare = agent(paced, None, Hooks::default());
        bare.prompt("go".into()).await.unwrap();
        row("no UI", start.elapsed(), String::new());
        for (name, delay) in [("TUI, fast terminal", 0), ("TUI, 50 ms per write", 50)] {
            let (writes, bytes) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
            let sink = Sink {
                delay: Duration::from_millis(delay),
                writes: writes.clone(),
                bytes: bytes.clone(),
            };
            let run = headless(sink, |tx, hooks| agent(paced, Some(tx), hooks), "go").await.unwrap();
            row(
                name,
                run.agent_time,
                format!(
                    "{} writes, {} KB, {} dropped events",
                    writes.load(Ordering::Relaxed),
                    bytes.load(Ordering::Relaxed) / 1024,
                    run.outcome.dropped_events
                ),
            );
        }
    }
}
