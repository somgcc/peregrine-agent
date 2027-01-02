//! The agent loop under stress: parallel tools, slow readers, long
//! sessions, and providers that misbehave. No network beyond loopback.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::Stream;
use peregrine_core::{
    Agent, AgentEvent, Budgets, Guardrails, Hooks, LlmClient, LlmEvent, LlmRequest, Message,
    RunStatus, StopReason, SystemSection, Tool, ToolCtx, ToolRegistry, ToolResult, Usage,
    EVENT_CHANNEL_CAPACITY,
};
use peregrine_tools::{register_builtin, LocalOps};
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::mpsc;

/// Plays one script per request, then keeps answering "ok".
struct Scripted(Mutex<VecDeque<Vec<LlmEvent>>>);

impl LlmClient for Scripted {
    fn stream(&self, _: LlmRequest) -> Pin<Box<dyn Stream<Item = LlmEvent> + Send + '_>> {
        let next = self.0.lock().unwrap().pop_front();
        let events = next.unwrap_or_else(|| vec![text("ok"), done(StopReason::Stop)]);
        Box::pin(futures::stream::iter(events))
    }
}

fn scripted(scripts: Vec<Vec<LlmEvent>>) -> Arc<Scripted> {
    Arc::new(Scripted(Mutex::new(scripts.into())))
}

fn text(s: &str) -> LlmEvent {
    LlmEvent::TextDelta { text: s.into() }
}

fn done(stop_reason: StopReason) -> LlmEvent {
    LlmEvent::Done { usage: Usage::default(), stop_reason }
}

fn call(id: &str, name: &str, args: serde_json::Value) -> LlmEvent {
    LlmEvent::ToolCallDelta {
        id: id.into(),
        name: Some(name.into()),
        args_delta: args.to_string(),
    }
}

/// Four parallel calls that would take a minute.
fn four_slow_calls() -> Vec<LlmEvent> {
    let mut script: Vec<_> = (0..4)
        .map(|n| call(&format!("c{n}"), "slow", json!({ "n": n })))
        .collect();
    script.push(done(StopReason::ToolUse));
    script
}

struct Slow;
impl Tool for Slow {
    fn name(&self) -> &str {
        "slow"
    }
    fn description(&self) -> &str {
        "Takes a minute."
    }
    fn parameters(&self) -> schemars::Schema {
        schemars::json_schema!({"type": "object"})
    }
    fn execute<'a>(
        &'a self,
        _: &'a ToolCtx,
        _: serde_json::Value,
    ) -> Pin<Box<dyn Future<Output = ToolResult> + Send + 'a>> {
        Box::pin(async {
            tokio::time::sleep(Duration::from_secs(60)).await;
            ToolResult::ok("slept")
        })
    }
}

fn agent(
    client: Arc<dyn LlmClient>,
    dir: &std::path::Path,
    guardrails: Guardrails,
    hooks: Hooks,
    tx: Option<mpsc::Sender<AgentEvent>>,
) -> Agent {
    let mut tools = ToolRegistry::new();
    register_builtin(&mut tools);
    tools.register(Arc::new(Slow));
    let ctx = ToolCtx::new(dir.into(), Arc::new(LocalOps::new(dir.into()).unwrap()));
    let system = vec![SystemSection::new("id", "test")];
    Agent::new(client, Arc::new(tools), ctx, "m".into(), system, guardrails, hooks, tx)
}

fn plain(client: Arc<dyn LlmClient>) -> Agent {
    let guardrails = Guardrails::new(Budgets::default(), true);
    agent(client, &std::env::temp_dir(), guardrails, Hooks::default(), None)
}

/// Start a run, abort it shortly after, return the status and the time the
/// abort took.
async fn abort_soon(mut agent: Agent) -> (RunStatus, Duration) {
    let control = agent.control();
    let run = tokio::spawn(async move { agent.prompt("go".into()).await.unwrap().status });
    tokio::time::sleep(Duration::from_millis(200)).await;
    let start = Instant::now();
    control.abort();
    let status = tokio::time::timeout(Duration::from_secs(5), run)
        .await
        .expect("the abort must end the run")
        .unwrap();
    (status, start.elapsed())
}

#[tokio::test]
async fn one_abort_stops_every_parallel_tool() {
    let (status, took) = abort_soon(plain(scripted(vec![four_slow_calls()]))).await;
    assert_eq!(status, RunStatus::Aborted);
    assert!(took < Duration::from_secs(1), "{took:?}");
}

#[tokio::test]
async fn an_abort_does_not_wait_for_an_unanswered_approval() {
    let mut guardrails = Guardrails::new(Budgets::default(), true);
    guardrails.ask_tools = vec!["slow".into()];
    let hooks = Hooks {
        approval: Some(Arc::new(|_, _| Box::pin(std::future::pending()))),
        ..Hooks::default()
    };
    let client = scripted(vec![four_slow_calls()]);
    let agent = agent(client, &std::env::temp_dir(), guardrails, hooks, None);
    let (status, took) = abort_soon(agent).await;
    assert_eq!(status, RunStatus::Aborted);
    assert!(took < Duration::from_secs(1), "{took:?}");
}

#[tokio::test]
async fn the_turn_budget_is_per_run_not_per_session() {
    let mut agent = plain(scripted(vec![]));
    for n in 0..60 {
        let outcome = agent.prompt(format!("q{n}")).await.unwrap();
        assert_eq!(outcome.status, RunStatus::Completed, "prompt {n}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_slow_reader_loses_text_but_never_a_structural_event() {
    let dir = tempfile::tempdir().unwrap();
    let body: String = (0..20_000).map(|i| format!("log line {i}\n")).collect();
    std::fs::write(dir.path().join("big.txt"), body).unwrap();
    let command = if cfg!(windows) { "type big.txt" } else { "cat big.txt" };
    let client = scripted(vec![vec![
        call("c1", "bash", json!({ "command": command })),
        call("c2", "no_such_tool", json!({})),
        done(StopReason::ToolUse),
    ]]);
    let (tx, mut rx) = mpsc::channel(EVENT_CHANNEL_CAPACITY);
    let guardrails = Guardrails::new(Budgets::default(), true);
    let mut agent = agent(client, dir.path(), guardrails, Hooks::default(), Some(tx));
    let reader = tokio::spawn(async move {
        let (mut updates, mut seen) = (0, vec![]);
        while let Some(event) = rx.recv().await {
            match event {
                AgentEvent::ToolExecutionUpdate { .. } | AgentEvent::MessageUpdate { .. } => {
                    updates += 1;
                }
                AgentEvent::ToolExecutionStart { id, .. } => seen.push(format!("start {id}")),
                AgentEvent::ToolExecutionEnd { id, .. } => seen.push(format!("end {id}")),
                AgentEvent::TurnEnd { turn, .. } => seen.push(format!("turn {turn}")),
                AgentEvent::AgentEnd { .. } => seen.push("agent end".into()),
                _ => {}
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        (updates, seen)
    });
    let outcome = agent.prompt("go".into()).await.unwrap();
    drop(agent);
    let (updates, mut seen) = reader.await.unwrap();
    // 20,000 output lines and one text delta.
    assert_eq!(updates + outcome.dropped_events, 20_001, "losses are counted");
    assert_eq!(seen.split_off(seen.len() - 3), ["turn 1", "turn 2", "agent end"]);
    seen.sort();
    assert_eq!(seen, ["end c1", "end c2", "start c1", "start c2"]);
}

/// Answer each request with the next canned response; record the requests.
async fn serve(responses: Vec<(&'static str, String)>) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let requests = seen.clone();
    tokio::spawn(async move {
        for (status, body) in responses {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buf = [0; 8192];
            loop {
                let n = socket.read(&mut buf).await.unwrap();
                request.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&request).into_owned();
                let Some((head, body)) = text.split_once("\r\n\r\n") else { continue };
                let length = head.lines().find_map(|l| {
                    let (key, value) = l.split_once(':')?;
                    key.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().unwrap())
                });
                if body.len() >= length.unwrap_or(0) {
                    requests.lock().unwrap().push(body.to_string());
                    break;
                }
            }
            let head = format!(
                "HTTP/1.1 {status}\r\nretry-after: 0\r\nconnection: close\r\ncontent-length: {}\r\n\r\n",
                body.len()
            );
            socket.write_all((head + &body).as_bytes()).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });
    (url, seen)
}

#[tokio::test]
async fn a_rate_limited_request_is_sent_again() {
    let ok = r#"data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":80}}}"#;
    let (url, seen) = serve(vec![
        ("429 Too Many Requests", "slow down".into()),
        ("503 Service Unavailable", String::new()),
        ("200 OK", format!("{ok}\n\ndata: [DONE]\n\n")),
    ])
    .await;
    let client = peregrine_llm::openai::OpenAiClient::new(url, "k".into(), "m".into());
    let outcome = plain(Arc::new(client)).prompt("hi".into()).await.unwrap();
    assert_eq!(outcome.status, RunStatus::Completed);
    assert_eq!(outcome.usage.cache_read_tokens, 80);
    assert_eq!(seen.lock().unwrap().len(), 3);
}

#[tokio::test]
async fn a_rejected_request_is_not_sent_again() {
    let (url, seen) = serve(vec![("401 Unauthorized", "bad key".into())]).await;
    let client = peregrine_llm::openai::OpenAiClient::new(url, "k".into(), "m".into());
    let outcome = plain(Arc::new(client)).prompt("hi".into()).await.unwrap();
    assert!(matches!(outcome.status, RunStatus::Error(e) if e.contains("bad key")));
    assert_eq!(seen.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn anthropic_requests_mark_the_prompt_cache() {
    let events = [
        ("message_start", json!({"message": {"usage": {
            "input_tokens": 5, "cache_creation_input_tokens": 20, "cache_read_input_tokens": 75}}})),
        ("content_block_delta", json!({"index": 0, "delta": {"type": "text_delta", "text": "hi"}})),
        ("message_delta", json!({"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}})),
        ("message_stop", json!({})),
    ];
    let body: String = events
        .iter()
        .map(|(name, data)| format!("event: {name}\ndata: {data}\n\n"))
        .collect();
    let (url, seen) = serve(vec![("200 OK", body)]).await;
    let client =
        peregrine_llm::anthropic::AnthropicClient::new(url, "k".into(), "claude-sonnet-4-5".into());
    let mut agent = plain(Arc::new(client));
    agent.append_messages(vec![Message::user_text("one"), Message::assistant_text("two")]);
    let outcome = agent.prompt("three".into()).await.unwrap();
    assert_eq!(outcome.usage.input_tokens, 100);
    assert_eq!(outcome.usage.cache_read_tokens, 75);
    let request: serde_json::Value = serde_json::from_str(&seen.lock().unwrap()[0]).unwrap();
    let point = json!({"type": "ephemeral"});
    assert_eq!(request["system"][0]["cache_control"], point);
    assert_eq!(request["messages"][0]["content"][0]["cache_control"], point);
    assert_eq!(request["messages"][2]["content"][0]["cache_control"], point);
    assert_eq!(request["max_tokens"], 32_000);
}
