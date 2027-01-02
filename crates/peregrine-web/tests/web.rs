//! Web console integration tests: auth on every route, CSRF header,
//! traversal, ask policy (sandboxed auto-allow / unsandboxed
//! auto-deny / deny always blocks), SSE live + reconnect,
//! second-run rejection, steer/interrupt, garbage input.
//! Raw HTTP over TcpStream — no test-only HTTP deps.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::{stream, Stream};
use peregrine_core::{
    Agent, Budgets, Guardrails, LlmClient, LlmEvent, LlmRequest, Ops, StopReason, SystemSection,
    Tool, ToolCtx, ToolRegistry, ToolResult, Usage,
};
use peregrine_web::{AgentFactory, WebConfig, WebServer};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::Notify;

// ---------- scripted provider + fake tool ----------

struct ScriptedClient {
    scripts: Mutex<VecDeque<Vec<LlmEvent>>>,
}
impl LlmClient for ScriptedClient {
    fn stream(&self, _req: LlmRequest) -> Pin<Box<dyn Stream<Item = LlmEvent> + Send + '_>> {
        let events = self.scripts.lock().unwrap().pop_front().unwrap_or_else(|| {
            vec![LlmEvent::Done {
                usage: Usage::default(),
                stop_reason: StopReason::Stop,
            }]
        });
        Box::pin(stream::iter(events))
    }
}

/// First stream parks at a gate (steer/interrupt/reconnect tests).
struct GatedClient {
    entered: Arc<Notify>,
    release: Arc<Notify>,
    calls: Mutex<usize>,
}
impl LlmClient for GatedClient {
    fn stream(&self, _req: LlmRequest) -> Pin<Box<dyn Stream<Item = LlmEvent> + Send + '_>> {
        let call = {
            let mut n = self.calls.lock().unwrap();
            *n += 1;
            *n
        };
        if call == 1 {
            let entered = self.entered.clone();
            let release = self.release.clone();
            Box::pin(stream::unfold(0u8, move |state| {
                let entered = entered.clone();
                let release = release.clone();
                async move {
                    match state {
                        0 => Some((
                            LlmEvent::TextDelta {
                                text: "working".into(),
                            },
                            1,
                        )),
                        1 => {
                            entered.notify_one();
                            release.notified().await;
                            Some((
                                LlmEvent::Done {
                                    usage: Usage::default(),
                                    stop_reason: StopReason::Stop,
                                },
                                2,
                            ))
                        }
                        _ => None,
                    }
                }
            }))
        } else {
            Box::pin(stream::iter(vec![
                LlmEvent::TextDelta {
                    text: "second turn".into(),
                },
                LlmEvent::Done {
                    usage: Usage::default(),
                    stop_reason: StopReason::Stop,
                },
            ]))
        }
    }
}

struct FakeBash {
    executions: Arc<AtomicUsize>,
}
#[derive(serde::Deserialize, schemars::JsonSchema)]
#[allow(dead_code)]
struct BashArgs {
    command: String,
}
impl Tool for FakeBash {
    fn name(&self) -> &str {
        "bash"
    }
    fn description(&self) -> &str {
        "Fake bash."
    }
    fn parameters(&self) -> schemars::Schema {
        schemars::schema_for!(BashArgs)
    }
    fn execute<'a>(
        &'a self,
        _ctx: &'a ToolCtx,
        _args: serde_json::Value,
    ) -> Pin<Box<dyn std::future::Future<Output = ToolResult> + Send + 'a>> {
        self.executions.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { ToolResult::ok("a.txt\nb.txt") })
    }
}

struct FakeOps;
impl Ops for FakeOps {
    fn read_file(
        &self,
        _p: &std::path::Path,
        _o: Option<usize>,
        _l: Option<usize>,
    ) -> Pin<Box<dyn std::future::Future<Output = std::io::Result<String>> + Send + '_>> {
        Box::pin(async { Ok(String::new()) })
    }
    fn write_file(
        &self,
        _p: &std::path::Path,
        _c: &str,
    ) -> Pin<Box<dyn std::future::Future<Output = std::io::Result<()>> + Send + '_>> {
        Box::pin(async { Ok(()) })
    }
    fn edit_file(
        &self,
        _p: &std::path::Path,
        _e: &[(String, String)],
    ) -> Pin<Box<dyn std::future::Future<Output = std::io::Result<String>> + Send + '_>> {
        Box::pin(async { Ok(String::new()) })
    }
    fn run_command(
        &self,
        _c: &str,
        _t: Option<Duration>,
    ) -> Pin<Box<dyn Stream<Item = peregrine_core::CmdChunk> + Send + '_>> {
        Box::pin(stream::empty())
    }
}

fn tool_script() -> Vec<LlmEvent> {
    vec![
        LlmEvent::ToolCallDelta {
            id: "c1".into(),
            name: Some("bash".into()),
            args_delta: "{\"command\": \"ls -la\"}".into(),
        },
        LlmEvent::Done {
            usage: Usage {
                input_tokens: 7,
                output_tokens: 3,
                ..Default::default()
            },
            stop_reason: StopReason::ToolUse,
        },
    ]
}
fn text_script(text: &str) -> Vec<LlmEvent> {
    vec![
        LlmEvent::TextDelta { text: text.into() },
        LlmEvent::Done {
            usage: Usage::default(),
            stop_reason: StopReason::Stop,
        },
    ]
}

// ---------- harness ----------

static SEQ: AtomicUsize = AtomicUsize::new(0);

struct Harness {
    addr: std::net::SocketAddr,
    token: String,
    dir: PathBuf,
    executions: Arc<AtomicUsize>,
    shutdown: Arc<std::sync::atomic::AtomicBool>,
}

async fn start(
    client: Arc<dyn LlmClient>,
    ask_tools: Vec<String>,
    ask_auto_allow: bool,
) -> Harness {
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "peregrine-web-test-{}-{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let executions = Arc::new(AtomicUsize::new(0));
    let exec = executions.clone();
    let factory_ask = ask_tools.clone();
    let factory: AgentFactory = Arc::new(move |tx, hooks| {
        let mut tools = ToolRegistry::new();
        tools.register(Arc::new(FakeBash {
            executions: exec.clone(),
        }));
        let mut guardrails = Guardrails::new(Budgets::default(), true);
        guardrails.ask_tools = factory_ask.clone();
        Agent::new(
            client.clone(),
            Arc::new(tools),
            ToolCtx::new("/tmp".into(), Arc::new(FakeOps)),
            "mock-1".into(),
            vec![SystemSection::new("rules", "Be concise.")],
            guardrails,
            hooks,
            Some(tx),
        )
    });
    let server = WebServer::bind(
        WebConfig {
            port: 0,
            session_dir: dir.clone(),
            provider: "mock".into(),
            model: "mock-1".into(),
            sandbox: "local".into(),
            cwd: "/tmp".into(),
            ask_tools,
            ask_auto_allow,
            initial_session: None,
        },
        factory,
    )
    .await
    .unwrap();
    let addr = server.addr();
    let token = server.token().to_string();
    let shutdown = server.shutdown_handle();
    tokio::spawn(async move {
        let _ = server.serve().await;
    });
    Harness {
        addr,
        token,
        dir,
        executions,
        shutdown,
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

struct Resp {
    status: u16,
    headers: String,
    body: String,
}

async fn raw(addr: std::net::SocketAddr, request: &str) -> Resp {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(10), stream.read_to_end(&mut buf)).await;
    let text = String::from_utf8_lossy(&buf).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    Resp {
        status,
        headers: head.to_string(),
        body: body.to_string(),
    }
}

impl Harness {
    fn cookie(&self) -> String {
        format!("Cookie: peregrine_token={}\r\n", self.token)
    }
    async fn get(&self, path: &str) -> Resp {
        raw(
            self.addr,
            &format!("GET {path} HTTP/1.1\r\nHost: x\r\n{}\r\n", self.cookie()),
        )
        .await
    }
    async fn post(&self, path: &str, body: &str) -> Resp {
        raw(
            self.addr,
            &format!(
                "POST {path} HTTP/1.1\r\nHost: x\r\n{}x-peregrine: 1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                self.cookie(),
                body.len()
            ),
        )
        .await
    }
    /// Open SSE and read until `needle` appears (or timeout).
    async fn sse_until(&self, needle: &str, timeout: Duration) -> String {
        let mut stream = TcpStream::connect(self.addr).await.unwrap();
        let req = format!(
            "GET /api/events HTTP/1.1\r\nHost: x\r\n{}\r\n",
            self.cookie()
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        read_until(&mut stream, needle, timeout).await
    }
}

async fn read_until(stream: &mut TcpStream, needle: &str, timeout: Duration) -> String {
    let deadline = tokio::time::Instant::now() + timeout;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let text = String::from_utf8_lossy(&buf).into_owned();
        if text.contains(needle) || tokio::time::Instant::now() >= deadline {
            return text;
        }
        match tokio::time::timeout(Duration::from_millis(200), stream.read(&mut chunk)).await {
            Ok(Ok(0)) => return String::from_utf8_lossy(&buf).into_owned(),
            Ok(Ok(n)) => buf.extend_from_slice(&chunk[..n]),
            _ => {}
        }
    }
}

fn scripted(scripts: Vec<Vec<LlmEvent>>) -> Arc<dyn LlmClient> {
    Arc::new(ScriptedClient {
        scripts: Mutex::new(scripts.into()),
    })
}

async fn wait_idle(h: &Harness) {
    for _ in 0..200 {
        let resp = h.get("/api/status").await;
        let v: serde_json::Value = serde_json::from_str(&resp.body).unwrap();
        if v["running"] == false {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("run never finished");
}

// ---------- tests ----------

#[tokio::test]
async fn unauthenticated_401_on_every_route() {
    let h = start(scripted(vec![]), vec![], true).await;
    for (method, path) in [
        ("GET", "/"),
        ("GET", "/api/status"),
        ("GET", "/api/sessions"),
        ("GET", "/api/sessions/abc"),
        ("GET", "/api/events"),
        ("POST", "/api/run"),
        ("POST", "/api/steer"),
        ("POST", "/api/interrupt"),
    ] {
        let body = if method == "POST" { "{}" } else { "" };
        let resp = raw(
            h.addr,
            &format!(
                "{method} {path} HTTP/1.1\r\nHost: x\r\nx-peregrine: 1\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            ),
        )
        .await;
        assert_eq!(resp.status, 401, "{method} {path} must be 401 unauthenticated");
    }
    // Wrong token / wrong cookie: same 401, no oracle.
    let resp = raw(h.addr, "GET /?token=deadbeef HTTP/1.1\r\nHost: x\r\n\r\n").await;
    assert_eq!(resp.status, 401);
    let resp = raw(
        h.addr,
        "GET /api/status HTTP/1.1\r\nHost: x\r\nCookie: peregrine_token=deadbeef\r\n\r\n",
    )
    .await;
    assert_eq!(resp.status, 401);
}

#[tokio::test]
async fn token_cookie_flow_csp_and_no_innerhtml() {
    let h = start(scripted(vec![]), vec![], true).await;
    let resp = raw(
        h.addr,
        &format!("GET /?token={} HTTP/1.1\r\nHost: x\r\n\r\n", h.token),
    )
    .await;
    assert_eq!(resp.status, 200);
    let headers = resp.headers.to_lowercase();
    assert!(headers.contains("set-cookie: peregrine_token="), "{}", resp.headers);
    assert!(headers.contains("httponly"));
    assert!(headers.contains("samesite=strict"));
    assert!(headers.contains("content-security-policy:"));
    assert!(headers.contains("default-src 'self'"));
    assert!(!headers.contains("unsafe-inline"), "CSP must not allow unsafe-inline");
    assert!(headers.contains("nonce-"), "CSP must carry a nonce");
    // Page contract: no innerHTML, no inline handlers.
    assert!(!resp.body.contains("innerHTML"), "page must not use innerHTML");
    assert!(!resp.body.contains("onclick"), "page must not use inline handlers");
    // Cookie + Bearer both authenticate the API.
    assert_eq!(h.get("/api/status").await.status, 200);
    let resp = raw(
        h.addr,
        &format!(
            "GET /api/status HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {}\r\n\r\n",
            h.token
        ),
    )
    .await;
    assert_eq!(resp.status, 200);
    let v: serde_json::Value = serde_json::from_str(&resp.body).unwrap();
    assert_eq!(v["provider"], "mock");
    assert_eq!(v["running"], false);
}

#[tokio::test]
async fn csrf_post_needs_custom_header() {
    let h = start(scripted(vec![]), vec![], true).await;
    // Valid cookie but no x-peregrine header (what a cross-origin
    // form/fetch could send): 403.
    let resp = raw(
        h.addr,
        &format!(
            "POST /api/interrupt HTTP/1.1\r\nHost: x\r\n{}Content-Length: 2\r\n\r\n{{}}",
            h.cookie()
        ),
    )
    .await;
    assert_eq!(resp.status, 403);
    let resp = h.post("/api/interrupt", "{}").await;
    assert_eq!(resp.status, 200);
    // Interrupt while idle is idempotent.
    let v: serde_json::Value = serde_json::from_str(&resp.body).unwrap();
    assert_eq!(v["interrupted"], false);
    // Steer while idle: 409.
    assert_eq!(h.post("/api/steer", "{\"text\":\"hi\"}").await.status, 409);
}

#[tokio::test]
async fn sse_live_tool_turn_and_replay_matches() {
    let h = start(
        scripted(vec![tool_script(), text_script("done listing")]),
        vec![],
        true,
    )
    .await;
    // Subscribe first, then run, so no event is missed.
    let addr = h.addr;
    let cookie = h.cookie();
    let sse = tokio::spawn(async move {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let req = format!("GET /api/events HTTP/1.1\r\nHost: x\r\n{cookie}\r\n");
        stream.write_all(req.as_bytes()).await.unwrap();
        read_until(&mut stream, "run_finished", Duration::from_secs(10)).await
    });
    tokio::time::sleep(Duration::from_millis(100)).await;
    let resp = h.post("/api/run", "{\"prompt\":\"list files\"}").await;
    assert_eq!(resp.status, 200, "{}", resp.body);
    let v: serde_json::Value = serde_json::from_str(&resp.body).unwrap();
    let session_id = v["session_id"].as_str().unwrap().to_string();

    let feed = sse.await.unwrap();
    for needle in [
        "\"kind\":\"snapshot\"",
        "\"type\":\"agent_start\"",
        "\"type\":\"tool_execution_start\"",
        "\"command\":\"ls -la\"",
        "\"type\":\"tool_execution_end\"",
        "a.txt",
        "\"type\":\"agent_end\"",
        "\"kind\":\"run_finished\"",
        "\"status\":\"completed\"",
    ] {
        assert!(feed.contains(needle), "SSE feed missing {needle}:\n{feed}");
    }
    assert_eq!(h.executions.load(Ordering::SeqCst), 1);

    // Replay: same event type sequence as the live feed, in order.
    let detail = h.get(&format!("/api/sessions/{session_id}")).await;
    assert_eq!(detail.status, 200);
    let dv: serde_json::Value = serde_json::from_str(&detail.body).unwrap();
    let replay_types: Vec<&str> = dv["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["type"].as_str().unwrap())
        .collect();
    let live_types: Vec<&str> = [
        "agent_start",
        "turn_start",
        "message_start",
        "message_end",
        "tool_execution_start",
        "tool_execution_end",
        "turn_end",
        "turn_start",
        "message_start",
        "message_update",
        "message_end",
        "turn_end",
        "agent_end",
    ]
    .to_vec();
    assert_eq!(replay_types, live_types);
    // Messages carry the full transcript.
    let roles: Vec<&str> = dv["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, ["system", "user", "assistant", "tool_result", "assistant"]);

    // Session list sees it with title/model/turns.
    let list = h.get("/api/sessions").await;
    let lv: serde_json::Value = serde_json::from_str(&list.body).unwrap();
    let sessions = lv["sessions"].as_array().unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0]["id"], session_id);
    assert_eq!(sessions[0]["title"], "list files");
    assert_eq!(sessions[0]["model"], "mock-1");
    assert_eq!(sessions[0]["turns"], 2);
}

#[tokio::test]
async fn ask_policy_sandboxed_allows_unsandboxed_denies() {
    // Sandboxed (ask_auto_allow): ask-gated bash runs, no human asked.
    let h = start(
        scripted(vec![tool_script(), text_script("ok")]),
        vec!["bash".into()],
        true,
    )
    .await;
    let resp = h.get("/api/status").await;
    let v: serde_json::Value = serde_json::from_str(&resp.body).unwrap();
    assert_eq!(v["ask_policy"], "auto_allow_sandboxed");
    assert_eq!(h.post("/api/run", "{\"prompt\":\"list\"}").await.status, 200);
    wait_idle(&h).await;
    assert_eq!(h.executions.load(Ordering::SeqCst), 1);

    // Unsandboxed: ask auto-denies, fail-closed, tool never runs.
    let h = start(
        scripted(vec![tool_script(), text_script("ok")]),
        vec!["bash".into()],
        false,
    )
    .await;
    let resp = h.get("/api/status").await;
    let v: serde_json::Value = serde_json::from_str(&resp.body).unwrap();
    assert_eq!(v["ask_policy"], "auto_deny_unsandboxed");
    let resp = h.post("/api/run", "{\"prompt\":\"list\"}").await;
    assert_eq!(resp.status, 200);
    let v: serde_json::Value = serde_json::from_str(&resp.body).unwrap();
    let session_id = v["session_id"].as_str().unwrap().to_string();
    wait_idle(&h).await;
    assert_eq!(h.executions.load(Ordering::SeqCst), 0);
    let detail = h.get(&format!("/api/sessions/{session_id}")).await;
    assert!(
        detail.body.contains("requires a sandbox"),
        "denied ask must explain itself: {}",
        detail.body
    );
}

#[tokio::test]
async fn deny_verdict_blocks_even_when_sandboxed() {
    // Loop detection: third identical bash call is Deny. Even with
    // ask auto-allow (sandboxed), deny blocks — web policy can never
    // override a guardrail deny.
    let h = start(
        scripted(vec![
            tool_script(),
            tool_script(),
            tool_script(),
            text_script("giving up"),
        ]),
        vec!["bash".into()],
        true,
    )
    .await;
    assert_eq!(h.post("/api/run", "{\"prompt\":\"ls\"}").await.status, 200);
    wait_idle(&h).await;
    assert_eq!(
        h.executions.load(Ordering::SeqCst),
        2,
        "third identical call denied despite sandbox auto-allow"
    );
}

#[tokio::test]
async fn second_run_409_steer_and_interrupt() {
    // Steer path.
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let client: Arc<dyn LlmClient> = Arc::new(GatedClient {
        entered: entered.clone(),
        release: release.clone(),
        calls: Mutex::new(0),
    });
    let h = start(client, vec![], true).await;
    let resp = h.post("/api/run", "{\"prompt\":\"start\"}").await;
    assert_eq!(resp.status, 200);
    let v: serde_json::Value = serde_json::from_str(&resp.body).unwrap();
    let session_id = v["session_id"].as_str().unwrap().to_string();
    entered.notified().await;
    // Second run while active: rejected, not queued.
    assert_eq!(h.post("/api/run", "{\"prompt\":\"again\"}").await.status, 409);
    // Steer reaches the loop.
    assert_eq!(
        h.post("/api/steer", "{\"text\":\"steered in\"}").await.status,
        200
    );
    release.notify_waiters();
    wait_idle(&h).await;
    let detail = h.get(&format!("/api/sessions/{session_id}")).await;
    assert!(
        detail.body.contains("steered in"),
        "steered message must reach transcript"
    );
    assert!(detail.body.contains("second turn"));

    // Interrupt path.
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let client: Arc<dyn LlmClient> = Arc::new(GatedClient {
        entered: entered.clone(),
        release: release.clone(),
        calls: Mutex::new(0),
    });
    let h = start(client, vec![], true).await;
    let feed_task = {
        let addr = h.addr;
        let cookie = h.cookie();
        tokio::spawn(async move {
            let mut stream = TcpStream::connect(addr).await.unwrap();
            let req = format!("GET /api/events HTTP/1.1\r\nHost: x\r\n{cookie}\r\n");
            stream.write_all(req.as_bytes()).await.unwrap();
            read_until(&mut stream, "run_finished", Duration::from_secs(10)).await
        })
    };
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(h.post("/api/run", "{\"prompt\":\"start\"}").await.status, 200);
    entered.notified().await;
    let resp = h.post("/api/interrupt", "{}").await;
    assert_eq!(resp.status, 200);
    let v: serde_json::Value = serde_json::from_str(&resp.body).unwrap();
    assert_eq!(v["interrupted"], true);
    release.notify_waiters();
    let feed = feed_task.await.unwrap();
    assert!(feed.contains("\"status\":\"aborted\""), "{feed}");
    wait_idle(&h).await;
}

#[tokio::test]
async fn sse_disconnect_reconnect_mid_run() {
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let client: Arc<dyn LlmClient> = Arc::new(GatedClient {
        entered: entered.clone(),
        release: release.clone(),
        calls: Mutex::new(0),
    });
    let h = start(client, vec![], true).await;
    // Connect, read snapshot, disconnect.
    let first = h.sse_until("snapshot", Duration::from_secs(5)).await;
    assert!(first.contains("\"running\":false"), "{first}");
    assert_eq!(h.post("/api/run", "{\"prompt\":\"start\"}").await.status, 200);
    entered.notified().await;
    // Reconnect mid-run: snapshot says running; later events arrive.
    let addr = h.addr;
    let cookie = h.cookie();
    let feed_task = tokio::spawn(async move {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let req = format!("GET /api/events HTTP/1.1\r\nHost: x\r\n{cookie}\r\n");
        stream.write_all(req.as_bytes()).await.unwrap();
        read_until(&mut stream, "run_finished", Duration::from_secs(10)).await
    });
    tokio::time::sleep(Duration::from_millis(150)).await;
    release.notify_waiters();
    let feed = feed_task.await.unwrap();
    assert!(feed.contains("\"running\":true"), "reconnect snapshot: {feed}");
    assert!(feed.contains("run_finished"), "{feed}");
}

#[tokio::test]
async fn traversal_and_garbage_never_panic() {
    let h = start(scripted(vec![text_script("hi")]), vec![], true).await;
    for path in [
        "/api/sessions/..%2f..%2fetc%2fpasswd",
        "/api/sessions/%2e%2e",
        "/api/sessions/....//....//etc",
        "/api/sessions/%2fetc%2fpasswd",
        "/api/sessions/nonexistent-id",
    ] {
        assert_eq!(h.get(path).await.status, 404, "{path}");
    }
    // Malformed JSON = 400.
    assert_eq!(h.post("/api/run", "{not json").await.status, 400);
    assert_eq!(h.post("/api/run", "{}").await.status, 400);
    assert_eq!(h.post("/api/run", "{\"prompt\":\"  \"}").await.status, 400);
    // Oversized body declared = 413 without reading it all.
    let resp = raw(
        h.addr,
        &format!(
            "POST /api/run HTTP/1.1\r\nHost: x\r\n{}x-peregrine: 1\r\nContent-Length: 5000000\r\n\r\n",
            h.cookie()
        ),
    )
    .await;
    assert_eq!(resp.status, 413);
    // Raw garbage: 400 or closed, and the server stays up.
    let mut stream = TcpStream::connect(h.addr).await.unwrap();
    stream
        .write_all(b"\x00\x01\x02garbage\r\n\r\n")
        .await
        .unwrap();
    let mut buf = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(3), stream.read_to_end(&mut buf)).await;
    drop(stream);
    assert_eq!(h.get("/api/status").await.status, 200);
    // Unknown routes / methods.
    assert_eq!(h.get("/api/nope").await.status, 404);
    assert_eq!(h.get("/etc/passwd").await.status, 404);
}

#[tokio::test]
async fn port_in_use_is_clear_error() {
    let h = start(scripted(vec![]), vec![], true).await;
    let factory: AgentFactory = Arc::new(|_tx, _hooks| panic!("never built"));
    let err = WebServer::bind(
        WebConfig {
            port: h.addr.port(),
            session_dir: h.dir.clone(),
            provider: "mock".into(),
            model: "mock-1".into(),
            sandbox: "local".into(),
            cwd: "/tmp".into(),
            ask_tools: vec![],
            ask_auto_allow: true,
            initial_session: None,
        },
        factory,
    )
    .await
    .err()
    .expect("second bind on same port must fail");
    assert!(
        err.to_string().contains("cannot bind"),
        "error must be clear: {err}"
    );
}
