//! `peregrine-web`: the local web console (v0.2).
//!
//! A dsh-web-style workbench for Peregrine, kept extreme-minimal:
//! hand-rolled HTTP/1.1 on tokio (already the workspace runtime —
//! zero new dependencies), one embedded HTML file, vanilla JS, SSE
//! push (never polling), no build step, no CDN, works offline.
//!
//! Security posture (release-blocking, all tested):
//! * Binds 127.0.0.1 only. There is no option to bind elsewhere.
//! * One-time token from `/dev/urandom`, printed once by the CLI,
//!   never written to session logs. First `?token=` request sets an
//!   `HttpOnly; SameSite=Strict` cookie. Constant-time comparison.
//!   Every route except that first exchange is 401 unauthenticated.
//! * POSTs additionally require the `x-peregrine: 1` custom header:
//!   a cross-origin page cannot set it without a CORS preflight, and
//!   this server never answers preflights — so a random website in
//!   the browser cannot run prompts or approve tool calls (CSRF).
//! * Strict CSP with a per-response nonce; the page uses no inline
//!   handlers and no `innerHTML` — all agent/tool/model output is
//!   untrusted and rendered via `textContent`.
//! * Session ids are charset-validated, resolved by directory scan,
//!   canonicalized and prefix-checked (no path traversal).
//! * No approval queue/UI: the sandbox IS the authorization boundary.
//!   Guardrail `ask` auto-resolves (allow under a real sandbox
//!   backend, deny without one — policy installed by the CLI as the
//!   core approval hook); `deny` always blocks.
//! * Header/body caps, malformed input = 400/413, no panics.

mod http;

use std::io;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use peregrine_core::{
    replay, Agent, AgentControl, AgentEvent, Hooks, Message, SessionLog, Usage,
    EVENT_CHANNEL_CAPACITY,
};
use serde_json::{json, Value};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{broadcast, mpsc, Mutex};

const INDEX_HTML: &str = include_str!("index.html");
/// Replay payload cap: newest N messages/events, with totals reported.
const REPLAY_CAP: usize = 500;
const SESSION_LIST_CAP: usize = 200;

/// Builds a fresh `Agent` for one run, wired to the given event
/// channel and hooks (the web layer installs the approval hook).
/// The CLI captures provider/tools/sandbox config in this closure,
/// so a web run is configured exactly like a CLI run.
pub type AgentFactory =
    Arc<dyn Fn(mpsc::Sender<AgentEvent>, Hooks) -> Agent + Send + Sync>;

#[derive(Debug, Clone)]
pub struct WebConfig {
    /// 0 = ephemeral (printed URL carries the real port).
    pub port: u16,
    pub session_dir: PathBuf,
    pub provider: String,
    pub model: String,
    pub sandbox: String,
    pub cwd: String,
    /// Tools gated by guardrail `ask` in web mode: they run only
    /// under a real sandbox backend (see `ask_auto_allow`).
    pub ask_tools: Vec<String>,
    /// Ask policy: true when a real sandbox backend is active
    /// (kiri-style/bwrap/docker) — ask auto-allows; false for
    /// local/off — ask auto-denies, fail-closed. No human approval.
    pub ask_auto_allow: bool,
    /// Session to preselect in the UI (`--session` passthrough).
    pub initial_session: Option<String>,
}

struct ActiveRun {
    session_id: String,
    control: Arc<AgentControl>,
}

struct State {
    config: WebConfig,
    factory: AgentFactory,
    token: String,
    /// JSON lines pushed to SSE subscribers.
    events: broadcast::Sender<String>,
    active: Mutex<Option<ActiveRun>>,
    usage_total: Mutex<Usage>,
    shutting_down: Arc<AtomicBool>,
}

impl State {
    fn broadcast(&self, value: Value) {
        if let Ok(line) = serde_json::to_string(&value) {
            // No subscribers is fine; SSE clients also get a snapshot
            // on connect, so nothing is silently load-bearing here.
            let _ = self.events.send(line);
        }
    }

    fn status_json(&self, running: bool, active_session: Option<&str>) -> Value {
        json!({
            "provider": self.config.provider,
            "model": self.config.model,
            "sandbox": self.config.sandbox,
            "cwd": self.config.cwd,
            "ask_tools": self.config.ask_tools,
            "ask_policy": if self.config.ask_auto_allow {
                "auto_allow_sandboxed"
            } else {
                "auto_deny_unsandboxed"
            },
            "running": running,
            "active_session": active_session,
            "initial_session": self.config.initial_session,
            "version": env!("CARGO_PKG_VERSION"),
        })
    }
}

/// A bound web console. `bind` picks the port and mints the token;
/// `serve` accepts until the process ends (or `shutdown` in tests).
pub struct WebServer {
    listener: TcpListener,
    state: Arc<State>,
    addr: SocketAddr,
}

impl WebServer {
    pub async fn bind(config: WebConfig, factory: AgentFactory) -> io::Result<Self> {
        // Loopback only, by construction — no config can widen this.
        let listener = TcpListener::bind(("127.0.0.1", config.port)).await.map_err(|e| {
            io::Error::new(
                e.kind(),
                format!(
                    "cannot bind 127.0.0.1:{} ({e}); is another peregrine web already running?",
                    config.port
                ),
            )
        })?;
        let addr = listener.local_addr()?;
        let (events, _) = broadcast::channel(1024);
        let state = Arc::new(State {
            config,
            factory,
            token: random_hex(16),
            events,
            active: Mutex::new(None),
            usage_total: Mutex::new(Usage::default()),
            shutting_down: Arc::new(AtomicBool::new(false)),
        });
        Ok(Self {
            listener,
            state,
            addr,
        })
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// The one-time token. The CLI prints it once inside the URL and
    /// nowhere else; it is never logged to disk by this crate.
    pub fn token(&self) -> &str {
        &self.state.token
    }

    pub fn url(&self) -> String {
        format!("http://{}/?token={}", self.addr, self.state.token)
    }

    pub async fn serve(self) -> io::Result<()> {
        let state = self.state.clone();
        loop {
            if state.shutting_down.load(Ordering::SeqCst) {
                return Ok(());
            }
            let accepted = tokio::time::timeout(
                Duration::from_millis(250),
                self.listener.accept(),
            )
            .await;
            match accepted {
                Ok(Ok((stream, _peer))) => {
                    let state = state.clone();
                    tokio::spawn(async move {
                        handle_connection(state, stream).await;
                    });
                }
                Ok(Err(e)) => return Err(e),
                Err(_) => continue, // timeout tick: re-check shutdown
            }
        }
    }

    /// Test hook: flipping this flag ends `serve` within one tick.
    pub fn shutdown_handle(&self) -> Arc<AtomicBool> {
        self.state.shutting_down.clone()
    }
}

/// 2*n hex chars from /dev/urandom (CSPRNG). Falls back to a
/// time/pid mix only if urandom is unreadable — never observed on
/// Linux, and the fallback still yields an unguessable-enough local
/// token for a loopback-only server; documented, not silent.
fn random_hex(n_bytes: usize) -> String {
    let mut buf = vec![0u8; n_bytes];
    let filled = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| {
            use std::io::Read;
            f.read_exact(&mut buf)
        })
        .is_ok();
    if !filled {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
            ^ (std::process::id() as u128) << 64;
        for (i, b) in buf.iter_mut().enumerate() {
            *b = (seed >> ((i % 16) * 8)) as u8 ^ (i as u8).wrapping_mul(0x9e);
        }
    }
    buf.iter().map(|b| format!("{b:02x}")).collect()
}

/// Constant-time equality (lengths are not secret here; content is).
fn ct_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..a.len() {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn is_authed(state: &State, req: &http::Request) -> bool {
    if let Some(cookie) = req.header("cookie") {
        for part in cookie.split(';') {
            if let Some(v) = part.trim().strip_prefix("peregrine_token=") {
                if ct_eq(v, &state.token) {
                    return true;
                }
            }
        }
    }
    if let Some(auth) = req.header("authorization") {
        if let Some(v) = auth.strip_prefix("Bearer ") {
            if ct_eq(v.trim(), &state.token) {
                return true;
            }
        }
    }
    false
}

async fn handle_connection(state: Arc<State>, mut stream: TcpStream) {
    let req = match http::read_request(&mut stream).await {
        Ok(r) => r,
        Err(e) => {
            if let Some(status) = e.status() {
                let _ = http::respond_error(&mut stream, status, "bad request").await;
            }
            return;
        }
    };
    let _ = route(state, req, &mut stream).await;
}

async fn route(state: Arc<State>, req: http::Request, stream: &mut TcpStream) -> io::Result<()> {
    // First exchange: GET /?token=... sets the cookie. A wrong token
    // is indistinguishable from no token: 401 either way.
    if req.method == "GET" && req.path == "/" {
        let token_ok = req
            .query
            .get("token")
            .map(|t| ct_eq(t, &state.token))
            .unwrap_or(false);
        if token_ok || is_authed(&state, &req) {
            return serve_index(&state, stream, token_ok).await;
        }
        return http::respond(
            stream,
            401,
            "text/plain; charset=utf-8",
            &[],
            b"unauthorized: open the URL printed by `peregrine web` (it carries a one-time token)\n",
        )
        .await;
    }

    if !req.path.starts_with("/api/") {
        return http::respond_error(stream, 404, "not found").await;
    }
    if !is_authed(&state, &req) {
        return http::respond_error(stream, 401, "unauthorized").await;
    }
    // CSRF: every POST needs the custom header. SameSite=Strict is
    // the first wall; this is the second (cross-origin fetch cannot
    // set it without a preflight we never answer).
    if req.method == "POST" && req.header("x-peregrine") != Some("1") {
        return http::respond_error(stream, 403, "missing x-peregrine header").await;
    }

    let path = req.path.as_str();
    match (req.method.as_str(), path) {
        ("GET", "/api/status") => {
            let active = state.active.lock().await;
            let body = state.status_json(
                active.is_some(),
                active.as_ref().map(|a| a.session_id.as_str()),
            );
            let mut body = body;
            let usage = *state.usage_total.lock().await;
            body["usage_total"] = json!({
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
            });
            http::respond_json(stream, 200, &body).await
        }
        ("GET", "/api/sessions") => list_sessions(&state, stream).await,
        ("GET", "/api/events") => serve_events(state.clone(), stream).await,
        ("POST", "/api/run") => start_run(state.clone(), &req, stream).await,
        ("POST", "/api/steer") => {
            let body = match parse_json_body(&req) {
                Ok(v) => v,
                Err(status) => return http::respond_error(stream, status, "invalid JSON").await,
            };
            let text = body.get("text").and_then(Value::as_str).unwrap_or("");
            if text.trim().is_empty() {
                return http::respond_error(stream, 400, "text is required").await;
            }
            let active = state.active.lock().await;
            match &*active {
                Some(run) => {
                    run.control.steer(Message::user_text(text.to_string()));
                    http::respond_json(stream, 200, &json!({ "steered": true })).await
                }
                None => http::respond_error(stream, 409, "no active run to steer").await,
            }
        }
        ("POST", "/api/interrupt") => {
            // Idempotent: interrupting an idle console is a no-op 200.
            let active = state.active.lock().await;
            let interrupted = match &*active {
                Some(run) => {
                    run.control.abort();
                    true
                }
                None => false,
            };
            http::respond_json(stream, 200, &json!({ "interrupted": interrupted })).await
        }
        _ if path.starts_with("/api/sessions/") && req.method == "GET" => {
            let id = http::percent_decode(path.trim_start_matches("/api/sessions/"));
            session_detail(&state, &id, stream).await
        }
        _ => http::respond_error(stream, 404, "not found").await,
    }
}

fn parse_json_body(req: &http::Request) -> Result<Value, u16> {
    if req.body.is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_slice(&req.body).map_err(|_| 400)
}

async fn serve_index(state: &State, stream: &mut TcpStream, set_cookie: bool) -> io::Result<()> {
    // Per-response CSP nonce: inline script/style are allowed only
    // with this nonce — no 'unsafe-inline', no inline handlers.
    let nonce = random_hex(12);
    let html = INDEX_HTML.replace("__NONCE__", &nonce);
    let csp = format!(
        "default-src 'self'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; \
         connect-src 'self'; img-src 'self' data:; base-uri 'none'; \
         frame-ancestors 'none'; form-action 'none'"
    );
    let mut headers: Vec<(&str, String)> = vec![("Content-Security-Policy", csp)];
    if set_cookie {
        headers.push((
            "Set-Cookie",
            format!(
                "peregrine_token={}; HttpOnly; SameSite=Strict; Path=/",
                state.token
            ),
        ));
    }
    http::respond(stream, 200, "text/html; charset=utf-8", &headers, html.as_bytes()).await
}

/// Session ids are minted by core as `<hex>-<pid>`; accept only a
/// strict charset so a URL can never smuggle a path separator.
fn valid_session_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Resolve a session id to its file: directory scan for `_<id>.jsonl`,
/// then canonicalize + prefix-check against the sessions dir.
fn resolve_session_file(dir: &Path, id: &str) -> Option<PathBuf> {
    if !valid_session_id(id) {
        return None;
    }
    let suffix = format!("_{id}.jsonl");
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(&suffix) {
            let canonical = entry.path().canonicalize().ok()?;
            let dir_canonical = dir.canonicalize().ok()?;
            if canonical.starts_with(&dir_canonical) {
                return Some(canonical);
            }
            return None;
        }
    }
    None
}

fn session_summary(path: &Path, active_id: Option<&str>) -> Option<Value> {
    let replayed = replay(path).ok()?;
    let header = replayed.header?;
    let turns = replayed
        .events
        .iter()
        .filter(|e| matches!(e, AgentEvent::TurnStart { .. }))
        .count();
    let model = replayed.events.iter().find_map(|e| match e {
        AgentEvent::AgentStart { model } => Some(model.clone()),
        _ => None,
    });
    let title = replayed
        .messages
        .iter()
        .find(|m| matches!(m, Message::User { .. }))
        .and_then(|m| m.text())
        .map(|t| t.chars().take(80).collect::<String>());
    Some(json!({
        "id": header.id,
        "created_at": header.created_at,
        "cwd": header.cwd,
        "turns": turns,
        "messages": replayed.messages.len(),
        "model": model,
        "title": title,
        "active": active_id == Some(header.id.as_str()),
    }))
}

async fn list_sessions(state: &State, stream: &mut TcpStream) -> io::Result<()> {
    let active_id = state
        .active
        .lock()
        .await
        .as_ref()
        .map(|a| a.session_id.clone());
    let dir = state.config.session_dir.clone();
    // File IO off the async runtime's hot path; sessions are small
    // and the list is capped, newest first.
    let sessions = tokio::task::spawn_blocking(move || {
        let mut files: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().map(|e| e == "jsonl").unwrap_or(false) {
                    let mtime = entry
                        .metadata()
                        .and_then(|m| m.modified())
                        .unwrap_or(std::time::UNIX_EPOCH);
                    files.push((mtime, path));
                }
            }
        }
        files.sort_by_key(|a| std::cmp::Reverse(a.0));
        files.truncate(SESSION_LIST_CAP);
        files
            .iter()
            .filter_map(|(_, p)| session_summary(p, active_id.as_deref()))
            .collect::<Vec<_>>()
    })
    .await
    .unwrap_or_default();
    http::respond_json(stream, 200, &json!({ "sessions": sessions })).await
}

async fn session_detail(state: &State, id: &str, stream: &mut TcpStream) -> io::Result<()> {
    let Some(path) = resolve_session_file(&state.config.session_dir, id) else {
        return http::respond_error(stream, 404, "no such session").await;
    };
    let replayed = match tokio::task::spawn_blocking(move || replay(&path)).await {
        Ok(Ok(r)) => r,
        _ => return http::respond_error(stream, 500, "session replay failed").await,
    };
    // Cap the payload: newest REPLAY_CAP of each, totals reported so
    // the UI can say "showing last N of M" instead of janking.
    let msg_total = replayed.messages.len();
    let evt_total = replayed.events.len();
    let messages: Vec<Value> = replayed
        .messages
        .iter()
        .skip(msg_total.saturating_sub(REPLAY_CAP))
        .filter_map(|m| serde_json::to_value(m).ok())
        .collect();
    let events: Vec<Value> = replayed
        .events
        .iter()
        .skip(evt_total.saturating_sub(REPLAY_CAP))
        .filter_map(|e| serde_json::to_value(e).ok())
        .collect();
    http::respond_json(
        stream,
        200,
        &json!({
            "header": replayed.header,
            "messages": messages,
            "messages_total": msg_total,
            "events": events,
            "events_total": evt_total,
            "truncated": msg_total > REPLAY_CAP || evt_total > REPLAY_CAP,
        }),
    )
    .await
}

async fn serve_events(state: Arc<State>, stream: &mut TcpStream) -> io::Result<()> {
    http::respond_sse_head(stream).await?;
    let mut rx = state.events.subscribe();
    // Snapshot first: a (re)connecting client immediately learns the
    // run/approval state instead of waiting for the next event.
    let (running, active_session) = {
        let active = state.active.lock().await;
        (
            active.is_some(),
            active.as_ref().map(|a| a.session_id.clone()),
        )
    };
    let snapshot = json!({
        "kind": "snapshot",
        "status": state.status_json(running, active_session.as_deref()),
    });
    if http::write_chunk(stream, format!("data: {snapshot}\n\n").as_bytes())
        .await
        .is_err()
    {
        return Ok(());
    }
    loop {
        tokio::select! {
            msg = rx.recv() => {
                match msg {
                    Ok(line) => {
                        if http::write_chunk(stream, format!("data: {line}\n\n").as_bytes()).await.is_err() {
                            return Ok(()); // client disconnected; run continues
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(n)) => {
                        let note = json!({ "kind": "lagged", "dropped": n });
                        if http::write_chunk(stream, format!("data: {note}\n\n").as_bytes()).await.is_err() {
                            return Ok(());
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            _ = tokio::time::sleep(Duration::from_secs(15)) => {
                if http::write_chunk(stream, b": heartbeat\n\n").await.is_err() {
                    return Ok(());
                }
            }
        }
    }
    let _ = http::end_chunks(stream).await;
    Ok(())
}

async fn start_run(state: Arc<State>, req: &http::Request, stream: &mut TcpStream) -> io::Result<()> {
    let body = match parse_json_body(req) {
        Ok(v) => v,
        Err(status) => return http::respond_error(stream, status, "invalid JSON").await,
    };
    let prompt = body.get("prompt").and_then(Value::as_str).unwrap_or("");
    if prompt.trim().is_empty() {
        return http::respond_error(stream, 400, "prompt is required").await;
    }
    let prompt = prompt.to_string();
    let resume_id = body
        .get("session_id")
        .and_then(Value::as_str)
        .map(str::to_string);

    // One active run at a time: a second POST is rejected 409, never
    // queued silently (documented behavior; steer the active run or
    // interrupt it first). Check-and-set under the lock.
    let mut active_guard = state.active.lock().await;
    if active_guard.is_some() {
        return http::respond_error(stream, 409, "a run is already active").await;
    }

    // Session log: resume (validated id) or create fresh.
    let dir = state.config.session_dir.clone();
    let cwd = PathBuf::from(&state.config.cwd);
    let (log, resumed_messages) = match &resume_id {
        Some(id) => {
            let Some(path) = resolve_session_file(&dir, id) else {
                return http::respond_error(stream, 404, "no such session").await;
            };
            match SessionLog::open(&path).and_then(|log| {
                replay(&path).map(|r| (log, r.messages))
            }) {
                Ok(pair) => pair,
                Err(e) => {
                    return http::respond_error(stream, 500, &format!("session open failed: {e}"))
                        .await
                }
            }
        }
        None => match SessionLog::create(&dir, &cwd) {
            Ok((log, _header)) => (log, Vec::new()),
            Err(e) => {
                return http::respond_error(stream, 500, &format!("session create failed: {e}"))
                    .await
            }
        },
    };
    let session_id = log.id().to_string();
    let log = Arc::new(log);

    // Ask policy, no human in the loop: the sandbox IS the
    // authorization boundary. Under a real sandbox backend ask
    // auto-allows; without one, no hook is installed and core
    // fails closed (deny). Deny verdicts never reach this hook.
    let hooks = Hooks {
        approval: if state.config.ask_auto_allow {
            Some(Arc::new(|_tool: String, _args: Value| {
                Box::pin(async { true })
            }))
        } else {
            None
        },
        ..Hooks::default()
    };

    let (tx, mut rx) = mpsc::channel::<AgentEvent>(EVENT_CHANNEL_CAPACITY);
    let mut agent = (state.factory)(tx, hooks);
    let before = if resumed_messages.is_empty() {
        // Fresh session: log the system message like the CLI does.
        for msg in agent.messages() {
            let _ = log.append_message(&msg);
        }
        agent.messages().len()
    } else {
        agent.set_messages(resumed_messages);
        agent.messages().len()
    };
    let control = agent.control();
    *active_guard = Some(ActiveRun {
        session_id: session_id.clone(),
        control,
    });
    drop(active_guard);

    // Event forwarder: session log (spine) + SSE broadcast + usage.
    let fwd_state = state.clone();
    let fwd_log = log.clone();
    let fwd_session = session_id.clone();
    let forwarder = tokio::spawn(async move {
        while let Some(event) = rx.recv().await {
            let _ = fwd_log.append_event(&event);
            if let AgentEvent::AgentEnd { usage, .. } = &event {
                fwd_state.usage_total.lock().await.add(*usage);
            }
            fwd_state.broadcast(json!({
                "kind": "agent_event",
                "session_id": fwd_session,
                "event": event,
            }));
        }
    });

    let run_state = state.clone();
    let run_session = session_id.clone();
    tokio::spawn(async move {
        let outcome = agent.prompt(prompt).await;
        // Persist new transcript messages (events already logged live).
        for msg in agent.messages().iter().skip(before) {
            let _ = log.append_message(msg);
        }
        drop(agent); // closes event channel; forwarder drains + ends
        let _ = forwarder.await;
        let (status, usage, turns, tool_calls) = match &outcome {
            Ok(o) => (
                serde_json::to_value(&o.status).unwrap_or(Value::Null),
                json!({
                    "input_tokens": o.usage.input_tokens,
                    "output_tokens": o.usage.output_tokens,
                }),
                o.turns,
                o.tool_calls,
            ),
            Err(e) => (json!({ "error": e.to_string() }), json!({}), 0, 0),
        };
        {
            let mut active = run_state.active.lock().await;
            if active
                .as_ref()
                .map(|a| a.session_id == run_session)
                .unwrap_or(false)
            {
                *active = None;
            }
        }
        run_state.broadcast(json!({
            "kind": "run_finished",
            "session_id": run_session,
            "status": status,
            "usage": usage,
            "turns": turns,
            "tool_calls": tool_calls,
        }));
    });

    http::respond_json(
        stream,
        200,
        &json!({ "session_id": session_id, "status": "started" }),
    )
    .await
}
