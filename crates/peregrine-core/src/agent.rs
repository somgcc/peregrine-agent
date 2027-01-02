//! The agent loop (adapted from Pi `runLoop`).
//!
//! `Agent` owns state (model, tools, messages) + two queues (steer: injected
//! after the current turn; follow-up: run only when the agent would stop)
//! and one cancellation flag per run. `prompt()` errors if a run is active;
//! use `steer()` / `follow_up()` instead.
//!
//! Events go over a bounded `tokio::mpsc` channel. Streaming deltas are
//! dropped (and counted) when the reader falls behind, so a slow renderer
//! never slows the loop. Structural events (start/end of runs, turns,
//! messages, tools) are delivered: an eighth of the channel is reserved for
//! them, and the loop waits briefly for a reader that still lags.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use futures::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::guardrails::{GuardrailAction, Guardrails, Verdict};
use crate::llm::{LlmClient, LlmEvent, LlmRequest, StopReason, StreamAccumulator, Usage};
use crate::tool::{ToolCtx, ToolRegistry, ToolResult};
use crate::transcript::{Message, SystemSection, ToolDef};

/// How a run ended.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Completed,
    MaxTurnsExceeded,
    Denied(String),
    Error(String),
    Aborted,
}

/// The outcome of one `run()`. `usage`, `turns`, and `tool_calls` count only
/// this run (budgets also reset per run), while `Agent::usage()` accumulates
/// token usage across the whole session.
#[derive(Debug, Clone)]
pub struct AgentOutcome {
    pub status: RunStatus,
    pub usage: Usage,
    pub turns: usize,
    pub tool_calls: usize,
    /// Events dropped because the event channel was full (coalescing).
    pub dropped_events: usize,
}

/// Error from `prompt()` / setup — never from the loop itself, which is total.
#[derive(Debug)]
pub enum AgentError {
    AlreadyRunning,
    NoMessages,
}

impl std::fmt::Display for AgentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AgentError::AlreadyRunning => write!(f, "an agent run is already active"),
            AgentError::NoMessages => write!(f, "no messages to run on"),
        }
    }
}

impl std::error::Error for AgentError {}

/// Events emitted by the loop. The UI is just one subscriber.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    AgentStart {
        model: String,
    },
    AgentEnd {
        status: RunStatus,
        usage: Usage,
    },
    TurnStart {
        turn: usize,
    },
    TurnEnd {
        turn: usize,
        /// What this turn's request cost.
        #[serde(default)]
        usage: Usage,
    },
    /// The provider refused or dropped the request; it is sent again after
    /// `delay_ms`.
    ProviderRetry {
        attempt: u32,
        delay_ms: u64,
        reason: String,
    },
    MessageStart,
    MessageUpdate {
        text_delta: String,
        thinking: bool,
    },
    MessageEnd {
        text: String,
    },
    ToolExecutionStart {
        /// The model's call id, as in the transcript.
        id: String,
        name: String,
        /// The call arguments, so a UI can render the card without
        /// waiting for the transcript. `#[serde(default)]` keeps
        /// pre-v0.2-web session logs replayable.
        #[serde(default)]
        args: serde_json::Value,
    },
    ToolExecutionUpdate {
        id: String,
        text: String,
    },
    ToolExecutionEnd {
        id: String,
        name: String,
        is_error: bool,
        #[serde(default)]
        duration_ms: u64,
        /// Result text, truncated (see `RESULT_PREVIEW_CHARS`); the full
        /// result lives in the transcript's `ToolResult` message.
        #[serde(default)]
        result_preview: String,
    },
}

/// What `before_tool_call` may decide. This is the ONLY permission gate.
#[derive(Debug, Clone)]
pub enum BeforeToolCall {
    Allow,
    Block { reason: String },
}

/// What `finish_turn` may decide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnDecision {
    End,
    Continue,
}

/// Hook type aliases (kept short so the `Hooks` struct stays readable).
pub type BeforeToolCallHook = Arc<dyn Fn(&str, &serde_json::Value) -> BeforeToolCall + Send + Sync>;
pub type AfterToolCallHook = Arc<dyn Fn(&str, &ToolResult) -> Option<ToolResult> + Send + Sync>;
pub type FinishTurnHook = Arc<dyn Fn() -> TurnDecision + Send + Sync>;
pub type PrepareRequestHook = Arc<dyn Fn(&mut Vec<Message>) + Send + Sync>;
pub type PrepareNextTurnHook = Arc<dyn Fn() -> Vec<Message> + Send + Sync>;
pub type TransformContextHook = Arc<dyn Fn(Vec<Message>) -> Vec<Message> + Send + Sync>;
/// Async resolution for a guardrail `Ask` verdict: given (tool name,
/// args), resolve `true` to execute, `false` to refuse. The frontend
/// owns the policy — Peregrine's is automatic, no human in the loop:
/// the sandbox IS the authorization boundary, so the web console
/// auto-allows ask when a real sandbox backend is active and installs
/// no hook (fail-closed deny) when it is not. `Ask` is the ONLY
/// verdict this hook can resolve — `Deny` never reaches it.
pub type ApprovalHook = Arc<
    dyn Fn(
            String,
            serde_json::Value,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = bool> + Send>>
        + Send
        + Sync,
>;

/// Max chars of tool result carried in `ToolExecutionEnd::result_preview`.
pub const RESULT_PREVIEW_CHARS: usize = 2000;

/// Hooks. All total: they return values, never `Result`, and must not fail
/// the loop. All optional; `Hooks::default()` is a plain loop.
#[derive(Default)]
pub struct Hooks {
    /// The permission gate. Called after guardrail evaluation, before
    /// execution. `Block` becomes an `is_error` result.
    pub before_tool_call: Option<BeforeToolCallHook>,
    /// May override a tool result field-by-field.
    pub after_tool_call: Option<AfterToolCallHook>,
    /// Decides whether the run ends after a turn.
    pub finish_turn: Option<FinishTurnHook>,
    /// May mutate the request messages in place (e.g. compaction).
    pub prepare_request: Option<PrepareRequestHook>,
    /// May add messages before the next turn (e.g. context/model swaps).
    pub prepare_next_turn: Option<PrepareNextTurnHook>,
    /// May prune/inject at the transcript level before a request.
    pub transform_context: Option<TransformContextHook>,
    /// Resolves guardrail `Ask` verdicts. `None` (default) keeps the
    /// v0.1 behavior: ask = error result, nothing executes.
    pub approval: Option<ApprovalHook>,
}

/// Capacity of the bounded event channel.
pub const EVENT_CHANNEL_CAPACITY: usize = 256;

/// How long the loop waits for a full channel to take a structural event.
/// After one timeout it stops waiting until the reader recovers.
const EVENT_PATIENCE: std::time::Duration = std::time::Duration::from_secs(5);

/// Shared control handle for a run: the steer queue and the cancel flag.
///
/// The loop owns the `Agent` exclusively while a run is in flight, so the
/// CLI cannot call `Agent::steer` (which needs `&mut self`) from another
/// task. `AgentControl` is the escape hatch: `Agent::control()` hands out
/// an `Arc` of it, and the CLI's stdin task / Ctrl-C watcher steer and
/// abort through it while the run task holds the agent. The loop drains
/// the queue at every turn boundary.
pub struct AgentControl {
    steer_queue: std::sync::Mutex<VecDeque<Message>>,
    /// A watch, not a `Notify`: every tool of a parallel batch waits on it,
    /// and an abort must reach all of them.
    cancelled: tokio::sync::watch::Sender<bool>,
}

impl AgentControl {
    fn new() -> Self {
        Self {
            steer_queue: std::sync::Mutex::new(VecDeque::new()),
            cancelled: tokio::sync::watch::Sender::new(false),
        }
    }

    /// Queue a message to be injected after the current turn.
    pub fn steer(&self, msg: Message) {
        self.steer_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(msg);
    }

    /// Abort the current run. The loop observes the flag between turns
    /// and at stream poll time.
    pub fn abort(&self) {
        self.cancelled.send_replace(true);
    }

    /// True when an abort was requested.
    pub fn is_cancelled(&self) -> bool {
        *self.cancelled.borrow()
    }

    fn drain_steer(&self) -> Vec<Message> {
        self.steer_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
            .collect()
    }

    fn reset_cancelled(&self) {
        self.cancelled.send_replace(false);
    }

    /// Wait until an abort is requested.
    async fn cancelled(&self) {
        // Cannot fail: `self` holds the sender.
        let _ = self.cancelled.subscribe().wait_for(|c| *c).await;
    }
}

pub struct Agent {
    client: Arc<dyn LlmClient>,
    tools: Arc<ToolRegistry>,
    ctx: ToolCtx,
    model: String,
    messages: Vec<Message>,
    guardrails: Guardrails,
    hooks: Hooks,
    event_tx: Option<mpsc::Sender<AgentEvent>>,
    control: Arc<AgentControl>,
    follow_up_queue: VecDeque<Message>,
    running: Arc<AtomicBool>,
    /// Cumulative token usage across all runs on this `Agent`.
    usage: Usage,
    tool_calls_made: AtomicUsize,
    dropped_events: Arc<AtomicUsize>,
    /// The event reader timed out once; do not wait for it again.
    reader_stalled: AtomicBool,
    last_tool_defs: Vec<ToolDef>,
}

impl Agent {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        client: Arc<dyn LlmClient>,
        tools: Arc<ToolRegistry>,
        ctx: ToolCtx,
        model: String,
        system_sections: Vec<SystemSection>,
        guardrails: Guardrails,
        hooks: Hooks,
        event_tx: Option<mpsc::Sender<AgentEvent>>,
    ) -> Self {
        let defs = tools.defs();
        let messages = vec![Message::System {
            sections: system_sections,
            tools_added: defs.clone(),
            tools_removed: vec![],
        }];
        Self {
            client,
            tools,
            ctx,
            model,
            messages,
            guardrails,
            hooks,
            event_tx,
            control: Arc::new(AgentControl::new()),
            follow_up_queue: VecDeque::new(),
            running: Arc::new(AtomicBool::new(false)),
            usage: Usage::default(),
            tool_calls_made: AtomicUsize::new(0),
            dropped_events: Arc::new(AtomicUsize::new(0)),
            reader_stalled: AtomicBool::new(false),
            last_tool_defs: defs,
        }
    }

    /// The current transcript (cloned).
    pub fn messages(&self) -> Vec<Message> {
        self.messages.clone()
    }

    /// Append messages directly (used for resume).
    pub fn append_messages(&mut self, messages: Vec<Message>) {
        self.messages.extend(messages);
    }

    /// Replace the transcript wholesale (used for session resume: the
    /// replayed transcript already carries its system message and tool
    /// loadout). Recomputes the loadout snapshot from the replay.
    pub fn set_messages(&mut self, messages: Vec<Message>) {
        self.last_tool_defs = crate::transcript::ToolLoadout::replay(&messages).tools;
        self.messages = messages;
    }

    /// Queue a message to be injected after the current turn.
    pub fn steer(&mut self, msg: Message) {
        self.control.steer(msg);
    }

    /// Queue a message to run only when the agent would otherwise stop.
    pub fn follow_up(&mut self, msg: Message) {
        self.follow_up_queue.push_back(msg);
    }

    /// Abort the current run. The in-flight stream is dropped; the loop
    /// observes the flag between turns and at stream poll time.
    pub fn abort(&self) {
        self.control.abort();
    }

    /// The shared control handle: steer and abort from another task while
    /// a run holds the agent. Cloned handles stay valid across runs.
    pub fn control(&self) -> Arc<AgentControl> {
        self.control.clone()
    }

    /// True when an abort was requested for the current run.
    pub fn is_cancelled(&self) -> bool {
        self.control.is_cancelled()
    }

    /// Cumulative token usage across all runs on this `Agent`.
    pub fn usage(&self) -> Usage {
        self.usage
    }

    /// Send one user prompt and run the loop. Errors if a run is active.
    pub async fn prompt(&mut self, text: String) -> Result<AgentOutcome, AgentError> {
        if self
            .running
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err(AgentError::AlreadyRunning);
        }
        self.control.reset_cancelled();
        self.messages.push(Message::user_text(text));
        let outcome = self.run_loop().await;
        self.running.store(false, Ordering::SeqCst);
        Ok(outcome)
    }

    /// Run the loop over the current transcript and queues (used after
    /// resume, or after `steer`/`follow_up` without a new prompt).
    pub async fn run(&mut self) -> Result<AgentOutcome, AgentError> {
        if self
            .running
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err(AgentError::AlreadyRunning);
        }
        if self.messages.is_empty() {
            self.running.store(false, Ordering::SeqCst);
            return Err(AgentError::NoMessages);
        }
        self.control.reset_cancelled();
        let outcome = self.run_loop().await;
        self.running.store(false, Ordering::SeqCst);
        Ok(outcome)
    }

    /// Deliver a structural event. Never blocks for long: see [`EVENT_PATIENCE`].
    async fn emit(&self, event: AgentEvent) {
        let Some(tx) = &self.event_tx else { return };
        let event = match tx.try_send(event) {
            Ok(()) => {
                self.reader_stalled.store(false, Ordering::Relaxed);
                return;
            }
            Err(mpsc::error::TrySendError::Closed(_)) => return,
            Err(mpsc::error::TrySendError::Full(event)) => event,
        };
        if self.reader_stalled.load(Ordering::Relaxed)
            || matches!(
                tx.send_timeout(event, EVENT_PATIENCE).await,
                Err(mpsc::error::SendTimeoutError::Timeout(_))
            )
        {
            self.reader_stalled.store(true, Ordering::Relaxed);
            self.dropped_events.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Send a streaming delta, or drop and count it when the reader lags.
    fn emit_delta(&self, event: AgentEvent) {
        if let Some(tx) = &self.event_tx {
            send_delta(tx, event, &self.dropped_events);
        }
    }

    fn drain_steer(&mut self) -> Vec<Message> {
        self.control.drain_steer()
    }

    fn drain_follow_up(&mut self) -> Vec<Message> {
        self.follow_up_queue.drain(..).collect()
    }

    /// Append a system message describing the tool-loadout delta, if the
    /// registry changed since the last turn.
    fn append_tool_loadout_delta(&mut self) {
        let current = self.tools.defs();
        if current == self.last_tool_defs {
            return;
        }
        let added: Vec<ToolDef> = current
            .iter()
            .filter(|d| !self.last_tool_defs.iter().any(|o| o.name == d.name))
            .cloned()
            .collect();
        let removed: Vec<String> = self
            .last_tool_defs
            .iter()
            .filter(|o| !current.iter().any(|d| d.name == o.name))
            .map(|o| o.name.clone())
            .collect();
        self.messages.push(Message::System {
            sections: vec![],
            tools_added: added,
            tools_removed: removed,
        });
        self.last_tool_defs = current;
    }

    async fn run_loop(&mut self) -> AgentOutcome {
        self.guardrails.reset_for_run();
        let tool_calls_baseline = self.tool_calls_made.load(Ordering::SeqCst);
        let mut run_usage = Usage::default();
        let mut turns = 0usize;
        self.emit(AgentEvent::AgentStart {
            model: self.model.clone(),
        })
.await;
        let mut status = RunStatus::Completed;
        let mut pending: Vec<Message> = self.drain_steer();
        let mut need_turn = true;

        'outer: loop {
            while need_turn {
                need_turn = false;

                // prepare_next_turn hooks may add messages / swap context.
                if let Some(hook) = &self.hooks.prepare_next_turn {
                    pending.extend(hook());
                }
                self.append_tool_loadout_delta();
                if !pending.is_empty() {
                    self.messages.append(&mut pending);
                }

                if self.control.is_cancelled() {
                    status = RunStatus::Aborted;
                    break 'outer;
                }

                turns += 1;
                let turn = turns;
                if self
                    .guardrails
                    .evaluate(GuardrailAction::TurnStart { turn })
                    == Verdict::Deny
                {
                    status = RunStatus::MaxTurnsExceeded;
                    break 'outer;
                }
                self.emit(AgentEvent::TurnStart { turn })
.await;

                if let Some(hook) = &self.hooks.prepare_request {
                    hook(&mut self.messages);
                }
                let request_messages = match &self.hooks.transform_context {
                    Some(hook) => hook(self.messages.clone()),
                    None => self.messages.clone(),
                };
                let req = LlmRequest::new(self.model.clone(), request_messages, self.tools.defs());
                // The turn deadline bounds the WHOLE turn: the model
                // stream and the tool calls that follow it. A tool call
                // gets at most the remaining turn time, and at most the
                // per-tool budget — whichever is shorter.
                let turn_timeout = self.guardrails.budgets.turn_timeout;
                let turn_deadline = tokio::time::Instant::now() + turn_timeout;

                self.emit(AgentEvent::MessageStart).await;
                let acc =
                    match tokio::time::timeout_at(turn_deadline, self.collect_stream(&req)).await {
                        Ok(acc) => acc,
                        Err(_) => {
                            self.emit(AgentEvent::TurnEnd { turn, usage: Usage::default() })
.await;
                            status = RunStatus::Error(format!(
                                "turn {turn} timed out after {}s",
                                turn_timeout.as_secs()
                            ));
                            break 'outer;
                        }
                    };
                let usage = acc.usage;
                run_usage.add(usage);
                self.usage.add(usage);

                match acc.stop_reason {
                    Some(StopReason::Error) => {
                        let msg = acc.error.unwrap_or_else(|| "provider error".to_string());
                        self.emit(AgentEvent::MessageEnd {
                            text: String::new(),
                        })
.await;
                        self.emit(AgentEvent::TurnEnd { turn, usage })
.await;
                        status = RunStatus::Error(msg);
                        break 'outer;
                    }
                    Some(StopReason::Aborted) => {
                        self.emit(AgentEvent::MessageEnd {
                            text: String::new(),
                        })
.await;
                        self.emit(AgentEvent::TurnEnd { turn, usage })
.await;
                        status = RunStatus::Aborted;
                        break 'outer;
                    }
                    _ => {}
                }

                let stop_reason = acc.stop_reason;
                let (assistant_msg, arg_errors) = acc.into_message_with_arg_errors();
                let text = assistant_msg.text().unwrap_or_default();
                self.emit(AgentEvent::MessageEnd { text })
.await;
                // Own the call data before moving the message into the
                // transcript: results must be appended in source order.
                let owned_calls: Vec<(String, String, serde_json::Value)> = assistant_msg
                    .tool_calls()
                    .into_iter()
                    .map(|(id, name, args)| (id.to_string(), name.to_string(), args.clone()))
                    .collect();
                let had_tool_calls = !owned_calls.is_empty();
                self.messages.push(assistant_msg);

                if had_tool_calls {
                    if stop_reason == Some(StopReason::Length) {
                        // Args may be truncated: never execute them.
                        for (id, _, _) in &owned_calls {
                            self.messages.push(Message::ToolResult {
                                call_id: id.clone(),
                                result: ToolResult::error(
                                    "refused to execute tool call: response hit the length limit, arguments may be truncated",
                                ),
                            });
                        }
                    } else {
                        let call_refs: Vec<(&str, &str, &serde_json::Value)> = owned_calls
                            .iter()
                            .map(|(id, name, args)| (id.as_str(), name.as_str(), args))
                            .collect();
                        let results = self
                            .execute_tool_calls(&call_refs, &arg_errors, turn_deadline)
                            .await;
                        for ((id, _, _), result) in owned_calls.iter().zip(results) {
                            self.messages.push(Message::ToolResult {
                                call_id: id.clone(),
                                result,
                            });
                        }
                    }
                }

                self.emit(AgentEvent::TurnEnd { turn, usage })
.await;

                if let Some(hook) = &self.hooks.finish_turn {
                    if hook() == TurnDecision::End {
                        break 'outer;
                    }
                }

                pending = self.drain_steer();
                if had_tool_calls || !pending.is_empty() {
                    need_turn = true;
                }
            }

            // The agent would stop: run follow-ups, if any.
            let follow_ups = self.drain_follow_up();
            if follow_ups.is_empty() {
                break 'outer;
            }
            pending = follow_ups;
            need_turn = true;
        }

        self.emit(AgentEvent::AgentEnd {
            status: status.clone(),
            usage: run_usage,
        })
.await;
        AgentOutcome {
            status,
            usage: run_usage,
            turns,
            tool_calls: self.tool_calls_made.load(Ordering::SeqCst) - tool_calls_baseline,
            dropped_events: self.dropped_events.load(Ordering::Relaxed),
        }
    }

    /// Stream one assistant response, forwarding deltas as events and
    /// accumulating the message. Never panics on provider failure.
    async fn collect_stream(&self, req: &LlmRequest) -> StreamAccumulator {
        let mut stream = self.client.stream(req.clone());
        let mut acc = StreamAccumulator::new();
        let idle_timeout = self.guardrails.budgets.stream_idle_timeout;
        let idle_sleep = tokio::time::sleep(idle_timeout);
        tokio::pin!(idle_sleep);
        loop {
            let event = tokio::select! {
                biased;
                _ = self.cancelled_wait() => {
                    let _ = acc.feed(LlmEvent::Done {
                        usage: acc.usage,
                        stop_reason: StopReason::Aborted,
                    });
                    break;
                }
                _ = &mut idle_sleep, if !idle_timeout.is_zero() => {
                    let _ = acc.feed(LlmEvent::Error {
                        message: format!(
                            "provider stream idle timeout after {:?} (no stream events received)",
                            idle_timeout
                        ),
                    });
                    break;
                }
                event = stream.next() => event,
            };
            let Some(event) = event else {
                if acc.stop_reason.is_none() {
                    let _ = acc.feed(LlmEvent::Error {
                        message: "provider stream ended without a terminal event".to_string(),
                    });
                }
                break;
            };
            if !idle_timeout.is_zero() {
                idle_sleep
                    .as_mut()
                    .reset(tokio::time::Instant::now() + idle_timeout);
            }
            match &event {
                LlmEvent::TextDelta { text } => self.emit_delta(AgentEvent::MessageUpdate {
                    text_delta: text.clone(),
                    thinking: false,
                }),
                LlmEvent::Retry {
                    attempt,
                    delay_ms,
                    reason,
                } => {
                    self.emit(AgentEvent::ProviderRetry {
                        attempt: *attempt,
                        delay_ms: *delay_ms,
                        reason: reason.clone(),
                    })
                    .await
                }
                LlmEvent::ThinkingDelta { text } => self.emit_delta(AgentEvent::MessageUpdate {
                    text_delta: text.clone(),
                    thinking: true,
                }),
                _ => {}
            }
            if !acc.feed(event) {
                break;
            }
        }
        acc
    }

    /// Execute one batch of tool calls: prepare sequentially (validation,
    /// guardrail evaluation, permission hook — each exactly once, in source
    /// order), execute concurrently, results in the assistant's source order.
    /// `turn_deadline` is the wall-clock end of the turn: no tool call may
    /// run past it, whatever the per-tool budget says.
    async fn execute_tool_calls(
        &mut self,
        calls: &[(&str, &str, &serde_json::Value)],
        arg_errors: &[Option<String>],
        turn_deadline: tokio::time::Instant,
    ) -> Vec<ToolResult> {
        enum Prepared<'a> {
            Ready {
                tool: Arc<dyn crate::tool::Tool>,
                name: &'a str,
                args: &'a serde_json::Value,
            },
            Failed(ToolResult),
        }
        let mut prepared: Vec<Prepared<'_>> = Vec::with_capacity(calls.len());
        for (index, (_id, name, args)) in calls.iter().enumerate() {
            if let Some(Some(err)) = arg_errors.get(index) {
                prepared.push(Prepared::Failed(ToolResult::error(err.clone())));
                continue;
            }
            let Some(tool) = self.tools.get(name) else {
                prepared.push(Prepared::Failed(ToolResult::error(format!(
                    "unknown tool: {name}"
                ))));
                continue;
            };
            match validate_args(tool.parameters(), args) {
                Err(e) => prepared.push(Prepared::Failed(ToolResult::error(e))),
                Ok(()) => {
                    // Guardrail evaluation is sequential, exactly once per
                    // call, in source order.
                    let verdict = self
                        .guardrails
                        .evaluate(GuardrailAction::ToolCall { name, args });
                    let verdict = self.guardrails.resolve_ask(verdict);
                    // Deny is final. Ask goes to the approval hook if a
                    // frontend installed one (web console); without one,
                    // or on refusal, ask fails closed exactly as in v0.1.
                    let cleared = match verdict {
                        Verdict::Deny => {
                            prepared.push(Prepared::Failed(ToolResult::error(format!(
                                "denied by guardrail: tool call budget, loop detection, or turn limit (tool: {name})"
                            ))));
                            false
                        }
                        Verdict::Ask => {
                            let approved = match &self.hooks.approval {
                                // An abort must not wait for the answer.
                                Some(hook) => tokio::select! {
                                    biased;
                                    () = self.control.cancelled() => {
                                        prepared.push(Prepared::Failed(ToolResult::error(
                                            format!("tool {name} aborted"),
                                        )));
                                        continue;
                                    }
                                    ok = hook(name.to_string(), (*args).clone()) => ok,
                                },
                                None => false,
                            };
                            if !approved {
                                prepared.push(Prepared::Failed(ToolResult::error(format!(
                                    "tool call requires a sandbox (guardrail ask) and none is active (tool: {name})"
                                ))));
                            }
                            approved
                        }
                        Verdict::Allow => true,
                    };
                    if cleared {
                        // The permission hook is the ONLY other gate; it
                        // applies to approved asks too.
                        let blocked = match &self.hooks.before_tool_call {
                            Some(hook) => match hook(name, args) {
                                BeforeToolCall::Allow => None,
                                BeforeToolCall::Block { reason } => Some(reason),
                            },
                            None => None,
                        };
                        match blocked {
                            Some(reason) => {
                                prepared.push(Prepared::Failed(ToolResult::error(format!(
                                    "blocked by hook: {reason}"
                                ))));
                            }
                            None => prepared.push(Prepared::Ready {
                                tool: tool.clone(),
                                name,
                                args,
                            }),
                        }
                    }
                }
            }
        }

        // Borrow self immutably for the concurrent phase: the async blocks
        // capture a shared reference, so the `map` closure stays `FnMut`.
        // Each call gets the shorter of the per-tool budget and the time
        // left in the turn, so the turn deadline bounds tool execution.
        let tool_timeout = self.guardrails.budgets.tool_timeout;
        let call_timeout =
            tool_timeout.min(turn_deadline.saturating_duration_since(tokio::time::Instant::now()));
        let this: &Agent = self;
        let futures: Vec<_> = prepared
            .iter()
            .zip(calls)
            .map(|(p, (id, name, args))| async move {
                match p {
                    // Refused calls are shown too: a UI that hides them
                    // leaves the user guessing why the model changed course.
                    Prepared::Failed(result) => {
                        this.emit_tool_start(id, name, args).await;
                        this.emit_tool_end(id, name, result, 0).await;
                        result.clone()
                    }
                    Prepared::Ready { tool, name, args } => {
                        this.execute_one(tool, id, name, args, call_timeout).await
                    }
                }
            })
            .collect();
        futures::future::join_all(futures).await
    }

    /// Wait until an abort is requested. Polled by tool execution so a
    /// long tool call ends promptly on Ctrl-C instead of running to its
    /// timeout.
    async fn cancelled_wait(&self) {
        self.control.cancelled().await
    }

    async fn emit_tool_start(&self, id: &str, name: &str, args: &serde_json::Value) {
        self.emit(AgentEvent::ToolExecutionStart {
            id: id.to_string(),
            name: name.to_string(),
            args: args.clone(),
        })
        .await
    }

    async fn emit_tool_end(&self, id: &str, name: &str, result: &ToolResult, duration_ms: u64) {
        self.emit(AgentEvent::ToolExecutionEnd {
            id: id.to_string(),
            name: name.to_string(),
            is_error: result.is_error,
            duration_ms,
            result_preview: result.content.chars().take(RESULT_PREVIEW_CHARS).collect(),
        })
        .await
    }

    /// One prepared tool call: execute (concurrent with its batch), then the
    /// after-hook. Every failure mode becomes an `is_error` result. The
    /// call is bounded by `timeout`: on expiry the tool's future is dropped
    /// and a timeout error is returned instead of hanging the turn.
    async fn execute_one(
        &self,
        tool: &Arc<dyn crate::tool::Tool>,
        id: &str,
        name: &str,
        args: &serde_json::Value,
        timeout: std::time::Duration,
    ) -> ToolResult {
        self.tool_calls_made.fetch_add(1, Ordering::SeqCst);
        let started = std::time::Instant::now();
        self.emit_tool_start(id, name, args).await;
        // Live output: this call's chunks go to the event channel as
        // ToolExecutionUpdate, so the UI prints them as they arrive. The
        // sink only try-sends — the loop never awaits the renderer.
        let mut ctx = self.ctx.clone();
        if let Some(tx) = self.event_tx.clone() {
            let id = id.to_string();
            let dropped = self.dropped_events.clone();
            ctx.output_sink = Some(Arc::new(move |text: &str| {
                let update = AgentEvent::ToolExecutionUpdate {
                    id: id.clone(),
                    text: text.to_string(),
                };
                send_delta(&tx, update, &dropped);
            }));
        }
        // The call is bounded by `timeout`, and by an abort: whichever
        // fires first ends the call with an error result instead of
        // hanging the turn. Dropping the tool future kills a running
        // bash child (kill_on_drop at spawn).
        let run = async {
            tokio::select! {
                result = tool.execute(&ctx, args.clone()) => result,
                () = self.cancelled_wait() => {
                    ToolResult::error(format!("tool {name} aborted"))
                }
            }
        };
        let mut result = match tokio::time::timeout(timeout, run).await {
            Ok(result) => result,
            Err(_) => ToolResult::error(format!("tool {name} timed out after {timeout:?}")),
        };
        if let Some(hook) = &self.hooks.after_tool_call {
            if let Some(overridden) = hook(name, &result) {
                result = overridden;
            }
        }
        self.emit_tool_end(id, name, &result, started.elapsed().as_millis() as u64)
            .await;
        result
    }
}

/// Send a delta unless the channel is down to its structural reserve.
fn send_delta(tx: &mpsc::Sender<AgentEvent>, event: AgentEvent, dropped: &AtomicUsize) {
    let reserve = tx.max_capacity() / 8;
    if tx.capacity() <= reserve
        || matches!(tx.try_send(event), Err(mpsc::error::TrySendError::Full(_)))
    {
        dropped.fetch_add(1, Ordering::Relaxed);
    }
}

/// Light argument validation against a tool's JSON Schema: the args must be
/// an object and must carry every `required` property. Full JSON Schema
/// validation (types, formats, nested constraints) is a documented v0.1
/// limitation; the schema is still the single source of truth for the model.
pub fn validate_args(schema: schemars::Schema, args: &serde_json::Value) -> Result<(), String> {
    let obj = args
        .as_object()
        .ok_or_else(|| "tool arguments must be a JSON object".to_string())?;
    let schema_json = serde_json::to_value(schema).unwrap_or(serde_json::Value::Null);
    if let Some(required) = schema_json.get("required").and_then(|r| r.as_array()) {
        for field in required {
            if let Some(field) = field.as_str() {
                if !obj.contains_key(field) {
                    return Err(format!("missing required argument: {field}"));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::LlmEvent;
    use crate::tool::Tool;
    use futures::stream;
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::time::Duration;
    use tokio::sync::Notify;

    /// A scripted provider: each `stream()` call plays the next script.
    struct ScriptedClient {
        scripts: Mutex<VecDeque<Vec<LlmEvent>>>,
    }

    impl ScriptedClient {
        fn new(scripts: Vec<Vec<LlmEvent>>) -> Self {
            Self {
                scripts: Mutex::new(scripts.into()),
            }
        }
    }

    impl LlmClient for ScriptedClient {
        fn stream(
            &self,
            _req: LlmRequest,
        ) -> std::pin::Pin<Box<dyn futures::Stream<Item = LlmEvent> + Send + '_>> {
            let events = self.scripts.lock().unwrap().pop_front().unwrap_or_else(|| {
                vec![LlmEvent::Done {
                    usage: Usage::default(),
                    stop_reason: StopReason::Stop,
                }]
            });
            Box::pin(stream::iter(events))
        }
    }

    struct FakeBash {
        output: String,
    }

    impl Tool for FakeBash {
        fn name(&self) -> &str {
            "bash"
        }

        fn description(&self) -> &str {
            "Fake bash."
        }

        fn parameters(&self) -> schemars::Schema {
            schemars::schema_for!(FakeBashArgs)
        }

        fn execute<'a>(
            &'a self,
            _ctx: &'a ToolCtx,
            _args: serde_json::Value,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ToolResult> + Send + 'a>> {
            let output = self.output.clone();
            Box::pin(async move { ToolResult::ok(output) })
        }
    }

    #[derive(serde::Deserialize, schemars::JsonSchema)]
    #[allow(dead_code)] // the fake ignores its args; the field proves schema derivation
    struct FakeBashArgs {
        command: String,
    }

    struct FakeOps;

    impl crate::ops::Ops for FakeOps {
        fn read_file(
            &self,
            _path: &std::path::Path,
            _offset: Option<usize>,
            _limit: Option<usize>,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = std::io::Result<String>> + Send + '_>>
        {
            Box::pin(async { Ok(String::new()) })
        }

        fn write_file(
            &self,
            _path: &std::path::Path,
            _content: &str,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = std::io::Result<()>> + Send + '_>>
        {
            Box::pin(async { Ok(()) })
        }

        fn edit_file(
            &self,
            _path: &std::path::Path,
            _edits: &[(String, String)],
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = std::io::Result<String>> + Send + '_>>
        {
            Box::pin(async { Ok(String::new()) })
        }

        fn run_command(
            &self,
            _cmd: &str,
            _timeout: Option<std::time::Duration>,
        ) -> std::pin::Pin<Box<dyn futures::Stream<Item = crate::ops::CmdChunk> + Send + '_>>
        {
            Box::pin(stream::empty())
        }
    }

    /// A provider whose first stream waits at a gate before finishing,
    /// so tests can steer / abort mid-run. Later streams return plain
    /// text. `entered` fires when the first stream reaches the gate.
    struct GatedClient {
        entered: Arc<Notify>,
        release: Arc<Notify>,
        calls: Mutex<usize>,
    }

    impl GatedClient {
        fn new(entered: Arc<Notify>, release: Arc<Notify>) -> Self {
            Self {
                entered,
                release,
                calls: Mutex::new(0),
            }
        }
    }

    impl LlmClient for GatedClient {
        fn stream(
            &self,
            _req: LlmRequest,
        ) -> std::pin::Pin<Box<dyn futures::Stream<Item = LlmEvent> + Send + '_>> {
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
                                    text: "working".to_string(),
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
                        text: "second turn".to_string(),
                    },
                    LlmEvent::Done {
                        usage: Usage::default(),
                        stop_reason: StopReason::Stop,
                    },
                ]))
            }
        }
    }

    /// A tool that never finishes on its own (sleeps 30 s): the timeout
    /// must cut it off, not the sleep.
    struct SlowTool;

    impl Tool for SlowTool {
        fn name(&self) -> &str {
            "slow"
        }

        fn description(&self) -> &str {
            "Sleeps 30 seconds."
        }

        fn parameters(&self) -> schemars::Schema {
            schemars::schema_for!(SlowArgs)
        }

        fn execute<'a>(
            &'a self,
            _ctx: &'a ToolCtx,
            _args: serde_json::Value,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ToolResult> + Send + 'a>> {
            Box::pin(async move {
                tokio::time::sleep(Duration::from_secs(30)).await;
                ToolResult::ok("slowly done")
            })
        }
    }

    #[derive(serde::Deserialize, schemars::JsonSchema)]
    struct SlowArgs {}

    fn test_agent(scripts: Vec<Vec<LlmEvent>>) -> Agent {
        test_agent_full(
            Arc::new(ScriptedClient::new(scripts)),
            crate::guardrails::Budgets::default(),
        )
    }

    fn test_agent_full(client: Arc<dyn LlmClient>, budgets: crate::guardrails::Budgets) -> Agent {
        let mut tools = ToolRegistry::new();
        tools.register(Arc::new(FakeBash {
            output: "a.txt\nb.txt".to_string(),
        }));
        tools.register(Arc::new(SlowTool));
        let ctx = ToolCtx::new("/tmp".into(), Arc::new(FakeOps));
        Agent::new(
            client,
            Arc::new(tools),
            ctx,
            "mock-1".to_string(),
            vec![SystemSection::new("rules", "Be concise.")],
            Guardrails::new(budgets, false),
            Hooks::default(),
            None,
        )
    }

    fn tool_call_script() -> Vec<LlmEvent> {
        vec![
            LlmEvent::ToolCallDelta {
                id: "c1".into(),
                name: Some("bash".into()),
                args_delta: "{\"command\": \"ls\"}".into(),
            },
            LlmEvent::Done {
                usage: Usage {
                    input_tokens: 5,
                    output_tokens: 5,
                    ..Default::default()
                },
                stop_reason: StopReason::ToolUse,
            },
        ]
    }

    fn text_script(text: &str) -> Vec<LlmEvent> {
        vec![
            LlmEvent::TextDelta {
                text: text.to_string(),
            },
            LlmEvent::Done {
                usage: Usage::default(),
                stop_reason: StopReason::Stop,
            },
        ]
    }

    #[tokio::test]
    async fn full_turn_with_tool_call() {
        let mut agent = test_agent(vec![
            tool_call_script(),
            text_script("Here are the files: a.txt, b.txt."),
        ]);
        let outcome = agent.prompt("list the files".to_string()).await.unwrap();
        assert_eq!(outcome.status, RunStatus::Completed);
        assert_eq!(outcome.turns, 2);
        assert_eq!(outcome.tool_calls, 1);
        let msgs = agent.messages();
        let results: Vec<_> = msgs
            .iter()
            .filter_map(|m| match m {
                Message::ToolResult { result, .. } => Some(result),
                _ => None,
            })
            .collect();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].content, "a.txt\nb.txt");
        assert!(!results[0].is_error);
        assert_eq!(outcome.usage.input_tokens, 5);
    }

    #[tokio::test]
    async fn provider_stream_without_terminal_event_is_an_error() {
        let mut agent = test_agent(vec![vec![LlmEvent::TextDelta {
            text: "partial response".to_string(),
        }]]);
        let outcome = agent.prompt("hello".to_string()).await.unwrap();

        assert!(matches!(
            outcome.status,
            RunStatus::Error(message) if message.contains("without a terminal event")
        ));
    }

    #[tokio::test]
    async fn length_stop_reason_fails_tool_calls() {
        let mut agent = test_agent(vec![vec![
            LlmEvent::ToolCallDelta {
                id: "c1".into(),
                name: Some("bash".into()),
                args_delta: "{\"command\": \"ls\"}".into(),
            },
            LlmEvent::Done {
                usage: Usage::default(),
                stop_reason: StopReason::Length,
            },
        ]]);
        let outcome = agent.prompt("list".to_string()).await.unwrap();
        assert_eq!(outcome.status, RunStatus::Completed);
        assert_eq!(outcome.tool_calls, 0, "truncated calls must not execute");
        let msgs = agent.messages();
        let result = msgs.iter().find_map(|m| match m {
            Message::ToolResult { result, .. } => Some(result),
            _ => None,
        });
        let result = result.unwrap();
        assert!(result.is_error);
        assert!(result.content.contains("length limit"));
    }

    #[tokio::test]
    async fn unknown_tool_becomes_error_result() {
        let mut agent = test_agent(vec![
            vec![
                LlmEvent::ToolCallDelta {
                    id: "c9".into(),
                    name: Some("nope".into()),
                    args_delta: "{}".into(),
                },
                LlmEvent::Done {
                    usage: Usage::default(),
                    stop_reason: StopReason::ToolUse,
                },
            ],
            text_script("done"),
        ]);
        let outcome = agent.prompt("go".to_string()).await.unwrap();
        assert_eq!(outcome.status, RunStatus::Completed);
        let msgs = agent.messages();
        let result = msgs.iter().find_map(|m| match m {
            Message::ToolResult { result, .. } => Some(result),
            _ => None,
        });
        assert!(result.unwrap().is_error);
    }

    #[tokio::test]
    async fn loop_detection_denies_repeated_calls() {
        // The model keeps issuing the identical bash call; the third
        // identical call must be denied by the guardrail.
        let script = || tool_call_script();
        let mut agent = test_agent(vec![script(), script(), script(), text_script("giving up")]);
        let outcome = agent.prompt("ls".to_string()).await.unwrap();
        assert_eq!(outcome.status, RunStatus::Completed);
        assert_eq!(outcome.tool_calls, 2, "third identical call denied");
        let msgs = agent.messages();
        let errors: Vec<_> = msgs
            .iter()
            .filter_map(|m| match m {
                Message::ToolResult { result, .. } if result.is_error => Some(result),
                _ => None,
            })
            .collect();
        assert_eq!(errors.len(), 1);
        assert!(errors[0].content.contains("denied by guardrail"));
    }

    #[tokio::test]
    async fn follow_up_queue_runs_after_stop() {
        let mut agent = test_agent(vec![text_script("first"), text_script("second")]);
        agent.follow_up(Message::user_text("and then?"));
        let outcome = agent.prompt("start".to_string()).await.unwrap();
        assert_eq!(outcome.status, RunStatus::Completed);
        assert_eq!(outcome.turns, 2);
    }

    #[tokio::test]
    async fn prompt_errors_when_run_active() {
        let mut agent = test_agent(vec![text_script("x")]);
        agent.running.store(true, Ordering::SeqCst);
        assert!(matches!(
            agent.prompt("y".to_string()).await,
            Err(AgentError::AlreadyRunning)
        ));
        agent.running.store(false, Ordering::SeqCst);
    }

    #[tokio::test]
    async fn provider_error_ends_run() {
        let mut agent = test_agent(vec![vec![LlmEvent::Error {
            message: "model exploded".into(),
        }]]);
        let outcome = agent.prompt("hi".to_string()).await.unwrap();
        assert_eq!(outcome.status, RunStatus::Error("model exploded".into()));
    }

    #[tokio::test]
    async fn before_tool_call_hook_can_block() {
        let mut agent = test_agent(vec![tool_call_script(), text_script("ok")]);
        agent.hooks.before_tool_call = Some(Arc::new(|_, _| BeforeToolCall::Block {
            reason: "no bash today".into(),
        }));
        let outcome = agent.prompt("ls".to_string()).await.unwrap();
        assert_eq!(outcome.status, RunStatus::Completed);
        assert_eq!(outcome.tool_calls, 0);
        let msgs = agent.messages();
        let result = msgs.iter().find_map(|m| match m {
            Message::ToolResult { result, .. } => Some(result),
            _ => None,
        });
        assert!(result.unwrap().content.contains("no bash today"));
    }

    #[tokio::test]
    async fn ask_verdict_goes_to_approval_hook() {
        // Approved ask executes; refused ask fails closed. Deny never
        // reaches the hook (covered by loop-detection test: the hook
        // would approve, the third identical call is still denied).
        for approve in [true, false] {
            let mut agent = test_agent(vec![tool_call_script(), text_script("ok")]);
            agent.guardrails.interactive = true;
            agent.guardrails.ask_tools = vec!["bash".to_string()];
            agent.hooks.approval = Some(Arc::new(move |_, _| Box::pin(async move { approve })));
            let outcome = agent.prompt("ls".to_string()).await.unwrap();
            assert_eq!(outcome.status, RunStatus::Completed);
            assert_eq!(outcome.tool_calls, if approve { 1 } else { 0 });
            let msgs = agent.messages();
            let result = msgs.iter().find_map(|m| match m {
                Message::ToolResult { result, .. } => Some(result),
                _ => None,
            });
            let result = result.unwrap();
            assert_eq!(result.is_error, !approve);
            if !approve {
                assert!(result.content.contains("requires a sandbox"));
            }
        }
        // No hook installed: ask fails closed (v0.1 behavior).
        let mut agent = test_agent(vec![tool_call_script(), text_script("ok")]);
        agent.guardrails.interactive = true;
        agent.guardrails.ask_tools = vec!["bash".to_string()];
        let outcome = agent.prompt("ls".to_string()).await.unwrap();
        assert_eq!(outcome.tool_calls, 0);
    }

    #[tokio::test]
    async fn steer_mid_run_injects_message() {
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let client = Arc::new(GatedClient::new(entered.clone(), release.clone()));
        let agent = test_agent_full(client, crate::guardrails::Budgets::default());
        let control = agent.control();
        let agent = Arc::new(tokio::sync::Mutex::new(agent));
        let running = agent.clone();
        let run = tokio::spawn(async move { running.lock().await.prompt("start".into()).await });
        // The first stream is parked at the gate: steer now, while the
        // run is in flight, through the shared control handle.
        entered.notified().await;
        control.steer(Message::user_text("steered in"));
        release.notify_waiters();
        let outcome = run.await.unwrap().unwrap();
        assert_eq!(outcome.status, RunStatus::Completed);
        assert_eq!(outcome.turns, 2, "steered message runs a second turn");
        let msgs = agent.lock().await.messages();
        assert!(
            msgs.iter()
                .any(|m| m.text().as_deref() == Some("steered in")),
            "steered message must reach the transcript"
        );
    }

    #[tokio::test]
    async fn cancel_mid_run_aborts() {
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let client = Arc::new(GatedClient::new(entered.clone(), release.clone()));
        let agent = test_agent_full(client, crate::guardrails::Budgets::default());
        let control = agent.control();
        let agent = Arc::new(tokio::sync::Mutex::new(agent));
        let running = agent.clone();
        let run = tokio::spawn(async move { running.lock().await.prompt("start".into()).await });
        entered.notified().await;
        control.abort();
        release.notify_waiters();
        let outcome = run.await.unwrap().unwrap();
        assert_eq!(outcome.status, RunStatus::Aborted);
        // Transcript is intact, so the CLI can save the session after
        // an abort instead of losing the run.
        let msgs = agent.lock().await.messages();
        assert!(
            msgs.iter().any(|m| m.text().as_deref() == Some("start")),
            "aborted run keeps its transcript"
        );
    }

    fn slow_call_script() -> Vec<LlmEvent> {
        vec![
            LlmEvent::ToolCallDelta {
                id: "c1".into(),
                name: Some("slow".into()),
                args_delta: "{}".into(),
            },
            LlmEvent::Done {
                usage: Usage::default(),
                stop_reason: StopReason::ToolUse,
            },
        ]
    }

    #[tokio::test]
    async fn tool_timeout_returns_error_quickly() {
        let mut agent = test_agent_full(
            Arc::new(ScriptedClient::new(vec![
                slow_call_script(),
                text_script("after slow"),
            ])),
            crate::guardrails::Budgets {
                tool_timeout: Duration::from_millis(100),
                ..Default::default()
            },
        );
        let start = std::time::Instant::now();
        let outcome = agent.prompt("go slow".to_string()).await.unwrap();
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "timed-out tool must return quickly, took {:?}",
            start.elapsed()
        );
        assert_eq!(outcome.status, RunStatus::Completed);
        let msgs = agent.messages();
        let result = msgs.iter().find_map(|m| match m {
            Message::ToolResult { result, .. } => Some(result),
            _ => None,
        });
        let result = result.unwrap();
        assert!(result.is_error);
        assert!(result.content.contains("timed out"), "{}", result.content);
    }

    #[tokio::test]
    async fn turn_timeout_bounds_tool_execution() {
        // Tool budget is generous (60 s) but the turn ends in 200 ms:
        // the slow tool must still error quickly, bounded by the turn
        // deadline rather than its own budget.
        let mut agent = test_agent_full(
            Arc::new(ScriptedClient::new(vec![
                slow_call_script(),
                text_script("after slow"),
            ])),
            crate::guardrails::Budgets {
                turn_timeout: Duration::from_millis(200),
                tool_timeout: Duration::from_secs(60),
                ..Default::default()
            },
        );
        let start = std::time::Instant::now();
        let outcome = agent.prompt("go slow".to_string()).await.unwrap();
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "turn deadline must cut the tool off, took {:?}",
            start.elapsed()
        );
        assert_eq!(outcome.status, RunStatus::Completed);
        let msgs = agent.messages();
        let result = msgs.iter().find_map(|m| match m {
            Message::ToolResult { result, .. } => Some(result),
            _ => None,
        });
        let result = result.unwrap();
        assert!(result.is_error);
        assert!(result.content.contains("timed out"), "{}", result.content);
    }

    #[tokio::test]
    async fn abort_mid_tool_call_cancels_quickly() {
        // The slow tool sleeps 30 s with a generous tool budget: an
        // abort mid-call must end the run promptly (Aborted), not wait
        // for the tool or its timeout.
        let agent = test_agent_full(
            Arc::new(ScriptedClient::new(vec![
                slow_call_script(),
                text_script("after slow"),
            ])),
            crate::guardrails::Budgets {
                tool_timeout: Duration::from_secs(60),
                ..Default::default()
            },
        );
        let control = agent.control();
        let agent = Arc::new(tokio::sync::Mutex::new(agent));
        let running = agent.clone();
        let start = std::time::Instant::now();
        let run = tokio::spawn(async move { running.lock().await.prompt("go slow".into()).await });
        // Let the tool call start, then abort (as Ctrl-C would).
        tokio::time::sleep(Duration::from_millis(200)).await;
        control.abort();
        let outcome = run.await.unwrap().unwrap();
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "aborted tool call must return quickly, took {:?}",
            start.elapsed()
        );
        assert_eq!(outcome.status, RunStatus::Aborted);
        let msgs = agent.lock().await.messages();
        let result = msgs.iter().find_map(|m| match m {
            Message::ToolResult { result, .. } => Some(result),
            _ => None,
        });
        let result = result.unwrap();
        assert!(result.is_error);
        assert!(result.content.contains("aborted"), "{}", result.content);
    }

    struct IdleThenStallClient;

    impl LlmClient for IdleThenStallClient {
        fn stream(
            &self,
            _req: LlmRequest,
        ) -> std::pin::Pin<Box<dyn futures::Stream<Item = LlmEvent> + Send + '_>> {
            Box::pin(
                futures::stream::once(futures::future::ready(LlmEvent::TextDelta {
                    text: "partial".to_string(),
                }))
                .chain(futures::stream::pending()),
            )
        }
    }

    #[tokio::test]
    async fn silent_stalled_stream_fails_with_idle_timeout_instead_of_hanging() {
        let mut agent = test_agent_full(
            Arc::new(IdleThenStallClient),
            crate::guardrails::Budgets {
                stream_idle_timeout: Duration::from_millis(60),
                turn_timeout: Duration::from_secs(30),
                ..Default::default()
            },
        );
        let start = std::time::Instant::now();
        let outcome = tokio::time::timeout(
            Duration::from_secs(3),
            agent.prompt("stall please".to_string()),
        )
        .await
        .expect("stalled stream must fail via idle timeout, not hang")
        .unwrap();
        assert!(
            matches!(outcome.status, RunStatus::Error(ref msg) if msg.contains("idle timeout")),
            "expected idle timeout error, got {:?}",
            outcome.status
        );
        assert!(start.elapsed() < Duration::from_secs(3));
    }

    struct PeriodicChunksClient;

    impl LlmClient for PeriodicChunksClient {
        fn stream(
            &self,
            _req: LlmRequest,
        ) -> std::pin::Pin<Box<dyn futures::Stream<Item = LlmEvent> + Send + '_>> {
            Box::pin(futures::stream::unfold(0u32, |state| async move {
                match state {
                    0..=4 => {
                        tokio::time::sleep(Duration::from_millis(25)).await;
                        Some((
                            LlmEvent::TextDelta {
                                text: "ok".to_string(),
                            },
                            state + 1,
                        ))
                    }
                    5 => Some((
                        LlmEvent::Done {
                            usage: Usage::default(),
                            stop_reason: StopReason::Stop,
                        },
                        6,
                    )),
                    _ => None,
                }
            }))
        }
    }

    #[tokio::test]
    async fn active_stream_resets_idle_timer_between_chunks() {
        let mut agent = test_agent_full(
            Arc::new(PeriodicChunksClient),
            crate::guardrails::Budgets {
                stream_idle_timeout: Duration::from_millis(150),
                turn_timeout: Duration::from_secs(5),
                ..Default::default()
            },
        );
        let outcome = agent.prompt("steady chunks".to_string()).await.unwrap();
        assert_eq!(outcome.status, RunStatus::Completed);
        assert_eq!(
            agent.messages().last().unwrap().text().unwrap(),
            "okokokokok"
        );
    }

    #[tokio::test]
    async fn turn_numbering_and_outcome_stats_reset_per_prompt() {
        let budgets = crate::guardrails::Budgets {
            max_turns: 2,
            ..Default::default()
        };
        let (tx, mut rx) = mpsc::channel(64);
        let mut tools = ToolRegistry::new();
        tools.register(Arc::new(FakeBash {
            output: "ok".to_string(),
        }));
        let ctx = ToolCtx::new("/tmp".into(), Arc::new(FakeOps));
        let client = Arc::new(ScriptedClient::new(vec![
            tool_call_script(),
            text_script("first answer"),
            tool_call_script(),
            text_script("second answer"),
        ]));
        let mut agent = Agent::new(
            client,
            Arc::new(tools),
            ctx,
            "mock-1".to_string(),
            vec![],
            Guardrails::new(budgets, false),
            Hooks::default(),
            Some(tx),
        );

        for expected_text in ["first answer", "second answer"] {
            let outcome = agent.prompt("go".to_string()).await.unwrap();
            assert_eq!(outcome.status, RunStatus::Completed);
            assert_eq!(outcome.turns, 2);
            assert_eq!(outcome.tool_calls, 1);
            assert_eq!(outcome.usage.input_tokens, 5);
            assert_eq!(
                agent.messages().last().unwrap().text().as_deref(),
                Some(expected_text)
            );
        }
        assert_eq!(agent.usage().input_tokens, 10);

        let mut turns_started = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let AgentEvent::TurnStart { turn } = event {
                turns_started.push(turn);
            }
        }
        assert_eq!(turns_started, vec![1, 2, 1, 2]);
    }

    #[tokio::test]
    async fn tool_call_budget_and_loop_window_reset_per_prompt() {
        let budgets = crate::guardrails::Budgets {
            max_turns: 10,
            max_tool_calls_per_session: 2,
            ..Default::default()
        };
        let mut tools = ToolRegistry::new();
        tools.register(Arc::new(FakeBash {
            output: "ok".to_string(),
        }));
        let ctx = ToolCtx::new("/tmp".into(), Arc::new(FakeOps));
        let client = Arc::new(ScriptedClient::new(vec![
            tool_call_script(),
            tool_call_script(),
            text_script("first done"),
            tool_call_script(),
            tool_call_script(),
            text_script("second done"),
        ]));
        let mut agent = Agent::new(
            client,
            Arc::new(tools),
            ctx,
            "mock-1".to_string(),
            vec![],
            Guardrails::new(budgets, false),
            Hooks::default(),
            None,
        );

        for _ in 0..2 {
            let outcome = agent.prompt("ls".to_string()).await.unwrap();
            assert_eq!(outcome.status, RunStatus::Completed);
            assert_eq!(outcome.tool_calls, 2);
            let errors = agent
                .messages()
                .iter()
                .filter_map(|m| match m {
                    Message::ToolResult { result, .. } => Some(result.is_error),
                    _ => None,
                })
                .filter(|is_error| *is_error)
                .count();
            assert_eq!(errors, 0, "tool calls must not be denied or loop-blocked");
        }
    }

    struct OptionalTool {
        executions: Arc<std::sync::atomic::AtomicUsize>,
    }

    #[derive(serde::Deserialize, schemars::JsonSchema)]
    struct OptionalToolArgs {
        #[allow(dead_code)]
        opt: Option<String>,
    }

    impl Tool for OptionalTool {
        fn name(&self) -> &str {
            "opt_tool"
        }

        fn description(&self) -> &str {
            "Tool with only optional arguments."
        }

        fn parameters(&self) -> schemars::Schema {
            schemars::schema_for!(OptionalToolArgs)
        }

        fn execute<'a>(
            &'a self,
            _ctx: &'a ToolCtx,
            _args: serde_json::Value,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ToolResult> + Send + 'a>> {
            self.executions.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move { ToolResult::ok("executed with defaults") })
        }
    }

    fn broken_tool_call_script(id: &str, name: &str, args: &str) -> Vec<LlmEvent> {
        vec![
            LlmEvent::ToolCallDelta {
                id: id.into(),
                name: Some(name.into()),
                args_delta: args.into(),
            },
            LlmEvent::Done {
                usage: Usage::default(),
                stop_reason: StopReason::ToolUse,
            },
        ]
    }

    #[tokio::test]
    async fn malformed_tool_json_never_executes_even_all_optional_tool() {
        let executions = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut tools = ToolRegistry::new();
        tools.register(Arc::new(OptionalTool {
            executions: executions.clone(),
        }));
        let ctx = ToolCtx::new("/tmp".into(), Arc::new(FakeOps));
        let client = Arc::new(ScriptedClient::new(vec![
            broken_tool_call_script("c1", "opt_tool", "{\"opt\":\"unterminated"),
            text_script("retrying with valid JSON"),
        ]));
        let mut agent = Agent::new(
            client,
            Arc::new(tools),
            ctx,
            "mock-1".to_string(),
            vec![],
            Guardrails::new(crate::guardrails::Budgets::default(), false),
            Hooks::default(),
            None,
        );

        let outcome = agent.prompt("go".to_string()).await.unwrap();
        assert_eq!(outcome.status, RunStatus::Completed);
        assert_eq!(outcome.tool_calls, 0);
        assert_eq!(executions.load(Ordering::SeqCst), 0);
        let result = agent
            .messages()
            .iter()
            .find_map(|m| match m {
                Message::ToolResult { result, .. } => Some(result.clone()),
                _ => None,
            })
            .expect("tool result message appended");
        assert!(result.is_error);
        assert!(result.content.contains("not valid JSON"), "{}", result.content);
        assert!(!result.content.contains("missing required argument"));
    }

    #[tokio::test]
    async fn mixed_valid_and_malformed_calls_run_only_valid_in_source_order() {
        let first_turn = vec![
            LlmEvent::ToolCallDelta {
                id: "c1".into(),
                name: Some("bash".into()),
                args_delta: "{\"command\":\"ls\"}".into(),
            },
            LlmEvent::ToolCallDelta {
                id: "c2".into(),
                name: Some("bash".into()),
                args_delta: "{\"command\":\"echo 中文".into(),
            },
            LlmEvent::Done {
                usage: Usage::default(),
                stop_reason: StopReason::ToolUse,
            },
        ];
        let mut agent = test_agent(vec![first_turn, text_script("done")]);
        let outcome = agent.prompt("go".to_string()).await.unwrap();
        assert_eq!(outcome.status, RunStatus::Completed);
        assert_eq!(outcome.tool_calls, 1);

        let msgs = agent.messages();
        let results: Vec<_> = msgs
            .iter()
            .filter_map(|m| match m {
                Message::ToolResult {
                    call_id,
                    result,
                } => Some((call_id.as_str(), result)),
                _ => None,
            })
            .collect();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0, "c1");
        assert!(!results[0].1.is_error);
        assert_eq!(results[0].1.content, "a.txt\nb.txt");
        assert_eq!(results[1].0, "c2");
        assert!(results[1].1.is_error);
        assert!(results[1].1.content.contains("not valid JSON"));
    }
}
