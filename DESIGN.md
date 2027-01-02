# Peregrine — design (v0.1)

Fast, efficient, responsive agent framework. Rust. MIT OR Apache-2.0.
Repo: `peregrine-agent`. Crate `peregrine`, binary `peregrine`.
References: Pi (`earendil-works/pi` v1.6.1, MIT) and Orca
(`stablyai/orca` v1.4.214, MIT; `orca-ae/orca-agent-engine` v0.5.0, Apache-2.0).
Study notes: Pi <https://github.com/earendil-works/pi>, Orca
<https://github.com/stablyai/orca>, orca-agent-engine
<https://github.com/orca-ae/orca-agent-engine>.

## Goals

- Minimal core, streaming-first: tokens flow to the user as they arrive; the loop
  never buffers a whole response before acting.
- Fast: single static binary, lazy provider loading, zero CPU when idle (no polling),
  bounded everything (truncation, 1 MB caps, 16 ms render floor).
- Responsive: the loop never awaits the renderer; events go over a bounded channel
  and the UI drains at its own pace.
- Composable: the loop depends only on two traits (`LlmClient`, `Tool`).
  Providers, tools, UI, sandbox are all downstream.

## Non-goals (v0.1)

Sub-agents, plan mode, MCP, multi-agent fleet, auto-merge, web dashboard.
Phase 2 (built in v0.2): Kiri-style fast sandbox for tool execution — see
"Phase 2: sandbox extension (as built)" below.

## Layering (borrowed from Pi)

```
peregrine (CLI: interactive / --print / --json)
  └─ peregrine-tools  (built-in tools, definition-first, Ops trait)
  └─ peregrine-llm    (provider abstraction: OpenAI-compatible, Anthropic, mock)
  └─ peregrine-core   (loop, transcript, tools trait, guardrails, sessions)
       depends on NOTHING provider- or tool-specific
```

Core never imports a provider or a tool implementation. It only knows
`LlmClient` (streams assistant events) and `Tool` (executes).

## Core types

```rust
// Transcript: system prompt + tool declarations live IN the transcript as
// replayable state (sections + tools_added/removed), not as call parameters.
// Resume, fork, compaction, model switching all fall out of one mechanism.
enum Message {
    System { sections: Vec<SystemSection> },   // named, diffed per turn
    User { content: Vec<UserContent> },
    Assistant { content: Vec<AssistantContent> },
    ToolResult { call_id: String, result: ToolResult },
}
enum AssistantContent { Text(String), Thinking(String), ToolCall { id: String, name: String, args: serde_json::Value } }

// Failure-as-data: errors are values in the stream, never panics. The loop is total.
enum LlmEvent { TextDelta(String), ThinkingDelta(String), ToolCallDelta { id: String, name: Option<String>, args_delta: String }, Done { usage: Usage, stop_reason: StopReason }, Error(String) }
enum StopReason { Stop, Length, ToolUse, Error, Aborted }

trait LlmClient: Send + Sync {
    fn stream(&self, req: LlmRequest) -> impl futures::Stream<Item = LlmEvent> + Send;
    // one call the loop uses; providers normalize wire differences here
}

trait Tool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    fn parameters(&self) -> schemars::Schema;   // serde + schemars: one definition, types + JSON Schema
    fn execute(&self, ctx: &ToolCtx, args: serde_json::Value) -> impl Future<Output = ToolResult> + Send;
}
struct ToolResult { content: String, is_error: bool }

// Ops: the sandbox seam. Tools depend on Ops, never on fs/spawn directly.
// LocalOps runs on the host (v0.1 default). SandboxOps implements Ops over a
// Kiri-style clone3 supervisor, bwrap, or Docker (v0.2, --sandbox).
trait Ops: Send + Sync {
    async fn read_file(&self, path: &Path, offset: Option<usize>, limit: Option<usize>) -> io::Result<String>;
    async fn write_file(&self, path: &Path, content: &str) -> io::Result<()>;
    async fn edit_file(&self, path: &Path, edits: &[(String, String)]) -> io::Result<String>; // unified diff out
    async fn run_command(&self, cmd: &str, timeout: Option<Duration>) -> impl Stream<Item = CmdChunk> + Send;
}
```

## Agent loop (adapted from Pi `runLoop`)

```
loop:
  pending = drain steering queue            # typed while the agent works: enqueue, don't block
  while has_tool_calls or pending:
    pending += prepare_next_turn()          # hooks may swap context/model
    append pending (+ tool-loadout delta as system message)
    msg = stream_assistant_response()       # LlmClient::stream, events forwarded to the event channel
    if msg.stop_reason in {error, aborted}: emit turn_end, agent_end; return
    if msg has tool_calls:
      if stop_reason == length: fail ALL calls   # args may be truncated; never execute them
      else: execute_tool_calls(msg)              # prepare sequentially, execute concurrently,
                                                 # results emitted in the assistant's source order
      append tool-result messages
    finish_turn() -> end | continue
    pending = drain steering queue
  follow_ups = drain follow-up queue
  if follow_ups: pending = follow_ups; continue
  break
emit agent_end
```

- `Agent` owns state (`model`, `tools`, `messages`, `is_streaming`) + two queues
  (steer: injected after the current turn; follow-up: run only when the agent
  would stop). One `CancellationToken` per run. `prompt()` errors if a run is
  active; use `steer()` / `follow_up()` instead.
- Hooks (all total, must not fail the loop): `before_tool_call` (may block with
  a reason — the ONLY permission gate), `after_tool_call` (result override),
  `finish_turn`, `prepare_request`, `prepare_next_turn`, `transform_context`.
- Unknown tool / validation error / thrown error all become `is_error: true`
  results. The loop never crashes on a tool.
- Nested tool calls re-enter the same pipeline (permission hooks apply) and are
  recorded only as a bounded list on the parent result, never in the transcript.
- Per-file mutation queue: a mutex keyed by canonical path serializes mutations
  to the same file while different files mutate in parallel.
- Events (`agent_start/end`, `turn_start/end`, `message_start/update/end`,
  `tool_execution_start/update/end`) are sent over a bounded `tokio::mpsc`
  channel. Streaming deltas are dropped when the reader lags; structural
  events are delivered (an eighth of the channel is reserved for them, and
  the loop waits at most 5 s for a stuck reader).

## Providers (borrowed from Pi, without the sprawl)

- One `Api` trait; providers are data (base URL + auth scheme + wire format),
  not code. v0.1 ships 3: `openai-compatible` (OpenAI, Ollama, any compatible
  endpoint), `anthropic` (Messages API), `mock` (deterministic, LLM-free —
  build the mock FIRST; it makes every test fast and free).
- Auth resolution: explicit override → stored credential → env. Stored
  credentials are file-backed (`~/.config/peregrine/auth.json`, mode `0600`).
  Credentials never enter tool execution; the sandbox phase keeps that invariant.
- Usage comes from the provider response; context accounting tracks it strictly.
  No char-count token estimates (Pi's most common failure class). Compaction is
  v0.2 with a real local tokenizer.

## Tools (v0.1: Pi's 4)

`read {path, offset?, limit?}` (streams in chunks, line/byte caps),
`write {path, content}` (creates parent dirs, whole-file overwrite),
`edit {path, edits: [{old_text, new_text}]}` (shared `apply_edits` across
`LocalOps`/`SandboxOps`: non-empty `old_text` matched against the original
file, unique and non-overlapping; 1 MB cap on input and result; returns a
compact multi-hunk unified diff),
`bash {command, timeout?}` (stdout+stderr merged, streamed, truncated with full
output spilled to a temp file; timeout/abort kills the process tree).
Tools are definition-first: the registry holds definitions (schema + prompt
snippet + renderers); the core adapts them.
Path confinement: `read`, `write`, and `edit` resolve all paths under the
working directory (symlink-aware via canonicalization). `bash` is not
path-confined under the default (`--sandbox local`) — it runs with the
user's shell privileges and is gated behind the approval hook. Under
`--sandbox kiri-style` (or `bwrap`/`docker`), `bash` is confined to the
working directory too: it runs in its own mount+pid+net+ipc namespace with
the cwd bind-mounted at `/work` (see "Phase 2: sandbox extension" below).

## Guardrails (borrowed from Orca engine, enforced outside the agent)

Pure evaluator, monotonic verdict lattice `allow < ask < deny` — a rule can only
tighten, never loosen. Every phase must have a concrete enforcement hook.
Budgets (fail closed, counters and loop-detection window reset per run):
`max_turns`, `max_tool_calls_per_session`
(default 100), turn timeout (default 600 s), stream idle timeout between
provider events (default 120 s; `0` disables), loop detection (identical
tool+args ≥ 3 in a window of 10 with nothing new tried in between → deny),
cost/token budget hooks
(unpriced model is never priced at $0 — unknown cost asks, never passes).
`ask` in non-interactive mode is a deny. Permission policy hook
(`before_tool_call` → allow/deny/ask) exists from day one — no
"trust the terminal user" default for unattended use.

## Sessions (borrowed from Pi + Orca)

Append-only JSONL event log, one file per session
(`<timestamp>_<session_id>.jsonl`), header line `{type: "session", version, id, cwd}`.
The event log is the spine: session state, UI projections, and recovery all
derive from replay. Resume = reload + replay. Fork/branch = new file sharing a
prefix. SSE-style streaming with cursor resume (`Last-Event-ID` semantics) for
the future server mode.

## CLI modes (borrowed from Pi)

- Interactive: the terminal UI (see below); `--repl` for plain lines.
- `--print`: run once, print final text, exit.
- `--json`: NDJSON events on stdout (machine-readable, RPC-friendly).
- `--provider`, `--model`, `--session` (resume), `--cwd`.
- `--task-workspace` (one-shot or web with a sandbox): copy the input project
  into a new writable directory and expose its path to the caller.

## Task-scoped subagent workspace

Peregrine can be invoked as a one-shot subagent by a main agent. In this mode,
one process invocation handles one task, which may contain multiple model turns
and tool calls, then returns and exits. Peregrine does not implement the main
agent's planning or result-adoption policy.

`--task-workspace` is an opt-in mode requiring a real sandbox backend. It
creates a fresh copy of the input project for the invocation and points all
tools at that copy. The source project is not writable through the task's
`/work` mount. The generated workspace is retained after completion; its path
is printed to stderr so the caller can inspect, adopt, retain, or remove it.
Symlinks are copied as symlinks, never followed during preparation; special
files fail workspace preparation. Workspace preparation is measured separately
from sandbox-ready latency because copying large projects may dominate the
startup path.

In web mode, a copied workspace is created when a real sandbox backend is
active and is shared by runs handled by that web-server process. The web server
does not yet create a distinct project copy per POST `/api/run`; that stricter
task-by-task lifecycle remains future work.

This mode is distinct from the existing tool-call sandbox mode, which mounts
the configured `cwd` read-write. The existing behavior is unchanged unless
`--task-workspace` is selected (or web mode starts with a real sandbox). Network
and credential configuration are not added by this option; the current
backend's existing network and environment behavior continues to apply.

## Phase 2: sandbox extension (as built, v0.2)

`SandboxOps` (`crates/peregrine-sandbox`) implements `Ops` over a sandbox
backend, selected by `--sandbox <local|kiri-style|bwrap|docker|off>`
(default `local` = v0.1 host behavior, unchanged). No core or tool changes;
credentials never enter the sandbox (opaque short-lived tokens only, resolved
server-side at egress). Guardrails stay outside the agent. Sandbox failures
fail CLOSED (error result, never silent host execution) unless the user
explicitly selected `local`.

### Backend chosen: kiri-style (direct `clone3` supervisor)

Borrowed from Kiri's design (not its code): a single long-lived supervisor —
the peregrine process itself — spawns each tool call directly with `clone3`
(`CLONE_NEWNS | CLONE_NEWPID | CLONE_NEWNET | CLONE_NEWIPC | CLONE_NEWUTS`,
plus `CLONE_NEWUSER` when unprivileged), one call per set of fresh namespaces.
No dockerd, containerd, shim, or runc in the path, and no per-call CLI spawn.
`bwrap` is the fallback backend; `docker run --rm` is the escape hatch for
hosts that already run Docker (it fails closed when docker is absent, and
was not verified live here — docker is absent on this machine).

Per tool call, the child gets: overlayfs over a pre-unpacked minimal rootfs
(static tree + `/etc/passwd`, `group`, `hosts`, `resolv.conf` — root only,
no nameservers); host `/usr` bind-mounted read-only; the working directory
bind-mounted read-write at `/work`; tmpfs `/tmp` (64 MiB); host `/sys`
bind-mounted read-only; `/dev` as a tmpfs with the standard nodes
bind-mounted; hostname `peregrine`; then `pivot_root` into the overlay.
Limits: cgroup v2 where the controllers exist, else `RLIMIT_AS` 512 MiB,
`RLIMIT_NPROC` 256, `RLIMIT_CPU` = the call timeout. Seccomp deny-list
(mount, module loading, ptrace, keyrings, io_uring, BPF, …) plus a
Docker-default capability drop and `no_new_privs`. Network is OFF by
default: a fresh, empty network namespace with loopback down and no veth
pair — veth create+delete is the dominant cost in Kiri's own primitive
table, so it is never paid for a short tool call. File operations go through
the sandbox too (`head -c` for read, `mkdir -p` + `cat` on stdin for write).
A warm pool (default 2) parks pre-built sandboxes; a checkout sends the
command on a control pipe and execs. A reused sandbox is reset with a fresh
overlay upper layer and fresh namespaces — never reused dirty.

### Measured (release, this machine, `echo hi`, 50 iterations)

| backend | first-chunk median | first-chunk p95 | total median | total p95 |
|---|---|---|---|---|
| local (baseline) | 0.89 ms | 1.30 ms | 1.03 ms | 1.64 ms |
| kiri-style cold | 3.14 ms | 3.78 ms | 3.41 ms | 4.14 ms |
| kiri-style warm (pool 4) | 1.43 ms | 3.03 ms | 1.82 ms | 5.52 ms |
| bwrap | 6.51 ms | 8.57 ms | 6.90 ms | 8.97 ms |
| docker | absent | — | — | — |

Targets met: cold ≤ 50 ms median, warm ≤ 10 ms median. (Kiri's "22 ms" is
a Mac CLI number, mostly CLI startup; it is not a target here.) Bench:
`cargo run -p peregrine-sandbox --example bench --release`. Demo:
`cargo run -p peregrine-sandbox --example demo --release`.

### Confinement, verified (15 integration tests, `cargo test -p peregrine-sandbox`)

`/etc/passwd` shows only the static root entry (host users do not leak);
host root is not visible (`ls /` has no `home`); `/usr` and `/sys` are
read-only; `mount` is denied by seccomp (EPERM); no routes and no `eth0`
in the sandbox; hostname is `peregrine`; `RLIMIT_AS` 512 MiB and
`RLIMIT_NPROC` 256 are in force; a 1 s timeout kills a `sleep 30` promptly;
file read/write/edit round-trip through the sandbox and land on the host;
paths outside the cwd are refused.

### Honest limits

This is a **shared-kernel namespace sandbox, NOT a gVisor-style user-space
kernel or a microVM**. It confines a tool call to its working directory and
denies host access; it is not a sandbox for untrusted or hostile code — an
escape lands on the host kernel. On this machine cgroup v2 is mounted but
exposes no controllers, so limits fall back to rlimits (reported by
`SandboxOps::info`, never silently degraded). `/proc` mounts fail with
EPERM inside a user namespace on this VM's kernel, so `/proc` is an empty
directory there (as root it mounts fine). The unprivileged (non-root) path
is implemented but was NOT verified live here (the VM would not let an
unprivileged user write its own uid_map). bwrap on this VM needs
`--unshare-user` even as root (the kernel denies loopback `RTM_NEWADDR` in
a net namespace owned by the initial user namespace, EPERM — which bwrap
misreports as ECHILD) and the usrmerge symlinks (its new root is an empty
tmpfs, so `/lib64/ld-linux` and `/bin/sh` do not resolve without them).

## Web console (as built, v0.2)

`peregrine web` (`crates/peregrine-web`) is the dsh-web-style local
workbench: session sidebar + replay, live SSE timeline (streaming text,
tool cards with args/output/duration/sandbox badge), token usage,
steer/interrupt. Design philosophy is the
project's: fast, simple, extreme-minimal.

- **Zero new dependencies.** Hand-rolled HTTP/1.1 on tokio (already the
  workspace runtime); one embedded HTML file (`include_str!`), vanilla
  JS, no build step, no CDN, works offline. SSE push, never polling.
  This lightness vs a plugin tree is deliberate.
- **Loopback only, by construction** — binds 127.0.0.1, no option to
  widen. One-time token from `/dev/urandom`, printed once in the URL,
  exchanged for an `HttpOnly; SameSite=Strict` cookie; constant-time
  comparison; every route 401 unauthenticated. POSTs also require a
  custom header (CSRF: cross-origin pages cannot set it without a
  preflight that is never answered).
- **XSS**: all agent/tool/model output is untrusted. The page builds
  DOM only via `createElement`/`textContent` (no `innerHTML`, no
  inline handlers) under a strict CSP with a per-response nonce.
- **Ask policy — no human approval, ever.** The sandbox IS the
  authorization boundary; asking a human to approve tool calls is
  redundant friction. Core gained the minimum to make `ask` real:
  `Guardrails.ask_tools` (tool names that always ask; default empty,
  web defaults to bash/write/edit) and an async `Hooks.approval`
  policy callback. Web mode auto-resolves: **allow** when a real
  sandbox backend is active (kiri-style/bwrap/docker — web mode
  therefore defaults `--sandbox` to kiri-style), **deny** when
  sandbox is local/off (no hook installed, core fails closed).
  `Deny` verdicts always block and never reach the policy hook;
  `before_tool_call` still applies after an auto-allow.
- **Events**: `ToolExecutionStart` now carries `args`,
  `ToolExecutionEnd` carries `duration_ms` + truncated
  `result_preview` (`#[serde(default)]`, old session logs replay).
  Replay payloads are capped (newest 500 messages/events + totals).
- One active run at a time: a second `POST /api/run` is 409, never
  silently queued (steer or interrupt the active run instead).
  Session ids are charset-validated + canonicalize/prefix-checked.
  Header/body caps (64 KiB / 1 MiB); malformed input is 400/413,
  never a panic. The token is never written to session logs.
- Mock provider drives the whole UI with no network/key:
  `peregrine web --provider mock`.

## Terminal UI (as built)

`crates/peregrine-tui`, behind the default cargo feature `tui`.

- **Three independent parts.** The agent task only try-sends its output; an
  event task folds events into `App` at full speed; the draw loop paints the
  latest state at most every 16 ms, and sleeps when nothing changes (0 CPU
  when idle). A terminal that needs 50 ms per write does not slow the agent.
- **Own renderer, Ratatui's idea.** Each frame is painted into a grid of
  cells (`canvas`), and only cells that differ from the last frame are sent
  (`term`), inside a synchronized update. This costs 11 crates (crossterm,
  unicode-width) where Ratatui would add 46.
- **Untrusted text.** Model and tool output passes `text::sanitize` when a
  `Line` is made, so it cannot carry escape sequences.
- **Layout is incremental.** Each conversation block caches its wrapped rows;
  a streaming message wraps only its new lines.
- **Approvals cannot be answered by accident.** A prompt takes keys only
  after 800 ms without typing, shows the whole call (scrolling if needed,
  and saying how much is out of view), and an abort refuses it.
- **Folder trust** and the theme live in `~/.config/peregrine/tui.json`.
  Trust covers subfolders. `--print`, `--json`, `--repl` and `web` do not ask.
- Measure the overhead with
  `cargo run -p peregrine-tui --example overhead --release`.

## Perf targets (gated, not hoped for)

- Binary startup < 50 ms; first token passthrough (no buffering before the
  first stream event); zero CPU when idle.
- CI bench: streaming throughput (events/s), turn latency with the mock
  provider, memory slope per session, stalls > 100 ms = FAIL.

## v0.1 deviations (as built, 2026-11-26)

- `Tool::execute` / `LlmClient::stream` / `Ops` methods return
  `Pin<Box<dyn Future/Stream>>`, not `impl Future/Stream` in trait position:
  RPITIT traits are not dyn-compatible and the loop needs `Box<dyn Tool>` /
  `Arc<dyn LlmClient>`. Semantics identical.
- Session log lines are adjacently tagged (`{"type":"session","data":{...}}`)
  rather than flat: `AgentEvent` is itself internally tagged.
- Nested tool calls not implemented (no v0.1 tool needs them; `ToolCtx` can gain
  them without core changes). JSON Schema validation is light only (object +
  required fields); full validation needs a validator crate.
- `ask` verdict denied in all modes in v0.1; fixed in v0.2 by the web
  console's ask policy (below). CLI modes still fail closed on ask.
- No cost budgets in v0.1 (no pricing source; nothing is priced at $0 because
  there is no cost accounting at all). No `--fork` CLI flag yet (format
  supports it). Stored-credential write path not implemented (read only).
- No 16 ms render coalescing in the v0.1 REPL (deltas print as they arrive;
  coalescing is v0.2 ratatui work). No CI bench harness yet.
- Known v0.1 gaps, fixed in v0.1.1: steering/interrupt is now wired in the
  CLI (Ctrl-C aborts the run, mid-run input steers via `AgentControl`);
  `bash` streams chunks live as `ToolExecutionUpdate` events instead of
  buffering to the end; a per-tool timeout (default 120 s) bounds every
  tool call, and the turn timeout now bounds the whole turn (model stream
  plus tools) instead of only the stream.
- Anthropic provider verified by unit tests only; OpenAI-compatible verified
  against a local fake SSE endpoint only (no live key used).

## v0.1 acceptance

- `cargo test --workspace` green; `cargo clippy -- -D warnings` clean.
- `peregrine --print --provider mock "list the files"` runs a full turn with a
  tool call against the mock provider, no network.
- `peregrine --print --provider openai-compatible` works against a local
  OpenAI-compatible endpoint (env `OPENAI_API_KEY` / `OPENAI_BASE_URL`).
- README with quickstart, architecture diagram (text), extension + sandbox
  roadmap; `LICENSE-MIT`, `LICENSE-APACHE`; example session + example custom tool.
