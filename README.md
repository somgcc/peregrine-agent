# Peregrine

A fast, efficient, responsive agent framework. Rust. MIT OR Apache-2.0.

Peregrine is a minimal agent core with a streaming-first loop: tokens flow to
the user as they arrive, the loop never buffers a whole response before
acting, and the loop never waits on the renderer. Providers, tools, UI, and
the sandbox are all downstream of two traits — `LlmClient` and `Tool`.

It is built by studying two excellent references and taking the best of each:

- **Pi** (`earendil-works/pi`, MIT) — radical minimalism: a tiny core, four
  tools, a system prompt under 1,000 tokens, definition-first tools, JSONL
  sessions, and a loop that depends only on a stream function and a tool.
- **Orca** (`stablyai/orca`, MIT; `orca-ae/orca-agent-engine`, Apache-2.0) —
  the event log as the spine of the system, guardrails enforced *outside* the
  agent (monotonic `allow < ask < deny`, fail-closed budgets), credential-free
  execution snapshots, and a `mock` harness that validates the whole plumbing
  with no model and no cost.

See [`DESIGN.md`](DESIGN.md) for the full design.

## Install

Prebuilt single-file binaries for Linux, macOS (arm64 + x86_64), and Windows
are on the [Releases](https://github.com/somgcc/peregrine-agent/releases)
page — download one file and run it (on Linux/macOS: `chmod +x` first). The
sandbox backends are Linux-only; on macOS and Windows the agent runs with
local tool execution (`--sandbox local`).

To type `peregrine` in any folder, put the file on your `PATH`, or install
from source, which does that for you:

```sh
cargo install --git https://github.com/somgcc/peregrine-agent peregrine
```

## Quickstart

```sh
cargo build --release
./target/release/peregrine --print --provider mock "list the files"
```

The mock provider needs no key and no network — it runs a full turn with a
real tool call (`bash ls -la`) and answers from the result.

```sh
# Terminal UI for the current folder (after installing: just `peregrine`)
./target/release/peregrine

# NDJSON events on stdout (machine-readable, RPC-friendly)
./target/release/peregrine --json --provider mock "list the files"

# A real model via any OpenAI-compatible endpoint (Ollama works too)
OPENAI_API_KEY=sk-... OPENAI_BASE_URL=https://api.openai.com/v1 \
  ./target/release/peregrine --print --provider openai-compatible "fix the failing test"

# Anthropic
ANTHROPIC_API_KEY=sk-ant-... \
  ./target/release/peregrine --print --provider anthropic "review this diff"

# Web console (local-only, token auth; mock demo needs no key)
./target/release/peregrine web --provider mock

# Resume a session
./target/release/peregrine --print --provider mock --session <id> "and now edit it"
```

## Architecture

```
peregrine (CLI: terminal UI / --repl / --print / --json / web)
  └─ peregrine-tui    (terminal UI, optional: cargo feature `tui`)
  └─ peregrine-web    (local web console: token auth, SSE, approvals)
  └─ peregrine-tools  (built-in tools, definition-first, Ops trait)
  └─ peregrine-llm    (provider abstraction: OpenAI-compatible, Anthropic, mock)
  └─ peregrine-core   (loop, transcript, tools trait, guardrails, sessions)
       depends on NOTHING provider- or tool-specific
```

Core never imports a provider or a tool implementation. It only knows
`LlmClient` (streams assistant events) and `Tool` (executes).

### The loop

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

Key properties, all tested:

- **Failure-as-data.** Unknown tools, validation errors, provider errors,
  and tool errors all become `is_error` results or `Error` events. The loop
  never crashes on a tool.
- **Parallel tool batches.** Sequential prepare (validation, guardrail,
  permission hook — each exactly once), concurrent execute, source-ordered
  results. Per-file mutation mutex serializes same-file edits while
  different files mutate in parallel.
- **Guardrails outside the agent.** Monotonic verdict lattice
  `allow < ask < deny`; budgets fail closed and reset per run (`max_turns`, `max_tool_calls_per_session`
  default 100, turn timeout default 600 s, stream idle timeout default 120 s
  between provider events, loop detection: identical
  tool+args ≥ 3 in a window of 10, with nothing new tried in between → deny). `ask` in non-interactive mode is
  a deny. The `before_tool_call` hook is the only permission gate, and it
  exists from day one — there is no "trust the terminal user" default for
  unattended use.
- **Events over a bounded channel.** Streaming text is dropped (and
  counted) when a reader lags, so rendering never slows the loop. Start and
  end events are delivered: they have reserved room, and the loop waits up
  to 5 s for a reader that is stuck.
- **Sessions are an append-only JSONL event log** (one file per session,
  `<timestamp>_<session_id>.jsonl`, header line first). Resume is reload +
  replay; the system prompt and tool loadout live in the transcript as
  replayable state. See [`examples/session_transcript.jsonl`](examples/session_transcript.jsonl)
  for a real one.

### Tools (v0.1: Pi's four)

| Tool | Parameters | Notes |
|---|---|---|
| `read` | `{path, offset?, limit?}` | Line-based offset/limit; 2000 lines by default, with a note where to continue; 1 MB cap |
| `write` | `{path, content}` | Creates parent dirs, whole-file overwrite |
| `edit` | `{path, edits: [{old_text, new_text}]}` | Non-empty `old_text` matched against the original file; must be unique and non-overlapping; shared logic across `LocalOps`/`SandboxOps`; returns a compact multi-hunk unified diff; 1 MB cap enforced on input and result |
| `bash` | `{command, timeout?}` | stdout+stderr merged, streamed; timeout kills the process group; output over 100 KB spills to a temp file |

Tools are definition-first: one struct derives `serde` + `schemars`, so the
JSON Schema the model sees and the types the tool parses can never drift.
All paths resolve under the working directory (symlink-aware via
canonicalization). See [`examples/custom_tool.rs`](examples/custom_tool.rs)
for a from-scratch custom tool (`word_count`).

### Sandbox

```sh
peregrine --sandbox kiri-style --print --provider mock "list the files"
```

`--sandbox` selects how tools execute: `local` (default — v0.1 host
behavior), `kiri-style` (a direct-`clone3` supervisor: each tool call in its
own mount+pid+net+ipc namespace, overlayfs over a minimal rootfs, network
off, seccomp + capability drop), `bwrap`, or `docker` (`docker run --rm`,
fails closed when docker is absent). Under a sandbox, `bash` is confined to
the working directory — the v0.1 gap where `bash` ran with the user's shell
privileges is closed. Sandbox failures fail closed (error result, never a
silent host run). Shared kernel: this is namespace confinement, not a
gVisor/microVM sandbox for hostile code. Bench and demo:
`cargo run -p peregrine-sandbox --example bench --release`,
`cargo run -p peregrine-sandbox --example demo --release`.

For one-shot delegated work, add `--task-workspace`:

```sh
peregrine --sandbox kiri-style --task-workspace --print --provider mock "update the project"
```

This copies the input project into a fresh writable workspace before the agent
starts. The sandbox mounts that copy, not the source project; the source remains
unchanged. The workspace path is printed to stderr and retained after exit so
the caller can inspect or adopt the result. The option requires a real sandbox
backend and `--print` or `--json`; web mode also uses a copied workspace for
the lifetime of that server. Symlinks are copied without following them, and
special files cause workspace preparation to fail closed. Workspace preparation
time is separate from sandbox startup and can dominate for large projects.

### Providers

One `LlmClient` trait; providers are data (base URL + auth scheme + wire
format), not code. Auth resolution: explicit override → stored credential
(`~/.config/peregrine/auth.json`, mode `0600`) → env (`OPENAI_API_KEY`,
`ANTHROPIC_API_KEY`, `OPENAI_BASE_URL`). Usage comes from the provider
response; there are no char-count token estimates.

Rate limits and other passing failures (429, 5xx, dropped connections) are
retried up to five times with backoff, honoring `Retry-After`. Anthropic
requests mark the system prompt, the tools and the latest messages as
prompt-cache points; `usage.cache_read_tokens` says what that saved.

### Terminal UI

`peregrine` in a terminal opens it. The first time in a folder it asks
whether you trust that folder; the agent does not start before you say yes.

- **Panels:** the conversation, plus session limits, tool activity, changed
  files and token usage. Windows under 92 columns show the conversation only.
- **Approval:** without a sandbox, `bash`, `write` and `edit` show the exact
  command or diff and wait for you: once, always for this tool, or refuse.
  Under a sandbox they run without asking, as in the web console.
- **Steering:** type while the agent works to redirect it; Esc stops it and
  every process it started.
- **Provider:** the first one with a key, Anthropic before OpenAI-compatible;
  without a key it runs a canned demo. `PEREGRINE_PROVIDER` and
  `PEREGRINE_MODEL` set your defaults.

F1 lists the keys, `/` the commands, Ctrl+T switches between three color
themes. The wheel scrolls; hold Shift (or press F2) to select text. Prefer
plain lines? `peregrine --repl`. To build without the UI and its
dependencies: `cargo build -p peregrine --no-default-features`.

### Web console

`peregrine web` serves a local workbench (dsh-web-style, kept
extreme-minimal): session sidebar with replay, live SSE timeline
(streaming text, tool cards with args/output/duration/sandbox badge),
token usage, and steer/interrupt. There is no approval panel: the
sandbox IS the authorization boundary (see below). Zero new dependencies — hand-rolled HTTP/1.1 on
tokio, one embedded HTML file, vanilla JS, no build step, no CDN.

Security: binds **127.0.0.1 only** (no option to widen); a one-time
token printed in the startup URL is exchanged for an
`HttpOnly; SameSite=Strict` cookie; every API/SSE route is 401
unauthenticated; POSTs require a custom header (CSRF); strict CSP
with a per-response nonce and `textContent`-only rendering (all
model/tool output is untrusted). Guardrail `ask` is auto-resolved,
never human-approved: mutating tools ask by default in web mode
(`--ask-tools bash,write,edit`; `--ask-tools ""` disables), ask
**auto-allows under a real sandbox backend** (web mode defaults
`--sandbox` to kiri-style) and **auto-denies without one**
(local/off, fail-closed); `deny` verdicts always block. `--port`,
`--no-open` and the usual `--provider/--model/--session/--cwd/
--sandbox` flags apply, so a web run is configured exactly like a
CLI run.

## Extension roadmap

- **Phase 2: sandbox — BUILT in v0.2 (`--sandbox`).** The seam already
  exists and is the *only* seam: `Ops`. Tools depend on `Ops`, never on the
  filesystem or spawning directly. `SandboxOps` implements `Ops` over a
  Kiri-style `clone3` supervisor (`kiri-style`, the default sandbox),
  `bwrap`, or `docker`, selected by config, with no core or tool changes.
  `bash` is now confined to the working directory inside the sandbox (the
  v0.1 gap). Credentials never enter the sandbox (opaque short-lived tokens
  only, resolved server-side at egress). Guardrails stay outside the agent.
  Measured on this machine (release, `echo hi`, 50 runs): cold spawn
  3.14 ms median, warm pool 1.43 ms median, vs 0.89 ms local baseline;
  bwrap 6.51 ms; docker absent. Shared kernel — not a gVisor/microVM
  sandbox for hostile code. See DESIGN.md "Phase 2: sandbox extension
  (as built)" for the full numbers and limits.
- v0.2: sandbox (above) + web console (above; `ask` auto-resolves by
  sandbox presence, no human approval). Still open: compaction with a real local
  tokenizer, MCP as an extension (not core).
- Later: sub-agents, plan mode, multi-agent fleet (durable mail + worktrees,
  human-reviewed merge — no auto-merge).

Non-goals for v0.1 (deliberate): sub-agents, plan mode, MCP, fleet,
auto-merge. (Web dashboard landed in v0.2 as the web console.)

## Perf targets (gated, not hoped for)

- Binary startup < 50 ms; first-token passthrough (no buffering before the
  first stream event); zero CPU when idle (no polling).
- CI bench: streaming throughput (events/s), turn latency with the mock
  provider, memory slope per session, stalls > 100 ms = FAIL.

## Development

```sh
cargo test --workspace            # 49 tests, all green
cargo clippy --workspace -- -D warnings
cargo run -p peregrine --example custom_tool
```

## License

MIT OR Apache-2.0. See `LICENSE-MIT` and `LICENSE-APACHE`.
