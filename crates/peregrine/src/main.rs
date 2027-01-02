//! Peregrine CLI: terminal UI, line REPL, `--print`, `--json`.
//!
//! Modes (borrowed from Pi):
//! * terminal UI (default in a terminal), see `peregrine-tui`.
//! * `--repl`: line-based REPL: streaming tokens, input preempts rendering
//!   (line-based in v0.1; ratatui/crossterm in v0.2).
//! * `--print`: run once, print the final text, exit.
//! * `--json`: NDJSON events on stdout (machine-readable, RPC-friendly).
//! * `--provider`, `--model`, `--session` (resume), `--cwd`.

use std::io::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use peregrine_core::{
    default_session_dir, Agent, AgentControl, AgentError, AgentEvent, AgentOutcome, Budgets,
    Guardrails, Hooks, Message, RunStatus, SessionLog, SystemSection, ToolCtx, ToolRegistry,
    EVENT_CHANNEL_CAPACITY,
};
use peregrine_llm::{create_client, ClientOptions, LlmError, ProviderKind};
use peregrine_sandbox::{SandboxBackend, SandboxConfig, SandboxOps};
use peregrine_tools::{register_builtin, LocalOps};
use peregrine_web::{AgentFactory, WebConfig, WebServer};
use tokio::io::AsyncBufReadExt;
use tokio::sync::{mpsc, Mutex};

const VERSION: &str = env!("CARGO_PKG_VERSION");

const USAGE: &str = "peregrine — a fast, efficient, responsive agent framework

USAGE:
    peregrine [OPTIONS]                terminal UI for the current folder
    peregrine [OPTIONS] <PROMPT>       run one prompt, streaming the output
    peregrine --print [OPTIONS] <PROMPT>
    peregrine --json [OPTIONS] <PROMPT>
    peregrine web [OPTIONS]            local web console (127.0.0.1, token auth)

OPTIONS:
    --provider <name>   mock | openai-compatible | anthropic (default: mock;
                        the terminal UI picks the one it finds a key for)
    --model <model>     model id (default: provider default)
    --session <id|path> resume a session (default: start a new one)
    --cwd <dir>         working directory (default: current directory)
    --sandbox <mode>    tool sandbox: local | kiri-style | bwrap | docker | off
                        (default: local — tools run on the host, as in v0.1;
                        kiri-style confines bash to the working directory)
    --task-workspace    copy the project to a fresh writable workspace and
                        report its path (requires a sandbox; one-shot or web)
    --repl              plain line-based prompt instead of the terminal UI
    --print             run once, print the final text, exit
    --json              stream NDJSON events on stdout
    --port <n>          web console port (default: ephemeral, printed in URL)
    --no-open           web: do not open the browser automatically
    --ask-tools <list>  web/tui: tools gated by guardrail ask, comma-separated
                        (default: bash,write,edit; empty = none). Ask is
                        allowed under a real sandbox. Without one, web
                        denies it and tui asks you.
                        Web mode defaults --sandbox to kiri-style.
    --help              print this help
    --version           print the version

EXAMPLES:
    peregrine --print --provider mock \"list the files\"
    peregrine --provider openai-compatible --print \"fix the failing test\"
    peregrine                       # terminal UI
    peregrine --session <id>        # continue a session
    peregrine web --provider mock   # web console demo, no API key needed

ENVIRONMENT:
    ANTHROPIC_API_KEY, OPENAI_API_KEY, OPENAI_BASE_URL
    PEREGRINE_PROVIDER, PEREGRINE_MODEL   defaults for --provider and --model
";

#[derive(Debug, Default)]
struct Args {
    provider: Option<String>,
    model: Option<String>,
    session: Option<String>,
    cwd: Option<PathBuf>,
    sandbox: Option<String>,
    task_workspace: bool,
    print: bool,
    json: bool,
    web: bool,
    tui: bool,
    repl: bool,
    port: u16,
    no_open: bool,
    ask_tools: Option<String>,
    prompt: Option<String>,
}

fn env_setting(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        provider: env_setting("PEREGRINE_PROVIDER"),
        model: env_setting("PEREGRINE_MODEL"),
        ..Default::default()
    };
    let mut positional: Vec<String> = Vec::new();
    let mut raw: Vec<String> = std::env::args().skip(1).collect();
    if raw.first().map(String::as_str) == Some("web") {
        args.web = true;
        raw.remove(0);
    } else if raw.first().map(String::as_str) == Some("tui") {
        args.tui = true;
        raw.remove(0);
    }
    let mut it = raw.into_iter().peekable();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            "--version" | "-V" => {
                println!("peregrine {VERSION}");
                std::process::exit(0);
            }
            "--repl" => args.repl = true,
            "--print" => args.print = true,
            "--json" => args.json = true,
            "--task-workspace" => args.task_workspace = true,
            "--no-open" => args.no_open = true,
            "--port" => {
                args.port = it
                    .next()
                    .ok_or_else(|| "--port needs a value".to_string())?
                    .parse()
                    .map_err(|_| "--port must be a number 0-65535".to_string())?;
            }
            "--ask-tools" => {
                args.ask_tools = Some(
                    it.next()
                        .ok_or_else(|| "--ask-tools needs a value".to_string())?,
                );
            }
            "--provider" => {
                args.provider = Some(
                    it.next()
                        .ok_or_else(|| "--provider needs a value".to_string())?,
                );
            }
            "--model" => {
                args.model = Some(
                    it.next()
                        .ok_or_else(|| "--model needs a value".to_string())?,
                );
            }
            "--session" => {
                args.session = Some(
                    it.next()
                        .ok_or_else(|| "--session needs a value".to_string())?,
                );
            }
            "--cwd" => {
                args.cwd = Some(PathBuf::from(
                    it.next().ok_or_else(|| "--cwd needs a value".to_string())?,
                ));
            }
            "--sandbox" => {
                args.sandbox = Some(
                    it.next()
                        .ok_or_else(|| "--sandbox needs a value".to_string())?,
                );
            }
            _ if arg.starts_with("--provider=") => {
                args.provider = Some(arg.trim_start_matches("--provider=").to_string());
            }
            _ if arg.starts_with("--model=") => {
                args.model = Some(arg.trim_start_matches("--model=").to_string());
            }
            _ if arg.starts_with("--session=") => {
                args.session = Some(arg.trim_start_matches("--session=").to_string());
            }
            _ if arg.starts_with("--cwd=") => {
                args.cwd = Some(PathBuf::from(arg.trim_start_matches("--cwd=")));
            }
            _ if arg.starts_with("--sandbox=") => {
                args.sandbox = Some(arg.trim_start_matches("--sandbox=").to_string());
            }
            _ if arg.starts_with("--port=") => {
                args.port = arg
                    .trim_start_matches("--port=")
                    .parse()
                    .map_err(|_| "--port must be a number 0-65535".to_string())?;
            }
            _ if arg.starts_with("--ask-tools=") => {
                args.ask_tools = Some(arg.trim_start_matches("--ask-tools=").to_string());
            }
            _ if arg.starts_with('-') => {
                return Err(format!("unknown flag: {arg}"));
            }
            _ => positional.push(arg),
        }
    }
    if !positional.is_empty() {
        args.prompt = Some(positional.join(" "));
    }
    // In a terminal with nothing else asked for, open the UI.
    #[cfg(feature = "tui")]
    if !(args.web || args.repl || args.print || args.json || args.prompt.is_some()) {
        args.tui |= peregrine_tui::is_interactive();
    }
    Ok(args)
}

/// The provider to use, and what to tell the user if it is only the demo.
fn choose_provider(args: &Args) -> Result<(ProviderKind, Option<String>), LlmError> {
    if let Some(name) = &args.provider {
        return Ok((ProviderKind::parse(name)?, None));
    }
    if !args.tui {
        return Ok((ProviderKind::Mock, None));
    }
    let with_key = [ProviderKind::Anthropic, ProviderKind::OpenAiCompatible]
        .into_iter()
        .find(|kind| peregrine_llm::auth::resolve_api_key(*kind, None).is_some());
    Ok(match with_key {
        Some(kind) => (kind, None),
        None => {
            let notice = "Demo mode: no API key found, so answers are canned.\n\
                          Set ANTHROPIC_API_KEY or OPENAI_API_KEY and start again.";
            (ProviderKind::Mock, Some(notice.to_string()))
        }
    })
}

fn default_sections() -> Vec<SystemSection> {
    vec![
        SystemSection::new(
            "identity",
            "You are Peregrine, a fast, efficient coding assistant. Help the user inspect files, run commands, and modify code.",
        ),
        SystemSection::new(
            "rules",
            "Be concise. Use the tools to inspect before you change anything. Prefer small, exact edits over rewrites.",
        ),
    ]
}

#[tokio::main]
async fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("peregrine: {e}\n{USAGE}");
            std::process::exit(2);
        }
    };
    if let Err(e) = run(args).await {
        eprintln!("peregrine: {e}");
        std::process::exit(1);
    }
}

async fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let cwd = match &args.cwd {
        Some(dir) => dir.canonicalize()?,
        None => std::env::current_dir()?,
    };
    // Before anything touches the folder.
    #[cfg(feature = "tui")]
    if args.tui && !peregrine_tui::confirm_trust(&cwd)? {
        return Ok(());
    }
    // Web mode defaults to the kiri-style sandbox: the sandbox IS the
    // authorization boundary, so the console runs confined unless Leo
    // explicitly picks local/off (then ask-gated tools auto-deny).
    // Web default: kiri-style sandbox on Linux; on macOS/Windows the
    // sandbox backends do not exist, so default to local execution
    // (ask-gated tools then auto-deny, same as --sandbox local).
    #[cfg(target_os = "linux")]
    let web_default_sandbox = "kiri-style";
    #[cfg(not(target_os = "linux"))]
    let web_default_sandbox = "local";
    let effective_sandbox: Option<String> = match (&args.sandbox, args.web) {
        (None, true) => Some(web_default_sandbox.to_string()),
        (other, _) => other.clone(),
    };
    if args.task_workspace && !args.web && !args.print && !args.json {
        return Err("--task-workspace requires --print, --json, or web mode".into());
    }
    if args.task_workspace
        && !matches!(
            effective_sandbox.as_deref(),
            Some("kiri-style" | "bwrap" | "docker")
        )
    {
        return Err("--task-workspace requires an active sandbox backend".into());
    }
    let use_task_workspace = args.task_workspace || args.web;
    let mut effective_cwd = cwd.clone();
    let ops: Arc<dyn peregrine_core::Ops> = match &effective_sandbox {
        None => Arc::new(LocalOps::new(cwd.clone())?),
        Some(mode) => {
            let backend = SandboxBackend::parse(mode)?;
            match backend {
                None => Arc::new(LocalOps::new(cwd.clone())?),
                Some(backend) => {
                    // Fail closed: a sandbox that cannot be built is an
                    // error, never a silent fall back to the host.
                    let mut config = SandboxConfig::new(cwd.clone(), backend);
                    config.task_workspace = use_task_workspace;
                    let sandbox = SandboxOps::new(config)?;
                    effective_cwd = sandbox.workspace_path().to_path_buf();
                    if use_task_workspace {
                        eprintln!("task workspace: {}", effective_cwd.display());
                    }
                    sandbox.warm_up().await;
                    let info = sandbox.info();
                    eprintln!(
                        "sandbox: {:?} (limits: {}, /proc: {}, user namespaces: {})",
                        info.backend,
                        info.limit_mechanism,
                        if info.proc_mounted {
                            "mounted"
                        } else {
                            "unavailable"
                        },
                        info.user_namespaces
                    );
                    Arc::new(sandbox)
                }
            }
        }
    };
    let ctx = ToolCtx::new(effective_cwd.clone(), ops);
    let mut registry = ToolRegistry::new();
    register_builtin(&mut registry);

    let (kind, notice) = choose_provider(&args)?;
    let model = args
        .model
        .clone()
        .unwrap_or_else(|| kind.default_model().to_string());
    let client = create_client(
        kind,
        ClientOptions {
            model: Some(model.clone()),
            base_url: None,
            api_key: None,
        },
    )?;

    if args.web {
        return run_web(
            &args,
            kind,
            &effective_sandbox,
            effective_cwd,
            ctx,
            registry,
            client,
            model,
        )
        .await;
    }

    if args.tui {
        #[cfg(feature = "tui")]
        return run_tui(
            &args,
            (kind, notice),
            &effective_sandbox,
            effective_cwd,
            ctx,
            registry,
            client,
            model,
        )
        .await;
        #[cfg(not(feature = "tui"))]
        return Err("this build has no TUI (cargo feature `tui` is off)".into());
    }

    let interactive = args.prompt.is_none() && !args.print && !args.json;
    let (tx, rx) = mpsc::channel::<AgentEvent>(EVENT_CHANNEL_CAPACITY);
    let agent = Arc::new(Mutex::new(Agent::new(
        client,
        Arc::new(registry),
        ctx,
        model.clone(),
        default_sections(),
        Guardrails::new(Budgets::default(), interactive),
        Hooks::default(),
        Some(tx),
    )));

    // Session: resume or create. The log is shared with the event drain
    // task (events are appended as they arrive).
    let session_dir = default_session_dir();
    let session_log: Option<Arc<SessionLog>> = match (&args.session, &session_dir) {
        (Some(spec), _) => {
            let path = resolve_session_path(spec, session_dir.as_deref())?;
            let log = SessionLog::open(&path)?;
            let replayed = peregrine_core::replay(&path)?;
            if !replayed.messages.is_empty() {
                agent.lock().await.set_messages(replayed.messages);
            }
            eprintln!("resumed session {}", log.id());
            Some(Arc::new(log))
        }
        (None, Some(dir)) => {
            let (log, _header) = SessionLog::create(dir, &cwd)?;
            let log = Arc::new(log);
            for msg in agent.lock().await.messages() {
                log.append_message(&msg)?;
            }
            Some(log)
        }
        (None, None) => None,
    };

    // Shared run control: the stdin task steers and the Ctrl-C watcher
    // aborts through this handle while a run holds the agent.
    let control = agent.lock().await.control();
    let running = Arc::new(AtomicBool::new(false));
    let (exit_tx, mut exit_rx) = mpsc::channel::<()>(1);
    {
        let ctrl_control = control.clone();
        let ctrl_running = running.clone();
        tokio::spawn(async move {
            loop {
                if tokio::signal::ctrl_c().await.is_err() {
                    return;
                }
                if ctrl_running.load(Ordering::SeqCst) {
                    // A run is in flight: abort it. The loop reports
                    // RunStatus::Aborted and the session is saved.
                    ctrl_control.abort();
                } else {
                    // Idle: ask the REPL to quit. try_send: in one-shot
                    // mode nobody listens, which is a harmless no-op.
                    let _ = exit_tx.try_send(());
                }
            }
        });
    }

    let one_shot = args.print || args.json || args.prompt.is_some();
    let drain_log = session_log.clone();
    let drain_json = args.json;
    let drain_interactive = interactive;
    // In --print mode (not --json) bash chunks print live as they arrive;
    // in interactive mode they print inline under the [tool] header.
    let drain_print_live = one_shot && !args.json;
    // The drain task acks each AgentEnd so the REPL can wait until all
    // streamed output is flushed before printing its status line.
    let (turn_done_tx, mut turn_done_rx) = mpsc::channel::<()>(8);
    let drain = tokio::spawn(async move {
        drain_events(
            rx,
            drain_json,
            drain_interactive,
            drain_print_live,
            drain_log,
            turn_done_tx,
        )
        .await;
    });

    if one_shot {
        drop(exit_rx);
        let prompt = args.prompt.clone().ok_or("--print/--json needs a prompt")?;
        let before = agent.lock().await.messages().len();
        running.store(true, Ordering::SeqCst);
        let outcome = agent.lock().await.prompt(prompt).await;
        running.store(false, Ordering::SeqCst);
        let outcome = outcome?;
        let guard = agent.lock().await;
        log_new_messages(&session_log, &guard, before)?;
        if !args.json {
            print_final_text(&outcome, &guard);
        }
        drop(guard);
        drop(agent);
        drain.await?;
        check_outcome(&outcome)?;
    } else {
        repl(
            agent.clone(),
            control,
            running,
            &session_log,
            &mut turn_done_rx,
            &mut exit_rx,
        )
        .await?;
        drop(agent);
        drain.await?;
    }
    Ok(())
}

/// Web console mode: same provider/model/sandbox/cwd config as the
/// CLI, served as a local-only token-auth workbench. The factory
/// closure is the whole integration: each web run builds a fresh
/// Agent exactly like a CLI run, plus the approval hook the web
/// layer installs. Guardrails are interactive here because the
/// ask auto-resolves by sandbox presence (no human approval: the
/// sandbox IS the authorization boundary); ask_tools defaults to
/// the mutating tools.
#[allow(clippy::too_many_arguments)]
async fn run_web(
    args: &Args,
    kind: ProviderKind,
    effective_sandbox: &Option<String>,
    cwd: PathBuf,
    ctx: ToolCtx,
    registry: ToolRegistry,
    client: Arc<dyn peregrine_core::LlmClient>,
    model: String,
) -> Result<(), Box<dyn std::error::Error>> {
    let session_dir = default_session_dir()
        .ok_or("no session directory (HOME unset); cannot start web console")?;
    let ask_tools = ask_tools(args);
    let model_label = model.clone();
    let registry = Arc::new(registry);
    let factory_ask_tools = ask_tools.clone();
    let factory: AgentFactory = Arc::new(move |tx, hooks| {
        let mut guardrails = Guardrails::new(Budgets::default(), true);
        guardrails.ask_tools = factory_ask_tools.clone();
        Agent::new(
            client.clone(),
            registry.clone(),
            ctx.clone(),
            model.clone(),
            default_sections(),
            guardrails,
            hooks,
            Some(tx),
        )
    });
    let server = WebServer::bind(
        WebConfig {
            port: args.port,
            session_dir,
            provider: provider_name(kind).to_string(),
            model: model_label,
            sandbox: effective_sandbox
                .clone()
                .unwrap_or_else(|| "local".to_string()),
            cwd: cwd.to_string_lossy().into_owned(),
            ask_tools,
            ask_auto_allow: matches!(
                effective_sandbox.as_deref(),
                Some("kiri-style" | "bwrap" | "docker")
            ) && (args.task_workspace || args.web),
            initial_session: args.session.clone(),
        },
        factory,
    )
    .await?;
    // The token is printed exactly once, here, inside the URL.
    let url = server.url();
    println!("peregrine web: {url}");
    println!("(loopback only; the token in this URL is the credential — do not share it)");
    if !args.no_open {
        open_browser(&url);
    }
    server.serve().await?;
    Ok(())
}

fn provider_name(kind: ProviderKind) -> &'static str {
    match kind {
        ProviderKind::Mock => "mock",
        ProviderKind::OpenAiCompatible => "openai-compatible",
        ProviderKind::Anthropic => "anthropic",
    }
}

/// Tools gated by guardrail ask in web and TUI mode.
fn ask_tools(args: &Args) -> Vec<String> {
    match &args.ask_tools {
        None => vec!["bash".into(), "write".into(), "edit".into()],
        Some(list) => list
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect(),
    }
}

/// Terminal UI mode: configured exactly like a CLI run. Asks are allowed
/// under a real sandbox (it is the authorization boundary) and put to the
/// user without one.
#[cfg(feature = "tui")]
#[allow(clippy::too_many_arguments)]
async fn run_tui(
    args: &Args,
    (kind, notice): (ProviderKind, Option<String>),
    effective_sandbox: &Option<String>,
    cwd: PathBuf,
    ctx: ToolCtx,
    registry: ToolRegistry,
    client: Arc<dyn peregrine_core::LlmClient>,
    model: String,
) -> Result<(), Box<dyn std::error::Error>> {
    let session_dir = default_session_dir();
    let (log, resumed) = match (&args.session, &session_dir) {
        (Some(spec), _) => {
            let path = resolve_session_path(spec, session_dir.as_deref())?;
            let messages = peregrine_core::replay(&path)?.messages;
            (Some(Arc::new(SessionLog::open(&path)?)), messages)
        }
        (None, Some(dir)) => (Some(Arc::new(SessionLog::create(dir, &cwd)?.0)), Vec::new()),
        (None, None) => (None, Vec::new()),
    };
    let budgets = Budgets {
        // Somebody is watching, and a session lasts as long as they like.
        max_tool_calls_per_session: 1000,
        ..Budgets::default()
    };
    let config = peregrine_tui::TuiConfig {
        provider: provider_name(kind).to_string(),
        notice,
        max_turns: budgets.max_turns,
        max_tool_calls: budgets.max_tool_calls_per_session,
        model: model.clone(),
        sandbox: effective_sandbox
            .clone()
            .unwrap_or_else(|| "local".to_string()),
        cwd,
        auto_allow: matches!(
            effective_sandbox.as_deref(),
            Some("kiri-style" | "bwrap" | "docker")
        ),
        log,
        resumed,
    };
    let mut guardrails = Guardrails::new(budgets, true);
    guardrails.ask_tools = ask_tools(args);
    peregrine_tui::run(config, move |tx, hooks| {
        Agent::new(
            client,
            Arc::new(registry),
            ctx,
            model,
            default_sections(),
            guardrails,
            hooks,
            Some(tx),
        )
    })
    .await?;
    Ok(())
}

/// Best-effort browser open; failure is silent (URL is printed).
fn open_browser(url: &str) {
    #[cfg(target_os = "macos")]
    let cmd = ("open", vec![url]);
    #[cfg(target_os = "windows")]
    let cmd = ("cmd", vec!["/C", "start", "", url]);
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let cmd = ("xdg-open", vec![url]);
    let _ = std::process::Command::new(cmd.0)
        .args(cmd.1)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}

/// Find a session file by id (`<dir>/*_<id>.jsonl`) or by path.
fn resolve_session_path(
    spec: &str,
    session_dir: Option<&std::path::Path>,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let direct = PathBuf::from(spec);
    if direct.exists() {
        return Ok(direct);
    }
    let dir = session_dir.ok_or_else(|| format!("no session directory; cannot find id {spec}"))?;
    let suffix = format!("_{spec}.jsonl");
    let mut matches = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(&suffix) {
            matches.push(entry.path());
        }
    }
    match matches.len() {
        1 => Ok(matches.into_iter().next().unwrap()),
        0 => Err(format!("no session with id {spec}").into()),
        _ => Err(format!("ambiguous session id {spec} ({} matches)", matches.len()).into()),
    }
}

fn log_new_messages(
    log: &Option<Arc<SessionLog>>,
    agent: &Agent,
    before: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(log) = log {
        for msg in agent.messages().iter().skip(before) {
            log.append_message(msg)?;
        }
    }
    Ok(())
}

fn print_final_text(outcome: &AgentOutcome, agent: &Agent) {
    let text = agent
        .messages()
        .iter()
        .rev()
        .find_map(|m| match m {
            peregrine_core::Message::Assistant { .. } => m.text(),
            _ => None,
        })
        .unwrap_or_default();
    if !text.is_empty() {
        println!("{text}");
    }
    if !matches!(outcome.status, RunStatus::Completed) {
        eprintln!("peregrine: run ended with {:?}", outcome.status);
    }
}

fn check_outcome(outcome: &AgentOutcome) -> Result<(), Box<dyn std::error::Error>> {
    match &outcome.status {
        RunStatus::Completed | RunStatus::MaxTurnsExceeded | RunStatus::Denied(_) => Ok(()),
        RunStatus::Error(msg) => Err(format!("run failed: {msg}").into()),
        RunStatus::Aborted => Err("run aborted".into()),
    }
}

/// Drain agent events: NDJSON on stdout in `--json` mode, live rendering
/// in interactive mode, silence (but still logged) in `--print` mode —
/// except tool output chunks, which print live in `--print` mode too.
async fn drain_events(
    mut rx: mpsc::Receiver<AgentEvent>,
    json: bool,
    interactive: bool,
    print_live: bool,
    log: Option<Arc<SessionLog>>,
    turn_done_tx: mpsc::Sender<()>,
) {
    while let Some(event) = rx.recv().await {
        if let Some(log) = &log {
            let _ = log.append_event(&event);
        }
        let is_end = matches!(event, AgentEvent::AgentEnd { .. });
        if json {
            if let Ok(line) = serde_json::to_string(&event) {
                println!("{line}");
            }
        } else if interactive {
            match event {
                AgentEvent::MessageUpdate {
                    text_delta,
                    thinking,
                } => {
                    if thinking {
                        print!("\u{1b}[2m{text_delta}\u{1b}[0m");
                    } else {
                        print!("{text_delta}");
                    }
                    let _ = std::io::stdout().flush();
                }
                AgentEvent::MessageEnd { .. } => {
                    println!();
                }
                AgentEvent::ToolExecutionStart { name, .. } => {
                    println!("\n[tool: {name}]");
                }
                AgentEvent::ToolExecutionUpdate { text, .. } => {
                    print!("{text}");
                    let _ = std::io::stdout().flush();
                }
                AgentEvent::ToolExecutionEnd { name, is_error, .. } => {
                    println!("[tool {name} {}]", if is_error { "error" } else { "ok" });
                }
                _ => {}
            }
        } else if print_live {
            if let AgentEvent::ToolExecutionUpdate { text, .. } = event {
                print!("{text}");
                let _ = std::io::stdout().flush();
            }
        }
        if is_end {
            let _ = turn_done_tx.try_send(());
        }
    }
}

/// Interactive REPL. Stdin is read on its own task, so lines typed while
/// a run is in flight are steered into the run instead of being dropped;
/// Ctrl-C aborts the active run (or quits at an idle prompt).
async fn repl(
    agent: Arc<Mutex<Agent>>,
    control: Arc<AgentControl>,
    running: Arc<AtomicBool>,
    log: &Option<Arc<SessionLog>>,
    turn_done_rx: &mut mpsc::Receiver<()>,
    exit_rx: &mut mpsc::Receiver<()>,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("Peregrine {} — type /exit to quit.", VERSION);
    println!("(Ctrl-C aborts the current run; text typed mid-run is steered in.)");
    // Stdin keeps being read while a run is in flight; the REPL loop
    // decides per line whether to start a run or steer into one.
    let (line_tx, mut line_rx) = mpsc::channel::<String>(16);
    tokio::spawn(async move {
        let stdin = tokio::io::stdin();
        let mut reader = tokio::io::BufReader::new(stdin);
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line).await {
                Ok(0) => break, // EOF
                Ok(_) => {
                    if line_tx.send(line.trim_end().to_string()).await.is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });
    // The run executes on a detached task; its outcome arrives on done_rx,
    // so the loop stays free to steer and to watch for Ctrl-C.
    let (done_tx, mut done_rx) = mpsc::channel::<Result<AgentOutcome, AgentError>>(1);
    let mut run_active = false;
    let mut before = 0usize;
    let mut exit_after_run = false;

    loop {
        if !run_active {
            print!("> ");
            std::io::stdout().flush()?;
        }
        tokio::select! {
            line = line_rx.recv() => {
                let Some(text) = line else {
                    // EOF: quit after the active run, or now if idle.
                    if run_active {
                        exit_after_run = true;
                    } else {
                        break;
                    }
                    continue;
                };
                if run_active {
                    if !text.is_empty() {
                        control.steer(Message::user_text(text));
                        println!("[steered into the running turn]");
                    }
                    continue;
                }
                if text == "/exit" || text == "/quit" {
                    break;
                }
                if text.is_empty() {
                    continue;
                }
                before = agent.lock().await.messages().len();
                running.store(true, Ordering::SeqCst);
                run_active = true;
                let agent_clone = agent.clone();
                let done_tx = done_tx.clone();
                tokio::spawn(async move {
                    let mut guard = agent_clone.lock().await;
                    let res = guard.prompt(text).await;
                    let _ = done_tx.send(res).await;
                });
            }
            res = done_rx.recv() => {
                let Some(res) = res else {
                    return Err("agent run ended without a result".into());
                };
                let outcome = res?;
                run_active = false;
                running.store(false, Ordering::SeqCst);
                let guard = agent.lock().await;
                log_new_messages(log, &guard, before)?;
                drop(guard);
                // Wait until the drain task has flushed every event of this turn
                // (bounded: never block the REPL on the renderer for long).
                let _ = tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    turn_done_rx.recv(),
                )
                .await;
                println!(
                    "\n[{} | turns: {} | tokens: {} in / {} out]",
                    match &outcome.status {
                        RunStatus::Completed => "done".to_string(),
                        other => format!("{other:?}"),
                    },
                    outcome.turns,
                    outcome.usage.input_tokens,
                    outcome.usage.output_tokens
                );
                if exit_after_run {
                    break;
                }
            }
            _ = exit_rx.recv() => {
                // Ctrl-C at an idle prompt quits. It can only arrive
                // mid-run via the race where Ctrl-C lands just as a run
                // starts: abort the run and quit once it ends.
                if run_active {
                    control.abort();
                    exit_after_run = true;
                } else {
                    break;
                }
            }
        }
    }
    Ok(())
}
