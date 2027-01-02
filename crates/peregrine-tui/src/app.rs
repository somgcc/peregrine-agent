//! UI state: folds agent events into what the panels show.
//!
//! No I/O and no terminal here, so the whole behavior is unit-testable.

use std::collections::{HashSet, VecDeque};
use std::time::{Duration, Instant};

use peregrine_core::{
    AgentEvent, AgentOutcome, AssistantContent, Message, RunStatus, Usage, RESULT_PREVIEW_CHARS,
};
use serde_json::Value;
use tokio::sync::oneshot;

use crate::text::{markdown, sanitize, Kind, Line, Style};

/// Rows of live output shown under a running tool.
const TAIL_ROWS: usize = 5;
/// Rows of output shown for a finished tool, unless expanded.
const OK_ROWS: usize = 3;
const ERROR_ROWS: usize = 10;
const DIFF_ROWS: usize = 20;
/// Longest single output line kept in memory for the live tail.
const TAIL_LINE_CHARS: usize = 500;
/// Oldest blocks are dropped beyond this; the session log keeps everything.
const MAX_BLOCKS: usize = 2000;
/// How often output speed is sampled, and how many samples are kept.
const SAMPLE: Duration = Duration::from_millis(500);
const SAMPLES: usize = 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Idle,
    Running,
    Stopping,
}

/// Facts that do not change while the UI runs.
#[derive(Default)]
pub struct Info {
    pub provider: String,
    pub model: String,
    pub sandbox: String,
    /// Asks are allowed without a prompt because a real sandbox is active.
    pub sandboxed: bool,
    pub cwd: String,
    pub branch: Option<String>,
    pub session: Option<String>,
    /// Shown on the empty screen, e.g. how to set an API key.
    pub notice: Option<String>,
    pub max_turns: usize,
    pub max_tool_calls: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolState {
    Running,
    Done,
    Failed,
}

pub struct Tool {
    id: String,
    pub name: String,
    pub summary: String,
    pub state: ToolState,
    pub started: Instant,
    pub took: Duration,
    /// Lines a finished `write` or `edit` added and removed, and where.
    change: Option<Change>,
    tail: VecDeque<String>,
    /// Lines streamed so far.
    lines: usize,
    /// The last tail line has not seen its newline yet.
    open: bool,
    output: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Change {
    pub path: String,
    pub added: usize,
    pub removed: usize,
}

enum Content {
    /// A message: finished lines, and the unfinished one still streaming.
    Text {
        lines: Vec<Line>,
        partial: String,
        in_fence: bool,
    },
    Tool(Box<Tool>),
}

/// One entry of the conversation, with its laid-out rows.
struct Block {
    content: Content,
    rows: Vec<Line>,
    /// How many of a message's lines `rows` covers, where they end, and the
    /// width they were wrapped to.
    laid: usize,
    stable: usize,
    laid_width: usize,
    /// The layout `rows` was made for; `None` if the content changed.
    layout: Option<(usize, bool)>,
    /// Blank rows below.
    gap: usize,
}

impl Block {
    fn new(content: Content) -> Self {
        Self {
            content,
            rows: Vec::new(),
            laid: 0,
            stable: 0,
            laid_width: 0,
            layout: None,
            gap: 1,
        }
    }

    fn text(lines: Vec<Line>) -> Self {
        Self::new(Content::Text {
            lines,
            partial: String::new(),
            in_fence: false,
        })
    }

    /// Bring `rows` up to date. A streaming message only lays out what is new.
    fn lay_out(&mut self, width: usize, expanded: bool) {
        if self.layout == Some((width, expanded)) {
            return;
        }
        match &self.content {
            Content::Text {
                lines,
                partial,
                in_fence,
            } => {
                if self.laid_width != width {
                    (self.laid, self.stable, self.laid_width) = (0, 0, width);
                }
                self.rows.truncate(self.stable);
                for line in &lines[self.laid..] {
                    self.rows.extend(line.wrap(width));
                }
                self.laid = lines.len();
                self.stable = self.rows.len();
                if !partial.is_empty() {
                    let line = markdown(partial, &mut in_fence.clone());
                    self.rows.extend(line.wrap(width));
                }
            }
            Content::Tool(tool) => {
                self.rows = tool
                    .lines(expanded)
                    .iter()
                    .flat_map(|l| l.wrap(width))
                    .collect();
            }
        }
        self.layout = Some((width, expanded));
    }
}

pub struct Approval {
    pub tool: String,
    pub detail: Vec<Line>,
    pub scroll: usize,
    summary: String,
    /// Keys answer the prompt only once armed, so a key typed into the
    /// editor as the prompt pops up cannot approve anything.
    pub armed: bool,
    reply: oneshot::Sender<bool>,
}

pub struct App {
    pub info: Info,
    blocks: VecDeque<Block>,
    phase: Phase,
    pub started: Instant,
    pub thinking: bool,
    /// Bytes of the current message received as deltas.
    streamed: usize,
    /// The provider is being retried: when it is tried again, and why.
    pub retry: Option<(Instant, String)>,
    pub approval: Option<Approval>,
    allowed: HashSet<String>,
    pub usage: Usage,
    /// Usage before the current run, to tell what the run cost.
    usage_before: Usage,
    /// Prompt size of the latest request.
    pub context: u64,
    pub turns: usize,
    pub tool_calls: usize,
    dropped: usize,
    pub changes: Vec<Change>,
    /// Characters per second, newest last.
    pub speed: Vec<u32>,
    sampled: Instant,
    chars: usize,
    pub last_answer: String,
    /// Tool output is shown in full.
    pub expanded: bool,
    /// Rows scrolled up from the end.
    pub scroll: usize,
    /// Conversation height at the last layout.
    pub total_rows: usize,
}

impl App {
    pub fn new(info: Info) -> Self {
        Self {
            info,
            blocks: VecDeque::new(),
            phase: Phase::Idle,
            started: Instant::now(),
            thinking: false,
            streamed: 0,
            retry: None,
            approval: None,
            allowed: HashSet::new(),
            usage: Usage::default(),
            usage_before: Usage::default(),
            context: 0,
            turns: 0,
            tool_calls: 0,
            dropped: 0,
            changes: Vec::new(),
            speed: Vec::new(),
            sampled: Instant::now(),
            chars: 0,
            last_answer: String::new(),
            expanded: false,
            scroll: 0,
            total_rows: 0,
        }
    }

    pub fn phase(&self) -> Phase {
        self.phase
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    fn push(&mut self, block: Block) {
        self.blocks.push_back(block);
        if self.blocks.len() > MAX_BLOCKS {
            self.blocks.pop_front();
        }
    }

    /// Add a short remark from the UI itself.
    pub fn note(&mut self, style: Style, text: &str) {
        let lines = text.lines().map(|l| Line::new(style, l)).collect();
        self.push(Block::text(lines));
    }

    /// Show a resumed transcript.
    pub fn replay(&mut self, messages: &[Message]) {
        for msg in messages {
            match msg {
                Message::User { .. } => self.push_prompt(&msg.text().unwrap_or_default(), ""),
                Message::Assistant { content } => {
                    for part in content {
                        match part {
                            AssistantContent::Text { text } => self.push_message(text),
                            AssistantContent::ToolCall { id, name, args } => {
                                self.start_tool(id.clone(), name.clone(), args);
                            }
                            AssistantContent::Thinking { .. } => {}
                        }
                    }
                }
                Message::ToolResult { call_id, result } => {
                    let preview = result.content.chars().take(RESULT_PREVIEW_CHARS).collect();
                    self.end_tool(call_id, result.is_error, Duration::ZERO, preview);
                }
                Message::System { .. } => {}
            }
        }
        // Counters describe this session, not the one it continues.
        self.tool_calls = 0;
        self.changes.clear();
    }

    fn push_prompt(&mut self, text: &str, note: &str) {
        let mut lines: Vec<Line> = text
            .lines()
            .map(|l| Line::of(Kind::User, Style::Plain, l))
            .collect();
        if !note.is_empty() {
            lines.push(Line::of(Kind::User, Style::Dim, note));
        }
        self.push(Block::text(lines));
    }

    fn push_message(&mut self, text: &str) {
        let mut fence = false;
        let lines = text.lines().map(|l| markdown(l, &mut fence)).collect();
        self.push(Block::text(lines));
    }

    // ------------------------------------------------------------- runs

    pub fn begin(&mut self, prompt: &str) {
        self.push_prompt(prompt, "");
        self.phase = Phase::Running;
        self.started = Instant::now();
        self.sampled = self.started;
        self.chars = 0;
        self.thinking = false;
        self.turns = 0;
        self.usage_before = self.usage;
        self.scroll = 0;
    }

    pub fn steered(&mut self, prompt: &str) {
        self.push_prompt(prompt, "queued for the next turn");
        self.scroll = 0;
    }

    pub fn stop(&mut self) {
        if self.phase == Phase::Running {
            self.phase = Phase::Stopping;
        }
        self.answer(false, false);
    }

    /// The run is over. Works even if its closing events were lost.
    pub fn finish(&mut self, outcome: &AgentOutcome) {
        self.close_partial();
        for block in &mut self.blocks {
            if let Content::Tool(tool) = &mut block.content {
                if tool.state == ToolState::Running {
                    tool.state = ToolState::Failed;
                    tool.took = tool.started.elapsed();
                    block.layout = None;
                }
            }
        }
        self.approval = None;
        self.retry = None;
        self.usage = outcome.usage;
        match &outcome.status {
            RunStatus::Completed => {}
            RunStatus::Aborted => self.note(Style::Warn, "Stopped."),
            RunStatus::MaxTurnsExceeded => self.note(
                Style::Warn,
                "Turn limit reached. Send another message to continue.",
            ),
            RunStatus::Denied(why) => self.note(Style::Bad, &format!("Denied: {why}")),
            RunStatus::Error(why) => {
                let why: Vec<&str> = why.lines().take(ERROR_ROWS).collect();
                self.note(Style::Bad, &format!("Error: {}", why.join("\n")));
            }
        }
        if outcome.dropped_events > self.dropped {
            let n = outcome.dropped_events - self.dropped;
            self.note(
                Style::Dim,
                &format!("({n} display updates were skipped to keep up; the agent was not affected)"),
            );
            self.dropped = outcome.dropped_events;
        }
        self.note(
            Style::Dim,
            &format!(
                "── {}   {} in   {} out",
                clock(self.started.elapsed()),
                tokens(self.usage.input_tokens - self.usage_before.input_tokens),
                tokens(self.usage.output_tokens - self.usage_before.output_tokens)
            ),
        );
        self.phase = Phase::Idle;
        self.thinking = false;
    }

    /// Advance what changes with time alone.
    pub fn tick(&mut self) {
        if self.phase == Phase::Idle {
            return;
        }
        let elapsed = self.sampled.elapsed();
        if elapsed >= SAMPLE {
            let rate = self.chars as f64 / elapsed.as_secs_f64();
            if self.speed.len() == SAMPLES {
                self.speed.remove(0);
            }
            self.speed.push(rate as u32);
            self.chars = 0;
            self.sampled = Instant::now();
        }
        for block in &mut self.blocks {
            // Running tools show their clock.
            if matches!(&block.content, Content::Tool(t) if t.state == ToolState::Running) {
                block.layout = None;
            }
        }
    }

    // ----------------------------------------------------------- events

    pub fn apply(&mut self, event: AgentEvent) {
        match event {
            AgentEvent::TurnStart { .. } => self.turns += 1,
            AgentEvent::TurnEnd { usage, .. } => {
                self.usage.add(usage);
                if usage.input_tokens > 0 {
                    self.context = usage.input_tokens;
                }
            }
            AgentEvent::ProviderRetry {
                delay_ms, reason, ..
            } => {
                let reason = sanitize(reason.lines().next().unwrap_or_default());
                self.retry = Some((Instant::now() + Duration::from_millis(delay_ms), reason));
            }
            AgentEvent::MessageStart => {
                self.close_partial();
                self.streamed = 0;
                self.retry = None;
            }
            AgentEvent::MessageUpdate {
                text_delta,
                thinking,
            } => {
                self.thinking = thinking;
                self.retry = None;
                self.chars += text_delta.chars().count();
                if !thinking && !text_delta.is_empty() {
                    if self.streamed == 0 {
                        self.push(Block::text(Vec::new()));
                    }
                    self.streamed += text_delta.len();
                    self.stream(&text_delta);
                }
            }
            AgentEvent::MessageEnd { text } => {
                self.thinking = false;
                self.retry = None;
                if !text.is_empty() {
                    self.last_answer.clone_from(&text);
                }
                self.close_partial();
                // The end event carries the full text: if deltas were lost,
                // replace what was shown instead of leaving a silent gap.
                if text.len() > self.streamed {
                    if self.streamed > 0 {
                        self.blocks.pop_back();
                    }
                    self.push_message(&text);
                }
            }
            AgentEvent::ToolExecutionStart { id, name, args } => self.start_tool(id, name, &args),
            AgentEvent::ToolExecutionUpdate { id, text } => {
                if let Some(block) = self.running(&id) {
                    if let Content::Tool(tool) = &mut block.content {
                        tool.push_output(&text);
                        block.layout = None;
                    }
                }
            }
            AgentEvent::ToolExecutionEnd {
                id,
                is_error,
                duration_ms,
                result_preview,
                ..
            } => self.end_tool(
                &id,
                is_error,
                Duration::from_millis(duration_ms),
                result_preview,
            ),
            AgentEvent::AgentStart { .. } | AgentEvent::AgentEnd { .. } => {}
        }
    }

    /// Append streamed text to the message at the end of the conversation.
    fn stream(&mut self, delta: &str) {
        let Some(block) = self.blocks.back_mut() else {
            return;
        };
        if let Content::Text {
            lines,
            partial,
            in_fence,
        } = &mut block.content
        {
            partial.push_str(delta);
            while let Some(end) = partial.find('\n') {
                lines.push(markdown(&partial[..end], in_fence));
                partial.drain(..=end);
            }
            block.layout = None;
        }
    }

    fn close_partial(&mut self) {
        for block in self.blocks.iter_mut().rev().take(8) {
            if let Content::Text {
                lines,
                partial,
                in_fence,
            } = &mut block.content
            {
                if !partial.is_empty() {
                    lines.push(markdown(&std::mem::take(partial), in_fence));
                    block.layout = None;
                }
            }
        }
    }

    fn running(&mut self, id: &str) -> Option<&mut Block> {
        self.blocks.iter_mut().rev().find(
            |b| matches!(&b.content, Content::Tool(t) if t.id == id && t.state == ToolState::Running),
        )
    }

    fn start_tool(&mut self, id: String, name: String, args: &Value) {
        self.tool_calls += 1;
        self.push(Block::new(Content::Tool(Box::new(Tool {
            id,
            change: change(&name, args),
            summary: summarize(args),
            name,
            state: ToolState::Running,
            started: Instant::now(),
            took: Duration::ZERO,
            tail: VecDeque::new(),
            lines: 0,
            open: false,
            output: String::new(),
        }))));
    }

    fn end_tool(&mut self, id: &str, is_error: bool, took: Duration, output: String) {
        let Some(block) = self.running(id) else {
            return;
        };
        block.layout = None;
        let Content::Tool(tool) = &mut block.content else {
            return;
        };
        tool.state = if is_error {
            ToolState::Failed
        } else {
            ToolState::Done
        };
        tool.took = took;
        tool.output = output;
        tool.tail.clear();
        if let Some(change) = tool.change.clone().filter(|_| !is_error) {
            match self.changes.iter_mut().find(|c| c.path == change.path) {
                Some(seen) => {
                    seen.added += change.added;
                    seen.removed += change.removed;
                }
                None => self.changes.push(change),
            }
        }
    }

    // --------------------------------------------------------- approval

    /// Ask the user about one tool call. The answer goes to `reply`.
    pub fn ask(&mut self, tool: String, args: &Value, reply: oneshot::Sender<bool>) {
        if self.phase != Phase::Running {
            let _ = reply.send(false);
        } else if self.allowed.contains(&tool) {
            let _ = reply.send(true);
        } else {
            self.approval = Some(Approval {
                summary: summarize(args),
                detail: detail(&tool, args),
                scroll: 0,
                tool,
                armed: false,
                reply,
            });
        }
    }

    pub fn answer(&mut self, yes: bool, always: bool) {
        let Some(approval) = self.approval.take() else {
            return;
        };
        if yes && always {
            self.allowed.insert(approval.tool.clone());
        }
        if !yes {
            self.note(
                Style::Warn,
                &format!("You refused {}: {}", approval.tool, approval.summary),
            );
        }
        let _ = approval.reply.send(yes);
    }

    // ------------------------------------------------------------ views

    /// Lay out the conversation and return the `height` rows in view.
    pub fn rows(&mut self, width: usize, height: usize) -> Vec<Line> {
        let mut total = 0;
        let mut above: Option<&mut Block> = None;
        for block in &mut self.blocks {
            block.lay_out(width, self.expanded);
            // Calls without output stand together like a list.
            if let Some(above) = above {
                let tools = [&*above, &*block]
                    .iter()
                    .all(|b| matches!(b.content, Content::Tool(_)));
                above.gap = usize::from(!(tools && above.rows.len() == 1));
                total += above.gap;
            }
            block.gap = 1;
            total += block.rows.len();
            above = Some(block);
        }
        total += 1;
        // Someone reading further up keeps their place as text arrives.
        if self.scroll > 0 {
            self.scroll += total.saturating_sub(self.total_rows);
        }
        self.total_rows = total;
        self.scroll = self.scroll.min(total.saturating_sub(height));

        let mut skip = self.scroll;
        let mut rows = Vec::with_capacity(height);
        for block in self.blocks.iter().rev() {
            let blank = Line::default();
            for row in std::iter::repeat_n(&blank, block.gap).chain(block.rows.iter().rev()) {
                if skip > 0 {
                    skip -= 1;
                } else if rows.len() < height {
                    rows.push(row.clone());
                }
            }
            if rows.len() == height {
                break;
            }
        }
        rows.reverse();
        rows
    }

    /// The newest tool calls, newest first.
    pub fn recent_tools(&self) -> impl Iterator<Item = &Tool> {
        self.blocks.iter().rev().filter_map(|b| match &b.content {
            Content::Tool(tool) => Some(tool.as_ref()),
            Content::Text { .. } => None,
        })
    }

    pub fn running_tools(&self) -> usize {
        self.recent_tools()
            .take(64)
            .filter(|t| t.state == ToolState::Running)
            .count()
    }
}

impl Tool {
    fn push_output(&mut self, text: &str) {
        for piece in text.split_inclusive('\n') {
            let body = piece.trim_end_matches(['\n', '\r']);
            if !self.open {
                self.lines += 1;
                self.tail.push_back(String::new());
                if self.tail.len() > TAIL_ROWS {
                    self.tail.pop_front();
                }
            }
            if let Some(last) = self.tail.back_mut() {
                let room = TAIL_LINE_CHARS.saturating_sub(last.chars().count());
                last.extend(body.chars().take(room));
            }
            self.open = !piece.ends_with('\n');
        }
    }

    /// What the conversation shows for this call.
    fn lines(&self, expanded: bool) -> Vec<Line> {
        let (mark, style, took) = match self.state {
            ToolState::Running => ("• ", Style::Accent, clock(self.started.elapsed())),
            ToolState::Done => ("✓ ", Style::Good, seconds(self.took)),
            ToolState::Failed => ("✗ ", Style::Bad, seconds(self.took)),
        };
        let mut head = Line::new(style, mark)
            .with(Style::Bold, &self.name)
            .with(Style::Plain, &format!("  {}", self.summary));
        if let Some(c) = self.change.as_ref().filter(|_| self.state == ToolState::Done) {
            head = head
                .with(Style::Good, &format!("  +{}", c.added))
                .with(Style::Bad, &format!(" -{}", c.removed));
        }
        let mut out = vec![head.with(Style::Dim, &format!("  {took}"))];
        let output = |text: &str| Line::of(Kind::Output, Style::Dim, text);
        if self.state == ToolState::Running {
            out.extend(self.tail.iter().map(|l| output(l)));
            return out;
        }

        let failed = self.state == ToolState::Failed;
        let is_diff = self.name == "edit" && !failed;
        let keep = match self.name.as_str() {
            _ if expanded => usize::MAX - 1,
            // The header already says it all.
            "read" | "write" if !failed => 0,
            _ if is_diff => DIFF_ROWS,
            _ if failed => ERROR_ROWS,
            _ => OK_ROWS,
        };
        // A diff starts with two file-name lines the header repeats.
        let rows: Vec<&str> = self
            .output
            .lines()
            .skip(if is_diff { 2 } else { 0 })
            .collect();
        // One more row costs no more than the line announcing it.
        let shown = if keep > 0 && rows.len() <= keep + 1 {
            rows.len()
        } else {
            keep
        };
        for row in &rows[..shown.min(rows.len())] {
            out.push(match row.as_bytes().first() {
                Some(b'+') if is_diff => Line::of(Kind::Added, Style::Plain, row),
                Some(b'-') if is_diff => Line::of(Kind::Removed, Style::Plain, row),
                _ => output(row),
            });
        }
        let cut = self.output.chars().count() >= RESULT_PREVIEW_CHARS;
        if expanded {
            if cut {
                out.push(output("(preview ends here; the session log has the rest)"));
            }
        } else if keep > 0 {
            let hidden = rows.len().max(self.lines).saturating_sub(shown);
            if hidden > 0 && (self.lines > 0 || !cut) {
                out.push(output(&format!("{hidden} more lines (ctrl+o)")));
            } else if cut {
                out.push(output("more (ctrl+o)"));
            }
        }
        out
    }
}

/// The one argument that identifies a call, on one line.
fn summarize(args: &Value) -> String {
    let text = ["command", "path"]
        .iter()
        .find_map(|key| args.get(key).and_then(Value::as_str))
        .map_or_else(|| args.to_string(), str::to_string);
    let mut lines = text.lines();
    let first = lines.next().unwrap_or_default();
    let mut out: String = first.chars().take(100).collect();
    if out.len() < first.len() || lines.next().is_some() {
        out.push_str(" ..");
    }
    sanitize(&out)
}

/// How many lines a `write` or `edit` call adds and removes.
fn change(tool: &str, args: &Value) -> Option<Change> {
    let get = |v: &Value, key: &str| v.get(key).and_then(Value::as_str).map(str::to_string);
    let mut out = Change {
        path: sanitize(&get(args, "path")?),
        added: 0,
        removed: 0,
    };
    match tool {
        "write" => out.added = get(args, "content")?.lines().count(),
        "edit" => {
            for edit in args.get("edits")?.as_array()? {
                let (old, new) = (get(edit, "old_text")?, get(edit, "new_text")?);
                let (old, new): (Vec<_>, Vec<_>) = (old.lines().collect(), new.lines().collect());
                // Lines repeated only to locate the edit did not change.
                let head = old.iter().zip(&new).take_while(|(a, b)| a == b).count();
                let tail = old[head..]
                    .iter()
                    .rev()
                    .zip(new[head..].iter().rev())
                    .take_while(|(a, b)| a == b)
                    .count();
                out.removed += old.len() - head - tail;
                out.added += new.len() - head - tail;
            }
        }
        _ => return None,
    }
    Some(out)
}

/// What the user needs to see before allowing a call: all of it.
fn detail(tool: &str, args: &Value) -> Vec<Line> {
    let get = |v: &Value, key: &str| {
        v.get(key)
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    };
    let mut out = Vec::new();
    let mut add = |kind, style, text: &str| {
        let sign = match kind {
            Kind::Added => "+ ",
            Kind::Removed => "- ",
            _ => "",
        };
        out.extend(
            text.lines()
                .map(|l| Line::of(kind, style, &format!("{sign}{l}"))),
        );
    };
    match tool {
        "bash" => add(Kind::Code, Style::Code, &get(args, "command")),
        "write" => {
            add(Kind::Text, Style::Bold, &get(args, "path"));
            add(Kind::Added, Style::Plain, &get(args, "content"));
        }
        "edit" => {
            add(Kind::Text, Style::Bold, &get(args, "path"));
            for edit in args
                .get("edits")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                add(Kind::Removed, Style::Plain, &get(edit, "old_text"));
                add(Kind::Added, Style::Plain, &get(edit, "new_text"));
            }
        }
        _ => add(Kind::Code, Style::Code, &args.to_string()),
    }
    out
}

pub fn clock(d: Duration) -> String {
    let s = d.as_secs();
    if s < 60 {
        format!("{s}s")
    } else {
        format!("{}m{:02}s", s / 60, s % 60)
    }
}

pub fn seconds(d: Duration) -> String {
    if d.is_zero() {
        String::new()
    } else if d.as_secs() < 60 {
        format!("{:.1}s", d.as_secs_f64())
    } else {
        clock(d)
    }
}

pub fn tokens(n: u64) -> String {
    match n {
        0..=999 => n.to_string(),
        1_000..=999_999 => format!("{:.1}k", n as f64 / 1e3),
        _ => format!("{:.1}M", n as f64 / 1e6),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn app() -> App {
        let mut app = App::new(Info::default());
        app.begin("go");
        app
    }

    fn delta(app: &mut App, text: &str) {
        app.apply(AgentEvent::MessageUpdate {
            text_delta: text.into(),
            thinking: false,
        });
    }

    fn view(app: &mut App) -> Vec<String> {
        let rows = app.rows(60, 100);
        rows.iter()
            .map(|l| format!("{}{}", l.kind.gutter().0, l.plain()))
            .filter(|l| !l.is_empty())
            .collect()
    }

    fn start(app: &mut App, id: &str, name: &str, args: Value) {
        app.apply(AgentEvent::ToolExecutionStart {
            id: id.into(),
            name: name.into(),
            args,
        });
    }

    fn end(app: &mut App, id: &str, output: &str) {
        app.apply(AgentEvent::ToolExecutionEnd {
            id: id.into(),
            name: String::new(),
            is_error: false,
            duration_ms: 1200,
            result_preview: output.into(),
        });
    }

    fn outcome(status: RunStatus) -> AgentOutcome {
        AgentOutcome {
            status,
            usage: Usage {
                input_tokens: 1500,
                output_tokens: 20,
                ..Usage::default()
            },
            turns: 1,
            tool_calls: 0,
            dropped_events: 0,
        }
    }

    #[test]
    fn a_streamed_message_grows_in_place() {
        let mut app = app();
        app.apply(AgentEvent::MessageStart);
        delta(&mut app, "first li");
        assert_eq!(view(&mut app), ["▌ go", "first li"]);
        delta(&mut app, "ne\nsec");
        delta(&mut app, "ond");
        assert_eq!(view(&mut app), ["▌ go", "first line", "second"]);
        app.apply(AgentEvent::MessageEnd {
            text: "first line\nsecond".into(),
        });
        assert_eq!(view(&mut app), ["▌ go", "first line", "second"]);
        // A new width lays everything out again.
        let narrow: Vec<_> = app.rows(6, 100).iter().map(Line::plain).collect();
        assert!(narrow.contains(&"first".to_string()), "{narrow:?}");
    }

    #[test]
    fn lost_deltas_are_repaired_from_the_final_text() {
        let mut app = app();
        app.apply(AgentEvent::MessageStart);
        delta(&mut app, "one\n");
        app.apply(AgentEvent::MessageEnd {
            text: "one\ntwo".into(),
        });
        assert_eq!(view(&mut app), ["▌ go", "one", "two"]);
    }

    #[test]
    fn long_output_is_folded_and_can_be_expanded() {
        let mut app = app();
        start(&mut app, "c1", "bash", json!({"command": "seq 9"}));
        for i in 1..=9 {
            app.apply(AgentEvent::ToolExecutionUpdate {
                id: "c1".into(),
                text: format!("{i}\n"),
            });
        }
        let live = view(&mut app);
        assert_eq!(live.last().unwrap(), "  │ 9");
        assert_eq!(live.len(), 2 + TAIL_ROWS);
        let output: String = (1..=9).map(|i| format!("{i}\n")).collect();
        end(&mut app, "c1", &output);
        assert_eq!(
            view(&mut app)[1..],
            ["✓ bash  seq 9  1.2s", "  │ 1", "  │ 2", "  │ 3", "  │ 6 more lines (ctrl+o)"]
        );
        app.expanded = true;
        assert_eq!(view(&mut app).len(), 2 + 9);
    }

    #[test]
    fn changes_count_only_lines_that_differ() {
        let mut app = app();
        let edits = json!([{"old_text": "a\nb\nc", "new_text": "a\nB\nB2\nc"}]);
        for id in ["c1", "c2"] {
            start(&mut app, id, "edit", json!({"path": "x.rs", "edits": edits}));
            end(&mut app, id, "");
        }
        start(&mut app, "c3", "write", json!({"path": "y.rs", "content": "1\n2\n"}));
        end(&mut app, "c3", "");
        let change = |path: &str, added, removed| Change {
            path: path.into(),
            added,
            removed,
        };
        assert_eq!(app.changes, [change("x.rs", 4, 2), change("y.rs", 2, 0)]);
    }

    #[test]
    fn a_reader_keeps_their_place_while_text_arrives() {
        let mut app = app();
        app.apply(AgentEvent::MessageStart);
        for i in 0..50 {
            delta(&mut app, &format!("line {i}\n"));
        }
        app.rows(60, 10);
        app.scroll = 20;
        let before = app.rows(60, 10);
        for i in 50..80 {
            delta(&mut app, &format!("line {i}\n"));
        }
        assert_eq!(app.rows(60, 10), before);
        app.scroll = usize::MAX / 2;
        assert_eq!(app.rows(60, 10)[0].plain(), "go");
    }

    #[test]
    fn finish_recovers_when_closing_events_were_lost() {
        let mut app = app();
        start(&mut app, "x", "bash", json!({"command": "ls"}));
        app.finish(&outcome(RunStatus::Aborted));
        assert_eq!(app.phase(), Phase::Idle);
        assert_eq!(app.running_tools(), 0);
        let lines = view(&mut app);
        assert!(lines[1].starts_with("✗ bash  ls"));
        assert_eq!(lines[2], "Stopped.");
        assert!(lines[3].ends_with("1.5k in   20 out"));
    }

    #[test]
    fn usage_adds_up_turn_by_turn_and_ends_exact() {
        let mut app = app();
        for turn in 1..=2 {
            let usage = Usage {
                input_tokens: 700,
                output_tokens: 10,
                cache_read_tokens: 0,
            };
            app.apply(AgentEvent::TurnEnd { turn, usage });
        }
        assert_eq!((app.usage.input_tokens, app.context), (1400, 700));
        app.finish(&outcome(RunStatus::Completed));
        assert_eq!(app.usage.input_tokens, 1500);
    }

    #[test]
    fn stopping_answers_an_open_question() {
        let mut app = app();
        let (tx, mut rx) = oneshot::channel();
        app.ask("bash".into(), &json!({"command": "rm -rf x"}), tx);
        assert_eq!(app.approval.as_ref().unwrap().detail[0].plain(), "rm -rf x");
        app.stop();
        assert_eq!(rx.try_recv(), Ok(false));
        // Calls prepared after the stop are refused without asking.
        let (tx, mut rx) = oneshot::channel();
        app.ask("bash".into(), &json!({"command": "ls"}), tx);
        assert_eq!(rx.try_recv(), Ok(false));
    }

    #[test]
    fn always_covers_only_that_tool() {
        let mut app = app();
        let (tx, mut rx) = oneshot::channel();
        app.ask("edit".into(), &json!({"path": "a"}), tx);
        app.answer(true, true);
        assert_eq!(rx.try_recv(), Ok(true));
        let (tx, mut rx) = oneshot::channel();
        app.ask("edit".into(), &json!({"path": "b"}), tx);
        assert_eq!(rx.try_recv(), Ok(true));
        let (tx, mut rx) = oneshot::channel();
        app.ask("bash".into(), &json!({"command": "ls"}), tx);
        assert!(rx.try_recv().is_err());
    }
}
