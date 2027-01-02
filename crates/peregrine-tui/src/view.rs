//! The panels: what goes where, for any window size.
//!
//! On symbols: the classic Windows console draws characters that exist in
//! GBK (such as U+25CF or U+2026) two columns wide on Chinese systems, and
//! loses them when the next column is written. The ones used here are safe.

use std::time::Duration;

use crate::app::{clock, seconds, tokens, App, Phase, ToolState};
use crate::canvas::{Canvas, Color, Look, Rect};
use crate::editor::Editor;
use crate::text::{ellipsis, ellipsis_path, width, Kind, Line, Style};
use crate::theme::Theme;

/// One step of the spinner.
pub const SPIN: Duration = Duration::from_millis(120);
const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
/// Narrower windows show the conversation only.
const SIDEBAR_FROM: usize = 92;
/// Most rows the prompt text may take.
const INPUT_ROWS: usize = 6;

pub struct Command {
    pub name: &'static str,
    pub about: &'static str,
}

pub const COMMANDS: [Command; 7] = [
    Command { name: "/help", about: "keys and commands" },
    Command { name: "/theme", about: "next color theme" },
    Command { name: "/sidebar", about: "show or hide the side panels" },
    Command { name: "/expand", about: "show tool output in full, or folded" },
    Command { name: "/copy", about: "copy the last answer" },
    Command { name: "/mouse", about: "wheel scrolling, or selecting text" },
    Command { name: "/exit", about: "quit" },
];

const KEYS: [(&str, &str); 14] = [
    ("enter", "send; while the agent works, steer it"),
    ("shift+enter", "new line (also alt+enter, ctrl+j, or \\ then enter)"),
    ("up / down", "earlier prompts"),
    ("esc", "stop the agent"),
    ("wheel, pgup, pgdn", "scroll the conversation"),
    ("ctrl+home, ctrl+end", "first and last message"),
    ("ctrl+o", "expand or fold tool output"),
    ("ctrl+y", "copy the last answer"),
    ("ctrl+b", "show or hide the side panels"),
    ("ctrl+t", "next color theme"),
    ("f2", "mouse: wheel scrolling, or selecting text"),
    ("ctrl+l", "redraw the screen"),
    ("ctrl+c", "clear the prompt; twice on an empty prompt quits"),
    ("/", "commands"),
];

/// State of the UI itself, as opposed to the agent's.
pub struct Chrome {
    pub theme: &'static Theme,
    pub sidebar: bool,
    pub help: bool,
    /// Selected entry of the command menu.
    pub menu: usize,
    pub notice: Option<&'static str>,
}

/// Commands matching what is typed, if the prompt looks like one.
pub fn matching(text: &str) -> Vec<&'static Command> {
    if !text.starts_with('/') || text.contains(char::is_whitespace) {
        return Vec::new();
    }
    COMMANDS.iter().filter(|c| c.name.starts_with(text)).collect()
}

/// Paint one frame. Returns it with the position of the text cursor.
pub fn draw(
    app: &mut App,
    editor: &Editor,
    chrome: &Chrome,
    (w, h): (usize, usize),
) -> (Canvas, Option<(usize, usize)>) {
    let t = chrome.theme;
    let mut c = Canvas::new(w, h, t.look(Style::Plain));
    let (input, at) = editor.layout(w.saturating_sub(6));
    let input_rows = input.len().min(INPUT_ROWS);

    let (head, rest) = c.area().top(1);
    let (rest, foot) = rest.bottom(1);
    let (body, prompt) = rest.bottom(input_rows + 2);
    header(&mut c, head, app, t);
    let main = if chrome.sidebar && w >= SIDEBAR_FROM {
        let (main, side) = body.right((w / 3).min(42));
        sidebar(&mut c, side, app, t);
        main
    } else {
        body
    };
    conversation(&mut c, main, app, t);
    let cursor = prompt_box(&mut c, prompt, app, &input, at, t);
    footer(&mut c, foot, app, chrome);

    let commands = matching(editor.text());
    if app.approval.is_some() {
        c.fade(t.bg, 0.55);
        approval(&mut c, app, t);
    } else if chrome.help {
        c.fade(t.bg, 0.55);
        help(&mut c, t);
    } else if !commands.is_empty() {
        menu(&mut c, body, &commands, chrome.menu, t);
    }
    (c, cursor)
}

fn panel(c: &mut Canvas, area: Rect, title: &str, color: Color, t: &Theme) -> Rect {
    c.panel(area, title, Look::new(t.border, t.bg), Look::new(color, t.bg).bold())
}

/// Text in the top border, right-aligned.
fn corner(c: &mut Canvas, area: Rect, title: &str, text: &str, look: Look) {
    if area.w > 6 {
        let from = area.x + width(title) + 5;
        c.text_right(from, area.y, area.x + area.w - 2, text, look);
    }
}

fn spinner(app: &App) -> &'static str {
    let step = app.started.elapsed().as_millis() / SPIN.as_millis();
    SPINNER[step as usize % SPINNER.len()]
}

// ------------------------------------------------------------------- header

fn header(c: &mut Canvas, area: Rect, app: &App, t: &Theme) {
    let (y, end) = (area.y, area.x + area.w);
    c.fill(area, Look::new(t.text, t.raised));
    let on = |style| t.on(style, t.raised);

    let (status, color) = if app.approval.is_some() {
        (" needs your answer ".to_string(), t.warn)
    } else if let Some((at, _)) = &app.retry {
        let left = at.saturating_duration_since(std::time::Instant::now());
        (format!(" retry in {}s ", left.as_secs() + 1), t.warn)
    } else {
        let run = |verb| format!(" {} {verb} {} ", spinner(app), clock(app.started.elapsed()));
        match app.phase() {
            Phase::Idle => (" ready ".to_string(), t.good),
            Phase::Stopping => (run("stopping"), t.warn),
            Phase::Running if app.thinking => (run("thinking"), t.accent2),
            Phase::Running => (run("working"), t.accent),
        }
    };
    let end = c.text_right(area.x, y, end, &status, t.chip(color));

    let mut x = c.text(area.x, y, end, " PEREGRINE ", t.chip(t.accent));
    x = c.text(x + 1, y, end, &app.info.model, on(Style::Bold));
    if let Some(branch) = &app.info.branch {
        x = c.text(x, y, end, "  on ", on(Style::Dim));
        x = c.text(x, y, end, branch, on(Style::Accent2));
    }
    let room = end.saturating_sub(x + 3);
    if room > 8 {
        c.text(x + 2, y, end, &ellipsis_path(&app.info.cwd, room), on(Style::Dim));
    }
}

// ------------------------------------------------------------- conversation

fn conversation(c: &mut Canvas, area: Rect, app: &mut App, t: &Theme) {
    let title = "Conversation";
    let inside = panel(c, area, title, t.accent, t);
    if app.is_empty() {
        welcome(c, inside, app, t);
        return;
    }
    let rows = app.rows(inside.w, inside.h);
    for (i, line) in rows.iter().enumerate() {
        draw_line(c, inside, inside.y + i, line, t);
    }
    if app.total_rows > inside.h && inside.h > 0 {
        // Scrollbar, on the right border.
        let hidden = app.total_rows - inside.h;
        let size = (inside.h * inside.h / app.total_rows).max(1);
        let top = (inside.h - size) * (hidden - app.scroll) / hidden;
        for y in top..top + size {
            let x = area.x + area.w - 1;
            c.text(x, inside.y + y, x + 1, "┃", t.look(Style::Accent));
        }
    }
    if app.scroll > 0 {
        let text = format!(" {} more rows below ", app.scroll);
        corner(c, area, title, &text, t.look(Style::Warn));
    } else if app.expanded {
        corner(c, area, title, " expanded ", t.look(Style::Dim));
    }
}

fn draw_line(c: &mut Canvas, area: Rect, y: usize, line: &Line, t: &Theme) {
    let bg = match line.kind {
        Kind::Text | Kind::Output => t.bg,
        Kind::User | Kind::Code => t.raised,
        Kind::Added => t.added,
        Kind::Removed => t.removed,
    };
    let end = area.x + area.w;
    let (gutter, style) = line.kind.gutter();
    let gutter_bg = match line.kind {
        Kind::Added | Kind::Removed => t.bg,
        _ => bg,
    };
    let mut x = c.text(area.x, y, end, gutter, t.on(style, gutter_bg));
    if bg != t.bg {
        c.fill(Rect::new(x, y, end.saturating_sub(x), 1), Look::new(t.text, bg));
    }
    for (style, text) in &line.spans {
        x = c.text(x, y, end, text, t.on(*style, bg));
    }
}

const LOGO: [&str; 3] = [
    "█▀█ █▀▀ █▀█ █▀▀ █▀▀ █▀█ █ █▄ █ █▀▀",
    "█▀▀ █▀▀ █▀▄ █▀▀ █ █ █▀▄ █ █ ▀█ █▀▀",
    "▀   ▀▀▀ ▀ ▀ ▀▀▀ ▀▀▀ ▀ ▀ ▀ ▀  ▀ ▀▀▀",
];

/// The name in a gradient, centered. Returns the row after it.
pub fn logo(c: &mut Canvas, area: Rect, t: &Theme) -> usize {
    let w = width(LOGO[0]);
    if area.w < w {
        return area.y;
    }
    let left = area.x + (area.w - w) / 2;
    for (dy, row) in LOGO.iter().enumerate().take(area.h) {
        for (dx, ch) in row.chars().enumerate() {
            let color = t.accent.blend(t.accent2, dx as f32 / w as f32);
            let x = left + dx;
            c.text(x, area.y + dy, x + 1, ch.encode_utf8(&mut [0; 4]), Look::new(color, t.bg));
        }
    }
    area.y + LOGO.len()
}

fn centered(c: &mut Canvas, area: Rect, y: usize, line: &Line, t: &Theme) {
    let left = area.x + area.w.saturating_sub(width(&line.plain())) / 2;
    if y < area.y + area.h {
        draw_line(c, Rect { x: left, w: area.x + area.w - left, ..area }, y, line, t);
    }
}

fn welcome(c: &mut Canvas, area: Rect, app: &App, t: &Theme) {
    let tips = [
        ("Ask", "explain how this project is organized"),
        ("Fix", "run the tests and fix what fails"),
        ("Build", "add a --verbose flag and document it"),
    ];
    let notice = app.info.notice.as_deref().unwrap_or("");
    let notice: Vec<Line> = notice
        .lines()
        .flat_map(|l| Line::new(Style::Warn, l).wrap(area.w.min(72)))
        .collect();
    let height = 3 + 2 + 2 + tips.len() + if notice.is_empty() { 0 } else { notice.len() + 1 };
    let area = area.center(area.w, height);
    let mut y = logo(c, area, t) + 1;
    let tagline = Line::new(Style::Dim, "Fast agent, small footprint.");
    centered(c, area, y, &tagline, t);
    y += 2;
    let left = area.x + area.w.saturating_sub(46) / 2;
    for (verb, text) in tips {
        if y < area.y + area.h {
            let x = c.text(left, y, area.x + area.w, &format!("{verb:<7}"), t.look(Style::Accent));
            c.text(x, y, area.x + area.w, text, t.look(Style::Plain));
        }
        y += 1;
    }
    y += 1;
    for line in &notice {
        centered(c, area, y, line, t);
        y += 1;
    }
}

// ------------------------------------------------------------------ sidebar

fn sidebar(c: &mut Canvas, area: Rect, app: &App, t: &Theme) {
    let changes = (app.changes.len() + 2).clamp(3, 8);
    let (session, usage) = (7, 7);
    // On short windows the panels that matter least go first.
    let show_session = area.h >= session + usage + changes + 5;
    let show_changes = area.h >= usage + changes + 5;
    let mut rest = area;
    if show_session {
        let (top, r) = rest.top(session);
        session_panel(c, top, app, t);
        rest = r;
    }
    let (r, bottom) = rest.bottom(usage);
    usage_panel(c, bottom, app, t);
    rest = r;
    if show_changes {
        let (r, bottom) = rest.bottom(changes);
        changes_panel(c, bottom, app, t);
        rest = r;
    }
    activity_panel(c, rest, app, t);
}

/// "label ........ value"
fn pair(c: &mut Canvas, area: Rect, row: usize, label: &str, value: &str, look: Look, t: &Theme) {
    if row < area.h {
        let (y, end) = (area.y + row, area.x + area.w);
        let x = c.text(area.x, y, end, label, t.look(Style::Dim));
        c.text_right(x + 1, y, end, &ellipsis(value, end.saturating_sub(x + 1)), look);
    }
}

fn budget(c: &mut Canvas, area: Rect, row: usize, label: &str, used: usize, max: usize, t: &Theme) {
    let part = used as f32 / max.max(1) as f32;
    let color = match part {
        p if p >= 0.9 => t.bad,
        p if p >= 0.7 => t.warn,
        _ => t.accent2,
    };
    let look = Look::new(color, t.bg);
    let value = format!("{used}/{max}");
    pair(c, area, row, label, &value, look, t);
    let (from, to) = (area.x + 8, (area.x + area.w).saturating_sub(10));
    if row < area.h && from + 4 < to {
        let empty = Look::new(t.border, t.bg);
        c.gauge(from, area.y + row, to - from, part, look, empty);
    }
}

fn session_panel(c: &mut Canvas, area: Rect, app: &App, t: &Theme) {
    let inside = panel(c, area, "Session", t.accent2, t);
    let info = &app.info;
    pair(c, inside, 0, "provider", &info.provider, t.look(Style::Plain), t);
    let (sandbox, style) = if info.sandboxed {
        (info.sandbox.clone(), Style::Good)
    } else {
        ("none, asks you first".to_string(), Style::Warn)
    };
    pair(c, inside, 1, "sandbox", &sandbox, t.look(style), t);
    let id = info.session.as_deref().unwrap_or("not saved");
    pair(c, inside, 2, "id", id, t.look(Style::Dim), t);
    budget(c, inside, 3, "turns", app.turns, info.max_turns, t);
    budget(c, inside, 4, "tools", app.tool_calls, info.max_tool_calls, t);
}

fn activity_panel(c: &mut Canvas, area: Rect, app: &App, t: &Theme) {
    let title = "Activity";
    let inside = panel(c, area, title, t.accent2, t);
    let running = app.running_tools();
    if running > 0 {
        corner(c, area, title, &format!(" {running} running "), t.look(Style::Accent));
    }
    let end = inside.x + inside.w;
    let mut any = false;
    for (i, tool) in app.recent_tools().take(inside.h).enumerate() {
        any = true;
        let y = inside.y + i;
        let (mark, style, took) = match tool.state {
            ToolState::Running => (spinner(app), Style::Accent, clock(tool.started.elapsed())),
            ToolState::Done => ("✓", Style::Good, seconds(tool.took)),
            ToolState::Failed => ("✗", Style::Bad, seconds(tool.took)),
        };
        let stop = c.text_right(inside.x, y, end, &took, t.look(Style::Dim));
        let x = c.text(inside.x, y, stop, mark, t.look(style));
        let x = c.text(x + 1, y, stop, &tool.name, t.look(Style::Bold));
        let room = stop.saturating_sub(x + 2);
        c.text(x + 1, y, stop, &ellipsis(&tool.summary, room), t.look(Style::Dim));
    }
    if !any && inside.h > 0 {
        c.text(inside.x, inside.y, end, "no tools used yet", t.look(Style::Dim));
    }
}

fn changes_panel(c: &mut Canvas, area: Rect, app: &App, t: &Theme) {
    let title = "Changed files";
    let inside = panel(c, area, title, t.accent2, t);
    let end = inside.x + inside.w;
    if app.changes.is_empty() {
        c.text(inside.x, inside.y, end, "none", t.look(Style::Dim));
        return;
    }
    corner(c, area, title, &format!(" {} ", app.changes.len()), t.look(Style::Dim));
    for (i, change) in app.changes.iter().rev().take(inside.h).enumerate() {
        let y = inside.y + i;
        let removed = format!(" -{}", change.removed);
        let stop = c.text_right(inside.x, y, end, &removed, t.look(Style::Bad));
        let added = format!(" +{}", change.added);
        let stop = c.text_right(inside.x, y, stop, &added, t.look(Style::Good));
        let path = ellipsis_path(&change.path, stop - inside.x);
        c.text(inside.x, y, stop, &path, t.look(Style::Plain));
    }
}

fn usage_panel(c: &mut Canvas, area: Rect, app: &App, t: &Theme) {
    let inside = panel(c, area, "Usage", t.accent2, t);
    let plain = t.look(Style::Plain);
    pair(c, inside, 0, "context", &tokens(app.context), plain, t);
    let both = format!("{} in  {} out", tokens(app.usage.input_tokens), tokens(app.usage.output_tokens));
    pair(c, inside, 1, "total", &both, plain, t);
    let cached = app.usage.cache_read_tokens as f32 / app.usage.input_tokens.max(1) as f32;
    let percent = format!("{:.0}%", cached * 100.0);
    pair(c, inside, 2, "cached", &percent, t.look(Style::Good), t);
    let (from, to) = (inside.x + 8, (inside.x + inside.w).saturating_sub(6));
    if inside.h > 2 && from + 4 < to {
        let (full, empty) = (t.look(Style::Good), Look::new(t.border, t.bg));
        c.gauge(from, inside.y + 2, to - from, cached, full, empty);
    }
    let speed = app.speed.last().copied().unwrap_or(0);
    let speed = if app.phase() == Phase::Idle { 0 } else { speed };
    pair(c, inside, 3, "speed", &format!("{speed} chars/s"), plain, t);
    if inside.h > 4 {
        c.sparkline(inside.x, inside.y + 4, inside.w, &app.speed, t.look(Style::Accent));
    }
}

// ------------------------------------------------------------------- prompt

fn prompt_box(
    c: &mut Canvas,
    area: Rect,
    app: &App,
    input: &[String],
    at: (usize, usize),
    t: &Theme,
) -> Option<(usize, usize)> {
    let running = app.phase() != Phase::Idle;
    let (title, color) = if running {
        ("Steer the agent", t.accent2)
    } else {
        ("Prompt", t.accent)
    };
    let look = Look::new(color, t.bg);
    let inside = c.panel(area, title, look, look.bold());
    let end = inside.x + inside.w;
    let first = (at.0 + 1).saturating_sub(INPUT_ROWS);
    for (i, row) in input.iter().skip(first).take(inside.h).enumerate() {
        let mark = if first + i == 0 { "❯ " } else { "  " };
        let x = c.text(inside.x, inside.y + i, end, mark, look);
        c.text(x, inside.y + i, end, row, t.look(Style::Plain));
    }
    if input.iter().all(String::is_empty) && inside.h > 0 {
        let hint = if running {
            "Type to redirect the agent; it reads this after the current turn"
        } else {
            "Ask for anything, or type / for commands"
        };
        c.text(inside.x + 2, inside.y, end, hint, t.look(Style::Dim));
    }
    let (x, y) = (inside.x + 2 + at.1, inside.y + at.0 - first);
    (inside.h > 0 && x < area.x + area.w).then_some((x, y))
}

/// Keys as "key label" pairs, as many as fit.
fn hints(c: &mut Canvas, area: Rect, keys: &[(&str, &str)], t: &Theme) {
    let end = area.x + area.w;
    let mut x = area.x + 1;
    for (key, label) in keys {
        if x + width(key) + width(label) + 1 > end {
            break;
        }
        x = c.text(x, area.y, end, key, t.look(Style::Accent));
        x = c.text(x + 1, area.y, end, label, t.look(Style::Dim)) + 3;
    }
}

fn footer(c: &mut Canvas, area: Rect, app: &App, chrome: &Chrome) {
    let t = chrome.theme;
    let mut area = area;
    let notice = match (&app.retry, chrome.notice) {
        (_, Some(notice)) => notice.to_string(),
        (Some((_, reason)), _) => ellipsis(reason, area.w / 2),
        _ => String::new(),
    };
    if !notice.is_empty() {
        let end = area.x + area.w - 1;
        let start = c.text_right(area.x, area.y, end, &notice, t.look(Style::Warn));
        area.w = start.saturating_sub(area.x + 1);
    }
    let keys: &[(&str, &str)] = if app.phase() == Phase::Idle {
        &[
            ("enter", "send"),
            ("shift+enter", "new line"),
            ("/", "commands"),
            ("ctrl+o", "expand"),
            ("ctrl+y", "copy"),
            ("ctrl+t", "theme"),
            ("f1", "help"),
        ]
    } else {
        &[
            ("esc", "stop"),
            ("enter", "steer"),
            ("ctrl+o", "expand"),
            ("pgup", "scroll"),
            ("f1", "help"),
        ]
    };
    hints(c, area, keys, t);
}

// ------------------------------------------------------------------- popups

fn popup(c: &mut Canvas, area: Rect, title: &str, color: Color, t: &Theme) -> Rect {
    let look = Look::new(color, t.bg);
    c.panel(area, title, look, t.chip(color)).shrink(1, 0)
}

fn last_row(area: Rect) -> usize {
    (area.y + area.h).saturating_sub(1)
}

fn approval(c: &mut Canvas, app: &mut App, t: &Theme) {
    let Some(ask) = &mut app.approval else { return };
    let screen = c.area();
    let w = screen.w.saturating_sub(4).min(92);
    let rows: Vec<Line> = ask.detail.iter().flat_map(|l| l.wrap(w.saturating_sub(6))).collect();
    let max = (screen.h * 3 / 4).saturating_sub(6).max(1);
    let shown = rows.len().min(max);
    ask.scroll = ask.scroll.min(rows.len() - shown);

    let area = screen.center(w, shown + 6);
    let title = format!("Allow {}?", ask.tool);
    let inside = popup(c, area, &title, t.warn, t);
    let (list, bottom) = inside.shrink(0, 1).bottom(2);
    for (i, line) in rows[ask.scroll..].iter().take(list.h).enumerate() {
        draw_line(c, list, list.y + i, line, t);
    }
    if rows.len() > shown {
        // Never let a long call hide its tail silently.
        let below = rows.len().saturating_sub(ask.scroll + list.h);
        let text = format!(" {below} more rows below (up/down) ");
        let look = t.look(if below > 0 { Style::Bad } else { Style::Dim });
        c.text(area.x + 3, last_row(area), area.x + area.w.saturating_sub(1), &text, look);
    }
    let (y, end) = (bottom.y + 1, bottom.x + bottom.w);
    if ask.armed {
        let always = format!("always {}", ask.tool);
        let mut x = bottom.x;
        for (key, label, color) in [
            ("y", "allow once", t.good),
            ("a", always.as_str(), t.accent2),
            ("n", "refuse", t.bad),
            ("esc", "stop", t.dim),
        ] {
            x = c.text(x, y, end, &format!(" {key} "), t.chip(color));
            x = c.text(x + 1, y, end, label, t.look(Style::Plain)) + 3;
        }
    } else {
        c.text(bottom.x, y, end, "Pause typing to answer", t.look(Style::Dim));
    }
}

fn help(c: &mut Canvas, t: &Theme) {
    let area = c.area().center(78, KEYS.len() + 4);
    let inside = popup(c, area, "Keys", t.accent, t).shrink(0, 1);
    let end = inside.x + inside.w;
    for (i, (key, about)) in KEYS.iter().enumerate().take(inside.h) {
        let y = inside.y + i;
        c.text(inside.x, y, end, key, t.look(Style::Accent));
        c.text(inside.x + 21, y, end, about, t.look(Style::Plain));
    }
    let text = " any key closes ";
    let end = area.x + area.w.saturating_sub(1);
    c.text(area.x + 3, last_row(area), end, text, t.look(Style::Dim));
}

fn menu(c: &mut Canvas, above: Rect, commands: &[&Command], selected: usize, t: &Theme) {
    let h = (commands.len() + 2).min(above.h);
    let area = Rect::new(above.x + 1, above.y + above.h - h, above.w.min(56), h);
    let inside = panel(c, area, "Commands", t.accent, t);
    let end = inside.x + inside.w;
    for (i, command) in commands.iter().enumerate().take(inside.h) {
        let y = inside.y + i;
        let bg = if i == selected.min(commands.len() - 1) { t.raised } else { t.bg };
        c.fill(Rect::new(inside.x, y, inside.w, 1), Look::new(t.text, bg));
        c.text(inside.x + 1, y, end, command.name, t.on(Style::Accent, bg));
        c.text(inside.x + 13, y, end, command.about, t.on(Style::Dim, bg));
    }
}

/// The question asked before working in a folder for the first time.
pub fn trust(
    (w, h): (usize, usize),
    t: &Theme,
    folder: &str,
    remarks: &[Line],
    yes: bool,
) -> Canvas {
    let mut c = Canvas::new(w, h, t.look(Style::Plain));
    let text = "Peregrine can read, change and run files in this folder. Files here can also \
                instruct the agent. Continue only if you know where they come from.";
    let box_w = w.saturating_sub(4).min(74);
    let text_w = box_w.saturating_sub(6);
    let mut lines = Line::new(Style::Accent2, folder).wrap(text_w);
    lines.push(Line::default());
    lines.extend(Line::new(Style::Plain, text).wrap(text_w));
    for remark in remarks {
        lines.push(Line::default());
        lines.extend(remark.wrap(text_w));
    }
    let area = c.area().center(box_w, lines.len() + 7 + LOGO.len() + 1);
    let y = logo(&mut c, area, t) + 1;
    let area = Rect { y, h: (area.y + area.h).saturating_sub(y), ..area };
    let inside = popup(&mut c, area, "Do you trust this folder?", t.accent, t).shrink(0, 1);
    let (body, choices) = inside.bottom(2);
    for (i, line) in lines.iter().enumerate().take(body.h) {
        draw_line(&mut c, body, body.y + i, line, t);
    }
    for (i, (label, on)) in [("1  Yes, continue", yes), ("2  No, exit", !yes)].iter().enumerate() {
        if i >= choices.h {
            break;
        }
        let (y, end) = (choices.y + i, choices.x + choices.w);
        let bg = if *on { t.raised } else { t.bg };
        c.fill(Rect::new(choices.x, y, choices.w, 1), Look::new(t.text, bg));
        let mark = if *on { "❯ " } else { "  " };
        let x = c.text(choices.x, y, end, mark, t.on(Style::Accent, bg));
        c.text(x, y, end, label, t.on(if *on { Style::Bold } else { Style::Dim }, bg));
    }
    let foot = Rect::new(area.x, (area.y + area.h).min(h.saturating_sub(1)), area.w, 1);
    hints(&mut c, foot, &[("up/down", "choose"), ("enter", "confirm"), ("esc", "exit")], t);
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::Info;
    use crate::theme::THEMES;
    use peregrine_core::AgentEvent;
    use serde_json::json;

    fn chrome() -> Chrome {
        Chrome { theme: &THEMES[0], sidebar: true, help: false, menu: 0, notice: None }
    }

    fn busy_app() -> App {
        let mut app = App::new(Info {
            model: "模型".into(),
            cwd: "D:/项目/peregrine".into(),
            branch: Some("main".into()),
            max_turns: 50,
            max_tool_calls: 100,
            ..Info::default()
        });
        app.begin("修复测试 and explain");
        for i in 0..6 {
            app.apply(AgentEvent::ToolExecutionStart {
                id: format!("c{i}"),
                name: "bash".into(),
                args: json!({"command": "echo 你好 && cargo test --workspace"}),
            });
        }
        app
    }

    fn text(c: &Canvas) -> String {
        let w = c.area().w;
        c.cells()
            .chunks(w)
            .map(|row| row.iter().map(|c| c.ch).filter(|c| *c != '\0').collect::<String>() + "\n")
            .collect()
    }

    #[test]
    fn every_window_size_draws() {
        let mut editor = Editor::default();
        editor.insert("/h");
        for w in 1..130 {
            for h in [1, 2, 3, 5, 8, 13, 24, 40] {
                let mut app = busy_app();
                draw(&mut app, &editor, &chrome(), (w, h));
                let help = Chrome { help: true, ..chrome() };
                draw(&mut app, &Editor::default(), &help, (w, h));
                let (tx, _rx) = tokio::sync::oneshot::channel();
                app.ask("write".into(), &json!({"path": "a", "content": "字\n".repeat(99)}), tx);
                draw(&mut app, &editor, &chrome(), (w, h));
                draw(&mut App::new(Info::default()), &editor, &chrome(), (w, h));
                trust((w, h), &THEMES[2], "D:/项目", &[], true);
            }
        }
    }

    #[test]
    fn the_side_panels_need_a_wide_window() {
        let editor = Editor::default();
        let wide = text(&draw(&mut busy_app(), &editor, &chrome(), (120, 40)).0);
        for title in ["Conversation", "Session", "Activity", "Changed files", "Usage"] {
            assert!(wide.contains(title), "{title}");
        }
        assert!(wide.contains("6 running"));
        let narrow = text(&draw(&mut busy_app(), &editor, &chrome(), (80, 40)).0);
        assert!(narrow.contains("Conversation") && !narrow.contains("Activity"));
    }

    #[test]
    fn a_long_call_says_how_much_is_not_visible() {
        let mut app = busy_app();
        let (tx, _rx) = tokio::sync::oneshot::channel();
        app.ask("bash".into(), &json!({"command": "echo\n".repeat(60)}), tx);
        let shown = text(&draw(&mut app, &Editor::default(), &chrome(), (100, 30)).0);
        assert!(shown.contains("44 more rows below"), "{shown}");
    }

    #[test]
    fn commands_match_by_prefix() {
        assert_eq!(matching("/").len(), COMMANDS.len());
        assert_eq!(matching("/th")[0].name, "/theme");
        assert!(matching("/usr/bin is full").is_empty() && matching("hi").is_empty());
    }
}
