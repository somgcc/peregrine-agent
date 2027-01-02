//! Peregrine terminal UI.
//!
//! Three independent parts, so a slow terminal can never slow the agent:
//!
//! * the **agent task** runs the loop and only ever try-sends its output;
//! * the **event task** empties the channel at full speed into [`app::App`];
//! * the **draw loop** paints the latest state, at most once per frame, and
//!   sleeps when nothing changed.

mod app;
pub mod canvas;
mod editor;
pub mod term;
pub mod text;
mod theme;
mod trust;
mod view;

use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, Once};
use std::time::{Duration, Instant};

use crossterm::event::{
    self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers, MouseEventKind,
};
use crossterm::{execute, terminal};
use peregrine_core::{
    Agent, AgentControl, AgentEvent, AgentOutcome, Hooks, Message, SessionLog,
};
use tokio::sync::{mpsc, oneshot, Notify};

use app::{App, Info, Phase};
use editor::Editor;
use term::{Depth, Terminal};
use theme::{Theme, THEMES};
use trust::Settings;
use view::Chrome;

pub use trust::confirm_trust;

/// Shortest time between two frames.
const FRAME: Duration = Duration::from_millis(16);
/// The event task keeps up with the agent; the room is for bursts.
const EVENT_CAPACITY: usize = 4096;
/// Quiet time after the last key before an approval accepts an answer.
const ARM_DELAY: Duration = Duration::from_millis(800);
/// How often a stop request is repeated until the run ends.
const STOP_RETRY: Duration = Duration::from_millis(50);
/// How long a notice, or the offer to quit, stands.
const NOTICE_TIME: Duration = Duration::from_secs(3);
/// Rows per notch of the mouse wheel.
const WHEEL: usize = 3;

pub struct TuiConfig {
    pub provider: String,
    pub model: String,
    pub sandbox: String,
    pub cwd: PathBuf,
    /// Allow guardrail asks without a prompt (a real sandbox is active).
    pub auto_allow: bool,
    /// Shown on the empty screen.
    pub notice: Option<String>,
    pub max_turns: usize,
    pub max_tool_calls: usize,
    pub log: Option<Arc<SessionLog>>,
    /// Transcript of a resumed session; empty for a new one.
    pub resumed: Vec<Message>,
}

/// True when there is a person at a terminal on both ends.
pub fn is_interactive() -> bool {
    io::stdin().is_terminal() && io::stdout().is_terminal()
}

/// State shared by the event task and the draw loop.
struct Shared {
    app: Mutex<App>,
    changed: Notify,
}

impl Shared {
    fn new(info: Info) -> Arc<Self> {
        Arc::new(Self {
            app: Mutex::new(App::new(info)),
            changed: Notify::new(),
        })
    }

    fn app(&self) -> MutexGuard<'_, App> {
        self.app.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Run the UI until the user quits. `build` makes the agent from the event
/// sender and hooks the UI needs.
pub async fn run(
    config: TuiConfig,
    build: impl FnOnce(mpsc::Sender<AgentEvent>, Hooks) -> Agent,
) -> io::Result<()> {
    let shared = Shared::new(Info {
        provider: config.provider,
        model: config.model,
        sandbox: config.sandbox,
        sandboxed: config.auto_allow,
        cwd: trust::display_path(&config.cwd),
        branch: trust::git_branch(&config.cwd),
        session: config.log.as_ref().map(|log| log.id().to_string()),
        notice: config.notice,
        max_turns: config.max_turns,
        max_tool_calls: config.max_tool_calls,
    });

    let (event_tx, event_rx) = mpsc::channel(EVENT_CAPACITY);
    let mut agent = build(event_tx, hooks(&shared, config.auto_allow));
    shared.app().replay(&config.resumed);
    if !config.resumed.is_empty() {
        agent.set_messages(config.resumed);
    } else if let Some(log) = &config.log {
        for msg in agent.messages() {
            log.append_message(&msg)?;
        }
    }

    let control = agent.control();
    let (prompt_tx, prompt_rx) = mpsc::unbounded_channel();
    let (done_tx, done_rx) = mpsc::channel(1);
    tokio::spawn(run_agent(agent, prompt_rx, done_tx, config.log.clone()));
    tokio::spawn(fold_events(
        shared.clone(),
        event_rx,
        done_rx,
        config.log.clone(),
    ));

    let screen = Screen::enter()?;
    let (w, h) = terminal::size()?;
    let theme = Theme::index(&Settings::load().theme);
    let term = Terminal::new(io::stdout(), Depth::detect());
    let mut ui = Ui::new(shared, control, prompt_tx, term, (w as usize, h as usize), theme);
    let result = ui.main_loop().await;
    drop(screen);
    if let Some(log) = &config.log {
        println!("Resume with: peregrine --session {}", log.id());
    }
    result
}

/// Result of [`headless`].
pub struct HeadlessRun {
    pub outcome: AgentOutcome,
    /// Wall time of the agent run alone.
    pub agent_time: Duration,
}

/// One prompt through the full event and draw pipeline, without a keyboard:
/// for measuring what the UI costs.
pub async fn headless(
    out: impl Write,
    build: impl FnOnce(mpsc::Sender<AgentEvent>, Hooks) -> Agent,
    prompt: &str,
) -> io::Result<HeadlessRun> {
    let shared = Shared::new(Info::default());
    let (event_tx, event_rx) = mpsc::channel(EVENT_CAPACITY);
    let mut agent = build(event_tx, hooks(&shared, true));
    let (done_tx, done_rx) = mpsc::channel(1);
    tokio::spawn(fold_events(shared.clone(), event_rx, done_rx, None));
    let control = agent.control();
    shared.app().begin(prompt);
    let prompt = prompt.to_string();
    let run = tokio::spawn(async move {
        let start = Instant::now();
        let outcome = agent.prompt(prompt).await.map_err(io::Error::other)?;
        let agent_time = start.elapsed();
        let _ = done_tx.send(outcome.clone()).await;
        Ok(HeadlessRun {
            outcome,
            agent_time,
        })
    });
    let term = Terminal::new(out, Depth::Full);
    let prompts = mpsc::unbounded_channel().0;
    let mut ui = Ui::new(shared, control, prompts, term, (160, 45), 0);
    while ui.shared.app().phase() != Phase::Idle {
        ui.draw()?;
        tokio::time::sleep(FRAME).await;
    }
    ui.draw()?;
    run.await.map_err(io::Error::other)?
}

/// Guardrail asks: allowed at once under a real sandbox, else put to the user.
fn hooks(shared: &Arc<Shared>, auto_allow: bool) -> Hooks {
    let shared = shared.clone();
    Hooks {
        approval: Some(Arc::new(move |tool, args| {
            let shared = shared.clone();
            Box::pin(async move {
                if auto_allow {
                    return true;
                }
                let (tx, rx) = oneshot::channel();
                shared.app().ask(tool, &args, tx);
                shared.changed.notify_one();
                rx.await.unwrap_or(false)
            })
        })),
        ..Hooks::default()
    }
}

/// Owns the agent: one run per prompt, transcript saved after each.
async fn run_agent(
    mut agent: Agent,
    mut prompts: mpsc::UnboundedReceiver<String>,
    done: mpsc::Sender<AgentOutcome>,
    log: Option<Arc<SessionLog>>,
) {
    while let Some(prompt) = prompts.recv().await {
        let before = agent.messages().len();
        let Ok(outcome) = agent.prompt(prompt).await else {
            continue; // AlreadyRunning: impossible, this task is the only runner
        };
        if let Some(log) = &log {
            for msg in agent.messages().iter().skip(before) {
                let _ = log.append_message(msg);
            }
        }
        if done.send(outcome).await.is_err() {
            return;
        }
    }
}

/// Move events from the channel into the app state as fast as they come.
async fn fold_events(
    shared: Arc<Shared>,
    mut events: mpsc::Receiver<AgentEvent>,
    mut done: mpsc::Receiver<AgentOutcome>,
    log: Option<Arc<SessionLog>>,
) {
    let mut batch = Vec::with_capacity(256);
    loop {
        let outcome = tokio::select! {
            biased;
            n = events.recv_many(&mut batch, 256) => {
                if n > 0 {
                    None
                } else {
                    // The agent is gone, but its last outcome may still be
                    // waiting; without it the UI would show a run forever.
                    match done.recv().await {
                        Some(outcome) => Some(outcome),
                        None => return,
                    }
                }
            }
            Some(outcome) = done.recv() => {
                // Everything the run emitted is already in the channel.
                while let Ok(event) = events.try_recv() {
                    batch.push(event);
                }
                Some(outcome)
            }
        };
        if let Some(log) = &log {
            // Deltas are skipped: the transcript has the full text, and one
            // disk write per token would be the slowest step in the loop.
            for event in batch.iter().filter(|e| !is_delta(e)) {
                let _ = log.append_event(event);
            }
        }
        {
            let mut app = shared.app();
            for event in batch.drain(..) {
                app.apply(event);
            }
            if let Some(outcome) = outcome {
                app.finish(&outcome);
            }
        }
        shared.changed.notify_one();
    }
}

fn is_delta(event: &AgentEvent) -> bool {
    matches!(
        event,
        AgentEvent::MessageUpdate { .. } | AgentEvent::ToolExecutionUpdate { .. }
    )
}

// ---------------------------------------------------------------- draw loop

struct Ui<W: Write> {
    shared: Arc<Shared>,
    control: Arc<AgentControl>,
    prompt_tx: mpsc::UnboundedSender<String>,
    editor: Editor,
    term: Terminal<W>,
    size: (usize, usize),
    chrome: Chrome,
    theme: usize,
    mouse: bool,
    last_key: Instant,
    quit_armed: bool,
    notice_at: Instant,
}

impl<W: Write> Ui<W> {
    fn new(
        shared: Arc<Shared>,
        control: Arc<AgentControl>,
        prompt_tx: mpsc::UnboundedSender<String>,
        term: Terminal<W>,
        size: (usize, usize),
        theme: usize,
    ) -> Self {
        Self {
            shared,
            control,
            prompt_tx,
            editor: Editor::default(),
            term,
            size,
            chrome: Chrome {
                theme: &THEMES[theme],
                sidebar: true,
                help: false,
                menu: 0,
                notice: None,
            },
            theme,
            mouse: true,
            last_key: Instant::now() - ARM_DELAY,
            quit_armed: false,
            notice_at: Instant::now(),
        }
    }

    async fn main_loop(&mut self) -> io::Result<()> {
        let mut input = spawn_input_thread();
        let mut dirty = true;
        let mut last_frame = Instant::now() - FRAME;
        loop {
            if self.shared.app().phase() == Phase::Stopping {
                // An abort that lands before the run has started is cleared
                // by its start, so repeat it until the run has ended.
                self.control.abort();
            }
            let wake = self.next_wake();
            tokio::select! {
                biased;
                _ = tokio::time::sleep_until((last_frame + FRAME).into()), if dirty => {
                    self.draw()?;
                    last_frame = Instant::now();
                    dirty = false;
                }
                batch = input.recv() => {
                    let Some(batch) = batch else {
                        return Ok(()); // the terminal is gone
                    };
                    for event in coalesce(batch, cfg!(windows)) {
                        if self.handle(event)? {
                            return self.shut_down().await;
                        }
                    }
                    dirty = true;
                }
                _ = self.shared.changed.notified() => dirty = true,
                _ = sleep_until(wake), if wake.is_some() => {
                    self.on_wake();
                    dirty = true;
                }
            }
        }
    }

    /// When the screen changes by itself: spinner and clocks, an approval
    /// arming, a notice expiring. `None` means sleep until something happens.
    fn next_wake(&self) -> Option<Instant> {
        let now = Instant::now();
        let app = self.shared.app();
        let clock = match app.phase() {
            Phase::Idle => None,
            Phase::Running => Some(now + view::SPIN),
            Phase::Stopping => Some(now + STOP_RETRY),
        };
        let arm = app
            .approval
            .as_ref()
            .filter(|a| !a.armed)
            .map(|_| self.last_key + ARM_DELAY);
        let notice = self.chrome.notice.map(|_| self.notice_at + NOTICE_TIME);
        [clock, arm, notice].into_iter().flatten().min()
    }

    fn on_wake(&mut self) {
        if self.last_key.elapsed() >= ARM_DELAY {
            if let Some(approval) = &mut self.shared.app().approval {
                approval.armed = true;
            }
        }
        if self.notice_at.elapsed() >= NOTICE_TIME {
            self.chrome.notice = None;
            self.quit_armed = false;
        }
    }

    fn draw(&mut self) -> io::Result<()> {
        let (canvas, cursor) = {
            let mut app = self.shared.app();
            app.tick();
            view::draw(&mut app, &self.editor, &self.chrome, self.size)
        }; // unlocked before the terminal, which may block, is written
        self.term.show(canvas, cursor)
    }

    fn notify(&mut self, text: &'static str) {
        self.chrome.notice = Some(text);
        self.notice_at = Instant::now();
    }

    /// Returns true to quit.
    fn handle(&mut self, event: Event) -> io::Result<bool> {
        match event {
            Event::Resize(w, h) => {
                // The classic Windows console reports its scroll buffer
                // here; ask for the window.
                let (w, h) = terminal::size().unwrap_or((w, h));
                self.size = (w as usize, h as usize);
                self.term.invalidate();
            }
            Event::Paste(text) => {
                self.last_key = Instant::now();
                self.editor
                    .insert(&text.replace("\r\n", "\n").replace('\r', "\n"));
            }
            Event::Mouse(mouse) => match mouse.kind {
                MouseEventKind::ScrollUp => self.scroll(WHEEL as isize),
                MouseEventKind::ScrollDown => self.scroll(-(WHEEL as isize)),
                _ => {}
            },
            Event::Key(key) => return self.key(key),
            _ => {}
        }
        Ok(false)
    }

    /// Scroll up by `rows` (down if negative): the open question, else the
    /// conversation. The next layout keeps the position in range.
    fn scroll(&mut self, rows: isize) {
        let mut app = self.shared.app();
        match &mut app.approval {
            Some(ask) => ask.scroll = ask.scroll.saturating_add_signed(-rows),
            None => app.scroll = app.scroll.saturating_add_signed(rows),
        }
    }

    fn key(&mut self, key: KeyEvent) -> io::Result<bool> {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        // AltGr arrives as Ctrl+Alt and types ordinary characters.
        let command = ctrl && !key.modifiers.contains(KeyModifiers::ALT);
        let page = self.size.1.saturating_sub(8).max(1) as isize;

        if std::mem::take(&mut self.chrome.help) {
            return Ok(false);
        }
        if !(command && key.code == KeyCode::Char('c')) && std::mem::take(&mut self.quit_armed) {
            self.chrome.notice = None;
        }
        let armed = self.shared.app().approval.as_ref().map(|a| a.armed);
        if armed.is_some() {
            match key.code {
                KeyCode::Up => {
                    self.scroll(1);
                    return Ok(false);
                }
                KeyCode::Down => {
                    self.scroll(-1);
                    return Ok(false);
                }
                _ => {}
            }
        }
        if armed == Some(true) && !ctrl {
            let mut app = self.shared.app();
            match key.code {
                KeyCode::Char('y') => app.answer(true, false),
                KeyCode::Char('a') => app.answer(true, true),
                KeyCode::Char('n') => app.answer(false, false),
                KeyCode::Esc => self.stop(&mut app),
                _ => {}
            }
            return Ok(false);
        }
        self.last_key = Instant::now();

        let menu = view::matching(self.editor.text());
        if !menu.is_empty() && !ctrl {
            let chosen = self.chrome.menu.min(menu.len() - 1);
            match key.code {
                KeyCode::Up => {
                    self.chrome.menu = (chosen + menu.len() - 1) % menu.len();
                    return Ok(false);
                }
                KeyCode::Down => {
                    self.chrome.menu = (chosen + 1) % menu.len();
                    return Ok(false);
                }
                KeyCode::Tab => {
                    self.editor.clear();
                    self.editor.insert(menu[chosen].name);
                    return Ok(false);
                }
                KeyCode::Enter => {
                    self.editor.clear();
                    self.chrome.menu = 0;
                    return self.command(menu[chosen].name);
                }
                KeyCode::Esc => {
                    self.editor.clear();
                    return Ok(false);
                }
                _ => self.chrome.menu = 0,
            }
        }

        match key.code {
            KeyCode::Char(c) if command => match c {
                'c' => {
                    if !self.editor.is_empty() {
                        self.editor.clear();
                    } else if self.quit_armed {
                        return Ok(true);
                    } else {
                        self.notify("press ctrl+c again to quit");
                        self.quit_armed = true;
                    }
                }
                'd' if self.editor.is_empty() => return Ok(true),
                'a' => self.editor.home(),
                'e' => self.editor.end(),
                'u' => self.editor.kill_to_start(),
                'w' => self.editor.kill_word(),
                'j' => self.editor.insert("\n"),
                'o' => return self.command("/expand"),
                'b' => return self.command("/sidebar"),
                't' => return self.command("/theme"),
                'y' => return self.command("/copy"),
                'l' => self.term.invalidate(),
                _ => {}
            },
            KeyCode::Char(c) => self.editor.insert(c.encode_utf8(&mut [0; 4])),
            KeyCode::Enter if key.modifiers.intersects(KeyModifiers::SHIFT | KeyModifiers::ALT) => {
                self.editor.insert("\n");
            }
            KeyCode::Enter => {
                if !self.editor.continue_line() {
                    self.submit();
                }
            }
            KeyCode::Backspace => self.editor.backspace(),
            KeyCode::Delete => self.editor.delete(),
            KeyCode::Left => self.editor.left(),
            KeyCode::Right => self.editor.right(),
            KeyCode::PageUp => self.scroll(page),
            KeyCode::PageDown => self.scroll(-page),
            KeyCode::Home if ctrl => self.shared.app().scroll = usize::MAX / 2,
            KeyCode::End if ctrl => self.shared.app().scroll = 0,
            KeyCode::Home => self.editor.home(),
            KeyCode::End => self.editor.end(),
            KeyCode::Up => self.editor.up(),
            KeyCode::Down => self.editor.down(),
            KeyCode::Esc => self.stop(&mut self.shared.app()),
            KeyCode::F(1) => self.chrome.help = true,
            KeyCode::F(2) => return self.command("/mouse"),
            _ => {}
        }
        Ok(false)
    }

    /// Returns true to quit.
    fn command(&mut self, name: &str) -> io::Result<bool> {
        match name {
            "/exit" => return Ok(true),
            "/help" => self.chrome.help = true,
            "/sidebar" => self.chrome.sidebar = !self.chrome.sidebar,
            "/expand" => {
                let mut app = self.shared.app();
                app.expanded = !app.expanded;
            }
            "/theme" => {
                self.theme = (self.theme + 1) % THEMES.len();
                self.chrome.theme = &THEMES[self.theme];
                let mut settings = Settings::load();
                settings.theme = self.chrome.theme.name.to_string();
                self.notify(match settings.save() {
                    Ok(()) => self.chrome.theme.name,
                    Err(_) => "the theme could not be saved",
                });
            }
            "/copy" => {
                let answer = self.shared.app().last_answer.clone();
                if answer.is_empty() {
                    self.notify("nothing to copy yet");
                } else {
                    // OSC 52: the terminal puts it on the clipboard, which
                    // also works over SSH.
                    let sequence = format!("\x1b]52;c;{}\x07", base64(answer.as_bytes()));
                    self.term.out_mut().write_all(sequence.as_bytes())?;
                    self.notify("last answer copied");
                }
            }
            "/mouse" => {
                self.mouse = !self.mouse;
                set_mouse(self.mouse);
                self.notify(if self.mouse {
                    "mouse: the wheel scrolls"
                } else {
                    "mouse: drag to select text"
                });
            }
            _ => {}
        }
        Ok(false)
    }

    fn stop(&self, app: &mut App) {
        if app.phase() != Phase::Idle {
            app.stop();
            self.control.abort();
        }
    }

    fn submit(&mut self) {
        if self.editor.text().trim().is_empty() {
            return;
        }
        let shared = self.shared.clone();
        let mut app = shared.app();
        match app.phase() {
            Phase::Idle => {
                let text = self.editor.submit();
                app.begin(&text);
                let _ = self.prompt_tx.send(text);
            }
            Phase::Running => {
                let text = self.editor.submit();
                app.steered(&text);
                self.control.steer(Message::user_text(text));
            }
            // Keep the text: the run is about to end.
            Phase::Stopping => {}
        }
    }

    /// Stop a run in flight and give it a moment to save its transcript.
    async fn shut_down(&mut self) -> io::Result<()> {
        let give_up = Instant::now() + Duration::from_secs(3);
        while self.shared.app().phase() != Phase::Idle && Instant::now() < give_up {
            self.stop(&mut self.shared.app());
            self.draw()?;
            tokio::time::sleep(STOP_RETRY).await;
        }
        Ok(())
    }
}

fn base64(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = (0..3).fold(0, |n, i| n << 8 | u32::from(*chunk.get(i).unwrap_or(&0)));
        for i in 0..4 {
            out.push(if i <= chunk.len() {
                DIGITS[(n >> (18 - 6 * i)) as usize & 63] as char
            } else {
                '='
            });
        }
    }
    out
}

async fn sleep_until(at: Option<Instant>) {
    if let Some(at) = at {
        tokio::time::sleep_until(at.into()).await;
    }
}

// -------------------------------------------------------------------- input

/// Read the keyboard on its own thread. It blocks in the OS, so waiting for
/// input costs no CPU. Events that arrive together are sent together.
fn spawn_input_thread() -> mpsc::UnboundedReceiver<Vec<Event>> {
    let (tx, rx) = mpsc::unbounded_channel();
    std::thread::spawn(move || {
        while let Ok(first) = event::read() {
            let mut batch = vec![first];
            while batch.len() < 4096 && event::poll(Duration::ZERO).unwrap_or(false) {
                match event::read() {
                    Ok(event) => batch.push(event),
                    Err(_) => break,
                }
            }
            if tx.send(batch).is_err() {
                return;
            }
        }
    });
    rx
}

/// Drop key releases, and turn a burst of typed text into one paste.
///
/// Windows delivers a paste as single key presses. Without this, the first
/// newline of a pasted snippet would submit half of it.
fn coalesce(batch: Vec<Event>, detect_paste: bool) -> Vec<Event> {
    let events: Vec<Event> = batch
        .into_iter()
        .filter(|e| !matches!(e, Event::Key(k) if k.kind == KeyEventKind::Release))
        .collect();
    let typed = |e: &Event| match e {
        Event::Key(k) if !k.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) => {
            match k.code {
                KeyCode::Char(c) => Some(c),
                KeyCode::Enter => Some('\n'),
                KeyCode::Tab => Some('\t'),
                _ => None,
            }
        }
        _ => None,
    };
    let text: Option<String> = events.iter().map(typed).collect();
    match text {
        Some(text) if detect_paste && text.chars().count() > 3 && text.contains('\n') => {
            vec![Event::Paste(text)]
        }
        _ => events,
    }
}

// ----------------------------------------------------------------- terminal

/// The terminal's second screen in raw mode, for as long as this lives. The
/// shell's screen comes back untouched on every way out.
struct Screen;

impl Screen {
    fn enter() -> io::Result<Self> {
        if !is_interactive() {
            return Err(io::Error::other(
                "the TUI needs an interactive terminal; use --print or --json in scripts",
            ));
        }
        #[cfg(windows)]
        if !crossterm::ansi_support::supports_ansi() {
            return Err(io::Error::other("this console does not support ANSI escapes"));
        }
        // A panic message printed on the second screen would vanish with it.
        static HOOK: Once = Once::new();
        HOOK.call_once(|| {
            let previous = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |info| {
                leave_screen();
                previous(info);
            }));
        });
        terminal::enable_raw_mode()?;
        let guard = Self;
        execute!(io::stdout(), terminal::EnterAlternateScreen, terminal::DisableLineWrap)?;
        let _ = execute!(io::stdout(), EnableBracketedPaste);
        set_mouse(true);
        Ok(guard)
    }
}

impl Drop for Screen {
    fn drop(&mut self) {
        leave_screen();
    }
}

fn leave_screen() {
    set_mouse(false);
    let _ = execute!(io::stdout(), DisableBracketedPaste);
    let _ = execute!(
        io::stdout(),
        terminal::EnableLineWrap,
        crossterm::cursor::Show,
        terminal::LeaveAlternateScreen
    );
    let _ = terminal::disable_raw_mode();
}

/// Receive the mouse wheel. While on, the terminal leaves selecting text to
/// shift+drag.
#[cfg(windows)]
fn set_mouse(on: bool) {
    let _ = if on {
        execute!(io::stdout(), event::EnableMouseCapture)
    } else {
        execute!(io::stdout(), event::DisableMouseCapture)
    };
}

/// Receive the mouse wheel. While on, the terminal leaves selecting text to
/// shift+drag. Buttons only: reports of every movement would be noise.
#[cfg(not(windows))]
fn set_mouse(on: bool) {
    let mode = if on { 'h' } else { 'l' };
    let _ = write!(io::stdout(), "\x1b[?1000{mode}\x1b[?1006{mode}");
    let _ = io::stdout().flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(text: &str) -> Vec<Event> {
        text.chars()
            .map(|c| match c {
                '\n' => KeyCode::Enter,
                c => KeyCode::Char(c),
            })
            .map(|code| Event::Key(KeyEvent::new(code, KeyModifiers::NONE)))
            .collect()
    }

    #[tokio::test]
    async fn an_outcome_survives_the_agent_that_sent_it() {
        let shared = Arc::new(Shared {
            app: Mutex::new(App::new(Info::default())),
            changed: Notify::new(),
        });
        shared.app().begin("go");
        let (event_tx, event_rx) = mpsc::channel(1);
        let (done_tx, done_rx) = mpsc::channel(1);
        let outcome = AgentOutcome {
            status: peregrine_core::RunStatus::Completed,
            usage: Default::default(),
            turns: 1,
            tool_calls: 0,
            dropped_events: 0,
        };
        done_tx.send(outcome).await.unwrap();
        drop((event_tx, done_tx));
        fold_events(shared.clone(), event_rx, done_rx, None).await;
        assert_eq!(shared.app().phase(), Phase::Idle);
    }

    #[test]
    fn base64_matches_the_standard() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64("foob你".as_bytes()), "Zm9vYuS9oA==");
    }

    #[test]
    fn a_burst_with_newlines_is_a_paste() {
        let out = coalesce(keys("fn a() {\n}\n"), true);
        assert_eq!(out, vec![Event::Paste("fn a() {\n}\n".into())]);
    }

    #[test]
    fn typing_is_not_a_paste() {
        assert_eq!(coalesce(keys("\n"), true).len(), 1);
        assert_eq!(coalesce(keys("ok\n"), true).len(), 3);
        assert_eq!(coalesce(keys("你好世界和平"), true).len(), 6);
        assert_eq!(coalesce(keys("long line\n"), false).len(), 10);
    }

    #[test]
    fn key_releases_are_ignored() {
        let release = KeyEvent {
            kind: KeyEventKind::Release,
            ..KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE)
        };
        assert!(coalesce(vec![Event::Key(release)], true).is_empty());
    }
}
