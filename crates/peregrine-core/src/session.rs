//! Sessions: append-only JSONL event log, one file per session
//! (`<timestamp>_<session_id>.jsonl`), header line
//! `{"type": "session", "data": {"version": 1, "id": ..., "cwd": ...}}`.
//!
//! The event log is the spine: session state, UI projections and recovery
//! all derive from replay. Resume = reload + replay. Fork/branch = a new
//! file sharing a prefix.

use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::agent::AgentEvent;
use crate::transcript::Message;

/// The header line of a session file. Serialized through `SessionEntry`,
/// which supplies the `"type": "session"` tag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionHeader {
    pub version: u32,
    pub id: String,
    pub cwd: String,
    pub created_at: u64,
}

impl SessionHeader {
    pub fn new(id: String, cwd: &Path) -> Self {
        Self {
            version: 1,
            id,
            cwd: cwd.to_string_lossy().into_owned(),
            created_at: unix_secs(),
        }
    }
}

pub fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// One line of a session file. Adjacently tagged: the outer `type` says
/// which entry this is, and `data` carries the payload — which may itself
/// be internally tagged (e.g. `AgentEvent`), so the two tags never collide.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum SessionEntry {
    Session(SessionHeader),
    Message(Message),
    Event(AgentEvent),
}

/// The result of replaying a session file.
#[derive(Debug, Default)]
pub struct ReplayedSession {
    pub header: Option<SessionHeader>,
    pub messages: Vec<Message>,
    pub events: Vec<AgentEvent>,
}

/// Append-only writer for one session file.
pub struct SessionLog {
    path: PathBuf,
    header: SessionHeader,
    file: Mutex<File>,
}

impl SessionLog {
    /// Create a new session file in `dir`. Returns the log and its header.
    pub fn create(dir: &Path, cwd: &Path) -> io::Result<(Self, SessionHeader)> {
        std::fs::create_dir_all(dir)?;
        let millis = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        // The counter keeps sessions created in the same millisecond apart.
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let id = format!("{millis:x}-{}-{n}", std::process::id());
        let filename = format!("{}_{id}.jsonl", unix_secs());
        let path = dir.join(filename);
        let header = SessionHeader::new(id, cwd);
        let mut file = OpenOptions::new()
            .create_new(true)
            .append(true)
            .open(&path)?;
        writeln!(file, "{}", serde_json::to_string(&SessionEntry::Session(header.clone()))?)?;
        file.flush()?;
        Ok((
            Self {
                path,
                header: header.clone(),
                file: Mutex::new(file),
            },
            header,
        ))
    }

    /// Open an existing session file for appending (resume). A line cut
    /// short by a crash is removed, so new entries start on a fresh line.
    pub fn open(path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        let whole = bytes.iter().rposition(|b| *b == b'\n').map_or(0, |i| i + 1);
        if whole < bytes.len() {
            OpenOptions::new().write(true).open(path)?.set_len(whole as u64)?;
        }
        let replayed = replay(path)?;
        let header = replayed.header.ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "session file has no header")
        })?;
        let file = OpenOptions::new().append(true).open(path)?;
        Ok(Self {
            path: path.to_path_buf(),
            header,
            file: Mutex::new(file),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn header(&self) -> &SessionHeader {
        &self.header
    }

    pub fn id(&self) -> &str {
        &self.header.id
    }

    pub fn append_message(&self, msg: &Message) -> io::Result<()> {
        self.append(&SessionEntry::Message(msg.clone()))
    }

    pub fn append_event(&self, event: &AgentEvent) -> io::Result<()> {
        self.append(&SessionEntry::Event(event.clone()))
    }

    fn append(&self, entry: &SessionEntry) -> io::Result<()> {
        let line = serde_json::to_string(entry)?;
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        writeln!(file, "{line}")?;
        file.flush()
    }
}

/// Replay a session file: header, messages and events in order. An
/// unfinished last line (the process died while writing it) is ignored.
pub fn replay(path: &Path) -> io::Result<ReplayedSession> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut out = ReplayedSession::default();
    let mut line = Vec::new();
    for n in 1.. {
        line.clear();
        if reader.read_until(b'\n', &mut line)? == 0 || !line.ends_with(b"\n") {
            break;
        }
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let entry: SessionEntry = serde_json::from_slice(&line).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("session line {n}: {e}"),
            )
        })?;
        match entry {
            SessionEntry::Session(h) => out.header = Some(h),
            SessionEntry::Message(m) => out.messages.push(m),
            SessionEntry::Event(e) => out.events.push(e),
        }
    }
    Ok(out)
}

/// Peregrine's per-user directory: `~/.config/peregrine`. The home directory
/// is `HOME`, or `USERPROFILE` where that is unset (stock Windows).
pub fn config_dir() -> Option<PathBuf> {
    ["HOME", "USERPROFILE"]
        .iter()
        .filter_map(std::env::var_os)
        .find(|v| !v.is_empty())
        .map(|home| PathBuf::from(home).join(".config").join("peregrine"))
}

/// Default session directory: `~/.config/peregrine/sessions`.
pub fn default_session_dir() -> Option<PathBuf> {
    config_dir().map(|dir| dir.join("sessions"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::AgentEvent;

    #[test]
    fn create_append_replay_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "peregrine-session-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let cwd = Path::new("/tmp");
        let (log, header) = SessionLog::create(&dir, cwd).unwrap();
        log.append_message(&Message::user_text("hello")).unwrap();
        log.append_event(&AgentEvent::AgentStart {
            model: "mock-1".into(),
        })
        .unwrap();
        log.append_message(&Message::assistant_text("hi")).unwrap();
        drop(log);

        let replayed = replay(&dir.join(format!("{}_{}.jsonl", header.created_at, header.id)))
            .unwrap();
        assert_eq!(replayed.header.as_ref().unwrap().id, header.id);
        assert_eq!(replayed.messages.len(), 2);
        assert_eq!(replayed.messages[0].text().as_deref(), Some("hello"));
        assert_eq!(replayed.events.len(), 1);
        assert!(matches!(
            replayed.events[0],
            AgentEvent::AgentStart { .. }
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sessions_created_together_do_not_collide() {
        let dir = std::env::temp_dir().join(format!("peregrine-session-test3-{}", std::process::id()));
        for _ in 0..50 {
            SessionLog::create(&dir, Path::new("/tmp")).unwrap();
        }
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 50);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_line_cut_short_by_a_crash_is_dropped() {
        let dir = std::env::temp_dir().join(format!("peregrine-session-test4-{}", std::process::id()));
        let (log, _) = SessionLog::create(&dir, Path::new("/tmp")).unwrap();
        log.append_message(&Message::user_text("你好")).unwrap();
        let path = log.path().to_path_buf();
        drop(log);
        // Cut inside a multi-byte character.
        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        file.write_all(b"{\"type\":\"message\",\"da\xe4\xbd").unwrap();
        drop(file);
        assert_eq!(replay(&path).unwrap().messages.len(), 1);
        let log = SessionLog::open(&path).unwrap();
        log.append_message(&Message::user_text("next")).unwrap();
        assert_eq!(replay(&path).unwrap().messages.len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_appends_to_existing_session() {
        let dir = std::env::temp_dir().join(format!(
            "peregrine-session-test2-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let (log, header) = SessionLog::create(&dir, Path::new("/tmp")).unwrap();
        let path = log.path().to_path_buf();
        drop(log);
        let log = SessionLog::open(&path).unwrap();
        assert_eq!(log.id(), header.id);
        log.append_message(&Message::user_text("again")).unwrap();
        drop(log);
        let replayed = replay(&path).unwrap();
        assert_eq!(replayed.messages.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
