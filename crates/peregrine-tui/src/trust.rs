//! What the UI remembers between runs, and the question whether a folder is
//! to be trusted.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use serde::{Deserialize, Serialize};

use crate::term::{Depth, Terminal};
use crate::text::{Line, Style};
use crate::theme::{Theme, THEMES};
use crate::{view, Screen};

/// `~/.config/peregrine/tui.json`
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub theme: String,
    /// Folders the user trusts, with everything below them.
    pub trusted: Vec<PathBuf>,
}

impl Settings {
    fn path() -> Option<PathBuf> {
        peregrine_core::config_dir().map(|dir| dir.join("tui.json"))
    }

    /// A missing or damaged file means defaults: worst case, asking again.
    pub fn load() -> Self {
        Self::path()
            .and_then(|path| fs::read(path).ok())
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) -> io::Result<()> {
        let path = Self::path().ok_or_else(|| io::Error::other("no home directory"))?;
        fs::create_dir_all(path.parent().unwrap_or(Path::new(".")))?;
        // Written aside and renamed, so a crash cannot leave half a file.
        let new = path.with_extension(format!("{}.tmp", std::process::id()));
        fs::write(&new, serde_json::to_vec_pretty(self)?)?;
        fs::rename(new, path)
    }

    fn trusts(&self, folder: &Path) -> bool {
        self.trusted.iter().any(|t| folder.starts_with(t))
    }
}

/// Ask whether to work in `folder`, unless the user already said yes to it
/// or a folder above it. False means they said no.
pub fn confirm_trust(folder: &Path) -> io::Result<bool> {
    let folder = folder.canonicalize()?;
    let mut settings = Settings::load();
    if settings.trusts(&folder) {
        return Ok(true);
    }
    let theme = &THEMES[Theme::index(&settings.theme)];
    if !ask(&folder, theme)? {
        return Ok(false);
    }
    settings.trusted.push(folder);
    if let Err(e) = settings.save() {
        eprintln!("peregrine: cannot remember this answer: {e}");
    }
    Ok(true)
}

fn ask(folder: &Path, theme: &Theme) -> io::Result<bool> {
    let mut remarks = Vec::new();
    if let Some(branch) = git_branch(folder) {
        remarks.push(Line::new(Style::Dim, &format!("Git repository, branch {branch}.")));
    }
    let home = std::env::home_dir().and_then(|h| h.canonicalize().ok());
    if folder.parent().is_none() || home.is_some_and(|h| h.starts_with(folder)) {
        remarks.push(Line::new(
            Style::Warn,
            "This folder contains your whole home directory or drive. \
             Start in a project folder instead, if you can.",
        ));
    }

    let _screen = Screen::enter()?;
    let mut term = Terminal::new(io::stdout(), Depth::detect());
    let (w, h) = crossterm::terminal::size()?;
    let mut size = (w as usize, h as usize);
    let mut yes = true;
    loop {
        let canvas = view::trust(size, theme, &display_path(folder), &remarks, yes);
        term.show(canvas, None)?;
        match event::read()? {
            Event::Resize(w, h) => {
                let (w, h) = crossterm::terminal::size().unwrap_or((w, h));
                size = (w as usize, h as usize);
                term.invalidate();
            }
            Event::Key(key) if key.kind != KeyEventKind::Release => match key.code {
                KeyCode::Char('c' | 'd') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    return Ok(false)
                }
                KeyCode::Up | KeyCode::Down | KeyCode::Tab => yes = !yes,
                KeyCode::Char('1' | 'y') => return Ok(true),
                KeyCode::Char('2' | 'n') | KeyCode::Esc => return Ok(false),
                KeyCode::Enter => return Ok(yes),
                _ => {}
            },
            _ => {}
        }
    }
}

/// A path as people write it, without the `\\?\` Windows adds.
pub fn display_path(path: &Path) -> String {
    let path = path.to_string_lossy();
    path.strip_prefix(r"\\?\").unwrap_or(&path).to_string()
}

/// The checked-out branch, read from `.git/HEAD` without running git.
pub fn git_branch(folder: &Path) -> Option<String> {
    let dot_git = folder.ancestors().map(|d| d.join(".git")).find(|p| p.exists())?;
    let git_dir = if dot_git.is_file() {
        // A worktree or submodule: the file names the real directory.
        let text = fs::read_to_string(&dot_git).ok()?;
        dot_git.parent()?.join(text.strip_prefix("gitdir:")?.trim())
    } else {
        dot_git
    };
    let head = fs::read_to_string(git_dir.join("HEAD")).ok()?;
    let head = head.trim();
    Some(match head.strip_prefix("ref: refs/heads/") {
        Some(branch) => branch.to_string(),
        None => head.chars().take(8).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trust_covers_subfolders_but_not_lookalikes() {
        let settings = Settings {
            trusted: vec!["/work/app".into()],
            ..Settings::default()
        };
        assert!(settings.trusts(Path::new("/work/app")));
        assert!(settings.trusts(Path::new("/work/app/src")));
        assert!(!settings.trusts(Path::new("/work/app-evil")));
        assert!(!settings.trusts(Path::new("/work")));
    }

    #[test]
    fn branch_names_come_from_head() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(git_branch(&dir.path().join("none")), git_branch(dir.path()));
        let git = dir.path().join(".git");
        fs::create_dir(&git).unwrap();
        fs::write(git.join("HEAD"), "ref: refs/heads/feat/tui\n").unwrap();
        assert_eq!(git_branch(dir.path()).as_deref(), Some("feat/tui"));
        fs::write(git.join("HEAD"), "0123456789abcdef\n").unwrap();
        assert_eq!(git_branch(dir.path()).as_deref(), Some("01234567"));
    }
}
