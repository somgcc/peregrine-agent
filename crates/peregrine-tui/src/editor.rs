//! The prompt editor: multi-line text, a cursor, and in-memory history.

use crate::text::{width, wrap};

#[derive(Debug, Default)]
pub struct Editor {
    text: String,
    /// Byte offset, always on a character boundary.
    at: usize,
    history: Vec<String>,
    /// Which history entry is shown, and the draft it replaced.
    browsing: Option<(usize, String)>,
}

impl Editor {
    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn insert(&mut self, s: &str) {
        self.text.insert_str(self.at, s);
        self.at += s.len();
    }

    /// Replace a trailing backslash with a newline. False if there is none.
    pub fn continue_line(&mut self) -> bool {
        if !self.text[..self.at].ends_with('\\') {
            return false;
        }
        self.backspace();
        self.insert("\n");
        true
    }

    pub fn backspace(&mut self) {
        if let Some(c) = self.text[..self.at].chars().next_back() {
            self.at -= c.len_utf8();
            self.text.remove(self.at);
        }
    }

    pub fn delete(&mut self) {
        if self.at < self.text.len() {
            self.text.remove(self.at);
        }
    }

    pub fn left(&mut self) {
        if let Some(c) = self.text[..self.at].chars().next_back() {
            self.at -= c.len_utf8();
        }
    }

    pub fn right(&mut self) {
        if let Some(c) = self.text[self.at..].chars().next() {
            self.at += c.len_utf8();
        }
    }

    fn line_start(&self) -> usize {
        self.text[..self.at].rfind('\n').map_or(0, |i| i + 1)
    }

    fn line_end(&self) -> usize {
        self.text[self.at..]
            .find('\n')
            .map_or(self.text.len(), |i| self.at + i)
    }

    pub fn home(&mut self) {
        self.at = self.line_start();
    }

    pub fn end(&mut self) {
        self.at = self.line_end();
    }

    pub fn kill_to_start(&mut self) {
        let start = self.line_start();
        self.text.replace_range(start..self.at, "");
        self.at = start;
    }

    pub fn kill_word(&mut self) {
        let before = self.text[..self.at].trim_end();
        let start = before
            .char_indices()
            .rev()
            .find(|(_, c)| c.is_whitespace())
            .map_or(0, |(i, c)| i + c.len_utf8());
        self.text.replace_range(start..self.at, "");
        self.at = start;
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.at = 0;
        self.browsing = None;
    }

    /// Take the prompt and remember it in the history.
    pub fn submit(&mut self) -> String {
        let text = std::mem::take(&mut self.text);
        self.clear();
        if !text.trim().is_empty() && self.history.last() != Some(&text) {
            self.history.push(text.clone());
        }
        text
    }

    /// Up: previous line of the prompt, or the previous history entry.
    pub fn up(&mut self) {
        let start = self.line_start();
        if start > 0 {
            let col = self.text[start..self.at].chars().count();
            self.at = start - 1;
            self.seek_column(col);
            return;
        }
        let next = match &self.browsing {
            Some((i, _)) => i.checked_sub(1),
            None => self.history.len().checked_sub(1),
        };
        if let Some(i) = next {
            let draft = match self.browsing.take() {
                Some((_, draft)) => draft,
                None => std::mem::take(&mut self.text),
            };
            self.text = self.history[i].clone();
            self.at = self.text.len();
            self.browsing = Some((i, draft));
        }
    }

    /// Down: next line of the prompt, or the next history entry.
    pub fn down(&mut self) {
        let end = self.line_end();
        if end < self.text.len() {
            let col = self.text[self.line_start()..self.at].chars().count();
            self.at = end + 1;
            self.seek_column(col);
            return;
        }
        if let Some((i, draft)) = self.browsing.take() {
            match self.history.get(i + 1) {
                Some(entry) => {
                    self.text = entry.clone();
                    self.browsing = Some((i + 1, draft));
                }
                None => self.text = draft,
            }
            self.at = self.text.len();
        }
    }

    /// Move to character `col` of the line the cursor is on.
    fn seek_column(&mut self, col: usize) {
        let (start, end) = (self.line_start(), self.line_end());
        self.at = self.text[start..end]
            .char_indices()
            .nth(col)
            .map_or(end, |(i, _)| start + i);
    }

    /// Rows wrapped to `cols`, and the cursor's (row, column) among them.
    pub fn layout(&self, cols: usize) -> (Vec<String>, (usize, usize)) {
        let cols = cols.max(2);
        let mut rows = Vec::new();
        let mut cursor = (0, 0);
        let mut offset = 0;
        for line in self.text.split('\n') {
            let first = rows.len();
            rows.extend(wrap(line, cols).into_iter().map(str::to_string));
            if (offset..=offset + line.len()).contains(&self.at) {
                let before = wrap(&line[..self.at - offset], cols);
                let col = width(before[before.len() - 1]);
                cursor = (first + before.len() - 1, col);
                if col >= cols {
                    // Exactly full: the next character starts a new row.
                    cursor = (cursor.0 + 1, 0);
                    if cursor.0 == rows.len() {
                        rows.push(String::new());
                    }
                }
            }
            offset += line.len() + 1;
        }
        (rows, cursor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edits_wide_text_on_character_boundaries() {
        let mut e = Editor::default();
        e.insert("修复测试");
        e.left();
        e.backspace();
        assert_eq!(e.text(), "修复试");
        e.insert("x");
        assert_eq!(e.layout(80).1, (0, 5));
        e.home();
        e.delete();
        assert_eq!(e.text(), "复x试");
    }

    #[test]
    fn layout_places_the_cursor_on_the_wrapped_row() {
        let mut e = Editor::default();
        e.insert("abcd");
        assert_eq!(e.layout(4), (vec!["abcd".into(), String::new()], (1, 0)));
        e.insert("ef\ngh");
        assert_eq!(
            e.layout(4),
            (vec!["abcd".into(), "ef".into(), "gh".into()], (2, 2))
        );
    }

    #[test]
    fn history_restores_the_draft() {
        let mut e = Editor::default();
        e.insert("one");
        e.submit();
        e.insert("two");
        e.submit();
        e.insert("draft");
        e.up();
        e.up();
        e.up();
        assert_eq!(e.text(), "one");
        e.down();
        e.down();
        assert_eq!(e.text(), "draft");
    }

    #[test]
    fn up_and_down_move_between_lines_first() {
        let mut e = Editor::default();
        e.insert("abc\nde");
        e.up();
        e.insert("X");
        assert_eq!(e.text(), "abXc\nde");
        e.down();
        assert_eq!(e.layout(10).1, (1, 2));
    }

    #[test]
    fn backslash_continues_the_line() {
        let mut e = Editor::default();
        e.insert("a\\");
        assert!(e.continue_line());
        assert_eq!(e.text(), "a\n");
        assert!(!e.continue_line());
    }

    #[test]
    fn kill_word_and_line() {
        let mut e = Editor::default();
        e.insert("cargo test  ");
        e.kill_word();
        assert_eq!(e.text(), "cargo ");
        e.kill_to_start();
        assert!(e.is_empty());
    }
}
