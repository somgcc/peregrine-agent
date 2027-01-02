//! From canvas to terminal: compare with the last frame, send the changes.

use std::fmt::Write as _;
use std::io::{self, Write};

use unicode_width::UnicodeWidthChar;

use crate::canvas::{Canvas, Color, Look};

/// How many colors the terminal can show.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Depth {
    Full,
    Palette256,
    /// `NO_COLOR`: structure and bold only.
    None,
}

impl Depth {
    pub fn detect() -> Self {
        let var = |name| std::env::var(name).unwrap_or_default();
        if !var("NO_COLOR").is_empty() {
            Depth::None
        } else if cfg!(windows)
            || matches!(var("COLORTERM").as_str(), "truecolor" | "24bit")
            || var("TERM").contains("direct")
        {
            Depth::Full
        } else {
            Depth::Palette256
        }
    }
}

pub struct Terminal<W: Write> {
    out: W,
    depth: Depth,
    /// What is on screen; `None` when that is unknown.
    shown: Option<Canvas>,
    cursor: Option<(usize, usize)>,
}

impl<W: Write> Terminal<W> {
    pub fn new(out: W, depth: Depth) -> Self {
        Self {
            out,
            depth,
            shown: None,
            cursor: None,
        }
    }

    pub fn out_mut(&mut self) -> &mut W {
        &mut self.out
    }

    /// Repaint everything next time.
    pub fn invalidate(&mut self) {
        self.shown = None;
    }

    /// Show `next`, with the text cursor at `cursor` (hidden if `None`).
    /// Writes nothing when nothing changed.
    pub fn show(&mut self, next: Canvas, cursor: Option<(usize, usize)>) -> io::Result<()> {
        let area = next.area();
        let old = self.shown.take().filter(|c| c.area() == area);
        // Synchronized output: terminals that support it show the frame in
        // one step; the others ignore the sequence.
        let mut buf = String::from("\x1b[?2026h\x1b[?25l");
        let start = buf.len();
        if old.is_none() {
            buf.push_str("\x1b[0m\x1b[2J");
        }
        let mut look: Option<Look> = None;
        // Where the terminal's cursor is, when that is certain.
        let mut at: Option<(usize, usize)> = None;
        for (i, cell) in next.cells().iter().enumerate() {
            let (x, y) = (i % area.w, i / area.w);
            if cell.ch == '\0' || old.as_ref().is_some_and(|o| o.cells()[i] == *cell) {
                continue;
            }
            if at != Some((x, y)) {
                let _ = match at {
                    Some((_, row)) if row == y => write!(buf, "\x1b[{}G", x + 1),
                    _ => write!(buf, "\x1b[{};{}H", y + 1, x + 1),
                };
            }
            if look != Some(cell.look) {
                self.push_look(&mut buf, cell.look);
                look = Some(cell.look);
            }
            buf.push(cell.ch);
            buf.extend(cell.marks.iter().filter(|m| **m != '\0'));
            // Some terminals draw box lines and symbols two columns wide in
            // Chinese locales. After those, position the cursor explicitly.
            let certain = cell.ch.width() == cell.ch.width_cjk() && cell.marks[0] == '\0';
            let width = cell.ch.width().unwrap_or(1);
            at = Some(if certain { (x + width, y) } else { (usize::MAX, y) });
        }
        if buf.len() == start && cursor == self.cursor {
            self.shown = Some(next);
            return Ok(());
        }
        if let Some((x, y)) = cursor {
            let _ = write!(buf, "\x1b[{};{}H\x1b[?25h", y + 1, x + 1);
        }
        buf.push_str("\x1b[?2026l");
        self.shown = Some(next);
        self.cursor = cursor;
        self.out.write_all(buf.as_bytes())?;
        self.out.flush()
    }

    fn push_look(&self, buf: &mut String, look: Look) {
        buf.push_str(if look.bold { "\x1b[0;1" } else { "\x1b[0" });
        for (code, Color(r, g, b)) in [(38, look.fg), (48, look.bg)] {
            let _ = match self.depth {
                Depth::Full => write!(buf, ";{code};2;{r};{g};{b}"),
                Depth::Palette256 => write!(buf, ";{code};5;{}", nearest_256(r, g, b)),
                Depth::None => Ok(()),
            };
        }
        buf.push('m');
    }
}

/// The closest entry of the xterm palette: its 6x6x6 cube or its grays.
fn nearest_256(r: u8, g: u8, b: u8) -> u8 {
    const STEPS: [i32; 6] = [0, 95, 135, 175, 215, 255];
    let rgb = [r, g, b].map(i32::from);
    let distance = |c: [i32; 3]| -> i32 { (0..3).map(|i| (c[i] - rgb[i]).pow(2)).sum() };
    let cube = rgb.map(|v| (0..6).min_by_key(|i| (STEPS[*i] - v).abs()).unwrap_or(0));
    let gray = ((rgb.iter().sum::<i32>() / 3 - 3) / 10).clamp(0, 23);
    if distance([8 + 10 * gray; 3]) < distance(cube.map(|i| STEPS[i])) {
        232 + gray as u8
    } else {
        (16 + 36 * cube[0] + 6 * cube[1] + cube[2]) as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palette_mapping_hits_known_entries() {
        assert_eq!(nearest_256(0, 0, 0), 16);
        assert_eq!(nearest_256(255, 255, 255), 231);
        assert_eq!(nearest_256(255, 0, 0), 196);
        assert_eq!(nearest_256(18, 21, 28), 233);
    }
}
