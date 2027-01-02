//! The drawing surface: a grid of cells, and the few shapes the UI needs.
//!
//! This is the idea at the heart of Ratatui, reduced to what is used here:
//! every frame is painted from scratch into a grid, and the terminal layer
//! sends only the cells that differ from the last one.

use unicode_width::UnicodeWidthChar;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Color(pub u8, pub u8, pub u8);

impl Color {
    /// `0xRRGGBB`
    pub const fn hex(rgb: u32) -> Self {
        Self((rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8)
    }

    /// The color `t` (0.0..=1.0) of the way to `other`.
    pub fn blend(self, other: Color, t: f32) -> Color {
        let mix = |a: u8, b: u8| (f32::from(a) + (f32::from(b) - f32::from(a)) * t) as u8;
        Color(
            mix(self.0, other.0),
            mix(self.1, other.1),
            mix(self.2, other.2),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Look {
    pub fg: Color,
    pub bg: Color,
    pub bold: bool,
}

impl Look {
    pub const fn new(fg: Color, bg: Color) -> Self {
        Self {
            fg,
            bg,
            bold: false,
        }
    }

    pub const fn bold(mut self) -> Self {
        self.bold = true;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cell {
    /// `'\0'` marks the right half of the wide character before it.
    pub ch: char,
    /// Combining marks drawn on top of `ch`; `'\0'` when unused.
    pub marks: [char; 2],
    pub look: Look,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Rect {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

impl Rect {
    pub fn new(x: usize, y: usize, w: usize, h: usize) -> Self {
        Self { x, y, w, h }
    }

    /// Cut `n` rows off the top: (cut, rest).
    pub fn top(self, n: usize) -> (Self, Self) {
        let n = n.min(self.h);
        (
            Self { h: n, ..self },
            Self {
                y: self.y + n,
                h: self.h - n,
                ..self
            },
        )
    }

    /// Cut `n` rows off the bottom: (rest, cut).
    pub fn bottom(self, n: usize) -> (Self, Self) {
        self.top(self.h - n.min(self.h))
    }

    /// Cut `n` columns off the right: (rest, cut).
    pub fn right(self, n: usize) -> (Self, Self) {
        let n = n.min(self.w);
        (
            Self {
                w: self.w - n,
                ..self
            },
            Self {
                x: self.x + self.w - n,
                w: n,
                ..self
            },
        )
    }

    /// Without `dx` columns and `dy` rows on each side.
    pub fn shrink(self, dx: usize, dy: usize) -> Self {
        Self {
            x: self.x + dx.min(self.w),
            y: self.y + dy.min(self.h),
            w: self.w.saturating_sub(2 * dx),
            h: self.h.saturating_sub(2 * dy),
        }
    }

    /// A box of at most this size in the middle.
    pub fn center(self, w: usize, h: usize) -> Self {
        let (w, h) = (w.min(self.w), h.min(self.h));
        Self {
            x: self.x + (self.w - w) / 2,
            y: self.y + (self.h - h) / 2,
            w,
            h,
        }
    }
}

pub struct Canvas {
    w: usize,
    h: usize,
    cells: Vec<Cell>,
}

impl Canvas {
    pub fn new(w: usize, h: usize, look: Look) -> Self {
        let blank = Cell {
            ch: ' ',
            marks: ['\0'; 2],
            look,
        };
        Self {
            w,
            h,
            cells: vec![blank; w * h],
        }
    }

    pub fn area(&self) -> Rect {
        Rect::new(0, 0, self.w, self.h)
    }

    pub fn cells(&self) -> &[Cell] {
        &self.cells
    }

    pub fn fill(&mut self, area: Rect, look: Look) {
        for y in area.y..(area.y + area.h).min(self.h) {
            for x in area.x..(area.x + area.w).min(self.w) {
                self.set(x, y, ' ', look);
            }
        }
    }

    /// Fade everything drawn so far toward `color`, to lift a popup off it.
    pub fn fade(&mut self, color: Color, t: f32) {
        for cell in &mut self.cells {
            cell.look.fg = cell.look.fg.blend(color, t);
            cell.look.bg = cell.look.bg.blend(color, t);
        }
    }

    fn set(&mut self, x: usize, y: usize, ch: char, look: Look) {
        let i = y * self.w + x;
        // Never leave half of a wide character behind.
        if self.cells[i].ch == '\0' && x > 0 {
            self.cells[i - 1].ch = ' ';
        }
        if x + 1 < self.w && self.cells[i + 1].ch == '\0' {
            self.cells[i + 1].ch = ' ';
        }
        self.cells[i] = Cell {
            ch,
            marks: ['\0'; 2],
            look,
        };
    }

    /// Write `text` in row `y` from column `x`, up to column `end` (not
    /// included). Returns the column after the last character.
    pub fn text(&mut self, x: usize, y: usize, end: usize, text: &str, look: Look) -> usize {
        let end = end.min(self.w);
        let (start, mut x) = (x, x);
        if y >= self.h {
            return x;
        }
        for c in text.chars() {
            match c.width() {
                Some(0) if x > start => {
                    // Joiners and variation selectors change the width of
                    // what they join in ways terminals disagree on.
                    if matches!(c, '\u{200b}'..='\u{200f}' | '\u{fe00}'..='\u{fe0f}') {
                        continue;
                    }
                    let mut i = y * self.w + x - 1;
                    if self.cells[i].ch == '\0' {
                        i -= 1;
                    }
                    if let Some(free) = self.cells[i].marks.iter_mut().find(|m| **m == '\0') {
                        *free = c;
                    }
                }
                Some(1) if x < end => {
                    self.set(x, y, c, look);
                    x += 1;
                }
                Some(2) if x + 1 < end => {
                    self.set(x, y, c, look);
                    self.set(x + 1, y, ' ', look);
                    self.cells[y * self.w + x + 1].ch = '\0';
                    x += 2;
                }
                Some(1 | 2) => break,
                _ => {}
            }
        }
        x
    }

    /// `text` ending at column `end` (not included), if it fits after `x`.
    /// Returns the column it starts at.
    pub fn text_right(&mut self, x: usize, y: usize, end: usize, text: &str, look: Look) -> usize {
        let width = crate::text::width(text);
        if x + width > end {
            return end;
        }
        self.text(end - width, y, end, text, look);
        end - width
    }

    /// A rounded box, filled with the border's background. Returns the
    /// inside, one column in from the border.
    pub fn panel(&mut self, area: Rect, title: &str, border: Look, title_look: Look) -> Rect {
        self.fill(area, border);
        if area.w < 4 || area.h < 2 {
            return Rect { h: 0, ..area };
        }
        let (right, bottom) = (area.x + area.w - 1, area.y + area.h - 1);
        let line = "─".repeat(area.w - 2);
        for (y, l, r) in [(area.y, "╭", "╮"), (bottom, "╰", "╯")] {
            self.text(area.x, y, right, l, border);
            self.text(area.x + 1, y, right, &line, border);
            self.text(right, y, right + 1, r, border);
        }
        for y in area.y + 1..bottom {
            self.text(area.x, y, right, "│", border);
            self.text(right, y, right + 1, "│", border);
        }
        if !title.is_empty() {
            self.text(area.x + 2, area.y, right - 1, &format!(" {title} "), title_look);
        }
        area.shrink(2, 1)
    }

    /// A horizontal bar, `part` (0.0..=1.0) of it filled.
    pub fn gauge(&mut self, x: usize, y: usize, w: usize, part: f32, full: Look, empty: Look) {
        let filled = (part.clamp(0.0, 1.0) * w as f32).round() as usize;
        self.text(x, y, x + w, &"━".repeat(filled), full);
        self.text(x + filled, y, x + w, &"━".repeat(w - filled), empty);
    }

    /// The newest values, one column each, scaled to the largest.
    pub fn sparkline(&mut self, x: usize, y: usize, w: usize, values: &[u32], look: Look) {
        const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
        let shown = &values[values.len().saturating_sub(w)..];
        let max = shown.iter().copied().max().unwrap_or(0).max(1);
        let bars: String = shown
            .iter()
            .map(|v| BARS[(u64::from(*v) * 7 / u64::from(max)) as usize])
            .collect();
        self.text(x + w - shown.len(), y, x + w, &bars, look);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const L: Look = Look::new(Color::hex(0xffffff), Color::hex(0));

    fn row(c: &Canvas, y: usize) -> String {
        c.cells[y * c.w..(y + 1) * c.w].iter().map(|c| c.ch).collect()
    }

    #[test]
    fn overwriting_half_a_wide_character_clears_the_other_half() {
        let mut c = Canvas::new(6, 1, L);
        c.text(0, 0, 6, "你好吗", L);
        assert_eq!(row(&c, 0), "你\0好\0吗\0");
        c.text(1, 0, 2, "x", L);
        assert_eq!(row(&c, 0), " x好\0吗\0");
        c.text(2, 0, 3, "y", L);
        assert_eq!(row(&c, 0), " xy 吗\0");
    }

    #[test]
    fn text_is_clipped_and_never_split_inside_a_character() {
        let mut c = Canvas::new(8, 1, L);
        assert_eq!(c.text(0, 0, 5, "你好吗", L), 4);
        assert_eq!(row(&c, 0), "你\0好\0    ");
        c.text(0, 5, 8, "outside", L);
        // A decomposed accent stays with its letter.
        assert_eq!(c.text(0, 0, 8, "e\u{301}x", L), 2);
        assert_eq!(c.cells[0].marks[0], '\u{301}');
    }

    #[test]
    fn tiny_areas_do_not_panic() {
        for w in 0..6 {
            for h in 0..4 {
                let mut c = Canvas::new(w, h, L);
                let area = c.area();
                let inside = c.panel(area, "title", L, L);
                c.text(inside.x, inside.y, inside.x + inside.w, "你好", L);
                c.gauge(0, 0, w, 0.5, L, L);
                c.sparkline(0, 0, w, &[1, 2, 3], L);
            }
        }
    }
}
