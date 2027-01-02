//! Text primitives: styled lines, display width, wrapping, sanitizing.
//!
//! Everything the model or a tool prints is untrusted. It passes through
//! [`sanitize`] before it reaches the terminal, so it cannot move the cursor,
//! recolor the UI, or retitle the window.

use unicode_width::UnicodeWidthChar;

/// What a piece of text means. The theme decides how that looks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Style {
    Plain,
    Dim,
    Bold,
    Heading,
    Accent,
    Accent2,
    Good,
    Bad,
    Warn,
    Code,
}

/// What a whole line is: decides its gutter and background.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Kind {
    #[default]
    Text,
    /// Something the user said.
    User,
    /// A line of a code block.
    Code,
    /// A line of tool output.
    Output,
    Added,
    Removed,
}

impl Kind {
    pub fn gutter(self) -> (&'static str, Style) {
        match self {
            Kind::Text => ("", Style::Plain),
            Kind::User => ("▌ ", Style::Accent),
            Kind::Code => (" ", Style::Dim),
            Kind::Output => ("  │ ", Style::Dim),
            Kind::Added => ("  │ ", Style::Good),
            Kind::Removed => ("  │ ", Style::Bad),
        }
    }
}

/// One line of styled text. Never contains a newline or a control character.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Line {
    pub kind: Kind,
    pub spans: Vec<(Style, String)>,
    /// Columns to indent the rows this line wraps onto.
    pub hang: usize,
}

impl Line {
    pub fn new(style: Style, text: &str) -> Self {
        Self::default().with(style, text)
    }

    pub fn of(kind: Kind, style: Style, text: &str) -> Self {
        Self {
            kind,
            ..Self::new(style, text)
        }
    }

    /// Append a span. The text is sanitized here, so no caller can forget to.
    pub fn with(mut self, style: Style, text: &str) -> Self {
        let text = sanitize(text);
        if !text.is_empty() {
            self.spans.push((style, text));
        }
        self
    }

    pub fn plain(&self) -> String {
        self.spans.iter().map(|(_, t)| t.as_str()).collect()
    }

    /// Break into rows of at most `width` columns, gutter included. Prose
    /// breaks between words; code and output break anywhere, because their
    /// spacing means something.
    pub fn wrap(&self, width: usize) -> Vec<Line> {
        let max = width.saturating_sub(self::width(self.kind.gutter().0)).max(2);
        let prose = matches!(self.kind, Kind::Text | Kind::User);
        let hang = self.hang.min(max / 2).min(max - 2);
        let mut rows: Vec<Vec<(Style, char)>> = vec![Vec::new()];
        let mut used = 0;
        // Where the current row may be broken, if anywhere.
        let mut break_at = None;
        let mut previous = None;
        for (style, c) in self
            .spans
            .iter()
            .flat_map(|(s, t)| t.chars().map(move |c| (*s, c)))
        {
            let w = c.width().unwrap_or(0);
            let row = rows.last_mut().expect("never empty");
            if prose && may_break(previous, c) {
                break_at = Some(row.len());
            }
            previous = Some(c);
            if used + w > max {
                if prose && c == ' ' {
                    continue; // the space the line breaks at
                }
                let at = break_at.take().filter(|at| *at > 0).unwrap_or(row.len());
                let mut next = vec![(Style::Plain, ' '); hang];
                next.extend(row.drain(at..));
                while prose && row.last().is_some_and(|(_, c)| *c == ' ') {
                    row.pop();
                }
                used = next.iter().map(|(_, c)| c.width().unwrap_or(0)).sum();
                rows.push(next);
            }
            used += w;
            rows.last_mut().expect("never empty").push((style, c));
        }
        rows.into_iter()
            .map(|row| {
                let mut spans: Vec<(Style, String)> = Vec::new();
                for (style, c) in row {
                    match spans.last_mut() {
                        Some((s, text)) if *s == style => text.push(c),
                        _ => spans.push((style, c.to_string())),
                    }
                }
                Line {
                    kind: self.kind,
                    spans,
                    hang: 0,
                }
            })
            .collect()
    }
}

/// May a line end between these two characters?
fn may_break(before: Option<char>, after: char) -> bool {
    let wide = |c: char| c.width() == Some(2);
    // Closing punctuation never starts a line, opening never ends one.
    if "，。、；：？！）】》」』”’,.;:?!)]}".contains(after) {
        return false;
    }
    before.is_some_and(|b| {
        b == ' ' && after != ' ' || (wide(b) || wide(after)) && !"（【《「『“‘([{".contains(b)
    })
}

pub fn width(s: &str) -> usize {
    s.chars().map(|c| c.width().unwrap_or(0)).sum()
}

/// Byte length of the longest prefix of `s` that fits in `max` columns.
fn fit(s: &str, max: usize) -> usize {
    let mut used = 0;
    for (i, c) in s.char_indices() {
        used += c.width().unwrap_or(0);
        if used > max {
            return i;
        }
    }
    s.len()
}

/// Shorten to `max` columns, with an ellipsis if anything was cut.
pub fn ellipsis(s: &str, max: usize) -> String {
    if width(s) <= max {
        return s.to_string();
    }
    format!("{}..", &s[..fit(s, max.saturating_sub(2))])
}

/// Shorten a path from the left, keeping the file name.
pub fn ellipsis_path(s: &str, max: usize) -> String {
    let mut rest = s;
    while width(rest) + 2 > max {
        let Some(c) = rest.chars().next() else { break };
        rest = &rest[c.len_utf8()..];
    }
    if width(s) <= max {
        s.to_string()
    } else {
        format!("..{rest}")
    }
}

/// Hard-wrap to `max` columns. Always returns at least one row.
pub fn wrap(s: &str, max: usize) -> Vec<&str> {
    let max = max.max(2); // a wide character must always fit
    let mut rows = Vec::new();
    let mut rest = s;
    loop {
        let end = fit(rest, max);
        rows.push(&rest[..end]);
        rest = &rest[end..];
        if rest.is_empty() {
            return rows;
        }
    }
}

/// Drop escape sequences, control characters and bidi overrides; expand tabs.
pub fn sanitize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '\x1b' => match it.next() {
                // CSI: parameters, then one final byte.
                Some('[') => {
                    for c in it.by_ref() {
                        if ('\x40'..='\x7e').contains(&c) {
                            break;
                        }
                    }
                }
                // OSC, DCS, APC, PM, SOS: text up to BEL or ESC \.
                Some(']' | 'P' | '_' | '^' | 'X') => {
                    while let Some(c) = it.next() {
                        if c == '\x07' {
                            break;
                        }
                        if c == '\x1b' {
                            it.next_if_eq(&'\\');
                            break;
                        }
                    }
                }
                _ => {}
            },
            '\t' => out.push_str("    "),
            '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}' => {}
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

/// Light, line-based Markdown: fences, headings, lists, quotes, **bold** and
/// `code`. Being line-based is what lets a finished line be laid out once
/// and never touched again.
pub fn markdown(line: &str, in_fence: &mut bool) -> Line {
    let trimmed = line.trim_start();
    if trimmed.starts_with("```") {
        *in_fence = !*in_fence;
        return Line::of(Kind::Code, Style::Dim, trimmed.trim_start_matches('`'));
    }
    if *in_fence {
        return Line::of(Kind::Code, Style::Code, line);
    }
    let hashes = trimmed.bytes().take_while(|b| *b == b'#').count();
    if (1..=6).contains(&hashes) && trimmed[hashes..].starts_with(' ') {
        return Line::new(Style::Heading, trimmed[hashes..].trim_start());
    }
    let indent = line.len() - trimmed.len();
    let (mark, body) = if let Some(body) = ["- ", "* ", "+ "]
        .iter()
        .find_map(|m| trimmed.strip_prefix(m))
    {
        ("• ".to_string(), body)
    } else if let Some(body) = trimmed.strip_prefix("> ") {
        ("┃ ".to_string(), body)
    } else {
        let digits = trimmed.bytes().take_while(u8::is_ascii_digit).count();
        match trimmed[digits..].strip_prefix(". ") {
            Some(body) if (1..=3).contains(&digits) => {
                (format!("{}. ", &trimmed[..digits]), body)
            }
            _ => (String::new(), trimmed),
        }
    };
    let mut out = Line::new(Style::Plain, &line[..indent]).with(Style::Accent2, &mark);
    out.hang = if mark.is_empty() {
        0
    } else {
        width(&out.plain())
    };
    inline(out, body)
}

/// Append text with its **bold** and `code` spans.
fn inline(mut out: Line, mut rest: &str) -> Line {
    while let Some(pos) = rest.find(['`', '*']) {
        let (marker, style) = if rest[pos..].starts_with("**") {
            ("**", Style::Bold)
        } else if rest[pos..].starts_with('`') {
            ("`", Style::Code)
        } else {
            out = out.with(Style::Plain, &rest[..=pos]);
            rest = &rest[pos + 1..];
            continue;
        };
        let body = &rest[pos + marker.len()..];
        match body.find(marker) {
            Some(end) if end > 0 => {
                out = out
                    .with(Style::Plain, &rest[..pos])
                    .with(style, &body[..end]);
                rest = &body[end + marker.len()..];
            }
            _ => {
                let next = pos + marker.len();
                out = out.with(Style::Plain, &rest[..next]);
                rest = &rest[next..];
            }
        }
    }
    out.with(Style::Plain, rest)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(line: Line, width: usize) -> Vec<String> {
        line.wrap(width).iter().map(Line::plain).collect()
    }

    #[test]
    fn sanitize_removes_terminal_control() {
        assert_eq!(sanitize("\x1b[31mred\x1b[0m\r"), "red");
        assert_eq!(sanitize("a\x1b]0;title\x07b\x1b]8;;x\x1b\\c"), "abc");
        assert_eq!(sanitize("a\u{202e}b\u{9b}31mc\tx"), "ab31mc    x");
        assert_eq!(sanitize("tail\x1b["), "tail");
    }

    #[test]
    fn prose_breaks_between_words_and_keeps_styles() {
        let line = Line::new(Style::Plain, "one two ").with(Style::Bold, "three four");
        assert_eq!(rows(line.clone(), 9), ["one two", "three", "four"]);
        assert_eq!(line.wrap(9)[1].spans, [(Style::Bold, "three".into())]);
        assert_eq!(rows(Line::new(Style::Plain, "abcdefgh"), 3), ["abc", "def", "gh"]);
        assert_eq!(rows(Line::default(), 9), [""]);
    }

    #[test]
    fn chinese_breaks_anywhere_but_not_before_a_full_stop() {
        assert_eq!(rows(Line::new(Style::Plain, "你好世界"), 5), ["你好", "世界"]);
        assert_eq!(rows(Line::new(Style::Plain, "你好世界。"), 8), ["你好世", "界。"]);
        assert_eq!(rows(Line::new(Style::Plain, "用 cargo 测试"), 8), ["用 cargo", "测试"]);
    }

    #[test]
    fn code_keeps_its_spacing_and_lists_hang() {
        let code = Line::of(Kind::Code, Style::Code, "a  b  c");
        assert_eq!(rows(code, 6), ["a  b ", " c"]);
        let item = markdown("- one two three", &mut false);
        assert_eq!(rows(item, 9), ["• one two", "  three"]);
    }

    #[test]
    fn no_row_is_ever_too_wide() {
        let text = "混合 mixed text，带标点。and some-very-long-identifier 结尾";
        for width in 2..40 {
            for row in rows(markdown(text, &mut false), width) {
                assert!(super::width(&row) <= width.max(2), "{width}: {row:?}");
            }
        }
    }

    #[test]
    fn markdown_styles_spans_and_keeps_stray_markers() {
        let mut fence = false;
        let l = markdown("run `ls` **now** 2*3", &mut fence);
        assert_eq!(l.plain(), "run ls now 2*3");
        assert!(l.spans.contains(&(Style::Code, "ls".into())));
        assert!(l.spans.contains(&(Style::Bold, "now".into())));
        assert_eq!(markdown("a ** b ` c", &mut fence).plain(), "a ** b ` c");
        assert_eq!(markdown("## Title", &mut fence).plain(), "Title");
        markdown("```rust", &mut fence);
        assert!(fence);
        assert_eq!(markdown("**x**", &mut fence).plain(), "**x**");
    }

    #[test]
    fn ellipsis_marks_what_it_cut() {
        assert_eq!(ellipsis("你好世界", 7), "你好..");
        assert_eq!(ellipsis("short", 5), "short");
        assert_eq!(ellipsis_path("src/very/long/name.rs", 10), "../name.rs");
    }
}
