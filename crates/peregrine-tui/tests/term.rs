//! The renderer against a real terminal emulator (vt100).

use peregrine_tui::canvas::{Canvas, Color, Look};
use peregrine_tui::term::{Depth, Terminal};

const LOOK: Look = Look::new(Color::hex(0xd0d0d0), Color::hex(0x101010));

struct Rig {
    term: Terminal<Vec<u8>>,
    emulator: vt100::Parser,
    size: (usize, usize),
}

impl Rig {
    fn new(w: usize, h: usize) -> Self {
        Self {
            term: Terminal::new(Vec::new(), Depth::Full),
            emulator: vt100::Parser::new(h as u16, w as u16, 0),
            size: (w, h),
        }
    }

    /// Show a frame made of these rows; returns how many bytes that took.
    fn show(&mut self, rows: &[&str], cursor: Option<(usize, usize)>) -> usize {
        let (w, h) = self.size;
        let mut canvas = Canvas::new(w, h, LOOK);
        for (y, row) in rows.iter().enumerate() {
            canvas.text(0, y, w, row, LOOK);
        }
        self.term.show(canvas, cursor).unwrap();
        let bytes = std::mem::take(self.term.out_mut());
        self.emulator.process(&bytes);
        bytes.len()
    }

    fn screen(&self) -> Vec<String> {
        let rows = self.emulator.screen().rows(0, self.size.0 as u16);
        rows.map(|r| r.trim_end().to_string()).collect()
    }
}

#[test]
fn any_frame_can_follow_any_other() {
    let frames: [&[&str]; 6] = [
        &["╭─ 标题 ─╮", "│你好世界│", "plain"],
        &["", "a你好世界b", "❯ 输入"],
        &["xxxxxxxxxxxx", "x你x好x世x", "⠋ ✓ ✗ …"],
        &[],
        &["你好世界你好", "ab", "e\u{301}t\u{e9}"],
        &["好世界你好你", "你b", "↓ ━━ ▁▂▃"],
    ];
    let mut rig = Rig::new(12, 3);
    for a in 0..frames.len() {
        for b in 0..frames.len() {
            rig.show(frames[a], None);
            rig.show(frames[b], None);
            let mut expected: Vec<String> = frames[b].iter().map(|s| s.to_string()).collect();
            expected.resize(3, String::new());
            assert_eq!(rig.screen(), expected, "frame {b} after {a}");
        }
    }
}

#[test]
fn an_unchanged_frame_writes_nothing_and_a_small_change_writes_little() {
    let mut rig = Rig::new(100, 30);
    let long = "x".repeat(90);
    let first = rig.show(&[&long, &long, "0s"], Some((2, 2)));
    assert!(first > 2900);
    assert_eq!(rig.show(&[&long, &long, "0s"], Some((2, 2))), 0);
    let small = rig.show(&[&long, &long, "1s"], Some((2, 2)));
    assert!(small < 100, "{small}");
    assert_eq!(rig.screen()[2], "1s");
}

#[test]
fn colors_and_cursor_arrive() {
    let mut rig = Rig::new(20, 2);
    rig.show(&["❯ 修复"], Some((6, 0)));
    let screen = rig.emulator.screen();
    assert_eq!(screen.cursor_position(), (0, 6));
    let cell = screen.cell(0, 2).unwrap();
    assert_eq!(cell.fgcolor(), vt100::Color::Rgb(0xd0, 0xd0, 0xd0));
    assert_eq!(cell.bgcolor(), vt100::Color::Rgb(0x10, 0x10, 0x10));
    assert!(!screen.hide_cursor());
    rig.show(&["❯ 修复"], None);
    assert!(rig.emulator.screen().hide_cursor());
}

#[test]
fn a_new_size_repaints_everything() {
    let mut rig = Rig::new(20, 3);
    rig.show(&["one", "two"], None);
    rig.size = (10, 3);
    rig.emulator.screen_mut().set_size(3, 10);
    rig.term.invalidate();
    rig.show(&["one", "二"], None);
    assert_eq!(rig.screen(), ["one", "二", ""]);
}
