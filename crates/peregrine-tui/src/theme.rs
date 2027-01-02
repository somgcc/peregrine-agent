//! Colors. Text carries a meaning ([`Style`]); a theme gives it a color.

use crate::canvas::{Color, Look};
use crate::text::Style;

#[derive(Debug)]
pub struct Theme {
    pub name: &'static str,
    pub bg: Color,
    /// Background of things that stand out: prompts, code, popups.
    pub raised: Color,
    pub border: Color,
    pub text: Color,
    pub dim: Color,
    pub accent: Color,
    pub accent2: Color,
    pub good: Color,
    pub bad: Color,
    pub warn: Color,
    pub code: Color,
    pub added: Color,
    pub removed: Color,
}

pub const THEMES: [Theme; 3] = [
    Theme {
        name: "falcon",
        bg: Color::hex(0x11141b),
        raised: Color::hex(0x1c212d),
        border: Color::hex(0x3b455a),
        text: Color::hex(0xd9dfea),
        dim: Color::hex(0x7f8aa1),
        accent: Color::hex(0xffb454),
        accent2: Color::hex(0x59c2ff),
        good: Color::hex(0x7fd962),
        bad: Color::hex(0xf26d78),
        warn: Color::hex(0xffd173),
        code: Color::hex(0x95e6cb),
        added: Color::hex(0x18301f),
        removed: Color::hex(0x3a1f28),
    },
    Theme {
        name: "aurora",
        bg: Color::hex(0x15121f),
        raised: Color::hex(0x221c32),
        border: Color::hex(0x4b4069),
        text: Color::hex(0xe2dff5),
        dim: Color::hex(0x8d86ad),
        accent: Color::hex(0xc4a7f0),
        accent2: Color::hex(0x5fd7d0),
        good: Color::hex(0x8fdc9a),
        bad: Color::hex(0xf0708f),
        warn: Color::hex(0xf6c177),
        code: Color::hex(0xf2b8c6),
        added: Color::hex(0x18302f),
        removed: Color::hex(0x3b1d30),
    },
    Theme {
        name: "daylight",
        bg: Color::hex(0xfbf9f4),
        raised: Color::hex(0xeeeadf),
        border: Color::hex(0xbfb6a3),
        text: Color::hex(0x2c313c),
        dim: Color::hex(0x737884),
        accent: Color::hex(0xb8560a),
        accent2: Color::hex(0x0b749c),
        good: Color::hex(0x2c8339),
        bad: Color::hex(0xbf3345),
        warn: Color::hex(0x936400),
        code: Color::hex(0x0a7063),
        added: Color::hex(0xdcf0da),
        removed: Color::hex(0xf8dcdc),
    },
];

impl Theme {
    /// The theme called `name`, or the default.
    pub fn index(name: &str) -> usize {
        THEMES.iter().position(|t| t.name == name).unwrap_or(0)
    }

    pub fn look(&self, style: Style) -> Look {
        self.on(style, self.bg)
    }

    pub fn on(&self, style: Style, bg: Color) -> Look {
        let look = |fg| Look::new(fg, bg);
        match style {
            Style::Plain => look(self.text),
            Style::Bold => look(self.text).bold(),
            Style::Dim => look(self.dim),
            Style::Heading => look(self.accent).bold(),
            Style::Accent => look(self.accent),
            Style::Accent2 => look(self.accent2),
            Style::Good => look(self.good),
            Style::Bad => look(self.bad),
            Style::Warn => look(self.warn),
            Style::Code => look(self.code),
        }
    }

    /// Text on a filled label.
    pub fn chip(&self, color: Color) -> Look {
        Look::new(self.bg, color).bold()
    }
}
