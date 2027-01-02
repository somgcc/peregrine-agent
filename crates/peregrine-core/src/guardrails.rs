//! Guardrails: enforced outside the agent (borrowed from Orca engine).
//!
//! Pure evaluator, monotonic verdict lattice `allow < ask < deny` — a rule
//! can only tighten, never loosen. Budgets fail closed: when a budget is
//! exceeded, or usage is unknown, the answer is `deny`, never "proceed and
//! hope". `ask` in non-interactive mode is a deny.

use std::collections::VecDeque;
use std::time::Duration;

/// Verdict lattice. Declaration order is the lattice order:
/// `Allow < Ask < Deny`, so `Ord` composes verdicts by `max`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Verdict {
    Allow,
    Ask,
    Deny,
}

impl Verdict {
    /// Compose two verdicts monotonically: the tighter one wins.
    pub fn compose(self, other: Verdict) -> Verdict {
        self.max(other)
    }
}

/// Budgets for one run. All fail closed.
#[derive(Debug, Clone)]
pub struct Budgets {
    /// Maximum assistant turns per run.
    pub max_turns: usize,
    /// Maximum tool calls per run (Orca default: 100). The field name is
    /// kept for API compatibility; counters reset at the start of each run.
    pub max_tool_calls_per_session: usize,
    /// Maximum wall-clock time for one turn (Orca default: 600 s).
    /// Bounds the whole turn — model stream AND tool execution — not
    /// just the stream.
    pub turn_timeout: Duration,
    /// Maximum time to wait between provider stream events before failing
    /// the stream as an error (default 120 s). Bounds silent network stalls
    /// without waiting for the full `turn_timeout`. Zero disables it.
    pub stream_idle_timeout: Duration,
    /// Maximum wall-clock time for a single tool call. A call that
    /// exceeds it returns a timeout error instead of hanging the turn.
    pub tool_timeout: Duration,
}

impl Default for Budgets {
    fn default() -> Self {
        Self {
            max_turns: 50,
            max_tool_calls_per_session: 100,
            turn_timeout: Duration::from_secs(600),
            stream_idle_timeout: Duration::from_secs(120),
            tool_timeout: Duration::from_secs(120),
        }
    }
}

/// What is being evaluated.
#[derive(Debug, Clone)]
pub enum GuardrailAction<'a> {
    /// A turn is about to start.
    TurnStart { turn: usize },
    /// A tool call is about to execute.
    ToolCall { name: &'a str, args: &'a serde_json::Value },
}

/// Mutable state the evaluator carries across one run. Counters and the
/// loop-detection window are in-memory only and reset at the start of every
/// run; budgets bound a single run, not a whole multi-prompt session.
#[derive(Debug)]
pub struct Guardrails {
    pub budgets: Budgets,
    pub interactive: bool,
    /// Tool names whose calls always need human approval (`Verdict::Ask`).
    /// Empty by default: no behavior change unless a frontend opts in
    /// (the web console defaults to bash/write/edit). `Ask` only ever
    /// tightens `Allow`; budgets and loop detection still `Deny` first
    /// by lattice composition, and an approved ask can never override
    /// a deny.
    pub ask_tools: Vec<String>,
    turns_used: usize,
    tool_calls_used: usize,
    /// Recent tool calls (name, args) for loop detection, newest last.
    recent_calls: VecDeque<(String, serde_json::Value)>,
}

/// Loop detection (Orca `detect_loop`): an identical tool+args call
/// repeating `threshold` times inside a window of `window` calls is a loop,
/// unless something new was tried since its last run (edit, test, edit,
/// test is work, not a loop).
pub const LOOP_WINDOW: usize = 10;
pub const LOOP_THRESHOLD: usize = 3;

impl Guardrails {
    pub fn new(budgets: Budgets, interactive: bool) -> Self {
        Self {
            budgets,
            interactive,
            ask_tools: Vec::new(),
            turns_used: 0,
            tool_calls_used: 0,
            recent_calls: VecDeque::new(),
        }
    }

    /// Reset per-run budget counters and the loop-detection window. Called
    /// by `Agent` at the start of each run; configured budgets and ask rules
    /// are kept.
    pub fn reset_for_run(&mut self) {
        self.turns_used = 0;
        self.tool_calls_used = 0;
        self.recent_calls.clear();
    }

    /// Evaluate one action. Pure apart from the counters it advances:
    /// a `ToolCall` that is allowed is recorded (callers must evaluate
    /// before executing, exactly once per call).
    ///
    /// The turn timeout (`budgets.turn_timeout`) is a wall-clock bound
    /// enforced by the agent loop with `tokio::time::timeout` around the
    /// stream; it is not evaluated here.
    pub fn evaluate(&mut self, action: GuardrailAction<'_>) -> Verdict {
        match action {
            GuardrailAction::TurnStart { turn } => {
                self.turns_used = self.turns_used.max(turn);
                if turn > self.budgets.max_turns {
                    Verdict::Deny
                } else {
                    Verdict::Allow
                }
            }
            GuardrailAction::ToolCall { name, args } => {
                let mut verdict = Verdict::Allow;
                if self.tool_calls_used >= self.budgets.max_tool_calls_per_session {
                    verdict = verdict.compose(Verdict::Deny);
                }
                if detect_loop(&self.recent_calls, name, args) {
                    verdict = verdict.compose(Verdict::Deny);
                }
                if self.ask_tools.iter().any(|t| t == name) {
                    verdict = verdict.compose(Verdict::Ask);
                }
                // Count Allow AND Ask against the budget: an approved ask
                // executes, so exempting it would bypass the budget.
                if verdict != Verdict::Deny {
                    self.tool_calls_used += 1;
                    self.recent_calls.push_back((name.to_string(), args.clone()));
                    while self.recent_calls.len() > LOOP_WINDOW {
                        self.recent_calls.pop_front();
                    }
                }
                verdict
            }
        }
    }

    /// Resolve `ask` for the current mode: interactive mode may ask the
    /// user (the caller prompts); non-interactive mode denies.
    pub fn resolve_ask(&self, verdict: Verdict) -> Verdict {
        if verdict == Verdict::Ask && !self.interactive {
            Verdict::Deny
        } else {
            verdict
        }
    }

    pub fn turns_used(&self) -> usize {
        self.turns_used
    }

    pub fn tool_calls_used(&self) -> usize {
        self.tool_calls_used
    }
}

/// True when executing this call would complete a loop: the identical
/// (name, args) call already appears `LOOP_THRESHOLD - 1` times among the
/// last `LOOP_WINDOW - 1` calls, so this one makes `LOOP_THRESHOLD`
/// identical calls inside a window of `LOOP_WINDOW` — and no call seen for
/// the first time in that window came after the last of them.
pub fn detect_loop(
    recent: &VecDeque<(String, serde_json::Value)>,
    name: &str,
    args: &serde_json::Value,
) -> bool {
    let window_start = recent.len().saturating_sub(LOOP_WINDOW - 1);
    let window: Vec<_> = recent.iter().skip(window_start).collect();
    let same = |call: &&(String, serde_json::Value)| call.0 == name && call.1 == *args;
    if window.iter().filter(|c| same(c)).count() + 1 < LOOP_THRESHOLD {
        return false;
    }
    let last = window.iter().rposition(same).unwrap_or(0);
    let tried_something_new =
        (last + 1..window.len()).any(|i| !window[..i].contains(&window[i]));
    !tried_something_new
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn verdict_lattice_is_monotonic() {
        assert!(Verdict::Allow < Verdict::Ask);
        assert!(Verdict::Ask < Verdict::Deny);
        assert_eq!(Verdict::Allow.compose(Verdict::Deny), Verdict::Deny);
        assert_eq!(Verdict::Ask.compose(Verdict::Allow), Verdict::Ask);
    }

    #[test]
    fn tool_call_budget_fails_closed_at_100() {
        let mut g = Guardrails::new(Budgets::default(), false);
        let args = json!({"command": "ls"});
        for _ in 0..100 {
            // Vary args so loop detection does not fire first.
            let args = json!({"command": format!("echo {}", g.tool_calls_used())});
            assert_eq!(
                g.evaluate(GuardrailAction::ToolCall {
                    name: "bash",
                    args: &args
                }),
                Verdict::Allow
            );
        }
        assert_eq!(
            g.evaluate(GuardrailAction::ToolCall {
                name: "bash",
                args: &args
            }),
            Verdict::Deny
        );
        assert_eq!(g.tool_calls_used(), 100);
    }

    #[test]
    fn loop_detection_denies_third_identical_call_in_window() {
        let mut g = Guardrails::new(Budgets::default(), false);
        let args = json!({"command": "ls"});
        assert_eq!(
            g.evaluate(GuardrailAction::ToolCall {
                name: "bash",
                args: &args
            }),
            Verdict::Allow
        );
        assert_eq!(
            g.evaluate(GuardrailAction::ToolCall {
                name: "bash",
                args: &args
            }),
            Verdict::Allow
        );
        assert_eq!(
            g.evaluate(GuardrailAction::ToolCall {
                name: "bash",
                args: &args
            }),
            Verdict::Deny
        );
    }

    #[test]
    fn edit_test_cycles_are_not_loops_but_ping_pong_is() {
        let mut g = Guardrails::new(Budgets::default(), false);
        let mut call = |name: &str, args: serde_json::Value| {
            g.evaluate(GuardrailAction::ToolCall { name, args: &args })
        };
        for i in 0..6 {
            assert_eq!(call("edit", json!({ "n": i })), Verdict::Allow);
            assert_eq!(call("bash", json!({"command": "cargo test"})), Verdict::Allow);
        }
        for _ in 0..2 {
            assert_eq!(call("read", json!({"path": "a"})), Verdict::Allow);
            assert_eq!(call("read", json!({"path": "b"})), Verdict::Allow);
        }
        assert_eq!(call("read", json!({"path": "a"})), Verdict::Deny);
    }

    #[test]
    fn loop_detection_allows_different_args() {
        let mut g = Guardrails::new(Budgets::default(), false);
        for i in 0..5 {
            let args = json!({"command": format!("echo {i}")});
            assert_eq!(
                g.evaluate(GuardrailAction::ToolCall {
                    name: "bash",
                    args: &args
                }),
                Verdict::Allow
            );
        }
    }

    #[test]
    fn max_turns_denies() {
        let mut g = Guardrails::new(
            Budgets {
                max_turns: 2,
                ..Default::default()
            },
            false,
        );
        assert_eq!(
            g.evaluate(GuardrailAction::TurnStart { turn: 1 }),
            Verdict::Allow
        );
        assert_eq!(
            g.evaluate(GuardrailAction::TurnStart { turn: 2 }),
            Verdict::Allow
        );
        assert_eq!(
            g.evaluate(GuardrailAction::TurnStart { turn: 3 }),
            Verdict::Deny
        );
    }

    #[test]
    fn ask_tools_ask_but_deny_still_wins() {
        let mut g = Guardrails::new(Budgets::default(), true);
        g.ask_tools = vec!["bash".to_string()];
        let args = json!({"command": "ls"});
        assert_eq!(
            g.evaluate(GuardrailAction::ToolCall {
                name: "bash",
                args: &args
            }),
            Verdict::Ask
        );
        assert_eq!(
            g.evaluate(GuardrailAction::ToolCall {
                name: "read",
                args: &args
            }),
            Verdict::Allow
        );
        // Third identical bash call completes a loop: Deny beats Ask.
        assert_eq!(
            g.evaluate(GuardrailAction::ToolCall {
                name: "bash",
                args: &args
            }),
            Verdict::Ask
        );
        assert_eq!(
            g.evaluate(GuardrailAction::ToolCall {
                name: "bash",
                args: &args
            }),
            Verdict::Deny
        );
    }

    #[test]
    fn ask_is_deny_when_not_interactive() {
        let g = Guardrails::new(Budgets::default(), false);
        assert_eq!(g.resolve_ask(Verdict::Ask), Verdict::Deny);
        let g = Guardrails::new(Budgets::default(), true);
        assert_eq!(g.resolve_ask(Verdict::Ask), Verdict::Ask);
    }

    #[test]
    fn reset_for_run_clears_counters_and_loop_window() {
        let mut g = Guardrails::new(Budgets::default(), false);
        let args = json!({"command": "ls"});
        for _ in 0..2 {
            assert_eq!(
                g.evaluate(GuardrailAction::ToolCall {
                    name: "bash",
                    args: &args
                }),
                Verdict::Allow
            );
        }
        assert_eq!(
            g.evaluate(GuardrailAction::TurnStart { turn: 2 }),
            Verdict::Allow
        );
        assert_eq!(g.tool_calls_used(), 2);
        assert_eq!(g.turns_used(), 2);

        g.reset_for_run();
        assert_eq!(g.tool_calls_used(), 0);
        assert_eq!(g.turns_used(), 0);
        assert_eq!(
            g.evaluate(GuardrailAction::ToolCall {
                name: "bash",
                args: &args
            }),
            Verdict::Allow
        );
    }
}
