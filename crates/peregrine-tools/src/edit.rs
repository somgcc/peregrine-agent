//! Shared `edit` semantics: apply multiple exact replacements against the
//! original text, plus compact multi-hunk unified diffs for the result.
//!
//! Both `LocalOps` and `SandboxOps` run their `edit_file` through these
//! functions so the two paths can never drift on matching, overlap checks,
//! size caps, or the diff returned to the model.

use std::io;
use std::path::Path;

use crate::local_ops::MAX_FILE_BYTES;

const CONTEXT_LINES: usize = 3;
/// Max Myers edit distance before falling back to one spanning hunk.
/// Keeps diff memory bounded on full-file rewrites (O(d^2) trace).
const MAX_DIFF_D: usize = 512;

fn preview(old: &str) -> String {
    const MAX_PREVIEW_CHARS: usize = 120;
    let mut chars = old.chars();
    let head: String = chars.by_ref().take(MAX_PREVIEW_CHARS).collect();
    if chars.next().is_some() {
        format!("{head}...")
    } else {
        head
    }
}

/// Compute the edited file content from `original`:
/// - `original` and the result must each fit within `MAX_FILE_BYTES`.
/// - Every `old_text` must be non-empty and occur exactly once in `original`.
/// - Replacements are matched by range in `original` (never inside text
///   inserted by an earlier edit), and overlapping ranges are refused.
pub fn apply_edits(original: &str, edits: &[(String, String)]) -> io::Result<String> {
    if edits.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "no edits given",
        ));
    }
    if original.len() as u64 > MAX_FILE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::FileTooLarge,
            format!(
                "file is {} bytes, over the {} byte cap",
                original.len(),
                MAX_FILE_BYTES
            ),
        ));
    }
    for (old, _) in edits {
        if old.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "old_text must not be empty (use write to create or overwrite a file)",
            ));
        }
        let count = original.matches(old.as_str()).count();
        if count == 0 {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("old_text not found in file: {:?}", preview(old)),
            ));
        }
        if count > 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "old_text is not unique in file (occurs {count} times): {:?}",
                    preview(old)
                ),
            ));
        }
    }

    let mut ranges: Vec<(usize, usize, &str)> = edits
        .iter()
        .map(|(old, new)| {
            let start = original.find(old.as_str()).expect("validated unique match");
            (start, start + old.len(), new.as_str())
        })
        .collect();
    ranges.sort_by_key(|(start, _, _)| *start);
    if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "edit ranges overlap in the original file",
        ));
    }

    let mut updated = String::with_capacity(original.len());
    let mut cursor = 0;
    for (start, end, new) in ranges {
        updated.push_str(&original[cursor..start]);
        updated.push_str(new);
        cursor = end;
    }
    updated.push_str(&original[cursor..]);
    if updated.len() as u64 > MAX_FILE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::FileTooLarge,
            format!(
                "edited content is {} bytes, over the {} byte cap",
                updated.len(),
                MAX_FILE_BYTES
            ),
        ));
    }
    Ok(updated)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpKind {
    Context,
    Del,
    Add,
}

/// Unified diff with separate hunks for separate change regions and
/// `CONTEXT_LINES` lines of surrounding context per hunk. Identical inputs
/// produce an empty string (no hunks).
pub fn unified_diff(path: &Path, old: &str, new: &str) -> String {
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    let Some(ops) = myers_ops(&old_lines, &new_lines) else {
        return fallback_diff(path, &old_lines, &new_lines);
    };
    build_hunks(path, &ops)
}

fn myers_ops<'a>(a: &[&'a str], b: &[&'a str]) -> Option<Vec<(OpKind, &'a str)>> {
    let n = a.len() as isize;
    let m = b.len() as isize;
    let max = (n + m) as usize;
    let limit_d = max.min(MAX_DIFF_D);
    let offset = (limit_d + 2) as isize;
    let width = 2 * limit_d + 5;
    let mut v = vec![0isize; width];
    let mut trace: Vec<Vec<isize>> = Vec::with_capacity(limit_d + 1);

    for d in 0..=(limit_d as isize) {
        trace.push(v.clone());
        for k in (-d..=d).step_by(2) {
            let idx = (offset + k) as usize;
            let mut x = if k == -d
                || (k != d && v[(offset + k - 1) as usize] < v[(offset + k + 1) as usize])
            {
                v[(offset + k + 1) as usize]
            } else {
                v[(offset + k - 1) as usize] + 1
            };
            let mut y = x - k;
            while x < n && y < m && a[x as usize] == b[y as usize] {
                x += 1;
                y += 1;
            }
            v[idx] = x;
            if x >= n && y >= m {
                return Some(backtrack(&trace, d, n, m, a, b, offset));
            }
        }
    }
    None
}

fn backtrack<'a>(
    trace: &[Vec<isize>],
    found_d: isize,
    mut x: isize,
    mut y: isize,
    a: &[&'a str],
    b: &[&'a str],
    offset: isize,
) -> Vec<(OpKind, &'a str)> {
    let mut reversed: Vec<(OpKind, &'a str)> = Vec::new();
    for d in (1..=found_d).rev() {
        let v_prev = &trace[d as usize];
        let k = x - y;
        let prev_k = if k == -d
            || (k != d && v_prev[(offset + k - 1) as usize] < v_prev[(offset + k + 1) as usize])
        {
            k + 1
        } else {
            k - 1
        };
        let prev_x = v_prev[(offset + prev_k) as usize];
        let prev_y = prev_x - prev_k;
        let mid_x = if prev_k == k + 1 { prev_x } else { prev_x + 1 };
        for i in (mid_x..x).rev() {
            reversed.push((OpKind::Context, a[i as usize]));
        }
        if prev_k == k + 1 {
            reversed.push((OpKind::Add, b[prev_y as usize]));
        } else {
            reversed.push((OpKind::Del, a[prev_x as usize]));
        }
        x = prev_x;
        y = prev_y;
    }
    for i in (0..x).rev() {
        reversed.push((OpKind::Context, a[i as usize]));
    }
    reversed.reverse();
    reversed
}

fn build_hunks(path: &Path, ops: &[(OpKind, &str)]) -> String {
    let changed: Vec<usize> = ops
        .iter()
        .enumerate()
        .filter(|(_, (k, _))| *k != OpKind::Context)
        .map(|(i, _)| i)
        .collect();
    if changed.is_empty() {
        return String::new();
    }

    let mut windows: Vec<(usize, usize)> = Vec::new();
    for idx in changed {
        let s = idx.saturating_sub(CONTEXT_LINES);
        let e = (idx + 1 + CONTEXT_LINES).min(ops.len());
        if let Some(last) = windows.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        windows.push((s, e));
    }

    let mut old_before = 0usize;
    let mut new_before = 0usize;
    let mut prefix_old = Vec::with_capacity(ops.len() + 1);
    let mut prefix_new = Vec::with_capacity(ops.len() + 1);
    for (kind, _) in ops {
        prefix_old.push(old_before);
        prefix_new.push(new_before);
        match kind {
            OpKind::Context => {
                old_before += 1;
                new_before += 1;
            }
            OpKind::Del => old_before += 1,
            OpKind::Add => new_before += 1,
        }
    }
    prefix_old.push(old_before);
    prefix_new.push(new_before);

    let mut out = format!("--- a/{}\n+++ b/{}\n", path.display(), path.display());
    for (s, e) in windows {
        let old_count = prefix_old[e] - prefix_old[s];
        let new_count = prefix_new[e] - prefix_new[s];
        let old_start = if old_count == 0 {
            prefix_old[s]
        } else {
            prefix_old[s] + 1
        };
        let new_start = if new_count == 0 {
            prefix_new[s]
        } else {
            prefix_new[s] + 1
        };
        out.push_str(&format!(
            "@@ -{},{} +{},{} @@\n",
            old_start, old_count, new_start, new_count
        ));
        for (kind, line) in &ops[s..e] {
            let marker = match kind {
                OpKind::Context => ' ',
                OpKind::Del => '-',
                OpKind::Add => '+',
            };
            out.push(marker);
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn fallback_diff(path: &Path, old_lines: &[&str], new_lines: &[&str]) -> String {
    let mut prefix = 0;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }
    let mut suffix = 0;
    while suffix < old_lines.len() - prefix
        && suffix < new_lines.len() - prefix
        && old_lines[old_lines.len() - 1 - suffix] == new_lines[new_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }
    if prefix == old_lines.len() && suffix == 0 {
        return String::new();
    }
    let mut ops = Vec::new();
    for line in &old_lines[..prefix] {
        ops.push((OpKind::Context, *line));
    }
    for line in &old_lines[prefix..old_lines.len() - suffix] {
        ops.push((OpKind::Del, *line));
    }
    for line in &new_lines[prefix..new_lines.len() - suffix] {
        ops.push((OpKind::Add, *line));
    }
    for line in &old_lines[old_lines.len() - suffix..] {
        ops.push((OpKind::Context, *line));
    }
    build_hunks(path, &ops)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip_reconstruction(old: &str, diff: &str) -> Vec<String> {
        // Parse unified diff hunks and apply them to `old` to verify the diff is exact.
        let mut out: Vec<String> = Vec::new();
        let old_lines: Vec<&str> = old.lines().collect();
        let mut cursor = 0usize;
        for line in diff.lines() {
            if line.starts_with("---") || line.starts_with("+++") {
                continue;
            }
            if let Some(rest) = line.strip_prefix("@@ -") {
                let nums = rest.split(' ').next().unwrap_or("");
                let start_str = nums.split(',').next().unwrap_or("0");
                let start: usize = start_str.parse().unwrap();
                let count: usize = nums.split(',').nth(1).unwrap_or("0").parse().unwrap();
                let target = if count == 0 { start } else { start - 1 };
                while cursor < target {
                    out.push(old_lines[cursor].to_string());
                    cursor += 1;
                }
            } else if let Some(l) = line.strip_prefix('-') {
                assert_eq!(old_lines[cursor], l);
                cursor += 1;
            } else if let Some(l) = line.strip_prefix('+') {
                out.push(l.to_string());
            } else if let Some(l) = line.strip_prefix(' ') {
                assert_eq!(old_lines[cursor], l);
                out.push(l.to_string());
                cursor += 1;
            }
        }
        while cursor < old_lines.len() {
            out.push(old_lines[cursor].to_string());
            cursor += 1;
        }
        out
    }

    fn lines_of(s: &str) -> Vec<String> {
        s.lines().map(str::to_string).collect()
    }

    #[test]
    fn edits_match_original_not_inserted_text() {
        let updated = apply_edits(
            "foo bar",
            &[("foo".into(), "bar".into()), ("bar".into(), "baz".into())],
        )
        .unwrap();
        assert_eq!(updated, "bar baz");
    }

    #[test]
    fn overlapping_ranges_are_rejected() {
        let err = apply_edits(
            "abcdef",
            &[("abc".into(), "X".into()), ("cde".into(), "Y".into())],
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn empty_and_non_unique_old_text_are_rejected() {
        assert!(apply_edits("hello", &[("".into(), "x".into())]).is_err());
        assert!(apply_edits("", &[("".into(), "x".into())]).is_err());
        assert!(apply_edits("aa", &[("a".into(), "b".into())]).is_err());
        assert!(apply_edits("hello", &[("zz".into(), "x".into())]).is_err());
    }

    #[test]
    fn long_old_text_is_truncated_in_error() {
        let big_old = "x".repeat(500);
        let err = apply_edits("short", &[(big_old, "y".into())]).unwrap_err();
        assert!(err.to_string().len() < 180);
    }

    #[test]
    fn size_cap_applies_to_original_and_result() {
        let big = "a".repeat(MAX_FILE_BYTES as usize + 1);
        let err = apply_edits(&big, &[("b".into(), "c".into())]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::FileTooLarge);

        let small = "hello\n".to_string();
        let big_new = "b".repeat(MAX_FILE_BYTES as usize + 1);
        let err = apply_edits(&small, &[("hello".into(), big_new)]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::FileTooLarge);
    }

    #[test]
    fn distant_edits_produce_compact_separate_hunks() {
        let old_lines: Vec<String> = (0..200).map(|i| format!("line{i}")).collect();
        let mut new_lines = old_lines.clone();
        new_lines[5] = "changed5".to_string();
        new_lines[150] = "changed150".to_string();
        let old = old_lines.join("\n");
        let new = new_lines.join("\n");
        let diff = unified_diff(Path::new("x.rs"), &old, &new);
        assert_eq!(diff.matches("@@ -").count(), 2, "{diff}");
        assert!(
            !diff.contains("line50\n"),
            "unrelated middle lines must not be included"
        );
        assert_eq!(roundtrip_reconstruction(&old, &diff), lines_of(&new));
    }

    #[test]
    fn myers_diff_reconstructs_insertions_deletions_and_empty() {
        let cases = [
            ("", "a\nb\n"),
            ("a\nb\n", ""),
            ("a\nb\nc\n", "a\nX\nb\nc\nY\n"),
            ("a\nb\nc\nd\n", "X\nY\n"),
            ("same\nsame\n", "same\nsame\nsame\n"),
        ];
        for (old, new) in cases {
            let diff = unified_diff(Path::new("f"), old, new);
            if old == new {
                assert!(diff.is_empty());
            } else {
                assert_eq!(
                    roundtrip_reconstruction(old, &diff),
                    lines_of(new),
                    "case {old:?} -> {new:?}, diff:\n{diff}"
                );
            }
        }
    }

    #[test]
    fn fallback_large_rewrite_reconstructs() {
        let old_lines: Vec<String> = (0..800).map(|i| format!("a{i}")).collect();
        let new_lines: Vec<String> = (0..800).map(|i| format!("b{i}")).collect();
        let old = old_lines.join("\n");
        let new = new_lines.join("\n");
        let diff = unified_diff(Path::new("big"), &old, &new);
        assert_eq!(roundtrip_reconstruction(&old, &diff), lines_of(&new));
    }

    #[test]
    fn pseudo_random_diffs_always_reconstruct_exactly() {
        let alphabet = ["alpha", "beta", "gamma", "delta", "epsilon"];
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut next = |n: usize| -> usize {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed as usize) % n
        };
        for _ in 0..500 {
            let old_len = next(40);
            let new_len = next(40);
            let old: Vec<&str> = (0..old_len).map(|_| alphabet[next(5)]).collect();
            let new: Vec<&str> = (0..new_len).map(|_| alphabet[next(5)]).collect();
            let old_text = old.join("\n");
            let new_text = new.join("\n");
            let diff = unified_diff(Path::new("f"), &old_text, &new_text);
            assert_eq!(
                roundtrip_reconstruction(&old_text, &diff),
                lines_of(&new_text),
                "diff failed reconstruction:\n{diff}"
            );
            for block in diff.split("@@ -").skip(1) {
                let header_end = block.find("@@").unwrap();
                let header = &block[..header_end];
                let body = &block[header_end + 2..];
                let mut parts = header.split_whitespace();
                let old_part = parts.next().unwrap();
                let new_part = parts.next().unwrap().trim_start_matches('+');
                let expected_o: usize = old_part.split(',').nth(1).unwrap().parse().unwrap();
                let expected_n: usize = new_part.split(',').nth(1).unwrap().parse().unwrap();
                let mut actual_o = 0;
                let mut actual_n = 0;
                for l in body.lines() {
                    match l.as_bytes().first() {
                        Some(b'-') => actual_o += 1,
                        Some(b'+') => actual_n += 1,
                        Some(b' ') => {
                            actual_o += 1;
                            actual_n += 1;
                        }
                        _ => {}
                    }
                }
                assert_eq!(
                    (actual_o, actual_n),
                    (expected_o, expected_n),
                    "in:\n{diff}"
                );
            }
        }
    }
}
