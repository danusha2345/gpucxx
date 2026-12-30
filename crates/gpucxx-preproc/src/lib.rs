//! Fast C/C++ preprocessor for `gpucxx`.
//!
//! Supports `#pragma once`, local `#include "..."` (with cycle & `#pragma once` guards),
//! system `#include <...>` commenting-out, `#define` (object-like and function-like macros),
//! `#undef`, and nested `#ifdef` / `#ifndef` / `#if` / `#elif` / `#else` / `#endif`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
struct MacroDef {
    params: Option<Vec<String>>,
    body: String,
}

#[derive(Debug, Clone, Copy)]
struct CondFrame {
    parent_active: bool,
    branch_taken: bool,
    active: bool,
    saw_else: bool,
}

struct PreprocState {
    macros: HashMap<String, MacroDef>,
    pragma_once: HashSet<PathBuf>,
    active_includes: HashSet<PathBuf>,
    included_log: Vec<PathBuf>,
}

impl PreprocState {
    fn new() -> Self {
        Self {
            macros: HashMap::new(),
            pragma_once: HashSet::new(),
            active_includes: HashSet::new(),
            included_log: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
struct PchSnapshot {
    entry_macros: HashMap<String, MacroDef>,
    expanded: String,
    added_macros: Vec<(String, MacroDef)>,
    removed_macros: Vec<String>,
    new_pragma_once: Vec<PathBuf>,
    included_headers: Vec<PathBuf>,
}

#[derive(Debug, Clone)]
struct CachedHeader {
    lines: Vec<String>,
    ends_with_newline: bool,
    snapshots: Vec<PchSnapshot>,
}

/// Persistent header / PCH preprocessor cache across multiple `.cpp` translation units.
///
/// Caches canonical header file contents, line-joined representations, and preprocessed
/// `#pragma once` + macro snapshots so shared headers are only read and scanned once.
#[derive(Debug, Default)]
pub struct PreprocCache {
    headers: HashMap<PathBuf, CachedHeader>,
    hits: usize,
    misses: usize,
}

impl PreprocCache {
    /// Create a new empty persistent preprocessor cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Preprocess a C++ source file on disk using the persistent header cache.
    pub fn preprocess_file(&mut self, path: &Path) -> Result<String, String> {
        let canonical = canonicalize_or_norm(path);
        let src = std::fs::read_to_string(&canonical)
            .map_err(|e| format!("failed to read '{}': {}", path.display(), e))?;
        let mut state = PreprocState::new();
        state.active_includes.insert(canonical.clone());
        let res = preprocess_inner(
            &src,
            canonical.parent(),
            Some(&canonical),
            &mut state,
            Some(self),
        );
        state.active_includes.remove(&canonical);
        res
    }

    /// Preprocess a C++ source string using the persistent header cache.
    pub fn preprocess_str(&mut self, src: &str, base_dir: Option<&Path>) -> Result<String, String> {
        let mut state = PreprocState::new();
        preprocess_inner(src, base_dir, None, &mut state, Some(self))
    }

    /// Number of header `#include` lookups served directly from cached PCH snapshots.
    pub fn hits(&self) -> usize {
        self.hits
    }

    /// Number of header `#include` lookups that missed the cache and required scanning.
    pub fn misses(&self) -> usize {
        self.misses
    }

    /// Number of distinct canonical headers stored in the cache.
    pub fn cached_headers(&self) -> usize {
        self.headers.len()
    }
}

/// Preprocess a C++ source string, optionally resolving `#include "..."` relative to `base_dir`.
pub fn preprocess_str(src: &str, base_dir: Option<&Path>) -> Result<String, String> {
    let mut state = PreprocState::new();
    preprocess_inner(src, base_dir, None, &mut state, None)
}

/// Preprocess a C++ source file on disk, resolving `#include "..."` relative to its directory.
pub fn preprocess_file(path: &Path) -> Result<String, String> {
    let canonical = canonicalize_or_norm(path);
    let src = std::fs::read_to_string(&canonical)
        .map_err(|e| format!("failed to read '{}': {}", path.display(), e))?;
    let mut state = PreprocState::new();
    state.active_includes.insert(canonical.clone());
    let res = preprocess_inner(&src, canonical.parent(), Some(&canonical), &mut state, None);
    state.active_includes.remove(&canonical);
    res
}

fn canonicalize_or_norm(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Join physical lines ending with `\` (`\\\n` or `\\\r\n`).
fn join_continued_lines(src: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut current = String::new();
    for raw_line in src.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if let Some(stripped) = line.strip_suffix('\\') {
            current.push_str(stripped);
        } else {
            current.push_str(line);
            lines.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }
    lines
}

/// Strip trailing `//` and inline `/* ... */` comments outside string/char literals on a directive line.
fn strip_line_comments(s: &str) -> String {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0;
    let mut in_str = false;
    let mut in_chr = false;
    while i < n {
        let b = bytes[i];
        if in_str {
            out.push(b as char);
            if b == b'\\' && i + 1 < n {
                i += 1;
                out.push(bytes[i] as char);
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if in_chr {
            out.push(b as char);
            if b == b'\\' && i + 1 < n {
                i += 1;
                out.push(bytes[i] as char);
            } else if b == b'\'' {
                in_chr = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
        } else if b == b'\'' {
            in_chr = true;
            out.push('\'');
            i += 1;
        } else if b == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            break;
        } else if b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < n && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            if i + 1 < n {
                i += 2;
            } else {
                i = n;
            }
            out.push(' ');
        } else {
            // Preserve UTF-8 characters properly
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn has_line_continuation(src: &str) -> bool {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n {
        if bytes[i] == b'\\' {
            if i + 1 == n
                || bytes[i + 1] == b'\n'
                || (bytes[i + 1] == b'\r' && i + 2 < n && bytes[i + 2] == b'\n')
            {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn preprocess_inner(
    src: &str,
    base_dir: Option<&Path>,
    current_file: Option<&Path>,
    state: &mut PreprocState,
    cache: Option<&mut PreprocCache>,
) -> Result<String, String> {
    if !has_line_continuation(src) {
        let bytes = src.as_bytes();
        let last_hash = bytes.iter().rposition(|&b| b == b'#');
        match last_hash {
            None if state.macros.is_empty() => {
                if !bytes.contains(&b'\r') {
                    return Ok(src.to_owned());
                }
                let mut out = String::with_capacity(src.len());
                let mut first = true;
                for raw in src.split('\n') {
                    if !first {
                        out.push('\n');
                    }
                    first = false;
                    out.push_str(raw.strip_suffix('\r').unwrap_or(raw));
                }
                return Ok(out);
            }
            Some(hash_pos) => {
                // Split right at the newline terminating the line with the last `#`.
                // If no macros are active after the head, the directive-free tail is
                // mathematically invariant and can be appended in a single bulk copy
                // instead of allocating one String per line.
                if let Some(rel_nl) = bytes[hash_pos..].iter().position(|&b| b == b'\n') {
                    let nl_pos = hash_pos + rel_nl;
                    let tail = &src[nl_pos + 1..];
                    if tail.len() >= 4096 {
                        let head = &src[..nl_pos];
                        let head_lines = join_continued_lines(head);
                        let mut out = preprocess_lines(
                            &head_lines,
                            false,
                            src.len(),
                            base_dir,
                            current_file,
                            state,
                            cache,
                        )?;
                        out.push('\n');
                        if state.macros.is_empty() {
                            if !tail.as_bytes().contains(&b'\r') {
                                out.push_str(tail);
                            } else {
                                let mut first = true;
                                for raw in tail.split('\n') {
                                    if !first {
                                        out.push('\n');
                                    }
                                    first = false;
                                    out.push_str(raw.strip_suffix('\r').unwrap_or(raw));
                                }
                            }
                            return Ok(out);
                        } else {
                            let tail_lines = join_continued_lines(tail);
                            let tail_out = preprocess_lines(
                                &tail_lines,
                                tail.ends_with('\n'),
                                tail.len(),
                                base_dir,
                                current_file,
                                state,
                                None,
                            )?;
                            out.push_str(&tail_out);
                            return Ok(out);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let lines = join_continued_lines(src);
    preprocess_lines(
        &lines,
        src.ends_with('\n'),
        src.len(),
        base_dir,
        current_file,
        state,
        cache,
    )
}

fn preprocess_lines(
    lines: &[String],
    ends_with_newline: bool,
    capacity_hint: usize,
    base_dir: Option<&Path>,
    current_file: Option<&Path>,
    state: &mut PreprocState,
    mut cache: Option<&mut PreprocCache>,
) -> Result<String, String> {
    let mut out = String::with_capacity(capacity_hint);
    let mut cond_stack: Vec<CondFrame> = Vec::new();
    let mut in_block_comment = false;

    for (line_idx, line) in lines.iter().enumerate() {
        let line_no = line_idx + 1;
        let is_active = cond_stack.last().map_or(true, |f| f.active);

        if !in_block_comment {
            let trimmed = line.trim_start();
            if let Some(after_hash) = trimmed.strip_prefix('#') {
                let directive_raw = after_hash.trim_start();
                let (kw, rest_raw) = split_directive_keyword(directive_raw);
                let rest = strip_line_comments(rest_raw).trim().to_string();

                match kw {
                    "ifdef" => {
                        let name = rest.split_whitespace().next().unwrap_or("");
                        let cond = is_active && state.macros.contains_key(name);
                        cond_stack.push(CondFrame {
                            parent_active: is_active,
                            branch_taken: cond,
                            active: cond,
                            saw_else: false,
                        });
                        out.push('\n');
                        continue;
                    }
                    "ifndef" => {
                        let name = rest.split_whitespace().next().unwrap_or("");
                        let cond = is_active && !state.macros.contains_key(name);
                        cond_stack.push(CondFrame {
                            parent_active: is_active,
                            branch_taken: cond,
                            active: cond,
                            saw_else: false,
                        });
                        out.push('\n');
                        continue;
                    }
                    "if" => {
                        let cond = if is_active {
                            eval_if_expr(&rest, &state.macros)? != 0
                        } else {
                            false
                        };
                        cond_stack.push(CondFrame {
                            parent_active: is_active,
                            branch_taken: cond,
                            active: cond,
                            saw_else: false,
                        });
                        out.push('\n');
                        continue;
                    }
                    "elif" => {
                        let frame = cond_stack.last_mut().ok_or_else(|| {
                            format!("line {}: #elif without matching #if", line_no)
                        })?;
                        if frame.saw_else {
                            return Err(format!("line {}: #elif after #else", line_no));
                        }
                        if frame.parent_active && !frame.branch_taken {
                            let cond = eval_if_expr(&rest, &state.macros)? != 0;
                            frame.active = cond;
                            frame.branch_taken = cond;
                        } else {
                            frame.active = false;
                        }
                        out.push('\n');
                        continue;
                    }
                    "else" => {
                        let frame = cond_stack.last_mut().ok_or_else(|| {
                            format!("line {}: #else without matching #if", line_no)
                        })?;
                        if frame.saw_else {
                            return Err(format!("line {}: duplicate #else", line_no));
                        }
                        frame.saw_else = true;
                        frame.active = frame.parent_active && !frame.branch_taken;
                        frame.branch_taken = true;
                        out.push('\n');
                        continue;
                    }
                    "endif" => {
                        cond_stack.pop().ok_or_else(|| {
                            format!("line {}: #endif without matching #if", line_no)
                        })?;
                        out.push('\n');
                        continue;
                    }
                    _ => {}
                }

                if !is_active {
                    out.push('\n');
                    continue;
                }

                match kw {
                    "pragma" => {
                        if rest.split_whitespace().next() == Some("once") {
                            if let Some(cf) = current_file {
                                state.pragma_once.insert(cf.to_path_buf());
                            }
                            out.push_str("// #pragma once\n");
                        } else {
                            out.push_str("// #pragma ");
                            out.push_str(&rest);
                            out.push('\n');
                        }
                    }
                    "define" => {
                        parse_define(rest_raw, &mut state.macros, line_no)?;
                        out.push('\n');
                    }
                    "undef" => {
                        let name = rest.split_whitespace().next().unwrap_or("");
                        if !name.is_empty() {
                            state.macros.remove(name);
                        }
                        out.push('\n');
                    }
                    "include" => {
                        let inc_target = rest.trim();
                        if inc_target.starts_with('<') && inc_target.ends_with('>') {
                            // System header: cleanly comment out so standalone C++ compiles cleanly.
                            out.push_str("// #include ");
                            out.push_str(inc_target);
                            out.push('\n');
                        } else if inc_target.starts_with('"') && inc_target.ends_with('"') && inc_target.len() >= 2 {
                            let rel = &inc_target[1..inc_target.len() - 1];
                            let resolved = match base_dir {
                                Some(dir) => dir.join(rel),
                                None => PathBuf::from(rel),
                            };
                            let canonical = canonicalize_or_norm(&resolved);
                            if state.pragma_once.contains(&canonical) {
                                out.push_str("// skipped #pragma once include\n");
                            } else if state.active_includes.contains(&canonical) {
                                return Err(format!(
                                    "line {}: cyclic #include detected for '{}'",
                                    line_no,
                                    resolved.display()
                                ));
                            } else if let Some(cache_ref) = cache.as_deref_mut() {
                                let expanded = preprocess_include_cached(
                                    &canonical,
                                    rel,
                                    line_no,
                                    state,
                                    cache_ref,
                                )?;
                                out.push_str(&expanded);
                                if !expanded.ends_with('\n') {
                                    out.push('\n');
                                }
                            } else {
                                let inc_src = std::fs::read_to_string(&canonical).map_err(|e| {
                                    format!(
                                        "line {}: failed to #include \"{}\": {}",
                                        line_no, rel, e
                                    )
                                })?;
                                state.active_includes.insert(canonical.clone());
                                let expanded = preprocess_inner(
                                    &inc_src,
                                    canonical.parent(),
                                    Some(&canonical),
                                    state,
                                    None,
                                );
                                state.active_includes.remove(&canonical);
                                let expanded = expanded?;
                                out.push_str(&expanded);
                                if !expanded.ends_with('\n') {
                                    out.push('\n');
                                }
                            }
                        } else {
                            return Err(format!(
                                "line {}: malformed #include directive: {}",
                                line_no, rest
                            ));
                        }
                    }
                    "error" => {
                        return Err(format!("line {}: #error {}", line_no, rest));
                    }
                    "" => {
                        // Null directive `#`
                        out.push('\n');
                    }
                    _ => {
                        // Unknown directive (e.g. #line, #warning): comment out safely
                        out.push_str("// #");
                        out.push_str(kw);
                        if !rest.is_empty() {
                            out.push(' ');
                            out.push_str(&rest);
                        }
                        out.push('\n');
                    }
                }
                continue;
            }
        }

        if !is_active {
            out.push('\n');
            continue;
        }

        if state.macros.is_empty() {
            in_block_comment = track_block_comment_state(line, in_block_comment);
            out.push_str(line);
            out.push('\n');
        } else {
            let (expanded, next_bc) =
                expand_line_with_comments(line, &state.macros, in_block_comment);
            in_block_comment = next_bc;
            out.push_str(&expanded);
            out.push('\n');
        }
    }

    if !cond_stack.is_empty() {
        return Err("unterminated #if/#ifdef/#ifndef block (missing #endif)".to_string());
    }

    // Preserve absence of trailing newline if original had none and we only added one
    if !ends_with_newline && out.ends_with('\n') {
        out.pop();
    }

    Ok(out)
}

fn preprocess_include_cached(
    canonical: &PathBuf,
    rel: &str,
    line_no: usize,
    state: &mut PreprocState,
    cache: &mut PreprocCache,
) -> Result<String, String> {
    if let Some(entry) = cache.headers.get(canonical) {
        if let Some(snap) = entry.snapshots.iter().find(|snap| {
            snap.entry_macros == state.macros
                && !snap
                    .included_headers
                    .iter()
                    .any(|h| state.pragma_once.contains(h) || state.active_includes.contains(h))
        }) {
            let expanded = snap.expanded.clone();
            let removed = snap.removed_macros.clone();
            let added = snap.added_macros.clone();
            let new_po = snap.new_pragma_once.clone();
            let inc_hdrs = snap.included_headers.clone();

            cache.hits += 1;
            for name in &removed {
                state.macros.remove(name);
            }
            for (name, def) in added {
                state.macros.insert(name, def);
            }
            for p in new_po {
                state.pragma_once.insert(p);
            }
            state.included_log.extend(inc_hdrs);
            return Ok(expanded);
        }
    }

    cache.misses += 1;

    let (lines, ends_with_newline) = if let Some(entry) = cache.headers.get(canonical) {
        (entry.lines.clone(), entry.ends_with_newline)
    } else {
        let inc_src = std::fs::read_to_string(canonical)
            .map_err(|e| format!("line {}: failed to #include \"{}\": {}", line_no, rel, e))?;
        let lines = join_continued_lines(&inc_src);
        let ewn = inc_src.ends_with('\n');
        cache.headers.insert(
            canonical.clone(),
            CachedHeader {
                lines: lines.clone(),
                ends_with_newline: ewn,
                snapshots: Vec::new(),
            },
        );
        (lines, ewn)
    };

    let before_macros = state.macros.clone();
    let before_pragma_once = state.pragma_once.clone();
    let log_start = state.included_log.len();
    state.included_log.push(canonical.clone());

    state.active_includes.insert(canonical.clone());
    let cap_hint: usize = lines.iter().map(|l| l.len() + 1).sum();
    let expanded_res = preprocess_lines(
        &lines,
        ends_with_newline,
        cap_hint,
        canonical.parent(),
        Some(canonical.as_path()),
        state,
        Some(cache),
    );
    state.active_includes.remove(canonical);
    let expanded = expanded_res?;

    let mut added_macros = Vec::new();
    for (k, v) in &state.macros {
        if before_macros.get(k) != Some(v) {
            added_macros.push((k.clone(), v.clone()));
        }
    }
    let mut removed_macros = Vec::new();
    for k in before_macros.keys() {
        if !state.macros.contains_key(k) {
            removed_macros.push(k.clone());
        }
    }
    let mut new_pragma_once = Vec::new();
    for p in &state.pragma_once {
        if !before_pragma_once.contains(p) {
            new_pragma_once.push(p.clone());
        }
    }
    let mut included_headers = Vec::new();
    let mut seen = HashSet::new();
    for p in &state.included_log[log_start..] {
        if seen.insert(p.clone()) {
            included_headers.push(p.clone());
        }
    }

    if let Some(entry) = cache.headers.get_mut(canonical) {
        if entry.snapshots.len() < 8 {
            entry.snapshots.push(PchSnapshot {
                entry_macros: before_macros,
                expanded: expanded.clone(),
                added_macros,
                removed_macros,
                new_pragma_once,
                included_headers,
            });
        }
    }

    Ok(expanded)
}

fn split_directive_keyword(s: &str) -> (&str, &str) {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && is_ident_cont(bytes[i]) {
        i += 1;
    }
    (&s[..i], &s[i..])
}

fn parse_define(
    rest_raw: &str,
    macros: &mut HashMap<String, MacroDef>,
    line_no: usize,
) -> Result<(), String> {
    let cleaned = strip_line_comments(rest_raw);
    let trimmed = cleaned.trim_start();
    let bytes = trimmed.as_bytes();
    if bytes.is_empty() || !is_ident_start(bytes[0]) {
        return Err(format!("line {}: expected macro name after #define", line_no));
    }
    let mut i = 1;
    while i < bytes.len() && is_ident_cont(bytes[i]) {
        i += 1;
    }
    let name = trimmed[..i].to_string();
    let after_name = &trimmed[i..];

    // Function-like macro ONLY when '(' immediately follows name with NO whitespace!
    if let Some(after_lparen) = after_name.strip_prefix('(') {
        let close_idx = after_lparen.find(')').ok_or_else(|| {
            format!("line {}: unterminated parameter list in #define {}", line_no, name)
        })?;
        let params_str = &after_lparen[..close_idx];
        let mut params = Vec::new();
        for p in params_str.split(',') {
            let pt = p.trim();
            if !pt.is_empty() {
                params.push(pt.to_string());
            }
        }
        let body = after_lparen[close_idx + 1..].trim().to_string();
        macros.insert(
            name,
            MacroDef {
                params: Some(params),
                body,
            },
        );
    } else {
        let body = after_name.trim().to_string();
        macros.insert(name, MacroDef { params: None, body });
    }
    Ok(())
}

fn track_block_comment_state(line: &str, mut in_bc: bool) -> bool {
    let b = line.as_bytes();
    let n = b.len();
    let mut i = 0;
    let mut in_str = false;
    let mut in_chr = false;
    while i < n {
        if in_bc {
            if b[i] == b'*' && i + 1 < n && b[i + 1] == b'/' {
                in_bc = false;
                i += 2;
            } else {
                i += 1;
            }
        } else if in_str {
            if b[i] == b'\\' && i + 1 < n {
                i += 2;
            } else if b[i] == b'"' {
                in_str = false;
                i += 1;
            } else {
                i += 1;
            }
        } else if in_chr {
            if b[i] == b'\\' && i + 1 < n {
                i += 2;
            } else if b[i] == b'\'' {
                in_chr = false;
                i += 1;
            } else {
                i += 1;
            }
        } else if b[i] == b'"' {
            in_str = true;
            i += 1;
        } else if b[i] == b'\'' {
            in_chr = true;
            i += 1;
        } else if b[i] == b'/' && i + 1 < n && b[i + 1] == b'/' {
            break;
        } else if b[i] == b'/' && i + 1 < n && b[i + 1] == b'*' {
            in_bc = true;
            i += 2;
        } else {
            i += 1;
        }
    }
    in_bc
}

fn expand_line_with_comments(
    line: &str,
    macros: &HashMap<String, MacroDef>,
    in_bc: bool,
) -> (String, bool) {
    let mut expanding = HashSet::new();
    expand_text(line, macros, &mut expanding, in_bc, 0)
}

fn expand_text(
    input: &str,
    macros: &HashMap<String, MacroDef>,
    expanding: &mut HashSet<String>,
    mut in_bc: bool,
    depth: usize,
) -> (String, bool) {
    if depth > 64 {
        return (input.to_string(), in_bc);
    }
    let bytes = input.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0;

    while i < n {
        if in_bc {
            if bytes[i] == b'*' && i + 1 < n && bytes[i + 1] == b'/' {
                out.push_str("*/");
                in_bc = false;
                i += 2;
            } else {
                let ch = input[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
            continue;
        }

        let b = bytes[i];
        // Line comment
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            out.push_str(&input[i..]);
            break;
        }
        // Block comment start
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            out.push_str("/*");
            in_bc = true;
            i += 2;
            continue;
        }
        // String literal
        if b == b'"' {
            let start = i;
            i += 1;
            while i < n {
                if bytes[i] == b'\\' && i + 1 < n {
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            out.push_str(&input[start..i]);
            continue;
        }
        // Char literal
        if b == b'\'' {
            let start = i;
            i += 1;
            while i < n {
                if bytes[i] == b'\\' && i + 1 < n {
                    i += 2;
                } else if bytes[i] == b'\'' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            out.push_str(&input[start..i]);
            continue;
        }
        // Identifier -> check macro table
        if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < n && is_ident_cont(bytes[i]) {
                i += 1;
            }
            let ident = &input[start..i];
            if !expanding.contains(ident) {
                if let Some(def) = macros.get(ident) {
                    if let Some(params) = &def.params {
                        // Look for '(' (allowing whitespace before '(' at call site)
                        let mut j = i;
                        while j < n && bytes[j].is_ascii_whitespace() {
                            j += 1;
                        }
                        if j < n && bytes[j] == b'(' {
                            if let Some((args, after_call)) = parse_macro_call_args(input, j) {
                                if args.len() == params.len()
                                    || (params.is_empty() && args.len() == 1 && args[0].is_empty())
                                {
                                    // Expand arguments first
                                    let mut expanded_args = Vec::with_capacity(params.len());
                                    for a in args.iter().take(params.len()) {
                                        let (ea, _) = expand_text(a, macros, expanding, false, depth + 1);
                                        expanded_args.push(ea);
                                    }
                                    let substituted = substitute_params(&def.body, params, &expanded_args);
                                    expanding.insert(ident.to_string());
                                    let (res, _) = expand_text(&substituted, macros, expanding, false, depth + 1);
                                    expanding.remove(ident);
                                    out.push_str(&res);
                                    i = after_call;
                                    continue;
                                }
                            }
                        }
                    } else {
                        expanding.insert(ident.to_string());
                        let (res, _) = expand_text(&def.body, macros, expanding, false, depth + 1);
                        expanding.remove(ident);
                        out.push_str(&res);
                        continue;
                    }
                }
            }
            out.push_str(ident);
            continue;
        }

        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    (out, in_bc)
}

/// Parse `(arg0, arg1, ...)` starting at `open_paren_idx`, respecting nested parens and quotes.
fn parse_macro_call_args(input: &str, open_paren_idx: usize) -> Option<(Vec<String>, usize)> {
    let bytes = input.as_bytes();
    let n = bytes.len();
    debug_assert_eq!(bytes[open_paren_idx], b'(');
    let mut i = open_paren_idx + 1;
    let mut depth = 1usize;
    let mut args = Vec::new();
    let mut arg_start = i;

    while i < n {
        let b = bytes[i];
        if b == b'"' {
            i += 1;
            while i < n {
                if bytes[i] == b'\\' && i + 1 < n {
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        if b == b'\'' {
            i += 1;
            while i < n {
                if bytes[i] == b'\\' && i + 1 < n {
                    i += 2;
                } else if bytes[i] == b'\'' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth -= 1;
            if depth == 0 {
                args.push(input[arg_start..i].trim().to_string());
                return Some((args, i + 1));
            }
        } else if b == b',' && depth == 1 {
            args.push(input[arg_start..i].trim().to_string());
            arg_start = i + 1;
        }
        i += 1;
    }
    None
}

/// Replace parameter identifiers in a macro body with argument strings (outside string/char literals).
fn substitute_params(body: &str, params: &[String], args: &[String]) -> String {
    let bytes = body.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(body.len());
    let mut i = 0;

    while i < n {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            let q = b;
            let start = i;
            i += 1;
            while i < n {
                if bytes[i] == b'\\' && i + 1 < n {
                    i += 2;
                } else if bytes[i] == q {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            out.push_str(&body[start..i]);
            continue;
        }
        if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < n && is_ident_cont(bytes[i]) {
                i += 1;
            }
            let ident = &body[start..i];
            if let Some(pos) = params.iter().position(|p| p == ident) {
                out.push_str(&args[pos]);
            } else {
                out.push_str(ident);
            }
            continue;
        }
        let ch = body[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

// ============================================================================
// `#if` / `#elif` constant expression evaluator
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum IfTok {
    Num(i64),
    LParen,
    RParen,
    Bang,
    Tilde,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Lt,
    Le,
    Gt,
    Ge,
    EqEq,
    NotEq,
    BitAnd,
    BitOr,
    BitXor,
    AndAnd,
    OrOr,
    Shl,
    Shr,
}

fn eval_if_expr(expr: &str, macros: &HashMap<String, MacroDef>) -> Result<i64, String> {
    // Step 1: resolve `defined(NAME)` and `defined NAME` before macro expansion
    let pre = resolve_defined_ops(expr, macros);
    // Step 2: expand remaining macros
    let mut expanding = HashSet::new();
    let (expanded, _) = expand_text(&pre, macros, &mut expanding, false, 0);
    // Step 3: tokenize (remaining unknown identifiers evaluate to 0 per C/C++ standard)
    let toks = lex_if_expr(&expanded);
    if toks.is_empty() {
        return Ok(0);
    }
    let mut pos = 0;
    parse_if_or(&toks, &mut pos)
}

fn resolve_defined_ops(expr: &str, macros: &HashMap<String, MacroDef>) -> String {
    let bytes = expr.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0;
    while i < n {
        if is_ident_start(bytes[i]) {
            let start = i;
            i += 1;
            while i < n && is_ident_cont(bytes[i]) {
                i += 1;
            }
            let word = &expr[start..i];
            if word == "defined" {
                let mut j = i;
                while j < n && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let has_paren = j < n && bytes[j] == b'(';
                if has_paren {
                    j += 1;
                    while j < n && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                }
                let name_start = j;
                while j < n && is_ident_cont(bytes[j]) {
                    j += 1;
                }
                let name = &expr[name_start..j];
                if has_paren {
                    while j < n && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < n && bytes[j] == b')' {
                        j += 1;
                    }
                }
                out.push(if macros.contains_key(name) { '1' } else { '0' });
                i = j;
                continue;
            }
            out.push_str(word);
        } else {
            let ch = expr[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn lex_if_expr(s: &str) -> Vec<IfTok> {
    let b = s.as_bytes();
    let n = b.len();
    let mut toks = Vec::new();
    let mut i = 0;
    while i < n {
        if b[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b[i].is_ascii_digit() {
            let start = i;
            while i < n && is_ident_cont(b[i]) {
                i += 1;
            }
            let raw = &s[start..i];
            let trimmed = raw.trim_end_matches(|c: char| matches!(c, 'u' | 'U' | 'l' | 'L'));
            let val = if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
                i64::from_str_radix(hex, 16).unwrap_or(0)
            } else if let Some(bin) = trimmed.strip_prefix("0b").or_else(|| trimmed.strip_prefix("0B")) {
                i64::from_str_radix(bin, 2).unwrap_or(0)
            } else {
                trimmed.parse::<i64>().unwrap_or(0)
            };
            toks.push(IfTok::Num(val));
            continue;
        }
        if is_ident_start(b[i]) {
            let start = i;
            while i < n && is_ident_cont(b[i]) {
                i += 1;
            }
            let ident = &s[start..i];
            let val = if ident == "true" { 1 } else { 0 };
            toks.push(IfTok::Num(val));
            continue;
        }
        let two = if i + 1 < n { &b[i..i + 2] } else { &b[i..i + 1] };
        match two {
            b"&&" => { toks.push(IfTok::AndAnd); i += 2; continue; }
            b"||" => { toks.push(IfTok::OrOr); i += 2; continue; }
            b"==" => { toks.push(IfTok::EqEq); i += 2; continue; }
            b"!=" => { toks.push(IfTok::NotEq); i += 2; continue; }
            b"<=" => { toks.push(IfTok::Le); i += 2; continue; }
            b">=" => { toks.push(IfTok::Ge); i += 2; continue; }
            b"<<" => { toks.push(IfTok::Shl); i += 2; continue; }
            b">>" => { toks.push(IfTok::Shr); i += 2; continue; }
            _ => {}
        }
        match b[i] {
            b'(' => toks.push(IfTok::LParen),
            b')' => toks.push(IfTok::RParen),
            b'!' => toks.push(IfTok::Bang),
            b'~' => toks.push(IfTok::Tilde),
            b'+' => toks.push(IfTok::Plus),
            b'-' => toks.push(IfTok::Minus),
            b'*' => toks.push(IfTok::Star),
            b'/' => toks.push(IfTok::Slash),
            b'%' => toks.push(IfTok::Percent),
            b'<' => toks.push(IfTok::Lt),
            b'>' => toks.push(IfTok::Gt),
            b'&' => toks.push(IfTok::BitAnd),
            b'|' => toks.push(IfTok::BitOr),
            b'^' => toks.push(IfTok::BitXor),
            _ => {}
        }
        i += 1;
    }
    toks
}

fn parse_if_or(toks: &[IfTok], pos: &mut usize) -> Result<i64, String> {
    let mut lhs = parse_if_and(toks, pos)?;
    while *pos < toks.len() && toks[*pos] == IfTok::OrOr {
        *pos += 1;
        let rhs = parse_if_and(toks, pos)?;
        lhs = if lhs != 0 || rhs != 0 { 1 } else { 0 };
    }
    Ok(lhs)
}

fn parse_if_and(toks: &[IfTok], pos: &mut usize) -> Result<i64, String> {
    let mut lhs = parse_if_bitor(toks, pos)?;
    while *pos < toks.len() && toks[*pos] == IfTok::AndAnd {
        *pos += 1;
        let rhs = parse_if_bitor(toks, pos)?;
        lhs = if lhs != 0 && rhs != 0 { 1 } else { 0 };
    }
    Ok(lhs)
}

fn parse_if_bitor(toks: &[IfTok], pos: &mut usize) -> Result<i64, String> {
    let mut lhs = parse_if_bitxor(toks, pos)?;
    while *pos < toks.len() && toks[*pos] == IfTok::BitOr {
        *pos += 1;
        let rhs = parse_if_bitxor(toks, pos)?;
        lhs |= rhs;
    }
    Ok(lhs)
}

fn parse_if_bitxor(toks: &[IfTok], pos: &mut usize) -> Result<i64, String> {
    let mut lhs = parse_if_bitand(toks, pos)?;
    while *pos < toks.len() && toks[*pos] == IfTok::BitXor {
        *pos += 1;
        let rhs = parse_if_bitand(toks, pos)?;
        lhs ^= rhs;
    }
    Ok(lhs)
}

fn parse_if_bitand(toks: &[IfTok], pos: &mut usize) -> Result<i64, String> {
    let mut lhs = parse_if_eq(toks, pos)?;
    while *pos < toks.len() && toks[*pos] == IfTok::BitAnd {
        *pos += 1;
        let rhs = parse_if_eq(toks, pos)?;
        lhs &= rhs;
    }
    Ok(lhs)
}

fn parse_if_eq(toks: &[IfTok], pos: &mut usize) -> Result<i64, String> {
    let mut lhs = parse_if_rel(toks, pos)?;
    while *pos < toks.len() {
        match toks[*pos] {
            IfTok::EqEq => {
                *pos += 1;
                let rhs = parse_if_rel(toks, pos)?;
                lhs = if lhs == rhs { 1 } else { 0 };
            }
            IfTok::NotEq => {
                *pos += 1;
                let rhs = parse_if_rel(toks, pos)?;
                lhs = if lhs != rhs { 1 } else { 0 };
            }
            _ => break,
        }
    }
    Ok(lhs)
}

fn parse_if_rel(toks: &[IfTok], pos: &mut usize) -> Result<i64, String> {
    let mut lhs = parse_if_shift(toks, pos)?;
    while *pos < toks.len() {
        match toks[*pos] {
            IfTok::Lt => {
                *pos += 1;
                let rhs = parse_if_shift(toks, pos)?;
                lhs = if lhs < rhs { 1 } else { 0 };
            }
            IfTok::Le => {
                *pos += 1;
                let rhs = parse_if_shift(toks, pos)?;
                lhs = if lhs <= rhs { 1 } else { 0 };
            }
            IfTok::Gt => {
                *pos += 1;
                let rhs = parse_if_shift(toks, pos)?;
                lhs = if lhs > rhs { 1 } else { 0 };
            }
            IfTok::Ge => {
                *pos += 1;
                let rhs = parse_if_shift(toks, pos)?;
                lhs = if lhs >= rhs { 1 } else { 0 };
            }
            _ => break,
        }
    }
    Ok(lhs)
}

fn parse_if_shift(toks: &[IfTok], pos: &mut usize) -> Result<i64, String> {
    let mut lhs = parse_if_add(toks, pos)?;
    while *pos < toks.len() {
        match toks[*pos] {
            IfTok::Shl => {
                *pos += 1;
                let rhs = parse_if_add(toks, pos)?;
                lhs = lhs.wrapping_shl(rhs as u32);
            }
            IfTok::Shr => {
                *pos += 1;
                let rhs = parse_if_add(toks, pos)?;
                lhs = lhs.wrapping_shr(rhs as u32);
            }
            _ => break,
        }
    }
    Ok(lhs)
}

fn parse_if_add(toks: &[IfTok], pos: &mut usize) -> Result<i64, String> {
    let mut lhs = parse_if_mul(toks, pos)?;
    while *pos < toks.len() {
        match toks[*pos] {
            IfTok::Plus => {
                *pos += 1;
                let rhs = parse_if_mul(toks, pos)?;
                lhs = lhs.wrapping_add(rhs);
            }
            IfTok::Minus => {
                *pos += 1;
                let rhs = parse_if_mul(toks, pos)?;
                lhs = lhs.wrapping_sub(rhs);
            }
            _ => break,
        }
    }
    Ok(lhs)
}

fn parse_if_mul(toks: &[IfTok], pos: &mut usize) -> Result<i64, String> {
    let mut lhs = parse_if_unary(toks, pos)?;
    while *pos < toks.len() {
        match toks[*pos] {
            IfTok::Star => {
                *pos += 1;
                let rhs = parse_if_unary(toks, pos)?;
                lhs = lhs.wrapping_mul(rhs);
            }
            IfTok::Slash => {
                *pos += 1;
                let rhs = parse_if_unary(toks, pos)?;
                if rhs == 0 {
                    return Err("division by zero in #if expression".to_string());
                }
                lhs = lhs.wrapping_div(rhs);
            }
            IfTok::Percent => {
                *pos += 1;
                let rhs = parse_if_unary(toks, pos)?;
                if rhs == 0 {
                    return Err("modulo by zero in #if expression".to_string());
                }
                lhs = lhs.wrapping_rem(rhs);
            }
            _ => break,
        }
    }
    Ok(lhs)
}

fn parse_if_unary(toks: &[IfTok], pos: &mut usize) -> Result<i64, String> {
    if *pos >= toks.len() {
        return Ok(0);
    }
    match toks[*pos] {
        IfTok::Bang => {
            *pos += 1;
            let v = parse_if_unary(toks, pos)?;
            Ok(if v == 0 { 1 } else { 0 })
        }
        IfTok::Tilde => {
            *pos += 1;
            let v = parse_if_unary(toks, pos)?;
            Ok(!v)
        }
        IfTok::Minus => {
            *pos += 1;
            let v = parse_if_unary(toks, pos)?;
            Ok(v.wrapping_neg())
        }
        IfTok::Plus => {
            *pos += 1;
            parse_if_unary(toks, pos)
        }
        IfTok::LParen => {
            *pos += 1;
            let v = parse_if_or(toks, pos)?;
            if *pos < toks.len() && toks[*pos] == IfTok::RParen {
                *pos += 1;
            }
            Ok(v)
        }
        IfTok::Num(n) => {
            *pos += 1;
            Ok(n)
        }
        _ => {
            *pos += 1;
            Ok(0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_headers_commented_out() {
        let src = "#include <cstdint>\n#include <cmath>\nint64_t f() { return 1; }\n";
        let out = preprocess_str(src, None).unwrap();
        assert!(out.contains("// #include <cstdint>"));
        assert!(out.contains("// #include <cmath>"));
        assert!(out.contains("int64_t f() { return 1; }"));
    }

    #[test]
    fn object_and_function_macros() {
        let src = "\
#define BASE 10
#define ADD(a, b) ((a) + (b))
#define PAREN_OBJ (1 + 2)
int64_t f(int64_t x) {
    const char* s = \"ADD(1, 2) BASE\";
    return ADD(x, BASE) + ADD(f(1), (2 + 3)) + PAREN_OBJ;
}
#undef BASE
int64_t g() { return BASE; }
";
        let out = preprocess_str(src, None).unwrap();
        assert!(out.contains("\"ADD(1, 2) BASE\""));
        assert!(out.contains("((x) + (10)) + ((f(1)) + ((2 + 3))) + (1 + 2)"));
        assert!(out.contains("int64_t g() { return BASE; }"));
    }

    #[test]
    fn conditionals_ifdef_ifndef_if_else() {
        let src = "\
#define FLAG
#ifdef FLAG
int64_t a = 1;
#else
int64_t a = 999;
#endif
#ifndef MISSING
int64_t b = 2;
#endif
#if 0
int64_t dead = 0;
#elif 1
int64_t c = 3;
#else
int64_t dead2 = 0;
#endif
#if defined(FLAG) && !defined(MISSING)
int64_t d = 4;
#endif
";
        let out = preprocess_str(src, None).unwrap();
        assert!(out.contains("int64_t a = 1;"));
        assert!(!out.contains("999"));
        assert!(out.contains("int64_t b = 2;"));
        assert!(!out.contains("dead"));
        assert!(out.contains("int64_t c = 3;"));
        assert!(out.contains("int64_t d = 4;"));
    }

    #[test]
    fn local_include_pragma_once_and_cycle_guard() {
        let tmp = std::env::temp_dir().join(format!(
            "gpucxx_preproc_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let hdr = tmp.join("math.hpp");
        std::fs::write(&hdr, "#pragma once\n#define MUL2(x) ((x) * 2)\nint64_t helper() { return 7; }\n").unwrap();

        let main_cpp = tmp.join("main.cpp");
        std::fs::write(
            &main_cpp,
            "#include \"math.hpp\"\n#include \"math.hpp\"\nint64_t run(int64_t x) { return MUL2(x) + helper(); }\n",
        )
        .unwrap();

        let out = preprocess_file(&main_cpp).unwrap();
        assert_eq!(out.matches("int64_t helper()").count(), 1);
        assert!(out.contains("return ((x) * 2) + helper();"));

        // Cycle test without #pragma once
        let cyc_a = tmp.join("a.hpp");
        let cyc_b = tmp.join("b.hpp");
        std::fs::write(&cyc_a, "#include \"b.hpp\"\n").unwrap();
        std::fs::write(&cyc_b, "#include \"a.hpp\"\n").unwrap();
        let err = preprocess_file(&cyc_a).unwrap_err();
        assert!(err.contains("cyclic"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn recursive_macro_terminates() {
        let src = "#define SELF SELF + 1\nint64_t x = SELF;\n";
        let out = preprocess_str(src, None).unwrap();
        assert!(out.contains("int64_t x = SELF + 1;"));
    }

    #[test]
    fn pch_cache_reuses_shared_header_across_translation_units() {
        let tmp = std::env::temp_dir().join(format!(
            "gpucxx_preproc_pch_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let base_hdr = tmp.join("base.hpp");
        std::fs::write(
            &base_hdr,
            "#pragma once\n#define BASE_BIAS 100\nint64_t base_fn(int64_t x) { return x + BASE_BIAS; }\n",
        )
        .unwrap();

        let common_hdr = tmp.join("common.hpp");
        std::fs::write(
            &common_hdr,
            "#pragma once\n#include \"base.hpp\"\n#define SCALE_ADD(a, b) (((a) * 3) + (b))\nint64_t common_helper(int64_t v) { return base_fn(v); }\n",
        )
        .unwrap();

        let tu1 = tmp.join("unit1.cpp");
        std::fs::write(
            &tu1,
            "#include \"common.hpp\"\n#include \"common.hpp\"\nint64_t f1(int64_t x) { return SCALE_ADD(x, BASE_BIAS) + common_helper(x); }\n",
        )
        .unwrap();

        let tu2 = tmp.join("unit2.cpp");
        std::fs::write(
            &tu2,
            "#include \"common.hpp\"\nint64_t f2(int64_t y) { return SCALE_ADD(y, 7) + common_helper(y); }\n",
        )
        .unwrap();

        let tu3 = tmp.join("unit3.cpp");
        std::fs::write(
            &tu3,
            "#include \"common.hpp\"\n#include \"base.hpp\"\nint64_t f3(int64_t z) { return base_fn(z); }\n",
        )
        .unwrap();

        let mut cache = PreprocCache::new();
        assert_eq!(cache.hits(), 0);
        assert_eq!(cache.misses(), 0);
        assert_eq!(cache.cached_headers(), 0);

        let c_out1 = cache.preprocess_file(&tu1).unwrap();
        let ref_out1 = preprocess_file(&tu1).unwrap();
        assert_eq!(c_out1, ref_out1);
        assert_eq!(cache.cached_headers(), 2); // common.hpp + base.hpp
        assert_eq!(cache.misses(), 2);
        assert_eq!(cache.hits(), 0);

        let c_out2 = cache.preprocess_file(&tu2).unwrap();
        let ref_out2 = preprocess_file(&tu2).unwrap();
        assert_eq!(c_out2, ref_out2);
        assert_eq!(cache.hits(), 1);
        assert_eq!(cache.misses(), 2);

        let c_out3 = cache.preprocess_file(&tu3).unwrap();
        let ref_out3 = preprocess_file(&tu3).unwrap();
        assert_eq!(c_out3, ref_out3);
        assert!(cache.hits() >= 2);
        assert_eq!(cache.misses(), 2);
        assert_eq!(c_out3.matches("int64_t base_fn").count(), 1);

        // Context-sensitive header (#ifdef FLAG) produces distinct snapshots per macro state
        let cfg_hdr = tmp.join("cfg.hpp");
        std::fs::write(
            &cfg_hdr,
            "#pragma once\n#ifdef FAST_PATH\nint64_t mode() { return 2; }\n#else\nint64_t mode() { return 1; }\n#endif\n",
        )
        .unwrap();
        let tu_slow = tmp.join("slow.cpp");
        let tu_fast1 = tmp.join("fast1.cpp");
        let tu_fast2 = tmp.join("fast2.cpp");
        std::fs::write(&tu_slow, "#include \"cfg.hpp\"\n").unwrap();
        std::fs::write(&tu_fast1, "#define FAST_PATH 1\n#include \"cfg.hpp\"\n").unwrap();
        std::fs::write(&tu_fast2, "#define FAST_PATH 1\n#include \"cfg.hpp\"\n").unwrap();

        let hits_before = cache.hits();
        assert_eq!(
            cache.preprocess_file(&tu_slow).unwrap(),
            preprocess_file(&tu_slow).unwrap()
        );
        assert_eq!(
            cache.preprocess_file(&tu_fast1).unwrap(),
            preprocess_file(&tu_fast1).unwrap()
        );
        let fast2_out = cache.preprocess_file(&tu_fast2).unwrap();
        assert_eq!(fast2_out, preprocess_file(&tu_fast2).unwrap());
        assert!(fast2_out.contains("return 2;"));
        assert!(cache.hits() > hits_before);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
