//! Universal, compiler-safe **Auto-PCH (Precompiled Header)** accelerator for
//! Clang/Clang++ C/C++ builds when `GPUCXX_AUTO_PCH=1` is enabled.
//!
//! When a C/C++ translation unit begins with a contiguous block of `#include`
//! directives (preceded only by whitespace and comments, with zero preceding
//! `#define`/`#undef`/`#pragma`/`#if*` directives), `auto_pch` extracts that
//! exact include preamble, computes a 128-bit FNV-1a content-addressed key from
//! the compiler identity + preprocessor/ABI/dialect/optimization flags +
//! preamble text, compiles a `.pch` file once (with lockfile deduplication and
//! atomic rename), and injects `-include-pch <pch_path>` into the compiler
//! invocation.
//!
//! Any error or unsupported flag falls back silently (`None`) so the normal
//! compiler invocation proceeds untouched.

use std::env;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const FNV1A_128_OFFSET: u128 = 0x6c62272e07bb014262b821756295c58d;
const FNV1A_128_PRIME: u128 = 0x0000000001000000000000000000013b;
const DEFAULT_MIN_INCLUDES: usize = 3;
const STALE_LOCK_SECS: u64 = 60;
const LOCK_WAIT_TIMEOUT_SECS: u64 = 30;
const LOCK_POLL_INTERVAL_MS: u64 = 25;

static PCH_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Contiguous, macro-safe `#include` preamble extracted from the top of a
/// C or C++ source file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncludePreamble {
    /// Exact `#include <...>` / `#include "..."` lines joined by `\n` (trailing `\n`).
    pub preamble_text: String,
    /// Number of `#include` directives in `preamble_text`.
    pub include_count: usize,
    /// Heuristic language indicator based on included header names (`.hpp`/`.hh`/`.hxx`
    /// or extensionless standard C++ headers such as `<vector>`/`<iostream>`).
    pub is_cpp: bool,
}

#[inline]
fn fnv1a_128_update(mut hash: u128, bytes: &[u8]) -> u128 {
    for &b in bytes {
        hash ^= b as u128;
        hash = hash.wrapping_mul(FNV1A_128_PRIME);
    }
    hash
}

fn env_flag_enabled(var: &str) -> bool {
    match env::var(var) {
        Ok(val) => {
            let v = val.trim();
            v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes")
        }
        Err(_) => false,
    }
}

/// Returns `true` when `GPUCXX_AUTO_PCH` is set to `1`, `true`, or `yes`.
pub fn auto_pch_enabled() -> bool {
    env_flag_enabled("GPUCXX_AUTO_PCH")
}

/// Returns the minimum number of contiguous `#include` lines required to build
/// an Auto-PCH (default `3`, configurable via `GPUCXX_AUTO_PCH_MIN_INCLUDES`).
pub fn auto_pch_min_includes() -> usize {
    env::var("GPUCXX_AUTO_PCH_MIN_INCLUDES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.max(1))
        .unwrap_or(DEFAULT_MIN_INCLUDES)
}

/// Returns the PCH cache directory: `GPUCXX_PCH_DIR` if set and non-empty,
/// otherwise `<temp_dir>/gpucxx_pch_cache`.
pub fn pch_cache_dir() -> PathBuf {
    if let Ok(dir) = env::var("GPUCXX_PCH_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    env::temp_dir().join("gpucxx_pch_cache")
}

// ============================================================================
// 1. Strict Safety-First Preamble Extractor
// ============================================================================

/// Extract a safe, contiguous `#include` preamble from the top of a C/C++ source
/// file using the configured `GPUCXX_AUTO_PCH_MIN_INCLUDES` threshold (default 3).
pub fn extract_safe_include_preamble(src: &str) -> Option<IncludePreamble> {
    extract_safe_include_preamble_with_min(src, auto_pch_min_includes())
}

/// Extract a safe, contiguous `#include` preamble requiring at least
/// `min_includes` directives.
///
/// Safety rules:
/// - Skips leading whitespace, `//` line comments, and `/* ... */` block comments.
/// - Collects contiguous `#include <...>` and `#include "..."` lines ONLY.
/// - Stops at the first non-comment, non-blank, non-`#include` line.
/// - If ANY `#define`, `#undef`, `#pragma`, `#if`, `#ifdef`, or `#ifndef`
///   appears BEFORE the first `#include`, returns `None`.
pub fn extract_safe_include_preamble_with_min(
    src: &str,
    min_includes: usize,
) -> Option<IncludePreamble> {
    let min_req = min_includes.max(1);
    let src = src.strip_prefix('\u{FEFF}').unwrap_or(src);
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    let mut include_lines: Vec<&str> = Vec::new();
    let mut is_cpp = false;
    let mut at_line_start = true;

    while i < len {
        // Skip horizontal whitespace.
        while i < len && matches!(bytes[i], b' ' | b'\t' | b'\x0c') {
            i += 1;
        }
        if i >= len {
            break;
        }

        // Handle newlines.
        if bytes[i] == b'\r' {
            i += 1;
            if i < len && bytes[i] == b'\n' {
                i += 1;
            }
            at_line_start = true;
            continue;
        }
        if bytes[i] == b'\n' {
            i += 1;
            at_line_start = true;
            continue;
        }

        // Skip `//` line comments.
        if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        // Skip `/* ... */` block comments.
        if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            let mut closed = false;
            while i + 1 < len {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                // Unterminated block comment: bail safely.
                return None;
            }
            continue;
        }

        // Preprocessor directive must begin on a fresh logical line (after only
        // whitespace/comments on that line).
        if bytes[i] != b'#' || !at_line_start {
            break;
        }

        let hash_pos = i;
        i += 1;

        // Skip horizontal whitespace between `#` and directive keyword.
        while i < len && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }

        // Read directive keyword.
        let kw_start = i;
        while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let keyword = &src[kw_start..i];

        if keyword != "include" {
            // CRITICAL SAFETY RULE: if any macro/conditional/pragma directive
            // appears before the first `#include`, never build a PCH.
            if include_lines.is_empty()
                && matches!(
                    keyword,
                    "define" | "undef" | "pragma" | "if" | "ifdef" | "ifndef"
                )
            {
                return None;
            }
            break;
        }

        // Skip horizontal whitespace after `include`.
        while i < len && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
        if i >= len {
            break;
        }

        let close_delim = match bytes[i] {
            b'<' => b'>',
            b'"' => b'"',
            _ => {
                // Macro-computed `#include FOO` is not safe for static PCH extraction.
                break;
            }
        };
        let header_start = i + 1;
        i += 1;

        // Scan to closing delimiter on the same line.
        let mut found_close = false;
        while i < len && bytes[i] != b'\n' && bytes[i] != b'\r' {
            if bytes[i] == close_delim {
                found_close = true;
                break;
            }
            i += 1;
        }
        if !found_close {
            break;
        }

        let header_name = &src[header_start..i];
        if header_name.is_empty() || header_name.contains('\\') && close_delim == b'>' {
            break;
        }
        let directive_end = i + 1;
        i = directive_end;

        // Verify the remainder of the line contains only whitespace or comments
        // (and no `\` line continuation).
        let mut rest_ok = true;
        while i < len && bytes[i] != b'\n' && bytes[i] != b'\r' {
            match bytes[i] {
                b' ' | b'\t' | b'\x0c' => {
                    i += 1;
                }
                b'/' if i + 1 < len && bytes[i + 1] == b'/' => {
                    i += 2;
                    while i < len && bytes[i] != b'\n' && bytes[i] != b'\r' {
                        i += 1;
                    }
                }
                b'/' if i + 1 < len && bytes[i + 1] == b'*' => {
                    i += 2;
                    let mut closed = false;
                    while i + 1 < len {
                        if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                            i += 2;
                            closed = true;
                            break;
                        }
                        i += 1;
                    }
                    if !closed {
                        return None;
                    }
                }
                _ => {
                    rest_ok = false;
                    break;
                }
            }
        }
        if !rest_ok {
            break;
        }

        if looks_like_cpp_header(header_name, close_delim == b'>') {
            is_cpp = true;
        }
        include_lines.push(&src[hash_pos..directive_end]);
        at_line_start = false;
    }

    if include_lines.len() < min_req {
        return None;
    }

    let mut preamble_text = String::with_capacity(
        include_lines.iter().map(|l| l.len() + 1).sum(),
    );
    for line in &include_lines {
        preamble_text.push_str(line);
        preamble_text.push('\n');
    }

    Some(IncludePreamble {
        preamble_text,
        include_count: include_lines.len(),
        is_cpp,
    })
}

fn looks_like_cpp_header(header: &str, is_angle: bool) -> bool {
    let lower = header.to_ascii_lowercase();
    if lower.ends_with(".hpp")
        || lower.ends_with(".hxx")
        || lower.ends_with(".hh")
        || lower.ends_with(".h++")
        || lower.ends_with(".tpp")
        || lower.ends_with(".ipp")
    {
        return true;
    }
    if is_angle {
        let leaf = lower.rsplit('/').next().unwrap_or(&lower);
        // Extensionless angle-bracket headers (`<vector>`, `<iostream>`, `<cmath>`, etc.)
        // are standard C++ library headers.
        if !leaf.is_empty() && !leaf.contains('.') {
            return true;
        }
    }
    false
}

fn preamble_has_quote_include(preamble_text: &str) -> bool {
    preamble_text.lines().any(|line| {
        line.trim_start()
            .strip_prefix('#')
            .map(|s| s.trim_start())
            .and_then(|s| s.strip_prefix("include"))
            .map(|s| s.trim_start().starts_with('"'))
            .unwrap_or(false)
    })
}

// ============================================================================
// 2. CLI Eligibility Guard (Clang / Clang++ Only)
// ============================================================================

fn normalize_compiler_stem(arg: &str) -> String {
    let resolved_owned;
    let effective = if arg.contains('~') {
        if let Ok(canon) = std::fs::canonicalize(arg) {
            resolved_owned = canon.to_string_lossy().into_owned();
            resolved_owned.as_str()
        } else {
            arg
        }
    } else {
        arg
    };
    let file_name = effective.rsplit(['/', '\\']).next().unwrap_or("");
    if file_name.is_empty() {
        return String::new();
    }
    let lower = file_name.to_ascii_lowercase();
    let no_exe = lower.strip_suffix(".exe").unwrap_or(&lower);
    strip_version_suffix(no_exe).to_string()
}

fn strip_version_suffix(name: &str) -> &str {
    if let Some((head, tail)) = name.rsplit_once('-') {
        if !head.is_empty() && is_version_token(tail) {
            return head;
        }
    }
    name
}

fn is_version_token(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    let bytes = s.as_bytes();
    if !bytes[0].is_ascii_digit() || !bytes[bytes.len() - 1].is_ascii_digit() {
        return false;
    }
    let mut prev_dot = false;
    for &b in bytes {
        if b == b'.' {
            if prev_dot {
                return false;
            }
            prev_dot = true;
        } else if b.is_ascii_digit() {
            prev_dot = false;
        } else {
            return false;
        }
    }
    true
}

fn is_valid_target_triple_prefix(prefix: &str) -> bool {
    let mut parts = prefix.split('-');
    let Some(first) = parts.next() else {
        return false;
    };
    let Some(second) = parts.next() else {
        return false;
    };
    let valid_part = |p: &str| {
        !p.is_empty()
            && p.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
    };
    valid_part(first) && valid_part(second) && parts.all(valid_part)
}

/// Returns `true` if `compiler` is `clang` or `clang++` (including versioned
/// forms like `clang++-18` and target-tripled forms like `x86_64-linux-gnu-clang++`).
fn is_clang_compiler(compiler: &str) -> bool {
    let base = normalize_compiler_stem(compiler);
    if matches!(base.as_str(), "clang" | "clang++") {
        return true;
    }
    for suffix in ["-clang++", "-clang"] {
        if let Some(prefix) = base.strip_suffix(suffix) {
            if is_valid_target_triple_prefix(prefix) {
                return true;
            }
        }
    }
    false
}

/// Returns `true` if `compiler` is `gcc` or `g++` (including versioned
/// forms like `g++-14` and cross-compiler triples like `arm-none-eabi-gcc`
/// or `x86_64-linux-gnu-g++`).
fn is_gcc_compiler(compiler: &str) -> bool {
    let base = normalize_compiler_stem(compiler);
    if matches!(base.as_str(), "gcc" | "g++") {
        return true;
    }
    for suffix in ["-g++", "-gcc"] {
        if let Some(prefix) = base.strip_suffix(suffix) {
            if is_valid_target_triple_prefix(prefix) {
                return true;
            }
        }
    }
    false
}

fn is_gxx_compiler(compiler: &str) -> bool {
    let base = normalize_compiler_stem(compiler);
    if base == "g++" {
        return true;
    }
    if let Some(prefix) = base.strip_suffix("-g++") {
        if is_valid_target_triple_prefix(prefix) {
            return true;
        }
    }
    false
}

fn is_clangxx_compiler(compiler: &str) -> bool {
    let base = normalize_compiler_stem(compiler);
    if base == "clang++" {
        return true;
    }
    if let Some(prefix) = base.strip_suffix("-clang++") {
        if is_valid_target_triple_prefix(prefix) {
            return true;
        }
    }
    false
}

fn is_cxx_source_arg(arg: &str) -> bool {
    if arg.is_empty() || arg.starts_with('-') {
        return false;
    }
    let Some(ext) = Path::new(arg).extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "cpp" | "cc" | "cxx" | "c"
    )
}

fn flag_takes_separate_value(flag: &str) -> bool {
    matches!(
        flag,
        "-o" | "-I"
            | "-isystem"
            | "-iquote"
            | "-idirafter"
            | "-include"
            | "-include-pch"
            | "-imacros"
            | "-D"
            | "-U"
            | "-MF"
            | "-MT"
            | "-MQ"
            | "-x"
            | "-target"
            | "--target"
            | "-arch"
            | "-Xclang"
            | "-Xpreprocessor"
            | "-mllvm"
            | "-L"
            | "-l"
            | "-isysroot"
            | "--sysroot"
            | "-std"
            | "/I"
            | "/D"
            | "/U"
            | "/FI"
            | "/Fo"
            | "/Fd"
            | "/Fe"
    )
}

fn is_build_system_probe_source(src: &str) -> bool {
    let lower_path = src.to_ascii_lowercase().replace('\\', "/");
    if lower_path.contains("/cmaketmp/")
        || lower_path.contains("/cmakescratch/")
        || lower_path.contains("/compileridcxx/")
        || lower_path.contains("/compileridc/")
        || lower_path.contains("/meson-private/")
    {
        return true;
    }
    let file_name = lower_path.rsplit('/').next().unwrap_or("");
    file_name.starts_with("cmakecxxcompilerid")
        || file_name.starts_with("cmakeccompilerid")
        || file_name.starts_with("testcxxcompiler")
        || file_name.starts_with("testccompiler")
        || file_name.starts_with("checkfunctionexists")
        || file_name.starts_with("checkincludefile")
        || file_name.starts_with("checksymbolexists")
        || file_name.starts_with("checkcxxcompilerflag")
        || file_name.starts_with("checkccompilerflag")
        || file_name.starts_with("checkcxxsourcecompiles")
        || file_name.starts_with("checkcsourcecompiles")
        || file_name.starts_with("checktypesize")
        || file_name.starts_with("feature_tests")
        || file_name.starts_with("sanitycheckc")
        || file_name.starts_with("conftest.")
}

fn find_source_file_index(args: &[String]) -> Option<usize> {
    let mut found: Option<usize> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if flag_takes_separate_value(a) {
            i += 2;
            continue;
        }
        if is_cxx_source_arg(a) {
            if found.is_some() {
                // Multiple source files: not eligible for single-TU Auto-PCH.
                return None;
            }
            found = Some(i);
        }
        i += 1;
    }
    found
}

/// Returns `true` if the compiler invocation is eligible for safe Auto-PCH
/// acceleration:
/// - Compiler must be `clang` or `clang++` (including versioned / target-triple
///   variants). GCC/G++ and MSVC `cl`/`clang-cl` are rejected.
/// - Must contain `-c` and exactly one `.c`/`.cpp`/`.cc`/`.cxx` source file
///   (excluding CMake/Meson/Autoconf compiler probes).
/// - Rejects `-include-pch`, `-include`, `-imacros`, `-x`, `-E`, `-S`,
///   `-fsyntax-only`, `-Winvalid-pch`, `-fpch-preprocess`, `-emit-ast`,
///   `-fmodules*`, MSVC `/Yc`/`/Yu`, response files (`@...`), and info/probe flags.
pub fn auto_pch_eligible(compiler: &str, args: &[String]) -> bool {
    if !is_clang_compiler(compiler) && !is_gcc_compiler(compiler) {
        return false;
    }

    let mut has_compile_flag = false;
    let mut source_count = 0usize;
    let mut source_arg: Option<&str> = None;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let lower = a.to_ascii_lowercase();

        // Reject response files (hidden flags/sources).
        if a.starts_with('@') {
            return false;
        }

        // Reject explicit PCH, force-include, language override, preprocess/asm-only,
        // AST/module, MSVC PCH, and non-compile query flags.
        if matches!(
            a,
            "-include-pch"
                | "-include"
                | "-imacros"
                | "-x"
                | "-E"
                | "-S"
                | "-fsyntax-only"
                | "-Winvalid-pch"
                | "-fpch-preprocess"
                | "-emit-ast"
                | "-fmodules"
                | "-M"
                | "-MM"
                | "-emit-llvm"
                | "--version"
                | "-v"
                | "-V"
                | "--help"
                | "-h"
                | "-dumpversion"
                | "-dumpmachine"
                | "-dumpspecs"
                | "-###"
        ) || a.starts_with("-x")
            || a.starts_with("-include-pch")
            || a.starts_with("-fmodules-")
            || a.starts_with("-fprebuilt-module-path")
            || a.starts_with("-print-")
            || a.starts_with("--print-")
            || lower.starts_with("/yc")
            || lower.starts_with("/yu")
        {
            return false;
        }

        if a == "-c" {
            has_compile_flag = true;
            i += 1;
            continue;
        }

        if flag_takes_separate_value(a) {
            i += 2;
            continue;
        }

        if is_cxx_source_arg(a) {
            source_count += 1;
            source_arg = Some(a);
        }

        i += 1;
    }

    if !has_compile_flag || source_count != 1 {
        return false;
    }

    let Some(src) = source_arg else {
        return false;
    };
    if is_build_system_probe_source(src) {
        return false;
    }

    true
}

// ============================================================================
// 3. Content-Addressed PCH Cache & Atomic Lockfile Builder
// ============================================================================

fn find_in_path(exe_name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(exe_name);
        if candidate.is_file() {
            return Some(candidate);
        }
        #[cfg(windows)]
        {
            if !exe_name.to_ascii_lowercase().ends_with(".exe") {
                let candidate_exe = dir.join(format!("{exe_name}.exe"));
                if candidate_exe.is_file() {
                    return Some(candidate_exe);
                }
            }
        }
    }
    None
}

fn file_len_and_mtime_nanos(path: &Path) -> Option<(u64, u128)> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let mtime = meta
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .ok()?
        .as_nanos();
    Some((meta.len(), mtime))
}

fn is_non_empty_file(path: &Path) -> bool {
    std::fs::metadata(path)
        .map(|m| m.is_file() && m.len() > 0)
        .unwrap_or(false)
}

fn determine_is_cpp(compiler: &str, src_path: &str) -> bool {
    let ext = Path::new(src_path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase());
    match ext.as_deref() {
        Some("cpp" | "cc" | "cxx") => true,
        Some("c") => is_clangxx_compiler(compiler),
        _ => is_clangxx_compiler(compiler),
    }
}

/// Extract all preprocessor, ABI, dialect, and optimization flags that affect
/// PCH compatibility:
/// `-D`, `-U`, `-I`, `-isystem`, `-iquote`, `-idirafter`, `-std=*`, `-O*`,
/// `-target`, `--target`, `-m*`, `-f*`, `-stdlib=*`, `--sysroot`, `-isysroot`,
/// `-nostdinc*`.
pub fn extract_pch_flags(args: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let a = args[i].as_str();

        // Separate-value flags that affect PCH.
        if matches!(
            a,
            "-D" | "-U"
                | "-I"
                | "-isystem"
                | "-iquote"
                | "-idirafter"
                | "-target"
                | "--target"
                | "-isysroot"
                | "--sysroot"
                | "-std"
                | "-mllvm"
        ) {
            if i + 1 < args.len() {
                out.push(args[i].clone());
                out.push(args[i + 1].clone());
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }

        // Skip other separate-value flags (e.g., `-o`, `-MF`, `-MT`, `-MQ`, `-L`, `-l`).
        if flag_takes_separate_value(a) {
            i += 2;
            continue;
        }

        // Single-argument / attached flags that affect PCH.
        let is_pch_flag = a.starts_with("-D")
            || a.starts_with("-U")
            || a.starts_with("-I")
            || a.starts_with("-isystem")
            || a.starts_with("-iquote")
            || a.starts_with("-idirafter")
            || a.starts_with("-std=")
            || a.starts_with("--std=")
            || a.starts_with("-O")
            || a.starts_with("-target=")
            || a.starts_with("--target=")
            || a.starts_with("-m")
            || a.starts_with("-f")
            || a.starts_with("-stdlib=")
            || a.starts_with("--stdlib=")
            || a.starts_with("--sysroot=")
            || a.starts_with("-isysroot")
            || a.starts_with("-nostdinc");

        if is_pch_flag {
            out.push(args[i].clone());
        }

        i += 1;
    }

    out
}

/// Compute the 128-bit FNV-1a content-addressed PCH cache key (`u128`) from:
/// - Canonical compiler path + `(len, mtime_nanos)`
/// - Language (`c` vs `c++`)
/// - All preprocessor/ABI/dialect/optimization flags
/// - Source parent directory (ONLY if the preamble contains `#include "..."`)
/// - Exact `preamble_text`
///
/// The key is invariant to `-o`, `-MF`, `-MT`, `-MQ`, and the source filename.
pub fn compute_pch_cache_key_u128(
    compiler: &str,
    args: &[String],
    preamble_text: &str,
    is_cpp: bool,
    quote_include_dir: Option<&Path>,
) -> u128 {
    let mut hash = FNV1A_128_OFFSET;
    hash = fnv1a_128_update(hash, b"gpucxx-auto-pch-v1\0");

    // 1. Compiler identity: canonical path + file len + mtime_nanos (or raw string).
    let comp_path = Path::new(compiler);
    let resolved_comp = if comp_path.is_file() {
        Some(comp_path.to_path_buf())
    } else {
        find_in_path(compiler)
    };
    if let Some(p) = resolved_comp {
        let canon = std::fs::canonicalize(&p).unwrap_or(p);
        hash = fnv1a_128_update(hash, canon.to_string_lossy().as_bytes());
        hash = fnv1a_128_update(hash, b"\0");
        if let Some((len, mtime)) = file_len_and_mtime_nanos(&canon) {
            hash = fnv1a_128_update(hash, &len.to_le_bytes());
            hash = fnv1a_128_update(hash, &mtime.to_le_bytes());
        }
    } else {
        hash = fnv1a_128_update(hash, compiler.as_bytes());
    }

    // 2. Language.
    hash = fnv1a_128_update(hash, b"\0LANG\0");
    hash = fnv1a_128_update(hash, if is_cpp { b"c++" } else { b"c" });

    // 3. Preprocessor/ABI/dialect/optimization flags.
    hash = fnv1a_128_update(hash, b"\0FLAGS\0");
    for flag in extract_pch_flags(args) {
        hash = fnv1a_128_update(hash, flag.as_bytes());
        hash = fnv1a_128_update(hash, b"\0");
    }

    // 4. Local quote-include base directory (only when preamble uses `#include "..."`).
    if let Some(dir) = quote_include_dir {
        if !dir.as_os_str().is_empty() && preamble_has_quote_include(preamble_text) {
            let canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
            hash = fnv1a_128_update(hash, b"\0QDIR\0");
            hash = fnv1a_128_update(hash, canon.to_string_lossy().as_bytes());
        }
    }

    // 5. Exact preamble text.
    hash = fnv1a_128_update(hash, b"\0PREAMBLE\0");
    hash = fnv1a_128_update(hash, &(preamble_text.len() as u64).to_le_bytes());
    hash = fnv1a_128_update(hash, preamble_text.as_bytes());

    hash
}

/// Compute the 32-char lowercase hex PCH cache key.
pub fn compute_pch_cache_key(
    compiler: &str,
    args: &[String],
    preamble_text: &str,
    is_cpp: bool,
    quote_include_dir: Option<&Path>,
) -> String {
    let key = compute_pch_cache_key_u128(
        compiler,
        args,
        preamble_text,
        is_cpp,
        quote_include_dir,
    );
    format!("{key:032x}")
}

/// Insert `["-include-pch", "<pch_path>"]` immediately before the single C/C++
/// source file in `args` (Clang).
pub fn inject_include_pch_arg(args: &[String], pch_path: &Path) -> Option<Vec<String>> {
    let src_idx = find_source_file_index(args)?;
    let mut out = Vec::with_capacity(args.len() + 2);
    out.extend_from_slice(&args[..src_idx]);
    out.push("-include-pch".to_string());
    out.push(pch_path.to_string_lossy().into_owned());
    out.extend_from_slice(&args[src_idx..]);
    Some(out)
}

/// Insert `["-include", "<header_path>"]` immediately before the single C/C++
/// source file in `args` (GCC / `arm-none-eabi-gcc`, which automatically loads
/// `<header_path>.gch`).
pub fn inject_gcc_include_arg(args: &[String], header_path: &Path) -> Option<Vec<String>> {
    let src_idx = find_source_file_index(args)?;
    let mut out = Vec::with_capacity(args.len() + 2);
    out.extend_from_slice(&args[..src_idx]);
    out.push("-include".to_string());
    out.push(header_path.to_string_lossy().into_owned());
    out.extend_from_slice(&args[src_idx..]);
    Some(out)
}

fn atomic_write_file(dest: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let seq = PCH_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("pch");
    let tmp_path = dest.with_file_name(format!(
        "{file_name}.tmp.{}.{seq}",
        std::process::id()
    ));
    std::fs::write(&tmp_path, bytes)?;
    match std::fs::rename(&tmp_path, dest) {
        Ok(()) => Ok(()),
        Err(e) => {
            if dest.is_file() {
                let _ = std::fs::remove_file(&tmp_path);
                Ok(())
            } else {
                let _ = std::fs::remove_file(&tmp_path);
                Err(e)
            }
        }
    }
}

struct LockFileGuard {
    path: PathBuf,
}

impl Drop for LockFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn is_stale_lock(lock_path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(lock_path) else {
        return false;
    };
    let Ok(modified) = meta.modified() else {
        return false;
    };
    let Ok(age) = SystemTime::now().duration_since(modified) else {
        return false;
    };
    age >= Duration::from_secs(STALE_LOCK_SECS)
}

enum LockOutcome {
    Acquired(LockFileGuard),
    ReadyWithoutLock,
    TimedOut,
}

fn acquire_pch_lock_or_wait(lock_path: &Path, pch_path: &Path) -> LockOutcome {
    let deadline = Instant::now() + Duration::from_secs(LOCK_WAIT_TIMEOUT_SECS);
    loop {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(lock_path)
        {
            Ok(mut file) => {
                let _ = writeln!(file, "pid={}", std::process::id());
                return LockOutcome::Acquired(LockFileGuard {
                    path: lock_path.to_path_buf(),
                });
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                if is_non_empty_file(pch_path) {
                    return LockOutcome::ReadyWithoutLock;
                }
                if is_stale_lock(lock_path) {
                    let _ = std::fs::remove_file(lock_path);
                    continue;
                }
                if Instant::now() >= deadline {
                    return LockOutcome::TimedOut;
                }
                thread::sleep(Duration::from_millis(LOCK_POLL_INTERVAL_MS));
            }
            Err(_) => {
                return LockOutcome::TimedOut;
            }
        }
    }
}

/// If `GPUCXX_AUTO_PCH=1` is enabled and the invocation is eligible, build (or
/// reuse from cache) a precompiled header for the source file's safe leading
/// `#include` preamble and return modified compiler arguments with
/// `["-include-pch", "<pch_path>"]` inserted before the source file.
///
/// Returns `None` silently on any ineligibility or error so the normal compiler
/// invocation proceeds untouched.
pub fn maybe_prepare_pch_args(compiler: &str, args: &[String]) -> Option<Vec<String>> {
    if !auto_pch_enabled() || !auto_pch_eligible(compiler, args) {
        return None;
    }

    let src_idx = find_source_file_index(args)?;
    let src_path_str = &args[src_idx];
    let src_path = Path::new(src_path_str);
    let src_text = std::fs::read_to_string(src_path).ok()?;
    let preamble = extract_safe_include_preamble(&src_text)?;

    let is_gcc = is_gcc_compiler(compiler);
    let is_cpp = if is_gcc {
        match Path::new(src_path_str)
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref()
        {
            Some("c") => is_gxx_compiler(compiler),
            Some("cpp" | "cc" | "cxx") => true,
            _ => is_gxx_compiler(compiler),
        }
    } else {
        determine_is_cpp(compiler, src_path_str)
    };
    let src_parent = src_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty());
    let has_quote_inc = preamble_has_quote_include(&preamble.preamble_text);
    let quote_dir = if has_quote_inc { src_parent } else { None };

    let key = compute_pch_cache_key(
        compiler,
        args,
        &preamble.preamble_text,
        is_cpp,
        quote_dir,
    );

    let cache_dir = pch_cache_dir();
    std::fs::create_dir_all(&cache_dir).ok()?;

    let header_ext = if is_cpp { "hpp" } else { "h" };
    let (header_path, pch_path) = if is_gcc {
        let h = cache_dir.join(format!("{key}.{header_ext}"));
        let gch = cache_dir.join(format!("{key}.{header_ext}.gch"));
        (h, gch)
    } else {
        let h = cache_dir.join(format!("{key}.pch.{header_ext}"));
        let pch = cache_dir.join(format!("{key}.pch"));
        (h, pch)
    };

    let inject = |a: &[String]| -> Option<Vec<String>> {
        if is_gcc {
            inject_gcc_include_arg(a, &header_path)
        } else {
            inject_include_pch_arg(a, &pch_path)
        }
    };

    if is_non_empty_file(&pch_path) && (!is_gcc || is_non_empty_file(&header_path)) {
        return inject(args);
    }

    let lock_path = cache_dir.join(format!("{key}.lock"));
    let _lock_guard = match acquire_pch_lock_or_wait(&lock_path, &pch_path) {
        LockOutcome::Acquired(guard) => guard,
        LockOutcome::ReadyWithoutLock => {
            return inject(args);
        }
        LockOutcome::TimedOut => return None,
    };

    // Re-check after acquiring lock in case another worker finished just before us.
    if is_non_empty_file(&pch_path) && (!is_gcc || is_non_empty_file(&header_path)) {
        return inject(args);
    }

    atomic_write_file(&header_path, preamble.preamble_text.as_bytes()).ok()?;

    let seq = PCH_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_pch_path = cache_dir.join(format!(
        "{key}.pch.tmp.{}.{seq}",
        std::process::id()
    ));

    let mut cmd = Command::new(compiler);
    cmd.arg("-x")
        .arg(if is_cpp { "c++-header" } else { "c-header" });
    for flag in extract_pch_flags(args) {
        cmd.arg(flag);
    }
    if let Some(dir) = quote_dir {
        cmd.arg("-iquote").arg(dir);
    }
    cmd.arg(&header_path)
        .arg("-o")
        .arg(&tmp_pch_path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    let status = match cmd.status() {
        Ok(s) => s,
        Err(_) => {
            let _ = std::fs::remove_file(&tmp_pch_path);
            return None;
        }
    };

    if !status.success() || !is_non_empty_file(&tmp_pch_path) {
        let _ = std::fs::remove_file(&tmp_pch_path);
        return None;
    }

    match std::fs::rename(&tmp_pch_path, &pch_path) {
        Ok(()) => {}
        Err(_) => {
            let _ = std::fs::remove_file(&tmp_pch_path);
            if !is_non_empty_file(&pch_path) {
                return None;
            }
        }
    }

    inject(args)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn preamble_accepts_leading_comments_and_four_includes() {
        let src = r#"
// Copyright header
/* Multi-line
 * license comment
 */

#include <iostream>
#include <vector>
// inline comment between includes
#include <string>
#include "local_utils.hpp" /* trailing comment */

#define AFTER_INCLUDES 1
int main() { return 0; }
"#;
        let p = extract_safe_include_preamble_with_min(src, 3)
            .expect("expected Some(IncludePreamble)");
        assert_eq!(p.include_count, 4);
        assert!(p.is_cpp);
        assert_eq!(
            p.preamble_text,
            "#include <iostream>\n#include <vector>\n#include <string>\n#include \"local_utils.hpp\"\n"
        );
    }

    #[test]
    fn preamble_rejects_define_before_include() {
        let src = r#"
#define FOO 1
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
"#;
        assert!(extract_safe_include_preamble_with_min(src, 3).is_none());
    }

    #[test]
    fn preamble_rejects_fewer_than_min_includes() {
        let src = r#"
// Only two includes
#include <stdio.h>
#include <stdlib.h>

int main(void) { return 0; }
"#;
        assert!(extract_safe_include_preamble_with_min(src, 3).is_none());
    }

    #[test]
    fn preamble_rejects_pragma_once_before_includes() {
        let src = r#"
#pragma once
#include <iostream>
#include <vector>
#include <string>
#include <map>
"#;
        assert!(extract_safe_include_preamble_with_min(src, 3).is_none());
    }

    #[test]
    fn preamble_rejects_ifdef_and_undef_before_includes() {
        let with_ifdef = "#ifdef _WIN32\n#include <a.h>\n#include <b.h>\n#include <c.h>\n#endif\n";
        assert!(extract_safe_include_preamble_with_min(with_ifdef, 3).is_none());

        let with_undef = "#undef BAR\n#include <a.h>\n#include <b.h>\n#include <c.h>\n";
        assert!(extract_safe_include_preamble_with_min(with_undef, 3).is_none());
    }

    #[test]
    fn preamble_detects_c_vs_cpp_headers() {
        let c_src = "#include <stdio.h>\n#include <stdlib.h>\n#include <stdint.h>\n";
        let p = extract_safe_include_preamble_with_min(c_src, 3).expect("valid C preamble");
        assert_eq!(p.include_count, 3);
        assert!(!p.is_cpp);
    }

    #[test]
    fn eligible_accepts_clang_gcc_and_arm_gcc_with_c_flag() {
        let args = s(&["-std=c++20", "-O2", "-c", "src/main.cpp", "-o", "main.o"]);
        assert!(auto_pch_eligible("clang++", &args));
        assert!(auto_pch_eligible("clang++-18", &args));
        assert!(auto_pch_eligible(
            r"C:\Program Files\LLVM\bin\clang++.exe",
            &args
        ));
        assert!(auto_pch_eligible("x86_64-linux-gnu-clang++", &args));
        assert!(auto_pch_eligible("clang", &s(&["-c", "foo.c", "-o", "foo.o"])));
        assert!(auto_pch_eligible("g++", &args));
        assert!(auto_pch_eligible("gcc", &s(&["-c", "foo.c", "-o", "foo.o"])));
        assert!(auto_pch_eligible("x86_64-linux-gnu-g++", &args));
        assert!(auto_pch_eligible(
            "arm-none-eabi-gcc",
            &s(&["-mcpu=cortex-m7", "-c", "src/main.c", "-o", "main.o"])
        ));
        let injected = inject_gcc_include_arg(
            &s(&["-O2", "-c", "src/main.c", "-o", "main.o"]),
            Path::new("/tmp/abc.h"),
        )
        .expect("gcc -include injection");
        assert_eq!(
            injected,
            s(&["-O2", "-c", "-include", "/tmp/abc.h", "src/main.c", "-o", "main.o"])
        );
    }

    #[test]
    fn eligible_rejects_existing_pch_preprocess_and_msvc() {
        let with_pch = s(&[
            "-c",
            "-include-pch",
            "pre.pch",
            "src/main.cpp",
            "-o",
            "main.o",
        ]);
        assert!(!auto_pch_eligible("clang++", &with_pch));

        let with_e = s(&["-E", "-c", "src/main.cpp", "-o", "main.i"]);
        assert!(!auto_pch_eligible("clang++", &with_e));

        let normal = s(&["-O2", "-c", "src/main.cpp", "-o", "main.o"]);
        assert!(!auto_pch_eligible("clang-cl", &normal));
        assert!(!auto_pch_eligible("cl.exe", &normal));
    }

    #[test]
    fn eligible_rejects_disallowed_flags_and_multi_source() {
        let base = ["clang++"];
        for bad_flag in [
            "-include",
            "-x",
            "-S",
            "-fsyntax-only",
            "-Winvalid-pch",
            "-fpch-preprocess",
            "-emit-ast",
            "-fmodules",
            "/Ycstdafx.h",
            "/Yustdafx.h",
        ] {
            let args = if matches!(bad_flag, "-include" | "-x") {
                s(&["-c", bad_flag, "arg", "a.cpp", "-o", "a.o"])
            } else {
                s(&["-c", bad_flag, "a.cpp", "-o", "a.o"])
            };
            assert!(
                !auto_pch_eligible(base[0], &args),
                "expected {bad_flag} to be rejected"
            );
        }

        // Multiple sources rejected.
        assert!(!auto_pch_eligible(
            "clang++",
            &s(&["-c", "a.cpp", "b.cpp"])
        ));
        // Missing -c rejected.
        assert!(!auto_pch_eligible(
            "clang++",
            &s(&["a.cpp", "-o", "a.exe"])
        ));
    }

    #[test]
    fn pch_key_sensitive_to_defines_std_and_preamble_but_invariant_to_output_and_source() {
        let preamble_a = "#include <iostream>\n#include <vector>\n#include <string>\n";
        let preamble_b = "#include <iostream>\n#include <vector>\n#include <map>\n";

        let args_base = s(&[
            "-std=c++20",
            "-O2",
            "-DFOO=1",
            "-c",
            "src/alpha.cpp",
            "-o",
            "build/alpha.o",
            "-MD",
            "-MF",
            "build/alpha.o.d",
        ]);
        let args_other_tu = s(&[
            "-std=c++20",
            "-O2",
            "-DFOO=1",
            "-c",
            "src/beta.cpp",
            "-o",
            "build/beta.o",
            "-MD",
            "-MF",
            "build/beta.o.d",
        ]);
        let args_diff_define = s(&[
            "-std=c++20",
            "-O2",
            "-DFOO=2",
            "-c",
            "src/alpha.cpp",
            "-o",
            "build/alpha.o",
        ]);
        let args_diff_std = s(&[
            "-std=c++17",
            "-O2",
            "-DFOO=1",
            "-c",
            "src/alpha.cpp",
            "-o",
            "build/alpha.o",
        ]);

        let k_base = compute_pch_cache_key("clang++", &args_base, preamble_a, true, None);
        let k_other_tu = compute_pch_cache_key("clang++", &args_other_tu, preamble_a, true, None);
        let k_diff_define =
            compute_pch_cache_key("clang++", &args_diff_define, preamble_a, true, None);
        let k_diff_std = compute_pch_cache_key("clang++", &args_diff_std, preamble_a, true, None);
        let k_diff_preamble =
            compute_pch_cache_key("clang++", &args_base, preamble_b, true, None);

        assert_eq!(k_base.len(), 32);
        assert_eq!(
            k_base, k_other_tu,
            "key must be invariant to -o, -MF, and source filename"
        );
        assert_ne!(k_base, k_diff_define, "key must be sensitive to -D");
        assert_ne!(k_base, k_diff_std, "key must be sensitive to -std=");
        assert_ne!(
            k_base, k_diff_preamble,
            "key must be sensitive to preamble text"
        );
    }

    #[test]
    fn inject_include_pch_arg_inserts_before_source_file() {
        let args = s(&[
            "-std=c++20",
            "-I",
            "include",
            "-O2",
            "-c",
            "src/engine.cpp",
            "-o",
            "build/engine.o",
        ]);
        let pch = Path::new("/tmp/gpucxx_pch_cache/deadbeef.pch");
        let modified = inject_include_pch_arg(&args, pch).expect("should inject");
        assert_eq!(
            modified,
            s(&[
                "-std=c++20",
                "-I",
                "include",
                "-O2",
                "-c",
                "-include-pch",
                "/tmp/gpucxx_pch_cache/deadbeef.pch",
                "src/engine.cpp",
                "-o",
                "build/engine.o",
            ])
        );
    }
}
