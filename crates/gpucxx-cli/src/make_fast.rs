//! Universal parallel GNU `Makefile` runner (`gpucxx make-fast`).
//!
//! Eliminates Windows MSYS2/shell fork overhead and per-file `gpucxx.exe`
//! process spawns for any C/C++/embedded Makefile project:
//!
//! 1. Runs `<make> -n <args...>` to obtain the exact build plan without
//!    executing any recipes.
//! 2. Parses line continuations, splits unquoted compound commands (`&&`, `;`),
//!    drops purely decorative output commands (`echo`, `@echo`, `printf`, `:`),
//!    collects `mkdir -p` directories, and tokenizes each command with a POSIX
//!    shell tokenizer.
//! 3. Classifies compiler invocations (`-c` / `/c` with an output object,
//!    unwrapping any `ccache` / `gpucxx` launcher prefix) as parallel
//!    [`CompileJob`]s and everything else (linking, `ar`, `objcopy`, `size`,
//!    scripts, complex shell commands) as ordered [`SeqJob`]s.
//! 4. Ensures all target directories exist, executes all [`CompileJob`]s in
//!    parallel via `std::thread::scope` + work-stealing `AtomicUsize` calling
//!    [`crate::wrapper::run_wrapper`] directly in-process, and then executes
//!    all [`SeqJob`]s sequentially.

use std::collections::HashSet;
use std::env;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Instant, UNIX_EPOCH};

use crate::wrapper::{extract_output_obj, is_cxx_compiler, run_wrapper};

const FNV1A_128_OFFSET: u128 = 0x6c62272e07bb014262b821756295c58d;
const FNV1A_128_PRIME: u128 = 0x0000000001000000000000000000013b;
const MAKE_PLAN_MAGIC: &[u8; 8] = b"GCMP0001";
const MAX_CACHED_RSP_BYTES: u64 = 256 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
struct MakeFastOptions {
    show_help: bool,
    make_bin: Option<String>,
    jobs: usize,
    dry_run: bool,
    verbose: bool,
    keep_going: bool,
    no_cache: bool,
    no_plan_cache: bool,
    make_args: Vec<String>,
}

/// A single parallelizable compilation unit (`compiler -c ... -o <obj>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileJob {
    pub compiler: String,
    pub args: Vec<String>,
    pub output_obj: PathBuf,
}

/// A sequential post-compile / non-compile build step (link, `ar`, `objcopy`,
/// `size`, scripts, or complex shell commands).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SeqJob {
    /// Cleanly tokenized command that can be executed directly without a shell.
    Direct { program: String, args: Vec<String> },
    /// Command containing shell metacharacters (pipes, redirects, globs, etc.)
    /// that must be executed through a shell.
    Shell { command: String },
}

/// Parsed execution plan produced from `make -n` output.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MakePlan {
    pub mkdir_dirs: Vec<PathBuf>,
    pub compile_jobs: Vec<CompileJob>,
    pub seq_jobs: Vec<SeqJob>,
}

fn default_jobs() -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
}

fn parse_positive_usize(raw: &str, flag: &str) -> Result<usize, String> {
    let n: usize = raw
        .parse()
        .map_err(|_| format!("invalid value `{raw}` for {flag} (expected positive integer)"))?;
    if n == 0 {
        return Err(format!(
            "invalid value `{raw}` for {flag} (expected positive integer >= 1)"
        ));
    }
    Ok(n)
}

fn parse_make_fast_args(args: &[String]) -> Result<MakeFastOptions, String> {
    let mut opts = MakeFastOptions {
        show_help: false,
        make_bin: None,
        jobs: default_jobs(),
        dry_run: false,
        verbose: false,
        keep_going: false,
        no_cache: false,
        no_plan_cache: false,
        make_args: Vec::new(),
    };

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--" => {
                opts.make_args.extend_from_slice(&args[i + 1..]);
                break;
            }
            "-h" | "--help" => {
                opts.show_help = true;
                return Ok(opts);
            }
            "--dry-run" => {
                opts.dry_run = true;
                i += 1;
            }
            "--verbose" | "-v" => {
                opts.verbose = true;
                i += 1;
            }
            "--keep-going" | "-k" => {
                opts.keep_going = true;
                i += 1;
            }
            "--no-cache" => {
                opts.no_cache = true;
                i += 1;
            }
            "--no-plan-cache" => {
                opts.no_plan_cache = true;
                i += 1;
            }
            "--make" => {
                let Some(val) = args.get(i + 1) else {
                    return Err("--make requires a path argument".to_string());
                };
                if val.is_empty() {
                    return Err("--make path cannot be empty".to_string());
                }
                opts.make_bin = Some(val.clone());
                i += 2;
            }
            "-j" | "--jobs" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(format!("{a} requires a positive integer argument"));
                };
                opts.jobs = parse_positive_usize(val, a)?;
                i += 2;
            }
            _ => {
                if let Some(val) = a.strip_prefix("--make=") {
                    if val.is_empty() {
                        return Err("--make= requires a non-empty path".to_string());
                    }
                    opts.make_bin = Some(val.to_string());
                    i += 1;
                } else if let Some(val) = a.strip_prefix("--jobs=") {
                    opts.jobs = parse_positive_usize(val, "--jobs")?;
                    i += 1;
                } else if let Some(val) = a.strip_prefix("-j") {
                    opts.jobs = parse_positive_usize(val, "-j")?;
                    i += 1;
                } else {
                    opts.make_args.push(args[i].clone());
                    i += 1;
                }
            }
        }
    }

    Ok(opts)
}

pub fn print_make_fast_help() {
    println!(
        "USAGE:\n\
         \x20 gpucxx make-fast [OPTIONS] [--] [MAKE_ARGS...]\n\n\
         Universal parallel GNU Makefile runner that eliminates shell fork overhead\n\
         and invokes `gpucxx` wrapper compiles directly in-process.\n\n\
         OPTIONS:\n\
         \x20 -h, --help            Show this help message\n\
         \x20 --make <path>         Override `make` binary (or --make=<path>)\n\
         \x20 -j <N>, --jobs <N>    Worker thread count (also -j<N>, --jobs=<N>)\n\
         \x20 --dry-run             Parse and print the execution plan without running\n\
         \x20 -v, --verbose         Print each executed command\n\
         \x20 -k, --keep-going      Continue compiling other units on failure\n\
         \x20 --no-cache            Disable default GPUCXX_CACHE=1 & GPUCXX_DAEMON=auto\n\
         \x20 --no-plan-cache       Bypass cached `make -n` plan and re-evaluate Makefile\n\
         \x20 --                    Forward all remaining arguments verbatim to `make -n`\n\n\
         All unrecognized arguments (e.g. `TARGET=STM32H743`, `LTO=no`, `all`) are\n\
         forwarded verbatim to `<make> -n`."
    );
}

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

fn discover_make_binary(override_path: Option<&str>) -> Result<PathBuf, String> {
    if let Some(raw) = override_path {
        let pb = PathBuf::from(raw);
        if pb.is_file() {
            return Ok(pb);
        }
        if let Some(found) = find_in_path(raw) {
            return Ok(found);
        }
        return Err(format!("specified --make binary `{raw}` not found"));
    }

    if let Some(p) = find_in_path("make") {
        return Ok(p);
    }

    #[cfg(windows)]
    {
        for candidate in [
            r"C:\msys64\usr\bin\make.exe",
            r"C:\msys64\mingw64\bin\mingw32-make.exe",
            r"C:\msys64\ucrt64\bin\mingw32-make.exe",
        ] {
            let pb = PathBuf::from(candidate);
            if pb.is_file() {
                return Ok(pb);
            }
        }
        if let Some(p) = find_in_path("mingw32-make") {
            return Ok(p);
        }
    }

    Err("could not locate `make` binary in PATH (pass --make <path> to specify it)".to_string())
}

/// Join `\`-continued lines and multi-line POSIX shell blocks (`if ... fi`,
/// `for ... done`, `while ... done`, `case ... esac`) in `make -n` output.
fn join_continued_lines(output: &str) -> Vec<String> {
    let mut raw_joined = Vec::new();
    let mut current = String::new();
    let mut continuing = false;

    for raw_line in output.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let trailing_backslashes = line.bytes().rev().take_while(|&b| b == b'\\').count();
        let has_continuation = trailing_backslashes % 2 == 1;

        if continuing {
            if has_continuation {
                current.push_str(&line[..line.len() - 1]);
            } else {
                current.push_str(line);
                raw_joined.push(std::mem::take(&mut current));
                continuing = false;
            }
        } else if has_continuation {
            current.push_str(&line[..line.len() - 1]);
            continuing = true;
        } else {
            raw_joined.push(line.to_string());
        }
    }

    if continuing && !current.is_empty() {
        raw_joined.push(current);
    }

    // Merge multi-line shell control-flow blocks (if..fi, for/while/until..done, case..esac).
    let mut result = Vec::with_capacity(raw_joined.len());
    let mut block_buf = String::new();
    let mut if_depth = 0usize;
    let mut loop_depth = 0usize;
    let mut case_depth = 0usize;

    let count_kw = |line: &str| -> (usize, usize, usize, usize, usize, usize) {
        let mut if_open = 0;
        let mut if_close = 0;
        let mut loop_open = 0;
        let mut loop_close = 0;
        let mut case_open = 0;
        let mut case_close = 0;
        let trimmed = line.trim_start();
        let first = trimmed.split_whitespace().next().unwrap_or("");
        // Only treat a line as opening a shell block if the line ITSELF starts with a shell keyword.
        match first {
            "if" => if_open += 1,
            "for" | "while" | "until" => loop_open += 1,
            "case" => case_open += 1,
            _ => {}
        }
        // Closing keywords may appear at line start or after `;` (e.g. `then ...; fi`).
        for seg in trimmed.split([';', '\n']) {
            let w = seg.trim_start().split_whitespace().next().unwrap_or("");
            match w {
                "fi" => if_close += 1,
                "done" => loop_close += 1,
                "esac" => case_close += 1,
                _ => {}
            }
        }
        (if_open, if_close, loop_open, loop_close, case_open, case_close)
    };

    for line in raw_joined {
        let (io, ic, lo, lc, co, cc) = count_kw(&line);
        let in_block = if_depth > 0 || loop_depth > 0 || case_depth > 0;
        if in_block {
            block_buf.push('\n');
            block_buf.push_str(&line);
            if_depth = if_depth.saturating_add(io).saturating_sub(ic);
            loop_depth = loop_depth.saturating_add(lo).saturating_sub(lc);
            case_depth = case_depth.saturating_add(co).saturating_sub(cc);
            if if_depth == 0 && loop_depth == 0 && case_depth == 0 {
                result.push(std::mem::take(&mut block_buf));
            }
        } else if io > ic || lo > lc || co > cc {
            block_buf = line;
            if_depth = io.saturating_sub(ic);
            loop_depth = lo.saturating_sub(lc);
            case_depth = co.saturating_sub(cc);
        } else {
            result.push(line);
        }
    }

    if !block_buf.is_empty() {
        result.push(block_buf);
    }

    result
}

/// Returns `true` if `line` is a GNU Make status diagnostic line rather than a
/// shell command (e.g. `make: Nothing to be done for 'all'.`,
/// `make[1]: Entering directory '...'`, `make: 'foo' is up to date.`).
fn is_make_diagnostic_line(line: &str) -> bool {
    let Some((prefix, msg)) = line.split_once(": ") else {
        return false;
    };
    let tool_part = match prefix.find('[') {
        Some(idx) if prefix.ends_with(']') => &prefix[..idx],
        _ => prefix,
    };
    let base = tool_part
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    let stem = base.strip_suffix(".exe").unwrap_or(&base);
    if !matches!(stem, "make" | "gmake" | "mingw32-make" | "nmake") {
        return false;
    }
    msg.starts_with("Entering directory ")
        || msg.starts_with("Leaving directory ")
        || msg.starts_with("Nothing to be done for ")
        || msg.ends_with(" is up to date.")
}

/// Returns `true` if a trimmed shell line contains a POSIX control-flow
/// construct (`if`/`then`/`fi`, `for`/`while`/`until`/`do`/`done`, `case`/`esac`)
/// or subshell/brace group that must not be split on `;` or `&&`.
fn starts_with_shell_block(trimmed: &str) -> bool {
    if trimmed.starts_with('(') || trimmed.starts_with('{') {
        return true;
    }
    for seg in trimmed.split([';', '\n']) {
        let first_word = seg.trim_start().split_whitespace().next().unwrap_or("");
        if matches!(
            first_word,
            "if" | "then" | "elif" | "else" | "fi" | "for" | "while" | "until" | "do" | "done" | "case" | "esac"
        ) {
            return true;
        }
    }
    false
}

/// Split a single logical shell line on top-level unquoted `&&` and `;`.
fn split_shell_commands(line: &str) -> Vec<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return Vec::new();
    }
    if starts_with_shell_block(trimmed) {
        return vec![trimmed.to_string()];
    }

    let bytes = trimmed.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut paren_depth = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }

        match b {
            b'\\' => {
                i = (i + 2).min(bytes.len());
            }
            b'\'' => {
                in_single = true;
                i += 1;
            }
            b'"' => {
                in_double = true;
                i += 1;
            }
            b'(' => {
                paren_depth += 1;
                i += 1;
            }
            b')' => {
                paren_depth = paren_depth.saturating_sub(1);
                i += 1;
            }
            b';' if paren_depth == 0 => {
                // Avoid splitting `;;` inside case constructs.
                if i + 1 < bytes.len() && bytes[i + 1] == b';' {
                    i += 2;
                    continue;
                }
                let seg = trimmed[start..i].trim();
                if !seg.is_empty() {
                    parts.push(seg.to_string());
                }
                i += 1;
                start = i;
            }
            b'&' if paren_depth == 0 && i + 1 < bytes.len() && bytes[i + 1] == b'&' => {
                let seg = trimmed[start..i].trim();
                if !seg.is_empty() {
                    parts.push(seg.to_string());
                }
                i += 2;
                start = i;
            }
            _ => {
                i += 1;
            }
        }
    }

    let tail = trimmed[start..].trim();
    if !tail.is_empty() {
        parts.push(tail.to_string());
    }
    parts
}

/// Tokenize a single POSIX shell command supporting `'...'`, `"..."`,
/// backslash escapes, and adjacent quoted segments (e.g.
/// `-D'__TARGET__="STM32H743"'` -> `-D__TARGET__="STM32H743"`).
///
/// Returns `None` if the command contains complex shell syntax (`|`, `>`, `<`,
/// `$(`, `` ` ``, `*`, `?`, `&`, unclosed quotes, or shell-only constructs)
/// so the caller keeps it in the sequential shell-fallback list.
pub fn tokenize_shell_command(cmd: &str) -> Option<Vec<String>> {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return Some(Vec::new());
    }

    let chars: Vec<char> = trimmed.chars().collect();
    let len = chars.len();
    let mut tokens: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut i = 0;

    while i < len {
        let c = chars[i];
        if in_single {
            if c == '\'' {
                in_single = false;
            } else {
                current.push(c);
            }
            i += 1;
            continue;
        }

        if in_double {
            match c {
                '"' => {
                    in_double = false;
                    i += 1;
                }
                '\\' => {
                    if i + 1 >= len {
                        return None;
                    }
                    let next = chars[i + 1];
                    // POSIX double-quote backslash only escapes $, `, ", \, newline.
                    if matches!(next, '$' | '`' | '"' | '\\' | '\n') {
                        current.push(next);
                    } else {
                        current.push('\\');
                        current.push(next);
                    }
                    i += 2;
                }
                '`' => return None,
                '$' => {
                    if i + 1 < len {
                        let next = chars[i + 1];
                        if next == '('
                            || next == '{'
                            || next.is_ascii_alphabetic()
                            || next == '_'
                        {
                            return None;
                        }
                    }
                    current.push('$');
                    i += 1;
                }
                _ => {
                    current.push(c);
                    i += 1;
                }
            }
            continue;
        }

        // Unquoted context.
        match c {
            ' ' | '\t' | '\r' | '\n' => {
                if in_token {
                    tokens.push(std::mem::take(&mut current));
                    in_token = false;
                }
                i += 1;
            }
            '\'' => {
                in_single = true;
                in_token = true;
                i += 1;
            }
            '"' => {
                in_double = true;
                in_token = true;
                i += 1;
            }
            '\\' => {
                if i + 1 >= len {
                    return None;
                }
                current.push(chars[i + 1]);
                in_token = true;
                i += 2;
            }
            '|' | '>' | '<' | '`' | '*' | '?' | '&' | ';' | '(' | ')' => {
                return None;
            }
            '$' => {
                if i + 1 < len {
                    let next = chars[i + 1];
                    if next == '('
                        || next == '{'
                        || next.is_ascii_alphabetic()
                        || next == '_'
                    {
                        return None;
                    }
                }
                current.push('$');
                in_token = true;
                i += 1;
            }
            _ => {
                current.push(c);
                in_token = true;
                i += 1;
            }
        }
    }

    if in_single || in_double {
        return None;
    }
    if in_token {
        tokens.push(current);
    }

    if let Some(first) = tokens.first() {
        // Shell builtins, control-flow keywords, or inline env assignments (`VAR=val cmd`)
        // cannot be launched directly with `Command::new`.
        if matches!(
            first.as_str(),
            "cd" | "export"
                | "unset"
                | "set"
                | "eval"
                | "exec"
                | "source"
                | "."
                | "if"
                | "for"
                | "while"
                | "until"
                | "case"
        ) {
            return None;
        }
        if first.contains('=') && !first.starts_with('-') && !first.contains(['/', '\\']) {
            return None;
        }
    }

    Some(tokens)
}

fn normalized_tool_stem(token: &str) -> String {
    let trimmed = token.trim_start_matches('@');
    let file_name = trimmed.rsplit(['/', '\\']).next().unwrap_or("");
    let lower = file_name.to_ascii_lowercase();
    lower.strip_suffix(".exe").unwrap_or(&lower).to_string()
}

fn is_decorative_command(tokens: &[String]) -> bool {
    let Some(first) = tokens.first() else {
        return true;
    };
    if first == ":" || first == "@:" {
        return true;
    }
    // GNU `make -n` prints recursive `$(MAKE)` invocations and already expands
    // their inner recipes into the same dry-run stream; skip the outer wrapper.
    matches!(
        normalized_tool_stem(first).as_str(),
        "echo" | "printf" | "true" | "make" | "gmake" | "mingw32-make"
    )
}

fn extract_mkdir_dirs(tokens: &[String]) -> Option<Vec<PathBuf>> {
    let first = tokens.first()?;
    if normalized_tool_stem(first) != "mkdir" {
        return None;
    }
    let mut dirs = Vec::new();
    let mut i = 1;
    let mut after_double_dash = false;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if !after_double_dash {
            if tok == "--" {
                after_double_dash = true;
                i += 1;
                continue;
            }
            if tok == "-m" || tok == "--mode" {
                i += 2;
                continue;
            }
            if tok.starts_with('-') {
                i += 1;
                continue;
            }
        }
        if !tok.is_empty() {
            dirs.push(PathBuf::from(tok));
        }
        i += 1;
    }
    Some(dirs)
}

fn unwrap_compiler_invocation(tokens: &[String]) -> Option<(String, Vec<String>)> {
    let mut idx = 0;
    while idx < tokens.len() {
        let stem = normalized_tool_stem(&tokens[idx]);
        match stem.as_str() {
            "gpucxx" => {
                idx += 1;
                if idx < tokens.len() && tokens[idx] == "wrap" {
                    idx += 1;
                }
            }
            "ccache" | "sccache" => {
                idx += 1;
            }
            _ => break,
        }
    }
    let compiler = tokens.get(idx)?;
    if !is_cxx_compiler(compiler) {
        return None;
    }
    Some((compiler.clone(), tokens[idx + 1..].to_vec()))
}

/// Convert MSYS2/Git-Bash POSIX drive paths (`/c/foo`, `/g/bar`) into native Windows
/// drive paths (`C:/foo`, `G:/bar`), including common compiler prefixes (`-I/g/...`,
/// `-L/g/...`, `-T/g/...`, `-isystem/g/...`, `-include/g/...`, `@/g/...`, `-Wl,-Map=/g/...`).
#[cfg_attr(not(windows), allow(dead_code))]
fn normalize_msys_drive_path(token: &str) -> String {
    fn convert_bare(s: &str) -> Option<String> {
        let bytes = s.as_bytes();
        if bytes.len() >= 3
            && bytes[0] == b'/'
            && bytes[1].is_ascii_alphabetic()
            && bytes[2] == b'/'
        {
            let drive = (bytes[1] as char).to_ascii_uppercase();
            return Some(format!("{drive}:/{}", &s[3..]));
        }
        None
    }

    if let Some(conv) = convert_bare(token) {
        return conv;
    }
    for prefix in [
        "-I",
        "-L",
        "-T",
        "-isystem",
        "-include",
        "-imacros",
        "-iquote",
        "-o",
        "@",
    ] {
        if let Some(rest) = token.strip_prefix(prefix) {
            if let Some(conv) = convert_bare(rest) {
                return format!("{prefix}{conv}");
            }
        }
    }
    if let Some(eq_idx) = token.find('=') {
        let (head, tail) = token.split_at(eq_idx + 1);
        if let Some(conv) = convert_bare(tail) {
            return format!("{head}{conv}");
        }
    }
    token.to_string()
}

fn normalize_tokens_for_host(tokens: Vec<String>) -> Vec<String> {
    #[cfg(windows)]
    {
        tokens.into_iter().map(|t| normalize_msys_drive_path(&t)).collect()
    }
    #[cfg(not(windows))]
    {
        tokens
    }
}

/// Parse GNU `make -n` stdout into a [`MakePlan`].
pub fn parse_make_dry_run(output: &str) -> MakePlan {
    let mut plan = MakePlan::default();
    let mut seen_dirs: HashSet<PathBuf> = HashSet::new();

    for logical_line in join_continued_lines(output) {
        let trimmed = logical_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || is_make_diagnostic_line(trimmed) {
            continue;
        }

        for sub_cmd in split_shell_commands(trimmed) {
            let sub_trimmed = sub_cmd.trim();
            if sub_trimmed.is_empty() || sub_trimmed.starts_with('#') {
                continue;
            }

            let Some(raw_tokens) = tokenize_shell_command(sub_trimmed) else {
                plan.seq_jobs.push(SeqJob::Shell {
                    command: sub_trimmed.to_string(),
                });
                continue;
            };
            let tokens = normalize_tokens_for_host(raw_tokens);

            if tokens.is_empty() || is_decorative_command(&tokens) {
                continue;
            }

            if let Some(dirs) = extract_mkdir_dirs(&tokens) {
                for dir in dirs {
                    if seen_dirs.insert(dir.clone()) {
                        plan.mkdir_dirs.push(dir);
                    }
                }
                continue;
            }

            if let Some((compiler, comp_args)) = unwrap_compiler_invocation(&tokens) {
                let has_compile_flag = comp_args.iter().any(|a| a == "-c" || a == "/c");
                if has_compile_flag {
                    if let Some(output_obj) = extract_output_obj(&comp_args) {
                        if output_obj != Path::new("-") {
                            plan.compile_jobs.push(CompileJob {
                                compiler,
                                args: comp_args,
                                output_obj,
                            });
                            continue;
                        }
                    }
                }
            }

            plan.seq_jobs.push(SeqJob::Direct {
                program: tokens[0].clone(),
                args: tokens[1..].to_vec(),
            });
        }
    }

    plan
}

fn format_seq_job(job: &SeqJob) -> String {
    match job {
        SeqJob::Direct { program, args } => {
            if args.is_empty() {
                program.clone()
            } else {
                format!("{program} {}", args.join(" "))
            }
        }
        SeqJob::Shell { command } => command.clone(),
    }
}

fn run_sh_stdin(sh: &Path, cmd: &str) -> Result<i32, String> {
    use std::io::Write;
    let mut child = Command::new(sh)
        .arg("-s")
        .stdin(Stdio::piped())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("failed to execute `{}`: {e}", sh.display()))?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(cmd.as_bytes());
        let _ = stdin.write_all(b"\n");
    }
    let status = child
        .wait()
        .map_err(|e| format!("failed waiting on `{}`: {e}", sh.display()))?;
    Ok(status.code().unwrap_or(1))
}

fn run_shell_command(cmd: &str) -> Result<i32, String> {
    #[cfg(windows)]
    {
        let sh_bin = find_in_path("sh")
            .or_else(|| find_in_path("bash"))
            .or_else(|| {
                let p = PathBuf::from(r"C:\msys64\usr\bin\sh.exe");
                p.is_file().then_some(p)
            })
            .or_else(|| {
                let p = PathBuf::from(r"C:\msys64\usr\bin\bash.exe");
                p.is_file().then_some(p)
            });

        if let Some(sh) = sh_bin {
            return run_sh_stdin(&sh, cmd);
        }

        let status = Command::new("cmd")
            .args(["/C", cmd])
            .stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .status()
            .map_err(|e| format!("failed to execute `cmd /C`: {e}"))?;
        Ok(status.code().unwrap_or(1))
    }

    #[cfg(not(windows))]
    {
        run_sh_stdin(Path::new("sh"), cmd)
    }
}

fn quote_arg_for_shell(arg: &str) -> String {
    if !arg.is_empty()
        && arg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'\\' | b'.' | b'_' | b'-' | b':' | b'=' | b'+'))
    {
        arg.to_string()
    } else {
        format!("'{}'", arg.replace('\'', "'\\''"))
    }
}

fn run_seq_job(job: &SeqJob) -> Result<i32, String> {
    match job {
        SeqJob::Direct { program, args } => {
            match Command::new(program)
                .args(args)
                .stdin(Stdio::inherit())
                .stdout(Stdio::inherit())
                .stderr(Stdio::inherit())
                .status()
            {
                Ok(status) => Ok(status.code().unwrap_or(1)),
                Err(e) if e.kind() == ErrorKind::NotFound => {
                    // Fallback to shell in case `program` is a shell builtin or POSIX script.
                    let mut rebuilt = quote_arg_for_shell(program);
                    for a in args {
                        rebuilt.push(' ');
                        rebuilt.push_str(&quote_arg_for_shell(a));
                    }
                    run_shell_command(&rebuilt)
                }
                Err(e) => Err(format!("failed to execute `{program}`: {e}")),
            }
        }
        SeqJob::Shell { command } => run_shell_command(command),
    }
}

fn ensure_plan_directories(plan: &MakePlan) -> Result<(), String> {
    let mut created: HashSet<PathBuf> = HashSet::new();
    for dir in &plan.mkdir_dirs {
        if !dir.as_os_str().is_empty() && created.insert(dir.clone()) {
            fs::create_dir_all(dir).map_err(|e| {
                format!("failed to create directory `{}`: {e}", dir.display())
            })?;
        }
    }
    for job in &plan.compile_jobs {
        if let Some(parent) = job.output_obj.parent() {
            if !parent.as_os_str().is_empty() && created.insert(parent.to_path_buf()) {
                fs::create_dir_all(parent).map_err(|e| {
                    format!(
                        "failed to create output directory `{}` for `{}`: {e}",
                        parent.display(),
                        job.output_obj.display()
                    )
                })?;
            }
        }
    }
    Ok(())
}

fn fnv1a_128_update(mut hash: u128, bytes: &[u8]) -> u128 {
    for &b in bytes {
        hash ^= b as u128;
        hash = hash.wrapping_mul(FNV1A_128_PRIME);
    }
    hash
}

fn fnv1a_128_u64(hash: u128, v: u64) -> u128 {
    fnv1a_128_update(hash, &v.to_le_bytes())
}

fn make_plan_cache_dir() -> PathBuf {
    if let Ok(dir) = env::var("GPUCXX_MAKEPLAN_CACHE_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    env::temp_dir().join("gpucxx_makeplan_cache")
}

fn is_build_definition_file(name: &str) -> bool {
    matches!(
        name,
        "Makefile" | "GNUmakefile" | "makefile" | "CMakeLists.txt" | "Kconfig"
    ) || name.ends_with(".mk")
        || name.ends_with(".mak")
}

fn should_skip_scan_dir(name: &str) -> bool {
    matches!(
        name,
        ".git"
            | ".hg"
            | ".svn"
            | "obj"
            | "build"
            | "target"
            | "dist"
            | "node_modules"
            | "out"
            | ".cache"
            | ".vscode"
            | ".idea"
    )
}

fn collect_build_files_recursive(
    root: &Path,
    dir: &Path,
    depth: usize,
    out: &mut Vec<(String, u64, u128)>,
) {
    if depth > 6 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        let name_os = entry.file_name();
        let name = name_os.to_string_lossy();
        if ft.is_dir() {
            if !should_skip_scan_dir(&name) {
                collect_build_files_recursive(root, &path, depth + 1, out);
            }
        } else if ft.is_file() && is_build_definition_file(&name) {
            if let Ok(meta) = entry.metadata() {
                let mtime_ns = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_nanos())
                    .unwrap_or(0);
                let rel = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .replace('\\', "/");
                out.push((rel, meta.len(), mtime_ns));
            }
        }
    }
}

fn compute_make_plan_key(cwd: &Path, make_bin: &Path, make_args: &[String]) -> String {
    let mut h = FNV1A_128_OFFSET;
    h = fnv1a_128_update(h, MAKE_PLAN_MAGIC);
    h = fnv1a_128_update(h, cwd.to_string_lossy().as_bytes());
    h = fnv1a_128_update(h, &[0]);
    h = fnv1a_128_update(h, make_bin.to_string_lossy().as_bytes());
    h = fnv1a_128_update(h, &[0]);
    if let Ok(meta) = fs::metadata(make_bin) {
        h = fnv1a_128_u64(h, meta.len());
    }
    h = fnv1a_128_u64(h, make_args.len() as u64);
    for a in make_args {
        h = fnv1a_128_u64(h, a.len() as u64);
        h = fnv1a_128_update(h, a.as_bytes());
    }
    let mut build_files = Vec::new();
    collect_build_files_recursive(cwd, cwd, 0, &mut build_files);
    build_files.sort_by(|a, b| a.0.cmp(&b.0));
    h = fnv1a_128_u64(h, build_files.len() as u64);
    for (rel, len, mtime_ns) in build_files {
        h = fnv1a_128_u64(h, rel.len() as u64);
        h = fnv1a_128_update(h, rel.as_bytes());
        h = fnv1a_128_u64(h, len);
        h = fnv1a_128_update(h, &mtime_ns.to_le_bytes());
    }
    format!("{h:032x}")
}

fn collect_seq_response_files(plan: &MakePlan) -> Vec<(PathBuf, Vec<u8>)> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut maybe_capture = |raw: &str| {
        if let Some(rest) = raw.strip_prefix('@') {
            if !rest.is_empty() && seen.insert(rest.to_string()) {
                let p = PathBuf::from(rest);
                if let Ok(meta) = fs::metadata(&p) {
                    if meta.is_file() && meta.len() <= MAX_CACHED_RSP_BYTES {
                        if let Ok(bytes) = fs::read(&p) {
                            out.push((p, bytes));
                        }
                    }
                }
            }
        }
    };
    for job in &plan.seq_jobs {
        match job {
            SeqJob::Direct { args, .. } => {
                for a in args {
                    maybe_capture(a);
                }
            }
            SeqJob::Shell { command } => {
                for tok in command.split_whitespace() {
                    let clean = tok.trim_matches(|c| c == '\'' || c == '"');
                    maybe_capture(clean);
                }
            }
        }
    }
    out
}

fn write_bytes_field(buf: &mut Vec<u8>, bytes: &[u8]) {
    buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn write_str_field(buf: &mut Vec<u8>, s: &str) {
    write_bytes_field(buf, s.as_bytes());
}

fn read_u32_field(data: &[u8], pos: &mut usize) -> Option<u32> {
    let end = pos.checked_add(4)?;
    let slice = data.get(*pos..end)?;
    *pos = end;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_bytes_field<'a>(data: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    let len = read_u32_field(data, pos)? as usize;
    let end = pos.checked_add(len)?;
    let slice = data.get(*pos..end)?;
    *pos = end;
    Some(slice)
}

fn read_str_field(data: &[u8], pos: &mut usize) -> Option<String> {
    let bytes = read_bytes_field(data, pos)?;
    std::str::from_utf8(bytes).ok().map(|s| s.to_string())
}

fn serialize_make_plan(plan: &MakePlan, rsp_files: &[(PathBuf, Vec<u8>)]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(64 * 1024);
    buf.extend_from_slice(MAKE_PLAN_MAGIC);
    buf.extend_from_slice(&(plan.mkdir_dirs.len() as u32).to_le_bytes());
    for d in &plan.mkdir_dirs {
        write_str_field(&mut buf, &d.to_string_lossy());
    }
    buf.extend_from_slice(&(plan.compile_jobs.len() as u32).to_le_bytes());
    for job in &plan.compile_jobs {
        write_str_field(&mut buf, &job.compiler);
        write_str_field(&mut buf, &job.output_obj.to_string_lossy());
        buf.extend_from_slice(&(job.args.len() as u32).to_le_bytes());
        for a in &job.args {
            write_str_field(&mut buf, a);
        }
    }
    buf.extend_from_slice(&(plan.seq_jobs.len() as u32).to_le_bytes());
    for job in &plan.seq_jobs {
        match job {
            SeqJob::Direct { program, args } => {
                buf.push(0);
                write_str_field(&mut buf, program);
                buf.extend_from_slice(&(args.len() as u32).to_le_bytes());
                for a in args {
                    write_str_field(&mut buf, a);
                }
            }
            SeqJob::Shell { command } => {
                buf.push(1);
                write_str_field(&mut buf, command);
            }
        }
    }
    buf.extend_from_slice(&(rsp_files.len() as u32).to_le_bytes());
    for (path, bytes) in rsp_files {
        write_str_field(&mut buf, &path.to_string_lossy());
        write_bytes_field(&mut buf, bytes);
    }
    buf
}

fn deserialize_make_plan(data: &[u8]) -> Option<(MakePlan, Vec<(PathBuf, Vec<u8>)>)> {
    if data.get(0..8) != Some(MAKE_PLAN_MAGIC.as_slice()) {
        return None;
    }
    let mut pos = 8usize;
    let num_dirs = read_u32_field(data, &mut pos)? as usize;
    let mut mkdir_dirs = Vec::with_capacity(num_dirs);
    for _ in 0..num_dirs {
        mkdir_dirs.push(PathBuf::from(read_str_field(data, &mut pos)?));
    }
    let num_compile = read_u32_field(data, &mut pos)? as usize;
    let mut compile_jobs = Vec::with_capacity(num_compile);
    for _ in 0..num_compile {
        let compiler = read_str_field(data, &mut pos)?;
        let output_obj = PathBuf::from(read_str_field(data, &mut pos)?);
        let argc = read_u32_field(data, &mut pos)? as usize;
        let mut args = Vec::with_capacity(argc);
        for _ in 0..argc {
            args.push(read_str_field(data, &mut pos)?);
        }
        compile_jobs.push(CompileJob {
            compiler,
            args,
            output_obj,
        });
    }
    let num_seq = read_u32_field(data, &mut pos)? as usize;
    let mut seq_jobs = Vec::with_capacity(num_seq);
    for _ in 0..num_seq {
        let kind = *data.get(pos)?;
        pos += 1;
        match kind {
            0 => {
                let program = read_str_field(data, &mut pos)?;
                let argc = read_u32_field(data, &mut pos)? as usize;
                let mut args = Vec::with_capacity(argc);
                for _ in 0..argc {
                    args.push(read_str_field(data, &mut pos)?);
                }
                seq_jobs.push(SeqJob::Direct { program, args });
            }
            1 => {
                let command = read_str_field(data, &mut pos)?;
                seq_jobs.push(SeqJob::Shell { command });
            }
            _ => return None,
        }
    }
    let num_rsp = read_u32_field(data, &mut pos)? as usize;
    let mut rsp_files = Vec::with_capacity(num_rsp);
    for _ in 0..num_rsp {
        let p = PathBuf::from(read_str_field(data, &mut pos)?);
        let bytes = read_bytes_field(data, &mut pos)?.to_vec();
        rsp_files.push((p, bytes));
    }
    if pos != data.len() {
        return None;
    }
    Some((
        MakePlan {
            mkdir_dirs,
            compile_jobs,
            seq_jobs,
        },
        rsp_files,
    ))
}

fn load_cached_make_plan(
    cache_dir: &Path,
    key: &str,
) -> Option<(MakePlan, Vec<(PathBuf, Vec<u8>)>)> {
    let path = cache_dir.join(format!("{key}.gcmp"));
    let data = fs::read(&path).ok()?;
    deserialize_make_plan(&data)
}

fn save_cached_make_plan(
    cache_dir: &Path,
    key: &str,
    plan: &MakePlan,
    rsp_files: &[(PathBuf, Vec<u8>)],
) {
    if fs::create_dir_all(cache_dir).is_err() {
        return;
    }
    let dest = cache_dir.join(format!("{key}.gcmp"));
    let tmp = cache_dir.join(format!("{key}.gcmp.tmp.{}", std::process::id()));
    let bytes = serialize_make_plan(plan, rsp_files);
    if fs::write(&tmp, &bytes).is_ok() {
        if fs::rename(&tmp, &dest).is_err() {
            let _ = fs::remove_file(&tmp);
        }
    }
}

pub fn cmd_make_fast(args: &[String]) -> Result<(), String> {
    let opts = parse_make_fast_args(args)?;
    if opts.show_help {
        print_make_fast_help();
        return Ok(());
    }

    // Enable adaptive L1 RAM / L2 Disk caching + auto-daemon by default inside
    // `make-fast` unless explicitly disabled via `--no-cache` or env vars.
    if !opts.no_cache {
        if env::var_os("GPUCXX_CACHE").is_none() {
            unsafe {
                env::set_var("GPUCXX_CACHE", "1");
            }
        }
        if env::var_os("GPUCXX_DAEMON").is_none() {
            unsafe {
                env::set_var("GPUCXX_DAEMON", "auto");
            }
        }
    }

    let total_start = Instant::now();
    let make_bin = discover_make_binary(opts.make_bin.as_deref())?;
    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let plan_cache_dir = make_plan_cache_dir();
    let plan_key = compute_make_plan_key(&cwd, &make_bin, &opts.make_args);

    let plan_start = Instant::now();
    let mut plan_cached = false;
    let mut cached_rsp_files: Vec<(PathBuf, Vec<u8>)> = Vec::new();
    let plan = if !opts.no_plan_cache {
        if let Some((cached_plan, rsp)) = load_cached_make_plan(&plan_cache_dir, &plan_key) {
            plan_cached = true;
            cached_rsp_files = rsp;
            cached_plan
        } else {
            if opts.verbose {
                eprintln!(
                    "[gpucxx make-fast] dry-run: {} -n {}",
                    make_bin.display(),
                    opts.make_args.join(" ")
                );
            }
            let output = Command::new(&make_bin)
                .arg("-n")
                .args(&opts.make_args)
                .stdin(Stdio::null())
                .output()
                .map_err(|e| format!("failed to run `{} -n`: {e}", make_bin.display()))?;

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                let code = output.status.code().unwrap_or(1);
                return Err(format!(
                    "`{} -n` failed with exit code {code}:\n{}",
                    make_bin.display(),
                    stderr.trim()
                ));
            }
            let stdout = String::from_utf8_lossy(&output.stdout);
            let parsed = parse_make_dry_run(&stdout);
            if !parsed.compile_jobs.is_empty() {
                let rsp = collect_seq_response_files(&parsed);
                save_cached_make_plan(&plan_cache_dir, &plan_key, &parsed, &rsp);
            }
            parsed
        }
    } else {
        if opts.verbose {
            eprintln!(
                "[gpucxx make-fast] dry-run: {} -n {}",
                make_bin.display(),
                opts.make_args.join(" ")
            );
        }
        let output = Command::new(&make_bin)
            .arg("-n")
            .args(&opts.make_args)
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("failed to run `{} -n`: {e}", make_bin.display()))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let code = output.status.code().unwrap_or(1);
            return Err(format!(
                "`{} -n` failed with exit code {code}:\n{}",
                make_bin.display(),
                stderr.trim()
            ));
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        parse_make_dry_run(&stdout)
    };
    let plan_ms = plan_start.elapsed().as_millis();

    if opts.dry_run {
        println!(
            "[gpucxx make-fast] dry-run plan: {} mkdir dirs, {} parallel compile jobs, {} sequential link/post jobs (threads={})",
            plan.mkdir_dirs.len(),
            plan.compile_jobs.len(),
            plan.seq_jobs.len(),
            opts.jobs
        );
        if opts.verbose {
            for dir in &plan.mkdir_dirs {
                println!("  [mkdir]   {}", dir.display());
            }
            for job in &plan.compile_jobs {
                println!("  [compile] {} {}", job.compiler, job.args.join(" "));
            }
            for seq in &plan.seq_jobs {
                println!("  [seq]     {}", format_seq_job(seq));
            }
        }
        return Ok(());
    }

    ensure_plan_directories(&plan)?;

    // Phase 1: Parallel in-process compilation via `crate::wrapper::run_wrapper`.
    let compile_start = Instant::now();
    let num_compile = plan.compile_jobs.len();
    let effective_threads = if num_compile == 0 {
        1
    } else {
        opts.jobs.max(1).min(num_compile)
    };

    let failures: Mutex<Vec<(usize, PathBuf, i32)>> = Mutex::new(Vec::new());
    if num_compile > 0 {
        let next_idx = AtomicUsize::new(0);
        let abort_flag = AtomicBool::new(false);
        let jobs_ref = &plan.compile_jobs;
        let verbose = opts.verbose;
        let keep_going = opts.keep_going;

        thread::scope(|scope| {
            for _ in 0..effective_threads {
                scope.spawn(|| loop {
                    if !keep_going && abort_flag.load(Ordering::Acquire) {
                        break;
                    }
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= jobs_ref.len() {
                        break;
                    }
                    let job = &jobs_ref[idx];
                    if verbose {
                        eprintln!(
                            "[gpucxx make-fast] [compile {}/{}] {} {}",
                            idx + 1,
                            jobs_ref.len(),
                            job.compiler,
                            job.args.join(" ")
                        );
                    }
                    let code = run_wrapper(&job.compiler, &job.args);
                    if code != 0 {
                        if let Ok(mut guard) = failures.lock() {
                            guard.push((idx, job.output_obj.clone(), code));
                        }
                        if !keep_going {
                            abort_flag.store(true, Ordering::Release);
                            break;
                        }
                    }
                });
            }
        });
    }
    let compile_ms = compile_start.elapsed().as_millis();

    let mut failed_units = failures
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if !failed_units.is_empty() {
        failed_units.sort_by_key(|(idx, _, _)| *idx);
        let summary: Vec<String> = failed_units
            .iter()
            .take(5)
            .map(|(_, obj, code)| format!("{} (exit {code})", obj.display()))
            .collect();
        let more = if failed_units.len() > 5 {
            format!(" (+{} more)", failed_units.len() - 5)
        } else {
            String::new()
        };
        return Err(format!(
            "compilation failed for {} unit(s): {}{}",
            failed_units.len(),
            summary.join(", "),
            more
        ));
    }

    // Restore any cached `@response_file` needed by sequential link/post steps
    // (e.g. Betaflight `obj/main/betaflight_STM32H743.elf.args` after `rm -rf obj`).
    for (rsp_path, rsp_bytes) in &cached_rsp_files {
        if !rsp_path.is_file() {
            if let Some(parent) = rsp_path.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = fs::create_dir_all(parent);
                }
            }
            let _ = fs::write(rsp_path, rsp_bytes);
        }
    }

    // Phase 2: Sequential link / post-build steps.
    let seq_start = Instant::now();
    for (idx, seq) in plan.seq_jobs.iter().enumerate() {
        if opts.verbose {
            eprintln!(
                "[gpucxx make-fast] [seq {}/{}] {}",
                idx + 1,
                plan.seq_jobs.len(),
                format_seq_job(seq)
            );
        }
        let code = run_seq_job(seq)?;
        if code != 0 {
            return Err(format!(
                "sequential step {}/{} failed with exit code {code}: {}",
                idx + 1,
                plan.seq_jobs.len(),
                format_seq_job(seq)
            ));
        }
    }
    let seq_ms = seq_start.elapsed().as_millis();
    let total_ms = total_start.elapsed().as_millis();

    println!(
        "[gpucxx make-fast] plan={}ms{}, compiled {} units in {}ms (threads={}), linked/post {} steps in {}ms, total={}ms",
        plan_ms,
        if plan_cached { " [cached]" } else { "" },
        num_compile,
        compile_ms,
        effective_threads,
        plan.seq_jobs.len(),
        seq_ms,
        total_ms
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn tokenize_adjacent_single_and_double_quotes() {
        let cmd = r#"arm-none-eabi-gcc -c -D'__FORKNAME__="betaflight"' -D'__TARGET__="STM32H743"' -I"path with spaces/inc" foo.c -o obj/foo.o"#;
        let tokens = tokenize_shell_command(cmd).expect("should tokenize cleanly");
        assert_eq!(
            tokens,
            s(&[
                "arm-none-eabi-gcc",
                "-c",
                r#"-D__FORKNAME__="betaflight""#,
                r#"-D__TARGET__="STM32H743""#,
                "-Ipath with spaces/inc",
                "foo.c",
                "-o",
                "obj/foo.o",
            ])
        );
    }

    #[test]
    fn tokenize_escapes_and_empty_quotes() {
        let cmd = r#"gcc -DFOO=\"bar\" -DBAZ="" -Ifoo\ bar -c main.c -o main.o"#;
        let tokens = tokenize_shell_command(cmd).expect("should tokenize escapes");
        assert_eq!(
            tokens,
            s(&[
                "gcc",
                r#"-DFOO="bar""#,
                "-DBAZ=",
                "-Ifoo bar",
                "-c",
                "main.c",
                "-o",
                "main.o",
            ])
        );
    }

    #[test]
    fn tokenize_rejects_complex_shell_syntax() {
        assert_eq!(tokenize_shell_command("gcc -c a.c | tee log.txt"), None);
        assert_eq!(tokenize_shell_command("echo hi > out.txt"), None);
        assert_eq!(tokenize_shell_command("cat < in.txt"), None);
        assert_eq!(tokenize_shell_command("gcc -DREV=$(git rev-parse HEAD) -c a.c"), None);
        assert_eq!(tokenize_shell_command("gcc -DREV=`date` -c a.c"), None);
        assert_eq!(tokenize_shell_command("rm -f obj/*.o"), None);
        assert_eq!(tokenize_shell_command("ls foo?.c"), None);
        assert_eq!(tokenize_shell_command("sleep 1 &"), None);
        assert_eq!(tokenize_shell_command("gcc -c 'unclosed"), None);
        assert_eq!(tokenize_shell_command("FOO=1 gcc -c a.c -o a.o"), None);
    }

    #[test]
    fn parse_dry_run_mixed_compile_mkdir_and_link() {
        let dry_run = r#"
make: Entering directory '/tmp/proj'
mkdir -p obj/main obj/drivers
echo "Compiling main.c" && \
  arm-none-eabi-gcc -c -mcpu=cortex-m7 -D'__TARGET__="STM32H743"' src/main.c -o obj/main/main.o
@echo "Compiling driver.c"; ccache arm-none-eabi-gcc -c src/driver.c -o obj/drivers/driver.o
gpucxx arm-none-eabi-g++ -c src/app.cpp -o obj/main/app.o
gpucxx wrap clang++ -c src/util.cpp -o obj/main/util.o
printf "Linking...\n"
:
arm-none-eabi-gcc -o obj/firmware.elf obj/main/main.o obj/drivers/driver.o obj/main/app.o obj/main/util.o
arm-none-eabi-objcopy -O ihex obj/firmware.elf obj/firmware.hex
arm-none-eabi-size obj/firmware.elf | tee obj/size.txt
"#;

        let plan = parse_make_dry_run(dry_run);

        assert_eq!(
            plan.mkdir_dirs,
            vec![PathBuf::from("obj/main"), PathBuf::from("obj/drivers")]
        );
        assert_eq!(plan.compile_jobs.len(), 4);

        assert_eq!(plan.compile_jobs[0].compiler, "arm-none-eabi-gcc");
        assert_eq!(plan.compile_jobs[0].output_obj, PathBuf::from("obj/main/main.o"));
        assert!(plan.compile_jobs[0]
            .args
            .contains(&r#"-D__TARGET__="STM32H743""#.to_string()));

        // `ccache` prefix unwrapped
        assert_eq!(plan.compile_jobs[1].compiler, "arm-none-eabi-gcc");
        assert_eq!(
            plan.compile_jobs[1].output_obj,
            PathBuf::from("obj/drivers/driver.o")
        );

        // `gpucxx` prefix unwrapped
        assert_eq!(plan.compile_jobs[2].compiler, "arm-none-eabi-g++");
        assert_eq!(plan.compile_jobs[2].output_obj, PathBuf::from("obj/main/app.o"));

        // `gpucxx wrap` prefix unwrapped
        assert_eq!(plan.compile_jobs[3].compiler, "clang++");
        assert_eq!(plan.compile_jobs[3].output_obj, PathBuf::from("obj/main/util.o"));

        // Sequential jobs preserved in exact order (link, objcopy, piped size)
        assert_eq!(plan.seq_jobs.len(), 3);
        assert_eq!(
            plan.seq_jobs[0],
            SeqJob::Direct {
                program: "arm-none-eabi-gcc".to_string(),
                args: s(&[
                    "-o",
                    "obj/firmware.elf",
                    "obj/main/main.o",
                    "obj/drivers/driver.o",
                    "obj/main/app.o",
                    "obj/main/util.o",
                ]),
            }
        );
        assert_eq!(
            plan.seq_jobs[1],
            SeqJob::Direct {
                program: "arm-none-eabi-objcopy".to_string(),
                args: s(&["-O", "ihex", "obj/firmware.elf", "obj/firmware.hex"]),
            }
        );
        assert_eq!(
            plan.seq_jobs[2],
            SeqJob::Shell {
                command: "arm-none-eabi-size obj/firmware.elf | tee obj/size.txt".to_string(),
            }
        );
    }

    #[test]
    fn parse_dry_run_preserves_redirected_echo_as_shell_job() {
        let dry_run = "echo \"#define VER 1\" > gen/ver.h\necho \"Decorative banner\"\n";
        let plan = parse_make_dry_run(dry_run);
        assert!(plan.compile_jobs.is_empty());
        assert_eq!(
            plan.seq_jobs,
            vec![SeqJob::Shell {
                command: "echo \"#define VER 1\" > gen/ver.h".to_string(),
            }]
        );
    }

    #[test]
    fn parse_make_fast_args_variants() {
        let opts = parse_make_fast_args(&s(&[
            "-j",
            "16",
            "--dry-run",
            "-v",
            "-k",
            "--make=C:\\msys64\\usr\\bin\\make.exe",
            "TARGET=FOO",
            "LTO=no",
            "all",
        ]))
        .expect("should parse mixed options");

        assert!(!opts.show_help);
        assert_eq!(opts.jobs, 16);
        assert!(opts.dry_run);
        assert!(opts.verbose);
        assert!(opts.keep_going);
        assert_eq!(
            opts.make_bin.as_deref(),
            Some(r"C:\msys64\usr\bin\make.exe")
        );
        assert_eq!(opts.make_args, s(&["TARGET=FOO", "LTO=no", "all"]));

        let opts2 = parse_make_fast_args(&s(&["--jobs=8", "--", "-j", "4", "clean"]))
            .expect("should forward after --");
        assert_eq!(opts2.jobs, 8);
        assert_eq!(opts2.make_args, s(&["-j", "4", "clean"]));

        let opts3 = parse_make_fast_args(&s(&["-j12", "TARGET=BAR"]))
            .expect("should parse -j12");
        assert_eq!(opts3.jobs, 12);
        assert_eq!(opts3.make_args, s(&["TARGET=BAR"]));

        assert!(parse_make_fast_args(&s(&["-j", "0"])).is_err());
        assert!(parse_make_fast_args(&s(&["--jobs=abc"])).is_err());
    }

    #[test]
    fn normalizes_msys_drive_paths() {
        assert_eq!(
            normalize_msys_drive_path("/g/betaflight/tools/bin/arm-none-eabi-gcc"),
            "G:/betaflight/tools/bin/arm-none-eabi-gcc"
        );
        assert_eq!(
            normalize_msys_drive_path("-I/c/msys64/include"),
            "-IC:/msys64/include"
        );
        assert_eq!(
            normalize_msys_drive_path("-Wl,-Map=/g/out/fw.map"),
            "-Wl,-Map=G:/out/fw.map"
        );
        assert_eq!(normalize_msys_drive_path("/usr/bin/gcc"), "/usr/bin/gcc");
        assert_eq!(normalize_msys_drive_path("-O2"), "-O2");
    }

    #[test]
    fn make_plan_cache_roundtrip_and_no_cache_flags() {
        let opts = parse_make_fast_args(&s(&["--no-cache", "--no-plan-cache", "all"]))
            .expect("should parse --no-cache flags");
        assert!(opts.no_cache);
        assert!(opts.no_plan_cache);

        let plan = MakePlan {
            mkdir_dirs: vec![PathBuf::from("obj/main")],
            compile_jobs: vec![CompileJob {
                compiler: "arm-none-eabi-gcc".to_string(),
                args: s(&["-O2", "-c", "src/a.c", "-o", "obj/a.o"]),
                output_obj: PathBuf::from("obj/a.o"),
            }],
            seq_jobs: vec![
                SeqJob::Direct {
                    program: "arm-none-eabi-gcc".to_string(),
                    args: s(&["-o", "obj/fw.elf", "@obj/fw.args"]),
                },
                SeqJob::Shell {
                    command: "arm-none-eabi-objcopy -O ihex obj/fw.elf obj/fw.hex".to_string(),
                },
            ],
        };
        let rsp = vec![(PathBuf::from("obj/fw.args"), b"obj/a.o\n".to_vec())];
        let encoded = serialize_make_plan(&plan, &rsp);
        let (decoded_plan, decoded_rsp) =
            deserialize_make_plan(&encoded).expect("valid GCMP0001 roundtrip");
        assert_eq!(decoded_plan, plan);
        assert_eq!(decoded_rsp, rsp);
        assert!(deserialize_make_plan(b"BADMAGIC").is_none());
    }
}
