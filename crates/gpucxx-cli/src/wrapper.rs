//! Universal version-independent `CMAKE_CXX_COMPILER_LAUNCHER` / `CXX_WRAPPER`
//! mode for `gpucxx`.
//!
//! Works transparently with **any** C/C++ compiler (`clang++`, `clang`, `g++`,
//! `gcc`, `c++`, `cc`, `cl.exe`, `clang-cl`) under CMake, Ninja, Make, or
//! direct CLI invocation:
//!
//! - When CMake is configured with `-DCMAKE_CXX_COMPILER_LAUNCHER=gpucxx`,
//!   CMake invokes:
//!   `gpucxx <path-to-compiler> <compiler-args...>`
//! - `gpucxx` always executes the real compiler with inherited stdio first and
//!   returns its exact exit code so builds never break.
//! - When `GPUCXX_LLVM_OFFLOAD=1` (or `GPUCXX_OFFLOAD=1`) is set and the
//!   invocation is a real `-c <src>` compilation (excluding CMake compiler-ID /
//!   `try_compile` probes, `--version`, `-E`, and link-only steps), `gpucxx`
//!   runs a sidecar `clang++ -S -emit-llvm`, lowers the `.ll` IR via
//!   `gpucxx_llvm::parse_llvm_ir_with_report`, optimizes it, compiles eligible
//!   functions on CUDA GPU (or CPU fallback), emits `<obj_stem>.gpucxx.{obj,o}`
//!   and `<obj_stem>.gpucxx.json`, and optionally appends an NDJSON summary
//!   record to `GPUCXX_SUMMARY_LOG`.

use std::env;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use gpucxx_codegen::{
    codegen_module_cpu, optimize_ir_module, write_coff_x64, write_elf64_x86_64,
};
use gpucxx_cuda::GpuCompilerContext;
use gpucxx_ir::{CodegenResult, IrModule, TargetAbi};

/// Returns `true` if `arg` refers to a supported C/C++ compiler binary:
/// `clang++`, `clang`, `g++`, `gcc`, `c++`, `cc`, `cl`, or `clang-cl`
/// (case-insensitive, with or without `.exe`, handling `/` and `\` paths,
/// version suffixes such as `clang++-18` or `g++-14`, and target-triple
/// prefixes such as `x86_64-linux-gnu-g++`).
pub fn is_cxx_compiler(arg: &str) -> bool {
    let base = normalize_compiler_stem(arg);
    if base.is_empty() {
        return false;
    }

    if is_known_compiler_name(&base) {
        return true;
    }

    // Target-triple prefixed compilers, e.g. `x86_64-linux-gnu-g++`,
    // `aarch64-linux-gnu-clang++`, `x86_64-w64-mingw32-gcc`, `arm-none-eabi-c++`.
    // Longest suffixes first so `-clang-cl` and `-clang++` match before `-clang`.
    const TRIPLE_SUFFIXES: &[&str] = &[
        "-clang-cl",
        "-clang++",
        "-clang",
        "-g++",
        "-gcc",
        "-c++",
        "-cc",
    ];
    for suffix in TRIPLE_SUFFIXES {
        if let Some(prefix) = base.strip_suffix(suffix) {
            if is_valid_target_triple_prefix(prefix) {
                return true;
            }
        }
    }

    false
}

/// Extract lowercased compiler basename with `.exe` and trailing `-<ver>` stripped.
/// Resolves Windows 8.3 short paths (e.g. `C:\PROGRA~1\LLVM\bin\CLANG_~1.EXE` -> `clang++`).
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

fn is_known_compiler_name(stem: &str) -> bool {
    matches!(
        stem,
        "clang++" | "clang" | "g++" | "gcc" | "c++" | "cc" | "cl" | "clang-cl"
    )
}

fn is_valid_target_triple_prefix(prefix: &str) -> bool {
    let mut parts = prefix.split('-');
    let Some(first) = parts.next() else {
        return false;
    };
    let Some(second) = parts.next() else {
        // Require at least two components (e.g. `x86_64-linux` or `x86_64-linux-gnu`)
        // to avoid matching unrelated hyphenated tools like `foo-cc`.
        return false;
    };
    let valid_part = |p: &str| {
        !p.is_empty()
            && p.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
    };
    valid_part(first) && valid_part(second) && parts.all(valid_part)
}

/// Returns `true` if `compiler` is a native LLVM Clang frontend (`clang` / `clang++`)
/// that accepts `-S -emit-llvm -o <file>` directly.
fn is_direct_clang(compiler: &str) -> bool {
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

/// Returns `true` if `compiler` uses MSVC-style `/` flags (`cl` or `clang-cl`).
fn is_msvc_style_compiler(compiler: &str) -> bool {
    let base = normalize_compiler_stem(compiler);
    matches!(base.as_str(), "cl" | "clang-cl")
        || base
            .strip_suffix("-clang-cl")
            .map(is_valid_target_triple_prefix)
            .unwrap_or(false)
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

/// Returns `true` if `GPUCXX_LLVM_OFFLOAD=1` or `GPUCXX_OFFLOAD=1` is set.
fn llvm_offload_enabled() -> bool {
    env_flag_enabled("GPUCXX_LLVM_OFFLOAD") || env_flag_enabled("GPUCXX_OFFLOAD")
}

/// Returns `true` if `GPUCXX_WRAPPER_VERBOSE=1` is set.
fn wrapper_verbose_enabled() -> bool {
    env_flag_enabled("GPUCXX_WRAPPER_VERBOSE")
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

/// Discover an installed `clang++` binary for sidecar `-S -emit-llvm` IR emission.
///
/// Search order:
/// 1. `GPUCXX_CLANGXX` environment variable (if set and points to a file),
/// 2. `PATH` (`clang++` / `clang++.exe`),
/// 3. Standard Windows LLVM locations:
///    - `C:\Program Files\LLVM\bin\clang++.exe`
///    - `O:\BuildTools\VS2022\VC\Tools\Llvm\x64\bin\clang++.exe`
pub fn discover_clangxx() -> Option<PathBuf> {
    if let Ok(override_path) = env::var("GPUCXX_CLANGXX") {
        let trimmed = override_path.trim();
        if !trimmed.is_empty() {
            let pb = PathBuf::from(trimmed);
            if pb.is_file() {
                return Some(pb);
            }
        }
    }

    if let Some(p) = find_in_path("clang++") {
        return Some(p);
    }

    #[cfg(windows)]
    {
        for candidate in [
            r"C:\Program Files\LLVM\bin\clang++.exe",
            r"O:\BuildTools\VS2022\VC\Tools\Llvm\x64\bin\clang++.exe",
        ] {
            let pb = PathBuf::from(candidate);
            if pb.is_file() {
                return Some(pb);
            }
        }
    }

    None
}

/// Returns `true` if `arg` looks like a C/C++ source file path
/// (`.cpp`, `.cc`, `.cxx`, or `.c`, case-insensitive).
pub fn is_cxx_source_arg(arg: &str) -> bool {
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

/// Returns `true` if a flag consumes the immediately following CLI argument.
fn flag_takes_separate_value(flag: &str) -> bool {
    matches!(
        flag,
        "-o" | "-I"
            | "-isystem"
            | "-iquote"
            | "-idirafter"
            | "-include"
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
            | "/I"
            | "/D"
            | "/U"
            | "/FI"
            | "/Fo"
            | "/Fd"
            | "/Fe"
    )
}

/// Extract the primary C/C++ source file path from compiler arguments.
pub fn extract_source_file(args: &[String]) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if flag_takes_separate_value(a) {
            i += 2;
            continue;
        }
        if let Some(rest) = a.strip_prefix("/Tp").or_else(|| a.strip_prefix("/Tc")) {
            if is_cxx_source_arg(rest) {
                return Some(rest.to_string());
            }
            i += 1;
            continue;
        }
        if is_cxx_source_arg(a) {
            return Some(a.to_string());
        }
        i += 1;
    }
    None
}

/// Extract the output object file path from `-o <obj>`, `-o<obj>`, or MSVC `/Fo<obj>`.
/// If specified multiple times, the last value wins.
pub fn extract_output_obj(args: &[String]) -> Option<PathBuf> {
    let mut found: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if (a == "-o" || a == "/Fo") && i + 1 < args.len() {
            found = Some(PathBuf::from(&args[i + 1]));
            i += 2;
            continue;
        }
        if let Some(rest) = a.strip_prefix("-o") {
            if !rest.is_empty() {
                found = Some(PathBuf::from(rest));
            }
            i += 1;
            continue;
        }
        if let Some(rest) = a.strip_prefix("/Fo").or_else(|| a.strip_prefix("-Fo")) {
            let path = rest.strip_prefix(':').unwrap_or(rest);
            if !path.is_empty() {
                found = Some(PathBuf::from(path));
            }
            i += 1;
            continue;
        }
        i += 1;
    }
    found
}

/// Returns `true` if `src` is a CMake/Autoconf/Meson compiler probe or feature-test file.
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

/// Decide whether this compiler invocation is a real `-c <src>` compilation
/// eligible for sidecar LLVM IR offload (filtering out `--version`, `-E`, `-S`,
/// `-M`, link-only invocations, and CMake `try_compile` / compiler-ID probes).
pub fn should_offload_cxx(args: &[String]) -> bool {
    let mut has_compile_flag = false;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if matches!(
            a,
            "--version"
                | "-v"
                | "-V"
                | "--help"
                | "-h"
                | "/?"
                | "-dumpversion"
                | "-dumpmachine"
                | "-dumpspecs"
                | "-E"
                | "/E"
                | "/P"
                | "-S"
                | "-fsyntax-only"
                | "-M"
                | "-MM"
                | "-emit-llvm"
                | "-###"
        ) || a.starts_with("-print-")
            || a.starts_with("--print-")
        {
            return false;
        }
        if a == "-c" || a == "/c" {
            has_compile_flag = true;
            i += 1;
            continue;
        }
        if flag_takes_separate_value(a) {
            i += 2;
            continue;
        }
        i += 1;
    }

    if !has_compile_flag {
        return false;
    }

    let Some(src) = extract_source_file(args) else {
        return false;
    };
    if is_build_system_probe_source(&src) {
        return false;
    }

    true
}

/// Rewrite compiler arguments for a sidecar `clang++ -S -emit-llvm -o <ll_out>`
/// invocation:
/// - Strips `-c` / `/c`, `-o <obj>` / `/Fo<obj>`, dependency-file flags
///   (`-MD`, `-MMD`, `-MP`, `-MF`, `-MT`, `-MQ`, `/showIncludes`), and
///   linker/LTO flags that conflict with `-S -emit-llvm`.
/// - When wrapping MSVC `cl.exe` / `clang-cl`, translates common `/I`, `/D`,
///   `/U`, `/std:`, and `/O` flags to Clang syntax and drops MSVC-only `/` flags.
/// - Appends `-S -emit-llvm -o <ll_out>`.
pub fn build_emit_llvm_args(compiler: &str, args: &[String], ll_out: &Path) -> Vec<String> {
    let msvc = is_msvc_style_compiler(compiler);
    let mut out = Vec::with_capacity(args.len() + 4);
    let mut i = 0;

    while i < args.len() {
        let a = args[i].as_str();

        // Strip compile-only flag (replaced by -S -emit-llvm).
        if a == "-c" || a == "/c" {
            i += 1;
            continue;
        }

        // Strip original output path (replaced by -o <ll_out>).
        if a == "-o" || a == "/Fo" {
            i += 2;
            continue;
        }
        if (a.starts_with("-o") && a.len() > 2)
            || a.starts_with("/Fo")
            || a.starts_with("-Fo")
        {
            i += 1;
            continue;
        }

        // Strip dependency-generation flags so sidecar emission never clobbers `.d` files.
        if matches!(a, "-MF" | "-MT" | "-MQ") {
            i += 2;
            continue;
        }
        if matches!(a, "-MD" | "-MMD" | "-MP" | "/showIncludes")
            || a.starts_with("-MF")
            || a.starts_with("-MT")
            || a.starts_with("-MQ")
        {
            i += 1;
            continue;
        }

        // Strip flags that conflict with `-S -emit-llvm`.
        if matches!(
            a,
            "-flto"
                | "-save-temps"
                | "-gsplit-dwarf"
                | "-fembed-bitcode"
                | "-fcolor-diagnostics"
                | "-fdiagnostics-color=always"
        ) || a.starts_with("-flto=")
            || a.starts_with("-Wa,")
            || a.starts_with("-Wl,")
            || a.starts_with("-fdump-")
        {
            i += 1;
            continue;
        }

        if msvc {
            if a == "/I" && i + 1 < args.len() {
                out.push("-I".to_string());
                out.push(args[i + 1].clone());
                i += 2;
                continue;
            }
            if let Some(dir) = a.strip_prefix("/I") {
                if !dir.is_empty() {
                    out.push(format!("-I{dir}"));
                }
                i += 1;
                continue;
            }
            if a == "/D" && i + 1 < args.len() {
                out.push("-D".to_string());
                out.push(args[i + 1].clone());
                i += 2;
                continue;
            }
            if let Some(def) = a.strip_prefix("/D") {
                if !def.is_empty() {
                    out.push(format!("-D{def}"));
                }
                i += 1;
                continue;
            }
            if a == "/U" && i + 1 < args.len() {
                out.push("-U".to_string());
                out.push(args[i + 1].clone());
                i += 2;
                continue;
            }
            if let Some(undef) = a.strip_prefix("/U") {
                if !undef.is_empty() {
                    out.push(format!("-U{undef}"));
                }
                i += 1;
                continue;
            }
            if let Some(std_val) = a.strip_prefix("/std:") {
                if !std_val.is_empty() {
                    out.push(format!("-std={std_val}"));
                }
                i += 1;
                continue;
            }
            if a == "/Od" {
                out.push("-O0".to_string());
                i += 1;
                continue;
            }
            if matches!(a, "/O1" | "/O2" | "/Ox") {
                out.push(if a == "/O1" { "-O1" } else { "-O2" }.to_string());
                i += 1;
                continue;
            }
            if let Some(src) = a.strip_prefix("/Tp").or_else(|| a.strip_prefix("/Tc")) {
                if !src.is_empty() {
                    out.push(src.to_string());
                }
                i += 1;
                continue;
            }
            if matches!(a, "/FI" | "/Fd" | "/Fe") {
                i += 2;
                continue;
            }
            if a.starts_with('/') {
                // Drop remaining MSVC-only switches (/nologo, /EHsc, /MD, /W4, /Zi, etc.).
                i += 1;
                continue;
            }
        }

        out.push(args[i].clone());
        i += 1;
    }

    out.push("-S".to_string());
    out.push("-emit-llvm".to_string());
    out.push("-o".to_string());
    out.push(ll_out.to_string_lossy().into_owned());
    out
}

fn sanitize_filename(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        "unknown".to_string()
    } else {
        s
    }
}

/// Derive a clean stem for the compiled translation unit from `-o <obj>` or the source filename.
pub fn extract_unit_stem(args: &[String]) -> String {
    if let Some(obj) = extract_output_obj(args) {
        if let Some(stem) = obj.file_stem().and_then(|s| s.to_str()) {
            if !stem.is_empty() {
                return sanitize_filename(stem);
            }
        }
    }
    if let Some(src) = extract_source_file(args) {
        if let Some(stem) = Path::new(&src).file_stem().and_then(|s| s.to_str()) {
            if !stem.is_empty() {
                return sanitize_filename(stem);
            }
        }
    }
    "unknown".to_string()
}

/// Resolve the output directory for `<obj_stem>.gpucxx.{obj,o}` and `.gpucxx.json`:
/// 1. `GPUCXX_OFFLOAD_DIR` override (if `Some` and non-empty),
/// 2. Parent directory of `-o <obj>` (if `-o` is present; `.` for bare filenames),
/// 3. `std::env::temp_dir()` fallback.
pub fn resolve_offload_dir(args: &[String], env_override: Option<&str>) -> PathBuf {
    if let Some(dir) = env_override {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Some(obj) = extract_output_obj(args) {
        if let Some(parent) = obj.parent() {
            if !parent.as_os_str().is_empty() {
                return parent.to_path_buf();
            }
        }
        return PathBuf::from(".");
    }
    env::temp_dir()
}

fn temp_ll_path(unit_stem: &str) -> PathBuf {
    let pid = std::process::id();
    let safe = sanitize_filename(unit_stem);
    env::temp_dir().join(format!("gpucxx_wrap_{safe}_{pid}.ll"))
}

/// Escape a string for safe embedding inside a JSON string literal.
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// Metadata written to `<out_dir>/<obj_stem>.gpucxx.json`.
pub struct OffloadManifest<'a> {
    pub unit: &'a str,
    pub compiler: &'a str,
    pub backend: &'a str,
    pub total_funcs: usize,
    pub offloaded_funcs: usize,
    pub total_text_bytes: usize,
    pub obj_bytes: usize,
    pub ll_parse_ms: f64,
    pub codegen_ms: f64,
    pub obj_path: &'a str,
    pub func_names: &'a [String],
}

/// Format an `OffloadManifest` as clean, indented JSON (zero external deps).
pub fn format_offload_manifest(m: &OffloadManifest<'_>) -> String {
    let ll_parse_ms = if m.ll_parse_ms.is_finite() {
        m.ll_parse_ms
    } else {
        0.0
    };
    let codegen_ms = if m.codegen_ms.is_finite() {
        m.codegen_ms
    } else {
        0.0
    };

    let mut out = String::with_capacity(300 + m.func_names.len() * 24);
    out.push_str("{\n");
    out.push_str(&format!("  \"unit\": \"{}\",\n", json_escape(m.unit)));
    out.push_str(&format!(
        "  \"compiler\": \"{}\",\n",
        json_escape(m.compiler)
    ));
    out.push_str(&format!(
        "  \"backend\": \"{}\",\n",
        json_escape(m.backend)
    ));
    out.push_str(&format!("  \"total_funcs\": {},\n", m.total_funcs));
    out.push_str(&format!("  \"offloaded_funcs\": {},\n", m.offloaded_funcs));
    out.push_str(&format!(
        "  \"total_text_bytes\": {},\n",
        m.total_text_bytes
    ));
    out.push_str(&format!("  \"obj_bytes\": {},\n", m.obj_bytes));
    out.push_str(&format!("  \"ll_parse_ms\": {:.3},\n", ll_parse_ms));
    out.push_str(&format!("  \"codegen_ms\": {:.3},\n", codegen_ms));
    out.push_str(&format!(
        "  \"obj_path\": \"{}\",\n",
        json_escape(m.obj_path)
    ));
    if m.func_names.is_empty() {
        out.push_str("  \"func_names\": []\n");
    } else {
        out.push_str("  \"func_names\": [\n");
        for (idx, name) in m.func_names.iter().enumerate() {
            let comma = if idx + 1 < m.func_names.len() { "," } else { "" };
            out.push_str(&format!("    \"{}\"{comma}\n", json_escape(name)));
        }
        out.push_str("  ]\n");
    }
    out.push_str("}\n");
    out
}

/// Compact per-translation-unit profiling record emitted as NDJSON (1 JSON line
/// per unit) when `GPUCXX_SUMMARY_LOG=<path>` or `GPUCXX_WRAPPER_VERBOSE=1` is set.
pub struct UnitSummaryRecord<'a> {
    pub unit: &'a str,
    pub compiler: &'a str,
    pub backend: &'a str,
    pub total_funcs: usize,
    pub offloaded_funcs: usize,
    pub text_bytes: usize,
    pub obj_bytes: usize,
    pub ll_parse_ms: f64,
    pub codegen_ms: f64,
    pub obj_path: &'a str,
}

/// Format a `UnitSummaryRecord` as a single compact NDJSON line (no trailing newline).
pub fn format_summary_ndjson_line(r: &UnitSummaryRecord<'_>) -> String {
    let ll_parse_ms = if r.ll_parse_ms.is_finite() {
        r.ll_parse_ms
    } else {
        0.0
    };
    let codegen_ms = if r.codegen_ms.is_finite() {
        r.codegen_ms
    } else {
        0.0
    };
    let compile_ms = ll_parse_ms + codegen_ms;
    format!(
        "{{\"unit\":\"{}\",\"compiler\":\"{}\",\"backend\":\"{}\",\"total_funcs\":{},\"offloaded_funcs\":{},\"text_bytes\":{},\"obj_bytes\":{},\"ll_parse_ms\":{:.3},\"codegen_ms\":{:.3},\"compile_ms\":{:.3},\"obj_path\":\"{}\"}}",
        json_escape(r.unit),
        json_escape(r.compiler),
        json_escape(r.backend),
        r.total_funcs,
        r.offloaded_funcs,
        r.text_bytes,
        r.obj_bytes,
        ll_parse_ms,
        codegen_ms,
        compile_ms,
        json_escape(r.obj_path),
    )
}

/// Append a single NDJSON line to `log_path`, creating parent directories as needed.
pub fn append_summary_log(log_path: &Path, line: &str) -> std::io::Result<()> {
    if let Some(parent) = log_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)?;
    // Build a single contiguous buffer so `write_all` issues one atomic append syscall
    // under high-parallelism Ninja/Make builds (avoids `writeln!` splitting line + `\n`).
    let mut buf = Vec::with_capacity(line.len() + 1);
    buf.extend_from_slice(line.as_bytes());
    buf.push(b'\n');
    file.write_all(&buf)
}

/// Parsed per-unit row from a `GPUCXX_SUMMARY_LOG` NDJSON file.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedSummaryRow {
    pub unit: String,
    pub compiler: String,
    pub backend: String,
    pub total_funcs: usize,
    pub offloaded_funcs: usize,
    pub text_bytes: usize,
    pub obj_bytes: usize,
    pub ll_parse_ms: f64,
    pub codegen_ms: f64,
    pub compile_ms: f64,
    pub obj_path: String,
}

/// Aggregated statistics for a multi-unit `GPUCXX_SUMMARY_LOG` NDJSON file.
#[derive(Debug, Clone, PartialEq)]
pub struct SummaryReport {
    pub rows: Vec<ParsedSummaryRow>,
    pub total_units: usize,
    pub offloaded_units: usize,
    pub total_funcs: usize,
    pub offloaded_funcs: usize,
    pub total_text_bytes: usize,
    pub total_obj_bytes: usize,
    pub total_compile_ms: f64,
}

fn skip_json_ws(bytes: &[u8], i: &mut usize) {
    while *i < bytes.len() && matches!(bytes[*i], b' ' | b'\t' | b'\r' | b'\n') {
        *i += 1;
    }
}

fn parse_json_string(s: &str, i: &mut usize) -> Result<String, String> {
    let bytes = s.as_bytes();
    if *i >= bytes.len() || bytes[*i] != b'"' {
        return Err(format!("expected '\"' at byte offset {}", *i));
    }
    *i += 1;
    let mut out = String::new();
    while *i < bytes.len() {
        let b = bytes[*i];
        if b == b'"' {
            *i += 1;
            return Ok(out);
        }
        if b == b'\\' {
            *i += 1;
            if *i >= bytes.len() {
                return Err("unterminated escape sequence in JSON string".to_string());
            }
            match bytes[*i] {
                b'"' => {
                    out.push('"');
                    *i += 1;
                }
                b'\\' => {
                    out.push('\\');
                    *i += 1;
                }
                b'/' => {
                    out.push('/');
                    *i += 1;
                }
                b'n' => {
                    out.push('\n');
                    *i += 1;
                }
                b'r' => {
                    out.push('\r');
                    *i += 1;
                }
                b't' => {
                    out.push('\t');
                    *i += 1;
                }
                b'b' => {
                    out.push('\u{0008}');
                    *i += 1;
                }
                b'f' => {
                    out.push('\u{000C}');
                    *i += 1;
                }
                b'u' => {
                    *i += 1;
                    if *i + 4 > bytes.len() {
                        return Err("truncated \\uXXXX escape in JSON string".to_string());
                    }
                    let hex = &s[*i..*i + 4];
                    let code = u32::from_str_radix(hex, 16)
                        .map_err(|_| format!("invalid \\uXXXX escape: \\u{hex}"))?;
                    if let Some(ch) = char::from_u32(code) {
                        out.push(ch);
                    }
                    *i += 4;
                }
                other => {
                    return Err(format!("unsupported JSON escape '\\{}'", other as char));
                }
            }
        } else {
            let ch = s[*i..].chars().next().ok_or("unexpected end of string")?;
            out.push(ch);
            *i += ch.len_utf8();
        }
    }
    Err("unterminated JSON string".to_string())
}

fn parse_json_raw_token<'a>(s: &'a str, i: &mut usize) -> Result<&'a str, String> {
    let bytes = s.as_bytes();
    let start = *i;
    while *i < bytes.len() && !matches!(bytes[*i], b',' | b'}' | b' ' | b'\t' | b'\r' | b'\n') {
        *i += 1;
    }
    if *i == start {
        return Err(format!("expected JSON value at byte offset {start}"));
    }
    Ok(&s[start..*i])
}

/// Parse a single NDJSON object line emitted by `format_summary_ndjson_line`.
pub fn parse_summary_ndjson_line(line: &str) -> Result<ParsedSummaryRow, String> {
    let bytes = line.as_bytes();
    let mut i = 0;
    skip_json_ws(bytes, &mut i);
    if i >= bytes.len() || bytes[i] != b'{' {
        return Err("expected JSON object starting with '{'".to_string());
    }
    i += 1;

    let mut unit: Option<String> = None;
    let mut compiler = String::new();
    let mut backend = String::from("unknown");
    let mut total_funcs: usize = 0;
    let mut offloaded_funcs: usize = 0;
    let mut text_bytes: usize = 0;
    let mut obj_bytes: usize = 0;
    let mut ll_parse_ms: f64 = 0.0;
    let mut codegen_ms: f64 = 0.0;
    let mut compile_ms: Option<f64> = None;
    let mut obj_path = String::new();

    loop {
        skip_json_ws(bytes, &mut i);
        if i >= bytes.len() {
            return Err("unterminated JSON object (missing '}')".to_string());
        }
        if bytes[i] == b'}' {
            i += 1;
            break;
        }
        let key = parse_json_string(line, &mut i)?;
        skip_json_ws(bytes, &mut i);
        if i >= bytes.len() || bytes[i] != b':' {
            return Err(format!("expected ':' after key '{key}'"));
        }
        i += 1;
        skip_json_ws(bytes, &mut i);
        if i >= bytes.len() {
            return Err(format!("missing value for key '{key}'"));
        }

        if bytes[i] == b'"' {
            let val = parse_json_string(line, &mut i)?;
            match key.as_str() {
                "unit" => unit = Some(val),
                "compiler" => compiler = val,
                "backend" => backend = val,
                "obj_path" => obj_path = val,
                _ => {}
            }
        } else {
            let tok = parse_json_raw_token(line, &mut i)?;
            match key.as_str() {
                "total_funcs" => {
                    total_funcs = tok
                        .parse::<usize>()
                        .map_err(|_| format!("invalid total_funcs '{tok}'"))?;
                }
                "offloaded_funcs" => {
                    offloaded_funcs = tok
                        .parse::<usize>()
                        .map_err(|_| format!("invalid offloaded_funcs '{tok}'"))?;
                }
                "text_bytes" => {
                    text_bytes = tok
                        .parse::<usize>()
                        .map_err(|_| format!("invalid text_bytes '{tok}'"))?;
                }
                "obj_bytes" => {
                    obj_bytes = tok
                        .parse::<usize>()
                        .map_err(|_| format!("invalid obj_bytes '{tok}'"))?;
                }
                "ll_parse_ms" => {
                    ll_parse_ms = tok
                        .parse::<f64>()
                        .map_err(|_| format!("invalid ll_parse_ms '{tok}'"))?;
                }
                "codegen_ms" => {
                    codegen_ms = tok
                        .parse::<f64>()
                        .map_err(|_| format!("invalid codegen_ms '{tok}'"))?;
                }
                "compile_ms" => {
                    compile_ms = Some(
                        tok.parse::<f64>()
                            .map_err(|_| format!("invalid compile_ms '{tok}'"))?,
                    );
                }
                _ => {}
            }
        }

        skip_json_ws(bytes, &mut i);
        if i < bytes.len() && bytes[i] == b',' {
            i += 1;
        } else if i < bytes.len() && bytes[i] == b'}' {
            i += 1;
            break;
        } else {
            return Err(format!("expected ',' or '}}' at byte offset {i}"));
        }
    }

    skip_json_ws(bytes, &mut i);
    if i != bytes.len() {
        return Err(format!("unexpected trailing characters at byte offset {i}"));
    }

    let unit = unit.ok_or_else(|| "missing required \"unit\" field".to_string())?;
    let total_ms = compile_ms.unwrap_or(ll_parse_ms + codegen_ms);

    Ok(ParsedSummaryRow {
        unit,
        compiler,
        backend,
        total_funcs,
        offloaded_funcs,
        text_bytes,
        obj_bytes,
        ll_parse_ms,
        codegen_ms,
        compile_ms: total_ms,
        obj_path,
    })
}

/// Parse an entire `GPUCXX_SUMMARY_LOG` NDJSON payload into a `SummaryReport`.
pub fn parse_summary_ndjson(ndjson: &str) -> Result<SummaryReport, String> {
    let mut rows = Vec::new();
    let mut offloaded_units = 0usize;
    let mut total_funcs = 0usize;
    let mut offloaded_funcs = 0usize;
    let mut total_text_bytes = 0usize;
    let mut total_obj_bytes = 0usize;
    let mut total_compile_ms = 0.0f64;

    for (idx, raw_line) in ndjson.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row = parse_summary_ndjson_line(trimmed)
            .map_err(|e| format!("NDJSON parse error on line {}: {e}", idx + 1))?;
        if row.offloaded_funcs > 0 {
            offloaded_units += 1;
        }
        total_funcs += row.total_funcs;
        offloaded_funcs += row.offloaded_funcs;
        total_text_bytes += row.text_bytes;
        total_obj_bytes += row.obj_bytes;
        if row.compile_ms.is_finite() {
            total_compile_ms += row.compile_ms;
        }
        rows.push(row);
    }

    let total_units = rows.len();
    Ok(SummaryReport {
        rows,
        total_units,
        offloaded_units,
        total_funcs,
        offloaded_funcs,
        total_text_bytes,
        total_obj_bytes,
        total_compile_ms,
    })
}

/// Format an NDJSON `GPUCXX_SUMMARY_LOG` payload as a clean, aligned table for
/// `gpucxx cmake-stats <summary.ndjson>`.
pub fn summarize_ndjson(ndjson: &str) -> Result<String, String> {
    let report = parse_summary_ndjson(ndjson)?;
    if report.rows.is_empty() {
        return Ok(
            "gpucxx cmake-stats summary (0 units)\n(no translation unit records found in log)\n"
                .to_string(),
        );
    }

    let total_unit_label = format!("TOTAL ({})", report.total_units);
    let total_backend_label = format!("{} offloaded", report.offloaded_units);
    let total_funcs_str = format!("{}/{}", report.offloaded_funcs, report.total_funcs);
    let total_text_str = report.total_text_bytes.to_string();
    let total_obj_str = report.total_obj_bytes.to_string();
    let total_ms_str = format!("{:.3}", report.total_compile_ms);

    let mut w_unit = "Unit".len().max(total_unit_label.len());
    let mut w_backend = "Backend".len().max(total_backend_label.len());
    let mut w_funcs = "Funcs (Off/Tot)".len().max(total_funcs_str.len());
    let mut w_text = ".text B".len().max(total_text_str.len());
    let mut w_obj = ".obj B".len().max(total_obj_str.len());
    let mut w_ms = "Compile ms".len().max(total_ms_str.len());

    let formatted_rows: Vec<(String, String, String, String, String, String)> = report
        .rows
        .iter()
        .map(|r| {
            let f = format!("{}/{}", r.offloaded_funcs, r.total_funcs);
            let t = r.text_bytes.to_string();
            let o = r.obj_bytes.to_string();
            let m = format!(
                "{:.3}",
                if r.compile_ms.is_finite() {
                    r.compile_ms
                } else {
                    0.0
                }
            );
            w_unit = w_unit.max(r.unit.len());
            w_backend = w_backend.max(r.backend.len());
            w_funcs = w_funcs.max(f.len());
            w_text = w_text.max(t.len());
            w_obj = w_obj.max(o.len());
            w_ms = w_ms.max(m.len());
            (r.unit.clone(), r.backend.clone(), f, t, o, m)
        })
        .collect();

    let table_width = w_unit + 2 + w_backend + 2 + w_funcs + 2 + w_text + 2 + w_obj + 2 + w_ms;
    let eq_rule = "=".repeat(table_width);
    let dash_rule = "-".repeat(table_width);

    let mut out = String::new();
    out.push_str(&format!(
        "gpucxx cmake-stats summary ({} unit{}, {} offloaded)\n",
        report.total_units,
        if report.total_units == 1 { "" } else { "s" },
        report.offloaded_units
    ));
    out.push_str(&format!("{eq_rule}\n"));
    out.push_str(&format!(
        "{:<w_unit$}  {:<w_backend$}  {:>w_funcs$}  {:>w_text$}  {:>w_obj$}  {:>w_ms$}\n",
        "Unit", "Backend", "Funcs (Off/Tot)", ".text B", ".obj B", "Compile ms"
    ));
    out.push_str(&format!("{dash_rule}\n"));

    for (u, b, f, t, o, m) in &formatted_rows {
        out.push_str(&format!(
            "{:<w_unit$}  {:<w_backend$}  {:>w_funcs$}  {:>w_text$}  {:>w_obj$}  {:>w_ms$}\n",
            u, b, f, t, o, m
        ));
    }

    out.push_str(&format!("{dash_rule}\n"));
    out.push_str(&format!(
        "{:<w_unit$}  {:<w_backend$}  {:>w_funcs$}  {:>w_text$}  {:>w_obj$}  {:>w_ms$}\n",
        total_unit_label,
        total_backend_label,
        total_funcs_str,
        total_text_str,
        total_obj_str,
        total_ms_str
    ));
    out.push_str(&format!("{eq_rule}\n"));
    Ok(out)
}

/// Read an NDJSON file produced by `GPUCXX_SUMMARY_LOG=<path>` during a CMake,
/// Ninja, or Make build and print a clean, aligned summary table.
pub fn print_summary_log_report(path: &Path) -> Result<(), String> {
    let content = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read summary log '{}': {e}", path.display()))?;
    let report = summarize_ndjson(&content)?;
    print!("{report}");
    Ok(())
}

fn record_unit_summary(rec: &UnitSummaryRecord<'_>) {
    let summary_log = env::var("GPUCXX_SUMMARY_LOG")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let verbose = wrapper_verbose_enabled();

    if summary_log.is_none() && !verbose {
        return;
    }
    let line = format_summary_ndjson_line(rec);
    if let Some(path) = summary_log {
        let _ = append_summary_log(Path::new(&path), &line);
    }
    if verbose {
        eprintln!("[gpucxx-wrapper] summary: {line}");
    }
}

/// Locate `gpucxx_kernels.fatbin` / `gpucxx_kernels.ptx` via environment overrides,
/// CWD ancestors, and executable directory ancestors.
fn find_kernel_binary() -> Option<PathBuf> {
    for var in ["GPUCXX_KERNEL_PATH", "GPURUSTC_KERNEL_PATH"] {
        if let Ok(val) = env::var(var) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }

    const CANDIDATES: &[&str] = &[
        "cuda/gpucxx_kernels.fatbin",
        "gpucxx_kernels.fatbin",
        "cuda/gpucxx_kernels.ptx",
        "gpucxx_kernels.ptx",
    ];

    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = env::current_dir() {
        roots.push(cwd);
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            roots.push(dir.to_path_buf());
        }
    }

    for root in roots {
        let mut dir = Some(root.as_path());
        while let Some(d) = dir {
            for rel in CANDIDATES {
                let candidate = d.join(rel);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
            dir = d.parent();
        }
    }

    None
}

fn codegen_ir_module(
    module: &IrModule,
    requested_backend: &str,
    abi: TargetAbi,
) -> Result<(CodegenResult, String, f64), String> {
    let t0 = Instant::now();
    let mode = requested_backend.trim().to_ascii_lowercase();

    if mode != "cpu" {
        if let Some(kernel_path) = find_kernel_binary() {
            if let Ok(ctx) = GpuCompilerContext::try_new(&kernel_path) {
                match ctx.codegen_module_gpu(module, abi) {
                    Ok(res) => {
                        let ms = t0.elapsed().as_secs_f64() * 1000.0;
                        return Ok((res, format!("GPU ({})", ctx.device_name), ms));
                    }
                    Err(e) if mode == "gpu" => return Err(e),
                    Err(_) => {
                        // Fall through to CPU in `auto` mode.
                    }
                }
            }
        }
        if mode == "gpu" {
            return Err("GPU backend requested but CUDA kernel/device unavailable".to_string());
        }
    }

    let res = codegen_module_cpu(module, abi)?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((res, "CPU".to_string(), ms))
}

/// Run the sidecar `clang++ -S -emit-llvm` + `gpucxx_llvm` lowering + IR opt +
/// GPU/CPU x86-64 codegen, writing `<obj_stem>.gpucxx.{obj,o}` and
/// `<obj_stem>.gpucxx.json`. Never fails the host CMake/Ninja/Make build.
fn try_offload_llvm(compiler: &str, args: &[String]) {
    let unit_stem = extract_unit_stem(args);
    let compiler_tag = compiler
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(compiler)
        .to_string();

    let emit_compiler: PathBuf = if is_direct_clang(compiler) {
        PathBuf::from(compiler)
    } else {
        match discover_clangxx() {
            Some(p) => p,
            None => {
                if wrapper_verbose_enabled() {
                    eprintln!(
                        "[gpucxx-wrapper] unit={unit_stem} skipped: `clang++` not found for sidecar `-S -emit-llvm`"
                    );
                }
                return;
            }
        }
    };

    let ll_path = temp_ll_path(&unit_stem);
    let ll_args = build_emit_llvm_args(compiler, args, &ll_path);

    let shadow_ok = Command::new(&emit_compiler)
        .args(&ll_args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);

    if !shadow_ok || !ll_path.exists() {
        let _ = std::fs::remove_file(&ll_path);
        return;
    }

    let ll_text = match std::fs::read_to_string(&ll_path) {
        Ok(t) => t,
        Err(_) => {
            let _ = std::fs::remove_file(&ll_path);
            return;
        }
    };
    let _ = std::fs::remove_file(&ll_path);

    let requested_backend = env::var("GPUCXX_BACKEND").unwrap_or_else(|_| "auto".to_string());
    let t_parse = Instant::now();
    let (mut module, report) = match gpucxx_llvm::parse_llvm_ir_with_report(&ll_text) {
        Ok(parsed) => parsed,
        Err(_) => return,
    };

    let total_funcs = report.total_fns.max(module.funcs.len());
    if report.imported_fns == 0 || module.funcs.is_empty() {
        let ll_parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[gpucxx-wrapper] unit={unit_stem} compiler={compiler_tag} offloaded=0/{total_funcs} funcs (0 B x86-64 on {requested_backend})"
        );
        record_unit_summary(&UnitSummaryRecord {
            unit: &unit_stem,
            compiler: &compiler_tag,
            backend: &requested_backend,
            total_funcs,
            offloaded_funcs: 0,
            text_bytes: 0,
            obj_bytes: 0,
            ll_parse_ms,
            codegen_ms: 0.0,
            obj_path: "",
        });
        return;
    }

    let abi = TargetAbi::host_default();
    let emit_elf = matches!(abi, TargetAbi::SysV);
    let obj_ext = if emit_elf { "gpucxx.o" } else { "gpucxx.obj" };

    // Fast path: when GPUCXX_DAEMON is set (e.g. `1`, `auto`, or `127.0.0.1:45905`),
    // dispatch the lowered IrModule to the persistent hot-VRAM compilation daemon
    // before spawning an in-process CUDA context. Seamlessly fall back to local
    // codegen if the daemon is unreachable or returns an error.
    let daemon_result = env::var("GPUCXX_DAEMON")
        .ok()
        .and_then(|v| crate::daemon::resolve_daemon_addr(Some(&v)))
        .and_then(|addr| {
            let ll_parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;
            match crate::daemon::daemon_compile_ir(&addr, &module, abi, emit_elf, true) {
                Ok(reply) => {
                    let offloaded_names = if reply.text_bytes > 0 {
                        module.func_names.clone()
                    } else {
                        Vec::new()
                    };
                    Some((
                        reply.obj_bytes,
                        format!("daemon:{}", reply.backend),
                        reply.codegen_ms,
                        ll_parse_ms,
                        reply.text_bytes as usize,
                        offloaded_names,
                    ))
                }
                Err(err) => {
                    if wrapper_verbose_enabled() {
                        eprintln!(
                            "[gpucxx-wrapper] unit={unit_stem} daemon `{addr}` unavailable ({err}); falling back to local codegen"
                        );
                    }
                    None
                }
            }
        });

    let compiled = if let Some(d) = daemon_result {
        Ok(d)
    } else {
        optimize_ir_module(&mut module);
        let ll_parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;
        codegen_ir_module(&module, &requested_backend, abi).map(|(res, backend_label, cg_ms)| {
            let mut offloaded_names = Vec::new();
            let mut text_bytes = 0usize;
            for (idx, meta) in res.metas.iter().enumerate() {
                if meta.status == 0 {
                    if let Some(name) = res.func_names.get(idx) {
                        offloaded_names.push(name.clone());
                    }
                    text_bytes += meta.code_len as usize;
                }
            }
            let obj_bytes = if emit_elf {
                write_elf64_x86_64(&res)
            } else {
                write_coff_x64(&res)
            };
            (
                obj_bytes,
                backend_label,
                cg_ms,
                ll_parse_ms,
                text_bytes,
                offloaded_names,
            )
        })
    };

    match compiled {
        Ok((obj_bytes, backend_label, cg_ms, ll_parse_ms, text_bytes, offloaded_names)) => {
            let offloaded = offloaded_names.len();

            if offloaded > 0 {
                let env_dir = env::var("GPUCXX_OFFLOAD_DIR").ok();
                let out_dir = resolve_offload_dir(args, env_dir.as_deref());
                let _ = std::fs::create_dir_all(&out_dir);

                let safe_stem = sanitize_filename(&unit_stem);
                let obj_size = obj_bytes.len();
                let obj_path = out_dir.join(format!("{safe_stem}.{obj_ext}"));
                let json_path = out_dir.join(format!("{safe_stem}.gpucxx.json"));
                let obj_path_str = obj_path.to_string_lossy().into_owned();

                let manifest = OffloadManifest {
                    unit: &unit_stem,
                    compiler: &compiler_tag,
                    backend: &backend_label,
                    total_funcs,
                    offloaded_funcs: offloaded,
                    total_text_bytes: text_bytes,
                    obj_bytes: obj_size,
                    ll_parse_ms,
                    codegen_ms: cg_ms,
                    obj_path: &obj_path_str,
                    func_names: &offloaded_names,
                };
                let json_text = format_offload_manifest(&manifest);

                let obj_ok = std::fs::write(&obj_path, &obj_bytes).is_ok();
                let json_ok = std::fs::write(&json_path, json_text.as_bytes()).is_ok();

                if obj_ok && json_ok {
                    eprintln!(
                        "[gpucxx-wrapper] unit={unit_stem} compiler={compiler_tag} offloaded={offloaded}/{total_funcs} funcs ({text_bytes} B x86-64 on {backend_label}) -> {}",
                        obj_path.display()
                    );
                } else {
                    eprintln!(
                        "[gpucxx-wrapper] unit={unit_stem} compiler={compiler_tag} offloaded={offloaded}/{total_funcs} funcs ({text_bytes} B x86-64 on {backend_label}) [warn: failed to write offload artifacts in {}]",
                        out_dir.display()
                    );
                }

                record_unit_summary(&UnitSummaryRecord {
                    unit: &unit_stem,
                    compiler: &compiler_tag,
                    backend: &backend_label,
                    total_funcs,
                    offloaded_funcs: offloaded,
                    text_bytes,
                    obj_bytes: if obj_ok { obj_size } else { 0 },
                    ll_parse_ms,
                    codegen_ms: cg_ms,
                    obj_path: if obj_ok { &obj_path_str } else { "" },
                });
            } else {
                eprintln!(
                    "[gpucxx-wrapper] unit={unit_stem} compiler={compiler_tag} offloaded=0/{total_funcs} funcs (0 B x86-64 on {backend_label})"
                );
                record_unit_summary(&UnitSummaryRecord {
                    unit: &unit_stem,
                    compiler: &compiler_tag,
                    backend: &backend_label,
                    total_funcs,
                    offloaded_funcs: 0,
                    text_bytes: 0,
                    obj_bytes: 0,
                    ll_parse_ms,
                    codegen_ms: cg_ms,
                    obj_path: "",
                });
            }
        }
        Err(_) => {
            // Never fail the host CMake/Ninja/Make build on offload errors.
        }
    }
}

/// Execute `compiler` transparently with `args` (inheriting stdio and
/// propagating its exact exit code). When `compiler` succeeds and
/// `GPUCXX_LLVM_OFFLOAD=1` (or `GPUCXX_OFFLOAD=1`) is enabled for a real `-c`
/// compilation, runs sidecar LLVM IR offload to emit `.gpucxx.{obj,o}` and
/// `.gpucxx.json`.
pub fn run_wrapper(compiler: &str, args: &[String]) -> i32 {
    let status = match Command::new(compiler)
        .args(args)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
    {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[gpucxx-wrapper] ERROR: failed to spawn '{compiler}': {e}");
            return 1;
        }
    };

    let code = status.code().unwrap_or(1);
    if code != 0 {
        return code;
    }

    if llvm_offload_enabled() && should_offload_cxx(args) {
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            try_offload_llvm(compiler, args);
        }))
        .is_err()
            && wrapper_verbose_enabled()
        {
            eprintln!(
                "[gpucxx-wrapper] warning: sidecar LLVM offload panicked; ignored to preserve native build"
            );
        }
    }

    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_cxx_compilers_across_platforms() {
        // Plain names (Windows & Unix, mixed case)
        assert!(is_cxx_compiler("clang++"));
        assert!(is_cxx_compiler("clang++.exe"));
        assert!(is_cxx_compiler("CLANG++.EXE"));
        assert!(is_cxx_compiler("clang"));
        assert!(is_cxx_compiler("g++"));
        assert!(is_cxx_compiler("g++.exe"));
        assert!(is_cxx_compiler("gcc"));
        assert!(is_cxx_compiler("c++"));
        assert!(is_cxx_compiler("cc"));
        assert!(is_cxx_compiler("cl"));
        assert!(is_cxx_compiler("cl.exe"));
        assert!(is_cxx_compiler("CL.EXE"));
        assert!(is_cxx_compiler("clang-cl"));
        assert!(is_cxx_compiler("clang-cl.exe"));

        // Full Windows and Unix paths
        assert!(is_cxx_compiler(r"C:\Program Files\LLVM\bin\clang++.exe"));
        assert!(is_cxx_compiler(
            r"O:\BuildTools\VS2022\VC\Tools\Llvm\x64\bin\clang-cl.exe"
        ));
        assert!(is_cxx_compiler(r"C:\msys64\mingw64\bin\g++.exe"));
        assert!(is_cxx_compiler("/usr/bin/clang++-18"));
        assert!(is_cxx_compiler("/usr/bin/g++-14"));
        assert!(is_cxx_compiler("/usr/bin/gcc-13.2"));
        assert!(is_cxx_compiler("/usr/local/bin/clang-19"));

        // Cross-compiler target-triple prefixes
        assert!(is_cxx_compiler("x86_64-linux-gnu-g++"));
        assert!(is_cxx_compiler("/usr/bin/x86_64-linux-gnu-g++-14"));
        assert!(is_cxx_compiler("aarch64-linux-gnu-clang++-18"));
        assert!(is_cxx_compiler(r"C:\mingw\bin\x86_64-w64-mingw32-gcc.exe"));
        assert!(is_cxx_compiler("arm-none-eabi-c++"));

        // Non-compilers and gpucxx subcommands must be rejected
        assert!(!is_cxx_compiler(""));
        assert!(!is_cxx_compiler("compile"));
        assert!(!is_cxx_compiler("run"));
        assert!(!is_cxx_compiler("bench"));
        assert!(!is_cxx_compiler("corpus"));
        assert!(!is_cxx_compiler("doctor"));
        assert!(!is_cxx_compiler("daemon"));
        assert!(!is_cxx_compiler("ll-compile"));
        assert!(!is_cxx_compiler("cmake-stats"));
        assert!(!is_cxx_compiler("gpucxx.exe"));
        assert!(!is_cxx_compiler("cmake"));
        assert!(!is_cxx_compiler("ninja"));
        assert!(!is_cxx_compiler("clang-format"));
        assert!(!is_cxx_compiler("clang-tidy"));
        assert!(!is_cxx_compiler("gcc-ar"));
        assert!(!is_cxx_compiler("ccache"));
        assert!(!is_cxx_compiler("opencl"));
    }

    #[test]
    fn filters_cmake_probe_and_non_compile_invocations() {
        let s = |xs: &[&str]| xs.iter().map(|x| x.to_string()).collect::<Vec<_>>();

        // Info / preprocess / syntax / assembly / link-only invocations -> skip
        assert!(!should_offload_cxx(&s(&["--version"])));
        assert!(!should_offload_cxx(&s(&["-v"])));
        assert!(!should_offload_cxx(&s(&["-dumpmachine"])));
        assert!(!should_offload_cxx(&s(&["-E", "src/math.cpp"])));
        assert!(!should_offload_cxx(&s(&["-c", "-E", "src/math.cpp"])));
        assert!(!should_offload_cxx(&s(&["-S", "src/math.cpp"])));
        assert!(!should_offload_cxx(&s(&["-c", "-fsyntax-only", "src/math.cpp"])));
        assert!(!should_offload_cxx(&s(&["-c", "-emit-llvm", "src/math.cpp"])));
        assert!(!should_offload_cxx(&s(&["main.o", "math.o", "-o", "app.exe"])));
        assert!(!should_offload_cxx(&s(&["-c", "-o", "math.o"])));

        // CMake try_compile / compiler-ID / feature-test probes -> skip
        assert!(!should_offload_cxx(&s(&[
            "-c",
            "CMakeFiles/3.29.0/CompilerIdCXX/CMakeCXXCompilerId.cpp",
            "-o",
            "CMakeCXXCompilerId.o",
        ])));
        assert!(!should_offload_cxx(&s(&[
            "-c",
            r"build\CMakeFiles\CMakeScratch\TryCompile-abc\testCXXCompiler.cxx",
            "-o",
            "testCXXCompiler.cxx.obj",
        ])));
        assert!(!should_offload_cxx(&s(&[
            "-c",
            "build/CMakeFiles/CMakeTmp/CheckFunctionExists.c",
            "-o",
            "CheckFunctionExists.c.o",
        ])));
        assert!(!should_offload_cxx(&s(&["-c", "conftest.c", "-o", "conftest.o"])));

        // Real C/C++ compilations -> offload!
        assert!(should_offload_cxx(&s(&[
            "-O2",
            "-std=c++20",
            "-c",
            "src/math_kernel.cpp",
            "-o",
            "build/CMakeFiles/app.dir/src/math_kernel.cpp.o",
        ])));
        assert!(should_offload_cxx(&s(&[
            "/nologo",
            "/O2",
            "/c",
            "/Fobuild\\kernel.obj",
            r"src\kernel.cc",
        ])));
        assert!(should_offload_cxx(&s(&["-c", "src/dsp.c", "-o", "dsp.o"])));
    }

    #[test]
    fn rewrites_compile_args_to_emit_llvm_ir() {
        let s = |xs: &[&str]| xs.iter().map(|x| x.to_string()).collect::<Vec<_>>();

        // GCC / Clang style command with dependency flags
        let orig = s(&[
            "-O2",
            "-std=c++20",
            "-Iinclude",
            "-DFOO=1",
            "-MD",
            "-MT",
            "CMakeFiles/app.dir/src/math.cpp.o",
            "-MF",
            "CMakeFiles/app.dir/src/math.cpp.o.d",
            "-flto=thin",
            "-c",
            "src/math.cpp",
            "-o",
            "CMakeFiles/app.dir/src/math.cpp.o",
        ]);
        let ll_out = Path::new(r"C:\Temp\math.ll");
        let built = build_emit_llvm_args("clang++", &orig, ll_out);
        assert!(built.contains(&"-O2".to_string()));
        assert!(built.contains(&"-std=c++20".to_string()));
        assert!(built.contains(&"-Iinclude".to_string()));
        assert!(built.contains(&"-DFOO=1".to_string()));
        assert!(built.contains(&"src/math.cpp".to_string()));
        assert!(!built.contains(&"-c".to_string()));
        assert!(!built.contains(&"-MD".to_string()));
        assert!(!built.contains(&"-MT".to_string()));
        assert!(!built.contains(&"-MF".to_string()));
        assert!(!built.iter().any(|a| a.ends_with(".o")));
        assert!(!built.iter().any(|a| a.starts_with("-flto")));
        assert_eq!(built[built.len() - 4], "-S");
        assert_eq!(built[built.len() - 3], "-emit-llvm");
        assert_eq!(built[built.len() - 2], "-o");
        assert_eq!(built[built.len() - 1], r"C:\Temp\math.ll");

        // MSVC cl.exe command translation for sidecar clang++
        let msvc_orig = s(&[
            "/nologo",
            "/EHsc",
            "/W4",
            "/O2",
            "/std:c++20",
            "/Iinclude",
            "/DBUILD_GPU=1",
            "/showIncludes",
            "/c",
            r"/Fobuild\kernel.obj",
            r"src\kernel.cpp",
        ]);
        let msvc_ll = Path::new(r"C:\Temp\kernel.ll");
        let msvc_built = build_emit_llvm_args(r"C:\MSVC\bin\cl.exe", &msvc_orig, msvc_ll);
        assert!(msvc_built.contains(&"-O2".to_string()));
        assert!(msvc_built.contains(&"-std=c++20".to_string()));
        assert!(msvc_built.contains(&"-Iinclude".to_string()));
        assert!(msvc_built.contains(&"-DBUILD_GPU=1".to_string()));
        assert!(msvc_built.contains(&r"src\kernel.cpp".to_string()));
        assert!(!msvc_built.iter().any(|a| a.starts_with('/')));
        assert_eq!(msvc_built[msvc_built.len() - 4], "-S");
        assert_eq!(msvc_built[msvc_built.len() - 3], "-emit-llvm");
        assert_eq!(msvc_built[msvc_built.len() - 2], "-o");
        assert_eq!(msvc_built[msvc_built.len() - 1], r"C:\Temp\kernel.ll");
    }

    #[test]
    fn summarizes_ndjson_cmake_table_and_totals() {
        let line1 = format_summary_ndjson_line(&UnitSummaryRecord {
            unit: "math_kernel",
            compiler: "clang++.exe",
            backend: "GPU (RTX 4090)",
            total_funcs: 4,
            offloaded_funcs: 3,
            text_bytes: 256,
            obj_bytes: 512,
            ll_parse_ms: 0.420,
            codegen_ms: 0.180,
            obj_path: r"build\math_kernel.gpucxx.obj",
        });
        let line2 = format_summary_ndjson_line(&UnitSummaryRecord {
            unit: "dsp_filter",
            compiler: "g++.exe",
            backend: "GPU (RTX 4090)",
            total_funcs: 6,
            offloaded_funcs: 5,
            text_bytes: 640,
            obj_bytes: 1280,
            ll_parse_ms: 0.500,
            codegen_ms: 0.250,
            obj_path: r"build\dsp_filter.gpucxx.obj",
        });
        let line3 = format_summary_ndjson_line(&UnitSummaryRecord {
            unit: "io_glue",
            compiler: "clang++.exe",
            backend: "CPU",
            total_funcs: 2,
            offloaded_funcs: 0,
            text_bytes: 0,
            obj_bytes: 0,
            ll_parse_ms: 0.050,
            codegen_ms: 0.0,
            obj_path: "",
        });

        let ndjson = format!("{line1}\n\n{line2}\n{line3}\n");
        let parsed = parse_summary_ndjson(&ndjson).expect("parse_summary_ndjson");
        assert_eq!(parsed.total_units, 3);
        assert_eq!(parsed.offloaded_units, 2);
        assert_eq!(parsed.total_funcs, 12);
        assert_eq!(parsed.offloaded_funcs, 8);
        assert_eq!(parsed.total_text_bytes, 896);
        assert_eq!(parsed.total_obj_bytes, 1792);
        assert!((parsed.total_compile_ms - 1.400).abs() < 1e-6);
        assert_eq!(parsed.rows[0].obj_path, r"build\math_kernel.gpucxx.obj");

        let table = summarize_ndjson(&ndjson).expect("summarize_ndjson");
        assert!(table.contains("gpucxx cmake-stats summary (3 units, 2 offloaded)"));
        assert!(table.contains("Unit"));
        assert!(table.contains("Backend"));
        assert!(table.contains("Funcs (Off/Tot)"));
        assert!(table.contains(".text B"));
        assert!(table.contains(".obj B"));
        assert!(table.contains("Compile ms"));
        assert!(table.contains("math_kernel"));
        assert!(table.contains("3/4"));
        assert!(table.contains("dsp_filter"));
        assert!(table.contains("5/6"));
        assert!(table.contains("io_glue"));
        assert!(table.contains("0/2"));
        assert!(table.contains("TOTAL (3)"));
        assert!(table.contains("2 offloaded"));
        assert!(table.contains("8/12"));
        assert!(table.contains("896"));
        assert!(table.contains("1792"));
        assert!(table.contains("1.400"));

        // Empty and malformed inputs
        let empty = summarize_ndjson("  \n\t\n").expect("empty ndjson");
        assert!(empty.contains("0 units"));
        assert!(summarize_ndjson("not json").is_err());
        assert!(summarize_ndjson(r#"{"backend":"CPU","offloaded_funcs":0}"#).is_err());
    }

    #[test]
    fn e2e_links_and_executes_gpucxx_coff_obj_with_clangxx() {
        use gpucxx_frontend::Parser;
        use gpucxx_lexer::{dfa_monoid_scan_states, tokens_from_states};
        use gpucxx_preproc::preprocess_str;

        let work_dir = env::temp_dir().join(format!(
            "gpucxx_e2e_link_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&work_dir);
        std::fs::create_dir_all(&work_dir).expect("create e2e temp dir");

        // 1. Write a real C++ kernel file and compile it with gpucxx_frontend + gpucxx_codegen.
        let kernel_cpp = work_dir.join("kernel.cpp");
        let kernel_src = r#"#include <cstdint>

extern "C" int64_t gpu_fib(int64_t n) {
    int64_t a = 0;
    int64_t b = 1;
    for (int64_t i = 0; i < n; ++i) {
        int64_t t = a + b;
        a = b;
        b = t;
    }
    return a;
}
"#;
        std::fs::write(&kernel_cpp, kernel_src).expect("write kernel.cpp");

        let preprocessed = preprocess_str(kernel_src, Some(&kernel_cpp)).expect("preprocess");
        let bytes = preprocessed.as_bytes();
        let states = dfa_monoid_scan_states(bytes);
        let tokens = tokens_from_states(bytes, &states);
        let mut module = Parser::new(bytes, &tokens)
            .parse_module()
            .expect("parse kernel.cpp");
        assert!(
            module.func_names.iter().any(|n| n == "gpu_fib"),
            "gpu_fib missing from parsed module: {:?}",
            module.func_names
        );

        optimize_ir_module(&mut module);
        let abi = TargetAbi::host_default();
        let res = codegen_module_cpu(&module, abi).expect("codegen_module_cpu");
        let (obj_bytes, obj_ext) = match abi {
            TargetAbi::Win64 => (write_coff_x64(&res), "gpucxx.obj"),
            TargetAbi::SysV => (write_elf64_x86_64(&res), "gpucxx.o"),
        };
        let obj_path = work_dir.join(format!("kernel.{obj_ext}"));
        std::fs::write(&obj_path, &obj_bytes).expect("write kernel.gpucxx.obj");

        // 2. Write a separate C++ driver calling `extern "C" int64_t gpu_fib(int64_t)`.
        let main_cpp = work_dir.join("main.cpp");
        std::fs::write(
            &main_cpp,
            r#"#include <cstdint>
#include <cstdio>

extern "C" int64_t gpu_fib(int64_t n);

int main() {
    int64_t v = gpu_fib(20);
    if (v != 6765) {
        std::printf("FAIL got=%lld\n", static_cast<long long>(v));
        return 1;
    }
    std::printf("LINK_OK fib20=%lld\n", static_cast<long long>(v));
    return 0;
}
"#,
        )
        .expect("write main.cpp");

        // 3. Compile & link main.cpp + kernel.gpucxx.{obj,o} with clang++ (or g++ fallback).
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(clang) = discover_clangxx() {
            candidates.push(clang);
        }
        if let Some(gxx) = find_in_path("g++") {
            candidates.push(gxx);
        }
        #[cfg(windows)]
        {
            for p in [
                r"C:\msys64\mingw64\bin\g++.exe",
                r"C:\msys64\ucrt64\bin\g++.exe",
            ] {
                let pb = PathBuf::from(p);
                if pb.is_file() && !candidates.contains(&pb) {
                    candidates.push(pb);
                }
            }
        }
        if candidates.is_empty() {
            eprintln!("skipping e2e link test (neither clang++ nor g++ found)");
            let _ = std::fs::remove_dir_all(&work_dir);
            return;
        }

        let exe_path = work_dir.join(if cfg!(windows) { "main.exe" } else { "main" });
        let mut linked_ok = false;
        let mut errors = Vec::new();
        for compiler in &candidates {
            let link_out = Command::new(compiler)
                .arg("-std=c++17")
                .arg("-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH")
                .arg(&main_cpp)
                .arg(&obj_path)
                .arg("-o")
                .arg(&exe_path)
                .output()
                .expect("spawn C++ linker");
            if link_out.status.success() && exe_path.is_file() {
                linked_ok = true;
                break;
            }
            errors.push(format!(
                "{} failed: {}",
                compiler.display(),
                String::from_utf8_lossy(&link_out.stderr).trim()
            ));
        }
        assert!(
            linked_ok,
            "failed to link main.cpp with {}:\n{}",
            obj_path.display(),
            errors.join("\n")
        );

        // 4. Execute main.exe and verify `gpu_fib(20) == 6765` and `LINK_OK`.
        let run_out = Command::new(&exe_path)
            .output()
            .expect("execute linked main binary");
        let stdout = String::from_utf8_lossy(&run_out.stdout);
        let stderr = String::from_utf8_lossy(&run_out.stderr);
        assert!(
            run_out.status.success(),
            "linked executable failed (code={:?}):\nstdout: {stdout}\nstderr: {stderr}",
            run_out.status.code()
        );
        assert!(
            stdout.contains("LINK_OK") && stdout.contains("6765"),
            "expected stdout to contain LINK_OK and 6765, got: {stdout}"
        );

        let _ = std::fs::remove_dir_all(&work_dir);
    }

    #[test]
    fn e2e_links_and_runs_real_cpp20_stl_virtual_printf_and_globals() {
        let Some(clangxx) = discover_clangxx() else {
            eprintln!(
                "skipping e2e_links_and_runs_real_cpp20_stl_virtual_printf_and_globals (clang++ not found)"
            );
            return;
        };

        let work_dir = env::temp_dir().join(format!(
            "gpucxx_e2e_real_cpp20_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&work_dir);
        std::fs::create_dir_all(&work_dir).expect("create e2e real_cpp20 temp dir");

        // 1. Write a real multi-feature C++20 module exercising:
        //    - C++20 STL (`<array>`),
        //    - virtual dispatch (`Base::compute(int64_t)` overridden by `Derived`),
        //    - external C++ helper (`host_format_tag`) with a `.rdata`/`.rodata` string literal,
        //    - static `const int64_t LUT[8]` lookup table,
        //    - function pointer callback (`int64_t (*cb)(int64_t)`).
        let real_module_cpp = work_dir.join("real_module.cpp");
        let real_module_src = r#"#include <array>
#include <cstdint>

struct Base {
    virtual int64_t compute(int64_t x) const = 0;
};

struct Derived final : Base {
    int64_t factor;
    explicit Derived(int64_t f) : factor(f) {}
    int64_t compute(int64_t x) const override {
        return x * factor + 7;
    }
};

static const int64_t LUT[8] = {3, 11, 29, 7, 41, 13, 53, 19};

extern "C" int64_t host_format_tag(const char* tag, int64_t val);

extern "C" int64_t run_real_cpp20(
    const Base* obj,
    int64_t lut_idx,
    int64_t (*cb)(int64_t),
    int64_t x
) {
    int64_t v = obj->compute(x);
    int64_t lut_v = LUT[lut_idx & 7];
    int64_t cb_v = cb(x);
    std::array<int64_t, 3> parts = {v, lut_v, cb_v};
    int64_t total = 0;
    for (int64_t p : parts) {
        total += p;
    }
    int64_t tagged = host_format_tag("gpucxx-real-cpp", total);
    return tagged + 1;
}
"#;
        std::fs::write(&real_module_cpp, real_module_src).expect("write real_module.cpp");

        // 2. Emit textual LLVM IR via `clang++ -std=c++20 -O2 -S -emit-llvm`.
        let real_module_ll = work_dir.join("real_module.ll");
        let emit_out = Command::new(&clangxx)
            .args([
                "-std=c++20",
                "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH",
                "-O2",
                "-S",
                "-emit-llvm",
            ])
            .arg(&real_module_cpp)
            .arg("-o")
            .arg(&real_module_ll)
            .output()
            .expect("spawn clang++ -S -emit-llvm");
        assert!(
            emit_out.status.success(),
            "clang++ -std=c++20 -O2 -S -emit-llvm failed:\n{}",
            String::from_utf8_lossy(&emit_out.stderr)
        );

        let ll_text =
            std::fs::read_to_string(&real_module_ll).expect("read emitted real_module.ll");

        // 3. Lower LLVM IR -> gpucxx IrModule -> x86-64 machine code -> native COFF/ELF object.
        let (mut module, report) =
            gpucxx_llvm::parse_llvm_ir_with_report(&ll_text).expect("parse_llvm_ir_with_report");
        assert!(
            module.func_names.iter().any(|n| n == "run_real_cpp20"),
            "run_real_cpp20 missing from lowered module (imported={}/{}, skipped={:?})",
            report.imported_fns,
            report.total_fns,
            report.skip_reasons
        );
        assert!(
            !module.extern_symbols.is_empty(),
            "expected non-empty extern_symbols for host_format_tag / string / LUT"
        );
        assert!(
            !module.data_symbols.is_empty(),
            "expected non-empty data_symbols for string literal and LUT"
        );

        optimize_ir_module(&mut module);
        let abi = TargetAbi::host_default();
        let codegen = codegen_module_cpu(&module, abi).expect("codegen_module_cpu");
        assert!(
            !codegen.relocs.is_empty(),
            "expected non-empty relocs for real C++20 module"
        );

        let (obj_bytes, obj_ext) = match abi {
            TargetAbi::Win64 => (write_coff_x64(&codegen), "gpucxx.obj"),
            TargetAbi::SysV => (write_elf64_x86_64(&codegen), "gpucxx.o"),
        };
        let obj_path = work_dir.join(format!("real_module.{obj_ext}"));
        std::fs::write(&obj_path, &obj_bytes).expect("write real_module.gpucxx.{obj,o}");

        // 4. Write native C++20 driver defining `Derived`, `host_format_tag` (using `std::printf`),
        //    and the callback, then link against `real_module.gpucxx.{obj,o}`.
        let driver_cpp = work_dir.join("driver.cpp");
        let driver_src = r#"#include <cstdint>
#include <cstdio>

struct Base {
    virtual int64_t compute(int64_t x) const = 0;
};

struct Derived final : Base {
    int64_t factor;
    explicit Derived(int64_t f) : factor(f) {}
    int64_t compute(int64_t x) const override {
        return x * factor + 7;
    }
};

extern "C" int64_t host_format_tag(const char* tag, int64_t val) {
    std::printf("TAG=%s VAL=%lld\n", tag, static_cast<long long>(val));
    return val * 2;
}

static int64_t callback_square_plus_one(int64_t x) {
    return x * x + 1;
}

extern "C" int64_t run_real_cpp20(
    const Base* obj,
    int64_t lut_idx,
    int64_t (*cb)(int64_t),
    int64_t x
);

int main() {
    Derived d(5);
    // x = 6:
    //   d.compute(6) = 6 * 5 + 7 = 37
    //   LUT[4] = 41
    //   cb(6) = 6 * 6 + 1 = 37
    //   total = 37 + 41 + 37 = 115
    //   host_format_tag("gpucxx-real-cpp", 115) -> 230
    //   run_real_cpp20 -> 231
    int64_t res = run_real_cpp20(&d, 4, &callback_square_plus_one, 6);
    if (res != 231) {
        std::printf("FAIL res=%lld\n", static_cast<long long>(res));
        return 1;
    }
    std::printf("REAL_CPP20_OK res=%lld\n", static_cast<long long>(res));
    return 0;
}
"#;
        std::fs::write(&driver_cpp, driver_src).expect("write driver.cpp");

        let exe_path = work_dir.join(if cfg!(windows) {
            "real_cpp20_app.exe"
        } else {
            "real_cpp20_app"
        });
        let link_out = Command::new(&clangxx)
            .arg("-std=c++20")
            .arg("-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH")
            .arg(&driver_cpp)
            .arg(&obj_path)
            .arg("-o")
            .arg(&exe_path)
            .output()
            .expect("spawn clang++ linker");
        assert!(
            link_out.status.success() && exe_path.is_file(),
            "failed to link driver.cpp + {}:\n{}",
            obj_path.display(),
            String::from_utf8_lossy(&link_out.stderr)
        );

        // 5. Run the linked native binary and verify exact output.
        let run_out = Command::new(&exe_path)
            .output()
            .expect("execute linked real_cpp20_app");
        let stdout = String::from_utf8_lossy(&run_out.stdout);
        let stderr = String::from_utf8_lossy(&run_out.stderr);
        assert!(
            run_out.status.success(),
            "real_cpp20_app failed (code={:?}):\nstdout: {stdout}\nstderr: {stderr}",
            run_out.status.code()
        );
        assert!(
            stdout.contains("TAG=gpucxx-real-cpp VAL=115"),
            "expected TAG=gpucxx-real-cpp VAL=115 in stdout, got:\n{stdout}"
        );
        assert!(
            stdout.contains("REAL_CPP20_OK res=231"),
            "expected REAL_CPP20_OK res=231 in stdout, got:\n{stdout}"
        );

        let _ = std::fs::remove_dir_all(&work_dir);
    }

    #[test]
    fn e2e_standalone_cpp20_atomic_global_cmath_and_cstdio_comdat_link() {
        use gpucxx_ir::SymbolLinkage;

        let Some(clangxx) = discover_clangxx() else {
            eprintln!(
                "skipping e2e_standalone_cpp20_atomic_global_cmath_and_cstdio_comdat_link (clang++ not found)"
            );
            return;
        };

        let work_dir = env::temp_dir().join(format!(
            "gpucxx_e2e_standalone_comdat_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&work_dir);
        std::fs::create_dir_all(&work_dir).expect("create standalone comdat temp dir");

        // Single standalone C++20 TU containing `int main()`, `#include <atomic>`, `<cmath>`, `<cstdio>`,
        // mutable `static std::atomic<int64_t> g_accum{100};`, `fetch_add`, `compare_exchange_weak`,
        // `std::sqrt`, and `std::printf` (exercising MSVC UCRT `__local_stdio_printf_options` +
        // `_OptionsStorage` COMDAT deduplication against `libcmt.lib` / `legacy_stdio_definitions.lib`
        // AND writable `.data` atomic RMW/CAS!).
        let standalone_cpp = work_dir.join("standalone.cpp");
        let standalone_src = r#"#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>

static std::atomic<int64_t> g_accum{100};

template <typename T>
#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
inline T bump_inline(T x, T y) {
    return x + y;
}

int main() {
    int64_t prev = g_accum.fetch_add(bump_inline<int64_t>(20, 5), std::memory_order_seq_cst);
    int64_t expected = 125;
    while (!g_accum.compare_exchange_weak(
        expected, 144, std::memory_order_acq_rel, std::memory_order_acquire))
    {
    }
    int64_t final_val = g_accum.load(std::memory_order_seq_cst);
    int64_t root = static_cast<int64_t>(std::sqrt(static_cast<double>(final_val)));
    std::printf(
        "STANDALONE_OK prev=%lld final=%lld sqrt=%lld\n",
        static_cast<long long>(prev),
        static_cast<long long>(final_val),
        static_cast<long long>(root));
    return (prev == 100 && final_val == 144 && root == 12) ? 0 : 1;
}
"#;
        std::fs::write(&standalone_cpp, standalone_src).expect("write standalone.cpp");

        let standalone_ll = work_dir.join("standalone.ll");
        let emit_out = Command::new(&clangxx)
            .args([
                "-std=c++20",
                "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH",
                "-O2",
                "-S",
                "-emit-llvm",
            ])
            .arg(&standalone_cpp)
            .arg("-o")
            .arg(&standalone_ll)
            .output()
            .expect("spawn clang++ -S -emit-llvm for standalone.cpp");
        assert!(
            emit_out.status.success(),
            "clang++ -O2 -S -emit-llvm failed:\n{}",
            String::from_utf8_lossy(&emit_out.stderr)
        );

        let ll_text =
            std::fs::read_to_string(&standalone_ll).expect("read standalone.ll");
        let (mut module, report) =
            gpucxx_llvm::parse_llvm_ir_with_report(&ll_text).expect("parse standalone.ll");

        assert!(
            module.func_names.iter().any(|n| n == "main"),
            "main missing from lowered standalone module (imported={}/{}, skips={:?})",
            report.imported_fns,
            report.total_fns,
            report.skip_reasons
        );
        // Verify mutable global `g_accum` was lowered as a writable `DataSymbol` initialized to 100!
        assert!(
            module.data_symbols.iter().any(|d| {
                d.name.contains("g_accum")
                    && d.writable
                    && d.bytes == 100i64.to_le_bytes()
            }),
            "expected writable g_accum=100 DataSymbol in {:?}",
            module.data_symbols
        );
        // On Windows MSVC target, `__local_stdio_printf_options` and `std::atomic` methods are WeakOdr COMDATs!
        assert!(
            module.func_linkages.contains(&SymbolLinkage::WeakOdr),
            "expected WeakOdr COMDAT functions in standalone C++20 TU: names={:?}, linkages={:?}",
            module.func_names,
            module.func_linkages
        );

        optimize_ir_module(&mut module);
        let abi = TargetAbi::host_default();
        let (codegen, _backend_label, _cg_ms) =
            codegen_ir_module(&module, "auto", abi).expect("codegen standalone C++20 TU");

        let (obj_bytes, obj_ext) = match abi {
            TargetAbi::Win64 => (write_coff_x64(&codegen), "obj"),
            TargetAbi::SysV => (write_elf64_x86_64(&codegen), "o"),
        };
        let obj_path = work_dir.join(format!("standalone.{obj_ext}"));
        std::fs::write(&obj_path, &obj_bytes).expect("write standalone object");

        // Link ONLY the gpucxx-generated object file directly with `clang++` (no host .cpp files!)
        let exe_path = work_dir.join(if cfg!(windows) {
            "standalone_app.exe"
        } else {
            "standalone_app"
        });
        let link_out = Command::new(&clangxx)
            .arg(&obj_path)
            .arg("-o")
            .arg(&exe_path)
            .output()
            .expect("link standalone gpucxx object with clang++");
        assert!(
            link_out.status.success() && exe_path.is_file(),
            "clang++ link of standalone gpucxx object failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&link_out.stdout),
            String::from_utf8_lossy(&link_out.stderr)
        );

        // Execute the linked standalone executable and verify exact output and exit code 0!
        let run_out = Command::new(&exe_path)
            .output()
            .expect("run standalone_app");
        let stdout = String::from_utf8_lossy(&run_out.stdout);
        let stderr = String::from_utf8_lossy(&run_out.stderr);
        assert!(
            run_out.status.success(),
            "standalone_app exited non-zero ({:?}):\nstdout: {stdout}\nstderr: {stderr}",
            run_out.status.code()
        );
        let norm = stdout.replace("\r\n", "\n");
        assert_eq!(norm, "STANDALONE_OK prev=100 final=144 sqrt=12\n");

        let _ = std::fs::remove_dir_all(&work_dir);
    }
}
