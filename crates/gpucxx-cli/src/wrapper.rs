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

use std::collections::HashSet;
use std::env;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, UNIX_EPOCH};

use gpucxx_codegen::{
    codegen_module_cpu, optimize_ir_module, write_coff_x64, write_elf32_arm_thumb2,
    write_elf64_x86_64,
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

/// Returns `true` if `compiler` or `args` target embedded ARM Cortex-M Thumb-2
/// (e.g., `arm-none-eabi-gcc`, `-mthumb`, `-mcpu=cortex-m4`, `--target=thumbv7em-none-eabihf`).
pub fn is_arm_thumb2_compiler_or_args(compiler: &str, args: &[String]) -> bool {
    if compiler.to_ascii_lowercase().contains("arm-none-eabi") {
        return true;
    }
    let mut i = 0;
    while i < args.len() {
        let lower = args[i].to_ascii_lowercase();
        if lower == "-mthumb"
            || lower.starts_with("-mcpu=cortex-m")
            || lower.starts_with("--target=thumbv7em")
            || lower.starts_with("-target=thumbv7em")
        {
            return true;
        }
        if (lower == "-target" || lower == "--target") && i + 1 < args.len() {
            let next = args[i + 1].to_ascii_lowercase();
            if next.starts_with("thumbv7em") {
                return true;
            }
            i += 2;
            continue;
        }
        i += 1;
    }
    false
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

/// Returns `true` if `GPUCXX_DIRECT_REPLACE=1` (or `true`/`yes`) is set.
pub fn direct_replace_enabled() -> bool {
    env_flag_enabled("GPUCXX_DIRECT_REPLACE")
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

/// Check CLI-level safety guards for `GPUCXX_DIRECT_REPLACE=1`.
///
/// Rejects debug info (`-g*`, `/Zi`, `/Z7`, `/ZI`, `/DEBUG`), LTO (`-flto*`, `/GL`),
/// sanitizers (`-fsanitize=*`), coverage/profiling (`-fprofile-*`, `-fcoverage-*`,
/// `--coverage`, `-pg`), `/showIncludes`, and non-compile invocations.
/// Depfile flags (`-MD`, `-MMD`, `-MP`, `-MF`, `-MT`, `-MQ`) are permitted and
/// forwarded to `clang++ -S -emit-llvm -o -` so Ninja still receives `.d` files.
pub fn direct_replace_cli_eligible(args: &[String]) -> bool {
    if !should_offload_cxx(args) {
        return false;
    }
    let Some(obj) = extract_output_obj(args) else {
        return false;
    };
    if obj == Path::new("-") {
        return false;
    }

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if flag_takes_separate_value(a) {
            i += 2;
            continue;
        }
        let lower = a.to_ascii_lowercase();

        // Reject debug info flags.
        if matches!(
            a,
            "-g" | "-g1"
                | "-g2"
                | "-g3"
                | "-gcodeview"
                | "-gsplit-dwarf"
                | "-gline-tables-only"
        ) || a.starts_with("-gdwarf")
            || a.starts_with("-ggdb")
            || matches!(lower.as_str(), "/zi" | "/z7" | "/debug")
            || lower.starts_with("/debug:")
        {
            return false;
        }

        // Reject LTO flags.
        if a == "-flto" || a.starts_with("-flto=") || lower == "/gl" {
            return false;
        }

        // Reject sanitizers, profiling, and coverage flags.
        if a.starts_with("-fsanitize=")
            || a.starts_with("-fprofile-")
            || a.starts_with("-fcoverage-")
            || a == "--coverage"
            || a == "-pg"
        {
            return false;
        }

        // Reject MSVC /showIncludes (requires stdout include stream) and preprocess-only -MG.
        if lower == "/showincludes" || a == "-MG" {
            return false;
        }

        i += 1;
    }

    true
}

/// Extract the names of all non-external global variable definitions (`@name = ... global|constant ...`)
/// from textual LLVM IR.
fn extract_defined_ll_globals(ll_text: &str) -> HashSet<String> {
    let mut defined = HashSet::new();
    for raw_line in ll_text.lines() {
        let line = raw_line.trim_start();
        if !line.starts_with('@') {
            continue;
        }
        let rest = &line[1..];
        let (name, after_name) = if let Some(quoted) = rest.strip_prefix('"') {
            let Some(end_q) = quoted.find('"') else {
                continue;
            };
            (&quoted[..end_q], &quoted[end_q + 1..])
        } else {
            let end = rest
                .find(|c: char| {
                    !(c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '$' | '-'))
                })
                .unwrap_or(rest.len());
            if end == 0 {
                continue;
            }
            (&rest[..end], &rest[end..])
        };

        if name.starts_with("llvm.") {
            continue;
        }
        let after_eq = match after_name.trim_start().strip_prefix('=') {
            Some(s) => s,
            None => continue,
        };

        // Scan linkage/attribute keywords up to `global` or `constant`.
        let mut is_external_or_special = false;
        let mut is_global_def = false;
        for tok in after_eq.split_whitespace() {
            let word = tok.split('(').next().unwrap_or(tok);
            match word {
                "global" | "constant" => {
                    is_global_def = true;
                    break;
                }
                "external"
                | "extern_weak"
                | "available_externally"
                | "dllimport"
                | "appending"
                | "alias"
                | "ifunc"
                | "thread_local" => {
                    is_external_or_special = true;
                    break;
                }
                "private"
                | "internal"
                | "linkonce"
                | "linkonce_odr"
                | "weak"
                | "weak_odr"
                | "common"
                | "unnamed_addr"
                | "local_unnamed_addr"
                | "dso_local"
                | "dso_preemptable"
                | "default"
                | "hidden"
                | "protected"
                | "dllexport"
                | "externally_initialized"
                | "comdat"
                | "addrspace" => {}
                _ => break,
            }
        }

        if is_global_def && !is_external_or_special {
            defined.insert(name.to_string());
        }
    }
    defined
}

/// Check IR-level safety guards for `GPUCXX_DIRECT_REPLACE=1`.
///
/// Ensures 100% of defined functions were lowered cleanly, no C++ EH/SEH,
/// no global constructors/destructors, no LLVM aliases/weak symbols/vtables,
/// no thread-local storage, and no dropped initialized globals.
pub fn direct_replace_ir_eligible(
    ll_text: &str,
    module: &IrModule,
    report: &gpucxx_llvm::LlvmImportReport,
) -> bool {
    if report.total_fns == 0
        || report.imported_fns != report.total_fns
        || report.skipped_fns != 0
        || module.funcs.is_empty()
    {
        return false;
    }

    // No C++ exception handling / Windows SEH.
    if ll_text.contains("landingpad ")
        || ll_text.contains("catchpad ")
        || ll_text.contains("cleanuppad ")
        || ll_text.contains("personality ")
    {
        return false;
    }

    // No global constructors/destructors.
    if ll_text.contains("@llvm.global_ctors") || ll_text.contains("@llvm.global_dtors") {
        return false;
    }

    // No LLVM aliases, weak global definitions, MSVC/Itanium vtables, or MSVC RVA ImageBase.
    if ll_text.contains(" = alias ")
        || ll_text.contains(" = weak ")
        || ll_text.contains("??_7")
        || ll_text.contains("@_ZTV")
        || ll_text.contains("@__ImageBase")
    {
        return false;
    }

    // No thread-local variables.
    if ll_text.contains("thread_local") {
        return false;
    }

    // Every non-external global defined in the module that is referenced in
    // `module.extern_symbols` or transitively via `DataSymbol::relocs` must be
    // present in `module.data_symbols`. C function-pointer tables / globals whose
    // `DataReloc`s were cleanly lowered into `module.data_symbols` pass cleanly.
    let defined_globals = extract_defined_ll_globals(ll_text);
    for sym in &module.extern_symbols {
        if defined_globals.contains(sym)
            && !module.data_symbols.iter().any(|d| d.name == *sym)
        {
            return false;
        }
    }
    for ds in &module.data_symbols {
        for reloc in &ds.relocs {
            if defined_globals.contains(&reloc.symbol)
                && !module.data_symbols.iter().any(|d| d.name == reloc.symbol)
            {
                return false;
            }
        }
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
/// - Appends `-S -emit-llvm -o <ll_out>` (pass `Path::new("-")` for stdout RAM pipe).
pub fn build_emit_llvm_args(compiler: &str, args: &[String], ll_out: &Path) -> Vec<String> {
    build_emit_llvm_args_inner(compiler, args, ll_out, false)
}

fn build_emit_llvm_args_inner(
    compiler: &str,
    args: &[String],
    ll_out: &Path,
    preserve_depfiles: bool,
) -> Vec<String> {
    let msvc = is_msvc_style_compiler(compiler);
    let arm_thumb2 = is_arm_thumb2_compiler_or_args(compiler, args);
    let mut has_target_flag = false;
    let mut out = Vec::with_capacity(args.len() + 6);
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

        // Strip dependency-generation flags in sidecar mode so sidecar emission never
        // clobbers `.d` files; preserve them in direct-replace mode so Ninja gets its `.d`.
        if !preserve_depfiles {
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
        } else if a == "/showIncludes" {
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

        if arm_thumb2 {
            if a == "-target" || a == "--target" || a.starts_with("--target=") || a.starts_with("-target=") {
                has_target_flag = true;
            }
            // Strip GCC-only ARM flags & -Werror that clang rejects or warns on when emitting LLVM IR.
            if matches!(
                a,
                "-fsingle-precision-constant"
                    | "-fconserve-stack"
                    | "-fno-caller-saves"
                    | "-fipa-pta"
                    | "-fprefetch-loop-arrays"
                    | "-fno-tree-loop-distribute-patterns"
                    | "-fno-printf-return-value"
                    | "-mthumb-interwork"
                    | "-mfix-cortex-m3-ldrd"
                    | "-fuse-linker-plugin"
                    | "-Werror"
            ) || a.starts_with("-specs=")
                || a.starts_with("--specs=")
                || a.starts_with("-Werror=")
                || a.starts_with("-Wunsafe-loop-optimizations")
                || a.starts_with("-Wlogical-op")
                || a.starts_with("-Wduplicated-")
                || a.starts_with("-Wformat-overflow")
                || a.starts_with("-Wformat-truncation")
                || a.starts_with("-Wstringop-")
                || a.starts_with("-falign-")
            {
                i += 1;
                continue;
            }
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

    if arm_thumb2 {
        if !has_target_flag {
            out.push("--target=thumbv7em-none-eabihf".to_string());
        }
        out.push("-Wno-unknown-warning-option".to_string());
        out.push("-Wno-error".to_string());
        // Auto-discover newlib & GCC internal headers adjacent to `arm-none-eabi-gcc`.
        let comp_path = Path::new(compiler);
        let resolved_comp = if comp_path.is_file() {
            Some(comp_path.to_path_buf())
        } else {
            find_in_path(compiler)
        };
        if let Some(bin_dir) = resolved_comp.as_deref().and_then(|p| p.parent()) {
            if let Some(sdk_root) = bin_dir.parent() {
                let newlib_inc = sdk_root.join("arm-none-eabi").join("include");
                if newlib_inc.is_dir() {
                    out.push("-isystem".to_string());
                    out.push(newlib_inc.to_string_lossy().into_owned());
                }
                let gcc_lib = sdk_root.join("lib").join("gcc").join("arm-none-eabi");
                if let Ok(entries) = std::fs::read_dir(&gcc_lib) {
                    for ent in entries.flatten() {
                        let inc = ent.path().join("include");
                        if inc.is_dir() {
                            out.push("-isystem".to_string());
                            out.push(inc.to_string_lossy().into_owned());
                            break;
                        }
                    }
                }
            }
        }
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

/// Discover `clang` (for `.c` sources) or `clang++` (for C++ sources) for sidecar IR emission.
fn discover_clang_for_source(args: &[String]) -> Option<PathBuf> {
    let clangxx = discover_clangxx()?;
    let is_c_src = extract_source_file(args)
        .and_then(|s| Path::new(&s).extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("c")))
        .unwrap_or(false);
    if is_c_src {
        if let Some(parent) = clangxx.parent() {
            #[cfg(windows)]
            let c_bin = parent.join("clang.exe");
            #[cfg(not(windows))]
            let c_bin = parent.join("clang");
            if c_bin.is_file() {
                return Some(c_bin);
            }
        }
    }
    Some(clangxx)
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
        match discover_clang_for_source(args) {
            Some(p) => p,
            None => {
                if wrapper_verbose_enabled() {
                    eprintln!(
                        "[gpucxx-wrapper] unit={unit_stem} skipped: `clang`/`clang++` not found for sidecar `-S -emit-llvm`"
                    );
                }
                return;
            }
        }
    };

    // In-memory RAM pipe: emit textual LLVM IR directly to stdout (`-o -`),
    // eliminating disk write/read/delete of temporary `gpucxx_wrap_*.ll` files.
    let ll_args = build_emit_llvm_args(compiler, args, Path::new("-"));
    let output = match Command::new(&emit_compiler)
        .args(&ll_args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
    {
        Ok(o) => o,
        Err(_) => return,
    };

    if !output.status.success() || output.stdout.is_empty() {
        return;
    }

    let ll_text = String::from_utf8_lossy(&output.stdout);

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

    let is_arm_thumb2 = is_arm_thumb2_compiler_or_args(compiler, args);
    let abi = if is_arm_thumb2 {
        TargetAbi::ArmThumb2M
    } else {
        TargetAbi::host_default()
    };
    let emit_elf = matches!(abi, TargetAbi::SysV | TargetAbi::ArmThumb2M);
    let obj_ext = if emit_elf { "gpucxx.o" } else { "gpucxx.obj" };
    let isa_tag = if is_arm_thumb2 { "Thumb-2" } else { "x86-64" };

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
            let obj_bytes = match abi {
                TargetAbi::Win64 => write_coff_x64(&res),
                TargetAbi::SysV => write_elf64_x86_64(&res),
                TargetAbi::ArmThumb2M => write_elf32_arm_thumb2(&res),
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
                        "[gpucxx-wrapper] unit={unit_stem} compiler={compiler_tag} offloaded={offloaded}/{total_funcs} funcs ({text_bytes} B {isa_tag} on {backend_label}) -> {}",
                        obj_path.display()
                    );
                } else {
                    eprintln!(
                        "[gpucxx-wrapper] unit={unit_stem} compiler={compiler_tag} offloaded={offloaded}/{total_funcs} funcs ({text_bytes} B {isa_tag} on {backend_label}) [warn: failed to write offload artifacts in {}]",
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

/// Build minimal codegen-only flags for single-pass `clang -x ir -c - -o <target_obj>`.
///
/// Preserves target, optimization, code-model, PIC/PIE, section, visibility, math,
/// `-m*`, and `-Xclang <arg>` flags while stripping preprocessor (`-I`, `-isystem`,
/// `-D`, `-U`), language-standard (`-std=*`), warning (`-W*`), depfile (`-MD`/`-MF`/etc.),
/// `-c`, `-o`, and source-path arguments.
pub fn build_ir_fallback_args(args: &[String], target_obj: &Path) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len() + 6);
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();

        // Preserve two-token codegen flags.
        if matches!(a, "-target" | "--target" | "-Xclang" | "-mllvm") && i + 1 < args.len() {
            out.push(args[i].clone());
            out.push(args[i + 1].clone());
            i += 2;
            continue;
        }

        // Skip all other flags that consume a separate following value
        // (e.g. -o, -I, -isystem, -D, -U, -MF, -MT, -MQ, -x, -include, etc.).
        if flag_takes_separate_value(a) {
            i += 2;
            continue;
        }

        // Preserve single-token codegen flags.
        if a.starts_with("-O")
            || a.starts_with("-m")
            || a.starts_with("-target=")
            || a.starts_with("--target=")
            || matches!(
                a,
                "-fPIC"
                    | "-fpic"
                    | "-fPIE"
                    | "-fpie"
                    | "-fno-pic"
                    | "-fno-pie"
                    | "-fno-exceptions"
                    | "-fexceptions"
                    | "-fno-rtti"
                    | "-frtti"
                    | "-ffunction-sections"
                    | "-fdata-sections"
                    | "-ffast-math"
                    | "-fno-fast-math"
                    | "-fomit-frame-pointer"
                    | "-fno-omit-frame-pointer"
                    | "-fstrict-aliasing"
                    | "-fno-strict-aliasing"
                    | "-fwrapv"
            )
            || a.starts_with("-fvisibility")
            || a.starts_with("-fms-runtime-lib=")
        {
            out.push(args[i].clone());
        }

        i += 1;
    }

    out.push("-x".to_string());
    out.push("ir".to_string());
    out.push("-c".to_string());
    out.push("-".to_string());
    out.push("-o".to_string());
    out.push(target_obj.to_string_lossy().into_owned());
    out
}

/// Universal single-pass IR fallback: compiles already-emitted textual LLVM IR
/// directly via `clang -x ir -c - -o <target_obj>` over stdin pipe without
/// re-parsing C/C++ headers or templates.
///
/// Returns `Some(0)` if `clang -x ir` succeeded and produced `target_obj`, or
/// `None` on any error so `run_wrapper` can fall back cleanly to the native compiler.
pub fn compile_ir_fallback_with_clang(
    compiler: &str,
    args: &[String],
    ll_text: &str,
    target_obj: &Path,
) -> Option<i32> {
    if let Some(parent) = target_obj.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }

    let ir_args = build_ir_fallback_args(args, target_obj);
    let t0 = Instant::now();
    let mut child = Command::new(compiler)
        .args(&ir_args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    let write_ok = if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(ll_text.as_bytes()).is_ok()
    } else {
        false
    };

    let status = child.wait().ok()?;
    if !write_ok || !status.success() || !target_obj.is_file() {
        return None;
    }

    let cg_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let obj_bytes = std::fs::metadata(target_obj)
        .map(|m| m.len() as usize)
        .unwrap_or(0);
    let unit_stem = extract_unit_stem(args);
    let compiler_tag = compiler
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(compiler)
        .to_string();
    let obj_path_str = target_obj.to_string_lossy().into_owned();

    record_unit_summary(&UnitSummaryRecord {
        unit: &unit_stem,
        compiler: &compiler_tag,
        backend: "clang-ir-fallback",
        total_funcs: 0,
        offloaded_funcs: 0,
        text_bytes: 0,
        obj_bytes,
        ll_parse_ms: 0.0,
        codegen_ms: cg_ms,
        obj_path: &obj_path_str,
    });

    Some(0)
}

// ============================================================================
// Universal Persistent Disk Content-Addressed Object Cache
// (`GPUCXX_CACHE=1|auto` / `GPUCXX_CACHE_DIR=<dir>`)
// ============================================================================

const FNV1A_128_OFFSET: u128 = 0x6c62272e07bb014262b821756295c58d;
const FNV1A_128_PRIME: u128 = 0x0000000001000000000000000000013b;
static CACHE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[inline]
fn fnv1a_128_update(mut hash: u128, bytes: &[u8]) -> u128 {
    for &b in bytes {
        hash ^= b as u128;
        hash = hash.wrapping_mul(FNV1A_128_PRIME);
    }
    hash
}

fn cache_explicitly_disabled() -> bool {
    if let Ok(val) = env::var("GPUCXX_CACHE") {
        let v = val.trim();
        return v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("no");
    }
    false
}

/// Resolve the active daemon address for RAM-first object caching when
/// `GPUCXX_DAEMON` is active and caching is not explicitly disabled (`GPUCXX_CACHE != "0"`).
/// When `GPUCXX_DAEMON=auto`, automatically ensures a background daemon is running.
fn active_daemon_cache_addr() -> Option<String> {
    if cache_explicitly_disabled() {
        return None;
    }
    let raw = env::var("GPUCXX_DAEMON").ok()?;
    let addr = crate::daemon::resolve_daemon_addr(Some(&raw))?;
    if raw.trim().eq_ignore_ascii_case("auto") {
        let _ = crate::daemon::ensure_daemon_running(&addr);
    }
    Some(addr)
}

/// Resolve the persistent disk cache directory from `GPUCXX_CACHE` / `GPUCXX_CACHE_DIR`.
///
/// Enabled when:
/// - `GPUCXX_CACHE_DIR` is set and non-empty (unless `GPUCXX_CACHE` is explicitly `0`/`false`/`no`), OR
/// - `GPUCXX_CACHE` is `1`, `true`, `yes`, or `auto` (defaulting to `<temp_dir>/gpucxx_cache`).
pub fn cache_dir_from_env() -> Option<PathBuf> {
    if cache_explicitly_disabled() {
        return None;
    }
    if let Ok(dir) = env::var("GPUCXX_CACHE_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    if let Ok(val) = env::var("GPUCXX_CACHE") {
        let v = val.trim();
        if v == "1"
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("yes")
            || v.eq_ignore_ascii_case("auto")
        {
            return Some(env::temp_dir().join("gpucxx_cache"));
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

fn count_source_files(args: &[String]) -> usize {
    let mut count = 0usize;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if flag_takes_separate_value(a) {
            i += 2;
            continue;
        }
        if let Some(rest) = a.strip_prefix("/Tp").or_else(|| a.strip_prefix("/Tc")) {
            if is_cxx_source_arg(rest) {
                count += 1;
            }
            i += 1;
            continue;
        }
        if is_cxx_source_arg(a) {
            count += 1;
        }
        i += 1;
    }
    count
}

struct DepfileInfo {
    path: Option<PathBuf>,
    target_prefix: String,
    wants_depfile: bool,
}

fn extract_depfile_info(args: &[String], target_obj: &Path) -> DepfileInfo {
    let mut wants_depfile = false;
    let mut mf_path: Option<PathBuf> = None;
    let mut mt_target: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-MD" || a == "-MMD" {
            wants_depfile = true;
            i += 1;
            continue;
        }
        if a == "-MF" && i + 1 < args.len() {
            mf_path = Some(PathBuf::from(&args[i + 1]));
            i += 2;
            continue;
        }
        if let Some(rest) = a.strip_prefix("-MF") {
            if !rest.is_empty() {
                mf_path = Some(PathBuf::from(rest));
            }
            i += 1;
            continue;
        }
        if (a == "-MT" || a == "-MQ") && i + 1 < args.len() {
            mt_target = Some(args[i + 1].clone());
            i += 2;
            continue;
        }
        if let Some(rest) = a.strip_prefix("-MT").or_else(|| a.strip_prefix("-MQ")) {
            if !rest.is_empty() {
                mt_target = Some(rest.to_string());
            }
            i += 1;
            continue;
        }
        if flag_takes_separate_value(a) {
            i += 2;
            continue;
        }
        i += 1;
    }

    let path = if mf_path.is_some() {
        wants_depfile = true;
        mf_path
    } else if wants_depfile {
        Some(target_obj.with_extension("d"))
    } else {
        None
    };

    let target_prefix = mt_target.unwrap_or_else(|| {
        target_obj
            .to_string_lossy()
            .replace(' ', "\\ ")
    });

    DepfileInfo {
        path,
        target_prefix,
        wants_depfile,
    }
}

/// Find the byte index of the Make rule target separator `:` in a single logical line
/// (ignoring Windows drive letters like `C:\...` and escaped `\:` colons).
fn find_dep_rule_colon(line: &str) -> Option<usize> {
    let bytes = line.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b':' {
            let escaped = i > 0 && bytes[i - 1] == b'\\';
            if escaped {
                continue;
            }
            let next_is_ws_or_eof = i + 1 >= bytes.len()
                || matches!(bytes[i + 1], b' ' | b'\t' | b'\r' | b'\n');
            if next_is_ws_or_eof {
                return Some(i);
            }
        }
    }
    None
}

/// Parse all dependency file paths from a Make `.d` depfile (handling `\` line
/// continuations, escaped spaces `\ `, Windows drive letters, and `-MP` phony rules).
pub fn parse_depfile_paths(dep_text: &str) -> Vec<String> {
    // Join `\` + newline line continuations into a single space.
    let mut joined = String::with_capacity(dep_text.len());
    let bytes = dep_text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                joined.push(' ');
                i += 2;
                continue;
            }
            if i + 2 < bytes.len() && bytes[i + 1] == b'\r' && bytes[i + 2] == b'\n' {
                joined.push(' ');
                i += 3;
                continue;
            }
        }
        let ch = dep_text[i..].chars().next().unwrap_or(' ');
        joined.push(ch);
        i += ch.len_utf8();
    }

    let mut deps = Vec::new();
    let mut seen = HashSet::new();

    for line in joined.lines() {
        let Some(colon_idx) = find_dep_rule_colon(line) else {
            continue;
        };
        let rhs = &line[colon_idx + 1..];
        let mut cur = String::new();
        let mut chars = rhs.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\\' {
                if let Some(&next) = chars.peek() {
                    if next == ' ' || next == '#' || next == ':' {
                        cur.push(next);
                        chars.next();
                        continue;
                    }
                }
                cur.push('\\');
            } else if c.is_ascii_whitespace() {
                if !cur.is_empty() {
                    if seen.insert(cur.clone()) {
                        deps.push(std::mem::take(&mut cur));
                    } else {
                        cur.clear();
                    }
                }
            } else {
                cur.push(c);
            }
        }
        if !cur.is_empty() && seen.insert(cur.clone()) {
            deps.push(cur);
        }
    }

    deps
}

fn rewrite_depfile_target_prefix(dep_bytes: &[u8], new_target: &str) -> Vec<u8> {
    let text = String::from_utf8_lossy(dep_bytes);
    if let Some(colon_idx) = find_dep_rule_colon(&text) {
        let mut out = String::with_capacity(new_target.len() + text.len() - colon_idx);
        out.push_str(new_target);
        out.push_str(&text[colon_idx..]);
        out.into_bytes()
    } else {
        dep_bytes.to_vec()
    }
}

fn extract_include_dirs(args: &[String]) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if matches!(a, "-I" | "-isystem" | "-iquote" | "/I") && i + 1 < args.len() {
            dirs.push(PathBuf::from(&args[i + 1]));
            i += 2;
            continue;
        }
        if let Some(rest) = a
            .strip_prefix("-I")
            .or_else(|| a.strip_prefix("/I"))
            .or_else(|| a.strip_prefix("-isystem"))
        {
            if !rest.is_empty() {
                dirs.push(PathBuf::from(rest));
            }
            i += 1;
            continue;
        }
        if flag_takes_separate_value(a) {
            i += 2;
            continue;
        }
        i += 1;
    }
    dirs
}

/// Fallback local `#include "..."` header scanner used when a build invocation
/// did not request a `.d` depfile (`-MD`/`-MMD`), ensuring local header edits
/// still invalidate cached object files.
fn scan_local_quote_includes(src_path: &Path, include_dirs: &[PathBuf]) -> Vec<String> {
    let mut found = Vec::new();
    let mut visited = HashSet::new();
    let mut stack: Vec<(PathBuf, usize)> = vec![(src_path.to_path_buf(), 0)];

    while let Some((cur_file, depth)) = stack.pop() {
        if depth > 8 {
            continue;
        }
        let Ok(content) = std::fs::read_to_string(&cur_file) else {
            continue;
        };
        let parent_dir = cur_file.parent().unwrap_or_else(|| Path::new("."));
        for raw_line in content.lines() {
            let trimmed = raw_line.trim_start();
            let Some(after_hash) = trimmed.strip_prefix('#') else {
                continue;
            };
            let after_inc = after_hash.trim_start();
            let Some(rest) = after_inc.strip_prefix("include") else {
                continue;
            };
            let rest = rest.trim_start();
            let Some(quoted) = rest.strip_prefix('"') else {
                continue;
            };
            let Some(end_q) = quoted.find('"') else {
                continue;
            };
            let inc_rel = &quoted[..end_q];
            if inc_rel.is_empty() {
                continue;
            }

            let mut resolved: Option<PathBuf> = None;
            let cand_local = parent_dir.join(inc_rel);
            if cand_local.is_file() {
                resolved = Some(cand_local);
            } else {
                for dir in include_dirs {
                    let cand = dir.join(inc_rel);
                    if cand.is_file() {
                        resolved = Some(cand);
                        break;
                    }
                }
            }

            if let Some(p) = resolved {
                let s = p.to_string_lossy().into_owned();
                if visited.insert(s.clone()) {
                    found.push(s);
                    stack.push((p, depth + 1));
                }
            }
        }
    }

    found
}

/// Compute the 128-bit FNV-1a content-addressed cache key (`u128`)
/// from compiler identity (canonical path + len + mtime), normalized CLI args
/// (excluding `-o`/`/Fo`/`-MF`/`-MT`/`-MQ`), and exact source file bytes.
pub fn compute_compile_cache_key_u128(compiler: &str, args: &[String]) -> Option<u128> {
    if !should_offload_cxx(args) || count_source_files(args) != 1 {
        return None;
    }
    let target_obj = extract_output_obj(args)?;
    if target_obj == Path::new("-") {
        return None;
    }
    let src_path = extract_source_file(args)?;
    let src_bytes = std::fs::read(&src_path).ok()?;

    let mut hash = FNV1A_128_OFFSET;
    hash = fnv1a_128_update(hash, b"gpucxx-cache-v1\0");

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
    hash = fnv1a_128_update(hash, b"\0ARGS\0");

    // 2. Normalized args (excluding -o / /Fo / -MF / -MT / -MQ target paths).
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if matches!(a, "-o" | "/Fo" | "-MF" | "-MT" | "-MQ") {
            i += 2;
            continue;
        }
        if (a.starts_with("-o") && a.len() > 2)
            || a.starts_with("/Fo")
            || a.starts_with("-Fo")
            || (a.starts_with("-MF") && a.len() > 3)
            || (a.starts_with("-MT") && a.len() > 3)
            || (a.starts_with("-MQ") && a.len() > 3)
        {
            i += 1;
            continue;
        }
        hash = fnv1a_128_update(hash, a.as_bytes());
        hash = fnv1a_128_update(hash, b"\0");
        i += 1;
    }

    // 3. Exact source file bytes.
    hash = fnv1a_128_update(hash, b"SRC\0");
    hash = fnv1a_128_update(hash, &(src_bytes.len() as u64).to_le_bytes());
    hash = fnv1a_128_update(hash, &src_bytes);

    Some(hash)
}

/// Compute the 128-bit FNV-1a content-addressed cache key (32 lowercase hex chars)
/// from compiler identity (canonical path + len + mtime), normalized CLI args
/// (excluding `-o`/`/Fo`/`-MF`/`-MT`/`-MQ`), and exact source file bytes.
pub fn compute_compile_cache_key(compiler: &str, args: &[String]) -> Option<String> {
    compute_compile_cache_key_u128(compiler, args).map(|hash| format!("{hash:032x}"))
}

fn atomic_write_file(dest: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let seq = CACHE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("entry");
    let tmp_path = dest.with_file_name(format!(
        "{file_name}.tmp.{}.{seq}",
        std::process::id()
    ));
    std::fs::write(&tmp_path, bytes)?;
    match std::fs::rename(&tmp_path, dest) {
        Ok(()) => Ok(()),
        Err(e) => {
            if dest.is_file() {
                // Another parallel worker already populated this content-addressed entry.
                let _ = std::fs::remove_file(&tmp_path);
                Ok(())
            } else {
                let _ = std::fs::remove_file(&tmp_path);
                Err(e)
            }
        }
    }
}

fn verify_meta_deps(meta_text: &str) -> bool {
    for raw_line in meta_text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        let mut parts = line.splitn(3, '\t');
        let Some(expected_len) = parts.next().and_then(|s| s.parse::<u64>().ok()) else {
            return false;
        };
        let Some(expected_mtime) = parts.next().and_then(|s| s.parse::<u128>().ok()) else {
            return false;
        };
        let Some(dep_path) = parts.next() else {
            return false;
        };
        let Some((actual_len, actual_mtime)) = file_len_and_mtime_nanos(Path::new(dep_path)) else {
            return false;
        };
        if actual_len != expected_len || actual_mtime != expected_mtime {
            return false;
        }
    }
    true
}

fn restore_cached_outputs(
    compiler: &str,
    args: &[String],
    target_obj: &Path,
    obj_bytes: &[u8],
    cached_dep: Option<&[u8]>,
    backend_tag: &str,
    t0: Instant,
) -> Option<i32> {
    let dep_info = extract_depfile_info(args, target_obj);
    if dep_info.wants_depfile {
        let dep_target = dep_info.path.as_ref()?;
        let dep_bytes = cached_dep.filter(|b| !b.is_empty())?;
        let rewritten = rewrite_depfile_target_prefix(dep_bytes, &dep_info.target_prefix);
        if let Some(parent) = dep_target.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        std::fs::write(dep_target, &rewritten).ok()?;
    }

    if let Some(parent) = target_obj.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    std::fs::write(target_obj, obj_bytes).ok()?;

    let hit_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let unit_stem = extract_unit_stem(args);
    let compiler_tag = compiler
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(compiler)
        .to_string();
    let obj_path_str = target_obj.to_string_lossy().into_owned();

    if wrapper_verbose_enabled() {
        eprintln!(
            "[gpucxx-wrapper] unit={unit_stem} compiler={compiler_tag} CACHE HIT [{backend_tag}] ({} B in {:.3} ms) -> {}",
            obj_bytes.len(),
            hit_ms,
            target_obj.display()
        );
    }

    record_unit_summary(&UnitSummaryRecord {
        unit: &unit_stem,
        compiler: &compiler_tag,
        backend: backend_tag,
        total_funcs: 0,
        offloaded_funcs: 0,
        text_bytes: 0,
        obj_bytes: obj_bytes.len(),
        ll_parse_ms: 0.0,
        codegen_ms: hit_ms,
        obj_path: &obj_path_str,
    });

    Some(0)
}

/// Adaptive RAM-first cache lookup: checks the running daemon's in-memory RAM cache
/// (`daemon_cache_get`) FIRST (verifying every header `(len, mtime_nanos)` in `meta`
/// against disk so stale headers NEVER hit), falling back to persistent disk cache.
pub fn try_cache_hit(
    daemon_addr: Option<&str>,
    cache_dir: Option<&Path>,
    compiler: &str,
    args: &[String],
) -> Option<i32> {
    if let Some(addr) = daemon_addr {
        let t0 = Instant::now();
        let target_obj = extract_output_obj(args)?;
        let key_u128 = compute_compile_cache_key_u128(compiler, args)?;
        if let Ok(Some((obj_bytes, dep_bytes, meta_bytes))) =
            crate::daemon::daemon_cache_get(addr, key_u128)
        {
            if let Ok(meta_text) = std::str::from_utf8(&meta_bytes) {
                if verify_meta_deps(meta_text) {
                    let dep_opt = if dep_bytes.is_empty() {
                        None
                    } else {
                        Some(dep_bytes.as_slice())
                    };
                    if let Some(code) = restore_cached_outputs(
                        compiler,
                        args,
                        &target_obj,
                        &obj_bytes,
                        dep_opt,
                        "daemon-ram-cache-hit",
                        t0,
                    ) {
                        return Some(code);
                    }
                }
            }
        }
    }

    if let Some(dir) = cache_dir {
        return try_cache_hit_in(dir, compiler, args);
    }

    None
}

/// Look up a cached object file in `cache_dir` and verify every tracked header
/// dependency still matches its exact `(len, mtime_nanos)` on disk.
///
/// On a verified HIT, writes `.obj` to `<target_obj>` (and restores `.d` if
/// requested, rewriting the target prefix) and returns `Some(0)`.
pub fn try_cache_hit_in(cache_dir: &Path, compiler: &str, args: &[String]) -> Option<i32> {
    let t0 = Instant::now();
    let target_obj = extract_output_obj(args)?;
    let key_hex = compute_compile_cache_key(compiler, args)?;
    let bucket = cache_dir.join(&key_hex[..2]);
    let meta_path = bucket.join(format!("{key_hex}.meta"));
    let obj_cache_path = bucket.join(format!("{key_hex}.obj"));
    let dep_cache_path = bucket.join(format!("{key_hex}.dep"));

    let meta_text = std::fs::read_to_string(&meta_path).ok()?;
    let obj_bytes = std::fs::read(&obj_cache_path).ok()?;

    // Verify EVERY recorded header dependency still exists with identical (len, mtime_nanos).
    if !verify_meta_deps(&meta_text) {
        return None;
    }

    let dep_info = extract_depfile_info(args, &target_obj);
    let cached_dep = if dep_info.wants_depfile {
        Some(std::fs::read(&dep_cache_path).ok()?)
    } else {
        None
    };

    restore_cached_outputs(
        compiler,
        args,
        &target_obj,
        &obj_bytes,
        cached_dep.as_deref(),
        "cache-hit",
        t0,
    )
}

fn collect_cache_entry_payload(
    compiler: &str,
    args: &[String],
) -> Option<(u128, Vec<u8>, Option<Vec<u8>>, String)> {
    let target_obj = extract_output_obj(args)?;
    if !target_obj.is_file() {
        return None;
    }
    let key_u128 = compute_compile_cache_key_u128(compiler, args)?;
    let obj_bytes = std::fs::read(&target_obj).ok()?;

    let dep_info = extract_depfile_info(args, &target_obj);
    let mut dep_bytes_opt: Option<Vec<u8>> = None;
    let dep_paths: Vec<String> = if let Some(ref dep_path) = dep_info.path {
        if let Ok(bytes) = std::fs::read(dep_path) {
            let text = String::from_utf8_lossy(&bytes);
            let parsed = parse_depfile_paths(&text);
            dep_bytes_opt = Some(bytes);
            parsed
        } else {
            let src = extract_source_file(args)?;
            scan_local_quote_includes(Path::new(&src), &extract_include_dirs(args))
        }
    } else {
        let src = extract_source_file(args)?;
        scan_local_quote_includes(Path::new(&src), &extract_include_dirs(args))
    };

    let mut meta_buf = String::new();
    for dep in &dep_paths {
        let (len, mtime) = file_len_and_mtime_nanos(Path::new(dep))?;
        meta_buf.push_str(&format!("{len}\t{mtime}\t{dep}\n"));
    }

    Some((key_u128, obj_bytes, dep_bytes_opt, meta_buf))
}

/// Adaptive RAM-first cache store: stores directly into the daemon's RAM cache
/// (`daemon_cache_put`), skipping disk cache writes entirely when the daemon RAM
/// store succeeds (zero NTFS cache file churn!), and falling back to persistent
/// disk cache when no daemon is running and `GPUCXX_CACHE=1` / `GPUCXX_CACHE_DIR` is set.
pub fn store_cache_entry(
    daemon_addr: Option<&str>,
    cache_dir: Option<&Path>,
    compiler: &str,
    args: &[String],
) -> bool {
    if daemon_addr.is_none() && cache_dir.is_none() {
        return false;
    }
    let Some((key_u128, obj_bytes, dep_bytes_opt, meta_buf)) =
        collect_cache_entry_payload(compiler, args)
    else {
        return false;
    };

    if let Some(addr) = daemon_addr {
        let dep_slice = dep_bytes_opt.as_deref().unwrap_or(&[]);
        if crate::daemon::daemon_cache_put(
            addr,
            key_u128,
            &obj_bytes,
            dep_slice,
            meta_buf.as_bytes(),
        )
        .is_ok()
        {
            return true;
        }
    }

    if let Some(dir) = cache_dir {
        let key_hex = format!("{key_u128:032x}");
        let bucket = dir.join(&key_hex[..2]);
        let obj_cache_path = bucket.join(format!("{key_hex}.obj"));
        let dep_cache_path = bucket.join(format!("{key_hex}.dep"));
        let meta_path = bucket.join(format!("{key_hex}.meta"));

        if atomic_write_file(&obj_cache_path, &obj_bytes).is_err() {
            return false;
        }
        if let Some(ref dep_bytes) = dep_bytes_opt {
            if atomic_write_file(&dep_cache_path, dep_bytes).is_err() {
                return false;
            }
        }
        return atomic_write_file(&meta_path, meta_buf.as_bytes()).is_ok();
    }

    false
}

/// Store a successfully compiled object file (plus optional `.d` depfile and
/// verified header `(len, mtime_nanos)` manifest) atomically into `cache_dir`.
#[cfg(test)]
pub fn store_cache_entry_in(cache_dir: &Path, compiler: &str, args: &[String]) -> bool {
    store_cache_entry(None, Some(cache_dir), compiler, args)
}

/// Attempt safe direct object replacement (`GPUCXX_DIRECT_REPLACE=1`):
/// emits LLVM IR via in-memory RAM pipe (`-S -emit-llvm -o -`, preserving depfile
/// flags for Ninja/Make), checks all CLI and IR safety guards, compiles the module
/// via daemon/GPU/CPU, and writes the COFF `.obj` or ELF64 `.o` directly to the
/// target `-o <obj>` / `/Fo<obj>` path without invoking the native x86-64 backend.
///
/// Returns `Some(0)` if direct replacement succeeded, or `None` to fall back
/// transparently to the native compiler.
pub fn try_direct_replace(compiler: &str, args: &[String]) -> Option<i32> {
    if !direct_replace_cli_eligible(args) {
        return None;
    }
    let target_obj = extract_output_obj(args)?;
    let unit_stem = extract_unit_stem(args);
    let compiler_tag = compiler
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(compiler)
        .to_string();

    let emit_compiler: PathBuf = if is_direct_clang(compiler) {
        PathBuf::from(compiler)
    } else {
        discover_clang_for_source(args)?
    };

    // Emit textual LLVM IR once over stdout RAM pipe, preserving `-MD`/`-MF`/`-MT`
    // so Ninja/Make still receive their exact `.d` dependency file.
    let ll_args = build_emit_llvm_args_inner(compiler, args, Path::new("-"), true);
    let output = Command::new(&emit_compiler)
        .args(&ll_args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;

    if !output.status.success() || output.stdout.is_empty() {
        return None;
    }

    let ll_text = String::from_utf8_lossy(&output.stdout);
    let t_parse = Instant::now();
    let (mut module, report) = match gpucxx_llvm::parse_llvm_ir_with_report(&ll_text) {
        Ok(parsed) => parsed,
        Err(_) => {
            if is_direct_clang(compiler) {
                return compile_ir_fallback_with_clang(compiler, args, &ll_text, &target_obj);
            }
            return None;
        }
    };

    if !direct_replace_ir_eligible(&ll_text, &module, &report) {
        if is_direct_clang(compiler) {
            if wrapper_verbose_enabled() {
                eprintln!(
                    "[gpucxx-wrapper] unit={unit_stem} direct-replace skipped by IR safety guard (imported={}/{}); using single-pass `clang -x ir` fallback",
                    report.imported_fns, report.total_fns
                );
            }
            return compile_ir_fallback_with_clang(compiler, args, &ll_text, &target_obj);
        }
        if wrapper_verbose_enabled() {
            eprintln!(
                "[gpucxx-wrapper] unit={unit_stem} direct-replace skipped by IR safety guard (imported={}/{}); falling back to native compiler",
                report.imported_fns, report.total_fns
            );
        }
        return None;
    }

    let total_funcs = report.total_fns.max(module.funcs.len());
    let requested_backend = env::var("GPUCXX_BACKEND").unwrap_or_else(|_| "auto".to_string());
    let is_arm_thumb2 = is_arm_thumb2_compiler_or_args(compiler, args);
    let abi = if is_arm_thumb2 {
        TargetAbi::ArmThumb2M
    } else {
        TargetAbi::host_default()
    };
    let emit_elf = matches!(abi, TargetAbi::SysV | TargetAbi::ArmThumb2M);
    let isa_tag = if is_arm_thumb2 { "Thumb-2" } else { "x86-64" };

    let daemon_result = env::var("GPUCXX_DAEMON")
        .ok()
        .and_then(|v| crate::daemon::resolve_daemon_addr(Some(&v)))
        .and_then(|addr| {
            let ll_parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;
            match crate::daemon::daemon_compile_ir(&addr, &module, abi, emit_elf, true) {
                Ok(reply) if reply.text_bytes > 0 && !reply.obj_bytes.is_empty() => Some((
                    reply.obj_bytes,
                    format!("daemon:{} (direct)", reply.backend),
                    reply.codegen_ms,
                    ll_parse_ms,
                    reply.text_bytes as usize,
                    module.func_names.clone(),
                )),
                Ok(_) => None,
                Err(err) => {
                    if wrapper_verbose_enabled() {
                        eprintln!(
                            "[gpucxx-wrapper] unit={unit_stem} direct-replace daemon `{addr}` unavailable ({err}); falling back to local codegen"
                        );
                    }
                    None
                }
            }
        });

    let (obj_bytes, backend_label, cg_ms, ll_parse_ms, text_bytes, offloaded_names) =
        if let Some(d) = daemon_result {
            d
        } else {
            optimize_ir_module(&mut module);
            let ll_parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;
            let (res, base_backend, cg_ms) =
                match codegen_ir_module(&module, &requested_backend, abi) {
                    Ok(v) => v,
                    Err(_) => {
                        if is_direct_clang(compiler) {
                            return compile_ir_fallback_with_clang(
                                compiler,
                                args,
                                &ll_text,
                                &target_obj,
                            );
                        }
                        return None;
                    }
                };

            // Require 100% of functions to compile cleanly before replacing the target object.
            if res.metas.len() != module.funcs.len()
                || res.metas.iter().any(|m| m.status != 0)
            {
                if is_direct_clang(compiler) {
                    return compile_ir_fallback_with_clang(compiler, args, &ll_text, &target_obj);
                }
                return None;
            }
            let text_bytes: usize = res.metas.iter().map(|m| m.code_len as usize).sum();
            if text_bytes == 0 {
                if is_direct_clang(compiler) {
                    return compile_ir_fallback_with_clang(compiler, args, &ll_text, &target_obj);
                }
                return None;
            }
            let obj_bytes = match abi {
                TargetAbi::Win64 => write_coff_x64(&res),
                TargetAbi::SysV => write_elf64_x86_64(&res),
                TargetAbi::ArmThumb2M => write_elf32_arm_thumb2(&res),
            };
            let direct_backend = format!("{base_backend} (direct)");
            (
                obj_bytes,
                direct_backend,
                cg_ms,
                ll_parse_ms,
                text_bytes,
                res.func_names,
            )
        };

    if obj_bytes.is_empty() || offloaded_names.len() != total_funcs {
        return None;
    }

    if let Some(parent) = target_obj.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    if std::fs::write(&target_obj, &obj_bytes).is_err() {
        return None;
    }

    let obj_size = obj_bytes.len();
    let obj_path_str = target_obj.to_string_lossy().into_owned();
    let env_dir = env::var("GPUCXX_OFFLOAD_DIR").ok();
    let out_dir = resolve_offload_dir(args, env_dir.as_deref());
    let _ = std::fs::create_dir_all(&out_dir);
    let safe_stem = sanitize_filename(&unit_stem);
    let json_path = out_dir.join(format!("{safe_stem}.gpucxx.json"));

    let manifest = OffloadManifest {
        unit: &unit_stem,
        compiler: &compiler_tag,
        backend: &backend_label,
        total_funcs,
        offloaded_funcs: offloaded_names.len(),
        total_text_bytes: text_bytes,
        obj_bytes: obj_size,
        ll_parse_ms,
        codegen_ms: cg_ms,
        obj_path: &obj_path_str,
        func_names: &offloaded_names,
    };
    let json_text = format_offload_manifest(&manifest);
    let _ = std::fs::write(&json_path, json_text.as_bytes());

    eprintln!(
        "[gpucxx-wrapper] unit={unit_stem} compiler={compiler_tag} direct-replace={}/{total_funcs} funcs ({text_bytes} B {isa_tag} on {backend_label}) -> {}",
        offloaded_names.len(),
        target_obj.display()
    );

    record_unit_summary(&UnitSummaryRecord {
        unit: &unit_stem,
        compiler: &compiler_tag,
        backend: &backend_label,
        total_funcs,
        offloaded_funcs: offloaded_names.len(),
        text_bytes,
        obj_bytes: obj_size,
        ll_parse_ms,
        codegen_ms: cg_ms,
        obj_path: &obj_path_str,
    });

    Some(0)
}

/// Execute `compiler` transparently with `args` (inheriting stdio and
/// propagating its exact exit code).
///
/// - When `GPUCXX_DIRECT_REPLACE=1` is set and all CLI + IR safety guards pass,
///   emits the target object file directly via `gpucxx` and returns `0` without
///   invoking the native compiler x86-64 backend (falling back cleanly to the
///   native compiler if any guard fails).
/// - Otherwise runs `compiler` verbatim; if it succeeds and
///   `GPUCXX_LLVM_OFFLOAD=1` (or `GPUCXX_OFFLOAD=1`) is enabled for a real `-c`
///   compilation, runs sidecar LLVM IR offload to emit `.gpucxx.{obj,o}` and
///   `.gpucxx.json`.
pub fn run_wrapper(compiler: &str, args: &[String]) -> i32 {
    let daemon_cache_addr = active_daemon_cache_addr();
    let cache_dir = cache_dir_from_env();
    if daemon_cache_addr.is_some() || cache_dir.is_some() {
        if let Some(code) = try_cache_hit(
            daemon_cache_addr.as_deref(),
            cache_dir.as_deref(),
            compiler,
            args,
        ) {
            return code;
        }
    }

    if direct_replace_enabled() && direct_replace_cli_eligible(args) {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            try_direct_replace(compiler, args)
        })) {
            Ok(Some(code)) => {
                if code == 0 && (daemon_cache_addr.is_some() || cache_dir.is_some()) {
                    let _ = store_cache_entry(
                        daemon_cache_addr.as_deref(),
                        cache_dir.as_deref(),
                        compiler,
                        args,
                    );
                }
                return code;
            }
            Ok(None) => {}
            Err(_) => {
                if wrapper_verbose_enabled() {
                    eprintln!(
                        "[gpucxx-wrapper] warning: direct-replace panicked; falling back to native compiler"
                    );
                }
            }
        }
    }

    let pch_args = crate::auto_pch::maybe_prepare_pch_args(compiler, args);
    let run_native = |invoke_args: &[String]| -> Option<i32> {
        match Command::new(compiler)
            .args(invoke_args)
            .stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .status()
        {
            Ok(s) => Some(s.code().unwrap_or(1)),
            Err(e) => {
                eprintln!("[gpucxx-wrapper] ERROR: failed to spawn '{compiler}': {e}");
                None
            }
        }
    };

    let code = if let Some(ref pa) = pch_args {
        // Silence stderr on speculative Auto-PCH attempt; if it fails for any
        // subtle header reason, transparently retry with original args and full stdio.
        let pch_ok = Command::new(compiler)
            .args(pa)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if pch_ok {
            0
        } else {
            match run_native(args) {
                Some(c) => c,
                None => return 1,
            }
        }
    } else {
        match run_native(args) {
            Some(c) => c,
            None => return 1,
        }
    };
    if code != 0 {
        return code;
    }

    if daemon_cache_addr.is_some() || cache_dir.is_some() {
        let _ = store_cache_entry(
            daemon_cache_addr.as_deref(),
            cache_dir.as_deref(),
            compiler,
            args,
        );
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
            TargetAbi::ArmThumb2M => (write_elf32_arm_thumb2(&res), "gpucxx.o"),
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
            TargetAbi::ArmThumb2M => (write_elf32_arm_thumb2(&codegen), "gpucxx.o"),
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
            TargetAbi::ArmThumb2M => (write_elf32_arm_thumb2(&codegen), "o"),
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

    #[test]
    fn direct_replace_guards_reject_debug_lto_eh_and_ctors() {
        use gpucxx_ir::{DataSymbol, IrFuncHeader, IrInst, IrOp, SymbolLinkage};
        use gpucxx_llvm::LlvmImportReport;

        let s = |xs: &[&str]| xs.iter().map(|x| x.to_string()).collect::<Vec<_>>();

        // Clean -O2 compile with Ninja depfile flags -> eligible!
        assert!(direct_replace_cli_eligible(&s(&[
            "-O2",
            "-std=c++20",
            "-MD",
            "-MT",
            "build/unit.obj",
            "-MF",
            "build/unit.obj.d",
            "-c",
            "src/unit.cpp",
            "-o",
            "build/unit.obj",
        ])));

        // RAM pipe `-o -` in build_emit_llvm_args and depfile preservation in inner helper.
        let pipe_args = build_emit_llvm_args(
            "clang++",
            &s(&["-O2", "-MD", "-MF", "u.d", "-c", "u.cpp", "-o", "u.obj"]),
            Path::new("-"),
        );
        assert_eq!(pipe_args[pipe_args.len() - 4], "-S");
        assert_eq!(pipe_args[pipe_args.len() - 3], "-emit-llvm");
        assert_eq!(pipe_args[pipe_args.len() - 2], "-o");
        assert_eq!(pipe_args[pipe_args.len() - 1], "-");
        assert!(!pipe_args.contains(&"-MD".to_string()));

        let direct_pipe_args = build_emit_llvm_args_inner(
            "clang++",
            &s(&["-O2", "-MD", "-MF", "u.d", "-c", "u.cpp", "-o", "u.obj"]),
            Path::new("-"),
            true,
        );
        assert!(direct_pipe_args.contains(&"-MD".to_string()));
        assert!(direct_pipe_args.contains(&"-MF".to_string()));
        assert!(direct_pipe_args.contains(&"u.d".to_string()));
        assert_eq!(direct_pipe_args[direct_pipe_args.len() - 1], "-");

        // Debug info flags -> rejected!
        for dbg in ["-g", "-g1", "-g2", "-g3", "-gdwarf-4", "/Zi", "/Z7", "/ZI", "/DEBUG"] {
            assert!(
                !direct_replace_cli_eligible(&s(&[dbg, "-O2", "-c", "a.cpp", "-o", "a.obj"])),
                "expected debug flag `{dbg}` to be rejected"
            );
        }

        // LTO flags -> rejected!
        for lto in ["-flto", "-flto=thin", "/GL"] {
            assert!(
                !direct_replace_cli_eligible(&s(&[lto, "-O2", "-c", "a.cpp", "-o", "a.obj"])),
                "expected LTO flag `{lto}` to be rejected"
            );
        }

        // Sanitizers & coverage/profiling -> rejected!
        for flag in [
            "-fsanitize=address",
            "-fprofile-generate",
            "-fcoverage-mapping",
            "--coverage",
        ] {
            assert!(
                !direct_replace_cli_eligible(&s(&[flag, "-O2", "-c", "a.cpp", "-o", "a.obj"])),
                "expected flag `{flag}` to be rejected"
            );
        }

        // Missing -o target -> rejected!
        assert!(!direct_replace_cli_eligible(&s(&["-O2", "-c", "a.cpp"])));

        // IR-level guards: construct a clean baseline module + report.
        let clean_mod = IrModule {
            func_names: vec!["add".to_string()],
            func_linkages: vec![SymbolLinkage::External],
            funcs: vec![IrFuncHeader {
                inst_offset: 0,
                inst_count: 1,
                reg_count: 1,
                param_count: 0,
            }],
            insts: vec![IrInst::new(IrOp::Ret, 0, 0, 0, 0)],
            extern_symbols: vec!["g_lut".to_string(), "ext_fn".to_string()],
            data_symbols: vec![DataSymbol {
                name: "g_lut".to_string(),
                align: 8,
                bytes: vec![1, 0, 0, 0, 0, 0, 0, 0],
                writable: false,
                linkage: SymbolLinkage::Internal,
                relocs: Vec::new(),
            }],
        };
        let clean_report = LlvmImportReport {
            total_fns: 1,
            imported_fns: 1,
            skipped_fns: 0,
            skip_reasons: Vec::new(),
        };
        let clean_ll = "@g_lut = internal constant i64 1\n@ext_fn = external global i64\ndefine i64 @add() { ret i64 0 }\n";
        assert!(direct_replace_ir_eligible(clean_ll, &clean_mod, &clean_report));

        // Skipped function -> rejected!
        let partial_report = LlvmImportReport {
            total_fns: 2,
            imported_fns: 1,
            skipped_fns: 1,
            skip_reasons: vec![("bad".to_string(), "unsupported".to_string())],
        };
        assert!(!direct_replace_ir_eligible(clean_ll, &clean_mod, &partial_report));

        // EH / SEH -> rejected!
        for eh_ll in [
            "define void @f() personality ptr @__gxx_personality_v0 { ret void }",
            "define void @f() { %lp = landingpad { ptr, i32 } cleanup ret void }",
            "define void @f() { %cp = catchpad within none [] ret void }",
            "define void @f() { %cl = cleanuppad within none [] ret void }",
        ] {
            assert!(
                !direct_replace_ir_eligible(eh_ll, &clean_mod, &clean_report),
                "expected EH IR to be rejected: {eh_ll}"
            );
        }

        // Global ctors/dtors -> rejected!
        assert!(!direct_replace_ir_eligible(
            "@llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] zeroinitializer",
            &clean_mod,
            &clean_report
        ));
        assert!(!direct_replace_ir_eligible(
            "@llvm.global_dtors = appending global [1 x { i32, ptr, ptr }] zeroinitializer",
            &clean_mod,
            &clean_report
        ));

        // Aliases, weak globals, vtables, thread_local -> rejected!
        for bad_ll in [
            "@foo = alias i64 (), ptr @add",
            "@bar = weak global i64 0",
            "@\"??_7Base@@6B@\" = linkonce_odr constant [1 x ptr] zeroinitializer",
            "@_ZTV4Base = constant [1 x ptr] zeroinitializer",
            "@tls_x = thread_local global i64 0",
        ] {
            assert!(
                !direct_replace_ir_eligible(bad_ll, &clean_mod, &clean_report),
                "expected IR to be rejected: {bad_ll}"
            );
        }

        // Dropped defined global referenced in extern_symbols -> rejected!
        let missing_global_ll = "@g_lut = internal constant i64 1\n@dropped_tbl = internal global i64 42\n";
        let mut mod_with_dropped = clean_mod.clone();
        mod_with_dropped.extern_symbols.push("dropped_tbl".to_string());
        assert!(!direct_replace_ir_eligible(
            missing_global_ll,
            &mod_with_dropped,
            &clean_report
        ));
    }

    #[test]
    fn e2e_direct_replace_compiles_links_and_runs_cpp20_without_host_backend() {
        let Some(clangxx) = discover_clangxx() else {
            eprintln!(
                "skipping e2e_direct_replace_compiles_links_and_runs_cpp20_without_host_backend (clang++ not found)"
            );
            return;
        };

        let work_dir = env::temp_dir().join(format!(
            "gpucxx_e2e_direct_replace_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&work_dir);
        std::fs::create_dir_all(&work_dir).expect("create direct_replace temp dir");

        let src_path = work_dir.join("direct_unit.cpp");
        let src = r#"#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>

static std::atomic<int64_t> g_counter{81};

int main() {
    int64_t prev = g_counter.fetch_add(19, std::memory_order_seq_cst);
    int64_t cur = g_counter.load(std::memory_order_seq_cst);
    int64_t root = static_cast<int64_t>(std::sqrt(static_cast<double>(cur)));
    std::printf(
        "DIRECT_REPLACE_OK prev=%lld cur=%lld sqrt=%lld\n",
        static_cast<long long>(prev),
        static_cast<long long>(cur),
        static_cast<long long>(root));
    return (prev == 81 && cur == 100 && root == 10) ? 0 : 1;
}
"#;
        std::fs::write(&src_path, src).expect("write direct_unit.cpp");

        let obj_ext = if cfg!(windows) { "obj" } else { "o" };
        let obj_path = work_dir.join(format!("direct_unit.{obj_ext}"));
        let dep_path = work_dir.join("direct_unit.d");
        let args = vec![
            "-std=c++20".to_string(),
            "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH".to_string(),
            "-D_NO_CRT_STDIO_INLINE".to_string(),
            "-O2".to_string(),
            "-MD".to_string(),
            "-MF".to_string(),
            dep_path.to_string_lossy().into_owned(),
            "-c".to_string(),
            src_path.to_string_lossy().into_owned(),
            "-o".to_string(),
            obj_path.to_string_lossy().into_owned(),
        ];

        // Invoke direct-replace path directly (verifies host x86-64 backend is NOT used).
        let rc = try_direct_replace(&clangxx.to_string_lossy(), &args)
            .expect("try_direct_replace should succeed on clean C++20 atomic+sqrt+printf TU");
        assert_eq!(rc, 0);
        assert!(
            obj_path.is_file(),
            "expected direct-replace object at {}",
            obj_path.display()
        );
        assert!(
            dep_path.is_file(),
            "expected Ninja depfile at {}",
            dep_path.display()
        );

        // Verify the manifest was emitted with a `(direct)` backend tag.
        let manifest_path = work_dir.join("direct_unit.gpucxx.json");
        let manifest_text =
            std::fs::read_to_string(&manifest_path).expect("read direct_unit.gpucxx.json");
        assert!(
            manifest_text.contains("(direct)"),
            "expected `(direct)` backend tag in manifest:\n{manifest_text}"
        );

        // Link the gpucxx-generated object with clang++ and execute the binary!
        let exe_path = work_dir.join(if cfg!(windows) {
            "direct_app.exe"
        } else {
            "direct_app"
        });
        let link_out = Command::new(&clangxx)
            .arg(&obj_path)
            .arg("-o")
            .arg(&exe_path)
            .output()
            .expect("link direct-replace object with clang++");
        assert!(
            link_out.status.success() && exe_path.is_file(),
            "clang++ link of direct-replace object failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&link_out.stdout),
            String::from_utf8_lossy(&link_out.stderr)
        );

        let run_out = Command::new(&exe_path)
            .output()
            .expect("execute direct_app");
        let stdout = String::from_utf8_lossy(&run_out.stdout);
        let stderr = String::from_utf8_lossy(&run_out.stderr);
        assert!(
            run_out.status.success(),
            "direct_app failed (code={:?}):\nstdout: {stdout}\nstderr: {stderr}",
            run_out.status.code()
        );
        assert_eq!(
            stdout.replace("\r\n", "\n"),
            "DIRECT_REPLACE_OK prev=81 cur=100 sqrt=10\n"
        );

        let _ = std::fs::remove_dir_all(&work_dir);
    }

    #[test]
    fn detects_arm_none_eabi_gcc_and_builds_thumb2_ir_args() {
        let s = |xs: &[&str]| xs.iter().map(|x| x.to_string()).collect::<Vec<_>>();

        // Embedded ARM cross-compilers must be recognized by `is_cxx_compiler`
        assert!(is_cxx_compiler("arm-none-eabi-gcc"));
        assert!(is_cxx_compiler("arm-none-eabi-g++"));
        assert!(is_cxx_compiler("arm-none-eabi-clang"));
        assert!(is_cxx_compiler("arm-none-eabi-cc"));
        assert!(is_cxx_compiler(r"C:\arm-gnu-toolchain\bin\arm-none-eabi-gcc.exe"));

        // `is_arm_thumb2_compiler_or_args` detects both compiler name and Thumb-2 flags
        assert!(is_arm_thumb2_compiler_or_args("arm-none-eabi-gcc", &[]));
        assert!(is_arm_thumb2_compiler_or_args("arm-none-eabi-g++", &[]));
        assert!(is_arm_thumb2_compiler_or_args("arm-none-eabi-clang", &[]));
        assert!(is_arm_thumb2_compiler_or_args("arm-none-eabi-cc", &[]));
        assert!(is_arm_thumb2_compiler_or_args("clang", &s(&["-mthumb", "-c", "pid.c"])));
        assert!(is_arm_thumb2_compiler_or_args(
            "clang",
            &s(&["-mcpu=cortex-m4", "-c", "pid.c"])
        ));
        assert!(is_arm_thumb2_compiler_or_args(
            "clang",
            &s(&["--target=thumbv7em-none-eabihf", "-c", "pid.c"])
        ));
        assert!(!is_arm_thumb2_compiler_or_args(
            "clang++",
            &s(&["-O2", "-c", "host.cpp", "-o", "host.o"])
        ));

        // Rewriting GCC Cortex-M flags for sidecar clang `-S -emit-llvm` injects
        // `--target=thumbv7em-none-eabihf` and strips GCC-only ARM flags
        let orig = s(&[
            "-mthumb",
            "-mcpu=cortex-m4",
            "-mfpu=fpv4-sp-d16",
            "-mfloat-abi=hard",
            "-fsingle-precision-constant",
            "-specs=nano.specs",
            "-O2",
            "-c",
            "src/flight/pid.c",
            "-o",
            "obj/pid.o",
        ]);
        let built = build_emit_llvm_args("arm-none-eabi-gcc", &orig, Path::new("-"));
        assert!(built.contains(&"--target=thumbv7em-none-eabihf".to_string()));
        assert!(built.contains(&"-mthumb".to_string()));
        assert!(built.contains(&"-mcpu=cortex-m4".to_string()));
        assert!(built.contains(&"-mfloat-abi=hard".to_string()));
        assert!(!built.contains(&"-fsingle-precision-constant".to_string()));
        assert!(!built.iter().any(|a| a.starts_with("-specs=")));
        assert_eq!(built[built.len() - 4], "-S");
        assert_eq!(built[built.len() - 3], "-emit-llvm");
        assert_eq!(built[built.len() - 2], "-o");
        assert_eq!(built[built.len() - 1], "-");
    }

    #[test]
    fn e2e_direct_replace_c_fn_pointer_table_links_and_runs() {
        let Some(clangxx) = discover_clangxx() else {
            eprintln!(
                "skipping e2e_direct_replace_c_fn_pointer_table_links_and_runs (clang not found)"
            );
            return;
        };
        let clang_c = clangxx
            .parent()
            .map(|dir| {
                let candidate = dir.join(if cfg!(windows) { "clang.exe" } else { "clang" });
                if candidate.is_file() {
                    candidate
                } else {
                    clangxx.clone()
                }
            })
            .unwrap_or_else(|| clangxx.clone());

        let work_dir = env::temp_dir().join(format!(
            "gpucxx_e2e_direct_replace_c_fntbl_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&work_dir);
        std::fs::create_dir_all(&work_dir).expect("create c_fntbl temp dir");

        // Real C file with a static const function-pointer dispatch table
        // (mirroring Betaflight CLI/MSP command dispatch tables).
        let src_path = work_dir.join("dispatch.c");
        let src = r#"#include <stdint.h>
#include <stdio.h>

typedef int64_t (*fn_ptr_t)(int64_t, int64_t);

__attribute__((noinline)) static int64_t op_add(int64_t a, int64_t b) { return a + b; }
__attribute__((noinline)) static int64_t op_mul(int64_t a, int64_t b) { return a * b; }
__attribute__((noinline)) static int64_t op_sub(int64_t a, int64_t b) { return a - b; }

static const fn_ptr_t table[3] = { op_add, op_mul, op_sub };

__attribute__((noinline)) int64_t run_op(int idx, int64_t a, int64_t b) {
    return table[idx](a, b);
}

int main(void) {
    volatile int i0 = 0;
    volatile int i1 = 1;
    volatile int i2 = 2;
    int64_t r0 = run_op(i0, 10, 5);
    int64_t r1 = run_op(i1, 10, 5);
    int64_t r2 = run_op(i2, 10, 5);
    printf("FNTBL_OK %lld %lld %lld\n", (long long)r0, (long long)r1, (long long)r2);
    return (r0 == 15 && r1 == 50 && r2 == 5) ? 0 : 1;
}
"#;
        std::fs::write(&src_path, src).expect("write dispatch.c");

        let obj_ext = if cfg!(windows) { "obj" } else { "o" };
        let obj_path = work_dir.join(format!("dispatch.{obj_ext}"));
        let args = vec![
            "-D_NO_CRT_STDIO_INLINE".to_string(),
            "-O2".to_string(),
            "-c".to_string(),
            src_path.to_string_lossy().into_owned(),
            "-o".to_string(),
            obj_path.to_string_lossy().into_owned(),
        ];

        let rc = try_direct_replace(&clang_c.to_string_lossy(), &args)
            .expect("try_direct_replace should succeed on C function-pointer table TU");
        assert_eq!(rc, 0);
        assert!(obj_path.is_file(), "expected direct-replace object at {}", obj_path.display());

        let exe_path = work_dir.join(if cfg!(windows) {
            "dispatch_app.exe"
        } else {
            "dispatch_app"
        });
        let link_out = Command::new(&clang_c)
            .arg(&obj_path)
            .arg("-o")
            .arg(&exe_path)
            .output()
            .expect("link dispatch object with clang");
        assert!(
            link_out.status.success() && exe_path.is_file(),
            "clang link of C fn-pointer table object failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&link_out.stdout),
            String::from_utf8_lossy(&link_out.stderr)
        );

        let run_out = Command::new(&exe_path)
            .output()
            .expect("execute dispatch_app");
        let stdout = String::from_utf8_lossy(&run_out.stdout);
        let stderr = String::from_utf8_lossy(&run_out.stderr);
        assert!(
            run_out.status.success(),
            "dispatch_app failed (code={:?}):\nstdout: {stdout}\nstderr: {stderr}",
            run_out.status.code()
        );
        assert_eq!(stdout.replace("\r\n", "\n"), "FNTBL_OK 15 50 5\n");

        let _ = std::fs::remove_dir_all(&work_dir);
    }

    #[test]
    fn single_pass_ir_fallback_compiles_via_clang_x_ir() {
        let s = |xs: &[&str]| xs.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        let built = build_ir_fallback_args(
            &s(&[
                "-O2",
                "-std=c++20",
                "-Iinclude",
                "-isystem",
                "/usr/include",
                "-DFOO=1",
                "-UBAR",
                "-Wall",
                "-MD",
                "-MF",
                "unit.d",
                "-MT",
                "unit.obj",
                "-fPIC",
                "-fno-exceptions",
                "-fno-rtti",
                "-ffunction-sections",
                "-fdata-sections",
                "-ffast-math",
                "-fvisibility=hidden",
                "-march=native",
                "-Xclang",
                "-disable-llvm-optzns",
                "-c",
                "src/unit.cpp",
                "-o",
                "build/unit.obj",
            ]),
            Path::new("out/final.obj"),
        );
        assert!(built.contains(&"-O2".to_string()));
        assert!(built.contains(&"-fPIC".to_string()));
        assert!(built.contains(&"-fno-exceptions".to_string()));
        assert!(built.contains(&"-fno-rtti".to_string()));
        assert!(built.contains(&"-ffunction-sections".to_string()));
        assert!(built.contains(&"-fdata-sections".to_string()));
        assert!(built.contains(&"-ffast-math".to_string()));
        assert!(built.contains(&"-fvisibility=hidden".to_string()));
        assert!(built.contains(&"-march=native".to_string()));
        assert!(built.contains(&"-Xclang".to_string()));
        assert!(built.contains(&"-disable-llvm-optzns".to_string()));
        assert!(!built.contains(&"-std=c++20".to_string()));
        assert!(!built.contains(&"-Iinclude".to_string()));
        assert!(!built.contains(&"-isystem".to_string()));
        assert!(!built.contains(&"/usr/include".to_string()));
        assert!(!built.contains(&"-DFOO=1".to_string()));
        assert!(!built.contains(&"-UBAR".to_string()));
        assert!(!built.contains(&"-Wall".to_string()));
        assert!(!built.contains(&"-MD".to_string()));
        assert!(!built.contains(&"-MF".to_string()));
        assert!(!built.contains(&"unit.d".to_string()));
        assert!(!built.contains(&"src/unit.cpp".to_string()));
        assert_eq!(
            &built[built.len() - 6..],
            &["-x", "ir", "-c", "-", "-o", "out/final.obj"]
        );

        let Some(clangxx) = discover_clangxx() else {
            eprintln!("skipping single_pass_ir_fallback_compiles_via_clang_x_ir (clang++ not found)");
            return;
        };
        let clang_c = clangxx
            .parent()
            .map(|dir| {
                let c = dir.join(if cfg!(windows) { "clang.exe" } else { "clang" });
                if c.is_file() { c } else { clangxx.clone() }
            })
            .unwrap_or_else(|| clangxx.clone());

        let work_dir = env::temp_dir().join(format!(
            "gpucxx_ir_fallback_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&work_dir);
        std::fs::create_dir_all(&work_dir).expect("create ir fallback temp dir");

        let src_path = work_dir.join("fallback_unit.c");
        std::fs::write(
            &src_path,
            r#"#include <stdio.h>
int main(void) {
    printf("IR_FALLBACK_OK 777\n");
    return 0;
}
"#,
        )
        .expect("write fallback_unit.c");

        // Emit textual LLVM IR to stdout RAM pipe (just like try_direct_replace does).
        let emit_out = Command::new(&clang_c)
            .args(["-O2", "-S", "-emit-llvm", "-o", "-"])
            .arg(&src_path)
            .output()
            .expect("emit LLVM IR");
        assert!(
            emit_out.status.success() && !emit_out.stdout.is_empty(),
            "clang -S -emit-llvm failed: {}",
            String::from_utf8_lossy(&emit_out.stderr)
        );
        let ll_text = String::from_utf8_lossy(&emit_out.stdout);

        let obj_ext = if cfg!(windows) { "obj" } else { "o" };
        let obj_path = work_dir.join(format!("fallback_unit.{obj_ext}"));
        let orig_args = vec![
            "-O2".to_string(),
            "-Wall".to_string(),
            "-I.".to_string(),
            "-DFOO=1".to_string(),
            "-c".to_string(),
            src_path.to_string_lossy().into_owned(),
            "-o".to_string(),
            obj_path.to_string_lossy().into_owned(),
        ];

        let rc = compile_ir_fallback_with_clang(
            &clang_c.to_string_lossy(),
            &orig_args,
            &ll_text,
            &obj_path,
        );
        assert_eq!(rc, Some(0), "compile_ir_fallback_with_clang should succeed");
        assert!(obj_path.is_file(), "expected object file at {}", obj_path.display());

        // Link and execute the object produced by `clang -x ir -c -`.
        let exe_path = work_dir.join(if cfg!(windows) {
            "fallback_app.exe"
        } else {
            "fallback_app"
        });
        let link_out = Command::new(&clang_c)
            .arg(&obj_path)
            .arg("-o")
            .arg(&exe_path)
            .output()
            .expect("link fallback object");
        assert!(
            link_out.status.success() && exe_path.is_file(),
            "failed to link fallback object: {}",
            String::from_utf8_lossy(&link_out.stderr)
        );
        let run_out = Command::new(&exe_path).output().expect("run fallback_app");
        assert!(run_out.status.success());
        assert_eq!(
            String::from_utf8_lossy(&run_out.stdout).replace("\r\n", "\n"),
            "IR_FALLBACK_OK 777\n"
        );

        let _ = std::fs::remove_dir_all(&work_dir);
    }

    #[test]
    fn universal_disk_cache_hits_and_invalidates_on_header_change() {
        let Some(clangxx) = discover_clangxx() else {
            eprintln!(
                "skipping universal_disk_cache_hits_and_invalidates_on_header_change (clang++ not found)"
            );
            return;
        };
        let clang_c = clangxx
            .parent()
            .map(|dir| {
                let c = dir.join(if cfg!(windows) { "clang.exe" } else { "clang" });
                if c.is_file() { c } else { clangxx.clone() }
            })
            .unwrap_or_else(|| clangxx.clone());

        let work_dir = env::temp_dir().join(format!(
            "gpucxx_disk_cache_test_{}",
            std::process::id()
        ));
        let cache_dir = work_dir.join("cache");
        let _ = std::fs::remove_dir_all(&work_dir);
        std::fs::create_dir_all(&work_dir).expect("create disk cache test dir");

        let header_path = work_dir.join("val.h");
        let src_path = work_dir.join("main.c");
        std::fs::write(&header_path, "#define MAGIC_VAL 42\n").expect("write val.h v1");
        std::fs::write(
            &src_path,
            r#"#include <stdio.h>
#include "val.h"

int main(void) {
    printf("CACHE_VAL=%d\n", MAGIC_VAL);
    return 0;
}
"#,
        )
        .expect("write main.c");

        let obj_ext = if cfg!(windows) { "obj" } else { "o" };
        let obj1 = work_dir.join(format!("main_1.{obj_ext}"));
        let dep1 = work_dir.join("main_1.d");
        let compiler_str = clang_c.to_string_lossy().into_owned();
        let args1 = vec![
            "-O2".to_string(),
            "-MD".to_string(),
            "-MF".to_string(),
            dep1.to_string_lossy().into_owned(),
            "-c".to_string(),
            src_path.to_string_lossy().into_owned(),
            "-o".to_string(),
            obj1.to_string_lossy().into_owned(),
        ];

        // 1st run: cold cache -> MISS.
        assert_eq!(
            try_cache_hit_in(&cache_dir, &compiler_str, &args1),
            None,
            "cold cache must be a MISS"
        );
        let status = Command::new(&clang_c)
            .args(&args1)
            .status()
            .expect("compile main.c v1");
        assert!(status.success() && obj1.is_file() && dep1.is_file());
        assert!(
            store_cache_entry_in(&cache_dir, &compiler_str, &args1),
            "store_cache_entry_in must succeed"
        );

        // 2nd run: remove object/dep and compile to a DIFFERENT output path -> HIT without invoking compiler!
        let _ = std::fs::remove_file(&obj1);
        let _ = std::fs::remove_file(&dep1);
        let obj2 = work_dir.join(format!("main_2.{obj_ext}"));
        let dep2 = work_dir.join("main_2.d");
        let args2 = vec![
            "-O2".to_string(),
            "-MD".to_string(),
            "-MF".to_string(),
            dep2.to_string_lossy().into_owned(),
            "-c".to_string(),
            src_path.to_string_lossy().into_owned(),
            "-o".to_string(),
            obj2.to_string_lossy().into_owned(),
        ];
        assert_eq!(
            try_cache_hit_in(&cache_dir, &compiler_str, &args2),
            Some(0),
            "warm cache with unchanged header must be a HIT"
        );
        assert!(obj2.is_file(), "cache hit must restore target object");
        assert!(dep2.is_file(), "cache hit must restore target depfile");
        let dep2_text = std::fs::read_to_string(&dep2).expect("read restored dep2");
        assert!(
            dep2_text.contains("main_2."),
            "restored depfile must rewrite target prefix to main_2: {dep2_text}"
        );

        // Link & execute the cache-hit object -> verifies value 42.
        let exe1 = work_dir.join(if cfg!(windows) { "app1.exe" } else { "app1" });
        let link1 = Command::new(&clang_c)
            .arg(&obj2)
            .arg("-o")
            .arg(&exe1)
            .output()
            .expect("link cached obj");
        assert!(
            link1.status.success(),
            "link cached obj failed: {}",
            String::from_utf8_lossy(&link1.stderr)
        );
        let out1 = Command::new(&exe1).output().expect("run app1");
        assert!(out1.status.success());
        assert_eq!(
            String::from_utf8_lossy(&out1.stdout).replace("\r\n", "\n"),
            "CACHE_VAL=42\n"
        );

        // 3rd run: modify local header `val.h` -> cache MUST invalidate (MISS)!
        std::fs::write(&header_path, "#define MAGIC_VAL 98765\n").expect("write val.h v2");
        let _ = std::fs::remove_file(&obj2);
        let _ = std::fs::remove_file(&dep2);
        assert_eq!(
            try_cache_hit_in(&cache_dir, &compiler_str, &args2),
            None,
            "modifying val.h must invalidate the cache (MISS)"
        );

        // Recompile after MISS and verify new value 98765!
        let status2 = Command::new(&clang_c)
            .args(&args2)
            .status()
            .expect("recompile main.c v2");
        assert!(status2.success() && obj2.is_file());
        assert!(store_cache_entry_in(&cache_dir, &compiler_str, &args2));

        let exe2 = work_dir.join(if cfg!(windows) { "app2.exe" } else { "app2" });
        let link2 = Command::new(&clang_c)
            .arg(&obj2)
            .arg("-o")
            .arg(&exe2)
            .output()
            .expect("link recompiled obj");
        assert!(link2.status.success());
        let out2 = Command::new(&exe2).output().expect("run app2");
        assert!(out2.status.success());
        assert_eq!(
            String::from_utf8_lossy(&out2.stdout).replace("\r\n", "\n"),
            "CACHE_VAL=98765\n"
        );

        // Verify the refreshed cache entry now HITS again with the updated header!
        let _ = std::fs::remove_file(&obj2);
        assert_eq!(
            try_cache_hit_in(&cache_dir, &compiler_str, &args2),
            Some(0),
            "refreshed cache entry must HIT"
        );

        let _ = std::fs::remove_dir_all(&work_dir);
    }
}
