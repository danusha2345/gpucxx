mod doctor;
mod wrapper;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

use gpucxx_codegen::{
    codegen_module_cpu, optimize_ir_module, write_coff_x64, write_elf64_x86_64,
};
use gpucxx_cuda::GpuCompilerContext;
use gpucxx_frontend::Parser;
use gpucxx_ir::{CodegenResult, IrModule, TargetAbi};
use gpucxx_lexer::{dfa_monoid_scan_states, dfa_token_stats, tokens_from_states};
use gpucxx_preproc::{preprocess_file, preprocess_str};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Backend {
    Auto,
    Gpu,
    Cpu,
    Verify,
}

impl Backend {
    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "gpu" => Ok(Self::Gpu),
            "cpu" => Ok(Self::Cpu),
            "verify" => Ok(Self::Verify),
            other => Err(format!(
                "invalid --backend `{other}` (expected: auto, gpu, cpu, verify)"
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gpu => "gpu",
            Self::Cpu => "cpu",
            Self::Verify => "verify",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmitFormat {
    Coff,
    Elf,
}

impl EmitFormat {
    fn host_default() -> Self {
        match TargetAbi::host_default() {
            TargetAbi::Win64 => Self::Coff,
            TargetAbi::SysV => Self::Elf,
        }
    }

    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "coff" | "obj" | "win64" => Ok(Self::Coff),
            "elf" | "elf64" | "o" | "sysv" => Ok(Self::Elf),
            other => Err(format!("invalid --emit `{other}` (expected: coff, elf)")),
        }
    }

    fn abi(self) -> TargetAbi {
        match self {
            Self::Coff => TargetAbi::Win64,
            Self::Elf => TargetAbi::SysV,
        }
    }

    fn default_ext(self) -> &'static str {
        match self {
            Self::Coff => "obj",
            Self::Elf => "o",
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Coff => "coff",
            Self::Elf => "elf",
        }
    }
}

pub(crate) struct CompileTimings {
    pub preproc_ms: f64,
    pub lex_ms: f64,
    pub parse_ms: f64,
    pub opt_ms: f64,
    pub codegen_ms: f64,
    pub total_ms: f64,
}

pub(crate) struct PipelineOutput {
    pub module: IrModule,
    pub codegen: CodegenResult,
    pub backend_used: String,
    pub verified: bool,
    pub timings: CompileTimings,
}

/// Locate `gpucxx_kernels.fatbin` or `gpucxx_kernels.ptx` via environment overrides,
/// current working directory ancestors, and executable directory ancestors.
pub(crate) fn find_kernel_binary() -> Option<PathBuf> {
    for var in ["GPUCXX_KERNEL_PATH", "GPURUSTC_KERNEL_PATH", "GPURUSTC"] {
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

pub(crate) fn try_init_gpu(backend: Backend) -> Result<Option<GpuCompilerContext>, String> {
    if backend == Backend::Cpu {
        return Ok(None);
    }

    let kernel_path = match find_kernel_binary() {
        Some(p) => p,
        None => {
            return match backend {
                Backend::Auto => Ok(None),
                Backend::Gpu | Backend::Verify => Err(
                    "CUDA kernel binary (`gpucxx_kernels.fatbin` / `gpucxx_kernels.ptx`) not found. \
                     Set GPUCXX_KERNEL_PATH or build it with `cuda/build_kernels.ps1`."
                        .to_string(),
                ),
                Backend::Cpu => Ok(None),
            };
        }
    };

    match GpuCompilerContext::try_new(&kernel_path) {
        Ok(ctx) => Ok(Some(ctx)),
        Err(err) => match backend {
            Backend::Auto => Ok(None),
            Backend::Gpu | Backend::Verify => Err(format!(
                "failed to initialize CUDA GPU context with `{}`: {err}",
                kernel_path.display()
            )),
            Backend::Cpu => Ok(None),
        },
    }
}

pub(crate) fn verify_codegen_parity(
    gpu: &CodegenResult,
    cpu: &CodegenResult,
) -> Result<(), String> {
    if gpu.abi != cpu.abi {
        return Err(format!(
            "codegen verify mismatch: ABI {:?} (GPU) != {:?} (CPU)",
            gpu.abi, cpu.abi
        ));
    }
    if gpu.metas.len() != cpu.metas.len() {
        return Err(format!(
            "codegen verify mismatch: {} functions (GPU) != {} functions (CPU)",
            gpu.metas.len(),
            cpu.metas.len()
        ));
    }
    for (idx, (gm, cm)) in gpu.metas.iter().zip(cpu.metas.iter()).enumerate() {
        let name = gpu
            .func_names
            .get(idx)
            .map(String::as_str)
            .unwrap_or("<unnamed>");
        if gm.status != cm.status || gm.code_len != cm.code_len {
            return Err(format!(
                "codegen verify mismatch in `{name}` (#{idx}): GPU=(len={}, status={}) != CPU=(len={}, status={})",
                gm.code_len, gm.status, cm.code_len, cm.status
            ));
        }
        let g_start = gm.code_offset as usize;
        let g_end = g_start + gm.code_len as usize;
        let c_start = cm.code_offset as usize;
        let c_end = c_start + cm.code_len as usize;
        if g_end > gpu.code.len() || c_end > cpu.code.len() {
            return Err(format!(
                "codegen verify out-of-bounds slice in `{name}` (#{idx})"
            ));
        }
        let g_bytes = &gpu.code[g_start..g_end];
        let c_bytes = &cpu.code[c_start..c_end];
        if g_bytes != c_bytes {
            // Compare byte-by-byte, allowing valid `call rel32` (0xE8 <i32>) displacement
            // differences solely when GPU (strided layout) and CPU (16-byte packed layout)
            // resolve to the EXACT same intra-module callee function index.
            let mut j = 0usize;
            while j < g_bytes.len() {
                if g_bytes[j] == c_bytes[j] {
                    j += 1;
                    continue;
                }
                // Check if byte `j` falls inside the 4-byte rel32 of an identical `0xE8` call
                let call_op_idx = if j >= 1 && g_bytes[j - 1] == 0xE8 && c_bytes[j - 1] == 0xE8 {
                    Some(j - 1)
                } else if j >= 2 && g_bytes[j - 2] == 0xE8 && c_bytes[j - 2] == 0xE8 {
                    Some(j - 2)
                } else if j >= 3 && g_bytes[j - 3] == 0xE8 && c_bytes[j - 3] == 0xE8 {
                    Some(j - 3)
                } else if j >= 4 && g_bytes[j - 4] == 0xE8 && c_bytes[j - 4] == 0xE8 {
                    Some(j - 4)
                } else {
                    None
                };
                if let Some(op_i) = call_op_idx {
                    let disp_i = op_i + 1;
                    if disp_i + 4 <= g_bytes.len() {
                        let g_rel = i32::from_le_bytes(g_bytes[disp_i..disp_i + 4].try_into().unwrap());
                        let c_rel = i32::from_le_bytes(c_bytes[disp_i..disp_i + 4].try_into().unwrap());
                        let g_target = (gm.code_offset as i64) + (disp_i as i64) + 4 + (g_rel as i64);
                        let c_target = (cm.code_offset as i64) + (disp_i as i64) + 4 + (c_rel as i64);
                        let same_callee = gpu
                            .metas
                            .iter()
                            .zip(cpu.metas.iter())
                            .any(|(gtm, ctm)| {
                                (gtm.code_offset as i64) == g_target
                                    && (ctm.code_offset as i64) == c_target
                            });
                        if same_callee {
                            j = disp_i + 4;
                            continue;
                        }
                    }
                }
                return Err(format!(
                    "codegen verify byte mismatch in `{name}` (#{idx}) at byte +{j}: \
                     GPU=0x{:02x} != CPU=0x{:02x}",
                    g_bytes[j], c_bytes[j]
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn verify_lex_states_parity(gpu_states: &[u8], cpu_states: &[u8]) -> Result<(), String> {
    if gpu_states.len() != cpu_states.len() {
        return Err(format!(
            "lexer verify mismatch: GPU states len {} != CPU states len {}",
            gpu_states.len(),
            cpu_states.len()
        ));
    }
    if gpu_states != cpu_states {
        let pos = gpu_states
            .iter()
            .zip(cpu_states.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        return Err(format!(
            "lexer verify byte mismatch at offset {pos}: GPU state {} != CPU state {}",
            gpu_states[pos], cpu_states[pos]
        ));
    }
    Ok(())
}

pub(crate) fn compile_preprocessed(
    src: &str,
    preproc_ms: f64,
    abi: TargetAbi,
    backend: Backend,
    no_opt: bool,
    gpu_ctx: Option<&GpuCompilerContext>,
) -> Result<PipelineOutput, String> {
    let t_total = Instant::now();
    let bytes = src.as_bytes();

    // 0. Fast path: 100% VRAM-resident GPU E2E pipeline (zero-sort fn-spans -> GPU C++ parser -> GPU IR opt -> x86-64 -> VRAM compaction)
    if matches!(backend, Backend::Auto | Backend::Gpu) && !no_opt {
        if let Some(ctx) = gpu_ctx {
            if let Ok(Some((codegen, lex_ms, parse_ms, codegen_ms))) =
                ctx.compile_source_gpu_e2e(bytes, abi)
            {
                let total_ms = preproc_ms + t_total.elapsed().as_secs_f64() * 1000.0;
                return Ok(PipelineOutput {
                    module: IrModule {
                        func_names: codegen.func_names.clone(),
                        funcs: Vec::new(),
                        insts: Vec::new(),
                    },
                    codegen,
                    backend_used: format!("gpu ({}) [100% VRAM E2E]", ctx.device_name),
                    verified: false,
                    timings: CompileTimings {
                        preproc_ms,
                        lex_ms,
                        parse_ms,
                        opt_ms: 0.0,
                        codegen_ms,
                        total_ms,
                    },
                });
            }
        }
    }

    // 1. Lexing
    let t_lex = Instant::now();
    let (states, lex_verified) = match backend {
        Backend::Cpu => (dfa_monoid_scan_states(bytes), false),
        Backend::Auto => {
            if let Some(ctx) = gpu_ctx {
                (ctx.dfa_lex_gpu(bytes)?, false)
            } else {
                (dfa_monoid_scan_states(bytes), false)
            }
        }
        Backend::Gpu => {
            let ctx = gpu_ctx.ok_or_else(|| "GPU backend requested without active CUDA context".to_string())?;
            (ctx.dfa_lex_gpu(bytes)?, false)
        }
        Backend::Verify => {
            let ctx = gpu_ctx.ok_or_else(|| "verify backend requires active CUDA context".to_string())?;
            let gpu_states = ctx.dfa_lex_gpu(bytes)?;
            let cpu_states = dfa_monoid_scan_states(bytes);
            verify_lex_states_parity(&gpu_states, &cpu_states)?;
            (gpu_states, true)
        }
    };
    let toks = tokens_from_states(bytes, &states);
    let lex_ms = t_lex.elapsed().as_secs_f64() * 1000.0;

    // 2. Parsing
    let t_parse = Instant::now();
    let mut module = Parser::new(bytes, &toks).parse_module()?;
    let parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;

    // 3. IR Optimization
    let t_opt = Instant::now();
    if !no_opt {
        optimize_ir_module(&mut module);
    }
    let opt_ms = t_opt.elapsed().as_secs_f64() * 1000.0;

    // 4. Codegen
    let t_cg = Instant::now();
    let (codegen, backend_used, cg_verified) = match backend {
        Backend::Cpu => (codegen_module_cpu(&module, abi)?, "cpu".to_string(), false),
        Backend::Auto => {
            if let Some(ctx) = gpu_ctx {
                let cg = ctx.codegen_module_gpu(&module, abi)?;
                (cg, format!("gpu ({})", ctx.device_name), false)
            } else {
                (
                    codegen_module_cpu(&module, abi)?,
                    "cpu (auto-fallback)".to_string(),
                    false,
                )
            }
        }
        Backend::Gpu => {
            let ctx = gpu_ctx.ok_or_else(|| "GPU backend requested without active CUDA context".to_string())?;
            let cg = ctx.codegen_module_gpu(&module, abi)?;
            (cg, format!("gpu ({})", ctx.device_name), false)
        }
        Backend::Verify => {
            let ctx = gpu_ctx.ok_or_else(|| "verify backend requires active CUDA context".to_string())?;
            let gpu_cg = ctx.codegen_module_gpu(&module, abi)?;
            let cpu_cg = codegen_module_cpu(&module, abi)?;
            verify_codegen_parity(&gpu_cg, &cpu_cg)?;
            (
                gpu_cg,
                format!("verify [gpu ({}) == cpu]", ctx.device_name),
                true,
            )
        }
    };
    let codegen_ms = t_cg.elapsed().as_secs_f64() * 1000.0;
    let total_ms = preproc_ms + t_total.elapsed().as_secs_f64() * 1000.0;

    Ok(PipelineOutput {
        module,
        codegen,
        backend_used,
        verified: lex_verified && cg_verified,
        timings: CompileTimings {
            preproc_ms,
            lex_ms,
            parse_ms,
            opt_ms,
            codegen_ms,
            total_ms,
        },
    })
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

pub(crate) fn find_clangxx() -> Option<PathBuf> {
    if let Some(p) = find_in_path("clang++") {
        return Some(p);
    }
    #[cfg(windows)]
    {
        for p in [
            r"C:\Program Files\LLVM\bin\clang++.exe",
            r"O:\BuildTools\VS2022\VC\Tools\Llvm\x64\bin\clang++.exe",
        ] {
            let pb = PathBuf::from(p);
            if pb.is_file() {
                return Some(pb);
            }
        }
    }
    None
}

pub(crate) fn find_gxx() -> Option<PathBuf> {
    if let Some(p) = find_in_path("g++") {
        return Some(p);
    }
    #[cfg(windows)]
    {
        for p in [r"C:\msys64\mingw64\bin\g++.exe", r"C:\msys64\ucrt64\bin\g++.exe"] {
            let pb = PathBuf::from(p);
            if pb.is_file() {
                return Some(pb);
            }
        }
    }
    None
}

pub(crate) fn find_cmake() -> Option<PathBuf> {
    if let Some(p) = find_in_path("cmake") {
        return Some(p);
    }
    #[cfg(windows)]
    {
        let pb = PathBuf::from(r"C:\Program Files\CMake\bin\cmake.exe");
        if pb.is_file() {
            return Some(pb);
        }
    }
    None
}

/// RAII drop guard that cleans up temporary benchmark files even on early return/error.
struct TempFileGuard {
    paths: Vec<PathBuf>,
}

impl TempFileGuard {
    fn new() -> Self {
        Self { paths: Vec::new() }
    }

    fn track(&mut self, path: PathBuf) -> PathBuf {
        self.paths.push(path.clone());
        path
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        for p in &self.paths {
            let _ = fs::remove_file(p);
        }
    }
}

fn cmd_compile(args: &[String]) -> Result<(), String> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut emit = EmitFormat::host_default();
    let mut backend = Backend::Auto;
    let mut no_opt = false;

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-h" | "--help" => {
                print_compile_help();
                return Ok(());
            }
            "-o" | "--output" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing path after `-o`".to_string())?;
                output = Some(PathBuf::from(v));
            }
            "--emit" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value after `--emit`".to_string())?;
                emit = EmitFormat::parse(v)?;
            }
            "--backend" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value after `--backend`".to_string())?;
                backend = Backend::parse(v)?;
            }
            "--no-opt" => no_opt = true,
            _ if a.starts_with("--emit=") => {
                emit = EmitFormat::parse(&a["--emit=".len()..])?;
            }
            _ if a.starts_with("--backend=") => {
                backend = Backend::parse(&a["--backend=".len()..])?;
            }
            _ if a.starts_with("-o=") => {
                output = Some(PathBuf::from(&a["-o=".len()..]));
            }
            _ if a.starts_with('-') => {
                return Err(format!("unknown flag `{a}` for `gpucxx compile`"));
            }
            _ => {
                if input.is_some() {
                    return Err(format!("unexpected extra positional argument `{a}`"));
                }
                input = Some(PathBuf::from(a));
            }
        }
        i += 1;
    }

    let input_path = input.ok_or_else(|| {
        "missing input C++ file: `gpucxx compile <file.cpp> -o <out.obj>`".to_string()
    })?;
    let out_path = output.unwrap_or_else(|| {
        let mut p = input_path.clone();
        p.set_extension(emit.default_ext());
        p
    });

    let gpu_ctx = try_init_gpu(backend)?;

    let t_pp = Instant::now();
    let src = preprocess_file(&input_path)?;
    let preproc_ms = t_pp.elapsed().as_secs_f64() * 1000.0;

    let pipe = compile_preprocessed(
        &src,
        preproc_ms,
        emit.abi(),
        backend,
        no_opt,
        gpu_ctx.as_ref(),
    )?;

    let t_emit = Instant::now();
    let obj_bytes = match emit {
        EmitFormat::Coff => write_coff_x64(&pipe.codegen),
        EmitFormat::Elf => write_elf64_x86_64(&pipe.codegen),
    };
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create output dir `{}`: {e}", parent.display()))?;
        }
    }
    fs::write(&out_path, &obj_bytes)
        .map_err(|e| format!("failed to write `{}`: {e}", out_path.display()))?;
    let emit_ms = t_emit.elapsed().as_secs_f64() * 1000.0;

    println!(
        "gpucxx compile: {} -> {} ({}, backend={})",
        input_path.display(),
        out_path.display(),
        emit.as_str(),
        pipe.backend_used
    );
    println!(
        "  functions : {} | IR insts: {} | machine code: {} B | object: {} B",
        pipe.codegen.metas.len(),
        pipe.module.insts.len(),
        pipe.codegen.code.len(),
        obj_bytes.len()
    );
    println!(
        "  timings   : preproc={:.2}ms lex={:.2}ms parse={:.2}ms opt={:.2}ms codegen={:.2}ms emit={:.2}ms total={:.2}ms",
        pipe.timings.preproc_ms,
        pipe.timings.lex_ms,
        pipe.timings.parse_ms,
        pipe.timings.opt_ms,
        pipe.timings.codegen_ms,
        emit_ms,
        pipe.timings.total_ms + emit_ms
    );
    if pipe.verified {
        println!("  verify    : PASS (GPU == CPU bit-exact for lexer states & x86-64 codegen)");
    }

    Ok(())
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    let mut input: Option<PathBuf> = None;
    let mut fn_name: Option<String> = None;
    let mut fn_args: Vec<i64> = Vec::new();
    let mut backend = Backend::Auto;
    let mut no_opt = false;

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-h" | "--help" => {
                print_run_help();
                return Ok(());
            }
            "--fn" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing function name after `--fn`".to_string())?;
                fn_name = Some(v.clone());
            }
            "--arg" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing integer value after `--arg`".to_string())?;
                let parsed: i64 = v
                    .parse()
                    .map_err(|e| format!("invalid `--arg` integer `{v}`: {e}"))?;
                fn_args.push(parsed);
            }
            "--backend" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value after `--backend`".to_string())?;
                backend = Backend::parse(v)?;
            }
            "--no-opt" => no_opt = true,
            _ if a.starts_with("--fn=") => {
                fn_name = Some(a["--fn=".len()..].to_string());
            }
            _ if a.starts_with("--arg=") => {
                let v = &a["--arg=".len()..];
                let parsed: i64 = v
                    .parse()
                    .map_err(|e| format!("invalid `--arg` integer `{v}`: {e}"))?;
                fn_args.push(parsed);
            }
            _ if a.starts_with("--backend=") => {
                backend = Backend::parse(&a["--backend=".len()..])?;
            }
            _ if a.starts_with('-') => {
                return Err(format!("unknown flag `{a}` for `gpucxx run`"));
            }
            _ => {
                if input.is_some() {
                    return Err(format!("unexpected extra positional argument `{a}`"));
                }
                input = Some(PathBuf::from(a));
            }
        }
        i += 1;
    }

    let input_path = input
        .ok_or_else(|| "missing input C++ file: `gpucxx run <file.cpp> --fn <name>`".to_string())?;
    let target_fn =
        fn_name.ok_or_else(|| "missing `--fn <name>` for `gpucxx run`".to_string())?;

    let gpu_ctx = try_init_gpu(backend)?;

    let t_pp = Instant::now();
    let src = preprocess_file(&input_path)?;
    let preproc_ms = t_pp.elapsed().as_secs_f64() * 1000.0;

    let pipe = compile_preprocessed(
        &src,
        preproc_ms,
        TargetAbi::host_default(),
        backend,
        no_opt,
        gpu_ctx.as_ref(),
    )?;

    #[cfg(windows)]
    {
        let t_exec = Instant::now();
        let ret = gpucxx_codegen::jit_exec_i64(&pipe.codegen, &target_fn, &fn_args)?;
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
        println!(
            "gpucxx run: {}::{}{:?} => {} (backend={}, compile={:.2}ms, jit={:.3}ms)",
            input_path.display(),
            target_fn,
            fn_args,
            ret,
            pipe.backend_used,
            pipe.timings.total_ms,
            exec_ms
        );
        if pipe.verified {
            println!("  verify: PASS (GPU == CPU bit-exact)");
        }
        Ok(())
    }

    #[cfg(not(windows))]
    {
        let _ = (&pipe, &target_fn, &fn_args);
        Err(
            "in-memory JIT execution (`gpucxx run`) is currently supported on Windows x64 (Win64 ABI); \
             on Linux/macOS use `gpucxx compile <file.cpp> --emit elf -o out.o` and link with cc/clang++."
                .to_string(),
        )
    }
}

fn generate_bench_cpp(funcs: usize) -> String {
    let mut s = String::with_capacity(funcs * 145 + 64);
    s.push_str("#include <cstdint>\n\n");
    for idx in 0..funcs {
        let mul = ((idx % 7) + 1) as i64;
        let bias = ((idx % 13) + 1) as i64;
        s.push_str(&format!(
            "extern \"C\" int64_t f_{idx}(int64_t x) {{\n\
             \x20   int64_t acc = x + {bias};\n\
             \x20   for (int64_t i = 0; i < 4; ++i) {{\n\
             \x20       acc = acc + i * {mul} + 1;\n\
             \x20   }}\n\
             \x20   return acc;\n\
             }}\n\n"
        ));
    }
    s
}

struct BenchRow {
    label: String,
    compile_ms: f64,
    kloc_per_s: f64,
}

fn run_external_cxx_bench(
    compiler_path: &Path,
    opt_flag: &str,
    src_path: &Path,
    obj_path: &Path,
    loc: f64,
) -> Result<BenchRow, String> {
    let t0 = Instant::now();
    let status = Command::new(compiler_path)
        .arg("-std=c++17")
        .arg(opt_flag)
        .arg("-c")
        .arg("-o")
        .arg(obj_path)
        .arg(src_path)
        .output()
        .map_err(|e| format!("failed to launch `{}`: {e}", compiler_path.display()))?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    if !status.status.success() {
        let stderr = String::from_utf8_lossy(&status.stderr);
        return Err(format!(
            "`{}` {opt_flag} exited with {}: {}",
            compiler_path.display(),
            status.status,
            stderr.lines().take(3).collect::<Vec<_>>().join(" | ")
        ));
    }

    let kloc_per_s = if ms > 0.0 { loc / ms } else { 0.0 };
    let exe_name = compiler_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("cxx");
    Ok(BenchRow {
        label: format!("{exe_name} {opt_flag}"),
        compile_ms: ms,
        kloc_per_s,
    })
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut funcs: usize = 20_000;
    let mut backend = Backend::Auto;
    let mut compare_cxx = false;
    let mut no_opt = false;

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-h" | "--help" => {
                print_bench_help();
                return Ok(());
            }
            "--funcs" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing count after `--funcs`".to_string())?;
                funcs = v
                    .parse()
                    .map_err(|e| format!("invalid `--funcs` value `{v}`: {e}"))?;
            }
            "--backend" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value after `--backend`".to_string())?;
                backend = Backend::parse(v)?;
            }
            "--compare-cxx" => compare_cxx = true,
            "--no-opt" => no_opt = true,
            _ if a.starts_with("--funcs=") => {
                let v = &a["--funcs=".len()..];
                funcs = v
                    .parse()
                    .map_err(|e| format!("invalid `--funcs` value `{v}`: {e}"))?;
            }
            _ if a.starts_with("--backend=") => {
                backend = Backend::parse(&a["--backend=".len()..])?;
            }
            _ => return Err(format!("unknown argument `{a}` for `gpucxx bench`")),
        }
        i += 1;
    }

    if funcs == 0 {
        return Err("`--funcs` must be >= 1".to_string());
    }

    let gpu_ctx = try_init_gpu(backend)?;

    let t_gen = Instant::now();
    let raw_src = generate_bench_cpp(funcs);
    let gen_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
    let loc = raw_src.bytes().filter(|&b| b == b'\n').count() as f64;
    let src_mb = raw_src.len() as f64 / (1024.0 * 1024.0);

    let emit = EmitFormat::host_default();
    let t_pp = Instant::now();
    let preprocessed = preprocess_str(&raw_src, None)?;
    let preproc_ms = t_pp.elapsed().as_secs_f64() * 1000.0;

    let pipe = compile_preprocessed(
        &preprocessed,
        preproc_ms,
        emit.abi(),
        backend,
        no_opt,
        gpu_ctx.as_ref(),
    )?;

    let t_emit = Instant::now();
    let obj_bytes = match emit {
        EmitFormat::Coff => write_coff_x64(&pipe.codegen),
        EmitFormat::Elf => write_elf64_x86_64(&pipe.codegen),
    };
    let emit_ms = t_emit.elapsed().as_secs_f64() * 1000.0;
    let gpucxx_total_ms = pipe.timings.total_ms + emit_ms;
    let gpucxx_kloc_s = if gpucxx_total_ms > 0.0 {
        loc / gpucxx_total_ms
    } else {
        0.0
    };

    println!(
        "gpucxx bench: {} functions, {:.0} LOC ({:.2} MB generated in {:.1}ms)",
        funcs, loc, src_mb, gen_ms
    );
    println!(
        "  backend   : {} (requested={}, opt={})",
        pipe.backend_used,
        backend.as_str(),
        if no_opt { "off" } else { "on" }
    );
    println!(
        "  output    : {} funcs | {} IR insts | {} B code | {} B {}",
        pipe.codegen.metas.len(),
        pipe.module.insts.len(),
        pipe.codegen.code.len(),
        obj_bytes.len(),
        emit.as_str()
    );
    println!(
        "  stages    : preproc={:.2}ms lex={:.2}ms parse={:.2}ms opt={:.2}ms codegen={:.2}ms emit={:.2}ms",
        pipe.timings.preproc_ms,
        pipe.timings.lex_ms,
        pipe.timings.parse_ms,
        pipe.timings.opt_ms,
        pipe.timings.codegen_ms,
        emit_ms
    );
    let funcs_per_s = if gpucxx_total_ms > 0.0 {
        (funcs as f64) / (gpucxx_total_ms / 1000.0)
    } else {
        0.0
    };
    println!(
        "  total     : {:.2} ms | {:.1} kLOC/s | {:.0} funcs/s",
        gpucxx_total_ms, gpucxx_kloc_s, funcs_per_s
    );
    if pipe.verified {
        println!("  verify    : PASS (GPU == CPU bit-exact for lexer states & x86-64 codegen)");
    }

    if compare_cxx {
        let mut guard = TempFileGuard::new();
        let pid = std::process::id();
        let tmp_dir = env::temp_dir();
        let cpp_path = guard.track(tmp_dir.join(format!("gpucxx_bench_{pid}_{funcs}.cpp")));
        let obj_path = guard.track(tmp_dir.join(format!("gpucxx_bench_{pid}_{funcs}.o")));

        fs::write(&cpp_path, raw_src.as_bytes())
            .map_err(|e| format!("failed to write temp benchmark file `{}`: {e}", cpp_path.display()))?;

        let mut rows: Vec<BenchRow> = vec![BenchRow {
            label: format!("gpucxx ({})", pipe.backend_used),
            compile_ms: gpucxx_total_ms,
            kloc_per_s: gpucxx_kloc_s,
        }];

        let compilers: [(&str, Option<PathBuf>); 2] = [
            ("clang++", find_clangxx()),
            ("g++", find_gxx()),
        ];

        println!();
        for (name, found) in &compilers {
            match found {
                Some(path) => {
                    println!("  discovered {name}: {}", path.display());
                    for opt in ["-O0", "-O3"] {
                        match run_external_cxx_bench(path, opt, &cpp_path, &obj_path, loc) {
                            Ok(row) => rows.push(row),
                            Err(err) => eprintln!("  warning: {name} {opt} skipped: {err}"),
                        }
                    }
                }
                None => {
                    println!("  discovered {name}: not installed (skipped)");
                }
            }
        }

        println!();
        println!(
            "  {:<36} | {:>12} | {:>12} | {:>16}",
            "Compiler / Mode", "Compile ms", "kLOC/s", "gpucxx Speedup"
        );
        println!(
            "  {:-<36}-+-{:-<12}-+-{:-<12}-+-{:-<16}",
            "", "", "", ""
        );
        for (idx, row) in rows.iter().enumerate() {
            let speedup = if idx == 0 {
                "1.00x (baseline)".to_string()
            } else if gpucxx_total_ms > 0.0 {
                format!("{:.2}x", row.compile_ms / gpucxx_total_ms)
            } else {
                "-".to_string()
            };
            println!(
                "  {:<36} | {:>12.2} | {:>12.1} | {:>16}",
                row.label, row.compile_ms, row.kloc_per_s, speedup
            );
        }
    }

    Ok(())
}

fn is_cxx_source_ext(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "cpp" | "cc" | "cxx" | "c" | "hpp" | "h" | "hh" | "hxx"
    )
}

fn should_skip_dir(name: &str) -> bool {
    matches!(name, ".git" | "build" | "target")
}

fn collect_corpus_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory `{}`: {e}", dir.display()))?;
    for entry in entries {
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if should_skip_dir(name) {
                    continue;
                }
            }
            let _ = collect_corpus_files(&path, out);
        } else if ft.is_file() && is_cxx_source_ext(&path) {
            out.push(path);
        }
    }
    Ok(())
}

fn cmd_corpus(args: &[String]) -> Result<(), String> {
    let mut target_dir: Option<PathBuf> = None;
    let mut backend = Backend::Auto;

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-h" | "--help" => {
                print_corpus_help();
                return Ok(());
            }
            "--backend" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value after `--backend`".to_string())?;
                backend = Backend::parse(v)?;
            }
            _ if a.starts_with("--backend=") => {
                backend = Backend::parse(&a["--backend=".len()..])?;
            }
            _ if a.starts_with('-') => {
                return Err(format!("unknown flag `{a}` for `gpucxx corpus`"));
            }
            _ => {
                if target_dir.is_some() {
                    return Err(format!("unexpected extra positional argument `{a}`"));
                }
                target_dir = Some(PathBuf::from(a));
            }
        }
        i += 1;
    }

    let dir = target_dir
        .ok_or_else(|| "missing directory: `gpucxx corpus <dir> [--backend auto|gpu|cpu|verify]`".to_string())?;
    if !dir.is_dir() {
        return Err(format!("corpus path `{}` is not a directory", dir.display()));
    }

    let gpu_ctx = try_init_gpu(backend)?;

    let t_scan = Instant::now();
    let mut files = Vec::new();
    collect_corpus_files(&dir, &mut files)?;
    files.sort();

    if files.is_empty() {
        return Err(format!(
            "no C/C++ source or header files found under `{}`",
            dir.display()
        ));
    }

    let mut buf: Vec<u8> = Vec::new();
    let mut total_lines: u64 = 0;
    for path in &files {
        if let Ok(data) = fs::read(path) {
            total_lines += data.iter().filter(|&&b| b == b'\n').count() as u64 + 1;
            buf.extend_from_slice(&data);
            buf.push(b'\n');
        }
    }
    let io_ms = t_scan.elapsed().as_secs_f64() * 1000.0;

    let t_lex = Instant::now();
    let (stats, backend_used, verified) = match backend {
        Backend::Cpu => {
            let states = dfa_monoid_scan_states(&buf);
            let st = dfa_token_stats(&buf, &states);
            (st, "cpu".to_string(), false)
        }
        Backend::Auto => {
            if let Some(ctx) = gpu_ctx.as_ref() {
                let st = ctx.corpus_stats_only_gpu(&buf)?;
                (st, format!("gpu ({})", ctx.device_name), false)
            } else {
                let states = dfa_monoid_scan_states(&buf);
                let st = dfa_token_stats(&buf, &states);
                (st, "cpu (auto-fallback)".to_string(), false)
            }
        }
        Backend::Gpu => {
            let ctx = gpu_ctx
                .as_ref()
                .ok_or_else(|| "GPU backend requested without active CUDA context".to_string())?;
            let st = ctx.corpus_stats_only_gpu(&buf)?;
            (st, format!("gpu ({})", ctx.device_name), false)
        }
        Backend::Verify => {
            let ctx = gpu_ctx
                .as_ref()
                .ok_or_else(|| "verify backend requires active CUDA context".to_string())?;
            let (gpu_states, gpu_stats) = ctx.corpus_lex_and_count_gpu(&buf)?;
            let cpu_states = dfa_monoid_scan_states(&buf);
            verify_lex_states_parity(&gpu_states, &cpu_states)?;
            let cpu_stats = dfa_token_stats(&buf, &cpu_states);
            if gpu_stats != cpu_stats {
                return Err(format!(
                    "corpus verify stats mismatch: GPU={gpu_stats:?} != CPU={cpu_stats:?}"
                ));
            }
            (
                gpu_stats,
                format!("verify [gpu ({}) == cpu]", ctx.device_name),
                true,
            )
        }
    };
    let lex_s = t_lex.elapsed().as_secs_f64();
    let lex_ms = lex_s * 1000.0;
    let total_mb = buf.len() as f64 / (1024.0 * 1024.0);
    let mloc_per_s = if lex_s > 0.0 {
        (total_lines as f64 / 1_000_000.0) / lex_s
    } else {
        0.0
    };
    let mb_per_s = if lex_s > 0.0 { total_mb / lex_s } else { 0.0 };

    println!("gpucxx corpus: {} (backend={})", dir.display(), backend_used);
    println!(
        "  files     : {} | lines: {} | size: {:.2} MB (disk read: {:.1}ms)",
        files.len(),
        total_lines,
        total_mb,
        io_ms
    );
    println!(
        "  stats     : [total_tokens={}, class={}, struct={}, namespace={}]",
        stats[0], stats[1], stats[2], stats[3]
    );
    println!(
        "  speed     : {:.2} ms | {:.2} MLOC/s | {:.1} MB/s",
        lex_ms, mloc_per_s, mb_per_s
    );
    if verified {
        println!("  verify    : PASS (GPU == CPU bit-exact states & token stats)");
    }

    Ok(())
}

fn cmd_ll_compile(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        println!(
            "USAGE:\n  gpucxx ll-compile <file.ll> [--fn <name> --arg <i64> ...] [-o <out.obj>] [--emit coff|elf] [--backend auto|gpu|cpu|verify] [--no-opt]"
        );
        return Ok(());
    }
    let mut input: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut emit_fmt = EmitFormat::host_default();
    let mut backend = Backend::Auto;
    let mut no_opt = false;
    let mut fn_name: Option<String> = None;
    let mut fn_args: Vec<i64> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                out_path = Some(PathBuf::from(args.get(i).ok_or("missing value after -o")?));
            }
            "--emit" => {
                i += 1;
                emit_fmt = EmitFormat::parse(args.get(i).ok_or("missing value after --emit")?)?;
            }
            "--backend" => {
                i += 1;
                backend = Backend::parse(args.get(i).ok_or("missing value after --backend")?)?;
            }
            "--fn" => {
                i += 1;
                fn_name = Some(args.get(i).ok_or("missing value after --fn")?.clone());
            }
            "--arg" => {
                i += 1;
                let v: i64 = args
                    .get(i)
                    .ok_or("missing value after --arg")?
                    .parse()
                    .map_err(|_| "invalid integer for --arg")?;
                fn_args.push(v);
            }
            "--no-opt" => no_opt = true,
            other if !other.starts_with('-') && input.is_none() => input = Some(PathBuf::from(other)),
            other => return Err(format!("unknown argument `{other}` in `ll-compile`")),
        }
        i += 1;
    }

    let input = input.ok_or("missing input `.ll` file")?;
    let ll_text = fs::read_to_string(&input)
        .map_err(|e| format!("failed to read `{}`: {e}", input.display()))?;

    let t_parse = Instant::now();
    let (mut module, report) = gpucxx_llvm::parse_llvm_ir_with_report(&ll_text)?;
    if !no_opt {
        optimize_ir_module(&mut module);
    }
    let parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;

    let abi = if out_path.is_some() {
        emit_fmt.abi()
    } else {
        TargetAbi::host_default()
    };
    let gpu_ctx = try_init_gpu(backend)?;

    let t_cg = Instant::now();
    let (res, backend_used) = match backend {
        Backend::Cpu => (codegen_module_cpu(&module, abi)?, "cpu".to_string()),
        Backend::Auto => {
            if let Some(ctx) = gpu_ctx.as_ref() {
                (ctx.codegen_module_gpu(&module, abi)?, format!("gpu ({})", ctx.device_name))
            } else {
                (codegen_module_cpu(&module, abi)?, "cpu (auto-fallback)".to_string())
            }
        }
        Backend::Gpu => {
            let ctx = gpu_ctx.as_ref().ok_or("GPU backend requested without active CUDA context")?;
            (ctx.codegen_module_gpu(&module, abi)?, format!("gpu ({})", ctx.device_name))
        }
        Backend::Verify => {
            let ctx = gpu_ctx.as_ref().ok_or("verify backend requires active CUDA context")?;
            let g = ctx.codegen_module_gpu(&module, abi)?;
            let c = codegen_module_cpu(&module, abi)?;
            verify_codegen_parity(&g, &c)?;
            (g, format!("verify [gpu ({}) == cpu]", ctx.device_name))
        }
    };
    let cg_ms = t_cg.elapsed().as_secs_f64() * 1000.0;

    if let Some(ref out_p) = out_path {
        let obj = match emit_fmt {
            EmitFormat::Coff => write_coff_x64(&res),
            EmitFormat::Elf => write_elf64_x86_64(&res),
        };
        fs::write(out_p, &obj)
            .map_err(|e| format!("failed to write `{}`: {e}", out_p.display()))?;
        println!(
            "gpucxx ll-compile: {} -> {} | backend={} | funcs={}/{} | {} B .text ({} B {}) | ll_parse={:.2}ms codegen={:.2}ms",
            input.display(),
            out_p.display(),
            backend_used,
            report.imported_fns,
            report.total_fns,
            res.code.len(),
            obj.len(),
            emit_fmt.as_str(),
            parse_ms,
            cg_ms
        );
    }

    if let Some(ref target_fn) = fn_name {
        #[cfg(windows)]
        {
            let val = gpucxx_codegen::jit_exec_i64(&res, target_fn, &fn_args)?;
            println!(
                "gpucxx ll-compile: {}::{}({:?}) => {} (backend={}, funcs={}/{}, ll_parse={:.2}ms, codegen={:.2}ms)",
                input.display(),
                target_fn,
                fn_args,
                val,
                backend_used,
                report.imported_fns,
                report.total_fns,
                parse_ms,
                cg_ms
            );
        }
        #[cfg(not(windows))]
        {
            let _ = (target_fn, &fn_args);
            return Err("in-memory JIT execution is currently implemented on Windows x64".into());
        }
    } else if out_path.is_none() {
        println!(
            "gpucxx ll-compile: {} | backend={} | funcs={}/{} ({} B .text) | ll_parse={:.2}ms codegen={:.2}ms",
            input.display(),
            backend_used,
            report.imported_fns,
            report.total_fns,
            res.code.len(),
            parse_ms,
            cg_ms
        );
    }
    Ok(())
}

fn print_usage() {
    println!(
        "gpucxx {} — GPU-accelerated C++ compiler & CUDA x86-64 codegen backend\n\n\
         USAGE:\n\
         \x20 gpucxx compile     <file.cpp> -o <out.obj> [--emit coff|elf] [--backend auto|gpu|cpu|verify] [--no-opt]\n\
         \x20 gpucxx run         <file.cpp> --fn <name> [--arg <i64> ...] [--backend auto|gpu|cpu|verify] [--no-opt]\n\
         \x20 gpucxx ll-compile  <file.ll> [--fn <name> --arg <i64> ...] [-o <out.obj>] [--emit coff|elf] [--backend auto|gpu|cpu|verify]\n\
         \x20 gpucxx bench       [--funcs 20000] [--backend auto|gpu|cpu|verify] [--compare-cxx] [--no-opt]\n\
         \x20 gpucxx corpus      <dir> [--backend auto|gpu|cpu|verify]\n\
         \x20 gpucxx cmake-stats <summary.ndjson>\n\
         \x20 gpucxx wrap        <clang++|g++|cl.exe> <args...>   (or CMAKE_CXX_COMPILER_LAUNCHER=gpucxx)\n\
         \x20 gpucxx doctor\n",
        env!("CARGO_PKG_VERSION")
    );
}

fn print_compile_help() {
    println!(
        "USAGE:\n  gpucxx compile <file.cpp> -o <out.obj> [--emit coff|elf] [--backend auto|gpu|cpu|verify] [--no-opt]"
    );
}

fn print_run_help() {
    println!(
        "USAGE:\n  gpucxx run <file.cpp> --fn <name> [--arg <i64> ...] [--backend auto|gpu|cpu|verify] [--no-opt]"
    );
}

fn print_bench_help() {
    println!(
        "USAGE:\n  gpucxx bench [--funcs 20000] [--backend auto|gpu|cpu|verify] [--compare-cxx] [--no-opt]"
    );
}

fn print_corpus_help() {
    println!("USAGE:\n  gpucxx corpus <dir> [--backend auto|gpu|cpu|verify]");
}

fn dispatch(args: &[String]) -> Result<(), String> {
    let Some(cmd) = args.first() else {
        print_usage();
        return Ok(());
    };
    let rest = &args[1..];
    match cmd.as_str() {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" => {
            println!("gpucxx {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "compile" => cmd_compile(rest),
        "run" => cmd_run(rest),
        "ll-compile" => cmd_ll_compile(rest),
        "bench" => cmd_bench(rest),
        "corpus" => cmd_corpus(rest),
        "cmake-stats" => {
            let p = rest.first().ok_or("missing path to NDJSON summary log")?;
            wrapper::print_summary_log_report(Path::new(p))
        }
        "doctor" => doctor::run_doctor(),
        other => Err(format!(
            "unknown subcommand `{other}`. Run `gpucxx --help` for usage."
        )),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if let Some(first) = args.first() {
        if wrapper::is_cxx_compiler(first) {
            let code = wrapper::run_wrapper(first, &args[1..]);
            return ExitCode::from(code as u8);
        }
        if first == "wrap" {
            if args.len() < 2 {
                eprintln!("error: missing <compiler> path for `wrap`");
                return ExitCode::FAILURE;
            }
            let code = wrapper::run_wrapper(&args[1], &args[2..]);
            return ExitCode::from(code as u8);
        }
    }
    match dispatch(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
