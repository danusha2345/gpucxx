mod auto_pch;
mod daemon;
mod doctor;
mod make_fast;
mod wrapper;

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

use gpucxx_codegen::{
    codegen_module_cpu, optimize_ir_module, write_coff_x64, write_elf32_arm_thumb2,
    write_elf64_x86_64,
};
use gpucxx_cuda::GpuCompilerContext;
use gpucxx_frontend::Parser;
use gpucxx_ir::{
    CodeReloc, CodegenFuncMeta, CodegenResult, DataSymbol, IrModule, SymbolLinkage, TargetAbi,
};
use gpucxx_lexer::{dfa_monoid_scan_states, dfa_token_stats, tokens_from_states};
use gpucxx_preproc::{preprocess_file, preprocess_str};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GpuSelection {
    Auto,
    Count(usize),
}

impl GpuSelection {
    fn parse(s: &str) -> Result<Self, String> {
        let trimmed = s.trim();
        match trimmed.to_ascii_lowercase().as_str() {
            "auto" | "all" => Ok(Self::Auto),
            _ => {
                let n: usize = trimmed.parse().map_err(|_| {
                    format!("invalid --gpus `{s}` (expected: auto, all, or integer >= 1)")
                })?;
                if n == 0 {
                    return Err(format!(
                        "invalid --gpus `{s}` (expected: auto, all, or integer >= 1)"
                    ));
                }
                Ok(Self::Count(n))
            }
        }
    }

    fn from_env_or_auto() -> Result<Self, String> {
        match env::var("GPUCXX_GPUS") {
            Ok(val) if !val.trim().is_empty() => Self::parse(&val),
            _ => Ok(Self::Auto),
        }
    }

    fn resolve_count(self, detected: usize) -> usize {
        let cap = detected.max(1);
        match self {
            Self::Auto => cap,
            Self::Count(n) => n.clamp(1, cap),
        }
    }

    fn as_daemon_max_gpus(self) -> Option<usize> {
        match self {
            Self::Auto => None,
            Self::Count(n) => Some(n),
        }
    }
}

/// Format 1 or N CUDA device names into a compact human-readable label
/// (e.g. `NVIDIA GeForce RTX 3090` or `2x NVIDIA GeForce RTX 3090`).
pub(crate) fn format_gpu_device_label(names: &[String]) -> String {
    if names.is_empty() {
        return "unknown".to_string();
    }
    if names.len() == 1 {
        return names[0].clone();
    }
    let first = &names[0];
    if names.iter().all(|n| n == first) {
        format!("{}x {}", names.len(), first)
    } else {
        format!("{}x [{}]", names.len(), names.join(" + "))
    }
}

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
    ArmElf,
}

impl EmitFormat {
    fn host_default() -> Self {
        match TargetAbi::host_default() {
            TargetAbi::Win64 => Self::Coff,
            TargetAbi::SysV => Self::Elf,
            TargetAbi::ArmThumb2M => Self::ArmElf,
        }
    }

    fn parse_opt(s: &str) -> Result<Option<Self>, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(None),
            "coff" | "obj" | "win64" => Ok(Some(Self::Coff)),
            "elf" | "elf64" | "o" | "sysv" => Ok(Some(Self::Elf)),
            "arm-elf" | "thumb2" | "arm" | "elf32" => Ok(Some(Self::ArmElf)),
            other => Err(format!(
                "invalid --emit `{other}` (expected: auto, coff, elf, arm-elf)"
            )),
        }
    }

    fn abi(self) -> TargetAbi {
        match self {
            Self::Coff => TargetAbi::Win64,
            Self::Elf => TargetAbi::SysV,
            Self::ArmElf => TargetAbi::ArmThumb2M,
        }
    }

    fn default_ext(self) -> &'static str {
        match self {
            Self::Coff => "obj",
            Self::Elf | Self::ArmElf => "o",
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Coff => "coff",
            Self::Elf => "elf",
            Self::ArmElf => "arm-elf",
        }
    }
}

fn ll_text_is_arm_thumb2(ll_text: &str) -> bool {
    for line in ll_text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("target triple") {
            let rest = rest.trim_start();
            if let Some(rest) = rest.strip_prefix('=') {
                let triple = rest.trim().trim_matches('"').to_ascii_lowercase();
                if triple.starts_with("thumb") || triple.starts_with("arm") {
                    return true;
                }
            }
        }
    }
    false
}

/// Decode a 32-bit Thumb-2 `bl rel24` instruction `(hw1, hw2)` into its signed byte offset.
fn decode_thumb2_bl(hw1: u16, hw2: u16) -> Option<i32> {
    if (hw1 & 0xF800) != 0xF000 || (hw2 & 0xD000) != 0xD000 {
        return None;
    }
    let s = ((hw1 >> 10) & 1) as u32;
    let j1 = ((hw2 >> 13) & 1) as u32;
    let j2 = ((hw2 >> 11) & 1) as u32;
    let i1 = (!(j1 ^ s)) & 1;
    let i2 = (!(j2 ^ s)) & 1;
    let imm10 = (hw1 & 0x3FF) as u32;
    let imm11 = (hw2 & 0x7FF) as u32;
    let u = (s << 24) | (i1 << 23) | (i2 << 22) | (imm10 << 12) | (imm11 << 1);
    Some(((u as i32) << 7) >> 7)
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

fn normalize_relocs_for_parity(
    res: &CodegenResult,
    side: &str,
) -> Result<Vec<(usize, u32, u32, u32)>, String> {
    let mut out = Vec::with_capacity(res.relocs.len());
    for (ri, r) in res.relocs.iter().enumerate() {
        let found = res.metas.iter().enumerate().find(|(_, m)| {
            let start = m.code_offset;
            let end = start.saturating_add(m.code_len);
            r.code_offset >= start && r.code_offset < end
        });
        let Some((func_idx, meta)) = found else {
            return Err(format!(
                "codegen verify: {side} reloc #{ri} at code_offset={} does not fall inside any function span",
                r.code_offset
            ));
        };
        if res.abi == TargetAbi::ArmThumb2M && (r.symbol_idx & 0x8000_0000) != 0 {
            let target_func = (r.symbol_idx & 0x7FFF_FFFF) as usize;
            if target_func >= res.metas.len() {
                return Err(format!(
                    "codegen verify: {side} intra-module Thumb-2 reloc #{ri} target func #{target_func} out of bounds (metas len={})",
                    res.metas.len()
                ));
            }
        } else if (r.symbol_idx as usize) >= res.extern_symbols.len() {
            return Err(format!(
                "codegen verify: {side} reloc #{ri} symbol_idx={} out of bounds (extern_symbols len={})",
                r.symbol_idx,
                res.extern_symbols.len()
            ));
        }
        out.push((
            func_idx,
            r.code_offset - meta.code_offset,
            r.symbol_idx,
            r.kind,
        ));
    }
    out.sort_unstable();
    Ok(out)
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
    for idx in 0..gpu.metas.len() {
        let glk = gpu
            .func_linkages
            .get(idx)
            .copied()
            .unwrap_or(SymbolLinkage::External);
        let clk = cpu
            .func_linkages
            .get(idx)
            .copied()
            .unwrap_or(SymbolLinkage::External);
        if glk != clk {
            return Err(format!(
                "codegen verify mismatch: func_linkages[{idx}] differ (GPU={glk:?} != CPU={clk:?})"
            ));
        }
    }
    if gpu.extern_symbols != cpu.extern_symbols {
        return Err(format!(
            "codegen verify mismatch: extern_symbols differ (GPU={:?} != CPU={:?})",
            gpu.extern_symbols, cpu.extern_symbols
        ));
    }
    if gpu.data_symbols != cpu.data_symbols {
        return Err(format!(
            "codegen verify mismatch: data_symbols differ (GPU len={} != CPU len={})",
            gpu.data_symbols.len(),
            cpu.data_symbols.len()
        ));
    }
    if gpu.relocs.len() != cpu.relocs.len() {
        return Err(format!(
            "codegen verify mismatch: {} relocs (GPU) != {} relocs (CPU)",
            gpu.relocs.len(),
            cpu.relocs.len()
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
            // Compare byte-by-byte, allowing valid intra-module direct call displacement
            // differences (`call rel32` on x86-64, 4-byte `bl rel24` on ARM Thumb-2)
            // solely when GPU (strided layout) and CPU (packed layout) resolve to the
            // EXACT same intra-module callee function index.
            let mut j = 0usize;
            while j < g_bytes.len() {
                if g_bytes[j] == c_bytes[j] {
                    j += 1;
                    continue;
                }
                if gpu.abi == TargetAbi::ArmThumb2M {
                    let mut matched_bl = false;
                    let base_hw = j & !1;
                    for cand in [base_hw, base_hw.saturating_sub(2)] {
                        if j >= cand && j < cand + 4 && cand + 4 <= g_bytes.len() {
                            let g_hw1 = u16::from_le_bytes([g_bytes[cand], g_bytes[cand + 1]]);
                            let g_hw2 = u16::from_le_bytes([g_bytes[cand + 2], g_bytes[cand + 3]]);
                            let c_hw1 = u16::from_le_bytes([c_bytes[cand], c_bytes[cand + 1]]);
                            let c_hw2 = u16::from_le_bytes([c_bytes[cand + 2], c_bytes[cand + 3]]);
                            if let (Some(g_rel), Some(c_rel)) =
                                (decode_thumb2_bl(g_hw1, g_hw2), decode_thumb2_bl(c_hw1, c_hw2))
                            {
                                let g_target =
                                    (gm.code_offset as i64) + (cand as i64) + 4 + (g_rel as i64);
                                let c_target =
                                    (cm.code_offset as i64) + (cand as i64) + 4 + (c_rel as i64);
                                let same_callee =
                                    gpu.metas.iter().zip(cpu.metas.iter()).any(|(gtm, ctm)| {
                                        (gtm.code_offset as i64) == g_target
                                            && (ctm.code_offset as i64) == c_target
                                    });
                                if same_callee {
                                    j = cand + 4;
                                    matched_bl = true;
                                    break;
                                }
                            }
                        }
                    }
                    if matched_bl {
                        continue;
                    }
                } else {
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
                }
                return Err(format!(
                    "codegen verify byte mismatch in `{name}` (#{idx}) at byte +{j}: \
                     GPU=0x{:02x} != CPU=0x{:02x}",
                    g_bytes[j], c_bytes[j]
                ));
            }
        }
    }
    if !gpu.relocs.is_empty() {
        let gpu_relocs = normalize_relocs_for_parity(gpu, "GPU")?;
        let cpu_relocs = normalize_relocs_for_parity(cpu, "CPU")?;
        if gpu_relocs != cpu_relocs {
            let pos = gpu_relocs
                .iter()
                .zip(cpu_relocs.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            return Err(format!(
                "codegen verify reloc mismatch at #{pos}: GPU={:?} != CPU={:?}",
                gpu_relocs[pos], cpu_relocs[pos]
            ));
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
                        func_linkages: codegen.func_linkages.clone(),
                        funcs: Vec::new(),
                        insts: Vec::new(),
                        extern_symbols: codegen.extern_symbols.clone(),
                        data_symbols: codegen.data_symbols.clone(),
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
    let mut emit_opt: Option<EmitFormat> = None;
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
                emit_opt = EmitFormat::parse_opt(v)?;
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
                emit_opt = EmitFormat::parse_opt(&a["--emit=".len()..])?;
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

    let emit = emit_opt.unwrap_or_else(EmitFormat::host_default);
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
        EmitFormat::ArmElf => write_elf32_arm_thumb2(&pipe.codegen),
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

fn generate_bench_cpp_range(start_idx: usize, end_idx: usize) -> String {
    let count = end_idx.saturating_sub(start_idx);
    let mut s = String::with_capacity(count * 145 + 64);
    s.push_str("#include <cstdint>\n\n");
    for idx in start_idx..end_idx {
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

fn generate_bench_cpp(funcs: usize) -> String {
    generate_bench_cpp_range(0, funcs)
}

/// Partition `0..total_funcs` into `num_shards` contiguous balanced `[start, end)` ranges.
fn split_func_ranges(total_funcs: usize, num_shards: usize) -> Vec<(usize, usize)> {
    if total_funcs == 0 {
        return Vec::new();
    }
    let n = num_shards.max(1).min(total_funcs);
    let base = total_funcs / n;
    let rem = total_funcs % n;
    let mut ranges = Vec::with_capacity(n);
    let mut cur = 0usize;
    for i in 0..n {
        let len = base + usize::from(i < rem);
        ranges.push((cur, cur + len));
        cur += len;
    }
    ranges
}

/// Merge multiple sharded `CodegenResult`s into one unified `CodegenResult`, keeping
/// each shard's base offset 16-byte aligned and preserving exact function order,
/// deduplicated `extern_symbols`/`data_symbols`, and offset-shifted `relocs`.
fn merge_codegen_results(
    shards: Vec<CodegenResult>,
    abi: TargetAbi,
) -> Result<CodegenResult, String> {
    let total_funcs: usize = shards.iter().map(|s| s.metas.len()).sum();
    let total_code_cap: usize = shards.iter().map(|s| s.code.len() + 16).sum();
    let total_relocs: usize = shards.iter().map(|s| s.relocs.len()).sum();
    let mut func_names = Vec::with_capacity(total_funcs);
    let mut func_linkages = Vec::with_capacity(total_funcs);
    let mut metas: Vec<CodegenFuncMeta> = Vec::with_capacity(total_funcs);
    let mut code = Vec::with_capacity(total_code_cap);
    let mut extern_symbols: Vec<String> = Vec::new();
    let mut extern_index: HashMap<String, u32> = HashMap::new();
    let mut data_symbols: Vec<DataSymbol> = Vec::new();
    let mut data_index: HashMap<String, usize> = HashMap::new();
    let mut relocs: Vec<CodeReloc> = Vec::with_capacity(total_relocs);

    for shard in shards {
        if shard.abi != abi {
            return Err(format!(
                "cannot merge codegen shard with mismatched ABI {:?} != {:?}",
                shard.abi, abi
            ));
        }
        // Align shard base offset (4B for ARM Thumb-2, 16B for x86-64).
        if abi == TargetAbi::ArmThumb2M {
            let pad = (4 - (code.len() % 4)) % 4;
            if pad > 0 {
                code.resize(code.len() + pad, 0x00);
            }
        } else {
            let pad = (16 - (code.len() % 16)) % 16;
            if pad > 0 {
                code.resize(code.len() + pad, 0x90);
            }
        }
        let base_offset = u32::try_from(code.len())
            .map_err(|_| "merged machine code size exceeds u32::MAX".to_string())?;
        for idx in 0..shard.metas.len() {
            let lk = shard
                .func_linkages
                .get(idx)
                .copied()
                .unwrap_or(SymbolLinkage::External);
            func_linkages.push(lk);
        }
        func_names.extend(shard.func_names);
        for mut m in shard.metas {
            m.code_offset = base_offset
                .checked_add(m.code_offset)
                .ok_or_else(|| "merged function code_offset overflow".to_string())?;
            metas.push(m);
        }
        code.extend_from_slice(&shard.code);

        let mut sym_remap = Vec::with_capacity(shard.extern_symbols.len());
        for sym in shard.extern_symbols {
            let mapped = if let Some(&existing) = extern_index.get(&sym) {
                existing
            } else {
                let next_idx = u32::try_from(extern_symbols.len())
                    .map_err(|_| "merged extern_symbols count exceeds u32::MAX".to_string())?;
                extern_index.insert(sym.clone(), next_idx);
                extern_symbols.push(sym);
                next_idx
            };
            sym_remap.push(mapped);
        }

        for ds in shard.data_symbols {
            if let Some(&existing_idx) = data_index.get(&ds.name) {
                if data_symbols[existing_idx].bytes != ds.bytes
                    || data_symbols[existing_idx].writable != ds.writable
                    || data_symbols[existing_idx].relocs != ds.relocs
                {
                    return Err(format!(
                        "cannot merge conflicting data_symbol `{}` with different bytes, mutability, or relocs",
                        ds.name
                    ));
                }
                data_symbols[existing_idx].align = data_symbols[existing_idx].align.max(ds.align);
            } else {
                let next_idx = data_symbols.len();
                data_index.insert(ds.name.clone(), next_idx);
                data_symbols.push(ds);
            }
        }

        for r in shard.relocs {
            let code_offset = base_offset
                .checked_add(r.code_offset)
                .ok_or_else(|| "merged reloc code_offset overflow".to_string())?;
            let symbol_idx = *sym_remap.get(r.symbol_idx as usize).ok_or_else(|| {
                format!(
                    "shard reloc symbol_idx {} out of bounds (len={})",
                    r.symbol_idx,
                    sym_remap.len()
                )
            })?;
            relocs.push(CodeReloc {
                code_offset,
                symbol_idx,
                kind: r.kind,
            });
        }
    }

    Ok(CodegenResult {
        abi,
        func_names,
        func_linkages,
        metas,
        code,
        extern_symbols,
        data_symbols,
        relocs,
    })
}

/// Partition whole file byte buffers into `num_buckets` balanced concatenated byte buckets
/// while strictly preserving original contiguous file order (so multi-GPU token counts stay
/// 100% identical to single-GPU and CPU even when real-world C++ headers contain `#if 0`
/// raw-string/comment artifacts).
fn partition_corpus_buckets(file_blobs: Vec<Vec<u8>>, num_buckets: usize) -> Vec<Vec<u8>> {
    if file_blobs.is_empty() {
        return Vec::new();
    }
    let k = num_buckets.max(1).min(file_blobs.len());
    let total: usize = file_blobs.iter().map(|b| b.len() + 1).sum();
    if k == 1 {
        let mut merged = Vec::with_capacity(total);
        for blob in file_blobs {
            merged.extend_from_slice(&blob);
            merged.push(b'\n');
        }
        return vec![merged];
    }

    let n = file_blobs.len();
    let mut buckets = Vec::with_capacity(k);
    let mut cur = 0usize;
    let mut remaining_bytes = total;
    for b in 0..k {
        let buckets_left = k - b;
        let target = remaining_bytes / buckets_left;
        let max_end = n - (buckets_left - 1);
        let mut acc = 0usize;
        let start = cur;
        while cur < max_end {
            let sz = file_blobs[cur].len() + 1;
            if b + 1 < k && cur > start && acc + sz > target && acc >= (target / 2) {
                break;
            }
            acc += sz;
            cur += 1;
            if b + 1 < k && acc >= target {
                break;
            }
        }
        if b + 1 == k {
            while cur < n {
                acc += file_blobs[cur].len() + 1;
                cur += 1;
            }
        }
        remaining_bytes = remaining_bytes.saturating_sub(acc);
        let mut buf = Vec::with_capacity(acc);
        for blob in &file_blobs[start..cur] {
            buf.extend_from_slice(blob);
            buf.push(b'\n');
        }
        buckets.push(buf);
    }
    buckets
}

struct MultiGpuBenchOutcome {
    pipe: PipelineOutput,
}

fn run_bench_multi_gpu(
    kernel_path: &Path,
    shard_sources: Vec<String>,
    abi: TargetAbi,
) -> Result<Option<MultiGpuBenchOutcome>, String> {
    let n_gpus = shard_sources.len();
    let ready_barrier = Arc::new(Barrier::new(n_gpus + 1));
    let start_barrier = Arc::new(Barrier::new(n_gpus + 1));
    let done_barrier = Arc::new(Barrier::new(n_gpus + 1));
    let init_failed = Arc::new(AtomicBool::new(false));

    struct WorkerBenchOut {
        device_name: String,
        preproc_ms: f64,
        lex_ms: f64,
        parse_ms: f64,
        codegen_ms: f64,
        codegen: Option<CodegenResult>,
    }

    let mut handles = Vec::with_capacity(n_gpus);
    for (dev_idx, shard_src) in shard_sources.into_iter().enumerate() {
        let kp = kernel_path.to_path_buf();
        let ready = Arc::clone(&ready_barrier);
        let start = Arc::clone(&start_barrier);
        let done = Arc::clone(&done_barrier);
        let failed = Arc::clone(&init_failed);

        let handle = thread::Builder::new()
            .name(format!("gpucxx-bench-gpu-{dev_idx}"))
            .spawn(move || -> Result<WorkerBenchOut, String> {
                let ctx_res = GpuCompilerContext::try_new_on_device(&kp, dev_idx as i32);
                if ctx_res.is_err() {
                    failed.store(true, Ordering::Release);
                }
                ready.wait();
                if failed.load(Ordering::Acquire) {
                    return match ctx_res {
                        Err(e) => Err(e),
                        Ok(_) => Err("aborted due to sibling GPU init failure".to_string()),
                    };
                }
                let ctx = ctx_res.unwrap();
                let device_name = ctx.device_name.clone();

                start.wait();
                let work_res = (|| -> Result<WorkerBenchOut, String> {
                    let t_pp = Instant::now();
                    let preprocessed = preprocess_str(&shard_src, None)?;
                    let preproc_ms = t_pp.elapsed().as_secs_f64() * 1000.0;

                    match ctx.compile_source_gpu_e2e(preprocessed.as_bytes(), abi)? {
                        Some((codegen, lex_ms, parse_ms, codegen_ms)) => Ok(WorkerBenchOut {
                            device_name,
                            preproc_ms,
                            lex_ms,
                            parse_ms,
                            codegen_ms,
                            codegen: Some(codegen),
                        }),
                        None => Ok(WorkerBenchOut {
                            device_name,
                            preproc_ms,
                            lex_ms: 0.0,
                            parse_ms: 0.0,
                            codegen_ms: 0.0,
                            codegen: None,
                        }),
                    }
                })();
                done.wait();
                work_res
            })
            .map_err(|e| format!("failed to spawn bench GPU worker {dev_idx}: {e}"))?;
        handles.push(handle);
    }

    ready_barrier.wait();
    if init_failed.load(Ordering::Acquire) {
        let mut first_err = None;
        for h in handles {
            if let Ok(Err(e)) = h.join() {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
        return Err(first_err.unwrap_or_else(|| "multi-GPU CUDA initialization failed".to_string()));
    }

    let t_compile = Instant::now();
    start_barrier.wait();
    done_barrier.wait();
    let parallel_wall_ms = t_compile.elapsed().as_secs_f64() * 1000.0;

    let mut device_names = Vec::with_capacity(n_gpus);
    let mut shards = Vec::with_capacity(n_gpus);
    let mut max_pp = 0.0f64;
    let mut max_lex = 0.0f64;
    let mut max_parse = 0.0f64;
    let mut max_cg = 0.0f64;
    let mut all_e2e = true;

    for h in handles {
        let out = h
            .join()
            .map_err(|_| "bench GPU worker thread panicked".to_string())??;
        device_names.push(out.device_name);
        max_pp = max_pp.max(out.preproc_ms);
        max_lex = max_lex.max(out.lex_ms);
        max_parse = max_parse.max(out.parse_ms);
        max_cg = max_cg.max(out.codegen_ms);
        match out.codegen {
            Some(cg) => shards.push(cg),
            None => all_e2e = false,
        }
    }

    if !all_e2e {
        return Ok(None);
    }

    let t_merge = Instant::now();
    let merged = merge_codegen_results(shards, abi)?;
    let merge_ms = t_merge.elapsed().as_secs_f64() * 1000.0;
    let total_ms = parallel_wall_ms + merge_ms;
    let dev_label = format_gpu_device_label(&device_names);

    Ok(Some(MultiGpuBenchOutcome {
        pipe: PipelineOutput {
            module: IrModule {
                func_names: merged.func_names.clone(),
                func_linkages: merged.func_linkages.clone(),
                funcs: Vec::new(),
                insts: Vec::new(),
                extern_symbols: merged.extern_symbols.clone(),
                data_symbols: merged.data_symbols.clone(),
            },
            codegen: merged,
            backend_used: format!("gpu ({dev_label}) [100% VRAM E2E]"),
            verified: false,
            timings: CompileTimings {
                preproc_ms: max_pp,
                lex_ms: max_lex,
                parse_ms: max_parse,
                opt_ms: 0.0,
                codegen_ms: max_cg,
                total_ms,
            },
        },
    }))
}

fn run_corpus_multi_gpu(
    kernel_path: &Path,
    buckets: Vec<Vec<u8>>,
) -> Result<([u64; 4], String, f64), String> {
    let n_gpus = buckets.len();
    let ready_barrier = Arc::new(Barrier::new(n_gpus + 1));
    let start_barrier = Arc::new(Barrier::new(n_gpus + 1));
    let done_barrier = Arc::new(Barrier::new(n_gpus + 1));
    let init_failed = Arc::new(AtomicBool::new(false));

    let mut handles = Vec::with_capacity(n_gpus);
    for (dev_idx, bucket) in buckets.into_iter().enumerate() {
        let kp = kernel_path.to_path_buf();
        let ready = Arc::clone(&ready_barrier);
        let start = Arc::clone(&start_barrier);
        let done = Arc::clone(&done_barrier);
        let failed = Arc::clone(&init_failed);

        let handle = thread::Builder::new()
            .name(format!("gpucxx-corpus-gpu-{dev_idx}"))
            .spawn(move || -> Result<(String, [u64; 4]), String> {
                let ctx_res = GpuCompilerContext::try_new_on_device(&kp, dev_idx as i32);
                if ctx_res.is_err() {
                    failed.store(true, Ordering::Release);
                }
                ready.wait();
                if failed.load(Ordering::Acquire) {
                    return match ctx_res {
                        Err(e) => Err(e),
                        Ok(_) => Err("aborted due to sibling GPU init failure".to_string()),
                    };
                }
                let ctx = ctx_res.unwrap();
                let device_name = ctx.device_name.clone();

                start.wait();
                let stats_res = ctx.corpus_stats_only_gpu(&bucket);
                done.wait();
                stats_res.map(|st| (device_name, st))
            })
            .map_err(|e| format!("failed to spawn corpus GPU worker {dev_idx}: {e}"))?;
        handles.push(handle);
    }

    ready_barrier.wait();
    if init_failed.load(Ordering::Acquire) {
        let mut first_err = None;
        for h in handles {
            if let Ok(Err(e)) = h.join() {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
        return Err(first_err.unwrap_or_else(|| "multi-GPU CUDA initialization failed".to_string()));
    }

    let t_lex = Instant::now();
    start_barrier.wait();
    done_barrier.wait();
    let lex_s = t_lex.elapsed().as_secs_f64();

    let mut device_names = Vec::with_capacity(n_gpus);
    let mut total_stats = [0u64; 4];
    for h in handles {
        let (dev_name, st) = h
            .join()
            .map_err(|_| "corpus GPU worker thread panicked".to_string())??;
        device_names.push(dev_name);
        for k in 0..4 {
            total_stats[k] += st[k];
        }
    }

    let backend_used = format!("gpu ({})", format_gpu_device_label(&device_names));
    Ok((total_stats, backend_used, lex_s))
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
    let mut gpus_arg: Option<GpuSelection> = None;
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
            "--gpus" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value after `--gpus`".to_string())?;
                gpus_arg = Some(GpuSelection::parse(v)?);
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
            _ if a.starts_with("--gpus=") => {
                gpus_arg = Some(GpuSelection::parse(&a["--gpus=".len()..])?);
            }
            _ => return Err(format!("unknown argument `{a}` for `gpucxx bench`")),
        }
        i += 1;
    }

    if funcs == 0 {
        return Err("`--funcs` must be >= 1".to_string());
    }

    let gpus_sel = match gpus_arg {
        Some(sel) => sel,
        None => GpuSelection::from_env_or_auto()?,
    };
    let detected_gpus = if matches!(backend, Backend::Auto | Backend::Gpu) {
        GpuCompilerContext::device_count()
    } else {
        0
    };
    let num_gpus = gpus_sel.resolve_count(detected_gpus);
    let kernel_path = find_kernel_binary();
    let emit = EmitFormat::host_default();

    let use_multi_gpu = matches!(backend, Backend::Auto | Backend::Gpu)
        && !no_opt
        && kernel_path.is_some()
        && num_gpus > 1
        && funcs >= num_gpus * 2;

    let (pipe, loc, src_mb, gen_ms, raw_src_opt) = if use_multi_gpu {
        let kp = kernel_path.as_ref().unwrap();
        let t_gen = Instant::now();
        let ranges = split_func_ranges(funcs, num_gpus);
        let shard_sources: Vec<String> = ranges
            .iter()
            .map(|&(s, e)| generate_bench_cpp_range(s, e))
            .collect();
        let gen_ms = t_gen.elapsed().as_secs_f64() * 1000.0;

        let header_extra_lines = (shard_sources.len().saturating_sub(1)) * 2;
        let shard_lines: usize = shard_sources
            .iter()
            .map(|s| s.bytes().filter(|&b| b == b'\n').count())
            .sum();
        let loc = shard_lines.saturating_sub(header_extra_lines) as f64;
        let header_extra_bytes =
            (shard_sources.len().saturating_sub(1)) * "#include <cstdint>\n\n".len();
        let shard_bytes: usize = shard_sources.iter().map(|s| s.len()).sum();
        let src_mb = shard_bytes.saturating_sub(header_extra_bytes) as f64 / (1024.0 * 1024.0);

        match run_bench_multi_gpu(kp, shard_sources, emit.abi()) {
            Ok(Some(outcome)) => (outcome.pipe, loc, src_mb, gen_ms, None),
            Ok(None) => {
                // E2E returned None (fallback to single-GPU / CPU pipeline).
                let gpu_ctx = try_init_gpu(backend)?;
                let raw_src = generate_bench_cpp(funcs);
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
                (pipe, loc, src_mb, gen_ms, Some(raw_src))
            }
            Err(err) => {
                if backend == Backend::Gpu {
                    return Err(err);
                }
                // Auto fallback if multi-GPU init failed.
                let gpu_ctx = try_init_gpu(backend)?;
                let raw_src = generate_bench_cpp(funcs);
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
                (pipe, loc, src_mb, gen_ms, Some(raw_src))
            }
        }
    } else {
        let gpu_ctx = try_init_gpu(backend)?;

        let t_gen = Instant::now();
        let raw_src = generate_bench_cpp(funcs);
        let gen_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
        let loc = raw_src.bytes().filter(|&b| b == b'\n').count() as f64;
        let src_mb = raw_src.len() as f64 / (1024.0 * 1024.0);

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
        (pipe, loc, src_mb, gen_ms, Some(raw_src))
    };

    let t_emit = Instant::now();
    let obj_bytes = match emit {
        EmitFormat::Coff => write_coff_x64(&pipe.codegen),
        EmitFormat::Elf => write_elf64_x86_64(&pipe.codegen),
        EmitFormat::ArmElf => write_elf32_arm_thumb2(&pipe.codegen),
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

        let raw_src = raw_src_opt.unwrap_or_else(|| generate_bench_cpp(funcs));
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

/// Read all corpus files in parallel across a bounded `std::thread::scope` worker pool
/// and concatenate them in exact sorted `paths` order (with a trailing `\n` per file).
/// Returns `(concat_bytes, total_lines, files_read)`.
fn read_corpus_concat_parallel(paths: &[PathBuf]) -> (Vec<u8>, u64, usize) {
    if paths.is_empty() {
        return (Vec::new(), 0, 0);
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .min(paths.len().max(1));

    if threads <= 1 {
        let mut buf = Vec::new();
        let mut total_lines = 0u64;
        let mut files_read = 0usize;
        for path in paths {
            if let Ok(data) = fs::read(path) {
                total_lines += data.iter().filter(|&&b| b == b'\n').count() as u64 + 1;
                buf.extend_from_slice(&data);
                buf.push(b'\n');
                files_read += 1;
            }
        }
        return (buf, total_lines, files_read);
    }

    let ranges = split_func_ranges(paths.len(), threads);
    let mut chunks: Vec<(Vec<u8>, u64, usize)> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(ranges.len());
        for (start, end) in ranges {
            let slice = &paths[start..end];
            handles.push(s.spawn(move || {
                let mut local_buf = Vec::new();
                let mut local_lines = 0u64;
                let mut local_files = 0usize;
                for path in slice {
                    if let Ok(data) = fs::read(path) {
                        local_lines += data.iter().filter(|&&b| b == b'\n').count() as u64 + 1;
                        local_buf.extend_from_slice(&data);
                        local_buf.push(b'\n');
                        local_files += 1;
                    }
                }
                (local_buf, local_lines, local_files)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("corpus reader thread panicked"))
            .collect()
    });

    if chunks.len() == 1 {
        return chunks.pop().unwrap();
    }

    let total_bytes: usize = chunks.iter().map(|(b, _, _)| b.len()).sum();
    let mut merged = Vec::with_capacity(total_bytes);
    let mut total_lines = 0u64;
    let mut files_read = 0usize;
    for (chunk_buf, lines, files) in chunks {
        merged.extend_from_slice(&chunk_buf);
        total_lines += lines;
        files_read += files;
    }
    (merged, total_lines, files_read)
}

/// Read all corpus files as individual byte blobs in parallel across `std::thread::scope`,
/// preserving exact sorted `paths` order. Returns `(file_blobs, total_lines, total_bytes)`.
fn read_corpus_blobs_parallel(paths: &[PathBuf]) -> (Vec<Vec<u8>>, u64, usize) {
    if paths.is_empty() {
        return (Vec::new(), 0, 0);
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .min(paths.len().max(1));

    if threads <= 1 {
        let mut blobs = Vec::with_capacity(paths.len());
        let mut total_lines = 0u64;
        let mut total_bytes = 0usize;
        for path in paths {
            if let Ok(data) = fs::read(path) {
                total_lines += data.iter().filter(|&&b| b == b'\n').count() as u64 + 1;
                total_bytes += data.len() + 1;
                blobs.push(data);
            }
        }
        return (blobs, total_lines, total_bytes);
    }

    let ranges = split_func_ranges(paths.len(), threads);
    let chunks: Vec<(Vec<Vec<u8>>, u64, usize)> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(ranges.len());
        for (start, end) in ranges {
            let slice = &paths[start..end];
            handles.push(s.spawn(move || {
                let mut local_blobs = Vec::with_capacity(slice.len());
                let mut local_lines = 0u64;
                let mut local_bytes = 0usize;
                for path in slice {
                    if let Ok(data) = fs::read(path) {
                        local_lines += data.iter().filter(|&&b| b == b'\n').count() as u64 + 1;
                        local_bytes += data.len() + 1;
                        local_blobs.push(data);
                    }
                }
                (local_blobs, local_lines, local_bytes)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("corpus blob reader thread panicked"))
            .collect()
    });

    let total_blobs: usize = chunks.iter().map(|(b, _, _)| b.len()).sum();
    let mut blobs = Vec::with_capacity(total_blobs);
    let mut total_lines = 0u64;
    let mut total_bytes = 0usize;
    for (local_blobs, lines, bytes) in chunks {
        blobs.extend(local_blobs);
        total_lines += lines;
        total_bytes += bytes;
    }
    (blobs, total_lines, total_bytes)
}

fn cmd_corpus(args: &[String]) -> Result<(), String> {
    let mut target_dir: Option<PathBuf> = None;
    let mut backend = Backend::Auto;
    let mut gpus_arg: Option<GpuSelection> = None;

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
            "--gpus" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value after `--gpus`".to_string())?;
                gpus_arg = Some(GpuSelection::parse(v)?);
            }
            _ if a.starts_with("--backend=") => {
                backend = Backend::parse(&a["--backend=".len()..])?;
            }
            _ if a.starts_with("--gpus=") => {
                gpus_arg = Some(GpuSelection::parse(&a["--gpus=".len()..])?);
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
        .ok_or_else(|| "missing directory: `gpucxx corpus <dir> [--backend auto|gpu|cpu|verify] [--gpus auto|all|N]`".to_string())?;
    if !dir.is_dir() {
        return Err(format!("corpus path `{}` is not a directory", dir.display()));
    }

    let gpus_sel = match gpus_arg {
        Some(sel) => sel,
        None => GpuSelection::from_env_or_auto()?,
    };
    let detected_gpus = if matches!(backend, Backend::Auto | Backend::Gpu) {
        GpuCompilerContext::device_count()
    } else {
        0
    };
    let num_gpus = gpus_sel.resolve_count(detected_gpus);
    let kernel_path = find_kernel_binary();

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

    let use_multi_gpu = matches!(backend, Backend::Auto | Backend::Gpu)
        && kernel_path.is_some()
        && num_gpus > 1
        && files.len() >= 2;

    if use_multi_gpu {
        let (file_blobs, total_lines, total_bytes) = read_corpus_blobs_parallel(&files);
        let buckets = partition_corpus_buckets(file_blobs, num_gpus);
        let io_ms = t_scan.elapsed().as_secs_f64() * 1000.0;

        if buckets.len() > 1 {
            let kp = kernel_path.as_ref().unwrap();
            match run_corpus_multi_gpu(kp, buckets) {
                Ok((stats, backend_used, lex_s)) => {
                    let lex_ms = lex_s * 1000.0;
                    let total_mb = total_bytes as f64 / (1024.0 * 1024.0);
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
                    return Ok(());
                }
                Err(err) => {
                    if backend == Backend::Gpu {
                        return Err(err);
                    }
                    // Auto fallback to single-GPU / CPU path below.
                }
            }
        }
    }

    let gpu_ctx = try_init_gpu(backend)?;

    let t_read = Instant::now();
    let (buf, total_lines, _files_read) = read_corpus_concat_parallel(&files);
    let io_ms = (t_scan.elapsed().as_secs_f64() * 1000.0).max(t_read.elapsed().as_secs_f64() * 1000.0);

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
            "USAGE:\n  gpucxx ll-compile <file.ll> [--fn <name> --arg <i64> ...] [-o <out.obj>] [--emit auto|coff|elf|arm-elf] [--backend auto|gpu|cpu|verify] [--no-opt]"
        );
        return Ok(());
    }
    let mut input: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut emit_opt: Option<EmitFormat> = None;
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
                emit_opt =
                    EmitFormat::parse_opt(args.get(i).ok_or("missing value after --emit")?)?;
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
            other if other.starts_with("--emit=") => {
                emit_opt = EmitFormat::parse_opt(&other["--emit=".len()..])?;
            }
            other if other.starts_with("--backend=") => {
                backend = Backend::parse(&other["--backend=".len()..])?;
            }
            other if !other.starts_with('-') && input.is_none() => input = Some(PathBuf::from(other)),
            other => return Err(format!("unknown argument `{other}` in `ll-compile`")),
        }
        i += 1;
    }

    let input = input.ok_or("missing input `.ll` file")?;
    let ll_text = fs::read_to_string(&input)
        .map_err(|e| format!("failed to read `{}`: {e}", input.display()))?;

    let emit_fmt = match emit_opt {
        Some(fmt) => fmt,
        None if ll_text_is_arm_thumb2(&ll_text) => EmitFormat::ArmElf,
        None => EmitFormat::host_default(),
    };

    let t_parse = Instant::now();
    let (mut module, report) = gpucxx_llvm::parse_llvm_ir_with_report(&ll_text)?;
    if !no_opt {
        optimize_ir_module(&mut module);
    }
    let parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;

    let abi = emit_fmt.abi();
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

    let reloc_rdata_suffix = match (res.relocs.len(), res.data_symbols.len()) {
        (0, 0) => String::new(),
        (r, 0) => format!(" | relocs={r}"),
        (0, d) => format!(" | rdata={d}"),
        (r, d) => format!(" | relocs={r} rdata={d}"),
    };

    if let Some(ref out_p) = out_path {
        let obj = match emit_fmt {
            EmitFormat::Coff => write_coff_x64(&res),
            EmitFormat::Elf => write_elf64_x86_64(&res),
            EmitFormat::ArmElf => write_elf32_arm_thumb2(&res),
        };
        fs::write(out_p, &obj)
            .map_err(|e| format!("failed to write `{}`: {e}", out_p.display()))?;
        println!(
            "gpucxx ll-compile: {} -> {} | backend={} | funcs={}/{} | {} B .text ({} B {}){} | ll_parse={:.2}ms codegen={:.2}ms",
            input.display(),
            out_p.display(),
            backend_used,
            report.imported_fns,
            report.total_fns,
            res.code.len(),
            obj.len(),
            emit_fmt.as_str(),
            reloc_rdata_suffix,
            parse_ms,
            cg_ms
        );
    }

    if let Some(ref target_fn) = fn_name {
        #[cfg(windows)]
        {
            let val = gpucxx_codegen::jit_exec_i64(&res, target_fn, &fn_args)?;
            println!(
                "gpucxx ll-compile: {}::{}({:?}) => {} (backend={}, funcs={}/{}{}, ll_parse={:.2}ms, codegen={:.2}ms)",
                input.display(),
                target_fn,
                fn_args,
                val,
                backend_used,
                report.imported_fns,
                report.total_fns,
                reloc_rdata_suffix,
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
            "gpucxx ll-compile: {} | backend={} | funcs={}/{} ({} B .text){} | ll_parse={:.2}ms codegen={:.2}ms",
            input.display(),
            backend_used,
            report.imported_fns,
            report.total_fns,
            res.code.len(),
            reloc_rdata_suffix,
            parse_ms,
            cg_ms
        );
    }
    Ok(())
}

fn cmd_daemon(args: &[String]) -> Result<(), String> {
    let Some(action) = args.first().map(String::as_str) else {
        print_daemon_help();
        return Ok(());
    };
    if matches!(action, "-h" | "--help" | "help") {
        print_daemon_help();
        return Ok(());
    }

    let mut port: u16 = daemon::DEFAULT_PORT;
    let mut gpus_arg: Option<GpuSelection> = None;
    let mut idle_timeout_secs: u64 = env::var("GPUCXX_DAEMON_IDLE_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(0);
    let mut l2_dir_override: Option<Option<PathBuf>> = None;
    let mut i = 1;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-h" | "--help" => {
                print_daemon_help();
                return Ok(());
            }
            "--port" | "-p" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing port number after `--port`".to_string())?;
                port = v
                    .parse::<u16>()
                    .map_err(|e| format!("invalid `--port` value `{v}`: {e}"))?;
            }
            "--gpus" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value after `--gpus`".to_string())?;
                gpus_arg = Some(GpuSelection::parse(v)?);
            }
            "--idle-timeout" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing seconds after `--idle-timeout`".to_string())?;
                idle_timeout_secs = v
                    .parse::<u64>()
                    .map_err(|e| format!("invalid `--idle-timeout` value `{v}`: {e}"))?;
            }
            "--l2-dir" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing path after `--l2-dir`".to_string())?;
                let trimmed = v.trim();
                l2_dir_override = Some(if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") || trimmed == "0" {
                    None
                } else {
                    Some(PathBuf::from(trimmed))
                });
            }
            _ if a.starts_with("--port=") => {
                let v = &a["--port=".len()..];
                port = v
                    .parse::<u16>()
                    .map_err(|e| format!("invalid `--port` value `{v}`: {e}"))?;
            }
            _ if a.starts_with("--gpus=") => {
                gpus_arg = Some(GpuSelection::parse(&a["--gpus=".len()..])?);
            }
            _ if a.starts_with("--idle-timeout=") => {
                let v = &a["--idle-timeout=".len()..];
                idle_timeout_secs = v
                    .parse::<u64>()
                    .map_err(|e| format!("invalid `--idle-timeout` value `{v}`: {e}"))?;
            }
            _ if a.starts_with("--l2-dir=") => {
                let v = a["--l2-dir=".len()..].trim();
                l2_dir_override = Some(if v.is_empty() || v.eq_ignore_ascii_case("none") || v == "0" {
                    None
                } else {
                    Some(PathBuf::from(v))
                });
            }
            other => {
                return Err(format!(
                    "unknown argument `{other}` for `gpucxx daemon {action}`"
                ));
            }
        }
        i += 1;
    }

    let addr = format!("127.0.0.1:{port}");
    match action {
        "start" => {
            let gpus_sel = match gpus_arg {
                Some(sel) => sel,
                None => GpuSelection::from_env_or_auto()?,
            };
            let l2_dir = match l2_dir_override {
                Some(explicit) => explicit,
                None => daemon::resolve_l2_cache_dir(),
            };
            daemon::run_daemon_with_options(
                &addr,
                gpus_sel.as_daemon_max_gpus(),
                idle_timeout_secs,
                l2_dir,
            )
        }
        "status" => {
            let status_json = daemon::daemon_status(&addr)?;
            println!("{status_json}");
            Ok(())
        }
        "stop" => {
            daemon::daemon_stop(&addr)?;
            println!("gpucxx daemon stopped ({addr})");
            Ok(())
        }
        other => Err(format!(
            "unknown `gpucxx daemon` action `{other}` (expected: start, status, stop)"
        )),
    }
}

fn print_daemon_help() {
    println!(
        "USAGE:\n  gpucxx daemon <start|status|stop> [--port {}] [--gpus auto|all|N] [--idle-timeout <secs>] [--l2-dir <path|none>]",
        daemon::DEFAULT_PORT
    );
}

fn print_usage() {
    println!(
        "gpucxx {} — GPU-accelerated C++ compiler & CUDA x86-64 codegen backend\n\n\
         USAGE:\n\
         \x20 gpucxx compile     <file.cpp> -o <out.obj> [--emit auto|coff|elf|arm-elf] [--backend auto|gpu|cpu|verify] [--no-opt]\n\
         \x20 gpucxx run         <file.cpp> --fn <name> [--arg <i64> ...] [--backend auto|gpu|cpu|verify] [--no-opt]\n\
         \x20 gpucxx ll-compile  <file.ll> [--fn <name> --arg <i64> ...] [-o <out.obj>] [--emit auto|coff|elf|arm-elf] [--backend auto|gpu|cpu|verify]\n\
         \x20 gpucxx bench       [--funcs 20000] [--backend auto|gpu|cpu|verify] [--gpus auto|all|N] [--compare-cxx] [--no-opt]\n\
         \x20 gpucxx corpus      <dir> [--backend auto|gpu|cpu|verify] [--gpus auto|all|N]\n\
         \x20 gpucxx daemon      <start|status|stop> [--port 45901] [--gpus auto|all|N] [--idle-timeout <secs>] [--l2-dir <path|none>]\n\
         \x20 gpucxx make-fast   [-j N] [--make <path>] [--dry-run] [--verbose] [--keep-going] [--] <make-args...>\n\
         \x20 gpucxx cmake-stats <summary.ndjson>\n\
         \x20 gpucxx wrap        <clang++|g++|cl.exe> <args...>   (or CMAKE_CXX_COMPILER_LAUNCHER=gpucxx)\n\
         \x20 gpucxx doctor\n",
        env!("CARGO_PKG_VERSION")
    );
}

fn print_compile_help() {
    println!(
        "USAGE:\n  gpucxx compile <file.cpp> -o <out.obj> [--emit auto|coff|elf|arm-elf] [--backend auto|gpu|cpu|verify] [--no-opt]"
    );
}

fn print_run_help() {
    println!(
        "USAGE:\n  gpucxx run <file.cpp> --fn <name> [--arg <i64> ...] [--backend auto|gpu|cpu|verify] [--no-opt]"
    );
}

fn print_bench_help() {
    println!(
        "USAGE:\n  gpucxx bench [--funcs 20000] [--backend auto|gpu|cpu|verify] [--gpus auto|all|N] [--compare-cxx] [--no-opt]"
    );
}

fn print_corpus_help() {
    println!("USAGE:\n  gpucxx corpus <dir> [--backend auto|gpu|cpu|verify] [--gpus auto|all|N]");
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
        "daemon" => cmd_daemon(rest),
        "make-fast" => make_fast::cmd_make_fast(rest),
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

#[cfg(test)]
mod multi_gpu_tests {
    use super::*;

    #[test]
    fn gpu_selection_parsing_and_clamping() {
        assert_eq!(GpuSelection::parse("auto").unwrap(), GpuSelection::Auto);
        assert_eq!(GpuSelection::parse("ALL").unwrap(), GpuSelection::Auto);
        assert_eq!(GpuSelection::parse("1").unwrap(), GpuSelection::Count(1));
        assert_eq!(GpuSelection::parse("2").unwrap(), GpuSelection::Count(2));
        assert!(GpuSelection::parse("0").is_err());
        assert!(GpuSelection::parse("-1").is_err());
        assert!(GpuSelection::parse("two").is_err());

        assert_eq!(GpuSelection::Auto.resolve_count(0), 1);
        assert_eq!(GpuSelection::Auto.resolve_count(2), 2);
        assert_eq!(GpuSelection::Count(1).resolve_count(2), 1);
        assert_eq!(GpuSelection::Count(2).resolve_count(2), 2);
        assert_eq!(GpuSelection::Count(8).resolve_count(2), 2);
        assert_eq!(GpuSelection::Count(4).resolve_count(0), 1);
    }

    #[test]
    fn formats_homogeneous_and_heterogeneous_gpu_labels() {
        assert_eq!(
            format_gpu_device_label(&["NVIDIA GeForce RTX 3090".to_string()]),
            "NVIDIA GeForce RTX 3090"
        );
        assert_eq!(
            format_gpu_device_label(&[
                "NVIDIA GeForce RTX 3090".to_string(),
                "NVIDIA GeForce RTX 3090".to_string(),
            ]),
            "2x NVIDIA GeForce RTX 3090"
        );
        assert_eq!(
            format_gpu_device_label(&[
                "NVIDIA GeForce RTX 3090".to_string(),
                "NVIDIA GeForce RTX 4090".to_string(),
            ]),
            "2x [NVIDIA GeForce RTX 3090 + NVIDIA GeForce RTX 4090]"
        );
    }

    #[test]
    fn corpus_bucket_partition_preserves_exact_bytes_and_token_stats() {
        let files: Vec<Vec<u8>> = (0..17)
            .map(|i| {
                let mut s = format!("namespace n{i} {{\nstruct S{i} {{ int x; }};\n");
                for j in 0..(i + 1) {
                    s.push_str(&format!(
                        "class C_{i}_{j} {{ public: int64_t v = {j}; /* class fake */ }};\n"
                    ));
                }
                s.push_str("}\n");
                s.into_bytes()
            })
            .collect();

        // Single-buffer reference
        let mut single = Vec::new();
        for f in &files {
            single.extend_from_slice(f);
            single.push(b'\n');
        }
        let ref_states = dfa_monoid_scan_states(&single);
        let ref_stats = dfa_token_stats(&single, &ref_states);

        for num_buckets in [1, 2, 3, 4] {
            let buckets = partition_corpus_buckets(files.clone(), num_buckets);
            assert_eq!(buckets.len(), num_buckets);
            let total_bytes: usize = buckets.iter().map(|b| b.len()).sum();
            assert_eq!(total_bytes, single.len());

            let mut sum_stats = [0u64; 4];
            for b in &buckets {
                let st_b = dfa_monoid_scan_states(b);
                let s = dfa_token_stats(b, &st_b);
                for k in 0..4 {
                    sum_stats[k] += s[k];
                }
            }
            assert_eq!(
                sum_stats, ref_stats,
                "token stats mismatch for {num_buckets} buckets"
            );
        }

        // Verify order-preserving contiguous balancing for 2 buckets on skewed file sizes
        let skewed = vec![
            vec![b'a'; 1000],
            vec![b'b'; 900],
            vec![b'c'; 200],
            vec![b'd'; 100],
        ];
        let b2 = partition_corpus_buckets(skewed, 2);
        assert_eq!(b2.len(), 2);
        assert!(b2[0].starts_with(b"aaaa"));
        assert!(b2[1].starts_with(b"bbbb"));
        let diff = b2[0].len().abs_diff(b2[1].len());
        assert!(diff <= 300, "expected contiguous balance, got {} vs {}", b2[0].len(), b2[1].len());
    }

    #[test]
    fn bench_func_ranges_and_merge_codegen_match_single_module() {
        let total = 25usize;
        let ranges = split_func_ranges(total, 3);
        assert_eq!(ranges, vec![(0, 9), (9, 17), (17, 25)]);

        let mut shards = Vec::new();
        for (s, e) in ranges {
            let src = generate_bench_cpp_range(s, e);
            let pp = preprocess_str(&src, None).expect("preprocess shard");
            let states = dfa_monoid_scan_states(pp.as_bytes());
            let toks = tokens_from_states(pp.as_bytes(), &states);
            let mut module = Parser::new(pp.as_bytes(), &toks)
                .parse_module()
                .expect("parse shard");
            optimize_ir_module(&mut module);
            let cg = codegen_module_cpu(&module, TargetAbi::Win64).expect("codegen shard");
            shards.push(cg);
        }

        let merged = merge_codegen_results(shards, TargetAbi::Win64).expect("merge shards");

        // Compare against single-module compilation of all 25 functions
        let full_src = generate_bench_cpp(total);
        let full_pp = preprocess_str(&full_src, None).expect("preprocess full");
        let full_states = dfa_monoid_scan_states(full_pp.as_bytes());
        let full_toks = tokens_from_states(full_pp.as_bytes(), &full_states);
        let mut full_mod = Parser::new(full_pp.as_bytes(), &full_toks)
            .parse_module()
            .expect("parse full");
        optimize_ir_module(&mut full_mod);
        let full_cg = codegen_module_cpu(&full_mod, TargetAbi::Win64).expect("codegen full");

        assert_eq!(merged.func_names, full_cg.func_names);
        assert_eq!(merged.metas.len(), total);
        for (idx, m) in merged.metas.iter().enumerate() {
            assert_eq!(m.status, 0);
            assert_eq!(m.code_offset % 16, 0, "func #{idx} offset not 16B aligned");
        }
        verify_codegen_parity(&merged, &full_cg).expect("merged shards must match single-module codegen");

        // Ensure merged CodegenResult emits valid COFF & ELF objects
        let coff = write_coff_x64(&merged);
        assert_eq!(u16::from_le_bytes([coff[0], coff[1]]), 0x8664);
        let elf = write_elf64_x86_64(&merged);
        assert_eq!(&elf[0..4], b"\x7fELF");
    }

    #[test]
    fn verify_codegen_parity_checks_strided_relocs_externs_and_data() {
        use gpucxx_ir::RelocKind;

        // Function 0: `48 8D 05 00 00 00 00 E8 00 00 00 00 C3` (13 B)
        // Function 1: `E8 00 00 00 00 C3` (6 B)
        let f0 = vec![
            0x48, 0x8D, 0x05, 0, 0, 0, 0, // lea rax, [rip+disp32] at +3
            0xE8, 0, 0, 0, 0,             // call rel32 at +8
            0xC3,
        ];
        let f1 = vec![0xE8, 0, 0, 0, 0, 0xC3]; // call rel32 at +1

        // CPU packed layout (16B aligned): f0 @ 0, f1 @ 16
        let mut cpu_code = f0.clone();
        cpu_code.resize(16, 0x90);
        cpu_code.extend_from_slice(&f1);

        // GPU strided layout (64B stride): f0 @ 0, f1 @ 64
        let mut gpu_code = f0.clone();
        gpu_code.resize(64, 0x90);
        gpu_code.extend_from_slice(&f1);

        let externs = vec![".str.0".to_string(), "host_log".to_string()];
        let data = vec![DataSymbol {
            name: ".str.0".to_string(),
            align: 1,
            bytes: b"hello\0".to_vec(),
            writable: false,
            linkage: SymbolLinkage::Internal,
            relocs: Vec::new(),
        }];

        let cpu = CodegenResult {
            abi: TargetAbi::Win64,
            func_names: vec!["f0".to_string(), "f1".to_string()],
            func_linkages: vec![SymbolLinkage::External, SymbolLinkage::WeakOdr],
            metas: vec![
                CodegenFuncMeta { code_offset: 0, code_len: f0.len() as u32, status: 0, reserved: 0 },
                CodegenFuncMeta { code_offset: 16, code_len: f1.len() as u32, status: 0, reserved: 0 },
            ],
            code: cpu_code,
            extern_symbols: externs.clone(),
            data_symbols: data.clone(),
            relocs: vec![
                CodeReloc { code_offset: 3, symbol_idx: 0, kind: RelocKind::RipRel32 as u32 },
                CodeReloc { code_offset: 8, symbol_idx: 1, kind: RelocKind::CallRel32 as u32 },
                CodeReloc { code_offset: 16 + 1, symbol_idx: 1, kind: RelocKind::CallRel32 as u32 },
            ],
        };

        let mut gpu = CodegenResult {
            abi: TargetAbi::Win64,
            func_names: vec!["f0".to_string(), "f1".to_string()],
            func_linkages: vec![SymbolLinkage::External, SymbolLinkage::WeakOdr],
            metas: vec![
                CodegenFuncMeta { code_offset: 0, code_len: f0.len() as u32, status: 0, reserved: 0 },
                CodegenFuncMeta { code_offset: 64, code_len: f1.len() as u32, status: 0, reserved: 0 },
            ],
            code: gpu_code,
            extern_symbols: externs,
            data_symbols: data,
            // Out-of-order across threads, strided offsets
            relocs: vec![
                CodeReloc { code_offset: 64 + 1, symbol_idx: 1, kind: RelocKind::CallRel32 as u32 },
                CodeReloc { code_offset: 3, symbol_idx: 0, kind: RelocKind::RipRel32 as u32 },
                CodeReloc { code_offset: 8, symbol_idx: 1, kind: RelocKind::CallRel32 as u32 },
            ],
        };

        verify_codegen_parity(&gpu, &cpu).expect("strided GPU relocs must match packed CPU relocs");

        // Mismatched func_linkages must fail
        gpu.func_linkages[1] = SymbolLinkage::Internal;
        assert!(verify_codegen_parity(&gpu, &cpu).is_err());
        gpu.func_linkages[1] = SymbolLinkage::WeakOdr;

        // Mismatched relocation kind must fail
        gpu.relocs[0].kind = RelocKind::RipRel32 as u32;
        assert!(verify_codegen_parity(&gpu, &cpu).is_err());
        gpu.relocs[0].kind = RelocKind::CallRel32 as u32;

        // Mismatched extern_symbols must fail
        gpu.extern_symbols[1] = "other_fn".to_string();
        assert!(verify_codegen_parity(&gpu, &cpu).is_err());
        gpu.extern_symbols[1] = "host_log".to_string();

        // Mismatched data_symbols must fail
        gpu.data_symbols[0].bytes[0] = b'H';
        assert!(verify_codegen_parity(&gpu, &cpu).is_err());
    }

    #[test]
    fn merge_codegen_results_preserves_and_shifts_relocs_and_symbols() {
        use gpucxx_ir::RelocKind;

        let s0 = CodegenResult {
            abi: TargetAbi::Win64,
            func_names: vec!["a".to_string()],
            func_linkages: vec![SymbolLinkage::Internal],
            metas: vec![CodegenFuncMeta { code_offset: 0, code_len: 6, status: 0, reserved: 0 }],
            code: vec![0xE8, 0, 0, 0, 0, 0xC3],
            extern_symbols: vec!["shared_fn".to_string()],
            data_symbols: vec![DataSymbol {
                name: ".str.a".to_string(),
                align: 1,
                bytes: b"A\0".to_vec(),
                writable: false,
                linkage: SymbolLinkage::Internal,
                relocs: Vec::new(),
            }],
            relocs: vec![CodeReloc {
                code_offset: 1,
                symbol_idx: 0,
                kind: RelocKind::CallRel32 as u32,
            }],
        };

        let s1 = CodegenResult {
            abi: TargetAbi::Win64,
            func_names: vec!["b".to_string()],
            func_linkages: vec![SymbolLinkage::WeakOdr],
            metas: vec![CodegenFuncMeta { code_offset: 0, code_len: 13, status: 0, reserved: 0 }],
            code: vec![0x48, 0x8D, 0x05, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0xC3],
            extern_symbols: vec![".str.b".to_string(), "shared_fn".to_string()],
            data_symbols: vec![
                DataSymbol {
                    name: ".str.a".to_string(),
                    align: 4,
                    bytes: b"A\0".to_vec(),
                    writable: false,
                    linkage: SymbolLinkage::Internal,
                    relocs: Vec::new(),
                },
                DataSymbol {
                    name: ".str.b".to_string(),
                    align: 8,
                    bytes: b"B\0".to_vec(),
                    writable: true,
                    linkage: SymbolLinkage::WeakOdr,
                    relocs: vec![gpucxx_ir::DataReloc {
                        offset: 0,
                        symbol: "shared_fn".to_string(),
                        addend: 0,
                    }],
                },
            ],
            relocs: vec![
                CodeReloc { code_offset: 3, symbol_idx: 0, kind: RelocKind::RipRel32 as u32 },
                CodeReloc { code_offset: 8, symbol_idx: 1, kind: RelocKind::CallRel32 as u32 },
            ],
        };

        let merged = merge_codegen_results(vec![s0, s1], TargetAbi::Win64).expect("merge");
        assert_eq!(
            merged.func_linkages,
            vec![SymbolLinkage::Internal, SymbolLinkage::WeakOdr]
        );
        assert_eq!(merged.extern_symbols, vec!["shared_fn", ".str.b"]);
        assert_eq!(merged.data_symbols.len(), 2);
        assert_eq!(merged.data_symbols[0].align, 4);
        assert_eq!(merged.data_symbols[1].name, ".str.b");
        assert!(merged.data_symbols[1].writable);
        assert_eq!(merged.data_symbols[1].linkage, SymbolLinkage::WeakOdr);
        assert_eq!(merged.metas[1].code_offset, 16);
        assert_eq!(
            merged.relocs,
            vec![
                CodeReloc { code_offset: 1, symbol_idx: 0, kind: RelocKind::CallRel32 as u32 },
                CodeReloc { code_offset: 16 + 3, symbol_idx: 1, kind: RelocKind::RipRel32 as u32 },
                CodeReloc { code_offset: 16 + 8, symbol_idx: 0, kind: RelocKind::CallRel32 as u32 },
            ]
        );
    }

    #[test]
    fn corpus_parallel_read_matches_sequential_byte_for_byte() {
        let dir = env::temp_dir().join(format!(
            "gpucxx_parallel_corpus_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp corpus dir");

        struct DirGuard(PathBuf);
        impl Drop for DirGuard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _guard = DirGuard(dir.clone());

        let mut paths = Vec::new();
        for i in 0..37usize {
            let p = dir.join(format!("unit_{i:03}.cpp"));
            let content = if i == 0 {
                String::new()
            } else if i % 5 == 0 {
                format!("namespace ns_{i} {{ struct S_{i} {{ int x; }}; }}")
            } else {
                format!(
                    "// file {i}\nnamespace ns_{i} {{\nclass C_{i} {{\n  int64_t v = {i};\n}};\nstruct T_{i} {{}};\n}}\n"
                )
            };
            fs::write(&p, content.as_bytes()).expect("write corpus file");
            paths.push(p);
        }
        paths.sort();

        // Sequential reference
        let mut seq_buf = Vec::new();
        let mut seq_lines = 0u64;
        let mut seq_files = 0usize;
        for path in &paths {
            if let Ok(data) = fs::read(path) {
                seq_lines += data.iter().filter(|&&b| b == b'\n').count() as u64 + 1;
                seq_buf.extend_from_slice(&data);
                seq_buf.push(b'\n');
                seq_files += 1;
            }
        }

        let (par_buf, par_lines, par_files) = read_corpus_concat_parallel(&paths);
        assert_eq!(par_buf, seq_buf);
        assert_eq!(par_lines, seq_lines);
        assert_eq!(par_files, seq_files);

        let seq_states = dfa_monoid_scan_states(&seq_buf);
        let par_states = dfa_monoid_scan_states(&par_buf);
        assert_eq!(dfa_token_stats(&par_buf, &par_states), dfa_token_stats(&seq_buf, &seq_states));

        let (par_blobs, blob_lines, blob_bytes) = read_corpus_blobs_parallel(&paths);
        assert_eq!(par_blobs.len(), seq_files);
        assert_eq!(blob_lines, seq_lines);
        assert_eq!(blob_bytes, seq_buf.len());
        let mut recon = Vec::with_capacity(blob_bytes);
        for b in par_blobs {
            recon.extend_from_slice(&b);
            recon.push(b'\n');
        }
        assert_eq!(recon, seq_buf);
    }
}
