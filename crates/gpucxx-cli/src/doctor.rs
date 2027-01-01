use std::fs;
use std::path::Path;
use std::process::Command;

use gpucxx_codegen::{
    codegen_module_cpu, optimize_ir_module, write_coff_x64, write_elf32_arm_thumb2,
    write_elf64_x86_64,
};
use gpucxx_cuda::GpuCompilerContext;
use gpucxx_frontend::Parser;
use gpucxx_ir::TargetAbi;
use gpucxx_lexer::{dfa_monoid_scan_states, tokens_from_states};
use gpucxx_preproc::preprocess_str;

use crate::{
    find_clangxx, find_cmake, find_gxx, find_kernel_binary, verify_codegen_parity,
    verify_lex_states_parity,
};

const SELF_TEST_CPP: &str = r#"
#include <cstdint>

extern "C" int64_t fib(int64_t n) {
    if (n <= 1) {
        return n;
    }
    int64_t a = 0;
    int64_t b = 1;
    for (int64_t i = 2; i <= n; ++i) {
        int64_t c = a + b;
        a = b;
        b = c;
    }
    return b;
}
"#;

fn probe_tool_version(path: &Path) -> String {
    match Command::new(path).arg("--version").output() {
        Ok(out) if out.status.success() => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            stdout
                .lines()
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("(version output empty)")
                .to_string()
        }
        Ok(out) => format!("exited with {}", out.status),
        Err(e) => format!("failed to run: {e}"),
    }
}

pub fn run_doctor() -> Result<(), String> {
    println!("gpucxx doctor (v{})", env!("CARGO_PKG_VERSION"));
    println!("============================================================");

    // 1. Host OS & ABI
    let host_abi = TargetAbi::host_default();
    println!(
        "[host]    OS={} ARCH={} default_abi={:?}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        host_abi
    );

    // 2. External C++ Toolchains
    match find_clangxx() {
        Some(p) => println!(
            "[clang++] OK  {} ({})",
            probe_tool_version(&p),
            p.display()
        ),
        None => println!("[clang++] --  not found in PATH or standard LLVM/VS2022 locations"),
    }

    match find_gxx() {
        Some(p) => println!("[g++]     OK  {} ({})", probe_tool_version(&p), p.display()),
        None => println!("[g++]     --  not found in PATH"),
    }

    match find_cmake() {
        Some(p) => println!("[cmake]   OK  {} ({})", probe_tool_version(&p), p.display()),
        None => println!("[cmake]   --  not found in PATH"),
    }

    // 3. CUDA Kernel Binary
    let kernel_path = find_kernel_binary();
    match &kernel_path {
        Some(p) => {
            let kb = fs::metadata(p).map(|m| m.len() as f64 / 1024.0).unwrap_or(0.0);
            println!("[kernel]  OK  {} ({:.1} KiB)", p.display(), kb);
        }
        None => {
            println!(
                "[kernel]  --  not found (run `cuda/build_kernels.ps1` or set GPUCXX_KERNEL_PATH)"
            );
        }
    }

    // 4. CUDA GPU Probe
    let detected_gpus = GpuCompilerContext::device_count();
    let gpu_names = GpuCompilerContext::device_names();
    let gpu_ctx: Option<GpuCompilerContext> = match &kernel_path {
        Some(p) => match GpuCompilerContext::try_new(p) {
            Ok(ctx) => {
                if detected_gpus > 1 {
                    println!(
                        "[cuda]    OK  device=\"{}\" ({} CUDA devices available)",
                        ctx.device_name, detected_gpus
                    );
                    for (idx, name) in gpu_names.iter().enumerate() {
                        println!("[cuda:{idx}]  OK  \"{name}\"");
                    }
                } else {
                    println!("[cuda]    OK  device=\"{}\"", ctx.device_name);
                }
                Some(ctx)
            }
            Err(err) => {
                println!("[cuda]    --  unavailable ({err}); CPU fallback active");
                None
            }
        },
        None => {
            if detected_gpus > 0 {
                println!(
                    "[cuda]    --  skipped (kernel binary missing; {} CUDA device(s) detected); CPU fallback active",
                    detected_gpus
                );
            } else {
                println!("[cuda]    --  skipped (kernel binary missing); CPU fallback active");
            }
            None
        }
    };

    // 5. Live Self-Test: fib(20) == 6765
    println!("------------------------------------------------------------");
    println!("[selftest] Compiling inline C++ `fib(int64_t n)`...");

    let preprocessed = preprocess_str(SELF_TEST_CPP, None)?;
    let bytes = preprocessed.as_bytes();
    let cpu_states = dfa_monoid_scan_states(bytes);

    if let Some(ctx) = gpu_ctx.as_ref() {
        let gpu_states = ctx.dfa_lex_gpu(bytes)?;
        verify_lex_states_parity(&gpu_states, &cpu_states)?;
        println!(
            "[selftest] Lexer GPU==CPU parity : PASS ({} bytes)",
            bytes.len()
        );
    } else {
        println!(
            "[selftest] Lexer CPU scan        : PASS ({} bytes)",
            bytes.len()
        );
    }

    let toks = tokens_from_states(bytes, &cpu_states);
    let mut module = Parser::new(bytes, &toks).parse_module()?;
    optimize_ir_module(&mut module);

    // Check COFF x64 emission & header (IMAGE_FILE_MACHINE_AMD64 = 0x8664 LE => [0x64, 0x86])
    let cpu_win64 = codegen_module_cpu(&module, TargetAbi::Win64)?;
    let coff = write_coff_x64(&cpu_win64);
    if coff.len() < 20 || coff[0] != 0x64 || coff[1] != 0x86 {
        return Err(format!(
            "COFF x64 header self-test failed (len={}, magic={:02x?})",
            coff.len(),
            &coff[..coff.len().min(4)]
        ));
    }
    println!(
        "[selftest] COFF x64 emit         : PASS ({} B, magic=0x8664)",
        coff.len()
    );

    // Check ELF64 x86-64 emission & header (\x7fELF, class=2 [64-bit], e_machine=0x3e [EM_X86_64])
    let cpu_sysv = codegen_module_cpu(&module, TargetAbi::SysV)?;
    let elf = write_elf64_x86_64(&cpu_sysv);
    if elf.len() < 64
        || &elf[0..4] != b"\x7fELF"
        || elf[4] != 2
        || elf[18] != 0x3e
        || elf[19] != 0x00
    {
        return Err(format!(
            "ELF64 x86-64 header self-test failed (len={}, magic={:02x?})",
            elf.len(),
            &elf[..elf.len().min(4)]
        ));
    }
    println!(
        "[selftest] ELF64 x86-64 emit     : PASS ({} B, magic=\\x7fELF64 EM_X86_64)",
        elf.len()
    );

    // Check ELF32 ARM Thumb-2 emission & header (\x7fELF, class=1 [32-bit], e_machine=0x28 [EM_ARM])
    let cpu_arm = codegen_module_cpu(&module, TargetAbi::ArmThumb2M)?;
    let elf32 = write_elf32_arm_thumb2(&cpu_arm);
    if elf32.len() < 52
        || &elf32[0..4] != b"\x7fELF"
        || elf32[4] != 1
        || elf32[18] != 0x28
        || elf32[19] != 0x00
    {
        return Err(format!(
            "ELF32 ARM Thumb-2 header self-test failed (len={}, magic={:02x?})",
            elf32.len(),
            &elf32[..elf32.len().min(4)]
        ));
    }
    println!(
        "[selftest] ELF32 ARM Thumb-2 emit : PASS ({} B, magic=\\x7fELF32 EM_ARM)",
        elf32.len()
    );

    // Check GPU vs CPU codegen bit-exact parity if GPU is present
    let exec_cg = if let Some(ctx) = gpu_ctx.as_ref() {
        let gpu_win64 = ctx.codegen_module_gpu(&module, TargetAbi::Win64)?;
        verify_codegen_parity(&gpu_win64, &cpu_win64)?;
        let gpu_sysv = ctx.codegen_module_gpu(&module, TargetAbi::SysV)?;
        verify_codegen_parity(&gpu_sysv, &cpu_sysv)?;
        let gpu_arm = ctx.codegen_module_gpu(&module, TargetAbi::ArmThumb2M)?;
        verify_codegen_parity(&gpu_arm, &cpu_arm)?;
        println!(
            "[selftest] Codegen GPU==CPU      : PASS (Win64 {} B, SysV {} B, Thumb-2 {} B bit-exact)",
            gpu_win64.code.len(),
            gpu_sysv.code.len(),
            gpu_arm.code.len()
        );
        gpu_win64
    } else {
        cpu_win64
    };

    // Win64 in-memory JIT execution check: fib(20) == 6765
    #[cfg(windows)]
    {
        let res = gpucxx_codegen::jit_exec_i64(&exec_cg, "fib", &[20])?;
        if res != 6765 {
            return Err(format!(
                "JIT self-test failed: expected fib(20) == 6765, got {res}"
            ));
        }
        println!("[selftest] Win64 JIT fib(20)     : PASS (returned {res})");
    }
    #[cfg(not(windows))]
    {
        let _ = exec_cg;
        println!("[selftest] Win64 JIT fib(20)     : SKIP (non-Windows host)");
    }

    println!("============================================================");
    println!("gpucxx doctor: ALL CHECKS PASSED");
    Ok(())
}
