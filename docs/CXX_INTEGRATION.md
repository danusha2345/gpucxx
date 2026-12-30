# C/C++ Build System Integration (`CMAKE_CXX_COMPILER_LAUNCHER` / `CXX_WRAPPER`)

`gpucxx` drops into **any** existing CMake, Ninja, or Make project without changing `CMakeLists.txt`, compiler flags, or source code. It works with `clang++`, `clang`, `g++`, `gcc`, `c++`, `cc`, `cl.exe`, and `clang-cl` across Windows and Linux.

---

## How It Works

1. **Auto-detection**: When configured as a compiler launcher (e.g. `-DCMAKE_CXX_COMPILER_LAUNCHER=gpucxx`), your build tool invokes:
   ```text
   gpucxx <path-to-compiler> <compiler-args...>
   ```
   `gpucxx` detects that `argv[1]` is a C/C++ compiler (including versioned names like `clang++-18` / `g++-14` and cross-compiler triples like `x86_64-linux-gnu-g++`) and enters wrapper mode.
2. **100% transparent pass-through**: `gpucxx` always runs the real compiler first with inherited stdio and returns its exact exit code. Non-compile invocations (`--version`, `-E`, `-S`, link steps) and CMake `try_compile` / compiler-ID probes (`CMakeCXXCompilerId.cpp`, `testCXXCompiler.cxx`, `CMakeTmp`) pass straight through untouched.
3. **Optional LLVM IR GPU offload (`GPUCXX_LLVM_OFFLOAD=1`)**:
   - After a real `-c <src>` compile succeeds, `gpucxx` runs a sidecar `clang++ -S -emit-llvm` (using the wrapped `clang++` directly, or auto-discovered `clang++` when wrapping `g++` or `cl.exe`, stripping `-MD`/`-MF`/`-MT` so Ninja dependency files are never clobbered).
   - `gpucxx-llvm` lowers eligible functions from the `.ll` IR into flat `gpucxx-ir`, runs `optimize_ir_module`, and compiles x86-64 machine code on CUDA GPU (with automatic CPU fallback).
   - Whenever at least one function is offloaded, `gpucxx` writes two sidecar artifacts next to the output object (or into `GPUCXX_OFFLOAD_DIR`):
     - `<obj_stem>.gpucxx.obj` (Win64 COFF on Windows) or `<obj_stem>.gpucxx.o` (SysV ELF64 on Unix)
     - `<obj_stem>.gpucxx.json` manifest with function names, sizes, backend, and timings
   - Offload errors are non-fatal and never break your host build.

---

## Quick Start

### CMake + Ninja (Windows PowerShell)

```powershell
# 1. Enable sidecar LLVM IR GPU offload and NDJSON profiling
$env:GPUCXX_LLVM_OFFLOAD = "1"
$env:GPUCXX_SUMMARY_LOG  = "$PWD\build\gpucxx_summary.ndjson"

# 2. Configure any CMake project with gpucxx as the compiler launcher
cmake -S . -B build -G Ninja `
  -DCMAKE_CXX_COMPILER=clang++ `
  -DCMAKE_CXX_COMPILER_LAUNCHER="G:\gpucxx\target\release\gpucxx.exe"

# 3. Build normally
cmake --build build -j

# 4. Inspect per-translation-unit offload metrics
gpucxx cmake-stats build\gpucxx_summary.ndjson
```

> Works identically with `-DCMAKE_CXX_COMPILER=g++` or MSVC `cl.exe` — `gpucxx` automatically discovers `clang++` (from `PATH`, `C:\Program Files\LLVM\bin\clang++.exe`, or Visual Studio's LLVM toolchain) for sidecar `.ll` generation.

### CMake + Ninja / Make (Linux / macOS Bash)

```bash
export GPUCXX_LLVM_OFFLOAD=1
export GPUCXX_SUMMARY_LOG="$PWD/build/gpucxx_summary.ndjson"

cmake -S . -B build -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_CXX_COMPILER_LAUNCHER=/path/to/gpucxx

cmake --build build -j
gpucxx cmake-stats build/gpucxx_summary.ndjson
```

### Plain Make (`CXX`)

```bash
GPUCXX_LLVM_OFFLOAD=1 \
GPUCXX_SUMMARY_LOG=build/gpucxx_summary.ndjson \
make CXX="gpucxx g++" -j$(nproc)

gpucxx cmake-stats build/gpucxx_summary.ndjson
```

### Direct Single-File LLVM IR Compilation (`gpucxx ll-compile`)

To compile a standalone `.ll` file emitted by `clang++ -S -emit-llvm`:

```powershell
clang++ -O2 -S -emit-llvm kernel.cpp -o kernel.ll
gpucxx ll-compile kernel.ll -o kernel.gpucxx.obj
```

---

## Sidecar Artifacts & `gpucxx cmake-stats`

Each offloaded translation unit writes a standard native object file (`.gpucxx.obj` / `.gpucxx.o`) alongside a JSON manifest:

```json
{
  "unit": "math_kernel",
  "compiler": "clang++.exe",
  "backend": "GPU (NVIDIA GeForce RTX 4090)",
  "total_funcs": 4,
  "offloaded_funcs": 3,
  "total_text_bytes": 256,
  "obj_bytes": 512,
  "ll_parse_ms": 0.420,
  "codegen_ms": 0.180,
  "obj_path": "build\\math_kernel.gpucxx.obj",
  "func_names": [
    "gpu_fib",
    "dot_step",
    "clamp_i64"
  ]
}
```

When `GPUCXX_SUMMARY_LOG=<path>` is set, each translation unit appends one compact NDJSON line:

```json
{"unit":"math_kernel","compiler":"clang++.exe","backend":"GPU (NVIDIA GeForce RTX 4090)","total_funcs":4,"offloaded_funcs":3,"text_bytes":256,"obj_bytes":512,"ll_parse_ms":0.420,"codegen_ms":0.180,"compile_ms":0.600,"obj_path":"build\\math_kernel.gpucxx.obj"}
```

Run `gpucxx cmake-stats <summary.ndjson>` to print an aligned build-wide report:

```text
gpucxx cmake-stats summary (3 units, 2 offloaded)
==========================================================================
Unit         Backend         Funcs (Off/Tot)  .text B  .obj B  Compile ms
--------------------------------------------------------------------------
math_kernel  GPU (RTX 4090)              3/4      256     512       0.600
dsp_filter   GPU (RTX 4090)              5/6      640    1280       0.750
io_glue      CPU                         0/2        0       0       0.050
--------------------------------------------------------------------------
TOTAL (3)    2 offloaded                8/12      896    1792       1.400
==========================================================================
```

---

## Linking Sidecar Objects Directly

Because `.gpucxx.obj` (Win64 COFF) and `.gpucxx.o` (SysV ELF64) export standard `extern "C"` symbols, you can link them directly into any C++ binary with `clang++` or `g++`:

```powershell
gpucxx compile kernel.cpp -o kernel.gpucxx.obj
clang++ -std=c++17 main.cpp kernel.gpucxx.obj -o main.exe
.\main.exe
```

---

## Environment Variables

| Variable | Values | Description |
|---|---|---|
| `GPUCXX_LLVM_OFFLOAD` | `1` / `true` / `yes` | Enables sidecar `-S -emit-llvm` + `gpucxx-llvm` + GPU/CPU x86-64 offload (`GPUCXX_OFFLOAD=1` is also accepted). |
| `GPUCXX_SUMMARY_LOG` | File path (`.ndjson`) | Appends one NDJSON summary record per compiled translation unit for `gpucxx cmake-stats`. |
| `GPUCXX_OFFLOAD_DIR` | Directory path | Overrides the output directory for `<obj_stem>.gpucxx.{obj,o}` and `<obj_stem>.gpucxx.json`. |
| `GPUCXX_BACKEND` | `auto` (default), `gpu`, `cpu` | Selects the x86-64 codegen backend used during sidecar offload. |
| `GPUCXX_CLANGXX` | Path to `clang++` | Overrides automatic `clang++` discovery when wrapping `g++`, `gcc`, or `cl.exe`. |
| `GPUCXX_KERNEL_PATH` | Path to `.fatbin` or `.ptx` | Overrides CUDA kernel discovery when running outside the `gpucxx` repository. |
| `GPUCXX_WRAPPER_VERBOSE` | `1` / `true` / `yes` | Prints NDJSON summary records and skip reasons to stderr. |
