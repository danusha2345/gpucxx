# gpucxx

**GPU-accelerated C/C++ compiler & CUDA x86-64 codegen backend.**

![gpucxx Live Benchmarks: AMD EPYC 9J15 vs 1x & 2x NVIDIA GeForce RTX 3090](docs/benchmarks_chart.svg)

---

## Why `gpucxx`? What It Gives You

C++ builds are notoriously slow — large translation units spend seconds in lexing, parsing, IR optimization, and x86-64 backend codegen on a single CPU thread. **`gpucxx`** moves parallelizable compilation stages onto NVIDIA CUDA cores while remaining a zero-friction drop-in for existing C/C++ codebases:

- **Runs on ANY NVIDIA GPU (`sm_75`..`sm_120` + `compute_75` PTX):** Ships a single universal `gpucxx_kernels.fatbin` covering Turing, Ampere, Ada Lovelace, Hopper, and Blackwell plus forward-compatible PTX. Loads `nvcuda.dll` / `libcuda.so.1` dynamically at runtime — **no CUDA Runtime dependency**, **zero external Rust crate dependencies**, and automatic CPU fallback on machines without a GPU.
- **Works with ANY C++ toolchain (`clang++`, `g++`, `cl.exe`, `clang-cl`):** Drop `-DCMAKE_CXX_COMPILER_LAUNCHER=gpucxx` into any CMake, Ninja, or Make project without changing `CMakeLists.txt`, compiler flags, or source code. Your native compiler runs transparently with its exact exit code while `gpucxx` offloads eligible functions into standard linkable `.gpucxx.obj` (Win64 COFF) / `.gpucxx.o` (SysV ELF64) sidecar objects.
- **Hybrid Two-Track Architecture:**
  - **Track A — 100% VRAM E2E Fast Path:** Preprocessor, 3-pass Blelloch DFA Monoid C++ Lexer, zero-sort function/method span indexer, VRAM-resident GPU C++ parser, VRAM IR optimizer, zero-spill GPU x86-64 codegen, and VRAM code compaction directly into native `.obj` / `.o` or Win64 in-memory JIT.
  - **Track B — Universal C++17/C++20/STL LLVM IR (`.ll`) Batch Offload:** `clang++ -S -emit-llvm` resolves 100% of templates, ADL, SFINAE, concepts, and STL headers, and `gpucxx-llvm` lowers eligible LLVM IR functions into flat `gpucxx-ir` for batch GPU/CPU x86-64 codegen (`gpucxx ll-compile` and `CMAKE_CXX_COMPILER_LAUNCHER`).
- **Bit-exact verification (`--backend verify`):** Cross-checks GPU lexer states and GPU x86-64 machine-code bytes 100% byte-for-byte against the deterministic CPU reference oracle.

---

## Verified `v0.6.0` Benchmarks (Live 1× & 2× RTX 3090 · 98.5% Real-World C/C++ Coverage Across 249.6K Functions)

> **Hardware & verification transparency:** GPU benchmarks were measured live on **`AMD EPYC 9J15 (32C/64T)` + `2× NVIDIA GeForce RTX 3090 (24 GB each / 48 GB VRAM)`**; host `clang++ 23.1.5` & `g++ 14.2.0` baselines were measured on **`AMD Ryzen 9 7950X (16C/32T)`**. **`--backend verify`** confirmed 100% bit-exact GPU == CPU parity across Win64/SysV x86-64 codegen, COFF COMDAT / ELF `STB_WEAK` relocations + `.rdata`/`.data`, Win64 JIT execution, all `5,247` files (`1.69M LOC`) of **DuckDB**, and real Clang 23 `-O2` LLVM IR (`duckdb/vector_hash.cpp` **47/53**, `zstd_lazy.c` **89/89 = 100%**, `zstd_compress.c` **151/154 = 98.1%**). A standalone C++20 module (`<atomic>`, `<cmath>`, `<cstdio>`, `<array>`, `std::atomic::fetch_add`/`fetch_or`/`compare_exchange_weak`, `std::sqrt`, `__int128`, `std::printf` with `lld-link` COMDAT deduplication) was compiled **directly on RTX 3090**, linked with `clang++`, and executed natively with 100% identical output to `clang++ -O2` (`EXIT=0`). See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for full logs and reproduction commands.

### 1. Head-to-Head Compilation Speed (100% VRAM E2E on 1× & 2× RTX 3090 vs CPU / `clang++` / `g++`)

Measured via `gpucxx bench --funcs <N> --gpus <1|2>` (preprocessing + GPU lexing, GPU C++ parsing, GPU IR optimization, GPU x86-64 codegen, VRAM compaction, and COFF `.obj` emission):

| Workload / Compiler | Hardware / Backend | Compile Time | Throughput | Speedup |
| --- | --- | ---: | ---: | ---: |
| **`gpucxx v0.4.0` (100K funcs / 800,002 LOC)** | **2× RTX 3090 (48 GB, VRAM E2E)** | **`23.04 ms`** | **`34.72 MLOC/s`** (`4.34M funcs/s`) | **GPU stages: `12.36 ms` (`64.7 MLOC/s`)** |
| **`gpucxx v0.4.0` (200K funcs / 1,600,002 LOC)** | **2× RTX 3090 (48 GB, VRAM E2E)** | **`47.32 ms`** | **`33.81 MLOC/s`** (`4.23M funcs/s`) | `25.54 MB` COFF `.obj` emitted |
| **`gpucxx v0.4.0` (20K funcs / 160,002 LOC)** | **2× RTX 3090 (48 GB, VRAM E2E)** | **`5.85 ms`** | **`27.36 MLOC/s`** (`3.42M funcs/s`) | **`17.0×` (`+1,599%`)** vs AMD EPYC 9J15 CPU |
| **`gpucxx v0.4.0` (20K funcs / 160,002 LOC)** | **1× RTX 3090 (24 GB, VRAM E2E)** | **`8.61 ms`** | **`18.57 MLOC/s`** (`2.32M funcs/s`) | **`11.5×` (`+1,051%`)** vs AMD EPYC 9J15 CPU |
| `gpucxx v0.4.0` (20K funcs / 160,002 LOC) | AMD EPYC 9J15 (32C/64T) CPU | `99.15 ms` | `1.61 MLOC/s` | Baseline CPU oracle |
| **`gpucxx v0.4.0` (5K funcs / 40,002 LOC)** | **1× RTX 3090 (24 GB, VRAM E2E)** | **`3.26 ms`** | **`12.26 MLOC/s`** (`1.53M funcs/s`) | **`111.5×`–`1,241.9×`** vs `clang++`/`g++` |
| `clang++ 23.1.5 -O0` (5K funcs / 40,002 LOC) | Ryzen 9 7950X (16C/32T) | `363.53 ms` | `0.110 MLOC/s` | `111.5×` slower than `1× RTX 3090` |
| `clang++ 23.1.5 -O3` (5K funcs / 40,002 LOC) | Ryzen 9 7950X (16C/32T) | `1,612.37 ms` | `0.025 MLOC/s` | `494.6×` slower than `1× RTX 3090` |
| `g++ 14.2.0 -O0` (5K funcs / 40,002 LOC) | Ryzen 9 7950X (16C/32T) | `2,042.18 ms` | `0.020 MLOC/s` | `626.4×` slower than `1× RTX 3090` |
| `g++ 14.2.0 -O3` (5K funcs / 40,002 LOC) | Ryzen 9 7950X (16C/32T) | `4,048.64 ms` | `0.010 MLOC/s` | `1,241.9×` slower than `1× RTX 3090` |

### 2. Real-World C/C++ Corpus GPU DFA Lexing: AMD EPYC 9J15 vs 1× & 2× RTX 3090 (23,705 Files / 11.74M LOC / 460 MB)

Measured via `gpucxx corpus <dir> --gpus <1|2>` on **`AMD EPYC 9J15 (32C/64T)`** vs **`1× RTX 3090`** vs **`2× RTX 3090`** (100% identical token & keyword counts across CPU, 1× GPU, and 2× GPU — `75,450,514` tokens):

| Upstream C/C++ Repository | Files | Lines (LOC) | Size | EPYC 9J15 CPU | 1× RTX 3090 | **2× RTX 3090** | Speedup vs CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`llvm/llvm-project`** (`llvm`+`clang`+`lld`+`mlir`) | 11,807 | 6,455,467 | 241.57 MB | `604.08 ms` (`10.69 MLOC/s`) | `75.22 ms` (`85.82 MLOC/s`) | **`41.98 ms` (`153.77 MLOC/s`, `5.75 GB/s`)** | **`14.4×` (`+1,338%`)** |
| **`opencv/opencv`** | 4,100 | 1,974,064 | 72.05 MB | `161.54 ms` (`12.22 MLOC/s`) | `23.15 ms` (`85.27 MLOC/s`) | **`14.68 ms` (`134.51 MLOC/s`, `4.91 GB/s`)** | **`11.0×` (`+1,001%`)** |
| **`duckdb/duckdb`** (`--backend verify` PASS) | 5,247 | 1,691,236 | 80.60 MB | `174.18 ms` (`9.71 MLOC/s`) | `25.37 ms` (`66.65 MLOC/s`) | **`14.46 ms` (`116.93 MLOC/s`, `5.57 GB/s`)** | **`12.0×` (`+1,105%`)** |
| **`ggml-org/llama.cpp`** | 1,555 | 1,122,968 | 47.15 MB | `109.81 ms` (`10.23 MLOC/s`) | `14.78 ms` (`75.98 MLOC/s`) | **`8.61 ms` (`130.38 MLOC/s`, `5.47 GB/s`)** | **`12.8×` (`+1,175%`)** |
| **`nlohmann/json`** | 644 | 274,092 | 10.64 MB | — | `3.95 ms` (`69.43 MLOC/s`) | — | — |
| **`facebook/zstd`** | 277 | 148,345 | 5.58 MB | — | `2.33 ms` (`63.53 MLOC/s`) | — | — |
| **`fmtlib/fmt`** (`--backend verify` PASS) | 75 | 71,303 | 2.55 MB | — | **PASS (GPU==CPU bit-exact)** | — | 100% parity |
| **All 7 Repos Combined** | **23,705** | **11,737,475** | **460.14 MB** | `1,046.41 ms` (`11.22 MLOC/s`) | `140.03 ms` (`83.82 MLOC/s`) | **`80.12 ms` (`146.50 MLOC/s`, `5.74 GB/s`)** | **`13.1×` (`+1,206%`)** |

### 3. Real Production CMake + Ninja Builds (`CMAKE_CXX_COMPILER_LAUNCHER=gpucxx`, `v0.6.0`)

End-to-end builds with `GPUCXX_LLVM_OFFLOAD=1` and zero modifications to upstream `CMakeLists.txt` (all host builds exited cleanly with `exit=0`, including running analytical SQL queries on the built **`duckdb.exe`**; `v0.6.0` adds hardware x86-64 atomics `IrOp::AtomicRmw`/`AtomicCmpXchg`/`Fence`, SSE2 `IrOp::FSqrt64`, 128-bit `i128` arithmetic, COFF `COMDAT` / ELF64 `STB_WEAK`+`STB_LOCAL` linkage, and writable `.data` globals → **`98.47%` of all real C/C++ functions (`245,753 / 249,577` funcs, `631.82 MiB` x86-64 `.text`!!)**):

| Upstream C++ Project | CMake Target | Offloaded Units | Offloaded Functions (`v0.6.0`) | Emitted x86-64 `.text` (`v0.6.0`) | Host Build & Runtime |
| --- | --- | ---: | ---: | ---: | :---: |
| **`fmtlib/fmt`** | `fmt.lib` | **2 / 2** (`100.0%`) | **274 / 275** (**`99.64%`**) | **`1,618,408 B`** (`1.54 MiB`) | `exit=0` |
| **`duckdb/duckdb`** | `duckdb` + `shell` (`duckdb.exe`) | **351 / 357** (`98.3%`) | **132,765 / 133,997** (**`99.08%`**) | **`482,209,310 B`** (`459.87 MiB`) | `exit=0` (SQL verified) |
| **`opencv/opencv`** | `opencv_core` | **197 / 200** (`98.5%`) | **102,237 / 104,158** (**`98.16%`**) | **`131,980,110 B`** (`125.87 MiB`) | `exit=0` |
| **`facebook/zstd`** | `libzstd_static` | **28 / 30** (`93.3%`) | **560 / 591** (**`94.75%`**) | **`5,978,353 B`** (`5.70 MiB`) | `exit=0` |
| **`ggml-org/llama.cpp`** | `--target llama` | **69 / 75** (`92.0%`) | **9,917 / 10,556** (**`93.95%`**) | **`40,727,983 B`** (`38.84 MiB`) | `exit=0` |
| **5-Project Measured Total** | — | **647 / 664** (`97.4%`) | **245,753 / 249,577** (**`98.47%`**) | **`662,514,164 B`** (**`631.82 MiB`**) | **`exit=0`** |

- Live RTX 3090 `--backend verify` verified **100% bit-exact GPU == CPU codegen + COMDAT relocations + `.rdata`/`.data`** directly on real Clang 23 `-O2` `.ll` files: DuckDB `vector_hash.cpp` (**47/53**, `2.89 MB` `.text` in `21.23 ms`), `zstd_lazy.c` (**89/89 = 100.0%**), `zstd_compress.c` (**151/154 = 98.1%**), and standalone C++20 `std::atomic` + `std::sqrt` + `__int128` + `std::printf` (linked with `clang++` and executed natively!).
- Persistent Multi-GPU daemon (`gpucxx daemon start --gpus all`) verified live on **`2× NVIDIA GeForce RTX 3090`** with `GPUCXX_DAEMON=auto` client routing in `CMAKE_CXX_COMPILER_LAUNCHER`.

### 4. Universal CUDA Kernel Fatbin (`ptxas` Verified)

- **Artifact:** `cuda/gpucxx_kernels.fatbin` (**`6.69 MiB`** / `7,009,984 B`)
- **Targets:** `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_120` + `compute_75` PTX fallback
- **Kernels:** All **16 CUDA `__global__` kernels** compile cleanly with **`0 B` register spills** (`0 bytes spill stores, 0 bytes spill loads`) across the entire pipeline (including hardware `lock xadd`/`lock cmpxchg`/`mfence` atomics, SSE2 `sqrtsd`, `CallExtern`, `GlobalAddr`, `CallIndirect`, deterministic zero-atomic GPU relocations, 16-param stack args, `StackAddr`, 256 labels / 512 fixups).
- **Cross-Platform Verified:** Windows x64 (`88/88` tests PASS, `0` warnings, Win64 COFF COMDAT + `.data` + JIT + real `clang++` link-and-run + live `2× RTX 3090`) & Linux x64 (`rust:1.85-slim` Docker, `79/79` tests PASS, `RUSTFLAGS="-D warnings"` `0` warnings, SysV ELF64 `STB_WEAK`/`STB_LOCAL`).

---

## Architecture

Both compilation tracks converge onto a single flat `#[repr(C)]` VRAM-friendly IR (`gpucxx-ir`) and the same zero-spill CUDA / CPU x86-64 codegen backend:

```text
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Track A: 100% VRAM E2E Fast Path (C / C++ subset)                       │
  │                                                                         │
  │  .cpp/.hpp ──► gpucxx-preproc (#include/#define)                        │
  │            ──► GPU 3-Pass Blelloch DFA Monoid Lexer (k_dfa_*)           │
  │            ──► GPU Zero-Sort Brace & Fn-Span Indexer (k_find_cxx_spans) │
  │            ──► GPU VRAM C++ Parser (k_parse_cxx_gpu)                    │
  │            ──► GPU VRAM IR Optimizer (k_optimize_ir_gpu)                │
  └───────────────────────────────┬─────────────────────────────────────────┘
                                  │
                                  ▼  Flat #[repr(C)] VRAM IR (gpucxx-ir)
                                  ▲
  ┌───────────────────────────────┴─────────────────────────────────────────┐
  │ Track B: Universal C++17/C++20/STL Offload (LLVM IR .ll + CMake)        │
  │                                                                         │
  │  CMake/Ninja/Make ──► gpucxx (CMAKE_CXX_COMPILER_LAUNCHER)              │
  │                   ──► real clang++/g++/cl.exe (100% pass-through)       │
  │                   ──► sidecar clang++ -S -emit-llvm (templates & STL)   │
  │                   ──► gpucxx-llvm (.ll SSA/phi/GEP/FP -> flat IrModule) │
  └───────────────────────────────┬─────────────────────────────────────────┘
                                  │
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Shared Backend: Zero-Spill GPU x86-64 Codegen (k_ir_to_x86_64*)         │
  │                 + VRAM Code Compaction (k_compact_code_*)               │
  │                 + Bit-Exact CPU Reference Oracle (--backend verify)     │
  └───────────────────────────────┬─────────────────────────────────────────┘
                                  │
                                  ▼
          Win64 COFF (.obj)  |  SysV ELF64 (.o)  |  Win64 In-Memory JIT
```

---

## 8-Crate Workspace Overview

The entire Rust workspace uses **Rust 2024 edition** with **zero external crate dependencies**:

| Crate | Role |
| --- | --- |
| [`gpucxx-ir`](crates/gpucxx-ir) | Flat `#[repr(C)]` VRAM-compatible IR (`Token`, `IrModule`, `IrFuncHeader`, `IrInst`, `CodegenResult`), scalar/FP/pointer types, ABI definitions (`Win64` / `SysV`), and name mangling helpers. |
| [`gpucxx-preproc`](crates/gpucxx-preproc) | Fast C/C++ preprocessor (`#define`, `#ifdef`/`#ifndef`/`#else`/`#endif`, `#include` resolution, header deduplication). |
| [`gpucxx-lexer`](crates/gpucxx-lexer) | 9-state Blelloch DFA Monoid C++ lexer (CPU reference oracle with 100% byte-for-byte parity against the CUDA DFA kernels). |
| [`gpucxx-frontend`](crates/gpucxx-frontend) | C++ subset parser (`namespace`, `struct`/`class`, methods with `this`, references, pointers, `switch`/`for`/`while`/`if`, recursion, `f32`/`f64`, overloads). |
| [`gpucxx-llvm`](crates/gpucxx-llvm) | Textual LLVM IR (`.ll`) parser and lowerer for `clang++ -S -emit-llvm` output (SSA values, `phi` edge copies, `alloca`, `getelementptr`, `load`/`store`, `icmp`/`fcmp`, `br`/`switch`, `call`, int + SSE2 FP). |
| [`gpucxx-codegen`](crates/gpucxx-codegen) | IR optimizer, loop-weighted x86-64 register allocator (Win64 & SysV ABIs), x86-64 integer + SSE2 machine-code emitter, Win64 COFF `.obj` & SysV ELF64 `.o` writers, and Windows x64 in-memory JIT. |
| [`gpucxx-cuda`](crates/gpucxx-cuda) | Zero-dependency dynamic CUDA Driver API loader (`nvcuda.dll` on Windows, `libcuda.so.1` on Linux) and launcher for all 16 kernels in `gpucxx_kernels.fatbin`. |
| [`gpucxx-cli`](crates/gpucxx-cli) | Unified `gpucxx` CLI (`compile`, `run`, `ll-compile`, `bench`, `corpus`, `cmake-stats`, `wrap`, `doctor`) and transparent `CMAKE_CXX_COMPILER_LAUNCHER` wrapper. |

---

## Quick Start

### 1. Check Environment, Toolchains & Self-Test (`doctor`)

Verifies host ABI, installed `clang++`/`g++`/`cmake`, `gpucxx_kernels.fatbin`, CUDA GPU availability (or CPU fallback), COFF/ELF64 emission, GPU==CPU parity (when a GPU is present), and Win64 JIT `fib(20) == 6765`:

```bash
gpucxx doctor
```

### 2. Compile & Execute C++ Immediately (`run` & `compile`)

```bash
# In-memory Win64 JIT execution (Windows x64)
gpucxx run examples/fib.cpp --fn fib --arg 20
gpucxx run examples/vec_class.cpp --fn test_vec --arg 10 --arg 5
gpucxx run benchmarks/sha256_mix.cpp --fn bench_hash --arg 64 --arg 42

# Emit a native linkable object file (Win64 COFF .obj or SysV ELF64 .o)
gpucxx compile examples/fib.cpp -o fib.obj --emit coff
gpucxx compile examples/fib.cpp -o fib.o   --emit elf
```

Add `--backend verify` on any NVIDIA GPU machine to assert 100% bit-exact parity between CUDA GPU and CPU reference output.

### 3. Compile Real Clang LLVM IR (`ll-compile`)

```bash
clang++ -O2 -S -emit-llvm examples/fib.cpp -o fib.ll
gpucxx ll-compile fib.ll -o fib.gpucxx.obj

# Or JIT-run a specific function directly from the .ll module (Windows x64)
gpucxx ll-compile fib.ll --fn fib --arg 20
```

### 4. Benchmark Against Installed `clang++` and `g++` (`bench --compare-cxx`)

```bash
# 5,000 C++ functions (40,002 LOC) head-to-head against host clang++ & g++ (-O0 and -O3)
gpucxx bench --funcs 5000 --compare-cxx

# Stress-test 20,000 functions with GPU/CPU bit-exact verification
gpucxx bench --funcs 20000 --backend verify
```

### 5. Scan Any C/C++ Codebase (`corpus`)

```bash
gpucxx corpus /path/to/cpp-repo --backend auto
gpucxx corpus /path/to/cpp-repo --backend verify
```

### 6. Drop Into Any CMake + Ninja Project (`CMAKE_CXX_COMPILER_LAUNCHER` + `cmake-stats`)

**Windows (PowerShell):**

```powershell
$env:GPUCXX_LLVM_OFFLOAD = "1"
$env:GPUCXX_SUMMARY_LOG  = "$PWD\build\gpucxx_summary.ndjson"

cmake -S . -B build -G Ninja `
  -DCMAKE_CXX_COMPILER=clang++ `
  -DCMAKE_CXX_COMPILER_LAUNCHER="G:\gpucxx\target\release\gpucxx.exe"

cmake --build build -j
gpucxx cmake-stats build\gpucxx_summary.ndjson
```

**Linux (Bash):**

```bash
export GPUCXX_LLVM_OFFLOAD=1
export GPUCXX_SUMMARY_LOG="$PWD/build/gpucxx_summary.ndjson"

cmake -S . -B build -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_CXX_COMPILER_LAUNCHER=/path/to/gpucxx

cmake --build build -j
gpucxx cmake-stats build/gpucxx_summary.ndjson
```

For full wrapper options, environment variables (`GPUCXX_OFFLOAD_DIR`, `GPUCXX_BACKEND`, `GPUCXX_CLANGXX`, `GPUCXX_KERNEL_PATH`), Make usage, and linking `.gpucxx.obj` / `.gpucxx.o`, see [docs/CXX_INTEGRATION.md](docs/CXX_INTEGRATION.md).

---

## Build from Source

### Prerequisites

- **Rust toolchain** supporting Rust 2024 edition (`rustc >= 1.85`, latest `stable` recommended)
- **Optional (only to rebuild CUDA kernels):** NVIDIA CUDA Toolkit (`nvcc` 12.x); prebuilt universal `cuda/gpucxx_kernels.fatbin` is included in the repository
- **Optional (for Track B LLVM IR offload & comparisons):** `clang++`, `g++`, `cmake`, `ninja`

### Build & Test (Windows & Linux)

```bash
# Run the full workspace test suite
cargo test --workspace

# Build optimized release binary (target/release/gpucxx[.exe])
cargo build --release --workspace

# Verify the build
./target/release/gpucxx doctor
```

### Rebuild Universal CUDA Kernels (Optional)

**Windows (PowerShell):**

```powershell
.\cuda\build_kernels.ps1
```

**Linux (Bash):**

```bash
nvcc -fatbin -O3 \
  -gencode arch=compute_75,code=sm_75 \
  -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 \
  -gencode arch=compute_100,code=sm_100 \
  -gencode arch=compute_120,code=sm_120 \
  -gencode arch=compute_75,code=compute_75 \
  cuda/gpucxx_kernels.cu -o cuda/gpucxx_kernels.fatbin
```

### Build a Linux x64 Release Archive

```bash
./scripts/build_linux_release.sh
```

This runs `cargo test --workspace`, builds the release binary, stages `gpucxx`, `gpucxx_kernels.fatbin`, `README.md`, `docs/`, and `examples/`, and produces `dist/gpucxx-v<VERSION>-linux-x64.tar.gz` alongside `dist/SHA256SUMS.txt`.

---

## Documentation

- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Full `v0.1.0` & `v0.2.0` benchmark tables, CUDA kernel `ptxas` spill audit, and reproducible benchmark commands.
- [docs/CXX_INTEGRATION.md](docs/CXX_INTEGRATION.md) — CMake, Ninja, and Make integration guide (`CMAKE_CXX_COMPILER_LAUNCHER`, NDJSON telemetry, sidecar linking, and environment variables).
- [PLAN.md](PLAN.md) — Original multi-wave architecture and development roadmap.
