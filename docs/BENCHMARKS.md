# `gpucxx` Benchmarks & Reproducibility Guide

This document records verified benchmark results across **`v0.1.0`**, **`v0.2.0`**, and **`v0.3.0`** (including live **NVIDIA GeForce RTX 3090 24 GB** measurements), lists the CUDA kernel `ptxas` spill audit, and provides exact commands to reproduce every benchmark.

---

## 1. Verified `v0.3.0` Live RTX 3090 & Real CMake Benchmarks

### 1.1 Synthetic Multi-Function C++ Throughput (`bench --compare-cxx` & 100% VRAM E2E)

**Workload:** `gpucxx bench --funcs <N>` — generates `N` `extern "C"` C++ functions with loops and arithmetic, then compiles to a native COFF `.obj` (or ELF64 `.o`) file.

| Release / Mode | Backend | Functions / LOC | Compile Time | Throughput | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| **`gpucxx v0.3.0` (100% VRAM E2E)** | **RTX 3090 (`sm_86`)** | 100,000 / 800,002 | **`38.70 ms`** | **`20.67 MLOC/s`** (`2.58M funcs/s`) | GPU stages: `24.26 ms` (`33.0 MLOC/s`) |
| **`gpucxx v0.3.0` (100% VRAM E2E)** | **RTX 3090 (`sm_86`)** | 200,000 / 1,600,002 | **`77.90 ms`** | **`20.54 MLOC/s`** (`2.57M funcs/s`) | `25.54 MB` COFF `.obj` |
| **`gpucxx v0.3.0` (100% VRAM E2E)** | **RTX 3090 (`sm_86`)** | 20,000 / 160,002 | **`8.77 ms`** | **`18.25 MLOC/s`** (`2.28M funcs/s`) | **`11.3×`** vs EPYC CPU (`99.15 ms`) |
| **`gpucxx v0.3.0` (100% VRAM E2E)** | **RTX 3090 (`sm_86`)** | 5,000 / 40,002 | **`3.26 ms`** | **`12.26 MLOC/s`** (`1.53M funcs/s`) | **`111.5×`–`1,241.9×`** vs `clang++`/`g++` |
| `gpucxx v0.3.0` | EPYC 64T CPU oracle | 20,000 / 160,002 | `99.15 ms` | `1.61 MLOC/s` | Baseline CPU |
| `gpucxx v0.1.0` / `v0.2.0` | Local CPU oracle | 5,000 / 40,002 | `25.17 ms` | `1.59 MLOC/s` | `14.4×`–`160.8×` vs `clang++`/`g++` |
| `clang++ 23.1.5 -O0` | Host CPU | 5,000 / 40,002 | `363.53 ms` | `0.110 MLOC/s` | `111.5×` slower than RTX 3090 |
| `clang++ 23.1.5 -O3` | Host CPU | 5,000 / 40,002 | `1,612.37 ms` | `0.025 MLOC/s` | `494.6×` slower than RTX 3090 |
| `g++ 14.2.0 -O0` | Host CPU | 5,000 / 40,002 | `2,042.18 ms` | `0.020 MLOC/s` | `626.4×` slower than RTX 3090 |
| `g++ 14.2.0 -O3` | Host CPU | 5,000 / 40,002 | `4,048.64 ms` | `0.010 MLOC/s` | `1,241.9×` slower than RTX 3090 |

### 1.2 Real-World C/C++ Corpus GPU DFA Lexing on RTX 3090 (`gpucxx corpus`)

Measured on **NVIDIA GeForce RTX 3090** vs **64-thread AMD EPYC** CPU across 5 upstream GitHub C/C++ repositories (**6,651 files, 3,590,772 LOC, 137.97 MB, 22,771,398 tokens**):

| Upstream Repository | Files | Lines (LOC) | Size | RTX 3090 Time | RTX 3090 Throughput | EPYC CPU Time | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`fmtlib/fmt`** (`--backend verify`) | 75 | 71,303 | 2.55 MB | `10.97 ms` *(verify)* | **PASS (GPU==CPU bit-exact)** | — | 100% parity |
| **`facebook/zstd`** | 277 | 148,345 | 5.58 MB | **`2.33 ms`** | **`63.53 MLOC/s`** (`2.39 GB/s`) | — | — |
| **`nlohmann/json`** | 644 | 274,092 | 10.64 MB | **`3.95 ms`** | **`69.43 MLOC/s`** (`2.70 GB/s`) | — | — |
| **`ggml-org/llama.cpp`** | 1,555 | 1,122,968 | 47.15 MB | **`14.78 ms`** | **`75.98 MLOC/s`** (`3.19 GB/s`) | `109.81 ms` (`10.23 MLOC/s`) | **`7.43×`** |
| **`opencv/opencv`** | 4,100 | 1,974,064 | 72.05 MB | **`23.01 ms`** | **`85.77 MLOC/s`** (`3.13 GB/s`) | `161.54 ms` (`12.22 MLOC/s`) | **`7.02×`** |
| **All 5 Repos Combined** | **6,651** | **3,590,772** | **137.97 MB** | **`64.02 ms`** | **`56.09 MLOC/s`** (`2.16 GB/s`) | — | — |

### 1.3 Real Production CMake + Ninja Builds (`v0.2.0` vs `v0.3.0`)

**Configuration:** `CMAKE_CXX_COMPILER_LAUNCHER=gpucxx` with `GPUCXX_LLVM_OFFLOAD=1` and `GPUCXX_SUMMARY_LOG=<path>`. Zero changes to upstream `CMakeLists.txt` or C++ source files.

| Upstream Project | Build Target | `v0.2.0` Funcs | `v0.3.0` Funcs | `v0.2.0` `.text` | **`v0.3.0` `.text`** | `.text` Gain | Host Build |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`ggml-org/llama.cpp`** | `--target llama` | 892 / 10,556 (`8.5%`) | **964 / 10,560 (`9.1%`)** | `829,954 B` | **`2,908,980 B`** (`2.77 MB`) | **`3.51×`** | `exit=0` |
| **`facebook/zstd`** | `libzstd_static` | 112 / 591 (`19.0%`) | **135 / 591 (`22.8%`)** | `153,408 B` | **`243,297 B`** (`237.6 KB`) | **`1.59×`** | `exit=0` |
| **`fmtlib/fmt`** | `fmt.lib` | 8 / 278 (`2.9%`) | **11 / 275 (`4.0%`)** | `4,381 B` | **`9,873 B`** (`9.6 KB`) | **`2.25×`** | `exit=0` |
| **`opencv/opencv`** | `opencv_core` | — | *202 Ninja steps* | — | *Smoke verified* | *New* | `exit=0` |
| **3-Project Combined Total** | — | **1,012 / 11,425** | **1,110 / 11,426** | **`987,743 B`** (`0.94 MB`) | **`3,162,150 B`** (**`3.02 MB`**) | **`3.20×`** | **`exit=0`** |

Notable `v0.3.0` per-unit highlights:
- `llama.cpp/ggml/src/ggml-quants.c`: **26/103** real quantization kernels = **`1,543,530 B` (1.47 MB `.text`)** offloaded in a single unit!
- `llama.cpp/src/llama-model.cpp`: **137/1,040** funcs (`89.8 KB`), `ops.cpp`: **20/152** (`183.5 KB`), `llama-quant.cpp`: **21/440** (`158.7 KB`).
- `zstd/lib/common/xxhash.c`: **15/19 (`78.9%` = 100% of non-malloc/free funcs)**, `zstd_compress.c`: **43/155 (`43.8 KB`)**, `zstd_lazy.c`: **6/89 (`56.3 KB`)**.

---

### 1.4 Release Evolution Summary (`v0.1.0` → `v0.3.0`)

| Milestone | Key Capabilities Verified | Fatbin Size | `ptxas` Spills |
| --- | --- | ---: | :---: |
| **`v0.1.0`** | 7-crate foundation, Blelloch DFA lexer, C++ subset frontend, Win64 COFF / SysV ELF64 emitters, Win64 JIT, 27/27 tests PASS, `14.4×`–`160.8×` vs `clang++`/`g++` on CPU oracle | `5.68 MB` (`5,684,400 B`) | **`0 B`** |
| **`v0.2.0`** | 100% VRAM E2E GPU C++ pipeline (16 CUDA kernels), Clang LLVM IR (`.ll`) lowerer (`gpucxx-llvm`), `CMAKE_CXX_COMPILER_LAUNCHER` wrapper + `cmake-stats`, 1,012 real functions (`0.94 MB`) offloaded across `llama.cpp` / `zstd` / `fmt` | `7.42 MB` (`7,416,200 B`) | **`0 B`** |
| **`v0.3.0`** | Live **RTX 3090** verified (`20.67 MLOC/s` E2E, `85.77 MLOC/s` on `opencv`, 100% `--backend verify` parity on real `.ll`); `PreprocCache` + zero-copy fast path; `template<typename T>`, lvalue refs `T&`, Itanium mangling; inline `memcpy`/`memmove`/`memset`, small-vector SLP, `sret`, overflow/sat intrinsics, CFG jump-threading → **`3.02 MB` (`3.20×`)** real `.text` offloaded; Linux x64 release verified (`0` warnings) | `7.42 MB` (`7,416,200 B`) | **`0 B`** |

---

### 1.5 CUDA Kernel `ptxas` Audit (`cuda/gpucxx_kernels.cu`)

Compiled with `nvcc -fatbin -O3` for `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_120` + `compute_75` PTX fallback (`cuda/gpucxx_kernels.fatbin`, `7,416,200 B`):

| Pipeline Stage | CUDA `__global__` Kernels (16 total) | Spill Stores / Loads |
| --- | --- | :---: |
| **Blelloch DFA Monoid Lexer** | `k_dfa_block_scan`, `k_dfa_scan_blocks`, `k_dfa_apply_prefix`, `k_token_stats_gpu` | `0 B / 0 B` |
| **Brace & Function-Span Indexer** | `k_brace_block_scan`, `k_brace_scan_blocks`, `k_cxx_span_count_blocks`, `k_u32_scan_blocks`, `k_find_cxx_spans_ordered` | `0 B / 0 B` |
| **VRAM C++ Parser & IR Optimizer** | `k_parse_cxx_gpu`, `k_optimize_ir_gpu` | `0 B / 0 B` |
| **Zero-Spill x86-64 Codegen** | `k_ir_to_x86_64_small`, `k_ir_to_x86_64` | `0 B / 0 B` |
| **VRAM Code Compaction** | `k_compact_code_block_sums`, `k_compact_code_scan_blocks`, `k_compact_code_copy` | `0 B / 0 B` |

---

### 1.6 Live RTX 3090 GPU Stand Verification Matrix (`v0.3.0`)

| Benchmark | Command | RTX 3090 Result | Verify Parity |
| --- | --- | --- | :---: |
| Doctor & Self-Test | `gpucxx doctor` | **ALL CHECKS PASSED** (`Win64 928 B` & `SysV 928 B`, `fib(20)=6765`) | **PASS** |
| Standalone C++ JIT Verify | `gpucxx run examples/{fib,vec_class}.cpp & benchmarks/sha256_mix.cpp --backend verify` | `fib(20)=6765`, `test_vec(7,11)=212`, `bench_hash(16,42)=177074910123643` | **PASS** |
| Real Clang `-O2` `.ll` Verify | `gpucxx ll-compile {xxhash,zstd_compress}.ll --backend verify` | `xxhash`: **15/19** (`11.31 ms`), `zstd_compress`: **49/154** (`12.17 ms`) | **PASS** |
| 5K-Func VRAM E2E | `gpucxx bench --funcs 5000` | **`3.26 ms`** (`12.26 MLOC/s`, `1.53M funcs/s`) | — |
| 20K-Func VRAM E2E | `gpucxx bench --funcs 20000` | **`8.77 ms`** (`18.25 MLOC/s`, `2.28M funcs/s`) | — |
| 100K-Func VRAM E2E | `gpucxx bench --funcs 100000` | **`38.70 ms`** (`20.67 MLOC/s`, `2.58M funcs/s`) | — |
| 200K-Func VRAM E2E | `gpucxx bench --funcs 200000` | **`77.90 ms`** (`20.54 MLOC/s`, `2.57M funcs/s`) | — |
| Real Corpus Lexing | `gpucxx corpus <dir> --backend {verify,gpu}` | `opencv`: **`85.77 MLOC/s`**, `llama.cpp`: **`75.98 MLOC/s`**, `fmt` verify **PASS** | **PASS** |

---

## 2. Reproducible Benchmark Commands

First build the release binary from the repository root:

```bash
cargo build --release --workspace
./target/release/gpucxx doctor
```

### 2.1 `bench --compare-cxx` (Synthetic Multi-Function Head-to-Head)

```bash
# Default local comparison (5,000 functions / 40,002 LOC)
./target/release/gpucxx bench --funcs 5000 --compare-cxx

# Explicit CPU-oracle run (reproduces the verified CPU baseline on any machine)
./target/release/gpucxx bench --funcs 5000 --backend cpu --compare-cxx

# GPU-accelerated run + bit-exact GPU==CPU verification (requires NVIDIA GPU)
./target/release/gpucxx bench --funcs 20000 --backend verify
./target/release/gpucxx bench --funcs 100000 --backend gpu
```

### 2.2 `corpus` (Real C/C++ Repository Lexing & Token Counting)

Scans `.cpp`, `.cc`, `.cxx`, `.c`, `.hpp`, `.h`, `.hh`, and `.hxx` files recursively (skipping `.git`, `build`, `target`):

```bash
# Auto-selects CUDA GPU if available, otherwise CPU reference oracle
./target/release/gpucxx corpus /path/to/llama.cpp --backend auto

# Bit-exact verification of GPU DFA states & token counts against CPU
./target/release/gpucxx corpus /path/to/llama.cpp --backend verify
```

### 2.3 `ll-compile` (Clang LLVM IR `.ll` Lowering & Codegen)

Generate textual LLVM IR with `clang++` and measure `gpucxx-llvm` lowering + x86-64 codegen:

```bash
# Emit textual LLVM IR from a C++ file
clang++ -std=c++17 -O2 -S -emit-llvm benchmarks/sha256_mix.cpp -o sha256_mix.ll

# Lower & compile to native object file
./target/release/gpucxx ll-compile sha256_mix.ll -o sha256_mix.gpucxx.obj --backend auto

# Verify GPU==CPU machine-code parity (requires NVIDIA GPU)
./target/release/gpucxx ll-compile sha256_mix.ll -o sha256_mix.gpucxx.obj --backend verify

# Windows x64: also JIT-execute an exported function directly from the .ll module
.\target\release\gpucxx.exe ll-compile sha256_mix.ll --fn bench_hash --arg 64 --arg 42
```

### 2.4 Real CMake + Ninja Builds (`fmt`, `zstd`, `llama.cpp`)

#### Windows (PowerShell)

```powershell
$gpucxx = "G:\gpucxx\target\release\gpucxx.exe"
$env:GPUCXX_LLVM_OFFLOAD = "1"

# 1. fmtlib/fmt (fmt.lib)
$env:GPUCXX_SUMMARY_LOG = "$PWD\fmt-build\gpucxx_summary.ndjson"
cmake -S fmt -B fmt-build -G Ninja `
  -DCMAKE_CXX_COMPILER=clang++ `
  -DCMAKE_CXX_COMPILER_LAUNCHER="$gpucxx" `
  -DFMT_TEST=OFF -DFMT_DOC=OFF
cmake --build fmt-build -j
& $gpucxx cmake-stats fmt-build\gpucxx_summary.ndjson

# 2. facebook/zstd (libzstd_static)
$env:GPUCXX_SUMMARY_LOG = "$PWD\zstd-build\gpucxx_summary.ndjson"
cmake -S zstd\build\cmake -B zstd-build -G Ninja `
  -DCMAKE_C_COMPILER=clang `
  -DCMAKE_CXX_COMPILER=clang++ `
  -DCMAKE_C_COMPILER_LAUNCHER="$gpucxx" `
  -DCMAKE_CXX_COMPILER_LAUNCHER="$gpucxx" `
  -DZSTD_BUILD_PROGRAMS=OFF -DZSTD_BUILD_TESTS=OFF -DZSTD_BUILD_SHARED=OFF
cmake --build zstd-build --target libzstd_static -j
& $gpucxx cmake-stats zstd-build\gpucxx_summary.ndjson

# 3. ggml-org/llama.cpp (--target llama)
$env:GPUCXX_SUMMARY_LOG = "$PWD\llama-build\gpucxx_summary.ndjson"
cmake -S llama.cpp -B llama-build -G Ninja `
  -DCMAKE_C_COMPILER=clang `
  -DCMAKE_CXX_COMPILER=clang++ `
  -DCMAKE_C_COMPILER_LAUNCHER="$gpucxx" `
  -DCMAKE_CXX_COMPILER_LAUNCHER="$gpucxx" `
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_OPENMP=OFF
cmake --build llama-build --target llama -j
& $gpucxx cmake-stats llama-build\gpucxx_summary.ndjson
```

#### Linux (Bash)

```bash
GPUCXX="/path/to/gpucxx/target/release/gpucxx"
export GPUCXX_LLVM_OFFLOAD=1

# 1. fmtlib/fmt
export GPUCXX_SUMMARY_LOG="$PWD/fmt-build/gpucxx_summary.ndjson"
cmake -S fmt -B fmt-build -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_CXX_COMPILER_LAUNCHER="$GPUCXX" \
  -DFMT_TEST=OFF -DFMT_DOC=OFF
cmake --build fmt-build -j
"$GPUCXX" cmake-stats fmt-build/gpucxx_summary.ndjson

# 2. facebook/zstd
export GPUCXX_SUMMARY_LOG="$PWD/zstd-build/gpucxx_summary.ndjson"
cmake -S zstd/build/cmake -B zstd-build -G Ninja \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_C_COMPILER_LAUNCHER="$GPUCXX" \
  -DCMAKE_CXX_COMPILER_LAUNCHER="$GPUCXX" \
  -DZSTD_BUILD_PROGRAMS=OFF -DZSTD_BUILD_TESTS=OFF -DZSTD_BUILD_SHARED=OFF
cmake --build zstd-build --target libzstd_static -j
"$GPUCXX" cmake-stats zstd-build/gpucxx_summary.ndjson

# 3. ggml-org/llama.cpp
export GPUCXX_SUMMARY_LOG="$PWD/llama-build/gpucxx_summary.ndjson"
cmake -S llama.cpp -B llama-build -G Ninja \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_C_COMPILER_LAUNCHER="$GPUCXX" \
  -DCMAKE_CXX_COMPILER_LAUNCHER="$GPUCXX" \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_OPENMP=OFF
cmake --build llama-build --target llama -j
"$GPUCXX" cmake-stats llama-build/gpucxx_summary.ndjson
```

---

## 3. Standalone Kernel Correctness & Execution (`benchmarks/sha256_mix.cpp`)

`benchmarks/sha256_mix.cpp` implements a portable 32-bit masked SHA-256-inspired ARX/Ch/Maj/Sigma mixing kernel for cross-compiler output verification:

```bash
# Windows x64 JIT run
.\target\release\gpucxx.exe run benchmarks/sha256_mix.cpp --fn bench_hash --arg 64 --arg 42

# Linux x64 ELF64 object emission
./target/release/gpucxx compile benchmarks/sha256_mix.cpp --emit elf -o sha256_mix.o
```
