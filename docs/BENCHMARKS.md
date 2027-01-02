# `gpucxx` Benchmarks & Reproducibility Guide

This document records verified benchmark results across **`v0.1.0`** → **`v0.11.0`** (including live **`AMD EPYC 9J15 (32C/64T)`** vs **`1× & 2× NVIDIA GeForce RTX 3090 (24 GB / 48 GB)`** across **8 upstream repositories / `14.87M LOC`** including **Betaflight** & **DuckDB**, **cached `MakePlan` `gpucxx make-fast` (`25.3×`), default `GPUCXX_DAEMON=auto` L1 RAM / L2 Disk caching & Clang/GCC/ARM Auto-PCH** on `zstd`, `{fmt}`, and `Betaflight STM32H743`, **Lean 4 formal verification (`84` theorems, `0 sorryAx`)**, **128-reg GPU IR optimizer (`0 B` spills)**, and **5 real CMake + Ninja projects / `249.6K` C/C++ functions**), lists the CUDA kernel `ptxas` spill audit, and provides exact commands to reproduce every benchmark.

---

## 1. Verified `v0.4.0` Live 1× & 2× RTX 3090 & Real CMake Benchmarks

### 1.1 Synthetic Multi-Function C++ Throughput (`bench --gpus <1|2>` & `--compare-cxx`)

| Release / Mode | Hardware / Backend | Functions / LOC | Compile Time | Throughput | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| **`gpucxx v0.4.0` (100% VRAM E2E)** | **2× RTX 3090 (48 GB)** | 100,000 / 800,002 | **`23.04 ms`** | **`34.72 MLOC/s`** (`4.34M funcs/s`) | GPU stages: `12.36 ms` (`64.7 MLOC/s`) |
| **`gpucxx v0.4.0` (100% VRAM E2E)** | **2× RTX 3090 (48 GB)** | 200,000 / 1,600,002 | **`47.32 ms`** | **`33.81 MLOC/s`** (`4.23M funcs/s`) | `25.54 MB` COFF `.obj` |
| **`gpucxx v0.4.0` (100% VRAM E2E)** | **2× RTX 3090 (48 GB)** | 20,000 / 160,002 | **`5.85 ms`** | **`27.36 MLOC/s`** (`3.42M funcs/s`) | **`17.0×`** vs AMD EPYC 9J15 CPU |
| **`gpucxx v0.4.0` (100% VRAM E2E)** | **1× RTX 3090 (24 GB)** | 100,000 / 800,002 | `37.23 ms` | `21.49 MLOC/s` (`2.69M funcs/s`) | — |
| **`gpucxx v0.4.0` (100% VRAM E2E)** | **1× RTX 3090 (24 GB)** | 20,000 / 160,002 | `8.61 ms` | `18.57 MLOC/s` (`2.32M funcs/s`) | **`11.5×`** vs AMD EPYC 9J15 CPU |
| **`gpucxx v0.4.0` (100% VRAM E2E)** | **1× RTX 3090 (24 GB)** | 5,000 / 40,002 | **`3.26 ms`** | **`12.26 MLOC/s`** (`1.53M funcs/s`) | **`111.5×`–`1,241.9×`** vs `clang++`/`g++` |
| `gpucxx v0.4.0` | AMD EPYC 9J15 (32C/64T) | 20,000 / 160,002 | `99.15 ms` | `1.61 MLOC/s` | Baseline CPU |
| `clang++ 23.1.5 -O0` | Ryzen 9 7950X (16C/32T) | 5,000 / 40,002 | `363.53 ms` | `0.110 MLOC/s` | `111.5×` slower than `1× RTX 3090` |
| `clang++ 23.1.5 -O3` | Ryzen 9 7950X (16C/32T) | 5,000 / 40,002 | `1,612.37 ms` | `0.025 MLOC/s` | `494.6×` slower than `1× RTX 3090` |
| `g++ 14.2.0 -O0` | Ryzen 9 7950X (16C/32T) | 5,000 / 40,002 | `2,042.18 ms` | `0.020 MLOC/s` | `626.4×` slower than `1× RTX 3090` |
| `g++ 14.2.0 -O3` | Ryzen 9 7950X (16C/32T) | 5,000 / 40,002 | `4,048.64 ms` | `0.010 MLOC/s` | `1,241.9×` slower than `1× RTX 3090` |

### 1.2 Real-World C/C++ Corpus GPU DFA Lexing: AMD EPYC 9J15 vs 1× & 2× RTX 3090

Measured across 7 upstream GitHub C/C++ repositories (**23,705 files, 11,737,475 LOC, 460.14 MB, 75,450,514 tokens** — 100% identical token & keyword counts across CPU, 1× GPU, and 2× GPU):

| Upstream Repository | Files | Lines (LOC) | Size | EPYC 9J15 CPU | 1× RTX 3090 | **2× RTX 3090** | Speedup vs CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`llvm/llvm-project`** (`llvm`+`clang`+`lld`+`mlir`) | 11,807 | 6,455,467 | 241.57 MB | `604.08 ms` (`10.69 MLOC/s`) | `75.22 ms` (`85.82 MLOC/s`) | **`41.98 ms` (`153.77 MLOC/s`, `5.75 GB/s`)** | **`14.4×` (`+1,338%`)** |
| **`opencv/opencv`** | 4,100 | 1,974,064 | 72.05 MB | `161.54 ms` (`12.22 MLOC/s`) | `23.15 ms` (`85.27 MLOC/s`) | **`14.68 ms` (`134.51 MLOC/s`, `4.91 GB/s`)** | **`11.0×` (`+1,001%`)** |
| **`duckdb/duckdb`** (`--backend verify` PASS) | 5,247 | 1,691,236 | 80.60 MB | `174.18 ms` (`9.71 MLOC/s`) | `25.37 ms` (`66.65 MLOC/s`) | **`14.46 ms` (`116.93 MLOC/s`, `5.57 GB/s`)** | **`12.0×` (`+1,105%`)** |
| **`ggml-org/llama.cpp`** | 1,555 | 1,122,968 | 47.15 MB | `109.81 ms` (`10.23 MLOC/s`) | `14.78 ms` (`75.98 MLOC/s`) | **`8.61 ms` (`130.38 MLOC/s`, `5.47 GB/s`)** | **`12.8×` (`+1,175%`)** |
| **`nlohmann/json`** | 644 | 274,092 | 10.64 MB | — | `3.95 ms` (`69.43 MLOC/s`) | — | — |
| **`facebook/zstd`** | 277 | 148,345 | 5.58 MB | — | `2.33 ms` (`63.53 MLOC/s`) | — | — |
| **`fmtlib/fmt`** (`--backend verify` PASS) | 75 | 71,303 | 2.55 MB | — | **PASS (GPU==CPU bit-exact)** | — | 100% parity |
| **All 7 Repos Combined** | **23,705** | **11,737,475** | **460.14 MB** | `1,046.41 ms` (`11.22 MLOC/s`) | `140.03 ms` (`83.82 MLOC/s`) | **`80.12 ms` (`146.50 MLOC/s`, `5.74 GB/s`)** | **`13.1×` (`+1,206%`)** |

### 1.3 Real Production CMake + Ninja Builds (`v0.2.0` → `v0.5.0` → `v0.6.0`)

| Upstream Project | Target | `v0.5.0` Funcs | **`v0.6.0` Units** | **`v0.6.0` Funcs** | **`v0.6.0` `.text`** | Host Build & Runtime |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| **`fmtlib/fmt`** | `fmt.lib` | `234 / 275` (`85.1%`) | **2 / 2** (`100%`) | **274 / 275** (**`99.64%`**) | **`1,618,408 B`** (`1.54 MiB`) | `exit=0` |
| **`duckdb/duckdb`** | `duckdb` + `shell` (`duckdb.exe`) | — *(added in v0.6)* | **351 / 357** (`98.3%`) | **132,765 / 133,997** (**`99.08%`**) | **`482,209,310 B`** (`459.87 MiB`) | `exit=0` (SQL verified) |
| **`opencv/opencv`** | `opencv_core` | *Smoke verified* | **197 / 200** (`98.5%`) | **102,237 / 104,158** (**`98.16%`**) | **`131,980,110 B`** (`125.87 MiB`) | `exit=0` |
| **`facebook/zstd`** | `libzstd_static` | `560 / 591` (`94.8%`) | **28 / 30** (`93.3%`) | **560 / 591** (**`94.75%`**) | **`5,978,353 B`** (`5.70 MiB`) | `exit=0` |
| **`ggml-org/llama.cpp`** | `--target llama` | `9,412 / 10,560` (`89.1%`) | **69 / 75** (`92.0%`) | **9,917 / 10,556** (**`93.95%`**) | **`40,727,983 B`** (`38.84 MiB`) | `exit=0` |
| **5-Project Combined Total** | — | `10,206 / 11,426` (`89.3%`) | **647 / 664** (`97.4%`) | **245,753 / 249,577** (**`98.47%`**) | **`662,514,164 B`** (**`631.82 MiB`**) | **`exit=0`** |

---

### 1.4 Release Evolution Summary (`v0.1.0` → `v0.5.0`)

| Milestone | Key Capabilities Verified | Fatbin Size | `ptxas` Spills |
| --- | --- | ---: | :---: |
| **`v0.1.0`** | 7-crate foundation, Blelloch DFA lexer, C++ subset frontend, Win64 COFF / SysV ELF64 emitters, Win64 JIT, 27/27 tests PASS | `5.68 MB` (`5,684,400 B`) | **`0 B`** |
| **`v0.2.0`** | 100% VRAM E2E GPU C++ pipeline (16 CUDA kernels), Clang LLVM IR (`.ll`) lowerer (`gpucxx-llvm`), `CMAKE_CXX_COMPILER_LAUNCHER`, `0.94 MB` real `.text` offloaded | `7.42 MB` (`7,416,200 B`) | **`0 B`** |
| **`v0.3.0`** | Live RTX 3090 verified (`20.67 MLOC/s` E2E, `85.77 MLOC/s` OpenCV); `PreprocCache`, `template<typename T>`, `T&`, Itanium mangling; inline `memcpy`/`memset`, SLP vectors, `sret`, overflow/sat intrinsics, CFG jump-threading → `3.02 MB` real `.text`; Linux x64 release verified | `7.42 MB` (`7,416,200 B`) | **`0 B`** |
| **`v0.4.0`** | **Multi-GPU (`2× RTX 3090`, `--gpus all`)**: `153.77 MLOC/s` on `LLVM/Clang`, `144.74 MLOC/s` on `10.05M LOC` (100% exact parity), `34.72 MLOC/s` E2E (`64.7 MLOC/s` GPU-only); **16-param Win64/SysV stack args**, **`IrOp::StackAddr`** escaping allocas, **256 labels / 512 fixups** → `4.75 MB` real `.text`; persistent multi-GPU `gpucxx daemon` | `7.43 MB` (`7,785,856 B`) | **`0 B`** |
| **`v0.5.0`** | **Universal Linkable C++17/C++20/STL**: `IrOp::CallExtern` (41), `IrOp::GlobalAddr` (42), `IrOp::CallIndirect` (43) virtual/callback calls, C++ `invoke`, 128/256-bit vector SLP (`<16 x i8>`, `<32 x i8>`), full Win64 COFF `.rdata`/relocs & SysV ELF64 `.rodata`/`.rela.text`, zero-atomic deterministic GPU relocations → **`89.3%` real-world C/C++ coverage (`10,206` funcs, `43.03 MB` `.text`)**; 80/80 tests PASS (`0` warnings) | `6.13 MB` (`6,429,952 B`) | **`0 B`** |
| **`v0.6.0`** | **C++20 Hardware Atomics, SSE2 `sqrtsd`, `i128`, COFF `COMDAT` / ELF `STB_WEAK` & Writable `.data` + DuckDB**: `IrOp::AtomicRmw` (44), `IrOp::AtomicCmpXchg` (45), `IrOp::Fence` (46), `IrOp::FSqrt64` (47), `i128` 2×u64 lowering, COFF `IMAGE_SCN_LNK_COMDAT` + `.data` & ELF64 `STB_WEAK`/`STB_LOCAL`; **5-project CMake offload reaches `98.47%` (`245,753 / 249,577` funcs, `631.82 MiB` `.text`)** | `6.69 MiB` (`7,009,984 B`) | **`0 B`** |
| **`v0.7.0`** | **Throughput & Real-Build Acceleration + Betaflight**: pinned host staging (`cuMemHostAlloc`), reusable VRAM pool, async CUDA Streams, LPT function scheduling (`154.30 MLOC/s` / `6.33 GB/s` across **8 repos / `14.87M LOC`** incl. **Betaflight `3.13M LOC` in `24.45 ms`** on `2× RTX 3090`), parallel `corpus` disk read (`3.4×` faster), multi-threaded `gpucxx-llvm` (`2.2×` faster `ll_parse`), RAM-pipe `-o -`, safe **`GPUCXX_DIRECT_REPLACE=1`** (`17/30` `libzstd` C units direct), daemon 128-bit `.obj` cache + GPU micro-batching; `95/95` Windows + `85/85` Linux tests PASS | `6.69 MiB` (`7,009,984 B`) | **`0 B`** |
| **`v0.8.0`** | **ARM Cortex-M Thumb-2 Backend + C/C++ `DataReloc` + Wide SIMD + Track A**: new `TargetAbi::ArmThumb2M` + CUDA `k_ir_to_thumb2` (`47–49r`, `0 B` spills) + `ELF32 EM_ARM` `.o` emitter (`.ARM.attributes`, Thumb `st_value \| 1`, `R_ARM_THM_CALL`/`R_ARM_ABS32`) + `arm-none-eabi-gcc` launcher support — verified live on RTX 3090 `--backend verify` with real **Betaflight `crc.c` (`9/9 = 100%`)** + `llvm-objdump` disassembly; x86-64 COFF `IMAGE_REL_AMD64_ADDR64` & ELF64 `.rela.rodata`/`.rela.data` `R_X86_64_64` for C function-pointer tables & Itanium vtables; multi-index wide SIMD vector GEP + 32-bit ARM `datalayout`; Track A `enum class`/`auto`/`static`/local array initializers; `114/114` Windows + `93/93` Linux tests PASS (`0` warnings) | `8.63 MiB` (`9,045,688 B`) | **`0 B`** |
| **`v0.9.0`** | **Universal Adaptive RAM Cache + Single-Pass IR Fallback + Compact ARM Thumb-2 `--gc-sections`**: adaptive RAM-first daemon object cache (`OP_CACHE_GET`/`OP_CACHE_PUT`, auto-sized `25%` of live free RAM `128 MiB..8 GiB` via `GlobalMemoryStatusEx`/`/proc/meminfo`, transparent disk fallback `GPUCXX_CACHE=1`), universal single-pass `clang -x ir -c -` fallback (`zstd` **`1.21×` faster cold** `2,081 → 1,715 ms`, **`11.5×` warm RAM** `181 ms`; `{fmt}` **`7.44×` warm RAM** `190 ms`; **Betaflight `STM32H743`** **`9.30×`** in official Linux Docker `LTO=no` `18.14 → 1.95 s`, **`2.85×`** `LTO=yes` `17.03 → 5.98 s`, and **`1.03 s` (`3.22×`)** on **EPYC 9J15 64T + `2× RTX 3090`** Windows Ninja with `545/545` RAM hits), compact 7-register ARM Thumb-2 allocator (`r4..r11`, `2.1×–5.0×` smaller code) + per-function `.text.<fn>`/`.rel.text.<fn>` (`--gc-sections` eliminated all `undefined reference` & cut Betaflight `FLASH1` by `1.06 MB`: `3.33 MB → 2.27 MB`); `108/108` Windows + `97/97` Linux tests PASS (`0` warnings), live RTX 3090 `doctor` 100% GPU==CPU parity | `9.57 MiB` (`10,038,176 B`) | **`0 B`** |
| **`v0.10.0`** | **Universal `gpucxx make-fast` + Zero-Config `GPUCXX_DAEMON=auto` L1 RAM / L2 Disk Cache + Auto-PCH**: native in-process parallel GNU `Makefile` runner (`gpucxx make-fast`, `sh -s` stdin for >32 KB recipes, Windows Betaflight **`30.34 s → 20.81 s` cold (`1.46×`) → `13.14 s` L1 RAM (`2.31×`, 547cc in `0.49 s`) → `14.29 s` L2 restart (`2.12×`, `545` L2 hits in `0.61 s`)** with 100% identical `1,861,502 B` `.hex`), detached `GPUCXX_DAEMON=auto` (`CreateProcessW(..., bInheritHandles=FALSE)`, `--idle-timeout 1800`) + async L2 disk persistence (`GCL2`) & L2→L1 promotion (EPYC 9J15 + `2× RTX 3090`: **`3.31 s → 1.08 s` L1 (`3.07×`) → `1.21 s` after daemon stop + auto-restart (`2.73×`, `544` L2 hits)**), universal safe `GPUCXX_AUTO_PCH=1` (`15` `.pch` on `zstd`, silent fallback); `128/128` Windows + `117/117` Linux tests PASS (`0` warnings), live `2× RTX 3090` `doctor` PASS | `9.57 MiB` (`10,038,176 B`) | **`0 B`** |
| **`v0.10.1`** | **Lean 4 Formal Verification Fixes + Fixed-Point GPU DCE + MSYS2 `make-fast` Path Normalization**: fixed all 3 Lean 4 formally proven Thumb-2 bugs (reject `width==8` atomics on CPU/CUDA `err=10u`, CPU `Call` bounds check matching CUDA `err=7u`, signed range + halfword alignment checks on `b.w`/`bl`/`bcond.w` CPU + CUDA `err=11u`), lifted `k_optimize_ir_gpu` DCE from 4-iter cap to fixed-point (`iter < count`), removed unused `t2_encode_bl` (`0` `nvcc` warnings), added Windows MSYS2 `/g/... → G:/...` normalization in `gpucxx make-fast` (Betaflight `STM32H743`: **`19.59 s` cold (`1.55×`) → `13.81 s` L1 RAM (`2.20×`, 547cc `0.52 s`) → `12.86 s` L2→L1 restart (`2.36×`, 547cc `0.68 s`)**, exact `1,861,502 B` `.hex`); verified **72 Lean 4 theorems (`ZERO sorryAx`, `leanchecker PASS`)**, `130/130` Windows + `119/119` Linux tests PASS (`0` warnings), live `2× RTX 3090` `doctor` + `bench` + `corpus --backend verify` PASS | `9.56 MiB` (`10,020,912 B`) | **`0 B`** |
| **`v0.11.0`** | **Waves 11–14: Cached `MakePlan` (`25.3×`), GCC/ARM Auto-PCH, 128-Reg GPU Optimizer, 84 Lean 4 Theorems & One-Line Installers**: binary `GCMP0001` `MakePlan` cache with Makefile/`*.mk` fingerprinting & `@response` file restoration + default `GPUCXX_CACHE=1`/`GPUCXX_DAEMON=auto` in `gpucxx make-fast` (Windows Betaflight `STM32H743` clean `rm -rf obj`: **`30.34 s → 1.20 s` L1 RAM (`25.3×`, plan `2 ms` + 547cc `537 ms` + link `620 ms`) → `1.32 s` L2→L1 restart (`23.0×`)**, exact `1,861,502 B` `.hex`); extended `GPUCXX_AUTO_PCH=1` to `gcc`/`g++`/`arm-none-eabi-gcc` (`.gch` + `-include`); doubled `k_optimize_ir_gpu` capacity (`64 → 128` virtual regs, `0` warnings, `0 B` spills); expanded Lean 4 suite to **84 kernel-checked theorems across 6 modules** (`X86Codegen` + `BinaryFormat`, `ZERO sorryAx`, `leanchecker PASS`); added `install.ps1`, `install.sh`, and `scripts/verify_release.ps1` | `9.59 MiB` (`10,056,016 B`) | **`0 B`** |

---

### 1.5 CUDA Kernel `ptxas` Audit (`cuda/gpucxx_kernels.cu`)

Compiled with `nvcc -fatbin -O3 --ptxas-options=-v` for `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_120` + `compute_75` PTX fallback (`cuda/gpucxx_kernels.fatbin`, `10,056,016 B`, `0` `nvcc` warnings, `0 B / 0 B` spills across all `161` `ptxas` entries):

| Pipeline Stage | CUDA `__global__` Kernels (17 total) | Spill Stores / Loads |
| --- | --- | :---: |
| **Blelloch DFA Monoid Lexer** | `k_dfa_block_scan`, `k_dfa_scan_blocks`, `k_dfa_apply_prefix`, `k_token_stats_gpu` | `0 B / 0 B` |
| **Brace & Function-Span Indexer** | `k_brace_block_scan`, `k_brace_scan_blocks`, `k_cxx_span_count_blocks`, `k_u32_scan_blocks`, `k_find_cxx_spans_ordered` | `0 B / 0 B` |
| **VRAM C++ Parser & IR Optimizer** | `k_parse_cxx_gpu`, `k_optimize_ir_gpu` (fixed-point DCE) | `0 B / 0 B` |
| **Zero-Spill x86-64 & ARM Thumb-2 Codegen** | `k_ir_to_x86_64_small` (`93r`, `632 B` stack), `k_ir_to_x86_64` (`61r`, `256` labels / `512` fixups / `16` params / `StackAddr`), `k_ir_to_thumb2` (`66r`, checked `b.w`/`bcond.w`, 7-reg allocator) | `0 B / 0 B` |
| **VRAM Code Compaction** | `k_compact_code_block_sums`, `k_compact_code_scan_blocks`, `k_compact_code_copy` | `0 B / 0 B` |

---

### 1.6 Live RTX 3090 Verification Matrix (`v0.4.0`, `epyc-windows`)

| Benchmark | Command | Live Result | Parity |
| --- | --- | --- | :---: |
| Doctor & Self-Test | `gpucxx doctor` | **ALL CHECKS PASSED** (`[cuda:0]` & `[cuda:1]` RTX 3090, `Win64` & `SysV` `928 B`, `fib(20)=6765`) | **PASS** |
| Real Clang `-O2` `.ll` Verify | `gpucxx ll-compile {xxhash,zstd_lazy,zstd_compress}.ll --backend verify` | `xxhash` **15/19**, `zstd_lazy` **26/89** (16-param + `StackAddr`), `zstd_compress` **57/154 (37%)** | **PASS** |
| 100K-Func VRAM E2E | `gpucxx bench --funcs 100000 --gpus {1,2}` | `1×`: `37.23 ms` (`21.49 MLOC/s`) · **`2×`: `23.04 ms` (`34.72 MLOC/s`, `4.34M funcs/s`)** | **EXACT** |
| 200K-Func VRAM E2E | `gpucxx bench --funcs 200000 --gpus {1,2}` | `1×`: `73.64 ms` (`21.73 MLOC/s`) · **`2×`: `47.32 ms` (`33.81 MLOC/s`, `25.54 MB` `.obj`)** | **EXACT** |
| 10M LOC Corpus (6 repos) | `gpucxx corpus <dir> --gpus {1,2}` | `1×`: `116.38 ms` (`86.33 MLOC/s`) · **`2×`: `69.41 ms` (`144.74 MLOC/s`, `13.4×` vs EPYC)** | **EXACT** |
| Multi-GPU VRAM Daemon | `gpucxx daemon start --gpus all` | `{"version":"0.4.0","backend":"gpu","device":"2x NVIDIA GeForce RTX 3090","gpus":2}` | **PASS** |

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
