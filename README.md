# gpucxx

**GPU-accelerated C++ compiler & CUDA x86-64 codegen backend.**

`gpucxx` offloads parallelizable C/C++ compilation phases — preprocessing, Blelloch DFA lexing, structural scope indexing, parsing, LLVM IR (`.ll`) lowering, IR optimization, register allocation, and native x86-64 machine-code generation — onto NVIDIA CUDA cores (`sm_75`..`sm_120` + `compute_75` PTX fallback).

- **Architecture & Roadmap:** see [PLAN.md](PLAN.md).
- **Status:** Initialized repository (`v0.0.1-plan`), ready for Wave 1 implementation.
