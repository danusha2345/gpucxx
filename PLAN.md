# gpucxx — Первоначальный план разработки (C++ компилятор на CUDA)

## 1. Цель и ключевые требования
- **Проект:** `gpucxx` (`G:\gpucxx`) — GPU-ускоренный компилятор C/C++ и CUDA-бэкенд кодогенерации x86-64.
- **Универсальность GPU:** любая видеокарта NVIDIA (`sm_75` Turing .. `sm_120` Blackwell + встроенный `compute_75` PTX fallback), динамическая загрузка `nvcuda.dll` / `libcuda.so.1` без зависимости от CUDA Runtime.
- **Универсальность тулчейнов C++:** совместимость с любым установленным компилятором и сборочной системой (`clang++`, `g++`, `cl.exe`, CMake, Ninja, Make) через `CMAKE_CXX_COMPILER_LAUNCHER=gpucxx` / режим обёртки.
- **Кроссплатформенность:** Windows x64 (`Win64` ABI, COFF `.obj`, in-memory JIT) и Linux x64 (`System V` ABI, ELF64 `.o`).
- **Верификация:** режим `--backend verify` с 100% побайтовым сравнением GPU-лексера и GPU x86-64 кодогенерации против CPU-эталона, живые прогоны на RTX 3090 (без переключения драйверов).

---

## 2. Двухуровневая гибридная архитектура

C++ принципиально сложнее C (контекстно-зависимая грамматика, шаблоны, SFINAE, ADL, перегрузки, огромные `#include`-деревья). Поэтому строим **два взаимодополняющих контура** поверх одного общего GPU IR и CUDA x86-64 бэкенда:

```text
Контур A (100% VRAM E2E Fast Path — C / C++ подмножество, цель 30–50M LOC/s):
  .cpp/.hpp ──► GPU Preproc (VRAM PCH cache)
            ──► GPU 3-Pass Blelloch DFA Monoid Lexer (C++ raw strings, ::, ->, //, /* */)
            ──► GPU Zero-Sort Brace/Namespace/Fn-Span Indexer
            ──► GPU Per-Function C++ Parser (classes, methods, this, refs, loops, overloads)
            ──► GPU VRAM IR Optimizer (const-fold, SROA, copy-prop, DCE)
            ──► Zero-Spill GPU x86-64 Codegen + VRAM Code Compaction ──► COFF .obj / ELF64 .o

Контур B (Универсальный C++17/C++20/STL мост через LLVM IR `.ll` и CMake Launcher):
  CMake/Ninja ──► gpucxx (CMAKE_CXX_COMPILER_LAUNCHER)
              ──► clang++ -S -emit-llvm (разрешает 100% шаблонов, ADL, STL, концептов)
              ──► gpucxx ll-compile (параллельный батч-оффлоад функций LLVM IR на CUDA-ядра)
              ──► COFF .obj / ELF64 .o (с безопасным fallback на штатный clang++/g++/cl.exe)
```

### Почему хост-оркестратор на Rust + CUDA-ядра на `.cu`
- Проверенный стек из `gpurustc`: нулевые внешние зависимости для `nvcuda.dll`/`libcuda.so.1`, COFF/ELF64, Win64 JIT, высокая скорость многопоточного хост-кода и готовые паттерны 0-spill CUDA-ядер (`ptxas`).
- Локально уже установлены и готовы к A/B замерам: `clang++` (`C:\Program Files\LLVM\bin` + VS2022 LLVM), `g++ 14.2.0`, `MSVC VS2022`, `cmake`, `ninja`, `nvcc 12.8`, `cargo`/`rustc 1.100.1`.

---

## 3. Структура workspace (`G:\gpucxx`)

| Крейт / модуль | Назначение |
| --- | --- |
| `gpucxx-ir` | Плоский `#[repr(C)]` VRAM-IR (`Token`, `IrModule`, `IrFuncHeader`, `IrInst`, `CodegenResult`), типы `i8..i64`/`u8..u64`/`f32`/`f64`/ptr, Itanium & MSVC name mangling. |
| `gpucxx-preproc` | Быстрый препроцессор (`#define`, `#ifdef`, `#include`, дедупликация заголовков / VRAM PCH кэш). |
| `gpucxx-lexer` | 9-state Blelloch DFA Monoid лексер для C++ (CPU-эталон + побайтовый паритет с CUDA). |
| `gpucxx-frontend` | Многопоточный фронтенд C++ подмножества (`namespace`, `struct`/`class`, методы и `this`, ссылки `T&`, перегрузки, `constexpr`, базовые `template<typename T>`). |
| `gpucxx-llvm` | Парсер и lowerer текстового **LLVM IR (`.ll`)** из `clang++ -S -emit-llvm` в плоский `IrModule` (поддержка SSA, `phi`, `getelementptr`, `load`/`store`, `fadd`/`fmul`, `icmp`/`fcmp`, `br`/`switch`, `call`). |
| `gpucxx-codegen` | Loop-weighted x86-64 аллокатор регистров (11 Win64 / 9 SysV), IR-оптимизатор, генератор x86-64 (int + SSE2 `f32`/`f64`), COFF `.obj` / ELF64 `.o`, Win64 JIT. |
| `gpucxx-cuda` | Динамический загрузчик CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) и запуск универсального `gpucxx_kernels.fatbin`. |
| `gpucxx-cli` | CLI (`compile`, `run`, `ll-compile`, `corpus`, `bench --compare-cxx`, `doctor`, `cmake-stats`) + универсальный `CMAKE_CXX_COMPILER_LAUNCHER` / `CXX_WRAPPER`. |

---

## 4. Дорожная карта по волнам

### Волна 1 (`v0.1.0`) — Фундамент и сквозная компиляция C++ на RTX 3090
- Инициализация Cargo workspace (7 крейтов) + `cuda/gpucxx_kernels.cu` + `cuda/build_kernels.ps1` (универсальный `fatbin` `sm_75`..`sm_120` + `compute_75` PTX).
- C++ Blelloch DFA лексер (GPU + CPU `--backend verify`), C++ фронтенд (`namespace`, `struct`/`class`, методы с `this`, `T&`, `for`/`while`/`if`/`switch`, указатели, рекурсия).
- Zero-spill GPU x86-64 кодогенерация (`k_ir_to_x86_64_small`), COFF `.obj` / ELF64 `.o`, Win64 JIT.
- Живая верификация на RTX 3090 (`--backend verify`) + первый A/B замер против `clang++` и `g++`.

### Волна 2 (`v0.2.0`) — 100% VRAM E2E пайплайн C++ и препроцессор
- Детерминированный GPU-поиск границ функций/методов (`k_find_cxx_spans_ordered`), VRAM-резидентный GPU C++ парсер (`k_parse_cxx_gpu`), VRAM IR-оптимизатор (`k_optimize_ir_gpu`) и GPU-упаковка кода (`k_compact_code_*`).
- GPU/VRAM кэширование заголовков (PCH-кэш `#include`/`#define`).
- Цель: **30–45M LOC/s** на 100K C++ функций/методов на RTX 3090 (в **500×–1,500×** быстрее `clang++`/`g++`).

### Волна 3 (`v0.3.0`) — Мост `clang++ -S -emit-llvm` (`ll-compile`) и `CMAKE_CXX_COMPILER_LAUNCHER`
- Полноценный импортёр реального **LLVM IR (`.ll`)** из `clang++` (`ssa`, `phi` → копии на рёбрах CFG, `alloca` mem2reg/SROA, `getelementptr`, `load`/`store` 8/16/32/64, `f32`/`f64`, `call`).
- Универсальная обёртка `CMAKE_CXX_COMPILER_LAUNCHER=gpucxx` (`clang++` / `g++` / `cl.exe`) с генерацией `.gpucxx.obj`, JSON-манифеста, NDJSON-лога и сквозным тестом реальной линковки с `clang++`/`g++`.
- Верификация реальных C++20 шаблонов и STL-функций (`std::sort`-подобные циклы, `std::span`, `constexpr`, классы) на RTX 3090 `--backend verify`.

### Волна 4 (`v0.4.0`) — Реальный корпус крупных C++ проектов с GitHub
- Отдельная папка `G:\gpucxx-test-corpus\` с реальными продакшн-проектами: **`fmt`**, **`nlohmann/json`**, **`zstd`**, **`sqlite`**, **`llama.cpp`** (или `opencv`/крупный CMake-проект).
- GPU-корпус сканирование (`100M+ LOC/s` на RTX 3090, `--backend verify`) + реальная сборка через `cmake -DCMAKE_CXX_COMPILER_LAUNCHER=gpucxx` с таблицей оффлоада по единицам трансляции.
- Встроенные `gpucxx doctor` и `gpucxx bench --compare-cxx` (автосравнение с `clang++`, `g++`, `cl.exe`).

### Волна 5 (`v0.5.0`) — Продвинутый C++ и качество машинного кода
- Поддержка C++ конструкторов/деструкторов (RAII), наследования и `vtable`-диспетчеризации, Itanium & MSVC C++ name mangling, стековых структур (`alloca` до 64–256 B) и AVX2/SSE2 векторизации.
- Расширение покрытия `.ll` на `llama.cpp` / `fmt` / `zstd` по результатам аудита Волны 4.

### Волна 6 (`v0.6.0` / `v1.0.0`) — Демон в VRAM, Linux x64 и релиз
- Персистентный VRAM-демон (тёплый CUDA-контекст и кэш заголовков без холодного старта, как в `gpucc`).
- Кроссплатформенные релизы **Windows x64 + Linux x64** (`libcuda.so.1`, Docker-проверка, GitHub Actions CI), опционально multi-GPU шардинг на 2× RTX 3090.
