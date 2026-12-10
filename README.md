# Qwen4-35B-A3B Turbo for 8 GB VRAM

**Run the 56.4B-parameter `Qwen4-35B-A3B` (+ 20B Engram PLE) model at 30–45 tok/s on a modest 8 GB GPU + 32 GB RAM + DRAM-less SATA SSD, with up to 128K context and zero quality loss.**

> **RU / Кратко по-русски:** Сборка и патчи поверх `llama.cpp` (`b13098`, коммит `7b9a6d7`) для быстрого и стабильного запуска модели **Qwen4-35B-A3B** (35B MoE + 20B Engram) на обычном ПК с **8 ГБ видеопамяти (RTX 2060 SUPER)**, **32 ГБ ОЗУ** и недорогим **SATA SSD** — до **35–45 ток/с** на генерации, до **330 ток/с** на чтении промпта и с рабочим контекстом **32K / 64K / 128K** прямо в стандартном веб-интерфейсе `llama-server`.

---

## Highlights / Что удалось получить

Tested on **RTX 2060 SUPER (8 GB, `sm_75`) + Core i3-12100F (4P/8T) + 32 GB DDR4 + DRAM-less SATA SSD** (Windows 11 Pro, CUDA 12.8):

| Benchmark | Stock `llama.cpp` (`b13075`, `-ncmoe 33`) | **Qwen4 Turbo 32K** (`q8_0`) | **Qwen4 Turbo 64K** (`q4_0` Sparse FA) | **Qwen4 Turbo 128K** (`q4_0` Sparse FA) |
| --- | ---: | ---: | ---: | ---: |
| Cold startup time | 139.5 s | **55.1 s** (`2.5×`) | **55.2 s** | **54.8 s** |
| Cold 1st query (`cold_ru`) | 4.28 tok/s (125.8 s) | **27.35 tok/s** (10.1 s, `12.5×` wall) | **25.5–26.9 tok/s** | **22.57 tok/s** |
| Warm C++ code | 26.57 tok/s | **31.41 tok/s** | **29.3–30.4 tok/s** | **27.50 tok/s** |
| Reasoning math (`<think>`) | 30.71 tok/s | **35.53–40.79 tok/s** | **35.1–35.8 tok/s** | **33.06 tok/s** |
| Deep context prefill | 260.9 tok/s (@ 6.6K) | **316.4–334.4 tok/s** (@ 6.6K) | **298.1–330.1 tok/s** (@ 19.4K) | **205.1 tok/s** (@ 19.4K) |
| Deep context decode | 6.42 tok/s (@ 6.6K) | **45.06 tok/s** (@ 6.6K, **`7.0×`**) | **37.2–41.1 tok/s** (@ 19.4K) | **34.62 tok/s** (@ 19.4K) |
| Real-world 38.7K-token session | ~40–50 min | **38,696 tokens in 18m 28s (34.92 tok/s avg)** | — | — |

Full verified logs and numbers: [benchmarks/RESULTS.md](benchmarks/RESULTS.md).

---

## Why Stock `llama.cpp` Struggles on 8 GB Windows Systems — and What This Patch Fixes

Running `Qwen4-35B-A3B` (`UD-IQ4_XS` 2-split GGUF: MoE trunk + 11.5 GB 20B Engram table) on an 8 GB Windows GPU hits four distinct bottlenecks. This repository fixes all four in **9 surgically patched files (+329 / -28 lines)** plus one new self-contained module (`src/llama-ple-cache.{h,cpp}`):

### 1. Direct Engram Hot-Row Cache + Async Windows IOCP (`src/llama-ple-cache.{h,cpp}`)
- **Problem:** The 20B Engram table (`per_layer_token_embd`, 11.5 GB on disk) stores 72-byte `IQ4_NL` rows. Relying on Windows `mmap` page cache reads 4 KiB pages per random token lookup (`56×` read amplification), saturates a DRAM-less SATA SSD, and bloats OS standby RAM until Windows starts paging out active MoE weights.
- **Fix:** With `--load-mode none --lazy-mode on`, `llama-ple-cache` opens the Engram GGUF via `ReOpenFile(..., FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS)` and streams 512-byte-aligned reads asynchronously over a Windows **I/O Completion Port (`QD=32`)** into a **320 MiB 4-way set-associative hot-row cache** (`4,194,304` 72-byte rows — **`51×` denser than the OS page cache**).
- **Verified bit-exact:** `LLAMA_PLE_CACHE_VERIFY=1` confirms `max_abs_diff = 0`.
- **Tunable via env vars:** `LLAMA_PLE_CACHE_MIB` (default `320`), `LLAMA_PLE_CACHE_QD` (default `32`), `LLAMA_PLE_CACHE_VERIFY=1`.

### 2. Hybrid GPU/CPU MoE Cache Upgrades + Windows WDDM Pinning Guard (`src/llama-moe-cache.{h,cpp}`, `ggml/src/ggml-cuda/ggml-cuda.cu`)
- **WDDM Safe Host-Pinning Cap:** Prevents Windows `cudaMallocHost` from locking >50% of physical RAM (which triggers severe OS paging/freezes or `CUDA error 303`), capping pinned host RAM safely at `ram_total/2 - 4 GiB` (~12.2 GiB on 32 GB RAM).
- **Reclaim Dead `blk.40` MTP Capacity:** Excludes the speculative draft layer `blk.40` from the main context's MoE VRAM cache budget, reclaiming **+124 MiB (~76 trunk expert slots)** on 8 GB GPUs.
- **256-Expert Decay & Pinned Metadata:** Scales CRF decay half-life (`crf_half_life = 256`) for `n_expert >= 128`, pins `ids`/`slot_map` staging buffers, and coalesces small prefill H2D transfers (`prefill_d2d_min_run = 4`) to eliminate WDDM submission fragmentation.
- **LoRA + MoE-Cache Speed Fix:** Stock `llama.cpp` disables hybrid `cpu_share` across all 40 MoE layers whenever *any* `--lora` adapter is attached. Our patch checks whether each layer's actual `*_exps` tensors carry a LoRA, preserving full `35–45 tok/s` speed when loading LoRA adapters on `output.weight`, attention, or shared-FFN weights!

### 3. Sparse FlashAttention Dequant Kernels for `q8_0` & `q4_0` (`ggml/src/ggml-cuda/convert.cu`)
- **Problem:** `Qwen4-35B-A3B` uses sparse top-k FlashAttention on full-attention layers. Upstream lacked packed `q8_0` row-dequant (breaking 32K MTP fast paths) and `q4_0` row-dequant (blocking `q4_0` KV cache at 64K and 128K).
- **Fix:** Added `dequantize_block_q8_0_f16_rows_packed` and `dequantize_block_q4_0_f16_rows_cuda`, unlocking full sparse FlashAttention speed for **32K (`q8_0`)**, **64K (`q4_0`)**, and **128K (`q4_0`)** inside 8 GB VRAM.

### 4. Slim Single-Arch CUDA Build (`-DCMAKE_CUDA_ARCHITECTURES=75-real`)
- Shrinks `ggml-cuda.dll` from **812 MB -> 42 MB**, cuts cold CUDA module initialization time drastically (combined with `CUDA_MODULE_LOADING=EAGER`), and eliminates `CUDA error 303: shared object initialization failed` on Windows WDDM.

---

## Repository Structure

```text
qwen4-turbo-8gb/
├── src/
│   ├── llama-ple-cache.h            # Direct Engram 4-way row cache + IOCP header
│   └── llama-ple-cache.cpp          # Direct Engram IOCP implementation (Windows + POSIX fallback)
├── patches/
│   └── qwen4-turbo-b13098.patch     # Clean 9-file patch against ggml-org/llama.cpp @ 7b9a6d7
├── scripts/
│   ├── apply_and_build.ps1          # One-command clone, patch & Ninja/CUDA build
│   └── build_sm75.cmd               # Standalone MSVC + Ninja build script
├── launchers/
│   ├── Start-Qwen4.ps1              # Auto-VRAM calibration launcher (32K / 64K / 128K + optional LoRA)
│   ├── Qwen4-35B.bat                # 32K q8_0 preset
│   ├── Qwen4-35B-64K.bat            # 64K q4_0 preset
│   └── Qwen4-35B-128K.bat           # 128K q4_0 preset
└── benchmarks/
    ├── bench_qwen4.py               # Reproducible latency, throughput, needle & VRAM benchmark
    └── RESULTS.md                   # Complete verified benchmark table
```

---

## Quick Start / Как собрать и запустить

### Prerequisites
- Windows 10/11 x64, NVIDIA GPU (8 GB+ VRAM; adjust `CudaArch` for your GPU: `75-real` = Turing RTX 20xx, `86-real` = Ampere RTX 30xx, `89-real` = Ada RTX 40xx, `120-real` = Blackwell RTX 50xx)
- 32 GB+ system RAM recommended
- Visual Studio 2022 Build Tools (C++), CMake 3.25+, Ninja, CUDA Toolkit 12.x, Git
- Model files: `Qwen4-35B-A3B-UD-IQ4_XS` 2-split GGUF (`00001-of-00002.gguf` + `00002-of-00002.gguf`) and optional `mmproj-BF16.gguf`

### 1. Build from Source

Open a **Visual Studio 2022 x64 Native Tools Command Prompt** (or ensure `cl.exe`, `cmake`, `ninja`, and `nvcc` are in `PATH`), then run:

```powershell
.\scripts\apply_and_build.ps1 -WorkDir D:\AI\llama-qwen4-build -CudaArch 75-real
```

Copy the resulting binaries from `D:\AI\llama-qwen4-build\build-sm75\bin\` (`llama-server.exe`, `llama.dll`, `ggml*.dll`, `mtmd.dll`) into your runtime folder's `bin\` directory alongside `launchers\Start-Qwen4.ps1`.

### 2. Run (Native `llama-server` Web UI on `http://127.0.0.1:8083`)

Place your model files under `models\UD-IQ4_XS\` and launch:

```bat
:: 32K context (q8_0 KV, fastest daily driver)
Qwen4-35B.bat

:: 64K context (q4_0 Sparse FlashAttention)
Qwen4-35B-64K.bat

:: 128K context (q4_0 Sparse FlashAttention, leaves ~715 MiB free VRAM on 8 GB GPU)
Qwen4-35B-128K.bat
```

`Start-Qwen4.ps1` automatically queries free VRAM via `nvidia-smi` and calculates the optimal Windows-WDDM-safe `--moe-cache-mib` budget before launching. You can also pass `-LoraPath path\to\adapter.gguf -LoraScale 1.0` without losing MoE-cache speed.

---

## Инструкция на русском (кратко)

1. **Скачайте модель** `Qwen4-35B-A3B-UD-IQ4_XS` (оба файла: `00001-of-00002.gguf` и `00002-of-00002.gguf`) в папку `models\UD-IQ4_XS\`.
2. **Соберите движок** через `scripts\apply_and_build.ps1`, указав архитектуру вашей видеокарты (`75-real` для RTX 2060/2070/2080, `86-real` для RTX 3060/3070/3080, `89-real` для RTX 4060/4070/4080).
3. **Скопируйте** файлы из папки `bin\` рядом со скриптами из `launchers\`.
4. **Запустите** `Qwen4-35B.bat` (32K), `Qwen4-35B-64K.bat` (64K) или `Qwen4-35B-128K.bat` (128K) — браузер сам откроет стандартный чат `llama-server` на `http://127.0.0.1:8083`.

---

## Credits & License

- Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`b13098`, base commit `7b9a6d7`).
- Model weights: Qwen4-35B-A3B (`UD-IQ4_XS` quantization by Unsloth / Qwen team).
- Released under the [MIT License](LICENSE).
