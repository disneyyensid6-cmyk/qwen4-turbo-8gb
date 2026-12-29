# Qwen4-35B-A3B on 8 GB VRAM

## Request-order check on the original 256E · 2026-12-29

Six prompts were each run three times per server process. We compared the first process with a process using a different request order. Matching each occurrence with all three occurrences of the same prompt gives 6 × 3 × 3 = 54 pairs. These are repeated comparisons of six prompts. A match requires identical response bytes and finish reason.

| CPU share of MoE cache misses | Exact matches across orders | End-to-end tokens/s |
| --- | ---: | ---: |
| 0.50 | 5/54 | 19.72 to 20.12 |
| 0 | 54/54 | 16.92 to 16.98 |

At 0.50, replaying the same request order in a fresh process matched 18/18 positions. Changing the order exposed the difference. At zero, ordinary CPU offload was still active. The throughput cost was about 15% in this setup. This measures repeatability only. It does not measure accuracy, the 160E V2 model, PolyStrata or the usual 0.72 launch setting.

Use [the comparison launcher](../README.md) with `-Repeatable` for the main server settings. The controlled run used 4096 tokens, Q8 KV, batch and microbatch 128, CPU threads 6/8, `-ncmoe 33`, 128 MiB MoE cache, 64 MiB PLE cache, QD 32, one slot, MTP off, temperature 0, seed 101, thinking off and fresh request contexts. Hold all settings fixed while changing only CPU share in a direct server run. The preset itself forces zero.

## Historical performance runs

The following tables record earlier speed tests with different settings. Their generation rates are separate from the end-to-end timings above.

## Test Hardware & Model

- **GPU:** NVIDIA GeForce RTX 2060 SUPER (8 GB GDDR6, `sm_75`, 448 GB/s, Windows 11 Pro WDDM, CUDA 12.8)
- **CPU:** Intel Core i3-12100F (4P / 8T, AVX2 + AVX-VNNI)
- **RAM:** 32 GB DDR4-3200
- **Storage:** DRAM-less SATA SSD (`XrayDisk 1TB`, ~500 MB/s sequential, weak 4K random IOPS under Windows page-cache pressure)
- **Model:** `Qwen4-35B-A3B-UD-IQ4_XS` (2-split GGUF: `00001-of-00002.gguf` MoE/Attention trunk + `00002-of-00002.gguf` 20B Engram PLE table in `IQ4_NL`) + `mmproj-BF16.gguf` (CPU)
- **Speculative decoding:** Built-in `blk.40` MTP (`--spec-type draft-mtp --spec-draft-n-max 3`)
- **Benchmark harness:** [`bench_qwen4.py`](bench_qwen4.py), greedy decoding (`temperature=0.0, seed=42`, `cache_prompt=false`), exact answer verification (`exact_14_55_ok`, `needle_ok`).

---

## Stock vs Turbo (32K / 64K / 128K Context)

| Metric | Stock `b13075`<br>`-ncmoe 33` (32K `q8_0`) | Upstream `b13098`<br>`sm_75 -ncmoe 33` (32K `q8_0`) | **Turbo 32K**<br>(`q8_0`, 2800 MiB MoE cache, `cpu_share=0.70`) | **Turbo 64K**<br>(`q4_0` Sparse FA, 2600–2750 MiB MoE cache) | **Turbo 128K**<br>(`q4_0` Sparse FA, 1700 MiB MoE cache, `ub=256`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Cold server startup** | 139.5 s | 57.1 s | **55.1 s** (`2.5×`) | **55.2–55.9 s** | **54.8 s** |
| **Cold 1st query (`cold_ru`, 69→180 tok)** | 4.28 tok/s (125.8 s) | 23.29 tok/s (10.8 s) | **27.35 tok/s** (10.1 s, **`12.5×` faster wall**) | **25.54–26.87 tok/s** (10.2–10.3 s) | **22.57 tok/s** (11.3 s) |
| **Warm C++ code (`warm_code`, 53→220 tok)** | 26.57 tok/s (9.2 s) | 28.73 tok/s (8.6 s) | **31.41 tok/s** (8.2 s) | **29.29–30.39 tok/s** (8.3–8.7 s) | **27.50 tok/s** (9.3 s) |
| **Reasoning math (`think_math`, exact `14:55`)** | 30.71 tok/s (13.9 s) ✓ | 32.20 tok/s (8.4 s) ✓ | **35.53 tok/s** (11.2 s) ✓ *(up to 40.8 tok/s @ `d=4`)* | **35.08–35.80 tok/s** ✓ | **33.06 tok/s** ✓ |
| **Prefill @ 2K tokens (needle)** | 243.0 tok/s / 31.7 gen ✓ | 238.8 tok/s / 29.4 gen ✓ | **250.1 tok/s / 38.4 gen** ✓ | **240.7–249.6 tok/s / 36.9–40.7 gen** ✓ | **173.7 tok/s / 33.4 gen** ✓ |
| **Deep context prefill** | 260.9 tok/s (@ 6.6K) | 271.0 tok/s (@ 6.6K) | **316.4–334.4 tok/s** (@ 6.6K) | **298.1–330.1 tok/s** (@ 19.4K) | **205.1 tok/s** (@ 19.4K) |
| **Deep context decode** | 6.42 tok/s (@ 6.6K) ✓ | 19.57 tok/s (@ 6.6K) | **45.06 tok/s** (@ 6.6K, **`7.0×`**) ✓ | **37.23–41.07 tok/s** (@ 19.4K) ✓ | **34.62 tok/s** (@ 19.4K) ✓ |
| **VRAM used / free at end** | 7515 / 492 MiB | 7809 / 198 MiB | **7538 / 469 MiB** | **7452–7690 / 317–555 MiB** | **7292 / 715 MiB** |
| **Needle-in-a-haystack accuracy** | 100% | 50% *(refusal on 8K)* | **100%** | **100%** | **100%** |

---

## Real-World Long Generation Session

- **Task:** Full single-file Three.js interactive PBR aquarium with custom GLSL caustics, volumetric light rays, procedural textures, and 11 autonomous fish with vertex-shader swimming animation.
- **Native `llama-server` web UI result (`Turbo 32K`, RTX 2060 SUPER 8 GB):**
  - **38,696 tokens generated** in **18 min 28 s**
  - **34.92 tok/s average sustained decode speed** (zero OOMs, zero stutter, full reasoning + complete code).

---

## Bit-Exact Verification of Direct Engram IOCP Cache

Tested with `LLAMA_PLE_CACHE_VERIFY=1` comparing the 4-way set-associative `320 MiB` row cache + `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` IOCP reader against direct raw file reads:
- `max_abs_diff = 0` (bit-identical `IQ4_NL` blocks in this cache check only).
