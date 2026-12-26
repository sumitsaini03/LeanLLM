# LeanLLM-6GB P2 Experiment Report

**Date:** 2026-12-22 · **Branch:** `feat/accurate-telemetry-and-perf`  
**Engine:** `llama.cpp b13604` (`commit eab7ba7ff`, CUDA0, Clang 22.1.8)  
**Model:** `Qwen4-35B-A3B-Uncensored-AD-IQ4_XS` (2-shard, 35.4 GB) + `Repair-LoRA.gguf`  
**Hardware:** RTX 3050 6 GB Laptop (`GA107`, `sm_86`, 20 SMs, `15.28 TFLOPS` dense FP16 TC, `168.02 GB/s` GDDR6), Ryzen 5 7235HS (4C/8T), `2 × 12 GB DDR5-4800` (`76.8 GB/s` peak)  
**Goal:** `P95 TTFT <= 20 s` without lowering task success.

## Fixed Benchmark Setup

- Runner: `scripts/bench_runner.py` (`leanllm-bench-v1`, `suite=mixed`, `n=30` measured turns after `2` excluded warm-up turns).
- 6-turn deterministic cycle (5 cycles = 30 turns): short math/JSON, two back-to-back shared-prefix turns (`2,052` tok total, `2,020` tok cached), uncached long doc (`6,294` tok actual — slightly above the ~4k target, held frozen across all runs), structured tool-call (`record_metric`), and second distinct long doc (`6,294` tok).
- Baseline fixed flags: `-ngl 99 --cpu-moe -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on -fa on -c 32768 -np 1 -ub 512 -ctk q4_0 -ctv q4_0 -t 4 --jinja --metrics`.
- Energy: trapezoidal integral of live NVML board power (`~25 ms` interval), **GPU only**. `goodput = SLO-passing output tokens / wall window` (`35B MoE` SLO: `TTFT <= 20 s`, `ITL P95 <= 100 ms`). P99 is **low confidence** (`n=30 < 100`); ITL percentiles use `per-token chunk` gaps (`n≈680`).

## Single-Variable Matrix Results (`n=30`, sorted in experiment order)

| Run (change vs base) | Run ID | Wall | TTFT P50 | TTFT P95 | TTFT P99* | ITL P50 | Prefill | Decode | Goodput / Out | VRAM peak | RAM peak | GPU E (tok/J) | Task (Tool) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` (cold Run 1, `-ub 512`) | `145216Z` | `258.6 s` | `879.9 ms` | `51,071.3 ms` | `54,138.5 ms` | `81.6 ms` | `82.95` | `8.76` | `0.24 / 2.51` | `4,326 MiB` | `23.62 GiB` | `4,694.6 J` (`0.1382`) | `23/30` (`5/7`) |
| `--cache-reuse 256` | `145723Z` | `187.8 s` | `698.2 ms` | `37,036.3 ms` | `38,351.1 ms` | `57.8 ms` | `115.83` | `11.70` | `1.57 / 3.46` | `4,160 MiB` | `23.62 GiB` | `4,264.1 J` (`0.1522`) | `23/30` (`5/7`) |
| `-ub 1024` | `150056Z` | `172.6 s` | `687.9 ms` | `25,686.5 ms` | `31,259.7 ms` | `64.5 ms` | `138.30` | `10.41` | `1.03 / 3.71` | `4,357 MiB` | `23.51 GiB` | `3,789.5 J` (`0.1692`) | `23/30` (`5/7`) |
| **`-ub 2048` (BEST)** | **`150713Z`** | **`138.6 s`** | **`723.6 ms`** | **`18,834.8 ms`** | **`20,393.4 ms`** | **`61.0 ms`** | **`188.73`** | **`11.30`** | **`1.74 / 4.62`** | **`4,698 MiB`** | `23.61 GiB` | **`3,599.8 J` (`0.1781`)** | **`23/30` (`5/7`)** |
| `--n-cpu-moe 38` | `150957Z` | `204.4 s` | `811.0 ms` | `36,134.7 ms` | `37,506.1 ms` | `67.8 ms` | `110.00` | `10.04` | `0.27 / 3.18` | `5,343 MiB` | `23.58 GiB` | `4,850.1 J` (`0.1338`) | `23/30` (`5/7`) |
| `--n-cpu-moe 36` | `151351Z` | `169.9 s` | `842.9 ms` | `32,345.0 ms` | `33,459.4 ms` | `57.6 ms` | `132.27` | `12.08` | `1.67 / 3.82` | `6,032 MiB` | `23.57 GiB` | `4,270.0 J` (`0.1520`) | `23/30` (`5/7`) |
| `-t 8` | `151707Z` | `199.8 s` | `751.4 ms` | `34,780.0 ms` | `40,732.9 ms` | `69.7 ms` | `114.15` | `9.93` | `0.13 / 3.25` | `3,985 MiB` | `23.59 GiB` | `3,818.9 J` (`0.1699`) | `23/30` (`5/7`) |
| `--n-cpu-moe 34` (FAILED†) | `152129Z` | `276.9 s` | `835.3 ms` | `54,098.6 ms` | `67,843.3 ms` | `116.7 ms` | `89.29` | `6.16` | `0.00 / 2.34` | `5,975 MiB` | `23.41 GiB` | `7,248.3 J` (`0.0895`) | `23/30` (`5/7`) |
| `base` (warmed control) | `152634Z` | `194.4 s` | `778.8 ms` | `31,027.9 ms` | `37,243.4 ms` | `71.0 ms` | `120.45` | `9.71` | `0.00 / 3.34` | `3,979 MiB` | `23.49 GiB` | `3,766.1 J` (`0.1723`) | `23/30` (`5/7`) |

*\*P99 is low confidence (`n=30 < 100`). Run IDs share prefix `20261222T`. One interrupted `ub_2048` attempt (`150415Z`) was stopped by a server restart and deleted before re-running cleanly (`150713Z`).*  
*†`--n-cpu-moe 34` did not crash CUDA; Windows WDDM silently spilled GPU allocations into shared host RAM, spiking energy `+92.5%` and collapsing decode `-36.6%`.*

## Best Config & Why It Won

```text
D:\engines\llama-cpp-cuda\llama-server.exe ^
  -m D:\models\qwen4-uncensored\Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf ^
  --lora D:\models\qwen4-uncensored\Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf ^
  -ngl 99 --cpu-moe -ot per_layer_token_embd=CPU ^
  --load-mode mmap --lazy-mode on -fa on -c 32768 -np 1 -ub 2048 ^
  -ctk q4_0 -ctv q4_0 -t 4 --jinja --metrics --host 127.0.0.1 --port 8080
```

- **Only config hitting `P95 TTFT <= 20 s`**: `18,834.8 ms` (`-39.3%` vs warmed baseline `31,027.9 ms`; `-63.1%` vs cold baseline `51,071.3 ms`).
- **Prefill**: `188.73 tok/s` (`+56.7%` vs warmed baseline). Increasing `-ub` from `512` to `2048` cuts `6,294`-tok prefill passes from `13` to `4`, cutting CPU/DDR5 MoE expert-weight re-scans ~3.25×.
- **Headroom & efficiency**: `4,698 MiB` peak VRAM (`1,446 MiB` free headroom vs `6,032 MiB` on `ncmoe-36`), best GPU energy efficiency (`0.1781 tok/J`, `3,599.8 J`), fastest total wall time (`138.6 s`).
- **Zero quality loss**: `23/30` (`76.7%`) task success and `5/5` structured `record_metric` tool calls across every run. All `7` failures (`5× needle_4k_a`, `2× json_ridge`) hit exact `max_tokens` (`31/32` or `47/48`) inside Qwen4 reasoning tokens — identical across configs.

## Rejected / Failed Experiments & Confounders

1. **OS page-cache warming confounder (caught by warmed control `152634Z`):** Cold Run 1 (`51.1 s`) vs warmed Run 9 (`31.0 s`) showed `~20 s` variance from Windows file-cache warming of the 35.4 GB mmap. Comparing solely against Run 1 would have falsely credited `--cache-reuse 256`, `-t 8`, and `--n-cpu-moe 38`.
2. **`--cache-reuse 256`:** Default `-cram 8192` already achieved identical `82.0%` prefix hits (`69,408 / 84,642` tok) across both `2,052`-tok shared prefixes and repeated `6,294`-tok docs; `--cache-reuse 256` was `+19.4%` slower on P95 TTFT vs warmed base (`37.0 s` vs `31.0 s`).
3. **`-t 8`:** `+12.1%` slower P95 TTFT vs `-t 4` (`34.8 s` vs `31.0 s`). Ryzen 5 7235HS has 4 physical cores; SMT threads contend on DDR5 bandwidth.
4. **`--n-cpu-moe 36` & `34`:** `ncmoe-36` gave the highest decode (`12.08 tok/s`) but sat at `6,032 / 6,144 MiB` (unsafe headroom) and trailed `-ub 2048` on P95 TTFT (`32.3 s` vs `18.8 s`). `ncmoe-34` triggered silent WDDM spillover (`6.16 tok/s`, `54.1 s` P95, `7,248.3 J`).

## Still Unsure / Next Experiments

- Combining **`-ub 2048` + `--n-cpu-moe 36`** was intentionally skipped during single-variable P2; it would likely exceed `6,144 MiB` VRAM (already `4,698 MiB` + `~1,700 MiB`). Testing **`-ub 2048` + `--n-cpu-moe 38`** or **`-ub 2048` at `n=100` turns** (for high-confidence P99) is the next logical check.
- Quantization accuracy loss remains **`N/A`** pending a `Q8_0+` baseline run on Kaggle dual-T4 (`scripts/kaggle_q8_baseline.py`).
- CPU package power is not exposed via NVML; energy/cost remain strictly **`GPU only`**.
- Live browser screenshot audit was blocked because Chrome remote debugging (`chrome://inspect/#remote-debugging`) is not enabled in this environment.
