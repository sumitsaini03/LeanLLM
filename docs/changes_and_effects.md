# Changes & Effects Summary (`feat/accurate-telemetry-and-perf`)

**Date:** 2026-12-23 · **Base:** `master` (`415e069`) · **Head:** `1b150f6`  
**Diff scope:** `21 files changed, 21,311 insertions(+), 328 deletions(-)` across 3 commits.  
**Hardware:** RTX 3050 6 GB Laptop (`GA107`, `sm_86`, 20 SMs, `15.28 TFLOPS` dense FP16 TC, `168.02 GB/s` GDDR6), AMD Ryzen 5 7235HS (4C/8T), `2 × 12 GB DDR5-4800` (`76.8 GB/s` peak).  
**Target engine/model:** `llama.cpp b13604` (`commit eab7ba7ff`, CUDA0) · `Qwen4-35B-A3B-Uncensored-AD-IQ4_XS` + `Repair-LoRA.gguf` (`q4_0` KV, `32K` ctx).

---

## 1. Commit Overview

| Commit | Scope | Files | High-level Effect |
|---|---|---|---|
| `6a29c12` | P0/P1 backend & tests | `server/metrics_core.py`, `server/telemetry_bridge.py`, `server/tests/test_metrics_core.py`, `server/tests/test_telemetry_bridge.py`, `scripts/kaggle_q8_baseline.py` | Eliminates fabricated/mixed KPIs, aligns `/metrics` to real `llama.cpp b13604`, adds per-request GPU energy integration, Win32 PDH hard page faults, run fingerprints, and `/api/runs` + `/api/compare`. |
| `ebd5379` | P0/P1 UI & benchmark runner | `index.html`, `styles.css`, `app.js`, `scripts/bench_runner.py` | Surfaces honest status/`n`/timestamp badges on every KPI tile, adds run-scope selector, Offload & Quality panel, side-by-side Run Compare view, and deterministic `leanllm-bench-v1` runner. |
| `1b150f6` | P2 tuning & report | `docs/experiment_report.md`, `benchmarks/runs/*.json` (9 runs), `benchmarks/results.csv`, `benchmarks/turns_v2.jsonl`, `server/metrics_core.py` (tie-delta fix) | Cuts `TTFT P95` to `18,834.8 ms` (`<= 20 s` goal) via `-ub 2048` with zero task-success regression, exposes OS page-cache warming confounder and `--n-cpu-moe 34` WDDM spillover cliff. |

---

## 2. File-by-File Changes & Effects

### Backend & Telemetry (`6a29c12`, tie-delta fix in `1b150f6`)

| File | Change | Effect |
|---|---|---|
| `server/metrics_core.py` (+379 lines) | Pure, tested math module: verified dense GA107 constants (`15.28 TFLOPS` FP16 TC, `7.64 TFLOPS` FP32, `168.02 GB/s` GDDR6, `76.8 GB/s` DDR5-4800, `90.9 FLOP/B` ridge); `nearest_rank_percentile` & `percentile_bundle` (`low_confidence_p99` when `n < 100`); trapezoidal `integrate_energy_joules`; `compute_goodput_and_output_tps` (hard guard `goodput_tps <= output_tps`); run store (`save/load/list`); `summarize_run_turns`; `compare_run_summaries` (fixed `pct == 0` -> `improved = None` in `1b150f6`); `read_baseline_quant_loss`. | Replaces ad-hoc mixing and sparse peak (`34.0 TFLOPS`) with reproducible, unit-tested formulas. Old `80.8 tok/s` goodput artifact (averaging `qwen3-0.6b` + `qwen4-35b-a3b` decode rates) can no longer occur. |
| `server/telemetry_bridge.py` (+1,108/-240 net) | Imports `metrics_core`. Adds zero-subprocess Win32 PDH `_PdhPageFaultCounter` (`\Memory\Pages Input/sec`, `\Memory\Page Reads/sec`) on slow sampler thread; `_RequestPowerIntegrator` (~25 ms NVML board power sampling during each request); per-chunk streaming `itl_samples_ms` capture; real `b13604` Prometheus keys (`llamacpp:kv_preemptions_total`, `llamacpp:prompt_tokens_cached_total`, `llamacpp:n_busy_slots_per_decode`, `llamacpp:n_tokens_max`, `llamacpp:spec_decode_num_*`); strict `timings.prompt_n` vs `cache_n` separation; separate `aborted_total` counter (never counted as preemption); `queue_wait_ms` from `TTFT - timings.prompt_ms` when streaming; offline `N/A` semantics for live-only metrics; v2 JSONL + run JSON persistence while keeping legacy 20-col `results.csv` intact; new endpoints `/api/runs/start`, `/api/runs/{id}/finish`, `/api/runs/{id}/grade`, `/api/runs`, `/api/runs/{id}`, `/api/compare`, `/api/offload`, `/api/engine_config`. | Every KPI now carries `{value, unit, tag, sub, n, timestamp, reason?}`. Offline engine reports `N/A` instead of fake `"Live"` `0`; `kv_cache_util_pct` reports `N/A` on `b13604` (which omits `kv_cache_usage_ratio`); `quant_accuracy_loss` reports `N/A` without an external `Q8_0+` baseline; energy/cost strictly aggregate integrated GPU joules and output tokens from identical turns (`GPU only`); legacy mixed CSV safely scopes to latest single config (`59` other-config rows excluded) with `goodput = N/A` because `busy_ms` is absent. |
| `server/tests/test_metrics_core.py` (+146 lines) | 8 unit tests covering goodput invariant & wall-clock window, no rate averaging, percentile low-confidence gate, trapezoid energy integration, `Q8_0+` baseline gate, dense constants, run persistence & `% change` compare. | Prevents regressions in P0 correctness rules. |
| `server/tests/test_telemetry_bridge.py` (+181/-? lines) | Updated `b13604` real `/metrics` fixture test; added `test_api_kpis_offline_honesty_and_scoped_runs` and `test_online_b13604_kv_na_and_aborted_not_preempted`; isolated run/turn/baseline temp paths in proxy tests. | Suite expanded from 10 to **19 tests — all passing (`19/19`)**. |
| `scripts/kaggle_q8_baseline.py` (+112 lines) | Ready-to-run Kaggle dual-T4 script to evaluate a `Q8_0+` baseline on the fixed eval set (`leanllm-fixed-eval-v1`). | Unblocks future honest `quant_accuracy_loss` measurement (cannot fit `Q8_0` 35B on 6 GB laptop). |

### Frontend Dashboard (`ebd5379`)

| File | Change | Effect |
|---|---|---|
| `index.html` (+221/-? lines) | Replaced hardcoded initial `"Live"`/`0` values with `—` / `N/A`. Added `Run scope` `<select>` in KPI header; per-tile `n=` & timestamp metadata slot; renamed `Interconnect overhead` → **`PCIe utilization`**; labeled `Cost / 1M (GPU only)` and `Tokens / J (GPU only)`; updated tooltips for `b13604`, dense `15.28 TFLOPS` roofline (`90.9 FLOP/B` ridge), separate GPU/RAM BW, and `Q8_0+` baseline gate. Added flat **Offload & Quality** (`span-4`) and **Run Compare** (`span-8`) bento cards with empty/error states. | Removes misleading offline defaults, exposes placement/paging/task quality in one place, and enables side-by-side before/after comparison of any two saved runs without nested cards. |
| `styles.css` (+54/-? lines) | Styles for `.kpi-foot-meta`, `.kpi-sample`, `.scope-select`, `.compare-pickers`, `.compare-fp-line`, `.delta-good`, `.delta-bad`, `.source-stale`, and `content-visibility: auto` for `.offload-card` / `.compare-card`. | Keeps flat Optical Calibration Sheet layout, `>= 12px` readable labels, WCAG AA contrast, and `impeccable detect` at exit `0` with 0 P0/P1 findings. |
| `app.js` (+214/-? lines) | Added `applyOffloadPanel`, `fetchScopedKpis`, `renderRunSelectors`, `loadRunsList`, `loadRunComparison`, `fmtShortTime`; switched KPI rendering to `pcie_utilization`, `stale` badge styling, `n=` + timestamp + `low conf.` suffixes, and neutralized WS KPI overwrites when a specific run scope is selected. | Live WebSocket telemetry, run scoping, Offload & Quality panel, and Run Compare dropdowns all stay in sync without console errors. |

### Benchmark Runner & P2 Evidence (`ebd5379`, `1b150f6`)

| File | Change | Effect |
|---|---|---|
| `scripts/bench_runner.py` (+438 lines) | Fixed `leanllm-bench-v1` suite with 2 excluded warm-ups and deterministic 6-turn cycle (short math/JSON, back-to-back shared-prefix multi-turn, distinct long docs, structured `record_metric` tool call). Posts fingerprints to `/api/runs/start`, streams via `127.0.0.1:8787`, grades `tool_parsed` + `task_passed`, and closes via `/api/runs/{id}/finish`. | Produces reproducible, fingerprinted runs with real per-chunk ITL, `cache_n`/`prompt_n`, GPU energy, and task grading. *(Note: `long_4k` tokenized to `6,294` tokens; kept frozen identically across all 9 runs.)* |
| `benchmarks/runs/*.json` (9 files) | Full turn-by-turn records + fingerprints + summaries for every P2 experiment, including failed `--n-cpu-moe 34` and warmed baseline control. | Powers live `Run Compare` and `Run scope` on `http://127.0.0.1:8787/`. |
| `benchmarks/results.csv`, `benchmarks/turns_v2.jsonl` | Appended 270 benchmark turns (`9 × 30`) from the proxy runs. | Preserves raw historical turn log alongside run JSONs. |
| `docs/experiment_report.md` (+61 lines) | One-page P2 report documenting setup, full 9-run matrix, winning flags, confounders, rejected configs, and open items. | Provides standalone decision record. |

---

## 3. Effect on Metric Accuracy (Before vs After)

| Metric / Aspect | Before (`415e069`) | After (`1b150f6`) |
|---|---|---|
| Goodput | `80.8 tok/s` vs `8.0 tok/s` decode (averaged per-turn rates across mixed `qwen3-0.6b` + `qwen4-35b-a3b` rows) | `SLO-passing output tok ÷ busy time of ALL turns`, single config only (`goodput <= output_tps`). Legacy CSV without `busy_ms` shows `N/A`. |
| Offline live-only cards | Showed `"Live"` `0` for queueing delay, batch size, preemption | Show `N/A` with reason (`"Engine offline"`). Saved run metrics show `Stale` with `n` and timestamp. |
| Preemption | Counted aborted zero-token streams as preemptions | Uses real `llamacpp:kv_preemptions_total`; aborted streams tracked separately (`aborted_total`). |
| KV cache utilization | Assumed `llamacpp:kv_cache_usage_ratio` existed | Returns `N/A` on `llama.cpp b13604` (verified missing in live `/metrics`). |
| Percentiles | P99 only, mean TPOT fallback, no confidence label | `P50 / P95 / P99` with `n`; `low confidence` flagged when `n < 100`; real per-token chunk ITL gaps (`n ≈ 671–680`). |
| Roofline & memory BW | Sparse `34.0 TFLOPS` peak (ridge `~202 FLOP/B`); mixed GPU/NVML BW | Dense `15.28 TFLOPS` FP16 TC peak (**ridge `90.9 FLOP/B`**), formula shown, GPU (`168.02 GB/s`) & DDR5-4800 (`76.8 GB/s`) reported separately as `Est.`. |
| Interconnect | Named "Interconnect overhead" | Renamed **`PCIe utilization`** (traffic % of `13.4 GB/s` probe, not time overhead). |
| Quant accuracy loss | Compared `q4_0` KV vs `f16` KV (`0.0 pp`) | **`N/A`** until an external `Q8_0+` baseline runs (`scripts/kaggle_q8_baseline.py`). |
| Energy & cost | Divided decode speed by single peak/idle power reading | Trapezoidal integral of live `~25 ms` NVML GPU power per turn; `tok/J = output_tokens ÷ joules` from identical turns, labeled **`GPU only`**. |

---

## 4. Effect on Serving Performance (P2 Single-Variable Matrix, `n=30`)

Goal: **`TTFT P95 <= 20 s`** without lowering task success.

| Run (single change vs base) | Wall | TTFT P50 | TTFT P95 | vs Warm Base P95 | Prefill | Decode | Goodput / Out | VRAM peak | GPU E (`tok/J`) | Task (`Tool`) | Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `base` (cold Run 1, `-ub 512`) | `258.6 s` | `879.9 ms` | `51,071.3 ms` | `+64.6%` (cold) | `82.95` | `8.76` | `0.24 / 2.51` | `4,326 MiB` | `4,694.6 J` (`0.1382`) | `23/30` (`5/7`) | Cold mmap baseline |
| `base` (warmed control, `-ub 512`) | `194.4 s` | `778.8 ms` | `31,027.9 ms` | `0.0%` | `120.45` | `9.71` | `0.00 / 3.34` | `3,979 MiB` | `3,766.1 J` (`0.1723`) | `23/30` (`5/7`) | Warmed control |
| `--cache-reuse 256` | `187.8 s` | `698.2 ms` | `37,036.3 ms` | `+19.4%` | `115.83` | `11.70` | `1.57 / 3.46` | `4,160 MiB` | `4,264.1 J` (`0.1522`) | `23/30` (`5/7`) | Rejected (same `82.0%` hit) |
| `-ub 1024` | `172.6 s` | `687.9 ms` | `25,686.5 ms` | `-17.2%` | `138.30` | `10.41` | `1.03 / 3.71` | `4,357 MiB` | `3,789.5 J` (`0.1692`) | `23/30` (`5/7`) | Helpful, still `> 20 s` |
| **`-ub 2048`** | **`138.6 s`** | **`723.6 ms`** | **`18,834.8 ms`** | **`-39.3%`** | **`188.73`** | **`11.30`** | **`1.74 / 4.62`** | **`4,698 MiB`** | **`3,599.8 J` (`0.1781`)** | **`23/30` (`5/7`)** | **Winner (`<= 20 s` met)** |
| `--n-cpu-moe 38` | `204.4 s` | `811.0 ms` | `36,134.7 ms` | `+16.5%` | `110.00` | `10.04` | `0.27 / 3.18` | `5,343 MiB` | `4,850.1 J` (`0.1338`) | `23/30` (`5/7`) | Rejected |
| `--n-cpu-moe 36` | `169.9 s` | `842.9 ms` | `32,345.0 ms` | `+4.2%` | `132.27` | `12.08` | `1.67 / 3.82` | `6,032 MiB` | `4,270.0 J` (`0.1520`) | `23/30` (`5/7`) | Fastest decode, unsafe VRAM |
| `-t 8` | `199.8 s` | `751.4 ms` | `34,780.0 ms` | `+12.1%` | `114.15` | `9.93` | `0.13 / 3.25` | `3,985 MiB` | `3,818.9 J` (`0.1699`) | `23/30` (`5/7`) | Rejected (4C SMT contention) |
| `--n-cpu-moe 34` | `276.9 s` | `835.3 ms` | `54,098.6 ms` | `+74.4%` | `89.29` | `6.16` | `0.00 / 2.34` | `5,975 MiB` | `7,248.3 J` (`0.0895`) | `23/30` (`5/7`) | Failed (WDDM spillover) |

**Key takeaway:** On `Qwen4-35B-A3B` hybrid CPU-MoE, raising `-ub` from `512` → `2048` cuts `6,294`-tok prefill passes from `13` to `4` (fewer DDR5 expert-weight scans), cutting `TTFT P95` by **`-39.3%` vs warmed base (`-63.1%` vs cold Run 1)**, raising prefill **`+56.7%`**, raising decode **`+16.4%`**, improving GPU energy efficiency **`+3.4%`** (`-4.4%` joules), keeping `1,446 MiB` VRAM headroom (`4,698 / 6,144 MiB`), and preserving `23/30` task success (`5/5` structured tool calls; all 7 failures were `max_tokens` thinking truncation identical across configs).

---

## 5. Verification & Remaining Open Items

- **Verified:** `pytest server/tests/ -v` (**19/19 passed**); `node --check app.js` (exit `0`); `impeccable detect --json index.html styles.css` (exit `0`, 0 P0/P1 findings, 2 pre-existing advisories); live bridge verified at `http://127.0.0.1:8787/` with all 9 runs in **Run Compare** and offline `N/A`/`Stale` tags intact.
- **Open items:**
  - `TTFT P99` remains `low confidence` (`n=30 < 100`); run `-ub 2048` at `n=100` before quoting P99.
  - Combined `-ub 2048` + `--n-cpu-moe 38` has not been tested (`-ub 2048` + `36` likely exceeds `6,144 MiB`).
  - `quant_accuracy_loss` remains `N/A` pending Kaggle dual-T4 `Q8_0+` run.
  - CPU package power is not exposed by NVML (`GPU only` labeled).
  - Live Chrome DevTools visual screenshot audit remains blocked while `chrome://inspect/#remote-debugging` is disabled.
  - Branch `feat/accurate-telemetry-and-perf` is not yet merged to `master`.
