# LeanLLM-6GB

Unified local inference telemetry bridge, OpenAI-compatible pass-through proxy, and dual-mode dashboards tuned for consumer 4–8 GB VRAM GPUs (reference machine: NVIDIA GeForce RTX 3050 6 GB Laptop GPU, ~23.7 GiB system RAM).

## Components

| Component | Path | Port | Purpose |
| :--- | :--- | :--- | :--- |
| Inference engine (`llama-server.exe`) | `./engine/` or WinGet PATH | `127.0.0.1:8080` | Local GGUF inference (`--jinja --metrics`) |
| Optional Strata engine (`strata`) | PATH | `127.0.0.1:8095` | Alternate engine exposing `/v1/telemetry` |
| Telemetry Bridge & Proxy | [server/telemetry_bridge.py](server/telemetry_bridge.py) | `127.0.0.1:8787` | FastAPI + uvicorn: live NVML/psutil metrics, engine scraper, SSE `/api/events`, OpenAI proxy `/v1/chat/completions`, CSV logger |
| Maximalist 3-tab Dashboard (live) | [server/static/index.html](server/static/index.html) | `http://127.0.0.1:8787/` | Real-time 1 Hz polls + SSE `qagent` turn stream (`Cockpit`, `Eval & Diff`, `CLI & Import`) |
| Minimalist Bento Dashboard (offline) | [index.html](index.html) | static file | Zero-build offline VRAM headroom calculator & benchmark sheet (`DESIGN.md`, `PRODUCT.md`) |
| Rust `qagent` harness | `../lean llm/` | `127.0.0.1:7860` | Defaults to `http://127.0.0.1:8787` (`QAGENT_MODEL_URL`, `LEANLLM_API_BASE`, or `OPENAI_BASE_URL`) |

## Verified Hardware Baseline

From [docs/hardware_baseline.txt](docs/hardware_baseline.txt):

| Metric | Value |
| :--- | :--- |
| GPU | `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`compute_cap` `8.6`, driver `621.40`) |
| VRAM | `6,144 MiB` total / `5,112 MiB` free at baseline capture (`1,032 MiB` OS/display reserve) |
| System RAM | `25,439,199,232` bytes (~`23.7 GiB`) |

## Prerequisites & Notes

- **Installed `llama-server.exe`:** WinGet `0.7.0-dev (build 11748, commit 3bb63cbcb)` currently reports `Vulkan0` only (`--list-devices`). For CUDA Tensor Core execution, place a CUDA build at `engine/llama-server.exe`.
- **Model weights:** No `.gguf` shards are committed or currently present in `models/`. Note that `C:` has limited free space; store ~35 GB `AD-IQ4_XS` 2-shard weights on `D:` and pass `MODEL_PATH`.
- **Python environment:** Create `.venv` and install [server/requirements.txt](server/requirements.txt) (`fastapi`, `uvicorn`, `httpx`, `nvidia-ml-py`, `psutil`, `pytest`).

## Split-Screen Startup

### 1. Start the engine + telemetry bridge (Git Bash)

```bash
# With weights placed on D:\ (matched -ctk and -ctv invariant enforced):
MODEL_PATH="D:/models/qwen4-uncensored/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf" \
LORA_PATH="D:/models/qwen4-uncensored/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf" \
KV_TYPE=q8_0 CTX=32768 UBATCH=1024 \
bash scripts/start_all.sh
```

Verified `llama-server.exe` invariants:
- `-ngl 99 --cpu-moe -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on -fa on -np 1 --jinja --metrics`
- `-ctk` and `-ctv` must always match (`f16`/`f16`, `q8_0`/`q8_0`, or `q4_0`/`q4_0`).

Open `http://127.0.0.1:8787` in the left pane (dashboard). If no model is loaded yet, the bridge still runs with live `pynvml` GPU/RAM readings and shows `ENGINE OFFLINE`.

### 2. Start `qagent` in the right pane

```bash
cd "../lean llm"
LEANLLM_API_BASE="http://127.0.0.1:8787/v1" cargo run --release -- --ctx 32768
```

Every `qagent` request through `http://127.0.0.1:8787/v1/chat/completions` streams live into the dashboard console via `GET /api/events` and appends verified TTFT, TPOT, prefill tok/s, decode tok/s, tool-call count, VRAM, and RAM snapshots to `benchmarks/results.csv`.

## Running Tests

```bash
# Python bridge & proxy tests
.venv/Scripts/python.exe -m pytest server/tests/ -v

# Rust qagent tests (sibling directory)
cd "../lean llm" && cargo test
```

## Measured Benchmarks (`benchmarks/results.csv` & `benchmarks/eval_runs.jsonl`)

All runs captured live through `http://127.0.0.1:8787/v1/chat/completions` (`67` rows in `benchmarks/results.csv`, `9` full suites in `benchmarks/eval_runs.jsonl`, RTX 3050 6 GB Laptop GPU `sm_86`, ~`23.7 GiB` DDR5 RAM, `32K` context).

### `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (`AD-IQ4_XS`, `33.00 GiB`, `32K` ctx)

- **`llama.cpp CUDA0 b13604`:** `-ngl 99 --cpu-moe -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on -fa on -np 1 -ub 1024 --lora Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf --jinja --metrics`
- **`Strata strata-q4-lite 0.1.89` (CUDA 13):** `trunk40-AD-IQ4_XS.gguf` + `AD-IQ3_S-00002-of-00002.gguf` (`Q4_0` PLE table, because `strata-q4-lite 0.1.89` rejects `AD-IQ4_XS` v6's `Q4_1` PLE shard 2) + `strata-pack` (`iq_pack.py --compat-bf16`, AVX-2) + `--spec 4 --prefill 1024 --vram-reserve-mib 1032` (no separate MTP drafter pack).

| Engine / Config | KV | Short Dec (t/s) | 1K Prefill (t/s) | Codegen Dec (t/s) | Warm TTFT (ms) | VRAM Peak (MiB) | NVMe R Peak (MB/s) | PCIe RX Peak (MB/s) | Eval Score |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `llama.cpp CUDA0` | `f16` | **`12.54`** | `194.21` | **`16.76`** *(1K: `17.98`)* | **`1,517.1`** | `4,702` | `1,248.3` | `13,210.4` | **`5/5`** |
| `llama.cpp CUDA0` | `q4_0` | `11.98` | `181.09` | `15.99` *(1K: `16.04`)* | `1,707.6` | **`4,144`** | `1,377.1` | `9,988.9` | **`5/5`** |
| `llama.cpp CUDA0` | `q8_0` | `10.70` | `139.08` | `15.42` *(1K: `13.98`)* | `4,396.1` | `4,330` | `1,356.4` | `9,527.1` | **`5/5`** |
| `Strata q4-lite` (`direct`) | `int8` | `6.20` | **`288.10`** | `6.50` | `3,374.4` | `5,770` | `6,483.9` | `14,689.3` | **`5/5`** |
| `Strata q4-lite` (`mmap`) | `q4_0` | `6.20` | `—` | `6.20` | `8,318.4` | `5,671` | `5,754.5`* | `3,343.3` | **`5/5`** |

*\*Note: One `kpi_codegen_256` sample in `strata-mmap-q4` recorded a `37,191 MB/s` burst counter delta; `5,754.5 MB/s` reflects the sustained `kpi_short_128` peak. `kpi_prefill_1k` in `strata-mmap-q4` returned `TTFT=2,011.8 ms` without `usage`/`timings` fields.*

Key verified takeaways on **6 GB VRAM / 24 GB RAM**:
- **Every `Qwen4-35B-A3B` config scored `5/5` (`25/25`)** on deterministic coding & structured tool-call evals (`tool_write_file`, `tool_shell_cmd`, `code_merge_intervals`, strict raw JSON `json_schema_strict`, `code_bugfix_binary_search`).
- **Best overall daily driver: `llama.cpp CUDA0 b13604` with `-ctk f16 -ctv f16` (or `q4_0` for maximum VRAM headroom):** `Qwen4-35B-A3B` has only 10 attention layers (3:1 hybrid MoE), so even **`f16` @ `32K`** fits comfortably at **`4,702 / 6,144 MiB`** (`1,442 MiB` free) and delivers **`16.76–17.98 t/s` decode** (**`2.6–2.9×` faster than `Strata` without MTP** on this machine) with **`1,517 ms`** warm TTFT and **`8 s`** load time.
- **Strata `strata-q4-lite` wins 1K prefill (`288.1 t/s`, `+48%` over `llama.cpp f16`):** Without an MTP drafter pack, Strata ran at `100%` GPU util, `5,671–5,770 MiB` VRAM, and heavy `5.7–6.5 GB/s` NVMe reads (`6.1–6.5 t/s` decode). Also, `strata-glimmer` (`v0.2.38`) targets `muse-glimmer` only, and `strata-q4-lite 0.1.89` rejects `AD-IQ4_XS` v6's `Q4_1` PLE shard 2 (solved here by pairing with `AD-IQ3_S`'s `Q4_0` shard 2).

### `unsloth/Qwen3-0.6B-GGUF` (`Q4_K_M`, `378.3 MiB`, `32K` ctx)

| Engine / Backend | KV (`-ctk`/`-ctv`) | Short Decode (t/s) | 1K Prefill (t/s) | Codegen Decode (t/s) | Min TTFT (ms) | VRAM Peak (MiB) | Eval Score |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `llama.cpp` `CUDA0` (`b13604`) | `q8_0` | `166.85` | `8,517.75` | **`216.23`** | `129.8` | `3,297` | **`4/5`** |
| `llama.cpp` `CUDA0` (`b13604`) | `f16` | `191.43` | **`9,425.51`** | `213.17` | `187.3` | `4,932` | **`4/5`** |
| `llama.cpp` `CUDA0` (`b13604`) | `q4_0` | `185.58` | `8,321.33` | `213.45` | **`77.7`** | **`2,452`** | **`0/5`** *(gibberish collapse)* |
| `llama.cpp` `Vulkan0` (`b11748`) | `q8_0` | `142.00` | `146.63` | `115.39` | `208.7` | `3,153` | **`4/5`** |

Key takeaways: **`CUDA0 b13604` is `1.87×` faster on codegen decode and `58×` faster on 1K prefill** than WinGet `Vulkan0 b11748`, and **`q4_0` KV collapses `Qwen3-0.6B` to `0/5`** (while holding `5/5` on `Qwen4-35B-A3B`). Always validate KV quantization per model family with real evals.
