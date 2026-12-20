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

## Measured Benchmarks (`benchmarks/results.csv`)

No real `.gguf` end-to-end runs have been recorded in `benchmarks/results.csv` yet (no local `.gguf` model shards are present on disk; `C:` has ~16 GB free while `D:` has ~196 GB free). Mocked proxy smoke-test measurements are intentionally excluded from `benchmarks/results.csv`.

Once you run prompts through `qagent -> http://127.0.0.1:8787/v1 -> llama-server.exe`, real rows will populate `benchmarks/results.csv` automatically with columns:

`timestamp,engine,model,quant,kv,ctx,stream,ttft_ms,tpot_ms,prefill_tps,decode_tps,prompt_tokens,completion_tokens,tool_calls,vram_used_mb,vram_total_mb,gpu_util_pct,gpu_temp_c,ram_used_gb,source`
