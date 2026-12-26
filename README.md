# LeanLLM v0.1.0

One local gateway, CLI, and truthful telemetry layer for running local LLMs on constrained GPUs.

- **Managed mode (`leanllm run`):** starts and supervises `llama-server` (`llama.cpp`), loads `configs/frozen_v010.json` by default, checks port availability, waits for `/health`, and stops only processes it started.
- **Attach mode (`leanllm attach`):** sits in front of an existing `llama.cpp`, `Ollama`, or OpenAI-compatible endpoint (URL with or without trailing `/v1`).

Both modes share one server, one config format, and one live dashboard at `/` (bundled as package data — fonts, CSS, and JS work outside the repo with zero external CDNs).

## Quick Start

```bash
# Install from GitHub tag
pipx install git+https://github.com/sumitsaini03/LeanLLM.git@v0.1.0

# Or editable local install for development
pip install -e ".[dev,gpu]"
```

### Commands

```bash
# 1. Inspect engine, VRAM, RAM, ports, and context size
leanllm doctor --backend llamacpp --engine-port 8080 --api-key-file <key-outside-repo>

# 2. Managed mode (loads configs/frozen_v010.json when present)
leanllm run --model <path-to-gguf> --api-key-file <key-outside-repo>

# 3. Attach mode (llama.cpp, Ollama, or OpenAI-compatible server; trailing /v1 allowed)
leanllm attach --backend llamacpp --url <llamacpp-base-url> --api-key-file <key-outside-repo>
leanllm attach --backend ollama   --url <ollama-base-url>
leanllm attach --backend openai   --url <openai-base-url>
```

Local machine paths (`engine_exe`, `model_path`, `lora_path`, `api_key_file`) belong in an uncommitted `configs/local.json` (gitignored). Tuning/sampling keys in `local.json` are ignored with a warning; implicit `local.json` LoRA drift against a frozen profile fails hard unless overridden explicitly with `--lora`.

On first loopback start, LeanLLM generates a CSPRNG gateway token once, stores it in `~/.leanllm/gateway.token` with current-user-only permissions (POSIX `0600`/`0700`, Windows SID `icacls`), prints it once with the base URL, and reuses it on later runs.

## Truthful Metrics by Backend

Missing metrics always display `N/A` with an explicit reason; estimated counts are labelled clearly.

| Metric | `llama.cpp` | `Ollama` | OpenAI-compatible |
|---|---|---|---|
| TTFT, ITL, total time (at gateway) | yes (first content/reasoning/tool delta) | yes | yes |
| Token counts | `/apply-template` + `/tokenize` (real `messages`+`tools`) | `usage` / duration counts | only if `usage` returned (estimated otherwise) |
| Context limit discovery | `/props` (`default_generation_settings.n_ctx`) | `/api/ps` `context_length` (fallback `/api/show` with actual model name) | `N/A` / `unknown` unless overridden |
| Prefill & decode speed | `timings` | duration fields on `/api/*` routes | `N/A` |
| Cached prompt tokens | `cache_n` | `prompt_eval_cached_count` (`/api/*`) | only if reported |
| GPU, RAM, commit headroom | local engine only | local engine only | local engine only |

### Ollama Context Length Note

Ollama often defaults to a **4K (`4096`) context window**. LeanLLM reads the active `context_length` from `/api/ps` (never querying model name `"default"`, never assuming `4096` when unreported). To raise it, start Ollama with `OLLAMA_CONTEXT_LENGTH=32768` or set `PARAMETER num_ctx 32768` in a Modelfile. Native `/api/chat` and `/api/generate` stream NDJSON by default when `"stream"` is omitted.

## Security Model

- Binds `127.0.0.1:8787` by default; refuses non-loopback binds unless an explicit token is supplied via `LEANLLM_GATEWAY_TOKEN` or `--gateway-token` (required on every route when non-loopback).
- On loopback, read-only dashboard/metrics `GET` routes may be open; `/v1/*` and all state-changing `POST` routes / mutating WebSocket commands require the gateway token (`401` without it).
- Unauthenticated `GET /health` and `GET /props` never attach the upstream engine API key outbound and never expose secrets or raw exception tracebacks.
- Ollama native pass-through (`/api/tags`, `/api/ps`, `/api/chat`, `/api/generate`) adds no credentials and is restricted to loopback client IPs (`403` otherwise; `404` on non-Ollama backends).
- Validates `Host` and `Origin` headers (`403` on mismatch; no wildcard `*` CORS).
- Prompt and reply contents are redacted from logs, SSE, and WebSocket events by default.
- Engine API keys are loaded strictly via `--api-key-file` outside the repository.

## Tested Versions, Frozen Profile & Known Limits

Proven on: **Windows**, RTX 3050 6 GB, Ryzen 5 7235HS, 24 GB RAM, `llama.cpp b13604` (`eab7ba7ff`), `Ollama 0.40.2` (`smollm2:135m`), Python `3.14.6`.

Frozen profile (`configs/frozen_v010.json`, `config_hash: 41b7651d5e712be3`): `-cram 0`, `--reasoning-preserve`, `--reasoning-budget 256` (`code_max_tokens: 1280`), `--top-k 20`, `lora_enabled: true`.

| Area | Status | Notes |
|---|---|---|
| Journeys J1, J2, J3, J5 | Verified live | `leanllm run` + `llama.cpp b13604`, `attach llamacpp`, `attach ollama 0.40.2` (OpenAI + default NDJSON), live dashboard HTTP/fonts/REST/WS |
| Journey J4 (`attach openai`) | Local stub verified / live remote `UNTESTED` | Verified against local OpenAI/vLLM stubs (with & without `/v1`, split tool calls, `429 Retry-After`); no live remote vLLM/Kaggle endpoint supplied |
| T5 (`-cms 2048`) | `UNTESTED` | Not triggered (`0` `cache_n` drops, max continuing `prompt_n = 2,471` across 24 W4 tuning runs) |
| G2 Backends | `PASS` (live remote `UNTESTED`) | Dropped-tool negative control `FAIL` |
| G3 Overhead | `PASS` | Fake P95 `5.604 ms` (`+50 ms` neg ctrl `69.565 ms` `FAIL`); live decode parity `18.52` vs `17.66 t/s` (`4.87%` ≤ 5%) |
| G5 Long Session (60 turns) | `PASS` | `27,449` final prompt tokens, `5,554` output tokens, `0` errors, `0%` truncation, TTFT P50 `2.93 s` / P95 `6.91 s`, tools `6/6 (100%)`, coding `3/4` vs `3/4` direct; 59-turn neg ctrl `INCOMPLETE` |
| G6 Overflow | `PASS` | Real `>32K` prompt (`56,134` tokens + `256` reserved) rejected `400 context_limit_exceeded` (`reached_engine: false`); opt-in compaction `200` (`31,669` tokens, `PIN_G6=OMEGA-900` preserved); guard-off neg ctrl `FAIL` |
| G7 Soak | `PASS` | 10-min pilot (`764.5 s`, `3` cycles, drift `+8.03%`), kill-engine neg ctrl (`503 engine_alive: false` → `FAIL`), 2-hour soak (`7,371.0 s`, `31` cycles, `530` turns, decode drift `-0.61%`, commit headroom min `3.41 GB`, `7/7` pilot sensors present, `0` crashes/leftovers) |
| Peak VRAM during 2h soak | Known limit | Peaked at **`5,757.2 MiB`** (0 OOM/crashes, under 6,144 MiB hardware limit, above the 5,600 MiB tuning target margin) |
| Git history hygiene | Known note | `0` real secrets and `0` non-noreply emails across history; 6 pre-fix personal-path references in historic commits `63618fc` and `84ee873` were removed from `HEAD` |

## Development & Tests

```bash
pytest server/tests/ scripts/tests/ leanllm/tests/ -v
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
