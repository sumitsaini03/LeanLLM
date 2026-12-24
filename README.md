# LeanLLM v0.1.0

One local gateway, CLI, and truthful telemetry layer for running local LLMs on constrained GPUs.

- **Managed mode:** starts and supervises `llama-server` (`llama.cpp`) directly.
- **Attach mode:** sits on top of an existing `llama.cpp`, `Ollama`, or any OpenAI-compatible server.

Both modes share one codebase, one config format, and one live dashboard at `/`.

## Quick Start

```bash
# Install from GitHub tag (Gate G8)
pipx install git+<repo-url>@v0.1.0

# Or editable local install for development
pip install -e ".[dev]"
```

### Commands

```bash
# 1. Inspect engine, VRAM, RAM, ports, and context size
leanllm doctor --backend llamacpp --engine-port 8080

# 2. Managed mode (starts & supervises llama-server with the loq-6gb profile)
leanllm run --model <path-to-gguf> --profile loq-6gb --api-key-file <key-outside-repo>

# 3. Attach mode (llama.cpp, Ollama, or any OpenAI-compatible server)
leanllm attach --backend llamacpp --url <llamacpp-base-url>
leanllm attach --backend ollama   --url <ollama-base-url>
leanllm attach --backend openai   --url <openai-base-url>
```

Local machine paths (`engine_exe`, `model_path`, `lora_path`, `api_key_file`) belong in an uncommitted `configs/local.json` (gitignored).

## Truthful Metrics by Backend

Missing metrics always display `N/A` with an explicit reason; estimates are labelled and hidden by default.

| Metric | `llama.cpp` | `Ollama` | OpenAI-compatible |
|---|---|---|---|
| TTFT, ITL, total time (at gateway) | yes | yes | yes |
| Token counts | yes | yes | only if `usage` returned |
| Prefill & decode speed | `timings` | duration fields on `/api/*` routes | `N/A` |
| Cached prompt tokens | `cache_n` | `prompt_eval_cached_count` (`/api/*`) | only if reported |
| Queue, preemption, KV | `/metrics` if present | `N/A` | `N/A` |
| GPU, RAM, power | local engine only | local engine only | local engine only |

### Ollama Context Length Note

On 6 GB GPUs, Ollama defaults to a **4K (`4096`) context window** and `/v1/chat/completions` requests cannot raise it. `leanllm doctor` and `leanllm attach --backend ollama` detect this and instruct you to set `OLLAMA_CONTEXT_LENGTH=32768` or configure `PARAMETER num_ctx 32768` in a Modelfile.

## Security Model

- Binds `127.0.0.1:8787` by default; refuses non-loopback binds without a gateway token (`LEANLLM_GATEWAY_TOKEN` / `--gateway-token`).
- `/v1/*` routes require the caller's gateway token (`401` without it; never attaches the upstream engine key for an unauthenticated caller).
- Ollama native pass-through (`/api/chat`, `/api/generate`, `/api/tags`) adds no credentials and is loopback-only.
- Validates `Host` and `Origin` headers (`403` on mismatch; no wildcard `*` CORS).
- Prompt and reply text are redacted from logs by default.
- Engine API keys are loaded via `--api-key-file` strictly outside the repository.

## Development & Tests

```bash
pytest server/tests/ scripts/tests/ -v
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
