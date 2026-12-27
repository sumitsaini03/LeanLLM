# LeanLLM

Local gateway, CLI, and truthful telemetry dashboard for `llama.cpp`, `Ollama`, and OpenAI-compatible servers on constrained GPUs — self-hosted UI, zero external CDNs, works from any folder.

![LeanLLM live dashboard](docs/assets/dashboard-hero.png)

| VRAM & Config | Engine Comparison & Launch | Hardware & Kernel |
| :---: | :---: | :---: |
| ![VRAM Budget and Configuration](docs/assets/dashboard-vram-config.png) | ![Engine Comparison and Launch Command](docs/assets/dashboard-engine-launch.png) | ![Hardware and Kernel telemetry](docs/assets/dashboard-hardware-kernel.png) |

---

## Install

Requires **Python 3.10+** and **Git**. Installs `pipx`, auto-adds `leanllm[gpu]` when `nvidia-smi` exists, and updates `PATH` (open a **new** terminal afterward).

```powershell
# Windows (PowerShell 5.1+)
irm https://raw.githubusercontent.com/sumitsaini03/LeanLLM/master/install.ps1 | iex
```

```bash
# Linux / macOS
curl -fsSL https://raw.githubusercontent.com/sumitsaini03/LeanLLM/master/install.sh | bash
```

```bash
# Manual (pipx) / Developer (editable)
pipx install "leanllm[gpu] @ git+https://github.com/sumitsaini03/LeanLLM.git@v0.1.1"
pip install -e ".[dev,gpu]"
```

Installer flags: `-Ref`/`--ref <tag>` (`v0.1.1`), `-Gpu`/`--gpu`, `-NoGpu`/`--no-gpu`, `-Local`/`--local`, `-Force`/`--force`, `-DryRun`/`--dry-run`.

---

## Quick Start

```bash
leanllm doctor                                                      # hardware, ports, context
leanllm attach --backend ollama   --url http://127.0.0.1:11434      # OpenAI + default NDJSON
leanllm attach --backend llamacpp --url http://127.0.0.1:8080       # optional --api-key-file
leanllm attach --backend openai   --url https://your-endpoint/v1    # /v1 optional
leanllm init && leanllm run                                         # managed llama-server
```

- **Dashboard:** `http://127.0.0.1:8787/` (read-only on loopback; paste the printed token via **Token** for mutating controls).
- **Token:** generated once in `~/.leanllm/gateway.token` (user-only perms), printed once with the base URL, reused on later runs.
- **Ollama 4K default:** raise context with `OLLAMA_CONTEXT_LENGTH=32768 ollama serve` (or `PARAMETER num_ctx 32768` in Modelfile).

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="<printed-token>")
for ch in c.chat.completions.create(model="local", messages=[{"role":"user","content":"Hi"}], stream=True):
    if ch.choices[0].delta.content: print(ch.choices[0].delta.content, end="", flush=True)
```

---

## Parameters

### CLI Commands

| Command | Key Flags (defaults) |
|---|---|
| `run` | `--model`, `--lora`, `--engine-exe` (`llama-server`), `--engine-port` (`8080`), `--api-key-file`, `--frozen-config`, `--ignore-frozen`, `--profile` (`loq-6gb`), `--local-config`, `--host` (`127.0.0.1`), `--port` (`8787`), `--gateway-token`, `--request-timeout` (`600.0`), `--startup-timeout` (`120.0`), `--context-limit`, `--allow-compaction`, `--allow-nonstream-retry`, `--log-prompt-content`, `--quiet`, `--dry-run` |
| `run` overrides | `--ctx-size`, `--cache-ram`, `--ctx-checkpoints`, `--checkpoint-min-step`, `--reasoning-budget`, `--reasoning-preserve`/`--no-reasoning-preserve`, `--top-k`, `--temp` *(marks `frozen+override`, recomputes `config_hash`)* |
| `attach` | `--backend` (`llamacpp\|ollama\|openai`, req.), `--url` (req., `/v1` normalized), `--api-key-file`, `--gateway-token`, `--host` (`127.0.0.1`), `--port` (`8787`), `--local-config`, `--request-timeout` (`600.0`), `--context-limit`, `--allow-compaction`, `--allow-nonstream-retry`, `--log-prompt-content`, `--quiet`, `--dry-run` |
| `init` | `--engine-exe`, `--model`, `--lora`, `--api-key-file` (outside repo), `--out` (`~/.leanllm/local.json`), `--non-interactive`, `--force` |
| `doctor` | `--backend` (`llamacpp`), `--url`, `--gateway-port` (`8787`), `--engine-port` (`8080`), `--api-key-file` (`/props` only), `--local-config`, `--json`, `--strict` |

### Config Files & Env Vars

- **`local.json`** (search order: `<cwd>/configs/local.json` → `$LEANLLM_HOME/local.json` → repo root). Paths only: `engine_exe`, `model_path`, `lora_path`, `api_key_file` *(tuning keys ignored with warning)*.
- **Frozen profile** ([configs/frozen_v010.json](configs/frozen_v010.json), `config_hash: 41b7651d5e712be3`):
  `--fit off -ngl 99 --cpu-moe -ot per_layer_token_embd=CPU -c 32768 -np 1 -ub 2048 -t 4 -ctk q8_0 -ctv q8_0 -cram 0 -ctxcp 8 --reasoning-budget 256 --reasoning-preserve --reasoning-format deepseek --temp 0.35 --top-k 20 --top-p 0.9 --min-p 0.0 --repeat-penalty 1.0 --load-mode mmap --lazy-mode on -fa on` (`code_max_tokens: 1280`, `lora_enabled: true`, `request_timeout_s: 600.0`).
- **Env vars:** `LEANLLM_GATEWAY_TOKEN` (required on non-loopback), `LEANLLM_HOME` (`~/.leanllm`), `LEANLLM_DISABLE_CSV_LOG=1`, `LEANLLM_RESULTS_CSV`, `LEANLLM_DEFAULT_ENGINE` (`llama_cpp`), `LLAMA_CPP_URL`, `STRATA_URL`, `OLLAMA_CONTEXT_LENGTH`.

---

## Routes, Security & Metrics

All routes enforce `Host`/`Origin` checks (`403`, no wildcard CORS). Non-loopback binds require the gateway token everywhere. Prompts are redacted by default; unauthenticated `/health` and `/props` never send or leak the engine key.

| Routes | Loopback Auth | Behavior |
|---|---|---|
| `GET /`, `/app.js`, `/styles.css`, `/assets/fonts/*.woff2`, `/health`, `/props`, `/api/adapter`, `/api/metrics/live` | Open | Bundled UI; `/health` returns `503` (`engine_alive: false`) on engine death |
| `GET /api/kpis`, `/api/runs*`, `/api/recent_runs`, `/api/compare`, `/api/hardware*`, `/api/engine/metrics`, `/api/offload`, `/api/engine_config`, `/api/active_engine`, `/api/sync_rate`, `/api/events` | Open | Read-only telemetry & redacted SSE (`N/A` + reason when missing) |
| `POST /api/runs/{start,id/finish,id/grade}`, `/api/engine_config`, `/api/active_engine`, `/api/sync_rate` | **Token (`401`)** | State-changing routes |
| `WS /ws/telemetry` | Read open / **Token to mutate** | `auth` frame required for `set_hz`, `set_engine`, `set_slo`, `set_rate` |
| `GET /v1/models`, `POST /v1/chat/completions` | **Token (`401`)** | Status/`Retry-After` passthrough, SSE TTFT/ITL/tool assembly, context guard (`400`), `502` JSON |
| `GET/POST /api/{tags,ps,chat,generate}` | Loopback IP only (`403` remote; `404` non-Ollama) | Zero credentials added; `/api/chat` & `/api/generate` stream NDJSON by default |

**Metrics truth table:** `llama.cpp` gives `/apply-template`+`/tokenize` counts, `/props` limit, `timings`, and `cache_n`. `Ollama` gives `/api/ps` `context_length` (fallback `/api/show`, never `"default"`), duration rates, and `prompt_eval_cached_count`. `OpenAI`-compatible gives gateway TTFT/ITL and `usage` only if returned (`N/A` otherwise).

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `pipx` not recognized | `python -m pip install --user pipx && python -m pipx ensurepath`, open a new terminal |
| `GPU: N/A (No module named 'pynvml')` | `pipx inject leanllm nvidia-ml-py` (`doctor` also falls back to `nvidia-smi`) |
| `--model <gguf> is required` | Run `leanllm init`, or pass `--local-config` / `--model` |
| `frozen config expects lora_enabled=True` | Pass `--lora <path>`, add `lora_path` to `local.json`, or use `--ignore-frozen` |
| `400 context_limit_exceeded` | Shorten input, raise `-c` / `OLLAMA_CONTEXT_LENGTH`, or add `--allow-compaction` |
| `401` / `Port in use` / `key must be outside repo` | Pass printed token / pick `--port` & `--engine-port` / move key file outside repo |

---

## Live Ollama Benchmark (`qwen2.5:1.5b` @ 32K, 100% GPU)

Tested on RTX 3050 6 GB (`OLLAMA_CONTEXT_LENGTH=32768`, Ollama `0.40.2`, `Q4_K_M`, `size_vram: 2,115,732,766` B / 100% GPU, `config_hash: 0b86a86045b10e2d`).

![LeanLLM dashboard showing the 60-turn qwen2.5:1.5b Ollama run at 32K context](docs/assets/qwen25-1.5b-hero.png)

| Run | Summary |
|---|---|
| **10 diverse prompts** (`20261227T012708Z`) | `10/10` HTTP `200`, TTFT P50 `69.0 ms` / P95 `340.8 ms`, ITL P50 `9.48 ms` / P95 `10.59 ms`, tool `1/1` (`100%`), graded `2/3` (`66.7%`), native `/api/chat` & `/api/generate` default NDJSON `done: true` |
| **60-turn session** (`20261227T012715Z`) | `60/60` HTTP `200`, `0` errors, `0` trunc, `908 → 24,594` prompt tok (**`97.39%`** prefix cache hit), TTFT P50 `320.44 ms` / P95 `480.45 ms`, ITL P50 `12.70 ms`, non-tool decode `81.13 tok/s`, tools **`6/6 (100%)`**, code **`3/4`**, VRAM `3,399 MiB` max, commit min `6.53 GiB`, GPU energy `2,203.15 J` (`n=10`, `43.03 s`) |

*(Full 10-prompt/18-KPI table & caveats in commit `98fa3df`; [full-height screenshot](docs/assets/qwen25-1.5b-full.png). Note: `v0.1.2` candidates — add `qwen2.5:1.5b` roofline profile, map Ollama OpenAI `cached_tokens` → `cache_n`, and add live Ollama `/metrics` online label.)*

---

## Verified Status & Limits (`v0.1.0` / `v0.1.1`)

Tested on **Windows**, RTX 3050 6 GB (driver `621.40`), Ryzen 5 7235HS, 24 GB RAM, `llama.cpp b13604` (`eab7ba7ff`), `Ollama 0.40.2` (`smollm2:135m`), Python `3.14.6` (CI: Ubuntu & Windows × Python `3.11`/`3.12`).

- **G1–G8 all `PASS`** (with negative controls): **164/164** tests (`v0.1.1` CI [`52029288997`](https://github.com/sumitsaini03/LeanLLM/actions/runs/52029288997) green), G2 live `llama.cpp` + `Ollama` + fake OpenAI, G3 fake P95 `5.60 ms` / live parity `4.87%`, G4 33/33 route matrix & `0` secrets, G5 60t (`27,449` tok, P95 `6.91 s`, `6/6` tools, `3/4` code = direct), G6 `56K`→`400` / compaction→`200` (`PIN_G6=OMEGA-900`), G7 2h soak (`7,371 s`, `31` cycles, `530` turns, `-0.61%` drift, `3.41 GB` commit min, `7/7` sensors), G8 fresh `pipx` install (`v0.1.0-rc2`, 14/14).
- **`UNTESTED`:** live remote vLLM/Kaggle endpoint (local stub only); T5 `-cms 2048` (not triggered: `0` cache drops).
- **Known limits:** 2h soak peak VRAM hit `5,757.2 MiB` (0 OOM, under 6,144 MiB cap, above 5,600 MiB tuning margin); auth-protected `llama.cpp /health` shows `context_limit: null` until turn 1; 6 pre-fix personal-path hits remain in historic commits `63618fc`/`84ee873` (removed from `HEAD`).

## Development & License

```bash
pytest server/tests/ scripts/tests/ leanllm/tests/ -v
```

Full audit trail: [docs/swarm/final_report.md](docs/swarm/final_report.md). Licensed under [Apache-2.0](LICENSE).
