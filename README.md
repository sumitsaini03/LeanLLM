# LeanLLM

Local gateway, CLI, and truthful telemetry dashboard for `llama.cpp`, `Ollama`, and OpenAI-compatible servers on constrained GPUs — self-hosted UI, zero external CDNs, works from any folder.

![LeanLLM real-time demo streaming 12 turns on Ollama qwen2.5:1.5b at 32K context with live KPIs](docs/assets/leanllm-demo.gif)

*Real-time capture (unmocked, RTX 3050 6 GB, `qwen2.5:1.5b` @ 32K, 100% GPU): 12/12 turns, `98.3%` prefix cache hit, `103.6 tok/s` decode, `100.0%` SLO, `3/3` graded tasks, `2/2` tool calls, `0` errors · [Watch HD MP4 (1280×720, 3.1 MB)](docs/assets/leanllm-demo.mp4).*

| Live KPI Grid (`22` turns, `97.9%` cache) | Offload & Run Compare (Live) | VRAM Budget & Config (Live NVML) |
| :---: | :---: | :---: |
| ![LeanLLM live KPI grid on qwen2.5:1.5b](docs/assets/v012-qwen25-1.5b-hero.png) | ![Offload and Quality live with Run Compare](docs/assets/v012-qwen25-1.5b-offload-compare.png) | ![VRAM Budget and Configuration](docs/assets/dashboard-vram-config.png) |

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
pipx install "leanllm[gpu] @ git+https://github.com/sumitsaini03/LeanLLM.git@v0.1.2"
pip install -e ".[dev,gpu]"
```

Installer flags: `-Ref`/`--ref <tag>` (`v0.1.2`), `-Gpu`/`--gpu`, `-NoGpu`/`--no-gpu`, `-Local`/`--local`, `-Force`/`--force`, `-DryRun`/`--dry-run`.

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

## Live Ollama Benchmark (`qwen2.5:1.5b` @ 32K, 100% GPU — `v0.1.2`)

Tested on RTX 3050 6 GB (`OLLAMA_CONTEXT_LENGTH=32768`, Ollama `0.40.2`, `Q4_K_M`, `size_vram: 2,115,732,766` B / 100% GPU, `run_id: 20261228T103105Z-v012-v3-ollama-qwen25-15b`).

| KPI / Check | `v0.1.1` | `v0.1.2` Live (`qwen2.5:1.5b`, `22` turns) |
|---|---|---|
| **Scope & online** | `engine_online: false` / `stale` | `model qwen2.5:1.5b · engine online · ctx 32,768` (`0` stale) |
| **Goodput / SLO** | `N/A` / `N/A` | **`55.89 tok/s`** (`Measured`) / **`100.0%`** (`22/22`, `Measured`) |
| **Prefix cache hit** | `N/A` (`cache_n` dropped) | **`97.9%`** (`34,557/35,308 tok`, `prompt_n` `751`, `0` violations) |
| **Prefill / Decode** | `N/A` / `86.4 tok/s` | **`294.7 tok/s`** / **`119.5 tok/s`** (`Measured`) |
| **TTFT / ITL P99** | `505.9 ms` / `16.81 ms` | **`294.1 ms`** / **`18.27 ms/tok`** (`Measured`) |
| **Cost / Tokens per J** | `N/A` / `N/A` | **`$0.0153/1M`** / **`1.8189 tok/J`** (`165.48 J` GPU, `50.08 J` CPU) |
| **PCIe / Roofline** | `N/A` / wrong `qwen4` fallback | **`0.03–0.06%` (`Live`)** / **`70.4%`**, **`3.11 FLOP/B`** (`qwen2.5:1.5b`) |
| **Quality / `PERF-1`** | `3/4` code, `6/6` tool (`60t`) | **`4/4` (`100%`)** task, **`2/2` (`100%`)** tool, `0` trunc, `O(1)` `.turns.jsonl` |

*(6 `llama.cpp`/drafter/baseline-only tiles stay truthfully `N/A`: queue delay, batch size, KV util, preemption, spec accept, quant acc. loss. Previous 60-turn `qwen2.5:1.5b` run: `98fa3df`, [full screenshot](docs/assets/qwen25-1.5b-full.png).)*

---

## Verified Status & Limits (`v0.1.0` – `v0.1.2`)

Tested on **Windows**, RTX 3050 6 GB (driver `621.40`), Ryzen 5 7235HS, 24 GB RAM, `llama.cpp b13604` (`eab7ba7ff`), `Ollama 0.40.2` (`qwen2.5:1.5b`, `smollm2:135m`), Python `3.14.6` (CI: Ubuntu & Windows × Python `3.11`/`3.12`).

- **G1–G8 all `PASS`** (with negative controls): **174/174** tests (`v0.1.2` `master` CI [`52284028070`](https://github.com/sumitsaini03/LeanLLM/actions/runs/52284028070) green), G2 live `llama.cpp` + `Ollama` + fake OpenAI, G3 fake P95 `5.60 ms` / live parity `4.87%`, G4 33/33 route matrix & `0` secrets, G5 60t (`27,449` tok, P95 `6.91 s`, `6/6` tools, `3/4` code = direct), G6 `56K`→`400` / compaction→`200` (`PIN_G6=OMEGA-900`), G7 2h soak (`7,371 s`, `31` cycles, `530` turns, `-0.61%` drift, `3.41 GB` commit min, `7/7` sensors), G8 fresh `pipx` install (`v0.1.0-rc2`, 14/14).
- **`UNTESTED`:** live remote vLLM/Kaggle endpoint (local stub only); T5 `-cms 2048` (not triggered: `0` cache drops).
- **Known limits:** 2h soak peak VRAM hit `5,757.2 MiB` (0 OOM, under 6,144 MiB cap, above 5,600 MiB tuning margin); auth-protected `llama.cpp /health` shows `context_limit: null` until turn 1; 6 pre-fix personal-path hits remain in historic commits `63618fc`/`84ee873` (removed from `HEAD`).

## Development & License

```bash
pytest server/tests/ scripts/tests/ leanllm/tests/ -v
```

Full audit trail: [docs/swarm/final_report.md](docs/swarm/final_report.md). Licensed under [Apache-2.0](LICENSE).
