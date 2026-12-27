# LeanLLM

One local gateway, CLI, and truthful telemetry dashboard for running local LLMs on constrained GPUs (`llama.cpp`, `Ollama`, and OpenAI-compatible endpoints) — installable in one command, zero external CDNs, works from any directory.

![LeanLLM live dashboard showing real-time KPIs, WebSocket telemetry, and VRAM budget](docs/assets/dashboard-hero.png)

*Live screenshot captured at `http://127.0.0.1:8787/` on Windows (RTX 3050 6 GB Laptop GPU, `WS · 9.9 Hz`, NVML active). Unmeasured KPIs honestly show `N/A` with their exact reason rather than guessing `0`.*

### Visual Tour

| VRAM Budget & Configuration | Engine Comparison & Launch Command |
| :---: | :---: |
| ![VRAM Budget and Configuration panel](docs/assets/dashboard-vram-config.png) | ![Engine Comparison and Launch Command panel](docs/assets/dashboard-engine-launch.png) |

| Benchmark Runs & Hardware & Kernel |
| :---: |
| ![Benchmark Runs and Hardware & Kernel live telemetry panel](docs/assets/dashboard-hardware-kernel.png) |

---

## Install in 1 Command (Zero Admin / Zero Sudo)

**Requirements:** Python **3.10+** and Git.

### Windows (PowerShell 5.1+)

```powershell
irm https://raw.githubusercontent.com/sumitsaini03/LeanLLM/master/install.ps1 | iex
```

### Linux / macOS

```bash
curl -fsSL https://raw.githubusercontent.com/sumitsaini03/LeanLLM/master/install.sh | bash
```

What the installer does automatically:
1. Finds Python 3.10+.
2. Installs `pipx` into your user profile if it is missing.
3. Installs `leanllm[gpu]` automatically if `nvidia-smi` is detected (pass `-NoGpu` / `--no-gpu` to skip).
4. Runs `pipx ensurepath` so `leanllm` works in every **new** terminal window.

### Manual Install (`pipx`)

```powershell
# Step 1 (only if pipx is not on PATH yet):
python -m pip install --user pipx
python -m pipx ensurepath
# Open a NEW terminal, then:

# Step 2 (recommended for NVIDIA GPUs — includes nvidia-ml-py):
pipx install "leanllm[gpu] @ git+https://github.com/sumitsaini03/LeanLLM.git@v0.1.1"

# Or CPU / AMD / Mac (without nvidia-ml-py):
pipx install git+https://github.com/sumitsaini03/LeanLLM.git@v0.1.1
```

### Developer Install (Editable)

```bash
git clone https://github.com/sumitsaini03/LeanLLM.git
cd LeanLLM
python -m pip install -e ".[dev,gpu]"
```

*(Already installed plain `leanllm` and want NVML GPU telemetry? Run `pipx inject leanllm nvidia-ml-py`. Note: `leanllm doctor` also falls back to `nvidia-smi` automatically on `v0.1.1+`.)*

---

## First Run — Pick Your Journey

First, verify your machine (open a **new** terminal after installing):

```bash
leanllm doctor
```

Then pick the setup that matches your engine:

### Option A — Attach to Ollama (fastest start)

```bash
# Optional: raise Ollama's default 4K context window first
# Windows PowerShell: $env:OLLAMA_CONTEXT_LENGTH="32768"; ollama serve
# Linux/macOS:        OLLAMA_CONTEXT_LENGTH=32768 ollama serve

leanllm attach --backend ollama --url http://127.0.0.1:11434
```

Supports both OpenAI clients (`/v1/chat/completions`) and native Ollama clients (`/api/chat`, `/api/generate` streaming NDJSON by default, `/api/tags`, `/api/ps`).

### Option B — Attach to an existing `llama.cpp` server

```bash
leanllm attach --backend llamacpp --url http://127.0.0.1:8080 --api-key-file /path/outside/repo/engine.key
```

*(Omit `--api-key-file` if your `llama-server` runs without `--api-key-file`.)*

### Option C — Attach to vLLM, Kaggle, or any OpenAI-compatible server

Trailing `/v1` is handled automatically (both forms work):

```bash
leanllm attach --backend openai --url https://your-endpoint.example/v1 --api-key-file /path/outside/repo/api.key
# or without /v1:
leanllm attach --backend openai --url https://your-endpoint.example --api-key-file /path/outside/repo/api.key
```

### Option D — Managed mode (LeanLLM starts & supervises `llama-server`)

Run `leanllm init` **once** to save your local paths to `~/.leanllm/local.json` (never committed to git):

```bash
leanllm init
# Prompts for: llama-server path, GGUF model path, optional LoRA GGUF, optional API key file (outside repo)
```

Or non-interactively:

```bash
leanllm init --non-interactive \
  --engine-exe /path/to/llama-server \
  --model /path/to/model.gguf \
  --lora /path/to/lora.gguf \
  --api-key-file /path/outside/repo/engine.key
```

Then start everything from **any directory** with one command:

```bash
leanllm run
```

LeanLLM automatically checks ports, loads `configs/frozen_v010.json` (when present), starts and waits for `llama-server /health`, generates a user-only gateway token in `~/.leanllm/gateway.token` on first run, prints the base URL and token once, and cleans up only the processes it started on exit.

### Open the Dashboard & Call the API

- **Dashboard:** open **`http://127.0.0.1:8787/`** in your browser.
  - Read-only telemetry works immediately on loopback with no token.
  - Click **Token** in the top bar and paste the printed gateway token to use state-changing controls (e.g., changing telemetry sync Hz).
- **OpenAI Python client (streaming):**

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8787/v1",
    api_key="<paste the printed gateway token>",
)
stream = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta
    if delta.content:
        print(delta.content, end="", flush=True)
```

---

## Troubleshooting (Common First-Run Fixes)

| Message / Symptom | Cause | Fix |
|---|---|---|
| `pipx : The term 'pipx' is not recognized` | `pipx` is not on your shell `PATH` yet | Run `python -m pip install --user pipx`, then `python -m pipx ensurepath`, and open a **new** terminal |
| `GPU: N/A (No module named 'pynvml')` | Installed without the `[gpu]` extra | Run `pipx inject leanllm nvidia-ml-py` (or install `leanllm[gpu] @ ...`). On `v0.1.1+`, `doctor` also falls back to `nvidia-smi` |
| `Error: --model <gguf> is required` | No `local.json` found | Run `leanllm init` once, or pass `--local-config <path>`, or pass `--model <path>` |
| `frozen config expects backend_flags.lora_enabled=True, but local config resolved lora_enabled=False` | Bundled `frozen_v010.json` was tuned with a Repair LoRA | Pass `--lora <lora.gguf>`, set `lora_path` in `local.json`, or run `leanllm run --ignore-frozen` |
| `Port 8080/8787 already in use` | Another server is listening | Stop the other server or pass `--engine-port 8081 --port 8788` |
| `401 Unauthorized` on `/v1/*` or `POST /api/*` | Missing/wrong gateway token | Use the token printed on startup (saved at `~/.leanllm/gateway.token`), or pass `LEANLLM_GATEWAY_TOKEN` / `--gateway-token` |
| `400 context_limit_exceeded` | Real `messages` + `tools` + `max_tokens` exceed backend context window | Shorten the prompt, raise `-c` / `OLLAMA_CONTEXT_LENGTH`, or opt into `--allow-compaction` |
| Ollama reports `context_length: 4096` | Ollama defaults to 4K context | Set `OLLAMA_CONTEXT_LENGTH=32768` before starting Ollama (or `PARAMETER num_ctx 32768` in a Modelfile) |
| `503` with `engine_alive: false` on `/health` | Supervised `llama-server` exited | Inspect engine stderr/VRAM; restart `leanllm run` |
| `Engine API key file must reside OUTSIDE the repository` | Key file path is inside the LeanLLM repo | Move the key file outside the repo (e.g. `~/.leanllm/engine.key`) |
| `Refusing non-loopback bind without a gateway token` | Binding to `0.0.0.0` / LAN IP with no explicit token | Set `LEANLLM_GATEWAY_TOKEN=<strong-secret>` or pass `--gateway-token <strong-secret>` |

---

## Complete Parameter Reference

Every flag, config key, environment variable, and route below is taken directly from the repository source (`leanllm/cli.py`, `leanllm/config.py`, `leanllm/tokens.py`, `configs/frozen_v010.json`, `server/gateway.py`, `server/dashboard_api.py`).

### 1. Installer Scripts (`install.ps1` / `install.sh`)

| Windows (`install.ps1`) | Linux/macOS (`install.sh`) | Default | Effect |
|---|---|---|---|
| `-Ref <tag>` | `--ref <tag>` | `v0.1.1` | Git tag, branch, or commit SHA to install |
| `-Gpu` | `--gpu` | auto | Force installing `leanllm[gpu]` (`nvidia-ml-py`) |
| `-NoGpu` | `--no-gpu` | auto | Skip `nvidia-ml-py` even if `nvidia-smi` exists |
| `-Local` | `--local` | off | Install from the script's local repo folder instead of GitHub |
| `-Force` | `--force` | off | Pass `--force` to `pipx install` |
| `-DryRun` | `--dry-run` | off | Print install commands without making changes |

### 2. `leanllm run` (Managed Mode)

| Flag | Type | Default | Effect |
|---|---|---|---|
| `--model` | `str` | from `local.json` | Path to GGUF model file (required if absent from `local.json`) |
| `--lora` | `str` | from `local.json` | Optional LoRA GGUF path (explicit override sets `frozen+override` and recomputes `config_hash`) |
| `--frozen-config` | `str` | auto-discovered | Explicit path to `frozen_v010.json` manifest (must exist and pass self-hash check) |
| `--ignore-frozen` | flag | `False` | Ignore `frozen_v010.json` and run `--profile` defaults |
| `--profile` | `str` | `loq-6gb` (when unfrozen) | Hardware profile fallback when no frozen config is active |
| `--engine-exe` | `str` | `local.json` or `llama-server` | Path to `llama-server` executable |
| `--engine-port` | `int` | `8080` | Local TCP port for supervised `llama-server` |
| `--api-key-file` | `str` | from `local.json` | Path to engine API key file (must reside outside the repo) |
| `--gateway-token` | `str` | env / `~/.leanllm/gateway.token` | Caller bearer token (overrides `LEANLLM_GATEWAY_TOKEN` and persisted file without overwriting it) |
| `--host` | `str` | `127.0.0.1` | Gateway bind host (non-loopback requires explicit token) |
| `--port` | `int` | `8787` | Gateway & dashboard TCP port |
| `--local-config` | `str` | auto-discovered | Explicit path to `local.json` (paths only) |
| `--request-timeout` | `float` | `600.0` | Upstream non-stream read timeout in seconds |
| `--startup-timeout` | `float` | `120.0` | Engine `/health` readiness deadline in seconds |
| `--context-limit` | `int` | `None` | Explicit context-guard limit override (tokens) |
| `--allow-compaction` | flag | `False` | Opt in to context compaction (keeps system, pinned, and atomic tool pairs) |
| `--allow-nonstream-retry` | flag | `False` | Allow retry on non-streaming requests |
| `--log-prompt-content` | flag | `False` | Opt in to logging prompt/reply text (redacted by default) |
| `--quiet` | flag | `False` | Suppress printing a reused persisted token on startup |
| `--dry-run` | flag | `False` | Print resolved JSON (`base_url`, `config_hash`, `engine_cmd`, `fingerprint`) and exit without spawning |
| `--ctx-size` | `int` | `None` (uses profile/frozen) | Override `-c` context size |
| `--cache-ram` | `int` | `None` (uses profile/frozen) | Override `-cram` prompt cache RAM limit (MiB) |
| `--ctx-checkpoints` | `int` | `None` (uses profile/frozen) | Override `-ctxcp` context checkpoints |
| `--checkpoint-min-step` | `int` | `None` (uses profile/frozen) | Override `-cms` checkpoint minimum step |
| `--reasoning-budget` | `int` | `None` (uses profile/frozen) | Override `--reasoning-budget` tokens |
| `--reasoning-preserve` / `--no-reasoning-preserve` | flag | `None` (uses profile/frozen) | Override `--reasoning-preserve` / `--no-reasoning-preserve` |
| `--top-k` | `int` | `None` (uses profile/frozen) | Override `--top-k` sampling parameter |
| `--temp` | `float` | `None` (uses profile/frozen) | Override `--temp` sampling parameter |

*Note: setting any tuning override flag marks `config_source: "frozen+override"`, prints a warning, and recomputes `config_hash` from the actual argv + defaults + backend flags.*

### 3. `leanllm attach` (Attach Mode)

| Flag | Type | Default | Effect |
|---|---|---|---|
| `--backend` | `llamacpp\|ollama\|openai` | **required** | Upstream backend adapter type |
| `--url` | `str` | **required** | Upstream base URL (trailing `/` and `/v1` normalized automatically) |
| `--api-key-file` | `str` | from `local.json` | Engine API key file path (outside repo; ignored for `ollama` zero-credential pass-through) |
| `--gateway-token` | `str` | env / `~/.leanllm/gateway.token` | Caller bearer token |
| `--host` | `str` | `127.0.0.1` | Gateway bind host |
| `--port` | `int` | `8787` | Gateway & dashboard TCP port |
| `--local-config` | `str` | auto-discovered | Optional path to `local.json` |
| `--request-timeout` | `float` | `600.0` | Upstream non-stream read timeout (seconds) |
| `--context-limit` | `int` | `None` | Explicit context-guard limit override |
| `--allow-compaction` | flag | `False` | Enable opt-in context compaction |
| `--allow-nonstream-retry` | flag | `False` | Allow retry on non-streaming requests |
| `--log-prompt-content` | flag | `False` | Opt in to logging prompt/reply text |
| `--quiet` | flag | `False` | Suppress printing reused persisted token |
| `--dry-run` | flag | `False` | Print resolved config JSON and exit without binding |

### 4. `leanllm init` (One-Time Local Path Setup)

| Flag | Type | Default | Effect |
|---|---|---|---|
| `--engine-exe` | `str` | prompts / `llama-server` | Path to `llama-server` binary |
| `--model` | `str` | prompts (required) | Path to GGUF model file |
| `--lora` | `str` | prompts (optional) | Path to optional LoRA GGUF file |
| `--api-key-file` | `str` | prompts (optional) | Path to engine API key file (validated outside repo) |
| `--out` | `str` | `~/.leanllm/local.json` | Destination JSON path (honors `LEANLLM_HOME`) |
| `--non-interactive` | flag | `False` | Fail instead of prompting on stdin |
| `--force` | flag | `False` | Overwrite an existing `local.json` |

### 5. `leanllm doctor` (Diagnostics)

| Flag | Type | Default | Effect |
|---|---|---|---|
| `--backend` | `llamacpp\|ollama\|openai` | `llamacpp` | Backend type to probe |
| `--url` | `str` | `http://127.0.0.1:<engine-port>` | Explicit upstream base URL |
| `--gateway-port` | `int` | `8787` | Gateway port to check availability |
| `--engine-port` | `int` | `8080` | Engine port to check availability |
| `--api-key-file` | `str` | from `local.json` | Key file attached **only** on `llama.cpp` `GET /props` probe |
| `--local-config` | `str` | auto-discovered | Optional path to `local.json` |
| `--json` | flag | `False` | Emit machine-readable JSON |
| `--strict` | flag | `False` | Exit nonzero when `ok` is `false` (engine unreachable) |

### 6. `local.json` (Machine-Local Paths Only)

Search order (when `--local-config` is omitted):
1. `<cwd>/configs/local.json`
2. `$LEANLLM_HOME/local.json` (defaults to `~/.leanllm/local.json`)
3. `<package-repo-root>/configs/local.json`

Allowed keys (any tuning/sampling key placed here is **ignored with a warning**):

| Key | Type | Required | Purpose |
|---|---|---|---|
| `engine_exe` | `str` | optional (default `llama-server`) | Path to `llama-server` executable |
| `model_path` | `str` | yes (for `run`) | Path to GGUF model file |
| `lora_path` | `str` | optional | Path to LoRA GGUF file |
| `api_key_file` | `str` | optional | Path to engine API key file (strictly outside repo) |

### 7. Frozen Profile (`configs/frozen_v010.json`, `config_hash: 41b7651d5e712be3`)

Canonical `config_hash` is the first 16 lowercase hex chars of SHA-256 over the sorted canonical JSON of normalized `llama-server` args (excluding `-m`, `--lora` path, `--api-key-file`, `--host`, `--port`), `request_defaults`, and `backend_flags`.

| Section | Parameter | Frozen Value | `llama-server` Flag |
|---|---|---|---|
| `profile` | `fit` | `"off"` | `--fit off` |
| `profile` | `ngl` | `99` | `-ngl 99` |
| `profile` | `cpu_moe` | `true` | `--cpu-moe` |
| `profile` | `n_cpu_moe` | `null` | `--n-cpu-moe <N>` (if set) |
| `profile` | `tensor_override` | `"per_layer_token_embd=CPU"` | `-ot per_layer_token_embd=CPU` |
| `profile` | `ctx_size` | `32768` | `-c 32768` |
| `profile` | `parallel` | `1` | `-np 1` |
| `profile` | `ubatch_size` | `2048` | `-ub 2048` |
| `profile` | `threads` | `4` | `-t 4` |
| `profile` | `cache_type_k` / `cache_type_v` | `"q8_0"` / `"q8_0"` | `-ctk q8_0 -ctv q8_0` |
| `profile` | `cache_ram` | `0` | `-cram 0` (T1 winner) |
| `profile` | `ctx_checkpoints` | `8` | `-ctxcp 8` |
| `profile` | `checkpoint_min_step` | `null` | `-cms <N>` (if set; T5 not triggered) |
| `profile` | `reasoning_budget` | `256` | `--reasoning-budget 256` (T3 winner) |
| `profile` | `reasoning_budget_message` | `"Budget reached, answering now."` | `--reasoning-budget-message ...` |
| `profile` | `reasoning_preserve` | `true` | `--reasoning-preserve` (T2 winner) |
| `profile` | `reasoning_format` | `"deepseek"` | `--reasoning-format deepseek` |
| `profile` | `temp` / `top_k` / `top_p` / `min_p` / `repeat_penalty` | `0.35` / `20` / `0.9` / `0.0` / `1.0` | `--temp --top-k --top-p --min-p --repeat-penalty` (`top_k=20` T4 winner) |
| `profile` | `load_mode` / `lazy_mode` / `flash_attn` | `"mmap"` / `"on"` / `"on"` | `--load-mode mmap --lazy-mode on -fa on` |
| `request_defaults` | `code_max_tokens` | `1280` | `reasoning_budget + 1024` |
| `backend_flags` | `allow_compaction` | `false` | Gateway opt-in compaction |
| `backend_flags` | `allow_nonstream_retry` | `false` | Gateway non-stream retry |
| `backend_flags` | `context_limit_override` | `null` | Manual context limit override |
| `backend_flags` | `lora_enabled` | `true` | Derived from whether `--lora` is active |
| `backend_flags` | `request_timeout_s` | `600.0` | Upstream read timeout (seconds) |

### 8. Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `LEANLLM_GATEWAY_TOKEN` | unset (uses `~/.leanllm/gateway.token` on loopback) | Caller bearer token (required explicitly for non-loopback binds) |
| `LEANLLM_HOME` | `~/.leanllm` | State directory for `gateway.token`, `local.json`, and `pids/` |
| `LEANLLM_DISABLE_CSV_LOG` | unset | Set to `1` to disable writing `turns_v2.jsonl` / `results.csv` |
| `LEANLLM_RESULTS_CSV` | `benchmarks/results.csv` | Custom path for benchmark CSV log |
| `LEANLLM_DEFAULT_ENGINE` | `llama_cpp` | Initial active engine label in dashboard store |
| `LLAMA_CPP_URL` | `http://127.0.0.1:8080` | Default `llama.cpp` URL in dashboard metadata |
| `STRATA_URL` | `http://127.0.0.1:8095` | Default secondary engine URL in dashboard metadata |
| `OLLAMA_CONTEXT_LENGTH` | Ollama default (often `4096`) | Set on `ollama serve` (e.g. `32768`) to raise Ollama's context window |

### 9. Gateway HTTP & WebSocket Routes (Auth Matrix)

All routes validate `Host` and `Origin` headers (`403` on mismatch; no wildcard `*` CORS). On a **non-loopback bind**, every route (including static assets, `/health`, GETs, and WS) requires the gateway token (`401`).

| Method | Route | Loopback Auth | Notes |
|---|---|---|---|
| `GET` | `/`, `/app.js`, `/styles.css`, `/assets/fonts/*.woff2` | Open | Self-hosted dashboard bundled in wheel (0 external CDNs) |
| `GET` | `/health` | Open | Reports `ok`, `engine_alive`, `engine_exit_code`, `config_hash`, `context_limit`; **never sends or leaks engine key**; `503` on engine death |
| `GET` | `/props`, `/api/adapter`, `/api/metrics/live` | Open | Safe read-only metadata and live turn counters |
| `GET` | `/api/kpis`, `/api/runs`, `/api/runs/{id}`, `/api/recent_runs`, `/api/compare`, `/api/hardware`, `/api/hardware/history`, `/api/engine/metrics`, `/api/offload`, `/api/engine_config`, `/api/active_engine`, `/api/sync_rate`, `/api/events` | Open | Read-only dashboard APIs & redacted SSE (`GET /api/kpis` is pure/non-mutating; secrets & prompts redacted) |
| `POST` | `/api/runs/start`, `/api/runs/{id}/finish`, `/api/runs/{id}/grade`, `/api/engine_config`, `/api/active_engine`, `/api/sync_rate` | **Token (`401`)** | Every state-changing route requires `Authorization: Bearer <token>` or `X-Api-Key` |
| `WS` | `/ws/telemetry` | Open read-only / **Token for mutating cmds** | `init`, live updates, and `ping` open on loopback; `set_hz`, `set_engine`, `set_slo`, `set_rate` require `{"cmd":"auth","token":"..."}` |
| `GET` / `POST` | `/v1/models`, `/v1/chat/completions` | **Token (`401`)** | Open-before-200 status/`Retry-After` passthrough, SSE TTFT/ITL/tool assembly, context guard (`400`), `502` JSON when down |
| `GET` / `POST` | `/api/tags`, `/api/ps`, `/api/chat`, `/api/generate` | Ollama-only (`404` otherwise), **loopback IP only (`403` remote)** | Zero credentials added; `/api/chat` and `/api/generate` stream NDJSON by default |

---

## Truthful Metrics by Backend

| Metric | `llama.cpp` | `Ollama` | OpenAI-compatible |
|---|---|---|---|
| TTFT, ITL, total time (at gateway) | yes (first content/reasoning/tool delta) | yes | yes |
| Token counts | `/apply-template` + `/tokenize` (real `messages`+`tools`) | `usage` / duration counts | only if `usage` returned (estimated otherwise) |
| Context limit discovery | `/props` (`default_generation_settings.n_ctx`) | `/api/ps` `context_length` (fallback `/api/show` with actual model name) | `N/A` / `unknown` unless overridden |
| Prefill & decode speed | `timings` | duration fields on `/api/*` | `N/A` |
| Cached prompt tokens | `cache_n` | `prompt_eval_cached_count` (`/api/*`) | only if reported |
| GPU, RAM, commit headroom | local engine only | local engine only | local engine only |

---

## Verified Release Status (`v0.1.0`) & Known Limits

Proven on **Windows**, RTX 3050 6 GB (driver `621.40`), Ryzen 5 7235HS, 24 GB RAM, `llama.cpp b13604` (`eab7ba7ff`), `Ollama 0.40.2` (`smollm2:135m`), Python `3.14.6` (CI: Ubuntu & Windows × Python `3.11` and `3.12`).

| Gate | Status | Verified Result & Negative Control |
|---|---|---|
| **G1 Tests** | **PASS** | 159/159 local & no-`local.json` CI sim; wheel 41 entries incl. web assets + `frozen_v010.json`; GitHub Actions [`51968594240`](https://github.com/sumitsaini03/LeanLLM/actions/runs/51968594240) **4/4 green**; D16 revert neg ctrl `FAIL` |
| **G2 Backends** | **PASS** *(live remote `UNTESTED`)* | Live `llama.cpp b13604`, live `Ollama 0.40.2`, fake OpenAI (`/v1` & root + `429 Retry-After: 11`); dropped-tool neg ctrl `FAIL` |
| **G3 Overhead** | **PASS** | Fake TTFT P95 `5.604 ms` (`+50 ms` neg ctrl `69.565 ms` `FAIL`); live decode parity `18.52` vs `17.66 t/s` (`4.87%` ≤ 5%) |
| **G4 Security** | **PASS** | 33/33 route 401/403 matrix; `0` real secrets & `0` non-noreply emails in full history; fake-key neg ctrl `FAIL` |
| **G5 Long session** | **PASS** | 60 turns, 0 errors, `27,449` final prompt tokens, `5,554` output tokens, TTFT P50 `2.93 s` / P95 `6.91 s`, `0%` trunc, tools `6/6 (100%)`, coding `3/4` vs `3/4` direct; 59-turn neg ctrl `INCOMPLETE` |
| **G6 Overflow** | **PASS** | Real `56,134+256` token prompt rejected `400 context_limit_exceeded` (`reached_engine: false`); opt-in compaction `200` (`31,669` tokens, `PIN_G6=OMEGA-900` preserved); guard-off neg ctrl `FAIL` |
| **G7 Soak** | **PASS** | 10-min pilot (`764.5 s`, drift `+8.03%`); kill-engine neg ctrl (`503 engine_alive: false` → `FAIL`); 2-hour soak (`7,371.0 s`, `31` cycles, `530` turns, decode drift `-0.61%`, commit min `3.41 GB`, `7/7` pilot sensors, `0` crashes/leftovers) |
| **G8 Install** | **PASS** | Fresh isolated `pipx` install of `v0.1.0-rc2` outside repo (14/14 checks, printed token once, `"RC2 is live."`, 7/7 assets `200`, 0 CDN); `63618fc` neg ctrl `FAIL` |

**Known limits / `UNTESTED`:**
- **Live remote vLLM / Kaggle OpenAI-compatible provider:** `UNTESTED` (verified against local stubs only; no remote endpoint supplied).
- **T5 (`-cms 2048`):** `UNTESTED` (not triggered — `0` `cache_n` drops, max continuing `prompt_n = 2,471` across 24 tuning runs).
- **2-hour soak peak VRAM:** reached **`5,757.2 MiB`** (0 OOM/crashes, under 6,144 MiB hardware cap, above T2's 5,600 MiB tuning target margin).
- **Pre-turn `/health` on auth-protected `llama.cpp`:** reports `context_limit: null` until the first authenticated turn populates the cache (unauthenticated `/health` intentionally never sends the engine key outbound).
- **Attach-mode `engine offline` label on Ollama:** `GET /api/kpis` displays `engine offline` (and `N/A` for queue/KV/preemption) when attached to Ollama because Ollama exposes no Prometheus `/metrics` endpoint; `GET /health` still reports `ok: true` and `context_limit: 8192 (ollama_api_ps)`.
- **Historic git paths:** 6 pre-fix personal-path references in commits `63618fc` and `84ee873` were removed from `HEAD`; history was left intact.

---

## Live Ollama Multi-Prompt Test Run (`smollm2:135m`)

Tested live on the laptop RTX 3050 6 GB via `leanllm attach --backend ollama --url http://127.0.0.1:11434 --port 8788` (side-by-side while `llama-server` remained running on `:8080` / `:8787`).

- **Model:** `smollm2:135m` (`134.52M` params, `F16`, GGUF, `size_vram`: `500,590,181` bytes / ~`477 MiB`)
- **Ollama:** `0.40.2`, runner `llamacpp`, `/api/ps` `context_length: 8192` (`ollama_api_ps`), gateway `config_hash: 0b86a86045b10e2d`
- **Dashboard run ID:** `20261227T011328Z-ollama-smollm2-135m-demo` (`6` measured turns, `TTFT P50 61.8 ms / P95 71.7 ms`, `ITL P50 3.17 ms / P99 8.19 ms`, weighted decode **`298.4 tok/s`**, `CPU pkg 13.22 W` via `pdh_rapl_pkg`, `finish_reason: {"stop": 5, "length": 1}`)

![LeanLLM live dashboard showing the 6-prompt Ollama smollm2:135m test run](docs/assets/ollama-smollm2-135m-live.png)

| ID | Task | Route (Mode) | HTTP | Client TTFT | Mean ITL | Total | In / Out tok | Decode tok/s | Finish | Model Output / Grade |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| **P1** | Factual Q&A | `/v1/chat/completions` (SSE) | `200` | `72.06 ms` | `4.33 ms` | `117.69 ms` | `42 / 8` | `175.35` *(est)* | `stop` | `"The capital of Japan is Tokyo."` |
| **P2** | Arithmetic (`17 * 23`) | `/v1/chat/completions` (SSE) | `200` | `68.66 ms` | `3.66 ms` | `381.64 ms` | `48 / 81` | `258.80` *(est)* | `stop` | Answered `450` (incorrect; expected `391` — 135M math limit) |
| **P3** | Code gen (`is_palindrome`) | `/v1/chat/completions` (SSE) | `200` | `75.04 ms` | `3.30 ms` | `720.51 ms` | `63 / 192` | `297.46` *(est)* | `stop` | Valid Python function; **4/4 unit-test assertions passed** |
| **P4** | RAM vs VRAM (3 bullets) | `/v1/chat/completions` (SSE) | `200` | `65.51 ms` | `3.23 ms` | `624.52 ms` | `49 / 170` | `304.11` *(est)* | `stop` | Completed; conflated RAM as part of the GPU (135M accuracy limit) |
| **P5** | 3 local SLM benefits | `/api/chat` *(default NDJSON)* | `200` | `53.58 ms` | `3.21 ms` | `461.60 ms` | `42 / 124` | `313.08` *(Ollama duration)* | `stop` | Listed 3 points (latency, accuracy, efficiency) |
| **P6** | Haiku completion | `/api/generate` *(default NDJSON)* | `200` | `52.69 ms` | `3.23 ms` | `323.04 ms` | `47 / 80` | `310.61` *(Ollama duration)* | `length` | Looped `"a quiet laptop fan"` until `num_predict: 80` |

*Exact **P3** code produced by `smollm2:135m` (passed 4/4 assertions: Panama palindrome, `"race a car"`, `""`, `"No 'x' in Nixon"`):*
```python
def is_palindrome(s: str) -> bool:
    s = ''.join(c for c in s if c.isalnum()).lower()
    return s == s[::-1]
```

*(Client timings include gateway loopback overhead; OpenAI SSE decode tok/s is estimated from `completion_tokens / (total - ttft)`, while Ollama native `/api/*` decode tok/s is computed from Ollama's `eval_duration`.)*

---

## Live Ollama 1.5B Benchmark (`qwen2.5:1.5b` — 10 Prompts + 60-Turn Session)

Tested on the laptop RTX 3050 6 GB with `llama-server` stopped so `qwen2.5:1.5b` ran **100% on GPU** (`OLLAMA_CONTEXT_LENGTH=32768`, `leanllm attach --backend ollama --url http://127.0.0.1:11434 --port 8787`). Every metric below was independently recomputed from raw JSONL/JSON logs.

- **Model:** `qwen2.5:1.5b` (`1,543,714,304` params / 28 blocks, `Q4_K_M`, GGUF/`qwen2`, `986,061,892` B disk, capabilities `["completion", "tools"]`, digest `65ec0654...dc57b`)
- **Ollama & Gateway:** Ollama `0.40.2`, runner `llamacpp`, `/api/ps`: `context_length: 32768`, `size: 2,115,732,766` B / `size_vram: 2,115,732,766` B (**100% GPU offload**), gateway `config_hash: 0b86a86045b10e2d`

![LeanLLM live dashboard showing the 60-turn qwen2.5:1.5b Ollama run at 32K context](docs/assets/qwen25-1.5b-hero.png)

<details>
<summary>View full-height dashboard screenshot (1440×2600)</summary>

![Full-height LeanLLM dashboard for qwen2.5:1.5b 60-turn run](docs/assets/qwen25-1.5b-full.png)

</details>

### Run 1: 10 Diverse Prompts (`20261227T012708Z-ollama-qwen25-1-5b-10p`)

`10/10` HTTP `200` · `678` prompt / `632` output tokens · `stop: 8, tool_calls: 1, length: 1` (`10.0%` truncated) · gateway `task_success: 66.7%` (`2/3` graded), `tool_parsed: 100.0%` (`1/1`) · TTFT P50 `69.0 ms` / P95 `340.8 ms` · ITL P50 `9.48 ms` / P95 `10.59 ms` (`n=587`).

| ID | Task | Route (Mode) | TTFT | Gen / Total | In / Out tok | Decode tok/s | Finish | Result / Grade |
|---|---|---|---:|---:|---:|---:|---|---|
| **P1** | Factual Q&A (sea east of Japan) | `/v1/chat/completions` (SSE) | `80.84 ms` | `205.31 / 286.15 ms` | `20` out | `97.41` | `stop` | Incorrect (said "Pacific Ocean" instead of Sea of Japan) |
| **P2** | Arithmetic (`17 * 23`) | `/v1/chat/completions` (SSE) | `70.75 ms` | `114.99 / 185.74 ms` | `12` out | `104.36` | `stop` | **PASS** (`391`) |
| **P3** | Code gen (`is_palindrome`) | `/v1/chat/completions` (SSE) | `80.15 ms` | `600.46 / 680.61 ms` | `63` out | `104.92` | `stop` | **PASS** (`4/4` Python assertions) |
| **P4** | Structured JSON (Python) | `/v1/chat/completions` (SSE) | `71.67 ms` | `835.92 / 907.59 ms` | `89` out | `106.47` | `stop` | FAIL strict `json.loads` (wrapped in ```` ```json ```` fences; `"year": "1991"`) |
| **P5** | Tool call (`get_weather`) | `/v1/chat/completions` (SSE) | `343.59 ms` | `18.07 / 361.65 ms` | `28` out | `1549.53` *(1-chunk burst)* | `tool_calls` | **PASS** (`{"city":"Tokyo","unit":"celsius"}`) |
| **P6** | Technical (RAM vs VRAM) | `/v1/chat/completions` (SSE) | `75.78 ms` | `1566.43 / 1642.20 ms` | `165` out | `105.34` | `stop` | Completed (`2` bullet lines; asked for `3`) |
| **P7** | Logic (bat & ball) | `/v1/chat/completions` (SSE) | `81.25 ms` | `1819.11 / 1900.37 ms` | `192` out | `105.55` | `length` | **PASS** (`5 cents`, hit `max_tokens: 192`) |
| **P8** | Creative haiku | `/v1/chat/completions` (SSE) | `80.72 ms` | `184.31 / 265.03 ms` | `20` out | `108.51` | `stop` | Completed (`3` lines) |
| **P9** | Native chat | `/api/chat` *(default NDJSON)* | `61.57 ms` | `272.87 / 334.44 ms` | `44 / 28` | `104.49` *(Ollama)* | `stop` | `done: true`, `28` chunks, `cache_n: 24` |
| **P10** | Native generate | `/api/generate` *(default NDJSON)* | `59.75 ms` | `144.51 / 204.26 ms` | `45 / 15` | `106.36` *(Ollama)* | `stop` | `done: true`, `15` chunks, `cache_n: 29` |

*(P9/P10 Ollama `prefill_tps` reported `2,059.83` and `2,207.94 tok/s`, dividing total `prompt_tokens` including `cache_n` by `prompt_eval_duration`.)*

### Run 2: 60-Turn Long-Running Growing Session (`20261227T012715Z-ollama-qwen25-1-5b-60t-long`)

- **Turns / Reliability:** `60/60` HTTP `200`, `0` errors, `0` truncations (`stop: 54, tool_calls: 6`), busy time `39.84 s`, HW sample span `43.03 s` (`n=10`).
- **Context growth & caching:** `908 → 24,594` prompt tokens (sum `877,959`; Ollama OpenAI `cached_tokens` sum `855,011` = **`97.39%` prefix cache hit**).
- **Output:** `1,739` tokens (`1,610` non-tool, `129` tool).
- **Client TTFT (nearest-rank, all 60):** P50 **`320.44 ms`** / P95 **`480.45 ms`** / P99 **`512.21 ms`** (min `119.42`, max `512.21`; chat `n=50` `320.44/498.32`, code `n=4` `186.05/269.99`, tool `n=6` `370.19/473.24`).
- **Client ITL (`n=1,502` non-tool chunks):** P50 **`12.70 ms`** / P95 **`15.17 ms`** / P99 **`16.76 ms`** (mean `12.67`, max `56.53`).
- **Client decode throughput:** all-60 weighted `86.93 tok/s` (median `83.47`, includes 6 single-chunk tool-call bursts `668.78–1,254.57`); **non-tool (`n=54`) weighted `81.10 tok/s` / median `81.13 tok/s` (`66.02–105.10`)**.
- **Tool calls & coding:** **`6/6` (`100.0%`)** structured tool calls parsed with matching arguments (committed as real assistant+tool pairs); **`3/4`** Python coding tasks passed unit tests (`t10_slugify`, `t25_merge_intervals`, `t40_chunk_list` PASS; `t55_top_k_words` FAIL `AssertionError`). Gateway `task_success`: `90.0%` (`9/10` graded turns).

### Hardware Telemetry During 60-Turn Session (`hw_samples_60t.jsonl`, `n=10`, `43.03 s`)

| Sensor | Min | Mean | Max | Notes |
|---|---:|---:|---:|---|
| VRAM used (NVML) | `3,375 MiB` | `3,389.8 MiB` | `3,399 MiB` | `2,745 MiB` free min (of `6,144 MiB`) |
| System RAM used | `10.88 GiB` | `11.17 GiB` | `11.35 GiB` | `12.34 GiB` available min (of `23.69 GiB`) |
| Windows Commit used | `19.51 GiB` | `19.59 GiB` | `19.71 GiB` | **`6.53 GiB` headroom min** (of `26.24 GiB`) |
| GPU / MemCtrl util | `6% / 2%` | `71.6% / 61.2%` | `100% / 94%` | RTX 3050 6 GB Laptop (`driver 621.40`) |
| GPU Temp / Clocks | `54°C / 1755 MHz` | `58.5°C / 1915.9 MHz` | `61°C / 1972 MHz` | Mem clock steady `7,001 MHz` |
| PCIe TX / RX | `2.72 / 5.10 MB/s` | `57.52 / 43.08 MB/s` | `94.17 / 77.29 MB/s` | Gen4 x8 |
| CPU util / Hard page faults | `28.1% / 0/s` | `48.29% / 22.47/s` | `65.6% / 170.4/s` | `page_reads_s` max `13.1/s` |
| GPU Power / Energy | `38.70 W` | `51.51 W` | `60.10 W` | Integrated **`2,203.15 J`** (trapezoid) |
| CPU Package Power / Energy | `12.51 W` | `15.30 W` | `17.06 W` | `pdh_rapl_pkg` · Integrated **`658.03 J`** |

### All 18 Dashboard KPIs (`GET /api/kpis`, Run 2 Default Scope)

| KPI Tile | Value | Tag | Reason / Detail |
|---|---:|---|---|
| Goodput | `N/A` | `na` | No SLO turns with `busy_ms` in scope |
| SLO attainment | `N/A` | `na` | No eligible turns in scope (`slo_fail_missing: 60`) |
| TTFT P50 / P95 / P99 | `505.9 ms` (P99) | `stale` | P50 `313.7` / P95 `475.2` (`n=60`, low-confidence P99) |
| ITL P50 / P95 / P99 | `16.81 ms/tok` (P99) | `stale` | P50 `12.74` / P95 `15.21` (`n=1,502` per-token chunks) |
| Queueing delay | `N/A` | `na` | Engine offline (Ollama exposes no `/metrics`) |
| Effective batch size | `N/A` | `na` | Engine offline (Ollama exposes no `/metrics`) |
| Prefill throughput | `N/A` | `na` | No prefill throughput in scope (OpenAI route omits `prompt_eval_duration`) |
| Decode throughput | `86.4 tok/s` | `stale` | Weighted run (`n=60`, `86.42` in `/api/runs`) |
| KV cache utilization | `N/A` | `na` | Engine offline (Ollama exposes no `/metrics`) |
| Prefix cache hit rate | `N/A` | `na` | No `cache_n` data in scope *(adapter gap — Ollama OpenAI reported `97.39%` `cached_tokens`)* |
| Preemption rate | `N/A` | `na` | Engine offline (`aborted_total: 0`) |
| Speculative accept rate | `N/A` | `na` | No speculative draft tokens |
| Memory BW utilization | `23.1%` | `estimated` | Fallback `qwen4-35b-a3b` roofline preset (`GPU 38.89/168.02 GB/s`) |
| Arithmetic intensity | `3.53 FLOP/B` | `estimated` | Fallback `qwen4-35b-a3b` roofline preset (`2 × 3.8B / 2.15 GB/tok`) |
| PCIe utilization | `N/A` | `na` | Engine offline |
| Quantization acc. loss | `N/A` | `na` | No Q8_0+ baseline (run Kaggle script) |
| Cost / 1M (GPU only) | `N/A` | `na` | No integrated energy samples |
| Tokens / J (GPU only) | `N/A` | `na` | No integrated energy samples |

### Known Dashboard Caveats Observed in This Run (`v0.1.2` Candidates)
1. **Default UI preset:** top selector, `35B MoE` badge, `VRAM Budget` estimator (`4,777/6,144 MiB`), `Low system RAM headroom: 0.3 GiB left` (`23.4/23.7 GiB` est.), `Engine Comparison`, and `Launch Command` default to the `Qwen4-35B-A3B-Uncensored` preset (actual live NVML was `3,390–3,391/6,144 MiB` and `11.1/23.7 GiB` RAM).
2. **Roofline preset fallback:** `mem_bw_util_pct` (`23.1% Est.`) and `arithmetic_intensity` (`3.53 FLOP/B Est.`) fall back to `qwen4-35b-a3b` because `MODEL_ROOFLINE_PROFILES` has no `qwen2.5:1.5b` entry yet.
3. **Cache-hit adapter gap:** Ollama's `/v1/chat/completions` returns `usage.prompt_tokens_details.cached_tokens` (`97.39%` hit rate), not yet mapped to `cache_n` for `prefix_cache_hit_pct`.
4. **Scraper & card labels:** `engine_online: false` / `stale` / `offload.engine: "llama_cpp"` (metrics scraper targets `llama.cpp` `/metrics`); `Benchmark Runs` shows `"No measured benchmark runs yet"` (tracks imported CSV/`llama.cpp`/sample runs; live Ollama run shows in the KPI scope bar). Slight `...` truncation appears on narrow KPI sub-lines at `1440px`.

---

## Development & Tests

```bash
pytest server/tests/ scripts/tests/ leanllm/tests/ -v
```

See [docs/swarm/final_report.md](docs/swarm/final_report.md) for the full release audit trail.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
