# Runtime, Packaging, Config & Harness Contracts (W1)

- **Owner:** `@runtime` (`leanllm/*`, `pyproject.toml`, `.github/workflows/ci.yml`; harness alignment notes for `@harness` on `scripts/*`)
- **Base commit inspected:** `63618fc` (branch `swarm/runtime`)
- **Scope:** W1 contracts only (no source edits). Defines interfaces for D2, D3, D8, D12, D14, D17 (plus CLI/runtime touchpoints for D7, D10, D11, D16).
- **Related contract:** `docs/swarm/CONTRACTS_GATEWAY.md` (`@gateway`). Shared keys use identical names (`LEANLLM_GATEWAY_TOKEN`, `config_hash`, `backend_type`, `context_limit`, `context_limit_source`, `engine_alive`, `count_method`, status enum, `"N/A"` + `reason`).

---

## 1. Access & Gateway Token Contract (D3, D17)

### 1.1 Two distinct credentials
| Credential | Purpose | Env var | Storage | Exposure rule |
|---|---|---|---|---|
| **Gateway token** | Authenticates callers to LeanLLM gateway (`:8787`) | `LEANLLM_GATEWAY_TOKEN` | `~/.leanllm/gateway.token` (or `$LEANLLM_HOME/gateway.token`) | Printed once with base URL in `run`/`attach` startup banner; never logged per-request, never returned by `/health` or `/api/*`, never printed in `--dry-run` |
| **Engine API key** | Authenticates gateway to upstream engine (`llama-server` / remote OpenAI) | None (file-only via `--api-key-file` or `local.json:api_key_file`) | Strictly **outside** repo root (enforced by `server.security.load_engine_key_file`) | **Never** printed, **never** echoed in `/health`, `/api/*`, logs, exception strings, or `--dry-run` |

`LEANLLM_API_KEY` must NOT be accepted or copied as a gateway caller token alias (`scripts/run_soak_2h.py` and `scripts/bench_runner.py` align to `LEANLLM_GATEWAY_TOKEN` in W2).

### 1.2 State directory & file permissions
- Default state directory: `Path(os.environ["LEANLLM_HOME"]).expanduser()` if `LEANLLM_HOME` is set and non-empty, else `Path.home() / ".leanllm"`.
- Token file path: `<state_dir>/gateway.token` (UTF-8, single stripped token line + `\n`).
- Generation: CSPRNG `secrets.token_urlsafe(32)` (256 bits of entropy).
- Atomic write: write to temp file in `<state_dir>`, apply current-user-only permissions, then `os.replace()` onto `gateway.token`.
- **POSIX permissions:**
  - `<state_dir>`: mode `0o700`.
  - `gateway.token`: created with `os.open(..., os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)`; verify `(stat.st_mode & 0o077) == 0`.
  - On load of an existing file: if group/other bits are set (`mode & 0o077 != 0`), fail nonzero with remediation (`chmod 600 <path>`) rather than silently trusting a world-readable token.
- **Windows permissions:**
  - Resolve the current user SID via `whoami /user /fo csv /nh` (immune to spaces and localized account names).
  - Apply `icacls <path> /inheritance:r /grant:r "*<SID>:(F)"` on both `<state_dir>` (with `(OI)(CI)(F)`) and `gateway.token` (`(F)`).
  - Verify `icacls` exits `0` and no ACE grants access to `BUILTIN\Users`, `Everyone`, or `Authenticated Users`; fail nonzero if ACL hardening fails.

### 1.3 Precedence & non-loopback rule
`resolve_gateway_token(cli_token, *, bind_host, state_dir=None)` evaluates in strict order:
1. **Non-loopback bind check FIRST (before reading or creating persisted token):**
   - If `not is_loopback_host(bind_host)`: require an **explicit** non-empty token from `--gateway-token` or `LEANLLM_GATEWAY_TOKEN`. Otherwise raise `ValueError("Refusing non-loopback bind ...")` and exit nonzero (do NOT auto-generate and do NOT silently reuse `~/.leanllm/gateway.token`).
2. `--gateway-token <tok>` CLI flag → `token_source = "cli"` (ephemeral; does NOT overwrite `gateway.token`).
3. `LEANLLM_GATEWAY_TOKEN` env var → `token_source = "env"` (ephemeral; does NOT overwrite `gateway.token`).
4. Existing non-empty `<state_dir>/gateway.token` (after permission check) → `token_source = "persisted"` (reused across runs).
5. First-run CSPRNG generation → persist with user-only permissions → `token_source = "generated"`.
   - If `<state_dir>` cannot be created, hardened, or written: **fail nonzero with clear error**. Never invent an unprinted/unpersisted in-memory token.

### 1.4 Startup banner contract (`leanllm run` and `leanllm attach`)
- Non-dry-run startup prints **exactly once** (flushed before blocking in `uvicorn.run`):
  - `Base URL: http://<display_host>:<port>`
  - `Gateway token (<source>): <token>` (printed once on startup when `token_source == "generated"`, and when `token_source == "persisted"` unless `--quiet` is passed; for `cli`/`env`, print `Gateway token (<source>): provided via <source>` without echoing secrets into logs).
  - `Token file: <state_dir>/gateway.token` (when persisted/generated).
- `--dry-run` JSON reports `base_url`, `token_source`, `token_file` (when applicable), `token_configured: true`, `token_created: <bool>`, `engine_key_loaded: <bool>` — **never** the raw token or engine key.

### 1.5 Engine key protection
- `/health` MUST return zero secret material under all auth states and error paths:
  - Sanitize upstream connection/exception messages (class name + safe reason; strip any `Authorization` header value or substring matching `engine_api_key`).
  - Redact `engine_api_key` from any CLI/subprocess error output and log tail.

---

## 2. Frozen Profile & `config_hash` Contract (D8, D12)

### 2.1 `configs/frozen_v010.json` schema (`schema_version: "frozen-v1"`)
```json
{
  "schema_version": "frozen-v1",
  "version": "0.1.0",
  "frozen": true,
  "frozen_at_utc": "2026-12-25T12:00:00Z",
  "commit": "<git-short-sha>",
  "engine_pin_sha256": "<64-hex-sha256-of-configs/engine_pin.json>",
  "config_hash": "<first-16-lowercase-hex-of-sha256>",
  "config_hash_full": "<full-64-lowercase-hex-of-sha256>",
  "profile": {
    "name": "loq-6gb",
    "description": "LeanLLM v0.1.0 frozen LOQ 6 GB profile",
    "fit": "off",
    "ngl": 99,
    "n_cpu_moe": null,
    "cpu_moe": true,
    "tensor_override": "per_layer_token_embd=CPU",
    "ctx_size": 32768,
    "parallel": 1,
    "ubatch_size": 2048,
    "threads": 4,
    "cache_type_k": "q8_0",
    "cache_type_v": "q8_0",
    "cache_ram": 512,
    "ctx_checkpoints": 8,
    "checkpoint_min_step": null,
    "reasoning_budget": 256,
    "reasoning_budget_message": "Budget reached, answering now.",
    "reasoning_preserve": false,
    "reasoning_format": "deepseek",
    "temp": 0.35,
    "top_k": 20,
    "top_p": 0.9,
    "min_p": 0.0,
    "repeat_penalty": 1.0,
    "load_mode": "mmap",
    "lazy_mode": "on",
    "flash_attn": "on"
  },
  "request_defaults": {
    "temperature": 0.35,
    "top_k": 20,
    "top_p": 0.9,
    "min_p": 0.0,
    "repeat_penalty": 1.0,
    "reasoning_budget": 256,
    "reasoning_format": "deepseek",
    "code_max_tokens": 1280
  },
  "backend_flags": {
    "allow_compaction": false,
    "allow_nonstream_retry": false,
    "context_limit_override": null,
    "lora_enabled": false,
    "request_timeout_s": 600.0
  },
  "experiments": {
    "t1_cram": { "file": "phase2_t1_cram.json", "sha256": "<64-hex>", "pairs": 3, "timestamp_utc": "<iso>" },
    "t2_preserve": { "file": "phase2_t2_preserve.json", "sha256": "<64-hex>", "pairs": 3, "timestamp_utc": "<iso>" },
    "t3_budget": { "file": "phase2_t3_budget.json", "sha256": "<64-hex>", "pairs": 3, "timestamp_utc": "<iso>" },
    "t4_sampling": { "file": "phase2_t4_sampling.json", "sha256": "<64-hex>", "pairs": 3, "timestamp_utc": "<iso>" }
  },
  "decisions": [
    {
      "exp": "t1_cram",
      "chosen": 512,
      "reason": "<code-generated rationale>",
      "arm_a_summary": {},
      "arm_b_summary": {}
    }
  ],
  "invalidated_gates_on_change": ["G3", "G5", "G6", "G7"]
}
```
Notes:
- `code_max_tokens` = `reasoning_budget + 1024` (matches W4 tuning rule T3).
- `experiments.t5_cms` is optional and present only if T5 (`-cms 2048`) ran.
- `description` and `name` are metadata only and MUST NOT enter `config_hash`.
- `config_hash` is 16 lowercase hex chars (preserving existing test contract in `server/tests/test_v010_architecture_and_gates.py:92`); `config_hash_full` stores the full 64-char SHA-256 digest.

### 2.2 Canonical `config_hash` computation algorithm
`compute_config_hash(effective_config)` computes SHA-256 over canonical UTF-8 JSON (`json.dumps(canonical_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")`):

```json
{
  "backend_flags": {
    "allow_compaction": false,
    "allow_nonstream_retry": false,
    "context_limit_override": null,
    "lora_enabled": false,
    "request_timeout_s": 600.0
  },
  "backend_type": "llamacpp",
  "engine_args": {
    "-c": 32768,
    "-cram": 512,
    "-ctk": "q8_0",
    "-ctv": "q8_0",
    "-ctxcp": 8,
    "-fa": "on",
    "-ngl": 99,
    "-np": 1,
    "-ot": "per_layer_token_embd=CPU",
    "-t": 4,
    "-ub": 2048,
    "--cpu-moe": true,
    "--fit": "off",
    "--jinja": true,
    "--lazy-mode": "on",
    "--load-mode": "mmap",
    "--metrics": true,
    "--min-p": 0.0,
    "--no-reasoning-preserve": true,
    "--reasoning-budget": 256,
    "--reasoning-budget-message": "Budget reached, answering now.",
    "--reasoning-format": "deepseek",
    "--repeat-penalty": 1.0,
    "--temp": 0.35,
    "--top-k": 20,
    "--top-p": 0.9
  },
  "request_defaults": {
    "code_max_tokens": 1280,
    "min_p": 0.0,
    "reasoning_budget": 256,
    "reasoning_format": "deepseek",
    "repeat_penalty": 1.0,
    "temperature": 0.35,
    "top_k": 20,
    "top_p": 0.9
  }
}
```
Normalization rules:
1. Build `engine_args` by parsing the **actual normalized `llama-server` argv list** (not prose or stale defaults).
2. Strip non-semantic / machine-specific items from `engine_args`: executable path (`argv[0]`), `-m`/`--model`, `--lora` (captured as boolean `backend_flags.lora_enabled`), `--api-key-file`, `--host`, `--port`.
3. Normalize numeric values (`int` for integers, `float` for floats; `0.0` distinct from missing) and string flags (lowercase except case-sensitive values such as `tensor_override` and `reasoning_budget_message`).
4. Represent boolean flags explicitly (`"--reasoning-preserve": true` vs `"--no-reasoning-preserve": true`; `"--cpu-moe": true` vs `"--n-cpu-moe": <int>`).
5. In `attach` mode (`llamacpp`, `ollama`, `openai`), `engine_args` is `{}` (do not fabricate flags LeanLLM did not pass); `backend_type`, `backend_flags`, and `request_defaults` still produce a deterministic `config_hash`.
6. Any change to `engine_args`, `request_defaults`, or `backend_flags` changes `config_hash` and marks `G3`, `G5`, `G6`, `G7` stale (`check_gate_freshness`).

### 2.3 Required experiment files validation (fail-hard freeze)
`freeze_config.py` and `decide_phase2_winners(..., require_all=True)` MUST fail hard (exit `1`, do NOT write `configs/frozen_v010.json`) if:
- Any of the 4 required files is missing from `--log-dir`:
  - `phase2_t1_cram.json`
  - `phase2_t2_preserve.json`
  - `phase2_t3_budget.json`
  - `phase2_t4_sampling.json`
- Any file is invalid JSON or lacks `arm_a.summary`, `arm_b.summary`, `pairs` (`>= 3`), `timestamp_utc`, or required summary keys (`median_ttft_p95_ms`, `median_mean_cache_n`, `vram_peak_max_mb`, `code_passed_total`, `tool_parsed_total`).
- Any summary key used in winner comparison is `null` or `"N/A"`.
- Record each file's code-computed SHA-256 and `pairs` count in `manifest.experiments`.
- Note: `scripts/freeze_config.py` MUST NOT silently return `None` from missing files or write a partial frozen manifest.

### 2.4 `leanllm run` precedence rules
1. **Frozen profile resolution:**
   - If `--frozen-config <path>` is passed: MUST exist and pass schema + self-hash validation (recomputing `config_hash` from `profile` + `request_defaults` + `backend_flags` matches `manifest.config_hash`); otherwise exit `1`.
   - Else check `REPO_ROOT / "configs" / "frozen_v010.json"`, then package data `importlib.resources.files("leanllm").joinpath("data", "frozen_v010.json")`.
     - If found: load it (`config_source = "frozen"`). Fail hard (exit `1`) if corrupt or hash mismatch. If `--profile <name>` was explicitly passed with a different name and `--ignore-frozen` is NOT set, fail hard (exit `1`) to prevent silently running unfrozen defaults.
     - If not found (e.g., pre-freeze W3 smoke): load `--profile` (default `loq-6gb`), set `config_source = "profile_default"`, print `[WARN] No frozen_v010.json found; running unfrozen profile 'loq-6gb'` to stderr.
2. **Local config (`configs/local.json`, `~/.leanllm/local.json`, or `--local-config <path>`):**
   - Strictly machine-local paths ONLY: `model_path`, `lora_path`, `engine_exe`, `api_key_file`.
   - Ignore any tuning/sampling key (`ctx_size`, `cache_ram`, `ctx_checkpoints`, `top_k`, `temp`, `reasoning_budget`, etc.) and emit a stderr warning naming the ignored key.
3. **Explicit CLI overrides (default `None` in `argparse`):**
   - Allowed overrides include `--ctx-size`, `--cache-ram`, `--ctx-checkpoints`, `--checkpoint-min-step`, `--reasoning-budget`, `--reasoning-preserve` / `--no-reasoning-preserve`, `--top-k`, `--temp`, `--request-timeout`, `--allow-compaction`, `--allow-nonstream-retry`, `--context-limit`.
   - Whenever any override is supplied: set `config_source = "frozen+override"` (or `"profile_default+override"`), record `overridden_fields: [...]`, emit stderr warning noting frozen hash invalidation, and **recompute `config_hash` from the actual normalized argv + request defaults + backend flags**.

### 2.5 Engine fingerprint readback contract (D12)
- Single shared helper `parse_engine_fingerprint(cmd: list[str], *, props: dict[str, Any] | None = None, request_defaults: dict[str, Any] | None = None)` parses actual flags directly from the launched `llama-server` argv (e.g., `-c`, `-ub`, `-t`, `-cram`, `-ctxcp`, `-cms`, `-ctk`, `-ctv`, `-ngl`, `--fit`, `--cpu-moe`, `--n-cpu-moe`, `--reasoning-budget`, `--reasoning-preserve`/`--no-reasoning-preserve`, `--reasoning-format`, `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`).
- **Never hardcode `0` or assume profile defaults.** Any flag absent from both `cmd` and `/props` is recorded as `{"value": "N/A", "reason": "flag not present in argv or /props"}`.
- Cross-check against live `/props` when reachable (`default_generation_settings.n_ctx`, `total_slots`): if `/props` disagrees with argv (e.g., `n_ctx != -c`), record `props_mismatch` and fail gate evaluation.
- Stamp `fingerprint` + code-computed `config_hash` into every run record and into gateway `app.state.config_hash` (exposed on `/health`).

---

## 3. Run Record & Evidence JSON Schema (D10, D11, D12, Laws 3–5)

### 3.1 Status enum & exit codes (Law 3)
Allowed `status` values (exact uppercase strings only):
- `PASS` → exit code **`0`**
- `FAIL` → exit code **`1`**
- `INCOMPLETE` → exit code **`2`**
- `UNTESTED` → exit code **`3`**
- `BLOCKED` → exit code **`4`**

**Only `PASS` exits `0`.** Any script exiting `0` on `UNTESTED` (such as current `scripts/run_gate_checks.py:172`) violates this contract.

### 3.2 Missing values (Law 5)
Any unavailable metric in gate evidence or run summaries MUST be encoded as:
```json
{ "value": "N/A", "reason": "<non-empty factual explanation>" }
```
Never substitute `0`, `0.0`, `100.0`, `""`, or guessed defaults. (Example: `tool_turns_total == 0` in G5 is a `FAIL` because requirement is `>= 5`, and `tool_parse_pct` is `{"value": "N/A", "reason": "no tool turns recorded"}`, NOT `100.0`.)

### 3.3 Gate evidence JSON schema (`G1`–`G8`, `schema_version: "gate-evidence-v1"`)
```json
{
  "schema_version": "gate-evidence-v1",
  "gate": "G5",
  "subgate": null,
  "status": "PASS",
  "commit": "<code-computed git short sha>",
  "config_hash": "<16-hex or {value:'N/A',reason:'...'}>",
  "config_hash_full": "<64-hex or {value:'N/A',reason:'...'}>",
  "command": ["python", "scripts/evaluate_g5_d2.py", "..."],
  "started_at": "2026-12-25T12:00:00Z",
  "ended_at": "2026-12-25T12:18:42Z",
  "raw_files": [
    { "path": "g5_d2_turns.jsonl", "sha256": "<64-hex>", "bytes": 123456 }
  ],
  "negative_control": {
    "description": "59-turn truncated file must evaluate INCOMPLETE",
    "command": ["python", "scripts/evaluate_g5_d2.py", "neg_59t.json"],
    "expected_status": "INCOMPLETE",
    "observed_status": "INCOMPLETE",
    "passed": true,
    "raw_files": []
  },
  "metrics": {
    "all_turns_ttft_p95_ms": 14210.5,
    "optional_missing_metric": { "value": "N/A", "reason": "backend does not report cache_n" }
  },
  "checks": {
    "n_turns_ge_60": true
  },
  "notes": "",
  "reason": null
}
```
Required rules:
- `status != "PASS"` requires a non-empty `reason`.
- A gate cannot report `status: "PASS"` unless `negative_control.passed == true` (except where verified externally by `@verify-evidence` in a companion record; the gate artifact itself records the negative control object).
- `commit`, `config_hash`, `raw_files[*].sha256`, `raw_files[*].bytes`, `metrics`, `checks`, and `status` are computed by code; CLI flags like `--config-hash` MUST NOT override a hash present in raw run records (if supplied, assert equality and fail on mismatch).
- `raw_files` paths contain no personal usernames and never include key/token files.

### 3.4 Run record schemas (`schema_version: "run-record-v1"`)
Common envelope required on all run records:
- `schema_version`: `"run-record-v1"`
- `run_id`: unique timestamped ID (`YYYYMMDDTHHMMSSZ-<slug>`)
- `run_type`: `"tuning_pair" | "g5_session" | "g5_direct_baseline" | "g6_overflow" | "g7_pilot" | "g7_soak"`
- `status`: `"PASS" | "FAIL" | "INCOMPLETE" | "UNTESTED" | "BLOCKED"`
- `commit`, `config_hash`, `config_hash_full`, `config_source`
- `fingerprint`: output of `parse_engine_fingerprint(...)` + `props_check`
- `started_at`, `ended_at`, `wall_s`
- `raw_files`: `[{ "path": str, "sha256": str, "bytes": int }]`
- `summary`: code-computed aggregates (missing entries use `{"value": "N/A", "reason": str}`)
- `reason`: non-empty string if `status != "PASS"`, else `null`

Type-specific required fields:
| `run_type` | Required fields |
|---|---|
| `tuning_pair` | `experiment` (`t1_cram\|t2_preserve\|t3_budget\|t4_sampling\|t5_cms`), `variable`, `pairs` (`>= 3`), `pair_order` (`["A1","B1","A2","B2","A3","B3"]`), `carried_from_config_hash`, `arm_a` & `arm_b` (each: `name`, `config_hash`, `fingerprint`, `runs[]` referencing raw turn JSONL with `n_turns` 20–24, `final_prompt_tokens >= 20000`, streaming `ttft_p50_ms`/`ttft_p95_ms`, `mean_cache_n`, `code_passed`/`code_total`, `tool_parsed`/`tool_total`, `vram_peak_mb`, `summary`) |
| `g5_session` | `turns_jsonl_path` (with sha256), `direct_baseline_run_id`, `direct_baseline_raw_file` (with sha256), `n_turns` (`>= 60`, else `INCOMPLETE`), `errored_turns` (`0`), `final_prompt_tokens` (`>= 26000`), `total_output_tokens` (`>= 5000`), `all_turns_ttft_p95_ms` (`<= 20000.0`), `truncation_pct` (`< 5.0`), `tool_turns_total` (`>= 5`), `tool_parse_pct` (`>= 95.0`), `code_passed`, `code_total` (`4`), `direct_code_passed`, `coding_no_worse_than_direct` |
| `g5_direct_baseline` | Same session task structure run directly against `llama-server`, recording `code_passed`, `code_total` (`4`), `turns_jsonl_path` (with sha256), `config_hash`, `fingerprint` |
| `g6_overflow` | `context_limit`, `context_limit_source`, `count_method`, `default_mode` (`actual_prompt_tokens > context_limit`, `http_status: 400`, `error_code: "context_limit_exceeded"`, `reached_engine: false`), `compaction_mode` (`allow_compaction: true`, `http_status: 200`, `prompt_tokens_before`, `prompt_tokens_after`, `compaction_count >= 1`, `compaction_logged: true`, `pinned_fact_preserved: true`) |
| `g7_pilot` | `target_duration_s` (`600`), `actual_duration_s`, `engine_pid`, `gateway_pid`, `leftover_processes` (`[]`), `crashed_or_hung` (`false`), `abort_reason`, `commit_headroom_min_gb` (`>= 2.0`), `decode_drift_pct`, `present_sensors[]`, `heartbeats_jsonl_path`, `cycles_jsonl_path`, `server_log_path`, `gateway_log_path` |
| `g7_soak` | Same as `g7_pilot` with `target_duration_s` (`7200`), plus `pilot_run_id`, `pilot_raw_file` (with sha256), `pilot_present_sensors[]`, `missing_sensors[]` (must be `[]`; any sensor working in pilot that disappears in soak → `FAIL`), `first_quarter_decode_tps`, `last_quarter_decode_tps`, `abs_decode_drift_pct` (`< 10.0`) |

---

## 4. Package Data & Fresh Install Contract (D2, G8)

### 4.1 Exact assets shipped inside the wheel
Canonical source files remain at repo root (owned by `@dashboard` — no duplicate checked-in copies):
- `index.html` → `leanllm/web/index.html`
- `app.js` → `leanllm/web/app.js`
- `styles.css` → `leanllm/web/styles.css`
- `assets/fonts/jetbrains-mono-latin-ext.woff2` → `leanllm/web/assets/fonts/jetbrains-mono-latin-ext.woff2`
- `assets/fonts/jetbrains-mono-latin.woff2` → `leanllm/web/assets/fonts/jetbrains-mono-latin.woff2`
- `assets/fonts/schibsted-grotesk-latin-ext.woff2` → `leanllm/web/assets/fonts/schibsted-grotesk-latin-ext.woff2`
- `assets/fonts/schibsted-grotesk-latin.woff2` → `leanllm/web/assets/fonts/schibsted-grotesk-latin.woff2`
- `configs/frozen_v010.json` (when present) → `leanllm/data/frozen_v010.json`

Explicitly **DO NOT** ship or serve legacy `server/static/index.html` as `/` (it loads external CDNs and Google Fonts).

### 4.2 `pyproject.toml` + `setup.py` + `MANIFEST.in` layout (zero new build deps)
Keep `setuptools>=68.0` and `wheel` as build backend:
- **`pyproject.toml`:**
  ```toml
  [tool.setuptools]
  include-package-data = true

  [tool.setuptools.packages.find]
  where = ["."]
  include = ["leanllm*", "server*", "scripts*"]
  exclude = ["benchmarks*", "docs*", "assets*", "configs*", "*.tests", "*.tests.*"]

  [tool.setuptools.package-data]
  leanllm = ["web/*", "web/assets/fonts/*.woff2", "data/*.json"]
  ```
- **`MANIFEST.in`:** include `index.html`, `app.js`, `styles.css`, `recursive-include assets/fonts *.woff2`, and `include configs/frozen_v010.json` so `sdist` carries them for `pipx install git+...@tag`.
- **`setup.py`:** minimal `build_py` subclass that copies those exact root assets into `Path(self.build_lib) / "leanllm" / "web"` (and `configs/frozen_v010.json` into `Path(self.build_lib) / "leanllm" / "data"` if it exists). Fail the wheel build if any of the 7 UI/font files is missing.
- Keep `leanllm/web/` and `leanllm/data/` out of git (add to `.gitignore` only if materialized during editable build; wheel builds write to `build/lib/`).

### 4.3 Runtime asset & frozen-config resolution (`leanllm/assets.py`)
1. UI assets (`read_web_asset(rel_path)` / `web_asset_response`):
   - Validate `rel_path` uses POSIX separators, contains no `..`, backslashes, or leading `/`.
   - First try `importlib.resources.files("leanllm").joinpath("web", *parts)` (wheel / `pipx` / venv).
   - Fallback to `REPO_ROOT / Path(*parts)` only when `REPO_ROOT / "pyproject.toml"` exists (editable/source checkout).
   - For `/assets/fonts/{filename:path}`, resolve strictly inside `fonts/` root and reject traversal with `403` (or `404` when absent).
   - Serve explicit MIME types: `text/html; charset=utf-8`, `application/javascript; charset=utf-8`, `text/css; charset=utf-8`, `font/woff2`.
2. Frozen config (`resolve_frozen_config_path(explicit_path)`):
   - Precedence: explicit `--frozen-config` → `REPO_ROOT / "configs" / "frozen_v010.json"` → `importlib.resources.files("leanllm").joinpath("data", "frozen_v010.json")`.

### 4.4 G8 fresh-install verification & CI matrix
- Build wheel (`python -m pip wheel --no-deps . -w <tmp>`) and inspect wheel zip members directly for all 7 UI/font files (+ `leanllm/data/frozen_v010.json` once frozen).
- Install into a clean empty venv (or `pipx install` from tag `v0.1.0-rc1`).
- Run from a working directory strictly outside the repo:
  - `leanllm doctor --json` succeeds.
  - Starting gateway serves HTTP `200` non-empty responses for `/`, `/app.js`, `/styles.css`, and all 4 `/assets/fonts/*.woff2`.
- Add this wheel + outside-repo clean-venv smoke step to `.github/workflows/ci.yml` on both `ubuntu-latest` and `windows-latest` (no GPU required).

---

## 5. Engine Lifecycle, Supervision & Harness Contract (D14, D16, D17)

### 5.1 Port-free check before starting any server (Law 7, D17)
- `assert_port_free(host: str, port: int, *, role: str)` runs BEFORE spawning `llama-server` or starting `uvicorn`.
  - Check `engine_port` on `127.0.0.1` (for `run`) and gateway `host:port` (for `run` and `attach`).
  - Probe by attempting `sock.bind((host, port))` with `SO_EXCLUSIVEADDRUSE` on Windows (do NOT set `SO_REUSEADDR` on Windows or POSIX for this probe), selecting `AF_INET6` for IPv6 literals and `AF_INET` otherwise.
  - If busy: print clear error naming `role`, `host`, and `port`, start NO process, kill NO existing process, exit `1`.

### 5.2 Readiness wait before launching gateway (D17)
- In `leanllm run`, after spawning `llama-server`:
  - Capture `proc.pid` and `psutil.Process(proc.pid).create_time()` immediately into the PID tracker.
  - Poll `GET <engine_url>/health` with `adapter.upstream_headers()` up to `--startup-timeout` (default `120.0` s), accepting `503 {"status": "loading ..."}` as still starting.
  - If `proc.poll() is not None`: immediately abort, clean up, print redacted exit code and tail of engine log, exit `1`.
  - If deadline expires without HTTP `200`: **do NOT start the gateway**; stop the started engine PID cleanly and exit `1`.

### 5.3 Subprocess supervision & `/health` engine-death exposure (D17)
- Pass `engine_status_fn: Callable[[], dict[str, Any]] | None` (returning `{"engine_alive": bool, "engine_pid": int | None, "engine_exit_code": int | None}`) into `create_gateway_app(...)` when `mode == "managed"`.
- Shared `/health` fields (aligned with `@gateway`):
  - `ok`: `bool` (`true` iff engine is alive AND upstream health probe returned `200`)
  - `engine_alive`: `bool` (`proc.poll() is None` in managed mode; upstream reachability in attach mode)
  - `engine_exit_code`: `int | None` (managed mode exit code once exited; `null` while running or in attach mode)
  - `backend_type`: `"llamacpp" | "ollama" | "openai"`
  - `config_hash`: 16-hex string (or `null` when unavailable)
  - `context_limit`: `int | null`
  - `context_limit_source`: string (e.g. `"props"`, `"api_ps"`, `"override"`, `"unknown"`)
  - `count_method`: string (aligned with `@gateway`)
  - HTTP status: `200` when `ok == true`, `503` when `ok == false` (including dead managed engine or unreachable backend). Zero secrets/keys in `/health`.
- When a managed engine dies mid-run, the gateway stays responsive returning `503` on `/health` (`engine_alive: false`) and `502` JSON on inference routes so monitors/G7 negative control immediately detect failure; on `SIGINT`/`SIGTERM`/shutdown the CLI tears down both cleanly.

### 5.4 Tracked PIDs & targeted cleanup (Law 7, D17)
- Maintain an in-memory registry of `(role, pid, create_time)` for every process started by this `leanllm` invocation; optionally mirror to `<state_dir>/pids/<gateway_port>.json` while alive and delete on exit.
- Cleanup runs in `finally` plus `SIGINT` / `SIGTERM` handlers (never leave orphans):
  1. Verify `(pid, create_time)` still matches via `psutil.Process(pid)` before signalling (prevents PID-reuse kills).
  2. Terminate children spawned by that tracked process (`children(recursive=True)`), then parent: `terminate()`, wait `10 s`, then `kill()` + wait `5 s`.
  3. **Forbidden:** `taskkill /IM`, `pkill`, or stopping any PID not started by this `leanllm` instance.

### 5.5 URL normalization & 600 s non-stream timeout wiring (D16, D17)
- `leanllm` CLI (`run`, `attach`, `doctor`) validates scheme (`http`/`https`) + non-empty host and normalizes `--url` via the shared `normalize_backend_url(url)` helper in `server/adapters.py`:
  - Strips trailing slashes and at most one trailing `/v1` path segment (e.g., `http://host:8000/v1/` → `http://host:8000`, `http://host:8000/proxy/v1` → `http://host:8000/proxy`), so routes `/v1/models` and `/v1/chat/completions` never double-prefix `/v1/v1/...`.
- CLI flags passed to `create_gateway_app(...)`:
  - `--request-timeout` (default `600.0` s) → `httpx.Timeout(connect=10.0, read=request_timeout_s, write=30.0, pool=10.0)` (replacing hardcoded `timeout=120.0` in `server/gateway.py:59`).
  - `--context-limit` (optional `int`), `--allow-compaction` (default `False`), `--allow-nonstream-retry` (default `False`).
  - Upstream connection failure returns `502` JSON (`{"error": {"code": "backend_unreachable", "message": "..."}}`), never bare `500`.
- `leanllm doctor`:
  - Rename `"gateway_8787_in_use"` → `"gateway_port_in_use"` (plus `"gateway_port"`, `"engine_port"`).
  - Set `"ok": false` in JSON when `engine_reachable` is `false` (keep default exit code `0` for non-strict diagnostic mode to preserve existing test compatibility; add `--strict` to exit `1` when `ok` is `false`).
  - For Ollama, query `/api/ps` `context_length` first (matching D15 / `@gateway`), warning explicitly when unknown/unloaded instead of silently assuming `4096`.

### 5.6 PowerShell harness contract (D14)
For `scripts/run_phase2_all.ps1`, `scripts/run_release_gates_tomorrow.ps1`, and any new `.ps1`:
- Compute repo root from `$PSScriptRoot`:
  ```powershell
  $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
  ```
- Default `$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"` (allow override via param; fail with `exit 1` if `!(Test-Path $PythonExe)`).
- Wrap directory change in `Push-Location $RepoRoot` / `try { ... } finally { Pop-Location }`.
- **Zero personal paths** (no Desktop paths, no user-profile usernames, no emails, no hardcoded `D:\leanllm-logs\LeanLLM` repo root). Log dir comes from `-LogDir` parameter or `$env:LEANLLM_LOG_DIR`.
- Check `$LASTEXITCODE -ne 0` immediately after **every** native command / Python step and nested script invocation (PowerShell 5.1 `$ErrorActionPreference = "Stop"` does NOT catch nonzero exit codes from native executables):
  ```powershell
  & $PythonExe ...
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  ```
- Soak runs invoke the gateway via `leanllm run` (never `python -m server.telemetry_bridge`; aligns with D7).

---

## 6. Code Findings & Planned Fail-First Tests for W2

### 6.1 Exact findings on `63618fc`
| ID | File:line | Finding |
|---|---|---|
| D2 | `pyproject.toml:28-31` | Excludes `assets*`; defines no `package-data` or `include-package-data`; root `index.html`, `app.js`, `styles.css`, and `assets/fonts/*.woff2` are omitted from built wheels. |
| D2 | `server/gateway.py:42-46` | Resolves UI assets via `REPO_ROOT = Path(__file__).resolve().parent.parent`, which misses package assets when installed into `site-packages`. |
| D2 | `server/static/index.html:1-10` | Stale legacy cockpit loading Tailwind/Chart.js/Lucide/Google Fonts from external CDNs; must not be shipped as `/`. |
| D3 | `leanllm/cli.py:147-151, 154-159, 201-204` | `_resolve_gateway_token` creates a fresh ephemeral CSPRNG token on every `attach`/`run` without persisting to `~/.leanllm/` or printing it with the base URL. |
| D3 | `leanllm/cli.py:184, 237` | `--dry-run` reports `gateway_token_configured: true` without `token_source` or `base_url`. |
| D3 | `scripts/run_soak_2h.py:183-185`, `scripts/bench_runner.py:790` | Conflates `LEANLLM_API_KEY` with `LEANLLM_GATEWAY_TOKEN` instead of using a single canonical caller token env var. |
| D8 | `leanllm/cli.py:212` | `_cmd_run` calls `get_profile(args.profile)` and never reads `configs/frozen_v010.json`. |
| D8 | `leanllm/freeze.py:25-27` | `compute_config_hash` hashes `EngineProfile` dict (including prose `description`) instead of normalized engine argv + request defaults + backend flags. |
| D8 | `scripts/freeze_config.py:27-30, 44-49`, `leanllm/freeze.py:30-91` | `_load_opt` returns `None` when experiment files are missing; `decide_phase2_winners` defaults all args to `None` and succeeds with unfrozen defaults. |
| D12 | `scripts/run_soak_2h.py:79-80, 276-288, 306` | `_build_server_args` launches `-cram 512 -ctxcp 8 --top-k 20`, while `flags_json` hardcodes `"cram": 0, "ctxcp": 0` and line 306 passes `"--top-k", "0"`. |
| D12 | `scripts/evaluate_g5_d2.py:28-39, 45, 86` | Accepts manual `--config-hash`, defaults `tool_pct` to `100.0` with 0 tool turns, omits required evidence fields (`commit`, `raw_files`, `negative_control`, `started_at`, `ended_at`), uses exit `1` for both `FAIL` and `INCOMPLETE`. |
| D12 | `scripts/run_gate_checks.py:172` | Exits `0` for `UNTESTED`, violating Law 3 (only `PASS` exits `0`). |
| D12 | `scripts/verify_live_gates.py:76, 95` | Uses `get_profile("loq-6gb")` instead of frozen config and omits `config_hash` and `PASS/FAIL` status enum. |
| D14 | `scripts/run_phase2_all.ps1:14, 18, 21-30` | Hardcoded personal Desktop venv default (`<personal-desktop-venv-path>`), hardcoded `Set-Location "D:\leanllm-logs\LeanLLM"`, no `$LASTEXITCODE` checks. |
| D14 | `scripts/run_release_gates_tomorrow.ps1:13, 17, 20-45` | Same hardcoded personal Desktop venv default and `Set-Location`, no `$LASTEXITCODE` checks, passes `--fake-backend` for G6 at line 38, omits G5/G8. |
| D16 | `leanllm/cli.py:67, 165`, `server/adapters.py:242` | Passes `--url` without stripping trailing `/v1`, causing `/v1/v1/...` 404s. |
| D17 | `server/gateway.py:59` | Hardcoded `timeout=120.0` instead of `600.0` s non-stream read timeout. |
| D17 | `leanllm/cli.py:34-37` | `_port_in_use` checks `127.0.0.1` via `connect_ex` only and is never called before starting engine or gateway. |
| D17 | `leanllm/cli.py:242-259` | `_cmd_run` spawns engine, polls `/health` for 60 s without auth headers, silently launches gateway even if engine never became healthy, attaches no supervisor/death hook to gateway, and does not verify `create_time` or stop child processes on teardown. |
| D17 | `leanllm/cli.py:81, 88` | `doctor` hardcodes key `"gateway_8787_in_use"` and sets `"ok": True` even when `engine_reachable` is `False`. |
| D17 | `server/gateway.py:145-161` | `/health` does NOT serialize `_engine_api_key` directly (verify note: earlier defect report claimed key leak; keep audit + G4 negative control), but returns unsanitized `error: str(exc)` and omits `engine_alive`, `config_hash`, `backend_type`, `context_limit`, `context_limit_source`, `count_method`. |

### 6.2 Planned fail-first tests for W2 (must fail on `63618fc`, pass after fix)
1. **D2 wheel & outside-repo install (`test_wheel_package_data_and_outside_repo_serve`):** Build wheel into `tmp_path`, assert zipfile contains `leanllm/web/{index.html,app.js,styles.css}`, all 4 `leanllm/web/assets/fonts/*.woff2`, and no CDN legacy cockpit at `/`; install into fresh venv and verify `GET /`, `/app.js`, `/styles.css`, and fonts return `200` with `cwd=tmp_path`.
2. **D3 token persistence, reuse & print (`test_gateway_token_persisted_printed_reused_and_precedence`):** Run `attach`/`run` with isolated `LEANLLM_HOME=tmp_path` and no token → verify file created, user-only permissions check called/enforced, token + base URL printed once; second invocation reuses identical token; `LEANLLM_GATEWAY_TOKEN` and `--gateway-token` override without overwriting file; unwritable state dir fails nonzero; non-loopback with no explicit token fails before file generation.
3. **D8 frozen profile loading & fail-hard freeze (`test_freeze_requires_all_experiments_and_run_loads_frozen`):** Call `freeze_config.py` with 1–4 missing experiment JSONs → assert nonzero exit and no output written; write valid `frozen_v010.json` with non-default values (e.g. `cache_ram=0`, `top_k=0`, `reasoning_budget=1024`) → assert `leanllm run --dry-run` loads those exact args and matching `config_hash`; pass `--cache-ram 512` override → assert `config_source == "frozen+override"` and recomputed `config_hash` differs; add `cache_ram` to `local.json` → assert ignored with warning.
4. **D12 fingerprint readback & hash stability (`test_config_hash_normalization_and_fingerprint_readback`):** Verify `compute_config_hash` ignores prose `description`, `-m`, `--host`, `--port`, `--api-key-file` and changes on any real flag/request default/backend flag change; verify `parse_engine_fingerprint` reads `-cram 512 -ctxcp 8 --top-k 20` accurately (never `0`) and marks omitted flags as `{"value": "N/A", "reason": ...}`; verify `/props` mismatch is flagged.
5. **D12/Law 3/Law 5 schema & exit codes (`test_status_exit_codes_and_na_schema`):** Verify helper exits `0` ONLY for `PASS` and nonzero for `FAIL`/`INCOMPLETE`/`UNTESTED`/`BLOCKED`; verify missing fields serialize as `{"value": "N/A", "reason": ...}`.
6. **D14 PowerShell static & execution tests (`test_ps1_scripts_use_psscriptroot_no_personal_paths_and_check_exitcode`):** Parse `run_phase2_all.ps1` and `run_release_gates_tomorrow.ps1` asserting `$PSScriptRoot`, `.venv\Scripts\python.exe` relative default, `$LASTEXITCODE` check after every `& $PythonExe` / script invocation, and zero `C:\Users\` / email / hardcoded repo path literals (plus smoke check with a failing stub command returning nonzero exit code).
7. **D16 CLI URL normalization (`test_cli_attach_normalizes_v1_suffix_url`):** Pass `--url http://127.0.0.1:<port>/v1/` to `attach` and `doctor` → assert normalized `base_url` strips trailing `/v1` and never requests `/v1/v1/...`.
8. **D17 port-free check, readiness gate, supervision, cleanup & 600 s timeout (`test_run_port_busy_refuses`, `test_run_engine_never_healthy_exits_nonzero_and_cleans_up`, `test_gateway_health_exposes_engine_death_without_secret`, `test_cli_wires_600s_timeout`):** Bind dummy listener socket → `run`/`attach` exit nonzero without spawning; stub engine returning `503` forever → `run` exits nonzero, never starts gateway, terminates only stub PID; kill stub engine after gateway starts → `/health` returns `503` with `engine_alive: false`, `ok: false`, and zero key bytes even when `error` mentions secret text; verify `create_gateway_app` receives `request_timeout_s=600.0` (and custom `--request-timeout`).
