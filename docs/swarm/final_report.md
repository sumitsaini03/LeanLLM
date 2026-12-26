# LeanLLM v0.1.0 — Final Release Report

- **Repository:** `https://github.com/sumitsaini03/LeanLLM` (public, Apache-2.0)
- **Baseline commit:** `63618fc` (88/88 tests passed; all earlier PASSes invalidated, restarted from zero)
- **Verified RC tag:** `v0.1.0-rc2` (`b5c91ae`; GitHub Actions CI [`51968037783`](https://github.com/sumitsaini03/LeanLLM/actions/runs/51968037783) **4/4 green** — Ubuntu/Windows × Python 3.11/3.12; Gate G8 **14/14 PASS** verified)
- **Frozen profile:** `configs/frozen_v010.json` (`0976b90`, **`config_hash: 41b7651d5e712be3`**, `lora_enabled: true`)
- **Tested platform:** Windows, RTX 3050 6 GB (driver 621.40), Ryzen 5 7235HS, 24 GB RAM, `llama.cpp b13604` (`eab7ba7ff`), `Ollama 0.40.2` (`smollm2:135m`), Python `3.14.6` (CI: Python `3.11` and `3.12` on Ubuntu & Windows)

---

## 1. Install & Frozen Command

```bash
# Fresh isolated install (verified in G8 against v0.1.0-rc2)
pipx install git+https://github.com/sumitsaini03/LeanLLM.git@v0.1.0

# Managed run loading configs/frozen_v010.json (config_hash: 41b7651d5e712be3)
leanllm run --engine-exe <llama-server-exe> --model <gguf-path> --lora <lora-gguf-path> --api-key-file <key-outside-repo> --port 8787 --engine-port 8080

# Attach mode
leanllm attach --backend llamacpp --url http://127.0.0.1:8080 --api-key-file <key-outside-repo>
leanllm attach --backend ollama   --url http://127.0.0.1:11434
leanllm attach --backend openai   --url <endpoint-with-or-without-/v1>
```

Frozen engine flags (`configs/frozen_v010.json`, `config_hash: 41b7651d5e712be3`):
`-fit off -ngl 99 --cpu-moe -ot per_layer_token_embd=CPU -c 32768 -np 1 -ub 2048 -t 4 -ctk q8_0 -ctv q8_0 -cram 0 -ctxcp 8 --reasoning-budget 256 --reasoning-preserve --reasoning-format deepseek --temp 0.35 --top-k 20 --top-p 0.9 --min-p 0.0 --repeat-penalty 1.0 --load-mode mmap --lazy-mode on -fa on` (`code_max_tokens: 1280`, `lora_enabled: true`, `request_timeout_s: 600.0`).

---

## 2. Journeys (J1–J5)

| Journey | Status | Evidence |
|---|---|---|
| **J1** `leanllm run` + `llama-server` supervised + OpenAI streaming & tool calls | **PASS** | W3 (`smoke_summary.json`: healthy `15.86 s`, streamed TTFT `7130.89 ms`, `get_weather({"city":"Tokyo"})`, turns `0->1`); W4 `combined_run.json` (`22,191` tok, `3/3` code, `3/3` tool); G8 `v0.1.0-rc2` (`"RC2 is live."`, `finish_reason: "stop"`) |
| **J2** `leanllm attach --backend llamacpp` | **PASS** | W3 (`smoke_summary.json`: token reused, `/v1/models` 200, streamed chat, `/api/kpis` `32768 llamacpp_props`) |
| **J3** `leanllm attach --backend ollama` (OpenAI + native default-streaming NDJSON) | **PASS** | W3 (`smollm2:135m`, `OLLAMA_CONTEXT_LENGTH=8192`, `/api/chat` 14 NDJSON lines & `/api/generate` 3 NDJSON lines `application/x-ndjson`, OpenAI stream `76.09 ms`, `/api/ps: 8192`); G2 `g2_ollama_live_v2.json` `PASS` |
| **J4** `leanllm attach --backend openai` (`/v1` and root URLs) | **PASS (local stub) / `UNTESTED` (live remote)** | W3 local stub (`/v1` and root, split tool call `{"city":"Paris"}`, `429 Retry-After: 7`); G2 fake vLLM/Kaggle stubs `PASS`. No live remote provider endpoint supplied. |
| **J5** Live dashboard at `/` while J1–J4 run | **PASS** | W3 (`/` + `app.js` + `styles.css` + 4 `.woff2` fonts `200`, 0 CDN URLs, `/cockpit` `404`, 6 GET APIs live, `POST /api/sync_rate` `401/200`, WS `/ws/telemetry` 904 frames); G8 `v0.1.0-rc2` (`41b7651d5e712be3`, `engine_alive: true`, `engine_online: true`, `32768`) |

---

## 3. Defects Fixed (D1–D17 + Live W3/W4/W5 Fixes)

All fixes followed fail-first (Law 1), independently verified on archived `63618fc` by `@verify-code`:

| ID | Sev | Fix Commit(s) | Key Verification Test(s) |
|---|---|---|---|
| **D1** | P0 | `bb95d11` (`eabcf6c`), `ff0ccba` (`ead74ea`) | `server/tests/test_dashboard_api.py` (16/16; fail-first 13/13 on `63618fc`) |
| **D2** | P0 | `179568c` (`4db7c26`), `62f860e` (`6a7ba58`) | `leanllm/tests/test_assets_and_wheel.py` (wheel 41 entries, `MISSING: []`, `frozen_v010.json` inside) |
| **D3** | P0 | `179568c` (`4db7c26`) | `leanllm/tests/test_tokens.py` |
| **D4** | P0 | `280cfd9` (`e9e1b22`), `d61dc3d` (`6da4a18`) | `server/tests/test_gateway_defects.py` |
| **D5** | P0 | `280cfd9` (`e9e1b22`) | `server/tests/test_gateway_defects.py` + live Ollama 0.40.2 |
| **D6** | P0 | `280cfd9` (`e9e1b22`) | `server/tests/test_gateway_defects.py` + live G6 `56,134+256` -> `400` / `200` |
| **D7** | P0 | `a6413a9` (`5877f18`) | `scripts/tests/test_harness_v2_defects.py` (`test_d7_*`) |
| **D8** | P0 | `179568c` (`4db7c26`), `a6413a9` (`5877f18`) | `leanllm/tests/test_freeze_and_config.py`, `test_harness_v2_defects.py` |
| **D9** | P1 | `280cfd9` (`e9e1b22`), `d61dc3d` (`6da4a18`) | `server/tests/test_gateway_defects.py` |
| **D10** | P1 | `a6413a9` (`5877f18`), `fabc03e` (`8d00698`) | `test_harness_v2_defects.py`, `test_v010_architecture_and_gates.py` |
| **D11** | P1 | `a6413a9` (`5877f18`), `fabc03e` (`8d00698`) | `test_harness_v2_defects.py`, `test_v010_architecture_and_gates.py` |
| **D12** | P1 | `179568c` (`4db7c26`), `a6413a9` (`5877f18`) | `test_freeze_and_config.py`, `test_harness_v2_defects.py` |
| **D13** | P1 | `a6413a9` (`5877f18`) | `scripts/tests/test_harness_v2_defects.py` |
| **D14** | P1 | `a6413a9` (`5877f18`) | `scripts/tests/test_harness_v2_defects.py` (`test_d14_ps1_*`) |
| **D15** | P1 | `280cfd9` (`e9e1b22`), `d61dc3d` (`6da4a18`) | `server/tests/test_gateway_defects.py` + live Ollama 0.40.2 |
| **D16** | P2 | `280cfd9` (`e9e1b22`), `179568c` (`4db7c26`) | `test_gateway_defects.py`, `test_lifecycle_and_cli.py` |
| **D17** | P2 | `179568c` (`4db7c26`), `280cfd9` (`e9e1b22`) | `test_lifecycle_and_cli.py`, `test_gateway_defects.py` |
| **W3-BUG-1** | live | `3427dc3` (`6dcb376`) | `test_doctor_sends_engine_key_only_on_props_and_never_leaks_it` + live `doctor` `32768` |
| **W3-BUG-2** | live | `c9a24be` (`5973821`) | `test_w3_bug2_engine_online_follows_engine_alive` + live `/api/kpis` `engine_online: true` |
| **W4-lora** | live | `f0c3852` (`d2cabf9`), `b8a13eb` (`b534daa`) | `test_frozen_manifest_preserves_lora_enabled_and_run_rejects_local_lora_drift`, `test_w4_*` (3-way parity `41b7651d5e712be3`) |
| **W5-g2-loop** | live | `4373d15` (`3a8c454`) | `test_w5_g2_ollama_live_loopback_socket` + live `g2_ollama_live_v2.json` |
| **W5-G5-TOOLHIST** | live | `0062513`, `9d9e14a` (`d30033c`) | `test_w5_g5_live_history_commits_tool_calls_and_warmup_uses_target`, `test_w5_g5_maybe_compact_never_orphans_tool_at_min_keep_boundary` |
| **W5-CI** | CI | `62f860e` (`6a7ba58`), `1c903e6` (`b5c91ae`) | GitHub Actions run `51968037783` 4/4 green + `git archive` no-`local.json` 159/159 |

---

## 4. Gates (G1–G8 on Frozen `41b7651d5e712be3`)

| Gate | Status | Key Numbers | Negative Control | Evidence |
|---|---|---|---|---|
| **G1 Tests** | **PASS** | 159/159 local pytest (54.73 s); `git archive` no-`local.json` 159/159 (42.07 s); wheel 41 entries (`MISSING: []`, `frozen_v010.json` `41b7651d5e712be3`); GitHub Actions [`51968037783`](https://github.com/sumitsaini03/LeanLLM/actions/runs/51968037783) **4/4 green** (Ubuntu/Windows × 3.11/3.12) | `neg_g1` D16 revert -> exit 1 `FAIL` | `evidence_pre_freeze/g1_preflight.json`, CI `51968037783` |
| **G2 Backends** | **PASS** (live remote `UNTESTED`) | Live `llama.cpp b13604` frozen `41b7651d5e712be3`, live `Ollama 0.40.2` (`smollm2:135m`, rc=0), fake OpenAI/vLLM (`/v1` & root + `429 Retry-After: 11`) | Fake server drops tool call -> `FAIL` | `evidence_w5_gates/g2_live.json`, `g2_ollama_live_v2.json` |
| **G3 Overhead** | **PASS** | Fake backend TTFT P95 `5.604 ms` (< 20 ms); live decode parity **`18.52` vs `17.66 t/s` (`4.87%` <= 5%)**, VRAM `4,346.6 MiB` | `+50 ms` delay -> `69.565 ms FAIL` | `evidence_w5_gates/g3_live.json`, `g3_verify_live_gates.json` |
| **G4 Security** | **PASS** (6 accepted historic path hits) | 33/33 route 401/403 matrix PASS; unauth `/health` zero outbound key; `0` real secrets & `0` non-noreply emails across all commits; delta scan `ec02ea0..HEAD` 0 hits | Synthetic `sk-` key in `neg_g4_repo` -> `FAIL` | `evidence_pre_freeze/g4_preflight.json`, `g4_history_hits_redacted.json` |
| **G5 Long session** | **PASS** | 60 turns, 0 errors, `final_prompt_tokens: 27,449` (direct `27,451`), `total_output_tokens: 5,554`, TTFT P50 `2,931.95 ms` / P95 `6,906.67 ms` (lin), trunc `0.0%`, tool **`6/6 (100.0%)`**, code `3/4` vs `3/4` direct | 59-turn truncated file -> `INCOMPLETE` (exit 2) | `evidence_w5_gates/g5_live_v3.json`, `g5_neg_59t_v3.json` |
| **G6 Overflow** | **PASS** | Real `56,134`+`256` token prompt -> default **`400 context_limit_exceeded`** (`reached_engine: false`); `--allow-compaction` -> **`200`**, `compactions_recorded: 1`, `31,669` tokens, **`PIN_G6=OMEGA-900` echoed verbatim** | Guard off -> `200`, `reached_engine: true` -> `FAIL` | `evidence_w5_gates/g6_live.json`, `g6_neg_guard_off.json` |
| **G7 Soak** | **PASS** | 10-min pilot (`764.5 s`, `3` cycles, drift `+8.03%`, VRAM `5,403.9 MiB`, commit min `4.06 GB`, `7` sensors); 2-hour soak (`7,371.0 s`, `31` cycles, **`530` turns** raw sum, drift **`-0.61%`**, page faults `4,636.24/s`, commit min **`3.41 GB`**, `7/7` pilot sensors, `0` crashes/leftovers) | Killed child `llama-server` PID -> `/health 503 engine_alive: false` in `0.0 s` -> `FAIL` | `evidence_w5_gates/g7_pilot_summary.json`, `g7_neg_kill_engine.json`, `g7_soak_summary.json` |
| **G8 Install** | **PASS** | Fresh isolated `pipx install git+https://github.com/sumitsaini03/LeanLLM.git@v0.1.0-rc2` outside repo: offline/live `doctor`, printed token once, streamed chat (`"RC2 is live."`, `finish_reason: "stop"`), 7/7 web assets `200` (0 CDN), `/api/kpis` `41b7651d5e712be3`, 9/9 SHA-256s verified | `63618fc` -> `FAIL` (`missing_web_files(7)`, `missing_frozen_v010`, font/KPI `404`, no printed token) | `evidence_w5_gates/g8_rc2/g8_evidence.json`, `g8_rc1/g8_neg_63618fc.json` |

---

## 5. W4 Tuning Summary (`D:\leanllm-logs\evidence_w4_tuning_v2\w4_summary.json`)

24 runs (3 alternating A/B pairs × 4 experiments, 22 turns, `21,243–22,501` real tokens, 0 rereads, VRAM `<= 4,434.3 MiB`, commit min `5.18–5.51 GB`, 0 truncations), combined run (`22,191` real tokens, `3/3` code, `3/3` tool, `0` trunc, `4,453.6 MiB` VRAM):
- **T1 (`-cram` 512 vs 0):** **`cram 0`** won (P95 `11,264.0` vs `12,578.3 ms`, decode `16.34` vs `16.05 t/s`).
- **T2 (reasoning preserve off vs on):** **`preserve_on`** won (`cache_n` `11,286.3` vs `11,197.0`, VRAM `4,421.0 MiB`).
- **T3 (budget 256 vs 1024, `code_max_tokens = budget + 1024`):** **`budget 256`** won (code `9/9` vs `8/9`).
- **T4 (`top-k` 0 vs 20):** **`top_k=20`** won (cache `11,294.6` vs `11,225.8`, decode `15.93` vs `15.81 t/s`; note median P95 was `15,758.7` vs `12,646.1 ms`).
- **T5 (`-cms 2048`):** `UNTESTED` (not triggered — `0` `cache_n` drops, max continuing `prompt_n = 2,471`).

---

## 6. `UNTESTED`, `BLOCKED`, and Remaining Risks

- **`UNTESTED`:**
  - Live remote vLLM / Kaggle OpenAI-compatible provider (no endpoint supplied; contract verified against local stubs only).
  - T5 `-cms 2048` (not triggered by W4 logs).
- **`BLOCKED`:** None.
- **Known limits & risks:**
  1. **2-hour soak peak VRAM:** reached **`5,757.2 MiB`** (0 OOM/crashes, under 6,144 MiB hardware limit, above T2's 5,600 MiB tuning target margin).
  2. **Historic git paths (accepted to preserve history):** `0` real secrets and `0` non-noreply emails across all commits; 6 historic personal-path hits already removed from `HEAD` remain in pre-fix commits `63618fc` (`run_phase2_all.ps1`, `run_release_gates_tomorrow.ps1`) and `84ee873` (`docs/swarm/HANDOFF.md`).
  3. **W4 tuning logs:** `run_phase2_tuning.py` pre-`b534daa` did not write `--lora` into stderr logs or `lora_enabled` into experiment JSONs; fixed in `b534daa` for future runs.
  4. **Windows `setuptools>=77` deprecation:** `project.license` TOML table warning is non-blocking until Feb 2027.
  5. **W3 minor note:** `GET /health` reports `context_limit: null` on auth-protected `llama.cpp b13604` until the first authenticated turn populates the cache (unauthenticated `/health` intentionally never sends the engine key outbound).
  6. **Untracked local `benchmarks/`:** created by pytest default auto-mount of `DashboardTelemetryStore`; kept untouched locally.
