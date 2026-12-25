# LeanLLM v0.1.0 Swarm Handoff

- **Repo:** `D:\leanllm-logs\LeanLLM` (branch `feat/accurate-telemetry-and-perf`)
- **Baseline commit:** `63618fc` (88/88 tests passed; all earlier PASSes invalidated, restarted from zero)
- **Current commit:** `27bd5f8` (+ pending W3-BUG-1 & W3-BUG-2 tiny patches)
- **Current wave:** **W3 Smoke PASS → fixing W3-BUG-1 & W3-BUG-2 → W4 Tune & Freeze**
- **Remote:** `https://github.com/sumitsaini03/LeanLLM` (public, Apache-2.0)

## Wave Status

| Wave | Status | Summary | Evidence / Commits |
|---|---|---|---|
| W1 Contracts | PASS | Route/auth, dashboard mount, proxy/context/metrics, token/frozen/evidence/packaging/lifecycle contracts merged | `cdf4d12`, `641dc32`, `d5a2af4` |
| W2 Fixes | PASS | D1-D17 fixed across 4 branches, fail-first verified on archived `63618fc`, 150/150 pytest green, wheel 40 entries `MISSING: []` | `e9e1b22`, `5877f18`, `4db7c26`, `ead74ea` |
| W3 Smoke | PASS | J1 (`leanllm run`+b13604), J2 (`attach llamacpp`), J3 (`attach ollama` 0.40.2 `smollm2:135m`), J4 (local OpenAI stub `/v1` & root), J5 (live dashboard HTTP + 904 WS frames) all PASS; 45/45 artifact SHA-256s verified; 0 leaks; ports free | `D:\leanllm-logs\evidence_w3_smoke\smoke_summary.json` (`2b6156a4...`) |
| W3-BUG fixes | IN_PROGRESS | `W3-BUG-1` (`leanllm/cli.py:203` doctor `/props` auth) & `W3-BUG-2` (`server/dashboard_api.py:1718,2168` `engine_online` vs `engine_alive`) | Pending `@verify-code` |
| W4 Tune and freeze | UNTESTED | 20-24t >=20K session, 3 alternating A/B pairs (T1-T4, optional T5), combined run, freeze `configs/frozen_v010.json` | Next after W3-BUG fixes |
| W5 Gates | IN_PROGRESS (preflight done) | Non-GPU G1-G6 preflight in `D:\leanllm-logs\evidence_pre_freeze\preflight_summary.json`; live G2/G3/G5/G6/G7/G8 pending W4 freeze | G4 historic path decision: keep history intact, document 6 removed hits (`63618fc`, `84ee873`) |
| W6 Ship | UNTESTED | Approval-gated push/tag/RC/G8/merge/v0.1.0 release | Pending W5 |

## Verified Live Engine Contracts (W3)

- **llama.cpp b13604 (`eab7ba7ff`):** `/props`, `/apply-template`, and `/tokenize` ALL require auth (`401` unauth / `200` auth). `/props` exposes `default_generation_settings.n_ctx=32768`, `total_slots=1`, `chat_template_caps.supports_tools=true`. `/apply-template` ACCEPTS `tools` and returns `["prompt"]`. `/tokenize` returns `["tokens"]` (173 vs usage 176).
- **Ollama 0.40.2 (`smollm2:135m`):** `/api/ps` returns `context_length: 8192`, `runner: "llamacpp"`. `/api/show` (actual model name) returns `model_info["llama.context_length"]: 8192`. Default-streaming `/api/chat` and `/api/generate` return `200 application/x-ndjson`.
- **Environment:** `D:\leanllm-logs\LeanLLM\.venv` created (`uvicorn==0.58.0`, `fastapi==0.168.4`, `httpx==0.29.0`, `psutil==7.2.2`, `nvidia-ml-py==13.620.70`, `websockets==17.4`, `pytest==9.2.0`, `pipx==1.22.0`).

## User Decisions Recorded (Law 8)

- Approved creating `D:\leanllm-logs\LeanLLM\.venv` with deps + `pipx`.
- Leave git history intact; document 6 already-removed historic personal-path hits (`63618fc`, `84ee873`) in `docs/swarm/final_report.md`.
- Leave untracked `benchmarks/` untouched.

## Quota Note

- Shared model pool hit 15% remaining at `2026-12-25T03:47Z` (resets `2026-12-25T07:41:12Z`). Keep turns lean and batched.

## Next Action

Merge `W3-BUG-1` and `W3-BUG-2` after `@verify-code` PASS, then dispatch W4 tuning & freeze to `@bench` (single background script execution covering T1-T4 alternating A/B pairs + combined run + `freeze_config.py` -> `configs/frozen_v010.json`).
