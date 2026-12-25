# LeanLLM v0.1.0 Swarm Handoff

- **Repo:** `D:\leanllm-logs\LeanLLM` (branch `feat/accurate-telemetry-and-perf`)
- **Baseline commit:** `63618fc` (88/88 tests passed; all earlier PASSes invalidated, restarted from zero)
- **Current code commit:** `ec02ea0` (W2 complete; 150/150 tests passing; wheel 40 entries, `MISSING: []`)
- **Current wave:** **W2 Complete + W5 Non-GPU Preflight Done — waiting on Law 8 approvals to start W3 Live Smoke**
- **Remote:** `https://github.com/sumitsaini03/LeanLLM` (public, Apache-2.0)

## Wave Status

| Wave | Status | Summary | Evidence / Commits |
|---|---|---|---|
| W1 Contracts | PASS | Route/auth matrix, dashboard mount interface, proxy/context/metrics, token/frozen/`config_hash`/evidence/packaging/lifecycle contracts merged | `cdf4d12`, `641dc32`, `d5a2af4` |
| W2 Fixes | PASS | D1-D17 fixed across 4 isolated branches, fail-first verified on archived `63618fc` by `@verify-code`, merged cleanly; 150/150 pytest green; wheel verified (40 entries, `MISSING: []`) | `e9e1b22`, `5877f18`, `4db7c26`, `ead74ea` |
| W3 Smoke | BLOCKED (approval) | Needs `D:\leanllm-logs\LeanLLM\.venv` + `uvicorn[standard]`, `nvidia-ml-py`, `websockets` to launch live gateway for J1-J5 | Awaiting Law 8 approval |
| W4 Tune and freeze | UNTESTED | 20-24 turn >=20K session, 3 alternating A/B pairs (T1-T4, optional T5), freeze combined config | Pending W3 |
| W5 Gates | IN_PROGRESS (preflight done) | Non-GPU G1-G6 preflight + negative controls + G4 full-history scan complete in `D:\leanllm-logs\evidence_pre_freeze\preflight_summary.json` | Live G2/G3/G5/G6/G7/G8 pending W3+W4 |
| W6 Ship | UNTESTED | Approval-gated push/tag/RC/G8/merge/v0.1.0 release | Pending W5 |

## Non-GPU Preflight Summary (`D:\leanllm-logs\evidence_pre_freeze\preflight_summary.json`)

| Gate | Preflight | Negative Control | Live / Remote | Key Evidence |
|---|---|---|---|---|
| G1 | PASS | PASS (`neg_g1` D16 revert -> exit 1 FAIL) | Remote CI: UNTESTED (unpushed) | 150/150 pytest, D1-D17 mapped, wheel 40 entries, outside-repo `read_web_asset` OK |
| G2 | PASS | PASS (dropped tool call -> FAIL) | live llama.cpp / Ollama / remote: UNTESTED | Fake OpenAI (`/v1` & root + 429 `Retry-After: 9`), fake Ollama (default NDJSON + `/api/ps` 32768), fake llama.cpp (`/apply-template`+`/tokenize`) |
| G3 | PASS | PASS (+50 ms delay -> P95 `63.6087 ms` FAIL) | live decode parity: UNTESTED | 50 turns `ASGITransport`: P50 `3.4718 ms`, P95 `4.2222 ms` (NR `4.2851 ms`), max `10.2249 ms` |
| G4 | FAIL (historic paths) | PASS (`neg_g4_repo` synthetic `sk-` -> FAIL) | n/a | Route matrix 33/33 PASS; 0 real secrets, 0 non-noreply emails across all 50 commits; 6 historic personal-path hits in `63618fc` & `84ee873` (removed in HEAD) |
| G5 eval | PASS | PASS (5/5 neg cases matched) | live 60t G5: UNTESTED | PASS/0, 59t INCOMPLETE/2, 0 tools FAIL/1 (`N/A`), no baseline INCOMPLETE/2, 2/4 vs 4/4 FAIL/1, hash mismatch FAIL/1 |
| G6 | PASS | PASS (guard-off -> FAIL) | live >32K G6: UNTESTED | Real prompt `36190` > 32768; default `400` (`reached_engine: false`); compaction `200` (`36190 -> 31766`, `PIN_G6=OMEGA-900` preserved) |
| G7 / G8 | UNTESTED | n/a | UNTESTED | Pending `.venv`/`uvicorn`, live GPU, push/tag `v0.1.0-rc1`, `pipx` |

## G4 Exact Historic Path Findings (`g4_history_hits_redacted.json`)

- **Real secrets / API keys:** 0 in HEAD, 0 in history (1 test assertion literal `Bearer engine-secret-key` in `server/tests/test_adapters_and_security.py:82`, commit `a608d85d8416`).
- **Non-noreply emails:** 0 in HEAD, 0 in history.
- **Historic personal paths (already removed from HEAD, 6 hits):**
  - `63618fc8cd1a` `scripts/run_phase2_all.ps1`: `C:\Users\<USER>` + `Desktop\LEAN-LLM -6GB` (2 hits)
  - `63618fc8cd1a` `scripts/run_release_gates_tomorrow.ps1`: `C:\Users\<USER>` + `Desktop\LEAN-LLM -6GB` (2 hits)
  - `84ee873bf05c` `docs/swarm/HANDOFF.md`: `C:\Users\<USER>` (2 hits)
- **Other HEAD notes:** 18 non-secret `D:\leanllm-logs` references (`docs/swarm/*`, `scripts/freeze_config.py`, tests); negative-assertion regexes in tests; `desktop/tablet` in `DESIGN.md`. History NOT rewritten.

## Pending User Approvals (Law 8)

1. Create clean venv `D:\leanllm-logs\LeanLLM\.venv` and install LeanLLM dependencies (`fastapi`, `uvicorn[standard]`, `httpx`, `psutil`, `nvidia-ml-py`, `websockets`, `pytest`) + install `pipx` for G8.
2. Decide on the 6 historic personal-path hits in `63618fc` & `84ee873` (document & leave history intact vs rewrite history before release).
3. Decide whether to clean up untracked `benchmarks/` directory (created by pytest auto-mount of `DashboardTelemetryStore`).

## Next Action

Once `.venv` + `uvicorn` (+ optional `pipx`) are approved, install them in `D:\leanllm-logs\LeanLLM\.venv`, spawn `@bench` for W3 live smoke (J1-J5 on llama.cpp b13604 + Ollama 0.40.2 + dashboard), verify with `@verify-evidence`, then proceed to W4 tuning/freeze and W5 full live gates (G1-G8).
