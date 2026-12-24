# LeanLLM v0.1.0 — Swarm Handoff

**Timestamp:** `2026-12-24T17:38+05:30`  
**Clean Repo Path:** `D:\leanllm-logs\LeanLLM` (NEVER push from the old desktop folder)  
**Branch:** `feat/accurate-telemetry-and-perf` (unmerged to `master`)  
**License:** `Apache-2.0` (`LICENSE` committed on both `master` and `feat/accurate-telemetry-and-perf`)  
**Config Status:** `UNFROZEN` (Phase 1 interface committed; CLI + carried-over fixes + tuning next)  
**Current Phase:** `PHASE 1 — INTERFACE & SECURITY FOUNDATION COMMITTED`

## Phase Checklist

- [x] **Phase 0.1:** Full backup bundle verified at `D:\leanllm-logs\leanllm-backup-20261224.bundle` (11 refs).
- [x] **Phase 0.2:** Fresh independent clone created on `D:` at `D:\leanllm-logs\LeanLLM` with both `master` and `feat/accurate-telemetry-and-perf`.
- [x] **Phase 0.3:** `git-filter-repo` purged all 12 legacy `benchmarks/*` files (`eval_runs.jsonl`, `results.csv`, `turns_v2.jsonl`, `benchmarks/runs/`) from EVERY commit, scrubbed personal email and temp paths, and rewrote author+committer everywhere to `Sumit Saini <219871794+sumitsaini03@users.noreply.github.com>`.
- [x] **Phase 0.4:** Exhaustive 78-blob / 24-commit history rescan passed with **0** hits (`gmail_or_dtu=0`, `win_users_path=0`, `api_key_or_secret=0`, `banned_paths=0`).
- [x] **Phase 0.5:** `Apache-2.0` `LICENSE` added to both `master` and `feat/accurate-telemetry-and-perf`.
- [ ] **Phase 0.6 (USER PUSH):** Run the 4-line PowerShell push snippet from `D:\leanllm-logs\LeanLLM` (sandbox policy blocks `.git/config` writes and remote GitHub URLs).
- [x] **Phase 1.1:** Unified `BackendAdapter` interface (`server/adapters.py`: `llamacpp`, `ollama`, `openai`), `GatewaySecurityConfig` (`server/security.py`), `create_gateway_app` (`server/gateway.py`), fake servers (`server/tests/fake_backends.py`), and 12 contract/security/reliability/G3 tests (`76/76` pytest passing).
- [ ] **Phase 1.2:** CLI (`leanllm run`, `leanllm attach`, `leanllm doctor`), `pyproject.toml` packaging, wire `server/security.py` into `server/telemetry_bridge.py`, uncommitted `configs/local.json`, and carried-over fixes 1–9 (coding-test execution, all-turn TTFT gate test, expanded fingerprint, soak null/duration/headroom abort, `engine_guard` startup/action logging).
- [ ] **Phase 2:** Single-variable tuning (3 alternating runs each) -> **FREEZE** config.
- [ ] **Phase 3:** Release Gates `G1–G8`.

## Release Gate Matrix (`v0.1.0`)

| Gate | Pass Condition | Status | Evidence Path |
|---|---|---|---|
| **G1** | `pytest` all pass (`> 64`); CI green on Windows & Linux with fake backends | **IN PROGRESS** | `76/76` pytest passing locally (`server/tests/`, `scripts/tests/`); GitHub Actions CI pending |
| **G2** | Contract tests (stream, non-stream, tool call, error, cancel) per adapter; live runs for llama.cpp managed, llama.cpp attach, Ollama | **IN PROGRESS** | Fake-backend contracts passing for all 3 adapters in `server/tests/test_adapters_and_security.py`; live runs pending |
| **G3** | Added latency `P95 < 20 ms` on fake backend; live median decode within `5%` of direct | **IN PROGRESS** | Fake-backend P95 `< 20 ms` PASS (`test_g3_gateway_added_latency_p95_under_20ms_on_fake_backend`); live run pending |
| **G4** | Security tests for every SECURITY line; secret scan clean | **PASS (local)** | 6/6 security tests passing in `server/tests/test_adapters_and_security.py`; full history rescan clean (0 hits) |
| **G5** | D2 60 turns: all-turn TTFT `P95 <= 20 s`; truncation `< 5%`; tool parse `>= 95%`; coding tests `X/4` no worse than direct | **PENDING** | `D2 v3` = `INCOMPLETE` (`22/60`); `D2 v1` = `old config` |
| **G6** | Session past 32K ends in compaction or clear error, never crash or silent trim | **IN PROGRESS** | Gateway context-guard unit/contract tests passing; live >32K session pending |
| **G7** | 2-hour soak through gateway: no crash/hang, no leftover procs, decode drift `< 10%` | **PENDING** | Run after config freeze |
| **G8** | Fresh venv: `pipx install git+<repo>@<tag>` and README steps work | **PENDING** | Requires `pyproject.toml` + tagged push |

## Next Step

1. User runs the 4-line push commands from `D:\leanllm-logs\LeanLLM` to push `master` then `feat/accurate-telemetry-and-perf` to GitHub.
2. Continue Phase 1.2 in `D:\leanllm-logs\LeanLLM`: `leanllm` CLI (`run`, `attach`, `doctor`), `pyproject.toml`, `telemetry_bridge.py` security wiring, GitHub Actions CI (Windows + Linux), and carried-over fixes 1–9.
