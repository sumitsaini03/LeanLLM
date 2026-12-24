# LeanLLM v0.1.0 — Swarm Handoff

**Timestamp:** `2026-12-24T17:50+05:30`  
**Clean Repo Path:** `D:\leanllm-logs\LeanLLM` (NEVER push from the old desktop folder)  
**Branch:** `feat/accurate-telemetry-and-perf` (unmerged to `master`)  
**License:** `Apache-2.0` (`LICENSE` committed on both `master` and `feat/accurate-telemetry-and-perf`)  
**Config Status:** `UNFROZEN` (Phase 1 complete; single-variable tuning & live hardware gates G2/G3/G5/G6/G7 next)  
**Current Phase:** `PHASE 1 COMPLETE — READY FOR PHASE 2 (LIVE TUNING & FREEZE)`

## Phase Checklist

- [x] **Phase 0:** Verified backup bundle (`D:\leanllm-logs\leanllm-backup-20261224.bundle`), fresh clean clone (`D:\leanllm-logs\LeanLLM`), `git-filter-repo` purge of 12 legacy `benchmarks/*` files + Gmail + temp paths, clean 78-blob rescan (`0` hits), `Apache-2.0` `LICENSE` on both `master` and `feat/accurate-telemetry-and-perf`.
- [ ] **Phase 0.6 (USER PUSH):** Run the 5-line PowerShell push snippet from `D:\leanllm-logs\LeanLLM`.
- [x] **Phase 1.1:** Unified `BackendAdapter` interface (`server/adapters.py`: `llamacpp`, `ollama`, `openai`), `GatewaySecurityConfig` (`server/security.py`), `create_gateway_app` (`server/gateway.py`), fake servers (`server/tests/fake_backends.py`), 12 contract/security/reliability/G3 tests.
- [x] **Phase 1.2:** `leanllm` CLI (`leanllm/cli.py`: `run`, `attach`, `doctor`), `leanllm/config.py` (`loq-6gb` profile + uncommitted `configs/local.json` loader), `pyproject.toml`, `.github/workflows/ci.yml` (Windows + Linux), `server/telemetry_bridge.py` security wiring (`401` without caller token, Host/Origin checks, `--api-key-file` outside repo), and carried-over fixes 1–9 (`server/metrics_core.py`, `scripts/run_soak_2h.py`, `scripts/engine_guard.py`, `scripts/tests/test_v010_fixes_and_cli.py`). **`84/84` pytest passing.**
- [ ] **Phase 2:** Single-variable tuning on live `llama-server b13604` (3 alternating runs each: `-cram 0` vs `512`, with/without `--no-reasoning-preserve`, `--reasoning-budget 1024` vs `256`, sampling preset, `-cms 2048` if needed) -> **FREEZE** config.
- [ ] **Phase 3:** Live Release Gates (`G2` live llama.cpp managed + attach + Ollama, `G3` live decode within 5% of direct, `G5` D2 60t all-turn TTFT P95 `<= 20 s` + coding `X/4`, `G6` >32K compaction/error, `G7` 2-hour soak through gateway, `G8` fresh venv `pipx install`).

## Release Gate Matrix (`v0.1.0`)

| Gate | Pass Condition | Status | Evidence Path |
|---|---|---|---|
| **G1** | `pytest` all pass (`> 64`); CI green on Windows & Linux with fake backends | **PASS (local) / CI ready** | **`84/84` pytest passing** (`8.35 s`); `.github/workflows/ci.yml` committed |
| **G2** | Contract tests (stream, non-stream, tool call, error, cancel) per adapter; live runs for llama.cpp managed, llama.cpp attach, Ollama | **IN PROGRESS** | All 3 fake-backend contracts PASS (`server/tests/test_adapters_and_security.py`); live runs pending |
| **G3** | Added latency `P95 < 20 ms` on fake backend; live median decode within `5%` of direct | **IN PROGRESS** | Fake-backend P95 `< 20 ms` PASS; live decode comparison pending freeze |
| **G4** | Security tests for every SECURITY line; secret scan clean | **PASS** | 6/6 gateway + bridge security tests PASS; 78-blob history rescan clean (`0` hits) |
| **G5** | D2 60 turns: all-turn TTFT `P95 <= 20 s`; truncation `< 5%`; tool parse `>= 95%`; coding tests `X/4` no worse than direct | **PENDING (live)** | All-turn TTFT gate & coding-test execution unit-tested; live D2 60t pending freeze |
| **G6** | Session past 32K ends in compaction or clear error, never crash or silent trim | **IN PROGRESS** | Context guard & 400 clear-error unit/contract tests PASS; live >32K session pending |
| **G7** | 2-hour soak through gateway: no crash/hang, no leftover procs, decode drift `< 10%` | **PENDING (live)** | Null-field/short-duration fail + `<2 GB` commit abort + `guard_start` unit-tested; live 2h soak pending freeze |
| **G8** | Fresh venv: `pipx install git+<repo>@<tag>` and README steps work | **PENDING (push/tag)** | `pyproject.toml` + `leanllm` entrypoint ready |

## Next Step

1. Create uncommitted `configs/local.json` in `D:\leanllm-logs\LeanLLM` pointing to local `D:\models\qwen4-uncensored\...`, `D:\engines\llama-cpp-cuda\llama-server.exe`, and `D:\leanllm-logs\engine.key`.
2. Start **Phase 2 (Single-Variable Tuning)** on live `llama-server b13604` -> **FREEZE** config -> run live gates `G2`, `G3`, `G5`, `G6`, `G7`.
