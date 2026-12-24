# LeanLLM v0.1.0 — Swarm Handoff

**Timestamp:** `2026-12-24T18:10+05:30`  
**Clean Repo Path:** `D:\leanllm-logs\LeanLLM` (NEVER push from the old desktop folder)  
**Branch:** `feat/accurate-telemetry-and-perf` (unmerged to `master`)  
**License:** `Apache-2.0` (`LICENSE` committed on both `master` and `feat/accurate-telemetry-and-perf`)  
**Config Status:** `ARCHITECTURE & ALL PHASE SCRIPTS COMPLETE — READY FOR TOMORROW'S LIVE RUN`

## Built & Ready Architecture (All Phases)

- [x] **Phase 0 (Secure the Code):** Verified backup bundle (`D:\leanllm-logs\leanllm-backup-20261224.bundle`), fresh clean clone (`D:\leanllm-logs\LeanLLM`), `git-filter-repo` purge of 12 legacy `benchmarks/*` files + Gmail + temp paths, clean 78-blob rescan (`0` hits), `Apache-2.0` `LICENSE` on both `master` and `feat/accurate-telemetry-and-perf`.
- [x] **Phase 1 (Interface, Gateway, Dashboard, Security, CLI, CI, Fixes 1–9):**
  - `server/adapters.py`: Unified `BackendAdapter` + `BackendCapabilities` (`llamacpp`, `ollama`, `openai`), truthful `MetricValue` (`N/A` + reason), `evaluate_context_guard`, `check_ollama_context_length`, `inspect_chat_response_reliability`.
  - `server/security.py`: Loopback-default bind, non-loopback token refusal, `/v1/*` caller token auth, `Host`/`Origin` check, loopback-only credential-free Ollama pass-through, outside-repo `--api-key-file`, prompt/reply redaction.
  - `server/gateway.py`: Unified gateway with `/` dashboard + static assets + `/api/metrics/live` (live-only, never stale/mixed, estimates hidden by default) + opt-in logged compaction + `/v1/*` + Ollama `/api/*`.
  - `server/telemetry_bridge.py`: Wired caller auth (`401`), Host/Origin checks (`403`), and `LEANLLM_API_KEY_FILE`.
  - `leanllm/cli.py`, `leanllm/config.py`, `pyproject.toml`: `leanllm run`, `leanllm attach`, `leanllm doctor`, `loq-6gb` profile, uncommitted `configs/local.json`.
  - `.github/workflows/ci.yml`: Windows + Linux CI matrix.
  - Carried-over fixes 1–9 (`server/metrics_core.py`, `scripts/run_soak_2h.py`, `scripts/engine_guard.py`).
- [x] **Phase 2 & 3 Turnkey Scripts (Ready for Tomorrow in Antigravity):**
  - `scripts/run_phase2_tuning.py` & `scripts/run_phase2_all.ps1`: Single-variable alternating A/B tuning (`T1–T4`, 3 pairs each).
  - `leanllm/freeze.py` & `scripts/freeze_config.py`: Deterministic winner selection -> `configs/frozen_v010.json` with SHA-256 `config_hash` + stale-gate invalidation (`G3, G5, G6, G7`).
  - `scripts/verify_live_gates.py`: Live `G2 (llama.cpp)` + `G3` + `G4` (already verified passing once: `5,178.7 MiB` peak VRAM, `:8080`/`:8787` `401`, `0.67%` decode delta).
  - `scripts/run_gate_checks.py`: Turnkey `G2 (Ollama)` & `G6 (>32K overflow/compaction)` runner (supports live + `--fake-backend`).
  - `scripts/evaluate_g5_d2.py`: Strict `G5 (D2 60t)` evaluator (`INCOMPLETE` under 60t, all-turn TTFT `<= 20 s`, trunc `< 5%`, tool `>= 95%`, coding `X/4`).
  - `scripts/run_release_gates_tomorrow.ps1`: Single-command master runner for tomorrow.
- [x] **Tests (`88` total tests across 4 test files):**
  - `server/tests/test_adapters_and_security.py` (12 tests)
  - `server/tests/test_v010_architecture_and_gates.py` (4 integration tests: dashboard + live metrics, freeze + stale-gate invalidation, G2 Ollama + G6 >32K, G5 evaluator)
  - `scripts/tests/test_v010_fixes_and_cli.py` (8 tests)
  - Existing 64 tests (`server/tests/test_metrics_core.py`, `test_telemetry_bridge.py`, `scripts/tests/test_harness.py`, `test_stability.py`).

## Tomorrow's Run Order (in Normal PowerShell inside `D:\leanllm-logs\LeanLLM`)

1. Commit today's final architecture files & push `master` then `feat/accurate-telemetry-and-perf`.
2. Run `pytest server/tests/ scripts/tests/ -v` (verifies all `88/88` pass).
3. Run `.\scripts\run_release_gates_tomorrow.ps1` (Phase 2 tuning -> freeze -> live G2/G3/G4/G6 -> pilot + 2-hour G7 soak).
4. Run D2 60-turn session on frozen config and verify with `scripts/evaluate_g5_d2.py`.
5. Tag `v0.1.0` and verify Gate G8 (`pipx install git+<repo>@v0.1.0` in fresh venv).
