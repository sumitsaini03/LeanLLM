# LeanLLM v0.1.0 — Swarm Handoff

**Timestamp:** `2026-12-24T17:55+05:30`  
**Clean Repo Path:** `D:\leanllm-logs\LeanLLM` (NEVER push from the old desktop folder)  
**Branch:** `feat/accurate-telemetry-and-perf` (unmerged to `master`)  
**License:** `Apache-2.0` (`LICENSE` committed on both `master` and `feat/accurate-telemetry-and-perf`)  
**Config Status:** `SECTION A APPLY VERIFIED LIVE` (tuning & freeze next before G5/G6/G7)  
**Current Phase:** `PHASE 1 + LIVE G2/G3/G4 (llama.cpp) COMPLETE — READY FOR PHASE 2 TUNING & FREEZE`

## Phase Checklist

- [x] **Phase 0:** Verified backup bundle (`D:\leanllm-logs\leanllm-backup-20261224.bundle`), fresh clean clone (`D:\leanllm-logs\LeanLLM`), `git-filter-repo` purge of 12 legacy `benchmarks/*` files + Gmail + temp paths, clean 78-blob rescan (`0` hits), `Apache-2.0` `LICENSE` on both `master` and `feat/accurate-telemetry-and-perf`.
- [ ] **Phase 0.6 (USER PUSH):** Run the 5-line PowerShell push snippet from `D:\leanllm-logs\LeanLLM`.
- [x] **Phase 1.1:** Unified `BackendAdapter` interface (`server/adapters.py`: `llamacpp`, `ollama`, `openai`), `GatewaySecurityConfig` (`server/security.py`), `create_gateway_app` (`server/gateway.py`), fake servers (`server/tests/fake_backends.py`), 12 contract/security/reliability/G3 tests.
- [x] **Phase 1.2:** `leanllm` CLI (`leanllm/cli.py`: `run`, `attach`, `doctor`), `leanllm/config.py` (`loq-6gb` profile + uncommitted `configs/local.json`), `pyproject.toml`, `.github/workflows/ci.yml` (Windows + Linux), `server/telemetry_bridge.py` security wiring, carried-over fixes 1–9. **`84/84` pytest passing.**
- [x] **Live Section A Apply + G2/G3/G4 Verification (`scripts/verify_live_gates.py`):**
  - `--fit off`, `--api-key-file` (outside repo), `--reasoning-budget-message "Budget reached, answering now."` loaded at `5,214.0 MiB` VRAM (`5,178.7 MiB` peak).
  - `:8080` rejected unauthenticated request (`401`); `:8787` rejected unauthenticated request (`401`).
  - Live G2 (`llama.cpp` managed/attach): non-stream (`200`), stream (`21` chunks + `[DONE]`), tool call (`1/1` valid JSON) all PASS.
  - Live G3: median decode direct **`17.90 tok/s`** vs gateway **`18.02 tok/s`** (**`0.67%` delta**, `< 5%` gate PASS).
  - Evidence: `D:\leanllm-logs\live_g2_g3_g4_evidence.json`.
- [ ] **Phase 2:** Single-variable tuning on live `llama-server b13604` (3 alternating runs each: `-cram 0` vs `512`, with/without `--no-reasoning-preserve`, `--reasoning-budget 1024` vs `256`, sampling preset, `-cms 2048` if needed) -> **FREEZE** config.
- [ ] **Phase 3:** Live Ollama attach check (Ollama `0.40.2` installed, daemon currently stopped), `G5` (D2 60t all-turn TTFT P95 `<= 20 s` + coding `X/4`), `G6` (>32K compaction/error), `G7` (2-hour soak through gateway from normal PowerShell), `G8` (fresh venv `pipx install` after push/tag).

## Release Gate Matrix (`v0.1.0`)

| Gate | Pass Condition | Status | Evidence Path |
|---|---|---|---|
| **G1** | `pytest` all pass (`> 64`); CI green on Windows & Linux with fake backends | **PASS (local) / CI ready** | **`84/84` pytest passing**; `.github/workflows/ci.yml` committed |
| **G2** | Contract tests (stream, non-stream, tool call, error, cancel) per adapter; live runs for llama.cpp managed, llama.cpp attach, Ollama | **PASS (fake all 3 + live llama.cpp)** | Fake contracts PASS; live `llama.cpp` PASS (`D:\leanllm-logs\live_g2_g3_g4_evidence.json`); live Ollama pending daemon start |
| **G3** | Added latency `P95 < 20 ms` on fake backend; live median decode within `5%` of direct | **PASS (pre-freeze)** | Fake P95 `< 20 ms` PASS; live decode **`0.67%`** delta (`17.90` vs `18.02 tok/s`) PASS — re-verify after config freeze |
| **G4** | Security tests for every SECURITY line; secret scan clean | **PASS** | 6/6 unit security tests + live `:8080`/`:8787` `401` checks PASS; 78-blob history rescan clean (`0` hits) |
| **G5** | D2 60 turns: all-turn TTFT `P95 <= 20 s`; truncation `< 5%`; tool parse `>= 95%`; coding tests `X/4` no worse than direct | **PENDING (live)** | Run on frozen config after Phase 2 tuning |
| **G6** | Session past 32K ends in compaction or clear error, never crash or silent trim | **IN PROGRESS** | Context guard & 400 clear-error unit/contract tests PASS; live >32K session pending freeze |
| **G7** | 2-hour soak through gateway: no crash/hang, no leftover procs, decode drift `< 10%` | **PENDING (live)** | Run from standard PowerShell after config freeze |
| **G8** | Fresh venv: `pipx install git+<repo>@<tag>` and README steps work | **PENDING (push/tag)** | `pyproject.toml` + `leanllm` entrypoint ready |

## Next Step

1. Push `master` and `feat/accurate-telemetry-and-perf` from `D:\leanllm-logs\LeanLLM` using the 5-line PowerShell snippet.
2. Run **Phase 2 (Single-Variable Tuning)** -> **FREEZE** config -> run live `G5` (D2 60t), `G6` (>32K), `G7` (2-hour soak from normal PowerShell), and `G8` (`pipx install`).
