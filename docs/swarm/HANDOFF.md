# LeanLLM v0.1.0 — Swarm Handoff

**Timestamp:** `2026-12-24T17:16+05:30`  
**Branch:** `feat/accurate-telemetry-and-perf` (unmerged to `master`)  
**Config Status:** `UNFROZEN` (awaiting Phase 1 interface, carried-over fixes 1–9, and single-variable tuning)  
**Current Phase:** `PHASE 0 — SECURE THE CODE` (complete locally; **STOPPED** awaiting user approval before first public push)

## Phase Checklist

- [x] **Phase 0.1:** Audit `D2 v3` (`22/60` turns -> labelled **`INCOMPLETE`**), confirm `0` stray engine/bridge/soak processes running.
- [x] **Phase 0.2:** Check `git remote -v` (currently **empty**; target `https://github.com/sumitsaini03/LeanLLM`).
- [x] **Phase 0.3:** Update `.gitignore` (models, logs, `.env`, key files, local config, venv, raw run dumps, IDE/agent scratch, `.bundle`).
- [x] **Phase 0.4:** Scan working tree AND full git history for keys, tokens, `C:\Users\...` paths, and personal data; sanitize `docs/swarm/STATUS.md` and `docs/swarm/final_report.md`.
- [x] **Phase 0.5:** Commit current work and write full git bundle backup to `D:\leanllm-logs\leanllm-backup-20261224.bundle`.
- [ ] **Phase 0.6 (USER GATE):** Present files to be pushed, scan results, remote setup, history-rewrite question, and license choice (`MIT` vs `Apache-2.0`). **Do not push until user OK.**
- [ ] **Phase 1:** Define unified backend adapter interface (`llamacpp | ollama | openai`) with capability flags + fake servers for tests; CLI (`leanllm run`, `leanllm attach`, `leanllm doctor`); security hardening (`:8787` gateway token, Host/Origin, loopback default, `--api-key-file`); carried-over fixes 1–9.
- [ ] **Phase 2:** Single-variable tuning (3 alternating runs each) -> **FREEZE** config.
- [ ] **Phase 3:** Execute & verify Release Gates `G1–G8`.

## Release Gate Matrix (`v0.1.0`)

| Gate | Pass Condition | Status | Evidence Path |
|---|---|---|---|
| **G1** | `pytest` all pass (`> 64`); CI green on Windows & Linux with fake backends | `IN PROGRESS` | Pre-Phase 1 baseline: `64/64` passing |
| **G2** | Contract tests (stream, non-stream, tool call, error, cancel) per adapter; live runs for llama.cpp managed, llama.cpp attach, Ollama | `PENDING` | — |
| **G3** | Added latency `P95 < 20 ms` on fake backend; live median decode within `5%` of direct | `PENDING` | — |
| **G4** | Security tests for every SECURITY line; secret scan clean | `IN PROGRESS` | Phase 0 scan: `0` keys/tokens; history/path cleanup pending user OK |
| **G5** | D2 60 turns: all-turn TTFT `P95 <= 20 s`; truncation `< 5%`; tool parse `>= 95%`; coding tests `X/4` no worse than direct | `PENDING` | `D2 v3` = `INCOMPLETE` (`22/60`); `D2 v1` = `old config` |
| **G6** | Session past 32K ends in compaction or clear error, never crash or silent trim | `PENDING` | — |
| **G7** | 2-hour soak through gateway: no crash/hang, no leftover procs, decode drift `< 10%` | `PENDING` | — |
| **G8** | Fresh venv: `pipx install git+<repo>@<tag>` and README steps work | `PENDING` | — |

## Phase 0 Security & PII Scan Summary

- **API keys / tokens / secrets:** `0` matches in working tree, `0` matches in git history.
- **Personal email:** `0` matches in working tree; git commit author metadata in history uses `<redacted-personal-email>`.
- **`C:\Users\...` paths:**
  - Removed from `docs/swarm/STATUS.md` and `docs/swarm/final_report.md`.
  - Still present in tracked `benchmarks/eval_runs.jsonl` (2× Windows user-temp `tmp*.py` paths, also in git history).
  - Present in 9 untracked (now ignored) `benchmarks/harness_reports/*.json` files.
- **Local `D:\models\...` and `D:\engines\...` paths:** Present in `configs/engine_pin.json`, `scripts/preflight.py`, `scripts/run_soak_2h.py`, `scripts/download_qwen4.ps1`, `scripts/BENCH_COMMANDS.md`, `docs/experiment_report.md`, and 9 previously tracked `benchmarks/runs/20261222T*.json` files. Plan: move runtime model/engine paths to uncommitted `configs/local.json` in Phase 1.

## Next Step

Await user approval on Phase 0 push/license/history-rewrite decisions; begin local **Phase 1** implementation (adapter interface, fake servers, gateway security hardening, CLI, and carried-over fixes 1–9).
