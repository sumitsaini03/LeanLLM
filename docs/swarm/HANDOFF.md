# LeanLLM v0.1.0 Swarm Handoff

- **Repo:** `D:\leanllm-logs\LeanLLM` (branch `feat/accurate-telemetry-and-perf`)
- **Baseline commit:** `63618fc` (88/88 tests passed; all earlier PASSes invalidated, restarted from zero)
- **Current commit:** `3a8c454` (+ pending verify/merge of `swarm/harness-v2` **`76df4d1`** `W5-G5-TOOLHIST`)
- **Frozen config:** `configs/frozen_v010.json` (`0976b90`, **`config_hash: 41b7651d5e712be3`**, `lora_enabled: true`)
- **Current wave:** **W5 Live Gates (G2/G3/G6 PASS; G5 fix `76df4d1` awaiting `@verify-code` after quota reset at `2026-12-25T17:05:33Z` / `22:35 IST`)**
- **Remote:** `https://github.com/sumitsaini03/LeanLLM` (public, Apache-2.0)

## Wave & Gate Status

| Item | Status | Commit / Evidence | Notes |
|---|---|---|---|
| W1 Contracts | PASS | `cdf4d12`, `641dc32`, `d5a2af4` | Merged |
| W2 Fixes (D1-D17) | PASS | `e9e1b22`, `5877f18`, `4db7c26`, `ead74ea` | Fail-first verified on `63618fc`; wheel 40 entries `MISSING: []` |
| W3 Smoke (J1-J5) | PASS | `D:\leanllm-logs\evidence_w3_smoke\smoke_summary.json`, `5973821`, `6dcb376` | 45/45 SHA-256s verified; b13604 & Ollama 0.40.2 contracts verified; `W3-BUG-1`/`2` fixed & live PASS |
| W4 Tune & Freeze | PASS | `D:\leanllm-logs\evidence_w4_tuning_v2\w4_summary.json`, `0976b90` | T1 `cram 0`, T2 `preserve_on`, T3 `budget 256`, T4 `top_k 20`, T5 not triggered; 24 runs 21.2K-22.5K real tok; 3-way hash parity `41b7651d5e712be3`; 156/156 pytest green |
| G1 Tests | IN_PROGRESS | Preflight PASS (`neg_g1` FAIL); remote CI `UNTESTED` | Final rerun + wheel check incl. `leanllm/data/frozen_v010.json` after W5 live |
| G2 Backends | PASS | `D:\leanllm-logs\evidence_w5_gates\g2_live.json`, `g2_ollama_live_v2.json` | Live llama.cpp frozen `41b7651d5e712be3`, live Ollama 0.40.2 (`smollm2:135m`, rc=0 on `3a8c454`), fake OpenAI `/v1` & root + `429 Retry-After: 11`, dropped-tool neg ctrl `FAIL`; live remote provider `UNTESTED` |
| G3 Overhead | PASS | `D:\leanllm-logs\evidence_w5_gates\g3_live.json`, `g3_verify_live_gates.json` | Fake P95 `5.604 ms` (<20 ms); `+50 ms` neg ctrl `69.565 ms` `FAIL`; live decode parity `18.52` vs `17.66 t/s` (`4.87%` <= 5%); VRAM peak `4,346.6 MiB` |
| G4 Security | IN_PROGRESS | Preflight matrix 33/33 PASS, `neg_g4_repo` `FAIL` | 0 real secrets, 0 non-noreply emails; 6 removed historic path hits (`63618fc`, `84ee873`) accepted by user to keep intact & document in `final_report.md` |
| G5 Long Session | FAIL (harness fix ready) | `g5_live.json` (`3a8c454`); fix **`76df4d1`** on `swarm/harness-v2` | Previous live run: 60t, 0 err, 0 trunc, P95 `4526.7ms`, `5965` out tok, code `3/4 == 3/4` direct, `neg_59t` `INCOMPLETE` exit 2. Tripped on (1) `final_prompt_tokens: 22989` (`30000` too low; use `--session-max-tokens 38000` -> `est=33353` / ~28K real), (2) `bench_runner.py:1091-1094` injected fake `"Called search_logs for turn_XX."` plain text on empty-content tool calls (fixed in `76df4d1` with `commit_tool_turn` + warmup auth default at `:867`, 41/41 passed) |
| G6 Overflow | PASS | `D:\leanllm-logs\evidence_w5_gates\g6_live.json`, `g6_neg_guard_off.json` | Live >32K `400 context_limit_exceeded` (`reached_engine: false`), compaction `200` (`compactions_recorded: 1`, `31,669` tok, `PIN_G6=OMEGA-900` echoed verbatim), guard-off neg ctrl `FAIL` |
| G7 Soak | UNTESTED | Pending G5 PASS | 10-min pilot + kill-engine neg ctrl (`503`, `engine_alive: false`, `FAIL`) + 2h uninterrupted soak on `leanllm run` (`41b7651d5e712be3`) |
| G8 Install | UNTESTED | Pending G1-G7 PASS + push/tag `v0.1.0-rc1` approval | `pipx install` from tag `v0.1.0-rc1` + neg ctrl on `63618fc` |

## Resume Steps (Quota Resets `2026-12-25T17:05:33Z` / `22:35 IST`)

1. Wake `@monitor` (`resume`) and `@verify-code` to review `swarm/harness-v2` **`76df4d1`** (`W5-G5-TOOLHIST`, #89).
2. Merge `76df4d1` into `feat/accurate-telemetry-and-perf` after `@verify-code` posts `VERIFY PASS`.
3. Wake `@bench` to re-run **G5** (`--session-history-mode live --session-max-tokens 38000`, both 60t direct baseline + 60t gateway on frozen `41b7651d5e712be3` + 59t `INCOMPLETE` neg ctrl). Note: check real `final_prompt_tokens` lands in `26,000–31,500` (not `> 32,768`).
4. If G5 PASS -> `@bench` runs **G7** (`10m pilot` -> `kill-engine neg ctrl` -> `2h soak`).
5. After `GPU QUIET END`, `@verify-evidence` audits G1-G7 (incl. wheel containing `leanllm/data/frozen_v010.json`, G4 matrix + history scan, all SHA-256s).
6. Ask user approval to push branch & tag `v0.1.0-rc1` -> run **G8** `pipx` fresh install + neg ctrl on `63618fc` -> ask final approval to merge to `master`, tag `v0.1.0`, publish GitHub Release, write `docs/swarm/final_report.md` and truthful `README.md`.
