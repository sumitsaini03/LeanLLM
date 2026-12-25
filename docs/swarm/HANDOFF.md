# LeanLLM v0.1.0 Swarm Handoff

- **Repo:** `D:\leanllm-logs\LeanLLM` (branch `feat/accurate-telemetry-and-perf`)
- **Baseline commit:** `63618fc` (88/88 tests passed; all earlier PASSes invalidated, restarted from zero)
- **Current commit:** `0976b90` (156/156 tests passing; frozen config committed: **`41b7651d5e712be3`**, `lora_enabled: true`)
- **Current wave:** **W5 Live Gates (`@bench` running G2, G3, G6, G5, G7 pilot + neg ctrl + 2h soak on frozen `41b7651d5e712be3`)**
- **Remote:** `https://github.com/sumitsaini03/LeanLLM` (public, Apache-2.0)

## Wave Status

| Wave | Status | Summary | Evidence / Commits |
|---|---|---|---|
| W1 Contracts | PASS | Route/auth, dashboard mount, proxy/context/metrics, token/frozen/evidence/packaging/lifecycle contracts merged | `cdf4d12`, `641dc32`, `d5a2af4` |
| W2 Fixes | PASS | D1-D17 fixed across 4 branches, fail-first verified on `63618fc`, wheel 40 entries `MISSING: []` | `e9e1b22`, `5877f18`, `4db7c26`, `ead74ea` |
| W3 Smoke | PASS | J1-J5 live PASS on llama.cpp b13604 & Ollama 0.40.2; 45/45 SHA-256s verified; `W3-BUG-1`/`2` merged | `D:\leanllm-logs\evidence_w3_smoke\smoke_summary.json`, `5973821`, `6dcb376` |
| W4 Tune and freeze | PASS | T1-T4 (24 runs, 21.2K-22.5K real tok, 0 rereads; T5 not triggered) + combined run (`22,191` tok, `3/3` code, `3/3` tool, `0` trunc, `4453.6 MiB` VRAM); `W4-lora-freeze` (`d2cabf9`) & `W4-lora-hash` (`b534daa`) fixed; 3-way hash parity `41b7651d5e712be3` verified; 156/156 pytest green | `D:\leanllm-logs\evidence_w4_tuning_v2\w4_summary.json`, `configs/frozen_v010.json` (`0976b90`) |
| W5 Gates | IN_PROGRESS | `@bench` executing live G2 -> G3 -> G6 -> G5 (60t + direct baseline) -> G7 (10m pilot + kill-engine neg ctrl + 2h soak); G1 & G4 final rerun after `GPU QUIET END` | `D:\leanllm-logs\evidence_w5_gates\` |
| W6 Ship | UNTESTED | Approval-gated push/tag `v0.1.0-rc1` -> G8 `pipx` install -> approval-gated merge/`v0.1.0` Release | Pending W5 |

## Frozen v0.1.0 Profile (`configs/frozen_v010.json`, `41b7651d5e712be3`)

- **Winners carried forward:** `-cram 0`, `--reasoning-preserve` (`true`), `--reasoning-budget 256` (`code_max_tokens: 1280`), `--top-k 20`, `lora_enabled: true`.
- **T5 (`-cms 2048`):** `UNTESTED` (not triggered — 0 `cache_n` drops, max continuing `prompt_n = 2471` across all 24 W4 runs).
- **Note on W4 logs:** `run_phase2_tuning.py` pre-`b534daa` did not log argv into `phase2_t*.log` or `lora_enabled` in `phase2_t*.json`; all 24 W4 runs used `configs/local.json:lora_path`, matching `combined_run.json` (`41b7651d5e712be3`). Fixed in `b534daa` so future tuning runs stamp `lora_enabled` from actual argv.

## Next Action

Monitor `@bench` through G2 -> G3 -> G6 -> G5 -> G7 pilot/neg-ctrl -> G7 2h soak; then `@verify-evidence` runs final audit of G1-G7 (incl. wheel containing `leanllm/data/frozen_v010.json`, G4 matrix & full-history scan). Once G1-G7 PASS, ask user approval to push branch and tag `v0.1.0-rc1` for G8.
