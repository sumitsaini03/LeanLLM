# LeanLLM v0.1.0 Swarm Handoff

- **Repo:** `D:\leanllm-logs\LeanLLM` (branch `feat/accurate-telemetry-and-perf`)
- **Baseline commit:** `63618fc` (88/88 tests passed; all earlier PASSes invalidated, restarted from zero)
- **Current HEAD:** `ead74ea` (W2 merged; 150/150 tests passing; wheel 40 entries, 0 missing web assets)
- **Current wave:** **W2 Complete → W5 Non-GPU Preflight (`@verify-evidence`) while awaiting `.venv`/`uvicorn`/`pipx` approval for W3/W4/W5 live GPU runs**
- **Remote:** `https://github.com/sumitsaini03/LeanLLM` (public, Apache-2.0)

## Wave Status

| Wave | Status | Summary | Evidence / Commits |
|---|---|---|---|
| W1 Contracts | PASS | Route/auth matrix, dashboard mount interface, proxy/context/metrics, token/frozen/`config_hash`/evidence/packaging/lifecycle contracts merged | `cdf4d12`, `641dc32`, `d5a2af4` |
| W2 Fixes | PASS | D1-D17 fixed across 4 isolated branches, fail-first verified on archived `63618fc` by `@verify-code`, merged cleanly; 150/150 pytest green; wheel verified (40 entries, `MISSING: []`) | `e9e1b22`, `5877f18`, `4db7c26`, `ead74ea` |
| W3 Smoke | BLOCKED (approval) | Needs `D:\leanllm-logs\LeanLLM\.venv` + `uvicorn[standard]`, `nvidia-ml-py`, `websockets` to launch live gateway for J1-J5 | Waiting on Law 8 approval |
| W4 Tune and freeze | UNTESTED | 20-24 turn >=20K session, 3 alternating A/B pairs (T1-T4, optional T5), freeze combined config | Pending W3 |
| W5 Gates | IN_PROGRESS (non-GPU preflight) | `@verify-evidence` running non-GPU G1-G6 checks + negative controls + full-history G4 scan into `D:\leanllm-logs\evidence_pre_freeze\` | Live G2/G3/G5/G6/G7/G8 pending W3+W4 |
| W6 Ship | UNTESTED | Approval-gated push/tag/RC/G8/merge/v0.1.0 release | Pending W5 |

## Defect Tracker (D1-D17)

| ID | Sev | Owner | Status | Merged Commit | Key Tests |
|---|---|---|---|---|---|
| D1 | P0 | `@dashboard` + `@gateway` | PASS (unit) | `4db7c26`, `ead74ea` | `server/tests/test_dashboard_api.py` (15/15, fail-first 13/13 on `63618fc`) |
| D2 | P0 | `@runtime` | PASS (unit+wheel) | `4db7c26` | `leanllm/tests/test_assets_and_wheel.py` (wheel 40 entries, `MISSING: []`) |
| D3 | P0 | `@runtime` | PASS (unit) | `4db7c26` | `leanllm/tests/test_tokens.py` |
| D4 | P0 | `@gateway` | PASS (unit) | `e9e1b22` | `server/tests/test_gateway_defects.py` |
| D5 | P0 | `@gateway` | PASS (unit) | `e9e1b22` | `server/tests/test_gateway_defects.py` |
| D6 | P0 | `@gateway` | PASS (unit) | `e9e1b22` | `server/tests/test_gateway_defects.py`, `test_v010_architecture_and_gates.py` |
| D7 | P0 | `@harness` | PASS (unit) | `5877f18` | `scripts/tests/test_harness_v2_defects.py` |
| D8 | P0 | `@runtime` + `@harness` | PASS (unit) | `4db7c26`, `5877f18` | `leanllm/tests/test_freeze_and_config.py`, `test_harness_v2_defects.py` |
| D9 | P1 | `@gateway` | PASS (unit) | `e9e1b22` | `server/tests/test_gateway_defects.py` |
| D10 | P1 | `@harness` + `@gateway` | PASS (unit) | `5877f18`, `ead74ea` | `test_harness_v2_defects.py`, `test_v010_architecture_and_gates.py` |
| D11 | P1 | `@harness` + `@gateway` | PASS (unit) | `5877f18`, `ead74ea` | `test_harness_v2_defects.py`, `test_v010_architecture_and_gates.py` |
| D12 | P1 | `@runtime` + `@harness` | PASS (unit) | `4db7c26`, `5877f18` | `test_freeze_and_config.py`, `test_harness_v2_defects.py` |
| D13 | P1 | `@harness` | PASS (unit) | `5877f18` | `scripts/tests/test_harness_v2_defects.py` |
| D14 | P1 | `@harness` | PASS (unit) | `5877f18` | `scripts/tests/test_harness_v2_defects.py` |
| D15 | P1 | `@gateway` | PASS (unit) | `e9e1b22` | `server/tests/test_gateway_defects.py` |
| D16 | P2 | `@gateway` + `@runtime` | PASS (unit) | `e9e1b22`, `4db7c26` | `test_gateway_defects.py`, `test_lifecycle_and_cli.py` |
| D17 | P2 | `@runtime` + `@gateway` | PASS (unit) | `4db7c26`, `e9e1b22` | `test_lifecycle_and_cli.py`, `test_gateway_defects.py` |

## Pending User Approvals (Law 8)

1. Create clean venv `D:\leanllm-logs\LeanLLM\.venv` and install LeanLLM dependencies (`fastapi`, `uvicorn[standard]`, `httpx`, `psutil`, `nvidia-ml-py`, `websockets`, `pytest`) — required for W3 live J1-J5 smoke, W4 tuning, and W5 live G2/G3/G5/G6/G7.
2. Install `pipx` (for G8 fresh-install verification).
3. Later (after G1-G7 PASS): push feature branch, tag `v0.1.0-rc1`, merge to `master`, tag `v0.1.0`, publish GitHub Release.
4. Note: full-history G4 scan findings (if any historic personal paths exist in pre-W2 commits) will be reported for decision (never rewrite history without approval).

## Notes / Untracked Files

- `benchmarks/` (contains `turns_v2.jsonl`) is an untracked directory created by auto-mounted `DashboardTelemetryStore()` during pytest runs; left untouched (Law 8).

## Next Action

Receive `@verify-evidence` preflight report (`D:\leanllm-logs\evidence_pre_freeze\`), review G4 full-history scan findings, update `HANDOFF.md`, and request user approval for `.venv` + `uvicorn` + `nvidia-ml-py` + `websockets` + `pipx` so W3 live smoke (`@bench`) can begin.
