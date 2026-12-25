# LeanLLM v0.1.0 Swarm Handoff

- **Repo:** `D:\leanllm-logs\LeanLLM` (branch `feat/accurate-telemetry-and-perf`)
- **Baseline commit:** `63618fc` (88/88 tests passed; trust no earlier "PASS", all gates restart from zero)
- **Current wave:** **W2 Fixes** (W1 Contracts complete and merged at `d5a2af4`)
- **Remote:** `https://github.com/sumitsaini03/LeanLLM` (public, Apache-2.0)

## Wave Status

| Wave | Status | Summary | Evidence / Commits |
|---|---|---|---|
| W1 Contracts | PASS | Route/auth matrix, dashboard mount interface, proxy/context/metrics contracts, token/frozen/`config_hash`/evidence/packaging/lifecycle contracts merged | `cdf4d12` (`RELEASE_PROMPT.md`), `c1a6863` -> `641dc32` (`CONTRACTS_GATEWAY.md`), `6b1506b` -> `d5a2af4` (`CONTRACTS_RUNTIME.md`) |
| W2 Fixes | IN_PROGRESS | Fixing D1-D17 across `@gateway`, `@dashboard`, `@runtime`, `@harness` with fail-first tests and `@verify-code` review | Branches: `swarm/gateway`, `swarm/runtime`, `swarm/dashboard`, `swarm/harness-v2` |
| W3 Smoke | UNTESTED | Live J1-J5 verification by `@bench` and `@verify-evidence` | Pending W2 merge + venv/uvicorn approval |
| W4 Tune and freeze | UNTESTED | 20-24 turn >=20K session, 3 alternating A/B pairs (T1-T4, optional T5), freeze combined config | Pending W3 |
| W5 Gates | UNTESTED | G1-G8 PASS with negative controls | Pending W4 |
| W6 Ship | UNTESTED | Approval-gated push/tag/RC/G8/merge/v0.1.0 release | Pending W5 |

## Defect Tracker (D1-D17)

| ID | Sev | Owner | Status | Commit | Test |
|---|---|---|---|---|---|
| D1 | P0 | `@dashboard` + `@gateway` | IN_PROGRESS | - | - |
| D2 | P0 | `@runtime` | IN_PROGRESS | - | - |
| D3 | P0 | `@runtime` | IN_PROGRESS | - | - |
| D4 | P0 | `@gateway` | IN_PROGRESS | - | - |
| D5 | P0 | `@gateway` | IN_PROGRESS | - | - |
| D6 | P0 | `@gateway` | IN_PROGRESS | - | - |
| D7 | P0 | `@harness` | IN_PROGRESS | - | - |
| D8 | P0 | `@runtime` + `@harness` | IN_PROGRESS | - | - |
| D9 | P1 | `@gateway` | IN_PROGRESS | - | - |
| D10 | P1 | `@harness` | IN_PROGRESS | - | - |
| D11 | P1 | `@harness` | IN_PROGRESS | - | - |
| D12 | P1 | `@runtime` + `@harness` | IN_PROGRESS | - | - |
| D13 | P1 | `@harness` | IN_PROGRESS | - | - |
| D14 | P1 | `@harness` | IN_PROGRESS | - | - |
| D15 | P1 | `@gateway` | IN_PROGRESS | - | - |
| D16 | P2 | `@gateway` + `@runtime` | IN_PROGRESS | - | - |
| D17 | P2 | `@runtime` + `@gateway` | IN_PROGRESS | - | - |

## Cross-Contract Rulings (Canonical)

1. Gateway hook parameter name: `engine_status_provider` returning `{"engine_alive": bool, "engine_exit_code": int | None, "engine_pid": int | None}`.
2. `context_limit_source` enum: `"llamacpp_props"`, `"ollama_api_ps"`, `"ollama_api_show"`, `"override"`, `"unknown"`.
3. Upstream timeout: `httpx.Timeout(connect=10.0, read=request_timeout_s, write=60.0, pool=10.0)` with default `request_timeout_s=600.0`; 502 JSON error codes `"upstream_unreachable"` / `"upstream_timeout"`.
4. Caller token env var: `LEANLLM_GATEWAY_TOKEN` only (never `LEANLLM_API_KEY`).
5. Static asset resolver: `leanllm.assets` (`importlib.resources.files("leanllm").joinpath("web", ...)`) with `static_dir` override and editable `REPO_ROOT` fallback.
6. Shared URL normalizer: `normalize_base_url` in `server/adapters.py`.
7. Existing git branch `swarm/harness` is preserved untouched; W2 harness work uses branch `swarm/harness-v2` in `D:\leanllm-logs\wt\harness`.

## Pending User Approvals (Law 8)

- Creating a clean venv at `D:\leanllm-logs\LeanLLM\.venv` and installing LeanLLM runtime/test dependencies (`uvicorn[standard]`, `nvidia-ml-py`, `websockets`, plus repo deps already present in Python 3.14). Currently `C:\Python314\python.exe` has `fastapi`, `httpx`, `psutil`, `pytest`, `setuptools`, `wheel`, which is enough for W2 unit tests, but lacks `uvicorn` and `pipx` needed for live W3 smoke and G8 fresh-install verification.
- Installing `pipx` (for G8 fresh-install test).

## Next Action

Complete W2 fixes across `@gateway`, `@dashboard`, `@runtime`, and `@harness`, verify fail-first + diffs + tests via `@verify-code`, merge passing branches into `feat/accurate-telemetry-and-perf`, then proceed to W3 live smoke once `.venv`/`uvicorn` approval is granted.
