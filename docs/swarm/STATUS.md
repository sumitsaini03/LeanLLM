# LeanLLM Swarm Status (`feat/accurate-telemetry-and-perf`)

**Timestamp:** `2026-12-24T17:16+05:30`  
**Branch / Commit:** `feat/accurate-telemetry-and-perf` (base `8fe4bf9`, working toward `v0.1.0`)  
**Config Status:** **UNFROZEN** (earlier `P16 n=102` and `D2 v1` passes are **`old config`**; `D2 v3` is **`INCOMPLETE`**)  
**Active Phase:** **PHASE 0 — Secure the Code** (awaiting user OK before first public push; local Phase 1 ready to start)

## Current Audit Notes

- **D1 (`P16 n=102`, `20261223T131238Z-p16-winner-n102-mixedhard.json`):** Labelled **`old config`** (`--reasoning off`, `-cram 0 -ctxcp 0`, no coding-test execution, no gateway auth). Must be re-run (`n >= 100`) on the frozen `v0.1.0` config.
- **D2 v1 (`20261224T052242Z-d2-session-60t-28k.json`):** Labelled **`old config`** (`--reasoning off`, 60 turns to `26,916` tok).
- **D2 v3 (`20261224T055829Z-d2-v3-session-60t-28k.json`):** **`INCOMPLETE`** (`status=running`, only `22/60` turns saved, `wall_s=None`, no harness report). Observed post-tool `cache_n > 0` (`t11: 5316`, `t21: 10876`) with uniform tools + `-cram 512 -ctxcp 8 --no-reasoning-preserve`, but **never counts as PASS** and must be re-run to 60 turns on the frozen config.
- **2-hour soak (`D3` / `G7`):** Never completed. Must run through the secured LeanLLM gateway (`:8787`) on the frozen config.

## Release Gates (`v0.1.0`)

| Gate | Requirement | Status | Evidence / Notes |
|---|---|---|---|
| **G1** | `pytest` all pass (`> 64`); CI green on Windows & Linux with fake backends | **IN PROGRESS** | `64/64` passing pre-Phase 1; new adapter/security/fix tests + CI workflow pending |
| **G2** | Contract tests (stream, non-stream, tool call, error, cancel) per adapter; live runs for llama.cpp managed, llama.cpp attach, Ollama | **PENDING** | Adapter interface & fake servers in Phase 1 |
| **G3** | Added latency `P95 < 20 ms` on fake backend; live median decode within `5%` of direct | **PENDING** | Requires Phase 1 gateway + frozen config |
| **G4** | Security tests for every SECURITY line; secret scan clean | **IN PROGRESS** | Phase 0 scan complete (`0` API keys/tokens); gateway `:8787` auth/Host/Origin enforcement pending |
| **G5** | D2 60 turns: all-turn TTFT `P95 <= 20 s`; truncation `< 5%`; tool parse `>= 95%`; coding tests `X/4` no worse than direct | **PENDING** | `D2 v3` = **`INCOMPLETE`** (`22/60` turns); `D2 v1` = **`old config`** |
| **G6** | Session past 32K ends in compaction or clear error, never crash or silent trim | **PENDING** | Max tested so far: `26,916` tok (`old config`) |
| **G7** | 2-hour soak through gateway: no crash/hang, no leftover procs, decode drift `< 10%` | **PENDING** | Run from standard PowerShell after config freeze |
| **G8** | Fresh venv: `pipx install git+<repo>@<tag>` and README steps work | **PENDING** | Requires packaging (`pyproject.toml`) + tagged release |

## Legacy Problem Register (`P1–P19`, Old Config Baseline)

All `VERIFIED` marks below reflect the **`old config`** baseline (`8fe4bf9`, `--reasoning off`, `-cram 0 -ctxcp 0`) and will be re-validated under the `v0.1.0` gates above:

| ID | Problem | Old-Config Status | Notes |
|---|---|---|---|
| P1–P18 | Telemetry, preflight, sampling, compaction, engine pin (`b13604` 7/7 SHA-256), UI filter | VERIFIED (`old config`) | Carried-over fixes 1–9 tighten auth, coding tests, all-turn TTFT gate, fingerprint, soak abort |
| P19 | MTP speculative decoding | OUT OF SCOPE (`v0.1.0`) | Explicitly deferred out of v0.1.0 |
