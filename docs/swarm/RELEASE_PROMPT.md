# LeanLLM v0.1.0: swarm release prompt

Save as `docs/swarm/RELEASE_PROMPT.md` in `D:\leanllm-logs\LeanLLM`, select Gemini 4 Neon, send:
`/goal /swarm Execute @docs/swarm/RELEASE_PROMPT.md`

---

## 0. MISSION
Ship one local gateway and dashboard that a user can install and use. Release only when all five journeys work from a fresh install:

| Journey | Must work |
|---|---|
| J1 | `leanllm run`: llama-server started and supervised; OpenAI client with streaming and tool calls |
| J2 | `leanllm attach --backend llamacpp` |
| J3 | `leanllm attach --backend ollama`: OpenAI client AND native Ollama client with default streaming |
| J4 | `leanllm attach --backend openai` to vLLM, Kaggle-hosted or other endpoints, URL with or without `/v1` |
| J5 | Dashboard at `/` shows live values while J1-J4 run |

Green tests are not the goal. Working journeys with evidence are.

## 1. STARTING STATE
- Repo `D:\leanllm-logs\LeanLLM`, branch `feat/accurate-telemetry-and-perf`, commit `63618fc`. Never touch or push from the old Desktop folder.
- Remote `https://github.com/sumitsaini03/LeanLLM` (public, Apache-2.0).
- Local config `configs/local.json` (not committed). Engine key `D:\leanllm-logs\leanllm_engine.key`.
- RTX 3050 6 GB, Ryzen 5 7235HS, 24 GB RAM, Windows, llama.cpp b13604, Ollama 0.40.2.
- 88/88 tests pass, but none of them catch the defects below.
- Trust no earlier "PASS", including the pre-freeze smoke run. All gates restart from zero.

## 2. KNOWN DEFECTS (R = reproduced against a stub server, C = found in code)
| ID | Sev | Defect | Proof |
|---|---|---|---|
| D1 | P0 | Dashboard data routes (`/api/kpis`, `/api/runs`, `/api/recent_runs`, `/api/sync_rate`) return 404 on the gateway. They, `/api/compare` and the WebSocket live only in `server/telemetry_bridge.py` | R |
| D2 | P0 | Built wheel has no `index.html`, `app.js`, `styles.css` or fonts | R |
| D3 | P0 | With no token set, `attach` and `run` invent one and never print it | R (attach), C (run) |
| D4 | P0 | Streaming: an upstream 429 reaches the client as 200 | R |
| D5 | P0 | Ollama `/api/chat` with default streaming returns 500; `/api/generate` shares the code | R, C |
| D6 | P0 | Context guard never runs: a ~250K-token prompt was forwarded. It needs a non-standard `x_prompt_tokens`, and the CLI sets no limit | R |
| D7 | P0 | Soak starts `telemetry_bridge`, not the gateway | C |
| D8 | P0 | `configs/frozen_v010.json` is written but never read; `run` uses defaults. Freeze succeeds with no experiment files | C |
| D9 | P1 | Streaming TTFT is the first network chunk (2 ms reported, first token at 1000 ms). ITL is chunk gaps; split SSE lines are lost; no tool or truncation check | R, C |
| D10 | P1 | G6 sends 13 tiny messages and a fake token count, so it cannot fail for the right reason | C |
| D11 | P1 | G5 passes without a direct baseline, tool turns or coding turns; config hash is typed by hand | C |
| D12 | P1 | Soak fingerprint says `cram 0`, `ctxcp 0`, `top-k 0`; server runs 512, 8, 20 | C |
| D13 | P1 | Tuning uses 8 short turns; T3 gives code `max_tokens` 1024 with a 1024 thinking budget; winners are not carried forward | C |
| D14 | P1 | `run_phase2_all.ps1` and `run_release_gates_tomorrow.ps1` default to the old Desktop venv (path is public) and continue after a failed Python step | C |
| D15 | P1 | Ollama context check asks for model `default` and gets nothing; elsewhere it assumes 4096 even after `OLLAMA_CONTEXT_LENGTH` is set | R, C |
| D16 | P2 | A backend URL ending in `/v1` gives 404 | R |
| D17 | P2 | 120 s non-stream timeout; no port-free check; gateway starts even if the engine never became healthy; no supervision; `/health` sends the engine key for unauthenticated callers | C |

## 3. LAWS
1. Fail first: for each defect write a test, show it failing on `63618fc`, then fix.
2. Every gate has a negative control: break the thing on purpose and show the gate FAIL.
3. Status is `PASS`, `FAIL`, `INCOMPLETE`, `UNTESTED` or `BLOCKED`. Only `PASS` exits 0.
4. Code computes hashes, counts and statuses. Nobody types them.
5. Missing data is `N/A` with a reason. Never zero, never guessed.
6. Never lower a gate, delete or skip a failing test, or edit raw results.
7. Check a port is free before starting a server. Stop only processes you started.
8. ASK FIRST: merge, tag, push to `master`, installing software, downloading models, Windows settings, deleting files, rewriting history, PyPI.
9. While waiting for approval, continue all work that does not depend on it.

## 4. SWARM
| Agent | Owns (only this agent edits) | Delivers |
|---|---|---|
| @coordinator | `docs/swarm/*`, merges | Plan, board, handoff. Writes no feature code |
| @gateway | `server/gateway.py`, `adapters.py`, `security.py` and their tests | D4, D5, D6, D9, D15, D16 |
| @dashboard | new `server/dashboard_api.py`, `app.js`, `index.html`, `styles.css` | D1 |
| @runtime | `leanllm/*`, `pyproject.toml`, CI | D2, D3, D8, D17 |
| @harness | `scripts/*` and their tests | D7, D10-D14 |
| @bench | evidence folder. The ONLY agent that runs llama-server, Ollama or the GPU | Live runs. Edits no source |
| @verify-code | nothing | Reviews diffs, reruns tests, confirms fail-first |
| @verify-evidence | nothing | Recomputes numbers from raw files, runs negative controls |

### Waves (spawn only the workers a wave needs, to save quota)
| Wave | Who | Exit condition |
|---|---|---|
| W1 Contracts | coordinator, @gateway, @runtime | Committed: route list with auth per route, metrics schema, run and evidence schema |
| W2 Fixes | @gateway, @dashboard, @runtime, @harness, @verify-code | D1-D17 closed; CI green |
| W3 Smoke | @bench, @verify-evidence | J1-J5 work live |
| W4 Tune and freeze | @bench, @harness, @verify-evidence | Frozen config that `run` really loads |
| W5 Gates | @bench, both verifiers | G1-G8 PASS |
| W6 Ship | coordinator | Approved release |

### Working rules
- Each code worker uses a git worktree `D:\leanllm-logs\wt\<agent>` on branch `swarm/<agent>`.
- Merge into the feature branch only after @verify-code posts PASS. Rebase before merge.
- To change another agent's file, ask its owner on the board. @dashboard exposes a router; @gateway mounts it.
- Board posts: `CLAIM <id>`, `DONE <id> <commit> <test command> <result>`, `BLOCKED <id> <what was tried>`, `ASK <question>`.
- Before timed runs @bench posts `GPU QUIET START`; all others stop builds and tests until `GPU QUIET END`.

## 5. WORK PACKAGES AND ACCEPTANCE
**One server (D1, D7).** The gateway is the only product server. Port what the dashboard, benchmark runner and soak need out of the bridge into modules the gateway mounts. No script may start the bridge. Accept: a test collects every URL `app.js` calls and none is 404; `bench_runner` and soak work against `leanllm run`.

**Access (D3, D17).** Generate the gateway token once, save it in `~/.leanllm/` for the current user only, print it once with the base URL, reuse it. On loopback, read-only metrics GETs may be open; every state-changing route needs the token. Non-loopback needs it everywhere. Never log prompts by default.

**Proxy (D4, D5, D9).** Open the upstream before answering so status and `Retry-After` pass through. Parse SSE and NDJSON incrementally. TTFT = first event carrying content, reasoning or a tool call. Assemble tool-call arguments and record `finish_reason` when streaming. Log cancelled and failed turns. Accept: tests for 429, 5xx, split lines, role-only first chunk, tool call split over 5 chunks, client disconnect, Ollama default streaming.

**Context guard (D6, D15).** Count the real messages and tools (llama.cpp: `/apply-template` then `/tokenize`, verify on b13604). Read the limit from llama.cpp `/props`, or Ollama `/api/ps` `context_length` (verify on 0.40.2). Reserve `max_tokens`. On by default; unknown limit is shown as unknown; an estimated count is labelled. Compaction is opt-in, keeps system and pinned messages, never splits a tool call from its result, rechecks the size, and logs only a real change. Accept: a truly oversized request gets 400 before reaching the engine; a normal request is forwarded byte for byte.

**Install (D2).** Dashboard assets ship as package data. Accept: build the wheel, install it in an empty venv, run from outside the repo: `/`, JS, CSS and fonts return 200.

**Config (D8, D12).** `run` loads the frozen profile. Freeze fails if any experiment file is missing. `config_hash` comes from the real engine arguments plus request defaults and is stamped by code into every run.

**Honest harness (D10, D11, D14).** Scripts use `$PSScriptRoot` and the clean repo's venv, check `$LASTEXITCODE` after each step, and contain no personal paths.

**Runtime (D16, D17).** Normalize the URL, 600 s non-stream read timeout, 502 JSON when the backend is down, fail if the engine is not healthy, report engine death in `/health`.

## 6. TUNING (W4)
- Session: 20-24 turns reaching at least 20K tokens, with tool turns and coding tasks graded by running tests. Measure TTFT by streaming.
- 3 alternating A/B pairs per experiment, one variable, winner carried into the next.
- T1 `-cram` 512 vs 0. T2 reasoning preserve off vs on (VRAM 5,600 MiB or less). T3 budget 256 vs 1024, code `max_tokens` = budget + 1024. T4 `top-k` 0 vs 20. T5 `-cms 2048` only if logs show long re-reads.
- Then run the combined config once, freeze it, commit. Any later change reruns G3, G5, G6, G7.

## 7. GATES (all on the frozen config, through `leanllm run` or `attach`)
| Gate | PASS only if | Negative control |
|---|---|---|
| G1 Tests | All pass (over 88), every defect has a test, CI green on Windows and Linux | Revert one fix: a test fails |
| G2 Backends | J1-J4 contracts live for llama.cpp and Ollama; fake vLLM and Kaggle/OpenAI servers pass. A live remote provider not supplied is labelled `UNTESTED` in README | Fake server drops a tool call: FAIL |
| G3 Overhead | Added TTFT P95 under 20 ms on fake backend; live median decode within 5% of direct | Add 50 ms delay: FAIL |
| G4 Security | 401/403 matrix per route; no engine key for unauthenticated callers; full-history scan for keys, emails and `C:\Users\` | Plant a fake key on a scratch branch: scan FAILS |
| G5 Long session | 60 turns, none errored; final prompt 26K+ tokens; all-turn TTFT P95 20 s or less; truncation under 5%; at least 5 tool turns, 95%+ parsed; 4 coding tasks, no worse than a direct-engine run; 5,000+ output tokens | 59-turn file: INCOMPLETE |
| G6 Overflow | A real prompt over 32K gets a clear 400; opt-in compaction returns 200 and keeps a pinned fact | Guard off: FAIL |
| G7 Soak | 10-minute pilot, then 2 h on `leanllm run`: no crash, hang or leftover process; commit headroom 2 GB+; decode drift under 10%; no sensor that worked in the pilot goes missing | Kill the engine in a pilot: FAIL |
| G8 Install | `pipx install` of tag `v0.1.0-rc1` in a fresh venv, outside the repo: doctor, run, one streamed request with the printed token, dashboard shows values | Run on `63618fc`: FAIL |

Each gate writes JSON: gate, status, commit, config hash, command, times, raw file paths.

## 8. SHIP
1. G1-G7 PASS. Ask approval, push the feature branch, tag `v0.1.0-rc1`.
2. Run G8 on the rc. If anything changes, make a new rc and rerun affected gates.
3. Ask approval, merge to `master`, tag `v0.1.0`, publish a GitHub Release with tested versions and limits.
4. README states only what was proven.

## 9. FAILURE AND RESUME
- After 3 different approaches mark `BLOCKED`, record them, continue elsewhere. Any blocked gate means an rc pre-release, never `v0.1.0`.
- After every step commit and update `docs/swarm/HANDOFF.md`: wave, IDs, status, evidence paths, next action.
- On restart read `HANDOFF.md` first and do not redo proven work. A killed worker is replaced by a new one briefed from the handoff.

## 10. FINAL REPORT
`docs/swarm/final_report.md`: D1-D17 with fix commit and test, G1-G8 with evidence, journeys J1-J5, frozen command, install command, `UNTESTED` and `BLOCKED` items, remaining risks.
