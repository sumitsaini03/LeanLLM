# LeanLLM v0.1.0 Swarm Handoff

- **Repo:** `D:\leanllm-logs\LeanLLM` (branch `feat/accurate-telemetry-and-perf`)
- **Verified RC tag:** **`v0.1.0-rc2`** (`b5c91ae`) — **G1–G8 ALL `PASS`**, GitHub Actions CI [`51968037783`](https://github.com/sumitsaini03/LeanLLM/actions/runs/51968037783) **4/4 green** (Ubuntu/Windows × Python 3.11/3.12)
- **Frozen config:** `configs/frozen_v010.json` (`0976b90`, **`config_hash: 41b7651d5e712be3`**, `lora_enabled: true`)
- **Final report:** `docs/swarm/final_report.md`
- **Current wave:** **W6 Ship — awaiting Law 8 Approval #2 (merge to `master`, tag `v0.1.0`, publish GitHub Release)**

## Gate Summary

| Gate | Status | Key Evidence |
|---|---|---|
| G1 Tests | **PASS** | 159/159 local & no-`local.json` CI sim; wheel 41 entries (`frozen_v010.json` `41b7651d5e712be3`); GitHub Actions `51968037783` 4/4 green; `neg_g1` `FAIL` |
| G2 Backends | **PASS** (live remote `UNTESTED`) | Live `llama.cpp b13604`, live `Ollama 0.40.2`, fake OpenAI `/v1` & root + `429 Retry-After`; dropped-tool neg ctrl `FAIL` |
| G3 Overhead | **PASS** | Fake P95 `5.604 ms` (`+50 ms` neg ctrl `69.565 ms` `FAIL`); live decode parity `4.87%` (`<= 5%`) |
| G4 Security | **PASS** (6 accepted historic hits) | 33/33 route matrix PASS; `0` secrets, `0` non-noreply emails; `neg_g4_repo` `FAIL`; 6 removed historic path hits (`63618fc`, `84ee873`) documented |
| G5 Long session | **PASS** | 60t, 0 err, `27,449` tok, `5,554` out, TTFT P50 `2.93 s` / P95 `6.91 s`, trunc `0%`, tool `6/6 (100%)`, code `3/4 == 3/4` direct; 59t neg ctrl `INCOMPLETE` |
| G6 Overflow | **PASS** | Real `56,134+256` tok -> `400` (`reached_engine: false`); compaction `200` (`31,669` tok, `PIN_G6=OMEGA-900`); guard-off neg ctrl `FAIL` |
| G7 Soak | **PASS** | 10m pilot PASS, kill-engine neg ctrl `503 engine_alive: false -> FAIL`, 2h soak `7,371.0 s` / `31` cycles / `530` turns / drift `-0.61%` / commit min `3.41 GB` / VRAM peak `5,757.2 MiB` / `7/7` sensors / `0` leftovers |
| G8 Install | **PASS** | `v0.1.0-rc2` isolated `pipx` install outside repo (14/14 checks, `"RC2 is live."`, printed token once, 7/7 assets `200`, 0 CDN, 9/9 SHA-256s); `63618fc` neg ctrl `FAIL` |

## Next Action

Approval #2: merge `feat/accurate-telemetry-and-perf` into `master`, push `master`, tag `v0.1.0` & push tag, publish GitHub Release with tested versions and limits.
