# LeanLLM v0.1.0 Swarm Handoff

- **Repo:** `D:\leanllm-logs\LeanLLM` (branch `feat/accurate-telemetry-and-perf`)
- **Baseline commit:** `63618fc` (88/88 tests passed; all earlier PASSes invalidated, restarted from zero)
- **Frozen config:** `configs/frozen_v010.json` (`0976b90`, **`config_hash: 41b7651d5e712be3`**, `lora_enabled: true`)
- **Current wave:** **W5 Complete (G2/G3/G5/G6/G7 PASS verified; G1 local + wheel + G4 delta running) → Ready for Approval #1 (push feature branch + tag `v0.1.0-rc1` for CI & G8)**
- **Remote:** `https://github.com/sumitsaini03/LeanLLM` (public, Apache-2.0)

## Gate Status (All Verified on Frozen `41b7651d5e712be3`)

| Gate | Status | Evidence | Key Verified Numbers |
|---|---|---|---|
| G1 Tests | PASS (local); remote CI `UNTESTED` (unpushed) | `evidence_pre_freeze/g1_preflight.json` + final rerun + wheel check | 159/159 pytest green (54.73s); wheel 41 entries (`MISSING: []`, `leanllm/data/frozen_v010.json` `41b7651d5e712be3`); `neg_g1` D16 revert -> `FAIL` |
| G2 Backends | PASS (live remote `UNTESTED`) | `evidence_w5_gates/g2_live.json`, `g2_ollama_live_v2.json` | Live llama.cpp frozen `41b7651d5e712be3`, live Ollama 0.40.2 (`smollm2:135m`, rc=0), fake OpenAI `/v1` & root + `429 Retry-After: 11`, dropped-tool neg ctrl `FAIL` |
| G3 Overhead | PASS | `evidence_w5_gates/g3_live.json`, `g3_verify_live_gates.json` | Fake P95 `5.604 ms` (<20 ms); `+50 ms` neg ctrl `69.565 ms` `FAIL`; live decode parity `18.52` vs `17.66 t/s` (`4.87%` <= 5%) |
| G4 Security | PASS (routes+secrets); 6 accepted historic path hits | `evidence_pre_freeze/g4_preflight.json` + delta scan | 33/33 route matrix PASS, `neg_g4_repo` `FAIL`, 0 real secrets, 0 non-noreply emails; 6 removed historic personal-path hits (`63618fc`, `84ee873`) kept intact & documented |
| G5 Long Session | PASS | `evidence_w5_gates/g5_live_v3.json`, `g5_neg_59t_v3.json` | 60t, 0 err, `27,449` final prompt tok, `5,554` out tok, TTFT P50 `2,931.95` / P95 `6,906.67` ms (lin), trunc `0.0%`, tool `6/6 (100%)`, code `3/4` vs `3/4` direct, 59t neg ctrl `INCOMPLETE` exit `2` |
| G6 Overflow | PASS | `evidence_w5_gates/g6_live.json`, `g6_neg_guard_off.json` | Real `56,134`+`256` tok -> `400 context_limit_exceeded` (`reached_engine: false`); `--allow-compaction` -> `200` (`31,669` tok, `PIN_G6=OMEGA-900` echoed verbatim); guard-off neg ctrl `FAIL` |
| G7 Soak | PASS | `evidence_w5_gates/g7_pilot_summary.json`, `g7_neg_kill_engine.json`, `g7_soak_summary.json` | Pilot `764.5 s` / `3` cycles / drift `+8.03%` / VRAM `5,403.9 MiB` / commit min `4.06 GB` / `7` sensors; kill-engine neg ctrl `503 engine_alive: false` -> `FAIL`; 2h soak `7,371.0 s` / `31` cycles / **`530` turns** (raw sum) / drift **`-0.61%`** / commit min **`3.41 GB`** / VRAM peak **`5,757.2 MiB`** (0 OOM, note above 5,600 MiB T2 margin) / `7/7` sensors / `0` leftovers |
| G8 Install | UNTESTED | Pending Approval #1 | `pipx install` from tag `v0.1.0-rc1` in fresh venv outside repo + neg ctrl on `63618fc` |

## W5 Audit Reference

- `D:\leanllm-logs\evidence_w5_gates\w5_live_summary.json` (`sha256: 799d561cc0d08108166c264559f8da595e6ad79bf20360037b1033db0b29a067`, 89/89 SHA-256s verified, 0 secret/token leaks)
- `D:\leanllm-logs\evidence_pre_freeze\w5_live_audit_report.json`

## Next Action (Law 8 Approval #1)

Commit updated truthful `README.md` + `HANDOFF.md` + draft `docs/swarm/final_report.md`, then **ask user approval** to:
1. Push `feat/accurate-telemetry-and-perf` to `origin`.
2. Tag `v0.1.0-rc1` and push tag (triggers GitHub Actions Windows + Linux CI).
3. Run **G8** (`pipx install` of `v0.1.0-rc1` outside the repo + negative control on `63618fc`), then ask **Approval #2** to merge to `master`, tag `v0.1.0`, and publish the GitHub Release.
