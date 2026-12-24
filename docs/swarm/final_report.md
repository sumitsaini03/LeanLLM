# LeanLLM-6GB Swarm Report (`feat/accurate-telemetry-and-perf`)

**Timestamp:** `2026-12-24T17:16+05:30`  
**Branch / Commit:** `feat/accurate-telemetry-and-perf` (base `8fe4bf9`; superseded by `v0.1.0` release work)  
**Config Label:** **`OLD CONFIG`** (pre-`v0.1.0` gateway, `--reasoning off`, `-cram 0 -ctxcp 0`, no coding-test grading, no `:8787` caller auth)  
**Hardware:** NVIDIA GeForce RTX 3050 6 GB Laptop (`GA107`, `sm_86`, `6,144 MiB` VRAM), AMD Ryzen 5 7235HS (4C/8T), `2 × 12 GB DDR5-4800` (`23.69 GiB` usable RAM), Windows  
**Pinned Engine:** `llama.cpp b13604` (`commit eab7ba7ff`, 7/7 binary & DLL SHA-256 hashes verified via `configs/engine_pin.json`)  
**Model:** `Qwen4-35B-A3B-Uncensored-AD-IQ4_XS` (2-shard GGUF) + `Repair-LoRA.gguf` (paths configured in uncommitted local config)

> **Important:** All benchmark passes recorded in Sections 1–4 below (`D1 P16 n=102`, `D2 v1 60t`, `D3 pilot`) were collected on the **`old config`** (`--reasoning off`, `-cram 0 -ctxcp 0`) and **do not** count as `v0.1.0` release-gate passes. `D2 v3` (`20261224T055829Z-d2-v3-session-60t-28k.json`) stopped at turn 22/60 and is **`INCOMPLETE`**.

## 1. Old-Config Reference Flags (`b13604`, `old config`)

```powershell
<LLAMA_SERVER_EXE> `
  -m <MODEL_GGUF_PATH> `
  --lora <LORA_GGUF_PATH> `
  -ngl 99 --cpu-moe -ot per_layer_token_embd=CPU `
  --load-mode mmap --lazy-mode on -fa on -c 32768 -np 1 -ub 2048 `
  -ctk q8_0 -ctv q8_0 -t 4 -cram 0 -ctxcp 0 `
  --temp 0.35 --top-p 0.9 --top-k 0 --min-p 0.0 --repeat-penalty 1.0 `
  --reasoning off --reasoning-format deepseek --jinja --metrics `
  --host 127.0.0.1 --port 8080
```

## 2. Historical Run Audit (`old config` & `INCOMPLETE`)

### D1 — High-Confidence P99 Run (`old config`, `P16`, `n=102`, `mixed_hard`)
- **Run ID:** `20261223T131238Z-p16-winner-n102-mixedhard` (**`old config`**)
- **Turns / Wall:** `102` turns, `1,058.234 s` (`17.6 min`), `status=finished`, `homogeneous=True`.
- **Latency (`TTFT`):** `P50 = 3,749.3 ms`, `P95 = 17,960.3 ms`, `P99 = 18,699.0 ms` (`max = 18,734.0 ms`, `0/102 > 20,000 ms`, `low_confidence_p99 = False`).
- **Throughput & Quality:** Decode `15.44 tok/s`, Prefill `346.21 tok/s`, `102/102` (`100.0%`) task pass, `26/26` (`100.0%`) tool calls parsed, `0/102` (`0.0%`) truncated.
- **Resources & Energy (GPU + CPU RAPL):** Peak VRAM `4,947 MiB`, GPU energy `30,080.9 J`, CPU package energy `18,557.3 J`.

### D2 v1 — 60-Turn Growing Session (`old config`, `--reasoning off`)
- **Run ID:** `20261224T052242Z-d2-session-60t-28k` (**`old config`**)
- **Turns / Context Growth:** `60` turns growing `723 -> 26,916` tokens, wall `450.82 s`.
- **Latency:** Cached (`n=46`) `TTFT P50 = 2,035.1 ms`, `P95 = 2,440.0 ms`; Reprefill (`n=14`, tool-schema transitions) `TTFT P50 = 19,409.8 ms`, `P95 = 46,762.6 ms`.
- **Quality & Memory:** `60/60` task pass, `6/6` tool parsed, `0/60` truncated, Peak VRAM `4,732 MiB`, Peak RAM `23.48 GiB`, GPU energy `19,138.64 J` (CPU RAPL `None` in sandbox; labelled GPU-only).

### D2 v3 — 60-Turn Session with Thinking ON (`INCOMPLETE`)
- **Run ID:** `20261224T055829Z-d2-v3-session-60t-28k` (**`INCOMPLETE`**)
- **Status:** `status=running`, only `22/60` turns saved (`ptok 1,014..12,141`, `wall_s=None`, no harness report). **Never counts as PASS.**
- **Diagnostic takeaway:** Uniform tool schema + `-cram 512 -ctxcp 8 --no-reasoning-preserve` restored post-tool `cache_n > 0` (`t11: 5,316`, `t21: 10,876`, peak VRAM `5,182 MiB`), confirming the KV-cache rollback fix before full `v0.1.0` tuning.

### D3 Pilot — Soak Cycle 1 (`old config`, `184.57 s`)
- **Run ID:** `20261224T050624Z-soak-2h-c01` (**`old config`**)
- **Result:** `12/12` task pass, `2/2` tool parsed, `0.0%` trunc, decode `16.24 tok/s`, peak VRAM `4,752 MiB`, GPU `5,116.12 J`, CPU `2,903.69 J`. Full 2-hour soak (`7,200 s`) was never completed and must run through the `v0.1.0` gateway (`G7`).

## 3. Legacy Document Discrepancy Notes

Historical reports (`docs/experiment_report.md` and `docs/changes_and_effects.md`, authored at `1b150f6`) are preserved unmodified as historical records:
1. `5/7` vs `5/5` tool calls (`P4`): legacy v1 grader lumped 2 JSON-only tasks into the tool denominator.
2. `long_4k` token count (`P7`): legacy `long_4k` prompts measured `6,294` actual tokens.
3. Quantization accuracy loss (`P17`): remains `N/A` until a `Q8_0+` baseline is run on Kaggle (`scripts/kaggle_q8_baseline.py`).

## 4. Next Steps

See `docs/swarm/HANDOFF.md` for live `v0.1.0` phase tracking, release gates (`G1–G8`), and next execution steps.
