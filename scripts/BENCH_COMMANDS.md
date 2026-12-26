# LeanLLM-6GB Benchmark Harness CLI Commands (`@bench` Reference)

Verified against `D:\engines\llama-cpp-cuda\llama-server.exe` (`build 13604`, commit `eab7ba7ff`).

> **Legacy `long_4k` token-count note (P7):**
> Existing `long_4k` prompts in `bench_runner.py` measured **14,939 chars = 6,294 actual Qwen4 tokens**
> (`2.3735 chars/tok`), NOT 4,000 tokens. `SHARED_SYSTEM_PREFIX` measured **8,724 chars = 2,052 tokens**
> (`4.2515 chars/tok`). All new `long_8k` (`8192`), `long_16k` (`16384`), and `long_28k` (`28672`)
> builders calibrate against those exact ratios and always log `reported_prompt_tokens` from the engine.

## P9 — Server-side Reasoning Flags + Client Truncation Retry

Start `llama-server.exe` with explicit reasoning flags when testing P9:
- `--reasoning-format deepseek` (or `none` / `deepseek-legacy`)
- `--reasoning-budget 128` (or `0` to disable thinking, `-1` unrestricted)
- `--reasoning-preserve` / `--no-reasoning-preserve`
- `--chat-template-kwargs '{"enable_thinking":false}'`

Run harness (with single automatic retry `retry_count <= 1`, streaming SSE `finish_reason`, separate `tool_parsed` vs `json_parsed`):
```powershell
python scripts/bench_runner.py `
  --label p9-thinking-off `
  --suite mixed_hard --turns 30 --warmup 2 `
  --kv q8_0 --ctx 32768 `
  --thinking-budget 0 --reasoning-format deepseek
```

## P6 — Sampling A/B

Baseline (`temp 1.0`, `top-p 0.95`, `top-k 20`):
```powershell
python scripts/bench_runner.py `
  --label p6-temp-1.0-r1 --suite hard --turns 30 --warmup 2 `
  --kv q8_0 --temperature 1.0 --top-p 0.95 --top-k 20 --seed 42
```

Publisher long-context preset (`temp 0.35`, `top-p 0.9`, `min-p 0`, `repeat-penalty 1.0`):
```powershell
python scripts/bench_runner.py `
  --label p6-temp-0.35-r1 --suite hard --turns 30 --warmup 2 `
  --kv q8_0 --temperature 0.35 --top-p 0.9 --min-p 0.0 --repeat-penalty 1.0 --seed 42
```

## P10 — Hard Task Suite + Weakened Control Proof

Normal:
```powershell
python scripts/bench_runner.py `
  --label p10-hard-normal --suite hard --turns 30 --warmup 2 --kv q8_0 --thinking-budget 0
```

Weakened control (proves weakened scores strictly lower; `max_tokens_16` keeps cap on retry too!):
```powershell
python scripts/bench_runner.py `
  --label p10-hard-weak-max16 --suite hard --turns 30 --warmup 2 --kv q8_0 `
  --weakened-config max_tokens_16
```
Other control profiles: `--weakened-config no_tools`, `--weakened-config truncated_ctx`, `--weakened-config noisy_sampling`.

## P7 & P14 — 8K / 16K / 28K Suite & 50+ Turn Growing Session

8K / 16K / 28K sweep (use `--tokenize-check` to also query `POST /tokenize` for exact counts):
```powershell
python scripts/bench_runner.py `
  --label p7-long-sweep --suite long_sweep --turns 18 --warmup 2 --kv q8_0 --ctx 32768 --tokenize-check
```

Individual tiers: `--suite long_8k`, `--suite long_16k`, `--suite long_28k`.

54-turn growing coding session (~28K peak, no compaction — stress full KV/cache):
```powershell
python scripts/bench_runner.py `
  --label p7-session-28k-nocompact --suite long_session --turns 54 --warmup 2 `
  --kv q8_0 --ctx 32768 --session-max-tokens 28672 --compact-at-tokens 0 --thinking-budget 0
```

54-turn session WITH compaction preserving system prompt + pinned facts (separates `cached_turns_ttft` vs `reprefill_turns_ttft`):
```powershell
python scripts/bench_runner.py `
  --label p14-session-compact-16k --suite long_session --turns 54 --warmup 2 `
  --kv q8_0 --ctx 32768 --compact-at-tokens 16000 --compact-strategy sliding_summary --compact-keep-recent 6 --thinking-budget 0
```
Server P14 flags (b13604 verified): `-ctxcp N`, `-cms N`, `-cram N`, `--cache-reuse N`, `--slot-save-path PATH`, `-cdisk PATH`.

## P16 — High-Confidence P99 (`n >= 100`)

```powershell
python scripts/bench_runner.py `
  --label p16-winner-n100 --suite mixed_hard --turns 102 --warmup 2 --kv q8_0 --ctx 32768 --thinking-budget 0
```

## Dry Run (Zero GPU / Zero Network)

```powershell
python scripts/bench_runner.py --label dry --suite long_session --turns 54 --compact-at-tokens 16000 --dry-run
```

## P17 — Kaggle Q8_0+ Baseline (Manual, Do Not Run Locally)

See docstring at top of `scripts/kaggle_q8_baseline.py` for Kaggle Dual-T4 launch and local `--merge-baseline` pairing into `benchmarks/baselines.json`.
