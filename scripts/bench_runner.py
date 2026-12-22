#!/usr/bin/env python3
"""Fixed benchmark runner (P1.10) for LeanLLM-6GB.

Executes a reproducible prompt mix through the local telemetry proxy (127.0.0.1:8787):
  - Short prompts with deterministic task & JSON tool-call checks
  - Long prompts (~4,000 tokens) to stress TTFT & prefill batching
  - Multi-turn prompts sharing an identical ~1,200-token prefix to verify prompt caching

Warm-up turns run BEFORE starting the recorded run so they never enter P50/P95/P99,
goodput, or energy aggregates. Supports >=30 turns for P50/P95 and >=100 before quoting P99.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

import httpx

BENCH_SUITE_VERSION = "leanllm-bench-v1"

SHARED_SYSTEM_PREFIX = (
    "You are an autonomous systems & inference engineering assistant working inside LeanLLM-6GB. "
    "Follow strict factual accuracy. Never fabricate metrics or file paths.\n"
    "Repository architecture reference:\n"
    + "\n".join(
        f"module_{i:02d}: handles telemetry ring buffer slot {i}, validates finite float bounds, "
        f"propagates timestamp UTC ISO-8601, enforces zero-hallucination NA fallback when hardware "
        f"counters or engine endpoints are offline, and preserves matched KV cache quantization types."
        for i in range(1, 32)
    )
    + "\nKey invariants:\n"
    "- Hardware: RTX 3050 6GB Laptop GPU (GA107, sm_86, 20 SMs, 168.02 GB/s GDDR6, 15.28 TFLOPS dense FP16 TC).\n"
    "- Host RAM: 2 x 12 GB DDR5-4800 dual-channel (76.8 GB/s peak).\n"
    "- CPU: AMD Ryzen 5 7235HS (4 cores, 8 threads).\n"
    "- Always pair -ctk and -ctv identically (f16/f16, q8_0/q8_0, or q4_0/q4_0).\n"
    "- Goodput = SLO-passing output tokens / busy serving time of ALL turns.\n"
)


def _build_long_document(target_needle: str, target_val: str) -> str:
    """Build an ~4,000-token structured log/code context with an exact verifiable needle."""
    blocks: list[str] = []
    for i in range(1, 145):
        if i == 78:
            blocks.append(
                f"def worker_config_{i:03d}():\n"
                f"    # CRITICAL CALIBRATION ENTRY\n"
                f"    return {{'slot': {i}, '{target_needle}': '{target_val}', 'status': 'verified'}}\n"
            )
        else:
            blocks.append(
                f"def worker_config_{i:03d}():\n"
                f"    return {{'slot': {i}, 'batch': {(i % 4 + 1) * 256}, "
                f"'cache_mb': {64 + (i % 16) * 8}, 'status': 'nominal'}}\n"
            )
    return (
        "Inspect the Python configuration module below and answer with ONLY the exact quoted value "
        f"for key '{target_needle}'. Do not add prose.\n\n"
        + "\n".join(blocks)
        + f"\nQuestion: What is the value of '{target_needle}'?"
    )


CALC_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "record_metric",
            "description": "Record a verified inference benchmark value.",
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string"},
                    "value": {"type": "number"},
                },
                "required": ["metric", "value"],
            },
        },
    }
]


def build_prompt_schedule(total_turns: int, suite: str = "mixed") -> list[dict[str, Any]]:
    """Build deterministic fixed prompt schedule of exact length total_turns."""
    short_cases = [
        {
            "category": "short_math",
            "task_name": "arith_17x19",
            "messages": [{"role": "user", "content": "Compute 17 * 19. Reply with ONLY the integer."}],
            "max_tokens": 32,
            "check_contains": "323",
            "tools": None,
        },
        {
            "category": "short_json",
            "task_name": "json_ridge",
            "messages": [{"role": "user", "content": 'Return ONLY valid JSON: {"gpu":"RTX3050","vram_mb":6144}'}],
            "max_tokens": 48,
            "check_json_key": ("vram_mb", 6144),
            "tools": None,
        },
        {
            "category": "short_tool",
            "task_name": "tool_record_metric",
            "messages": [{"role": "user", "content": "Call record_metric with metric='decode_tps' and value=16.5."}],
            "max_tokens": 64,
            "expect_tool": "record_metric",
            "expect_tool_val": 16.5,
            "tools": CALC_TOOL,
        },
    ]

    prefix_cases = [
        {
            "category": "prefix_multi",
            "task_name": f"prefix_q{idx}",
            "messages": [
                {"role": "system", "content": SHARED_SYSTEM_PREFIX},
                {"role": "user", "content": q},
            ],
            "max_tokens": 32,
            "check_contains": expected,
            "tools": None,
        }
        for idx, (q, expected) in enumerate(
            [
                ("How many physical cores does the Ryzen 5 7235HS have? Reply with just the digit.", "4"),
                ("What is the GDDR6 peak memory bandwidth in GB/s listed in the invariants? Reply with just the number.", "168.02"),
                ("What is the dual-channel DDR5-4800 peak bandwidth in GB/s? Reply with just the number.", "76.8"),
                ("What is the dense FP16 TC peak TFLOPS listed? Reply with just the number.", "15.28"),
            ]
        )
    ]

    long_doc_a = _build_long_document("target_token_tag", "DELTA-4917")
    long_doc_b = _build_long_document("calibration_code", "SIGMA-8304")
    long_cases = [
        {
            "category": "long_4k",
            "task_name": "needle_4k_a",
            "messages": [{"role": "user", "content": f"[doc-id: alpha-1]\n{long_doc_a}"}],
            "max_tokens": 32,
            "check_contains": "DELTA-4917",
            "tools": None,
        },
        {
            "category": "long_4k",
            "task_name": "needle_4k_b",
            "messages": [{"role": "user", "content": f"[doc-id: beta-2]\n{long_doc_b}"}],
            "max_tokens": 32,
            "check_contains": "SIGMA-8304",
            "tools": None,
        },
    ]

    # Deterministic 6-turn cycle:
    #   short -> prefix_cold -> prefix_warm (same slot!) -> long_4k -> short_tool -> long_4k
    # Exercises short checks, tool-call parsing, real shared-prefix reuse, and uncached ~4k TTFT.
    schedule: list[dict[str, Any]] = []
    for i in range(total_turns):
        if suite == "short":
            schedule.append(short_cases[i % len(short_cases)])
        elif suite == "prefix":
            schedule.append(prefix_cases[i % len(prefix_cases)])
        elif suite == "long":
            schedule.append(long_cases[i % len(long_cases)])
        else:
            slot = i % 6
            cyc = i // 6
            if slot == 0:
                schedule.append(short_cases[cyc % 2])
            elif slot == 1:
                schedule.append(prefix_cases[(cyc * 2) % len(prefix_cases)])
            elif slot == 2:
                schedule.append(prefix_cases[(cyc * 2 + 1) % len(prefix_cases)])
            elif slot == 3:
                schedule.append(long_cases[0])
            elif slot == 4:
                schedule.append(short_cases[2])
            else:
                schedule.append(long_cases[1])
    return schedule


def _evaluate_turn(case: dict[str, Any], text: str, tool_calls: list[dict[str, Any]]) -> tuple[bool | None, bool]:
    tool_parsed: bool | None = None
    if case.get("expect_tool"):
        matched = False
        parsed_ok = False
        for tc in tool_calls:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or ""
            try:
                args_obj = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                parsed_ok = isinstance(args_obj, dict)
            except Exception:
                parsed_ok = False
                continue
            if fn.get("name") == case["expect_tool"]:
                val = args_obj.get("value")
                try:
                    if val is not None and abs(float(val) - float(case["expect_tool_val"])) < 0.01:
                        matched = True
                except (TypeError, ValueError):
                    pass
        tool_parsed = parsed_ok
        # Some builds emit text <tool_call> tags instead of structured tool_calls
        if not tool_calls and case["expect_tool"] in text:
            tool_parsed = False
        return tool_parsed, matched

    if case.get("check_json_key"):
        key, want = case["check_json_key"]
        stripped = text.strip()
        if stripped.startswith("```"):
            stripped = stripped.strip("`").removeprefix("json").strip()
        try:
            obj = json.loads(stripped)
            return True, obj.get(key) == want
        except Exception:
            # Try extracting first {...}
            s = stripped.find("{")
            e = stripped.rfind("}")
            if s != -1 and e > s:
                try:
                    obj = json.loads(stripped[s : e + 1])
                    return True, obj.get(key) == want
                except Exception:
                    return False, False
            return False, False

    if case.get("check_contains"):
        return None, str(case["check_contains"]).lower() in text.lower()
    return None, True


def _stream_completion(
    client: httpx.Client,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
) -> dict[str, Any]:
    text_parts: list[str] = []
    tool_map: dict[int, dict[str, Any]] = {}
    t0 = time.perf_counter()
    t_first: float | None = None
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    with client.stream("POST", url, json=payload, headers=headers, timeout=180.0) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if not raw or raw == "[DONE]":
                continue
            try:
                evt = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(evt.get("timings"), dict):
                timings = {**timings, **evt["timings"]}
            if isinstance(evt.get("usage"), dict):
                usage = evt["usage"]
            for ch in evt.get("choices") or ():
                delta = ch.get("delta") or {}
                txt = delta.get("content") or ""
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    text_parts.append(txt)
                for tc in delta.get("tool_calls") or ():
                    if t_first is None:
                        t_first = time.perf_counter()
                    idx = int(tc.get("index", 0))
                    entry = tool_map.setdefault(idx, {"function": {"name": "", "arguments": ""}})
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] = str(fn["name"])
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += str(fn["arguments"])
    t_end = time.perf_counter()
    return {
        "text": "".join(text_parts),
        "tool_calls": [tool_map[k] for k in sorted(tool_map)],
        "ttft_ms": round(((t_first or t_end) - t0) * 1000.0, 1),
        "total_ms": round((t_end - t0) * 1000.0, 1),
        "timings": timings,
        "usage": usage,
    }


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    bridge = args.bridge_url.rstrip("/")
    flags_dict = json.loads(args.flags_json) if args.flags_json else {}
    warmup_url = (args.engine_direct_url.rstrip("/") if args.engine_direct_url else bridge) + "/v1/chat/completions"

    with httpx.Client(timeout=180.0) as client:
        # 1. Warm-up turns (STRICTLY excluded from run record!)
        for w in range(args.warmup):
            sys.stdout.write(f"[warmup {w+1}/{args.warmup}] ")
            sys.stdout.flush()
            w_res = _stream_completion(
                client,
                warmup_url,
                {
                    "model": args.model,
                    "messages": [{"role": "user", "content": "Say ok."}],
                    "stream": True,
                    "max_tokens": 8,
                    "temperature": 0.0,
                },
                headers={"Content-Type": "application/json"},
            )
            print(f"ttft={w_res['ttft_ms']}ms total={w_res['total_ms']}ms")

        # 2. Start fingerprinted run on telemetry bridge
        start_resp = client.post(
            f"{bridge}/api/runs/start",
            json={
                "label": args.label,
                "engine": args.engine,
                "build": args.build,
                "model": args.model,
                "quant": args.quant,
                "kv": args.kv,
                "ctx": args.ctx,
                "flags": flags_dict,
                "flags_raw": args.flags_raw,
                "notes": f"suite={BENCH_SUITE_VERSION}:{args.suite}, warmup={args.warmup}, turns={args.turns}",
            },
        )
        start_resp.raise_for_status()
        run_id = start_resp.json()["run_id"]
        print(f"Started run_id={run_id} ({args.turns} turns, suite={args.suite})")

        schedule = build_prompt_schedule(args.turns, suite=args.suite)
        t_run_start = time.monotonic()
        err_msg: str | None = None
        passed = 0
        graded = 0
        try:
            for idx, case in enumerate(schedule, start=1):
                payload: dict[str, Any] = {
                    "model": args.model,
                    "messages": case["messages"],
                    "stream": True,
                    "max_tokens": case["max_tokens"],
                    "temperature": 0.0,
                }
                if case.get("tools"):
                    payload["tools"] = case["tools"]
                    payload["tool_choice"] = "auto"

                hdrs = {
                    "Content-Type": "application/json",
                    "X-LeanLLM-Engine": args.engine,
                    "X-LeanLLM-Run-Id": run_id,
                    "X-LeanLLM-Quant": args.quant,
                    "X-LeanLLM-KV": args.kv,
                    "X-LeanLLM-Ctx": str(args.ctx),
                }
                res = _stream_completion(client, f"{bridge}/v1/chat/completions", payload, hdrs)
                tool_parsed, task_ok = _evaluate_turn(case, res["text"], res["tool_calls"])
                graded += 1
                if task_ok:
                    passed += 1

                # Grade latest turn inside run record
                client.post(
                    f"{bridge}/api/runs/{run_id}/grade",
                    json={
                        "tool_parsed": tool_parsed,
                        "task_passed": task_ok,
                        "task_name": case["task_name"],
                    },
                )
                tim = res["timings"]
                print(
                    f"[{idx:02d}/{args.turns}] {case['category']:12s} "
                    f"ttft={res['ttft_ms']:7.1f}ms cache_n={tim.get('cache_n')} "
                    f"prompt_n={tim.get('prompt_n')} dec={tim.get('predicted_per_second')} "
                    f"task={'PASS' if task_ok else 'FAIL'} tool={tool_parsed}"
                )
        except Exception as exc:
            err_msg = str(exc)
            print(f"ERROR during run {run_id}: {err_msg}", file=sys.stderr)

        wall_s = round(max(0.001, time.monotonic() - t_run_start), 3)
        fin_resp = client.post(
            f"{bridge}/api/runs/{run_id}/finish",
            json={
                "status": "failed" if err_msg else "finished",
                "wall_window_s": wall_s,
                "error": err_msg,
            },
        )
        fin_resp.raise_for_status()
        rec = fin_resp.json()
        sm = rec.get("summary") or {}
        print(
            f"FINISHED {run_id} status={rec['status']} wall={wall_s}s "
            f"TTFT P50={sm.get('ttft',{}).get('p50')} P95={sm.get('ttft',{}).get('p95')} P99={sm.get('ttft',{}).get('p99')} "
            f"(low_conf={sm.get('ttft',{}).get('low_confidence_p99')}) "
            f"pre={sm.get('prefill_tps')} dec={sm.get('decode_tps')} "
            f"gp={sm.get('goodput',{}).get('goodput_tps')} out={sm.get('goodput',{}).get('output_tps')} "
            f"cache={sm.get('prefix_cache_hit_pct')}% tok/J={sm.get('tokens_per_joule')} "
            f"task={passed}/{graded}"
        )
        return rec


def main() -> None:
    p = argparse.ArgumentParser(description="LeanLLM-6GB fixed benchmark runner")
    p.add_argument("--bridge-url", default="http://127.0.0.1:8787")
    p.add_argument("--engine-direct-url", default="http://127.0.0.1:8080", help="Direct engine URL for warm-up turns (excluded from bridge logs)")
    p.add_argument("--engine", default="llama_cpp", choices=["llama_cpp", "strata"])
    p.add_argument("--label", required=True)
    p.add_argument("--build", default="b13604")
    p.add_argument("--model", default="qwen4-35b-a3b")
    p.add_argument("--quant", default="AD-IQ4_XS")
    p.add_argument("--kv", default="q4_0")
    p.add_argument("--ctx", type=int, default=32768)
    p.add_argument("--flags-json", default="{}")
    p.add_argument("--flags-raw", default="")
    p.add_argument("--suite", default="mixed", choices=["mixed", "short", "prefix", "long"])
    p.add_argument("--turns", type=int, default=30)
    p.add_argument("--warmup", type=int, default=2)
    args = p.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
