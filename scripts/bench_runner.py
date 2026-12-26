#!/usr/bin/env python3
"""Fixed benchmark runner (v2) for LeanLLM-6GB — P7, P9, P10, P14.

Executes deterministic prompt mixes through the local LeanLLM gateway (127.0.0.1:8787):
  - `mixed` (legacy default): short math/JSON/tool + shared ~2,052-tok prefix + legacy `long_4k`
      NOTE: legacy `long_4k` measured 14,939 chars = 6,294 actual Qwen4 tokens (NOT 4,000!).
  - `long_8k` / `long_16k` / `long_28k` / `long_sweep`: calibrated ~8K, ~16K, ~28K prompts (P7)
      with exact needle & multi-hop recall checks and actual `reported_prompt_tokens` logging.
  - `long_session`: 50+ turn growing coding agent session up to ~28K tokens (P7 + P14) with
      optional `--compact-at-tokens` compaction preserving system prompt + pinned facts.
  - `hard` / `mixed_hard`: realistic multi-step coding, bug-fix, refactoring, multi-constraint
      strict JSON, and multi-arg tool-call tasks (P10), plus `--weakened-config` controls.

P9 reliability & honesty:
  - Captures `finish_reason` (`stop`, `length`, `tool_calls`) from BOTH streaming SSE and
    non-streaming responses, plus `reasoning_chars` vs `content_chars` (also parsing `<think>` tags).
  - Detects truncation (`finish_reason == "length"` or empty final content with reasoning).
  - Performs EXACTLY ONE automatic retry on truncation (`retry_count <= 1`), logging BOTH
    attempts honestly. Never bumps `max_tokens` when `--weakened-config max_tokens_16` is active.
  - Strictly separates structured `tool_calls` (`tool_parsed_pct`) from raw JSON parsing
    (`json_parsed_pct`) and executable code checks (`code_passed_pct`).

P14 compaction & cache-miss separation:
  - Supports `--compact-at-tokens`, `--compact-strategy {sliding_summary,drop_oldest}`, and
    `--compact-keep-recent`, preserving system prompt and pinned facts across compactions.
  - Reports `cached_turns_ttft` separately from `reprefill_turns_ttft`.

Warm-up turns run BEFORE starting the recorded run so they never enter P50/P95/P99,
goodput, or energy aggregates.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

try:
    from scripts import bench_tasks as bt
except ImportError:
    import bench_tasks as bt  # type: ignore[no-redef]

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_SUITE_VERSION = "leanllm-bench-v2"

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
    """Legacy `long_4k` document builder (measured actual: 14,939 chars = 6,294 Qwen4 tokens)."""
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
    """Build deterministic fixed prompt schedule of exact length `total_turns`."""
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
            "approx_prompt_tokens": bt.LEGACY_PREFIX_MEASURED_TOKENS + 24,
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
            "approx_prompt_tokens": bt.LEGACY_LONG_4K_MEASURED_TOKENS,
        },
        {
            "category": "long_4k",
            "task_name": "needle_4k_b",
            "messages": [{"role": "user", "content": f"[doc-id: beta-2]\n{long_doc_b}"}],
            "max_tokens": 32,
            "check_contains": "SIGMA-8304",
            "tools": None,
            "approx_prompt_tokens": bt.LEGACY_LONG_4K_MEASURED_TOKENS,
        },
    ]

    schedule: list[dict[str, Any]] = []
    if suite == "short":
        return [short_cases[i % len(short_cases)] for i in range(total_turns)]
    if suite == "prefix":
        return [prefix_cases[i % len(prefix_cases)] for i in range(total_turns)]
    if suite == "long":
        return [long_cases[i % len(long_cases)] for i in range(total_turns)]
    if suite in ("long_8k", "long_16k", "long_28k"):
        tier = suite.removeprefix("long_")
        tier_cases = bt.build_long_tier_cases(tier)
        return [tier_cases[i % len(tier_cases)] for i in range(total_turns)]
    if suite == "long_sweep":
        sweep_cases = bt.build_long_tier_cases("8k") + bt.build_long_tier_cases("16k") + bt.build_long_tier_cases("28k")
        return [sweep_cases[i % len(sweep_cases)] for i in range(total_turns)]
    if suite == "hard":
        hard_cases = bt.build_hard_task_cases()
        return [hard_cases[i % len(hard_cases)] for i in range(total_turns)]
    if suite == "mixed_hard":
        hard_cases = bt.build_hard_task_cases()
        long_8k = bt.build_long_tier_cases("8k")
        for i in range(total_turns):
            slot = i % 6
            cyc = i // 6
            if slot == 0:
                schedule.append(hard_cases[(cyc * 2) % len(hard_cases)])
            elif slot == 1:
                schedule.append(prefix_cases[(cyc * 2) % len(prefix_cases)])
            elif slot == 2:
                schedule.append(prefix_cases[(cyc * 2 + 1) % len(prefix_cases)])
            elif slot == 3:
                schedule.append(long_8k[cyc % len(long_8k)])
            elif slot == 4:
                # Cycle hard multi-arg tool calls (indices 7, 8, 9)
                schedule.append(hard_cases[7 + (cyc % 3)])
            else:
                schedule.append(hard_cases[(cyc * 2 + 1) % len(hard_cases)])
        return schedule

    # Legacy `mixed` 6-turn cycle (backward compatible):
    # short -> prefix_cold -> prefix_warm -> long_4k (actual 6,294 tok) -> short_tool -> long_4k
    for i in range(total_turns):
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
    """Backward-compatible wrapper returning `(tool_parsed, task_passed)`.

    NOTE (P4 fix): `tool_parsed` is now strictly None for non-tool tasks (like `json_ridge`).
    Use `bt.evaluate_turn_detail` to also inspect `json_parsed` and `code_passed`.
    """
    det = bt.evaluate_turn_detail(case, text, tool_calls)
    return det["tool_parsed"], det["task_passed"]


def _resolve_reported_prompt_tokens(usage: dict[str, Any], timings: dict[str, Any]) -> int | None:
    if usage.get("prompt_tokens") is not None:
        return int(usage["prompt_tokens"])
    cn = timings.get("cache_n")
    pn = timings.get("prompt_n")
    if cn is not None and pn is not None:
        return int(cn) + int(pn)
    if pn is not None:
        return int(pn)
    return None


def _finalize_completion_result(
    *,
    raw_content: str,
    raw_reasoning: str,
    tool_calls: list[dict[str, Any]],
    finish_reason: str | None,
    ttft_ms: float | None,
    total_ms: float,
    timings: dict[str, Any],
    usage: dict[str, Any],
) -> dict[str, Any]:
    cleaned_content, combined_reasoning = bt.extract_think_tags(raw_content, raw_reasoning)
    cache_n = int(timings["cache_n"]) if timings.get("cache_n") is not None else None
    prompt_n = int(timings["prompt_n"]) if timings.get("prompt_n") is not None else None
    reported_prompt_tok = _resolve_reported_prompt_tokens(usage, timings)
    completion_tok = (
        int(usage["completion_tokens"])
        if usage.get("completion_tokens") is not None
        else (int(timings["predicted_n"]) if timings.get("predicted_n") is not None else None)
    )
    res: dict[str, Any] = {
        "text": cleaned_content,
        "raw_content": raw_content,
        "reasoning": combined_reasoning,
        "content_chars": len(cleaned_content),
        "reasoning_chars": len(combined_reasoning),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
        "total_ms": round(total_ms, 1),
        "timings": timings,
        "usage": usage,
        "cache_n": cache_n,
        "prompt_n": prompt_n,
        "reported_prompt_tokens": reported_prompt_tok,
        "completion_tokens": completion_tok,
    }
    truncated, trunc_reason = bt.detect_truncation(res)
    res["truncated"] = truncated
    res["truncation_reason"] = trunc_reason
    return res


def _has_meaningful_tool_call_delta(tool_calls: Any) -> bool:
    if not isinstance(tool_calls, list) or not tool_calls:
        return False
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        if tc.get("id"):
            return True
        fn = tc.get("function") or {}
        if isinstance(fn, dict) and (fn.get("name") or fn.get("arguments")):
            return True
    return False


def _stream_completion(
    client: httpx.Client,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_map: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    t0 = time.perf_counter()
    t_first: float | None = None
    prev_tok_ts: float | None = None
    itl_samples_ms: list[float] = []
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    status_code = 200
    req_payload = {**payload, "stream": True}
    req_payload.setdefault("stream_options", {"include_usage": True})

    def _mark_meaningful_event() -> None:
        nonlocal t_first, prev_tok_ts
        now = time.perf_counter()
        if t_first is None:
            t_first = now
        elif prev_tok_ts is not None:
            itl_samples_ms.append(round((now - prev_tok_ts) * 1000.0, 3))
        prev_tok_ts = now

    def _handle_sse_data(raw_data: str) -> None:
        nonlocal finish_reason, timings, usage
        raw = raw_data.strip()
        if not raw or raw == "[DONE]":
            return
        try:
            evt = json.loads(raw)
        except json.JSONDecodeError:
            return
        if isinstance(evt.get("timings"), dict):
            timings = {**timings, **evt["timings"]}
        if isinstance(evt.get("usage"), dict):
            usage = evt["usage"]
            ptd = usage.get("prompt_tokens_details")
            if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
                timings.setdefault("cache_n", int(ptd["cached_tokens"]))
        for ch in evt.get("choices") or ():
            if ch.get("finish_reason") is not None:
                finish_reason = str(ch["finish_reason"])
            delta = ch.get("delta") or {}
            txt = delta.get("content")
            rc = delta.get("reasoning_content")
            if not rc:
                rc = delta.get("reasoning")
            tcs = delta.get("tool_calls")
            has_txt = isinstance(txt, str) and len(txt) > 0
            has_rc = isinstance(rc, str) and len(rc) > 0
            has_tc = _has_meaningful_tool_call_delta(tcs)
            # TTFT triggers ONLY on real content, reasoning, or tool-call output (never role-only/keepalive)
            if has_txt or has_rc or has_tc:
                _mark_meaningful_event()
            if has_txt:
                text_parts.append(txt)
            if has_rc:
                reasoning_parts.append(rc)
            if has_tc:
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    idx = int(tc.get("index", 0))
                    entry = tool_map.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    if tc.get("id"):
                        entry["id"] = str(tc["id"])
                    if tc.get("type"):
                        entry["type"] = str(tc["type"])
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        nm = str(fn["name"])
                        entry["function"]["name"] = nm if not entry["function"]["name"] or entry["function"]["name"] == nm else entry["function"]["name"] + nm
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += str(fn["arguments"])

    with client.stream("POST", url, json=req_payload, headers=headers, timeout=timeout_s) as resp:
        status_code = resp.status_code
        resp.raise_for_status()
        event_data_lines: list[str] = []
        for line in resp.iter_lines():
            if line == "":
                if event_data_lines:
                    _handle_sse_data("\n".join(event_data_lines))
                    event_data_lines.clear()
                continue
            if line.startswith(":"):
                continue
            if line.startswith("data:"):
                event_data_lines.append(line[5:].lstrip(" "))
        if event_data_lines:
            _handle_sse_data("\n".join(event_data_lines))

    t_end = time.perf_counter()
    ttft_val: float | None = ((t_first - t0) * 1000.0) if t_first is not None else None
    out = _finalize_completion_result(
        raw_content="".join(text_parts),
        raw_reasoning="".join(reasoning_parts),
        tool_calls=[tool_map[k] for k in sorted(tool_map)],
        finish_reason=finish_reason,
        ttft_ms=ttft_val,
        total_ms=(t_end - t0) * 1000.0,
        timings=timings,
        usage=usage,
    )
    out["itl_samples_ms"] = itl_samples_ms
    out["status_code"] = status_code
    return out


def _non_stream_completion(
    client: httpx.Client,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    req_payload = {**payload, "stream": False}
    req_payload.pop("stream_options", None)
    t0 = time.perf_counter()
    resp = client.post(url, json=req_payload, headers=headers, timeout=timeout_s)
    resp.raise_for_status()
    t_end = time.perf_counter()
    data = resp.json()
    timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    ptd = usage.get("prompt_tokens_details") if isinstance(usage, dict) else None
    if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
        timings = {**timings, "cache_n": timings.get("cache_n", int(ptd["cached_tokens"]))}
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    finish_reason = str(choice["finish_reason"]) if choice.get("finish_reason") is not None else None
    raw_content = str(msg.get("content") or "")
    raw_reasoning = str(msg.get("reasoning_content") or "")
    tcs: list[dict[str, Any]] = []
    for tc in msg.get("tool_calls") or ():
        fn = tc.get("function") or {}
        tcs.append({"function": {"name": str(fn.get("name") or ""), "arguments": str(fn.get("arguments") or "")}})
    total_ms = (t_end - t0) * 1000.0
    ttft_ms = float(timings["prompt_ms"]) if timings.get("prompt_ms") is not None else total_ms
    return _finalize_completion_result(
        raw_content=raw_content,
        raw_reasoning=raw_reasoning,
        tool_calls=tcs,
        finish_reason=finish_reason,
        ttft_ms=ttft_ms,
        total_ms=total_ms,
        timings=timings,
        usage=usage,
    )


def _execute_completion(
    client: httpx.Client,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    stream: bool,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    if stream:
        return _stream_completion(client, url, payload, headers, timeout_s=timeout_s)
    return _non_stream_completion(client, url, payload, headers, timeout_s=timeout_s)


def _build_base_payload(
    *,
    model: str,
    messages: list[dict[str, Any]],
    case: dict[str, Any],
    args: argparse.Namespace,
    template_kwargs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    max_tok = int(args.max_tokens) if args.max_tokens is not None else int(case.get("max_tokens", 128))
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": not args.no_stream,
        "max_tokens": max_tok,
        "temperature": float(args.temperature),
    }
    if args.top_p is not None:
        payload["top_p"] = float(args.top_p)
    if args.top_k is not None:
        payload["top_k"] = int(args.top_k)
    if args.min_p is not None:
        payload["min_p"] = float(args.min_p)
    if args.repeat_penalty is not None:
        payload["repeat_penalty"] = float(args.repeat_penalty)
    if args.presence_penalty is not None:
        payload["presence_penalty"] = float(args.presence_penalty)
    if args.seed is not None:
        payload["seed"] = int(args.seed)
    if template_kwargs:
        payload["chat_template_kwargs"] = dict(template_kwargs)
    if case.get("tools"):
        payload["tools"] = case["tools"]
        payload["tool_choice"] = "auto"
    return bt.apply_weakened_config(payload, case, args.weakened_config)


def _run_turn_with_single_retry(
    client: httpx.Client,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    case: dict[str, Any],
    *,
    stream: bool,
    enable_retry: bool,
    retry_max_tokens: int,
    retry_keep_thinking: bool,
    weakened_meta: dict[str, Any],
    timeout_s: float = 180.0,
    on_attempt: Any = None,
) -> dict[str, Any]:
    """Execute a turn with AT MOST ONE automatic retry on truncation (`retry_count <= 1`)."""
    attempts: list[dict[str, Any]] = []
    res1 = _execute_completion(client, url, payload, headers, stream=stream, timeout_s=timeout_s)
    eval1 = bt.evaluate_turn_detail(case, res1["text"], res1["tool_calls"])
    att1_rec = {
        "attempt": 1,
        "max_tokens": payload["max_tokens"],
        "finish_reason": res1["finish_reason"],
        "truncated": res1["truncated"],
        "truncation_reason": res1["truncation_reason"],
        "content_chars": res1["content_chars"],
        "reasoning_chars": res1["reasoning_chars"],
        "ttft_ms": res1["ttft_ms"],
        "total_ms": res1["total_ms"],
        "cache_n": res1["cache_n"],
        "prompt_n": res1["prompt_n"],
        "reported_prompt_tokens": res1["reported_prompt_tokens"],
        "completion_tokens": res1["completion_tokens"],
        "tool_parsed": eval1["tool_parsed"],
        "json_parsed": eval1["json_parsed"],
        "code_passed": eval1["code_passed"],
        "task_passed": eval1["task_passed"],
        "detail": eval1["detail"],
    }
    attempts.append(att1_rec)

    can_retry = enable_retry and res1["truncated"] and not weakened_meta.get("disable_retry_bump", False)
    if on_attempt is not None:
        on_attempt(att1_rec, will_retry=can_retry)

    final_res = res1
    final_eval = eval1
    retry_count = 0
    retry_recovered = False
    retry_task_recovered = False

    if can_retry:
        retry_count = 1
        retry_payload = json.loads(json.dumps(payload))
        orig_max = int(payload.get("max_tokens") or 128)
        retry_payload["max_tokens"] = max(orig_max, min(int(retry_max_tokens), max(orig_max * 2, orig_max + 256)))
        if not retry_keep_thinking:
            ctk = dict(retry_payload.get("chat_template_kwargs") or {})
            ctk["enable_thinking"] = False
            retry_payload["chat_template_kwargs"] = ctk
        res2 = _execute_completion(client, url, retry_payload, headers, stream=stream, timeout_s=timeout_s)
        eval2 = bt.evaluate_turn_detail(case, res2["text"], res2["tool_calls"])
        att2_rec = {
            "attempt": 2,
            "max_tokens": retry_payload["max_tokens"],
            "finish_reason": res2["finish_reason"],
            "truncated": res2["truncated"],
            "truncation_reason": res2["truncation_reason"],
            "content_chars": res2["content_chars"],
            "reasoning_chars": res2["reasoning_chars"],
            "ttft_ms": res2["ttft_ms"],
            "total_ms": res2["total_ms"],
            "cache_n": res2["cache_n"],
            "prompt_n": res2["prompt_n"],
            "reported_prompt_tokens": res2["reported_prompt_tokens"],
            "completion_tokens": res2["completion_tokens"],
            "tool_parsed": eval2["tool_parsed"],
            "json_parsed": eval2["json_parsed"],
            "code_passed": eval2["code_passed"],
            "task_passed": eval2["task_passed"],
            "detail": eval2["detail"],
        }
        attempts.append(att2_rec)
        if on_attempt is not None:
            on_attempt(att2_rec, will_retry=False)
        final_res = res2
        final_eval = eval2
        retry_recovered = not res2["truncated"]
        retry_task_recovered = (not eval1["task_passed"]) and bool(eval2["task_passed"])

    assert retry_count <= 1
    return {
        "final": final_res,
        "final_eval": final_eval,
        "attempt1_truncated": bool(res1["truncated"]),
        "retry_count": retry_count,
        "retry_recovered": retry_recovered,
        "retry_task_recovered": retry_task_recovered,
        "attempts": attempts,
    }


def _optional_tokenize_count(client: httpx.Client, direct_url: str, messages: list[dict[str, Any]]) -> int | None:
    """Best-effort exact token count via llama-server POST /tokenize when --tokenize-check is enabled."""
    try:
        joined = "\n".join(str(m.get("content") or "") for m in messages)
        r = client.post(f"{direct_url.rstrip('/')}/tokenize", json={"content": joined}, timeout=10.0)
        if r.status_code == 200:
            toks = r.json().get("tokens")
            if isinstance(toks, list):
                return len(toks)
    except Exception:
        return None
    return None


def summarize_harness_turns(
    turns: list[dict[str, Any]],
    *,
    compaction_events: list[dict[str, Any]] | None = None,
    weakened_config: str = "none",
) -> dict[str, Any]:
    """Compute honest harness summary with P9 truncation/retry, P4 split, and P14 cache split."""
    n = len(turns)
    attempt1_trunc = sum(1 for t in turns if t.get("attempt1_truncated"))
    final_trunc = sum(1 for t in turns if t.get("truncated"))
    retry_total = sum(int(t.get("retry_count") or 0) for t in turns)
    retry_recovered = sum(1 for t in turns if t.get("retry_recovered"))
    retry_task_recovered = sum(1 for t in turns if t.get("retry_task_recovered"))

    tool_graded = [t for t in turns if t.get("tool_parsed") is not None]
    tool_ok = sum(1 for t in tool_graded if t.get("tool_parsed") is True)
    json_graded = [t for t in turns if t.get("json_parsed") is not None]
    json_ok = sum(1 for t in json_graded if t.get("json_parsed") is True)
    code_graded = [t for t in turns if t.get("code_passed") is not None]
    code_ok = sum(1 for t in code_graded if t.get("code_passed") is True)
    task_ok = sum(1 for t in turns if t.get("task_passed") is True)

    cached_ttfts = [float(t["ttft_ms"]) for t in turns if t.get("cache_class") == "cached" and t.get("ttft_ms") is not None]
    reprefill_ttfts = [float(t["ttft_ms"]) for t in turns if t.get("cache_class") == "reprefill" and t.get("ttft_ms") is not None]
    unknown_cache_n = sum(1 for t in turns if t.get("cache_class") == "unknown")

    finish_counts: dict[str, int] = {}
    for t in turns:
        fr = str(t.get("finish_reason") or "missing")
        finish_counts[fr] = finish_counts.get(fr, 0) + 1

    prompt_toks = [int(t["reported_prompt_tokens"]) for t in turns if t.get("reported_prompt_tokens") is not None]
    by_cat: dict[str, dict[str, int]] = {}
    for t in turns:
        cat = str(t.get("category") or "unknown")
        bucket = by_cat.setdefault(cat, {"n": 0, "task_passed": 0, "truncated": 0, "tool_total": 0, "tool_parsed": 0, "json_total": 0, "json_parsed": 0})
        bucket["n"] += 1
        bucket["task_passed"] += int(bool(t.get("task_passed")))
        bucket["truncated"] += int(bool(t.get("truncated")))
        if t.get("tool_parsed") is not None:
            bucket["tool_total"] += 1
            bucket["tool_parsed"] += int(bool(t.get("tool_parsed")))
        if t.get("json_parsed") is not None:
            bucket["json_total"] += 1
            bucket["json_parsed"] += int(bool(t.get("json_parsed")))

    evts = compaction_events or []
    return {
        "n_turns": n,
        "weakened_config": weakened_config,
        "attempt1_truncated_count": attempt1_trunc,
        "attempt1_truncated_pct": round((attempt1_trunc / n) * 100.0, 1) if n else None,
        "truncated_count": final_trunc,
        "truncated_pct": round((final_trunc / n) * 100.0, 1) if n else None,
        "retry_count_total": retry_total,
        "retry_recovered": retry_recovered,
        "retry_task_recovered": retry_task_recovered,
        "finish_reason_counts": finish_counts,
        "total_reasoning_chars": sum(int(t.get("reasoning_chars") or 0) for t in turns),
        "total_content_chars": sum(int(t.get("content_chars") or 0) for t in turns),
        "task_passed": task_ok,
        "task_total": n,
        "task_success_pct": round((task_ok / n) * 100.0, 1) if n else None,
        "tool_parsed": tool_ok,
        "tool_total": len(tool_graded),
        "tool_parsed_pct": round((tool_ok / len(tool_graded)) * 100.0, 1) if tool_graded else None,
        "json_parsed": json_ok,
        "json_total": len(json_graded),
        "json_parsed_pct": round((json_ok / len(json_graded)) * 100.0, 1) if json_graded else None,
        "code_passed": code_ok,
        "code_total": len(code_graded),
        "code_passed_pct": round((code_ok / len(code_graded)) * 100.0, 1) if code_graded else None,
        "cached_count": len(cached_ttfts),
        "reprefill_count": len(reprefill_ttfts),
        "unknown_cache_count": unknown_cache_n,
        "cached_turns_ttft": bt.ttft_bundle(cached_ttfts),
        "reprefill_turns_ttft": bt.ttft_bundle(reprefill_ttfts),
        "compaction_count": len(evts),
        "compaction_events": evts,
        "prompt_tokens_min": min(prompt_toks) if prompt_toks else None,
        "prompt_tokens_max": max(prompt_toks) if prompt_toks else None,
        "prompt_tokens_mean": round(sum(prompt_toks) / len(prompt_toks), 1) if prompt_toks else None,
        "by_category": by_cat,
    }


def _resolve_turns(args: argparse.Namespace) -> int:
    if args.turns is not None:
        return int(args.turns)
    return 54 if args.suite == "long_session" else 30


def _resolve_template_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    kwargs: dict[str, Any] = json.loads(args.chat_template_kwargs) if args.chat_template_kwargs else {}
    if not isinstance(kwargs, dict):
        raise ValueError("--chat-template-kwargs must be a JSON object string")
    if args.thinking_budget == 0:
        kwargs["enable_thinking"] = False
    return kwargs


def dry_run_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Print deterministic plan & token estimates with zero HTTP or GPU calls."""
    n_turns = _resolve_turns(args)
    if args.suite == "long_session":
        sys_p, pinned, steps = bt.build_long_session_plan(n_turns, session_max_tokens=args.session_max_tokens)
        mgr = bt.SessionContextManager(
            system_prompt=sys_p,
            pinned_facts=pinned,
            compact_at_tokens=args.compact_at_tokens,
            compact_strategy=args.compact_strategy,
            keep_recent_messages=args.compact_keep_recent,
        )
        rows = []
        for s in steps:
            msgs, evt = mgr.maybe_compact(s["user_msg"], turn_idx=s["turn_idx"])
            est = bt.estimate_messages_tokens(msgs)
            rows.append({
                "turn": s["turn_idx"],
                "category": s["category"],
                "task": s["task_name"],
                "approx_prompt_tokens": est,
                "compacted": evt is not None,
                "has_tools": bool(s.get("tools")),
            })
            mgr.commit_turn(s["user_msg"], s["deterministic_reply"])
        summary = {
            "suite": args.suite,
            "turns": n_turns,
            "weakened_config": args.weakened_config,
            "compact_at_tokens": args.compact_at_tokens,
            "compact_strategy": args.compact_strategy,
            "peak_approx_prompt_tokens": max(r["approx_prompt_tokens"] for r in rows),
            "compaction_count": len(mgr.compaction_events),
            "sample_first_3": rows[:3],
            "sample_last_3": rows[-3:],
        }
    else:
        sched = build_prompt_schedule(n_turns, suite=args.suite)
        ests = [int(c.get("approx_prompt_tokens") or bt.estimate_messages_tokens(c["messages"])) for c in sched]
        summary = {
            "suite": args.suite,
            "turns": n_turns,
            "weakened_config": args.weakened_config,
            "legacy_long_4k_measured_tokens": bt.LEGACY_LONG_4K_MEASURED_TOKENS,
            "min_approx_prompt_tokens": min(ests),
            "max_approx_prompt_tokens": max(ests),
            "categories": sorted({c["category"] for c in sched}),
            "tasks": sorted({c["task_name"] for c in sched}),
        }
    print(json.dumps(summary, indent=2))
    return summary


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if args.dry_run:
        return dry_run_plan(args)

    n_turns = _resolve_turns(args)
    bridge = args.bridge_url.rstrip("/")
    explicit_direct = (args.engine_direct_url or "").strip().rstrip("/")
    direct_base = explicit_direct if explicit_direct else bridge
    direct_baseline = bool(getattr(args, "direct_baseline", False))
    target_base = direct_base if direct_baseline else bridge
    warmup_url = f"{explicit_direct}/v1/chat/completions" if explicit_direct else f"{target_base}/v1/chat/completions"
    stream_mode = not args.no_stream
    enable_retry = not args.disable_retry

    flags_dict = json.loads(args.flags_json) if args.flags_json else {}
    template_kwargs = _resolve_template_kwargs(args)
    flags_dict = {
        **flags_dict,
        "harness_suite": args.suite,
        "weakened_config": args.weakened_config,
        "thinking_budget": args.thinking_budget,
        "reasoning_format": args.reasoning_format,
        "compact_at_tokens": args.compact_at_tokens,
        "compact_strategy": args.compact_strategy if args.compact_at_tokens > 0 else None,
        "retry_enabled": enable_retry,
    }
    if args.thinking_budget is not None and args.thinking_budget > 0:
        print(
            f"[NOTE] --thinking-budget {args.thinking_budget} recorded in run metadata; "
            f"for hard server-side token cap in b13604 launch llama-server with --reasoning-budget {args.thinking_budget}.",
            file=sys.stderr,
        )
    if args.reasoning_format != "auto":
        print(
            f"[NOTE] --reasoning-format {args.reasoning_format} recorded; "
            f"server-side flag is llama-server --reasoning-format {args.reasoning_format}.",
            file=sys.stderr,
        )

    notes = (
        f"suite={BENCH_SUITE_VERSION}:{args.suite}, warmup={args.warmup}, turns={n_turns}, "
        f"weakened={args.weakened_config}, compact={args.compact_at_tokens}:{args.compact_strategy}, "
        f"retry={int(enable_retry)}(max=1), stream={stream_mode}"
    )

    gw_token = (getattr(args, "gateway_token", "") or os.environ.get("LEANLLM_GATEWAY_TOKEN", "")).strip()
    if not gw_token and not getattr(args, "direct_baseline", False):
        try:
            from scripts.evidence_schema import resolve_caller_gateway_token

            gw_token = resolve_caller_gateway_token(None) or ""
        except Exception:
            gw_token = ""
    base_auth_hdrs = {"Authorization": f"Bearer {gw_token}"} if gw_token else {}
    engine_auth_hdrs: dict[str, str] = {}
    if getattr(args, "engine_key_file", ""):
        from server.security import load_engine_key_file

        eng_key = load_engine_key_file(args.engine_key_file, repo_root=REPO_ROOT)
        engine_auth_hdrs = {"Authorization": f"Bearer {eng_key}"}

    target_auth_hdrs = engine_auth_hdrs if direct_baseline else base_auth_hdrs
    if explicit_direct and explicit_direct != bridge:
        warmup_auth_hdrs = engine_auth_hdrs if engine_auth_hdrs else base_auth_hdrs
    else:
        warmup_auth_hdrs = target_auth_hdrs

    with httpx.Client(timeout=args.timeout) as client:
        # 1. Warm-up turns (STRICTLY excluded from run record!)
        for w in range(args.warmup):
            sys.stdout.write(f"[warmup {w+1}/{args.warmup}] ")
            sys.stdout.flush()
            w_res = _execute_completion(
                client,
                warmup_url,
                {
                    "model": args.model,
                    "messages": [{"role": "user", "content": "Say ok."}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                },
                headers={"Content-Type": "application/json", **warmup_auth_hdrs},
                stream=stream_mode,
                timeout_s=args.timeout,
            )
            print(f"ttft={w_res['ttft_ms']}ms total={w_res['total_ms']}ms fin={w_res['finish_reason']}")

        # Inspect gateway /health and /props to stamp truthful config_hash & fingerprint
        run_config_hash: str | None = None
        run_config_hash_full: str | None = None
        props_snap: dict[str, Any] | None = None
        try:
            rh = client.get(f"{target_base}/health", headers=target_auth_hdrs, timeout=5.0)
            if rh.status_code == 200:
                hj = rh.json()
                run_config_hash = hj.get("config_hash")
                run_config_hash_full = hj.get("config_hash_full")
        except Exception:
            pass
        try:
            rp = client.get(f"{target_base}/props", headers=target_auth_hdrs, timeout=5.0)
            if rp.status_code == 200:
                props_snap = rp.json()
        except Exception:
            pass

        if args.engine_cmd_json:
            from scripts.evidence_schema import canonical_config_hash, parse_engine_fingerprint_compat

            eng_cmd = json.loads(args.engine_cmd_json)
            req_defaults = {
                "temperature": float(args.temperature),
                "top_k": args.top_k,
                "top_p": args.top_p,
                "min_p": args.min_p,
                "repeat_penalty": args.repeat_penalty,
                "reasoning_budget": args.thinking_budget,
                "reasoning_format": args.reasoning_format,
            }
            eng_fp = parse_engine_fingerprint_compat(eng_cmd, props=props_snap, request_defaults=req_defaults)
            if not run_config_hash:
                h16, h64 = canonical_config_hash({"backend_type": "llamacpp", "engine_args": eng_cmd, "request_defaults": req_defaults, "backend_flags": {}})
                run_config_hash, run_config_hash_full = h16, h64
        else:
            eng_fp = None

        # 2. Start fingerprinted run on gateway (skipped in --direct-baseline mode)
        if direct_baseline:
            from server.metrics_core import make_run_id

            run_id = make_run_id(args.engine, args.label)
            print(f"Started direct baseline run_id={run_id} ({n_turns} turns, suite={args.suite})")
        else:
            start_resp = client.post(
                f"{bridge}/api/runs/start",
                headers=base_auth_hdrs,
                json={
                    "label": args.label,
                    "engine": args.engine,
                    "build": args.build,
                    "model": args.model,
                    "quant": args.quant,
                    "kv": args.kv,
                    "ctx": args.ctx,
                    "config_hash": run_config_hash,
                    "flags": flags_dict,
                    "flags_raw": args.flags_raw,
                    "notes": notes,
                },
            )
            start_resp.raise_for_status()
            run_id = start_resp.json()["run_id"]
            print(f"Started run_id={run_id} ({n_turns} turns, suite={args.suite}, weakened={args.weakened_config})")

        harness_turns: list[dict[str, Any]] = []
        compaction_events: list[dict[str, Any]] = []
        t_run_start = time.monotonic()
        err_msg: str | None = None

        try:
            hdrs = {
                "Content-Type": "application/json",
                "X-LeanLLM-Engine": args.engine,
                "X-LeanLLM-Run-Id": run_id,
                "X-LeanLLM-Quant": args.quant,
                "X-LeanLLM-KV": args.kv,
                "X-LeanLLM-Ctx": str(args.ctx),
                **target_auth_hdrs,
            }

            if args.suite == "long_session":
                sys_p, pinned, steps = bt.build_long_session_plan(
                    n_turns, session_max_tokens=args.session_max_tokens
                )
                mgr = bt.SessionContextManager(
                    system_prompt=sys_p,
                    pinned_facts=pinned,
                    compact_at_tokens=args.compact_at_tokens,
                    compact_strategy=args.compact_strategy,
                    keep_recent_messages=args.compact_keep_recent,
                )
                iter_items = [(s["turn_idx"], s, mgr) for s in steps]
            else:
                sched = build_prompt_schedule(n_turns, suite=args.suite)
                iter_items = [(i, c, None) for i, c in enumerate(sched, start=1)]

            for idx, case, mgr in iter_items:
                comp_evt: dict[str, Any] | None = None
                if mgr is not None:
                    messages, comp_evt = mgr.maybe_compact(case["user_msg"], turn_idx=idx)
                    if comp_evt is not None:
                        compaction_events.append(comp_evt)
                else:
                    messages = case["messages"]

                approx_tok = int(case.get("approx_prompt_tokens") or bt.estimate_messages_tokens(messages))
                tokenized_tok = _optional_tokenize_count(client, direct_base, messages) if args.tokenize_check else None

                payload, weakened_meta = _build_base_payload(
                    model=args.model,
                    messages=messages,
                    case=case,
                    args=args,
                    template_kwargs=template_kwargs,
                )
                def _grade_attempt(att: dict[str, Any], *, will_retry: bool, _task_name: str = case["task_name"]) -> None:
                    if direct_baseline:
                        return
                    label_name = f"{_task_name}#attempt1" if will_retry else (
                        f"{_task_name}#retry1" if att["attempt"] == 2 else _task_name
                    )
                    client.post(
                        f"{bridge}/api/runs/{run_id}/grade",
                        headers=base_auth_hdrs,
                        json={
                            "tool_parsed": att["tool_parsed"],
                            "task_passed": att["task_passed"],
                            "task_name": label_name,
                        },
                    )

                outcome = _run_turn_with_single_retry(
                    client,
                    f"{target_base}/v1/chat/completions",
                    payload,
                    hdrs,
                    case,
                    stream=stream_mode,
                    enable_retry=enable_retry,
                    retry_max_tokens=args.retry_max_tokens,
                    retry_keep_thinking=args.retry_keep_thinking,
                    weakened_meta=weakened_meta,
                    timeout_s=args.timeout,
                    on_attempt=_grade_attempt,
                )

                attempts = outcome["attempts"]

                final_res = outcome["final"]
                final_eval = outcome["final_eval"]
                att1 = attempts[0]
                cache_class = bt.classify_cache_event(
                    cache_n=att1["cache_n"],
                    prompt_n=att1["prompt_n"],
                    is_first_turn=(idx == 1),
                    compacted_this_turn=(comp_evt is not None),
                    reprefill_threshold=args.reprefill_threshold,
                )

                turn_rec = {
                    "turn_idx": idx,
                    "turn_status": "ok",
                    "status_code": final_res.get("status_code", 200),
                    "category": case["category"],
                    "task_name": case["task_name"],
                    "target_context_tokens": case.get("target_context_tokens"),
                    "approx_prompt_tokens": approx_tok,
                    "tokenized_prompt_tokens": tokenized_tok,
                    "reported_prompt_tokens": att1["reported_prompt_tokens"],
                    "completion_tokens": final_res.get("completion_tokens"),
                    "cache_n": att1["cache_n"],
                    "prompt_n": att1["prompt_n"],
                    "cache_class": cache_class,
                    "compacted_this_turn": comp_evt is not None,
                    "compaction_event": comp_evt,
                    "ttft_ms": att1["ttft_ms"],
                    "final_ttft_ms": final_res["ttft_ms"],
                    "itl_samples_ms": final_res.get("itl_samples_ms", []),
                    "total_ms": final_res["total_ms"],
                    "finish_reason": final_res["finish_reason"],
                    "content_chars": final_res["content_chars"],
                    "reasoning_chars": final_res["reasoning_chars"],
                    "truncated": final_res["truncated"],
                    "truncation_reason": final_res["truncation_reason"],
                    "attempt1_truncated": outcome["attempt1_truncated"],
                    "retry_count": outcome["retry_count"],
                    "retry_recovered": outcome["retry_recovered"],
                    "retry_task_recovered": outcome["retry_task_recovered"],
                    "tool_parsed": final_eval["tool_parsed"],
                    "json_parsed": final_eval["json_parsed"],
                    "code_passed": final_eval["code_passed"],
                    "task_passed": final_eval["task_passed"],
                    "detail": final_eval["detail"],
                    "weakened_applied": weakened_meta.get("applied", []),
                    "attempts": attempts,
                }
                harness_turns.append(turn_rec)

                if mgr is not None:
                    if args.session_history_mode == "live":
                        if final_res.get("tool_calls"):
                            mgr.commit_tool_turn(
                                case["user_msg"],
                                final_res["tool_calls"],
                                '{"matches": ["status=ok"]}',
                                assistant_content=final_res["text"].strip()[:256],
                                turn_idx=idx,
                            )
                        elif final_res["text"].strip():
                            mgr.commit_turn(case["user_msg"], final_res["text"].strip()[:256])
                        else:
                            mgr.commit_turn(case["user_msg"], case["deterministic_reply"])
                    else:
                        mgr.commit_turn(case["user_msg"], case["deterministic_reply"])

                ttft_disp = f"{att1['ttft_ms']:7.1f}ms" if att1["ttft_ms"] is not None else "    N/A"
                print(
                    f"[{idx:02d}/{n_turns}] {case['category']:18s} "
                    f"ttft={ttft_disp} cache={cache_class:9s} "
                    f"ptok={att1['reported_prompt_tokens']} cache_n={att1['cache_n']} prompt_n={att1['prompt_n']} "
                    f"fin={final_res['finish_reason']} retry={outcome['retry_count']} "
                    f"task={'PASS' if final_eval['task_passed'] else 'FAIL'} "
                    f"tool={final_eval['tool_parsed']} json={final_eval['json_parsed']}"
                )
        except Exception as exc:
            err_msg = str(exc)
            print(f"ERROR during run {run_id}: {err_msg}", file=sys.stderr)

        wall_s = round(max(0.001, time.monotonic() - t_run_start), 3)
        if direct_baseline:
            rec = {"run_id": run_id, "status": "failed" if err_msg else "finished", "summary": {}}
        else:
            fin_resp = client.post(
                f"{bridge}/api/runs/{run_id}/finish",
                headers=base_auth_hdrs,
                json={
                    "status": "failed" if err_msg else "finished",
                    "wall_window_s": wall_s,
                    "error": err_msg,
                },
            )
            fin_resp.raise_for_status()
            rec = fin_resp.json()
        sm = rec.get("summary") or {}
        hsum = summarize_harness_turns(
            harness_turns,
            compaction_events=compaction_events,
            weakened_config=args.weakened_config,
        )
        report = {
            "schema_version": "run-record-v1",
            "run_type": "g5_direct_baseline" if direct_baseline else "g5_session",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "label": args.label,
            "suite_version": BENCH_SUITE_VERSION,
            "suite": args.suite,
            "status": rec["status"],
            "config_hash": run_config_hash,
            "config_hash_full": run_config_hash_full,
            "fingerprint": eng_fp,
            "error": err_msg,
            "wall_window_s": wall_s,
            "notes": notes,
            "flags": flags_dict,
            "code_passed": hsum["code_passed"],
            "code_total": hsum["code_total"],
            "harness_summary": hsum,
            "bridge_summary": sm,
            "turns": harness_turns,
        }
        rec["harness_summary"] = hsum
        rec["harness_turns"] = harness_turns

        if not args.no_save_report:
            out_path = Path(args.out_json) if args.out_json else (REPO_ROOT / "benchmarks" / "harness_reports" / f"{run_id}.json")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            rec["harness_report_path"] = str(out_path)
            print(f"Saved harness report -> {out_path}")

        print(
            f"FINISHED {run_id} status={rec['status']} wall={wall_s}s "
            f"TTFT P50={sm.get('ttft',{}).get('p50')} P95={sm.get('ttft',{}).get('p95')} P99={sm.get('ttft',{}).get('p99')} "
            f"pre={sm.get('prefill_tps')} dec={sm.get('decode_tps')} "
            f"gp={sm.get('goodput',{}).get('goodput_tps')} out={sm.get('goodput',{}).get('output_tps')} "
            f"cache={sm.get('prefix_cache_hit_pct')}% tok/J={sm.get('tokens_per_joule')} "
            f"task={hsum['task_passed']}/{hsum['task_total']} "
            f"tool={hsum['tool_parsed']}/{hsum['tool_total']} ({hsum['tool_parsed_pct']}%) "
            f"json={hsum['json_parsed']}/{hsum['json_total']} ({hsum['json_parsed_pct']}%) "
            f"trunc={hsum['truncated_count']}/{hsum['n_turns']} ({hsum['truncated_pct']}%) "
            f"retry_rec={hsum['retry_recovered']}/{hsum['retry_count_total']} "
            f"cached_ttft_p50={hsum['cached_turns_ttft']['p50']} "
            f"reprefill_ttft_p50={hsum['reprefill_turns_ttft']['p50']} "
            f"compactions={hsum['compaction_count']}"
        )
        return rec


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LeanLLM-6GB benchmark runner v2 (P7/P9/P10/P14)")
    p.add_argument("--bridge-url", default="http://127.0.0.1:8787")
    p.add_argument("--engine-direct-url", default="", help="Optional direct engine URL for warm-up or --direct-baseline (defaults to --bridge-url).")
    p.add_argument("--engine", default="llama_cpp", choices=["llama_cpp", "strata"])
    p.add_argument("--label", required=True)
    p.add_argument("--build", default="b13604")
    p.add_argument("--model", default="qwen4-35b-a3b")
    p.add_argument("--quant", default="AD-IQ4_XS")
    p.add_argument("--kv", default="q4_0")
    p.add_argument("--ctx", type=int, default=32768)
    p.add_argument("--flags-json", default="{}")
    p.add_argument("--flags-raw", default="")
    p.add_argument(
        "--suite",
        default="mixed",
        choices=["mixed", "short", "prefix", "long", "long_8k", "long_16k", "long_28k", "long_sweep", "long_session", "hard", "mixed_hard"],
    )
    p.add_argument("--turns", type=int, default=None, help="Defaults to 54 for long_session, 30 for other suites.")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--timeout", type=float, default=180.0)
    # P9: thinking, truncation, streaming & retry controls
    p.add_argument("--max-tokens", type=int, default=None, help="Override per-task max_tokens.")
    p.add_argument("--thinking-budget", type=int, default=None, help="0 sends enable_thinking=false; >0 logs target (launch server with --reasoning-budget N).")
    p.add_argument("--reasoning-format", default="auto", choices=["auto", "none", "deepseek", "deepseek-legacy"])
    p.add_argument("--chat-template-kwargs", default="", help="JSON object string passed as chat_template_kwargs.")
    p.add_argument("--no-stream", action="store_true", default=False, help="Use non-streaming completions.")
    p.add_argument("--disable-retry", action="store_true", default=False, help="Disable the single automatic truncation retry.")
    p.add_argument("--retry-max-tokens", type=int, default=1024, help="Cap for max_tokens bump on retry attempt 2.")
    p.add_argument("--retry-keep-thinking", action="store_true", default=False, help="Do not set enable_thinking=false on retry.")
    # P6: optional sampling controls
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--min-p", type=float, default=None)
    p.add_argument("--repeat-penalty", type=float, default=None)
    p.add_argument("--presence-penalty", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    # P10: weakened-config control
    p.add_argument(
        "--weakened-config",
        nargs="?",
        const="max_tokens_16",
        default="none",
        choices=sorted(bt.WEAKENED_CONFIG_PROFILES.keys()),
        help="Apply a deterministic weakened control profile (e.g. max_tokens_16, no_tools, truncated_ctx, noisy_sampling).",
    )
    # P7 & P14: session & compaction controls
    p.add_argument("--session-max-tokens", type=int, default=28672)
    p.add_argument("--session-history-mode", default="deterministic", choices=["deterministic", "live"])
    p.add_argument("--compact-at-tokens", type=int, default=0, help="0 disables compaction.")
    p.add_argument("--compact-strategy", default="sliding_summary", choices=["sliding_summary", "drop_oldest"])
    p.add_argument("--compact-keep-recent", type=int, default=6)
    p.add_argument("--reprefill-threshold", type=float, default=0.50, help="cache_n/(cache_n+prompt_n) below this counts as reprefill.")
    p.add_argument("--tokenize-check", action="store_true", default=False, help="Query engine POST /tokenize to log exact token counts.")
    # Auth, Output & dry-run
    p.add_argument("--gateway-token", default="", help="Bearer token for LeanLLM gateway (defaults to LEANLLM_GATEWAY_TOKEN env var).")
    p.add_argument("--engine-key-file", default="", help="Engine API key file used only in --direct-baseline mode or direct warmup.")
    p.add_argument("--direct-baseline", action="store_true", default=False, help="Call --engine-direct-url directly and emit g5_direct_baseline run record.")
    p.add_argument("--engine-cmd-json", default="", help="Optional JSON array of launched llama-server argv for truthful fingerprint & config_hash.")
    p.add_argument("--out-json", default="", help="Harness report path (defaults to benchmarks/harness_reports/<run_id>.json).")
    p.add_argument("--no-save-report", action="store_true", default=False)
    p.add_argument("--dry-run", action="store_true", default=False, help="Inspect plan & approx token counts without calling any server.")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
