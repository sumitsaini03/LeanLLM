#!/usr/bin/env python3
"""Task suites, calibrated context builders, truncation helpers, and session compaction.

Supports LeanLLM-6GB harness register items:
  - P7:  Deterministic 8K / 16K / 28K context-length builders (calibrated against
         measured Qwen4 tokenizer ratios from legacy runs) + 50+ turn growing coding
         session (`long_session`) up to ~28K tokens.
         Legacy note: `long_4k` in bench_runner.py v1 measured 14,939 chars =
         6,294 actual tokens on Qwen4 (2.3735 chars/tok), NOT 4,000 tokens.
         `SHARED_SYSTEM_PREFIX` measured 8,724 chars = 2,052 tokens (4.2515 chars/tok).
  - P9:  Strict separation of structured `tool_parsed` vs raw `json_parsed` vs
         executable `code_passed`, plus truncation detection and summary metrics.
  - P10: Harder discriminating tasks (multi-step coding, bug-find/fix, refactoring,
         multi-constraint JSON, multi-arg tool calls, multi-hop long-context recall)
         and deterministic `--weakened-config` control profiles.
  - P14: Configurable session context-budget compaction (`sliding_summary` or
         `drop_oldest`) preserving system prompt and pinned facts, plus cache-hit
         vs full re-prefill TTFT separation.
"""

from __future__ import annotations

import copy
import json
import math
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Empirically measured on Qwen4-35B-A3B in benchmarks/runs/20261222T152634Z-p2-base-ub512-cmoe-t4.json
LEGACY_LONG_4K_CHARS = 14939
LEGACY_LONG_4K_MEASURED_TOKENS = 6294
CODE_BLOCK_CHARS_PER_TOK = LEGACY_LONG_4K_CHARS / LEGACY_LONG_4K_MEASURED_TOKENS  # ~2.3735

LEGACY_PREFIX_CHARS = 8724
LEGACY_PREFIX_MEASURED_TOKENS = 2052
PROSE_CHARS_PER_TOK = LEGACY_PREFIX_CHARS / LEGACY_PREFIX_MEASURED_TOKENS  # ~4.2515

# KiB-aligned target context sizes (28K leaves ~4K headroom inside -c 32768)
CONTEXT_TARGET_TOKENS: dict[str, int] = {
    "8k": 8192,
    "16k": 16384,
    "28k": 28672,
}

TEMPLATE_OVERHEAD_TOKENS = 16

WEAKENED_CONFIG_PROFILES: dict[str, dict[str, Any]] = {
    "none": {"description": "Normal benchmark configuration (no weakening)."},
    "max_tokens_16": {
        "description": "Hard-caps max_tokens=16 (including on retry) to trigger truncation and fail multi-constraint tasks.",
        "max_tokens_cap": 16,
        "disable_retry_bump": True,
    },
    "no_tools": {
        "description": "Strips OpenAI `tools` definitions from requests so structured tool-calling drops to 0%.",
        "strip_tools": True,
    },
    "truncated_ctx": {
        "description": "Keeps only the trailing 1000 chars of long user documents so planted needles are removed.",
        "truncate_long_user_chars": 1000,
    },
    "noisy_sampling": {
        "description": "Applies high-entropy sampling (temperature=1.8, top_p=1.0, top_k=200, seed=42).",
        "sampling_override": {"temperature": 1.8, "top_p": 1.0, "top_k": 200, "seed": 42},
    },
}


# ---------------------------------------------------------------------------
# Token estimation & percentile helpers
# ---------------------------------------------------------------------------

def estimate_tokens(text: str, *, kind: str = "code") -> int:
    """Estimate Qwen4 token count using empirically calibrated ratios."""
    if not text:
        return 0
    ratio = CODE_BLOCK_CHARS_PER_TOK if kind == "code" else PROSE_CHARS_PER_TOK
    return max(1, math.ceil(len(text) / ratio))


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate total prompt tokens across a chat messages list."""
    total = TEMPLATE_OVERHEAD_TOKENS
    for msg in messages:
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = json.dumps(content)
        role = msg.get("role") or ""
        kind = "prose" if role == "system" and "def " not in str(content) else "code"
        total += 6 + estimate_tokens(str(content), kind=kind)
        if msg.get("tool_calls"):
            total += estimate_tokens(json.dumps(msg["tool_calls"]), kind="code")
    return total


def nearest_rank_percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile matching server/metrics_core.py."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, min(len(ordered), math.ceil((pct / 100.0) * len(ordered))))
    return ordered[rank - 1]


def ttft_bundle(values: list[float]) -> dict[str, Any]:
    """Build P50/P95/P99/mean bundle for TTFT ms values."""
    n = len(values)
    if n == 0:
        return {"p50": None, "p95": None, "p99": None, "mean": None, "n": 0, "low_confidence_p99": True}
    return {
        "p50": round(float(nearest_rank_percentile(values, 50.0) or 0.0), 1),
        "p95": round(float(nearest_rank_percentile(values, 95.0) or 0.0), 1),
        "p99": round(float(nearest_rank_percentile(values, 99.0) or 0.0), 1),
        "mean": round(sum(values) / n, 1),
        "n": n,
        "low_confidence_p99": n < 100,
    }


# ---------------------------------------------------------------------------
# P7: Deterministic 8K / 16K / 28K context builders
# ---------------------------------------------------------------------------

def build_context_document(
    target_tokens: int,
    target_needle: str,
    target_val: str,
    *,
    doc_id: str = "ctx-1",
    needle_position: float = 0.55,
    second_needle: tuple[str, str] | None = None,
    second_position: float = 0.82,
    question: str | None = None,
    template_overhead_tokens: int = TEMPLATE_OVERHEAD_TOKENS,
) -> tuple[str, int]:
    """Build a deterministic code/config context targeting `target_tokens` on Qwen4.

    Uses the exact `worker_config` line structure calibrated against the real
    Qwen4 tokenizer measurement (14,939 chars = 6,294 tok, ~2.3735 chars/tok).
    Returns `(prompt_text, approx_prompt_tokens)`.
    """
    if target_tokens < 256:
        raise ValueError(f"target_tokens must be >= 256, got {target_tokens}")

    header = (
        f"[doc-id: {doc_id}]\n"
        "Inspect the Python configuration module below and answer concisely according to the final question.\n\n"
    )
    if question is None:
        footer = (
            f"\nQuestion: What is the exact quoted value of '{target_needle}'? "
            "Reply with ONLY that value and no prose."
        )
    else:
        footer = f"\nQuestion: {question}"

    target_body_tokens = max(64, target_tokens - template_overhead_tokens)
    target_chars = int(target_body_tokens * CODE_BLOCK_CHARS_PER_TOK)

    sample_block = (
        "def worker_config_001():\n"
        "    return {'slot': 1, 'batch': 512, 'cache_mb': 72, 'status': 'nominal'}\n"
    )
    est_block_chars = len(sample_block) + 1  # + newline join
    avail_chars = max(est_block_chars * 4, target_chars - len(header) - len(footer))
    n_blocks = max(4, round(avail_chars / est_block_chars))

    idx_primary = max(1, min(n_blocks, int(round(n_blocks * needle_position))))
    idx_secondary = None
    if second_needle is not None:
        idx_secondary = max(1, min(n_blocks, int(round(n_blocks * second_position))))
        if idx_secondary == idx_primary:
            idx_secondary = min(n_blocks, idx_primary + 1) if idx_primary < n_blocks else max(1, idx_primary - 1)

    blocks: list[str] = []
    for i in range(1, n_blocks + 1):
        if i == idx_primary:
            blocks.append(
                f"def worker_config_{i:03d}():\n"
                f"    # CRITICAL CALIBRATION ENTRY\n"
                f"    return {{'slot': {i}, '{target_needle}': '{target_val}', 'status': 'verified'}}\n"
            )
        elif second_needle is not None and i == idx_secondary:
            k2, v2 = second_needle
            blocks.append(
                f"def worker_config_{i:03d}():\n"
                f"    # SECONDARY CALIBRATION ENTRY\n"
                f"    return {{'slot': {i}, '{k2}': '{v2}', 'status': 'verified'}}\n"
            )
        else:
            blocks.append(
                f"def worker_config_{i:03d}():\n"
                f"    return {{'slot': {i}, 'batch': {(i % 4 + 1) * 256}, "
                f"'cache_mb': {64 + (i % 16) * 8}, 'status': 'nominal'}}\n"
            )

    text = header + "\n".join(blocks) + footer
    # Trim or pad minor overshoot (>3%) deterministically by adjusting filler comment line length
    approx_tok = estimate_tokens(text, kind="code") + template_overhead_tokens
    if approx_tok > int(target_tokens * 1.03):
        excess_blocks = int(((approx_tok - target_tokens) * CODE_BLOCK_CHARS_PER_TOK) / est_block_chars)
        removable = [
            idx for idx in range(len(blocks) - 1, -1, -1)
            if (idx + 1) != idx_primary and (idx_secondary is None or (idx + 1) != idx_secondary)
        ][:excess_blocks]
        for idx in sorted(removable, reverse=True):
            blocks.pop(idx)
        text = header + "\n".join(blocks) + footer
        approx_tok = estimate_tokens(text, kind="code") + template_overhead_tokens

    return text, approx_tok


def build_long_tier_cases(tier: str) -> list[dict[str, Any]]:
    """Return 2 deterministic needle/multi-hop cases for tier '8k', '16k', or '28k'."""
    if tier not in CONTEXT_TARGET_TOKENS:
        raise ValueError(f"Unsupported long tier '{tier}'. Choose from {sorted(CONTEXT_TARGET_TOKENS)}.")
    target = CONTEXT_TARGET_TOKENS[tier]
    tag_map = {
        "8k": ("ALPHA-8192", "OMEGA-8401", "8192", "KEYA-88", "KEYB-19"),
        "16k": ("BRAVO-1638", "THETA-1692", "16384", "KEYA-42", "KEYB-73"),
        "28k": ("CHARLIE-286", "ZETA-2891", "28672", "KEYA-61", "KEYB-34"),
    }
    val_a, _val_b, _lbl, pair_a, pair_b = tag_map[tier]

    doc_a, tok_a = build_context_document(
        target,
        f"target_tag_{tier}",
        val_a,
        doc_id=f"{tier}-needle-a",
        needle_position=0.52,
    )
    num_a = int(pair_a.split("-")[1])
    num_b = int(pair_b.split("-")[1])
    doc_b, tok_b = build_context_document(
        target,
        f"shard_code_a_{tier}",
        pair_a,
        doc_id=f"{tier}-multihop-b",
        needle_position=0.28,
        second_needle=(f"shard_code_b_{tier}", pair_b),
        second_position=0.79,
        question=(
            f"Find '{f'shard_code_a_{tier}'}' and '{f'shard_code_b_{tier}'}'. "
            "Each ends with a 2-digit integer after '-'. Reply ONLY with the SUM of those two integers."
        ),
    )
    return [
        {
            "category": f"long_{tier}",
            "task_name": f"needle_{tier}_single",
            "messages": [{"role": "user", "content": doc_a}],
            "max_tokens": 96,
            "check_contains": val_a,
            "tools": None,
            "target_context_tokens": target,
            "approx_prompt_tokens": tok_a,
        },
        {
            "category": f"long_{tier}",
            "task_name": f"multihop_{tier}_sum",
            "messages": [{"role": "user", "content": doc_b}],
            "max_tokens": 96,
            "check_contains": str(num_a + num_b),
            "tools": None,
            "target_context_tokens": target,
            "approx_prompt_tokens": tok_b,
        },
    ]


# ---------------------------------------------------------------------------
# P10: Harder discriminating tasks (code exec, bug-fix, refactor, JSON, tools)
# ---------------------------------------------------------------------------

EDIT_CONFIG_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "edit_config",
            "description": "Update an inference launch configuration parameter safely.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Config file path"},
                    "kv_type": {"type": "string", "enum": ["f16", "q8_0", "q4_0"]},
                    "ctx_size": {"type": "integer"},
                    "dry_run": {"type": "boolean"},
                },
                "required": ["path", "kv_type", "ctx_size", "dry_run"],
            },
        },
    }
]

RECORD_AB_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "record_ab_result",
            "description": "Record a single-variable A/B benchmark comparison result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "metric": {"type": "string"},
                    "baseline": {"type": "number"},
                    "candidate": {"type": "number"},
                    "improved": {"type": "boolean"},
                },
                "required": ["run_id", "metric", "baseline", "candidate", "improved"],
            },
        },
    }
]

SEARCH_LOGS_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "search_logs",
            "description": "Search structured JSONL server logs with severity filter.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "min_severity": {"type": "string", "enum": ["INFO", "WARN", "ERROR"]},
                    "max_results": {"type": "integer"},
                },
                "required": ["pattern", "min_severity", "max_results"],
            },
        },
    }
]


def build_hard_task_cases() -> list[dict[str, Any]]:
    """Return harder deterministic P10 tasks (zero LLM-as-judge)."""
    return [
        # 1. Multi-step coding: MiniLRU
        {
            "category": "hard_code",
            "task_name": "code_lru_cache",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write ONLY a Python code block defining class `MiniLRU` initialized with `capacity: int`. "
                        "Methods: `get(key, default=None)` returning the value (marking key most-recently-used) or `default`; "
                        "`put(key, value)` inserting/updating and evicting the least-recently-used key when exceeding `capacity`. "
                        "If capacity <= 0, `put` stores nothing and `get` returns `default`."
                    ),
                }
            ],
            "max_tokens": 384,
            "code_tests": (
                "c = MiniLRU(2)\n"
                "c.put('a', 1); c.put('b', 2)\n"
                "assert c.get('a') == 1\n"
                "c.put('c', 3)\n"
                "assert c.get('b') is None\n"
                "assert c.get('a') == 1 and c.get('c') == 3\n"
                "c.put('a', 10)\n"
                "c.put('d', 4)\n"
                "assert c.get('c') is None and c.get('a') == 10 and c.get('d') == 4\n"
                "z = MiniLRU(0)\n"
                "z.put('x', 9)\n"
                "assert z.get('x', -1) == -1\n"
            ),
            "tools": None,
        },
        # 2. Multi-step coding: topological sort with cycle detection
        {
            "category": "hard_code",
            "task_name": "code_topo_sort",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write ONLY a Python code block defining `topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]` "
                        "where each `(u, v)` means `u` must appear before `v`. Break ties lexicographically (smallest node name first). "
                        "Raise `ValueError` if a cycle exists."
                    ),
                }
            ],
            "max_tokens": 384,
            "code_tests": (
                "assert topo_sort(['c', 'a', 'b'], [('c', 'a'), ('b', 'a')]) == ['b', 'c', 'a']\n"
                "assert topo_sort(['x', 'y'], []) == ['x', 'y']\n"
                "try:\n"
                "    topo_sort(['a', 'b'], [('a', 'b'), ('b', 'a')])\n"
                "    raise AssertionError('expected ValueError for cycle')\n"
                "except ValueError:\n"
                "    pass\n"
            ),
            "tools": None,
        },
        # 3. Bug-find & fix: sliding window max + empty/single/k>len
        {
            "category": "hard_bugfix",
            "task_name": "bugfix_rate_limiter",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Fix ALL bugs in this Python function and return ONLY a Python code block:\n"
                        "```python\n"
                        "def allow_requests(timestamps, window_s, limit):\n"
                        "    # timestamps is sorted ascending floats; return list of bools.\n"
                        "    # A request at t is allowed if fewer than `limit` earlier ALLOWED requests\n"
                        "    # have timestamp strictly greater than t - window_s.\n"
                        "    active = []\n"
                        "    out = []\n"
                        "    for t in timestamps:\n"
                        "        active = [x for x in active if x >= t - window_s]\n"
                        "        if len(active) <= limit:\n"
                        "            out.append(True)\n"
                        "        else:\n"
                        "            out.append(False)\n"
                        "        active.append(t)\n"
                        "    return out\n"
                        "```\n"
                    ),
                }
            ],
            "max_tokens": 320,
            "code_tests": (
                "assert allow_requests([], 10, 2) == []\n"
                "assert allow_requests([0, 2, 5, 10], 10, 2) == [True, True, False, True]\n"
                "assert allow_requests([0, 1, 2, 10, 11], 10, 2) == [True, True, False, True, True]\n"
                "assert allow_requests([1, 1, 1], 5, 1) == [True, False, False]\n"
                "assert allow_requests([0, 5], 10, 0) == [False, False]\n"
            ),
            "tools": None,
        },
        # 4. Bug-find & fix: groupby aggregation ignoring None without mutating input
        {
            "category": "hard_bugfix",
            "task_name": "bugfix_groupby_avg",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Fix ALL bugs in this Python function and return ONLY a Python code block:\n"
                        "```python\n"
                        "def avg_by_key(rows, acc={}):\n"
                        "    # rows: iterable of (key, value_or_None). Return dict {key: rounded_mean_2dec}\n"
                        "    # ignoring None values and omitting keys that have zero numeric values.\n"
                        "    # Must be pure (no shared mutable default).\n"
                        "    for k, v in rows:\n"
                        "        acc[k] = acc.get(k, []) + [v]\n"
                        "    return {k: round(sum(vs)/len(vs), 2) for k, vs in acc.items()}\n"
                        "```\n"
                    ),
                }
            ],
            "max_tokens": 320,
            "code_tests": (
                "assert avg_by_key([('a', 1), ('a', 2), ('a', None), ('b', None)]) == {'a': 1.5}\n"
                "assert avg_by_key([('c', 3), ('c', 4)]) == {'c': 3.5}\n"
                "assert avg_by_key([]) == {}\n"
            ),
            "tools": None,
        },
        # 5. Refactoring: pure function preserving exact schema & non-mutation
        {
            "category": "hard_refactor",
            "task_name": "refactor_latency_summary",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Refactor the snippet below into a pure function `summarize_latencies(samples: list[float], limit_ms: float) -> dict` "
                        "that does NOT mutate `samples` and returns keys exactly: "
                        "`count` (int), `max_ms` (float|None), `over_limit` (int, strictly > limit_ms), `mean_ms` (float|None rounded to 2 decimals). "
                        "Return ONLY a Python code block.\n"
                        "```python\n"
                        "def bad(samples, limit_ms):\n"
                        "    samples.sort()\n"
                        "    c = 0\n"
                        "    for s in samples:\n"
                        "        if s >= limit_ms: c += 1\n"
                        "    return {'count': len(samples), 'max_ms': samples[-1], 'over_limit': c}\n"
                        "```\n"
                    ),
                }
            ],
            "max_tokens": 320,
            "code_tests": (
                "xs = [30.0, 10.0, 20.0]\n"
                "r = summarize_latencies(xs, 20.0)\n"
                "assert xs == [30.0, 10.0, 20.0]\n"
                "assert set(r.keys()) == {'count', 'max_ms', 'over_limit', 'mean_ms'}\n"
                "assert r == {'count': 3, 'max_ms': 30.0, 'over_limit': 1, 'mean_ms': 20.0}\n"
                "assert summarize_latencies([], 10.0) == {'count': 0, 'max_ms': None, 'over_limit': 0, 'mean_ms': None}\n"
            ),
            "tools": None,
        },
        # 6. Multi-constraint strict JSON (no fences, exact keys, derived math, enum)
        {
            "category": "hard_json",
            "task_name": "json_slo_report",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Return ONLY raw JSON (no markdown fences, no commentary) with EXACTLY these 5 keys:\n"
                        '- "model": string ("qwen4-35b-a3b")\n'
                        '- "kv_matched": boolean (true iff ctk == ctv)\n'
                        '- "vram_headroom_mb": integer (total_mb - used_mb)\n'
                        '- "status": string ("safe" if headroom >= 1500, "tight" if 500 <= headroom < 1500, else "unsafe")\n'
                        '- "flags": array of strings containing the 3 exact flags ["-fa on", "-ctk q8_0", "-ctv q8_0"]\n'
                        "Input: model=qwen4-35b-a3b, total_mb=6144, used_mb=4920, ctk=q8_0, ctv=q8_0."
                    ),
                }
            ],
            "max_tokens": 192,
            "check_json_constraints": {
                "exact_keys": ["model", "kv_matched", "vram_headroom_mb", "status", "flags"],
                "require_no_fences": True,
                "equals": {
                    "model": "qwen4-35b-a3b",
                    "kv_matched": True,
                    "vram_headroom_mb": 1224,
                    "status": "tight",
                },
                "list_exact": {"flags": ["-fa on", "-ctk q8_0", "-ctv q8_0"]},
            },
            "tools": None,
        },
        # 7. Multi-constraint strict JSON #2: config diff
        {
            "category": "hard_json",
            "task_name": "json_config_diff",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Compare baseline vs candidate and return ONLY raw JSON (no markdown fences) with EXACTLY these keys:\n"
                        '- "ub_delta": integer (candidate ub - baseline ub)\n'
                        '- "kv_changed": boolean\n'
                        '- "keys_changed": alphabetically sorted list of changed key names among ["ub", "kv", "threads", "ctx"]\n'
                        "Baseline: ub=512, kv=q8_0, threads=4, ctx=32768.\n"
                        "Candidate: ub=2048, kv=q8_0, threads=6, ctx=32768."
                    ),
                }
            ],
            "max_tokens": 160,
            "check_json_constraints": {
                "exact_keys": ["ub_delta", "kv_changed", "keys_changed"],
                "require_no_fences": True,
                "equals": {"ub_delta": 1536, "kv_changed": False},
                "list_exact": {"keys_changed": ["threads", "ub"]},
            },
            "tools": None,
        },
        # 8. Multi-arg structured tool call (4 required typed args)
        {
            "category": "hard_tool",
            "task_name": "tool_edit_config",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Call `edit_config` on path `configs/launch.json` to switch kv_type to `q8_0`, "
                        "set ctx_size to 32768, and run in dry_run mode (true)."
                    ),
                }
            ],
            "max_tokens": 160,
            "expect_tool": "edit_config",
            "expect_tool_args": {
                "path": "configs/launch.json",
                "kv_type": "q8_0",
                "ctx_size": 32768,
                "dry_run": True,
            },
            "tools": EDIT_CONFIG_TOOL,
        },
        # 9. Multi-arg structured tool call (5 required args + boolean reasoning)
        {
            "category": "hard_tool",
            "task_name": "tool_record_ab_result",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Call `record_ab_result` for run_id `p6-temp-035`, metric `ttft_p95_ms` (lower is better), "
                        "baseline 4820.5, candidate 4110.0, setting `improved` accurately."
                    ),
                }
            ],
            "max_tokens": 160,
            "expect_tool": "record_ab_result",
            "expect_tool_args": {
                "run_id": "p6-temp-035",
                "metric": "ttft_p95_ms",
                "baseline": 4820.5,
                "candidate": 4110.0,
                "improved": True,
            },
            "tools": RECORD_AB_TOOL,
        },
        # 10. Multi-arg structured tool call (3 args with enum)
        {
            "category": "hard_tool",
            "task_name": "tool_search_logs",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Call `search_logs` with pattern `page_fault`, min_severity `WARN`, and max_results 25."
                    ),
                }
            ],
            "max_tokens": 160,
            "expect_tool": "search_logs",
            "expect_tool_args": {
                "pattern": "page_fault",
                "min_severity": "WARN",
                "max_results": 25,
            },
            "tools": SEARCH_LOGS_TOOL,
        },
    ]


# ---------------------------------------------------------------------------
# P9: Response evaluation (strict tool_parsed vs json_parsed separation)
# ---------------------------------------------------------------------------

def _extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()


def _run_python_assert(code: str, tests: str) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code + "\n\n" + tests + "\n")
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0:
            return True, "PASS"
        return False, (proc.stderr or proc.stdout).strip()[:240]
    except Exception as exc:
        return False, str(exc)[:240]
    finally:
        tmp_path.unlink(missing_ok=True)


def _arg_matches(actual: Any, expected: Any) -> bool:
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(expected, int):
        return type(actual) is int and actual == expected
    if isinstance(expected, float):
        try:
            return not isinstance(actual, bool) and abs(float(actual) - expected) < 0.01
        except (TypeError, ValueError):
            return False
    return actual == expected


def evaluate_turn_detail(
    case: dict[str, Any],
    text: str,
    tool_calls: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate a turn cleanly separating structured tool calls, raw JSON, and code checks.

    Guarantees `tool_parsed` is ONLY non-None for structured OpenAI `tool_calls` tasks
    (i.e. `expect_tool` is set), never for `json_ridge` or raw-JSON tasks.
    """
    result: dict[str, Any] = {
        "tool_parsed": None,
        "json_parsed": None,
        "code_passed": None,
        "task_passed": False,
        "detail": "",
    }

    # 1. Structured OpenAI tool_calls task
    if case.get("expect_tool"):
        expected_name = str(case["expect_tool"])
        parsed_ok = False
        matched = False
        detail_parts: list[str] = []

        for tc in tool_calls:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments")
            try:
                args_obj = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                if isinstance(args_obj, dict):
                    parsed_ok = True
                else:
                    detail_parts.append(f"non-dict args={raw_args!r}")
                    continue
            except Exception as exc:
                detail_parts.append(f"bad JSON args: {exc}")
                continue

            if fn.get("name") == expected_name:
                if "expect_tool_args" in case:
                    want_map: dict[str, Any] = case["expect_tool_args"]
                    mismatches = [
                        f"{k}={args_obj.get(k)!r}!={v!r}"
                        for k, v in want_map.items()
                        if not _arg_matches(args_obj.get(k), v)
                    ]
                    if not mismatches:
                        matched = True
                        detail_parts.append(f"matched {expected_name}({len(want_map)} args)")
                    else:
                        detail_parts.append("arg mismatch: " + ", ".join(mismatches))
                elif "expect_tool_val" in case:
                    val = args_obj.get("value")
                    if _arg_matches(val, float(case["expect_tool_val"])):
                        matched = True
                        detail_parts.append(f"matched {expected_name}(value={val})")
                    else:
                        detail_parts.append(f"value={val!r}!={case['expect_tool_val']!r}")
                else:
                    matched = True
                    detail_parts.append(f"matched {expected_name}")
            else:
                detail_parts.append(f"wrong tool {fn.get('name')!r}")

        if not tool_calls:
            parsed_ok = False
            if expected_name in text or "<tool_call>" in text:
                detail_parts.append("text fallback only (not structured tool_calls)")
            else:
                detail_parts.append("no tool_calls emitted")

        result["tool_parsed"] = parsed_ok
        result["task_passed"] = matched
        result["detail"] = "; ".join(detail_parts)[:240]
        return result

    # 2. Multi-constraint strict JSON task (P10)
    if case.get("check_json_constraints"):
        spec = case["check_json_constraints"]
        stripped = (text or "").strip()
        has_fence = stripped.startswith("```")
        candidate = stripped
        if has_fence and not spec.get("require_no_fences", False):
            candidate = stripped.strip("`").removeprefix("json").strip()
        try:
            obj = json.loads(candidate)
            if not isinstance(obj, dict):
                result["json_parsed"] = False
                result["detail"] = "parsed JSON is not an object"
                return result
        except Exception as exc:
            result["json_parsed"] = False
            result["detail"] = f"strict JSON parse failed: {exc}"[:240]
            return result

        result["json_parsed"] = True
        errs: list[str] = []
        if has_fence and spec.get("require_no_fences", False):
            errs.append("markdown fence forbidden")
        if "exact_keys" in spec and set(obj.keys()) != set(spec["exact_keys"]):
            errs.append(f"keys={sorted(obj.keys())}!={sorted(spec['exact_keys'])}")
        for k, want in (spec.get("equals") or {}).items():
            if not _arg_matches(obj.get(k), want):
                errs.append(f"{k}={obj.get(k)!r}!={want!r}")
        for k, want_list in (spec.get("list_exact") or {}).items():
            if obj.get(k) != want_list:
                errs.append(f"{k}={obj.get(k)!r}!={want_list!r}")
        result["task_passed"] = len(errs) == 0
        result["detail"] = "PASS" if not errs else "; ".join(errs)[:240]
        return result

    # 3. Legacy simple JSON key task (json_ridge) -> json_parsed ONLY, tool_parsed stays None!
    if case.get("check_json_key"):
        key, want = case["check_json_key"]
        stripped = (text or "").strip()
        if stripped.startswith("```"):
            stripped = stripped.strip("`").removeprefix("json").strip()
        obj: Any = None
        parsed = False
        try:
            obj = json.loads(stripped)
            parsed = isinstance(obj, dict)
        except Exception:
            s = stripped.find("{")
            e = stripped.rfind("}")
            if s != -1 and e > s:
                try:
                    obj = json.loads(stripped[s : e + 1])
                    parsed = isinstance(obj, dict)
                except Exception:
                    parsed = False
        result["json_parsed"] = parsed
        result["task_passed"] = bool(parsed and obj.get(key) == want)
        result["detail"] = f"{key}={obj.get(key)!r}" if parsed else "invalid JSON"
        return result

    # 4. Executable Python code task
    if case.get("code_tests"):
        code = _extract_python_code(text or "")
        ok, detail = _run_python_assert(code, case["code_tests"])
        result["code_passed"] = ok
        result["task_passed"] = ok
        result["detail"] = detail
        return result

    # 5. Substring check (math, prefix recall, long needle recall)
    if case.get("check_contains") is not None:
        want = str(case["check_contains"])
        ok = want.lower() in (text or "").lower()
        result["task_passed"] = ok
        result["detail"] = f"contains({want!r})={ok}"
        return result

    result["task_passed"] = True
    result["detail"] = "ungraded"
    return result


# ---------------------------------------------------------------------------
# P9: Thinking truncation detection
# ---------------------------------------------------------------------------

def detect_truncation(res: dict[str, Any]) -> tuple[bool, str | None]:
    """Detect output truncation from finish_reason or empty final content with reasoning."""
    finish_reason = res.get("finish_reason")
    content_stripped = (res.get("text") or "").strip()
    has_tool_calls = bool(res.get("tool_calls"))
    reasoning_chars = int(res.get("reasoning_chars") or 0)

    by_length = finish_reason == "length"
    empty_after_reasoning = (not content_stripped) and (not has_tool_calls) and reasoning_chars > 0

    if by_length and empty_after_reasoning:
        return True, "length_and_empty_content_with_reasoning"
    if by_length:
        return True, "length"
    if empty_after_reasoning:
        return True, "empty_content_with_reasoning"
    return False, None


def extract_think_tags(content: str, reasoning_existing: str = "") -> tuple[str, str]:
    """Separate inline <think>...</think> tags if server returned --reasoning-format none."""
    if not content or "<think>" not in content:
        return content, reasoning_existing
    parts: list[str] = []
    if reasoning_existing:
        parts.append(reasoning_existing)
    # Closed <think>...</think> blocks
    def _repl(match: re.Match[str]) -> str:
        parts.append(match.group(1))
        return ""

    cleaned = re.sub(r"<think>(.*?)</think>", _repl, content, flags=re.DOTALL)
    # Unclosed trailing <think>... (classic truncated thinking!)
    if "<think>" in cleaned:
        before, after = cleaned.split("<think>", 1)
        parts.append(after)
        cleaned = before
    return cleaned, "".join(parts)


# ---------------------------------------------------------------------------
# P10: Deterministic weakened-config mutator
# ---------------------------------------------------------------------------

def apply_weakened_config(
    payload: dict[str, Any],
    case: dict[str, Any],
    weakened_config: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply a deterministic `--weakened-config` profile to a request payload.

    Returns `(mutated_payload, meta)` so callers record exactly what was weakened.
    """
    if weakened_config not in WEAKENED_CONFIG_PROFILES:
        raise ValueError(f"Unknown weakened_config '{weakened_config}'. Choices: {sorted(WEAKENED_CONFIG_PROFILES)}")
    out = copy.deepcopy(payload)
    meta: dict[str, Any] = {"weakened_config": weakened_config, "applied": []}
    if weakened_config == "none":
        return out, meta

    prof = WEAKENED_CONFIG_PROFILES[weakened_config]
    if prof.get("max_tokens_cap"):
        cap = int(prof["max_tokens_cap"])
        out["max_tokens"] = min(int(out.get("max_tokens") or cap), cap)
        meta["applied"].append(f"max_tokens={out['max_tokens']}")
        meta["disable_retry_bump"] = True

    if prof.get("strip_tools") and "tools" in out:
        out.pop("tools", None)
        out.pop("tool_choice", None)
        meta["applied"].append("tools_stripped")

    if prof.get("truncate_long_user_chars"):
        keep = int(prof["truncate_long_user_chars"])
        for msg in out.get("messages") or []:
            if msg.get("role") == "user" and isinstance(msg.get("content"), str) and len(msg["content"]) > keep:
                msg["content"] = msg["content"][-keep:]
                meta["applied"].append(f"user_ctx_tail={keep}")

    if prof.get("sampling_override"):
        for k, v in prof["sampling_override"].items():
            out[k] = v
        meta["applied"].append("noisy_sampling")

    return out, meta


# ---------------------------------------------------------------------------
# P14: Session context-budget compaction + cache/re-prefill classifier
# ---------------------------------------------------------------------------

@dataclass
class SessionContextManager:
    """Maintains multi-turn session history with optional context-budget compaction.

    Guarantees that the system prompt AND every pinned fact remain intact across
    compactions under both `sliding_summary` and `drop_oldest` strategies.
    """

    system_prompt: str
    pinned_facts: list[str] = field(default_factory=list)
    compact_at_tokens: int = 0
    compact_strategy: str = "sliding_summary"  # "sliding_summary" | "drop_oldest"
    keep_recent_messages: int = 6
    target_fraction: float = 0.75

    history: list[dict[str, Any]] = field(default_factory=list)
    summary_lines: list[str] = field(default_factory=list)
    pinned_markers: list[str] = field(default_factory=list)
    compaction_events: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.compact_strategy not in ("sliding_summary", "drop_oldest"):
            raise ValueError(f"Unsupported compact_strategy: {self.compact_strategy}")

    def _build_system_message(self) -> dict[str, str]:
        blocks = [self.system_prompt.strip()]
        if self.pinned_facts:
            blocks.append("PINNED_FACTS (never drop):\n" + "\n".join(f"- {f}" for f in self.pinned_facts))
        if self.compact_strategy == "sliding_summary":
            if self.pinned_markers:
                blocks.append("PRESERVED_SESSION_MARKERS:\n" + "\n".join(f"- {m}" for m in self.pinned_markers))
            if self.summary_lines:
                # Cap rolling prose lines so summary stays bounded while extracted markers stay pinned above
                kept = self.summary_lines[-24:]
                blocks.append("COMPACTED_HISTORY_SUMMARY:\n" + "\n".join(kept))
        return {"role": "system", "content": "\n\n".join(blocks)}

    def build_messages(self, next_user_msg: dict[str, Any]) -> list[dict[str, Any]]:
        return [self._build_system_message(), *self.history, next_user_msg]

    def _summarize_message(self, msg: dict[str, Any]) -> str:
        role = msg.get("role", "user")
        txt = str(msg.get("content") or "").replace("\n", " ").strip()
        # Preserve any tagged pinned markers or calibration values unconditionally across compactions
        markers = re.findall(r"(?:PIN|FACT|KEY|RECALL)_[A-Z0-9_]+=[A-Za-z0-9._-]+", txt)
        for marker in markers:
            if marker not in self.pinned_markers:
                self.pinned_markers.append(marker)
        head = txt[:96]
        if markers:
            return f"[{role}] {head}... | preserved={','.join(markers)}"
        return f"[{role}] {head}..."

    def maybe_compact(self, next_user_msg: dict[str, Any], *, turn_idx: int) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        """Return `(messages_for_turn, compaction_event_or_None)`."""
        msgs = self.build_messages(next_user_msg)
        if self.compact_at_tokens <= 0:
            return msgs, None
        est_before = estimate_messages_tokens(msgs)
        if est_before <= self.compact_at_tokens:
            return msgs, None

        target_tok = max(512, int(self.compact_at_tokens * self.target_fraction))
        dropped = 0
        min_keep = max(0, min(self.keep_recent_messages, len(self.history)))
        while len(self.history) > min_keep and estimate_messages_tokens(self.build_messages(next_user_msg)) > target_tok:
            # Drop a user+assistant (plus matching tool results) unit atomically
            if (len(self.history) - min_keep) >= 2 and self.history[0].get("role") == "user":
                remove_n = 2
                while remove_n < (len(self.history) - min_keep) and self.history[remove_n].get("role") == "tool":
                    remove_n += 1
            else:
                remove_n = 1
                while remove_n < (len(self.history) - min_keep) and self.history[remove_n].get("role") == "tool":
                    remove_n += 1
            for _ in range(remove_n):
                old = self.history.pop(0)
                dropped += 1
                if self.compact_strategy == "sliding_summary":
                    self.summary_lines.append(self._summarize_message(old))

        # Safety fallback: if still over limit and history exceeds 2 messages, drop further down to 2
        while len(self.history) > 2 and estimate_messages_tokens(self.build_messages(next_user_msg)) > self.compact_at_tokens:
            old = self.history.pop(0)
            dropped += 1
            if self.compact_strategy == "sliding_summary":
                self.summary_lines.append(self._summarize_message(old))
            while len(self.history) > 2 and self.history[0].get("role") == "tool":
                old_t = self.history.pop(0)
                dropped += 1
                if self.compact_strategy == "sliding_summary":
                    self.summary_lines.append(self._summarize_message(old_t))

        final_msgs = self.build_messages(next_user_msg)
        est_after = estimate_messages_tokens(final_msgs)
        event = {
            "turn_idx": turn_idx,
            "strategy": self.compact_strategy,
            "before_tokens_est": est_before,
            "after_tokens_est": est_after,
            "dropped_messages": dropped,
            "preserved_system_prompt": True,
            "preserved_pinned_facts": len(self.pinned_facts),
        }
        self.compaction_events.append(event)
        return final_msgs, event

    def commit_turn(self, user_msg: dict[str, Any], assistant_text: str) -> None:
        self.history.append(user_msg)
        self.history.append({"role": "assistant", "content": assistant_text})

    def commit_tool_turn(
        self,
        user_msg: dict[str, Any],
        tool_calls: list[dict[str, Any]],
        tool_result_content: str,
        *,
        assistant_content: str = "",
        turn_idx: int = 0,
    ) -> None:
        """Append atomic user -> assistant(tool_calls) -> tool result(s) history entries."""
        norm_tcs: list[dict[str, Any]] = []
        tool_msgs: list[dict[str, Any]] = []
        for j, tc in enumerate(tool_calls, start=1):
            tc_id = str(tc.get("id") or f"call_t{turn_idx}_{j}")
            fn = tc.get("function") or {}
            norm_tcs.append({
                "id": tc_id,
                "type": str(tc.get("type") or "function"),
                "function": {
                    "name": str(fn.get("name") or ""),
                    "arguments": str(fn.get("arguments") or "{}"),
                },
            })
            tool_msgs.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "content": tool_result_content,
            })
        self.history.append(user_msg)
        self.history.append({"role": "assistant", "content": assistant_content, "tool_calls": norm_tcs})
        self.history.extend(tool_msgs)


def classify_cache_event(
    *,
    cache_n: int | None,
    prompt_n: int | None,
    is_first_turn: bool,
    compacted_this_turn: bool,
    reprefill_threshold: float = 0.50,
) -> str:
    """Classify turn as `'cached'`, `'reprefill'`, or `'unknown'`."""
    if cache_n is None or prompt_n is None:
        return "reprefill" if (compacted_this_turn or is_first_turn) else "unknown"
    total = cache_n + prompt_n
    if total <= 0:
        return "unknown"
    if compacted_this_turn or is_first_turn:
        return "reprefill"
    ratio = cache_n / total
    return "cached" if ratio >= reprefill_threshold else "reprefill"


# ---------------------------------------------------------------------------
# P7: 50+ turn growing coding agent session builder (`--suite long_session`)
# ---------------------------------------------------------------------------

SESSION_PINNED_FACTS = [
    "PIN_API_PORT=8787",
    "PIN_VRAM_LIMIT_MB=6144",
    "PIN_KV_PAIR_RULE=matched",
    "PIN_BUILD_ID=b13604",
]

SESSION_SYSTEM_PROMPT = (
    "You are an autonomous coding agent benchmarking LeanLLM-6GB in a long multi-turn session. "
    "Answer accurately, write complete clean Python when asked for code, and follow tool schemas strictly. "
    "Only call the search_logs tool when the user explicitly asks to search logs; otherwise respond directly in text or code. "
    "Never fabricate values."
)

_SESSION_LONG_CODE_TASKS: list[dict[str, Any]] = [
    {
        "task_name": "session_code_kv_cache_manager",
        "prompt": (
            "Write a Python code block implementing a complete `KVCacheManager` class with docstrings and type hints:\n"
            "- `__init__(self, capacity_mb: int)` (raise `ValueError` if `capacity_mb <= 0`)\n"
            "- `allocate(self, slot_id: str, size_mb: int, pinned: bool = False) -> bool`: if `slot_id` exists, update its size/pinned status and mark MRU; "
            "evict least-recently-used UNPINNED slots as needed to fit `size_mb`; return `False` without modifying state if it still cannot fit.\n"
            "- `touch(self, slot_id: str) -> bool`: mark existing slot as MRU and return `True`, else `False`.\n"
            "- `pin(self, slot_id: str) -> bool` and `unpin(self, slot_id: str) -> bool`\n"
            "- `release(self, slot_id: str) -> bool`: remove slot and free its memory.\n"
            "- `stats(self) -> dict`: return `{'used_mb': int, 'free_mb': int, 'slots': int, 'pinned_slots': int, 'evictions': int}`.\n"
            "Return ONLY the Python code block."
        ),
        "deterministic_reply": "Implemented KVCacheManager with LRU eviction, pinning, and stats.",
        "code_tests": (
            "mgr = KVCacheManager(100)\n"
            "assert mgr.allocate('s1', 40, pinned=True) is True\n"
            "assert mgr.allocate('s2', 40) is True\n"
            "assert mgr.allocate('s3', 40) is True\n"
            "st = mgr.stats()\n"
            "assert st['used_mb'] == 80 and st['free_mb'] == 20 and st['evictions'] == 1 and st['pinned_slots'] == 1\n"
            "assert mgr.touch('s2') is False and mgr.touch('s3') is True\n"
            "assert mgr.allocate('s4', 70) is False\n"
            "assert mgr.unpin('s1') is True\n"
            "assert mgr.allocate('s4', 70) is True\n"
            "assert mgr.release('s4') is True and mgr.stats()['used_mb'] == 0\n"
        ),
    },
    {
        "task_name": "session_code_priority_batcher",
        "prompt": (
            "Write a Python code block implementing a complete `PriorityBatchScheduler` class with docstrings and type hints:\n"
            "- `__init__(self, max_batch_tokens: int, max_batch_size: int)`\n"
            "- `submit(self, req_id: str, tokens: int, priority: int = 0) -> None`: enqueue request (higher `priority` first, FIFO tie-break; raise `ValueError` if `tokens <= 0` or `tokens > max_batch_tokens` or duplicate active `req_id`).\n"
            "- `cancel(self, req_id: str) -> bool`: remove queued request if present.\n"
            "- `dispatch_next(self) -> list[str]`: greedily pack highest-priority requests (FIFO within same priority) without exceeding `max_batch_tokens` or `max_batch_size`; return list of dispatched `req_id`s.\n"
            "- `pending_count(self) -> int` and `metrics(self) -> dict` returning `{'submitted': int, 'dispatched': int, 'cancelled': int, 'pending': int}`.\n"
            "Return ONLY the Python code block."
        ),
        "deterministic_reply": "Implemented PriorityBatchScheduler with greedy token-capped packing and metrics.",
        "code_tests": (
            "s = PriorityBatchScheduler(max_batch_tokens=100, max_batch_size=2)\n"
            "s.submit('r1', 60, priority=1)\n"
            "s.submit('r2', 50, priority=5)\n"
            "s.submit('r3', 40, priority=5)\n"
            "s.submit('r4', 30, priority=1)\n"
            "assert s.cancel('r4') is True and s.cancel('missing') is False\n"
            "b1 = s.dispatch_next()\n"
            "assert b1 == ['r2', 'r3']\n"
            "b2 = s.dispatch_next()\n"
            "assert b2 == ['r1']\n"
            "assert s.pending_count() == 0\n"
            "m = s.metrics()\n"
            "assert m == {'submitted': 4, 'dispatched': 3, 'cancelled': 1, 'pending': 0}\n"
        ),
    },
    {
        "task_name": "session_code_telemetry_aggregator",
        "prompt": (
            "Write a Python code block implementing a complete `TelemetryAggregator` class with docstrings and type hints:\n"
            "- `__init__(self, ttft_slo_ms: float = 20000.0, itl_slo_ms: float = 100.0)`\n"
            "- `record(self, ttft_ms: float, itl_p95_ms: float, output_tokens: int, busy_ms: float) -> None`\n"
            "- `percentile(self, values: list[float], q: float) -> float | None`: nearest-rank percentile for `0 < q <= 100`.\n"
            "- `summary(self) -> dict`: return `{'n': int, 'ttft_p50': float|None, 'ttft_p95': float|None, 'slo_pass': int, 'fail_ttft': int, 'fail_itl': int, 'fail_both': int, 'goodput_tps': float, 'output_tps': float}` "
            "where `output_tps = total_output_tokens / (total_busy_ms / 1000)` and `goodput_tps = slo_passing_output_tokens / (total_busy_ms / 1000)` (guaranteed `goodput_tps <= output_tps`).\n"
            "Return ONLY the Python code block."
        ),
        "deterministic_reply": "Implemented TelemetryAggregator with nearest-rank percentiles and goodput invariant.",
        "code_tests": (
            "agg = TelemetryAggregator(ttft_slo_ms=20000.0, itl_slo_ms=100.0)\n"
            "agg.record(1000.0, 60.0, 100, 10000.0)\n"
            "agg.record(25000.0, 60.0, 50, 10000.0)\n"
            "agg.record(2000.0, 120.0, 50, 10000.0)\n"
            "agg.record(25000.0, 150.0, 50, 10000.0)\n"
            "sm = agg.summary()\n"
            "assert sm['n'] == 4 and sm['slo_pass'] == 1 and sm['fail_ttft'] == 1 and sm['fail_itl'] == 1 and sm['fail_both'] == 1\n"
            "assert abs(sm['output_tps'] - 6.25) < 1e-6 and abs(sm['goodput_tps'] - 2.5) < 1e-6\n"
            "assert sm['goodput_tps'] <= sm['output_tps']\n"
        ),
    },
    {
        "task_name": "session_code_task_dag",
        "prompt": (
            "Write a Python code block implementing a complete `TaskDAG` class with docstrings and type hints:\n"
            "- `__init__(self)`\n"
            "- `add_task(self, name: str, duration_ms: float, deps: list[str] | None = None) -> None`: register task with non-negative duration and optional prerequisite names.\n"
            "- `execution_waves(self) -> list[list[str]]`: return parallel execution waves (each wave sorted lexicographically; tasks run in the earliest wave after all their `deps` finish). Raise `ValueError` on missing dependency or cycle.\n"
            "- `critical_path_ms(self) -> float`: total duration along the longest dependency chain (raise `ValueError` on missing dep or cycle).\n"
            "Return ONLY the Python code block."
        ),
        "deterministic_reply": "Implemented TaskDAG with wave scheduling, cycle detection, and critical path calculation.",
        "code_tests": (
            "dag = TaskDAG()\n"
            "dag.add_task('a', 10.0)\n"
            "dag.add_task('b', 25.0, ['a'])\n"
            "dag.add_task('c', 15.0, ['a'])\n"
            "dag.add_task('d', 5.0, ['b', 'c'])\n"
            "assert dag.execution_waves() == [['a'], ['b', 'c'], ['d']]\n"
            "assert abs(dag.critical_path_ms() - 40.0) < 1e-6\n"
            "cyc = TaskDAG()\n"
            "cyc.add_task('x', 1.0, ['y']); cyc.add_task('y', 1.0, ['x'])\n"
            "try:\n"
            "    cyc.execution_waves()\n"
            "    raise AssertionError('expected ValueError')\n"
            "except ValueError:\n"
            "    pass\n"
        ),
    },
]


def _make_repo_snippet_turn(turn_idx: int, target_tokens_per_turn: int) -> tuple[str, str]:
    """Generate a deterministic realistic code-file snippet block + short assistant ack."""
    target_chars = max(200, int(target_tokens_per_turn * CODE_BLOCK_CHARS_PER_TOK))
    lines = [f"# File: server/module_{turn_idx:02d}_worker.py (turn {turn_idx})"]
    fn_i = 0
    while len("\n".join(lines)) < target_chars:
        fn_i += 1
        lines.append(
            f"def handler_{turn_idx:02d}_{fn_i:02d}(slot_id: int, batch: int = {(fn_i % 4 + 1) * 256}) -> dict:\n"
            f"    \"\"\"Telemetry worker step {fn_i} validating KV bounds and ring buffer state.\"\"\"\n"
            f"    return {{'slot': slot_id, 'batch': batch, 'kv_mb': {64 + (turn_idx + fn_i) % 16 * 8}, 'ok': True}}"
        )
    user_text = (
        f"[turn {turn_idx} context patch]\nRead and index this module snapshot. "
        f"Reply with ONLY `ACK-{turn_idx:02d}`.\n\n" + "\n".join(lines)
    )
    return user_text, f"ACK-{turn_idx:02d}"


def build_long_session_plan(
    total_turns: int = 54,
    *,
    session_max_tokens: int = 28672,
) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Build a 50+ turn growing coding agent session plan reaching ~session_max_tokens.

    Sends IDENTICAL `tools` (`SEARCH_LOGS_TOOL`) and system prompt on EVERY turn so
    KV prefix caching stays warm across tool-call boundaries (`cache_n > 0` after tool calls).
    Includes long-output coding tasks with executable unit tests and generous token budgets
    for thinking-enabled runs.
    """
    if total_turns < 1:
        raise ValueError("total_turns must be >= 1")
    # Allocate ~80% of session_max_tokens across context-patch turns so peak stays safely inside -c 32768
    patch_turns = max(1, int(round(total_turns * 0.68)))
    base_overhead = estimate_tokens(SESSION_SYSTEM_PROMPT, kind="prose") + 160
    per_patch_tok = max(180, min(720, int(((session_max_tokens * 0.80) - base_overhead) / patch_turns)))

    # Plant verifiable session facts early (turn 2, turn ~N/4) so later recall turns verify memory/compaction
    planted_facts = {
        2: ("PIN_EARLY_TOKEN=NOVA-7319", "NOVA-7319"),
        max(3, total_turns // 4): ("PIN_MID_TOKEN=QUASAR-4821", "QUASAR-4821"),
    }

    code_task_idx = 0
    steps: list[dict[str, Any]] = []
    for idx in range(1, total_turns + 1):
        if idx in planted_facts:
            fact_kv, fact_val = planted_facts[idx]
            patch_txt, ack = _make_repo_snippet_turn(idx, per_patch_tok)
            steps.append({
                "turn_idx": idx,
                "category": "session_plant",
                "task_name": f"session_plant_t{idx:02d}",
                "user_msg": {"role": "user", "content": f"Remember {fact_kv}\n{patch_txt}"},
                "deterministic_reply": f"Noted {fact_kv}. {ack}",
                "max_tokens": 512,
                "check_contains": ack,
                "tools": SEARCH_LOGS_TOOL,
            })
        elif idx % 10 == 0:
            # Multi-arg structured tool call every 10th turn
            steps.append({
                "turn_idx": idx,
                "category": "session_tool",
                "task_name": f"session_tool_t{idx:02d}",
                "user_msg": {
                    "role": "user",
                    "content": (
                        f"Call `search_logs` with pattern `turn_{idx:02d}`, min_severity `INFO`, max_results 10."
                    ),
                },
                "deterministic_reply": f"Called search_logs for turn_{idx:02d}.",
                "max_tokens": 512,
                "expect_tool": "search_logs",
                "expect_tool_args": {"pattern": f"turn_{idx:02d}", "min_severity": "INFO", "max_results": 10},
                "tools": SEARCH_LOGS_TOOL,
            })
        elif idx % 15 == 8:
            # Long-output coding task with executable unit-test verification
            ct = _SESSION_LONG_CODE_TASKS[code_task_idx % len(_SESSION_LONG_CODE_TASKS)]
            code_task_idx += 1
            steps.append({
                "turn_idx": idx,
                "category": "session_code",
                "task_name": f"{ct['task_name']}_t{idx:02d}",
                "user_msg": {"role": "user", "content": ct["prompt"]},
                "deterministic_reply": ct["deterministic_reply"],
                "max_tokens": 1536,
                "code_tests": ct["code_tests"],
                "tools": SEARCH_LOGS_TOOL,
            })
        elif idx % 10 == 5 and idx >= 15:
            # Recall pinned system invariant (must survive compaction!)
            steps.append({
                "turn_idx": idx,
                "category": "session_recall_pin",
                "task_name": f"session_recall_pin_t{idx:02d}",
                "user_msg": {
                    "role": "user",
                    "content": "What is the value of PIN_VRAM_LIMIT_MB from the pinned facts? Reply ONLY with the integer.",
                },
                "deterministic_reply": "6144",
                "max_tokens": 512,
                "check_contains": "6144",
                "tools": SEARCH_LOGS_TOOL,
            })
        elif idx == total_turns or (idx >= 20 and idx % 12 == 0):
            # Deep recall of planted early token (tests long-context retrieval OR sliding summary!)
            steps.append({
                "turn_idx": idx,
                "category": "session_recall_deep",
                "task_name": f"session_recall_early_t{idx:02d}",
                "user_msg": {
                    "role": "user",
                    "content": "What exact token was stored in PIN_EARLY_TOKEN earlier in this session? Reply ONLY with the token.",
                },
                "deterministic_reply": "NOVA-7319",
                "max_tokens": 512,
                "check_contains": "NOVA-7319",
                "tools": SEARCH_LOGS_TOOL,
            })
        elif idx % 10 == 7:
            # Strict multi-constraint JSON checkpoint
            steps.append({
                "turn_idx": idx,
                "category": "session_json",
                "task_name": f"session_json_t{idx:02d}",
                "user_msg": {
                    "role": "user",
                    "content": (
                        f'Return ONLY raw JSON (no markdown fences): {{"turn": {idx}, "port": 8787, "kv_matched": true}}'
                    ),
                },
                "deterministic_reply": json.dumps({"turn": idx, "port": 8787, "kv_matched": True}),
                "max_tokens": 512,
                "check_json_constraints": {
                    "exact_keys": ["turn", "port", "kv_matched"],
                    "require_no_fences": True,
                    "equals": {"turn": idx, "port": 8787, "kv_matched": True},
                },
                "tools": SEARCH_LOGS_TOOL,
            })
        else:
            patch_txt, ack = _make_repo_snippet_turn(idx, per_patch_tok)
            steps.append({
                "turn_idx": idx,
                "category": "session_patch",
                "task_name": f"session_patch_t{idx:02d}",
                "user_msg": {"role": "user", "content": patch_txt},
                "deterministic_reply": ack,
                "max_tokens": 512,
                "check_contains": ack,
                "tools": SEARCH_LOGS_TOOL,
            })

    return SESSION_SYSTEM_PROMPT, list(SESSION_PINNED_FACTS), steps
