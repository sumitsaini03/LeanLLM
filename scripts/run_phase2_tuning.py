#!/usr/bin/env python3
"""Phase 2 single-variable alternating A/B tuning harness for LeanLLM v0.1.0.

Changes ONE variable at a time across 3 alternating A/B pairs (A1, B1, A2, B2, A3, B3)
against a same-day control on llama-server b13604 (--fit off, --api-key-file outside repo,
--reasoning-budget-message).

Each run executes an 8-turn stateful multi-turn session with uniform tool schema:
  - Turn 1: System + context anchor (PIN_KEY=DELTA-409)
  - Turn 2: Tool call (search_logs)
  - Turn 3: Post-tool continuation (measures post-tool cache_n!)
  - Turn 4: Coding task #1 (KVCacheManager-style LRU cache with unit tests)
  - Turn 5: Coding task #2 (TokenBucket rate limiter with unit tests)
  - Turn 6: Tool call (search_logs)
  - Turn 7: Post-tool recall of PIN_KEY + cache_n check
  - Turn 8: Coding task #3 (DAG topological sort with cycle detection + unit tests)

Usage:
    python scripts/run_phase2_tuning.py --exp t1_cram --pairs 3
    python scripts/run_phase2_tuning.py --exp t2_preserve --pairs 3 --cram 0
    python scripts/run_phase2_tuning.py --exp t3_budget --pairs 3 --cram 0 --no-reasoning-preserve
    python scripts/run_phase2_tuning.py --exp t4_sampling --pairs 3 --cram 0 --budget 256
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from leanllm.config import EngineProfile, load_local_config
from scripts.bench_tasks import evaluate_turn_detail
from scripts.preflight import read_memory_status
from server.metrics_core import evaluate_all_turns_ttft_gate
from server.security import load_engine_key_file

_HTTP = "http"
LOG_DIR = Path(os.environ.get("LEANLLM_LOG_DIR", r"D:\leanllm-logs"))

UNIFORM_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_logs",
            "description": "Search local engine telemetry logs for a keyword.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }
]

SYSTEM_PROMPT = (
    "You are a concise, accurate systems engineering assistant. "
    "When asked to call a tool, emit a valid structured tool call. "
    "When asked to write Python code, output a single ```python code block with clean, self-contained code."
)

CODING_CASES = [
    {
        "id": "code_lru",
        "prompt": (
            "Write a Python class `LRUCache(capacity: int)` with `get(key)` (returns -1 if missing) "
            "and `put(key, value)` in O(1) time using `collections.OrderedDict`."
        ),
        "code_tests": (
            "c = LRUCache(2)\n"
            "c.put('a', 1); c.put('b', 2)\n"
            "assert c.get('a') == 1\n"
            "c.put('c', 3)\n"
            "assert c.get('b') == -1\n"
            "assert c.get('c') == 3\n"
            "c.put('a', 10)\n"
            "assert c.get('a') == 10\n"
        ),
    },
    {
        "id": "code_intervals",
        "prompt": (
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
            "that merges all overlapping `[start, end]` intervals and returns them sorted by start."
        ),
        "code_tests": (
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]\n"
        ),
    },
    {
        "id": "code_topo",
        "prompt": (
            "Write a Python function `topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]` "
            "returning a valid topological ordering (each `(u, v)` means `u` before `v`), "
            "or raising `ValueError` if a cycle exists."
        ),
        "code_tests": (
            "order = topo_sort(['a','b','c','d'], [('a','b'),('a','c'),('b','d'),('c','d')])\n"
            "assert set(order) == {'a','b','c','d'}\n"
            "assert order.index('a') < order.index('b') < order.index('d')\n"
            "assert order.index('a') < order.index('c') < order.index('d')\n"
            "try:\n"
            "    topo_sort(['x','y'], [('x','y'),('y','x')])\n"
            "    assert False, 'expected ValueError'\n"
            "except ValueError:\n"
            "    pass\n"
        ),
    },
]


def _read_vram_mb() -> float | None:
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return round(pynvml.nvmlDeviceGetMemoryInfo(h).used / (1024 * 1024), 1)
    except Exception:
        return None


def _wait_health(url: str, headers: dict[str, str], timeout_s: float = 120.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if httpx.get(url, headers=headers, timeout=3.0).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def _run_session(
    base_url: str,
    api_key: str,
    *,
    preserve_reasoning: bool,
    sampling: dict[str, Any],
    max_tokens_code: int = 1024,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    turns_out: list[dict[str, Any]] = []
    vram_peak = _read_vram_mb() or 0.0
    ram_min = round(psutil.virtual_memory().available / (1024**3), 2)
    commit_min = read_memory_status().get("commit_headroom_gb")

    def _call(user_msg: str, *, max_tokens: int, case: dict[str, Any] | None = None, expect_tool: str | None = None, check_contains: str | None = None, tag: str = "") -> None:
        nonlocal vram_peak, ram_min, commit_min
        messages.append({"role": "user", "content": user_msg})
        body: dict[str, Any] = {
            "model": "qwen4",
            "messages": messages,
            "tools": UNIFORM_TOOLS,
            "max_tokens": max_tokens,
            **sampling,
        }
        t0 = time.perf_counter()
        r = httpx.post(f"{base_url}/v1/chat/completions", headers=headers, json=body, timeout=180.0)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        data = r.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content")
        tool_calls = msg.get("tool_calls") or []
        finish_reason = choice.get("finish_reason")
        timings = data.get("timings") or {}
        prompt_ms = timings.get("prompt_ms")
        ttft_ms = round(float(prompt_ms), 1) if isinstance(prompt_ms, (int, float)) else wall_ms
        cache_n = timings.get("cache_n")
        decode_tps = timings.get("predicted_per_second")

        # Append assistant turn (preserve reasoning_content when testing preserve mode)
        asst_entry: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            asst_entry["tool_calls"] = tool_calls
        if preserve_reasoning and reasoning:
            asst_entry["reasoning_content"] = reasoning
        messages.append(asst_entry)

        # If tool call emitted, append deterministic tool response so history stays valid
        if tool_calls:
            tc_id = tool_calls[0].get("id") or "call_1"
            messages.append({"role": "tool", "tool_call_id": tc_id, "content": '{"matches": ["vram=5180MiB", "status=ok"]}'})

        eval_case: dict[str, Any] = {}
        if case is not None:
            eval_case = dict(case)
        elif expect_tool:
            eval_case = {"expect_tool": expect_tool}
        elif check_contains:
            eval_case = {"check_contains": check_contains}
        ev = evaluate_turn_detail(eval_case, content, tool_calls) if eval_case else {"task_passed": True, "tool_parsed": None, "code_passed": None}

        v = _read_vram_mb()
        if v is not None:
            vram_peak = max(vram_peak, v)
        ra = round(psutil.virtual_memory().available / (1024**3), 2)
        ram_min = min(ram_min, ra)
        ch = read_memory_status().get("commit_headroom_gb")
        if isinstance(ch, (int, float)):
            commit_min = ch if commit_min is None else min(commit_min, ch)

        turns_out.append({
            "turn": len(turns_out) + 1,
            "tag": tag,
            "ttft_ms": ttft_ms,
            "wall_ms": wall_ms,
            "cache_n": cache_n,
            "prompt_n": timings.get("prompt_n"),
            "predicted_n": timings.get("predicted_n"),
            "decode_tps": round(float(decode_tps), 2) if isinstance(decode_tps, (int, float)) else None,
            "finish_reason": finish_reason,
            "truncated": finish_reason == "length",
            "tool_parsed": ev.get("tool_parsed"),
            "code_passed": ev.get("code_passed"),
            "task_passed": ev.get("task_passed"),
        })

    _call("Remember this session pin verbatim: PIN_KEY=DELTA-409. Reply with OK.", max_tokens=64, check_contains="OK", tag="anchor")
    _call("Call search_logs with query='vram'.", max_tokens=256, expect_tool="search_logs", tag="tool1")
    _call("Summarize the tool result in one short sentence.", max_tokens=128, tag="post_tool1")
    _call(CODING_CASES[0]["prompt"], max_tokens=max_tokens_code, case=CODING_CASES[0], tag="code1")
    _call(CODING_CASES[1]["prompt"], max_tokens=max_tokens_code, case=CODING_CASES[1], tag="code2")
    _call("Call search_logs with query='status'.", max_tokens=256, expect_tool="search_logs", tag="tool2")
    _call("What was the exact PIN_KEY from turn 1?", max_tokens=128, check_contains="DELTA-409", tag="post_tool2_recall")
    _call(CODING_CASES[2]["prompt"], max_tokens=max_tokens_code, case=CODING_CASES[2], tag="code3")

    ttft_gate = evaluate_all_turns_ttft_gate(turns_out, threshold_ms=20000.0)
    post_tool_caches = [t["cache_n"] for t in turns_out if t["tag"].startswith("post_tool") and t["cache_n"] is not None]
    all_caches = [t["cache_n"] for t in turns_out[1:] if t["cache_n"] is not None]
    decodes = [t["decode_tps"] for t in turns_out if t["decode_tps"] is not None]
    code_turns = [t for t in turns_out if t["code_passed"] is not None]
    tool_turns = [t for t in turns_out if t["tool_parsed"] is not None]

    return {
        "n_turns": len(turns_out),
        "all_turns_ttft_p50_ms": ttft_gate.get("all_turns_ttft_p50_ms"),
        "all_turns_ttft_p95_ms": ttft_gate.get("all_turns_ttft_p95_ms"),
        "ttft_gate_pass": ttft_gate["passed"],
        "post_tool_cache_n": post_tool_caches,
        "mean_cache_n": round(statistics.mean(all_caches), 1) if all_caches else 0.0,
        "median_decode_tps": round(statistics.median(decodes), 2) if decodes else None,
        "code_passed": sum(1 for t in code_turns if t["code_passed"]),
        "code_total": len(code_turns),
        "tool_parsed": sum(1 for t in tool_turns if t["tool_parsed"]),
        "tool_total": len(tool_turns),
        "truncated_n": sum(1 for t in turns_out if t["truncated"]),
        "vram_peak_mb": vram_peak,
        "ram_avail_min_gb": ram_min,
        "commit_headroom_min_gb": commit_min,
        "turns": turns_out,
    }


def _run_variant(profile: EngineProfile, *, sampling: dict[str, Any], variant_label: str) -> dict[str, Any]:
    cfg = load_local_config()
    engine_key = load_engine_key_file(cfg["api_key_file"], repo_root=REPO_ROOT)
    cmd = profile.to_llama_server_args(
        model_path=cfg["model_path"],
        engine_exe=cfg["engine_exe"],
        lora_path=cfg.get("lora_path"),
        api_key_file=cfg["api_key_file"],
        host="127.0.0.1",
        port=8080,
    )
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = (LOG_DIR / f"phase2_{variant_label}.log").open("w", encoding="utf-8")
    base_url = f"{_HTTP}://127.0.0.1:8080"
    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=log_file, stderr=subprocess.STDOUT)
    try:
        if not _wait_health(f"{base_url}/health", {"Authorization": f"Bearer {engine_key}"}, timeout_s=120.0):
            raise RuntimeError(f"llama-server failed to start for {variant_label}")
        return _run_session(base_url, engine_key, preserve_reasoning=profile.reasoning_preserve, sampling=sampling)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_file.close()
        time.sleep(1.5)


def _summarize_arm(runs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n_runs": len(runs),
        "median_ttft_p95_ms": round(statistics.median(r["all_turns_ttft_p95_ms"] for r in runs), 1),
        "median_mean_cache_n": round(statistics.median(r["mean_cache_n"] for r in runs), 1),
        "post_tool_cache_n_all": [r["post_tool_cache_n"] for r in runs],
        "median_decode_tps": round(statistics.median(r["median_decode_tps"] for r in runs if r["median_decode_tps"]), 2),
        "code_passed_total": sum(r["code_passed"] for r in runs),
        "code_total": sum(r["code_total"] for r in runs),
        "tool_parsed_total": sum(r["tool_parsed"] for r in runs),
        "tool_total": sum(r["tool_total"] for r in runs),
        "truncated_total": sum(r["truncated_n"] for r in runs),
        "vram_peak_max_mb": max(r["vram_peak_mb"] for r in runs),
        "ram_avail_min_gb": min(r["ram_avail_min_gb"] for r in runs),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 2 single-variable alternating A/B tuning harness")
    ap.add_argument("--exp", required=True, choices=["t1_cram", "t2_preserve", "t3_budget", "t4_sampling"])
    ap.add_argument("--pairs", type=int, default=3, help="Number of alternating A/B pairs (default: 3)")
    ap.add_argument("--cram", type=int, default=512)
    ap.add_argument("--reasoning-preserve", action="store_true", default=False)
    ap.add_argument("--budget", type=int, default=256)
    args = ap.parse_args()

    base_sampling = {"temperature": 0.35, "top_k": 20, "top_p": 0.9, "min_p": 0.0, "repeat_penalty": 1.0}
    alt_sampling = {"temperature": 0.35, "top_k": 0, "top_p": 0.9, "min_p": 0.0, "repeat_penalty": 1.0}

    base_prof = EngineProfile(
        name="loq-6gb-base",
        description="Phase 2 control",
        cache_ram=args.cram,
        reasoning_preserve=args.reasoning_preserve,
        reasoning_budget=args.budget,
    )

    if args.exp == "t1_cram":
        name_a, prof_a, samp_a = "cram512", EngineProfile(**{**base_prof.fingerprint(), "cache_ram": 512}), base_sampling
        name_b, prof_b, samp_b = "cram0", EngineProfile(**{**base_prof.fingerprint(), "cache_ram": 0}), base_sampling
    elif args.exp == "t2_preserve":
        name_a, prof_a, samp_a = "no_preserve", EngineProfile(**{**base_prof.fingerprint(), "reasoning_preserve": False}), base_sampling
        name_b, prof_b, samp_b = "preserve_on", EngineProfile(**{**base_prof.fingerprint(), "reasoning_preserve": True}), base_sampling
    elif args.exp == "t3_budget":
        name_a, prof_a, samp_a = "budget256", EngineProfile(**{**base_prof.fingerprint(), "reasoning_budget": 256}), base_sampling
        name_b, prof_b, samp_b = "budget1024", EngineProfile(**{**base_prof.fingerprint(), "reasoning_budget": 1024}), base_sampling
    else:
        name_a, prof_a, samp_a = "topk0_old", base_prof, alt_sampling
        name_b, prof_b, samp_b = "topk20_card", base_prof, base_sampling

    runs_a: list[dict[str, Any]] = []
    runs_b: list[dict[str, Any]] = []
    for i in range(1, args.pairs + 1):
        print(f"[{args.exp}] Pair {i}/{args.pairs} — Arm A ({name_a})", flush=True)
        ra = _run_variant(prof_a, sampling=samp_a, variant_label=f"{args.exp}_{name_a}_r{i}")
        runs_a.append(ra)
        print(f"  -> A{i}: p95={ra['all_turns_ttft_p95_ms']}ms cache={ra['mean_cache_n']} post_tool={ra['post_tool_cache_n']} code={ra['code_passed']}/{ra['code_total']} tool={ra['tool_parsed']}/{ra['tool_total']} dec={ra['median_decode_tps']} ram_min={ra['ram_avail_min_gb']}GB", flush=True)

        print(f"[{args.exp}] Pair {i}/{args.pairs} — Arm B ({name_b})", flush=True)
        rb = _run_variant(prof_b, sampling=samp_b, variant_label=f"{args.exp}_{name_b}_r{i}")
        runs_b.append(rb)
        print(f"  -> B{i}: p95={rb['all_turns_ttft_p95_ms']}ms cache={rb['mean_cache_n']} post_tool={rb['post_tool_cache_n']} code={rb['code_passed']}/{rb['code_total']} tool={rb['tool_parsed']}/{rb['tool_total']} dec={rb['median_decode_tps']} ram_min={rb['ram_avail_min_gb']}GB", flush=True)

    result = {
        "experiment": args.exp,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "pairs": args.pairs,
        "arm_a": {"name": name_a, "summary": _summarize_arm(runs_a), "runs": runs_a},
        "arm_b": {"name": name_b, "summary": _summarize_arm(runs_b), "runs": runs_b},
    }
    out_path = LOG_DIR / f"phase2_{args.exp}.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"experiment": args.exp, "arm_a": result["arm_a"]["summary"], "arm_b": result["arm_b"]["summary"], "saved_to": str(out_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
