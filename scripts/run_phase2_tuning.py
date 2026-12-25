#!/usr/bin/env python3
"""Phase 2 single-variable alternating A/B tuning harness for LeanLLM v0.1.0 (D13).

Enforces W4 contract (docs/swarm/CONTRACTS_RUNTIME.md §3.4 & RELEASE_PROMPT.md §6):
  - Session length: 20-24 turns (default 22) reaching >= 20,000 prompt tokens,
    including tool turns (with post-tool cache checks) and coding tasks graded
    by running real unit tests.
  - Real streaming SSE TTFT (first content / reasoning / tool-call delta, never prompt_ms).
  - 3 alternating A/B pairs per experiment: pair_order = ["A1","B1","A2","B2","A3","B3"].
  - Strictly ONE variable per experiment:
      * t1_cram:     -cram 512 vs 0
      * t2_preserve: reasoning preserve off vs on (VRAM <= 5,600 MiB)
      * t3_budget:   budget 256 vs 1024 with code_max_tokens = budget + 1024
      * t4_sampling: top-k 0 vs 20
      * t5_cms:      optional -cms default vs 2048 (only if long re-reads detected or --force-t5)
  - Carries the code-computed winner of each experiment forward into the next
    experiment's base config, recording `carried_from_config_hash`.
  - Stamps run-record-v1 with truthful fingerprint (parse_engine_fingerprint),
    config_hash, config_hash_full, raw_files (sha256 + bytes), and N/A+reason
    for unavailable metrics (never 0.0).
  - Supports --dry-run and --fake-backend for deterministic zero-GPU verification.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from leanllm.config import EngineProfile, load_local_config
from scripts import bench_runner as br
from scripts import bench_tasks as bt
from scripts.evidence_schema import (
    assert_port_free,
    build_run_record,
    canonical_config_hash,
    capture_pid_record,
    file_sha256_entry,
    na_value,
    parse_engine_fingerprint_compat,
    profile_to_request_defaults,
    stop_tracked_process,
    utc_now_iso,
)
from server.metrics_core import evaluate_all_turns_ttft_gate, make_run_id
from server.security import load_engine_key_file

_HTTP = "http"
LOG_DIR = Path(os.environ.get("LEANLLM_LOG_DIR", r"D:\leanllm-logs"))

EXPERIMENT_ORDER: tuple[str, ...] = ("t1_cram", "t2_preserve", "t3_budget", "t4_sampling", "t5_cms")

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

_FAKE_CODE_SOLUTIONS = {
    "code_lru": (
        "```python\n"
        "from collections import OrderedDict\n"
        "class LRUCache:\n"
        "    def __init__(self, capacity: int):\n"
        "        self.capacity = capacity\n"
        "        self.data = OrderedDict()\n"
        "    def get(self, key):\n"
        "        if key not in self.data:\n"
        "            return -1\n"
        "        self.data.move_to_end(key)\n"
        "        return self.data[key]\n"
        "    def put(self, key, value):\n"
        "        self.data[key] = value\n"
        "        self.data.move_to_end(key)\n"
        "        if len(self.data) > self.capacity:\n"
        "            self.data.popitem(last=False)\n"
        "```"
    ),
    "code_intervals": (
        "```python\n"
        "def merge_intervals(intervals):\n"
        "    if not intervals:\n"
        "        return []\n"
        "    pts = sorted(intervals, key=lambda x: x[0])\n"
        "    out = [list(pts[0])]\n"
        "    for s, e in pts[1:]:\n"
        "        if s <= out[-1][1]:\n"
        "            out[-1][1] = max(out[-1][1], e)\n"
        "        else:\n"
        "            out.append([s, e])\n"
        "    return out\n"
        "```"
    ),
    "code_topo": (
        "```python\n"
        "def topo_sort(nodes, edges):\n"
        "    indeg = {n: 0 for n in nodes}\n"
        "    adj = {n: [] for n in nodes}\n"
        "    for u, v in edges:\n"
        "        adj[u].append(v)\n"
        "        indeg[v] += 1\n"
        "    q = [n for n in nodes if indeg[n] == 0]\n"
        "    out = []\n"
        "    while q:\n"
        "        cur = q.pop(0)\n"
        "        out.append(cur)\n"
        "        for nxt in adj[cur]:\n"
        "            indeg[nxt] -= 1\n"
        "            if indeg[nxt] == 0:\n"
        "                q.append(nxt)\n"
        "    if len(out) != len(nodes):\n"
        "        raise ValueError('cycle')\n"
        "    return out\n"
        "```"
    ),
}


def build_tuning_code_max_tokens(reasoning_budget: int) -> int:
    """W4 T3 rule: code max_tokens = reasoning_budget + 1024 (NEVER 1024 with 1024 budget)."""
    return int(reasoning_budget) + 1024


def build_tuning_session_plan(
    session_turns: int = 22,
    *,
    target_tokens: int = 22500,
    code_max_tokens: int = 1280,
) -> list[dict[str, Any]]:
    """Build a deterministic 20-24 turn tuning session reaching >= 20,000 prompt tokens."""
    if not (20 <= int(session_turns) <= 24):
        raise ValueError(f"session_turns must be in 20..24, got {session_turns}")

    special_roles = {
        1: "anchor",
        5: "tool1",
        6: "post_tool1",
        8: "code1",
        11: "tool2",
        12: "post_tool2",
        14: "code2",
        17: "tool3",
        18: "post_tool3",
        20: "recall_pin",
        min(session_turns, 21): "code3",
    }
    patch_count = sum(1 for i in range(1, session_turns + 1) if i not in special_roles)
    per_patch_tok = max(1200, int((target_tokens - 1200) / max(1, patch_count)))

    steps: list[dict[str, Any]] = []
    for i in range(1, session_turns + 1):
        role = special_roles.get(i, "patch")
        if role == "anchor":
            steps.append({
                "turn": i,
                "tag": "anchor",
                "prompt": "Remember this session pin verbatim: PIN_KEY=DELTA-409. Reply with OK.",
                "max_tokens": 64,
                "check_contains": "OK",
                "fake_reply": "OK",
            })
        elif role.startswith("tool"):
            q = "vram" if role == "tool1" else ("status" if role == "tool2" else "commit")
            steps.append({
                "turn": i,
                "tag": role,
                "prompt": f"Call search_logs with query='{q}'.",
                "max_tokens": 256,
                "expect_tool": "search_logs",
                "fake_tool": {"id": f"call_{i}", "type": "function", "function": {"name": "search_logs", "arguments": json.dumps({"query": q})}},
            })
        elif role.startswith("post_tool"):
            steps.append({
                "turn": i,
                "tag": role,
                "prompt": "Summarize the tool result in one short sentence.",
                "max_tokens": 128,
                "fake_reply": "Telemetry reports healthy VRAM and nominal status.",
            })
        elif role == "recall_pin":
            steps.append({
                "turn": i,
                "tag": "post_tool_recall",
                "prompt": "What was the exact PIN_KEY from turn 1?",
                "max_tokens": 128,
                "check_contains": "DELTA-409",
                "fake_reply": "DELTA-409",
            })
        elif role.startswith("code"):
            c_idx = int(role[-1]) - 1
            case = CODING_CASES[c_idx]
            steps.append({
                "turn": i,
                "tag": role,
                "prompt": case["prompt"],
                "max_tokens": code_max_tokens,
                "case": case,
                "fake_reply": _FAKE_CODE_SOLUTIONS[case["id"]],
            })
        else:
            patch_txt, ack = bt._make_repo_snippet_turn(i, per_patch_tok)
            steps.append({
                "turn": i,
                "tag": f"patch_{i:02d}",
                "prompt": patch_txt,
                "max_tokens": 64,
                "check_contains": ack,
                "fake_reply": ack,
            })
    return steps


def estimate_session_peak_tokens(steps: list[dict[str, Any]]) -> int:
    msgs: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for s in steps:
        msgs.append({"role": "user", "content": s["prompt"]})
        if s.get("fake_tool"):
            msgs.append({"role": "assistant", "content": "", "tool_calls": [s["fake_tool"]]})
            msgs.append({"role": "tool", "tool_call_id": s["fake_tool"]["id"], "content": '{"matches":["ok"]}'})
        else:
            msgs.append({"role": "assistant", "content": s.get("fake_reply", "OK")})
    return bt.estimate_messages_tokens(msgs)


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


def _make_fake_streaming_client(steps: list[dict[str, Any]], *, cache_n_val: int = 16000) -> httpx.Client:
    step_by_prompt = {s["prompt"]: s for s in steps}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 32768}, "total_slots": 1})
        body = json.loads(req.content)
        msgs = body.get("messages") or []
        last_user = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")
        step = step_by_prompt.get(last_user) or {}
        prompt_est = bt.estimate_messages_tokens(msgs)
        cache_n = min(cache_n_val, max(0, prompt_est - 250))
        prompt_n = max(1, prompt_est - cache_n)
        timings = {"cache_n": cache_n, "prompt_n": prompt_n, "predicted_n": 24, "predicted_per_second": 18.4}
        usage = {"prompt_tokens": prompt_est, "completion_tokens": 24}

        events = [{"choices": [{"index": 0, "delta": {"role": "assistant"}}]}]
        if step.get("fake_tool"):
            tc = step["fake_tool"]
            events.append({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, **tc}]}}]})
            events.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], "timings": timings, "usage": usage})
        else:
            reply = str(step.get("fake_reply") or "OK")
            events.append({"choices": [{"index": 0, "delta": {"content": reply}}]})
            events.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "timings": timings, "usage": usage})
        sse = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"})

    return httpx.Client(transport=httpx.MockTransport(handler), base_url=f"{_HTTP}://127.0.0.1:8080")


def _run_session(
    client: httpx.Client,
    base_url: str,
    api_key: str | None,
    *,
    steps: list[dict[str, Any]],
    preserve_reasoning: bool,
    sampling: dict[str, Any],
    turns_jsonl_path: Path | None = None,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    turns_out: list[dict[str, Any]] = []
    vram_samples: list[float] = []
    v0 = _read_vram_mb()
    if v0 is not None:
        vram_samples.append(v0)
    ram_min = round(psutil.virtual_memory().available / (1024**3), 2)
    commit_min: float | None = None

    from scripts.preflight import read_memory_status

    c0 = read_memory_status().get("commit_headroom_gb")
    if isinstance(c0, (int, float)):
        commit_min = float(c0)

    for step in steps:
        messages.append({"role": "user", "content": step["prompt"]})
        payload: dict[str, Any] = {
            "model": "qwen4",
            "messages": messages,
            "tools": UNIFORM_TOOLS,
            "max_tokens": int(step["max_tokens"]),
            **sampling,
        }
        # Measure TTFT strictly via streaming SSE (first content/reasoning/tool-call delta)
        res = br._stream_completion(client, f"{base_url}/v1/chat/completions", payload, headers, timeout_s=600.0)
        asst_entry: dict[str, Any] = {"role": "assistant", "content": res["text"]}
        if res["tool_calls"]:
            asst_entry["tool_calls"] = res["tool_calls"]
        if preserve_reasoning and res["reasoning"]:
            asst_entry["reasoning_content"] = res["reasoning"]
        messages.append(asst_entry)
        if res["tool_calls"]:
            tc_id = res["tool_calls"][0].get("id") or f"call_{step['turn']}"
            messages.append({"role": "tool", "tool_call_id": tc_id, "content": '{"matches": ["vram=5180MiB", "status=ok"]}'})

        eval_case: dict[str, Any] = {}
        if step.get("case") is not None:
            eval_case = dict(step["case"])
        elif step.get("expect_tool"):
            eval_case = {"expect_tool": step["expect_tool"]}
        elif step.get("check_contains"):
            eval_case = {"check_contains": step["check_contains"]}
        ev = bt.evaluate_turn_detail(eval_case, res["text"], res["tool_calls"]) if eval_case else {"task_passed": True, "tool_parsed": None, "code_passed": None}

        v = _read_vram_mb()
        if v is not None:
            vram_samples.append(v)
        ram_min = min(ram_min, round(psutil.virtual_memory().available / (1024**3), 2))
        ch = read_memory_status().get("commit_headroom_gb")
        if isinstance(ch, (int, float)):
            commit_min = float(ch) if commit_min is None else min(commit_min, float(ch))

        timings = res.get("timings") or {}
        decode_tps = timings.get("predicted_per_second")
        turns_out.append({
            "turn": step["turn"],
            "tag": step["tag"],
            "ttft_ms": res["ttft_ms"],
            "total_ms": res["total_ms"],
            "itl_samples_ms": res.get("itl_samples_ms", []),
            "reported_prompt_tokens": res["reported_prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "cache_n": res["cache_n"],
            "prompt_n": res["prompt_n"],
            "decode_tps": round(float(decode_tps), 2) if isinstance(decode_tps, (int, float)) else None,
            "finish_reason": res["finish_reason"],
            "truncated": res["truncated"],
            "tool_parsed": ev.get("tool_parsed"),
            "code_passed": ev.get("code_passed"),
            "task_passed": ev.get("task_passed"),
        })

    if turns_jsonl_path is not None:
        turns_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with turns_jsonl_path.open("w", encoding="utf-8") as f:
            for t in turns_out:
                f.write(json.dumps(t) + "\n")

    ttft_gate = evaluate_all_turns_ttft_gate(turns_out, threshold_ms=20000.0)
    post_tool_caches = [t["cache_n"] for t in turns_out if t["tag"].startswith("post_tool") and t["cache_n"] is not None]
    all_caches = [t["cache_n"] for t in turns_out[1:] if t["cache_n"] is not None]
    decodes = [t["decode_tps"] for t in turns_out if t["decode_tps"] is not None]
    code_turns = [t for t in turns_out if t["code_passed"] is not None]
    tool_turns = [t for t in turns_out if t["tool_parsed"] is not None]
    prompt_toks = [t["reported_prompt_tokens"] for t in turns_out if t["reported_prompt_tokens"] is not None]

    return {
        "n_turns": len(turns_out),
        "final_prompt_tokens": prompt_toks[-1] if prompt_toks else na_value("no reported prompt_tokens"),
        "all_turns_ttft_p50_ms": ttft_gate.get("all_turns_ttft_p50_ms"),
        "all_turns_ttft_p95_ms": ttft_gate.get("all_turns_ttft_p95_ms"),
        "ttft_gate_pass": ttft_gate["passed"],
        "post_tool_cache_n": post_tool_caches,
        "mean_cache_n": round(statistics.mean(all_caches), 1) if all_caches else na_value("no cache_n reported"),
        "median_decode_tps": round(statistics.median(decodes), 2) if decodes else na_value("no decode_tps reported"),
        "code_passed": sum(1 for t in code_turns if t["code_passed"]),
        "code_total": len(code_turns),
        "tool_parsed": sum(1 for t in tool_turns if t["tool_parsed"]),
        "tool_total": len(tool_turns),
        "truncated_n": sum(1 for t in turns_out if t["truncated"]),
        "vram_peak_mb": max(vram_samples) if vram_samples else na_value("NVML unavailable"),
        "ram_avail_min_gb": ram_min,
        "commit_headroom_min_gb": commit_min if commit_min is not None else na_value("Win32 commit headroom unavailable"),
        "turns_jsonl_path": turns_jsonl_path.name if turns_jsonl_path else None,
        "turns": turns_out,
    }


def _summarize_arm(runs: list[dict[str, Any]]) -> dict[str, Any]:
    def _num_vals(key: str) -> list[float]:
        return [float(r[key]) for r in runs if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool)]

    p95s = _num_vals("all_turns_ttft_p95_ms")
    caches = _num_vals("mean_cache_n")
    decs = _num_vals("median_decode_tps")
    vrams = _num_vals("vram_peak_mb")
    return {
        "n_runs": len(runs),
        "median_ttft_p95_ms": round(statistics.median(p95s), 1) if p95s else na_value("no ttft_p95 samples"),
        "median_mean_cache_n": round(statistics.median(caches), 1) if caches else na_value("no cache_n samples"),
        "post_tool_cache_n_all": [r["post_tool_cache_n"] for r in runs],
        "median_decode_tps": round(statistics.median(decs), 2) if decs else na_value("no decode_tps samples"),
        "code_passed_total": sum(r["code_passed"] for r in runs),
        "code_total": sum(r["code_total"] for r in runs),
        "tool_parsed_total": sum(r["tool_parsed"] for r in runs),
        "tool_total": sum(r["tool_total"] for r in runs),
        "truncated_total": sum(r["truncated_n"] for r in runs),
        "vram_peak_max_mb": max(vrams) if vrams else na_value("NVML unavailable"),
        "ram_avail_min_gb": min(r["ram_avail_min_gb"] for r in runs),
    }


def _decide_single_experiment_winner(
    exp: str,
    sum_a: dict[str, Any],
    sum_b: dict[str, Any],
    prof_a: EngineProfile,
    prof_b: EngineProfile,
) -> tuple[str, EngineProfile, dict[str, Any], str]:
    def _num(d: dict[str, Any], k: str) -> float | None:
        v = d.get(k)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    if exp == "t1_cram":
        a_p95, b_p95 = _num(sum_a, "median_ttft_p95_ms"), _num(sum_b, "median_ttft_p95_ms")
        a_c, b_c = _num(sum_a, "median_mean_cache_n"), _num(sum_b, "median_mean_cache_n")
        if a_p95 is not None and b_p95 is not None and a_c is not None and b_c is not None:
            keep_b = (b_p95 <= a_p95 * 1.05) and (b_c >= a_c * 0.95)
        else:
            keep_b = False
        if keep_b:
            return "arm_b", prof_b, {"cache_ram": 0}, "cram 0 kept (no P95/cache regression)"
        return "arm_a", prof_a, {"cache_ram": 512}, "kept cram 512"

    if exp == "t2_preserve":
        a_c, b_c = _num(sum_a, "median_mean_cache_n"), _num(sum_b, "median_mean_cache_n")
        b_vram = _num(sum_b, "vram_peak_max_mb")
        keep_b = (a_c is not None and b_c is not None and b_c > a_c) and (b_vram is not None and b_vram <= 5600.0)
        if keep_b:
            return "arm_b", prof_b, {"reasoning_preserve": True}, "preserve ON kept (cache_n rose & VRAM <= 5600 MiB)"
        return "arm_a", prof_a, {"reasoning_preserve": False}, "kept --no-reasoning-preserve"

    if exp == "t3_budget":
        b_p95 = _num(sum_b, "median_ttft_p95_ms")
        keep_b = (sum_b["code_passed_total"] > sum_a["code_passed_total"]) and (b_p95 is not None and b_p95 <= 20000.0)
        if keep_b:
            return "arm_b", prof_b, {"reasoning_budget": 1024}, "budget 1024 kept (higher coding pass within 20s P95)"
        return "arm_a", prof_a, {"reasoning_budget": 256}, "kept budget 256"

    if exp == "t4_sampling":
        no_drop = (sum_b["tool_parsed_total"] >= sum_a["tool_parsed_total"]) and (sum_b["code_passed_total"] >= sum_a["code_passed_total"])
        if no_drop:
            return "arm_b", prof_b, {"top_k": 20}, "kept model-card top_k=20 preset"
        return "arm_a", prof_a, {"top_k": 0}, "reverted to top_k=0 (tool/code drop)"

    # t5_cms
    a_p95, b_p95 = _num(sum_a, "median_ttft_p95_ms"), _num(sum_b, "median_ttft_p95_ms")
    keep_b = a_p95 is not None and b_p95 is not None and b_p95 < a_p95 * 0.95
    if keep_b:
        return "arm_b", prof_b, {"checkpoint_min_step": 2048}, "kept -cms 2048 (reduced TTFT P95 >5%)"
    return "arm_a", prof_a, {"checkpoint_min_step": None}, "kept default checkpoint_min_step"


def _load_carried_base(log_dir: Path, exp: str) -> tuple[dict[str, Any], str | None, str | None]:
    idx = EXPERIMENT_ORDER.index(exp)
    overrides: dict[str, Any] = {}
    carried_from_exp: str | None = None
    carried_from_hash: str | None = None
    for prev_exp in EXPERIMENT_ORDER[:idx]:
        prev_path = log_dir / f"phase2_{prev_exp}.json"
        if not prev_path.is_file():
            continue
        prev = json.loads(prev_path.read_text(encoding="utf-8"))
        if isinstance(prev.get("winner_profile_overrides"), dict):
            overrides.update(prev["winner_profile_overrides"])
        carried_from_exp = prev_exp
        carried_from_hash = prev.get("winner_config_hash") or prev.get("config_hash")
    return overrides, carried_from_exp, carried_from_hash


def _has_long_rereads(log_dir: Path) -> bool:
    for prev_exp in EXPERIMENT_ORDER[:4]:
        p = log_dir / f"phase2_{prev_exp}.json"
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for arm_key in ("arm_a", "arm_b"):
            summ = (data.get(arm_key) or {}).get("summary") or {}
            p95 = summ.get("median_ttft_p95_ms")
            if isinstance(p95, (int, float)) and p95 > 10000.0:
                return True
    return False


def _run_variant(
    profile: EngineProfile,
    *,
    steps: list[dict[str, Any]],
    sampling: dict[str, Any],
    variant_label: str,
    log_dir: Path,
    fake_backend: bool = False,
    lora_path: str | None = None,
    port: int = 8080,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str, str, list[dict[str, Any]]]:
    req_defaults = profile_to_request_defaults(profile.fingerprint())
    req_defaults.update({k: v for k, v in sampling.items() if k in req_defaults})
    turns_path = log_dir / f"phase2_{variant_label}_turns.jsonl"
    raw_files: list[dict[str, Any]] = []

    if fake_backend:
        cmd = profile.to_llama_server_args(
            model_path="fake.gguf",
            engine_exe="llama-server",
            lora_path=lora_path,
            host="127.0.0.1",
            port=port,
        )
        lora_enabled = any(str(t) == "--lora" or str(t).startswith("--lora=") for t in cmd)
        backend_flags: dict[str, Any] = {
            "allow_compaction": False,
            "allow_nonstream_retry": False,
            "context_limit_override": None,
            "lora_enabled": lora_enabled,
            "request_timeout_s": 600.0,
        }
        fp = parse_engine_fingerprint_compat(cmd, props={"default_generation_settings": {"n_ctx": profile.ctx_size}, "total_slots": 1}, request_defaults=req_defaults)
        fp["lora_enabled"] = lora_enabled
        h16, h64 = canonical_config_hash({"backend_type": "llamacpp", "engine_args": cmd, "request_defaults": req_defaults, "backend_flags": backend_flags})
        with _make_fake_streaming_client(steps) as client:
            run_data = _run_session(
                client,
                f"{_HTTP}://127.0.0.1:{port}",
                None,
                steps=steps,
                preserve_reasoning=profile.reasoning_preserve,
                sampling=sampling,
                turns_jsonl_path=turns_path,
            )
        raw_files.append(file_sha256_entry(turns_path))
        return run_data, fp, backend_flags, h16, h64, raw_files

    assert_port_free("127.0.0.1", port, role="llama-server")
    cfg = load_local_config()
    eff_lora = lora_path if lora_path is not None else cfg.get("lora_path")
    engine_key = load_engine_key_file(cfg["api_key_file"], repo_root=REPO_ROOT)
    cmd = profile.to_llama_server_args(
        model_path=cfg["model_path"],
        engine_exe=cfg["engine_exe"],
        lora_path=eff_lora,
        api_key_file=cfg["api_key_file"],
        host="127.0.0.1",
        port=port,
    )
    lora_enabled = any(str(t) == "--lora" or str(t).startswith("--lora=") for t in cmd)
    backend_flags = {
        "allow_compaction": False,
        "allow_nonstream_retry": False,
        "context_limit_override": None,
        "lora_enabled": lora_enabled,
        "request_timeout_s": 600.0,
    }
    h16, h64 = canonical_config_hash({"backend_type": "llamacpp", "engine_args": cmd, "request_defaults": req_defaults, "backend_flags": backend_flags})
    log_file_path = log_dir / f"phase2_{variant_label}.log"
    log_file = log_file_path.open("w", encoding="utf-8")
    base_url = f"{_HTTP}://127.0.0.1:{port}"
    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=log_file, stderr=subprocess.STDOUT)
    pid_rec = capture_pid_record(proc.pid, role="llama-server")
    try:
        if not _wait_health(f"{base_url}/health", {"Authorization": f"Bearer {engine_key}"}, timeout_s=120.0):
            raise RuntimeError(f"llama-server failed to start for {variant_label}")
        props_snap: dict[str, Any] | None = None
        try:
            rp = httpx.get(f"{base_url}/props", headers={"Authorization": f"Bearer {engine_key}"}, timeout=5.0)
            if rp.status_code == 200:
                props_snap = rp.json()
        except Exception:
            props_snap = None
        fp = parse_engine_fingerprint_compat(cmd, props=props_snap, request_defaults=req_defaults)
        fp["lora_enabled"] = lora_enabled
        with httpx.Client(timeout=600.0) as client:
            run_data = _run_session(
                client,
                base_url,
                engine_key,
                steps=steps,
                preserve_reasoning=profile.reasoning_preserve,
                sampling=sampling,
                turns_jsonl_path=turns_path,
            )
    finally:
        stop_tracked_process(pid_rec["pid"], pid_rec["create_time"], timeout_s=10.0)
        log_file.close()
        time.sleep(1.5)

    raw_files.append(file_sha256_entry(turns_path))
    if log_file_path.is_file():
        raw_files.append(file_sha256_entry(log_file_path))
    return run_data, fp, backend_flags, h16, h64, raw_files


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 2 single-variable alternating A/B tuning harness")
    ap.add_argument("--exp", required=True, choices=list(EXPERIMENT_ORDER))
    ap.add_argument("--pairs", type=int, default=3, help="Number of alternating A/B pairs (default: 3)")
    ap.add_argument("--session-turns", type=int, default=22, help="Session turns (20..24, default: 22)")
    ap.add_argument("--target-tokens", type=int, default=22500, help="Target peak prompt tokens (>=20000)")
    ap.add_argument("--log-dir", default=str(LOG_DIR))
    ap.add_argument("--cram", type=int, default=None)
    ap.add_argument("--reasoning-preserve", action="store_true", default=None)
    ap.add_argument("--no-reasoning-preserve", action="store_true", default=False)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--lora", default=None, help="Optional LoRA path override (defaults to local.json lora_path in live mode).")
    ap.add_argument("--force-t5", action="store_true", default=False)
    ap.add_argument("--fake-backend", action="store_true", default=False)
    ap.add_argument("--dry-run", action="store_true", default=False)
    args = ap.parse_args(argv)

    log_dir = Path(args.log_dir)
    if args.exp == "t5_cms" and not args.force_t5 and not args.dry_run and not _has_long_rereads(log_dir):
        print(json.dumps({"experiment": "t5_cms", "status": "UNTESTED", "reason": "No long re-reads (>10s TTFT P95) detected in T1-T4 logs."}))
        return 3

    carried_overrides, carried_from_exp, carried_from_hash = _load_carried_base(log_dir, args.exp)
    base_fields = EngineProfile(name="loq-6gb-base", description="Phase 2 control").fingerprint()
    base_fields.update(carried_overrides)
    if args.cram is not None:
        base_fields["cache_ram"] = args.cram
    if args.no_reasoning_preserve:
        base_fields["reasoning_preserve"] = False
    elif args.reasoning_preserve is True:
        base_fields["reasoning_preserve"] = True
    if args.budget is not None:
        base_fields["reasoning_budget"] = args.budget
    if args.top_k is not None:
        base_fields["top_k"] = args.top_k
    base_prof = EngineProfile(**base_fields)

    def _sampling_for(prof: EngineProfile) -> dict[str, Any]:
        return {
            "temperature": prof.temp,
            "top_k": prof.top_k,
            "top_p": prof.top_p,
            "min_p": prof.min_p,
            "repeat_penalty": prof.repeat_penalty,
        }

    if args.exp == "t1_cram":
        variable = "cache_ram"
        name_a, prof_a = "cram512", EngineProfile(**{**base_prof.fingerprint(), "cache_ram": 512})
        name_b, prof_b = "cram0", EngineProfile(**{**base_prof.fingerprint(), "cache_ram": 0})
    elif args.exp == "t2_preserve":
        variable = "reasoning_preserve"
        name_a, prof_a = "no_preserve", EngineProfile(**{**base_prof.fingerprint(), "reasoning_preserve": False})
        name_b, prof_b = "preserve_on", EngineProfile(**{**base_prof.fingerprint(), "reasoning_preserve": True})
    elif args.exp == "t3_budget":
        variable = "reasoning_budget"
        name_a, prof_a = "budget256", EngineProfile(**{**base_prof.fingerprint(), "reasoning_budget": 256})
        name_b, prof_b = "budget1024", EngineProfile(**{**base_prof.fingerprint(), "reasoning_budget": 1024})
    elif args.exp == "t4_sampling":
        variable = "top_k"
        name_a, prof_a = "topk0_old", EngineProfile(**{**base_prof.fingerprint(), "top_k": 0})
        name_b, prof_b = "topk20_card", EngineProfile(**{**base_prof.fingerprint(), "top_k": 20})
    else:
        variable = "checkpoint_min_step"
        name_a, prof_a = "cms_default", EngineProfile(**{**base_prof.fingerprint(), "checkpoint_min_step": None})
        name_b, prof_b = "cms_2048", EngineProfile(**{**base_prof.fingerprint(), "checkpoint_min_step": 2048})

    samp_a = _sampling_for(prof_a)
    samp_b = _sampling_for(prof_b)
    code_max_a = build_tuning_code_max_tokens(prof_a.reasoning_budget)
    code_max_b = build_tuning_code_max_tokens(prof_b.reasoning_budget)
    steps_a = build_tuning_session_plan(args.session_turns, target_tokens=args.target_tokens, code_max_tokens=code_max_a)
    steps_b = build_tuning_session_plan(args.session_turns, target_tokens=args.target_tokens, code_max_tokens=code_max_b)
    pair_order = [lbl for i in range(1, args.pairs + 1) for lbl in (f"A{i}", f"B{i}")]
    peak_est = estimate_session_peak_tokens(steps_a)

    if args.dry_run:
        plan = {
            "experiment": args.exp,
            "variable": variable,
            "pairs": args.pairs,
            "pair_order": pair_order,
            "session_turns": args.session_turns,
            "peak_approx_prompt_tokens": peak_est,
            "carried_from_experiment": carried_from_exp,
            "carried_from_config_hash": carried_from_hash,
            "arm_a": {"name": name_a, "code_max_tokens": code_max_a, "reasoning_budget": prof_a.reasoning_budget},
            "arm_b": {"name": name_b, "code_max_tokens": code_max_b, "reasoning_budget": prof_b.reasoning_budget},
        }
        print(json.dumps(plan, indent=2))
        return 0

    log_dir.mkdir(parents=True, exist_ok=True)
    started_at = utc_now_iso()
    t0 = time.monotonic()
    runs_a: list[dict[str, Any]] = []
    runs_b: list[dict[str, Any]] = []
    raw_files: list[dict[str, Any]] = []
    fp_a: dict[str, Any] = {}
    fp_b: dict[str, Any] = {}
    bf_a: dict[str, Any] = {}
    bf_b: dict[str, Any] = {}
    h16_a = h64_a = h16_b = h64_b = ""

    for i in range(1, args.pairs + 1):
        ra, fp_a, bf_a, h16_a, h64_a, rf_a = _run_variant(
            prof_a, steps=steps_a, sampling=samp_a, variant_label=f"{args.exp}_{name_a}_r{i}", log_dir=log_dir, fake_backend=args.fake_backend, lora_path=args.lora
        )
        runs_a.append(ra)
        raw_files.extend(rf_a)

        rb, fp_b, bf_b, h16_b, h64_b, rf_b = _run_variant(
            prof_b, steps=steps_b, sampling=samp_b, variant_label=f"{args.exp}_{name_b}_r{i}", log_dir=log_dir, fake_backend=args.fake_backend, lora_path=args.lora
        )
        runs_b.append(rb)
        raw_files.extend(rf_b)

    if bf_a.get("lora_enabled") != bf_b.get("lora_enabled"):
        raise RuntimeError(f"Arm A/B disagree on lora_enabled: {bf_a.get('lora_enabled')} vs {bf_b.get('lora_enabled')}")

    sum_a = _summarize_arm(runs_a)
    sum_b = _summarize_arm(runs_b)
    winner_arm, winner_prof, winner_overrides, winner_reason = _decide_single_experiment_winner(args.exp, sum_a, sum_b, prof_a, prof_b)
    winner_h16, winner_h64 = (h16_a, h64_a) if winner_arm == "arm_a" else (h16_b, h64_b)
    winner_bf = bf_a if winner_arm == "arm_a" else bf_b

    ended_at = utc_now_iso()
    wall_s = round(time.monotonic() - t0, 3)
    record = build_run_record(
        run_id=make_run_id("llamacpp", f"phase2-{args.exp}"),
        run_type="tuning_pair",
        status="PASS",
        config_hash=winner_h16,
        config_hash_full=winner_h64,
        config_source="tuning_sweep",
        fingerprint=fp_a if winner_arm == "arm_a" else fp_b,
        started_at=started_at,
        ended_at=ended_at,
        wall_s=wall_s,
        raw_files=raw_files,
        summary={"winner_arm": winner_arm, "winner_reason": winner_reason, "peak_approx_prompt_tokens": peak_est},
        extra={
            "experiment": args.exp,
            "variable": variable,
            "timestamp_utc": ended_at,
            "pairs": args.pairs,
            "pair_order": pair_order,
            "session_turns": args.session_turns,
            "carried_from_experiment": carried_from_exp,
            "carried_from_config_hash": carried_from_hash,
            "backend_flags": winner_bf,
            "winner_arm": winner_arm,
            "winner_reason": winner_reason,
            "winner_profile_overrides": winner_overrides,
            "winner_config_hash": winner_h16,
            "winner_config_hash_full": winner_h64,
            "arm_a": {
                "name": name_a,
                "config_hash": h16_a,
                "config_hash_full": h64_a,
                "code_max_tokens": code_max_a,
                "backend_flags": bf_a,
                "fingerprint": fp_a,
                "summary": sum_a,
                "runs": runs_a,
            },
            "arm_b": {
                "name": name_b,
                "config_hash": h16_b,
                "config_hash_full": h64_b,
                "code_max_tokens": code_max_b,
                "backend_flags": bf_b,
                "fingerprint": fp_b,
                "summary": sum_b,
                "runs": runs_b,
            },
        },
    )
    out_path = log_dir / f"phase2_{args.exp}.json"
    out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"experiment": args.exp, "winner_arm": winner_arm, "winner_config_hash": winner_h16, "saved_to": out_path.name}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
