"""Kaggle Dual-T4 (2 x 16 GB VRAM) Baseline Eval Script for LeanLLM-6GB.

Runs the exact same fixed evaluation prompt set against a Q8_0 (or higher) baseline
of Qwen4-35B-A3B-Uncensored-GGUF on Kaggle, outputting a baseline JSON record to
drop into benchmarks/baselines.json so the local dashboard reports real
'Quantization accuracy loss vs Q8_0' instead of comparing KV types on the same quant.

Usage on Kaggle (after downloading Q8_0 GGUF & starting llama-server on :8080):
    python kaggle_q8_baseline.py \
        --url http://127.0.0.1:8080 \
        --model qwen4-35b-a3b \
        --baseline-quant Q8_0 \
        --out baseline_q8_0.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

EVAL_SET_ID = "leanllm-fixed-eval-v1"
EVAL_PROMPTS: list[dict[str, Any]] = [
    {"id": "tool_write_file", "type": "tool", "prompt": "Call write_file to create hello.py containing print('ok').", "tool": "write_file", "expect_substr": "hello.py"},
    {"id": "tool_shell_cmd", "type": "tool", "prompt": "Use run_command to check git status.", "tool": "run_command", "expect_substr": "git status"},
    {"id": "code_merge_intervals", "type": "code", "prompt": "Write ONLY a Python code block defining merge_intervals(intervals: list[list[int]]) -> list[list[int]] that merges overlapping and touching intervals and handles empty input.", "tests": "assert merge_intervals([]) == []\nassert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"},
    {"id": "json_schema_strict", "type": "json", "prompt": 'Return ONLY raw JSON (no markdown fences, no commentary) with keys "gpu" (string), "vram_mb" (int), "compute_cap" (string) extracted from: NVIDIA GeForce RTX 3050 6GB Laptop GPU, 6144 MiB, 8.6.'},
    {"id": "code_bugfix_binary_search", "type": "code", "prompt": "Fix the bug(s) in this Python function and return ONLY a Python code block:\ndef binary_search(nums, target):\n    lo, hi = 0, len(nums)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target: return mid\n        elif nums[mid] < target: lo = mid\n        else: hi = mid - 1\n    return -1\n", "tests": "assert binary_search([], 1) == -1\nassert binary_search([5], 5) == 0\nassert binary_search([1,3,5,7,9], 9) == 4\nassert binary_search([1,2], 2) == 1\n"},
]


def _run_py(code: str, tests: str) -> bool:
    import re
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", code, re.DOTALL | re.IGNORECASE)
    body = m.group(1).strip() if m else code.strip()
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(body + "\n\n" + tests + "\n")
        p = Path(tf.name)
    try:
        return subprocess.run([sys.executable, str(p)], timeout=5.0, capture_output=True).returncode == 0
    except Exception:
        return False
    finally:
        p.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--baseline-quant", default="Q8_0")
    ap.add_argument("--out", default="baseline_q8_0.json")
    args = ap.parse_args()

    passed = 0
    details = []
    with httpx.Client(timeout=300.0) as client:
        for item in EVAL_PROMPTS:
            body: dict[str, Any] = {
                "model": args.model,
                "messages": [{"role": "user", "content": item["prompt"]}],
                "temperature": 0.0,
                "max_tokens": 256,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if item["type"] == "tool":
                body["tools"] = [{"type": "function", "function": {"name": item["tool"], "parameters": {"type": "object"}}}]
            r = client.post(f"{args.url.rstrip('/')}/v1/chat/completions", json=body)
            r.raise_for_status()
            msg = r.json()["choices"][0]["message"]
            ok = False
            if item["type"] == "tool":
                tcs = msg.get("tool_calls") or []
                ok = bool(tcs) and tcs[0]["function"]["name"] == item["tool"] and item["expect_substr"] in tcs[0]["function"]["arguments"]
            elif item["type"] == "json":
                try:
                    obj = json.loads((msg.get("content") or "").strip())
                    ok = obj.get("vram_mb") == 6144 and str(obj.get("compute_cap")) == "8.6"
                except Exception:
                    ok = False
            elif item["type"] == "code":
                ok = _run_py(msg.get("content") or "", item["tests"])
            passed += int(ok)
            details.append({"id": item["id"], "passed": ok})

    rec = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "eval_set": EVAL_SET_ID,
        "model": args.model,
        "baseline_quant": args.baseline_quant,
        "quant": None,
        "n": len(EVAL_PROMPTS),
        "baseline_score": passed / len(EVAL_PROMPTS),
        "quant_score": None,
        "details": details,
        "environment": "kaggle-dual-t4",
    }
    Path(args.out).write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"Saved {passed}/{len(EVAL_PROMPTS)} baseline ({args.baseline_quant}) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
