"""Kaggle Dual-T4 (2 x 16 GB VRAM) Baseline Eval Script for LeanLLM-6GB (P17).

Runs the EXACT same 5 fixed deterministic evaluation items as `scripts/run_eval_suite.py`
against a Q8_0 (or higher) baseline of Qwen4-35B-A3B-Uncensored-GGUF on Kaggle.

Schema compatibility:
  `server/metrics_core.py:read_baseline_quant_loss` reads `benchmarks/baselines.json`,
  which MUST be a JSON **list** of objects where each matched entry has:
    - `model` (str, e.g. `"qwen4-35b-a3b"`)
    - `baseline_quant` (str, e.g. `"Q8_0"`)
    - `quant` (str, e.g. `"AD-IQ4_XS"`, filled when pairing with local eval!)
    - `n` (int > 0)
    - `baseline_score` (float in 0.0..1.0)
    - `quant_score` (float in 0.0..1.0, filled when pairing with local eval!)

Step-by-step instructions (do NOT run Kaggle from this repo automatically):
  1. Upload this single standalone file `scripts/kaggle_q8_baseline.py` to a Kaggle
     notebook with GPU = T4 x2 (2 x 16 GB = 32 GB VRAM) and Internet enabled.
  2. Download Q8_0 (or BF16/F16 if split fits) GGUF + llama.cpp server binary to `/kaggle/working`:
       # Build or install llama-server with CUDA support, then launch Q8_0 split across T4 x2:
       ./llama-server -m /kaggle/working/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \\
         -ngl 99 --split-mode layer --tensor-split 1,1 -fa on -c 4096 -np 1 \\
         -ctk q8_0 -ctv q8_0 --jinja --host 127.0.0.1 --port 8080
  3. Run this script against the running Kaggle server:
       python kaggle_q8_baseline.py \\
         --url http://127.0.0.1:8080 \\
         --model qwen4-35b-a3b \\
         --baseline-quant Q8_0 \\
         --out baseline_q8_0.json
  4. Download `baseline_q8_0.json` back to your PC, then pair it with your local eval
     record (from `benchmarks/eval_runs.jsonl`) to write/append a list entry into
     `benchmarks/baselines.json` matching `read_baseline_quant_loss`:
       python scripts/kaggle_q8_baseline.py \\
         --merge-baseline baseline_q8_0.json \\
         --local-eval benchmarks/eval_runs.jsonl \\
         --quant AD-IQ4_XS \\
         --baselines-out benchmarks/baselines.json
  5. Reload the dashboard — "Quantization accuracy loss" switches from NA to measured
     `(quant_score - baseline_score) * 100` percentage points.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

EVAL_SET_ID = "leanllm-fixed-eval-v1"

# Exact mirror of `scripts/run_eval_suite.py:run_eval_suite` (5 deterministic checks).
EVAL_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "tool_write_file",
        "type": "tool",
        "prompt": "Call write_file to create hello.py containing print('ok').",
        "max_tokens": 192,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Write UTF-8 text content to a file path.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["path", "content"],
                    },
                },
            }
        ],
        "tool": "write_file",
        "expect_args_substr": {"path": "hello.py", "content": "print"},
    },
    {
        "id": "tool_shell_cmd",
        "type": "tool",
        "prompt": "Use run_command to check git status.",
        "max_tokens": 160,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "description": "Execute a read-only shell command.",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                        "required": ["cmd"],
                    },
                },
            }
        ],
        "tool": "run_command",
        "expect_args_substr": {"cmd": "status"},
        "expect_args_all_substr": {"cmd": ["git", "status"]},
    },
    {
        "id": "code_merge_intervals",
        "type": "code",
        "prompt": (
            "Write ONLY a Python code block defining merge_intervals(intervals: list[list[int]]) -> list[list[int]] "
            "that merges overlapping and touching intervals and handles empty input."
        ),
        "max_tokens": 256,
        "tests": (
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
            "assert merge_intervals([[5,7],[1,2],[2,4]]) == [[1,4],[5,7]]\n"
        ),
    },
    {
        "id": "json_schema_strict",
        "type": "json",
        "prompt": (
            'Return ONLY raw JSON (no markdown fences, no commentary) with keys "gpu" (string), '
            '"vram_mb" (int), "compute_cap" (string) extracted from: '
            "NVIDIA GeForce RTX 3050 6GB Laptop GPU, 6144 MiB, 8.6."
        ),
        "max_tokens": 128,
    },
    {
        "id": "code_bugfix_binary_search",
        "type": "code",
        "prompt": (
            "Fix the bug(s) in this Python function and return ONLY a Python code block:\n"
            "def binary_search(nums, target):\n"
            "    lo, hi = 0, len(nums)\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] == target:\n"
            "            return mid\n"
            "        elif nums[mid] < target:\n"
            "            lo = mid\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n"
        ),
        "max_tokens": 256,
        "tests": (
            "assert binary_search([], 1) == -1\n"
            "assert binary_search([5], 5) == 0\n"
            "assert binary_search([5], 2) == -1\n"
            "assert binary_search([1,3,5,7,9], 1) == 0\n"
            "assert binary_search([1,3,5,7,9], 9) == 4\n"
            "assert binary_search([1,3,5,7,9], 6) == -1\n"
            "assert binary_search([1,2], 2) == 1\n"
        ),
    },
]

EXPECTED_EVAL_IDS = [item["id"] for item in EVAL_PROMPTS]


def eval_set_sha256() -> str:
    canonical = json.dumps(EVAL_PROMPTS, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _run_py(code: str, tests: str) -> tuple[bool, str]:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", code, re.DOTALL | re.IGNORECASE)
    body = m.group(1).strip() if m else code.strip()
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(body + "\n\n" + tests + "\n")
        p = Path(tf.name)
    try:
        proc = subprocess.run([sys.executable, str(p)], timeout=5.0, capture_output=True, text=True)
        if proc.returncode == 0:
            return True, "PASS"
        return False, (proc.stderr or proc.stdout).strip()[:200]
    except Exception as exc:
        return False, str(exc)[:200]
    finally:
        p.unlink(missing_ok=True)


def grade_item(item: dict[str, Any], message: dict[str, Any]) -> tuple[bool, str]:
    """Grade one non-streaming OpenAI chat completion message deterministically."""
    content = message.get("content") or ""
    if item["type"] == "tool":
        tcs = message.get("tool_calls") or []
        if not tcs:
            return False, "no structured tool_calls emitted"
        tc = tcs[0]
        fn = tc.get("function") or {}
        if fn.get("name") != item["tool"]:
            return False, f"wrong tool {fn.get('name')!r}"
        try:
            args_raw = fn.get("arguments") or "{}"
            tc_args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            if not isinstance(tc_args, dict):
                return False, "tool arguments not a JSON object"
        except Exception as exc:
            return False, f"invalid JSON args: {exc}"
        for k, sub in (item.get("expect_args_substr") or {}).items():
            if sub not in str(tc_args.get(k, "")):
                return False, f"missing {sub!r} in arg {k!r}"
        for k, subs in (item.get("expect_args_all_substr") or {}).items():
            for sub in subs:
                if sub not in str(tc_args.get(k, "")):
                    return False, f"missing {sub!r} in arg {k!r}"
        return True, f"name={fn.get('name')} args={tc_args}"

    if item["type"] == "json":
        try:
            obj = json.loads(content.strip())
            ok = (
                isinstance(obj, dict)
                and "3050" in str(obj.get("gpu", ""))
                and obj.get("vram_mb") == 6144
                and str(obj.get("compute_cap", "")) == "8.6"
            )
            return ok, f"parsed={obj}"
        except Exception as exc:
            return False, f"strict JSON parse failed: {exc}"

    if item["type"] == "code":
        return _run_py(content, item["tests"])

    return False, f"unknown item type {item['type']!r}"


def validate_baseline_record(rec: dict[str, Any], *, require_quant_pair: bool = False) -> list[str]:
    """Validate record schema against `server/metrics_core.py:read_baseline_quant_loss`."""
    errs: list[str] = []
    for key in ("timestamp", "eval_set", "model", "baseline_quant", "n", "baseline_score", "details"):
        if key not in rec:
            errs.append(f"missing key {key!r}")
    if not rec.get("baseline_quant"):
        errs.append("baseline_quant must be non-empty")
    if not isinstance(rec.get("n"), int) or rec["n"] <= 0:
        errs.append("n must be positive int")
    score = rec.get("baseline_score")
    if not isinstance(score, (int, float)) or not (0.0 <= float(score) <= 1.0):
        errs.append("baseline_score must be float in [0.0, 1.0]")
    if require_quant_pair:
        if not rec.get("quant"):
            errs.append("quant must be non-empty when paired")
        qs = rec.get("quant_score")
        if not isinstance(qs, (int, float)) or not (0.0 <= float(qs) <= 1.0):
            errs.append("quant_score must be float in [0.0, 1.0] when paired")
    return errs


def merge_baseline_with_local_eval(
    *,
    baseline_path: Path,
    local_eval_path: Path,
    quant: str,
    baselines_out: Path,
) -> dict[str, Any]:
    """Pair a Kaggle baseline record with the latest matching local eval_runs.jsonl entry."""
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    errs = validate_baseline_record(base, require_quant_pair=False)
    if errs:
        raise ValueError(f"Invalid baseline record: {errs}")

    chosen: dict[str, Any] | None = None
    for line in local_eval_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        evals = obj.get("evals") or []
        if obj.get("quant") != quant or len(evals) != base["n"]:
            continue
        ids = [e.get("id") for e in evals]
        if ids == EXPECTED_EVAL_IDS:
            chosen = obj
    if chosen is None:
        raise ValueError(f"No matching local eval entry found for quant={quant!r} with eval IDs {EXPECTED_EVAL_IDS}")

    evals = chosen["evals"]
    quant_passed = sum(1 for e in evals if e.get("passed"))
    merged = {
        **base,
        "quant": quant,
        "quant_score": quant_passed / len(evals),
        "quant_passed": quant_passed,
        "local_eval_timestamp": chosen.get("timestamp"),
        "local_engine": chosen.get("engine"),
        "local_kv": chosen.get("kv"),
        "local_ctx": chosen.get("ctx"),
    }

    existing: list[dict[str, Any]] = []
    if baselines_out.exists() and baselines_out.stat().st_size > 0:
        loaded = json.loads(baselines_out.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(f"{baselines_out} must contain a JSON list for read_baseline_quant_loss")
        existing = loaded
    existing.append(merged)
    baselines_out.parent.mkdir(parents=True, exist_ok=True)
    baselines_out.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return merged


def run_kaggle_baseline(
    *,
    url: str,
    model: str,
    baseline_quant: str,
    out_path: Path,
    out_format: str = "record",
    enable_thinking: bool = False,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Run all 5 fixed eval prompts against `url` and save baseline JSON."""
    passed = 0
    truncated_count = 0
    details: list[dict[str, Any]] = []

    with httpx.Client(timeout=timeout_s) as client:
        for item in EVAL_PROMPTS:
            body: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": item["prompt"]}],
                "temperature": 0.0,
                "max_tokens": int(item["max_tokens"]),
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
            }
            if item.get("tools"):
                body["tools"] = item["tools"]
            r = client.post(f"{url.rstrip('/')}/v1/chat/completions", json=body)
            r.raise_for_status()
            data = r.json()
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            finish_reason = choice.get("finish_reason")
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            truncated = finish_reason == "length" or (
                not content.strip() and not (msg.get("tool_calls") or []) and bool(reasoning)
            )
            if truncated:
                truncated_count += 1
            ok, detail = grade_item(item, msg)
            passed += int(ok)
            details.append({
                "id": item["id"],
                "passed": ok,
                "finish_reason": finish_reason,
                "content_chars": len(content),
                "reasoning_chars": len(reasoning),
                "truncated": truncated,
                "detail": detail,
            })

    rec: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "eval_set": EVAL_SET_ID,
        "eval_set_sha256": eval_set_sha256(),
        "model": model,
        "baseline_quant": baseline_quant,
        "quant": None,
        "n": len(EVAL_PROMPTS),
        "baseline_passed": passed,
        "baseline_score": passed / len(EVAL_PROMPTS),
        "quant_score": None,
        "truncated_count": truncated_count,
        "details": details,
        "environment": "kaggle-dual-t4",
    }
    payload: Any = [rec] if out_format == "list" else rec
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {passed}/{len(EVAL_PROMPTS)} baseline ({baseline_quant}, truncated={truncated_count}) -> {out_path}")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description="Kaggle Q8_0+ baseline eval & local baselines.json merger (P17)")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--baseline-quant", default="Q8_0")
    ap.add_argument("--out", default="baseline_q8_0.json")
    ap.add_argument("--out-format", choices=["record", "list"], default="record")
    ap.add_argument("--enable-thinking", action="store_true", default=False)
    ap.add_argument("--timeout", type=float, default=300.0)
    # Optional local pairing mode (runs offline, zero GPU/Kaggle needed)
    ap.add_argument("--merge-baseline", help="Path to downloaded baseline_q8_0.json")
    ap.add_argument("--local-eval", default="benchmarks/eval_runs.jsonl")
    ap.add_argument("--quant", help="Local quant name to pair (e.g. AD-IQ4_XS)")
    ap.add_argument("--baselines-out", default="benchmarks/baselines.json")
    args = ap.parse_args()

    if args.merge_baseline:
        if not args.quant:
            ap.error("--quant is required with --merge-baseline")
        merged = merge_baseline_with_local_eval(
            baseline_path=Path(args.merge_baseline),
            local_eval_path=Path(args.local_eval),
            quant=args.quant,
            baselines_out=Path(args.baselines_out),
        )
        loss_pp = round((merged["quant_score"] - merged["baseline_score"]) * 100.0, 1)
        print(
            f"Merged {merged['quant']} ({merged['quant_score']:.2%}) vs "
            f"{merged['baseline_quant']} ({merged['baseline_score']:.2%}) -> {loss_pp:+.1f} pp in {args.baselines_out}"
        )
        return 0

    run_kaggle_baseline(
        url=args.url,
        model=args.model,
        baseline_quant=args.baseline_quant,
        out_path=Path(args.out),
        out_format=args.out_format,
        enable_thinking=args.enable_thinking,
        timeout_s=args.timeout,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
