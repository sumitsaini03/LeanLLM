#!/usr/bin/env python3
"""Strict Gate G5 (D2 60-turn session) evaluator for LeanLLM v0.1.0.

Pass conditions:
  - n_turns >= 60 (anything under 60 turns is INCOMPLETE, never PASS)
  - All-turn TTFT P95 <= 20,000 ms (never excluding slow re-reads)
  - Truncation < 5.0%
  - Tool parse >= 95.0%
  - Coding tests passed (X/4) >= direct baseline (when provided)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from server.metrics_core import evaluate_all_turns_ttft_gate


def evaluate_g5_d2_run(
    run_data: dict[str, Any],
    *,
    direct_code_passed: int | None = None,
    config_hash: str | None = None,
) -> dict[str, Any]:
    turns = run_data.get("turns") or []
    n_turns = len(turns)
    if n_turns < 60 or run_data.get("status") == "running":
        return {
            "gate": "G5_d2_60t",
            "status": "INCOMPLETE",
            "n_turns": n_turns,
            "config_hash": config_hash,
            "reason": f"Run has {n_turns}/60 turns or status={run_data.get('status')!r}; incomplete runs never PASS.",
        }

    ttft_gate = evaluate_all_turns_ttft_gate(turns, threshold_ms=20000.0)
    trunc_n = sum(1 for t in turns if t.get("finish_reason") == "length" or t.get("truncated") is True)
    trunc_pct = round((trunc_n / n_turns) * 100.0, 2)

    tool_turns = [t for t in turns if t.get("tool_parsed") is not None]
    tool_passed = sum(1 for t in tool_turns if t.get("tool_parsed") is True)
    tool_pct = round((tool_passed / len(tool_turns)) * 100.0, 2) if tool_turns else 100.0

    code_turns = [t for t in turns if t.get("code_passed") is not None]
    code_passed = sum(1 for t in code_turns if t.get("code_passed") is True)
    code_total = len(code_turns)
    code_vs_direct_ok = True if direct_code_passed is None else (code_passed >= direct_code_passed)

    checks = {
        "all_turns_ttft_p95_le_20s": ttft_gate["passed"],
        "truncation_lt_5pct": trunc_pct < 5.0,
        "tool_parse_ge_95pct": tool_pct >= 95.0,
        "coding_no_worse_than_direct": code_vs_direct_ok,
    }
    all_ok = all(checks.values())
    return {
        "gate": "G5_d2_60t",
        "status": "PASS" if all_ok else "FAIL",
        "config_hash": config_hash,
        "n_turns": n_turns,
        "all_turns_ttft_p50_ms": ttft_gate.get("all_turns_ttft_p50_ms"),
        "all_turns_ttft_p95_ms": ttft_gate.get("all_turns_ttft_p95_ms"),
        "truncation_pct": trunc_pct,
        "tool_parse_pct": tool_pct,
        "tool_passed": tool_passed,
        "tool_total": len(tool_turns),
        "code_passed": code_passed,
        "code_total": code_total,
        "direct_code_passed": direct_code_passed,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate a D2 60-turn run JSON against Gate G5.")
    ap.add_argument("run_json", help="Path to benchmarks/runs/*d2*.json")
    ap.add_argument("--direct-code-passed", type=int, default=None)
    ap.add_argument("--config-hash", default=None)
    args = ap.parse_args()

    data = json.loads(Path(args.run_json).read_text(encoding="utf-8"))
    res = evaluate_g5_d2_run(data, direct_code_passed=args.direct_code_passed, config_hash=args.config_hash)
    print(json.dumps(res, indent=2))
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
