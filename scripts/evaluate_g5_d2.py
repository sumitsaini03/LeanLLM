#!/usr/bin/env python3
"""Strict Gate G5 (D2 60-turn session) evaluator for LeanLLM v0.1.0.

Pass conditions (all computed by code; ONLY PASS exits 0):
  - n_turns >= 60 and run status != 'running' (else INCOMPLETE, exit 2)
  - errored_turns == 0
  - final_prompt_tokens >= 26,000
  - total_output_tokens >= 5,000
  - all_turns_ttft_p95_ms <= 20,000 ms (never excluding slow re-reads)
  - truncation_pct < 5.0%
  - tool_turns_total >= 5 and tool_parse_pct >= 95.0% (0 tool turns -> N/A + FAIL)
  - code_total >= 4 and direct-engine baseline present (no baseline -> INCOMPLETE, exit 2)
  - code_passed >= direct_code_passed (no worse than direct engine)
  - --expected-config-hash (optional) must match run record config_hash (no manual override!)
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.evidence_schema import (
    build_gate_evidence,
    file_sha256_entry,
    na_value,
    status_exit_code,
    utc_now_iso,
)
from server.metrics_core import evaluate_all_turns_ttft_gate


def _turn_is_errored(turn: dict[str, Any]) -> bool:
    st = str(turn.get("turn_status") or "").strip().lower()
    if st in {"error", "cancelled", "rejected", "failed"}:
        return True
    if turn.get("error") or turn.get("error_code"):
        return True
    sc = turn.get("status_code")
    if isinstance(sc, int) and sc >= 400:
        return True
    return False


def _turn_prompt_tokens(turn: dict[str, Any]) -> int | None:
    for key in ("reported_prompt_tokens", "prompt_tokens"):
        val = turn.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    cn, pn = turn.get("cache_n"), turn.get("prompt_n")
    if isinstance(cn, int) and isinstance(pn, int):
        return cn + pn
    return None


def _turn_output_tokens(turn: dict[str, Any]) -> int | None:
    for key in ("completion_tokens", "predicted_n"):
        val = turn.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return None


def evaluate_g5_d2_run(
    run_data: dict[str, Any],
    *,
    direct_code_passed: int | None = None,
    direct_code_total: int | None = None,
    direct_config_hash: str | None = None,
    expected_config_hash: str | None = None,
    raw_files: list[dict[str, Any]] | None = None,
    command: list[str] | None = None,
    started_at: str | None = None,
    run_negative_control: bool = True,
) -> dict[str, Any]:
    t_start = started_at or utc_now_iso()
    turns = list(run_data.get("turns") or [])
    n_turns = len(turns)

    raw_ch = run_data.get("config_hash")
    raw_ch_full = run_data.get("config_hash_full")
    config_hash: str | dict[str, str] = str(raw_ch) if isinstance(raw_ch, str) and raw_ch.strip() else na_value("config_hash absent in run record")
    config_hash_full: str | dict[str, str] = str(raw_ch_full) if isinstance(raw_ch_full, str) and raw_ch_full.strip() else na_value("config_hash_full absent in run record")

    neg_ctrl: dict[str, Any] | None = None
    if run_negative_control and n_turns >= 60:
        neg_data = {**run_data, "turns": turns[:59]}
        neg_res = evaluate_g5_d2_run(
            neg_data,
            direct_code_passed=direct_code_passed,
            direct_code_total=direct_code_total,
            run_negative_control=False,
        )
        neg_ctrl = {
            "description": "59-turn truncated file must evaluate INCOMPLETE",
            "command": ["evaluate_g5_d2_run", "<first_59_turns>"],
            "expected_status": "INCOMPLETE",
            "observed_status": neg_res["status"],
            "passed": neg_res["status"] == "INCOMPLETE",
            "raw_files": [],
        }

    # Check config_hash mismatch if caller asserted --expected-config-hash
    if expected_config_hash:
        actual_ch = raw_ch if isinstance(raw_ch, str) else None
        if actual_ch != expected_config_hash:
            return build_gate_evidence(
                gate="G5",
                subgate="d2_60t",
                status="FAIL",
                command=command or ["scripts/evaluate_g5_d2.py"],
                started_at=t_start,
                ended_at=utc_now_iso(),
                config_hash=config_hash,
                config_hash_full=config_hash_full,
                raw_files=raw_files,
                negative_control=neg_ctrl,
                metrics={"n_turns": n_turns, "expected_config_hash": expected_config_hash},
                checks={"config_hash_matches_expected": False},
                reason=f"config_hash mismatch: run has {actual_ch!r}, expected {expected_config_hash!r}",
            )

    if n_turns < 60 or run_data.get("status") == "running":
        return build_gate_evidence(
            gate="G5",
            subgate="d2_60t",
            status="INCOMPLETE",
            command=command or ["scripts/evaluate_g5_d2.py"],
            started_at=t_start,
            ended_at=utc_now_iso(),
            config_hash=config_hash,
            config_hash_full=config_hash_full,
            raw_files=raw_files,
            negative_control=neg_ctrl,
            metrics={"n_turns": n_turns},
            checks={"n_turns_ge_60": False},
            reason=f"Run has {n_turns}/60 turns or status={run_data.get('status')!r}; incomplete runs never PASS.",
        )

    if direct_code_passed is None or direct_code_total is None:
        return build_gate_evidence(
            gate="G5",
            subgate="d2_60t",
            status="INCOMPLETE",
            command=command or ["scripts/evaluate_g5_d2.py"],
            started_at=t_start,
            ended_at=utc_now_iso(),
            config_hash=config_hash,
            config_hash_full=config_hash_full,
            raw_files=raw_files,
            negative_control=neg_ctrl,
            metrics={"n_turns": n_turns, "direct_code_passed": na_value("direct-engine baseline not provided")},
            checks={"n_turns_ge_60": True, "direct_baseline_present": False},
            reason="Direct-engine baseline missing; G5 cannot PASS without direct comparison.",
        )

    errored_turns = sum(1 for t in turns if _turn_is_errored(t))
    final_prompt_tok = _turn_prompt_tokens(turns[-1])
    out_tok_vals = [_turn_output_tokens(t) for t in turns]
    total_output_tok: int | None = (
        sum(v for v in out_tok_vals if v is not None)
        if any(v is not None for v in out_tok_vals)
        else None
    )

    ttft_gate = evaluate_all_turns_ttft_gate(turns, threshold_ms=20000.0)
    trunc_n = sum(1 for t in turns if t.get("finish_reason") == "length" or t.get("truncated") is True)
    trunc_pct = round((trunc_n / n_turns) * 100.0, 2)

    tool_turns = [t for t in turns if t.get("tool_parsed") is not None]
    tool_total = len(tool_turns)
    tool_passed = sum(1 for t in tool_turns if t.get("tool_parsed") is True)
    tool_pct_metric: float | dict[str, str] = (
        round((tool_passed / tool_total) * 100.0, 2)
        if tool_total > 0
        else na_value("no tool turns recorded")
    )

    code_turns = [t for t in turns if t.get("code_passed") is not None]
    code_passed = sum(1 for t in code_turns if t.get("code_passed") is True)
    code_total = len(code_turns)

    checks = {
        "n_turns_ge_60": n_turns >= 60,
        "zero_errored_turns": errored_turns == 0,
        "final_prompt_tokens_ge_26k": final_prompt_tok is not None and final_prompt_tok >= 26000,
        "total_output_tokens_ge_5000": total_output_tok is not None and total_output_tok >= 5000,
        "all_turns_ttft_p95_le_20s": bool(ttft_gate["passed"]),
        "truncation_lt_5pct": trunc_pct < 5.0,
        "tool_turns_ge_5": tool_total >= 5,
        "tool_parse_ge_95pct": isinstance(tool_pct_metric, float) and tool_pct_metric >= 95.0,
        "code_tasks_ge_4": code_total >= 4,
        "direct_baseline_present": True,
        "direct_baseline_code_tasks_ge_4": direct_code_total >= 4,
        "coding_no_worse_than_direct": code_passed >= direct_code_passed,
    }
    if expected_config_hash:
        checks["config_hash_matches_expected"] = True
    if neg_ctrl is not None:
        checks["negative_control_passed"] = bool(neg_ctrl["passed"])

    failed_checks = [k for k, v in checks.items() if not v]
    status = "PASS" if not failed_checks else "FAIL"
    reason = None if status == "PASS" else f"Failed G5 checks: {', '.join(failed_checks)}"

    metrics: dict[str, Any] = {
        "n_turns": n_turns,
        "errored_turns": errored_turns,
        "final_prompt_tokens": final_prompt_tok if final_prompt_tok is not None else na_value("final turn prompt_tokens missing"),
        "total_output_tokens": total_output_tok if total_output_tok is not None else na_value("completion_tokens missing across turns"),
        "all_turns_ttft_p50_ms": ttft_gate.get("all_turns_ttft_p50_ms") if ttft_gate.get("all_turns_ttft_p50_ms") is not None else na_value("no TTFT samples"),
        "all_turns_ttft_p95_ms": ttft_gate.get("all_turns_ttft_p95_ms") if ttft_gate.get("all_turns_ttft_p95_ms") is not None else na_value("no TTFT samples"),
        "truncation_pct": trunc_pct,
        "tool_parse_pct": tool_pct_metric,
        "tool_passed": tool_passed,
        "tool_total": tool_total,
        "code_passed": code_passed,
        "code_total": code_total,
        "direct_code_passed": direct_code_passed,
        "direct_code_total": direct_code_total,
        "direct_config_hash": direct_config_hash if direct_config_hash else na_value("direct baseline config_hash not recorded"),
    }

    return build_gate_evidence(
        gate="G5",
        subgate="d2_60t",
        status=status,
        command=command or ["scripts/evaluate_g5_d2.py"],
        started_at=t_start,
        ended_at=utc_now_iso(),
        config_hash=config_hash,
        config_hash_full=config_hash_full,
        raw_files=raw_files,
        negative_control=neg_ctrl,
        metrics=metrics,
        checks=checks,
        reason=reason,
    )


def _extract_direct_baseline(path: Path) -> tuple[int, int, str | None]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data.get("code_passed"), int) and isinstance(data.get("code_total"), int):
        return int(data["code_passed"]), int(data["code_total"]), data.get("config_hash")
    if isinstance(data.get("turns"), list):
        code_turns = [t for t in data["turns"] if t.get("code_passed") is not None]
        return (
            sum(1 for t in code_turns if t.get("code_passed") is True),
            len(code_turns),
            data.get("config_hash"),
        )
    hs = data.get("harness_summary") or data.get("summary") or {}
    if isinstance(hs.get("code_passed"), int) and isinstance(hs.get("code_total"), int):
        return int(hs["code_passed"]), int(hs["code_total"]), data.get("config_hash")
    raise ValueError(f"Direct baseline file {path.name} missing code_passed/code_total")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a D2 60-turn run JSON against Gate G5.")
    ap.add_argument("run_json", help="Path to G5 60-turn run JSON")
    ap.add_argument("--direct-baseline", default=None, help="Path to direct-engine baseline JSON (required for PASS)")
    ap.add_argument(
        "--expected-config-hash",
        default=None,
        help="Optional assertion: FAIL if run record config_hash differs (never overrides raw hash).",
    )
    ap.add_argument("--out", default=None, help="Optional path to write gate-evidence-v1 JSON")
    args = ap.parse_args(argv)

    started_at = utc_now_iso()
    run_path = Path(args.run_json)
    data = json.loads(run_path.read_text(encoding="utf-8"))
    raw_files = [file_sha256_entry(run_path)]

    direct_passed: int | None = None
    direct_total: int | None = None
    direct_ch: str | None = None
    if args.direct_baseline:
        base_path = Path(args.direct_baseline)
        direct_passed, direct_total, direct_ch = _extract_direct_baseline(base_path)
        raw_files.append(file_sha256_entry(base_path))

    res = evaluate_g5_d2_run(
        data,
        direct_code_passed=direct_passed,
        direct_code_total=direct_total,
        direct_config_hash=direct_ch,
        expected_config_hash=args.expected_config_hash,
        raw_files=raw_files,
        command=["python", "scripts/evaluate_g5_d2.py", *(argv if argv is not None else sys.argv[1:])],
        started_at=started_at,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return status_exit_code(res["status"])


if __name__ == "__main__":
    raise SystemExit(main())
