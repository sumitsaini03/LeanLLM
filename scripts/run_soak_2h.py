#!/usr/bin/env python3
"""Unattended 2-hour (7,200 s) soak orchestrator for LeanLLM-6GB (D3: Gates 2, 5 & 6).

Supervises llama-server.exe (with --api-key and thinking ON) + telemetry_bridge +
engine_guard.py watch while running repeating mixed_hard benchmark cycles via
scripts/bench_runner.py, logging heartbeats to D:\\leanllm-logs\\soak_2h_heartbeats.jsonl
and cycle metrics to D:\\leanllm-logs\\soak_2h_cycles.jsonl, then evaluating:
  - Gate 2: No crash or hang over full duration
  - Gate 5: TTFT P95 <= 20,000 ms across ALL turns
  - Gate 6: Decode speed drift < 10% (first quarter vs last quarter)

Usage (from repo root in a normal PowerShell window):
    .\\.venv\\Scripts\\python.exe scripts\\run_soak_2h.py --duration-s 7200
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = str(REPO_ROOT / ".venv" / "Scripts" / "python.exe")
LLAMA_SERVER_EXE = r"D:\engines\llama-cpp-cuda\llama-server.exe"
MODEL_PATH = r"D:\models\qwen4-uncensored\Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf"
LORA_PATH = r"D:\models\qwen4-uncensored\Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"
LOG_DIR = Path(r"D:\leanllm-logs")


def _build_server_args(api_key: str, reasoning_budget: int = 256) -> list[str]:
    return [
        LLAMA_SERVER_EXE,
        "-m", MODEL_PATH,
        "--lora", LORA_PATH,
        "-ngl", "99",
        "--cpu-moe",
        "-ot", "per_layer_token_embd=CPU",
        "--load-mode", "mmap",
        "--lazy-mode", "on",
        "-fa", "on",
        "-c", "32768",
        "-np", "1",
        "-ub", "2048",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-t", "4",
        "--temp", "0.35",
        "--top-p", "0.9",
        "--top-k", "0",
        "--min-p", "0.0",
        "--repeat-penalty", "1.0",
        "-cram", "512",
        "-ctxcp", "8",
        "--no-reasoning-preserve",
        "--reasoning", "on",
        "--reasoning-format", "deepseek",
        "--reasoning-budget", str(reasoning_budget),
        "--jinja",
        "--metrics",
        "--api-key", api_key,
        "--host", "127.0.0.1",
        "--port", "8080",
    ]


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _nearest_rank_pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = max(0, min(len(s) - 1, int((q / 100.0) * len(s) + 0.999999) - 1))
    return round(float(s[idx]), 1)


def _wait_http_ok(url: str, timeout_s: float = 90.0, headers: dict[str, str] | None = None) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            r = httpx.get(url, headers=headers or {}, timeout=3.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def _compute_drift(cycles: list[dict[str, Any]]) -> dict[str, Any]:
    decodes = [c["decode_tps"] for c in cycles if isinstance(c.get("decode_tps"), (int, float)) and c["decode_tps"] > 0]
    if len(decodes) < 2:
        return {"n_cycles": len(decodes), "drift_pct": None, "gate6_pass": False}
    q = max(1, len(decodes) // 4)
    first_mean = sum(decodes[:q]) / q
    last_mean = sum(decodes[-q:]) / q
    drift_pct = round(((last_mean - first_mean) / first_mean) * 100.0, 2)
    return {
        "n_cycles": len(decodes),
        "first_quarter_decode_tps": round(first_mean, 2),
        "last_quarter_decode_tps": round(last_mean, 2),
        "min_decode_tps": round(min(decodes), 2),
        "max_decode_tps": round(max(decodes), 2),
        "drift_pct": drift_pct,
        "abs_drift_pct": round(abs(drift_pct), 2),
        "gate6_pass": abs(drift_pct) < 10.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run D3 2-hour LeanLLM-6GB soak test.")
    ap.add_argument("--duration-s", type=int, default=7200, help="Total soak duration in seconds (default: 7200).")
    ap.add_argument("--cycle-turns", type=int, default=12, help="Turns per cycle (default: 12).")
    ap.add_argument("--suite", default="mixed_hard", help="Benchmark suite per cycle (default: mixed_hard).")
    ap.add_argument("--reasoning-budget", type=int, default=256, help="Thinking token budget (default: 256).")
    ap.add_argument("--heartbeat-interval-s", type=float, default=15.0, help="engine_guard heartbeat interval.")
    ap.add_argument("--pause-between-cycles-s", type=float, default=5.0, help="Pause between cycles.")
    args = ap.parse_args()

    api_key = os.environ.get("LEANLLM_API_KEY", "").strip() or f"leanllm-{secrets.token_urlsafe(24)}"
    child_env = dict(os.environ)
    child_env["LEANLLM_API_KEY"] = api_key
    auth_hdrs = {"Authorization": f"Bearer {api_key}"}

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    hb_path = LOG_DIR / "soak_2h_heartbeats.jsonl"
    cycles_path = LOG_DIR / "soak_2h_cycles.jsonl"
    summary_path = LOG_DIR / "soak_2h_summary.json"
    srv_log = (LOG_DIR / "soak_2h_server.log").open("w", encoding="utf-8")
    bridge_log = (LOG_DIR / "soak_2h_bridge.log").open("w", encoding="utf-8")
    guard_log = (LOG_DIR / "soak_2h_guard.log").open("w", encoding="utf-8")

    # Verify engine pin before launching
    pin_rc = subprocess.run(
        [PYTHON_EXE, "scripts/engine_guard.py", "verify-pin"],
        cwd=str(REPO_ROOT),
        check=False,
    ).returncode
    if pin_rc != 0:
        print(f"ERROR: engine pin verification failed (rc={pin_rc})", file=sys.stderr)
        return pin_rc

    bridge_proc = None
    srv_proc = None
    guard_proc = None
    cycles: list[dict[str, Any]] = []
    all_turn_ttfts: list[float] = []
    started_at = _utc_iso()
    t0 = time.monotonic()

    try:
        # 1. Start telemetry bridge with LEANLLM_API_KEY in env
        bridge_proc = subprocess.Popen(
            [PYTHON_EXE, "-m", "server.telemetry_bridge"],
            cwd=str(REPO_ROOT),
            env=child_env,
            stdout=bridge_log,
            stderr=subprocess.STDOUT,
        )
        if not _wait_http_ok("http://127.0.0.1:8787/api/kpis?slo=35b_moe", timeout_s=30.0):
            raise RuntimeError("telemetry_bridge failed to start on 127.0.0.1:8787")
        httpx.get("http://127.0.0.1:8787/api/kpis?slo=35b_moe", timeout=5.0)

        # 2. Start llama-server with winning config + --api-key + thinking ON
        srv_proc = subprocess.Popen(
            _build_server_args(api_key=api_key, reasoning_budget=args.reasoning_budget),
            cwd=str(REPO_ROOT),
            env=child_env,
            stdout=srv_log,
            stderr=subprocess.STDOUT,
        )
        if not _wait_http_ok("http://127.0.0.1:8080/health", timeout_s=120.0, headers=auth_hdrs):
            raise RuntimeError("llama-server failed to become healthy on 127.0.0.1:8080")

        # 3. Start engine_guard watch logging JSONL heartbeats
        guard_proc = subprocess.Popen(
            [
                PYTHON_EXE,
                "scripts/engine_guard.py",
                "watch",
                "--pid", str(srv_proc.pid),
                "--health-url", "http://127.0.0.1:8080/health",
                "--interval-s", str(args.heartbeat_interval_s),
                "--duration-s", str(args.duration_s + 120),
                "--log-jsonl", str(hb_path),
            ],
            cwd=str(REPO_ROOT),
            env=child_env,
            stdout=guard_log,
            stderr=subprocess.STDOUT,
        )

        # 4. Run repeating cycles until duration_s elapses
        cycle_idx = 0
        crashed = False
        while (time.monotonic() - t0) < args.duration_s:
            if srv_proc.poll() is not None:
                crashed = True
                break
            cycle_idx += 1
            label = f"soak-2h-c{cycle_idx:02d}"
            c_start = time.monotonic()
            flags_json = json.dumps({
                "ngl": 99,
                "cpu_moe": True,
                "ub": 2048,
                "threads": 4,
                "reasoning": "on",
                "reasoning_budget": args.reasoning_budget,
                "preset": "pub_t035",
                "cram": 0,
                "ctxcp": 0,
                "api_key_enabled": True,
                "soak_cycle": cycle_idx,
            })
            cmd = [
                PYTHON_EXE,
                "scripts/bench_runner.py",
                "--label", label,
                "--suite", args.suite,
                "--turns", str(args.cycle_turns),
                "--warmup", "0",
                "--kv", "q8_0",
                "--ctx", "32768",
                "--thinking-budget", str(args.reasoning_budget),
                "--reasoning-format", "deepseek",
                "--retry-max-tokens", "1536",
                "--temperature", "0.35",
                "--top-p", "0.9",
                "--top-k", "0",
                "--min-p", "0.0",
                "--repeat-penalty", "1.0",
                "--flags-json", flags_json,
            ]
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=child_env, check=False)
            wall_s = round(time.monotonic() - c_start, 2)

            runs = sorted((REPO_ROOT / "benchmarks" / "runs").glob(f"*-{label}.json"))
            rec: dict[str, Any] = {
                "cycle": cycle_idx,
                "label": label,
                "ts_utc": _utc_iso(),
                "elapsed_s": round(time.monotonic() - t0, 1),
                "rc": proc.returncode,
                "wall_s": wall_s,
                "server_alive": srv_proc.poll() is None,
            }
            if runs:
                run_data = json.loads(runs[-1].read_text(encoding="utf-8"))
                summ = run_data.get("summary") or {}
                turns = run_data.get("turns") or []
                cycle_ttfts = [float(t["ttft_ms"]) for t in turns if t.get("ttft_ms") is not None]
                all_turn_ttfts.extend(cycle_ttfts)
                rec["run_id"] = run_data.get("run_id")
                rec["n_turns"] = len(turns)
                rec["ttft_p50_ms"] = _nearest_rank_pct(cycle_ttfts, 50.0)
                rec["ttft_p95_ms"] = _nearest_rank_pct(cycle_ttfts, 95.0)
                rec["decode_tps"] = summ.get("decode_tps")
                rec["prefill_tps"] = summ.get("prefill_tps")
                rec["gpu_energy_j"] = summ.get("gpu_energy_j")
                rec["cpu_energy_j"] = summ.get("cpu_energy_j")
                hr_path = REPO_ROOT / "benchmarks" / "harness_reports" / runs[-1].name
                if hr_path.exists():
                    hs = json.loads(hr_path.read_text(encoding="utf-8")).get("harness_summary") or {}
                    rec["task_passed"] = hs.get("task_passed")
                    rec["task_total"] = hs.get("task_total")
                    rec["tool_parsed"] = hs.get("tool_parsed")
                    rec["tool_total"] = hs.get("tool_total")
                    rec["code_passed"] = hs.get("code_passed")
                    rec["code_total"] = hs.get("code_total")
                    rec["truncated_pct"] = hs.get("truncated_pct")
            cycles.append(rec)
            with cycles_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[soak c{cycle_idx:02d}] elapsed={rec['elapsed_s']}s rc={rec['rc']} "
                f"ttft_p95={rec.get('ttft_p95_ms')}ms dec={rec.get('decode_tps')} "
                f"task={rec.get('task_passed')}/{rec.get('task_total')}",
                flush=True,
            )
            if proc.returncode != 0 or srv_proc.poll() is not None:
                crashed = True
                break
            if (time.monotonic() - t0) < args.duration_s:
                time.sleep(args.pause_between_cycles_s)

        elapsed_total = round(time.monotonic() - t0, 1)
        drift = _compute_drift(cycles)
        all_p50 = _nearest_rank_pct(all_turn_ttfts, 50.0)
        all_p95 = _nearest_rank_pct(all_turn_ttfts, 95.0)
        all_p99 = _nearest_rank_pct(all_turn_ttfts, 99.0)
        gate5_pass = (all_p95 is not None) and (all_p95 <= 20000.0)
        summary = {
            "started_at": started_at,
            "finished_at": _utc_iso(),
            "target_duration_s": args.duration_s,
            "actual_duration_s": elapsed_total,
            "api_key_enabled": True,
            "reasoning_mode": "on",
            "reasoning_budget": args.reasoning_budget,
            "crashed_or_hung": crashed,
            "gate2_pass": (not crashed) and (elapsed_total >= args.duration_s * 0.98),
            "all_turns_n": len(all_turn_ttfts),
            "all_turns_ttft_p50_ms": all_p50,
            "all_turns_ttft_p95_ms": all_p95,
            "all_turns_ttft_p99_ms": all_p99,
            "gate5_all_turns_ttft_p95_pass": gate5_pass,
            "drift": drift,
            "gate6_pass": bool(drift.get("gate6_pass")),
            "cycles_completed": len(cycles),
            "heartbeats_path": str(hb_path),
            "cycles_path": str(cycles_path),
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0 if (summary["gate2_pass"] and summary["gate5_all_turns_ttft_p95_pass"] and summary["gate6_pass"]) else 1
    finally:
        for p in (guard_proc, srv_proc, bridge_proc):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
        for f in (srv_log, bridge_log, guard_log):
            f.close()


if __name__ == "__main__":
    raise SystemExit(main())
