#!/usr/bin/env python3
"""Unattended pilot / 2-hour soak orchestrator for LeanLLM v0.1.0 (Gate G7).

Supervises the LeanLLM gateway + managed llama-server via `python -m leanllm.cli run`
and engine_guard.py watch while running repeating benchmark cycles via scripts/bench_runner.py.

Enforces:
  - Single caller token env var: LEANLLM_GATEWAY_TOKEN
  - Port-free check before starting gateway or engine (Law 7)
  - Targeted cleanup verifying (pid, create_time) — stops ONLY processes it started
  - Negative-control compatible health check (503 or engine_alive == false -> FAIL)
  - Sensor regression check (any sensor present in pilot that disappears in soak -> FAIL)
  - Truthful fingerprint parsed from actual argv + /props (no hardcoded cram=0/top-k=0)
  - Commit headroom >= 2.0 GB and abs(decode_drift_pct) < 10.0%
  - Emits run-record-v1 + gate-evidence-v1 JSON; ONLY PASS exits 0.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from leanllm.config import EngineProfile, get_profile, load_local_config
from scripts.evidence_schema import (
    assert_port_free,
    build_gate_evidence,
    build_run_record,
    canonical_config_hash,
    capture_pid_record,
    file_sha256_entry,
    na_value,
    parse_engine_fingerprint_compat,
    profile_to_request_defaults,
    resolve_frozen_manifest,
    status_exit_code,
    stop_tracked_process,
    utc_now_iso,
)
from server.metrics_core import make_run_id

PYTHON_EXE = sys.executable
LOG_DIR = Path(os.environ.get("LEANLLM_LOG_DIR", r"D:\leanllm-logs"))
REQUIRED_SOAK_NON_NULL_FIELDS: tuple[str, ...] = (
    "actual_duration_s",
    "all_turns_ttft_p95_ms",
    "decode_drift_pct",
    "page_faults_per_sec",
    "vram_peak_mb",
    "commit_headroom_min_gb",
)
TRACKED_SENSOR_KEYS: tuple[str, ...] = (
    "vram_used_mb",
    "gpu_power_w",
    "gpu_temp_c",
    "hard_page_faults_s",
    "commit_headroom_gb",
    "ram_avail_gb",
    "decode_tps",
    "cpu_energy_j",
)


def _resolve_local_paths() -> tuple[str, str, str | None]:
    cfg = load_local_config()
    exe = os.environ.get("LEANLLM_ENGINE_EXE") or cfg.get("engine_exe") or "llama-server"
    model = os.environ.get("LEANLLM_MODEL_PATH") or cfg.get("model_path") or ""
    lora = os.environ.get("LEANLLM_LORA_PATH") or cfg.get("lora_path")
    return exe, model, lora


def _load_effective_profile(
    *,
    frozen_config: str | None = None,
    allow_unfrozen: bool = False,
    reasoning_budget: int | None = None,
) -> tuple[EngineProfile, dict[str, Any], dict[str, Any], str, Path | None]:
    manifest, manifest_path = resolve_frozen_manifest(frozen_config)
    if manifest is not None:
        prof_dict = dict(manifest["profile"])
        known = set(EngineProfile.__dataclass_fields__.keys())
        base = EngineProfile(**{k: v for k, v in prof_dict.items() if k in known})
        req_defaults = dict(manifest.get("request_defaults") or profile_to_request_defaults(prof_dict))
        backend_flags = dict(manifest.get("backend_flags") or {"request_timeout_s": 600.0})
        source = "frozen"
    else:
        if not allow_unfrozen:
            raise FileNotFoundError(
                "configs/frozen_v010.json not found; run freeze_config.py or pass --allow-unfrozen for W3 smoke."
            )
        print(
            "[WARN] No frozen_v010.json found; --allow-unfrozen set, running unfrozen 'loq-6gb'.",
            file=sys.stderr,
        )
        base = get_profile("loq-6gb")
        req_defaults = profile_to_request_defaults(base.fingerprint())
        backend_flags = {"request_timeout_s": 600.0}
        manifest_path = None
        source = "profile_default"

    if reasoning_budget is not None:
        fields = {**base.fingerprint(), "reasoning_budget": int(reasoning_budget)}
        base = EngineProfile(**fields)
        req_defaults = {**req_defaults, "reasoning_budget": int(reasoning_budget), "code_max_tokens": int(reasoning_budget) + 1024}
        source = f"{source}+override"

    return base, req_defaults, backend_flags, source, manifest_path


def _build_server_args(
    api_key_file: str,
    reasoning_budget: int = 256,
    *,
    profile: EngineProfile | None = None,
    engine_port: int = 8080,
) -> list[str]:
    """Build exact llama-server argv matching the active EngineProfile (never hardcoded mismatches)."""
    exe, model, lora = _resolve_local_paths()
    base = profile or get_profile("loq-6gb")
    if reasoning_budget != base.reasoning_budget:
        base = EngineProfile(**{**base.fingerprint(), "reasoning_budget": int(reasoning_budget)})
    return base.to_llama_server_args(
        model_path=model,
        engine_exe=exe,
        lora_path=lora,
        api_key_file=api_key_file,
        host="127.0.0.1",
        port=engine_port,
    )


def check_commit_headroom_abort(commit_headroom_gb: float | None, *, min_headroom_gb: float = 2.0) -> str | None:
    """Return an abort reason string if Windows commit headroom drops under min_headroom_gb."""
    if commit_headroom_gb is None:
        return None
    if commit_headroom_gb < min_headroom_gb:
        return f"commit_headroom_below_{min_headroom_gb:.1f}gb ({commit_headroom_gb:.2f} GB < {min_headroom_gb:.1f} GB)"
    return None


def detect_present_sensors(heartbeats_path: Path, cycles: list[dict[str, Any]]) -> list[str]:
    """Collect sensor keys that produced at least one non-null numeric reading."""
    present: set[str] = set()
    if heartbeats_path.is_file():
        for line in heartbeats_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("record_type") != "heartbeat":
                continue
            for key in ("vram_used_mb", "gpu_power_w", "gpu_temp_c", "hard_page_faults_s", "commit_headroom_gb", "ram_avail_gb"):
                val = rec.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    present.add(key)
    for cyc in cycles:
        for key in ("decode_tps", "cpu_energy_j"):
            val = cyc.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                present.add(key)
    return sorted(present)


def _summarize_heartbeats_file(heartbeats_path: Path) -> dict[str, Any]:
    page_faults: list[float] = []
    vrams: list[float] = []
    headrooms: list[float] = []
    if heartbeats_path.is_file():
        for line in heartbeats_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("record_type") != "heartbeat":
                continue
            pf = rec.get("hard_page_faults_s")
            if isinstance(pf, (int, float)):
                page_faults.append(float(pf))
            vm = rec.get("vram_used_mb")
            if isinstance(vm, (int, float)):
                vrams.append(float(vm))
            ch = rec.get("commit_headroom_gb")
            if isinstance(ch, (int, float)):
                headrooms.append(float(ch))
    return {
        "page_faults_per_sec": round(sum(page_faults) / len(page_faults), 2) if page_faults else None,
        "vram_peak_mb": round(max(vrams), 1) if vrams else None,
        "commit_headroom_min_gb": round(min(headrooms), 2) if headrooms else None,
    }


def evaluate_soak_summary(
    summary: dict[str, Any],
    *,
    expected_duration_s: float,
    pilot_present_sensors: list[str] | None = None,
) -> dict[str, Any]:
    """Fail soak summary on null required fields, short duration, crash, abort, drift>=10%, headroom<2GB, or missing pilot sensors."""
    null_fields = [k for k in REQUIRED_SOAK_NON_NULL_FIELDS if summary.get(k) is None]
    actual_s = summary.get("actual_duration_s")
    short_duration = (actual_s is None) or (float(actual_s) < float(expected_duration_s) * 0.95)
    crashed = bool(summary.get("crashed_or_hung"))
    abort_reason = summary.get("abort_reason")

    missing_sensors: list[str] = []
    if pilot_present_sensors:
        soak_sensors = set(summary.get("present_sensors") or [])
        missing_sensors = sorted(set(pilot_present_sensors) - soak_sensors)

    drift_val = summary.get("decode_drift_pct")
    high_drift = isinstance(drift_val, (int, float)) and abs(float(drift_val)) >= 10.0

    headroom_val = summary.get("commit_headroom_min_gb")
    low_headroom = isinstance(headroom_val, (int, float)) and float(headroom_val) < 2.0

    reasons: list[str] = []
    if null_fields:
        reasons.append(f"null_fields: {', '.join(null_fields)}")
    if short_duration:
        reasons.append(f"short_duration: {actual_s}s < {expected_duration_s * 0.95:.1f}s")
    if crashed:
        reasons.append("crashed_or_hung")
    if abort_reason:
        reasons.append(f"aborted: {abort_reason}")
    if missing_sensors:
        reasons.append(f"missing_pilot_sensors: {', '.join(missing_sensors)}")
    if high_drift:
        reasons.append(f"decode_drift_pct={drift_val} exceeds <10% limit")
    if low_headroom:
        reasons.append(f"commit_headroom_min_gb={headroom_val} < 2.0 GB")

    passed = len(reasons) == 0
    return {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "null_fields": null_fields,
        "short_duration": short_duration,
        "missing_sensors": missing_sensors,
        "high_drift": high_drift,
        "low_headroom": low_headroom,
        "abort_reason": abort_reason,
        "failure_reasons": reasons,
    }


def _nearest_rank_pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = max(0, min(len(s) - 1, int((q / 100.0) * len(s) + 0.999999) - 1))
    return round(float(s[idx]), 1)


def _check_gateway_health(url: str, headers: dict[str, str] | None = None, timeout_s: float = 5.0) -> tuple[bool, dict[str, Any]]:
    try:
        r = httpx.get(url, headers=headers or {}, timeout=timeout_s)
        data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if r.status_code != 200:
            return False, {"status_code": r.status_code, **data}
        if data.get("ok") is False or data.get("engine_alive") is False:
            return False, {"status_code": r.status_code, **data}
        return True, {"status_code": r.status_code, **data}
    except Exception as exc:
        return False, {"error": type(exc).__name__}


def _wait_gateway_ready(url: str, *, proc: subprocess.Popen[Any], timeout_s: float = 150.0) -> dict[str, Any] | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return None
        ok, payload = _check_gateway_health(url, timeout_s=3.0)
        if ok:
            return payload
        time.sleep(1.0)
    return None


def _compute_drift(cycles: list[dict[str, Any]]) -> dict[str, Any]:
    decodes = [c["decode_tps"] for c in cycles if isinstance(c.get("decode_tps"), (int, float)) and c["decode_tps"] > 0]
    if len(decodes) < 2:
        return {"n_cycles": len(decodes), "drift_pct": None, "abs_drift_pct": None, "gate6_pass": False}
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


def _discover_engine_pid_rec(gw_cli_pid: int, health_payload: dict[str, Any]) -> dict[str, Any] | None:
    hp_pid = health_payload.get("engine_pid")
    if isinstance(hp_pid, int) and hp_pid > 0:
        return capture_pid_record(hp_pid, role="llama-server")
    try:
        for ch in psutil.Process(gw_cli_pid).children(recursive=True):
            if "llama" in (ch.name() or "").lower():
                return capture_pid_record(ch.pid, role="llama-server")
    except psutil.Error:
        pass
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Gate G7 pilot or 2-hour soak through `leanllm run`.")
    ap.add_argument("--duration-s", type=int, default=7200, help="Total soak duration in seconds (default: 7200).")
    ap.add_argument("--mode", choices=["pilot", "soak"], default="soak")
    ap.add_argument("--log-dir", default=str(LOG_DIR))
    ap.add_argument("--summary-out", default=None)
    ap.add_argument("--pilot-summary", default=None, help="Pilot summary JSON for sensor regression comparison in 2h soak.")
    ap.add_argument("--frozen-config", default=None, help="Path to frozen_v010.json.")
    ap.add_argument("--allow-unfrozen", action="store_true", default=False, help="Allow unfrozen loq-6gb for W3 smoke only.")
    ap.add_argument("--gateway-port", type=int, default=8787)
    ap.add_argument("--engine-port", type=int, default=8080)
    ap.add_argument("--gateway-token", default=None, help="Gateway bearer token (defaults to LEANLLM_GATEWAY_TOKEN env var).")
    ap.add_argument("--cycle-turns", type=int, default=12)
    ap.add_argument("--suite", default="mixed_hard")
    ap.add_argument("--reasoning-budget", type=int, default=None)
    ap.add_argument("--heartbeat-interval-s", type=float, default=15.0)
    ap.add_argument("--pause-between-cycles-s", type=float, default=5.0)
    args = ap.parse_args(argv)

    started_at = utc_now_iso()
    full_cmd = ["python", "scripts/run_soak_2h.py", *(argv if argv is not None else sys.argv[1:])]
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary_out) if args.summary_out else (log_dir / f"soak_{args.mode}_summary.json")
    evidence_path = log_dir / f"gate_g7_{args.mode}_evidence.json"

    try:
        profile, req_defaults, backend_flags, config_source, manifest_path = _load_effective_profile(
            frozen_config=args.frozen_config,
            allow_unfrozen=args.allow_unfrozen,
            reasoning_budget=args.reasoning_budget,
        )
    except Exception as exc:
        ev = build_gate_evidence(
            gate="G7",
            subgate=args.mode,
            status="BLOCKED",
            command=full_cmd,
            started_at=started_at,
            ended_at=utc_now_iso(),
            reason=str(exc),
        )
        evidence_path.write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(ev, indent=2))
        return status_exit_code("BLOCKED")

    pilot_sensors: list[str] | None = None
    pilot_run_id: str | None = None
    pilot_raw_entry: dict[str, Any] | None = None
    if args.pilot_summary:
        p_path = Path(args.pilot_summary)
        if not p_path.is_file():
            ev = build_gate_evidence(
                gate="G7",
                subgate=args.mode,
                status="BLOCKED",
                command=full_cmd,
                started_at=started_at,
                ended_at=utc_now_iso(),
                reason=f"Pilot summary file not found: {p_path.name}",
            )
            evidence_path.write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(ev, indent=2))
            return status_exit_code("BLOCKED")
        pilot_data = json.loads(p_path.read_text(encoding="utf-8"))
        pilot_sensors = list(pilot_data.get("present_sensors") or (pilot_data.get("summary") or {}).get("present_sensors") or [])
        pilot_run_id = pilot_data.get("run_id")
        pilot_raw_entry = file_sha256_entry(p_path)

    # Check both ports are free BEFORE launching anything (Law 7)
    try:
        assert_port_free("127.0.0.1", args.gateway_port, role="gateway")
        assert_port_free("127.0.0.1", args.engine_port, role="llama-server")
    except RuntimeError as exc:
        ev = build_gate_evidence(
            gate="G7",
            subgate=args.mode,
            status="BLOCKED",
            command=full_cmd,
            started_at=started_at,
            ended_at=utc_now_iso(),
            reason=str(exc),
        )
        evidence_path.write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(ev, indent=2))
        return status_exit_code("BLOCKED")

    # Verify engine pin before launching
    pin_rc = subprocess.run(
        [PYTHON_EXE, "scripts/engine_guard.py", "verify-pin"],
        cwd=str(REPO_ROOT),
        check=False,
    ).returncode
    if pin_rc != 0:
        ev = build_gate_evidence(
            gate="G7",
            subgate=args.mode,
            status="FAIL",
            command=full_cmd,
            started_at=started_at,
            ended_at=utc_now_iso(),
            reason=f"Engine pin verification failed (rc={pin_rc})",
        )
        evidence_path.write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(ev, indent=2))
        return status_exit_code("FAIL")

    cfg = load_local_config()
    key_file_path = cfg.get("api_key_file")
    if not key_file_path or not Path(key_file_path).is_file():
        ev = build_gate_evidence(
            gate="G7",
            subgate=args.mode,
            status="BLOCKED",
            command=full_cmd,
            started_at=started_at,
            ended_at=utc_now_iso(),
            reason="Missing local engine api_key_file in configs/local.json",
        )
        evidence_path.write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(ev, indent=2))
        return status_exit_code("BLOCKED")

    gw_token = (args.gateway_token or os.environ.get("LEANLLM_GATEWAY_TOKEN", "")).strip() or f"gw-{secrets.token_urlsafe(24)}"
    child_env = dict(os.environ)
    child_env["LEANLLM_GATEWAY_TOKEN"] = gw_token
    child_env["LEANLLM_LOG_DIR"] = str(log_dir)

    gw_url = f"http://127.0.0.1:{args.gateway_port}"
    run_id = make_run_id("llamacpp", f"g7-{args.mode}")
    hb_path = log_dir / f"soak_{args.mode}_heartbeats.jsonl"
    cycles_path = log_dir / f"soak_{args.mode}_cycles.jsonl"
    gw_log_path = log_dir / f"soak_{args.mode}_gateway.log"
    guard_log_path = log_dir / f"soak_{args.mode}_guard.log"
    gw_log = gw_log_path.open("w", encoding="utf-8")
    guard_log = guard_log_path.open("w", encoding="utf-8")

    # Build exact expected engine argv for truthful fingerprint & hash
    eng_argv = _build_server_args(
        api_key_file=str(key_file_path),
        reasoning_budget=profile.reasoning_budget,
        profile=profile,
        engine_port=args.engine_port,
    )
    cfg_hash, cfg_hash_full = canonical_config_hash(
        {
            "backend_type": "llamacpp",
            "engine_args": eng_argv,
            "request_defaults": req_defaults,
            "backend_flags": backend_flags,
        }
    )

    leanllm_cmd = [
        PYTHON_EXE,
        "-m", "leanllm.cli", "run",
        "--host", "127.0.0.1",
        "--port", str(args.gateway_port),
        "--engine-port", str(args.engine_port),
        "--api-key-file", str(key_file_path),
    ]
    if manifest_path is not None:
        leanllm_cmd.extend(["--frozen-config", str(manifest_path)])
    if args.reasoning_budget is not None:
        leanllm_cmd.extend(["--reasoning-budget", str(args.reasoning_budget)])

    gw_proc: subprocess.Popen[Any] | None = None
    gw_pid_rec: dict[str, Any] | None = None
    eng_pid_rec: dict[str, Any] | None = None
    guard_proc: subprocess.Popen[Any] | None = None
    guard_pid_rec: dict[str, Any] | None = None
    cycles: list[dict[str, Any]] = []
    all_turn_ttfts: list[float] = []
    crashed = False
    abort_reason: str | None = None
    min_commit_headroom_gb: float | None = None
    props_snap: dict[str, Any] | None = None
    t0 = time.monotonic()

    try:
        # 1. Start LeanLLM gateway + supervised llama-server via `leanllm run`
        gw_proc = subprocess.Popen(
            leanllm_cmd,
            cwd=str(REPO_ROOT),
            env=child_env,
            stdout=gw_log,
            stderr=subprocess.STDOUT,
        )
        gw_pid_rec = capture_pid_record(gw_proc.pid, role="leanllm-gateway")

        health_ok_payload = _wait_gateway_ready(f"{gw_url}/health", proc=gw_proc, timeout_s=150.0)
        if health_ok_payload is None:
            raise RuntimeError(f"leanllm run gateway failed to become healthy on 127.0.0.1:{args.gateway_port}")

        eng_pid_rec = _discover_engine_pid_rec(gw_proc.pid, health_ok_payload)
        try:
            rp = httpx.get(f"{gw_url}/props", timeout=5.0)
            if rp.status_code == 200:
                props_snap = rp.json()
        except Exception:
            props_snap = None

        fingerprint = parse_engine_fingerprint_compat(eng_argv, props=props_snap, request_defaults=req_defaults)
        if fingerprint.get("props_mismatch"):
            abort_reason = f"props_mismatch: {'; '.join(fingerprint.get('props_mismatches') or [])}"

        # 2. Start engine_guard watch logging JSONL heartbeats against gateway /health
        guard_cmd = [
            PYTHON_EXE,
            "scripts/engine_guard.py",
            "watch",
            "--health-url", f"{gw_url}/health",
            "--interval-s", str(args.heartbeat_interval_s),
            "--duration-s", str(args.duration_s + 120),
            "--log-jsonl", str(hb_path),
        ]
        if eng_pid_rec is not None:
            guard_cmd.extend(["--pid", str(eng_pid_rec["pid"])])
        guard_proc = subprocess.Popen(
            guard_cmd,
            cwd=str(REPO_ROOT),
            env=child_env,
            stdout=guard_log,
            stderr=subprocess.STDOUT,
        )
        guard_pid_rec = capture_pid_record(guard_proc.pid, role="engine_guard")

        # 3. Run repeating benchmark cycles through the gateway
        from scripts.preflight import read_memory_status

        cycle_idx = 0
        while abort_reason is None and (time.monotonic() - t0) < args.duration_s:
            healthy, h_payload = _check_gateway_health(f"{gw_url}/health", timeout_s=5.0)
            if not healthy or gw_proc.poll() is not None:
                crashed = True
                abort_reason = f"engine_or_gateway_unhealthy: {h_payload}"
                break

            mem_snap = read_memory_status()
            headroom_gb = mem_snap.get("commit_headroom_gb")
            if isinstance(headroom_gb, (int, float)):
                min_commit_headroom_gb = headroom_gb if min_commit_headroom_gb is None else min(min_commit_headroom_gb, headroom_gb)
            abort_reason = check_commit_headroom_abort(headroom_gb, min_headroom_gb=2.0)
            if abort_reason:
                print(f"[soak ABORT] {abort_reason}", flush=True)
                break

            cycle_idx += 1
            label = f"soak-{args.mode}-c{cycle_idx:02d}"
            c_start = time.monotonic()
            flags_json = json.dumps({
                **fingerprint,
                "config_hash": cfg_hash,
                "soak_mode": args.mode,
                "soak_cycle": cycle_idx,
            })
            cmd = [
                PYTHON_EXE,
                "scripts/bench_runner.py",
                "--bridge-url", gw_url,
                "--engine-direct-url", gw_url,
                "--label", label,
                "--suite", args.suite,
                "--turns", str(args.cycle_turns),
                "--warmup", "0",
                "--kv", str(profile.cache_type_k),
                "--ctx", str(profile.ctx_size),
                "--thinking-budget", str(profile.reasoning_budget),
                "--reasoning-format", str(profile.reasoning_format),
                "--retry-max-tokens", str(req_defaults.get("code_max_tokens", profile.reasoning_budget + 1024)),
                "--temperature", str(req_defaults["temperature"]),
                "--top-p", str(req_defaults["top_p"]),
                "--top-k", str(req_defaults["top_k"]),
                "--min-p", str(req_defaults["min_p"]),
                "--repeat-penalty", str(req_defaults["repeat_penalty"]),
                "--engine-cmd-json", json.dumps(eng_argv),
                "--flags-json", flags_json,
            ]
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=child_env, check=False)
            wall_s = round(time.monotonic() - c_start, 2)

            runs = sorted((REPO_ROOT / "benchmarks" / "runs").glob(f"*-{label}.json"))
            healthy_after, _ = _check_gateway_health(f"{gw_url}/health", timeout_s=5.0)
            rec: dict[str, Any] = {
                "cycle": cycle_idx,
                "label": label,
                "ts_utc": utc_now_iso(),
                "elapsed_s": round(time.monotonic() - t0, 1),
                "rc": proc.returncode,
                "wall_s": wall_s,
                "gateway_alive": gw_proc.poll() is None,
                "engine_alive": healthy_after,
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
            cycles.append(rec)
            with cycles_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if proc.returncode != 0 or not healthy_after or gw_proc.poll() is not None:
                crashed = True
                abort_reason = f"cycle_{cycle_idx}_failed_rc_{proc.returncode}"
                break
            if (time.monotonic() - t0) < args.duration_s:
                time.sleep(args.pause_between_cycles_s)

        elapsed_total = round(time.monotonic() - t0, 1)
    except Exception as exc:
        elapsed_total = round(time.monotonic() - t0, 1)
        crashed = True
        abort_reason = f"{type(exc).__name__}: {exc}"
        fingerprint = parse_engine_fingerprint_compat(eng_argv, props=props_snap, request_defaults=req_defaults)
    finally:
        # Stop ONLY processes started by this soak run (verified by pid + create_time)
        if guard_pid_rec is not None:
            stop_tracked_process(guard_pid_rec["pid"], guard_pid_rec["create_time"], timeout_s=10.0)
        if gw_pid_rec is not None:
            stop_tracked_process(gw_pid_rec["pid"], gw_pid_rec["create_time"], timeout_s=10.0)
        if eng_pid_rec is not None:
            stop_tracked_process(eng_pid_rec["pid"], eng_pid_rec["create_time"], timeout_s=10.0)
        gw_log.close()
        guard_log.close()

    ended_at = utc_now_iso()
    hb_stats = _summarize_heartbeats_file(hb_path)
    drift = _compute_drift(cycles)
    all_p50 = _nearest_rank_pct(all_turn_ttfts, 50.0)
    all_p95 = _nearest_rank_pct(all_turn_ttfts, 95.0)
    all_p99 = _nearest_rank_pct(all_turn_ttfts, 99.0)
    present_sensors = detect_present_sensors(hb_path, cycles)
    commit_min = min_commit_headroom_gb
    if hb_stats["commit_headroom_min_gb"] is not None:
        commit_min = hb_stats["commit_headroom_min_gb"] if commit_min is None else min(commit_min, hb_stats["commit_headroom_min_gb"])

    flat_summary = {
        "actual_duration_s": elapsed_total,
        "all_turns_ttft_p50_ms": all_p50,
        "all_turns_ttft_p95_ms": all_p95,
        "all_turns_ttft_p99_ms": all_p99,
        "decode_drift_pct": drift.get("drift_pct"),
        "abs_decode_drift_pct": drift.get("abs_drift_pct"),
        "first_quarter_decode_tps": drift.get("first_quarter_decode_tps"),
        "last_quarter_decode_tps": drift.get("last_quarter_decode_tps"),
        "page_faults_per_sec": hb_stats["page_faults_per_sec"],
        "vram_peak_mb": hb_stats["vram_peak_mb"],
        "commit_headroom_min_gb": commit_min,
        "crashed_or_hung": crashed,
        "abort_reason": abort_reason,
        "present_sensors": present_sensors,
        "cycles_completed": len(cycles),
    }
    eval_res = evaluate_soak_summary(
        flat_summary,
        expected_duration_s=float(args.duration_s),
        pilot_present_sensors=pilot_sensors,
    )
    leftover: list[dict[str, Any]] = []
    for rec in (guard_pid_rec, gw_pid_rec, eng_pid_rec):
        if rec is None:
            continue
        try:
            p = psutil.Process(rec["pid"])
            if p.is_running() and (rec["create_time"] is None or abs(p.create_time() - rec["create_time"]) <= 1.0):
                leftover.append(rec)
        except psutil.NoSuchProcess:
            pass

    status = eval_res["status"]
    reason_parts = list(eval_res["failure_reasons"])
    if leftover:
        status = "FAIL"
        reason_parts.append(f"leftover_processes: {leftover}")
    reason = None if status == "PASS" else "; ".join(reason_parts)

    raw_files: list[dict[str, Any]] = []
    for p in (hb_path, cycles_path, gw_log_path, guard_log_path):
        if p.is_file():
            raw_files.append(file_sha256_entry(p))
    if pilot_raw_entry is not None:
        raw_files.append(pilot_raw_entry)

    # Display unavailable fields explicitly as {"value": "N/A", "reason": ...} inside run-record summary
    record_summary = {
        k: (v if v is not None else na_value(f"{k} unavailable in {args.mode} run"))
        for k, v in flat_summary.items()
    }
    run_record = build_run_record(
        run_id=run_id,
        run_type=f"g7_{args.mode}",
        status=status,
        config_hash=cfg_hash,
        config_hash_full=cfg_hash_full,
        config_source=config_source,
        fingerprint=fingerprint,
        started_at=started_at,
        ended_at=ended_at,
        wall_s=elapsed_total,
        raw_files=raw_files,
        summary=record_summary,
        reason=reason,
        extra={
            "target_duration_s": args.duration_s,
            "actual_duration_s": elapsed_total,
            "gateway_pid": gw_pid_rec,
            "engine_pid": eng_pid_rec,
            "leftover_processes": leftover,
            "present_sensors": present_sensors,
            "pilot_run_id": pilot_run_id,
            "pilot_present_sensors": pilot_sensors,
            "missing_sensors": eval_res["missing_sensors"],
            "evaluation": eval_res,
        },
    )
    summary_path.write_text(json.dumps(run_record, indent=2) + "\n", encoding="utf-8")

    evidence = build_gate_evidence(
        gate="G7",
        subgate=args.mode,
        status=status,
        command=full_cmd,
        started_at=started_at,
        ended_at=ended_at,
        config_hash=cfg_hash,
        config_hash_full=cfg_hash_full,
        raw_files=[*raw_files, file_sha256_entry(summary_path)],
        metrics=record_summary,
        checks={
            "no_crash_or_hang": not crashed,
            "no_leftover_processes": len(leftover) == 0,
            "duration_complete": not eval_res["short_duration"],
            "commit_headroom_ge_2gb": not eval_res["low_headroom"],
            "decode_drift_lt_10pct": not eval_res["high_drift"],
            "no_missing_pilot_sensors": len(eval_res["missing_sensors"]) == 0,
            "all_required_metrics_present": len(eval_res["null_fields"]) == 0,
        },
        reason=reason,
    )
    evidence_path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence, indent=2))
    return status_exit_code(status)


if __name__ == "__main__":
    raise SystemExit(main())
