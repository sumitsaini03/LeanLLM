#!/usr/bin/env python3
"""Live hardware verification for LeanLLM v0.1.0 Gates G2 (llama.cpp), G3 (<=5%), and G4 (401/403).

Loads configs/frozen_v010.json by default (or warns clearly with --allow-unfrozen for W3 smoke),
verifies ports are free before starting, enforces readiness wait, stops ONLY processes it started
(verifying pid + create_time), stamps code-computed config_hash & fingerprint, emits
gate-evidence-v1 JSON, and exits 0 ONLY on PASS (FAIL=1, INCOMPLETE=2, UNTESTED=3, BLOCKED=4).
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import uvicorn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from leanllm.config import EngineProfile, get_profile, load_local_config
from scripts.evidence_schema import (
    assert_port_free,
    build_gate_evidence,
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
from server.adapters import create_adapter, inspect_chat_response_reliability
from server.gateway import create_gateway_app
from server.security import GatewaySecurityConfig, load_engine_key_file

_HTTP = "http"
LOG_DIR = Path(os.environ.get("LEANLLM_LOG_DIR", r"D:\leanllm-logs"))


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
            r = httpx.get(url, headers=headers, timeout=3.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify live Gates G2 (llama.cpp), G3, and G4.")
    ap.add_argument("--frozen-config", default=None, help="Path to frozen_v010.json.")
    ap.add_argument(
        "--allow-unfrozen",
        action="store_true",
        default=False,
        help="Allow running unfrozen loq-6gb defaults (W3 smoke only; prints warning).",
    )
    ap.add_argument("--engine-port", type=int, default=8080)
    ap.add_argument("--gateway-port", type=int, default=8787)
    ap.add_argument("--log-dir", default=str(LOG_DIR))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    started_at = utc_now_iso()
    full_cmd = ["python", "scripts/verify_live_gates.py", *(argv if argv is not None else sys.argv[1:])]
    log_dir = Path(args.log_dir)
    out_path = Path(args.out) if args.out else (log_dir / "live_g2_g3_g4_evidence.json")

    try:
        manifest, manifest_path = resolve_frozen_manifest(args.frozen_config)
    except Exception as exc:
        ev = build_gate_evidence(
            gate="G2_G3_G4",
            status="FAIL",
            command=full_cmd,
            started_at=started_at,
            ended_at=utc_now_iso(),
            reason=f"Failed to load frozen config: {exc}",
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(ev, indent=2))
        return status_exit_code("FAIL")

    if manifest is not None:
        prof_dict = dict(manifest["profile"])
        known = set(EngineProfile.__dataclass_fields__.keys())
        profile = EngineProfile(**{k: v for k, v in prof_dict.items() if k in known})
        req_defaults = dict(manifest.get("request_defaults") or profile_to_request_defaults(prof_dict))
        backend_flags = dict(manifest.get("backend_flags") or {"request_timeout_s": 600.0})
        config_source = "frozen"
    elif args.allow_unfrozen:
        print(
            "[WARN] No frozen_v010.json found; --allow-unfrozen set, running unfrozen profile 'loq-6gb' (W3 smoke only).",
            file=sys.stderr,
        )
        profile = get_profile("loq-6gb")
        prof_dict = profile.fingerprint()
        req_defaults = profile_to_request_defaults(prof_dict)
        backend_flags = {"request_timeout_s": 600.0}
        manifest_path = None
        config_source = "profile_default"
    else:
        ev = build_gate_evidence(
            gate="G2_G3_G4",
            status="BLOCKED",
            command=full_cmd,
            started_at=started_at,
            ended_at=utc_now_iso(),
            reason="configs/frozen_v010.json missing; run freeze_config.py or pass --allow-unfrozen for W3 smoke.",
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(ev, indent=2))
        return status_exit_code("BLOCKED")

    try:
        assert_port_free("127.0.0.1", args.engine_port, role="llama-server")
        assert_port_free("127.0.0.1", args.gateway_port, role="gateway")
    except RuntimeError as exc:
        ev = build_gate_evidence(
            gate="G2_G3_G4",
            status="BLOCKED",
            command=full_cmd,
            started_at=started_at,
            ended_at=utc_now_iso(),
            reason=str(exc),
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(ev, indent=2))
        return status_exit_code("BLOCKED")

    cfg = load_local_config()
    engine_exe = cfg["engine_exe"]
    model_path = cfg["model_path"]
    lora_path = cfg.get("lora_path")
    key_file = cfg["api_key_file"]
    engine_key = load_engine_key_file(key_file, repo_root=REPO_ROOT)
    gw_token = os.environ.get("LEANLLM_GATEWAY_TOKEN", "").strip() or f"gw-live-{secrets.token_urlsafe(16)}"

    cmd = profile.to_llama_server_args(
        model_path=model_path,
        engine_exe=engine_exe,
        lora_path=lora_path,
        api_key_file=key_file,
        host="127.0.0.1",
        port=args.engine_port,
    )
    cfg_hash, cfg_hash_full = canonical_config_hash(
        {
            "backend_type": "llamacpp",
            "engine_args": cmd,
            "request_defaults": req_defaults,
            "backend_flags": backend_flags,
        }
    )

    log_dir.mkdir(parents=True, exist_ok=True)
    srv_log_path = log_dir / "live_verify_server.log"
    srv_log = srv_log_path.open("w", encoding="utf-8")
    engine_url = f"{_HTTP}://127.0.0.1:{args.engine_port}"
    gw_url = f"{_HTTP}://127.0.0.1:{args.gateway_port}"

    srv_proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=srv_log, stderr=subprocess.STDOUT)
    srv_pid_rec = capture_pid_record(srv_proc.pid, role="llama-server")
    gw_server: uvicorn.Server | None = None
    gw_thread: threading.Thread | None = None
    checks: dict[str, Any] = {}
    metrics: dict[str, Any] = {
        "config_source": config_source,
        "engine_pid": srv_pid_rec,
    }
    raw_files: list[dict[str, Any]] = []
    if manifest_path is not None and manifest_path.is_file():
        raw_files.append(file_sha256_entry(manifest_path))

    try:
        if not _wait_health(f"{engine_url}/health", {"Authorization": f"Bearer {engine_key}"}, timeout_s=120.0):
            raise RuntimeError(f"llama-server failed to become healthy within 120 s on port {args.engine_port}")

        props_snap: dict[str, Any] | None = None
        try:
            rp = httpx.get(f"{engine_url}/props", headers={"Authorization": f"Bearer {engine_key}"}, timeout=5.0)
            if rp.status_code == 200:
                props_snap = rp.json()
        except Exception:
            props_snap = None
        fp = parse_engine_fingerprint_compat(cmd, props=props_snap, request_defaults=req_defaults)
        metrics["fingerprint"] = fp
        vram_loaded = _read_vram_mb()
        metrics["vram_loaded_mb"] = vram_loaded if vram_loaded is not None else na_value("NVML unavailable")

        # 1. Engine rejects unauthenticated request (401)
        r_eng_noauth = httpx.get(f"{engine_url}/v1/models", timeout=5.0)
        checks["engine_rejects_no_key"] = r_eng_noauth.status_code == 401

        # 2. Start unified LeanLLM gateway in-process
        adapter = create_adapter("llamacpp", engine_url, mode="managed", engine_api_key=engine_key)
        sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=args.gateway_port, gateway_token=gw_token)

        def _status_provider() -> dict[str, Any]:
            rc = srv_proc.poll()
            return {"engine_alive": rc is None, "engine_exit_code": rc, "engine_pid": srv_proc.pid}

        gw_app = create_gateway_app(
            adapter,
            sec,
            config_hash=cfg_hash,
            engine_status_provider=_status_provider,
            request_timeout_s=float(backend_flags.get("request_timeout_s", 600.0)),
        )
        uv_cfg = uvicorn.Config(gw_app, host="127.0.0.1", port=args.gateway_port, log_level="warning")
        gw_server = uvicorn.Server(uv_cfg)
        gw_thread = threading.Thread(target=gw_server.run, daemon=True)
        gw_thread.start()
        if not _wait_health(f"{gw_url}/health", {}, timeout_s=15.0):
            raise RuntimeError(f"LeanLLM gateway failed to start on 127.0.0.1:{args.gateway_port}")

        # 3. Gateway rejects unauthenticated caller (401) & exposes zero engine key on /health
        r_gw_health = httpx.get(f"{gw_url}/health", timeout=5.0)
        checks["health_no_engine_key"] = engine_key not in r_gw_health.text
        r_gw_noauth = httpx.post(
            f"{gw_url}/v1/chat/completions",
            json={"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
            timeout=10.0,
        )
        checks["gateway_rejects_no_token"] = r_gw_noauth.status_code == 401

        gw_hdrs = {"Authorization": f"Bearer {gw_token}"}
        eng_hdrs = {"Authorization": f"Bearer {engine_key}"}
        sampling = {
            "temperature": req_defaults["temperature"],
            "top_k": req_defaults["top_k"],
            "top_p": req_defaults["top_p"],
            "min_p": req_defaults["min_p"],
            "repeat_penalty": req_defaults["repeat_penalty"],
        }

        # 4. Live G2 contract checks through gateway
        r_ns = httpx.post(
            f"{gw_url}/v1/chat/completions",
            headers=gw_hdrs,
            json={
                "model": "qwen4",
                "messages": [{"role": "user", "content": "Write a 1-line Python function `square(x)` returning `x*x`."}],
                "max_tokens": int(req_defaults.get("code_max_tokens", 1280)),
                **sampling,
            },
            timeout=600.0,
        )
        ns_json = r_ns.json()
        checks["live_g2_nonstream"] = r_ns.status_code == 200 and bool(
            (ns_json.get("choices") or [{}])[0].get("message", {}).get("content")
        )

        stream_chunks = 0
        saw_done = False
        with httpx.stream(
            "POST",
            f"{gw_url}/v1/chat/completions",
            headers=gw_hdrs,
            json={
                "model": "qwen4",
                "stream": True,
                "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
                "max_tokens": 64,
                **sampling,
            },
            timeout=600.0,
        ) as rs:
            for line in rs.iter_lines():
                if line.startswith("data:"):
                    stream_chunks += 1
                    if line.strip() == "data: [DONE]":
                        saw_done = True
        checks["live_g2_stream"] = stream_chunks >= 2 and saw_done

        r_tc = httpx.post(
            f"{gw_url}/v1/chat/completions",
            headers=gw_hdrs,
            json={
                "model": "qwen4",
                "messages": [{"role": "user", "content": "Call search_logs with query='vram'."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "search_logs",
                            "description": "Search local logs",
                            "parameters": {
                                "type": "object",
                                "properties": {"query": {"type": "string"}},
                                "required": ["query"],
                            },
                        },
                    }
                ],
                "max_tokens": 256,
                **sampling,
            },
            timeout=600.0,
        )
        tc_rel = inspect_chat_response_reliability(r_tc.json()) if r_tc.status_code == 200 else {}
        checks["live_g2_tool_call"] = (
            r_tc.status_code == 200
            and tc_rel.get("tool_calls_total", 0) >= 1
            and not tc_rel.get("invalid_tool_call_json")
        )

        # 5. Live G3: 3 alternating direct vs gateway decode speed comparison
        direct_tps: list[float] = []
        gateway_tps: list[float] = []
        bench_payload = {
            "model": "qwen4",
            "messages": [{"role": "user", "content": "List 5 short facts about GPU memory bandwidth in bullet points."}],
            "max_tokens": 160,
            **sampling,
        }
        for _ in range(3):
            rd = httpx.post(f"{engine_url}/v1/chat/completions", headers=eng_hdrs, json=bench_payload, timeout=600.0)
            dt = (rd.json().get("timings") or {}).get("predicted_per_second")
            if isinstance(dt, (int, float)):
                direct_tps.append(float(dt))
            rg = httpx.post(f"{gw_url}/v1/chat/completions", headers=gw_hdrs, json=bench_payload, timeout=600.0)
            gt = (rg.json().get("timings") or {}).get("predicted_per_second")
            if isinstance(gt, (int, float)):
                gateway_tps.append(float(gt))

        med_direct = round(statistics.median(direct_tps), 2) if direct_tps else None
        med_gw = round(statistics.median(gateway_tps), 2) if gateway_tps else None
        diff_pct = (
            round(abs(med_gw - med_direct) / med_direct * 100.0, 2)
            if med_direct and med_gw
            else None
        )
        checks["live_g3_decode_within_5pct"] = diff_pct is not None and diff_pct <= 5.0
        checks["props_match_argv"] = not bool(fp.get("props_mismatch"))
        metrics["live_g3"] = {
            "direct_tps": direct_tps,
            "gateway_tps": gateway_tps,
            "median_direct_tps": med_direct if med_direct is not None else na_value("no direct timings"),
            "median_gateway_tps": med_gw if med_gw is not None else na_value("no gateway timings"),
            "diff_pct": diff_pct if diff_pct is not None else na_value("cannot compute decode diff"),
        }
        vram_peak = _read_vram_mb()
        metrics["vram_peak_mb"] = vram_peak if vram_peak is not None else na_value("NVML unavailable")

        failed = [k for k, v in checks.items() if not v]
        status = "PASS" if not failed else "FAIL"
        reason = None if status == "PASS" else f"Failed checks: {', '.join(failed)}"
    except Exception as exc:
        status = "FAIL"
        reason = f"Live verification error ({type(exc).__name__}): {exc}"
    finally:
        if gw_server is not None:
            gw_server.should_exit = True
        if gw_thread is not None:
            gw_thread.join(timeout=5.0)
        stop_tracked_process(srv_pid_rec["pid"], srv_pid_rec["create_time"], timeout_s=10.0)
        srv_log.close()
        if srv_log_path.is_file():
            raw_files.append(file_sha256_entry(srv_log_path))

    ev = build_gate_evidence(
        gate="G2_G3_G4",
        status=status,
        command=full_cmd,
        started_at=started_at,
        ended_at=utc_now_iso(),
        config_hash=cfg_hash,
        config_hash_full=cfg_hash_full,
        raw_files=raw_files,
        metrics=metrics,
        checks=checks,
        reason=reason,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(ev, indent=2))
    return status_exit_code(status)


if __name__ == "__main__":
    raise SystemExit(main())
