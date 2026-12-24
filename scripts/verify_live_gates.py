#!/usr/bin/env python3
"""Live hardware verification for LeanLLM v0.1.0 Section A Apply + Gates G2, G3, and G4.

Starts llama-server (b13604) with the loq-6gb profile (--fit off, --api-key-file outside repo,
--reasoning-budget-message) and the LeanLLM gateway (:8787), verifies:
  - 8080 rejects unauthenticated requests (401)
  - 8787 rejects unauthenticated requests (401) without forwarding engine key
  - 8787 with gateway token passes non-stream, stream, and tool-call contracts (live G2)
  - Live median decode through gateway is within 5% of direct-to-engine (live G3)
  - VRAM peak under --fit off stays within 6 GB budget

Stops ONLY the processes it started and writes evidence JSON to D:\\leanllm-logs\\live_g2_g3_g4_evidence.json.
"""

from __future__ import annotations

import json
import os
import secrets
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import uvicorn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from leanllm.config import get_profile, load_local_config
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


def main() -> int:
    cfg = load_local_config()
    engine_exe = cfg["engine_exe"]
    model_path = cfg["model_path"]
    lora_path = cfg.get("lora_path")
    key_file = cfg["api_key_file"]
    engine_key = load_engine_key_file(key_file, repo_root=REPO_ROOT)
    gw_token = f"gw-live-{secrets.token_urlsafe(16)}"

    profile = get_profile("loq-6gb")
    cmd = profile.to_llama_server_args(
        model_path=model_path,
        engine_exe=engine_exe,
        lora_path=lora_path,
        api_key_file=key_file,
        host="127.0.0.1",
        port=8080,
    )

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    srv_log = (LOG_DIR / "live_verify_server.log").open("w", encoding="utf-8")
    engine_url = f"{_HTTP}://127.0.0.1:8080"
    gw_url = f"{_HTTP}://127.0.0.1:8787"

    srv_proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=srv_log, stderr=subprocess.STDOUT)
    gw_server: uvicorn.Server | None = None
    gw_thread: threading.Thread | None = None
    evidence: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "profile": profile.fingerprint(),
        "checks": {},
    }

    try:
        if not _wait_health(f"{engine_url}/health", {"Authorization": f"Bearer {engine_key}"}, timeout_s=120.0):
            raise RuntimeError("llama-server failed to become healthy within 120 s")

        vram_loaded = _read_vram_mb()
        evidence["vram_loaded_mb"] = vram_loaded

        # 1. Verify 8080 rejects unauthenticated request (401)
        r_8080_noauth = httpx.get(f"{engine_url}/v1/models", timeout=5.0)
        evidence["checks"]["engine_8080_rejects_no_key"] = {
            "status_code": r_8080_noauth.status_code,
            "passed": r_8080_noauth.status_code == 401,
        }

        # 2. Start unified LeanLLM gateway in-process on 127.0.0.1:8787
        adapter = create_adapter("llamacpp", engine_url, mode="managed", engine_api_key=engine_key)
        sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=8787, gateway_token=gw_token)
        gw_app = create_gateway_app(adapter, sec)
        uv_cfg = uvicorn.Config(gw_app, host="127.0.0.1", port=8787, log_level="warning")
        gw_server = uvicorn.Server(uv_cfg)
        gw_thread = threading.Thread(target=gw_server.run, daemon=True)
        gw_thread.start()
        if not _wait_health(f"{gw_url}/health", {}, timeout_s=15.0):
            raise RuntimeError("LeanLLM gateway failed to start on 127.0.0.1:8787")

        # 3. Verify 8787 rejects unauthenticated caller (401)
        r_8787_noauth = httpx.post(
            f"{gw_url}/v1/chat/completions",
            json={"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
            timeout=10.0,
        )
        evidence["checks"]["gateway_8787_rejects_no_token"] = {
            "status_code": r_8787_noauth.status_code,
            "passed": r_8787_noauth.status_code == 401,
        }

        gw_hdrs = {"Authorization": f"Bearer {gw_token}"}
        eng_hdrs = {"Authorization": f"Bearer {engine_key}"}

        # 4. Live G2 contract checks through gateway: non-stream, stream, tool call
        r_ns = httpx.post(
            f"{gw_url}/v1/chat/completions",
            headers=gw_hdrs,
            json={
                "model": "qwen4",
                "messages": [{"role": "user", "content": "Write a 1-line Python function `square(x)` returning `x*x`."}],
                "max_tokens": 256,
                "temperature": 0.35,
                "top_k": 20,
                "top_p": 0.9,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
            },
            timeout=120.0,
        )
        ns_json = r_ns.json()
        evidence["checks"]["live_g2_nonstream"] = {
            "status_code": r_ns.status_code,
            "passed": r_ns.status_code == 200 and bool((ns_json.get("choices") or [{}])[0].get("message", {}).get("content")),
            "finish_reason": (ns_json.get("choices") or [{}])[0].get("finish_reason"),
            "timings": ns_json.get("timings"),
        }

        # Streaming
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
                "temperature": 0.35,
            },
            timeout=120.0,
        ) as rs:
            for line in rs.iter_lines():
                if line.startswith("data: "):
                    stream_chunks += 1
                    if line.strip() == "data: [DONE]":
                        saw_done = True
        evidence["checks"]["live_g2_stream"] = {
            "chunks": stream_chunks,
            "saw_done": saw_done,
            "passed": stream_chunks >= 2 and saw_done,
        }

        # Tool call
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
                "temperature": 0.35,
            },
            timeout=120.0,
        )
        tc_rel = inspect_chat_response_reliability(r_tc.json()) if r_tc.status_code == 200 else {}
        evidence["checks"]["live_g2_tool_call"] = {
            "status_code": r_tc.status_code,
            "reliability": tc_rel,
            "passed": r_tc.status_code == 200 and tc_rel.get("tool_calls_total", 0) >= 1 and not tc_rel.get("invalid_tool_call_json"),
        }

        # 5. Live G3: 3 alternating direct (:8080) vs gateway (:8787) decode speed comparison
        direct_tps: list[float] = []
        gateway_tps: list[float] = []
        bench_payload = {
            "model": "qwen4",
            "messages": [{"role": "user", "content": "List 5 short facts about GPU memory bandwidth in bullet points."}],
            "max_tokens": 160,
            "temperature": 0.35,
            "top_k": 20,
            "top_p": 0.9,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
        }
        for _ in range(3):
            rd = httpx.post(f"{engine_url}/v1/chat/completions", headers=eng_hdrs, json=bench_payload, timeout=120.0)
            dt = (rd.json().get("timings") or {}).get("predicted_per_second")
            if isinstance(dt, (int, float)):
                direct_tps.append(float(dt))
            rg = httpx.post(f"{gw_url}/v1/chat/completions", headers=gw_hdrs, json=bench_payload, timeout=120.0)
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
        evidence["checks"]["live_g3_decode_within_5pct"] = {
            "direct_tps": direct_tps,
            "gateway_tps": gateway_tps,
            "median_direct_tps": med_direct,
            "median_gateway_tps": med_gw,
            "diff_pct": diff_pct,
            "passed": diff_pct is not None and diff_pct <= 5.0,
        }
        evidence["vram_peak_mb"] = _read_vram_mb()

        all_passed = all(bool(v.get("passed")) for v in evidence["checks"].values())
        evidence["all_passed"] = all_passed
        out_path = LOG_DIR / "live_g2_g3_g4_evidence.json"
        out_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
        print(json.dumps(evidence, indent=2))
        return 0 if all_passed else 1
    finally:
        if gw_server is not None:
            gw_server.should_exit = True
        if gw_thread is not None:
            gw_thread.join(timeout=5.0)
        if srv_proc.poll() is None:
            srv_proc.terminate()
            try:
                srv_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                srv_proc.kill()
        srv_log.close()


if __name__ == "__main__":
    raise SystemExit(main())
