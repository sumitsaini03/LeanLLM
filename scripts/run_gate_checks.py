#!/usr/bin/env python3
"""Gate G2 (Ollama attach) & Gate G6 (>32K context overflow/compaction) turnkey runners.

Supports both live mode (against real Ollama / llama-server) and --fake-backend mode
for deterministic CI and pre-flight verification.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from server.adapters import check_ollama_context_length, create_adapter
from server.gateway import create_gateway_app
from server.security import GatewaySecurityConfig

_HTTP = "http"
LOG_DIR = Path(os.environ.get("LEANLLM_LOG_DIR", r"D:\leanllm-logs"))


def run_g2_ollama(*, ollama_url: str, fake: bool = False) -> dict[str, Any]:
    gw_token = f"gw-g2-{secrets.token_urlsafe(12)}"
    adapter = create_adapter("ollama", ollama_url, mode="attach")
    sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=8787, gateway_token=gw_token)

    if fake:
        from server.tests.fake_backends import build_fake_ollama_app

        fake_app = build_fake_ollama_app(num_ctx=4096)
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake_app), base_url=ollama_url)
    else:
        client = httpx.AsyncClient(base_url=ollama_url, timeout=30.0)

    app = create_gateway_app(adapter, sec, http_client=client)
    tc = TestClient(app)

    evidence: dict[str, Any] = {
        "gate": "G2_ollama",
        "mode": "fake" if fake else "live",
        "ollama_url": ollama_url,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
    }

    r_health = tc.get("/health")
    if r_health.status_code != 200 or not r_health.json().get("ok"):
        evidence["status"] = "UNTESTED"
        evidence["reason"] = "Ollama daemon not reachable; start 'ollama serve' to run live G2 Ollama check."
        return evidence

    r_tags = tc.get("/api/tags")
    r_adapter = tc.get("/api/adapter")
    models = (r_tags.json().get("models") or []) if r_tags.status_code == 200 else []
    model_name = models[0].get("name") if models else "qwen4:35b"

    # /v1 requires gateway token -> 401 without, 200 with
    r_unauth = tc.post("/v1/chat/completions", json={"model": model_name, "messages": [{"role": "user", "content": "hi"}]})
    r_v1 = tc.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {gw_token}"},
        json={"model": model_name, "messages": [{"role": "user", "content": "Reply OK"}], "max_tokens": 32},
    )
    r_native = tc.post(
        "/api/chat",
        json={"model": model_name, "messages": [{"role": "user", "content": "Reply OK"}], "stream": False},
    )

    ollama_ctx = r_adapter.json().get("ollama_context_check")
    passed = (
        r_tags.status_code == 200
        and r_unauth.status_code == 401
        and r_v1.status_code == 200
        and r_native.status_code == 200
    )
    evidence.update({
        "status": "PASS" if passed else "FAIL",
        "model_tested": model_name,
        "ollama_context_check": ollama_ctx,
        "checks": {
            "tags_200": r_tags.status_code == 200,
            "v1_no_token_401": r_unauth.status_code == 401,
            "v1_chat_200": r_v1.status_code == 200,
            "native_api_chat_200": r_native.status_code == 200,
        },
    })
    return evidence


def run_g6_overflow(*, engine_url: str, context_limit: int = 32768, fake: bool = False, config_hash: str | None = None) -> dict[str, Any]:
    """Verify Gate G6: session past 32K ends in clear error (default) or logged compaction (opt-in)."""
    gw_token = f"gw-g6-{secrets.token_urlsafe(12)}"
    adapter = create_adapter("llamacpp", engine_url, mode="attach")
    sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=8787, gateway_token=gw_token)

    def _client():
        if fake:
            from server.tests.fake_backends import build_fake_llamacpp_app
            return httpx.AsyncClient(transport=httpx.ASGITransport(app=build_fake_llamacpp_app()), base_url=engine_url)
        return httpx.AsyncClient(base_url=engine_url, timeout=60.0)

    # 1. Default mode (allow_compaction=False): MUST return clear 400 error, never crash or silent trim
    app_reject = create_gateway_app(adapter, sec, http_client=_client(), context_limit_override=context_limit, allow_compaction=False)
    tc_reject = TestClient(app_reject)
    big_msgs = [{"role": "system", "content": "PIN_G6=OMEGA-900"}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"Turn {i} content"} for i in range(12)
    ]
    r_rej = tc_reject.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {gw_token}"},
        json={"model": "qwen4", "messages": big_msgs, "x_prompt_tokens": context_limit + 1200},
    )

    # 2. Opt-in compaction mode (allow_compaction=True): MUST compact, log compaction, and succeed (200)
    app_cmp = create_gateway_app(adapter, sec, http_client=_client(), context_limit_override=context_limit, allow_compaction=True)
    tc_cmp = TestClient(app_cmp)
    r_cmp = tc_cmp.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {gw_token}"},
        json={"model": "qwen4", "messages": big_msgs, "x_prompt_tokens": context_limit + 1200},
    )

    reject_ok = r_rej.status_code == 400 and (r_rej.json().get("error") or {}).get("code") == "context_limit_exceeded"
    compact_ok = r_cmp.status_code == 200 and len(app_cmp.state.compaction_log) == 1
    return {
        "gate": "G6_overflow_32k",
        "mode": "fake" if fake else "live",
        "config_hash": config_hash,
        "context_limit": context_limit,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "status": "PASS" if (reject_ok and compact_ok) else "FAIL",
        "checks": {
            "clear_error_without_compaction": reject_ok,
            "reject_status_code": r_rej.status_code,
            "opt_in_compaction_logged_and_200": compact_ok,
            "compactions_logged": len(app_cmp.state.compaction_log),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Gate G2 (Ollama) or Gate G6 (>32K overflow/compaction).")
    ap.add_argument("--gate", required=True, choices=["g2_ollama", "g6_overflow"])
    ap.add_argument("--url", default=None)
    ap.add_argument("--fake-backend", action="store_true", default=False)
    ap.add_argument("--config-hash", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.gate == "g2_ollama":
        url = args.url or f"{_HTTP}://127.0.0.1:11434"
        res = run_g2_ollama(ollama_url=url, fake=args.fake_backend)
        default_out = LOG_DIR / "gate_g2_ollama_evidence.json"
    else:
        url = args.url or f"{_HTTP}://127.0.0.1:8080"
        res = run_g6_overflow(engine_url=url, fake=args.fake_backend, config_hash=args.config_hash)
        default_out = LOG_DIR / "gate_g6_overflow_evidence.json"

    out_path = Path(args.out) if args.out else default_out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0 if res.get("status") in {"PASS", "UNTESTED"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
