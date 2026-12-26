#!/usr/bin/env python3
"""Gate G2 (Ollama attach) & Gate G6 (>32K context overflow/compaction) turnkey runners.

Emits gate-evidence-v1 JSON and strictly enforces Law 3 exit codes:
  PASS=0, FAIL=1, INCOMPLETE=2, UNTESTED=3, BLOCKED=4.

Gate G6 sends a REAL prompt strictly exceeding context_limit (no synthetic token-count shortcut),
verifies default mode returns HTTP 400 (context_limit_exceeded) before reaching the engine,
verifies opt-in compaction returns HTTP 200 preserving a pinned fact and logging a real
reduction, and runs a real negative control (guard off -> must FAIL).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import sys
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.evidence_schema import (
    build_gate_evidence,
    build_real_overflow_messages,
    na_value,
    resolve_caller_gateway_token,
    status_exit_code,
    utc_now_iso,
)
from server.adapters import create_adapter
from server.gateway import create_gateway_app
from server.security import GatewaySecurityConfig

_HTTP = "http"
LOG_DIR = Path(os.environ.get("LEANLLM_LOG_DIR", r"D:\leanllm-logs"))


def _estimate_bytes_div_4(messages: list[dict[str, Any]]) -> int:
    return math.ceil(len(json.dumps(messages).encode("utf-8")) / 4)


def run_g2_ollama(*, ollama_url: str, fake: bool = False, command: list[str] | None = None) -> dict[str, Any]:
    started_at = utc_now_iso()
    gw_token = f"gw-g2-{secrets.token_urlsafe(12)}"
    adapter = create_adapter("ollama", ollama_url, mode="attach")
    sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=8787, gateway_token=gw_token)

    client: httpx.AsyncClient | None
    if fake:
        from server.tests.fake_backends import build_fake_ollama_app

        fake_app = build_fake_ollama_app(num_ctx=4096)
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake_app), base_url=ollama_url)
    else:
        client = None

    app = create_gateway_app(adapter, sec, http_client=client)
    cmd = command or ["python", "scripts/run_gate_checks.py", "--gate", "g2_ollama", "--url", ollama_url]

    with TestClient(app) as tc:
        try:
            r_health = tc.get("/health")
        except Exception as exc:
            return build_gate_evidence(
                gate="G2",
                subgate="ollama_attach",
                status="UNTESTED",
                command=cmd,
                started_at=started_at,
                ended_at=utc_now_iso(),
                metrics={"ollama_url": ollama_url, "error_type": type(exc).__name__},
                checks={"ollama_reachable": False},
                reason="Ollama daemon not reachable; start 'ollama serve' to run live G2 Ollama check.",
            )

        if r_health.status_code != 200 or not r_health.json().get("ok"):
            return build_gate_evidence(
                gate="G2",
                subgate="ollama_attach",
                status="UNTESTED",
                command=cmd,
                started_at=started_at,
                ended_at=utc_now_iso(),
                metrics={"ollama_url": ollama_url, "health_status": r_health.status_code},
                checks={"ollama_reachable": False},
                reason="Ollama daemon not reachable; start 'ollama serve' to run live G2 Ollama check.",
            )

        health_json = r_health.json()
        ch = health_json.get("config_hash") or na_value("config_hash not exposed on /health")
        ch_full = health_json.get("config_hash_full") or na_value("config_hash_full not exposed on /health")

        r_tags = tc.get("/api/tags")
        r_adapter = tc.get("/api/adapter")
        models = (r_tags.json().get("models") or []) if r_tags.status_code == 200 else []
        model_name = models[0].get("name") if models else "qwen4:35b"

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
    checks = {
        "tags_200": r_tags.status_code == 200,
        "v1_no_token_401": r_unauth.status_code == 401,
        "v1_chat_200": r_v1.status_code == 200,
        "native_api_chat_200": r_native.status_code == 200,
    }
    passed = all(checks.values())
    return build_gate_evidence(
        gate="G2",
        subgate="ollama_attach",
        status="PASS" if passed else "FAIL",
        command=cmd,
        started_at=started_at,
        ended_at=utc_now_iso(),
        config_hash=ch,
        config_hash_full=ch_full,
        metrics={
            "mode": "fake" if fake else "live",
            "ollama_url": ollama_url,
            "model_tested": model_name,
            "ollama_context_check": ollama_ctx,
        },
        checks=checks,
        reason=None if passed else f"Failed checks: {[k for k, v in checks.items() if not v]}",
    )


def _eval_default_overflow_check(
    tc: TestClient,
    *,
    headers: dict[str, str],
    model: str,
    messages: list[dict[str, Any]],
    approx_tokens: int,
    seen_engine_requests: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    before_count = len(seen_engine_requests) if seen_engine_requests is not None else 0
    resp = tc.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": model, "messages": messages, "max_tokens": 256},
    )
    after_count = len(seen_engine_requests) if seen_engine_requests is not None else None
    err_code: str | None = None
    try:
        err_code = (resp.json().get("error") or {}).get("code")
    except Exception:
        err_code = None
    reached_engine = (after_count > before_count) if after_count is not None else (resp.status_code == 200)
    passed = (resp.status_code == 400) and (err_code == "context_limit_exceeded") and (not reached_engine)
    return {
        "actual_prompt_tokens": approx_tokens,
        "http_status": resp.status_code,
        "error_code": err_code,
        "reached_engine": reached_engine,
        "passed": passed,
    }


def _eval_compaction_overflow_check(
    tc: TestClient,
    *,
    headers: dict[str, str],
    model: str,
    messages: list[dict[str, Any]],
    pinned_fact: str,
    approx_tokens: int,
    compaction_log: list[dict[str, Any]] | None,
    seen_engine_requests: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    before_cmp = len(compaction_log) if compaction_log is not None else 0
    before_eng = len(seen_engine_requests) if seen_engine_requests is not None else 0
    resp = tc.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": model, "messages": messages, "max_tokens": 256},
    )
    after_cmp = len(compaction_log) if compaction_log is not None else 0
    comp_count = after_cmp - before_cmp
    pinned_preserved = False
    prompt_tokens_after: int | None = None
    if seen_engine_requests is not None and len(seen_engine_requests) > before_eng:
        forwarded_msgs = seen_engine_requests[-1].get("messages") or []
        pinned_preserved = any(pinned_fact in str(m.get("content") or "") for m in forwarded_msgs)
        prompt_tokens_after = _estimate_bytes_div_4(forwarded_msgs)
    elif resp.status_code == 200:
        try:
            content = str(((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            pinned_preserved = pinned_fact in content
        except Exception:
            pinned_preserved = False

    compaction_logged = comp_count >= 1
    if compaction_log is not None and compaction_logged:
        last_evt = compaction_log[-1]
        if isinstance(last_evt.get("compacted_prompt_tokens"), int):
            prompt_tokens_after = int(last_evt["compacted_prompt_tokens"])

    passed = (
        resp.status_code == 200
        and compaction_logged
        and pinned_preserved
        and (prompt_tokens_after is None or prompt_tokens_after < approx_tokens)
    )
    return {
        "http_status": resp.status_code,
        "prompt_tokens_before": approx_tokens,
        "prompt_tokens_after": prompt_tokens_after if prompt_tokens_after is not None else na_value("forwarded message count unavailable"),
        "compaction_count": comp_count,
        "compaction_logged": compaction_logged,
        "pinned_fact": pinned_fact,
        "pinned_fact_preserved": pinned_preserved,
        "passed": passed,
    }


def run_g6_overflow(
    *,
    engine_url: str,
    context_limit: int = 32768,
    fake: bool = False,
    model: str = "qwen4",
    pinned_fact: str = "PIN_G6=OMEGA-900",
    gateway_token: str | None = None,
    reject_app: Any | None = None,
    compact_app: Any | None = None,
    neg_guard_off_app: Any | None = None,
    engine_seen_requests_reject: list[dict[str, Any]] | None = None,
    engine_seen_requests_compact: list[dict[str, Any]] | None = None,
    command: list[str] | None = None,
) -> dict[str, Any]:
    """Verify Gate G6 with a REAL >32K-token prompt (no synthetic token-count shortcuts)."""
    started_at = utc_now_iso()
    gw_token = resolve_caller_gateway_token(gateway_token) or f"gw-g6-{secrets.token_urlsafe(12)}"
    auth_hdrs = {"Authorization": f"Bearer {gw_token}"}
    big_msgs, approx_tokens = build_real_overflow_messages(
        context_limit=context_limit,
        min_extra_tokens=2048,
        pinned_fact=pinned_fact,
    )
    assert approx_tokens > context_limit, f"Generated prompt must exceed {context_limit}, got {approx_tokens}"

    cmd = command or ["python", "scripts/run_gate_checks.py", "--gate", "g6_overflow", "--url", engine_url]

    def _build_pair(allow_compaction: bool, limit_override: int | None):
        adapter = create_adapter("llamacpp", engine_url, mode="attach")
        sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=8787, gateway_token=gw_token)
        if fake:
            from server.tests.fake_backends import build_fake_llamacpp_app

            eng_app = build_fake_llamacpp_app(n_ctx=context_limit)
            client: httpx.AsyncClient | None = httpx.AsyncClient(
                transport=httpx.ASGITransport(app=eng_app),
                base_url=engine_url,
            )
            seen = eng_app.state.seen_requests
        else:
            client = None
            seen = None
        gw = create_gateway_app(
            adapter,
            sec,
            http_client=client,
            context_limit_override=limit_override,
            allow_compaction=allow_compaction,
        )
        return gw, seen

    if reject_app is None:
        reject_app, engine_seen_requests_reject = _build_pair(False, context_limit)
    if compact_app is None:
        compact_app, engine_seen_requests_compact = _build_pair(True, context_limit)

    with TestClient(reject_app) as tc_rej:
        # Probe live reachability (don't crash with uncaught ConnectError)
        if not fake:
            try:
                rh = tc_rej.get("/health")
                if rh.status_code != 200:
                    return build_gate_evidence(
                        gate="G6",
                        subgate="overflow_32k",
                        status="UNTESTED",
                        command=cmd,
                        started_at=started_at,
                        ended_at=utc_now_iso(),
                        metrics={"engine_url": engine_url, "health_status": rh.status_code},
                        checks={"engine_reachable": False},
                        reason=f"Target engine at {engine_url} is not healthy (HTTP {rh.status_code}); start engine for live G6.",
                    )
            except Exception as exc:
                return build_gate_evidence(
                    gate="G6",
                    subgate="overflow_32k",
                    status="UNTESTED",
                    command=cmd,
                    started_at=started_at,
                    ended_at=utc_now_iso(),
                    metrics={"engine_url": engine_url, "error_type": type(exc).__name__},
                    checks={"engine_reachable": False},
                    reason=f"Target engine at {engine_url} unreachable ({type(exc).__name__}); start engine for live G6.",
                )

        rej_health_resp = tc_rej.get("/health")
        rej_health = rej_health_resp.json() if rej_health_resp.status_code == 200 else {}
        ch = rej_health.get("config_hash") or na_value("config_hash not exposed on /health")
        ch_full = rej_health.get("config_hash_full") or na_value("config_hash_full not exposed on /health")

        default_res = _eval_default_overflow_check(
            tc_rej,
            headers=auth_hdrs,
            model=model,
            messages=big_msgs,
            approx_tokens=approx_tokens,
            seen_engine_requests=engine_seen_requests_reject,
        )

    with TestClient(compact_app) as tc_cmp:
        compact_res = _eval_compaction_overflow_check(
            tc_cmp,
            headers=auth_hdrs,
            model=model,
            messages=big_msgs,
            pinned_fact=pinned_fact,
            approx_tokens=approx_tokens,
            compaction_log=getattr(compact_app.state, "compaction_log", None),
            seen_engine_requests=engine_seen_requests_compact,
        )

    # Real negative control: context guard disabled (limit_override=None, unguarded engine) MUST FAIL the default check
    neg_seen: list[dict[str, Any]] | None = None
    if neg_guard_off_app is None:
        if fake:
            from server.tests.fake_backends import build_fake_llamacpp_app

            neg_eng = build_fake_llamacpp_app(n_ctx=0)
            neg_seen = neg_eng.state.seen_requests
            neg_adapter = create_adapter("llamacpp", engine_url, mode="attach")
            neg_sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=8787, gateway_token=gw_token)
            neg_guard_off_app = create_gateway_app(
                neg_adapter,
                neg_sec,
                http_client=httpx.AsyncClient(transport=httpx.ASGITransport(app=neg_eng), base_url=engine_url),
                context_limit_override=None,
                allow_compaction=False,
            )
        else:
            neg_guard_off_app, neg_seen = None, None

    if neg_guard_off_app is not None:
        with TestClient(neg_guard_off_app) as tc_neg:
            neg_check = _eval_default_overflow_check(
                tc_neg,
                headers=auth_hdrs,
                model=model,
                messages=big_msgs,
                approx_tokens=approx_tokens,
                seen_engine_requests=neg_seen,
            )
        observed_neg = "PASS" if neg_check["passed"] else "FAIL"
        neg_ctrl = {
            "description": "Context guard disabled must FAIL the overflow rejection check",
            "command": ["run_g6_overflow", "--guard-off-negative-control"],
            "expected_status": "FAIL",
            "observed_status": observed_neg,
            "passed": observed_neg == "FAIL",
            "detail": neg_check,
            "raw_files": [],
        }
    else:
        neg_ctrl = {
            "description": "Negative control skipped in live mode without guard-off runner",
            "command": [],
            "expected_status": "FAIL",
            "observed_status": "UNTESTED",
            "passed": False,
            "raw_files": [],
        }

    checks = {
        "prompt_strictly_over_context_limit": approx_tokens > context_limit,
        "default_reject_400_before_engine": bool(default_res["passed"]),
        "opt_in_compaction_200_pinned_preserved": bool(compact_res["passed"]),
        "negative_control_guard_off_fails": bool(neg_ctrl["passed"]),
    }
    failed = [k for k, v in checks.items() if not v]
    status = "PASS" if not failed else "FAIL"
    return build_gate_evidence(
        gate="G6",
        subgate="overflow_32k",
        status=status,
        command=cmd,
        started_at=started_at,
        ended_at=utc_now_iso(),
        config_hash=ch,
        config_hash_full=ch_full,
        negative_control=neg_ctrl,
        metrics={
            "mode": "fake" if fake else "live",
            "context_limit": context_limit,
            "count_basis": "estimated_bytes_div_4",
            "default_mode": default_res,
            "compaction_mode": compact_res,
        },
        checks=checks,
        reason=None if status == "PASS" else f"Failed G6 checks: {', '.join(failed)}",
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Gate G2 (Ollama) or Gate G6 (>32K overflow/compaction).")
    ap.add_argument("--gate", required=True, choices=["g2_ollama", "g6_overflow"])
    ap.add_argument("--url", default=None)
    ap.add_argument("--context-limit", type=int, default=32768)
    ap.add_argument("--gateway-token", default=None)
    ap.add_argument("--fake-backend", action="store_true", default=False)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    full_cmd = ["python", "scripts/run_gate_checks.py", *(argv if argv is not None else sys.argv[1:])]
    if args.gate == "g2_ollama":
        url = args.url or f"{_HTTP}://127.0.0.1:11434"
        res = run_g2_ollama(ollama_url=url, fake=args.fake_backend, command=full_cmd)
        default_out = LOG_DIR / "gate_g2_ollama_evidence.json"
    else:
        url = args.url or f"{_HTTP}://127.0.0.1:8080"
        res = run_g6_overflow(
            engine_url=url,
            context_limit=args.context_limit,
            fake=args.fake_backend,
            gateway_token=args.gateway_token,
            command=full_cmd,
        )
        default_out = LOG_DIR / "gate_g6_overflow_evidence.json"

    out_path = Path(args.out) if args.out else default_out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return status_exit_code(res["status"])


if __name__ == "__main__":
    raise SystemExit(main())
