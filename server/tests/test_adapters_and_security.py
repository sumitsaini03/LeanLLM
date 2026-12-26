"""Contract, security, reliability, and latency tests for LeanLLM v0.1.0 adapters & gateway."""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from server.adapters import (
    check_ollama_context_length,
    create_adapter,
    evaluate_context_guard,
    inspect_chat_response_reliability,
)
from server.gateway import create_gateway_app
from server.security import GatewaySecurityConfig, load_engine_key_file, validate_bind_config
from server.tests.fake_backends import (
    build_fake_llamacpp_app,
    build_fake_ollama_app,
    build_fake_openai_app,
)

_HTTP = "http"
_LOCAL_URL = f"{_HTTP}://127.0.0.1:8080"
_REMOTE_URL = f"{_HTTP}://192.168.1.50:8080"
_ALLOWED_ORIGIN = f"{_HTTP}://127.0.0.1:8787"
_EVIL_ORIGIN = f"{_HTTP}://evil.example"


def _make_gateway(backend_type: str, fake_app, *, gateway_token: str | None = "gw-secret", engine_key: str | None = None, **gw_kwargs):
    adapter = create_adapter(backend_type, _LOCAL_URL, engine_api_key=engine_key)
    sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=8787, gateway_token=gateway_token)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake_app), base_url=_LOCAL_URL)
    app = create_gateway_app(adapter, sec, http_client=client, **gw_kwargs)
    return app, TestClient(app)


# ---------------------------------------------------------------------------
# 1. SECURITY TESTS (every SECURITY line from v0.1.0 spec)
# ---------------------------------------------------------------------------


def test_security_non_loopback_bind_refused_without_token():
    with pytest.raises(ValueError, match="Refusing non-loopback bind"):
        validate_bind_config("0.0.0.0", None)
    with pytest.raises(ValueError, match="Refusing non-loopback bind"):
        GatewaySecurityConfig(bind_host="0.0.0.0", gateway_token="")
    # Allowed when gateway token is present
    cfg = GatewaySecurityConfig(bind_host="0.0.0.0", gateway_token="strong-token")
    assert cfg.bind_host == "0.0.0.0"


def test_security_v1_requires_caller_token_and_never_attaches_engine_key():
    fake = build_fake_llamacpp_app(api_key="engine-secret-key")
    _, tc = _make_gateway("llamacpp", fake, gateway_token="gw-secret", engine_key="engine-secret-key")

    # Request without caller token -> 401 and upstream MUST NOT be called
    r = tc.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 401
    assert fake.state.seen_auth_headers == []

    # Request with wrong caller token -> 401 and upstream MUST NOT be called
    r2 = tc.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer wrong-token"},
        json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r2.status_code == 401
    assert fake.state.seen_auth_headers == []

    # Request with valid caller token -> 200 and engine key forwarded to upstream
    r3 = tc.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer gw-secret"},
        json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r3.status_code == 200
    assert fake.state.seen_auth_headers == ["Bearer engine-secret-key"]


def test_security_host_and_origin_validation():
    fake = build_fake_llamacpp_app()
    _, tc = _make_gateway("llamacpp", fake, gateway_token="gw-secret")

    # Bad Host header -> 403
    r_bad_host = tc.get("/health", headers={"Host": "evil.example:8787"})
    assert r_bad_host.status_code == 403

    # Bad Origin header -> 403
    r_bad_origin = tc.get("/health", headers={"Origin": _EVIL_ORIGIN})
    assert r_bad_origin.status_code == 403

    # Allowed Origin -> 200 and echoed (never wildcard '*')
    r_ok = tc.get("/health", headers={"Origin": _ALLOWED_ORIGIN})
    assert r_ok.status_code == 200
    assert r_ok.headers.get("access-control-allow-origin") == _ALLOWED_ORIGIN


def test_security_ollama_passthrough_adds_no_credential_and_is_loopback_only():
    fake = build_fake_ollama_app(num_ctx=4096)
    adapter = create_adapter("ollama", _LOCAL_URL, engine_api_key="should-be-ignored")
    sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=8787, gateway_token="gw-secret")
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake), base_url=_LOCAL_URL)
    app = create_gateway_app(adapter, sec, http_client=client)
    tc = TestClient(app)

    r = tc.post("/api/chat", json={"model": "qwen4:35b", "messages": [{"role": "user", "content": "ping"}]})
    assert r.status_code == 200
    assert len(fake.state.seen_auth_headers) >= 1
    assert all(h is None for h in fake.state.seen_auth_headers)

    # Non-loopback client check helper rejects remote IPs
    assert sec.is_loopback_client("127.0.0.1") is True
    assert sec.is_loopback_client("10.0.0.42") is False


def test_security_key_file_must_be_outside_repo(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    inside = repo / "engine.key"
    inside.write_text("secret123", encoding="utf-8")
    with pytest.raises(ValueError, match="OUTSIDE the repository"):
        load_engine_key_file(inside, repo_root=repo)

    outside = tmp_path / "outside.key"
    outside.write_text("secret-outside\n", encoding="utf-8")
    assert load_engine_key_file(outside, repo_root=repo) == "secret-outside"


def test_security_prompt_and_reply_not_logged_by_default():
    fake = build_fake_llamacpp_app()
    app, tc = _make_gateway("llamacpp", fake, gateway_token="gw-secret")
    secret_prompt = "TOP_SECRET_USER_PROMPT_999"
    r = tc.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer gw-secret"},
        json={"model": "m", "messages": [{"role": "user", "content": secret_prompt}]},
    )
    assert r.status_code == 200
    entry = app.state.turn_log[-1]
    assert entry["messages"] == "<redacted>"
    assert entry["reply"] == "<redacted>"
    assert secret_prompt not in str(entry)


# ---------------------------------------------------------------------------
# 2. ADAPTER CONTRACT TESTS (llamacpp, ollama, openai)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend_type", ["llamacpp", "ollama", "openai"])
def test_contract_nonstream_stream_tool_error_and_prompt_preservation(backend_type: str):
    if backend_type == "llamacpp":
        fake = build_fake_llamacpp_app()
    elif backend_type == "ollama":
        fake = build_fake_ollama_app()
    else:
        fake = build_fake_openai_app(include_usage=True)

    app, tc = _make_gateway(backend_type, fake, gateway_token="gw-secret")
    auth = {"Authorization": "Bearer gw-secret"}

    # Health & models
    assert tc.get("/health").status_code == 200
    assert tc.get("/v1/models", headers=auth).status_code == 200

    # Non-streaming + zero mutation of prompt/tools/sampling
    req_body = {
        "model": "m",
        "temperature": 0.42,
        "top_p": 0.88,
        "messages": [{"role": "user", "content": "exact prompt"}],
        "tools": [{"type": "function", "function": {"name": "fn", "parameters": {"type": "object"}}}],
    }
    r = tc.post("/v1/chat/completions", headers=auth, json=req_body)
    assert r.status_code == 200
    assert fake.state.seen_requests[-1] == req_body  # Verbatim, never mutated

    # Streaming
    r_stream = tc.post("/v1/chat/completions", headers=auth, json={**req_body, "stream": True})
    assert r_stream.status_code == 200
    assert "data: [DONE]" in r_stream.text

    # Tool call
    r_tool = tc.post("/v1/chat/completions", headers=auth, json={**req_body, "x_fake_mode": "tool_call"})
    assert r_tool.status_code == 200
    rel = inspect_chat_response_reliability(r_tool.json())
    assert rel["tool_calls_total"] == 1
    assert rel["invalid_tool_call_json"] is False

    # Upstream error propagation
    r_err = tc.post("/v1/chat/completions", headers=auth, json={**req_body, "x_fake_mode": "error"})
    assert r_err.status_code >= 500


def test_truthful_metrics_and_na_reasons_per_backend():
    # llama.cpp reports timings + cache_n
    llama_ad = create_adapter("llamacpp", _LOCAL_URL, mode="managed")
    assert llama_ad.capabilities.local_hardware_telemetry is True
    m_llama = llama_ad.extract_metrics(
        {"usage": {"prompt_tokens": 100, "completion_tokens": 20}, "timings": {"cache_n": 80, "prompt_per_second": 400.0, "predicted_per_second": 16.5}},
        ttft_ms=50.0, itl_ms=10.0, total_ms=200.0,
    )
    assert m_llama["cached_prompt_tokens"]["value"] == 80
    assert m_llama["decode_tps"]["value"] == 16.5

    # Ollama on /v1 marks prefill/decode speed & cache as N/A with reason; on /api/chat computes them
    ol_ad = create_adapter("ollama", _LOCAL_URL)
    m_ol_v1 = ol_ad.extract_metrics({"usage": {"prompt_tokens": 90, "completion_tokens": 12}}, ttft_ms=40.0, itl_ms=None, total_ms=100.0, route="/v1/chat/completions")
    assert m_ol_v1["decode_tps"]["available"] is False
    assert m_ol_v1["decode_tps"]["display"] == "N/A"
    assert "native /api/*" in m_ol_v1["decode_tps"]["reason"]

    m_ol_native = ol_ad.extract_metrics(
        {"prompt_eval_count": 100, "prompt_eval_duration": 500_000_000, "eval_count": 20, "eval_duration": 1_000_000_000, "prompt_eval_cached_count": 64},
        ttft_ms=40.0, itl_ms=None, total_ms=100.0, route="/api/chat",
    )
    assert m_ol_native["prefill_tps"]["value"] == 200.0
    assert m_ol_native["decode_tps"]["value"] == 20.0
    assert m_ol_native["cached_prompt_tokens"]["value"] == 64

    # OpenAI remote backend has local_hardware_telemetry=False and prefill/decode N/A
    oa_ad = create_adapter("openai", _REMOTE_URL)
    assert oa_ad.capabilities.local_hardware_telemetry is False
    m_oa = oa_ad.extract_metrics({}, ttft_ms=30.0, itl_ms=None, total_ms=80.0)
    assert m_oa["prompt_tokens"]["available"] is False
    assert m_oa["decode_tps"]["available"] is False
    assert m_oa["decode_tps"]["reason"]


def test_reliability_context_guard_ollama_4k_and_invalid_tool_json():
    # Context guard: warn at 80%, reject past 32K (no silent trim), compact if opt-in
    g_warn = evaluate_context_guard(27000, 32768)
    assert g_warn.ok is True and g_warn.action == "warn"
    g_reject = evaluate_context_guard(33000, 32768, allow_compaction=False)
    assert g_reject.ok is False and g_reject.action == "reject"
    assert "Refusing silent trimming" in (g_reject.error or "")
    g_compact = evaluate_context_guard(33000, 32768, allow_compaction=True)
    assert g_compact.ok is True and g_compact.action == "compact"

    # Gateway enforces context guard on real message size -> clear 400 error instead of silent trim
    fake = build_fake_llamacpp_app()
    _, tc = _make_gateway("llamacpp", fake, gateway_token="gw-secret", context_limit_override=32768)
    r_ctx = tc.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer gw-secret"},
        json={"model": "m", "messages": [{"role": "user", "content": "x" * (34000 * 4)}]},
    )
    assert r_ctx.status_code == 400
    assert r_ctx.json()["error"]["code"] == "context_limit_exceeded"

    # Ollama 4K detection
    chk4k = check_ollama_context_length({"parameters": "num_ctx 4096"})
    assert chk4k.is_default_4k is True
    assert "OLLAMA_CONTEXT_LENGTH" in (chk4k.remediation or "")
    chk32k = check_ollama_context_length({"parameters": "num_ctx 32768"})
    assert chk32k.is_default_4k is False

    # finish_reason=length and invalid tool-call JSON detection
    r_trunc = tc.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer gw-secret"},
        json={"model": "m", "messages": [{"role": "user", "content": "hi"}], "x_fake_mode": "truncate"},
    )
    assert inspect_chat_response_reliability(r_trunc.json())["truncated"] is True

    r_bad_tc = tc.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer gw-secret"},
        json={"model": "m", "messages": [{"role": "user", "content": "hi"}], "x_fake_mode": "invalid_tool_json"},
    )
    assert inspect_chat_response_reliability(r_bad_tc.json())["invalid_tool_call_json"] is True


def test_g3_gateway_added_latency_p95_under_20ms_on_fake_backend():
    """Gate G3 (fake backend): gateway overhead P95 < 20 ms."""
    fake = build_fake_llamacpp_app()
    _, tc = _make_gateway("llamacpp", fake, gateway_token="gw-secret")
    auth = {"Authorization": "Bearer gw-secret"}
    payload = {"model": "m", "messages": [{"role": "user", "content": "ping"}]}
    # Warmup
    assert tc.post("/v1/chat/completions", headers=auth, json=payload).status_code == 200
    latencies_ms = []
    for _ in range(30):
        t0 = time.perf_counter()
        r = tc.post("/v1/chat/completions", headers=auth, json=payload)
        assert r.status_code == 200
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    latencies_ms.sort()
    p95 = latencies_ms[int(0.95 * (len(latencies_ms) - 1))]
    assert p95 < 20.0, f"Gateway fake-backend P95 latency {p95:.2f} ms exceeded 20 ms gate"
