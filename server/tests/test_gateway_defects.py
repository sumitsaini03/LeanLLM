"""Fail-first regression & contract tests for LeanLLM v0.1.0 gateway defects.

Covers: D4, D5, D6, D9, D15, D16, D17 (gateway slice), plus DashboardDeps
router mount & loopback/non-loopback auth matrix verification using a stub router.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import APIRouter, Depends, FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.testclient import TestClient

from server.adapters import (
    check_ollama_context_length,
    create_adapter,
    evaluate_context_guard,
)
from server.gateway import create_gateway_app
from server.security import GatewaySecurityConfig

_HTTP = "http"
_LOCAL_URL = f"{_HTTP}://127.0.0.1:8080"
_GW_TOK = "gw-test-token-123"
_ENG_KEY = "engine-secret-key-xyz"
_AUTH = {"Authorization": f"Bearer {_GW_TOK}"}


def _client_for(app: FastAPI, base_url: str = _LOCAL_URL) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=base_url)


# ---------------------------------------------------------------------------
# D4: Upstream open-before-200 status & header passthrough (Retry-After)
# ---------------------------------------------------------------------------


def test_d4_streaming_and_nonstream_429_500_passthrough_with_retry_after():
    upstream = FastAPI()

    @upstream.get("/v1/models")
    async def models():
        return JSONResponse(
            {"error": {"message": "rate limited"}},
            status_code=429,
            headers={"Retry-After": "5", "X-RateLimit-Remaining-Requests": "0"},
        )

    @upstream.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        mode = body.get("x_mode", "429")
        if mode == "429":
            return JSONResponse(
                {"error": {"message": "too many requests"}},
                status_code=429,
                headers={
                    "Retry-After": "7",
                    "X-RateLimit-Remaining-Requests": "0",
                    "Set-Cookie": "session=secret-cookie",
                },
            )
        return JSONResponse({"error": {"message": "boom"}}, status_code=500)

    adapter = create_adapter("openai", _LOCAL_URL)
    sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=8787, gateway_token=_GW_TOK)
    app = create_gateway_app(adapter, sec, http_client=_client_for(upstream))
    tc = TestClient(app)

    # Streaming 429 must NOT become HTTP 200
    rs = tc.post(
        "/v1/chat/completions",
        headers=_AUTH,
        json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}], "x_mode": "429"},
    )
    assert rs.status_code == 429
    assert rs.headers.get("retry-after") == "7"
    assert rs.headers.get("x-ratelimit-remaining-requests") == "0"
    assert "set-cookie" not in {k.lower() for k in rs.headers}
    assert "application/json" in rs.headers.get("content-type", "")
    assert len(app.state.turn_log) == 1
    assert app.state.turn_log[-1]["status_code"] == 429
    assert app.state.turn_log[-1]["turn_status"] == "error"
    assert app.state.turn_log[-1]["retry_after"] == "7"

    # Streaming 500 must NOT become HTTP 200
    rs500 = tc.post(
        "/v1/chat/completions",
        headers=_AUTH,
        json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}], "x_mode": "500"},
    )
    assert rs500.status_code == 500
    assert app.state.turn_log[-1]["status_code"] == 500

    # Non-streaming 429 preserves Retry-After
    rns = tc.post(
        "/v1/chat/completions",
        headers=_AUTH,
        json={"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}], "x_mode": "429"},
    )
    assert rns.status_code == 429
    assert rns.headers.get("retry-after") == "7"

    # /v1/models 429 preserves Retry-After
    rm = tc.get("/v1/models", headers=_AUTH)
    assert rm.status_code == 429
    assert rm.headers.get("retry-after") == "5"


# ---------------------------------------------------------------------------
# D5: Ollama default streaming NDJSON (/api/chat, /api/generate) & /api/ps
# ---------------------------------------------------------------------------


def _build_ndjson_ollama_app(*, ps_models: list[dict[str, Any]] | None = None, show_payload: dict[str, Any] | None = None) -> FastAPI:
    upstream = FastAPI()
    upstream.state.seen_auth = []
    upstream.state.seen_show_bodies = []

    @upstream.get("/api/tags")
    async def tags(req: Request):
        upstream.state.seen_auth.append(req.headers.get("authorization"))
        return {"models": [{"name": "qwen4:35b"}]}

    @upstream.get("/api/ps")
    async def ps(req: Request):
        upstream.state.seen_auth.append(req.headers.get("authorization"))
        return {"models": ps_models if ps_models is not None else []}

    @upstream.post("/api/show")
    async def show(req: Request):
        upstream.state.seen_auth.append(req.headers.get("authorization"))
        body = await req.json()
        upstream.state.seen_show_bodies.append(body)
        if show_payload is None:
            return JSONResponse({"error": "model not found"}, status_code=404)
        return show_payload

    @upstream.post("/api/chat")
    async def chat(req: Request):
        upstream.state.seen_auth.append(req.headers.get("authorization"))
        body = await req.json()
        if body.get("x_rate_limit"):
            return JSONResponse({"error": "busy"}, status_code=429, headers={"Retry-After": "3"})
        if body.get("stream") is False:
            return {
                "model": body.get("model", "qwen4:35b"),
                "message": {"role": "assistant", "content": "ok"},
                "done": True,
                "prompt_eval_count": 40,
                "prompt_eval_duration": 200_000_000,
                "eval_count": 8,
                "eval_duration": 400_000_000,
                "prompt_eval_cached_count": 16,
            }

        async def _ndjson():
            yield (json.dumps({"model": "qwen4:35b", "message": {"role": "assistant", "content": ""}, "done": False}) + "\n").encode()
            await asyncio.sleep(0.08)
            yield (json.dumps({"model": "qwen4:35b", "message": {"role": "assistant", "content": "Hel"}, "done": False}) + "\n").encode()
            yield (json.dumps({"model": "qwen4:35b", "message": {"role": "assistant", "content": "lo"}, "done": False}) + "\n").encode()
            yield (json.dumps({
                "model": "qwen4:35b",
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 100,
                "prompt_eval_duration": 500_000_000,
                "eval_count": 20,
                "eval_duration": 1_000_000_000,
                "prompt_eval_cached_count": 64,
            }) + "\n").encode()

        return StreamingResponse(_ndjson(), media_type="application/x-ndjson")

    @upstream.post("/api/generate")
    async def generate(req: Request):
        upstream.state.seen_auth.append(req.headers.get("authorization"))
        body = await req.json()
        if body.get("stream") is False:
            return {"model": body.get("model", "qwen4:35b"), "response": "ok", "done": True}

        async def _ndjson():
            yield (json.dumps({"model": "qwen4:35b", "response": "Hi", "done": False}) + "\n").encode()
            yield (json.dumps({
                "model": "qwen4:35b",
                "response": "!",
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 50,
                "prompt_eval_duration": 250_000_000,
                "eval_count": 10,
                "eval_duration": 500_000_000,
            }) + "\n").encode()

        return StreamingResponse(_ndjson(), media_type="application/x-ndjson")

    return upstream


def test_d5_ollama_default_streaming_and_api_ps():
    upstream = _build_ndjson_ollama_app(ps_models=[{"name": "qwen4:35b", "context_length": 32768}])
    adapter = create_adapter("ollama", _LOCAL_URL, engine_api_key=_ENG_KEY)
    sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=8787, gateway_token=_GW_TOK)
    app = create_gateway_app(adapter, sec, http_client=_client_for(upstream))
    tc = TestClient(app)

    # /api/ps enabled on Ollama loopback, adds NO credential
    r_ps = tc.get("/api/ps")
    assert r_ps.status_code == 200
    assert r_ps.json()["models"][0]["context_length"] == 32768

    # /api/chat default (stream omitted -> true) streams NDJSON and extracts metrics
    r_chat = tc.post("/api/chat", json={"model": "qwen4:35b", "messages": [{"role": "user", "content": "hi"}]})
    assert r_chat.status_code == 200
    assert "application/x-ndjson" in r_chat.headers.get("content-type", "")
    lines = [json.loads(line) for line in r_chat.text.splitlines() if line.strip()]
    assert len(lines) == 4 and lines[-1]["done"] is True
    last_chat = app.state.turn_log[-1]
    assert last_chat["turn_status"] == "ok"
    assert last_chat["metrics"]["prompt_tokens"]["value"] == 100
    assert last_chat["metrics"]["decode_tps"]["value"] == 20.0
    assert last_chat["metrics"]["cached_prompt_tokens"]["value"] == 64
    assert last_chat["ttft_ms"] >= 50.0

    # /api/generate default (stream omitted -> true) streams NDJSON and extracts metrics
    r_gen = tc.post("/api/generate", json={"model": "qwen4:35b", "prompt": "hi"})
    assert r_gen.status_code == 200
    assert "application/x-ndjson" in r_gen.headers.get("content-type", "")
    gen_lines = [json.loads(line) for line in r_gen.text.splitlines() if line.strip()]
    assert gen_lines[-1]["done"] is True
    assert app.state.turn_log[-1]["metrics"]["completion_tokens"]["value"] == 10

    # Non-stream explicit stream: false still returns JSON
    r_ns = tc.post("/api/chat", json={"model": "qwen4:35b", "stream": False, "messages": [{"role": "user", "content": "hi"}]})
    assert r_ns.status_code == 200
    assert "application/json" in r_ns.headers.get("content-type", "")

    # Non-200 passthrough on /api/chat preserves 429 + Retry-After
    r_rl = tc.post("/api/chat", json={"model": "qwen4:35b", "x_rate_limit": True, "messages": [{"role": "user", "content": "hi"}]})
    assert r_rl.status_code == 429
    assert r_rl.headers.get("retry-after") == "3"

    # Zero engine credentials added on any Ollama native call
    assert all(h is None for h in upstream.state.seen_auth)

    # /api/ps returns 404 on non-Ollama backend
    oa_adapter = create_adapter("openai", _LOCAL_URL)
    oa_app = create_gateway_app(oa_adapter, sec, http_client=_client_for(FastAPI()))
    assert TestClient(oa_app).get("/api/ps").status_code == 404


def test_d5_ollama_native_blocked_for_non_loopback_client():
    upstream = _build_ndjson_ollama_app(ps_models=[{"name": "qwen4:35b", "context_length": 32768}])
    adapter = create_adapter("ollama", _LOCAL_URL)
    sec = GatewaySecurityConfig(bind_host="0.0.0.0", port=8787, gateway_token=_GW_TOK, allowed_hosts={"127.0.0.1:8787", "testserver"})
    app = create_gateway_app(adapter, sec, http_client=_client_for(upstream))
    tc = TestClient(app, client=("192.168.1.55", 50000))
    assert tc.get("/api/ps", headers=_AUTH).status_code == 403
    assert tc.post("/api/chat", headers=_AUTH, json={"model": "qwen4:35b", "messages": []}).status_code == 403


# ---------------------------------------------------------------------------
# D6: Real token counting (messages+tools), max_tokens reserve, byte-for-byte,
#     and opt-in compaction preserving system+pinned+tool pairs
# ---------------------------------------------------------------------------


def _build_counting_llamacpp_app(*, n_ctx: int = 100) -> FastAPI:
    upstream = FastAPI()
    upstream.state.seen_raw_bodies = []
    upstream.state.seen_chat_payloads = []
    upstream.state.seen_apply_payloads = []

    @upstream.get("/health")
    async def health():
        return {"status": "ok"}

    @upstream.get("/props")
    async def props():
        return {"default_generation_settings": {"n_ctx": n_ctx}, "total_slots": 1}

    @upstream.post("/apply-template")
    async def apply_template(req: Request):
        body = await req.json()
        upstream.state.seen_apply_payloads.append(body)
        parts = []
        for m in body.get("messages") or []:
            parts.append(f"{m.get('role')}:{m.get('content') or ''}")
            if m.get("tool_calls"):
                parts.append(json.dumps(m["tool_calls"]))
        if body.get("tools"):
            parts.append(json.dumps(body["tools"]))
        return {"prompt": " ".join(parts)}

    @upstream.post("/tokenize")
    async def tokenize(req: Request):
        body = await req.json()
        content = str(body.get("content") or "")
        # Whitespace tokenization for deterministic exact testing
        tokens = list(range(len(content.split())))
        return {"tokens": tokens}

    @upstream.post("/v1/chat/completions")
    async def chat(req: Request):
        raw = await req.body()
        upstream.state.seen_raw_bodies.append(raw)
        body = json.loads(raw)
        upstream.state.seen_chat_payloads.append(body)
        return {
            "id": "c1",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            "timings": {"prompt_n": 10, "predicted_n": 2, "cache_n": 0, "prompt_per_second": 100.0, "predicted_per_second": 20.0},
        }

    return upstream


def test_d6_real_context_guard_max_tokens_and_byte_passthrough():
    upstream = _build_counting_llamacpp_app(n_ctx=50)
    adapter = create_adapter("llamacpp", _LOCAL_URL, mode="managed")
    sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=8787, gateway_token=_GW_TOK)
    app = create_gateway_app(adapter, sec, http_client=_client_for(upstream))
    tc = TestClient(app)

    # 1. Oversized real messages + tools (NO x_prompt_tokens) -> 400 BEFORE reaching engine
    big_text = " ".join(f"w{i}" for i in range(60))
    r_big = tc.post(
        "/v1/chat/completions",
        headers=_AUTH,
        json={
            "model": "m",
            "messages": [{"role": "user", "content": big_text}],
            "tools": [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}],
        },
    )
    assert r_big.status_code == 400
    assert r_big.json()["error"]["code"] == "context_limit_exceeded"
    guard = r_big.json()["error"]["guard"]
    assert guard["count_method"] == "llamacpp_apply_template_tokenize"
    assert guard["estimated"] is False
    assert guard["context_limit"] == 50
    assert guard["context_limit_source"] == "llamacpp_props"
    assert upstream.state.seen_chat_payloads == []
    assert app.state.turn_log[-1]["turn_status"] == "rejected"

    # 2. Prompt alone fits (30 <= 50), but prompt + max_tokens (30 + 25 = 55 > 50) -> 400
    med_text = " ".join(f"t{i}" for i in range(30))
    r_res = tc.post(
        "/v1/chat/completions",
        headers=_AUTH,
        json={"model": "m", "messages": [{"role": "user", "content": med_text}], "max_tokens": 25},
    )
    assert r_res.status_code == 400
    assert r_res.json()["error"]["guard"]["reserved_output_tokens"] == 25
    assert upstream.state.seen_chat_payloads == []

    # 3. Normal request passing guard is forwarded BYTE-FOR-BYTE
    raw_normal = b'{  "model": "m", "temperature": 0.700, "messages": [ { "role": "user", "content": "hi" } ] }'
    r_ok = tc.post(
        "/v1/chat/completions",
        headers={**_AUTH, "Content-Type": "application/json"},
        content=raw_normal,
    )
    assert r_ok.status_code == 200
    assert upstream.state.seen_raw_bodies == [raw_normal]


def test_d6_estimated_fallback_and_unknown_limit():
    # Backend with no /props and no /tokenize -> unknown limit allows + labels N/A
    oa_up = FastAPI()

    @oa_up.post("/v1/chat/completions")
    async def chat():
        return {"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}

    sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=8787, gateway_token=_GW_TOK)
    oa_app = create_gateway_app(create_adapter("openai", _LOCAL_URL), sec, http_client=_client_for(oa_up))
    oa_tc = TestClient(oa_app)
    r_unk = oa_tc.post("/v1/chat/completions", headers=_AUTH, json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    assert r_unk.status_code == 200
    h = oa_tc.get("/health").json()
    assert h["context_limit"] is None
    assert h["context_limit_display"] == "N/A"
    assert h["context_limit_source"] == "unknown"
    assert h["context_limit_known"] is False
    assert h["reason"]

    # Backend with explicit context_limit_override=64 and no /tokenize -> estimated count rejects huge prompt
    est_app = create_gateway_app(
        create_adapter("openai", _LOCAL_URL),
        sec,
        http_client=_client_for(oa_up),
        context_limit_override=64,
    )
    r_est = TestClient(est_app).post(
        "/v1/chat/completions",
        headers=_AUTH,
        json={"model": "m", "messages": [{"role": "user", "content": "abcdefgh" * 80}]},
    )
    assert r_est.status_code == 400
    guard = r_est.json()["error"]["guard"]
    assert guard["estimated"] is True
    assert guard["count_method"] == "estimated_bytes_div_4"
    assert guard["context_limit_source"] == "override"


def test_d6_compaction_preserves_system_pinned_and_tool_pairs_and_rechecks():
    upstream = _build_counting_llamacpp_app(n_ctx=90)
    adapter = create_adapter("llamacpp", _LOCAL_URL, mode="managed")
    sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=8787, gateway_token=_GW_TOK)
    app = create_gateway_app(adapter, sec, http_client=_client_for(upstream), allow_compaction=True)
    tc = TestClient(app)

    filler = " ".join(f"x{i}" for i in range(18))
    msgs = [
        {"role": "system", "content": "SYS_A"},
        {"role": "system", "content": "SYS_B"},
        {"role": "user", "content": f"old turn 1 {filler}"},
        {"role": "assistant", "content": f"old reply 1 {filler}"},
        {"role": "user", "content": "PIN_G6=OMEGA-900", "pinned": True},
        {"role": "user", "content": f"old turn 2 {filler}"},
        {"role": "assistant", "content": f"old reply 2 {filler}"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "tc_1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "tc_1", "content": "pong"},
        {"role": "user", "content": "final question"},
    ]
    r = tc.post("/v1/chat/completions", headers=_AUTH, json={"model": "m", "messages": msgs})
    assert r.status_code == 200
    sent_msgs = upstream.state.seen_chat_payloads[-1]["messages"]
    assert any(m.get("content") == "SYS_A" for m in sent_msgs)
    assert any(m.get("content") == "SYS_B" for m in sent_msgs)
    assert any("PIN_G6=OMEGA-900" in str(m.get("content")) for m in sent_msgs)
    # Tool call and its tool result must stay paired (never split)
    tc_idx = next((i for i, m in enumerate(sent_msgs) if m.get("tool_calls")), None)
    tool_idx = next((i for i, m in enumerate(sent_msgs) if m.get("role") == "tool"), None)
    assert (tc_idx is None and tool_idx is None) or (tc_idx is not None and tool_idx == tc_idx + 1)
    assert len(app.state.compaction_log) == 1
    clog = app.state.compaction_log[0]
    assert clog["compacted_prompt_tokens"] < clog["original_prompt_tokens"]
    assert clog["dropped_messages"] > 0
    assert clog["preserved_pinned_count"] >= 1

    # Uncompactable huge single pinned/user message -> still 400 after compaction, NOT falsely logged
    before_logs = len(app.state.compaction_log)
    r_still = tc.post(
        "/v1/chat/completions",
        headers=_AUTH,
        json={"model": "m", "messages": [{"role": "user", "content": " ".join(f"z{i}" for i in range(120))}]},
    )
    assert r_still.status_code == 400
    assert r_still.json()["error"]["code"] == "context_limit_exceeded_after_compaction"
    assert len(app.state.compaction_log) == before_logs


# ---------------------------------------------------------------------------
# D9: TTFT/ITL semantics, split SSE/UTF-8, tool assembly, truncation, cancel/error
# ---------------------------------------------------------------------------


def test_d9_ttft_ignores_role_only_and_keepalive_and_handles_split_utf8_and_tools():
    upstream = FastAPI()

    @upstream.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        mode = body.get("x_mode", "role_delay")

        async def _sse():
            if mode == "role_delay":
                yield b": keepalive\n\n"
                yield b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n'
                await asyncio.sleep(0.15)
                # Split SSE line AND split 4-byte UTF-8 rocket emoji across chunks
                evt = ('data: {"choices":[{"index":0,"delta":{"content":"Hi \xf0"}}]}\n\n')
                raw_line = 'data: {"choices":[{"index":0,"delta":{"content":"Hi 🚀"}}]}\n\n'.encode("utf-8")
                emoji_pos = raw_line.index("🚀".encode("utf-8"))
                yield raw_line[: emoji_pos + 2]
                await asyncio.sleep(0.06)
                yield raw_line[emoji_pos + 2 :]
                yield b'data: {"choices":[{"index":0,"delta":{"content":"!"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":3}}\n\n'
                yield b"data: [DONE]\n\n"
            elif mode == "split_tools":
                parts = [
                    {"choices": [{"index": 0, "delta": {"role": "assistant"}}]},
                    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_9", "type": "function", "function": {"name": "get_log", "arguments": ""}}]}}]},
                    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"qu'}}]}}]},
                    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'ery":'}}]}}]},
                    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"oom"'}}]}}]},
                    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]}, "finish_reason": "tool_calls"}]},
                ]
                for p in parts:
                    yield f"data: {json.dumps(p)}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"
            elif mode == "invalid_tool":
                yield b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"f","arguments":"{bad"}}]},"finish_reason":"tool_calls"}]}\n\n'
                yield b"data: [DONE]\n\n"
            elif mode == "truncated":
                yield b'data: {"choices":[{"index":0,"delta":{"reasoning_content":"think"},"finish_reason":"length"}]}\n\n'
                yield b"data: [DONE]\n\n"
            elif mode == "incomplete":
                yield b'data: {"choices":[{"index":0,"delta":{"content":"cut"}}]}\n\n'

        return StreamingResponse(_sse(), media_type="text/event-stream")

    adapter = create_adapter("openai", _LOCAL_URL)
    sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=8787, gateway_token=_GW_TOK)
    app = create_gateway_app(adapter, sec, http_client=_client_for(upstream))
    tc = TestClient(app)

    # 1. Role-only chunk + keepalive ignored for TTFT; split UTF-8 rocket preserved
    r1 = tc.post("/v1/chat/completions", headers=_AUTH, json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}], "x_mode": "role_delay"})
    assert r1.status_code == 200
    assert "Hi 🚀" in r1.content.decode("utf-8")
    t1 = app.state.turn_log[-1]
    assert t1["ttft_ms"] >= 120.0
    assert t1["itl_ms"] is not None
    assert t1["finish_reason"] == "stop"
    assert t1["truncated"] is False

    # 2. Tool call split over 5 chunks assembled & validated
    r2 = tc.post("/v1/chat/completions", headers=_AUTH, json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}], "x_mode": "split_tools"})
    assert r2.status_code == 200
    t2 = app.state.turn_log[-1]
    assert t2["tool_calls_total"] == 1
    assert t2["invalid_tool_call_json"] is False
    assert t2["finish_reason"] == "tool_calls"
    assert app.state.last_reliability["tool_calls_total"] == 1

    # 3. Invalid streaming tool JSON flagged
    tc.post("/v1/chat/completions", headers=_AUTH, json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}], "x_mode": "invalid_tool"})
    assert app.state.turn_log[-1]["invalid_tool_call_json"] is True
    assert app.state.last_reliability["invalid_tool_call_json"] is True

    # 4. finish_reason=length sets truncated=True
    tc.post("/v1/chat/completions", headers=_AUTH, json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}], "x_mode": "truncated"})
    t4 = app.state.turn_log[-1]
    assert t4["truncated"] is True
    assert t4["finish_reason"] == "length"
    assert t4["ttft_ms"] is not None  # reasoning_content counts as first meaningful token

    # 5. Incomplete stream (no finish_reason / no [DONE]) sets truncated=True, reason=incomplete_stream
    tc.post("/v1/chat/completions", headers=_AUTH, json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}], "x_mode": "incomplete"})
    t5 = app.state.turn_log[-1]
    assert t5["truncated"] is True
    assert t5["truncation_reason"] == "incomplete_stream"


def test_d9_cancelled_and_failed_stream_logged_redacted():
    class _FailingStream(httpx.AsyncByteStream):
        def __init__(self, fail_with: BaseException):
            self._fail_with = fail_with
            self.closed = False

        async def __aiter__(self):
            yield b'data: {"choices":[{"index":0,"delta":{"content":"part"}}]}\n\n'
            raise self._fail_with

        async def aclose(self):
            self.closed = True

    for exc, expected_status in [
        (asyncio.CancelledError(), "cancelled"),
        (httpx.ReadError("boom SECRET_KEY"), "error"),
    ]:
        stream_obj = _FailingStream(exc)

        async def _handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream_obj)

        client = httpx.AsyncClient(transport=httpx.MockTransport(_handler), base_url=_LOCAL_URL)
        adapter = create_adapter("openai", _LOCAL_URL)
        sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=8787, gateway_token=_GW_TOK)
        app = create_gateway_app(adapter, sec, http_client=client)

        async def _invoke():
            req_scope = {
                "type": "http",
                "method": "POST",
                "path": "/v1/chat/completions",
                "raw_path": b"/v1/chat/completions",
                "query_string": b"",
                "headers": [
                    (b"host", b"127.0.0.1:8787"),
                    (b"authorization", f"Bearer {_GW_TOK}".encode()),
                    (b"content-type", b"application/json"),
                ],
                "client": ("127.0.0.1", 54321),
                "server": ("127.0.0.1", 8787),
                "scheme": "http",
            }
            payload = json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "SECRET_PROMPT"}]}).encode()
            sent = False

            async def _receive():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": payload, "more_body": False}
                return {"type": "http.disconnect"}

            async def _send(_msg):
                pass

            try:
                await app(req_scope, _receive, _send)
            except BaseException:
                pass

        asyncio.run(_invoke())
        assert stream_obj.closed is True
        assert len(app.state.turn_log) == 1
        entry = app.state.turn_log[0]
        assert entry["turn_status"] == expected_status
        assert "SECRET_PROMPT" not in str(entry)


# ---------------------------------------------------------------------------
# D15: Ollama /api/ps context_length discovery (never "default", never 4096)
# ---------------------------------------------------------------------------


def test_d15_ollama_api_ps_discovery_and_no_default_4096():
    # Case 1: /api/ps reports 32768 even when /api/show has no num_ctx
    up1 = _build_ndjson_ollama_app(
        ps_models=[{"name": "qwen4:35b", "context_length": 32768}],
        show_payload={"modelfile": "FROM qwen4:35b", "parameters": "temperature 0.35"},
    )
    app1 = create_gateway_app(create_adapter("ollama", _LOCAL_URL), GatewaySecurityConfig(gateway_token=_GW_TOK), http_client=_client_for(up1))
    tc1 = TestClient(app1)
    ad1 = tc1.get("/api/adapter").json()
    assert ad1["context_limit"] == 32768
    assert ad1["context_limit_source"] == "ollama_api_ps"
    assert ad1["ollama_context_check"]["context_length"] == 32768
    assert ad1["ollama_context_check"]["is_default_4k"] is False
    assert all(b.get("name") != "default" for b in up1.state.seen_show_bodies)

    # Case 2: neither /api/ps nor /api/show reports context length -> unknown (never 4096)
    up2 = _build_ndjson_ollama_app(ps_models=[], show_payload={"modelfile": "FROM qwen4:35b", "parameters": "temperature 0.35"})
    app2 = create_gateway_app(create_adapter("ollama", _LOCAL_URL), GatewaySecurityConfig(gateway_token=_GW_TOK), http_client=_client_for(up2))
    tc2 = TestClient(app2)
    ad2 = tc2.get("/api/adapter").json()
    assert ad2["context_limit"] is None
    assert ad2["context_limit_display"] == "N/A"
    assert ad2["context_limit_source"] == "unknown"
    assert all(b.get("name") != "default" for b in up2.state.seen_show_bodies)
    chk_unk = check_ollama_context_length({"parameters": "temperature 0.35"})
    assert chk_unk.context_length is None
    assert chk_unk.is_default_4k is None


# ---------------------------------------------------------------------------
# D16: Base URL normalization (with or without /v1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw_url", [f"{_LOCAL_URL}", f"{_LOCAL_URL}/v1", f"{_LOCAL_URL}/v1/"])
def test_d16_base_url_with_or_without_v1(raw_url: str):
    from server.adapters import normalize_base_url

    assert normalize_base_url(raw_url) == _LOCAL_URL
    assert normalize_base_url("https://example.invalid/kaggle/v1/") == "https://example.invalid/kaggle"
    assert normalize_base_url("https://example.invalid/api-proxy") == "https://example.invalid/api-proxy"

    upstream = FastAPI()

    @upstream.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": "vllm-m"}]}

    @upstream.post("/v1/chat/completions")
    async def chat():
        return {"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}

    adapter = create_adapter("openai", raw_url)
    app = create_gateway_app(adapter, GatewaySecurityConfig(gateway_token=_GW_TOK), http_client=_client_for(upstream, adapter.base_url))
    tc = TestClient(app)
    assert tc.get("/v1/models", headers=_AUTH).status_code == 200
    assert tc.post("/v1/chat/completions", headers=_AUTH, json={"model": "vllm-m", "messages": [{"role": "user", "content": "hi"}]}).status_code == 200


# ---------------------------------------------------------------------------
# D17: /health zero key leak, engine_alive/503, 502 JSON, 600s timeout
# ---------------------------------------------------------------------------


def test_d17_health_no_key_leak_engine_death_502_and_600s_timeout():
    # Default client timeout has 600 s read timeout
    default_app = create_gateway_app(create_adapter("openai", _LOCAL_URL), GatewaySecurityConfig(gateway_token=_GW_TOK))
    assert default_app.state.http_client.timeout.read == 600.0
    assert default_app.state.http_client.timeout.connect == 10.0
    assert default_app.state.http_client.timeout.write == 60.0
    assert default_app.state.http_client.timeout.pool == 10.0

    # Key-protected upstream /health must NEVER receive engine key from unauthenticated caller
    key_up = FastAPI()
    key_up.state.health_auth = []
    key_up.state.props_auth = []

    @key_up.get("/health")
    async def health(req: Request):
        key_up.state.health_auth.append(req.headers.get("authorization"))
        if req.headers.get("authorization") != f"Bearer {_ENG_KEY}":
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return {"status": "ok"}

    @key_up.get("/props")
    async def props(req: Request):
        key_up.state.props_auth.append(req.headers.get("authorization"))
        if req.headers.get("authorization") != f"Bearer {_ENG_KEY}":
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return {"default_generation_settings": {"n_ctx": 32768}, "total_slots": 1}

    status_state = {"engine_alive": True, "engine_exit_code": None, "engine_pid": 9999}
    adapter = create_adapter("llamacpp", _LOCAL_URL, mode="managed", engine_api_key=_ENG_KEY)
    app = create_gateway_app(
        adapter,
        GatewaySecurityConfig(gateway_token=_GW_TOK),
        http_client=_client_for(key_up),
        config_hash="0123456789abcdef",
        engine_status_provider=lambda: dict(status_state),
    )
    tc = TestClient(app)

    # Unauthenticated /health does NOT send engine key outbound and leaks zero secret
    rh = tc.get("/health")
    assert rh.status_code == 200
    assert key_up.state.health_auth == [None]
    body = rh.json()
    assert body["ok"] is True
    assert body["upstream_auth_required"] is True
    assert body["engine_alive"] is True
    assert body["config_hash"] == "0123456789abcdef"
    assert body["backend_type"] == "llamacpp"
    assert _ENG_KEY not in rh.text
    assert _GW_TOK not in rh.text

    # Unauthenticated /props also never sends engine key outbound
    rp = tc.get("/props")
    assert key_up.state.props_auth == [None]
    assert _ENG_KEY not in rp.text

    # Managed engine death -> 503 with engine_alive: false and 503 engine_dead on /v1/chat/completions
    status_state.update({"engine_alive": False, "engine_exit_code": 137})
    rh_dead = tc.get("/health")
    assert rh_dead.status_code == 503
    assert rh_dead.json()["engine_alive"] is False
    assert rh_dead.json()["engine_exit_code"] == 137
    rc_dead = tc.post("/v1/chat/completions", headers=_AUTH, json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    assert rc_dead.status_code == 503
    assert rc_dead.json()["error"]["code"] == "engine_dead"

    # Unreachable backend -> 502 JSON upstream_unreachable + sanitized error
    async def _down(_req: httpx.Request):
        raise httpx.ConnectError(f"failed with Bearer {_ENG_KEY}")

    down_app = create_gateway_app(
        create_adapter("openai", _LOCAL_URL, engine_api_key=_ENG_KEY),
        GatewaySecurityConfig(gateway_token=_GW_TOK),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_down), base_url=_LOCAL_URL),
    )
    down_tc = TestClient(down_app)
    r_502 = down_tc.post("/v1/chat/completions", headers=_AUTH, json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    assert r_502.status_code == 502
    assert r_502.json()["error"]["code"] == "upstream_unreachable"
    assert _ENG_KEY not in r_502.text
    rh_down = down_tc.get("/health")
    assert rh_down.status_code == 503
    assert _ENG_KEY not in rh_down.text

    # Timeout -> 502 JSON upstream_timeout
    async def _slow(_req: httpx.Request):
        raise httpx.ReadTimeout(f"timed out {_ENG_KEY}")

    to_app = create_gateway_app(
        create_adapter("openai", _LOCAL_URL, engine_api_key=_ENG_KEY),
        GatewaySecurityConfig(gateway_token=_GW_TOK),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_slow), base_url=_LOCAL_URL),
    )
    r_to = TestClient(to_app).post("/v1/chat/completions", headers=_AUTH, json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    assert r_to.status_code == 502
    assert r_to.json()["error"]["code"] == "upstream_timeout"
    assert _ENG_KEY not in r_to.text


# ---------------------------------------------------------------------------
# Router Mount Interface (DashboardDeps stub) & Non-Loopback Auth Matrix
# ---------------------------------------------------------------------------


def test_dashboard_router_mount_stub_and_non_loopback_auth():
    recorded_events: list[dict[str, Any]] = []

    class _StubStore:
        def __init__(self):
            self.started = False
            self.stopped = False

        def latest_hardware(self) -> dict[str, Any]:
            return {}

        def hardware_history(self, limit: int) -> list[dict[str, Any]]:
            return []

        def sync_info(self) -> dict[str, Any]:
            return {"mode": "auto"}

        def set_sync_mode(self, mode: str) -> dict[str, Any]:
            return {"mode": mode}

        def record_turn(self, event: dict[str, Any], *, run_id: str | None = None) -> None:
            recorded_events.append({"kind": "turn", "run_id": run_id, "event": event})

        def publish_event(self, event: dict[str, Any]) -> None:
            recorded_events.append({"kind": "evt", "event": event})

        def last_turn(self) -> dict[str, Any] | None:
            return None

        def get_active_run_id(self) -> str | None:
            return "run-stub-1"

        def start_sampler(self) -> None:
            self.started = True

        def stop_sampler(self) -> None:
            self.stopped = True

    captured_deps: dict[str, Any] = {}

    def _stub_factory(deps: Any) -> APIRouter:
        captured_deps["deps"] = deps
        router = APIRouter()

        @router.get("/api/kpis")
        async def kpis(req: Request):
            deps.require_read_auth(req)
            return {"config_hash": deps.get_config_hash(), "backend": deps.get_backend_info()}

        @router.post("/api/sync_rate")
        async def sync_rate(req: Request, _auth: None = Depends(deps.require_auth)):
            return {"ok": True}

        @router.websocket("/ws/telemetry")
        async def ws_tel(ws: WebSocket):
            ok, code, reason = await deps.authorize_ws_handshake(ws)
            if not ok:
                await ws.close(code=code, reason=reason)
                return
            await ws.accept()
            await ws.send_json({"ok": True})
            await ws.close()

        return router

    store = _StubStore()
    up = _build_counting_llamacpp_app(n_ctx=32768)
    sec = GatewaySecurityConfig(bind_host="0.0.0.0", port=8787, gateway_token=_GW_TOK, allowed_hosts={"127.0.0.1:8787", "testserver"})
    app = create_gateway_app(
        create_adapter("llamacpp", _LOCAL_URL, mode="managed"),
        sec,
        http_client=_client_for(up),
        dashboard_router_factory=_stub_factory,
        telemetry_store=store,
        config_hash="abcdef0123456789",
    )

    with TestClient(app) as tc:
        # Caller-supplied store lifecycle is owned by caller, not started/stopped by gateway
        assert store.started is False
        assert store.stopped is False
        # Non-loopback bind requires gateway token on EVERY route
        for path in ("/", "/health", "/api/metrics/live", "/api/adapter", "/api/kpis", "/v1/models", "/props"):
            assert tc.get(path).status_code == 401, f"{path} must require token on non-loopback bind"
        assert tc.post("/api/sync_rate").status_code == 401
        assert tc.get("/api/kpis", headers=_AUTH).status_code == 200
        assert tc.post("/api/sync_rate", headers=_AUTH).status_code == 200
        # Secret prompt never leaked into telemetry_store events
        r_chat = tc.post(
            "/v1/chat/completions",
            headers=_AUTH,
            json={"model": "m", "messages": [{"role": "user", "content": "MY_PRIVATE_TEXT_777"}]},
        )
        assert r_chat.status_code == 200
        assert "MY_PRIVATE_TEXT_777" not in str(recorded_events)
        assert any(e["kind"] == "turn" and e["run_id"] == "run-stub-1" for e in recorded_events)
    assert store.stopped is False


def test_polish_items_ps_mismatch_warn_header_ollama_err_code_and_double_cancel():
    # (1) /api/ps single-entry mismatch must NOT borrow another model's context_length
    up_ps = _build_ndjson_ollama_app(
        ps_models=[{"name": "other-model:7b", "context_length": 16384}],
        show_payload={"modelfile": "FROM target:7b", "parameters": "temperature 0.3"},
    )
    app_ps = create_gateway_app(create_adapter("ollama", _LOCAL_URL), GatewaySecurityConfig(gateway_token=_GW_TOK), http_client=_client_for(up_ps))
    tc_ps = TestClient(app_ps)
    r_ol = tc_ps.post("/api/chat", json={"model": "target:7b", "stream": False, "messages": [{"role": "user", "content": "hi"}]})
    assert r_ol.status_code == 200
    assert app_ps.state.turn_log[-1]["context_limit"] is None if "context_limit" in app_ps.state.turn_log[-1] else True
    assert tc_ps.get("/health").json()["context_limit"] is None

    # (2) guard.action == "warn" emits X-LeanLLM-Context-Warning header & turn_log warning
    up_warn = _build_counting_llamacpp_app(n_ctx=100)
    app_warn = create_gateway_app(create_adapter("llamacpp", _LOCAL_URL, mode="managed"), GatewaySecurityConfig(gateway_token=_GW_TOK), http_client=_client_for(up_warn))
    tc_warn = TestClient(app_warn)
    warn_text = " ".join(f"w{i}" for i in range(85))
    r_warn = tc_warn.post("/v1/chat/completions", headers=_AUTH, json={"model": "m", "messages": [{"role": "user", "content": warn_text}]})
    assert r_warn.status_code == 200
    assert "x-leanllm-context-warning" in {k.lower() for k in r_warn.headers}
    assert app_warn.state.turn_log[-1]["context_warning"] is not None

    # (3) Ollama native unreachable / timeout turn logs populate error_code
    async def _raise_conn(_req: httpx.Request):
        raise httpx.ConnectError("down")

    async def _raise_to(_req: httpx.Request):
        raise httpx.ReadTimeout("slow")

    for handler, want_code in [(_raise_conn, "upstream_unreachable"), (_raise_to, "upstream_timeout")]:
        app_err = create_gateway_app(
            create_adapter("ollama", _LOCAL_URL),
            GatewaySecurityConfig(gateway_token=_GW_TOK),
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=_LOCAL_URL),
        )
        tc_err = TestClient(app_err)
        re_ns = tc_err.post("/api/chat", json={"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]})
        assert re_ns.status_code == 502
        assert app_err.state.turn_log[-1]["error_code"] == want_code
        re_st = tc_err.post("/api/generate", json={"model": "m", "prompt": "hi"})
        assert re_st.status_code == 502
        assert app_err.state.turn_log[-1]["error_code"] == want_code

    # (5) Stream finally shields upstream.aclose() against a second CancelledError
    class _CancelOnCloseStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'
            raise asyncio.CancelledError()

        async def aclose(self):
            raise asyncio.CancelledError("second cancel during close")

    async def _cancel_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_CancelOnCloseStream())

    app_cc = create_gateway_app(
        create_adapter("openai", _LOCAL_URL),
        GatewaySecurityConfig(gateway_token=_GW_TOK),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_cancel_handler), base_url=_LOCAL_URL),
    )

    async def _run_cc():
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "headers": [
                (b"host", b"127.0.0.1:8787"),
                (b"authorization", f"Bearer {_GW_TOK}".encode()),
                (b"content-type", b"application/json"),
            ],
            "client": ("127.0.0.1", 54321),
            "server": ("127.0.0.1", 8787),
            "scheme": "http",
        }
        payload = json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode()
        sent = False

        async def _recv():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": payload, "more_body": False}
            return {"type": "http.disconnect"}

        async def _send(_msg):
            pass

        try:
            await app_cc(scope, _recv, _send)
        except BaseException:
            pass

    asyncio.run(_run_cc())
    assert len(app_cc.state.turn_log) == 1
    assert app_cc.state.turn_log[0]["turn_status"] == "cancelled"


# ---------------------------------------------------------------------------
# v0.1.2 KPI fixes: busy_ms/itl_p95_ms/tpot_ms, energy_between, Ollama cached_tokens
# ---------------------------------------------------------------------------


def test_v012_kpi1_kpi2_gateway_busy_itl_tpot_and_energy_v1_and_ollama():
    energy_calls: list[tuple[float, float]] = []

    class _EnergyStore:
        def latest_hardware(self) -> dict[str, Any]:
            return {}

        def hardware_history(self, limit: int) -> list[dict[str, Any]]:
            return []

        def sync_info(self) -> dict[str, Any]:
            return {"mode": "auto"}

        def set_sync_mode(self, mode: str) -> dict[str, Any]:
            return {"mode": mode}

        def record_turn(self, event: dict[str, Any], *, run_id: str | None = None) -> None:
            pass

        def publish_event(self, event: dict[str, Any]) -> None:
            pass

        def last_turn(self) -> dict[str, Any] | None:
            return None

        def get_active_run_id(self) -> str | None:
            return None

        def start_sampler(self) -> None:
            pass

        def stop_sampler(self) -> None:
            pass

        def energy_between(self, t_start_mono: float, t_end_mono: float) -> dict[str, float | None]:
            energy_calls.append((t_start_mono, t_end_mono))
            return {"gpu_energy_j": 12.34, "cpu_energy_j": 5.67}

    # OpenAI /v1/chat/completions stream & non-stream (MockTransport yields chunks with real spacing)
    class _SpacedSSEStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"index":0,"delta":{"content":"a"}}]}\n\n'
            await asyncio.sleep(0.03)
            yield b'data: {"choices":[{"index":0,"delta":{"content":"b"}}]}\n\n'
            await asyncio.sleep(0.03)
            yield b'data: {"choices":[{"index":0,"delta":{"content":"c"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":3}}\n\n'
            yield b"data: [DONE]\n\n"

    async def _v1_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if body.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_SpacedSSEStream())
        return httpx.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4},
            },
        )

    v1_client = httpx.AsyncClient(transport=httpx.MockTransport(_v1_handler), base_url=_LOCAL_URL)
    app_v1 = create_gateway_app(
        create_adapter("openai", _LOCAL_URL),
        GatewaySecurityConfig(gateway_token=_GW_TOK),
        http_client=v1_client,
        telemetry_store=_EnergyStore(),
    )
    tc_v1 = TestClient(app_v1)

    r_ns = tc_v1.post("/v1/chat/completions", headers=_AUTH, json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    assert r_ns.status_code == 200
    t_ns = app_v1.state.turn_log[-1]
    assert t_ns["busy_ms"] == t_ns["total_ms"] and t_ns["busy_ms"] > 0
    assert t_ns["tpot_ms"] is None
    assert t_ns["itl_p95_ms"] is None
    assert t_ns["gpu_energy_j"] == 12.34
    assert t_ns["cpu_energy_j"] == 5.67

    r_st = tc_v1.post("/v1/chat/completions", headers=_AUTH, json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
    assert r_st.status_code == 200
    t_st = app_v1.state.turn_log[-1]
    assert t_st["busy_ms"] == t_st["total_ms"] and t_st["busy_ms"] > 0
    assert t_st["itl_p95_ms"] is not None and t_st["itl_p95_ms"] >= 15.0
    assert t_st["tpot_ms"] is not None and t_st["tpot_ms"] > 0
    assert t_st["gpu_energy_j"] == 12.34
    assert t_st["cpu_energy_j"] == 5.67
    assert len(energy_calls) == 2 and all(end >= start for start, end in energy_calls)

    # Ollama native /api/chat & /api/generate (stream & non-stream) + stub store without energy_between
    up_ol = _build_ndjson_ollama_app()
    app_ol = create_gateway_app(
        create_adapter("ollama", _LOCAL_URL),
        GatewaySecurityConfig(gateway_token=_GW_TOK),
        http_client=_client_for(up_ol),
        telemetry_store=_EnergyStore(),
    )
    tc_ol = TestClient(app_ol)

    assert tc_ol.post("/api/chat", json={"model": "qwen4:35b", "stream": False, "messages": [{"role": "user", "content": "hi"}]}).status_code == 200
    to_ns = app_ol.state.turn_log[-1]
    assert to_ns["busy_ms"] == to_ns["total_ms"] and to_ns["busy_ms"] > 0
    assert to_ns["tpot_ms"] is None
    assert to_ns["gpu_energy_j"] == 12.34
    assert to_ns["cpu_energy_j"] == 5.67
    assert to_ns["completion_tokens"] == 8

    assert tc_ol.post("/api/chat", json={"model": "qwen4:35b", "messages": [{"role": "user", "content": "hi"}]}).status_code == 200
    to_st = app_ol.state.turn_log[-1]
    assert to_st["busy_ms"] == to_st["total_ms"] and to_st["busy_ms"] > 0
    assert to_st["itl_p95_ms"] is not None
    assert to_st["tpot_ms"] is not None and to_st["tpot_ms"] > 0
    assert to_st["gpu_energy_j"] == 12.34
    assert to_st["cpu_energy_j"] == 5.67
    assert to_st["completion_tokens"] == 20

    assert tc_ol.post("/api/generate", json={"model": "qwen4:35b", "prompt": "hi"}).status_code == 200
    tg_st = app_ol.state.turn_log[-1]
    assert tg_st["busy_ms"] == tg_st["total_ms"] and tg_st["busy_ms"] > 0
    assert tg_st["gpu_energy_j"] == 12.34

    # Stub store without energy_between degrades gracefully to None
    app_no_e = create_gateway_app(
        create_adapter("openai", _LOCAL_URL),
        GatewaySecurityConfig(gateway_token=_GW_TOK),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_v1_handler), base_url=_LOCAL_URL),
    )
    assert TestClient(app_no_e).post("/v1/chat/completions", headers=_AUTH, json={"model": "m", "messages": [{"role": "user", "content": "hi"}]}).status_code == 200
    assert app_no_e.state.turn_log[-1]["gpu_energy_j"] is None
    assert app_no_e.state.turn_log[-1]["cpu_energy_j"] is None


def test_v012_kpi3_ollama_v1_cached_tokens():
    ad = create_adapter("ollama", _LOCAL_URL)
    m_hit = ad.extract_metrics(
        {"usage": {"prompt_tokens": 120, "completion_tokens": 16, "prompt_tokens_details": {"cached_tokens": 96}}},
        ttft_ms=50.0,
        itl_ms=10.0,
        total_ms=200.0,
        route="/v1/chat/completions",
    )
    assert m_hit["cached_prompt_tokens"]["available"] is True
    assert m_hit["cached_prompt_tokens"]["value"] == 96
    assert m_hit["prefill_tps"]["available"] is False
    assert m_hit["decode_tps"]["available"] is False

    m_miss = ad.extract_metrics(
        {"usage": {"prompt_tokens": 120, "completion_tokens": 16}},
        ttft_ms=50.0,
        itl_ms=10.0,
        total_ms=200.0,
        route="/v1/chat/completions",
    )
    assert m_miss["cached_prompt_tokens"]["available"] is False
    assert m_miss["cached_prompt_tokens"]["display"] == "N/A"
    assert m_miss["cached_prompt_tokens"]["reason"]


def test_v012_cache1_prompt_n_populated_for_prefix_hit_pct():
    from server.metrics_core import summarize_run_turns

    # Ollama /v1/* non-stream & stream with usage.prompt_tokens=1374, cached_tokens=1338 -> prompt_n=36 (97.4%)
    class _OllamaCacheSSE(httpx.AsyncByteStream):
        def __init__(self, usage_obj: dict[str, Any]):
            self._usage = usage_obj

        async def __aiter__(self):
            yield f'data: {json.dumps({"choices":[{"index":0,"delta":{"content":"hi"}}]})}\n\n'.encode()
            yield f'data: {json.dumps({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":self._usage})}\n\n'.encode()
            yield b"data: [DONE]\n\n"

    async def _ol_v1_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path in ("/api/ps", "/api/tags"):
            return httpx.Response(200, json={"models": []})
        body = json.loads(req.content)
        usage = {"prompt_tokens": 1374, "completion_tokens": 16, "prompt_tokens_details": {"cached_tokens": 1338}}
        if body.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_OllamaCacheSSE(usage))
        return httpx.Response(
            200,
            json={
                "id": "o1",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                "usage": usage,
            },
        )

    app_v1 = create_gateway_app(
        create_adapter("ollama", _LOCAL_URL),
        GatewaySecurityConfig(gateway_token=_GW_TOK),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_ol_v1_handler), base_url=_LOCAL_URL),
    )
    tc_v1 = TestClient(app_v1)
    assert tc_v1.post("/v1/chat/completions", headers=_AUTH, json={"model": "qwen2.5:1.5b", "messages": [{"role": "user", "content": "hi"}]}).status_code == 200
    assert tc_v1.post("/v1/chat/completions", headers=_AUTH, json={"model": "qwen2.5:1.5b", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).status_code == 200
    for rec in app_v1.state.turn_log:
        assert rec["cache_n"] == 1338
        assert rec["prompt_n"] == 36
    summ = summarize_run_turns(app_v1.state.turn_log)
    assert summ["prefix_cache_hit_pct"] == 97.4

    # Ollama native /api/chat (non-stream & stream) with prompt_eval_count=1374, prompt_eval_cached_count=1338 -> prompt_n=36
    async def _ol_nat_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if req.url.path == "/api/show":
            return httpx.Response(404, json={"error": "not found"})
        body = json.loads(req.content)
        stats = {
            "model": "qwen2.5:1.5b",
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 1374,
            "prompt_eval_duration": 50_000_000,
            "eval_count": 16,
            "eval_duration": 100_000_000,
            "prompt_eval_cached_count": 1338,
        }
        if body.get("stream") is False:
            return httpx.Response(200, json={**stats, "message": {"role": "assistant", "content": "hi"}})
        nd = (json.dumps({**stats, "message": {"role": "assistant", "content": "hi"}}) + "\n").encode()
        return httpx.Response(200, headers={"content-type": "application/x-ndjson"}, content=nd)

    app_nat = create_gateway_app(
        create_adapter("ollama", _LOCAL_URL),
        GatewaySecurityConfig(gateway_token=_GW_TOK),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_ol_nat_handler), base_url=_LOCAL_URL),
    )
    tc_nat = TestClient(app_nat)
    assert tc_nat.post("/api/chat", json={"model": "qwen2.5:1.5b", "stream": False, "messages": [{"role": "user", "content": "hi"}]}).status_code == 200
    assert tc_nat.post("/api/chat", json={"model": "qwen2.5:1.5b", "messages": [{"role": "user", "content": "hi"}]}).status_code == 200
    for rec in app_nat.state.turn_log:
        assert rec["cache_n"] == 1338
        assert rec["prompt_n"] == 36

    # llama.cpp timings.prompt_n is preserved directly (never overwritten by subtraction)
    async def _lc_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/props":
            return httpx.Response(404, json={})
        return httpx.Response(
            200,
            json={
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1144, "completion_tokens": 8},
                "timings": {"prompt_n": 120, "cache_n": 1024, "predicted_n": 8, "prompt_per_second": 200.0, "predicted_per_second": 20.0},
            },
        )

    app_lc = create_gateway_app(
        create_adapter("llamacpp", _LOCAL_URL, mode="managed"),
        GatewaySecurityConfig(gateway_token=_GW_TOK),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_lc_handler), base_url=_LOCAL_URL),
    )
    assert TestClient(app_lc).post("/v1/chat/completions", headers=_AUTH, json={"model": "m", "messages": [{"role": "user", "content": "hi"}]}).status_code == 200
    assert app_lc.state.turn_log[-1]["prompt_n"] == 120
    assert app_lc.state.turn_log[-1]["cache_n"] == 1024


def test_v012_cache1b_ollama_total_prompt_n_not_double_counted():
    from server.metrics_core import summarize_run_turns

    # Ollama 0.40.2 /v1/chat/completions sends timings.prompt_n == total prompt_tokens (1334), not uncached delta (36)
    async def _ol0402_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path in ("/api/ps", "/api/tags"):
            return httpx.Response(200, json={"models": []})
        return httpx.Response(
            200,
            json={
                "id": "ol-1",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1334, "completion_tokens": 8, "prompt_tokens_details": {"cached_tokens": 1298}},
                "timings": {"prompt_n": 1334, "predicted_n": 8},
            },
        )

    app_ol = create_gateway_app(
        create_adapter("ollama", _LOCAL_URL),
        GatewaySecurityConfig(gateway_token=_GW_TOK),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_ol0402_handler), base_url=_LOCAL_URL),
    )
    assert TestClient(app_ol).post("/v1/chat/completions", headers=_AUTH, json={"model": "qwen2.5:1.5b", "messages": [{"role": "user", "content": "hi"}]}).status_code == 200
    rec = app_ol.state.turn_log[-1]
    assert rec["cache_n"] == 1298
    assert rec["prompt_n"] == 36
    assert summarize_run_turns([rec])["prefix_cache_hit_pct"] == 97.3

    # llama.cpp sends uncached timings.prompt_n=36 alongside prompt_tokens=1334, cache_n=1298 -> keep 36
    async def _lc_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/props":
            return httpx.Response(404, json={})
        return httpx.Response(
            200,
            json={
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1334, "completion_tokens": 8},
                "timings": {"prompt_n": 36, "cache_n": 1298, "predicted_n": 8},
            },
        )

    app_lc = create_gateway_app(
        create_adapter("llamacpp", _LOCAL_URL, mode="managed"),
        GatewaySecurityConfig(gateway_token=_GW_TOK),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_lc_handler), base_url=_LOCAL_URL),
    )
    assert TestClient(app_lc).post("/v1/chat/completions", headers=_AUTH, json={"model": "m", "messages": [{"role": "user", "content": "hi"}]}).status_code == 200
    assert app_lc.state.turn_log[-1]["prompt_n"] == 36
    assert app_lc.state.turn_log[-1]["cache_n"] == 1298




