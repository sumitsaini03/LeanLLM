"""Fake llama.cpp, Ollama, and OpenAI-compatible servers for contract & latency tests.

All three fake servers run in-process via FastAPI (usable with httpx.ASGITransport or uvicorn)
and faithfully reproduce streaming SSE, non-streaming, tool calls, error responses, and
backend-specific telemetry payloads.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse


def build_fake_llamacpp_app(
    *,
    api_key: str | None = None,
    n_ctx: int = 32768,
    cache_n: int = 1024,
    simulate_delay_s: float = 0.0,
) -> FastAPI:
    app = FastAPI(title="FakeLlamaCpp")
    app.state.seen_auth_headers = []
    app.state.seen_requests = []

    def _check_auth(req: Request) -> None:
        auth = req.headers.get("authorization")
        app.state.seen_auth_headers.append(auth)
        if api_key:
            if auth != f"Bearer {api_key}":
                raise HTTPException(status_code=401, detail="Invalid engine API key")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/props")
    async def props() -> dict[str, Any]:
        return {
            "default_generation_settings": {"n_ctx": n_ctx},
            "total_slots": 1,
            "model_alias": "fake-qwen4-35b",
        }

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        text = (
            "llamacpp:requests_processing 0\n"
            "llamacpp:requests_deferred 0\n"
            "llamacpp:kv_cache_usage_ratio 0.25\n"
        )
        return PlainTextResponse(text)

    @app.get("/v1/models")
    async def models(req: Request) -> dict[str, Any]:
        _check_auth(req)
        return {"object": "list", "data": [{"id": "fake-qwen4-35b", "object": "model"}]}

    @app.post("/v1/chat/completions")
    async def chat_completions(req: Request):
        _check_auth(req)
        body = await req.json()
        app.state.seen_requests.append(body)
        if simulate_delay_s > 0:
            await asyncio.sleep(simulate_delay_s)

        mode = body.get("x_fake_mode", "ok")
        if mode == "error":
            return JSONResponse({"error": {"message": "simulated upstream 500"}}, status_code=500)

        stream = bool(body.get("stream", False))
        finish_reason = "length" if mode == "truncate" else "stop"

        if mode == "tool_call":
            tool_calls = [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search_logs", "arguments": '{"query": "oom"}'},
                }
            ]
            finish_reason = "tool_calls"
            content = None
        elif mode == "invalid_tool_json":
            tool_calls = [
                {
                    "id": "call_bad",
                    "type": "function",
                    "function": {"name": "search_logs", "arguments": '{"query": '},
                }
            ]
            finish_reason = "tool_calls"
            content = None
        else:
            tool_calls = None
            content = "Fake llama.cpp reply"

        timings = {
            "prompt_n": 120,
            "predicted_n": 16,
            "cache_n": cache_n,
            "prompt_per_second": 420.5,
            "predicted_per_second": 18.2,
        }
        usage = {"prompt_tokens": 120, "completion_tokens": 16, "total_tokens": 136}

        if not stream:
            msg: dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls is not None:
                msg["tool_calls"] = tool_calls
            return {
                "id": "chatcmpl-fake-llama",
                "object": "chat.completion",
                "model": body.get("model", "fake-qwen4-35b"),
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": usage,
                "timings": timings,
            }

        async def _sse():
            if mode == "cancel":
                yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': 'part1'}}]})}\n\n"
                await asyncio.sleep(0.05)
                yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': 'part2'}, 'finish_reason': 'stop'}], 'usage': usage, 'timings': timings})}\n\n"
                yield "data: [DONE]\n\n"
                return

            if tool_calls is not None:
                chunk1 = {"choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": tool_calls}}]}
            else:
                chunk1 = {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Fake "}}]}
            yield f"data: {json.dumps(chunk1)}\n\n"
            chunk2 = {
                "choices": [
                    {
                        "index": 0,
                        "delta": {} if tool_calls is not None else {"content": "llama.cpp reply"},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": usage,
                "timings": timings,
            }
            yield f"data: {json.dumps(chunk2)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_sse(), media_type="text/event-stream")

    return app


def build_fake_ollama_app(*, num_ctx: int = 4096) -> FastAPI:
    app = FastAPI(title="FakeOllama")
    app.state.seen_auth_headers = []
    app.state.seen_requests = []

    @app.get("/api/tags")
    async def api_tags(req: Request) -> dict[str, Any]:
        app.state.seen_auth_headers.append(req.headers.get("authorization"))
        return {"models": [{"name": "qwen4:35b", "size": 20_000_000_000}]}

    @app.post("/api/show")
    async def api_show(req: Request) -> dict[str, Any]:
        app.state.seen_auth_headers.append(req.headers.get("authorization"))
        return {
            "modelfile": "FROM qwen4:35b",
            "parameters": f"num_ctx {num_ctx}\ntemperature 0.35",
            "num_ctx": num_ctx,
        }

    @app.post("/api/chat")
    async def api_chat(req: Request) -> dict[str, Any]:
        app.state.seen_auth_headers.append(req.headers.get("authorization"))
        body = await req.json()
        app.state.seen_requests.append(body)
        return {
            "model": body.get("model", "qwen4:35b"),
            "message": {"role": "assistant", "content": "Fake ollama native chat"},
            "done": True,
            "prompt_eval_count": 100,
            "prompt_eval_duration": 500_000_000,
            "eval_count": 20,
            "eval_duration": 1_000_000_000,
            "prompt_eval_cached_count": 64,
        }

    @app.post("/api/generate")
    async def api_generate(req: Request) -> dict[str, Any]:
        app.state.seen_auth_headers.append(req.headers.get("authorization"))
        body = await req.json()
        app.state.seen_requests.append(body)
        return {
            "model": body.get("model", "qwen4:35b"),
            "response": "Fake ollama native generate",
            "done": True,
            "prompt_eval_count": 50,
            "prompt_eval_duration": 250_000_000,
            "eval_count": 10,
            "eval_duration": 500_000_000,
        }

    @app.get("/v1/models")
    async def v1_models(req: Request) -> dict[str, Any]:
        app.state.seen_auth_headers.append(req.headers.get("authorization"))
        return {"object": "list", "data": [{"id": "qwen4:35b", "object": "model"}]}

    @app.post("/v1/chat/completions")
    async def v1_chat(req: Request):
        app.state.seen_auth_headers.append(req.headers.get("authorization"))
        body = await req.json()
        app.state.seen_requests.append(body)
        mode = body.get("x_fake_mode", "ok")
        if mode == "error":
            return JSONResponse({"error": {"message": "ollama error"}}, status_code=502)

        usage = {"prompt_tokens": 90, "completion_tokens": 12, "total_tokens": 102}
        if not body.get("stream", False):
            msg: dict[str, Any] = {"role": "assistant", "content": "Fake ollama v1 reply"}
            finish = "stop"
            if mode == "tool_call":
                msg = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_o1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Delhi"}'}}
                    ],
                }
                finish = "tool_calls"
            return {
                "id": "chatcmpl-fake-ollama",
                "object": "chat.completion",
                "model": body.get("model", "qwen4:35b"),
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": usage,
            }

        async def _sse():
            yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': 'Fake ollama '}}]})}\n\n"
            yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': 'stream'}, 'finish_reason': 'stop'}], 'usage': usage})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_sse(), media_type="text/event-stream")

    return app


def build_fake_openai_app(*, include_usage: bool = True, include_cached: bool = False) -> FastAPI:
    app = FastAPI(title="FakeOpenAI")
    app.state.seen_requests = []

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": "gpt-compat-1", "object": "model"}]}

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        app.state.seen_requests.append(body)
        mode = body.get("x_fake_mode", "ok")
        if mode == "error":
            return JSONResponse({"error": {"message": "openai upstream error"}}, status_code=503)

        usage: dict[str, Any] | None = None
        if include_usage:
            usage = {"prompt_tokens": 80, "completion_tokens": 10, "total_tokens": 90}
            if include_cached:
                usage["prompt_tokens_details"] = {"cached_tokens": 40}

        if not body.get("stream", False):
            msg: dict[str, Any] = {"role": "assistant", "content": "Fake openai reply"}
            finish = "stop"
            if mode == "tool_call":
                msg = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_oa1", "type": "function", "function": {"name": "lookup", "arguments": '{"k":"v"}'}}
                    ],
                }
                finish = "tool_calls"
            out: dict[str, Any] = {
                "id": "chatcmpl-fake-openai",
                "object": "chat.completion",
                "model": body.get("model", "gpt-compat-1"),
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            }
            if usage is not None:
                out["usage"] = usage
            return out

        async def _sse():
            yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': 'Fake openai '}}]})}\n\n"
            final: dict[str, Any] = {"choices": [{"index": 0, "delta": {"content": "stream"}, "finish_reason": "stop"}]}
            if usage is not None:
                final["usage"] = usage
            yield f"data: {json.dumps(final)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_sse(), media_type="text/event-stream")

    return app
