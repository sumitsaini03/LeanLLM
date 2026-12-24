"""Unified LeanLLM v0.1.0 Gateway FastAPI factory.

Routes:
  - GET  /                      (dashboard HTML — always shows live engine, never stale/mixed data)
  - GET  /styles.css, /app.js, /assets/fonts/{filename}
  - GET  /health
  - GET  /api/adapter           (live backend capabilities & Ollama 4K context check)
  - GET  /api/metrics/live      (truthful live-engine metrics with explicit N/A reasons)
  - GET  /v1/models             (requires gateway token)
  - POST /v1/chat/completions   (requires gateway token; streaming, non-streaming, tool calls)
  - POST /api/chat              (Ollama backend only; loopback-only; adds NO credentials)
  - POST /api/generate          (Ollama backend only; loopback-only; adds NO credentials)
  - GET  /api/tags              (Ollama backend only; loopback-only; adds NO credentials)

Enforces:
  - Host and Origin validation on every request (403 on mismatch)
  - Gateway token verification on /v1/* (401 without valid caller token; never forwards engine key without it)
  - Zero mutation of client prompts, tools, or sampling unless explicitly configured
  - Truthful metrics with N/A reasons per backend adapter
  - Non-streaming optional single retry on transient 5xx or invalid tool-call JSON
"""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from server.adapters import (
    BackendAdapter,
    check_ollama_context_length,
    evaluate_context_guard,
    inspect_chat_response_reliability,
)
from server.security import GatewaySecurityConfig, redact_turn_for_log

REPO_ROOT = Path(__file__).resolve().parent.parent
BENTO_INDEX = REPO_ROOT / "index.html"
BENTO_STYLES = REPO_ROOT / "styles.css"
BENTO_APP = REPO_ROOT / "app.js"
BENTO_FONTS_DIR = (REPO_ROOT / "assets" / "fonts").resolve()


def create_gateway_app(
    adapter: BackendAdapter,
    security: GatewaySecurityConfig,
    *,
    http_client: httpx.AsyncClient | None = None,
    allow_nonstream_retry: bool = False,
    context_limit_override: int | None = None,
    allow_compaction: bool = False,
) -> FastAPI:
    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(base_url=adapter.base_url, timeout=120.0)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if owns_client:
                await client.aclose()

    app = FastAPI(title="LeanLLM Gateway v0.1.0", lifespan=_lifespan)
    app.state.adapter = adapter
    app.state.security = security
    app.state.turn_log = []
    app.state.compaction_log = []
    app.state.last_reliability = None
    app.state.http_client = client

    @app.middleware("http")
    async def _host_and_origin_guard(request: Request, call_next):
        if not security.check_host(request.headers.get("host")):
            return JSONResponse({"error": "Invalid Host header"}, status_code=403)
        if not security.check_origin(request.headers.get("origin")):
            return JSONResponse({"error": "Disallowed Origin header"}, status_code=403)
        resp = await call_next(request)
        origin = request.headers.get("origin")
        if origin and security.check_origin(origin):
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Vary"] = "Origin"
        return resp

    def _require_v1_auth(request: Request) -> None:
        if not security.verify_v1_caller(
            request.headers.get("authorization"),
            request.headers.get("x-api-key"),
        ):
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid LeanLLM gateway token.",
            )

    def _require_ollama_loopback(request: Request) -> None:
        if not adapter.capabilities.ollama_native_passthrough:
            raise HTTPException(
                status_code=404,
                detail="Ollama native /api/* routes are only enabled when attached to an Ollama backend.",
            )
        client_host = request.client.host if request.client else None
        if not security.is_loopback_client(client_host):
            raise HTTPException(
                status_code=403,
                detail="Ollama /api/* pass-through is restricted to loopback clients.",
            )

    # ------------------------------------------------------------------
    # Dashboard & static assets (never exposes stale/mixed engine data)
    # ------------------------------------------------------------------

    @app.get("/")
    async def dashboard_index():
        if BENTO_INDEX.is_file():
            return FileResponse(BENTO_INDEX, media_type="text/html")
        return JSONResponse({"service": "LeanLLM Gateway v0.1.0", "backend": adapter.descriptor()})

    @app.get("/styles.css")
    async def dashboard_styles():
        if BENTO_STYLES.is_file():
            return FileResponse(BENTO_STYLES, media_type="text/css")
        raise HTTPException(status_code=404, detail="styles.css not found")

    @app.get("/app.js")
    async def dashboard_app_js():
        if BENTO_APP.is_file():
            return FileResponse(BENTO_APP, media_type="application/javascript")
        raise HTTPException(status_code=404, detail="app.js not found")

    @app.get("/assets/fonts/{filename:path}")
    async def dashboard_font(filename: str):
        candidate = (BENTO_FONTS_DIR / filename).resolve()
        try:
            candidate.relative_to(BENTO_FONTS_DIR)
        except ValueError:
            raise HTTPException(status_code=403, detail="Forbidden font path")
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail="Font not found")
        return FileResponse(candidate)

    # ------------------------------------------------------------------
    # Health, live adapter info, and truthful live-engine metrics
    # ------------------------------------------------------------------

    @app.get("/health")
    async def health() -> dict[str, Any]:
        try:
            r = await client.get(adapter.health_path(), headers=adapter.upstream_headers())
            ok = r.status_code == 200
            upstream_status = r.status_code
        except Exception as exc:
            return {
                "ok": False,
                "backend": adapter.descriptor(),
                "error": str(exc),
            }
        return {
            "ok": ok,
            "upstream_status": upstream_status,
            "backend": adapter.descriptor(),
        }

    @app.get("/api/adapter")
    async def adapter_info() -> dict[str, Any]:
        info = adapter.descriptor()
        if adapter.backend_type == "ollama":
            try:
                r = await client.post("/api/show", json={"name": "default"})
                if r.status_code == 200:
                    info["ollama_context_check"] = check_ollama_context_length(r.json()).to_dict()
            except Exception:
                pass
        return info

    @app.get("/api/metrics/live")
    async def live_metrics() -> dict[str, Any]:
        """Always scoped to the live active adapter & session; never returns stale/mixed data."""
        last_turn = app.state.turn_log[-1] if app.state.turn_log else None
        return {
            "live": True,
            "stale": False,
            "estimates_hidden_by_default": True,
            "backend": adapter.descriptor(),
            "turns_recorded": len(app.state.turn_log),
            "compactions_recorded": len(app.state.compaction_log),
            "last_turn_metrics": last_turn.get("metrics") if last_turn else None,
            "last_reliability": app.state.last_reliability,
        }

    # ------------------------------------------------------------------
    # Authenticated /v1/* routes
    # ------------------------------------------------------------------

    @app.get("/v1/models")
    async def v1_models(request: Request):
        _require_v1_auth(request)
        r = await client.get(adapter.models_path(), headers=adapter.upstream_headers())
        return Response(
            content=r.content,
            status_code=r.status_code,
            media_type=r.headers.get("content-type", "application/json"),
        )

    @app.post("/v1/chat/completions")
    async def v1_chat_completions(request: Request):
        _require_v1_auth(request)
        raw_body = await request.body()
        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc.msg}") from exc

        # Context guard when context_limit_override is configured and prompt token estimate is provided
        compaction_applied = False
        forward_body = raw_body
        if context_limit_override is not None and isinstance(payload.get("x_prompt_tokens"), int):
            guard = evaluate_context_guard(
                payload["x_prompt_tokens"],
                context_limit_override,
                allow_compaction=allow_compaction,
            )
            if not guard.ok:
                return JSONResponse(
                    {"error": {"code": "context_limit_exceeded", "message": guard.error, "guard": guard.to_dict()}},
                    status_code=400,
                )
            if guard.action == "compact":
                # Opt-in logged compaction: keep system prompt + last 4 turns
                msgs = list(payload.get("messages") or [])
                if len(msgs) > 5:
                    sys_msgs = [m for m in msgs[:1] if m.get("role") == "system"]
                    tail = msgs[-4:]
                    summary_msg = {
                        "role": "system",
                        "content": f"[LeanLLM opt-in compaction: dropped {len(msgs) - len(sys_msgs) - len(tail)} middle messages to fit {context_limit_override} tokens]",
                    }
                    compacted_payload = dict(payload)
                    compacted_payload["messages"] = sys_msgs + [summary_msg] + tail
                    forward_body = json.dumps(compacted_payload).encode("utf-8")
                compaction_applied = True
                app.state.compaction_log.append(
                    {
                        "ts": time.time(),
                        "prompt_tokens": payload["x_prompt_tokens"],
                        "context_limit": context_limit_override,
                        "reason": guard.warning,
                    }
                )

        # NEVER mutate client prompts, tools, or sampling unless opt-in compaction fired
        headers = {"Content-Type": "application/json", **adapter.upstream_headers()}
        stream = bool(payload.get("stream", False))
        t0 = time.perf_counter()

        if not stream:
            attempts = 2 if allow_nonstream_retry else 1
            resp = None
            data: dict[str, Any] | None = None
            reliability: dict[str, Any] | None = None
            for attempt in range(attempts):
                resp = await client.post(adapter.chat_completions_path(), content=forward_body, headers=headers)
                if resp.status_code >= 500 and attempt + 1 < attempts:
                    continue
                if resp.status_code == 200:
                    try:
                        data = resp.json()
                        reliability = inspect_chat_response_reliability(data)
                        if reliability["invalid_tool_call_json"] and attempt + 1 < attempts:
                            continue
                    except Exception:
                        data = None
                break

            total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            metrics = adapter.extract_metrics(
                data, ttft_ms=total_ms, itl_ms=None, total_ms=total_ms, route="/v1/chat/completions"
            )
            app.state.last_reliability = reliability
            log_entry = redact_turn_for_log(
                {
                    "route": "/v1/chat/completions",
                    "stream": False,
                    "status_code": resp.status_code if resp is not None else 500,
                    "compaction_applied": compaction_applied,
                    "messages": payload.get("messages"),
                    "reply": (data.get("choices", [{}])[0].get("message", {}).get("content") if isinstance(data, dict) else None),
                    "metrics": metrics,
                    "reliability": reliability,
                },
                log_prompt_content=security.log_prompt_content,
            )
            app.state.turn_log.append(log_entry)
            return Response(
                content=resp.content if resp is not None else b"{}",
                status_code=resp.status_code if resp is not None else 500,
                media_type=(resp.headers.get("content-type", "application/json") if resp is not None else "application/json"),
            )

        # Streaming path (never retried)
        async def _stream_proxy():
            first_ts: float | None = None
            prev_ts: float | None = None
            itls: list[float] = []
            last_json: dict[str, Any] | None = None
            async with client.stream(
                "POST", adapter.chat_completions_path(), content=forward_body, headers=headers
            ) as upstream:
                if upstream.status_code != 200:
                    err_bytes = await upstream.aread()
                    yield err_bytes
                    return
                async for chunk in upstream.aiter_bytes():
                    now = time.perf_counter()
                    if first_ts is None:
                        first_ts = now
                    elif prev_ts is not None:
                        itls.append((now - prev_ts) * 1000.0)
                    prev_ts = now
                    for line in chunk.decode("utf-8", errors="ignore").splitlines():
                        if line.startswith("data: ") and line[6:].strip() not in ("", "[DONE]"):
                            try:
                                parsed = json.loads(line[6:])
                                if isinstance(parsed, dict):
                                    last_json = parsed
                            except Exception:
                                pass
                    yield chunk

            total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            ttft_ms = round((first_ts - t0) * 1000.0, 3) if first_ts is not None else total_ms
            itl_ms = round(sum(itls) / len(itls), 3) if itls else None
            metrics = adapter.extract_metrics(
                last_json, ttft_ms=ttft_ms, itl_ms=itl_ms, total_ms=total_ms, route="/v1/chat/completions"
            )
            app.state.turn_log.append(
                redact_turn_for_log(
                    {
                        "route": "/v1/chat/completions",
                        "stream": True,
                        "status_code": 200,
                        "compaction_applied": compaction_applied,
                        "messages": payload.get("messages"),
                        "metrics": metrics,
                    },
                    log_prompt_content=security.log_prompt_content,
                )
            )

        return StreamingResponse(_stream_proxy(), media_type="text/event-stream")

    # ------------------------------------------------------------------
    # Ollama loopback-only pass-through (adds NO credentials)
    # ------------------------------------------------------------------

    @app.get("/api/tags")
    async def ollama_tags(request: Request):
        _require_ollama_loopback(request)
        r = await client.get("/api/tags", headers=adapter.upstream_headers(passthrough_ollama_native=True))
        return Response(content=r.content, status_code=r.status_code, media_type=r.headers.get("content-type", "application/json"))

    @app.post("/api/chat")
    async def ollama_chat(request: Request):
        _require_ollama_loopback(request)
        raw_body = await request.body()
        t0 = time.perf_counter()
        r = await client.post(
            "/api/chat",
            content=raw_body,
            headers={"Content-Type": "application/json", **adapter.upstream_headers(passthrough_ollama_native=True)},
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        data = r.json() if r.status_code == 200 else None
        metrics = adapter.extract_metrics(data, ttft_ms=total_ms, itl_ms=None, total_ms=total_ms, route="/api/chat")
        app.state.turn_log.append(
            redact_turn_for_log(
                {"route": "/api/chat", "status_code": r.status_code, "metrics": metrics},
                log_prompt_content=security.log_prompt_content,
            )
        )
        return Response(content=r.content, status_code=r.status_code, media_type=r.headers.get("content-type", "application/json"))

    @app.post("/api/generate")
    async def ollama_generate(request: Request):
        _require_ollama_loopback(request)
        raw_body = await request.body()
        t0 = time.perf_counter()
        r = await client.post(
            "/api/generate",
            content=raw_body,
            headers={"Content-Type": "application/json", **adapter.upstream_headers(passthrough_ollama_native=True)},
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        data = r.json() if r.status_code == 200 else None
        metrics = adapter.extract_metrics(data, ttft_ms=total_ms, itl_ms=None, total_ms=total_ms, route="/api/generate")
        app.state.turn_log.append(
            redact_turn_for_log(
                {"route": "/api/generate", "status_code": r.status_code, "metrics": metrics},
                log_prompt_content=security.log_prompt_content,
            )
        )
        return Response(content=r.content, status_code=r.status_code, media_type=r.headers.get("content-type", "application/json"))

    return app
