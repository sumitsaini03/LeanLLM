"""Unified LeanLLM v0.1.0 Gateway FastAPI factory.

Single product server for OpenAI /v1/*, Ollama loopback /api/*, /health, /props,
static dashboard assets, and the mounted @dashboard APIRouter.

Enforces:
  - Host and Origin validation on every HTTP request and WebSocket handshake (403 / 4403)
  - Non-loopback bind requires gateway token on every route; loopback protects /v1/* and state-changing POSTs
  - Zero unauthenticated engine-key forwarding or secret leakage on /health, /props, or error paths
  - Open-before-200 streaming proxy preserving exact upstream status codes and Retry-After headers
  - Incremental UTF-8/line-safe SSE and Ollama NDJSON parsers with true content/reasoning/tool-call TTFT & ITL
  - Streaming tool-call assembly, finish_reason/truncation checks, and cancelled/failed turn logging
  - Real context guard (messages + tools + max_tokens reservation), byte-for-byte normal passthrough,
    and opt-in compaction preserving system/pinned messages and atomic tool-call/result pairs
  - 600 s non-stream read timeout and structured 502 JSON on upstream unreachable/timeout
"""

from __future__ import annotations

import asyncio
import codecs
import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx
from fastapi import APIRouter, FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from server.adapters import (
    BackendAdapter,
    build_compacted_messages,
    check_ollama_context_length,
    count_droppable_units,
    estimate_messages_tokens,
    evaluate_context_guard,
    extract_reserved_output_tokens,
    inspect_chat_response_reliability,
)
from server.metrics_core import nearest_rank_percentile
from server.security import GatewaySecurityConfig, redact_turn_for_log, sanitize_error_text

REPO_ROOT = Path(__file__).resolve().parent.parent

_LOGGER = logging.getLogger("leanllm.gateway")
_SAFE_PASSTHROUGH_HEADERS = (
    "content-type",
    "retry-after",
    "x-ratelimit-limit-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-requests",
    "x-ratelimit-reset-tokens",
)

_MEDIA_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".woff2": "font/woff2",
}


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _filter_passthrough_headers(headers: httpx.Headers | dict[str, str], *, default_media_type: str | None = None) -> dict[str, str]:
    out: dict[str, str] = {}
    lower_map = {k.lower(): v for k, v in headers.items()}
    for name in _SAFE_PASSTHROUGH_HEADERS:
        if name in lower_map:
            out[name] = lower_map[name]
    if default_media_type and "content-type" not in out:
        out["content-type"] = default_media_type
    return out


def _delta_has_meaningful_token(delta: dict[str, Any]) -> bool:
    if not isinstance(delta, dict):
        return False
    content = delta.get("content")
    if isinstance(content, str) and content:
        return True
    for rk in ("reasoning_content", "reasoning"):
        rval = delta.get(rk)
        if isinstance(rval, str) and rval:
            return True
    tool_calls = delta.get("tool_calls")
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            if tc.get("id"):
                return True
            fn = tc.get("function")
            if isinstance(fn, dict):
                if isinstance(fn.get("name"), str) and fn["name"]:
                    return True
                if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                    return True
    return False


class _SSEStreamParser:
    """Incremental UTF-8-safe and split-line-safe SSE parser for OpenAI /v1/chat/completions."""

    def __init__(self, t0: float) -> None:
        self._t0 = t0
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf = ""
        self._event_data: list[str] = []
        self.first_token_ts: float | None = None
        self.prev_token_ts: float | None = None
        self.itl_samples_ms: list[float] = []
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.tool_call_map: dict[int, dict[str, Any]] = {}
        self.finish_reason: str | None = None
        self.saw_done = False
        self.last_json: dict[str, Any] | None = None
        self.merged_usage: dict[str, Any] | None = None
        self.merged_timings: dict[str, Any] | None = None
        self.parse_errors = 0

    def feed(self, chunk: bytes, now: float) -> None:
        self._buf += self._decoder.decode(chunk, final=False)
        self._drain_lines(now)

    def finish(self, now: float) -> None:
        self._buf += self._decoder.decode(b"", final=True)
        self._drain_lines(now)
        if self._buf:
            self._process_line(self._buf, now)
            self._buf = ""
        if self._event_data:
            self._dispatch_event(now)

    def _drain_lines(self, now: float) -> None:
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.endswith("\r"):
                line = line[:-1]
            self._process_line(line, now)

    def _process_line(self, line: str, now: float) -> None:
        if line == "":
            if self._event_data:
                self._dispatch_event(now)
            return
        if line.startswith(":"):
            return
        if line.startswith("data:"):
            raw = line[5:]
            if raw.startswith(" "):
                raw = raw[1:]
            self._event_data.append(raw)

    def _record_token_ts(self, now: float) -> None:
        if self.first_token_ts is None:
            self.first_token_ts = now
        elif self.prev_token_ts is not None:
            self.itl_samples_ms.append(round((now - self.prev_token_ts) * 1000.0, 3))
        self.prev_token_ts = now

    def _dispatch_event(self, now: float) -> None:
        payload_str = "\n".join(self._event_data).strip()
        self._event_data.clear()
        if not payload_str:
            return
        if payload_str == "[DONE]":
            self.saw_done = True
            return
        try:
            evt = json.loads(payload_str)
        except json.JSONDecodeError:
            self.parse_errors += 1
            return
        if not isinstance(evt, dict):
            return
        self.last_json = evt
        if isinstance(evt.get("usage"), dict):
            self.merged_usage = evt["usage"]
        if isinstance(evt.get("timings"), dict):
            self.merged_timings = {**(self.merged_timings or {}), **evt["timings"]}

        choices = evt.get("choices") or []
        if not isinstance(choices, list) or not choices:
            return
        ch = choices[0]
        if not isinstance(ch, dict):
            return
        if ch.get("finish_reason") is not None:
            self.finish_reason = str(ch["finish_reason"])
        delta = ch.get("delta") or {}
        if not isinstance(delta, dict):
            return
        if _delta_has_meaningful_token(delta):
            self._record_token_ts(now)
        if isinstance(delta.get("content"), str) and delta["content"]:
            self.content_parts.append(delta["content"])
        for rk in ("reasoning_content", "reasoning"):
            if isinstance(delta.get(rk), str) and delta[rk]:
                self.reasoning_parts.append(delta[rk])
        for tc in delta.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            idx = int(tc.get("index", 0))
            entry = self.tool_call_map.setdefault(
                idx,
                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if tc.get("id"):
                entry["id"] = str(tc["id"])
            if tc.get("type"):
                entry["type"] = str(tc["type"])
            fn = tc.get("function") or {}
            if isinstance(fn, dict):
                if isinstance(fn.get("name"), str) and fn["name"]:
                    cur = entry["function"]["name"]
                    if not cur:
                        entry["function"]["name"] = fn["name"]
                    elif fn["name"] != cur:
                        entry["function"]["name"] = cur + fn["name"]
                if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                    entry["function"]["arguments"] += fn["arguments"]

    def assembled_response(self) -> tuple[dict[str, Any], dict[str, Any]]:
        tool_calls = [self.tool_call_map[k] for k in sorted(self.tool_call_map)]
        incomplete = (self.first_token_ts is not None) and (self.finish_reason is None) and (not self.saw_done)
        assembled = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": self.finish_reason,
                    "message": {
                        "role": "assistant",
                        "content": "".join(self.content_parts),
                        "reasoning_content": "".join(self.reasoning_parts),
                        "tool_calls": tool_calls,
                    },
                }
            ]
        }
        metrics_body: dict[str, Any] = dict(self.last_json or {})
        if self.merged_usage is not None:
            metrics_body["usage"] = self.merged_usage
        if self.merged_timings is not None:
            metrics_body["timings"] = self.merged_timings
        return assembled, {"metrics_body": metrics_body, "incomplete_stream": incomplete}


class _NDJSONStreamParser:
    """Incremental UTF-8-safe and split-line-safe NDJSON parser for Ollama /api/chat & /api/generate."""

    def __init__(self, route: str) -> None:
        self._route = route
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf = ""
        self.first_token_ts: float | None = None
        self.prev_token_ts: float | None = None
        self.itl_samples_ms: list[float] = []
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.tool_calls: list[dict[str, Any]] = []
        self.done = False
        self.done_reason: str | None = None
        self.last_json: dict[str, Any] = {}
        self.parse_errors = 0

    def feed(self, chunk: bytes, now: float) -> None:
        self._buf += self._decoder.decode(chunk, final=False)
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.endswith("\r"):
                line = line[:-1]
            if line.strip():
                self._process_line(line, now)

    def finish(self, now: float) -> None:
        self._buf += self._decoder.decode(b"", final=True)
        if self._buf.strip():
            self._process_line(self._buf, now)
        self._buf = ""

    def _record_token_ts(self, now: float) -> None:
        if self.first_token_ts is None:
            self.first_token_ts = now
        elif self.prev_token_ts is not None:
            self.itl_samples_ms.append(round((now - self.prev_token_ts) * 1000.0, 3))
        self.prev_token_ts = now

    def _process_line(self, line: str, now: float) -> None:
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            self.parse_errors += 1
            return
        if not isinstance(evt, dict):
            return
        self.last_json.update(evt)
        meaningful = False
        if self._route == "/api/chat":
            msg = evt.get("message") or {}
            if isinstance(msg, dict):
                c = msg.get("content")
                if isinstance(c, str) and c:
                    meaningful = True
                    self.content_parts.append(c)
                th = msg.get("thinking")
                if isinstance(th, str) and th:
                    meaningful = True
                    self.reasoning_parts.append(th)
                tcs = msg.get("tool_calls")
                if isinstance(tcs, list) and tcs:
                    meaningful = True
                    for tc in tcs:
                        if isinstance(tc, dict):
                            self.tool_calls.append(tc)
        else:
            resp = evt.get("response")
            if isinstance(resp, str) and resp:
                meaningful = True
                self.content_parts.append(resp)
            th = evt.get("thinking")
            if isinstance(th, str) and th:
                meaningful = True
                self.reasoning_parts.append(th)
        if meaningful:
            self._record_token_ts(now)
        if evt.get("done") is True:
            self.done = True
        if evt.get("done_reason") is not None:
            self.done_reason = str(evt["done_reason"])


@dataclass(frozen=True)
class _FallbackDashboardDeps:
    store: Any
    get_backend_info: Callable[[], dict[str, Any]]
    get_config_hash: Callable[[], str | None]
    require_auth: Callable[[Request], None]
    require_read_auth: Callable[[Request], None]
    authorize_ws_handshake: Callable[[WebSocket], Awaitable[tuple[bool, int, str]]]
    verify_ws_token: Callable[[str | None], bool]
    http_client: httpx.AsyncClient
    get_engine_metrics: Callable[[], Awaitable[dict[str, Any]]]
    log_prompt_content: bool = False


def _try_load_packaged_asset(rel_path: str) -> tuple[bytes, str] | None:
    try:
        from leanllm import assets as pkg_assets  # type: ignore[import-not-found]
    except ImportError:
        return None
    fn = getattr(pkg_assets, "read_web_asset", None)
    if not callable(fn):
        return None
    try:
        res = fn(rel_path)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Forbidden asset path") from exc
    except (FileNotFoundError, KeyError):
        return None
    if res is None:
        return None
    suffix = Path(rel_path).suffix.lower()
    default_mt = _MEDIA_TYPES.get(suffix, "application/octet-stream")
    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], (bytes, bytearray)):
        return bytes(res[0]), str(res[1] or default_mt)
    if isinstance(res, (bytes, bytearray)):
        return bytes(res), default_mt
    if isinstance(res, Path) and res.is_file():
        return res.read_bytes(), default_mt
    return None


def _serve_web_asset(rel_path: str, *, static_dir: Path | None, immutable: bool = False) -> Response:
    suffix = Path(rel_path).suffix.lower()
    media_type = _MEDIA_TYPES.get(suffix, "application/octet-stream")
    headers = {"Cache-Control": "public, max-age=31536000, immutable"} if immutable else {}

    if static_dir is not None:
        root = static_dir.resolve()
        candidate = (root / rel_path).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            raise HTTPException(status_code=403, detail="Forbidden asset path")
        if candidate.is_file():
            return FileResponse(candidate, media_type=media_type, headers=headers)
        raise HTTPException(status_code=404, detail=f"{rel_path} not found")

    packaged = _try_load_packaged_asset(rel_path)
    if packaged is not None:
        data, mt = packaged
        return Response(content=data, media_type=mt, headers=headers)

    root = REPO_ROOT.resolve()
    candidate = (root / rel_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        raise HTTPException(status_code=403, detail="Forbidden asset path")
    if candidate.is_file():
        return FileResponse(candidate, media_type=media_type, headers=headers)
    raise HTTPException(status_code=404, detail=f"{rel_path} not found")


def create_gateway_app(
    adapter: BackendAdapter,
    security: GatewaySecurityConfig,
    *,
    http_client: httpx.AsyncClient | None = None,
    allow_nonstream_retry: bool = False,
    context_limit_override: int | None = None,
    allow_compaction: bool = False,
    request_timeout_s: float = 600.0,
    config_hash: str | None = None,
    engine_status_provider: Callable[[], dict[str, Any]] | None = None,
    dashboard_router_factory: Callable[[Any], APIRouter] | None = None,
    telemetry_store: Any | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    owns_client = http_client is None
    timeout = httpx.Timeout(connect=10.0, read=float(request_timeout_s), write=60.0, pool=10.0)
    client = http_client or httpx.AsyncClient(base_url=adapter.base_url, timeout=timeout)
    secrets_to_redact = [security.gateway_token, getattr(adapter, "_engine_api_key", None)]

    # Discovery / capability caches (short TTL, avoids hot-path roundtrips)
    ctx_cache: dict[str, tuple[float, int | None, str, bool, str | None]] = {}
    props_cache: dict[str, Any] = {"ts": 0.0, "data": None}
    cap_absent_until: dict[str, float] = {}
    status_counts = {"ok": 0, "error": 0, "cancelled": 0, "rejected": 0}
    last_count_method: dict[str, str] = {
        "value": "llamacpp_apply_template_tokenize" if adapter.backend_type == "llamacpp" else "estimated_bytes_div_4"
    }
    last_ctx_state: dict[str, Any] = {
        "context_limit": context_limit_override if (context_limit_override and context_limit_override > 0) else None,
        "context_limit_source": "override" if (context_limit_override and context_limit_override > 0) else "unknown",
        "context_limit_known": bool(context_limit_override and context_limit_override > 0),
        "reason": None if (context_limit_override and context_limit_override > 0) else "Context limit not yet discovered",
    }

    owns_store = False
    store = telemetry_store
    router_factory = dashboard_router_factory
    deps_cls: Any = _FallbackDashboardDeps
    if router_factory is None:
        try:
            from server import dashboard_api as dash_mod  # type: ignore[import-not-found]

            router_factory = getattr(dash_mod, "create_dashboard_router", None)
            deps_cls = getattr(dash_mod, "DashboardDeps", _FallbackDashboardDeps)
            if store is None:
                default_store_cls = getattr(dash_mod, "DashboardTelemetryStore", None) or getattr(
                    dash_mod, "DefaultTelemetryStore", None
                )
                if callable(default_store_cls):
                    store = default_store_cls()
                    owns_store = True
        except ImportError:
            router_factory = None
    elif store is not None:
        try:
            from server import dashboard_api as dash_mod  # type: ignore[import-not-found]

            deps_cls = getattr(dash_mod, "DashboardDeps", _FallbackDashboardDeps)
        except ImportError:
            deps_cls = _FallbackDashboardDeps

    def _safe_err(exc_or_text: BaseException | str) -> str:
        return sanitize_error_text(exc_or_text, secrets=secrets_to_redact)

    def _engine_status() -> dict[str, Any]:
        if engine_status_provider is not None:
            try:
                st = engine_status_provider() or {}
                return {
                    "engine_alive": st.get("engine_alive"),
                    "engine_exit_code": st.get("engine_exit_code"),
                    "engine_pid": st.get("engine_pid"),
                }
            except Exception:
                return {"engine_alive": None, "engine_exit_code": None, "engine_pid": None}
        return {"engine_alive": None, "engine_exit_code": None, "engine_pid": None}

    def _managed_dead_response() -> JSONResponse | None:
        st = _engine_status()
        if st.get("engine_alive") is False:
            return JSONResponse(
                {
                    "error": {
                        "code": "engine_dead",
                        "message": "Managed engine process has exited.",
                        "exit_code": st.get("engine_exit_code"),
                    }
                },
                status_code=503,
            )
        return None

    def _upstream_error_response(exc: BaseException) -> JSONResponse:
        is_timeout = isinstance(exc, (httpx.ReadTimeout, httpx.WriteTimeout))
        code = "upstream_timeout" if is_timeout else "upstream_unreachable"
        msg = (
            f"Backend '{adapter.backend_type}' timed out after {request_timeout_s:.0f} s."
            if is_timeout
            else f"Backend '{adapter.backend_type}' is unreachable."
        )
        return JSONResponse(
            {
                "error": {
                    "code": code,
                    "message": msg,
                    "type": "bad_gateway",
                    "backend_type": adapter.backend_type,
                    "detail": _safe_err(exc),
                }
            },
            status_code=502,
        )

    def _backend_info() -> dict[str, Any]:
        st = _engine_status()
        lim = last_ctx_state["context_limit"]
        return {
            **adapter.descriptor(),
            "backend_type": adapter.backend_type,
            "mode": adapter.mode,
            "config_hash": config_hash,
            "context_limit": lim,
            "context_limit_display": lim if lim is not None else "N/A",
            "context_limit_source": last_ctx_state["context_limit_source"],
            "context_limit_known": bool(last_ctx_state["context_limit_known"]),
            "count_method": last_count_method["value"],
            "engine_alive": st["engine_alive"],
            "engine_exit_code": st["engine_exit_code"],
            "engine_pid": st["engine_pid"],
            "reason": last_ctx_state["reason"],
        }

    def _publish_event(evt: dict[str, Any]) -> None:
        if store is None:
            return
        pub = getattr(store, "publish_event", None)
        if callable(pub):
            try:
                pub(evt)
            except Exception:
                pass

    def _sample_energy(t_start_mono: float, t_end_mono: float) -> dict[str, float | None]:
        if store is None:
            return {"gpu_energy_j": None, "cpu_energy_j": None}
        fn = getattr(store, "energy_between", None)
        if not callable(fn):
            return {"gpu_energy_j": None, "cpu_energy_j": None}
        try:
            res = fn(t_start_mono, t_end_mono)
        except Exception:
            return {"gpu_energy_j": None, "cpu_energy_j": None}
        if not isinstance(res, dict):
            return {"gpu_energy_j": None, "cpu_energy_j": None}
        return {
            "gpu_energy_j": res.get("gpu_energy_j"),
            "cpu_energy_j": res.get("cpu_energy_j"),
        }

    def _resolve_prompt_n(body: dict[str, Any] | None, prompt_tokens: Any, cache_n: Any) -> int | None:
        has_pt = isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool)
        has_cn = isinstance(cache_n, int) and not isinstance(cache_n, bool)
        if isinstance(body, dict):
            timings = body.get("timings")
            if isinstance(timings, dict):
                pn = timings.get("prompt_n")
                if isinstance(pn, int) and not isinstance(pn, bool):
                    if has_pt and has_cn and pn + cache_n > prompt_tokens:
                        return max(0, prompt_tokens - cache_n)
                    return pn
        if has_pt and has_cn:
            return max(0, prompt_tokens - cache_n)
        return None

    def _stream_itl_stats(
        itl_samples_ms: list[float],
        gen_ms: float | None,
        completion_tokens: Any,
    ) -> tuple[float | None, float | None, float | None]:
        itl_ms = round(sum(itl_samples_ms) / len(itl_samples_ms), 3) if itl_samples_ms else None
        p95_raw = nearest_rank_percentile(itl_samples_ms, 95.0) if itl_samples_ms else None
        itl_p95_ms = round(float(p95_raw), 3) if p95_raw is not None else None
        if (
            gen_ms is not None
            and gen_ms > 0
            and isinstance(completion_tokens, int)
            and not isinstance(completion_tokens, bool)
            and completion_tokens > 1
        ):
            tpot_ms = round(gen_ms / max(1, completion_tokens), 3)
        else:
            tpot_ms = itl_ms
        return itl_ms, itl_p95_ms, tpot_ms

    def _record_turn(entry: dict[str, Any], *, run_id: str | None = None) -> dict[str, Any]:
        ts_val = entry.get("turn_status", "ok")
        if ts_val in status_counts:
            status_counts[ts_val] += 1
        safe = redact_turn_for_log(
            {
                "schema_version": 2,
                "ts_utc": _utc_iso(),
                "run_id": run_id,
                "turn_id": entry.get("turn_id") or f"turn-{int(time.time() * 1000)}-{threading.get_ident() % 1000}",
                "config_hash": config_hash,
                "backend_type": adapter.backend_type,
                **entry,
            },
            log_prompt_content=security.log_prompt_content,
        )
        app.state.turn_log.append(safe)
        if store is not None:
            rec_fn = getattr(store, "record_turn", None)
            if callable(rec_fn):
                try:
                    rec_fn(safe, run_id=run_id)
                except Exception:
                    pass
        return safe

    def _active_run_id(request: Request) -> str | None:
        hdr = (request.headers.get("x-leanllm-run-id") or "").strip()
        if hdr:
            return hdr
        if store is not None:
            getter = getattr(store, "get_active_run_id", None)
            if callable(getter):
                try:
                    return getter()
                except Exception:
                    return None
        return None

    async def _discover_context_limit(
        model: str | None = None,
        *,
        use_engine_auth: bool = False,
        force: bool = False,
    ) -> tuple[int | None, str, bool, str | None, OllamaContextCheck | None]:
        if context_limit_override is not None and context_limit_override > 0:
            last_ctx_state.update(
                context_limit=int(context_limit_override),
                context_limit_source="override",
                context_limit_known=True,
                reason=None,
            )
            return int(context_limit_override), "override", True, None, None

        cache_key = f"{adapter.backend_type}:{model or ''}:{int(use_engine_auth)}"
        now = time.monotonic()
        if not force and cache_key in ctx_cache:
            ts, lim, src, known, rsn = ctx_cache[cache_key]
            if (now - ts) < 30.0:
                if lim is not None or not last_ctx_state["context_limit_known"]:
                    last_ctx_state.update(
                        context_limit=lim,
                        context_limit_source=src,
                        context_limit_known=known,
                        reason=rsn,
                    )
                return lim, src, known, rsn, None

        headers = adapter.upstream_headers() if use_engine_auth else {}
        if adapter.backend_type == "llamacpp":
            try:
                rp = await client.get("/props", headers=headers)
                if rp.status_code == 200:
                    props = rp.json()
                    if isinstance(props, dict):
                        props_cache["ts"] = now
                        props_cache["data"] = {
                            "n_ctx": (props.get("default_generation_settings") or {}).get("n_ctx"),
                            "total_slots": props.get("total_slots"),
                            "model_alias": props.get("model_alias"),
                        }
                        n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
                        if isinstance(n_ctx, int) and not isinstance(n_ctx, bool) and n_ctx > 0:
                            ctx_cache[cache_key] = (now, n_ctx, "llamacpp_props", True, None)
                            last_ctx_state.update(
                                context_limit=n_ctx,
                                context_limit_source="llamacpp_props",
                                context_limit_known=True,
                                reason=None,
                            )
                            return n_ctx, "llamacpp_props", True, None, None
                        rsn = "llama.cpp /props did not report default_generation_settings.n_ctx"
                        ctx_cache[cache_key] = (now, None, "unknown", False, rsn)
                        last_ctx_state.update(context_limit=None, context_limit_source="unknown", context_limit_known=False, reason=rsn)
                        return None, "unknown", False, rsn, None
                rsn = f"llama.cpp /props returned HTTP {rp.status_code}"
                ctx_cache[cache_key] = (now, None, "unknown", False, rsn)
                if not last_ctx_state["context_limit_known"]:
                    last_ctx_state.update(context_limit=None, context_limit_source="unknown", context_limit_known=False, reason=rsn)
                return None, "unknown", False, rsn, None
            except Exception as exc:
                rsn = f"llama.cpp /props unavailable ({_safe_err(exc)})"
                return None, "unknown", False, rsn, None

        if adapter.backend_type == "ollama":
            ps_ctx: int | None = None
            target_model = (model or "").strip() or None
            try:
                r_ps = await client.get("/api/ps", headers=adapter.upstream_headers(passthrough_ollama_native=True))
                if r_ps.status_code == 200:
                    models = (r_ps.json() or {}).get("models") or []
                    if isinstance(models, list):
                        chosen = None
                        if target_model:
                            for m in models:
                                if isinstance(m, dict) and str(m.get("name") or m.get("model") or "") == target_model:
                                    chosen = m
                                    break
                        if chosen is None and not target_model and models:
                            chosen = models[0] if isinstance(models[0], dict) else None
                        if isinstance(chosen, dict):
                            cl = chosen.get("context_length")
                            if isinstance(cl, int) and not isinstance(cl, bool) and cl > 0:
                                ps_ctx = cl
                            if not target_model:
                                target_model = str(chosen.get("name") or chosen.get("model") or "").strip() or None
            except Exception:
                ps_ctx = None

            if ps_ctx is not None:
                chk = check_ollama_context_length(None, ps_context_length=ps_ctx, source="ollama_api_ps")
                ctx_cache[cache_key] = (now, ps_ctx, "ollama_api_ps", True, None)
                last_ctx_state.update(
                    context_limit=ps_ctx,
                    context_limit_source="ollama_api_ps",
                    context_limit_known=True,
                    reason=None,
                )
                return ps_ctx, "ollama_api_ps", True, None, chk

            # If no model name supplied yet, look up the first real tag name (NEVER query "default").
            if not target_model:
                try:
                    rt = await client.get("/api/tags", headers=adapter.upstream_headers(passthrough_ollama_native=True))
                    if rt.status_code == 200:
                        t_models = (rt.json() or {}).get("models") or []
                        if isinstance(t_models, list) and t_models and isinstance(t_models[0], dict):
                            target_model = str(t_models[0].get("name") or "").strip() or None
                except Exception:
                    target_model = None

            show_json: dict[str, Any] | None = None
            if target_model and target_model.lower() != "default":
                try:
                    r_show = await client.post(
                        "/api/show",
                        json={"name": target_model},
                        headers=adapter.upstream_headers(passthrough_ollama_native=True),
                    )
                    if r_show.status_code == 200:
                        body = r_show.json()
                        if isinstance(body, dict):
                            show_json = body
                except Exception:
                    show_json = None

            chk = check_ollama_context_length(show_json)
            known = chk.context_length is not None
            ctx_cache[cache_key] = (now, chk.context_length, chk.source, known, chk.reason)
            last_ctx_state.update(
                context_limit=chk.context_length,
                context_limit_source=chk.source,
                context_limit_known=known,
                reason=chk.reason,
            )
            return chk.context_length, chk.source, known, chk.reason, chk

        rsn = f"Context limit discovery not supported for backend '{adapter.backend_type}'"
        last_ctx_state.update(context_limit=None, context_limit_source="unknown", context_limit_known=False, reason=rsn)
        return None, "unknown", False, rsn, None

    async def _count_prompt_tokens(
        messages: list[dict[str, Any]] | None,
        tools: list[dict[str, Any]] | None,
        *,
        prompt: str | None = None,
        use_engine_auth: bool = False,
    ) -> tuple[int, str, bool]:
        if adapter.backend_type == "llamacpp":
            headers = adapter.upstream_headers() if use_engine_auth else {}
            now = time.monotonic()
            # 1. /apply-template + /tokenize (real rendered prompt including tools)
            if messages is not None and now >= cap_absent_until.get("apply_template", 0.0) and now >= cap_absent_until.get("tokenize", 0.0):
                try:
                    tpl_body: dict[str, Any] = {"messages": messages}
                    if tools:
                        tpl_body["tools"] = tools
                    rt = await client.post("/apply-template", json=tpl_body, headers=headers)
                    if rt.status_code in (404, 405):
                        cap_absent_until["apply_template"] = now + 60.0
                    elif rt.status_code == 200:
                        rendered = (rt.json() or {}).get("prompt")
                        if isinstance(rendered, str):
                            rk = await client.post(
                                "/tokenize",
                                json={"content": rendered, "add_special": True},
                                headers=headers,
                            )
                            if rk.status_code in (404, 405):
                                cap_absent_until["tokenize"] = now + 60.0
                            elif rk.status_code == 200:
                                toks = (rk.json() or {}).get("tokens")
                                if isinstance(toks, list):
                                    last_count_method["value"] = "llamacpp_apply_template_tokenize"
                                    return len(toks), "llamacpp_apply_template_tokenize", False
                except Exception:
                    pass

            # 2. Fallback to /tokenize directly on canonical serialized messages + tools (or prompt)
            if now >= cap_absent_until.get("tokenize", 0.0):
                try:
                    parts: list[str] = []
                    if messages:
                        parts.append(json.dumps(messages, ensure_ascii=False, separators=(",", ":")))
                    if tools:
                        parts.append(json.dumps(tools, ensure_ascii=False, separators=(",", ":")))
                    if prompt:
                        parts.append(str(prompt))
                    rk = await client.post(
                        "/tokenize",
                        json={"content": "\n".join(parts), "add_special": True},
                        headers=headers,
                    )
                    if rk.status_code in (404, 405):
                        cap_absent_until["tokenize"] = now + 60.0
                    elif rk.status_code == 200:
                        toks = (rk.json() or {}).get("tokens")
                        if isinstance(toks, list):
                            last_count_method["value"] = "llamacpp_tokenize_fallback"
                            return len(toks), "llamacpp_tokenize_fallback", True
                except Exception:
                    pass

        last_count_method["value"] = "estimated_bytes_div_4"
        return estimate_messages_tokens(messages, tools, prompt=prompt), "estimated_bytes_div_4", True

    async def _safe_close_upstream(stream_resp: httpx.Response) -> None:
        try:
            await asyncio.shield(stream_resp.aclose())
        except (asyncio.CancelledError, Exception):
            pass

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        if owns_store and store is not None:
            fn = getattr(store, "start_sampler", None)
            if callable(fn):
                fn()
        try:
            yield
        finally:
            if owns_store and store is not None:
                stop_fn = getattr(store, "stop_sampler", None)
                if callable(stop_fn):
                    stop_fn()
            if owns_client:
                await client.aclose()

    app = FastAPI(title="LeanLLM Gateway v0.1.0", lifespan=_lifespan)
    app.state.adapter = adapter
    app.state.security = security
    app.state.turn_log = []
    app.state.compaction_log = []
    app.state.last_reliability = None
    app.state.http_client = client
    app.state.config_hash = config_hash
    app.state.telemetry_store = store

    @app.middleware("http")
    async def _host_and_origin_guard(request: Request, call_next):
        if not security.check_host(request.headers.get("host")):
            return JSONResponse({"error": "Invalid Host header"}, status_code=403)
        origin = request.headers.get("origin")
        if not security.check_origin(origin):
            return JSONResponse({"error": "Disallowed Origin header"}, status_code=403)
        if request.method == "OPTIONS":
            hdrs: dict[str, str] = {}
            if origin and security.check_origin(origin):
                hdrs = {
                    "Access-Control-Allow-Origin": origin,
                    "Vary": "Origin",
                    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                    "Access-Control-Allow-Headers": "Authorization, Content-Type, X-Api-Key, X-LeanLLM-Run-Id",
                }
            return Response(status_code=204, headers=hdrs)
        resp = await call_next(request)
        if origin and security.check_origin(origin):
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Vary"] = "Origin"
        return resp

    def _has_valid_caller_token(request: Request) -> bool:
        return security.verify_v1_caller(
            request.headers.get("authorization"),
            request.headers.get("x-api-key"),
        )

    def _require_v1_auth(request: Request) -> None:
        if not _has_valid_caller_token(request):
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid LeanLLM gateway token.",
            )

    def _require_read_auth(request: Request) -> None:
        if not security.is_loopback_bind:
            _require_v1_auth(request)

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
        _require_read_auth(request)

    async def _authorize_ws_handshake(ws: WebSocket) -> tuple[bool, int, str]:
        return security.authorize_ws_handshake(
            ws.headers.get("host"),
            ws.headers.get("origin"),
            ws.headers.get("authorization"),
            ws.headers.get("x-api-key"),
        )

    async def _get_engine_metrics_safe() -> dict[str, Any]:
        # Never forward engine key for unauthenticated dashboard scraping
        if adapter.backend_type != "llamacpp":
            return {"status": "offline", "engine": adapter.backend_type, "reason": "Prometheus /metrics only supported on llama.cpp"}
        if getattr(adapter, "_engine_api_key", None):
            return {"status": "offline", "engine": adapter.backend_type, "reason": "Engine requires authentication; unauthenticated /metrics scrape disabled"}
        try:
            r = await client.get("/metrics")
            if r.status_code != 200:
                return {"status": "offline", "engine": adapter.backend_type, "http_status": r.status_code}
            return {"status": "online", "engine": adapter.backend_type, "raw_prometheus": r.text}
        except Exception as exc:
            return {"status": "offline", "engine": adapter.backend_type, "reason": _safe_err(exc)}

    # Mount @dashboard router if provided or importable
    if router_factory is not None and store is not None:
        deps = deps_cls(
            store=store,
            get_backend_info=_backend_info,
            get_config_hash=lambda: config_hash,
            require_auth=_require_v1_auth,
            require_read_auth=_require_read_auth,
            authorize_ws_handshake=_authorize_ws_handshake,
            verify_ws_token=security.verify_token,
            http_client=client,
            get_engine_metrics=_get_engine_metrics_safe,
            log_prompt_content=security.log_prompt_content,
        )
        app.include_router(router_factory(deps))

    # ------------------------------------------------------------------
    # Dashboard static assets (package-data first, REPO_ROOT fallback)
    # ------------------------------------------------------------------

    @app.get("/")
    async def dashboard_index(request: Request):
        _require_read_auth(request)
        try:
            return _serve_web_asset("index.html", static_dir=static_dir)
        except HTTPException:
            return JSONResponse({"service": "LeanLLM Gateway v0.1.0", "backend": adapter.descriptor()})

    @app.get("/styles.css")
    async def dashboard_styles(request: Request):
        _require_read_auth(request)
        return _serve_web_asset("styles.css", static_dir=static_dir)

    @app.get("/app.js")
    async def dashboard_app_js(request: Request):
        _require_read_auth(request)
        return _serve_web_asset("app.js", static_dir=static_dir)

    @app.get("/assets/fonts/{filename:path}")
    async def dashboard_font(filename: str, request: Request):
        _require_read_auth(request)
        if "\\" in filename or ".." in filename.split("/") or filename.startswith("/"):
            raise HTTPException(status_code=403, detail="Forbidden font path")
        if not filename.endswith(".woff2"):
            raise HTTPException(status_code=404, detail="Font not found")
        return _serve_web_asset(f"assets/fonts/{filename}", static_dir=static_dir, immutable=True)

    # ------------------------------------------------------------------
    # Health, props, live adapter info, and truthful live-engine metrics
    # ------------------------------------------------------------------

    @app.get("/health")
    async def health(request: Request) -> JSONResponse:
        _require_read_auth(request)
        caller_authed = _has_valid_caller_token(request)
        st = _engine_status()
        engine_alive = st["engine_alive"]
        engine_exit_code = st["engine_exit_code"]

        if engine_alive is False:
            lim = last_ctx_state["context_limit"]
            return JSONResponse(
                {
                    "ok": False,
                    "upstream_status": None,
                    "upstream_auth_required": False,
                    "engine_alive": False,
                    "engine_exit_code": engine_exit_code,
                    "backend_type": adapter.backend_type,
                    "mode": adapter.mode,
                    "config_hash": config_hash,
                    "context_limit": lim,
                    "context_limit_display": lim if lim is not None else "N/A",
                    "context_limit_source": last_ctx_state["context_limit_source"],
                    "context_limit_known": bool(last_ctx_state["context_limit_known"]),
                    "count_method": last_count_method["value"],
                    "error": "managed engine exited",
                    "reason": f"Managed engine exited with code {engine_exit_code}",
                    "backend": adapter.descriptor(),
                },
                status_code=503,
            )

        # NEVER forward engine_api_key for unauthenticated callers
        probe_headers = adapter.upstream_headers() if caller_authed else {}
        upstream_status: int | None = None
        upstream_auth_required = False
        error_msg: str | None = None
        reason_msg: str | None = None
        ok = False

        try:
            r = await client.get(adapter.health_path(), headers=probe_headers)
            upstream_status = r.status_code
            if r.status_code == 200:
                ok = True
            elif r.status_code in (401, 403) and not caller_authed:
                upstream_auth_required = True
                if engine_alive is True:
                    ok = True
                    reason_msg = "Upstream health requires authentication; managed engine process is alive"
                else:
                    ok = False
                    reason_msg = "upstream requires authentication; pass gateway token for authenticated health probe"
            else:
                ok = False
                error_msg = f"upstream returned HTTP {r.status_code}"
                reason_msg = error_msg
        except Exception as exc:
            ok = False
            error_msg = _safe_err(exc)
            reason_msg = error_msg

        lim = last_ctx_state["context_limit"]
        ctx_reason = reason_msg if reason_msg is not None else last_ctx_state["reason"]
        payload = {
            "ok": ok,
            "upstream_status": upstream_status,
            "upstream_auth_required": upstream_auth_required,
            "engine_alive": engine_alive,
            "engine_exit_code": engine_exit_code,
            "backend_type": adapter.backend_type,
            "mode": adapter.mode,
            "config_hash": config_hash,
            "context_limit": lim,
            "context_limit_display": lim if lim is not None else "N/A",
            "context_limit_source": last_ctx_state["context_limit_source"],
            "context_limit_known": bool(last_ctx_state["context_limit_known"]),
            "count_method": last_count_method["value"],
            "error": error_msg,
            "reason": ctx_reason,
            "backend": adapter.descriptor(),
        }
        return JSONResponse(payload, status_code=200 if ok else 503)

    @app.get("/props")
    async def props(request: Request) -> JSONResponse:
        _require_read_auth(request)
        if not adapter.capabilities.props_context_discovery:
            raise HTTPException(status_code=404, detail="/props is only supported on llama.cpp backends.")
        dead = _managed_dead_response()
        if dead is not None:
            return dead
        caller_authed = _has_valid_caller_token(request)
        if not caller_authed and props_cache["data"] is not None:
            lim = last_ctx_state["context_limit"]
            return JSONResponse(
                {
                    **props_cache["data"],
                    "context_limit": lim,
                    "context_limit_source": last_ctx_state["context_limit_source"],
                    "context_limit_known": bool(last_ctx_state["context_limit_known"]),
                },
                status_code=200,
            )
        headers = adapter.upstream_headers() if caller_authed else {}
        try:
            r = await client.get("/props", headers=headers)
        except Exception as exc:
            return _upstream_error_response(exc)
        if r.status_code != 200:
            return JSONResponse(
                {"error": {"code": "props_unavailable", "message": f"upstream /props returned HTTP {r.status_code}"}},
                status_code=r.status_code if r.status_code in (401, 403, 404, 503) else 502,
            )
        data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        n_ctx = (data.get("default_generation_settings") or {}).get("n_ctx") if isinstance(data, dict) else None
        safe_props = {
            "n_ctx": n_ctx,
            "total_slots": data.get("total_slots") if isinstance(data, dict) else None,
            "model_alias": data.get("model_alias") if isinstance(data, dict) else None,
            "context_limit": n_ctx if isinstance(n_ctx, int) and n_ctx > 0 else last_ctx_state["context_limit"],
            "context_limit_source": "llamacpp_props" if isinstance(n_ctx, int) and n_ctx > 0 else last_ctx_state["context_limit_source"],
            "context_limit_known": isinstance(n_ctx, int) and n_ctx > 0,
        }
        props_cache["ts"] = time.monotonic()
        props_cache["data"] = {
            "n_ctx": safe_props["n_ctx"],
            "total_slots": safe_props["total_slots"],
            "model_alias": safe_props["model_alias"],
        }
        if isinstance(n_ctx, int) and n_ctx > 0:
            last_ctx_state.update(
                context_limit=n_ctx,
                context_limit_source="llamacpp_props",
                context_limit_known=True,
                reason=None,
            )
        return JSONResponse(safe_props, status_code=200)

    @app.get("/api/adapter")
    async def adapter_info(request: Request) -> dict[str, Any]:
        _require_read_auth(request)
        caller_authed = _has_valid_caller_token(request)
        lim, src, known, rsn, chk = await _discover_context_limit(use_engine_auth=caller_authed)
        info = adapter.descriptor()
        info.update(
            {
                "config_hash": config_hash,
                "context_limit": lim,
                "context_limit_display": lim if lim is not None else "N/A",
                "context_limit_source": src,
                "context_limit_known": known,
                "count_method": last_count_method["value"],
                "engine_alive": _engine_status()["engine_alive"],
                "reason": rsn,
            }
        )
        if chk is not None:
            info["ollama_context_check"] = chk.to_dict()
        return info

    @app.get("/api/metrics/live")
    async def live_metrics(request: Request) -> dict[str, Any]:
        """Always scoped to the live active adapter & session; never returns stale/mixed data."""
        _require_read_auth(request)
        last_turn = app.state.turn_log[-1] if app.state.turn_log else None
        lim = last_ctx_state["context_limit"]
        return {
            "live": True,
            "stale": False,
            "estimates_hidden_by_default": True,
            "backend": adapter.descriptor(),
            "backend_type": adapter.backend_type,
            "config_hash": config_hash,
            "engine_alive": _engine_status()["engine_alive"],
            "context_limit": lim,
            "context_limit_display": lim if lim is not None else "N/A",
            "context_limit_source": last_ctx_state["context_limit_source"],
            "count_method": last_count_method["value"],
            "turns_recorded": len(app.state.turn_log),
            "turns_ok": status_counts["ok"],
            "turns_error": status_counts["error"],
            "turns_cancelled": status_counts["cancelled"],
            "turns_rejected": status_counts["rejected"],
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
        dead = _managed_dead_response()
        if dead is not None:
            return dead
        try:
            r = await client.get(adapter.models_path(), headers=adapter.upstream_headers())
        except Exception as exc:
            return _upstream_error_response(exc)
        return Response(
            content=r.content,
            status_code=r.status_code,
            headers=_filter_passthrough_headers(r.headers, default_media_type="application/json"),
        )

    @app.post("/v1/chat/completions")
    async def v1_chat_completions(request: Request):
        _require_v1_auth(request)
        dead = _managed_dead_response()
        if dead is not None:
            return dead

        raw_body = await request.body()
        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc.msg}") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object.")

        run_id = _active_run_id(request)
        turn_id = f"turn-{int(time.time() * 1000)}-{threading.get_ident() % 1000}"
        stream = bool(payload.get("stream", False))
        messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
        tools = payload.get("tools") if isinstance(payload.get("tools"), list) else None
        model_name = payload.get("model") if isinstance(payload.get("model"), str) else None
        reserved_out = extract_reserved_output_tokens(payload, is_ollama_native=False)

        # Context guard (ON by default; ignores non-standard x_prompt_tokens)
        ctx_limit, ctx_source, _ctx_known, _ctx_reason, _ = await _discover_context_limit(
            model=model_name, use_engine_auth=True
        )
        compaction_applied = False
        context_warning: str | None = None
        forward_body = raw_body
        prompt_tok_count: int | None = None
        count_method = last_count_method["value"]
        count_estimated = False

        if ctx_limit is not None and ctx_limit > 0:
            prompt_tok_count, count_method, count_estimated = await _count_prompt_tokens(
                messages, tools, use_engine_auth=True
            )
            guard = evaluate_context_guard(
                prompt_tok_count,
                ctx_limit,
                allow_compaction=allow_compaction,
                reserved_output_tokens=reserved_out,
                context_limit_source=ctx_source,
                count_method=count_method,
                estimated=count_estimated,
            )
            if not guard.ok:
                _record_turn(
                    {
                        "turn_id": turn_id,
                        "route": "/v1/chat/completions",
                        "model": model_name,
                        "stream": stream,
                        "turn_status": "rejected",
                        "status_code": 400,
                        "error_code": "context_limit_exceeded",
                        "prompt_tokens": prompt_tok_count,
                        "prompt_tokens_count_method": count_method,
                        "prompt_tokens_estimated": count_estimated,
                        "context_limit": ctx_limit,
                        "context_limit_source": ctx_source,
                        "compaction_applied": False,
                        "messages": messages,
                        "tools": tools,
                    },
                    run_id=run_id,
                )
                return JSONResponse(
                    {"error": {"code": "context_limit_exceeded", "message": guard.error, "guard": guard.to_dict()}},
                    status_code=400,
                )
            if guard.action == "warn" and guard.warning:
                context_warning = guard.warning
                _LOGGER.warning("context guard warning (%s): %s", model_name or "unknown", guard.warning)
                _publish_event(
                    {
                        "type": "context_warning",
                        "turn_id": turn_id,
                        "run_id": run_id,
                        "warning": guard.warning,
                        "utilization_pct": guard.utilization_pct,
                    }
                )
            if guard.action == "compact":
                orig_tokens = prompt_tok_count
                max_drop = count_droppable_units(messages)
                compacted_msgs = messages
                compacted_tokens = orig_tokens
                dropped_msgs = 0
                preserved_pinned = 0
                for drop_n in range(1, max_drop + 1):
                    cand_msgs, cand_dropped, cand_pinned = build_compacted_messages(
                        messages, drop_count=drop_n, context_limit=ctx_limit
                    )
                    if cand_dropped <= 0:
                        break
                    cand_tok, count_method, count_estimated = await _count_prompt_tokens(
                        cand_msgs, tools, use_engine_auth=True
                    )
                    compacted_msgs = cand_msgs
                    compacted_tokens = cand_tok
                    dropped_msgs = cand_dropped
                    preserved_pinned = cand_pinned
                    if cand_tok + reserved_out <= ctx_limit:
                        break

                if compacted_tokens + reserved_out > ctx_limit:
                    _record_turn(
                        {
                            "turn_id": turn_id,
                            "route": "/v1/chat/completions",
                            "model": model_name,
                            "stream": stream,
                            "turn_status": "rejected",
                            "status_code": 400,
                            "error_code": "context_limit_exceeded_after_compaction",
                            "prompt_tokens": orig_tokens,
                            "prompt_tokens_count_method": count_method,
                            "prompt_tokens_estimated": count_estimated,
                            "context_limit": ctx_limit,
                            "context_limit_source": ctx_source,
                            "compaction_applied": False,
                            "messages": messages,
                            "tools": tools,
                        },
                        run_id=run_id,
                    )
                    return JSONResponse(
                        {
                            "error": {
                                "code": "context_limit_exceeded_after_compaction",
                                "message": (
                                    f"Prompt still exceeds context limit after compaction "
                                    f"({compacted_tokens} + {reserved_out} > {ctx_limit})."
                                ),
                                "original_prompt_tokens": orig_tokens,
                                "compacted_prompt_tokens": compacted_tokens,
                                "reserved_output_tokens": reserved_out,
                                "context_limit": ctx_limit,
                                "count_method": count_method,
                                "estimated": count_estimated,
                            }
                        },
                        status_code=400,
                    )

                # Apply and log ONLY when a real reduction occurred
                if dropped_msgs > 0 and compacted_tokens < orig_tokens:
                    compacted_payload = dict(payload)
                    compacted_payload["messages"] = compacted_msgs
                    forward_body = json.dumps(compacted_payload).encode("utf-8")
                    compaction_applied = True
                    prompt_tok_count = compacted_tokens
                    clog = {
                        "ts": time.time(),
                        "original_prompt_tokens": orig_tokens,
                        "compacted_prompt_tokens": compacted_tokens,
                        "reserved_output_tokens": reserved_out,
                        "context_limit": ctx_limit,
                        "dropped_messages": dropped_msgs,
                        "preserved_pinned_count": preserved_pinned,
                        "count_method": count_method,
                        "estimated": count_estimated,
                        "reason": guard.warning,
                    }
                    app.state.compaction_log.append(clog)
                    _publish_event({"type": "compaction", "turn_id": turn_id, "run_id": run_id, **clog})

        headers = {"Content-Type": "application/json", **adapter.upstream_headers()}
        t0 = time.perf_counter()
        _publish_event(
            {
                "type": "turn_start",
                "turn_id": turn_id,
                "run_id": run_id,
                "engine": adapter.backend_type,
                "model": model_name,
                "stream": stream,
                **({"prompt_preview": str(messages[-1].get("content", ""))[:120]} if (security.log_prompt_content and messages) else {}),
            }
        )

        if not stream:
            attempts = 2 if allow_nonstream_retry else 1
            resp: httpx.Response | None = None
            data: dict[str, Any] | None = None
            reliability: dict[str, Any] | None = None
            try:
                for attempt in range(attempts):
                    resp = await client.post(adapter.chat_completions_path(), content=forward_body, headers=headers)
                    if resp.status_code >= 500 and attempt + 1 < attempts:
                        continue
                    if resp.status_code == 200:
                        try:
                            data = resp.json()
                            if isinstance(data, dict):
                                reliability = inspect_chat_response_reliability(data)
                                if reliability["invalid_tool_call_json"] and attempt + 1 < attempts:
                                    continue
                        except Exception:
                            data = None
                    break
            except Exception as exc:
                total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                err_resp = _upstream_error_response(exc)
                err_code = "upstream_timeout" if isinstance(exc, (httpx.ReadTimeout, httpx.WriteTimeout)) else "upstream_unreachable"
                _record_turn(
                    {
                        "turn_id": turn_id,
                        "route": "/v1/chat/completions",
                        "model": model_name,
                        "stream": False,
                        "turn_status": "error",
                        "status_code": 502,
                        "error_code": err_code,
                        "error_detail": _safe_err(exc),
                        "total_ms": total_ms,
                        "compaction_applied": compaction_applied,
                        "messages": messages,
                        "tools": tools,
                    },
                    run_id=run_id,
                )
                _publish_event({"type": "turn_error", "turn_id": turn_id, "run_id": run_id, "status_code": 502, "error_code": err_code})
                return err_resp

            assert resp is not None
            t_end = time.perf_counter()
            total_ms = round((t_end - t0) * 1000.0, 3)
            energy = _sample_energy(t0, t_end)
            metrics = adapter.extract_metrics(
                data, ttft_ms=total_ms if resp.status_code == 200 else None, itl_ms=None, total_ms=total_ms, route="/v1/chat/completions"
            )
            if reliability is not None:
                app.state.last_reliability = reliability
            msg_obj = (data.get("choices", [{}])[0].get("message", {}) if isinstance(data, dict) and data.get("choices") else {})
            reply_text = msg_obj.get("content") if isinstance(msg_obj, dict) else None
            reasoning_text = msg_obj.get("reasoning_content") if isinstance(msg_obj, dict) else None
            turn_status = "ok" if resp.status_code == 200 else "error"
            busy_ms = total_ms if (turn_status == "ok" and total_ms > 0) else None
            rec = _record_turn(
                {
                    "turn_id": turn_id,
                    "route": "/v1/chat/completions",
                    "model": model_name,
                    "stream": False,
                    "turn_status": turn_status,
                    "status_code": resp.status_code,
                    "retry_after": resp.headers.get("retry-after"),
                    "error_code": None if resp.status_code == 200 else "upstream_http_error",
                    "ttft_ms": total_ms if resp.status_code == 200 else None,
                    "itl_ms": None,
                    "itl_p95_ms": None,
                    "tpot_ms": None,
                    "itl_samples_ms": [],
                    "gen_ms": None,
                    "total_ms": total_ms,
                    "busy_ms": busy_ms,
                    "gpu_energy_j": energy["gpu_energy_j"],
                    "cpu_energy_j": energy["cpu_energy_j"],
                    "prompt_tokens": (metrics["prompt_tokens"]["value"] if metrics["prompt_tokens"]["available"] else prompt_tok_count),
                    "prompt_tokens_count_method": count_method,
                    "prompt_tokens_estimated": count_estimated,
                    "completion_tokens": metrics["completion_tokens"]["value"],
                    "cache_n": metrics["cached_prompt_tokens"]["value"],
                    "prompt_n": _resolve_prompt_n(
                        data,
                        metrics["prompt_tokens"]["value"],
                        metrics["cached_prompt_tokens"]["value"],
                    ),
                    "prefill_tps": metrics["prefill_tps"]["value"],
                    "decode_tps": metrics["decode_tps"]["value"],
                    "finish_reason": reliability.get("finish_reason") if reliability else None,
                    "truncated": reliability.get("truncated") if reliability else False,
                    "truncation_reason": reliability.get("truncation_reason") if reliability else None,
                    "tool_calls_total": reliability.get("tool_calls_total", 0) if reliability else 0,
                    "invalid_tool_call_json": reliability.get("invalid_tool_call_json", False) if reliability else False,
                    "invalid_tool_calls": reliability.get("invalid_tool_calls", []) if reliability else [],
                    "content_chars": len(reply_text) if isinstance(reply_text, str) else 0,
                    "reasoning_chars": len(reasoning_text) if isinstance(reasoning_text, str) else 0,
                    "compaction_applied": compaction_applied,
                    "context_warning": context_warning,
                    "context_limit": ctx_limit,
                    "context_limit_source": ctx_source,
                    "messages": messages,
                    "tools": tools,
                    "reply": reply_text,
                    "metrics": metrics,
                    "reliability": reliability,
                },
                run_id=run_id,
            )
            _publish_event(
                {
                    "type": "turn_done" if turn_status == "ok" else "turn_error",
                    "turn_id": turn_id,
                    "run_id": run_id,
                    "engine": adapter.backend_type,
                    "status_code": resp.status_code,
                    "ttft_ms": rec["ttft_ms"],
                    "total_ms": total_ms,
                    "decode_tps": rec["decode_tps"],
                    "tool_calls": rec["tool_calls_total"],
                }
            )
            ns_headers = _filter_passthrough_headers(resp.headers, default_media_type="application/json")
            if context_warning:
                ns_headers["x-leanllm-context-warning"] = context_warning
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                headers=ns_headers,
            )

        # Streaming path: open upstream BEFORE returning StreamingResponse (D4)
        try:
            req_up = client.build_request("POST", adapter.chat_completions_path(), content=forward_body, headers=headers)
            upstream = await client.send(req_up, stream=True)
        except Exception as exc:
            total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            err_code = "upstream_timeout" if isinstance(exc, (httpx.ReadTimeout, httpx.WriteTimeout)) else "upstream_unreachable"
            _record_turn(
                {
                    "turn_id": turn_id,
                    "route": "/v1/chat/completions",
                    "model": model_name,
                    "stream": True,
                    "turn_status": "error",
                    "status_code": 502,
                    "error_code": err_code,
                    "error_detail": _safe_err(exc),
                    "total_ms": total_ms,
                    "compaction_applied": compaction_applied,
                    "messages": messages,
                    "tools": tools,
                },
                run_id=run_id,
            )
            _publish_event({"type": "turn_error", "turn_id": turn_id, "run_id": run_id, "status_code": 502, "error_code": err_code})
            return _upstream_error_response(exc)

        if upstream.status_code != 200:
            err_bytes = await upstream.aread()
            await upstream.aclose()
            total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            resp_headers = _filter_passthrough_headers(upstream.headers, default_media_type="application/json")
            _record_turn(
                {
                    "turn_id": turn_id,
                    "route": "/v1/chat/completions",
                    "model": model_name,
                    "stream": True,
                    "turn_status": "error",
                    "status_code": upstream.status_code,
                    "retry_after": upstream.headers.get("retry-after"),
                    "error_code": "upstream_http_error",
                    "total_ms": total_ms,
                    "compaction_applied": compaction_applied,
                    "messages": messages,
                    "tools": tools,
                },
                run_id=run_id,
            )
            _publish_event(
                {
                    "type": "turn_error",
                    "turn_id": turn_id,
                    "run_id": run_id,
                    "status_code": upstream.status_code,
                    "retry_after": upstream.headers.get("retry-after"),
                }
            )
            return Response(content=err_bytes, status_code=upstream.status_code, headers=resp_headers)

        stream_headers = _filter_passthrough_headers(upstream.headers, default_media_type="text/event-stream")
        stream_headers["cache-control"] = "no-cache"
        stream_headers["x-accel-buffering"] = "no"
        if context_warning:
            stream_headers["x-leanllm-context-warning"] = context_warning

        async def _stream_proxy():
            parser = _SSEStreamParser(t0)
            turn_status = "ok"
            status_code = 200
            error_code: str | None = None
            error_detail: str | None = None
            try:
                async for chunk in upstream.aiter_bytes():
                    parser.feed(chunk, time.perf_counter())
                    yield chunk
            except (asyncio.CancelledError, GeneratorExit):
                turn_status = "cancelled"
                status_code = 499
                error_code = "client_disconnected"
                raise
            except Exception as exc:
                turn_status = "error"
                status_code = 502
                error_code = "stream_error"
                error_detail = _safe_err(exc)
            finally:
                t_end = time.perf_counter()
                await _safe_close_upstream(upstream)
                parser.finish(t_end)
                total_ms = round((t_end - t0) * 1000.0, 3)
                ttft_ms = round((parser.first_token_ts - t0) * 1000.0, 3) if parser.first_token_ts is not None else None
                gen_ms = round((t_end - parser.first_token_ts) * 1000.0, 3) if parser.first_token_ts is not None else None
                energy = _sample_energy(t0, t_end)
                assembled, meta = parser.assembled_response()
                reliability = inspect_chat_response_reliability(
                    assembled, incomplete_stream=bool(meta["incomplete_stream"]) and turn_status == "ok"
                )
                app.state.last_reliability = reliability
                metrics_preview = adapter.extract_metrics(
                    meta["metrics_body"],
                    ttft_ms=ttft_ms,
                    itl_ms=None,
                    total_ms=total_ms,
                    route="/v1/chat/completions",
                )
                comp_tok = metrics_preview["completion_tokens"]["value"]
                itl_ms, itl_p95_ms, tpot_ms = _stream_itl_stats(parser.itl_samples_ms, gen_ms, comp_tok)
                metrics = adapter.extract_metrics(
                    meta["metrics_body"],
                    ttft_ms=ttft_ms,
                    itl_ms=itl_ms,
                    total_ms=total_ms,
                    route="/v1/chat/completions",
                )
                busy_ms = total_ms if (turn_status == "ok" and total_ms > 0) else None
                rec = _record_turn(
                    {
                        "turn_id": turn_id,
                        "route": "/v1/chat/completions",
                        "model": model_name,
                        "stream": True,
                        "turn_status": turn_status,
                        "status_code": status_code,
                        "error_code": error_code,
                        "error_detail": error_detail,
                        "ttft_ms": ttft_ms,
                        "itl_ms": itl_ms,
                        "itl_p95_ms": itl_p95_ms,
                        "tpot_ms": tpot_ms,
                        "itl_samples_ms": parser.itl_samples_ms,
                        "gen_ms": gen_ms,
                        "total_ms": total_ms,
                        "busy_ms": busy_ms,
                        "gpu_energy_j": energy["gpu_energy_j"],
                        "cpu_energy_j": energy["cpu_energy_j"],
                        "prompt_tokens": (metrics["prompt_tokens"]["value"] if metrics["prompt_tokens"]["available"] else prompt_tok_count),
                        "prompt_tokens_count_method": count_method,
                        "prompt_tokens_estimated": count_estimated,
                        "completion_tokens": metrics["completion_tokens"]["value"],
                        "cache_n": metrics["cached_prompt_tokens"]["value"],
                        "prompt_n": _resolve_prompt_n(
                            meta["metrics_body"],
                            metrics["prompt_tokens"]["value"],
                            metrics["cached_prompt_tokens"]["value"],
                        ),
                        "prefill_tps": metrics["prefill_tps"]["value"],
                        "decode_tps": metrics["decode_tps"]["value"],
                        "finish_reason": reliability["finish_reason"],
                        "truncated": reliability["truncated"],
                        "truncation_reason": reliability["truncation_reason"],
                        "tool_calls_total": reliability["tool_calls_total"],
                        "invalid_tool_call_json": reliability["invalid_tool_call_json"],
                        "invalid_tool_calls": reliability["invalid_tool_calls"],
                        "content_chars": len("".join(parser.content_parts)),
                        "reasoning_chars": len("".join(parser.reasoning_parts)),
                        "compaction_applied": compaction_applied,
                        "context_warning": context_warning,
                        "context_limit": ctx_limit,
                        "context_limit_source": ctx_source,
                        "messages": messages,
                        "tools": tools,
                        "metrics": metrics,
                        "reliability": reliability,
                    },
                    run_id=run_id,
                )
                _publish_event(
                    {
                        "type": "turn_done" if turn_status == "ok" else ("turn_cancelled" if turn_status == "cancelled" else "turn_error"),
                        "turn_id": turn_id,
                        "run_id": run_id,
                        "engine": adapter.backend_type,
                        "status_code": status_code,
                        "ttft_ms": ttft_ms,
                        "itl_ms": itl_ms,
                        "total_ms": total_ms,
                        "decode_tps": rec["decode_tps"],
                        "tool_calls": reliability["tool_calls_total"],
                        "finish_reason": reliability["finish_reason"],
                        "truncated": reliability["truncated"],
                    }
                )

        return StreamingResponse(_stream_proxy(), status_code=200, headers=stream_headers)

    # ------------------------------------------------------------------
    # Ollama loopback-only pass-through (adds NO credentials)
    # ------------------------------------------------------------------

    @app.get("/api/tags")
    async def ollama_tags(request: Request):
        _require_ollama_loopback(request)
        try:
            r = await client.get("/api/tags", headers=adapter.upstream_headers(passthrough_ollama_native=True))
        except Exception as exc:
            return _upstream_error_response(exc)
        return Response(
            content=r.content,
            status_code=r.status_code,
            headers=_filter_passthrough_headers(r.headers, default_media_type="application/json"),
        )

    @app.get("/api/ps")
    async def ollama_ps(request: Request):
        _require_ollama_loopback(request)
        try:
            r = await client.get("/api/ps", headers=adapter.upstream_headers(passthrough_ollama_native=True))
        except Exception as exc:
            return _upstream_error_response(exc)
        return Response(
            content=r.content,
            status_code=r.status_code,
            headers=_filter_passthrough_headers(r.headers, default_media_type="application/json"),
        )

    async def _proxy_ollama_native(request: Request, route: str):
        _require_ollama_loopback(request)
        raw_body = await request.body()
        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc.msg}") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object.")

        # Ollama native API defaults stream=True when omitted
        stream = True if "stream" not in payload else bool(payload["stream"])
        run_id = _active_run_id(request)
        turn_id = f"turn-{int(time.time() * 1000)}-{threading.get_ident() % 1000}"
        model_name = payload.get("model") if isinstance(payload.get("model"), str) else None
        headers = {"Content-Type": "application/json", **adapter.upstream_headers(passthrough_ollama_native=True)}
        t0 = time.perf_counter()

        # Context guard when Ollama reports a real context length (never assumes 4096)
        ollama_ctx_warning: str | None = None
        ctx_limit, ctx_source, _known, _rsn, _ = await _discover_context_limit(model=model_name, use_engine_auth=False)
        if ctx_limit is not None and ctx_limit > 0:
            msgs = payload.get("messages") if isinstance(payload.get("messages"), list) else None
            tools = payload.get("tools") if isinstance(payload.get("tools"), list) else None
            prompt_str = payload.get("prompt") if isinstance(payload.get("prompt"), str) else None
            est_tok, c_method, c_est = await _count_prompt_tokens(msgs, tools, prompt=prompt_str, use_engine_auth=False)
            reserve = extract_reserved_output_tokens(payload, is_ollama_native=True)
            guard = evaluate_context_guard(
                est_tok,
                ctx_limit,
                allow_compaction=False,
                reserved_output_tokens=reserve,
                context_limit_source=ctx_source,
                count_method=c_method,
                estimated=c_est,
            )
            if guard.action == "warn" and guard.warning:
                ollama_ctx_warning = guard.warning
                _LOGGER.warning("context guard warning (%s): %s", model_name or "unknown", guard.warning)
                _publish_event(
                    {
                        "type": "context_warning",
                        "turn_id": turn_id,
                        "run_id": run_id,
                        "warning": guard.warning,
                        "utilization_pct": guard.utilization_pct,
                    }
                )
            if not guard.ok:
                _record_turn(
                    {
                        "turn_id": turn_id,
                        "route": route,
                        "model": model_name,
                        "stream": stream,
                        "turn_status": "rejected",
                        "status_code": 400,
                        "error_code": "context_limit_exceeded",
                        "context_limit": ctx_limit,
                        "context_limit_source": ctx_source,
                        "messages": msgs,
                        "prompt": prompt_str,
                    },
                    run_id=run_id,
                )
                return JSONResponse(
                    {"error": {"code": "context_limit_exceeded", "message": guard.error, "guard": guard.to_dict()}},
                    status_code=400,
                )

        if not stream:
            try:
                r = await client.post(route, content=raw_body, headers=headers)
            except Exception as exc:
                total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                err_code = "upstream_timeout" if isinstance(exc, (httpx.ReadTimeout, httpx.WriteTimeout)) else "upstream_unreachable"
                _record_turn(
                    {
                        "turn_id": turn_id,
                        "route": route,
                        "model": model_name,
                        "stream": False,
                        "turn_status": "error",
                        "status_code": 502,
                        "error_code": err_code,
                        "error_detail": _safe_err(exc),
                        "total_ms": total_ms,
                    },
                    run_id=run_id,
                )
                return _upstream_error_response(exc)
            t_end = time.perf_counter()
            total_ms = round((t_end - t0) * 1000.0, 3)
            energy = _sample_energy(t0, t_end)
            data = None
            if r.status_code == 200:
                try:
                    data = r.json()
                except Exception:
                    data = None
            metrics = adapter.extract_metrics(data, ttft_ms=total_ms if r.status_code == 200 else None, itl_ms=None, total_ms=total_ms, route=route)
            turn_status = "ok" if r.status_code == 200 else "error"
            busy_ms = total_ms if (turn_status == "ok" and total_ms > 0) else None
            _record_turn(
                {
                    "turn_id": turn_id,
                    "route": route,
                    "model": model_name,
                    "stream": False,
                    "turn_status": turn_status,
                    "status_code": r.status_code,
                    "retry_after": r.headers.get("retry-after"),
                    "error_code": None if r.status_code == 200 else "upstream_http_error",
                    "context_warning": ollama_ctx_warning,
                    "ttft_ms": total_ms if r.status_code == 200 else None,
                    "itl_ms": None,
                    "itl_p95_ms": None,
                    "tpot_ms": None,
                    "gen_ms": None,
                    "total_ms": total_ms,
                    "busy_ms": busy_ms,
                    "gpu_energy_j": energy["gpu_energy_j"],
                    "cpu_energy_j": energy["cpu_energy_j"],
                    "prompt_tokens": metrics["prompt_tokens"]["value"],
                    "completion_tokens": metrics["completion_tokens"]["value"],
                    "cache_n": metrics["cached_prompt_tokens"]["value"],
                    "prompt_n": _resolve_prompt_n(
                        data,
                        metrics["prompt_tokens"]["value"],
                        metrics["cached_prompt_tokens"]["value"],
                    ),
                    "prefill_tps": metrics["prefill_tps"]["value"],
                    "decode_tps": metrics["decode_tps"]["value"],
                    "metrics": metrics,
                },
                run_id=run_id,
            )
            ol_ns_headers = _filter_passthrough_headers(r.headers, default_media_type="application/json")
            if ollama_ctx_warning:
                ol_ns_headers["x-leanllm-context-warning"] = ollama_ctx_warning
            return Response(
                content=r.content,
                status_code=r.status_code,
                headers=ol_ns_headers,
            )

        # Open upstream BEFORE returning NDJSON StreamingResponse (D4, D5)
        try:
            req_up = client.build_request("POST", route, content=raw_body, headers=headers)
            upstream = await client.send(req_up, stream=True)
        except Exception as exc:
            total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            err_code = "upstream_timeout" if isinstance(exc, (httpx.ReadTimeout, httpx.WriteTimeout)) else "upstream_unreachable"
            _record_turn(
                {
                    "turn_id": turn_id,
                    "route": route,
                    "model": model_name,
                    "stream": True,
                    "turn_status": "error",
                    "status_code": 502,
                    "error_code": err_code,
                    "error_detail": _safe_err(exc),
                    "total_ms": total_ms,
                },
                run_id=run_id,
            )
            return _upstream_error_response(exc)

        if upstream.status_code != 200:
            err_bytes = await upstream.aread()
            await upstream.aclose()
            total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            _record_turn(
                {
                    "turn_id": turn_id,
                    "route": route,
                    "model": model_name,
                    "stream": True,
                    "turn_status": "error",
                    "status_code": upstream.status_code,
                    "retry_after": upstream.headers.get("retry-after"),
                    "error_code": "upstream_http_error",
                    "total_ms": total_ms,
                },
                run_id=run_id,
            )
            return Response(
                content=err_bytes,
                status_code=upstream.status_code,
                headers=_filter_passthrough_headers(upstream.headers, default_media_type="application/json"),
            )

        nd_headers = _filter_passthrough_headers(upstream.headers, default_media_type="application/x-ndjson")
        nd_headers["cache-control"] = "no-cache"
        nd_headers["x-accel-buffering"] = "no"
        if ollama_ctx_warning:
            nd_headers["x-leanllm-context-warning"] = ollama_ctx_warning

        async def _ndjson_proxy():
            parser = _NDJSONStreamParser(route)
            turn_status = "ok"
            status_code = 200
            error_code: str | None = None
            error_detail: str | None = None
            try:
                async for chunk in upstream.aiter_bytes():
                    parser.feed(chunk, time.perf_counter())
                    yield chunk
            except (asyncio.CancelledError, GeneratorExit):
                turn_status = "cancelled"
                status_code = 499
                error_code = "client_disconnected"
                raise
            except Exception as exc:
                turn_status = "error"
                status_code = 502
                error_code = "stream_error"
                error_detail = _safe_err(exc)
            finally:
                t_end = time.perf_counter()
                await _safe_close_upstream(upstream)
                parser.finish(t_end)
                total_ms = round((t_end - t0) * 1000.0, 3)
                ttft_ms = round((parser.first_token_ts - t0) * 1000.0, 3) if parser.first_token_ts is not None else None
                gen_ms = round((t_end - parser.first_token_ts) * 1000.0, 3) if parser.first_token_ts is not None else None
                energy = _sample_energy(t0, t_end)
                metrics_preview = adapter.extract_metrics(
                    parser.last_json, ttft_ms=ttft_ms, itl_ms=None, total_ms=total_ms, route=route
                )
                comp_tok = metrics_preview["completion_tokens"]["value"]
                itl_ms, itl_p95_ms, tpot_ms = _stream_itl_stats(parser.itl_samples_ms, gen_ms, comp_tok)
                metrics = adapter.extract_metrics(
                    parser.last_json, ttft_ms=ttft_ms, itl_ms=itl_ms, total_ms=total_ms, route=route
                )
                truncated = parser.done_reason == "length" or (
                    turn_status == "ok" and parser.first_token_ts is not None and not parser.done
                )
                busy_ms = total_ms if (turn_status == "ok" and total_ms > 0) else None
                _record_turn(
                    {
                        "turn_id": turn_id,
                        "route": route,
                        "model": model_name,
                        "stream": True,
                        "turn_status": turn_status,
                        "status_code": status_code,
                        "error_code": error_code,
                        "error_detail": error_detail,
                        "ttft_ms": ttft_ms,
                        "itl_ms": itl_ms,
                        "itl_p95_ms": itl_p95_ms,
                        "tpot_ms": tpot_ms,
                        "itl_samples_ms": parser.itl_samples_ms,
                        "gen_ms": gen_ms,
                        "total_ms": total_ms,
                        "busy_ms": busy_ms,
                        "gpu_energy_j": energy["gpu_energy_j"],
                        "cpu_energy_j": energy["cpu_energy_j"],
                        "prompt_tokens": metrics["prompt_tokens"]["value"],
                        "completion_tokens": metrics["completion_tokens"]["value"],
                        "cache_n": metrics["cached_prompt_tokens"]["value"],
                        "prompt_n": _resolve_prompt_n(
                            parser.last_json,
                            metrics["prompt_tokens"]["value"],
                            metrics["cached_prompt_tokens"]["value"],
                        ),
                        "prefill_tps": metrics["prefill_tps"]["value"],
                        "decode_tps": metrics["decode_tps"]["value"],
                        "finish_reason": parser.done_reason,
                        "truncated": truncated,
                        "truncation_reason": "length" if parser.done_reason == "length" else ("incomplete_stream" if truncated else None),
                        "tool_calls_total": len(parser.tool_calls),
                        "content_chars": len("".join(parser.content_parts)),
                        "reasoning_chars": len("".join(parser.reasoning_parts)),
                        "metrics": metrics,
                    },
                    run_id=run_id,
                )

        return StreamingResponse(_ndjson_proxy(), status_code=200, headers=nd_headers)

    @app.post("/api/chat")
    async def ollama_chat(request: Request):
        return await _proxy_ollama_native(request, "/api/chat")

    @app.post("/api/generate")
    async def ollama_generate(request: Request):
        return await _proxy_ollama_native(request, "/api/generate")

    return app
