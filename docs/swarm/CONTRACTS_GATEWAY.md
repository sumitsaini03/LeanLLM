# LeanLLM v0.1.0 — Gateway Contracts (W1)

Branch: `swarm/gateway` (base commit `63618fc`)  
Scope: Single product server (`server/gateway.py`), backend adapters (`server/adapters.py`), security (`server/security.py`), dashboard mount interface (`server/dashboard_api.py`), proxy/streaming, context guard, and telemetry schemas.  
Covers defects: **D1, D4, D5, D6, D9, D15, D16, D17** (gateway slice).

> W1 is contracts only. No source code is modified in this commit.  
> Cross-cutting alignment with `@runtime` (`CONTRACTS_RUNTIME.md`): `config_hash` (16-char lowercase SHA-256 hex prefix matching `leanllm/freeze.py:25-27`), `LEANLLM_GATEWAY_TOKEN` env var, status enum (`PASS|FAIL|INCOMPLETE|UNTESTED|BLOCKED`), engine liveness callback, and package-data asset resolver.

---

## 1. Complete Route & Auth Matrix (`server/gateway.py`)

`server/gateway.py` is the **only** product HTTP/WebSocket server. `server/telemetry_bridge.py` is deprecated as a server entry point; its needed dashboard/KPI/hardware/run-recording code moves into `server/dashboard_api.py` (owned by `@dashboard`) and mounts onto the gateway.

### Global Pre-Route Guards
1. **Host validation** (`security.check_host`): every HTTP request AND WebSocket handshake checks `Host` against `allowed_hosts`. Missing/invalid `Host` → HTTP `403` JSON `{"error": "Invalid Host header"}` (WS: reject before `accept()` / close `4403`).
2. **Origin validation** (`security.check_origin`): if `Origin` is present and non-empty, it must match `allowed_origins` (never wildcard `*`). Disallowed `Origin` → HTTP `403` JSON `{"error": "Disallowed Origin header"}` (WS: reject before `accept()` / close `4403`). Allowed `Origin` echoes `Access-Control-Allow-Origin: <origin>` and `Vary: Origin`.
3. **CORS preflight (`OPTIONS`)**: allowed `Origin` returns `204` with echoed origin, `Vary: Origin`, and allowed methods/headers; disallowed `Origin` returns `403`.
4. **Auth extraction**: `Authorization: Bearer <token>` or `X-Api-Key: <token>`, compared with `hmac.compare_digest` against `LEANLLM_GATEWAY_TOKEN` / `security.gateway_token`.
5. **Non-loopback bind invariant**: binding to any non-loopback address fails startup unless a non-empty gateway token is configured (`validate_bind_config`). On a non-loopback bind, **every** HTTP route (including static assets, `/health`, dashboard GETs) and WS handshake requires the gateway token (`401` if missing/invalid).
6. **Loopback bind invariant**: read-only GETs and static assets listed below may be open on loopback; **every** state-changing route (`POST`) and **every** `/v1/*` route requires the gateway token (`401` without it).
7. **Zero unauthenticated engine-key forwarding**: the gateway MUST NEVER attach `engine_api_key` to an outbound upstream request on behalf of an unauthenticated caller, and MUST NEVER include `engine_api_key`, `gateway_token`, or raw auth headers in any response body, header, WS message, or log.
8. **Deprecated route**: legacy `GET /cockpit` is NOT mounted on the v0.1.0 gateway (returns `404`).

### Route Matrix

| Method | Path | Owner | Loopback Auth | Non-Loopback Auth | Primary / Error Status Codes |
|---|---|---|---|---|---|
| `GET` | `/` | `gateway` | Open (read-only) | Token required (`401`) | `200` (`text/html`), `401`, `403`, `404` (only if asset missing) |
| `GET` | `/styles.css` | `gateway` | Open (read-only) | Token required (`401`) | `200` (`text/css`), `401`, `403`, `404` |
| `GET` | `/app.js` | `gateway` | Open (read-only) | Token required (`401`) | `200` (`application/javascript`), `401`, `403`, `404` |
| `GET` | `/assets/fonts/{filename:path}` | `gateway` | Open (read-only) | Token required (`401`) | `200` (`font/woff2`, immutable cache header), `401`, `403` (path traversal / invalid Host/Origin), `404` (missing or non-`.woff2`) |
| `GET` | `/health` | `gateway` | Open (read-only; **never sends or exposes engine key**) | Token required (`401`; **never exposes engine key**) | `200` (gateway up & engine healthy/alive), `401` (non-loopback bind only), `403`, `503` (engine dead or upstream unreachable/non-200) |
| `GET` | `/props` | `gateway` | Open (read-only cached/safe metadata; **never sends engine key**) | Token required (`401`) | `200` (`n_ctx`, `total_slots`, `model_alias`, `context_limit_source`), `401`, `403`, `404` (backend does not support `/props`), `502` JSON (backend unreachable), `503` (engine not ready) |
| `GET` | `/api/adapter` | `gateway` | Open (read-only; uses cached discovery or unauthenticated safe probe) | Token required (`401`) | `200`, `401`, `403` |
| `GET` | `/api/metrics/live` | `gateway` | Open (read-only) | Token required (`401`) | `200`, `401`, `403` |
| `GET` | `/api/kpis` | `dashboard` | Open (read-only; **must NOT mutate global `slo`/`rate` state**) | Token required (`401`) | `200`, `400` (invalid `slo`/`rate`), `401`, `403` |
| `GET` | `/api/runs` | `dashboard` | Open (read-only) | Token required (`401`) | `200`, `401`, `403` |
| `GET` | `/api/runs/{run_id}` | `dashboard` | Open (read-only) | Token required (`401`) | `200`, `401`, `403`, `404` |
| `POST` | `/api/runs/start` | `dashboard` | **Token required (`401`)** | Token required (`401`) | `200`, `400` (invalid JSON/body), `401`, `403` |
| `POST` | `/api/runs/{run_id}/finish` | `dashboard` | **Token required (`401`)** | Token required (`401`) | `200`, `400`, `401`, `403`, `404` |
| `POST` | `/api/runs/{run_id}/grade` | `dashboard` | **Token required (`401`)** | Token required (`401`) | `200`, `400`, `401`, `403`, `404` |
| `GET` | `/api/recent_runs` | `dashboard` | Open (read-only) | Token required (`401`) | `200`, `400` (invalid `limit`), `401`, `403` |
| `GET` | `/api/compare` | `dashboard` | Open (read-only; requires `?a=&b=`) | Token required (`401`) | `200`, `400`/`422` (missing params), `401`, `403`, `404` |
| `GET` | `/api/hardware` | `dashboard` | Open (read-only) | Token required (`401`) | `200`, `401`, `403` |
| `GET` | `/api/hardware/history` | `dashboard` | Open (read-only) | Token required (`401`) | `200`, `400`, `401`, `403` |
| `GET` | `/api/engine/metrics` | `dashboard` | Open (read-only; returns cached/parsed numeric counters only — **never triggers unauthenticated engine-key send**) | Token required (`401`) | `200`, `401`, `403`, `502` JSON, `503` (engine offline) |
| `GET` | `/api/offload` | `dashboard` | Open (read-only) | Token required (`401`) | `200`, `401`, `403` |
| `GET` | `/api/engine_config` | `dashboard` | Open (read-only; sanitized, no keys/personal paths) | Token required (`401`) | `200`, `401`, `403` |
| `POST` | `/api/engine_config` | `dashboard` | **Token required (`401`)** | Token required (`401`) | `200`, `400`, `401`, `403` |
| `GET` | `/api/active_engine` | `dashboard` | Open (read-only) | Token required (`401`) | `200`, `401`, `403` |
| `POST` | `/api/active_engine` | `dashboard` | **Token required (`401`)** | Token required (`401`) | `200`, `400` (unsupported engine), `401`, `403` |
| `GET` | `/api/sync_rate` | `dashboard` | Open (read-only) | Token required (`401`) | `200`, `401`, `403` |
| `POST` | `/api/sync_rate` | `dashboard` | **Token required (`401`)** | Token required (`401`) | `200`, `400` (invalid Hz/mode), `401`, `403` |
| `GET` | `/api/events` | `dashboard` | Open (read-only SSE; **redacted, zero prompt text**) | Token required (`401`) | `200` (`text/event-stream`), `401`, `403` |
| `WS` | `/ws/telemetry` | `dashboard` | Handshake open for read-only stream & `ping`; **mutating commands (`set_hz`, `set_engine`, `set_slo`, `set_rate`) require `auth` frame token** | **Token required at handshake** (reject before accept / close `4401`) | Accepted WS, `401`/`4401` (unauth), `403`/`4403` (bad Host/Origin) |
| `GET` | `/v1/models` | `gateway` | **Token required (`401`)** | Token required (`401`) | Upstream status passthrough (`200`, `401`, `429` + `Retry-After`, `5xx`), `400`, `401`, `403`, `502` JSON, `503` |
| `POST` | `/v1/chat/completions` | `gateway` | **Token required (`401`)** | Token required (`401`) | Upstream status passthrough (`200`, `400`, `429` + `Retry-After`, `5xx`), `400` (bad JSON or context overflow), `401`, `403`, `502` JSON, `503` |
| `GET` | `/api/tags` | `gateway` | Ollama-only (`404` otherwise); loopback client IP open (adds **NO** credentials) | **Always `403`** for non-loopback client IP; token + loopback IP required on non-loopback bind | `200`, `401`, `403`, `404`, `429` + `Retry-After`, `502` JSON, `503` |
| `GET` | `/api/ps` | `gateway` | Ollama-only (`404` otherwise); loopback client IP open (adds **NO** credentials) | **Always `403`** for non-loopback client IP; token + loopback IP required on non-loopback bind | `200`, `401`, `403`, `404`, `429` + `Retry-After`, `502` JSON, `503` |
| `POST` | `/api/chat` | `gateway` | Ollama-only (`404` otherwise); loopback client IP open (adds **NO** credentials; **streams NDJSON by default**) | **Always `403`** for non-loopback client IP; token + loopback IP required on non-loopback bind | `200` (`application/x-ndjson` or `application/json`), `400` (bad JSON / overflow), `401`, `403`, `404`, `429` + `Retry-After`, `502` JSON, `503` |
| `POST` | `/api/generate` | `gateway` | Ollama-only (`404` otherwise); loopback client IP open (adds **NO** credentials; **streams NDJSON by default**) | **Always `403`** for non-loopback client IP; token + loopback IP required on non-loopback bind | `200` (`application/x-ndjson` or `application/json`), `400` (bad JSON / overflow), `401`, `403`, `404`, `429` + `Retry-After`, `502` JSON, `503` |

**Other control/admin/compaction/recording routes:** No unauthenticated admin, shutdown, prompt-dump, recording-toggle, or compaction-override HTTP endpoints exist in v0.1.0. Compaction is opt-in at gateway construction (`allow_compaction=True`). If any future state-changing control route is added, it MUST enforce `require_auth` on both loopback and non-loopback binds.

### `/health` Secret-Leak & Engine-Death Rules
1. An unauthenticated `GET /health` request MUST **NOT** attach `Authorization: Bearer <engine_api_key>` to its upstream probe.
2. In `managed` mode, `@runtime` provides an `engine_status_provider` returning subprocess liveness (`engine_alive`, `engine_exit_code`). An unauthenticated probe hits `adapter.health_path()` with **no auth header**:
   - If `engine_alive` is `False` → return HTTP `503` with `ok: false`, `engine_alive: false`, `engine_exit_code: <int>`, `error: "managed engine exited"`.
   - If upstream `/health` returns `401` to the unauthenticated probe and `engine_alive` is `True` (or `None` in `attach` mode) → report `upstream_status: 401`, `upstream_auth_required: true`, `ok: true` (managed live process) or `ok: false` with `reason: "upstream requires authentication; pass gateway token for authenticated health probe"` (attach mode — wait: if caller provides a valid gateway token on `GET /health`, the gateway MAY probe upstream `/health` using `adapter.upstream_headers()` and return the real upstream `200`/`503` status).
3. Exception strings returned in `error` MUST be sanitized (type + safe short reason; strip Bearer tokens, URLs with userinfo, and header dicts).
4. Response headers and body MUST NEVER contain `engine_api_key` or `gateway_token`.

### Caller Impact Notes for W2
- **`app.js` (`@dashboard`)**: every URL `app.js` calls (`/api/kpis`, `/api/runs`, `/api/compare`, `/api/recent_runs`, `/api/sync_rate`, `/ws/telemetry`, plus static assets) is mounted on `server/gateway.py` — zero 404s. Because `POST /api/sync_rate` and WS mutating commands require the gateway token, `app.js` must handle `401` gracefully (prompt for token stored in memory/`sessionStorage`, never in URL query strings or hardcoded) and pass `{"cmd": "auth", "token": "..."}` before sending mutating WS frames.
- **`scripts/bench_runner.py` & `scripts/run_soak_2h.py` (`@harness`)**: must target `leanllm run` / `server/gateway.py` (never `server/telemetry_bridge.py`) and send `Authorization: Bearer <LEANLLM_GATEWAY_TOKEN>` on `POST /api/runs/start`, `POST /api/runs/{run_id}/grade`, `POST /api/runs/{run_id}/finish`, and `/v1/chat/completions`.

---

## 2. Dashboard Router Mount Interface (`server/dashboard_api.py`)

To eliminate merge conflicts in W2, `@dashboard` creates `server/dashboard_api.py` exporting a single FastAPI `APIRouter` factory and dependency contract. `@gateway` mounts it with `app.include_router(router)` at prefix `""`.

### Ownership Split (Disjoint Files & Paths)
- **`@gateway` owns routes**: `/`, `/styles.css`, `/app.js`, `/assets/fonts/{filename:path}`, `/health`, `/props`, `/api/adapter`, `/api/metrics/live`, `/v1/models`, `/v1/chat/completions`, `/api/tags`, `/api/ps`, `/api/chat`, `/api/generate`.
- **`@dashboard` owns routes**: `/api/kpis`, `/api/runs`, `/api/runs/{run_id}`, `/api/runs/start`, `/api/runs/{run_id}/finish`, `/api/runs/{run_id}/grade`, `/api/recent_runs`, `/api/compare`, `/api/hardware`, `/api/hardware/history`, `/api/engine/metrics`, `/api/offload`, `/api/engine_config`, `/api/active_engine`, `/api/sync_rate`, `/api/events`, `/ws/telemetry`.
- Zero overlapping route paths.

### Exact Interface Contract

```python
# Defined in server/dashboard_api.py (owned by @dashboard)
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Protocol
from fastapi import APIRouter, Request, WebSocket
import httpx

class TelemetryStore(Protocol):
    def latest_hardware(self) -> dict[str, Any]: ...
    def hardware_history(self, limit: int) -> list[dict[str, Any]]: ...
    def sync_info(self) -> dict[str, Any]: ...
    def set_sync_mode(self, mode: str) -> dict[str, Any]: ...
    def record_turn(self, event: dict[str, Any], *, run_id: str | None = None) -> None: ...
    def publish_event(self, event: dict[str, Any]) -> None: ...
    def last_turn(self) -> dict[str, Any] | None: ...
    def get_active_run_id(self) -> str | None: ...
    def start_sampler(self) -> None: ...
    def stop_sampler(self) -> None: ...

@dataclass(frozen=True)
class DashboardDeps:
    store: TelemetryStore
    # Returns gateway backend descriptor + live guard/engine state (Section 5 `/health` fields)
    get_backend_info: Callable[[], dict[str, Any]]
    # Returns active 16-hex SHA-256 config_hash from @runtime profile, or None if unconfigured
    get_config_hash: Callable[[], str | None]
    # FastAPI dependency enforcing gateway token (raises HTTPException 401 on failure)
    require_auth: Callable[[Request], None]
    # Called on non-loopback bind before accepting HTTP read-only GETs (no-op on loopback bind)
    require_read_auth: Callable[[Request], None]
    # Validates WS Host, Origin, and (on non-loopback bind) handshake token before accept()
    # Returns (ok, close_code, reason)
    authorize_ws_handshake: Callable[[WebSocket], Awaitable[tuple[bool, int, str]]]
    # Validates token for mutating WS commands (set_hz, set_engine, set_slo, set_rate)
    verify_ws_token: Callable[[str | None], bool]
    # Pooled HTTP client owned by gateway lifespan (never closed by dashboard router)
    http_client: httpx.AsyncClient
    # Returns safe cached Prometheus/engine numeric metrics snapshot (or {"status": "offline", "reason": ...})
    get_engine_metrics: Callable[[], Awaitable[dict[str, Any]]]
    # Optional hook: whether prompt content logging is explicitly opted in (default False)
    log_prompt_content: bool = False

def create_dashboard_router(deps: DashboardDeps) -> APIRouter:
    ...
```

### Mount & Lifespan Rules in `server/gateway.py`
1. `create_gateway_app(...)` accepts optional keyword arguments:
   - `dashboard_router_factory: Callable[[DashboardDeps], APIRouter] | None = None` (defaults to lazy-importing `server.dashboard_api.create_dashboard_router` when present; tests that omit dashboard deps still work cleanly).
   - `telemetry_store: TelemetryStore | None = None`
   - `config_hash: str | None = None`
   - `engine_status_provider: Callable[[], dict[str, Any]] | None = None` (from `@runtime`: `{"engine_alive": bool, "engine_exit_code": int | None, "pid": int | None}`).
   - `static_dir: Path | None = None` (optional package-data asset directory hook from `@runtime`; defaults to `REPO_ROOT`).
2. `create_gateway_app` calls `deps.store.start_sampler()` on lifespan enter and `deps.store.stop_sampler()` on lifespan exit (only if it owns the store), and closes `http_client` only if `owns_client` is `True`.
3. `server/gateway.py` pushes redacted lifecycle events via `store.record_turn(record, run_id=run_id)` and `store.publish_event(evt)`:
   - Event types: `turn_start`, `turn_delta`, `turn_tool_call`, `turn_done`, `turn_error`, `turn_cancelled`, `compaction`.
   - `turn_start` and `turn_delta` MUST omit prompt/content text when `security.log_prompt_content` is `False` (default). Only structural counters (`turn_id`, `run_id`, `engine`, `stream`, `content_chars_delta`, `tool_calls_count`) are emitted by default.
4. `app.state.turn_log` and `app.state.compaction_log` remain available for existing gateway unit tests and `/api/metrics/live`.
5. Note on `GET /api/kpis`: accepts `?slo=&rate=&run_id=` as pure per-request overrides without mutating global server defaults. Mutating defaults happens only via authenticated WS commands (`set_slo`, `set_rate`).

---

## 3. Proxy, Streaming & Error Contract (D4, D5, D9, D16, D17)

### 3.1 URL Normalization (D16)
Add a single helper `normalize_base_url(base_url: str) -> str` in `server/adapters.py`:
- Strip whitespace and trailing `/`.
- If the URL path ends strictly with `/v1` (case-sensitive path segment, e.g. `http://host:8000/v1` or `https://host/proxy/v1`), strip the trailing `/v1` once so `adapter.base_url` is always the root prefix before `/v1/*` and `/api/*`.
- Examples:
  - `http://127.0.0.1:8000` → `http://127.0.0.1:8000` → `POST /v1/chat/completions`, `GET /v1/models`
  - `http://127.0.0.1:8000/v1` → `http://127.0.0.1:8000` → `POST /v1/chat/completions`, `GET /v1/models`
  - `https://example.invalid/kaggle/v1/` → `https://example.invalid/kaggle` → `https://example.invalid/kaggle/v1/chat/completions`
  - Path prefix without `/v1` (e.g. `https://example.invalid/api-proxy`) is preserved verbatim → `https://example.invalid/api-proxy/v1/chat/completions`.
- Preserves scheme, host, port, and any non-`/v1` base prefix.

### 3.2 Timeouts & Upstream Connection Errors (D17)
- Default `httpx.AsyncClient` timeout created by `server/gateway.py`:
  - `connect=10.0`, `read=600.0`, `write=60.0`, `pool=10.0` (600 s non-stream read timeout so long 28K+ prefills never cut off at 120 s).
- On upstream unreachable (`httpx.ConnectError`, `httpx.ConnectTimeout`, `httpx.PoolTimeout`, `OSError`): return HTTP **`502`** JSON:
  ```json
  {
    "error": {
      "code": "upstream_unreachable",
      "message": "Backend '<backend_type>' is unreachable.",
      "type": "bad_gateway",
      "backend_type": "<backend_type>"
    }
  }
  ```
- On upstream read/write timeout (`httpx.ReadTimeout`, `httpx.WriteTimeout`): return HTTP **`504`** (or **`502`** if header not sent — standardized to **`502`** JSON with `"code": "upstream_timeout"` so callers expecting `502` JSON handle both consistently; document timeout seconds in message without leaking keys/URLs with userinfo).
- On managed engine already dead before proxying: return HTTP **`503`** JSON `{"error": {"code": "engine_dead", "message": "Managed engine process has exited.", "exit_code": <int|null>}}`.
- Non-streaming error responses never include raw tracebacks, engine keys, or prompt text.

### 3.3 Open-Before-200 Status & Header Passthrough (D4)
Applies to **all** proxied routes (`/v1/chat/completions`, `/v1/models`, `/api/chat`, `/api/generate`, `/api/tags`, `/api/ps`):
1. Open the upstream request via `client.build_request(...)` + `await client.send(req, stream=True)` **before** constructing the `StreamingResponse` (do NOT open upstream inside the generator).
2. If `upstream.status_code != 200` (e.g. `400`, `401`, `404`, `429`, `500`, `502`, `503`):
   - Read the upstream error body (`await upstream.aread()`), close the upstream stream (`await upstream.aclose()`).
   - Return a `Response` with the **exact upstream `status_code`** (e.g. `429` stays `429`, never `200`).
   - Pass through safe headers case-insensitively: `content-type`, `retry-after`, `x-ratelimit-limit-requests`, `x-ratelimit-limit-tokens`, `x-ratelimit-remaining-requests`, `x-ratelimit-remaining-tokens`, `x-ratelimit-reset-requests`, `x-ratelimit-reset-tokens`. Never pass through `set-cookie`, `www-authenticate` containing credentials, or hop-by-hop headers.
   - Record a turn log entry with `status: "error"`, exact `status_code`, and `retry_after` (if present).
3. On `200` streaming response:
   - Pass through `content-type` (`text/event-stream` for OpenAI SSE; `application/x-ndjson` for Ollama NDJSON) and `Cache-Control: no-cache`, `X-Accel-Buffering: no`.
   - Always close `upstream` inside `try ... finally` in the generator (including on client disconnect / `asyncio.CancelledError`).

### 3.4 Incremental SSE & NDJSON Parsers (D5, D9)
- **UTF-8 boundary safety**: decode incoming bytes using `codecs.getincrementaldecoder("utf-8")(errors="replace")`, NEVER per-chunk `chunk.decode("utf-8")`.
- **Split-line safety**: maintain a line buffer (`buf += decoder.decode(chunk, final=False)`). Split on `\r\n` or `\n`; keep the incomplete trailing fragment in `buf` until the next chunk arrives. At EOF, flush `decoder.decode(b"", final=True)` and process any non-empty remainder.
- **SSE parser (`/v1/chat/completions`, `stream=True`)**:
  - Accumulate `data:` field lines per SSE event (handle both `data: {...}` and `data:{...}` without space; ignore `:` comment keepalives and non-`data` lines without disturbing timing).
  - Dispatch event on blank line (or EOF if buffered `data:` remains). Stop parsing payload on `[DONE]`, still forwarding raw upstream bytes unmodified to the client.
  - Parse JSON defensively; malformed JSON increments `parse_error_count` without crashing the stream.
- **NDJSON parser (Ollama `/api/chat`, `/api/generate`)**:
  - Default `stream` is **`True`** when `"stream"` is absent from the request JSON (matching Ollama native API).
  - When `stream` is `False`, read full JSON response normally (non-streaming path with header passthrough).
  - When `stream` is `True`, return `StreamingResponse` with `media_type="application/x-ndjson"`, forwarding raw bytes unmodified while incrementally parsing each complete JSON line to capture TTFT, ITL, `done`, `done_reason`, `prompt_eval_count`, `eval_count`, `prompt_eval_duration`, `eval_duration`, and `prompt_eval_cached_count`.
  - Upstream non-200 on `/api/chat` or `/api/generate` still obeys Open-Before-200 (Section 3.3).

### 3.5 Exact Timing Definitions: TTFT & ITL (D9)
- **`t0`**: `time.perf_counter()` immediately before sending the upstream request.
- **First meaningful token event (`first_token_ts`)**: timestamp of the **first** parsed event that carries non-empty user-visible or model output:
  - OpenAI SSE (`/v1/chat/completions`): `delta.content` is a non-empty `str`, **OR** `delta.reasoning_content` / `delta.reasoning` is a non-empty `str`, **OR** `delta.tool_calls` is a non-empty list with at least one entry carrying a non-empty `function.name` or non-empty `function.arguments` (or `id`).
  - **Explicitly excluded** from triggering TTFT: HTTP response headers, blank/comment SSE keepalives, role-only deltas (`{"role": "assistant"}` with no content/reasoning/tool_calls), empty strings `""`, empty `tool_calls: []`, usage-only trailing chunks, or `[DONE]`.
  - Ollama NDJSON (`/api/chat`): `message.content` non-empty `str`, **OR** `message.thinking` non-empty `str`, **OR** `message.tool_calls` non-empty list.
  - Ollama NDJSON (`/api/generate`): `response` non-empty `str` **OR** `thinking` non-empty `str`.
- **`ttft_ms`**: `round((first_token_ts - t0) * 1000.0, 3)` if `first_token_ts` occurred; otherwise `None` (with reason `"No content, reasoning, or tool-call event received"` — never fake `0` or first-byte time).
- **Inter-Token Latency (`itl_samples_ms`, `itl_ms`)**:
  - Track `event_ts` ONLY for subsequent meaningful output events (same predicate as TTFT above).
  - Append `(event_ts - prev_token_ts) * 1000.0` to `itl_samples_ms`.
  - `itl_ms` (summary mean) = `round(sum(itl_samples_ms) / len(itl_samples_ms), 3)` when non-empty, else `None` (`reason: "Fewer than 2 content/reasoning/tool-call events"`).
  - Note: chunk gaps between empty/role/usage/keepalive frames MUST NOT enter `itl_samples_ms`.
- **`total_ms`**: `round((t_end - t0) * 1000.0, 3)` when turn finishes, errors, or cancels.
- **`gen_ms`**: `round((t_end - first_token_ts) * 1000.0, 3)` if `first_token_ts` occurred, else `None`.
- **`streaming_bytes_passthrough`**: raw bytes from upstream are forwarded unmodified; no re-serialization of SSE/NDJSON chunks.

### 3.6 Streaming Tool-Call Assembly, `finish_reason` & Truncation (D9)
- Maintain `tool_call_map: dict[int, dict[str, Any]]` keyed by `tc.get("index", 0)`.
- Across all SSE chunks:
  - Merge `id` and `type` if present and non-empty.
  - Concatenate `function.name` (set if non-empty; append only if incremental chunking observed — overwrite if identical repeat, else append) and **append** `function.arguments` strings in arrival order (`buf += delta_args`).
  - For Ollama NDJSON `/api/chat`, collect complete `message.tool_calls` objects.
- Track `finish_reason` from `choice.finish_reason` (OpenAI SSE) or `done_reason` (Ollama NDJSON) whenever non-null.
- After stream ends (or completes non-stream), run `inspect_chat_response_reliability` over the assembled message (`{"choices": [{"finish_reason": finish_reason, "message": {"content": ..., "reasoning_content": ..., "tool_calls": assembled_list}}]}`):
  - `truncated`: `True` iff `finish_reason == "length"` (or `done_reason == "length"`, or stream ended with content/reasoning started and no `finish_reason`/`[DONE]`/`done:true` — mark `truncation_reason: "incomplete_stream"`).
  - `tool_calls_total`: count of assembled tool calls.
  - `invalid_tool_call_json`: `True` if any assembled tool call's `function.arguments` fails `json.loads` or does not decode to a JSON `dict` (object).
  - `invalid_tool_calls`: list of `{"index", "name", "reason"}`.
  - Update `app.state.last_reliability` on **both** non-streaming and streaming paths.
- Record **zero** mutations to streaming responses; no automatic retries on streaming.

### 3.7 Cancelled, Disconnected & Failed Turn Logging (D9)
- Wrap streaming body consumption in `try ... except asyncio.CancelledError ... except Exception ... finally`:
  - Normal completion → `turn_status = "ok"`, `status_code = 200`.
  - Upstream non-200 → `turn_status = "error"`, `status_code = upstream.status_code`, `error_code = "upstream_http_error"`, `retry_after` recorded if present.
  - Client disconnect (`CancelledError` or `GeneratorExit`) → `turn_status = "cancelled"`, `status_code = 499` (internal log sentinel), `error_code = "client_disconnected"`, re-raise `CancelledError`.
  - Upstream read failure / mid-stream exception → `turn_status = "error"`, `error_code = "stream_error"`, `error_detail = <sanitized error type>`.
  - Context guard rejection → `turn_status = "rejected"`, `status_code = 400`, `error_code = "context_limit_exceeded"`.
  - Every branch writes exactly one redacted turn record to `app.state.turn_log` and `store.record_turn(...)` inside `finally`.
- **Prompt privacy default**: when `security.log_prompt_content` is `False` (default), `redact_turn_for_log` strips `prompt`, `messages`, `content`, `reply`, `assistant_text`, `reasoning_content`, `tools`, and `arguments` to `"<redacted>"`. Only counts/lengths (`content_chars`, `reasoning_chars`, `tool_calls_total`) and metadata are logged.

---

## 4. Context Guard & Compaction Contract (D6, D15)

### 4.1 Enabled by Default & Zero Mutation on Normal Requests
- Context guard is **ON by default** on `POST /v1/chat/completions` (and `POST /api/chat`, `POST /api/generate` when Ollama context length is known).
- **Byte-for-byte passthrough invariant**: when a request passes the context guard (`action` is `"allow"` or `"warn"`, or limit is unknown), the gateway forwards `raw_body` **byte-for-byte** without re-serializing JSON, adding fields, or altering `messages`, `tools`, or sampling parameters.
- `x_prompt_tokens` is NO longer required (ignored unless explicitly running unit tests via a dedicated internal parameter; production requests always count the real `messages` + `tools` payload).

### 4.2 Limit Discovery (D15)
Never assume `4096`. Never query Ollama `/api/show` with model name `"default"`.

| Backend | Discovery Order | Source Label (`context_limit_source`) | W3 Live Verification Item |
|---|---|---|---|
| Explicit CLI/constructor override (`context_limit_override > 0`) | 1st (wins when set) | `"override"` | N/A |
| `llamacpp` | `GET /props` → `default_generation_settings.n_ctx` (positive `int`) | `"llamacpp_props"` | **Verify on llama.cpp b13604** (exact `/props` schema + auth behavior when `--api-key-file` is set) |
| `ollama` | 1st: `GET /api/ps` → match requested `model` entry → `context_length` (positive `int`) | `"ollama_api_ps"` | **Verify on Ollama 0.40.2** (exact `/api/ps` JSON field `context_length` when `OLLAMA_CONTEXT_LENGTH` is set vs unset) |
| `ollama` (fallback if model not yet loaded in `/api/ps`) | 2nd: `POST /api/show` with the **actual requested model name** (or first name from `GET /api/tags` during doctor/info; **never `"default"`**) → parse explicit `num_ctx` in `parameters` or `model_info["*.context_length"]` ONLY if explicitly present | `"ollama_api_show"` | **Verify on Ollama 0.40.2** whether `num_ctx` / `model_info` reflects `OLLAMA_CONTEXT_LENGTH` |
| `openai` (or any backend where above return nothing/error) | Unknown | `"unknown"` (`context_limit = None`, `context_limit_known = False`, `reason = "..."`) | Verify on fake vLLM / Kaggle OpenAI stubs |

- Cache discovered limits per `(backend_type, model)` briefly (e.g. 10–30 s TTL; invalidate on backend switch or engine restart) so discovery does not add latency to every turn.
- If `context_limit` cannot be determined: return `context_limit: null`, `context_limit_display: "N/A"`, `context_limit_known: false`, `reason: "<why>"`. Do NOT reject blindly and do NOT fabricate `4096`.
- Note on Ollama 4K check: `check_ollama_context_length` reports `is_default_4k = True` **only** when a real discovered `context_length` (from `/api/ps` or explicit `num_ctx` in `/api/show`) is `<= 4096`. When absent, `context_length = None`, `is_default_4k = None`, `reason = "Ollama did not report context_length; load model or check /api/ps"`.

### 4.3 Real Token Counting for `messages` + `tools` (D6)
Count **both** `messages` (including system, tool calls, tool results, reasoning if present) **and** `tools` schema definitions:

| Backend | Method | `count_method` | `estimated` | W3 Live Verification Item |
|---|---|---|---|---|
| `llamacpp` | 1st: `POST /apply-template` with `{"messages": ..., "tools": ...}` → `prompt` string → `POST /tokenize` with `{"content": prompt, "add_special": true}` → `len(tokens)` | `"llamacpp_apply_template_tokenize"` | `false` | **Verify on llama.cpp b13604** (whether `/apply-template` accepts `tools` field, response key `prompt`, and auth requirement) |
| `llamacpp` (fallback if `/apply-template` fails/404) | `POST /tokenize` on canonical rendered `messages` + `tools` JSON | `"llamacpp_tokenize_fallback"` | `true` | Verify on b13604 |
| `ollama` / `openai` / fallback when tokenizer endpoint unavailable | Deterministic conservative local heuristic over serialized `messages` + `tools` (`ceil(utf8_bytes / 4)` + small per-message framing overhead) | `"estimated_bytes_div_4"` | `true` | Label clearly in guard result, turn log, and 400 error body |

- Wait: **only** send `adapter.upstream_headers()` to llama.cpp `/apply-template` / `/tokenize` from authenticated `/v1/*` requests (never from unauthenticated GET routes like `/health` or `/api/adapter`).
- When a `400` overflow occurs due to an **estimated** count, explicitly include `"estimated": true` and `"count_method"` in the error JSON so the caller knows whether the count was exact or estimated.

### 4.4 `max_tokens` Reservation & Thresholds
- Extract `reserved_output_tokens`:
  - OpenAI `/v1/chat/completions`: `max_completion_tokens` if positive `int`, else `max_tokens` if positive `int`, else `0` (record `max_tokens_specified: false`).
  - Ollama `/api/chat` / `/api/generate`: `options.num_predict` if positive `int`, else `0`.
- `effective_required_tokens = prompt_tokens + reserved_output_tokens`.
- Compare `effective_required_tokens` against `context_limit`:
  - If `context_limit` is `None`: `action = "allow"`, `limit_known = False`, warning explains limit is unknown.
  - If `effective_required_tokens <= context_limit` and `effective_required_tokens < int(context_limit * warn_ratio)` (default `0.80`): `action = "allow"`. Forward `raw_body` **byte-for-byte**.
  - If `effective_required_tokens <= context_limit` and `>= int(context_limit * warn_ratio)`: `action = "warn"`. Forward `raw_body` **byte-for-byte**; attach warning header/log.
  - If `effective_required_tokens > context_limit`:
    - When `allow_compaction` is `False` (default): `action = "reject"`. Return HTTP **`400`** JSON **before** sending chat request to upstream engine:
      ```json
      {
        "error": {
          "code": "context_limit_exceeded",
          "message": "Prompt (34120 tokens) + max_tokens (512) = 34632 exceeds backend context limit (32768 tokens). Refusing silent trimming; shorten input or enable opt-in compaction.",
          "guard": {
            "ok": false,
            "action": "reject",
            "prompt_tokens": 34120,
            "reserved_output_tokens": 512,
            "effective_required_tokens": 34632,
            "context_limit": 32768,
            "context_limit_known": true,
            "context_limit_source": "llamacpp_props",
            "count_method": "llamacpp_apply_template_tokenize",
            "estimated": false,
            "utilization_pct": 105.69,
            "reason": null
          }
        }
      }
      ```
    - When `allow_compaction` is `True`: run opt-in compaction (Section 4.5).

### 4.5 Opt-In Compaction Rules (D6)
When `allow_compaction=True` and `effective_required_tokens > context_limit`:
1. **Preserve**:
   - **ALL** `role: "system"` messages (not just `msgs[0]`).
   - **ALL** pinned messages: any message with `"pinned": true` / `metadata.pinned == True`, OR containing an explicit pin marker (`[PIN]`, `PIN_` key-value tokens as in G6 `PIN_G6=...`, configurable regex).
   - **Atomic tool-call/result pairs**: group each `role: "assistant"` message carrying non-empty `tool_calls` together with all following `role: "tool"` messages matching those `tool_call_id`s into one indivisible unit. Never drop half of a pair or leave an orphaned `role: "tool"` message.
2. **Drop oldest unpinned, non-system conversational units first** until keeping the preserved set + newest conversational units fits (with a single compact summary system message noting how many messages were dropped), keeping at least the most recent user message/turn if possible.
3. **Recheck after compaction**: recount the compacted `messages` + `tools` using the **same** token counter (Section 4.3) and add `reserved_output_tokens`.
   - If the compacted payload **still** exceeds `context_limit` → return HTTP **`400`** (`code: "context_limit_exceeded_after_compaction"`) with before/after counts. Never forward an oversized compacted prompt.
4. **Log only a real change**: append to `app.state.compaction_log` (and emit `compaction` event) **only** if `dropped_count > 0` AND `compacted_prompt_tokens < original_prompt_tokens`. Record `{ts, original_prompt_tokens, compacted_prompt_tokens, reserved_output_tokens, context_limit, dropped_messages, preserved_pinned_count, count_method, estimated, reason}` — zero prompt text logged by default.
5. **Preserve original fields**: keep `tools`, `tool_choice`, sampling params, `model`, `stream`, etc. intact; only replace `messages` in the forwarded payload.

---

## 5. Metrics & Telemetry Event Schema

### 5.1 Shared Invariants (Aligned with `@runtime`)
- **Status enum (strict)**: `PASS`, `FAIL`, `INCOMPLETE`, `UNTESTED`, `BLOCKED`.
- **Missing values**:
  - In numeric metric wrappers (`MetricValue.to_dict()`): `{"value": null, "display": "N/A", "available": false, "reason": "<explicit non-empty reason>", "estimated": <bool>}`.
  - In flat display/evidence fields: `"N/A"` with companion `"reason"` field (never `0`, never guessed).
- **`config_hash`**: 16-char lowercase hex SHA-256 prefix matching `leanllm/freeze.py:25-27` (`sha256(canonical_sorted_json).hexdigest()[:16]`), or `null` / `"N/A"` + `reason` when running unconfigured.
- **`run_id`**: matches `server/metrics_core.py:make_run_id` (`YYYYMMDDTHHMMSSZ-<slug>`), supplied via `X-LeanLLM-Run-Id` header or active run from `store.get_active_run_id()`.
- **No prompt logging by default**: `log_prompt_content` defaults to `False` everywhere (turn log, JSONL, SSE `/api/events`, WS `/ws/telemetry`).

### 5.2 `GET /health` JSON Schema
```json
{
  "ok": true,
  "upstream_status": 200,
  "upstream_auth_required": false,
  "engine_alive": true,
  "engine_exit_code": null,
  "backend_type": "llamacpp",
  "mode": "managed",
  "config_hash": "a1b2c3d4e5f60718",
  "context_limit": 32768,
  "context_limit_display": 32768,
  "context_limit_source": "llamacpp_props",
  "context_limit_known": true,
  "count_method": "llamacpp_apply_template_tokenize",
  "error": null,
  "reason": null,
  "backend": {
    "backend_type": "llamacpp",
    "mode": "managed",
    "base_url": "http://127.0.0.1:8080",
    "is_local": true,
    "capabilities": { "...": "..." }
  }
}
```
- When `context_limit` is unknown: `"context_limit": null`, `"context_limit_display": "N/A"`, `"context_limit_source": "unknown"`, `"context_limit_known": false`, `"reason": "<why>"`.
- In `attach` mode (no supervised child process): `"engine_alive": null`, `"engine_exit_code": null`.
- When managed child process died: HTTP `503`, `"ok": false`, `"engine_alive": false`, `"engine_exit_code": <int>`, `"error": "managed engine exited"`.
- Zero secrets (`engine_api_key`, `gateway_token`, raw headers, raw exception tracebacks) ever appear in `/health`.

### 5.3 Per-Turn JSONL Record Schema
Appended once per completed, errored, rejected, or cancelled request (redacted by default):
```json
{
  "schema_version": 2,
  "ts_utc": "2026-12-25T08:30:00Z",
  "run_id": "20261225T083000Z-g5-session",
  "turn_id": "turn-1798187400000-1",
  "config_hash": "a1b2c3d4e5f60718",
  "backend_type": "llamacpp",
  "route": "/v1/chat/completions",
  "model": "qwen4-35b-a3b",
  "stream": true,
  "turn_status": "ok",
  "status_code": 200,
  "retry_after": null,
  "error_code": null,
  "error_detail": null,
  "ttft_ms": 1002.4,
  "itl_ms": 89.2,
  "itl_samples_ms": [88.1, 90.3],
  "gen_ms": 178.4,
  "total_ms": 1180.8,
  "prompt_tokens": 120,
  "prompt_tokens_count_method": "llamacpp_apply_template_tokenize",
  "prompt_tokens_estimated": false,
  "completion_tokens": 16,
  "cache_n": 96,
  "prompt_n": 24,
  "prefill_tps": 420.5,
  "decode_tps": 18.2,
  "finish_reason": "stop",
  "truncated": false,
  "truncation_reason": null,
  "tool_calls_total": 0,
  "invalid_tool_call_json": false,
  "invalid_tool_calls": [],
  "content_chars": 42,
  "reasoning_chars": 0,
  "compaction_applied": false,
  "context_limit": 32768,
  "context_limit_source": "llamacpp_props",
  "metrics": {
    "ttft_ms": {"value": 1002.4, "display": 1002.4, "available": true, "reason": null, "estimated": false},
    "itl_ms": {"value": 89.2, "display": 89.2, "available": true, "reason": null, "estimated": false},
    "total_ms": {"value": 1180.8, "display": 1180.8, "available": true, "reason": null, "estimated": false},
    "prompt_tokens": {"value": 120, "display": 120, "available": true, "reason": null, "estimated": false},
    "completion_tokens": {"value": 16, "display": 16, "available": true, "reason": null, "estimated": false},
    "prefill_tps": {"value": 420.5, "display": 420.5, "available": true, "reason": null, "estimated": false},
    "decode_tps": {"value": 18.2, "display": 18.2, "available": true, "reason": null, "estimated": false},
    "cached_prompt_tokens": {"value": 96, "display": 96, "available": true, "reason": null, "estimated": false}
  }
}
```
- `turn_status` enum: `"ok" | "error" | "cancelled" | "rejected"`.
- Note: `server/metrics_core.py` consumes flat fields (`ttft_ms`, `itl_samples_ms`, `completion_tokens`, `cache_n`, `prompt_n`, `gen_ms`, `finish_reason`, `truncated`, `tool_parsed`, `task_passed`). Keep `metrics` nested dict alongside flat fields for backward compatibility with `/api/metrics/live`.
- For non-token backends or missing fields: flat field is `null`, and corresponding `metrics.<k>` has `available: false`, `display: "N/A"`, and explicit `reason`.
- `messages`, `prompt`, `content`, `reply`, `reasoning_content`, `tools` are `"<redacted>"` (or omitted) unless `log_prompt_content=True`.

### 5.4 Live KPIs Schema (`GET /api/metrics/live` & `GET /api/kpis`)
- `GET /api/metrics/live` (owned by `@gateway`):
  - Keeps existing keys (`live`, `stale`, `estimates_hidden_by_default`, `backend`, `turns_recorded`, `compactions_recorded`, `last_turn_metrics`, `last_reliability`) and adds:
    - `config_hash` (`str | null`)
    - `backend_type` (`"llamacpp" | "ollama" | "openai"`)
    - `engine_alive` (`bool | null`)
    - `context_limit` (`int | null`), `context_limit_display` (`int | "N/A"`), `context_limit_source` (`str`), `count_method` (`str`)
    - `turns_ok`, `turns_error`, `turns_cancelled`, `turns_rejected` (`int`)
- `GET /api/kpis` (owned by `@dashboard`):
  - Preserves existing 18-tile envelope consumed by `app.js` (`slo_profile`, `slo_ttft_ms`, `slo_itl_ms`, `cost_per_kwh`, `sample_runs`, `engine_online`, `scope`, `task_success`, `offload`, `kpis.<tile_id>`, `timestamp`).
  - Adds top-level: `config_hash`, `backend_type`, `context_limit`, `context_limit_source`, `engine_alive`, `count_method`.
  - Every unavailable tile in `kpis.<tile_id>` carries `value: null`, `tag: "na"`, and non-empty `reason: "..."`.
  - **Purity**: `GET /api/kpis?slo=...&rate=...` MUST NOT mutate server-global defaults.

---

## 6. Defect Findings (`63618fc`) & W2 Fail-First Tests

| Defect | Exact Code Location(s) | Root Cause | W2 Fail-First Test(s) |
|---|---|---|---|
| **D1** | `server/gateway.py:118-209`; `app.js:2023,2083,2096,2271,2287,2316`; `server/telemetry_bridge.py:1671,1676,2454,2608,2646,2659,2665` | Gateway lacks `/api/kpis`, `/api/runs*`, `/api/recent_runs`, `/api/compare`, `/api/sync_rate`, `/ws/telemetry`, and other dashboard routes. | Collect all URLs called by `app.js` via regex/AST and assert none return `404` on `create_gateway_app`; assert `POST /api/sync_rate` and `POST /api/runs/start` return `401` without gateway token and `200` with token; assert `GET /api/kpis` does not mutate global `slo`/`rate`. |
| **D4** | `server/gateway.py:299-304,311-317,355` | `StreamingResponse` opens HTTP `200 text/event-stream` before upstream request is sent; upstream `429`/`500` becomes `200`, drops `Retry-After`, and skips `turn_log`. Non-stream (`:299-304`) also drops `Retry-After`. | Fake backend returning `429` + `Retry-After: 7` and `500` on streaming and non-streaming `/v1/chat/completions`: assert client receives exact `429` + `Retry-After: 7` (and `500`), correct `content-type`, and turn is logged. |
| **D5** | `server/gateway.py:367-409` (lines `378`, `399`) | Ollama `/api/chat` and `/api/generate` always call `r.json()`, returning `500` on Ollama's default `stream: true` NDJSON output. `/api/ps` is missing. | Fake Ollama returning NDJSON when `"stream"` is omitted on `/api/chat` and `/api/generate`: assert `200 application/x-ndjson`, incremental chunks received, metrics extracted, non-200 status + `Retry-After` passed through, and `GET /api/ps` returns `200` on loopback (`403` remote, `404` non-Ollama). |
| **D6** | `server/gateway.py:56,219-254`; `server/adapters.py:95-145`; `leanllm/cli.py:196,265` | Guard is disabled unless `context_limit_override` and non-standard `x_prompt_tokens` are set. No `max_tokens` reservation, no `/apply-template`+`/tokenize`, compaction ignores pinned/tool pairs, never rechecks size, logs even with zero change (`:246`). | Oversized real `messages`+`tools` payload (no `x_prompt_tokens`): assert `400` before reaching upstream chat route; `prompt + max_tokens > limit` returns `400`; normal payload forwarded byte-for-byte; opt-in compaction preserves system + pinned + tool-call/result pair, rechecks size, fails `400` if still oversized, and logs only when real reduction occurred. |
| **D9** | `server/gateway.py:307-355` (lines `320-336`) | TTFT uses first raw network chunk (`first_ts` on role-only/keepalive), ITL uses chunk gaps, `chunk.decode("utf-8", errors="ignore")` (`:325`) breaks split lines/UTF-8, streaming tool-call args and `finish_reason`/truncation aren't assembled or checked, cancelled/failed turns aren't logged. | Role-only SSE chunk at 2 ms + real content at 1000 ms (assert `ttft_ms >= 900`); split SSE line + split 4-byte UTF-8 rune across chunks; tool call split over 5 chunks (assert assembled JSON + `invalid_tool_call_json` check); `finish_reason: "length"` sets `truncated=True`; cancelled client disconnect and upstream mid-stream failure log exactly one redacted turn record. |
| **D15** | `server/gateway.py:169-179` (`174`); `server/adapters.py:205-236` (`222`) | Queries Ollama `/api/show` with literal `"default"`, and defaults `ctx_len = 4096` even when `OLLAMA_CONTEXT_LENGTH` is set. Never queries `/api/ps` `context_length`. | Fake Ollama with `/api/ps` returning `context_length: 32768` (no `num_ctx` in `/api/show`): assert discovered limit is `32768` (`ollama_api_ps`), never `4096`, and `/api/show` is never called with `"default"`. Fake Ollama with neither: assert `context_limit is None` (`"N/A"` + `reason`). |
| **D16** | `server/adapters.py:245,270-274` | `base_url.rstrip("/")` leaves trailing `/v1`, producing `/v1/v1/models` and `/v1/v1/chat/completions` (`404`). | Attach fake OpenAI backend with `base_url="http://127.0.0.1:8080/v1"` and `.../v1/`: assert `/v1/models` and `/v1/chat/completions` hit `/v1/models` and `/v1/chat/completions` (never `/v1/v1/*`) and return `200`. |
| **D17** *(gateway slice)* | `server/gateway.py:60,151-166`; `server/telemetry_bridge.py:2785-2788` | 120 s read timeout; `/health` sends `Authorization: Bearer <engine_key>` on unauthenticated requests (`:154`) and returns raw `str(exc)`; no structured `502` JSON when upstream is unreachable; no `engine_alive` status hook. | Unauthenticated `GET /health` against fake key-protected engine: assert `seen_auth_headers == []` (or `None`) and zero secret text in body/headers; dead `engine_status_provider` returns `503` with `engine_alive: false`; unreachable backend returns `502` JSON (`upstream_unreachable`); default client read timeout `>= 600.0`. |
