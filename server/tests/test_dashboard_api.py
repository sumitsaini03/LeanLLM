"""Contract & fail-first tests for LeanLLM v0.1.0 dashboard API (D1).

Verifies:
  1. Every HTTP/WS path called by app.js exists when dashboard router is mounted
     on the gateway (and app.js contains zero /cockpit or hardcoded port refs).
  2. Exact DashboardDeps / TelemetryStore / create_dashboard_router contract
     from docs/swarm/CONTRACTS_GATEWAY.md Section 2.
  3. Auth enforcement on every state-changing POST route and non-loopback read guard.
  4. Pure non-mutating GET /api/kpis?slo=...&rate=...&run_id=... + top-level
     config_hash/backend_type/context_limit/context_limit_source/engine_alive/count_method.
  5. Missing metrics reported as null / "N/A" + reason (never 0), including missing GPU/NVML.
  6. WS /ws/telemetry handshake guard before accept() and token-gated mutating frames.
  7. Zero prompt logging by default and zero secrets/personal paths exposed.
  8. Idempotent, leak-free DashboardTelemetryStore start_sampler()/stop_sampler().
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.testclient import TestClient

from server.adapters import LlamaCppAdapter
from server.gateway import create_gateway_app
from server.security import GatewaySecurityConfig

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
APP_JS_PATH = REPO_ROOT / "app.js"
INDEX_HTML_PATH = REPO_ROOT / "index.html"

TEST_TOKEN = "gw-test-token-987654"
ENGINE_SECRET = "engine-super-secret-xyz999"


def _collect_app_js_routes() -> tuple[list[str], list[str]]:
    """Extract every literal or template HTTP and WS path called by app.js."""
    src = APP_JS_PATH.read_text(encoding="utf-8")
    http_paths: set[str] = set()
    for match in re.finditer(r"""fetch\(\s*([`'"])(.*?)\1""", src):
        raw = match.group(2)
        # Strip template interpolation suffixes so `/api/kpis${...}` -> `/api/kpis`
        cleaned = re.split(r"\$\{|\?", raw, maxsplit=1)[0]
        if cleaned:
            http_paths.add(cleaned)
    ws_paths: set[str] = set()
    for match in re.finditer(r"""/ws/[A-Za-z0-9_/-]+""", src):
        ws_paths.add(match.group(0))
    return sorted(http_paths), sorted(ws_paths)


def _sample_route_url(path: str) -> str:
    if path == "/api/compare":
        return "/api/compare?a=missing-a&b=missing-b"
    if path == "/api/recent_runs":
        return "/api/recent_runs?limit=5"
    return path


def _make_deps(
    tmp_path: Path,
    *,
    non_loopback: bool = False,
    token: str = TEST_TOKEN,
    backend_info: dict[str, Any] | None = None,
    config_hash: str | None = "a1b2c3d4e5f60718",
    engine_metrics: dict[str, Any] | None = None,
    log_prompt_content: bool = False,
    ws_handshake_result: tuple[bool, int, str] | None = None,
):
    from server.dashboard_api import DashboardDeps, DashboardTelemetryStore

    store = DashboardTelemetryStore(
        runs_dir=tmp_path / "runs",
        csv_path=tmp_path / "results.csv",
        turns_jsonl_path=tmp_path / "turns_v2.jsonl",
        baselines_path=tmp_path / "baselines.json",
        log_prompt_content=log_prompt_content,
        gpu_reader=lambda: None,
        smi_reader=lambda: None,
        cpu_energy_enabled=False,
    )

    sec = GatewaySecurityConfig(
        bind_host="0.0.0.0" if non_loopback else "127.0.0.1",
        port=8787,
        gateway_token=token,
    )

    def require_auth(request: Request) -> None:
        if not sec.verify_v1_caller(request.headers.get("authorization"), request.headers.get("x-api-key")):
            raise HTTPException(status_code=401, detail="Missing or invalid LeanLLM gateway token.")

    def require_read_auth(request: Request) -> None:
        if non_loopback:
            require_auth(request)

    async def authorize_ws_handshake(ws: WebSocket) -> tuple[bool, int, str]:
        if ws_handshake_result is not None:
            return ws_handshake_result
        if not sec.check_host(ws.headers.get("host")):
            return False, 4403, "Invalid Host header"
        if not sec.check_origin(ws.headers.get("origin")):
            return False, 4403, "Disallowed Origin header"
        if non_loopback and not sec.verify_v1_caller(
            ws.headers.get("authorization"), ws.headers.get("x-api-key")
        ):
            return False, 4401, "Missing or invalid LeanLLM gateway token."
        return True, 1000, ""

    def verify_ws_token(provided: str | None) -> bool:
        if not provided:
            return False
        return sec.verify_v1_caller(f"Bearer {provided}", None)

    async def get_engine_metrics() -> dict[str, Any]:
        if engine_metrics is not None:
            return dict(engine_metrics)
        return {"status": "offline", "engine": "llama_cpp", "reason": "Engine offline"}

    info = backend_info if backend_info is not None else {
        "backend_type": "llamacpp",
        "mode": "managed",
        "context_limit": 32768,
        "context_limit_source": "llamacpp_props",
        "engine_alive": True,
        "count_method": "llamacpp_apply_template_tokenize",
        "config_hash": config_hash,
    }

    http_client = httpx.AsyncClient()
    deps = DashboardDeps(
        store=store,
        get_backend_info=lambda: dict(info),
        get_config_hash=lambda: config_hash,
        require_auth=require_auth,
        require_read_auth=require_read_auth,
        authorize_ws_handshake=authorize_ws_handshake,
        verify_ws_token=verify_ws_token,
        http_client=http_client,
        get_engine_metrics=get_engine_metrics,
        log_prompt_content=log_prompt_content,
    )
    return deps, store, http_client


def _make_mounted_app(tmp_path: Path, **kwargs):
    from server.dashboard_api import create_dashboard_router

    deps, store, http_client = _make_deps(tmp_path, **kwargs)
    non_loopback = bool(kwargs.get("non_loopback", False))
    token = kwargs.get("token", TEST_TOKEN)
    config_hash = kwargs.get("config_hash", "a1b2c3d4e5f60718")
    adapter = LlamaCppAdapter("http://127.0.0.1:8080", mode="managed", engine_api_key=ENGINE_SECRET)
    sec = GatewaySecurityConfig(
        bind_host="0.0.0.0" if non_loopback else "127.0.0.1",
        port=8787,
        gateway_token=token,
    )
    app = create_gateway_app(
        adapter,
        sec,
        http_client=http_client,
        telemetry_store=store,
        config_hash=config_hash,
        dashboard_router_factory=lambda _gw_deps: create_dashboard_router(deps),
    )
    return app, deps, store


def _auth_headers(token: str = TEST_TOKEN) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------------------
# 1. Fail-first contract: every app.js route must exist (no 404 on gateway)
# ---------------------------------------------------------------------------

def test_app_js_static_hygiene_no_legacy_or_hardcoded_port() -> None:
    src = APP_JS_PATH.read_text(encoding="utf-8")
    assert "/cockpit" not in src
    assert "telemetry_bridge" not in src
    assert "127.0.0.1:8787" not in src
    assert "localhost:8787" not in src
    assert "?token=" not in src
    assert "&token=" not in src
    assert "sessionStorage" in src
    assert "leanllm-gateway-token" in src
    html = INDEX_HTML_PATH.read_text(encoding="utf-8")
    assert 'id="auth-dialog"' in html
    assert 'id="auth-token-input"' in html
    assert 'type="password"' in html
    assert 'id="btn-open-auth"' in html
    http_paths, ws_paths = _collect_app_js_routes()
    assert "/api/kpis" in http_paths
    assert "/api/runs" in http_paths
    assert "/api/compare" in http_paths
    assert "/api/recent_runs" in http_paths
    assert "/api/sync_rate" in http_paths
    assert "/ws/telemetry" in ws_paths


def test_app_js_routes_mounted_with_dashboard_router(tmp_path: Path) -> None:
    http_paths, ws_paths = _collect_app_js_routes()
    app, _deps, _store = _make_mounted_app(tmp_path)
    with TestClient(app) as client:
        for path in http_paths:
            url = _sample_route_url(path)
            if path == "/api/sync_rate":
                resp = client.post(url, json={"mode": "auto"}, headers=_auth_headers())
                assert resp.status_code == 200, f"POST {url} returned {resp.status_code}: {resp.text}"
            elif path == "/api/compare":
                resp = client.get(url)
                # 404 here means "run IDs not found", NOT missing route
                assert resp.status_code == 404
                assert "run" in resp.json().get("detail", "").lower()
            else:
                resp = client.get(url)
                assert resp.status_code == 200, f"GET {url} returned {resp.status_code}: {resp.text}"

        for ws_path in ws_paths:
            with client.websocket_connect(ws_path) as ws:
                init = ws.receive_json()
                assert init["type"] == "init"


def test_dashboard_api_exports_exact_contract() -> None:
    from server import dashboard_api

    for sym in ("TelemetryStore", "DashboardDeps", "create_dashboard_router", "DashboardTelemetryStore"):
        assert hasattr(dashboard_api, sym), f"Missing export: {sym}"

    expected_fields = {
        "store",
        "get_backend_info",
        "get_config_hash",
        "require_auth",
        "require_read_auth",
        "authorize_ws_handshake",
        "verify_ws_token",
        "http_client",
        "get_engine_metrics",
        "log_prompt_content",
    }
    assert set(dashboard_api.DashboardDeps.__dataclass_fields__.keys()) == expected_fields


# ---------------------------------------------------------------------------
# 2. Pure GET /api/kpis & missing values = null / "N/A" + reason
# ---------------------------------------------------------------------------

def test_api_kpis_pure_non_mutating_and_top_level_contract_fields(tmp_path: Path) -> None:
    app, _deps, _store = _make_mounted_app(tmp_path)
    with TestClient(app) as client:
        base = client.get("/api/kpis").json()
        assert base["slo_profile"] == "35b_moe"
        assert base["cost_per_kwh"] == pytest.approx(0.10)
        for key in ("config_hash", "backend_type", "context_limit", "context_limit_source", "engine_alive", "count_method"):
            assert key in base
        assert base["config_hash"] == "a1b2c3d4e5f60718"
        assert base["backend_type"] == "llamacpp"
        assert base["context_limit"] == 32768
        assert base["context_limit_source"] == "llamacpp_props"
        assert base["engine_alive"] is True
        assert base["count_method"] == "llamacpp_apply_template_tokenize"

        override = client.get("/api/kpis?slo=interactive&rate=0.42").json()
        assert override["slo_profile"] == "interactive"
        assert override["cost_per_kwh"] == pytest.approx(0.42)

        # Must NOT have mutated global defaults!
        after = client.get("/api/kpis").json()
        assert after["slo_profile"] == "35b_moe"
        assert after["cost_per_kwh"] == pytest.approx(0.10)

        # Invalid overrides return HTTP 400
        assert client.get("/api/kpis?slo=nonexistent").status_code == 400
        assert client.get("/api/kpis?rate=not-a-number").status_code == 400
        assert client.get("/api/kpis?rate=99").status_code == 400
        assert client.get("/api/kpis?rate=-1").status_code == 400


def test_missing_gpu_and_metrics_return_na_and_reason_never_zero(tmp_path: Path) -> None:
    app, _deps, _store = _make_mounted_app(
        tmp_path,
        backend_info={
            "backend_type": "openai",
            "mode": "attach",
            "context_limit": None,
            "context_limit_source": "unknown",
            "engine_alive": None,
            "count_method": "estimated_bytes_div_4",
            "reason": "OpenAI backend does not report context limit",
        },
        config_hash=None,
    )
    with TestClient(app) as client:
        hw = client.get("/api/hardware").json()
        assert hw["gpu_source"] == "unavailable"
        assert hw["vram_used_mb"] is None
        assert hw["vram_display"] == "N/A"
        assert hw["reason"]

        kpis = client.get("/api/kpis").json()
        assert kpis["config_hash"] is None
        assert kpis["context_limit"] is None
        assert kpis["context_limit_display"] == "N/A"
        assert kpis["context_limit_source"] == "unknown"
        assert kpis["context_limit_reason"]
        for tile_id in (
            "goodput",
            "slo_attainment",
            "p99_ttft_ms",
            "p99_itl_ms",
            "queueing_delay_ms",
            "effective_batch_size",
            "kv_cache_util_pct",
            "preemption_rate",
            "pcie_utilization",
            "quant_accuracy_loss",
            "cost_per_1m_tokens",
            "tokens_per_joule",
        ):
            tile = kpis["kpis"][tile_id]
            assert tile["value"] is None, f"{tile_id} should be None when missing"
            assert tile["tag"] == "na"
            assert tile.get("reason"), f"{tile_id} must carry a non-empty reason"


# ---------------------------------------------------------------------------
# 3. Auth enforcement on every state-changing POST & non-loopback read guard
# ---------------------------------------------------------------------------

def test_all_state_changing_post_routes_require_token(tmp_path: Path) -> None:
    app, _deps, _store = _make_mounted_app(tmp_path)
    with TestClient(app) as client:
        post_cases = [
            ("/api/runs/start", {"label": "r1", "engine": "llamacpp"}),
            ("/api/runs/fake-id/finish", {"status": "finished"}),
            ("/api/runs/fake-id/grade", {"turn_id": "t1", "task_passed": True}),
            ("/api/engine_config", {"model": "qwen4", "ctx": 32768}),
            ("/api/active_engine", {"engine": "strata"}),
            ("/api/sync_rate", {"mode": "10"}),
        ]
        for path, body in post_cases:
            assert client.post(path, json=body).status_code == 401, f"{path} allowed unauth POST"
            assert client.post(path, json=body, headers=_auth_headers("wrong")).status_code == 401

        # Authorized lifecycle succeeds and uses authoritative deps.get_config_hash()
        started = client.post(
            "/api/runs/start",
            json={
                "label": "auth-run",
                "engine": "llamacpp",
                "model": "qwen4",
                "config_hash": "0000000000000000",
            },
            headers=_auth_headers(),
        )
        assert started.status_code == 200
        assert started.json()["record"]["fingerprint"]["config_hash"] == "a1b2c3d4e5f60718"
        run_id = started.json()["run_id"]
        assert client.get(f"/api/runs/{run_id}").status_code == 200
        assert client.get("/api/runs/../../etc/passwd").status_code in (400, 404)
        assert client.post(
            f"/api/runs/{run_id}/finish",
            json={"status": "finished"},
            headers=_auth_headers(),
        ).status_code == 200
        assert client.post(
            "/api/runs/nonexistent/grade",
            json={"turn_id": "t1", "task_passed": True},
            headers=_auth_headers(),
        ).status_code == 404
        assert client.post(
            "/api/sync_rate",
            json={"mode": "999"},
            headers=_auth_headers(),
        ).status_code == 400
        assert client.post(
            "/api/sync_rate",
            json={"mode": "10"},
            headers=_auth_headers(),
        ).status_code == 200
        assert client.get("/api/sync_rate").json()["mode"] == "10"
        assert client.post(
            "/api/active_engine",
            json={"engine": "bogus"},
            headers=_auth_headers(),
        ).status_code == 400
        assert client.post(
            "/api/active_engine",
            json={"engine": "strata"},
            headers=_auth_headers(),
        ).status_code == 200
        assert client.get("/api/active_engine").json()["engine"] == "strata"
        assert client.post(
            "/api/engine_config",
            json=["not-a-dict"],
            headers=_auth_headers(),
        ).status_code == 400


def test_non_loopback_read_routes_require_token(tmp_path: Path) -> None:
    app, _deps, _store = _make_mounted_app(tmp_path, non_loopback=True)
    with TestClient(app) as client:
        for path in (
            "/api/kpis",
            "/api/runs",
            "/api/recent_runs",
            "/api/compare?a=x&b=y",
            "/api/hardware",
            "/api/hardware/history",
            "/api/engine/metrics",
            "/api/offload",
            "/api/engine_config",
            "/api/active_engine",
            "/api/sync_rate",
            "/api/events",
        ):
            assert client.get(path).status_code == 401, f"GET {path} allowed unauth on non-loopback"
        assert client.get("/api/kpis", headers=_auth_headers()).status_code == 200


# ---------------------------------------------------------------------------
# 4. Sanitization: zero secrets, zero personal paths, zero prompt logging
# ---------------------------------------------------------------------------

def test_engine_config_and_events_redact_secrets_paths_and_prompts(tmp_path: Path) -> None:
    app, _deps, store = _make_mounted_app(tmp_path, log_prompt_content=False)
    with TestClient(app) as client:
        res = client.post(
            "/api/engine_config",
            json={
                "model": "qwen4-35b-a3b",
                "ctx": 32768,
                "api_key": ENGINE_SECRET,
                "engine_api_key": ENGINE_SECRET,
                "gateway_token": TEST_TOKEN,
                "api_key_file": r"C:\Users\alice\secrets\engine.key",
                "model_path": r"C:\Users\alice\models\qwen4.gguf",
                "flags_raw": f"--api-key {ENGINE_SECRET} -c 32768",
            },
            headers=_auth_headers(),
        )
        assert res.status_code == 200
        cfg_text = json.dumps(client.get("/api/engine_config").json())
        assert ENGINE_SECRET not in cfg_text
        assert TEST_TOKEN not in cfg_text
        assert "alice" not in cfg_text.lower()
        assert "C:\\Users\\" not in cfg_text

        # Record a turn & publish an event containing secret prompt content
        secret_prompt = "TOP_SECRET_USER_PROMPT_12345"
        secret_reply = "TOP_SECRET_ASSISTANT_REPLY_67890"
        store.record_turn({
            "turn_id": "t-redact",
            "prompt": secret_prompt,
            "messages": [{"role": "user", "content": secret_prompt}],
            "reply": secret_reply,
            "content": secret_reply,
            "reasoning_content": "SECRET_THINK",
            "tools": [{"name": "secret_tool"}],
            "arguments": '{"pw":"SECRET_PW_778899"}',
            "completion_tokens": 12,
            "ttft_ms": 150.0,
        })
        last = store.last_turn()
        assert last is not None
        last_json = json.dumps(last)
        assert secret_prompt not in last_json
        assert secret_reply not in last_json
        assert "SECRET_THINK" not in last_json
        assert "secret_tool" not in last_json
        assert "SECRET_PW_778899" not in last_json

        # Verify turns_v2.jsonl on disk contains zero prompt/reply/tool/secret text
        turns_file = tmp_path / "turns_v2.jsonl"
        assert turns_file.is_file()
        disk_text = turns_file.read_text(encoding="utf-8")
        assert secret_prompt not in disk_text
        assert secret_reply not in disk_text
        assert "SECRET_THINK" not in disk_text
        assert "secret_tool" not in disk_text
        assert "SECRET_PW_778899" not in disk_text

    # Verify SSE /api/events route yields redacted initial event (via streaming ASGI iterator)
    def _find_route(routes: list[Any], target_path: str) -> Any:
        for r in routes:
            if getattr(r, "path", None) == target_path:
                return r
            nested = getattr(r, "routes", None)
            if nested:
                found = _find_route(list(nested), target_path)
                if found is not None:
                    return found
            orig = getattr(r, "original_router", None)
            if orig is not None:
                found = _find_route(list(getattr(orig, "routes", [])), target_path)
                if found is not None:
                    return found
        return None

    sse_route = _find_route(list(app.routes), "/api/events")
    assert sse_route is not None

    class _FakeReq:
        async def is_disconnected(self) -> bool:
            return False

    async def _read_first_sse() -> tuple[int, str, str]:
        resp = await sse_route.endpoint(_FakeReq())
        gen = resp.body_iterator
        first_chunk = await gen.__anext__()
        await gen.aclose()
        return resp.status_code, resp.media_type, str(first_chunk)

    status_code, media_type, first_event = asyncio.run(_read_first_sse())
    assert status_code == 200
    assert media_type == "text/event-stream"
    assert first_event.startswith("data: ")
    assert secret_prompt not in first_event
    assert secret_reply not in first_event
    assert "SECRET_THINK" not in first_event
    assert ENGINE_SECRET not in first_event


def test_events_sse_redacts_published_prompt_text(tmp_path: Path) -> None:
    from server.dashboard_api import create_dashboard_router

    deps, store, http_client = _make_deps(tmp_path, log_prompt_content=False)
    app = FastAPI()
    app.include_router(create_dashboard_router(deps))

    async def _run() -> None:
        sub = store.add_subscriber()
        try:
            store.publish_event({
                "type": "turn_start",
                "turn_id": "t1",
                "prompt": "SENSITIVE_PROMPT_ABC",
                "content": "SENSITIVE_CONTENT_DEF",
                "authorization": f"Bearer {ENGINE_SECRET}",
            })
            evt = sub.get_nowait()
            text = json.dumps(evt)
            assert "SENSITIVE_PROMPT_ABC" not in text
            assert "SENSITIVE_CONTENT_DEF" not in text
            assert ENGINE_SECRET not in text
            assert evt["prompt"] == "<redacted>"
        finally:
            store.remove_subscriber(sub)
            await http_client.aclose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. WebSocket handshake guard & token-gated mutating frames
# ---------------------------------------------------------------------------

def test_ws_rejects_unauthorized_handshake_before_accept(tmp_path: Path) -> None:
    app, _deps, _store = _make_mounted_app(
        tmp_path,
        ws_handshake_result=(False, 4403, "Disallowed Origin header"),
    )
    with TestClient(app) as client:
        with pytest.raises(Exception):
            with client.websocket_connect("/ws/telemetry") as ws:
                ws.receive_json()


def test_ws_readonly_vs_token_gated_mutating_commands(tmp_path: Path) -> None:
    app, _deps, store = _make_mounted_app(tmp_path)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/telemetry") as ws:
            init = ws.receive_json()
            assert init["type"] == "init"
            assert "hw" in init
            assert "kpis" in init
            assert "sync" in init

            # Ping always works without token
            ws.send_json({"cmd": "ping", "t": 42.0})
            pong = ws.receive_json()
            assert pong["type"] == "pong"
            assert pong["t"] == 42.0

            # Every mutating command fails unauthorized before auth frame
            for cmd_payload in (
                {"cmd": "set_hz", "mode": "100"},
                {"cmd": "set_engine", "engine": "strata"},
                {"cmd": "set_slo", "slo": "interactive"},
                {"cmd": "set_rate", "rate": 0.99},
            ):
                ws.send_json(cmd_payload)
                err = ws.receive_json()
                assert err["type"] == "error"
                assert err["code"] == "unauthorized"

            assert store.sync_info()["mode"] == "auto"
            assert client.get("/api/active_engine").json()["engine"] == "llama_cpp"
            assert client.get("/api/kpis").json()["slo_profile"] == "35b_moe"
            assert client.get("/api/kpis").json()["cost_per_kwh"] == pytest.approx(0.10)

            # Bad token rejected
            ws.send_json({"cmd": "auth", "token": "wrong-token"})
            bad = ws.receive_json()
            assert bad["type"] == "error"
            assert bad["code"] == "unauthorized"

            # Valid token unlocks mutating commands
            ws.send_json({"cmd": "auth", "token": TEST_TOKEN})
            ok = ws.receive_json()
            assert ok["type"] == "auth_ok"

            ws.send_json({"cmd": "set_hz", "mode": "10"})
            saw_sync = False
            for _ in range(6):
                msg = ws.receive_json()
                if msg.get("type") == "sync_rate" and msg.get("data", {}).get("mode") == "10":
                    saw_sync = True
                    break
            assert saw_sync
            assert store.sync_info()["mode"] == "10"

            ws.send_json({"cmd": "set_slo", "slo": "interactive"})
            saw_kpis = False
            for _ in range(6):
                msg = ws.receive_json()
                if msg.get("type") == "kpis" and msg.get("data", {}).get("slo_profile") == "interactive":
                    saw_kpis = True
                    break
            assert saw_kpis


# ---------------------------------------------------------------------------
# 6. Sampler lifecycle idempotency (zero leaked daemon threads)
# ---------------------------------------------------------------------------

def test_telemetry_store_sampler_start_stop_idempotent_no_leaked_threads(tmp_path: Path) -> None:
    from server.dashboard_api import DashboardTelemetryStore

    store = DashboardTelemetryStore(
        runs_dir=tmp_path / "runs",
        csv_path=tmp_path / "results.csv",
        turns_jsonl_path=tmp_path / "turns_v2.jsonl",
        baselines_path=tmp_path / "baselines.json",
        gpu_reader=lambda: None,
        smi_reader=lambda: None,
        cpu_energy_enabled=False,
    )
    before_names = {t.name for t in threading.enumerate()}
    store.start_sampler()
    store.start_sampler()
    hw_threads = [t for t in threading.enumerate() if t.name.startswith("leanllm-dash-hw-")]
    assert len(hw_threads) == 2

    store.stop_sampler()
    store.stop_sampler()
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        alive = [t for t in threading.enumerate() if t.name.startswith("leanllm-dash-hw-") and t.is_alive()]
        if not alive:
            break
        time.sleep(0.05)
    after_names = {t.name for t in threading.enumerate() if t.name.startswith("leanllm-dash-hw-")}
    assert after_names == set()
    assert not (set(t.name for t in threading.enumerate()) - before_names)


# ---------------------------------------------------------------------------
# 7. Minimal 10-method TelemetryStore stub & query validation edge cases
# ---------------------------------------------------------------------------

def test_router_works_with_minimal_protocol_store_and_validates_400_queries(tmp_path: Path) -> None:
    from server.dashboard_api import DashboardDeps, create_dashboard_router

    class _MinimalStore:
        def __init__(self) -> None:
            self._mode = "auto"
            self._events: list[dict[str, Any]] = []

        def latest_hardware(self) -> dict[str, Any]:
            return {"gpu_source": "unavailable", "vram_used_mb": None, "vram_display": "N/A", "reason": "no gpu"}

        def hardware_history(self, limit: int) -> list[dict[str, Any]]:
            return []

        def sync_info(self) -> dict[str, Any]:
            return {"mode": self._mode, "target_hz": 10, "effective_hz": 0.0, "sample_us": None, "seq": 0}

        def set_sync_mode(self, mode: str) -> dict[str, Any]:
            if mode not in ("auto", "1", "10", "50", "100"):
                raise ValueError("bad mode")
            self._mode = mode
            return self.sync_info()

        def record_turn(self, event: dict[str, Any], *, run_id: str | None = None) -> None:
            self._events.append(event)

        def publish_event(self, event: dict[str, Any]) -> None:
            self._events.append(event)

        def last_turn(self) -> dict[str, Any] | None:
            return None

        def get_active_run_id(self) -> str | None:
            return None

        def start_sampler(self) -> None:
            return None

        def stop_sampler(self) -> None:
            return None

    async def _boom_metrics() -> dict[str, Any]:
        raise RuntimeError(f"upstream failed Bearer {ENGINE_SECRET}")

    async def _allow_ws(_ws: WebSocket) -> tuple[bool, int, str]:
        return True, 1000, ""

    sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=8787, gateway_token=TEST_TOKEN)
    deps = DashboardDeps(
        store=_MinimalStore(),
        get_backend_info=lambda: {
            "backend_type": "ollama",
            "context_limit": None,
            "context_limit_source": "unknown",
            "engine_alive": None,
            "count_method": "estimated_bytes_div_4",
        },
        get_config_hash=lambda: None,
        require_auth=lambda req: (_ for _ in ()).throw(HTTPException(status_code=401, detail="no auth"))
        if not sec.verify_v1_caller(req.headers.get("authorization"), req.headers.get("x-api-key"))
        else None,
        require_read_auth=lambda _req: None,
        authorize_ws_handshake=_allow_ws,
        verify_ws_token=lambda tok: tok == TEST_TOKEN,
        http_client=httpx.AsyncClient(),
        get_engine_metrics=_boom_metrics,
        log_prompt_content=False,
    )
    app = FastAPI()
    app.include_router(create_dashboard_router(deps))
    with TestClient(app) as client:
        assert client.get("/api/compare").status_code == 400
        assert client.get("/api/compare?a=only-one").status_code == 400
        assert client.get("/api/recent_runs?limit=abc").status_code == 400
        assert client.get("/api/recent_runs?limit=0").status_code == 400
        assert client.get("/api/hardware/history?limit=999").status_code == 400
        metrics = client.get("/api/engine/metrics")
        assert metrics.status_code == 200
        assert ENGINE_SECRET not in metrics.text
        assert metrics.json()["status"] == "offline"
        assert client.get("/api/kpis").json()["backend_type"] == "ollama"
        assert client.post("/api/sync_rate", json={"mode": "10"}, headers=_auth_headers()).status_code == 200
        assert client.post("/api/sync_rate", json={"mode": "bad"}, headers=_auth_headers()).status_code == 400


# ---------------------------------------------------------------------------
# 8. Default create_gateway_app auto-mount integration (loopback & non-loopback)
# ---------------------------------------------------------------------------

def _make_isolated_store(tmp_path: Path):
    from server.dashboard_api import DashboardTelemetryStore

    return DashboardTelemetryStore(
        runs_dir=tmp_path / "runs",
        csv_path=tmp_path / "results.csv",
        turns_jsonl_path=tmp_path / "turns_v2.jsonl",
        baselines_path=tmp_path / "baselines.json",
        gpu_reader=lambda: None,
        smi_reader=lambda: None,
        cpu_energy_enabled=False,
    )


def test_gateway_default_automount_loopback(tmp_path: Path) -> None:
    store = _make_isolated_store(tmp_path)
    adapter = LlamaCppAdapter("http://127.0.0.1:8080", mode="managed", engine_api_key=ENGINE_SECRET)
    sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=8787, gateway_token=TEST_TOKEN)
    app = create_gateway_app(
        adapter,
        sec,
        telemetry_store=store,
        config_hash="deadbeef01234567",
    )
    with TestClient(app) as client:
        kpis = client.get("/api/kpis")
        assert kpis.status_code == 200
        assert kpis.json()["config_hash"] == "deadbeef01234567"
        assert kpis.json()["backend_type"] == "llamacpp"
        assert client.post("/api/sync_rate", json={"mode": "10"}).status_code == 401
        assert client.post("/api/sync_rate", json={"mode": "10"}, headers=_auth_headers()).status_code == 200
        assert store.sync_info()["mode"] == "10"

        with client.websocket_connect("/ws/telemetry") as ws:
            init = ws.receive_json()
            assert init["type"] == "init"
            ws.send_json({"cmd": "ping", "t": 7.0})
            assert ws.receive_json()["type"] == "pong"
            ws.send_json({"cmd": "set_hz", "mode": "50"})
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "unauthorized"
            assert store.sync_info()["mode"] == "10"

            ws.send_json({"cmd": "auth", "token": TEST_TOKEN})
            assert ws.receive_json()["type"] == "auth_ok"
            ws.send_json({"cmd": "set_hz", "mode": "50"})
            saw_sync = False
            for _ in range(6):
                msg = ws.receive_json()
                if msg.get("type") == "sync_rate" and msg.get("data", {}).get("mode") == "50":
                    saw_sync = True
                    break
            assert saw_sync
            assert store.sync_info()["mode"] == "50"


def test_gateway_default_automount_non_loopback(tmp_path: Path) -> None:
    store = _make_isolated_store(tmp_path)
    adapter = LlamaCppAdapter("http://127.0.0.1:8080", mode="managed", engine_api_key=ENGINE_SECRET)
    sec = GatewaySecurityConfig(bind_host="0.0.0.0", port=8787, gateway_token=TEST_TOKEN)
    app = create_gateway_app(
        adapter,
        sec,
        telemetry_store=store,
        config_hash="deadbeef01234567",
    )
    with TestClient(app) as client:
        assert client.get("/api/kpis").status_code == 401
        ok_kpis = client.get("/api/kpis", headers=_auth_headers())
        assert ok_kpis.status_code == 200
        assert ok_kpis.json()["config_hash"] == "deadbeef01234567"
        assert client.post("/api/sync_rate", json={"mode": "10"}).status_code == 401
        assert client.post("/api/sync_rate", json={"mode": "10"}, headers=_auth_headers()).status_code == 200

        # Unauthenticated WS handshake rejected before accept()
        with pytest.raises(Exception):
            with client.websocket_connect("/ws/telemetry") as ws:
                ws.receive_json()

        # Authenticated WS handshake accepted
        with client.websocket_connect("/ws/telemetry", headers=_auth_headers()) as ws:
            init = ws.receive_json()
            assert init["type"] == "init"
            ws.send_json({"cmd": "ping", "t": 9.0})
            assert ws.receive_json()["type"] == "pong"


def test_w3_bug2_engine_online_follows_engine_alive(tmp_path: Path) -> None:
    # Case 1: engine_alive=True while last_engine_metrics is offline/empty -> engine_online MUST be True
    app_alive, _deps, _store = _make_mounted_app(
        tmp_path / "alive",
        backend_info={
            "backend_type": "llamacpp",
            "mode": "managed",
            "context_limit": 32768,
            "context_limit_source": "llamacpp_props",
            "engine_alive": True,
            "count_method": "llamacpp_apply_template_tokenize",
        },
        engine_metrics={"status": "offline", "engine": "llamacpp"},
    )
    with TestClient(app_alive) as client:
        kpis = client.get("/api/kpis").json()
        assert kpis["engine_alive"] is True
        assert kpis["engine_online"] is True
        assert kpis["offload"]["engine_online"] is True
        assert client.get("/api/offload").json()["engine_online"] is True

    # Case 2: engine_alive=False even if stale metrics say "online" -> engine_online MUST be False
    app_dead, _deps2, _store2 = _make_mounted_app(
        tmp_path / "dead",
        backend_info={
            "backend_type": "llamacpp",
            "mode": "managed",
            "context_limit": 32768,
            "context_limit_source": "llamacpp_props",
            "engine_alive": False,
            "count_method": "llamacpp_apply_template_tokenize",
        },
        engine_metrics={"status": "online", "engine": "llamacpp", "decode_tps": 18.2},
    )
    with TestClient(app_dead) as client:
        kpis = client.get("/api/kpis").json()
        assert kpis["engine_alive"] is False
        assert kpis["engine_online"] is False
        assert kpis["offload"]["engine_online"] is False
        assert client.get("/api/offload").json()["engine_online"] is False



