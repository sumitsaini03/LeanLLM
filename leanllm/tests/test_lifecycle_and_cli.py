"""Fail-first tests for D16 and D17: URL normalization, port check, readiness gate, supervision, cleanup, timeout, doctor."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from leanllm import cli as cli_mod


def test_attach_normalizes_trailing_v1_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.setenv("LEANLLM_HOME", str(tmp_path / "home"))
    rc = cli_mod.main(
        ["attach", "--backend", "openai", "--url", "http://127.0.0.1:8000/v1/", "--dry-run"]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["adapter"]["base_url"] == "http://127.0.0.1:8000"

    # Non-/v1 prefix preserved
    rc2 = cli_mod.main(
        ["attach", "--backend", "openai", "--url", "https://example.invalid/proxy/v1", "--dry-run"]
    )
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["adapter"]["base_url"] == "https://example.invalid/proxy"

    # Invalid URL rejected
    with pytest.raises(SystemExit) as exc:
        cli_mod.main(["attach", "--backend", "openai", "--url", "ftp://127.0.0.1:8000", "--dry-run"])
    assert exc.value.code != 0


def test_assert_port_free_blocks_busy_port_and_refuses_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from leanllm.lifecycle import assert_port_free

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        busy_port = srv.getsockname()[1]

        with pytest.raises(RuntimeError, match=str(busy_port)):
            assert_port_free("127.0.0.1", busy_port, role="engine")

        monkeypatch.setenv("LEANLLM_HOME", str(tmp_path / "home"))
        spawned = []
        monkeypatch.setattr(cli_mod.subprocess, "Popen", lambda *a, **kw: spawned.append(a))

        with pytest.raises(SystemExit) as exc:
            cli_mod.main(
                [
                    "run",
                    "--model",
                    "m.gguf",
                    "--engine-port",
                    str(busy_port),
                    "--port",
                    "58889",
                ]
            )
        assert exc.value.code != 0
        assert spawned == []
        assert not (tmp_path / "home" / "gateway.token").exists()


def test_run_engine_never_healthy_fails_nonzero_skips_gateway_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("LEANLLM_HOME", str(tmp_path / "home"))
    stub = tmp_path / "unhealthy_stub.py"
    stub.write_text(
        "import time\n"
        "from http.server import HTTPServer, BaseHTTPRequestHandler\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        self.send_response(503)\n"
        "        self.send_header('Content-Type', 'application/json')\n"
        "        self.end_headers()\n"
        "        self.wfile.write(b'{\"status\":\"loading model\"}')\n"
        "    def log_message(self, *a): pass\n"
        "import sys\n"
        "HTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()\n",
        encoding="utf-8",
    )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s1, socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s2:
        s1.bind(("127.0.0.1", 0))
        s2.bind(("127.0.0.1", 0))
        eng_port = s1.getsockname()[1]
        gw_port = s2.getsockname()[1]

    gw_called = []
    monkeypatch.setattr(cli_mod, "create_gateway_app", lambda *a, **kw: gw_called.append(True))

    real_popen = subprocess.Popen
    started_procs = []

    def _fake_popen(cmd, **kw):
        if cmd and "llama-server" in str(cmd[0]).lower():
            p = real_popen([sys.executable, str(stub), str(eng_port)], **kw)
            started_procs.append(p)
            return p
        return real_popen(cmd, **kw)

    monkeypatch.setattr(cli_mod.subprocess, "Popen", _fake_popen)

    with pytest.raises(SystemExit) as exc:
        cli_mod.main(
            [
                "run",
                "--model",
                "m.gguf",
                "--ignore-frozen",
                "--engine-port",
                str(eng_port),
                "--port",
                str(gw_port),
                "--startup-timeout",
                "1.5",
            ]
        )
    assert exc.value.code != 0
    assert gw_called == [], "gateway must NOT start if engine never became healthy"
    assert len(started_procs) == 1
    assert started_procs[0].poll() is not None, "started stub engine must be terminated"


def test_engine_status_provider_and_600s_timeout_wired_to_gateway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from leanllm.lifecycle import ProcessTracker, make_engine_status_provider

    monkeypatch.setenv("LEANLLM_HOME", str(tmp_path / "home"))
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    tracker = ProcessTracker()
    tracker.register("engine", proc)
    provider = make_engine_status_provider(proc)
    try:
        s_alive = provider()
        assert s_alive["engine_alive"] is True
        assert s_alive["engine_exit_code"] is None
        assert s_alive["engine_pid"] == proc.pid
    finally:
        tracker.stop_all()

    s_dead = provider()
    assert s_dead["engine_alive"] is False
    assert s_dead["engine_exit_code"] is not None
    assert s_dead["engine_pid"] == proc.pid

    # Verify attach wires request_timeout_s=600.0 by default
    captured_kw = {}

    class _FakeUvicorn:
        @staticmethod
        def run(app, host, port):
            pass

    monkeypatch.setitem(sys.modules, "uvicorn", _FakeUvicorn)
    monkeypatch.setattr(cli_mod, "run_doctor", lambda **kw: {})
    monkeypatch.setattr(
        cli_mod,
        "create_gateway_app",
        lambda adapter, sec, **kw: (captured_kw.update(kw), type("A", (), {"state": type("S", (), {})()})())[1],
    )
    rc = cli_mod.main(["attach", "--backend", "openai", "--url", "http://127.0.0.1:59992/v1", "--port", "58883"])
    assert rc == 0
    assert captured_kw["request_timeout_s"] == 600.0
    assert "config_hash" in captured_kw and len(captured_kw["config_hash"]) == 16


def test_doctor_reports_unreachable_ok_false_strict_exit_and_ollama_api_ps(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    rc = cli_mod.main(["doctor", "--backend", "llamacpp", "--engine-port", "59997", "--json"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["engine_reachable"] is False
    assert rep["ok"] is False
    assert "gateway_port_in_use" in rep["ports"]

    rc_strict = cli_mod.main(["doctor", "--backend", "llamacpp", "--engine-port", "59997", "--strict", "--json"])
    assert rc_strict != 0
    _ = capsys.readouterr()

    # Fake Ollama HTTP client verifying /api/ps context_length=32768 is used, never /api/show "default" or 4096
    calls = []

    class _Resp:
        def __init__(self, code, data):
            self.status_code = code
            self._data = data

        def json(self):
            return self._data

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def get(self, path, *a, **kw):
            calls.append(("GET", path, None))
            if path == "/api/tags":
                return _Resp(200, {"models": [{"name": "qwen4:35b"}]})
            if path == "/api/ps":
                return _Resp(200, {"models": [{"name": "qwen4:35b", "context_length": 32768}]})
            return _Resp(404, {})

        def post(self, path, json=None, *a, **kw):
            calls.append(("POST", path, json))
            return _Resp(200, {})

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    doc = cli_mod.run_doctor(backend="ollama", url="http://127.0.0.1:11434/v1/")
    assert doc["backend"]["base_url"] == "http://127.0.0.1:11434"
    assert doc["context_size"] == 32768
    assert doc["context_limit_source"] == "ollama_api_ps"
    assert all(not (p == "/api/show" and body == {"name": "default"}) for _, p, body in calls)


def test_doctor_sends_engine_key_only_on_props_and_never_leaks_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    key_val = "engine-test-props-key-987654"
    key_file = tmp_path / "engine.key"
    key_file.write_text(key_val + "\n", encoding="utf-8")
    seen_calls: list[tuple[str, dict]] = []

    class _Resp:
        def __init__(self, code, data):
            self.status_code = code
            self._data = data

        def json(self):
            return self._data

    class _FakeLlamaClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def get(self, path, headers=None, *a, **kw):
            hdrs = dict(headers or {})
            seen_calls.append((path, hdrs))
            if path == "/health":
                return _Resp(200, {"status": "ok"})
            if path == "/props":
                if hdrs.get("Authorization") == f"Bearer {key_val}":
                    return _Resp(200, {"default_generation_settings": {"n_ctx": 32768}, "total_slots": 1})
                return _Resp(401, {"error": "unauthorized"})
            return _Resp(404, {})

    monkeypatch.setattr(httpx, "Client", _FakeLlamaClient)
    rc = cli_mod.main(
        [
            "doctor",
            "--backend",
            "llamacpp",
            "--url",
            "http://127.0.0.1:8080",
            "--api-key-file",
            str(key_file),
            "--json",
        ]
    )
    assert rc == 0
    raw_out = capsys.readouterr().out
    assert key_val not in raw_out
    rep = json.loads(raw_out)
    assert rep["context_size"] == 32768
    assert rep["context_limit_source"] == "llamacpp_props"
    health_hdrs = [h for p, h in seen_calls if p == "/health"]
    props_hdrs = [h for p, h in seen_calls if p == "/props"]
    assert health_hdrs and all("Authorization" not in h for h in health_hdrs)
    assert props_hdrs and props_hdrs[0].get("Authorization") == f"Bearer {key_val}"

