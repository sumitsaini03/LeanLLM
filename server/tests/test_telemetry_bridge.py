from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from server import telemetry_bridge as tb


# ---------------------------------------------------------------------------
# Hardware telemetry & fallback tests
# ---------------------------------------------------------------------------

def test_hardware_pynvml_to_nvidia_smi_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(tb._nvml_state, "initialized", False)
    monkeypatch.setitem(tb._nvml_state, "failed", True)
    monkeypatch.setitem(tb._nvml_state, "failed_at", 1e18)
    monkeypatch.setitem(tb._nvml_state, "module", None)
    monkeypatch.setitem(tb._nvml_state, "handle", None)
    monkeypatch.setitem(tb._nvml_state, "last_smi", None)
    monkeypatch.setitem(tb._nvml_state, "last_smi_ts", 0.0)
    fake_proc = MagicMock(
        returncode=0,
        stdout="NVIDIA GeForce RTX 3050 6GB Laptop GPU, 1450, 6144, 12, 48.0\n",
    )
    fake_vm = MagicMock(used=10 * 1024 ** 3, total=24 * 1024 ** 3)
    with patch("server.telemetry_bridge.subprocess.run", return_value=fake_proc), patch(
        "server.telemetry_bridge.psutil.virtual_memory", return_value=fake_vm
    ):
        hw = tb.get_hardware_metrics()
    assert hw["gpu_source"] == "nvidia-smi"
    assert hw["vram_used_mb"] == 1450
    assert hw["vram_total_mb"] == 6144
    assert hw["vram_free_mb"] == 4694
    assert hw["gpu_util_pct"] == 12
    assert hw["gpu_temp_c"] == 48.0
    assert hw["ram_used_gb"] == 10.0
    assert hw["ram_total_gb"] == 24.0


def test_hardware_total_unavailable_fallback_no_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(tb._nvml_state, "initialized", False)
    monkeypatch.setitem(tb._nvml_state, "failed", True)
    monkeypatch.setitem(tb._nvml_state, "failed_at", 1e18)
    monkeypatch.setitem(tb._nvml_state, "module", None)
    monkeypatch.setitem(tb._nvml_state, "handle", None)
    monkeypatch.setitem(tb._nvml_state, "last_smi", None)
    monkeypatch.setitem(tb._nvml_state, "last_smi_ts", 0.0)
    with patch("server.telemetry_bridge.subprocess.run", side_effect=FileNotFoundError("no nvidia-smi")), patch(
        "server.telemetry_bridge.psutil.virtual_memory", side_effect=RuntimeError("psutil error")
    ):
        hw = tb.get_hardware_metrics()
    assert hw["gpu_source"] == "unavailable"
    assert hw["vram_used_mb"] is None
    assert hw["ram_used_gb"] is None


# ---------------------------------------------------------------------------
# Engine metric parser tests
# ---------------------------------------------------------------------------

def test_parse_prometheus_metrics_b13604_real_fixture() -> None:
    sample = """
# HELP llamacpp:predicted_tokens_seconds Average token generation speed
# TYPE llamacpp:predicted_tokens_seconds gauge
llamacpp:predicted_tokens_seconds{slot="0"} 4.25e+01
llamacpp:prompt_tokens_seconds 3.125e+02
llamacpp:requests_processing 1
llamacpp:requests_deferred 0
llamacpp:n_busy_slots_per_decode 1.0
llamacpp:n_tokens_max 4096
llamacpp:prompt_tokens_total 1024
llamacpp:prompt_tokens_cached_total 512
llamacpp:tokens_predicted_total 256
llamacpp:kv_preemptions_total 2
llamacpp:kv_preempted_tokens_total 1024
llamacpp:spec_decode_num_draft_tokens_total 40
llamacpp:spec_decode_num_accepted_tokens_total 30
llamacpp:spec_decode_num_drafts_total 10
"""
    parsed = tb.parse_prometheus_metrics(sample)
    assert parsed["status"] == "online"
    assert parsed["engine"] == "llama_cpp"
    assert parsed["decode_tps"] == 42.5
    assert parsed["prefill_tps"] == 312.5
    assert parsed["tpot_ms"] == pytest.approx(23.53, abs=0.02)
    # llama.cpp b13604 does NOT emit kv_cache_usage_ratio / kv_cache_tokens
    assert parsed["kv_cache_usage_ratio"] is None
    assert parsed["kv_cache_tokens"] is None
    assert parsed["kv_cache_supported"] is False
    assert parsed["n_tokens_max"] == 4096
    assert parsed["requests_processing"] == 1
    assert parsed["n_busy_slots_per_decode"] == 1.0
    assert parsed["prompt_tokens_total"] == 1024
    assert parsed["prompt_tokens_cached_total"] == 512
    assert parsed["tokens_predicted_total"] == 256
    assert parsed["kv_preemptions_total"] == 2
    assert parsed["preemption_supported"] is True
    assert parsed["spec_decode_draft_tokens_total"] == 40
    assert parsed["spec_decode_accepted_tokens_total"] == 30


def test_parse_strata_telemetry_nested_and_flat() -> None:
    nested = {
        "engine": "strata",
        "telemetry": {
            "decode_tps": 53.4,
            "prefill_tps": 278.0,
            "ttft_ms": 420.5,
            "vram_mb": 4480,
            "ple_latency_ms": 0.24,
        },
    }
    p1 = tb.parse_strata_telemetry(nested)
    assert p1["status"] == "online"
    assert p1["engine"] == "strata"
    assert p1["decode_tps"] == 53.4
    assert p1["prefill_tps"] == 278.0
    assert p1["ttft_ms"] == 420.5
    assert p1["vram_mb"] == 4480
    assert p1["ple_latency_ms"] == 0.24
    assert p1["tpot_ms"] == pytest.approx(18.73, abs=0.02)

    flat = {"predicted_per_second": 48.0, "prompt_per_second": 260.0}
    p2 = tb.parse_strata_telemetry(flat)
    assert p2["decode_tps"] == 48.0
    assert p2["prefill_tps"] == 260.0
    assert p2["vram_mb"] is None


# ---------------------------------------------------------------------------
# CSV logging & recent runs tests
# ---------------------------------------------------------------------------

def test_csv_append_and_recent_runs(tmp_path: Path) -> None:
    csv_file = tmp_path / "results.csv"
    assert tb.read_recent_runs(csv_path=csv_file) == []

    tb.append_benchmark_row(
        {
            "timestamp": "2026-12-20T15:00:00Z",
            "engine": "llama.cpp",
            "model": "qwen4",
            "quant": "AD-IQ4_XS",
            "kv": "q8_0",
            "ctx": 32768,
            "stream": "true",
            "ttft_ms": 410.2,
            "tpot_ms": 23.5,
            "prefill_tps": 312.0,
            "decode_tps": 42.5,
            "prompt_tokens": 128,
            "completion_tokens": 64,
            "tool_calls": 1,
            "vram_used_mb": 4650,
            "vram_total_mb": 6144,
            "gpu_util_pct": 88,
            "gpu_temp_c": 65.0,
            "ram_used_gb": 18.2,
            "source": "proxy",
        },
        csv_path=csv_file,
    )
    runs = tb.read_recent_runs(csv_path=csv_file)
    assert len(runs) == 1
    assert runs[0]["engine"] == "llama.cpp"
    assert runs[0]["ttft_ms"] == 410.2
    assert runs[0]["decode_tps"] == 42.5
    assert runs[0]["tool_calls"] == 1
    assert runs[0]["vram_used_mb"] == 4650.0


# ---------------------------------------------------------------------------
# Mock upstream server for full proxy E2E tests (streaming + non-streaming)
# ---------------------------------------------------------------------------

class _MockEngineHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
        elif self.path == "/metrics":
            body = b"llamacpp:predicted_tokens_seconds 44.0\nllamacpp:prompt_tokens_seconds 305.0\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/v1/telemetry":
            self._send_json(200, {"decode_tps": 52.0, "prefill_tps": 270.0, "ttft_ms": 380})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length))
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            events = [
                {"choices": [{"index": 0, "delta": {"content": "def add(a, b): "}}]},
                {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "write_file", "arguments": "{\"path\":\"a.py\"}"}}]}}]},
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 42, "completion_tokens": 18},
                    "timings": {"prompt_per_second": 280.0, "predicted_per_second": 46.2},
                },
            ]
            for evt in events:
                self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            self._send_json(
                200,
                {
                    "id": "chatcmpl-test",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "OK",
                                "tool_calls": [{"id": "c1", "function": {"name": "shell", "arguments": "{}"}}],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                    "timings": {"prompt_per_second": 250.0, "predicted_per_second": 40.0},
                },
            )

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture()
def mock_upstream():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockEngineHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


def test_offline_engine_returns_clean_status(tmp_path: Path) -> None:
    tb.STATE.csv_path = tmp_path / "results.csv"
    tb.STATE.engine_urls = {"llama_cpp": "http://127.0.0.1:19991", "strata": "http://127.0.0.1:19992"}
    client = TestClient(tb.app)
    r = client.get("/api/engine/metrics?engine=llama_cpp")
    assert r.status_code == 200
    assert r.json()["status"] == "offline"
    h = client.get("/health")
    assert h.status_code == 503


def test_proxy_streaming_and_non_streaming_record_csv_and_events(tmp_path: Path, mock_upstream: str) -> None:
    csv_file = tmp_path / "results.csv"
    tb.STATE.csv_path = csv_file
    tb.STATE.runs_dir = tmp_path / "runs"
    tb.STATE.turns_jsonl_path = tmp_path / "turns_v2.jsonl"
    tb.STATE.active_run_id = None
    tb.STATE.session_turns = []
    tb.STATE.active_engine = "llama_cpp"
    tb.STATE.engine_urls = {"llama_cpp": mock_upstream, "strata": mock_upstream}

    client = TestClient(tb.app)
    sub = tb.STATE.add_subscriber()
    try:
        # 1. Streaming SSE request with tool call
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={"model": "qwen4", "stream": True, "messages": [{"role": "user", "content": "Write add()"}]},
            headers={"X-LeanLLM-Quant": "AD-IQ4_XS", "X-LeanLLM-KV": "q8_0", "X-LeanLLM-Ctx": "32768"},
        ) as resp:
            assert resp.status_code == 200
            body_text = "".join(resp.iter_text())
        assert "def add(a, b): " in body_text
        assert "[DONE]" in body_text

        # 2. Non-streaming request
        r2 = client.post(
            "/v1/chat/completions",
            json={"model": "qwen4", "stream": False, "messages": [{"role": "user", "content": "Ping"}]},
        )
        assert r2.status_code == 200
        assert r2.json()["choices"][0]["message"]["content"] == "OK"

        # Verify CSV captured both real proxy turns
        runs = client.get("/api/recent_runs").json()["runs"]
        assert len(runs) == 2
        assert runs[0]["decode_tps"] == 40.0
        assert runs[0]["tool_calls"] == 1
        assert runs[1]["decode_tps"] == 46.2
        assert runs[1]["prefill_tps"] == 280.0
        assert runs[1]["tool_calls"] == 1
        assert runs[1]["quant"] == "AD-IQ4_XS"

        # Verify SSE subscriber received live turn events
        ev_types = []
        while not sub.empty():
            ev_types.append(sub.get_nowait()["type"])
        assert "turn_start" in ev_types
        assert "turn_delta" in ev_types
        assert "turn_tool_call" in ev_types
        assert "turn_done" in ev_types
    finally:
        tb.STATE.remove_subscriber(sub)


def test_bento_routes_and_font_traversal_blocked() -> None:
    with TestClient(tb.app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "VRAM Budget" in r_root.text
        assert "styles.css" in r_root.text

        assert client.get("/styles.css").status_code == 200
        assert client.get("/app.js").status_code == 200
        assert client.get("/assets/fonts/jetbrains-mono-latin.woff2").status_code == 200
        assert client.get("/assets/fonts/../../server/telemetry_bridge.py").status_code == 404

        r_legacy = client.get("/cockpit")
        assert r_legacy.status_code == 200
        assert "TELEMETRY COCKPIT" in r_legacy.text


def test_websocket_telemetry_ping_and_sync_rate() -> None:
    with TestClient(tb.app) as client:
        hw = client.get("/api/hardware").json()
        assert "sample_us" in hw
        assert "ram_used_gb" in hw
        assert "disk_read_mbs" in hw

        bad = client.post("/api/sync_rate", json={"mode": "999"})
        assert bad.status_code == 400

        with client.websocket_connect("/ws/telemetry") as ws:
            init = ws.receive_json()
            assert init["type"] == "init"
            assert "hw" in init
            assert "sync" in init

            ws.send_json({"cmd": "set_hz", "mode": "100"})
            ws.send_json({"cmd": "ping", "t": 123.5})

            saw_pong = False
            saw_100 = False
            for _ in range(12):
                msg = ws.receive_json()
                if msg.get("type") == "pong" and msg.get("t") == 123.5:
                    saw_pong = True
                if msg.get("type") == "sync_rate" and msg.get("data", {}).get("mode") == "100":
                    saw_100 = True
                if saw_pong and saw_100:
                    break
            assert saw_pong
            assert saw_100

        # Reset back to auto mode
        client.post("/api/sync_rate", json={"mode": "auto"})
        assert client.get("/api/sync_rate").json()["mode"] == "auto"


def test_api_kpis_offline_honesty_and_scoped_runs(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    baselines_file = tmp_path / "baselines.json"
    tb.STATE.csv_path = tmp_path / "results.csv"
    tb.STATE.runs_dir = runs_dir
    tb.STATE.turns_jsonl_path = tmp_path / "turns_v2.jsonl"
    tb.STATE.baselines_path = baselines_file
    tb.STATE.session_turns = []
    tb.STATE.active_run_id = None
    tb.STATE.last_engine_metrics = {"status": "offline", "engine": "llama_cpp"}
    tb.STATE.last_active_power_w = None

    with TestClient(tb.app) as client:
        # Start a scoped run with fingerprint
        started = client.post(
            "/api/runs/start",
            json={
                "label": "test-q4-base",
                "engine": "llama_cpp",
                "build": "b13604",
                "model": "qwen4-35b-a3b",
                "quant": "AD-IQ4_XS",
                "kv": "q4_0",
                "ctx": 32768,
                "flags": {"ngl": 99, "cpu_moe": True, "ub": 1024, "threads": 4},
            },
        ).json()
        run_id = started["run_id"]
        # Seed a verified turn into the run directly
        rec = tb.load_run_record(runs_dir, run_id)
        assert rec is not None
        rec["turns"].append({
            "turn_id": "t1",
            "engine": "llama.cpp",
            "model": "qwen4-35b-a3b",
            "quant": "AD-IQ4_XS",
            "kv": "q4_0",
            "ttft_ms": 1517.1,
            "tpot_ms": 59.66,
            "prefill_tps": 194.21,
            "decode_tps": 16.76,
            "prompt_tokens": 120,
            "prompt_n": 100,
            "cache_n": 20,
            "completion_tokens": 256,
            "busy_ms": 16791.0,
            "gen_ms": 15274.0,
            "gpu_energy_j": 500.0,
            "vram_used_mb": 4702,
            "tool_parsed": True,
            "task_passed": True,
        })
        tb.save_run_record(runs_dir, rec)
        client.post(f"/api/runs/{run_id}/finish", json={"status": "finished", "wall_window_s": 16.791})

        # Ensure offline state reports N/A (NEVER "live" zero!) for live-only KPIs
        tb.STATE.last_engine_metrics = {"status": "offline", "engine": "llama_cpp"}
        data = client.get(f"/api/kpis?slo=interactive&rate=0.12&run_id={run_id}").json()
        expected = {
            "goodput",
            "slo_attainment",
            "p99_ttft_ms",
            "p99_itl_ms",
            "queueing_delay_ms",
            "prefill_tps",
            "decode_tps",
            "kv_cache_util_pct",
            "prefix_cache_hit_pct",
            "preemption_rate",
            "effective_batch_size",
            "spec_accept_pct",
            "mem_bw_util_pct",
            "arithmetic_intensity",
            "pcie_utilization",
            "quant_accuracy_loss",
            "cost_per_1m_tokens",
            "tokens_per_joule",
        }
        assert set(data["kpis"].keys()) == expected
        for live_only in ("queueing_delay_ms", "effective_batch_size", "preemption_rate", "pcie_utilization", "kv_cache_util_pct"):
            assert data["kpis"][live_only]["value"] is None
            assert data["kpis"][live_only]["tag"] == "na"
        # No Q8_0+ baseline -> must be N/A!
        assert data["kpis"]["quant_accuracy_loss"]["value"] is None
        assert data["kpis"]["quant_accuracy_loss"]["tag"] == "na"
        # Energy labeled GPU only & exact math
        assert data["kpis"]["tokens_per_joule"]["scope"] == "GPU only"
        assert data["kpis"]["tokens_per_joule"]["value"] == pytest.approx(256 / 500.0, abs=0.005)
        # P99 low confidence for n=1 < 100
        assert data["kpis"]["p99_ttft_ms"]["low_confidence_p99"] is True
        assert data["kpis"]["p99_ttft_ms"]["p50"] == 1517.1
        assert data["kpis"]["p99_ttft_ms"]["tag"] == "stale"
        # Dense FP16 peak (15.28 TFLOPS, NOT sparse 34.0)
        assert data["gpu_dense_fp16_tflops"] == pytest.approx(15.28, abs=0.05)
        assert data["ridge_point_flop_b"] == pytest.approx(90.9, abs=0.5)
        # Separate GPU & DDR5-4800 RAM bandwidth estimates
        assert data["kpis"]["mem_bw_util_pct"]["tag"] == "estimated"
        assert data["kpis"]["mem_bw_util_pct"]["ram_peak_gbs"] == pytest.approx(76.8, abs=0.1)
        # Goodput <= output_tps (0 here since ITL 59.66 > 50ms interactive SLO)
        assert data["kpis"]["goodput"]["value"] == 0.0
        assert data["kpis"]["goodput"]["value"] <= data["kpis"]["goodput"]["output_tps"]
        assert data["task_success"]["task_success_pct"] == 100.0
        assert data["offload"]["gpu_layers"] == 99

        # Compare endpoint works end-to-end
        r2 = client.post("/api/runs/start", json={"label": "test-ub2048", "engine": "llama_cpp", "model": "qwen4-35b-a3b"}).json()["run_id"]
        rec2 = tb.load_run_record(runs_dir, r2)
        assert rec2 is not None
        rec2["turns"].append({**rec["turns"][0], "turn_id": "t2", "ttft_ms": 1000.0})
        tb.save_run_record(runs_dir, rec2)
        client.post(f"/api/runs/{r2}/finish", json={"status": "finished", "wall_window_s": 16.0})
        cmp = client.get(f"/api/compare?a={run_id}&b={r2}").json()
        assert cmp["before_id"] == run_id
        assert cmp["after_id"] == r2
        ttft_row = next(m for m in cmp["metrics"] if m["label"] == "TTFT P95")
        assert ttft_row["improved"] is True


def test_online_b13604_kv_na_and_aborted_not_preempted(tmp_path: Path) -> None:
    tb.STATE.runs_dir = tmp_path / "runs"
    tb.STATE.csv_path = tmp_path / "results.csv"
    tb.STATE.session_turns = []
    tb.STATE.active_run_id = None
    tb.STATE.aborted_total = 3
    tb.STATE.engine_preemption_base = None
    tb.STATE.last_engine_metrics = tb.parse_prometheus_metrics(
        "llamacpp:predicted_tokens_seconds 16.0\n"
        "llamacpp:prompt_tokens_seconds 180.0\n"
        "llamacpp:requests_processing 1\n"
        "llamacpp:requests_deferred 0\n"
        "llamacpp:n_busy_slots_per_decode 1.0\n"
        "llamacpp:n_tokens_max 2048\n"
        "llamacpp:kv_preemptions_total 0\n"
    )
    data = tb.compute_efficiency_kpis()
    # b13604 omits kv_cache_usage_ratio -> MUST be N/A, not 0
    assert data["kpis"]["kv_cache_util_pct"]["value"] is None
    assert data["kpis"]["kv_cache_util_pct"]["tag"] == "na"
    # Aborted streams (3) MUST NOT be counted as KV preemptions (0)
    assert data["kpis"]["preemption_rate"]["value"] == 0.0
    assert data["kpis"]["preemption_rate"]["kv_preemptions_total"] == 0
    assert data["kpis"]["preemption_rate"]["aborted_total"] == 3
    assert "aborted: 3" in data["kpis"]["preemption_rate"]["sub"]
    assert data["kpis"]["effective_batch_size"]["value"] == 1.0
    assert data["kpis"]["effective_batch_size"]["tag"] == "live"
    tb.STATE.aborted_total = 0


def test_p1_mixed_csv_and_session_turns_never_mix_models(tmp_path: Path) -> None:
    csv_file = tmp_path / "results.csv"
    empty_runs = tmp_path / "runs"
    empty_runs.mkdir()
    tb.STATE.csv_path = csv_file
    tb.STATE.runs_dir = empty_runs
    tb.STATE.turns_jsonl_path = tmp_path / "turns_v2.jsonl"
    tb.STATE.baselines_path = tmp_path / "baselines.json"
    tb.STATE.active_run_id = None
    tb.STATE.session_turns = []
    tb.STATE.last_engine_metrics = {"status": "offline", "engine": "llama_cpp"}

    # Older fast qwen3-0.6b rows + newer slow qwen4-35b-a3b rows
    q3_rows = [
        {"timestamp": f"2026-12-20T01:0{i}:00Z", "engine": "llama.cpp", "model": "qwen3-0.6b", "quant": "Q4_K_M", "kv": "q8_0", "ctx": 4096, "stream": "true", "ttft_ms": 28.4, "tpot_ms": 4.53, "prefill_tps": 900.0, "decode_tps": 220.5, "prompt_tokens": 64, "completion_tokens": 64, "tool_calls": 0, "vram_used_mb": 1200, "vram_total_mb": 6144, "gpu_util_pct": 50, "gpu_temp_c": 52.0, "ram_used_gb": 8.0, "source": "bench"}
        for i in range(3)
    ]
    q4_rows = [
        {"timestamp": f"2026-12-21T01:0{i}:00Z", "engine": "llama.cpp", "model": "qwen4-35b-a3b", "quant": "AD-IQ4_XS", "kv": "q4_0", "ctx": 32768, "stream": "true", "ttft_ms": 800.0, "tpot_ms": 100.0, "prefill_tps": 150.0, "decode_tps": 10.0, "prompt_tokens": 128, "completion_tokens": 32, "tool_calls": 0, "vram_used_mb": 4700, "vram_total_mb": 6144, "gpu_util_pct": 90, "gpu_temp_c": 66.0, "ram_used_gb": 19.0, "source": "bench"}
        for i in range(2)
    ]
    for r in q3_rows + q4_rows:
        tb.append_benchmark_row(r, csv_path=csv_file)

    data = tb.compute_efficiency_kpis(slo_profile="35b_moe")
    assert data["scope"]["is_legacy"] is True
    assert data["scope"]["fingerprint"]["model"] == "qwen4-35b-a3b"
    assert data["scope"]["excluded_rows"] == len(q3_rows)
    assert data["kpis"]["goodput"]["value"] is None
    assert data["kpis"]["goodput"]["tag"] == "na"
    assert data["kpis"]["decode_tps"]["value"] == 10.0
    assert data["kpis"]["p99_ttft_ms"]["n"] == len(q4_rows)
    assert data["kpis"]["p99_ttft_ms"]["p50"] == 800.0
    assert data["kpis"]["slo_attainment"]["n"] == len(q4_rows)
    assert data["slo_breakdown"]["homogeneous"] is True

    # Mixed STATE.session_turns with same engine="llama.cpp"
    tb.STATE.session_turns = [
        {"timestamp": "2026-12-21T02:00:00Z", "engine": "llama.cpp", "model": "qwen3-0.6b", "quant": "Q4_K_M", "kv": "q8_0", "ttft_ms": 28.4, "tpot_ms": 4.53, "itl_p95_ms": 5.0, "decode_tps": 220.5, "completion_tokens": 100, "busy_ms": 480.0, "gen_ms": 450.0},
        {"timestamp": "2026-12-21T02:00:01Z", "engine": "llama.cpp", "model": "qwen3-0.6b", "quant": "Q4_K_M", "kv": "q8_0", "ttft_ms": 30.0, "tpot_ms": 4.53, "itl_p95_ms": 5.0, "decode_tps": 220.5, "completion_tokens": 100, "busy_ms": 483.0, "gen_ms": 453.0},
        {"timestamp": "2026-12-21T02:01:00Z", "engine": "llama.cpp", "model": "qwen4-35b-a3b", "quant": "AD-IQ4_XS", "kv": "q4_0", "ttft_ms": 800.0, "tpot_ms": 100.0, "itl_p95_ms": 110.0, "decode_tps": 10.0, "completion_tokens": 50, "busy_ms": 5800.0, "gen_ms": 5000.0},
    ]
    scoped = tb._select_scoped_turns()
    assert scoped["excluded_rows"] == 2
    assert len(scoped["turns"]) == 1
    assert scoped["fingerprint"]["model"] == "qwen4-35b-a3b"
    sess_kpis = tb.compute_efficiency_kpis(slo_profile="35b_moe")
    assert sess_kpis["kpis"]["p99_ttft_ms"]["n"] == 1
    assert sess_kpis["kpis"]["p99_ttft_ms"]["p50"] == 800.0
    assert sess_kpis["kpis"]["decode_tps"]["value"] == 10.0
    assert sess_kpis["kpis"]["goodput"]["value"] == 0.0
    assert sess_kpis["slo_breakdown"]["fail_itl"] == 1
    tb.STATE.session_turns = []


def test_pdh_cpu_energy_delta_and_blocked_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Exact verified unit: 1 pWh = 3.6e-9 J; 1,940,575,000 pWh over 501 ms = 6.9861 J, 13.94 W
    e_j, avg_w = tb._PdhCpuEnergyCounter.compute_delta((677_624_588_375_000, 472_138_879), (677_626_528_950_000, 472_139_380))
    assert e_j == pytest.approx(6.9861, abs=0.001)
    assert avg_w == pytest.approx(13.94, abs=0.05)
    # Reject counter wraparound or zero dt
    assert tb._PdhCpuEnergyCounter.compute_delta((1000, 100), (500, 200)) == (None, None)
    assert tb._PdhCpuEnergyCounter.compute_delta((1000, 100), (2000, 100)) == (None, None)

    # Blocked CPU power status surfaces clearly in /api/kpis while GPU-only scope stays intact
    fake_meter = MagicMock()
    fake_meter.status_info.return_value = {
        "cpu_power_status": "blocked",
        "cpu_power_source": None,
        "cpu_power_reason": "RAPL counter unavailable",
    }
    monkeypatch.setattr(tb, "_get_cpu_energy_meter", lambda: fake_meter)
    monkeypatch.setattr(tb.SAMPLER, "latest", lambda: {"cpu_power_status": "blocked", "cpu_power_source": None, "cpu_power_reason": "RAPL counter unavailable", "cpu_power_w": None, "timestamp": "2026-12-23T00:00:00Z"})
    tb.STATE.runs_dir = tmp_path / "runs"
    tb.STATE.csv_path = tmp_path / "results.csv"
    tb.STATE.session_turns = []
    tb.STATE.active_run_id = None
    data = tb.compute_efficiency_kpis()
    assert data["cpu_power_status"] == "blocked"
    assert data["cpu_power_reason"] == "RAPL counter unavailable"
    assert data["kpis"]["tokens_per_joule"]["scope"] == "GPU only"
    assert data["kpis"]["cost_per_1m_tokens"]["scope"] == "GPU only"


def test_proxy_captures_finish_reason_reasoning_truncation_and_tool_tokens(tmp_path: Path) -> None:
    class _ThinkingHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length))
            mode = req.get("messages", [{}])[0].get("content", "")
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if mode == "trunc":
                    events = [
                        {"choices": [{"index": 0, "delta": {"reasoning_content": "step one thinking "}}]},
                        {"choices": [{"index": 0, "delta": {"reasoning_content": "cut off"}, "finish_reason": "length"}], "usage": {"prompt_tokens": 10, "completion_tokens": 32, "completion_tokens_details": {"reasoning_tokens": 32}}},
                    ]
                elif mode == "inline_think":
                    events = [
                        {"choices": [{"index": 0, "delta": {"content": "<thi"}}]},
                        {"choices": [{"index": 0, "delta": {"content": "nk>plan</thi"}}]},
                        {"choices": [{"index": 0, "delta": {"content": "nk>done"}, "finish_reason": "stop"}], "timings": {"prompt_n": 15, "cache_n": 5, "predicted_n": 9}},
                    ]
                else:
                    # tool_calls without usage -> must count tool_calls delta chunks AND prompt_n+cache_n
                    events = [
                        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "record", "arguments": "{\"a\":"}}]}}]},
                        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]}}]},
                        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], "timings": {"prompt_n": 20, "cache_n": 10}},
                    ]
                for evt in events:
                    self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                payload = {
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "reasoning_content": "deep thought", "content": ""},
                        "finish_reason": "length",
                    }],
                    "usage": {"completion_tokens": 32, "completion_tokens_details": {"reasoning_tokens": 32}},
                    "timings": {"prompt_n": 12, "cache_n": 8},
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _ThinkingHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        tb.STATE.csv_path = tmp_path / "results.csv"
        tb.STATE.runs_dir = tmp_path / "runs"
        tb.STATE.turns_jsonl_path = tmp_path / "turns_v2.jsonl"
        tb.STATE.active_run_id = None
        tb.STATE.session_turns = []
        tb.STATE.active_engine = "llama_cpp"
        tb.STATE.engine_urls = {"llama_cpp": f"http://127.0.0.1:{port}", "strata": f"http://127.0.0.1:{port}"}
        client = TestClient(tb.app)

        with client.stream("POST", "/v1/chat/completions", json={"model": "qwen4", "stream": True, "messages": [{"role": "user", "content": "trunc"}]}) as r:
            assert r.status_code == 200
            _ = "".join(r.iter_text())
        with client.stream("POST", "/v1/chat/completions", json={"model": "qwen4", "stream": True, "messages": [{"role": "user", "content": "inline_think"}]}) as r:
            assert r.status_code == 200
            _ = "".join(r.iter_text())
        with client.stream("POST", "/v1/chat/completions", json={"model": "qwen4", "stream": True, "messages": [{"role": "user", "content": "tc"}]}) as r:
            assert r.status_code == 200
            _ = "".join(r.iter_text())
        r_ns = client.post("/v1/chat/completions", json={"model": "qwen4", "stream": False, "messages": [{"role": "user", "content": "trunc_ns"}]})
        assert r_ns.status_code == 200

        turns = tb.STATE.session_turns
        assert len(turns) == 4
        t_trunc, t_inline, t_tc, t_ns = turns
        assert t_trunc["finish_reason"] == "length"
        assert t_trunc["truncated"] is True
        assert t_trunc["empty_content_with_reasoning"] is True
        assert t_trunc["reasoning_chars"] == len("step one thinking cut off")
        assert t_trunc["content_chars"] == 0
        assert t_trunc["reasoning_tokens"] == 32
        assert t_trunc["content_tokens"] == 0

        assert t_inline["finish_reason"] == "stop"
        assert t_inline["truncated"] is False
        assert t_inline["reasoning_chars"] == len("plan")
        assert t_inline["content_chars"] == len("done")
        assert t_inline["prompt_tokens"] == 20
        assert t_inline["completion_tokens"] == 9  # from timings.predicted_n

        assert t_tc["finish_reason"] == "tool_calls"
        assert t_tc["truncated"] is False
        assert t_tc["prompt_tokens"] == 30  # prompt_n + cache_n fallback
        assert t_tc["completion_tokens"] == 2  # tool_calls delta chunks counted!
        assert t_tc["tool_parsed"] is True

        assert t_ns["finish_reason"] == "length"
        assert t_ns["truncated"] is True
        assert t_ns["empty_content_with_reasoning"] is True
        assert t_ns["reasoning_chars"] == len("deep thought")
        assert t_ns["content_chars"] == 0
        assert t_ns["reasoning_tokens"] == 32
        assert t_ns["content_tokens"] == 0
        assert t_ns["prompt_tokens"] == 20
        tb.STATE.session_turns = []
    finally:
        server.shutdown()
        server.server_close()


def test_api_runs_recomputes_slo_breakdown_for_legacy_cached_summary(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    run_id = "20261222T000000Z-old"
    rec = {
        "run_id": run_id,
        "label": "old-run",
        "status": "finished",
        "fingerprint": {"engine": "llama_cpp", "model": "qwen4-35b-a3b"},
        "turns": [
            {"turn_id": "t1", "completion_tokens": 20, "ttft_ms": 500.0, "itl_p95_ms": 150.0, "tpot_ms": 70.0, "busy_ms": 2000.0, "tool_calls": 1},
            {"turn_id": "t2", "completion_tokens": 20, "ttft_ms": 25000.0, "itl_p95_ms": 80.0, "tpot_ms": 60.0, "busy_ms": 26500.0, "tool_calls": 0},
        ],
        "summary": {"n_turns": 2},  # deliberately missing slo_breakdown
    }
    raw_before = json.dumps(rec, indent=2)
    (runs_dir / f"{run_id}.json").write_text(raw_before, encoding="utf-8")
    tb.STATE.runs_dir = runs_dir
    tb.STATE.slo_profile = "35b_moe"
    client = TestClient(tb.app)
    resp = client.get("/api/runs").json()
    run_entry = resp["runs"][0]
    assert run_entry["slo_breakdown"]["fail_itl"] == 1
    assert run_entry["slo_breakdown"]["fail_ttft"] == 1
    assert run_entry["slo_breakdown"]["tool_call_buffered_gap_count"] == 1
    # Must NOT mutate the historical JSON file on disk
    assert (runs_dir / f"{run_id}.json").read_text(encoding="utf-8") == raw_before
