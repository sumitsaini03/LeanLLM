"""Unit tests for P5 preflight, P15 engine pin, and soak/health/restart guard.

All tests use mocked telemetry, processes, temp files, and HTTP calls — zero GPU load
and zero writes outside pytest's tmp_path.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from scripts import engine_guard as eg
from scripts import preflight as pf


def _healthy_deps(tmp_path: Path, *, exe_content: bytes = b"stub-exe", dll_content: bytes = b"cuda-dll") -> tuple[pf.PreflightDeps, Path]:
    exe = tmp_path / "llama-server.exe"
    dll = tmp_path / "ggml-cuda.dll"
    exe.write_bytes(exe_content)
    dll.write_bytes(dll_content)
    pin = tmp_path / "engine_pin.json"
    pin.write_text(
        json.dumps(
            {
                "schema_version": "engine-pin-v1",
                "engine": "llama_cpp",
                "executable": str(exe),
                "expected_version": {
                    "build": "b13604",
                    "build_number": 13604,
                    "commit": "eab7ba7ff",
                    "raw_line": "version: 1.2.0-dev (build 13604, commit eab7ba7ff)",
                },
                "files": [
                    {
                        "name": "llama-server.exe",
                        "path": str(exe),
                        "size_bytes": len(exe_content),
                        "sha256": hashlib.sha256(exe_content).hexdigest(),
                    },
                    {
                        "name": "ggml-cuda.dll",
                        "path": str(dll),
                        "size_bytes": len(dll_content),
                        "sha256": hashlib.sha256(dll_content).hexdigest(),
                    },
                ],
                "upgrade_policy": "explicit variable",
            }
        ),
        encoding="utf-8",
    )

    deps = pf.PreflightDeps(
        disk_fn=lambda drv: {
            "drive": drv.rstrip("\\"),
            "total_gb": 250.0,
            "used_gb": 125.0,
            "free_gb": 16.0 if drv.upper().startswith("C") else 120.0,
            "used_pct": 50.0,
        },
        memory_fn=lambda: {
            "ram_total_gb": 23.69,
            "ram_used_gb": 10.5,
            "ram_avail_gb": 13.19,
            "ram_used_pct": 44.3,
            "swap_total_gb": 2.81,
            "swap_used_gb": 0.3,
            "swap_free_gb": 2.51,
            "swap_used_pct": 10.7,
            "win32_perf_available": True,
            "win32_perf_error": None,
            "commit_used_gb": 15.8,
            "commit_limit_gb": 26.5,
            "commit_headroom_gb": 10.7,
            "commit_peak_gb": 22.0,
            "commit_pct": 59.6,
            "sys_cache_gb": 13.0,
        },
        gpu_fn=lambda: {
            "gpu_name": "RTX 3050 6GB Laptop GPU",
            "vram_total_mb": 6144.0,
            "vram_used_mb": 800.0,
            "vram_free_mb": 5344.0,
            "gpu_util_pct": 1,
            "gpu_temp_c": 46.0,
            "gpu_power_w": 8.0,
            "gpu_power_limit_w": 75.0,
            "gpu_source": "pynvml",
        },
        processes_fn=lambda: [],
        ports_fn=lambda _ports: [],
        file_stat_fn=lambda _p: 1024 * 1024,
        require_d_check_fn=lambda _p: True,
        run_version_fn=lambda _exe: (0, "version: 1.2.0-dev (build 13604, commit eab7ba7ff)\nbuilt with Clang 22.1.8"),
    )
    return deps, pin


def test_preflight_passes_when_all_safe(tmp_path: Path) -> None:
    deps, pin = _healthy_deps(tmp_path)
    report = pf.run_preflight(pin_path=pin, deps=deps)
    assert report["passed"] is True
    assert report["exit_code"] == 0
    assert report["status"] == "pass"
    assert report["failures"] == []
    assert report["checks"]["engine_pin"]["status"] == "pass"


def test_preflight_refuses_unsafe_c_and_d_disk(tmp_path: Path) -> None:
    deps, pin = _healthy_deps(tmp_path)
    deps.disk_fn = lambda drv: {
        "drive": drv.rstrip("\\"),
        "total_gb": 200.0,
        "used_gb": 193.0,
        "free_gb": 7.5 if drv.upper().startswith("C") else 4.2,
        "used_pct": 96.5,
    }
    report = pf.run_preflight(pin_path=pin, deps=deps)
    assert report["passed"] is False
    assert report["exit_code"] == pf.EXIT_REFUSED
    assert report["checks"]["disk_c"]["status"] == "fail"
    assert report["checks"]["disk_d"]["status"] == "fail"
    assert any("C:" in msg for msg in report["failures"])
    assert any("D:" in msg for msg in report["failures"])


def test_preflight_warns_c_disk_in_warning_band(tmp_path: Path) -> None:
    deps, pin = _healthy_deps(tmp_path)
    deps.disk_fn = lambda drv: {
        "drive": drv.rstrip("\\"),
        "total_gb": 277.0,
        "used_gb": 265.0,
        "free_gb": 12.36 if drv.upper().startswith("C") else 124.6,
        "used_pct": 95.5,
    }
    report = pf.run_preflight(pin_path=pin, deps=deps)
    assert report["passed"] is True
    assert report["status"] == "warn"
    assert report["checks"]["disk_c"]["status"] == "warn"
    assert any("C:" in msg for msg in report["warnings"])


def test_preflight_refuses_unsafe_commit_and_low_ram(tmp_path: Path) -> None:
    deps, pin = _healthy_deps(tmp_path)
    deps.memory_fn = lambda: {
        "ram_total_gb": 23.69,
        "ram_used_gb": 18.0,
        "ram_avail_gb": 5.69,
        "ram_used_pct": 76.0,
        "win32_perf_available": True,
        "win32_perf_error": None,
        "commit_used_gb": 22.8,
        "commit_limit_gb": 26.5,
        "commit_headroom_gb": 3.7,
        "commit_pct": 86.0,
    }
    report = pf.run_preflight(pin_path=pin, deps=deps)
    assert report["passed"] is False
    assert report["exit_code"] == pf.EXIT_REFUSED
    assert report["checks"]["memory"]["status"] == "fail"
    assert any("Commit headroom" in msg for msg in report["failures"])
    assert any("Commit charge" in msg for msg in report["failures"])
    assert any("Available RAM" in msg for msg in report["failures"])


def test_preflight_fail_closed_when_win32_commit_unavailable(tmp_path: Path) -> None:
    deps, pin = _healthy_deps(tmp_path)
    deps.memory_fn = lambda: {
        "ram_avail_gb": 13.0,
        "win32_perf_available": False,
        "win32_perf_error": "GetPerformanceInfo returned FALSE",
        "commit_limit_gb": None,
        "commit_headroom_gb": None,
    }
    report = pf.run_preflight(pin_path=pin, deps=deps)
    assert report["passed"] is False
    assert report["checks"]["memory"]["status"] == "fail"
    assert any("Cannot verify Windows commit charge" in msg for msg in report["failures"])


def test_preflight_refuses_stray_process_and_occupied_ports(tmp_path: Path) -> None:
    deps, pin = _healthy_deps(tmp_path)
    deps.processes_fn = lambda: [{"pid": 4242, "name": "llama-server.exe", "rss_mb": 512.0}]
    deps.ports_fn = lambda ports: (
        [{"port": 8080, "address": "127.0.0.1", "pid": 4242, "process_name": "llama-server.exe"}]
        if 8080 in ports
        else []
    )
    report = pf.run_preflight(pin_path=pin, deps=deps)
    assert report["passed"] is False
    assert report["checks"]["processes"]["status"] == "fail"
    assert report["checks"]["ports"]["status"] == "fail"
    assert any("llama-server.exe" in msg for msg in report["failures"])
    assert any("8080" in msg for msg in report["failures"])


def test_preflight_refuses_low_vram_and_missing_model(tmp_path: Path) -> None:
    deps, pin = _healthy_deps(tmp_path)
    deps.gpu_fn = lambda: {
        "gpu_name": "RTX 3050 6GB Laptop GPU",
        "vram_total_mb": 6144.0,
        "vram_used_mb": 2900.0,
        "vram_free_mb": 3244.0,
        "gpu_temp_c": 52.0,
        "gpu_power_w": 12.0,
        "gpu_source": "nvidia-smi",
    }
    deps.file_stat_fn = lambda p: None if "Repair-LoRA" in p else 1024
    report = pf.run_preflight(pin_path=pin, deps=deps)
    assert report["passed"] is False
    assert report["checks"]["gpu"]["status"] == "fail"
    assert report["checks"]["artifacts"]["status"] == "fail"
    assert any("VRAM" in msg for msg in report["failures"])
    assert any("Repair-LoRA" in msg for msg in report["failures"])


def test_engine_pin_detects_dll_hash_mismatch_and_version_mismatch(tmp_path: Path) -> None:
    deps, pin = _healthy_deps(tmp_path)
    dll = tmp_path / "ggml-cuda.dll"
    # Mutate ONLY the DLL — exe stub stays identical!
    dll.write_bytes(b"upgraded-cuda-dll")
    report = pf.run_preflight(pin_path=pin, deps=deps)
    assert report["passed"] is False
    pin_res = report["checks"]["engine_pin"]
    assert pin_res["status"] == "fail"
    assert any("ggml-cuda.dll" in m and "SHA-256 mismatch" in m for m in pin_res["mismatches"])

    # Restore DLL, mutate --version output
    dll.write_bytes(b"cuda-dll")
    ver_res = pf.verify_engine_pin(
        pin,
        run_version_fn=lambda _exe: (0, "version: 1.2.0-dev (build 13999, commit deadbeef0)"),
    )
    assert ver_res["status"] == "fail"
    assert any("version mismatch" in m for m in ver_res["mismatches"])


def test_engine_guard_health_and_hang_detector() -> None:
    t = [100.0]

    def fake_clock() -> float:
        return t[0]

    ok = eg.check_health(
        "http://127.0.0.1:8080/health",
        http_get_fn=lambda _u, _to: (200, '{"status":"ok"}'),
        clock_fn=fake_clock,
    )
    assert ok.ok is True
    assert ok.loading is False

    loading = eg.check_health(
        "http://127.0.0.1:8080/health",
        http_get_fn=lambda _u, _to: (503, '{"status":"loading model"}'),
        clock_fn=fake_clock,
    )
    assert loading.ok is False
    assert loading.loading is True

    def raise_timeout(_u: str, _to: float) -> tuple[int, str]:
        raise TimeoutError("timed out")

    err = eg.check_health("http://127.0.0.1:8080/health", http_get_fn=raise_timeout, clock_fn=fake_clock)
    assert err.ok is False
    assert "TimeoutError" in (err.error or "")

    det = eg.HangDetector(max_consecutive_failures=3, startup_grace_s=60.0, stall_timeout_s=30.0)
    # Loading inside grace period does not trigger restart
    assert det.evaluate(now_mono=10.0, started_mono=0.0, process_alive=True, health=loading).should_restart is False
    # Loading past grace counts toward failure streak
    assert det.evaluate(now_mono=70.0, started_mono=0.0, process_alive=True, health=loading).should_restart is False
    assert det.evaluate(now_mono=80.0, started_mono=0.0, process_alive=True, health=err).should_restart is False
    hang = det.evaluate(now_mono=90.0, started_mono=0.0, process_alive=True, health=err)
    assert hang.should_restart is True
    assert hang.reason == "health_timeout_streak"
    # Dead process triggers immediate restart
    det.reset()
    exited = det.evaluate(now_mono=95.0, started_mono=0.0, process_alive=False, health=None)
    assert exited.should_restart is True
    assert exited.reason == "process_exited"
    # Progress stall triggers restart after grace
    det.reset()
    stall = det.evaluate(now_mono=100.0, started_mono=0.0, process_alive=True, health=ok, last_progress_mono=60.0)
    assert stall.should_restart is True
    assert stall.reason == "progress_stall"


def test_heartbeat_jsonl_logging_and_summary(tmp_path: Path) -> None:
    log_path = tmp_path / "soak.jsonl"

    class FakeGpu:
        def read(self) -> dict[str, Any]:
            return {
                "vram_used_mb": 4698.0,
                "vram_total_mb": 6144.0,
                "vram_free_mb": 1446.0,
                "gpu_util_pct": 85,
                "gpu_temp_c": 68.5,
                "gpu_power_w": 55.2,
                "gpu_power_limit_w": 75.0,
                "gpu_source": "pynvml",
            }

    class FakePdh:
        def read(self) -> tuple[float | None, float | None]:
            return 142.5, 18.0

    with eg.JsonlHeartbeatLogger(log_path) as logger:
        s1 = eg.collect_heartbeat_sample(
            server_pid=1234,
            health_url="http://127.0.0.1:8080/health",
            gpu_reader=FakeGpu(),  # type: ignore[arg-type]
            pdh_reader=FakePdh(),  # type: ignore[arg-type]
            memory_fn=lambda: {
                "commit_used_gb": 19.2,
                "commit_limit_gb": 26.5,
                "commit_headroom_gb": 7.3,
                "commit_pct": 72.5,
                "ram_used_gb": 22.8,
                "ram_avail_gb": 0.9,
                "ram_total_gb": 23.69,
                "sys_cache_gb": 12.1,
            },
            disk_fn=lambda drv: {"free_gb": 12.3 if drv.startswith("C") else 124.0},
            proc_fn=lambda pid: {"pid": pid, "alive": True, "uptime_s": 420.0, "rss_mb": 1800.0, "cpu_pct": 120.0},
            http_get_fn=lambda _u, _to: (200, '{"status":"ok"}'),
        )
        logger.write_heartbeat(s1)
        ev = logger.write_event("restart_succeeded", attempt=1)

    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["record_type"] == "heartbeat"
    assert lines[0]["vram_used_mb"] == 4698.0
    assert lines[0]["hard_page_faults_s"] == 142.5
    assert lines[0]["c_free_gb"] == 12.3
    assert lines[0]["d_free_gb"] == 124.0
    assert lines[0]["health"]["ok"] is True
    assert lines[1]["event"] == "restart_succeeded"

    summary = eg.summarize_heartbeats([s1], [ev])
    assert summary["samples"] == 1
    assert summary["health_ok"] == 1
    assert summary["restarts_succeeded"] == 1
    assert summary["vram_peak_mb"] == 4698.0
    assert summary["commit_peak_gb"] == 19.2
    assert summary["hard_page_faults_peak_s"] == 142.5


def test_bounded_restart_manager_respects_budget_and_preflight(tmp_path: Path) -> None:
    log_path = tmp_path / "restart.jsonl"
    now = [0.0]
    sleeps: list[float] = []
    stops: list[int] = []
    spawns: list[int] = []

    class FakeProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid

        def poll(self) -> int | None:
            return None

    poll_count = [0]

    def fake_health(_url: str) -> eg.HealthResult:
        poll_count[0] += 1
        return eg.HealthResult(ok=poll_count[0] >= 2, loading=poll_count[0] < 2, status_code=200 if poll_count[0] >= 2 else 503)

    with eg.JsonlHeartbeatLogger(log_path) as logger:
        mgr = eg.BoundedRestartManager(
            command=["llama-server.exe", "-m", "mock.gguf"],
            health_url="http://127.0.0.1:8080/health",
            logger=logger,
            max_restarts=2,
            window_s=3600.0,
            backoff_base_s=2.0,
            backoff_max_s=10.0,
            startup_timeout_s=30.0,
            readiness_poll_s=1.0,
            preflight_fn=lambda: {"passed": True, "failures": []},
            stop_fn=lambda proc, _g, _k: (stops.append(proc.pid), False)[1],
            spawn_fn=lambda _cmd: (spawns.append(len(spawns) + 1), FakeProc(9000 + len(spawns)))[1],
            health_fn=fake_health,
            clock_fn=lambda: now[0],
            sleep_fn=lambda s: (sleeps.append(s), now.__setitem__(0, now[0] + s))[1],
        )

        # Restart 1 succeeds after 1 loading poll
        r1, p1 = mgr.restart(FakeProc(1001), reason="health_timeout_streak")
        assert r1.succeeded is True
        assert r1.new_pid == 9001
        assert stops == [1001]
        assert sleeps[0] == 2.0

        # Restart 2 refuses because preflight failed
        mgr._preflight_fn = lambda: {"passed": False, "failures": ["C: free 4.0 GB < 10.0 GB"]}
        r2, p2 = mgr.restart(p1, reason="process_exited")
        assert r2.succeeded is False
        assert r2.reason == "preflight_refused"
        assert p2 is None

        # Restart 3 hits max_restarts=2 budget
        r3, _ = mgr.restart(None, reason="process_exited")
        assert r3.succeeded is False
        assert r3.reason == "budget_exhausted"
        assert len(spawns) == 1

    events = [json.loads(line)["event"] for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert "restart_attempt" in events
    assert "restart_succeeded" in events
    assert "preflight_refused" in events
    assert "budget_exhausted" in events


def test_real_engine_pin_file_schema() -> None:
    pin_file = Path(__file__).resolve().parents[2] / "configs" / "engine_pin.json"
    data = json.loads(pin_file.read_text(encoding="utf-8"))
    assert data["schema_version"] == "engine-pin-v1"
    assert data["expected_version"]["build"] == "b13604"
    assert data["expected_version"]["commit"] == "eab7ba7ff"
    names = {entry["name"] for entry in data["files"]}
    assert {"llama-server.exe", "llama-server-impl.dll", "ggml-cuda.dll"} <= names
    for entry in data["files"]:
        assert len(entry["sha256"]) == 64
        assert int(entry["size_bytes"]) > 0


def test_preflight_cli_refusal_and_print_status_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    deps, pin = _healthy_deps(tmp_path)
    deps.disk_fn = lambda drv: {
        "drive": drv.rstrip("\\"),
        "total_gb": 200.0,
        "used_gb": 195.0,
        "free_gb": 5.0 if drv.upper().startswith("C") else 120.0,
        "used_pct": 97.5,
    }
    orig = pf.run_preflight
    monkeypatch.setattr(pf, "run_preflight", lambda **kw: orig(**{**kw, "deps": deps}))

    rc_refuse = pf.main(["--pin-path", str(pin), "--json"])
    assert rc_refuse == pf.EXIT_REFUSED
    payload_refuse = json.loads(capsys.readouterr().out)
    assert payload_refuse["passed"] is False
    assert any("C:" in msg for msg in payload_refuse["failures"])

    rc_status = pf.main(["--pin-path", str(pin), "--print-status", "--json"])
    assert rc_status == pf.EXIT_PASS
    payload_status = json.loads(capsys.readouterr().out)
    assert payload_status["passed"] is False


def test_default_stop_supports_psutil_process_timeout() -> None:
    import psutil

    actions: list[str] = []

    class FakePsutilProc(psutil.Process):
        def __init__(self) -> None:  # type: ignore[super-init-not-called]
            pass

        def is_running(self) -> bool:
            return True

        def status(self) -> str:
            return psutil.STATUS_RUNNING

        def terminate(self) -> None:
            actions.append("terminate")

        def kill(self) -> None:
            actions.append("kill")

        def wait(self, timeout: float | None = None) -> int:
            actions.append(f"wait:{timeout}")
            if actions.count("kill") == 0:
                raise psutil.TimeoutExpired(seconds=timeout or 0)
            return -9

    mgr = eg.BoundedRestartManager(command=["noop"], health_url="http://127.0.0.1:8080/health")
    force_killed = mgr._default_stop(FakePsutilProc(), 1.0, 2.0)
    assert force_killed is True
    assert actions == ["terminate", "wait:1.0", "kill", "wait:2.0"]


def test_summarize_heartbeats_uses_event_counts() -> None:
    summary = eg.summarize_heartbeats(
        [{"vram_used_mb": 4100.0, "health": {"ok": True}}],
        event_counts={"restart_succeeded": 2, "preflight_refused": 1},
    )
    assert summary["restarts_succeeded"] == 2
    assert summary["restarts_failed"] == 1
    assert summary["health_ok"] == 1


def test_monitor_loop_restart_does_not_reset_soak_duration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log_path = tmp_path / "soak_timer.jsonl"
    clock = [0.0]
    seen_started_mono: list[float] = []
    restart_calls = [0]

    class NoopReader:
        def close(self) -> None:
            pass

    monkeypatch.setattr(eg, "GpuTelemetryReader", NoopReader)
    monkeypatch.setattr(eg, "PdhPageFaultReader", NoopReader)
    monkeypatch.setattr(eg.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(eg.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))

    # Simulate process dying at t=90s inside a 100s soak; restart succeeds at t=90s.
    def fake_sample(**_kw: Any) -> dict[str, Any]:
        alive = clock[0] != 90.0
        return {
            "ts_utc": "2026-12-23T00:00:00Z",
            "mono_s": clock[0],
            "server_pid": 100 if restart_calls[0] == 0 else 200,
            "server_alive": alive,
            "vram_used_mb": 4000.0,
            "health": {"ok": alive, "loading": False, "status_code": 200 if alive else None, "latency_ms": 10.0, "body_status": "ok" if alive else None, "error": None if alive else "dead", "url": "http://127.0.0.1:8080/health"},
        }

    orig_eval = eg.HangDetector.evaluate

    def spy_eval(self: eg.HangDetector, **kw: Any) -> eg.HangStatus:
        seen_started_mono.append(kw["started_mono"])
        return orig_eval(self, **kw)

    class FakeRestartMgr:
        def __init__(self, **_kw: Any) -> None:
            pass

        def restart(self, _proc: Any, *, reason: str) -> tuple[eg.RestartResult, Any]:
            restart_calls[0] += 1
            return eg.RestartResult(True, reason, 1, new_pid=200), object()

    monkeypatch.setattr(eg, "collect_heartbeat_sample", fake_sample)
    monkeypatch.setattr(eg.HangDetector, "evaluate", spy_eval)
    monkeypatch.setattr(eg, "BoundedRestartManager", FakeRestartMgr)

    rc = eg._run_monitor_loop(
        mode="watch",
        log_jsonl=str(log_path),
        health_url="http://127.0.0.1:8080/health",
        pid=100,
        interval_s=10.0,
        duration_s=100.0,
        max_samples=None,
        health_timeout_s=1.0,
        max_consecutive_failures=3,
        max_health_latency_ms=15000.0,
        startup_grace_s=30.0,
        stall_timeout_s=None,
        allow_restart=True,
        restart_cmd=["mock-llama-server"],
        max_restarts=2,
        pin_path=None,
    )
    assert rc == eg.EXIT_PASS
    assert restart_calls[0] == 1
    # Loop MUST stop at t=100s (NOT t=190s after restart reset)!
    assert clock[0] == 100.0
    # First ticks used initial proc_started_mono=0.0; post-restart tick used 90.0.
    assert seen_started_mono[0] == 0.0
    assert seen_started_mono[-1] == 90.0
