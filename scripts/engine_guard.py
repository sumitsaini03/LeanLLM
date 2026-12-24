#!/usr/bin/env python3
"""Soak heartbeat logger, health check, hang detector, and bounded restart harness.

Designed to supervise llama-server / Strata during long soak runs while keeping all
side-effects injectable so unit tests run with mocked processes/HTTP and zero GPU load.

By default, `watch` is observe-only; automatic restarts require both `--allow-restart`
and `--restart-cmd-json` (plus optional preflight gating before every respawn).
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import ctypes.wintypes as wt
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.preflight import (  # noqa: E402
    DEFAULT_PIN_PATH,
    EXIT_PASS,
    EXIT_REFUSED,
    _read_disk,
    _read_gpu_nvidia_smi,
    read_memory_status,
    run_preflight,
    verify_engine_pin,
)

_MIB = 1024 ** 2
_GIB = 1024 ** 3


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


class PdhPageFaultReader:
    """Zero-subprocess Win32 PDH reader for hard page faults (\\Memory\\Pages Input/sec)."""

    PDH_FMT_DOUBLE = 0x00000200

    def __init__(self) -> None:
        self._query = ctypes.c_void_p()
        self._pages_in = ctypes.c_void_p()
        self._page_reads = ctypes.c_void_p()
        self._ready = False
        self._primed = False
        self._pdh: Any = None
        self._val_cls: Any = None
        if sys.platform != "win32":
            return
        try:
            pdh = ctypes.WinDLL("pdh")
            pdh.PdhOpenQueryW.argtypes = [wt.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
            pdh.PdhOpenQueryW.restype = ctypes.c_long
            pdh.PdhAddEnglishCounterW.argtypes = [
                ctypes.c_void_p,
                wt.LPCWSTR,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            pdh.PdhAddEnglishCounterW.restype = ctypes.c_long
            pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
            pdh.PdhCollectQueryData.restype = ctypes.c_long
            pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
            pdh.PdhCloseQuery.restype = ctypes.c_long

            class _PDH_FMT_COUNTERVALUE(ctypes.Structure):
                class _UNION(ctypes.Union):
                    _fields_ = [
                        ("longValue", ctypes.c_long),
                        ("doubleValue", ctypes.c_double),
                        ("largeValue", ctypes.c_longlong),
                    ]

                _fields_ = [("CStatus", wt.DWORD), ("u", _UNION)]

            self._val_cls = _PDH_FMT_COUNTERVALUE
            pdh.PdhGetFormattedCounterValue.argtypes = [
                ctypes.c_void_p,
                wt.DWORD,
                ctypes.POINTER(wt.DWORD),
                ctypes.POINTER(_PDH_FMT_COUNTERVALUE),
            ]
            pdh.PdhGetFormattedCounterValue.restype = ctypes.c_long

            if pdh.PdhOpenQueryW(None, None, ctypes.byref(self._query)) != 0:
                return
            if pdh.PdhAddEnglishCounterW(self._query, r"\Memory\Pages Input/sec", None, ctypes.byref(self._pages_in)) != 0:
                pdh.PdhCloseQuery(self._query)
                return
            pdh.PdhAddEnglishCounterW(self._query, r"\Memory\Page Reads/sec", None, ctypes.byref(self._page_reads))
            self._pdh = pdh
            self._ready = True
            if pdh.PdhCollectQueryData(self._query) == 0:
                self._primed = True
        except Exception:
            self._ready = False

    def read(self) -> tuple[float | None, float | None]:
        if not self._ready:
            return None, None
        try:
            if self._pdh.PdhCollectQueryData(self._query) != 0:
                return None, None
            if not self._primed:
                self._primed = True
                return None, None
            val_in = self._val_cls()
            status = self._pdh.PdhGetFormattedCounterValue(
                self._pages_in, self.PDH_FMT_DOUBLE, None, ctypes.byref(val_in)
            )
            hard_faults = (
                round(max(0.0, float(val_in.u.doubleValue)), 1)
                if status == 0 and val_in.CStatus in (0, 1)
                else None
            )
            page_reads = None
            if self._page_reads.value:
                val_rd = self._val_cls()
                st2 = self._pdh.PdhGetFormattedCounterValue(
                    self._page_reads, self.PDH_FMT_DOUBLE, None, ctypes.byref(val_rd)
                )
                if st2 == 0 and val_rd.CStatus in (0, 1):
                    page_reads = round(max(0.0, float(val_rd.u.doubleValue)), 1)
            return hard_faults, page_reads
        except Exception:
            return None, None

    def close(self) -> None:
        if self._ready and self._query.value:
            with contextlib.suppress(Exception):
                self._pdh.PdhCloseQuery(self._query)
        self._ready = False


class GpuTelemetryReader:
    """Persistent NVML reader with nvidia-smi fallback for low-overhead soak sampling."""

    def __init__(self) -> None:
        self._pynvml: Any = None
        self._handle: Any = None
        self._gpu_name: str | None = None
        self._power_limit_w: float | None = None
        self._failed_at: float = -1e9
        self._ready = False

    def _ensure_nvml(self) -> bool:
        if self._ready:
            return True
        if (time.monotonic() - self._failed_at) < 30.0:
            return False
        try:
            import pynvml  # type: ignore[import-untyped]

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            raw_name = pynvml.nvmlDeviceGetName(handle)
            self._gpu_name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
            try:
                self._power_limit_w = round(float(pynvml.nvmlDeviceGetEnforcedPowerLimit(handle)) / 1000.0, 1)
            except Exception:
                self._power_limit_w = None
            self._pynvml = pynvml
            self._handle = handle
            self._ready = True
            return True
        except Exception:
            self._failed_at = time.monotonic()
            self._ready = False
            return False

    def read(self) -> dict[str, Any]:
        if self._ensure_nvml():
            try:
                pynvml = self._pynvml
                handle = self._handle
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                temp_c = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
                power_w = None
                with contextlib.suppress(Exception):
                    power_w = round(float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0, 2)
                return {
                    "gpu_name": self._gpu_name,
                    "vram_total_mb": round(mem.total / _MIB, 1),
                    "vram_used_mb": round(mem.used / _MIB, 1),
                    "vram_free_mb": round(mem.free / _MIB, 1),
                    "gpu_util_pct": int(util.gpu),
                    "gpu_temp_c": round(temp_c, 1),
                    "gpu_power_w": power_w,
                    "gpu_power_limit_w": self._power_limit_w,
                    "gpu_source": "pynvml",
                }
            except Exception:
                self.close()
                self._failed_at = time.monotonic()

        fallback = _read_gpu_nvidia_smi()
        if fallback is not None:
            return fallback
        return {
            "gpu_name": None,
            "vram_total_mb": None,
            "vram_used_mb": None,
            "vram_free_mb": None,
            "gpu_util_pct": None,
            "gpu_temp_c": None,
            "gpu_power_w": None,
            "gpu_power_limit_w": None,
            "gpu_source": "unavailable",
        }

    def close(self) -> None:
        if self._ready and self._pynvml is not None:
            with contextlib.suppress(Exception):
                self._pynvml.nvmlShutdown()
        self._ready = False
        self._pynvml = None
        self._handle = None


@dataclass
class HealthResult:
    ok: bool
    loading: bool = False
    status_code: int | None = None
    latency_ms: float | None = None
    body_status: str | None = None
    error: str | None = None
    url: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_health(
    url: str,
    *,
    timeout_s: float = 5.0,
    http_get_fn: Callable[[str, float], tuple[int, str]] | None = None,
    clock_fn: Callable[[], float] = time.monotonic,
) -> HealthResult:
    """Probe engine `/health` endpoint and classify healthy / loading / error."""
    t0 = clock_fn()
    try:
        if http_get_fn is not None:
            status_code, body_text = http_get_fn(url, timeout_s)
        else:
            resp = httpx.get(url, timeout=timeout_s)
            status_code, body_text = int(resp.status_code), resp.text
    except Exception as exc:
        latency_ms = round((clock_fn() - t0) * 1000.0, 1)
        return HealthResult(
            ok=False,
            loading=False,
            status_code=None,
            latency_ms=latency_ms,
            error=f"{type(exc).__name__}: {exc}",
            url=url,
        )

    latency_ms = round((clock_fn() - t0) * 1000.0, 1)
    body_status = None
    if body_text:
        try:
            parsed = json.loads(body_text)
            if isinstance(parsed, dict) and parsed.get("status") is not None:
                body_status = str(parsed["status"]).strip().lower()
        except json.JSONDecodeError:
            body_status = None

    if status_code == 503 and body_status and "loading" in body_status:
        return HealthResult(ok=False, loading=True, status_code=status_code, latency_ms=latency_ms, body_status=body_status, error="loading", url=url)
    if body_status and "loading" in body_status:
        return HealthResult(ok=False, loading=True, status_code=status_code, latency_ms=latency_ms, body_status=body_status, error="loading", url=url)
    if 200 <= status_code < 300 and (body_status is None or body_status in {"ok", "healthy", "ready"}):
        return HealthResult(ok=True, loading=False, status_code=status_code, latency_ms=latency_ms, body_status=body_status or "ok", url=url)
    return HealthResult(
        ok=False,
        loading=False,
        status_code=status_code,
        latency_ms=latency_ms,
        body_status=body_status,
        error=f"HTTP {status_code}" + (f" status={body_status}" if body_status else ""),
        url=url,
    )


def inspect_process(pid: int | None) -> dict[str, Any]:
    """Return alive/uptime/RSS/CPU snapshot for a given PID (None if unmanaged)."""
    if pid is None:
        return {"pid": None, "alive": None, "uptime_s": None, "rss_mb": None, "cpu_pct": None}
    try:
        proc = psutil.Process(int(pid))
        if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
            return {"pid": int(pid), "alive": False, "uptime_s": None, "rss_mb": None, "cpu_pct": None}
        create_ts = proc.create_time()
        uptime_s = round(max(0.0, time.time() - create_ts), 1)
        rss_mb = round(proc.memory_info().rss / _MIB, 1)
        cpu_pct = round(float(proc.cpu_percent(interval=None)), 1)
        return {"pid": int(pid), "alive": True, "uptime_s": uptime_s, "rss_mb": rss_mb, "cpu_pct": cpu_pct}
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return {"pid": int(pid), "alive": False, "uptime_s": None, "rss_mb": None, "cpu_pct": None}


@dataclass
class HangStatus:
    should_restart: bool
    reason: str
    consecutive_failures: int
    process_alive: bool | None
    detail: str


class HangDetector:
    """Tracks process exit, startup grace, consecutive health failures, and progress stalls."""

    def __init__(
        self,
        *,
        max_consecutive_failures: int = 3,
        max_health_latency_ms: float = 15000.0,
        startup_grace_s: float = 120.0,
        stall_timeout_s: float | None = None,
    ) -> None:
        self.max_consecutive_failures = max(1, int(max_consecutive_failures))
        self.max_health_latency_ms = float(max_health_latency_ms)
        self.startup_grace_s = max(0.0, float(startup_grace_s))
        self.stall_timeout_s = float(stall_timeout_s) if stall_timeout_s is not None else None
        self.consecutive_failures = 0

    def reset(self) -> None:
        self.consecutive_failures = 0

    def evaluate(
        self,
        *,
        now_mono: float,
        started_mono: float,
        process_alive: bool | None,
        health: HealthResult | None,
        last_progress_mono: float | None = None,
    ) -> HangStatus:
        if process_alive is False:
            self.consecutive_failures += 1
            return HangStatus(
                should_restart=True,
                reason="process_exited",
                consecutive_failures=self.consecutive_failures,
                process_alive=False,
                detail="Managed server process is no longer running",
            )

        elapsed_s = max(0.0, now_mono - started_mono)

        if health is not None:
            if health.loading and elapsed_s < self.startup_grace_s:
                self.consecutive_failures = 0
                return HangStatus(
                    should_restart=False,
                    reason="loading_grace",
                    consecutive_failures=0,
                    process_alive=process_alive,
                    detail=f"Model loading within startup grace ({elapsed_s:.1f}s / {self.startup_grace_s:.1f}s)",
                )
            too_slow = health.ok and health.latency_ms is not None and health.latency_ms > self.max_health_latency_ms
            if health.ok and not too_slow:
                self.consecutive_failures = 0
            else:
                self.consecutive_failures += 1
                err_detail = (
                    f"health latency {health.latency_ms:.1f}ms > {self.max_health_latency_ms:.1f}ms"
                    if too_slow
                    else (health.error or "unhealthy response")
                )
                if self.consecutive_failures >= self.max_consecutive_failures:
                    return HangStatus(
                        should_restart=True,
                        reason="health_timeout_streak" if not too_slow else "health_latency_streak",
                        consecutive_failures=self.consecutive_failures,
                        process_alive=process_alive,
                        detail=f"{self.consecutive_failures} consecutive failures ({err_detail})",
                    )
                return HangStatus(
                    should_restart=False,
                    reason="health_warning",
                    consecutive_failures=self.consecutive_failures,
                    process_alive=process_alive,
                    detail=err_detail,
                )

        if (
            self.stall_timeout_s is not None
            and last_progress_mono is not None
            and elapsed_s >= self.startup_grace_s
            and (now_mono - last_progress_mono) >= self.stall_timeout_s
        ):
            age_s = now_mono - last_progress_mono
            return HangStatus(
                should_restart=True,
                reason="progress_stall",
                consecutive_failures=self.consecutive_failures,
                process_alive=process_alive,
                detail=f"No decode progress for {age_s:.1f}s (>= {self.stall_timeout_s:.1f}s)",
            )

        return HangStatus(
            should_restart=False,
            reason="healthy",
            consecutive_failures=0,
            process_alive=process_alive,
            detail="OK",
        )


class JsonlHeartbeatLogger:
    """Append-only structured JSONL logger flushed after every record."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path is not None else None
        self.record_count = 0
        self.event_counts: dict[str, int] = {}
        self._warned_c_drive = False
        self._fh: Any = None
        if self.path is not None:
            drive, _ = os.path.splitdrive(os.path.abspath(str(self.path)))
            if drive.upper() == "C:":
                self._warned_c_drive = True
                print(
                    f"WARN: heartbeat log path is on C: ({self.path}); prefer D:\\ for soak logs",
                    file=sys.stderr,
                )
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("a", encoding="utf-8")

    @property
    def warned_c_drive(self) -> bool:
        return self._warned_c_drive

    def _emit(self, record: dict[str, Any]) -> dict[str, Any]:
        line = json.dumps(record, separators=(",", ":"), sort_keys=False)
        if self._fh is not None:
            self._fh.write(line + "\n")
            self._fh.flush()
        else:
            print(line, flush=True)
        self.record_count += 1
        return record

    def write_heartbeat(self, sample: dict[str, Any]) -> dict[str, Any]:
        return self._emit({"record_type": "heartbeat", **sample})

    def write_event(self, event: str, **fields: Any) -> dict[str, Any]:
        self.event_counts[event] = self.event_counts.get(event, 0) + 1
        return self._emit({"record_type": "event", "ts_utc": _utc_now_iso(), "event": event, **fields})

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "JsonlHeartbeatLogger":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def collect_heartbeat_sample(
    *,
    server_pid: int | None = None,
    health_url: str | None = None,
    health_timeout_s: float = 5.0,
    gpu_reader: GpuTelemetryReader | None = None,
    pdh_reader: PdhPageFaultReader | None = None,
    memory_fn: Callable[[], dict[str, Any]] | None = None,
    disk_fn: Callable[[str], dict[str, Any] | None] | None = None,
    proc_fn: Callable[[int | None], dict[str, Any]] | None = None,
    http_get_fn: Callable[[str, float], tuple[int, str]] | None = None,
    clock_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Collect one complete structured heartbeat snapshot (GPU, commit, RAM, disk, PDH, PID, health)."""
    mem = (memory_fn or read_memory_status)()
    df = disk_fn or _read_disk
    disk_c = df("C:\\")
    disk_d = df("D:\\")
    gpu = gpu_reader.read() if gpu_reader is not None else {
        "gpu_name": None,
        "vram_total_mb": None,
        "vram_used_mb": None,
        "vram_free_mb": None,
        "gpu_util_pct": None,
        "gpu_temp_c": None,
        "gpu_power_w": None,
        "gpu_power_limit_w": None,
        "gpu_source": "unavailable",
    }
    hard_faults_s, page_reads_s = pdh_reader.read() if pdh_reader is not None else (None, None)
    proc = (proc_fn or inspect_process)(server_pid)
    health = check_health(health_url, timeout_s=health_timeout_s, http_get_fn=http_get_fn, clock_fn=clock_fn) if health_url else None

    return {
        "ts_utc": _utc_now_iso(),
        "mono_s": round(clock_fn(), 3),
        "server_pid": proc.get("pid"),
        "server_alive": proc.get("alive"),
        "server_uptime_s": proc.get("uptime_s"),
        "server_rss_mb": proc.get("rss_mb"),
        "server_cpu_pct": proc.get("cpu_pct"),
        "vram_used_mb": gpu.get("vram_used_mb"),
        "vram_total_mb": gpu.get("vram_total_mb"),
        "vram_free_mb": gpu.get("vram_free_mb"),
        "gpu_util_pct": gpu.get("gpu_util_pct"),
        "gpu_temp_c": gpu.get("gpu_temp_c"),
        "gpu_power_w": gpu.get("gpu_power_w"),
        "gpu_power_limit_w": gpu.get("gpu_power_limit_w"),
        "gpu_source": gpu.get("gpu_source"),
        "commit_used_gb": mem.get("commit_used_gb"),
        "commit_limit_gb": mem.get("commit_limit_gb"),
        "commit_headroom_gb": mem.get("commit_headroom_gb"),
        "commit_pct": mem.get("commit_pct"),
        "ram_used_gb": mem.get("ram_used_gb"),
        "ram_avail_gb": mem.get("ram_avail_gb"),
        "ram_total_gb": mem.get("ram_total_gb"),
        "sys_cache_gb": mem.get("sys_cache_gb"),
        "c_free_gb": disk_c.get("free_gb") if disk_c else None,
        "d_free_gb": disk_d.get("free_gb") if disk_d else None,
        "hard_page_faults_s": hard_faults_s,
        "page_reads_s": page_reads_s,
        "health": health.to_dict() if health is not None else None,
    }


@dataclass
class RestartResult:
    succeeded: bool
    reason: str
    attempt_number: int
    new_pid: int | None = None
    backoff_s: float = 0.0
    force_killed: bool = False
    error: str | None = None


class BoundedRestartManager:
    """Bounded, preflight-gated graceful restart helper with exponential backoff."""

    def __init__(
        self,
        *,
        command: list[str],
        health_url: str,
        logger: JsonlHeartbeatLogger | None = None,
        max_restarts: int = 3,
        window_s: float | None = 3600.0,
        backoff_base_s: float = 5.0,
        backoff_max_s: float = 60.0,
        graceful_timeout_s: float = 15.0,
        kill_timeout_s: float = 5.0,
        startup_timeout_s: float = 180.0,
        readiness_poll_s: float = 2.0,
        preflight_fn: Callable[[], dict[str, Any]] | None = None,
        stop_fn: Callable[[Any, float, float], bool] | None = None,
        spawn_fn: Callable[[list[str]], Any] | None = None,
        health_fn: Callable[[str], HealthResult] | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.command = list(command)
        self.health_url = health_url
        self.logger = logger
        self.max_restarts = max(0, int(max_restarts))
        self.window_s = float(window_s) if window_s is not None else None
        self.backoff_base_s = max(0.0, float(backoff_base_s))
        self.backoff_max_s = max(self.backoff_base_s, float(backoff_max_s))
        self.graceful_timeout_s = max(0.1, float(graceful_timeout_s))
        self.kill_timeout_s = max(0.1, float(kill_timeout_s))
        self.startup_timeout_s = max(0.1, float(startup_timeout_s))
        self.readiness_poll_s = max(0.01, float(readiness_poll_s))
        self._preflight_fn = preflight_fn
        self._stop_fn = stop_fn or self._default_stop
        self._spawn_fn = spawn_fn or self._default_spawn
        self._health_fn = health_fn or (lambda url: check_health(url, timeout_s=5.0))
        self._clock_fn = clock_fn
        self._sleep_fn = sleep_fn
        self._attempt_times: list[float] = []
        self.total_restarts = 0

    def _log(self, event: str, **fields: Any) -> None:
        if self.logger is not None:
            self.logger.write_event(event, **fields)

    def _default_stop(self, proc: Any, graceful_timeout_s: float, kill_timeout_s: float) -> bool:
        if proc is None:
            return False
        if isinstance(proc, psutil.Process):
            try:
                if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
                    return False
                proc.terminate()
                try:
                    proc.wait(timeout=graceful_timeout_s)
                    return False
                except psutil.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=kill_timeout_s)
                    return True
            except psutil.NoSuchProcess:
                return False
        if proc.poll() is not None:
            return False
        proc.terminate()
        try:
            proc.wait(timeout=graceful_timeout_s)
            return False
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=kill_timeout_s)
            return True

    def _default_spawn(self, command: list[str]) -> subprocess.Popen[bytes]:
        return subprocess.Popen(command)

    def _prune_window(self, now_mono: float) -> None:
        if self.window_s is None:
            return
        cutoff = now_mono - self.window_s
        self._attempt_times = [ts for ts in self._attempt_times if ts >= cutoff]

    def can_restart(self) -> bool:
        self._prune_window(self._clock_fn())
        return len(self._attempt_times) < self.max_restarts

    def restart(self, current_proc: Any, *, reason: str) -> tuple[RestartResult, Any]:
        if not self.command:
            self._log("restart_failed", reason=reason, error="empty restart command")
            return RestartResult(False, reason, self.total_restarts, error="empty restart command"), current_proc

        now_mono = self._clock_fn()
        self._prune_window(now_mono)
        if len(self._attempt_times) >= self.max_restarts:
            self._log(
                "budget_exhausted",
                reason=reason,
                max_restarts=self.max_restarts,
                window_s=self.window_s,
                total_restarts=self.total_restarts,
            )
            return (
                RestartResult(
                    False,
                    "budget_exhausted",
                    self.total_restarts,
                    error=f"Exceeded restart limit ({self.max_restarts})",
                ),
                current_proc,
            )

        attempt_num = len(self._attempt_times) + 1
        backoff_s = min(self.backoff_max_s, self.backoff_base_s * (2 ** (attempt_num - 1)))
        self._attempt_times.append(now_mono)
        self.total_restarts += 1

        self._log("restart_attempt", attempt=attempt_num, total_restarts=self.total_restarts, reason=reason, backoff_s=backoff_s)

        force_killed = False
        if current_proc is not None:
            try:
                force_killed = bool(self._stop_fn(current_proc, self.graceful_timeout_s, self.kill_timeout_s))
                self._log("process_stopped", attempt=attempt_num, force_killed=force_killed)
            except Exception as exc:
                self._log("restart_failed", attempt=attempt_num, stage="stop", error=f"{type(exc).__name__}: {exc}")
                return (
                    RestartResult(False, reason, attempt_num, backoff_s=backoff_s, error=f"stop failed: {exc}"),
                    current_proc,
                )

        if backoff_s > 0:
            self._sleep_fn(backoff_s)

        if self._preflight_fn is not None:
            pf = self._preflight_fn()
            if not pf.get("passed", False):
                err = "; ".join(pf.get("failures") or ["preflight refused restart"])
                self._log("preflight_refused", attempt=attempt_num, failures=pf.get("failures") or [])
                return (
                    RestartResult(False, "preflight_refused", attempt_num, backoff_s=backoff_s, force_killed=force_killed, error=err),
                    None,
                )

        try:
            new_proc = self._spawn_fn(self.command)
            new_pid = getattr(new_proc, "pid", None)
            self._log("process_spawned", attempt=attempt_num, pid=new_pid, command=self.command)
        except Exception as exc:
            self._log("restart_failed", attempt=attempt_num, stage="spawn", error=f"{type(exc).__name__}: {exc}")
            return (
                RestartResult(False, reason, attempt_num, backoff_s=backoff_s, force_killed=force_killed, error=f"spawn failed: {exc}"),
                None,
            )

        deadline = self._clock_fn() + self.startup_timeout_s
        last_err: str | None = None
        while self._clock_fn() <= deadline:
            if hasattr(new_proc, "poll") and new_proc.poll() is not None:
                last_err = f"spawned process exited immediately (rc={new_proc.poll()})"
                break
            hr = self._health_fn(self.health_url)
            if hr.ok:
                self._log("restart_succeeded", attempt=attempt_num, pid=new_pid, latency_ms=hr.latency_ms)
                return (
                    RestartResult(True, reason, attempt_num, new_pid=new_pid, backoff_s=backoff_s, force_killed=force_killed),
                    new_proc,
                )
            last_err = hr.error or ("loading" if hr.loading else "unhealthy")
            self._sleep_fn(self.readiness_poll_s)

        self._log("restart_failed", attempt=attempt_num, stage="readiness", pid=new_pid, error=last_err)
        return (
            RestartResult(
                False,
                "readiness_timeout",
                attempt_num,
                new_pid=new_pid,
                backoff_s=backoff_s,
                force_killed=force_killed,
                error=last_err or "readiness timeout",
            ),
            new_proc,
        )


def summarize_heartbeats(
    samples: list[dict[str, Any]],
    events: list[dict[str, Any]] | None = None,
    event_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Aggregate peak resource metrics and health counts across heartbeat samples."""
    def _max_num(key: str) -> float | None:
        vals = [float(s[key]) for s in samples if s.get(key) is not None]
        return round(max(vals), 2) if vals else None

    def _avg_num(key: str) -> float | None:
        vals = [float(s[key]) for s in samples if s.get(key) is not None]
        return round(sum(vals) / len(vals), 2) if vals else None

    health_ok = 0
    health_fail = 0
    health_loading = 0
    for s in samples:
        h = s.get("health")
        if not isinstance(h, dict):
            continue
        if h.get("ok"):
            health_ok += 1
        elif h.get("loading"):
            health_loading += 1
        else:
            health_fail += 1

    if event_counts is not None:
        restarts_succeeded = int(event_counts.get("restart_succeeded", 0))
        restarts_failed = sum(
            int(event_counts.get(k, 0))
            for k in ("restart_failed", "preflight_refused", "budget_exhausted")
        )
    else:
        ev = events or []
        restarts_succeeded = sum(1 for e in ev if e.get("event") == "restart_succeeded")
        restarts_failed = sum(1 for e in ev if e.get("event") in {"restart_failed", "preflight_refused", "budget_exhausted"})

    return {
        "samples": len(samples),
        "health_ok": health_ok,
        "health_loading": health_loading,
        "health_fail": health_fail,
        "restarts_succeeded": restarts_succeeded,
        "restarts_failed": restarts_failed,
        "vram_peak_mb": _max_num("vram_used_mb"),
        "commit_peak_gb": _max_num("commit_used_gb"),
        "commit_min_headroom_gb": min((float(s["commit_headroom_gb"]) for s in samples if s.get("commit_headroom_gb") is not None), default=None),
        "ram_peak_gb": _max_num("ram_used_gb"),
        "hard_page_faults_peak_s": _max_num("hard_page_faults_s"),
        "gpu_temp_peak_c": _max_num("gpu_temp_c"),
        "gpu_power_avg_w": _avg_num("gpu_power_w"),
        "gpu_power_peak_w": _max_num("gpu_power_w"),
    }


def _run_monitor_loop(
    *,
    mode: str,
    log_jsonl: str | None,
    health_url: str | None,
    pid: int | None,
    interval_s: float,
    duration_s: float | None,
    max_samples: int | None,
    health_timeout_s: float,
    max_consecutive_failures: int,
    max_health_latency_ms: float,
    startup_grace_s: float,
    stall_timeout_s: float | None,
    allow_restart: bool,
    restart_cmd: list[str] | None,
    max_restarts: int,
    pin_path: str | None,
) -> int:
    stop_requested = False

    def _on_signal(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_signal)
    with contextlib.suppress(AttributeError, ValueError):
        signal.signal(signal.SIGTERM, _on_signal)

    gpu_reader = GpuTelemetryReader()
    pdh_reader = PdhPageFaultReader()
    samples: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    detector = HangDetector(
        max_consecutive_failures=max_consecutive_failures,
        max_health_latency_ms=max_health_latency_ms,
        startup_grace_s=startup_grace_s,
        stall_timeout_s=stall_timeout_s,
    )
    current_proc: Any = None
    managed_pid = pid
    loop_started_mono = time.monotonic()
    proc_started_mono = loop_started_mono
    exit_code = EXIT_PASS

    try:
        with JsonlHeartbeatLogger(log_jsonl) as logger:
            start_ev = logger.write_event(
                "guard_start",
                mode=mode,
                pid=pid,
                health_url=health_url,
                interval_s=interval_s,
                duration_s=duration_s,
            )
            events.append(start_ev)
            if pin_path:
                pin_res = verify_engine_pin(pin_path)
                if pin_res["status"] != "pass":
                    ev = logger.write_event("pin_mismatch", mismatches=pin_res.get("mismatches") or [])
                    events.append(ev)
                    return EXIT_REFUSED

            restart_mgr: BoundedRestartManager | None = None
            if allow_restart and restart_cmd and health_url:
                restart_mgr = BoundedRestartManager(
                    command=restart_cmd,
                    health_url=health_url,
                    logger=logger,
                    max_restarts=max_restarts,
                    preflight_fn=lambda: run_preflight(
                        pin_path=pin_path or DEFAULT_PIN_PATH,
                        verify_pin=bool(pin_path),
                    ),
                )

            events.append(logger.write_event("start", mode=mode, health_url=health_url, pid=managed_pid, allow_restart=bool(restart_mgr)))

            while not stop_requested:
                sample = collect_heartbeat_sample(
                    server_pid=managed_pid,
                    health_url=health_url,
                    health_timeout_s=health_timeout_s,
                    gpu_reader=gpu_reader,
                    pdh_reader=pdh_reader,
                )
                logger.write_heartbeat(sample)
                samples.append(sample)

                if mode == "watch":
                    hr = HealthResult(**sample["health"]) if isinstance(sample.get("health"), dict) else None
                    hang = detector.evaluate(
                        now_mono=time.monotonic(),
                        started_mono=proc_started_mono,
                        process_alive=sample.get("server_alive"),
                        health=hr,
                    )
                    if hang.should_restart:
                        events.append(logger.write_event("hang_detected", reason=hang.reason, detail=hang.detail, consecutive_failures=hang.consecutive_failures))
                        if restart_mgr is not None:
                            proc_to_stop = current_proc
                            if proc_to_stop is None and managed_pid is not None:
                                with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                                    proc_to_stop = psutil.Process(int(managed_pid))
                            res, current_proc = restart_mgr.restart(proc_to_stop, reason=hang.reason)
                            if res.succeeded:
                                managed_pid = res.new_pid
                                proc_started_mono = time.monotonic()
                                detector.reset()
                            else:
                                exit_code = EXIT_REFUSED
                                break
                        else:
                            exit_code = EXIT_REFUSED
                            break

                if max_samples is not None and len(samples) >= max_samples:
                    break
                if duration_s is not None and (time.monotonic() - loop_started_mono) >= duration_s:
                    break
                time.sleep(max(0.05, interval_s))

            summary = summarize_heartbeats(samples, event_counts=logger.event_counts)
            logger.write_event("summary", status="ok" if exit_code == EXIT_PASS else "failed", **summary)
    finally:
        gpu_reader.close()
        pdh_reader.close()

    return exit_code


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LeanLLM-6GB soak heartbeat, health, and bounded restart guard")
    sub = parser.add_subparsers(dest="command", required=True)

    hb = sub.add_parser("heartbeat", help="Capture one or more structured JSONL telemetry heartbeats")
    hb.add_argument("--log-jsonl", default=None, help="Output JSONL path (prefer D:\\; omit for stdout)")
    hb.add_argument("--health-url", default=None, help="Optional engine /health URL")
    hb.add_argument("--pid", type=int, default=None, help="Optional server PID to track")
    hb.add_argument("--interval-s", type=float, default=5.0)
    hb.add_argument("--duration-s", type=float, default=None)
    hb.add_argument("--count", type=int, default=1, help="Number of samples to collect (0 for duration-bounded)")
    hb.add_argument("--health-timeout-s", type=float, default=5.0)

    wt_cmd = sub.add_parser("watch", help="Monitor a running engine with hang detection and optional bounded restarts")
    wt_cmd.add_argument("--health-url", required=True, help="Engine /health URL")
    wt_cmd.add_argument("--pid", type=int, default=None, help="Server PID to monitor")
    wt_cmd.add_argument("--log-jsonl", default=None, help="Output JSONL path (prefer D:\\)")
    wt_cmd.add_argument("--interval-s", type=float, default=10.0)
    wt_cmd.add_argument("--duration-s", type=float, default=None)
    wt_cmd.add_argument("--health-timeout-s", type=float, default=5.0)
    wt_cmd.add_argument("--max-consecutive-failures", type=int, default=3)
    wt_cmd.add_argument("--max-health-latency-ms", type=float, default=15000.0)
    wt_cmd.add_argument("--startup-grace-s", type=float, default=120.0)
    wt_cmd.add_argument("--stall-timeout-s", type=float, default=None)
    wt_cmd.add_argument("--allow-restart", action="store_true", help="Permit bounded restarts when hang is detected")
    wt_cmd.add_argument("--restart-cmd-json", default=None, help="JSON array of command args used when --allow-restart is set")
    wt_cmd.add_argument("--max-restarts", type=int, default=3)
    wt_cmd.add_argument("--verify-pin", action="store_true", help="Verify configs/engine_pin.json before watching")
    wt_cmd.add_argument("--pin-path", default=str(DEFAULT_PIN_PATH))

    vp = sub.add_parser("verify-pin", help="Verify pinned engine binary, DLL hashes, and --version (P15)")
    vp.add_argument("--pin-path", default=str(DEFAULT_PIN_PATH))
    vp.add_argument("--json", action="store_true")
    vp.add_argument("--skip-dll-hashes", action="store_true")
    vp.add_argument("--skip-version-check", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "verify-pin":
        res = verify_engine_pin(
            args.pin_path,
            check_version=not args.skip_version_check,
            check_dlls=not args.skip_dll_hashes,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"Engine Pin [{res['status'].upper()}]: {res.get('expected_build')} ({res.get('expected_commit')})")
            for m in res.get("mismatches") or []:
                print(f"  - FAIL: {m}")
        return EXIT_PASS if res["status"] == "pass" else EXIT_REFUSED

    if args.command == "heartbeat":
        max_samples = None if args.count == 0 else max(1, int(args.count))
        return _run_monitor_loop(
            mode="heartbeat",
            log_jsonl=args.log_jsonl,
            health_url=args.health_url,
            pid=args.pid,
            interval_s=args.interval_s,
            duration_s=args.duration_s,
            max_samples=max_samples,
            health_timeout_s=args.health_timeout_s,
            max_consecutive_failures=3,
            max_health_latency_ms=15000.0,
            startup_grace_s=120.0,
            stall_timeout_s=None,
            allow_restart=False,
            restart_cmd=None,
            max_restarts=0,
            pin_path=None,
        )

    restart_cmd = None
    if args.restart_cmd_json:
        parsed = json.loads(args.restart_cmd_json)
        if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
            raise SystemExit("--restart-cmd-json must be a JSON array of strings")
        restart_cmd = parsed

    return _run_monitor_loop(
        mode="watch",
        log_jsonl=args.log_jsonl,
        health_url=args.health_url,
        pid=args.pid,
        interval_s=args.interval_s,
        duration_s=args.duration_s,
        max_samples=None,
        health_timeout_s=args.health_timeout_s,
        max_consecutive_failures=args.max_consecutive_failures,
        max_health_latency_ms=args.max_health_latency_ms,
        startup_grace_s=args.startup_grace_s,
        stall_timeout_s=args.stall_timeout_s,
        allow_restart=bool(args.allow_restart),
        restart_cmd=restart_cmd,
        max_restarts=args.max_restarts,
        pin_path=args.pin_path if args.verify_pin else None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
