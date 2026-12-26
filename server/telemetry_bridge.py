"""LeanLLM-6GB High-Frequency Telemetry Bridge & OpenAI-Compatible Proxy.

Runs on 127.0.0.1:8787 (default):
  - GET  /                     -> serves root minimalist bento dashboard (index.html)
  - GET  /styles.css, /app.js, /assets/fonts/* -> static assets for bento dashboard
  - GET  /cockpit              -> serves legacy maximalist 3-tab cockpit (server/static/index.html)
  - WS   /ws/telemetry         -> low-latency push stream (1..100 Hz adaptive, ping/pong RTT)
  - GET  /api/hardware         -> instant O(1) snapshot from dual-tier NVML/Win32/disk sampler
  - GET/POST /api/sync_rate    -> inspect or pin hardware telemetry cadence (1|10|50|100 Hz or auto)
  - GET  /api/engine/metrics   -> normalized llama.cpp /metrics or Strata /v1/telemetry (pooled HTTP)
  - GET  /api/recent_runs      -> recent rows from benchmarks/results.csv
  - GET  /api/events           -> SSE live stream of qagent turns through /v1/chat/completions
  - GET/POST /api/active_engine-> read or switch active local engine (llama_cpp | strata)
  - GET  /health, /v1/models, /props -> pooled pass-through for qagent health & n_ctx discovery
  - POST /v1/chat/completions  -> streaming SSE & non-streaming proxy with zero hot-path blocking
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import csv
import ctypes
import ctypes.wintypes as wt
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import psutil
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

REPO_ROOT = Path(__file__).resolve().parent.parent
BENTO_INDEX = REPO_ROOT / "index.html"
BENTO_STYLES = REPO_ROOT / "styles.css"
BENTO_APP = REPO_ROOT / "app.js"
BENTO_FONTS_DIR = (REPO_ROOT / "assets" / "fonts").resolve()
LEGACY_COCKPIT = Path(__file__).resolve().parent / "static" / "index.html"
DEFAULT_CSV_PATH = REPO_ROOT / "benchmarks" / "results.csv"
DEFAULT_EVAL_JSONL = REPO_ROOT / "benchmarks" / "eval_runs.jsonl"
DEFAULT_RUNS_DIR = REPO_ROOT / "benchmarks" / "runs"
DEFAULT_TURNS_JSONL = REPO_ROOT / "benchmarks" / "turns_v2.jsonl"
DEFAULT_BASELINES_JSON = REPO_ROOT / "benchmarks" / "baselines.json"

from server.metrics_core import (
    DEFAULT_COST_PER_KWH_USD,
    GPU_CUDA_CLOCK_MHZ,
    GPU_CUDA_CORES,
    GPU_DENSE_FP16_TC_TFLOPS,
    GPU_DENSE_FP32_TFLOPS,
    GPU_PEAK_MEM_BW_GBS,
    GPU_RIDGE_POINT_FLOP_B,
    GPU_SM_COUNT,
    PCIE_MEASURED_PROBE_GBS,
    SLO_PROFILES,
    SYS_RAM_PEAK_BW_GBS,
    compare_run_summaries,
    compute_goodput_and_output_tps,
    integrate_energy_joules,
    list_run_records,
    load_run_record,
    make_run_id,
    percentile_bundle,
    read_baseline_quant_loss,
    save_run_record,
    summarize_run_turns,
)

# Model active-weight estimates for analytical bandwidth & roofline estimates (explicitly tagged "estimated")
MODEL_ROOFLINE_PROFILES: dict[str, dict[str, float]] = {
    "qwen4-35b-a3b": {"active_params_b": 3.8, "gpu_bytes_per_tok_gb": 0.45, "ram_bytes_per_tok_gb": 1.70, "total_bytes_per_tok_gb": 2.15},
    "qwen3-0.6b": {"active_params_b": 0.6, "gpu_bytes_per_tok_gb": 0.42, "ram_bytes_per_tok_gb": 0.0, "total_bytes_per_tok_gb": 0.42},
}

ALLOWED_SYNC_HZ = (1, 10, 50, 100)
ENGINE_URLS: dict[str, str] = {
    "llama_cpp": os.environ.get("LLAMA_CPP_URL", "http://127.0.0.1:8080").rstrip("/"),
    "strata": os.environ.get("STRATA_URL", "http://127.0.0.1:8095").rstrip("/"),
}
ENGINE_LABELS: dict[str, str] = {
    "llama_cpp": "llama.cpp",
    "strata": "Strata PLE",
}

CSV_COLUMNS = [
    "timestamp",
    "engine",
    "model",
    "quant",
    "kv",
    "ctx",
    "stream",
    "ttft_ms",
    "tpot_ms",
    "prefill_tps",
    "decode_tps",
    "prompt_tokens",
    "completion_tokens",
    "tool_calls",
    "vram_used_mb",
    "vram_total_mb",
    "gpu_util_pct",
    "gpu_temp_c",
    "ram_used_gb",
    "source",
]

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
)
_TEXT_TOOL_RE = re.compile(r"<tool_call>|<function=")

_csv_lock = threading.Lock()
_turns_lock = threading.Lock()
_nvml_state: dict[str, Any] = {
    "initialized": False,
    "failed": False,
    "failed_at": 0.0,
    "module": None,
    "handle": None,
    "gpu_name": None,
    "power_limit_w": None,
    "driver_version": None,
    "last_smi_ts": 0.0,
    "last_smi": None,
}
_win32_psapi = None
_perf_struct_cls = None
_pdh_dll = None


class _PdhPageFaultCounter:
    """Zero-subprocess Win32 PDH reader for hard page faults (\\Memory\\Pages Input/sec)."""

    PDH_FMT_DOUBLE = 0x00000200

    def __init__(self) -> None:
        self._query = ctypes.c_void_p()
        self._pages_in = ctypes.c_void_p()
        self._page_reads = ctypes.c_void_p()
        self._ready = False
        self._primed = False
        if sys.platform != "win32":
            return
        try:
            pdh = ctypes.WinDLL("pdh")
            pdh.PdhOpenQueryW.argtypes = [wt.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
            pdh.PdhOpenQueryW.restype = ctypes.c_long
            pdh.PdhAddEnglishCounterW.argtypes = [ctypes.c_void_p, wt.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
            pdh.PdhAddEnglishCounterW.restype = ctypes.c_long
            pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
            pdh.PdhCollectQueryData.restype = ctypes.c_long
            pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
            pdh.PdhCloseQuery.restype = ctypes.c_long

            class _PDH_FMT_COUNTERVALUE(ctypes.Structure):
                class _UNION(ctypes.Union):
                    _fields_ = [("longValue", ctypes.c_long), ("doubleValue", ctypes.c_double), ("largeValue", ctypes.c_longlong)]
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
            # Page Reads/sec is optional secondary context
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
            status = self._pdh.PdhGetFormattedCounterValue(self._pages_in, self.PDH_FMT_DOUBLE, None, ctypes.byref(val_in))
            hard_faults = round(max(0.0, float(val_in.u.doubleValue)), 1) if status == 0 and val_in.CStatus in (0, 1) else None
            page_reads = None
            if self._page_reads.value:
                val_rd = self._val_cls()
                st2 = self._pdh.PdhGetFormattedCounterValue(self._page_reads, self.PDH_FMT_DOUBLE, None, ctypes.byref(val_rd))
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


class _PdhCpuEnergyCounter:
    """Zero-subprocess non-admin Win32 PDH reader for Windows EMI RAPL package energy.

    Uses \\Energy Meter(RAPL_Package0_PKG)\\Energy (picowatt-hours, exact 64-bit integer)
    and \\Time (milliseconds). Verified non-admin on AMD Ryzen 5 7235HS / Win11.
    1 pWh = 3.6e-9 Joules.
    """

    PDH_FMT_LARGE = 0x00000400
    PWH_TO_JOULES = 3.6e-9
    COUNTER_ENERGY = r"\Energy Meter(RAPL_Package0_PKG)\Energy"
    COUNTER_TIME = r"\Energy Meter(RAPL_Package0_PKG)\Time"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._query = ctypes.c_void_p()
        self._energy_c = ctypes.c_void_p()
        self._time_c = ctypes.c_void_p()
        self._pdh: Any = None
        self._val_cls: Any = None
        self._ready = False
        self._failed_at = 0.0
        self._status = "unavailable"
        self._reason: str | None = "Not initialized"
        self._init()

    def _init(self) -> None:
        if sys.platform != "win32":
            self._ready = False
            self._status = "unavailable"
            self._reason = f"Windows PDH Energy Meter unsupported on {sys.platform}"
            self._failed_at = time.perf_counter()
            return
        try:
            pdh = ctypes.WinDLL("pdh")
            pdh.PdhOpenQueryW.argtypes = [wt.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
            pdh.PdhOpenQueryW.restype = ctypes.c_long
            pdh.PdhAddEnglishCounterW.argtypes = [ctypes.c_void_p, wt.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
            pdh.PdhAddEnglishCounterW.restype = ctypes.c_long
            pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
            pdh.PdhCollectQueryData.restype = ctypes.c_long
            pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
            pdh.PdhCloseQuery.restype = ctypes.c_long

            class _PDH_FMT_COUNTERVALUE(ctypes.Structure):
                class _UNION(ctypes.Union):
                    _fields_ = [("longValue", ctypes.c_long), ("doubleValue", ctypes.c_double), ("largeValue", ctypes.c_longlong)]
                _fields_ = [("CStatus", wt.DWORD), ("u", _UNION)]

            self._val_cls = _PDH_FMT_COUNTERVALUE
            pdh.PdhGetFormattedCounterValue.argtypes = [
                ctypes.c_void_p,
                wt.DWORD,
                ctypes.POINTER(wt.DWORD),
                ctypes.POINTER(_PDH_FMT_COUNTERVALUE),
            ]
            pdh.PdhGetFormattedCounterValue.restype = ctypes.c_long

            query = ctypes.c_void_p()
            rc_open = pdh.PdhOpenQueryW(None, None, ctypes.byref(query))
            if rc_open != 0:
                self._ready = False
                self._status = "blocked"
                self._reason = f"PdhOpenQueryW failed: 0x{rc_open & 0xFFFFFFFF:08x}"
                self._failed_at = time.perf_counter()
                return
            energy_c = ctypes.c_void_p()
            time_c = ctypes.c_void_p()
            rc_e = pdh.PdhAddEnglishCounterW(query, self.COUNTER_ENERGY, None, ctypes.byref(energy_c))
            rc_t = pdh.PdhAddEnglishCounterW(query, self.COUNTER_TIME, None, ctypes.byref(time_c))
            if rc_e != 0 or rc_t != 0:
                pdh.PdhCloseQuery(query)
                self._ready = False
                self._status = "blocked"
                self._reason = (
                    f"RAPL Energy Meter counter unavailable (energy=0x{rc_e & 0xFFFFFFFF:08x}, "
                    f"time=0x{rc_t & 0xFFFFFFFF:08x})"
                )
                self._failed_at = time.perf_counter()
                return
            self._pdh = pdh
            self._query = query
            self._energy_c = energy_c
            self._time_c = time_c
            self._ready = True
            self._status = "available"
            self._reason = None
        except Exception as exc:
            self._ready = False
            self._status = "blocked"
            self._reason = f"PDH RAPL init error: {exc}"
            self._failed_at = time.perf_counter()

    def status_info(self) -> dict[str, Any]:
        return {
            "cpu_power_status": self._status,
            "cpu_power_source": "pdh_rapl_pkg" if self._ready else None,
            "cpu_power_reason": self._reason,
        }

    def read_energy_snapshot(self) -> tuple[int, int] | None:
        """Return (cumulative_energy_pwh, cumulative_time_ms) or None if unavailable."""
        with self._lock:
            if not self._ready:
                if (time.perf_counter() - self._failed_at) < 30.0:
                    return None
                self._init()
                if not self._ready:
                    return None
            try:
                rc = self._pdh.PdhCollectQueryData(self._query)
                if rc != 0:
                    self._reason = f"PdhCollectQueryData failed: 0x{rc & 0xFFFFFFFF:08x}"
                    return None
                val_e = self._val_cls()
                val_t = self._val_cls()
                st_e = self._pdh.PdhGetFormattedCounterValue(self._energy_c, self.PDH_FMT_LARGE, None, ctypes.byref(val_e))
                st_t = self._pdh.PdhGetFormattedCounterValue(self._time_c, self.PDH_FMT_LARGE, None, ctypes.byref(val_t))
                if st_e != 0 or st_t != 0 or val_e.CStatus not in (0, 1) or val_t.CStatus not in (0, 1):
                    return None
                e_pwh = int(val_e.u.largeValue)
                t_ms = int(val_t.u.largeValue)
                if e_pwh < 0 or t_ms < 0:
                    return None
                self._status = "available"
                self._reason = None
                return e_pwh, t_ms
            except Exception as exc:
                self._reason = f"PDH RAPL read error: {exc}"
                return None

    @classmethod
    def compute_delta(
        cls,
        start: tuple[int, int] | None,
        end: tuple[int, int] | None,
        *,
        min_dt_ms: int = 1,
    ) -> tuple[float | None, float | None]:
        """Convert two (energy_pwh, time_ms) snapshots to (energy_j, avg_power_w)."""
        if start is None or end is None:
            return None, None
        de_pwh = end[0] - start[0]
        dt_ms = end[1] - start[1]
        if de_pwh < 0 or dt_ms < min_dt_ms:
            return None, None
        energy_j = de_pwh * cls.PWH_TO_JOULES
        avg_w = energy_j / (dt_ms / 1000.0)
        return round(energy_j, 4), round(avg_w, 2)

    def close(self) -> None:
        with self._lock:
            if self._ready and self._query.value:
                with contextlib.suppress(Exception):
                    self._pdh.PdhCloseQuery(self._query)
            self._ready = False


_cpu_energy_lock = threading.Lock()
_cpu_energy_meter: _PdhCpuEnergyCounter | None = None


def _get_cpu_energy_meter() -> _PdhCpuEnergyCounter:
    global _cpu_energy_meter
    with _cpu_energy_lock:
        if _cpu_energy_meter is None:
            _cpu_energy_meter = _PdhCpuEnergyCounter()
        return _cpu_energy_meter


def _read_gpu_power_w_fast() -> float | None:
    """Fast NVML board power read (microwatts -> watts) for per-request energy integration."""
    if not _ensure_nvml():
        return None
    try:
        pynvml = _nvml_state["module"]
        handle = _nvml_state["handle"]
        return float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
    except Exception:
        return None


class _RequestPowerIntegrator:
    """Samples live GPU board power and reads exact Windows EMI RAPL CPU package energy."""

    def __init__(self, interval_s: float = 0.025) -> None:
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._samples: list[tuple[float, float]] = []
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._cpu_start: tuple[int, int] | None = None
        self._cpu_end: tuple[int, int] | None = None

    def _capture(self) -> None:
        pw = _read_gpu_power_w_fast()
        if pw is not None and pw >= 0.0:
            now = time.perf_counter()
            with self._lock:
                self._samples.append((now, pw))

    def start(self) -> None:
        self._cpu_start = _get_cpu_energy_meter().read_energy_snapshot()
        self._capture()
        self._thread = threading.Thread(target=self._run, name="leanllm-req-pwr", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            self._capture()

    def finish(self) -> tuple[float | None, float | None, int]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.15)
        self._capture()
        self._cpu_end = _get_cpu_energy_meter().read_energy_snapshot()
        with self._lock:
            samples = list(self._samples)
        if len(samples) < 2:
            return None, (round(samples[0][1], 2) if samples else None), len(samples)
        energy_j = integrate_energy_joules(samples)
        dt = samples[-1][0] - samples[0][0]
        avg_w = round(energy_j / dt, 2) if (energy_j is not None and dt > 0) else round(sum(p for _, p in samples) / len(samples), 2)
        return energy_j, avg_w, len(samples)

    def cpu_energy(self) -> tuple[float | None, float | None]:
        """Return (cpu_energy_j, avg_cpu_power_w) measured across the request via RAPL PKG."""
        return _PdhCpuEnergyCounter.compute_delta(self._cpu_start, self._cpu_end, min_dt_ms=1)

if sys.platform == "win32":
    class _PERFORMANCE_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("cb", wt.DWORD),
            ("CommitTotal", ctypes.c_size_t),
            ("CommitLimit", ctypes.c_size_t),
            ("CommitPeak", ctypes.c_size_t),
            ("PhysicalTotal", ctypes.c_size_t),
            ("PhysicalAvailable", ctypes.c_size_t),
            ("SystemCache", ctypes.c_size_t),
            ("KernelTotal", ctypes.c_size_t),
            ("KernelPaged", ctypes.c_size_t),
            ("KernelNonpaged", ctypes.c_size_t),
            ("PageSize", ctypes.c_size_t),
            ("HandleCount", wt.DWORD),
            ("ProcessCount", wt.DWORD),
            ("ThreadCount", wt.DWORD),
        ]

    try:
        _win32_psapi = ctypes.WinDLL("psapi")
        _win32_psapi.GetPerformanceInfo.argtypes = [ctypes.POINTER(_PERFORMANCE_INFORMATION), wt.DWORD]
        _win32_psapi.GetPerformanceInfo.restype = wt.BOOL
        _perf_struct_cls = _PERFORMANCE_INFORMATION
    except Exception:
        _win32_psapi = None
        _perf_struct_cls = None


# ---------------------------------------------------------------------------
# Hardware telemetry (persistent NVML + Win32 kernel + disk I/O + fallback)
# ---------------------------------------------------------------------------

def _ensure_nvml() -> bool:
    if _nvml_state["failed"]:
        # Retry NVML after 30s so transient sleep/wake GPU resets self-heal.
        if (time.perf_counter() - _nvml_state.get("failed_at", 0.0)) < 30.0:
            return False
        _nvml_state["failed"] = False
        _nvml_state["initialized"] = False
    if _nvml_state["initialized"]:
        return True
    try:
        import pynvml  # type: ignore[import-untyped]

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        raw_name = pynvml.nvmlDeviceGetName(handle)
        gpu_name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        power_limit_w = None
        try:
            power_limit_w = round(pynvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0, 1)
        except Exception:
            pass
        driver_version = None
        try:
            raw_drv = pynvml.nvmlSystemGetDriverVersion()
            driver_version = raw_drv.decode("utf-8", errors="replace") if isinstance(raw_drv, bytes) else str(raw_drv)
        except Exception:
            pass
        _nvml_state.update({
            "initialized": True,
            "failed": False,
            "module": pynvml,
            "handle": handle,
            "gpu_name": gpu_name,
            "power_limit_w": power_limit_w,
            "driver_version": driver_version,
        })
        return True
    except Exception:
        _nvml_state["failed"] = True
        _nvml_state["initialized"] = False
        _nvml_state["failed_at"] = time.perf_counter()
        return False


def _read_gpu_pynvml() -> dict[str, Any] | None:
    if not _ensure_nvml():
        return None
    try:
        pynvml = _nvml_state["module"]
        handle = _nvml_state["handle"]
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        used_mb = round(mem.used / (1024 * 1024))
        total_mb = round(mem.total / (1024 * 1024))

        power_w = None
        try:
            power_w = round(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0, 1)
        except Exception:
            pass

        sm_clock = None
        mem_clock = None
        try:
            sm_clock = int(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
            mem_clock = int(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM))
        except Exception:
            pass

        pcie_gen = None
        pcie_width = None
        try:
            pcie_gen = int(pynvml.nvmlDeviceGetCurrPcieLinkGeneration(handle))
            pcie_width = int(pynvml.nvmlDeviceGetCurrPcieLinkWidth(handle))
        except Exception:
            pass

        return {
            "gpu_name": _nvml_state["gpu_name"] or "NVIDIA GPU",
            "driver_version": _nvml_state["driver_version"],
            "vram_used_mb": used_mb,
            "vram_total_mb": total_mb,
            "vram_free_mb": max(0, total_mb - used_mb),
            "gpu_util_pct": int(util.gpu),
            "mem_ctrl_util_pct": int(util.memory),
            "gpu_temp_c": round(float(temp), 1),
            "gpu_power_w": power_w,
            "gpu_power_limit_w": _nvml_state["power_limit_w"],
            "sm_clock_mhz": sm_clock,
            "mem_clock_mhz": mem_clock,
            "pcie_gen": pcie_gen,
            "pcie_width": pcie_width,
            "gpu_source": "pynvml",
        }
    except Exception:
        _nvml_state["failed"] = True
        _nvml_state["initialized"] = False
        _nvml_state["failed_at"] = time.perf_counter()
        return None


def _read_pcie_throughput() -> tuple[float | None, float | None]:
    """Read NVML PCIe TX/RX throughput (slow ~25-27 ms/call hardware window; keep off hot path)."""
    if not _ensure_nvml():
        return None, None
    try:
        pynvml = _nvml_state["module"]
        handle = _nvml_state["handle"]
        # NVML returns KB/s
        tx_kb = pynvml.nvmlDeviceGetPcieThroughput(handle, pynvml.NVML_PCIE_UTIL_TX_BYTES)
        rx_kb = pynvml.nvmlDeviceGetPcieThroughput(handle, pynvml.NVML_PCIE_UTIL_RX_BYTES)
        return round(tx_kb / 1024.0, 2), round(rx_kb / 1024.0, 2)
    except Exception:
        return None, None


def _read_gpu_nvidia_smi() -> dict[str, Any] | None:
    now = time.perf_counter()
    if _nvml_state["last_smi"] is not None and (now - _nvml_state["last_smi_ts"]) < 0.8:
        return _nvml_state["last_smi"]
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 5:
            return None
        used_mb = round(float(parts[1]))
        total_mb = round(float(parts[2]))
        result = {
            "gpu_name": parts[0],
            "vram_used_mb": used_mb,
            "vram_total_mb": total_mb,
            "vram_free_mb": max(0, total_mb - used_mb),
            "gpu_util_pct": round(float(parts[3])),
            "mem_ctrl_util_pct": None,
            "gpu_temp_c": round(float(parts[4]), 1),
            "gpu_power_w": None,
            "gpu_power_limit_w": None,
            "sm_clock_mhz": None,
            "mem_clock_mhz": None,
            "pcie_gen": None,
            "pcie_width": None,
            "gpu_source": "nvidia-smi",
        }
        _nvml_state["last_smi"] = result
        _nvml_state["last_smi_ts"] = now
        return result
    except Exception:
        return None


def _read_kernel_memory() -> dict[str, Any]:
    if _win32_psapi is None or _perf_struct_cls is None:
        return {}
    try:
        pi = _perf_struct_cls()
        pi.cb = ctypes.sizeof(pi)
        if not _win32_psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb):
            return {}
        page = pi.PageSize
        gib = 1024 ** 3
        mib = 1024 ** 2
        return {
            "commit_used_gb": round((pi.CommitTotal * page) / gib, 2),
            "commit_limit_gb": round((pi.CommitLimit * page) / gib, 2),
            "sys_cache_gb": round((pi.SystemCache * page) / gib, 2),
            "kernel_paged_mb": round((pi.KernelPaged * page) / mib),
            "kernel_nonpaged_mb": round((pi.KernelNonpaged * page) / mib),
            "process_count": int(pi.ProcessCount),
            "thread_count": int(pi.ThreadCount),
        }
    except Exception:
        return {}


def _read_disk_space() -> list[dict[str, Any]]:
    drives: list[dict[str, Any]] = []
    if sys.platform == "win32":
        candidates = ["C:\\", "D:\\"]
        try:
            parts = psutil.disk_partitions(all=False)
            seen = set()
            candidates = []
            for p in parts:
                if "cdrom" in p.opts.lower() or not p.fstype:
                    continue
                mp = p.mountpoint
                if mp not in seen:
                    seen.add(mp)
                    candidates.append(mp)
        except Exception:
            pass
    else:
        candidates = ["/"]

    for mp in candidates[:4]:
        try:
            du = psutil.disk_usage(mp)
            drives.append({
                "mount": mp.rstrip("\\") if len(mp) > 1 else mp,
                "free_gb": round(du.free / (1024 ** 3), 1),
                "total_gb": round(du.total / (1024 ** 3), 1),
                "used_pct": round(du.percent, 1),
            })
        except Exception:
            continue
    return drives


def get_hardware_metrics(
    *,
    disk_prev: dict[str, Any] | None = None,
    slow_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return real-time GPU, kernel memory, CPU, and disk I/O snapshot."""
    t0 = time.perf_counter()
    gpu = _read_gpu_pynvml() or _read_gpu_nvidia_smi() or {
        "gpu_name": "unavailable",
        "vram_used_mb": None,
        "vram_total_mb": None,
        "vram_free_mb": None,
        "gpu_util_pct": None,
        "mem_ctrl_util_pct": None,
        "gpu_temp_c": None,
        "gpu_power_w": None,
        "gpu_power_limit_w": None,
        "sm_clock_mhz": None,
        "mem_clock_mhz": None,
        "pcie_gen": None,
        "pcie_width": None,
        "gpu_source": "unavailable",
    }

    try:
        vm = psutil.virtual_memory()
        ram_used_gb = round(vm.used / (1024 ** 3), 2)
        ram_total_gb = round(vm.total / (1024 ** 3), 2)
        ram_avail_gb = round(vm.available / (1024 ** 3), 2)
        ram_pct = round(float(vm.percent), 1)
    except Exception:
        ram_used_gb = None
        ram_total_gb = None
        ram_avail_gb = None
        ram_pct = None

    try:
        cpu_pct = round(float(psutil.cpu_percent(interval=None)), 1)
    except Exception:
        cpu_pct = None

    kernel = _read_kernel_memory()

    disk_read_mbs: float | None = None
    disk_write_mbs: float | None = None
    disk_read_iops: int | None = None
    disk_write_iops: int | None = None
    try:
        dio = psutil.disk_io_counters(perdisk=False)
        now = time.perf_counter()
        if dio is not None and disk_prev is not None:
            dt = now - disk_prev.get("ts", now)
            if dt > 0.0005:
                dr = max(0, dio.read_bytes - disk_prev["read_bytes"])
                dw = max(0, dio.write_bytes - disk_prev["write_bytes"])
                rc = max(0, dio.read_count - disk_prev["read_count"])
                wc = max(0, dio.write_count - disk_prev["write_count"])
                disk_read_mbs = round((dr / (1024 * 1024)) / dt, 2)
                disk_write_mbs = round((dw / (1024 * 1024)) / dt, 2)
                disk_read_iops = round(rc / dt)
                disk_write_iops = round(wc / dt)
                disk_prev.update({
                    "ts": now,
                    "read_bytes": dio.read_bytes,
                    "write_bytes": dio.write_bytes,
                    "read_count": dio.read_count,
                    "write_count": dio.write_count,
                })
    except Exception:
        pass

    sample_us = round((time.perf_counter() - t0) * 1_000_000)
    sc = slow_cache or {}

    return {
        **gpu,
        "pcie_tx_mbs": sc.get("pcie_tx_mbs"),
        "pcie_rx_mbs": sc.get("pcie_rx_mbs"),
        "hard_page_faults_s": sc.get("hard_page_faults_s"),
        "page_reads_s": sc.get("page_reads_s"),
        "ram_used_gb": ram_used_gb,
        "ram_total_gb": ram_total_gb,
        "ram_avail_gb": ram_avail_gb,
        "ram_pct": ram_pct,
        "cpu_pct": cpu_pct,
        "cpu_power_w": sc.get("cpu_power_w"),
        "cpu_power_status": sc.get("cpu_power_status", "unavailable"),
        "cpu_power_source": sc.get("cpu_power_source"),
        "cpu_power_reason": sc.get("cpu_power_reason"),
        **kernel,
        "disk_read_mbs": disk_read_mbs,
        "disk_write_mbs": disk_write_mbs,
        "disk_read_iops": disk_read_iops,
        "disk_write_iops": disk_write_iops,
        "drives": sc.get("drives", []),
        "sample_us": sample_us,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------------
# Dual-tier background sampler (100 Hz capable hot path + isolated slow path)
# ---------------------------------------------------------------------------

class HardwareSampler:
    """Samples NVML + Win32 kernel + disk I/O off the asyncio event loop.

    Slow NVML PCIe throughput (~26 ms hardware sampling window) and drive free-space
    checks run on an isolated thread so they never throttle the 10-100 Hz hot loop.
    """

    def __init__(self, ring_size: int = 240) -> None:
        self._stop = threading.Event()
        self._hot_thread: threading.Thread | None = None
        self._slow_thread: threading.Thread | None = None
        self._started = False
        self._mode: str = "auto"  # "auto" | "1" | "10" | "50" | "100"
        self._target_hz: int = 10
        self._effective_hz: float = 0.0
        self._seq: int = 0
        self._disk_prev: dict[str, Any] = {"ts": 0.0, "read_bytes": 0, "write_bytes": 0, "read_count": 0, "write_count": 0}
        self._slow_cache: dict[str, Any] = {
            "pcie_tx_mbs": None,
            "pcie_rx_mbs": None,
            "hard_page_faults_s": None,
            "page_reads_s": None,
            "cpu_power_w": None,
            "cpu_power_status": "unavailable",
            "cpu_power_source": None,
            "cpu_power_reason": "Not sampled yet",
            "drives": [],
        }
        self._pdh: _PdhPageFaultCounter | None = None
        self._cpu_snap_prev: tuple[int, int] | None = None
        self._snapshot: dict[str, Any] = {}
        self._snapshot_json: str = "{}"
        self._ring: collections.deque[dict[str, Any]] = collections.deque(maxlen=ring_size)
        self._on_sample: Any = None

    def start(self, on_sample: Any = None) -> None:
        if self._started:
            return
        self._on_sample = on_sample
        self._stop.clear()
        try:
            psutil.cpu_percent(interval=None)
            dio = psutil.disk_io_counters(perdisk=False)
            if dio is not None:
                self._disk_prev = {
                    "ts": time.perf_counter(),
                    "read_bytes": dio.read_bytes,
                    "write_bytes": dio.write_bytes,
                    "read_count": dio.read_count,
                    "write_count": dio.write_count,
                }
        except Exception:
            pass
        self._slow_cache["drives"] = _read_disk_space()
        snap = get_hardware_metrics(disk_prev=self._disk_prev, slow_cache=self._slow_cache)
        self._commit_snapshot(snap)
        self._started = True

        self._hot_thread = threading.Thread(target=self._run_hot, name="leanllm-hw-hot", daemon=True)
        self._slow_thread = threading.Thread(target=self._run_slow, name="leanllm-hw-slow", daemon=True)
        self._hot_thread.start()
        self._slow_thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._hot_thread is not None:
            self._hot_thread.join(timeout=1.0)
        if self._slow_thread is not None:
            self._slow_thread.join(timeout=1.0)
        if self._pdh is not None:
            self._pdh.close()
            self._pdh = None
        self._started = False

    def set_mode(self, mode: str) -> dict[str, Any]:
        clean = str(mode).strip().lower()
        if clean == "auto":
            self._mode = "auto"
        else:
            try:
                hz = int(clean)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid sync mode '{mode}'. Use auto, 1, 10, 50, or 100.") from exc
            if hz not in ALLOWED_SYNC_HZ:
                raise HTTPException(status_code=400, detail=f"Unsupported Hz '{hz}'. Use 1, 10, 50, 100, or auto.")
            self._mode = str(hz)
            self._target_hz = hz
        return self.sync_info()

    def sync_info(self) -> dict[str, Any]:
        return {
            "mode": self._mode,
            "target_hz": self._target_hz,
            "effective_hz": round(self._effective_hz, 1),
            "sample_us": self._snapshot.get("sample_us"),
            "seq": self._seq,
        }

    def latest(self) -> dict[str, Any]:
        if not self._snapshot:
            snap = get_hardware_metrics(slow_cache=self._slow_cache)
            self._commit_snapshot(snap)
        return self._snapshot

    def latest_json(self) -> str:
        if not self._snapshot:
            self.latest()
        return self._snapshot_json

    def history(self, limit: int = 120) -> list[dict[str, Any]]:
        items = list(self._ring)
        return items[-limit:]

    def _compute_target_hz(self) -> int:
        if self._mode != "auto":
            return int(self._mode)
        if STATE.active_turns > 0:
            return 100
        if STATE.has_ws_clients():
            return 10
        return 2

    def _commit_snapshot(self, snap: dict[str, Any]) -> None:
        self._seq += 1
        snap["seq"] = self._seq
        snap["target_hz"] = self._target_hz
        snap["effective_hz"] = round(self._effective_hz, 1)
        snap["sync_mode"] = self._mode
        snap["active_turns"] = STATE.active_turns
        snap["active_engine"] = STATE.active_engine
        self._snapshot = snap
        self._snapshot_json = json.dumps({"type": "hw", "data": snap}, separators=(",", ":"))
        self._ring.append({
            "seq": self._seq,
            "vram_used_mb": snap.get("vram_used_mb"),
            "gpu_util_pct": snap.get("gpu_util_pct"),
            "cpu_pct": snap.get("cpu_pct"),
            "disk_read_mbs": snap.get("disk_read_mbs"),
            "disk_write_mbs": snap.get("disk_write_mbs"),
        })

    def _run_slow(self) -> None:
        last_drive_ts = 0.0
        if self._pdh is None:
            self._pdh = _PdhPageFaultCounter()
        cpu_meter = _get_cpu_energy_meter()
        while not self._stop.is_set():
            now = time.perf_counter()
            tx, rx = _read_pcie_throughput()
            hard_pf, page_rd = self._pdh.read() if self._pdh is not None else (None, None)
            cpu_power_w = self._slow_cache.get("cpu_power_w")
            cur_cpu_snap = cpu_meter.read_energy_snapshot()
            if cur_cpu_snap is not None:
                if self._cpu_snap_prev is not None:
                    _, calc_w = _PdhCpuEnergyCounter.compute_delta(self._cpu_snap_prev, cur_cpu_snap, min_dt_ms=100)
                    if calc_w is not None:
                        cpu_power_w = calc_w
                        self._cpu_snap_prev = cur_cpu_snap
                    elif cur_cpu_snap[1] < self._cpu_snap_prev[1] or cur_cpu_snap[0] < self._cpu_snap_prev[0]:
                        self._cpu_snap_prev = cur_cpu_snap
                else:
                    self._cpu_snap_prev = cur_cpu_snap
            cpu_info = cpu_meter.status_info()
            drives = self._slow_cache.get("drives", [])
            if (now - last_drive_ts) >= 2.0:
                drives = _read_disk_space()
                last_drive_ts = now
            self._slow_cache = {
                "pcie_tx_mbs": tx,
                "pcie_rx_mbs": rx,
                "hard_page_faults_s": hard_pf,
                "page_reads_s": page_rd,
                "cpu_power_w": cpu_power_w,
                **cpu_info,
                "drives": drives,
            }
            self._stop.wait(0.25)

    def _run_hot(self) -> None:
        win_start = time.perf_counter()
        win_ticks = 0
        next_tick = time.perf_counter()
        while not self._stop.is_set():
            hz = self._compute_target_hz()
            self._target_hz = hz
            interval = 1.0 / hz
            snap = get_hardware_metrics(disk_prev=self._disk_prev, slow_cache=self._slow_cache)
            win_ticks += 1
            now = time.perf_counter()
            elapsed = now - win_start
            if elapsed >= 0.5:
                self._effective_hz = win_ticks / elapsed
                win_start = now
                win_ticks = 0
            self._commit_snapshot(snap)
            if self._on_sample is not None and STATE.has_ws_clients():
                self._on_sample(self._snapshot_json)
            next_tick += interval
            sleep_for = next_tick - time.perf_counter()
            if sleep_for > 0:
                self._stop.wait(sleep_for)
            else:
                next_tick = time.perf_counter()


# ---------------------------------------------------------------------------
# Shared Bridge State & Pooled HTTP Client
# ---------------------------------------------------------------------------

@dataclass
class BridgeState:
    active_engine: str = os.environ.get("LEANLLM_DEFAULT_ENGINE", "llama_cpp")
    csv_path: Path = field(
        default_factory=lambda: Path(os.environ.get("LEANLLM_RESULTS_CSV", str(DEFAULT_CSV_PATH)))
    )
    engine_urls: dict[str, str] = field(default_factory=lambda: dict(ENGINE_URLS))
    subscribers: list[asyncio.Queue[dict[str, Any]]] = field(default_factory=list)
    ws_clients: set[WebSocket] = field(default_factory=set)
    last_turn: dict[str, Any] | None = None
    last_engine_metrics: dict[str, Any] | None = None
    active_turns: int = 0
    started_at: float = field(default_factory=time.monotonic)
    cache_hits_total: int = 0
    prompt_eval_total: int = 0
    draft_total: int = 0
    draft_accepted_total: int = 0
    aborted_total: int = 0
    preemptions_total: int = 0
    engine_preemption_base: int | None = None
    engine_preemption_base_ts: float | None = None
    queue_wait_ms_last: float | None = None
    last_active_power_w: float | None = None
    last_active_decode_tps: float | None = None
    slo_profile: str = "35b_moe"
    cost_per_kwh: float = DEFAULT_COST_PER_KWH_USD
    eval_jsonl_path: Path = field(default_factory=lambda: DEFAULT_EVAL_JSONL)
    runs_dir: Path = field(default_factory=lambda: DEFAULT_RUNS_DIR)
    turns_jsonl_path: Path = field(default_factory=lambda: DEFAULT_TURNS_JSONL)
    baselines_path: Path = field(default_factory=lambda: DEFAULT_BASELINES_JSON)
    active_run_id: str | None = None
    engine_config: dict[str, Any] = field(default_factory=dict)
    session_turns: list[dict[str, Any]] = field(default_factory=list)
    loop: asyncio.AbstractEventLoop | None = None
    http_client: httpx.AsyncClient | None = None
    _sub_lock: threading.Lock = field(default_factory=threading.Lock)
    _ws_lock: threading.Lock = field(default_factory=threading.Lock)
    _runs_lock: threading.Lock = field(default_factory=threading.Lock)

    def normalize_engine(self, engine: str | None) -> str:
        if not engine:
            return self.active_engine if self.active_engine in self.engine_urls else "llama_cpp"
        key = engine.strip().lower().replace("-", "_").replace(".", "_")
        if key in ("llama", "llama_cpp", "llamacpp"):
            return "llama_cpp"
        if key in ("strata", "strata_ple"):
            return "strata"
        raise HTTPException(status_code=400, detail=f"Unsupported engine '{engine}'. Expected llama_cpp or strata.")

    def has_subscribers(self) -> bool:
        return bool(self.subscribers or self.ws_clients)

    def has_ws_clients(self) -> bool:
        return bool(self.ws_clients)

    def add_subscriber(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        with self._sub_lock:
            self.subscribers.append(q)
        return q

    def remove_subscriber(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._sub_lock:
            if q in self.subscribers:
                self.subscribers.remove(q)

    def add_ws(self, ws: WebSocket) -> None:
        with self._ws_lock:
            self.ws_clients.add(ws)

    def remove_ws(self, ws: WebSocket) -> None:
        with self._ws_lock:
            self.ws_clients.discard(ws)

    def broadcast_raw_threadsafe(self, text: str) -> None:
        loop = self.loop
        if loop is None or not self.ws_clients:
            return
        try:
            loop.call_soon_threadsafe(asyncio.create_task, self._broadcast_ws_text(text))
        except RuntimeError:
            pass

    async def _broadcast_ws_text(self, text: str) -> None:
        with self._ws_lock:
            clients = list(self.ws_clients)
        if not clients:
            return
        dead: list[WebSocket] = []
        for ws in clients:
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        if dead:
            with self._ws_lock:
                for ws in dead:
                    self.ws_clients.discard(ws)

    def publish_event(self, event: dict[str, Any]) -> None:
        if event.get("type") in ("turn_done", "turn_error"):
            self.last_turn = event
        with self._sub_lock:
            subs = list(self.subscribers)
        for q in subs:
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass
        if self.ws_clients and self.loop is not None:
            text = json.dumps(event, separators=(",", ":"))
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is self.loop:
                self.loop.create_task(self._broadcast_ws_text(text))
            else:
                self.broadcast_raw_threadsafe(text)

    def get_http_client(self) -> httpx.AsyncClient:
        if self.http_client is None or self.http_client.is_closed:
            self.http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(300.0, connect=2.0),
                limits=httpx.Limits(max_connections=16, max_keepalive_connections=8, keepalive_expiry=60.0),
            )
        return self.http_client


STATE = BridgeState()
SAMPLER = HardwareSampler()


async def _engine_poll_loop() -> None:
    """Keep cached engine metrics warm using the pooled keep-alive client."""
    last_kpi_ts = 0.0
    while True:
        try:
            eng = STATE.normalize_engine(STATE.active_engine)
            data = await _fetch_engine_metrics(eng)
            changed = data != STATE.last_engine_metrics
            STATE.last_engine_metrics = data
            if changed and STATE.ws_clients:
                await STATE._broadcast_ws_text(json.dumps({"type": "engine", "data": data}, separators=(",", ":")))
            now = time.monotonic()
            if STATE.ws_clients and (now - last_kpi_ts) >= 1.0:
                kpis = await asyncio.to_thread(compute_efficiency_kpis)
                await STATE._broadcast_ws_text(json.dumps({"type": "kpis", "data": kpis}, separators=(",", ":")))
                last_kpi_ts = now
            delay = 0.25 if data.get("status") == "online" else 1.5
        except asyncio.CancelledError:
            raise
        except Exception:
            delay = 1.5
        await asyncio.sleep(delay)


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    STATE.loop = asyncio.get_running_loop()
    STATE.http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(300.0, connect=2.0),
        limits=httpx.Limits(max_connections=16, max_keepalive_connections=8, keepalive_expiry=60.0),
    )
    SAMPLER.start(on_sample=STATE.broadcast_raw_threadsafe)
    poll_task = asyncio.create_task(_engine_poll_loop())
    try:
        yield
    finally:
        poll_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await poll_task
        SAMPLER.stop()
        if STATE.http_client is not None:
            await STATE.http_client.aclose()
            STATE.http_client = None
        STATE.loop = None


app = FastAPI(title="LeanLLM-6GB Telemetry Bridge", version="2.0.0", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Engine metric parsers
# ---------------------------------------------------------------------------

def parse_prometheus_metrics(text: str) -> dict[str, Any]:
    raw: dict[str, float] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(stripped)
        if match:
            raw[match.group(1)] = float(match.group(2))

    def pick(*keys: str) -> float | None:
        for k in keys:
            if k in raw:
                return raw[k]
        return None

    decode_tps = pick("llamacpp:predicted_tokens_seconds", "predicted_tokens_seconds")
    prefill_tps = pick("llamacpp:prompt_tokens_seconds", "prompt_tokens_seconds")
    kv_ratio = pick("llamacpp:kv_cache_usage_ratio", "kv_cache_usage_ratio")
    kv_tokens = pick("llamacpp:kv_cache_tokens", "kv_cache_tokens")
    processing = pick("llamacpp:requests_processing", "requests_processing")
    deferred = pick("llamacpp:requests_deferred", "requests_deferred")
    busy_slots = pick("llamacpp:n_busy_slots_per_decode", "n_busy_slots_per_decode")
    n_tokens_max = pick("llamacpp:n_tokens_max", "n_tokens_max")
    # Note: in llama.cpp b13604, prompt_tokens_total EXCLUDES cached prompt tokens.
    prompt_total = pick("llamacpp:prompt_tokens_total", "prompt_tokens_total")
    prompt_cached_total = pick("llamacpp:prompt_tokens_cached_total", "prompt_tokens_cached_total")
    predicted_total = pick("llamacpp:tokens_predicted_total", "tokens_predicted_total")
    kv_preemptions = pick("llamacpp:kv_preemptions_total", "kv_preemptions_total")
    kv_preempted_tokens = pick("llamacpp:kv_preempted_tokens_total", "kv_preempted_tokens_total")
    spec_draft_tokens = pick("llamacpp:spec_decode_num_draft_tokens_total", "spec_decode_num_draft_tokens_total")
    spec_accepted_tokens = pick("llamacpp:spec_decode_num_accepted_tokens_total", "spec_decode_num_accepted_tokens_total")
    spec_drafts = pick("llamacpp:spec_decode_num_drafts_total", "spec_decode_num_drafts_total")

    return {
        "status": "online",
        "engine": "llama_cpp",
        "decode_tps": round(decode_tps, 2) if decode_tps is not None else None,
        "prefill_tps": round(prefill_tps, 2) if prefill_tps is not None else None,
        "ttft_ms": None,
        "tpot_ms": round(1000.0 / decode_tps, 2) if decode_tps and decode_tps > 0 else None,
        "kv_cache_usage_ratio": round(kv_ratio, 4) if kv_ratio is not None else None,
        "kv_cache_tokens": int(kv_tokens) if kv_tokens is not None else None,
        "kv_cache_supported": kv_ratio is not None,
        "n_tokens_max": int(n_tokens_max) if n_tokens_max is not None else None,
        "requests_processing": int(processing) if processing is not None else None,
        "requests_deferred": int(deferred) if deferred is not None else None,
        "n_busy_slots_per_decode": round(busy_slots, 2) if busy_slots is not None else None,
        "prompt_tokens_total": int(prompt_total) if prompt_total is not None else None,
        "prompt_tokens_cached_total": int(prompt_cached_total) if prompt_cached_total is not None else None,
        "tokens_predicted_total": int(predicted_total) if predicted_total is not None else None,
        "kv_preemptions_total": int(kv_preemptions) if kv_preemptions is not None else None,
        "kv_preempted_tokens_total": int(kv_preempted_tokens) if kv_preempted_tokens is not None else None,
        "preemption_supported": kv_preemptions is not None,
        "spec_decode_draft_tokens_total": int(spec_draft_tokens) if spec_draft_tokens is not None else None,
        "spec_decode_accepted_tokens_total": int(spec_accepted_tokens) if spec_accepted_tokens is not None else None,
        "spec_decode_drafts_total": int(spec_drafts) if spec_drafts is not None else None,
    }


def _opt_float(obj: dict[str, Any], *keys: str) -> float | None:
    for k in keys:
        val = obj.get(k)
        if val is None or val == "":
            continue
        try:
            return float(val)
        except (TypeError, ValueError):
            continue
    return None


def parse_strata_telemetry(payload: dict[str, Any]) -> dict[str, Any]:
    nested: dict[str, Any] = {}
    for key in ("telemetry", "timings", "metrics"):
        candidate = payload.get(key)
        if isinstance(candidate, dict):
            nested = {**nested, **candidate}
    merged = {**payload, **nested}

    decode_tps = _opt_float(merged, "decode_tps", "predicted_per_second", "tokens_per_second", "tps")
    prefill_tps = _opt_float(merged, "prefill_tps", "prompt_per_second")
    ttft_ms = _opt_float(merged, "ttft_ms", "prompt_ms")
    tpot_ms = _opt_float(merged, "tpot_ms", "itl_ms", "predicted_per_token_ms")
    if tpot_ms is None and decode_tps and decode_tps > 0:
        tpot_ms = 1000.0 / decode_tps
    vram_mb = _opt_float(merged, "vram_mb", "vram_used_mb")
    ple_ms = _opt_float(merged, "ple_latency_ms", "ple_ms", "mmap_latency_ms")
    kv_ratio = _opt_float(merged, "kv_cache_usage_ratio", "kv_usage")
    kv_preemptions = _opt_float(merged, "kv_preemptions_total", "preemptions_total")
    processing = _opt_float(merged, "requests_processing", "active_slots", "batch_size")
    deferred = _opt_float(merged, "requests_deferred", "queued_requests")
    prompt_cached = _opt_float(merged, "prompt_tokens_cached_total", "cache_n")

    return {
        "status": "online",
        "engine": "strata",
        "decode_tps": round(decode_tps, 2) if decode_tps is not None else None,
        "prefill_tps": round(prefill_tps, 2) if prefill_tps is not None else None,
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
        "tpot_ms": round(tpot_ms, 2) if tpot_ms is not None else None,
        "vram_mb": round(vram_mb) if vram_mb is not None else None,
        "ple_latency_ms": round(ple_ms, 3) if ple_ms is not None else None,
        "kv_cache_usage_ratio": round(kv_ratio, 4) if kv_ratio is not None else None,
        "kv_cache_supported": kv_ratio is not None,
        "requests_processing": int(processing) if processing is not None else None,
        "requests_deferred": int(deferred) if deferred is not None else None,
        "n_busy_slots_per_decode": round(processing, 2) if processing is not None else None,
        "prompt_tokens_cached_total": int(prompt_cached) if prompt_cached is not None else None,
        "kv_preemptions_total": int(kv_preemptions) if kv_preemptions is not None else None,
        "preemption_supported": kv_preemptions is not None,
    }


def _resolve_engine_api_key() -> str:
    key_file = os.environ.get("LEANLLM_API_KEY_FILE", "").strip()
    if key_file:
        from server.security import load_engine_key_file
        return load_engine_key_file(key_file, repo_root=REPO_ROOT)
    return os.environ.get("LEANLLM_API_KEY", "").strip()


def _verify_bridge_v1_request(request: Request) -> None:
    """Require caller's own gateway token on /v1/* whenever auth is configured; validate Host & Origin."""
    from server.security import GatewaySecurityConfig
    gw_token = os.environ.get("LEANLLM_GATEWAY_TOKEN", "").strip()
    engine_key = _resolve_engine_api_key()
    port = int(os.environ.get("LEANLLM_PORT", "8787"))
    sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=port, gateway_token=gw_token or engine_key or None)
    if not sec.check_host(request.headers.get("host")):
        raise HTTPException(status_code=403, detail="Invalid Host header")
    if not sec.check_origin(request.headers.get("origin")):
        raise HTTPException(status_code=403, detail="Disallowed Origin header")
    if gw_token or engine_key:
        if not sec.verify_v1_caller(request.headers.get("authorization"), request.headers.get("x-api-key")):
            raise HTTPException(status_code=401, detail="Missing or invalid LeanLLM gateway token")


def _upstream_auth_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = dict(extra or {})
    api_key = _resolve_engine_api_key()
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
    return headers


async def _fetch_engine_metrics(eng: str) -> dict[str, Any]:
    base_url = STATE.engine_urls[eng]
    endpoint = f"{base_url}/metrics" if eng == "llama_cpp" else f"{base_url}/v1/telemetry"
    client = STATE.get_http_client()
    try:
        resp = await client.get(endpoint, headers=_upstream_auth_headers(), timeout=httpx.Timeout(1.5, connect=0.35))
        if resp.status_code != 200:
            return {"status": "offline", "engine": eng, "url": base_url, "http_status": resp.status_code}
        parsed = parse_prometheus_metrics(resp.text) if eng == "llama_cpp" else parse_strata_telemetry(resp.json())
        parsed["url"] = base_url
        return parsed
    except Exception:
        return {"status": "offline", "engine": eng, "url": base_url}


# ---------------------------------------------------------------------------
# CSV logging, v2 turn log & recent runs reader
# ---------------------------------------------------------------------------

def append_v2_turn(turn: dict[str, Any], run_id: str | None = None) -> None:
    if os.environ.get("LEANLLM_DISABLE_CSV_LOG") == "1":
        return
    with _turns_lock:
        STATE.turns_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with STATE.turns_jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(turn, separators=(",", ":")) + "\n")
    target_run = run_id or turn.get("run_id")
    if target_run:
        with STATE._runs_lock:
            rec = load_run_record(STATE.runs_dir, str(target_run))
            if rec is not None:
                turns = rec.setdefault("turns", [])
                turns.append(turn)
                save_run_record(STATE.runs_dir, rec)


def _parse_bool_header(val: str | None) -> bool | None:
    if val is None or val == "":
        return None
    low = val.strip().lower()
    if low in ("1", "true", "yes", "pass", "passed"):
        return True
    if low in ("0", "false", "no", "fail", "failed"):
        return False
    return None

def append_benchmark_row(row: dict[str, Any], csv_path: Path | None = None) -> None:
    if os.environ.get("LEANLLM_DISABLE_CSV_LOG") == "1":
        return
    target = csv_path or STATE.csv_path
    with _csv_lock:
        target.parent.mkdir(parents=True, exist_ok=True)
        write_header = not target.exists() or target.stat().st_size == 0
        with target.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            if write_header:
                writer.writeheader()
            clean = {col: ("" if row.get(col) is None else row.get(col)) for col in CSV_COLUMNS}
            writer.writerow(clean)


def read_recent_runs(limit: int = 50, csv_path: Path | None = None) -> list[dict[str, Any]]:
    target = csv_path or STATE.csv_path
    if not target.exists() or target.stat().st_size == 0:
        return []
    with _csv_lock:
        with target.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
    recent = rows[-limit:][::-1]

    def conv_num(val: str | None) -> float | None:
        if val is None or val == "":
            return None
        try:
            return float(val)
        except ValueError:
            return None

    normalized: list[dict[str, Any]] = []
    for r in recent:
        normalized.append({
            "timestamp": r.get("timestamp", ""),
            "engine": r.get("engine", ""),
            "model": r.get("model", ""),
            "quant": r.get("quant", ""),
            "kv": r.get("kv", ""),
            "ctx": int(conv_num(r.get("ctx")) or 0) or None,
            "stream": r.get("stream", ""),
            "ttft_ms": conv_num(r.get("ttft_ms")),
            "tpot_ms": conv_num(r.get("tpot_ms")),
            "prefill_tps": conv_num(r.get("prefill_tps")),
            "decode_tps": conv_num(r.get("decode_tps")),
            "prompt_tokens": int(conv_num(r.get("prompt_tokens")) or 0) or None,
            "completion_tokens": int(conv_num(r.get("completion_tokens")) or 0) or None,
            "tool_calls": int(conv_num(r.get("tool_calls")) or 0),
            "vram_used_mb": conv_num(r.get("vram_used_mb")),
            "vram_total_mb": conv_num(r.get("vram_total_mb")),
            "gpu_util_pct": conv_num(r.get("gpu_util_pct")),
            "gpu_temp_c": conv_num(r.get("gpu_temp_c")),
            "ram_used_gb": conv_num(r.get("ram_used_gb")),
            "source": r.get("source", "proxy"),
        })
    return normalized


# ---------------------------------------------------------------------------
# Proxy measurement helpers
# ---------------------------------------------------------------------------

def _prompt_preview(body: dict[str, Any]) -> str:
    messages = body.get("messages")
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, list):
                text = " ".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
            else:
                text = str(content)
            return text.strip().replace("\r\n", " ").replace("\n", " ")[:240]
    return ""


def _compute_metrics(
    *,
    t0: float,
    t_first: float | None,
    t_end: float,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    timings: dict[str, Any] | None,
) -> dict[str, float | None]:
    total_ms = max(0.1, (t_end - t0) * 1000.0)
    ttft_ms = (t_first - t0) * 1000.0 if t_first is not None else total_ms
    gen_ms = max(0.0, (t_end - t_first) * 1000.0) if t_first is not None else 0.0

    timings = timings or {}
    prefill_tps = _opt_float(timings, "prompt_per_second")
    decode_tps = _opt_float(timings, "predicted_per_second")
    t_prompt_ms = _opt_float(timings, "prompt_ms")
    t_pred_ms = _opt_float(timings, "predicted_ms")

    if t_prompt_ms is not None and t_prompt_ms > 0 and t_first is None:
        ttft_ms = t_prompt_ms
    if prefill_tps is None and prompt_tokens and ttft_ms > 0:
        prefill_tps = prompt_tokens / (ttft_ms / 1000.0)
    if decode_tps is None and completion_tokens:
        if t_pred_ms and t_pred_ms > 0:
            decode_tps = completion_tokens / (t_pred_ms / 1000.0)
        elif gen_ms > 0 and completion_tokens > 1:
            decode_tps = (completion_tokens - 1) / (gen_ms / 1000.0)
        elif total_ms > 0:
            decode_tps = completion_tokens / (total_ms / 1000.0)

    tpot_ms = None
    if decode_tps and decode_tps > 0:
        tpot_ms = 1000.0 / decode_tps
    elif completion_tokens and completion_tokens > 1 and gen_ms > 0:
        tpot_ms = gen_ms / (completion_tokens - 1)

    return {
        "ttft_ms": round(ttft_ms, 1),
        "tpot_ms": round(tpot_ms, 2) if tpot_ms is not None else None,
        "prefill_tps": round(prefill_tps, 2) if prefill_tps is not None else None,
        "decode_tps": round(decode_tps, 2) if decode_tps is not None else None,
    }


def _count_text_tool_calls(text: str) -> int:
    return len(_TEXT_TOOL_RE.findall(text))


class _InlineThinkTracker:
    """O(1)-memory streaming splitter for inline <think>...</think> blocks."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self.in_think = False
        self._pending = ""
        self.reasoning_chars = 0
        self.content_chars = 0

    def feed(self, text: str) -> None:
        if not text:
            return
        buf = self._pending + text
        self._pending = ""
        while buf:
            tag = self._CLOSE if self.in_think else self._OPEN
            pos = buf.find(tag)
            if pos != -1:
                if self.in_think:
                    self.reasoning_chars += pos
                else:
                    self.content_chars += pos
                buf = buf[pos + len(tag):]
                self.in_think = not self.in_think
                continue
            # Keep only a suffix that could be a partial prefix of `tag`.
            keep = 0
            max_check = min(len(tag) - 1, len(buf))
            for k in range(max_check, 0, -1):
                if tag.startswith(buf[-k:]):
                    keep = k
                    break
            flush_len = len(buf) - keep
            if flush_len > 0:
                if self.in_think:
                    self.reasoning_chars += flush_len
                else:
                    self.content_chars += flush_len
            self._pending = buf[flush_len:] if keep else ""
            break

    def finish(self) -> tuple[int, int]:
        if self._pending:
            if self.in_think:
                self.reasoning_chars += len(self._pending)
            else:
                self.content_chars += len(self._pending)
            self._pending = ""
        return self.reasoning_chars, self.content_chars


def _extract_reasoning_tokens(usage: dict[str, Any], timings: dict[str, Any]) -> int | None:
    ctd = usage.get("completion_tokens_details")
    if isinstance(ctd, dict) and ctd.get("reasoning_tokens") is not None:
        try:
            return int(ctd["reasoning_tokens"])
        except (TypeError, ValueError):
            pass
    if timings.get("reasoning_tokens") is not None:
        try:
            return int(timings["reasoning_tokens"])
        except (TypeError, ValueError):
            pass
    return None


def _split_think_text(content: str, reasoning_content: str) -> tuple[int, int]:
    if reasoning_content:
        return len(reasoning_content), len(content)
    if "<think>" in content:
        tracker = _InlineThinkTracker()
        tracker.feed(content)
        return tracker.finish()
    return 0, len(content)


# ---------------------------------------------------------------------------
# Static dashboard routes (minimalist bento default + legacy /cockpit)
# ---------------------------------------------------------------------------

@app.get("/")
async def serve_dashboard() -> FileResponse:
    if BENTO_INDEX.exists():
        return FileResponse(BENTO_INDEX, media_type="text/html; charset=utf-8")
    if LEGACY_COCKPIT.exists():
        return FileResponse(LEGACY_COCKPIT, media_type="text/html; charset=utf-8")
    raise HTTPException(status_code=404, detail="Dashboard HTML not found")


@app.get("/styles.css")
async def serve_styles() -> FileResponse:
    if not BENTO_STYLES.exists():
        raise HTTPException(status_code=404, detail="styles.css not found")
    return FileResponse(BENTO_STYLES, media_type="text/css; charset=utf-8")


@app.get("/app.js")
async def serve_app_js() -> FileResponse:
    if not BENTO_APP.exists():
        raise HTTPException(status_code=404, detail="app.js not found")
    return FileResponse(BENTO_APP, media_type="application/javascript; charset=utf-8")


@app.get("/assets/fonts/{filename}")
async def serve_font(filename: str) -> FileResponse:
    candidate = (BENTO_FONTS_DIR / filename).resolve()
    if candidate.parent != BENTO_FONTS_DIR or not candidate.is_file() or candidate.suffix != ".woff2":
        raise HTTPException(status_code=404, detail="Font not found")
    return FileResponse(
        candidate,
        media_type="font/woff2",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


@app.get("/cockpit")
async def serve_legacy_cockpit() -> FileResponse:
    if not LEGACY_COCKPIT.exists():
        raise HTTPException(status_code=404, detail="server/static/index.html not found")
    return FileResponse(LEGACY_COCKPIT, media_type="text/html; charset=utf-8")


# ---------------------------------------------------------------------------
# Hardware, Sync Rate, Engine, History & Realtime WebSocket / SSE
# ---------------------------------------------------------------------------

@app.get("/api/hardware")
async def api_hardware() -> dict[str, Any]:
    return SAMPLER.latest()


@app.get("/api/hardware/history")
async def api_hardware_history(limit: int = Query(default=120, ge=1, le=240)) -> dict[str, Any]:
    return {"samples": SAMPLER.history(limit), "sync": SAMPLER.sync_info()}


@app.get("/api/sync_rate")
async def get_sync_rate() -> dict[str, Any]:
    return SAMPLER.sync_info()


@app.post("/api/sync_rate")
async def set_sync_rate(request: Request) -> dict[str, Any]:
    body = await request.json()
    mode = body.get("mode", body.get("hz", "auto"))
    info = SAMPLER.set_mode(str(mode))
    STATE.publish_event({"type": "sync_rate", "data": info})
    return info


@app.get("/api/active_engine")
async def get_active_engine() -> dict[str, Any]:
    return {
        "engine": STATE.active_engine,
        "url": STATE.engine_urls[STATE.active_engine],
        "engines": STATE.engine_urls,
    }


@app.post("/api/active_engine")
async def set_active_engine(request: Request) -> dict[str, Any]:
    body = await request.json()
    engine = STATE.normalize_engine(body.get("engine"))
    STATE.active_engine = engine
    STATE.publish_event({
        "type": "engine_switched",
        "engine": engine,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })
    return {"engine": engine, "url": STATE.engine_urls[engine]}


@app.get("/api/engine/metrics")
async def api_engine_metrics(engine: str | None = Query(default=None)) -> dict[str, Any]:
    eng = STATE.normalize_engine(engine)
    return await _fetch_engine_metrics(eng)


def _nearest_rank_p99(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, int((0.99 * len(ordered) + 0.999999)) - 1))
    return ordered[idx]


def _build_offload_snapshot(hw: dict[str, Any], eng: dict[str, Any]) -> dict[str, Any]:
    cfg = STATE.engine_config or {}
    return {
        "engine": STATE.active_engine,
        "engine_online": eng.get("status") == "online",
        "model": cfg.get("model"),
        "quant": cfg.get("quant"),
        "kv": cfg.get("kv"),
        "ctx": cfg.get("ctx"),
        "build": cfg.get("build"),
        "gpu_layers": cfg.get("ngl"),
        "cpu_moe": cfg.get("cpu_moe"),
        "n_cpu_moe": cfg.get("n_cpu_moe"),
        "ubatch_size": cfg.get("ub"),
        "threads": cfg.get("threads"),
        "cache_reuse": cfg.get("cache_reuse"),
        "flags_raw": cfg.get("flags_raw"),
        "vram_used_mb": hw.get("vram_used_mb"),
        "vram_total_mb": hw.get("vram_total_mb"),
        "ram_used_gb": hw.get("ram_used_gb"),
        "ram_total_gb": hw.get("ram_total_gb"),
        "cpu_pct": hw.get("cpu_pct"),
        "disk_read_mbs": hw.get("disk_read_mbs"),
        "disk_write_mbs": hw.get("disk_write_mbs"),
        "hard_page_faults_s": hw.get("hard_page_faults_s"),
        "page_reads_s": hw.get("page_reads_s"),
        "timestamp": hw.get("timestamp"),
    }


def _select_scoped_turns(run_id: str | None = None) -> dict[str, Any]:
    """Never aggregate across different models, quants, engines, flags, or machines."""
    if run_id:
        rec = load_run_record(STATE.runs_dir, run_id)
        if rec is not None:
            fp = rec.get("fingerprint") or {}
            return {
                "run_id": rec.get("run_id"),
                "label": rec.get("label") or rec.get("run_id"),
                "fingerprint": fp,
                "turns": list(rec.get("turns") or []),
                "wall_window_s": rec.get("wall_window_s"),
                "timestamp": rec.get("finished_at") or rec.get("started_at"),
                "is_legacy": False,
                "excluded_rows": 0,
                "status": rec.get("status", "finished"),
            }

    if STATE.active_run_id:
        rec = load_run_record(STATE.runs_dir, STATE.active_run_id)
        if rec is not None:
            fp = rec.get("fingerprint") or {}
            return {
                "run_id": rec.get("run_id"),
                "label": rec.get("label") or rec.get("run_id"),
                "fingerprint": fp,
                "turns": list(rec.get("turns") or []),
                "wall_window_s": rec.get("wall_window_s"),
                "timestamp": rec.get("finished_at") or rec.get("started_at"),
                "is_legacy": False,
                "excluded_rows": 0,
                "status": rec.get("status", "running"),
            }

    if STATE.session_turns:
        eng_label = ENGINE_LABELS.get(STATE.active_engine, STATE.active_engine)
        matching = [t for t in STATE.session_turns if t.get("engine") == eng_label]
        if matching:
            latest = matching[-1]
            sig = (latest.get("engine"), latest.get("model"), latest.get("quant"), latest.get("kv"))
            scoped = [t for t in matching if (t.get("engine"), t.get("model"), t.get("quant"), t.get("kv")) == sig]
            return {
                "run_id": None,
                "label": f"Session ({sig[1] or eng_label})",
                "fingerprint": {"engine": sig[0], "model": sig[1], "quant": sig[2], "kv": sig[3]},
                "turns": scoped,
                "wall_window_s": None,
                "timestamp": latest.get("timestamp"),
                "is_legacy": False,
                "excluded_rows": len(STATE.session_turns) - len(scoped),
                "status": "session",
            }

    saved = list_run_records(STATE.runs_dir)
    for rec in saved:
        if rec.get("turns"):
            return {
                "run_id": rec.get("run_id"),
                "label": rec.get("label") or rec.get("run_id"),
                "fingerprint": rec.get("fingerprint") or {},
                "turns": list(rec.get("turns") or []),
                "wall_window_s": rec.get("wall_window_s"),
                "timestamp": rec.get("finished_at") or rec.get("started_at"),
                "is_legacy": False,
                "excluded_rows": 0,
                "status": rec.get("status", "finished"),
            }

    # Legacy fallback: strictly scope to the newest single (engine, model, quant, kv) config.
    # Never mix models/quants/engines, and do NOT invent goodput without busy_ms.
    rows = read_recent_runs(limit=500, csv_path=STATE.csv_path)
    if rows:
        newest = rows[0]
        sig = (newest.get("engine"), newest.get("model"), newest.get("quant"), newest.get("kv"))
        scoped = [r for r in rows if (r.get("engine"), r.get("model"), r.get("quant"), r.get("kv")) == sig]
        return {
            "run_id": None,
            "label": f"Legacy CSV: {sig[1]} {sig[3] or ''}".strip(),
            "fingerprint": {"engine": sig[0], "model": sig[1], "quant": sig[2], "kv": sig[3]},
            "turns": scoped,
            "wall_window_s": None,
            "timestamp": newest.get("timestamp"),
            "is_legacy": True,
            "excluded_rows": len(rows) - len(scoped),
            "status": "legacy",
        }

    return {
        "run_id": None,
        "label": "No runs yet",
        "fingerprint": {},
        "turns": [],
        "wall_window_s": None,
        "timestamp": None,
        "is_legacy": False,
        "excluded_rows": 0,
        "status": "empty",
    }


def _roofline_profile_for_model(model_name: str | None) -> tuple[str, dict[str, float]]:
    low = (model_name or "").lower()
    if "qwen3-0.6b" in low or "0.6b" in low:
        return "qwen3-0.6b", MODEL_ROOFLINE_PROFILES["qwen3-0.6b"]
    return "qwen4-35b-a3b", MODEL_ROOFLINE_PROFILES["qwen4-35b-a3b"]


def compute_efficiency_kpis(
    *,
    slo_profile: str | None = None,
    cost_per_kwh: float | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Compute all 18 LLM serving & hardware KPIs strictly from verified, scoped measurements."""
    now_iso = datetime.now(timezone.utc).isoformat()
    profile_key = slo_profile if slo_profile in SLO_PROFILES else STATE.slo_profile
    prof = SLO_PROFILES[profile_key]
    slo_ttft = float(prof["ttft_ms"])
    slo_itl = float(prof["itl_ms"])
    kwh_rate = float(cost_per_kwh if cost_per_kwh is not None else STATE.cost_per_kwh)

    hw = SAMPLER.latest()
    hw_ts = hw.get("timestamp") or now_iso
    eng = STATE.last_engine_metrics or {}
    eng_online = eng.get("status") == "online"

    scope = _select_scoped_turns(run_id=run_id)
    turns = scope["turns"]
    is_legacy = bool(scope["is_legacy"])
    fp = scope["fingerprint"] or {}
    scope_ts = scope["timestamp"] or now_iso
    hist_tag = "measured" if eng_online and not is_legacy else "stale"

    summary = summarize_run_turns(
        turns,
        slo_profile=profile_key,
        cost_per_kwh=kwh_rate,
        wall_window_s=scope.get("wall_window_s"),
    ) if turns else summarize_run_turns([], slo_profile=profile_key, cost_per_kwh=kwh_rate)

    ttft_b = summary["ttft"]
    itl_b = summary["itl"]
    gp = summary["goodput"]
    n_turns = summary["n_turns"]

    # Legacy CSV lacks busy_ms, so goodput MUST stay N/A instead of guessing/averaging rates.
    if is_legacy or gp["goodput_tps"] is None:
        gp_kpi = {
            "value": None,
            "unit": "tok/s",
            "tag": "na",
            "sub": "Legacy CSV lacks busy_ms (run bench_runner)" if is_legacy else "No SLO turns with busy_ms",
            "reason": "Legacy CSV lacks busy_ms" if is_legacy else "No valid turns in scope",
            "n": n_turns,
            "slo_breakdown": summary["slo_breakdown"] if not is_legacy else None,
            "timestamp": scope_ts,
        }
    else:
        gp_sub = f"{gp['slo_pass']}/{gp['slo_total']} SLO · out {gp['output_tps']} tok/s"
        gp_kpi = {
            "value": gp["goodput_tps"],
            "unit": "tok/s",
            "tag": "measured" if eng_online else "stale",
            "sub": gp_sub,
            "output_tps": gp["output_tps"],
            "slo_output_tokens": gp["slo_output_tokens"],
            "total_output_tokens": gp["total_output_tokens"],
            "slo_fail_ttft": gp["slo_fail_ttft"],
            "slo_fail_itl": gp["slo_fail_itl"],
            "slo_fail_both": gp["slo_fail_both"],
            "slo_fail_missing": gp["slo_fail_missing"],
            "slo_breakdown": gp["slo_breakdown"],
            "busy_s": gp["busy_s"],
            "n": gp["slo_total"],
            "timestamp": scope_ts,
        }

    # SLO attainment uses real busy_ms turns when available; on legacy CSV keep clearly stale over scoped config.
    if is_legacy:
        slo_pass_n = 0
        slo_fail_ttft = 0
        slo_fail_itl = 0
        slo_fail_both = 0
        slo_fail_missing = 0
        legacy_failures: list[dict[str, Any]] = []
        for idx, t in enumerate(turns):
            if t.get("ttft_ms") is None or t.get("tpot_ms") is None:
                slo_fail_missing += 1
                legacy_failures.append({
                    "index": idx,
                    "turn_id": t.get("turn_id"),
                    "task_name": t.get("task_name"),
                    "failed_conditions": ["missing_metrics"],
                    "ttft_ms": t.get("ttft_ms"),
                    "itl_ms": t.get("tpot_ms"),
                    "tpot_ms": t.get("tpot_ms"),
                    "itl_metric": None,
                })
                continue
            ft = float(t["ttft_ms"]) > slo_ttft
            fi = float(t["tpot_ms"]) > slo_itl
            if ft and fi:
                slo_fail_both += 1
                legacy_failures.append({
                    "index": idx,
                    "turn_id": t.get("turn_id"),
                    "task_name": t.get("task_name"),
                    "failed_conditions": ["ttft", "itl"],
                    "ttft_ms": float(t["ttft_ms"]),
                    "itl_ms": float(t["tpot_ms"]),
                    "tpot_ms": float(t["tpot_ms"]),
                    "itl_metric": "tpot_ms",
                })
            elif ft:
                slo_fail_ttft += 1
                legacy_failures.append({
                    "index": idx,
                    "turn_id": t.get("turn_id"),
                    "task_name": t.get("task_name"),
                    "failed_conditions": ["ttft"],
                    "ttft_ms": float(t["ttft_ms"]),
                    "itl_ms": float(t["tpot_ms"]),
                    "tpot_ms": float(t["tpot_ms"]),
                    "itl_metric": "tpot_ms",
                })
            elif fi:
                slo_fail_itl += 1
                legacy_failures.append({
                    "index": idx,
                    "turn_id": t.get("turn_id"),
                    "task_name": t.get("task_name"),
                    "failed_conditions": ["itl"],
                    "ttft_ms": float(t["ttft_ms"]),
                    "itl_ms": float(t["tpot_ms"]),
                    "tpot_ms": float(t["tpot_ms"]),
                    "itl_metric": "tpot_ms",
                })
            else:
                slo_pass_n += 1
        slo_n = slo_pass_n + slo_fail_ttft + slo_fail_itl + slo_fail_both
        slo_pct = round((slo_pass_n / slo_n) * 100.0, 1) if slo_n else None
        slo_sub = f"{slo_pass_n}/{slo_n} · {scope['label']}" if slo_n else "No eligible turns"
        slo_tag = "stale" if slo_pct is not None else "na"
        slo_breakdown = {
            "pass": slo_pass_n,
            "fail_ttft": slo_fail_ttft,
            "fail_itl": slo_fail_itl,
            "fail_both": slo_fail_both,
            "fail_missing": slo_fail_missing,
            "itl_p95_fail_tpot_pass": 0,
            "tool_call_buffered_gap_count": 0,
            "total_turns": len(turns),
            "slo_total": slo_n,
            "slo_ttft_ms": slo_ttft,
            "slo_itl_ms": slo_itl,
            "itl_metric_counts": {"itl_p95_ms": 0, "tpot_ms": slo_n},
            "turn_failures": legacy_failures,
            "homogeneous": summary["homogeneous"],
            "distinct_configs": summary["distinct_configs"],
        }
        gp_kpi["slo_breakdown"] = slo_breakdown
    else:
        slo_pct = gp["slo_pct"]
        slo_n = gp["slo_total"]
        slo_sub = f"{gp['slo_pass']}/{slo_n} · TTFT≤{int(slo_ttft/1000)}s ITL≤{int(slo_itl)}ms" if slo_n else "No eligible turns"
        slo_tag = ("measured" if eng_online else "stale") if slo_pct is not None else "na"
        slo_breakdown = gp["slo_breakdown"]

    # Percentiles: P50 / P95 / P99 with low-confidence flag when n < 100
    ttft_tag = ("measured" if eng_online else "stale") if ttft_b["p99"] is not None else "na"
    ttft_conf = "low confidence" if ttft_b["low_confidence_p99"] else "verified n>=100"
    itl_tag = ("measured" if eng_online else "stale") if itl_b["p99"] is not None else "na"
    itl_conf = "low confidence" if itl_b["low_confidence_p99"] else "verified n>=100"

    # Live-only metrics: strictly N/A when engine is offline (NEVER a "Live" zero!)
    if eng_online:
        deferred_live = int(eng["requests_deferred"]) if eng.get("requests_deferred") is not None else None
        if STATE.queue_wait_ms_last is not None:
            queue_kpi = {
                "value": round(STATE.queue_wait_ms_last, 2),
                "unit": "ms",
                "tag": "measured",
                "sub": f"TTFT−prompt_ms · def:{deferred_live if deferred_live is not None else '?'}",
                "n": len(STATE.session_turns),
                "timestamp": now_iso,
            }
        else:
            queue_kpi = {
                "value": None,
                "unit": "ms",
                "tag": "na",
                "sub": "Awaiting first streaming turn",
                "reason": "No turn with prompt_ms yet",
                "n": 0,
                "timestamp": now_iso,
            }

        busy_val = eng.get("n_busy_slots_per_decode")
        proc_val = eng.get("requests_processing")
        if busy_val is not None:
            batch_kpi = {
                "value": round(float(busy_val), 2),
                "unit": "slots",
                "tag": "live",
                "sub": f"processing: {proc_val if proc_val is not None else '?'} · def: {deferred_live if deferred_live is not None else '?'}",
                "n": 1,
                "timestamp": now_iso,
            }
        elif proc_val is not None:
            batch_kpi = {
                "value": int(proc_val),
                "unit": "slots",
                "tag": "live",
                "sub": "Single-slot (-np 1)" if int(proc_val) <= 1 else "Concurrent batch",
                "n": 1,
                "timestamp": now_iso,
            }
        else:
            batch_kpi = {
                "value": None,
                "unit": "slots",
                "tag": "na",
                "sub": "Not emitted by engine",
                "reason": "Engine exposes no slot counter",
                "n": 0,
                "timestamp": now_iso,
            }

        if eng.get("preemption_supported") and eng.get("kv_preemptions_total") is not None:
            cur_p = int(eng["kv_preemptions_total"])
            now_mono = time.monotonic()
            if STATE.engine_preemption_base is None or cur_p < STATE.engine_preemption_base:
                STATE.engine_preemption_base = cur_p
                STATE.engine_preemption_base_ts = now_mono
            elapsed_min = max(1.0 / 60.0, (now_mono - (STATE.engine_preemption_base_ts or now_mono)) / 60.0)
            p_rate = round((cur_p - STATE.engine_preemption_base) / elapsed_min, 2)
            preempt_kpi = {
                "value": p_rate,
                "unit": "/min",
                "tag": "live",
                "sub": f"KV preempt: {cur_p} · aborted: {STATE.aborted_total} (excl.)",
                "kv_preemptions_total": cur_p,
                "aborted_total": STATE.aborted_total,
                "n": 1,
                "timestamp": now_iso,
            }
        else:
            preempt_kpi = {
                "value": None,
                "unit": "/min",
                "tag": "na",
                "sub": f"No KV preemption counter · aborted: {STATE.aborted_total}",
                "reason": "Engine exposes no preemption counter",
                "aborted_total": STATE.aborted_total,
                "n": 0,
                "timestamp": now_iso,
            }

        kv_ratio = eng.get("kv_cache_usage_ratio")
        if kv_ratio is not None:
            kv_kpi = {
                "value": round(float(kv_ratio) * 100.0, 1),
                "unit": "%",
                "tag": "live",
                "sub": f"{eng.get('kv_cache_tokens')} tok" if eng.get("kv_cache_tokens") is not None else "Live engine ratio",
                "n": 1,
                "timestamp": now_iso,
            }
        else:
            ntm = eng.get("n_tokens_max")
            kv_kpi = {
                "value": None,
                "unit": "%",
                "tag": "na",
                "sub": f"Not emitted by build (max seq {ntm})" if ntm is not None else "Not emitted by llama.cpp b13604",
                "reason": "Engine does not emit kv_cache_usage_ratio",
                "n": 0,
                "timestamp": now_iso,
            }

        ptx = hw.get("pcie_tx_mbs")
        prx = hw.get("pcie_rx_mbs")
        if ptx is not None or prx is not None:
            pcie_total_mbs = round((ptx or 0.0) + (prx or 0.0), 2)
            pcie_pct = round(min(100.0, (pcie_total_mbs / (PCIE_MEASURED_PROBE_GBS * 1024.0)) * 100.0), 2)
            pcie_kpi = {
                "value": pcie_pct,
                "unit": "%",
                "tag": "live",
                "sub": f"{pcie_total_mbs:.1f} MB/s / {PCIE_MEASURED_PROBE_GBS} GB/s · Gen{hw.get('pcie_gen') or '?'}x{hw.get('pcie_width') or '?'}",
                "tx_mbs": ptx,
                "rx_mbs": prx,
                "n": 1,
                "timestamp": hw_ts,
            }
        else:
            pcie_kpi = {
                "value": None,
                "unit": "%",
                "tag": "na",
                "sub": "NVML PCIe counter unavailable",
                "reason": "NVML PCIe counter unavailable",
                "n": 0,
                "timestamp": hw_ts,
            }
    else:
        STATE.engine_preemption_base = None
        STATE.engine_preemption_base_ts = None
        queue_kpi = {"value": None, "unit": "ms", "tag": "na", "sub": "Engine offline", "reason": "Engine offline", "n": 0, "timestamp": now_iso}
        batch_kpi = {"value": None, "unit": "slots", "tag": "na", "sub": "Engine offline", "reason": "Engine offline", "n": 0, "timestamp": now_iso}
        preempt_kpi = {
            "value": None,
            "unit": "/min",
            "tag": "na",
            "sub": f"Engine offline · aborted: {STATE.aborted_total}",
            "reason": "Engine offline",
            "aborted_total": STATE.aborted_total,
            "n": 0,
            "timestamp": now_iso,
        }
        kv_kpi = {"value": None, "unit": "%", "tag": "na", "sub": "Engine offline", "reason": "Engine offline", "n": 0, "timestamp": now_iso}
        pcie_kpi = {"value": None, "unit": "%", "tag": "na", "sub": "Engine offline (traffic != overhead)", "reason": "Engine offline", "n": 0, "timestamp": hw_ts}

    # Prefill & Decode: live engine gauge when online & non-null, else scoped run weighted throughput
    live_pre = eng.get("prefill_tps") if eng_online else None
    live_dec = eng.get("decode_tps") if eng_online else None
    eff_pre = live_pre if live_pre is not None else summary["prefill_tps"]
    eff_dec = live_dec if live_dec is not None else summary["decode_tps"]

    # Prefix cache hit rate: prefer scoped run turns, else live engine Prometheus counters
    if summary["prefix_cache_hit_pct"] is not None:
        prefix_kpi = {
            "value": summary["prefix_cache_hit_pct"],
            "unit": "%",
            "tag": hist_tag,
            "sub": f"{summary['cache_tokens']}/{(summary['cache_tokens'] or 0) + (summary['prompt_eval_tokens'] or 0)} tok",
            "n": n_turns,
            "timestamp": scope_ts,
        }
    elif eng_online and eng.get("prompt_tokens_cached_total") is not None and eng.get("prompt_tokens_total") is not None:
        c_tok = int(eng["prompt_tokens_cached_total"])
        p_tok = int(eng["prompt_tokens_total"])
        denom = c_tok + p_tok
        prefix_kpi = {
            "value": round((c_tok / denom) * 100.0, 1) if denom > 0 else None,
            "unit": "%",
            "tag": "live" if denom > 0 else "na",
            "sub": f"{c_tok}/{denom} tok (engine total)" if denom > 0 else "No prompts processed yet",
            "n": denom,
            "timestamp": now_iso,
        }
    else:
        prefix_kpi = {
            "value": None,
            "unit": "%",
            "tag": "na",
            "sub": "No cache_n data in scope",
            "reason": "Run bench_runner or send prompts",
            "n": 0,
            "timestamp": scope_ts,
        }

    # Speculative decoding acceptance
    if summary["spec_accept_pct"] is not None:
        spec_kpi = {"value": summary["spec_accept_pct"], "unit": "%", "tag": hist_tag, "sub": "Scoped run drafts", "n": n_turns, "timestamp": scope_ts}
    elif eng_online and eng.get("spec_decode_draft_tokens_total"):
        dt = int(eng["spec_decode_draft_tokens_total"])
        da = int(eng.get("spec_decode_accepted_tokens_total") or 0)
        spec_kpi = {"value": round((da / dt) * 100.0, 1), "unit": "%", "tag": "live", "sub": f"{da}/{dt} drafts", "n": dt, "timestamp": now_iso}
    else:
        spec_kpi = {"value": None, "unit": "%", "tag": "na", "sub": "No drafter active", "reason": "No speculative draft tokens", "n": 0, "timestamp": now_iso}

    # Quantization accuracy loss: strictly N/A unless a real external Q8_0+ baseline exists!
    active_model = fp.get("model") or STATE.engine_config.get("model")
    active_quant = fp.get("quant") or STATE.engine_config.get("quant")
    quant_loss = read_baseline_quant_loss(STATE.baselines_path, active_model=active_model, active_quant=active_quant)
    quant_kpi = {
        "value": quant_loss["value"],
        "unit": "pp",
        "tag": quant_loss["tag"],
        "sub": quant_loss["sub"],
        "baseline_quant": quant_loss["baseline_quant"],
        "n": quant_loss["n"],
        "timestamp": now_iso,
        **({"reason": quant_loss["sub"]} if quant_loss["value"] is None else {}),
    }

    # Hardware estimates: ALWAYS tagged "estimated", GPU GDDR6 & DDR5-4800 RAM reported separately!
    profile_name, rprof = _roofline_profile_for_model(active_model)
    gpu_bw_gbs = None
    ram_bw_gbs = None
    gpu_bw_pct = None
    ram_bw_pct = None
    if eff_dec and eff_dec > 0:
        gpu_bw_gbs = round(float(eff_dec) * rprof["gpu_bytes_per_tok_gb"], 2)
        ram_bw_gbs = round(float(eff_dec) * rprof["ram_bytes_per_tok_gb"], 2)
        gpu_bw_pct = round(min(100.0, (gpu_bw_gbs / GPU_PEAK_MEM_BW_GBS) * 100.0), 1)
        ram_bw_pct = round(min(100.0, (ram_bw_gbs / SYS_RAM_PEAK_BW_GBS) * 100.0), 1) if rprof["ram_bytes_per_tok_gb"] > 0 else 0.0
    mem_ctrl = hw.get("mem_ctrl_util_pct") if eng_online else None
    bw_sub = (
        f"GPU {gpu_bw_gbs}/{GPU_PEAK_MEM_BW_GBS} GB/s · RAM {ram_bw_gbs}/{SYS_RAM_PEAK_BW_GBS} GB/s"
        if gpu_bw_gbs is not None
        else f"GPU peak {GPU_PEAK_MEM_BW_GBS} GB/s · DDR5 {SYS_RAM_PEAK_BW_GBS} GB/s"
    )
    mem_bw_kpi = {
        "value": gpu_bw_pct,
        "unit": "%",
        "tag": "estimated" if gpu_bw_pct is not None else "na",
        "sub": bw_sub,
        "gpu_bw_pct": gpu_bw_pct,
        "gpu_est_gbs": gpu_bw_gbs,
        "gpu_peak_gbs": GPU_PEAK_MEM_BW_GBS,
        "ram_bw_pct": ram_bw_pct,
        "ram_est_gbs": ram_bw_gbs,
        "ram_peak_gbs": SYS_RAM_PEAK_BW_GBS,
        "nvml_mem_ctrl_pct": mem_ctrl,
        "n": n_turns,
        "timestamp": scope_ts,
        **({"reason": "No decode throughput in scope"} if gpu_bw_pct is None else {}),
    }

    # Arithmetic intensity using DENSE FP16 TC peak (15.28 TFLOPS, NOT 2:4 sparse 34.0!)
    arith_intensity = round((2.0 * rprof["active_params_b"]) / rprof["total_bytes_per_tok_gb"], 2)
    ai_formula = f"2 × {rprof['active_params_b']}B / {rprof['total_bytes_per_tok_gb']} GB/tok"
    ai_kpi = {
        "value": arith_intensity,
        "unit": "FLOP/B",
        "tag": "estimated",
        "sub": f"{ai_formula} · Ridge {GPU_RIDGE_POINT_FLOP_B} (dense {GPU_DENSE_FP16_TC_TFLOPS} TFLOPS)",
        "formula": ai_formula,
        "model_profile": profile_name,
        "dense_peak_fp16_tflops": GPU_DENSE_FP16_TC_TFLOPS,
        "dense_peak_fp32_tflops": GPU_DENSE_FP32_TFLOPS,
        "peak_bw_gbs": GPU_PEAK_MEM_BW_GBS,
        "ridge_point_flop_b": GPU_RIDGE_POINT_FLOP_B,
        "n": 0,
        "timestamp": now_iso,
    }

    # Energy & cost: strictly integrated GPU joules / output tokens from the exact same turns, labeled "GPU only"
    tok_per_j = summary["tokens_per_joule"]
    cost_1m = summary["cost_per_1m_usd"]
    e_turns = summary["energy_turns"]
    e_tag = ("measured" if eng_online else "stale") if tok_per_j is not None else "na"
    energy_sub = (
        f"GPU only · {summary['gpu_energy_j']} J across {e_turns} turns"
        if tok_per_j is not None
        else "GPU only · No integrated energy samples yet"
    )
    cost_sub = (
        f"GPU only · ${kwh_rate:.2f}/kWh ({e_turns} turns)"
        if cost_1m is not None
        else f"GPU only · ${kwh_rate:.2f}/kWh (no energy samples)"
    )

    cpu_info = (
        {
            "cpu_power_status": hw["cpu_power_status"],
            "cpu_power_source": hw.get("cpu_power_source"),
            "cpu_power_reason": hw.get("cpu_power_reason"),
        }
        if hw.get("cpu_power_status") in ("available", "blocked")
        else _get_cpu_energy_meter().status_info()
    )

    return {
        "slo_profile": profile_key,
        "slo_ttft_ms": slo_ttft,
        "slo_itl_ms": slo_itl,
        "cost_per_kwh": kwh_rate,
        "sample_runs": n_turns,
        "engine_online": eng_online,
        "cpu_power_status": cpu_info["cpu_power_status"],
        "cpu_power_source": cpu_info["cpu_power_source"],
        "cpu_power_reason": cpu_info["cpu_power_reason"],
        "cpu_power_w": hw.get("cpu_power_w"),
        "cpu_energy": {
            "scope": "CPU package (Windows EMI RAPL)",
            "cpu_energy_j": summary["cpu_energy_j"],
            "cpu_energy_turns": summary["cpu_energy_turns"],
            "cpu_tokens_per_joule": summary["cpu_tokens_per_joule"],
            "gpu_plus_cpu_scope": "GPU + CPU package (excludes RAM/display/SSD/VRM loss)",
            "total_energy_j": summary["total_energy_j"],
            "total_energy_turns": summary["total_energy_turns"],
            "total_tokens_per_joule": summary["total_tokens_per_joule"],
            "total_cost_per_1m_usd": summary["total_cost_per_1m_usd"],
        },
        "slo_breakdown": slo_breakdown,
        "scope": {
            "run_id": scope["run_id"],
            "label": scope["label"],
            "status": scope["status"],
            "is_legacy": is_legacy,
            "excluded_rows": scope["excluded_rows"],
            "fingerprint": fp,
            "timestamp": scope_ts,
        },
        "task_success": {
            "task_success_pct": summary["task_success_pct"],
            "task_passed": summary["task_passed"],
            "task_total": summary["task_total"],
            "tool_parsed_pct": summary["tool_parsed_pct"],
            "tool_parsed": summary["tool_parsed"],
            "tool_total": summary["tool_total"],
            "finish_reason_counts": summary["finish_reason_counts"],
            "truncated_count": summary["truncated_count"],
            "truncated_total": summary["truncated_total"],
            "truncated_pct": summary["truncated_pct"],
        },
        "offload": _build_offload_snapshot(hw, eng),
        "ridge_point_flop_b": GPU_RIDGE_POINT_FLOP_B,
        "gpu_dense_fp16_tflops": GPU_DENSE_FP16_TC_TFLOPS,
        "gpu_peak_bw_gbs": GPU_PEAK_MEM_BW_GBS,
        "sys_ram_peak_bw_gbs": SYS_RAM_PEAK_BW_GBS,
        "pcie_probe_gbs": PCIE_MEASURED_PROBE_GBS,
        "kpis": {
            "goodput": gp_kpi,
            "slo_attainment": {
                "value": slo_pct,
                "unit": "%",
                "tag": slo_tag,
                "sub": slo_sub,
                "slo_breakdown": slo_breakdown,
                "n": slo_n,
                "timestamp": scope_ts,
            },
            "p99_ttft_ms": {
                "value": ttft_b["p99"],
                "unit": "ms",
                "tag": ttft_tag,
                "sub": f"P50 {ttft_b['p50']} · P95 {ttft_b['p95']} · {ttft_conf}" if ttft_b["n"] else "No turns in scope",
                "p50": ttft_b["p50"],
                "p95": ttft_b["p95"],
                "p99": ttft_b["p99"],
                "low_confidence_p99": ttft_b["low_confidence_p99"],
                "n": ttft_b["n"],
                "timestamp": scope_ts,
            },
            "p99_itl_ms": {
                "value": itl_b["p99"],
                "unit": "ms/tok",
                "tag": itl_tag,
                "sub": f"P50 {itl_b['p50']} · P95 {itl_b['p95']} · {itl_b['source']} · {itl_conf}" if itl_b["n"] else "No turns in scope",
                "p50": itl_b["p50"],
                "p95": itl_b["p95"],
                "p99": itl_b["p99"],
                "source": itl_b["source"],
                "low_confidence_p99": itl_b["low_confidence_p99"],
                "n": itl_b["n"],
                "timestamp": scope_ts,
            },
            "queueing_delay_ms": queue_kpi,
            "prefill_tps": {
                "value": round(float(eff_pre), 1) if eff_pre is not None else None,
                "unit": "tok/s",
                "tag": "live" if live_pre is not None else (hist_tag if eff_pre is not None else "na"),
                "sub": "Live /metrics" if live_pre is not None else f"{'Weighted run' if not is_legacy else 'Legacy run'} (n={n_turns})",
                "n": 1 if live_pre is not None else n_turns,
                "timestamp": now_iso if live_pre is not None else scope_ts,
            },
            "decode_tps": {
                "value": round(float(eff_dec), 1) if eff_dec is not None else None,
                "unit": "tok/s",
                "tag": "live" if live_dec is not None else (hist_tag if eff_dec is not None else "na"),
                "sub": "Live /metrics" if live_dec is not None else f"{'Weighted run' if not is_legacy else 'Legacy run'} (n={n_turns})",
                "n": 1 if live_dec is not None else n_turns,
                "timestamp": now_iso if live_dec is not None else scope_ts,
            },
            "kv_cache_util_pct": kv_kpi,
            "prefix_cache_hit_pct": prefix_kpi,
            "preemption_rate": preempt_kpi,
            "effective_batch_size": batch_kpi,
            "spec_accept_pct": spec_kpi,
            "mem_bw_util_pct": mem_bw_kpi,
            "arithmetic_intensity": ai_kpi,
            "pcie_utilization": pcie_kpi,
            "quant_accuracy_loss": quant_kpi,
            "cost_per_1m_tokens": {
                "value": cost_1m,
                "unit": "$/1M",
                "tag": e_tag,
                "sub": cost_sub,
                "scope": "GPU only",
                "n": e_turns,
                "timestamp": scope_ts,
                **({"reason": "No integrated energy samples"} if cost_1m is None else {}),
            },
            "tokens_per_joule": {
                "value": tok_per_j,
                "unit": "tok/J",
                "tag": e_tag,
                "sub": energy_sub,
                "scope": "GPU only",
                "gpu_energy_j": summary["gpu_energy_j"],
                "n": e_turns,
                "timestamp": scope_ts,
                **({"reason": "No integrated energy samples"} if tok_per_j is None else {}),
            },
        },
        "timestamp": now_iso,
    }


@app.get("/api/kpis")
async def api_kpis(
    slo: str | None = Query(default=None),
    rate: float | None = Query(default=None, ge=0.0, le=5.0),
    run_id: str | None = Query(default=None),
) -> dict[str, Any]:
    if slo in SLO_PROFILES:
        STATE.slo_profile = slo
    if rate is not None:
        STATE.cost_per_kwh = float(rate)
    return await asyncio.to_thread(
        compute_efficiency_kpis,
        slo_profile=STATE.slo_profile,
        cost_per_kwh=STATE.cost_per_kwh,
        run_id=run_id,
    )


@app.get("/api/offload")
async def api_offload() -> dict[str, Any]:
    return _build_offload_snapshot(SAMPLER.latest(), STATE.last_engine_metrics or {})


@app.get("/api/engine_config")
async def get_engine_config() -> dict[str, Any]:
    return STATE.engine_config


@app.post("/api/engine_config")
async def set_engine_config(request: Request) -> dict[str, Any]:
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Expected JSON object")
    STATE.engine_config = dict(body)
    return STATE.engine_config


@app.post("/api/runs/start")
async def api_runs_start(request: Request) -> dict[str, Any]:
    body = await request.json()
    label = str(body.get("label") or body.get("engine") or "run")
    engine = str(body.get("engine") or STATE.active_engine)
    run_id = make_run_id(engine, label)
    hw = SAMPLER.latest()
    fingerprint = {
        "engine": engine,
        "build": body.get("build", ""),
        "model": body.get("model", ""),
        "quant": body.get("quant", ""),
        "kv": body.get("kv", ""),
        "ctx": body.get("ctx"),
        "flags": body.get("flags", {}),
        "flags_raw": body.get("flags_raw", ""),
        "hardware": body.get("hardware") or {
            "gpu": hw.get("gpu_name"),
            "driver": hw.get("driver_version"),
            "vram_total_mb": hw.get("vram_total_mb"),
            "ram_total_gb": hw.get("ram_total_gb"),
            "cpu": "AMD Ryzen 5 7235HS (4C/8T)",
            "gpu_dense_fp16_tflops": GPU_DENSE_FP16_TC_TFLOPS,
            "gpu_peak_bw_gbs": GPU_PEAK_MEM_BW_GBS,
            "sys_ram_peak_bw_gbs": SYS_RAM_PEAK_BW_GBS,
        },
    }
    record = {
        "run_id": run_id,
        "label": label,
        "status": "running",
        "notes": body.get("notes", ""),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "started_mono": time.monotonic(),
        "finished_at": None,
        "wall_window_s": None,
        "fingerprint": fingerprint,
        "turns": [],
        "summary": None,
    }
    await asyncio.to_thread(save_run_record, STATE.runs_dir, record)
    if body.get("activate", True):
        STATE.active_run_id = run_id
        STATE.engine_config = {
            **STATE.engine_config,
            "model": fingerprint["model"],
            "quant": fingerprint["quant"],
            "kv": fingerprint["kv"],
            "ctx": fingerprint["ctx"],
            "build": fingerprint["build"],
            "flags_raw": fingerprint["flags_raw"],
            **(fingerprint["flags"] if isinstance(fingerprint["flags"], dict) else {}),
        }
    return {"run_id": run_id, "record": record}


@app.post("/api/runs/{run_id}/finish")
async def api_runs_finish(run_id: str, request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except Exception:
        body = {}
    with STATE._runs_lock:
        rec = load_run_record(STATE.runs_dir, run_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        status = str(body.get("status", "finished"))
        wall_s = body.get("wall_window_s")
        if wall_s is None and rec.get("started_mono") is not None:
            wall_s = round(max(0.001, time.monotonic() - float(rec["started_mono"])), 3)
        rec["status"] = status
        rec["finished_at"] = datetime.now(timezone.utc).isoformat()
        rec["wall_window_s"] = wall_s
        if body.get("error"):
            rec["error"] = str(body["error"])
        if body.get("notes"):
            rec["notes"] = str(body["notes"])
        rec["summary"] = summarize_run_turns(
            rec.get("turns") or [],
            slo_profile=STATE.slo_profile,
            cost_per_kwh=STATE.cost_per_kwh,
            wall_window_s=wall_s,
        )
        save_run_record(STATE.runs_dir, rec)
    if STATE.active_run_id == run_id and body.get("deactivate", False):
        STATE.active_run_id = None
    return rec


@app.post("/api/runs/{run_id}/grade")
async def api_runs_grade(run_id: str, request: Request) -> dict[str, Any]:
    body = await request.json()
    turn_id = body.get("turn_id")
    with STATE._runs_lock:
        rec = load_run_record(STATE.runs_dir, run_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        turns = rec.get("turns") or []
        target = next((t for t in reversed(turns) if t.get("turn_id") == turn_id), turns[-1] if turns and not turn_id else None)
        if target is None:
            raise HTTPException(status_code=404, detail=f"Turn '{turn_id}' not found")
        if "tool_parsed" in body:
            target["tool_parsed"] = body["tool_parsed"]
        if "task_passed" in body:
            target["task_passed"] = body["task_passed"]
        if "task_name" in body:
            target["task_name"] = body["task_name"]
        rec["summary"] = summarize_run_turns(
            turns,
            slo_profile=STATE.slo_profile,
            cost_per_kwh=STATE.cost_per_kwh,
            wall_window_s=rec.get("wall_window_s"),
        )
        save_run_record(STATE.runs_dir, rec)
    return {"ok": True, "turn_id": target.get("turn_id"), "summary": rec["summary"]}


@app.get("/api/runs")
async def api_runs() -> dict[str, Any]:
    items = await asyncio.to_thread(list_run_records, STATE.runs_dir)
    compact = []
    for r in items:
        existing_summary = r.get("summary")
        if isinstance(existing_summary, dict) and "slo_breakdown" in existing_summary:
            summary = existing_summary
        else:
            summary = summarize_run_turns(
                r.get("turns") or [],
                slo_profile=STATE.slo_profile,
                cost_per_kwh=STATE.cost_per_kwh,
                wall_window_s=r.get("wall_window_s"),
            )
        compact.append({
            "run_id": r.get("run_id"),
            "label": r.get("label"),
            "status": r.get("status"),
            "started_at": r.get("started_at"),
            "finished_at": r.get("finished_at"),
            "n_turns": len(r.get("turns") or []),
            "fingerprint": r.get("fingerprint", {}),
            "summary": summary,
            "slo_breakdown": summary.get("slo_breakdown"),
            "error": r.get("error"),
        })
    return {"runs": compact, "active_run_id": STATE.active_run_id}


@app.get("/api/runs/{run_id}")
async def api_run_detail(run_id: str) -> dict[str, Any]:
    rec = await asyncio.to_thread(load_run_record, STATE.runs_dir, run_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    return rec


@app.get("/api/compare")
async def api_compare(a: str = Query(...), b: str = Query(...)) -> dict[str, Any]:
    ra = await asyncio.to_thread(load_run_record, STATE.runs_dir, a)
    rb = await asyncio.to_thread(load_run_record, STATE.runs_dir, b)
    if ra is None or rb is None:
        raise HTTPException(status_code=404, detail="One or both run IDs not found")
    if ra.get("summary") is None:
        ra["summary"] = summarize_run_turns(ra.get("turns") or [], slo_profile=STATE.slo_profile, cost_per_kwh=STATE.cost_per_kwh, wall_window_s=ra.get("wall_window_s"))
    if rb.get("summary") is None:
        rb["summary"] = summarize_run_turns(rb.get("turns") or [], slo_profile=STATE.slo_profile, cost_per_kwh=STATE.cost_per_kwh, wall_window_s=rb.get("wall_window_s"))
    return compare_run_summaries(ra, rb)


@app.get("/api/recent_runs")
async def api_recent_runs(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
    runs = await asyncio.to_thread(read_recent_runs, limit, STATE.csv_path)
    return {"runs": runs, "last_turn": STATE.last_turn}


@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket) -> None:
    await ws.accept()
    STATE.add_ws(ws)
    try:
        init_msg = {
            "type": "init",
            "hw": SAMPLER.latest(),
            "engine": STATE.last_engine_metrics or {"status": "offline", "engine": STATE.active_engine},
            "kpis": await asyncio.to_thread(compute_efficiency_kpis),
            "sync": SAMPLER.sync_info(),
            "last_turn": STATE.last_turn,
        }
        await ws.send_text(json.dumps(init_msg, separators=(",", ":")))
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            cmd = msg.get("cmd")
            if cmd == "ping":
                await ws.send_text(json.dumps({
                    "type": "pong",
                    "t": msg.get("t"),
                    "srv_us": SAMPLER.latest().get("sample_us"),
                    "hz": SAMPLER.sync_info().get("effective_hz"),
                }, separators=(",", ":")))
            elif cmd == "set_hz":
                try:
                    info = SAMPLER.set_mode(str(msg.get("mode", msg.get("hz", "auto"))))
                    STATE.publish_event({"type": "sync_rate", "data": info})
                except HTTPException:
                    pass
            elif cmd == "set_engine":
                try:
                    eng = STATE.normalize_engine(msg.get("engine"))
                    STATE.active_engine = eng
                    STATE.publish_event({"type": "engine_switched", "engine": eng})
                except HTTPException:
                    pass
            elif cmd == "set_slo":
                slo = str(msg.get("slo", "35b_moe"))
                if slo in SLO_PROFILES:
                    STATE.slo_profile = slo
                    kpis = await asyncio.to_thread(compute_efficiency_kpis)
                    await STATE._broadcast_ws_text(json.dumps({"type": "kpis", "data": kpis}, separators=(",", ":")))
            elif cmd == "set_rate":
                try:
                    rate = float(msg.get("rate", DEFAULT_COST_PER_KWH_USD))
                    if 0.0 <= rate <= 5.0:
                        STATE.cost_per_kwh = rate
                        kpis = await asyncio.to_thread(compute_efficiency_kpis)
                        await STATE._broadcast_ws_text(json.dumps({"type": "kpis", "data": kpis}, separators=(",", ":")))
                except (TypeError, ValueError):
                    pass
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        STATE.remove_ws(ws)


@app.get("/api/events")
async def api_events(request: Request) -> StreamingResponse:
    q = STATE.add_subscriber()

    async def event_stream() -> AsyncIterator[str]:
        try:
            init_payload = {
                "type": "connected",
                "engine": STATE.active_engine,
                "last_turn": STATE.last_turn,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            yield f"data: {json.dumps(init_payload, separators=(',', ':'))}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"data: {json.dumps(event, separators=(',', ':'))}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            STATE.remove_subscriber(q)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Pooled OpenAI-compatible pass-through proxy for qagent
# ---------------------------------------------------------------------------

async def _proxy_get(path: str, engine: str | None = None) -> JSONResponse:
    eng = STATE.normalize_engine(engine)
    base_url = STATE.engine_urls[eng]
    client = STATE.get_http_client()
    try:
        resp = await client.get(f"{base_url}{path}", headers=_upstream_auth_headers(), timeout=httpx.Timeout(3.0, connect=0.5))
        content_type = resp.headers.get("content-type", "")
        if "application/json" in content_type:
            return JSONResponse(status_code=resp.status_code, content=resp.json())
        return JSONResponse(status_code=resp.status_code, content={"status": resp.text.strip()})
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={"status": "offline", "engine": eng, "error": f"Engine at {base_url} unreachable: {exc}"},
        )


@app.get("/health")
async def proxy_health(engine: str | None = Query(default=None)) -> JSONResponse:
    return await _proxy_get("/health", engine)


@app.get("/v1/models")
async def proxy_models(request: Request, engine: str | None = Query(default=None)) -> JSONResponse:
    _verify_bridge_v1_request(request)
    return await _proxy_get("/v1/models", engine)


@app.get("/props")
async def proxy_props(engine: str | None = Query(default=None)) -> JSONResponse:
    return await _proxy_get("/props", engine)


@app.post("/v1/chat/completions")
async def proxy_chat_completions(request: Request, engine: str | None = Query(default=None)) -> Any:
    _verify_bridge_v1_request(request)
    header_eng = request.headers.get("x-leanllm-engine")
    eng = STATE.normalize_engine(engine or header_eng)
    base_url = STATE.engine_urls[eng]
    target_url = f"{base_url}/v1/chat/completions"

    raw_body = await request.body()
    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

    is_stream = bool(payload.get("stream", False))
    model_name = str(payload.get("model", "qwen4"))
    quant_meta = request.headers.get("x-leanllm-quant", os.environ.get("LEANLLM_QUANT", ""))
    kv_meta = request.headers.get("x-leanllm-kv", os.environ.get("LEANLLM_KV_TYPE", ""))
    ctx_meta = request.headers.get("x-leanllm-ctx", os.environ.get("LEANLLM_CTX", ""))
    run_id_hdr = request.headers.get("x-leanllm-run-id") or STATE.active_run_id
    tool_parsed_hdr = _parse_bool_header(request.headers.get("x-leanllm-tool-parsed"))
    task_passed_hdr = _parse_bool_header(request.headers.get("x-leanllm-task-passed"))
    prompt_text = _prompt_preview(payload)
    turn_id = f"turn-{int(time.time() * 1000)}-{threading.get_ident() % 1000}"
    t0 = time.perf_counter()

    pwr_sampler = _RequestPowerIntegrator(interval_s=0.025)
    pwr_sampler.start()

    forward_headers = {"content-type": "application/json"}
    auth = request.headers.get("authorization")
    if auth:
        forward_headers["authorization"] = auth
    forward_headers = _upstream_auth_headers(forward_headers)

    STATE.active_turns += 1
    if STATE.has_subscribers():
        STATE.publish_event({
            "type": "turn_start",
            "turn_id": turn_id,
            "engine": eng,
            "model": model_name,
            "stream": is_stream,
            "prompt": prompt_text,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

    client = STATE.get_http_client()

    if not is_stream:
        try:
            resp = await client.post(
                target_url,
                content=raw_body,
                headers=forward_headers,
                timeout=httpx.Timeout(300.0, connect=3.0),
            )
        except Exception as exc:
            pwr_sampler.finish()
            err_msg = f"Engine '{eng}' at {base_url} is offline: {exc}"
            STATE.publish_event({"type": "turn_error", "turn_id": turn_id, "engine": eng, "error": err_msg})
            return JSONResponse(status_code=503, content={"error": {"message": err_msg, "type": "engine_offline"}})
        finally:
            STATE.active_turns = max(0, STATE.active_turns - 1)

        t_end = time.perf_counter()
        gpu_energy_j, avg_gpu_power_w, energy_samples = pwr_sampler.finish()
        cpu_energy_j, avg_cpu_power_w = pwr_sampler.cpu_energy()
        if resp.status_code >= 400:
            err_text = resp.text[:500]
            STATE.publish_event({"type": "turn_error", "turn_id": turn_id, "engine": eng, "error": f"HTTP {resp.status_code}: {err_text}"})
            try:
                return JSONResponse(status_code=resp.status_code, content=resp.json())
            except Exception:
                return JSONResponse(status_code=resp.status_code, content={"error": {"message": err_text}})

        data = resp.json()
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
        choices = data.get("choices") if isinstance(data.get("choices"), list) else []
        first_choice = choices[0] if choices and isinstance(choices[0], dict) else {}
        first_msg = first_choice.get("message", {}) if isinstance(first_choice.get("message"), dict) else {}
        finish_reason = str(first_choice["finish_reason"]) if first_choice.get("finish_reason") else None
        content = str(first_msg.get("content") or "")
        reasoning_content = str(first_msg.get("reasoning_content") or "")
        reasoning_chars, content_chars = _split_think_text(content, reasoning_content)
        tool_calls_list = first_msg.get("tool_calls") if isinstance(first_msg.get("tool_calls"), list) else []
        tool_call_count = len(tool_calls_list) or _count_text_tool_calls(content)
        prompt_tokens = int(usage["prompt_tokens"]) if usage.get("prompt_tokens") is not None else None
        completion_tokens = int(usage["completion_tokens"]) if usage.get("completion_tokens") is not None else None
        if completion_tokens is None and timings.get("predicted_n") is not None:
            completion_tokens = int(timings["predicted_n"])
        reasoning_tokens = _extract_reasoning_tokens(usage, timings)
        content_tokens = (
            max(0, completion_tokens - reasoning_tokens)
            if (reasoning_tokens is not None and completion_tokens is not None)
            else None
        )
        truncated = finish_reason == "length"
        empty_content_with_reasoning = reasoning_chars > 0 and content_chars == 0 and tool_call_count == 0
        ptd = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
        cache_n = int(timings["cache_n"]) if timings.get("cache_n") is not None else (int(ptd["cached_tokens"]) if ptd.get("cached_tokens") is not None else None)
        if timings.get("prompt_n") is not None:
            prompt_n = int(timings["prompt_n"])
        elif prompt_tokens is not None and cache_n is not None:
            prompt_n = max(0, prompt_tokens - cache_n)
        else:
            prompt_n = prompt_tokens
        if prompt_tokens is None and prompt_n is not None and cache_n is not None:
            prompt_tokens = prompt_n + cache_n

        auto_tool_parsed = tool_parsed_hdr
        if auto_tool_parsed is None and tool_calls_list:
            ok = True
            for tc in tool_calls_list:
                raw_args = (tc.get("function") or {}).get("arguments")
                if isinstance(raw_args, str) and raw_args.strip():
                    try:
                        json.loads(raw_args)
                    except json.JSONDecodeError:
                        ok = False
                        break
            auto_tool_parsed = ok

        metrics = _compute_metrics(
            t0=t0,
            t_first=None,
            t_end=t_end,
            prompt_tokens=prompt_n,
            completion_tokens=completion_tokens,
            timings=timings,
        )
        busy_ms = round(max(0.1, (t_end - t0) * 1000.0), 2)
        gen_ms = round(float(timings["predicted_ms"]), 2) if timings.get("predicted_ms") is not None else None
        hw = SAMPLER.latest()
        if avg_gpu_power_w is not None:
            STATE.last_active_power_w = avg_gpu_power_w
        if metrics["decode_tps"] is not None:
            STATE.last_active_decode_tps = float(metrics["decode_tps"])
        ts = datetime.now(timezone.utc).isoformat()
        row = {
            "timestamp": ts,
            "engine": ENGINE_LABELS.get(eng, eng),
            "model": model_name,
            "quant": quant_meta,
            "kv": kv_meta,
            "ctx": ctx_meta,
            "stream": "false",
            "ttft_ms": metrics["ttft_ms"],
            "tpot_ms": metrics["tpot_ms"],
            "prefill_tps": metrics["prefill_tps"],
            "decode_tps": metrics["decode_tps"],
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tool_calls": tool_call_count,
            "vram_used_mb": hw.get("vram_used_mb"),
            "vram_total_mb": hw.get("vram_total_mb"),
            "gpu_util_pct": hw.get("gpu_util_pct"),
            "gpu_temp_c": hw.get("gpu_temp_c"),
            "ram_used_gb": hw.get("ram_used_gb"),
            "source": "proxy",
        }
        v2_turn = {
            **row,
            "turn_id": turn_id,
            "run_id": run_id_hdr,
            "busy_ms": busy_ms,
            "gen_ms": gen_ms,
            "cache_n": cache_n,
            "prompt_n": prompt_n,
            "draft_n": int(timings["draft_n"]) if timings.get("draft_n") is not None else None,
            "draft_n_accepted": int(timings["draft_n_accepted"]) if timings.get("draft_n_accepted") is not None else None,
            "queue_wait_ms": None,
            "itl_samples_ms": [],
            "itl_p95_ms": metrics["tpot_ms"],
            "gpu_energy_j": gpu_energy_j,
            "avg_gpu_power_w": avg_gpu_power_w,
            "energy_samples": energy_samples,
            "cpu_energy_j": cpu_energy_j,
            "avg_cpu_power_w": avg_cpu_power_w,
            "finish_reason": finish_reason,
            "reasoning_chars": reasoning_chars,
            "content_chars": content_chars,
            "reasoning_tokens": reasoning_tokens,
            "content_tokens": content_tokens,
            "truncated": truncated,
            "empty_content_with_reasoning": empty_content_with_reasoning,
            "tool_parsed": auto_tool_parsed,
            "task_passed": task_passed_hdr,
        }
        STATE.session_turns.append(v2_turn)
        if len(STATE.session_turns) > 500:
            STATE.session_turns = STATE.session_turns[-500:]
        if cache_n is not None:
            STATE.cache_hits_total += cache_n
        if prompt_n is not None:
            STATE.prompt_eval_total += prompt_n
        if v2_turn["draft_n"] is not None:
            STATE.draft_total += v2_turn["draft_n"]
        if v2_turn["draft_n_accepted"] is not None:
            STATE.draft_accepted_total += v2_turn["draft_n_accepted"]
        await asyncio.to_thread(append_benchmark_row, row)
        await asyncio.to_thread(append_v2_turn, v2_turn, run_id_hdr)

        if STATE.has_subscribers():
            if content:
                STATE.publish_event({"type": "turn_delta", "turn_id": turn_id, "kind": "text", "text": content[:2000]})
            if tool_call_count:
                names = [str(tc.get("function", {}).get("name", "")) for tc in tool_calls_list if isinstance(tc, dict)]
                STATE.publish_event({"type": "turn_tool_call", "turn_id": turn_id, "count": tool_call_count, "names": names})
        STATE.publish_event({"type": "turn_done", **v2_turn})
        return JSONResponse(status_code=resp.status_code, content=data)

    # Streaming SSE pass-through (pooled client, zero per-chunk blocking, byte scan)
    req = client.build_request("POST", target_url, content=raw_body, headers=forward_headers)
    try:
        upstream = await client.send(req, stream=True)
    except Exception as exc:
        pwr_sampler.finish()
        STATE.active_turns = max(0, STATE.active_turns - 1)
        err_msg = f"Engine '{eng}' at {base_url} is offline: {exc}"
        STATE.publish_event({"type": "turn_error", "turn_id": turn_id, "engine": eng, "error": err_msg})
        return JSONResponse(status_code=503, content={"error": {"message": err_msg, "type": "engine_offline"}})

    if upstream.status_code >= 400:
        pwr_sampler.finish()
        err_bytes = await upstream.aread()
        await upstream.aclose()
        STATE.active_turns = max(0, STATE.active_turns - 1)
        err_text = err_bytes.decode("utf-8", errors="replace")[:500]
        STATE.publish_event({"type": "turn_error", "turn_id": turn_id, "engine": eng, "error": f"HTTP {upstream.status_code}: {err_text}"})
        try:
            return JSONResponse(status_code=upstream.status_code, content=json.loads(err_text))
        except Exception:
            return JSONResponse(status_code=upstream.status_code, content={"error": {"message": err_text}})

    async def sse_passthrough() -> AsyncIterator[bytes]:
        t_first: float | None = None
        t_prev_tok: float | None = None
        itl_samples: list[float] = []
        sse_buf = bytearray()
        chunk_count = 0
        content_chunks = 0
        reasoning_chunks = 0
        reasoning_chars = 0
        content_raw_chars = 0
        saw_reasoning_field = False
        think_tracker = _InlineThinkTracker()
        finish_reason: str | None = None
        last_usage: dict[str, Any] = {}
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        timings: dict[str, Any] = {}
        tool_indices: set[int] = set()
        tool_names: list[str] = []
        tool_arg_bufs: dict[int, list[str]] = {}
        content_has_text_tc = False
        tc_tail = ""
        saw_done = False

        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
                sse_buf.extend(chunk)
                while True:
                    nl = sse_buf.find(b"\n")
                    if nl == -1:
                        break
                    line = bytes(sse_buf[:nl]).strip()
                    del sse_buf[: nl + 1]
                    if not line.startswith(b"data:"):
                        continue
                    data_bytes = line[5:].strip()
                    if not data_bytes:
                        continue
                    if data_bytes == b"[DONE]":
                        saw_done = True
                        continue
                    try:
                        evt = json.loads(data_bytes)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(evt.get("usage"), dict):
                        u = evt["usage"]
                        last_usage = {**last_usage, **u}
                        if u.get("prompt_tokens") is not None:
                            prompt_tokens = int(u["prompt_tokens"])
                        if u.get("completion_tokens") is not None:
                            completion_tokens = int(u["completion_tokens"])
                        ptd = u.get("prompt_tokens_details")
                        if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
                            timings.setdefault("cache_n", int(ptd["cached_tokens"]))
                    if isinstance(evt.get("timings"), dict):
                        timings = {**timings, **evt["timings"]}
                    has_subs = STATE.has_subscribers()
                    for ch in evt.get("choices") or ():
                        if not isinstance(ch, dict):
                            continue
                        ch_fr = ch.get("finish_reason")
                        if ch_fr:
                            finish_reason = str(ch_fr)
                        delta = ch.get("delta") or {}
                        txt = delta.get("content") or ""
                        reasoning = delta.get("reasoning_content") or ""
                        tcs = delta.get("tool_calls") or ()
                        if txt or reasoning or tcs:
                            now_tok = time.perf_counter()
                            chunk_count += 1
                            if t_first is None:
                                t_first = now_tok
                                t_prev_tok = now_tok
                            elif t_prev_tok is not None:
                                gap_ms = (now_tok - t_prev_tok) * 1000.0
                                if gap_ms >= 0.0:
                                    itl_samples.append(round(gap_ms, 2))
                                t_prev_tok = now_tok
                        if txt:
                            content_chunks += 1
                            content_raw_chars += len(txt)
                            think_tracker.feed(txt)
                            if not content_has_text_tc:
                                tc_tail = (tc_tail + txt)[-24:]
                                if "<tool_call>" in tc_tail or "<function=" in tc_tail:
                                    content_has_text_tc = True
                            if has_subs:
                                STATE.publish_event({"type": "turn_delta", "turn_id": turn_id, "kind": "text", "text": txt})
                        if reasoning:
                            saw_reasoning_field = True
                            reasoning_chunks += 1
                            reasoning_chars += len(reasoning)
                            if has_subs:
                                STATE.publish_event({"type": "turn_delta", "turn_id": turn_id, "kind": "think", "text": reasoning})
                        for tc in tcs:
                            if not isinstance(tc, dict):
                                continue
                            idx = int(tc.get("index", 0))
                            tool_indices.add(idx)
                            fn_obj = tc.get("function") or {}
                            fn_name = fn_obj.get("name")
                            fn_args = fn_obj.get("arguments")
                            if isinstance(fn_args, str):
                                tool_arg_bufs.setdefault(idx, []).append(fn_args)
                            if fn_name and fn_name not in tool_names:
                                tool_names.append(str(fn_name))
                                if has_subs:
                                    STATE.publish_event({
                                        "type": "turn_tool_call",
                                        "turn_id": turn_id,
                                        "count": len(tool_indices),
                                        "names": list(tool_names),
                                    })
        finally:
            t_end = time.perf_counter()
            gpu_energy_j, avg_gpu_power_w, energy_samples = pwr_sampler.finish()
            cpu_energy_j, avg_cpu_power_w = pwr_sampler.cpu_energy()
            STATE.active_turns = max(0, STATE.active_turns - 1)
            # Aborted requests are NOT KV preemptions! Track separately.
            if not saw_done and chunk_count == 0:
                STATE.aborted_total += 1
            cache_n = int(timings["cache_n"]) if timings.get("cache_n") is not None else None
            if timings.get("prompt_n") is not None:
                prompt_n = int(timings["prompt_n"])
            elif prompt_tokens is not None and cache_n is not None:
                prompt_n = max(0, prompt_tokens - cache_n)
            else:
                prompt_n = prompt_tokens
            if prompt_tokens is None and prompt_n is not None and cache_n is not None:
                prompt_tokens = prompt_n + cache_n
            if cache_n is not None:
                STATE.cache_hits_total += cache_n
            if prompt_n is not None:
                STATE.prompt_eval_total += prompt_n
            if timings.get("draft_n") is not None:
                STATE.draft_total += int(timings["draft_n"])
            if timings.get("draft_n_accepted") is not None:
                STATE.draft_accepted_total += int(timings["draft_n_accepted"])
            await upstream.aclose()
            if completion_tokens is not None:
                eff_completion = completion_tokens
            elif timings.get("predicted_n") is not None:
                eff_completion = int(timings["predicted_n"])
            else:
                eff_completion = chunk_count or None
            if saw_reasoning_field:
                final_reasoning_chars = reasoning_chars
                final_content_chars = content_raw_chars
            else:
                final_reasoning_chars, final_content_chars = think_tracker.finish()
            reasoning_tokens = _extract_reasoning_tokens(last_usage, timings)
            content_tokens = (
                max(0, eff_completion - reasoning_tokens)
                if (reasoning_tokens is not None and eff_completion is not None)
                else None
            )
            truncated = finish_reason == "length"
            tool_call_count = len(tool_indices) or (1 if content_has_text_tc else 0)
            empty_content_with_reasoning = final_reasoning_chars > 0 and final_content_chars == 0 and tool_call_count == 0
            metrics = _compute_metrics(
                t0=t0,
                t_first=t_first,
                t_end=t_end,
                prompt_tokens=prompt_n,
                completion_tokens=eff_completion,
                timings=timings,
            )
            busy_ms = round(max(0.1, (t_end - t0) * 1000.0), 2)
            gen_ms = round(max(0.0, (t_end - t_first) * 1000.0), 2) if t_first is not None else None
            t_prompt_ms = _opt_float(timings, "prompt_ms")
            queue_wait_ms: float | None = None
            if t_first is not None and t_prompt_ms is not None and metrics["ttft_ms"] is not None:
                queue_wait_ms = round(max(0.0, float(metrics["ttft_ms"]) - t_prompt_ms), 2)
                STATE.queue_wait_ms_last = queue_wait_ms
            itl_bundle = percentile_bundle(itl_samples, digits=2) if itl_samples else None
            itl_p95_val = itl_bundle["p95"] if itl_bundle and itl_bundle["p95"] is not None else metrics["tpot_ms"]

            auto_tool_parsed = tool_parsed_hdr
            if auto_tool_parsed is None and tool_arg_bufs:
                ok = True
                for parts in tool_arg_bufs.values():
                    joined = "".join(parts).strip()
                    if joined:
                        try:
                            json.loads(joined)
                        except json.JSONDecodeError:
                            ok = False
                            break
                auto_tool_parsed = ok

            hw = SAMPLER.latest()
            if avg_gpu_power_w is not None:
                STATE.last_active_power_w = avg_gpu_power_w
            elif hw.get("gpu_power_w") is not None:
                STATE.last_active_power_w = float(hw["gpu_power_w"])
            if metrics["decode_tps"] is not None:
                STATE.last_active_decode_tps = float(metrics["decode_tps"])
            ts = datetime.now(timezone.utc).isoformat()
            row = {
                "timestamp": ts,
                "engine": ENGINE_LABELS.get(eng, eng),
                "model": model_name,
                "quant": quant_meta,
                "kv": kv_meta,
                "ctx": ctx_meta,
                "stream": "true",
                "ttft_ms": metrics["ttft_ms"],
                "tpot_ms": metrics["tpot_ms"],
                "prefill_tps": metrics["prefill_tps"],
                "decode_tps": metrics["decode_tps"],
                "prompt_tokens": prompt_tokens,
                "completion_tokens": eff_completion,
                "tool_calls": tool_call_count,
                "vram_used_mb": hw.get("vram_used_mb"),
                "vram_total_mb": hw.get("vram_total_mb"),
                "gpu_util_pct": hw.get("gpu_util_pct"),
                "gpu_temp_c": hw.get("gpu_temp_c"),
                "ram_used_gb": hw.get("ram_used_gb"),
                "source": "proxy",
            }
            v2_turn = {
                **row,
                "turn_id": turn_id,
                "run_id": run_id_hdr,
                "busy_ms": busy_ms,
                "gen_ms": gen_ms,
                "cache_n": cache_n,
                "prompt_n": prompt_n,
                "draft_n": int(timings["draft_n"]) if timings.get("draft_n") is not None else None,
                "draft_n_accepted": int(timings["draft_n_accepted"]) if timings.get("draft_n_accepted") is not None else None,
                "queue_wait_ms": queue_wait_ms,
                "itl_samples_ms": itl_samples[:512],
                "itl_p95_ms": itl_p95_val,
                "gpu_energy_j": gpu_energy_j,
                "avg_gpu_power_w": avg_gpu_power_w,
                "energy_samples": energy_samples,
                "cpu_energy_j": cpu_energy_j,
                "avg_cpu_power_w": avg_cpu_power_w,
                "finish_reason": finish_reason,
                "reasoning_chars": final_reasoning_chars,
                "content_chars": final_content_chars,
                "reasoning_chunks": reasoning_chunks,
                "content_chunks": content_chunks,
                "reasoning_tokens": reasoning_tokens,
                "content_tokens": content_tokens,
                "truncated": truncated,
                "empty_content_with_reasoning": empty_content_with_reasoning,
                "tool_parsed": auto_tool_parsed,
                "task_passed": task_passed_hdr,
                "aborted": (not saw_done and chunk_count == 0),
            }
            STATE.session_turns.append(v2_turn)
            if len(STATE.session_turns) > 500:
                STATE.session_turns = STATE.session_turns[-500:]
            try:
                await asyncio.shield(asyncio.to_thread(append_benchmark_row, row))
                await asyncio.shield(asyncio.to_thread(append_v2_turn, v2_turn, run_id_hdr))
            except Exception:
                pass
            STATE.publish_event({"type": "turn_done", **v2_turn})

    return StreamingResponse(
        sse_passthrough(),
        status_code=upstream.status_code,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _create_nodelay_socket(host: str, port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.bind((host, port))
    sock.listen(128)
    sock.setblocking(False)
    return sock


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("LEANLLM_BRIDGE_HOST", "127.0.0.1")
    port = int(os.environ.get("LEANLLM_BRIDGE_PORT", "8787"))
    sock = _create_nodelay_socket(host, port)
    config = uvicorn.Config("server.telemetry_bridge:app", host=host, port=port, reload=False, ws="auto", access_log=False)
    server = uvicorn.Server(config)
    server.run(sockets=[sock])
