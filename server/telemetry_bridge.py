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

# Verified RTX 3050 6 GB Laptop GPU (GA107, 96-bit GDDR6, 80 3rd-gen Tensor Cores)
GPU_PEAK_MEM_BW_GBS = 168.0
GPU_PEAK_FP16_TFLOPS = 34.0
PCIE_MEASURED_PROBE_GBS = 13.4  # From local strata.exe PCIe probe
DEFAULT_COST_PER_KWH_USD = 0.10

SLO_PROFILES: dict[str, dict[str, float | str]] = {
    "35b_moe": {"label": "35B MoE", "ttft_ms": 20000.0, "itl_ms": 100.0},
    "interactive": {"label": "Interactive", "ttft_ms": 2500.0, "itl_ms": 50.0},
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
        "ram_used_gb": ram_used_gb,
        "ram_total_gb": ram_total_gb,
        "ram_avail_gb": ram_avail_gb,
        "ram_pct": ram_pct,
        "cpu_pct": cpu_pct,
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
        self._slow_cache: dict[str, Any] = {"pcie_tx_mbs": None, "pcie_rx_mbs": None, "drives": []}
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
        while not self._stop.is_set():
            now = time.perf_counter()
            tx, rx = _read_pcie_throughput()
            drives = self._slow_cache.get("drives", [])
            if (now - last_drive_ts) >= 2.0:
                drives = _read_disk_space()
                last_drive_ts = now
            self._slow_cache = {
                "pcie_tx_mbs": tx,
                "pcie_rx_mbs": rx,
                "drives": drives,
            }
            self._stop.wait(0.22)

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
    preemptions_total: int = 0
    queue_wait_ms_last: float = 0.0
    last_active_power_w: float | None = None
    last_active_decode_tps: float | None = None
    slo_profile: str = "35b_moe"
    cost_per_kwh: float = DEFAULT_COST_PER_KWH_USD
    eval_jsonl_path: Path = field(default_factory=lambda: DEFAULT_EVAL_JSONL)
    loop: asyncio.AbstractEventLoop | None = None
    http_client: httpx.AsyncClient | None = None
    _sub_lock: threading.Lock = field(default_factory=threading.Lock)
    _ws_lock: threading.Lock = field(default_factory=threading.Lock)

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
    prompt_total = pick("llamacpp:prompt_tokens_total", "prompt_tokens_total")
    predicted_total = pick("llamacpp:tokens_predicted_total", "tokens_predicted_total")

    return {
        "status": "online",
        "engine": "llama_cpp",
        "decode_tps": round(decode_tps, 2) if decode_tps is not None else None,
        "prefill_tps": round(prefill_tps, 2) if prefill_tps is not None else None,
        "ttft_ms": None,
        "tpot_ms": round(1000.0 / decode_tps, 2) if decode_tps and decode_tps > 0 else None,
        "kv_cache_usage_ratio": round(kv_ratio, 4) if kv_ratio is not None else None,
        "kv_cache_tokens": int(kv_tokens) if kv_tokens is not None else None,
        "requests_processing": int(processing) if processing is not None else None,
        "requests_deferred": int(deferred) if deferred is not None else None,
        "prompt_tokens_total": int(prompt_total) if prompt_total is not None else None,
        "tokens_predicted_total": int(predicted_total) if predicted_total is not None else None,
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
    }


async def _fetch_engine_metrics(eng: str) -> dict[str, Any]:
    base_url = STATE.engine_urls[eng]
    endpoint = f"{base_url}/metrics" if eng == "llama_cpp" else f"{base_url}/v1/telemetry"
    client = STATE.get_http_client()
    try:
        resp = await client.get(endpoint, timeout=httpx.Timeout(1.5, connect=0.35))
        if resp.status_code != 200:
            return {"status": "offline", "engine": eng, "url": base_url, "http_status": resp.status_code}
        parsed = parse_prometheus_metrics(resp.text) if eng == "llama_cpp" else parse_strata_telemetry(resp.json())
        parsed["url"] = base_url
        return parsed
    except Exception:
        return {"status": "offline", "engine": eng, "url": base_url}


# ---------------------------------------------------------------------------
# CSV logging & recent runs reader
# ---------------------------------------------------------------------------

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


def _read_eval_quant_loss(eval_path: Path | None = None) -> dict[str, Any]:
    target = eval_path or STATE.eval_jsonl_path
    if not target.exists() or target.stat().st_size == 0:
        return {"value": None, "note": "No eval runs yet", "tag": "na", "last_power_w": None}
    scores: dict[str, tuple[int, int]] = {}
    last_qwen4_power_w: float | None = None
    try:
        for line in target.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            ev = rec.get("evals") or []
            if not ev:
                continue
            passed = sum(1 for item in ev if item.get("passed"))
            key = f"{rec.get('model','')}|{rec.get('kv','')}"
            scores[key] = (passed, len(ev))
            if "qwen4" in str(rec.get("model", "")).lower():
                for kpi_row in rec.get("kpi") or ():
                    pwr = (kpi_row.get("hw") or {}).get("gpu_power_peak_w")
                    if kpi_row.get("name") == "kpi_codegen_256" and pwr:
                        last_qwen4_power_w = float(pwr)
    except Exception:
        return {"value": None, "note": "Eval file unreadable", "tag": "na", "last_power_w": None}

    # Prefer Qwen4-35B-A3B baseline delta (measured f16 vs q4_0), then Qwen3-0.6B.
    for model, base_kv, cmp_kv in (
        ("qwen4-35b-a3b", "f16", "q4_0"),
        ("qwen4-35b-a3b", "f16", "q8_0"),
        ("qwen3-0.6b", "f16", "q4_0"),
    ):
        bk = f"{model}|{base_kv}"
        ck = f"{model}|{cmp_kv}"
        if bk in scores and ck in scores:
            bp, bt = scores[bk]
            cp, ct = scores[ck]
            loss_pp = round(((cp / max(ct, 1)) - (bp / max(bt, 1))) * 100.0, 1)
            q3_note = ""
            if "qwen3-0.6b|f16" in scores and "qwen3-0.6b|q4_0" in scores:
                q3b = scores["qwen3-0.6b|f16"]
                q3c = scores["qwen3-0.6b|q4_0"]
                q3_note = f"; 0.6B q4_0: {q3c[0]}/{q3c[1]} vs {q3b[0]}/{q3b[1]}"
            return {
                "value": loss_pp,
                "note": f"Qwen4 {cmp_kv} {cp}/{ct} vs {base_kv} {bp}/{bt}{q3_note}",
                "tag": "measured",
                "last_power_w": last_qwen4_power_w,
            }
    return {"value": None, "note": "Need baseline f16 & quant eval runs", "tag": "na", "last_power_w": last_qwen4_power_w}


def compute_efficiency_kpis(
    *,
    slo_profile: str | None = None,
    cost_per_kwh: float | None = None,
) -> dict[str, Any]:
    """Compute all 18 LLM serving & hardware efficiency KPIs honestly from real data."""
    profile_key = slo_profile if slo_profile in SLO_PROFILES else STATE.slo_profile
    prof = SLO_PROFILES[profile_key]
    slo_ttft = float(prof["ttft_ms"])
    slo_itl = float(prof["itl_ms"])
    kwh_rate = float(cost_per_kwh if cost_per_kwh is not None else STATE.cost_per_kwh)

    runs = read_recent_runs(limit=500, csv_path=STATE.csv_path)
    hw = SAMPLER.latest()
    eng = STATE.last_engine_metrics or {}
    eng_online = eng.get("status") == "online"

    ttfts = [float(r["ttft_ms"]) for r in runs if r.get("ttft_ms") is not None]
    itls = [float(r["tpot_ms"]) for r in runs if r.get("tpot_ms") is not None]
    dec_vals = [float(r["decode_tps"]) for r in runs if r.get("decode_tps") is not None and r["decode_tps"] > 0]
    pre_vals = [float(r["prefill_tps"]) for r in runs if r.get("prefill_tps") is not None and r["prefill_tps"] > 0]

    slo_eligible = [r for r in runs if r.get("ttft_ms") is not None and r.get("tpot_ms") is not None]
    slo_pass = [r for r in slo_eligible if float(r["ttft_ms"]) <= slo_ttft and float(r["tpot_ms"]) <= slo_itl]
    slo_pct = round((len(slo_pass) / len(slo_eligible)) * 100.0, 1) if slo_eligible else None

    goodput_tps: float | None = None
    if slo_pass:
        pass_dec = [float(r["decode_tps"]) for r in slo_pass if r.get("decode_tps") is not None]
        if pass_dec:
            goodput_tps = round(sum(pass_dec) / len(slo_eligible), 2)
    elif slo_eligible:
        goodput_tps = 0.0

    p99_ttft = round(_nearest_rank_p99(ttfts), 1) if ttfts else None
    p99_itl = round(_nearest_rank_p99(itls), 2) if itls else None

    latest_decode = eng.get("decode_tps") if eng_online and eng.get("decode_tps") is not None else (
        STATE.last_active_decode_tps or (dec_vals[0] if dec_vals else None)
    )
    latest_prefill = eng.get("prefill_tps") if eng_online and eng.get("prefill_tps") is not None else (
        pre_vals[0] if pre_vals else None
    )

    kv_ratio = eng.get("kv_cache_usage_ratio") if eng_online else None
    kv_util_pct = round(float(kv_ratio) * 100.0, 1) if kv_ratio is not None else None

    cache_denom = STATE.cache_hits_total + STATE.prompt_eval_total
    prefix_hit_pct = round((STATE.cache_hits_total / cache_denom) * 100.0, 1) if cache_denom > 0 else None

    uptime_min = max(1.0 / 60.0, (time.monotonic() - STATE.started_at) / 60.0)
    deferred_live = int(eng.get("requests_deferred") or 0) if eng_online else 0
    preemption_rate = round((STATE.preemptions_total + deferred_live) / uptime_min, 2)

    eff_batch = int(eng["requests_processing"]) if eng_online and eng.get("requests_processing") is not None else STATE.active_turns

    spec_accept_pct = (
        round((STATE.draft_accepted_total / STATE.draft_total) * 100.0, 1)
        if STATE.draft_total > 0
        else None
    )

    quant_loss = _read_eval_quant_loss()

    # Real hardware power & NVMe/PCIe metrics (avoid dividing active decode t/s by idle GPU wattage!)
    live_pwr = hw.get("gpu_power_w")
    eff_pwr = (
        live_pwr
        if (STATE.active_turns > 0 and live_pwr)
        else (STATE.last_active_power_w or quant_loss.get("last_power_w") or live_pwr)
    )

    mem_ctrl = hw.get("mem_ctrl_util_pct")
    # Also compute analytical GDDR6 utilization if GPU active decode is running
    qwen4_latest = next((r for r in runs if "qwen4" in str(r.get("model", "")).lower() and r.get("decode_tps")), None)
    model_is_35b = qwen4_latest is not None
    # Active weight bytes per token: ~2.15 GB for Qwen4-35B-A3B AD-IQ4_XS (3.8B active * ~4.5 bpw)
    active_bytes_gb = 2.15 if model_is_35b else 0.42
    active_params_b = 3.8 if model_is_35b else 0.6
    est_bw_pct = None
    if latest_decode and latest_decode > 0 and model_is_35b:
        est_bw_pct = round(min(100.0, ((float(qwen4_latest["decode_tps"]) if not eng_online else float(latest_decode)) * active_bytes_gb / GPU_PEAK_MEM_BW_GBS) * 100.0), 1)
    mem_bw_pct = mem_ctrl if (STATE.active_turns > 0 and mem_ctrl is not None) else (est_bw_pct if est_bw_pct is not None else mem_ctrl)

    # Arithmetic intensity (roofline analysis): 2 * active_params / bytes_moved_per_token
    arith_intensity = round((2.0 * active_params_b) / active_bytes_gb, 2)
    ridge_point = round((GPU_PEAK_FP16_TFLOPS * 1000.0) / GPU_PEAK_MEM_BW_GBS, 1)  # FLOP/B

    # Interconnect overhead (real PCIe TX+RX MB/s vs measured 13.4 GB/s link)
    ptx = hw.get("pcie_tx_mbs")
    prx = hw.get("pcie_rx_mbs")
    pcie_total_mbs = round((ptx or 0.0) + (prx or 0.0), 2) if (ptx is not None or prx is not None) else None
    pcie_overhead_pct = (
        round(min(100.0, (pcie_total_mbs / (PCIE_MEASURED_PROBE_GBS * 1024.0)) * 100.0), 2)
        if pcie_total_mbs is not None
        else None
    )

    # Tokens per joule & cost per 1M tokens (use active Qwen4 decode/power when idle)
    ref_dec = float(eng["decode_tps"]) if (eng_online and eng.get("decode_tps")) else (
        float(qwen4_latest["decode_tps"]) if qwen4_latest else (float(latest_decode) if latest_decode else None)
    )
    tok_per_joule = round(ref_dec / float(eff_pwr), 3) if (ref_dec and eff_pwr and float(eff_pwr) > 0) else None
    cost_per_1m = (
        round(((float(eff_pwr) / 1000.0) * (1_000_000.0 / ref_dec / 3600.0)) * kwh_rate, 3)
        if (ref_dec and ref_dec > 0 and eff_pwr and float(eff_pwr) > 0)
        else None
    )

    return {
        "slo_profile": profile_key,
        "slo_ttft_ms": slo_ttft,
        "slo_itl_ms": slo_itl,
        "cost_per_kwh": kwh_rate,
        "sample_runs": len(runs),
        "engine_online": eng_online,
        "ridge_point_flop_b": ridge_point,
        "gpu_peak_bw_gbs": GPU_PEAK_MEM_BW_GBS,
        "pcie_probe_gbs": PCIE_MEASURED_PROBE_GBS,
        "kpis": {
            "goodput": {
                "value": goodput_tps,
                "unit": "tok/s",
                "tag": "live" if eng_online else ("measured" if goodput_tps is not None else "na"),
                "sub": f"{len(slo_pass)}/{len(slo_eligible)} SLO turns",
            },
            "slo_attainment": {
                "value": slo_pct,
                "unit": "%",
                "tag": "measured" if slo_pct is not None else "na",
                "sub": f"TTFT≤{int(slo_ttft/1000)}s · ITL≤{int(slo_itl)}ms",
            },
            "p99_ttft_ms": {
                "value": p99_ttft,
                "unit": "ms",
                "tag": "measured" if p99_ttft is not None else "na",
                "sub": f"n={len(ttfts)} turns",
            },
            "p99_itl_ms": {
                "value": p99_itl,
                "unit": "ms/tok",
                "tag": "measured" if p99_itl is not None else "na",
                "sub": f"n={len(itls)} turns",
            },
            "queueing_delay_ms": {
                "value": round(STATE.queue_wait_ms_last, 2),
                "unit": "ms",
                "tag": "live",
                "sub": f"deferred: {deferred_live}",
            },
            "prefill_tps": {
                "value": round(float(latest_prefill), 1) if latest_prefill is not None else None,
                "unit": "tok/s",
                "tag": "live" if (eng_online and eng.get("prefill_tps") is not None) else ("measured" if latest_prefill is not None else "na"),
                "sub": "Live /metrics" if eng_online else "Latest run",
            },
            "decode_tps": {
                "value": round(float(latest_decode), 1) if latest_decode is not None else None,
                "unit": "tok/s",
                "tag": "live" if (eng_online and eng.get("decode_tps") is not None) else ("measured" if latest_decode is not None else "na"),
                "sub": "Live /metrics" if eng_online else "Latest run",
            },
            "kv_cache_util_pct": {
                "value": kv_util_pct,
                "unit": "%",
                "tag": "live" if kv_util_pct is not None else "na",
                "sub": f"{eng.get('kv_cache_tokens')} tok" if eng_online and eng.get("kv_cache_tokens") is not None else "Engine offline",
            },
            "prefix_cache_hit_pct": {
                "value": prefix_hit_pct,
                "unit": "%",
                "tag": "measured" if prefix_hit_pct is not None else "na",
                "sub": f"{STATE.cache_hits_total}/{cache_denom} tok" if cache_denom > 0 else "No cached prompt yet",
            },
            "preemption_rate": {
                "value": preemption_rate,
                "unit": "/min",
                "tag": "live",
                "sub": f"{STATE.preemptions_total} aborted · {deferred_live} deferred",
            },
            "effective_batch_size": {
                "value": eff_batch,
                "unit": "slots",
                "tag": "live",
                "sub": "Single-slot (-np 1)" if eff_batch <= 1 else "Concurrent batch",
            },
            "spec_accept_pct": {
                "value": spec_accept_pct,
                "unit": "%",
                "tag": "measured" if spec_accept_pct is not None else "na",
                "sub": f"{STATE.draft_accepted_total}/{STATE.draft_total} drafts" if STATE.draft_total > 0 else "No drafter active",
            },
            "mem_bw_util_pct": {
                "value": mem_bw_pct,
                "unit": "%",
                "tag": "live" if (STATE.active_turns > 0 and mem_ctrl is not None) else ("est" if est_bw_pct is not None else ("live" if mem_ctrl is not None else "na")),
                "sub": f"NVML MC {mem_ctrl}% · {int(GPU_PEAK_MEM_BW_GBS)} GB/s" if mem_ctrl is not None else f"Peak {int(GPU_PEAK_MEM_BW_GBS)} GB/s",
            },
            "arithmetic_intensity": {
                "value": arith_intensity,
                "unit": "FLOP/B",
                "tag": "est",
                "sub": f"Ridge ~{int(ridge_point)} · Mem-bound",
            },
            "interconnect_overhead": {
                "value": pcie_overhead_pct,
                "unit": "%",
                "tag": "live" if pcie_overhead_pct is not None else "na",
                "sub": f"{pcie_total_mbs:.1f} MB/s · Gen{hw.get('pcie_gen') or '?'}x{hw.get('pcie_width') or '?'}" if pcie_total_mbs is not None else "PCIe idle",
            },
            "quant_accuracy_loss": {
                "value": quant_loss["value"],
                "unit": "pp",
                "tag": quant_loss["tag"],
                "sub": quant_loss["note"],
            },
            "cost_per_1m_tokens": {
                "value": cost_per_1m,
                "unit": "$/1M",
                "tag": "est" if cost_per_1m is not None else "na",
                "sub": f"${kwh_rate:.2f}/kWh @ {eff_pwr:.1f}W" if eff_pwr is not None else f"${kwh_rate:.2f}/kWh",
            },
            "tokens_per_joule": {
                "value": tok_per_joule,
                "unit": "tok/J",
                "tag": "live" if (STATE.active_turns > 0 and tok_per_joule is not None) else ("est" if tok_per_joule is not None else "na"),
                "sub": f"{ref_dec:.1f} t/s ÷ {eff_pwr:.1f}W" if (ref_dec and eff_pwr) else "Awaiting power/tps",
            },
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/kpis")
async def api_kpis(
    slo: str | None = Query(default=None),
    rate: float | None = Query(default=None, ge=0.0, le=5.0),
) -> dict[str, Any]:
    if slo in SLO_PROFILES:
        STATE.slo_profile = slo
    if rate is not None:
        STATE.cost_per_kwh = float(rate)
    return await asyncio.to_thread(compute_efficiency_kpis, slo_profile=STATE.slo_profile, cost_per_kwh=STATE.cost_per_kwh)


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
        resp = await client.get(f"{base_url}{path}", timeout=httpx.Timeout(3.0, connect=0.5))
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
async def proxy_models(engine: str | None = Query(default=None)) -> JSONResponse:
    return await _proxy_get("/v1/models", engine)


@app.get("/props")
async def proxy_props(engine: str | None = Query(default=None)) -> JSONResponse:
    return await _proxy_get("/props", engine)


@app.post("/v1/chat/completions")
async def proxy_chat_completions(request: Request, engine: str | None = Query(default=None)) -> Any:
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
    prompt_text = _prompt_preview(payload)
    turn_id = f"turn-{int(time.time() * 1000)}"
    t0 = time.perf_counter()

    forward_headers = {"content-type": "application/json"}
    auth = request.headers.get("authorization")
    if auth:
        forward_headers["authorization"] = auth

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
            err_msg = f"Engine '{eng}' at {base_url} is offline: {exc}"
            STATE.publish_event({"type": "turn_error", "turn_id": turn_id, "engine": eng, "error": err_msg})
            return JSONResponse(status_code=503, content={"error": {"message": err_msg, "type": "engine_offline"}})
        finally:
            STATE.active_turns = max(0, STATE.active_turns - 1)

        t_end = time.perf_counter()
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
        first_msg = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
        content = str(first_msg.get("content") or "")
        tool_calls_list = first_msg.get("tool_calls") if isinstance(first_msg.get("tool_calls"), list) else []
        tool_call_count = len(tool_calls_list) or _count_text_tool_calls(content)
        prompt_tokens = int(usage["prompt_tokens"]) if usage.get("prompt_tokens") is not None else None
        completion_tokens = int(usage["completion_tokens"]) if usage.get("completion_tokens") is not None else None

        metrics = _compute_metrics(
            t0=t0,
            t_first=None,
            t_end=t_end,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            timings=timings,
        )
        hw = SAMPLER.latest()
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
        await asyncio.to_thread(append_benchmark_row, row)

        if STATE.has_subscribers():
            if content:
                STATE.publish_event({"type": "turn_delta", "turn_id": turn_id, "kind": "text", "text": content[:2000]})
            if tool_call_count:
                names = [str(tc.get("function", {}).get("name", "")) for tc in tool_calls_list if isinstance(tc, dict)]
                STATE.publish_event({"type": "turn_tool_call", "turn_id": turn_id, "count": tool_call_count, "names": names})
        STATE.publish_event({"type": "turn_done", "turn_id": turn_id, **row})
        return JSONResponse(status_code=resp.status_code, content=data)

    # Streaming SSE pass-through (pooled client, zero per-chunk blocking, byte scan)
    req = client.build_request("POST", target_url, content=raw_body, headers=forward_headers)
    try:
        upstream = await client.send(req, stream=True)
    except Exception as exc:
        STATE.active_turns = max(0, STATE.active_turns - 1)
        err_msg = f"Engine '{eng}' at {base_url} is offline: {exc}"
        STATE.publish_event({"type": "turn_error", "turn_id": turn_id, "engine": eng, "error": err_msg})
        return JSONResponse(status_code=503, content={"error": {"message": err_msg, "type": "engine_offline"}})

    if upstream.status_code >= 400:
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
        sse_buf = bytearray()
        chunk_count = 0
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        timings: dict[str, Any] = {}
        tool_indices: set[int] = set()
        tool_names: list[str] = []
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
                        delta = ch.get("delta") or {}
                        txt = delta.get("content") or ""
                        reasoning = delta.get("reasoning_content") or ""
                        tcs = delta.get("tool_calls") or ()
                        if (txt or reasoning or tcs) and t_first is None:
                            t_first = time.perf_counter()
                        if txt:
                            chunk_count += 1
                            if not content_has_text_tc:
                                tc_tail = (tc_tail + txt)[-24:]
                                if "<tool_call>" in tc_tail or "<function=" in tc_tail:
                                    content_has_text_tc = True
                            if has_subs:
                                STATE.publish_event({"type": "turn_delta", "turn_id": turn_id, "kind": "text", "text": txt})
                        elif reasoning:
                            chunk_count += 1
                            if has_subs:
                                STATE.publish_event({"type": "turn_delta", "turn_id": turn_id, "kind": "think", "text": reasoning})
                        for tc in tcs:
                            if not isinstance(tc, dict):
                                continue
                            idx = int(tc.get("index", 0))
                            tool_indices.add(idx)
                            fn_name = (tc.get("function") or {}).get("name")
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
            STATE.active_turns = max(0, STATE.active_turns - 1)
            if not saw_done and chunk_count == 0:
                STATE.preemptions_total += 1
            if timings.get("cache_n") is not None:
                STATE.cache_hits_total += int(timings["cache_n"])
            if timings.get("prompt_n") is not None:
                STATE.prompt_eval_total += int(timings["prompt_n"])
            elif prompt_tokens is not None:
                STATE.prompt_eval_total += int(prompt_tokens)
            if timings.get("draft_n") is not None:
                STATE.draft_total += int(timings["draft_n"])
            if timings.get("draft_n_accepted") is not None:
                STATE.draft_accepted_total += int(timings["draft_n_accepted"])
            await upstream.aclose()
            eff_completion = completion_tokens if completion_tokens is not None else (chunk_count or None)
            tool_call_count = len(tool_indices) or (1 if content_has_text_tc else 0)
            metrics = _compute_metrics(
                t0=t0,
                t_first=t_first,
                t_end=t_end,
                prompt_tokens=prompt_tokens,
                completion_tokens=eff_completion,
                timings=timings,
            )
            hw = SAMPLER.latest()
            if hw.get("gpu_power_w") is not None:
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
            try:
                await asyncio.shield(asyncio.to_thread(append_benchmark_row, row))
            except Exception:
                pass
            STATE.publish_event({"type": "turn_done", "turn_id": turn_id, **row})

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
